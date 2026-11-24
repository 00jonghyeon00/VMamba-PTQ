import argparse
import cProfile
from pathlib import Path
import gc
import json
import logging
import platform
import subprocess
import time
from collections import defaultdict
from functools import partial

import numpy as np
import torch
import tvm
import tvm_ffi
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from vmamba_imports import CHECKPOINT_DIR, DATASET, RESULTS, VMAMBA_ROOT, build_model, csms6s
from scripts.eval_ptq import (CONFIG, CHECKPOINT, CHECKPOINT_SHA256, _C, build_dataset,
                              evaluate, file_hash, log_accuracy, sample_manifest, write_json)
from ptq.quantizer import activation_qdq, weight_qdq
from .compile import load_runtime
from .ops import configure

OUT = RESULTS / 'tvm'
MODES = ('torch_fp16', 'torch_qdq', 'tvm_fp16', 'tvm_w8a8')


def config():
    cfg = _C.clone()
    cfg.merge_from_file(str(VMAMBA_ROOT / CONFIG))
    cfg.DATA.DATA_PATH = str(DATASET)
    cfg.freeze()
    return cfg


def make_model(mode, gemms, inspect_op=None, configure_fn=configure):
    model = build_model(config())
    model.load_state_dict(torch.load(CHECKPOINT_DIR / CHECKPOINT, map_location='cpu', weights_only=True)['model'], strict=True)
    model.cuda().eval()
    stats, gelu = {}, {}
    if mode != 'torch_fp16':
        stats = json.loads((RESULTS / 'ptq/calibration_512.json').read_text())['statistics']
        gelu = json.loads((RESULTS / 'ptq/gelu_lut_ranges.json').read_text())
    ops = configure_fn(model, mode, stats, gelu, gemms, inspect_op)
    return model, ops


def forward(model, x):
    with torch.autocast('cuda', dtype=torch.float16):
        return model(x)


def errors(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
    delta = a.float() - b.float()
    assert torch.isfinite(delta).all()
    return dict(max_abs=delta.abs().max().item(), rmse=delta.square().mean().sqrt().item())


def inspect_layer(records, name, target, module, op):
    w = target['parameter']
    w_dq = weight_qdq(w, target['reduce_dims'])
    sx, zp = (w.new_tensor(value) for value in (op.sx, op.zp))

    def reference(x, weight):
        if op.special:
            return F.conv1d(x, weight.reshape(-1, weight.shape[-1], 1), groups=op.groups)
        if op.head:
            return F.linear(x, weight, module.bias)
        return F.conv2d(x, weight.reshape(op.outputs, -1, op.k, op.k), module.bias,
                        stride=op.stride, padding=op.pad, groups=op.outputs if op.depthwise else 1)

    def checked(x):
        out = op(x)
        fp = reference(x, w)
        qdq = reference(activation_qdq(x, sx, zp), w_dq)
        records[name] = dict(shape=list(out.shape), device=str(out.device), dtype=str(out.dtype),
                             vs_qdq=errors(out, qdq), vs_fp16=errors(out, fp), qdq_vs_fp16=errors(qdq, fp))
        return out
    return checked


def capture(records, name, target, module, op):
    def checked(x):
        y = op(x)
        records[name] = y.detach()
        return y
    return checked


def capture_forward(model, static):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with tvm_ffi.use_torch_stream(torch.cuda.stream(stream)):
        for _ in range(50):
            forward(model, static)
    torch.cuda.current_stream().wait_stream(stream)
    # Bind TVM to the same side stream that PyTorch captures. The caller owns static and output.
    graph = torch.cuda.CUDAGraph()
    with tvm_ffi.use_torch_stream(torch.cuda.graph(graph, stream=stream)):
        assert tvm_ffi.get_raw_stream(tvm_ffi.device('cuda:0')) == stream.cuda_stream
        output = forward(model, static)
    return graph, output


def accuracy(gemms):
    val, classes = build_dataset(False, config())
    assert len(val) == 50000 and classes == 1000
    manifest = sample_manifest(val)
    indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:256].tolist()
    subset = DataLoader(Subset(val, indices), batch_size=32, shuffle=False, num_workers=4)
    inputs = [(x.cuda(), y.cuda()) for x, y in subset]
    per_layer = {}
    audit, operators = make_model('tvm_w8a8', gemms, partial(inspect_layer, per_layer))
    forward(audit, inputs[0][0][:2])
    assert len(per_layer) == len(operators) == 104
    del audit, operators
    preds = {}
    for mode in MODES:
        model, _ = make_model(mode, gemms)
        preds[mode] = torch.cat([forward(model, x) for x, _labels in inputs])
        assert preds[mode].shape == (256, 1000)
        if mode != 'tvm_w8a8':
            del model
    comparison = {}
    for a, b in [('torch_qdq', 'torch_fp16'), ('tvm_fp16', 'torch_fp16'),
                 ('tvm_w8a8', 'torch_fp16'), ('tvm_w8a8', 'torch_qdq')]:
        comparison[a + '_vs_' + b] = dict(**errors(preds[a], preds[b]),
            top1_agreement=(preds[a].argmax(1) == preds[b].argmax(1)).float().mean().item())
    labels = torch.cat([y for x, y in inputs])
    subset_acc = {}
    for mode, logits in preds.items():
        hit = logits.topk(5).indices.eq(labels[:, None])
        subset_acc[mode] = dict(correct1=int(hit[:, 0].sum()), correct5=int(hit.any(1).sum()))
    results = dict(config=CONFIG, checkpoint_sha256=CHECKPOINT_SHA256, calibration_images=512,
                   samples_sha256=file_hash(RESULTS / 'ptq/calibration_samples.txt'),
                   manifest_sha256=manifest, subset_indices=indices, subset=subset_acc,
                   logits=comparison, per_layer_same_input=per_layer)
    assert comparison['tvm_w8a8_vs_torch_qdq']['top1_agreement'] >= 0.90, comparison
    logging.info('Subset passed %s %s', subset_acc, comparison)
    loader = DataLoader(val, batch_size=32, shuffle=False, num_workers=8, pin_memory=True)
    results['tvm_w8a8_full'] = evaluate(model, loader, inputs[0][0][:2], 'tvm_w8a8', logging.getLogger())
    write_json(OUT / 'optimized_tiny_metrics.json', results)
    log_accuracy(logging.getLogger(), 'VMamba-Tiny', 'TVM W8A8 + GELU LUT', results['tvm_w8a8_full'])


def describe(ms):
    return dict(median_ms=float(np.median(ms)), mean_ms=float(np.mean(ms)),
                p95_ms=float(np.percentile(ms, 95)), images_per_second=32000 / float(np.mean(ms)))


def log_benchmark(gpu, batch, mode, path, stats):
    backend = {'torch_fp16': 'PyTorch FP16', 'torch_qdq': 'PyTorch W8A8 QDQ + GELU LUT',
               'tvm_fp16': 'TVM Hybrid FP16 + GELU LUT', 'tvm_w8a8': 'TVM Hybrid INT8 + GELU LUT'}[mode]
    logging.info('Model=VMamba-Tiny | Backend=%s (%s) | GPU=%s | Batch Size=%d | '
                 'Median Latency=%.3f ms | Mean Latency=%.3f ms | P95 Latency=%.3f ms | Throughput=%.1f images/s',
                 backend, path, gpu, batch, stats['median_ms'], stats['mean_ms'], stats['p95_ms'],
                 stats['images_per_second'])


def timing_breakdown(model, x):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(50):
        start.record()
        t0 = time.perf_counter_ns()
        forward(model, x)
        t1 = time.perf_counter_ns()
        end.record()
        torch.cuda.synchronize()
        t2 = time.perf_counter_ns()
        samples.append([start.elapsed_time(end), (t1-t0)*1e-6, (t2-t1)*1e-6])
    return dict(zip(('stream_span_ms', 'host_submit_ms', 'host_tail_including_sync_ms'),
                    np.median(samples, axis=0).tolist()))


def profile_kernels(model, x):
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        forward(model, x)
        torch.cuda.synchronize()
    timings = defaultdict(list)
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            timings[event.name].append(event.device_time_total / 1000)
    intervals = sorted((e.time_range.start, e.time_range.end) for e in prof.events()
                       if e.device_type == torch.autograd.DeviceType.CUDA)
    end = busy = 0.
    for lo, hi in intervals:
        busy += max(0., hi - max(lo, end))
        end = max(end, hi)
    by_name = {k: dict(calls=len(v), total_ms=sum(v)) for k, v in
               sorted(timings.items(), key=lambda item: -sum(item[1]))}
    host_ops = {e.key: dict(calls=e.count, self_cpu_ms=e.self_cpu_time_total / 1000)
                for e in prof.key_averages() if e.key in ('aten::contiguous', 'aten::copy_', 'aten::empty',
                                                           'aten::_to_copy', 'cudaDeviceSynchronize')}
    return by_name, dict(gpu_busy_union_ms=busy / 1000, profiled_host_ops=host_ops)


def profile_interop(model, x):
    with cProfile.Profile() as prof:
        forward(model, x)
    torch.cuda.synchronize()
    return {str(row.code.co_name): dict(calls=row.callcount, cumulative_ms=row.totaltime * 1000)
            for row in prof.getstats() if getattr(row.code, 'co_name', '') in ('__dlpack__', '__dlpack_device__')}


def benchmark(gemms):
    x = torch.randn(32, 3, 224, 224, device='cuda')
    results = dict(batch=32, input_shape=list(x.shape), warmup=50, trials=3, repetitions_per_trial=200,
                   method='synchronized wall clock per forward; throughput = 32 / mean seconds',
                   cuda_graph=False, gpu=torch.cuda.get_device_name(), modes={},
                   tvm_target='sm_120', tvm_version=tvm.__version__,
                   tvm_fp16_control='FP16 weights and activations, FP32 accumulators, same fused GELU LUT as W8A8')
    for mode in MODES:
        gc.collect()
        torch.cuda.empty_cache()
        model, ops = make_model(mode, gemms)
        for i in range(50):
            forward(model, x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        trials = []
        for trial in range(3):
            samples = []
            for i in range(200):
                start = time.perf_counter_ns()
                forward(model, x)
                torch.cuda.synchronize()
                samples.append((time.perf_counter_ns() - start) * 1e-6)
            trials.append(samples)
            logging.info('BENCH %s trial=%d %s', mode, trial + 1, describe(samples))
        summary = describe(np.ravel(trials))
        summary['peak_torch_allocated_bytes'] = torch.cuda.max_memory_allocated()
        summary['trials'] = [describe(times) for times in trials]
        summary['diagnostic_medians_50'] = timing_breakdown(model, x)
        if mode == 'tvm_w8a8':
            summary['one_forward_gpu_profile'], diagnostics = profile_kernels(model, x)
            summary.update(diagnostics)
            summary['python_dlpack_profile'] = profile_interop(model, x)
        results['modes'][mode] = summary
        del model, ops
    for name, m in results['modes'].items():
        m['median_speedup_vs_torch_fp16'] = results['modes']['torch_fp16']['median_ms'] / m['median_ms']
    results['hybrid_median_speedup'] = results['modes']['tvm_fp16']['median_ms'] / results['modes']['tvm_w8a8']['median_ms']
    write_json(OUT / 'optimized_tiny_benchmark.json', results)
    for mode, stats in results['modes'].items():
        log_benchmark(results['gpu'], results['batch'], mode, 'eager', stats)


def graph_projection_errors(gemms, static, inputs):
    records = {}
    audit, ops = make_model('tvm_w8a8', gemms, partial(capture, records))
    graph, output = capture_forward(audit, static)
    captured = records.copy()
    assert len(captured) == len(ops) == 104
    layers = {}
    for x, _ in inputs:
        static.copy_(x)
        graph.replay()
        forward(audit, x)
        for name, y in captured.items():
            d = errors(y, records[name])
            assert d['max_abs'] == 0, (name, d)
            layer = layers.setdefault(name, dict(shape=list(y.shape), dtype=str(y.dtype), inputs=[]))
            layer['inputs'].append(d)
    return layers


def graph_accuracy(gemms):
    val, classes = build_dataset(False, config())
    assert len(val) == 50000 and classes == 1000
    manifest = sample_manifest(val)
    indices = torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:256].tolist()
    subset = DataLoader(Subset(val, indices), batch_size=32, num_workers=4)
    inputs = [(x.cuda(), y.cuda()) for x, y in subset]
    static = inputs[0][0].clone()
    result = dict(config=CONFIG, checkpoint_sha256=CHECKPOINT_SHA256, seed=0, subset_indices=indices,
                  validation_manifest_sha256=manifest, modes={})
    result['projection_layers'] = graph_projection_errors(gemms, static, inputs[:2])
    gc.collect()
    for mode in ('torch_fp16', 'tvm_fp16', 'tvm_w8a8'):
        model, ops = make_model(mode, gemms)
        graph, output = capture_forward(model, static)
        preds, refs = [], []
        for x, _ in inputs:
            static.copy_(x)
            graph.replay()
            preds.append(output.clone())
            refs.append(forward(model, x))
        logits, reference = torch.cat(preds), torch.cat(refs)
        assert logits.shape == (len(indices), 1000)
        diff = errors(logits, reference)
        # A second stream consumes A after the final subset batch and produces the same A logits.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            static.copy_(inputs[0][0])
            graph.replay()
            repeated = output.clone()
        torch.cuda.current_stream().wait_stream(stream)
        repeat = errors(repeated, preds[0])
        changed = errors(preds[0], preds[1])
        assert repeat['max_abs'] == diff['max_abs'] == 0 and changed['max_abs'] > 0
        hits = logits.topk(5).indices.eq(torch.cat([y for _, y in inputs])[:, None])
        result['modes'][mode] = dict(logits=diff, shape=list(logits.shape), dtype=str(logits.dtype),
            finite=True, top1_agree=int(logits.argmax(1).eq(reference.argmax(1)).sum()),
            repeat_A=repeat, different_A_B=changed, subset_correct1=int(hits[:, 0].sum()),
            subset_correct5=int(hits.any(1).sum()))
        if mode == 'tvm_w8a8':
            # Last 16 images use the original eager forward. Count only loader batches, excluding the smoke test.
            counts = defaultdict(int)

            def predict(x):
                if x.shape != static.shape:
                    counts['eager_images'] += len(x)
                    return forward(model, x)
                counts['graph_images'] += len(x)
                static.copy_(x)
                graph.replay()
                return output

            loader = DataLoader(val, batch_size=32, shuffle=False, num_workers=8, pin_memory=True)
            full = evaluate(predict, loader, inputs[0][0], 'cuda_graph_w8a8', logging.getLogger())
            counts['graph_images'] -= len(inputs[0][0])
            assert sum(counts.values()) == full['num_images'] == 50000
            assert sample_manifest(val) == manifest
            result['full'] = dict(**full, **counts)
        del graph, output, ops, model
        gc.collect()

    write_json(OUT / 'tiny_cuda_graph_metrics.json', result)
    log_accuracy(logging.getLogger(), 'VMamba-Tiny', 'TVM W8A8 + GELU LUT CUDA Graph', result['full'])


def graph_trial(run, static, inputs, include_copy, count, events=False):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    wall, span, submit = [], [], []
    for i in range(count):
        x = inputs[i % 2]
        if not include_copy:
            static.copy_(x)
            torch.cuda.synchronize()
        if events:
            start.record()
        t0 = time.perf_counter_ns()
        if include_copy:
            static.copy_(x)
        run()
        if events:
            t1 = time.perf_counter_ns()
            end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter_ns() - t0) * 1e-6)
        if events:
            span.append(start.elapsed_time(end))
            submit.append((t1 - t0) * 1e-6)
    if events:
        return dict(stream_span_ms=float(np.median(span)), submit_ms=float(np.median(submit)))
    return wall


def memory_peak(run):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    run()
    torch.cuda.synchronize()
    return dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


def graph_benchmark(gemms):
    inputs = [torch.randn(32, 3, 224, 224, device='cuda') for _ in range(2)]
    static = inputs[0].clone()
    results = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                   tvm=tvm.__version__, shape=list(static.shape), warmup=50, reps=200, trials=3,
                   method='synchronized wall clock; separate 50-sample event and host diagnostics',
                   modes={})
    for mode in ('torch_fp16', 'tvm_fp16', 'tvm_w8a8'):
        gc.collect()
        torch.cuda.empty_cache()
        model, ops = make_model(mode, gemms)
        eager = partial(forward, model, static)
        for _ in range(50):
            eager()
        torch.cuda.synchronize()
        eager_memory = memory_peak(eager)
        graph, output = capture_forward(model, static)
        run = {'eager': eager, 'graph': graph.replay}
        for _ in range(50):
            graph.replay()
        torch.cuda.synchronize()
        graph_memory = memory_peak(graph.replay)
        order = [('eager', False), ('graph', False), ('graph', True), ('eager', True)]
        samples = defaultdict(list)
        telemetry = []
        for trial in range(3):
            for kind, copy in order:
                samples[kind, copy].append(graph_trial(run[kind], static, inputs, copy, 200))
                status = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu,clocks.sm',
                                                  '--format=csv,noheader,nounits'], text=True)
                temp, clock = map(int, status.strip().split(','))
                telemetry.append(dict(trial=trial + 1, path=kind, copy=copy, temp_c=temp, sm_mhz=clock))
            order = order[::-1] if trial == 0 else order[1:] + order[:1]
        summary = dict(memory_bytes={'eager': eager_memory, 'graph': graph_memory}, telemetry=telemetry)
        for (kind, copy), trials in samples.items():
            key = kind + ('_with_copy' if copy else '_no_copy')
            summary[key] = dict(**describe(np.ravel(trials)), trials=[describe(t) for t in trials],
                                **graph_trial(run[kind], static, inputs, copy, 50, events=True))
        if mode == 'tvm_w8a8':
            for kind in run:
                kernels, profile = profile_kernels(lambda _: run[kind](), static)
                summary[kind + '_profile'] = dict(kernels=kernels, **profile)
        results['modes'][mode] = summary
        del graph, output, model, ops, eager, run
    for mode in results['modes'].values():
        for copy in ('no_copy', 'with_copy'):
            for kind in ('eager', 'graph'):
                key = kind + '_' + copy
                mode[key]['speedup_vs_matched_torch_fp16'] = (results['modes']['torch_fp16'][key]['median_ms']
                                                               / mode[key]['median_ms'])
            graph_time = mode['graph_' + copy]
            graph_time['speedup_vs_own_eager'] = mode['eager_' + copy]['median_ms'] / graph_time['median_ms']
    write_json(OUT / 'tiny_cuda_graph_benchmark.json', results)
    for mode, summary in results['modes'].items():
        log_benchmark(results['gpu'], static.shape[0], mode, 'CUDA Graph, input copy outside timer',
                      summary['graph_no_copy'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['accuracy', 'benchmark', 'graph-benchmark', 'graph-accuracy'])
    args = parser.parse_args()
    action = args.action
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler()])
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    assert file_hash(CHECKPOINT_DIR / CHECKPOINT) == CHECKPOINT_SHA256 and csms6s.WITH_SELECTIVESCAN_OFLEX
    gemms = load_runtime()
    logging.info('%s kernel=%s torch=%s CUDA=%s TVM=%s build=%s', action, platform.release(),
                 torch.__version__, torch.version.cuda, tvm.__version__, tvm.support.libinfo())
    with torch.inference_mode(), tvm_ffi.use_torch_stream():
        if action == 'graph-accuracy':
            graph_accuracy(gemms)
        elif action == 'graph-benchmark':
            graph_benchmark(gemms)
        elif action == 'accuracy':
            accuracy(gemms)
        else:
            benchmark(gemms)
