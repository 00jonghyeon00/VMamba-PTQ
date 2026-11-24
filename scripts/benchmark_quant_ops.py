import csv
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import tvm_ffi
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.data import DataLoader, Subset

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vmamba_imports import CHECKPOINT_DIR, RESULTS
from tvm_infer.benchmark import (CHECKPOINT, CHECKPOINT_SHA256, OUT, build_dataset, capture_forward,
                                 config, errors, file_hash, forward, load_runtime, make_model, write_json)
from tvm_infer.ops import Projection

MODES = ('native_fp16', 'tvm_fp16', 'tvm_int8')
TRIALS, REPS = 3, 200


def telemetry():
    fields = 'temperature.gpu,clocks.sm,utilization.gpu'
    values = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=' + fields,
                                      '--format=csv,noheader,nounits'], text=True)
    return dict(zip(('temperature_c', 'sm_mhz', 'utilization_pct'), map(int, values.split(','))))


def trace(run):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        run()
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix='.json') as f:
        p.export_chrome_trace(f.name)
        return json.loads(Path(f.name).read_text())['traceEvents']


def gpu_events(events):
    return [e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]


def forward_attribution(model, images, names):
    events = trace(lambda: forward(model, images))
    scopes = [e for e in events if e.get('cat') == 'user_annotation' and e['name'].startswith('projection/')]
    assert Counter(e['name'][11:] for e in scopes) == Counter(list(names))
    owners = {}
    for e in events:
        if e.get('cat') in ('cuda_runtime', 'cuda_driver') and 'correlation' in e.get('args', {}):
            for scope in scopes:
                if scope['tid'] == e['tid'] and scope['ts'] <= e['ts'] < scope['ts'] + scope['dur']:
                    owners[e['args']['correlation']] = scope['name'][11:]
                    break
    kernels = defaultdict(Counter)
    for e in gpu_events(events):
        name = owners.get(e['args']['correlation'])
        if name is not None:
            kernels[name][e['name']] += e['dur']
    assert set(kernels) == set(names), set(names) - set(kernels)
    return kernels


def scoped(name, fn):
    def measured(*args, **kwargs):
        with record_function('projection/' + name):
            return fn(*args, **kwargs)
    return measured


def native_attribution(model, names, images):
    conv1d = F.conv1d
    grouped = {}
    with ExitStack() as stack:
        for name in names:
            if name.endswith(('x_proj_weight', 'dt_projs_weight')):
                grouped[model.get_parameter(name).data_ptr()] = scoped(name, conv1d)
            else:
                mod = model.get_submodule(name)
                stack.enter_context(patch.object(mod, 'forward', scoped(name, mod.forward)))

        def group_conv(x, weight, *args, **kwargs):
            return grouped[weight.data_ptr()](x, weight, *args, **kwargs)

        stack.enter_context(patch.object(F, 'conv1d', group_conv))
        return forward_attribution(model, images, names)


def summaries(samples):
    values = np.asarray(samples)
    return dict(median_us=float(np.median(values)), mean_us=float(np.mean(values)),
                p95_us=float(np.percentile(values, 95)), trials_median_us=np.median(values, axis=1).tolist())


def replay_times(graph):
    walls, spans = [], []
    for _ in range(50):
        graph.replay()
    torch.cuda.synchronize()
    for _ in range(TRIALS):
        trial = []
        for _ in range(REPS):
            start = time.perf_counter_ns()
            graph.replay()
            torch.cuda.synchronize()
            trial.append((time.perf_counter_ns() - start) / 1000)
        walls.append(trial)
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(REPS)]
    for _ in range(TRIALS):
        for begin, end in pairs:
            begin.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        spans.append([begin.elapsed_time(end) * 1000 for begin, end in pairs])
    return dict(wall=summaries(walls), stream=summaries(spans))


def kernel_times(graph):
    def replays():
        for _ in range(REPS):
            graph.replay()
    trials = []
    for _ in range(TRIALS):
        times = defaultdict(list)
        for e in gpu_events(trace(replays)):
            times[e['name']].append(e['dur'])
        assert times and all(len(v) % REPS == 0 for v in times.values())
        trials.append({k: sum(v)/REPS for k, v in times.items()})
    assert trials[0].keys() == trials[1].keys() == trials[2].keys()
    return {k: [t[k] for t in trials] for k in trials[0]}


def capture_call(fn, x):
    graph, output = capture_forward(fn, x)
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def prepare_compute(op, x):
    args = []
    matmul = op.matmul

    def remember(*call):
        args.extend(call)
        return matmul(*call)

    # Keep the actual packed activation, weight and accumulator alive for the compute-only graph.
    with patch.object(op, 'matmul', remember):
        op(x)
    assert len(args) == 5
    def compute(_):
        matmul(*args)
        return args[2]
    # Channel-major SS2D calls cuBLAS with the weight on the left.
    lhs, rhs = args[:2]
    packed, weight = (rhs, lhs) if lhs.data_ptr() == op.weight.data_ptr() else (lhs, rhs)
    assert weight.data_ptr() == op.weight.data_ptr()
    return compute, dict(input_dtype=str(packed.dtype), weight_dtype=str(weight.dtype),
                         accumulator_dtype=str(args[2].dtype), packed_shape=list(packed.shape))


def tensor_info(x):
    return dict(shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype), device=str(x.device))


def group_name(name, op, target):
    if op.special:
        return 'SS2D dt' if name.endswith('dt_projs_weight') else 'SS2D x'
    if op.depthwise:
        return 'Depthwise Conv2d'
    return 'Classifier' if op.head else target['kind']


def full_call(fn, op, raw):
    if raw.ndim == 4 and op.special:
        return fn(raw.contiguous().view(raw.shape[0], -1, raw.shape[-1]))
    return fn(raw)


def compute_symbol(symbol):
    if any(token in symbol.lower() for token in ('gemm', 'fprop', 'conv2d_c1_k1')):
        return True
    if any(token in symbol.lower() for token in ('memset', 'functor_add', 'copy_kernel', 'precompute_indices',
                                                  'nchwtonhwc', 'nhwctonchw', 'tensortransform')):
        return False
    raise ValueError(f'Unclassified compute-path kernel: {symbol}')


def save_results(data):
    rows = []
    for name, layer in data['layers'].items():
        modes = layer['modes']
        row = dict(name=name, group=layer['group'])
        for field in ('input', 'full_path_input', 'output'):
            for key, value in layer[field].items():
                row[field + '_' + key] = value
        row.update(weight_shape=layer['weight_shape'], activation_scale=layer['scale'],
                   activation_zero_point=layer['zero_point'])
        for mode, result in modes.items():
            kernels = result.get('compute_kernels_us', {})
            core = [times for symbol, times in kernels.items() if compute_symbol(symbol)]
            if kernels and not core:
                raise ValueError((name, mode, list(kernels)))
            row[mode + '_compute_us'] = float(np.median(np.sum(core, axis=0))) if core else None
            for clock in ('wall', 'stream'):
                row[mode + '_full_' + clock + '_us'] = result['full'][clock]['median_us']
        native_core = {k for k in modes['native_fp16']['compute_kernels_us'] if compute_symbol(k)}
        assert native_core.issubset(layer['forward_kernels_us']['native_fp16']), name
        parts = modes['tvm_int8']['full_kernels_us']
        if 'gemm' in modes['tvm_int8']:
            gemm = modes['tvm_int8']['gemm']
            assert gemm['input_dtype'] == gemm['weight_dtype'] == 'torch.int8'
            assert gemm['accumulator_dtype'] == 'torch.int32'
            assert any('i16832gemm_s8' in k for k in parts)
        else:
            assert 'depthwise_kernel' in parts
        for key, suffix in [('pack', 'pack_kernel'), ('dequant', 'finish_kernel'), ('fused_dw', 'depthwise_kernel')]:
            times = [v for k, v in parts.items() if k.endswith(suffix)]
            row[key + '_us'] = float(np.median(np.sum(times, axis=0))) if times else None
        for mode, kernels in layer['forward_kernels_us'].items():
            row[mode + '_in_forward_us'] = sum(kernels.values())
        row['full_speedup'] = row['native_fp16_full_wall_us']/row['tvm_int8_full_wall_us']
        row['pure_speedup'] = (row['native_fp16_compute_us']/row['tvm_int8_compute_us']
                               if row['tvm_int8_compute_us'] is not None else None)
        row['fp16_vs_int8_rmse'] = modes['native_fp16']['vs_tvm_int8']['rmse']
        row['fp16_vs_int8_max_abs'] = modes['native_fp16']['vs_tvm_int8']['max_abs']
        row['replay_vs_int8_max_abs'] = modes['tvm_int8']['vs_tvm_int8']['max_abs']
        rows.append(row)
    assert len(rows) == 104 and sum(r['tvm_int8_compute_us'] is not None for r in rows) == 90
    with (OUT / 'quant_ops_by_layer.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    by_group = {}
    for group in ['all'] + sorted({r['group'] for r in rows}):
        group_rows = [r for r in rows if group == 'all' or r['group'] == group]
        paired = [r for r in group_rows if r['pure_speedup'] is not None]
        entry = dict(sites=len(group_rows), paired_compute_sites=len(paired))
        for mode in MODES:
            entry[mode + '_paired_compute_ms'] = sum(r[mode+'_compute_us'] for r in paired)/1000 if paired else None
            entry[mode + '_sum_full_wall_ms'] = sum(r[mode+'_full_wall_us'] for r in group_rows)/1000
        for mode in ('native_fp16', 'tvm_int8'):
            entry[mode + '_attributed_forward_ms'] = sum(r[mode+'_in_forward_us'] for r in group_rows)/1000
        by_group[group] = entry
    data['groups'] = by_group
    data['protocol'] = dict(
        common_inputs='Live activations from the optimized TVM INT8 forward; same values, strides and dtype for B',
        compute='CUPTI kernel time; median of three trial means; common pure comparison covers 90 sites',
        full='One CUDA Graph replay over 104 independent operator inputs in forward order; synchronized wall',
        isolated='One graph per site; wall, CUDA event span and CUPTI profiled in separate passes',
        attribution='One eager forward per backend; GPU events correlated to launches within 104 call scopes',
        profile_unit='microseconds; kernel arrays are three trial means per invocation',
        checkpoint_sha256=CHECKPOINT_SHA256, calibration_sha256=file_hash(RESULTS / 'ptq/calibration_512.json'))
    write_json(OUT / 'quant_ops_benchmark.json', data)
    compute = by_group['all']
    print(f"Pure GEMM Compute | Model=VMamba-Tiny | GPU={data['gpu']} | Batch Size={data['batch']} | "
          f"Paired Sites={compute['paired_compute_sites']} | Sum of per-site median GPU kernel times")
    for mode, backend in zip(MODES, ('PyTorch FP16', 'TVM FP16', 'TVM INT8')):
        print(f"Backend={backend} | Compute Time={compute[mode + '_paired_compute_ms']:.3f} ms")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = True
    assert file_hash(CHECKPOINT_DIR / CHECKPOINT) == CHECKPOINT_SHA256
    json_stats = json.loads((RESULTS / 'ptq/calibration_512.json').read_text())['statistics']
    gemms = load_runtime()
    ds, classes = build_dataset(False, config())
    assert len(ds) == 50000 and classes == 1000
    indices = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:32].tolist()
    images, _ = next(iter(DataLoader(Subset(ds, indices), batch_size=32, num_workers=4)))
    images = images.cuda()
    metadata, activations, expected = {}, {}, {}
    save = False

    def inspect(name, target, mod, op):
        metadata[name] = (target, mod, op)
        def record(x):
            with record_function('projection/' + name):
                y = op(x)
            if save:
                assert name not in activations
                activations[name], expected[name] = x, y
            return y
        return record

    setup = {}
    models, operators = {}, {}
    for mode, original in zip(MODES, ('torch_fp16', 'tvm_fp16', 'tvm_w8a8')):
        torch.cuda.synchronize()
        start = time.perf_counter()
        models[mode], operators[mode] = make_model(original, gemms, inspect if mode == 'tvm_int8' else None)
        torch.cuda.synchronize()
        setup[mode] = (time.perf_counter() - start) * 1000
    assert len(metadata) == 104 and metadata.keys() == json_stats.keys()
    native, tvm_fp, integer = models.values()
    for model in models.values():
        for _ in range(50):
            forward(model, images)
    torch.cuda.synchronize()
    save = True
    forward(integer, images)
    save = False
    assert activations.keys() == expected.keys() == metadata.keys()
    attributed = {'native_fp16': native_attribution(native, metadata, images),
                  'tvm_int8': forward_attribution(integer, images, metadata)}
    print('Profiled native and INT8 forward at all 104 sites', flush=True)
    prep = {}
    for integer_weight in (False, True):
        torch.cuda.synchronize()
        start = time.perf_counter()
        copies = [Projection(t, mod, json_stats[name], gemms, integer_weight)
                  for name, (t, mod, _) in metadata.items()]
        torch.cuda.synchronize()
        prep['tvm_int8' if integer_weight else 'tvm_fp16'] = (time.perf_counter()-start)*1000
        del copies
    rows, functions = {}, defaultdict(list)
    telemetry_samples = []
    for i, (name, x) in enumerate(activations.items()):
        t, mod, op = metadata[name]
        w = t['parameter']
        raw = x
        if name.endswith('dt_projs_weight'):
            preceding = expected[name.rsplit('.', 1)[0] + '.x_proj_weight']
            raw = preceding.view(32, op.groups, -1, x.shape[-1])[:, :, :mod.dt_rank]
            assert torch.equal(raw.contiguous().reshape_as(x), x)
        if op.special:
            weight = native.get_parameter(name).view(-1, w.shape[-1], 1)
            native_fn = partial(F.conv1d, weight=weight, groups=op.groups)
            half_fn = partial(F.conv1d, weight=weight.half(), groups=op.groups)
        else:
            native_fn = native.get_submodule(name)
            # Precast only for A; B uses the unchanged native module under AMP.
            weight = native_fn.weight.half()
            bias = native_fn.bias.half() if native_fn.bias is not None else None
            if op.head:
                half_fn = partial(F.linear, weight=weight, bias=bias)
            else:
                half_fn = partial(F.conv2d, weight=weight.reshape(op.outputs, -1, op.k, op.k), bias=bias,
                                  stride=op.stride, padding=op.pad, groups=op.outputs if op.depthwise else 1)
        calls = dict(native_fp16=native_fn, tvm_fp16=operators['tvm_fp16'][name], tvm_int8=op)
        row = dict(group=group_name(name, op, t), input=tensor_info(x), full_path_input=tensor_info(raw),
                   output=tensor_info(expected[name]), weight_shape=list(w.shape), scale=op.sx, zero_point=op.zp,
                   forward_kernels_us={k: v[name] for k, v in attributed.items()}, modes={})
        assert torch.isfinite(x).all()
        for mode in MODES[i % 3:] + MODES[:i % 3]:
            fn = partial(full_call, calls[mode], op)
            functions[mode].append((fn, raw))
            graph, out = capture_call(fn, raw)
            d = errors(out, expected[name])
            row['modes'][mode] = result = dict(vs_tvm_int8=d, output=tensor_info(out), full=replay_times(graph))
            if mode == 'tvm_int8':
                assert d['max_abs'] == 0, name
                result['full_kernels_us'] = kernel_times(graph)
            del graph, out
            if mode == 'native_fp16':
                pure, arg = half_fn, x.half()
            elif op.depthwise:
                result['pure_unavailable'] = 'TVM depthwise kernel fuses accumulation, scaling, bias and FP16 store'
                continue
            else:
                pure, result['gemm'] = prepare_compute(calls[mode], x)
                arg = x
            graph, out = capture_call(pure, arg)
            result['compute_path'] = replay_times(graph)
            result['compute_kernels_us'] = kernel_times(graph)
            del graph, out
        rows[name] = row
        if i % 10 == 0:
            telemetry_samples.append(dict(layer=i+1, **telemetry()))
            print(i+1, name, flush=True)
    suite = {}
    for mode in MODES:
        def run(_):
            for fn, x in functions[mode]:
                y = fn(x)
            return y
        graph, out = capture_call(run, images)
        suite[mode] = replay_times(graph)
        del graph, out
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, batch=32, warmup=50, repetitions=REPS, trials=TRIALS,
                  image_indices=indices, calibration_images=512, calibration_runtime_ms=None,
                  model_setup_ms=setup, projection_setup_ms=prep, telemetry=telemetry_samples,
                  suite=suite, layers=rows)
    save_results(result)


if __name__ == '__main__':
    with torch.inference_mode(), tvm_ffi.use_torch_stream():
        main()
