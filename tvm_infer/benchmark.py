import argparse
import gc
import json
from functools import partial
from statistics import mean, median
import time

import torch
import tvm_ffi

from scripts.eval_ptq import file_hash, load_checkpoint, load_model, model_config, model_identity
from vmamba_imports import RESULTS
from .compile import load_runtime
from .ops import configure


def load_calibration(config):
    out = RESULTS / 'ptq'
    command = 'python -m scripts.eval_ptq --model tiny --mode w8a8_gelu_lut --batch-size 32'
    try:
        activation = json.loads((out / 'calibration_512.json').read_text())
        gelu = json.loads((out / 'gelu_lut_ranges.json').read_text())
        samples_sha256 = file_hash(out / 'calibration_samples.txt')
    except FileNotFoundError as error:
        raise FileNotFoundError(f'Missing {error.filename}. Generate Tiny calibration with {command}') from None

    source = activation.get('source', {})
    expected = dict(**model_identity('tiny', config), quantize_head=True, images=512, samples_sha256=samples_sha256)
    if (source != gelu.get('source') or not {'seed', 'batch_size', 'preprocessing'}.issubset(source)
            or any(source.get(k) != v for k, v in expected.items())):
        raise ValueError(f'Tiny calibration must match the model, checkpoint and sample list. Run {command}')
    if gelu['knots'] != 1024:
        raise ValueError('TVM requires the 1024-knot GELU LUT')
    return activation['statistics'], gelu


def forward(model, x):
    with torch.autocast('cuda', dtype=torch.float16):
        return model(x)


def capture_forward(model, static):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with tvm_ffi.use_torch_stream(torch.cuda.stream(stream)):
        for _ in range(50):
            forward(model, static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with tvm_ffi.use_torch_stream(torch.cuda.graph(graph, stream=stream)):
        assert tvm_ffi.get_raw_stream(tvm_ffi.device('cuda:0')) == stream.cuda_stream
        output = forward(model, static)
    return graph, output


def benchmark(model, static, inputs, use_graph):
    if use_graph:
        graph, output = capture_forward(model, static)
        run = graph.replay
    else:
        run = partial(forward, model, static)
    for _ in range(50):
        run()
    torch.cuda.synchronize()

    samples = []
    for _ in range(3):
        for i in range(200):
            static.copy_(inputs[i % len(inputs)])
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            run()
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns() - start) * 1e-6)
    return median(samples), len(static) * 1000 / mean(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['graph-benchmark', 'benchmark'], nargs='?', default='graph-benchmark',
                        help='Measure CUDA Graph replay (default) or eager forward')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = True

    config = model_config('tiny')
    state = load_checkpoint('tiny')
    stats, gelu = load_calibration(config)
    gemms = load_runtime()
    inputs = [torch.randn(32, 3, 224, 224, device='cuda') for _ in range(2)]
    static = inputs[0].clone()
    print(f'Model: VMamba-Tiny\nGPU: {torch.cuda.get_device_name()}\nBatch size: {len(static)}\n')
    for mode, label in [('torch_fp16', 'PyTorch FP16'), ('tvm_fp16', 'TVM FP16'), ('tvm_w8a8', 'TVM W8A8')]:
        gc.collect()
        torch.cuda.empty_cache()
        model = load_model(config, state)
        configure(model, mode, stats, gelu, gemms)
        latency, throughput = benchmark(model, static, inputs, args.action == 'graph-benchmark')
        print(f'{label + ":":14} {latency:.3f} ms   {throughput:.1f} images/s', flush=True)
        del model


if __name__ == '__main__':
    with torch.inference_mode(), tvm_ffi.use_torch_stream():
        main()
