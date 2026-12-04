from collections import Counter
from functools import partial
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import tvm_ffi
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, Subset

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_ptq import load_checkpoint, load_model, model_config
from data.build import build_dataset
from tvm_infer.benchmark import capture_forward, forward, load_calibration
from tvm_infer.compile import load_runtime
from tvm_infer.ops import configure

MODES = ('PyTorch FP16', 'TVM FP16', 'TVM INT8')
TRIALS, REPS = 3, 200


def compute_symbol(symbol):
    name = symbol.lower()
    if any(token in name for token in ('gemm', 'fprop', 'conv2d_c1_k1')):
        return True
    if any(token in name for token in ('memset', 'functor_add', 'copy_kernel', 'precompute_indices',
                                       'nchwtonhwc', 'nhwctonchw', 'tensortransform')):
        return False
    raise ValueError(f'Unclassified compute-path kernel: {symbol}')


def kernel_time(graph):
    for _ in range(50):
        graph.replay()
    torch.cuda.synchronize()
    trials = []
    for _ in range(TRIALS):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(REPS):
                graph.replay()
            torch.cuda.synchronize()
        counts = Counter()
        duration = 0.
        for event in prof.events():
            if event.device_type == torch.autograd.DeviceType.CUDA and compute_symbol(event.name):
                counts[event.name] += 1
                duration += event.device_time_total
        if not counts or any(n % REPS for n in counts.values()):
            raise RuntimeError(f'Incomplete compute kernel profile: {counts}')
        trials.append(duration / REPS)
    return median(trials) / 1000


def prepare_compute(op, x):
    args = []
    matmul = op.matmul

    def remember(*call):
        args.extend(call)
        return matmul(*call)

    # Capture the actual packed operands and accumulator, including weight-first SS2D calls.
    with patch.object(op, 'matmul', remember):
        op(x)
    assert len(args) == 5
    lhs, rhs, acc = args[:3]
    assert op.weight.data_ptr() in (lhs.data_ptr(), rhs.data_ptr())
    assert lhs.dtype == rhs.dtype == (torch.int8 if op.integer else torch.float16)
    assert acc.dtype == (torch.int32 if op.integer else torch.float32)

    def compute(_):
        matmul(*args)
        return acc
    return compute


def native_compute(op, weight, module):
    weight = weight.half()
    if op.special:
        return partial(F.conv1d, weight=weight.view(-1, weight.shape[-1], 1), groups=op.groups)
    bias = module.bias.half() if module.bias is not None else None
    if op.head:
        return partial(F.linear, weight=weight, bias=bias)
    return partial(F.conv2d, weight=weight.reshape(op.outputs, -1, op.k, op.k), bias=bias,
                   stride=op.stride, padding=op.pad)


def main():
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = True
    config = model_config('tiny')
    state = load_checkpoint('tiny')
    stats, gelu = load_calibration(config)
    gemms = load_runtime()
    dataset, classes = build_dataset(False, config)
    assert len(dataset) == 50000 and classes == 1000
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:32].tolist()
    images, _ = next(iter(DataLoader(Subset(dataset, indices), batch_size=32, num_workers=4)))
    images = images.cuda()
    sites = {}

    def record(name, target, module, op):
        if op.depthwise:
            return op

        def save_input(x):
            sites[name] = (x, target['parameter'], module, op)
            return op(x)
        return save_input

    integer = load_model(config, state)
    configure(integer, 'tvm_w8a8', stats, gelu, gemms, record)
    forward(integer, images)
    torch.cuda.synchronize()
    assert len(sites) == 90
    half = load_model(config, state)
    # Select native cuDNN kernels at the full model's input shapes.
    forward(half, images)
    fp_ops = configure(half, 'tvm_fp16', stats, gelu, gemms)

    totals = dict.fromkeys(MODES, 0.)
    for i, (name, (x, weight, module, op)) in enumerate(sites.items()):
        for mode in MODES[i % 3:] + MODES[:i % 3]:
            if mode == 'PyTorch FP16':
                fn, operand = native_compute(op, weight, module), x.half()
            else:
                fn = prepare_compute(fp_ops[name] if mode == 'TVM FP16' else op, x)
                operand = x
            graph, output = capture_forward(fn, operand)
            totals[mode] += kernel_time(graph)
            del graph, output

    print(f'Pure GEMM Compute ({len(sites)} ops)\n')
    for mode, elapsed in totals.items():
        print(f'{mode + ":":14} {elapsed:.3f} ms')
    print(f"\nINT8 GEMM speedup (vs PyTorch FP16): {totals['PyTorch FP16'] / totals['TVM INT8']:.2f}x")


if __name__ == '__main__':
    with torch.inference_mode(), tvm_ffi.use_torch_stream():
        main()
