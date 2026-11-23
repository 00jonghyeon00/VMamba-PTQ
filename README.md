# VMamba-PTQ

Static W8A8 PTQ and GELU LUT evaluation for VMamba-Tiny, Small and Base. The TVM INT8 inference and CUDA Graph benchmarks target Tiny on RTX 5090 (sm_120), batch 32. Batch 1 triggers a TVM stride check in the original and public INT8 paths.

## Runtime inputs

| Setting | Default | Contents |
|---|---|---|
| `VMAMBA_ROOT` | `third_party/VMamba` | Separate official Git checkout at `2ed52ead062a51a64521ed3871d52914bf532876` |
| `IMAGENET_ROOT` | `data/imagenet` | ImageNet-1K `train/` and `val/` class folders |
| `VMAMBA_CHECKPOINT_DIR` | `checkpoints/` | Official `%23v2cls` checkpoints listed in the evaluation script |
| `VMAMBA_RESULTS_DIR` | `results/` | Local PTQ calibration, metrics and benchmark outputs |
| `VMAMBA_TVM_LIBDIR` | required for TVM | CUDA 12 libraries `libtvm_runtime_cuda12.so` and `libtvm_cublas12.so` |

The validated classification environment uses Python 3.10, PyTorch 2.7.1+cu128, torchvision 0.22.1, timm 0.4.12, Triton 3.3.1, fvcore, yacs, einops, NumPy, Pillow, and the upstream `selective_scan_cuda_oflex` extension. TVM also requires Apache TVM 0.25.0.post1, apache-tvm-ffi 0.1.12, a CUDA 12.8-compatible runtime and cuBLAS, and NVCC with a compatible host compiler. The validated TVM environment used `TVM_CUDA_COMPILE_MODE=nvcc`. The benchmark uses `nvidia-smi` and PyTorch CUDA profiling.

Run modules from this repository root. `python -m scripts.eval_ptq --model tiny` writes the Tiny FP16 baseline, W8A32/W8A8 results and frozen activation calibration. Run again with `--gelu-lut` to generate Tiny LUT ranges. `--model small` and `--model base` each use their own checkpoint and calibration. The models share the same seeded 512-image train list.

With the Tiny calibration and LUT ranges available, use `python -m tvm_infer.benchmark graph-benchmark` for the model and `python -m scripts.benchmark_quant_ops` for the operator benchmark. [Upstream VMamba](https://github.com/MzeroMiko/VMamba/tree/2ed52ead062a51a64521ed3871d52914bf532876) · [Third-party notices](third_party/NOTICES.md)
