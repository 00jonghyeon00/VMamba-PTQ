# VMamba-PTQ

## Overview

VMamba-PTQ applies static W8A8 post-training quantization to VMamba-Tiny, Small, and Base. Weights use symmetric per-output-channel INT8 quantization, and activations use asymmetric per-tensor UINT8 quantization. GELU can use a 1,024-knot lookup table with FP32 linear interpolation. The Tiny TVM path runs INT8 GEMM and depthwise convolution with INT32 accumulation, and uses VMamba's Selective Scan extension.

## Requirements

The validated setup is Linux x86-64 with an NVIDIA RTX 5090, Python 3.10, PyTorch 2.7.1+cu128, torchvision 0.22.1, CUDA Toolkit 12.8, and GCC/G++ 14. An NVIDIA driver and `gcc-14` and `g++-14` on `PATH` are required. Start in the VMamba-PTQ repository root and use Bash.

```bash
conda create -n vmamba-ptq -c nvidia/label/cuda-12.8.0 python=3.10 pip setuptools wheel cuda-toolkit=12.8.0
conda activate vmamba-ptq
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install timm==0.4.12 triton==3.3.1 numpy==1.26.4 pillow==12.3.0 fvcore==0.1.5.post20221221 yacs==0.1.8 einops==0.8.2 pyyaml ninja packaging

export CUDA_HOME="$CONDA_PREFIX"
export CC="$(command -v gcc-14)" CXX="$(command -v g++-14)"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

On Ubuntu 26.04, CUDA 12.8 math declarations conflict with the host glibc 2.43 headers. Use a separate glibc 2.39 sysroot for NVCC's host compiler on this system.

```bash
conda create -p "$CONDA_PREFIX/opt/cuda-sysroot" --override-channels -c conda-forge sysroot_linux-64=2.39
export NVCC_PREPEND_FLAGS="-Xcompiler=--sysroot=$CONDA_PREFIX/opt/cuda-sysroot/x86_64-conda-linux-gnu/sysroot"
```

Build Selective Scan from the pinned VMamba checkout below. The TVM workflow also requires a separate CUDA 12.8 build of the TVM CUDA runtime and cuBLAS integration. [PyTorch CUDA wheels](https://pytorch.org/get-started/previous-versions/#v271) · [Third-party notices](third_party/NOTICES.md)

## VMamba

```bash
git clone https://github.com/MzeroMiko/VMamba.git third_party/VMamba
git -C third_party/VMamba checkout --detach 2ed52ead062a51a64521ed3871d52914bf532876
export VMAMBA_ROOT="$PWD/third_party/VMamba"

CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}" \
  MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps "$VMAMBA_ROOT/kernels/selective_scan"
python -c 'import torch; import selective_scan_cuda_oflex; print(torch.cuda.get_device_name(0))'
```

Set `VMAMBA_ROOT` to reuse an external checkout at the same commit. [Pinned VMamba source](https://github.com/MzeroMiko/VMamba/tree/2ed52ead062a51a64521ed3871d52914bf532876)

## Dataset

Arrange ImageNet-1K as class folders for both splits, using matching WordNet class names.

```text
imagenet/
├── train/
│   └── n01440764/
│       └── image.JPEG
└── val/
    └── n01440764/
        └── image.JPEG
```

```bash
export IMAGENET_ROOT="$PWD/data/imagenet"
export VMAMBA_CHECKPOINT_DIR="$PWD/checkpoints"
export VMAMBA_RESULTS_DIR="$PWD/results"
```

Adjust these paths to your local data, checkpoint, and results directories. PTQ uses a seeded list of 512 training images with the official validation transforms. Accuracy uses all 50,000 validation images. The commands below use batch 32 for both calibration and evaluation. The original research runs used 128. Changing the batch size can change AMP activations and the resulting calibration ranges.

## ImageNet Classification

Download the checkpoints used below. The evaluator verifies the checkpoint SHA256 for the selected model and loads its state dict with `strict=True`. [Official VMamba classification release](https://github.com/MzeroMiko/VMamba/releases/tag/%23v2cls)

```bash
mkdir -p "$VMAMBA_CHECKPOINT_DIR"
release='https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls'
for checkpoint in vssm1_tiny_0230s_ckpt_epoch_264.pth vssm_small_0229_ckpt_epoch_222.pth vssm_base_0229_ckpt_epoch_237.pth; do
  curl -fL "$release/$checkpoint" -o "$VMAMBA_CHECKPOINT_DIR/$checkpoint"
done
```

Tiny runs FP16, then W8A8 with frozen activation calibration, then W8A8 + GELU LUT using that calibration. The second command also evaluates W8A32, and the third includes a GELU LUT-only control.

```bash
config=classification/configs/vssm/vmambav2v_tiny_224.yaml
checkpoint=vssm1_tiny_0230s_ckpt_epoch_264.pth
python -m scripts.eval_ptq --model tiny --batch-size 32 --config "$config" --checkpoint "$checkpoint" --fp16-only
python -m scripts.eval_ptq --model tiny --batch-size 32 --config "$config" --checkpoint "$checkpoint"
python -m scripts.eval_ptq --model tiny --batch-size 32 --config "$config" --checkpoint "$checkpoint" --gelu-lut
```

On a fresh results directory, the Small and Base commands each evaluate FP16, W8A8, and W8A8 + GELU LUT. The `--fp16-only` flag can also run either FP16 baseline separately. CUDA runs that share a model's baseline or calibration should use the same batch size. Start a fresh results directory to repeat completed PTQ runs.

```bash
python -m scripts.eval_ptq --model small --batch-size 32 \
  --config classification/configs/vssm/vmambav2_small_224.yaml \
  --checkpoint vssm_small_0229_ckpt_epoch_222.pth

python -m scripts.eval_ptq --model base --batch-size 32 \
  --config classification/configs/vssm/vmambav2_base_224.yaml \
  --checkpoint vssm_base_0229_ckpt_epoch_237.pth
```

Each completed evaluation prints the model, quantization mode, image count, Top-1, and Top-5. Calibration and metrics are written under `$VMAMBA_RESULTS_DIR/ptq`. Relative config and checkpoint paths are resolved against `VMAMBA_ROOT` and `VMAMBA_CHECKPOINT_DIR` respectively. Both options also accept absolute paths.

## TVM Inference

Use the Tiny calibration and 1,024-knot GELU ranges from the classification commands. The validated TVM setup combines the Apache TVM 0.25.0.post1 wheel and TVM FFI 0.1.12 with two CUDA 12.8 libraries built from the matching TVM source. The following manual build uses the Linux x86-64 Conda Toolkit layout. The CUDA stub is available to the linker, and execution uses the NVIDIA driver's CUDA library. [Pinned Apache TVM source](https://github.com/apache/tvm/tree/b3e249b7d75f8f3bc7cbee48188d3c80ae323437)

```bash
export VMAMBA_TVM_LIBDIR="$CONDA_PREFIX/opt/vmamba-tvm"
tvm_python="$VMAMBA_TVM_LIBDIR/python"
tvm_source="$VMAMBA_TVM_LIBDIR/source"
mkdir -p "$VMAMBA_TVM_LIBDIR"
python -m pip install --target "$tvm_python" --no-deps \
  apache-tvm==0.25.0.post1 apache-tvm-ffi==0.1.12 ml-dtypes==0.5.3
git clone --branch v0.25.0.post1 --depth 1 https://github.com/apache/tvm.git "$tvm_source"
test "$(git -C "$tvm_source" rev-parse HEAD)" = b3e249b7d75f8f3bc7cbee48188d3c80ae323437

tvm_lib="$tvm_python/tvm/lib"
ffi_dir="$tvm_python/tvm_ffi"
cuda_target="$CUDA_HOME/targets/x86_64-linux"
(
  cd "$tvm_source"
  flags=(-std=c++17 -O2 -fPIC -shared -Iinclude -I"$ffi_dir/include" -I"$cuda_target/include"
         -L"$tvm_lib" -L"$ffi_dir/lib" -L"$CUDA_HOME/lib" -L"$cuda_target/lib/stubs"
         -Wl,-rpath,"$tvm_lib:$ffi_dir/lib:$CUDA_HOME/lib")
  "$CXX" "${flags[@]}" src/backend/cuda/runtime/*.cc src/runtime/vm/cuda/*.cc \
    -ltvm_runtime -ltvm_ffi -lcudart -lcuda -o "$VMAMBA_TVM_LIBDIR/libtvm_runtime_cuda12.so"
  "$CXX" "${flags[@]}" src/runtime/extra/contrib/cublas/{cublas,cublas_utils}.cc \
    -ltvm_runtime -ltvm_ffi -lcudart -lcublas -lcublasLt -o "$VMAMBA_TVM_LIBDIR/libtvm_cublas12.so"
)
export PYTHONPATH="$tvm_python${PYTHONPATH:+:$PYTHONPATH}"
export TVM_CUDA_COMPILE_MODE=nvcc
export NVCC_PREPEND_FLAGS="-ccbin $CXX${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"
```

Run the end-to-end CUDA Graph benchmark and the operator benchmark from the repository root. Both use batch 32. Batch 1 currently fails a TVM stride check.

```bash
# End-to-end model latency and throughput
python -m tvm_infer.benchmark graph-benchmark

# Compute-only GEMM comparison and quantized operator profiles
python -m scripts.benchmark_quant_ops
```

The end-to-end summary prints model, backend, GPU, batch size, synchronized median/mean/P95 latency, and images per second. The **Pure GEMM Compute** summary reports sums of profiled GPU kernel times at the 90 paired compute sites using prepared operands. Benchmark files are written under `$VMAMBA_RESULTS_DIR/tvm`.
