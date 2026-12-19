# VMamba-PTQ

**VMamba의 효율적 경량화 추론을 위한 사후 양자화**

임종현, 임창훈 (건국대학교) · 2026년 대한전자공학회 하계학술대회 · [Paper (PDF)](https://drive.google.com/file/d/1kGRpqt65f5PzSb2Hxvq0o0fUXgkqrnvF/view?usp=sharing)

## Installation

```bash
conda create -n vmamba-ptq -c nvidia/label/cuda-12.8.0 \
    python=3.10 pip setuptools wheel cuda-toolkit=12.8.0
conda activate vmamba-ptq

pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install timm==0.4.12 triton==3.3.1 numpy==1.26.4 pillow==12.3.0 \
    fvcore==0.1.5.post20221221 yacs==0.1.8 einops==0.8.2 pyyaml ninja packaging
```

<details>
<summary>Ubuntu 26.04 and CUDA build notes</summary>

On Ubuntu 26.04, use GCC 14 and a glibc 2.39 sysroot for CUDA 12.8.

```bash
sudo apt install gcc-14 g++-14
conda create -p "$CONDA_PREFIX/opt/cuda-sysroot" --override-channels \
    -c conda-forge sysroot_linux-64=2.39

export CC=gcc-14 CXX=g++-14
export NVCC_PREPEND_FLAGS="-Xcompiler=--sysroot=$CONDA_PREFIX/opt/cuda-sysroot/x86_64-conda-linux-gnu/sysroot"
```

If Selective Scan cannot find `cuda_runtime.h`, set the Conda header path and retry the install.

```bash
export CUDA_INC_PATH="$CONDA_PREFIX/targets/x86_64-linux/include"
```

</details>

Build Selective Scan from [VMamba](https://github.com/MzeroMiko/VMamba).

```bash
git clone https://github.com/MzeroMiko/VMamba.git third_party/VMamba
git -C third_party/VMamba checkout --detach 2ed52ead062a51a64521ed3871d52914bf532876
MAX_JOBS=2 pip install --no-build-isolation --no-deps ./third_party/VMamba/kernels/selective_scan
```

## ImageNet Evaluation

- Place ImageNet-1K in `data/imagenet/` with `train/` and `val/` subdirectories.
- Download the [Tiny](https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm1_tiny_0230s_ckpt_epoch_264.pth), [Small](https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm_small_0229_ckpt_epoch_222.pth) or [Base](https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls/vssm_base_0229_ckpt_epoch_237.pth) checkpoint to `checkpoints/`.

```bash
python -m scripts.eval_ptq --model tiny --mode fp16
python -m scripts.eval_ptq --model tiny --mode w8a8
python -m scripts.eval_ptq --model tiny --mode w8a8_gelu_lut
```

## TVM Benchmark

Run the Tiny `w8a8_gelu_lut` evaluation first to generate the calibration files.

<details>
<summary>TVM setup for CUDA 12.8</summary>

Set up the benchmark shell in Bash.

```bash
export CUDA_HOME="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VMAMBA_TVM_LIBDIR="$CONDA_PREFIX/opt/vmamba-tvm"
export PYTHONPATH="$VMAMBA_TVM_LIBDIR/python${PYTHONPATH:+:$PYTHONPATH}"
export TVM_CUDA_COMPILE_MODE=nvcc
export NVCC_PREPEND_FLAGS="-ccbin ${CXX:-g++}${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"
```

Build the CUDA runtime and cuBLAS libraries once in the same shell.

```bash
tvm_python="$VMAMBA_TVM_LIBDIR/python"
tvm_source="$VMAMBA_TVM_LIBDIR/source"
mkdir -p "$VMAMBA_TVM_LIBDIR"

pip install --target "$tvm_python" --no-deps \
    apache-tvm==0.25.0.post1 apache-tvm-ffi==0.1.12 ml-dtypes==0.5.3
git clone --branch v0.25.0.post1 --depth 1 https://github.com/apache/tvm.git "$tvm_source"
test "$(git -C "$tvm_source" rev-parse HEAD)" = b3e249b7d75f8f3bc7cbee48188d3c80ae323437

tvm_lib="$tvm_python/tvm/lib"
ffi_dir="$tvm_python/tvm_ffi"
cuda_target="$CUDA_HOME/targets/x86_64-linux"

(
    cd "$tvm_source" || exit 1
    flags=(-std=c++17 -O2 -fPIC -shared
           -Iinclude -I"$ffi_dir/include" -I"$cuda_target/include"
           -L"$tvm_lib" -L"$ffi_dir/lib" -L"$CUDA_HOME/lib"
           -L"$cuda_target/lib/stubs"
           -Wl,-rpath,"$tvm_lib:$ffi_dir/lib:$CUDA_HOME/lib")

    "${CXX:-g++}" "${flags[@]}" src/backend/cuda/runtime/*.cc src/runtime/vm/cuda/*.cc \
        -ltvm_runtime -ltvm_ffi -lcudart -lcuda \
        -o "$VMAMBA_TVM_LIBDIR/libtvm_runtime_cuda12.so"

    "${CXX:-g++}" "${flags[@]}" src/runtime/extra/contrib/cublas/{cublas,cublas_utils}.cc \
        -ltvm_runtime -ltvm_ffi -lcudart -lcublas -lcublasLt \
        -o "$VMAMBA_TVM_LIBDIR/libtvm_cublas12.so"
)
```

</details>

VMamba-Tiny on RTX 5090, batch size 32.

```bash
python -m tvm_infer.benchmark graph-benchmark  # Full model
python -m scripts.benchmark_quant_ops         # GEMM only
```

[Third-party notices](third_party/NOTICES.md)
