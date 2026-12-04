# VMamba-PTQ

**Post-Training Quantization for Efficient Lightweight VMamba Inference**

Jonghyeon Lim, Changhoon Yim

2026 IEIE Summer Conference

[Conference Program](https://conf.theieie.org/2026s/download/session_program_20260602.pdf#page=19)

## Installation

```bash
conda create -n vmamba-ptq -c nvidia/label/cuda-12.8.0 python=3.10 pip setuptools wheel cuda-toolkit=12.8.0
conda activate vmamba-ptq

pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

pip install timm==0.4.12 triton==3.3.1 numpy==1.26.4 pillow==12.3.0 fvcore==0.1.5.post20221221 yacs==0.1.8 einops==0.8.2 pyyaml ninja packaging
```

<details>
<summary>Ubuntu 26.04 (glibc 2.43)</summary>

```bash
sudo apt install gcc-14 g++-14

conda create -p "$CONDA_PREFIX/opt/cuda-sysroot" --override-channels -c conda-forge sysroot_linux-64=2.39
export NVCC_PREPEND_FLAGS="-Xcompiler=--sysroot=$CONDA_PREFIX/opt/cuda-sysroot/x86_64-conda-linux-gnu/sysroot"
```

</details>

Clone VMamba and install Selective Scan. [Third-party notices](third_party/NOTICES.md)

```bash
export CUDA_HOME="$CONDA_PREFIX"
export CC="$(command -v gcc-14)"
export CXX="$(command -v g++-14)"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

git clone https://github.com/MzeroMiko/VMamba.git third_party/VMamba
git -C third_party/VMamba checkout --detach 2ed52ead062a51a64521ed3871d52914bf532876

export VMAMBA_ROOT="$PWD/third_party/VMamba"

CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}" \
    MAX_JOBS=2 pip install --no-build-isolation --no-deps "$VMAMBA_ROOT/kernels/selective_scan"
```

Set the ImageNet-1K root containing `train/` and `val/`, then download the pretrained checkpoints.

```bash
export IMAGENET_ROOT="$PWD/data/imagenet"
export VMAMBA_CHECKPOINT_DIR="$PWD/checkpoints"
export VMAMBA_RESULTS_DIR="$PWD/results"

mkdir -p "$VMAMBA_CHECKPOINT_DIR"

release="https://github.com/MzeroMiko/VMamba/releases/download/%23v2cls"

for checkpoint in \
    vssm1_tiny_0230s_ckpt_epoch_264.pth \
    vssm_small_0229_ckpt_epoch_222.pth \
    vssm_base_0229_ckpt_epoch_237.pth; do
    curl -fL "$release/$checkpoint" -o "$VMAMBA_CHECKPOINT_DIR/$checkpoint"
done
```

## Evaluation

```bash
python -m scripts.eval_ptq --model tiny --mode fp16 --batch-size 32
python -m scripts.eval_ptq --model tiny --mode w8a8 --batch-size 32
python -m scripts.eval_ptq --model tiny --mode w8a8_gelu_lut --batch-size 32
```

## TVM Benchmark

<details>
<summary>Build TVM with CUDA 12.8</summary>

```bash
export VMAMBA_TVM_LIBDIR="$CONDA_PREFIX/opt/vmamba-tvm"

tvm_python="$VMAMBA_TVM_LIBDIR/python"
tvm_source="$VMAMBA_TVM_LIBDIR/source"

mkdir -p "$VMAMBA_TVM_LIBDIR"

pip install --target "$tvm_python" --no-deps \
    apache-tvm==0.25.0.post1 apache-tvm-ffi==0.1.12 ml-dtypes==0.5.3

git clone --branch v0.25.0.post1 --depth 1 \
    https://github.com/apache/tvm.git "$tvm_source"

test "$(git -C "$tvm_source" rev-parse HEAD)" = b3e249b7d75f8f3bc7cbee48188d3c80ae323437

tvm_lib="$tvm_python/tvm/lib"
ffi_dir="$tvm_python/tvm_ffi"
cuda_target="$CUDA_HOME/targets/x86_64-linux"

(
    cd "$tvm_source"

    flags=(-std=c++17 -O2 -fPIC -shared
           -Iinclude -I"$ffi_dir/include" -I"$cuda_target/include"
           -L"$tvm_lib" -L"$ffi_dir/lib" -L"$CUDA_HOME/lib"
           -L"$cuda_target/lib/stubs"
           -Wl,-rpath,"$tvm_lib:$ffi_dir/lib:$CUDA_HOME/lib")

    "$CXX" "${flags[@]}" src/backend/cuda/runtime/*.cc src/runtime/vm/cuda/*.cc \
        -ltvm_runtime -ltvm_ffi -lcudart -lcuda \
        -o "$VMAMBA_TVM_LIBDIR/libtvm_runtime_cuda12.so"

    "$CXX" "${flags[@]}" src/runtime/extra/contrib/cublas/{cublas,cublas_utils}.cc \
        -ltvm_runtime -ltvm_ffi -lcudart -lcublas -lcublasLt \
        -o "$VMAMBA_TVM_LIBDIR/libtvm_cublas12.so"
)

export PYTHONPATH="$tvm_python${PYTHONPATH:+:$PYTHONPATH}"
export TVM_CUDA_COMPILE_MODE=nvcc
export NVCC_PREPEND_FLAGS="-ccbin $CXX${NVCC_PREPEND_FLAGS:+ $NVCC_PREPEND_FLAGS}"
```

</details>

Tested on an NVIDIA RTX 5090 with VMamba-Tiny (batch size 32).

```bash
python -m tvm_infer.benchmark graph-benchmark
python -m scripts.benchmark_quant_ops
```
