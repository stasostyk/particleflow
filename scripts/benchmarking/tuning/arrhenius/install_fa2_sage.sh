#!/bin/bash

# Build FlashAttention 2 and SageAttention 2 for GH200 (neither has ARM64 wheels), each
# into its own directory: envs/fa2/sm90 and envs/sage/sm90. environment.sh adds them to
# PYTHONPATH; uv sync never touches them. Submit from the repository root after setup_env.sh.

#SBATCH --job-name=mlpf_build
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

source scripts/benchmarking/tuning/arrhenius/environment.sh
# System GCC: PyTorch rejects the GCC 14 modules together with CUDA 12.9.
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH="$HOME/.local/bin-arm64:$PATH"  # ARM64 build of uv
export UV_CACHE_DIR="$HOME/.cache/uv"
# Same CUDA major version as PyTorch (12.8); the cluster's default toolkit is 13.0.
export CUDA_HOME=/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1
export PATH="$CUDA_HOME/bin:$PATH"
"$CXX" --version | head -n 1
nvcc --version | tail -n 2

PY="$MLPF_GH200_ENV/bin/python"
export MAX_JOBS=8 NVCC_THREADS=1 EXT_PARALLEL=1
uv pip install --python "$PY" setuptools wheel packaging ninja  # for --no-build-isolation

# Finished builds are kept; delete their folder to rebuild.
FA2_DIR=envs/fa2/sm90
if ! compgen -G "$FA2_DIR/flash_attn-*.dist-info" > /dev/null; then
    rm -rf "$FA2_DIR"
    FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=90 \
        uv pip install --python "$PY" --no-cache --no-build-isolation --no-deps \
        --no-binary flash-attn --target "$FA2_DIR" flash-attn==2.8.3
fi

# Same release as shared/install_sage.sh (v2.2.0), including its sm90 wrapper fix.
SAGE_DIR=envs/sage/sm90
if ! compgen -G "$SAGE_DIR/sageattention-*.dist-info" > /dev/null; then
    rm -rf "$SAGE_DIR"
    TORCH_CUDA_ARCH_LIST="9.0" uv pip install --python "$PY" --no-cache --no-build-isolation --no-deps \
        --target "$SAGE_DIR" \
        "sageattention @ git+https://github.com/thu-ml/SageAttention.git@eb615cf6cf4d221338033340ee2de1c37fbdba4a"
fi
"$PY" scripts/benchmarking/shared/patch_sage_sm90.py "$SAGE_DIR/sageattention/sm90_compile.py"

# Numerical check of every backend against exact FP32 attention (16 heads x 16, as in MLPF).
export PYTHONPATH="$PYTHONPATH:$PWD/$FA2_DIR:$PWD/$SAGE_DIR"
python - <<'PY'
import torch
import attention_backends as ab
import pynvml
pynvml.nvmlInit()
device = torch.device("cuda")
for backend, dtype in (("fa2", "float16"), ("fa3", "float16"), ("fa3", "float8_e4m3fn"),
                       ("sa2_fp8pv", "float16")):
    info = ab.validate_backend(backend, dtype, device, 16)
    worst = ab.numerical_self_test(backend, dtype, device, 16, 16)["worst_event"]
    print(f"{backend} {dtype} {info['version']}: worst cosine {worst['cosine']:.6f}", flush=True)
PY
