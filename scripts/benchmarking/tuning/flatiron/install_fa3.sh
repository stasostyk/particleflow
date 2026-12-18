#!/bin/bash
# Build FlashAttention-3 (Hopper/SM90 kernels only) from the official repository into
# envs/fa3, put on PYTHONPATH by the jobs that need it; envs/ort-gpu is untouched.
# The PyPI project "flash-attn-3" 0.0.0 is an empty placeholder: do not use it.
# Compiles FP16/BF16 forward for head dimensions <= 64 and 128 (smaller heads run in the
# 64 kernel); the disabled features only drop kernels that MLPF inference never calls.
# CPUs only. From the repository root:
#     sbatch scripts/benchmarking/tuning/flatiron/install_fa3.sh   # login nodes kill the compiler (memory)
# FP8=1 also compiles the Hopper FP8 kernels, into envs/fa3_fp8.

#SBATCH -t 1:00:00
#SBATCH -N 1
#SBATCH -p genx
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -J fa3_build
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge; module load modules/2.4-20250724
module load gcc cmake cuda/12.8.0

FA_REF=a05e38220c1c16196c5995aae4bb91fe2b7e3bbd  # main, 2026-12-14; FA3 3.0.1
REPO="$PWD"; PY="$REPO/envs/ort-gpu/.venv/bin/python"; TARGET="$REPO/envs/fa3${FP8:+_fp8}"
SRC=$(mktemp -d "${TMPDIR:-/tmp}/fa3_src_XXXX"); trap 'rm -rf "$SRC"' EXIT

git clone -q https://github.com/Dao-AILab/flash-attention.git "$SRC/fa"
git -C "$SRC/fa" checkout -q "$FA_REF"
git -C "$SRC/fa" submodule update -q --init --depth 1 csrc/cutlass

export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}"
export FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS="${MAX_JOBS:-4}" NVCC_THREADS=1
[[ -z "${FP8:-}" ]] && skip_fp8=FP8 || skip_fp8=
for feature in BACKWARD SPLIT PAGEDKV APPENDKV LOCAL SOFTCAP $skip_fp8 HDIM96 HDIM192 HDIM256 HDIMDIFF64 HDIMDIFF192 SM80; do
    export "FLASH_ATTENTION_DISABLE_$feature=TRUE"
done
uv pip install --python "$PY" setuptools wheel packaging ninja einops
rm -rf "$TARGET"
uv pip install --python "$PY" --no-cache --no-build-isolation --no-deps --target "$TARGET" "$SRC/fa/hopper"
ls -la "$TARGET"/flash_attn_3/
PYTHONPATH="$TARGET" "$PY" -c "
from importlib.metadata import version
from flash_attn_3 import flash_attn_interface as f
print('flash-attn-3', version('flash-attn-3'), f.flash_attn_varlen_func)"
