#!/bin/bash
# Build SageAttention 2.2.0 (provides SA2 and SA2++), ONE build per GPU arch,
# each into its own directory: envs/sage/sm<arch> (e.g. envs/sage/sm80 for
# A100, envs/sage/sm90 for H100). benchmark_sage.sh puts the directory that
# matches the allocated GPU on PYTHONPATH; envs/ort-gpu itself is untouched.
#
# One build per arch is required: upstream setup.py passes every requested
# -gencode to every extension, so a combined "8.0;9.0" build compiles the
# Hopper-only _qattn_sm90 kernel (wgmma/TMA) for sm_80 and fails.
#
# TORCH_CUDA_ARCH_LIST makes the build GPU-independent: CPUs only. Run from
# the repo root, directly on a workstation or as a CPU job:
#     sbatch scripts/benchmarking/flatiron/install_sage.sh
#     SAGE_ARCHS="8.9" bash scripts/benchmarking/flatiron/install_sage.sh   # other clusters
#
# SA2++ kernels target SM89/SM120 (build with SAGE_ARCHS="8.9" or "12.0").
# SA3 (package sageattn3, built from SageAttention/sageattention3_blackwell,
# needs Python >= 3.13, torch >= 2.8, CUDA >= 12.8 and SM100/SM120) is NOT
# built here.

#SBATCH -t 1:30:00
#SBATCH -N 1
#SBATCH -p genx
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -J sage_build
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail

module --force purge; module load modules/2.4-20250724
module load gcc cmake cuda/12.8.0

PY=envs/ort-gpu/.venv/bin/python
SAGE_ARCHS="${SAGE_ARCHS:-8.0 9.0}"
# PyPI only has SageAttention 1.x; build the v2.2.0 release tag from source.
SAGE_REF=eb615cf6cf4d221338033340ee2de1c37fbdba4a  # refs/tags/v2.2.0
SAGE_URL="git+https://github.com/thu-ml/SageAttention.git@${SAGE_REF}"

export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}"
NPROC="${SLURM_CPUS_PER_TASK:-8}"
export MAX_JOBS="$NPROC" EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 4"

"$PY" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
nvcc --version | tail -n 2

# Build-time requirements in the env itself (--no-build-isolation needs torch).
uv pip install --python "$PY" setuptools wheel packaging ninja

for arch in $SAGE_ARCHS; do
    target="envs/sage/sm${arch/./}"
    echo "########## Building SageAttention ${SAGE_REF:0:8} for SM${arch} -> ${target}"
    rm -rf "$target"
    # --no-cache: uv would otherwise reuse the wheel built for the previous
    # arch (its cache key is the commit, not TORCH_CUDA_ARCH_LIST).
    TORCH_CUDA_ARCH_LIST="$arch" uv pip install --python "$PY" --no-cache \
        --no-build-isolation --no-deps --target "$target" "sageattention @ ${SAGE_URL}"
    ls "$target"/sageattention/*.so
    # v2.2.0 bug: sm90 wrapper calls the fake (shape-only) op, so the Hopper
    # kernel never runs. Fixed upstream after the tag; patch_sage_sm90.py has details.
    "$PY" scripts/benchmarking/flatiron/patch_sage_sm90.py "$target/sageattention/sm90_compile.py"
    PYTHONPATH="$target" "$PY" -c \
        "from importlib import metadata; print('sageattention', metadata.version('sageattention'))"
done
