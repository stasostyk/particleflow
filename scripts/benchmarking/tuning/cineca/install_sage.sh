#!/bin/bash
# Build SageAttention 2.2.0 for Leonardo's A100 (SM80) into envs/sage/sm80.
# CINECA counterpart of shared/install_sage.sh, which explains the
# one-build-per-arch layout. envs/ort-gpu itself is not modified beyond
# build-time tools; benchmark_full_inputs.sh puts the build on PYTHONPATH.
#
# Runs on the serial partition: the build needs internet but no GPU.
# Submit from the repository root:
#     sbatch scripts/benchmarking/tuning/cineca/install_sage.sh

#SBATCH --job-name=sage_build
#SBATCH --partition=lrd_all_serial
#SBATCH --account=try26_CERN
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

module --force purge
# CUDA 12.6 is the newest module; torch is built with 12.8 (same major version,
# which is what torch's extension builder requires).
module load gcc/12.2.0 cmake cuda/12.6

PY=envs/ort-gpu/.venv/bin/python
ARCH="${SAGE_ARCH:-8.0}"
SAGE_REF=eb615cf6cf4d221338033340ee2de1c37fbdba4a  # refs/tags/v2.2.0
SAGE_URL="git+https://github.com/thu-ml/SageAttention.git@${SAGE_REF}"
TARGET="envs/sage/sm${ARCH/./}"

export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}"
export CC=gcc CXX=g++
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-4}" EXT_PARALLEL=2 NVCC_APPEND_FLAGS="--threads 2"

"$PY" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
nvcc --version | tail -n 2

uv pip install --python "$PY" setuptools wheel packaging ninja
rm -rf "$TARGET"
TORCH_CUDA_ARCH_LIST="$ARCH" uv pip install --python "$PY" --no-cache \
    --no-build-isolation --no-deps --target "$TARGET" "sageattention @ ${SAGE_URL}"
ls -l "$TARGET"/sageattention/*.so
PYTHONPATH="$TARGET" "$PY" -c \
    "from importlib import metadata; print('sageattention', metadata.version('sageattention'))"
echo "Done $(date)"
