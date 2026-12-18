#!/bin/bash
# Build SageAttention 2.2.0 with native head_dim-32 kernels, one build per GPU
# arch, into envs/sage/sm<arch>_d32. Upstream zero-pads head_dim 32 to 64; see
# patches/sage_v2.2.0_head_dim_32.patch. envs/sage/sm<arch> is left untouched.
# CPU only. Submit from the repository root.

#SBATCH -t 1:30:00
#SBATCH -N 1
#SBATCH -p genx
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -J sage_build_d32
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge; module load modules/2.4-20250724
module load gcc cmake cuda/12.8.0

REPO="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$REPO"
PY="$REPO/envs/ort-gpu/.venv/bin/python"
PATCH="$REPO/scripts/benchmarking/tuning/flatiron/patches/sage_v2.2.0_head_dim_32.patch"
SAGE_REF=eb615cf6cf4d221338033340ee2de1c37fbdba4a  # refs/tags/v2.2.0
SRC="$REPO/envs/sage/src_d32"

rm -rf "$SRC"
git clone -q https://github.com/thu-ml/SageAttention.git "$SRC"
git -C "$SRC" checkout -q "$SAGE_REF"
git -C "$SRC" apply "$PATCH"

export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-8}" EXT_PARALLEL=4 NVCC_APPEND_FLAGS="--threads 4"

for arch in ${SAGE_ARCHS:-8.0 9.0}; do
    target="$REPO/envs/sage/sm${arch/./}_d32"
    echo "########## SM${arch} -> ${target}"
    rm -rf "$target" "$SRC/build"
    TORCH_CUDA_ARCH_LIST="$arch" uv pip install --python "$PY" --no-cache \
        --no-build-isolation --no-deps --target "$target" "$SRC"
    ls "$target"/sageattention/*.so
    PYTHONPATH="$target" "$PY" -c \
        "from sageattention import core; assert core.NATIVE_HEAD_DIM_32 and core.SM80_ENABLED; print(core.__file__)"
done
