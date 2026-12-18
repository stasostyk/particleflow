#!/bin/bash
# Build SageAttention from source, one build per GPU architecture, for PYTHONPATH:
#     SA2, SA2++ and varlen (sageattention 2.2.0) -> envs/sage/sm<arch>
#     SA3 (sageattn3, a separate package)         -> envs/sage/sa3_sm<arch>
# Which GPU runs what:
#     8.0  A100          SA2              8.9  L40S, RTX 4090   SA2, SA2++
#     9.0  H100, GH200   SA2              10.0 B200             SA3
#     12.0 RTX 50, RTX PRO 6000 Blackwell                       SA2, SA2++, SA3
# SA3 needs head_dim 64 or 128; upstream asks for Python >= 3.13 (not enforced, untested here).
# Needs internet and a CUDA 12 toolkit (SA3: >= 12.8), but no GPU except for SA3. From the repository root:
#     scripts/benchmarking/shared/install_sage.sh            # 8.0 and 9.0 (ARM64: 9.0)
#     scripts/benchmarking/shared/install_sage.sh 8.9 12.0   # only these architectures
#     scripts/benchmarking/shared/install_sage.sh sa3        # SA3: on a Blackwell GPU node only
# This compiles CUDA code. JOBS is the number of parallel compilers (default 1, or the CPUs
# of the Slurm job): keep 1 on a login node, or submit it as a CPU job with sbatch options:
#     sbatch -p genx -c 16 --mem=64G -t 1:30:00 scripts/benchmarking/shared/install_sage.sh
# Run it on the architecture of the environment: for GH200, on an ARM64 node.
# Known machines load their own modules; elsewhere put nvcc and a C++ compiler on PATH.
#
# One build per arch is required: upstream setup.py passes every requested -gencode to
# every extension, so "8.0;9.0" compiles the Hopper-only _qattn_sm90 for sm_80 and fails.
set -euo pipefail

if [[ $(uname -m) == aarch64 ]]; then ENV=envs/empireai-gh200; ARCHS=9.0; else ENV=envs/ort-gpu; ARCHS="8.0 9.0"; fi
[[ $# -gt 0 ]] && ARCHS="$*"
PY="${PY:-$ENV/.venv/bin/python}"
JOBS="${JOBS:-${SLURM_CPUS_PER_TASK:-1}}"
# PyPI only has SageAttention 1.x; build the v2.2.0 release tag from source.
SAGE_REF=eb615cf6cf4d221338033340ee2de1c37fbdba4a  # refs/tags/v2.2.0
PATCH=scripts/benchmarking/shared/patch_sage_sm90.py
[[ -x "$PY" && -f "$PATCH" ]] || { echo "ERROR: run from the repository root (no $PY or $PATCH)" >&2; exit 1; }
command -v uv > /dev/null || { echo "ERROR: uv is not on PATH" >&2; exit 1; }

if [[ -d /mnt/sw/nix ]]; then  # Flatiron
    module --force purge; module load modules/2.4-20250724 gcc cmake cuda/12.8.0
elif [[ -d /leonardo ]]; then  # CINECA Leonardo; 12.6 is its newest CUDA 12
    module --force purge; module load gcc/12.2.0 cmake cuda/12.6
    export CC=gcc CXX=g++
elif [[ -d /software/sse2/el9_gh200 ]]; then  # Arrhenius; PyTorch rejects its GCC 14 modules
    export CC=/usr/bin/gcc CXX=/usr/bin/g++
    export CUDA_HOME=/software/sse2/el9_gh200/easybuild/prefix/software/CUDA/12.9.1
    export PATH="$CUDA_HOME/bin:$PATH"
fi
command -v nvcc > /dev/null || { echo "ERROR: nvcc is not on PATH; load a CUDA 12 module" >&2; exit 1; }
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export MAX_JOBS="$JOBS" EXT_PARALLEL=$(( JOBS >= 8 ? 4 : 1 ))
export NVCC_APPEND_FLAGS="--threads $(( JOBS >= 8 ? 4 : 1 ))"

"$PY" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
nvcc --version | tail -n 2
uv pip install --python "$PY" setuptools wheel packaging ninja  # for --no-build-isolation

build_sa3() {  # upstream's setup.py compiles for the GPU it finds and needs SM100 or SM120
    local sm target
    sm=$("$PY" -c "import torch; print('%d%d' % torch.cuda.get_device_capability())")
    case "$sm" in 100|120) ;; *) echo "ERROR: SA3 needs a Blackwell GPU (SM100/SM120), found SM$sm" >&2; exit 1 ;; esac
    target="${TARGET_ROOT:-envs/sage}/sa3_sm$sm"
    echo "########## SageAttention3 ${SAGE_REF:0:8} for SM$sm -> $target"
    rm -rf "$target.new"
    uv pip install --python "$PY" --no-cache --no-build-isolation --no-deps --target "$target.new" \
        "sageattn3 @ git+https://github.com/thu-ml/SageAttention.git@${SAGE_REF}#subdirectory=sageattention3_blackwell"
    PYTHONPATH="$target.new" "$PY" -c "from sageattn3 import sageattn3_blackwell; print('sageattn3 imports')"
    rm -rf "$target"; mv "$target.new" "$target"
}

for arch in $ARCHS; do
    case "$arch" in
        sa3) build_sa3; continue ;;
        8.0|8.6|8.9|9.0|12.0) ;;
        *) echo "ERROR: unknown architecture $arch" >&2; exit 1 ;;
    esac
    target="${TARGET_ROOT:-envs/sage}/sm${arch/./}"
    echo "########## SageAttention ${SAGE_REF:0:8} for SM${arch}, $JOBS job(s) -> $target"
    rm -rf "$target.new"
    # --no-cache: uv's cache key is the commit, not the architecture.
    TORCH_CUDA_ARCH_LIST="$arch" uv pip install --python "$PY" --no-cache --no-build-isolation --no-deps \
        --target "$target.new" "sageattention @ git+https://github.com/thu-ml/SageAttention.git@${SAGE_REF}"
    ls "$target.new"/sageattention/*.so
    # v2.2.0 bug: the sm90 wrapper calls the fake (shape-only) op, so the kernel never runs.
    "$PY" "$PATCH" "$target.new/sageattention/sm90_compile.py"
    PYTHONPATH="$target.new" "$PY" -c "
from importlib.metadata import version
import sageattention
print('sageattention', version('sageattention'), 'imports')"
    rm -rf "$target"; mv "$target.new" "$target"  # only replace a working build
done
echo "Done $(date)"
