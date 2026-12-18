#!/bin/bash
# Run one experiment of scripts/benchmarking/experiments on one machine. Called by the scripts
# in the experiment folders, from the repository root:
#     run_experiment.sh PLATFORM EXPERIMENT [--smoke] [--dry-run] [--outdir DIR]
# Loads the machine's software, copies the code so that later edits cannot change a running
# job, and starts run_experiment.py, which reads the experiment's config.yaml.
set -euo pipefail
PLATFORM="$1"; EXPERIMENT="$2"; shift 2
REPO="$PWD"
[[ -f scripts/benchmarking/experiments/$EXPERIMENT/config.yaml ]] || {
    echo "ERROR: run from the repository root (no config.yaml of $EXPERIMENT)" >&2; exit 1; }

PY="$REPO/envs/ort-gpu/.venv/bin/python"; TMP="${SLURM_TMPDIR:-/tmp}"
case "$PLATFORM" in
    leonardo_a100)
        module --force purge; module load python gcc cmake cuda/12.6
        TMP="$SCRATCH" ;;
    flatiron_a100|flatiron_h100|flatiron_h200)
        module --force purge; module load modules/2.4-20250724; module load slurm gcc cmake ;;
    arrhenius_gh200)
        module purge
        unset VIRTUAL_ENV CONDA_PREFIX UV_PROJECT_ENVIRONMENT UV_PYTHON PYTHONPATH
        source scripts/empireai/environment.sh
        require_arm_environment
        PY="$MLPF_GH200_ENV/bin/python" ;;
    openlab_rtx6000|openlab_l4)
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
        export HOME=/data/sostykna XDG_CACHE_HOME=/data/sostykna/.cache ;;  # keep Python off AFS
    *) echo "ERROR: unknown platform $PLATFORM" >&2; exit 1 ;;
esac
[[ -x "$PY" ]] || { echo "ERROR: no Python environment at $PY" >&2; exit 1; }
echo "Node: $(hostname)  Platform: $PLATFORM  Experiment: $EXPERIMENT"
COMMIT=$(git rev-parse HEAD 2>/dev/null || echo unknown)
CHANGES=$(git status --porcelain --untracked-files=no -- mlpf scripts/benchmarking 2>/dev/null || true)
export MLPF_BENCH_COMMIT="$COMMIT${CHANGES:+ with uncommitted changes}"

# Attention libraries of this GPU (shared/install_*.sh, tuning/arrhenius/install_fa2_sage.sh).
KERNELS=""
if SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null); then
    nvidia-smi
    SM=$(head -n1 <<< "$SM" | tr -d '.[:space:]')
    for dir in "envs/sage/sm$SM" "envs/sage/sa3_sm$SM" "envs/fa2/sm$SM"; do
        [[ -d "$dir" ]] && KERNELS="$KERNELS:$REPO/$dir"
    done
    [[ "$SM" == 90 && -d envs/fa3_wheel ]] && KERNELS="$KERNELS:$REPO/envs/fa3_wheel"
fi

CODE=$(mktemp -d "$TMP/mlpf_code_${SLURM_JOB_ID:-local}_XXXX"); trap 'rm -rf "$CODE"' EXIT
mkdir -p "$CODE/scripts"
cp -r mlpf particleflow_spec.yaml "$CODE/"
cp -r scripts/benchmarking "$CODE/scripts/"
export PYTHONPATH="$CODE:$CODE/scripts/benchmarking$KERNELS"
cd "$CODE"
"$PY" -u scripts/benchmarking/shared/run_experiment.py "$PLATFORM" "$EXPERIMENT" --repo "$REPO" "$@"
echo "Done $(date)"
