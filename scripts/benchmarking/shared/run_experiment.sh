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

# Where the job runs: its cores, the cores attached to its GPU, and their NUMA node. On Arrhenius the
# process and its memory are bound to the GPU's superchip (with --gres-flags=enforce-binding in the job).
# On Flatiron, Slurm gives cores of the GPU's socket (--gres-flags=enforce-binding in the job) and the
# memory is bound to the GPU's NUMA node; a job whose cores are not all on that socket stops, unless
# MLPF_ALLOW_UNBOUND=1.
expand_cpus() {  # "0-3,8" -> "0 1 2 3 8"
    local part; local -a parts; IFS=, read -ra parts <<< "$1"
    for part in "${parts[@]}"; do [[ "$part" == *-* ]] && seq -s ' ' "${part%-*}" "${part#*-}" || echo "$part"; done | tr '\n' ' '
}
cpus_within() {  # every core of $1 is also in $2
    local cpu all=" $(expand_cpus "$2") "
    for cpu in $(expand_cpus "$1"); do [[ "$all" == *" $cpu "* ]] || return 1; done
}
NUMA=()
CPUS=$(awk '/^Cpus_allowed_list/{print $2}' /proc/self/status)
FIRST=${CPUS%%[-,]*}
NODE=$(basename "$(ls -d /sys/devices/system/cpu/cpu$FIRST/node[0-9]* 2>/dev/null | head -n1)" 2>/dev/null); NODE=${NODE#node}
NODE_CPUS=$([[ -n "$NODE" ]] && cat /sys/devices/system/node/node$NODE/cpulist || true)
GPU="GPU${CUDA_VISIBLE_DEVICES:-0}"; GPU="${GPU%%,*}"; [[ "$GPU" =~ ^GPU[0-9]+$ ]] || GPU=GPU0   # GPU0 inside a Slurm job
# GPU row of "nvidia-smi topo -m": ... CPU Affinity, NUMA Affinity, GPU NUMA ID
read -r GPU_CPUS GPU_NUMA < <(nvidia-smi topo -m 2>/dev/null | awk -v g="$GPU" '$1==g{for (i=2; i<NF; i++) if ($i ~ /^[0-9]+([-,][0-9]+)*$/) {print $i, $(i+1); exit}}') || true
GPU_UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${GPU#GPU}" 2>/dev/null || true)  # which physical GPU
MEMBIND=none
if [[ "$PLATFORM" == arrhenius_gh200 ]]; then
    if [[ -n "$NODE" && "$CPUS" == "$NODE_CPUS" && "$CPUS" == "$GPU_CPUS" ]] && command -v numactl > /dev/null; then
        NUMA=(numactl --cpunodebind="$NODE" --membind="$NODE"); MEMBIND="$NODE"
    else
        echo "WARNING: not bound to one superchip: cores $CPUS, GPU cores ${GPU_CPUS:-?}, NUMA node ${NODE:-?} ($NODE_CPUS)" >&2
    fi
elif [[ "$PLATFORM" == flatiron_* ]]; then
    if [[ -n "${GPU_CPUS:-}" && "${GPU_NUMA:-}" =~ ^[0-9]+$ ]] && cpus_within "$CPUS" "$GPU_CPUS" && command -v numactl > /dev/null; then
        NUMA=(numactl --membind="$GPU_NUMA"); MEMBIND="$GPU_NUMA"
    else
        echo "ERROR: cores $CPUS are not all next to the GPU (cores ${GPU_CPUS:-?}, NUMA node ${GPU_NUMA:-?})," \
             "or numactl is missing. Submit with --gres-flags=enforce-binding; MLPF_ALLOW_UNBOUND=1 runs anyway." >&2
        [[ "${MLPF_ALLOW_UNBOUND:-}" == 1 || " $* " == *" --dry-run "* ]] || exit 1
    fi
fi
export MLPF_PLACEMENT="{\"host\": \"$(hostname -s)\", \"cpus\": \"$CPUS\", \"gpu\": \"$GPU\", \"gpu_uuid\": \"${GPU_UUID:-unknown}\", \"gpu_cpus\": \"${GPU_CPUS:-unknown}\", \"gpu_numa_node\": \"${GPU_NUMA:-unknown}\", \"numa_node\": \"${NODE:-unknown}\", \"numa_node_cpus\": \"${NODE_CPUS:-unknown}\", \"membind\": \"$MEMBIND\"}"
echo "Placement: $MLPF_PLACEMENT"

CODE=$(mktemp -d "$TMP/mlpf_code_${SLURM_JOB_ID:-local}_XXXX"); trap 'rm -rf "$CODE"' EXIT
mkdir -p "$CODE/scripts"
cp -r mlpf particleflow_spec.yaml "$CODE/"
cp -r scripts/benchmarking "$CODE/scripts/"
export PYTHONPATH="$CODE:$CODE/scripts/benchmarking$KERNELS"
cd "$CODE"
"${NUMA[@]}" "$PY" -u scripts/benchmarking/shared/run_experiment.py "$PLATFORM" "$EXPERIMENT" --repo "$REPO" "$@"
echo "Done $(date)"
