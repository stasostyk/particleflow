#!/bin/bash
# FlashAttention 2 vs 3 vs 3 (FP8) vs SageAttention 2 on one Flatiron GPU: timing
# (benchmark.py), then jets vs the FP32 reference (benchmark_physics.py). Same
# settings as tuning/arrhenius/benchmark_backends.sh. Submit from the repository root:
#     sbatch --constraint=h100-80gb --export=ALL,MODEL=track_cluster scripts/benchmarking/tuning/flatiron/benchmark_backends.sh
#     sbatch --constraint=h100-80gb --export=ALL,MODEL=track_calohit scripts/benchmarking/tuning/flatiron/benchmark_backends.sh
#     (the same with --constraint=a100-80gb)
# A100 compares FA2 and SageAttention 2 (FP16 PV) only: FA3 is for Hopper. SMOKE=1 runs a few events only. VARIANTS="..." overrides the variants.
# Needs shared/install_sage.sh and shared/install_fa3.sh.

#SBATCH -t 5:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=h100-80gb

#SBATCH -J mlpf_backends
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge; module load modules/2.4-20250724
module load slurm gcc cmake
nvidia-smi

MODEL="${MODEL:?set MODEL=track_cluster|track_calohit}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$REPO"
CEPH="/mnt/ceph/users/$USER"
case "$MODEL" in
    track_cluster)
        RUN="$CEPH/colliderml_track_cluster_attention_seed12345_20261202_080056_478292"
        # Small events: show the effect of batching.
        BATCH_SIZES="1 2 4 8 16 32 64"; NUM_EVENTS=256; WARMUP_LEN=1664
        PHYS_EVENTS=1000; PHYS_BATCH=16 ;;
    track_calohit)
        RUN="$CEPH/colliderml_track_calohit_attention_seed12345_20261206_110139_717711"
        BATCH_SIZES="1 2 4 8"; NUM_EVENTS=64; WARMUP_LEN=40064
        PHYS_EVENTS=500; PHYS_BATCH=4 ;;
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac

SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')
case "$SM" in
    80) GPU=a100; DEFAULT="flash_attention_2_fp16 sage_attention_2_fp16pv_fp16" ;;
    90) GPU=h100; DEFAULT="flash_attention_2_fp16 flash_attention_3_fp16 flash_attention_3_fp8 sage_attention_2_fp8pv_fp16" ;;
    *) echo "ERROR: expected an A100 or H100, got SM$SM" >&2; exit 1 ;;
esac
VARIANTS="${VARIANTS:-$DEFAULT}"
REPEATS=10; OUTDIR="$REPO/benchmark_backends_$GPU/$MODEL"
if [[ "${SMOKE:-0}" == 1 ]]; then
    BATCH_SIZES="1 4"; NUM_EVENTS=8; REPEATS=2; PHYS_EVENTS=16; PHYS_BATCH=4; OUTDIR="${OUTDIR}_smoke"
fi

# Run a snapshot: every variant is a new process, so later edits to the repository
# would otherwise change the code halfway. The model code is the committed one.
CODE=$(mktemp -d "/tmp/mlpf_code_${SLURM_JOB_ID:-local}_XXXX"); trap 'rm -rf "$CODE"' EXIT
mkdir -p "$CODE/scripts"
git archive "${MLPF_REF:-HEAD}" mlpf particleflow_spec.yaml | tar -x -C "$CODE"
cp -r scripts/benchmarking "$CODE/scripts/"
git log -1 --format='MLPF code: %H %s' "${MLPF_REF:-HEAD}"
git status --short -- scripts/benchmarking
cd "$CODE"
export PYTHONPATH="$CODE:$CODE/scripts/benchmarking:$REPO/envs/sage/sm$SM"
[[ "$SM" == 90 ]] && PYTHONPATH="$PYTHONPATH:$REPO/envs/fa3_wheel"
PY="$REPO/envs/ort-gpu/.venv/bin/python"
echo "Model: $MODEL  Variants: $VARIANTS  Output: $OUTDIR"

# Every kernel against exact FP32 attention (16 heads x 32, as in these models)
# before the long run.
"$PY" - $VARIANTS <<'PY'
import sys, torch
import attention_backends as ab
from benchmark_variants import get_variant
device = torch.device("cuda")
for name in sys.argv[1:]:
    a = get_variant(name).attention
    version = ab.validate_backend(a.backend, a.kernel_dtype, device, 32)["version"]
    worst = ab.numerical_self_test(a.backend, a.kernel_dtype, device, 16, 32)["worst_event"]
    print(f"{name} {version}: worst cosine {worst['cosine']:.6f}", flush=True)
PY

COMMON=(--checkpoint "$RUN/checkpoints/best.pth" --model-kwargs "$RUN/model_kwargs.pkl"
        --dataset "colliderml_ttbar_full/1:1.0.0" --split "test[:2500]" --data-dir "$CEPH/colliderml"
        --outdir "$OUTDIR" --allow-partial-state
        --pad-bin-size 8 --compile-mode default --compile-dynamic true --variants $VARIANTS)

"$PY" scripts/benchmarking/benchmark.py "${COMMON[@]}" \
    --num-events "$NUM_EVENTS" --batch-sizes $BATCH_SIZES \
    --warmup-iters 3 --warmup-seq-len "$WARMUP_LEN" --repeats "$REPEATS" --pdf

"$PY" scripts/benchmarking/benchmark_physics.py "${COMMON[@]}" \
    --num-events "$PHYS_EVENTS" --batch-size "$PHYS_BATCH"
echo "Done $(date)"
