#!/bin/bash
# FlashAttention-2 vs SageAttention2 on the A100 (SM80) for the full-input
# ColliderML models. CINECA counterpart of tuning/flatiron/benchmark_full_inputs.sh:
# timing (benchmark.py), then jet physics vs FP32 (benchmark_physics.py).
#
# Needs download_full_inputs.sh and install_sage.sh. Submit from the repo root:
#     sbatch --export=ALL,MODEL=track_cluster scripts/benchmarking/tuning/cineca/benchmark_full_inputs.sh
#     sbatch --export=ALL,MODEL=track_calohit scripts/benchmarking/tuning/cineca/benchmark_full_inputs.sh
# SMOKE=1 runs a few events only (add --qos=boost_qos_dbg --time=00:30:00).

#SBATCH --job-name=mlpf_full
#SBATCH --partition=boost_usr_prod
#SBATCH --account=try26_CERN
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

echo "################ Job submission script ################"
cat "$0"
echo "########################################################"
echo "Node: $(hostname)"

module --force purge
module load python gcc cmake cuda/12.6
nvidia-smi

MODEL="${MODEL:?set MODEL=track_cluster|track_calohit}"
case "$MODEL" in
    track_cluster)
        RUN="$FAST/colliderml/colliderml_track_cluster_attention_seed12345_20261202_080056_478292"
        # Small events: show the effect of batching.
        BATCH_SIZES="1 2 4 8 16 32 64"; NUM_EVENTS=256; WARMUP_LEN=1664
        PHYS_EVENTS=1000; PHYS_BATCH=16 ;;
    track_calohit)
        RUN="$FAST/colliderml/colliderml_track_calohit_attention_seed12345_20261206_110139_717711"
        BATCH_SIZES="1 2 4 8"; NUM_EVENTS=64; WARMUP_LEN=40064
        PHYS_EVENTS=500; PHYS_BATCH=4 ;;
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac
REPO="$PWD"
OUTDIR="${OUTDIR:-$REPO/full_inputs_${MODEL}_leonardo_A100}"
REPEATS=10
if [ "${SMOKE:-0}" = 1 ]; then
    BATCH_SIZES="1 4"; NUM_EVENTS=8; REPEATS=2; PHYS_EVENTS=16; PHYS_BATCH=4
    OUTDIR="${OUTDIR}_smoke"
fi

SAGE_DIR="$REPO/envs/sage/sm80"
[ -d "$SAGE_DIR/sageattention" ] || { echo "ERROR: run install_sage.sh first" >&2; exit 1; }
# Run from a snapshot: workers are fresh interpreters, so editing the repository
# while a job runs would otherwise change its code halfway through.
CODE="$SCRATCH/mlpf_bench_code/$SLURM_JOB_ID"
mkdir -p "$CODE/scripts"
cp -r "$REPO/mlpf" "$REPO/particleflow_spec.yaml" "$CODE/"
cp -r "$REPO/scripts/benchmarking" "$CODE/scripts/"
export PYTHONPATH="$CODE:$CODE/scripts/benchmarking:$SAGE_DIR:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1 TORCH_LOGS="recompiles"
PY="$REPO/envs/ort-gpu/.venv/bin/python"

# SA2 on Ampere is INT8 QK + FP16 PV, one call per event; sage varlen is the
# packed-batch Triton kernel. fp32_efficient runs first as the reference.
VARIANTS="flash_attention_2_fp16 sage_attention_2_fp16pv_fp16 sage_attention_varlen_fp16"
git log -1 --format='MLPF code: %H %s'
git status --short -- mlpf scripts/benchmarking
echo "Model: $MODEL  Variants: $VARIANTS  Output: $OUTDIR"

if [ "${SMOKE:-0}" = 1 ]; then
    # Kernel-level check of every Sage entry point against FP32 SDPA.
    "$PY" "$CODE"/scripts/benchmarking/tuning/flatiron/sage_diag.py
fi

# Only the first 2,500 test events are downloaded: always read that slice.
COMMON=(--checkpoint "$RUN/checkpoints/best.pth" --model-kwargs "$RUN/model_kwargs.pkl"
        --data-dir "$FAST" --dataset "colliderml_ttbar_full/1:1.0.0" --split "test[:2500]"
        --outdir "$OUTDIR" --allow-partial-state --pad-bin-size 8
        --compile-mode default --compile-dynamic true --variants $VARIANTS)

"$PY" "$CODE"/scripts/benchmarking/benchmark.py "${COMMON[@]}" \
    --num-events "$NUM_EVENTS" --batch-sizes $BATCH_SIZES \
    --warmup-iters 3 --warmup-seq-len "$WARMUP_LEN" --repeats "$REPEATS" --pdf

"$PY" "$CODE"/scripts/benchmarking/benchmark_physics.py "${COMMON[@]}" \
    --num-events "$PHYS_EVENTS" --batch-size "$PHYS_BATCH"
echo "Done $(date)"
