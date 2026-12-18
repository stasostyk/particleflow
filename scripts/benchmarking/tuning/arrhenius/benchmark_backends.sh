#!/bin/bash

# FlashAttention 2 vs 3 vs 3 (FP8) vs SageAttention 2 (INT8 QK + FP8 PV) on GH200:
# timing (benchmark.py), then jets vs the FP32 reference (benchmark_physics.py).
# Needs setup_env.sh, install_fa2_sage.sh and, for the full-input models,
#     scripts/benchmarking/shared/download_full_inputs.py "$DATA_DIR"
# Submit from the repository root, one job per model:
#     sbatch --export=ALL,MODEL=track_cluster scripts/benchmarking/tuning/arrhenius/benchmark_backends.sh
#     sbatch --export=ALL,MODEL=track_calohit scripts/benchmarking/tuning/arrhenius/benchmark_backends.sh
#     sbatch --export=ALL,MODEL=pu200         scripts/benchmarking/tuning/arrhenius/benchmark_backends.sh
# SMOKE=1 runs a few events only. VARIANTS="..." overrides the compared variants.

#SBATCH --job-name=mlpf_backends
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

source scripts/benchmarking/tuning/arrhenius/environment.sh

DATA_DIR="${DATA_DIR:-/nobackup/proj/disk/ehpc-ben-2026b12-038/shared}"
MODEL="${MODEL:?set MODEL=track_cluster|track_calohit|pu200}"
case "$MODEL" in
    track_cluster)
        RUN="$DATA_DIR/colliderml/colliderml_track_cluster_attention_seed12345_20261202_080056_478292"
        # Small events: show the effect of batching.
        BATCH_SIZES="1 2 4 8 16 32 64"; NUM_EVENTS=256; WARMUP_LEN=1664
        PHYS_EVENTS=1000; PHYS_BATCH=16 ;;
    track_calohit)
        RUN="$DATA_DIR/colliderml/colliderml_track_calohit_attention_seed12345_20261206_110139_717711"
        BATCH_SIZES="1 2 4 8"; NUM_EVENTS=64; WARMUP_LEN=40064
        PHYS_EVENTS=500; PHYS_BATCH=4 ;;
    pu200)
        BATCH_SIZES="1 2 4 8"; NUM_EVENTS=100; WARMUP_LEN=15000
        PHYS_EVENTS=100; PHYS_BATCH=8 ;;
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac
if [[ "$MODEL" == pu200 ]]; then
    INPUTS=(--checkpoint "$DATA_DIR/colliderml/checkpoint-40000.pth"
            --model-kwargs "$DATA_DIR/colliderml/model_kwargs.pkl" --dataset small)
else
    # Only the first 2,500 test events are downloaded: always read that slice.
    INPUTS=(--checkpoint "$RUN/checkpoints/best.pth" --model-kwargs "$RUN/model_kwargs.pkl"
            --dataset "colliderml_ttbar_full/1:1.0.0" --split "test[:2500]")
fi
REPEATS=10
OUTDIR="${OUTDIR:-benchmark_backends_gh200/$MODEL}"
if [[ "${SMOKE:-0}" == 1 ]]; then
    BATCH_SIZES="1 4"; NUM_EVENTS=8; REPEATS=2; PHYS_EVENTS=16; PHYS_BATCH=4
    OUTDIR="${OUTDIR}_smoke"
fi
VARIANTS="${VARIANTS:-flash_attention_2_fp16 flash_attention_3_fp16 flash_attention_3_fp8 sage_attention_2_fp8pv_fp16}"

git log -1 --format='MLPF code: %H %s'
git status --short -- mlpf scripts/benchmarking
echo "Model: $MODEL  Variants: $VARIANTS  Output: $OUTDIR"

COMMON=("${INPUTS[@]}" --data-dir "$DATA_DIR" --outdir "$OUTDIR" --allow-partial-state
        --pad-bin-size 8 --compile-mode default --compile-dynamic true --variants $VARIANTS)

python scripts/benchmarking/benchmark.py "${COMMON[@]}" \
    --num-events "$NUM_EVENTS" --batch-sizes $BATCH_SIZES \
    --warmup-iters 3 --warmup-seq-len "$WARMUP_LEN" --repeats "$REPEATS" --pdf

python scripts/benchmarking/benchmark_physics.py "${COMMON[@]}" \
    --num-events "$PHYS_EVENTS" --batch-size "$PHYS_BATCH"
echo "Done $(date)"
