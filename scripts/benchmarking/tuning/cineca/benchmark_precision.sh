#!/bin/bash
# Precision of the NON-attention part of MLPF: FP32 vs FP16 vs BF16, with
# FlashAttention-2 as the attention kernel throughout (A100).
#     flash_attention_2_{fp16,bf16}            rest of the model FP32
#     flash_attention_2_{fp16,bf16}_model      weights, buffers and inputs cast
#     flash_attention_2_{fp16,bf16}_autocast   FP32 weights, torch.autocast
# Runs timing (benchmark.py), physics vs FP32 (benchmark_physics.py), and physics
# vs ground truth (benchmark_physics_truth.py) for generator jets and target jets.
#
# Submit from the repo root, MODEL = track_cluster | track_calohit | pu200:
#     sbatch --export=ALL,MODEL=pu200 scripts/benchmarking/tuning/cineca/benchmark_precision.sh
# The targets of colliderml_ttbar_full 1.0.0 have no phi, so for track_cluster and
# track_calohit only the target-jet comparison is meaningful; pu200 has valid phi.
# LADDER=1 instead keeps more and more of a lowered model in FP32 (output precision_ladder_*).
# Optional: STAGE=timing|physics runs one half only; SUFFIXES="fp16 fp16_tf32 ..." picks the FA2
# variants; TIMING_BATCHES="1 64" and TIMING_REPEATS=5 shorten the timing; OUTDIR sets the output.
# SMOKE=1 runs a few events only (add --qos=boost_qos_dbg --time=00:30:00).

#SBATCH --job-name=mlpf_precision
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

MODEL="${MODEL:?set MODEL=track_cluster|track_calohit|pu200}"
DATASET="colliderml_ttbar_full/1:1.0.0"; SPLIT="test[:2500]"; CKPT=checkpoints/best.pth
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
    pu200)
        # Track+cluster model with 200 pileup; elementwise output.
        RUN="$FAST/colliderml"; CKPT=checkpoint-40000.pth
        DATASET="colliderml_ttbar_pu200_pf/3:1.1.0"; SPLIT="test"
        BATCH_SIZES="1 2 4"; NUM_EVENTS=50; WARMUP_LEN=20000
        PHYS_EVENTS=1000; PHYS_BATCH=8 ;;
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac
REPO="$PWD"
LADDER="${LADDER:-0}"
if [ "$LADDER" = 1 ]; then NAME=precision_ladder; else NAME=precision; fi
OUTDIR="${OUTDIR:-$REPO/${NAME}_${MODEL}_leonardo_A100}"
BATCH_SIZES="${TIMING_BATCHES:-$BATCH_SIZES}"; REPEATS="${TIMING_REPEATS:-10}"; STAGE="${STAGE:-all}"
if [ "${SMOKE:-0}" = 1 ]; then
    BATCH_SIZES="1 4"; NUM_EVENTS=8; REPEATS=2; PHYS_EVENTS=16; PHYS_BATCH=4
    OUTDIR="${OUTDIR}_smoke"
fi

# Run from a snapshot: workers are fresh interpreters, so editing the repository
# while a job runs would otherwise change its code halfway through.
CODE="$SCRATCH/mlpf_bench_code/$SLURM_JOB_ID"
mkdir -p "$CODE/scripts"
cp -r "$REPO/mlpf" "$REPO/particleflow_spec.yaml" "$CODE/"
cp -r "$REPO/scripts/benchmarking" "$CODE/scripts/"
export PYTHONPATH="$CODE:$CODE/scripts/benchmarking:${PYTHONPATH:-}"
export PYTHONFAULTHANDLER=1 TORCH_LOGS="recompiles"
PY="$REPO/envs/ort-gpu/.venv/bin/python"

FA2=flash_attention_2
VARIANTS="${FA2}_fp16 ${FA2}_bf16 ${FA2}_fp16_model ${FA2}_bf16_model ${FA2}_fp16_autocast ${FA2}_bf16_autocast"
if [ "$LADDER" = 1 ]; then
    # Which parts must stay FP32: _cls32 classification heads, _heads32 all output heads,
    # _enc32 input encoder + residual stream, _io32 both. _tf32: TF32 for FP32 matmuls.
    VARIANTS="${FA2}_fp16 ${FA2}_bf16 ${FA2}_fp16_tf32"
    VARIANTS="$VARIANTS ${FA2}_fp16_autocast_io32_tf32 ${FA2}_bf16_autocast_io32_tf32"
    for how in autocast model; do
        for part in "" _cls32 _heads32 _enc32 _io32; do VARIANTS="$VARIANTS ${FA2}_bf16_${how}${part}"; done
        for part in "" _enc32 _io32; do VARIANTS="$VARIANTS ${FA2}_fp16_${how}${part}"; done
    done
fi
if [ -n "${SUFFIXES:-}" ]; then VARIANTS=""; for s in $SUFFIXES; do VARIANTS="$VARIANTS ${FA2}_$s"; done; fi
git log -1 --format='MLPF code: %H %s'
git status --short -- mlpf scripts/benchmarking
echo "Model: $MODEL  Variants: $VARIANTS  Output: $OUTDIR"

# Only the first 2,500 events of colliderml_ttbar_full are downloaded.
COMMON=(--checkpoint "$RUN/$CKPT" --model-kwargs "$RUN/model_kwargs.pkl"
        --data-dir "$FAST" --dataset "$DATASET" --split "$SPLIT"
        --outdir "$OUTDIR" --allow-partial-state --pad-bin-size 8
        --compile-mode default --compile-dynamic true --variants $VARIANTS)

if [ "$STAGE" != physics ]; then
"$PY" "$CODE"/scripts/benchmarking/benchmark.py "${COMMON[@]}" \
    --num-events "$NUM_EVENTS" --batch-sizes $BATCH_SIZES \
    --warmup-iters 3 --warmup-seq-len "$WARMUP_LEN" --repeats "$REPEATS" --pdf
fi
if [ "$STAGE" = timing ]; then echo "Done $(date)"; exit 0; fi

"$PY" "$CODE"/scripts/benchmarking/benchmark_physics.py "${COMMON[@]}" \
    --num-events "$PHYS_EVENTS" --batch-size "$PHYS_BATCH"
# Same predictions, compared with the truth instead of FP32.
for truth in genjets targetjets; do
    "$PY" "$CODE"/scripts/benchmarking/benchmark_physics_truth.py "${COMMON[@]}" \
        --num-events "$PHYS_EVENTS" --batch-size "$PHYS_BATCH" --truth "$truth" --plot-only
done
echo "Done $(date)"
