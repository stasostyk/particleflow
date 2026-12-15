#!/bin/sh
# FlashAttention-2 vs SageAttention on the ColliderML general-dataset models
# (colliderml_ttbar_full 1.0.0, no pileup; backbone 16 heads x head_dim 32,
# set decoder). Timing (benchmark.py) + jet physics vs FP32 (benchmark_physics.py).
#
# Runs the MLPF code of the models' training revision (worktree
# ~/particleflow-main-merge at 35a89bff + the external-attention hook).
# Submit from ~/particleflow, choosing the model and GPU:
#     sbatch --export=ALL,MODEL=track_cluster scripts/...      # A100 (default)
#     sbatch --export=ALL,MODEL=hits --constraint=h100 scripts/...
# MODEL: track_cluster (~740 elements/event), track_calohit, hits (~35k).

#SBATCH -t 3:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --constraint=a100-80gb

#SBATCH -J mlpf_full
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -eu
export TORCH_LOGS="recompiles"

echo "#################### Job submission script. #############################"
cat $0
echo "################# End of job submission script. #########################"

module --force purge; module load modules/2.4-20250724
module load slurm gcc cmake

nvidia-smi

MODEL="${MODEL:?set MODEL=track_cluster|track_calohit|hits}"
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
    hits)
        RUN="$CEPH/colliderml_hits_attention_seed12345_20261206_105809_946381"
        BATCH_SIZES="1 2 4 8"; NUM_EVENTS=64; WARMUP_LEN=40064
        PHYS_EVENTS=500; PHYS_BATCH=4 ;;
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac
CKPT="$RUN/checkpoints/best.pth"
KWRGS="$RUN/model_kwargs.pkl"
DATA_DIR="$CEPH/colliderml"
DATASET="colliderml_ttbar_full/1:1.0.0"

REPO="$HOME/particleflow"            # envs, Sage builds, outputs
CODE="$HOME/particleflow-main-merge" # MLPF code of the training revision
GPU_TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//')
OUTDIR="$REPO/full_inputs_${MODEL}_${GPU_TAG}"

SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')
SAGE_DIR="$REPO/envs/sage/sm${SM}"
if [ ! -d "$SAGE_DIR/sageattention" ]; then
    echo "ERROR: no SageAttention build for SM${SM} at $SAGE_DIR" >&2
    exit 1
fi
case "$SM" in
    80|86) SA2="sage_attention_2_fp16pv_fp16" ;;
    90)    SA2="sage_attention_2_fp8pv_fp16" ;;
    *)     echo "ERROR: no SageAttention2 variant configured for SM${SM}" >&2; exit 1 ;;
esac
# fp32_efficient runs first automatically as the reference.
VARIANTS="flash_attention_2_fp16 $SA2 sage_attention_varlen_fp16"
echo "Model: $MODEL  Variants: $VARIANTS  Output: $OUTDIR"

cd "$CODE"
git log -1 --format='MLPF code: %H %s'
export PYTHONPATH="$CODE:$CODE/scripts/benchmarking:$SAGE_DIR:${PYTHONPATH:-}"
PY="$REPO/envs/ort-gpu/.venv/bin/python"

$PY scripts/benchmarking/benchmark.py \
    --checkpoint $CKPT \
    --data-dir $DATA_DIR \
    --dataset $DATASET \
    --split test \
    --num-events $NUM_EVENTS \
    --outdir $OUTDIR \
    --model-kwargs $KWRGS \
    --allow-partial-state \
    --warmup-iters 3 \
    --pdf \
    --repeats 10 \
    --batch-sizes $BATCH_SIZES \
    --pad-bin-size 8 \
    --compile-mode default \
    --warmup-seq-len $WARMUP_LEN \
    --variants $VARIANTS \
    --compile-dynamic true

$PY scripts/benchmarking/benchmark_physics.py \
    --checkpoint $CKPT \
    --data-dir $DATA_DIR \
    --dataset $DATASET \
    --split test \
    --num-events $PHYS_EVENTS \
    --outdir $OUTDIR \
    --model-kwargs $KWRGS \
    --allow-partial-state \
    --batch-size $PHYS_BATCH \
    --pad-bin-size 8 \
    --compile-mode default \
    --variants $VARIANTS \
    --compile-dynamic true
