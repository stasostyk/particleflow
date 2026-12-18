#!/bin/sh
# FlashAttention-2 vs SageAttention2 on one GPU: timing (benchmark.py) and
# jet-level physics accuracy vs the FP32 reference (benchmark_physics.py).
# Defaults to an A100-80GB; for H100 override the constraint on submission:
#     sbatch scripts/benchmarking/tuning/flatiron/benchmark_sage.sh                    # A100
#     sbatch --constraint=h100 scripts/benchmarking/tuning/flatiron/benchmark_sage.sh  # H100
# Variants are picked from the GPU: SA2 INT8+FP16-PV on A100, INT8+FP8-PV (Hopper
# sm90 kernel) on H100, plus sageattn_varlen on both. Other clusters:
# sage_attention_2pp_* on SM89/SM120, sage_attention_3_* on SM100/SM120.

#SBATCH -t 2:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --constraint=a100-80gb

#SBATCH -J mlpf_sage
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

RUN="$HOME/colliderml_pu200_pyg-colliderml-pu200-v1_colliderml_20261013_063020_713942"
CKPT="$RUN/checkpoints/checkpoint-40000.pth"
KWRGS="$RUN/model_kwargs.pkl"
DATA_DIR="${DATA_DIR:-$HOME/ceph}"
DATASET="${DATASET:-colliderml_ttbar_pu200_pf/3:1.1.0}"
SPLIT="${SPLIT:-test}"

GPU_TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//')
OUTDIR="${OUTDIR:-sage_vs_flash_${GPU_TAG}}"

# Per-arch SageAttention build from install_sage.sh (e.g. envs/sage/sm80, sm90).
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')
SAGE_DIR="$PWD/envs/sage/sm${SM}"
if [ ! -d "$SAGE_DIR/sageattention" ]; then
    echo "ERROR: no SageAttention build for SM${SM} at $SAGE_DIR; run install_sage.sh with SAGE_ARCHS" >&2
    exit 1
fi
echo "Using SageAttention build: $SAGE_DIR"

# fp32_efficient is always run first as the reference: timing baseline + accuracy target.
# SageAttention2 PV precision follows the hardware: FP16 PV on Ampere, FP8 PV on Hopper.
# sage_attention_varlen_* (sageattn_varlen, Triton, native cu_seqlens) runs on both.
case "$SM" in
    80|86) SA2="sage_attention_2_fp16pv_fp16" ;;
    90)    SA2="sage_attention_2_fp8pv_fp16" ;;
    *)     echo "ERROR: no SageAttention2 variant configured for SM${SM}" >&2; exit 1 ;;
esac
VARIANTS="flash_attention_2_fp16 $SA2 sage_attention_varlen_fp16"
echo "Variants: $VARIANTS"

export PYTHONPATH="$PWD:$PWD/scripts/benchmarking:$SAGE_DIR:${PYTHONPATH:-}"

uv run --project envs/ort-gpu --no-sync python scripts/benchmarking/benchmark.py \
    --checkpoint $CKPT \
    --data-dir $DATA_DIR \
    --dataset $DATASET \
    --split $SPLIT \
    --num-events ${NUM_EVENTS:-50} \
    --outdir $OUTDIR \
    --model-kwargs $KWRGS \
    --allow-partial-state \
    --warmup-iters 3 \
    --pdf \
    --repeats 10 \
    --batch-sizes ${BATCH_SIZES:-1 2 4} \
    --pad-bin-size 8 \
    --compile-mode default \
    --warmup-seq-len 20000 \
    --variants $VARIANTS \
    --compile-dynamic true

uv run --project envs/ort-gpu --no-sync python scripts/benchmarking/benchmark_physics.py \
    --checkpoint $CKPT \
    --data-dir $DATA_DIR \
    --dataset $DATASET \
    --split $SPLIT \
    --num-events ${PHYS_EVENTS:-500} \
    --outdir $OUTDIR \
    --model-kwargs $KWRGS \
    --allow-partial-state \
    --batch-size 8 \
    --pad-bin-size 8 \
    --compile-mode default \
    --variants $VARIANTS \
    --compile-dynamic true
