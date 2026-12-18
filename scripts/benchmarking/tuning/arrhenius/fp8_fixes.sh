#!/bin/bash

#SBATCH --job-name=mlpf_fa3
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

source scripts/benchmarking/tuning/arrhenius/environment.sh

CKPT="/nobackup/proj/disk/ehpc-ben-2026b12-038/shared/colliderml/checkpoint-40000.pth"
KWRGS="/nobackup/proj/disk/ehpc-ben-2026b12-038/shared/colliderml/model_kwargs.pkl"
DATA_DIR="/nobackup/proj/disk/ehpc-ben-2026b12-038/shared/"

python scripts/benchmarking/benchmark.py \
    --checkpoint "$CKPT" \
    --data-dir "$DATA_DIR" \
    --dataset small \
    --num-events 100 \
    --outdir fp8_study/model_fixes \
    --model-kwargs "$KWRGS" \
    --allow-partial-state \
    --warmup-iters 1 \
    --pdf \
    --repeats 3 \
    --batch-sizes 1 8 \
    --pad-bin-size 8 \
    --compile-mode default \
    --warmup-seq-len 15000 \
    --variants flash_attention_3_fp16_compiled flash_attention_3_fp8_static_compiled \
        flash_attention_3_fp8_vcs_compiled flash_attention_3_fp8_vcd_compiled \
        flash_attention_3_fp8_kv1024_vcd_compiled flash_attention_3_fp8_kv4096_vcd_compiled \
    --reuse-reference reference-small.pt \
    --compile-dynamic true
