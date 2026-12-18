#!/bin/bash

#SBATCH --job-name=mlpf_fa3
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=00:20:00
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

# Re-plot saved physics data (no model runs) for a subset of variants, into a separate PDF.
python scripts/benchmarking/benchmark_physics.py \
    --checkpoint $CKPT --model-kwargs $KWRGS --data-dir $DATA_DIR \
    --dataset dataset --split test --num-events 500 --batch-size 8 \
    --outdir fp8_study/physics_fp8 --plot-only \
    --variants flash_attention_3_fp8_compiled flash_attention_3_fp8_vcs_compiled \
    --report-name physics_fp8_vs_vcs.pdf
