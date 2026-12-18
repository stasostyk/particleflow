#!/bin/bash

#SBATCH --job-name=mlpf_fa3
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=02:00:00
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

# Whole real events: scan all 10x1000 test events once (cached in --selection),
# 20 sizes from min to max, 20 real events per size.
python scripts/benchmarking/tuning/input_size/real_event_sizes.py \
    --data-dir "$DATA_DIR" --dataset dataset --split test --scan-per-shard 1000 \
    --num-points 20 --events-per-point 20 --calibration-events 32 \
    --selection real_pool/real_sizes.pt \
    --checkpoint "$CKPT" --model-kwargs "$KWRGS" --pad-bin-size 128 --repeats 20 \
    --output-pdf fp8_study/real_event_sizes.pdf \
    --save-reference /nobackup/proj/disk/ehpc-ben-2026b12-038/shared/colliderml/references_real_sizes
