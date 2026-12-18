#!/bin/bash

#SBATCH --job-name=real_pool
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=00:45:00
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
POOL="real_pool/test300.pt"

# 1) Extract a fixed pool (once): first 30 test events of each of the 10 shards.
if [[ ! -f "$POOL" ]]; then
    python -u scripts/benchmarking/tuning/input_size/extract_real_pool.py \
        --data-dir "$DATA_DIR" --dataset dataset --split test --events-per-shard 30 --out "$POOL"
fi

# 2) Sanity check: attention statistics / FP8 error of pool-sampled events vs full real events.
python -u scripts/benchmarking/tuning/fp8_diagnose.py \
    --checkpoint "$CKPT" --model-kwargs "$KWRGS" --data-dir "$DATA_DIR" \
    --dataset dataset --split test --load-events 200 --real-events 4 \
    --real-pool "$POOL" --synthetic-sizes 500 2000 5000 10000 16000 25000 --splits \
    --out fp8_study/diagnose_pool.json
