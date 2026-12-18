#!/bin/bash

#SBATCH --job-name=mlpf_fa3
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=04:00:00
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

python scripts/benchmarking/tuning/input_size/input_size.py \
    --checkpoint $CKPT \
    --model-kwargs $KWRGS \
    --pad-bin-size 128 \
    --reference fp32_efficient \
    --output-pdf fp8_study/input_size_realpool.pdf \
    --num-events 3000 \
    --real-pool real_pool/test300.pt \
    --save-reference /nobackup/proj/disk/ehpc-ben-2026b12-038/shared/colliderml/references_realpool
