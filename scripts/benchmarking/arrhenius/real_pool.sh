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

module purge

module load GPU/buildenv-gcccuda/2026.03-cu13.0
module load GPU/Python/3.13.5-bare-gcc-2025b-eb

export PATH="$HOME/.local/bin-arm64:$PATH"

echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version
nvidia-smi

deactivate 2>/dev/null || true

unset VIRTUAL_ENV
unset CONDA_PREFIX
unset UV_PROJECT_ENVIRONMENT
unset UV_PYTHON
export UV_PROJECT_ENVIRONMENT="$PWD/envs/ort-gh200/.venv"
export UV_PYTHON_DOWNLOADS=never

export TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS=4
export UV_PYTHON_DOWNLOADS=never

# uv sync \
#     --project envs/ort-gh200 \
#     --python "$(which python)"

# Avoid accidental Python/user-site contamination
export PYTHONNOUSERSITE=1

# Restrict locally compiled CUDA code to Hopper
export TORCH_CUDA_ARCH_LIST="9.0a"

CKPT="/nobackup/proj/disk/ehpc-ben-2026b12-038/shared/colliderml/checkpoint-40000.pth"
KWRGS="/nobackup/proj/disk/ehpc-ben-2026b12-038/shared/colliderml/model_kwargs.pkl"
DATA_DIR="/nobackup/proj/disk/ehpc-ben-2026b12-038/shared/"
POOL="real_pool/test300.pt"
export PYTHONPATH="$PWD:$PWD/scripts/benchmarking:${PYTHONPATH:-}"

# # 1) Extract a fixed pool: first 30 test events of each of the 10 shards.
# uv run --project envs/ort-gh200 --no-sync python -u scripts/benchmarking/extract_real_pool.py \
#     --data-dir "$DATA_DIR" --dataset dataset --split test --events-per-shard 30 --out "$POOL"

# 2) Sanity check: attention statistics / FP8 error of pool-sampled events vs full real events.
uv run --project envs/ort-gh200 --no-sync python -u scripts/benchmarking/fp8_diagnose.py \
    --checkpoint "$CKPT" --model-kwargs "$KWRGS" --data-dir "$DATA_DIR" \
    --dataset dataset --split test --load-events 200 --real-events 4 \
    --real-pool "$POOL" --synthetic-sizes 500 2000 5000 10000 16000 25000 --splits \
    --out fp8_study/diagnose_pool.json
