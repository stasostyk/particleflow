#!/bin/bash

# One-time setup: install envs/empireai-gh200 plus the "fa3" group on a GH200 node.
# Submit from the repository root. Re-run after scripts/empireai/setup_env.sh, which
# syncs without the group and therefore removes flash-attn-3 again.

#SBATCH --job-name=mlpf_env
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

module purge
export PATH="$HOME/.local/bin-arm64:$PATH"  # ARM64 build of uv
unset VIRTUAL_ENV CONDA_PREFIX UV_PYTHON PYTHONPATH

source scripts/empireai/environment.sh
export UV_PROJECT_ENVIRONMENT="$MLPF_GH200_ENV"
# Use the normal uv cache in home: packages are shared with other envs and hard-linked.
export UV_CACHE_DIR="$HOME/.cache/uv"
uv sync --project envs/empireai-gh200 --python 3.11 --locked --group fa3

python - <<'PY'
import torch
from importlib.metadata import version
from flash_attn_3.flash_attn_interface import flash_attn_varlen_func
import mlpf.model.mlpf
print("PyTorch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0),
      "| flash-attn-3", version("flash-attn-3"))
PY
