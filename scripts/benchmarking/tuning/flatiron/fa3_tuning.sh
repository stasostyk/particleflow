#!/bin/bash
# More from FlashAttention-3 on the calo-hits model, one H100 (scripts/benchmarking/tuning/fa3_tuning.py).
# Needs envs/fa3_fp8 (FP8=1 tuning/flatiron/install_fa3.sh). From the repository root:
#     sbatch scripts/benchmarking/tuning/flatiron/fa3_tuning.sh

#SBATCH -t 1:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=h100-80gb

#SBATCH -J fa3_tuning
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge; module load modules/2.4-20250724
module load slurm gcc cmake
nvidia-smi

REPO="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$REPO"
CEPH="/mnt/ceph/users/$USER"
OUT="$REPO/fa3_tuning_h100"; mkdir -p "$OUT"
CODE=$(mktemp -d "/tmp/mlpf_code_${SLURM_JOB_ID:-local}_XXXX"); trap 'rm -rf "$CODE"' EXIT
mkdir -p "$CODE/scripts"
# Committed model code: uncommitted model edits must not enter the comparison.
git archive "${MLPF_REF:-HEAD}" mlpf particleflow_spec.yaml | tar -x -C "$CODE"
cp -r scripts/benchmarking "$CODE/scripts/"
cd "$CODE"; export PYTHONPATH="$CODE:$CODE/scripts/benchmarking:$REPO/envs/fa3_fp8"

dir="$CEPH/colliderml_hits_attention_seed12345_20261206_105809_946381"
"$REPO/envs/ort-gpu/.venv/bin/python" -u scripts/benchmarking/tuning/fa3_tuning.py --checkpoint "$dir/checkpoints/best.pth" \
    --model-kwargs "$dir/model_kwargs.pkl" --data-dir "$CEPH/colliderml" --out "$OUT/hits.json"
