#!/bin/bash
# FlashAttention-2 vs FlashAttention-3 on one H100 (scripts/benchmarking/tuning/fa2_vs_fa3.py):
# synthetic sweep, then the track+cluster model and the much longer hits events.
# Needs envs/fa3 (tuning/flatiron/install_fa3.sh). From the repository root:
#     sbatch scripts/benchmarking/tuning/flatiron/fa2_vs_fa3.sh

#SBATCH -t 1:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=h100-80gb

#SBATCH -J fa2_vs_fa3
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge; module load modules/2.4-20250724
module load slurm gcc cmake
nvidia-smi

REPO="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$REPO"
CEPH="/mnt/ceph/users/$USER"
OUT="$REPO/fa2_vs_fa3_h100"; mkdir -p "$OUT"
CODE=$(mktemp -d "/tmp/mlpf_code_${SLURM_JOB_ID:-local}_XXXX"); trap 'rm -rf "$CODE"' EXIT
mkdir -p "$CODE/scripts"
# Committed model code: uncommitted model edits must not enter the comparison.
git archive "${MLPF_REF:-HEAD}" mlpf particleflow_spec.yaml | tar -x -C "$CODE"
cp -r scripts/benchmarking "$CODE/scripts/"
cd "$CODE"; export PYTHONPATH="$CODE:$CODE/scripts/benchmarking:$REPO/envs/fa3"

run() {  # name, model run, extra arguments
    name="$1"; dir="$CEPH/$2"; shift 2
    echo "############ $name"
    "$REPO/envs/ort-gpu/.venv/bin/python" -u scripts/benchmarking/tuning/fa2_vs_fa3.py --checkpoint "$dir/checkpoints/best.pth" \
        --model-kwargs "$dir/model_kwargs.pkl" --data-dir "$CEPH/colliderml" --out "$OUT/$name.json" "$@"
}
run track_cluster colliderml_track_cluster_attention_seed12345_20261202_080056_478292 --synthetic
run hits colliderml_hits_attention_seed12345_20261206_105809_946381 \
    --num-events 16 --batch-sizes 1 8 --kernel-batch 8 --kernel-lengths 20000 35000 60000 --model-repeats 3
