#!/bin/bash
# SageAttention kernel tuning on the three full-input models (sage_tuning.py).
# Build first: install_sage_d32.sh. Submit from the repository root:
#     sbatch scripts/benchmarking/tuning/flatiron/sage_tuning.sh                          # A100
#     sbatch --constraint=h100-80gb scripts/benchmarking/tuning/flatiron/sage_tuning.sh   # H100 PCIe

#SBATCH -t 3:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --constraint=a100-80gb
#SBATCH -J sage_tuning
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -eu
module --force purge; module load modules/2.4-20250724
module load slurm gcc cmake
nvidia-smi

REPO="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$REPO"
CEPH="/mnt/ceph/users/$USER"
SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')
GPU_TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//')
SAGE_DIR="$REPO/envs/sage/sm${SM}_d32"
OUTDIR="$REPO/sage_tuning_${GPU_TAG}"
[ -d "$SAGE_DIR/sageattention" ] || { echo "ERROR: no build at $SAGE_DIR" >&2; exit 1; }
mkdir -p "$OUTDIR"
export PYTHONPATH="$REPO:$REPO/scripts/benchmarking:$SAGE_DIR:${PYTHONPATH:-}"

status=0
run() {  # name, run directory, extra arguments; one failing model does not stop the rest
    name="$1"; dir="$CEPH/$2"; shift 2
    echo "############ $name"
    "$REPO/envs/ort-gpu/.venv/bin/python" scripts/benchmarking/tuning/sage_tuning.py \
        --checkpoint "$dir/checkpoints/best.pth" --model-kwargs "$dir/model_kwargs.pkl" \
        --data-dir "$CEPH/colliderml" --out "$OUTDIR/$name.json" "$@" || status=1
}
run hits colliderml_hits_attention_seed12345_20261206_105809_946381 \
    --num-events 32 --batch-sizes 1 8 --kernel-batch 8
run track_cluster colliderml_track_cluster_attention_seed12345_20261202_080056_478292 \
    --num-events 256 --batch-sizes 1 64 --kernel-batch 64 --kernel-lengths 400 750 1500
run track_calohit colliderml_track_calohit_attention_seed12345_20261206_110139_717711 \
    --num-events 32 --batch-sizes 1 8 --kernel-batch 8
exit $status
