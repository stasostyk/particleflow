#!/bin/bash
# Precision table of the track+cluster model on one Flatiron GPU
# (scripts/benchmarking/precision_table.py), including the rows with the input
# encoder and residual stream in FP32. Submit from the repository root:
#     sbatch scripts/benchmarking/tuning/flatiron/precision_table.sh                         # H100
#     sbatch --constraint=a100-80gb scripts/benchmarking/tuning/flatiron/precision_table.sh  # A100
#     ATTENTION=fa3 sbatch scripts/benchmarking/tuning/flatiron/precision_table.sh           # H100, FlashAttention-3
# Label and output directory follow the GPU. Submit again to continue an interrupted run.
# Extra arguments are passed on; --smoke is a quick test with its own output directory.

#SBATCH -t 4:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=h100-80gb

#SBATCH -J precision_table
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge; module load modules/2.4-20250724
module load slurm gcc cmake
nvidia-smi

REPO="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$REPO"
CEPH="/mnt/ceph/users/$USER"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
case "$GPU_NAME" in
    *H100*) GPU=H100 ;;
    *A100*) GPU=A100 ;;
    *) echo "ERROR: expected an A100 or H100, got $GPU_NAME" >&2; exit 1 ;;
esac
ATTENTION="${ATTENTION:-fa2}"; LABEL="Flatiron, $GPU"; OUTDIR="$REPO/precision_table_${GPU,,}"
if [ "$ATTENTION" != fa2 ]; then
    LABEL="$LABEL, ${ATTENTION^^}"; OUTDIR="${OUTDIR}_$ATTENTION"
    export PYTHONPATH="$REPO/envs/fa3:${PYTHONPATH:-}"  # tuning/flatiron/install_fa3.sh
fi
case " $* " in *" --smoke "*) OUTDIR="${OUTDIR}_smoke" ;; esac

# Run a snapshot: every measurement is a new process, so later edits to the
# repository would otherwise change the code halfway through. The model code is
# the committed one, so uncommitted model edits never enter a table.
CODE=$(mktemp -d "/tmp/mlpf_code_${SLURM_JOB_ID:-local}_XXXX")
trap 'rm -rf "$CODE"' EXIT
mkdir -p "$CODE/scripts"
git archive "${MLPF_REF:-HEAD}" mlpf particleflow_spec.yaml | tar -x -C "$CODE"
cp -r scripts/benchmarking "$CODE/scripts/"

envs/ort-gpu/.venv/bin/python -u "$CODE/scripts/benchmarking/precision_table.py" run --enc32 \
    --run-dir "$CEPH/colliderml_track_cluster_attention_seed12345_20261202_080056_478292" \
    --data-dir "$CEPH/colliderml" \
    --outdir "$OUTDIR" \
    --label "$LABEL" --attention "$ATTENTION" "$@"
