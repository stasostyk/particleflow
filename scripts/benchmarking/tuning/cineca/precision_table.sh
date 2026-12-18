#!/bin/bash
# Precision table of the track+cluster model on one Leonardo A100
# (scripts/benchmarking/precision_table.py). Submit from the repository root:
#     sbatch scripts/benchmarking/tuning/cineca/precision_table.sh [--enc32]
#     sbatch --qos=boost_qos_dbg --time=00:30:00 scripts/benchmarking/tuning/cineca/precision_table.sh --smoke
# Submit again with the same options to continue an interrupted run. On another cluster,
# change the #SBATCH lines, the modules and the settings below; keep the python command.

#SBATCH --job-name=precision_table
#SBATCH --partition=boost_usr_prod
#SBATCH --account=try26_CERN
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge
module load python gcc cmake cuda/12.6

LABEL="Leonardo, A100"
OUTDIR="$PWD/precision_table_leonardo_A100"
DATA_DIR="$FAST"
RUN_DIR="$FAST/colliderml/colliderml_track_cluster_attention_seed12345_20261202_080056_478292"
CODE="$SCRATCH/mlpf_bench_code/$SLURM_JOB_ID"
case " $* " in *" --smoke "*) OUTDIR="${OUTDIR}_smoke" ;; esac

# Run a snapshot: every measurement is a new process, so later edits to the repository
# would otherwise change the code halfway through.
mkdir -p "$CODE/scripts"
cp -r mlpf particleflow_spec.yaml "$CODE/"
cp -r scripts/benchmarking "$CODE/scripts/"

envs/ort-gpu/.venv/bin/python -u "$CODE/scripts/benchmarking/precision_table.py" run \
    --run-dir "$RUN_DIR" --data-dir "$DATA_DIR" --outdir "$OUTDIR" --label "$LABEL" "$@"
