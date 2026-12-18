#!/bin/bash
# Settings: config.yaml. From the repository root (add --smoke for a quick test):
#     sbatch scripts/benchmarking/experiments/graph5_benchmark_variants_across_batch_size_tracks_clusters/arrhenius_gh200.sh

#SBATCH --job-name=graph5_arrhenius_gh200
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec bash scripts/benchmarking/shared/run_experiment.sh arrhenius_gh200 graph5_benchmark_variants_across_batch_size_tracks_clusters "$@"
