#!/bin/bash
# Settings: config.yaml. From the repository root (add --smoke for a quick test):
#     sbatch scripts/benchmarking/experiments/graph5_benchmark_variants_across_batch_size_tracks_clusters/leonardo_a100.sh

#SBATCH --job-name=graph5_leonardo_a100
#SBATCH --partition=boost_usr_prod
#SBATCH --account=try26_CERN
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec bash scripts/benchmarking/shared/run_experiment.sh leonardo_a100 graph5_benchmark_variants_across_batch_size_tracks_clusters "$@"
