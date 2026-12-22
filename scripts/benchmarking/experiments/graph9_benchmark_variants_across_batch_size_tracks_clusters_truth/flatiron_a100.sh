#!/bin/bash
# Settings: config.yaml. From the repository root (add --smoke for a quick test):
#     sbatch scripts/benchmarking/experiments/graph9_benchmark_variants_across_batch_size_tracks_clusters_truth/flatiron_a100.sh

#SBATCH --job-name=graph9_flatiron_a100
#SBATCH --partition=gpu
#SBATCH --constraint=a100-80gb
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding  # only cores of the GPU's socket; memory: run_experiment.sh
#SBATCH --mem=64G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec bash scripts/benchmarking/shared/run_experiment.sh flatiron_a100 graph9_benchmark_variants_across_batch_size_tracks_clusters_truth "$@"
