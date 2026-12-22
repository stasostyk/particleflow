#!/bin/bash
# Settings: config.yaml. From the repository root (add --smoke for a quick test):
#     sbatch scripts/benchmarking/experiments/graph9_benchmark_variants_across_batch_size_tracks_clusters_truth/arrhenius_gh200.sh

#SBATCH --job-name=graph9_arrhenius_gh200
#SBATCH --partition=gpu
#SBATCH --account=ehpc-ben-2026b12-038-gpu
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72  # the whole superchip: no other job shares its CPU
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding  # only the cores of the GPU's superchip
#SBATCH --mem=64G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-72}"  # PyTorch would start 288 threads
exec bash scripts/benchmarking/shared/run_experiment.sh arrhenius_gh200 graph9_benchmark_variants_across_batch_size_tracks_clusters_truth "$@"
