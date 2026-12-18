#!/bin/bash
# Why SageAttention2 is not faster on the A100: times the attention call alone
# (scripts/benchmarking/tuning/sage_kernel_microbench.py) at head_dim 32/64/128, and lists
# the tensor-core instructions in the Triton (packed varlen) kernel.
#     sbatch scripts/benchmarking/tuning/cineca/benchmark_sage_kernel.sh

#SBATCH --job-name=sage_kernel
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --account=try26_CERN
#SBATCH --time=00:30:00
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
nvidia-smi
export PYTHONPATH="$PWD:$PWD/scripts/benchmarking:$PWD/envs/sage/sm80:${PYTHONPATH:-}"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton_$SLURM_JOB_ID"  # Fresh: only this run's kernels.
envs/ort-gpu/.venv/bin/python scripts/benchmarking/tuning/sage_kernel_microbench.py \
    --out logs_slurm/sage_kernel_microbench_$SLURM_JOB_ID.json
echo "Tensor-core instructions in the Triton kernels (PTX):"
find "$TRITON_CACHE_DIR" -name '*.ptx' -print0 | xargs -0 grep -ohE 'mma\.sync[a-z0-9.]*' | sort | uniq -c
echo "Done $(date)"
