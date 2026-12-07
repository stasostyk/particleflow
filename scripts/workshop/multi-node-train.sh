#!/bin/bash
# Train MLPF on several nodes at once with PyTorch DDP. From the repository root:
#   sbatch scripts/workshop/multi-node-train.sh              # 2 nodes x 4 GPUs
#   sbatch --nodes=4 scripts/workshop/multi-node-train.sh    # 16 GPUs: compare the events/s!
#SBATCH --job-name=mlpf_workshop
#SBATCH --account=try26_CERN
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --time=00:20:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1    # one torchrun per node, which starts one training process per GPU
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --output=%x_%j.out

set -euo pipefail

module --force purge
module load python/3.11.7 cuda

PYTHON=envs/ort-gpu/.venv/bin/python
EXP=$SCRATCH/mlpf_workshop/$SLURM_JOB_ID
mkdir -p $EXP
export PYTHONPATH=$PWD SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK
MASTER=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)  # all processes meet on the first node

echo "Job $SLURM_JOB_ID started $(date)"
echo "Nodes: $SLURM_JOB_NODELIST (master: $MASTER)"
nvidia-smi -L
echo "Experiment dir: $EXP"
echo

srun $PYTHON -m torch.distributed.run --nnodes=$SLURM_NNODES --nproc-per-node=4 \
    --rdzv-backend=c10d --rdzv-endpoint=$MASTER:29500 \
    mlpf/pipeline.py --spec-file particleflow_spec.yaml --model-name mlpf-workshop --production-name colliderml \
    --data-dir $FAST --experiment-dir $EXP train --gpus 4 "$@" > $EXP/output.log 2>&1 &

$PYTHON -u scripts/workshop/progress.py $EXP $!  # prints loss, speed and accuracy while training runs

echo
echo "Job $SLURM_JOB_ID finished $(date)"
