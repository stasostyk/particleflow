#!/bin/bash
# Train MLPF on several GPU nodes at once. Run from the repository root:
#   sbatch --reservation=cern --nodes=1 scripts/workshop/multi-node-train.sh    # 1 node  x 4 GPUs
#   sbatch --reservation=cern --nodes=2 scripts/workshop/multi-node-train.sh    # 2 nodes x 4 GPUs
# Training options go after the script name, e.g. ... multi-node-train.sh --num_workers 1
#SBATCH --job-name=mlpf_workshop
#SBATCH --account=vega-training-users
#SBATCH --partition=gpu
#SBATCH --time=00:05:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1    # one launcher per node; it starts one training process per GPU
#SBATCH --gres=gpu:4           # GPUs per node
#SBATCH --cpus-per-task=32     # CPUs per node, mostly for loading data
#SBATCH --mem=240G
#SBATCH --output=%x_%j.out

set -e

PYTHON=${PYTHON:-$PWD/envs/ort-gpu/.venv/bin/python}   # the environment inside this checkout
DATA_DIR=/ceph/hpc/data/vega-training-users/mlpf/tensorflow_datasets/colliderml
EXP=$HOME/mlpf_workshop/$SLURM_JOB_ID   # results of this job
mkdir -p $EXP

export PYTHONPATH=$PWD OMP_NUM_THREADS=1
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK        # give srun all the CPUs requested above
MASTER=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)  # all processes meet on the first node
PORT=$((20000 + SLURM_JOB_ID % 20000))               # a different port for every job

echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, results in $EXP"

# Start one torchrun per node (in the background); node number 0 coordinates the others
srun bash -c "$PYTHON -m torch.distributed.run \
    --nnodes=$SLURM_NNODES --node-rank=\$SLURM_NODEID --nproc-per-node=$SLURM_GPUS_ON_NODE \
    --master-addr=$MASTER --master-port=$PORT \
    mlpf/pipeline.py --spec-file particleflow_spec.yaml --model-name mlpf-workshop --production-name colliderml \
    --data-dir $DATA_DIR --experiment-dir $EXP train --gpus $SLURM_GPUS_ON_NODE $*" > $EXP/output.log 2>&1 &
TRAINING=$!

$PYTHON -u scripts/workshop/progress.py $EXP $TRAINING   # live view of loss, speed and accuracy
wait $TRAINING   # the job fails if the training failed
