#!/usr/bin/env bash

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

export TORCH_LOGS="recompiles"

echo "======================================"
echo "Benchmark running on $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "======================================"

nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv

# Keep Python and uv off AFS
export HOME="/data/sostykna"
export UV_CACHE_DIR=/data/sostykna/.cache/uv
export UV_PYTHON_INSTALL_DIR=/data/sostykna/.local/share/uv/python
export UV_LINK_MODE=copy
export XDG_CACHE_HOME=/data/sostykna/.cache

CKPT="/data/sostykna/colliderml/checkpoint-40000.pth"
KWRGS="/data/sostykna/colliderml/model_kwargs.pkl"

DATA_DIR="/data/sostykna/"

uv run --project envs/ort-gpu --no-sync python scripts/benchmarking/benchmark.py \
    --checkpoint $CKPT \
    --data-dir $DATA_DIR \
    --dataset small \
    --num-events 100 \
    --outdir test \
    --model-kwargs $KWRGS \
    --allow-partial-state \
    --warmup-iters 1 \
    --pdf \
    --repeats 3 \
    --batch-sizes 1 2 4 8 16\
    --pad-bin-size 8 \
    --compile-mode default \
    --warmup-seq-len 15000 \
    --variants flash_attention_2_fp16 \
    --compile-dynamic true
