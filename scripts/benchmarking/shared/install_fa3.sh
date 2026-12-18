#!/bin/bash
# Install the official FlashAttention-3 wheel (PyTorch index, x86_64 and ARM64) into
# envs/fa3_wheel, for PYTHONPATH; the Python environment itself is not modified.
# For H100 and GH200 only (FP16, BF16 and FP8); the benchmark refuses FA3 on other GPUs.
# Download only, no compilation and no GPU. From the repository root:
#     scripts/benchmarking/shared/install_fa3.sh
# Run it on the architecture of the environment: for GH200, on an ARM64 node.
# PY=... uses another Python environment, TARGET=... another folder.
set -euo pipefail

if [[ $(uname -m) == aarch64 ]]; then ENV=envs/empireai-gh200; else ENV=envs/ort-gpu; fi
PY="${PY:-$ENV/.venv/bin/python}"
TARGET="${TARGET:-envs/fa3_wheel}"
[[ -x "$PY" ]] || { echo "ERROR: no Python at $PY; run from the repository root or set PY" >&2; exit 1; }
command -v uv > /dev/null || { echo "ERROR: uv is not on PATH" >&2; exit 1; }

"$PY" -c "import torch; v = torch.version.cuda; print('torch', torch.__version__, 'CUDA', v)
assert v == '12.8', 'this wheel is built for CUDA 12.8'"
rm -rf "$TARGET.new"
uv pip install --python "$PY" --no-deps --target "$TARGET.new" \
    --index-url https://download.pytorch.org/whl/cu128 flash-attn-3==3.0.1
PYTHONPATH="$TARGET.new" "$PY" -c "
from importlib.metadata import version
from flash_attn_3.flash_attn_interface import flash_attn_varlen_func
print('flash-attn-3', version('flash-attn-3'), 'imports')"
rm -rf "$TARGET"; mv "$TARGET.new" "$TARGET"  # only replace a working install
echo "Done: $TARGET"
