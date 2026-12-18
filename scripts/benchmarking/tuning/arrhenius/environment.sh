#!/bin/bash
# Source from the repository root inside an Arrhenius GH200 job: activates the
# envs/empireai-gh200 environment created by setup_env.sh (incl. FlashAttention 3).
module purge
deactivate 2>/dev/null || true
unset VIRTUAL_ENV CONDA_PREFIX UV_PROJECT_ENVIRONMENT UV_PYTHON PYTHONPATH

source scripts/empireai/environment.sh
require_arm_environment
export PYTHONPATH="$PWD:$PWD/scripts/benchmarking"
# FlashAttention 2 and SageAttention 2, if built by install_fa2_sage.sh.
for dir in "$PWD/envs/fa2/sm90" "$PWD/envs/sage/sm90"; do
    if [[ -d "$dir" ]]; then PYTHONPATH="$PYTHONPATH:$dir"; fi
done

echo "Node: $(hostname)"
echo "Python: $(which python)"
python --version
nvidia-smi
