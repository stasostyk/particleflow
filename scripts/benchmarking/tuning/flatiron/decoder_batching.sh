#!/bin/bash
# Set decoder with per-event Python loops (commit OLD) vs the batched version in the
# working tree: speed, GPU utilization and jets on the track+cluster model, same GPU.
#     sbatch scripts/benchmarking/tuning/flatiron/decoder_batching.sh                         # H100
#     sbatch --constraint=a100-80gb scripts/benchmarking/tuning/flatiron/decoder_batching.sh  # A100

#SBATCH -t 1:00:00
#SBATCH -N 1
#SBATCH --tasks-per-node=1
#SBATCH -p gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --constraint=h100-80gb

#SBATCH -J decoder_batching
#SBATCH -o logs_slurm/log_%x_%j.out
#SBATCH -e logs_slurm/log_%x_%j.err

set -euo pipefail
module --force purge; module load modules/2.4-20250724
module load slurm gcc cmake
nvidia-smi

OLD="${OLD:-c888c4a2}"
REPO="${SLURM_SUBMIT_DIR:-$PWD}"; cd "$REPO"
CEPH="/mnt/ceph/users/$USER"
RUN="$CEPH/colliderml_track_cluster_attention_seed12345_20261202_080056_478292"
GPU_TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr -cs 'A-Za-z0-9' '_' | sed 's/_$//')
OUT="$REPO/decoder_batching_${GPU_TAG}_${SLURM_JOB_ID:-local}"
PY="$REPO/envs/ort-gpu/.venv/bin/python"
VARIANTS="flash_attention_2_fp16 flash_attention_2_fp16_tf32 flash_attention_2_fp16_model_enc32"

# Two snapshots that differ only in the decoder files.
CODE=$(mktemp -d "/tmp/mlpf_code_${SLURM_JOB_ID:-local}_XXXX")
trap 'rm -rf "$CODE"' EXIT
for version in old new; do
    mkdir -p "$CODE/$version/scripts" "$OUT/$version"
    cp -r mlpf particleflow_spec.yaml "$CODE/$version/"
    cp -r scripts/benchmarking "$CODE/$version/scripts/"
done
for f in set_decoder.py tracker_momentum_readout.py; do
    git show "$OLD:mlpf/model/$f" > "$CODE/old/mlpf/model/$f"
done
diff -rq "$CODE/old" "$CODE/new" || true

common=(--checkpoint "$RUN/checkpoints/best.pth" --model-kwargs "$RUN/model_kwargs.pkl"
        --data-dir "$CEPH/colliderml" --dataset colliderml_ttbar_full/1:1.0.0 --split "test[:2500]"
        --allow-partial-state --pad-bin-size 8 --warmup-seq-len 1664)
in_snapshot() {  # version, script, arguments
    version="$1"; script="$2"; shift 2
    (cd "$CODE/$version" && PYTHONPATH="$PWD:$PWD/scripts/benchmarking" "$PY" -u "scripts/benchmarking/$script" "${common[@]}" "$@")
}

for variant in $VARIANTS; do
    for version in old new; do
        echo "######## timing $variant $version"
        ref="$OUT/$version/reference_predictions.pt"
        if [ -f "$ref" ]; then ref_option=(--reuse-reference "$ref"); else ref_option=(--save-reference "$ref"); fi
        in_snapshot "$version" benchmark.py --variants "$variant" --outdir "$OUT/$version/$variant" \
            --num-events 256 --batch-sizes 1 16 64 --repeats 3 --warmup-iters 3 "${ref_option[@]}" \
            > "$OUT/$version/$variant.log" 2>&1 || { tail -n 30 "$OUT/$version/$variant.log"; exit 1; }
    done
done
"$PY" scripts/benchmarking/tuning/decoder_batching_report.py timing "$OUT"

for version in old new; do
    echo "######## jets vs generator jets: $version"
    in_snapshot "$version" benchmark_physics_truth.py --variants flash_attention_2_fp16 \
        --outdir "$OUT/$version" --num-events 1000 --batch-size 16 > "$OUT/$version/physics.log" 2>&1 \
        || { tail -n 30 "$OUT/$version/physics.log"; exit 1; }
done
PYTHONPATH="$REPO:$REPO/scripts/benchmarking" "$PY" scripts/benchmarking/tuning/decoder_batching_report.py physics "$OUT"
