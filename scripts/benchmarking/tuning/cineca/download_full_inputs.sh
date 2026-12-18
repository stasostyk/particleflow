#!/bin/bash
# Download the full-input ColliderML models (track+cluster, track+calohit) and
# the FIRST 2,500 TEST EVENTS of their dataset (colliderml_ttbar_full 1.0.0,
# configuration 1) into $FAST:
#     $FAST/colliderml/<run>/                checkpoints, model_kwargs.pkl, configs, logs
#     $FAST/colliderml_ttbar_full/1/1.0.0/   partial TFDS dataset (--data-dir $FAST)
#
# Only the first NUM_SHARDS of 256 test shards are fetched (~39 events and
# ~42 MB each); the whole dataset is ~107 GB. TFDS metadata still describes the
# complete dataset, so always read a slice inside the downloaded range:
#     --split "test[:2500]"
#
# Compute nodes have no internet: run on a login node or the serial partition,
# from the repository root:
#     bash   scripts/benchmarking/tuning/cineca/download_full_inputs.sh
#     sbatch scripts/benchmarking/tuning/cineca/download_full_inputs.sh
# On another cluster, set FAST to any directory; RUNS selects the models:
#     FAST=/my/scratch RUNS=colliderml_track_cluster_attention_seed12345_20261202_080056_478292 \
#         bash scripts/benchmarking/tuning/cineca/download_full_inputs.sh

#SBATCH --job-name=mlpf_download
#SBATCH --partition=lrd_all_serial
#SBATCH --account=try26_CERN
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs_slurm/log_%x_%j.out
#SBATCH --error=logs_slurm/log_%x_%j.err

set -euo pipefail

NUM_SHARDS="${NUM_SHARDS:-64}"   # 64 shards = 2,500 events
HF="$PWD/envs/ort-gpu/.venv/bin/hf"

# Pinned revisions of the Hub repositories (checked 2026-12-15).
MODEL_REV=5a5fb48e334ca9878d49a3c59356cedc4f5b5efd
DATA_REV=2990c37a645f0f8442eafeb4470eac12940861bb
MODEL_SRC=colliderml/full/tfds-1.0.0
DATA_SRC=tensorflow_datasets/colliderml/colliderml_ttbar_full/1/1.0.0
RUNS="${RUNS:-colliderml_track_cluster_attention_seed12345_20261202_080056_478292
colliderml_track_calohit_attention_seed12345_20261206_110139_717711}"

STAGE="$FAST/.hf_staging"   # same filesystem: moving into place is a rename
DATA_DST="$FAST/colliderml_ttbar_full/1/1.0.0"
export HF_HOME="$STAGE/cache"
mkdir -p "$STAGE" "$FAST/colliderml" "$DATA_DST"

for run in $RUNS; do
    if [ -d "$FAST/colliderml/$run" ]; then echo "$run already present"; continue; fi
    "$HF" download jpata/particleflow --revision "$MODEL_REV" \
        --include "$MODEL_SRC/$run/*" --local-dir "$STAGE/models"
    mv "$STAGE/models/$MODEL_SRC/$run" "$FAST/colliderml/$run"
done

files=("$DATA_SRC/dataset_info.json" "$DATA_SRC/features.json" "$DATA_SRC/metadata.json")
for ((i = 0; i < NUM_SHARDS; i++)); do
    name=$(printf 'colliderml_ttbar_full-test.array_record-%05d-of-00256' "$i")
    [ -f "$DATA_DST/$name" ] || files+=("$DATA_SRC/$name")
done
"$HF" download jpata/particleflow "${files[@]}" --repo-type dataset \
    --revision "$DATA_REV" --local-dir "$STAGE/data" --max-workers 4
mv "$STAGE/data/$DATA_SRC"/* "$DATA_DST/"

rm -rf "$STAGE"
du -sh "$FAST"/colliderml/*/ "$DATA_DST"
echo "Done $(date)"
