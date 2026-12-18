#!/bin/bash
# Settings: config.yaml. From the repository root (add --smoke for a quick test):
#     scripts/benchmarking/experiments/graph5_benchmark_variants_across_batch_size_tracks_clusters/openlab_rtx6000.sh
# CUDA_VISIBLE_DEVICES selects the GPU (default 0).
exec bash scripts/benchmarking/shared/run_experiment.sh openlab_rtx6000 graph5_benchmark_variants_across_batch_size_tracks_clusters "$@"
