#!/bin/bash
# Settings: config.yaml. From the repository root (add --smoke for a quick test):
#     scripts/benchmarking/experiments/graph4_input_length_from_real_samples_tracks_hits/openlab_rtx6000.sh
# CUDA_VISIBLE_DEVICES selects the GPU (default 0).
exec bash scripts/benchmarking/shared/run_experiment.sh openlab_rtx6000 graph4_input_length_from_real_samples_tracks_hits "$@"
