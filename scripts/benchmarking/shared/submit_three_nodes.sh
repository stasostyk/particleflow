#!/bin/bash
# Run experiments on three different nodes of one machine (SETUP.md, section 6): for every graph the
# full run, then two timing-only repeats, each submitted with --exclude= the nodes of the earlier runs
# once those have started. Run on a login node, from the repository root, inside tmux (it waits for
# the jobs to start, which can take hours):
#     scripts/benchmarking/shared/submit_three_nodes.sh MACHINE GRAPH... [-- ARGS FOR EVERY RUN]
#     scripts/benchmarking/shared/submit_three_nodes.sh flatiron_h100 graph1_model_precision_tracks_clusters graph5_benchmark_variants_across_batch_size_tracks_clusters
# GRAPH may be "all": every graph*/ folder that has a script for MACHINE. Checks the queue once per
# POLL seconds (default 120) for all graphs together. Log and list of jobs: logs_slurm/three_nodes_*.log
# SAME_NODE=1: for a machine with one usable node (Flatiron H200): no --exclude; all three runs of a graph
# are submitted at once and Slurm picks the GPUs (run.json records which). State it in the methodology.
set -euo pipefail
MACHINE="$1"; shift
GRAPHS=(); while (($#)) && [[ "$1" != -- ]]; do GRAPHS+=("$1"); shift; done
[[ "${1:-}" == -- ]] && shift
EXTRA=("$@")
POLL="${POLL:-120}"
RESULTS="${RESULTS:-benchmark_results}"   # e.g. RESULTS=benchmark_results_run4: every run of this call goes there
EXP=scripts/benchmarking/experiments
[[ -d "$EXP" ]] || { echo "ERROR: run from the repository root" >&2; exit 1; }
if [[ "${GRAPHS[*]}" == all ]]; then
    GRAPHS=(); for g in "$EXP"/graph*/; do g=$(basename "$g"); [[ -f "$EXP/$g/$MACHINE.sh" ]] && GRAPHS+=("$g"); done
fi
((${#GRAPHS[@]})) || { echo "usage: $0 MACHINE GRAPH... [-- ARGS]" >&2; exit 1; }
for g in "${GRAPHS[@]}"; do [[ -f "$EXP/$g/$MACHINE.sh" ]] || { echo "ERROR: no $EXP/$g/$MACHINE.sh" >&2; exit 1; }; done

STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs_slurm
LOG="logs_slurm/three_nodes_${MACHINE}_${STAMP}.log"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

declare -A JOB STAGE NODES   # per graph: current job, runs submitted (1-3), nodes used so far
submit() {  # graph
    local g="$1" args=() job
    if (( STAGE[$g] > 0 )); then
        if [[ "${SAME_NODE:-}" == 1 ]]; then args=(--comment=same_node); else args=(--exclude="${NODES[$g]}"); fi
        local out="$RESULTS/$g/$MACHINE/${STAMP}_repeat${STAGE[$g]}"
        job=$(sbatch --parsable "${args[@]}" "$EXP/$g/$MACHINE.sh" --timing-only --outdir "$out" "${EXTRA[@]}"); job="${job%%;*}"
        say "$g: repeat ${STAGE[$g]} = job $job, ${NODES[$g]:+not on ${NODES[$g]}, }results in $out"
    else
        local out="$RESULTS/$g/$MACHINE/${STAMP}_full"
        job=$(sbatch --parsable "$EXP/$g/$MACHINE.sh" --outdir "$out" "${EXTRA[@]}"); job="${job%%;*}"
        say "$g: full run = job $job, results in $out"
    fi
    JOB[$g]="$job"; STAGE[$g]=$((STAGE[$g] + 1))
}

say "Machine $MACHINE, ${#GRAPHS[@]} graphs, arguments for every run: ${EXTRA[*]:-none}"
for g in "${GRAPHS[@]}"; do STAGE[$g]=0; NODES[$g]=""; submit "$g"; done
combine_hint() {
    say "When all have finished, combine each graph's three runs (median, min and max):"
    for g in "${GRAPHS[@]}"; do say "  python scripts/benchmarking/shared/combine_three_nodes.py $RESULTS/$g/$MACHINE/${STAMP}_full $RESULTS/$g/$MACHINE/${STAMP}_repeat1 $RESULTS/$g/$MACHINE/${STAMP}_repeat2"; done
}
if [[ "${SAME_NODE:-}" == 1 ]]; then
    for g in "${GRAPHS[@]}"; do submit "$g"; submit "$g"; done
    say "SAME_NODE=1: all runs submitted; the same node is allowed. Each run.json records its GPU (placement.gpu_uuid)."
    combine_hint; exit 0
fi

while :; do
    waiting=0
    sleep "$POLL"
    queue=$(squeue -h -u "$USER" -o "%i %T %N")
    for g in "${GRAPHS[@]}"; do
        [[ -n "${JOB[$g]}" ]] || continue                      # all three submitted, or stopped
        read -r _ state node <<< "$(awk -v j="${JOB[$g]}" '$1==j' <<< "$queue")"
        if [[ -z "${state:-}" ]]; then                          # left the queue without being seen running
            state=$(sacct -nXj "${JOB[$g]}" -o State%20,NodeList%30 | awk '{print $1, $2}')
            node=${state#* }; state=${state%% *}
            if [[ "$state" != COMPLETED && "$state" != RUNNING ]] || [[ -z "$node" || "$node" == None* ]]; then
                say "$g: job ${JOB[$g]} ended as $state before it could be used; no further repeats"
                JOB[$g]=""; continue
            fi
        elif [[ "$state" != RUNNING && "$state" != COMPLETING ]]; then
            waiting=1; continue
        fi
        NODES[$g]="${NODES[$g]:+${NODES[$g]},}$node"
        say "$g: job ${JOB[$g]} runs on $node"
        if (( STAGE[$g] < 3 )); then submit "$g"; waiting=1; else JOB[$g]=""; fi
    done
    (( waiting )) || break
done
say "All runs started. Nodes per graph:"
for g in "${GRAPHS[@]}"; do say "  $g: ${NODES[$g]}"; done
say "Check placement in each run.json; median of the three runs, min and max as error bars (SETUP.md, section 6)."
combine_hint
