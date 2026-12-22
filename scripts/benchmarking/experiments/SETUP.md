# Setting up and running the experiments

How to go from a fresh clone to results on each machine. `README.md` describes what the
experiments measure.

Run all commands from the repository root. On every machine: set up once, run the smoke tests,
then start the full runs.

| Machine | `M` | `DATA_DIR` | Attention libraries | Start with |
|---|---|---|---|---|
| Leonardo, A100 | `leonardo_a100` | `$FAST` | FA2, Sage | `sbatch` |
| Flatiron, A100 | `flatiron_a100` | see below | FA2, Sage | `sbatch` |
| Flatiron, H100 | `flatiron_h100` | see below | FA2, FA3, Sage | `sbatch` |
| Flatiron, H200 | `flatiron_h200` | see below | FA2, FA3, Sage | `sbatch` |
| Arrhenius, GH200 | `arrhenius_gh200` | `/nobackup/proj/disk/ehpc-ben-2026b12-038/shared` | FA2, FA3, Sage | `sbatch` |
| openlab, RTX PRO 6000 | `openlab_rtx6000` | `/data/sostykna` | FA2, Sage | `bash` |
| openlab, L4 | `openlab_l4` | `/data/sostykna` | FA2, Sage | `bash` |

The paths are set in `platforms.yaml`, the Slurm account and partition in the `#SBATCH` lines of
each script. Change them there if yours are different.

## 1. One-time setup

### All machines except Arrhenius

```
mkdir -p logs_slurm
uv sync --project envs/ort-gpu
```

This installs PyTorch and FlashAttention 2. Then download the models and 8192 test events of each
dataset (about 10 GB), on a node with internet access. Repeating the command resumes it, and an
earlier download of 2500 events is completed by adding the missing shards.

In graphs 1-6 the timed event counts are powers of two, so every timed batch is full: 8192 events
(graph 5), 2048 (graph 1), 1024 (graph 6) or 512 (graph 2); the input-length graphs 3 and 4 choose 128 events
per size bin from 8192 scanned ones. Graphs 5 and 6 time the same number of batches at every batch
size (`batches_per_size`): batch size B uses the first N*B events, with N = 32 for graph 5 (32 events
at B=1, all 8192 at B=256) and N = 64 for graph 6 (64 events at B=1, all 1024 at B=16).
Every variant uses the same events at a batch size, so speedups are unaffected; the three runs also
use the same events, so the error bars do not include how typical those events are. From the Dec 21
runs: graph 5's small events take about the same time whatever their size (within 1%), while graph
6's events fill the GPU, so their time grows with their size: its points at batch 1, 2, 4, 8 and 16
can be off by about 8%, 5.5%, 4%, 2.5% and 2% from the throughput of all events.
The valid-truth graphs 7-9 are about correctness, not speed,
and keep 2500 events. The jet comparisons (physics) use the first 2500 events in every graph.

```
python3 scripts/benchmarking/shared/download_full_inputs.py DATA_DIR
```

Flatiron uses a different layout: the datasets are in `/mnt/ceph/users/$USER/colliderml/` and the
model folders are directly in `/mnt/ceph/users/$USER/`. After downloading, move them there or
change `platforms.yaml`.

Build SageAttention for the GPU of the machine. This needs internet access and a CUDA 12 `nvcc`,
but no GPU. The script loads the modules on Leonardo and Flatiron; on openlab, put `nvcc` on `PATH`.

```
scripts/benchmarking/shared/install_sage.sh 8.0      # Leonardo
scripts/benchmarking/shared/install_sage.sh 8.9      # openlab L4
scripts/benchmarking/shared/install_sage.sh 12.0     # openlab RTX PRO 6000
sbatch -p genx -c 16 --mem=64G -t 1:30:00 scripts/benchmarking/shared/install_sage.sh   # Flatiron: 8.0 and 9.0
```

Flatiron H100 and H200 also need FlashAttention 3:

```
scripts/benchmarking/shared/install_fa3.sh
```

### Arrhenius

The GH200 is an ARM machine with its own environment. Submit the second job when the first has
finished.

```
mkdir -p logs_slurm
python3 scripts/benchmarking/shared/download_full_inputs.py /nobackup/proj/disk/ehpc-ben-2026b12-038/shared
sbatch scripts/benchmarking/tuning/arrhenius/setup_env.sh
sbatch scripts/benchmarking/tuning/arrhenius/install_fa2_sage.sh
```

### CPU, GPU and memory placement

Timings are only comparable if each run's CPU cores and memory sit next to its GPU. Cores or
memory on another socket or superchip slow down the CPU side and the copies to the GPU, most of
all at small batch sizes. Every run records where it ran in `run.json` under `placement`: host,
the job's cores (`cpus`), the cores attached to the GPU (`gpu_cpus`), their NUMA node and the
memory binding (`membind`). `run_experiment.sh` prints the same line at the start of the log.

How the placement is enforced differs per machine:

| Machine | Cores next to the GPU | Memory next to the GPU |
|---|---|---|
| Arrhenius, GH200 | `#SBATCH --gres-flags=enforce-binding` in the job scripts | `numactl --cpunodebind=N --membind=N`, added by `run_experiment.sh` |
| Flatiron | `#SBATCH --gres-flags=enforce-binding` in the job scripts | `numactl --membind=N` (N = the GPU's NUMA node), added by `run_experiment.sh` |
| Leonardo | not set yet: see below | not set yet: see below |
| openlab | not set yet: see below | not set yet: see below |

**Arrhenius.** A job gets one of the node's four superchips: 72 cores, their GPU and their
memory. `--gres-flags=enforce-binding` makes Slurm give only the cores of the GPU's superchip.
`run_experiment.sh` then binds the run and its memory to that superchip's NUMA node with
`numactl`. If the cores, the GPU's cores and the NUMA node do not agree, or `numactl` is missing,
it prints `WARNING: not bound to one superchip` and runs without binding; `membind` in `run.json`
is then `none`.

**Flatiron.** The nodes have two sockets of 32 cores, with GPUs on both (`Gres=gpu:...(S:0-1)`).
`--gres-flags=enforce-binding` gives the job only cores of its GPU's socket (8 cores, well below
32). `run_experiment.sh` reads the GPU's cores and NUMA node from `nvidia-smi topo -m`, checks that all
of the job's cores are among them and starts the run with `numactl --membind=N`. If they are not, the
job stops with an `ERROR` (`MLPF_ALLOW_UNBOUND=1` runs it anyway, without binding; `--dry-run` never stops).

**Other Slurm machines.** Check first whether Slurm knows which socket each GPU belongs to, and
which cores and NUMA node belong to the GPU:

```
scontrol show node <node> | grep Gres      # e.g. gpu:4(S:0-1): GPUs are bound to sockets
nvidia-smi topo -m                         # in a job: "CPU Affinity" and "NUMA Affinity" of GPU0
```

- If `Gres` shows sockets (`S:...`) and the node has more than one socket, add
  `#SBATCH --gres-flags=enforce-binding` to that machine's job scripts. Ask for no more cores per
  GPU than one socket has, or the job never starts.
- For the memory, bind it to the GPU's NUMA node: in the job script, start the run with
  `numactl --membind=N` (`N` = "NUMA Affinity" of GPU0). Slurm already limits the cores.
  `run_experiment.sh` binds only on Arrhenius, where a job owns a whole NUMA node; on other
  machines the job usually gets only part of one, which its check does not accept.

**openlab** (no Slurm, the whole machine): put the run on the NUMA node of the GPU chosen with
`CUDA_VISIBLE_DEVICES`; the setting is inherited by everything the script starts.

```
nvidia-smi topo -m                         # "NUMA Affinity" of the GPU in use: N
numactl --cpunodebind=N --membind=N bash scripts/benchmarking/experiments/<graph>/$M.sh
```

Whatever the machine, check `placement` in `run.json` after the run.

## 2. Smoke tests

These run all nine experiments with few events. Their timings are not results.

Slurm machines:

```
M=leonardo_a100
for g in scripts/benchmarking/experiments/graph*/; do sbatch --time=2:00:00 $g$M.sh --smoke; done
```

openlab, inside `tmux` (`CUDA_VISIBLE_DEVICES` selects the GPU, default 0):

```
M=openlab_l4
for g in scripts/benchmarking/experiments/graph*/; do
    bash $g$M.sh --smoke 2>&1 | tee logs_slurm/smoke_${M}_$(basename $g).log
done
```

A test has passed if its log ends with `Done <date>` and has no errors:

```
grep -lE "FAILED|Traceback" logs_slurm/*     # lists logs with errors, old ones included
```

A warning that SageAttention 3 was skipped on the RTX PRO 6000 is expected: it does not support
the head size of these models.

## 3. Full runs

Slurm machines:

```
M=leonardo_a100
for g in scripts/benchmarking/experiments/graph*/; do sbatch $g$M.sh; done
```

openlab, inside `tmux`:

```
M=openlab_l4
for g in scripts/benchmarking/experiments/graph*/; do
    bash $g$M.sh 2>&1 | tee logs_slurm/full_${M}_$(basename $g).log
done
```

A job copies the code when it starts, not when it is submitted. Do not switch branches or edit
`mlpf/` or `scripts/benchmarking/` while jobs are waiting in the queue.

Rough estimates of the run time, not yet confirmed by full runs:

| Experiment | H100 | A100 | Slurm limit |
|---|---|---|---|
| graph 1 | 3 h | 3 h | 8 h |
| graph 2 | 7 h | 10 h | 14 h (A100: 16 h) |
| graph 3 | 1 h | 1 h | 3 h |
| graph 4 | 5 h | 5 h | 10 h |
| graph 5 | 4 h | 3 h | 8 h |
| graph 6 | 10 h | 10 h | 18 h |

Graphs 7, 8 and 9 have the limits of graphs 1, 3 and 5.

## 4. Results

Every run writes a new folder, which git ignores:

```
benchmark_results/<graph>/<machine>/<time>/          full runs
benchmark_results/<graph>/<machine>/<time>_smoke/    smoke tests
```

It contains the `config.yaml` used, `run.json` with the settings and any skipped variants, the
measurements as JSON and, for all but graphs 1, 2 and 7, the plots as PDF. Slurm logs are in `logs_slurm/`.
Each machine keeps its own results; copy the folders to one place to compare machines.

## 5. If something goes wrong

- **Out of memory**, most likely on the L4: set smaller `batch_sizes` for that machine under
  `platform_settings` in the `config.yaml` of the experiment.
- **An interrupted run**: graphs 1, 2 and 7 continue with `--outdir <results folder of that run>`.
  The others start again.
- **A variant is missing**: `skipped` in `run.json` gives the reason, usually an attention library
  that is not installed for this GPU.
- **To see what a script would run**, without a GPU: add `--dry-run`.

## 6. Repeating the timing on three nodes

Timings vary between nodes of the same machine (a few percent, on one node up to 30% at batch 1),
more than between repeats in one run. So every timing shown should come from **three different
nodes of the same hardware**: the full run plus two timing-only repeats, each on a node not used
by the others. Report the median of the three, with their minimum and maximum as error bars;
for speedups, compute the ratio within each run first (both variants ran in the same job, on the
same node) and then take the median of the three ratios.

The repeats skip the physics with `--timing-only`; speed and output error vs FP32 are still
measured. Physics and output error do not depend on the node, so they are measured once, in the
full run; the output error of the repeats shows that they match.

On a Slurm machine, for each experiment (the node of a job: `sacct -nXj <job> -o NodeList`, or
`placement.host` in its `run.json`):

```
M=arrhenius_gh200; G=graph6_benchmark_variants_across_batch_size_tracks_hits
J=scripts/benchmarking/experiments/$G/$M.sh; D=benchmark_results/$G/$M/$(date +%Y%m%d)
sbatch $J                                                            # full run, on node A
sbatch --exclude=A $J --timing-only --outdir ${D}_repeat1            # once the full run has started
sbatch --exclude=A,B $J --timing-only --outdir ${D}_repeat2          # once repeat 1 runs on node B
```

`--exclude` needs the nodes, so submit each repeat once the previous job has started.
`shared/submit_three_nodes.sh` does this for any number of graphs, checking the queue every 2 minutes.
Start it on a login node inside `tmux`; its log lists the jobs and nodes:

```
scripts/benchmarking/shared/submit_three_nodes.sh flatiron_h100 all              # every graph
scripts/benchmarking/shared/submit_three_nodes.sh flatiron_a100 graph1_model_precision_tracks_clusters
SAME_NODE=1 scripts/benchmarking/shared/submit_three_nodes.sh flatiron_h200 all  # only one H200 node
```

On Flatiron only one H200 node (4 GPUs) is in partition `gpu`, so its three runs share that node:
`SAME_NODE=1` submits all three at once, without `--exclude`, and Slurm picks the GPUs. `run.json`
records which GPU each run used (`placement.gpu_uuid`), and `combine_three_nodes.py` says whether the
three runs were on different GPUs. State in the methodology that the H200 spread is between runs on
one node, not between nodes.

`shared/combine_three_nodes.py FULL_RUN REPEAT1 REPEAT2` writes `combined.json` and `combined.md`
(events/s and latency as median [min, max]; speedups computed per run, then the median), and warns
if the hosts repeat or memory was not bound. Each repeat
must get the same placement as the full run (section 1): check `placement` in its `run.json`.

On openlab there is only one machine per GPU type. If it has several GPUs of that type, repeat on
another GPU with `CUDA_VISIBLE_DEVICES` (and its NUMA node, section 1); otherwise repeat on the same
GPU, and state that the spread there is between runs, not between devices.
