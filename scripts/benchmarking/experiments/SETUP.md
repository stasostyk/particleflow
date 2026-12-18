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

This installs PyTorch and FlashAttention 2. Then download the models and the 2500 test events
(about 4 GB), on a node with internet access. Repeating the command resumes it.

```
python3 scripts/benchmarking/shared/download_full_inputs.py DATA_DIR
```

Flatiron uses a different layout: the dataset is in `/mnt/ceph/users/$USER/colliderml/` and the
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

## 2. Smoke tests

These run all six experiments with few events. Their timings are not results.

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

## 4. Results

Every run writes a new folder, which git ignores:

```
benchmark_results/<graph>/<machine>/<time>/          full runs
benchmark_results/<graph>/<machine>/<time>_smoke/    smoke tests
```

It contains the `config.yaml` used, `run.json` with the settings and any skipped variants, the
measurements as JSON and, for graphs 3 to 6, the plots as PDF. Slurm logs are in `logs_slurm/`.
Each machine keeps its own results; copy the folders to one place to compare machines.

## 5. If something goes wrong

- **Out of memory**, most likely on the L4: set smaller `batch_sizes` for that machine under
  `platform_settings` in the `config.yaml` of the experiment.
- **An interrupted run**: graphs 1 and 2 continue with `--outdir <results folder of that run>`.
  Graphs 3 to 6 start again.
- **A variant is missing**: `skipped` in `run.json` gives the reason, usually an attention library
  that is not installed for this GPU.
- **To see what a script would run**, without a GPU: add `--dry-run`.
