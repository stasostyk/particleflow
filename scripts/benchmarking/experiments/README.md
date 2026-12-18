# Paper experiments

One folder per graph. Each has a `config.yaml` with all its parameters and one script per machine.

| Folder | Measures | Model |
|---|---|---|
| `graph1_*`, `graph2_*` | precision of the non-attention part of the model | tracks + clusters, tracks + hits |
| `graph3_*`, `graph4_*` | input length, complete real events | tracks + clusters, tracks + hits |
| `graph5_*`, `graph6_*` | attention implementations across batch sizes | tracks + clusters, tracks + hits |

Run from the repository root, first with `--smoke`:

```
sbatch scripts/benchmarking/experiments/<graph>/flatiron_h100.sh --smoke    # Slurm machines
scripts/benchmarking/experiments/<graph>/openlab_l4.sh --smoke              # openlab, no Slurm
```

Times are on the CPU clock, with the GPU idle before and after each batch:

- `model` (all graphs): the forward pass, with the inputs already in GPU memory.
- `full` (also in graphs 5 and 6): from separate events in CPU memory to predictions in CPU memory,
  i.e. batching, copy to the GPU, forward pass, copy back. No disk reading or jet clustering.

`--dry-run` prints the variants and commands without a GPU. Every run writes a new folder,
`benchmark_results/<graph>/<machine>/<time>/`, with the results and a copy of the `config.yaml` used.

- `platforms.yaml`: data paths and GPU architecture of each machine.
- Slurm time, memory and account: in the `#SBATCH` lines of each script.
- An interrupted precision study (graphs 1 and 2) continues with `--outdir <its results folder>`.

Set up a machine once: `shared/download_full_inputs.py`, then `shared/install_sage.sh` and, for
H100, `shared/install_fa3.sh`. GH200: `tuning/arrhenius/setup_env.sh` and `install_fa2_sage.sh`.
