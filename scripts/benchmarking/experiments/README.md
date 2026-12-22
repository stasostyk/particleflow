# Paper experiments

One folder per graph. Each has a `config.yaml` with all its parameters and one script per machine.

| Measures | tracks + clusters | tracks + hits | tracks + clusters, valid truth |
|---|---|---|---|
| precision of the non-attention part of the model | `graph1_*` | `graph2_*` | `graph7_*` |
| input length, complete real events | `graph3_*` | `graph4_*` | `graph8_*` |
| attention implementations across batch sizes | `graph5_*` | `graph6_*` | `graph9_*` |

Graphs 1 to 6 use `colliderml_ttbar_full` 1.0.0, whose truth particles have no phi, so their jets are
compared with the FP32 model. Graphs 7 to 9 use another model (release v3.3.0) and its dataset,
`colliderml_ttbar_nopu_pf` 1.5.0, whose phi is valid: graphs 7 and 9 compare jets with the generator
jets (`truth: genjets` in `config.yaml`). The output error is relative to the FP32 model in all graphs.
Do not compare graphs 7 to 9 directly with 1, 3 and 5: model and events differ.

Run from the repository root, first with `--smoke`:

```
sbatch scripts/benchmarking/experiments/<graph>/flatiron_h100.sh --smoke    # Slurm machines
scripts/benchmarking/experiments/<graph>/openlab_l4.sh --smoke              # openlab, no Slurm
```

Times are on the CPU clock, with the GPU idle before and after each batch:

- `model` (all graphs): the forward pass, with the inputs already in GPU memory.
- `full` (also in graphs 5, 6 and 9): from separate events in CPU memory to predictions in CPU memory,
  i.e. batching, copy to the GPU, forward pass, copy back. No disk reading or jet clustering.

`--dry-run` prints the variants and commands without a GPU. Every run writes a new folder,
`benchmark_results/<graph>/<machine>/<time>/`, with the results and a copy of the `config.yaml` used.

- `platforms.yaml`: data paths and GPU architecture of each machine.
- Slurm time, memory and account: in the `#SBATCH` lines of each script.
- An interrupted precision study (graphs 1, 2 and 7) continues with `--outdir <its results folder>`.

Set up a machine once: `shared/download_full_inputs.py`, then `shared/install_sage.sh` and, for
H100, `shared/install_fa3.sh`. GH200: `tuning/arrhenius/setup_env.sh` and `install_fa2_sage.sh`.
