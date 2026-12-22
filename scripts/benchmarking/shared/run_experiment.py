#!/usr/bin/env python3
"""Run one experiment as described by its config.yaml (started by run_experiment.sh).

    run_experiment.py PLATFORM EXPERIMENT --repo REPO [--smoke] [--dry-run] [--outdir DIR] [--timing-only]

Results go to REPO/benchmark_results/<experiment>/<platform>/<time>/, together with the
config.yaml that was used and run.json (variants, commands, code version). Variants whose
kernel fails its check on this GPU are skipped, with a warning and the reason in run.json.
--smoke    a few events only, to test the setup.
--dry-run  print the variants and commands; needs no GPU.
--outdir   use this folder; continues an interrupted precision study (graph1, graph2).
--timing-only  skip the physics (jets); speed and output error vs FP32 are still measured.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import yaml

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
from benchmark_variants import REFERENCE_NAME, REGISTRY  # noqa: E402

# All batch sizes of config.yaml are kept: torch.compile errors can depend on the input size.
SMOKE = {"precision_study": {"timing_events": 16, "repeats": 2,
                             "physics_events": 16, "physics_batch_size": 4},
         "input_length": {"scan_events": 100, "num_points": 3, "events_per_point": 2,
                          "calibration_events": 8, "repeats": 2},
         "batch_sizes": {"num_events": 16, "repeats": 2,
                         "physics": {"num_events": 16, "batch_size": 4}}}
SETTINGS = {"precision_study": {"batch_sizes", "timing_events", "repeats", "physics_events",
                                "physics_batch_size", "warmup_iters", "warmup_seq_len", "pad_bin_size", "compile"},
            "input_length": {"scan_events", "num_points", "events_per_point", "calibration_events",
                             "repeats", "pad_bin_size", "compile"},
            "batch_sizes": {"batch_sizes", "num_events", "batches_per_size", "repeats", "warmup_iters",
                            "warmup_seq_len", "pad_bin_size", "compile", "timing", "physics"}}
OPTIONAL = {"batch_sizes": {"batches_per_size": None}}  # settings a config.yaml may leave out


def merge(base: dict, changes: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (changes or {}).items():
        if key not in out:
            raise SystemExit(f"config.yaml: platform_settings changes the unknown setting {key!r}")
        out[key] = merge(out[key], value) if isinstance(out[key], dict) else value
    return out


def variant_name(attention: str, precision: str) -> str:
    """Registry name of an attention implementation inside a model of the given precision."""
    if precision in ("fp32", "tf32"):
        name = attention + ("_tf32" if precision == "tf32" else "")
    else:  # <fp16|bf16>_<model|autocast>[_enc32...]: the dtype is implied if the kernel has the same one
        dtype, how = precision.split("_", 1) if "_" in precision else (precision, "")
        name = f"{attention}_{how}" if attention.endswith("_" + dtype) else f"{attention}_{precision}"
    if attention not in REGISTRY or name not in REGISTRY:
        raise SystemExit(f"config.yaml: there is no variant {attention!r} with model precision {precision!r}"
                         " (see benchmark_variants.py; FP8 attention allows only fp32 and tf32)")
    return name


PREFLIGHT = """
import json, pickle, sys, torch
import attention_backends as ab
from benchmark_variants import get_variant
from mlpf.conf import MLPFConfig
sm, kwargs, failures, *names = sys.argv[1:]
found = "%d%d" % torch.cuda.get_device_capability()
if found != sm:
    raise SystemExit(f"This platform is SM{sm}, but the GPU is {torch.cuda.get_device_name()} (SM{found})")
raw = pickle.load(open(kwargs, "rb"))
att = MLPFConfig.model_validate(raw if isinstance(raw, dict) else raw.model_dump()).model.attention
device = torch.device("cuda")
checked = {}
for n in names:
    backend, dtype = kernel = get_variant(n).attention.backend, get_variant(n).attention.kernel_dtype
    if kernel in checked:
        continue
    try:
        version = ab.validate_backend(backend, dtype, device, int(att.head_dim))["version"]
        worst = ab.numerical_self_test(backend, dtype, device, int(att.num_heads), int(att.head_dim))["worst_event"]
        checked[kernel] = None
        print(f"kernel check: {backend} {dtype} {version}: worst cosine {worst['cosine']:.6f}", flush=True)
    except Exception as e:
        checked[kernel] = f"{type(e).__name__}: {e}"
        print(f"kernel check: {backend} {dtype} FAILED: {checked[kernel]}", flush=True)
def error(n):
    return checked[get_variant(n).attention.backend, get_variant(n).attention.kernel_dtype]
json.dump({n: error(n) for n in names if error(n)}, open(failures, "w"))
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("platform")
    p.add_argument("experiment")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--outdir", type=Path)
    p.add_argument("--timing-only", action="store_true", help="skip the physics (jets)")
    p.add_argument("--rows", nargs="+", metavar="PRECISION",
                   help="graphs 1 and 2: only these model_precisions, e.g. fp16_model bf16_model")
    args = p.parse_args()

    folder = BENCH / "experiments" / args.experiment
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    platforms = yaml.safe_load((BENCH / "experiments" / "platforms.yaml").read_text())
    machine = platforms[args.platform]
    study = cfg["study"]
    if cfg["reference"] != REFERENCE_NAME:
        raise SystemExit(f"config.yaml: the only supported reference is {REFERENCE_NAME}")
    settings = merge({**OPTIONAL.get(study, {}), **cfg["settings"]}, (cfg.get("platform_settings") or {}).get(args.platform))
    if set(settings) != SETTINGS[study]:
        raise SystemExit(f"config.yaml: missing or unknown settings {sorted(set(settings) ^ SETTINGS[study])}")
    if args.smoke:
        settings = merge(settings, SMOKE[study])
        for key in {"timing_events", "num_events"} & set(settings):
            settings[key] = max(settings[key], *settings["batch_sizes"])

    if study == "precision_study":
        if unknown := set(args.rows or ()) - set(cfg["model_precisions"].values()):
            raise SystemExit(f"--rows: not in config.yaml: {sorted(unknown)}")
        # BF16 rows use the BF16 kernel, all others the FP16 one.
        rows = [[label, variant_name(cfg["attention"]["bf16" if x.startswith("bf16") else "fp16"], x)]
                for label, x in cfg["model_precisions"].items() if not args.rows or x in args.rows]
        variants = [v for _, v in rows]
    else:
        if args.rows:
            raise SystemExit("--rows is only for the model precision graphs")
        variants = [variant_name(a, cfg["model_precision"]) for a in cfg["attention"][args.platform]]
    if len(set(variants)) != len(variants) or not variants:
        raise SystemExit(f"config.yaml: empty or repeated variants: {variants}")

    truth = cfg.get("truth")  # physics against this truth collection instead of the FP32 model
    if truth not in (None, "genjets", "targetjets") or (truth and study == "input_length"):
        raise SystemExit(f"config.yaml: truth {truth!r} is not possible for a study of type {study}")
    paths = {k: Path(os.path.expandvars(machine[k])) for k in ("data_dir", "runs_dir")}
    run_dir = paths["runs_dir"] / cfg["model_run"]
    checkpoint, kwargs = run_dir / "checkpoints/best.pth", run_dir / "model_kwargs.pkl"
    if not args.dry_run:
        missing = [str(x) for x in (checkpoint, kwargs, paths["data_dir"] / cfg["dataset"].split("/")[0])
                   if not x.exists()]
        if missing:
            raise SystemExit(f"Not found: {missing}\nCheck experiments/platforms.yaml, or download the inputs "
                             f"with scripts/benchmarking/shared/download_full_inputs.py {paths['data_dir']}")

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}" + (f"_{os.environ['SLURM_JOB_ID']}" if "SLURM_JOB_ID" in os.environ else "")
    out = (args.repo / args.outdir if args.outdir else
           args.repo / "benchmark_results" / args.experiment / args.platform / (stamp + ("_smoke" if args.smoke else "")))
    s = {k: str(v) for k, v in settings.items() if not isinstance(v, (list, dict))}
    model = ["--checkpoint", checkpoint, "--model-kwargs", kwargs, "--data-dir", paths["data_dir"],
             "--dataset", cfg["dataset"], "--split", cfg["split"], "--allow-partial-state"]
    compiled = ["--compile"] if settings["compile"] else []

    def build(variants):
        python, commands, files = [sys.executable, "-u"], [], {}
        if study == "precision_study":
            files["precision_table_config.json"] = {
                "model": cfg["title"], "attention": " / ".join(cfg["attention"].values()), "dataset": cfg["dataset"],
                "split": cfg["split"], "rows": [r for r in rows if r[1] in variants], "config": settings,
                **({"truth": truth} if truth else {})}
            commands.append([*python, BENCH / "precision_table.py", "run", "--run-dir", run_dir,
                             "--data-dir", paths["data_dir"], "--outdir", out, "--label", machine["label"],
                             "--config", out / "precision_table_config.json", *(["--smoke"] if args.smoke else []),
                             *(["--timing-only"] if args.timing_only else [])])
        elif study == "input_length":
            commands.append([*python, BENCH / "tuning/input_size/real_event_sizes.py", *model,
                             "--scan-per-shard", s["scan_events"], "--num-points", s["num_points"],
                             "--events-per-point", s["events_per_point"],
                             "--calibration-events", s["calibration_events"], "--repeats", s["repeats"],
                             "--pad-bin-size", s["pad_bin_size"], "--selection", Path.cwd() / "selected_events.pt", *compiled,
                             "--output-pdf", out / "input_length.pdf", "--output-json", out / "input_length.json",
                             "--variants", *variants])
        else:
            physics = settings["physics"]
            common = [*model, "--outdir", out, "--pad-bin-size", s["pad_bin_size"], "--compile-mode", "default",
                      "--compile-dynamic", "true", *compiled,
                      "--variants", *variants]
            commands.append([*python, BENCH / "benchmark.py", *common, "--num-events", s["num_events"],
                             "--batch-sizes", *settings["batch_sizes"], "--repeats", s["repeats"],
                             *(["--batches-per-size", settings["batches_per_size"]] if settings["batches_per_size"] else []),
                             "--timing", *settings["timing"],
                             "--warmup-iters", s["warmup_iters"], "--warmup-seq-len", s["warmup_seq_len"], "--pdf"])
            if physics["enabled"] and not args.timing_only:
                script = [BENCH / "benchmark_physics_truth.py", "--truth", truth] if truth else [BENCH / "benchmark_physics.py"]
                commands.append([*python, *script, *common,
                                 "--num-events", physics["num_events"], "--batch-size", physics["batch_size"]])
        return [[str(x) for x in c] for c in commands], files

    commands, files = build(variants)
    print(f"{cfg['title']}\n{machine['label']}: {', '.join(variants)}\nResults: {out}", flush=True)
    for c in commands:
        print("  " + shlex.join(c), flush=True)
    if args.dry_run:
        return 0
    failures = Path.cwd() / "failed_kernels.json"
    subprocess.run([sys.executable, "-c", PREFLIGHT, str(machine["sm"]), str(kwargs), str(failures), *variants],
                   check=True)
    skipped = json.loads(failures.read_text())
    if skipped:
        variants = [v for v in variants if v not in skipped]
        if not variants:
            raise SystemExit(f"No attention kernel works here: {skipped}")
        commands, files = build(variants)
        print(f"WARNING: continuing WITHOUT {', '.join(skipped)} (see the kernel checks above)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(folder / "config.yaml", out / "config.yaml")
    for name, content in files.items():
        (out / name).write_text(json.dumps(content, indent=2) + "\n")
    (out / "run.json").write_text(json.dumps({
        "experiment": args.experiment, "platform": args.platform, "label": machine["label"],
        "smoke_test": args.smoke, "started": datetime.now().isoformat(timespec="seconds"),
        "code": os.environ.get("MLPF_BENCH_COMMIT"), "variants": variants, "skipped": skipped,
        "settings": settings,
        "placement": json.loads(os.environ.get("MLPF_PLACEMENT") or "null"),  # run_experiment.sh
        "commands": commands}, indent=2) + "\n")
    for c in commands:
        subprocess.run(c, check=True)
    if skipped:
        print(f"WARNING: NOT measured, the kernel check failed: {', '.join(skipped)}")
    print(f"Results: {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(f"FAILED with exit code {error.returncode}: {shlex.join(map(str, error.cmd))[:300]}")
