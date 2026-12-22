#!/usr/bin/env python3
"""Precision table of the MLPF track+cluster model (no pileup) on one GPU, as JSON.

One row per precision of the NON-attention part of the model; attention is always
FlashAttention-2, with an FP16 kernel except in the BF16 rows (BF16 kernel):

  Rest of model in | events/s at batch 1, 16, 64 | output error vs FP32 | jets matching FP32

Run the same command on every cluster, from the repository root, inside an allocation with one GPU:

  python scripts/benchmarking/precision_table.py run --run-dir <model run> --data-dir <tfds root> \\
      --outdir precision_table_h100 --label "Cluster X, H100"
  python scripts/benchmarking/precision_table.py compare precision_table_*/precision_table.json

--config FILE.json replaces the model, rows and settings below; experiments/graph1_* and graph2_*
use it to measure what their config.yaml asks for (shared/run_experiment.py).

run      Writes <outdir>/precision_table.json and .md. Every row is measured in its own processes. If a
         job is interrupted or a row fails, repeat the same command: finished measurements are kept.
         Exit code 1 if any measurement failed (its error is in the JSON, the other rows are complete).
compare  Puts several JSON files side by side and warns if their code, inputs or settings differ.

Inputs: <run-dir>/checkpoints/best.pth and <run-dir>/model_kwargs.pkl of
colliderml_track_cluster_attention_seed12345_20261202_080056_478292, and at least the first 2,500 test
events of colliderml_ttbar_full/1:1.0.0 (tuning/cineca/download_full_inputs.sh). Their hashes are checked, so
all clusters measure the same model on the same events.
Needs an NVIDIA GPU supported by FlashAttention-2: Ampere, Ada, Hopper or Blackwell.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCHEMA = 1
REFERENCE = "fp32_efficient"
DATASET, SPLIT = "colliderml_ttbar_full/1:1.0.0", "test[:2500]"
# (row name, variant of benchmark_variants.py)
ROWS = [("FP32", "flash_attention_2_fp16"),
        ("TF32", "flash_attention_2_fp16_tf32"),
        ("FP16 autocast", "flash_attention_2_fp16_autocast"),
        ("FP16 full cast", "flash_attention_2_fp16_model"),
        ("BF16 autocast", "flash_attention_2_bf16_autocast"),
        ("BF16 full cast", "flash_attention_2_bf16_model")]
# Input encoder and residual stream kept in FP32.
ENC32_ROWS = [("FP16 autocast, FP32 encoder+residual", "flash_attention_2_fp16_autocast_enc32"),
              ("FP16 full cast, FP32 encoder+residual", "flash_attention_2_fp16_model_enc32"),
              ("BF16 autocast, FP32 encoder+residual", "flash_attention_2_bf16_autocast_enc32"),
              ("BF16 full cast, FP32 encoder+residual", "flash_attention_2_bf16_model_enc32")]
CONFIG = {"batch_sizes": [1, 16, 64], "timing_events": 256, "repeats": 10, "physics_events": 1000,
          "physics_batch_size": 16, "warmup_iters": 3, "warmup_seq_len": 1664, "pad_bin_size": 8,
          "compile": False}
SMOKE = {**CONFIG, "batch_sizes": [1, 4], "timing_events": 8, "repeats": 2, "physics_events": 16,
         "physics_batch_size": 4}
# Inputs of the Leonardo A100 measurements. Fingerprints are of the model input features, by event count.
EXPECTED_FILES = {"checkpoint": "96c5101284db49d11a6be509616a0e744a4c981e59daa6e144167ac6eabb4574",
                  "model_kwargs": "2ace11a3a090dc57c0db44587111a2c74a65aec77fd6aa9ea3e44ae65224095c"}
MODEL, ATTENTION = "track+cluster, no pileup", "FlashAttention-2 (kernel dtype per row)"
TRUTH = None  # Jets are compared with the FP32 model, or with this truth collection of the dataset ("genjets").
EXPECTED_EVENTS = {256: "6ac6e53d3eb82c7e330ed3572d1c0690a38c19aa9a6081264b94875a28effec2",
                   1000: "936769bd86dbbf677accccb4582a09384215f1849791ec95cf6b4437e70595ee"}


def sha256(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as f:
            while block := f.read(1 << 20):
                digest.update(block)
    return digest.hexdigest()


def write_json(data, path: Path) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def output_of(*command) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def child_env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(x for x in (str(ROOT), str(HERE), env.get("PYTHONPATH", "")) if x)
    return env


# ----------------------------------------------------------------------------- environment
GPU_PROBE = """
import json, torch
if not torch.cuda.is_available(): raise SystemExit("No CUDA GPU is visible to PyTorch")
p = torch.cuda.get_device_properties(0)
import flash_attn
print(json.dumps({"gpu": p.name, "compute_capability": f"{p.major}.{p.minor}",
  "gpu_memory_gib": round(p.total_memory / 2**30, 1), "uuid": str(getattr(p, "uuid", "")),
  "pytorch": torch.__version__, "cuda_runtime": torch.version.cuda, "flash_attn": flash_attn.__version__}))
"""


def system_info() -> dict:
    # In a child process: this process must not hold a CUDA context during the timings.
    done = subprocess.run([sys.executable, "-c", GPU_PROBE], capture_output=True, text=True, env=child_env())
    if done.returncode:
        raise SystemExit(f"GPU/FlashAttention check failed:\n{done.stderr.strip()}")
    info = json.loads(done.stdout.strip().splitlines()[-1])
    uuid = info.pop("uuid")
    fields = ["driver_version", "power.limit", "clocks.max.sm", "clocks.max.memory"]
    smi = output_of("nvidia-smi", "--id=" + (uuid if uuid.startswith("GPU-") else "GPU-" + uuid),
                    "--query-gpu=" + ",".join(fields), "--format=csv,noheader") if uuid else None
    info["nvidia_smi"] = dict(zip(fields, [x.strip() for x in smi.split(",")])) if smi else None
    cpu = None
    if Path("/proc/cpuinfo").is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), None)
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {**info, "cpu": cpu or platform.machine(), "cpu_cores_available": cores,
            "hostname": platform.node(), "python": platform.python_version()}


def code_info() -> dict:
    """Hash of the code that runs, and the git state of the current directory (the repository)."""
    names = ["precision_table.py", "benchmark.py", "benchmark_worker.py", "benchmark_variants.py",
             "benchmark_physics.py", "benchmark_physics_truth.py", "attention_backends.py", "set_decoder_attention.py"]
    # Only importable modules: a stray file such as new-mlpf.py cannot affect the results.
    files = [HERE / n for n in names] + [ROOT / "mlpf" / "jet_utils.py"] + sorted(
        f for f in (ROOT / "mlpf" / "model").glob("*.py") if f.stem.isidentifier())
    status = output_of("git", "status", "--porcelain", "--untracked-files=no")
    return {"sha256": sha256(*files), "git_commit": output_of("git", "rev-parse", "HEAD"),
            "git_uncommitted_changes": None if status is None else bool(status)}


# ----------------------------------------------------------------------------- measurements
def common_options(args, cfg) -> list[str]:
    return ["--checkpoint", str(args.run_dir / "checkpoints/best.pth"),
            "--model-kwargs", str(args.run_dir / "model_kwargs.pkl"), "--data-dir", str(args.data_dir),
            "--dataset", DATASET, "--split", SPLIT, "--allow-partial-state",
            "--pad-bin-size", str(cfg["pad_bin_size"]), "--warmup-seq-len", str(cfg["warmup_seq_len"]),
            *(["--compile", "--compile-mode", "default", "--compile-dynamic", "true"] if cfg["compile"] else [])]


def execute(command, log: Path) -> None:
    """Run a child with its output in the log; raise with its last error line on failure."""
    with log.open("w") as f:
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=child_env(), cwd=ROOT).returncode
    if code:
        lines = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
        errors = [x for x in lines if "Error" in x or x.startswith("FAILED")]
        raise RuntimeError(f"exit code {code}: {(errors or lines or ['no output'])[-1][:500]} (see {log})")


def measure_timing(args, cfg, variant) -> dict:
    root = args.outdir / "timing" / variant
    summary = root / "summary.json"
    if not (summary.is_file() and json.loads(summary.read_text())["status"] == "complete"):
        root.mkdir(parents=True, exist_ok=True)
        # The FP32 reference predictions are computed once, by the first row.
        reference = args.outdir / "timing" / "reference_predictions.pt"
        execute([sys.executable, "-u", str(HERE / "benchmark.py"), *common_options(args, cfg),
                 "--outdir", str(root), "--timing", "model", "--variants", variant, "--num-events", str(cfg["timing_events"]),
                 "--batch-sizes", *map(str, cfg["batch_sizes"]), "--repeats", str(cfg["repeats"]),
                 "--warmup-iters", str(cfg["warmup_iters"]),
                 *(["--reuse-reference", str(reference)] if reference.is_file()
                   else ["--save-reference", str(reference)])], args.outdir / "logs" / f"timing_{variant}.log")
    report = json.loads(summary.read_text())
    rates, accuracy = {}, None
    for b in cfg["batch_sizes"]:
        result = report["results"][str(b)][variant]
        timing = result["timings"]["model"]
        rate = timing["summary"]["throughput_events_per_s"]
        rates[str(b)] = {"mean": rate["mean"], "std_over_repeats": rate["std"],
                         "steady_state": timing["steady_state_valid"],
                         # Latency, memory, utilization, power, energy, clock, temperature, slowdown.
                         **{k: v and v["mean"] for k, v in timing["summary"].items()},
                         "memory_at_start": result["memory_at_start"]}
        accuracy = result["accuracy"]  # Kept: the largest batch size.
    return {"events_per_s": rates,
            "output_error": {"value": accuracy["mae"], "by_head": accuracy["mae_by_head"],
                             "invalid_values": sum(accuracy["invalid_by_head"].values()),
                             "batch_size": cfg["batch_sizes"][-1]},
            "events_sha256": report["worker_metadata"][variant]["dataset_fingerprint_sha256"]}


def predict_one(variant: str, options: list[str]) -> None:
    """Child process: saves the predictions of exactly one variant, with benchmark_physics.py."""
    import benchmark_physics as P
    sys.argv = ["benchmark_physics.py", *options]
    args = P.parse_args()
    args.variants = [variant]  # parse_args always adds the FP32 reference, which is run only once here.
    data = args.outdir.resolve() / "physics" / "data"
    data.mkdir(parents=True, exist_ok=True)
    P.run_all(args, P.make_settings(args), data)


def measure_physics(args, cfg, variant) -> None:
    if (args.outdir / "physics" / "data" / f"{variant}.npz").is_file():
        return
    execute([sys.executable, "-u", str(Path(__file__).resolve()), "_predict", variant,
             *common_options(args, cfg), "--outdir", str(args.outdir), "--variants", ROWS[0][1],
             "--num-events", str(cfg["physics_events"]), "--batch-size", str(cfg["physics_batch_size"])],
            args.outdir / "logs" / f"physics_{variant}.log")


def truth_matching(args, cfg, variants) -> tuple[dict, dict]:
    """Fraction of the dataset's truth jets that have a matching jet, also for the FP32 reference."""
    import math

    import benchmark_physics as P
    import benchmark_physics_truth as T
    names = [REFERENCE, *variants]
    truth, _, fingerprint, bad_phi, classes = T.load_truth(
        {"checkpoint": str(args.run_dir / "checkpoints/best.pth"), "model_kwargs": str(args.run_dir / "model_kwargs.pkl"),
         "data_dir": str(args.data_dir), "dataset": DATASET, "split": SPLIT, "num_events": cfg["physics_events"],
         "pad_bin_size": cfg["pad_bin_size"], "fixed_seq_len": None}, TRUTH)
    if bad_phi:
        raise RuntimeError(f"{bad_phi:.1%} of the target particles of {DATASET} have no valid phi")
    r = P.compute_jets(names, args.outdir / "physics" / "data", P.colliderml_dataset(DATASET),
                       reference=TRUTH, reference_jets=truth)
    if r["ref_meta"]["dataset_fingerprint_sha256"] != fingerprint:
        raise RuntimeError("The predictions were made on different events than the truth")
    summary = T.summarize(r, names)
    T.add_class_accuracy(summary, r, names, classes)

    def finite(x):  # NaN (no matched jets) is not valid JSON.
        if isinstance(x, dict):
            return {k: finite(v) for k, v in x.items()}
        return None if isinstance(x, float) and not math.isfinite(x) else x
    out = {v: {**summary[v]["matched_fraction"], "details": finite(summary[v])} for v in names}
    return out, {"reference": TRUTH, "truth_jets": int(truth["counts"].sum()), "jet_pt_min_gev": float(r["ptcut"]),
                 "match_delta_r": float(r["dr"]), "events_sha256": fingerprint}


def jet_matching(args, variants) -> tuple[dict, dict]:
    """Fraction of the FP32 model's jets that have a matching jet, with an event-bootstrap error."""
    import numpy as np

    import benchmark_physics as P
    r = P.compute_jets([REFERENCE, *variants], args.outdir / "physics" / "data", P.colliderml_dataset(DATASET))
    n_ref = r["flat"][REFERENCE]["counts"]
    samples = np.random.default_rng(0).integers(0, len(n_ref), (1000, len(n_ref)))
    out = {}
    for v in variants:
        m = r["vs_ref"][v]
        boot = m["matches_per_event"][samples].sum(1) / np.maximum(n_ref[samples].sum(1), 1)
        median, iqr = (float(m[k]) if np.isfinite(m[k]) else None for k in ("med", "iqr"))
        out[v] = {"value": float(m["angular_recall"]), "error": float(boot.std()),
                  "jets": int(len(r["flat"][v]["pt"])), "response_median": median, "response_iqr": iqr,
                  "non_finite_particles": r["dropped"][v]}
    return out, {"fp32_jets": int(n_ref.sum()), "jet_pt_min_gev": float(r["ptcut"]),
                 "match_delta_r": float(r["dr"]), "events_sha256": r["ref_meta"]["dataset_fingerprint_sha256"]}


# ----------------------------------------------------------------------------- tables
def markdown(report) -> str:
    sizes, system, truth = report["config"]["batch_sizes"], report["system"], bool(report.get("truth"))
    if report.get("timing_only"):
        lines = [f"**{report['label']}** ({system['gpu']}, PyTorch {system['pytorch']}, "
                 f"FlashAttention {system['flash_attn']}), timing only" + (" SMOKE TEST" if report["smoke_test"] else ""), "",
                 "| Rest of model in | " + " | ".join(f"Events/s, batch {b}" for b in sizes) + " | Output error vs FP32 |",
                 "|" + "---|" * (len(sizes) + 2)]
        for row in report["rows"]:
            timing, error = row["events_per_s"], row["output_error_vs_fp32"]
            cells = [f"{timing[str(b)]['mean']:.1f}" if timing else "failed" for b in sizes]
            cells.append(f"{error['value']:.4f}" if error else "failed")
            lines.append(f"| {row['rest_of_model']} | " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"
    lines = [f"**{report['label']}** ({system['gpu']}, PyTorch {system['pytorch']}, "
             f"FlashAttention {system['flash_attn']})" + (" SMOKE TEST" if report["smoke_test"] else ""), "",
             "| Rest of model in | " + " | ".join(f"Events/s, batch {b}" for b in sizes)
             + " | Output error vs FP32 | Jets matching " + ("ground truth | Difference to FP32 |" if truth else "FP32 |"),
             "|" + "---|" * (len(sizes) + 3 + truth)]
    for row in report["rows"]:
        timing, error, jets = row["events_per_s"], row["output_error_vs_fp32"], row["jets_matching_truth" if truth else "jets_matching_fp32"]
        cells = [f"{timing[str(b)]['mean']:.1f}" if timing else "failed" for b in sizes]
        cells.append(f"{error['value']:.4f}" if error else "failed")
        digits = 2 if truth else 1
        cells.append(f"{100 * jets['value']:.{digits}f} ± {100 * jets['error']:.{digits}f}%" if jets else "failed")
        if truth:
            cells.append(f"{100 * jets['minus_fp32']:+.2f} ± {100 * jets['minus_fp32_error']:.2f}%" if jets else "failed")
        lines.append(f"| {row['rest_of_model']} | " + " | ".join(cells) + " |")
    if truth and report["fp32_reference"]:
        jets = report["fp32_reference"]
        lines += ["", f"FP32 reference (memory-efficient attention): {100 * jets['value']:.2f} ± {100 * jets['error']:.2f}% "
                      f"of the {report['truth']} matched. Differences: same events, bootstrap over events."]
    return "\n".join(lines) + "\n"


def log(message) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def load_config(path: Path) -> None:
    """Replace the built-in table: {model, attention, dataset, split, rows: [[name, variant]], config[, truth]}."""
    global MODEL, ATTENTION, DATASET, SPLIT, ROWS, CONFIG, TRUTH
    spec = json.loads(path.read_text())
    unknown = set(spec["config"]) ^ set(CONFIG)
    if unknown:
        raise SystemExit(f"{path}: missing or unknown settings {sorted(unknown)}")
    MODEL, ATTENTION, DATASET, SPLIT = (spec[k] for k in ("model", "attention", "dataset", "split"))
    ROWS, CONFIG, TRUTH = [tuple(r) for r in spec["rows"]], spec["config"], spec.get("truth")


def run(args) -> int:
    args.outdir, args.run_dir, args.data_dir = (p.resolve() for p in (args.outdir, args.run_dir, args.data_dir))
    if args.config:
        load_config(args.config)
    cfg = SMOKE if args.smoke and not args.config else CONFIG
    files = {"checkpoint": args.run_dir / "checkpoints/best.pth", "model_kwargs": args.run_dir / "model_kwargs.pkl"}
    missing = [str(p) for p in (*files.values(), args.data_dir) if not p.exists()]
    if missing:
        raise SystemExit(f"Not found: {missing}")
    hashes = {k: sha256(p) for k, p in files.items()}
    if hashes != EXPECTED_FILES and not (args.allow_different_inputs or args.config):
        raise SystemExit(f"Model files differ from the Leonardo measurement: {hashes}; expected "
                         f"{EXPECTED_FILES}. Use --allow-different-inputs to run anyway.")
    system, code = system_info(), code_info()
    (args.outdir / "logs").mkdir(parents=True, exist_ok=True)
    # Saved measurements are only continued with the same GPU type, code, software and configuration.
    identity = {"config": cfg, "dataset": DATASET, "split": SPLIT, "model_files_sha256": hashes, "code_sha256": code["sha256"],
                **{k: system[k] for k in ("gpu", "pytorch", "cuda_runtime", "flash_attn")}}
    identity_file = args.outdir / "identity.json"
    if identity_file.is_file() and json.loads(identity_file.read_text()) != identity:
        raise SystemExit(f"{args.outdir} holds measurements made with another GPU, code version, software "
                         "or configuration; choose a new --outdir.")
    write_json(identity, identity_file)

    rows = ROWS + (ENC32_ROWS if args.enc32 else [])
    report = {"schema": SCHEMA, "label": args.label or system["gpu"],
              "created_utc": datetime.now(timezone.utc).isoformat(), "smoke_test": args.smoke,
              "timing_only": args.timing_only,
              "model": MODEL, "attention": ATTENTION,
              "dataset": DATASET, "split": SPLIT, "truth": TRUTH, "fp32_reference": None,
              "config": cfg, "model_files_sha256": hashes,
              "code": code, "system": system, "events_sha256": {}, "jets": None, "rows": []}
    timings, errors, predicted = {}, {v: {} for _, v in rows}, []
    log(f"{report['label']}: {system['gpu']}, {len(rows)} rows -> {args.outdir}")
    for name, variant in rows:
        log(f"timing   {name}")
        try:
            timings[variant] = measure_timing(args, cfg, variant)
            report["events_sha256"]["timing"] = timings[variant]["events_sha256"]
        except (RuntimeError, KeyError, TypeError) as e:
            errors[variant]["timing"] = f"{type(e).__name__}: {e}"
            log(f"FAILED   {errors[variant]['timing']}")
    reference_error = None
    for name, variant in [] if args.timing_only else [("FP32 reference", REFERENCE), *rows]:
        if reference_error:
            errors[variant]["physics"] = reference_error
            continue
        log(f"physics  {name}")
        try:
            measure_physics(args, cfg, variant)
            if variant != REFERENCE:
                predicted.append(variant)
        except RuntimeError as e:
            log(f"FAILED   {e}")
            if variant == REFERENCE:
                reference_error = f"FP32 reference failed: {e}"
            else:
                errors[variant]["physics"] = str(e)
    jets = {}
    if predicted:
        jets, report["jets"] = truth_matching(args, cfg, predicted) if TRUTH else jet_matching(args, predicted)
        report["fp32_reference"] = jets.pop(REFERENCE, None)
        report["events_sha256"]["physics"] = report["jets"].pop("events_sha256")
    from benchmark_variants import get_variant
    for name, variant in rows:
        t = timings.get(variant)
        report["rows"].append({
            "rest_of_model": name, "attention_kernel": get_variant(variant).attention.kernel_dtype,
            "variant": variant, "events_per_s": t and t["events_per_s"],
            "output_error_vs_fp32": t and t["output_error"],
            "jets_matching_truth" if TRUTH else "jets_matching_fp32": jets.get(variant), "errors": errors[variant] or None})
    counts = {"timing": cfg["timing_events"], "physics": cfg["physics_events"]}
    report["same_events_as_leonardo"] = {  # None: no known fingerprint (smoke test).
        k: (h == EXPECTED_EVENTS[counts[k]] if counts[k] in EXPECTED_EVENTS and hashes == EXPECTED_FILES else None)
        for k, h in report["events_sha256"].items()}
    write_json(report, args.outdir / "precision_table.json")
    table = markdown(report)
    (args.outdir / "precision_table.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    if False in report["same_events_as_leonardo"].values():
        print("WARNING: the events differ from the Leonardo measurement; the results are not comparable with it.")
    print(f"JSON: {args.outdir / 'precision_table.json'}")
    return int(any(errors.values()))


def compare(args) -> int:
    reports = [json.loads(p.read_text()) for p in args.files]
    if any(r.get("schema") != SCHEMA for r in reports):
        raise SystemExit("Not a precision_table.json of this script version")
    first = reports[0]
    for what, get in (("settings", lambda r: r["config"]), ("model files", lambda r: r["model_files_sha256"]),
                      ("events", lambda r: r["events_sha256"]), ("code", lambda r: r["code"]["sha256"]),
                      ("PyTorch", lambda r: r["system"]["pytorch"]),
                      ("FlashAttention", lambda r: r["system"]["flash_attn"])):
        different = [r["label"] for r in reports if get(r) != get(first)]
        if different:
            print(f"WARNING: {what}: not the same as {first['label']}: {', '.join(different)}")
    for r in reports:
        print("\n" + markdown(r))
    names = list(dict.fromkeys(row["rest_of_model"] for r in reports for row in r["rows"]))
    for b in first["config"]["batch_sizes"]:
        print(f"\nSpeed relative to FP32 on the same GPU, batch {b}\n\n| Rest of model in | "
              + " | ".join(r["label"] for r in reports) + " |\n|" + "---|" * (len(reports) + 1))
        rates = [{row["rest_of_model"]: (row["events_per_s"] or {}).get(str(b), {}).get("mean")
                  for row in r["rows"]} for r in reports]
        for name in names:
            cells = [f"{x[name] / x['FP32']:.2f}x" if x.get(name) and x.get("FP32") else "-" for x in rates]
            print(f"| {name} | " + " | ".join(cells) + " |")
    return 0


def main() -> int:
    sys.path[:0] = [str(ROOT), str(HERE)]
    if sys.argv[1:2] == ["_predict"]:
        predict_one(sys.argv[2], sys.argv[3:])
        return 0
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Measure the table on this machine's GPU")
    r.add_argument("--run-dir", type=Path, required=True,
                   help="Model run with checkpoints/best.pth and model_kwargs.pkl")
    r.add_argument("--data-dir", type=Path, required=True, help="TFDS root that contains colliderml_ttbar_full/")
    r.add_argument("--outdir", type=Path, required=True, help="One directory per cluster and GPU type")
    r.add_argument("--label", help='Name in the tables, e.g. "Cluster X, H100" (default: the GPU name)')
    r.add_argument("--enc32", action="store_true",
                   help="Add four rows with the input encoder and residual stream in FP32")
    r.add_argument("--config", type=Path, help="JSON file with the model, rows and settings to use instead")
    r.add_argument("--smoke", action="store_true", help="Few events: tests the installation, not a measurement")
    r.add_argument("--timing-only", action="store_true", help="Skip the physics: no jet column")
    r.add_argument("--allow-different-inputs", action="store_true", help="Accept other model files")
    c = sub.add_parser("compare", help="Tables of several precision_table.json files")
    c.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    return run(args) if args.command == "run" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
