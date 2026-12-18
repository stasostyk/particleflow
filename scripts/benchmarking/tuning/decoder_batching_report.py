#!/usr/bin/env python3
"""Tables for tuning/flatiron/decoder_batching.sh: per-event loops (old) vs batched decoder (new)."""
import json
from pathlib import Path
import shutil
import sys

NAMES = {"flash_attention_2_fp16": "FP32", "flash_attention_2_fp16_tf32": "TF32",
         "flash_attention_2_fp16_model_enc32": "FP16 cast, FP32 encoder+residual"}


def timing(out: Path) -> None:
    print("| Rest of model in | Batch | Old ev/s | New ev/s | Speedup | GPU util old -> new | Power W "
          "| Peak MiB | aten calls per batch |\n|" + "---|" * 9)
    for variant, name in NAMES.items():
        old, new = (json.loads((out / v / variant / "summary.json").read_text())["results"] for v in ("old", "new"))
        for size in old:
            rows = []
            for r in (old, new):
                r = r[size][variant]
                s = r["timings"]["e2e"]["summary"]
                calls = sum(o["calls"] for o in r["profile"]["top_ops"] if o["op"].startswith("aten::"))
                rows.append([s["observed_throughput_events_per_s"]["mean"], s["mean_gpu_util_pct"]["mean"],
                             s["mean_power_w"]["mean"], s["peak_allocated_mib"]["mean"], calls])
            a, b = rows
            print(f"| {name} | {size} | {a[0]:.1f} | {b[0]:.1f} | {b[0] / a[0]:.2f}x | {a[1]:.0f}% -> {b[1]:.0f}% "
                  f"| {a[2]:.0f} -> {b[2]:.0f} | {a[3]:.0f} -> {b[3]:.0f} | {a[4]} -> {b[4]} |", flush=True)


def physics(out: Path) -> None:
    for version in ("old", "new"):
        summary = json.loads((out / version / "physics" / "summary_genjets.json").read_text())["variants"]
        for variant, m in summary.items():
            print(f"{version} {variant:24s} vs generator jets: " + " ".join(
                f"{k}={m[k]['value']:.4f}+-{m[k]['error']:.4f}" for k in (
                    "matched_fraction", "unmatched_jet_fraction", "response_median", "response_iqr_over_median")))
    import benchmark_physics as P
    both = out / "old_vs_new"
    both.mkdir(exist_ok=True)
    for version, name in (("old", P.REFERENCE), ("new", "batched")):
        shutil.copy(out / version / "physics" / "data" / f"{P.REFERENCE}.npz", both / f"{name}.npz")
    m = P.compute_jets([P.REFERENCE, "batched"], both, P.colliderml_dataset("colliderml_ttbar_full/1:1.0.0"))["vs_ref"]["batched"]
    print(f"new vs old decoder, both FP32: jets matched={m['angular_recall']:.4f} median={m['med']:.5f} IQR={m['iqr']:.5f}")


if __name__ == "__main__":
    {"timing": timing, "physics": physics}[sys.argv[1]](Path(sys.argv[2]))
