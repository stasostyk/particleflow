#!/usr/bin/env python3
"""Combine the runs of one experiment on different nodes of one machine (SETUP.md, section 6).

    scripts/benchmarking/shared/combine_three_nodes.py RUN_DIR RUN_DIR RUN_DIR [--out DIR]

RUN_DIRs are result folders of the same experiment and machine: the full run first, then the
timing-only repeats (shared/submit_three_nodes.sh prints the command). For every timing it reports
the median over the runs with their minimum and maximum (error bars). A speedup is computed within
each run first, against the run's baseline (the first variant, or the FP32 row of graphs 1, 2
and 7), and then the median of those ratios is taken. Output error vs FP32 is shown per run, as a
check that the repeats match the full run; jets come from the full run only.

Writes combined.json and combined.md into --out (default: next to the first run, "<name>_combined").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys


def load(run: Path) -> dict:
    """{"kind", "meta", "values": {key: {metric: value}}, "baseline": {key: key of its baseline}}"""
    meta = json.loads((run / "run.json").read_text())
    values, baseline = {}, {}
    if (run / "precision_table.json").exists():
        table = json.loads((run / "precision_table.json").read_text())
        rows = [r for r in table["rows"] if r.get("events_per_s")]
        for row in rows:
            for b, rate in row["events_per_s"].items():
                key = (row["rest_of_model"], f"batch {b}")
                values[key] = {"events_per_s": rate["mean"], "mean_latency_ms": rate.get("mean_latency_ms"),
                               "output_error": (row.get("output_error_vs_fp32") or {}).get("value"),
                               "jets": (row.get("jets_matching_fp32") or {}).get("value")}
                baseline[key] = ("FP32", f"batch {b}")
        kind = "precision_study"
    elif (run / "summary.json").exists():
        summary = json.loads((run / "summary.json").read_text())
        first = next(v for v in summary["variants"] if v != summary["reference"])
        for b, per_variant in summary["results"].items():
            for variant, r in per_variant.items():
                for timing, t in (r.get("timings") or {}).items():
                    s = t["summary"]
                    key = (variant, f"batch {b}", timing)
                    values[key] = {"events_per_s": s["throughput_events_per_s"]["mean"],
                                   "mean_latency_ms": s["mean_latency_ms"]["mean"],
                                   "output_error": (r.get("accuracy") or {}).get("mae")}
                    baseline[key] = (first, f"batch {b}", timing)
        kind = "batch_sizes"
    elif (run / "input_length.json").exists():
        data = json.loads((run / "input_length.json").read_text())
        first = data["variants"][0]
        for m in data["measurements"]:
            key = (m["variant"], f"size {m['event_size']}")
            values[key] = {"events_per_s": m["throughput_events_s"], "mean_latency_ms": m["mean_latency_ms"],
                           "output_error": m.get("mae_mean")}
            baseline[key] = (first, f"size {m['event_size']}")
        kind = "input_length"
    else:
        raise SystemExit(f"{run}: no precision_table.json, summary.json or input_length.json")
    return {"kind": kind, "meta": meta, "values": values, "baseline": baseline}


def spread(xs):
    xs = [x for x in xs if x is not None]
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)} if xs else None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    runs = [load(r) for r in args.runs]
    warnings = []
    kinds = {r["kind"] for r in runs}
    same = {(r["meta"]["experiment"], r["meta"]["platform"]) for r in runs}
    if len(kinds) > 1 or len(same) > 1:
        raise SystemExit(f"Not the same experiment and machine: {sorted(same)}")
    hosts = [(r["meta"].get("placement") or {}).get("host") for r in runs]
    gpus = [(r["meta"].get("placement") or {}).get("gpu_uuid") for r in runs]
    gpus = [None if g in (None, "", "unknown") else g for g in gpus]
    if None in hosts or len(set(hosts)) < len(hosts):
        if None not in gpus and len(set(gpus)) == len(gpus):  # one node, but different GPUs (Flatiron H200)
            warnings.append(f"runs share nodes {hosts} but use {len(runs)} different GPUs; state it in the methodology")
        else:
            warnings.append(f"runs are not on {len(runs)} different nodes or GPUs: {hosts}, GPUs {gpus}")
    for path, r in zip(args.runs, runs):
        placement = r["meta"].get("placement") or {}
        if r["meta"].get("smoke_test"):
            warnings.append(f"{path.name}: smoke test, not a measurement")
        if placement.get("membind") in (None, "none"):
            warnings.append(f"{path.name}: memory not bound to the GPU's NUMA node (placement: {placement or 'missing'})")
    if len(runs) != 3:
        warnings.append(f"{len(runs)} runs instead of 3")
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)

    keys = [k for k in runs[0]["values"] if all(k in r["values"] for r in runs)]
    missing = sorted({k for r in runs for k in r["values"]} - set(keys))
    if missing:
        warnings.append(f"{len(missing)} measurements are not in every run and are left out, e.g. {missing[:3]}")
        print(f"WARNING: {warnings[-1]}", file=sys.stderr)
    combined = []
    for key in keys:
        per_run = [r["values"][key] for r in runs]
        base = runs[0]["baseline"][key]
        ratios = [v["events_per_s"] / r["values"][base]["events_per_s"]
                  if base in r["values"] and r["values"][base]["events_per_s"] else None
                  for v, r in zip(per_run, runs)]
        combined.append({"key": list(key),
                         "events_per_s": spread([v["events_per_s"] for v in per_run]),
                         "mean_latency_ms": spread([v["mean_latency_ms"] for v in per_run]),
                         "speedup_vs": list(base), "speedup": spread(ratios),
                         "output_error_per_run": [v["output_error"] for v in per_run],
                         "jets_full_run": per_run[0].get("jets")})

    meta = runs[0]["meta"]
    out = args.out or args.runs[0].parent / f"{args.runs[0].name}_combined"
    out.mkdir(parents=True, exist_ok=True)
    report = {"experiment": meta["experiment"], "platform": meta["platform"], "label": meta["label"],
              "runs": [str(r) for r in args.runs], "hosts": hosts, "gpus": gpus, "warnings": warnings,
              "method": "median over runs, min and max as error bars; speedup computed within each run, then the median",
              "measurements": combined}
    (out / "combined.json").write_text(json.dumps(report, indent=2) + "\n")

    def fmt(s, digits=1):
        return f"{s['median']:.{digits}f} [{s['min']:.{digits}f}, {s['max']:.{digits}f}]" if s else "-"

    lines = [f"**{meta['label']}, {meta['experiment']}**: median [min, max] over {len(runs)} runs on {', '.join(map(str, hosts))}", ""]
    lines += [f"WARNING: {w}" for w in warnings] + ([""] if warnings else [])
    lines += ["| Measurement | Events/s | Mean latency, ms | Speedup | vs | Output error per run | Jets, full run |",
              "|---|---|---|---|---|---|---|"]
    for c in combined:
        errors = ", ".join("-" if e is None else f"{e:.4f}" for e in c["output_error_per_run"])
        jets = "-" if c["jets_full_run"] is None else f"{100 * c['jets_full_run']:.1f}%"
        lines.append(f"| {' / '.join(c['key'])} | {fmt(c['events_per_s'])} | {fmt(c['mean_latency_ms'])} | "
                     f"{fmt(c['speedup'], 3)} | {c['speedup_vs'][0]} | {errors} | {jets} |")
    (out / "combined.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten: {out}/combined.json, combined.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
