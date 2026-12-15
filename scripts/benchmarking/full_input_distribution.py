#!/usr/bin/env python3
"""Event-size distributions of the general ("full") ColliderML inputs.

Read-only counterpart of bin_dataset.py: the full datasets store each element
kind separately (X_track, X_cluster, ...), and a model's input length is the sum
over its selected kinds. Writes a PDF, per-event lengths (.npz) and stats (.json).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

KINDS = {"track": "Tracks", "cluster": "Clusters", "hit_tracker": "Tracker hits", "hit_calo": "Calo hits"}
SELECTIONS = {  # full_elements of the benchmarked models
    "track_cluster": ("Tracks + clusters", ("track", "cluster")),
    "track_calohit": ("Tracks + calo hits", ("track", "hit_calo")),
    "hits": ("Tracker hits + calo hits", ("hit_tracker", "hit_calo")),
}


def stats(n):
    q = np.percentile(n, [5, 50, 95, 99])
    return {"min": int(n.min()), "p5": float(q[0]), "median": float(q[1]), "mean": float(n.mean()),
            "std": float(n.std()), "p95": float(q[2]), "p99": float(q[3]), "max": int(n.max())}


def panel(ax, n, title):
    s = stats(n)
    ax.hist(n, bins=60, color="#2a78d6", edgecolor="white", linewidth=0.4)
    top = ax.get_ylim()[1] * 1.12
    ax.set_ylim(0, top)
    for key, style in (("median", "-"), ("p95", "--")):
        ax.axvline(s[key], color="#333333", linewidth=1.2, linestyle=style)
        ax.text(s[key], top * 0.97, f" {key} {s[key]:,.0f}", va="top", fontsize=9, color="#333333")
    ax.set_title(f"{title}   (min {s['min']:,}, max {s['max']:,})", loc="left", fontsize=11)
    ax.set_ylabel("Events")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--dataset", default="colliderml_ttbar_full/1:1.0.0")
    p.add_argument("--split", default="test")
    p.add_argument("--num-events", type=int, default=None, help="Default: the whole split")
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()

    source = tfds.builder(args.dataset, data_dir=args.data_dir).as_data_source(split=args.split)
    total = min(args.num_events or len(source), len(source))
    counts = {k: np.zeros(total, dtype=np.int64) for k in KINDS}
    for i in range(total):
        example = source[i]
        for k in KINDS:
            counts[k][i] = example[f"X_{k}"].shape[0]
        if (i + 1) % 500 == 0:
            print(f"Read {i + 1:,}/{total:,}", flush=True)
    lengths = {m: sum(counts[k] for k in kinds) for m, (_, kinds) in SELECTIONS.items()}

    args.outdir.mkdir(parents=True, exist_ok=True)
    np.savez(args.outdir / "event_lengths.npz", **lengths, **{f"kind_{k}": v for k, v in counts.items()})
    report = {"dataset": args.dataset, "split": args.split, "events": total,
              "inputs": {m: stats(n) for m, n in lengths.items()}, "kinds": {k: stats(n) for k, n in counts.items()}}
    (args.outdir / "event_size_statistics.json").write_text(json.dumps(report, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(args.outdir / "event_size_distributions.pdf") as pdf:
        for heading, items in (
            ("Input elements per event, by model input", [(lengths[m], t) for m, (t, _) in SELECTIONS.items()]),
            ("Elements per event, by kind", [(counts[k], t) for k, t in KINDS.items()]),
        ):
            fig, axes = plt.subplots(len(items), 1, figsize=(9, 2.9 * len(items) + 0.8))
            for ax, (n, title) in zip(axes, items):
                panel(ax, n, title)
            axes[-1].set_xlabel("Elements per event (x-axis scale differs between panels)")
            fig.suptitle(f"{heading}  |  {args.dataset}, {args.split} split, {total:,} events", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.98))
            pdf.savefig(fig)
            plt.close(fig)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
