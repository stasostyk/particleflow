#!/usr/bin/env python3
"""Extract a fixed, reproducible pool of REAL ColliderML events for input-size benchmarks.

Reads the first --events-per-shard events of --split from every shard directory
<data-dir>/<dataset>/<shard>/<version> (shards 1..10 by default) and stores them
unchanged in one file:

    rows     float32 (total_elements, 17)  all events concatenated (tracks first, then
                                           clusters inside each event, as stored)
    offsets  int64   (num_events + 1,)     event i = rows[offsets[i]:offsets[i+1]]
    sources  list[str]                      "<shard>/<split>/<index>" per event
    meta     dict                           settings and summary statistics

The selection depends only on the arguments, so re-running reproduces the same file.
Also prints what the pool contains (element counts, track fraction, feature ranges).

Example:
    python extract_real_pool.py --data-dir /nobackup/.../shared --out real_pool/test300.pt
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

FEATURES_TRACK = ["type", "pt", "eta", "sin_phi", "cos_phi", "p", "d0", "z0", "theta", "qop",
                  "tanLambda", "omega", "r_innermost", "n_meas", "-", "-", "-"]
FEATURES_CLUSTER = ["type", "et", "eta", "sin_phi", "cos_phi", "energy", "x", "y", "z", "-",
                    "e_ecal", "e_hcal", "e_other", "num_hits", "sigma_x", "sigma_y", "sigma_z"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--version", default="1.2.0")
    ap.add_argument("--shards", nargs="+", default=[str(i) for i in range(1, 11)])
    ap.add_argument("--split", default="test")
    ap.add_argument("--events-per-shard", type=int, default=30)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    import tensorflow_datasets as tfds

    events, sources = [], []
    for shard in args.shards:
        path = args.data_dir / args.dataset / shard / args.version
        source = tfds.builder_from_directory(str(path)).as_data_source(split=args.split)
        if len(source) < args.events_per_shard:
            raise ValueError(f"{path}: only {len(source)} {args.split} events")
        for i in range(args.events_per_shard):
            x = np.asarray(source[i]["X"], dtype=np.float32)
            if x.ndim != 2 or x.shape[1] != 17 or not np.isfinite(x).all():
                raise ValueError(f"{path} event {i}: bad shape/values {x.shape}")
            if not np.isin(x[:, 0], (1.0, 2.0)).all():
                raise ValueError(f"{path} event {i}: element types other than 1/2")
            events.append(x)
            sources.append(f"{shard}/{args.split}/{i}")
        print(f"shard {shard}: {args.events_per_shard} events", flush=True)

    rows = np.concatenate(events)
    offsets = np.cumsum([0] + [len(e) for e in events]).astype(np.int64)
    n = np.diff(offsets)
    n_trk = np.array([(e[:, 0] == 1).sum() for e in events])
    digest = hashlib.sha256(rows.tobytes() + offsets.tobytes()).hexdigest()

    print(f"\n{len(events)} events, {len(rows)} elements, sha256={digest[:16]}")
    print(f"elements/event: min {n.min()}  median {int(np.median(n))}  max {n.max()}")
    print(f"tracks/event:   min {n_trk.min()}  median {int(np.median(n_trk))}  max {n_trk.max()}")
    print(f"track fraction: mean {np.mean(n_trk / n):.3f}  (min {np.min(n_trk / n):.3f}, max {np.max(n_trk / n):.3f})")
    print(f"order check (tracks before clusters in every event): "
          f"{all((np.diff(e[:, 0]) >= 0).all() for e in events)}")
    for kind, code, names in (("TRACKS", 1, FEATURES_TRACK), ("CLUSTERS", 2, FEATURES_CLUSTER)):
        sel = rows[rows[:, 0] == code]
        print(f"\n{kind}: {len(sel)} elements")
        print(f"  {'col':>3} {'feature':>12} {'min':>11} {'p1':>11} {'median':>11} {'p99':>11} {'max':>11} {'zeros':>6}")
        for c, name in enumerate(names):
            v = sel[:, c]
            q = np.quantile(v, [0.01, 0.5, 0.99])
            print(f"  {c:3d} {name:>12} {v.min():11.4g} {q[0]:11.4g} {q[1]:11.4g} {q[2]:11.4g} "
                  f"{v.max():11.4g} {np.mean(v == 0):6.1%}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": torch.from_numpy(rows), "offsets": torch.from_numpy(offsets),
                "sources": sources,
                "meta": {"data_dir": str(args.data_dir), "dataset": args.dataset,
                         "version": args.version, "shards": args.shards, "split": args.split,
                         "events_per_shard": args.events_per_shard, "sha256": digest,
                         "track_fraction_mean": float(np.mean(n_trk / n))}}, args.out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
