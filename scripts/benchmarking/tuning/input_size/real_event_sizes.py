#!/usr/bin/env python3
r"""Benchmark MLPF on WHOLE, unmodified real ColliderML events of different sizes.

Unlike input_size.py (synthetic or subsampled events), every event here is a
complete real collision exactly as stored in the dataset, so outputs keep their
physical meaning. The x-axis is therefore set by which sizes actually occur.

Two stages, both reproducible:

1. Selection (CPU, runs once, cached in --selection):
   scan --scan-per-shard events of --split in every shard directory
   <data-dir>/<dataset>/<shard>/<version>, record every event size, then place
   split [smallest, largest] scanned size into --num-points equal-width bins and
   keep up to --events-per-point events per bin, closest to the bin centre (the
   sparse tails keep all they have; a bin with < 2 events merges into its inner
   neighbour). A further
   --calibration-events events, disjoint from those, spread over the size range,
   are kept for FP8 static calibration. Selection depends only on the arguments.

2. Benchmark (GPU, B=1, one fresh process per variant, like input_size.py):
   golden FP32 reference (untimed, saved per point), then for every variant:
   two untimed warmup passes over the point's events, --repeats timed passes, and
   one untimed MAE pass against the reference. Plotted at the MEAN size of each
   point's events, with the same four charts as input_size.py. A second PDF
   (<output>_distribution.pdf) shows the scanned sizes and the selected events.

General "full" datasets (tracks, clusters and hits stored separately) are given by their TFDS
name, e.g. --dataset colliderml_ttbar_full/1:1.0.0 --split "test[:2500]" --scan-per-shard 2500.
They have no shard directories, and the model's own element kinds are read (as in training).

Example:
    python real_event_sizes.py --data-dir /nobackup/.../shared \
        --selection real_pool/real_sizes.pt --model-kwargs model_kwargs.pkl \
        --checkpoint checkpoint.pth --pad-bin-size 128 \
        --save-reference refs_real_sizes/ --output-pdf real_event_sizes.pdf
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
from pathlib import Path
import tempfile
from time import perf_counter

from benchmark_variants import REFERENCE_NAME, REGISTRY
from input_size import (DEVICE, HEAD_NAMES, NAME_WIDTH, SEED, VARIANT_NAMES, Measurement,
                        compute_mae, mean_ci95, plot_pdf, verify_variant)


@dataclass(frozen=True)
class Settings:
    model_kwargs: Path
    checkpoint: Path
    pad_bin_size: int
    selection: Path
    repeats: int
    allow_partial_state: bool = False
    compile: bool = False


# --------------------------------------------------------------------------- selection
def event_source(args, shard):
    """(events, size of one event, input features of one event) of a shard, or of a full dataset."""
    import numpy as np
    import tensorflow_datasets as tfds

    if shard is not None:
        path = args.data_dir / args.dataset / shard / args.version
        source = tfds.builder_from_directory(str(path)).as_data_source(split=args.split)
        return source, lambda e: int(np.asarray(e["X"]).shape[0]), lambda e: e["X"]
    import pickle

    from mlpf.conf import MLPFConfig
    from mlpf.model.full_view import materialize_full_example
    with args.model_kwargs.open("rb") as f:
        raw = pickle.load(f)  # trusted model file, as in benchmark_worker.load_config_and_state
    config = MLPFConfig.model_validate(raw if isinstance(raw, dict) else raw.model_dump())
    source = tfds.builder(args.dataset, data_dir=str(args.data_dir)).as_data_source(split=args.split)
    if not config.uses_full_datasets():  # *_pf datasets store the model input as X
        return source, lambda e: int(np.asarray(e["X"]).shape[0]), lambda e: e["X"]
    kinds = tuple(config.full_elements)
    print(f"{args.dataset} {args.split}: input elements {kinds}", flush=True)
    return (source, lambda e: sum(len(e[f"X_{kind}"]) for kind in kinds),
            lambda e: materialize_full_example(e, kinds)["X"])


def select_events(args) -> None:
    import numpy as np
    import torch

    lengths, sources, handles, opened = [], [], [], {}
    if ":" in args.dataset:
        args.shards = [None]
    for shard in args.shards:
        opened[shard] = source, size_of, _ = event_source(args, shard)
        count = min(len(source), args.scan_per_shard)
        for i in range(count):
            lengths.append(size_of(source[i]))
            sources.append(f"{shard or args.dataset}/{args.split}/{i}")
            handles.append((shard, i))
        print(f"{shard or args.dataset}: scanned {count} events "
              f"(running min {min(lengths)}, max {max(lengths)})", flush=True)
    lengths_np = np.asarray(lengths)
    if len(lengths_np) < args.num_points * args.events_per_point + args.calibration_events:
        raise ValueError("Not enough scanned events for the requested selection")

    # Equal-width size bins from the smallest to the largest event. Each bin keeps
    # up to --events-per-point events closest to its centre; sparse tail bins keep
    # all they have and are merged into their inner neighbour if they hold < 2.
    edges = np.linspace(lengths_np.min(), lengths_np.max(), args.num_points + 1)
    bin_of = np.clip(np.searchsorted(edges, lengths_np, side="right") - 1, 0, args.num_points - 1)
    bins = [[k] for k in range(args.num_points)]
    members = [np.flatnonzero(bin_of == k) for k in range(args.num_points)]
    while True:
        counts = [len(m) for m in members]
        small = [i for i, c in enumerate(counts) if c < 2]
        if not small:
            break
        i = small[0]
        j = i + 1 if i < len(members) / 2 else i - 1  # merge towards the centre
        lo, hi = min(i, j), max(i, j)
        members[lo] = np.concatenate([members[lo], members[hi]])
        bins[lo] = bins[lo] + bins[hi]
        del members[hi], bins[hi]
    targets, points = [], []
    for group, idx in zip(bins, members):
        lo_edge, hi_edge = edges[group[0]], edges[group[-1] + 1]
        centre = 0.5 * (lo_edge + hi_edge)
        order = np.argsort(np.abs(lengths_np[idx] - centre), kind="stable")  # stable: reproducible
        points.append(sorted(idx[order[:args.events_per_point]].tolist()))
        targets.append(centre)
    used = np.zeros(len(lengths_np), dtype=bool)
    used[[i for p in points for i in p]] = True
    # Calibration: disjoint, evenly spread over the sorted remaining sizes.
    remaining = np.flatnonzero(~used)
    remaining = remaining[np.argsort(lengths_np[remaining], kind="stable")]
    calibration = remaining[np.linspace(0, len(remaining) - 1, args.calibration_events).round().astype(int)]

    # Load the selected events' full feature matrices (X) unchanged.
    wanted = sorted(set(i for p in points for i in p) | set(calibration.tolist()))
    events = {}
    for idx in wanted:
        shard, i = handles[idx]
        source, _, features = opened[shard]
        x = np.asarray(features(source[i]), dtype=np.float32)
        if x.shape[0] != lengths_np[idx] or not np.isfinite(x).all():
            raise ValueError(f"{sources[idx]}: re-read mismatch or non-finite values")
        events[idx] = torch.from_numpy(np.ascontiguousarray(x))

    print(f"\nscanned {len(lengths_np)} events: min {lengths_np.min()}, median "
          f"{int(np.median(lengths_np))}, max {lengths_np.max()}")
    print(f"{'point':>5} {'centre':>7} {'mean':>7} {'min':>7} {'max':>7}  events")
    for p, (target, idxs) in enumerate(zip(targets, points)):
        sizes = lengths_np[idxs]
        print(f"{p:5d} {target:7.0f} {sizes.mean():7.0f} {sizes.min():7d} {sizes.max():7d}  {len(idxs)}")
    args.selection.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "points": [{"target": float(t), "event_ids": idxs} for t, idxs in zip(targets, points)],
        "calibration_ids": calibration.tolist(),
        "events": events,                      # scan index -> (N, 17) float32, unchanged
        "scanned_lengths": lengths_np.tolist(),
        "scanned_sources": sources,
        "settings": {"data_dir": str(args.data_dir), "dataset": args.dataset, "version": args.version,
                     "shards": args.shards, "split": args.split, "scan_per_shard": args.scan_per_shard,
                     "num_points": args.num_points, "events_per_point": args.events_per_point,
                     "calibration_events": args.calibration_events},
    }, args.selection)
    print(f"wrote {args.selection}", flush=True)


# --------------------------------------------------------------------------- benchmark
@dataclass(frozen=True)
class EventMeasurement(Measurement):
    """Also GPU use during the timed passes (NVML: None if unavailable) and PyTorch's peak memory."""
    p50_latency_ms: float | None = None
    p99_latency_ms: float | None = None
    peak_allocated_mib: float | None = None
    peak_reserved_mib: float | None = None
    gpu_stats: dict | None = None               # all values of NvmlSampler.stop
    memory_at_start: dict | None = None   # benchmark_worker.cleanup_and_report


def _padded(n: int, multiple: int) -> int:
    return (n + multiple - 1) // multiple * multiple if multiple else n


def benchmark_variant(name: str, settings: Settings, reference_dir: Path,
                      is_reference: bool) -> list[Measurement]:
    """Runs in a fresh process (own CUDA context), like input_size.benchmark_variant."""
    import numpy as np
    import torch

    import benchmark_worker
    from benchmark_variants import get_variant
    from benchmark_worker import (MIB, NvmlSampler, build_model, cleanup_and_report, compiled_graph_count, extract_event_heads,
                                  forward, load_config_and_state, prepare_fp8)

    device = torch.device(DEVICE)
    torch.cuda.set_device(device)
    torch.manual_seed(SEED)
    variant = get_variant(name)
    if is_reference and (name != REFERENCE_NAME or variant.compile):
        raise RuntimeError(f"The only golden reference is the uncompiled {REFERENCE_NAME}")
    torch.backends.cuda.matmul.allow_tf32 = variant.precision.allow_tf32
    torch.backends.cudnn.allow_tf32 = variant.precision.allow_tf32
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high" if variant.precision.allow_tf32 else "highest")

    selection = torch.load(settings.selection, map_location="cpu", weights_only=False)
    config, state, pad_multiple = load_config_and_state({
        "model_kwargs": str(settings.model_kwargs), "checkpoint": str(settings.checkpoint),
        "pad_bin_size": settings.pad_bin_size, "fixed_seq_len": None})
    model = build_model(config, state, variant, device, partial=settings.allow_partial_state)
    del state
    if config.uses_full_datasets():  # as in benchmark_worker.run_job: checks on real element rows
        benchmark_worker.SYNTHETIC_ROWS = torch.cat(
            [selection["events"][i] for i in selection["calibration_ids"][:8]]).contiguous()

    def to_input(event):
        n = event.shape[0]
        x = torch.zeros((1, _padded(n, pad_multiple), event.shape[1]), dtype=torch.float32)
        mask = torch.zeros((1, x.shape[1]), dtype=torch.bool)
        x[0, :n] = event
        mask[0, :n] = True
        return x, mask

    def to_gpu(batch):
        return batch[0].to(device), batch[1].to(device)

    calibration = [to_gpu(to_input(selection["events"][i])) for i in selection["calibration_ids"]]
    prepare_fp8(model, variant, iter(calibration), device)
    del calibration
    verify_variant(model, variant, config, pad_multiple, device)
    compiled = not is_reference and (variant.compile or settings.compile)
    if settings.compile and compiled:
        model = benchmark_worker.compile_model(model, "default", True)
    elif compiled:
        model = torch.compile(model, mode=variant.compile_mode)
    gpu_name = torch.cuda.get_device_name(device)
    measurements = []
    sampler = None if is_reference else NvmlSampler(device.index or 0, 100)

    with torch.inference_mode():
        for p, point in enumerate(selection["points"]):
            ids = point["event_ids"]
            inputs = [to_input(selection["events"][i]) for i in ids]
            sizes = [int(m.sum()) for _, m in inputs]
            mean_size = float(np.mean(sizes))
            ref_path = reference_dir / f"reference_point_{p:03d}.pt"

            if is_reference:
                heads = []
                for j, (x, mask) in enumerate(map(to_gpu, inputs)):
                    out = extract_event_heads(forward(model, variant, x, mask), mask.cpu(), 0, ids[j])
                    if not all(bool(torch.isfinite(v).all()) for v in out.values()):
                        raise ValueError(f"Reference outputs non-finite: point {p}, event {ids[j]}")
                    heads.append(out)
                torch.save({"event_ids": ids, "heads": heads}, ref_path)
                print(f"  {name:{NAME_WIDTH}s} point={p:3d} mean size={mean_size:8.0f} "
                      f"saved {len(ids)} reference events (untimed)", flush=True)
                del inputs, heads
                continue

            memory_at_start = cleanup_and_report(device, sampler)  # NVML memory then belongs to this size
            for _ in range(2):  # untimed warmup (compile for these shapes); see prewarm_real_batches
                for x, mask in map(to_gpu, inputs):
                    forward(model, variant, x, mask)
            torch.cuda.synchronize(device)
            latencies = []
            graphs = compiled_graph_count()
            torch.cuda.reset_peak_memory_stats(device)
            sampler.start()
            for _ in range(settings.repeats):  # like the "model" mode of benchmark_worker.time_batch
                for x, mask in map(to_gpu, inputs):
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    out = forward(model, variant, x, mask)
                    torch.cuda.synchronize(device)
                    latencies.append(1000 * (perf_counter() - start))
                    del out
            gpu = sampler.stop()
            if "energy_j" in gpu:
                gpu["energy_per_event_j"] = gpu["energy_j"] / len(latencies)
            peak_allocated = torch.cuda.max_memory_allocated(device) / MIB
            peak_reserved = torch.cuda.max_memory_reserved(device) / MIB
            elapsed_s = sum(latencies) / 1000
            if compiled_graph_count() != graphs:
                print(f"WARNING: {name} point={p} was recompiled DURING the timed passes", flush=True)
            saved = torch.load(ref_path, map_location="cpu", weights_only=True)
            if saved["event_ids"] != ids:
                raise RuntimeError(f"Reference {ref_path} was made for different events")
            errors = []
            for j, (x, mask) in enumerate(map(to_gpu, inputs)):
                out = extract_event_heads(forward(model, variant, x, mask), mask.cpu(), 0, ids[j])
                errors.append(compute_mae(out, saved["heads"][j]))
            mae_mean, mae_low, mae_high = mean_ci95(errors, clip_at_zero=True)
            mean_ms, mean_low, mean_high = mean_ci95(  # over events: repeats of one event are not independent
                np.reshape(latencies, (settings.repeats, len(inputs))).mean(axis=0).tolist())
            p95_ms = float(np.percentile(latencies, 95))
            timed = len(latencies)
            measurements.append(EventMeasurement(
                p50_latency_ms=float(np.percentile(latencies, 50)),
                p99_latency_ms=float(np.percentile(latencies, 99)),
                peak_allocated_mib=peak_allocated,
                peak_reserved_mib=peak_reserved, gpu_stats=gpu, memory_at_start=memory_at_start,
                variant=name, event_size=int(round(mean_size)),
                padded_size=_padded(max(sizes), pad_multiple), num_events=timed,
                mae_events=len(errors), mean_latency_ms=mean_ms, mean_latency_ci95_low=mean_low,
                mean_latency_ci95_high=mean_high, p95_latency_ms=p95_ms,
                throughput_events_s=timed / elapsed_s, mae_mean=mae_mean,
                mae_ci95_low=mae_low, mae_ci95_high=mae_high, gpu=gpu_name))
            print(f"  {name:{NAME_WIDTH}s} point={p:3d} size={mean_size:8.0f} "
                  f"[{min(sizes)}-{max(sizes)}] mean={mean_ms:8.3f} ms p95={p95_ms:8.3f} ms "
                  f"rate={timed / elapsed_s:7.1f} ev/s MAE={mae_mean:.5g} "
                  f"[95% CI {mae_low:.5g}, {mae_high:.5g}]", flush=True)
            del inputs, saved

    if compiled and compiled_graph_count() == 0:
        raise RuntimeError(f"{name}: torch.compile produced zero graphs")
    return measurements


def plot_distribution(selection_path: Path, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    sel = torch.load(selection_path, map_location="cpu", weights_only=False)
    lengths = np.asarray(sel["scanned_lengths"])
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.hist(lengths, bins=80, color="#9aa7b8", label=f"scanned events ({len(lengths)})")
    for k, point in enumerate(sel["points"]):
        chosen = lengths[point["event_ids"]]
        ax.plot(chosen, np.full(len(chosen), -0.02 * ax.get_ylim()[1] * (1 + k % 2)), "|",
                color="#1f4e79", markersize=8, label="selected events" if k == 0 else None)
    calib = lengths[sel["calibration_ids"]]
    ax.plot(calib, np.full(len(calib), -0.07 * ax.get_ylim()[1]), "|", color="#c0504d",
            markersize=8, label="FP8 calibration events")
    s = sel["settings"]
    ax.set(xlabel="Input elements per event", ylabel="Events",
           title=f"Event-size distribution: {s['dataset']}"
                 + (f" shards {s['shards'][0]}-{s['shards'][-1]}" if s['shards'][0] else "") + ", "
                 f"split {s['split']}  |  min {lengths.min()}, median {int(np.median(lengths))}, "
                 f"max {lengths.max()}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, format="pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = ap.add_argument_group("selection (used only if --selection does not exist yet)")
    sel.add_argument("--data-dir", type=Path)
    sel.add_argument("--dataset", default="dataset")
    sel.add_argument("--version", default="1.2.0")
    sel.add_argument("--shards", nargs="+", default=[str(i) for i in range(1, 11)])
    sel.add_argument("--split", default="test")
    sel.add_argument("--scan-per-shard", type=int, default=1000)
    sel.add_argument("--num-points", type=int, default=20)
    sel.add_argument("--events-per-point", type=int, default=20)
    sel.add_argument("--calibration-events", type=int, default=32)
    ap.add_argument("--selection", type=Path, required=True, help="Selection file (created if missing)")
    ap.add_argument("--select-only", action="store_true", help="Stop after writing the selection")
    ap.add_argument("--model-kwargs", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--pad-bin-size", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=20, help="Timed passes over each point's events")
    ap.add_argument("--output-pdf", type=Path)
    ap.add_argument("--output-json", type=Path, help="Also write every measured point as JSON")
    ap.add_argument("--variants", nargs="+", default=list(VARIANT_NAMES),
                    help="Variants to time (default: input_size.VARIANT_NAMES)")
    ap.add_argument("--allow-partial-state", action="store_true")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile(dynamic=True) every timed variant; the reference stays eager")
    ref = ap.add_mutually_exclusive_group()
    ref.add_argument("--save-reference", type=Path, metavar="DIR")
    ref.add_argument("--load-reference", type=Path, metavar="DIR",
                     help="Reuse a reference saved for the SAME --selection (event ids are checked)")
    args = ap.parse_args()

    if not args.selection.is_file():
        if args.data_dir is None:
            ap.error("--data-dir is required to create a new --selection")
        if ":" in args.dataset and args.model_kwargs is None:
            ap.error("--model-kwargs is required to read a full dataset")
        if args.events_per_point < 2:
            ap.error("--events-per-point must be >= 2 (MAE confidence intervals)")
        select_events(args)
    if args.select_only:
        return
    if args.model_kwargs is None or args.checkpoint is None or args.output_pdf is None:
        ap.error("--model-kwargs, --checkpoint and --output-pdf are required to benchmark")
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    names = tuple(n for n in args.variants if n != REFERENCE_NAME)
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        ap.error(f"Unknown variants: {unknown}")
    settings = Settings(args.model_kwargs, args.checkpoint, args.pad_bin_size, args.selection, args.repeats,
                        args.allow_partial_state, args.compile)
    print(f"Variants: {', '.join(names)} | selection: {args.selection} | repeats: {args.repeats}", flush=True)

    rows = []
    context = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="mlpf_reference_", dir=args.output_pdf.resolve().parent) as scratch:
        if args.load_reference is not None:
            reference_dir = args.load_reference
            print(f"\n[reference] reusing {reference_dir}", flush=True)
        else:
            reference_dir = args.save_reference or Path(scratch)
            reference_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n[reference] {REFERENCE_NAME} -> {reference_dir}", flush=True)
            with ProcessPoolExecutor(max_workers=1, mp_context=context) as ex:
                ex.submit(benchmark_variant, REFERENCE_NAME, settings, reference_dir, True).result()
        for name in names:
            print(f"\n[variant] {name}", flush=True)
            with ProcessPoolExecutor(max_workers=1, mp_context=context) as ex:
                rows.extend(ex.submit(benchmark_variant, name, settings, reference_dir, False).result())

    import torch
    sel = torch.load(args.selection, map_location="cpu", weights_only=False)
    if args.output_json is not None:
        args.output_json.write_text(json.dumps(
            {"reference": REFERENCE_NAME, "variants": list(names), "repeats": args.repeats, "compile": args.compile,
             "pad_bin_size": args.pad_bin_size, "selection": sel["settings"],
             "points": [{"target": p["target"], "events": [sel["scanned_sources"][i] for i in p["event_ids"]],
                         "sizes": [sel["scanned_lengths"][i] for i in p["event_ids"]]} for p in sel["points"]],
             "measurements": [asdict(r) for r in rows]}, indent=2) + "\n")
    n_points, per_point = len(sel["points"]), len(sel["points"][0]["event_ids"])
    plot_pdf(rows, names, REFERENCE_NAME, args.output_pdf,
             title="MLPF  |  Inference on whole real ColliderML events",
             subtitle=(f"{rows[0].gpu}  |  batch size 1  |  {n_points} size points x {per_point} real "
                       f"events (x = mean size)  |  {args.repeats} timed passes, 2 warmup passes  |  "
                       f"MAE on all {per_point} events/point"))
    distribution_pdf = args.output_pdf.with_name(args.output_pdf.stem + "_distribution.pdf")
    plot_distribution(args.selection, distribution_pdf)
    print(f"Size distribution: {distribution_pdf.resolve()}", flush=True)
    print(f"\nPDF: {args.output_pdf.resolve()}", flush=True)


if __name__ == "__main__":
    main()
