#!/usr/bin/env python3
"""FlashAttention-2 vs FlashAttention-3 (Hopper kernels) on one SM90 GPU.

1. synthetic: random FP16 Q/K/V over sequence length, batch size and head dimension.
              FA2 has a native 32-dim kernel; FA3 runs 32-dim heads in its 64-dim kernel.
2. kernel:    Q/K/V captured from the MLPF backbone on real events.
3. model:     full forward (end to end, rest of the model in FP32), events/s.
Every stage alternates the configurations within each repeat and reports the error against
FP32 attention. FA3 is run with its defaults and with pack_gqa=False: for varlen input its
default is the grouped-query path, which plain multi-head attention does not need.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

import torch

import attention_backends as AB
import benchmark_worker as W
import sage_tuning as T
from benchmark_variants import get_variant

CONFIGS = {"fa2": {"fn": "fa2"}, "fa3": {"fn": "fa3"}, "fa3_nopack": {"fn": "fa3", "kwargs": {"pack_gqa": False}}}


def call(cfg, q, k, v, cu, max_len):
    kernel = AB._get_kernel(cfg["fn"])[0]
    if cfg["fn"] == "fa2":
        return kernel(q, k, v, cu, cu, max_len, max_len, dropout_p=0.0, causal=False)
    return kernel(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len,
                  causal=False, **cfg.get("kwargs", {}))


def gpu_ms(cfg, args, calls):
    """Mean time per call over back-to-back calls, so launch gaps matter little."""
    torch.cuda.synchronize()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(calls):
        call(cfg, *args)
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / calls


def synthetic(device, repeats, heads=16):
    generator = torch.Generator(device=device).manual_seed(0)
    rows = []
    shapes = [(1, n) for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)]
    shapes += [(64, n) for n in (256, 512, 1024, 2048)]
    for dim in (32, 64, 128):
        for batch, n in shapes:
            q, k, v = (torch.randn((batch * n, heads, dim), device=device, generator=generator).half() for _ in range(3))
            cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * n
            args = (q, k, v, cu, n)
            ref = T.reference(q, k, v, cu)
            errors = {name: T.error(call(cfg, *args).float(), ref) for name, cfg in CONFIGS.items()}
            calls = max(2, min(50, int(60 / max(gpu_ms(CONFIGS["fa2"], args, 2), 0.01))))
            times = defaultdict(list)
            for _ in range(repeats):
                for name, cfg in CONFIGS.items():
                    times[name].append(gpu_ms(cfg, args, calls))
            base = statistics.median(times["fa2"])
            for name in CONFIGS:
                row = {"head_dim": dim, "batch": batch, "length": n, "config": name, "calls": calls,
                       **T.stats(times[name]), **errors[name]}
                row["speedup_vs_fa2"] = base / row["median_ms"]
                rows.append(row)
            print(f"  D={dim:3d} B={batch:2d} n={n:5d} " + "  ".join(
                f"{r['config']} {r['median_ms']:8.4f} ms x{r['speedup_vs_fa2']:.2f} err {r['rel_l2'] or float('nan'):.1e}"
                for r in rows[-len(CONFIGS):]), flush=True)
            del q, k, v, ref, args
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model-kwargs", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--synthetic", action="store_true", help="Also run the synthetic sweep")
    p.add_argument("--num-events", type=int, default=256)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 64])
    p.add_argument("--kernel-lengths", type=int, nargs="+", default=[400, 750, 1500])
    p.add_argument("--kernel-batch", type=int, default=64)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--model-repeats", type=int, default=5)
    args = p.parse_args()

    device = torch.device("cuda:0")
    for backend in ("fa2", "fa3"):
        AB.validate_backend(backend, "float16", device, 32)
    result = {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
              "versions": {b: AB._get_kernel(b)[1] for b in ("fa2", "fa3")}, "configs": CONFIGS}
    print(result["gpu"], result["versions"], flush=True)

    def save():
        W.atomic_json(result, args.out)

    if args.synthetic:
        print("== synthetic", flush=True)
        with torch.inference_mode():
            result["synthetic"] = synthetic(device, args.repeats)
        save()

    settings = {"checkpoint": args.checkpoint, "model_kwargs": args.model_kwargs, "pad_bin_size": 8,
                "fixed_seq_len": None, "dataset": "colliderml_ttbar_full/1:1.0.0", "data_dir": args.data_dir,
                "split": "test[:2500]", "num_events": args.num_events, "input_clip": None}
    torch.backends.cuda.matmul.allow_tf32 = False
    config, state, multiple = W.load_config_and_state(settings)
    events = W.load_events(settings, config.input_dim, config)
    lengths = [len(e) for e in events]
    result.update(settings=settings, event_lengths=lengths, head_dim=config.model.attention.head_dim)
    reference, variant = get_variant("fp32_efficient"), get_variant("flash_attention_2_fp16")
    batches = {b: W.host_batches(W.make_batches(events, b, multiple, None), variant, True) for b in args.batch_sizes}
    largest = max(args.batch_sizes)
    model = W.build_model(config, state, reference, device, True)
    with torch.inference_mode():
        ref_outputs = {largest: [tuple(t.float().cpu() if isinstance(t, torch.Tensor) else t
                                       for t in W.forward(model, reference, *W.to_gpu(b, device, True)))
                                 for b in batches[largest]]}
    del model
    W.cuda_cleanup(device)

    model = W.build_model(config, state, variant, device, True)
    chosen = list(dict.fromkeys(min(range(len(events)), key=lambda i: abs(lengths[i] - t)) for t in args.kernel_lengths))
    cases = []
    for label, group in [(f"n={lengths[i]}", [events[i]]) for i in chosen] + [(f"batch{args.kernel_batch}", events[:args.kernel_batch])]:
        batch = W.host_batches(W.make_batches(group, len(group), multiple, None), variant, True)[0]
        cases.append((label, T.capture_qkv(model, variant, batch, device, [0, 5])))
    W.cuda_cleanup(device)
    T.call = call  # The stages below are shared with the SageAttention study.
    print("== kernel", flush=True)
    with torch.inference_mode():
        result["kernel"] = T.kernel_stage(CONFIGS, cases, device, args.repeats)
    save()
    print("== model", flush=True)
    result["model"] = T.model_stage(CONFIGS, model, variant, ref_outputs, batches, device, args.model_repeats)
    save()
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
