#!/usr/bin/env python3
"""Can FlashAttention-3 give the calo-hits model more on an H100? Stock kernels only.

fa2            baseline
fa3            one packed varlen call (what the benchmark uses)
fa3_dense      one flash_attn_func call per event: static instead of dynamic tile scheduler
fa3_dense_pack the same on the grouped-query path (kernel stage only)
fa3_dense_dec  fa3_dense, and the set decoder's attention (64-dim heads) on FA3 as well
fa3_fp8        FP8 Q/K/V, scaled per event and head; scaling is part of the timing

kernel: attention alone on Q/K/V captured from real events.
where:  time inside the full model spent in backbone attention, decoder attention and the rest.
model:  events/s and agreement with FP32, for three precisions of the rest of the model: the
        faster the rest, the more a faster attention kernel shows.
Needs envs/fa3_fp8 on PYTHONPATH (FP8=1 tuning/flatiron/install_fa3.sh).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import statistics
import sys

import torch

import attention_backends as AB
import benchmark_worker as W
import sage_tuning as T
from benchmark_variants import get_variant

CONFIGS = {"fa2": {"fn": "fa2"}, "fa3": {"fn": "fa3"},
           "fa3_dense": {"fn": "dense"}, "fa3_dense_pack": {"fn": "dense", "pack_gqa": True},
           "fa3_dense_dec": {"fn": "dense", "decoder": True}, "fa3_fp8": {"fn": "fp8"}}
MODEL_CONFIGS = ("fa2", "fa3", "fa3_dense", "fa3_dense_dec", "fa3_fp8")
PRECISIONS = {"FP32": "flash_attention_2_fp16", "TF32": "flash_attention_2_fp16_tf32",
              "FP16 full cast, FP32 encoder+residual": "flash_attention_2_fp16_model_enc32"}
FP8_MAX = 448.0  # Largest finite e4m3 value.
_DECODER = {"fa3": False}  # Set by the backbone call, which always precedes the decoder.


def to_fp8(x, event, batch):
    """Per-event, per-head scaling to the full e4m3 range; returns (x8, descale[batch, heads])."""
    peak = x.abs().amax(-1).float()
    peak = torch.zeros((batch, x.shape[1]), device=x.device).index_reduce_(0, event, peak, "amax")
    scale = peak.clamp_min(1e-6) / FP8_MAX
    return (x.float() / scale[event].unsqueeze(-1)).to(torch.float8_e4m3fn), scale


def call(cfg, q, k, v, cu, max_len):
    _DECODER["fa3"] = cfg.get("decoder", False)
    if cfg["fn"] == "fa2":
        return AB._get_kernel("fa2")[0](q, k, v, cu, cu, max_len, max_len, dropout_p=0.0, causal=False)
    varlen = AB._get_kernel("fa3")[0]
    packed = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len, causal=False)
    if cfg["fn"] == "fa3":
        return varlen(q, k, v, **packed)
    if cfg["fn"] == "fp8":
        batch = cu.numel() - 1
        event = torch.repeat_interleave(torch.arange(batch, device=q.device), (cu[1:] - cu[:-1]).long(),
                                        output_size=q.shape[0])
        (q8, qs), (k8, ks), (v8, vs) = (to_fp8(t, event, batch) for t in (q, k, v))
        return varlen(q8, k8, v8, q_descale=qs, k_descale=ks, v_descale=vs, **packed).to(q.dtype)
    dense, offsets = sys.modules[varlen.__module__].flash_attn_func, AB._host_offsets(cu)
    parts = [dense(*(t[s:e].unsqueeze(0) for t in (q, k, v)), causal=False, pack_gqa=cfg.get("pack_gqa"))[0]
             for s, e in zip(offsets[:-1], offsets[1:]) if e > s]
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def drop_broken(device):
    """Remove configurations that fail on random input, so that one cannot end the whole job."""
    generator = torch.Generator(device=device).manual_seed(0)
    q, k, v = (torch.randn((5000, 16, 32), device=device, generator=generator).half() for _ in range(3))
    cu, failed = torch.tensor([0, 2000, 5000], dtype=torch.int32, device=device), {}
    with torch.inference_mode():
        ref = T.reference(q, k, v, cu)
        for name, cfg in list(CONFIGS.items()):
            try:
                check = T.error(call(cfg, q, k, v, cu, 3000).float(), ref)
                if not check["finite"] or check["rel_l2"] > 0.5:
                    raise RuntimeError(f"wrong output: {check}")
                print(f"  probe {name}: error {check['rel_l2']:.1e}", flush=True)
            except (RuntimeError, TypeError, AttributeError) as exc:
                failed[name] = f"{type(exc).__name__}: {exc}"[:400]
                del CONFIGS[name]
                print(f"  probe {name}: FAILED, left out: {failed[name]}", flush=True)
    return failed


def route_decoder():
    """Let the set decoder's packed attention use FA3 when the current configuration asks for it."""
    from mlpf.model import set_decoder as sd
    original = sd.torch_varlen_attn

    def attention(q, k, v, cu_q, cu_k, max_q, max_k):
        if not _DECODER["fa3"]:
            return original(q, k, v, cu_q, cu_k, max_q, max_k)
        return AB._get_kernel("fa3")[0](q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max_q,
                                        max_seqlen_k=max_k, causal=False)
    sd.torch_varlen_attn = attention


def timed(fn, spans):
    def wrapper(*args, **kwargs):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        out = fn(*args, **kwargs)
        end.record()
        spans.append((begin, end))
        return out
    return wrapper


def where_stage(model, variant, batches_by_size, device, repeats):
    """Split the end-to-end time of the real model, and list its most expensive GPU kernels."""
    from torch.profiler import ProfilerActivity, profile
    from mlpf.model import set_decoder as sd
    rows, spans = [], {"backbone": [], "decoder": []}
    original = AB._call_external, sd.torch_varlen_attn
    current = {}
    AB._call_external = timed(lambda backend, q, k, v, cu_q, cu_k, max_q, max_k:
                              call(current["cfg"], q, k, v, cu_q, max_q), spans["backbone"])
    sd.torch_varlen_attn = timed(original[1], spans["decoder"])
    try:
        for size, batches in batches_by_size.items():
            events = sum(len(b[2]) for b in batches)
            samples = defaultdict(lambda: defaultdict(list))
            for repeat in range(repeats + 1):  # The first pass is warmup.
                for name in ("fa2", "fa3", "fa3_dense_dec", "fa3_fp8"):
                    if name not in CONFIGS:
                        continue
                    current["cfg"] = CONFIGS[name]
                    for s in spans.values():
                        s.clear()
                    total = sum(W.time_batch(model, variant, b, "e2e", device, True) for b in batches)
                    if repeat:
                        samples[name]["total"].append(total / events)
                        for part, s in spans.items():
                            samples[name][part].append(sum(a.elapsed_time(b) for a, b in s) / events)
            for name, parts in samples.items():
                row = {"batch_size": size, "config": name,
                       **{f"{part}_ms_per_event": statistics.median(v) for part, v in parts.items()}}
                current["cfg"] = CONFIGS[name]
                with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
                    W.time_batch(model, variant, batches[0], "e2e", device, True)
                kernels = defaultdict(lambda: [0.0, 0])
                for e in prof.events():
                    if e.device_type == torch.autograd.DeviceType.CUDA and not e.is_user_annotation:
                        kernels[e.name][0] += e.device_time / 1000
                        kernels[e.name][1] += 1
                row["profiled_events"] = len(batches[0][2])
                row["gpu_busy_ms"] = sum(ms for ms, _ in kernels.values())
                row["gpu_kernels"] = sum(n for _, n in kernels.values())
                row["top"] = [{"kernel": k[:140], "ms": ms, "calls": n}
                              for k, (ms, n) in sorted(kernels.items(), key=lambda kv: -kv[1][0])[:15]]
                rows.append(row)
                print(f"  B={size} {name:14s} total {row['total_ms_per_event']:7.1f} ms/event: backbone attention "
                      f"{row['backbone_ms_per_event']:6.1f}, decoder attention {row['decoder_ms_per_event']:5.2f}; "
                      f"first batch: GPU busy {row['gpu_busy_ms']:.1f} ms in {row['gpu_kernels']} launches", flush=True)
                if name in ("fa2", "fa3"):
                    for t in row["top"]:
                        print(f"      {t['ms']:8.2f} ms {t['calls']:5d}x {t['kernel'][:110]}", flush=True)
    finally:
        AB._call_external, sd.torch_varlen_attn = original
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model-kwargs", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-events", type=int, default=16)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    p.add_argument("--kernel-lengths", type=int, nargs="+", default=[20000, 35000, 60000])
    p.add_argument("--kernel-batch", type=int, default=8)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--model-repeats", type=int, default=5)
    args = p.parse_args()

    device = torch.device("cuda:0")
    for backend in ("fa2", "fa3"):
        AB.validate_backend(backend, "float16", device, 32)
    settings = {"checkpoint": args.checkpoint, "model_kwargs": args.model_kwargs, "pad_bin_size": 8,
                "fixed_seq_len": None, "dataset": "colliderml_ttbar_full/1:1.0.0", "data_dir": args.data_dir,
                "split": "test[:2500]", "num_events": args.num_events, "input_clip": None}
    torch.backends.cuda.matmul.allow_tf32 = False
    config, state, multiple = W.load_config_and_state(settings)
    events = W.load_events(settings, config.input_dim, config)
    lengths = [len(e) for e in events]
    result = {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "configs": CONFIGS,
              "versions": {b: AB._get_kernel(b)[1] for b in ("fa2", "fa3")}, "settings": settings,
              "event_lengths": lengths, "model": {}}
    print(result["gpu"], result["versions"], flush=True)
    result["left_out"] = drop_broken(device)
    route_decoder()
    T.call = call  # Shared stages of the SageAttention study.

    def batches_for(variant):
        return {b: W.host_batches(W.make_batches(events, b, multiple, None), variant, True) for b in args.batch_sizes}

    reference = get_variant("fp32_efficient")
    batches, largest = batches_for(reference), max(args.batch_sizes)
    model = W.build_model(config, state, reference, device, True)
    with torch.inference_mode():
        ref_outputs = {largest: [tuple(t.float().cpu() if isinstance(t, torch.Tensor) else t
                                       for t in W.forward(model, reference, *W.to_gpu(b, device, True)))
                                 for b in batches[largest]]}
    del model
    W.cuda_cleanup(device)

    for precision, name in PRECISIONS.items():
        variant = get_variant(name)
        torch.backends.cuda.matmul.allow_tf32 = variant.precision.allow_tf32
        model, batches = W.build_model(config, state, variant, device, True), batches_for(variant)
        if precision == "FP32":
            chosen = list(dict.fromkeys(min(range(len(events)), key=lambda i: abs(lengths[i] - t))
                                        for t in args.kernel_lengths))
            groups = [(f"n={lengths[i]}", [events[i]]) for i in chosen]
            groups.append((f"batch{args.kernel_batch}", events[:args.kernel_batch]))
            cases = [(label, T.capture_qkv(model, variant, W.host_batches(
                W.make_batches(group, len(group), multiple, None), variant, True)[0], device, [0, 5]))
                for label, group in groups]
            W.cuda_cleanup(device)
            print("== kernel", flush=True)
            with torch.inference_mode():
                result["kernel"] = T.kernel_stage(CONFIGS, cases, device, args.repeats)
            W.atomic_json(result, args.out)
            del cases
            print("== where", flush=True)
            with torch.inference_mode():
                result["where"] = where_stage(model, variant, batches, device, 3)
            W.atomic_json(result, args.out)
        print(f"== model, rest in {precision}", flush=True)
        result["model"][precision] = T.model_stage({n: CONFIGS[n] for n in MODEL_CONFIGS if n in CONFIGS}, model, variant,
                                                   ref_outputs, batches, device, args.model_repeats)
        W.atomic_json(result, args.out)
        del model
        W.cuda_cleanup(device)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
