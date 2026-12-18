#!/usr/bin/env python3
"""Compare SageAttention kernel choices for one MLPF model on the current GPU.

Needs the head_dim-32 build (tuning/flatiron/install_sage_d32.sh) on PYTHONPATH. In that
build core.NATIVE_HEAD_DIM_32 switches, at run time and in the same binary, between
upstream behaviour (head_dim 32 zero-padded to 64) and native 32-dim kernels.

1. identity : native-32 vs padded-64 output on random inputs, incl. block edges.
2. kernel   : real FP32 Q/K/V captured from the model's backbone layers. Attention
              call time (what the model pays, incl. quantization and the per-event
              loop), error vs FP32 SDPA, and time per CUDA kernel.
3. model    : full forward incl. host->GPU copy (the worker's "e2e" timing), and
              model outputs vs the FP32 reference.
Configurations are interleaved within each repeat so drift hits all of them alike.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

import attention_backends as AB
import benchmark_worker as W
from benchmark_variants import get_variant

SA80, SA89, SA90 = ("sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp8_cuda",
                    "sageattn_qk_int8_pv_fp8_cuda_sm90")


def sage(fn, native, gran="per_thread", accum="fp32", **kw):
    return {"fn": fn, "native32": native,
            "kwargs": {"qk_quant_gran": gran, "pv_accum_dtype": accum, **kw}}


def configurations(sm: int) -> dict[str, dict]:
    """First two entries: FA2 baseline, and what the benchmark used so far."""
    common = {"varlen_pad64": {"fn": "varlen", "native32": False},
              "varlen_d32": {"fn": "varlen", "native32": True}}
    if sm == 80:
        return {"fa2": {"fn": "fa2"},
                "sa2_pad64": sage(SA80, False),
                "sa2_pad64_accum16+32": sage(SA80, False, accum="fp16+fp32"),
                "sa2_pad64_accum16": sage(SA80, False, accum="fp16"),
                "sa2_d32": sage(SA80, True),
                "sa2_d32_accum16+32": sage(SA80, True, accum="fp16+fp32"),
                "sa2_d32_accum16": sage(SA80, True, accum="fp16"),
                "sa2_d32_accum16_smoothv": sage(SA80, True, accum="fp16", smooth_v=True),
                "sa2_d32_perwarp": sage(SA80, True, gran="per_warp"),
                "sa2_d32_nosmoothk": sage(SA80, True, smooth_k=False),
                **common}
    if sm == 90:
        return {"fa2": {"fn": "fa2"},
                "sa2_pad64": sage(SA90, False, accum="fp32+fp32"),
                "sa2_d32": sage(SA90, True, accum="fp32+fp32"),
                "sa2_d32_perwarp": sage(SA90, True, gran="per_warp", accum="fp32+fp32"),
                "sa2_d32_nosmoothk": sage(SA90, True, accum="fp32+fp32", smooth_k=False),
                # Kernels written for other GPUs, run on Hopper for comparison.
                "sa2pp_sm89_pad64": sage(SA89, False, accum="fp32+fp16"),
                "sa2pp_sm89_d32": sage(SA89, True, accum="fp32+fp16"),
                "sa2_sm80_d32": sage(SA80, True),
                **common}
    raise SystemExit(f"No configurations for SM{sm}")


def call(cfg, q, k, v, cu, max_len):
    """One attention call on packed FP16 (tokens, heads, dim), as _call_sage does."""
    if cfg["fn"] == "fa2":
        return AB._get_kernel("fa2")[0](q, k, v, cu, cu, max_len, max_len,
                                        dropout_p=0.0, causal=False)
    import sageattention
    from sageattention import core
    core.NATIVE_HEAD_DIM_32 = cfg["native32"]
    scale = q.shape[-1] ** -0.5
    if cfg["fn"] == "varlen":
        return sageattention.sageattn_varlen(q, AB._smooth_k_per_event(k, cu), v, cu, cu,
                                             max_len, max_len, is_causal=False,
                                             sm_scale=scale, smooth_k=False)
    fn = getattr(sageattention, cfg["fn"])
    offsets = AB._host_offsets(cu)
    outputs = []
    for s, e in zip(offsets[:-1], offsets[1:]):
        if e - s <= 1:
            outputs.append(v[s:e])
            continue
        qe, ke, ve = (t[s:e].unsqueeze(0) for t in (q, k, v))
        if cfg["fn"] == SA80 and e - s < AB.SM80_CUDA_MIN_TOKENS:
            out = sageattention.sageattn_qk_int8_pv_fp16_triton(
                qe, ke, ve, tensor_layout="NHD", is_causal=False, sm_scale=scale)
        else:
            out = fn(qe, ke, ve, tensor_layout="NHD", is_causal=False, sm_scale=scale,
                     **cfg["kwargs"])
        outputs.append(out[0])
    return torch.cat(outputs)


def reference(q, k, v, cu):
    """FP32 SDPA per event (memory-efficient kernel: no N x N matrix in memory)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    offsets, outputs = AB._host_offsets(cu), []
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for s, e in zip(offsets[:-1], offsets[1:]):
            qe, ke, ve = (t[s:e].float().transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            outputs.append(F.scaled_dot_product_attention(qe, ke, ve)[0].transpose(0, 1))
    return torch.cat(outputs)


def error(out, ref):
    out, ref = out.double(), ref.double()
    finite = bool(torch.isfinite(out).all())
    return {"finite": finite,
            "rel_l2": ((out - ref).norm() / ref.norm()).item() if finite else None,
            "max_abs": (out - ref).abs().max().item() if finite else None}


def stats(ms):
    ordered = sorted(ms)
    return {"median_ms": statistics.median(ordered), "min_ms": ordered[0], "max_ms": ordered[-1],
            "n": len(ordered)}


def identity_check(configs, device, heads, dim):
    """native32 vs pad64 for every recipe that has both."""
    generator = torch.Generator(device=device).manual_seed(7)
    rows = []
    for n in (2, 63, 64, 65, 127, 128, 129, 300, 2049, 20000):
        q, k, v = (torch.randn((n, heads, dim), device=device, generator=generator).half()
                   for _ in range(3))
        cu = torch.tensor([0, n], dtype=torch.int32, device=device)
        ref = reference(q, k, v, cu)
        for name, cfg in configs.items():
            if not cfg.get("native32"):
                continue
            row = {"n": n, "config": name}
            native = call(cfg, q, k, v, cu, n).float()
            padded = call({**cfg, "native32": False}, q, k, v, cu, n).float()
            row["native_vs_fp32"], row["padded_vs_fp32"] = error(native, ref), error(padded, ref)
            row["max_native_minus_padded"] = ((native - padded).abs().max().item()
                                              if row["native_vs_fp32"]["finite"]
                                              and row["padded_vs_fp32"]["finite"] else None)
            rows.append(row)
            print(f"  n={n:6d} {name:26s} rel_l2 native={row['native_vs_fp32']['rel_l2']} "
                  f"padded={row['padded_vs_fp32']['rel_l2']} "
                  f"max|diff|={row['max_native_minus_padded']}", flush=True)
    return rows


def probe(configs, heads, dim):
    """Run identity_check for each native-32 configuration in its own process.

    An invalid kernel can corrupt the CUDA context, which cannot be recovered
    in-process. A configuration that crashes is reported and dropped.
    """
    rows, usable = [], dict(configs)
    for name in [n for n, c in configs.items() if c.get("native32")]:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "probe.json"
            run = subprocess.run([sys.executable, __file__, "--probe", name, "--heads", str(heads),
                                  "--head-dim", str(dim), "--out", str(out)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(run.stdout, end="", flush=True)
            if run.returncode == 0 and out.is_file():
                rows += json.loads(out.read_text())["identity"]
            else:
                rows.append({"config": name, "crashed": run.stdout[-1500:]})
                del usable[name]
                print(f"  {name}: CRASHED, dropped from the later stages", flush=True)
    return rows, usable


def capture_qkv(model, variant, batch, device, layers):
    """FP32 Q/K/V of the chosen backbone layers on one real batch (kept on the CPU)."""
    captured, original, index = [], AB.run_packed_attention, [0]

    def spy(backend, dtype, q, k, v, cu_q, cu_k, max_q, max_k):
        if index[0] in layers:
            captured.append((index[0], q.cpu(), k.cpu(), v.cpu(), cu_q.cpu(), max_q))
        index[0] += 1
        return original(backend, dtype, q, k, v, cu_q, cu_k, max_q, max_k)

    AB.run_packed_attention = spy
    try:
        with torch.inference_mode():
            W.forward(model, variant, *W.to_gpu(batch, device, True))
    finally:
        AB.run_packed_attention = original
    return captured


def kernel_breakdown(cfg, args):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        call(cfg, *args)
        torch.cuda.synchronize()
    totals = defaultdict(lambda: [0.0, 0])
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            totals[e.name][0] += e.device_time / 1000
            totals[e.name][1] += 1
    top = sorted(totals.items(), key=lambda kv: -kv[1][0])[:8]
    return [{"kernel": k[:140], "ms": ms, "calls": n} for k, (ms, n) in top]


def kernel_stage(configs, cases, device, repeats):
    rows = []
    for label, captured in cases:
        for layer, q, k, v, cu, max_len in captured:
            q32, k32, v32, cu = (t.to(device) for t in (q, k, v, cu))
            q16, k16, v16 = (t.half().contiguous() for t in (q32, k32, v32))
            ref = reference(q32, k32, v32, cu)
            args = (q16, k16, v16, cu, max_len)
            times, info = defaultdict(list), {}
            for name, cfg in list(configs.items()):
                call(cfg, *args)
                info[name] = error(call(cfg, *args).float(), ref)
            for _ in range(repeats):
                for name, cfg in configs.items():
                    torch.cuda.synchronize()
                    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    begin.record()
                    call(cfg, *args)
                    end.record()
                    end.synchronize()
                    times[name].append(begin.elapsed_time(end))
            for name, cfg in configs.items():
                row = {"case": label, "layer": layer, "events": len(cu) - 1,
                       "tokens": int(q.shape[0]), "max_len": int(max_len), "config": name,
                       **stats(times[name]), **info[name]}
                row["speedup_vs_fa2"] = (statistics.median(times["fa2"]) / row["median_ms"])
                if layer == captured[0][0]:
                    row["kernels"] = kernel_breakdown(cfg, args)
                rows.append(row)
                print(f"  {label:18s} L{layer} {name:26s} {row['median_ms']:9.3f} ms "
                      f"x{row['speedup_vs_fa2']:.3f} vs fa2  rel_l2={row['rel_l2']} "
                      f"finite={row['finite']}", flush=True)
            del q32, k32, v32, q16, k16, v16, ref, args
            torch.cuda.empty_cache()
    return rows


def output_agreement(got, ref, mask):
    """Class agreement and regression error vs FP32. SET models: every slot counts."""
    out = {}
    for head, i in W.HEADS.items():
        g, r = got[i].float().cpu(), ref[i]
        if not W.SET_OUTPUT:
            g, r = g[mask], r[mask]
        out[f"{head}_mae"] = (g - r).abs().mean().item()
        if head == "id":
            out["class_agreement"] = (g.argmax(-1) == r.argmax(-1)).float().mean().item()
    return out


def model_stage(configs, model, variant, ref_outputs, batches_by_size, device, repeats):
    rows, current = [], {}
    original = AB._call_external
    AB._call_external = lambda backend, q, k, v, cu_q, cu_k, max_q, max_k: call(
        current["cfg"], q, k, v, cu_q, max_q)
    try:
        with torch.inference_mode():
            for size, batches in batches_by_size.items():
                events = sum(len(b[2]) for b in batches)
                times, agree, memory, failed = defaultdict(list), {}, {}, {}
                for name, cfg in configs.items():
                    current["cfg"] = cfg
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    try:
                        for b in batches:  # warmup pass over every shape
                            W.time_batch(model, variant, b, "e2e", device, True)
                        if size in ref_outputs:
                            per_batch = []
                            for b, ref in zip(batches, ref_outputs[size]):
                                got = W.forward(model, variant, *W.to_gpu(b, device, True))
                                per_batch.append(output_agreement(got, ref, b[1]))
                            agree[name] = {key: statistics.fmean(p[key] for p in per_batch)
                                           for key in per_batch[0]}
                    except (RuntimeError, ValueError) as exc:
                        failed[name] = f"{type(exc).__name__}: {exc}"[:400]
                        print(f"  B={size} {name}: FAILED {failed[name]}", flush=True)
                    memory[name] = torch.cuda.max_memory_allocated(device) / 2**20
                for _ in range(repeats):
                    for name, cfg in configs.items():
                        if name in failed:
                            continue
                        current["cfg"] = cfg
                        times[name].append(sum(W.time_batch(model, variant, b, "e2e", device, True)
                                               for b in batches))
                for name in configs:
                    if name in failed:
                        rows.append({"batch_size": size, "config": name, "failed": failed[name]})
                        continue
                    rates = sorted(1000 * events / t for t in times[name])
                    row = {"batch_size": size, "config": name, "events": events,
                           "events_per_s": statistics.median(rates), "min": rates[0],
                           "max": rates[-1], "peak_mib": memory[name],
                           "vs_fp32": agree.get(name)}
                    row["speedup_vs_fa2"] = statistics.median(times["fa2"]) / statistics.median(times[name])
                    rows.append(row)
                    print(f"  B={size:3d} {name:26s} {row['events_per_s']:9.3f} ev/s "
                          f"[{rates[0]:.3f}, {rates[-1]:.3f}] x{row['speedup_vs_fa2']:.3f} "
                          f"{row['vs_fp32']}", flush=True)
    finally:
        AB._call_external = original
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--model-kwargs")
    p.add_argument("--data-dir")
    p.add_argument("--probe", help="Internal: identity check of one configuration, then exit")
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--head-dim", type=int, default=32)
    p.add_argument("--dataset", default="colliderml_ttbar_full/1:1.0.0")
    p.add_argument("--split", default="test")
    p.add_argument("--num-events", type=int, default=32)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    p.add_argument("--kernel-lengths", type=int, nargs="+", default=[5000, 15000, 30000, 50000, 80000],
                   help="Capture single events with the closest available lengths")
    p.add_argument("--kernel-batch", type=int, default=8, help="Also capture one packed batch")
    p.add_argument("--layers", type=int, nargs="+", default=[0, 5])
    p.add_argument("--kernel-repeats", type=int, default=15)
    p.add_argument("--model-repeats", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda:0")
    sm = int("".join(map(str, torch.cuda.get_device_capability(device))))
    from sageattention import core
    if not hasattr(core, "NATIVE_HEAD_DIM_32"):
        raise SystemExit(f"{core.__file__} is not the head_dim-32 build (tuning/flatiron/install_sage_d32.sh)")
    configs = configurations(sm)
    if args.probe:
        with torch.inference_mode():
            rows = identity_check({args.probe: configs[args.probe]}, device, args.heads, args.head_dim)
        W.atomic_json({"identity": rows}, args.out)
        return
    if not (args.checkpoint and args.model_kwargs and args.data_dir):
        p.error("--checkpoint, --model-kwargs and --data-dir are required")
    settings = {"checkpoint": args.checkpoint, "model_kwargs": args.model_kwargs,
                "pad_bin_size": 8, "fixed_seq_len": None, "dataset": args.dataset,
                "data_dir": args.data_dir, "split": args.split, "num_events": args.num_events,
                "input_clip": None}
    torch.backends.cuda.matmul.allow_tf32 = False
    config, state, multiple = W.load_config_and_state(settings)
    attn = config.model.attention
    events = W.load_events(settings, config.input_dim, config)
    lengths = [len(e) for e in events]
    result = {"gpu": torch.cuda.get_device_name(device), "sm": sm, "torch": torch.__version__,
              "sage_module": core.__file__, "settings": settings,
              "heads": attn.num_heads, "head_dim": attn.head_dim, "event_lengths": lengths,
              "configs": configs}
    print(f"{result['gpu']} SM{sm} heads={attn.num_heads} head_dim={attn.head_dim} "
          f"lengths {min(lengths)}..{max(lengths)}", flush=True)

    def save():
        W.atomic_json(result, args.out)  # after every stage: a timeout keeps earlier stages

    print("== identity", flush=True)
    result["identity"], configs = probe(configs, attn.num_heads, attn.head_dim)
    save()

    reference_variant, variant = get_variant("fp32_efficient"), get_variant("flash_attention_2_fp16")
    batches = {b: W.host_batches(W.make_batches(events, b, multiple, None), variant, True)
               for b in args.batch_sizes}
    # FP32 outputs for the largest batch size only (dense padded SDPA is slow).
    largest = max(args.batch_sizes)
    model = W.build_model(config, state, reference_variant, device, True)
    with torch.inference_mode():
        ref_outputs = {largest: [tuple(t.float().cpu() if isinstance(t, torch.Tensor) else t
                                       for t in W.forward(model, reference_variant, *W.to_gpu(b, device, True)))
                                 for b in batches[largest]]}
    del model
    W.cuda_cleanup(device)

    model = W.build_model(config, state, variant, device, True)
    chosen = list(dict.fromkeys(min(range(len(events)), key=lambda i: abs(lengths[i] - t))
                                for t in args.kernel_lengths))
    singles = W.host_batches(W.make_batches([events[i] for i in chosen], 1, multiple, None), variant, True)
    packed = W.host_batches(W.make_batches(events[:args.kernel_batch], args.kernel_batch, multiple, None),
                            variant, True)
    cases = [(f"n={lengths[i]}", capture_qkv(model, variant, b, device, args.layers))
             for i, b in zip(chosen, singles)]
    cases.append((f"batch{args.kernel_batch}", capture_qkv(model, variant, packed[0], device, args.layers)))
    W.cuda_cleanup(device)

    print("== kernel", flush=True)
    with torch.inference_mode():
        result["kernel"] = kernel_stage(configs, cases, device, args.kernel_repeats)
    save()
    del cases
    print("== model", flush=True)
    result["model"] = model_stage(configs, model, variant, ref_outputs, batches, device, args.model_repeats)
    save()
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
