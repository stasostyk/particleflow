#!/usr/bin/env python3
"""Layer-level FP8 attention diagnosis on REAL MLPF Q/K/V (FA3, Hopper).

Runs the model once per event with the FA3 FP16 backend, captures the FP32
Q/K/V entering every backbone attention layer, and then, per (event, layer):

* error of several FA3 FP8 recipes vs exact FP32 attention (relative L2),
* emulations that isolate each FP8 error source (Q/K, V, P rounding),
* statistics explaining WHY (K/V mean offsets, attention sharpness, P underflow),
* kernel timings (FP16 vs FP8, incl. num_splits) at the real shapes.

All "recipes" are exact transforms of attention in real arithmetic:
  dyn      per-(sequence, head) amax scales for Q, K, V (FA3 paper practice)
  ks       subtract the per-head key mean (softmax is invariant to it)
  vs       subtract the per-head value mean, add it back after (sum(P) == 1)
  had      per-head randomized Hadamard on Q, K, V (incoherent processing)
  splitN   FA3 num_splits=N: shorter low-precision accumulation chains,
           partial outputs combined in FP32
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import attention_backends as ab
from attention_backends import FP8_MAX, _get_kernel, _orthogonal_matrix

FP8 = torch.float8_e4m3fn
P_SCALE = 256.0  # FA3 Max_offset=8: P in (0, 256] before the E4M3 cast


# ----------------------------------------------------------------- references
@torch.no_grad()
def attention_fp32(q, k, v, *, round_qk=None, round_v=None, round_p=False, chunk=1024):
    """Exact FP32 attention for one sequence (L, H, D); optional FP8 emulation."""
    if round_qk is not None:
        q, k = round_qk(q), round_qk(k)
    if round_v is not None:
        v = round_v(v)
    L, H, D = q.shape
    out = torch.empty_like(q)
    scale = D ** -0.5
    for h in range(H):
        kh, vh = k[:, h], v[:, h]
        for s in range(0, L, chunk):
            e = min(s + chunk, L)
            sc = (q[s:e, h] @ kh.T) * scale
            p = torch.exp(sc - sc.amax(1, keepdim=True))
            tot = p.sum(1, keepdim=True)
            if round_p:
                p = (p * P_SCALE).to(FP8).float() / P_SCALE
            out[s:e, h] = (p @ vh) / tot
    return out


def rt(t, scale):  # FP8 round trip with per-head scale (1, H, 1)
    return (t * scale).clamp(-FP8_MAX, FP8_MAX).to(FP8).float() / scale


def head_amax_scale(t):
    return FP8_MAX / t.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def attn_stats(q, k, v, rows=512, seed=0):
    """Why-diagnostics on a random subset of query rows."""
    L, H, D = q.shape
    g = torch.Generator(device=q.device).manual_seed(seed)
    idx = torch.randperm(L, generator=g, device=q.device)[:min(rows, L)]
    out = {}
    km, vm = k.mean(0), v.mean(0)
    kc, vc = k - km, v - vm
    out["k_mean_over_rms_centered"] = (km.norm(dim=-1) / kc.pow(2).sum(-1).mean(0).sqrt()).tolist()
    out["v_mean_over_rms_centered"] = (vm.norm(dim=-1) / vc.pow(2).sum(-1).mean(0).sqrt()).tolist()
    # amax/rms per head: outlier-ness (FP8 per-head scale wastes range when large)
    for n, t in (("q", q), ("k", k), ("v", v)):
        out[f"{n}_amax_over_rms"] = (t.abs().amax(dim=(0, 2)) / t.pow(2).mean(dim=(0, 2)).sqrt()).tolist()
    ent, pmax, sub, zero, srange, qk_bias = [], [], [], [], [], []
    for h in range(H):
        sc = (q[idx, h] @ k[:, h].T) * D ** -0.5
        mx = sc.amax(1, keepdim=True)
        p = torch.exp(sc - mx)
        p = p / p.sum(1, keepdim=True)
        ent.append(float(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum(1)).median()))
        pmax.append(float(p.amax(1).median()))
        ps = torch.exp(sc - mx) * P_SCALE  # what FA3 casts to E4M3
        mass = ps / ps.sum(1, keepdim=True)
        sub.append(float((mass * (ps < 2 ** -6)).sum(1).mean()))   # mass in E4M3 subnormals
        zero.append(float((mass * (ps < 2 ** -10)).sum(1).mean()))  # mass flushed to zero
        srange.append(float((mx.squeeze(1) - sc.mean(1)).median()))
        # size of the softmax-irrelevant term q.mean(k) relative to score spread
        qk_bias.append(float(((q[idx, h] @ km[h]) * D ** -0.5).abs().median() / sc.std(1).median()))
    out.update(eff_keys_median=ent, pmax_median=pmax, p_mass_subnormal=sub, p_mass_flushed=zero,
               score_max_minus_mean=srange, qkmean_over_score_std=qk_bias)
    return out


# ------------------------------------------------------------------- kernels
def fa3(q, k, v, cu, L, descales=None, num_splits=1):
    kernel, _ = _get_kernel("fa3")
    extra = {}
    if descales is not None:
        extra = dict(zip(ab._fp8_descale_names("fa3"), descales))
    return kernel(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=L, max_seqlen_k=L,
                  causal=False, num_splits=num_splits, **extra)


def fp8_recipe(q, k, v, cu, L, *, dyn=True, ks=False, vs=False, had=None, num_splits=1, prep_only=False):
    vmean = None
    if had is not None:
        q, k, v = q @ had, k @ had, v @ had
    if ks:
        k = k - k.mean(0, keepdim=True)
    if vs:
        vmean = v.mean(0, keepdim=True)
        v = v - vmean
    if dyn:
        sq, sk, sv = head_amax_scale(q), head_amax_scale(k), head_amax_scale(v)
        lo = [(t * s).clamp(-FP8_MAX, FP8_MAX).to(FP8).contiguous() for t, s in ((q, sq), (k, sk), (v, sv))]
        desc = [(1.0 / s).view(1, -1).contiguous() for s in (sq, sk, sv)]
    else:
        lo = [t.clamp(-FP8_MAX, FP8_MAX).to(FP8).contiguous() for t in (q, k, v)]
        desc = None
    if prep_only:
        return lo, desc
    o = fa3(*lo, cu, L, desc, num_splits).float()
    if vs:
        o = o + vmean
    if had is not None:
        o = o @ had.T
    return o


def time_ms(fn, reps=20):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts))


def rel(a, ref):
    return float((a.float() - ref).norm() / ref.norm())


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model-kwargs", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--load-events", type=int, default=200)
    ap.add_argument("--real-events", type=int, default=6, help="real events picked at length quantiles")
    ap.add_argument("--synthetic-sizes", type=int, nargs="*", default=[500, 2000, 5000, 10000, 16000, 25000])
    ap.add_argument("--splits", type=int, nargs="*", default=[2, 4, 8])
    ap.add_argument("--real-pool", default=None, help="sample the synthetic sizes from real elements")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from benchmark_variants import get_variant
    from benchmark_worker import build_model, forward, load_config_and_state, load_events

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    settings = dict(model_kwargs=args.model_kwargs, checkpoint=args.checkpoint, pad_bin_size=8,
                    fixed_seq_len=None, dataset=args.dataset, data_dir=args.data_dir,
                    split=args.split, num_events=args.load_events, input_clip=None)
    config, state, multiple = load_config_and_state(settings)
    variant = get_variant("flash_attention_3_fp16")
    model = build_model(config, state, variant, device, partial=True)
    heads, head_dim = None, int(config.model.attention.head_dim)

    events = []
    real = load_events(settings, config.input_dim)
    order = sorted(range(len(real)), key=lambda i: len(real[i]))
    picks = sorted({order[int(round(q * (len(order) - 1)))] for q in np.linspace(0, 1, args.real_events)})
    for i in picks:
        events.append((f"real{i}", real[i]))
    g = torch.Generator().manual_seed(1234)
    if args.real_pool:
        sys.path.append(str(Path(__file__).with_name("input_size")))
        from real_event_sampler import RealEventPool
        pool = RealEventPool(args.real_pool, "cpu")
        for s in args.synthetic_sizes:
            events.append((f"pool{s}", pool.sample(s, g)))
    else:
        for s in args.synthetic_sizes:
            events.append((f"synth{s}", torch.randn((s, config.input_dim), generator=g)))

    captured = []
    original = ab.run_packed_attention

    def capture(backend, dtype, q, k, v, cu_q, cu_k, max_q, max_k, fp8_scales=None, fp8_options=None):
        captured.append((q.detach().clone(), k.detach().clone(), v.detach().clone()))
        return original(backend, dtype, q, k, v, cu_q, cu_k, max_q, max_k, fp8_scales)

    results = []
    for name, ev in events:
        L = len(ev)
        Lp = (L + multiple - 1) // multiple * multiple if multiple else L
        x = torch.zeros((1, Lp, ev.shape[1])); x[0, :L] = ev
        m = torch.zeros((1, Lp), dtype=torch.bool); m[0, :L] = True
        captured.clear()
        ab.run_packed_attention = capture
        with torch.inference_mode():
            forward(model, variant, x.to(device), m.to(device))
        ab.run_packed_attention = original
        cu = torch.tensor([0, L], dtype=torch.int32, device=device)
        for li, (q, k, v) in enumerate(captured):
            q, k, v = q.float(), k.float(), v.float()
            heads = q.shape[1]
            had = _orthogonal_matrix(head_dim, 0).to(device=device, dtype=torch.float32)
            ref = attention_fp32(q, k, v)
            row = dict(event=name, length=L, layer=li, heads=heads, head_dim=head_dim)
            e = {}
            with torch.inference_mode():
                e["fp16"] = rel(fa3(q.half(), k.half(), v.half(), cu, L), ref)
                e["fp16_out_bf16"] = rel(fa3(q.half(), k.half(), v.half(), cu, L).bfloat16(), ref)
                e["fp8_clamp"] = rel(fp8_recipe(q, k, v, cu, L, dyn=False), ref)
                e["fp8_dyn"] = rel(fp8_recipe(q, k, v, cu, L), ref)
                e["fp8_dyn_had"] = rel(fp8_recipe(q, k, v, cu, L, had=had), ref)
                e["fp8_dyn_ks"] = rel(fp8_recipe(q, k, v, cu, L, ks=True), ref)
                e["fp8_dyn_vs"] = rel(fp8_recipe(q, k, v, cu, L, vs=True), ref)
                e["fp8_dyn_ks_vs"] = rel(fp8_recipe(q, k, v, cu, L, ks=True, vs=True), ref)
                e["fp8_dyn_had_ks_vs"] = rel(fp8_recipe(q, k, v, cu, L, ks=True, vs=True, had=had), ref)
                for n in args.splits:
                    e[f"fp8_dyn_split{n}"] = rel(fp8_recipe(q, k, v, cu, L, num_splits=n), ref)
                    e[f"fp8_dyn_ks_vs_split{n}"] = rel(fp8_recipe(q, k, v, cu, L, ks=True, vs=True, num_splits=n), ref)
                # emulations (dyn scales) isolating each error source
                sq, sk, sv = head_amax_scale(q), head_amax_scale(k), head_amax_scale(v)
                rqk = lambda t: rt(t, head_amax_scale(t))
                rv = lambda t: rt(t, head_amax_scale(t))
                e["emu_qk"] = rel(attention_fp32(q, k, v, round_qk=rqk), ref)
                e["emu_v"] = rel(attention_fp32(q, k, v, round_v=rv), ref)
                e["emu_p"] = rel(attention_fp32(q, k, v, round_p=True), ref)
                e["emu_all"] = rel(attention_fp32(q, k, v, round_qk=rqk, round_v=rv, round_p=True), ref)
                kc, vm = k - k.mean(0, keepdim=True), v.mean(0, keepdim=True)
                e["emu_qk_ks"] = rel(attention_fp32(q, kc, v, round_qk=rqk), ref)
                e["emu_p_vs"] = rel(attention_fp32(q, k, v - vm, round_p=True) + vm, ref)
                e["emu_all_ks_vs"] = rel(attention_fp32(q, kc, v - vm, round_qk=rqk, round_v=rv, round_p=True) + vm, ref)
            row["rel_err"] = e
            row["stats"] = attn_stats(q, k, v)
            # timings: kernel only on pre-cast inputs, plus FP8 prep (cast) cost
            t = {}
            h16 = [x.half().contiguous() for x in (q, k, v)]
            t["fp16"] = time_ms(lambda: fa3(*h16, cu, L))
            lo, desc = fp8_recipe(q, k, v, cu, L, prep_only=True)
            t["fp8"] = time_ms(lambda: fa3(*lo, cu, L, desc))
            lo0, _ = fp8_recipe(q, k, v, cu, L, dyn=False, prep_only=True)
            t["fp8_nodescale"] = time_ms(lambda: fa3(*lo0, cu, L))
            for n in args.splits:
                t[f"fp8_split{n}"] = time_ms(lambda: fa3(*lo, cu, L, desc, n))
            t["fp8_prep_dyn_ks_vs"] = time_ms(lambda: fp8_recipe(q, k, v, cu, L, ks=True, vs=True, prep_only=True))
            t["fp16_prep"] = time_ms(lambda: [x.half().contiguous() for x in (q, k, v)])
            row["kernel_ms"] = t
            results.append(row)
            print(json.dumps({"event": name, "L": L, "layer": li,
                              "err": {a: f"{b:.2e}" for a, b in e.items()},
                              "ms": {a: round(b, 3) for a, b in t.items()},
                              "k_mean/rms": [round(x, 2) for x in row["stats"]["k_mean_over_rms_centered"]],
                              "v_mean/rms": [round(x, 2) for x in row["stats"]["v_mean_over_rms_centered"]],
                              "eff_keys": [round(x) for x in row["stats"]["eff_keys_median"]],
                              "p_sub": [round(x, 3) for x in row["stats"]["p_mass_subnormal"]],
                              "p_zero": [round(x, 3) for x in row["stats"]["p_mass_flushed"]],
                              "qkmean/std": [round(x, 2) for x in row["stats"]["qkmean_over_score_std"]]}),
                  flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
