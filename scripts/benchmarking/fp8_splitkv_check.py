#!/usr/bin/env python3
"""Layer-level check of split-KV FP8 + V-centering on real MLPF Q/K/V.

Re-uses fp8_diagnose's capture; sweeps the KV chunk size and V-centering mode,
checks the split-KV path against the unsplit kernel in FP16 (exactness of the
plan/combine, incl. B>1 with unequal lengths), and times the full FP8 path
(cast + kernel + combine) against FP16.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import attention_backends as ab
from fp8_diagnose import attention_fp32, rel, time_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model-kwargs", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--load-events", type=int, default=200)
    ap.add_argument("--real-events", type=int, default=4)
    ap.add_argument("--synthetic-sizes", type=int, nargs="*", default=[2000, 10000, 25000])
    ap.add_argument("--chunks", type=int, nargs="*", default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from benchmark_variants import get_variant
    from benchmark_worker import build_model, forward, load_config_and_state, load_events

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    settings = dict(model_kwargs=args.model_kwargs, checkpoint=args.checkpoint, pad_bin_size=8,
                    fixed_seq_len=None, dataset=args.dataset, data_dir=args.data_dir,
                    split=args.split, num_events=args.load_events, input_clip=None)
    config, state, multiple = load_config_and_state(settings)
    variant = get_variant("flash_attention_3_fp16")
    model = build_model(config, state, variant, device, partial=True)
    real = load_events(settings, config.input_dim)
    order = sorted(range(len(real)), key=lambda i: len(real[i]))
    picks = sorted({order[int(round(q * (len(order) - 1)))] for q in np.linspace(0, 1, args.real_events)})
    events = [(f"real{i}", real[i]) for i in picks]
    g = torch.Generator().manual_seed(1234)
    events += [(f"synth{s}", torch.randn((s, config.input_dim), generator=g)) for s in args.synthetic_sizes]

    captured, original = [], ab.run_packed_attention

    def capture(backend, dtype, q, k, v, cu_q, cu_k, max_q, max_k, fp8_scales=None, fp8_options=None):
        captured.append((q.detach().clone(), k.detach().clone(), v.detach().clone()))
        return original(backend, dtype, q, k, v, cu_q, cu_k, max_q, max_k)

    # ---- exactness of split plan/combine in FP16, B=3 with unequal lengths
    torch.manual_seed(0)
    lens = [3000, 777, 5000]
    T = sum(lens)
    cu = torch.tensor(np.cumsum([0] + lens), dtype=torch.int32, device=device)
    q, k, v = (torch.randn(T, 16, 16, device=device) for _ in range(3))
    ref16 = ab._call_external("fa3", q.half(), k.half(), v.half(), cu, cu, max(lens), max(lens)).float()
    for chunk in (256, 1000, 2048):
        sp = ab._call_external_split_kv("fa3", q.half(), k.half(), v.half(), cu, max(lens), chunk).float()
        print(f"[exactness fp16] chunk={chunk}: rel diff split vs unsplit = {rel(sp, ref16):.2e}, "
              f"finite={bool(torch.isfinite(sp).all())}", flush=True)
    exact32 = torch.cat([attention_fp32(q[a:b], k[a:b], v[a:b]) for a, b in zip(cu[:-1].tolist(), cu[1:].tolist())])
    print(f"[exactness fp16] unsplit fp16 vs fp32 = {rel(ref16, exact32):.2e}", flush=True)
    sp8 = ab.run_packed_attention("fa3", "float8_e4m3fn", q, k, v, cu, cu, max(lens), max(lens),
                                  fp8_options={"kv_chunk": 1024, "v_center": "dynamic"})
    print(f"[B=3 fp8 split1024+dyn] vs fp32 = {rel(sp8, exact32):.2e}", flush=True)

    rows = []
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
            ref = attention_fp32(q, k, v)
            run = lambda dt, **o: ab.run_packed_attention("fa3", dt, q, k, v, cu, cu, L, L, fp8_options=o)
            e, t = {}, {}
            with torch.inference_mode():
                e["fp16"] = rel(run("float16"), ref)
                t["fp16"] = time_ms(lambda: run("float16"))
                for vc in ("none", "dynamic"):
                    e[f"fp8_v{vc}"] = rel(run("float8_e4m3fn", v_center=vc), ref)
                    t[f"fp8_v{vc}"] = time_ms(lambda: run("float8_e4m3fn", v_center=vc))
                    for c in args.chunks:
                        e[f"fp8_v{vc}_c{c}"] = rel(run("float8_e4m3fn", v_center=vc, kv_chunk=c), ref)
                        t[f"fp8_v{vc}_c{c}"] = time_ms(lambda: run("float8_e4m3fn", v_center=vc, kv_chunk=c))
            rows.append(dict(event=name, length=L, layer=li, rel_err=e, ms=t))
            print(json.dumps({"event": name, "L": L, "layer": li,
                              "err": {a: f"{b:.2e}" for a, b in e.items()},
                              "ms": {a: round(b, 3) for a, b in t.items()}}), flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
