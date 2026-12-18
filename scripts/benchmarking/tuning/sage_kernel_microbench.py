#!/usr/bin/env python3
"""Attention call alone: FlashAttention-2 vs SageAttention2, by head width and event length.

Explains the full-model comparison: SageAttention pads heads narrower than 64 to 64, so the
INT8 gain can only show at head_dim 64 or 128. Reports the wall time of the whole call and, from
the PyTorch profiler, the time of the attention kernel itself and of all other GPU work in the call
(quantization, K smoothing, padding). Inputs are random packed FP16 Q/K/V, as in the backbone.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from attention_backends import _call_external

KERNEL = {"fa2": r"flash|fmha|run_mha", "sa2_fp16pv": r"qk_int\w*_kernel", "sa_varlen": r"_attn_fwd|attn_fwd"}


def gpu_split(fn, backend):
    """(attention kernel, other GPU work) in microseconds per call, and the kernel names."""
    n = 5
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    kernel = other = 0.0
    names = set()
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA or e.name.startswith("mlpf_"):
            continue
        t = e.device_time_total
        if re.search(KERNEL[backend], e.name, re.I):
            kernel += t
            names.add(e.name[:110])
        else:
            other += t
    return kernel / n, other / n, sorted(names)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", type=int, nargs="+", default=[737, 4096, 16384, 28953])
    p.add_argument("--head-dims", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("sage_kernel_microbench.json"))
    a = p.parse_args()
    rows = []
    print(f"{'D':>4} {'tokens':>7} {'backend':>11} {'call ms':>9} {'vs fa2':>7} {'kernel ms':>10} {'other ms':>9}")
    with torch.inference_mode():
        for d in a.head_dims:
            for n in a.lengths:
                torch.manual_seed(0)
                q, k, v = (torch.randn(n, a.heads, d, device="cuda", dtype=torch.float16) for _ in range(3))
                cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
                base = None
                for backend in KERNEL:
                    def call():
                        return _call_external(backend, q, k, v, cu, cu, n, n)
                    for _ in range(5):
                        call()
                    reps = 200 if n < 5000 else 30
                    samples = []
                    for _ in range(5):
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        for _ in range(reps):
                            call()
                        torch.cuda.synchronize()
                        samples.append((time.perf_counter() - t) / reps * 1e3)
                    ms = sorted(samples)[2]
                    base = base or ms
                    kern, other, names = gpu_split(call, backend)
                    rows.append(dict(head_dim=d, tokens=n, backend=backend, call_ms=ms, samples_ms=samples,
                                     kernel_ms=kern / 1e3, other_gpu_ms=other / 1e3, kernels=names))
                    print(f"{d:>4} {n:>7} {backend:>11} {ms:>9.3f} {base / ms:>6.2f}x {kern / 1e3:>10.3f} "
                          f"{other / 1e3:>9.3f}", flush=True)
                    if not names:
                        print("   WARNING: attention kernel not identified in the profile", flush=True)
    for name in sorted({x for r in rows for x in r["kernels"]}):
        print("kernel:", name)
    a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
