#!/usr/bin/env python3
"""Kernel-level check of FA3 FP8 vs FP16 attention, outside the MLPF model.

For each sequence length L (batch size 1, packed varlen, same call path as the
model via attention_backends.run_packed_attention) this compares, against an
exact FP32 attention reference:

  fa3_fp16   FA3 FP16 kernel
  fa3_fp8    FA3 FP8 kernel (plain clamped cast, like *_fp8_clamp)
  emu_qkv    FP32 attention on Q/K/V rounded to FP8 (input rounding only)
  emu_full   emu_qkv + softmax probabilities P rounded to FP8 after x256,
             normalised with the unrounded FP32 sum (FA3's documented scheme)

How to read it:
  fa3_fp8 ~= emu_full      -> the kernel behaves as designed; the error is
                              inherent to FP8 attention.
  fa3_fp8 >> emu_full      -> integration bug or kernel issue (check whether
                              it depends on L, e.g. L just above a multiple of 128).
  errors flat/shrinking in L, but model MAE grows -> the MODEL amplifies small
                              attention errors for large events (not FP8-specific).

It also times the bare FA3 kernels (pre-cast inputs, median of repeats) to give
the real FP8/FP16 kernel speedup at your shapes.

Example:
    python fp8_kernel_check.py --heads 8 --head-dim 64
Set --heads / --head-dim to the model's config.model.attention values.
"""
from __future__ import annotations

import argparse

import torch

from attention_backends import FP8_MAX, _call_external, run_packed_attention, validate_backend

FP8 = torch.float8_e4m3fn
P_SCALE = 256.0  # FA3's static scale on P before the E4M3 cast


def to_fp8_and_back(t: torch.Tensor) -> torch.Tensor:
    return t.clamp(-FP8_MAX, FP8_MAX).to(FP8).float()


@torch.no_grad()
def attention_fp32(q, k, v, round_inputs: bool, round_p: bool, chunk: int = 2048):
    """Exact (FP32) attention, optionally with FP8-rounded inputs and/or P."""
    if round_inputs:
        q, k, v = (to_fp8_and_back(t) for t in (q, k, v))
    length, heads, dim = q.shape
    out = torch.empty_like(q)
    scale = dim ** -0.5
    for h in range(heads):
        keys, values = k[:, h], v[:, h]
        for start in range(0, length, chunk):
            stop = min(start + chunk, length)
            scores = (q[start:stop, h] @ keys.T) * scale
            probs = torch.exp(scores - scores.amax(dim=1, keepdim=True))
            total = probs.sum(dim=1, keepdim=True)  # unrounded FP32 normaliser
            if round_p:
                probs = (probs * P_SCALE).to(FP8).float() / P_SCALE
            out[start:stop, h] = (probs @ values) / total
    return out


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected).norm() / expected.norm())


def time_kernel(q, k, v, cu, length, repeats: int) -> float:
    for _ in range(3):
        _call_external("fa3", q, k, v, cu, cu, length, length)
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        _call_external("fa3", q, k, v, cu, cu, length, length)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--head-dim", type=int, required=True)
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[128, 129, 1000, 2048, 2049, 5000, 10000, 15000, 20000])
    parser.add_argument("--qk-scale", type=float, nargs="+", default=[1.0, 3.0],
                        help="Multiply Q and K by these factors (larger = sharper attention)")
    parser.add_argument("--repeats", type=int, default=20, help="Timing repeats per kernel")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    validate_backend("fa3", "float16", device, args.head_dim)
    validate_backend("fa3", "float8_e4m3fn", device, args.head_dim)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    print(f"heads={args.heads} head_dim={args.head_dim}  "
          "(relative L2 error vs exact FP32; kernel times in ms)")
    print(f"{'qk':>4} {'L':>6} | {'fa3_fp16':>9} {'fa3_fp8':>9} {'emu_qkv':>9} {'emu_full':>9} "
          f"| {'t_fp16':>7} {'t_fp8':>7} {'speedup':>7}")
    for qk_scale in args.qk_scale:
        for length in args.lengths:
            shape = (length, args.heads, args.head_dim)
            q, k, v = (torch.randn(shape, device=device, generator=generator) for _ in range(3))
            q, k = q * qk_scale, k * qk_scale
            cu = torch.tensor([0, length], dtype=torch.int32, device=device)

            reference = attention_fp32(q, k, v, round_inputs=False, round_p=False)
            emu_qkv = attention_fp32(q, k, v, round_inputs=True, round_p=False)
            emu_full = attention_fp32(q, k, v, round_inputs=True, round_p=True)
            with torch.no_grad():
                fp16 = run_packed_attention("fa3", "float16", q, k, v, cu, cu, length, length)
                fp8 = run_packed_attention("fa3", "float8_e4m3fn", q, k, v, cu, cu, length, length)
            if not (torch.isfinite(fp16).all() and torch.isfinite(fp8).all()):
                print(f"{qk_scale:4.1f} {length:6d} | nonfinite kernel output!")
                continue

            t16 = time_kernel(*(t.half().contiguous() for t in (q, k, v)), cu, length, args.repeats)
            t8 = time_kernel(*(t.clamp(-FP8_MAX, FP8_MAX).to(FP8).contiguous() for t in (q, k, v)),
                             cu, length, args.repeats)
            print(f"{qk_scale:4.1f} {length:6d} | "
                  f"{relative_error(fp16, reference):9.2e} {relative_error(fp8, reference):9.2e} "
                  f"{relative_error(emu_qkv, reference):9.2e} {relative_error(emu_full, reference):9.2e} "
                  f"| {t16:7.3f} {t8:7.3f} {t16 / t8:6.2f}x", flush=True)


if __name__ == "__main__":
    main()