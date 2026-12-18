"""SageAttention correctness diagnosis on the allocated GPU (~1-2 min of GPU time).

Run with CUDA_LAUNCH_BLOCKING=1 so a failed launch surfaces at the call:

    srun -p gpu --gpus=1 -C h100 -c 1 --mem=16G -t 0:15:00 \
        sh -c 'CUDA_LAUNCH_BLOCKING=1 PYTHONPATH=$PWD/scripts/benchmarking:$PWD/envs/sage/sm90 \
               envs/ort-gpu/.venv/bin/python scripts/benchmarking/tuning/flatiron/sage_diag.py'

1. Our backends (attention_backends) self-test vs FP32 SDPA at MLPF shapes, for
   every Sage backend this GPU supports (incl. sa_varlen = sageattn_varlen).
2. Every SageAttention2 entry point that can run on this GPU, at head_dim 16
   (zero-padded to 64 by upstream) and 64 (no padding), NHD and HND layouts,
   short and long sequences: cosine similarity vs FP32 SDPA + recorded kernels.
3. SM90 only: replay of upstream's sm90 wrapper with a NaN-prefilled output
   buffer, to see whether qk_int8_sv_f8_attn_kernel writes its output at all.
"""
import os
import traceback
from importlib import metadata

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

import attention_backends as ab
import sageattention as sa

dev = torch.device("cuda:0")
cc = tuple(torch.cuda.get_device_capability(dev))
print(f"GPU {torch.cuda.get_device_name(dev)} SM{cc[0]}{cc[1]} | torch {torch.__version__} "
      f"(CUDA {torch.version.cuda}) | driver API via libcuda | sageattention "
      f"{metadata.version('sageattention')} from {os.path.dirname(sa.__file__)} | "
      f"CUDA_LAUNCH_BLOCKING={os.environ.get('CUDA_LAUNCH_BLOCKING')}")
H = 16
COMMON = r"at::native|nvjet|cublas|gemvx|gemm|Memcpy|Memset"


def kernels(prof):
    import re
    names = {e.name for e in prof.events() if "CUDA" in str(getattr(e, "device_type", "")).upper()}
    return sorted(n[:70] for n in names if not re.search(COMMON, n))


def cosine(a, b):
    return F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


print("\n=== 1. attention_backends.numerical_self_test (H=16, D=16) for every Sage backend on this GPU ===")
for backend in ab.SAGE_BACKENDS:
    if cc not in ab.SAGE_DISPATCH[backend]:
        continue
    for dtype in ("float16", "bfloat16"):
        try:
            print(f"{backend} {dtype}:", ab.validate_backend(backend, dtype, dev, 16)["interface"])
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                r = ab.numerical_self_test(backend, dtype, dev, H, 16)
            print("   PASSED", [(e["length"], round(e["cosine"], 6)) for e in r["events"]],
                  "| attention kernels:", ab.match_external_kernels(backend, kernels(prof))[0])
        except Exception as exc:
            print("   FAILED:", str(exc)[:600])

print("\n=== 2. SageAttention2 entry points vs FP32 SDPA ===")
candidates = [("sageattn (upstream auto-dispatch)", sa.sageattn, {})]
if cc == (9, 0):
    candidates.append(("fp8_cuda_sm90 fp32+fp32 [our sa2 on H100]", sa.sageattn_qk_int8_pv_fp8_cuda_sm90,
                       {"pv_accum_dtype": "fp32+fp32", "qk_quant_gran": "per_thread"}))
if cc >= (8, 9):
    for acc in ("fp32+fp32", "fp32+fp16"):
        candidates.append((f"fp8_cuda (sm89 kernel) {acc}", sa.sageattn_qk_int8_pv_fp8_cuda,
                           {"pv_accum_dtype": acc, "qk_quant_gran": "per_thread"}))
candidates += [
    ("fp16_cuda (sm80 kernel) fp32", sa.sageattn_qk_int8_pv_fp16_cuda,
     {"pv_accum_dtype": "fp32", "qk_quant_gran": "per_thread"}),
    ("fp16_triton", sa.sageattn_qk_int8_pv_fp16_triton, {}),
]
gen = torch.Generator(device=dev).manual_seed(0)
for D in (16, 64):
    for layout in ("NHD", "HND"):
        for n in (7, 300, 4096, 20000):
            shape = (1, n, H, D) if layout == "NHD" else (1, H, n, D)
            q, k, v = (torch.randn(shape, device=dev, generator=gen, dtype=torch.float16) for _ in range(3))
            to_hnd = (lambda t: t.transpose(1, 2)) if layout == "NHD" else (lambda t: t)
            ref = F.scaled_dot_product_attention(*(to_hnd(t).float() for t in (q, k, v)))
            row = []
            for label, fn, kw in candidates:
                try:
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                        out = fn(q, k, v, tensor_layout=layout, is_causal=False, **kw)
                        torch.cuda.synchronize()
                    attn_k = [x for x in kernels(prof) if "attn" in x.lower() or "_fwd" in x.lower()]
                    row.append(f"{label}: cos={cosine(to_hnd(out), ref):.5f} attn_kernels={attn_k}")
                except Exception as exc:
                    row.append(f"{label}: ERROR {type(exc).__name__}: {str(exc)[:150]}")
            print(f"\nD={D} {layout} n={n}:")
            for line in row:
                print("   ", line)

if cc == (9, 0):
    print("\n=== 3. sm90 kernel output-write test (upstream wrapper replay, NaN-prefilled o) ===")
    from sageattention import sm90_compile
    from sageattention.quant import per_channel_fp8
    from sageattention.triton.quant_per_thread import per_thread_int8
    for D, n in ((64, 300), (64, 4096), (128, 4096)):
        try:
            q, k, v = (torch.randn((1, n, H, D), device=dev, generator=gen, dtype=torch.float16) for _ in range(3))
            km = k.mean(dim=1, keepdim=True)
            q8, qs, k8, ks = per_thread_int8(q, k, km, tensor_layout="NHD", BLKQ=64, WARPQ=16, BLKK=128, WARPK=128)
            o = torch.full(q.size(), float("nan"), dtype=q.dtype, device=dev)
            pad = (128 - n % 128) % 128
            vp = torch.cat([v, torch.zeros(1, pad, H, D, dtype=v.dtype, device=dev)], dim=1) if pad else v
            v8, vs, _ = per_channel_fp8(vp, tensor_layout="NHD", smooth_v=False)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                sm90_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(
                    q8, k8, v8, o, qs, ks, vs, 0, 0, 3, D ** -0.5, 0)
                torch.cuda.synchronize()
            ref = F.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
            written = torch.isfinite(o).float().mean().item()
            print(f"D={D} n={n}: fraction of o written={written:.4f} "
                  f"cos={cosine(torch.nan_to_num(o), ref):.5f} kernels={kernels(prof)}")
        except Exception:
            print(f"D={D} n={n}: EXCEPTION\n{traceback.format_exc()}")
