"""Strict external, packed-variable-length attention inference dispatch.

The MLPF backbone makes FP32 projections and calls ``run_packed_attention``;
only the Q/K/V kernel inputs are converted to FP16/BF16/FP8 (FP8: FA3 only,
optionally with static calibrated scales and a folded Hadamard rotation). These functions do
not own any parameters, modify checkpoints, or implement fallback attention.

FlashAttention (Dao-AILab/flash-attention, checked 2026-11-11), native varlen:
* fa2: flash_attn.flash_attn_varlen_func, SM80 / SM90.
* fa3: flash_attn_3.flash_attn_interface.flash_attn_varlen_func, SM90.
* fa4: flash_attn.cute.flash_attn_varlen_func, SM100 (CuTeDSL).

SageAttention (thu-ml/SageAttention, checked 2026-12-11), quantized attention:
SageAttention2 has one variant per PV precision (INT8 per-thread QK^T in both):
* sa2_fp16pv: ``sageattention`` >= 2.0. FP16 PV, FP32 accumulation, for Ampere:
         SM80/SM86   -> sageattn_qk_int8_pv_fp16_cuda
* sa2_fp8pv:  ``sageattention`` >= 2.0. FP8 (e4m3) PV, "fp32+fp32" accumulation:
         SM90        -> sageattn_qk_int8_pv_fp8_cuda_sm90 (Hopper wgmma/TMA; requires
                        the patched sm90_compile.py, see flatiron/patch_sage_sm90.py)
         SM89/SM120  -> sageattn_qk_int8_pv_fp8_cuda
* sa_varlen: ``sageattention`` >= 2.0. sageattn_varlen: Triton, NATIVE packed
         varlen (cu_seqlens), per-block INT8 QK^T (SageAttention1 granularity:
         128-token Q / 64-token K blocks) and FP16 PV. One call per layer for
         the whole batch. Upstream smooth_k (one K mean over ALL events) is
         disabled: it couples the INT8 scales of different events. K is
         smoothed per event here instead (exact; same as the dense calls). SM80+.
* sa2pp: ``sageattention`` >= 2.2.0. SageAttention2++ = FP8 PV with FP16 MMA
         accumulation (pv_accum_dtype="fp32+fp16"), sageattn_qk_int8_pv_fp8_cuda,
         SM89 / SM120 / SM121 only (the Hopper sm90 kernel has no fp16 accum).
* sa3:   ``sageattn3`` (build from sageattention3_blackwell/), FP4 microscaling,
         sageattn3.sageattn3_blackwell, SM100 / SM120 / SM121.

SageAttention's CUDA kernels (sa2_*, sa2pp, sa3) have neither cu_seqlens nor
attention masks; zero-padding without a mask would let padded keys enter the
softmax. So these backends take the same packed (total_tokens, H, D) input and call
the dense kernel ONCE PER EVENT on its exact [cu[b], cu[b+1]) slice: no padding
and no cross-event mixing. This needs host-side event offsets, which are cached
per cu_seqlens tensor (one D2H sync per packing, shared by every layer). The
B kernel launches per layer are part of the measured Sage cost.

The external kernel call is deliberately a torch.compile graph break. Other
parts of the model can be compiled; kernel implementation and dtype cannot
silently change under torch.compile. See worker profiler checks.
"""

from __future__ import annotations

from functools import lru_cache
import importlib
import inspect
from importlib import metadata

import torch


# backend -> (distribution, module, *supported compute capabilities)
BACKENDS = {
    # flash-attn 2.8.3 ships SM80, SM90, SM100 and SM120 code; SM86 and SM89 run the SM80 code.
    "fa2": ("flash-attn", "flash_attn", (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)),
    "fa3": ("flash-attn-3", "flash_attn_3.flash_attn_interface", (9, 0)),
    "fa4": ("flash-attn-4", "flash_attn.cute", (10, 0)),
    "sa2_fp16pv": ("sageattention", "sageattention", (8, 0), (8, 6)),
    "sa2_fp8pv": ("sageattention", "sageattention", (8, 9), (9, 0), (12, 0)),
    "sa_varlen": ("sageattention", "sageattention", (8, 0), (8, 6), (8, 9), (9, 0), (12, 0)),
    "sa2pp": ("sageattention", "sageattention", (8, 9), (12, 0), (12, 1)),
    "sa3": ("sageattn3", "sageattn3", (10, 0), (12, 0), (12, 1)),
}
FLASH_BACKENDS = ("fa2", "fa3", "fa4")
SAGE_BACKENDS = ("sa2_fp16pv", "sa2_fp8pv", "sa2pp", "sa3", "sa_varlen")
# Sage backends with a native packed-varlen (cu_seqlens) API: one call per layer.
SAGE_NATIVE_VARLEN = ("sa_varlen",)
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float8_e4m3fn": torch.float8_e4m3fn}
FP8_DTYPE = "float8_e4m3fn"
FP8_MAX = 448.0  # Largest finite float8_e4m3fn value
FP8_BACKENDS = ("fa3",)  # Only FA3 is wired up with FP8 descale factors here
# Keyword names FA3 builds have used for the FP8 descale factors (q, k, v).
FP8_DESCALE_NAMES = (("q_descale", "k_descale", "v_descale"),
                     ("descale_q", "descale_k", "descale_v"))

# Sage: compute capability -> (function name, fixed keyword arguments).
# Keyword arguments mirror upstream's own per-arch choices in sageattn(),
# except that sa2_fp8pv pins the original SageAttention2 "fp32+fp32" FP8
# accumulation where upstream's auto-dispatch now selects the 2++ "fp32+fp16" path.
SAGE_DISPATCH = {
    "sa2_fp16pv": {
        cc: ("sageattn_qk_int8_pv_fp16_cuda",
             {"qk_quant_gran": "per_thread", "pv_accum_dtype": "fp32"})
        for cc in ((8, 0), (8, 6))
    },
    "sa2_fp8pv": {
        (8, 9): ("sageattn_qk_int8_pv_fp8_cuda",
                 {"qk_quant_gran": "per_thread", "pv_accum_dtype": "fp32+fp32"}),
        # Hopper-optimized wgmma/TMA kernel. Needs the sm90_compile.py fix
        # (flatiron/patch_sage_sm90.py); _check_sage_sm90_wrapper enforces it.
        (9, 0): ("sageattn_qk_int8_pv_fp8_cuda_sm90",
                 {"qk_quant_gran": "per_thread", "pv_accum_dtype": "fp32+fp32"}),
        (12, 0): ("sageattn_qk_int8_pv_fp8_cuda",
                  {"qk_quant_gran": "per_warp", "pv_accum_dtype": "fp32+fp32"}),
    },
    "sa2pp": {
        (8, 9): ("sageattn_qk_int8_pv_fp8_cuda",
                 {"qk_quant_gran": "per_thread", "pv_accum_dtype": "fp32+fp16"}),
        (12, 0): ("sageattn_qk_int8_pv_fp8_cuda",
                  {"qk_quant_gran": "per_warp", "pv_accum_dtype": "fp32+fp16"}),
        (12, 1): ("sageattn_qk_int8_pv_fp8_cuda",
                  {"qk_quant_gran": "per_warp", "pv_accum_dtype": "fp32+fp16"}),
    },
    "sa3": {cc: ("sageattn3_blackwell", {}) for cc in ((10, 0), (12, 0), (12, 1))},
    "sa_varlen": {cc: ("sageattn_varlen", {})
                  for cc in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))},
}
SAGE_MIN_VERSION = {"sa2_fp16pv": (2, 0, 0), "sa2_fp8pv": (2, 0, 0), "sa2pp": (2, 2, 0),
                    "sa3": (1, 0, 0), "sa_varlen": (2, 0, 0)}

# Published CUDA toolkit minimums, per backend and (optionally) per arch.
_CUDA_MIN = {
    "fa2": {None: (12, 0)}, "fa3": {None: (12, 3)}, "fa4": {None: (12, 8)},
    "sa2_fp16pv": {None: (12, 0)},
    "sa2_fp8pv": {(8, 9): (12, 4), (9, 0): (12, 3), (12, 0): (12, 8)},
    "sa_varlen": {None: (12, 0)},
    "sa2pp": {None: (12, 8)},
    "sa3": {None: (12, 8)},
}

# Regex for the launched CUDA attention kernel in profiler traces (worker and
# physics checks). Sage kernels are named qk_int*_sv_f{8,16}_attn_kernel (SA2),
# _attn_fwd (Triton, sa_varlen), or come from the CUTLASS/flash-derived FP4 kernel (SA3).
_FLASH_KERNEL_RX = r"flash|fmha|cute|cutlass.*attn|attention.*fwd"
_SAGE_KERNEL_RX = r"qk_int|sv_f8|sv_f16|attn_kernel|_attn_fwd|fp4|flash|fmha|cutlass.*attn|attention.*fwd"
PYTORCH_SDPA_RX = r"scaled_dot_product_flash_attention|efficient_attention_forward"
# SageAttention's own quantize / smoothing / layout kernels, launched by the
# library around its attention kernel. Looser fallback evidence for the Sage
# backends when the profiler does not record the attention kernel itself
# (seen on H100 for the TMA/wgmma qk_int8_sv_f8_attn_kernel).
_SAGE_LIBRARY_RX = (r"quant_\w*int8|quant_\w*fp8|MeanScale|TransposePadPermute|"
                    r"sub_mean|fp4quant|scale_and_quant|group_mean|qattn|sageattn")
# PyTorch / cuBLAS kernel names, filtered out of diagnostic messages.
COMMON_KERNEL_RX = r"at::native|nvjet|cublas|gemvx|gemm|Memcpy|Memset"
# Profiled forwards to try before declaring that the kernel did not run:
# CUPTI occasionally drops kernel activity records.
KERNEL_CHECK_ATTEMPTS = 3


def kernel_regex(backend: str) -> str:
    return _SAGE_KERNEL_RX if backend in SAGE_BACKENDS else _FLASH_KERNEL_RX


def match_external_kernels(backend: str, cuda_names) -> tuple[list[str], list[str]]:
    """(attention kernels, library helper kernels) among recorded CUDA names."""
    import re
    attention = [n for n in cuda_names if re.search(kernel_regex(backend), n, re.I)]
    library = ([n for n in cuda_names if re.search(_SAGE_LIBRARY_RX, n, re.I)]
               if backend in SAGE_BACKENDS else [])
    return attention, library


def profiler_scope(backend: str) -> str:
    """record_function name emitted around the external call (see variants' expected_ops)."""
    if backend in SAGE_BACKENDS and backend not in SAGE_NATIVE_VARLEN:
        return f"mlpf_external_{backend}_per_event"
    return f"mlpf_external_{backend}_native_varlen"


def _parse_version(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("+")[0].split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _distribution_version(backend: str) -> str:
    distribution = BACKENDS[backend][0]
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError as exc:
        raise ImportError(
            f"{backend} requires the officially installed {distribution} distribution "
            "(install its CUDA build; no fallback is permitted)"
        ) from exc


@lru_cache(maxsize=None)
def _get_kernel(backend: str):
    if backend not in FLASH_BACKENDS:
        raise ValueError(f"Unknown external FlashAttention backend {backend!r}")
    distribution, module, *_ = BACKENDS[backend]
    version = _distribution_version(backend)
    try:
        loaded = importlib.import_module(module)
        kernel = getattr(loaded, "flash_attn_varlen_func")
    except (ImportError, OSError, AttributeError) as exc:
        raise ImportError(
            f"{backend} ({distribution} {version}) must provide "
            f"{module}.flash_attn_varlen_func with native packed varlen support: {exc}"
        ) from exc
    if not callable(kernel):
        raise TypeError(f"{module}.flash_attn_varlen_func is not callable")
    return kernel, version


def _check_sage_sm90_wrapper():
    """Refuse SageAttention 2.2.0's unpatched sm90 wrapper.

    There the register_fake stub shares the custom op's Python name, so
    sageattn_qk_int8_pv_fp8_cuda_sm90 calls the shape-only fake: the Hopper
    kernel never launches and the output stays uninitialized, with no error.
    """
    from torch._library.custom_ops import CustomOpDef
    sm90 = importlib.import_module("sageattention.sm90_compile")
    for op in ("qk_int8_sv_f8_accum_f32_attn_inst_buf",
               "qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf"):
        if not isinstance(getattr(sm90, op, None), CustomOpDef):
            raise ImportError(
                f"sageattention.sm90_compile.{op} is not the registered custom op "
                f"(got {getattr(sm90, op, None)!r}): this is SageAttention 2.2.0's fake-op name "
                f"collision, so the Hopper kernel would never run. Fix with: python "
                f"scripts/benchmarking/flatiron/patch_sage_sm90.py {sm90.__file__}")


@lru_cache(maxsize=None)
def _get_sage_kernel(backend: str, cc: tuple[int, int]):
    """Resolve the exact SageAttention function for (backend, compute capability)."""
    if backend not in SAGE_BACKENDS:
        raise ValueError(f"Unknown SageAttention backend {backend!r}")
    if cc not in SAGE_DISPATCH[backend]:
        raise RuntimeError(f"{backend} has no kernel for SM{cc[0]}{cc[1]}")
    distribution, module, *_ = BACKENDS[backend]
    version = _distribution_version(backend)
    if _parse_version(version) < SAGE_MIN_VERSION[backend]:
        raise ImportError(
            f"{backend} requires {distribution} >= "
            f"{'.'.join(map(str, SAGE_MIN_VERSION[backend]))}, found {version}")
    name, kwargs = SAGE_DISPATCH[backend][cc]
    try:
        loaded = importlib.import_module(module)
        kernel = getattr(loaded, name)
        if name.endswith("_sm90"):
            _check_sage_sm90_wrapper()
    except (ImportError, OSError, AttributeError) as exc:
        raise ImportError(
            f"{backend} ({distribution} {version}) must provide {module}.{name} "
            f"(was its CUDA extension built for SM{cc[0]}{cc[1]}?): {exc}"
        ) from exc
    if not callable(kernel):
        raise TypeError(f"{module}.{name} is not callable")
    return kernel, dict(kwargs), version


def _check_cuda_toolkit(backend: str, cc: tuple[int, int]):
    minimum = _CUDA_MIN[backend].get(cc, _CUDA_MIN[backend].get(None))
    cuda_version = tuple(int(part) for part in torch.version.cuda.split(".")[:2])
    if minimum is not None and cuda_version < minimum:
        raise RuntimeError(
            f"{backend} on SM{cc[0]}{cc[1]} requires CUDA >= {minimum[0]}.{minimum[1]} "
            f"(PyTorch was built with CUDA {torch.version.cuda}); install a compatible build"
        )


def _module_owned_by(distribution: str, module_name: str):
    """True/False if the module file is (not) listed in the distribution's
    installed files; None if the distribution records no file list (e.g. some
    editable installs), in which case only the module-name check applies."""
    import sys
    from pathlib import Path
    module = sys.modules.get(module_name) or importlib.import_module(module_name)
    path = getattr(module, "__file__", None)
    files = metadata.files(distribution)
    if not path or not files:
        return None
    target = Path(path).resolve()
    return any(Path(f.locate()).resolve() == target for f in files)


def validate_backend(backend: str, dtype: str, device: torch.device, head_dim: int) -> dict:
    """Check exact architecture, dtype, distribution and kernel API."""
    if backend not in BACKENDS:
        raise ValueError(f"Unknown external attention backend: {backend!r}")
    if dtype not in DTYPES:
        raise ValueError(f"{backend}: supported kernel dtypes are {list(DTYPES)}, got {dtype!r}")
    if dtype == FP8_DTYPE and backend not in FP8_BACKENDS:
        raise ValueError(f"{backend}: FP8 attention is only supported for {FP8_BACKENDS}")
    if device.type != "cuda" or torch.version.cuda is None:
        raise RuntimeError(f"{backend} requires NVIDIA CUDA, not {device}")
    cc = tuple(torch.cuda.get_device_capability(device))
    if cc not in BACKENDS[backend][2:]:
        raise RuntimeError(
            f"{backend} requires SM{', SM'.join('%d%d' % c for c in BACKENDS[backend][2:])}; "
            f"device {device} has SM{cc[0]}{cc[1]}; no alternate backend will be used"
        )
    # Conservative published toolkit requirements; reject unsupported stacks
    # rather than relying on an accidental binary/kernel substitution.
    _check_cuda_toolkit(backend, cc)
    if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"{backend}: this CUDA device does not support BF16")
    if backend in SAGE_BACKENDS:
        return _validate_sage(backend, dtype, cc, head_dim)

    if head_dim < 8 or head_dim > 256 or head_dim % 8 != 0:
        raise ValueError(f"{backend}: packed Q/K/V head_dim={head_dim} must be 8..256, divisible by 8")
    # FA4 SM100 supports standard head dimensions <= 128 and the (256,256) pair.
    if backend == "fa4" and head_dim > 128 and head_dim != 256:
        raise ValueError(f"FA4 SM100 does not support standard head_dim={head_dim}; use <=128 or 256")
    kernel, version = _get_kernel(backend)
    # FA3 builds from the hopper/ directory install a top-level
    # ``flash_attn_interface`` module; ``flash_attn_3.flash_attn_interface``
    # re-exports it. Both are official, as long as the file belongs to the
    # flash-attn-3 distribution (checked below), not to another package.
    expected_modules = {"fa2": ("flash_attn.flash_attn_interface",),
                        "fa3": ("flash_attn_3.flash_attn_interface", "flash_attn_interface"),
                        "fa4": ("flash_attn.cute",)}[backend]
    if not any(kernel.__module__ == m or kernel.__module__.startswith(m + ".")
               for m in expected_modules):
        raise RuntimeError(
            f"{backend} did not resolve to its official interface: {kernel.__module__}; "
            f"expected one of {expected_modules}; refusing to use an aliased backend"
        )
    owner = _module_owned_by(BACKENDS[backend][0], kernel.__module__)
    if owner is False:
        raise RuntimeError(
            f"{backend}: {kernel.__module__} is not a file of the installed "
            f"{BACKENDS[backend][0]} distribution; refusing to use an aliased backend"
        )
    # All three official interfaces support these arguments by keyword. FA4
    # puts qv BEFORE cu_seqlens, so calling FA4 positionally would be wrong.
    parameters = inspect.signature(kernel).parameters
    needed = {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k", "causal"}
    if not needed.issubset(parameters):
        raise RuntimeError(f"{backend}: installed native varlen API is incompatible: missing {needed - parameters.keys()}")
    if dtype == FP8_DTYPE:
        _fp8_descale_names(backend)
    if backend == "fa2" and "dropout_p" not in parameters:
        raise RuntimeError("FA2: installed flash_attn_varlen_func lacks documented dropout_p")
    return {"backend": backend, "attention_dtype": dtype, "distribution": BACKENDS[backend][0],
            "version": version, "interface": kernel.__module__ + "." + kernel.__name__,
            "compute_capability": list(cc), "cuda_runtime": torch.version.cuda,
            "head_dim": head_dim, "native_varlen": True}


def _validate_sage(backend: str, dtype: str, cc: tuple[int, int], head_dim: int) -> dict:
    if backend != "sa3":
        # Upstream zero-pads D<64 to 64 and 64<D<128 to 128 (sm_scale uses the
        # original D) and rejects D>128.
        if head_dim < 8 or head_dim > 128 or head_dim % 8 != 0:
            raise ValueError(f"{backend}: head_dim={head_dim} must be 8..128, divisible by 8")
    else:
        # sageattn3_blackwell silently falls back to torch SDPA for D>=256 and
        # has no sm_scale argument (so we cannot pad D ourselves). Be strict.
        if head_dim not in (64, 128):
            raise ValueError(f"sa3: head_dim={head_dim} unsupported; SageAttention3 FP4 needs 64 or 128")
    kernel, kwargs, version = _get_sage_kernel(backend, cc)
    if not kernel.__module__.startswith(BACKENDS[backend][1]):
        raise RuntimeError(
            f"{backend} did not resolve to its official interface: {kernel.__module__}; "
            "refusing to use an aliased backend")
    parameters = inspect.signature(kernel).parameters
    needed = ({"is_causal"} if backend == "sa3" else
              {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k", "is_causal",
               "sm_scale", "smooth_k"} if backend in SAGE_NATIVE_VARLEN else
              {"tensor_layout", "is_causal", "sm_scale", *kwargs})
    if not needed.issubset(parameters):
        raise RuntimeError(f"{backend}: installed API is incompatible: missing {needed - parameters.keys()}")
    return {"backend": backend, "attention_dtype": dtype, "distribution": BACKENDS[backend][0],
            "version": version, "interface": kernel.__module__ + "." + kernel.__name__,
            "kernel_kwargs": kwargs, "compute_capability": list(cc),
            "cuda_runtime": torch.version.cuda, "head_dim": head_dim,
            "native_varlen": backend in SAGE_NATIVE_VARLEN,
            "varlen_strategy": ("native packed varlen (cu_seqlens), one call per layer"
                                if backend in SAGE_NATIVE_VARLEN else
                                "per-event dense calls on exact cu_seqlens slices")}


def validate_packed(q, k, v, cu_q, cu_k, max_q: int, max_k: int, backend: str):
    """Cheap shape/metadata validation, without a CPU sync per attention layer."""
    if any(t.ndim != 3 for t in (q, k, v)) or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"{backend}: Q/K/V must be packed (total_tokens, heads, head_dim), same shape")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError(f"{backend}: Q/K/V last dimension must be contiguous")
    if (cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.numel() < 2 or
            cu_q.shape != cu_k.shape or cu_q.dtype != torch.int32 or
            cu_k.dtype != torch.int32 or not cu_q.is_cuda or not cu_k.is_cuda or
            not cu_q.is_contiguous() or not cu_k.is_contiguous()):
        raise ValueError(f"{backend}: cu_seqlens must be contiguous CUDA int32 vectors (batch+1)")
    if not (isinstance(max_q, int) and isinstance(max_k, int) and max_q > 0 and max_k > 0):
        raise ValueError(f"{backend}: max_seqlen values must be positive host integers")
    if (q.shape[0] > (cu_q.numel() - 1) * max_q or
            k.shape[0] > (cu_k.numel() - 1) * max_k):
        raise ValueError(f"{backend}: packed token count exceeds max_seqlen bounds")


# Host copies of event offsets, keyed by the cu_seqlens tensor OBJECT (not by
# value or data_ptr, which a later batch could reuse). Every backbone layer
# shares the same tensor, so this is one device sync per packing.
_HOST_OFFSETS = None


def _host_offsets(cu: torch.Tensor) -> tuple[int, ...]:
    global _HOST_OFFSETS
    if _HOST_OFFSETS is None:
        from torch.utils.weak import WeakIdKeyDictionary
        _HOST_OFFSETS = WeakIdKeyDictionary()
    cached = _HOST_OFFSETS.get(cu)
    if cached is None:
        cached = tuple(cu.tolist())
        _HOST_OFFSETS[cu] = cached
    return cached


def _smooth_k_per_event(k, cu_k):
    """K minus its per-event, per-head mean over tokens, without host syncs."""
    lengths = (cu_k[1:] - cu_k[:-1]).to(torch.int64)
    event = torch.repeat_interleave(torch.arange(lengths.numel(), device=k.device),
                                    lengths, output_size=k.shape[0])
    sums = torch.zeros((lengths.numel(),) + tuple(k.shape[1:]), dtype=torch.float32,
                       device=k.device).index_add_(0, event, k.float())
    means = sums / lengths.clamp_min(1).to(torch.float32).view(-1, *([1] * (k.dim() - 1)))
    return (k.float() - means[event]).to(k.dtype)


# See _call_sage: events shorter than this use the Triton INT8/FP16 kernel on SM80.
SM80_CUDA_MIN_TOKENS = 64
SHORT_EVENT_FALLBACKS: dict = {}


def _sm80_short_kernel():
    import sageattention
    return sageattention.sageattn_qk_int8_pv_fp16_triton


def _call_sage(backend, q, k, v, cu_q, cu_k, max_q, max_k):
    cc = tuple(torch.cuda.get_device_capability(q.device))
    kernel, kwargs, _ = _get_sage_kernel(backend, cc)
    if backend in SAGE_NATIVE_VARLEN:
        k = _smooth_k_per_event(k, cu_k)
        # One native packed-varlen call for the whole batch: no host offsets.
        # Upstream smooth_k subtracts ONE K mean over the whole packed batch,
        # so one event's keys change the INT8 scales of every other event
        # (softmax is invariant to it, the quantization is not). Subtract a
        # per-event K mean here instead (mathematically exact, like the dense
        # per-event Sage calls) and disable the batch-wide smoothing.
        return kernel(q, k, v, cu_q, cu_k, max_q, max_k, is_causal=False,
                      sm_scale=q.shape[-1] ** -0.5, smooth_k=False)

    offsets = _host_offsets(cu_q)
    if cu_k is not cu_q and _host_offsets(cu_k) != offsets:
        raise ValueError(f"{backend}: self-attention requires identical Q/K event offsets")
    if offsets[0] != 0 or offsets[-1] != q.shape[0]:
        raise ValueError(f"{backend}: cu_seqlens {offsets[0]}..{offsets[-1]} do not cover "
                         f"{q.shape[0]} packed tokens")
    sm_scale = q.shape[-1] ** -0.5
    outputs = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        if end < start:
            raise ValueError(f"{backend}: cu_seqlens are not monotonic: {offsets}")
        if end == start:
            continue
        if end - start == 1:
            # Softmax over a single key is exactly 1, so the output is V. The
            # dense Sage kernels return NaN here (smooth_k makes the lone K
            # row zero -> zero INT8 scale), see the A100 probe in sage_diag.
            outputs.append(v[start:end])
            continue
        if backend == "sa2_fp16pv" and end - start < SM80_CUDA_MIN_TOKENS:
            # SageAttention 2.2.0's SM80 CUDA kernel (qk_int8_sv_f16_accum_f32,
            # both quant granularities) intermittently returns NaN for events
            # shorter than one 64-token K tile. Use the Triton implementation of
            # the same INT8-QK / FP16-PV recipe for those events; counted.
            qe, ke, ve = (t[start:end].unsqueeze(0) for t in (q, k, v))
            out = _sm80_short_kernel()(qe, ke, ve, tensor_layout="NHD", is_causal=False,
                                       sm_scale=sm_scale)
            SHORT_EVENT_FALLBACKS[backend] = SHORT_EVENT_FALLBACKS.get(backend, 0) + 1
            outputs.append(out[0])
            continue
        if backend == "sa3":
            # (n, H, D) -> (1, H, n, D) as fresh copies. sageattn3 subtracts
            # the K mean IN PLACE; .contiguous() alone would return a view
            # (e.g. for n == 1) and let it corrupt the caller's K.
            qe, ke, ve = (t[start:end].transpose(0, 1).unsqueeze(0)
                          .clone(memory_format=torch.contiguous_format)
                          for t in (q, k, v))
            out = kernel(qe, ke, ve, is_causal=False)
            outputs.append(out[0].transpose(0, 1))
        else:
            # (n, H, D) -> (1, n, H, D): the "NHD" layout, a view without copies.
            qe, ke, ve = (t[start:end].unsqueeze(0) for t in (q, k, v))
            out = kernel(qe, ke, ve, tensor_layout="NHD", is_causal=False,
                         sm_scale=sm_scale, **kwargs)
            outputs.append(out[0])
    return torch.cat(outputs, dim=0)


@lru_cache(maxsize=None)
def _fp8_descale_names(backend: str) -> tuple[str, str, str]:
    """Find which descale keyword names the installed kernel accepts."""
    kernel, version = _get_kernel(backend)
    parameters = inspect.signature(kernel).parameters
    for names in FP8_DESCALE_NAMES:
        if all(name in parameters for name in names):
            return names
    raise RuntimeError(
        f"{backend} ({BACKENDS[backend][0]} {version}): {kernel.__module__}."
        f"{kernel.__name__} accepts none of the FP8 descale arguments "
        f"{[n for group in FP8_DESCALE_NAMES for n in group]}; this build cannot "
        "run scaled FP8 attention. Available arguments: " + ", ".join(parameters)
    )


# ---------------------------------------------------------------------------
# FP8 attention: static (calibrated) per-layer, per-head scales + optional
# Hadamard rotation folded into the projection weights. Nothing here depends on
# the data at run time, so it stays inside torch.compile and fuses with the Q/K/V
# bias add; results never depend on which other events share a batch.
# ---------------------------------------------------------------------------
class Fp8Calibration:
    """Placed on a layer during calibration: records per-head |max| of Q, K, V."""

    def __init__(self):
        self.amax = None  # (3, heads): rows q, k, v

    def observe(self, q, k, v):
        current = torch.stack([t.detach().float().abs().amax(dim=(0, 2)) for t in (q, k, v)])
        self.amax = current if self.amax is None else torch.maximum(self.amax, current)


def fp8_attention_layers(model) -> list:
    """Attention modules configured for FP8 (after configure_backbone_attention)."""
    return [m for m in model.modules()
            if getattr(m, "attention_kernel_dtype", None) == FP8_DTYPE]


def _orthogonal_matrix(dim: int, seed: int) -> torch.Tensor:
    """Randomized Hadamard (power-of-two dim) or random orthogonal matrix, FP64."""
    generator = torch.Generator().manual_seed(seed)
    if dim & (dim - 1) == 0:
        hadamard = torch.ones((1, 1), dtype=torch.float64)
        while hadamard.shape[0] < dim:
            hadamard = torch.cat([torch.cat([hadamard, hadamard], 1),
                                  torch.cat([hadamard, -hadamard], 1)], 0)
        signs = torch.randint(0, 2, (dim,), generator=generator).to(torch.float64) * 2 - 1
        return hadamard * signs / dim ** 0.5
    q, r = torch.linalg.qr(torch.randn((dim, dim), generator=generator, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


@torch.no_grad()
def apply_hadamard_rotation(model, seed: int = 0) -> int:
    """Fold a per-head orthogonal rotation R into every FP8 attention layer.

    q, k, v of each head become qR, kR, vR (so QK^T and softmax are unchanged)
    and out_proj absorbs R^T, so the layer computes the same function in exact
    arithmetic. Outlier channels get spread across the head dimension, which
    makes per-head FP8 scales much tighter. Zero runtime cost: weights only.
    """
    layers = fp8_attention_layers(model)
    for mha in layers:
        heads, dim, embed = mha.num_heads, mha.head_dim, mha.embed_dim
        rotation = _orthogonal_matrix(dim, seed).to(mha.in_proj_weight.device)
        weight = mha.in_proj_weight.double().view(3, heads, dim, embed)
        bias = mha.in_proj_bias.double().view(3, heads, dim)
        weight = torch.einsum("ji,shjE->shiE", rotation, weight)  # W_h' = R^T W_h
        bias = bias @ rotation                                      # b_h' = b_h R
        out_weight = mha.out_proj.weight.double().view(embed, heads, dim)
        out_weight = out_weight @ rotation                          # C_h' = C_h R
        mha.in_proj_weight.copy_(weight.reshape(3 * embed, embed).to(mha.in_proj_weight.dtype))
        mha.in_proj_bias.copy_(bias.reshape(3 * embed).to(mha.in_proj_bias.dtype))
        mha.out_proj.weight.copy_(out_weight.reshape(embed, embed).to(mha.out_proj.weight.dtype))
    return len(layers)


@torch.no_grad()
def calibrate_fp8_scales(model, run_calibration, margin: float = 1.0) -> dict:
    """Run `run_calibration()` (eager forwards) and freeze static FP8 scales.

    Each FP8 layer gets one scale per head for Q, K and V, mapping the largest
    observed |value| (times `margin`) to FP8_MAX. Larger unseen values are
    clamped, never NaN. Stored on the module as plain tensors (no state_dict keys).
    """
    layers = fp8_attention_layers(model)
    if not layers:
        raise RuntimeError("No FP8 attention layers to calibrate")
    recorders = []
    for mha in layers:
        mha.attention_fp8_scales = Fp8Calibration()
        recorders.append(mha.attention_fp8_scales)
    try:
        run_calibration()
    finally:
        for mha in layers:
            mha.attention_fp8_scales = None
    summary = []
    for mha, recorder in zip(layers, recorders):
        if recorder.amax is None:
            raise RuntimeError("Calibration never reached an FP8 attention layer")
        amax = recorder.amax.clamp_min(1e-12) * margin
        scale = FP8_MAX / amax  # (3, heads)
        mha.attention_fp8_scales = (
            tuple(scale[i].view(1, -1, 1).contiguous() for i in range(3))
            + tuple((1.0 / scale[i]).view(1, -1).contiguous() for i in range(3))
        )
        summary.append({name: recorder.amax[i].cpu().tolist() for i, name in enumerate("qkv")})
    return {"layers": len(layers), "margin": margin, "amax_by_layer": summary}


class Fp8MeanCalibration:
    """Placed on a layer during calibration: records the per-head mean of V (and K)."""

    def __init__(self):
        self.sums = None  # (2, heads, head_dim): rows k, v
        self.count = 0

    def observe(self, q, k, v):
        current = torch.stack([t.detach().double().sum(dim=0) for t in (k, v)])
        self.sums = current if self.sums is None else self.sums + current
        self.count += q.shape[0]


@torch.no_grad()
def fold_fp8_v_centering(model, run_calibration) -> dict:
    """Subtract a calibrated per-head mean c from V and add it back after attention.

    Exact in real arithmetic (softmax rows sum to one: P(V - c) + c = PV) and free
    at run time: v_bias -= c and out_bias += W_out c. FP8 benefit: the kernel's
    low-precision P@V accumulation now sums small centred values instead of a
    large common offset (that offset otherwise dominates the accumulator).
    """
    layers = fp8_attention_layers(model)
    recorders = []
    for mha in layers:
        mha.attention_fp8_scales = Fp8MeanCalibration()
        recorders.append(mha.attention_fp8_scales)
    try:
        run_calibration()
    finally:
        for mha in layers:
            mha.attention_fp8_scales = None
    norms = []
    for mha, rec in zip(layers, recorders):
        if rec.sums is None:
            raise RuntimeError("V-centering calibration never reached an FP8 attention layer")
        embed = mha.embed_dim
        c_v = (rec.sums[1] / rec.count).reshape(embed)  # (heads*head_dim,)
        bias = mha.in_proj_bias.double()
        bias[2 * embed:] -= c_v
        mha.in_proj_bias.copy_(bias.to(mha.in_proj_bias.dtype))
        out_bias = mha.out_proj.bias.double() + mha.out_proj.weight.double() @ c_v
        mha.out_proj.bias.copy_(out_bias.to(mha.out_proj.bias.dtype))
        norms.append(float(c_v.norm()))
    return {"layers": len(layers), "v_mean_norm_by_layer": norms}


def _sequence_ids(cu: torch.Tensor, total: int) -> torch.Tensor:
    lengths = (cu[1:] - cu[:-1]).long()
    return torch.repeat_interleave(torch.arange(lengths.numel(), device=cu.device),
                                   lengths, output_size=total)


def _fp8_cast(t: torch.Tensor) -> torch.Tensor:
    return t.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()


def _kv_chunk_plan(cu: torch.Tensor, total: int, max_len: int, chunk: int):
    """Split every sequence's keys into chunks of <= `chunk` keys, as virtual batches.

    Virtual batch (b, j) = all queries of sequence b against key chunk j of b.
    Keys stay in place (chunks of b are consecutive in the packed K/V), so only Q
    is replicated. Everything is computed on the GPU, without a host sync.
    """
    n_chunks = -(-max_len // chunk)
    cu = cu.long()
    lengths = cu[1:] - cu[:-1]                                    # (B,)
    j = torch.arange(n_chunks, device=cu.device)
    k_starts = cu[:-1, None] + torch.minimum(j[None] * chunk, lengths[:, None])
    cu_k = torch.cat([k_starts.reshape(-1), cu[-1:]]).to(torch.int32)
    q_starts = n_chunks * cu[:-1, None] + j[None] * lengths[:, None]
    cu_q = torch.cat([q_starts.reshape(-1), n_chunks * cu[-1:]]).to(torch.int32)
    valid = j[None] * chunk < lengths[:, None]                    # (B, n_chunks)
    seq = _sequence_ids(cu, total)                                # (T,)
    pos_in_seq = torch.arange(total, device=cu.device) - cu[:-1][seq]
    # Virtual position of (token t, chunk j): n_chunks*cu[b] + j*L_b + r.
    pos = (n_chunks * cu[:-1][seq] + pos_in_seq)[:, None] + j[None] * lengths[seq][:, None]
    # Source token of every virtual query row.
    vseq = torch.repeat_interleave(torch.arange(lengths.numel(), device=cu.device),
                                   n_chunks * lengths, output_size=n_chunks * total)
    offset = torch.arange(n_chunks * total, device=cu.device) - n_chunks * cu[:-1][vseq]
    src = cu[:-1][vseq] + offset % lengths[vseq]
    return n_chunks, cu_q, cu_k, src, pos, valid[seq]


@torch.compiler.disable
@torch.no_grad()
def _call_external_split_kv(backend, q, k, v, cu, max_len, chunk, descales=None):
    """FP8 split-KV attention: short low-precision P@V chains, FP32 LSE combine.

    Same math as one kernel call (exact log-sum-exp merge, as in Flash-Decoding /
    FA's num_splits), but every tensor-core accumulation chain covers at most
    `chunk` keys instead of the whole event.
    """
    kernel, _ = _get_kernel(backend)
    total, heads, dim = q.shape
    n_chunks, cu_q, cu_k, src, pos, valid = _kv_chunk_plan(cu, total, max_len, chunk)
    q_virtual = q.view(torch.uint8).index_select(0, src).view(q.dtype)
    extra = {}
    if descales is not None:
        extra = dict(zip(_fp8_descale_names(backend),
                         (d.repeat_interleave(n_chunks, dim=0).contiguous() for d in descales)))
    with torch.profiler.record_function(f"mlpf_external_{backend}_native_varlen"):
        out_v, lse_v = kernel(q_virtual, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                              max_seqlen_q=max_len, max_seqlen_k=min(chunk, max_len),
                              causal=False, return_attn_probs=True, **extra)
    lse = lse_v.t()[pos]                                          # (T, n_chunks, H)
    lse = torch.where(valid[..., None], lse, float("-inf"))
    weights = torch.softmax(lse, dim=1)                           # (T, n_chunks, H)
    out = torch.zeros((total, heads, dim), dtype=torch.float32, device=q.device)
    for c in range(n_chunks):
        part = out_v.index_select(0, pos[:, c]).float()
        out += torch.where(valid[:, c, None, None], part, 0.0) * weights[:, c, :, None]
    return out


@torch.compiler.disable
@torch.no_grad()
def _call_external(backend, q, k, v, cu_q, cu_k, max_q, max_k, descales=None):
    # A graph break is intentional for a stable, independently verifiable
    # external backend; no torch SDPA fallback and no wrapper module.
    with torch.profiler.record_function(profiler_scope(backend)):
        if backend in SAGE_BACKENDS:
            return _call_sage(backend, q, k, v, cu_q, cu_k, max_q, max_k)
        kernel, _ = _get_kernel(backend)
        if backend == "fa2":
            out = kernel(q, k, v, cu_q, cu_k, max_q, max_k,
                         dropout_p=0.0, causal=False)
        elif backend in ("fa3", "fa4"):
            extra = {}
            if descales is not None:
                if backend not in FP8_BACKENDS:
                    raise ValueError(f"{backend}: FP8 descale factors are not supported")
                extra = dict(zip(_fp8_descale_names(backend),
                                 (d.contiguous() for d in descales)))
            out = kernel(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                         max_seqlen_q=max_q, max_seqlen_k=max_k, causal=False, **extra)
        else:
            raise ValueError(f"Unknown backend {backend}")
    return out


def run_packed_attention(backend, dtype, q, k, v, cu_q, cu_k, max_q, max_k, fp8_scales=None,
                         fp8_options=None):
    """Convert only Q/K/V for the kernel; return the input dtype to the out projection.

    FP8: `fp8_scales` is None (plain cast, clamped to the FP8 range), the static
    (q_scale, k_scale, v_scale, q_descale, k_descale, v_descale) tuple from
    calibrate_fp8_scales, or a calibration recorder during calibration.
    `fp8_options` (dict, optional): "kv_chunk" (int > 0: split-KV with FP32 combine)
    and "v_center" ("dynamic": subtract each event's per-head V mean, add it back).
    """
    validate_packed(q, k, v, cu_q, cu_k, max_q, max_k, backend)
    if dtype not in DTYPES:
        raise ValueError(f"Unsupported attention dtype {dtype!r}")
    target_dtype = DTYPES[dtype]
    descales = None
    v_mean = None
    if dtype == FP8_DTYPE:
        options = fp8_options or {}
        if backend not in FP8_BACKENDS:
            raise ValueError(f"{backend}: FP8 attention is only supported for {FP8_BACKENDS}")
        if options.get("v_center") == "dynamic":
            # Exact: rows of P sum to one, so P(V - m) + m = PV per event.
            seq = _sequence_ids(cu_k, v.shape[0])
            counts = (cu_k[1:] - cu_k[:-1]).to(v.dtype).view(-1, 1, 1)
            sums = torch.zeros((counts.shape[0],) + v.shape[1:], dtype=v.dtype, device=v.device)
            v_mean = sums.index_add_(0, seq, v) / counts
            v_mean = v_mean[seq]
            v = v - v_mean
        if isinstance(fp8_scales, (Fp8Calibration, Fp8MeanCalibration)):
            fp8_scales.observe(q, k, v)
            fp8_scales = None
        if fp8_scales is None:
            q_low, k_low, v_low = _fp8_cast(q), _fp8_cast(k), _fp8_cast(v)
        else:
            q_scale, k_scale, v_scale, q_descale, k_descale, v_descale = fp8_scales
            q_low, k_low, v_low = _fp8_cast(q * q_scale), _fp8_cast(k * k_scale), _fp8_cast(v * v_scale)
            batch = cu_q.numel() - 1
            descales = tuple(d.expand(batch, -1) for d in (q_descale, k_descale, v_descale))
        chunk = int(options.get("kv_chunk") or 0)
        if chunk > 0 and max_k > chunk:
            # Self-attention only (the MLPF layer checks cu_q is cu_k before calling).
            output = _call_external_split_kv(backend, q_low, k_low, v_low, cu_q, max_q, chunk, descales)
        else:
            output = _call_external(backend, q_low, k_low, v_low, cu_q, cu_k, max_q, max_k, descales)
        output = output.to(q.dtype)
        return output if v_mean is None else output + v_mean
    q_low = q.to(dtype=target_dtype).contiguous()
    k_low = k.to(dtype=target_dtype).contiguous()
    v_low = v.to(dtype=target_dtype).contiguous()
    output = _call_external(backend, q_low, k_low, v_low, cu_q, cu_k, max_q, max_k)
    if not isinstance(output, torch.Tensor) or output.shape != q.shape or output.dtype != target_dtype:
        raise RuntimeError(
            f"{backend}: external kernel returned unexpected output "
            f"shape/dtype {getattr(output, 'shape', None)}/{getattr(output, 'dtype', None)}"
        )
    return output.to(q.dtype)


# Per-event cosine similarity an external kernel must reach against FP32 SDPA
# on random inputs. FP16/BF16 FlashAttention is ~0.99999; SageAttention2's
# INT8/FP8 quantization is typically >= 0.999. A kernel that silently does not
# write its output buffer (uninitialized memory) lands far below this.
SELF_TEST_MIN_COSINE = 0.995
SELF_TEST_LENGTHS = (1, 7, 300, 2049, 20000)


def numerical_self_test(backend: str, dtype: str, device: torch.device, num_heads: int,
                        head_dim: int, lengths=SELF_TEST_LENGTHS,
                        min_cosine: float = SELF_TEST_MIN_COSINE) -> dict:
    """Profiler-independent check that the external kernel computes attention.

    Runs run_packed_attention on packed random events and compares each event
    with FP32 torch SDPA. Raises if any event is non-finite or below min_cosine.
    """
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    generator = torch.Generator(device=device).manual_seed(4242)
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    cu = torch.tensor(offsets, dtype=torch.int32, device=device)
    with torch.inference_mode():
        q, k, v = (torch.randn((offsets[-1], num_heads, head_dim), dtype=torch.float32,
                               device=device, generator=generator) for _ in range(3))
        out = run_packed_attention(backend, dtype, q, k, v, cu, cu, max(lengths), max(lengths)).float()
        torch.cuda.synchronize(device)
        per_event = []
        for n, s, e in zip(lengths, offsets[:-1], offsets[1:]):
            # Memory-efficient SDPA (needs a 4D input): the math fallback allocates
            # an n x n matrix per head, 24 GB at 20k tokens (OOM on a 24 GB GPU).
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                ref = F.scaled_dot_product_attention(
                    *(t[s:e].transpose(0, 1).unsqueeze(0) for t in (q, k, v)))[0].transpose(0, 1)
            got = out[s:e]
            cos = F.cosine_similarity(got.flatten().double(), ref.flatten().double(), dim=0).item()
            per_event.append({"length": n, "cosine": cos,
                              "max_abs_err": (got - ref).abs().max().item(),
                              "finite": bool(torch.isfinite(got).all())})
    worst = min(per_event, key=lambda r: r["cosine"] if r["finite"] else -2.0)
    result = {"status": "verified", "min_cosine_required": min_cosine,
              "worst_event": worst, "events": per_event}
    if not all(r["finite"] for r in per_event) or worst["cosine"] < min_cosine:
        raise RuntimeError(
            f"{backend} {dtype}: numerical self-test FAILED vs FP32 SDPA "
            f"(H={num_heads}, D={head_dim}): worst event {worst}; all events {per_event}. "
            "The kernel is not computing attention correctly on this GPU/build.")
    return result
