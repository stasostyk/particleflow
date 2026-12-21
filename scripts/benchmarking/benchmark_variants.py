#!/usr/bin/env python3
"""MLPF attention-only mixed-precision benchmark variant registry.

By default all inputs, weights, features, projections, FFNs and heads stay FP32;
the *_model and *_autocast variants lower them too (see Precision). The chosen
external FlashAttention or SageAttention kernel casts only Q/K/V *at the packed
kernel boundary* (SageAttention then quantizes internally: INT8 QK with FP16/FP8
PV for SA2/SA2++, FP4 for SA3; see attention_backends.py). No SDPA Flash, NestedTensor or cuDNN variants.
This module remains importable without importing torch.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

ModelTransform = Callable[[Any], Any]
InputTransform = Callable[[Any, Any], tuple[Any, Any]]
ForwardFunction = Callable[[Any, Any, Any], Any]


@dataclass(frozen=True)
class Precision:
    """Precision of everything except the attention kernel (Attention.kernel_dtype).

    model_dtype  "float32" (default), "float16" or "bfloat16".
    autocast     False: weights and buffers are cast to model_dtype ("full" cast); the model gets
                 FP32 inputs and each layer casts its own.
                 True: weights and inputs stay FP32 and torch.autocast(model_dtype) picks
                 the dtype per operation, as in MLPF training.
    allow_tf32   TF32 for FP32 linear algebra only.
    keep_fp32    Parts kept in FP32 although the rest is lowered (benchmark_worker.FP32_PARTS):
                 "cls" classification heads, "reg" regression heads, "encoder" input encoder.
                 An FP32 encoder output also keeps the backbone's residual stream in FP32.
    """
    allow_tf32: bool = False
    model_dtype: str = "float32"
    autocast: bool = False
    keep_fp32: tuple[str, ...] = ()


@dataclass(frozen=True)
class Attention:
    implementation: str = "SIMPLE"  # PyTorch reference / constructor configuration
    backend: str | None = None  # None for reference; fa2/fa3/fa4 or sa2_fp16pv/sa2_fp8pv/sa2pp/sa3/sa_varlen
    kernel_dtype: str = "float32"  # numerical format confined to the backbone kernel
    sdpa_backend: str | None = None  # 'efficient' only for the unchanged golden path
    jagged: bool = False
    varlen: bool = False
    # This explicit profiler annotation is emitted ONLY around the external
    # library call. Worker ALSO requires a nonzero CUDA kernel event.
    expected_ops: tuple[str, ...] = ()
    compiled_expected_ops: tuple[str, ...] | None = None
    # FP8 only (kernel_dtype float8_e4m3fn, FA3): "static" = per-layer, per-head
    # scales calibrated once before timing; "none" = plain cast clamped to +/-448.
    fp8_scaling: str = "none"
    # FP8 only: fold a per-head Hadamard rotation into the projection weights.
    fp8_hadamard: bool = False
    # FP8 only: split every event's keys into chunks of about this many keys with FA3's
    # num_splits (one call per event, combined in FP32); 0 = off.
    # Keeps the FP8 tensor-core P@V accumulation chains short (their precision
    # loss otherwise grows with the event size).
    fp8_kv_chunk: int = 0
    # FP8 only: exact V-mean subtraction. "static" = calibrated per-head mean
    # folded into the V / out_proj biases (free); "dynamic" = per-event mean.
    fp8_v_center: str = "none"


@dataclass(frozen=True)
class Variant:
    name: str
    attention: Attention
    precision: Precision = field(default_factory=Precision)
    config_overrides: dict[str, Any] = field(default_factory=dict)
    model_transform: ModelTransform | None = None
    input_transform: InputTransform | None = None
    forward_fn: ForwardFunction | None = None
    compile: bool = False
    compile_mode: str = "default"
    notes: str = ""

    def describe(self) -> dict[str, Any]:
        def function_name(fn):
            return None if fn is None else f"{fn.__module__}.{fn.__qualname__}"
        return {
            "name": self.name,
            "attention": {
                "implementation": self.attention.implementation,
                "backend": self.attention.backend,
                "kernel_dtype": self.attention.kernel_dtype,
                "sdpa_backend": self.attention.sdpa_backend,
                "jagged": self.attention.jagged,
                "varlen": self.attention.varlen,
                "expected_ops": list(self.attention.expected_ops),
                "compiled_expected_ops": (
                    list(self.attention.compiled_expected_ops)
                    if self.attention.compiled_expected_ops is not None else None
                ),
                "fp8_scaling": self.attention.fp8_scaling,
                "fp8_hadamard": self.attention.fp8_hadamard,
                "fp8_kv_chunk": self.attention.fp8_kv_chunk,
                "fp8_v_center": self.attention.fp8_v_center,
            },
            "precision": {"allow_tf32": self.precision.allow_tf32,
                          "model_dtype": self.precision.model_dtype,
                          "autocast": self.precision.autocast,
                          "keep_fp32": list(self.precision.keep_fp32)},
            "model_dtype": ("float32" if self.precision.autocast else self.precision.model_dtype),
            "input_dtype": ("float32" if self.precision.autocast else self.precision.model_dtype),
            "config_overrides": self.config_overrides,
            "model_transform": function_name(self.model_transform),
            "input_transform": function_name(self.input_transform),
            "forward_fn": function_name(self.forward_fn),
            "compile": self.compile,
            "compile_mode": self.compile_mode,
            "notes": self.notes,
        }


REFERENCE_NAME = "fp32_efficient"
_REFERENCE = Variant(
    "fp32_efficient",
    Attention(implementation="SIMPLE", sdpa_backend="efficient",
              expected_ops=(r"_efficient_attention_forward",)),
    notes="Uncompiled, unchanged FP32 dense padded/masked PyTorch memory-efficient SDPA reference",
)


def _flash_variant(generation: int, dtype_label: str, dtype: str,
                   fp8_scaling: str = "none", fp8_hadamard: bool = False,
                   suffix: str = "", extra_notes: str = "",
                   fp8_kv_chunk: int = 0, fp8_v_center: str = "none") -> Variant:
    backend = f"fa{generation}"
    return Variant(
        name=f"flash_attention_{generation}_{dtype_label}{suffix}",
        attention=Attention(implementation="SIMPLE", backend=backend,
                            kernel_dtype=dtype, jagged=True, varlen=True,
                            expected_ops=(f"mlpf_external_{backend}_native_varlen",),
                            fp8_scaling=fp8_scaling, fp8_hadamard=fp8_hadamard,
                            fp8_kv_chunk=fp8_kv_chunk, fp8_v_center=fp8_v_center),
        notes=(f"External FA{generation} native packed-varlen {dtype_label.upper()} kernel only; "
               "full model and all other operations FP32; no backend substitutions"
               + extra_notes)
    )


_SAGE_LABELS = {
    # backend: (variant-name stem, description)
    "sa2_fp16pv": ("2_fp16pv", "SageAttention2 INT8 QK + FP16 PV, FP32 accum (Ampere SM80/86)"),
    "sa2_fp8pv": ("2_fp8pv", "SageAttention2 INT8 QK + FP8 PV, FP32 accum "
                             "(Hopper SM90 wgmma kernel; SM89/SM120)"),
    "sa2pp": ("2pp", "SageAttention2++ (INT8 QK, FP8 PV with FP16 accum; SM89/SM120)"),
    "sa3": ("3", "SageAttention3 (FP4 microscaling; Blackwell SM100/SM120)"),
    "sa_varlen": ("varlen", "sageattn_varlen Triton native packed varlen, per-block "
                            "INT8 QK + FP16 PV (SM80+)"),
}
_SAGE_NATIVE_VARLEN = ("sa_varlen",)  # must match attention_backends.SAGE_NATIVE_VARLEN


def _sage_variant(backend: str, dtype_label: str, dtype: str) -> Variant:
    generation, description = _SAGE_LABELS[backend]
    native = backend in _SAGE_NATIVE_VARLEN
    return Variant(
        name=f"sage_attention_{generation}_{dtype_label}",
        attention=Attention(implementation="SIMPLE", backend=backend,
                            kernel_dtype=dtype, jagged=True, varlen=True,
                            expected_ops=(f"mlpf_external_{backend}_"
                                          f"{'native_varlen' if native else 'per_event'}",)),
        notes=(f"External {description} with {dtype_label.upper()} Q/K/V input, "
               + ("one native packed-varlen call per layer (cu_seqlens)" if native else
                  "one dense call per event on the packed varlen batch")
               + " (no padding, no cross-event attention); "
               "full model and all other operations FP32; no backend substitutions")
    )


_FLASH = (
    _flash_variant(2, "fp16", "float16"),
    _flash_variant(2, "bf16", "bfloat16"),
    _flash_variant(3, "fp16", "float16"),
    # FP8 (FA3 only). The plain name is the recommended setup: static scales + Hadamard.
    _flash_variant(3, "fp8", "float8_e4m3fn", fp8_scaling="static", fp8_hadamard=True,
                   extra_notes="; FP8 static per-head scales + folded Hadamard rotation"),
    _flash_variant(3, "fp8", "float8_e4m3fn", fp8_scaling="static", suffix="_static",
                   extra_notes="; FP8 static per-head scales, no rotation"),
    _flash_variant(3, "fp8", "float8_e4m3fn", suffix="_clamp",
                   extra_notes="; FP8 plain cast clamped to +/-448, no scales"),
    # FP8 accuracy fixes (see tuning/fp8_diagnose.py): split-KV + exact V-centering.
    *(_flash_variant(3, "fp8", "float8_e4m3fn", fp8_scaling="static", fp8_kv_chunk=c,
                     fp8_v_center=vc,
                     suffix=(f"_kv{c}" if c else "") + {"none": "", "static": "_vcs", "dynamic": "_vcd"}[vc],
                     extra_notes=f"; FP8 static per-head scales, keys split by {c or 'none'} "
                                 f"(FA3 num_splits), V-centering={vc}")
      for c, vc in ((0, "static"), (0, "dynamic"), (1024, "dynamic"), (4096, "dynamic"))),
    _flash_variant(3, "bf16", "bfloat16"),
    _flash_variant(4, "fp16", "float16"),
    _flash_variant(4, "bf16", "bfloat16"),
)
_SAGE = tuple(_sage_variant(backend, label, dtype)
              for backend in _SAGE_LABELS
              for label, dtype in (("fp16", "float16"), ("bf16", "bfloat16")))
_EXTERNAL = (*_FLASH, *_SAGE)


def _model_precision_variants(v: Variant) -> tuple[Variant, ...]:
    """The same attention kernel with the rest of the model in the kernel's dtype.

    <name>_model:    full cast of weights and buffers; every layer casts its own inputs.
    <name>_autocast: FP32 weights and inputs under torch.autocast.
    Each also with parts kept in FP32: _cls32 (classification heads), _heads32 (all output
    heads), _enc32 (input encoder and hence the residual stream), _io32 (_heads32 + _enc32).
    """
    dtype = v.attention.kernel_dtype
    return tuple(
        replace(v, name=f"{v.name}_{suffix}{part}",
                precision=Precision(model_dtype=dtype, autocast=autocast, keep_fp32=keep),
                notes=v.notes.replace("full model and all other operations FP32",
                                      f"all other operations: {dtype} {how}"
                                      + (f", FP32 {'+'.join(keep)}" if keep else "")))
        for suffix, autocast, how in (("model", False, "full cast"), ("autocast", True, "autocast"))
        for part, keep in (("", ()), ("_cls32", ("cls",)), ("_heads32", ("cls", "reg")), ("_enc32", ("encoder",)),
                           ("_io32", ("cls", "reg", "encoder"))))


def _tf32(v: Variant) -> Variant:
    """TF32 matrix multiplies wherever v still computes in FP32; weights and sums stay FP32."""
    return replace(v, name=v.name + "_tf32", precision=replace(v.precision, allow_tf32=True),
                   notes=v.notes + "; TF32 for FP32 matrix multiplies")


# FP8 is an attention-kernel input format only; the rest of the model cannot run in it.
_LOWERED = tuple(p for v in _EXTERNAL if v.attention.kernel_dtype != "float8_e4m3fn"
                 for p in _model_precision_variants(v))
VARIANTS: tuple[Variant, ...] = (
    _REFERENCE,
    *_EXTERNAL,
    *_LOWERED,
    *(_tf32(v) for v in (*_EXTERNAL, *_LOWERED) if v in _EXTERNAL or v.precision.keep_fp32),
    *(replace(v, name=v.name + "_compiled", compile=True,
               notes=v.notes + "; torch.compile with documented external-call graph break")
      for v in _EXTERNAL),
)
REGISTRY = {v.name: v for v in VARIANTS}
if len(REGISTRY) != len(VARIANTS):
    raise ValueError("Variant names must be unique")
for _v in VARIANTS:
    if _v.attention.fp8_scaling not in ("none", "static"):
        raise ValueError(f"{_v.name}: fp8_scaling must be 'none' or 'static'")
    if _v.attention.fp8_v_center not in ("none", "static", "dynamic"):
        raise ValueError(f"{_v.name}: fp8_v_center must be 'none', 'static' or 'dynamic'")
    if ((_v.attention.fp8_scaling != "none" or _v.attention.fp8_hadamard
         or _v.attention.fp8_kv_chunk or _v.attention.fp8_v_center != "none")
            and _v.attention.kernel_dtype != "float8_e4m3fn"):
        raise ValueError(f"{_v.name}: FP8 options require kernel_dtype float8_e4m3fn")


def get_variant(name: str) -> Variant:
    try:
        return REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown variant {name!r}; choices: {list(REGISTRY)}") from exc
