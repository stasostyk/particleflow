"""Benchmark-controlled attention for the MLPF set decoder.

The set decoder's own ``_flash_multihead_attention`` runs PyTorch's packed
varlen FlashAttention and refuses FP32 inputs, which it would get whenever the
rest of the model runs in FP32 or TF32. That precision is a separate setting
(benchmark_variants.Precision: FP32 by default, TF32, or an FP16/BF16 cast or
autocast). This file controls only the set decoder's attention kernel, which is
the same whatever the BACKBONE attention backend:

* FP32 reference variant -> exact FP32 attention (masked SDPA, math/efficient).
* every other variant -> the same PyTorch varlen FlashAttention the model uses in
  training, at the variant's kernel dtype (fp16/bf16; fp16 for FP8 backbones,
  which PyTorch's kernel does not support). Q/K/V are cast for the kernel only
  and the output is restored to the dtype of the queries.

So SageAttention variants differ from FA2 variants only in the backbone. The
projections, masking and empty-event handling mirror the upstream function.
"""
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_STATE = {"dtype": None, "installed": False}
SCOPE_LOW_PRECISION = "mlpf_set_decoder_varlen_flash"
SCOPE_FP32 = "mlpf_set_decoder_fp32_sdpa"


def _attention(module, queries, memory, memory_mask=None):
    from mlpf.model import set_decoder as sd

    batch_size, num_queries, embedding_dim = queries.shape
    num_heads = module.num_heads
    head_dim = embedding_dim // num_heads
    q_weight, k_weight, v_weight = module.in_proj_weight.chunk(3, dim=0)
    q_bias, k_bias, v_bias = (module.in_proj_bias.chunk(3, dim=0)
                              if module.in_proj_bias is not None else (None,) * 3)
    q = F.linear(queries, q_weight, q_bias).reshape(batch_size, num_queries, num_heads, head_dim)
    k = F.linear(memory, k_weight, k_bias).reshape(batch_size, memory.shape[1], num_heads, head_dim)
    v = F.linear(memory, v_weight, v_bias).reshape(batch_size, memory.shape[1], num_heads, head_dim)
    memory_mask = (torch.ones(memory.shape[:2], dtype=torch.bool, device=memory.device)
                   if memory_mask is None else memory_mask.bool())
    empty_events = ~memory_mask.any(dim=1)
    # Every event needs at least one key; empty events are zeroed afterwards.
    safe_mask = memory_mask.clone()
    safe_mask[empty_events, 0] = True
    dtype = _STATE["dtype"]
    if memory.shape[1] == 0:
        out = torch.zeros_like(q)
    elif dtype is None:
        with torch.profiler.record_function(SCOPE_FP32):
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                out = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    attn_mask=safe_mask[:, None, None, :]).transpose(1, 2)
    else:
        if sd.torch_varlen_attn is None:
            raise RuntimeError("PyTorch native varlen attention (torch.nn.attention.varlen) is required")
        with torch.profiler.record_function(SCOPE_LOW_PRECISION):
            lengths = safe_mask.sum(dim=1, dtype=torch.int32)
            key_offsets = F.pad(lengths.cumsum(dim=0, dtype=torch.int32), (1, 0))
            query_offsets = torch.arange(batch_size + 1, dtype=torch.int32,
                                         device=queries.device) * num_queries
            out = sd.torch_varlen_attn(
                q.reshape(-1, num_heads, head_dim).to(dtype),
                k[safe_mask].to(dtype), v[safe_mask].to(dtype),
                query_offsets, key_offsets, num_queries, memory.shape[1],
            ).reshape(batch_size, num_queries, num_heads, head_dim).to(queries.dtype)
    out = out.masked_fill(empty_events[:, None, None, None], 0)
    projected = F.linear(out.reshape(batch_size, num_queries, embedding_dim),
                         module.out_proj.weight, module.out_proj.bias)
    return projected.masked_fill(empty_events[:, None, None], 0)


def install(kernel_dtype):
    """Route the set decoder's attention; kernel_dtype None = FP32 reference."""
    from mlpf.model import set_decoder as sd

    if kernel_dtype is not None and kernel_dtype not in _DTYPES:
        raise ValueError(f"Unsupported set-decoder attention dtype {kernel_dtype!r}")
    _STATE["dtype"] = _DTYPES.get(kernel_dtype)
    sd._flash_multihead_attention = _attention
    _STATE["installed"] = True
    return {"set_decoder_attention": "fp32_sdpa" if kernel_dtype is None
            else f"torch_varlen_flash_{kernel_dtype}"}
