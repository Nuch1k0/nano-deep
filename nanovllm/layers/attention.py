import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

from nanovllm.layers.grouped_decode import grouped_decode

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except (ImportError, OSError):
    flash_attn_varlen_func = flash_attn_with_kvcache = None

from nanovllm.layers.paged_attention import paged_decode, paged_prefill
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        self.set_backend("auto")

    def set_backend(self, backend):
        if backend == "auto":
            backend = "flash" if flash_attn_varlen_func is not None else "paged"
        if backend == "hybrid" and flash_attn_varlen_func is None:
            backend = "paged"
        if backend == "flash" and flash_attn_varlen_func is None:
            raise RuntimeError("attention_backend='flash' requires a compatible flash-attn installation")
        self.backend = backend

    def sdpa_prefill(self, q, k, v, context):
        """Use CPU scheduler offsets so ragged sequences need no device synchronization."""
        from torch.nn.attention.bias import causal_lower_right

        outputs = []
        for batch, (start, end, key_length) in enumerate(context.host_seqlens):
            query = q[start:end].transpose(0, 1).unsqueeze(0)
            if context.block_tables is None:
                keys, values = k[start:end], v[start:end]
            else:
                page = self.k_cache.size(1)
                count = triton.cdiv(key_length, page)
                pages = context.block_tables[batch, :count]
                keys = self.k_cache[pages].flatten(0, 1)[:key_length]
                values = self.v_cache[pages].flatten(0, 1)[:key_length]
            keys = keys.transpose(0, 1).unsqueeze(0)
            values = values.transpose(0, 1).unsqueeze(0)
            gqa = {}
            if self.num_heads != self.num_kv_heads:
                if torch.__version__ >= "2.5":
                    gqa["enable_gqa"] = True
                else:
                    groups = self.num_heads // self.num_kv_heads
                    keys = keys.repeat_interleave(groups, dim=1)
                    values = values.repeat_interleave(groups, dim=1)
            query_length = end - start
            bias = None if query_length == key_length else causal_lower_right(query_length, key_length)
            out = F.scaled_dot_product_attention(
                query, keys, values, attn_mask=bias, is_causal=bias is None,
                scale=self.scale, **gqa)
            outputs.append(out.squeeze(0).transpose(0, 1))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, cache_only=False):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if cache_only:
            return None
        if context.is_prefill:
            table = context.block_tables
            if table is not None and self.backend == "paged":
                return paged_prefill(q, k_cache, v_cache, context, self.scale)
            if table is not None:
                k, v = k_cache, v_cache
            if self.backend == "reference" or flash_attn_varlen_func is None:
                return self.sdpa_prefill(q, k, v, context)
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=table)
        elif context.grouped_decode:
            return grouped_decode(q, k_cache, v_cache, context, self.scale)
        elif self.backend not in ("flash", "hybrid"):
            return paged_decode(q, k_cache, v_cache, context, self.scale, split=self.backend != "reference")
        else:
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
