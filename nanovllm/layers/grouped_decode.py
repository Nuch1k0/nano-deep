"""Two-query-head GQA decode with shared floating-point key and value loads."""

import torch
import triton
import triton.language as tl

from nanovllm.layers.paged_attention import _cache_rows, _merge


# Current decode length includes the token being appended to KV. A 3072-token prompt
# first decodes at 3073, while an 8192-token prompt first decodes at 8193 on FlashAttention.
GROUPED_MIN_LENGTH = 3072
GROUPED_MAX_LENGTH = 8192


def grouped_decode_limit(config, gpu, backend, weight_dtype, cache_dtype):
    """Largest eligible context on the measured RTX 5060 Laptop / Qwen3-0.6B configuration."""
    model = config.hf_config
    native_flash = backend == "hybrid" or (config.attention_backend == "auto" and backend == "flash")
    if not (config.fuse_qk_rope and native_flash and config.tensor_parallel_size == 1
            and weight_dtype == cache_dtype == torch.bfloat16 and config.kvcache_block_size == 256
            and (gpu.major, gpu.minor) == (12, 0) and gpu.name.endswith("RTX 5060 Laptop GPU")
            and model.model_type == "qwen3" and not getattr(model, "attention_bias", False)
            and (model.hidden_size, model.num_hidden_layers, model.intermediate_size) == (1024, 28, 3072)
            and (model.num_attention_heads, model.num_key_value_heads, getattr(model, "head_dim", None)) == (16, 8, 128)):
        return 0
    return min(GROUPED_MAX_LENGTH, config.max_model_len, config.num_kvcache_blocks * config.kvcache_block_size)


def use_grouped_decode(limit, lengths):
    return len(lengths) == 1 and GROUPED_MIN_LENGTH < lengths[0] <= limit


@triton.jit
def _update(query, keys, values, valid, scale, maximum, total, acc):
    scores = tl.sum(keys * query[None, :], 1) * scale
    scores = tl.where(valid, scores, -float("inf"))
    next_max = tl.maximum(maximum, tl.max(scores, 0))
    correction = tl.exp(maximum - next_max)
    weights = tl.exp(scores - next_max)
    total = total * correction + tl.sum(weights, 0)
    acc = acc * correction + tl.sum(weights[:, None] * values, 0)
    return next_max, total, acc


@triton.jit
def _paired_decode(Q, K, V, TABLE, LENS, OUT, LSE, scale,
                   QB: tl.constexpr, QH: tl.constexpr, TS: tl.constexpr,
                   HEADS: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr,
                   D: tl.constexpr, TILE: tl.constexpr, SIZE: tl.constexpr, SPLITS: tl.constexpr):
    head = tl.program_id(0)
    batch = tl.program_id(1)
    part = tl.program_id(2)
    dims = tl.arange(0, D)
    qptr = Q + batch * QB + (2 * head) * QH + dims
    q0 = tl.load(qptr, mask=dims < DIM, other=0).to(tl.float32)
    q1 = tl.load(qptr + QH, mask=dims < DIM, other=0).to(tl.float32)
    begin = part * SIZE
    end = tl.minimum(tl.load(LENS + batch), begin + SIZE)
    m0, m1 = -float("inf"), -float("inf")
    z0, z1 = 0., 0.
    a0 = tl.full((D,), 0, tl.float32)
    a1 = tl.full((D,), 0, tl.float32)
    for base in range(begin, end, TILE):
        tokens = base + tl.arange(0, TILE)
        valid = tokens < end
        rows = _cache_rows(TABLE + batch * TS, tokens, valid, head, PAGE, HEADS)
        offsets = rows[:, None] * DIM + dims[None, :]
        mask = valid[:, None] & (dims[None, :] < DIM)
        keys = tl.load(K + offsets, mask=mask, other=0).to(tl.float32)
        values = tl.load(V + offsets, mask=mask, other=0).to(tl.float32)
        m0, z0, a0 = _update(q0, keys, values, valid, scale, m0, z0, a0)
        m1, z1, a1 = _update(q1, keys, values, valid, scale, m1, z1, a1)
    row0 = ((batch * HEADS + head) * 2) * SPLITS + part
    row1 = row0 + SPLITS
    tl.store(OUT + row0 * DIM + dims, a0 / tl.maximum(1., z0), mask=dims < DIM)
    tl.store(OUT + row1 * DIM + dims, a1 / tl.maximum(1., z1), mask=dims < DIM)
    if SPLITS > 1:
        tl.store(LSE + row0, m0 + tl.log(z0))
        tl.store(LSE + row1, m1 + tl.log(z1))


def grouped_decode(q, k, v, context, scale):
    batch, heads, dim = q.shape
    _, page, kv_heads, _ = k.shape
    assert heads == 2 * kv_heads
    table = context.block_tables
    capacity = table.size(1) * page
    split_size = max(256, triton.cdiv(capacity, 32 * 64) * 64)
    splits = triton.cdiv(capacity, split_size)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    partials = lse = out
    if splits > 1:
        partials = torch.empty((batch, heads, splits, dim), device=q.device, dtype=torch.float32)
        lse = torch.empty((batch, heads, splits), device=q.device, dtype=torch.float32)
    d = triton.next_power_of_2(dim)
    _paired_decode[(kv_heads, batch, splits)](
        q, k, v, table, context.context_lens, partials, lse, scale,
        q.stride(0), q.stride(1), table.stride(0), kv_heads, dim, page, d, 64, split_size, splits)
    if splits > 1:
        _merge[(batch * heads,)](partials, lse, out, dim, d, splits, triton.next_power_of_2(splits))
    return out
