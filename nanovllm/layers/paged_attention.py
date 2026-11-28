"""Dense Qwen GQA over paged floating-point KV."""

import torch
import triton
import triton.language as tl


@triton.jit
def _cache_rows(table, tokens, valid, kv_head, PAGE: tl.constexpr, KV_HEADS: tl.constexpr):
    page = tl.load(table + tokens // PAGE, mask=valid, other=0)
    return ((page * PAGE + tokens % PAGE) * KV_HEADS + kv_head).to(tl.int64)


@triton.jit
def _decode(Q, K, V, TABLE, LENS, OUT, LSE, scale,
            Q_BATCH: tl.constexpr, Q_HEAD: tl.constexpr, TABLE_STRIDE: tl.constexpr,
            HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr,
            D: tl.constexpr, TILE: tl.constexpr, SPLIT_SIZE: tl.constexpr, SPLITS: tl.constexpr):
    head = tl.program_id(0)
    batch = tl.program_id(1)
    part = tl.program_id(2)
    length = tl.load(LENS + batch)
    start = part * SPLIT_SIZE
    end = tl.minimum(length, start + SPLIT_SIZE)
    dims = tl.arange(0, D)
    query = tl.load(Q + batch * Q_BATCH + head * Q_HEAD + dims, mask=dims < DIM, other=0).to(tl.float32)
    table = TABLE + batch * TABLE_STRIDE
    maximum = -float("inf")
    normalizer = 0.
    acc = tl.full((D,), 0, tl.float32)
    for base in range(start, end, TILE):
        tokens = base + tl.arange(0, TILE)
        valid = tokens < end
        rows = _cache_rows(table, tokens, valid, head // (HEADS // KV_HEADS), PAGE, KV_HEADS)
        offsets = rows[:, None] * DIM + dims[None, :]
        mask = valid[:, None] & (dims[None, :] < DIM)
        keys = tl.load(K + offsets, mask=mask, other=0).to(tl.float32)
        values = tl.load(V + offsets, mask=mask, other=0).to(tl.float32)
        scores = tl.sum(keys * query[None, :], 1) * scale
        scores = tl.where(valid, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, 0))
        rescale = tl.exp(maximum - next_max)
        weights = tl.exp(scores - next_max)
        normalizer = normalizer * rescale + tl.sum(weights, 0)
        acc = acc * rescale + tl.sum(weights[:, None] * values, 0)
        maximum = next_max
    row = (batch * HEADS + head) * SPLITS + part
    tl.store(OUT + row * DIM + dims, acc / tl.maximum(normalizer, 1.), mask=dims < DIM)
    if SPLITS > 1:
        tl.store(LSE + row, maximum + tl.log(normalizer))


@triton.jit
def _merge(PARTIALS, LSE, OUT, DIM: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr,
           S: tl.constexpr):
    row = tl.program_id(0)
    parts = tl.arange(0, S)
    dims = tl.arange(0, D)
    lse = tl.load(LSE + row * SPLITS + parts, mask=parts < SPLITS, other=-float("inf"))
    max_lse = tl.max(lse, 0)
    # Inactive rows in a captured CUDA graph have length zero.
    weights = tl.exp(lse - tl.where(max_lse == -float("inf"), 0., max_lse))
    values = tl.load(PARTIALS + ((row * SPLITS + parts[:, None]) * DIM + dims[None, :]),
                     mask=(parts[:, None] < SPLITS) & (dims[None, :] < DIM), other=0)
    result = tl.sum(values * weights[:, None], 0) / tl.maximum(tl.sum(weights, 0), 1.)
    tl.store(OUT + row * DIM + dims, result, mask=dims < DIM)


def paged_decode(q, k_cache, v_cache, context, scale, *, split=True):
    batch, heads, dim = q.shape
    _, page, kv_heads, _ = k_cache.shape
    table = context.block_tables
    capacity = table.size(1) * page
    # Cap the reduction width even when a graph reserves a very long block table.
    split_size = max(256, triton.cdiv(capacity, 32 * 64) * 64) if split else capacity
    splits = triton.cdiv(capacity, split_size)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    partials = out
    lse = out
    if splits > 1:
        partials = torch.empty((batch, heads, splits, dim), device=q.device, dtype=torch.float32)
        lse = torch.empty((batch, heads, splits), device=q.device, dtype=torch.float32)
    _decode[(heads, batch, splits)](
        q, k_cache, v_cache,
        table, context.context_lens, partials, lse, scale,
        q.stride(0), q.stride(1), table.stride(0), heads, kv_heads, dim, page,
        triton.next_power_of_2(dim), 32, split_size, splits)
    if splits > 1:
        _merge[(batch * heads,)](partials, lse, out, dim, triton.next_power_of_2(dim),
                                 splits, triton.next_power_of_2(splits))
    return out


@triton.jit
def _prefill(Q, K, V, TABLE, CU_Q, CU_K, OUT, scale,
             Q_TOKEN: tl.constexpr, Q_HEAD: tl.constexpr, TABLE_STRIDE: tl.constexpr,
             HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr,
             D: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    qstart = tl.load(CU_Q + batch)
    qlen = tl.load(CU_Q + batch + 1) - qstart
    if tile * M >= qlen:
        return
    klen = tl.load(CU_K + batch + 1) - tl.load(CU_K + batch)
    prefix = klen - qlen
    queries = tile * M + tl.arange(0, M)
    dims = tl.arange(0, D)
    q_offset = (qstart + queries)[:, None] * Q_TOKEN + head * Q_HEAD + dims[None, :]
    query = tl.load(Q + q_offset, mask=(queries[:, None] < qlen) & (dims[None, :] < DIM), other=0)
    acc = tl.full((M, D), 0, tl.float32)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    normalizer = tl.full((M,), 0, tl.float32)
    end = tl.minimum(klen, prefix + (tile + 1) * M)
    for base in range(0, end, N):
        tokens = base + tl.arange(0, N)
        valid = tokens < end
        rows = _cache_rows(TABLE + batch * TABLE_STRIDE, tokens, valid, head // (HEADS // KV_HEADS), PAGE, KV_HEADS)
        offsets = rows[:, None] * DIM + dims[None, :]
        mask = valid[:, None] & (dims[None, :] < DIM)
        keys = tl.load(K + offsets, mask=mask, other=0)
        values = tl.load(V + offsets, mask=mask, other=0)
        scores = tl.dot(query, tl.trans(keys)) * scale
        scores = tl.where(valid[None, :] & (tokens[None, :] <= prefix + queries[:, None]), scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        correction = tl.exp(maximum - next_max)
        weights = tl.exp(scores - next_max[:, None])
        normalizer = normalizer * correction + tl.sum(weights, 1)
        acc = acc * correction[:, None] + tl.dot(weights.to(query.dtype), values)
        maximum = next_max
    out_offset = ((qstart + queries)[:, None] * HEADS + head) * DIM + dims[None, :]
    tl.store(OUT + out_offset, acc / normalizer[:, None], mask=(queries[:, None] < qlen) & (dims[None, :] < DIM))


def paged_prefill(q, k_cache, v_cache, context, scale):
    _, heads, dim = q.shape
    _, page, kv_heads, _ = k_cache.shape
    table = context.block_tables
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(context.max_seqlen_q, 32), heads, table.size(0))
    _prefill[grid](q, k_cache, v_cache,
                   table, context.cu_seqlens_q, context.cu_seqlens_k, out, scale,
                   q.stride(0), q.stride(1), table.stride(0), heads, kv_heads, dim, page,
                   max(16, triton.next_power_of_2(dim)), 32, 64)
    return out
