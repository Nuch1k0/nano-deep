"""Fused per-head Qwen Q/K RMSNorm and split-half rotary embedding."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _transform(X, W, cos, sin, token, tile, epsilon,
               HEADS: tl.constexpr, HALF: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
               H: tl.constexpr, D: tl.constexpr, ROUND_NORM: tl.constexpr):
    heads = tile * H + tl.arange(0, H)
    lanes = tl.arange(0, D)
    valid = (heads[:, None] < HEADS) & (lanes[None, :] < HALF)
    base = X + token.to(tl.int64) * S0 + heads[:, None] * S1 + lanes[None, :] * S2
    left = tl.load(base, mask=valid, other=0).to(tl.float32)
    right = tl.load(base + HALF * S2, mask=valid, other=0).to(tl.float32)
    variance = tl.sum(left * left + right * right, 1) / (2 * HALF)
    inv_rms = libdevice.rsqrt(variance + epsilon)
    left, right = left * inv_rms[:, None], right * inv_rms[:, None]
    dtype: tl.constexpr = X.dtype.element_ty
    if ROUND_NORM:
        left = left.to(dtype).to(tl.float32)
        right = right.to(dtype).to(tl.float32)
    wl = tl.load(W + lanes, mask=lanes < HALF, other=0).to(tl.float32)
    wr = tl.load(W + HALF + lanes, mask=lanes < HALF, other=0).to(tl.float32)
    # The materialized output of the upstream RMSNorm is already in model dtype.
    left = (left * wl[None, :]).to(dtype).to(tl.float32)
    right = (right * wr[None, :]).to(dtype).to(tl.float32)
    tl.store(base, left * cos[None, :] - right * sin[None, :], mask=valid)
    tl.store(base + HALF * S2, right * cos[None, :] + left * sin[None, :], mask=valid)


@triton.jit
def _qk_rope(Q, K, QW, KW, POS, CACHE, epsilon,
             QH: tl.constexpr, KH: tl.constexpr, HALF: tl.constexpr,
             QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
             KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
             PS: tl.constexpr, CS: tl.constexpr, NUM_POS: tl.constexpr,
             H: tl.constexpr, D: tl.constexpr, ROUND_NORM: tl.constexpr):
    token = tl.program_id(0)
    tile = tl.program_id(1)
    pos = tl.load(POS + token * PS).to(tl.int64)
    pos = tl.where(pos < 0, pos + NUM_POS, pos)
    lanes = tl.arange(0, D)
    cos = tl.load(CACHE + pos * CS + lanes, mask=lanes < HALF, other=0).to(tl.float32)
    sin = tl.load(CACHE + pos * CS + HALF + lanes, mask=lanes < HALF, other=0).to(tl.float32)
    q_tiles: tl.constexpr = triton.cdiv(QH, H)
    if tile < q_tiles:
        _transform(Q, QW, cos, sin, token, tile, epsilon, QH, HALF, QS0, QS1, QS2, H, D, ROUND_NORM)
    else:
        _transform(K, KW, cos, sin, token, tile - q_tiles, epsilon, KH, HALF, KS0, KS1, KS2, H, D, ROUND_NORM)


def fused_qk_rms_rope(q, k, q_weight, k_weight, positions, cos_sin_cache, eps, round_norm=False):
    """Transform private Q/K projection views in place and leave V's lanes untouched."""
    tokens, heads, dim = q.shape
    assert dim % 2 == 0 and k.size(2) == dim and k.size(0) == positions.numel() == tokens
    head_tile = 4 if tokens >= 32 else 1
    kv_heads = k.size(1)
    grid = (tokens, triton.cdiv(heads, head_tile) + triton.cdiv(kv_heads, head_tile))
    _qk_rope[grid](q, k, q_weight, k_weight, positions, cos_sin_cache, eps, heads, kv_heads, dim // 2,
                   *q.stride(), *k.stride(), positions.stride(0), cos_sin_cache.stride(0), cos_sin_cache.size(0),
                   head_tile, triton.next_power_of_2(dim // 2), round_norm,
                   num_warps=4 if head_tile > 1 else 1, enable_fp_fusion=False)
    return q, k
