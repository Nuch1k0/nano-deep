import unittest

import torch

from nanovllm.layers.attention import Attention
from nanovllm.layers.paged_attention import paged_decode, paged_prefill
from nanovllm.utils.context import Context


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PagedAttentionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1701)
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.page, self.heads, self.kv_heads, self.dim = 256, 8, 2, 128
        self.scale = self.dim ** -0.5
        shape = (8, self.page, self.kv_heads, self.dim)
        self.k = torch.randn(shape, device=self.device, dtype=self.dtype)
        self.v = torch.randn_like(self.k)
        self.table = self.ints([[3, 0, 6], [7, 2, -1], [1, -1, -1]])

    def ints(self, values):
        return torch.tensor(values, device=self.device, dtype=torch.int32)

    def reference(self, q, batch, length):
        if length == 0:
            return torch.zeros_like(q)
        count = (length + self.page - 1) // self.page
        pages = self.table[batch, :count]
        keys = self.k[pages].flatten(0, 1)[:length].float()
        values = self.v[pages].flatten(0, 1)[:length].float()
        groups = self.heads // self.kv_heads
        keys = keys.repeat_interleave(groups, dim=1)
        values = values.repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q.float(), keys) * self.scale
        positions = torch.arange(length, device=self.device)
        queries = torch.arange(q.size(0), device=self.device) + length - q.size(0)
        scores.masked_fill_(positions[None, :] > queries[:, None], -float("inf"))
        return torch.einsum("hqk,khd->qhd", scores.softmax(-1), values).to(q.dtype)

    def test_decode_split_replay_and_padding(self):
        q = torch.randn((3, self.heads, self.dim), device=self.device, dtype=self.dtype)
        lengths = [597, 311, 0]
        ctx = Context(context_lens=self.ints(lengths), block_tables=self.table)
        expected = torch.cat([self.reference(q[i:i+1], i, length) for i, length in enumerate(lengths)])
        for split in (False, True):
            out = paged_decode(q, self.k, self.v, ctx, self.scale, split=split)
            torch.testing.assert_close(out, expected, atol=0.004, rtol=0.02)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = paged_decode(q, self.k, self.v, ctx, self.scale)
        lengths = [512, 1, 37]
        ctx.context_lens.copy_(self.ints(lengths))
        graph.replay()
        expected = torch.cat([self.reference(q[i:i+1], i, length) for i, length in enumerate(lengths)])
        torch.testing.assert_close(out, expected, atol=0.004, rtol=0.02)

    def test_ragged_prefix_causality(self):
        lengths = [577, 281, 31]
        chunks = [41, 17, 31]
        q = torch.randn((sum(chunks), self.heads, self.dim), device=self.device, dtype=self.dtype)
        starts = [0, chunks[0], chunks[0] + chunks[1], sum(chunks)]
        key_starts = [0, lengths[0], lengths[0] + lengths[1], sum(lengths)]
        host_lengths = tuple(zip(starts, starts[1:], lengths))
        ctx = Context(is_prefill=True, cu_seqlens_q=self.ints(starts), cu_seqlens_k=self.ints(key_starts),
                      max_seqlen_q=max(chunks), max_seqlen_k=max(lengths), block_tables=self.table,
                      host_seqlens=host_lengths)
        expected = torch.cat([self.reference(q[start:end], i, length)
                              for i, (start, end, length) in enumerate(host_lengths)])
        out = paged_prefill(q, self.k, self.v, ctx, self.scale)
        torch.testing.assert_close(out, expected, atol=0.006, rtol=0.03)
        attention = Attention(self.heads, self.dim, self.scale, self.kv_heads)
        attention.k_cache, attention.v_cache = self.k, self.v
        out = attention.sdpa_prefill(q, self.k, self.v, ctx)
        torch.testing.assert_close(out, expected, atol=0.006, rtol=0.03)

if __name__ == "__main__":
    unittest.main()
