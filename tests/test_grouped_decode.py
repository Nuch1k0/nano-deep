import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.grouped_decode import grouped_decode, grouped_decode_limit, use_grouped_decode
from nanovllm.layers.paged_attention import paged_decode
from nanovllm.utils.context import Context, get_context, reset_context


class GroupedRoutingTest(unittest.TestCase):
    def test_device_model_and_available_context(self):
        model = SimpleNamespace(model_type="qwen3", hidden_size=1024, num_hidden_layers=28, intermediate_size=3072,
                                num_attention_heads=16, num_key_value_heads=8, head_dim=128, attention_bias=False)
        config = SimpleNamespace(hf_config=model, fuse_qk_rope=True, attention_backend="hybrid",
                                 tensor_parallel_size=1, kvcache_block_size=256, num_kvcache_blocks=128, max_model_len=32768)
        gpu = SimpleNamespace(major=12, minor=0, name="NVIDIA GeForce RTX 5060 Laptop GPU")
        def limit(backend="hybrid", weight=torch.bfloat16, cache=torch.bfloat16):
            return grouped_decode_limit(config, gpu, backend, weight, cache)
        self.assertEqual(limit(), 8192)
        for obj, changes in ((config, {"fuse_qk_rope": False, "tensor_parallel_size": 2, "kvcache_block_size": 512}),
                             (model, {"hidden_size": 2048, "num_key_value_heads": 4, "head_dim": 64}),
                             (gpu, {"major": 9, "name": "NVIDIA GeForce RTX 5090"})):
            for key, value in changes.items():
                with self.subTest(key=key), patch.object(obj, key, value):
                    self.assertEqual(limit(), 0)
        self.assertEqual(limit(weight=torch.float16), 0)
        self.assertEqual(limit(cache=torch.float16), 0)
        self.assertEqual(limit(backend="paged"), 0)
        with patch.object(config, "attention_backend", "auto"):
            self.assertEqual(limit(backend="flash"), 8192)
            self.assertEqual(limit(backend="paged"), 0)
        with patch.object(config, "num_kvcache_blocks", 12):
            self.assertFalse(use_grouped_decode(limit(), [3073]))
        self.assertFalse(use_grouped_decode(8192, []))

    def test_eager_and_graph_use_current_sequence_length(self):
        # Host-only execution of normal metadata preparation and graph selection.
        # Include both transitions, batch padding and a decode that follows a 8192-token prompt.
        runner = ModelRunner.__new__(ModelRunner)
        runner.grouped_decode_limit = 8192
        runner.block_size = 256
        runner.config = SimpleNamespace(skip_partial_prefill_logits=False)
        runner.graph_bs = [1, 4]
        runner.graphs = {b: Mock() for b in runner.graph_bs}
        runner.grouped_graph = Mock()
        runner.graph_vars = {"input_ids": torch.zeros(4), "positions": torch.zeros(4), "slot_mapping": torch.zeros(4),
                             "context_lens": torch.zeros(4), "block_tables": torch.zeros(4, 64),
                             "outputs": torch.zeros(4, 7)}
        runner.model = Mock()
        runner.model.compute_logits.side_effect = lambda x: x
        cpu_tensor = torch.tensor
        def host_tensor(data, **kwargs):
            kwargs.pop("pin_memory", None)
            return cpu_tensor(data, **kwargs)
        self.addCleanup(reset_context)
        with patch.object(torch, "tensor", side_effect=host_tensor), patch.object(torch.Tensor, "cuda", lambda x, **kw: x):
            for lengths, expected in (([2049], False), ([3072], False), ([3073], True), ([4097], True),
                                      ([8192], True), ([8193], False), ([3073, 1, 513], False)):
                seqs = [Sequence([0] * n) for n in lengths]
                for seq in seqs:
                    seq.block_table = list(range(seq.num_blocks))
                ids, pos = runner.prepare_decode(seqs)
                self.assertEqual(get_context().grouped_decode, expected)
                runner.enforce_eager = True
                runner.model.side_effect = lambda ids, pos: torch.tensor(get_context().grouped_decode)
                self.assertEqual(runner.run_model(ids, pos, False).item(), expected)
                runner.enforce_eager = False
                for graph in [*runner.graphs.values(), runner.grouped_graph]:
                    graph.reset_mock()
                runner.run_model(ids, pos, False)
                native = runner.graphs[1 if len(lengths) == 1 else 4]
                self.assertEqual(native.replay.call_count, int(not expected))
                self.assertEqual(runner.grouped_graph.replay.call_count, int(expected))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class GroupedDecodeTest(unittest.TestCase):
    def test_calibration_range_matches_dense_attention(self):
        torch.manual_seed(909)
        page, kv_heads, dim = 256, 8, 128
        shape = (33, page, kv_heads, dim)
        k, v = (torch.randn(shape, dtype=torch.bfloat16, device="cuda") for _ in range(2))
        q = torch.randn(1, 16, dim, device="cuda", dtype=torch.bfloat16)
        # Use the same graph table width as the production 32K model cap.
        table = torch.full((1, 128), -1, device="cuda", dtype=torch.int32)
        table[0, :32] = torch.randperm(33, device="cuda", dtype=torch.int32)[:32]
        ctx = Context(context_lens=table.new_zeros(1), block_tables=table)
        scale = dim ** -.5
        grouped_decode(q, k, v, ctx, scale)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = grouped_decode(q, k, v, ctx, scale)
        for length in (0, 3073, 3119, 6141, 8192):
            ctx.context_lens.fill_(length)
            graph.replay()
            if length == 0:
                torch.testing.assert_close(out, torch.zeros_like(q))
                continue
            pages = table[0, :(length + page - 1) // page]
            keys, values = (x[pages].flatten(0, 1)[:length].float() for x in (k, v))
            logits = torch.einsum("hgd,thd->hgt", q.float().view(kv_heads, 2, dim), keys) * scale
            ref = torch.einsum("hgt,thd->hgd", logits.softmax(-1), values).reshape_as(q)
            torch.testing.assert_close(out.float(), ref, rtol=.008, atol=.001)

    def test_shared_pages_padding_and_changes_in_graph(self):
        torch.manual_seed(816)
        heads, dim, page = 3, 96, 256
        shape = (7, page, heads, dim)
        k, v = (torch.randn(shape, dtype=torch.bfloat16, device="cuda") for _ in range(2))
        table = torch.tensor([[2, 1, 6, 0], [2, 4, 3, -1], [5, -1, -1, -1]], dtype=torch.int32, device="cuda")
        q = torch.randn((3, 2 * heads + 1, dim), device="cuda", dtype=torch.bfloat16)[:, :2 * heads]
        lengths = table.new_tensor([793, 518, 0])
        ctx = Context(block_tables=table, context_lens=lengths)
        scale = dim ** -.5
        grouped_decode(q, k, v, ctx, scale)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = grouped_decode(q, k, v, ctx, scale)
        for lens in ([793, 518, 0], [9, 273, 159]):
            lengths.copy_(table.new_tensor(lens))
            graph.replay()
            ref = paged_decode(q, k, v, ctx, scale)
            torch.testing.assert_close(out, ref, rtol=.009, atol=.001)
