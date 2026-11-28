from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch
from transformers import Qwen3Config

from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.context import reset_context, set_context


def write_cache_cpu(k, v, k_cache, v_cache, slots):
    k_cache.flatten(0, 1).index_copy_(0, slots.long(), k)
    v_cache.flatten(0, 1).index_copy_(0, slots.long(), v)


def prefill_context(lengths, visible, slots, pages=None):
    query_cu = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    key_cu = torch.tensor((0, *visible), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    host = tuple(zip(query_cu.tolist()[:-1], query_cu.tolist()[1:], visible))
    set_context(True, query_cu, key_cu, max(lengths), max(visible), torch.tensor(slots),
                block_tables=None if pages is None else torch.tensor(pages), host_seqlens=host)


class QwenPrefillTailTest(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.enterContext(patch("nanovllm.layers.attention.store_kvcache", write_cache_cpu))
        self.enterContext(patch.object(torch._dynamo.config, "disable", True))
        config = Qwen3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                             max_position_embeddings=64, vocab_size=48)
        with patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.get_world_size", return_value=1):
            self.model = Qwen3ForCausalLM(config).eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(52)
            for parameter in self.model.parameters():
                parameter.uniform_(.8, 1.2) if parameter.ndim == 1 else parameter.normal_(std=.1)
        for layer in self.model.model.layers:
            attn = layer.self_attn.attn
            attn.set_backend("reference")
            attn.k_cache = torch.zeros(4, 8, 2, 4)
            attn.v_cache = torch.zeros_like(attn.k_cache)
        self.reference = deepcopy(self.model)

    def assert_caches_equal(self):
        for actual, expected in zip(self.model.model.layers, self.reference.model.layers):
            for field in ("k_cache", "v_cache"):
                torch.testing.assert_close(getattr(actual.self_attn.attn, field),
                                           getattr(expected.self_attn.attn, field), rtol=0, atol=0)

    @torch.inference_mode()
    def test_partial_prefill_persists_every_layer_and_skips_last_outputs(self):
        prefill_context((2, 3), (2, 3), (8, 9, 0, 1, 2))
        ids, positions = torch.tensor([1, 2, 3, 4, 5]), torch.tensor([0, 1, 0, 1, 2])
        self.reference(ids, positions)
        last = self.model.model.layers[-1]
        with (patch.object(last.self_attn.attn, "sdpa_prefill", side_effect=AssertionError),
              patch.object(last.self_attn.o_proj, "forward", side_effect=AssertionError),
              patch.object(last.mlp, "forward", side_effect=AssertionError),
              patch.object(self.model.model.norm, "forward", side_effect=AssertionError)):
            self.assertIsNone(self.model(ids, positions, cache_only=True))
        self.assert_caches_equal()
        prefill_context((2, 1), (4, 4), (10, 11, 3), [[1], [0]])
        ids, positions = torch.tensor([6, 7, 8]), torch.tensor([2, 3, 3])
        logits = self.model.compute_logits(self.model(ids, positions))
        reference = self.reference.compute_logits(self.reference(ids, positions))
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        self.assert_caches_equal()
