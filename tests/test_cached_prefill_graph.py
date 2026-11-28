import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence


class CachedPrefillGraphTest(unittest.TestCase):
    def setUp(self):
        runner = self.runner = ModelRunner.__new__(ModelRunner)
        runner.enforce_eager, runner.world_size, runner.rank, runner.block_size = False, 1, 0, 256
        runner.config = SimpleNamespace(hf_config=SimpleNamespace(dtype=torch.bfloat16),
                                        num_kvcache_blocks=32, skip_partial_prefill_logits=True)
        runner.grouped_decode_limit = 0
        runner.graph_bs = [1, 4, 8]
        runner.graphs = {n: Mock() for n in runner.graph_bs}
        runner.graph_vars = dict(input_ids=torch.zeros(8), positions=torch.zeros(8),
                                 slot_mapping=torch.zeros(8), context_lens=torch.zeros(8),
                                 block_tables=torch.zeros(8, 16), outputs=torch.arange(8).reshape(8, 1))
        runner.model = SimpleNamespace(compute_logits=lambda outputs: outputs)
        runner.sampler = lambda logits, temperatures: logits[:, 0]

    @staticmethod
    def last_query(length=1024, *, replay=True):
        seq = Sequence([9] * (length - 1) + [17])
        seq.replay_cached_token = replay
        seq.num_cached_tokens = length - 1
        seq.num_scheduled_tokens = 1
        seq.block_table = [9, 3, 7, 1, 4][:seq.num_blocks]
        return seq

    def test_public_run_preserves_scheduler_prefill_and_shared_pages(self):
        cpu_tensor = torch.tensor

        def host_tensor(data, **kwargs):
            kwargs.pop("pin_memory", None)
            return cpu_tensor(data, **kwargs)

        with patch.object(torch, "tensor", side_effect=host_tensor), patch.object(torch.Tensor, "cuda", lambda t, **kw: t):
            runner = self.runner
            for batch, graph_batch in ((1, 1), (8, 8), (3, 4)):
                seqs = [self.last_query() for _ in range(batch)]
                if batch == 3:
                    seqs[-1] = self.last_query(1025, replay=False)
                tokens = runner.run(seqs, True)
                self.assertEqual(tokens, list(range(batch)))
                runner.graphs[graph_batch].replay.assert_called_once()
                buf = runner.graph_vars
                self.assertEqual(buf["input_ids"][:batch].tolist(), [17] * batch)
                self.assertEqual(buf["positions"][:batch].tolist(), [len(seq) - 1 for seq in seqs])
                self.assertEqual(buf["context_lens"][:graph_batch].tolist(),
                                 [len(seq) for seq in seqs] + [0] * (graph_batch - batch))
                slots = [-1 if seq.replay_cached_token else 4 * 256 for seq in seqs]
                self.assertEqual(buf["slot_mapping"][:graph_batch].tolist(), slots + [-1] * (graph_batch - batch))
                for row, seq in enumerate(seqs):
                    self.assertEqual(buf["block_tables"][row, :seq.num_blocks].tolist(), seq.block_table)
                    self.assertTrue(seq.is_prefill)
                    self.assertEqual(seq.num_cached_tokens, len(seq) - 1)

    def test_partial_chunks_invalid_pages_and_unsupported_modes_use_prefill(self):
        runner = self.runner
        full = self.last_query()
        for length in (1000, 1023):
            multi = self.last_query(length, replay=False)
            multi.num_cached_tokens = 768
            multi.num_scheduled_tokens = length - 768
            self.assertFalse(runner.can_replay_prefill_graph([full, multi]))
        for field, value in (("num_scheduled_tokens", 2), ("num_cached_tokens", 1022),
                             ("block_table", []), ("block_table", [9, 3, -1, 1]),
                             ("block_table", [9, 3, 32, 1])):
            with self.subTest(field=field, value=value), patch.object(full, field, value):
                self.assertFalse(runner.can_replay_prefill_graph([full]))
        for field, value in (("world_size", 2), ("enforce_eager", True)):
            with patch.object(runner, field, value):
                self.assertFalse(runner.can_replay_prefill_graph([full]))
        with patch.object(runner.config.hf_config, "dtype", torch.float16):
            self.assertFalse(runner.can_replay_prefill_graph([full]))
        self.assertFalse(runner.can_replay_prefill_graph([full] * 9))
        del runner.graphs
        self.assertFalse(runner.can_replay_prefill_graph([full]))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CachedPrefillGraphIntegrationTest(unittest.TestCase):
    @torch.inference_mode()
    def test_mixed_readonly_and_writable_tails_on_fragmented_pages(self):
        import atexit
        import os
        from pathlib import Path
        from random import Random

        from nanovllm import LLM, SamplingParams

        model = Path(os.environ.get("QWEN_MODEL", Path.home() / "huggingface/Qwen3-0.6B"))
        if not model.is_dir():
            self.skipTest(f"local Qwen3 checkpoint unavailable at {model}")
        engine = LLM(str(model), max_num_seqs=2, max_model_len=2048,
                     max_num_batched_tokens=1024, num_kvcache_blocks=12)
        atexit.unregister(engine.exit)
        self.addCleanup(engine.exit)
        params = SamplingParams(max_tokens=1, ignore_eos=True)
        rng = Random(4081)
        prompt = [rng.randrange(128, 12000) for _ in range(1024)]
        # Interleave an unrelated page before committing the remaining three.
        engine.generate([prompt[:256]], params, use_tqdm=False)
        engine.generate([[71] * 256], params, use_tqdm=False)
        engine.generate([prompt], params, use_tqdm=False)
        engine.add_request(prompt, params)
        engine.add_request(prompt + [49], params)
        seqs, is_prefill = engine.scheduler.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual([s.num_scheduled_tokens for s in seqs], [1, 1])
        self.assertEqual([s.replay_cached_token for s in seqs], [True, False])
        shared = seqs[0].block_table
        self.assertEqual(shared, seqs[1].block_table[:-1])
        self.assertNotEqual(shared[1], shared[0] + 1)
        runner = engine.model_runner
        self.assertTrue(runner.can_replay_prefill_graph(seqs))
        kv = runner.kv_cache
        pages = torch.tensor(shared, device=kv.device)
        private_slot = kv[:, :, seqs[1].block_table[-1], 0]
        # This distinguishable last-token V would be overwritten by a mistaken
        # writable slot even when recomputation normally produces identical bits.
        kv[1, -1, shared[-1], -1].fill_(0.125)
        def shared_bits():
            return kv.index_select(2, pages).cpu().view(torch.int16)
        original = shared_bits()
        logits = []
        def observe(_module, args, _sample):
            logits.append(args[0].float().cpu())
            return args[0].argmax(-1)
        hook = runner.sampler.register_forward_hook(observe)
        self.addCleanup(hook.remove)
        private_slot.fill_(float("nan"))
        with patch.object(runner, "can_replay_prefill_graph", return_value=False):
            runner.run(seqs, True)
        self.assertTrue(torch.equal(shared_bits(), original))
        self.assertTrue(torch.isfinite(private_slot).all().item())
        private_slot.fill_(float("nan"))
        graph = Mock(wraps=runner.graphs[2])
        with patch.dict(runner.graphs, {2: graph}):
            emitted = runner.run(seqs, True)
        graph.replay.assert_called_once()
        self.assertTrue(torch.equal(shared_bits(), original))
        self.assertTrue(torch.isfinite(private_slot).all().item())
        self.assertEqual(len(logits), 2)
        similarity = torch.nn.functional.cosine_similarity(logits[0], logits[1])
        self.assertTrue((similarity > 0.995).all().item(), similarity)
        engine.scheduler.postprocess(seqs, emitted, True)
        self.assertEqual([s.num_completion_tokens for s in seqs], [1, 1])
