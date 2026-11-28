import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.decode_lookahead import DecodeLookahead
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import get_context, reset_context


class DecodeLookaheadTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        self.seqs = [Sequence([3] * 253), Sequence([5] * 252)]
        self.owner = SimpleNamespace(blocks=[SimpleNamespace(ref_count=1, hash=-1) for _ in range(2)])
        for i, seq in enumerate(self.seqs):
            seq.is_prefill = False
            seq.block_table = [i]
            seq.num_cached_tokens = len(seq) - 1
            seq.num_scheduled_tokens = 1
            seq.max_tokens = 16
            seq.ignore_eos = False
        self.stream = Mock()
        self.runner = SimpleNamespace(rank=0, kv_cache=object(), grouped_decode_limit=0,
                                      graph_bs=[1, 2], graphs={2: Mock()})
        self.runner.graph_vars = {
            "input_ids": torch.tensor([3, 5]), "positions": torch.tensor([252, 251]),
            "slot_mapping": torch.tensor([252, 507]), "context_lens": torch.tensor([253, 252]),
            "block_tables": torch.tensor([[0, -1], [1, -1]])}
        self.ahead = DecodeLookahead.__new__(DecodeLookahead)
        self.ahead.host_ids = torch.zeros(2, dtype=torch.long)
        self.ahead.ids_ready, self.ahead.forward_done = Mock(), Mock()
        self.ahead.stream = None
        self.ahead.rows, self.ahead.owner, self.ahead.cache = (), None, None
        self._stream_patch = patch.object(torch.cuda, "current_stream", return_value=self.stream)
        self._stream_patch.start()
        self.addCleanup(self._stream_patch.stop)

    def launch_and_advance(self):
        order = []
        self.ahead.ids_ready.record.side_effect = lambda _: order.append("ids-ready")
        self.runner.graphs[2].replay.side_effect = lambda: order.append("graph")
        self.ahead.forward_done.record.side_effect = lambda _: order.append("forward-done")
        self.ahead.ids_ready.synchronize.side_effect = lambda: order.append("current-ids-collected")
        ids = self.ahead.launch(torch.tensor([11, 13]), self.seqs, self.owner, self.runner)
        self.assertEqual(order, ["ids-ready", "graph", "forward-done", "current-ids-collected"])
        self.ahead.forward_done.synchronize.assert_not_called()
        for seq, token in zip(self.seqs, ids):
            seq.num_cached_tokens += 1
            seq.append_token(token)
        return ids

    def test_real_eos_policy_and_dynamic_sampling(self):
        self.assertTrue(self.ahead.can_launch(self.seqs, self.owner, 256))
        self.assertEqual(self.launch_and_advance(), [11, 13])
        self.seqs[0].temperature = .25
        self.assertTrue(self.ahead.take(self.seqs, self.owner, self.runner))
        self.assertEqual(get_context().slot_mapping.tolist(), [253, 508])
        self.assertEqual(get_context().context_lens.tolist(), [254, 253])
        self.assertFalse(self.ahead.take(self.seqs, self.owner, self.runner))

    def test_invalidate_new_arrival_reordered_rows_replaced_pages_or_cache(self):
        self.launch_and_advance()
        state = (self.ahead.stream, self.ahead.rows, self.ahead.owner, self.ahead.cache)
        cache = self.runner.kv_cache
        for reason in ("arrival", "order", "page", "token", "cache", "EOS", "scheduler"):
            with self.subTest(reason=reason):
                # Restore an independently launched state for each kind of miss.
                self.ahead.stream, self.ahead.rows, self.ahead.owner, self.ahead.cache = state
                self.runner.kv_cache = cache
                self.seqs[0].last_token = 11
                rows, owner = self.seqs, self.owner
                if reason == "arrival": owner = None
                if reason == "order": rows = list(reversed(rows))
                if reason == "page": rows[0].block_table[0] = 1
                if reason == "token": rows[0].last_token = 9
                if reason == "cache": self.runner.kv_cache = object()
                if reason == "EOS": rows = rows[1:]
                if reason == "scheduler": owner = SimpleNamespace(blocks=owner.blocks)
                new_stream = Mock()
                with patch.object(torch.cuda, "current_stream", return_value=new_stream):
                    self.assertFalse(self.ahead.take(rows, owner, self.runner))
                new_stream.wait_event.assert_called_once_with(self.ahead.forward_done)
                self.seqs[0].block_table[0] = 0

    def test_full_page_shared_page_and_token_limit_fallback(self):
        with patch.object(self.seqs[0], "max_tokens", 1):
            self.assertFalse(self.ahead.can_launch(self.seqs, self.owner, 256))
        for key, value in (("hash", 42), ("ref_count", 2)):
            with patch.object(self.owner.blocks[0], key, value):
                self.assertFalse(self.ahead.can_launch(self.seqs, self.owner, 256))
        for _ in range(3):
            self.seqs[0].append_token(7)
        self.assertFalse(self.ahead.can_launch(self.seqs, self.owner, 256))

    def test_registered_sampler_hook_falls_back_and_runs_once(self):
        class FirstToken(torch.nn.Module):
            def forward(self, logits, temperatures):
                return logits[:, 0].long()
        runner = ModelRunner.__new__(ModelRunner)
        runner.decode_lookahead = Mock()
        runner.decode_lookahead.take.return_value = False
        runner.sampler = FirstToken()
        runner.model = SimpleNamespace(lm_head=torch.nn.Identity())
        runner.rank, runner.block_size, runner.graph_bs = 0, 256, [1, 2]
        runner.prepare_decode = Mock(return_value=(None, None))
        runner.prepare_sample = Mock(return_value=torch.ones(2))
        runner.run_model = Mock(return_value=torch.tensor([[10], [15]]))
        hook = Mock(side_effect=lambda module, args, result: result + 7)
        runner.sampler.register_forward_hook(hook)
        self.assertEqual(runner.run(self.seqs, False, self.owner), [17, 22])
        hook.assert_called_once()
        runner.decode_lookahead.take.assert_called_once_with(self.seqs, None, runner)
        runner.decode_lookahead.launch.assert_not_called()
