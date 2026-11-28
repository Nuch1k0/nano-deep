import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class TestLastPrefixPage(unittest.TestCase):
    @patch.object(Sequence, "block_size", 4)
    def test_shared_full_tail_is_read_only_and_decode_uses_private_pages(self):
        cfg = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=8, eos=-1,
                              kvcache_block_size=4, num_kvcache_blocks=4, reuse_last_prefix_page=True)
        sched = Scheduler(cfg)
        source = Sequence(list(range(8)), SamplingParams(max_tokens=3))
        sched.add(source)
        seqs, prefill = sched.schedule()
        sched.postprocess(seqs, [10], prefill)
        repeat = Sequence(list(range(8)), SamplingParams(max_tokens=3))
        sched.add(repeat)
        seqs, prefill = sched.schedule()
        self.assertEqual(seqs, [repeat])
        self.assertTrue(prefill)
        self.assertEqual(repeat.num_scheduled_tokens, 1)
        self.assertEqual(repeat.num_cached_tokens, 7)
        self.assertTrue(pickle.loads(pickle.dumps(repeat)).replay_cached_token)
        self.assertEqual(source.block_table, repeat.block_table)
        self.assertEqual(len(sched.block_manager.used_block_ids), 2)
        sched.postprocess(seqs, [11], prefill)
        self.assertFalse(repeat.replay_cached_token)
        seqs, prefill = sched.schedule()
        self.assertFalse(prefill)
        self.assertNotEqual(source.block_table[-1], repeat.block_table[-1])
        self.assertEqual(len(sched.block_manager.used_block_ids), 4)

    @patch.object(Sequence, "block_size", 4)
    def test_partial_and_disabled_paths_keep_private_tails(self):
        for enabled, length, hits in [(False, 8, 1), (True, 7, 1), (True, 8, 2)]:
            manager = BlockManager(3, 4, reuse_last_prefix_page=enabled)
            source = Sequence(list(range(length)))
            manager.allocate(source, 0)
            source.num_scheduled_tokens = length
            manager.hash_blocks(source)
            manager.deallocate(source)
            seq = Sequence(list(range(length)))
            self.assertEqual(manager.can_allocate(seq), hits)
            manager.allocate(seq, hits)
            self.assertEqual(seq.replay_cached_token, enabled and length == 8)


if __name__ == "__main__":
    unittest.main()
