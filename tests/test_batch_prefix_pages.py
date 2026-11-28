import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


def scheduler(enabled, budget=32):
    return Scheduler(SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=budget, eos=-1,
                                     kvcache_block_size=4, num_kvcache_blocks=8,
                                     reuse_last_prefix_page=False, share_batch_prefixes=enabled))


class TestBatchPrefixPages(unittest.TestCase):
    @patch.object(Sequence, "block_size", 4)
    def test_cold_peers_share_committed_page_and_independent_request_runs(self):
        prompts = [[1, 2, 3, 4, 10], [1, 2, 3, 4, 20], [6, 7, 8, 9, 5], [1, 2, 3, 4, 30]]
        for enabled in (False, True):
            sched = scheduler(enabled)
            requests = [Sequence(prompt, SamplingParams(max_tokens=3)) for prompt in prompts]
            for request in requests:
                sched.add(request)
            batch, prefill = sched.schedule()
            self.assertTrue(prefill)
            if enabled:
                self.assertEqual(batch, [requests[0], requests[2]])
                self.assertEqual(list(sched.waiting), [requests[1], requests[3]])
                sched.postprocess(batch, [11, 12], True)
                batch, prefill = sched.schedule()
                self.assertTrue(prefill)
                self.assertEqual(batch, [requests[1], requests[3]])
                self.assertEqual([r.num_scheduled_tokens for r in batch], [1, 1])
                self.assertEqual(len({requests[i].block_table[0] for i in (0, 1, 3)}), 1)
                self.assertEqual(len(sched.block_manager.used_block_ids), 6)
            else:
                self.assertEqual(batch, requests)
                self.assertEqual(len(sched.block_manager.used_block_ids), 8)

    @patch.object(Sequence, "block_size", 4)
    def test_short_and_already_distinct_prefixes_do_not_wait(self):
        sched = scheduler(True)
        requests = [Sequence(ids) for ids in ([1, 2, 3], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4])]
        for request in requests:
            sched.add(request)
        self.assertEqual(sched.schedule(), (requests, True))


if __name__ == "__main__":
    unittest.main()
