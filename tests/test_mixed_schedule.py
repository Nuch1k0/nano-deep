from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm import SamplingParams


def scheduler(blocks=12, slots=4, cadence=1):
    return Scheduler(SimpleNamespace(max_num_seqs=slots, max_num_batched_tokens=4, eos=-1,
                                     kvcache_block_size=4, num_kvcache_blocks=blocks,
                                     reuse_last_prefix_page=True, prefill_chunks_per_decode=cadence))


def request(prompt, outputs):
    return Sequence(prompt, SamplingParams(max_tokens=outputs, ignore_eos=True))


def advance(sched):
    batch, prefill = sched.schedule()
    sched.postprocess(batch, [42] * len(batch), prefill)
    return batch, prefill


@patch.object(Sequence, "block_size", 4)
class MixedScheduleTest(TestCase):
    def test_alternate_chunks_and_rotate_decode_slots(self):
        sched = scheduler(slots=1)
        left = request([1, 2], 3)
        right = request([5, 6], 3)
        long = request(list(range(15, 25)), 1)
        for seq in (left, right):
            sched.add(seq)
            self.assertEqual(advance(sched), ([seq], True))
        sched.add(long)
        expected = [(long, True), (left, False), (long, True), (right, False), (long, True)]
        for seq, prefill in expected:
            self.assertEqual(advance(sched), ([seq], prefill))
        self.assertTrue(long.is_finished)
        while not sched.is_finished():
            advance(sched)
        self.assertEqual([left.num_completion_tokens, right.num_completion_tokens], [3, 3])
        self.assertFalse(sched.block_manager.used_block_ids)

    def test_full_pool_allows_prefill_to_finish(self):
        sched = scheduler(blocks=4)
        short = request([1, 2, 3, 4], 2)
        long = request(list(range(11, 23)), 1)
        sched.add(short)
        advance(sched)
        sched.add(long)
        for _ in range(3):
            self.assertEqual(advance(sched), ([long], True))
        self.assertTrue(long.is_finished)
        self.assertEqual(advance(sched), ([short], False))
        self.assertTrue(sched.is_finished())

    def test_blocked_stream_does_not_hold_up_other_stream(self):
        sched = scheduler(blocks=5)
        blocked = request([1, 2, 3, 4], 2)
        ready = request([5], 2)
        for seq in (blocked, ready):
            sched.add(seq)
            advance(sched)
        long = request(list(range(11, 23)), 1)
        sched.add(long)
        self.assertEqual(advance(sched), ([long], True))
        self.assertEqual(advance(sched), ([ready], False))
        self.assertIn(blocked, sched.running)
        while not sched.is_finished():
            advance(sched)
        self.assertFalse(sched.block_manager.used_block_ids)

    def test_cadence_zero_one_and_three(self):
        for cadence, expected in ((0, "PPPPP"), (1, "PDPDPDPDP"), (3, "PPPDPP")):
            with self.subTest(cadence=cadence):
                sched = scheduler(blocks=16, cadence=cadence)
                short = request([1, 2], 12)
                long = request(list(range(20, 40)), 1)
                sched.add(short)
                advance(sched)
                sched.add(long)
                for kind in expected:
                    self.assertEqual(advance(sched), ([long], True) if kind == "P" else ([short], False))
                self.assertTrue(long.is_finished)
                self.assertIsNone(sched._prefill_streak[0])

    def test_switching_request_starts_a_new_streak(self):
        sched = scheduler(blocks=20, cadence=2)
        short = request([1], 10)
        first = request(list(range(20, 40)), 1)
        second = request(list(range(50, 66)), 1)
        sched.add(short)
        advance(sched)
        sched.add(first)
        for _ in range(2):
            self.assertEqual(advance(sched), ([first], True))
        # Simulate a new queue head, as can happen after preemption.
        sched.waiting.appendleft(second)
        for _ in range(2):
            self.assertEqual(advance(sched), ([second], True))
        self.assertEqual(advance(sched), ([short], False))

    def test_idle_chunks_do_not_count_against_later_competition(self):
        sched = scheduler(blocks=20, cadence=2)
        long = request(list(range(20, 40)), 1)
        sched.add(long)
        for _ in range(2):
            self.assertEqual(advance(sched), ([long], True))
        self.assertEqual(sched._prefill_streak, (None, 0))

    def test_blocked_decode_opportunity_starts_another_prefill_window(self):
        sched = scheduler(blocks=6, cadence=2)
        short = request(list(range(4)), 4)
        long = request(list(range(10, 30)), 1)
        sched.add(short)
        advance(sched)
        sched.add(long)
        for _ in range(2):
            self.assertEqual(advance(sched), ([long], True))
        with patch.object(sched.block_manager, "can_append", wraps=sched.block_manager.can_append) as can_append:
            self.assertEqual(advance(sched), ([long], True))
            self.assertEqual(advance(sched), ([long], True))
            can_append.assert_called_once_with(short)
        self.assertEqual(advance(sched), ([long], True))
        self.assertEqual(advance(sched), ([short], False))

    def test_cadence_rejects_negative_and_fractional_values(self):
        for value in (-1, 2.5):
            with self.assertRaisesRegex(ValueError, "prefill_chunks_per_decode"):
                Config(".", prefill_chunks_per_decode=value)
