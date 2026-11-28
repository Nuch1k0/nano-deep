import unittest
from unittest.mock import Mock

from nanovllm import SamplingParams
from nanovllm.engine.llm_engine import LLMEngine


class ContextBudgetTest(unittest.TestCase):
    def setUp(self):
        self.engine = LLMEngine.__new__(LLMEngine)
        self.engine.max_context_len = 512
        self.engine.scheduler = Mock()

    def test_no_room_for_prompt_and_output(self):
        for size in (0, 512, 513):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.engine.add_request([1] * size, SamplingParams())
        self.engine.scheduler.add.assert_not_called()

    def test_cap_generation_at_available_positions(self):
        params = SamplingParams(max_tokens=4)
        for size, expected in ((510, 2), (511, 1), (3, 4)):
            self.engine.add_request([1] * size, params)
            request = self.engine.scheduler.add.call_args.args[0]
            self.assertEqual(request.max_tokens, expected)
        self.assertEqual(params.max_tokens, 4)
