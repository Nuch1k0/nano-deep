from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.share_batch_prefixes = getattr(config, "share_batch_prefixes", False)
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size,
                                          config.reuse_last_prefix_page)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.prefill_chunks_per_decode = getattr(config, "prefill_chunks_per_decode", 3)
        self._prefill_streak: tuple[Sequence | None, int] = (None, 0)

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        previous, chunks = self._prefill_streak
        self._prefill_streak = (None, 0)
        if (previous is not None and chunks == self.prefill_chunks_per_decode
                and self.waiting and self.waiting[0] is previous):
            # The partial prefill already owns its prompt pages. A decode
            # opportunity uses spare capacity and never evicts another request.
            chunks = 0
            for _ in range(len(self.running)):
                seq = self.running.popleft()
                self.running.append(seq)
                if self.block_manager.can_append(seq):
                    self._prepare_decode(seq)
                    scheduled_seqs.append(seq)
                    if len(scheduled_seqs) == self.max_num_seqs:
                        break
            if scheduled_seqs:
                return scheduled_seqs, False

        num_batched_tokens = 0

        # prefill
        filling_prefixes = set()
        deferred = []
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            first_page = None
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                if (self.share_batch_prefixes and num_cached_blocks == 0
                        and len(self.waiting) + len(scheduled_seqs) > 1
                        and (len(seq) > self.block_size or (len(seq) == self.block_size
                             and getattr(self.block_manager, "reuse_last_prefix_page", False)))):
                    first_page = tuple(seq.block(0))
                    if first_page in filling_prefixes:
                        # Its producer writes and hashes this page in the current
                        # step. Independent requests can still join this batch.
                        deferred.append(self.waiting.popleft())
                        if len(deferred) == self.max_num_seqs:
                            break
                        continue
                num_tokens = max(1, seq.num_tokens - num_cached_blocks * self.block_size)
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            if first_page is not None and seq.num_scheduled_tokens >= self.block_size:
                filling_prefixes.add(first_page)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        self.waiting.extendleft(reversed(deferred))
        if scheduled_seqs:
            request = scheduled_seqs[-1]
            if (self.prefill_chunks_per_decode and self.running and self.waiting
                    and self.waiting[0] is request):
                self._prefill_streak = (request, chunks + 1 if request is previous else 1)
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                self._prepare_decode(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _prepare_decode(self, seq):
        seq.num_scheduled_tokens = 1
        seq.is_prefill = False
        self.block_manager.may_append(seq)

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.replay_cached_token = False
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
