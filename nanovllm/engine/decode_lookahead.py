import torch

from nanovllm.layers.grouped_decode import use_grouped_decode
from nanovllm.utils.context import set_context


class DecodeLookahead:
    """One unpublished decode forward. Sampling remains inside the actual step."""

    def __init__(self, max_batch):
        self.host_ids = torch.empty(max_batch, device="cpu", dtype=torch.long, pin_memory=True)
        self.ids_ready = torch.cuda.Event()
        self.forward_done = torch.cuda.Event()
        self.stream = None
        self.rows = ()
        self.owner = None
        self.cache = None

    @staticmethod
    def can_launch(seqs, owner, block_size):
        if owner is None or not seqs:
            return False
        for seq in seqs:
            # Only write an unused slot of a live private page. A miss/EOS can
            # discard this write: unpublished slots are outside cache_seqlens.
            if (seq.is_prefill or seq.replay_cached_token or len(seq) % block_size == 0
                    or seq.num_completion_tokens + 1 >= seq.max_tokens or seq.num_scheduled_tokens != 1
                    or len(seq.block_table) != seq.num_blocks):
                return False
            block = owner.blocks[seq.block_table[-1]]
            if block.ref_count != 1 or block.hash != -1:
                return False
        return True

    def take(self, seqs, owner, runner):
        if self.stream is None:
            return False
        # The caller may switch CUDA streams or replace the scheduler. A miss
        # must order any new page use after the speculative KV writes.
        stream = torch.cuda.current_stream(runner.rank)
        if stream != self.stream:
            stream.wait_event(self.forward_done)
        self.stream = None
        rows, saved_owner, saved_cache = self.rows, self.owner, self.cache
        self.rows, self.owner, self.cache = (), None, None
        if saved_owner is not owner or saved_cache is not runner.kv_cache or len(seqs) != len(rows):
            return False
        for seq, (old, length, pages, token) in zip(seqs, rows):
            if (seq is not old or seq.is_prefill or seq.replay_cached_token or len(seq) != length
                    or seq.num_scheduled_tokens != 1 or seq.num_cached_tokens != length - 1
                    or seq.last_token != token or tuple(seq.block_table) != pages):
                return False
        n = len(rows)
        buf = runner.graph_vars
        set_context(False, slot_mapping=buf["slot_mapping"][:n], context_lens=buf["context_lens"][:n],
                    block_tables=buf["block_tables"][:n, :max(seq.num_blocks for seq in seqs)],
                    grouped_decode=use_grouped_decode(runner.grouped_decode_limit, [len(s) for s in seqs]))
        return True

    def launch(self, sampled, seqs, owner, runner):
        n = len(seqs)
        stream = torch.cuda.current_stream(runner.rank)
        ids = self.host_ids[:n]
        ids.copy_(sampled, non_blocking=True)
        self.ids_ready.record(stream)
        try:
            buf = runner.graph_vars
            buf["input_ids"][:n].copy_(sampled)
            buf["positions"][:n].add_(1)
            buf["slot_mapping"][:n].add_(1)
            buf["context_lens"][:n].add_(1)
            lengths = [len(seq) + 1 for seq in seqs]
            if use_grouped_decode(runner.grouped_decode_limit, lengths):
                graph = runner.grouped_graph
            else:
                graph = runner.graphs[next(size for size in runner.graph_bs if size >= n)]
            graph.replay()
            self.forward_done.record(stream)
            # Wait only for the current token IDs. The next forward can run while
            # the current step updates the scheduler and returns to its caller.
            self.ids_ready.synchronize()
            tokens = ids.tolist()
            self.rows = [(seq, length, tuple(seq.block_table), token)
                         for seq, length, token in zip(seqs, lengths, tokens)]
            self.owner, self.cache, self.stream = owner, runner.kv_cache, stream
            return tokens
        except BaseException:
            stream.synchronize()
            raise
