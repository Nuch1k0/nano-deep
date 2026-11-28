import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.decode_lookahead import DecodeLookahead
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3Attention, Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.layers.attention import Attention
from nanovllm.layers.grouped_decode import GROUPED_MIN_LENGTH, grouped_decode_limit, use_grouped_decode
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        if self.world_size == 1:
            dist.init_process_group("nccl", store=dist.HashStore(), world_size=1, rank=0)
        else:
            dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        backend = config.attention_backend
        for module in self.model.modules():
            if isinstance(module, Attention):
                module.set_backend(backend)
            if config.fuse_qk_rope and isinstance(module, Qwen3Attention):
                module.fuse_qk_rope = True
                # Inductor normally upcasts the intermediate conversion inside RMSNorm.
                module.round_norm_before_weight = (torch._dynamo.config.disable or
                                                   getattr(torch._inductor.config, "emulate_precision_casts", False))
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.decode_lookahead = None
        self.warmup_model()
        self.allocate_kv_cache()
        first_attn = self.model.model.layers[0].self_attn
        self.grouped_decode_limit = grouped_decode_limit(
            config, torch.cuda.get_device_properties(rank), first_attn.attn.backend,
            first_attn.qkv_proj.weight.dtype, self.kv_cache.dtype)
        if not self.enforce_eager:
            self.capture_cudagraph()
            if config.async_decode and self.world_size == 1:
                self.decode_lookahead = DecodeLookahead(self.graph_bs[-1])
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        torch.cuda.synchronize()  # A speculative graph can still be using the graph pool.
        if not self.enforce_eager:
            del self.graphs, self.grouped_graph, self.graph_pool
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        cache_dtype = hf_config.dtype
        head_bytes = head_dim * cache_dtype.itemsize
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_bytes
        capacity = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        if self.world_size > 1:
            min_capacity = torch.tensor(capacity, dtype=torch.int64, device=self.rank)
            dist.all_reduce(min_capacity, op=dist.ReduceOp.MIN)
            capacity = min_capacity.item()
        if config.num_kvcache_blocks == -1:
            config.num_kvcache_blocks = capacity
        if not 0 < config.num_kvcache_blocks <= capacity:
            raise ValueError(f"Requested {config.num_kvcache_blocks} KV blocks, budget fits {max(0, capacity)}")
        cache_shape = (2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads)
        self.kv_cache = torch.empty(*cache_shape, head_dim, dtype=cache_dtype)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        host_seqlens = []
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            query_start = cu_seqlens_q[-1]
            cu_seqlens_q.append(query_start + seqlen_q)
            host_seqlens.append((query_start, cu_seqlens_q[-1], seqlen_k))
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            if seq.replay_cached_token:
                # Other requests may still read this page. Recompute only Q and
                # the hidden state; the attention kernel reads K/V via the block table.
                slot_mapping.append(-1)
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables, tuple(host_seqlens))
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            # A replay shares its final physical page. Its K/V already exist.
            slot_mapping.append(-1 if seq.replay_cached_token else
                                seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        grouped = use_grouped_decode(self.grouped_decode_limit, context_lens)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables,
                    grouped_decode=grouped)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.grouped_graph if context.grouped_decode else self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def can_replay_prefill_graph(self, seqs: list[Sequence]) -> bool:
        # Warm-up runs before graph capture and KV allocation. Native eager and
        # tensor-parallel runners retain their existing prefill behavior.
        if (self.enforce_eager or self.world_size != 1 or not hasattr(self, "graphs")
                or not 0 < len(seqs) <= self.graph_bs[-1] or self.config.hf_config.dtype != torch.bfloat16):
            return False
        for seq in seqs:
            if seq.num_scheduled_tokens != 1 or seq.num_cached_tokens != len(seq) - 1:
                return False
            if (len(seq.block_table) != seq.num_blocks
                    or any(not 0 <= page < self.config.num_kvcache_blocks for page in seq.block_table)):
                return False
        return True

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool, decode_owner=None) -> list[int]:
        ahead = getattr(self, "decode_lookahead", None)
        # Hooks may keep references to current metadata or mutate the model.
        # Give these calls fresh eager-side tensors at their normal API boundary.
        if (ahead and decode_owner is not None
                and (self.sampler._forward_hooks or self.sampler._forward_pre_hooks
                     or torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks
                     or self.model.lm_head._forward_hooks or self.model.lm_head._forward_pre_hooks
                     or len(seqs) > self.graph_bs[-1])):
            decode_owner = None
        reused = ahead is not None and ahead.take(seqs, decode_owner, self)
        # The scheduler still postprocesses this as prefill. Each row needs
        # exactly the final query, which has the same causal extent as decode.
        if is_prefill and self.can_replay_prefill_graph(seqs):
            is_prefill = False
        if not reused:
            input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        if is_prefill and self.config.skip_partial_prefill_logits and all(
            seq.num_cached_tokens + seq.num_scheduled_tokens < len(seq) for seq in seqs
        ):
            self.model(input_ids, positions, cache_only=True)
            if self.world_size > 1:
                # Each worker must consume this shared-memory command before rank 0
                # can publish the next one. Normally gather/sampling provides it.
                dist.barrier()
            reset_context()
            # Scheduler advances each chunk's KV cursor before consuming any token ID.
            return [0] * len(seqs) if self.rank == 0 else None
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        try:
            if reused:
                logits = self.model.compute_logits(self.graph_vars["outputs"][:len(seqs)])
            else:
                logits = self.run_model(input_ids, positions, is_prefill)
            if self.rank:
                return None
            sampled = self.sampler(logits, temperatures)
            if (ahead and decode_owner is not None and sampled.is_cuda and sampled.dtype == torch.long
                    and ahead.can_launch(seqs, decode_owner, self.block_size)):
                return ahead.launch(sampled, seqs, decode_owner, self)
            return sampled.tolist()
        finally:
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = sorted({n for n in (1, 2, 4, 8, *range(16, max_bs + 1, 16), max_bs) if n <= max_bs})
        self.graphs = {}
        self.grouped_graph = None
        self.graph_pool = None

        captures = [(bs, False) for bs in reversed(self.graph_bs)]
        if self.grouped_decode_limit > GROUPED_MIN_LENGTH:
            captures.append((1, True))
        for bs, grouped in captures:
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs],
                        block_tables=block_tables[:bs], grouped_decode=grouped)
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            if grouped:
                self.grouped_graph = graph
            else:
                self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
