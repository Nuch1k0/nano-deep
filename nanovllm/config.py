import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    kvcache_dtype: str = "auto"
    weight_quantization: str | None = None
    attention_backend: str = "hybrid"
    skip_partial_prefill_logits: bool = True
    fuse_qk_rope: bool = True
    reuse_last_prefix_page: bool = True
    share_batch_prefixes: bool = True

    # Number of incomplete prefill chunks between opportunities for active decodes.
    # Zero gives waiting prefills uninterrupted priority.
    prefill_chunks_per_decode: int = 3
    async_decode: bool = True

    def __post_init__(self):
        if not isinstance(self.prefill_chunks_per_decode, int) or self.prefill_chunks_per_decode < 0:
            raise ValueError("prefill_chunks_per_decode must be a nonnegative integer")
        if self.attention_backend not in ("auto", "flash", "reference", "paged", "hybrid"):
            raise ValueError("attention_backend must be auto, flash, reference, paged or hybrid")
        assert os.path.isdir(self.model)
        if self.kvcache_dtype != "auto":
            raise ValueError("KV uses the checkpoint dtype (auto)")
        if self.num_kvcache_blocks != -1 and self.num_kvcache_blocks < 1:
            raise ValueError("num_kvcache_blocks must be positive or -1 for automatic sizing")
        if self.weight_quantization is not None:
            raise ValueError("Weights use the checkpoint dtype")
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
