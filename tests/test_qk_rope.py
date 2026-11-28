import unittest

import torch

from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.qk_rope import fused_qk_rms_rope
from nanovllm.layers.rotary_embedding import RotaryEmbedding, apply_rotary_emb


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class QKRopeTest(unittest.TestCase):
    @torch.inference_mode()
    def check(self, tokens, heads, kv_heads, dim, dtype, compiled, channel_stride=1):
        torch.manual_seed(224)
        # A single packed QKV projection. Wider channel strides also exercise masked head tails.
        packed = torch.randn(tokens, heads + 2 * kv_heads, dim * channel_stride, dtype=dtype, device="cuda")
        q, k, v = packed[:, :, ::channel_stride].split((heads, kv_heads, kv_heads), dim=1)
        v_before = v.clone()
        qnorm, knorm = (RMSNorm(dim).to("cuda", dtype) for _ in range(2))
        qnorm.weight.normal_(mean=1., std=.3)
        knorm.weight.normal_(mean=1., std=.4)
        rope = RotaryEmbedding(dim, dim, 301, 1000000.).cuda()
        positions = torch.randint(-301, 301, (tokens * 3,), device="cuda")[::3]
        if compiled:
            expected = rope(positions, qnorm(q), knorm(k))
        else:
            expected = []
            cos, sin = rope.cos_sin_cache[positions].chunk(2, -1)
            for x, norm in ((q, qnorm), (k, knorm)):
                inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + norm.eps)
                x = (x.float() * inv).to(dtype) * norm.weight
                expected.append(apply_rotary_emb(x, cos, sin))
        round_norm = (not compiled or torch._dynamo.config.disable or
                      getattr(torch._inductor.config, "emulate_precision_casts", False))
        actual = fused_qk_rms_rope(q, k, qnorm.weight, knorm.weight, positions, rope.cos_sin_cache,
                                   qnorm.eps, round_norm=round_norm)
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, rtol=0.008 if dtype == torch.bfloat16 else .001, atol=.001)
        torch.testing.assert_close(v, v_before, rtol=0, atol=0)

    def test_qwen_compiled_reference(self):
        self.check(256, 16, 8, 128, torch.bfloat16, compiled=True)

    def test_tail_and_strides(self):
        self.check(37, 5, 3, 78, torch.bfloat16, compiled=False, channel_stride=2)
        self.check(1, 7, 1, 96, torch.float16, compiled=False)


if __name__ == "__main__":
    unittest.main()
