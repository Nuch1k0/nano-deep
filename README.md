# Nano-vLLM · Qwen3-0.6B BF16

用于单卡 Qwen3-0.6B 推理的源码快照，取自 `nano-vllm-async` 的标签 `qwen3-bf16-async-final`（提交 `c79909c829540f90624d9aa77c2bc99fb59bafc9`）。引擎源码 SHA-256 为 `bf07043f82efe6f9524c68902c03e3c22fa8697b0f7e5a16b287e76aa9e30c93`。

## 运行

在本机 Ubuntu / WSL 中，从本仓库根目录运行以下命令。示例会从 `~/huggingface/Qwen3-0.6B/` 加载权重和分词器，生成两条回复。

```bash
../.venv/bin/python example.py
```

示例启用异步解码，最多同时调度 8 条请求。每个预填充步骤最多处理 2,048 个 token，128 个 BF16 KV 缓存页由所有请求共享。单请求的输入与输出合计上限为 32,768 个 token。

在独立环境安装时，使用 Python 3.10–3.12 和支持 CUDA 的 PyTorch，在仓库根目录执行 `python -m pip install -e '.[flash]'`。原版评测使用 RTX 5060 Laptop、PyTorch 2.8.0+cu128、Triton 3.4.0、Transformers 4.57.3 和 FlashAttention 2.8.3.post2。

## 验证

```bash
../.venv/bin/python -m unittest discover -s tests -v
```

通用吞吐基准入口为 [bench.py](bench.py)。选择此快照所依据的 13 种负载评测保存在来源仓库的 `experiments/ASYNC_RESULTS.md`。
