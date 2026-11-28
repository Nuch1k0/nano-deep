# nano-deep

nano-deep 是基于 nano-vllm 的推理引擎，针对单张 NVIDIA GPU 上的 Qwen3-0.6B BF16 推理做了优化。开发基线为上游提交 `bb823b3`，Python 接口沿用 `from nanovllm import LLM, SamplingParams`。[上游项目](https://github.com/GeeeekExplorer/nano-vllm) · [基线源码](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8)

## 主要改动

- **异步解码**。单卡 CUDA Graph 路径可在 CPU 交付当前 token 时提前执行下一步模型前向。引擎会核对请求、token 和 KV 页表，确认结果仍然适用后再复用。[解码实现](nanovllm/engine/decode_lookahead.py)
- **前缀缓存**。重复提示可以复用已缓存的完整末页。同批请求若有相同的完整前缀页，可以共享这部分 KV 缓存。[页管理](nanovllm/engine/block_manager.py)
- **长提示与混合调度**。中间预填充分块写完末层 KV 后，跳过该层剩余计算。长提示连续执行三个未完成的分块后，调度器给正在生成的请求一次解码机会。[模型前向](nanovllm/models/qwen3.py) · [调度器](nanovllm/engine/scheduler.py)

## 安装与运行

使用 Linux 或 WSL2、Python 3.10–3.12 及支持 BF16 的 NVIDIA GPU。下面的命令使用本项目验证过的 PyTorch 2.8.0 CUDA 12.8 构建，需要兼容的 NVIDIA 驱动。在仓库根目录执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . "transformers==4.57.3"
hf download Qwen/Qwen3-0.6B --local-dir "$HOME/huggingface/Qwen3-0.6B"
python example.py
```

示例会加载上述目录中的权重和分词器，提交两个请求并打印回复。示例启用异步解码，最多同时调度 8 条请求，单条请求的输入与输出合计上限为 32,768 个 token。安装兼容的 FlashAttention 2 后，默认混合注意力后端会使用它。缺少该扩展时会使用内置分页内核。[示例](example.py) · [配置项](nanovllm/config.py)

## 测试与性能

在已激活的环境中运行以下回归测试。

```bash
python -m unittest discover -s tests -v
```

在 RTX 5060 Laptop（8 GB）、PyTorch 2.8.0+cu128 和 FlashAttention 2.8.3.post2 上，13 种常规负载相对上游基线的**输出吞吐提高 13.37%**，**后续每 token 延迟缩短 8.32%**。每种负载每轮测 3 次，先取中位数，再平均两轮结果，最后对各负载的相对变化取等权几何平均。收益随输入长度、并发数和前缀命中情况而变化。

运行 `python bench.py` 可测量 256 个随机长度请求的总输出吞吐。该脚本测量一种批量工作负载，上述数字来自单独的 13 负载对照实验。[基准脚本](bench.py)

## 许可证

本项目沿用上游的 MIT 许可证，原作者为 Xingkai Yu。[LICENSE](LICENSE)
