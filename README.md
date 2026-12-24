# MiniInfer · Qwen2.5-7B-Instruct

用于学习单卡大模型推理的 PyTorch 工程。默认读取本地 Hugging Face 模型目录：

```text
/home/bzk/PycharmProjects/mini_llm_inference/Qwen2.5-7B-Instruct
```

主推理路径自行实现模型前向、采样、请求调度与 KV 缓存。Transformers 提供本地 tokenizer、对话模板和验证时的参考模型。运行示例不会联网下载权重。代码包不含预训练参数。

## 1. 在服务器上运行

将压缩包放到 `/home/bzk/PycharmProjects/mini_llm_inference/`，解压后工程文件夹与模型文件夹同级。可以把工程放在其他位置，默认模型路径是绝对路径。已有同名项目时请在新目录解压，避免覆盖。

```bash
cd /home/bzk/PycharmProjects/mini_llm_inference
unzip MiniInfer0.zip
cd MiniInfer0
conda create -n miniinfer python=3.11 -y
conda activate miniinfer
```

如果已有兼容的独立 PyTorch 环境，可以直接使用。GPU 机器建议先根据驱动在 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择 CUDA 版命令，再安装其余依赖。CPU 测试也可使用 PyTorch CPU 版。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m unittest discover -s tests -v
python -m examples.verify_layer
```

上面最后两步不读取 7B 权重。单层对照使用真实的 7B 层尺寸和随机参数。指定可见 GPU 后，先检查权重，再生成文本。若服务器由作业系统分配 GPU，沿用分配的可见设备即可。

```bash
nvidia-smi
python -m examples.check_model --device cuda
python -m examples.generate --device cuda --prompt "为什么 Decode 阶段只需要输入一个新 Token？" --max-tokens 96
```

**所有命令从包含 README 的工程根目录执行。** 在 PyCharm 中将 Run Configuration 的运行类型设为 Module name，填 `examples.generate`，Working directory 选 MiniInfer 根目录。调试模型层时选 `examples.verify_layer`，调试调度器时选 `examples.trace`。直接运行子目录里的 .py 文件可能找不到 miniinfer 包。

若路径改变，在示例命令后加 `--model /实际模型目录`，或修改 `miniinfer/config.py` 的 DEFAULT_MODEL。需要原始 HF 的 config.json、tokenizer 文件、聊天模板、model.safetensors 或分片及 model.safetensors.index.json。建议保留 generation_config.json，程序会读取其中的停止 ID。GPTQ、AWQ、GGUF、LoRA 增量权重、YaRN 和自定义滑窗配置未实现。

## 2. 从最小实验开始

| 命令 | 目的 |
|---|---|
| `python -m examples.check_model` | 仅读取本地配置、分词器与权重头部，检查参数键、形状和内存估算 |
| `python -m examples.verify_layer` | 离线对照官方模型的参数结构与随机单层前向 |
| `python -m examples.compare_hf --device cuda` | 依次加载官方模型和自己的模型，在相同 6 个 ID 上对照全量前向及 4+2 分块 logits |
| `python -m examples.trace --device cuda` | 从 6 个 ID 开始，追踪同轮 Decode 和 Prefill、采样、完成与回收 |
| `python -m examples.generate --repeat 2 --budget 16` | 重复同一组输入，观察第二次命中数 |
| `python -m examples.generate --temperature 0.7 --top-k 20 --top-p 0.8 --seed 42` | 采样生成，使用请求独立的随机数生成器 |
| `python -m benchmarks.benchmark --batch 2 --new-tokens 16 --runs 3` | 跑预热和计时，默认关闭前缀缓存 |
| `python -m benchmarks.benchmark --batch 2 --new-tokens 16 --runs 3 --prefix` | 在相同输入上测试热前缀缓存，查看每次命中数 |

对照脚本先运行 HF 然后释放模型，再运行 MiniInfer。HF 加载阶段需要足够的主机内存。短输入、无量化、FP32 最适合定位数值误差。GPU 显存足够时可加 `--dtype float32`。FP32 会做 assert_close，BF16/FP16 默认打印误差与 top1 差异，加 `--strict` 可以要求六个位置的 top1 全部一致。两种模型均使用相同整数输入，避免分词和采样配置影响比较。

## 3. Python 调用

```python
from miniinfer import LLM, SamplingParams

llm = LLM(device="cuda", dtype="auto", max_num_seqs=4,
          max_num_batched_tokens=256, max_model_len=4096,
          block_size=16, num_blocks=512, enable_prefix_caching=True)
params = SamplingParams(temperature=0, max_tokens=96)
results = llm.generate(["用两句话解释 GQA。", "什么是连续批处理？"], params)
for result in results:
    print(result.text, result.finish_reason, result.cached_tokens)

history = [
    {"role": "system", "content": "你是一名推理框架工程师。"},
    {"role": "user", "content": "解释 Block Table 的作用。"},
]
answer = llm.chat(history, params)
print(answer.text)
```

`generate` 默认对每条问题套用本地聊天模板。如果已自行拼好模板，传 `use_chat_template=False`。直接使用 Token ID 时调用 `llm.generate_ids([[11,12,13,14,15,16]], params)`。返回的 token_ids 仅包含新生成部分，包含命中的停止 ID。文本解码时会跳过特殊符号。

默认 greedy。不会自动套用 HF 的温度、重复惩罚或其他生成策略。可选 temperature、top_k、top_p、seed、ignore_eos。停止条件为达到 max_tokens 或遇到配置中的 EOS。模型输出长度是上限，短答可能提前结束。

手动调度可以访问 `llm.engine.add_request(ids, params)`、`llm.engine.step()` 和 `llm.engine.cancel(request_id)`。step 每次执行一轮，返回本轮已完成的请求列表。可以在轮次之间加请求。批量 generate 会按提交顺序返回。此版本是同步单进程设计，不要从多个线程并发修改同一个引擎。

## 4. 内存、吞吐与限制

- 默认 CUDA 支持时选 BF16，否则选 FP16。CPU 默认 FP32。7,615,616,512 个参数在 16 位下约 14.19 GiB，FP32 约 28.37 GiB。另需工作区、中间结果、KV 池与 CUDA 上下文。
- 每个位置的全部 KV 占 2 × 28 × 4 × 128 × 2 = 57,344 字节，即 56 KiB（16 位）。默认 512 页 × 16 个位置 = 8192 个物理槽，共 448 MiB。单请求的默认上下文上限另设为 4096，含生成预算。程序不会按 32768 个位置为每个请求预分配。
- 显存紧张时先看 check_model 的输出。可尝试 `--num-blocks 128 --budget 64 --max-tokens 32`，此时池容量为 2048 个位置。减少页数不能减小权重本身，不能保证 16 GiB 显卡一定能运行。
- 当前 kernels 是 PyTorch 实现。模型在同一轮把新 Token 打包做投影和 MLP。注意力按请求隔离、按 KV 片段读取物理槽并在线合并 softmax。没有使用自定义 Triton/CUDA 内核、FlashAttention、CUDA Graph、张量并行或分布式通信。适合观察与改写，尚未做生产性能优化。
- benchmark 的吞吐量为固定新输出 Token 总数除以预热后各轮耗时的中位数。计时包含调度、前向和生成，排除权重加载、分词和文本解码，CUDA 计时前后同步。前缀开启时，重复输入测到的是热缓存场景。保留命中数和负载参数再考虑性能结论。

接着读 [源码与断点](docs/guide.md) 和 [测试记录](docs/verification.md)。
