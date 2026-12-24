# MiniInfer
MiniInfer —— 基于 PyTorch 的轻量级大模型推理引擎
个人项目｜2026.12｜GitHub

技术栈　Python、PyTorch、Transformer、PagedAttention、KV Cache、Continuous Batching

项目描述　参考 vLLM 的核心设计，基于 PyTorch 搭建单卡大模型推理引擎，支持 Qwen2.5-7B-Instruct，覆盖模型权重加载、请求调度、分页缓存管理、模型前向及 Token 采样的完整推理流程。
- 模型推理架构： 构建 Qwen2.5 Transformer 前向计算流程，涵盖 RMSNorm、RoPE、GQA、SwiGLU 等核心模块，支持 Safetensors 分片权重加载及 Greedy、Top-K、Top-P 采样。
- 动态请求调度： 实现 Continuous Batching 与 Chunked Prefill，基于 Token Budget 和 KV Cache 容量进行请求准入与动态调度，支持 Decode 优先、混合批处理及请求动态加入与退出。
- KV Cache 管理： 基于 Block Pool 和 Block Table 实现分页式 KV Cache 管理，完成逻辑位置到物理槽位的映射，通过引用计数及完整前缀匹配实现缓存共享与回收，结合分片计算和 Online Softmax 实现分页注意力。
- 性能测试与分析： 在 NVIDIA A100 40GB 上开展 BF16 推理测试，完成 15 组对照实验。Batch Size 从 1 增至 64 时，输出吞吐量由 54.01 提升至 297.66 tokens/s（5.51 倍）。固定 Batch Size 为 4，调整 Token Budget 后吞吐量提升 12.99%，热前缀缓存场景下输入 Token 复用率达到 71.11%。

**从一条真实请求开始。** 输入「请将“人工智能”翻译成英文，只输出译文。」后，模型返回 `Artificial Intelligence`。这两个英文单词对应 3 个可见 token，再加 1 个停止符。第一次执行用了 6 轮前向，第二次复用 32 个提示位置，只用 4 轮。下文会从源码逐步还原这两个数字。

[快速开始](#quickstart) · [调用链](#pipeline) · [六轮执行记录](#trace) · [模型前向](#forward) · [缓存与合批](#cache) · [正确性验证](#checks) · [A100 基准测试](#bench)

| 用途 | 模型与环境 | 能从中看到什么 |
|---|---|---|
| 逐轮跟踪 | Qwen2.5-0.5B-Instruct，CPU，FP32 | 从中文输入到最终译文的实际 ID、张量、页表、采样与回收 |
| 性能评估 | Qwen2.5-7B-Instruct，A100-SXM4-40GB，BF16 | 15 组离线测试，比较批量、token 预算与前缀缓存 |

两种模型共用这套推理代码，层数和投影尺寸由本地配置决定。文中的 7B 性能来自单独的 GPU 测试，不能用 CPU 示例的耗时推算。

<a id="quickstart"></a>
## 1. 快速开始

### 1.1 安装并做离线检查

建议 Python 3.10–3.12。在 GPU 机器上先根据驱动选择 [PyTorch 安装命令](https://pytorch.org/get-started/locally/)。下文使用 Bash，所有 Python 命令从仓库根目录运行。

```bash
git clone https://github.com/WoAiHuLTang/MiniInfer.git
cd MiniInfer
conda create -n miniinfer python=3.11 -y
conda activate miniinfer
# 如需 GPU，在此处先安装兼容的 CUDA 版 PyTorch
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m unittest discover -s tests -v
python -m examples.verify_layer
```

最后两条命令使用临时小模型和真实 7B 尺寸的随机单层，无需下载预训练权重。依赖版本见 [requirements.txt](requirements.txt)。

### 1.2 准备模型并运行

仓库不含权重。准备 Hugging Face 原始目录 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 或 [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)。目录需包含 `config.json`、分词器与对话模板，以及单个 `model.safetensors` 或全部分片和索引。建议保留 `generation_config.json` 以读取完整的停止 ID。

下面假设两个模型目录都与本仓库同级。按需设置自己使用的路径即可。源码中的 `DEFAULT_MODEL` 是开发机路径，显式传 `--model` 或 `model=` 可覆盖它。

```bash
export SMALL="../Qwen2.5-0.5B-Instruct"
export MODEL="../Qwen2.5-7B-Instruct"

# CPU 上连续提问两次，观察前缀复用
python -m examples.generate --model "$SMALL" --device cpu --dtype float32 \
  --budget 16 --block-size 16 --num-blocks 16 --max-tokens 8 --repeat 2 \
  --prompt '请将“人工智能”翻译成英文，只输出译文。'

# 有 7B 权重和 GPU 时，先检查本地模型，再生成文本
python -m examples.check_model --model "$MODEL" --device cuda
python -m examples.generate --model "$MODEL" --device cuda \
  --prompt '什么是KV Cache？' --max-tokens 128
```

`check_model` 仅读取配置、权重头部和分词器，估算内存。`generate` 实际加载参数。用 PyCharm 调试时，把运行类型设成 Module name，填 `examples.generate`，工作目录选仓库根目录，避免直接执行子目录文件导致找不到 `miniinfer`。

### 1.3 用 Python 复现本文的请求

这个例子特意把每轮输入预算设成 16，便于看到长提示被拆成多块。额外把注意力的读取分片设为 16，便于观察跨片归一化。上面的 CLI 使用默认读取分片 256，本例两种设置均输出相同的译文。

```python
import os
from miniinfer import LLM, SamplingParams

llm = LLM(
    model=os.environ["SMALL"], device="cpu", dtype="float32",
    max_num_seqs=4, max_num_batched_tokens=16,
    block_size=16, num_blocks=16, kv_tile_size=16,
    enable_prefix_caching=True,
)
prompt = "请将“人工智能”翻译成英文，只输出译文。"
params = SamplingParams(temperature=0, max_tokens=8)

for _ in range(2):
    result = llm.generate(prompt, params)[0]
    print(result)
```

本次使用同一个 `llm` 实例，两次输出如下。

```text
RequestOutput(request_id=0, token_ids=[9286, 16488, 21392, 151645], finish_reason='stop', prompt_tokens=43, cached_tokens=0, text='Artificial Intelligence')
RequestOutput(request_id=1, token_ids=[9286, 16488, 21392, 151645], finish_reason='stop', prompt_tokens=43, cached_tokens=32, text='Artificial Intelligence')
```

<a id="pipeline"></a>
## 2. 一次生成调用了哪些函数

先沿着 [examples/generate.py](examples/generate.py) 的 `main()` 读。它解析命令行、创建 `SamplingParams` 和 `LLM`，然后在重复循环里调用 `llm.generate(questions, params)`。模型只初始化一次。

```mermaid
flowchart TD
    A["LLM.generate / encode_chat"] --> B["LLM.generate_ids"]
    B --> C["LLMEngine.generate_ids / add_request"]
    C --> D["Scheduler.add 进入 waiting"]
    D --> E["LLMEngine.step"]
    E --> F["Scheduler.schedule 分配预算与页"]
    F --> G["ModelRunner.execute / prepare_batch"]
    G --> H["Qwen2ForCausalLM.forward"]
    H --> I{"有需要采样的行吗？"}
    I -->|有| J["argmax 或 sample"]
    I -->|无| K["Scheduler.update"]
    J --> K
    K --> L{"仍有等待或运行请求？"}
    L -->|有| E
    L -->|无| M["按提交顺序收集 RequestOutput"]
    M --> N["tokenizer.decode 返回文本"]
```

### 2.1 初始化模型、调度器和缓存池

| 调用顺序 | 实际工作 | 主要产物 |
|---|---|---|
| [LLM.__init__](miniinfer/llm.py) | 检查模型目录，创建 `EngineConfig`，调用 `AutoTokenizer.from_pretrained` | 本地分词器、运行配置 |
| [LLMEngine.__init__](miniinfer/engine/llm_engine.py) | 调用 [EngineConfig.resolve](miniinfer/config.py) 选择设备和精度，加载模型 | 本例为 CPU、FP32 |
| [Qwen2ForCausalLM.from_pretrained](miniinfer/models/qwen2.py) | `ModelConfig.from_dir` 读取结构与停止 ID，在 meta 设备建立骨架，按权重名和形状逐张量装入 safetensors | 置于 eval 模式的 Qwen 模型 |
| [ModelRunner.__init__](miniinfer/engine/model_runner.py) | 从词嵌入权重取得设备和精度，构造 [KVCache](miniinfer/cache/kv_cache.py) | 全部请求共用的 KV 存储 |
| [Scheduler.__init__](miniinfer/engine/scheduler.py) | 构造 `BlockManager`、`BlockPool` 和可选 `PrefixCache` | 等待队列、运行列表、空闲页与前缀索引 |

`EngineConfig` 管每轮预算、并发数、页数等运行选项。`ModelConfig` 管层数、隐藏维度、词表大小等模型属性。`SamplingParams` 则属于单条请求，决定生成上限、选词方式与停止规则。

### 2.2 从字符串得到 43 个 ID

[LLM.generate](miniinfer/llm.py) 把单个字符串包装成列表，构造用户消息。`encode_chat` 调用 `apply_chat_template(tokenize=True, add_generation_prompt=True, return_dict=False)`。这个模型的模板会补默认系统提示，并在结尾加上 assistant 开头。

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
请将“人工智能”翻译成英文，只输出译文。<|im_end|>
<|im_start|>assistant
```

最后还有一个换行。按实际零基位置拆开，可以看到用户消息正文只占 14 个 token。

| 位置 | 含义 | ID |
|---|---|---|
| 0–20 | 系统消息和换行 | `151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 1446, 525, 264, 10950, 17847, 13, 151645, 198` |
| 21–23 | user 开头 | `151644, 872, 198` |
| 24–37 | 中文正文 | `14880, 44063, 2073, 104455, 854, 105395, 12857, 105205, 3837, 91680, 66017, 102610, 16744, 1773` |
| 38–39 | 消息结束和换行 | `151645, 198` |
| 40–42 | assistant 开头及换行 | `151644, 77091, 198` |

`104455` 对应“人工智能”。在零基位置 42 读完最后的换行，引擎才从这一行采样助手回复。提示内也有 `151645`，这里不会提前结束，因为停止逻辑只检查本轮新采出的 ID。

`LLM.generate_ids` 把 `list[list[int]]` 交给内层 `LLMEngine.generate_ids`。前者负责文本与 ID 的转换，后者只处理 ID。多轮聊天可用 `llm.chat(messages, params)`，已经套过模板的文本可用 `use_chat_template=False`，已有 ID 时可以直接调用 `llm.generate_ids([ids], params)`。

### 2.3 从 ID 列表到等待队列

`LLMEngine.generate_ids` 依次调用 `add_request`，生成递增的请求 ID，把输入复制到 [Request](miniinfer/engine/request.py)，再经 `Scheduler.add` 校验并放入 `waiting`。

| 字段 | 首次入队值 | 意义 |
|---|---:|---|
| `request_id` | 0 | 采样结果和最终输出按此 ID 归属 |
| `prompt_len` | 43 | 原始提示长度，生成时保持不变 |
| `len(ids)` | 43 | 已知 ID 总数，包含后续生成的 ID |
| `computed` | 0 | 已有可用 KV 的连续位置数，包括复用的前缀 |
| `pending` | 43 | `len(ids) - computed`，决定还要前向多少个位置 |
| `cached_tokens` | 0 | 准入时通过跨请求前缀复用跳过的输入数 |
| `block_table` | `[]` | 从请求逻辑页到物理页的映射 |
| `status` | `waiting` | 准入后变为 `running`，正常结束为 `finished` |

这里有两个容易混淆的长度检查。

- **上下文长度**按 `43 + 8 = 51` 检查，不得超过引擎与模型两者上限中的较小值。输入还必须非空，且每个 ID 都是词表范围内的整数。
- **KV 配额**按 `max_computed = 43 + 8 - 1 = 50` 计算。最后一个采样结果直接返回，无须再把它送入模型。按页长 16 向上取整，需要为最多 4 页留出容量。单个请求即使独占整个池也放不下时，直接报错。

<a id="trace"></a>
## 3. 跟完第一次请求的六轮前向

只要 `waiting` 或 `running` 里还有请求，`LLMEngine.busy` 就为真。每次 [LLMEngine.step](miniinfer/engine/llm_engine.py) 做三件事。

1. `Scheduler.schedule()` 决定本轮计划。随后引擎把 `(request_id, start, end, sample)` 保存到引擎的 `last_plan`，便于查看。
2. `ModelRunner.execute(plan)` 组织输入、运行模型并采样，返回 `{请求 ID: 新 token ID}`。没有需要采样的行就返回 `{}`。
3. `Scheduler.update(plan, sampled)` 提交本轮已完成的缓存页、推进计数、判断结束并回收资源。`step()` 只返回本轮已结束的请求，前面几轮返回空列表也可能已经生成了新 token。

### 3.1 准入和分块

[Scheduler.schedule](miniinfer/engine/scheduler.py) 先从队首尝试准入。第一次请求没有可复用前缀，[BlockManager.admit](miniinfer/cache/block_manager.py) 为其预留 4 页的逻辑配额。`BlockManager.extend` 只在需要新页时调用 `BlockPool.allocate`。因此第 1 轮先领 1 页，另 3 页仅作预留。

每个 `Work` 用左闭右开区间表示本轮的新增位置。下面是调度器对一条请求的核心计算，完整逻辑还包括多请求排序、轮转和预算扣减。

```python
n = min(req.pending, budget)
end = req.computed + n
self.blocks.extend(req, end)
plan.append(Work(req, req.computed, end, end == len(req.ids)))
budget -= n
```

最后那个布尔值是 `sample`。只有本次算到了**当前已知序列的末尾**，才需要用最后一行预测下一个 token。第一次 `min(43, 16) = 16`，所以 `last_plan` 是 `[(0, 0, 16, False)]`。

### 3.2 每轮实际读写了什么

行号从 0 开始。下面的页表取自执行前，计数取自 `update` 之后。第一次运行恰好依次拿到物理页 0、1、2，所以写入槽号等于逻辑位置，第二次运行就不同了。

| 轮 | 阶段 | 送入模型的内容 | 页表 | 写入槽 | 采样行 | 新 ID 与片段 | 轮末 computed / 已知 |
|---:|---|---|---|---|---|---|---|
| 1 | Prefill | `ids[0:16]` | `[0]` | 0–15 | `[]` | 无 | 16 / 43 |
| 2 | Prefill | `ids[16:32]` | `[0,1]` | 16–31 | `[]` | 无 | 32 / 43 |
| 3 | Prefill | `ids[32:43]` | `[0,1,2]` | 32–42 | `[10]` | `9286` → `Art` | 43 / 44 |
| 4 | Decode | `[9286]` | `[0,1,2]` | 43 | `[0]` | `16488` → `ificial` | 44 / 45 |
| 5 | Decode | `[16488]` | `[0,1,2]` | 44 | `[0]` | `21392` → ` Intelligence` | 45 / 46 |
| 6 | Decode | `[21392]` | `[0,1,2]` | 45 | `[0]` | `151645` → 停止符 | 46 / 47 |

**第一个输出来自最后一块 Prefill。** 前两块各用 16 个位置，第 3 块只有 11 个。最后一个位置在原序列中是 42，在当前打包张量里是第 10 行。它预测 `Art`。此时模型已经知道 44 个 ID，但第 44 个 ID 还没有送回模型，因而只有 43 个位置有 KV。

第 4 轮只需对 `9286` 做新的嵌入和投影。每一层仍要遍历该请求的可见历史。到了第 6 轮，模型读入带前导空格的 ` Intelligence`，预测出停止符，直接结束。

<details>
<summary>把同一套计数规则用到一条真实的 7B 请求</summary>

此前在 7B 上将“什么是KV Cache？”与另外两条问题同批提交。该请求的模板输入为 33 个 token，跨请求命中为 0，输出 128 个 ID，结束原因为 `length`。按该请求单独统计，模型前向处理了 `33 + 127 = 160` 个位置，正好写满 10 个 16 槽页。即使达到长度上限，也不需要送回第 128 个输出。

同批的三个问题都有相似的开头，却都显示命中 0。调度器先让它们一起查前缀，再在模型完成后发布整页。冷启动同轮准入时，还没有来自这一批的已发布页可以复用。

</details>

### 3.3 在 prepare_batch 里查看第 3 轮

[ModelRunner.execute](miniinfer/engine/model_runner.py) 调用同文件中的 `prepare_batch`，把多条请求本轮的新增位置首尾相接，无需补齐到同一个长度。下面列出第 3 轮的实际数据，连续槽位用范围缩写。

```text
input_ids    = [3837, 91680, 66017, 102610, 16744, 1773, 151645, 198, 151644, 77091, 198]
positions    = [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42]
slot_mapping = [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42]
spans        = [Span(start=0, end=11, slots=0…42)]
sample_rows  = [10]
```

| 字段 | 谁使用它 | 第 3 轮为什么是这个长度 |
|---|---|---|
| `input_ids` | `embed_tokens` | 本轮有 11 个新位置，形状为 `[11]` |
| `positions` | RoPE、因果掩码 | 每个新位置需要自己的请求内坐标，共 11 个 |
| `slot_mapping` | `store_kv_cache` | 只写新增 K、V，所以只需 11 个槽 |
| `Span.slots` | `paged_attention` | 当前请求包含 32 个历史位置和 11 个新位置，候选读槽共 43 个 |
| `sample_rows` | `Qwen2ForCausalLM.forward` | 只为最后一个位置做词表投影，选中 1 行 |

`Span.start/end` 是合批 Query 的行范围。`Span.slots` 按逻辑顺序列出该请求的候选 KV。因果掩码进一步限制每一行。例如位置 32 只能看 0–32，位置 42 才能看 0–42。

<a id="forward"></a>
## 4. 跟踪一次模型前向

### 4.1 进入第 0 层

[Qwen2ForCausalLM.forward](miniinfer/models/qwen2.py) 将一维 ID 交给 `Qwen2Model.forward`。后者先做 `embed_tokens`，再依据 `meta.positions` 计算整轮共用的 RoPE 正余弦，随后遍历 `self.layers`。每层只取自己的 `kv_cache[i]`。

设 `T` 为本轮新增位置总数。下表以第 3 轮的 `T = 11` 展示 CPU 实测模型的形状，以及把相同规模的输入送入 7B 配置时的对应尺寸。

| 函数或模块 | 0.5B 示例 | 7B 对应形状 | 做了什么 |
|---|---|---|---|
| `embed_tokens` | `[11,896]` | `[11,3584]` | 查表得到每个输入位置的向量 |
| [RMSNorm.forward](miniinfer/layers/rmsnorm.py) | `[11,896]` | `[11,3584]` | 对最后一维以 FP32 求均方并归一化，再恢复输入精度、乘权重 |
| [Attention.forward](miniinfer/layers/attention.py) 中的 `q_proj` | `[11,14,64]` | `[11,28,128]` | 每个 Query 头提出一次查询 |
| `k_proj / v_proj` | 各 `[11,2,64]` | 各 `[11,4,128]` | 每组 7 个 Query 头共享一对 KV 头 |
| [RotaryEmbedding.forward / rotate](miniinfer/layers/rotary_embedding.py) | cos、sin 各 `[11,1,64]` | 各 `[11,1,128]` | 按请求内位置旋转 Q、K，V 保持原值 |
| `paged_attention → o_proj` | `[11,896]` | `[11,3584]` | 对历史 V 加权求和，合并各头并投影 |
| [MLP.forward](miniinfer/layers/mlp.py) | 两路 `[11,4864]` | 两路 `[11,18944]` | `SiLU(gate_proj(x)) * up_proj(x)` 经 `down_proj` 回到隐藏维度 |
| `norm → index_select → lm_head` | `[1,151936]` | `[1,152064]` | 所有层结束后，选第 10 行计算词表分数 |

[DecoderLayer.forward](miniinfer/models/qwen2.py) 中两次残差连接串起注意力和 MLP。

```python
h = x + self.self_attn(self.input_layernorm(x), rope, meta, layer_cache)
return h + self.mlp(self.post_attention_layernorm(h))
```

**跨层传递的是本轮新增位置的隐藏状态，跨轮复用的是每一层自己的 KV。** 第 1 轮即使未采样，也要完整执行 24 层，确保每层都有前 16 个位置的 KV。第 2 轮从新的 16 个 ID 重新查词嵌入，在第 i 层读取第 i 层的历史 KV。7B 对应 28 层，处理方式相同。

### 4.2 写缓存，做分页注意力

1. [KVCache.__getitem__](miniinfer/cache/kv_cache.py) 取出当前层的 K、V，把页号与页内偏移两维展平。示例的整池形状为 `[24,2,16,16,2,64]`，单层 K、V 各为 `[256,2,64]`。
2. [store_kv_cache](miniinfer/kernels/store_kv_cache.py) 用 `index_copy_` 把已旋转的 K 和原始 V 写入 `slot_mapping` 指定的槽。当前 token 自己的 KV 也参与注意力。
3. [paged_attention](miniinfer/kernels/paged_attention.py) 按请求分别处理 `Span`。第 3 轮的 Q 从 `[11,14,64]` 重排成 `[2,77,64]`，每个 KV 头负责 7 个 Query 头的 11 个位置。按 `kv_tile_size=16` 把 43 个候选槽分成 16、16、11 三片。
4. 每片通过 `index_select` 读 K、V，计算 `QKᵀ / √head_dim`，把未来位置的分数置为负无穷。各片共用一个归一化基准，最后拼回所有请求的结果。

<details>
<summary>为什么分片时要维护 peak、denom 和 acc？</summary>

设一个 Query 对两片各有一个分数，分别为 0 和 ln 3，对应的 V 分别为 0 和 4。单独对每片做 softmax 再平均会得到 2。全局两项的权重为 1 比 3，正确答案是 3。

代码为每行保留累计最大分数 `peak`、指数和 `denom`、加权 V 之和 `acc`。读入新片段后，新最大值可能升高，之前两项都必须按相同因子换算。

```text
new_peak = max(peak, max(scores))
rescale  = exp(peak - new_peak)
weight   = exp(scores - new_peak)
acc      = acc * rescale + weight @ V
denom    = denom * rescale + sum(weight)
peak     = new_peak
```

第一片直接初始化累计量。后续完全不可见的片段贡献为零，最终结果为 `acc / denom`。这段是 PyTorch 分片实现，计算中的 `bmm` 使用 FP32。没有传入分页元数据时才会走 `dense_attention` 全量对照路径。

</details>

### 4.3 从 logits 到第一个输出

模型先做最终 RMSNorm，再按 `logits_indices` 选行，最后才执行 `lm_head`。前两轮采样行为空，输出形状都是 `[0,151936]`。第 3 轮为 `[1,151936]`。下面是这次 CPU 运行记录的前三名，logit 是未归一化分数。

| 排名 | ID | 分词片段 | logit |
|---:|---:|---|---:|
| 1 | 9286 | `Art` | 22.2459 |
| 2 | 15469 | `AI` | 19.2918 |
| 3 | 471 | `art` | 18.7863 |

本例 `temperature=0`，所有待采样请求都用贪心策略，`ModelRunner.execute` 直接对 logits 做 `argmax(-1)`，返回 `{0: 9286}`。这里的 0 是请求 ID。若合批里有人使用随机采样，执行器会逐行调用 [sample](miniinfer/layers/sampler.py)，按各自的温度、top-k、top-p 和随机种子选择 ID。

### 4.4 采样后什么时候结束

[Scheduler.update](miniinfer/engine/scheduler.py) 先执行 `blocks.commit(work)`，然后令 `computed = work.end`。只有需要采样的请求才追加新 ID。若未忽略 EOS 且新 ID 属于 `eos_ids`，结束原因为 `stop`。达到输出上限时为 `length`。

第 6 轮得到 `151645` 后，请求从 `running` 移除。`BlockManager.release` 退还没有用到的第 4 页配额，归还已领的 3 个物理页并清空页表。此时 `free=16`、`reserved=0`。`RequestOutput.token_ids` 取自 `r.ids[r.prompt_len:]`，因此只有 4 个新 ID。

`LLMEngine.generate_ids` 按提交顺序收集结果。最外层 `LLM.generate_ids` 调用 `tokenizer.decode(..., skip_special_tokens=True)`，去掉停止符，保留 `Intelligence` 前的空格。两个英文单词就这样回到了调用方。

**核对工作量时，记得扣掉最后一个 ID。** 本次实际生成 4 个 ID，首个来自 Prefill，后面只需 3 次 Decode。合计前向位置为 `43 + 4 − 1 = 46`，总轮数为 `ceil(43 / 16) + 3 = 6`。最后一个停止符无需回送。

<a id="cache"></a>
## 5. 第二次提问与多请求合批

### 5.1 为什么复用 32 个位置，第三页却换了地址

第一次的第 1、2 轮分别写满一页。只有整轮模型前向成功，[BlockManager.commit](miniinfer/cache/block_manager.py) 才会发布完整页。即使请求结束，[BlockPool.release](miniinfer/cache/block_pool.py) 把零引用页放回空闲队列后，数据仍可能被复用。该页重新分配给别的内容时，`PrefixCache.invalidate` 才撤销旧映射。

第二次请求到达，[PrefixCache.match](miniinfer/cache/prefix_cache.py) 从第一个 ID 开始，使用到当前页末尾为止的完整 ID 元组作为键，逐页匹配，遇到第一处缺失就停。只有同一模型实例中尚未被覆盖的整页可以共享。

| 项目 | 第一次请求 | 第二次请求 |
|---|---|---|
| 准入后 `computed / cached_tokens` | `0 / 0` | `32 / 32` |
| 首轮输入位置 | 0–15 | 32–42 |
| 生成首个输出时的页表 | `[0,1,2]` | `[0,1,3]` |
| 逻辑位置 32–42 的写入槽 | 32–42 | 48–58 |
| 预测首个输出时的候选读槽 | 0–42 | 0–31 和 48–58 |
| 总前向位置 / 总轮数 | 46 / 6 | 14 / 4 |

`slots_for` 通过下面的公式把逻辑位置映射到物理存储。

```python
slot = block_table[position // block_size] * block_size + position % block_size
```

第二次命中页 0、1，`retain` 使引用计数增加。空闲队列从未用过的页 3 开始，所以下一个新页是 3。对逻辑位置 42，页表下标是 2，偏移是 10，写入 `3 × 16 + 10 = 58`。RoPE 仍然使用 42。由此可以看到，**逻辑位置决定语义顺序，物理槽决定数据放在哪里**。

缓存只保存 KV，首个输出还需要最后一个提示位置的 logits。因而至少要留一个位置重算。提示长度为 P、页长为 B 时，命中上限为 `B × floor((P − 1) / B)`。例如长度恰好为 32、页长 16 时最多命中 16。命中数为 0 只说明入队时没有复用前缀，Decode 仍然会使用该请求自己的历史 KV。

### 5.2 同一轮怎样放下两个请求

[examples/trace.py](examples/trace.py) 是一个独立的短例子，使用固定输入 ID、页长 4、预算 4。A 先处理 6 个位置，在第 3 轮开始前加入 B。

```bash
python -m examples.trace --model "$SMALL" --device cpu
```

第 3 轮，A 已生成第一个输出 `y1`，B 有三个提示 ID。这里恰好能在一次模型调用中同时执行 Decode 和 Prefill。

| 合批行 | 请求 | 输入 | 请求内位置 | 写入槽 | 该行实际可读槽 | 采样 |
|---:|---|---|---:|---:|---|---|
| 0 | A | `y1` | 6 | 6 | 0–6 | 是 |
| 1 | B | 21 | 0 | 8 | 8 | 否 |
| 2 | B | 22 | 1 | 9 | 8、9 | 否 |
| 3 | B | 23 | 2 | 10 | 8、9、10 | 是 |

`positions=[6,0,1,2]`，`slot_mapping=[6,8,9,10]`，`sample_rows=[0,3]`。线性投影和 MLP 可以合批，Attention 按两个 `Span` 隔离，B 不会读到 A 的内容。

- `max_num_seqs` 限制准入后的运行请求数。`len(plan)` 是本轮真正获得计算机会的请求数，这里为 2。
- `max_num_batched_tokens` 限制新增位置总数，这里是 `1 + 3 = 4`。默认并发上限为 4、预算为 256，示例可覆盖它们。
- 当前策略优先安排 Decode，并轮转运行列表。若 B 有 5 个输入，本轮只处理前 3 个，采样行变为 `[0]`。这就是连续批处理与分块 Prefill 的结合。
- 空间不足时，调度器暂停接纳等待队首及其后面的请求，已准入的请求继续运行。配额按最大生成长度预留，策略较保守，尚无抢占或换出。

### 5.3 手动逐轮观察自己的提示词

用第 1.3 节的 `llm`、`prompt` 和 `params`。想看冷启动时，请将下面代码替换掉第 1.3 节的 `for` 循环。若在原循环后直接追加，会看到前缀命中后的轨迹。

```python
ids = llm.encode_chat([{"role": "user", "content": prompt}])
engine = llm.engine
rid = engine.add_request(ids, params)
while engine.busy:
    finished = engine.step()
    print("plan", engine.last_plan)
    for r in engine.scheduler.running:
        print(r.request_id, r.computed, len(r.ids), r.block_table, r.ids[r.prompt_len:])
    for out in finished:
        print(out.token_ids, llm.tokenizer.decode(out.token_ids, skip_special_tokens=True))
```

可以在两次 `step()` 之间插入新请求，或用 `engine.cancel(rid)` 取消。模型执行异常时，`step` 会取消仍在运行的请求并抛出异常，`generate_ids` 的 `finally` 再清理本次尚未完成的请求。引擎是同步单进程设计，请勿从多个线程同时修改同一实例。

<a id="checks"></a>
## 6. 正确性与内存

### 6.1 不同测试分别验证什么

| 验证方法 | 结果与范围 |
|---|---|
| [自动化测试](tests/test_engine.py) | 12 项通过。覆盖单文件与分片、不同分块大小、混合调度、前缀共享、取消、释放、停止条件、采样、对话入口与 BF16 小模型 |
| [verify_layer](examples/verify_layer.py) | 7B 结构的 339 个参数张量与参考实现匹配。真实尺寸的随机单层在 CPU FP32 下，全量最大绝对误差为 0，非连续物理槽的 4+2 分块约为 `9.54e-7` |
| 本文的 0.5B 中文请求 | 用相同预训练权重，将提示和前三个输出 ID 拼接后交给 HF eager 全量计算。取逻辑位置 42–45 的四行，与冷、热两次 MiniInfer 结果比较，四行 top-1 均一致。最大绝对误差约 `3.19e-5`，平均绝对误差约 `4.52e-6` |
| [compare_hf](examples/compare_hf.py) | 在指定的本地权重上，对 6 个固定 ID 比较 HF、MiniInfer 全量和分页 4+2 三条路径。7B 预训练权重的完整数值对照需在对应环境另行运行 |

CPU 示例使用 Python 3.12、PyTorch 2.6.0+cpu、Transformers 4.51.3、safetensors 0.8.0 及 [0.5B 权重版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)。后端、精度和线程数可能影响浮点末位。[开发阶段验证记录](docs/verification.md) 讨论的是早期 CPU 测试。下一节的 A100 数据来自后续单独的 GPU 实验。

```bash
python -m examples.compare_hf --model "$MODEL" --device cuda --dtype bfloat16 --strict
```

该脚本先运行 HF，释放后再加载 MiniInfer。半精度默认报告误差，`--strict` 额外要求六个位置的 top-1 全部一致。显存足够时可切换到 FP32，脚本会执行 `assert_close`。单层和小模型的误差均不能替代 7B 预训练权重的实测结果。

<details>
<summary>复现 0.5B 请求的四行 logits 对照</summary>

接着第 1.3 节执行。这里用前向钩子收集真正参与采样的行。参考序列只拼到第三个可见 ID，位置 45 的输出正好预测停止符。内存需要能同时容纳两份 FP32 小模型。

```python
# 复用第 1.3 节中的导入、prompt 和 params。先释放旧实例，重建冷缓存。
del llm
import torch
from transformers import Qwen2ForCausalLM as HFModel

llm = LLM(os.environ["SMALL"], device="cpu", dtype="float32",
          max_num_batched_tokens=16, block_size=16, num_blocks=16, kv_tile_size=16)
scores = []

def save_scores(module, args, output):
    if output.numel():
        scores.append(output.detach().float().cpu())

hook = llm.engine.runner.model.register_forward_hook(save_scores)
try:
    cold, warm = [llm.generate(prompt, params)[0] for _ in range(2)]
finally:
    hook.remove()

ids = llm.encode_chat([{"role": "user", "content": prompt}])
sequence = torch.tensor([ids + cold.token_ids[:-1]])
hf = HFModel.from_pretrained(
    os.environ["SMALL"], local_files_only=True, use_safetensors=True,
    torch_dtype=torch.float32, attn_implementation="eager", sliding_window=None,
).eval()
with torch.inference_mode():
    ref = hf(sequence, use_cache=False).logits[0, len(ids)-1:]

assert cold.token_ids == warm.token_ids == ref.argmax(-1).tolist()
for pred in torch.cat(scores).chunk(2):
    err = (pred - ref).abs()
    print(pred.argmax(-1).tolist(), err.max().item(), err.mean().item())
```

</details>

### 6.2 7B 的 KV 显存怎么算

[ModelConfig.kv_bytes_per_token](miniinfer/config.py) 按 KV 头数计算。BF16 下，每元素 2 字节。

| 项目 | 计算 | 大小 |
|---|---|---:|
| 权重 | 7,615,616,512 个参数 × 2 字节 | 约 14.19 GiB |
| 每个位置的全部 KV | 2 份 K/V × 28 层 × 4 个 KV 头 × 128 维 × 2 字节 | 56 KiB |
| 每页 | 16 个位置 × 56 KiB | 896 KiB |
| 默认池 | 512 页 × 16 个位置 | 8,192 个槽，448 MiB |

整个池在初始化时分配，各请求按进度领取页。默认单条上下文上限 4,096，模型位置上限 32,768，物理池则由所有请求共用。显存还要容纳中间张量、算子工作区和 CUDA 上下文。显存紧张时可以试 `--num-blocks 128 --budget 64 --max-tokens 32`，但减少页数无法缩小权重。

<a id="bench"></a>
## 7. Benchmark 如何测，结果怎样读

### 7.1 从一次请求扩展到一整批

[benchmarks/benchmark.py](benchmarks/benchmark.py) 的 `main()` 复用了前面的引擎。区别在于它先编码整批提示，并把每条输出长度固定下来，方便不同设置之间比较。

1. 用 `--batch` 同时设置提交条数和 `max_num_seqs`。第 i 条消息是 `请解释 Transformer 如何利用历史 KV 进行推理。例子 {i}`，经过 `encode_chat` 后长度为 45 或 46。
2. 用 `SamplingParams(max_tokens=32, ignore_eos=True)` 固定每条生成 32 个 ID，默认贪心。即使提前采出停止符也继续，便于控制工作量。这里的 32 来自本次实验的 `--new-tokens 32`。
3. 先预热 1 次，再计时 5 次。CUDA 在每次计时前后同步。计时从 `llm.engine.generate_ids` 开始，包含调度、Prefill、Decode、采样和结果收集，排除了模型加载、提示分词以及最终文本解码。
4. 检查输出 ID 总数，记录整批耗时 `elapsed_s` 和每轮总命中 `cached_tokens_per_run`。取 5 次耗时的中位数 `median_s`，计算整批新输出吞吐量。

**输出吞吐量 = 批量 × 每条输出数 ÷ 整批耗时中位数（秒）。** 输入处理占用的时间计入分母，提示 token 不计入分子。

测试环境为单张 NVIDIA A100-SXM4-40GB，PyTorch 2.7.1+cu126，Qwen2.5-7B-Instruct，BF16。每页 16 个位置，512 页。表中“回放轮数”来自按同样的输入长度、预算、页数和生成上限执行调度器，未对 GPU 逐轮计时。耗时和吞吐量各自四舍五入，复算时末位可能略有差异。

### 7.2 实验一　增大批量

固定每轮预算 128，关闭前缀复用。

| 提交条数 | 总输出 token | 整批中位数（s） | 输出 token/s | 峰值分配（MiB） | 回放轮数 |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 0.5924 | 54.01 | 15033.21 | 32 |
| 2 | 64 | 0.6724 | 95.19 | 15036.41 | 32 |
| 4 | 128 | 0.8281 | 154.56 | 15041.33 | 33 |
| 8 | 256 | 1.1514 | 222.33 | 15041.33 | 34 |
| 16 | 512 | 1.9593 | 261.31 | 15041.33 | 37 |
| 32 | 1024 | 3.5527 | 288.23 | 15041.34 | 44 |
| 64 | 2048 | 6.8803 | **297.66** | 15043.81 | 63 |

**吞吐和整批耗时要一起看。** 批量 64 时，`2048 / 6.8803 ≈ 297.66` token/s，为批量 1 的 5.51 倍。这是同一引擎不同批量的对比。批量从 32 翻倍到 64 时，吞吐只增加 3.27%，整批耗时却增加 93.66%。批量 32 已达到本组最高吞吐的 96.83%。

**为什么一次交了 64 条，首轮只处理 3 条？** 前 10 条各有 45 个输入，其余 54 条各有 46 个。预算 128 在首轮分成 `45 + 45 + 38`，前两条采出首个 ID，第三条还差 7 个位置。第二轮先用 2 个位置服务 Decode，再把剩余 126 个给 Prefill。随着请求结束，实际合批条数也会下降。

| 调度轮次 | 实际参与请求 | Prefill 请求 | Decode 请求 | 本轮输入位置 | 本轮采样 | 本轮完成 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 3 | 0 | 128 | 2 | 0 |
| 2 | 6 | 4 | 2 | 128 | 5 | 0 |
| 10 | 26 | 3 | 23 | 128 | 25 | 0 |
| 31 | 64 | 2 | 62 | 128 | 63 | 0 |
| 32 | 64 | 1 | 63 | 83 | 64 | 2 |
| 33 | 62 | 0 | 62 | 62 | 62 | 3 |
| 63 | 1 | 0 | 1 | 1 | 1 | 1 |

平均每轮参与 33 条。总提示位置 `10 × 45 + 54 × 46 = 2934`，每条的首个输出由 Prefill 产生，所以 Decode 另处理 `64 × 31 = 1984` 个位置，总输入位置为 4918。每条最多写 76 或 77 个位置，即 5 页。64 条无共享共需 320 页，现有池可容纳。峰值分配按 `torch.cuda.max_memory_allocated` 统计，包含已经分配的权重和缓存池。

### 7.3 实验二　改变每轮 token 预算

固定 4 条请求，每条输入 45、输出 32，关闭前缀复用。

| 每轮预算 | 整批中位数（ms） | 输出 token/s | 回放轮数 | 首轮采样条数 |
|---:|---:|---:|---:|---:|
| 32 | 907.67 | 141.02 | 37 | 0 |
| 64 | 839.59 | 152.46 | 34 | 1 |
| 128 | 817.12 | 156.65 | 33 | 2 |
| 256 | 803.32 | 159.34 | 32 | 4 |
| 512 | 803.03 | 159.40 | 32 | 4 |
| 1024 | 803.72 | 159.26 | 32 | 4 |

**预算改变了前向次数，工作总量仍为 304 个位置。** 预算为 32 时，同优先级请求轮转，前 4 轮各让一条请求处理 32 个位置。第 5 轮才有请求拿到首个输出。预算升到 256 后，全部 `4 × 45 = 180` 个提示位置首轮就能算完，后面还有 31 轮 Decode，每轮只需 4 个位置。

因此，32 → 256 的吞吐提高约 12.99%，此后 3 个档位均约为 159 token/s。这组负载下的关键边界是 180。在调度回放里，预算 179 时最后一条还差 1 个输入，需要 33 轮。预算 180 时只需 32 轮。这两个边界值仅用于解释调度，没有实测 GPU 耗时。

### 7.4 实验三　前缀命中 71.11%，整批耗时减少多少

固定 4 条请求，每条输入 45、输出 32，预算 128。启用 `--prefix` 时，同一个模型实例先预热，再重复运行完全相同的输入。

| 指标 | 关闭前缀 | 开启热前缀 |
|---|---:|---:|
| 5 次计时的整批命中数 | `[0,0,0,0,0]` | `[128,128,128,128,128]` |
| 需要重算的提示位置 | 180 | 52 |
| Decode 新增位置 | 124 | 124 |
| 回放总轮数 | 33 | 32 |
| 整批中位数（ms） | 829.497 | 805.695 |
| 输出 token/s | 154.31 | 158.87 |
| 峰值分配（MiB） | 15041.33 | 15033.36 |

**每批省下约 23.80 ms，耗时下降 2.87%，输出吞吐增加 2.95%。** 可以用第 5 节的页表规则解释这个差距。

- 每条 45 个输入只复用前两个整页，共命中 `4 × 32 = 128` 个位置，占所有提示位置的 `128 / 180 = 71.11%`。
- 冷输入首轮处理 128 个提示位置，次轮再处理 52 个提示位置和 2 个 Decode 位置。热缓存首轮直接处理 `4 × 13 = 52` 个提示位置，四条都能拿到首个输出。
- 总前向位置从 304 降到 176，但 124 个 Decode 位置仍需计算，后续 Query 也仍要读取缓存的 KV。整批只少了 1 轮前向。位置数无法直接换算为耗时占比，具体算子耗时需要 Profiler 才能确认。

相同的批量 4、预算 128、关闭前缀配置，在上述三组独立运行中分别得到 154.56、156.65 和 154.31 token/s。前缀收益使用第三组自己的对照。热缓存结果只代表该重复输入负载。若要评估在线体验，还需单独测量持续到达时的排队时间、首 token 延迟和后续 token 间隔。

### 7.5 复跑三组实验

先设置第 1 节的 `MODEL` 变量。下列 Bash 命令为每次运行保存单独的 JSON。比较时先核对 `device`、`dtype`、`prompt_lengths`、`cached_tokens_per_run`，再读 `elapsed_s` 和 `output_tokens_s`。

```bash
OUT=$(mktemp -d)
run_miniinfer_benchmark() {
    python -m benchmarks.benchmark --model "$MODEL" --device cuda \
        --dtype bfloat16 --num-blocks 512 --new-tokens 32 --warmup 1 --runs 5 "$@"
}
for b in 1 2 4 8 16 32 64
do
    run_miniinfer_benchmark --batch "$b" --budget 128 > "$OUT/batch_$b.json"
done
for t in 32 64 128 256 512 1024
do
    run_miniinfer_benchmark --batch 4 --budget "$t" > "$OUT/budget_$t.json"
done
run_miniinfer_benchmark --batch 4 --budget 128 > "$OUT/prefix_off.json"
run_miniinfer_benchmark --batch 4 --budget 128 --prefix > "$OUT/prefix_hot.json"
echo "$OUT"
```

<details>
<summary>没有 GPU 时，如何复现 64 条请求的调度轮数？</summary>

下列代码只调用调度器。它保留了输入长度与固定生成长度，用合法的占位 ID 模拟每次采样。关闭前缀复用并忽略 EOS 时，ID 的具体内容不会改变本例的调度。它不能用于估算吞吐量或验证文本质量。

```python
from statistics import mean
from miniinfer import EngineConfig, ModelConfig, SamplingParams
from miniinfer.engine.request import Request
from miniinfer.engine.scheduler import Scheduler

cfg = EngineConfig(device="cpu", max_num_seqs=64, max_num_batched_tokens=128,
                   enable_prefix_caching=False, block_size=16, num_blocks=512)
scheduler = Scheduler(cfg, ModelConfig())
params = SamplingParams(max_tokens=32, ignore_eos=True)
for i in range(64):
    scheduler.add(Request(i, [i + 1] * (45 if i < 10 else 46), params))

sizes, total, generated = [], 0, 0
while scheduler.waiting or scheduler.running:
    plan = scheduler.schedule()
    sizes.append(len(plan))
    decode = sum(w.request.is_decode for w in plan)
    n = sum(w.end - w.start for w in plan)
    total += n
    sampled = {w.request.request_id: 1000 for w in plan if w.sample}
    generated += len(sampled)
    done = scheduler.update(plan, sampled)
    print(len(sizes), len(plan), len(plan) - decode, decode, n, len(sampled), len(done))

assert (len(sizes), mean(sizes), total, generated) == (63, 33, 4918, 2048)
assert scheduler.blocks.reserved == 0 and len(scheduler.blocks.pool.free) == 512
```

</details>

## 8. 调试入口与实现范围

| 想确认的问题 | 推荐断点 | 观察变量 |
|---|---|---|
| 分词结果为什么比正文长 | [LLM.encode_chat](miniinfer/llm.py) | `messages`、模板输出与编码结果 |
| 请求为什么没有进入本轮 | [Scheduler.schedule](miniinfer/engine/scheduler.py) | `waiting`、`running`、`budget`、`req.pending` |
| 命中了哪些页 | [BlockManager.admit](miniinfer/cache/block_manager.py) | `hit`、`future`、`idle_hits`、`reserved`、`pool.refs` |
| 逻辑位置怎样映射到显存 | [prepare_batch](miniinfer/engine/model_runner.py) | `positions`、`writes`、`spans`、`sample_rows` |
| 两条请求是否相互可见 | [paged_attention](miniinfer/kernels/paged_attention.py) | `span.slots`、`pos`、`future`、`peak` |
| 第一个 token 在哪里产生 | [ModelRunner.execute](miniinfer/engine/model_runner.py) | `rows`、`logits.shape`、`selected`、`next_ids` |
| 为什么生成后 KV 数落后一位 | [Scheduler.update](miniinfer/engine/scheduler.py) | `work.end`、`r.computed`、`len(r.ids)`、`stop` |

当前支持标准 Qwen2 / Qwen2.5 dense SiLU 权重、单卡 CUDA 或 CPU。注意力通过 PyTorch 索引、分片和矩阵乘实现。未实现自定义 CUDA/Triton 内核、FlashAttention、CUDA Graph、抢占、张量并行或分布式通信。量化权重、LoRA 增量、滑窗与缩放 RoPE 也不在当前支持范围内。

继续阅读 [单层计算与双请求调试指南](docs/guide.md) 和 [自动化测试源码](tests/test_engine.py)。
