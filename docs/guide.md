# 用一个请求读懂 MiniInfer

## 从 Qwen2.5-7B-Instruct 的第 0 层开始

模型配置以你的本地 config.json 为准。下表用标准权重、单条 6 Token 请求演示。这里把多条请求的新位置拼成一维 T，所以不额外保留 batch=1 维。验证脚本会将 HF 的 [1,T,H] 按 [0] 取出再比较。

| 顺序 | 断点 | 输入或输出 |
|---|---|---|
| 1 | models/qwen2.py 的 Qwen2Model.forward | embed_tokens 把 [6] 变为 [6,3584] |
| 2 | layers/rmsnorm.py | 最后一维求均方，FP32 归一化，再恢复原 dtype |
| 3 | layers/attention.py 的 q_proj、k_proj、v_proj | Q [6,28,128]，K/V 各 [6,4,128] |
| 4 | layers/rotary_embedding.py | Q/K 旋转，V 保持不变。各请求位置独立。频率基数 1000000 |
| 5 | kernels/store_kv_cache.py | 按 slot_mapping 写入当前层已旋转的 K 和原始 V |
| 6 | kernels/paged_attention.py | 每个 KV 头对应 7 个 Q 头。全量分数逻辑形状 [28,6,6] |
| 7 | layers/attention.py 的 o_proj | 合头后回到 [6,3584]，然后加第一次残差 |
| 8 | layers/mlp.py | 先做第二次 RMSNorm。gate/up 各 [6,18944]，激活、相乘、down 回到 [6,3584] |
| 9 | models/qwen2.py 的 DecoderLayer.forward | 加第二次残差，同一片段进入下一层 |
| 10 | Qwen2ForCausalLM.forward | 28 层与 final norm 后，全量 logits [6,152064]，只选最后位置时 [1,152064] |

注意 Q、K、V 投影都有偏置，o_proj 和 MLP 的三个投影没有偏置。7B-Instruct 的 lm_head 和 embed_tokens 是独立权重。加载时沿用 HF 权重名，不会拷贝出另一套完整模型。

## 追踪 4+2 的分块 Prefill

运行 `python -m examples.trace`。这是固定整数输入，不代表自然语言。

| step | A 本轮处理 | B 本轮处理 | 哪些位置需要采样 |
|---|---|---|---|
| 1 | 11,12,13,14 | 未加入 | 无，A 的 prompt 还剩 15,16 |
| 2 | 15,16 | 未加入 | A 的最后一行，得到 y1 |
| 3 | y1 | 21,22,23 | 在合批输入上选第 0、3 行 |
| 4 | y2 | B 的第一个输出 | 各取一行，A 结束 |
| 5 | 已归还页 | B 的第二个输出 | B 结束 |

在 engine/model_runner.py 的 prepare_batch 看 step 3。positions=[6,0,1,2]。A 的表是 [0,1]，B 是 [2]，页大小为 4，所以新位置的 slot_mapping=[6,8,9,10]。A 能看到自己位置 0 至 6，B 的第 0 行只能看到自己的位置 0。当前每层的历史 K/V 被后续调用读取，层间传递的是本轮新增位置的隐藏状态。

在 engine/scheduler.py 的 update 处比较 `r.computed` 和 `len(r.ids)`。第 2 轮采样之前二者都是 6，追加 y1 后变成 6 和 7。y1 需要下一次 forward 才会写入 KV。最后一个生成 ID 已经达到结束条件时不再回送。

## 物理页与共享前缀

位置 p 的物理槽是 table[p // B] * B + p % B。block_pool 管引用计数，block_manager 管请求如何申请和归还页。没有被使用的页留在空闲队列里，数据在重新分配时才失效。相同完整前缀可直接增加引用，最后的可写页不共享。

- 匹配时至少保留末 Token 以便重算 logits。B=4、长度 8 的完全重复请求通常命中 4 个 Token，长度 9 则最多命中 8 个。
- 只有整轮所有层 forward 成功以后，才将新完成的整页发布给其他请求。同一时刻新入队的两个相同 prompt 可能各算一次。
- 前缀键为从开头到当前页结尾的 Token 元组，避免仅用本页内容造成错误复用。保留这一实现便于调试，长序列下有额外 CPU 和内存开销。
- 调度先做容量准入，再按需分配物理页。每条已接纳的请求获得足够完成生成上限的配额。等待队首申请不到时暂缓新请求，已接纳请求继续执行。策略偏保守，尚未实现抢占。
- 分片 softmax 维护每行的累计最大值 m、加权和 a 和归一化因子 d。新片段出现更大峰值时，旧的 a 与 d 同时乘 exp(m_old−m_new)，再加上当前分片的贡献，最后输出 a/d。若一整片都是未来位置，其贡献应为零。

## 自己动手的顺序

1. 在 examples/verify_layer.py 旁边新写一个 RMSNorm，复用同一份 weight 对照。
2. 将 GQA 的 dense 路径按 4 组、每组 7 头重写，比较不展开 KV 的结果。
3. 将 kv_tile_size 设为 1、3、256，验证全量和分页路径仍然接近。
4. 把请求 B 改成 5 个输入 Token，确认第 3 轮只给 A 采样。
5. 修改调度预算或缓存策略前先保留测试基线。比较首 Token 时间、生成吞吐与命中率，并说明负载及代价。

## 参考资料

- [Qwen2.5-7B-Instruct 官方模型配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json)
- [官方生成配置](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/generation_config.json)
- [Transformers 4.51.3 的 Qwen2 实现](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen2/modeling_qwen2.py)
- [PagedAttention 论文](https://arxiv.org/abs/2309.06180)
- [vLLM 的前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)
