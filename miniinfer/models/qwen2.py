"""手写 Qwen2.5-Instruct。模块名字对齐官方 safetensors，推理时不会调用 HF 的模型。"""
import json
from pathlib import Path

import torch
from torch import nn
from safetensors import safe_open

from ..config import ModelConfig
from ..layers.attention import Attention
from ..layers.rmsnorm import RMSNorm
from ..layers.rotary_embedding import RotaryEmbedding
from ..layers.mlp import MLP


class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, rope, meta=None, layer_cache=None):
        h = x + self.self_attn(self.input_layernorm(x), rope, meta, layer_cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen2Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

    def forward(self, input_ids, meta=None, kv_cache=None):
        x = self.embed_tokens(input_ids)
        positions = (torch.arange(input_ids.numel(), device=input_ids.device)
                     if meta is None else meta.positions)
        rope = self.rotary_emb(positions, x.dtype)  # 一轮只算一次，28 层复用
        for i, layer in enumerate(self.layers):
            layer_cache = None if kv_cache is None else kv_cache[i]
            x = layer(x, rope, meta, layer_cache)
        return self.norm(x)


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = Qwen2Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, meta=None, kv_cache=None, logits_indices=None):
        """一维输入 [T]，无 meta 时表示单条完整序列。返回 [选中位置数,V]。"""
        if input_ids.ndim != 1 or not input_ids.numel():
            raise ValueError("input_ids 应为非空一维 Token 序列")
        if (meta is None) != (kv_cache is None):
            raise ValueError("meta 和 kv_cache 需要同时提供")
        x = self.model(input_ids, meta, kv_cache)
        if logits_indices is not None:
            x = x.index_select(0, logits_indices)
        return self.lm_head(x)

    @classmethod
    def from_pretrained(cls, directory, device, dtype):
        """在 meta 上创建空结构，逐个参数读取，避免先分配一套随机的 7B 权重。"""
        root = Path(directory)
        cfg = ModelConfig.from_dir(root)
        with torch.device("meta"):
            model = cls(cfg)
        params = dict(model.named_parameters())
        index = root / "model.safetensors.index.json"
        if index.exists():
            mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            if any(Path(name).name != name for name in mapping.values()):
                raise ValueError("请使用模型目录下的标准分片文件名")
            paths = sorted({root / f for f in mapping.values()})
        else:
            paths = [root / "model.safetensors"]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"缺少 safetensors 文件 {path}")
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for name in f.keys():
                    if name not in params:
                        if cfg.tie_word_embeddings and name == "lm_head.weight":
                            continue
                        raise ValueError(f"未预期的权重或重复的键 {name}")
                    tensor = f.get_tensor(name)
                    if tensor.shape != params.pop(name).shape:
                        raise ValueError(f"{name} 形状不匹配: {list(tensor.shape)}")
                    owner, leaf = name.rsplit(".", 1)
                    value = tensor.to(device=device, dtype=dtype, copy=True)
                    setattr(model.get_submodule(owner), leaf, nn.Parameter(value, requires_grad=False))
        if params:
            raise ValueError(f"缺失权重 {list(params)[:5]}")
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        return model.eval()
