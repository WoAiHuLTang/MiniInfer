"""模型参数从本地 config.json 读取，运行参数由 LLM(...) 指定。"""
import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch

DEFAULT_MODEL = "/home/bzk/PycharmProjects/mini_llm_inference/Qwen2.5-7B-Instruct"


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int = 3584
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    intermediate_size: int = 18944
    vocab_size: int = 152064
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = False
    eos_ids: tuple[int, ...] = (151645, 151643)

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dir(cls, directory):
        root = Path(directory)
        d = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if d.get("model_type") != "qwen2" or d.get("hidden_act", "silu") != "silu":
            raise ValueError("需要标准 Qwen2 / Qwen2.5 dense SiLU 模型")
        if d.get("use_sliding_window") or d.get("rope_scaling") or d.get("quantization_config"):
            raise ValueError("此实现不支持滑窗、缩放 RoPE 或量化权重")
        gen = root / "generation_config.json"
        g = json.loads(gen.read_text(encoding="utf-8")) if gen.exists() else {}
        eos = g.get("eos_token_id", d.get("eos_token_id"))
        eos = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
        args = {f.name: d[f.name] for f in fields(cls) if f.name in d and f.name != "eos_ids"}
        c = cls(**args, eos_ids=eos)
        if (c.hidden_size % c.num_attention_heads or c.head_dim % 2
                or c.num_attention_heads % c.num_key_value_heads
                or d.get("head_dim", c.head_dim) != c.head_dim):
            raise ValueError("不支持的 attention 头配置")
        return c

    def kv_bytes_per_token(self, dtype):
        return (2 * self.num_hidden_layers * self.num_key_value_heads
                * self.head_dim * torch.empty((), dtype=dtype).element_size())


@dataclass(frozen=True)
class EngineConfig:
    model: str = DEFAULT_MODEL
    device: str = "auto"
    dtype: str = "auto"
    max_num_seqs: int = 4
    max_num_batched_tokens: int = 256
    max_model_len: int = 4096
    block_size: int = 16
    num_blocks: int = 512
    enable_prefix_caching: bool = True
    kv_tile_size: int = 256

    def __post_init__(self):
        for key in ("max_num_seqs", "max_num_batched_tokens", "block_size",
                    "num_blocks", "max_model_len", "kv_tile_size"):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError(f"{key} 必须为正整数")

    def resolve(self):
        name = self.device if self.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        dev = torch.device(name)
        if dev.type not in ("cuda", "cpu"):
            raise ValueError("仅支持单张 CUDA 卡或 CPU")
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请检查 torch 版本和显卡驱动")
        types = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
        if self.dtype == "auto":
            if dev.type == "cpu":
                return dev, torch.float32
            with torch.cuda.device(dev):
                return dev, torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if self.dtype not in types:
            raise ValueError("dtype 为 auto、float32、float16 或 bfloat16")
        return dev, types[self.dtype]
