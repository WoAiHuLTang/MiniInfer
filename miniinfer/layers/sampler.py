import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None
    ignore_eos: bool = False

    def __post_init__(self):
        if not isinstance(self.max_tokens, int) or self.max_tokens <= 0:
            raise ValueError("max_tokens 必须是正整数")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature 必须为非负有限数")
        if not isinstance(self.top_k, int) or self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("top_k >= 0, 0 < top_p <= 1")


def sample(logits, params, generator=None):
    """给一行 logits，返回一个标量张量。由调用方合并传回 CPU。"""
    if params.temperature == 0:
        return logits.argmax(dim=-1)
    z = (logits.float() - logits.float().max()) / params.temperature
    if 0 < params.top_k < z.numel():
        z, ids = z.topk(params.top_k)
    else:
        ids = torch.arange(z.numel(), device=z.device)
    if params.top_p < 1.0:
        z, order = z.sort(descending=True)
        ids = ids[order]
        p = z.softmax(-1)
        # 保留使累积概率第一次达到阈值的那个 token。
        z = z.masked_fill(p.cumsum(-1) - p >= params.top_p, float("-inf"))
    choice = torch.multinomial(z.softmax(-1), 1, generator=generator)
    return ids[choice].squeeze(0)
