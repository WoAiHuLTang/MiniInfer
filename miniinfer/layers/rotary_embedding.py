"""Qwen2 的前后半维配对。positions 是每个请求内的位置，不能用合批下标。"""
import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, theta):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, positions, dtype):
        exponents = torch.arange(0, self.dim, 2, device=positions.device).float() / self.dim
        inv_freq = 1.0 / (self.theta ** exponents)
        angles = positions.float()[:, None] * inv_freq[None, :]
        phase = torch.cat([angles, angles], dim=-1).unsqueeze(1)
        return phase.cos().to(dtype), phase.sin().to(dtype)  # [T,1,128]


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin
