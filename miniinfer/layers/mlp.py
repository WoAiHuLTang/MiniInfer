from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, m = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(h, m, bias=False)
        self.up_proj = nn.Linear(h, m, bias=False)
        self.down_proj = nn.Linear(m, h, bias=False)

    def forward(self, x):
        # [T,3584] -> 两路 [T,18944] -> [T,3584]
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
