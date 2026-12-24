from torch import nn
from .rotary_embedding import rotate
from ..kernels.paged_attention import dense_attention, paged_attention
from ..kernels.store_kv_cache import store_kv_cache


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden_size
        self.dim = cfg.head_dim
        kv = cfg.num_key_value_heads * self.dim
        self.q_proj = nn.Linear(h, h, bias=True)
        self.k_proj = nn.Linear(h, kv, bias=True)
        self.v_proj = nn.Linear(h, kv, bias=True)
        self.o_proj = nn.Linear(h, h, bias=False)

    def forward(self, x, rope, meta=None, layer_cache=None):
        t = x.size(0)
        q = self.q_proj(x).view(t, -1, self.dim)  # [T,28,128]
        k = self.k_proj(x).view(t, -1, self.dim)  # [T, 4,128]
        v = self.v_proj(x).view(t, -1, self.dim)
        q, k = rotate(q, *rope), rotate(k, *rope)
        if meta is None:
            y = dense_attention(q, k, v)
        else:
            store_kv_cache(k, v, layer_cache, meta.slot_mapping)
            y = paged_attention(q, layer_cache, meta)
        return self.o_proj(y.reshape(t, -1))
