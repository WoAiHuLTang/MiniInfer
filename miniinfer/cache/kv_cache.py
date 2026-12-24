"""物理布局 [layer, K/V, block, offset, kv_head, head_dim]。"""
from dataclasses import dataclass
import torch


@dataclass
class Span:
    start: int                # 在合批 Q 中的左端点
    end: int                  # 右端点，不包含
    slots: torch.Tensor       # 该请求从位置 0 到本轮末尾的所有物理槽


@dataclass
class BatchMetadata:
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    spans: list[Span]
    tile_size: int


class KVCache:
    def __init__(self, cfg, engine, device, dtype):
        self.data = torch.empty(
            cfg.num_hidden_layers, 2, engine.num_blocks, engine.block_size,
            cfg.num_key_value_heads, cfg.head_dim, device=device, dtype=dtype
        )

    def __getitem__(self, layer_idx):
        k, v = self.data[layer_idx].unbind(0)
        # 展平 block 与 offset 维，物理槽 = block_id * block_size + offset。
        return k.flatten(0, 1), v.flatten(0, 1)
