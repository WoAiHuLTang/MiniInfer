"""PyTorch 分页注意力。沿 KV 方向分片读取并在线合并 softmax。
q 为 [总新增 token 数, Q 头数, head_dim]。不同请求的注意力严格分开。
"""
import torch


def dense_attention(q, k, v):
    """单请求、无历史的全量对照路径，结构接近 HF eager。"""
    ratio = q.size(1) // k.size(1)
    q = q.transpose(0, 1)
    k = k.transpose(0, 1).repeat_interleave(ratio, dim=0)
    v = v.transpose(0, 1).repeat_interleave(ratio, dim=0)
    scores = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5
    mask = torch.ones(q.size(1), k.size(1), device=q.device, dtype=torch.bool).triu(1)
    probs = scores.masked_fill(mask, float("-inf")).softmax(-1, dtype=torch.float32)
    return (probs.to(v.dtype) @ v).transpose(0, 1)


def paged_attention(q, layer_cache, meta):
    k_bank, v_bank = layer_cache
    _, heads, dim = q.shape
    kv_heads = k_bank.size(1)
    group = heads // kv_heads
    pieces = []
    for span in meta.spans:
        n = span.end - span.start
        pos = meta.positions[span.start:span.end]
        # [4, 7*n, 128]，每个 KV 头负责 7 个 Q 头。无需展开 KV。
        query = q[span.start:span.end].transpose(0, 1).reshape(kv_heads, group*n, dim).float()
        peak = denom = acc = None
        for left in range(0, span.slots.numel(), meta.tile_size):
            slots = span.slots[left:left+meta.tile_size]
            k = k_bank.index_select(0, slots).transpose(0, 1).float()
            v = v_bank.index_select(0, slots).transpose(0, 1).float()
            scores = torch.bmm(query, k.transpose(1, 2)) * dim ** -0.5
            cols = torch.arange(left, left+slots.numel(), device=q.device)
            future = cols[None, :] > pos[:, None]
            scores.view(kv_heads, group, n, -1).masked_fill_(future, float("-inf"))
            tile_peak = scores.amax(-1, keepdim=True)
            # 第一片从 Key 0 开始，每个 Query 至少有一个合法 Key。
            # 后续片段可能完全不可见，必须用合并后的峰值再取指数。
            new_peak = tile_peak if peak is None else torch.maximum(peak, tile_peak)
            weight = (scores - new_peak).exp()
            weighted_v = torch.bmm(weight, v)
            if peak is None:
                acc, denom = weighted_v, weight.sum(-1, keepdim=True)
            else:
                rescale = (peak - new_peak).exp()
                acc = acc * rescale + weighted_v
                denom = denom * rescale + weight.sum(-1, keepdim=True)
            peak = new_peak
        y = (acc / denom).reshape(heads, n, dim).transpose(0, 1)
        pieces.append(y.to(q.dtype))
    return torch.cat(pieces, dim=0)
