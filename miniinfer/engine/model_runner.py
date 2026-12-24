"""将每轮调度结果打包为一组无 padding 的输入。"""
import torch

from ..cache.kv_cache import BatchMetadata, KVCache, Span
from ..layers.sampler import sample


def slots_for(table, length, block_size):
    return [table[i // block_size] * block_size + i % block_size for i in range(length)]


def prepare_batch(plan, cfg, device):
    tokens, positions, writes, spans, sample_rows = [], [], [], [], []

    def tensor(seq):
        return torch.tensor(seq, device=device, dtype=torch.long)

    for w in plan:
        r = w.request
        base = len(tokens)
        tokens.extend(r.ids[w.start:w.end])
        positions.extend(range(w.start, w.end))
        slots = slots_for(r.block_table, w.end, cfg.block_size)
        writes.extend(slots[w.start:w.end])
        spans.append(Span(base, len(tokens), tensor(slots)))
        if w.sample:
            sample_rows.append(len(tokens) - 1)
    meta = BatchMetadata(tensor(positions), tensor(writes), spans, cfg.kv_tile_size)
    return tensor(tokens), meta, tensor(sample_rows)


class ModelRunner:
    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model
        weight = model.model.embed_tokens.weight
        self.device = weight.device
        self.cache = KVCache(model.config, cfg, weight.device, weight.dtype)

    @torch.inference_mode()
    def execute(self, plan):
        ids, meta, rows = prepare_batch(plan, self.cfg, self.device)
        # 中间 Prefill 片段也要算完 28 层，但不需要输出词表分数。
        logits = self.model(ids, meta, self.cache, logits_indices=rows)
        selected = [w.request for w in plan if w.sample]
        if not selected:
            return {}
        if all(r.params.temperature == 0 for r in selected):
            next_ids = logits.argmax(-1)
        else:
            choices = []
            for r, z in zip(selected, logits):
                if r.params.seed is not None and r.generator is None:
                    r.generator = torch.Generator(device=self.device).manual_seed(r.params.seed)
                choices.append(sample(z, r.params, r.generator))
            next_ids = torch.stack(choices)
        return dict(zip((r.request_id for r in selected), next_ids.tolist()))
