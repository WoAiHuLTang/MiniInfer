"""用 PyTorch 索引算子实现分页写入。各请求只写自己的新位置。"""


def store_kv_cache(k, v, layer_cache, slot_mapping):
    k_bank, v_bank = layer_cache
    k_bank.index_copy_(0, slot_mapping, k)
    v_bank.index_copy_(0, slot_mapping, v)
