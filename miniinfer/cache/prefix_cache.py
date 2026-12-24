"""用完整前缀元组作为字典键。仅在单模型实例内共享已计算完的整页。"""


class PrefixCache:
    def __init__(self, block_size):
        self.size = block_size
        self.by_prefix = {}
        self.by_block = {}

    def match(self, ids):
        hits = []
        # 至少保留最后一个 prompt token，用其 logits 预测第一条输出。
        for end in range(self.size, len(ids), self.size):
            page = self.by_prefix.get(tuple(ids[:end]))
            if page is None:
                break
            hits.append(page)
        return hits

    def publish(self, ids, page, end):
        key = tuple(ids[:end])
        if key not in self.by_prefix:
            self.by_prefix[key] = page
            self.by_block[page] = key

    def invalidate(self, page):
        key = self.by_block.pop(page, None)
        if key is not None:
            del self.by_prefix[key]
