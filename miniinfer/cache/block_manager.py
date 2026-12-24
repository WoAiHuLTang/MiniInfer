from .block_pool import BlockPool
from .prefix_cache import PrefixCache


class BlockManager:
    def __init__(self, cfg):
        self.size = cfg.block_size
        self.pool = BlockPool(cfg.num_blocks)
        self.prefix = PrefixCache(self.size) if cfg.enable_prefix_caching else None
        self.reserved = 0

    def pages(self, tokens):
        return (tokens + self.size - 1) // self.size

    def admit(self, req):
        # 预留足够的逻辑配额而不提前占用所有物理页，防止并发请求相互卡死。
        hit = self.prefix.match(req.ids) if self.prefix else []
        future = self.pages(req.max_computed) - len(hit)
        idle_hits = sum(self.pool.refs[p] == 0 for p in hit)
        if self.reserved + future + idle_hits > len(self.pool.free):
            return False
        for page in hit:
            self.pool.retain(page)
        req.block_table = hit
        req.cached_tokens = req.computed = len(hit) * self.size
        self.reserved += future
        return True

    def extend(self, req, end):
        while len(req.block_table) < self.pages(end):
            page = self.pool.allocate()
            if self.prefix:
                self.prefix.invalidate(page)
            req.block_table.append(page)
            self.reserved -= 1

    def commit(self, work):
        # 仅在所有层的 KV 都写完后发布。可写的尾页始终私有。
        if self.prefix:
            r = work.request
            for idx in range(work.start // self.size, work.end // self.size):
                self.prefix.publish(r.ids, r.block_table[idx], (idx + 1) * self.size)

    def release(self, req):
        self.reserved -= self.pages(req.max_computed) - len(req.block_table)
        for page in req.block_table:
            self.pool.release(page)
        req.block_table.clear()
