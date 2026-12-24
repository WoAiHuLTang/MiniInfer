"""零引用的页按归还顺序排队。归还后旧数据可被命中，重新分配时才覆盖。"""
from collections import OrderedDict


class BlockPool:
    def __init__(self, count):
        self.free = OrderedDict.fromkeys(range(count))
        self.refs = [0] * count

    def allocate(self):
        if not self.free:
            raise RuntimeError("没有空闲 KV 页")
        block, _ = self.free.popitem(last=False)
        self.refs[block] = 1
        return block

    def retain(self, block):
        if self.refs[block] == 0:
            del self.free[block]
        self.refs[block] += 1

    def release(self, block):
        if self.refs[block] <= 0:
            raise RuntimeError(f"块 {block} 已释放")
        self.refs[block] -= 1
        if not self.refs[block]:
            self.free[block] = None
