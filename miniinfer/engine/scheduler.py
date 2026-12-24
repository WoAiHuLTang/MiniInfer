from collections import deque
from .request import RequestOutput, Work
from ..cache.block_manager import BlockManager


class Scheduler:
    """同步调度。每一轮优先安排 Decode，剩余预算分配给分块 Prefill。"""
    def __init__(self, cfg, model_cfg):
        self.cfg = cfg
        self.mc = model_cfg
        self.blocks = BlockManager(cfg)
        self.waiting = deque()
        self.running = []

    def add(self, req):
        if not req.ids or any(type(i) is not int or not 0 <= i < self.mc.vocab_size for i in req.ids):
            raise ValueError("输入必须是非空且合法的 token ID 列表")
        if req.prompt_len + req.params.max_tokens > min(self.cfg.max_model_len,
                                                         self.mc.max_position_embeddings):
            raise ValueError("输入长度 + max_tokens 超过 max_model_len 或模型上限")
        if self.blocks.pages(req.max_computed) > self.cfg.num_blocks:
            raise ValueError("此请求无法装进整个 KV 池，请增加 num_blocks 或减少长度")
        self.waiting.append(req)

    def schedule(self):
        while self.waiting and len(self.running) < self.cfg.max_num_seqs:
            if not self.blocks.admit(self.waiting[0]):
                break
            req = self.waiting.popleft()
            req.status = "running"
            self.running.append(req)
        budget = self.cfg.max_num_batched_tokens
        plan = []
        for req in sorted(self.running, key=lambda r: not r.is_decode):
            if budget == 0:
                break
            n = min(req.pending, budget)
            end = req.computed + n
            self.blocks.extend(req, end)
            plan.append(Work(req, req.computed, end, end == len(req.ids)))
            budget -= n
        # 同优先级轮转，避免小预算下某条长请求永远占住第一个位置。
        if self.running:
            self.running.append(self.running.pop(0))
        if self.waiting and not plan:
            raise RuntimeError("调度没有进展")
        return plan

    def update(self, plan, sampled):
        finished = []
        for work in plan:
            r = work.request
            self.blocks.commit(work)
            r.computed = work.end
            if not work.sample:
                continue
            token = sampled[r.request_id]
            r.ids.append(token)
            stop = not r.params.ignore_eos and token in self.mc.eos_ids
            if stop or len(r.ids) - r.prompt_len == r.params.max_tokens:
                r.status = "finished"
                self.running.remove(r)
                self.blocks.release(r)
                finished.append(RequestOutput(r.request_id, r.ids[r.prompt_len:],
                                              "stop" if stop else "length",
                                              r.prompt_len, r.cached_tokens))
        return finished

    def cancel(self, request_id):
        for queue in (self.waiting, self.running):
            for req in queue:
                if req.request_id == request_id:
                    queue.remove(req)
                    if req.status == "running":
                        self.blocks.release(req)
                    req.status = "cancelled"
                    return True
        return False
