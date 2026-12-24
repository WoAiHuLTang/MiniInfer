from itertools import count

from .model_runner import ModelRunner
from .request import Request
from .scheduler import Scheduler
from ..models.qwen2 import Qwen2ForCausalLM


class LLMEngine:
    """不依赖 tokenizer 的 ID 级引擎。支持在两次 step 之间加入或取消请求。"""
    def __init__(self, cfg, model=None):
        if model is None:
            device, dtype = cfg.resolve()
            model = Qwen2ForCausalLM.from_pretrained(cfg.model, device, dtype)
        self.runner = ModelRunner(cfg, model.eval())
        self.scheduler = Scheduler(cfg, model.config)
        self.counter = count()
        self.last_plan = []

    @property
    def busy(self):
        return bool(self.scheduler.waiting or self.scheduler.running)

    def add_request(self, token_ids, params):
        r = Request(next(self.counter), list(token_ids), params)
        self.scheduler.add(r)
        return r.request_id

    def cancel(self, request_id):
        return self.scheduler.cancel(request_id)

    def step(self):
        plan = self.scheduler.schedule()
        self.last_plan = [(w.request.request_id, w.start, w.end, w.sample) for w in plan]
        if not plan:
            return []
        try:
            sampled = self.runner.execute(plan)
        except Exception:
            # 这些页还没发布，失败时只归还未完成请求占用的页。
            for r in self.scheduler.running.copy():
                self.cancel(r.request_id)
            raise
        return self.scheduler.update(plan, sampled)

    def generate_ids(self, prompts, params):
        if self.busy:
            raise RuntimeError("先处理完手动提交的请求再使用 generate_ids")
        order, results = [], {}
        try:
            for ids in prompts:
                order.append(self.add_request(ids, params))
            while self.busy:
                for output in self.step():
                    results[output.request_id] = output
        finally:
            for key in order:
                if key not in results:
                    self.cancel(key)
        return [results[key] for key in order]
