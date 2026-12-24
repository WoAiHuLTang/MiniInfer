from dataclasses import dataclass, field
from ..layers.sampler import SamplingParams


@dataclass
class Request:
    request_id: int
    ids: list[int]
    params: SamplingParams
    prompt_len: int = field(init=False)
    computed: int = 0
    cached_tokens: int = 0
    block_table: list[int] = field(default_factory=list)
    status: str = "waiting"
    generator: object = None

    def __post_init__(self):
        self.prompt_len = len(self.ids)

    @property
    def is_decode(self):
        return len(self.ids) > self.prompt_len

    @property
    def pending(self):
        return len(self.ids) - self.computed

    @property
    def max_computed(self):
        # 最后一个采样结果直接返回，无需再为它写 KV。
        return self.prompt_len + self.params.max_tokens - 1


@dataclass(frozen=True)
class Work:
    request: Request
    start: int
    end: int
    sample: bool


@dataclass
class RequestOutput:
    request_id: int
    token_ids: list[int]
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int
    text: str = ""
