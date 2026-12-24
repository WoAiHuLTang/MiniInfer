from pathlib import Path
from transformers import AutoTokenizer

from .config import DEFAULT_MODEL, EngineConfig
from .engine.llm_engine import LLMEngine
from .layers.sampler import SamplingParams


class LLM:
    def __init__(self, model=DEFAULT_MODEL, **kwargs):
        root = Path(model).expanduser()
        if not (root / "config.json").is_file():
            raise FileNotFoundError(f"找不到 {root}/config.json，请指定本地模型目录")
        self.config = EngineConfig(model=str(root), **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True,
                                                        trust_remote_code=False)
        self.engine = LLMEngine(self.config)

    def encode_chat(self, messages):
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )

    def generate_ids(self, prompts, sampling_params=None):
        outputs = self.engine.generate_ids(prompts, sampling_params or SamplingParams())
        for out in outputs:
            out.text = self.tokenizer.decode(out.token_ids, skip_special_tokens=True)
        return outputs

    def chat(self, messages, sampling_params=None):
        return self.generate_ids([self.encode_chat(messages)], sampling_params)[0]

    def generate(self, prompts, sampling_params=None, *, use_chat_template=True, system=None):
        if isinstance(prompts, str):
            prompts = [prompts]
        encoded = []
        for prompt in prompts:
            if use_chat_template:
                messages = [] if system is None else [{"role": "system", "content": system}]
                messages.append({"role": "user", "content": prompt})
                encoded.append(self.encode_chat(messages))
            else:
                encoded.append(self.tokenizer.encode(prompt, add_special_tokens=False))
        return self.generate_ids(encoded, sampling_params)
