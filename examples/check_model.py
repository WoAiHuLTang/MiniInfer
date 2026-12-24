"""只检查本地目录、权重头部、分词器和资源需求，不将模型搬入显存。"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from miniinfer import DEFAULT_MODEL, EngineConfig, ModelConfig
from miniinfer.models.qwen2 import Qwen2ForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()
    root = Path(args.model).expanduser()
    if not (root / "config.json").is_file():
        parser.error(f"找不到 {root}/config.json，请用 --model 指定模型目录")
    cfg = ModelConfig.from_dir(root)
    opts = EngineConfig(str(root), device=args.device, dtype=args.dtype,
                        num_blocks=args.num_blocks, block_size=args.block_size)
    device, dtype = opts.resolve()
    print("model:", root)
    print(cfg)
    with torch.device("meta"):
        empty = Qwen2ForCausalLM(cfg)
    expected = {k: tuple(t.shape) for k, t in empty.named_parameters()}
    index = root / "model.safetensors.index.json"
    filenames = (set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                 if index.exists() else {"model.safetensors"})
    for filename in sorted(filenames):
        if Path(filename).name != filename:
            raise ValueError("请使用同一目录下的标准分片")
        with safe_open(str(root / filename), framework="pt", device="cpu") as f:
            for key in f.keys():
                if cfg.tie_word_embeddings and key == "lm_head.weight":
                    continue
                actual = tuple(f.get_slice(key).get_shape())
                target = expected.pop(key, None)
                if actual != target:
                    raise ValueError(f"{key} 键或形状不匹配: {actual} vs {target}")
    if expected:
        raise ValueError(f"缺少权重 {list(expected)[:5]}")
    tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True)
    ids = tok.apply_chat_template([{"role":"user","content":"你好"}],
                                  tokenize=True, add_generation_prompt=True)
    print(f"{len(filenames)} shards OK, chat template OK ({len(ids)} tokens)")
    weights = sum(p.numel() for p in empty.parameters()) * torch.empty((), dtype=dtype).element_size()
    pool = cfg.kv_bytes_per_token(dtype) * opts.num_blocks * opts.block_size
    print(f"{device} {dtype} | weights {weights/2**30:.2f} GiB | KV pool {pool/2**20:.1f} MiB")
    print("额外开销包括中间张量、算子工作空间和 CUDA 上下文。")
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        print(f"GPU free {free/2**30:.2f} / {total/2**30:.2f} GiB")
        if free < weights + pool:
            raise SystemExit("空闲显存小于权重与缓存之和，请切换设备或减少 KV 页数。")


if __name__ == "__main__":
    main()
