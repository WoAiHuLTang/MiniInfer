"""固定新生成 token 数、排除模型加载和分词，记录同步端到端推理时间。"""

import argparse
import json
import statistics
import time
import torch

from miniinfer import DEFAULT_MODEL, LLM, SamplingParams


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--new-tokens", type=int, default=16)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--num-blocks", type=int, default=512)
    args = p.parse_args()
    if min(args.batch, args.runs, args.new_tokens) < 1 or args.warmup < 0:
        p.error("请检查 batch/runs/new-tokens 和 warmup")
    llm = LLM(args.model, max_num_seqs=args.batch, max_num_batched_tokens=args.budget,
              device=args.device, dtype=args.dtype, enable_prefix_caching=args.prefix,
              num_blocks=args.num_blocks)
    prompts = [llm.encode_chat([{"role":"user","content":f"请解释 Transformer 如何利用历史 KV 进行推理。例子 {i}"}])
               for i in range(args.batch)]
    params = SamplingParams(max_tokens=args.new_tokens, ignore_eos=True)
    device, dtype = llm.config.resolve()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(args.warmup):
        llm.engine.generate_ids(prompts, params)
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times, hits = [], []
    for _ in range(args.runs):
        sync()
        start = time.perf_counter()
        out = llm.engine.generate_ids(prompts, params)
        sync()
        times.append(time.perf_counter() - start)
        hits.append(sum(o.cached_tokens for o in out))
        assert sum(len(o.token_ids) for o in out) == args.batch * args.new_tokens
    median = statistics.median(times)
    print(json.dumps(dict(args=vars(args), torch=torch.__version__, dtype=str(dtype),
          device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
          prompt_lengths=list(map(len, prompts)), cached_tokens_per_run=hits,
          elapsed_s=times, median_s=median, output_tokens_s=args.batch*args.new_tokens/median,
          peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20
          if device.type == "cuda" else None), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
