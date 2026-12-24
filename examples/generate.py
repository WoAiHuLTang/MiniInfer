"""单卡对话示例，默认从 bzk 服务器的模型路径加载。"""
import argparse
from miniinfer import DEFAULT_MODEL, LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--prompt", action="append", help="传多个 --prompt 即可合批")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeat", type=int, default=1, help="重复同一组，观察前缀缓存")
    parser.add_argument("--no-prefix", action="store_true")
    args = parser.parse_args()
    questions = args.prompt or ["请用两句话解释大模型推理中的 KV Cache。"]
    params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature,
                            top_k=args.top_k, top_p=args.top_p, seed=args.seed)
    llm = LLM(model=args.model, device=args.device, dtype=args.dtype,
              max_num_batched_tokens=args.budget, num_blocks=args.num_blocks,
              block_size=args.block_size, enable_prefix_caching=not args.no_prefix)
    for i in range(args.repeat):
        for question, out in zip(questions, llm.generate(questions, params)):
            print(f"\n第 {i+1} 次 | 输入 {out.prompt_tokens} | 缓存命中 {out.cached_tokens}"
                  f" | 输出 {len(out.token_ids)} | 结束原因 {out.finish_reason}")
            print("问", question)
            print("答", out.text)


if __name__ == "__main__":
    main()
