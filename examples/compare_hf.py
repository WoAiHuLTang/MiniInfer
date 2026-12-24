"""在真实权重上核对六个位置的 logits。默认先释放 HF 模型再加载 MiniInfer0。"""
import argparse
import gc
import torch
from transformers import Qwen2ForCausalLM as HFModel
from miniinfer import DEFAULT_MODEL, EngineConfig, SamplingParams
from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.engine.model_runner import prepare_batch


def report(name, actual, ref, dtype):
    actual = actual.float().cpu()
    err = (actual - ref).abs()
    print(name, "shape", tuple(actual.shape), "mean_abs", err.mean().item(),
          "max_abs", err.max().item(), "last_top1", actual[-1].argmax().item(),
          "HF_last_top1", ref[-1].argmax().item())
    if not torch.isfinite(err).all():
        raise AssertionError("检测到 NaN 或 Inf")
    if dtype == torch.float32:
        torch.testing.assert_close(actual, ref, rtol=1e-3, atol=1e-3)
    elif not torch.equal(actual.argmax(-1), ref.argmax(-1)):
        print("注意：部分位置的 top1 不同。请检查前两名分差，必要时切到 FP32 做定位。")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--strict", action="store_true", help="额外要求所有位置的 top1 相同")
    args = parser.parse_args()
    cfg = EngineConfig(model=args.model, device=args.device, dtype=args.dtype, num_blocks=4,
                       block_size=4, max_num_batched_tokens=4, kv_tile_size=4)
    device, dtype = cfg.resolve()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    ids = [11, 12, 13, 14, 15, 16]
    x = torch.tensor(ids, device=device)
    print("HF reference:", device, dtype, flush=True)
    hf = HFModel.from_pretrained(cfg.model, local_files_only=True, use_safetensors=True,
                                 torch_dtype=dtype, attn_implementation="eager",
                                 sliding_window=None).eval().to(device)
    ref = hf(x[None], use_cache=False).logits[0].float().cpu()
    del hf
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    e = LLMEngine(cfg)
    model = e.runner.model
    dense = model(x)
    report("MiniInfer0 dense", dense, ref, dtype)
    e.add_request(ids, SamplingParams(max_tokens=1))
    pieces = []
    while e.busy:
        plan = e.scheduler.schedule()
        tokens, meta, _ = prepare_batch(plan, cfg, device)
        scores = model(tokens, meta, e.runner.cache)
        pieces.append(scores)
        sampled = {0: scores[-1].argmax().item()} if plan[0].sample else {}
        e.scheduler.update(plan, sampled)
    paged = torch.cat(pieces)
    report("MiniInfer0 paged 4+2", paged, ref, dtype)
    if args.strict:
        for result in (dense, paged):
            if not torch.equal(result.argmax(-1).cpu(), ref.argmax(-1)):
                raise AssertionError("top1 不一致")
    print("固定输入仅用于对照。BF16 / FP16 默认报告误差，--strict 额外检查 top1。")


if __name__ == "__main__":
    main()
