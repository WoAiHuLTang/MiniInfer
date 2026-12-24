"""对照三次不同阶段的 step，追踪合批、采样位置和物理块。仅输入 6 个固定 ID。"""
import argparse
from miniinfer import DEFAULT_MODEL, EngineConfig, SamplingParams
from miniinfer.engine.llm_engine import LLMEngine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    cfg = EngineConfig(model=args.model, device=args.device, block_size=4, num_blocks=16,
                       max_num_batched_tokens=4, kv_tile_size=4)
    e = LLMEngine(cfg)
    params = SamplingParams(max_tokens=3, ignore_eos=True)
    e.add_request([11,12,13,14,15,16], params)
    step = 0
    while e.busy:
        step += 1
        if step == 3:
            e.add_request([21,22,23], params)
        outputs = e.step()
        print(f"\nstep {step}  (request_id, start, end, sample) = {e.last_plan}")
        for r in e.scheduler.running:
            print(f"  req {r.request_id} 已算 {r.computed} 已知 {len(r.ids)} "
                  f"页表 {r.block_table} 新输出 {r.ids[r.prompt_len:]}")
        for o in outputs:
            print(f"  req {o.request_id} 已完成并归还页，生成 ID {o.token_ids}")


if __name__ == "__main__":
    main()
