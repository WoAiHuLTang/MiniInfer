"""无需下载模型。在 CPU 对照 7B 配置下的完整权重结构和一个真实尺寸的随机层。"""
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM as HFModel
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding
from miniinfer import ModelConfig
from miniinfer.cache.kv_cache import BatchMetadata, Span
from miniinfer.models.qwen2 import Qwen2ForCausalLM, DecoderLayer
from miniinfer.layers.rotary_embedding import RotaryEmbedding


@torch.inference_mode()
def verify():
    torch.manual_seed(123)
    cfg = ModelConfig()
    hf_cfg = Qwen2Config(**{k: v for k, v in vars(cfg).items() if k != "eos_ids"},
                         use_sliding_window=False, sliding_window=None, attention_dropout=0.0)
    hf_cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
        hf_full = HFModel(hf_cfg)
        layer = DecoderLayer(cfg)
    ours = {k: v.shape for k, v in model.state_dict().items()}
    ref = {k: v.shape for k, v in hf_full.state_dict().items()}
    assert ours == ref, "参数键或形状不匹配"
    print("meta check:", len(ours), "tensors,", sum(p.numel() for p in model.parameters()), "params")
    # 两种前向共用同一组随机权重。实际只分配一层的参数。
    hf = Qwen2DecoderLayer(hf_cfg, 0).eval()
    layer.load_state_dict(hf.state_dict(), strict=True, assign=True)
    layer.eval()
    x = torch.randn(1, 6, cfg.hidden_size)
    pos = torch.arange(6)
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)(pos, x.dtype)
    ref_rope = Qwen2RotaryEmbedding(hf_cfg)(x, pos[None, :])
    for a, b in zip(rope, ref_rope):
        torch.testing.assert_close(a[:, 0], b[0])
    mask = torch.full((1, 1, 6, 6), float("-inf")).triu(1)
    expected = hf(x, attention_mask=mask, position_embeddings=ref_rope, use_cache=False)[0][0]
    # 在以下几行打断点，观察 [T,H] 和各个投影。
    y = layer.input_layernorm(x[0])
    torch.testing.assert_close(y, hf.input_layernorm(x)[0])
    a = layer.self_attn(y, rope)
    ref_a = hf.self_attn(y[None], position_embeddings=ref_rope, attention_mask=mask)[0][0]
    torch.testing.assert_close(a, ref_a, atol=1e-5, rtol=1e-5)
    h = layer.post_attention_layernorm(x[0] + a)
    torch.testing.assert_close(layer.mlp(h), hf.mlp(h), atol=1e-5, rtol=1e-5)
    actual = layer(x[0], rope)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    # 在同一组真实尺寸随机参数上，再用非连续页做一次 4+2 分块前向。
    bank = tuple(torch.empty(12, cfg.num_key_value_heads, cfg.head_dim) for _ in range(2))
    slots = torch.tensor([8, 9, 10, 11, 0, 1])
    pieces = []
    for start, end in [(0, 4), (4, 6)]:
        meta = BatchMetadata(pos[start:end], slots[start:end],
                             [Span(0, end-start, slots[:end])], tile_size=3)
        chunk_rope = tuple(t[start:end] for t in rope)
        pieces.append(layer(x[0, start:end], chunk_rope, meta, bank))
    paged = torch.cat(pieces, 0)
    torch.testing.assert_close(paged, expected, rtol=1e-5, atol=1e-5)
    print("RMSNorm / RoPE / GQA / SwiGLU / DecoderLayer / paged 4+2 passed")
    print("7B-sized random layer (paged 4+2), max_abs =", (paged-expected).abs().max().item())
    print("input", tuple(x.shape), "Q", (6, cfg.num_attention_heads, cfg.head_dim),
          "KV", (6, cfg.num_key_value_heads, cfg.head_dim))
    print("7B-sized random layer (FP32), max_abs =", (actual-expected).abs().max().item())


if __name__ == "__main__":
    torch.set_num_threads(min(8, torch.get_num_threads()))
    verify()
