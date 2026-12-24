import tempfile
from pathlib import Path
from unittest import TestCase

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM as HFModel, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from miniinfer import LLM, EngineConfig, SamplingParams, ModelConfig
from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.engine.model_runner import prepare_batch, slots_for
from miniinfer.models.qwen2 import Qwen2ForCausalLM
from miniinfer.cache.block_pool import BlockPool
from miniinfer.layers.sampler import sample

S = SamplingParams
torch.set_num_threads(2)


def fixture(root, sharded=True):
    """离线创建可由两种引擎读取的真实 HF checkpoint 和本地测试 tokenizer。"""
    torch.manual_seed(731)
    cfg = Qwen2Config(hidden_size=56, intermediate_size=128, vocab_size=128,
                      num_hidden_layers=3, num_attention_heads=14, num_key_value_heads=2,
                      max_position_embeddings=512, rope_theta=1e6, bos_token_id=1,
                      eos_token_id=2, tie_word_embeddings=False, sliding_window=None)
    cfg._attn_implementation = "eager"
    model = HFModel(cfg).eval()
    model.generation_config.eos_token_id = [2, 3]
    model.save_pretrained(root, max_shard_size="64KB" if sharded else "10MB")
    backend = Tokenizer(WordLevel({str(i): i for i in range(128)}, unk_token="0"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="0", eos_token="2")
    tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{% if add_generation_prompt %}1{% endif %}"
    tok.save_pretrained(root)
    return model


class EngineTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.hf = fixture(cls.root)
        cls.model = Qwen2ForCausalLM.from_pretrained(cls.root, "cpu", torch.float32)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def engine(self, **kwargs):
        opts = dict(model=str(self.root), block_size=4, num_blocks=12,
                    max_num_batched_tokens=4, kv_tile_size=3, max_num_seqs=4)
        return LLMEngine(EngineConfig(**(opts | kwargs)), self.model)

    @torch.inference_mode()
    def greedy(self, prompt, n):
        seq = list(prompt)
        for _ in range(n):
            out = self.hf(torch.tensor([seq]), use_cache=False)
            seq.append(out.logits[0, -1].argmax().item())
        return seq[len(prompt):]

    def idle(self, engine):
        m = engine.scheduler.blocks
        self.assertFalse(engine.busy)
        self.assertEqual(m.reserved, 0)
        self.assertTrue(all(r == 0 for r in m.pool.refs))
        self.assertEqual(len(m.pool.free), len(m.pool.refs))

    @torch.inference_mode()
    def test_dense_shards_vs_hf(self):
        self.assertTrue((self.root / "model.safetensors.index.json").exists())
        self.assertEqual(self.model.config.eos_ids, (2, 3))
        for length in (1, 6, 17):
            ids = torch.arange(length)
            y = self.model(ids)
            ref = self.hf(ids[None], use_cache=False).logits[0]
            torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)

    @torch.inference_mode()
    def test_paged_logits_unequal_chunks(self):
        for budget in (1, 3, 4, 6, 32):
            eng = self.engine(max_num_batched_tokens=budget)
            prompt = list(range(13))
            eng.add_request(prompt, S(max_tokens=1))
            logits = []
            while eng.busy:
                plan = eng.scheduler.schedule()
                ids, meta, rows = prepare_batch(plan, eng.runner.cfg, "cpu")
                logits.append(self.model(ids, meta, eng.runner.cache))
                eng.scheduler.update(plan, {0: 5} if rows.numel() else {})
            expected = self.hf(torch.tensor([prompt]), use_cache=False).logits[0]
            torch.testing.assert_close(torch.cat(logits), expected, atol=1e-5, rtol=1e-5)
            self.idle(eng)

    def test_continuous_arrival_and_mixed_plan(self):
        e = self.engine()
        a = [11, 12, 13, 14, 15, 16]
        b = [21, 22, 23]
        p = S(max_tokens=4, ignore_eos=True)
        e.add_request(a, p)
        self.assertEqual(e.step(), [])
        self.assertEqual(e.last_plan, [(0, 0, 4, False)])
        e.step()
        e.add_request(b, p)
        e.step()
        self.assertEqual(e.last_plan, [(0, 6, 7, True), (1, 0, 3, True)])
        out = {}
        while e.busy:
            out.update({o.request_id:o.token_ids for o in e.step()})
        self.assertEqual(out[0], self.greedy(a, 4))
        self.assertEqual(out[1], self.greedy(b, 4))
        self.idle(e)

    def test_reuse_full_prefix_and_reclaim(self):
        e = self.engine(num_blocks=3)
        p = S(max_tokens=3, ignore_eos=True)
        ids = list(range(8))
        for prompt, hits in [(ids, 0), (ids, 4), (ids+[42], 8),
                             (list(range(31, 39)), 0), (ids, 0)]:
            o = e.generate_ids([prompt], p)[0]
            self.assertEqual(o.cached_tokens, hits)
            self.assertEqual(o.token_ids, self.greedy(prompt, 3))
            self.idle(e)

    def test_concurrent_sharing_and_cancel(self):
        e = self.engine(max_num_batched_tokens=16)
        p = S(max_tokens=5, ignore_eos=True)
        ids = list(range(10))
        a = e.add_request(ids, p)
        e.step()
        b = e.add_request(ids[:8] + [66], p)
        e.step()
        self.assertEqual(e.scheduler.blocks.pool.refs[:2], [2, 2])
        self.assertTrue(e.cancel(a))
        self.assertEqual(e.scheduler.blocks.pool.refs[:2], [1, 1])
        self.assertTrue(e.cancel(b))
        self.assertFalse(e.cancel(b))
        self.idle(e)

    def test_capacity_and_eviction(self):
        e = self.engine(num_blocks=2, enable_prefix_caching=False)
        p = S(max_tokens=4, ignore_eos=True)
        inputs = [[1,2,3,4,5], [6,7,8], [5,3,4,6,7]]
        outputs = e.generate_ids(inputs, p)
        for o, ids in zip(outputs, inputs):
            self.assertEqual(o.token_ids, self.greedy(ids, 4))
            self.assertEqual(o.cached_tokens, 0)
        self.idle(e)
        for bad in ([], [200], [-1], list(range(10))):
            with self.assertRaises(ValueError):
                e.generate_ids([[1], bad], p)
            self.idle(e)

    def test_stop_and_seed(self):
        e = self.engine()
        e.add_request([1], S(max_tokens=8))
        plan = e.scheduler.schedule()
        self.assertEqual(e.scheduler.update(plan, {0: 3})[0].finish_reason, "stop")
        p = S(max_tokens=6, temperature=0.7, top_k=12, top_p=0.8, seed=7, ignore_eos=True)
        a, b = e.generate_ids([[4,5,6,7,8]]*2, p)
        self.assertEqual(a.token_ids, b.token_ids)
        self.idle(e)

    def test_tokenizer_and_chat(self):
        llm = LLM(self.root, device="cpu", num_blocks=12, block_size=4)
        self.assertEqual(llm.encode_chat([{"role":"user","content":"4 5"}]), [4,5,1])
        out = llm.generate(["4 5","6"], S(max_tokens=3, ignore_eos=True))
        self.assertEqual(out[0].token_ids, self.greedy([4,5,1], 3))
        self.assertEqual(out[1].token_ids, self.greedy([6,1], 3))

    @torch.inference_mode()
    def test_single_file(self):
        with tempfile.TemporaryDirectory() as d:
            hf = fixture(d, sharded=False)
            m = Qwen2ForCausalLM.from_pretrained(d, "cpu", torch.float32)
            ids = torch.tensor([11,12,13])
            torch.testing.assert_close(m(ids), hf(ids[None]).logits[0], atol=1e-5, rtol=1e-5)

    def test_pool_slots_and_sampler(self):
        self.assertEqual(slots_for([2,0], 7, 4), [8,9,10,11,0,1,2])
        pool = BlockPool(1)
        page = pool.allocate()
        with self.assertRaises(RuntimeError):
            pool.allocate()
        pool.release(page)
        with self.assertRaises(RuntimeError):
            pool.release(page)
        for params in (S(), S(temperature=1, top_k=1), S(temperature=1, top_p=0.3)):
            self.assertEqual(sample(torch.tensor([0., 8., 1.]), params).item(), 1)
        self.assertEqual(ModelConfig().kv_bytes_per_token(torch.bfloat16), 57344)

    @torch.inference_mode()
    def test_bfloat16_paged(self):
        model = Qwen2ForCausalLM.from_pretrained(self.root, "cpu", torch.bfloat16)
        cfg = EngineConfig(block_size=3, num_blocks=12, max_num_batched_tokens=5, kv_tile_size=3)
        e = LLMEngine(cfg, model)
        ids = list(range(12))
        e.add_request(ids, S(max_tokens=1))
        chunks = []
        while e.busy:
            plan = e.scheduler.schedule()
            tokens, meta, rows = prepare_batch(plan, cfg, "cpu")
            chunks.append(model(tokens, meta, e.runner.cache))
            e.scheduler.update(plan, {0: 4} if rows.numel() else {})
        ref = self.hf(torch.tensor([ids]), use_cache=False).logits[0]
        torch.testing.assert_close(torch.cat(chunks).float(), ref, atol=0.025, rtol=0.02)
        self.idle(e)

    @torch.inference_mode()
    def test_scaled_28_layers_vs_hf(self):
        torch.manual_seed(42)
        cfg = Qwen2Config(hidden_size=112, intermediate_size=160, vocab_size=128,
                          num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4,
                          max_position_embeddings=128, rope_theta=1e6, sliding_window=None)
        cfg._attn_implementation = "eager"
        ref = HFModel(cfg).eval()
        with tempfile.TemporaryDirectory() as d:
            ref.save_pretrained(d)
            m = Qwen2ForCausalLM.from_pretrained(d, "cpu", torch.float32)
            ids = torch.tensor([11,12,13,14,15,16])
            target = ref(ids[None], use_cache=False).logits[0]
            torch.testing.assert_close(m(ids), target, atol=1e-5, rtol=1e-5)
            e = LLMEngine(EngineConfig(num_blocks=4, block_size=4, max_num_batched_tokens=4), m)
            e.add_request(ids.tolist(), S(max_tokens=1))
            chunks = []
            while e.busy:
                plan = e.scheduler.schedule()
                tokens, meta, rows = prepare_batch(plan, e.runner.cfg, "cpu")
                chunks.append(m(tokens, meta, e.runner.cache))
                e.scheduler.update(plan, {0: 4} if rows.numel() else {})
            torch.testing.assert_close(torch.cat(chunks), target, atol=1e-5, rtol=1e-5)
