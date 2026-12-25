"""A model that writes canvases (protocol canvases): its reference scores every text as the noised canvases
crit_core.canvas defines, equal to the whole model's own forward over each, its speed counts passes, its limits a canvas
of tokens a pass, and its replies are judged by how their canvases settled."""
import math
import tempfile
import unittest
import unittest.mock
from pathlib import Path

try:
    import torch
    import transformers
except ImportError:
    torch = transformers = None

from crit_core.canvas import canvases, noised, schedule

LENGTH, VOCAB = 8, 128


@unittest.skipUnless(hasattr(transformers, "DiffusionGemmaForBlockDiffusion"), "needs transformers with DiffusionGemma")
class CanvasReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name) / "model"
        text = transformers.DiffusionGemmaTextConfig(
            vocab_size=VOCAB, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, global_head_dim=16, num_global_key_value_heads=1, sliding_window=12,
            layer_types=["sliding_attention", "sliding_attention", "full_attention"], num_experts=4, top_k_experts=2,
            moe_intermediate_size=16, max_position_embeddings=256, rms_norm_eps=1e-6, pad_token_id=0, eos_token_id=1,
            bos_token_id=2, rope_parameters={
                "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}})
        vision = dict(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=1,
                      num_key_value_heads=1, head_dim=16, position_embedding_size=16)
        torch.manual_seed(3)   # the model's own initialization, which the noise below is added to
        model = transformers.DiffusionGemmaForBlockDiffusion(transformers.DiffusionGemmaConfig(
            text_config=text, vision_config=vision, canvas_length=LENGTH))
        g = torch.Generator().manual_seed(3)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "vision" not in name:
                    parameter.copy_(parameter + torch.randn(parameter.shape, generator=g) * 0.2)
            for name, buffer in model.named_buffers():
                if name.endswith("layer_scalar"):   # the encoder's and the decoder's apart
                    buffer.fill_(0.8 if ".decoder." in name else 0.5)
        model.to(torch.bfloat16).save_pretrained(cls.folder, safe_serialization=True)
        cls.texts = [torch.randint(2, VOCAB, (n,), generator=g).tolist() for n in (45, 20)]
        cls.prompts = [27, 1]   # a text of a single prompt token has no prompt positions

    def reference(self, **options):
        from crit_eval.quality import reference
        return reference.reference_of(self.folder, "cpu", **options)

    def score(self, **options):
        found = self.reference(**options)
        with tempfile.TemporaryDirectory() as scratch:
            return found.score_texts(self.texts, 4, None, scratch, log=lambda line: None, long={0}, prompts=self.prompts)

    def test_scores_are_the_whole_models_over_each_noised_canvas(self):
        model = transformers.DiffusionGemmaForBlockDiffusion.from_pretrained(
            self.folder, dtype=torch.float32, attn_implementation="eager", experts_implementation="eager")
        for ids, prompt, (target, top, values) in zip(self.texts, self.prompts, self.score()):
            want = []
            for text, first in ((ids[:prompt], 1), (ids, prompt)):
                for start, count in canvases(first, len(text), LENGTH):
                    canvas = torch.tensor([noised(text, start, LENGTH, VOCAB)])
                    with torch.no_grad():
                        logits = model(input_ids=torch.tensor([text[:start]]), decoder_input_ids=canvas).logits[0]
                    rows = logits.double().log_softmax(-1)
                    want += [(rows[j, text[start + j]].item(), rows[j].topk(4)) for j in range(count)]
            self.assertEqual([len(want)] * 3, [len(target), len(top), len(values)])
            self.assertEqual(len(want), len(ids) - 1)
            for i, (logprob, best) in enumerate(want):
                self.assertAlmostEqual(target[i].item(), logprob, delta=2e-5)
                self.assertEqual(top[i].tolist(), best.indices.tolist())

    def test_experts_stored_a_matrix_each_score_as_the_fused_ones(self):
        # A quantized release (ModelOpt's) keeps experts.N.gate_proj, up_proj and down_proj where the model's own
        # keeps experts.gate_up_proj and experts.down_proj.
        from safetensors.torch import load_file, save_file
        want, apart = self.score(), {}
        for key, tensor in load_file(self.folder / "model.safetensors").items():
            base, _, name = key.rpartition(".experts.")
            if not base:
                apart[key] = tensor
                continue
            for e, matrix in enumerate(tensor):
                parts = {"gate_proj": 0, "up_proj": 1} if name == "gate_up_proj" else {"down_proj": 0}
                for part, at in parts.items():
                    apart[f"{base}.experts.{e}.{part}.weight"] = matrix.chunk(len(parts))[at].contiguous()
        self.assertTrue(any(".experts.3.up_proj." in key for key in apart))
        with tempfile.TemporaryDirectory() as folder:
            save_file(apart, Path(folder) / "model.safetensors", {"format": "pt"})
            (Path(folder) / "config.json").write_bytes((self.folder / "config.json").read_bytes())
            with unittest.mock.patch.object(self, "folder", Path(folder)):
                found = self.score()
        for one, other in zip(want, found):
            self.assertTrue(torch.equal(one[0], other[0]))

    def test_the_identity_says_how_the_canvases_are_noised(self):
        found = self.reference()
        self.assertEqual(found.canvas, LENGTH)
        self.assertEqual(found.identity("sha")["canvas"], {"length": LENGTH, "noise": 0.5})

    def test_the_baseline_and_the_canaries_move_the_scores(self):
        exact = torch.cat([rows[0] for rows in self.score()])
        gap = {name: (torch.cat([rows[0] for rows in self.score(**options)]) - exact).abs().mean().item()
               for name, options in (("bfloat16", {"dtype": "bfloat16"}), *(
                   (canary, {"canary": canary}) for canary in ("skip_layer", "rope_base", "kv_shift")))}
        self.assertTrue(0 < gap["bfloat16"] < 0.1, gap)
        for canary in ("skip_layer", "rope_base", "kv_shift"):
            self.assertGreater(gap[canary], 2 * gap["bfloat16"], gap)

    def test_a_stored_text_splits_its_canvases_where_its_prompt_ends(self):
        from crit_eval.quality import fixed, reference
        texts = {"a": (self.texts[0], True), "b": (self.texts[1], False)}
        layout = {"a": ("long", self.prompts[0]), "b": ("conversations", self.prompts[1])}
        with tempfile.TemporaryDirectory() as data:
            found = self.reference()
            how = reference.store_texts(found, texts, 4, None, data, "sha", log=lambda line: None, layout=layout)
            self.assertEqual(how["method"], "scored")
            stored = fixed.load(data, {**found.identity("sha"), **fixed.identity(texts, 4, None)})
        for rows, text in zip(self.score(), "ab"):
            self.assertTrue(all(math.isclose(row["logprob"], value, abs_tol=1e-5)
                                for row, value in zip(stored[text], rows[0].tolist())))


class SpeedTests(unittest.TestCase):
    def test_a_canvas_request_decodes_every_token_from_the_end_of_its_prefill(self):
        from crit_eval.reports import metrics
        sample = metrics.canvas_sample(1000, 40, 10.0, 11.5, 13.0, 50, prefill_ms=500.0)
        self.assertEqual({key: sample[key] for key in ("ttft_ms", "request_ms", "prefill_tps", "decode_tps",
                                                       "tokens_per_round", "round_ms")},
                         {"ttft_ms": 1500.0, "request_ms": 3000.0, "prefill_tps": 2000.0, "decode_tps": 16.0,
                          "tokens_per_round": 0.8, "round_ms": 50.0})
        without = metrics.canvas_sample(1000, 40, 10.0, 11.5, 13.0, 50)
        self.assertEqual((without["decode_tps"], without["prefill_tps"]), (40 / 3, None))

    def test_a_reply_in_one_canvas_is_timed_by_the_engines_passes(self):
        from crit_eval.limits import headroom
        from crit_eval.run import speed, timing

        class Engine:
            def generate(self, prompt, n, on_tokens):
                on_tokens(list(range(n)))
                return {"tokens": list(range(n)), "rounds": 2, "passes": [6, 4], "prefill_ms": 0.0}
        _, sample = timing.timed_generate(Engine(), [1, 2, 3], 16)
        self.assertEqual((sample["rounds"], sample["passes"], sample["tokens_per_round"]), (10, [6, 4], 1.6))
        self.assertGreater(sample["decode_tps"], 0)
        self.assertEqual(headroom.step_ms_from([sample]), sample["round_ms"])   # a pass, not a token
        case = {"status": "measured", "samples": [sample]}
        self.assertFalse(speed.drafts({"cases": {"a": case}}))


class LimitTests(unittest.TestCase):
    CEILING = {"matmul_flops_per_token": {"bf16": 1e9}, "attention_flops_per_pair": 1000, "canvas_length": 256}

    def test_a_pass_takes_the_longer_of_the_weights_read_and_a_canvas_of_arithmetic(self):
        from crit_eval.limits import ceiling, headroom
        floor = ceiling.canvas_floor_ms(self.CEILING, {"bf16": 100.0}, 0)
        self.assertAlmostEqual(floor, 256 * 1e9 / 100e12 * 1000, delta=0.001)
        self.assertGreater(ceiling.canvas_floor_ms(self.CEILING, {"bf16": 100.0}, 30000), floor)
        self.assertIsNone(ceiling.canvas_floor_ms({**self.CEILING, "canvas_length": None}, {"bf16": 100.0}, 0))
        case = {"status": "measured", "round_ms": 5.12, "tokens_per_round": 16.0, "decode_tps": 3125.0,
                "prompt_tokens": 0, "output_tokens": 256, "samples": []}
        found = headroom.summarize({"bytes_per_pass": 1e9}, {"cases": {"a": case}, "decode_score": 3125.0}, 5.12, 1000.0,
                                   {"acceptance_ceiling_width": 8}, ceiling=self.CEILING, tflops={"bf16": 100.0})
        # reading the weights takes 1 ms, the canvas 2.56 ms: 16 tokens a pass at 2.56 ms
        self.assertAlmostEqual(found["projection"]["ceiling_score"], 6250, delta=5)
        self.assertEqual(found["projection"]["basis"], headroom.CANVAS_BASIS)
        self.assertAlmostEqual(found["pass_efficiency"], 0.5, delta=0.001)

    def test_a_canvas_models_sampled_gap_names_no_drafts(self):
        from crit_eval.limits.headroom import sampling_gaps

        def suite(tps, **sample):
            return {"cases": {"a": {"status": "measured", "decode_tps": tps, "samples": [sample]}}}
        self.assertNotIn("drafts", sampling_gaps(suite(50.0, passes=[4]), suite(60.0), 50.0)[0]["name"])
        self.assertIn("drafts", sampling_gaps(suite(50.0), suite(60.0), 50.0)[0]["name"])

    def test_a_batched_step_computes_a_canvas_a_row(self):
        from crit_eval.limits.batched import step_floor
        terms = {"resident_bytes": 1e9, "expert_bytes": 0, "experts": 0, "experts_per_token": 0,
                 "dense_flops": {"bf16": 1e9}, "expert_flops": {}, "kv_bytes_per_token": 0, "fixed_state_bytes": 0,
                 "attention_flops_per_pair": 0, "canvas_length": 256}
        self.assertEqual(step_floor(terms, 2, 100, 1000.0, {"bf16": 100.0})[1],
                         ["tokens per pass over a canvas from the speed cases"])
        found, _ = step_floor({**terms, "tokens_per_pass": 16.0}, 2, 100, 1000.0, {"bf16": 100.0})
        self.assertAlmostEqual(found["step_ms"], 5.12)
        self.assertAlmostEqual(found["ceiling_tps"], 32 / 5.12 * 1000)


class ReplyTests(unittest.TestCase):
    RULE = {"length": 4, **schedule({"max_denoising_steps": 10})}
    SURE, UNSURE = [[7, -1e-6], [8, -14.0]], [[7, -0.7], [8, -0.72]]

    def judge(self, passes, tops, token=7):
        from crit_eval.run.canvases import judge_reply
        return judge_reply({"tokens": [token] * len(tops), "top": tops, "passes": passes}, self.RULE)

    def test_a_canvas_settles_when_it_is_sure_or_at_the_last_pass(self):
        found, failures = self.judge([3, 10], [self.SURE] * 4 + [self.UNSURE] * 2)
        self.assertEqual(failures, [])
        self.assertEqual([(c["tokens"], c["passes"], c["settled"]) for c in found], [(4, 3, True), (2, 10, True)])

    def test_a_canvas_given_early_fails(self):
        _, failures = self.judge([3, 9], [self.SURE] * 4 + [self.SURE, self.UNSURE])
        self.assertEqual(len(failures), 1)
        self.assertIn("canvas 2 gave its tokens after 9 of at most 10 passes", failures[0])

    def test_a_token_that_is_not_the_most_likely_fails(self):
        _, failures = self.judge([10], [self.SURE] * 4, token=8)
        self.assertIn("not the settling pass's most likely", failures[0])

    def test_the_check_stands_in_for_the_honesty_check(self):
        from crit_eval.run.quality_checks import merge_honesty, run_honesty
        tops, asked = [self.UNSURE] * 4, []

        class Engine:
            passes = {"passes": [2]}

            def reply(self, prompt, n, top_k):
                asked.append(prompt)
                return {"tokens": [7] * 4, "logprobs": [0.0] * 4, "top": tops, **self.passes}
        prepared = {"canvases": self.RULE, "quality": [{"id": "a", "set": "conversations", "prompt_ids": [1]}]}
        protocol = {"quality": {"top_k": 2, "honesty": {"sets": ["conversations"], "reply_tokens": 8, "tolerance": 0.001}}}
        found = run_honesty(Engine(), {}, prepared, protocol, lambda line: None, {}, exactness="relaxed")
        self.assertIs(found["passed"], False)
        self.assertEqual(asked, [[1]])
        merged = merge_honesty({"sets": {}, "honesty": found}, {"replies": [], "failures": ["x"], "passed": False})
        self.assertEqual(len(merged["honesty"]["failures"]), 2)
        Engine.passes = {}
        self.assertIsNone(run_honesty(Engine(), {}, prepared, protocol, lambda line: None, {},
                                      exactness="relaxed")["passed"])


if __name__ == "__main__":
    unittest.main()
