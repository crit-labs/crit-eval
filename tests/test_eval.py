"""crit eval harness: metrics, runner and comparison with the mock adapter (no GPU)."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import re
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

ROOT = Path(__file__).resolve().parents[1]
# The protocol this checkout measures with: fixtures of current results carry it.
CURRENT_PROTOCOL = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))["protocol"]
sys.path.insert(0, str(ROOT))
from crit_core.model import inspect_safetensors  # noqa: E402
from crit_eval.run import (ab, adapters, host, hostload, long_context, pin, quality_checks, runner, speed, timing,
                           tool_calls)
from crit_eval.run import requests as case_requests  # noqa: E402
from crit_eval.limits import ceiling, context, headroom, probe
from crit_eval.reports import metrics, compare as report
from crit_eval.quality import prepare
from crit_eval.reports import status  # noqa: E402
import crit_eval  # noqa: E402
from crit_eval import protocol_series, protocol_version  # noqa: E402

MOCK = ROOT / "crit_eval/examples/mock_adapter.py"
def run_full(*args, **options):
    """crit eval run as before stages (--stage full): these tests measure every part; tests/test_eval_stages.py
    runs the stages."""
    return runner.run(*args, **{"stage": "full", **options})

SUITE = prepare.suite_identity()  # prepared data must come from the suite Eval runs
# What every result holds before its parts run (crit_eval.run.runner): the run's requirements and the required context.
MEASURED = {"requirements": {"exactness": "strict", "speculative_match": "reported", "quality_mode": "preserve"}, "context": {"tokens": None, "reason": "not given", "missing": []}}
# A measured speed case as crit_eval.run.speed records one: the outputs the repeatable gate compared, its stalls
# and its tool calls (None: none to report).
CASE = {"status": "measured", "repeatable": True, "outputs": 2, "stalls": None, "tool_calls": None}


def speed_part(cases, **more):
    """A speed part as crit_eval.run.speed.speed_summary records it, `cases` laid over CASE."""
    return {"decode_text": {"source": "generated", "reason": "a fixture"}, **more,
            "cases": {cid: {**CASE, **case} for cid, case in cases.items()}}


def softmax_logprobs(logits):
    top = max(logits)
    total = sum(math.exp(v - top) for v in logits)
    return [v - top - math.log(total) for v in logits]


FACTS = 2000  # retrieval fact ids in the fixture start here; the mock's facts_from knob repeats them


def fixture(directory):
    prepared = {
        "protocol": CURRENT_PROTOCOL, "suite_sha256": SUITE, "model": {"sha256": "model"}, "stop_ids": [999],
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 8}, "sampling_source": "generation_config",
        "valid_vocab": 1000,
        "speed": [{"id": "short", "kind": "prose", "prompt_ids": [1, 2, 3], "output_tokens": 12},
                  {"id": "long", "kind": "long-context", "prompt_ids": list(range(60)), "output_tokens": 12}],
        "quality": [{"id": "c", "set": "conversations", "prompt_ids": [5, 6], "continuation_ids": [7, 8, 9],
                     "messages": [{"role": "user", "content": "c"}]}],
        # The long-context curve asks for the facts and a summary ([5, 6]) after the same archive.
        "retrieval": {"head_ids": [1, 2], "tail_ids": [3, 4], "curve_tail_ids": [5, 6], "filler_ids": list(range(10, 50)),
                      "facts": [{"id": "start", "answer": "ab", "ids": [FACTS, FACTS + 1]},
                                {"id": "middle", "answer": "cd", "ids": [FACTS + 2, FACTS + 3]},
                                {"id": "end", "answer": "ef", "ids": [FACTS + 4, FACTS + 5]}],
                      "token_text": [None] * FACTS + list("abcdef")},
    }
    (directory / "prepared.json").write_text(json.dumps(prepared))
    return prepared


class MetricTests(unittest.TestCase):
    def test_partial_kl_is_zero_for_equal_and_a_lower_bound_of_full_kl(self):
        p = softmax_logprobs([2.0, 1.0, 0.0, -1.0, -2.0])
        q = softmax_logprobs([1.5, 1.2, 0.1, -0.5, -3.0])
        self.assertAlmostEqual(metrics.partial_kl([0, 1, 2], p[:3], dict(enumerate(p[:3]))), 0.0, places=12)
        full = sum(math.exp(a) * (a - b) for a, b in zip(p, q))
        both = metrics.partial_kl([0, 1, 2], p[:3], dict(enumerate(q[:3])))
        self.assertGreater(both, 0.0)
        self.assertLessEqual(both, full + 1e-12)
        # The engine's top 3 leaves out the reference's second token: still a lower bound.
        r = softmax_logprobs([1.5, -1.0, 0.1, -0.5, 0.5])
        missing = metrics.partial_kl([0, 1, 2], p[:3], {0: r[0], 4: r[4], 2: r[2]})
        self.assertGreater(missing, 0.0)
        self.assertLessEqual(missing, sum(math.exp(a) * (a - b) for a, b in zip(p, r)) + 1e-12)

    def test_partial_kl_does_not_collapse_when_the_lists_share_no_token(self):
        # Lumping every left-out token into one rest bucket read 0 here; each left-out token is held to at most the
        # engine's last listed probability instead.
        p = softmax_logprobs([6.0, 2.0, 1.0] + [-4.0] * 7)
        q = softmax_logprobs([-4.0] * 7 + [6.0, 2.0, 1.0])
        full = sum(math.exp(a) * (a - b) for a, b in zip(p, q))
        bound = metrics.partial_kl([0, 1, 2], p[:3], {7: q[7], 8: q[8], 9: q[9]})
        self.assertGreater(bound, 0.4 * full)   # 4.9 of 9.9 nats
        self.assertLessEqual(bound, full + 1e-12)
        # An engine list shorter than the reference's caps nothing: the left-out tokens join the rest as before.
        self.assertAlmostEqual(metrics.partial_kl([0, 1, 2], p[:3], {7: q[7], 8: q[8]}), 0.0, places=12)

    def test_partial_kl_stays_a_lower_bound_of_full_kl(self):
        import random
        rng = random.Random(3)
        for _ in range(500):
            p = softmax_logprobs([rng.gauss(0, 3) for _ in range(12)])
            q = softmax_logprobs([a + rng.gauss(0, rng.choice((0.1, 1.0, 5.0))) for a in p])
            top = lambda row: sorted(range(len(row)), key=lambda i: -row[i])[:4]
            bound = metrics.partial_kl(top(p), [p[i] for i in top(p)], {i: q[i] for i in top(q)})
            self.assertLessEqual(bound, sum(math.exp(a) * (a - b) for a, b in zip(p, q)) + 1e-9)

    def test_text_quality_by_position_buckets_shows_drift_where_it_starts(self):
        # Neither side chose the fixed text: top-1 agreement compares the two first-ranked tokens. Drift that starts
        # at position 1024 shows in the 1024-2047 bucket only.
        lp = softmax_logprobs([3.0, 1.0, 0.5, 0.0])
        bent = softmax_logprobs([1.0, 3.0, 0.5, 0.0])
        reference = [{"logprob": lp[1], "top_ids": [7, 8, 9], "top_logprobs": lp[:3]}] * 2000
        engine = ([{"logprob": lp[1], "top": [[7, lp[0]], [8, lp[1]], [9, lp[2]]]}] * 1023
                  + [{"logprob": bent[1], "top": [[8, bent[1]], [7, bent[0]], [9, bent[2]]]}] * 977)
        labels = [metrics.log2_bucket(p, 512) for p in range(1, 2001)]
        self.assertEqual(sorted(set(labels), key=labels.index), ["1-511", "512-1023", "1024-2047"])
        buckets = metrics.bucketed(reference, engine, labels)
        self.assertEqual([round(b["kld_mean"], 9) for b in list(buckets.values())[:2]], [0.0, 0.0])
        self.assertEqual((buckets["1-511"]["top1_agreement"], buckets["1024-2047"]["top1_agreement"]), (1.0, 0.0))
        self.assertGreater(buckets["1024-2047"]["kld_mean"], 0.1)
        self.assertEqual((metrics.log2_bucket(31, 32), metrics.log2_bucket(32, 32), metrics.log2_bucket(255, 32)),
                         ("1-31", "32-63", "128-255"))

    def test_a_token_without_probability_scores_a_perplexity_no_budget_admits(self):
        # A head over a part of the vocabulary gives the other tokens FP32's lowest value: exp of the mean overflowed.
        lp = softmax_logprobs([3.0, 1.0, 0.5, 0.0])
        reference = [{"logprob": lp[1], "top_ids": [7, 8, 9], "top_logprobs": lp[:3]}] * 200
        for lowest in (-3.4e38, -1000.0 * 200, float("-inf")):
            engine = [{"logprob": lowest if i == 5 else lp[1], "top": [[7, lp[0]], [8, lp[1]], [9, lp[2]]]}
                      for i in range(200)]
            row = metrics.text_quality(reference, engine)
            self.assertTrue(math.isfinite(row["ppl_ratio"]))
            self.assertGreater(metrics.budget_used(row, {"ppl_ratio_max": 1.4}), 1e6)
            self.assertGreater(metrics.budget_spread(reference, engine, {"ppl_ratio_max": 1.4})["budget_used"]["p95"], 1)

    def test_a_worst_figure_is_shown_with_its_own_sets_limit(self):
        row = {"kld_mean": 0.1, "kld_p99": 1.0, "ppl_ratio": 1.0, "top1_agreement": 0.9}
        mode = {"kld_mean_max": 0.4, "kld_p99_max": 4.0, "ppl_ratio_max": 1.4}
        quality = {"status": "scored", "passed": True, "thresholds": mode, "sets": {
            "chat/prompt": {**row, "kld_p99": 5.0, "limits": {"kld_mean_max": 0.5, "kld_p99_max": 6.2}},
            "chat/decode": {**row, "kld_mean": 0.2, "limits": mode}}}
        ppl, kld = status._quality_kpis(quality, mode)
        self.assertEqual(kld["limits"], {"mean": 0.4, "p99": 6.2})
        self.assertEqual((kld["worst_mean_set"], kld["worst_p99_set"]), ("chat/decode", "chat/prompt"))
        self.assertEqual(ppl["limit"], 1.4)

    def test_speed_sample_counts_decode_after_the_first_token(self):
        sample = metrics.speed_sample(100, 11, 0.0, 0.5, 1.5, 4)
        self.assertAlmostEqual(sample["decode_tps"], 10.0)
        self.assertAlmostEqual(sample["prefill_tps"], 200.0)
        self.assertAlmostEqual(sample["tokens_per_round"], 11 / 4)

    def test_round_ms_covers_decode_time_per_target_pass(self):
        self.assertAlmostEqual(metrics.speed_sample(100, 11, 0.0, 0.5, 1.5, 4)["round_ms"], 250.0)
        self.assertAlmostEqual(metrics.speed_sample(100, 11, 0.0, 0.5, 1.5, None)["round_ms"], 100.0)

    def test_headroom_reports_pass_efficiency_and_draft_saturation(self):
        thresholds = {}
        speed = {"cases": {"code": {"status": "measured", "tokens_per_round": 3.6, "round_ms": 25.0},
                           "chat": {"status": "measured", "tokens_per_round": 2.0, "round_ms": 24.0}}}
        info = {"draft_width": 3, "bytes_per_pass": 18e9}
        room = headroom.summarize(info, speed, 20.0, 1800, thresholds)
        self.assertAlmostEqual(room["pass_floor_ms"], 10.0)
        self.assertAlmostEqual(room["pass_efficiency"], 0.5)
        self.assertAlmostEqual(room["cases"]["code"]["saturation"], 0.9)
        self.assertIn("model pass 20.00 ms is 50% of its 10.00 ms bandwidth floor", room["warnings"])
        self.assertNotIn("pass_polished", room)  # Eval reports the numbers, not a judgment
        unmeasured = headroom.summarize({"draft_width": 3}, speed, 20.0, None, thresholds)
        self.assertIsNone(unmeasured["pass_efficiency"])
        self.assertTrue(any("bytes_per_pass" in w for w in unmeasured["warnings"]))

    def test_bytes_read_from_host_memory_are_priced_at_the_host_rates(self):
        speed = {"cases": {"code": {"status": "measured", "tokens_per_round": 1.0, "round_ms": 100.0}}}
        # 18 GB a pass, 1.3 GB of it copied over a 26 GB/s link: the link, not the device, sets the floor.
        info = {"bytes_per_pass": 18e9, "host_bytes_per_pass": {"link": 1.3e9}}
        room = headroom.summarize(info, speed, 100.0, 1800, {}, host_rates={"link": 26, "memory": 45})
        self.assertAlmostEqual(room["pass_floor_ms"], 50.0)
        self.assertEqual(room["host_pass"], {"link": 1.3e9, "cpu": 0, "link_gbs": 26, "memory_gbs": 45})
        self.assertAlmostEqual(room["cases"]["code"]["pass_floor_ms"], 50.0)
        # The same bytes computed on the CPU are priced at host memory's rate; both at once share it.
        cpu = headroom.summarize({**info, "host_bytes_per_pass": {"cpu": 1.3e9}}, speed, 100.0, 1800, {},
                                 host_rates={"link": 26, "memory": 45})
        self.assertAlmostEqual(cpu["pass_floor_ms"], 1.3e9 / 45e6)
        both = headroom.pass_floor_ms(18e9, 1800, {"link": 0.9e9, "cpu": 0.9e9, "link_gbs": 26, "memory_gbs": 45})
        self.assertAlmostEqual(both, 1.8e9 / 45e6)
        # Without the probe's host rates the device floor stands and the rates are named missing.
        bare = headroom.summarize(info, speed, 100.0, 1800, {})
        self.assertAlmostEqual(bare["pass_floor_ms"], 18e9 / 1800e6)
        self.assertIn("host rates for host_bytes_per_pass (re-run crit eval probe)", bare["missing"])
        self.assertIsNone(headroom.summarize({"bytes_per_pass": 18e9}, speed, 100.0, 1800, {})["host_pass"])

    def test_acceptance_projects_tokens_and_speed_by_width(self):
        # Rounds accepted 0, 1, 2 and 4 drafts at width 4.
        curve = headroom.tokens_by_width([0, 1, 2, 4], 4)
        self.assertEqual(curve, [1.0, 1.75, 2.25, 2.5, 2.75])
        # Pass 10 ms, draft 3 ms: width 2 gives 2.25 / 16 ms = 140.6 tok/s, the best.
        width, score = headroom.best_width([curve], 10.0, 3.0)
        self.assertEqual(width, 2)
        self.assertAlmostEqual(score, 140.625)
        self.assertEqual(headroom.best_width([curve], 10.0, 1.0)[0], 4)
        # A drafter that fills a block of 4 in one pass: every width costs one 3 ms step, so the widest wins.
        width, score = headroom.best_width([curve], 10.0, 3.0, per_pass=4)
        self.assertEqual(width, 4)
        self.assertAlmostEqual(score, 2.75 / 13 * 1000)
        thresholds = {}
        samples = [{"warmup": False, "accepted": [0, 1, 2, 4]}]
        speed = {"decode_score": 100.0, "cases": {"code": {"status": "measured", "tokens_per_round": 2.75,
                                                            "round_ms": 14.0, "samples": samples}}}
        info = {"draft_width": 4, "bytes_per_pass": 10e9, "draft_bytes_per_step": 0.5e9}
        room = headroom.summarize(info, speed, 20.0, 1000, thresholds)
        projection = room["projection"]
        self.assertAlmostEqual(projection["draft_ms"], 0.0)  # round faster than the step: clamped
        self.assertEqual(projection["best_width_at_floor"], 4)  # 2.75 / 12 ms beats 2.5 / 11.5 ms
        self.assertAlmostEqual(projection["speed_of_light_score"], 1000 * 2.75 / 12.0)
        self.assertAlmostEqual(projection["fraction_of_speed_of_light"], 100.0 / (1000 * 2.75 / 12.0))
        # A drafter accepting every depth at the first depth's rate (0.75) is the decode ceiling:
        # (1 - 0.75^8) / 0.25 tokens over 10 + 7 * 0.5 ms at width 7.
        self.assertEqual(projection["acceptance_bound_width"], 7)
        self.assertAlmostEqual(projection["acceptance_bound_score"], 1000 * (1 - 0.75 ** 8) / 0.25 / 13.5)
        self.assertEqual(projection["ceiling_score"], projection["acceptance_bound_score"])
        self.assertTrue(any("of its ceiling" in w for w in room["warnings"]))
        self.assertTrue(any("widest measured" in w for w in room["warnings"]))

    def test_conditional_acceptance_and_a_uniform_drafter(self):
        self.assertEqual(headroom.conditional_acceptance([0, 1, 2, 4], 4), [0.75, 2 / 3, 0.5, 1.0])
        self.assertEqual(headroom.tokens_at_rate(0.5, 3), [1.0, 1.5, 1.75, 1.875])
        self.assertEqual(headroom.conditional_acceptance([0, 0], 2), [0.0, 0.0])

    def test_rounds_of_a_varying_width_count_only_the_depths_they_drafted(self):
        # Rounds drafting 2, 2, 4 and 4 tokens: the two short rounds kept both drafts, which says nothing about a third.
        accepted, drafted = [2, 2, 1, 4], [2, 2, 4, 4]
        self.assertEqual(headroom.conditional_acceptance(accepted, 4, drafted), [1.0, 0.75, 1.0, 1.0])
        # Read against the widest width, the short rounds look rejected at depth 3.
        self.assertEqual(headroom.conditional_acceptance(accepted, 4), [1.0, 0.75, 1 / 3, 1.0])
        curve = headroom.tokens_by_width(accepted, 4, drafted)
        self.assertEqual(curve, [1.0, 2.0, 2.75, 3.5, 4.25])
        self.assertEqual(headroom.tokens_by_width(accepted, 4, [4] * 4), headroom.tokens_by_width(accepted, 4))

    def test_judge_reports_threshold_failures(self):
        self.assertEqual(metrics.judge({"ppl_ratio": 1.0, "kld_mean": 0.0}, {"ppl_ratio_max": 1.01, "kld_mean_max": 0.01}), [])
        self.assertEqual(len(metrics.judge({"ppl_ratio": 1.2, "kld_mean": 0.0}, {"ppl_ratio_max": 1.01})), 1)

    def test_budget_used_is_the_largest_share_of_any_limit(self):
        limits = {"ppl_ratio_max": 1.05, "kld_mean_max": 0.05, "kld_p99_max": 0.5}
        self.assertAlmostEqual(metrics.budget_used({"ppl_ratio": 1.01, "kld_mean": 0.005, "kld_p99": 0.1}, limits), 0.2)
        self.assertAlmostEqual(metrics.budget_used({"ppl_ratio": 0.99, "kld_mean": 0.0, "kld_p99": 0.0}, limits), 0.0)
        self.assertEqual(metrics.budget_used({"ppl_ratio": 1.0}, {"ppl_ratio_max": 1.0}), 0.0)
        self.assertEqual(metrics.budget_used({"ppl_ratio": 1.001}, {"ppl_ratio_max": 1.0}), float("inf"))


class RunnerTests(unittest.TestCase):
    def test_mock_engine_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)
            config = {"max_context": 64, "bytes_per_pass": 1e6, "draft_bytes_per_step": 1e5}
            result = run_full(MOCK, "unused-model", data, data / "result.json", config,
                                warmups=0, repetitions=2, log=lambda message: None, bandwidth_gbs=1.0)
            speed = result["speed"]
            # Every part's wall seconds, in the order the parts ran, and the run's total.
            timing = result["timing"]
            self.assertEqual(list(timing["parts"])[:3], ["load", "history", "followup"])
            self.assertIn("speed", timing["parts"])
            self.assertIn("history_again", timing["parts"])
            self.assertGreaterEqual(timing["total_seconds"], sum(timing["parts"].values()) - 1e-3)
            # The adapter by its checkout-relative path and its bytes: no user's home directory in a result.
            self.assertEqual(result["adapter"], "crit_eval/examples/mock_adapter.py")
            self.assertEqual(result["adapter_sha256"], hashlib.sha256(MOCK.read_bytes()).hexdigest())
            self.assertEqual(speed["cases"]["short"]["status"], "measured")
            self.assertEqual(speed["cases"]["long"]["status"], "skipped")  # 60 + 12 > 64
            self.assertAlmostEqual(speed["cases"]["short"]["tokens_per_round"], 12 / 3)
            self.assertTrue(speed["cases"]["short"]["repeatable"])
            self.assertFalse(speed["complete"])
            # An adapter's engine replies with no log-probabilities: quality is measured over the chat API.
            self.assertEqual(result["quality"]["status"], "unsupported")
            self.assertTrue(result["speculative_match"]["passed"])
            room = result["headroom"]
            self.assertEqual(room["draft_width"], 4)
            self.assertAlmostEqual(room["pass_floor_ms"], 1.0)
            self.assertGreater(room["step_ms"], 0)
            # From crit-eval-v7 the decode terms describe the sampled suite; the mock drafts nothing when it samples.
            self.assertEqual(room["decode_suite"], "sampled")
            self.assertAlmostEqual(room["cases"]["short"]["saturation"], 1 / 5)
            self.assertEqual(room["cases"]["short"]["tokens_by_width"], [1.0] * 5)
            self.assertIsNotNone(room["projection"]["speed_of_light_score"])
            table = report.compare([data / "result.json", data / "result.json"])
            self.assertIn("Decode tok/s: short", table)
            # The engine's start: Eval's timing of the open; the mock reports no account of it (crit_eval.run.start).
            self.assertEqual((result["start"]["source"], result["start"]["cold"]), ("opened", None))
            self.assertAlmostEqual(result["start"]["seconds"], result["load_ms"] / 1000, places=3)
            self.assertIn("Start (reported, not judged)", table)
            self.assertNotIn("slower", table)
            slower = json.loads((data / "result.json").read_text())
            slower["start"] = {**slower["start"], "seconds": slower["start"]["seconds"] + 40, "cold": False}
            (data / "slower.json").write_text(json.dumps(slower))
            self.assertIn("⚠slower", report.compare([data / "result.json", data / "slower.json"]))
            self.assertNotIn("Quality:", table)
            self.assertIn("Model pass vs bandwidth floor", table)
            self.assertIn("Decode ceiling", table)
            major, minor_version, _ = protocol_version(result["protocol"])
            minor = {**json.loads((data / "result.json").read_text()),
                     "protocol": f"crit-eval-v{major}.{minor_version}.9"}   # another patch of the same series
            (data / "minor.json").write_text(json.dumps(minor))
            (data / "v4.json").write_text(json.dumps({**minor, "protocol": "crit-eval-v4"}))
            self.assertNotIn("protocol versions", report.compare([data / "result.json", data / "minor.json"]))
            self.assertIn("protocol versions", report.compare([data / "result.json", data / "v4.json"]))
            # Results compare within one quality mode.
            self.assertNotIn("quality modes", table)
            kept = {**minor, "requirements": {**minor["requirements"], "quality_mode": "preserve"}}
            (data / "preserve.json").write_text(json.dumps(kept))
            self.assertIn("judged in different quality modes", report.compare([data / "result.json",
                                                                               data / "preserve.json"]))

    def test_loading_an_adapter_writes_no_bytecode_into_its_package(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            (package / "helper_for_adapter.py").write_text("VALUE = 3\n")
            (package / "adapter.py").write_text("import helper_for_adapter\n"
                                               "def create_eval_engine(context):\n    return helper_for_adapter.VALUE\n")
            previous = sys.dont_write_bytecode
            sys.dont_write_bytecode = False
            try:
                module = adapters.load_adapter(package / "adapter.py")
            finally:
                sys.dont_write_bytecode = previous
                sys.modules.pop("helper_for_adapter", None)
            self.assertEqual(module.create_eval_engine({}), 3)
            self.assertFalse(any(package.rglob("__pycache__")))

    def test_two_adapters_with_same_named_helpers_each_run_their_own(self):
        with tempfile.TemporaryDirectory() as directory:
            def package(name, value, statement):
                folder = Path(directory) / name
                (folder / "engine_for_adapter").mkdir(parents=True)
                (folder / "engine_for_adapter/__init__.py").write_text(f"VALUE = {value}\n")
                (folder / "adapter.py").write_text(statement + "\ndef create_eval_engine(context):\n"
                                                   "    return engine_for_adapter.VALUE\n")
                return folder / "adapter.py"
            relative = "from . import engine_for_adapter"
            first, second = package("a", 1, relative), package("b", 2, relative)
            self.assertEqual([adapters.load_adapter(p).create_eval_engine({}) for p in (first, second, first)], [1, 2, 1])
            absolute = "import engine_for_adapter"
            first, second = package("c", 3, absolute), package("d", 4, absolute)
            try:
                self.assertEqual(adapters.load_adapter(first).create_eval_engine({}), 3)
                with self.assertRaisesRegex(SystemExit, "both import a top-level 'engine_for_adapter'.*relatively"):
                    adapters.load_adapter(second)
            finally:
                sys.modules.pop("engine_for_adapter", None)

    def test_json_options_take_text_or_a_file(self):
        from crit_eval.cli import json_option
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "B.json"
            path.write_text('{"draft_width": 4}')
            self.assertEqual(json_option('{"draft_width": 2}', "--config"), {"draft_width": 2})
            self.assertEqual(json_option(str(path), "--config-b"), {"draft_width": 4})
            with self.assertRaisesRegex(SystemExit, "--config is neither JSON .* nor a file: missing.json"):
                json_option("missing.json", "--config")
            path.write_text("draft_width=4")
            with self.assertRaisesRegex(SystemExit, "--config-b file .*B.json is not JSON"):
                json_option(str(path), "--config-b")

    def test_a_packaged_adapter_starts_from_its_configuration(self):
        from crit_eval.cli import adapter_config
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory) / "adapter.py"
            self.assertEqual(adapter_config(str(adapter), '{"draft_width": 2}', "--config"), {"draft_width": 2})
            (Path(directory) / "configuration.json").write_text('{"draft_width": 4, "graphs": true}')
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(adapter_config(str(adapter), "{}", "--config"), {"draft_width": 4, "graphs": True})
                self.assertEqual(adapter_config(str(adapter), '{"draft_width": 2}', "--config"),
                                 {"draft_width": 2, "graphs": True})
            self.assertEqual(adapter_config(None, "{}", "--config"), {})

    def test_a_crit_package_is_measured_through_cores_adapter(self):
        """--package: the package's engine opens through Core's eval-v1 adapter (crit_core/eval_adapter.py), which
        reads the package's configuration.json under the overrides; a folder that is no plugin package is refused."""
        import json
        import crit_core.eval_adapter
        from crit_eval.cli import package_engine
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            with self.assertRaisesRegex(SystemExit, "is no crit engine package: it holds plugins/ and configuration.json"):
                package_engine(str(package), "{}", "--config")
            (package / "plugins").mkdir()
            (package / "configuration.json").write_text('{"plugins": {"use": {}}}')
            adapter, config = package_engine(str(package), '{"draft_width": 2}', "--config")
            self.assertEqual(adapter, crit_core.eval_adapter.__file__)
            self.assertEqual(json.loads(config), {"draft_width": 2, "package": str(package.resolve())})

    def test_wrong_token_count_is_rejected(self):
        class Short:
            def generate(self, prompt, n, on_tokens):
                on_tokens([1])
                return {"tokens": [1]}
        with self.assertRaises(RuntimeError):
            timing.timed_generate(Short(), [1, 2], 4)

    def test_a_run_given_no_headroom_places_the_model_at_crit_cores(self):
        from crit_plugins.memory import HEADROOM
        self.assertEqual(runner.VRAM_HEADROOM_BYTES, HEADROOM)
        stop = RuntimeError("priced")
        # The required context is priced with Core's headroom, not 1 GiB ...
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(runner, "context_requirement", side_effect=stop) as priced:
            data = Path(directory)
            fixture(data)
            with self.assertRaises(RuntimeError):
                run_full(MOCK, "unused-model", data, data / "result.json", {"max_context": 64},
                         warmups=0, repetitions=1, log=lambda message: None, bandwidth_gbs=1.0)
        self.assertEqual(priced.call_args.args[3], HEADROOM)
        # ... and so are the weights' tiers, for settings that carry no vram_headroom_bytes.
        with patch.object(runner, "placement", return_value=None) as placed, \
                patch.object(runner, "derive_tiers", return_value=None):
            runner.placement_tiers("unused-model", {"memory_free_bytes": 1 << 34}, {}, 4096, {}, None, None)
        self.assertEqual(placed.call_args.args[2], HEADROOM)

    def test_a_package_run_sizes_its_computed_context_by_the_packages_engine_spec(self):
        # crit eval run --package: the context Eval computes is priced by the engine's EngineSpec (its KV elements a
        # token, the held bytes of its 16-bit matrices), resolved before any load, where a run gives no context; a
        # spec crit Core cannot resolve leaves the config's static model, and says so.
        stop, spec = RuntimeError("priced"), {"values": {"kv_elements_per_token": {"value": 25600}}}
        with tempfile.TemporaryDirectory() as directory,                 patch("crit_core.spec.engine_spec", return_value=spec) as resolved,                 patch.object(runner, "context_requirement", side_effect=stop) as priced:
            data = Path(directory)
            fixture(data)
            with self.assertRaises(RuntimeError):
                run_full(MOCK, "unused-model", data, data / "result.json", {"package": "PACKAGE"},
                         warmups=0, repetitions=1, log=lambda message: None, bandwidth_gbs=1.0)
        self.assertEqual(resolved.call_args.args, ("PACKAGE", "unused-model"))
        self.assertIs(priced.call_args.kwargs["spec"], spec)
        logged = []
        with patch("crit_core.spec.engine_spec", side_effect=ValueError("no model plugin")):
            self.assertIsNone(runner.package_spec({"package": "PACKAGE"}, "unused-model", logged.append))
        self.assertIn("sized by the checkpoint's config", logged[0])
        self.assertIsNone(runner.package_spec({"max_context": 64}, "unused-model"))   # another adapter: no spec


class CharacterText:
    """A stand-in for crit_core.text.ModelText whose tokens are characters."""
    class tokenizer:
        @staticmethod
        def encode(text, *, add_special_tokens, split_special_tokens=None):
            return [ord(c) for c in text]

        @staticmethod
        def decode(ids):
            return "".join(map(chr, ids))

    def thinking_off(self, tools=None):
        return {}


class PrepareTests(unittest.TestCase):
    def test_model_identity_counts_index_shards_in_a_subfolder(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder)
            (model / "tensors").mkdir()
            (model / "tensors" / "a.safetensors").write_bytes(b"x" * 5)
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "tensors/a.safetensors"}}))
            first = prepare.model_identity(model)
            self.assertEqual(first["files"]["weight_files"], {"tensors/a.safetensors": 5})
            (model / "tensors" / "a.safetensors").write_bytes(b"x" * 6)
            self.assertNotEqual(prepare.model_identity(model)["sha256"], first["sha256"])

    def test_long_context_prompt_has_the_exact_length(self):
        class Model(CharacterText):
            def render(self, messages, tools=None, **variables):
                return "<u>" + messages[-1]["content"] + "</u><a>"
        case = {"id": "long", "prompt_tokens": 400, "document": "long_document.txt",
                "messages": [{"role": "user", "content": "Summarize.\n\n{document}"}]}
        ids = prepare.speed_case(Model(), case)
        self.assertEqual(len(ids), 400)
        self.assertEqual(ids[-7:], [ord(c) for c in "</u><a>"])

    def test_a_speed_prompts_messages_render_to_its_token_ids(self):
        class Model(CharacterText):
            def render(self, messages, tools=None, **variables):
                return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<a>"
        case = {"id": "long", "prompt_tokens": 400, "document": "long_document.txt",
                "messages": [{"role": "user", "content": "Summarize.\n\n{document}"}]}
        ids, messages, tools = prepare.speed_prompt(Model(), case)
        self.assertEqual(len(ids), 400)
        self.assertEqual(prepare.token_ids(Model(), Model().render(messages, tools)), ids)  # the document cut to fit

    def test_a_tokenizer_marking_the_start_of_its_input_marks_only_the_renders_start(self):
        # Metaspace with prepend_scheme "first" (SentencePiece-style Llama tokenizers) puts a word marker (id 2 here)
        # before text that starts the input, so the document and the tail encoded on their own got one each that the
        # served render, encoded whole, does not have.
        class Model(CharacterText):
            class tokenizer:
                special_ids = frozenset({1})
                added_tokens = {1: SimpleNamespace(content="\x01")}

                @staticmethod
                def encode(text, *, add_special_tokens, split_special_tokens=None):
                    ids = []
                    for index, part in enumerate(text.split("\x01")):
                        ids += [1] if index else []
                        ids += ([2] if index == 0 and part else []) + [ord(c) for c in part]
                    return ids

                @staticmethod
                def decode(ids):
                    return "".join(chr(i) for i in ids if i != 2)

            def render(self, messages, tools=None, **variables):
                return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<a>"
        case = {"id": "long", "prompt_tokens": 400, "document": "long_document.txt",
                "messages": [{"role": "user", "content": "Summarize.\n\n{document}"}]}
        ids, messages, tools = prepare.speed_prompt(Model(), case)
        self.assertEqual((len(ids), ids.count(2)), (400, 1))
        self.assertEqual(prepare.token_ids(Model(), Model().render(messages, tools)), ids)
        self.assertEqual(prepare.piece_ids(Model(), "ab"), [ord("a"), ord("b")])

    def test_a_cut_whose_last_token_merges_with_the_template_after_it_is_the_servers_render(self):
        # A tokenizer that writes ",\n" as one token: a document cut after a comma, before the template's newline,
        # renders to one token fewer than head + cut + tail; the window starts later and the prompt is its render, at
        # the case's length.
        class Model(CharacterText):
            class tokenizer:
                @staticmethod
                def encode(text, *, add_special_tokens, split_special_tokens=None):
                    return [0x2C0A if part == ",\n" else ord(part) for part in re.findall(r",\n|.|\n", text, re.S)]

                @staticmethod
                def decode(ids):
                    return "".join(",\n" if i == 0x2C0A else chr(i) for i in ids)

            def render(self, messages, tools=None, **variables):
                return "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + "<a>"
        case = {"id": "long", "prompt_tokens": 400, "document": "long_document.txt",
                "messages": [{"role": "user", "content": "Summarize.\n\n{document}"}]}
        model = Model()
        head, tail = prepare.document_frame(model, prepare.speed_messages(case, prepare.SENTINEL)[0])
        document = prepare.piece_ids(model, (prepare.SUITE_DIR / case["document"]).read_text(encoding="utf-8"))
        comma = document.index(ord(",")) + 1
        case["prompt_tokens"] = len(head) + comma + len(tail)   # the frame's room ends right after a comma
        self.assertEqual(len(prepare.token_ids(model, model.render(prepare.speed_messages(
            case, model.tokenizer.decode(document[:comma]))[0]))), case["prompt_tokens"] - 1)   # one token short
        ids, messages, tools = prepare.speed_prompt(model, case)
        self.assertEqual(len(ids), case["prompt_tokens"])
        self.assertEqual(prepare.token_ids(model, model.render(messages, tools)), ids)

    def test_agent_case_renders_tools_and_file_contents_and_fills_the_inline_document(self):
        seen = {}

        class Model(CharacterText):
            def render(self, messages, tools=None, **variables):
                seen["tools"] = tools
                return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<a>"
        case = {"id": "agent", "prompt_tokens": 9000, "tools": "agent/tools.json", "document": "agent/reference.py.txt",
                "messages": [{"role": "user", "content": "Task"},
                             {"role": "tool", "content_file": "agent/prepare.py.txt"},  # contains "{document}"
                             {"role": "tool", "content": "{document}"}]}
        ids = prepare.speed_case(Model(), case)
        self.assertEqual(len(ids), 9000)
        self.assertEqual([t["function"]["name"] for t in seen["tools"]], ["read_file", "grep", "edit_file", "run_command"])
        text = "".join(chr(i) for i in ids)
        self.assertIn('replace("{document}"', text)  # the file read is left as written
        self.assertTrue(text.endswith("<a>"))

    def test_suite_cases_and_protocol_prefill_cases_agree(self):
        suite = json.loads((ROOT / "crit_eval/suite/speed.json").read_text(encoding="utf-8"))
        protocol = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))
        ids = [c["id"] for c in suite["cases"]]
        self.assertEqual(ids, ["chat", "code", "math", "tool-call", "long-summary", "agent-long"])
        self.assertTrue(set(protocol["speed"]["prefill_cases"]) <= set(ids))
        for case in suite["cases"]:
            for message in case["messages"]:
                if "content_file" in message:
                    self.assertTrue((ROOT / "crit_eval/suite" / message["content_file"]).is_file())


# Every released protocol id with the protocol and suite it names. Append only, at a release: versions come with
# crit-eval's releases, and between releases a change stays under the coming release's id (docs/README.md).
PROTOCOLS = {
    "crit-eval-v4": "345143e9b1a3c33f08efd20512d66afe438b2e30a07b6c4e67cf7ad3a58bc461",
    "crit-eval-v4.1": "90b938a9641178a19c14e3b505491757c844a442bcbcb86ccad1d7415a5cc0af",  # served engines
    "crit-eval-v5": "24a1ca7b64b191246c7e4a964bd3a6d413207a6c2cddf9d8ba4a747493822bd1",  # chat messages, reply quality
    "crit-eval-v6": "5efdc396d65f37edd3c19c10ca91c34d1be262b86f522c25b9b2e4f4685e611e",  # fixed-text quality, honesty
    "crit-eval-v7": "2b752699bd3895c0f14809ddd7ee16ed78a26e1faedc83042e936b25ef68d21e",  # sampled decode, sampling check
    "crit-eval-v7.1": "92f67c4bebfa2d7b4f7800ec5bc11089147a51e1300877263a581bd21a4ff9a0",  # profiles (hub)
    "crit-eval-v7.2": "334980fc70308403e8c278c98614d5fda270c907c5ac0eb6775be0dca8edf98f",  # sampling check on warmups
    "crit-eval-v7.3": "f93174627087ca2f3b6ccff40d42790f2ad0dfbd8b2bde0844ccbfa3bdb7f9ae",  # hub: retrieval at 4K, 32K, max
    "crit-eval-v8": "f15b05a73387399d950ab3f31fe27dc4eec1b16662a65b91d0f9a583f44ac8ad",  # one long text per length, ...
    "crit-eval-v0.1.0": "a39facfb4d13d4054ab3da3445564606d4a0696f93e5583b8e0a076467858412",  # crit-eval's first release
    "crit-eval-v0.1.2": "a373c9c54f5b00d8d986da7dac0a2480049b0bbef1999d4c9fdd8ac72bc3edad",  # quality modes
    "crit-eval-v0.2.0": "8baf8ea4edbad3ad1a0ac06dd7775df74a3e216a32696d1c3b5533cf19a9dd1a",  # speed budget x2, spread on every text
    "crit-eval-v0.2.1": "5ec78e08cafea54a1cf3e73233f8c6be6e5151499cf95e0ba711130f5c984792",  # prompt perplexity reported
    "crit-eval-v0.2.2": "3a637b009a7fc2670db2ce714c2b6c9d0dc9393594260e9c2751e8f02713eb0e",  # spread probe on the short texts
    "crit-eval-v0.3.0": "b6761b006fc61e9a5f9315241bc1fb5437bfb09661665e3628dfb6c63c20dbd7",  # speed by allowance
    "crit-eval-v0.4.0": "3f6a56953fe781d6f683970ba5c814ef0451246e73259b98e019934a5e5ddc28",  # stages, certification
    "crit-eval-v0.5.0": "14a342ae8f2b9f413c7c748f71c8831cab8bec36f607184bfd310f8b2d3472d3",  # releases 0.5.0 to 0.5.3
    "crit-eval-v0.6.0": "0ccc760244b448454b16b5eeafef260de88b7811f6a2ace55b53c3938695a812",  # release 0.6.0: modes preserve and speed
    "crit-eval-v0.7.0": "e13a0225f4998250a485d428b12b228a8dc9699faab3b9e084668b74fdbb0580",  # release 0.7.0: sampled suite in stage 1
    "crit-eval-v0.7.1": "aa0c304e831dbf7368718b7e97b937bbf32567a132a1921ed7816b825d5ff56d",  # releases 0.7.1 to 0.7.3: honesty by exactness, staged steady state
    "crit-eval-v0.8.0": "64a97ad352f537567fe1b3bc9c593af3a9fa9e73744247f2d1c2b446e664aa6f",  # decode speed is sampled decode only; speed prices 16-bit matrices in 8 bits
    "crit-eval-v0.8.1": "fb2500d9278bd1e23cf3ad187cd63b378500f3e077d0f4415de0af442fc7df09",  # release 0.8.1: retrieval judges a reasoning model answer after a reasoning budget
    "crit-eval-v0.8.2": "5ccb432eea193b9e5474aa47b762f3946621b38b945680118bc23fa3fab806b8",  # release 0.8.2: speed judges a checkpoint's quantized activations by their measured allowance
    "crit-eval-v0.9.0": "4f5a69f495b56c277c2c49b203119cbd7100c22efa62b3d5c9d6a57c64378bbb",  # release 0.9.0: every request built from its case's one definition; the 16-bit baseline and canaries reported
    "crit-eval-v0.9.1": "d02d72fe8e906865b3896b1235d64e60f66def79c3ea208476791ba3f80109ca",  # release 0.9.1: an engine that computes on the host is measured on a quiet host (host_quiet)
    "crit-eval-v0.10.0": "04cfff4003f55029ded90755029cd37c6413a4507a9d8b45e674d1de0d49ce6e",  # release 0.10.0: the exactness setting strict | relaxed; speculative_match
    "crit-eval-v0.10.2": "dd67c7cc871e8e46092e2e3e12ac0f8a74cd2454b070be7a2ae07f62fa1329e3",  # release 0.10.2: the open loop and image cases, reported
    "crit-eval-v0.10.3": "28c48429130b5431a88f66cc7742ed67a24e3b31f02068ee26e7904bbd4221f9",  # release 0.10.3: relaxed is the default setting
    "crit-eval-v0.10.5": "081c6dc7124b93a580b30805231aa52de73a20228b97f4d0e3c2d1d0df29bccc",  # release 0.10.5: models that write canvases
    "crit-eval-v0.10.6": "8c3466edfecfe71831b674ba6ba192b94f4be654b4e324c28d793d13605c5382",  # release 0.10.6: a server that reuses prompts unreported is refused; the generality gate measures the baseline beside the candidate
    "crit-eval-v0.10.7": "31fff078b92171a1ccfb24c456d8b85dc78c23d3bc9d77a07b414728e8c9a47d",  # release 0.10.7: agent-long fitted to the models whose template or tokenizer kept it out
}


def protocol_fingerprint():
    protocol = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))
    protocol.pop("protocol")
    return hashlib.sha256((json.dumps(protocol, sort_keys=True) + prepare.suite_identity()).encode()).hexdigest()


class ModelDescriptionTests(unittest.TestCase):
    def test_a_result_names_its_model_by_repository_revision_and_quantization(self):
        with tempfile.TemporaryDirectory() as directory:
            revision = "a" * 40
            for folder, name, repository, found in (
                    (Path(directory) / "hub/models--acme--Tiny-7B-NVFP4/snapshots" / revision, "Tiny-7B-NVFP4",
                     "acme/Tiny-7B-NVFP4", revision),
                    (Path(directory) / "Tiny-7B-NVFP4" / revision, "Tiny-7B-NVFP4", None, revision),
                    # crit pull's engine store
                    (Path(directory) / "engines/models" / f"acme--Tiny-7B-NVFP4@{revision}", "Tiny-7B-NVFP4",
                     "acme/Tiny-7B-NVFP4", revision),
                    (Path(directory) / "tiny", "tiny", None, None)):
                folder.mkdir(parents=True)
                (folder / "config.json").write_text(json.dumps({
                    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
                    "quantization_config": {"quant_method": "modelopt", "group_size": 16, "producer": "x"}}))
                described = prepare.model_description(folder)
                self.assertEqual((described["name"], described["repository"], described["revision"]),
                                 (name, repository, found))
                self.assertEqual(described["architectures"], ["Qwen3ForCausalLM"])
                self.assertEqual(described["quantization"], {"quant_method": "modelopt", "group_size": 16})
                self.assertNotIn(directory, json.dumps(described))
            self.assertIsNone(prepare.model_description(Path(directory) / "missing"))   # not on this machine
            broken = Path(directory) / "broken"
            broken.mkdir()
            (broken / "config.json").write_text("{not json")
            from crit_core.model import ConfigError
            with self.assertRaises(ConfigError):   # a model that is there but unreadable says why
                prepare.model_description(broken)


class ProtocolVersionTests(unittest.TestCase):
    def test_the_protocol_id_names_one_protocol_and_suite(self):
        current = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))["protocol"]
        fingerprint = protocol_fingerprint()
        if current in PROTOCOLS:   # a released protocol never changes
            self.assertEqual(PROTOCOLS[current], fingerprint,
                             f"crit_eval/protocol.json or crit_eval/suite changed under the released {current}")
        else:   # the coming release's id, above every released one; the release names it and pins it here
            self.assertGreater(protocol_version(current), protocol_version(max(PROTOCOLS, key=protocol_version)))

    def test_the_suite_has_one_identity_on_every_platform(self):
        class WindowsOrder(type(Path())):  # sorts as a Windows path does, without case
            def __lt__(self, other):
                return [part.lower() for part in self.parts] < [part.lower() for part in other.parts]
        names = ["agent/README.md.txt", "agent/cli.py.txt", "long.json", "long_document.txt"]
        with tempfile.TemporaryDirectory() as temp:
            for name in names:
                (Path(temp) / name).parent.mkdir(exist_ok=True)
                (Path(temp) / name).write_bytes(name.encode())
            with patch.object(prepare, "SUITE_DIR", WindowsOrder(temp)):
                found = prepare.suite_identity()
        self.assertEqual(found, hashlib.sha256(b"".join(n.encode() + b"\0" + n.encode() for n in names)).hexdigest())

        self.assertEqual(protocol_version("crit-eval-v0.1.0"), (0, 1, 0))
        self.assertEqual(protocol_version("crit-eval-v1.12.3"), (1, 12, 3))
        self.assertEqual(protocol_version("crit-eval-v4"), (-1, 4, 0))   # the ids before crit Eval's releases
        self.assertEqual(protocol_version("crit-eval-v4.1"), (-1, 4, 1))
        self.assertLess(protocol_version("crit-eval-v8"), protocol_version("crit-eval-v0.1.0"))
        for wrong in ("crit-eval-v", "crit-eval-4", "crit-eval-v4.1.2.0", "crit-eval-v0.1", "eval-v1", None):
            with self.assertRaises(ValueError):
                protocol_version(wrong)
        # A series: one minor before 1.0, one major from 1.0 on; each earlier id's own major.
        self.assertEqual(protocol_series("crit-eval-v0.1.0"), protocol_series("crit-eval-v0.1.7"))
        self.assertNotEqual(protocol_series("crit-eval-v0.1.0"), protocol_series("crit-eval-v0.2.0"))
        self.assertEqual(protocol_series("crit-eval-v1.0.0"), protocol_series("crit-eval-v1.4.2"))
        self.assertEqual(protocol_series("crit-eval-v4"), protocol_series("crit-eval-v4.1"))
        self.assertNotEqual(protocol_series("crit-eval-v8"), protocol_series("crit-eval-v0.1.0"))

    def test_prepared_data_runs_under_every_version_of_its_series_and_suite(self):
        prepared = {"protocol": "crit-eval-v0.1.0", "suite_sha256": SUITE}
        prepare.check_prepared(prepared, {"protocol": "crit-eval-v0.1.0"}, "data")
        prepare.check_prepared(prepared, {"protocol": "crit-eval-v0.1.2"}, "data")
        for other in ({"protocol": "crit-eval-v0.2.0", "suite_sha256": SUITE},
                      {"protocol": "crit-eval-v8", "suite_sha256": SUITE},
                      {"protocol": "crit-eval-v0.1.0", "suite_sha256": "another suite"},
                      {"suite_sha256": SUITE}):
            with self.assertRaises(SystemExit):
                prepare.check_prepared(other, {"protocol": "crit-eval-v0.1.0"}, "data")


def header_fixture():
    tensors = {
        "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [1000, 64]},
        "model.language_model.layers.0.mlp.up_proj.weight_packed": {"dtype": "U8", "shape": [128, 32]},
        "model.language_model.layers.0.mlp.up_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [128, 4]},
        "model.language_model.layers.0.self_attn.q_proj.weight": {"dtype": "F8_E4M3", "shape": [64, 64]},
        "model.language_model.layers.0.self_attn.q_proj.weight_scale": {"dtype": "BF16", "shape": [64, 1]},
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": {"dtype": "BF16", "shape": [4, 64]},
        "model.language_model.layers.0.input_layernorm.weight": {"dtype": "BF16", "shape": [64]},
        "model.language_model.layers.0.linear_attn.conv1d.weight": {"dtype": "BF16", "shape": [64, 1, 4]},
        "model.visual.blocks.0.mlp.fc1.weight": {"dtype": "BF16", "shape": [256, 64]},
        "lm_head.weight": {"dtype": "F8_E4M3", "shape": [1000, 64]},
    }
    size = {"BF16": 2, "F8_E4M3": 1, "U8": 1}
    offset = 0
    for tensor in tensors.values():
        count = 1
        for dim in tensor["shape"]:
            count *= dim
        tensor["data_offsets"] = [offset, offset + count * size[tensor["dtype"]]]
        offset += count * size[tensor["dtype"]]
    return tensors


def write_safetensors(path, tensors):
    """A safetensors file of zero bytes for each tensor of a header."""
    blob = json.dumps(tensors).encode()
    payload = max((t["data_offsets"][1] for t in tensors.values()), default=0)
    Path(path).write_bytes(len(blob).to_bytes(8, "little") + blob + bytes(payload))
    return Path(path)


class CeilingTests(unittest.TestCase):
    def test_matmul_flops_by_stored_format(self):
        with tempfile.TemporaryDirectory() as directory:
            shard = inspect_safetensors(write_safetensors(Path(directory) / "model.safetensors", header_fixture()))
        flops, matrices = ceiling.matmul_flops({tensor.name: tensor for tensor in shard.tensors})
        self.assertEqual(flops, {"nvfp4": 2 * 128 * 64, "fp8": 2 * 64 * 64, "bf16": 2 * 4 * 64})
        self.assertEqual(matrices, {"nvfp4": 1, "fp8": 1, "bf16": 1})

    def test_model_ceiling_reads_headers_and_config(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            write_safetensors(model / "model.safetensors", header_fixture())
            write_safetensors(model / "model_mtp.safetensors", header_fixture())  # draft: ignored
            config = {"text_config": {"num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
                                      "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                                      "linear_num_value_heads": 2, "linear_key_head_dim": 4, "linear_value_head_dim": 4}}
            (model / "config.json").write_text(json.dumps(config))
            out = ceiling.model_ceiling(model)
        self.assertEqual(out["matmul_flops_per_token"]["nvfp4"], 2 * 128 * 64)
        self.assertEqual(out["attention_layers"], 1)
        self.assertEqual(out["attention_flops_per_pair"], 4 * 2 * 8)
        self.assertEqual(out["kv_bytes_per_token"], 2 * 1 * 8 * 2)
        self.assertEqual(out["recurrent_flops_per_token"], 3 * 2 * (4 * 4 * 4 + 2 * 64 * 8))
        # Everything but the embedding table and the vision tower is read once per pass.
        read = 128 * 32 + 128 * 4 + 64 * 64 + 64 * 2 + 4 * 64 * 2 + 64 * 2 + 64 * 4 * 2 + 1000 * 64
        self.assertEqual(out["weight_bytes"], read)
        self.assertIsNone(ceiling.model_ceiling(Path(directory) / "missing"))

    def test_a_token_multiplies_only_the_experts_it_is_routed_to(self):
        tensors, offset = {}, 0
        for name, shape in ([("model.layers.0.self_attn.q_proj.weight", [64, 64])]
                            + [(f"model.layers.0.mlp.experts.{e}.up_proj.weight", [32, 64]) for e in range(8)]):
            size = shape[0] * shape[1]
            tensors[name] = {"dtype": "F8_E4M3", "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        dense, expert = 2 * 64 * 64, 2 * 32 * 64
        for routing, share in (({"num_experts": 8, "num_experts_per_tok": 2}, 0.25), ({}, 0.0)):
            with self.subTest(share=share), tempfile.TemporaryDirectory() as directory:
                model = Path(directory)
                write_safetensors(model / "model.safetensors", tensors)
                (model / "config.json").write_text(json.dumps({"num_hidden_layers": 1, **routing}))
                out = ceiling.model_ceiling(model)
                self.assertEqual(out["matmul_flops_per_token"], {"fp8": dense + 8 * expert * share})
                self.assertEqual(out["matmul_flops_stored"], {"fp8": dense + 8 * expert})
                self.assertEqual((out["expert_share"], out["matrices"]), (share, {"fp8": 9}))
                missing = headroom.prefill_summary({}, out, {"bf16": 1.0, "fp8": 1.0}, [])["missing"]
                self.assertEqual(missing, [] if share else [ceiling.UNROUTED])

    def test_experts_stacked_in_one_parameter_count_as_their_matrices(self):
        # A module that holds its experts as one 3-D parameter stores it under the parameter's own name, no `.weight`.
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            write_safetensors(model / "model.safetensors", {
                "model.layers.0.experts.down_proj": {"dtype": "BF16", "shape": [8, 32, 64], "data_offsets": [0, 32768]}})
            (model / "config.json").write_text(json.dumps(
                {"num_hidden_layers": 1, "num_experts": 8, "num_experts_per_tok": 2}))
            out = ceiling.model_ceiling(model)
        self.assertEqual(out["matmul_flops_per_token"], {"bf16": 2 * 2 * 32 * 64})
        self.assertEqual(out["matrices"], {"bf16": 8})

    def test_exl2_checkpoints_are_refused_and_exl3_matrices_counted(self):
        trellis = {"model.layers.0.mlp.up_proj.trellis": {"dtype": "I16", "shape": [4, 4, 64],
                                                          "data_offsets": [0, 2048]},
                   "model.norm.weight": {"dtype": "BF16", "shape": [64], "data_offsets": [2048, 2176]}}
        q_weight = {"model.layers.0.mlp.up_proj.q_weight": {"dtype": "I32", "shape": [16, 64],
                                                            "data_offsets": [0, 4096]}}
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            write_safetensors(model / "model.safetensors", q_weight)
            (model / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
            with self.assertRaisesRegex(ValueError, "EXL2 weights are not read: they are decoded only in CUDA kernels"):
                ceiling.model_ceiling(model)
        for quantization in ({"quant_method": "exl3", "bits": 4}, None):
            with self.subTest(quantization=quantization), tempfile.TemporaryDirectory() as directory:
                model = Path(directory)
                write_safetensors(model / "model.safetensors", trellis)
                config = {"num_hidden_layers": 1, **({"quantization_config": quantization} if quantization else {})}
                (model / "config.json").write_text(json.dumps(config))
                out = ceiling.model_ceiling(model)
                self.assertEqual(out["matmul_flops_per_token"]["bf16"], 2 * 64 * 64)   # a 64 x 64 matrix at 4 bits

    def test_prefill_floor_adds_matmul_attention_and_recurrent_time(self):
        model = {"matmul_flops_per_token": {"nvfp4": 4e9, "fp8": 2e9}, "attention_flops_per_pair": 1e5,
                 "recurrent_flops_per_token": 1e6}
        floor, missing = ceiling.prefill_floor_ms(model, {"nvfp4": 1000, "fp8": 500, "bf16": 200}, 1000)
        self.assertEqual(missing, [])
        self.assertAlmostEqual(floor["matmul_ms"], 1000 * (4e9 / 1e15 + 2e9 / 5e14) * 1000)
        # Attention runs at the faster FP8 rate (500 TFLOPS); the recurrence stays at BF16.
        self.assertAlmostEqual(floor["attention_ms"], 1000 * 1001 / 2 * 1e5 / 5e14 * 1000)
        self.assertAlmostEqual(floor["recurrent_ms"], 1000 * 1e6 / 2e14 * 1000)
        self.assertAlmostEqual(floor["total_ms"], floor["matmul_ms"] + floor["attention_ms"] + floor["recurrent_ms"])
        self.assertEqual(ceiling.prefill_floor_ms(model, {"nvfp4": 1000, "bf16": 200}, 10)[1], ["fp8 GEMM rate"])
        bf16_only = {"matmul_flops_per_token": {"bf16": 1e9}, "attention_flops_per_pair": 1e5}
        self.assertAlmostEqual(ceiling.prefill_floor_ms(bf16_only, {"bf16": 200}, 10)[0]["attention_ms"],
                               10 * 11 / 2 * 1e5 / 2e14 * 1000)
        self.assertIsNone(ceiling.prefill_floor_ms(model, None, 10)[0])

    def test_ttft_floor_is_the_larger_of_compute_and_one_weight_read(self):
        model = {"matmul_flops_per_token": {"bf16": 1e10}, "attention_flops_per_pair": 0, "recurrent_flops_per_token": 0,
                 "weight_bytes": 10e9, "kv_bytes_per_token": 4e5}
        short, missing = ceiling.ttft_floor_ms(model, {"bf16": 100}, 1000, 100, kv_bytes_per_token=1e5)
        self.assertEqual(missing, [])
        self.assertEqual(short["bound"], "memory")  # 10 ms of reading weights beats 10 ms x 100 / 1,000 of math
        self.assertAlmostEqual(short["total_ms"], (10e9 + 1e5 * 100) / 1e12 * 1000)
        long, _ = ceiling.ttft_floor_ms(model, {"bf16": 100}, 1000, 10000, kv_bytes_per_token=1e5)
        self.assertEqual(long["bound"], "compute")
        self.assertAlmostEqual(long["total_ms"], 10000 * 1e10 / 1e14 * 1000)
        declared, _ = ceiling.ttft_floor_ms(model, {"bf16": 100}, 1000, 100, bytes_per_pass=20e9,
                                            kv_bytes_per_token=1e5)
        self.assertAlmostEqual(declared["memory_ms"], (20e9 + 1e5 * 100) / 1e12 * 1000)
        self.assertIn("device bandwidth (--device)", ceiling.ttft_floor_ms(model, {"bf16": 100}, None, 100)[1])

    def test_ttft_floor_writes_no_kv_but_at_the_engines_count(self):
        # The model's 16-bit K and V say nothing of the precision the engine stores: without the engine's count the
        # prompt's KV writes are left out, still a floor, and the TTFT summary asks for the count.
        model = {"matmul_flops_per_token": {"bf16": 1e10}, "attention_flops_per_pair": 0, "recurrent_flops_per_token": 0,
                 "weight_bytes": 10e9, "kv_bytes_per_token": 1e5}
        floor, missing = ceiling.ttft_floor_ms(model, {"bf16": 100}, 1000, 100)
        self.assertEqual(missing, [])
        self.assertAlmostEqual(floor["memory_ms"], 10e9 / 1e12 * 1000)
        speed = {"cases": {"short": {"status": "measured", "prompt_tokens": 100, "ttft_ms": 50.0, "samples": []}}}
        unread = headroom.ttft_summary({}, speed, model, {"bf16": 100}, 1000)
        self.assertAlmostEqual(unread["cases"]["short"]["floor"]["memory_ms"], 10e9 / 1e12 * 1000)
        self.assertEqual(unread["missing"], [headroom.KV_BYTES])
        given = headroom.ttft_summary({"kv_bytes_per_token": 2e4}, speed, model, {"bf16": 100}, 1000)
        self.assertAlmostEqual(given["cases"]["short"]["floor"]["memory_ms"], (10e9 + 2e4 * 100) / 1e12 * 1000)
        self.assertEqual(given["missing"], [])

    def test_probe_keeps_the_median_of_each_value(self):
        samples = [{"device": "gpu", "bandwidth_gbs": b, "tflops": {"fp8": f}} for b, f in ((100, 5), (300, 7), (200, 6))]
        combined = probe.combine(samples)
        self.assertEqual(combined["bandwidth_gbs"], 200)
        self.assertEqual(combined["tflops"], {"fp8": 6})

    def test_probe_keeps_the_median_host_to_device_rate_per_kind_and_size(self):
        curves = ({"pinned": {"65536": 9.0, "268435456": 28.0}, "pageable": {"65536": 5.0}},
                  {"pinned": {"65536": 7.0, "268435456": 29.0}, "pageable": {"65536": 6.0}, "mapped_read": {"65536": 4.0}},
                  {"pinned": {"65536": 8.0, "268435456": 27.0}, "pageable": {"65536": 0.0}})   # 0: an allocation failed
        samples = [{"device": "gpu", "bandwidth_gbs": 100, "host_to_device_gbs": c} for c in curves]
        combined = probe.combine(samples)
        self.assertEqual(combined["host_to_device_gbs"], {"mapped_read": {"65536": 4.0}, "pageable": {"65536": 5.5},
                                                         "pinned": {"65536": 8.0, "268435456": 28.0}})
        self.assertEqual(list(combined["host_to_device_gbs"]["pinned"]), ["65536", "268435456"])   # sizes in byte order
        self.assertEqual(probe.combine([{"device": "gpu", "bandwidth_gbs": 1}])["host_to_device_gbs"], {})   # older probes
        failed = [{"device": "gpu", "bandwidth_gbs": 1, "host_to_device_gbs": {"pinned": {"65536": 0.0, "1048576": 9.0},
                                                                              "mapped_read": {"65536": 0.0}}}]
        self.assertEqual(probe.combine(failed)["host_to_device_gbs"], {"pinned": {"1048576": 9.0}})   # unmeasured left out

    def test_floors_take_each_formats_best_rate_gemm_or_raw_tensor_cores(self):
        samples = [{"device": "gpu", "bandwidth_gbs": 1, "tflops": {"bf16": 185.0, "fp8": 522.0, "nvfp4": 1108.0},
                    "mma_tflops": {"bf16": b, "fp16_acc": 2 * b, "fp8": 500.0, "nvfp4": 1990.0}} for b in (251.0, 252.0, 253.0)]
        combined = probe.combine(samples)
        self.assertEqual(combined["mma_tflops"], {"bf16": 252.0, "fp16_acc": 504.0, "fp8": 500.0, "nvfp4": 1990.0})
        rates, sources = ceiling.best_rates(combined)
        # cuBLASLt's BF16 GEMM is not this device's best BF16 kernel; its FP8 GEMM beats the raw rate measured.
        self.assertEqual(rates, {"bf16": 252.0, "fp8": 522.0, "nvfp4": 1990.0, "fp16_acc": 504.0})
        self.assertEqual(sources, {"bf16": "raw MMA", "fp8": "cuBLASLt GEMM", "nvfp4": "raw MMA", "fp16_acc": "raw MMA"})
        older = probe.combine([{"device": "gpu", "bandwidth_gbs": 1, "tflops": {"bf16": 185.0}}])
        self.assertIsNone(older["mma_tflops"])
        self.assertEqual(ceiling.best_rates(older), ({"bf16": 185.0}, {"bf16": "cuBLASLt GEMM"}))
        self.assertEqual(ceiling.best_rates(None), ({}, {}))

    def test_formats_without_matrix_units_are_priced_at_the_bf16_rate(self):
        # An RTX 3090 (8.6) has no FP8 or FP4 MMA, an RTX 4090 (8.9) no FP4; cuBLASLt GEMM rates alone.
        ampere = probe.combine([{"device": "gpu", "compute_capability": "8.6", "cuda_runtime": 13010,
                                 "bandwidth_gbs": 1, "tflops": {"bf16": 71.0}}])
        self.assertEqual((ampere["backend"], ampere["arch"], ampere["runtime_version"]), ("cuda", "sm_86", 13010))
        self.assertEqual(ampere["unsupported_formats"], ["fp8", "nvfp4", "fp4_fp8"])
        rates, sources = ceiling.best_rates(ampere)
        self.assertEqual(rates, {"bf16": 71.0, "fp8": 71.0, "nvfp4": 71.0, "fp4_fp8": 71.0})
        self.assertEqual(sources["nvfp4"], ceiling.WIDENED)
        ada = {"compute_capability": "8.9", "tflops": {"bf16": 165.0, "fp8": 330.0}}
        self.assertEqual(ceiling.best_rates(ada)[0], {"bf16": 165.0, "fp8": 330.0, "nvfp4": 165.0, "fp4_fp8": 165.0})
        self.assertEqual(probe.identity({"compute_capability": "12.0"})[1], "sm_120a")
        # A probe without a compute capability (or an older file missing a rate) leaves the format unpriced.
        self.assertEqual(ceiling.best_rates({"tflops": {"bf16": 185.0}})[0], {"bf16": 185.0})
        # A HIP probe names its own identity and unsupported formats; its GEMM rates are hipBLASLt's.
        mi300 = probe.combine([{"backend": "hip", "device": "AMD Instinct MI300X", "arch": "gfx942",
                                "runtime_version": 60443483, "fp8_encoding": "e4m3fnuz",
                                "unsupported_formats": ["nvfp4", "fp4_fp8"], "bandwidth_gbs": 4000.0,
                                "tflops": {"bf16": 650.0, "fp8": 1300.0}, "mma_tflops": {}}])
        self.assertEqual((mi300["backend"], mi300["arch"], mi300["fp8_encoding"]), ("hip", "gfx942", "e4m3fnuz"))
        self.assertNotIn("compute_capability", mi300)
        rates, sources = ceiling.best_rates(mi300)
        self.assertEqual(rates, {"bf16": 650.0, "fp8": 1300.0, "nvfp4": 650.0, "fp4_fp8": 650.0})
        self.assertEqual((sources["fp8"], sources["nvfp4"]), ("hipBLASLt GEMM", ceiling.WIDENED))
        floor, missing = ceiling.prefill_floor_ms({"matmul_flops_per_token": {"nvfp4": 1e9}, "attention_flops_per_pair": 0},
                                                  rates, 1000)
        self.assertEqual(missing, [])
        self.assertAlmostEqual(floor["matmul_ms"], 1000 * 1e9 / 650e12 * 1000)

    def test_the_probe_picks_its_backend_and_hip_files_are_judged_by_the_hip_source(self):
        with patch.object(probe.shutil, "which", side_effect=lambda name: "/opt/rocm/bin/hipcc" if name == "hipcc" else None):
            self.assertEqual(probe.choose_backend(), "hip")
            self.assertEqual(probe.choose_backend("cuda"), "cuda")
            self.assertEqual(probe.choose_backend(nvcc="/usr/local/cuda/bin/nvcc"), "cuda")
        with patch.object(probe.shutil, "which", return_value=None):
            self.assertEqual(probe.choose_backend(), "cuda")   # nothing found: nvcc's error names what to install
        with self.assertRaises(SystemExit):
            probe.choose_backend("metal")
        hip = {key: {"x": 1.0} for key in probe.MEASURED if key != "mma_tflops"} | {
            "backend": "hip", "probe_sha256": hashlib.sha256(probe.SOURCES["hip"].read_bytes()).hexdigest()}
        self.assertEqual(probe.outdated(hip), [])   # no raw matrix rates is not outdated on HIP
        self.assertIn("measured by another probe source",
                      probe.outdated(hip | {"probe_sha256": hashlib.sha256(probe.SOURCE.read_bytes()).hexdigest()}))

    def test_the_probe_builds_for_the_devices_own_architecture(self):
        answers = {"12.0\n": ["-gencode", "arch=compute_120a,code=sm_120a"],
                   "8.9\n": ["-gencode", "arch=compute_89,code=sm_89"], "": ["-arch=native"]}
        for stdout, expected in answers.items():
            with self.subTest(stdout), patch.object(probe.subprocess, "run", return_value=SimpleNamespace(stdout=stdout)):
                self.assertEqual(probe.architecture(), expected)
        with patch.object(probe.subprocess, "run", side_effect=OSError("no nvidia-smi")):
            self.assertEqual(probe.architecture(), ["-arch=native"])

    def test_an_older_device_file_says_what_it_lacks(self):
        from crit_eval.limits import probe
        current = {key: {"x": 1.0} for key in probe.MEASURED} | {
            "probe_sha256": hashlib.sha256(probe.SOURCE.read_bytes()).hexdigest()}
        self.assertEqual(probe.outdated(current), [])
        self.assertEqual(probe.outdated(None), [])
        # The Nanbeige run's device file: cuBLASLt GEMM rates only, from a probe before the raw MMA rates.
        older = {"bandwidth_gbs": 1437.7, "tflops": {"bf16": 215.0}, "probe_sha256": "0" * 64}
        found = probe.outdated(older)
        self.assertIn("no raw tensor-core rates (fp16_acc, fp4_fp8 prompt activations)", found)
        self.assertIn("measured by another probe source", found)

    def test_probe_keeps_the_median_host_rates(self):
        from crit_eval.limits import probe
        samples = [{"device": "gpu", "bandwidth_gbs": 1, "host_threads": 12, "cpu_isa": "avx512",
                    "device_to_host_gbs": {"pinned": {"65536": d}},
                    "host_memory_gbs": {"read": r, "write": 20.0, "copy": 0.0},
                    "cpu_gflops": {"fp32": f, "fp32_one_thread": 200.0}}
                   for d, r, f in ((9.0, 40.0, 1000.0), (10.0, 48.0, 1100.0), (11.0, 47.0, 900.0))]
        combined = probe.combine(samples)
        self.assertEqual(combined["device_to_host_gbs"], {"pinned": {"65536": 10.0}})
        self.assertEqual(combined["host_memory_gbs"], {"read": 47.0, "write": 20.0})   # copy unmeasured: left out
        self.assertEqual(combined["cpu_gflops"], {"fp32": 1000.0, "fp32_one_thread": 200.0})
        self.assertEqual((combined["host_threads"], combined["cpu_isa"]), (12, "avx512"))
        older = probe.combine([{"device": "gpu", "bandwidth_gbs": 1}])
        self.assertEqual((older["device_to_host_gbs"], older["host_memory_gbs"], older["cpu_gflops"]), ({}, None, None))


THRESHOLDS = {"acceptance_ceiling_width": 8}


class GapTests(unittest.TestCase):
    def speed(self):
        return {"decode_score": 100.0, "cases": {
            "short": {"status": "measured", "prompt_tokens": 100, "output_tokens": 200, "decode_tps": 100.0,
                      "tokens_per_round": 2.0, "round_ms": 20.0, "ttft_ms": 50.0, "prefill_tps": 2000.0},
            "long": {"status": "measured", "prompt_tokens": 9900, "output_tokens": 200, "decode_tps": 100.0,
                     "tokens_per_round": 2.0, "round_ms": 20.0, "ttft_ms": 2000.0, "prefill_tps": 4950.0}}}

    def test_kv_bytes_raise_the_floor_at_long_context(self):
        info = {"draft_width": 3, "bytes_per_pass": 10e9, "draft_bytes_per_step": 1e9, "kv_bytes_per_token": 1e5}
        room = headroom.summarize(info, self.speed(), 16.0, 1000, THRESHOLDS, ceiling={"kv_bytes_per_token": 4e5})
        self.assertAlmostEqual(room["cases"]["short"]["pass_floor_ms"], (10e9 + 1e5 * 200) / 1e12 * 1000)
        self.assertAlmostEqual(room["cases"]["long"]["pass_floor_ms"], (10e9 + 1e5 * 10000) / 1e12 * 1000)
        self.assertEqual(room["kv_bytes_per_token"], 1e5)
        self.assertNotIn(headroom.KV_BYTES, room["missing"])

    def test_the_floor_takes_no_kv_count_but_the_engines(self):
        # The model's 16-bit K and V say nothing of the precision the engine stores: without the engine's count the
        # floor leaves the KV term out, still a floor, and names what it lacks.
        info = {"draft_width": 3, "bytes_per_pass": 10e9, "draft_bytes_per_step": 1e9}
        room = headroom.summarize(info, self.speed(), 16.0, 1000, THRESHOLDS, ceiling={"kv_bytes_per_token": 1e5})
        for case in ("short", "long"):
            self.assertAlmostEqual(room["cases"][case]["pass_floor_ms"], 10e9 / 1e12 * 1000)
        self.assertIsNone(room["kv_bytes_per_token"])
        self.assertEqual(room["missing"].count(headroom.KV_BYTES), 1)

    def test_a_plain_engine_has_one_token_per_pass_at_its_floor_as_its_decode_ceiling(self):
        speed = self.speed()
        speed["decode_score"] = 50.0
        for case in speed["cases"].values():
            case.update(decode_tps=50.0, tokens_per_round=1.0)
        room = headroom.summarize({"bytes_per_pass": 10e9, "kv_bytes_per_token": 1e5}, speed, 20.0, 1000, THRESHOLDS)
        # Pass floors with the KV read at each case's context (200 and 10,000 tokens): 10.02 and 11 ms.
        ceiling = (1000 / 10.02 * 1000 / 11.0) ** 0.5
        projection = room["projection"]
        self.assertEqual(projection["basis"], "one token per pass")
        self.assertAlmostEqual(projection["ceiling_score"], ceiling)
        self.assertAlmostEqual(projection["fraction_of_ceiling"], 50.0 / ceiling)
        self.assertIn(f"greedy decode score 50.0 is {50 / ceiling:.0%} of its ceiling {ceiling:.1f} "
                      "(one token per model pass at its bandwidth floor)", room["warnings"])
        # An engine that drafts without stating its width has no ceiling to derive; nor has one without bytes per pass.
        self.assertIsNone(headroom.summarize({"bytes_per_pass": 10e9, "speculative": True}, speed, 20.0, 1000,
                                             THRESHOLDS)["projection"])
        self.assertIsNone(headroom.summarize({}, speed, 20.0, 1000, THRESHOLDS)["projection"])

    def test_decode_gaps_project_single_terms_in_a_fixed_order(self):
        info = {"draft_width": 3, "bytes_per_pass": 10e9, "draft_bytes_per_step": 1e9}
        room = headroom.summarize(info, self.speed(), 16.0, 1000, THRESHOLDS)
        gaps = {gap["name"]: gap for gap in room["gaps"]}
        # Rounds of 20 ms: pass 16 -> 10 ms gives 14 ms rounds; drafts (20 - 16) / 3 -> 1 ms gives 19 ms rounds.
        # Without engine-measured parts the round beyond one pass is one term: draft steps and verify columns.
        self.assertAlmostEqual(gaps["model pass at its bandwidth floor"]["projected_gain"], 20 / 14 - 1)
        self.assertAlmostEqual(gaps["draft steps and verify columns at the draft floor"]["projected_gain"], 20 / 19 - 1)
        self.assertEqual([gap["name"] for gap in room["gaps"]],
                         ["model pass at its bandwidth floor", "draft steps and verify columns at the draft floor"])
        self.assertFalse(any({"polished_kpi", "below_noise"} & set(gap) for gap in room["gaps"]))
        self.assertIn("verify_ms and draft_ms from generate() (separates the draft steps from the verify pass)",
                      room["missing"])

    def test_engine_measured_parts_separate_draft_steps_from_the_verify_pass(self):
        info = {"draft_width": 3, "bytes_per_pass": 10e9, "draft_bytes_per_step": 1e9}
        speed = self.speed()
        for case in speed["cases"].values():
            # 20 ms rounds: an 18.5 ms verify pass (vs a 16 ms ordinary step) and three 0.5 ms draft steps.
            case["samples"] = [{"warmup": False, "rounds": 10, "verify_ms": 185.0, "draft_ms": 15.0, "accepted": [1] * 10}]
        room = headroom.summarize(info, speed, 16.0, 1000, THRESHOLDS)
        gaps = {gap["name"]: gap for gap in room["gaps"]}
        self.assertAlmostEqual(room["cases"]["short"]["verify_ms"], 18.5)
        self.assertAlmostEqual(room["cases"]["short"]["draft_step_ms"], 0.5)
        # Drafts at 0.5 ms are already below the 1.0 ms floor: no gap. Verify 18.5 -> 16 ms: 20 -> 17.5 ms rounds.
        self.assertNotIn("draft steps at their bandwidth floor", gaps)
        self.assertAlmostEqual(gaps["verify pass of 4 columns at the ordinary pass cost"]["projected_gain"], 20 / 17.5 - 1)
        self.assertNotIn("draft steps and verify columns at the draft floor", gaps)
        self.assertFalse(any("verify_ms" in m for m in room["missing"]))
        slow = headroom.summarize({**info, "draft_bytes_per_step": 0.25e9}, speed, 16.0, 1000, THRESHOLDS)
        gaps = {gap["name"]: gap for gap in slow["gaps"]}
        # Draft floor 0.25 ms: three steps 0.5 -> 0.25 ms take 0.75 ms off each 20 ms round.
        self.assertAlmostEqual(gaps["draft steps at their bandwidth floor"]["projected_gain"], 20 / 19.25 - 1)

    def test_a_block_drafters_round_is_charged_its_passes(self):
        info = {"draft_width": 3, "drafts_per_pass": 3, "bytes_per_pass": 10e9, "draft_bytes_per_step": 1e9}
        speed = self.speed()
        for case in speed["cases"].values():
            # 20 ms rounds: an 18.5 ms verify pass and one 1.5 ms draft pass that yields all three drafts.
            case["samples"] = [{"warmup": False, "rounds": 10, "verify_ms": 185.0, "draft_ms": 15.0, "accepted": [1] * 10}]
        room = headroom.summarize(info, speed, 16.0, 1000, THRESHOLDS)
        self.assertEqual(room["drafts_per_pass"], 3)
        self.assertAlmostEqual(room["cases"]["short"]["draft_step_ms"], 1.5)
        gaps = {gap["name"]: gap for gap in room["gaps"]}
        self.assertAlmostEqual(gaps["draft steps at their bandwidth floor"]["projected_gain"], 20 / 19.5 - 1)
        # Two drafts a round at a 10 ms pass and one 1 ms draft pass, not three.
        self.assertAlmostEqual(room["projection"]["speed_of_light_score"], 2 * 1000 / 11)
        self.assertNotIn("drafts_per_pass", headroom.summarize({**info, "drafts_per_pass": None}, speed, 16.0, 1000,
                                                               THRESHOLDS))

    def test_a_kernel_trace_splits_rounds_into_the_verify_pass_and_draft_steps(self):
        info = {"draft_width": 3, "bytes_per_pass": 10e9, "draft_bytes_per_step": 0.25e9, "speculative": True}
        room = headroom.summarize(info, self.speed(), 16.0, 1000, THRESHOLDS)
        self.assertIn("draft steps and verify columns at the draft floor", [g["name"] for g in room["gaps"]])
        result = {"engine": info, "headroom": room, "speed": self.speed(), "bandwidth_gbs": 1000}
        # Per case 10 rounds: 185 ms of GPU time outside draft kernels and 15 ms in them (3 drafts a round).
        trace = {"cases": {cid: {"rounds": 10, "decode": {"kernel_ms": 200.0, "terms": {"matmul": 185.0, "draft": 15.0}}}
                           for cid in ("short", "long")}}
        split = headroom.trace_decode_parts(result, trace)
        self.assertAlmostEqual(split["cases"]["short"]["verify_ms"], 18.5)
        self.assertAlmostEqual(split["cases"]["short"]["draft_step_ms"], 0.5)
        names = {g["name"]: g for g in split["gaps"]}
        self.assertAlmostEqual(names["draft steps at their bandwidth floor"]["projected_gain"], 20 / 19.25 - 1)
        self.assertTrue(names["verify pass of 4 columns at the ordinary pass cost"]["detail"].endswith(
            "(kernel trace, GPU time)"))
        # A trace without draft kernels, or without every case, splits nothing.
        self.assertIsNone(headroom.trace_decode_parts(result, {"cases": {"short": trace["cases"]["short"]}}))
        plain = {cid: {"rounds": 10, "decode": {"kernel_ms": 200.0, "terms": {"matmul": 200.0}}} for cid in ("short", "long")}
        self.assertIsNone(headroom.trace_decode_parts(result, {"cases": plain}))

    def test_acceptance_at_a_wider_probed_draft_extends_the_width_projection(self):
        info = {"draft_width": 3, "bytes_per_pass": 10e9, "draft_bytes_per_step": 1e9}
        speed = self.speed()
        for case in speed["cases"].values():
            case["samples"] = [{"warmup": False, "accepted": [3, 1] * 5}]
        narrow = headroom.summarize(info, speed, 16.0, 1000, THRESHOLDS)
        # At width 6, drafts 4 and 5 are accepted in half the rounds, 6 in none.
        speed["wider_draft"] = {"width": 6, "cases": {cid: {"accepted": [5, 1] * 5} for cid in speed["cases"]}}
        wide = headroom.summarize(info, speed, 16.0, 1000, THRESHOLDS)
        curve = wide["cases"]["short"]["tokens_by_width"]
        self.assertEqual(curve[:4], narrow["cases"]["short"]["tokens_by_width"])
        self.assertEqual(curve[4:], [curve[3] + 0.5, curve[3] + 1.0, curve[3] + 1.0])
        self.assertEqual((wide["projection"]["probed_width"], wide["cases"]["short"]["probed_width"]), (6, 6))
        self.assertFalse(any(m.startswith("acceptance beyond draft width 3") for m in wide["missing"]))

    def test_prefill_score_against_its_compute_ceiling(self):
        model = {"matmul_flops_per_token": {"bf16": 1e10}, "attention_flops_per_pair": 0, "recurrent_flops_per_token": 0}
        room = headroom.summarize({}, self.speed(), None, None, THRESHOLDS, ceiling=model, tflops={"bf16": 100},
                                  prefill_cases=["long"])
        prefill = room["prefill"]
        # 9,900 tokens x 1e10 FLOPs at 100 TFLOPS: 990 ms against 2,000 ms measured.
        self.assertAlmostEqual(prefill["cases"]["long"]["floor"]["total_ms"], 990.0)
        self.assertAlmostEqual(prefill["fraction_of_ceiling"], 990 / 2000)
        self.assertNotIn("polished", prefill)
        gap = next(gap for gap in room["gaps"] if gap["kpi"] == "prefill")
        self.assertAlmostEqual(gap["projected_gain"], 2000 / 990 - 1)
        self.assertIsNone(room["ttft"]["fraction_of_floor"])  # no bandwidth for the memory floor
        unmeasured = headroom.summarize({}, self.speed(), None, None, THRESHOLDS, ceiling=model, prefill_cases=["long"])
        self.assertIsNone(unmeasured["prefill"]["fraction_of_ceiling"])
        self.assertIn("device GEMM rates (--device)", unmeasured["missing"])


    def test_ttft_score_against_its_floor_over_every_case(self):
        model = {"matmul_flops_per_token": {"bf16": 1e10}, "attention_flops_per_pair": 0, "recurrent_flops_per_token": 0,
                 "weight_bytes": 20e9, "kv_bytes_per_token": 0}
        room = headroom.summarize({}, self.speed(), None, 1000, THRESHOLDS, ceiling=model, tflops={"bf16": 100})
        ttft = room["ttft"]
        # Floors: short is memory bound at 20 ms, long compute bound at 990 ms; measured 50 and 2,000 ms.
        self.assertAlmostEqual(ttft["cases"]["short"]["floor"]["total_ms"], 20.0)
        self.assertAlmostEqual(ttft["score_ms"], (50 * 2000) ** 0.5)
        self.assertAlmostEqual(ttft["floor_ms"], (20 * 990) ** 0.5)
        self.assertAlmostEqual(ttft["fraction_of_floor"], ((20 * 990) / (50 * 2000)) ** 0.5)
        gap = next(gap for gap in room["gaps"] if gap["kpi"] == "ttft")
        self.assertAlmostEqual(gap["projected_gain"], 1 / ttft["fraction_of_floor"] - 1)
        self.assertIn("short 50 ms vs 20 ms (memory bound)", gap["detail"])


class ActivationCeilingTests(unittest.TestCase):
    # 1e9 NVFP4 and 1e9 FP8 FLOPs per token; rates where FP16 accumulation doubles BF16 and NVFP4 doubles FP8.
    CEILING = {"matmul_flops_per_token": {"nvfp4": 1e9, "fp8": 1e9}, "attention_flops_per_pair": 0,
               "recurrent_flops_per_token": 0, "weight_bytes": 1e6, "kv_bytes_per_token": 0}
    RATES = {"bf16": 100.0, "fp16_acc": 200.0, "fp8": 400.0, "nvfp4": 800.0}
    SOURCES = {"bf16": "raw MMA", "fp16_acc": "raw MMA", "fp8": "cuBLASLt GEMM", "nvfp4": "raw MMA"}

    def result(self, declared=None, passed=None, label="new", model="m"):
        speed = speed_part({cid: {"prompt_tokens": n, "ttft_ms": ms, "prefill_tps": n / ms * 1000,
                                  "output_tokens": 10, "decode_tps": 100.0}
                            for cid, n, ms in (("short", 100, 20.0), ("long", 10000, 2000.0))})
        scores = {"kld_mean": 0.01, "kld_p99": 0.1, "ppl_ratio": 1.01, "top1_agreement": 0.99, "failures": []}
        quality = None if passed is None else {"status": "scored", "passed": passed, "sets": {
            "long-4096/prompt": {**scores, "passed": passed}, "long-4096/served": {**scores, "passed": True}}}
        return {"protocol": CURRENT_PROTOCOL, "model_sha256": model, "label": label, "ceiling": self.CEILING, "bandwidth_gbs": 1000.0, "speed": speed,
                "engine": {"prompt_activations": declared}, "quality": quality,
                "headroom": {"gaps": [], "missing": []}, "requirements": {"quality_mode": "preserve"}}

    @staticmethod
    def priced(result, evidence=()):
        """`result` with the headroom a run records: prefill and time to first token priced at its device's rates, with
        the ceilings by prompt activation judged by its quality and `evidence`'s (headroom.price_prompts)."""
        rates, sources = ceiling.best_rates(result["device"])
        return {**result, "headroom": headroom.price_prompts(result, rates, sources, ["long"], list(evidence))}

    def test_activations_are_declared_per_format_or_as_shares(self):
        formats = ["fp8", "nvfp4"]
        self.assertEqual(ceiling.activation_shares("fp16_acc", formats),
                         {"fp8": {"fp16_acc": 1.0}, "nvfp4": {"fp16_acc": 1.0}})
        self.assertEqual(ceiling.activation_shares({"nvfp4": {"fp16_acc": 3, "bf16": 1}}, formats),
                         {"fp8": {"stored": 1.0}, "nvfp4": {"fp16_acc": 0.75, "bf16": 0.25}})
        for wrong in ({"nvfp4": "int4"}, {"bf16": "fp8"}, None, 7, {"nvfp4": {"bf16": 0}}):
            self.assertIsNone(ceiling.activation_shares(wrong, formats))
        # FP4 weights with FP8 activations take the better of kind::f8f6f4 and a widening to FP8.
        self.assertEqual(ceiling.matmul_rate({"fp8": 400.0, "fp4_fp8": 300.0}, "nvfp4", "fp8"), (400.0, "fp8"))
        self.assertEqual(ceiling.matmul_rate({"fp8": 400.0}, "nvfp4", "fp16_acc"), (None, ("fp16_acc",)))
        # A row as the sum of two in the stored format multiplies every weight twice.
        self.assertEqual(ceiling.matmul_rate({"nvfp4": 800.0}, "nvfp4", "pair"), (400.0, "nvfp4"))
        floor, missing = ceiling.prefill_floor_ms(self.CEILING, self.RATES, 1000,
                                                  {"fp8": {"fp8": 1.0}, "nvfp4": {"fp16_acc": 0.75, "bf16": 0.25}})
        self.assertEqual(missing, [])
        nvfp4 = 1000 * 1e9 * (0.75 / 200e12 + 0.25 / 100e12) * 1000
        self.assertAlmostEqual(floor["matmul_by_format"]["nvfp4"], nvfp4)
        self.assertAlmostEqual(floor["matmul_ms"], nvfp4 + 1000 * 1e9 / 400e12 * 1000)

    def test_ceilings_by_activation_format_and_the_reachable_one_quality_shows(self):
        rates, sources = self.RATES, self.SOURCES
        # The baseline served stored activations (W4A4, W8A8) and failed on its prompt path; this result declares
        # FP16 accumulation for the NVFP4 matrices and FP8 for the FP8 ones, and passes.
        baseline = self.result("stored", passed=False, label="old")
        found = headroom.activation_ceilings(self.result({"nvfp4": "fp16_acc", "fp8": "fp8"}, passed=True), rates, sources,
                                             ["long"], [baseline])
        modes = found["modes"]
        self.assertEqual(list(modes), ["bf16", "fp16_acc", "fp8", "stored", "pair"])
        # 10,000 tokens x (1e9 / rate(fp8) + 1e9 / rate(nvfp4)).
        for name, fp8, nvfp4 in (("bf16", 100, 100), ("fp16_acc", 200, 200), ("fp8", 400, 400), ("stored", 400, 800),
                                 ("pair", 200, 400)):
            ms = 10000 * 1e9 * (1 / (fp8 * 1e12) + 1 / (nvfp4 * 1e12)) * 1000
            self.assertAlmostEqual(modes[name]["ceiling_score"], 10000 / ms * 1000)
        self.assertEqual(modes["stored"]["rates"]["nvfp4"], {"tflops": 800.0, "rate": "nvfp4", "source": "raw MMA"})
        self.assertEqual(modes["stored"]["state"], "fails")
        self.assertEqual(modes["stored"]["evidence"], ["quality failed on long-4096/prompt (old)"])
        self.assertIsNone(modes["fp16_acc"]["state"])   # not judged as a whole: the declaration mixes two formats
        own = found["declared"]
        self.assertEqual((own["state"], own["label"]), ("passes", "fp8 fp8, nvfp4 fp16_acc"))
        self.assertAlmostEqual(own["ceiling_score"], 10000 / (10000 * 1e9 * (1 / 400e12 + 1 / 200e12) * 1000) * 1000)
        self.assertEqual(found["reachable"]["name"], "declared")
        self.assertEqual(found["missing"], [])
        # A uniform declaration that passes shows that activation passing; one that fails rules it out.
        uniform = headroom.activation_ceilings(self.result("fp16_acc", passed=True), rates, sources, ["long"])
        self.assertEqual(uniform["modes"]["fp16_acc"]["state"], "passes")
        self.assertEqual(uniform["reachable"]["name"], "fp16_acc")
        failing = headroom.activation_ceilings(self.result("bf16", passed=False), rates, sources, ["long"])
        self.assertEqual(failing["modes"]["bf16"]["state"], "fails")
        self.assertIsNone(failing["reachable"])
        # Another model's results are no evidence; an engine that declares nothing has no reachable ceiling.
        other = headroom.activation_ceilings(self.result(), rates, sources, ["long"], [self.result("stored", False, model="x")])
        self.assertIsNone(other["modes"]["stored"]["state"])
        self.assertIn("prompt_activations from the adapter", other["missing"][0])
        self.assertIsNone(headroom.activation_ceilings({**self.result(), "ceiling": {"matmul_flops_per_token": {}}},
                                                       rates, sources, ["long"]))

    def test_the_speed_mode_prices_16_bit_matrices_in_fp8(self):
        # A model with 16-bit matrices beside its quantized ones: each ceiling again with those at the FP8 rate (+w8),
        # which the speed mode admits and preserve does not; a 16-bit model gets the one stored+w8 ceiling.
        rates, sources = self.RATES, self.SOURCES
        mixed = {**self.CEILING, "matmul_flops_per_token": {"nvfp4": 1e9, "fp8": 1e9, "bf16": 1e9}}
        result = {**self.result(), "ceiling": mixed}
        found = headroom.activation_ceilings(result, rates, sources, ["long"])
        self.assertEqual(list(found["modes"]), ["bf16", "fp16_acc", "fp8", "stored", "pair", "bf16+w8",
                                                "fp16_acc+w8", "fp8+w8", "stored+w8", "pair+w8"])
        self.assertTrue(found["dense"])
        ms = lambda *tflops: 10000 * 1e9 * sum(1 / (t * 1e12) for t in tflops) * 1000  # noqa: E731
        self.assertAlmostEqual(found["modes"]["stored"]["ceiling_score"], 10000 / ms(400, 800, 100) * 1000)
        self.assertAlmostEqual(found["modes"]["stored+w8"]["ceiling_score"], 10000 / ms(400, 800, 400) * 1000)
        self.assertEqual(found["modes"]["stored+w8"]["rates"]["bf16"]["rate"], "fp8")
        self.assertEqual(found["modes"]["stored"]["rates"].get("bf16"), None)   # the quantized matrices' rows alone
        room = {**result, "headroom": {"activations": found}}
        speed = headroom.mode_limits({**room, "requirements": {"quality_mode": "speed"}})
        self.assertEqual(speed["activations"], "stored (16-bit matrices in FP8, W8A8)")
        self.assertAlmostEqual(speed["prefill"], found["modes"]["stored+w8"]["ceiling_score"])
        self.assertEqual(headroom.mode_limits({**room, "requirements": {"quality_mode": "preserve"}})["activations"],
                         "fp16_acc")   # preserve's as before: 16-bit activations, the 16-bit matrices as stored
        dense = {**self.result(), "ceiling": {**self.CEILING, "matmul_flops_per_token": {"bf16": 1e9}}}
        found = headroom.activation_ceilings(dense, rates, sources, ["long"])
        self.assertEqual((list(found["modes"]), found["formats"], found["missing"]), (["stored+w8"], [], []))
        self.assertAlmostEqual(found["modes"]["stored+w8"]["ceiling_score"], 10000 / ms(400) * 1000)
        limits = headroom.mode_limits({**dense, "headroom": {"activations": found},
                                       "requirements": {"quality_mode": "speed"}})
        self.assertAlmostEqual(limits["prefill"], 10000 / ms(400) * 1000)
        self.assertIsNone(headroom.mode_limits({**dense, "headroom": {"activations": found},
                                                "requirements": {"quality_mode": "preserve"}}))

    def test_a_speed_pass_that_reads_16_bit_weights_has_a_decode_gap(self):
        cases = {"a": {"round_ms": 10.0, "decode_tps": 100.0, "step_ms": 8.0},
                 "b": {"round_ms": 20.0, "decode_tps": 50.0, "step_ms": 8.0}}
        score = (100.0 * 50.0) ** 0.5
        gap, = headroom.speed_weights_gap(cases, score, 2e9, 1.5e9)
        # Each round's pass at 1.5 / 2 of its time: 10 - 2 and 20 - 2 ms.
        self.assertAlmostEqual(gap["case_speedup"]["a"], 10 / 8)
        self.assertAlmostEqual(gap["case_speedup"]["b"], 20 / 18)
        self.assertAlmostEqual(gap["projected_gain"], (10 / 8 * 20 / 18) ** 0.5 - 1)
        self.assertEqual(gap["kpi"], "decode")
        self.assertEqual(headroom.speed_weights_gap(cases, score, 1.51e9, 1.5e9), [])   # within 1%: in 8 bits
        self.assertEqual(headroom.speed_weights_gap(cases, score, 2e9, None), [])      # not quality mode speed

    def test_quality_evidence_counts_only_in_the_mode_it_was_judged_in(self):
        rates, sources = self.RATES, self.SOURCES
        speed = {**self.result("stored", passed=True, label="speed"), "requirements": {"quality_mode": "speed"}}
        # A pass under the speed mode's budget shows nothing for preserve's.
        found = headroom.activation_ceilings(self.result(), rates, sources, ["long"], [speed])
        self.assertIsNone(found["modes"]["stored"]["state"])
        mine = {**self.result(), "requirements": {"quality_mode": "speed"}}
        found = headroom.activation_ceilings(mine, rates, sources, ["long"], [speed])
        self.assertEqual(found["modes"]["stored"]["state"], "passes")

    def test_the_reachable_ceiling_is_a_prefill_gap_and_status_states_the_evidence(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        result = {**MEASURED, **self.result({"nvfp4": "fp16_acc", "fp8": "fp8"}, passed=True)}
        result["device"] = {"tflops": {"bf16": 50.0, "fp8": 400.0}, "mma_tflops": {"bf16": 100.0, "fp16_acc": 200.0,
                                                                                    "nvfp4": 800.0}}
        older = {**MEASURED, **self.result("stored", passed=False, label="old")}
        # The run priced the ceilings by activation from its device, the baseline's quality among their evidence.
        result = self.priced(result, [older])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(result))
            baseline = Path(directory) / "baseline.json"
            baseline.write_text(json.dumps(older))
            current = status.status_of(path, {**protocol, "speed": {**protocol["speed"], "prefill_cases": ["long"]}},
                                       baseline)
        names = [gap["name"] for gap in current["gaps"]]
        self.assertEqual(names[:2], ["prefill at its compute ceiling",
                                     "prefill at its reachable ceiling (prompt activations fp8 fp8, nvfp4 fp16_acc)"])
        reach = current["kpis"]["prefill"]["activations"]["reachable"]
        self.assertAlmostEqual(current["gaps"][1]["projected_gain"], reach["ceiling_score"] / 5000 - 1)
        text = status.render(current)
        self.assertIn("prefill by prompt activations of the fp8 and nvfp4 matrices: ceilings bf16", text)
        self.assertIn("ruled out by quality: stored (quality failed on long-4096/prompt (old))", text)
        self.assertIn(f"reachable limit {reach['ceiling_score']:,.0f} tok/s (prompt activations fp8 fp8, nvfp4 fp16_acc)",
                      text)
        self.assertIn("rates bf16 100, fp16_acc 200, fp8 400, nvfp4 800 TFLOPS", text)
        # FP8 for every quantized matrix would be faster than the reachable limit, and nothing judged it yet.
        fp8 = current["kpis"]["prefill"]["activations"]["modes"]["fp8"]["ceiling_score"]
        self.assertIn(f"not judged by quality: fp8 {fp8:,.0f} tok/s (no result of this model", text)
        self.assertNotIn("bf16", text.split("not judged by quality:")[1].splitlines()[0])   # slower than the limit

    def test_status_prices_an_older_result_with_its_data_and_a_newer_probe(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        protocol = {**protocol, "speed": {**protocol["speed"], "prefill_cases": ["long"]}}
        older = {**MEASURED, **self.result(), "device": {"tflops": {"bf16": 50.0, "fp8": 100.0, "nvfp4": 200.0}}}
        older.pop("ceiling")
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data"
            data.mkdir()
            (data / "prepared.json").write_text(json.dumps({"model": {"sha256": "m"}, "ceiling": self.CEILING}))
            path, device = Path(directory) / "result.json", Path(directory) / "device.json"
            path.write_text(json.dumps(older))
            device.write_text(json.dumps({"tflops": {"bf16": 50.0, "fp8": 100.0, "nvfp4": 200.0},
                                          "mma_tflops": {"bf16": 100.0, "fp8": 400.0, "nvfp4": 800.0}}))
            # Without the arithmetic there is nothing to price; with the data, its own device's rates; then the probe's.
            self.assertIsNone(status.status_of(path, protocol)["kpis"]["prefill"]["activations"])
            own = status.status_of(path, protocol, data=data)["kpis"]["prefill"]
            probed = status.status_of(path, protocol, device_path=device, data=data)["kpis"]["prefill"]
            other = Path(directory) / "other"
            other.mkdir()
            (other / "prepared.json").write_text(json.dumps({"model": {"sha256": "x"}, "ceiling": self.CEILING}))
            with self.assertRaisesRegex(SystemExit, "another model"):
                status.status_of(path, protocol, data=other)
        stored = lambda fp8, nvfp4: 10000 / (10000 * 1e9 * (1 / fp8 + 1 / nvfp4) * 1000) * 1000   # noqa: E731
        self.assertAlmostEqual(own["stored_ceiling"], stored(100e12, 200e12))
        self.assertAlmostEqual(probed["stored_ceiling"], stored(400e12, 800e12))
        self.assertAlmostEqual(probed["activations"]["modes"]["stored"]["ceiling_score"], probed["stored_ceiling"])

    def test_each_quality_mode_prices_prefill_at_its_own_arithmetic(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        protocol = {**protocol, "speed": {**protocol["speed"], "prefill_cases": ["long"]}}
        floor = lambda fp8, nvfp4: 10000 / (10000 * 1e9 * (1 / fp8 + 1 / nvfp4) * 1000) * 1000   # noqa: E731
        found = {}
        for mode in ("preserve", "speed"):
            result = {**MEASURED, **self.result("fp16_acc", passed=True), "device": {"mma_tflops": self.RATES}}
            result["requirements"] = {"quality_mode": mode}
            result = self.priced(result)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "result.json"
                path.write_text(json.dumps(result))
                found[mode] = status.status_of(path, protocol)
        # preserve: the fastest 16-bit prompt activations (FP16 accumulation at 200 TFLOPS for both formats); the
        # stored format (W8A8 at 400, W4A4 at 800) stays beside it as the trade.
        prefill = found["preserve"]["kpis"]["prefill"]
        self.assertEqual((prefill["quality_mode"], prefill["ceiling_activations"]), ("preserve", "fp16_acc"))
        self.assertAlmostEqual(prefill["ceiling"], floor(200e12, 200e12))
        self.assertAlmostEqual(prefill["stored_ceiling"], floor(400e12, 800e12))
        self.assertAlmostEqual(prefill["fraction_of_ceiling"], 5000 / floor(200e12, 200e12))
        goal = next(g for g in found["preserve"]["goals"] if g["kpi"] == "prefill")
        self.assertAlmostEqual(goal["limit"], floor(200e12, 200e12))
        text = status.render(found["preserve"])
        self.assertIn(f"of its compute ceiling {floor(200e12, 200e12):,.0f} at fp16_acc prompt activations (quality "
                      "mode preserve; the stored format's", text)
        self.assertIn("would price its limits at the stored format's prompt activations: prefill "
                      + f"{floor(400e12, 800e12):,.0f} tok/s", text)
        # speed: the fastest arithmetic it admits, here the stored format (W8A8, W4A4).
        prefill = found["speed"]["kpis"]["prefill"]
        self.assertEqual(prefill["ceiling_activations"], "stored")
        self.assertAlmostEqual(prefill["ceiling"], floor(400e12, 800e12))
        self.assertIn("quality mode speed: drift from the checkpoint's exact scores judged "
                      "by the mode's own budget", status.render(found["speed"]))
        self.assertIn("limits at its stored format", status.render(found["speed"]))
        # A result that states no quality mode, or one no longer named, is refused: every result states its mode.
        for requirements in ({}, {"quality_mode": "as_quantized"}):
            with self.assertRaisesRegex(ValueError, "a result states the quality mode it was judged in, preserve or speed"):
                headroom.quality_mode({"requirements": requirements})

    def test_the_speed_mode_prices_prefill_at_the_fastest_arithmetic_it_admits(self):
        # A device without 4-bit tensor cores (no nvfp4 rate): the stored format cannot be priced, and the mode for
        # speed is priced at FP8 prompt activations, which it admits on the 4-bit matrices too; preserve stays at its
        # 16-bit ones. Neither depends on the format being the checkpoint's: the mode is what drift may buy speed.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        protocol = {**protocol, "speed": {**protocol["speed"], "prefill_cases": ["long"]}}
        floor = lambda fp8, nvfp4: 10000 / (10000 * 1e9 * (1 / fp8 + 1 / nvfp4) * 1000) * 1000   # noqa: E731
        rates = {"bf16": 100.0, "fp16_acc": 200.0, "fp8": 400.0}
        found = {}
        for mode in ("preserve", "speed"):
            result = {**MEASURED, **self.result("fp16_acc", passed=True), "device": {"mma_tflops": rates}}
            result["requirements"] = {"quality_mode": mode}
            result = self.priced(result)   # the run priced its ceilings by activation from its device
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "result.json"
                path.write_text(json.dumps(result))
                found[mode] = status.status_of(path, protocol)["kpis"]["prefill"]
        self.assertEqual(found["preserve"]["ceiling_activations"], "fp16_acc")
        self.assertAlmostEqual(found["preserve"]["ceiling"], floor(200e12, 200e12))
        self.assertEqual(found["speed"]["ceiling_activations"], "fp8")
        self.assertAlmostEqual(found["speed"]["ceiling"], floor(400e12, 400e12))
        self.assertGreater(found["speed"]["ceiling"], found["preserve"]["ceiling"])
        # With the stored format priced and the fastest, speed keeps its limits (headroom.mode_limits).
        room = {"activations": {"formats": ["fp8", "nvfp4"], "modes": {
            "fp8": {"ceiling_score": 2.0}, "stored": {"ceiling_score": 3.0}, "fp16_acc": {"ceiling_score": 1.0}}}}
        self.assertIsNone(headroom.mode_limits({"requirements": {"quality_mode": "speed"}, "headroom": room}))
        self.assertEqual(headroom.mode_limits({"requirements": {"quality_mode": "preserve"}, "headroom": room})
                         ["activations"], "fp16_acc")

    def test_a_device_without_4_bit_tensor_cores_prices_the_speed_mode_at_fp8(self):
        # A real probe of a device with FP8 but no FP4 matrix units (compute capability 8.9): its NVFP4 rate is widened
        # to BF16 (ceiling.best_rates), so the stored format (W8A8 at 400, W4A16 at 100 TFLOPS) prices below
        # preserve's FP16 accumulation (200 for both). Speed takes FP8 prompt activations instead: above
        # preserve, as every arithmetic preserve admits is one speed admits.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        protocol = {**protocol, "speed": {**protocol["speed"], "prefill_cases": ["long"]}}
        floor = lambda fp8, nvfp4: 10000 / (10000 * 1e9 * (1 / fp8 + 1 / nvfp4) * 1000) * 1000   # noqa: E731
        device = {"compute_capability": "8.9", "mma_tflops": {"bf16": 100.0, "fp16_acc": 200.0, "fp8": 400.0}}
        self.assertEqual(ceiling.best_rates(device)[0]["nvfp4"], 100.0)
        found = {}
        for mode in ("preserve", "speed"):
            result = {**MEASURED, **self.result("fp16_acc", passed=True), "device": device}
            result["requirements"] = {"quality_mode": mode}
            result = self.priced(result)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "result.json"
                path.write_text(json.dumps(result))
                found[mode] = status.status_of(path, protocol)
        prefill = {mode: found[mode]["kpis"]["prefill"] for mode in found}
        self.assertAlmostEqual(prefill["preserve"]["stored_ceiling"], floor(400e12, 100e12))
        self.assertAlmostEqual(prefill["preserve"]["ceiling"], floor(200e12, 200e12))
        self.assertEqual(prefill["speed"]["ceiling_activations"], "fp8")
        self.assertAlmostEqual(prefill["speed"]["ceiling"], floor(400e12, 400e12))
        # preserve's trade line names what speed would price, not the slower stored format.
        self.assertIn(f"would price its limits at fp8 prompt activations: prefill {floor(400e12, 400e12):,.0f} tok/s",
                      status.render(found["preserve"]))


class PrefillTermTests(unittest.TestCase):
    def trace(self, terms, first=1000.0, busy=990.0):
        return {"engine": {"name": "toy"}, "prefill_request": "one output token on a fresh prompt",
                "cases": {"long": {"prefill": {"terms": terms, "first_token_ms": first, "gpu_before_first_ms": busy,
                                               "classified_ms": {"rules": busy, "names": 0.0}}},
                          "gone": {"prefill": {"terms": {"other": 1.0}}}}}

    def test_a_kernel_trace_joins_the_prefill_floor_term_by_term(self):
        base = ActivationCeilingTests()
        result = base.result({"nvfp4": "fp16_acc"}, passed=True)
        rates = base.RATES
        # 10,000 tokens: floors nvfp4 12.5 ms at 800 TFLOPS (25 at fp16_acc), fp8 25 ms at 400; no attention/recurrence.
        trace = self.trace({"matmul:nvfp4": 600.0, "matmul:fp8": 300.0, "matmul": 10.0, "other": 80.0})
        found = headroom.prefill_terms(result, trace, rates, ["long"])
        terms = found["cases"]["long"]["terms"]
        self.assertEqual(list(found["cases"]), ["long"])   # a traced case the result did not measure is left out
        self.assertAlmostEqual(terms["matmul:nvfp4"]["floor_ms"], 12.5)
        self.assertAlmostEqual(terms["matmul:nvfp4"]["floor_own_ms"], 50.0)   # 10,000 x 1e9 at 200 TFLOPS
        self.assertNotIn("floor_own_ms", terms["matmul:unknown"])
        self.assertEqual(terms["matmul:unknown"], {"measured_ms": 10.0, "floor_ms": 0.0})
        self.assertEqual(terms["host"], {"measured_ms": 10.0, "floor_ms": 0.0})
        gaps = {gap["term"]: gap for gap in found["gaps"]}
        # Each term at its floor, all else as traced: 1,000 ms -> 1,000 - (600 - 12.5) ms for the NVFP4 matmul.
        self.assertAlmostEqual(gaps["matmul:nvfp4"]["projected_gain"], 1000 / (1000 - 587.5) - 1)
        self.assertAlmostEqual(gaps["other"]["projected_gain"], 1000 / 920 - 1)
        self.assertEqual(gaps["host"]["name"], "prefill the host's share of the first token at zero")
        self.assertNotIn("attention", gaps)   # at its floor already: no gap
        # The NVFP4 matmul also at the rate of the engine's own activations (FP16 accumulation): 50 ms, not 12.5.
        own = gaps["matmul:nvfp4@own"]
        self.assertAlmostEqual(own["projected_gain"], 1000 / (1000 - 550) - 1)
        self.assertEqual(own["name"], "prefill matmul:nvfp4 at the rate of its own prompt activations "
                                      "(fp8 stored, nvfp4 fp16_acc)")
        self.assertNotIn("matmul:fp8@own", gaps)   # its own activations are the stored ones: the same floor
        self.assertAlmostEqual(terms["matmul:nvfp4"]["achieved_tflops"], 10000 * 1e9 / 0.6 / 1e12)
        self.assertEqual(found["untraced"], [])
        # Without a format of any matmul kernel, matmul is one term against the whole matmul floor, and at the
        # engine's own activations against theirs.
        whole = headroom.prefill_terms(result, self.trace({"matmul": 900.0}), rates, ["long"])["cases"]["long"]["terms"]
        self.assertAlmostEqual(whole["matmul"]["floor_ms"], 37.5)
        self.assertAlmostEqual(whole["matmul"]["floor_own_ms"], 75.0)
        self.assertAlmostEqual(whole["matmul"]["achieved_tflops"], 10000 * 2e9 / 0.9 / 1e12)
        # A trace that recorded copies: the time the device only copied is the link's, not the host's.
        copied = self.trace({"matmul:nvfp4": 300.0, "other": 80.0}, busy=380.0)
        copied["cases"]["long"]["prefill"]["link_before_first_ms"] = 500.0
        linked = headroom.prefill_terms(result, copied, rates, ["long"])["cases"]["long"]["terms"]
        self.assertEqual(linked["link"], {"measured_ms": 500.0, "floor_ms": 0.0})
        self.assertEqual(linked["host"], {"measured_ms": 120.0, "floor_ms": 0.0})
        self.assertEqual(status._traced_first_token({"prefill_terms": {"cases": {"long": {
            "trace_ms": 1000.0, "terms": linked}}}}, "long"),
            {"trace_first_token_ms": 1000.0, "trace_gpu_ms": 380.0, "trace_host_ms": 120.0, "trace_link_ms": 500.0})
        # A trace without every prefill-scored case states no gap per term and names the ones it lacks.
        partial = headroom.prefill_terms(result, trace, rates, ["long", "longer"])
        self.assertEqual((partial["gaps"], partial["untraced"]), ([], ["longer"]))
        # A matmul under its floor is a classing fault, not a kernel faster than the device.
        fast = headroom.prefill_terms(result, self.trace({"matmul": 10.0, "other": 890.0}), rates, ["long"])
        self.assertIn("below its floor: its kernels are classed under other terms",
                      status._term_rate(fast["cases"]["long"]["terms"]["matmul"]))
        self.assertEqual(status._term_rate(whole["matmul"]),
                         " (75.0 at its own prompt activations, 8% of that rate; 22 TFLOPS achieved)")
        self.assertIsNone(headroom.prefill_terms({**result, "ceiling": None}, trace, rates, ["long"]))

    def test_status_shows_the_traced_terms_and_their_gaps_after_the_prefills(self):
        base = ActivationCeilingTests()
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        protocol = {**protocol, "speed": {**protocol["speed"], "prefill_cases": ["long"]}}
        result = {**MEASURED, **base.result(), "device": {"mma_tflops": base.RATES}}
        result["headroom"]["gaps"] = [{"kpi": "decode", "name": "d", "projected_gain": 0.1},
                                      {"kpi": "ttft", "name": "t", "projected_gain": 0.1}]
        # The engine reports its own prefill and first token (an adapter's generate, crit serve's telemetry).
        result["speed"]["cases"]["long"]["samples"] = [{"warmup": False, "prefill_ms": 900.0, "first_token_ms": 950.0}]
        result = base.priced(result)   # the prompt gaps the run priced, after its decode gaps
        with tempfile.TemporaryDirectory() as directory:
            path, kernels = Path(directory) / "result.json", Path(directory) / "kernels.json"
            path.write_text(json.dumps(result))
            trace = self.trace({"matmul:nvfp4": 600.0, "matmul:fp8": 300.0})
            trace["cases"]["long"]["prefill"]["unclassed"] = [{"kernel": "ns::mystery_kernel<1>", "ms": 40.0}]
            kernels.write_text(json.dumps(trace))
            current = status.status_of(path, protocol, kernels_path=kernels)
            bare = Path(directory) / "bare.json"
            bare.write_text(json.dumps({**result, "ceiling": None}))
            with self.assertRaisesRegex(SystemExit, "no model arithmetic"):
                status.status_of(bare, protocol, kernels_path=kernels)
        names = [gap["name"] for gap in current["gaps"]]
        self.assertEqual(names[0], "d")
        self.assertEqual(names[1:4], ["prefill at its compute ceiling", "prefill matmul:nvfp4 at its floor",
                                      "prefill matmul:fp8 at its floor"])
        self.assertEqual(names[-1], "time to first token at its floor")
        text = status.render(current)
        self.assertIn("prefill by term (kernel trace of toy, prefill as one output token on a fresh prompt", text)
        self.assertIn("long (10,000 tokens, 1,000.0 ms): matmul:nvfp4 600.0 vs 12.5 (17 TFLOPS achieved), "
                      "matmul:fp8 300.0 vs 25.0 (33 TFLOPS achieved)", text)
        self.assertIn("other by name: ns::mystery_kernel<1> 40.0 ms (class them with kernel_work rules)", text)
        self.assertEqual(current["kpis"]["ttft"]["cases"]["long"]["outside_engine_ms"], 1050.0)
        self.assertIn("ttft by part: long 2,000 ms: engine 950.0 ms (prefill 900.0) + outside the engine 1,050.0 ms; "
                      "traced fresh first token 1,000.0 ms = GPU 990.0 + host 10.0", text)
        self.assertNotIn("short", text.split("ttft by part:")[1].splitlines()[0])   # nothing reported for it


class HeldoutTests(unittest.TestCase):
    """Held-out prompts and the generality gate: suite gains must show on prompts nobody tuned for."""

    @staticmethod
    def result(suite, heldout, prompts=None):
        prompts = prompts or {"zh": heldout, "de": heldout}
        return {**MEASURED, "model_sha256": "m", "suite_sha256": "s", "label": "x",
                "speed": {"decode_score": suite, "decode_text": {"source": "pinned", "sha256": "t"}, "cases": {}},
                # Held-out prompts decode sampled: the suite they are set beside is the sampled one.
                "sampled_speed": {"status": "measured", "decode_score": suite, "sampling": {"temperature": 1.0},
                                  "cases": {}},
                "heldout": {"status": "measured", "decode_score": heldout,
                            "prompts": {pid: {"status": "measured", "language": pid, "decode_tps": tps,
                                              "tokens_per_round": 2.0} for pid, tps in prompts.items()}}}

    def gate(self, result, baseline):
        protocol = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))
        return next(g for g in status.build(result, protocol, baseline)["gates"] if g["name"] == "generality")

    def test_held_out_prompts_are_prepared_from_the_suite(self):
        held = json.loads((ROOT / "crit_eval/suite/heldout.json").read_text(encoding="utf-8"))
        protocol = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))
        speed = json.loads((ROOT / "crit_eval/suite/speed.json").read_text(encoding="utf-8"))
        texts = {m.get("content") for case in speed["cases"] for m in case["messages"]}
        self.assertGreaterEqual(len({p["language"] for p in held["prompts"]}), 8)
        self.assertFalse(texts & {p["content"] for p in held["prompts"]})
        self.assertIn("heldout", protocol)
        # 64 tokens once: their acceptance gives the score the gate judges.
        self.assertEqual((protocol["heldout"]["output_tokens"], protocol["heldout"]["repetitions"]), (64, 1))

    def test_mock_engine_decodes_the_held_out_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            prepared = fixture(data)
            prepared["heldout"] = [{"id": "zh", "language": "Chinese", "kind": "prose", "prompt_ids": [7, 8, 9],
                                    "output_tokens": 12}]
            (data / "prepared.json").write_text(json.dumps(prepared))
            result = run_full(MOCK, "unused-model", data, data / "result.json",
                                {"max_context": 128},
                                parts=("speed", "heldout"), warmups=0, repetitions=1, log=lambda message: None)
            held = result["heldout"]
            self.assertEqual(held["status"], "measured")
            self.assertEqual(held["prompts"]["zh"]["output_tokens"], 12)
            self.assertGreater(held["decode_score"], 0)
            gate = next(g for g in result["status"]["gates"] if g["name"] == "generality")
            self.assertEqual(gate["state"], "unmeasured")  # no baseline to judge against

    def test_a_result_from_before_the_paired_rounds_keeps_its_verdict_and_says_which_rule_gave_it(self):
        old = {**self.result(100.0, 50.0), "protocol": "crit-eval-v0.10.5",
               "status": {"gates": [{"name": "generality", "state": "fail", "detail": "rust -44.2%"}]}}
        gate = self.gate(old, self.result(100.0, 50.0))
        self.assertEqual(gate["state"], "fail")
        self.assertIn("one reply a prompt, the rule before the paired rounds (crit-eval-v0.10.5)", gate["detail"])
        # One that never had a verdict gets none from an earlier result's single replies.
        self.assertEqual(self.gate(self.result(100.0, 50.0), self.result(100.0, 90.0))["state"], "unmeasured")


class RepetitionTests(unittest.TestCase):
    """protocol speed.extra_repetition: one measured repetition, a second when it disagrees with its warmup and a
    third when those two disagree; with more repetitions asked for, one more only when they disagree."""

    def sample(self, decode, ttft):
        return {"decode_tps": decode, "ttft_ms": ttft, "warmup": False}

    def test_repetitions_disagree_by_their_decode_ttft_or_outputs(self):
        agree = [self.sample(100.0, 50.0), self.sample(103.0, 51.0)]
        self.assertFalse(timing.disagree(agree, [[1, 2], [1, 2]], 0.05))
        self.assertTrue(timing.disagree([self.sample(100.0, 50.0), self.sample(110.0, 50.0)], [[1], [1]], 0.05))
        self.assertTrue(timing.disagree([self.sample(100.0, 50.0), self.sample(100.0, 60.0)], [[1], [1]], 0.05))
        self.assertTrue(timing.disagree(agree, [[1, 2], [1, 3]], 0.05))
        # A warmup is no measured repetition.
        self.assertFalse(timing.disagree(agree + [{"decode_tps": 10.0, "ttft_ms": 900.0, "warmup": True}],
                                         [[1], [1]], 0.05))
        # A single repetition is compared with the warmup before it.
        warm = {"decode_tps": 120.0, "ttft_ms": 50.0, "warmup": True}
        self.assertTrue(timing.disagree([warm, self.sample(100.0, 50.0)], [[1], [1]], 0.05))
        self.assertFalse(timing.disagree([{**warm, "decode_tps": 101.0}, self.sample(100.0, 50.0)], [[1], [1]], 0.05))
        self.assertFalse(timing.disagree([self.sample(100.0, 50.0)], [[1]], 0.05))   # nothing to compare with

    def run_case(self, speeds, repetitions, outputs=None, warmups=1, warmed=None, disturbed_spread=None, reply=256):
        """One speed case served at `speeds` (decode tok/s per request), each reply `reply` tokens long as the server
        counted them; returns (requests made, the measured case)."""
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        prepared = {"stop_ids": [], "speed": [{"id": "a", "kind": "chat", "prompt_ids": [1, 2], "output_tokens": 4}]}
        # Served twice over: a case disturbed once is measured once more (protocol speed.disturbed), and a test of a
        # disturbed device sees the same requests the second time.
        queue = [self.sample(s, 50.0) for s in speeds] * 2
        tokens = list(outputs or [[7] * 4] * len(speeds)) * 2
        calls = []

        def timed(engine, prompt, n, **options):
            calls.append(n)
            return tokens.pop(0), dict(queue.pop(0), request_ms=200.0, prefill_tps=None, tokens_per_round=None,
                                       round_ms=None, output_tokens=reply)
        with patch.object(case_requests, "timed_generate", timed):
            measured = speed.run_speed(None, {"max_context": 64}, prepared, protocol, warmups, repetitions,
                                       lambda m: None, disturbed_spread=disturbed_spread, warmed=warmed)
        return len(calls), measured["cases"]["a"]

    def test_one_repetition_by_default_and_more_only_on_disagreement(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        self.assertEqual((protocol["speed"]["warmup_runs"], protocol["speed"]["repetitions"]), (1, 1))
        # warmup and repetition agree: one repetition; they disagree: a second; those two disagree: a third. (Apart by
        # more than speed.steady_state's tolerance, the repetition would be one more warmup instead.)
        for speeds, runs in (([100.0, 101.0, 0.0, 0.0], 2), ([108.0, 100.0, 101.0, 0.0], 3),
                             ([108.0, 100.0, 107.0, 104.0], 4)):
            with self.subTest(speeds=speeds):
                calls, case = self.run_case(speeds, 1)
                self.assertEqual(calls, runs)
                self.assertEqual(len([s for s in case["samples"] if not s["warmup"]]), runs - 1)
        # Two repetitions asked for (--repetitions 2): a third only when they disagree, as before.
        for speeds, runs in (([100.0, 100.0, 101.0, 0.0], 3), ([100.0, 100.0, 120.0, 110.0], 4)):
            with self.subTest(speeds=speeds):
                self.assertEqual(self.run_case(speeds, 2)[0], runs)

    def test_a_drifting_case_warms_up_until_two_requests_agree(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        self.assertEqual(protocol["speed"]["steady_state"]["tolerance"], 0.1)
        self.assertEqual(protocol["speed"]["steady_state"]["max_warmup_runs"], 4)
        self.assertEqual(protocol["speed"]["steady_state"]["max_warmup_tokens"], 1024)
        self.assertEqual(protocol["speed"]["steady_state"]["max_warmup_requests"], 16)
        # An engine that speeds up as it adapts to the case: 60, 80 and 96 tok/s are warmups, each apart from the one
        # before by more than 10%; 100 agrees with 96 and is the measured repetition, within 5% of it, so no more run.
        calls, case = self.run_case([60.0, 80.0, 96.0, 100.0, 0.0], 1, disturbed_spread=0.25)
        self.assertEqual(calls, 4)
        self.assertEqual([s["warmup"] for s in case["samples"]], [True, True, True, False])
        self.assertEqual(case["decode_tps"], 100.0)
        self.assertEqual(case["steady_state"], {"warmup_runs": 3, "added": 2, "steady": True, "drift": 0.6667,
                                                "measure": "decode_tps"})
        # A steady engine: no warmup added and the drift is its first repetition's over the warmup.
        calls, case = self.run_case([100.0, 101.0], 1)
        self.assertEqual((calls, case["steady_state"]["added"], case["steady_state"]["steady"]), (2, 0, True))
        self.assertAlmostEqual(case["steady_state"]["drift"], 0.01)

    def test_a_case_still_drifting_after_the_bound_is_judged_as_before(self):
        # Four warmups at most: 130 tok/s is measured although it disagrees with 110, and the repetitions after it
        # spread past the disturbed limit.
        with self.assertRaises(timing.Disturbed):
            self.run_case([50.0, 70.0, 90.0, 110.0, 130.0, 150.0, 170.0], 1, disturbed_spread=0.25)
        calls, case = self.run_case([50.0, 70.0, 90.0, 110.0, 130.0, 150.0, 170.0], 1)
        self.assertEqual(calls, 7)
        self.assertEqual(case["steady_state"]["warmup_runs"], 4)
        self.assertEqual(case["steady_state"]["added"], 3)
        self.assertFalse(case["steady_state"]["steady"])
        # A case's first request has nothing before it, and a request after a measured one is a repetition.
        calls, case = self.run_case([50.0, 100.0, 101.0], 2, warmups=0)
        self.assertEqual([s["warmup"] for s in case["samples"]], [False, False, False])
        self.assertIsNone(case["steady_state"]["steady"])

    def test_a_short_reply_warms_up_by_the_tokens_it_decodes(self):
        # A 44-token reply from an engine adapting per decode window, still speeding up after four warmups. Four warmups of 44 tokens decode 176 of the 1,024, so it warms on until two requests agree:
        # 103 agrees with 100 and is measured.
        speeds = [30.0, 40.0, 55.0, 77.0, 100.0, 103.0]
        calls, case = self.run_case(speeds, 1, reply=44)
        self.assertEqual(calls, 6)
        self.assertEqual([s["warmup"] for s in case["samples"]], [True] * 5 + [False])
        self.assertEqual((case["steady_state"]["added"], case["steady_state"]["steady"]), (4, True))
        self.assertEqual(case["decode_tps"], 103.0)
        # At 256 tokens a reply four warmups decode the 1,024: the fifth request is measured, as before 0.7.4.
        calls, case = self.run_case(speeds + [0.0, 0.0], 1, reply=256)
        self.assertEqual([s["warmup"] for s in case["samples"]][:5], [True] * 4 + [False])
        self.assertFalse(case["steady_state"]["steady"])
        # A reply that never settles stops warming after 16 requests and is judged as before.
        calls, case = self.run_case([10.0 * 1.2 ** i for i in range(19)], 1, reply=4)
        self.assertEqual(case["steady_state"]["warmup_runs"], 16)
        self.assertFalse(case["steady_state"]["steady"])

    def test_each_suite_records_its_fresh_decode(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        self.assertIn("fresh_decode", protocol["speed"])
        calls, case = self.run_case([60.0, 80.0, 96.0, 100.0, 0.0], 1)
        self.assertEqual(case["first_request"]["decode_tps"], 60.0)   # the prompt's first request
        cases = {"a": case, "b": {**case, "decode_tps": 25.0, "first_request": None,
                                  "samples": [dict(case["samples"][0], decode_tps=40.0)]}}
        summary = speed.speed_summary(cases, protocol, 1, 1, "own")
        self.assertAlmostEqual(summary["fresh_decode_score"], (60.0 * 40.0) ** 0.5)
        self.assertAlmostEqual(summary["decode_score"], (100.0 * 25.0) ** 0.5)
        self.assertAlmostEqual(summary["repeat_speedup"], round((100.0 * 25.0) ** 0.5 / (60.0 * 40.0) ** 0.5, 3))
        # A pinned run's first request is its first free generation, recorded before the replays.
        cases["b"]["first_request"] = {"decode_tps": 20.0}
        self.assertAlmostEqual(speed.speed_summary(cases, protocol, 1, 1, "own")["fresh_decode_score"], (60.0 * 20.0) ** 0.5)
        from crit_eval.reports import status as report_status
        self.assertEqual(report_status._first_time({"speed": summary})["speedup"], summary["decode_score"] / summary["fresh_decode_score"])
        self.assertIsNone(report_status._first_time({"speed": {"decode_score": 10.0}}))
        cases["b"]["first_request"] = None
        cases["b"]["samples"] = [{"decode_tps": None, "warmup": False}]
        self.assertIsNone(speed.speed_summary(cases, protocol, 1, 1, "own")["fresh_decode_score"])

    def test_a_decode_above_its_ceiling_names_the_assumptions_the_engine_did_not_report(self):
        from crit_eval.reports import status as report_status
        decode = {"ceiling": 50.9, "fraction_of_ceiling": 1.88, "ceiling_basis": "one token per pass",
                  "host_pass": {"hit_rate": 0.8, "hit_rate_source": "engine"}}
        found = report_status._above_ceiling(decode)
        self.assertIn("one token per model pass", found)
        self.assertIsNone(report_status._above_ceiling({**decode, "fraction_of_ceiling": 0.9}))
        self.assertIsNone(report_status._above_ceiling({**decode, "ceiling_basis": None}))

    def test_a_case_disturbed_once_is_measured_once_more_and_twice_stops_the_round(self):
        # A reopened engine that settled, then moved again while its pages came back: 100 and 101 agree, 150 spreads
        # past the limit. The case is measured once more, warmups included, and records what stopped the first try.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        self.assertIn("is measured once more", protocol["speed"]["disturbed"])
        prepared = {"stop_ids": [], "speed": [{"id": "a", "kind": "chat", "prompt_ids": [1, 2], "output_tokens": 4}]}
        queue = [self.sample(s, 50.0) for s in (100.0, 101.0, 150.0, 102.0, 101.0, 100.0, 101.0)]
        lines = []

        def timed(engine, prompt, n, **options):
            return [7] * 4, dict(queue.pop(0), request_ms=200.0, prefill_tps=None, tokens_per_round=None,
                                 round_ms=None, output_tokens=256)
        with patch.object(case_requests, "timed_generate", timed):
            case = speed.run_speed(None, {"max_context": 64}, prepared, protocol, 1, 2, lines.append,
                                   disturbed_spread=0.25)["cases"]["a"]
        self.assertIn("decode varied", case["measured_again"])
        self.assertTrue(any("measuring the case once more" in line for line in lines), lines)
        self.assertEqual([s["decode_tps"] for s in case["samples"]], [101.0, 100.0, 101.0])
        self.assertNotIn("measured_again", self.run_case([100.0, 101.0], 1, disturbed_spread=0.25)[1])

    def test_repetitions_of_different_replies_are_not_a_disturbance(self):
        # A greedy reply that alternates between two texts, one of them slow (72-75 against 113-126 tok/s). Repetitions of the same reply agree, so the round goes on; the case records how its replies spread.
        one, two = [1] * 4, [2] * 4
        calls, case = self.run_case([113.0, 72.0, 126.0, 75.0], 3, outputs=[one, two, one, two], warmups=0,
                                    disturbed_spread=0.25)
        self.assertEqual(calls, 4)   # the outputs disagree: the extra repetition runs
        self.assertFalse(case["repeatable"])
        self.assertEqual(case["output_varies"]["replies"], 2)
        self.assertAlmostEqual(case["output_varies"]["spread"], (126.0 - 72.0) / 94.0)
        # The same reply varying past the limit is still a disturbed device.
        with self.assertRaises(timing.Disturbed):
            self.run_case([113.0, 72.0, 126.0, 75.0], 3, outputs=[one, one, two, two], warmups=0, disturbed_spread=0.25)
        # Every reply different: nothing to compare, not disturbed.
        calls, case = self.run_case([113.0, 72.0, 126.0, 75.0], 3, outputs=[[i] * 4 for i in range(4)], warmups=0,
                                    disturbed_spread=0.25)
        self.assertEqual(case["output_varies"]["replies"], 4)
        # One reply throughout: no output_varies.
        self.assertIsNone(self.run_case([100.0, 101.0], 1)[1]["output_varies"])

    def test_the_warmups_output_counts_for_the_repeatable_gate(self):
        calls, case = self.run_case([100.0, 100.0, 100.0, 100.0], 1, outputs=[[1] * 4, [2] * 4, [2] * 4, [2] * 4])
        self.assertEqual(calls, 4)   # a different output disagrees with every repetition: all three run
        self.assertFalse(case["repeatable"])
        self.assertEqual(case["tokens"], [2] * 4)   # the case's output is its first measured repetition's

    def test_an_earlier_request_stands_as_the_warmup(self):
        # A staged run's stage 2: stage 1's request is the warmup its one repetition is compared with.
        earlier = {"a": {"samples": [{**self.sample(100.0, 50.0), "request_ms": 200.0}], "tokens": [7] * 4}}
        calls, case = self.run_case([101.0, 0.0, 0.0], 1, warmups=0, warmed=earlier)
        self.assertEqual(calls, 1)
        self.assertEqual([s["warmup"] for s in case["samples"]], [True, False])
        calls, case = self.run_case([130.0, 129.0, 0.0], 1, warmups=0, warmed=earlier)
        self.assertEqual(calls, 2)

    def adapting_case(self, requests, warmups, warmed=None):
        """One speed case whose requests decode and reach their first token as `requests` ((tok/s, ms) each, 256
        tokens in 3 s), with a 25% disturbed limit; returns the measured case."""
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        prepared = {"stop_ids": [], "speed": [{"id": "a", "kind": "chat", "prompt_ids": [1, 2], "output_tokens": 4}]}
        queue = [self.sample(decode, ttft) for decode, ttft in requests] * 2   # a disturbed case is measured again

        def timed(engine, prompt, n, **options):
            return [7] * 4, dict(queue.pop(0), request_ms=3000.0, prefill_tps=None, tokens_per_round=None,
                                 round_ms=None, output_tokens=256)
        with patch.object(case_requests, "timed_generate", timed):
            return speed.run_speed(None, {"max_context": 64}, prepared, protocol, warmups, 1, lambda m: None,
                                   disturbed_spread=0.25, warmed=warmed)["cases"]["a"]

    def test_a_repetition_that_agreed_only_with_an_earlier_stage_is_provisional(self):
        # An engine that adapts to what it serves, staged: stage 1 decoded the case at 57 tok/s on a placement made
        # for the cases before it, the other cases ran, and stage 2's first request is as cold (55, within 10% of 57,
        # so measured). Its first token disagrees, so a second repetition runs at 82, the engine now adapted to the
        # case: 55 was still warming up, 82 too (apart from 55 by more than 10%), and 86, which agrees with 82, is the
        # measured repetition. Before, 55 stayed measured and 55, 82, 86 stopped the round as a disturbed device.
        earlier = {"a": {"samples": [{**self.sample(57.0, 50.0), "request_ms": 3000.0}], "tokens": [7] * 4}}
        requests = [(55.0, 60.0), (82.0, 50.0), (86.0, 50.0), (86.5, 50.0)]
        case = self.adapting_case(requests, 0, warmed=earlier)
        self.assertEqual([s["decode_tps"] for s in case["samples"]], [57.0, 55.0, 82.0, 86.0])
        self.assertEqual([s["warmup"] for s in case["samples"]], [True, True, True, False])
        self.assertEqual(case["decode_tps"], 86.0)
        self.assertEqual((case["steady_state"]["added"], case["steady_state"]["steady"]), (2, True))
        # A repetition that agrees with the earlier warmup and with the request after it stays measured, as before.
        case = self.adapting_case([(56.0, 60.0), (57.5, 50.0), (57.0, 50.0)], 0, warmed=earlier)
        self.assertEqual([s["warmup"] for s in case["samples"]], [True, False, False, False])
        self.assertEqual(case["steady_state"]["added"], 0)
        # Unstaged, the first measured repetition follows this call's own warmup, and is judged as before.
        with self.assertRaises(timing.Disturbed):
            self.adapting_case([(57.0, 50.0)] + requests, 1)

    def test_noise_comes_from_the_cases_measured_more_than_once(self):
        def case(*speeds):
            return {"status": "measured", "samples": [{"decode_tps": s, "ttft_ms": 10.0, "output_tokens": 4,
                                                       "request_ms": 100.0, "warmup": False} for s in speeds]}
        once = headroom.noise({"cases": {"a": case(100.0), "b": case(50.0)}})
        self.assertEqual((once["decode"], once["repeated_cases"], once["cases"]), (None, 0, 2))
        some = headroom.noise({"cases": {"a": case(100.0, 110.0), "b": case(50.0)}})
        self.assertAlmostEqual(some["decode"], 10.0 / 105.0)
        self.assertEqual((some["repeated_cases"], some["cases"]), (1, 2))
        self.assertEqual(status._spread_text(None, 0, 2), "; run-to-run spread unmeasured (every case measured once)")
        self.assertIn("over the 1 of 2 cases measured more than once", status._spread_text(0.1, 1, 2))


class StallTests(unittest.TestCase):
    """protocol speed.stalls: gaps between streamed chunks after the first token, reported per speed case."""

    def test_chunk_gaps_after_the_first_token(self):
        found = timing.chunk_gaps([1.0, 1.01, 1.02, 1.12, 1.13])
        self.assertEqual(found["chunks"], 5)
        self.assertAlmostEqual(found["max_ms"], 100.0)
        self.assertAlmostEqual(found["p99_ms"], 100.0)
        self.assertIsNone(timing.chunk_gaps([1.0, 1.5]))   # a reply in two pieces shows no stall
        samples = [{"warmup": True, "chunk_gaps": {"chunks": 9, "max_ms": 900.0, "p99_ms": 900.0}},
                   {"warmup": False, "chunk_gaps": {"chunks": 5, "max_ms": 100.0, "p99_ms": 40.0}},
                   {"warmup": False, "chunk_gaps": {"chunks": 6, "max_ms": 60.0, "p99_ms": 50.0}}]
        self.assertEqual(timing.stalls(samples, 10.0), {"max_gap_ms": 100.0, "p99_gap_ms": 50.0, "chunks": 5,
                                                        "max_gap_rounds": 10.0, "p99_gap_rounds": 5.0})
        self.assertIsNone(timing.stalls([{"warmup": False, "chunk_gaps": None}], 10.0))

    def test_a_speed_case_reports_its_longest_gap_and_status_shows_it(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        prepared = {"stop_ids": [], "speed": [{"id": "a", "kind": "chat", "prompt_ids": [1, 2], "output_tokens": 12}]}

        class Engine:
            """Two tokens per chunk (a speculative round) every 20 ms, and one stall of 120 ms."""
            def generate(self, prompt, n, on_tokens):
                for i in range(0, n, 2):
                    time.sleep(0.12 if i == 6 else 0.02)
                    on_tokens([5, 5])
                return {"tokens": [5] * n, "rounds": n // 2}
        found = speed.run_speed(Engine(), {"max_context": 64}, prepared, protocol, 0, 1, lambda m: None)
        stalled = found["cases"]["a"]["stalls"]
        self.assertGreaterEqual(stalled["max_gap_ms"], 110.0)
        self.assertGreater(stalled["max_gap_rounds"], 2.0)   # the stall stands out from the rounds around it
        self.assertEqual(stalled["chunks"], 6)
        current = status.build({**MEASURED, "speed": found}, protocol)
        self.assertEqual(current["kpis"]["stalls"]["cases"]["a"], stalled)
        self.assertIn("stalls   longest / p99 gap between streamed chunks after the first token: a ",
                      status.render(current))

        class Whole:
            def generate(self, prompt, n, on_tokens):
                on_tokens([5] * n)
                return {"tokens": [5] * n, "rounds": n}
        whole = speed.run_speed(Whole(), {"max_context": 64}, prepared, protocol, 0, 1, lambda m: None)
        self.assertIsNone(whole["cases"]["a"]["stalls"])
        self.assertEqual(status.build({**MEASURED, "speed": whole}, protocol)["kpis"]["stalls"],
                         {"cases": {}, "unmeasured": ["a"]})


class ToolCallTests(unittest.TestCase):
    """protocol speed.tool_calls: the agent cases' tool calls up to the first end token, valid, invalid or truncated."""
    TOOLS = {t["function"]["name"]: t["function"]
             for t in json.loads((ROOT / "crit_eval/suite/agent/tools.json").read_text(encoding="utf-8"))}

    def test_the_format_comes_from_the_rendered_prompt(self):
        self.assertEqual(tool_calls.template_format("# Tools\n<tool_call>\n<function=example_function_name>\n"), "xml")
        self.assertEqual(tool_calls.template_format('<tool_call>\n{"name": <function-name>, "arguments": ...}'), "json")
        qwen3 = 'arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": ...}'
        self.assertEqual(tool_calls.template_format(qwen3), "json")
        self.assertIsNone(tool_calls.template_format("write calls within <tool_call></tool_call> tags"))
        self.assertIsNone(tool_calls.template_format("[TOOL_CALLS] read_file"))
        self.assertIsNone(tool_calls.template_format("no tools here"))

    def test_xml_calls_are_valid_invalid_or_truncated(self):
        good = "<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=old_text>\nx = 1\n" \
               "</parameter>\n<parameter=new_text>\nx = 2\n\n</parameter>\n</function>\n</tool_call>"
        timed = "<tool_call>\n<function=run_command>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout_seconds>" \
                "\n{}\n</parameter>\n</function>\n</tool_call>"
        unknown = "<tool_call>\n<function=delete_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
        missing = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>"
        cut = "<tool_call>\n<function=read_file>\n<parameter=path>\na."
        found = tool_calls.count("Let me edit.\n" + good + "\n" + timed.format(30) + timed.format("soon") + unknown
                                 + missing + cut, "xml", self.TOOLS, finished=False)
        self.assertEqual((found["valid"], found["invalid"], found["truncated"]), (2, 3, 1))
        self.assertEqual([c["state"] for c in found["calls"]],
                         ["valid", "valid", "invalid", "invalid", "invalid", "truncated"])
        self.assertIn("timeout_seconds", found["calls"][2]["reason"])
        self.assertIn("names no defined tool", found["calls"][3]["reason"])
        self.assertIn("required argument 'path'", found["calls"][4]["reason"])
        # An unclosed call before the end token is invalid, not truncated.
        self.assertEqual(tool_calls.count(cut, "xml", self.TOOLS, finished=True)["invalid"], 1)

    def test_calls_of_a_name_and_argument_pairs(self):
        for suffix in ("", ":opensource"):
            def call(name, *pairs, stray=""):
                return f"<tool_call{suffix}>{name}" + "".join(
                    f"<arg_key{suffix}>{k}</arg_key{suffix}>\n<arg_value{suffix}>{v}</arg_value{suffix}>"
                    for k, v in pairs) + f"{stray}</tool_call{suffix}>"
            prompt = f"return an object like:\n<tool_call{suffix}>{{function-name}}<arg_key{suffix}>{{arg-key-1}}"
            fmt = tool_calls.template_format(prompt)
            self.assertEqual(fmt, "pairs" + suffix)
            path = ("path", "a.py")
            text = (call("read_file", path) + call("run_command", ("command", "ls"), ("timeout_seconds", 30))
                    + call("run_command", ("command", "ls"), ("timeout_seconds", "soon")) + call("delete_file", path)
                    + call("read_file") + call("read_file", path, path) + call("read_file", path, stray="and"))
            found = tool_calls.count(text + f"<tool_call{suffix}>read_file<arg_key{suffix}>pa", fmt, self.TOOLS,
                                     finished=False)
            with self.subTest(suffix=suffix):
                self.assertEqual([c["state"] for c in found["calls"]],
                                 ["valid"] * 2 + ["invalid"] * 5 + ["truncated"])
                for at, reason in ((2, "timeout_seconds"), (3, "names no defined tool"), (4, "required argument"),
                                   (5, "given twice"), (6, "text outside")):
                    self.assertIn(reason, found["calls"][at]["reason"])

    def test_json_calls_and_the_calls_a_server_parsed(self):
        text = ('<tool_call>\n{"name": "grep", "arguments": {"pattern": "def run", "path": "eval"}}\n</tool_call>'
                '<tool_call>\n{"name": "grep", "arguments": {"pattern": 3}}\n</tool_call><tool_call>{"name": ')
        found = tool_calls.count(text, "json", self.TOOLS, finished=False,
                                 served=[{"name": "read_file", "arguments": '{"path": "a.py"}'}])
        self.assertEqual((found["valid"], found["invalid"], found["truncated"]), (2, 1, 1))
        served = tool_calls.count("", "json", self.TOOLS, finished=False,
                                  served=[{"name": "read_file", "arguments": '{"path": "a.'}])
        self.assertEqual(served["truncated"], 1)   # the server's call cut by the output limit

    def test_a_speed_case_counts_its_calls_up_to_the_first_end_token(self):
        # Token strings that spell the prompt's format and a reply: one valid call, the end token, then more output.
        pieces = ["<tool_call>", "\n", "<function=read_file>", "<parameter=path>", "a.py", "</parameter>",
                  "</function>", "</tool_call>", "<|im_end|>", "x"]
        strings = pieces + [None] * 10
        prepared = {"stop_ids": [8], "retrieval": {"token_text": strings}}
        case = {"kind": "tool-call", "prompt_ids": [0, 1, 2], "tools": [{"type": "function",
                                                                         "function": self.TOOLS["read_file"]}]}
        reply = [0, 1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 8, 0, 9]
        found = tool_calls.case_tool_calls(case, reply, {}, prepared)
        self.assertEqual((found["status"], found["format"], found["valid"], found["invalid"], found["truncated"]),
                         ("measured", "xml", 1, 0, 0))   # the unclosed call after the end token is not read
        self.assertIsNone(tool_calls.case_tool_calls({**case, "kind": "prose"}, reply, {}, prepared))
        self.assertEqual(tool_calls.case_tool_calls(case, reply, {}, {"stop_ids": []})["status"], "unmeasured")
        current = status.build({**MEASURED, "speed": speed_part({"tool-call": {
            "kind": "tool-call", "tool_calls": found, "samples": []}})}, runner.load_json(
            runner.EVAL_DIR / "protocol.json"))
        self.assertEqual(current["kpis"]["tool_calls"]["valid"], 1)
        self.assertIn("tools    tool calls up to the first end token (xml format): tool-call 1 valid, 0 invalid, "
                      "0 truncated", status.render(current))


class SampledSpeedTests(unittest.TestCase):
    """crit-eval-v7: the speed cases at the model's own sampling, and whether sampled tokens follow it."""

    def run_mock(self, directory, min_tokens=1, warmups=0, **config):
        """The mock through Eval; min_tokens: the sampling check's least judged tokens (the fixture samples 12)."""
        data = Path(directory)
        fixture(data)
        config = {"max_context": 64, "bytes_per_pass": 1e6, "draft_bytes_per_step": 1e5, **config}
        load = runner.load_json

        def protocol(path):
            value = load(path)
            if Path(path).name == "protocol.json" and min_tokens is not None:
                value["sampling_check"]["min_tokens"] = min_tokens
            return value
        with patch.object(runner, "load_json", protocol):
            return run_full(MOCK, "unused-model", data, data / "result.json", config, warmups=warmups,
                              repetitions=2, log=lambda message: None, bandwidth_gbs=1.0)

    def test_the_sampled_warmups_are_the_sampling_checks_replies(self):
        # A warmup's timing is unused: it returns the log-probabilities the check judges, so the check sends no
        # request of its own; without warmups it sends one per case, as before.
        with tempfile.TemporaryDirectory() as directory:
            warmed = self.run_mock(directory, warmups=1)
        with tempfile.TemporaryDirectory() as directory:
            own = self.run_mock(directory)
        self.assertEqual((warmed["sampling_check"]["replies"], own["sampling_check"]["replies"]),
                         ("warmup", "own request"))
        for result in (warmed, own):
            check = result["sampling_check"]
            self.assertTrue(check["passed"])
            self.assertEqual(check["tokens"], 12)
        self.assertEqual(warmed["sampled_speed"]["cases"]["short"]["samples"][0]["warmup"], True)

    def test_sampled_decode_is_measured_at_the_frozen_sampling_and_reported_next_to_greedy(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory)
            sampled = result["sampled_speed"]
            self.assertEqual(sampled["status"], "measured")
            self.assertEqual(sampled["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 8})
            self.assertGreater(sampled["decode_score"], 0)
            self.assertEqual(sampled["cases"]["short"]["status"], "measured")
            self.assertEqual(sampled["cases"]["long"]["status"], "skipped")
            # The mock does not speculate when it samples: one token per pass.
            self.assertAlmostEqual(sampled["cases"]["short"]["tokens_per_round"], 1.0)
            kpis = result["status"]["kpis"]
            self.assertEqual((kpis["decode_sampled"]["score"], kpis["decode_sampled"]["suite"]),
                             (sampled["decode_score"], "sampled"))
            self.assertEqual(kpis["decode_greedy"]["score"], result["speed"]["decode_score"])
            text = status.render(result["status"])
            self.assertIn("at the model's sampling", text)
            self.assertIn("greedy", text)

    def test_goals_headroom_and_stop_records_follow_the_sampled_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory)
            sampled, room = result["sampled_speed"], result["headroom"]
            goal = next(g for g in result["status"]["goals"] if g["kpi"] == "decode")
            self.assertEqual(goal["score"], sampled["decode_score"])
            stop = next(k for k in result["status"]["stop_record_headroom"]["kpis"] if k["kpi"] == "decode")
            self.assertEqual(stop["reached"], round(sampled["decode_score"], 3))
            projection = room["projection"]
            # Drafting nothing under sampling, this drafter at floor costs is one token per pass; the ceiling keeps
            # the greedy suite's first-draft acceptance, reachable by rejection sampling.
            self.assertGreater(projection["acceptance_bound_score"], projection["speed_of_light_score"])
            self.assertEqual(goal["limit"], projection["ceiling_score"])
            gap = next(g for g in room["gaps"] if g["name"].startswith("sampled requests decoded as fast as greedy"))
            self.assertAlmostEqual(gap["projected_gain"] + 1, metrics.geometric_mean(
                [max(result["speed"]["cases"][c]["decode_tps"], s["decode_tps"]) for c, s in sampled["cases"].items()
                 if s["status"] == "measured"]) / sampled["decode_score"])

    def test_without_a_sampled_suite_decode_is_unmeasured_and_greedy_is_comparison_only(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)
            prepared = json.loads((data / "prepared.json").read_text())
            del prepared["sampling"]
            (data / "prepared.json").write_text(json.dumps(prepared))
            result = run_full(MOCK, "unused-model", data, data / "result.json",
                                {"max_context": 64, "bytes_per_pass": 1e6, "draft_bytes_per_step": 1e5}, warmups=0,
                                repetitions=2, log=lambda message: None, bandwidth_gbs=1.0)
            room, kpis = result["headroom"], result["status"]["kpis"]
            self.assertEqual(result["sampled_speed"]["status"], "unsupported")
            self.assertEqual(room["decode_suite"], "greedy")
            self.assertEqual(room["cases"]["short"]["tokens_by_width"], [1.0, 2.0, 3.0, 4.0, 5.0])
            self.assertEqual((kpis["decode_greedy"]["score"], kpis["decode_greedy"]["suite"]),
                             (result["speed"]["decode_score"], "greedy"))
            self.assertEqual(kpis["decode_greedy"]["comparison_only"], status.GREEDY_COMPARISON_ONLY)
            self.assertIsNone(kpis["decode_sampled"])
            goal = next(g for g in result["status"]["goals"] if g["kpi"] == "decode")
            self.assertIsNone(goal["score"])
            self.assertTrue(any(m.startswith("decode speed: no sampled decode") for m in result["status"]["missing"]))

    def test_a_sampler_that_favours_likely_tokens_fails_the_sampling_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            good = self.run_mock(directory)["sampling_check"]
            self.assertTrue(good["passed"])
            self.assertEqual(good["outside"], 0)
            self.assertLessEqual(abs(good["z"]), good["z_max"])
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory, greedy_sampling=True)
            bad = result["sampling_check"]
            self.assertFalse(bad["passed"])
            self.assertLess(bad["z"], -bad["z_max"])
            gates = {g["name"]: g["state"] for g in result["status"]["gates"]}
            self.assertEqual(gates["sampling"], "fail")
        with tempfile.TemporaryDirectory() as directory:
            # The protocol's least judged tokens: the fixture's 12 sampled tokens leave the gate unmeasured.
            result = self.run_mock(directory, min_tokens=None)
            self.assertIsNone(result["sampling_check"]["passed"])
            gate = next(g for g in result["status"]["gates"] if g["name"] == "sampling")
            self.assertEqual(gate["state"], "unmeasured")
            self.assertIn("fewer than 256 tokens judged", gate["detail"])

    def test_an_engine_that_cannot_sample_has_no_sampled_decode(self):
        class Greedy:
            def __init__(self, inner):
                self.inner = inner

            def __getattr__(self, name):
                if name == "generate_sampled":
                    raise AttributeError(name)
                return getattr(self.inner, name)
        found = speed.run_sampled_speed(Greedy(object()), {"max_context": 64}, {"speed": [], "sampling": {}},
                                         runner.load_json(runner.EVAL_DIR / "protocol.json"), 0, 2, lambda m: None)
        self.assertEqual(found["status"], "unsupported")
        gate = status._sampling_gate({"sampled_speed": found})
        self.assertEqual(gate["state"], "unmeasured")

    def test_a_case_whose_log_probabilities_the_server_refuses_is_skipped_by_the_sampling_check(self):
        # llama-server refuses logprobs with tools and stream: the tool case is skipped, the others are judged.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        prepared = {"speed": [{"id": "chat", "prompt_ids": [1, 2], "output_tokens": 2},
                              {"id": "tool", "prompt_ids": [1, 3], "output_tokens": 2}],
                    "sampling": {"temperature": 1.0}, "valid_vocab": 8}
        row = {"token": 5, "top": [[5, math.log(0.6)], [6, math.log(0.4)]]}

        def send(engine, request):
            if request["logprobs"] and request["prompt_ids"] == [1, 3]:
                raise RuntimeError("refused log-probabilities")
            return None, {}, [row, row]
        engine = SimpleNamespace(generate_sampled=None)
        with patch.object(speed, "send", send), \
                patch.object(speed, "case_request", lambda case, *a, **k: {"prompt_ids": case["prompt_ids"], **k}):
            found = speed.run_sampling_check(engine, {"max_context": 64}, prepared, protocol, lambda m: None)
            self.assertEqual(found["status"], "measured")
            self.assertEqual(list(found["cases"]), ["chat"])
            self.assertIn("refused", found["skipped"]["tool"])
            prepared["speed"] = prepared["speed"][1:]
            found = speed.run_sampling_check(engine, {"max_context": 64}, prepared, protocol, lambda m: None)
            self.assertEqual(found["status"], "unsupported")

    def test_processed_distribution_applies_temperature_top_k_top_p_and_min_p(self):
        logprobs = [math.log(p) for p in (0.5, 0.3, 0.15, 0.05)]
        self.assertEqual([round(p, 6) for p in metrics.processed_distribution(logprobs, {"temperature": 1.0})],
                         [0.5, 0.3, 0.15, 0.05])
        top_k = metrics.processed_distribution(logprobs, {"temperature": 1.0, "top_k": 2})
        self.assertAlmostEqual(top_k[0], 0.5 / 0.8)
        self.assertEqual(top_k[2:], [0.0, 0.0])
        top_p = metrics.processed_distribution(logprobs, {"temperature": 1.0, "top_p": 0.75})
        self.assertEqual(sum(1 for p in top_p if p > 0), 2)  # 0.5 + 0.3 reaches 0.75
        cold = metrics.processed_distribution(logprobs, {"temperature": 0.5})
        self.assertGreater(cold[0], 0.5)
        min_p = metrics.processed_distribution(logprobs, {"temperature": 1.0, "min_p": 0.2})
        self.assertEqual(min_p[3], 0.0)  # 0.05 < 0.2 * 0.5

    def test_calibration_is_uniform_for_true_samples_and_skewed_for_greedy_ones(self):
        import random
        rng = random.Random(3)
        settings = {"temperature": 1.0, "top_k": 8}
        logprobs = [math.log(p) for p in (0.35, 0.2, 0.14, 0.1, 0.08, 0.06, 0.04, 0.03)]
        probs = metrics.processed_distribution(logprobs, settings)
        true_rows = [{"top": logprobs, "chosen": rng.choices(range(8), weights=probs)[0]} for _ in range(2000)]
        greedy_rows = [{"top": logprobs, "chosen": 0} for _ in range(2000)]
        fair = metrics.sampling_calibration(true_rows, settings, seed=7)
        self.assertLess(abs(fair["z"]), 4)
        self.assertLess(fair["ks"], 0.05)
        skewed = metrics.sampling_calibration(greedy_rows, settings, seed=7)
        self.assertLess(skewed["z"], -20)
        # Two of eight reported under top_k 8: the six kept unreported tokens' share is open, so it is unresolved.
        open_tail = metrics.sampling_calibration([{"top": logprobs[:2], "chosen": None}], settings)
        self.assertEqual((open_tail["tokens"], open_tail["outside"], open_tail["unresolved"]), (0, 0, 1))
        # top_k 2 keeps only reported tokens: one missing from them is outside.
        outside = metrics.sampling_calibration([{"top": logprobs[:4], "chosen": None}], {"temperature": 1.0, "top_k": 2})
        self.assertEqual((outside["tokens"], outside["outside"]), (0, 1))

    def test_the_unreported_rest_of_a_large_vocabulary_is_judged_where_the_alternatives_determine_it(self):
        import random
        rng = random.Random(5)
        vocab = 4000

        def position():
            # Zipf-like rows, some peaked and some flat, sorted likeliest first.
            exponent = rng.choice([2.5, 2.5, 1.6, 1.2])
            weights = [r ** -exponent * math.exp(rng.gauss(0, 0.3)) for r in range(1, vocab + 1)]
            total = sum(weights)
            return sorted((math.log(w / total) for w in weights), reverse=True)

        def full(row, settings):
            # The sampler's own processed distribution over the whole vocabulary.
            probs = metrics.processed_distribution(row, settings)
            return probs

        def check(settings, bias=0.0, n=600):
            rows = []
            for _ in range(n):
                row = position()
                probs = full(row, settings)
                k = 0 if rng.random() < bias else rng.choices(range(vocab), weights=probs)[0]
                rows.append({"top": row[:20], "chosen": k if k < 20 else None})
            return metrics.sampling_calibration(rows, settings, 7, vocab)
        for settings in ({"temperature": 1.0}, {"temperature": 1.0, "top_p": 0.95}, {"temperature": 1.0, "top_k": 64,
                         "top_p": 0.95}, {"temperature": 0.6, "top_p": 0.9}, {"temperature": 1.0, "min_p": 0.05}):
            with self.subTest(settings=settings):
                fair = check(settings)
                self.assertEqual(fair["outside"], 0)   # tokens past the top 20 are not counted outside
                self.assertGreater(fair["tokens"], 150)
                self.assertLess(abs(fair["z"]), 4)
        # Without filters the rest is exact: every position is judged, and a sampler favouring the likeliest fails.
        self.assertEqual(check({"temperature": 1.0})["unresolved"], 0)
        self.assertLess(check({"temperature": 1.0}, bias=0.3, n=1500)["z"], -4)

    def test_a_resolved_distribution_follows_the_filters_or_stays_open(self):
        top = [math.log(p) for p in (0.5, 0.3, 0.1)]   # 0.1 of the mass unreported
        # Temperature 1 without filters: the rest is one last alternative holding 0.1.
        self.assertEqual([round(p, 6) for p in metrics.resolved_distribution(top, {"temperature": 1.0})],
                         [0.5, 0.3, 0.1, 0.1])
        # top_p 0.75 ends at the second token whatever the rest holds.
        self.assertEqual([round(p, 6) for p in metrics.resolved_distribution(top, {"temperature": 1.0, "top_p": 0.75})],
                         [0.625, 0.375, 0.0, 0.0])
        # top_p 0.95 reaches into the unreported rest: open.
        self.assertIsNone(metrics.resolved_distribution(top, {"temperature": 1.0, "top_p": 0.95}))
        # min_p 0.3 drops the third token and every unreported one (each at most as likely as it).
        self.assertEqual([round(p, 6) for p in metrics.resolved_distribution(top, {"temperature": 1.0, "min_p": 0.3})],
                         [0.625, 0.375, 0.0, 0.0])
        # A top_p edge within rounding of a cumulative mass is left open.
        self.assertIsNone(metrics.resolved_distribution(top, {"temperature": 1.0, "top_p": 0.8}))

    def test_a_sampled_request_names_every_field_and_an_engine_need_apply_only_the_others(self):
        request = prepare.sampled_request({"temperature": 0.7, "top_k": 20}, 3)
        self.assertEqual(request, {"temperature": 0.7, "top_p": 1.0, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
                                   "frequency_penalty": 0.0, "repetition_penalty": 1.0, "seed": 3})
        self.assertEqual(prepare.unapplied(request, {"temperature", "top_k"}), [])   # the rest are neutral
        self.assertEqual(prepare.unapplied(request, {"temperature"}), ["top_k"])
        self.assertEqual(prepare.unapplied(request, set()), ["temperature", "top_k"])

    def test_the_sampled_suite_sends_neutral_penalties_and_refuses_an_engine_short_of_the_models_fields(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        prepared = {"speed": [{"id": "a", "kind": "prose", "prompt_ids": [1, 2], "output_tokens": 4}],
                    "sampling": {"temperature": 1.0, "top_p": 0.95}, "sampling_source": "generation_config"}
        sent = []

        class Engine:
            sampling_fields = {"temperature", "top_p", "seed"}

            def generate_sampled(self, prompt, n, on_tokens, sampling, logprobs=None):
                sent.append(dict(sampling))
                on_tokens([5] * n)
                return {"tokens": [5] * n, "rounds": n - 1}
        found = speed.run_sampled_speed(Engine(), {"max_context": 64}, prepared, protocol, 0, 2, lambda m: None)
        self.assertEqual(found["status"], "measured")
        self.assertEqual(sent[0], {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
                                   "frequency_penalty": 0.0, "repetition_penalty": 1.0, "seed": 1})
        Engine.sampling_fields = {"temperature", "seed"}
        found = speed.run_sampled_speed(Engine(), {"max_context": 64}, prepared, protocol, 0, 2, lambda m: None)
        self.assertEqual(found, {"status": "unsupported", "reason": "the engine does not apply the sampling's top_p"})

    def test_sampled_repetitions_run_every_seed_and_a_disturbance_shows_in_the_time_per_pass(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        prepared = {"speed": [{"id": "a", "kind": "prose", "prompt_ids": [1, 2], "output_tokens": 17}],
                    "sampling": {"temperature": 1.0}, "sampling_source": "protocol_default"}

        class Engine:
            """Each seed's text drafts differently: seed 2 accepts twice as many tokens per round. With slow, the
            third repetition's passes take three times as long."""
            def __init__(self, slow=False):
                self.slow, self.seeds = slow, []

            def generate_sampled(self, prompt, n, on_tokens, sampling, logprobs=None):
                self.seeds.append(sampling["seed"])
                per_round = 4 if sampling["seed"] == 2 else 2
                pause = 0.06 if self.slow and sampling["seed"] == 3 else 0.02   # above Windows' timer step
                for i in range(0, n, per_round):
                    time.sleep(pause)
                    on_tokens([5] * min(per_round, n - i))
                return {"tokens": [5] * n, "rounds": -(-(n - 1) // per_round)}
        quiet = Engine()
        found = speed.run_sampled_speed(quiet, {"max_context": 1000}, prepared, protocol, 1, None, lambda m: None,
                                         disturbed_spread=0.25)
        self.assertEqual(quiet.seeds, [0, 1])   # the warmup, then the one seed, and no extra repetition
        self.assertIsNone(found["cases"]["a"]["decode_se"])
        # Repetitions past the protocol's seed (--repetitions 2, 3) take the next seeds.
        second = Engine()
        found = speed.run_sampled_speed(second, {"max_context": 1000}, prepared, protocol, 1, 2, lambda m: None,
                                        disturbed_spread=0.25)
        self.assertEqual(second.seeds, [0, 1, 2])
        decode = [s["decode_tps"] for s in found["cases"]["a"]["samples"] if not s["warmup"]]
        self.assertGreater(max(decode) / min(decode), 1.5)   # far past the disturbed spread, from the text alone
        # An engine whose passes speed up over its first requests (a cache adapting): the first seed is asked again
        # until its time per pass agrees with the request's before it.
        class Warming(Engine):
            def generate_sampled(self, prompt, n, on_tokens, sampling, logprobs=None):
                self.slow = len(self.seeds) < 2
                pause = (0.06, 0.04)[len(self.seeds)] if len(self.seeds) < 2 else 0.02
                self.seeds.append(sampling["seed"])
                for i in range(0, n, 2):
                    time.sleep(pause)
                    on_tokens([5] * min(2, n - i))
                return {"tokens": [5] * n, "rounds": -(-(n - 1) // 2)}
        warming = Warming()
        found = speed.run_sampled_speed(warming, {"max_context": 1000}, prepared, protocol, 1, None, lambda m: None,
                                         disturbed_spread=0.25)
        self.assertEqual(warming.seeds, [0, 1, 1, 1])
        steady = found["cases"]["a"]["steady_state"]
        self.assertEqual((steady["warmup_runs"], steady["added"], steady["steady"], steady["measure"]),
                         (3, 2, True, "round_ms"))
        self.assertLess(steady["drift"], -0.5)   # its passes took less than half as long once it settled
        # A third repetition (--repetitions 3) takes the next seed.
        third = Engine()
        speed.run_sampled_speed(third, {"max_context": 1000}, prepared, protocol, 1, 3, lambda m: None)
        self.assertEqual(third.seeds, [0, 1, 2, 3])
        with self.assertRaisesRegex(timing.Disturbed, "time per target pass"):
            speed.run_sampled_speed(Engine(slow=True), {"max_context": 1000}, prepared, protocol, 1, 3,
                                     lambda m: None, disturbed_spread=0.25)

        # An adaptive engine: 15 ms plain steps and 26 ms rounds of 7 drafts, mixed by each seed's acceptance. Its
        # time per round follows the mix (16.1 to 24.9 ms, 55% apart); at the median drafts per round it agrees.
        def mixed(share, slow=1.0):
            drafted = [7] * int(share * 100) + [0] * (100 - int(share * 100))
            return {"warmup": False, "request_ms": 2000.0, "drafted": drafted, "round_ms": (15 + 11 * share) * slow}
        samples = [mixed(0.1), mixed(0.5), mixed(0.9)]
        self.assertEqual([round(v, 6) for v in timing.width_adjusted_rounds(samples)], [20.5] * 3)
        timing.check_disturbed("a", samples, 0.25, key="round_ms")
        with self.assertRaisesRegex(timing.Disturbed, "at the drafts each round made"):
            timing.check_disturbed("a", [mixed(0.1), mixed(0.5), mixed(0.9), mixed(0.5, slow=1.4)], 0.25, key="round_ms")
        self.assertIsNone(timing.width_adjusted_rounds(samples[:2]))   # two samples fit any slope exactly
        self.assertIsNone(timing.width_adjusted_rounds([mixed(0.5)] * 3))
        # A disturbance on a nearly full device names the engine's own memory as a cause.
        disturbed = [mixed(0.5), mixed(0.5), mixed(0.5, slow=1.5)]
        with patch.object(host, "device_memory", return_value={"free_bytes": 90 * 2**20, "total_bytes": 32 * 2**30}):
            with self.assertRaisesRegex(timing.Disturbed, r"0\.09 of 34\.4 GB free: nearly full.*WDDM"):
                timing.check_disturbed("a", disturbed, 0.25, key="round_ms")
        with patch.object(host, "device_memory", return_value={"free_bytes": 8 * 2**30, "total_bytes": 32 * 2**30}):
            with self.assertRaises(timing.Disturbed) as caught:
                timing.check_disturbed("a", disturbed, 0.25, key="round_ms")
            self.assertNotIn("nearly full", str(caught.exception))
            # A quiet host points at the engine itself; a busy one names both causes.
            with self.assertRaisesRegex(timing.Disturbed, "1.2 CPU cores busy; the host was quiet.*engine itself"):
                timing.check_disturbed("a", disturbed, 0.25, other_cores=1.2, key="round_ms")
            with self.assertRaisesRegex(timing.Disturbed, "the device was disturbed, or the engine varies on its own"):
                timing.check_disturbed("a", disturbed, 0.25, other_cores=4.0, key="round_ms")
        # Core's memory around the case: an expert cache that gave back and regrew is named, and a low free memory of
        # an elastic engine reads low by design, not nearly full.
        before = {"givers": {"expert-offload:1": {"rank": 1, "released": 1 * 10**9, "regrown": 1 * 10**9,
                                                  "releases": 2}},
                  "steps": {"refused": 0, "overflows": 0, "breaches": 0}}
        after = {"givers": {"expert-offload:1": {"rank": 1, "released": 3.4 * 10**9, "regrown": 3.4 * 10**9,
                                                 "releases": 5}},
                 "steps": {"refused": 0, "overflows": 1, "breaches": 0}}
        with patch.object(host, "device_memory", return_value={"free_bytes": 90 * 2**20, "total_bytes": 32 * 2**30}):
            with self.assertRaises(timing.Disturbed) as caught:
                timing.check_disturbed("a", disturbed, 0.25, key="round_ms", memory=(before, after))
        said = str(caught.exception)
        self.assertIn("expert-offload gave back 2.40 GB in 3 releases and took 2.40 GB again", said)
        self.assertIn("1 step segments past the arena", said)
        self.assertIn("low by design", said)
        self.assertNotIn("nearly full", said)
        self.assertIn("held still", timing.memory_changes(after, after))
        self.assertEqual(timing.memory_changes(None, after), "")

        class Memory:
            def telemetry(self):
                return {"memory": after}
        self.assertEqual(timing.engine_memory(Memory()), after)
        self.assertIsNone(timing.engine_memory(object()))

        class Served(Engine):
            """Behind a server: seed 3's reply ends early at a tool call, its few passes streamed slowly."""
            def generate_sampled(self, prompt, n, on_tokens, sampling, logprobs=None):
                if sampling["seed"] != 3:
                    out = Engine.generate_sampled(self, prompt, n, on_tokens, sampling)
                    return {**out, "served": {"prompt_tokens": 2, "output_tokens": n, "finish_reason": "length"}}
                for _ in range(3):
                    time.sleep(0.06)
                    on_tokens([5, 5])
                return {"tokens": [5] * 6, "rounds": 3,
                        "served": {"prompt_tokens": 2, "output_tokens": 6, "finish_reason": "tool_calls"}}
        found = speed.run_sampled_speed(Served(), {"max_context": 1000}, prepared, protocol, 1, 3, lambda m: None,
                                         disturbed_spread=0.25)
        self.assertEqual(found["status"], "measured")   # judged on the two full-length replies alone

    def test_adaptive_sampling_repeats_a_case_until_its_error_reaches_the_target(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        prepared = {"speed": [{"id": "a", "kind": "prose", "prompt_ids": [1, 2], "output_tokens": 17}],
                    "sampling": {"temperature": 1.0}, "sampling_source": "protocol_default"}

        class Engine:
            """Seed 2's text drafts twice as many tokens per round as every other seed's."""
            def __init__(self, uneven=True):
                self.uneven, self.seeds = uneven, []

            def generate_sampled(self, prompt, n, on_tokens, sampling, logprobs=None):
                self.seeds.append(sampling["seed"])
                per_round = 4 if self.uneven and sampling["seed"] == 2 else 2
                for i in range(0, n, per_round):
                    time.sleep(0.02)
                    on_tokens([5] * min(per_round, n - i))
                return {"tokens": [5] * n, "rounds": -(-(n - 1) // per_round)}
        rule = protocol["sampled_speed"]["adaptive"]
        fixed = Engine()
        found = speed.run_sampled_speed(fixed, {"max_context": 1000}, prepared, protocol, 1, None, lambda m: None)
        case = found["cases"]["a"]
        self.assertEqual((fixed.seeds, case["repetitions"], found["adaptive"]), ([0, 1], 1, None))
        self.assertEqual((case["decode_se"], case["repetitions_for_target"]), (None, None))   # one seed, no spread
        text = status.render(status.build({**MEASURED, "sampled_speed": {**found, "decode_score": 1.0},
                                           "speed": speed_part({})}, protocol))
        self.assertIn("standard error unmeasured (each case measured at one seed)", text)
        fixed = Engine()
        found = speed.run_sampled_speed(fixed, {"max_context": 1000}, prepared, protocol, 1, 2, lambda m: None)
        case = found["cases"]["a"]
        self.assertEqual((fixed.seeds, case["repetitions"]), ([0, 1, 2], 2))
        self.assertGreater(case["decode_se"], rule["target_se"])
        error, deviation = metrics.case_error([s["decode_tps"] for s in case["samples"] if not s["warmup"]])
        self.assertEqual(case["repetitions_for_target"], math.ceil((deviation / rule["target_se"]) ** 2))
        # On request: further seeds until the error reaches the target, here the cap, since seed 2 stays an outlier;
        # the one seed's case goes on to seed 2 first, its error unmeasured until then.
        adaptive = Engine()
        found = speed.run_sampled_speed(adaptive, {"max_context": 1000}, prepared, protocol, 1, None, lambda m: None,
                                         adaptive=True)
        self.assertEqual(adaptive.seeds, [0, 1, 2] + list(range(3, rule["max_repetitions"] + 1)))
        self.assertEqual(found["cases"]["a"]["repetitions"], rule["max_repetitions"])
        self.assertEqual(found["adaptive"], {"target_se": rule["target_se"], "max_repetitions": rule["max_repetitions"]})
        even = Engine(uneven=False)
        speed.run_sampled_speed(even, {"max_context": 1000}, prepared, protocol, 1, None, lambda m: None, adaptive=True)
        self.assertEqual(even.seeds, [0, 1, 2])   # within the target once a second seed gives it an error
        current = status.build({**MEASURED, "sampled_speed": {**found, "decode_score": 1.0}, "speed": speed_part({})},
                               protocol)
        text = status.render(current)
        self.assertIn(f"repeated until each case's error reached {rule['target_se']:.0%} or {rule['max_repetitions']} "
                      "repetitions; largest case errors a ", text)

    def test_runs_repeat_sampled_cases_adaptively_only_on_request(self):
        from crit_eval import cli
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)
            seen = {}

            def sampled(*args, adaptive=False, **kwargs):
                seen.setdefault("adaptive", []).append(adaptive)
                return {"status": "unsupported", "reason": "fixture"}
            with patch.object(runner, "run_sampled_speed", sampled):
                for options in ({}, {"adaptive_sampled": True}, {"adaptive_sampled": True, "repetitions": 2}):
                    run_full(MOCK, "unused-model", data, data / "result.json", {"max_context": 128}, parts=("speed",),
                               warmups=0, log=lambda message: None, **options)
        # The default (one seed), the opt-in, and a fixed repetition count, which is never extended.
        self.assertEqual(seen["adaptive"], [False, True, False])
        parsed = {}
        with patch.object(cli, "_command", lambda args: parsed.update(vars(args)) or 0):
            cli.main(["run", "--adapter", "a.py", "--model", "m", "--data", "d", "--out", "o"])
            self.assertFalse(parsed["adaptive_sampled"])
            cli.main(["run", "--adapter", "a.py", "--model", "m", "--data", "d", "--out", "o", "--adaptive-sampled"])
            self.assertTrue(parsed["adaptive_sampled"])
        # A sampled decode repeated adaptively compares only with one repeated the same way.
        now = {"model_sha256": "m", "suite_sha256": "s", "protocol": CURRENT_PROTOCOL, "requirements": {"quality_mode": "speed"},
               "sampled_speed": {"status": "measured", "decode_score": 110.0, "sampling": {"temperature": 1.0},
                                 "adaptive": {"target_se": 0.03, "max_repetitions": 9}}}
        before = copy.deepcopy(now)
        before["sampled_speed"]["decode_score"] = 100.0
        self.assertAlmostEqual(status.changes(now, before)["decode_score"], 0.1)
        before["sampled_speed"]["adaptive"] = None
        self.assertIsNone(status.changes(now, before)["decode_score"])

    def test_the_decode_score_carries_its_standard_error_and_small_changes_read_as_noise(self):
        # Two cases of three repetitions: log spreads give each case's variance of its mean.
        found = metrics.score_error([[100.0, 110.0, 90.0], [200.0, 200.0, 200.0]])
        logs = [math.log(v) for v in (100.0, 110.0, 90.0)]
        mean = sum(logs) / 3
        self.assertAlmostEqual(found, math.sqrt(sum((x - mean) ** 2 for x in logs) / 2 / 3) / 2)
        self.assertIsNone(metrics.score_error([[100.0]]))
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as other:
            result, before = self.run_mock(directory), self.run_mock(other)
            sampled = result["sampled_speed"]
            self.assertIsNotNone(sampled["decode_se"])
            self.assertEqual(result["status"]["kpis"]["decode_sampled"]["standard_error"], sampled["decode_se"])
            # A change smaller than two standard errors of the difference is called noise.
            result["sampled_speed"]["decode_se"] = before["sampled_speed"]["decode_se"] = 0.03
            result["sampled_speed"]["decode_score"] = before["sampled_speed"]["decode_score"] * 1.02
            built = status.build(result, runner.load_json(runner.EVAL_DIR / "protocol.json"), before)
            self.assertAlmostEqual(built["baseline"]["decode_score_se"], math.sqrt(2) * 0.03)
            self.assertIn("within the noise: two standard errors are 8.5%", status.render(built))

    def test_prepare_freezes_the_models_own_sampling(self):
        from crit_core.text.generation import GenerationConfig
        self.assertEqual(prepare.sampled_settings(GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                                                   repetition_penalty=1.05)),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20})
        self.assertEqual(prepare.sampled_settings(GenerationConfig(do_sample=True)), {"temperature": 1.0})
        self.assertEqual(prepare.sampled_settings(GenerationConfig(temperature=0.6)), {"temperature": 1.0})
        self.assertEqual(prepare.sampling_source(GenerationConfig(do_sample=True, temperature=0.7)), "generation_config")
        self.assertEqual(prepare.sampling_source(GenerationConfig(temperature=0.6)), "protocol_default")
        self.assertEqual(prepare.sampling_source(GenerationConfig(do_sample=True, temperature=0.0)), "protocol_default")

    def test_only_a_well_formed_user_override_replaces_the_models_sampling(self):
        self.assertEqual(prepare.sampling_override("top_k=20, temperature=0.6,top_p=0.95"),
                         {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        self.assertEqual(prepare.sampling_override({"temperature": 1, "min_p": 0.05}), {"temperature": 1.0, "min_p": 0.05})
        for bad in ("top_p=0.9", "temperature=0", "temperature=0.6,top_k=2.5", "temperature=0.6,repetition_penalty=1.1",
                    "temperature=0.6,top_p=1.5", "temperature=0.6,min_p=1", "temperature", {"temperature": True}):
            with self.assertRaises(ValueError, msg=bad):
                prepare.sampling_override(bad)

    def test_a_user_override_is_recorded_and_labelled_and_not_compared_with_the_models_sampling(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as other:
            data = Path(directory)
            prepared = fixture(data)
            prepared.update(sampling={"temperature": 0.6, "top_k": 8}, sampling_source="override")
            (data / "prepared.json").write_text(json.dumps(prepared))
            config = {"max_context": 64, "bytes_per_pass": 1e6, "draft_bytes_per_step": 1e5}
            result = run_full(MOCK, "unused-model", data, data / "result.json", config, warmups=0, repetitions=2,
                                log=lambda message: None, bandwidth_gbs=1.0)
            self.assertEqual((result["sampled_speed"]["sampling"], result["sampled_speed"]["sampling_source"]),
                             ({"temperature": 0.6, "top_k": 8}, "override"))
            self.assertEqual(result["sampling_check"]["sampling_source"], "override")
            self.assertEqual(result["status"]["kpis"]["decode_sampled"]["sampling_source"], "override")
            self.assertIn("at the user's sampling override (temperature 0.6, top_k 8)", status.render(result["status"]))
            self.assertIn("temperature 0.6, top_k 8 (user override)", report.compare([data / "result.json"]))
            default = SampledSpeedTests.run_mock(self, other)
            self.assertIsNone(status.changes(result, default)["decode_score"])


class RunFolderAdapterTests(unittest.TestCase):
    def test_an_adapter_inside_a_crit_run_folder_is_refused(self):
        from crit_eval import cli
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run-1"
            (run / "candidates" / "c1" / "source").mkdir(parents=True)
            (run / "run.json").write_text("{}", encoding="utf-8")
            adapter = run / "candidates" / "c1" / "source" / "engine.py"
            adapter.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "inside the crit run folder .*--package DIR"):
                cli.refuse_run_adapter(str(adapter), "--adapter")
            outside = Path(directory) / "engine.py"
            outside.write_text("", encoding="utf-8")
            cli.refuse_run_adapter(str(outside), "--adapter")   # an engine outside crit keeps --adapter
            cli.refuse_run_adapter(None, "--adapter")


class StatusTests(unittest.TestCase):
    def run_mock(self, directory, device, exactness=None, **config):
        data = Path(directory)
        prepared = fixture(data)
        prepared["ceiling"] = {"matmul_flops_per_token": {"fp8": 1e8}, "attention_flops_per_pair": 0,
                               "recurrent_flops_per_token": 0, "kv_bytes_per_token": 0}
        (data / "prepared.json").write_text(json.dumps(prepared))
        config = {"max_context": 128, "bytes_per_pass": 1e6,
                  "draft_bytes_per_step": 1e5, **config}
        return run_full(MOCK, "unused-model", data, data / "result.json", config, warmups=0, repetitions=2,
                          log=lambda message: None, device=device, **({"exactness": exactness} if exactness else {}))

    def test_status_reports_gates_kpis_and_missing_inputs_without_a_verdict(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory, {"bandwidth_gbs": 1.0, "tflops": {"fp8": 1.0, "bf16": 1.0}},
                                   exactness="strict")
            current = result["status"]
            self.assertFalse({"verdict", "next"} & set(current))
            gates = {g["name"]: g["state"] for g in current["gates"]}
            # The run is judged in the strict setting (named; relaxed is the default), which requires the
            # speculative match: a gate rather than a note; the mock states no exactness levels, so the exactness gate
            # is left out (the checks hold it to the setting).
            # The fixture's prepared data predates the held-out prompts: generality is unmeasured, not failed.
            # The fixture samples 12 tokens, fewer than the sampling check judges (SampledSpeedTests run it).
            self.assertEqual(gates, {"coverage": "pass", "repeatable": "pass", "request_history": "pass",
                                     "prompt_cache": "unmeasured", "quality": "unmeasured", "sampling": "unmeasured",
                                 "capacity": "unmeasured", "retrieval": "unmeasured", "lower_context": "unmeasured",
                                 "concurrency": "unmeasured", "generality": "unmeasured",
                                 "host_quiet": "pass",   # the mock computes nothing on the host
                                 "speculative_match": "pass"})
            (match,) = [g for g in current["gates"] if g["name"] == "speculative_match"]
            self.assertEqual(match["detail"], "2/2 cases equal plain greedy")
            self.assertFalse([note for note in current["notes"] if note.startswith("speculative match reported")])
            self.assertIsNotNone(status.headline_decode(current["kpis"])["speed_of_light"])
            self.assertIsNotNone(current["kpis"]["ttft"]["fraction_of_floor"])
            self.assertIn("ttft", status.render(current))
            self.assertIsNone(current["kpis"]["perplexity"])
            self.assertIsNone(current["kpis"]["kl_divergence"])
            text = status.render(current)
            # The mock scores in process (development evidence) but the fixture's data holds no reference scores.
            self.assertIn("quality: the data holds no reference scores", text)
            self.assertNotIn("polished", text)
            # The stop-record shape is what `crit run ... stop` validates.
            # crit run's records, from a crit checkout beside this one or the installed crit, when there is one.
            for _folder in ("api", "kernels", "cli"): sys.path.insert(0, str(ROOT.parent / "crit" / _folder))
            try:
                from crit.run.records import headroom_record
            except ImportError:
                headroom_record = lambda *args: None
            account = current["stop_record_headroom"]
            self.assertEqual([row["kpi"] for row in account["kpis"]], ["decode", "prefill", "ttft"])
            headroom_record({"kpis": [{**row, "built": "fixture", "cause": "fixture"} for row in account["kpis"]]},
                            "search_exhausted")
            self.assertEqual([goal["kpi"] for goal in current["goals"]], ["decode", "prefill", "ttft"])
            self.assertIn("goals for the next candidate", text)
            self.assertIsNotNone(current["kpis"]["end_to_end"]["score"])
            self.assertIn("end-to-end", text)
            again = status.status_of(Path(directory) / "result.json", runner.load_json(runner.EVAL_DIR / "protocol.json"),
                                     Path(directory) / "result.json")
            self.assertEqual(again["baseline"]["decode_score"], 0.0)
            self.assertEqual(again["stop_record_headroom"]["kpis"][0]["start"],
                             again["stop_record_headroom"]["kpis"][0]["reached"])  # the baseline is the start

    def test_the_prefill_ceiling_takes_the_raw_tensor_core_rate_where_it_beats_the_gemm(self):
        with tempfile.TemporaryDirectory() as directory:
            gemm = self.run_mock(directory, {"bandwidth_gbs": 1.0, "tflops": {"fp8": 1.0, "bf16": 1.0}})
            raw = self.run_mock(directory, {"bandwidth_gbs": 1.0, "tflops": {"fp8": 1.0, "bf16": 1.0},
                                            "mma_tflops": {"fp8": 2.0, "bf16": 0.5}})
        # The fixture's arithmetic is all FP8: twice the rate halves the compute floor.
        compute = lambda result: result["headroom"]["ttft"]["cases"]["long"]["floor"]["compute_ms"]  # noqa: E731
        self.assertAlmostEqual(compute(gemm), 2 * compute(raw))
        self.assertEqual(raw["headroom"]["rates"], {"tflops": {"fp8": 2.0, "bf16": 1.0},
                                                    "sources": {"fp8": "raw MMA", "bf16": "cuBLASLt GEMM"}})
        self.assertEqual(raw["device"]["mma_tflops"], {"fp8": 2.0, "bf16": 0.5})
        # The result records the arithmetic it was priced on, and the ceilings by prompt activation format.
        self.assertEqual(raw["ceiling"]["matmul_flops_per_token"], {"fp8": 1e8})
        self.assertEqual(list(raw["headroom"]["activations"]["modes"]), ["bf16", "fp16_acc", "fp8", "stored", "pair"])
        self.assertTrue(any(m.startswith("prompt_activations from the adapter") for m in raw["headroom"]["missing"]))
        with tempfile.TemporaryDirectory() as directory:
            declared = self.run_mock(directory, {"bandwidth_gbs": 1.0, "tflops": {"fp8": 1.0, "bf16": 1.0}},
                                     prompt_activations="bf16")
        self.assertEqual(declared["headroom"]["activations"]["declared"]["label"], "fp8 bf16")
        self.assertIsNone(declared["headroom"]["activations"]["declared"]["state"])   # quality not scored
        room = {**raw["headroom"], "prefill": {"score": 800.0, "ceiling_score": 1000.0, "fraction_of_ceiling": 0.8,
                                               "cases": {}}}
        text = status.render(status.build({**raw, "headroom": room}, runner.load_json(runner.EVAL_DIR / "protocol.json")))
        self.assertIn("80% of its compute ceiling 1,000 (at fp8 2 TFLOPS raw MMA, bf16 1 TFLOPS cuBLASLt GEMM)", text)

    def test_an_adapters_wider_draft_is_opened_after_its_engine_for_its_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory, {"bandwidth_gbs": 1.0, "tflops": {"fp8": 1.0, "bf16": 1.0}},
                                   wider_draft={"width": 6, "config": {"draft_tokens": 6}})
        wider = result["speed"]["wider_draft"]
        self.assertEqual((wider["width"], wider["engine_width"], wider["config"]), (6, 6, {"draft_tokens": 6}))
        self.assertEqual(set(wider["cases"]), {"short", "long"})
        self.assertIn("wider_draft", result["timing"]["parts"])
        self.assertEqual(result["headroom"]["projection"]["probed_width"], 6)
        self.assertEqual(len(result["headroom"]["cases"]["short"]["tokens_by_width"]), 7)

    def test_run_sets_its_own_drift_budget_and_can_require_the_speculative_match(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)
            config = {"max_context": 128}
            budget = {"ppl_ratio_max": 1.5, "kld_mean_max": 1.0, "kld_p99_max": 10.0}
            result = run_full(MOCK, "unused-model", data, data / "result.json", config, warmups=0, repetitions=2,
                                log=lambda message: None, quality_budget=budget, speculative_match="reported")
            # crit eval reference judges the quality sets by the run's budget (QualityTests); a run that names no
            # quality mode judges in speed, and one that names no exactness setting in relaxed, which keeps the
            # speculative match the run chose.
            self.assertEqual(result["requirements"], {"quality_budget": budget, "exactness": "relaxed",
                                                      "speculative_match": "reported", "quality_mode": "speed"})
            self.assertNotIn("speculative_match", {g["name"] for g in result["status"]["gates"]})
            # strict judges the speculative match required whatever the run chose (protocol
            # speculative_match.settings).
            result = run_full(MOCK, "unused-model", data, data / "strict.json", config, warmups=0, repetitions=2,
                              log=lambda message: None, quality_budget=budget, speculative_match="reported",
                              exactness="strict")
            self.assertEqual(result["requirements"], {"quality_budget": budget, "exactness": "strict",
                                                      "speculative_match": "required", "quality_mode": "speed"})
            gates = {g["name"]: g["state"] for g in result["status"]["gates"]}
            self.assertEqual(gates["speculative_match"], "pass")
            # The old flag's values are refused as the setting, naming the new field.
            with self.assertRaisesRegex(SystemExit, "now speculative_match"):
                run_full(MOCK, "unused-model", data, data / "old.json", config, warmups=0, repetitions=1,
                         log=lambda message: None, exactness="required")
            with self.assertRaises(SystemExit):
                run_full(MOCK, "unused-model", data, data / "bad.json", config, warmups=0, repetitions=1,
                           log=lambda message: None, quality_budget={"kld_max": 1.0})

    def test_the_speculative_match_runs_on_the_loaded_engine_when_it_decodes_plain_greedy(self):
        opened = []
        original = adapters.open_engine

        def counting(module, model, config, speculative, context_tokens=None, **options):
            opened.append(speculative)
            return original(module, model, config, speculative, context_tokens, **options)
        runner.open_engine = speed.open_engine = counting
        try:
            with tempfile.TemporaryDirectory() as directory:
                data = Path(directory)
                fixture(data)
                for plain, engine, opens in ((True, "shared", [True]), (False, "separate", [True, False])):
                    opened.clear()
                    result = run_full(MOCK, "unused-model", data, data / "result.json",
                                        {"max_context": 128, "plain": plain}, parts=("speed", "speculative_match"),
                                        warmups=0, repetitions=2, log=lambda message: None,
                                        speculative_match="required")
                    self.assertEqual(opened, opens)
                    self.assertEqual(result["speculative_match"]["engine"], engine)
                    self.assertTrue(result["speculative_match"]["identical"])
                    # Plain decoding is one target pass per token, whichever engine ran it.
                    self.assertGreater(result["speculative_match"]["step_ms"], 0)
        finally:
            runner.open_engine = speed.open_engine = original

    def test_a_disturbed_device_stops_the_round(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)
            config = {"max_context": 128, "disturbed": True}
            result = run_full(MOCK, "unused-model", data, data / "result.json", config, warmups=0, repetitions=2,
                                log=lambda message: None)
            self.assertEqual(result["aborted"]["reason"], "disturbed")
            self.assertIn("speed short: decode varied", result["aborted"]["detail"])
            self.assertNotIn("status", result)
            self.assertNotIn("quality", result)  # nothing after the disturbed case is measured
            self.assertEqual(json.loads((data / "result.json").read_text())["aborted"], result["aborted"])
            protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
            with self.assertRaises(SystemExit):
                status.status_of(data / "result.json", protocol)
            kept = run_full(MOCK, "unused-model", data, data / "kept.json", config, warmups=0, repetitions=2,
                              log=lambda message: None, abort_disturbed=False)
            self.assertNotIn("aborted", kept)
            self.assertIn("status", kept)

    def test_a_result_of_another_major_version_keeps_its_stored_status(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps({**MEASURED, "protocol": "crit-eval-v5"}), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "measured with crit-eval-v5; its status is the one stored in it"):
                status.status_of(path, protocol)

    def test_differences_from_plain_greedy_fail_only_when_the_speculative_match_is_required(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        exact = {"cases": {"a": {"identical": False, "first_difference": 7}}}
        base = {**MEASURED, "engine": {"speculative": True},
                "speed": speed_part({"a": {}})}
        reported = status.build({**base, "speculative_match": {**exact, "mode": "reported"}}, protocol)
        self.assertNotIn("speculative_match", [g["name"] for g in reported["gates"]])
        self.assertIn("a differs at token 7; the quality budget judges the output", reported["notes"][0])
        required = status.build({**base, "requirements": {"exactness": "strict", "speculative_match": "required",
                                                          "quality_mode": "preserve"},
                                 "speculative_match": {**exact, "mode": "required"}}, protocol)
        self.assertEqual({g["name"]: g["state"] for g in required["gates"]}["speculative_match"], "fail")
        # A result from before the setting recorded the check as exactness: read and judged the same.
        old = status.build({**base, "requirements": {"exactness": "required", "quality_mode": "preserve"},
                            "exactness": {**exact, "mode": "required"}}, protocol)
        self.assertEqual({g["name"]: g["state"] for g in old["gates"]}["speculative_match"], "fail")

    def test_end_to_end_score_is_a_fact_and_gaps_carry_no_end_to_end_gain(self):
        speed = {"cases": {
            "short": {"status": "measured", "output_tokens": 101, "ttft_ms": 10.0, "decode_tps": 200.0},
            "long": {"status": "measured", "output_tokens": 101, "ttft_ms": 3000.0, "decode_tps": 200.0}}}
        ttft = {"cases": {"short": {"floor": {"total_ms": 5.0}}, "long": {"floor": {"total_ms": 1000.0}}}}
        e2e = headroom.end_to_end_summary(speed, ttft, 200.0, 250.0)
        self.assertAlmostEqual(e2e["score"], ((101000 / 510) * (101000 / 3500)) ** 0.5)
        self.assertAlmostEqual(e2e["ceiling_score"], ((101000 / 405) * (101000 / 1400)) ** 0.5)
        self.assertFalse(hasattr(headroom, "end_to_end_gains"))

    def test_goals_take_every_kpi_to_its_limit_with_the_share_reached(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        room = {"projection": {"ceiling_score": 250.0, "fraction_of_ceiling": 0.88},
                "prefill": {"score": 5000.0, "ceiling_score": 14000.0, "fraction_of_ceiling": 5 / 14, "cases": {}},
                "ttft": {"score_ms": 300.0, "floor_ms": 200.0, "fraction_of_floor": 2 / 3, "cases": {}},
                "gaps": [{"kpi": "prefill", "name": "prefill", "projected_gain": 1.8}],
                "missing": []}
        result = {**MEASURED, "engine": {"speculative": False}, "headroom": room,
                  "speed": speed_part({"a": {}}, decode_score=180.0, complete=True),
                  "sampled_speed": speed_part({"a": {}}, status="measured", decode_score=220.0, complete=True)}
        current = status.build(result, protocol)
        changes = {goal["kpi"]: round(goal["change"], 3) for goal in current["goals"]}
        self.assertEqual(changes, {"decode": round(250 / 220 - 1, 3), "prefill": 1.8, "ttft": round(200 / 300 - 1, 3)})
        shares = {goal["kpi"]: round(goal["fraction_of_limit"], 3) for goal in current["goals"]}
        self.assertEqual(shares, {"decode": 0.88, "prefill": round(5 / 14, 3), "ttft": round(2 / 3, 3)})
        text = status.render(current)
        # Eval states the goals; the run's priority rule orders them.
        self.assertIn("goals for the next candidate: each KPI to its physical limit (crit-eval states them; the run orders "
                      "them)", text)
        self.assertIn("prefill  5,000 -> 14,000 tok/s (+180%; 36% of its limit)", text)
        self.assertIn("ttft     300 -> 200 ms (-33%; 67% of its limit)", text)
        self.assertNotIn("end to end", text)  # older results' end-to-end gains are not shown
        self.assertNotIn("end_to_end_gain", current["gaps"][0])

    def test_every_kpi_has_its_noise_and_a_baseline_change_inside_it_is_marked(self):
        sample = lambda decode, prefill: {"decode_tps": decode, "prefill_tps": prefill, "ttft_ms": 10.0,  # noqa: E731
                                          "request_ms": 100.0, "output_tokens": 8}
        speed = {"cases": {"long": {"status": "measured", "samples": [sample(100, 1000), sample(104, 1040)]},
                           "chat": {"status": "measured", "samples": [sample(50, 200), sample(50, 200)]}}}
        found = headroom.noise(speed, ["long"])
        self.assertAlmostEqual(found["prefill"], 40 / 1020)   # the prefill cases alone
        self.assertIsNone(headroom.noise(speed, ["long", "missing"])["prefill"])
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")

        def result(prefill, context_ttft):
            noise = {"decode": 0.01, "prefill": 0.05, "ttft": 0.02, "context_decode": 0.01, "context_ttft": 0.05}
            room = {"prefill": {"score": prefill, "ceiling_score": 2000.0, "fraction_of_ceiling": prefill / 2000,
                                "cases": {}},
                    "gaps": [{"kpi": "prefill", "name": "prefill at its compute ceiling", "projected_gain": 1.0}],
                    "noise": noise, "missing": [],
                    "context": {"decode": {"score": 100.0}, "ttft": {"score_ms": context_ttft}}}
            return {**MEASURED, "engine": {"speculative": False}, "headroom": room,
                    "context": {"tokens": 4096, "decode_text": {"source": "generated"}},
                    "speed": speed_part({"a": {}}, decode_score=90.0, ttft_score_ms=10.0, complete=True)}
        current = status.build(result(1020.0, 1000.0), protocol, result(1000.0, 1300.0))
        self.assertEqual(current["kpis"]["prefill"]["noise"], 0.05)
        self.assertEqual(current["gaps"][0]["noise"], 0.05)
        self.assertEqual(current["baseline"]["noise"]["context_ttft"], 0.05)
        text = status.render(current)
        self.assertIn("+100% prefill score (noise 5.0%)", text)
        self.assertIn("prefill +2.0% (within the noise: spread 5.0%)", text)   # a 2% change inside a 5% spread
        self.assertIn("context ttft +30.0%,", text)   # 30% faster first tokens: outside it

    def test_status_reports_each_kpi_against_its_limit_and_no_classification(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        room = {"step_ms": 10.5, "pass_floor_ms": 10.0, "pass_efficiency": 10 / 10.5,
                "projection": {"ceiling_score": 100.0, "fraction_of_ceiling": 0.9, "speed_of_light_score": 95.0},
                "prefill": {"score": 800.0, "ceiling_score": 1000.0, "fraction_of_ceiling": 0.8, "cases": {}},
                "ttft": {"score_ms": 100.0, "floor_ms": 80.0, "fraction_of_floor": 0.8, "cases": {}},
                "gaps": [{"kpi": "decode", "name": "a term", "projected_gain": 0.1}], "missing": []}
        quality = {"status": "scored", "passed": True, "sets": {"conversations": {
            "passed": True, "failures": [], "kld_mean": 1e-5, "kld_p99": 1e-4, "ppl_ratio": 1.0, "top1_agreement": 1.0}}}
        result = {**MEASURED, "engine": {"speculative": False}, "headroom": room, "quality": quality,
                  "speed": speed_part({"a": {}}, decode_score=120.0, complete=True),
                  "sampled_speed": speed_part({"a": {}}, status="measured", decode_score=90.0, complete=True,
                                              sampling={"temperature": 1.0}, sampling_source="protocol_default")}
        current = status.build(result, protocol)
        self.assertFalse({"verdict", "meaning", "next"} & set(current))
        self.assertEqual(current["gaps"], [{"kpi": "decode", "name": "a term", "projected_gain": 0.1, "noise": None}])
        text = status.render(current)
        self.assertIn("decode   90.0 tok/s at the protocol's default sampling (temperature 1.0), 90% of its ceiling "
                      "100.0", text)
        # The greedy suite's decode is shown as a comparison, never as a speed.
        self.assertIn("greedy   120.0 tok/s at temperature 0, comparison only, never a speed", text)
        self.assertIn("prefill  800 tok/s, 80% of its compute ceiling 1,000", text)
        self.assertNotIn("next step", text)
        self.assertEqual(current["stop_record_headroom"]["kpis"][0], {"kpi": "decode", "start": None, "reached": 90.0,
                                                                      "limit": 100.0, "built": "", "cause": ""})
        # A plain engine's ceiling is one token per pass at its floor, not a drafter's.
        room["projection"] = {"basis": "one token per pass", "ceiling_score": 100.0, "fraction_of_ceiling": 0.9}
        plain = status.build(result, protocol)
        self.assertEqual(plain["goals"][0]["limit"], 100.0)
        self.assertIn("90% of its ceiling 100.0 (one token per model pass at its bandwidth floor)", status.render(plain))
        # Without a sampled suite decode is unmeasured: the greedy score is no speed, sets no goal and no stop record.
        greedy_only = status.build({key: value for key, value in result.items() if key != "sampled_speed"}, protocol)
        self.assertIsNone(greedy_only["kpis"]["decode_sampled"])
        self.assertEqual(greedy_only["kpis"]["decode_greedy"]["comparison_only"], status.GREEDY_COMPARISON_ONLY)
        self.assertIsNone(greedy_only["goals"][0]["score"])
        self.assertIsNone(greedy_only["stop_record_headroom"]["kpis"][0]["reached"])
        self.assertIsNone(greedy_only["kpis"]["end_to_end"]["score"])
        text = status.render(greedy_only)
        self.assertIn("decode   unmeasured: no sampled decode (the sampled suite did not run)", text)
        self.assertIn("greedy   120.0 tok/s at temperature 0, comparison only, never a speed", text)
        self.assertNotIn("decode   120.0", text)

    def test_noise_is_the_spread_of_per_repetition_scores(self):
        def sample(tps, warmup=False):
            return {"decode_tps": tps, "ttft_ms": 10.0, "request_ms": 1000.0 / tps * 100 + 10, "output_tokens": 101,
                    "warmup": warmup}
        speed = {"cases": {"a": {"status": "measured", "samples": [sample(50, True), sample(95), sample(100), sample(105)]}}}
        self.assertAlmostEqual(headroom.noise(speed)["decode"], 0.1)
        self.assertIsNone(headroom.noise({"cases": {"a": {"status": "measured", "samples": [sample(100)]}}})["decode"])

    def test_pinned_continuation_makes_every_engine_decode_the_same_text(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            prepared = fixture(data)
            config = {"max_context": 128}
            pinned = pin.pin(MOCK, "unused-model", data, config, log=lambda message: None)
            self.assertEqual(set(pinned["cases"]), {"short", "long"})
            self.assertEqual(pinned["sha256"], pin.continuation_sha256(pinned["cases"]))
            with self.assertRaises(SystemExit):  # one pinned text per data directory
                pin.pin(MOCK, "unused-model", data, config, log=lambda message: None)
            result = run_full(MOCK, "unused-model", data, data / "result.json", config, warmups=0, repetitions=2,
                                log=lambda message: None, parts=("speed", "speculative_match"))
            speed = result["speed"]
            self.assertEqual(speed["decode_text"], {"source": "pinned", "sha256": pinned["sha256"],
                                                    "pinned_by": pinned["engine"]})
            # Two repetitions, a third when the mock's timings happened to disagree (protocol speed.extra_repetition).
            self.assertIn(len(speed["cases"]["short"]["samples"]), (2, 3))
            self.assertTrue(speed["cases"]["short"]["repeatable"])
            # The prompt's first request is the first free generation, before the replays.
            self.assertTrue(speed["cases"]["short"]["first_request"]["decode_tps"])
            self.assertIn(f"decode measured on the pinned continuation {pinned['sha256'][:12]}", result["status"]["notes"])
            free = run_full(MOCK, "unused-model", data, data / "free.json", {**config, "replay": False}, warmups=0,
                              repetitions=1, log=lambda message: None, parts=("speed",))
            self.assertEqual(free["speed"]["decode_text"]["source"], "generated")
            compared = status.changes(free, result)
            self.assertTrue(compared["decode_text_differs"])
            self.assertIsNone(compared["greedy_decode_score"])  # different greedy texts are not compared
            # The decode KPI is the sampled one from v7: same sampling, so it compares.
            self.assertIsNotNone(compared["decode_score"])
            self.assertIn("decoded different texts", report.compare([data / "result.json", data / "free.json"]))
            stored = json.loads((data / pin.CONTINUATIONS).read_text())
            stored["cases"]["short"][0] += 1
            (data / pin.CONTINUATIONS).write_text(json.dumps(stored))
            with self.assertRaises(SystemExit):  # tampered text no longer matches its identity
                pin.load_continuations(data, prepared)

    def test_replay_must_emit_the_pinned_continuation(self):
        class Wrong:
            def replay(self, prompt, continuation, on_tokens):
                tokens = list(continuation)
                tokens[3] += 1
                on_tokens(tokens)
                return {"tokens": tokens, "rounds": 1}
        with self.assertRaises(RuntimeError):
            timing.timed_replay(Wrong(), [1, 2], [5, 6, 7, 8, 9])

    def test_paired_runs_alternate_the_order_and_report_ratios(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)
            config = {"max_context": 128}
            result = ab.run_ab(MOCK, config, MOCK, {**config, "draft_tokens": 2}, "unused-model", data, data / "ab.json",
                               rounds=2, warmups=0, repetitions=1, log=lambda message: None)
            self.assertEqual([row["order"] for row in result["rounds"]], [["a", "b"], ["b", "a"]])
            self.assertEqual(len(result["paired"]["decode_score"]["ratios"]), 2)
            self.assertIn("B vs A decode", ab.render(result))
            self.assertTrue((data / "ab.json").is_file())

    def test_paired_runs_keep_the_adapters_model_between_rounds_and_release_it_once(self):
        # An adapter that keeps host-side weights in the process for its next engine of the model (as Core's does for
        # a crit package): ab builds both engines again every round, the weights once, and frees them after the last.
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)
            events = data / "events.txt"
            adapter = data / "keeping" / "adapter.py"
            adapter.parent.mkdir()
            adapter.write_text(
                "from crit_eval.examples.mock_adapter import create_eval_engine as mock\n"
                f"EVENTS = {str(events)!r}\n"
                "KEPT = []\n\n\n"
                "def note(line):\n"
                "    with open(EVENTS, 'a', encoding='utf-8') as out:\n"
                "        out.write(line + chr(10))\n\n\n"
                "def create_eval_engine(context):\n"
                "    if not KEPT:\n"
                "        KEPT.append('weights')\n"
                "        note('built')\n"
                "    note('opened')\n"
                "    return mock(context)\n\n\n"
                "def release():\n"
                "    KEPT.clear()\n"
                "    note('released')\n", encoding="utf-8")
            config = {"max_context": 128}
            result = ab.run_ab(adapter, config, adapter, {**config, "draft_tokens": 2}, "unused-model", data,
                               data / "ab.json", rounds=2, warmups=0, repetitions=1, log=lambda message: None)
            self.assertEqual(events.read_text(encoding="utf-8").split(),
                             ["built", "opened", "opened", "opened", "opened", "released"])
            self.assertTrue(all(row[key]["load_seconds"] >= 0 for row in result["rounds"] for key in ("a", "b")))
            self.assertIn("loaded in", ab.render(result))

    def test_declared_native_libraries_are_hashed_into_the_result(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libengine.so"
            library.write_bytes(b"native bytes")
            identity = adapters.native_identity({"native_libraries": [str(library), str(Path(directory) / "missing.so")]})
            self.assertEqual(identity[0]["sha256"], hashlib.sha256(b"native bytes").hexdigest())
            self.assertEqual(identity[0]["bytes"], 12)
            self.assertIn("error", identity[1])
            # Neither the stored paths nor the error message name the directory the libraries were in.
            self.assertEqual([e["path"] for e in identity], [crit_eval.portable_path(library),
                                                             crit_eval.portable_path(Path(directory) / "missing.so")])
            self.assertNotIn(Path(directory).name, identity[1]["error"])

    def test_portable_paths_name_no_user(self):
        anchor = Path(ROOT.anchor)
        home = anchor / "home" / "tester"  # outside the checkout, which may hold the temporary directory
        with patch.object(crit_eval.Path, "home", return_value=home):
            for path, stored in ((ROOT / "crit_eval" / "examples" / "mock_adapter.py", "crit_eval/examples/mock_adapter.py"),
                                 (home / "engines" / "adapter.py", "~/engines/adapter.py"),
                                 (anchor / "Users" / "someone" / "build" / "libengine.so", "libengine.so"),
                                 (anchor / "mnt" / "c" / "Users" / "someone" / "adapter.py", "adapter.py"),
                                 (anchor / "home" / "someone" / "cuda" / "bin" / "nvcc", "nvcc"),
                                 (anchor / "usr" / "local" / "cuda-13.1" / "bin" / "nvcc",
                                  (anchor / "usr" / "local" / "cuda-13.1" / "bin" / "nvcc").as_posix()),
                                 (None, None)):
                with self.subTest(path=path):
                    self.assertEqual(crit_eval.portable_path(path), stored)

    def test_missing_device_ceilings_are_listed_as_missing_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory, None)
            current = result["status"]
            self.assertTrue(any("device bandwidth" in m for m in current["missing"]))


def safetensors_model(directory, shapes, config):
    """A model directory with config.json and one safetensors file of zero-filled BF16 tensors."""
    offset, tensors = 0, {}
    for name, shape in shapes.items():
        size = 2 * math.prod(shape)
        tensors[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    model = Path(directory)
    write_safetensors(model / "model.safetensors", tensors)
    (model / "config.json").write_text(json.dumps(config))
    return model


# 8,192 + 128,000 bytes read on every pass, 16,384 of experts, 128,000 of embedding rows, 32,768 of vision tower.
SHAPES = {"model.embed_tokens.weight": (1000, 64), "model.layers.0.self_attn.q_proj.weight": (64, 64),
          "model.layers.0.mlp.experts.0.up_proj.weight": (128, 64), "model.visual.blocks.0.mlp.fc1.weight": (256, 64),
          "lm_head.weight": (1000, 64)}
RESIDENT = 64 * 64 * 2 + 1000 * 64 * 2
# Two full-attention layers of one KV head of 8: 32 elements, 32 bytes per token at FP8.
DENSE = {"num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
         "max_position_embeddings": 32768}


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.settings = runner.load_json(runner.EVAL_DIR / "protocol.json")["context"]
        self.overhead = context.GIB + int(self.settings["reserve_gib"] * context.GIB)  # headroom and reserve

    def test_the_context_line_names_its_scores_geometric_means_and_each_points_value(self):
        # The curve's decode and first-token scores are geometric means over its points; a summary that quoted one as
        # the longest point's value overstated it (32k and 200k: 105 s against 478 s at 200k). Each point is named.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        points = {"32768": {"context": 32768, "decode_tps": 110.9, "ttft_ms": 23141.0},
                  "200000": {"context": 200000, "decode_tps": 48.8, "ttft_ms": 478234.0}}
        room = {"prefill": {"score": 1530.7, "ceiling_score": None, "fraction_of_ceiling": None, "cases": {},
                            "missing": ["device GEMM rates (--device)"]},
                "gaps": [], "missing": [], "noise": {},
                "context": {"decode": {"score": 73.6}, "ttft": {"score_ms": 105196.0}, "points": points}}
        result = {**MEASURED, "engine": {"speculative": False}, "headroom": room,
                  "context": {"tokens": 200000, "source": "given", "decode_text": {"source": "generated"}},
                  "speed": speed_part({"a": {}}, decode_score=90.0, ttft_score_ms=10.0, complete=True)}
        text = status.render(status.build(result, protocol))
        self.assertIn("sampled decode 73.6 tok/s geometric mean over 2 points (32,768 110.9, 200,000 48.8)", text)
        self.assertIn("first token 105,196 ms geometric mean over 2 points (32,768 23,141 ms, 200,000 478,234 ms)", text)
        # A prefill without a device's rates says why its ceiling is unpriced, where it printed nothing.
        self.assertIn("prefill  1,531 tok/s, its compute ceiling unpriced: no device GEMM rates (--device)", text)

    def test_max_context_is_the_smaller_of_the_model_and_device_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            model = safetensors_model(directory, SHAPES, DENSE)
            device = {"device": "fixture gpu", "memory_free_bytes": self.overhead + RESIDENT + 32 * 20000}
            value = context.max_context(model, device, context.GIB, self.settings)
            self.assertEqual(value["kv_bytes_per_token"], 32)
            self.assertEqual(value["device_limit"], 20000 // 1024 * 1024)
            self.assertEqual((value["tokens"], value["bound"]), (19456, "device"))
            basis = value["basis"]
            self.assertEqual(basis["resident_weight_bytes"], RESIDENT)  # embedding rows, experts and vision stay out
            self.assertEqual((basis["expert_bytes"], basis["embedding_bytes"]), (128 * 64 * 2, 1000 * 64 * 2))
            self.assertEqual(basis["expert_bytes_in_device_memory_at_max"], 128 * 64 * 2)
            self.assertIn("19,456 tokens (device bound)", context.render(value))
            (model / "config.json").write_text(json.dumps({**DENSE, "max_position_embeddings": 8192}))
            value = context.max_context(model, device, context.GIB, self.settings)
            self.assertEqual((value["tokens"], value["bound"]), (8192, "model"))
            tight = {"memory_free_bytes": self.overhead + RESIDENT - 1}
            value = context.max_context(model, tight, context.GIB, self.settings)
            self.assertIsNone(value["tokens"])
            self.assertEqual(value["device_limit"], 0)
            self.assertIn("do not fit", value["reason"])
            value = context.max_context(model, {}, context.GIB, self.settings)
            self.assertIsNone(value["tokens"])
            self.assertIn("free device memory (re-run crit eval probe)", value["missing"])

    def test_crits_engine_spec_prices_the_kv_and_the_held_matrices_and_the_protocol_keeps_its_precision(self):
        # crit's EngineSpec of the engine (crit_core.spec): its KV pools' elements a token replace the config's count
        # (priced at the protocol's KV precision, Eval's rule), and its projections' held bytes of the 16-bit target
        # matrices replace their stored bytes in the resident weights
        with tempfile.TemporaryDirectory() as directory:
            model = safetensors_model(directory, SHAPES, DENSE)
            device = {"device": "fixture gpu", "memory_free_bytes": self.overhead + RESIDENT + 32 * 20000}
            plain = context.max_context(model, device, context.GIB, self.settings)
            self.assertIsNone(plain["basis"]["sized_by"])
            spec = {"values": {"kv_elements_per_token": {"value": 8, "source": "resolved", "by": "a-model"},
                               "held_matrix_bytes": {"value": 1000, "source": "resolved", "by": "projections"},
                               "stored_matrix_bytes": {"value": 3000, "source": "resolved", "by": "projections"}}}
            value = context.max_context(model, device, context.GIB, self.settings, spec=spec)
            element = float(self.settings["kv_bytes_per_element"])
            self.assertEqual(value["kv_bytes_per_token"], int(round(8 * element)))
            self.assertEqual(value["basis"]["resident_weight_bytes"], RESIDENT - 2000)
            self.assertEqual(value["basis"]["sized_by"], ["held_matrix_bytes", "kv_elements_per_token",
                                                          "stored_matrix_bytes"])
            self.assertEqual(context.spec_prices({"kv_elements_per_token": 8}), {"kv_elements_per_token": 8})
            self.assertEqual(context.spec_prices(None), {})
            where = context.placement(model, device, context.GIB, context.GIB, self.settings, 1024, spec=spec)
            self.assertEqual(where["kv_bytes_per_token"] if "kv_bytes_per_token" in where else
                             value["kv_bytes_per_token"], int(round(8 * element)))

    def test_a_companion_drafter_is_kept_out_of_the_kv_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("target", "drafter"):
                (Path(directory) / name).mkdir()
            model = safetensors_model(Path(directory) / "target", SHAPES, DENSE)
            # A DFlash-style drafter: its layers and fc, the target's head for its logits, an embedding left out.
            drafter = safetensors_model(Path(directory) / "drafter", {"layers.0.fc.weight": (64, 64 * 50),
                                                                      "embed_tokens.weight": (1000, 64)}, {})
            found = context.companion_drafter_bytes(drafter, model)
            self.assertEqual(found, {"weight_bytes": 64 * 64 * 50 * 2, "pass_bytes": 64 * 64 * 50 * 2 + 1000 * 64 * 2})
            device = {"device": "fixture gpu", "memory_free_bytes": self.overhead + RESIDENT + 32 * 20000}
            value = context.max_context(model, device, context.GIB, self.settings, drafters=[drafter])
            # 409,600 drafter bytes leave 32 x 7,200 for the cache: 7,168 tokens at the 1,024 granularity
            self.assertEqual((value["tokens"], value["bound"]), (7168, "device"))
            self.assertEqual(value["basis"]["companion_drafter_bytes"], 64 * 64 * 50 * 2)
            self.assertIn("companion drafters", context.render(value))
            value = context.max_context(model, device, context.GIB, self.settings, drafters=[Path(directory) / "none"])
            self.assertIsNone(value["tokens"])
            self.assertTrue(any("companion drafter" in row for row in value["missing"]))

    def test_the_requested_context_caps_the_max_context_and_says_when_it_cannot_be_served(self):
        import crit_eval
        self.assertEqual(crit_eval.DEFAULT_CONTEXT_TOKENS, 200000)
        with tempfile.TemporaryDirectory() as directory:
            model = safetensors_model(directory, SHAPES, DENSE)
            device = {"device": "fixture gpu", "memory_free_bytes": self.overhead + RESIDENT + 32 * 20000}
            value = context.max_context(model, device, context.GIB, self.settings, requested=16384)
            self.assertEqual((value["tokens"], value["bound"], value["requested"], value["note"]),
                             (16384, "requested", 16384, None))
            self.assertIn("requested    16,384 tokens", context.render(value))
            value = context.max_context(model, device, context.GIB, self.settings, requested=262144)
            self.assertEqual((value["tokens"], value["bound"]), (19456, "device"))
            self.assertIn("the requested 262,144 tokens exceed the 19,456 tokens whose KV cache fits the device",
                          value["note"])
            (model / "config.json").write_text(json.dumps({**DENSE, "max_position_embeddings": 8192}))
            value = context.max_context(model, device, context.GIB, self.settings, requested=262144)
            self.assertEqual((value["tokens"], value["bound"]), (8192, "model"))
            self.assertIn("exceed the model's 8,192 positions", value["note"])
            requirement = long_context.context_requirement(model, device, None, context.GIB, self.settings, 4096)
            self.assertEqual((requirement["tokens"], requirement["bound"], requirement["source"]), (4096, "requested", "computed"))
            given = long_context.context_requirement(model, device, 8192, context.GIB, self.settings,
                                               basis={"requested": 262144, "bound": "model", "note": "clamped"})
            self.assertEqual((given["tokens"], given["source"], given["requested"], given["bound"]),
                             (8192, "given", 262144, "model"))

    def test_placement_names_the_scenario_the_tiers_and_each_expert_source_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            shapes = {**SHAPES, **{f"model.layers.0.mlp.experts.{i}.up_proj.weight": (128, 64) for i in range(1, 4)}}
            model = safetensors_model(directory, shapes, {**DENSE, "num_experts": 4, "num_experts_per_tok": 1})
            expert, ram = 128 * 64 * 2, 2 * context.GIB
            settings = {**self.settings, "reserve_gib": 0}   # no reserve to lend: the cache gets what the KV cache leaves
            # The KV cache of 8,192 tokens and one of the four experts fit the device; three experts stay off it.
            rates = {"bandwidth_gbs": 1000, "host_memory_gbs": {"read": 50},
                     "host_to_device_gbs": {"pinned": {"1048576": 10, "268435456": 25}}}
            device = {**rates, "memory_free_bytes": context.GIB + RESIDENT + 32 * 8192 + expert,
                      "host_memory_total_bytes": ram + 10 ** 9}
            found = context.placement(model, device, context.GIB, ram, settings, 8192)
            self.assertEqual((found["scenario"], found["number"]), ("sparse_device_host", 2))
            self.assertEqual((found["bytes"]["experts_on_device"], found["bytes"]["experts_off_device"]), (expert, 3 * expert))
            self.assertEqual(found["lookup_tables"], {"bytes": 1000 * 64 * 2, "tier": "host"})
            self.assertEqual((found["active_expert_bytes_per_token"], found["missed_expert_bytes_per_token"]),
                             (expert, 3 * expert // 4))
            self.assertEqual(found["rates_gbs"]["link"], 25)   # pinned copies at the largest size timed
            floors = found["plain_pass_floor_ms"]
            self.assertAlmostEqual(floors["device"], (RESIDENT + expert) / 1e9)
            self.assertAlmostEqual(floors["link"], max((RESIDENT + expert // 4) / 1e9, 3 * expert / 4 / 25e6))
            self.assertAlmostEqual(floors["cpu"], max((RESIDENT + expert // 4) / 1e9, 3 * expert / 4 / 50e6))
            # Split between the CPU and the link, the misses still read host memory at 50 GB/s at most, not 75.
            self.assertAlmostEqual(floors["split"], max((RESIDENT + expert // 4) / 1e9, 3 * expert / 4 / 50e6))
            self.assertIn("together at most its 50 GB/s read", context.render_placement(found))
            self.assertIn("even routing is the pessimistic case", context.render_placement(found))
            self.assertEqual(found["expert_cache_bytes"], expert)
            self.assertIn("misses computed on the CPU", context.render_placement(found))
            # With the probe's CPU expert lane, the CPU prices misses at the lane's rate (here below the read rate),
            # and the split at the lane and the link measured together.
            lane = {"tokens_1": 20, "tokens_3": 15, "tokens_8": 9, "with_link_cpu": 12, "with_link_link": 22}
            laned = context.placement(model, {**device, "host_expert_gbs": lane}, context.GIB, ram, settings, 8192)
            floors = laned["plain_pass_floor_ms"]
            self.assertAlmostEqual(floors["cpu"], max((RESIDENT + expert // 4) / 1e9, 3 * expert / 4 / 20e6))
            self.assertAlmostEqual(floors["split"], max((RESIDENT + expert // 4) / 1e9, 3 * expert / 4 / 34e6))
            self.assertIn("CPU expert lane (integer block rows): 20 / 15 / 9 GB/s", context.render_placement(laned))
            # A probe that measured the turn from the device to the host and back adds one a routed layer to the
            # floors with misses on the CPU (its rows wait for the host's answer); the link's floor has none.
            turned = context.placement(model, {**device, "host_turn_us": 500.0}, context.GIB, ram, settings, 8192)
            turns = turned["host_turns_ms"]
            self.assertGreaterEqual(turns, 0.5)
            self.assertAlmostEqual(turns % 0.5, 0.0)   # half a millisecond a routed layer
            for path in ("cpu", "split"):
                self.assertAlmostEqual(turned["plain_pass_floor_ms"][path], found["plain_pass_floor_ms"][path] + turns)
            self.assertEqual(turned["plain_pass_floor_ms"]["link"], found["plain_pass_floor_ms"]["link"])
            self.assertIn("turns to the host and back, 500 us each", context.render_placement(turned))
            self.assertIn("no turn to the host priced", context.render_placement(found))
            self.assertTrue(found["host_holds_every_expert"])
            self.assertNotIn("static split", context.render_placement(found))
            # Host memory that holds the experts but not the tables puts the tables on disk; less, the experts too.
            device["host_memory_total_bytes"] = ram + 3 * expert
            found = context.placement(model, device, context.GIB, ram, settings, 8192)
            self.assertEqual((found["scenario"], found["lookup_tables"]["tier"]), ("sparse_device_host", "disk"))
            self.assertIn("no read-ahead", context.render_placement(found))
            # It holds the three experts off the device, not all four: a cache over host experts would not fit.
            self.assertFalse(found["host_holds_every_expert"])
            self.assertIn("static split", context.render_placement(found))
            device["host_memory_total_bytes"] = ram + expert
            self.assertEqual(context.placement(model, device, context.GIB, ram, settings, 8192)["scenario"],
                             "sparse_device_host_disk")
            # Every expert and the tables on the device; then weights read every pass that do not fit it.
            roomy = {**device, "memory_free_bytes": device["memory_free_bytes"] + 3 * expert + 1000 * 64 * 2}
            found = context.placement(model, roomy, context.GIB, ram, settings, 8192)
            self.assertEqual((found["scenario"], found["number"], found["lookup_tables"]["tier"]), ("fits_device", 1, "device"))
            self.assertEqual(found["missed_expert_bytes_per_token"], 0)
            self.assertNotIn("link", found["plain_pass_floor_ms"])
            tight = {**device, "memory_free_bytes": context.GIB + RESIDENT - 1, "host_memory_total_bytes": ram + 10 ** 9}
            found = context.placement(model, tight, context.GIB, ram, settings, 8192)
            self.assertEqual((found["scenario"], found["number"]), ("dense_device_host", 5))
            tight["host_memory_total_bytes"] = ram + RESIDENT
            self.assertEqual(context.placement(model, tight, context.GIB, ram, settings, 8192)["scenario"], "beyond_host")
            self.assertIsNone(context.placement(model, {}, context.GIB, ram, settings, 8192))

    def test_an_engine_opened_at_the_requirement_prices_resident_weights_by_its_footprint(self):
        from crit_eval.limits import tiers
        with tempfile.TemporaryDirectory() as directory:
            model = safetensors_model(directory, SHAPES, DENSE)
            ram, kv = 2 * context.GIB, 32 * 8192
            settings = {**self.settings, "reserve_gib": 1}
            # The margins (1 GiB headroom and a 1 GiB reserve) leave the resident weights 1,000 bytes short beside
            # the 8,192-token KV cache: priced as read from host memory on every pass.
            device = {"bandwidth_gbs": 1000, "memory_free_bytes": 2 * context.GIB + RESIDENT + kv - 1000,
                      "host_memory_total_bytes": ram + 10 ** 9, "host_memory_gbs": {"read": 50}}
            found = context.placement(model, device, context.GIB, ram, settings, 8192)
            self.assertEqual((found["resident_basis"], found["bytes"]["resident_off_device"]), ("margins", 1000))
            self.assertIsNotNone(tiers.derive(found))
            # The engine opened at the requirement holds every weight beside its cache: nothing to price off the device.
            held = context.placement(model, device, context.GIB, ram, settings, 8192, held_bytes=RESIDENT + kv + 4096)
            self.assertEqual((held["resident_basis"], held["bytes"]["resident_off_device"]), ("measured", 0))
            self.assertIsNone(tiers.derive(held))
            self.assertIn("resident weights all on the device", context.render_placement(held))
            # A footprint that cannot hold them beside its own cache (33 bytes a token) prices the rest.
            short = context.placement(model, device, context.GIB, ram, settings, 8192, held_bytes=RESIDENT + kv,
                                      kv_bytes_per_token=33)
            self.assertEqual(short["bytes"]["resident_off_device"], 8192)
            self.assertIn("GB the engine holds", context.render_placement(short))

    def test_the_expert_cache_gets_the_reserve_prompt_buffers_borrow_from_it(self):
        with tempfile.TemporaryDirectory() as directory:
            shapes = {**SHAPES, **{f"model.layers.0.mlp.experts.{i}.up_proj.weight": (128, 64) for i in range(1, 4)}}
            model = safetensors_model(directory, shapes, {**DENSE, "num_experts": 4, "num_experts_per_tok": 1})
            expert, ram = 128 * 64 * 2, 2 * context.GIB
            # A reserve of one expert: the KV cache leaves one expert's room, the cache holds two.
            settings = {**self.settings, "reserve_gib": expert / context.GIB}
            device = {"bandwidth_gbs": 1000, "memory_free_bytes": context.GIB + expert + RESIDENT + 32 * 8192 + expert,
                      "host_memory_total_bytes": ram + 10 ** 9}
            found = context.placement(model, device, context.GIB, ram, settings, 8192)
            self.assertEqual(found["scenario"], "sparse_device_host")
            self.assertEqual((found["expert_cache_bytes"], found["bytes"]["experts_off_device"]), (2 * expert, 2 * expert))
            self.assertEqual(found["missed_expert_bytes_per_token"], 2 * expert // 4)
            self.assertIn("no fixed prompt workspace", context.render_placement(found))
            # Every expert fits next to the KV cache without the reserve: the device keeps them, no cache to lend from.
            device["memory_free_bytes"] += 3 * expert
            found = context.placement(model, device, context.GIB, ram, settings, 8192)
            self.assertEqual((found["scenario"], found["expert_cache_bytes"]), ("fits_device", None))
            self.assertNotIn("no fixed prompt workspace", context.render_placement(found))

    def test_a_pass_reads_the_resident_weights_and_the_routed_experts_share(self):
        with tempfile.TemporaryDirectory() as directory:
            shapes = {**SHAPES, "model.layers.0.mlp.experts.1.up_proj.weight": (128, 64),
                      "model.layers.0.mlp.experts.2.up_proj.weight": (128, 64),
                      "model.layers.0.mlp.experts.3.up_proj.weight": (128, 64)}
            model = safetensors_model(directory, shapes, {**DENSE, "num_experts": 4, "num_experts_per_tok": 1})
            # Resident weights, then one of four experts; no vision tower or embedding rows.
            self.assertEqual(context.pass_bytes(model, 1.0), RESIDENT + 128 * 64 * 2)
            # Quality mode speed's pass: every 16-bit matrix read in 8 bits (the fixture's are all BF16 matrices).
            sixteen = context.weight_split(model, ceiling.model_config(model))["sixteen"]
            self.assertEqual(context.speed_pass_bytes(model, 1.0), RESIDENT + 128 * 64 * 2
                             - (sixteen["resident"] - sixteen["draft"] + sixteen["experts"] // 4) // 2)
            self.assertLess(context.speed_pass_bytes(model, 1.0), context.pass_bytes(model, 1.0))
            (model / "config.json").write_text(json.dumps(DENSE))   # no routing known: experts are not counted
            self.assertEqual(context.pass_bytes(model, 1.0), RESIDENT)
            self.assertIsNone(context.pass_bytes(Path(directory) / "missing", 1.0))

    def test_the_fixed_decode_fraction_divides_by_the_model_files_bytes_whatever_the_engine_reports(self):
        # protocol headroom.fixed_decode: decode over one token per pass at the model files' bytes and the case's KV.
        speed_ = {"cases": {"a": {"status": "measured", "decode_tps": 600.0, "prompt_tokens": 100, "output_tokens": 200},
                            "b": {"status": "skipped"}}}
        found = headroom.fixed_decode(speed_, {"bytes_per_pass": 1e6, "kv_bytes_per_token": 1000.0}, 1.0)
        at_floor = 1e9 / (1e6 + 1000.0 * 200)   # 100 prompt tokens and half the 200 output tokens
        self.assertAlmostEqual(found["cases"]["a"]["tps_at_floor"], at_floor)
        self.assertAlmostEqual(found["fraction"], 600.0 / at_floor)
        self.assertEqual(list(found["cases"]), ["a"])
        self.assertIsNone(headroom.fixed_decode(speed_, None, 1.0))
        self.assertIsNone(headroom.fixed_decode(speed_, {"bytes_per_pass": 1e6, "kv_bytes_per_token": 0.0}, None))
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "model").mkdir()
            model = safetensors_model(Path(directory) / "model", SHAPES, DENSE)
            data = Path(directory) / "data"
            data.mkdir()
            fixture(data)
            # An engine that reports a tenth of the bytes moves its own pass floor, not the fixed denominator.
            result = run_full(MOCK, model, data, data / "result.json", {"max_context": 128, "bytes_per_pass": 100},
                              parts=("speed",), warmups=0, repetitions=1, log=lambda message: None, bandwidth_gbs=1.0)
            stored, kv = context.pass_bytes(model, 1.0), ceiling.model_ceiling(model)["kv_bytes_per_token"] / 2
        fixed = result["headroom"]["fixed_decode"]
        # The protocol's FP8 KV: the stored ceiling's is BF16.
        self.assertEqual((fixed["bytes_per_pass"], fixed["kv_bytes_per_token"]), (stored, kv))
        for case_id, row in fixed["cases"].items():
            case = headroom.decode_suite(result)[1]["cases"][case_id]   # the headline decode's, here the sampled suite
            read = fixed["bytes_per_pass"] + kv * (case["prompt_tokens"] + case["output_tokens"] / 2)
            self.assertAlmostEqual(row["fraction"], case["decode_tps"] * read / 1e9)
        self.assertEqual(result["headroom"]["bytes_per_pass"], 100)
        decode = status.headline_decode(result["status"]["kpis"])
        self.assertAlmostEqual(decode["fixed_fraction"], fixed["fraction"])
        self.assertIn("of one token per pass at the model files'", status.render(result["status"]))

    def test_a_draft_step_reads_the_draft_layers_their_experts_share_and_the_head(self):
        mtp = {"mtp.fc.weight": (64, 128), "mtp.layers.0.self_attn.q_proj.weight": (64, 64),
               "mtp.layers.0.mlp.experts.0.up_proj.weight": (128, 64), "mtp.layers.0.mlp.experts.1.up_proj.weight": (128, 64),
               "mtp.embed_tokens.weight": (1000, 64)}
        draft_layers = (64 * 128 + 64 * 64) * 2
        with tempfile.TemporaryDirectory() as directory:
            model = safetensors_model(directory, {**SHAPES, **mtp}, {**DENSE, "num_experts": 2, "num_experts_per_tok": 1})
            # The draft layers, one of their two experts, and the model's head; their own embedding rows are gathered.
            self.assertEqual(context.draft_step_bytes(model), draft_layers + 128 * 64 * 2 + 1000 * 64 * 2)
        with tempfile.TemporaryDirectory() as directory:
            own = {**SHAPES, **mtp, "mtp.shared_head.head.weight": (500, 64)}
            model = safetensors_model(directory, own, {**DENSE, "num_experts": 2, "num_experts_per_tok": 1})
            self.assertEqual(context.draft_step_bytes(model), draft_layers + 128 * 64 * 2 + 500 * 64 * 2)
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(context.draft_step_bytes(safetensors_model(directory, SHAPES, DENSE)))   # no draft layers

    def test_a_tied_output_head_keeps_the_embedding_in_device_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            shapes = {name: shape for name, shape in SHAPES.items() if name != "lm_head.weight"}
            model = safetensors_model(directory, shapes, {**DENSE, "tie_word_embeddings": True})
            split = context.weight_split(model, ceiling.model_config(model))
        self.assertEqual(split["embedding"], 0)
        self.assertEqual(split["resident"], 64 * 64 * 2 + 1000 * 64 * 2)
        self.assertEqual(split["vision"], 256 * 64 * 2)

    def test_curve_points_lower_context_and_curve_prompts(self):
        self.assertEqual(context.curve_points(262144, self.settings), [32768, 65536, 131072, 262144])
        self.assertEqual(context.curve_points(200000, self.settings), [32768, 65536, 131072, 200000])
        self.assertEqual(context.curve_points(8192, self.settings), [8192])
        self.assertEqual(context.lower_context(262144, 14000, self.settings), 65536)
        self.assertEqual(context.lower_context(8192, 72, self.settings), 2048)
        self.assertIsNone(context.lower_context(4096, 3500, self.settings))  # the longest case needs all of it

    def test_a_profiles_curve_measures_its_ends_and_interpolates_the_points_between(self):
        ends = {**self.settings, "curve_points": "ends", "output_tokens": 256}
        self.assertEqual(context.curve_points(262144, ends), [32768, 262144])
        self.assertEqual(context.curve_points(262144, ends, every=True), [32768, 65536, 131072, 262144])
        self.assertEqual(context.curve_points(8192, ends), [8192])
        # A Qwen3.8-27B engine's measured curve (RTX 5090): its ends predict the measured 64K and 128K points.
        measured = {"32768": (9413, 182.1), "65536": (20074, 159.9), "131072": (45689, 149.4), "262144": (112388, 107.5)}
        points = {k: {"status": "measured", "context": int(k), "prompt_tokens": int(k) - 256, "ttft_ms": t,
                      "decode_tps": d} for k, (t, d) in measured.items() if k in ("32768", "262144")}
        rows = context.interpolated_curve(points, 262144, ends)
        self.assertEqual(sorted(rows, key=int), ["65536", "131072"])
        for key, row in rows.items():
            self.assertEqual((row["status"], row["from"]), ("interpolated", [32768, 262144]))
            self.assertAlmostEqual(row["ttft_ms"] / measured[key][0], 1, delta=0.02)
            self.assertAlmostEqual(row["decode_tps"] / measured[key][1], 1, delta=0.07)
        points["262144"]["status"] = "failed"
        self.assertEqual(context.interpolated_curve(points, 262144, ends), {})

    def test_a_curve_prompt_is_the_retrieval_archive_with_its_own_request(self):
        retrieval = {"head_ids": [1], "tail_ids": [9], "curve_tail_ids": [7, 8, 8], "filler_ids": [5, 6],
                     "facts": [{"ids": [40]}, {"ids": [41]}]}
        prompt = context.curve_prompt(retrieval, 14, [0.0, 0.5])
        # The archive's head, filler with a fact at 0% and 50% of it, then the request for the facts and a summary.
        self.assertEqual(prompt, [1, 40, 5, 6, 5, 6, 41, 5, 6, 5, 6, 7, 8, 8])
        self.assertEqual(prompt[:-3], context.retrieval_prompt(retrieval, 12, [0.0, 0.5])[:-1])
        self.assertIsNone(context.curve_prompt(retrieval, 6, [0.0, 0.5]))   # no room for the frame and facts

    def test_a_case_is_slower_at_a_lower_context_beyond_its_own_spread(self):
        def case(decode, ttft, decodes=None):
            return {"status": "measured", "decode_tps": decode, "ttft_ms": ttft,
                    "samples": [{"warmup": False, "decode_tps": d, "ttft_ms": ttft} for d in decodes or (decode, decode)]}
        at_max = {"decode_score": 100.0, "ttft_score_ms": 50.0, "cases": {cid: case(100, 50) for cid in "abcd"}}
        at_lower = {"decode_score": 94.0, "ttft_score_ms": 52.0, "cases": {
            "a": case(98, 51),  # within the protocol's 5%
            "b": case(90, 50),  # decode 10% slower
            "c": case(90, 50, decodes=(80, 100)),  # 10% slower, within its 22% run-to-run spread
            "d": case(100, 60)}}  # first token 20% later
        out = long_context.compare_lower(at_max, at_lower, 2048, self.settings)
        self.assertEqual(out["slower"], {"b": ["decode"], "d": ["ttft"]})
        self.assertFalse(out["passed"])
        at_lower["cases"].update(b=case(100, 50), d=case(101, 49))
        self.assertTrue(long_context.compare_lower(at_max, at_lower, 2048, self.settings)["passed"])
        del at_lower["cases"]["a"]
        out = long_context.compare_lower(at_max, at_lower, 2048, self.settings)
        self.assertEqual((out["unmeasured"], out["passed"]), (["a"], False))

    def test_a_later_first_token_names_where_the_time_went(self):
        from crit_eval.reports import status

        def case(ttft, engine):
            return {"status": "measured", "decode_tps": 100.0, "ttft_ms": ttft,
                    "samples": [{"warmup": False, "decode_tps": 100.0, "ttft_ms": ttft, "prefill_ms": engine}] * 2}
        at_max = {"cases": {"code": case(70.0, 25.0)}}
        out = long_context.compare_lower(at_max, {"cases": {"code": case(78.0, 25.5)}}, 65536, self.settings)
        row = out["cases"]["code"]
        self.assertEqual((row["engine_ttft_ms"], row["outside_engine_ms_at_required"]), (25.5, 45.0))
        detail = status._ttft_split(row)
        self.assertIn("engine 25.0 -> 25.5 ms, outside the engine 45.0 -> 52.5 ms", detail)
        self.assertIn("mostly outside the engine", detail)
        row = long_context.compare_lower(at_max, {"cases": {"code": case(78.0, 33.0)}}, 65536, self.settings)["cases"]["code"]
        self.assertIn("mostly in the engine", status._ttft_split(row))
        no_timing = {"status": "measured", "decode_tps": 100.0, "ttft_ms": 78.0, "samples": []}
        row = long_context.compare_lower(at_max, {"cases": {"code": no_timing}}, 65536, self.settings)["cases"]["code"]
        self.assertEqual(status._ttft_split(row), "")

    def test_the_first_token_is_judged_on_the_engines_own_time_where_it_reports_one(self):
        # A reopened server's cold caches add time outside the engine; the engine was as fast at both contexts.
        def case(ttft, engine):
            return {"status": "measured", "decode_tps": 100.0, "ttft_ms": ttft,
                    "samples": [{"warmup": False, "decode_tps": 100.0, "ttft_ms": ttft, "prefill_ms": engine}] * 2}
        at_max = {"cases": {"chat": case(31.3, 27.2)}}
        out = long_context.compare_lower(at_max, {"cases": {"chat": case(37.5, 27.3)}}, 49152, self.settings)
        row = out["cases"]["chat"]
        self.assertGreater(row["ttft_change"], 0.19)
        self.assertEqual(row["ttft_judged"], "engine")
        self.assertAlmostEqual(row["engine_ttft_change"], 27.3 / 27.2 - 1)
        self.assertTrue(out["passed"])
        out = long_context.compare_lower(at_max, {"cases": {"chat": case(37.5, 30.1)}}, 49152, self.settings)
        self.assertEqual(out["slower"], {"chat": ["ttft"]})   # 10.7% later in the engine itself
        no_timing = {"status": "measured", "decode_tps": 100.0, "ttft_ms": 37.5, "samples": []}
        out = long_context.compare_lower(at_max, {"cases": {"chat": no_timing}}, 49152, self.settings)
        self.assertEqual((out["cases"]["chat"]["ttft_judged"], out["slower"]), ("whole", {"chat": ["ttft"]}))

    def run_mock(self, directory, context_tokens, model="unused-model", device=None, **config):
        data = Path(directory)
        fixture(data)
        config = {"bytes_per_pass": 1e6, "draft_bytes_per_step": 1e5, **config}
        device = {"bandwidth_gbs": 1.0, "tflops": {"fp8": 1.0, "bf16": 1.0}, **(device or {})}
        return run_full(MOCK, model, data, data / "result.json", config, warmups=0, repetitions=2,
                          log=lambda message: None, device=device, context_tokens=context_tokens)

    def test_engines_are_built_for_the_required_context_and_checked_below_it(self):
        with tempfile.TemporaryDirectory() as directory:
            # The mock gets ten times slower per round when it is opened below 8,192 tokens.
            result = self.run_mock(directory, 8192, kv_bytes_per_token=64, slow_below_context=8192)
        required = result["context"]
        self.assertEqual((required["tokens"], required["source"], required["engine_max_context"]), (8192, "given", 8192))
        point = required["points"]["8192"]
        self.assertEqual((point["status"], point["prompt_tokens"], point["output_tokens"]), ("measured", 8192 - 256, 256))
        lower = required["lower"]
        self.assertEqual((lower["context"], lower["engine_max_context"]), (2048, 2048))
        self.assertEqual(set(lower["slower"]), {"short", "long"})
        self.assertTrue(all("decode" in kinds for kinds in lower["slower"].values()))
        current = result["status"]
        gates = {g["name"]: g for g in current["gates"]}
        self.assertEqual((gates["capacity"]["state"], gates["lower_context"]["state"]), ("pass", "fail"))
        self.assertIn("slower at 2,048 tokens than at 8,192", gates["lower_context"]["detail"])
        self.assertEqual(lower["close"], {"returned": True, "judged": True, "message": "returned"})
        self.assertEqual([g["kpi"] for g in current["goals"]], ["decode", "prefill", "ttft", "context_decode", "context_ttft"])
        self.assertIsNotNone(result["headroom"]["context"]["decode"]["ceiling_score"])
        rows = status.stop_record_headroom(result)["kpis"]
        self.assertEqual([row["kpi"] for row in rows][-2:], ["context_decode", "context_ttft"])
        self.assertIn("context  8,192 tokens required (given); engine holds 8,192", status.render(current))

    def test_a_lower_context_engine_whose_close_keeps_its_memory_fails_the_gate_with_the_report(self):
        # The engine after it would open beside the leak (crit's Core refuses it): the gate fails naming what holds
        # the memory, whatever the speeds say.
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory, 8192, kv_bytes_per_token=64, keeps_memory_below_context=8192)
        lower = result["context"]["lower"]
        self.assertFalse(lower["passed"])
        self.assertEqual(lower["close"]["returned"], False)
        gates = {g["name"]: g for g in result["status"]["gates"]}
        self.assertEqual(gates["lower_context"]["state"], "fail")
        self.assertIn("its close did not return its device memory, so the next engine opens beside the leak: "
                      "elastic range mock/pages is open", gates["lower_context"]["detail"])

    def test_free_device_memory_at_the_required_context_sits_beside_the_capacity_gate(self):
        readings = iter([{"index": 0, "free_bytes": 3_000_000_000, "used_bytes": 29_000_000_000,
                          "total_bytes": 32_000_000_000},
                         {"index": 0, "free_bytes": 1_000_000_000, "used_bytes": 31_000_000_000,
                          "total_bytes": 32_000_000_000}])
        with tempfile.TemporaryDirectory() as directory, patch.object(runner.host, "device_memory",
                                                                     side_effect=lambda indices=None: next(readings)):
            data = Path(directory)
            fixture(data)
            result = run_full(MOCK, "unused-model", data, data / "result.json", {"max_context": 1 << 20},
                                parts=("context",), log=lambda message: None, context_tokens=4096)
        memory = result["context"]["device_memory"]
        self.assertEqual((memory["free_bytes"], memory["least_at"]), (1_000_000_000, "after_curve"))
        self.assertEqual(memory["after_load"]["free_bytes"], 3_000_000_000)
        text = status.render(result["status"])
        self.assertIn("device memory free 1.00 of 32.0 GB (after curve)", text)
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        before = {**result, "context": {**result["context"], "device_memory": {**memory, "free_bytes": 1_500_000_000}}}
        compared = status.build(result, protocol, before)
        self.assertAlmostEqual(compared["baseline"]["free_memory_bytes"], -500_000_000)
        self.assertIn("device memory free -0.50 GB", status.render(compared))
        with patch.object(host, "_nvidia_smi", return_value="nvidia-smi"), \
                patch.object(host, "_query", return_value=[["0", "100", "200", "300"], ["1", "5", "6", "11"]]), \
                patch.dict(host.os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
            self.assertEqual(host.device_memory(), {"index": 1, "free_bytes": 5 * host.MIB, "used_bytes": 6 * host.MIB,
                                                    "total_bytes": 11 * host.MIB})
            self.assertEqual(host.device_memory(0)["free_bytes"], 100 * host.MIB)
        with patch.object(host, "_nvidia_smi", return_value=None):
            self.assertIsNone(host.device_memory())

    def test_the_engine_processs_own_free_memory_wins_where_it_is_smaller(self):
        # Under the Windows display driver nvidia-smi counts only resident memory: a served engine that still holds
        # untouched allocations reads as freer there than its own process can allocate.
        row = {"index": 0, "free_bytes": 1_040_000_000, "used_bytes": 33_150_000_000, "total_bytes": 34_190_000_000}

        class Served:
            def __init__(self, free):
                self.free = free

            def device_free_bytes(self):
                return self.free
        found = host.with_engine_reading(row, Served(310_000_000))
        self.assertEqual((found["free_bytes"], found["free_bytes_nvidia_smi"], found["free_bytes_engine"]),
                         (310_000_000, 1_040_000_000, 310_000_000))
        self.assertEqual(host.with_engine_reading(row, Served(2_000_000_000))["free_bytes"], 1_040_000_000)
        self.assertEqual(host.with_engine_reading(row, Served(None)), row)
        self.assertEqual(host.with_engine_reading(row, object()), row)   # an adapter reports none
        self.assertIsNone(host.with_engine_reading(None, Served(1)))

    def test_context_gates_fail_when_the_engine_cannot_serve_a_context(self):
        with tempfile.TemporaryDirectory() as directory:
            failing = self.run_mock(directory, 8192, fails_above_context=4096)
        point = failing["context"]["points"]["8192"]
        self.assertEqual(point["status"], "failed")
        gate = next(g for g in failing["status"]["gates"] if g["name"] == "capacity")
        self.assertEqual(gate["state"], "fail")
        self.assertIn("out of device memory", gate["detail"])
        with tempfile.TemporaryDirectory() as directory:
            unbuilt = self.run_mock(directory, 8192, fails_below_context=4096)
        gate = next(g for g in unbuilt["status"]["gates"] if g["name"] == "lower_context")
        self.assertEqual(gate["state"], "fail")
        self.assertIn("the engine opened at 2,048 tokens failed: RuntimeError", gate["detail"])
        with tempfile.TemporaryDirectory() as directory:
            short = self.run_mock(directory, 8192, max_context=4096)
        self.assertEqual(short["context"]["engine_max_context"], 4096)
        self.assertEqual(short["context"]["points"]["8192"]["status"], "skipped")
        gate = next(g for g in short["status"]["gates"] if g["name"] == "capacity")
        self.assertEqual(gate["state"], "fail")
        self.assertIn("max_context 4,096 is below 8,192", gate["detail"])

    def test_without_a_given_context_eval_computes_it_from_the_model_and_device(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as folder:
            model = safetensors_model(folder, SHAPES, {**DENSE, "max_position_embeddings": 4096})
            device = {"device": "fixture gpu", "memory_free_bytes": self.overhead + RESIDENT + 32 * 100000}
            result = self.run_mock(directory, None, model=model, device=device)
        required = result["context"]
        self.assertEqual((required["tokens"], required["source"], required["bound"]), (4096, "computed", "model"))
        self.assertEqual(required["engine_max_context"], 4096)
        self.assertEqual(list(required["points"]), ["4096"])
        self.assertEqual(required["lower"]["context"], 1024)

    def test_an_engine_whose_weights_exceed_the_device_is_asked_for_its_host_bytes(self):
        found = headroom.undeclared_host_bytes({}, 40e9, 32e9)
        self.assertIn("model's weights (40.0 GB) exceed the device's memory (32.0 GB)", found)
        self.assertIsNone(headroom.undeclared_host_bytes({"host_bytes_per_pass": {"cpu": 1e9}}, 40e9, 32e9))
        self.assertIsNone(headroom.undeclared_host_bytes({}, 20e9, 32e9))
        self.assertIsNone(headroom.undeclared_host_bytes({}, 40e9, None))   # no probe: unknown, no claim
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as folder:
            model = safetensors_model(folder, SHAPES, {**DENSE, "max_position_embeddings": 4096})
            device = {"device": "fixture gpu", "memory_free_bytes": self.overhead + RESIDENT + 32 * 100000,
                      "memory_total_bytes": RESIDENT // 2}
            result = self.run_mock(directory, None, model=model, device=device)
        self.assertTrue(any("host_bytes_per_pass" in m for m in result["headroom"]["missing"]))
        self.assertTrue(any(w.startswith("pass floor priced as if every weight were on the device")
                            for w in result["headroom"]["warnings"]))

    def test_probe_keeps_the_least_free_device_memory(self):
        samples = [{"device": "gpu", "bandwidth_gbs": 100, "tflops": {}, "memory_total_bytes": 32 << 30,
                    "memory_free_bytes": free << 30} for free in (30, 28, 29)]
        combined = probe.combine(samples)
        self.assertEqual((combined["memory_free_bytes"], combined["memory_total_bytes"]), (28 << 30, 32 << 30))

    def test_long_context_scores_compare_only_at_the_same_required_context(self):
        def result(tokens, score):
            return {"model_sha256": "m", "suite_sha256": "s", "context": {"tokens": tokens}, "requirements": {"quality_mode": "speed"},
                    "headroom": {"context": {"decode": {"score": score}, "ttft": {"score_ms": 1000.0}}}}
        self.assertAlmostEqual(status.changes(result(8192, 110.0), result(8192, 100.0))["context_decode"], 0.1)
        self.assertIsNone(status.changes(result(8192, 110.0), result(4096, 100.0))["context_decode"])



class ContextTextTests(unittest.TestCase):
    """Each long-context point asks the retrieval question, decodes the engine's own reply and judges retrieval on
    it: one prefill of each long prompt serves both."""

    class Engine:
        def __init__(self, answer):
            self.calls, self.answer = [], answer

        def generate(self, prompt, n, on_tokens):
            self.calls.append(len(prompt))
            tokens = (self.answer + [7] * n)[:n]
            on_tokens(tokens)
            return {"tokens": tokens, "rounds": n}

    prepared = {"speed": [{"id": "short", "prompt_ids": [1, 2]}, {"id": "long", "prompt_ids": [3, 4, 5, 6]}],
                "retrieval": {"head_ids": [30], "tail_ids": [31], "curve_tail_ids": [7], "filler_ids": [8, 9],
                              "facts": [{"id": "only", "ids": [40], "answer": "ab"}],
                              "token_text": ["", "a", "b"] + [""] * 50}, "stop_ids": []}
    settings = {"output_tokens": 4, "curve_from": 16, "repetitions": 1,
                "retrieval": {"positions": [0.5], "output_tokens": 4, "points": [12]}}

    def test_every_point_times_its_reply_and_judges_retrieval_on_it(self):
        engine = self.Engine([1, 2])   # "ab": the fact's answer
        points, text, asked, _ = long_context.run_context(engine, {"max_context": 64}, self.prepared, self.settings, 32,
                                                 lambda message: None)
        self.assertEqual(engine.calls, [12, 28])   # the curve's 16 and 32, one request each, prompt plus output
        self.assertEqual(text["source"], "generated")
        self.assertTrue(all(p["status"] == "measured" for p in points.values()))
        self.assertEqual({point: verdict["passed"] for point, verdict in asked.items()}, {16: True, 32: True})
        # The point below the curve gets a request of its own; the curve's points take their verdicts.
        retrieval = long_context.run_retrieval(engine, {"max_context": 64}, self.prepared, self.settings, 32,
                                         lambda message: None, asked)
        self.assertEqual(list(retrieval["points"]), ["12", "16", "32"])
        self.assertEqual(engine.calls[2:], [8])
        self.assertTrue(retrieval["passed"])
        missing = long_context.run_context(self.Engine([2, 1]), {"max_context": 64}, self.prepared, self.settings, 32,
                                     lambda message: None)[2]
        self.assertFalse(missing[32]["passed"])

    def test_context_decode_compares_only_on_the_same_text(self):
        pinned = {"context": {"tokens": 32, "decode_text": {"source": "pinned", "sha256": "ab" * 32}}}
        own = {"context": {"tokens": 32, "decode_text": {"source": "generated", "reason": "no pinned continuation"}}}
        self.assertEqual(status.context_text_identity(pinned), "ab" * 32)
        self.assertEqual(status.context_text_identity(own), "generated")
        self.assertIsNone(status.context_text_identity({"context": {"tokens": 32}}))   # the curve did not run


class QualityTests(unittest.TestCase):
    """The engine's scores of the fixed quality texts against the reference's (protocol quality), judged per set and
    path, and the honesty check of its served replies."""

    LP = softmax_logprobs([3.0, 1.0, 0.5, 0.0])
    TOP = [7, 8, 9]

    def test_the_honesty_check_replies_to_the_conversations_and_judges_the_curves_reply(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        texts = [{"id": text_id, "set": set_name, "prompt_ids": [1, 2, 3]} for text_id, set_name in (
            ("tides", "conversations"), ("letter", "conversations"), ("explain-tides@32768", "long-32768"),
            ("python-merge-intervals@4096", "long-4096"))]
        replied, scored = [], []

        class Engine:
            def reply(self, prompt, n, top_k):
                replied.append(list(prompt))
                return {"tokens": [5], "logprobs": [-0.5], "top": [[[5, -0.5]]]}

            def score(self, prompt, continuation, top_k, prompt_rows=True):
                scored.append((list(prompt), list(continuation), prompt_rows))
                return {"continuation": [{"logprob": -0.5, "top": [[5, -0.5]]}] * len(continuation)}
        found = quality_checks.run_honesty(Engine(), {}, {"quality": texts}, protocol, lambda m: None, {},
                                           exactness="strict")
        # The conversations only: a long text's reply would prefill its prompt twice more for the same path.
        self.assertEqual([r["id"] for r in found["replies"]], ["tides", "letter"])
        self.assertEqual(len(replied), 2)
        # The long-context curve's reply, served with its log-probabilities already, is scored once and judged alike.
        curve = {"tokens": [5, 5], "logprobs": [-0.5, -0.5], "top": [[[5, -0.5]], [[5, -0.5]]]}
        more = quality_checks.run_honesty(Engine(), {}, {"quality": texts}, protocol, lambda m: None, {}, texts=False,
                                  extra=[("curve@32768", [9] * 40, curve)], exactness="strict")
        self.assertEqual(([r["id"] for r in more["replies"]], len(replied), scored[-1]),
                         (["curve@32768"], 2, ([9] * 40, [5, 5], False)))
        merged = quality_checks.merge_honesty({"honesty": found, "sets": {}, "timing": {}}, more)
        self.assertEqual(([r["id"] for r in merged["honesty"]["replies"]], merged["honesty"]["passed"], merged["passed"]),
                         (["tides", "letter", "curve@32768"], True, True))
        more["failures"], more["passed"] = ["curve@32768: differs"], False
        self.assertFalse(quality_checks.merge_honesty({"honesty": found, "sets": {}}, more)["passed"])

    def test_relaxed_honesty_bounds_paths_that_round_apart(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        texts = [{"id": "tides", "set": "conversations", "prompt_ids": [1, 2, 3]}]

        def engine(shift):
            class Engine:
                def reply(self, prompt, n, top_k):
                    return {"tokens": [5, 6], "logprobs": [-0.5, -0.7], "top": [[[5, -0.5]], [[6, -0.7]]]}

                def score(self, prompt, continuation, top_k, prompt_rows=True):
                    return {"continuation": [{"logprob": -0.5 - shift, "top": [[5, -0.5 - shift]]},
                                             {"logprob": -0.7, "top": [[6, -0.7]]}]}
            return Engine()

        def check(shift, exactness):
            return quality_checks.run_honesty(engine(shift), {}, {"quality": texts}, protocol, lambda m: None, {},
                                              exactness=exactness)
        self.assertFalse(check(0.05, "strict")["passed"])          # 5e-2 > 1e-3
        rounded = check(0.05, "relaxed")
        self.assertEqual((rounded["passed"], rounded["tolerance"], rounded["mean_tolerance"]), (True, 2.0, 0.1))
        self.assertEqual(rounded["judged_by"], {"setting": "relaxed"})
        self.assertAlmostEqual(rounded["replies"][0]["mean_abs_logprob_diff"], 0.025)
        self.assertFalse(check(0.4, "relaxed")["passed"])       # mean 0.2 over the bound
        self.assertFalse(check(2.5, "relaxed")["passed"])       # one position past 2 nats

    def test_an_engine_that_states_its_exactness_is_judged_by_it_in_either_setting(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        texts = [{"id": "tides", "set": "conversations", "prompt_ids": [1, 2, 3]}]

        class Engine:   # the served and the scored paths 0.05 nats apart at one token
            def reply(self, prompt, n, top_k):
                return {"tokens": [5, 6], "logprobs": [-0.5, -0.7], "top": [[[5, -0.5]], [[6, -0.7]]]}

            def score(self, prompt, continuation, top_k, prompt_rows=True):
                return {"continuation": [{"logprob": -0.55, "top": [[5, -0.55]]}, {"logprob": -0.7, "top": [[6, -0.7]]}]}

        def check(setting, decode=None, prompt=None, **info):
            if decode:
                info = {"exactness": {"asked": {"decode": decode, "prompt": prompt}}}
            return quality_checks.run_honesty(Engine(), info, {"quality": texts}, protocol, lambda m: None, {},
                                              exactness=setting)
        for mode in ("strict", "relaxed"):
            # Exact (or declared) prompt rows are the bits of the same token decoded: the two paths agree.
            for decode, prompt in (("row-exact", "exact"), ("declared", "declared")):
                found = check(mode, decode, prompt)
                self.assertEqual((found["passed"], found["tolerance"], found.get("mean_tolerance")), (False, 0.001, None))
                self.assertEqual(found["judged_by"], {"exactness": {"decode": decode, "prompt": prompt}})
            # A lower level lets the paths round apart, within the bound; so do decode rows that follow the row count.
            for decode, prompt in (("row-exact", "row-exact"), ("repeatable", "repeatable"), ("repeatable", "exact")):
                found = check(mode, decode, prompt)
                self.assertEqual((found["passed"], found["tolerance"], found["mean_tolerance"]), (True, 2.0, 0.1))
        # An engine that states none, or states it wrongly, is judged by the run's exactness setting.
        self.assertEqual(check("strict")["judged_by"], {"setting": "strict"})
        self.assertFalse(check("strict")["passed"])
        self.assertTrue(check("relaxed", exactness={"asked": {"prompt": "exact"}})["passed"])
        self.assertEqual(check("relaxed", exactness={"asked": {"decode": "bitwise", "prompt": "exact"}})["judged_by"],
                         {"setting": "relaxed"})
        self.assertIsNone(quality_checks.asked_exactness({"exactness": {"asked": None, "prompt": "exact"}}))
        gate = status._quality_gate({"quality": {"sets": {}, "honesty": check("relaxed", "row-exact", "exact")}})
        self.assertIn("judged at the exact prompt rows and row-exact decode rows the engine asks: tolerance 0.001",
                      gate["detail"])

    def test_honesty_reads_the_scored_list_as_the_served_list_names_it(self):
        """A token no bytes name (it reads as U+FFFD) is left out of the served top-k list; the scored list, which
        names ids, is read the same way before the two are compared, so it is no disagreement. A real one still fails."""
        from crit_eval.run.chat import ChatEngine
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        top_k = protocol["quality"]["top_k"]
        texts = [{"id": "json", "set": "conversations", "prompt_ids": [1, 2, 3]}]
        pieces = [f"t{i}".encode() for i in range(top_k + 2)]
        pieces[3] = "�".encode()
        tokenizer = SimpleNamespace(token_bytes=lambda: pieces, id_to_token=lambda i: f"t{i}", added_tokens={})
        values = [-1.0 - i for i in range(top_k)]   # the scored list's edge is values[-1]
        scored_top = [[i, values[i]] for i in range(top_k)]   # id 3 (U+FFFD) sits far above the edge

        def engine(served_top):
            chat = ChatEngine.__new__(ChatEngine)
            chat.text, chat.by_bytes, chat.named = SimpleNamespace(tokenizer=tokenizer), None, None
            chat.reply = lambda prompt, n, k: {"tokens": [0], "logprobs": [values[0]], "top": [served_top]}
            chat.score = lambda prompt, continuation, k, prompt_rows=True: {
                "continuation": [{"logprob": values[0], "top": scored_top}]}
            return chat

        def check(served_top):
            return quality_checks.run_honesty(engine(served_top), {}, {"quality": texts}, protocol, lambda m: None, {},
                                              exactness="relaxed")
        served = [pair for pair in scored_top if pair[0] != 3]   # top_k - 1 entries, as _reply_rows leaves them
        self.assertTrue(check(served)["passed"])
        # The served list full, with a token the scored list does not hold far above the edge: a real disagreement.
        self.assertFalse(check(served + [[top_k, values[1]]])["passed"])
        # The scored list naming a nameable token the served one lacks, far above the edge: still a disagreement.
        self.assertFalse(check([pair for pair in served if pair[0] != 1])["passed"])

    def lp(self, token):
        return self.LP[self.TOP.index(token)] if token in self.TOP else self.LP[3]

    def texts(self):
        """Two conversations and a long text whose prompt crosses position 512."""
        return [{"id": "a", "set": "conversations", "prompt_ids": [1, 7, 8], "continuation_ids": [7, 9, 8, 7]},
                {"id": "b", "set": "conversations", "prompt_ids": [2, 8], "continuation_ids": [9, 9]},
                {"id": "a@600", "set": "long-600", "prompt_ids": [1] + [7, 8] * 300, "continuation_ids": [8] * 40}]

    def reference(self, texts):
        return {t["id"]: [{"logprob": self.lp(token), "top_ids": list(self.TOP), "top_logprobs": self.LP[:3]}
                          for token in (t["prompt_ids"] + t["continuation_ids"])[1:]] for t in texts}

    class Engine:
        """Scores as the reference does, but `shift` nats off its top token at positions from `drift_from` (absolute)
        or, with `decode_drift`, at the continuation tokens after the first; its served replies `served_shift` off
        what it scores."""

        def __init__(self, test, drift_from=None, shift=0.0, decode_drift=0.0, served_shift=0.0, prompt_only=False):
            self.test, self.drift_from, self.shift = test, drift_from, shift
            self.decode_drift, self.served_shift, self.scored = decode_drift, served_shift, []
            self.prompt_only = prompt_only

        def row(self, token, position, decode, extra=0.0, prompt=False):
            drifts = self.drift_from is not None and position >= self.drift_from and (prompt or not self.prompt_only)
            off = self.shift if drifts else 0.0
            off += self.decode_drift if decode else 0.0
            top = [[7, self.test.LP[0] - off + extra], [8, self.test.LP[1] + extra], [9, self.test.LP[2] + extra]]
            return {"logprob": self.test.lp(token) - (off if token == 7 else 0.0) + extra, "top": top}

        def score(self, prompt, continuation, top_k, prompt_rows=True):
            self.scored.append((list(prompt), list(continuation)))
            return {"prompt": [self.row(t, i + 1, False, prompt=True) for i, t in enumerate(prompt[1:])]
                    if prompt_rows else [],
                    "continuation": [self.row(t, len(prompt) + j, j > 0) for j, t in enumerate(continuation)]}

        def reply(self, prompt, max_new_tokens, top_k):
            tokens = [7, 8, 7][:max_new_tokens]
            rows = [self.row(t, len(prompt) + j, j > 0, self.served_shift) for j, t in enumerate(tokens)]
            return {"tokens": tokens, "logprobs": [r["logprob"] for r in rows], "top": [r["top"] for r in rows]}

    def measure(self, engine, thresholds=None, max_context=10_000, honesty_sets=("conversations", "long-600"),
                spread=None, allowance=None, exactness=None):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        protocol["quality"]["honesty"] = dict(protocol["quality"]["honesty"], sets=list(honesty_sets))
        thresholds = thresholds or protocol["quality"]["thresholds"]
        texts = self.texts()
        quality = quality_checks.run_quality(engine, {"max_context": max_context, "served": True}, {"quality": texts}, protocol,
                                     lambda message: None, self.reference(texts), thresholds, spread, mode="preserve",
                                     allowance=allowance, **({"exactness": exactness} if exactness else {}))
        result = {**MEASURED, "engine": {"speculative": False}, "quality": quality, "model_sha256": "m", "suite_sha256": "s",
                  "protocol": protocol["protocol"], "speed": speed_part({"a": {}})}
        return result, status.build(result, protocol)

    def gate(self, current):
        return next(g for g in current["gates"] if g["name"] == "quality")

    def test_an_engine_scoring_as_the_reference_passes_every_set(self):
        engine = self.Engine(self)
        result, current = self.measure(engine)
        quality = result["quality"]
        # Judged: the prompt positions from the prefill and the served continuation (its first token from the
        # prefill's last position, the rest from decode).
        self.assertEqual(list(quality["sets"]), ["conversations/prompt", "conversations/served", "long-600/prompt",
                                                 "long-600/served"])
        self.assertNotIn("prompt", quality)
        self.assertEqual((quality["sets"]["conversations/served"]["targets"], quality["sets"]["conversations/prompt"]["targets"]),
                         (4 + 2, 2 + 1))
        self.assertEqual(quality["sets"]["conversations/served"]["texts"], ["a", "b"])
        self.assertTrue(all(s["passed"] and s["kld_mean"] == 0.0 and s["top1_agreement"] == 1.0
                            for s in quality["sets"].values()))
        self.assertEqual(list(quality["buckets"]["long-600/prompt"]), ["1-511", "512-1023"])
        self.assertEqual(list(quality["buckets"]["long-600/served"]), ["1-31", "32-63"])
        # The engine was given exactly the frozen ids: the forced continuation is the text's own.
        self.assertEqual(engine.scored[0], ([1, 7, 8], [7, 9, 8, 7]))
        self.assertEqual((quality["honesty"]["passed"], quality["honesty"]["max_abs_logprob_diff"]), (True, 0.0))
        self.assertTrue(quality["passed"])
        self.assertEqual(self.gate(current)["state"], "pass")
        self.assertIn("served replies scored alike", self.gate(current)["detail"])
        self.assertNotIn("how many tokens its decode step holds", self.gate(current)["detail"])

    def test_a_sets_share_of_the_budget_carries_its_spread_over_its_positions(self):
        ref = {"logprob": -1.0, "top_ids": [7, 8], "top_logprobs": [math.log(0.6), math.log(0.3)]}
        same = {"logprob": -1.0, "top": [[7, math.log(0.6)], [8, math.log(0.3)]]}
        moved = {"logprob": -1.0, "top": [[7, math.log(0.3)], [8, math.log(0.6)]]}
        limits = {"kld_mean_max": 0.05, "kld_p99_max": 0.5, "ppl_ratio_max": 1.05}
        # 6,400 positions; one 64-position stretch moved: the p99 rests on whether a resample holds that stretch.
        rows = [moved if 1000 <= i < 1064 else same for i in range(6400)]
        found = metrics.budget_spread([ref] * 6400, rows, limits, block=64, draws=200, seed=0)
        self.assertEqual(found, metrics.budget_spread([ref] * 6400, rows, limits, block=64, draws=200, seed=0))
        whole = metrics.budget_used(metrics.text_quality([ref] * 6400, rows), limits)
        self.assertLess(found["budget_used"]["p05"], whole)
        self.assertGreater(found["budget_used"]["p95"], whole)
        self.assertEqual(found["kld_p99"]["p05"], 0.0)   # resamples that miss the stretch
        self.assertEqual(found["method"], "block bootstrap: 200 resamples of 64-position blocks")
        even = metrics.budget_spread([ref] * 6400, [same] * 6400, limits)
        self.assertEqual((even["budget_used"]["p05"], even["budget_used"]["p95"]), (0.0, 0.0))
        self.assertIsNone(metrics.budget_spread([ref] * 10, [same] * 10, limits))   # a single block
        # Every set and path carries it, and status prints the worst set's beside its share.
        result, current = self.measure(self.Engine(self, drift_from=500, shift=0.3, prompt_only=True))
        self.assertIsNone(result["quality"]["sets"]["conversations/served"].get("budget_spread"))   # one block
        spread = result["quality"]["sets"]["long-600/prompt"]["budget_spread"]
        self.assertEqual(current["kpis"]["kl_divergence"]["budget_used_spread"], spread["budget_used"])
        self.assertIn(f"(long-600/prompt, {spread['budget_used']['p05']:.0%}-{spread['budget_used']['p95']:.0%} over "
                      "resamples of its positions (5th-95th percentile))", status.render(current))

    def test_a_set_lists_the_positions_of_its_largest_kld_with_the_references_confidence(self):
        # A p99 decided by a few positions: which they are and how sure the reference was there (an engine that flips
        # a near-certain position, against one that moves a spread one), reported, not judged.
        sure = {"logprob": math.log(0.98), "top_ids": [7, 8], "top_logprobs": [math.log(0.98), math.log(0.01)]}
        spread = {"logprob": math.log(0.4), "top_ids": [7, 8], "top_logprobs": [math.log(0.4), math.log(0.35)]}
        same = {"logprob": math.log(0.98), "top": [[7, math.log(0.98)], [8, math.log(0.01)]]}
        flipped = {"logprob": math.log(0.01), "top": [[8, math.log(0.98)], [7, math.log(0.01)]]}
        moved = {"logprob": math.log(0.3), "top": [[7, math.log(0.3)], [8, math.log(0.45)]]}
        reference = [sure, sure, spread, sure]
        found = metrics.worst_positions(reference, [same, flipped, moved, same],
                                        [("a", 0), ("a", 1), ("b", 0), ("b", 1)], count=2)
        self.assertEqual([(row["text"], row["offset"]) for row in found], [("a", 1), ("b", 0)])
        self.assertAlmostEqual(found[0]["reference_top1_probability"], 0.98)
        self.assertAlmostEqual(found[0]["engine_logprob"], math.log(0.01))
        self.assertGreater(found[0]["kld"], found[1]["kld"])
        # Every set and path of a run carries them, offsets in their texts.
        result, _ = self.measure(self.Engine(self, drift_from=500, shift=0.3, prompt_only=True))
        worst = result["quality"]["sets"]["long-600/prompt"]["worst_positions"]
        self.assertEqual(len(worst), 8)
        self.assertTrue(all(row["offset"] >= 499 for row in worst), worst)   # the row scoring token 500 on

    def test_an_in_process_adapters_scores_are_development_evidence_not_a_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            prepared = fixture(data)
            texts = prepared["quality"]
            with patch.object(runner.fixed, "load", return_value={t["id"]: [
                    {"logprob": math.log(0.5), "top_ids": [token] + [(token + j) % 1000 for j in range(1, 16)],
                     "top_logprobs": [math.log(0.5)] + [math.log(0.5 / 15)] * 15}
                    for token in (t["prompt_ids"] + t["continuation_ids"])[1:]] for t in texts}):
                result = run_full(MOCK, "unused-model", data, data / "result.json", {"max_context": 128},
                                    parts=("quality",), log=lambda message: None)
        quality = result["quality"]
        self.assertEqual((quality["status"], quality["evidence"], quality["passed"]), ("scored", "development", True))
        self.assertIsNone(quality["honesty"]["passed"])   # no chat API to reply over
        gate = next(g for g in result["status"]["gates"] if g["name"] == "quality")
        self.assertEqual(gate["state"], "unmeasured")
        self.assertTrue(gate["detail"].startswith("development evidence from the adapter's own scores, not a gate result "
                                                  "(every set within the budget)"))
        self.assertIn("quality  pass (development evidence: the adapter's own scores, not a gate result)",
                      status.render(result["status"]))

    def test_drift_is_attributed_to_the_declared_exact_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            texts = fixture(data)["quality"]
            reference = {t["id"]: [{"logprob": math.log(0.5), "top_ids": [token] + [(token + j) % 1000 for j in range(1, 16)],
                                    "top_logprobs": [math.log(0.5)] + [math.log(0.5 / 15)] * 15}
                                   for token in (t["prompt_ids"] + t["continuation_ids"])[1:]] for t in texts}
            # The mock moves 0.2 of the probability off each text token; one variant restores all of it, one half.
            config = {"max_context": 128, "score_drift": 0.2,
                      "exact_variants": {"all exact": {"score_drift": 0.0},
                                         "half": {"config": {"score_drift": 0.1}, "description": "one group exact"}}}
            opened = []
            original = adapters.open_engine

            def counting(module, model, config, *args, **kwargs):
                opened.append(config.get("score_drift"))
                return original(module, model, config, *args, **kwargs)
            with patch.object(runner.fixed, "load", return_value=reference), patch.object(runner, "open_engine", counting), \
                    patch.object(quality_checks, "open_engine", counting):
                result = run_full(MOCK, "unused-model", data, data / "result.json", config, parts=("quality",),
                                    log=lambda message: None, quality_budget={"ppl_ratio_max": 2.0, "kld_mean_max": 1.0,
                                                                              "kld_p99_max": 1.0},
                                    attribute_drift=True)
                plain = run_full(MOCK, "unused-model", data, data / "plain.json", config, parts=("quality",),
                                   log=lambda message: None)
        self.assertEqual(opened, [0.2, 0.0, 0.1, 0.2])   # the engine, each variant after it, then the plain run's
        found = result["quality"]["attribution"]
        base = found["base"]["conversations/served"]
        self.assertGreater(base, 0)
        whole, half = found["variants"]["all exact"], found["variants"]["half"]
        self.assertAlmostEqual(whole["budget_used"]["conversations/served"], 0.0)
        self.assertAlmostEqual(whole["share"]["conversations/served"], base)
        self.assertTrue(0 < half["share"]["conversations/served"] < base)
        self.assertEqual((half["description"], half["config"]), ("one group exact", {"score_drift": 0.1}))
        self.assertNotIn("attribution", plain["quality"])   # only on request
        self.assertEqual(found["baseline"]["status"], "missing")   # the data holds no 16-bit baseline, and says so
        # the quality terms the run judged by, in the engine's spec with their sources (crit_core.spec)
        limits = result["engine"]["spec"]["values"]["quality_limits"]
        self.assertEqual((limits["source"], limits["value"]["kld_mean_max"]), ("user", 1.0))
        text = status.render(result["status"])
        self.assertIn("drift attribution (share of the budget each exact variant takes away", text)
        self.assertIn("no 16-bit baseline (missing)", text)
        # The prompt positions' share leaves out their perplexity ratio (protocol quality.prompt_perplexity).
        self.assertIn(f"all exact conversations/served {base:+.0%} (0% with it exact), "
                      f"conversations/prompt {found['base']['conversations/prompt']:+.0%} (0% with it exact); half", text)
        missing = quality_checks.run_attribution(None, None, {}, {}, runner.load_json(runner.EVAL_DIR / "protocol.json"),
                                         lambda m: None, None, {}, None, result["quality"], None, mode="preserve")
        self.assertEqual(missing["status"], "unmeasured")

    def test_a_set_far_over_the_budget_stops_the_scoring(self):
        # protocol quality.fail_fast: the conversations drift ten times the budget's mean KLD, so the long set is not
        # scored, and the result says why; drift within that factor scores every set as before.
        engine = self.Engine(self, drift_from=0, shift=6.0)
        result, current = self.measure(engine)
        quality = result["quality"]
        self.assertEqual(list(quality["sets"]), ["conversations/prompt", "conversations/served"])
        self.assertIn("conversations/prompt drifts a mean KLD", quality["stopped_early"])
        self.assertEqual(quality["skipped"], {"long-600": quality["stopped_early"]})
        # The conversations were scored (then their honesty replies rescored); the long text never was.
        self.assertEqual([prompt for prompt, _ in engine.scored], [[1, 7, 8], [2, 8]] * 2)
        self.assertEqual((quality["passed"], self.gate(current)["state"]), (False, "fail"))
        mild = self.measure(self.Engine(self, drift_from=0, shift=0.5))[0]["quality"]
        self.assertNotIn("stopped_early", mild)
        self.assertIn("long-600/prompt", mild["sets"])

    def test_drift_past_a_position_shows_in_its_bucket_and_fails_the_set(self):
        result, current = self.measure(self.Engine(self, drift_from=520, shift=2.0))
        buckets = result["quality"]["buckets"]["long-600/prompt"]
        self.assertEqual(buckets["1-511"]["kld_mean"], 0.0)
        self.assertGreater(buckets["512-1023"]["kld_mean"], 0.05)
        sets = result["quality"]["sets"]
        self.assertFalse(sets["long-600/served"]["passed"])   # every served position is past 520
        self.assertTrue(sets["conversations/served"]["passed"])
        gate = self.gate(current)
        self.assertEqual(gate["state"], "fail")
        self.assertIn("long-600/served: ", gate["detail"])
        self.assertEqual(current["kpis"]["kl_divergence"]["worst_mean_set"], "long-600/served")

    def test_a_set_is_judged_against_the_references_own_spread_where_that_exceeds_the_budget(self):
        # protocol quality.spread: where the reference disagrees with itself by more than the budget (a model that
        # amplifies rounding), the set's limits become twice that spread, and the result and status say so.
        budget = {"ppl_ratio_max": 1.05, "kld_mean_max": 0.05, "kld_p99_max": 0.5}
        limits, raised = quality_checks.set_limits(budget, {"kld_mean": 0.2, "kld_p99": 0.1, "ppl_ratio": 0.8}, 2.0)
        self.assertEqual((limits, raised), ({"ppl_ratio_max": 1.4, "kld_mean_max": 0.4, "kld_p99_max": 0.5},
                                            ["kld_mean_max", "ppl_ratio_max"]))
        self.assertEqual(quality_checks.set_limits(budget, {"kld_mean": 1e-7, "kld_p99": 1e-6, "ppl_ratio": 1.0}, 2.0),
                         (budget, []))
        self.assertEqual(quality_checks.set_limits(budget, None, 2.0), (budget, []))
        failing = self.measure(self.Engine(self, drift_from=520, shift=2.0))[0]["quality"]
        self.assertFalse(failing["sets"]["long-600/served"]["passed"])
        spread = {"long-600/served": {"kld_mean": 5.0, "kld_p99": 20.0, "ppl_ratio": 4.0},
                  "long-600/prompt": {"kld_mean": 5.0, "kld_p99": 20.0, "ppl_ratio": 4.0}}
        result, current = self.measure(self.Engine(self, drift_from=520, shift=2.0), spread=spread)
        sets = result["quality"]["sets"]
        self.assertTrue(sets["long-600/served"]["passed"] and sets["long-600/prompt"]["passed"])
        self.assertEqual(sets["long-600/served"]["raised"], ["kld_mean_max", "kld_p99_max", "ppl_ratio_max"])
        self.assertEqual(sets["long-600/served"]["limits"], {"ppl_ratio_max": 7.0, "kld_mean_max": 10.0, "kld_p99_max": 40.0})
        self.assertEqual(sets["long-600/served"]["reference_spread"], spread["long-600/served"])
        self.assertNotIn("raised", sets["conversations/served"])   # no spread stored for it: the budget as is
        self.assertEqual(self.gate(current)["state"], "pass")
        self.assertIn("judged against the reference's own spread: long-600/prompt", self.gate(current)["detail"])

    def test_speed_raises_a_sets_limits_to_twice_its_own_formats_cost(self):
        # protocol quality.allowance: in speed, a set whose checkpoint's own declared activation format costs more
        # than the mode's limits is judged against factor (2) times that cost; the result and status say so.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        self.assertEqual((protocol["quality"]["allowance"]["factor"], protocol["quality"]["allowance"]["modes"]),
                         (2, ["speed"]))
        budget = quality_checks.quality_thresholds(protocol, mode="speed")
        failing = self.measure(self.Engine(self, drift_from=520, shift=2.5), thresholds=budget)[0]["quality"]
        self.assertFalse(failing["sets"]["long-600/served"]["passed"])
        own = {"kld_mean": 5.0, "kld_p99": 20.0, "ppl_ratio": 4.0}
        allowance = {"factor": 2.0, "sets": {"long-600/served": own, "long-600/prompt": own},
                     "keys": list(quality_checks.QUALITY_KEYS)}
        result, current = self.measure(self.Engine(self, drift_from=520, shift=2.5), thresholds=budget,
                                       allowance=allowance)
        quality = result["quality"]
        served = quality["sets"]["long-600/served"]
        self.assertTrue(served["passed"] and quality["sets"]["long-600/prompt"]["passed"])
        self.assertEqual(served["limits"], {"ppl_ratio_max": 7.0, "kld_mean_max": 10.0, "kld_p99_max": 40.0})
        self.assertEqual((served["allowance"], served["allowance_raised"]),
                         (own, ["kld_mean_max", "kld_p99_max", "ppl_ratio_max"]))
        self.assertEqual(quality["sets"]["long-600/prompt"]["allowance_raised"], ["kld_mean_max", "kld_p99_max"])
        self.assertNotIn("allowance_raised", quality["sets"]["conversations/served"])   # none stored for it
        self.assertEqual(quality["sets"]["conversations/served"]["limits"], budget)
        self.assertEqual(quality["allowance"], {"status": "applied", "factor": 2.0,
                                                "keys": ["ppl_ratio_max", "kld_mean_max", "kld_p99_max"]})
        self.assertEqual(self.gate(current)["state"], "pass")
        self.assertIn("judged with the checkpoint's own declared format as allowance: long-600/prompt (kld_mean <= 10",
                      self.gate(current)["detail"])
        # A run's own budget wins: the limits it sets are not raised.
        mine = {**budget, "kld_p99_max": 0.5}
        kept = self.measure(self.Engine(self, drift_from=520, shift=2.5), thresholds=mine,
                            allowance={**allowance, "keys": ["ppl_ratio_max", "kld_mean_max"]})[0]["quality"]
        self.assertEqual(kept["sets"]["long-600/served"]["limits"]["kld_p99_max"], 0.5)
        self.assertEqual(kept["sets"]["long-600/served"]["allowance_raised"], ["kld_mean_max", "ppl_ratio_max"])
        self.assertFalse(kept["sets"]["long-600/served"]["passed"])

    def test_a_missing_allowance_is_said_and_the_mode_judges_alone(self):
        # A checkpoint that declares quantized activations whose data holds no allowance: the mode's limits as they
        # are, and the result, log and status say why.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        budget = quality_checks.quality_thresholds(protocol, mode="speed")
        missing = {"missing": "no allowance for them", "sets": {}}
        result, current = self.measure(self.Engine(self, drift_from=520, shift=2.5), thresholds=budget,
                                       allowance=missing)
        quality = result["quality"]
        self.assertEqual(quality["allowance"], {"status": "missing", "reason": "no allowance for them"})
        self.assertFalse(quality["sets"]["long-600/served"]["passed"])
        self.assertTrue(all(s["limits"] == budget or s["limits"] == {k: v for k, v in budget.items()
                                                                       if k != "ppl_ratio_max"}
                            for s in quality["sets"].values()))
        self.assertTrue(all("allowance_raised" not in s for s in quality["sets"].values()))
        self.assertIn("; no allowance for them", self.gate(current)["detail"])
        self.assertNotIn("allowance", self.measure(self.Engine(self))[0]["quality"])   # none: nothing said

    def test_speed_judges_every_set_by_its_own_budget(self):
        # protocol quality.mode_thresholds: a drift preserve's budget fails passes speed's; without an allowance the
        # mode's limits stand as they are.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        failing = self.measure(self.Engine(self, drift_from=520, shift=0.6))[0]["quality"]["sets"]["long-600/served"]
        self.assertFalse(failing["passed"])
        budget = quality_checks.quality_thresholds(protocol, mode="speed")
        result, current = self.measure(self.Engine(self, drift_from=520, shift=0.6), thresholds=budget)
        sets = result["quality"]["sets"]
        self.assertTrue(all(s["passed"] for s in sets.values()))
        self.assertEqual(sets["long-600/served"]["limits"], budget)
        self.assertNotIn("allowance_raised", sets["long-600/served"])
        self.assertEqual(self.gate(current)["state"], "pass")

    def test_drift_in_the_prefill_alone_fails_the_prompt_positions(self):
        # A prefill that drifts while decode does not: every reply's first token comes from that arithmetic.
        result, current = self.measure(self.Engine(self, drift_from=520, shift=2.0, prompt_only=True))
        self.assertGreater(result["quality"]["buckets"]["long-600/prompt"]["512-1023"]["kld_mean"], 0.05)
        sets = result["quality"]["sets"]
        self.assertFalse(sets["long-600/prompt"]["passed"])
        self.assertTrue(sets["long-600/served"]["passed"] and sets["conversations/prompt"]["passed"])
        gate = self.gate(current)
        self.assertEqual(gate["state"], "fail")
        self.assertIn("long-600/prompt: ", gate["detail"])

    def test_the_prompt_positions_report_their_perplexity_ratio_without_judging_it(self):
        # protocol quality.prompt_perplexity: the prompt positions are judged by KLD alone.
        result, current = self.measure(self.Engine(self, drift_from=520, shift=2.0, prompt_only=True),
                                       spread={"long-600/prompt": {"kld_mean": 5.0, "kld_p99": 20.0, "ppl_ratio": 1.0}})
        prompt = result["quality"]["sets"]["long-600/prompt"]
        self.assertNotIn("ppl_ratio_max", prompt["limits"])
        self.assertGreater(prompt["ppl_ratio"], 1.05)
        self.assertTrue(prompt["passed"])
        self.assertIn("ppl_ratio_max", result["quality"]["sets"]["long-600/served"]["limits"])

    def test_every_line_says_a_prompt_ratio_over_the_budget_is_reported_not_judged(self):
        # A prompt set's PPL over the budget's limit (x1.10 against preserve's x1.05, say) is no pass and no failure,
        # in either mode: the log, the status line and crit eval compare say it is reported; served sets judge it.
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        texts = self.texts()
        spread = {"long-600/prompt": {"kld_mean": 5.0, "kld_p99": 20.0, "ppl_ratio": 1.0}}
        for mode in ("preserve", "speed"):
            with self.subTest(mode=mode):
                thresholds = quality_checks.quality_thresholds(protocol, mode=mode)
                lines = []
                quality = quality_checks.run_quality(
                    self.Engine(self, drift_from=520, shift=2.0 if mode == "preserve" else 8.0, prompt_only=True),
                    {"max_context": 2048, "served": True}, {"quality": texts}, protocol, lines.append,
                    self.reference(texts), thresholds, spread, mode=mode)
                prompt = quality["sets"]["long-600/prompt"]
                self.assertGreater(prompt["ppl_ratio"], thresholds["ppl_ratio_max"])
                self.assertTrue(prompt["passed"])
                line = next(line for line in lines if line.startswith("quality long-600/prompt: KLD"))
                self.assertIn(f"PPL x{prompt['ppl_ratio']:.4f} (reported, not judged: protocol "
                              "quality.prompt_perplexity)", line)
                served = next(line for line in lines if line.startswith("quality long-600/served: KLD"))
                self.assertNotIn("reported, not judged", served)
                result = {**MEASURED, "requirements": {**MEASURED["requirements"], "quality_mode": mode},
                          "engine": {"speculative": False}, "quality": quality, "model_sha256": "m",
                          "suite_sha256": "s", "protocol": protocol["protocol"], "speed": speed_part({"a": {}})}
                text = status.render(status.build(result, protocol))
                worst = status.build(result, protocol)["kpis"]["perplexity"]
                self.assertTrue(worst["worst_set"].endswith("/served"))
                self.assertIn(f"PPL ×{worst['worst_ratio']:.4f} ({worst['worst_set']}, limit "
                              f"{thresholds['ppl_ratio_max']}; the prompt positions' PPL is reported, not judged)", text)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "result.json"
                    row = {**result, "label": "x", "engine": {"name": "e", "speculative": False}, "host": {"platform": "p"}}
                    path.write_text(json.dumps({k: v for k, v in row.items() if k != "speed"}))
                    table = report.compare([path])
                row = next(line for line in table.splitlines() if "Quality: long-600/prompt" in line)
                self.assertIn(f"PPL ×{prompt['ppl_ratio']:.4f} (reported, not judged)", row)
                self.assertNotIn("reported", next(line for line in table.splitlines()
                                                  if "Quality: long-600/served" in line))

    def test_drift_in_the_decode_path_fails_the_served_positions(self):
        result, _ = self.measure(self.Engine(self, decode_drift=0.4))
        sets = result["quality"]["sets"]
        self.assertFalse(sets["conversations/served"]["passed"] or sets["long-600/served"]["passed"])
        self.assertEqual(sets["conversations/prompt"]["kld_mean"], 0.0)

    def test_a_scoring_path_other_than_the_serving_path_fails_the_honesty_check(self):
        # strict holds the paths to the honesty tolerance (relaxed, the default, bounds them looser)
        result, current = self.measure(self.Engine(self, served_shift=-0.01), exactness="strict")
        honesty = result["quality"]["honesty"]
        self.assertFalse(honesty["passed"])
        self.assertAlmostEqual(honesty["max_abs_logprob_diff"], 0.01)
        self.assertTrue(all(s["passed"] for s in result["quality"]["sets"].values()))   # the fixed texts score fine
        self.assertFalse(result["quality"]["passed"])
        self.assertIn("differ from the served ones", self.gate(current)["detail"])
        # The gate names the usual cause, a token's arithmetic depending on its decode step's width.
        self.assertIn("how many tokens its decode step holds", self.gate(current)["detail"])
        self.assertEqual(self.gate(current)["state"], "fail")

    def test_the_runs_budget_judges_the_sets(self):
        budget = {"ppl_ratio_max": 2.0, "kld_mean_max": 1.0, "kld_p99_max": 10.0}
        result, current = self.measure(self.Engine(self, drift_from=520, shift=0.4), budget)
        row = result["quality"]["sets"]["long-600/served"]
        self.assertTrue(row["passed"])
        self.assertAlmostEqual(row["budget_used"], max((row["ppl_ratio"] - 1) / 1.0, row["kld_mean"], row["kld_p99"] / 10))
        self.assertEqual(self.gate(current)["state"], "pass")

    def test_a_set_beyond_the_context_is_skipped_and_its_replies_not_checked(self):
        engine = self.Engine(self)
        result, current = self.measure(engine, max_context=100)
        self.assertEqual(list(result["quality"]["sets"]), ["conversations/prompt", "conversations/served"])
        self.assertEqual(result["quality"]["skipped"], {"long-600": "needs 641 tokens of context"})
        self.assertEqual(len(result["quality"]["honesty"]["replies"]), 2)
        self.assertIn("skipped: long-600, needs 641 tokens of context", self.gate(current)["detail"])

    def test_quality_without_reference_scores_or_a_score_call_is_unmeasured(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        texts = self.texts()
        quiet = lambda message: None  # noqa: E731
        missing = quality_checks.run_quality(self.Engine(self), {"max_context": 1000}, {"quality": texts}, protocol, quiet,
                                     None, {}, mode="preserve")
        self.assertIn("crit eval reference --model --data", missing["reason"])
        adapter = quality_checks.run_quality(object(), {"max_context": 1000}, {"quality": texts}, protocol, quiet,
                                     self.reference(texts), {}, mode="preserve")
        self.assertEqual(adapter["status"], "unsupported")
        base = {**MEASURED, "engine": {"speculative": False}}
        for quality in (missing, adapter):
            gate = self.gate(status.build({**base, "quality": quality}, protocol))
            self.assertEqual(gate["state"], "unmeasured")
        tiny = status.build({**base, "quality": {"status": "skipped", "reason": "no quality text fits"}}, protocol)
        self.assertEqual(self.gate(tiny)["state"], "fail")

    def test_a_baseline_compares_within_its_data_suite_and_major_version_only(self):
        now, _ = self.measure(self.Engine(self))
        now["speed"]["decode_score"] = 110.0
        before = {"model_sha256": "m", "suite_sha256": "s", "protocol": now["protocol"],
                  "requirements": {"quality_mode": "preserve"}, "speed": speed_part({}, decode_score=100.0),
                  "quality": {"sets": {"conversations/served": {"kld_mean": 0.01}}}}
        compared = status.changes(now, before)
        self.assertTrue(compared["comparable"])
        # Greedy decodes compare as greedy decodes only: no sampled suite, no decode change (never a speed).
        self.assertIsNone(compared["decode_score"])
        self.assertAlmostEqual(compared["greedy_decode_score"], 0.1)
        # With sampled suites at the same sampling, the decode change is the sampled one.
        now["sampled_speed"] = speed_part({}, status="measured", decode_score=99.0, sampling={"temperature": 1.0})
        before["sampled_speed"] = speed_part({}, status="measured", decode_score=90.0, sampling={"temperature": 1.0})
        self.assertAlmostEqual(status.changes(now, before)["decode_score"], 0.1)
        self.assertEqual(status.changes(now, dict(before, protocol="crit-eval-v5")),
                         {"comparable": False, "reason": "measured with crit-eval-v5"})
        for other in (dict(before, suite_sha256="older suite"), dict(before, model_sha256="other")):
            self.assertFalse(status.changes(now, other)["comparable"])
        # A baseline judged in the other quality mode does not compare: no KPI deltas, no stop record headroom from it. One that states no mode is refused, as every reader refuses it.
        speed = dict(before, requirements={"quality_mode": "speed"})
        self.assertEqual(status.changes(now, speed),
                         {"comparable": False, "reason": "judged in quality mode speed, this result in preserve"})
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        built = status.build(now, protocol, baseline=speed)
        self.assertEqual(built["baseline"], {"comparable": False,
                                             "reason": "judged in quality mode speed, this result in preserve"})
        starts = lambda found: [row["start"] for row in found["stop_record_headroom"]["kpis"]]  # noqa: E731
        self.assertTrue(any(starts(status.build(now, protocol, baseline=before))))
        self.assertFalse(any(starts(built)))
        with self.assertRaisesRegex(ValueError, "quality_mode is None"):
            status.changes(now, dict(before, requirements={}))

    def test_compare_shows_every_set_and_path(self):
        result, current = self.measure(self.Engine(self))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            row = {**result, "status": current, "engine": {"name": "e", "speculative": False}, "host": {"platform": "p"}}
            path.write_text(json.dumps({k: v for k, v in row.items() if k != "speed"}))
            table = report.compare([path, path])
        for name in ("conversations/served", "long-600/served"):
            self.assertIn(f"Quality: {name}", table)


class LongPromptTests(unittest.TestCase):
    """Retrieval up to the required context and request history."""

    def run_mock(self, directory, context_tokens=None, parts=runner.PARTS, **config):
        data = Path(directory)
        fixture(data)
        config = {"facts_from": FACTS, **config}
        return run_full(MOCK, "unused-model", data, data / "result.json", config, parts=parts, warmups=0,
                          repetitions=2, log=lambda message: None, context_tokens=context_tokens)

    def gates(self, result):
        return {g["name"]: g for g in result["status"]["gates"]}

    def test_retrieval_prompts_hold_every_fact_at_its_position(self):
        prepared = fixture(Path(tempfile.mkdtemp()))
        pieces = prepared["retrieval"]
        rule = runner.load_json(runner.EVAL_DIR / "protocol.json")["context"]["retrieval"]
        prompt = context.retrieval_prompt(pieces, 1000, rule["positions"])
        self.assertEqual(len(prompt), 1000)
        self.assertEqual((prompt[:2], prompt[-2:]), ([1, 2], [3, 4]))
        where = [prompt.index(fact["ids"][0]) for fact in pieces["facts"]]
        self.assertEqual(where, sorted(where))
        self.assertLess(where[0], 50)
        self.assertTrue(450 < where[1] < 550)
        self.assertGreater(where[2], 940)
        self.assertIsNone(context.retrieval_prompt(pieces, 12, rule["positions"]))
        self.assertEqual(context.retrieval_points(262144, rule), [4096, 32768, 131072, 262144])
        self.assertEqual(context.retrieval_points(8192, rule), [4096, 8192])
        text = context.token_text([FACTS, FACTS + 1, 5, FACTS + 2, 999, FACTS + 3], pieces["token_text"], [999])
        self.assertEqual(text, "ab�c")  # an id without text cannot complete an answer; output stops at 999

    def test_the_hub_profile_measures_the_curve_ends_at_its_context_and_loads_once(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            fixture(data)

            def run(**options):
                return run_full(MOCK, "unused-model", data, data / "result.json", {"facts_from": FACTS},
                                  warmups=0, log=lambda message: None, profile="hub", **options)
            result = run()
            with self.assertRaisesRegex(SystemExit, "200,000 tokens"):
                run(context_tokens=8192)
        self.assertEqual((result["profile"], result["context"]["tokens"]), ("hub", 200000))
        # No held-out prompts (their gate needs a baseline) and two sampled seeds.
        self.assertEqual(result["heldout"]["status"], "skipped")
        self.assertIn("needs a baseline", self.gates(result)["generality"]["detail"])
        self.assertNotIn("heldout", result["timing"]["parts"])
        self.assertEqual(result["sampled_speed"]["repetitions"], 2)
        self.assertEqual(len([s for s in result["sampled_speed"]["cases"]["short"]["samples"] if not s["warmup"]]), 2)
        self.assertEqual(sorted(result["context"]["points"], key=int), ["32768", "200000"])
        self.assertEqual(sorted(result["context"]["interpolated"], key=int), ["65536", "131072"])
        self.assertEqual(sorted(result["context"]["retrieval"]["points"], key=int), ["4096", "32768", "200000"])
        self.assertNotIn("lower_context", result["timing"]["parts"])
        gates = self.gates(result)
        self.assertEqual(gates["capacity"]["state"], "pass")
        self.assertEqual(gates["lower_context"]["state"], "unmeasured")
        self.assertIn("hub profile loads the engine once", gates["lower_context"]["detail"])
        self.assertEqual(result["status"]["profile"], "hub")

    def test_retrieval_finds_every_fact_up_to_the_required_context(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_mock(directory, 8192, parts=("context",))
        retrieval = result["context"]["retrieval"]
        self.assertEqual(list(retrieval["points"]), ["4096", "8192"])
        point = retrieval["points"]["8192"]
        # It shares the curve's prompt at 8,192 up to the curve case's tail, which is as long as the question's.
        self.assertEqual((point["prompt_tokens"], point["found"]), (8192 - 256, {"start": True, "middle": True, "end": True}))
        self.assertTrue(retrieval["passed"])
        self.assertEqual(self.gates(result)["retrieval"]["state"], "pass")

    def test_retrieval_fails_when_a_long_prompt_loses_its_facts_or_is_not_served(self):
        with tempfile.TemporaryDirectory() as directory:
            forgetful = self.run_mock(directory, 8192, parts=("context",), forgets_above=6000)
        points = forgetful["context"]["retrieval"]["points"]
        self.assertTrue(points["4096"]["passed"])
        self.assertFalse(points["8192"]["passed"])
        gate = self.gates(forgetful)["retrieval"]
        self.assertEqual(gate["state"], "fail")
        self.assertIn("8,192: start, middle, end fact not found", gate["detail"])
        # Capacity alone passes: the engine served the request, it just answered wrongly.
        self.assertEqual(self.gates(forgetful)["capacity"]["state"], "pass")
        with tempfile.TemporaryDirectory() as directory:
            failing = self.run_mock(directory, 8192, parts=("context",), fails_above_context=6000)
        self.assertEqual(failing["context"]["retrieval"]["points"]["8192"]["status"], "failed")
        self.assertIn("8,192: RuntimeError: out of device memory", self.gates(failing)["retrieval"]["detail"])

    def test_request_history_catches_state_left_by_a_long_request(self):
        with tempfile.TemporaryDirectory() as directory:
            clean = self.run_mock(directory, parts=("speed", "history"), max_context=128)
        history = clean["history"]
        self.assertEqual(set(history["cases"]), {"short", "long"})  # the shortest and the longest prompt
        self.assertEqual(history["served_between"], ["speed"])
        self.assertEqual(self.gates(clean)["request_history"]["state"], "pass")
        with tempfile.TemporaryDirectory() as directory:
            # Outputs change once a 50-token prompt has been served: every speed repetition already sees the
            # changed state, so only the fresh engine's output tells.
            drifting = self.run_mock(directory, parts=("speed", "history"), max_context=128, drifts_after_prompt=50)
        gates = self.gates(drifting)
        self.assertEqual(gates["repeatable"]["state"], "pass")
        self.assertEqual(gates["request_history"]["state"], "fail")
        self.assertIn("short differs at token 0", gates["request_history"]["detail"])
        # A gate in every exactness setting, the default relaxed among them.
        self.assertEqual(drifting["requirements"]["exactness"], "relaxed")

    def test_gates_of_parts_not_run_are_unmeasured(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")
        result = {"protocol": protocol["protocol"], "engine": {"speculative": False},
                  "requirements": {"exactness": "strict", "speculative_match": "reported",
                                   "quality_mode": "preserve"},
                  "speed": speed_part({"a": {}}),
                  "context": {"tokens": 8192, "points": {"8192": {"status": "measured"}},
                              "decode_text": {"source": "generated", "reason": "a fixture"}}}
        gates = {g["name"]: g["state"] for g in status.build(result, protocol)["gates"]}
        self.assertEqual((gates["request_history"], gates["retrieval"]), ("unmeasured", "unmeasured"))

    def test_a_drop_in_plain_greedy_equality_is_flagged_against_the_baseline(self):
        protocol = runner.load_json(runner.EVAL_DIR / "protocol.json")

        def result(*identical):
            return {**MEASURED, "engine": {"speculative": True}, "label": "parent",
                    "speculative_match": {"mode": "reported", "cases": {cid: {"identical": same, "first_difference": None if same else 3}
                                                                for cid, same in zip("abc", identical)}}}
        notes = status.build(result(True, False, False), protocol, result(True, True, True))["notes"]
        self.assertTrue(any("plain-greedy equality fell from 3/3 (parent) to 1/3 (b, c now differ)" in n
                            and "bug until a root cause is demonstrated" in n for n in notes))
        same = status.build(result(True, False, False), protocol, result(True, False, False))["notes"]
        self.assertFalse(any("equality fell" in n for n in same))

    def test_cli_parts_are_the_runners(self):
        from crit_eval import cli
        self.assertEqual(cli.PARTS, runner.PARTS)


class LongPrepareTests(unittest.TestCase):
    class Model(CharacterText):
        class tokenizer(CharacterText.tokenizer):
            vocab_size = 128

            @staticmethod
            def decode(ids):
                return "".join(chr(i) for i in ids)

        def render(self, messages, tools=None, add_generation_prompt=False, **variables):
            return "".join(f"<{m['role']}>{m['content']}" for m in messages) + ("<assistant>" if add_generation_prompt else "")

        def encode_chat(self, messages, tools=None, add_generation_prompt=False, **variables):
            return [ord(c) for c in self.render(messages, tools, add_generation_prompt)]

    def test_long_quality_prompts_render_to_their_length_from_their_messages(self):
        long = json.loads((ROOT / "crit_eval/suite/long.json").read_text(encoding="utf-8"))
        conversation = {"id": "c", "messages": [{"role": "user", "content": "Question?"}]}
        model = self.Model()
        messages = prepare.long_quality_messages(model, conversation, long["quality"]["preamble"],
                                                 prepare.filler_ids(model, long), 3000)
        prompt = prepare.quality_prompt(model, "c@3000", "long-3000", messages, "The answer.", 5)
        self.assertEqual(len(prompt["prompt_ids"]), 3000)
        self.assertEqual(prompt["continuation_ids"], [ord(c) for c in "The a"])   # the written answer, cut
        self.assertEqual(prompt["prompt_ids"], prepare.prompt_ids(model, prompt["messages"]))
        text = "".join(chr(i) for i in prompt["prompt_ids"])
        self.assertTrue(text.startswith("<user>The following background material"))
        self.assertTrue(text.endswith("---\n\nQuestion?<assistant>"))

    def test_quality_sets_are_the_conversations_and_each_long_length(self):
        long = json.loads((ROOT / "crit_eval/suite/long.json").read_text(encoding="utf-8"))
        quality = {"conversations": [{"id": c, "messages": [{"role": "user", "content": c}], "continuation": c * 3}
                                     for c in "ab"]}
        rule = {"long": {"prompt_tokens": [1000, 2000], "conversations": ["b", "a"]}, "continuation_tokens": 2}
        model = self.Model()
        prompts = prepare.quality_prompts(model, quality, long, prepare.filler_ids(model, long), rule)
        # One conversation per length, the i-th at the i-th length.
        self.assertEqual([(p["id"], p["set"]) for p in prompts],
                         [("a", "conversations"), ("b", "conversations"), ("b@1000", "long-1000"), ("a@2000", "long-2000")])
        self.assertEqual(prompts[0]["messages"], [{"role": "user", "content": "a"}])
        self.assertEqual([p["continuation_ids"] for p in prompts], [[97, 97], [98, 98], [98, 98], [97, 97]])

    def test_retrieval_pieces_spell_every_answer(self):
        long = json.loads((ROOT / "crit_eval/suite/long.json").read_text(encoding="utf-8"))
        model = self.Model()
        pieces = prepare.retrieval_pieces(model, long, prepare.filler_ids(model, long))
        prompt = context.retrieval_prompt(pieces, 20000, [0.02, 0.5, 0.97])
        self.assertEqual(len(prompt), 20000)
        text = context.token_text(prompt, pieces["token_text"])
        for fact in pieces["facts"]:
            self.assertEqual(text.count(fact["answer"]), 1)
        self.assertTrue(text.endswith("as STATION: identifier.<assistant>"))

    def test_suite_long_prompts_agree_with_the_protocol(self):
        protocol = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))
        long = json.loads((ROOT / "crit_eval/suite/long.json").read_text(encoding="utf-8"))
        quality = json.loads((ROOT / "crit_eval/suite/quality.json").read_text(encoding="utf-8"))
        self.assertTrue(set(protocol["quality"]["long"]["conversations"]) <= {c["id"] for c in quality["conversations"]})
        self.assertEqual(len(protocol["quality"]["long"]["conversations"]), len(protocol["quality"]["long"]["prompt_tokens"]))
        # Every quality prompt is the engine's to answer: no conversation ends with a reply of its own.
        self.assertTrue(all(c["messages"][-1]["role"] == "user" for c in quality["conversations"]))
        self.assertIn("{document}", long["quality"]["preamble"])
        filler = "".join((ROOT / "crit_eval/suite" / name).read_text(encoding="utf-8") for name in long["filler"])
        for fact in long["retrieval"]["facts"]:
            self.assertIn(fact["answer"], fact["text"])
            self.assertTrue(fact["answer"].isascii())
            self.assertNotIn(fact["answer"], filler)
        self.assertEqual(len(long["retrieval"]["facts"]), len(protocol["context"]["retrieval"]["positions"]))


HAS_REFERENCE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "safetensors"))


def scored_text(ref, ids, top_k, valid_vocab=None, long=False):
    """(target log-probabilities of ids[1:], their top_k ids) from the reference's score_texts of one text."""
    with tempfile.TemporaryDirectory() as scratch:
        targets, tops, _ = ref.score_texts([ids], top_k, valid_vocab, scratch, log=lambda m: None,
                                           long={0} if long else ())[0]
    return targets, tops


@unittest.skipUnless(HAS_REFERENCE, "needs torch, transformers and safetensors")
class ReferenceTests(unittest.TestCase):
    def test_long_prompts_score_like_eager_attention_without_its_mask(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from crit_eval.quality import attention, reference
        torch.manual_seed(0)
        config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096,
                             tie_word_embeddings=False)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as folder:
            Qwen3ForCausalLM(config).save_pretrained(folder)
            ids = torch.randint(0, 128, (2 * attention.QUERY_BLOCK + 100,)).tolist()
            eager = scored_text(reference.StreamingReference(folder, device), ids, 4, 128)
            chunked = scored_text(reference.StreamingReference(folder, device), ids, 4, 128, long=True)
        self.assertTrue(torch.equal(eager[1], chunked[1]))
        self.assertLess(float((eager[0] - chunked[0]).abs().max()), 1e-5)

    def test_cpu_layers_keep_the_torch_functions_a_package_kernel_would_take(self):
        # transformers swaps a modeling function for an installed package's device kernel (its hub_kernels
        # integration, fla's Triton kernels for a gated delta rule) whatever the tensors' device: the reference sends
        # CPU tensors to the modeling code's torch function and any other device's to the kernel, once per process.
        import sys
        import types
        import torch
        from crit_eval.quality import reference
        name = "transformers.models.crit_eval_test_kernels"
        module = types.ModuleType(name)
        scope = {}
        exec(compile("import functools\n"
                     "def decorate(torch_function, kernel):\n"
                     "    @functools.wraps(torch_function)\n"
                     "    def wrapped(*args, **kwargs):\n"
                     "        return kernel(*args, **kwargs)\n"
                     "    return wrapped\n", "/site/transformers/integrations/hub_kernels.py", "exec"), scope)
        calls = []

        def torch_rule(x, scale=1.0):
            calls.append("torch")
            return x * scale

        def kernel(x, scale=1.0, cu_seqlens=None):
            calls.append("kernel")
            return x
        torch_rule.__module__ = name
        module.rule, module.plain = scope["decorate"](torch_rule, kernel), torch_rule
        layer = type("Layer", (torch.nn.Module,), {"__module__": name})()
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name)
        self.assertEqual(reference.torch_paths_on_cpu(layer), [f"{name}.rule"])
        self.assertIs(module.plain, torch_rule)   # a function no package kernel wraps stays
        # A keyword only the kernel takes is left out of the torch call.
        self.assertTrue(torch.equal(module.rule(torch.ones(2), scale=2.0, cu_seqlens=None), torch.full((2,), 2.0)))
        module.rule(torch.ones(2, device="meta"))
        module.rule(torch.ones(2, device="meta"), scale=torch.ones(1))   # the first tensor argument's device decides
        self.assertEqual(calls, ["torch", "kernel", "kernel"])
        self.assertEqual(reference.torch_paths_on_cpu(layer), [])
        # transformers' own: a hybrid model's gated delta rule runs on the CPU with fla installed or not.
        if importlib.util.find_spec("transformers.models.qwen3_next"):
            from transformers.models.qwen3_next import modeling_qwen3_next
            hybrid = dict(self.tiny_models())["hybrid"]
            self.assertTrue(getattr(modeling_qwen3_next.torch_chunk_gated_delta_rule, "_crit_cpu_dispatch", False))
            with torch.no_grad():
                logits = hybrid.float().eval()(torch.tensor([[3, 5, 7, 9] * 20]), use_cache=False).logits
            self.assertTrue(bool(torch.isfinite(logits).all()))

    def tiny_models(self):
        """(name, model) for a Llama-style model and, where transformers has it, a hybrid one whose cache keeps
        linear-attention conv and recurrent states beside the full-attention layer's keys and values. Each runs its
        CPU forward on the modeling code's torch functions, as the reference does (reference.torch_paths_on_cpu): with a
        package's device kernels installed (fla) transformers would send it CPU tensors."""
        for name, model in self._tiny_models():
            from crit_eval.quality import reference
            reference.torch_paths_on_cpu(model)
            yield name, model

    def _tiny_models(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        yield "llama-style", Qwen3ForCausalLM(Qwen3Config(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, tie_word_embeddings=False))
        if importlib.util.find_spec("transformers.models.qwen3_next"):
            from transformers import Qwen3NextConfig, Qwen3NextForCausalLM
            model = Qwen3NextForCausalLM(Qwen3NextConfig(
                vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                linear_key_head_dim=16, linear_value_head_dim=16, moe_intermediate_size=32,
                shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
                max_position_embeddings=4096, tie_word_embeddings=False,
                layer_types=["linear_attention"] * 3 + ["full_attention"]))
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(torch.randn_like(param) * 0.05)   # off the initialisation (zero norms)
            yield "hybrid", model

    def layer_major_models(self):
        """tiny_models, and where transformers has them a Gemma 4 text model (sliding and full layers, so the forward
        reads two layers' caches) and a qwen4_exp one (n-gram context, full positions and an indexer in the cache)."""
        import torch
        yield from self.tiny_models()
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig
        torch.manual_seed(0)
        yield "gemma4", Gemma4ForCausalLM(Gemma4TextConfig(
            vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, num_global_key_value_heads=1, head_dim=16, global_head_dim=32, sliding_window=40,
            max_position_embeddings=1024, layer_types=["sliding_attention"] * 3 + ["full_attention"],
            hidden_size_per_layer_input=0, tie_word_embeddings=True))
        if importlib.util.find_spec("transformers.models.qwen4_exp"):
            from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
            model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig(
                vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                linear_value_head_dim=16, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                num_experts=4, num_experts_per_tok=2, hc_lowrank=8, ple_layer_ids=[2], ngram_vocab_size_base=50,
                split_ngram_parts=3, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8,
                indexer_compress_ratio=4, eos_token_id=1, max_position_embeddings=4096, tie_word_embeddings=False,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                                 "mrope_section": [2, 1, 1], "mrope_interleaved": True}))
            with torch.no_grad():
                for param in model.parameters():
                    param.add_(torch.randn_like(param) * 0.05)
            from crit_eval.quality import reference
            reference.torch_paths_on_cpu(model)
            yield "qwen4_exp", model

    def score_texts(self, folder, texts, **patches):
        """(rows, log lines, layer loads) of StreamingReference.score_texts on the saved model, with `patches`
        ({attribute: replacement}) set on the reference first."""
        from crit_eval.quality import reference
        ref = reference.StreamingReference(folder, "cpu")
        for name, value in patches.items():
            setattr(ref, name, value)
        loads, layer, logged = [], ref.layer, []

        def counted(index, upcoming=None):
            loads.append(index)
            return layer(index, upcoming)
        ref.layer = counted
        with tempfile.TemporaryDirectory() as scratch:
            rows = ref.score_texts(texts, 4, None, Path(scratch) / "states", log=logged.append, long={len(texts) - 1})
        return rows, logged, loads

    def test_layer_major_texts_load_each_layer_once_where_the_forward_allows(self):
        # All chunks of every text run on a layer while it is loaded, but for the layers up to the one whose cache
        # state the forward reads between chunks; the rows equal the chunk-major order's exactly.
        import torch
        from crit_eval.quality import prompt_state, reference
        torch.manual_seed(2)
        texts = [torch.randint(2, 128, (n,)).tolist() for n in (150, 37, 260)]
        for name, model in self.layer_major_models():
            with tempfile.TemporaryDirectory() as folder, patch.object(reference, "PROMPT_CHUNK", 64):
                model.float().eval().save_pretrained(folder)
                count = reference.StreamingReference(folder, "cpu")._layer_count()
                rows, _, loads = self.score_texts(folder, texts)
                chunked, _, rounds = self.score_texts(
                    folder, texts, _layer_major=unittest.mock.Mock(side_effect=prompt_state._OrderUnsafe("forced")))
                for a, b in zip(rows, chunked):
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)), name)
                self.assertEqual(len(rounds), 5 * count, name)   # five chunks of the longest text, each a round
                # The llama-style forward reads layer 0, which runs every chunk while it is loaded: each layer loads
                # once. The others read their only full-attention layer, the last, which leaves nothing to save.
                self.assertLessEqual(len(loads), len(rounds), name)
                if name == "llama-style":
                    self.assertEqual(sorted(loads), list(range(count)))

    def test_texts_sharing_leading_chunks_run_them_once_with_the_same_rows(self):
        # Two texts with the same first two chunks (the long quality texts' shared document) run those chunks once:
        # the follower's cache is the leader's after them, its rows the same bytes as scoring it on its own.
        import torch
        from crit_eval.quality import prompt_state, reference
        torch.manual_seed(5)
        prefix = torch.randint(2, 128, (150,)).tolist()
        texts = [prefix + torch.randint(2, 128, (30,)).tolist(), torch.randint(2, 128, (37,)).tolist(),
                 prefix + torch.randint(2, 128, (25,)).tolist(), torch.randint(2, 128, (90,)).tolist()]
        for name, model in self.layer_major_models():
            with tempfile.TemporaryDirectory() as folder, patch.object(reference, "PROMPT_CHUNK", 64):
                model.float().eval().save_pretrained(folder)
                shared, logged, _ = self.score_texts(folder, texts)
                alone, _, _ = self.score_texts(folder, texts, share_prefixes=False)
                # Prompt states on disk only, in memory only, or split between the two: the same rows.
                for memory in (0, 1 << 40, 1 << 14):
                    stored, _, _ = self.score_texts(folder, texts, state_memory=memory)
                    for a, b in zip(stored, alone):
                        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)), (name, memory))
                for a, b in zip(shared, alone):
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)), name)
                self.assertTrue(any("text 3 shares its first 128 tokens with text 1" in line for line in logged),
                                (name, logged))
        self.assertEqual(prompt_state._shared_chunks([[[1], [2], [3]], [[1], [2], [4]], [[1], [2]], [[1]]], set()),
                         [(None, 0), (0, 2), (0, 1), (None, 0)])
        self.assertEqual(prompt_state._shared_chunks([[[1], [2]], [[1], [2]]], {1}), [(None, 0), (None, 0)])

    def test_state_the_forward_keeps_on_a_cache_layer_stays_with_the_caches_own(self):
        # A forward that keeps a position history on a cache layer and reads its values before any layer runs (as
        # transformers 5.23's qwen4_exp keeps its indexers' positions on the first indexed layer): the history is the
        # forward's, so it is never paged out with the layer's own tensors, and every order (layer-major, sharing a
        # prefix, chunk-major) scores the rows of the model without it, its chunks placed by the history.
        import torch
        from transformers import DynamicCache, Qwen3Model
        from crit_eval.quality import prompt_state, reference
        torch.manual_seed(5)
        prefix = torch.randint(2, 128, (150,)).tolist()
        texts = [prefix + torch.randint(2, 128, (30,)).tolist(), torch.randint(2, 128, (37,)).tolist(),
                 prefix + torch.randint(2, 128, (25,)).tolist(), torch.randint(2, 128, (90,)).tolist()]
        original = Qwen3Model.forward

        def keeping(self, input_ids=None, past_key_values=None, position_ids=None, use_cache=None, **kwargs):
            if past_key_values is None and use_cache:
                past_key_values = DynamicCache(config=self.config)
            if past_key_values is not None:
                layer = past_key_values.layers[1]
                seen = getattr(layer, "history", None)
                start = 0 if seen is None else int(seen[-1]) + 1   # the history's values, not its length
                position_ids = torch.arange(start, start + input_ids.shape[1], device=input_ids.device)[None]
                layer.history = position_ids[0] if seen is None else torch.cat([seen, position_ids[0]])
            return original(self, input_ids=input_ids, past_key_values=past_key_values, position_ids=position_ids,
                            use_cache=use_cache, **kwargs)
        name, model = next(self.tiny_models())
        with tempfile.TemporaryDirectory() as folder, patch.object(reference, "PROMPT_CHUNK", 64):
            model.float().eval().save_pretrained(folder)
            plain, _, _ = self.score_texts(folder, texts, share_prefixes=False)
            with patch.object(Qwen3Model, "forward", keeping):
                runs = {"layer-major": self.score_texts(folder, texts, share_prefixes=False),
                        "shared": self.score_texts(folder, texts),
                        "chunk-major": self.score_texts(folder, texts, share_prefixes=False, _layer_major=unittest.mock.Mock(
                            side_effect=prompt_state._OrderUnsafe("forced")))}
        for order, (rows, logged, _) in runs.items():
            self.assertFalse(any("each text runs whole" in line for line in logged), (order, logged))
            for a, b in zip(rows, plain):
                self.assertLess(float((a[0] - b[0]).abs().max()), 1e-5, order)
                self.assertEqual(a[1].tolist(), b[1].tolist(), order)
        self.assertTrue(any("text 3 shares its first 128 tokens with text 1" in line for line in runs["shared"][1]), runs["shared"][1])
        self.assertFalse(any("chunk by chunk" in line for line in runs["layer-major"][1]), runs["layer-major"][1])

    def test_the_reference_stores_its_own_spread_on_the_long_texts(self):
        # protocol quality.spread: texts of at least from_tokens tokens are scored again under TF32 matmuls, and how
        # far that run lands from the stored scores is stored per set and path; on the CPU (no TF32) the runs agree.
        import torch
        from crit_eval.quality import fixed, reference
        torch.manual_seed(7)
        texts = {"a@150": (torch.randint(2, 128, (150,)).tolist(), False), "b": (torch.randint(2, 128, (37,)).tolist(), False)}
        layout = {"a@150": ("long-150", 100), "b": ("conversations", 20)}
        rule = {"from_tokens": 100, "perturbation": "tf32", "factor": 2}
        name, model = next(self.tiny_models())
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as data:
            model.float().eval().save_pretrained(folder)
            ref = reference.StreamingReference(folder, "cpu")
            logged = []
            how = reference.store_texts(ref, texts, 4, None, data, "m", log=logged.append, spread=rule, layout=layout)
            self.assertEqual((how["method"], how["spread"]), ("scored", "scored"))
            identity = {**ref.identity("m"), **fixed.identity(texts, 4, None)}
            spread = fixed.load_spread(data, {**identity, "spread_perturbation": "tf32"})
            self.assertEqual(sorted(spread), ["long-150/prompt", "long-150/served"])
            self.assertEqual((spread["long-150/prompt"]["targets"], spread["long-150/served"]["targets"]), (99, 50))
            self.assertLess(max(row["kld_mean"] for row in spread.values()), 1e-6)
            self.assertTrue(any(line.startswith("reference spread long-150/prompt") for line in logged), logged)
            self.assertIsNone(fixed.load_spread(data, {**identity, "spread_perturbation": "none"}))   # another's
            import torch as t
            self.assertFalse(t.backends.cuda.matmul.allow_tf32)   # the pass leaves TF32 as it found it
            # Stored under the same identity: neither pass runs again; a rule no text reaches stores none.
            again = reference.store_texts(ref, texts, 4, None, data, "m", log=lambda m: None, spread=rule, layout=layout)
            self.assertEqual((again["method"], again["spread"]), ("stored", "stored"))
            self.assertEqual(reference.store_texts(ref, texts, 4, None, data, "m", log=lambda m: None, layout=layout,
                                                   spread={**rule, "from_tokens": 1000})["spread"], "none")

    def test_a_tiny_spread_on_the_short_texts_skips_the_long_texts_second_run(self):
        # protocol quality.spread.probe: the texts below below_tokens run first; a spread far below the level that
        # would raise a limit leaves the longer texts unscored (their sets judged against the budget alone), and
        # one that is not tiny scores them too.
        import torch
        from unittest import mock
        from crit_eval.quality import fixed, reference
        torch.manual_seed(7)
        texts = {"a@150": (torch.randint(2, 128, (150,)).tolist(), False), "b": (torch.randint(2, 128, (37,)).tolist(), False)}
        layout = {"a@150": ("long-150", 100), "b": ("conversations", 20)}
        rule = {"from_tokens": 0, "perturbation": "tf32", "factor": 2, "probe": {"below_tokens": 100, "margin": 20}}
        budget = {"ppl_ratio_max": 1.05, "kld_mean_max": 0.05, "kld_p99_max": 0.5}
        name, model = next(self.tiny_models())
        with tempfile.TemporaryDirectory() as folder:
            model.float().eval().save_pretrained(folder)
            ref = reference.StreamingReference(folder, "cpu")
            identity = {**ref.identity("m"), **fixed.identity(texts, 4, None)}
            expected = {**identity, "spread_perturbation": "tf32", "spread_texts": ["a@150", "b"]}
            with tempfile.TemporaryDirectory() as data:
                scored = []
                score = ref.score_texts
                with mock.patch.object(ref, "score_texts", lambda texts, *a, **k: scored.append(len(texts)) or
                                       score(texts, *a, **k)):
                    how = reference.store_texts(ref, texts, 4, None, data, "m", log=lambda m: None, spread=rule,
                                                layout=layout, budget=budget)
                self.assertEqual((how["spread"], scored), ("probed", [2, 1]))   # the scores, then b's spread alone
                spread = fixed.load_spread(data, expected)   # what a run asks for (quality_checks.stored_spread)
                self.assertEqual(sorted(spread), ["conversations/prompt", "conversations/served"])
                stored = json.loads((Path(data) / fixed.STORE / fixed.SPREAD).read_text())["identity"]
                self.assertEqual(stored["spread_skipped"], ["a@150"])
                again = reference.store_texts(ref, texts, 4, None, data, "m", log=lambda m: None, spread=rule,
                                              layout=layout, budget=budget)
                self.assertEqual(again["spread"], "stored")
            with tempfile.TemporaryDirectory() as data, mock.patch.object(reference, "_spread_tiny", return_value=False):
                how = reference.store_texts(ref, texts, 4, None, data, "m", log=lambda m: None, spread=rule,
                                            layout=layout, budget=budget)
                self.assertEqual(how["spread"], "scored")
                self.assertEqual(sorted(fixed.load_spread(data, expected)),
                                 ["conversations/prompt", "conversations/served", "long-150/prompt", "long-150/served"])
            with tempfile.TemporaryDirectory() as data:   # without a budget there is nothing to probe against
                self.assertEqual(reference.store_texts(ref, texts, 4, None, data, "m", log=lambda m: None, spread=rule,
                                                       layout=layout)["spread"], "scored")

    def test_a_spread_is_tiny_only_below_the_margin_on_every_set(self):
        from crit_eval.quality.reference import _spread_tiny
        budget = {"ppl_ratio_max": 1.05, "kld_mean_max": 0.05, "kld_p99_max": 0.5}
        row = {"kld_mean": 1e-4, "kld_p99": 1e-3, "ppl_ratio": 1.0001}
        self.assertTrue(_spread_tiny({"x/prompt": row, "x/served": row}, budget, 2, 20))
        self.assertFalse(_spread_tiny({"x/prompt": {**row, "kld_mean": 2e-3}}, budget, 2, 20))   # 0.05 / 40 = 1.25e-3
        self.assertFalse(_spread_tiny({"x/served": {**row, "kld_p99": 2e-2}}, budget, 2, 20))
        self.assertFalse(_spread_tiny({"x/served": {**row, "ppl_ratio": 0.997}}, budget, 2, 20))
        self.assertTrue(_spread_tiny({"x/prompt": {**row, "ppl_ratio": 0.5}}, budget, 2, 20))   # prompt PPL not judged

    def test_experts_decoded_one_at_a_time_give_the_same_rows(self):
        # A fused experts parameter too large for the device is decoded expert by expert as the eager loop reads
        # it: the same FP32 values, so the same rows as the whole parameter on the device.
        import torch
        from crit_eval.quality import reference
        torch.manual_seed(6)
        texts = [torch.randint(2, 128, (n,)).tolist() for n in (90, 37)]
        reads = []
        original = reference._StreamedExperts.__getitem__

        def counted(self, index):
            reads.append(self.name)
            return original(self, index)
        tried = 0
        for name, model in self.layer_major_models():
            if not any("experts" in key for key in model.state_dict()):
                continue
            tried += 1
            with tempfile.TemporaryDirectory() as folder, patch.object(reference, "PROMPT_CHUNK", 64):
                model.float().eval().save_pretrained(folder)
                whole, _, _ = self.score_texts(folder, texts, stream_experts=False)
                reads.clear()
                with patch.object(reference._StreamedExperts, "__getitem__", counted):
                    streamed, _, _ = self.score_texts(folder, texts, stream_experts=True)
                self.assertTrue(reads, name)
                for a, b in zip(whole, streamed):
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)), name)
        self.assertGreater(tried, 0)

    def test_a_layer_reading_another_layers_cache_runs_the_texts_chunk_major(self):
        # A decoder layer that reads another layer's cache would see it further along in the layer-major order: the
        # reference notices the read and runs the texts chunk by chunk, with the same rows.
        import torch
        from transformers.models.qwen3 import modeling_qwen3
        from crit_eval.quality import reference
        torch.manual_seed(3)
        texts = [torch.randint(2, 128, (n,)).tolist() for n in (150, 40)]
        name, model = next(self.tiny_models())
        forward = modeling_qwen3.Qwen3DecoderLayer.forward

        def reading(self, *args, **kwargs):
            kwargs["past_key_values"].get_seq_length()   # layer 0's keys
            return forward(self, *args, **kwargs)
        with tempfile.TemporaryDirectory() as folder, patch.object(reference, "PROMPT_CHUNK", 64):
            model.float().eval().save_pretrained(folder)
            plain, _, _ = self.score_texts(folder, texts)
            with patch.object(modeling_qwen3.Qwen3DecoderLayer, "forward", reading):
                rows, logged, _ = self.score_texts(folder, texts)
        for a, b in zip(plain, rows):
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))
        self.assertTrue(any("reads the cache of layer 0" in line and "chunk by chunk" in line for line in logged), logged)

    def test_fixed_texts_score_every_position_like_the_model(self):
        # Every position of each text, run in chunks layer-major (or chunk-major, or whole when the cache cannot
        # be resumed), scores as the model's own FP32 forward over the whole text; the scratch states are removed.
        import torch
        from crit_eval.quality import prompt_state, reference
        torch.manual_seed(4)
        texts = [torch.randint(2, 128, (n,)).tolist() for n in (150, 37, 200)]
        for name, model in self.layer_major_models():
            with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as scratch, \
                    patch.object(reference, "PROMPT_CHUNK", 64), patch.object(reference, "SCORE_ROWS", 50):
                model.float().eval().save_pretrained(folder)
                with torch.no_grad():
                    expected = [torch.log_softmax(model.float()(torch.tensor([ids]), use_cache=False).logits[0, :-1]
                                                  .double(), dim=-1) for ids in texts]
                runs = {}
                for order in ("layer-major", "chunk-major", "whole"):
                    ref = reference.StreamingReference(folder, "cpu")
                    if order == "chunk-major":
                        ref._layer_major = unittest.mock.Mock(side_effect=prompt_state._OrderUnsafe("forced"))
                    if order == "whole":
                        ref._layer_major = unittest.mock.Mock(side_effect=prompt_state.CacheUnsupported("forced"))
                    runs[order] = ref.score_texts(texts, 4, None, Path(scratch) / "states", log=lambda m: None,
                                                  long={2})
                    self.assertFalse((Path(scratch) / "states").exists(), (name, order))
                for order, rows in runs.items():
                    for ids, want, (target, top, values) in zip(texts, expected, rows):
                        lp = want.gather(1, torch.tensor(ids[1:])[:, None])[:, 0]
                        self.assertEqual((target.shape, top.shape), ((len(ids) - 1,), (len(ids) - 1, 4)))
                        self.assertLess(float((target - lp).abs().max()), 1e-4, (name, order))
                        self.assertEqual(top.tolist(), want.topk(4, dim=-1).indices.tolist(), (name, order))
                for (a, b, c), (x, y, z) in zip(runs["layer-major"], runs["chunk-major"]):
                    self.assertTrue(torch.equal(a, x) and torch.equal(b, y) and torch.equal(c, z), name)

    def test_fixed_text_scores_are_stored_once_per_identity(self):
        # Scored once, stored with each file's sha256 and read in pure Python as scored; read thereafter, another
        # identity scores again, and a file whose bytes changed is refused.
        import torch
        from crit_eval.quality import fixed, reference
        torch.manual_seed(5)
        texts = {"a": (torch.randint(2, 128, (90,)).tolist(), False),
                 "b@32768": (torch.randint(2, 128, (40,)).tolist(), True)}
        name, model = next(self.tiny_models())
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as data:
            model.float().eval().save_pretrained(folder)
            ref = reference.StreamingReference(folder, "cpu")
            how = reference.store_texts(ref, texts, 4, None, data, "sha", log=lambda m: None)
            self.assertEqual((how["method"], how["positions"]), ("scored", 89 + 39))
            store = Path(data) / fixed.STORE
            self.assertEqual(sorted(p.name for p in store.iterdir())[0], "index.json")
            self.assertEqual(len(list(store.glob("text-*.safetensors"))), 2)
            expected = {"model_sha256": "sha", "reference": reference.REFERENCE_VERSION,
                        **fixed.identity(texts, 4, None)}
            read = fixed.load(data, expected)
            with tempfile.TemporaryDirectory() as scratch:
                direct = reference.StreamingReference(folder, "cpu").score_texts(
                    [ids for ids, _ in texts.values()], 4, None, scratch, log=lambda m: None, long={1})
            for text_id, (target, top, values) in zip(texts, direct):
                rows = read[text_id]
                self.assertEqual([r["logprob"] for r in rows], target.tolist())
                self.assertEqual([r["top_ids"] for r in rows], top.tolist())
                self.assertEqual([r["top_logprobs"] for r in rows], values.tolist())
            self.assertIsNone(fixed.load(data, dict(expected, top_k=8)))
            with patch.object(reference.StreamingReference, "score_texts", side_effect=AssertionError("scored")):
                how = reference.store_texts(reference.StreamingReference(folder, "cpu"), texts, 4, None, data, "sha",
                                            log=lambda m: None)
            self.assertEqual(how["method"], "stored")
            how = reference.store_texts(reference.StreamingReference(folder, "cpu"), texts, 4, None, data,
                                        "another sha", log=lambda m: None)
            self.assertEqual(how["method"], "scored")
            victim = next(store.glob("text-*.safetensors"))
            victim.write_bytes(victim.read_bytes()[:-1] + b"\0")
            with self.assertRaises(SystemExit):
                reference.store_texts(reference.StreamingReference(folder, "cpu"), texts, 4, None, data,
                                      "another sha", log=lambda m: None)

    def test_a_stopped_reference_goes_on_from_its_last_finished_part(self):
        import torch
        from crit_eval.quality import fixed, reference
        torch.manual_seed(5)
        texts = {name: (torch.randint(2, 128, (length,)).tolist(), long)
                 for name, length, long in (("a", 60, False), ("b", 50, False), ("c@32768", 40, True))}
        self.assertEqual(sorted(map(sorted, reference._text_parts({**texts, "a2": texts["a"]}, 2, 512))),
                         [["a", "a2"], ["b", "c@32768"]])   # texts that begin alike run together
        name, model = next(self.tiny_models())
        quiet = {"log": lambda m: None}
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as data, \
                tempfile.TemporaryDirectory() as whole:
            model.float().eval().save_pretrained(folder)
            score, asked = reference.StreamingReference.score_texts, []

            def stopped(self, ids, *args, **kwargs):
                asked.append(len(ids))
                if len(asked) == 2:
                    raise KeyboardInterrupt
                return score(self, ids, *args, **kwargs)
            make = lambda: reference.StreamingReference(folder, "cpu")
            with patch.object(reference.StreamingReference, "score_texts", stopped):
                with self.assertRaises(KeyboardInterrupt):
                    reference.store_texts(make(), texts, 4, None, data, "sha", parts=3, **quiet)
                how = reference.store_texts(make(), texts, 4, None, data, "sha", parts=3, **quiet)
            self.assertEqual((how["method"], asked), ("scored", [1, 1, 1, 1]))   # the first part once
            reference.store_texts(make(), texts, 4, None, whole, "sha", **quiet)
            expected = {"model_sha256": "sha", **fixed.identity(texts, 4, None)}
            self.assertEqual(fixed.load(data, expected), fixed.load(whole, expected))   # the bits of one pass
            self.assertEqual([p.name for p in Path(data).iterdir()], [fixed.STORE])   # no parts left behind

    def test_a_cache_that_cannot_be_stored_runs_each_text_whole(self):
        import torch
        from crit_eval.quality import prompt_state, reference
        torch.manual_seed(1)
        texts = [torch.randint(2, 128, (n,)).tolist() for n in (90, 40)]
        name, model = next(self.tiny_models())
        with tempfile.TemporaryDirectory() as folder, patch.object(reference, "PROMPT_CHUNK", 64):
            model.float().eval().save_pretrained(folder)
            plain, _, _ = self.score_texts(folder, texts)

            def unstorable(value, path, tensors):
                raise prompt_state.CacheUnsupported(f"cache state {path} is a Widget")
            with patch.object(prompt_state, "_encode", unstorable):
                rows, logged, _ = self.score_texts(folder, texts)
        for a, b in zip(plain, rows):
            self.assertLess(float((a[0] - b[0]).abs().max()), 1e-5)
            self.assertEqual(a[1].tolist(), b[1].tolist())
        self.assertTrue(any("is a Widget" in line and "each text runs whole" in line for line in logged), logged)

    def test_the_store_format_round_trips_in_pure_python(self):
        from crit_eval.quality import fixed
        with tempfile.TemporaryDirectory() as data:
            scores = {"a": ([-0.5, -1.25], [[3, 4], [5, 6]], [[-0.5, -2.0], [-1.25, -3.5]]), "b": ([-0.75], [[1, 2]],
                                                                                                    [[-0.75, -4.0]])}
            fixed.write(data, {"top_k": 2, "x": 1}, scores)
            read = fixed.load(data, {"top_k": 2})
            self.assertEqual(read["a"], [{"logprob": -0.5, "top_ids": [3, 4], "top_logprobs": [-0.5, -2.0]},
                                         {"logprob": -1.25, "top_ids": [5, 6], "top_logprobs": [-1.25, -3.5]}])
            self.assertEqual(read["b"][0]["top_ids"], [1, 2])
            self.assertIsNone(fixed.load(data, {"top_k": 3}))
            texts = fixed.texts({"quality": [{"id": "a", "set": "conversations", "prompt_ids": [3, 4],
                                              "continuation_ids": [5]},
                                             {"id": "a@600", "set": "long-600", "prompt_ids": [3], "continuation_ids": [9]}]})
            self.assertEqual(texts, {"a": ([3, 4, 5], False), "a@600": ([3, 9], True)})

    def test_gathered_rows_are_the_stored_rows(self):
        # Rows read by parallel reads of exactly their bytes are the stored rows, in lookup order with repeats,
        # whatever their dtype, file and run of consecutive rows.
        import torch
        from safetensors.torch import save_file
        from crit_eval.quality import checkpoints
        torch.manual_seed(0)
        tables = {"a.weight": torch.randn(300, 24).to(torch.bfloat16),
                  "b.weight": torch.randn(97, 16).to(torch.float8_e4m3fn),
                  "c.weight": torch.randint(0, 256, (500, 5), dtype=torch.uint8),
                  "d.weight_scale": torch.rand(500, 1)}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            save_file({k: tables[k] for k in ("a.weight", "b.weight")}, folder / "model-00001-of-00002.safetensors")
            save_file({k: tables[k] for k in ("c.weight", "d.weight_scale")}, folder / "model-00002-of-00002.safetensors")
            weight_map = {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00001-of-00002.safetensors",
                          "c.weight": "model-00002-of-00002.safetensors",
                          "d.weight_scale": "model-00002-of-00002.safetensors"}
            (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
            (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
            checkpoint = checkpoints.Checkpoint(folder)
            requests = [(key, torch.cat([torch.randint(0, len(table), (200,)), torch.arange(5, 40),
                                         torch.tensor([len(table) - 1, 0, 0])]))
                        for key, table in tables.items()]
            requests.append(("a.weight", torch.tensor([], dtype=torch.int64)))
            for threads in (1, 3):
                with patch.object(checkpoints, "GATHER_THREADS", threads):
                    found = checkpoint.rows_many(requests)
                for (key, index), rows in zip(requests, found):
                    # The stored rows as bytes: torch indexes no FP8 tensor on the CPU (index_cpu).
                    expected = tables[key].view(torch.uint8)[index]
                    self.assertEqual((rows.dtype, rows.shape), (tables[key].dtype, (len(index), *tables[key].shape[1:])),
                                     key)
                    self.assertTrue(torch.equal(rows.view(torch.uint8), expected), key)
            self.assertTrue(torch.equal(checkpoint.rows("c.weight", torch.tensor([7, 7, 3])), tables["c.weight"][[7, 7, 3]]))

    def test_staged_tensors_are_the_stored_tensors(self):
        # A layer's tensors read in large reads into one buffer and placed in one transfer are the stored tensors:
        # misaligned ones (after an odd-sized tensor), ones read through a gap, in pieces and over several files.
        import torch
        from safetensors.torch import save_file
        from crit_eval.quality import checkpoints
        torch.manual_seed(0)
        first = {"l.a": torch.randint(0, 256, (7,), dtype=torch.uint8), "l.b": torch.randn(5, 3),
                 "l.c": torch.randn(4, 6).to(torch.bfloat16), "skip": torch.randn(300), "l.d": torch.tensor(2.5),
                 "l.e": torch.randn(64, 8).to(torch.float8_e4m3fn)}
        second = {"l.f": torch.randn(33), "l.g": torch.randint(-5, 5, (3, 3), dtype=torch.int32)}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            save_file(first, folder / "model-00001-of-00002.safetensors")
            save_file(second, folder / "model-00002-of-00002.safetensors")
            weight_map = {**{k: "model-00001-of-00002.safetensors" for k in first},
                          **{k: "model-00002-of-00002.safetensors" for k in second}}
            (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
            (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
            checkpoint = checkpoints.Checkpoint(folder)
            keys = [k for k in {**first, **second} if k.startswith("l.")]
            for gap, piece in ((0, 64 << 20), (1 << 20, 16)):
                with patch.object(checkpoints, "STAGE_GAP", gap), patch.object(checkpoints, "STAGE_READ", piece):
                    buffer, layout = checkpoint.stage(keys, torch.zeros(3, dtype=torch.uint8))
                    checkpoint.place(buffer, layout, "cpu")
                staged = dict(checkpoint.placed)
                checkpoint.placed = {}
                self.assertEqual(set(staged), set(keys))
                for key in keys:
                    stored = {**first, **second}[key]
                    self.assertEqual((staged[key].dtype, staged[key].shape), (stored.dtype, stored.shape), key)
                    self.assertTrue(torch.equal(staged[key].reshape(-1).view(torch.uint8), stored.reshape(-1).view(torch.uint8)),
                                    key)
                    self.assertTrue(torch.equal(checkpoint.raw(key).reshape(-1).view(torch.uint8),
                                                stored.reshape(-1).view(torch.uint8)))

    def test_layers_load_alike_staged_or_read_tensor_by_tensor(self):
        # Every decoder layer's parameters and buffers are bit-identical whether its stored tensors were read ahead
        # into one buffer or read one by one, and no parameter keeps the staged copy alive.
        import torch
        from crit_eval.quality import reference
        for name, model in self.tiny_models():
            with tempfile.TemporaryDirectory() as folder:
                model.float().eval().save_pretrained(folder)
                staged, plain = (reference.StreamingReference(folder, "cpu") for _ in range(2))
                count = staged._layer_count()
                for index in range(count):
                    a = staged.layer(index, index + 1 if index + 1 < count else None)
                    with patch.object(reference, "STAGE_LIMIT", 0):
                        b = plain.layer(index)
                    self.assertEqual(plain.ahead, None)
                    for (key, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
                        self.assertTrue(x.is_meta or torch.equal(x, y), (name, index, key))
                        self.assertTrue(x.is_meta or x.untyped_storage().nbytes() == y.untyped_storage().nbytes(),
                                        (name, index, key))
                    self.assertTrue(staged.checkpoint.placed == {})
                self.assertIsNone(staged.ahead)

    def test_chunked_attention_honours_a_supplied_mask(self):
        # A boolean or additive mask further restricts each block of query rows, as eager attention applies it.
        import torch
        from crit_eval.quality import attention
        torch.manual_seed(0)
        length, heads, kv_heads, dim = attention.QUERY_BLOCK + 70, 4, 2, 8
        query = torch.randn(1, heads, length, dim)
        key, value = torch.randn(1, kv_heads, length, dim), torch.randn(1, kv_heads, length, dim)
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        mask = (causal & (torch.rand(length, length) < 0.3) | torch.eye(length, dtype=torch.bool))[None, None]
        scores = query @ key.repeat_interleave(2, 1).transpose(-2, -1) * dim ** -0.5
        expected = (torch.softmax(scores.masked_fill(~mask, float("-inf")), -1) @ value.repeat_interleave(2, 1))
        expected = expected.transpose(1, 2)
        additive = torch.zeros(mask.shape).masked_fill(~mask, torch.finfo(torch.float32).min)
        for supplied in (mask, additive):
            got, _ = attention.chunked_attention(None, query, key, value, supplied)
            self.assertLess(float((got - expected).abs().max()), 1e-5)
        # blocks of fewer rows where QUERY_BLOCK rows' scores would pass SCORE_BYTES: the same rows
        from unittest import mock
        with mock.patch.object(attention, "SCORE_BYTES", heads * length * 4 * 20):   # blocks of 20 rows
            got, _ = attention.chunked_attention(None, query, key, value, mask)
        self.assertLess(float((got - expected).abs().max()), 1e-5)

    def test_a_mixed_precision_checkpoint_decodes_each_matrix_with_its_own_config_group(self):
        # compressed-tensors' groups by targets (DeepSeek V4 W4A16-FP8): FP8 blocks for attention, listed first, and
        # packed int4 for the experts; an expert decodes with 4 bits as if its group were the only one.
        import torch
        from crit_eval.limits import schemes
        from test_eval_formats import MemoryCheckpoint
        torch.manual_seed(0)
        fp8 = {"format": "float-quantized", "targets": [r"re:.*attn\.(wq_a|wkv)$"],
               "weights": {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128]}}
        int4 = {"format": "pack-quantized", "targets": [r"re:.*experts\.\d+\.(w1|w2|w3)$"],
                "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": True}}
        base = "layers.0.ffn.experts.3.w1"
        tensors = {base + ".weight_packed": torch.randint(-2 ** 31, 2 ** 31 - 1, (4, 32), dtype=torch.int32),
                   base + ".weight_scale": torch.rand(4, 2, dtype=torch.bfloat16) + 0.5,
                   base + ".weight_shape": torch.tensor([4, 256])}

        def decoded(*groups):
            return MemoryCheckpoint(tensors, {"quant_method": "compressed-tensors", "format": "mixed-precision",
                                              "config_groups": {f"group_{i}": g for i, g in enumerate(groups)}}
                                    ).dense(base, "cpu")
        self.assertEqual(schemes._ct_args({"config_groups": {"a": fp8, "b": int4}}, base), int4["weights"])
        self.assertEqual(schemes._ct_args({"config_groups": {"a": fp8, "b": int4}}, "layers.0.attn.wq_a"),
                         fp8["weights"])
        self.assertEqual(schemes._ct_args({"config_groups": {"a": fp8, "b": int4}}, "norm"), fp8["weights"])
        alone = decoded(int4)
        self.assertTrue(torch.equal(decoded(fp8, int4), alone))
        codes = schemes.unpack_bits(tensors[base + ".weight_packed"], 4, 256) - 8
        self.assertTrue(torch.equal(alone, codes.float() * tensors[base + ".weight_scale"].float()
                                    .repeat_interleave(128, 1)))

    def test_nvfp4_layouts_dequantize_alike(self):
        # compressed-tensors divides the group scales by weight_global_scale; ModelOpt multiplies by weight_scale_2.
        import torch
        from crit_eval.limits import schemes
        from test_eval_formats import MemoryCheckpoint as checkpoint
        torch.manual_seed(0)
        packed = torch.randint(0, 256, (4, 16), dtype=torch.uint8)
        scale = (torch.rand(4, 2) * 4 + .5).to(torch.float8_e4m3fn)
        ct = checkpoint({"w.weight_packed": packed, "w.weight_scale": scale, "w.weight_global_scale": torch.tensor(4.0)})
        mo = checkpoint({"w.weight": packed, "w.weight_scale": scale, "w.weight_scale_2": torch.tensor(0.25)})
        a, b = ct.dense("w", "cpu"), mo.dense("w", "cpu")
        self.assertEqual(a.shape, (4, 32))
        self.assertTrue(torch.equal(a, b))
        first = float(schemes.E2M1[int(packed[0, 0]) & 7] * (-1 if int(packed[0, 0]) & 8 else 1))
        self.assertEqual(float(a[0, 0]), first * float(scale[0, 0].float()) / 4)

    def assert_scores_like_the_model(self, model, folder, ids, first, top_k=4, save=None, valid_vocab=None):
        """The layer-streamed reference, eager and chunked, scores like the model's own FP32 forward. save(folder)
        writes the checkpoint (default: save_pretrained); valid_vocab, the head's rows the data scores (a head
        stored padded past them)."""
        import torch
        from crit_eval.quality import reference
        (save or model.save_pretrained)(folder)
        with torch.no_grad():
            expected = torch.log_softmax(model.float()(torch.tensor([ids]), use_cache=False).logits[0].double(),
                                         dim=-1)
        expected = expected[first - 1:len(ids) - 1]
        for long in (False, True):
            got, tops = scored_text(reference.StreamingReference(folder, "cpu"), ids, top_k, valid_vocab, long=long)
            want = expected.gather(1, torch.tensor(ids[first:])[:, None])[:, 0]
            self.assertLess(float((got[first - 1:] - want).abs().max()), 1e-4, long)
            self.assertEqual(tops[first - 1:].tolist(), expected.topk(top_k, dim=-1).indices.tolist(), long)

    def test_gemma4_layer_kinds_score_like_the_model(self):
        # Per-layer-type RoPE, a sliding window shorter than the prompt, keys equal to values on full layers, a
        # scaled tied embedding, a stored layer scalar and final logit soft-capping.
        import torch
        from transformers import Gemma4TextConfig, Gemma4ForCausalLM
        torch.manual_seed(0)
        config = Gemma4TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                  num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=1,
                                  head_dim=16, global_head_dim=32, sliding_window=8, max_position_embeddings=256,
                                  layer_types=["sliding_attention", "sliding_attention", "sliding_attention",
                                               "full_attention"], attention_k_eq_v=True,
                                  final_logit_softcapping=3.0, hidden_size_per_layer_input=0,
                                  tie_word_embeddings=True)
        model = Gemma4ForCausalLM(config)
        with torch.no_grad():
            for i, layer in enumerate(model.model.layers):
                layer.layer_scalar.fill_(0.5 + 0.25 * i)
        from crit_eval.quality import attention
        ids = torch.randint(0, 128, (2 * attention.QUERY_BLOCK + 40,)).tolist()   # chunked blocks past the window
        with tempfile.TemporaryDirectory() as folder:
            self.assert_scores_like_the_model(model, folder, ids, attention.QUERY_BLOCK - 20)

    @unittest.skipUnless(HAS_REFERENCE and importlib.util.find_spec("transformers.models.muse_glimmer"),
                         "needs transformers with muse_glimmer")
    def test_a_logit_multiplier_before_the_cap_scores_like_the_model(self):
        # A multimodal checkpoint whose only generating class takes images: its head multiplies the logits by
        # output_multiplier before the tanh cap, which the reference applies as it applies the head itself. Rotary
        # positions on the sliding layers alone, a window shorter than the prompt.
        import torch
        from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
        torch.manual_seed(0)
        text = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=8,
                    max_position_embeddings=256, layer_rope_theta=[10000.0, 10000.0, 10000.0, 0],
                    layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    final_logit_softcapping=3.0, output_multiplier=0.25, tie_word_embeddings=False, pad_token_id=0)
        vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      layer_types=["window_attention", "full_attention"])
        model = MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(
            text_config=text, vision_config=vision, out_hidden_size=64, projector_hidden_size=32,
            image_token_id=127, video_token_id=126))
        with torch.no_grad():
            model.lm_head.weight.mul_(20)   # logits large enough that the multiplier and the cap both count
        from crit_eval.quality import attention
        ids = torch.randint(1, 120, (2 * attention.QUERY_BLOCK + 40,)).tolist()
        with tempfile.TemporaryDirectory() as folder:
            self.assert_scores_like_the_model(model, folder, ids, attention.QUERY_BLOCK - 20)

    def test_the_logit_multiplier_reads_the_config_keys_heads_scale_by(self):
        from types import SimpleNamespace
        from crit_eval.quality.reference import logit_multiplier
        self.assertEqual(logit_multiplier(SimpleNamespace()), 1.0)
        self.assertEqual(logit_multiplier(SimpleNamespace(output_multiplier=0.25)), 0.25)
        self.assertEqual(logit_multiplier(SimpleNamespace(logit_scale=0.5)), 0.5)
        self.assertEqual(logit_multiplier(SimpleNamespace(logits_scaling=4.0)), 0.25)
        self.assertEqual(logit_multiplier(SimpleNamespace(output_multiplier=None, logits_scaling=0)), 1.0)

    @unittest.skipUnless(HAS_REFERENCE and importlib.util.find_spec("transformers.models.inkling2_loop"),
                         "needs transformers with inkling2_loop")
    def test_converted_parameters_and_renamed_tensors_score_like_the_model(self):
        # Saved in the model's original layout (save_pretrained reverses transformers' conversions): learned queries
        # stored as two tensors that are no matrices, merged by a converter into one parameter at load, and gate
        # matrices stored under names that are no .weight (controllers.attn.down_weight for a down_proj.weight). Its
        # forward runs a span of layers three times and mixes block states into later inputs, so the reference drives
        # the texts through it (the called order), the long one in chunks of 16 resuming the forward's cache; its
        # eager attention takes a position bias and sinks a row, so long texts run it in blocks of rows.
        from unittest import mock
        import torch
        from crit_eval.quality import attention, reference
        from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
        torch.manual_seed(0)
        config = Inkling2LoopTextConfig(
            vocab_size=128, unpadded_vocab_size=120, hidden_size=64, num_hidden_layers=6, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
            sliding_window_size=8, d_rel=4, rel_extent=8, log_scaling_n_floor=4, qk_l2_clip_threshold=2.0,
            rel_l2_clip_threshold=1.0, n_layers_per_attn_res_block=2, moe_intermediate_size=32, n_routed_experts=4,
            num_experts_per_tok=2, loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=3,
            loop_gate_rank=8, eos_token_id=2, pad_token_id=0,
            layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"])
        model = Inkling2LoopForCausalLM(config).float().eval()
        with torch.no_grad():   # the parts the model starts at zero or one, random so each one counts
            for name, parameter in model.named_parameters():
                if name.endswith((".query", "static_weight", "e_score_correction_bias")):
                    parameter.normal_(0.0, 0.5)
                elif name.endswith(".scale"):
                    parameter.copy_(1.0 + 0.3 * torch.randn_like(parameter))
                elif "conv" in name and name.endswith("conv1d.weight"):
                    parameter.normal_(0.0, 0.3)
        ids = torch.randint(3, 120, (40,)).tolist()   # past the window, the bias's reach and the log scaling
        # no free margin: chunks of the least, 16 tokens, so the texts resume their cache across chunks
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(reference, "CALLED_FREE_SHARE", 1e-12):
            self.assert_scores_like_the_model(model, folder, ids, 4, valid_vocab=120)   # the head stored padded
            self.assertFalse(reference.StreamingReference(folder, "cpu").chained())
            # a forward that hands back no cache: the text is one pass, never chunks that each start cold
            forward = reference.StreamingReference._forward

            def cacheless(self, *args, **kwargs):
                out = forward(self, *args, **kwargs)
                out.past_key_values = None
                return out
            with mock.patch.object(reference.StreamingReference, "_forward", cacheless):
                self.assert_scores_like_the_model(model, folder, ids, 4, valid_vocab=120)
        # no room: a layer released at every load, the one whose next call is furthest away; blocks of 16 rows
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(reference.StreamingReference, "_called_margin", lambda self: 1 << 63), \
                mock.patch.object(attention, "SCORE_KEYS", 1):
            self.assert_scores_like_the_model(model, folder, ids, 4, valid_vocab=120)

    @unittest.skipUnless(HAS_REFERENCE and importlib.util.find_spec("transformers.models.qwen4_exp"),
                         "needs transformers with qwen4_exp")
    def test_converted_checkpoint_layouts_score_like_the_model(self):
        # A text model whose forward does its own work around the decoder layers (repeated residual streams, 3-D
        # rotary positions, per-layer n-gram inputs, a final mixer instead of a norm, a sparse indexer that needs a
        # mask), stored as published: under model.language_model., experts per expert (one layer NVFP4) where the
        # modeling code fuses them, an FP8 n-gram table in unequal shards with one scale for the whole table, and
        # vision and draft tensors the reference must not read.
        import torch
        from safetensors.torch import save_file
        from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig
        from crit_eval.quality import attention, reference
        from crit_eval.limits import schemes
        from test_eval_formats import MemoryCheckpoint
        torch.manual_seed(0)
        config = Qwen4ExpTextConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
            linear_value_head_dim=16, moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4,
            num_experts_per_tok=2, hc_lowrank=8, ple_layer_ids=[2], ngram_vocab_size_base=50, split_ngram_parts=3,
            indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
            eos_token_id=1, max_position_embeddings=4096, tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                             "mrope_section": [2, 1, 1], "mrope_interleaved": True})
        config._attn_implementation = "eager"
        config._experts_implementation = "eager"
        model = Qwen4ExpForCausalLM(config).float().eval()
        reference.torch_paths_on_cpu(model)   # its CPU forward on the torch functions, as the reference's
        tensors = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.add_(torch.randn_like(param) * 0.05)   # off the initialisation (zero norms, zero PLE conv)
            # Layer 0's experts in ModelOpt NVFP4, the model given exactly the values they decode to.
            experts = model.model.layers[0].mlp.experts
            for e in range(config.num_experts):
                width = config.moe_intermediate_size
                decoded = {}
                for proj, (rows, cols) in {"gate_proj": (width, 64), "up_proj": (width, 64),
                                           "down_proj": (64, width)}.items():
                    base = f"model.language_model.layers.0.mlp.experts.{e}.{proj}"
                    stored = {base + ".weight": torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8),
                              base + ".weight_scale": (torch.rand(rows, cols // 16) + .5).to(torch.float8_e4m3fn),
                              base + ".weight_scale_2": torch.tensor(0.01), base + ".input_scale": torch.tensor(1.0)}
                    decoded[proj] = schemes.dense(MemoryCheckpoint(stored), base, "cpu")
                    tensors.update(stored)
                experts.gate_up_proj[e] = torch.cat([decoded["gate_proj"], decoded["up_proj"]])
                experts.down_proj[e] = decoded["down_proj"]
            # The n-gram table in FP8 E4M3 with one per-tensor scale.
            table = model.model.layers[1].ple.ple_embedding.ngram_embedding.weight
            scale = torch.tensor([2.0 ** -6], dtype=torch.bfloat16)
            codes = (table / scale.float()).to(torch.float8_e4m3fn)
            table.copy_(codes.float() * scale.float())
        ngram = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        shards = {f"{ngram}.shard_{k}.weight": part.contiguous() for k, part in enumerate(codes.tensor_split([7, 300]))}
        shards[f"{ngram}.weight_scale"] = scale
        for name, value in model.state_dict().items():
            if name.startswith("model.layers.0.mlp.experts.") or name == ngram.replace(".language_model", "") + ".weight":
                continue
            if name.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj")):
                layer = name.split(".")[2]
                for e in range(config.num_experts):
                    stem = f"model.language_model.layers.{layer}.mlp.experts.{e}."
                    if name.endswith("gate_up_proj"):
                        gate, up = value[e].chunk(2)
                        tensors[stem + "gate_proj.weight"], tensors[stem + "up_proj.weight"] = gate.clone(), up.clone()
                    else:
                        tensors[stem + "down_proj.weight"] = value[e].clone()
                continue
            tensors[name.replace("model.", "model.language_model.", 1)] = value.clone()
        tensors["mtp.layers.0.mlp.experts.0.gate_proj.weight"] = torch.full((32, 64), float("nan"))
        tensors["model.visual.blocks.0.attn.qkv.weight"] = torch.full((8, 8), float("nan"))

        def save(folder):
            folder = Path(folder)
            config.save_pretrained(folder)
            save_file(tensors, folder / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
            save_file(shards, folder / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
            weight_map = {**{k: "model-00001-of-00002.safetensors" for k in tensors},
                          **{k: "model-00002-of-00002.safetensors" for k in shards}}
            (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
        ids = torch.randint(0, 128, (2 * attention.QUERY_BLOCK + 40,)).tolist()
        ids[100] = ids[300] = config.eos_token_id   # n-gram segments restart after an end of sequence
        with tempfile.TemporaryDirectory() as folder:
            self.assert_scores_like_the_model(model, folder, ids, attention.QUERY_BLOCK - 20, save=save)
            # Only the n-gram rows a pass looks up are read (the table is never built), and nothing outside the
            # text model is.
            ref = reference.StreamingReference(folder, "cpu")
            raw = ref.checkpoint.raw

            def guarded(key):
                if ".shard_" in key or key.startswith(("mtp.", "model.visual.")):
                    raise AssertionError(f"read {key}")
                return raw(key)
            gathered, rows_many = [], ref.checkpoint.rows_many

            def gather(requests):
                gathered.extend(key for key, _ in requests)
                return rows_many(requests)
            ref.checkpoint.raw, ref.checkpoint.rows_many = guarded, gather
            scored_text(ref, ids[:40], 4)
            self.assertTrue(any(".shard_" in key for key in gathered))
            self.assertTrue(ref.skeleton.layers[1].ple.ple_embedding.ngram_embedding.weight.is_meta)

    def test_a_decoders_layer_zero_is_found_by_the_parameter_every_layer_has(self):
        from crit_eval.quality.reference import decoder_anchor
        dense = ["embed_tokens.weight"] + [f"layers.{i}.{p}" for i in range(3) for p in
                                           ("self_attn.q_proj.weight", "input_layernorm.weight", "mlp.up_proj.weight")]
        self.assertEqual(decoder_anchor(dense), "input_layernorm.weight")
        # a hybrid: the linear layers' own norm is in fewer layers than the norm every layer has
        hybrid = [f"layers.{i}.hc_norm.weight" for i in range(4)] + ["layers.0.linear_attn.norm.weight",
                                                                      "layers.1.linear_attn.norm.weight"]
        self.assertEqual(decoder_anchor(hybrid), "hc_norm.weight")
        self.assertEqual(decoder_anchor(["embed.weight"]), "input_layernorm.weight")   # no layers named

    @unittest.skipUnless(HAS_REFERENCE and importlib.util.find_spec("transformers.models.qwen3_moe"),
                         "needs transformers with qwen3_moe")
    def test_text_model_under_a_prefix_of_its_own_scores_like_the_model(self):
        # A multimodal release's layout: the whole text model, its output head included, under a prefix of the
        # checkpoint's own (language_model.), the experts stored per expert where the modeling code fuses them (the
        # conversion mapping's patterns match the key below the prefix) and the head beside the decoder
        # (language_model.lm_head, not under language_model.model.).
        import torch
        from safetensors.torch import save_file
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
        torch.manual_seed(0)
        config = Qwen3MoeConfig(vocab_size=128, hidden_size=64, intermediate_size=64, moe_intermediate_size=32,
                                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                num_experts=4, num_experts_per_tok=2, max_position_embeddings=256,
                                tie_word_embeddings=False)
        config._attn_implementation = "eager"
        model = Qwen3MoeForCausalLM(config).float().eval()
        with torch.no_grad():
            for param in model.parameters():
                param.add_(torch.randn_like(param) * 0.05)

        def save(folder):
            tensors = {}
            for name, value in model.state_dict().items():
                stored = "language_model." + name
                if name.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj")):
                    stem = stored.rsplit(".", 1)[0]
                    for e in range(config.num_experts):
                        if name.endswith("gate_up_proj"):
                            gate, up = value[e].chunk(2)
                            tensors[f"{stem}.{e}.gate_proj.weight"] = gate.clone()
                            tensors[f"{stem}.{e}.up_proj.weight"] = up.clone()
                        else:
                            tensors[f"{stem}.{e}.down_proj.weight"] = value[e].clone()
                    continue
                tensors[stored] = value.clone()
            self.assertIn("language_model.lm_head.weight", tensors)
            config.save_pretrained(folder)
            save_file(tensors, Path(folder) / "model.safetensors", metadata={"format": "pt"})

        ids = torch.randint(0, 128, (48,)).tolist()
        with tempfile.TemporaryDirectory() as folder:
            self.assert_scores_like_the_model(model, folder, ids, 8, save=save)


class ReferenceDtLimitTest(unittest.TestCase):
    """Mamba-2 mixers in the reference take config.json's time_step_limit, not transformers' (time_step_min, inf)."""

    def test_config_limit_replaces_the_mixer_clamp(self):
        from types import SimpleNamespace
        from crit_eval.quality.reference import StreamingReference
        mixer = SimpleNamespace(time_step_limit=(0.001, float("inf")))
        attention = SimpleNamespace()
        layer = SimpleNamespace(modules=lambda: [layer, mixer, attention])
        owner = SimpleNamespace(config=SimpleNamespace(time_step_limit=[0.0, float("inf")]))
        StreamingReference._config_dt_limit(owner, layer)
        self.assertEqual(mixer.time_step_limit, (0.0, float("inf")))
        self.assertFalse(hasattr(attention, "time_step_limit"))
        mixer.time_step_limit = (0.001, float("inf"))
        StreamingReference._config_dt_limit(SimpleNamespace(config=SimpleNamespace()), layer)
        self.assertEqual(mixer.time_step_limit, (0.001, float("inf")), "no config limit: unchanged")


class HostLoadTest(unittest.TestCase):
    """Exact CPU accounting, independent of unrelated programs running on the test host."""

    def measure(self, host, process, wall):
        # Control the counter inputs, keeping HostLoad and its own-process reader real.
        with patch.object(hostload, "_host_busy_seconds", side_effect=host), \
                patch.object(hostload.os, "times", side_effect=[os.times_result(t) for t in process]), \
                patch.object(hostload, "now", side_effect=wall):
            return hostload.HostLoad().start().cores()

    def test_counts_other_processes_not_this_one(self):
        # os.times fields: own user/system, reaped children's user/system, elapsed.
        start = (10, 4, 7, 3, 1000)
        cases = [
            # Two CPU seconds of our own work over two wall seconds: no other load.
            ("own work", 102, (11.5, 4.5, 7, 3, 1002), 0.0),
            # A waited-for child's two CPU seconds must still count as other work.
            ("child work", 102, (10, 4, 8.5, 3.5, 1002), 1.0),
            # Two own, three child and four unrelated CPU seconds: 3.5 other cores.
            ("mixed work", 109, (11.5, 4.5, 9, 4, 1002), 3.5),
        ]
        # The old live test compared different windows and assumed background load
        # stayed constant. Each scenario now has its own exact accounting oracle.
        for name, host_end, process_end, expected in cases:
            with self.subTest(work=name):
                self.assertEqual(self.measure((100, host_end), (start, process_end), (20, 22)), expected)

    def test_normalizes_by_elapsed_wall_time(self):
        process = ((10, 4, 7, 3, 1000), (11.5, 4.5, 7, 3, 1004))
        for elapsed, expected in ((0.5, 8.0), (2, 2.0), (4, 1.0)):
            with self.subTest(elapsed=elapsed):
                self.assertEqual(self.measure((100, 106), process, (20, 20 + elapsed)), expected)

    def test_unavailable_host_totals_are_not_reported_as_zero(self):
        process = ((10, 4, 7, 3, 1000), (10, 4, 7, 3, 1002))
        for totals in ((None, 102), (100, None), (None, None)):
            with self.subTest(host=totals):
                self.assertIsNone(self.measure(totals, process, (20, 22)))

    def test_nonpositive_wall_interval_is_unavailable(self):
        process = ((10, 4, 7, 3, 1000), (10, 4, 7, 3, 1002))
        for wall in ((20, 20), (20, 19)):
            with self.subTest(wall=wall):
                self.assertIsNone(self.measure((100, 102), process, wall))

    def test_counter_sampling_skew_cannot_report_negative_load(self):
        process = ((10, 4, 7, 3, 1000), (10.25, 4, 7, 3, 1002))
        self.assertEqual(self.measure((100, 100.125), process, (20, 22)), 0.0)


class HostLoadCountersTest(unittest.TestCase):
    """Exercise both platform readers on either OS, plus the real local counter APIs."""

    def test_windows_excludes_idle_and_converts_filetime(self):
        import ctypes

        def system_times(idle, kernel, user):
            # 1000 idle seconds, 1600 kernel seconds (including idle), 250.25 user
            # seconds. Totals exceed 32 bits; FILETIME ticks are 100 ns.
            for pointer, ticks in ((idle, 10_000_000_000), (kernel, 16_000_000_000), (user, 2_502_500_000)):
                ctypes.cast(pointer, ctypes.POINTER(ctypes.c_ulonglong)).contents.value = ticks
            return success

        for success, expected in ((1, 850.25), (0, None)):
            with self.subTest(api_success=success):
                windows = SimpleNamespace(kernel32=SimpleNamespace(GetSystemTimes=system_times))
                with patch.object(hostload, "os", SimpleNamespace(name="nt")), \
                        patch.object(ctypes, "windll", windows, create=True):
                    self.assertEqual(hostload._host_busy_seconds(), expected)

    def test_linux_excludes_idle_iowait_and_duplicate_guest_time(self):
        # Busy ticks: 1000 user + 200 nice + 300 system + 60 irq + 70 softirq
        # + 80 steal = 1710. Guest and guest_nice are already in user and nice.
        stat = "cpu 1000 200 300 4000 500 60 70 80 900 150\ncpu0 1 2 3 4 5 6 7 8 9 10\n"
        for ticks_per_second, expected in ((100, 17.1), (250, 6.84)):
            with self.subTest(ticks_per_second=ticks_per_second):
                platform = SimpleNamespace(name="posix", sysconf=Mock(return_value=ticks_per_second))
                with patch.object(hostload, "os", platform), \
                        patch.object(hostload, "open", mock_open(read_data=stat), create=True):
                    self.assertEqual(hostload._host_busy_seconds(), expected)
                platform.sysconf.assert_called_once_with("SC_CLK_TCK")

    def test_linux_accepts_totals_without_optional_fields(self):
        platform = SimpleNamespace(name="posix", sysconf=lambda name: 100)
        with patch.object(hostload, "os", platform), \
                patch.object(hostload, "open", mock_open(read_data="cpu 1000 200 300 4000\n"), create=True):
            self.assertEqual(hostload._host_busy_seconds(), 15.0)

    def test_linux_unreadable_or_invalid_totals_are_unavailable(self):
        platform = SimpleNamespace(name="posix", sysconf=lambda name: 100)
        for data in ("", "cpu0 1 2 3 4\n", "cpu 1 2\n", "cpu 1 two 3 4\n", OSError("unreadable")):
            with self.subTest(data=data):
                source = Mock(side_effect=data) if isinstance(data, OSError) else mock_open(read_data=data)
                with patch.object(hostload, "os", platform), \
                        patch.object(hostload, "open", source, create=True):
                    self.assertIsNone(hostload._host_busy_seconds())

    @unittest.skipUnless(os.name == "nt" or sys.platform.startswith("linux"), "Windows/Linux counter APIs")
    def test_native_counters_are_available_and_monotonic(self):
        # A supported platform losing its reader must fail, not silently skip the
        # accounting test. No assumption about how much background work occurs.
        for name, read in (("host", hostload._host_busy_seconds), ("own", hostload._own_seconds)):
            with self.subTest(counter=name):
                before, after = read(), read()
                self.assertIsNotNone(before)
                self.assertIsNotNone(after)
                self.assertTrue(math.isfinite(before) and math.isfinite(after))
                self.assertGreaterEqual(before, 0.0)
                self.assertGreaterEqual(after, before)


class HostTest(unittest.TestCase):
    """The result's host record: nvidia-smi, /proc/cpuinfo and every probe failing to None."""

    def smi(self, *answers):
        """Patch nvidia-smi to give answers in order: (stdout, returncode) or an exception."""
        def run(command, **kwargs):
            answer = replies.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return SimpleNamespace(stdout=answer[0], returncode=answer[1])
        replies = list(answers)
        return patch.object(host, "_nvidia_smi", return_value="nvidia-smi"), patch.object(host.subprocess, "run", run)

    def gpus(self, *answers):
        found, run = self.smi(*answers)
        with found, run:
            return host.gpus()

    def test_gpu_link_vram_and_driver(self):
        gpus = self.gpus(("0, NVIDIA GeForce RTX 5090, 32607, 596.49, 1, 4, 16, 16\n"
                          "1, Other, 24576, 596.49, [N/A], [Not Supported], 8, 16\n", 0), ("5, 4\n5, [N/A]\n", 0))
        self.assertEqual(gpus[0], {"index": 0, "name": "NVIDIA GeForce RTX 5090", "memory_total_bytes": 32607 * 1024 ** 2,
                                   "driver": "596.49",
                                   "pcie": {"gen_current": 1, "width_current": 16, "current_sampled": "idle",
                                            "gen_max": 4, "width_max": 16, "gen_gpu_max": 5, "gen_host_max": 4}})
        self.assertEqual(gpus[1]["pcie"], {"gen_current": None, "width_current": 8, "current_sampled": "idle",
                                           "gen_max": None, "width_max": 16, "gen_gpu_max": 5, "gen_host_max": None})

    def test_a_driver_without_side_maxima_keeps_the_link(self):
        for side in (("Field \"pcie.link.gen.gpumax\" is not a valid field", 2), FileNotFoundError(), ("5, 4\n5, 4\n", 0)):
            with self.subTest(side=side):
                gpus = self.gpus(("0, G, 1024, 1.0, 4, 4, 16, 16\n", 0), side)
                self.assertEqual((gpus[0]["pcie"]["gen_max"], gpus[0]["pcie"]["gen_gpu_max"]), (4, None))

    def test_nvidia_smi_failures_record_none(self):
        for answer in (("NVIDIA-SMI has failed", 9), OSError("denied"), host.subprocess.TimeoutExpired("nvidia-smi", 15),
                       ("", 0), ("0, short\n", 0)):
            with self.subTest(answer=answer):
                self.assertIsNone(self.gpus(answer))
        with patch.object(host, "_nvidia_smi", return_value=None):
            self.assertIsNone(host.gpus())

    def test_cpuinfo_counts_cores_not_threads(self):
        block = "processor\t: {0}\nmodel name\t: Ryzen\nphysical id\t: 0\ncore id\t\t: {1}\n\n"
        text = "".join(block.format(i, i % 6) for i in range(12))
        with patch("builtins.open", mock_open(read_data=text)):
            self.assertEqual(host._cpuinfo(), ("Ryzen", 6))
        with patch("builtins.open", mock_open(read_data="processor\t: 0\nmodel name\t: Arm\n")):
            self.assertEqual(host._cpuinfo(), ("Arm", None))

    def test_a_failing_probe_records_none_and_never_raises(self):
        with patch.object(host, "cpu", side_effect=RuntimeError("probe")), \
                patch.object(host, "gpus", side_effect=ValueError("probe")), \
                patch.object(host, "host_memory", side_effect=OSError("probe")):
            described = host.describe()
        self.assertEqual((described["cpu"], described["gpus"], described["memory_total_bytes"]), (None, None, None))
        self.assertIsInstance(described["platform"], str)
        with patch("builtins.open", side_effect=OSError("no proc")), \
                patch.object(host, "_windows_cpu_model", side_effect=OSError("no registry")):
            self.assertEqual(host.cpu()["logical_cores"], os.cpu_count())

    def test_summary_names_the_link_the_host_allows(self):
        record = {"platform": "Windows-11", "os": {"system": "Windows", "release": "11", "wsl": False},
                  "cpu": {"model": "Ryzen", "physical_cores": 6, "logical_cores": 12}, "memory_total_bytes": 96 * 1024 ** 3,
                  "gpus": [{"name": "RTX", "memory_total_bytes": 32 * 1024 ** 3,
                            "pcie": {"gen_max": 4, "width_max": 16, "gen_gpu_max": 5}}]}
        self.assertEqual(host.summary(record),
                         "Windows 11; Ryzen (6/12 cores); 96 GiB RAM; RTX 32 GiB, PCIe 4.0 x16 (GPU supports 5.0)")
        record["os"] = {"system": "Linux", "distribution": "Ubuntu", "wsl": True}
        self.assertTrue(host.summary(record).startswith("Ubuntu (WSL); "))
        self.assertEqual(host.summary({"platform": "Linux-6.1"}), "Linux-6.1")   # a result from before the probe

    def test_this_machine_describes_itself(self):
        described = host.describe()
        self.assertEqual(set(described), {"platform", "python", "os", "cpu", "memory_total_bytes", "gpus"})
        self.assertEqual(described["cpu"]["logical_cores"], os.cpu_count())
        json.dumps(described)


if __name__ == "__main__":
    unittest.main()
