"""The paired held-out rounds and the generality gate that judges them (protocol heldout.generality)."""
import json
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from crit_eval.reports import compare, generality as judged, status
from crit_eval.run import ab, generality, jitter

PROTOCOL = json.loads((Path(__file__).parents[1] / "crit_eval/protocol.json").read_text(encoding="utf-8"))
RULE = PROTOCOL["heldout"]["generality"]
PROMPTS = ("zh", "ja", "ko", "ru", "ar", "hi", "de", "es", "rust", "sql")


def rounds(rng, slower=None, noise=0.2, state=0.05):
    """A part's rounds as crit_eval.run.generality records them: every reply its own noise, every load a speed of its
    own that all its replies share. slower: {prompt: factor} on the candidate's speed."""
    out = []
    for _ in range(RULE["rounds"]):
        load = {name: rng.gauss(0, state) for name in generality.NAMES}
        out.append({"prompts": {pid: [{name: {"decode_tps": 100 * math.exp(load[name] + rng.gauss(0, noise))
                                              * ((slower or {}).get(pid, 1.0) if name == "candidate" else 1.0)}
                                       for name in generality.NAMES} for _ in range(RULE["lengths"])] for pid in PROMPTS}})
    return {"status": "measured", "baseline": {"label": "base"}, "candidate": {}, "rounds": out}


def gate(paired):
    return status._generality_gate({"generality": paired}, PROTOCOL)[0]


class GateTests(unittest.TestCase):
    def test_the_quantile_is_students_t(self):
        for p, df, expected in ((0.975, 11, 2.201), (0.95, 5, 2.015), (0.9975, 11, 3.497), (0.975, 1, 12.706)):
            self.assertAlmostEqual(judged.t_quantile(p, df), expected, places=2)

    def test_an_engine_against_itself_fails_at_most_one_time_in_twenty(self):
        rng = random.Random(1)
        failed = sum(gate(rounds(rng))["state"] == "fail" for _ in range(400))
        self.assertLessEqual(failed, 20)

    def test_a_planted_slowdown_fails_and_is_named(self):
        # An engine fitted to the speed suite: one kind of text it was not fitted to decodes 35% slower.
        rng = random.Random(2)
        found = [gate(rounds(rng, {"rust": 0.65})) for _ in range(100)]
        self.assertGreaterEqual(sum(g["state"] == "fail" and "rust -" in g["detail"] for g in found), 95)
        # Every prompt 15% slower: the overall figure says so though single prompts may not.
        found = [gate(rounds(rng, dict.fromkeys(PROMPTS, 0.85))) for _ in range(100)]
        self.assertGreaterEqual(sum(g["state"] == "fail" and "overall -" in g["detail"] for g in found), 95)

    def test_a_slowdown_within_the_tolerance_passes_however_sure_it_is(self):
        rng = random.Random(3)
        sure = rounds(rng, dict.fromkeys(PROMPTS, 0.97), noise=0.001, state=0.001)
        self.assertEqual(gate(sure)["state"], "pass")
        self.assertIn("-3.0%", gate(sure)["detail"])
        self.assertEqual(gate(rounds(rng, {"sql": 0.88}, noise=0.001, state=0.001))["state"], "fail")

    def test_a_faster_or_identical_engine_passes(self):
        rng = random.Random(4)
        self.assertEqual(gate(rounds(rng, dict.fromkeys(PROMPTS, 1.3)))["state"], "pass")
        self.assertEqual(gate(rounds(rng, noise=0.0, state=0.0))["state"], "pass")

    def test_unmeasured_is_never_a_pass_and_says_why(self):
        self.assertEqual(gate(generality.unmeasured("no baseline package")),
                         {"name": "generality", "state": "unmeasured", "detail": "no baseline package"})
        for package, base, result, said in ((None, "b", None, "no crit package"), ("c", None, None, "no baseline package"),
                                            ("c", None, {}, "without its engine's package")):
            self.assertIn(said, generality.missing_packages(package, base, result))
        self.assertIsNone(generality.missing_packages("c", "b", None))
        self.assertEqual(compare._gates([{"name": "quality", "state": "fail"}, {"name": "generality", "state": "unmeasured"}]),
                         "fail: quality; unmeasured: generality")


class Engine:
    """Decodes at its configured speed; keeps the prompts and seeds it was sent."""

    def __init__(self, config):
        self.config = config

    def generate_sampled(self, *args):
        raise AssertionError("replies are patched")

    def close(self):
        self.config["log"].append("close")


class RoundTests(unittest.TestCase):
    PREPARED = {"sampling": {"temperature": 1.0}, "heldout_frame": {"head_ids": [1], "tail_ids": [2]},
                "heldout": [{"id": pid, "prompt_ids": list(range(100)), "content_ids": list(range(98)), "output_tokens": 64}
                            for pid in ("zh", "rust")]}

    def measure(self, speeds=None, fails=None, max_context=4096):
        self.log, self.asked = [], []

        def opened_by(package):
            return package, {"log": self.log, "name": package}

        def open_engine(module, model, config, speculative, context_tokens):
            self.log.append(config["name"])
            if config["name"] == fails:
                raise ValueError("no such plugin")
            return Engine(config), {"name": config["name"], "max_context": max_context}

        def reply(engine, prompt, ids, prepared, protocol, seed):
            self.asked.append((engine.config["name"], prompt["id"], len(ids), seed))
            return {"decode_tps": (speeds or {}).get(engine.config["name"], 100.0), "tokens_per_round": 2.0}
        with patch.object(generality, "opened_by", opened_by), patch.object(ab, "open_engine", open_engine), \
                patch.object(generality, "heldout_reply", reply):
            return generality.run_generality("new", "old", "model", self.PREPARED, PROTOCOL,
                                             {"seed": 7, "fraction": [0.8, 1.0]}, 4096, lambda message: None, "first")

    def test_the_engines_alternate_and_read_the_same_prompts_at_the_same_seeds(self):
        found = self.measure({"new": 80.0})
        self.assertEqual([row["order"] for row in found["rounds"]][:3],
                         [["baseline", "candidate"], ["candidate", "baseline"], ["baseline", "candidate"]])
        self.assertEqual(self.log[:8], ["old", "close", "new", "close", "new", "close", "old", "close"])
        asked = {name: sorted(row[1:] for row in self.asked if row[0] == name) for name in ("old", "new")}
        self.assertEqual(asked["old"], asked["new"])
        self.assertEqual(len(asked["new"]), RULE["rounds"] * RULE["lengths"] * 2)
        lengths = [n for pid, n, _ in asked["new"] if pid == "zh"]
        self.assertTrue(80 <= min(lengths) <= 82 and 99 <= max(lengths) <= 100, lengths)
        self.assertGreaterEqual(len(set(lengths)), 15)
        self.assertEqual(gate(found)["state"], "fail")
        self.assertIn("against first over 12 paired rounds", gate(found)["detail"])
        self.assertEqual(gate(self.measure())["state"], "pass")

    def test_a_baseline_that_no_longer_opens_leaves_the_gate_unmeasured(self):
        found = self.measure(fails="old")
        self.assertEqual(gate(found)["state"], "unmeasured")
        self.assertIn("no such plugin", gate(found)["detail"])
        with self.assertRaisesRegex(ValueError, "no such plugin"):   # the candidate's own failure is the run's
            self.measure(fails="new")
        self.assertIn("needs 1", self.measure(max_context=100)["reason"])

    def test_the_drawn_shares_cover_the_range_evenly(self):
        found = jitter.shares(3, "generality", "zh", {"fraction": [0.8, 1.0]}, 24)
        self.assertEqual(sorted(int((s - 0.8) / 0.2 * 24) for s in found), list(range(24)))
        self.assertNotEqual(found, sorted(found))
        self.assertEqual(found, jitter.shares(3, "generality", "zh", {"fraction": [0.8, 1.0]}, 24))


if __name__ == "__main__":
    unittest.main()
