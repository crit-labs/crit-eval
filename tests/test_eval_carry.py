"""What a staged round carries from an earlier round of the same engine (crit_eval.run.carry): the fixed texts' scores,
and only while nothing they depend on changed (the fake chat server of test_eval_server, no GPU)."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_eval_server as server  # noqa: E402  (the module, so its own tests are not collected here)
from crit_eval import load_json  # noqa: E402
from crit_eval.reports.status import render  # noqa: E402
from crit_eval.run import carry, journal, runner  # noqa: E402

KEY = {"subject": {"engine_sha256": "e"}, "environment": {"torch": "2.9"}}


class CarryTests(unittest.TestCase):
    tearDown = server.ChatServerTests.tearDown

    def setUp(self):
        server.ChatServerTests.setUp(self)
        path = self.data / "prepared.json"
        prepared = load_json(path)
        first = prepared["quality"][0]
        for n in range(3):   # more than one text to carry after the one that confirms the engine
            messages = [{"role": "user", "content": f"Why are there {n} tides?"}]
            prepared["quality"].insert(1, {**first, "id": f"more-{n}", "messages": messages,
                                           "prompt_ids": server.ids(messages)})
        path.write_text(json.dumps(prepared))

    def round(self, name, carry=None, key=KEY, log=None, parts=("quality",), context_tokens=4096, **options):
        server.write_store(self.data)
        self.server.scored.clear()
        return runner.run(None, "unused-model", self.data, self.data / f"{name}.json", parts=parts, url=self.url,
                          context_tokens=context_tokens, log=(log or [].append), scores_key=key, carry=carry,
                          identity={"attempt": name}, **options)

    def first(self, **options):
        self.result = self.round("first", **options)
        self.asked = len(self.server.scored)
        return self.data / "first.journal.jsonl"

    def test_an_unchanged_engine_scores_no_text_again_and_the_result_says_whose_scores_it_carries(self):
        kept = self.first()
        self.assertNotIn("carried", self.result["quality"])
        self.assertIsNone(self.result["status"]["carried"])
        again = self.round("again", kept)
        self.assertEqual(again["quality"]["sets"], self.result["quality"]["sets"])
        carried = again["quality"]["carried"]
        scored = {i for s in self.result["quality"]["sets"].values() for i in s["texts"]}
        # The first text is asked of this round's engine too: the others are carried since it scores that one the same.
        self.assertEqual(len(scored - {row["id"] for row in carried}), 1)
        self.assertGreater(len(carried), 0)
        for row in carried:
            self.assertEqual((row["from"]["journal"], row["from"]["round"]), (kept.name, {"attempt": "first"}))
            self.assertEqual(row["from"]["sha256"], journal._file_sha(kept))
        self.assertIn("CARRIED: the scores of", render(again["status"]))
        # The honesty check asked this round's engine: its replies and their rescores are never carried.
        self.assertEqual(len(self.server.scored), self.asked - len(carried))
        self.assertGreater(len(self.server.scored), 0)
        self.assertEqual(len(again["quality"]["honesty"]["replies"]), len(self.result["quality"]["honesty"]["replies"]))
        self.assertFalse({row["id"] for row in again["quality"]["timing"]["texts"]} & {row["id"] for row in carried},
                         "a carried score took this round no time")

    def test_a_round_that_carried_names_the_round_that_measured_not_itself(self):
        self.round("second", self.first())
        third = self.round("third", self.data / "second.journal.jsonl")
        self.assertEqual({row["from"]["journal"] for row in third["quality"]["carried"]}, {"first.journal.jsonl"})

    def test_any_change_of_what_the_scores_depend_on_scores_every_text_again(self):
        kept = self.first()
        everything = self.asked
        changes = {
            "engine": dict(key={**KEY, "subject": {"engine_sha256": "another"}}),
            "environment": dict(key={**KEY, "environment": {"torch": "2.10"}}),
            "unknown engine": dict(key=None),
            "context": dict(context_tokens=4000),
        }
        for name, change in changes.items():
            with self.subTest(change=name):
                lines = []
                result = self.round("changed", kept, log=lines.append, **change)
                self.assertNotIn("carried", result["quality"])
                self.assertEqual(len(self.server.scored), everything)
                self.assertTrue(any(line.startswith("carry: no score taken") for line in lines), lines)
        with self.subTest(change="crit-eval's own code"), patch.object(carry, "code_sha256", lambda: "other code"):
            self.assertNotIn("carried", self.round("changed", kept)["quality"])
            self.assertEqual(len(self.server.scored), everything)

    def test_an_engine_that_scores_the_first_text_otherwise_is_asked_for_every_text(self):
        """The key is the same and the engine is not: something no key names moved its arithmetic."""
        kept = self.first()
        lines = kept.read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        at = next(i for i, row in enumerate(rows) if row.get("method") == "score")
        rows[at]["result"]["continuation"][0]["logprob"] -= 1e-6
        kept.write_text("".join(json.dumps(row) + "\n" for row in rows))
        said = []
        self.assertNotIn("carried", self.round("again", kept, log=said.append)["quality"])
        self.assertEqual(len(self.server.scored), self.asked)
        self.assertTrue(any("scores a text otherwise" in line for line in said), said)

    def test_a_changed_text_is_scored_and_the_others_are_carried(self):
        kept = self.first()
        path = self.data / "prepared.json"
        prepared = load_json(path)
        changed = prepared["quality"][0]
        changed["prompt_ids"] = [changed["prompt_ids"][0] + 1, *changed["prompt_ids"][1:]]
        path.write_text(json.dumps(prepared))
        found = carry.Carried(kept, journal.read(kept)[0]["scores"], prepared, 16)
        self.assertNotIn(changed["id"], found.texts)
        self.assertTrue(found.texts)

    def test_the_scores_are_judged_again_by_this_rounds_budget(self):
        kept = self.first()
        strict = self.round("strict", kept, quality_budget={"kld_mean_max": 1e-9})
        self.assertTrue(strict["quality"]["carried"])
        self.assertEqual(strict["requirements"]["quality_budget"]["kld_mean_max"], 1e-9)
        self.assertEqual({s["limits"]["kld_mean_max"] for s in strict["quality"]["sets"].values()}, {1e-9})

    def test_a_round_that_did_not_complete_gives_nothing(self):
        kept = self.first()
        lines = kept.read_text().splitlines()
        for name, rows in {"cut off": lines[:-1],
                           "stopped": [*lines[:-1], json.dumps({**json.loads(lines[-1]),
                                                                   "outcome": "disturbed"})]}.items():
            with self.subTest(round=name):
                kept.write_text("\n".join(rows) + "\n")
                self.assertNotIn("carried", self.round("after", kept)["quality"])
                self.assertEqual(len(self.server.scored), self.asked)
        kept.unlink()
        self.assertNotIn("carried", self.round("after", kept)["quality"])

    def test_a_certified_and_a_full_round_measure_everything(self):
        kept = self.first()
        for options in ({"certify": True}, {"stage": "full"}):
            with self.subTest(**options):
                self.assertNotIn("carried", self.round("whole", kept, **options)["quality"])
                self.assertGreaterEqual(len(self.server.scored), self.asked)

    def test_a_resumed_round_carries_what_the_one_it_resumes_did(self):
        kept = self.first()
        whole = self.round("whole", kept)
        lines = (self.data / "whole.journal.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        at = [i for i, row in enumerate(rows) if row.get("carried")][1]
        stopped = self.data / "stopped.journal.jsonl"
        stopped.write_text("\n".join(lines[:at]) + "\n")
        server.write_store(self.data)
        resumed = runner.run(None, "unused-model", self.data, self.data / "resumed.json", parts=("quality",),
                             url=self.url,
                             context_tokens=4096, log=lambda line: None, scores_key=KEY, resume=stopped,
                             identity={"attempt": "whole"})
        self.assertIsNone(resumed["journal"]["diverged"])
        # The engine loaded for the rest of the round confirms a text of its own before it carries the others.
        mine, theirs = ({row["id"] for row in found["quality"]["carried"]} for found in (resumed, whole))
        self.assertTrue(mine and mine <= theirs and len(theirs - mine) <= 1, (mine, theirs))


if __name__ == "__main__":
    unittest.main()
