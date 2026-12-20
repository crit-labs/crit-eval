"""protocol exactness: the setting strict | relaxed a run judges in, independent of its quality mode."""
import contextlib
import io
import json
import tempfile
from pathlib import Path
import unittest

from crit_eval import cli
from crit_eval.quality import fixed
from crit_eval.reports import compare, status

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))


def stated(decode, prompt, kept=None):
    """An engine's facts as crit Core states them: the levels asked and, where given, those its plugins keep."""
    return {"asked": {"decode": decode, "prompt": prompt}, **(kept or {})}


class SettingTests(unittest.TestCase):
    def test_the_protocol_names_the_settings_as_core_does(self):
        rule = PROTOCOL["exactness"]
        self.assertEqual((rule["settings"], rule["default"]), (list(fixed.EXACTNESS_SETTINGS), fixed.DEFAULT_EXACTNESS))
        self.assertEqual(fixed.DEFAULT_EXACTNESS, "relaxed")
        self.assertEqual(PROTOCOL["forks"]["settings"], ["relaxed"])
        self.assertEqual(set(PROTOCOL["quality"]["honesty"]["settings"]), {"relaxed"})
        self.assertEqual(PROTOCOL["speculative_match"]["default"], "reported")
        self.assertIn("speculative_match_cases", PROTOCOL["stages"])

    def test_a_result_states_its_setting_and_an_old_one_reads_as_its_mode_judged_it(self):
        self.assertEqual(fixed.exactness_of({"exactness": "relaxed", "quality_mode": "preserve"}), "relaxed")
        self.assertEqual(fixed.exactness_of({"exactness": "strict", "quality_mode": "speed"}), "strict")
        # crit-eval-v0.9.x kept the speculative check under exactness and judged forks by the mode.
        self.assertEqual(fixed.exactness_of({"exactness": "reported", "quality_mode": "speed"}), "relaxed")
        self.assertEqual(fixed.exactness_of({"exactness": "required", "quality_mode": "preserve"}), "strict")
        self.assertEqual(fixed.speculative_match_of({"exactness": "required"}), "required")
        self.assertEqual(fixed.speculative_match_of({"exactness": "strict", "speculative_match": "required"}),
                         "required")
        self.assertEqual(fixed.speculative_match_of({}), "reported")

    def test_strict_judges_the_speculative_match_required_and_relaxed_keeps_the_runs_choice(self):
        self.assertIn("settings", PROTOCOL["speculative_match"])
        for chosen in (None, "reported", "required"):
            with self.subTest(chosen=chosen):
                self.assertEqual(fixed.judged_speculative_match("strict", chosen), "required")
                self.assertEqual(fixed.judged_speculative_match("relaxed", chosen), chosen or "reported")

    def test_forks_pass_in_relaxed_whatever_the_quality_mode(self):
        for mode in ("speed", "preserve"):
            with self.subTest(mode=mode):
                self.assertTrue(status.forks_allowed({"requirements": {"exactness": "relaxed", "quality_mode": mode}}))
                self.assertFalse(status.forks_allowed({"requirements": {"exactness": "strict", "quality_mode": mode}}))

    def test_the_exactness_gate_holds_stated_levels_to_the_setting(self):
        def gate(setting, facts):
            found = status._exactness_gate({"requirements": {"exactness": setting, "quality_mode": "speed"},
                                            "engine": {"exactness": facts}})
            return found[0] if found else None
        exact = stated("row-exact", "exact")
        self.assertEqual(gate("strict", exact)["state"], "pass")
        self.assertEqual(gate("relaxed", exact)["state"], "pass")
        # FP8 prompt projections keep repeatable prompt rows: below strict, named with the plugin that keeps them.
        fp8 = stated("row-exact", "exact", {"prompt": "repeatable", "plugins": {"fp8-prompts": {"prompt": "repeatable"}}})
        found = gate("strict", fp8)
        self.assertEqual(found["state"], "fail")
        self.assertIn("its prompt rows below strict's (fp8-prompts)", found["detail"])
        self.assertEqual(gate("relaxed", fp8)["state"], "pass")
        # A plugin that computes rows and states no level for a phase leaves it unproven: strict fails, named.
        silent = stated("row-exact", "exact", {"unstated": {"torch-norms": ["decode", "prompt"]}, "setting": "relaxed"})
        found = gate("strict", silent)
        self.assertEqual(found["state"], "fail")
        self.assertIn("no level is stated for the rows of torch-norms (decode, prompt), which strict asks to be "
                      "proven", found["detail"])
        self.assertEqual(gate("relaxed", silent)["state"], "pass")
        # An engine that states no levels is held to the setting by the checks; an old result has no gate.
        self.assertIsNone(gate("strict", None))
        self.assertEqual(status._exactness_gate({"requirements": {"exactness": "reported", "quality_mode": "speed"},
                                                 "engine": {"exactness": exact}}), [])

    def test_compare_names_results_of_different_settings(self):
        base = {"engine": {"name": "e"}, "host": {"platform": "linux"}, "model_sha256": "a" * 64,
                "suite_sha256": "b" * 64, "protocol": PROTOCOL["protocol"]}
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for setting in ("strict", "relaxed"):
                path = Path(directory) / f"{setting}.json"
                path.write_text(json.dumps({**base, "label": setting, "requirements": {
                    "exactness": setting, "speculative_match": "reported", "quality_mode": "speed"}}))
                paths.append(path)
            text = compare.compare(paths)
        self.assertIn("different exactness settings", text)


class CliTests(unittest.TestCase):
    def test_the_setting_and_the_speculative_match_are_flags_of_their_own(self):
        served = ["--url", "http://127.0.0.1:9/v1", "--model", "m", "--data", "d", "--context", "8"]
        for argv in (["run", *served, "--out", "o", "--exactness", "required"], ["precheck", *served, "--exactness", "required"]):
            with self.subTest(command=argv[0]), contextlib.redirect_stderr(io.StringIO()) as err,                     self.assertRaises(SystemExit):
                cli.main(argv)
            self.assertIn("invalid choice: 'required'", err.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            cli.main(["run", *served, "--out", "o", "--speculative-match", "strict"])
        self.assertIn("invalid choice: 'strict'", err.getvalue())


if __name__ == "__main__":
    unittest.main()
