"""The reference scored in a process of its own (crit_eval.quality.apart)."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "crit" / "inference" / "core" / "python"))

from crit_eval.quality import apart, reference  # noqa: E402


class ApartTests(unittest.TestCase):
    def child(self, code):
        """score() starts a module of `code` in place of its own."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        Path(folder.name, "other_child.py").write_text("import json, os, sys, time\n" + code)
        for patcher in (patch.object(apart, "__name__", "other_child"),
                        patch.dict(os.environ, PYTHONPATH=folder.name)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_child_gets_the_passes_and_its_log_and_result_come_back(self):
        self.child("spec = json.loads(sys.argv[1])\n"
                   "print(json.dumps({'log': 'text 1/2'}), flush=True)\nprint('a library said this', flush=True)\n"
                   "print(json.dumps({'result': {'spec': spec, 'pid': os.getpid()}}), flush=True)\n")
        lines = []
        how = reference.score_data("model", "data", lines.append, canaries=True)
        self.assertEqual(how["spec"], {"model": "model", "data": "data",
                                       "passes": {"allowance": True, "baseline": True, "canaries": True}})
        self.assertNotEqual(how["pid"], os.getpid())
        self.assertEqual(lines, ["text 1/2", "a library said this"])

    def test_a_refusal_is_raised_here_as_it_was_there_and_a_death_is_named(self):
        for kind, raised in (("exit", SystemExit), ("value", ValueError)):
            with self.subTest(kind=kind):
                self.child(f"print(json.dumps({{'refused': 'not the checkpoint', 'kind': '{kind}'}}))\n")
                with self.assertRaisesRegex(raised, "not the checkpoint"):
                    apart.score("model", "data")
        self.child("sys.exit(3)\n")
        with self.assertRaisesRegex(RuntimeError, "code 3"):
            apart.score("model", "data")

    def test_what_check_raises_ends_the_child(self):
        self.child("print(json.dumps({'log': str(os.getpid())}), flush=True)\ntime.sleep(60)\n")
        pids, started = [], time.monotonic()

        def check():
            if pids:
                raise TimeoutError("past the deadline")
        with self.assertRaisesRegex(TimeoutError, "past the deadline"):
            apart.score("model", "data", pids.append, check)
        self.assertLess(time.monotonic() - started, 30)
        if os.name == "posix":
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pids[0]), 0)

    def test_the_real_child_scores_with_the_reference(self):
        with tempfile.TemporaryDirectory() as data:
            with self.assertRaisesRegex(RuntimeError, "no result"):   # no prepared.json: its traceback on stderr
                apart.score("model", data)


if __name__ == "__main__":
    unittest.main()
