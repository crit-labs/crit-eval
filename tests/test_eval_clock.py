"""crit_eval.run.clock: a run is timed with a clock that keeps time, and the result says when the system's does not."""
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crit_eval.run import clock  # noqa: E402


def watched(run, system, host):
    """A Watch's report over readings of (0, run), (0, system), (0, host) seconds."""
    readings = [{"run": 0.0, "system": 0.0, "host": None if host is None else 0.0},
                {"run": run, "system": system, "host": host}]
    with patch.object(clock, "_readings", side_effect=readings), patch.object(clock, "now", return_value=run):
        return clock.Watch().report()


class ClockTests(unittest.TestCase):
    def test_a_fast_system_clock_is_named_and_the_runs_times_stand(self):
        # WSL2 on 2026-12-28: the steered clock 4 % fast, the unsteered one the host's own rate
        found = watched(100.0, 104.0, 100.0)
        self.assertEqual((found["system_rate"], found["run_rate"]), (1.04, 1.0))
        self.assertRegex(found["problem"], "system's clock runs 4.0% fast. Eval's times are right")

    def test_a_run_clock_the_host_contradicts_makes_the_figures_wrong(self):
        self.assertRegex(watched(103.0, 100.0, 100.0)["problem"], "3.0% fast by the host's clock.*speed low")
        self.assertRegex(watched(97.0, 100.0, 100.0)["problem"], "3.0% slow by the host's clock.*speed high")

    def test_clocks_that_agree_or_a_host_that_shows_none_are_no_problem(self):
        self.assertIsNone(watched(100.0, 100.05, 100.02)["problem"])
        found = watched(100.0, 100.0, None)
        self.assertEqual((found["run_rate"], found["problem"]), (None, None))

    def test_the_clocks_of_this_machine(self):
        with patch.object(clock, "LEAST_SECONDS", 0.05):
            found = clock.Watch().report()
        self.assertGreaterEqual(found["seconds"], 0.0)
        self.assertAlmostEqual(found["system_rate"], 1.0, delta=0.2)
        target = clock.now() + 0.02
        clock.sleep_until(target)
        self.assertGreaterEqual(clock.now(), target)

    def test_nothing_a_run_times_reads_the_steered_clock(self):
        for path in sorted((ROOT / "crit_eval/run").glob("*.py")):
            if path.name != "clock.py":
                self.assertIsNone(re.search(r"\b(?:perf_counter|monotonic)\b", path.read_text(encoding="utf-8")), path)
        for path in (ROOT / "crit_eval/probe").glob("device_probe*"):
            self.assertIn("CLOCK_MONOTONIC_RAW", path.read_text(encoding="utf-8"))
            self.assertNotIn("Clock = std::chrono", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
