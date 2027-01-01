"""crit_eval.run.start: the engine's start as a result, reported and never judged."""
import unittest

from crit_eval.reports import status
from crit_eval.run.start import WARM_BUDGET_SECONDS, over_budget, start_of, start_text

CORE = {"seconds": 41.0, "phases": {"setup": .01, "plugins": 31.0, "open": 4.0, "warm": 6.0},
        "plugins": {"model-template": 22.0, "grouped-experts": 6.0, "token-sampling": 2.0},
        "built": {"crit_kernels": 0, "triton": 0}, "cold": False}


class Engine:
    def __init__(self, telemetry):
        self.found = telemetry

    def telemetry(self):
        if isinstance(self.found, Exception):
            raise self.found
        return self.found


class StartTests(unittest.TestCase):
    def test_an_opened_engine_s_start_is_eval_s_timing_with_the_engine_s_account(self):
        found = start_of(Engine({"load": {"start": CORE}}), 42_500.0)
        self.assertEqual(found, {"seconds": 42.5, "source": "opened", "cold": False, "phases": CORE["phases"],
                                 "plugins": CORE["plugins"], "built": CORE["built"]})
        # An engine with no account of its start, or one whose report fails: Eval's timing alone.
        for engine in (Engine(None), Engine({"load": {}}), Engine(RuntimeError("no report")), object()):
            self.assertEqual(start_of(engine, 1_000.0), {"seconds": 1.0, "source": "opened", "cold": None,
                                                         "phases": None, "plugins": None, "built": None})

    def test_a_served_engine_s_start_is_its_server_s_load(self):
        self.assertEqual(start_of(Engine({"load": {"start": CORE}}), 3.0, served=True)["seconds"], 41.0)
        self.assertEqual(start_of(Engine({"load": {"start": CORE}}), 3.0, served=True)["source"], "served")
        self.assertIsNone(start_of(Engine({}), 3.0, served=True))

    def test_only_a_warm_start_past_the_budget_is_over_it(self):
        self.assertFalse(over_budget(None))
        self.assertFalse(over_budget({"seconds": WARM_BUDGET_SECONDS + 1, "cold": None}))   # unknown: not judged
        self.assertFalse(over_budget({"seconds": WARM_BUDGET_SECONDS + 1, "cold": True}))
        self.assertTrue(over_budget({"seconds": WARM_BUDGET_SECONDS + 1, "cold": False}))

    def test_a_start_with_a_budget_of_its_own_is_held_to_it(self):
        core = {**CORE, "file_bytes": 63 << 30, "budget_seconds": 77.0}   # tens of GiB of experts to read
        found = start_of(Engine({"load": {"start": core}}), 65_000.0)
        self.assertEqual((found["budget_seconds"], found["file_bytes"]), (77.0, 63 << 30))
        self.assertFalse(over_budget(found))
        self.assertTrue(start_text(found).endswith("within the 77 s warm budget"))
        self.assertTrue(over_budget({**found, "seconds": 78.0}))
        self.assertEqual(status._start_kpi({"start": found})["budget_seconds"], 77.0)

    def test_the_text_names_the_longest_phases_and_plugins_and_the_budget(self):
        found = start_of(Engine({"load": {"start": CORE}}), 41_000.0)
        self.assertEqual(start_text(found), "41.0 s warm (plugins 31.0 s, warm 6.0 s, open 4.0 s, model-template "
                                            "22.0 s, grouped-experts 6.0 s); over the 30 s warm budget")
        cold = {**found, "seconds": 240.0, "cold": True, "built": {"triton": 14, "crit_kernels": 0}}
        self.assertTrue(start_text(cold).startswith("240.0 s cold, built 14 triton ("))
        self.assertNotIn("budget", start_text(cold))
        self.assertEqual(start_text({"seconds": 2.0, "cold": None}), "2.0 s cold or warm unknown")
        self.assertEqual(start_text(None), "unmeasured")

    def test_status_reports_the_start_and_judges_nothing_by_it(self):
        found = start_of(Engine({"load": {"start": CORE}}), 41_000.0)
        kpi = status._start_kpi({"start": found})
        self.assertEqual((kpi["budget_seconds"], kpi["over_budget"]), (WARM_BUDGET_SECONDS, True))
        self.assertIsNone(status._start_kpi({}))   # a result from before Eval recorded it
        (line,) = status._render_start(kpi)
        self.assertTrue(line.startswith("  start    41.0 s warm"))
        self.assertTrue(line.endswith("over the 30 s warm budget (reported, not judged)"))


if __name__ == "__main__":
    unittest.main()
