"""The gate pre-check's lower-context item: the certified gate's comparison on LOWER_SAMPLES samples of each case at
each context, its tolerance the protocol's or the case's own spread, failed where a case is slower than that,
unverified where so few samples spread too wide to judge."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crit_eval.run import precheck, requests  # noqa: E402

SETTINGS = {"tolerance": 0.05}


def case(decode, ttft, engine_first_token=None):
    """A measured case of per-sample decode tok/s and first-token ms (engine's own first token where given)."""
    samples = [{"decode_tps": d, "ttft_ms": t, **({"first_token_ms": e} if e is not None else {})}
               for d, t, e in zip(decode, ttft, engine_first_token or [None] * len(decode))]
    middle = lambda values: sorted(values)[len(values) // 2]  # noqa: E731
    return {"status": "measured", "samples": samples, "decode_tps": middle(decode), "ttft_ms": middle(ttft)}


class LowerContextTests(unittest.TestCase):
    def test_a_case_as_fast_at_the_lower_context_passes(self):
        high = {"cases": {"short": case([100, 101, 100], [30, 30, 31])}}
        low = {"cases": {"short": case([100, 100, 99], [30, 31, 30])}}
        item = precheck.lower_item(high, low, 65536, SETTINGS)
        self.assertEqual(item["state"], "passed", item)

    def test_one_slow_sample_among_three_does_not_fail_a_case(self):
        # The single-sample pre-check failed on whichever case one slow request hit (35 -> 83 ms on one run):
        # the median of three is the case's time, and the slow sample's spread widens its tolerance.
        high = {"cases": {"short": case([100, 100, 100], [35, 35, 36])}}
        low = {"cases": {"short": case([100, 100, 100], [35, 83, 36])}}
        self.assertEqual(precheck.lower_item(high, low, 65536, SETTINGS)["state"], "passed")

    def test_a_case_slower_on_every_sample_fails(self):
        high = {"cases": {"long": case([50, 50, 51], [800, 805, 802])}}
        low = {"cases": {"long": case([50, 50, 50], [960, 965, 962])}}
        item = precheck.lower_item(high, low, 65536, SETTINGS)
        self.assertEqual(item["state"], "failed", item)
        self.assertIn("long first token", item["detail"])

    def test_samples_too_spread_to_judge_are_unverified_not_failed(self):
        high = {"cases": {"long": case([50, 50, 50], [800, 1100, 820])}}
        low = {"cases": {"long": case([50, 50, 50], [1300, 1310, 1290])}}
        item = precheck.lower_item(high, low, 65536, SETTINGS)
        self.assertEqual(item["state"], "unverified", item)
        self.assertIn("spread too wide", item["detail"])

    def test_the_engines_own_first_token_is_judged_where_both_contexts_report_it(self):
        # A reopened host's first requests pay its cold caches outside the engine: the engine's own time decides.
        high = {"cases": {"long": case([50] * 3, [800, 801, 802], [700, 700, 701])}}
        low = {"cases": {"long": case([50] * 3, [900, 901, 902], [701, 700, 702])}}
        self.assertEqual(precheck.lower_item(high, low, 65536, SETTINGS)["state"], "passed")

    def test_a_case_still_rising_after_the_reopen_is_named_as_warming(self):
        # An engine opened again in the same host whose decode climbs on every sample has not settled: the item says
        # so, whatever its verdict, as the certified round can stop on that case's spread.
        high = {"cases": {"chat": case([130, 131, 130], [500, 501, 500]), "agent": case([117, 118, 117], [900] * 3)}}
        low = {"cases": {"chat": case([128, 131, 133], [530, 531, 529]), "agent": case([84, 101, 143], [900] * 3)}}
        item = precheck.lower_item(high, low, 49152, SETTINGS)
        self.assertEqual(item["warming"], {"agent": round(143 / 84 - 1, 3)}, item)
        self.assertIn("still warming after the reopen", item["detail"])
        self.assertIn("agent +70%", item["detail"])
        settled = precheck.lower_item(high, {"cases": {"chat": case([130, 131, 130], [500, 501, 500]),
                                                       "agent": case([117, 118, 117], [900] * 3)}}, 49152, SETTINGS)
        self.assertNotIn("warming", settled)

    def test_speed_samples_warm_each_case_and_time_it_lower_samples_times(self):
        calls = []

        def timed(engine, prompt, output_tokens, **options):
            calls.append(len(prompt))
            return None, {"decode_tps": 10.0 + len(calls), "ttft_ms": 5.0}
        with patch.object(requests, "timed_generate", timed):   # every case request goes through requests.send
            found = precheck.speed_samples(None, [{"id": "a", "prompt_ids": [1, 2], "output_tokens": 4}])
        self.assertEqual(len(calls), 1 + precheck.LOWER_SAMPLES)
        self.assertEqual(len(found["cases"]["a"]["samples"]), precheck.LOWER_SAMPLES)
        self.assertEqual(found["cases"]["a"]["decode_tps"], 13.0)   # the median of 12, 13, 14

    def test_a_reopened_engine_still_climbing_gets_the_certified_rounds_warm_ups(self):
        # After a same-host reopen decode climbs 60, 80, 100, 101, 101: with the protocol's steady-state rule the
        # case is timed once it settles, as the certified round times it, and says how many warm-ups it took.
        speeds = iter([60.0, 80.0, 100.0, 101.0, 101.0, 101.0, 101.0])

        def timed(engine, prompt, output_tokens, **options):
            return None, {"decode_tps": next(speeds), "ttft_ms": 5.0, "request_ms": 500.0, "output_tokens": 64}
        rule = {"tolerance": 0.1, "max_warmup_runs": 4, "max_warmup_tokens": 1024, "max_warmup_requests": 16}
        with patch.object(requests, "timed_generate", timed):
            found = precheck.speed_samples(None, [{"id": "a", "prompt_ids": [1, 2], "output_tokens": 4}], rule=rule)
        row = found["cases"]["a"]
        self.assertEqual(row["warmups"], 3)
        self.assertEqual([s["decode_tps"] for s in row["samples"]], [101.0, 101.0, 101.0])

    def test_slower_while_still_settling_is_unverified_and_slower_once_settled_fails_naming_it(self):
        high = {"cases": {"agent": case([117, 118, 117], [900] * 3)}}
        # Still climbing on every sample past the warm-ups: the reopen's warm-up, not the context's cost
        climbing = {"cases": {"agent": {**case([100, 103, 106], [900] * 3), "warmups": 5}}}
        item = precheck.lower_item(high, climbing, 49152, SETTINGS)
        self.assertEqual(item["state"], "unverified", item)
        self.assertIn("slower while it is still settling after the reopen", item["detail"])
        self.assertIn("the reopened engine's warm-up, not a lower context's cost", item["detail"])
        self.assertNotIn("settled_after", item)
        # Settled after two more warm-ups, and still slower: a genuinely slower reopened engine or context
        settled = {"cases": {"agent": {**case([96, 95, 96], [900] * 3), "warmups": 3}}}
        item = precheck.lower_item(high, settled, 49152, SETTINGS)
        self.assertEqual(item["state"], "failed", item)
        self.assertIn("slower once settled after 2 more warm-up requests", item["detail"])
        self.assertEqual(item["settled_after"], {"agent": 2})
        # Settled and as fast: passes, and says the reopened engine needed the warm-ups
        item = precheck.lower_item(high, {"cases": {"agent": {**case([117, 117, 118], [900] * 3), "warmups": 3}}},
                                   49152, SETTINGS)
        self.assertEqual(item["state"], "passed", item)
        self.assertIn("settled after more warm-up requests (as the certified round warms a case): agent 2",
                      item["detail"])


if __name__ == "__main__":
    unittest.main()
