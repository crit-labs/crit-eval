"""protocol speed.host_quiet: an engine that computes on the host is measured on a quiet host. A speed case during
which other processes held more than the limit's CPU cores waits for the host to quiet and is measured once more;
a case still contended then fails the host_quiet gate, naming its cores. The numbers are the second measurement's,
never adjusted, and an engine that computes nothing on the host, or a result of an earlier protocol, is unchanged."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crit_eval.reports import status  # noqa: E402
from crit_eval.run import hostload, runner, speed  # noqa: E402
from crit_eval.run import requests as case_requests  # noqa: E402

PROTOCOL = runner.load_json(runner.EVAL_DIR / "protocol.json")
RULE = PROTOCOL["speed"]["host_quiet"]
ON_HOST = {"max_context": 64, "host_bytes_per_pass": {"link": 1e9, "cpu": 2e9}}
ON_DEVICE = {"max_context": 64, "host_bytes_per_pass": {"link": 1e9}}


def loads(*cores):
    """A HostLoad whose successive measurements read `cores`."""
    queue = list(cores)

    class Load:
        def start(self):
            return self

        def cores(self):
            return queue.pop(0)
    return Load


def measure(info, cores, waited=None):
    """One speed case, a warmup and a repetition per measurement at 100 then 101 tok/s, other processes holding
    `cores` CPU cores over each measurement in turn. Returns (the case, requests sent, log lines, waits)."""
    prepared = {"stop_ids": [], "speed": [{"id": "a", "kind": "chat", "prompt_ids": [1, 2], "output_tokens": 4}]}
    decode = iter([100.0, 101.0, 100.0, 101.0, 100.0, 101.0])
    sent, lines, waits = [], [], []

    def timed(engine, prompt, n, **options):
        sent.append(n)
        return [7] * 4, {"decode_tps": next(decode), "ttft_ms": 50.0, "warmup": False, "request_ms": 200.0,
                         "prefill_tps": None, "tokens_per_round": None, "round_ms": None, "output_tokens": 256}

    def wait(rule):
        waits.append(rule)
        return waited or {"waited_s": 6.0, "other_cpu_cores": 0.4, "quiet": True}
    with patch.object(case_requests, "timed_generate", timed), patch.object(speed, "HostLoad", loads(*cores)), \
            patch.object(speed, "wait_for_quiet", wait):
        case = speed.run_speed(None, info, prepared, PROTOCOL, 1, 1, lines.append)["cases"]["a"]
    return case, len(sent), lines, waits


def result(cases, info=ON_HOST, protocol=PROTOCOL["protocol"]):
    return {"protocol": protocol, "engine": info, "speed": {"cases": cases}}


class HostQuietTests(unittest.TestCase):
    def test_the_rule_and_its_protocol(self):
        self.assertEqual((RULE["max_other_cores"], RULE["wait_seconds"], RULE["since"]), (1.0, 60, "crit-eval-v0.9.1"))
        self.assertEqual(PROTOCOL["protocol"], "crit-eval-v0.9.1")

    def test_a_contended_case_waits_for_a_quiet_host_and_is_measured_once_more(self):
        case, sent, lines, waits = measure(ON_HOST, (4.5, 0.3))
        self.assertEqual((sent, len(waits)), (4, 1))   # the warmup and repetition, twice
        self.assertEqual(case["host_other_cpu_cores"], 0.3)   # the second measurement's, not adjusted
        self.assertEqual([s["decode_tps"] for s in case["samples"] if not s["warmup"]], [101.0])
        self.assertEqual(case["host_quiet"], {"max_other_cores": 1.0, "measured_again_after": {
            "other_cpu_cores": 4.5, "waited_s": 6.0, "other_cpu_cores_after_wait": 0.4, "quiet": True}})
        self.assertTrue(any("other processes held 4.5 CPU cores (limit 1)" in line for line in lines), lines)
        self.assertEqual(status._host_quiet_gate(result({"a": case}))[0]["state"], "pass")

    def test_a_case_still_contended_after_the_wait_fails_the_gate_with_its_cores(self):
        case, sent, _, waits = measure(ON_HOST, (4.5, 5.8), {"waited_s": 60.0, "other_cpu_cores": 5.1, "quiet": False})
        self.assertEqual((sent, len(waits)), (4, 1))   # measured once more, never a third time
        self.assertEqual(case["host_other_cpu_cores"], 5.8)
        (gate,) = status._host_quiet_gate(result({"a": case}))
        self.assertEqual(gate["state"], "fail")
        self.assertIn("speed a 5.8 CPU cores (limit 1; 4.5 before it was measured again after 60 s)", gate["detail"])

    def test_a_quiet_host_and_an_engine_on_the_device_measure_once(self):
        for info, cores in ((ON_HOST, (0.8,)), (ON_DEVICE, (4.5,)), ({"max_context": 64}, (4.5,))):
            with self.subTest(info=info, cores=cores):
                case, sent, _, waits = measure(info, cores)
                self.assertEqual((sent, waits), (2, []))
                self.assertEqual(case["host_other_cpu_cores"], cores[0])
        quiet, _, _, _ = measure(ON_HOST, (0.8,))
        self.assertEqual(quiet["host_quiet"], {"max_other_cores": 1.0, "measured_again_after": None})
        device, _, _, _ = measure(ON_DEVICE, (4.5,))
        self.assertNotIn("host_quiet", device)
        self.assertEqual(status._host_quiet_gate(result({"a": device}, ON_DEVICE)),
                         [{"name": "host_quiet", "state": "pass", "detail": "the engine computes nothing on the host"}])

    def test_a_result_of_an_earlier_protocol_has_no_such_gate(self):
        busy = {"status": "measured", "host_other_cpu_cores": 5.8}
        self.assertEqual(status._host_quiet_gate(result({"a": busy}, protocol="crit-eval-v0.9.0")), [])
        self.assertEqual(status._host_quiet_gate(result({"a": busy}, protocol="crit-eval-v8")), [])

    def test_a_host_that_gives_no_cpu_time_is_unmeasured(self):
        case = {"status": "measured", "host_other_cpu_cores": None,
                "host_quiet": {"max_other_cores": 1.0, "measured_again_after": None}}
        (gate,) = status._host_quiet_gate(result({"a": case}))
        self.assertEqual(gate["state"], "unmeasured")
        self.assertIn("speed a", gate["detail"])

    def test_the_wait_is_bounded(self):
        slept = []
        with patch.object(hostload, "HostLoad", loads(*([5.0] * 100))):
            found = hostload.wait_for_quiet(RULE, sleep=slept.append)
        self.assertEqual(found, {"waited_s": 60.0, "other_cpu_cores": 5.0, "quiet": False})
        self.assertEqual(len(slept), 30)
        with patch.object(hostload, "HostLoad", loads(5.0, 0.6)):
            self.assertEqual(hostload.wait_for_quiet(RULE, sleep=lambda s: None),
                             {"waited_s": 4.0, "other_cpu_cores": 0.6, "quiet": True})
        self.assertTrue(hostload.computes_on_host(ON_HOST))
        self.assertFalse(hostload.computes_on_host(ON_DEVICE) or hostload.computes_on_host(None))


if __name__ == "__main__":
    unittest.main()
