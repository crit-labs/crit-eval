"""The concurrency part (protocol concurrency): closed-loop clients against a fake server that runs several requests at
once, the levels it measures, its aggregate, peak, per-request and consistency figures, the concurrency gate, its
budget, journal and status, and the batched ceiling; and the open loop after the levels (seeded Poisson arrivals below,
near and above the measured capacity), which shows a queueing server's overload where the closed loops cannot."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("", "tests"): sys.path.insert(0, str(ROOT / _folder))
from crit_eval.run import adapters, chat, concurrency, requests, runner  # noqa: E402
from crit_eval.limits import batched, tiers  # noqa: E402
from crit_eval.quality import prepare  # noqa: E402
from crit_eval.reports import compare, status  # noqa: E402
from test_eval_server import REPLY, Text, write_data  # noqa: E402

PROTOCOL = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))


def run_levels_for_status():
    """A result whose concurrency part measured a drafting engine at 1 and 4 clients, as run_concurrency records it with
    drafted_levels, for status."""
    def level(clients, aggregate, plain, drafted):
        return {"aggregate_tps": aggregate, "qualified": True, "peak_concurrency": clients, "streaming_peak": clients,
                "ran_together": clients > 1 or None, "ttft_ms_p50": 50.0, "ttft_ms_p95": 90.0, "decode_tps_p50": 60.0,
                "fraction_of_ceiling": aggregate / plain, "speedup": aggregate / 150.0, "expected_speedup": None,
                "fraction_of_expected": None, "expected_missing": None, "ceiling": {"ceiling_tps": plain, "bound": "memory"},
                "drafted_ceiling": {"ceiling_tps": drafted, "basis": "the run's tokens per round, width + 1 columns per row"},
                "fraction_of_drafted": aggregate / drafted, "drafted_missing": None,
                "consistency": {"fraction": 1.0, "compared": 2, "matched": 2, "differences": {}}, "errors": []}
    return {"requirements": {"exactness": "relaxed", "speculative_match": "reported", "quality_mode": "speed"},
            "context": {"tokens": None, "reason": "not given", "missing": []}, "engine": {"speculative": True},
            "concurrency": {"status": "measured", "max_concurrent_requests": 6, "requests_per_client": 4,
                            "output_tokens": 128, "ceiling_basis": "one token per row per step", "skipped": {},
                            "levels": {"1": level(1, 150.0, 72.0, 192.0), "4": level(4, 250.0, 282.0, 754.0)}}}


class BatchingChat(BaseHTTPRequestHandler):
    """A server that runs requests at once: each streams REPLY's first max_tokens characters, one per `step` seconds,
    whatever else runs. With `unstable`, a reply's characters from the sixth on come out upper case while another
    request runs beside it (an engine whose batched arithmetic is not its serial arithmetic)."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/health" and self.server.telemetry:   # crit serve's engine counters (engine_telemetry)
            cache = {"reads": self.server.telemetry["expert_reads"], "hits": self.server.telemetry["expert_hits"]}
            self.wfile.write(json.dumps({"engine_telemetry": {"expert_cache": cache}}).encode())
            return
        self.wfile.write(json.dumps({"object": "list", "data": [{"id": "fake", **self.server.card}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.server.serial:   # one request at a time, whatever the card says
            self.server.one.acquire()
        with self.server.lock:
            self.server.active += 1
            self.server.peak = max(self.server.peak, self.server.active)
        try:
            reply = REPLY[:body["max_tokens"]]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for index, piece in enumerate([""] + list(reply)):
                if self.server.unstable and index > 5 and self.server.active > 1:
                    piece = piece.upper()
                event = {"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(self.server.step)
            usage = {"prompt_tokens": 20, "completion_tokens": len(reply), **self.server.usage}
            for event in ({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                          {"choices": [], "usage": usage, **({"crit_telemetry": self.server.telemetry}
                                                             if self.server.telemetry else {})}):
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        finally:
            with self.server.lock:
                self.server.active -= 1
            if self.server.serial:
                self.server.one.release()


# The 2026-11-25 tool-call case as crit serve streamed it (tests/fixtures/tool_call_2026_11_25.json): a reply long
# enough to finish its call came as delta tool_calls, one the output limit cut as text with the format's markers.
RECORDED = json.loads((ROOT / "tests/fixtures/tool_call_2026_11_25.json").read_text(encoding="utf-8"))


class ToolCallChat(BatchingChat):
    """BatchingChat, but a request with tools replies as the recorded tool-call case did: its call finished (the
    recorded speed reply, as content and delta tool_calls, finish_reason tool_calls) when max_tokens holds the whole
    call, else the recorded cut reply's first max_tokens characters as text (finish_reason length)."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not body.get("tools"):
            self.rfile = io.BytesIO(json.dumps(body).encode())
            self.headers.replace_header("Content-Length", str(len(json.dumps(body).encode())))
            return BatchingChat.do_POST(self)
        done, cut = RECORDED["finished"], RECORDED["cut"]
        call = done["content"] + done["name"] + done["arguments"]
        if body["max_tokens"] >= len(call):
            arguments = done["arguments"]
            deltas = ([{"content": done["content"]}, {"tool_calls": [{"index": 0, "function": {"name": done["name"]}}]}]
                      + [{"tool_calls": [{"index": 0, "function": {"arguments": arguments[i:i + 50]}}]}
                         for i in range(0, len(arguments), 50)])
            finish, used = "tool_calls", len(call)
        else:
            text = cut["text"][:body["max_tokens"]]
            deltas, finish, used = [{"content": text[i:i + 10]} for i in range(0, len(text), 10)], "length", len(text)
        with self.server.lock:
            self.server.active += 1
            self.server.peak = max(self.server.peak, self.server.active)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta in [{"content": ""}] + deltas:
                event = {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(self.server.step)
            for event in ({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                          {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": used}}):
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        finally:
            with self.server.lock:
                self.server.active -= 1


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), BatchingChat)
        self.server.card = {"max_concurrent_requests": 4}
        self.server.lock, self.server.active, self.server.peak = threading.Lock(), 0, 0
        self.server.step, self.server.unstable, self.server.usage = 0.002, False, {}
        self.server.serial, self.server.one, self.server.telemetry = False, threading.Lock(), None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        patcher = patch.object(chat, "load_text", lambda model, chat_template=None: Text())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.data = Path(tempfile.mkdtemp())
        write_data(self.data)
        self.protocol = json.loads(json.dumps(PROTOCOL))
        self.protocol["concurrency"]["requests_per_client"] = 2   # CI-sized levels of the cases' 12-token requests

    def engine(self, context_tokens=4096):
        prepared = json.loads((self.data / "prepared.json").read_text())
        return adapters.open_engine(chat.Server(self.url, prepared), "unused-model", {}, True, context_tokens)

    def speed_reply(self, case_id, tokens):
        """A speed part's measured case: its reply and the request it replies to, the case's own."""
        prepared = json.loads((self.data / "prepared.json").read_text())
        case = next(c for c in prepared["speed"] if c["id"] == case_id)
        return {"status": "measured", "tokens": tokens,
                "request_sha256": requests.request_sha256(requests.case_request(case, "speed", self.protocol))}

    def measure(self, result=None, fits=None, inputs=None, required=4096):
        prepared = json.loads((self.data / "prepared.json").read_text())
        engine, info = self.engine()
        serial = result if result is not None else {"speed": {"cases": {
            "chat": self.speed_reply("chat", prepare.token_ids(Text(), REPLY[:12]))}}}
        return concurrency.run_concurrency(engine, info, prepared, self.protocol, serial, required, lambda m: None,
                                           fits, inputs)

    def test_levels_measure_the_aggregate_peak_first_tokens_and_consistency(self):
        self.server.step = 0.004
        found = self.measure()
        self.assertEqual((found["status"], found["planned"], found["max_concurrent_requests"]), ("measured", [1, 2, 4], 4))
        self.assertEqual(found["pool"], ["chat", "tool-call", "heldout/de"])
        for clients in (1, 2, 4):
            level = found["levels"][str(clients)]
            self.assertTrue(level["qualified"], level["errors"])
            self.assertEqual((level["peak_concurrency"], level["requests"], level["completion_tokens"]),
                             (clients, 2 * clients, 2 * clients * 12))
            # The replies streamed at once: the server ran the requests together (one client runs beside nothing).
            self.assertEqual(level["ran_together"], True if clients > 1 else None)
            self.assertGreaterEqual(level["streaming_peak"], min(2, clients))
            self.assertAlmostEqual(level["speedup"], level["aggregate_tps"] / found["levels"]["1"]["aggregate_tps"])
            self.assertGreater(level["ttft_ms_p95"], 0)
            self.assertGreater(level["decode_tps_p50"], 0)
            # Every chat reply equals the speed part's serial reply as far as that went.
            self.assertEqual(level["consistency"]["fraction"], 1.0)
            self.assertGreater(level["consistency"]["compared"], 0)
        # The server runs the clients at once: four of them deliver well over twice one's tokens per second.
        self.assertGreater(found["levels"]["4"]["aggregate_tps"], 2 * found["levels"]["1"]["aggregate_tps"])
        self.assertGreaterEqual(self.server.peak, 4)   # the open loop after the levels may hold more in flight

    def test_replies_that_differ_under_batching_are_reported_with_their_first_difference(self):
        self.server.unstable = True
        level = self.measure()["levels"]["2"]
        self.assertTrue(level["qualified"])
        self.assertLess(level["consistency"]["fraction"], 1.0)
        first = {d["first_difference"] for d in level["consistency"]["differences"].values()}
        self.assertTrue(first and min(first) >= 5, first)

    def gate(self, found, mode="preserve"):
        return status._concurrency_gate({"concurrency": found, "requirements": {"quality_mode": mode}})

    def test_the_gate_passes_an_engine_whose_batched_replies_are_its_serial_ones_and_scale(self):
        self.server.step = 0.004
        gate = self.gate(self.measure())
        self.assertEqual(gate["state"], "pass", gate["detail"])
        self.assertIn("batched replies equal their serial ones", gate["detail"])

    def test_the_gate_fails_replies_that_change_under_batching(self):
        self.server.unstable = True
        gate = self.gate(self.measure())
        self.assertEqual(gate["state"], "fail")
        self.assertIn("differs from its serial reply at token", gate["detail"])

    def test_the_gate_fails_a_server_that_runs_its_clients_one_after_another(self):
        # Its clients see their requests in flight together, queued at the server: only the replies show it streamed
        # one at a time.
        self.server.serial, self.server.step = True, 0.004
        found = self.measure()
        self.assertEqual(self.server.peak, 1)
        for clients in ("2", "4"):
            level = found["levels"][clients]
            self.assertEqual((level["qualified"], level["peak_concurrency"]), (True, int(clients)))
            self.assertEqual((level["ran_together"], level["streaming_peak"]), (False, 1))
        gate = self.gate(found)
        self.assertEqual(gate["state"], "fail")
        self.assertIn("2 clients did not run together: at most 1 of their 2 replies streamed at a time", gate["detail"])

    def test_replies_streaming_at_once_are_counted_by_their_overlap(self):
        row = lambda first, last: {"first": first, "last": last}   # noqa: E731
        self.assertEqual(concurrency.streaming_peak([row(0, 1), row(1, 2), row(2, 3)]), 1)   # one after another
        self.assertEqual(concurrency.streaming_peak([row(0, 2), row(1, 3), row(1.5, 4)]), 3)
        # A reply of one chunk streams over no interval; a request without a reply is no stream.
        self.assertEqual(concurrency.streaming_peak([row(0, 0), row(0, 0), {"first": None, "last": None}]), 0)
        # Two or more at once ran together, one at a time did not, none at all shows nothing (each in one chunk).
        self.assertEqual([concurrency.together(4, peak) for peak in (0, 1, 2, 4)], [None, False, True, True])
        self.assertIsNone(concurrency.together(1, 1))

    def test_replies_in_one_chunk_leave_the_gate_unmeasured(self):
        # A server that sends each reply in one chunk: no reply streams over an interval, so nothing shows whether the
        # requests ran together.
        rows = [{"first": 0.5, "last": 0.5}, {"first": 0.6, "last": 0.6}]
        self.assertEqual(concurrency.together(2, concurrency.streaming_peak(rows)), None)
        level = lambda peak, together: {"qualified": True, "aggregate_tps": 9.0, "errors": [], "ran_together": together,  # noqa: E731
                                        "streaming_peak": peak, "consistency": {"compared": 2, "matched": 2,
                                                                                "differences": {}}}
        gate = self.gate({"status": "measured", "skipped": {}, "levels": {"1": level(0, None), "2": level(0, None)}})
        self.assertEqual(gate["state"], "unmeasured")
        self.assertIn("2 clients: no reply streamed over an interval (each came in one chunk)", gate["detail"])
        # Another condition that fails still fails it.
        gate = self.gate({"status": "measured", "skipped": {}, "levels": {
            "1": level(0, None), "2": level(0, None), "4": {**level(1, False), "qualified": False,
                                                            "errors": ["Expected requests are missing"]}}})
        self.assertEqual(gate["state"], "fail")

    def test_without_the_speed_part_each_case_runs_alone_first_and_is_compared(self):
        # crit eval run --only concurrency: no speed part's replies, so the part runs each pool speed case alone.
        self.server.step = 0.004
        found = self.measure(result={})
        self.assertEqual(found["serial_source"], "one-client runs")
        for level in found["levels"].values():
            self.assertGreater(level["consistency"]["compared"], 0)
            self.assertEqual(level["consistency"]["fraction"], 1.0)
        self.assertEqual(self.gate(found)["state"], "pass")
        self.server.unstable = True
        self.assertEqual(self.gate(self.measure(result={}))["state"], "fail")

    def test_a_speed_reply_to_another_request_is_never_the_serial_one(self):
        # A stored speed reply whose request is not the level's (another length, or a result from before requests
        # were recorded) is no serial reply: the case's request runs alone first, and the gate compares like with like.
        self.server.step = 0.004
        other = prepare.token_ids(Text(), REPLY[:12].upper())   # a reply to some other request
        found = self.measure(result={"speed": {"cases": {
            "chat": self.speed_reply("chat", prepare.token_ids(Text(), REPLY[:12])),
            "tool-call": {"status": "measured", "tokens": other, "request_sha256": "another request"}}}})
        self.assertEqual(found["serial_source"], "speed part and one-client runs")
        for level in found["levels"].values():
            cases = {c["case"] for c in level["consistency"]["differences"].values()}
            self.assertEqual(level["consistency"]["fraction"], 1.0, cases)
        self.assertEqual(self.gate(found)["state"], "pass")
        # The pool asks each case its own request: the speed cases' and the held-out prompt's 12 tokens.
        self.assertEqual(found["output_tokens"], {"chat": 12, "tool-call": 12, "heldout/de": 12})

    def test_the_2026_11_25_tool_call_case_is_compared_with_its_own_request(self):
        # The recorded failure: the speed part asked the tool-call case 256 tokens and its call finished (streamed as
        # delta tool_calls), every concurrency request asked 128 and its call was cut (streamed as text with the
        # format's markers), so the gate compared token lists of two shapes, different from the second token on,
        # at every level including one client's.
        done, cut = RECORDED["finished"], RECORDED["cut"]
        call = done["content"] + done["name"] + done["arguments"]
        old = concurrency.same_reply(prepare.token_ids(Text(), cut["text"]), prepare.token_ids(Text(), call), None)
        self.assertEqual(old, (False, len(done["content"])))
        # A server shaped like crit serve, the case asked as before: its speed request long enough to finish the call
        # (output 800 of a 748-character call, as 256 held its 233 tokens), a level's shorter (400, as 128).
        server = ThreadingHTTPServer(("127.0.0.1", 0), ToolCallChat)
        server.card, server.lock, server.active, server.peak = {"max_concurrent_requests": 4}, threading.Lock(), 0, 0
        server.step, server.unstable, server.usage, server.serial, server.telemetry = 0.0005, False, {}, False, None
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        prepared = json.loads((self.data / "prepared.json").read_text())
        tool = next(c for c in prepared["speed"] if c["id"] == "tool-call")
        tool["output_tokens"] = 800
        (self.data / "prepared.json").write_text(json.dumps(prepared))
        engine, info = self.engine()
        speed_tokens, sample, _ = requests.send(engine, requests.case_request(tool, "speed", self.protocol))
        self.assertEqual(sample["served"]["finish_reason"], "tool_calls")
        self.assertEqual(speed_tokens, prepare.token_ids(Text(), call))   # the recorded speed reply, as Eval read it
        before = engine.cohort([[tool["prompt_ids"]]], 400)["requests"][0]
        self.assertEqual(before["finish_reason"], "length")
        self.assertFalse(concurrency.same_reply(before["tokens"], speed_tokens, None)[0])   # the failure, again
        # Now every level asks the case its own request, which the speed reply answers: one shape, and the gate passes.
        found = concurrency.run_concurrency(engine, info, prepared, self.protocol, {"speed": {"cases": {
            "chat": self.speed_reply("chat", prepare.token_ids(Text(), REPLY[:12])),
            "tool-call": {**self.speed_reply("tool-call", speed_tokens)}}}}, 4096, lambda m: None)
        self.assertEqual(found["serial_source"], "speed part")
        self.assertEqual(found["output_tokens"]["tool-call"], 800)
        for level in found["levels"].values():
            consistency = level["consistency"]
            self.assertEqual((consistency["fraction"], consistency["differences"]), (1.0, {}))
        compared = sum(level["consistency"]["compared"] for level in found["levels"].values())
        self.assertGreater(compared, 0)
        self.assertEqual(self.gate(found)["state"], "pass")

    def test_the_gate_does_not_pass_on_no_reply_compared(self):
        level = lambda tps, peak: {"qualified": True, "aggregate_tps": tps, "errors": [], "streaming_peak": peak,  # noqa: E731
                                   "ran_together": concurrency.together(peak, peak),
                                   "consistency": {"compared": 0, "matched": 0, "differences": {}}}
        found = {"status": "measured", "skipped": {}, "levels": {"1": level(100.0, 1), "4": level(390.0, 4)}}
        gate = self.gate(found)
        self.assertEqual(gate["state"], "unmeasured")
        self.assertIn("no batched reply compared", gate["detail"])

    def test_the_gate_judges_replies_and_qualification_never_the_speedup(self):
        def level(tps, differences=None, together=True, peak=2):
            return {"qualified": True, "aggregate_tps": tps, "errors": [], "ran_together": together,
                    "streaming_peak": peak, "consistency": {"compared": 2, "matched": 2 - len(differences or {}),
                                                            "differences": differences or {}}}
        # An engine whose expert misses cross the host link serves little more at two clients: it passes, its speedup a
        # KPI against the cost model's.
        found = {"status": "measured", "skipped": {}, "levels": {"1": level(100.0, together=None, peak=1),
                                                                 "2": level(104.0)}}
        gate = self.gate(found)
        self.assertEqual(gate["state"], "pass", gate["detail"])
        self.assertIn("replies streaming at once at the peak: 2 clients 2 of 2", gate["detail"])
        self.assertNotIn("1.04", gate["detail"])
        found["levels"]["4"] = level(30.0, together=False, peak=1)
        gate = self.gate(found)
        self.assertEqual(gate["state"], "fail")
        self.assertIn("4 clients did not run together", gate["detail"])
        found["levels"]["4"] = level(390.0, peak=4)
        self.assertEqual(self.gate(found)["state"], "pass")
        # A difference at a near-tie passes in speed only; a decisive fork fails in either mode.
        tie = {"0:1": {"case": "chat", "match": False, "first_difference": 7,
                       "fork": {"position": 7, "tokens": [3, 4], "logprobs": [-0.5, -0.9], "gap": 0.4, "near_tie": True}}}
        found["levels"]["2"] = level(200.0, tie)
        self.assertEqual(self.gate(found, "speed")["state"], "pass")
        self.assertEqual(self.gate(found)["state"], "fail")
        tie["0:1"]["fork"].update(gap=4.0, near_tie=False)
        self.assertEqual(self.gate(found, "speed")["state"], "fail")
        unqualified = {**level(9.0), "qualified": False, "aggregate_tps": None, "errors": ["Expected requests are missing"]}
        self.assertEqual(self.gate({"status": "measured", "skipped": {},
                                    "levels": {"1": level(1.0, together=None), "2": unqualified}})["state"], "fail")
        # A part that did not measure, or measured one client alone, leaves it unmeasured.
        self.assertEqual(self.gate({"status": "unmeasured", "reason": "x"})["state"], "unmeasured")
        self.assertEqual(self.gate({"status": "measured", "skipped": {},
                                    "levels": {"1": level(1.0, together=None)}})["state"], "unmeasured")

    def test_cached_prompt_tokens_disqualify_a_level(self):
        self.server.usage = {"prompt_tokens_details": {"cached_tokens": 8}}
        level = self.measure()["levels"]["1"]
        self.assertFalse(level["qualified"])
        self.assertIsNone(level["aggregate_tps"])
        self.assertTrue(any("completion failed validation" in e for e in level["errors"]), level["errors"])

    def test_a_server_that_runs_one_request_or_reports_none_is_unmeasured(self):
        self.server.card = {"max_concurrent_requests": 1}
        found = self.measure()
        self.assertEqual((found["status"], found["max_concurrent_requests"]), ("unmeasured", 1))
        self.server.card = {}
        self.assertIn("reports no max_concurrent_requests", self.measure()["reason"])

    def test_levels_stop_at_the_capacity_and_the_kv_their_requests_hold(self):
        prompts = [{"id": "a", "prompt_ids": [1] * 100, "case": "a", "request": {"output_tokens": 44}},
                   {"id": "b", "prompt_ids": [1] * 120, "case": None, "request": {"output_tokens": 24}}]
        rule = self.protocol["concurrency"]
        # The longest request holds 120 + 24 tokens (the other 100 + 44): 32 of them fit 8,192 tokens of KV, 16 fit
        # 4,096.
        self.assertEqual(concurrency.levels(self.protocol, 64, 8192, prompts), [1, 2, 4, 8, 16, 32])
        self.assertEqual(concurrency.levels(self.protocol, 64, 4096, prompts), [1, 2, 4, 8, 16])
        self.assertEqual(concurrency.levels(self.protocol, 3, 1 << 20, prompts), [1, 2])
        self.assertEqual(rule["clients"], [1, 2, 4, 8, 16, 32, 64])
        # The pool: speed cases up to max_prompt_tokens, then the held-out prompts, each fitting the context.
        prepared = json.loads((self.data / "prepared.json").read_text())
        self.assertEqual([p["id"] for p in concurrency.pool(prepared, self.protocol, 4096)], ["chat", "tool-call", "heldout/de"])
        self.assertEqual(concurrency.pool(prepared, self.protocol, 30), [])

    def test_a_budget_stops_the_sweep_at_the_first_level_that_would_pass_it(self):
        asked = []

        def fits(name, seconds):
            asked.append((name, seconds))
            return name != "concurrency@4"
        found = self.measure(fits=fits)
        self.assertEqual(list(found["levels"]), ["1", "2"])
        self.assertIn("4", found["skipped"])
        # The first level has no rate to price it; the next ones are priced from the best aggregate so far.
        self.assertIsNone(asked[0][1])
        self.assertTrue(all(seconds > 0 for _, seconds in asked[1:]))

    def test_each_level_is_priced_against_the_batched_ceiling(self):
        terms = {"resident_bytes": 1e9, "expert_bytes": 0, "experts": 0, "experts_per_token": 0,
                 "dense_flops": {"bf16": 2e9}, "expert_flops": {}, "kv_bytes_per_token": 1000, "fixed_state_bytes": 0,
                 "attention_flops_per_pair": 0}
        found = self.measure(inputs=lambda: (terms, 1000.0, {"bf16": 100.0}, None))
        for clients, level in found["levels"].items():
            floor = level["ceiling"]
            self.assertEqual(floor["rows"], int(clients))
            self.assertAlmostEqual(level["fraction_of_ceiling"], level["aggregate_tps"] / floor["ceiling_tps"])
        unpriced = self.measure(inputs=lambda: (None, None, None, None))["levels"]["1"]
        self.assertIsNone(unpriced["ceiling"])
        self.assertIsNone(unpriced["expected_speedup"])
        self.assertIn("no batched ceiling", unpriced["expected_missing"])

    def test_each_level_reports_its_speedup_beside_the_cost_models(self):
        # A dense model read once per step for every row: the cost model expects close to N times one client.
        terms = {"resident_bytes": 1e9, "expert_bytes": 0, "experts": 0, "experts_per_token": 0,
                 "dense_flops": {"bf16": 2e9}, "expert_flops": {}, "kv_bytes_per_token": 1000, "fixed_state_bytes": 0,
                 "attention_flops_per_pair": 0}
        self.server.step = 0.004
        found = self.measure(inputs=lambda: (terms, 1000.0, {"bf16": 100.0}, None))
        one = found["levels"]["1"]
        self.assertEqual((one["speedup"], one["expected_speedup"]), (1.0, 1.0))
        for clients in ("2", "4"):
            level = found["levels"][clients]
            expected = level["ceiling"]["ceiling_tps"] / one["ceiling"]["ceiling_tps"]
            self.assertAlmostEqual(level["expected_speedup"], expected)
            self.assertGreater(level["expected_speedup"], 0.9 * int(clients))
            self.assertAlmostEqual(level["fraction_of_expected"], level["speedup"] / expected)
        # The status reports the speedup as a KPI beside its expectation; the gate does not read it.
        result = {"concurrency": found, "requirements": {"quality_mode": "preserve"}, "engine": {}}
        kpi = status._concurrency_kpi(result)
        self.assertAlmostEqual(kpi["levels"]["2"]["expected_speedup"], found["levels"]["2"]["expected_speedup"])
        text = "\n".join(status._render_concurrency(kpi))
        self.assertIn("speedup over one client's aggregate (reported, not judged): 2 clients", text)
        self.assertIn(f"of {found['levels']['2']['expected_speedup']:.2f}x expected (", text)
        self.assertNotIn("no expectation", text)
        # compare shows the speedup beside each level's aggregate.
        from crit_eval.run import host
        (self.data / "result.json").write_text(json.dumps({"label": "x", "engine": {"name": "fake"}, "host": host.describe(),
                                                           "model_sha256": "m", "suite_sha256": "s", "concurrency": found,
                                                           "requirements": {"quality_mode": "preserve"}}))
        table = compare.compare([self.data / "result.json"])
        self.assertIn(f"{found['levels']['2']['speedup']:.2f}x one client ({found['levels']['2']['fraction_of_expected']:.0%} "
                      f"of {found['levels']['2']['expected_speedup']:.2f}x expected)", table)

    @staticmethod
    def offloaded(rates=None):
        """A model with most experts in host memory (64 GB of experts, 24 GB of them on the device), its tiers as
        crit_eval.limits.tiers.derive gives them: link 28 GB/s, host memory 45 GB/s, a CPU of 1,000 GFLOPS."""
        gb = 1e9
        terms = {"resident_bytes": 4 * gb, "expert_bytes": 64 * gb, "experts": 512, "experts_per_token": 10,
                 "dense_flops": {"bf16": 2e9}, "expert_flops": {"nvfp4": 2 * 64e9}, "kv_bytes_per_token": 1000,
                 "fixed_state_bytes": 0, "attention_flops_per_pair": 0}
        where = {"scenario": "sparse_device_host", "tokens": 8192,
                 "bytes": {"resident": 4 * 10**9, "resident_off_device": 0, "experts": 64 * 10**9,
                           "experts_on_device": 24 * 10**9, "experts_off_device": 40 * 10**9},
                 "active_expert_bytes_per_token": 64 * 10**9 * 10 // 512,
                 "rates_gbs": rates or {"device": 1800, "link": 28, "host_memory_read": 45}, "cpu_gflops": 1000}
        return terms, tiers.derive(where, {"matmul_flops_per_token": {"nvfp4": 2.5e9}, "weight_bytes": 2.5e9})

    def test_misses_from_host_memory_bound_the_speedup_each_row_brings_its_own(self):
        # An engine with most experts in host memory: at a measured 64% hit rate each row's misses come from host
        # memory, so the cost model expects about one client's aggregate at two, and an engine serving 1.04x reaches
        # most of it. The host bytes take the faster of the link and the CPU.
        gb = 1e9
        terms, tiered = self.offloaded()
        host = {"tiers": tiered, "hit_rate": 0.64, "hit_rate_source": "engine"}
        rates = {"bf16": 200.0, "nvfp4": 800.0}
        one, _ = batched.step_floor(terms, 1, 1000, 1800.0, rates, host)
        two, _ = batched.step_floor(terms, 2, 1000, 1800.0, rates, host)
        self.assertEqual((one["bound"], two["bound"], one["hit_rate_source"]), ("cpu", "cpu", "engine"))
        self.assertAlmostEqual(one["host_bytes"], 64 * gb * 10 / 512 * 0.36, delta=1e3)
        self.assertAlmostEqual(one["host_paths_ms"]["link"], one["host_bytes"] / 28e9 * 1000)
        self.assertAlmostEqual(one["host_ms"], one["host_bytes"] / 45e9 * 1000)   # host memory reads faster than the link
        self.assertLess(two["ceiling_tps"] / one["ceiling_tps"], 1.05)
        # A link faster than host memory carries them; a slow CPU's arithmetic on many rows makes the link win too.
        _, fast = self.offloaded({"device": 1800, "link": 60, "host_memory_read": 45})
        self.assertEqual(batched.step_floor(terms, 1, 1000, 1800.0, rates, {**host, "tiers": fast})[0]["host_path"],
                         "link")
        slow = {**tiered, "cpu_gflops": 1.0}
        self.assertEqual(batched.step_floor(terms, 8, 1000, 1800.0, rates, {**host, "tiers": slow})[0]["host_path"],
                         "link")
        # Resident weights off the device beyond those a step reads (the placement counts the draft layers too) never
        # make the device's bytes negative.
        over = batched.step_floor(terms, 1, 1000, 1800.0, rates,
                                  {**host, "tiers": {**tiered, "resident_off_device_bytes": 9 * 10**9}})[0]
        self.assertGreaterEqual(over["memory_ms"], 0)
        self.assertEqual(over["host_bytes"], int(4 * gb + one["host_bytes"]))
        # All on the device the same model expects nearly twice as much.
        plain_one, _ = batched.step_floor(terms, 1, 1000, 1800.0, rates)
        plain_two, _ = batched.step_floor(terms, 2, 1000, 1800.0, rates)
        self.assertGreater(plain_two["ceiling_tps"] / plain_one["ceiling_tps"], 1.5)
        # 64 rows touch more experts than the device holds: at least the excess crosses, whatever the hit rate says.
        many, _ = batched.step_floor(terms, 64, 1000, 1800.0, rates, {**host, "hit_rate": 0.99})
        self.assertEqual(many["hit_rate_source"], "device capacity")
        self.assertAlmostEqual(many["host_bytes"], 64 * gb * batched.touched(512, 10, 64) - 24 * gb, delta=1e3)
        # Without a measured hit rate the misses beyond that bound are unmeasured: the ceiling holds the bound alone
        # and the level has no expectation.
        bare, _ = batched.step_floor(terms, 2, 1000, 1800.0, rates, {**host, "hit_rate": None})
        self.assertEqual((bare["hit_rate"], bare["hit_rate_source"], bare["host_bytes"]), (None, "unmeasured", 0))
        self.assertIn("expert_reads and expert_hits", bare["unmeasured"])
        at = lambda floor: {k: floor.get(k) for k in ("ceiling_tps", "bound", "hit_rate", "hit_rate_source",  # noqa: E731
                                                        "unmeasured")}
        levels = {"1": {"aggregate_tps": 30.0, "expected_at": {**at(bare), "ceiling_tps": 100.0}, "expected_at_missing": None},
                  "2": {"aggregate_tps": 31.0, "expected_at": {**at(bare), "ceiling_tps": 190.0}, "expected_at_missing": None}}
        concurrency.expectations(levels)
        self.assertIsNone(levels["2"]["expected_speedup"])
        self.assertIn("expert_reads and expert_hits", levels["2"]["expected_missing"])
        self.assertAlmostEqual(levels["2"]["speedup"], 31 / 30)
        # Host bytes without the probe's link and host memory rates are a missing input, not a guess.
        unprobed = {**tiered, "rates_gbs": {"link": None, "memory": None}}
        self.assertEqual(batched.step_floor(terms, 1, 1000, 1800.0, rates, {**host, "tiers": unprobed}),
                         (None, ["host link and host memory rates (re-run crit eval probe)"]))

    def test_a_level_whose_requests_report_expert_hits_is_priced_at_its_own_hit_rate(self):
        # Its ceiling (and so its fraction of it) at its own requests' hit rate; its expectation at the run's
        # single-stream rate, as every level's, so the expected speedups compare like with like.
        terms, tiered = self.offloaded()
        rates = {"bf16": 200.0, "nvfp4": 800.0}
        self.server.telemetry = {"expert_reads": 100, "expert_hits": 80}
        run = {"tiers": tiered, "hit_rate": 0.64, "hit_rate_source": "engine"}
        found = self.measure(inputs=lambda: (terms, 1800.0, rates, run))
        level = found["levels"]["2"]
        self.assertEqual(level["expert_hit_rate"], 0.8)
        self.assertEqual((level["ceiling"]["hit_rate"], level["ceiling"]["hit_rate_source"]), (0.8, "level requests"))
        self.assertEqual((level["expected_at"]["hit_rate"], level["expected_at"]["hit_rate_source"]), (0.64, "engine"))
        at = lambda rows: batched.step_floor(terms, rows, found["mean_context"], 1800.0, rates, run)[0]["ceiling_tps"]  # noqa: E731
        self.assertAlmostEqual(level["expected_speedup"], at(2) / at(1))
        self.assertAlmostEqual(level["fraction_of_ceiling"], level["aggregate_tps"] / level["ceiling"]["ceiling_tps"])
        self.assertEqual((found["hit_rate"], found["hit_rate_source"]), (0.64, "engine"))
        # The status names every level's ceiling's hit rate and the run's the expectations are priced at.
        text = "\n".join(status._render_concurrency(status._concurrency_kpi({"concurrency": found, "engine": {}})))
        self.assertIn("1 clients 80% (level requests), 2 clients 80% (level requests)", text)
        self.assertIn("at the run's single-stream 64% expert cache hit rate (engine)", text)
        # Without a run's rate the expectation is unmeasured even where a level's requests report hits.
        bare = self.measure(inputs=lambda: (terms, 1800.0, rates, {**run, "hit_rate": None,
                                                                    "hit_rate_source": "unmeasured"}))
        self.assertIsNone(bare["levels"]["2"]["expected_speedup"])
        self.assertIn("expert_reads and expert_hits", bare["levels"]["2"]["expected_missing"])
        text = "\n".join(status._render_concurrency(status._concurrency_kpi({"concurrency": bare, "engine": {}})))
        self.assertNotIn("optimistic", text)   # the levels' own ceilings are priced at their requests' hit rates
        # A served engine's own counters, from crit serve's /health.
        engine, _ = self.engine()
        self.assertEqual(engine.telemetry(), {"expert_cache": {"reads": 100, "hits": 80}})
        self.server.telemetry = None
        self.assertIsNone(engine.telemetry())

    def test_a_run_measures_concurrency_after_the_speed_part_and_status_reports_it(self):
        self.server.step = 0.0005
        protocol = self.protocol
        with patch.object(runner, "load_json", lambda path: protocol if Path(path).name == "protocol.json"
                          else json.loads(Path(path).read_text(encoding="utf-8"))):
            result = runner.run(None, "unused-model", self.data, self.data / "result.json", parts=("speed", "concurrency"),
                                warmups=0, repetitions=1, log=lambda m: None, context_tokens=4096, url=self.url + "/",
                                stage="full")
        self.assertEqual(result["concurrency"]["status"], "measured")
        self.assertEqual(list(result["concurrency"]["levels"]), ["1", "2", "4"])
        self.assertIn("concurrency", result["timing"]["parts"])
        gates = {g["name"]: g for g in result["status"]["gates"]}
        self.assertEqual(gates["concurrency"]["state"], "pass", gates["concurrency"]["detail"])
        kpi = result["status"]["kpis"]["concurrency"]
        self.assertEqual(kpi["levels"]["4"]["consistency"], 1.0)
        text = status.render(result["status"])
        self.assertIn("concurrency 3 levels up to 4 clients", text)
        self.assertIn("4 clients:", text)
        self.assertIn("| Concurrency 4 clients (aggregate tok/s) |", compare.compare([self.data / "result.json"]))

    def test_a_resumed_round_answers_its_levels_from_the_journal(self):
        self.server.step = 0.0005
        protocol = self.protocol
        options = dict(parts=("speed", "concurrency"), warmups=0, repetitions=1, log=lambda m: None,
                       context_tokens=4096, url=self.url + "/", stage="full")
        loads = lambda path: protocol if Path(path).name == "protocol.json" else json.loads(Path(path).read_text(encoding="utf-8"))  # noqa: E731
        with patch.object(runner, "load_json", loads):
            first = runner.run(None, "unused-model", self.data, self.data / "a.json", **options)
            served = self.server.peak
            self.server.shutdown()   # nothing left to serve: every request is in the journal
            again = runner.run(None, "unused-model", self.data, self.data / "b.json",
                               resume=self.data / "a.journal.jsonl", **options)
        self.assertGreaterEqual(served, 4)   # the 4-client level; the open loop's arrivals may hold more in flight
        self.assertEqual(again["concurrency"]["levels"], first["concurrency"]["levels"])
        self.assertEqual(again["concurrency"]["open_loop"], first["concurrency"]["open_loop"])   # each load one line
        self.assertEqual(first["concurrency"]["open_loop"]["status"], "measured")
        self.assertEqual(again["journal"]["live_calls"], 0)

    def test_open_loop_arrivals_are_one_seeded_poisson_pattern_at_each_rate(self):
        slow, fast = concurrency.arrival_offsets(2000, 2.0, 1), concurrency.arrival_offsets(2000, 8.0, 1)
        self.assertEqual(slow, concurrency.arrival_offsets(2000, 2.0, 1))          # the seed's, every run
        self.assertNotEqual(slow, concurrency.arrival_offsets(2000, 2.0, 2))
        self.assertEqual(slow[0], 0.0)
        self.assertTrue(all(b > a for a, b in zip(slow, slow[1:])))
        for a, b in zip(slow[1:], fast[1:]):                                       # the same pattern, four times as fast
            self.assertAlmostEqual(a, 4 * b)
        gaps = [b - a for a, b in zip(slow, slow[1:])]
        mean = sum(gaps) / len(gaps)
        self.assertAlmostEqual(mean, 0.5, delta=0.05)                              # exponential gaps of mean 1 / rate
        self.assertAlmostEqual(sum((g - mean) ** 2 for g in gaps) / len(gaps), 0.25, delta=0.05)
        # Jain's index: 1 for equal shares, 1/n when one request got everything.
        self.assertAlmostEqual(concurrency.fairness([3.0, 3.0, 3.0, 3.0]), 1.0)
        self.assertAlmostEqual(concurrency.fairness([4.0, 0.0, 0.0, 0.0]), 0.25)
        self.assertIsNone(concurrency.fairness([]))
        self.assertAlmostEqual(concurrency.slope([(0, 1), (1, 3), (2, 5)]), 2.0)
        self.assertIsNone(concurrency.slope([(0, 1), (1, 3)]))

    def open_protocol(self, requests=32):
        self.protocol["concurrency"]["open_loop"].update(min_requests=requests, max_requests=requests)

    def test_the_open_loop_reports_each_load_and_changes_no_level_or_gate(self):
        # A server that runs whatever arrives at once: no load piles up, and every request is served alike.
        self.server.step = 0.004
        self.open_protocol(24)
        found = self.measure()
        loop = found["open_loop"]
        self.assertEqual((loop["status"], loop["judged"], loop["requests"], loop["decode"]),
                         ("measured", False, 24, "sampled"))
        self.assertEqual(list(loop["rates"]), ["0.5", "0.9", "1.5"])
        best = max(found["levels"].values(), key=lambda level: level["aggregate_tps"])
        self.assertEqual(loop["capacity_tps"], best["aggregate_tps"])
        self.assertAlmostEqual(loop["capacity_rps"], best["aggregate_tps"] / 12)   # the cases' 12-token requests
        for load, rate in loop["rates"].items():
            with self.subTest(load=load):
                self.assertEqual((rate["requests"], rate["completed"], rate["failed"]), (24, 24, 0))
                self.assertAlmostEqual(rate["offered_rps"], float(load) * loop["capacity_rps"])
                for name in ("ttft_ms", "inter_token_ms", "latency_ms"):
                    found_at = [rate[name][key] for key in ("p50", "p90", "p95", "p99")]
                    self.assertEqual(found_at, sorted(found_at))
                    self.assertGreater(found_at[0], 0)
                self.assertGreater(rate["throughput_tps"], 0)
                self.assertIs(rate["overloaded"], False)
                self.assertGreater(rate["fairness"], 0.8)
                self.assertLess(rate["send_lag_ms_max"], 250)   # the load kept its schedule
        # More offered, more served: this server has room at every load.
        self.assertGreater(loop["rates"]["1.5"]["completed_rps"], loop["rates"]["0.5"]["completed_rps"])
        # The levels and the gate are what they are without it.
        self.assertEqual(self.gate(found)["state"], "pass")
        self.assertEqual(self.gate({k: v for k, v in found.items() if k != "open_loop"}), self.gate(found))
        text = "\n".join(status._render_concurrency(status._concurrency_kpi(
            {"concurrency": found, "engine": {}})))
        self.assertIn("open loop (reported, not judged): Poisson arrivals, 24 sampled requests a load", text)
        self.assertIn("1.5x (", text)
        self.assertIn("kept up", text)

    def test_the_open_loop_shows_the_overload_of_a_queueing_server_that_closed_loops_cannot(self):
        # One request at a time behind a card that says four. Its closed loops never hold more than their clients in
        # flight, however slow it is: each client waits for its reply. Arrivals that do not wait pile up above its
        # capacity, and every request waits longer than the one before.
        self.server.serial, self.server.step = True, 0.003
        self.open_protocol(32)
        found = self.measure()
        self.assertTrue(all(level["peak_concurrency"] <= 4 and level["qualified"]
                            for level in found["levels"].values()))
        loop = found["open_loop"]
        below, above = loop["rates"]["0.5"], loop["rates"]["1.5"]
        self.assertIs(above["overloaded"], True, above)
        self.assertIs(below["overloaded"], False, below)
        self.assertGreater(above["in_flight_peak"], 4)                      # more waiting than any closed loop held
        self.assertGreater(above["in_flight_end"], below["in_flight_end"])
        self.assertGreater(above["queue_growth_share"], 0.1)
        self.assertGreater(above["latency_growth"], 1.5)
        self.assertGreater(above["ttft_ms"]["p99"], 4 * below["ttft_ms"]["p50"])
        self.assertGreater(above["ttft_ms"]["p99"], above["ttft_ms"]["p50"])
        # It completes no more than it can serve, whatever is offered.
        self.assertLess(above["completed_rps"], 0.9 * above["offered_rps"])
        self.assertEqual((above["completed"], above["failed"]), (32, 0))
        text = "\n".join(status._render_concurrency(status._concurrency_kpi({"concurrency": found, "engine": {}})))
        self.assertIn("overloaded: the queue kept growing", text)

    def test_the_open_loop_fits_the_budget_and_needs_an_engine_that_sends_arrivals(self):
        asked = []

        def fits(name, seconds):
            asked.append((name, seconds))
            return name != "concurrency open loop@0.5"
        self.open_protocol(16)
        loop = self.measure(fits=fits)["open_loop"]
        self.assertEqual((list(loop["rates"]), list(loop["skipped"])), (["0.9", "1.5"], ["0.5"]))
        priced = {name: seconds for name, seconds in asked if name.startswith("concurrency open loop")}
        self.assertEqual(sorted(priced), ["concurrency open loop@0.5", "concurrency open loop@0.9",
                                          "concurrency open loop@1.5"])
        # A load below the capacity lasts as long as its arrivals, one above it as long as the server needs.
        self.assertAlmostEqual(priced["concurrency open loop@0.5"], 16 / (0.5 * loop["capacity_rps"]))
        self.assertAlmostEqual(priced["concurrency open loop@1.5"], 16 / loop["capacity_rps"])

        class Closed:
            """An engine with the closed loop alone (an adapter from before the open loop)."""
            def __init__(self, engine):
                self.engine, self.capacity, self.cohort = engine, engine.capacity, engine.cohort
                self.sampling_fields = engine.sampling_fields
        prepared = json.loads((self.data / "prepared.json").read_text())
        engine, info = self.engine()
        serial = {"speed": {"cases": {"chat": self.speed_reply("chat", prepare.token_ids(Text(), REPLY[:12]))}}}
        found = concurrency.run_concurrency(Closed(engine), info, prepared, self.protocol, serial, 4096, lambda m: None)
        self.assertEqual(found["open_loop"]["status"], "unmeasured")
        self.assertIn("sends no open-loop arrivals", found["open_loop"]["reason"])
        self.assertEqual(list(found["levels"]), ["1", "2", "4"])

    def test_batched_ceiling_terms(self):
        self.assertAlmostEqual(batched.touched(64, 8, 1), 0.125)
        self.assertAlmostEqual(batched.touched(64, 8, 8), 1 - (1 - 0.125) ** 8)
        self.assertEqual(batched.touched(0, 0, 8), 0.0)
        dense = {"resident_bytes": 10e9, "expert_bytes": 0, "experts": 0, "experts_per_token": 0,
                 "dense_flops": {"bf16": 2 * 5e9}, "expert_flops": {}, "kv_bytes_per_token": 100_000,
                 "fixed_state_bytes": 0, "attention_flops_per_pair": 0}
        one, _ = batched.step_floor(dense, 1, 1000, 1000.0, {"bf16": 200.0})
        many, _ = batched.step_floor(dense, 64, 1000, 1000.0, {"bf16": 200.0})
        self.assertEqual((one["bound"], round(one["memory_ms"], 3)), ("memory", 10.1))
        # 64 rows read the weights once and their own KV: the step costs far less than 64 single steps.
        self.assertLess(many["step_ms"], 64 * one["step_ms"] / 8)
        self.assertAlmostEqual(many["ceiling_tps"], 64 / many["step_ms"] * 1000)
        # At a short context the rows' KV is small and enough rows make the step compute bound.
        self.assertEqual(batched.step_floor(dense, 1024, 10, 1000.0, {"bf16": 200.0})[0]["bound"], "compute")
        moe = {**dense, "resident_bytes": 2e9, "expert_bytes": 64e9, "experts": 64, "experts_per_token": 8,
               "expert_flops": {"bf16": 2 * 64e9 / 2}}
        a, _ = batched.step_floor(moe, 1, 1000, 1000.0, {"bf16": 200.0})
        b, _ = batched.step_floor(moe, 16, 1000, 1000.0, {"bf16": 200.0})
        self.assertAlmostEqual(a["expert_share"], 0.125)
        self.assertGreater(b["memory_ms"], a["memory_ms"] * 4)   # 16 rows touch most of the experts
        self.assertEqual(batched.step_floor(None, 1, 10, 1000.0, {"bf16": 1.0}), (None, ["model weight headers"]))
        self.assertEqual(batched.step_floor(dense, 1, 10, 1000.0, {"fp8": 1.0})[1], ["bf16 GEMM rate"])

    DENSE = {"resident_bytes": 10e9, "expert_bytes": 0, "experts": 0, "experts_per_token": 0,
             "dense_flops": {"bf16": 2 * 5e9}, "expert_flops": {}, "kv_bytes_per_token": 100_000,
             "fixed_state_bytes": 0, "attention_flops_per_pair": 1000}

    def test_a_verify_pass_computes_every_column_and_reads_each_rows_kv_once(self):
        one, _ = batched.step_floor(self.DENSE, 4, 1000, 1000.0, {"bf16": 200.0})
        six, _ = batched.step_floor(self.DENSE, 4, 1000, 1000.0, {"bf16": 200.0}, columns=6)
        self.assertEqual(six["memory_ms"], one["memory_ms"])
        self.assertAlmostEqual(six["compute_ms"], 6 * one["compute_ms"])
        self.assertEqual((six["columns"], "columns" in one), (6, False))
        # Each column routes its own experts: 4 rows of 6 columns touch what 24 rows of one do.
        moe = {**self.DENSE, "resident_bytes": 2e9, "expert_bytes": 64e9, "experts": 64, "experts_per_token": 8,
               "expert_flops": {"bf16": 2 * 64e9 / 2}}
        wide, _ = batched.step_floor(moe, 4, 1000, 1000.0, {"bf16": 200.0}, columns=6)
        self.assertAlmostEqual(wide["expert_share"], batched.touched(64, 8, 24))

    def test_a_drafting_rounds_ceiling_counts_its_tokens_per_round_and_draft_steps(self):
        rates = {"bf16": 200.0}
        plain, _ = batched.drafted_floor(self.DENSE, 4, 1000, 1000.0, rates, width=0)
        step, _ = batched.step_floor(self.DENSE, 4, 1000, 1000.0, rates)
        self.assertEqual((plain["ceiling_tps"], plain["basis"]), (step["ceiling_tps"], "one token per row per step"))
        found, missing = batched.drafted_floor(self.DENSE, 4, 1000, 1000.0, rates, width=5, tokens_per_round=3.5,
                                               draft_bytes_per_step=1e9)
        verify, _ = batched.step_floor(self.DENSE, 4, 1000, 1000.0, rates, columns=6)
        self.assertEqual(missing, [])
        self.assertAlmostEqual(found["draft_ms"], 5 * 1e9 / 1e12 * 1000)
        self.assertAlmostEqual(found["round_ms"], verify["step_ms"] + found["draft_ms"])
        self.assertAlmostEqual(found["ceiling_tps"], 4 * 3.5 / found["round_ms"] * 1000)
        block, _ = batched.drafted_floor(self.DENSE, 4, 1000, 1000.0, rates, width=5, tokens_per_round=3.5,
                                         draft_bytes_per_step=1e9, drafts_per_pass=5)
        self.assertAlmostEqual(block["draft_ms"], 1e9 / 1e12 * 1000)   # a block drafter's one pass
        self.assertGreater(found["ceiling_tps"], step["ceiling_tps"])   # drafts lift the limit a speculating engine beats
        # Without what prices a drafting round, no ceiling: never the one-token one in its place.
        self.assertEqual(batched.drafted_floor(self.DENSE, 4, 1000, 1000.0, rates, width=None)[0], None)
        none, missing = batched.drafted_floor(self.DENSE, 4, 1000, 1000.0, rates, width=5)
        self.assertIsNone(none)
        self.assertEqual(len(missing), 2)

    def test_the_concurrency_goal_is_the_most_clients_against_their_drafted_ceiling(self):
        levels = {"1": {"aggregate_tps": 150.0, "ceiling": {"ceiling_tps": 72.0}},
                  "4": {"aggregate_tps": 250.0, "ceiling": {"ceiling_tps": 282.0},
                        "drafted_ceiling": {"ceiling_tps": 754.0, "basis": "the run's tokens per round"}}}
        found = {"status": "measured", "levels": levels}
        result = {"engine": {"speculative": True}, "concurrency": found}
        self.assertEqual(status.concurrency_goal(result), (4, 250.0, 754.0, "the run's tokens per round"))
        # An engine that does not draft takes the one-token ceiling, which is the same.
        plain = {"engine": {"speculative": False},
                 "concurrency": {"status": "measured", "levels": {"4": {**levels["4"], "drafted_ceiling": None}}}}
        self.assertEqual(status.concurrency_goal(plain)[2], 282.0)
        # A drafting engine measured before the drafted ceiling has no limit, never the one-token one it beats.
        old = {"engine": {"speculative": True},
               "concurrency": {"status": "measured", "levels": {"4": {"aggregate_tps": 250.0,
                                                                      "ceiling": {"ceiling_tps": 282.0}}}}}
        self.assertEqual(status.concurrency_goal(old)[2], None)
        # One client is no concurrency goal; neither is an unmeasured part.
        self.assertIsNone(status.concurrency_goal({"concurrency": {"status": "measured", "levels": {"1": levels["1"]}}}))
        self.assertIsNone(status.concurrency_goal({"concurrency": {"status": "unmeasured", "reason": "-"}}))

    def test_status_states_the_concurrency_goal_and_its_gap(self):
        found = run_levels_for_status()
        current = status.build(found, PROTOCOL)
        goal = next(g for g in current["goals"] if g["kpi"] == "concurrency")
        self.assertEqual((goal["score"], goal["limit"], goal["unit"]), (250.0, 754.0, "tok/s"))
        self.assertAlmostEqual(goal["fraction_of_limit"], 250 / 754)
        gap = next(g for g in current["gaps"] if g["kpi"] == "concurrency")
        self.assertEqual(gap["name"], status.CONCURRENCY_GAP)
        self.assertAlmostEqual(gap["projected_gain"], 754 / 250 - 1)
        self.assertNotIn("concurrency", [row["kpi"] for row in (current["stop_record_headroom"] or {"kpis": []})["kpis"]])
        text = status.render(current)
        self.assertIn("concurrency 250 -> 754 tok/s (+202%; 33% of its limit)", text)
        self.assertIn("33% of its 754 tok/s ceiling with its drafts counted", text)
        # Without a width the limit is unknown, and missing says what would price it.
        found["concurrency"]["levels"]["4"].update(drafted_ceiling=None, fraction_of_drafted=None,
                                                   drafted_missing=["draft_width from the adapter"])
        current = status.build(found, PROTOCOL)
        self.assertIsNone(next(g for g in current["goals"] if g["kpi"] == "concurrency")["limit"])
        self.assertIn("concurrency limit: draft_width from the adapter", current["missing"])

    def test_percentiles_and_reply_comparison(self):
        self.assertEqual(concurrency.percentile([5, 1, 3, 2, 4], .5), 3)
        self.assertEqual(concurrency.percentile([5, 1, 3, 2, 4], .95), 5)
        self.assertIsNone(concurrency.percentile([], .5))
        self.assertEqual(concurrency.same_reply([1, 2, 3], [1, 2, 3, 4], None), (True, None))
        self.assertEqual(concurrency.same_reply([1, 9, 3], [1, 2, 3, 4], None), (False, 1))
        # A shorter reply whose last word encoded into other tokens is the same text.
        strings = ["", "ab", "c", "abc", "x"]
        self.assertEqual(concurrency.same_reply([4, 3], [4, 1, 2, 4], strings), (True, None))


if __name__ == "__main__":
    unittest.main()
