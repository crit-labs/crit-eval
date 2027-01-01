"""crit eval run --url: an engine behind a fake OpenAI-compatible chat server."""
import array
import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("", "tests"): sys.path.insert(0, str(ROOT / _folder))
from crit_eval.run import adapters, chat, journal, prompt_reuse
from crit_eval.examples import score_call
from crit_eval.quality import fixed, prepare, reference
from crit_eval.limits import headroom
from crit_eval import cli
from crit_eval.reports import status
from crit_eval.reports.compare import compare
from test_eval import CharacterText, run_full  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
CHAT = [{"role": "user", "content": "Explain tides."}]
AGENT = [{"role": "user", "content": "Fix it."},
         {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
             "name": "read_file", "arguments": {"path": "a.py"}}}]},
         {"role": "tool", "content": "print(1)"}]
HELDOUT = [{"role": "user", "content": "Erkläre Ebbe und Flut."}]
# The retrieval's and the long-context curve's frames, one archive: their documents go where SENTINEL is.
RETRIEVAL = [{"role": "system", "content": "Find the facts."}, {"role": "user", "content": prepare.SENTINEL + "\n\nList them."}]
CURVE = [RETRIEVAL[0], {"role": "user", "content": prepare.SENTINEL + "\n\nList them, then summarize."}]
# Follow-up turns: each resends the conversation so far.
FOLLOWUP = [CHAT, CHAT + [{"role": "assistant", "content": "The Moon."}, {"role": "user", "content": "Why?"}]]
REPLY = "tides rise and fall " * 9
QUALITY = [{"role": "user", "content": "Why are there two tides?"}]
LONG_QUALITY = [{"role": "user", "content": "Background. " * 250 + "Why are there two tides?"}]
TOO_LONG = [{"role": "user", "content": "Background. " * 400 + "Why are there two tides?"}]
OTHERS = "abcdefghijklmnopq"  # the alternatives the fake server reports after each reply token
ANSWER = "The Moon pulls."    # every quality text's continuation


class Text(CharacterText):
    def render(self, messages, tools=None, **variables):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<a>"

    def encode_chat(self, messages, tools=None, **variables):
        return [ord(c) for c in self.render(messages, tools)]


def ids(messages, tools=None):
    return prepare.token_ids(Text(), Text().render(messages, tools))


def frame(messages):
    head, tail = prepare.document_frame(Text(), messages)
    return {"head_ids": head, "tail_ids": tail, "messages": prepare.api_messages(messages)}


def write_data(directory):
    protocol = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))
    speed = [("chat", CHAT, None), ("tool-call", AGENT, TOOLS)]
    prepared = {"protocol": protocol["protocol"], "suite_sha256": prepare.suite_identity(), "model": {"sha256": "model"},
                "stop_ids": [], "valid_vocab": 1 << 16,
                # The sampled suite's, the held-out prompts', the curve's and the concurrency levels' sampling.
                "sampling": {"temperature": 1.0}, "sampling_source": "protocol_default",
                "speed": [{"id": i, "kind": i, "prompt_ids": ids(m, t), "messages": prepare.api_messages(m), "tools": t,
                           "output_tokens": 12} for i, m, t in speed],
                "heldout": [{"id": "de", "language": "German", "kind": "prose", "prompt_ids": ids(HELDOUT),
                             "messages": HELDOUT, "output_tokens": 12}],
                "quality": [{"id": i, "set": s, "prompt_ids": ids(m), "messages": m,
                             "continuation_ids": prepare.token_ids(Text(), ANSWER)} for i, s, m in (
                    ("tides", "conversations", QUALITY), ("tides@3000", "long-3000", LONG_QUALITY),
                    ("tides@5000", "long-5000", TOO_LONG))],
                "retrieval": {**frame(RETRIEVAL), "filler_ids": prepare.token_ids(Text(), "Filler text. "),
                              "curve_tail_ids": frame(CURVE)["tail_ids"], "curve_messages": prepare.api_messages(CURVE),
                              "facts": [{"id": "start", "answer": "tides", "ids": prepare.token_ids(Text(), "\n\ntides\n\n")}],
                              "token_text": [chr(i) if chr(i).isascii() else None for i in range(256)]},
                "followup": [{"turn": t, "prompt_ids": ids(m), "messages": m,
                              "output_tokens": protocol["followup"]["output_tokens"]}
                             for t, m in enumerate(FOLLOWUP, 1)]}
    (directory / "prepared.json").write_text(json.dumps(prepared))


def write_store(directory, shift=0.0):
    """Reference scores of every prepared quality text: each token at -0.1 - shift with the letters after it, as the
    fake server scores and serves them (shift 0)."""
    prepared = json.loads((directory / "prepared.json").read_text())
    texts = fixed.texts(prepared)
    scores = {}
    for text_id, (tokens, _) in texts.items():
        rows = [[t] + [ord(o) for o in OTHERS if ord(o) != t][:15] for t in tokens[1:]]
        scores[text_id] = ([-0.1 - shift] * len(rows), rows, [[-0.1 - shift] + [-3.0 - i for i in range(15)] for _ in rows])
    fixed.write(directory, {"model_sha256": prepared["model"]["sha256"], "reference": reference.REFERENCE_VERSION,
                            **fixed.identity(texts, 16, prepared["valid_vocab"])}, scores)


class FakeChat(BaseHTTPRequestHandler):
    """Greedy chat: the reply is REPLY's first max_tokens characters, one per chunk; with tools, some reasoning and
    one tool call that ends the reply early, as a chat server does."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.headers.append(dict(self.headers))
        if self.path == "/health":   # crit serve's, at the root beside /v1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "engine": {"engine_loads": 1,
                                                                     "device_free_bytes": 3 << 30}}).encode())
            return
        if self.path != "/v1/models":
            return self.send_error(404)
        self.send_response(200)
        self.end_headers()
        cards = [{"id": m, **self.server.card} for m in self.server.models]
        self.wfile.write(json.dumps({"object": "list", "data": cards}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/crit/score" and not body:   # Eval asks whether the server has the call
            return self.send_error(400 if self.server.scores else 404)
        if body.get("max_tokens") == 1:   # Eval asks whether the server reuses prompts (crit_eval.run.prompt_reuse)
            self.server.probes.append(body)
            return self.probed(body["messages"][0]["content"])
        self.server.requests.append(body)
        if self.path == "/v1/crit/score":
            return self.score(body)
        if body.get("logprobs") and self.server.refuse_logprobs:   # llama-server: not with tools and stream
            data = json.dumps({"error": {"code": 400, "message": "logprobs is not supported with tools + stream"}})
            self.send_response(400)
            self.end_headers()
            return self.wfile.write(data.encode())
        if body.get("logprobs") and not (body.get("stream") and self.server.stream_logprobs):
            return self.reply(body)
        if body.get("tools"):
            deltas = [{"reasoning_content": "look"}, {"tool_calls": [{"index": 0, "function": {"name": "read_file"}}]},
                      {"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "a.py"}'}}]}]
            finish, used = "tool_calls", 9
        else:
            reply = REPLY[:body["max_tokens"]]
            deltas = [{"content": reply}] if self.server.one_piece else [{"content": c} for c in reply]
            finish, used = "length", len(reply)
        # A server streaming log-probabilities (server.stream_logprobs): each character's entry rides its delta.
        entries = self.entries(body)[0] if body.get("logprobs") else None
        # A reply with log-probabilities counts the prompt the server rendered (the honesty check scores after it).
        rendered = (len(ids(body["messages"])) + self.server.logprobs.get("prompt_offset", 0)
                    if body.get("logprobs") or self.server.real_usage else 1000 + len(body["messages"]))
        usage = {"prompt_tokens": rendered, "completion_tokens": used, **self.server.usage}
        # A plain request (crit's decode extension) decodes one token per target pass.
        telemetry = {"tokens_per_round": 1.0} if (body.get("crit") or {}).get("decode") == "plain" else self.server.telemetry
        events = ([{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}]
                  + [{"choices": [{"index": 0, "delta": d, "finish_reason": None,
                                   **({"logprobs": {"content": [entries[i]]}} if entries else {})}]}
                     for i, d in enumerate(deltas)]
                  + [{"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
                  + ([{"choices": [], "usage": usage, **({"crit_telemetry": telemetry} if telemetry else {})}]
                     if body["stream_options"]["include_usage"] and self.server.streams_usage else []))
        if self.server.stream_error:
            events = events[:1] + [{"error": {"message": self.server.stream_error, "type": "server_error"}}]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


    def probed(self, prompt):
        """One token, after server.prefill_seconds unless the server keeps prompts (server.reuses) and has this one."""
        kept, self.server.kept = prompt in self.server.kept, self.server.kept | {prompt}
        if not (kept and self.server.reuses):
            time.sleep(self.server.prefill_seconds)
        self.send_response(200)
        self.end_headers()
        usage = {"prompt_tokens": len(prompt), "completion_tokens": 1, **self.server.usage}
        for event in ({"choices": [{"index": 0, "delta": {"content": "t"}, "finish_reason": "length"}]},
                      {"choices": [], "usage": usage}):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def score(self, body):
        """chat-score-v1: every token at -0.1 with the letters after it, as the quality replies report them; with
        server.score_offset, the scores move off what the server serves."""
        if not self.server.scores:
            return self.send_error(404)

        def row(token):
            others = [[ord(o), -3.0 - i] for i, o in enumerate(o for o in OTHERS if ord(o) != token)]
            return [token, -0.1 + self.server.score_offset, ([[token, -0.1 + self.server.score_offset]] + others)
                    [:body["top_logprobs"]]]
        self.server.scored.append(body)
        if "format" in body and self.server.packed is False:
            # An earlier crit serve refuses the field it does not know.
            data = json.dumps({"error": {"message": "Unknown score parameter format", "param": "format"}}).encode()
            self.send_response(400)
            self.end_headers()
            return self.wfile.write(data)
        prompt = body["prompt_ids"][1:] if body.get("prompt_rows", True) else []
        value = {"object": "crit.score", "prompt": [row(t) for t in prompt],
                 "continuation": [row(t) for t in body["continuation_ids"]]}
        if body.get("format") == "packed" and self.server.packed:
            def packed(rows):   # crit serve's packed format (crit_api.server.packed_rows)
                encoded = lambda kind, values: base64.b64encode(array.array(kind, values).tobytes()).decode()  # noqa: E731
                return {"count": len(rows), "alternatives": body["top_logprobs"],
                        "tokens": encoded("i", [r[0] for r in rows]), "logprobs": encoded("f", [r[1] for r in rows]),
                        "top_tokens": encoded("i", [a[0] for r in rows for a in r[2]]),
                        "top_logprobs": encoded("f", [a[1] for r in rows for a in r[2]])}
            value = {"object": "crit.score", "format": "packed", "prompt": packed(value["prompt"]),
                     "continuation": packed(value["continuation"])}
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def entries(self, body):
        """(logprobs entries, finish reason) of a reply: REPLY's first max_tokens characters, each with its bytes, its
        log-probability and top_logprobs alternatives (itself, then letters), as server.logprobs shapes them."""
        shape = self.server.logprobs

        def entry(token, logprob):
            return {"token": token, "logprob": logprob, "bytes": None if shape.get("no_bytes") else list(token.encode())}
        content = []
        for c in REPLY[:body["max_tokens"]]:
            others = [entry(o, -3.0 - i) for i, o in enumerate(o for o in OTHERS if o != c)]
            content.append({**entry(c, -0.1), "top_logprobs": ([entry(c, -0.1)] + others)[:shape.get("top", body["top_logprobs"])]})
        finish = "length"
        if shape.get("end_token"):
            content[-1:] = [{"token": "", "logprob": -0.01, "bytes": [], "top_logprobs": []}]
            finish = "stop"
        if shape.get("partial"):
            content[0] = {**content[0], "token": "\ufffd", "bytes": list("\ufffd".encode())}
        return content, finish

    def reply(self, body):
        """An unstreamed quality reply with its log-probabilities (entries)."""
        shape = self.server.logprobs
        content, finish = self.entries(body)
        choice = {"index": 0, "message": {"role": "assistant", "content": REPLY[:body["max_tokens"]]}, "finish_reason": finish,
                  "logprobs": None if shape.get("none") else {"content": content}}
        usage = {"prompt_tokens": len(ids(body["messages"])) + shape.get("prompt_offset", 0),
                 "completion_tokens": len(content), **self.server.usage}
        data = json.dumps({"choices": [choice], "usage": usage,
                           **({"crit_telemetry": self.server.telemetry} if self.server.telemetry else {})}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


class ChatServerTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeChat)
        self.server.requests, self.server.headers, self.server.models = [], [], ["fake"]
        self.server.usage, self.server.streams_usage, self.server.logprobs = {}, True, {}
        self.server.stream_logprobs = False   # answer log-probability requests unstreamed unless a test streams them
        self.server.refuse_logprobs = False   # True: answer every request for log-probabilities with a 400
        self.server.one_piece, self.server.stream_error, self.server.telemetry = False, None, None
        self.server.real_usage = False   # True: every reply counts the prompt the server rendered
        self.server.scores, self.server.score_offset, self.server.scored = True, 0.0, []
        self.server.probes, self.server.kept, self.server.reuses, self.server.prefill_seconds = [], frozenset(), False, 0.0
        self.server.card = {}  # what crit serve adds to a model's card (supported_sampling_parameters, engine_facts)
        self.server.packed = None  # True: scores in the packed format; False: an earlier crit serve refusing it
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        # Text's ids are characters; a character's id is its UTF-8 bytes' (U+FFFD is no token, as in ids_by_bytes).
        by_bytes = {chr(i).encode(): i for i in range(1, 0xD800) if i != 0xFFFD}
        for patcher in (patch.object(chat, "load_text", lambda model, chat_template=None: Text()),
                        patch.object(chat, "ids_by_bytes", lambda tokenizer: by_bytes)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.data = Path(tempfile.mkdtemp())
        write_data(self.data)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def run_eval(self, parts, repetitions=2, **options):
        return run_full(None, "unused-model", self.data, self.data / "result.json", parts=parts, warmups=0,
                          repetitions=repetitions, log=lambda message: None, context_tokens=4096, url=self.url + "/",
                          **options)

    def engine(self, served_model=None, context_tokens=4096):
        prepared = json.loads((self.data / "prepared.json").read_text())
        return adapters.open_engine(chat.Server(self.url, prepared, served_model), "unused-model", {}, True, context_tokens)

    def test_speed_held_out_and_history_prompts_go_as_their_frozen_messages(self):
        result = self.run_eval(("speed", "heldout", "history"))
        self.assertEqual((result["engine"]["name"], result["engine"]["max_context"], result["server"]),
                         ("fake", 4096, self.url + "/"))
        chat_case, tool = result["speed"]["cases"]["chat"], result["speed"]["cases"]["tool-call"]
        self.assertTrue(chat_case["repeatable"] and tool["repeatable"])
        self.assertEqual(chat_case["tokens"], prepare.token_ids(Text(), REPLY[:12]))
        sample = chat_case["samples"][0]
        self.assertEqual((sample["output_tokens"], sample["served"]["prompt_tokens"]), (12, 1001))
        self.assertIsNotNone(sample["decode_tps"])
        # The tool call ends the reply early: measured on the 9 tokens the server counted.
        self.assertEqual(tool["samples"][0]["output_tokens"], 9)
        self.assertEqual(tool["samples"][0]["served"]["finish_reason"], "tool_calls")
        self.assertEqual(tool["tokens"], prepare.token_ids(Text(), 'lookread_file{"path": "a.py"}'))
        # The call the server parsed is judged as streamed (protocol speed.tool_calls).
        self.assertEqual(tool["samples"][0]["tool_calls"], [{"name": "read_file", "arguments": '{"path": "a.py"}'}])
        # The fixture's template renders no <tool_call> format: the count is unmeasured, never a guess.
        self.assertEqual(tool["tool_calls"]["status"], "unmeasured")
        self.assertEqual(result["heldout"]["prompts"]["de"]["status"], "measured")
        self.assertTrue(result["history"]["passed"])
        sent = self.server.requests
        # Greedy requests for the speed suite and the history, sampled ones for the sampled suite and the held-out
        # prompts (decode speed is sampled decode).
        self.assertEqual({(r["model"], r["temperature"], r["max_tokens"], r["stream"]) for r in sent},
                         {("fake", 0, 12, True), ("fake", 1.0, 12, True)})
        held = [r for r in sent if r["messages"][-1]["content"] == HELDOUT[-1]["content"]]
        self.assertEqual({(r["temperature"], r.get("seed")) for r in held}, {(1.0, 1)})
        # Every request names the penalties neutral, so no served default changes them.
        self.assertEqual({(r["presence_penalty"], r["frequency_penalty"], r["repetition_penalty"]) for r in sent},
                         {(0.0, 0.0, 1.0)})
        agent = next(r for r in sent if r.get("tools"))
        self.assertEqual(agent["tools"], TOOLS)
        call, answer = agent["messages"][1]["tool_calls"][0], agent["messages"][2]
        self.assertEqual((call["function"]["arguments"], answer["tool_call_id"]), ('{"path": "a.py"}', call["id"]))

    def test_the_load_count_and_free_memory_are_read_from_the_servers_root_health(self):
        # crit serve answers /health beside /v1, not under it: with the API URL ending in /v1 both readings were None.
        from crit_eval.run import host, tracks
        engine, _ = self.engine()
        self.assertEqual(tracks.engine_loads(engine), 1)
        self.assertEqual(engine.device_free_bytes(), 3 << 30)
        row = host.with_engine_reading({"index": 0, "free_bytes": 5 << 30, "used_bytes": 1, "total_bytes": 8 << 30}, engine)
        self.assertEqual(row["free_bytes"], 3 << 30)

    def test_tokens_per_round_come_from_crit_serves_telemetry(self):
        self.server.telemetry = {"tokens_per_round": 3.0}
        result = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed",),
                            warmups=0, repetitions=1, log=lambda line: None, context_tokens=4096, url=self.url)
        sample = result["speed"]["cases"]["chat"]["samples"][0]
        self.assertEqual((sample["rounds"], sample["tokens_per_round"]), (4, 3.0))

    def test_the_time_to_first_token_splits_into_the_engines_own_and_the_rest(self):
        # crit serve's telemetry names the engine's prefill and its own time to the first token.
        self.server.telemetry = {"tokens_per_round": 3.0, "prefill_ms": 0.5, "ttft_ms": 0.75}
        result = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed",),
                            warmups=0, repetitions=1, log=lambda line: None, context_tokens=4096, url=self.url)
        sample = result["speed"]["cases"]["chat"]["samples"][0]
        self.assertEqual((sample["prefill_ms"], sample["first_token_ms"]), (0.5, 0.75))
        parts = headroom.ttft_parts(result["speed"]["cases"]["chat"])
        self.assertEqual((parts["engine_prefill_ms"], parts["engine_first_token_ms"]), (0.5, 0.75))
        self.assertAlmostEqual(parts["outside_engine_ms"], max(0.0, result["speed"]["cases"]["chat"]["ttft_ms"] - 0.75))

    def test_sampled_requests_carry_the_models_sampling_and_a_seed_per_repetition(self):
        path = self.data / "prepared.json"
        prepared = json.loads(path.read_text())
        prepared["sampling"] = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
        path.write_text(json.dumps(prepared))
        result = self.run_eval(("speed",))
        self.assertEqual(result["sampled_speed"]["status"], "measured")
        self.assertIsNotNone(result["sampled_speed"]["cases"]["chat"]["decode_tps"])
        sampled = [r for r in self.server.requests if r["temperature"] and not r.get("logprobs")]
        self.assertEqual({(r["temperature"], r["top_p"], r["top_k"]) for r in sampled}, {(1.0, 0.95, 20)})
        self.assertEqual({r["seed"] for r in sampled}, {1, 2})   # --repetitions 2: the first two seeds
        # A server that lists no fields gets every one, the filters the model leaves unset and the penalties neutral.
        self.assertEqual({(r["min_p"], r["presence_penalty"], r["frequency_penalty"], r["repetition_penalty"])
                          for r in sampled}, {(0.0, 0.0, 0.0, 1.0)})
        # This fake server answers log-probability requests only unstreamed: the check is unsupported, not a crash.
        self.assertEqual(result["sampling_check"]["status"], "unsupported")

    def test_sampled_requests_send_the_fields_crit_serve_lists_and_need_the_models_own(self):
        path = self.data / "prepared.json"
        prepared = json.loads(path.read_text())
        prepared["sampling"] = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
        path.write_text(json.dumps(prepared))
        # A package applying the model's fields but no penalties: neutral penalties are left out.
        self.server.card = {"supported_sampling_parameters": ["seed", "temperature", "top_k", "top_p"]}
        result = self.run_eval(("speed",))
        self.assertEqual(result["sampled_speed"]["status"], "measured")
        sampled = [r for r in self.server.requests if r["temperature"]]
        self.assertTrue(sampled)
        self.assertEqual({tuple(sorted(set(r) & set(prepare.NEUTRAL_SAMPLING))) for r in sampled}, {("top_k", "top_p")})
        # One that cannot apply the model's top_k has no sampled decode, and Eval sends it no sampled request.
        self.server.requests.clear()
        self.server.card = {"supported_sampling_parameters": ["seed", "temperature", "top_p"]}
        result = self.run_eval(("speed",))
        self.assertEqual(result["sampled_speed"], {"status": "unsupported",
                                                   "reason": "the engine does not apply the sampling's top_k"})
        self.assertFalse([r for r in self.server.requests if r["temperature"]])

    def test_a_server_on_another_template_fails_at_its_first_request_when_quality_runs(self):
        # The fake server counts 1000 prompt tokens more than the prepared ids: quality's honesty check would fail.
        with self.assertRaisesRegex(RuntimeError, "rendered the prompt as 100[0-9] tokens where the model's chat template"):
            self.run_eval(("history", "speed", "quality"))
        self.assertEqual(len(self.server.requests), 1)   # nothing after the first request
        self.assertFalse([r for r in self.server.requests if "prompt_ids" in r])
        # Without quality a server's own template is measured as it renders.
        self.assertEqual(self.run_eval(("history",))["history"]["passed"], True)

    def test_a_server_that_takes_a_requests_template_gets_the_one_prepare_rendered_with(self):
        # crit serve (chat-request-template-v1) renders each request with the template sent with it, whatever its own:
        # the one prepare selected for the prompt's tools.
        self.server.card = {"capabilities": ["chat-request-template-v1"]}
        templates = SimpleNamespace(select=lambda name=None, tools=None: SimpleNamespace(
            source="TOOL_USE" if tools else "DEFAULT"))
        with patch.object(Text, "templates", templates, create=True):
            self.run_eval(("speed", "history"))
        sent = [r for r in self.server.requests if "messages" in r]
        self.assertEqual({(bool(r.get("tools")), r.get("chat_template")) for r in sent},
                         {(False, "DEFAULT"), (True, "TOOL_USE")})
        # Another server renders with its own and gets none.
        self.server.requests.clear()
        self.server.card = {}
        self.run_eval(("history",))
        self.assertFalse([r for r in self.server.requests if "chat_template" in r])

    def test_a_served_engines_facts_give_its_speculative_match_and_its_pass_floor(self):
        self.server.card = {"capabilities": ["chat-plain-v1"],
                            "engine_facts": {"speculative": True, "plain": True, "draft_width": 3, "bytes_per_pass": 2e9}}
        self.server.telemetry = {"tokens_per_round": 3.0, "accepted": [2, 2, 2, 2]}
        result = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed", "speculative_match"),
                            warmups=0, repetitions=1, log=lambda line: None, context_tokens=4096, url=self.url,
                            speculative_match="required", bandwidth_gbs=1000.0)
        self.assertEqual((result["engine"]["speculative"], result["engine"]["draft_width"]), (True, 3))
        exact = result["speculative_match"]
        self.assertEqual((exact["engine"], exact["identical"]), ("shared", True))
        plain = [r for r in self.server.requests if r.get("crit")]
        self.assertTrue(plain and all(r["crit"] == {"decode": "plain"} for r in plain))
        sample = result["speed"]["cases"]["chat"]["samples"][0]
        self.assertEqual((sample["accepted"], sample["rounds"]), ([2, 2, 2, 2], 4))
        room = result["headroom"]
        self.assertEqual((room["bytes_per_pass_source"], room["pass_floor_ms"]), ("engine", 2.0))
        gates = {g["name"]: g["state"] for g in result["status"]["gates"]}
        self.assertEqual(gates["speculative_match"], "pass")

    def test_greedy_requests_send_the_neutral_penalties_the_server_applies(self):
        self.server.card = {"supported_sampling_parameters": ["presence_penalty", "seed", "temperature"]}
        self.run_eval(("speed",))
        greedy = [r for r in self.server.requests if r["temperature"] == 0]
        self.assertTrue(greedy)
        # The penalty it applies goes neutral; the ones it lists no support for stay out, so it refuses nothing.
        self.assertEqual({(r["presence_penalty"], "frequency_penalty" in r, "repetition_penalty" in r) for r in greedy},
                         {(0.0, False, False)})

    def test_a_server_that_drafts_without_engine_facts_counts_as_speculative(self):
        self.server.telemetry = {"tokens_per_round": 3.0}   # more than one token per target pass, and no facts
        logged = []
        result = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed", "speculative_match"),
                            warmups=0, repetitions=1, log=logged.append, context_tokens=4096, url=self.url,
                            speculative_match="required")
        self.assertEqual((result["engine"]["speculative"], result["engine"]["speculative_source"]), (True, "telemetry"))
        self.assertEqual(result["speculative_match"]["status"], "unmeasured")
        self.assertIn("engine: speculative (its telemetry reports more than one token per target pass)", logged)
        gates = {g["name"]: g["state"] for g in result["status"]["gates"]}
        self.assertEqual(gates["speculative_match"], "unmeasured")
        self.server.telemetry = {"tokens_per_round": 1.0}   # one token per pass: a plain engine
        plain = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed", "speculative_match"),
                           warmups=0, repetitions=1, log=lambda line: None, context_tokens=4096, url=self.url)
        self.assertFalse(plain["engine"]["speculative"])
        self.assertNotIn("speculative_match", plain)
        # What crit serve reports for a plain engine: its n output tokens over n - 1 rounds (the first token comes
        # from the prefill), n / (n - 1) tokens per round, above 1 without any draft.
        self.server.telemetry = {"tokens_per_round": 12 / 11}
        served = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed", "speculative_match"),
                            warmups=0, repetitions=1, log=lambda line: None, context_tokens=4096, url=self.url,
                            speculative_match="required")
        sample = served["speed"]["cases"]["chat"]["samples"][0]
        self.assertEqual((sample["output_tokens"], sample["rounds"]), (12, 11))
        self.assertFalse(served["engine"]["speculative"])
        self.assertNotIn("speculative_match", served)
        self.assertNotIn("speculative_match", {g["name"] for g in served["status"]["gates"]})

    def test_a_served_speculative_engine_without_plain_decoding_has_its_speculative_match_unmeasured(self):
        self.server.card = {"engine_facts": {"speculative": True, "plain": True}}   # the package declares no plain
        result = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed", "speculative_match"),
                            warmups=0, repetitions=1, log=lambda line: None, context_tokens=4096, url=self.url,
                            speculative_match="required")
        self.assertEqual(result["speculative_match"]["status"], "unmeasured")
        self.assertFalse([r for r in self.server.requests if r.get("crit")])
        gate = next(g for g in result["status"]["gates"] if g["name"] == "speculative_match")
        self.assertEqual(gate, {"name": "speculative_match", "state": "unmeasured",
                                "detail": "the served package declares no plain decoding (chat-plain-v1)"})

    def test_a_model_that_writes_canvases_is_measured_by_its_passes(self):
        # Every reply is one canvas of 3 passes, its text in one piece: decode from the engine's prefill on, no draft,
        # no sampling check, and in place of the honesty check whether each canvas settled.
        rule = {"length": 256, "max_denoising_steps": 5, "t_min": 0.4, "t_max": 0.8, "stability_threshold": 1,
                "confidence_threshold": 0.005}
        prepared = json.loads((self.data / "prepared.json").read_text())
        (self.data / "prepared.json").write_text(json.dumps({**prepared, "canvases": rule}))
        write_store(self.data)
        self.assertIsNone(fixed.load(self.data, reference.scores_identity({**prepared, "canvases": rule}, 16)))
        index = json.loads((self.data / fixed.STORE / "index.json").read_text())
        index["identity"]["canvas"] = reference.canvas_identity(256)
        (self.data / fixed.STORE / "index.json").write_text(json.dumps(index))
        self.server.one_piece = self.server.real_usage = True
        self.server.telemetry = {"tokens_per_round": 4.0, "prefill_ms": 0.0, "passes": [3]}
        result = self.run_eval(("speed", "quality", "speculative_match"), speculative_match="required")
        sample = result["speed"]["cases"]["chat"]["samples"][0]
        self.assertEqual((sample["rounds"], sample["passes"], sample["tokens_per_round"]), (3, [3], 4.0))
        self.assertGreater(sample["decode_tps"], 0)
        self.assertFalse(result["engine"]["speculative"])
        self.assertEqual(result["sampling_check"]["status"], "not applicable")
        honesty = result["quality"]["honesty"]
        self.assertEqual((honesty["passed"], honesty["canvases"], honesty["passes_per_canvas"]), (False, rule, 3))
        self.assertEqual([c["settled"] for c in honesty["replies"][0]["canvases"]], [False])
        self.assertIn("canvas 1 gave its tokens after 3 of at most 5 passes", honesty["failures"][0])
        self.assertNotIn("sampling", {g["name"] for g in result["status"]["gates"]})

    def test_a_reply_streamed_in_one_piece_has_no_decode_speed(self):
        self.server.one_piece = True
        logged = []
        result = run_full(None, "unused-model", self.data, self.data / "result.json", parts=("speed", "heldout"),
                            warmups=0, repetitions=2, log=logged.append, context_tokens=4096, url=self.url)
        self.assertIsNone(result["speed"]["cases"]["chat"]["decode_tps"])
        self.assertTrue(any(line.startswith("speed chat: decode unmeasured") for line in logged), logged)
        self.assertTrue(any(line.startswith("held-out de (German): decode unmeasured") for line in logged), logged)

    def test_long_context_and_retrieval_prompts_go_as_their_frames_messages(self):
        result = self.run_eval(("speed", "context"), repetitions=1)
        point = result["context"]["points"]["4096"]
        self.assertEqual(point["status"], "measured")
        self.assertEqual(point["samples"][0]["output_tokens"], len(REPLY))  # the reply ends before 256 tokens
        self.assertEqual(result["context"]["retrieval"]["points"]["4096"]["found"], {"start": True})
        self.assertEqual(result["context"]["lower"]["reason"], "a served engine cannot be opened at a lower context")
        # The curve's point asks for the facts and a summary of the archive that holds them, and the retrieval
        # verdict comes from that one request.
        # Then one sampled request on the same prompt times the point's decode.
        curve, drawn = [r for r in self.server.requests if r["messages"][-1]["content"].endswith("then summarize.")]
        self.assertEqual((curve["temperature"], drawn["temperature"], drawn["seed"]), (0, 1.0, 1))
        self.assertEqual(drawn["messages"], curve["messages"])
        self.assertEqual(point["greedy"]["comparison_only"], "greedy decode: comparison only, never a speed")
        self.assertIsNotNone(point["sampled_sample"]["decode_tps"])
        self.assertIn("\n\ntides\n\n", curve["messages"][-1]["content"])
        self.assertTrue(curve["messages"][-1]["content"].startswith("Filler text. Filler"))
        self.assertEqual(len(ids(curve["messages"])), 4096 - 256)

    def test_follow_up_turns_may_be_served_from_a_prompt_cache(self):
        self.server.usage = {"prompt_tokens_details": {"cached_tokens": 900}}
        result = self.run_eval(("followup",))
        followup = result["followup"]
        self.assertEqual([t["cached_tokens"] for t in followup["turns"]], [900, 900])
        self.assertEqual(self.server.requests[0]["messages"], CHAT)
        self.assertTrue(followup["again"]["passed"])
        gate = next(g for g in result["status"]["gates"] if g["name"] == "prompt_cache")
        self.assertEqual(gate["state"], "pass")

    def test_a_server_with_a_prompt_cache_to_turn_off_prefills_every_request_but_the_follow_up_turns(self):
        self.server.card = {"capabilities": ["chat-prompt-cache-v1"]}
        result = self.run_eval(("history", "speed", "followup"))
        self.assertEqual(result["followup"]["status"], "measured")
        fresh = [r for r in self.server.requests if (r.get("crit") or {}).get("prompt_cache") is False]
        allowed = [r for r in self.server.requests if "messages" in r and "crit" not in r]
        # The timed and history requests carry crit.prompt_cache false; the follow-up turns, judged on their text and
        # timed as a conversation's turns are served, carry none.
        self.assertTrue(fresh and allowed)
        self.assertEqual(len(allowed), 2 * len(result["followup"]["turns"]))   # both passes of the turns
        self.assertEqual(len(fresh) + len(allowed), len([r for r in self.server.requests if "messages" in r]))
        # A server that declares no such switch gets no crit object, as before.
        self.server.card, self.server.requests[:] = {}, []
        self.run_eval(("history",))
        self.assertFalse([r for r in self.server.requests if "crit" in r])

    def test_a_server_must_stream_usage_and_prefill_every_request(self):
        engine, _ = self.engine()
        prompt = json.loads((self.data / "prepared.json").read_text())["speed"][0]["prompt_ids"]
        self.server.streams_usage = False
        with self.assertRaisesRegex(RuntimeError, "include_usage"):
            engine.generate(prompt, 4, lambda tokens: None)
        self.server.streams_usage, self.server.usage = True, {"prompt_tokens_details": {"cached_tokens": 900}}
        with self.assertRaisesRegex(RuntimeError, "prompt cache"):
            engine.generate(prompt, 4, lambda tokens: None)

    def test_an_error_the_server_streams_is_reported_as_its_own(self):
        engine, _ = self.engine()
        prompt = json.loads((self.data / "prepared.json").read_text())["speed"][0]["prompt_ids"]
        self.server.stream_error = "Conversation exceeds the limit"
        with self.assertRaisesRegex(RuntimeError, "streamed an error: Conversation exceeds the limit"):
            engine.generate(prompt, 4, lambda tokens: None)

    def test_a_request_for_log_probabilities_the_server_refuses_raises_what_callers_can_go_without(self):
        engine, _ = self.engine()
        prompt = json.loads((self.data / "prepared.json").read_text())["speed"][0]["prompt_ids"]
        self.server.refuse_logprobs = True
        with self.assertRaisesRegex(RuntimeError, "refused log-probabilities: .*logprobs is not supported"):
            engine.generate_sampled(prompt, 4, lambda tokens: None, {"temperature": 1.0, "seed": 1}, logprobs=4)

    def test_a_prompt_the_data_does_not_send_fails_the_request(self):
        engine, _ = self.engine()
        with self.assertRaises(RuntimeError):
            engine.generate([1, 2, 3], 4, lambda tokens: None)

    def test_the_server_key_comes_from_the_environment_and_stays_out_of_the_result(self):
        with patch.dict(os.environ, {"CRIT_SERVER_KEY": "secret"}):
            _, info = self.engine()
        self.assertEqual(self.server.headers[-1].get("Authorization"), "Bearer secret")
        self.assertNotIn("secret", json.dumps(info))

    def test_the_run_names_the_model_and_its_context(self):
        with self.assertRaisesRegex(SystemExit, "--context"):
            self.engine(context_tokens=None)
        self.server.models = ["a", "b"]
        with self.assertRaisesRegex(SystemExit, "--served-model"):
            self.engine()
        with self.assertRaisesRegex(SystemExit, "does not list c"):
            self.engine("c")
        self.assertEqual(self.engine("b")[1]["name"], "b")

    def prompt(self, prompt_id):
        prepared = json.loads((self.data / "prepared.json").read_text())
        return next(p["prompt_ids"] for p in prepared["quality"] if p["id"] == prompt_id)

    def store(self, shift=0.0):
        write_store(self.data, shift)

    def test_the_curves_first_reply_is_the_honesty_checks_long_reply(self):
        # protocol quality.honesty long_reply: the curve's first request asks for log-probabilities, and its reply is
        # scored once and judged with the conversations' replies; without quality, the curve asks for none.
        self.store()
        self.server.stream_logprobs = True
        result = self.run_eval(("quality", "context"), repetitions=1)
        curve = [r for r in self.server.requests if r.get("messages") and r["messages"][-1]["content"].endswith("then summarize.")]
        # The greedy request asks for them; the sampled one that times the point's decode does not.
        self.assertEqual([(r.get("logprobs"), r.get("top_logprobs")) for r in curve], [(True, 16), (None, None)])
        honesty = result["quality"]["honesty"]
        self.assertEqual([r["id"] for r in honesty["replies"]], ["tides", "curve@4096"])
        self.assertEqual((honesty["passed"], result["quality"]["passed"]), (True, True))
        rescored = [body for body in self.server.scored if body["prompt_rows"] is False]
        self.assertEqual([len(body["continuation_ids"]) for body in rescored], [len(REPLY), len(REPLY)])
        self.assertEqual(rescored[1]["prompt_ids"], ids(curve[0]["messages"]))
        self.assertEqual(result["context"]["retrieval"]["points"]["4096"]["found"], {"start": True})
        self.server.requests.clear()
        self.run_eval(("speed", "context"), repetitions=1)
        curve = [r for r in self.server.requests if r.get("messages") and r["messages"][-1]["content"].endswith("then summarize.")]
        self.assertEqual([r.get("logprobs") for r in curve], [None, None])   # the greedy request and the sampled one

    def test_a_long_reply_is_scored_after_the_prompt_the_server_rendered(self):
        # A frame's prompt goes to the server as decoded text, which its template may tokenize to other ids (a merge
        # across the document's cut): the reply is scored after the model's template applied to the sent messages.
        engine, _ = self.engine()
        prompt = [7, 8, 9, 10]
        shorter = [7, 99]

        class Merging(Text):
            def encode_chat(self, messages, tools=None, **variables):
                return list(shorter)
        engine.text = Merging()
        self.assertEqual(engine.served_ids(prompt, CURVE, None, {"prompt_tokens": 2}), shorter)
        self.assertEqual(engine.served_ids(prompt, CURVE, None, {"prompt_tokens": 4}), prompt)
        with self.assertRaisesRegex(RuntimeError, "rendered the prompt as 3 tokens"):
            engine.served_ids(prompt, CURVE, None, {"prompt_tokens": 3})
        frozen = json.loads((self.data / "prepared.json").read_text())["speed"][0]["prompt_ids"]
        self.assertEqual(engine.served_ids(frozen, CHAT, None, {"prompt_tokens": 1}), frozen)

    def precheck(self, **options):
        from crit_eval.run import precheck
        with patch.object(precheck.host, "device_memory", lambda: {"free_bytes": 3 << 30}):
            return {item["name"]: item for item in precheck.run_precheck(
                None, "unused-model", self.data, 4096, url=self.url + "/", log=lambda message: None,
                vram_headroom_bytes=1 << 30, **options)}

    def test_the_precheck_asks_the_gates_that_fail_whole_rounds(self):
        self.server.stream_logprobs = self.server.real_usage = True
        items = self.precheck()
        self.assertEqual(sorted(items), ["precheck_device_memory", "precheck_history", "precheck_honesty",
                                         "precheck_long_honesty", "precheck_quality"])   # no reopen: no lower context
        self.assertEqual(items.pop("precheck_quality")["state"], "unverified")   # the data holds no reference scores
        self.assertEqual({name: item["state"] for name, item in items.items()},
                         {name: "passed" for name in items})
        self.assertEqual(items["precheck_long_honesty"]["context"], 4096)
        # Scores moved off what the server serves fail both honesty items before any Eval round would.
        self.server.score_offset = 0.5
        items = self.precheck()
        self.assertEqual((items["precheck_honesty"]["state"], items["precheck_long_honesty"]["state"]),
                         ("failed", "failed"))
        with patch.object(chat.ChatEngine, "generate", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.precheck()

    def test_the_precheck_judges_every_quality_text_by_the_runs_drift_budget(self):
        # A staged round scores the long sets only from stage 2 on: the pre-check judges them all in minutes.
        self.server.stream_logprobs = self.server.real_usage = True
        self.store()
        item = self.precheck()["precheck_quality"]
        self.assertEqual(item["state"], "passed", item)
        self.assertEqual(item["budget_used"], 0.0)
        self.assertIn("skipped long-5000", item["detail"])   # past the engine's 4,096 tokens
        scored = [body for body in self.server.scored if body.get("prompt_rows", True)]
        self.assertEqual(len(scored), 2)   # conversations and long-3000, every position
        # Scores off the reference's fail it, and a run's own tighter budget fails what the mode's passes.
        self.store(shift=0.5)
        item = self.precheck()["precheck_quality"]
        self.assertEqual(item["state"], "failed", item)
        self.assertIn("kld", item["detail"].lower())
        self.store(shift=0.01)
        self.assertEqual(self.precheck()["precheck_quality"]["state"], "passed")
        tight = self.precheck(quality_budget={"kld_mean_max": 1e-9, "kld_p99_max": 1e-9})["precheck_quality"]
        self.assertEqual(tight["state"], "failed", tight)
        self.assertNotIn("precheck_quality", self.precheck(drift=False))

    def test_the_precheck_shows_the_16_bit_baseline_beside_the_drift_and_judges_by_the_budget_alone(self):
        # protocol quality.baseline, reported, never judged: the item names what a plain 16-bit engine of this model
        # uses of the same limits on its worst set, or why the data holds no baseline.
        from unittest.mock import patch
        from crit_eval.run import quality_checks
        self.server.stream_logprobs = self.server.real_usage = True
        self.store(shift=0.01)
        item = self.precheck()["precheck_quality"]
        self.assertEqual(item["baseline"]["status"], "missing")
        self.assertIn("no 16-bit baseline (the data holds no 16-bit baseline", item["detail"])
        sets = {name: {"kld_mean": 0.001, "kld_p99": 0.02, "ppl_ratio": 1.0, "top1_agreement": 1.0}
                for name in ("conversations/prompt", "conversations/served", "long-3000/prompt", "long-3000/served")}
        stored = {"baseline": {"dtype": "bfloat16", "block": 64, "sets": sets}, "canaries": None}
        with patch.object(quality_checks, "stored_qualification", return_value=stored):
            shown = self.precheck()["precheck_quality"]
        self.assertEqual(shown["state"], item["state"])   # the verdict is the budget's alone
        self.assertEqual((shown["baseline"]["set"], shown["baseline"]["dtype"]), (shown["worst_set"], "bfloat16"))
        self.assertGreater(shown["baseline"]["budget_used"], 0)
        self.assertIn(f"the 16-bit baseline uses {shown['baseline']['budget_used']:.0%} of it on {shown['worst_set']}",
                      shown["detail"])

    def test_quality_scores_the_fixed_texts_through_the_servers_score_call(self):
        self.store()
        result = self.run_eval(("quality",))
        quality = result["quality"]
        self.assertEqual((quality["status"], quality["top_k"], quality["continuation_tokens"]), ("scored", 16, 256))
        self.assertEqual(list(quality["sets"]), ["conversations/prompt", "conversations/served", "long-3000/prompt",
                                                 "long-3000/served"])
        self.assertEqual(quality["skipped"], {"long-5000": "needs 4,848 tokens of context"})
        # Fixed texts are scored at every position; the honesty rescore asks for the reply's rows alone.
        self.assertEqual([body.get("prompt_rows", True) for body in self.server.scored], [True, True, False])
        timing = quality["timing"]
        self.assertEqual((timing["scores"]["requests"], timing["honesty"]["replies"]["requests"],
                          timing["honesty"]["scores"]["requests"]), (2, 1, 1))
        self.assertGreater(timing["scores"]["response_bytes"], 0)
        self.assertTrue(quality["passed"] and all(s["kld_mean"] == 0.0 for s in quality["sets"].values()))
        scored = [r for r in self.server.requests if "prompt_ids" in r]
        self.assertEqual((scored[0]["prompt_ids"], scored[0]["continuation_ids"], scored[0]["top_logprobs"]),
                         (self.prompt("tides"), prepare.token_ids(Text(), ANSWER), 16))
        # The honesty check: the conversation's served reply, then the same tokens scored as the continuation.
        replied = next(r for r in self.server.requests if r.get("logprobs"))
        self.assertEqual((replied["messages"], replied["top_logprobs"], replied["temperature"]), (QUALITY, 16, 0))
        self.assertEqual(scored[-1]["continuation_ids"], prepare.token_ids(Text(), REPLY))
        honesty = quality["honesty"]
        self.assertEqual((honesty["passed"], honesty["max_abs_logprob_diff"], [r["id"] for r in honesty["replies"]]),
                         (True, 0.0, ["tides"]))
        gate = next(g for g in result["status"]["gates"] if g["name"] == "quality")
        self.assertEqual(gate["state"], "pass")
        self.assertIn("served replies scored alike", gate["detail"])
        # protocol quality.baseline: data scored before it holds no 16-bit baseline, and the run says so; a stored
        # one is listed beside each set it measured, its verdict unchanged.
        self.assertEqual(quality["baseline"]["status"], "missing")
        self.assertIn("no 16-bit baseline: the data holds no 16-bit baseline", gate["detail"])
        prepared = json.loads((self.data / "prepared.json").read_text())
        identity = {"model_sha256": prepared["model"]["sha256"], "reference": reference.REFERENCE_VERSION,
                    **fixed.identity(fixed.texts(prepared), 16, prepared["valid_vocab"])}
        noise = json.loads((ROOT / "crit_eval/protocol.json").read_text())["quality"]["position_spread"]
        row = {"targets": 9, "kld_mean": 0.3, "kld_p99": 5.0, "ppl_ratio": 1.0, "top1_agreement": 1.0, "bootstrap": None}
        fixed.write_beside(self.data, fixed.BASELINE, {**identity, "baseline": "bfloat16",
                                                       "bootstrap": {k: noise[k] for k in ("block", "draws", "seed")}},
                           {"dtype": "bfloat16", "sets": {"long-3000/prompt": row}})
        again = self.run_eval(("quality",))
        self.assertEqual(again["quality"]["baseline"], {"status": "measured", "dtype": "bfloat16",
                                                        "unreachable": ["long-3000/prompt"], "near": []})
        self.assertEqual(again["quality"]["sets"]["long-3000/prompt"]["baseline"]["reach"], "unreachable")
        self.assertTrue(again["quality"]["passed"])
        gate = next(g for g in again["status"]["gates"] if g["name"] == "quality")
        self.assertEqual(gate["state"], "pass")
        self.assertIn("a bfloat16 engine of this model: long-3000/prompt unreachable at 16 bits", gate["detail"])

    def test_quality_reads_packed_scores_and_falls_back_to_json_rows(self):
        self.store()
        self.server.packed = True
        packed = self.run_eval(("quality",))
        self.assertTrue(all(r.get("format") == "packed" for r in self.server.requests if "prompt_ids" in r))
        self.server.packed, self.server.requests[:] = False, []   # an earlier crit serve refuses the field
        plain = self.run_eval(("quality",))
        for name, found in packed["quality"]["sets"].items():   # float32 log-probabilities, the same scores
            self.assertAlmostEqual(found["ppl_ratio"], plain["quality"]["sets"][name]["ppl_ratio"], places=5)
            self.assertAlmostEqual(found["kld_mean"], plain["quality"]["sets"][name]["kld_mean"], places=5)
        formats = [r.get("format") for r in self.server.requests if "prompt_ids" in r]
        self.assertEqual(formats[:2], ["packed", None])   # asked once, then JSON rows
        self.assertTrue(all(f is None for f in formats[1:]))

    def test_packed_score_rows_are_the_json_rows(self):
        import gc
        engine = object.__new__(chat.ChatEngine)
        engine.server = type("Server", (), {"url": "http://fixture"})()
        rows = [[2, -0.5, [[2, -0.5], [7, -1.25]]], [3, -0.0, [[3, -0.0], [0, -9999.0]]]]

        def packed(found, k=2):
            encoded = lambda kind, values: base64.b64encode(array.array(kind, values).tobytes()).decode()
            return {"count": len(found), "alternatives": k, "tokens": encoded("i", [r[0] for r in found]),
                    "logprobs": encoded("f", [r[1] for r in found]),
                    "top_tokens": encoded("i", [p[0] for r in found for p in r[2]]),
                    "top_logprobs": encoded("f", [p[1] for r in found for p in r[2]])}
        engine.packed = False
        plain = engine._score_rows({"prompt": rows, "continuation": []}, [2, 3], [], 2)
        engine.packed = True
        with chat.paused_collector():
            self.assertFalse(gc.isenabled())
        self.assertTrue(gc.isenabled())
        found = engine._score_rows({"prompt": packed(rows), "continuation": packed([])}, [2, 3], [], 2)
        self.assertEqual(json.dumps(found), json.dumps(plain))
        for value, error in (({"prompt": packed(rows)}, "other prompt tokens"),
                             ({"prompt": dict(packed(rows), count=3)}, "malformed packed prompt"),
                             ({"prompt": packed([[2, -0.5, [[2, -0.5]]], [3, -0.5, [[3, -0.5]]]], 1)},
                              "than 2 alternatives")):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                engine._score_rows(dict({"continuation": packed([])}, **value),
                                   [2, 4] if error == "other prompt tokens" else [2, 3], [], 2)

    def test_quality_needs_the_reference_scores_and_a_score_call(self):
        result = self.run_eval(("quality",))
        self.assertIn("crit eval reference --model --data", result["quality"]["reason"])
        self.store(shift=0.01)   # scored by another reference: the store's numbers, not its identity, are off
        self.server.scores, self.server.card = False, {"capabilities": ["chat-score-v1"]}   # declared, and not there
        engine, _ = self.engine()
        with self.assertRaisesRegex(RuntimeError, "scores no fixed text"):
            engine.score(self.prompt("tides"), [1], 16)

    def test_a_server_without_the_score_call_is_measured_for_speed_alone_and_says_so(self):
        self.store()
        for scores, card in ((False, {}), (True, {"capabilities": ["chat-plain-v1"]})):   # a 404, or a card without it
            self.server.scores, self.server.card, self.server.requests[:] = scores, card, []
            with self.subTest(card=card):
                for stage in ("full", None):   # the server's own template is measured as it renders
                    result = self.run_eval(("history", "speed", "quality"), stage=stage)
                    self.assertGreater(result["speed"]["cases"]["chat"]["prompt_tokens"], 0)
                    self.assertEqual((result["quality"]["status"], result["quality"]["speed_only"]), ("unsupported", True))
                    self.assertTrue(result["status"]["speed_only"])
                    self.assertTrue(status.render(result["status"]).startswith("SPEED ONLY: "))
                    gate = next(g for g in result["status"]["gates"] if g["name"] == "quality")
                    self.assertEqual(gate["state"], "unmeasured")
                    self.assertIn("speed-only", gate["detail"])
                self.assertFalse([r for r in self.server.requests if "prompt_ids" in r or r.get("logprobs")
                                  and not r.get("stream")])
        path = self.data / "result.json"
        self.assertIn("| Scope | speed only (quality unmeasured) |", compare([path]))
        items = self.precheck()
        self.assertEqual({items[name]["state"] for name in ("precheck_quality", "precheck_honesty",
                                                             "precheck_long_honesty")}, {"unverified"})
        self.assertIn("speed-only", items["precheck_quality"]["detail"])

    def test_a_server_that_reuses_prompts_without_reporting_it_is_refused_before_anything_is_timed(self):
        self.server.reuses, self.server.prefill_seconds = True, 0.06
        for stage, fresh in (("full", 2), (None, 1)):   # the request history's first requests, and nothing after
            self.server.requests.clear()
            with self.subTest(stage=stage), self.assertRaisesRegex(chat.ServerFault, "--no-enable-prefix-caching"):
                self.run_eval(("history", "speed"), stage=stage)
            self.assertEqual(len(self.server.requests), fresh)
            written = json.loads((self.data / "result.json").read_text())
            self.assertEqual((written["prompt_reuse"]["status"], written["aborted"]["reason"]), ("reused", "failed"))
            self.assertNotIn("speed", written)
        # No two new prompts begin alike, and each is sent twice in a row but the first, which is not counted.
        sent = [p["messages"][0]["content"] for p in self.server.probes[:7]]
        self.assertEqual(sent[1::2], sent[2::2])
        self.assertEqual(len({p[:16] for p in sent}), 4)
        # The same server with its cache off is measured; one too fast to tell is too, and the result says it was unclear.
        self.server.reuses = False
        self.assertEqual(self.run_eval(("speed",))["prompt_reuse"]["status"], "none")
        self.server.prefill_seconds = 0.0
        found = {"prompt_tokens": 9, "new_ms": [5.0, 6.0], "repeated_ms": [4.0, 4.5]}
        rule = json.loads((ROOT / "crit_eval/protocol.json").read_text())["speed"]["prompt_reuse"]
        self.assertEqual(prompt_reuse.judge(found, rule)["status"], "unclear")
        # Within clear_ms a few ms of scatter look like a cache: never refused for it. From there on a cache is.
        for new, repeated, judged in ((18.0, 7.0, "unclear"), (21.0, 7.0, "reused"), (21.0, 16.0, "none")):
            found = {"prompt_tokens": 9, "new_ms": [new] * 3, "repeated_ms": [repeated] * 3}
            self.assertEqual(prompt_reuse.judge(found, rule)["status"], judged)

    def test_prompt_reuse_is_asked_only_where_a_figure_depends_on_it_and_the_server_leaves_it_open(self):
        self.run_eval(("history", "followup"))   # nothing timed
        for card in ({"capabilities": ["chat-prompt-cache-v1"]}, {"engine_facts": {"prompt_cache": False}}):
            self.server.card = card
            self.assertNotIn("prompt_reuse", self.run_eval(("speed",)))
        self.assertEqual(self.server.probes, [])
        self.server.card, self.server.usage = {}, {"prompt_tokens_details": {"cached_tokens": 900}}
        with self.assertRaisesRegex(chat.ServerFault, "turn its prompt cache off"):   # reported: refused as ever
            self.run_eval(("speed",))

    def test_a_servers_failure_ends_the_command_in_one_message(self):
        def command(*more):
            with self.assertRaises(SystemExit) as stopped:
                cli.main(["run", "--url", self.url, "--model", "unused-model", "--data", str(self.data), "--out",
                          str(self.data / "result.json"), "--context", "4096", "--only", "speed", *more])
            return str(stopped.exception)
        self.server.usage = {"prompt_tokens_details": {"cached_tokens": 900}}
        with patch.object(cli, "reserve_gib", lambda args: None):
            self.assertRegex(command(), "^crit eval run: http.* served 900 prompt tokens from its cache: turn its prompt")
            # The journal raises it again as the same failure.
            self.assertRegex(command("--resume", str(self.data / "result.journal.jsonl"), "--out",
                                     str(self.data / "again.json")), "^crit eval run: http.* turn its prompt")
            self.server.shutdown()
            self.server.server_close()
            self.assertRegex(command(), "^crit eval run: http.* gave no answer to /models .*is the server running")
        self.assertIsInstance(journal._error({"types": ["ServerFault", "RuntimeError"], "message": "x"}), chat.ServerFault)

    def test_the_documented_score_call_answers_what_eval_reads(self):
        """crit_eval/examples/score_call.py behind the server, over a toy model whose logits follow the last token."""
        def logits(token):
            return [float((i * 7 + token) % 11) for i in range(32)]
        steps = []

        def decode(state, token):
            steps.append(token)
            return logits(token)
        engine, _ = self.engine()
        with patch.object(engine.server, "post_timed", lambda path, body, timeout: (
                score_call.score(body, lambda ids: ([logits(t) for t in ids], None), decode),
                {"seconds": 0.1, "response_bytes": 1, "parse_seconds": 0.0})):
            rows = engine.score([3, 4, 5], [6, 7], 16)
            alone = engine.score([3, 4, 5], [6, 7], 16, prompt_rows=False)
        self.assertEqual((len(rows["prompt"]), len(rows["continuation"]), alone["prompt"]), (2, 2, []))
        self.assertEqual(alone["continuation"], rows["continuation"])
        self.assertEqual(steps, [6, 6])   # the first row is the prefill's; one step for the second
        for row, before, token in zip(rows["prompt"] + rows["continuation"], (3, 4, 5, 6), (4, 5, 6, 7)):
            norm = math.log(sum(map(math.exp, logits(before))))
            self.assertAlmostEqual(row["logprob"], logits(before)[token] - norm)
            self.assertAlmostEqual(row["top"][0][1], max(logits(before)) - norm)

    def test_history_and_repeatability_are_judged_in_either_mode(self):
        for mode in ("preserve", "speed"):
            with self.subTest(mode=mode):
                result = self.run_eval(("speed", "history"), quality_mode=mode)
                self.assertEqual(result["requirements"]["quality_mode"], mode)
                self.assertTrue(result["history"]["passed"])
                gates = {g["name"]: g["state"] for g in result["status"]["gates"]}
                self.assertEqual((gates["repeatable"], gates["request_history"]), ("pass", "pass"))

    def test_a_score_call_off_the_served_replies_fails_the_honesty_check(self):
        # strict asks for the same values on both paths (1e-3 nats); relaxed, the default, bounds them
        # (quality.honesty.settings: 2 nats per token, 0.1 on a reply's mean), which 0.02 stays within. The quality
        # mode does not decide it.
        self.store()
        self.server.score_offset = -0.02
        result = self.run_eval(("quality",), exactness="strict")
        honesty = result["quality"]["honesty"]
        self.assertFalse(honesty["passed"])
        self.assertAlmostEqual(honesty["max_abs_logprob_diff"], 0.02)
        gate = next(g for g in result["status"]["gates"] if g["name"] == "quality")
        self.assertEqual(gate["state"], "fail")
        bounded = self.run_eval(("quality",), quality_mode="preserve")
        self.assertEqual(bounded["requirements"]["exactness"], "relaxed")
        self.assertTrue(bounded["quality"]["honesty"]["passed"])

    def test_a_quality_reply_must_name_every_token_by_its_bytes_with_its_alternatives(self):
        engine, _ = self.engine()
        prompt = self.prompt("tides")
        for shape, message in (({"none": True}, "no logprobs"), ({"no_bytes": True}, "no bytes"),
                               ({"top": 3}, "returned 3 top_logprobs"), ({"partial": True}, "no token of the model"),
                               ({"prompt_offset": 1}, "renders"), ({}, None)):
            self.server.logprobs = shape
            if message is None:
                self.assertEqual(len(engine.reply(prompt, 4, 16)["tokens"]), 4)
                continue
            with self.assertRaisesRegex(RuntimeError, message):
                engine.reply(prompt, 4, 16)
        # An end token the server reports as no text ends the reply; it is not scored.
        self.server.logprobs = {"end_token": True}
        out = engine.reply(prompt, 4, 16)
        self.assertEqual((out["tokens"], out["finish_reason"]), (prepare.token_ids(Text(), "tid"), "stop"))
        self.server.logprobs, self.server.usage = {}, {"prompt_tokens_details": {"cached_tokens": 3}}
        with self.assertRaisesRegex(RuntimeError, "prompt cache"):
            engine.reply(prompt, 4, 16)

    def test_the_reference_stores_the_fixed_texts_scores_once(self):
        # crit eval reference scores every prepared text on the prepared checkpoint and only that one, once.
        texts = fixed.texts(json.loads((self.data / "prepared.json").read_text()))

        class Reference:
            canvas = None

            def __init__(self, model):
                self.model = model
                # The spread pass (every text, protocol quality.spread) switches TF32 on and back.
                flags = SimpleNamespace(allow_tf32=False)
                self.torch = SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(matmul=flags), cudnn=flags))

            def identity(self, model_sha):
                return {"model_sha256": model_sha, "reference": reference.REFERENCE_VERSION}

            def declared_activations(self):
                return []   # plain weights: an empty allowance, no second pass

            def score_texts(self, found, top_k, valid_vocab, scratch, log, long, check):
                # Rows as the real reference returns them, tensors store_texts reads with tolist(), without torch.
                class Rows(list):
                    def tolist(self):
                        return list(self)
                self.long = long
                return [(Rows([-0.1] * (len(ids) - 1)), Rows([[0] * top_k] * (len(ids) - 1)),
                         Rows([[-0.1] * top_k] * (len(ids) - 1))) for ids in found]
        # "source" names no checkpoint on disk, and sixteen_bit_dtype fails fast on one it cannot read: this one
        # declares no 16-bit dtype, so its baseline is recorded as missing.
        with patch.object(reference, "reference_of", Reference), \
                patch.object(reference, "sixteen_bit_dtype", lambda model: None), \
                patch.object(reference, "model_identity",
                             lambda model, chat_template=None: {"sha256": "model" if model == "source" else "x"}):
            released = []
            with patch.object(reference, "release_device", lambda: released.append(True)):
                with self.assertRaisesRegex(SystemExit, "not the checkpoint"):
                    reference.score_here("other", self.data, log=lambda m: None)
                how = reference.score_here("source", self.data, log=lambda m: None, allowance=False)
            # Its device memory goes back after every scoring, refused or not: crit run eval serves an engine host
            # of its own right after it.
            self.assertEqual(released, [True, True])
            self.assertEqual((how["method"], how["positions"]), ("scored", sum(len(i) - 1 for i, _ in texts.values())))
            self.assertEqual((how["spread"], how.get("allowance")), ("scored", None))   # skipped when asked to
            # By default (protocol quality.allowance): a checkpoint that declares quantized activations gets its
            # second pass, one that declares none an empty allowance without it.
            with patch.object(Reference, "declared_activations", lambda self: ["nvfp4"]), \
                    patch.object(reference, "store_allowance", lambda *a, **k: "measured"):
                declared = reference.score_here("source", self.data, log=lambda m: None)
            self.assertEqual(declared["allowance"], "measured")
            asked = reference.score_here("source", self.data, log=lambda m: None)
            self.assertEqual((asked["method"], asked["allowance"]), ("stored", "none"))
            again = reference.score_here("source", self.data, log=lambda m: None)
            self.assertEqual((again["method"], again["spread"], again["allowance"]), ("stored", "stored", "stored"))
            # The 16-bit baseline by default (protocol quality.baseline): a config this fake cannot read declares no
            # 16-bit dtype, an empty baseline without a pass; the canaries only on request.
            self.assertEqual((how["baseline"], again["baseline"], "canaries" in again), ("none", "stored", False))
            self.assertNotIn("baseline", reference.score_here("source", self.data, log=lambda m: None, baseline=False))
            with patch.object(reference, "store_canaries", lambda *a, **k: "measured"):
                self.assertEqual(reference.score_here("source", self.data, log=lambda m: None, canaries=True)["canaries"],
                                 "measured")
        from contextlib import nullcontext
        from crit_eval import cli
        seen = []
        with patch.object(cli, "_command", lambda args: seen.append((args.allowance, args.baseline, args.canaries)) or 0), \
                patch("crit_core.machine.engine_lock", lambda holder: nullcontext()):
            cli.main(["reference", "--model", "m", "--data", "d"])
            cli.main(["reference", "--model", "m", "--data", "d", "--no-allowance"])
            cli.main(["reference", "--model", "m", "--data", "d", "--allowance"])
            cli.main(["reference", "--model", "m", "--data", "d", "--no-baseline", "--canaries"])
        self.assertEqual(seen, [(True, True, False), (False, True, False), (True, True, False), (True, False, True)])
        prepared = json.loads((self.data / "prepared.json").read_text())
        stored = fixed.load(self.data, {"model_sha256": "model", **fixed.identity(texts, 16, prepared["valid_vocab"])})
        self.assertEqual(set(stored), {"tides", "tides@3000", "tides@5000"})


class EngineLockTests(unittest.TestCase):
    def test_a_served_engine_is_measured_without_the_engine_lock(self):
        from crit_eval import cli
        taken = []

        @contextmanager
        def lock(holder):
            taken.append(holder)
            yield
        common = ["--model", "m", "--data", "d", "--out", "o.json"]
        with patch("crit_core.machine.engine_lock", lock), patch.object(cli, "_command", lambda args: 0):
            cli.main(["run", "--url", "http://127.0.0.1:1/v1", "--context", "4096", *common])
            self.assertEqual(taken, [])  # crit serve holds the lock while it serves
            cli.main(["run", "--adapter", "a.py", *common])
        self.assertEqual(taken, ["crit eval run"])


class TokenBytesTests(unittest.TestCase):
    """A server names reply tokens by their bytes; Eval maps them to the model's ids through its vocabulary."""

    def test_reply_tokens_map_back_to_their_ids_in_byte_level_and_sentencepiece_models(self):
        import core_text_fixtures as fixtures
        from crit_core.text.tokenizer import Tokenizer
        for data in (fixtures.byte_level_json(), fixtures.sentencepiece_json()):
            tokenizer = Tokenizer(data)
            by_bytes = chat.ids_by_bytes(tokenizer)
            for token in tokenizer.encode("Grüße 😀 tides", add_special_tokens=False):
                self.assertEqual(by_bytes[tokenizer.token_bytes()[token]], token)

    def test_an_ordinary_piece_wins_over_a_byte_piece_with_the_same_bytes(self):
        import core_text_fixtures as fixtures
        from crit_core.text.tokenizer import Tokenizer
        tokenizer = Tokenizer(fixtures.sentencepiece_json())
        byte = tokenizer.token_to_id("<0x61>")
        piece = tokenizer.token_to_id("a")
        self.assertIsNotNone(byte)
        self.assertIsNotNone(piece)
        self.assertEqual(chat.ids_by_bytes(tokenizer)[b"a"], piece)


if __name__ == "__main__":
    unittest.main()
