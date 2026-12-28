"""The image cases (protocol images): Eval's own images, and the part on a fake chat server that takes images."""
import base64
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import zlib

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("", "tests"): sys.path.insert(0, str(ROOT / _folder))
from crit_eval.run import chat, images, journal, runner
from crit_eval.reports import status  # noqa: E402
import test_eval_server as served  # noqa: E402
from test_eval import run_full  # noqa: E402

PROTOCOL = json.loads((ROOT / "crit_eval/protocol.json").read_text(encoding="utf-8"))
PATCH = 16   # the fake server's image tokens: one a 16 x 16 patch, and two around them


def decoded(data):
    """(width, height, rows of RGB bytes) of a PNG as images.png writes one, read by the format's rules."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, chunks = 8, []
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        assert struct.unpack(">I", data[at + 8 + size:at + 12 + size])[0] == zlib.crc32(kind + body)
        chunks.append((kind, body))
        at += 12 + size
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (chunks[0][0], depth, colour, interlace, chunks[-1][0]) == (b"IHDR", 8, 2, 0, b"IEND")
    raw = zlib.decompress(b"".join(body for kind, body in chunks if kind == b"IDAT"))
    stride = width * 3 + 1
    assert len(raw) == height * stride and all(raw[y * stride] == 0 for y in range(height))
    return width, height, [raw[y * stride + 1:(y + 1) * stride] for y in range(height)]


class FakeImages(served.FakeChat):
    """A chat server that takes images: a prompt counts its text's characters and, an image, two tokens and one a
    16 x 16 patch; its reply is letters drawn from the images' pixels (server.blind: from nothing, the reply of a
    server that ignores its images), and an image wider than server.widest is refused."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/crit/score":   # Eval asks whether the server has the call: it has not
            return self.send_error(404)
        self.server.requests.append(body)
        parts = [part for message in body["messages"] for part in message["content"]]
        tokens, seen = sum(len(part.get("text") or "") for part in parts), hashlib.sha256()
        for part in parts:
            if part["type"] != "image_url":
                continue
            width, height, rows = decoded(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))
            if width > self.server.widest:
                data = json.dumps({"error": {"code": 400, "message": f"an image of {width} pixels is too wide"}})
                self.send_response(400)
                self.end_headers()
                return self.wfile.write(data.encode())
            tokens += 2 + -(-width // PATCH) * -(-height // PATCH)
            if not self.server.blind:
                seen.update(b"".join(rows))
        reply = "".join(chr(97 + b % 26) for b in seen.digest())[:body["max_tokens"]]
        usage = {"prompt_tokens": tokens, "completion_tokens": len(reply), **self.server.usage}
        events = ([{"choices": [{"index": 0, "delta": {"content": c}, "finish_reason": None}]} for c in reply]
                  + [{"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}, {"choices": [], "usage": usage}])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


class PictureTests(unittest.TestCase):
    def test_an_image_is_its_cases_cells_and_a_png_any_decoder_reads(self):
        case = {"id": "odd", "width": 70, "height": 40}
        rows = images.pixels(case, 1)
        self.assertEqual((len(rows), {len(row) for row in rows}), (40, {210}))
        # A cell is one colour, the hash of its case, seed and place; the last column and row are cut cells.
        for (x, y) in ((0, 0), (31, 31), (32, 0), (69, 39)):
            colour = hashlib.sha256(f"crit-eval image odd 1 {x // 32} {y // 32}".encode()).digest()[:3]
            self.assertEqual(rows[y][x * 3:x * 3 + 3], colour)
        self.assertEqual(decoded(images.png(rows, 70)), (70, 40, rows))
        self.assertEqual(images.pixels(case, 1), rows)
        self.assertNotEqual(images.pixels(case, 2), rows)
        self.assertNotEqual(images.pixels({**case, "id": "other"}, 1), rows)

    def test_the_protocols_cases_are_whole_images_of_two_seeds(self):
        rule = PROTOCOL["images"]
        self.assertEqual(len(rule["seeds"]), 2)
        self.assertEqual(len({case["id"] for case in rule["cases"]}), len(rule["cases"]))
        for case in rule["cases"]:
            first, second = (images.pixels(case, seed) for seed in rule["seeds"])
            self.assertEqual((len(first), len(first[0])), (case["height"], case["width"] * 3))
            self.assertNotEqual(first, second)

    def test_the_messages_are_the_text_then_the_image_as_a_data_url(self):
        sent = images.messages("Look.", b"png")
        self.assertEqual(sent, [{"role": "user", "content": [
            {"type": "text", "text": "Look."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"png").decode()}}]}])
        self.assertEqual(images.messages("Look."), [{"role": "user", "content": [{"type": "text", "text": "Look."}]}])


class ImagePartTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeImages)
        self.server.requests, self.server.headers, self.server.models = [], [], ["fake"]
        self.server.usage, self.server.card = {}, {"capabilities": ["chat-images-v1"]}
        self.server.blind, self.server.widest = False, 4096
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        patcher = patch.object(chat, "load_text", lambda model, chat_template=None: served.Text())
        patcher.start()
        self.addCleanup(patcher.stop)
        self.data = Path(tempfile.mkdtemp())
        served.write_data(self.data)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def run_eval(self, **options):
        return run_full(None, "unused-model", self.data, self.data / "result.json", parts=("images",), warmups=0,
                        repetitions=1, log=lambda message: None, context_tokens=4096, url=self.url, **options)

    def test_each_case_sends_its_image_twice_and_another_and_reports_what_the_image_costs(self):
        rule = PROTOCOL["images"]
        found = self.run_eval()["images"]
        text = len(rule["text"])
        self.assertEqual((found["status"], found["judged"], found["text_prompt_tokens"], found["complete"]),
                         ("measured", False, text, True))
        self.assertEqual((found["reads_image"], found["repeats"]), (True, True))
        self.assertEqual(list(found["cases"]), [case["id"] for case in rule["cases"]])
        for case in rule["cases"]:
            row = found["cases"][case["id"]]
            tokens = 2 + -(-case["width"] // PATCH) * -(-case["height"] // PATCH)
            self.assertEqual((row["status"], row["image_tokens"], row["other_image_tokens"], row["prompt_tokens"]),
                             ("measured", tokens, tokens, text + tokens))
            self.assertEqual((row["repeats"], row["distinct"], len(row["samples"])), (True, True, 3))
            self.assertEqual(row["pixels_sha256"], hashlib.sha256(b"".join(images.pixels(case, 1))).hexdigest())
            self.assertGreater(row["ttft_ms"], 0)
            self.assertIsNotNone(row["decode_tps"])
        # The text alone, then three requests a case, each greedy, prefilled whole and the case's length.
        sent = self.server.requests
        self.assertEqual(len(sent), 1 + 3 * len(rule["cases"]))
        self.assertEqual({(r["temperature"], r["max_tokens"], r["stream"]) for r in sent}, {(0, rule["output_tokens"], True)})
        held = [[part for part in r["messages"][0]["content"] if part["type"] == "image_url"] for r in sent]
        self.assertEqual([len(parts) for parts in held], [0] + [1] * (len(sent) - 1))
        urls = [parts[0]["image_url"]["url"] for parts in held[1:]]
        for at in range(0, len(urls), 3):
            self.assertEqual(urls[at], urls[at + 1])
            self.assertNotEqual(urls[at], urls[at + 2])

    def test_a_server_that_ignores_its_images_is_reported_as_not_reading_them(self):
        self.server.blind = True
        found = self.run_eval()["images"]
        self.assertEqual((found["reads_image"], found["repeats"]), (False, True))
        self.assertEqual({row["distinct"] for row in found["cases"].values()}, {False})

    def test_an_image_the_server_refuses_fails_its_case_and_the_others_run(self):
        self.server.widest = 900
        found = self.run_eval()["images"]
        self.assertEqual({cid: row["status"] for cid, row in found["cases"].items()},
                         {"small": "measured", "wide": "measured", "large": "failed"})
        self.assertIn("too wide", found["cases"]["large"]["reason"])
        self.assertEqual((found["complete"], found["reads_image"]), (False, True))

    def test_a_server_that_declares_no_images_is_sent_none(self):
        self.server.card = {}
        found = self.run_eval()["images"]
        self.assertEqual(found["status"], "unmeasured")
        self.assertIn("chat-images-v1", found["reason"])
        self.assertEqual(self.server.requests, [])

    def test_the_status_reports_the_cases_and_judges_nothing_by_them(self):
        result = self.run_eval()
        built = status.build(result, PROTOCOL, None)
        kpi = built["kpis"]["images"]
        self.assertEqual((kpi["status"], kpi["reads_image"], list(kpi["cases"])), ("measured", True, ["small", "wide", "large"]))
        self.assertNotIn("samples", kpi["cases"]["small"])
        self.assertFalse([gate for gate in built["gates"] if "image" in gate["name"]])
        line = next(line for line in status._render_images(kpi))
        self.assertIn("small 224x224 198 tokens", line)
        self.assertIn("reported, not judged", line)
        without = status.build({key: value for key, value in result.items() if key != "images"}, PROTOCOL, None)
        self.assertIsNone(without["kpis"]["images"])
        # With the part left out, every gate and every other KPI is what it is with it.
        self.assertEqual(without["gates"], built["gates"])
        self.assertEqual({k: v for k, v in without["kpis"].items() if k != "images"},
                         {k: v for k, v in built["kpis"].items() if k != "images"})

    def test_an_engine_without_generate_images_is_unmeasured_and_asked_nothing(self):
        class Engine:
            def generate(self, *args):
                raise AssertionError("an engine that takes no images is sent no request")
        found = images.run_images(Engine(), {}, PROTOCOL, lambda line: None)
        self.assertEqual((found["status"], "takes no images" in found["reason"]), ("unmeasured", True))

    def test_an_adapters_engine_states_its_prompt_tokens(self):
        # An engine in the process (no server counting): generate_images returns prompt_tokens with its tokens.
        class Engine:
            def generate_images(self, messages, max_new_tokens, on_tokens):
                held = sum(1 for part in messages[0]["content"] if part["type"] == "image_url")
                tokens = [7 + held] * max_new_tokens
                on_tokens(tokens[:1])
                on_tokens(tokens[1:])
                return {"tokens": tokens, "prompt_tokens": 5 + 64 * held}
        found = images.run_images(Engine(), {}, PROTOCOL, lambda line: None)
        self.assertEqual((found["text_prompt_tokens"], found["cases"]["small"]["image_tokens"]), (5, 64))
        # Its replies do not change with the image: reported, as a server's that ignores them.
        self.assertEqual((found["reads_image"], found["repeats"]), (False, True))

        class Silent(Engine):
            def generate_images(self, messages, max_new_tokens, on_tokens):
                return {key: value for key, value in super().generate_images(messages, max_new_tokens, on_tokens).items()
                        if key != "prompt_tokens"}
        with self.assertRaisesRegex(RuntimeError, "returned no prompt_tokens"):
            images.run_images(Silent(), {}, PROTOCOL, lambda line: None)

    def test_the_journal_records_an_image_request_as_any_other(self):
        self.assertIn("generate_images", journal.METHODS)
        self.assertIn("images", runner.PARTS)


if __name__ == "__main__":
    unittest.main()
