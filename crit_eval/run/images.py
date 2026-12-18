"""The image cases (protocol images): what a prompt with an image costs on an engine that takes images, and whether
the engine reads the image. Reported, never judged, and the last requests a run sends, so no other part's figure
sees them.

Eval makes its own images, so no file ships and no run depends on a picture library: a grid of flat cells, each
cell's colour drawn from a hash of the case, the image's seed and the cell, written as a PNG of 8 bits a channel with
no row filter, which every decoder reads. A case sends its image, the same image again and another image of the same
size, each beside the same text; one request with the text alone says how many prompt tokens the text is."""
import base64
import hashlib
import statistics
import struct
import zlib

from .timing import _timed, rate

CELL = 32   # pixels a side of one flat cell


def pixels(case, seed):
    """The image's rows of RGB bytes: cells of CELL pixels, each one colour, the first three bytes of
    sha256("crit-eval image <case id> <seed> <cell column> <cell row>")."""
    width, height = int(case["width"]), int(case["height"])
    rows = []
    for cy in range(-(-height // CELL)):
        colours = [hashlib.sha256(f"crit-eval image {case['id']} {seed} {cx} {cy}".encode()).digest()[:3]
                   for cx in range(-(-width // CELL))]
        row = b"".join(colour * CELL for colour in colours)[:width * 3]
        rows += [row] * min(CELL, height - cy * CELL)
    return rows


def png(rows, width):
    """The rows as a PNG file: 8 bits a channel, RGB, every row unfiltered."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, len(rows), 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\x00" + row for row in rows), 9)) + chunk(b"IEND", b""))


def messages(text, image=None):
    """The chat messages of a case's request: the text, and after it the image as a base64 data: URL."""
    parts = [{"type": "text", "text": text}]
    if image is not None:
        parts.append({"type": "image_url",
                      "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")}})
    return [{"role": "user", "content": parts}]


def _send(engine, sent, output_tokens):
    """(the reply's tokens, its timed sample with the prompt's tokens as the engine counts them, images included)."""
    tokens, sample = _timed(lambda on_tokens: engine.generate_images(sent, output_tokens, on_tokens), [],
                            output_tokens, keep=("prompt_tokens",))
    if sample.get("served") is not None:
        sample["prompt_tokens"] = int(sample["served"]["prompt_tokens"])
    if type(sample.get("prompt_tokens")) is not int:
        raise RuntimeError("generate_images returned no prompt_tokens: the prompt's tokens, its images' included")
    return tokens, sample


def run_images(engine, info, protocol, log):
    """protocol images on an engine that takes images (its generate_images), else unmeasured with the reason."""
    rule = protocol["images"]
    if not callable(getattr(engine, "generate_images", None)):
        return {"status": "unmeasured", "reason": "the engine takes no images (a served engine does where its model "
                                                  "card declares chat-images-v1)"}
    n = int(rule["output_tokens"])
    _, alone = _send(engine, messages(rule["text"]), n)
    found = {"status": "measured", "judged": False, "text_prompt_tokens": alone["prompt_tokens"],
             "text_ttft_ms": alone["ttft_ms"], "output_tokens": n, "cases": {}}
    for case in rule["cases"]:
        rows = [pixels(case, seed) for seed in rule["seeds"]]
        files = [png(r, int(case["width"])) for r in rows]
        row = {"width": int(case["width"]), "height": int(case["height"]),
               "pixels_sha256": hashlib.sha256(b"".join(rows[0])).hexdigest()}
        try:
            first, one = _send(engine, messages(rule["text"], files[0]), n)
            again, two = _send(engine, messages(rule["text"], files[0]), n)
            other, three = _send(engine, messages(rule["text"], files[1]), n)
        except Exception as error:   # noqa: BLE001 - an image the engine refuses (its size, its context) is a figure
            found["cases"][case["id"]] = {**row, "status": "failed", "reason": f"{type(error).__name__}: {error}"[:300]}
            log(f"images {case['id']} ({row['width']}x{row['height']}): failed ({found['cases'][case['id']]['reason']})")
            continue
        samples = [one, two, three]
        decode = [s["decode_tps"] for s in samples if s.get("decode_tps")]
        row.update(status="measured", prompt_tokens=one["prompt_tokens"],
                   # What the image adds to the prompt: its rows and the tokens the template puts around them.
                   image_tokens=one["prompt_tokens"] - alone["prompt_tokens"],
                   other_image_tokens=three["prompt_tokens"] - alone["prompt_tokens"],
                   ttft_ms=statistics.median(s["ttft_ms"] for s in samples),
                   decode_tps=statistics.median(decode) if decode else None,
                   # The same image twice gives the same greedy reply; another image another one.
                   repeats=first == again, distinct=first != other, samples=samples)
        found["cases"][case["id"]] = row
        log(f"images {case['id']} ({row['width']}x{row['height']}): {row['image_tokens']} prompt tokens an image, "
            f"first token {row['ttft_ms']:,.0f} ms (the text alone {alone['ttft_ms']:,.0f} ms), decode "
            f"{rate(row['decode_tps'], 1)}, the same image again {'the same' if row['repeats'] else 'another'} "
            f"reply, another image {'another' if row['distinct'] else 'the same'} reply")
    measured = [c for c in found["cases"].values() if c["status"] == "measured"]
    found["complete"] = len(measured) == len(rule["cases"])
    # The engine reads its images where some case's reply changed with the image; null where no case was measured.
    found["reads_image"] = any(c["distinct"] for c in measured) if measured else None
    found["repeats"] = all(c["repeats"] for c in measured) if measured else None
    return found
