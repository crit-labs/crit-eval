"""The fixed texts' scores a staged round takes from an earlier round of the same engine instead of asking again.

A score is what the engine's arithmetic makes of a text's tokens: with nothing the engine computes by changed it is the
same rows again, where a timing is of the moment it was taken in (the device's clocks, what else ran). So the scores are
what a round carries, and it measures everything else: every speed, the memory, the request history and the honesty
check, whose replies and rescores ask this round's engine whether it still answers as it scores.

An earlier round's journal holds its requests with their answers. A round carries a score from it only where

- the caller names what the engine's scores depend on (`key`: crit run's crit.measurements, the package's files, the
  code and libraries that run it, the device, the checkpoint), and the earlier round wrote down the same (`identity`);
- the earlier round completed, and the request itself (the text's tokens and the alternatives asked) is the same.

Even then the engine scores the first such text itself, and only where that is the earlier round's score, bit for bit,
are the others carried (journal.Journal): an engine whose scores scatter from load to load carries nothing.

Anything else is asked of the engine. The scores are judged again in every round, by its own reference, mode and budget.
A certified run, a full one and a profile carry nothing: what ships is measured on one engine, in one round. The result
names every text it carried and the round that scored it (quality.carried)."""
import functools
import hashlib
from pathlib import Path

from .. import EVAL_DIR
from . import journal


@functools.lru_cache(maxsize=1)
def code_sha256():
    """The SHA-256 of crit-eval's own files (its code, suite and protocol): two checkouts of one version may differ."""
    sha = hashlib.sha256()
    for path in sorted(p for p in EVAL_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        sha.update(path.relative_to(EVAL_DIR).as_posix().encode() + b"\0"
                   + hashlib.sha256(path.read_bytes()).digest())
    return sha.hexdigest()


def identity(key, model_sha256, context_tokens, config):
    """What a round's scores depend on beside each text, as its journal keeps it: the caller's key, and what crit-eval
    knows itself. None without a key: nothing then says which engine answered."""
    if not key:
        return None
    return {"engine": journal._plain(key), "crit_eval": code_sha256(), "model_sha256": model_sha256,
            "context_tokens": context_tokens, "config": journal._plain(config or {})}


class Carried:
    """The scores of `prepared`'s quality texts that the round journaled at `path` holds, by their request's digest
    (`rows`), and the ids of those texts (`texts`). `reason` says why it holds none a round of `scores` (identity) may
    take."""

    def __init__(self, path, scores, prepared, top_k):
        self.path, self.rows, self.texts, self.sha256 = Path(path), {}, frozenset(), None
        self.reason = self._read(scores, prepared, top_k)

    def _read(self, scores, prepared, top_k):
        if scores is None:
            return "the round does not say which engine it measures"
        try:
            lines = journal.read(self.path)
        except (OSError, SystemExit) as error:
            return str(error)
        kept = lines[0].get("scores")
        if kept != scores:
            return ("it does not say which engine it measured" if not kept else
                    "it scored another engine: " + ", ".join(journal.differences(scores, kept)) + " differ")
        if lines[-1].get("event") != "end" or lines[-1].get("outcome") != "completed":
            return "its round did not complete"
        self.sha256 = journal._file_sha(self.path)
        wanted = {request(text, top_k): text["id"] for text in prepared["quality"]}
        origin = {"journal": self.path.name, "sha256": self.sha256, "measured_at": lines[0].get("started_at"),
                  "round": lines[0]["identity"].get("caller")}
        for line in lines:
            if (line["event"] == "call" and line["method"] == "score" and line["engine"] == 0
                    and line["inputs_sha256"] in wanted and line.get("result") and not line.get("error")
                    and line.get("recorded", True)):
                self.rows[line["inputs_sha256"]] = {"result": line["result"], "from": line.get("carried") or origin}
        self.texts = frozenset(wanted[sha] for sha in self.rows)
        return None if self.rows else "it holds none of the texts' scores"

    def record(self):
        """What the round's journal keeps of it, for a round that resumes it to carry the same."""
        return {"path": str(self.path), "sha256": self.sha256, "texts": sorted(self.texts)}


def request(text, top_k):
    """The digest of the request run_quality scores a text by, as the journal keeps it."""
    return journal.inputs_digest("score", (text["prompt_ids"], text["continuation_ids"], top_k), {})


def choose(path, resume, scores, prepared, top_k, log=print):
    """The Carried a round takes its scores from, None without one: the journal at `path`; for a round that resumes
    another (`resume`), what that one carried, so it makes the same requests."""
    if resume is not None:
        earlier = journal.read(resume)[0].get("carries")
        path = earlier["path"] if earlier else None
    if path is None:
        return None
    found = Carried(path, scores, prepared, top_k)
    if resume is not None and found.sha256 != earlier["sha256"]:
        found.reason = found.reason or "it changed since the round this one resumes"
    if found.reason:
        log(f"carry: no score taken from {Path(path).name}: {found.reason}")
        return None
    log(f"carry: {len(found.texts)} of {len(prepared['quality'])} quality texts keep the scores of {found.path.name}, "
        "the same engine's, once it scores one of them the same again; everything else is measured")
    return found
