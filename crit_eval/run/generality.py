"""The paired held-out part (protocol heldout.generality): the candidate and the baseline engine decode the held-out
prompts in one session, by turns, so the generality gate compares them under the same conditions.

One round is one pair of engine loads: A B, then B A, then A B again. A round draws its own prompt lengths, the same
for both engines, and each prompt decodes one sampled reply per length at the same seed. The rounds are what the gate
judges by (crit_eval.reports.generality): a machine can run slower for minutes at a time, which moves every reply of a
load together, so the replies of one load are no independent measurements.

Both engines are crit packages opened by Core's adapter in this process, whatever served the candidate for the rest of
the Eval: a comparison needs both measured the same way.
"""
from pathlib import Path

from ..reports import generality as judged, metrics
from . import journal
from .ab import measured, order
from .adapters import file_sha256, load_adapter, package_adapter
from .jitter import heldout_prompt, shares
from .speed import cannot_sample, heldout_reply

NAMES = ("baseline", "candidate")


def unmeasured(reason):
    return {"status": "unmeasured", "reason": reason}


def package_facts(package):
    """What identifies a package in the result: its folder's name and its manifest's digest, never its path."""
    folder = Path(package)
    manifest = folder / "manifest.json"
    return {"folder": folder.parent.name if folder.name == "package" else folder.name,
            "manifest_sha256": file_sha256(manifest) if manifest.is_file() else None}


def opened_by(package):
    """The adapter module and configuration that open a package."""
    adapter, config = package_adapter(package)
    return load_adapter(adapter), config


def missing_packages(package, baseline_package, baseline):
    """Why the pairs cannot run, or None: both engines must be crit packages Eval can open itself."""
    if baseline_package is None:
        return ("no baseline package to measure beside the candidate (crit eval run --baseline-package DIR, crit run "
                "eval --baseline CANDIDATE)" if baseline is None else
                "the baseline is a result without its engine's package: the gate measures both engines again "
                "(--baseline-package DIR, or a candidate of the run as crit run eval's --baseline)")
    if package is None:
        return "the candidate is no crit package Eval can open itself (an engine behind a server, or another adapter)"
    return None


def run_generality(package, baseline_package, model, prepared, protocol, jitter, context_tokens, log, label=None):
    """The rounds of replies: {"status": "measured", "rounds": [{"order", "load_seconds", "prompts": {id: [{
    "prompt_tokens", "seed", "baseline": {...}, "candidate": {...}}]}}]}. A baseline that no longer opens or
    answers (an old package on today's crit) leaves the part unmeasured with its error; the candidate's own failure
    ends the run, as anywhere else in it."""
    rule = protocol["heldout"]["generality"]
    prompts, lengths = prepared.get("heldout") or [], int(rule["lengths"])   # a round
    if not prompts:
        return unmeasured("the prepared data has no held-out prompts; prepare it again")

    def failed(error):
        log(f"generality: the baseline failed: {type(error).__name__}: {error}")
        return unmeasured(f"the baseline package failed on this crit: {type(error).__name__}: {error}"[:2000])
    engines = {"candidate": opened_by(package)}
    try:
        engines["baseline"] = opened_by(baseline_package)
    except (Exception, SystemExit) as error:   # noqa: BLE001 - the baseline's own failure, said in the result
        return failed(error)
    found = {"status": "measured", "baseline": {**package_facts(baseline_package), "label": label},
             "candidate": package_facts(package), "sampling": prepared.get("sampling"), "rounds": []}
    count = int(rule["rounds"]) * lengths
    drawn = {p["id"]: shares(jitter["seed"], "generality", p["id"], jitter, count) for p in prompts}
    started = journal.clock()
    for r in range(int(rule["rounds"])):
        row = {"order": list(order(r, *NAMES)), "load_seconds": {},
               "prompts": {p["id"]: [{} for _ in range(lengths)] for p in prompts}}
        for name in row["order"]:
            def replies(engine, info, name=name):
                reason = cannot_sample(engine, prepared)
                if reason:
                    return reason
                for n in range(lengths):
                    for prompt in prompts:
                        seed = r * lengths + n + 1
                        ids, _ = heldout_prompt(prepared, prompt, jitter, drawn[prompt["id"]][seed - 1])
                        if len(ids) + prompt["output_tokens"] > info["max_context"]:
                            return f"{prompt['id']} needs {len(ids) + prompt['output_tokens']} tokens of context"
                        sample = heldout_reply(engine, prompt, ids, prepared, protocol, seed)
                        if not sample.get("decode_tps"):
                            return f"{prompt['id']}'s reply has no decode speed"
                        cell = row["prompts"][prompt["id"]][n]
                        cell.update(prompt_tokens=len(ids), seed=seed)
                        cell[name] = {key: sample.get(key) for key in ("decode_tps", "tokens_per_round", "accepted")}
                return None
            try:
                reason, info, seconds = measured(*engines[name], model, context_tokens, replies)
            except (Exception, SystemExit) as error:   # noqa: BLE001 - as above
                if name == "candidate":
                    raise
                return failed(error)
            if reason:
                log(f"generality: unmeasured, the {name}: {reason}")
                return unmeasured(f"the {name}: {reason}")
            found[name].setdefault("name", info["name"])
            row["load_seconds"][name] = seconds
        found["rounds"].append(row)
        ratios = [judged.log_ratio(cell) for cells in row["prompts"].values() for cell in cells]
        log(f"generality round {r + 1} of {rule['rounds']} ({' then '.join(row['order'])}): the candidate decodes "
            f"{metrics.change(sum(ratios) / len(ratios)):+.1%}")
        if r == 0:
            log(f"generality: about {(journal.clock() - started) * int(rule['rounds']) / 60:.0f} min in all")
    found["seconds"] = journal.clock() - started
    return found
