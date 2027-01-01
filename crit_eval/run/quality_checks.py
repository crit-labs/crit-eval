"""The quality parts of a run: the engine's scores of the fixed texts against the reference's within the drift
budget, attribution of drift to the speculative path, and honesty of the served replies."""
import hashlib
import time
from pathlib import Path

from .. import load_json
from ..quality import fixed
from ..reports import metrics
from .adapters import open_engine
from .clock import now


def reference_origin(data, store=fixed.STORE):
    """Where the data's reference scores came from: the reference that computed them (its version, transformers,
    torch and device, from reference/index.json, or the quality mode's store) and the package they were fetched from
    (crit_eval.quality.packages), or package None for scores computed on this machine. None without stored scores."""
    from ..quality.packages import PACKAGE
    index = Path(data) / store / "index.json"
    if not index.is_file():
        return None
    identity = load_json(index).get("identity", {})
    package = load_json(Path(data) / PACKAGE) if (Path(data) / PACKAGE).is_file() else None
    if package and package.get("index_sha256") != hashlib.sha256(index.read_bytes()).hexdigest():
        package = None   # scored again since it was fetched
    origin = {key: identity.get(key) for key in ("reference", "transformers", "torch", "device", "forms",
                                                "long_attention")}
    return {**origin, "package": package and {"name": package["name"], "source": package["source"]}}


# Why a server's result has no quality: a baseline server is measured for speed alone.
SPEED_ONLY = ("the server does not score fixed text (POST /v1/crit/score, chat-score-v1), so the result is speed-only; "
              "docs/README.md#the-scoring-call shows how to add it to your own engine")
QUALITY_KEYS = ("ppl_ratio_max", "kld_mean_max", "kld_p99_max")


def quality_thresholds(protocol, budget=None, *, mode):
    """The protocol's drift budget for quality mode `mode` (quality.mode_thresholds, else quality.thresholds), with a
    run's own limits (partial is fine) laid over it."""
    budget = budget or {}
    unknown = set(budget) - set(QUALITY_KEYS)
    if unknown:
        raise SystemExit(f"--quality-budget keys are {', '.join(QUALITY_KEYS)}; got {', '.join(sorted(unknown))}")
    for key, value in budget.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < (1.0 if key == "ppl_ratio_max" else 0.0):
            raise SystemExit(f"--quality-budget {key} must be a number of at least {1.0 if key == 'ppl_ratio_max' else 0.0}")
    return {**metrics.mode_thresholds(protocol["quality"], mode), **{k: float(v) for k, v in budget.items()}}


def _engine_rows(rows):
    return [{"logprob": row["logprob"], "top": row["top"]} for row in rows]


def _phase_timing(timings):
    """Sums of request timings (crit_eval.run.chat): requests, seconds, the engine's own prefill and decode seconds, the
    rest of the request's seconds (transfer and the server's own work), response bytes and parse seconds."""
    engine = [t for t in timings if t.get("engine_prefill_ms") is not None]
    out = {"requests": len(timings), "seconds": sum(t["seconds"] for t in timings),
           "response_bytes": sum(t["response_bytes"] for t in timings),
           "parse_seconds": sum(t["parse_seconds"] for t in timings)}
    if engine:
        out["engine_prefill_seconds"] = sum(t["engine_prefill_ms"] or 0.0 for t in engine) / 1000
        out["engine_decode_seconds"] = sum(t["engine_decode_ms"] or 0.0 for t in engine) / 1000
        out["outside_engine_seconds"] = sum(t["seconds"] for t in engine) - out["engine_prefill_seconds"] - \
            out["engine_decode_seconds"]
    return out


def stored_spread(data, prepared, protocol, reference_identity, store=fixed.STORE):
    """The reference's own spread stored under `data` (fixed.load_spread) for the texts protocol quality.spread names
    (reference.store_spread), None without one: a spread stored for fewer texts (an earlier rule's) is not used until
    crit eval reference scores it again."""
    rule = protocol["quality"].get("spread")
    if not rule:
        return None
    texts = sorted(name for name, (ids, _) in fixed.texts(prepared).items() if len(ids) >= int(rule["from_tokens"]))
    return fixed.load_spread(data, {**reference_identity, "spread_perturbation": rule["perturbation"],
                                    "spread_texts": texts}, store)


def set_limits(thresholds, spread, factor, keys=QUALITY_KEYS):
    """A set's drift limits (quality_thresholds) raised to `factor` times a measured drift on it, the reference's own
    spread (protocol quality.spread) or the checkpoint's allowance (quality.allowance): kld_mean_max and kld_p99_max
    to factor times its kld_mean and kld_p99, ppl_ratio_max to 1 plus factor times its ratio's distance from 1, each
    where larger and only the limits `keys` names. Returns (limits, the keys raised)."""
    if not spread:
        return dict(thresholds), []
    limits, raised = dict(thresholds), []
    for key, name in (("kld_mean_max", "kld_mean"), ("kld_p99_max", "kld_p99")):
        if key in limits and key in keys and spread.get(name) is not None:
            value = factor * spread[name]
            if value > limits[key]:
                limits[key], raised = value, raised + [key]
    if "ppl_ratio_max" in limits and "ppl_ratio_max" in keys and spread.get("ppl_ratio") is not None:
        from_spread = 1.0 + factor * abs(spread["ppl_ratio"] - 1.0)
        if from_spread > limits["ppl_ratio_max"]:
            limits["ppl_ratio_max"], raised = from_spread, raised + ["ppl_ratio_max"]
    return limits, raised


def quality_spec(thresholds, budget, mode, allowance=None):
    """The quality terms a run judges an engine by, as values of crit's EngineSpec (crit_core.spec: {value, source}):
    quality_limits (the limits it judges by: the run's own budget's, source user, beside the mode's, source mode) and
    quality_allowance (the checkpoint's stored allowance in a mode that reads it: source measured, its factor and the
    limits it may raise per set; or why it is missing). Eval's result records them beside the engine's own values."""
    given = set(budget or {})
    found = {"quality_limits": {"value": dict(thresholds or {}), "source": "user" if given else "mode",
                                **({"note": f"the run's budget sets {', '.join(sorted(given))}, quality mode {mode} "
                                            "the rest"} if given else {"note": f"quality mode {mode}"})}}
    if allowance is not None:
        found["quality_allowance"] = {"value": {key: allowance[key] for key in ("factor", "keys", "sets", "missing")
                                                if key in allowance},
                                      "source": "measured",
                                      "note": "the checkpoint's own declared format, scored by crit eval reference "
                                              "(protocol quality.allowance)"}
    return found


def stored_allowance(data, protocol, reference_identity, model=None, budget=None, *, mode):
    """protocol quality.allowance, for a run in quality mode `mode`: in a mode the rule names (speed), the
    checkpoint's allowance stored under `data` (fixed.load_allowance: what its own declared activation format costs
    per set and path) as {"factor", "sets", "keys": the limits it may raise}, the limits a run's own budget
    (`budget`, --quality-budget) sets left out, since the run's limits win. {"missing": why, "sets": {}} when the
    checkpoint declares quantized activations (the allowance's own record, else the checkpoint `model`'s config and
    tensor names: crit_eval.limits.schemes.declares_activations) but the data holds no allowance for them: such a run
    is judged against the mode's limits alone, and says so. None otherwise: another mode, or a checkpoint that
    declares none."""
    rule = protocol["quality"].get("allowance") or {}
    if mode not in (rule.get("modes") or ()):
        return None
    found = fixed.load_allowance(data, {**reference_identity, "allowance": "declared_activations"})
    if found and found.get("sets"):
        return {"factor": float(rule["factor"]), "sets": found["sets"],
                "keys": [key for key in QUALITY_KEYS if key not in (budget or {})]}
    if found and found.get("unsupported"):
        return {"missing": f"the checkpoint declares activations crit does not emulate ({found['unsupported']}), so "
                           "the data holds no allowance: judged against the mode's limits alone", "sets": {}}
    if found is not None:
        return None   # measured: the checkpoint declares none
    from ..limits.schemes import declares_activations
    if model is None or not declares_activations(model):
        return None
    return {"missing": "the checkpoint declares quantized activations but the data holds no allowance for them "
                       "(crit eval reference measures it): judged against the mode's limits alone", "sets": {}}


def stored_qualification(data, protocol, reference_identity, store=fixed.STORE):
    """What qualifies the yardstick for this model, as stored under `data` for the stored scores: {"baseline": the
    16-bit baseline (fixed.BASELINE, protocol quality.baseline) for the bootstrap the protocol draws now, "canaries":
    the canaries (fixed.CANARIES, protocol quality.canaries)}, each None where the data holds none."""
    noise = protocol["quality"].get("position_spread") or {}
    bootstrap = {key: int(noise.get(key, default)) for key, default in (("block", 64), ("draws", 200), ("seed", 0))}
    baseline = fixed.load_beside(data, fixed.BASELINE, {**reference_identity, "bootstrap": bootstrap}, store)
    return {"baseline": baseline and {**baseline, "block": bootstrap["block"]},
            "canaries": fixed.load_beside(data, fixed.CANARIES, reference_identity, store)}


BASELINE_MISSING = ("the data holds no 16-bit baseline (scored before crit-eval-v0.9.0, or with --no-baseline): crit "
                    "eval reference measures it")


def baseline_row(row, limits, baseline):
    """The 16-bit baseline's row of one set and path against `limits` (protocol quality.baseline): its metrics, the
    budget it uses of them, its budget_spread from its bootstrap, and reach (unreachable where it exceeds a limit,
    near where its bootstrap p95 does, else within)."""
    spread = (metrics.spread_of(row["bootstrap"], limits, int(baseline.get("block", 64)))
              if row.get("bootstrap") else None)
    state = ("unreachable" if metrics.judge(row, limits) else
             "near" if spread and spread["budget_used"]["p95"] > 1.0 else "within")
    return {**{key: row[key] for key in ("kld_mean", "kld_p99", "ppl_ratio", "top1_agreement")},
            "budget_used": metrics.budget_used(row, limits), **({"budget_spread": spread} if spread else {}),
            "reach": state}


def baseline_budgets(sets, qualification):
    """{status: measured, dtype, budget_used: {set path: the budget the 16-bit baseline uses of that set's limits}}
    for the scored `sets` (run_quality's), or {status, reason} where the data holds no baseline (qualify's reasons).
    Reported, never judged."""
    baseline = (qualification or {}).get("baseline")
    if baseline is None:
        return {"status": "missing", "reason": BASELINE_MISSING}
    if not baseline.get("sets"):
        return {"status": "unsupported" if baseline.get("unsupported") else "none",
                "reason": baseline.get("unsupported") or baseline.get("reason")}
    return {"status": "measured", "dtype": baseline.get("dtype"),
            "budget_used": {name: baseline_row(baseline["sets"][name], s["limits"], baseline)["budget_used"]
                            for name, s in sets.items() if name in baseline["sets"]}}


def qualify(quality, qualification):
    """protocol quality.baseline and quality.canaries, reported, never judged: the scored quality part `quality`
    (run_quality) gets, per set and path, the 16-bit baseline's drift beside the engine's (baseline: its row, the
    budget it uses of the limits that set is judged by and its budget_spread against them, and reach: unreachable
    where it exceeds a limit, near where its bootstrap p95 does, else within), quality.baseline (measured with the
    sets unreachable and near, or missing, none or unsupported with the reason), and quality.canaries: each stored
    canary judged against the same limits, passed where every set it shares with the run stays within them (the
    limits too loose to tell that breakage from a working engine). No verdict changes. Returns `quality`."""
    if (quality or {}).get("status") != "scored":
        return quality
    qualification = qualification or {}
    sets, baseline = quality["sets"], qualification.get("baseline")
    if baseline is None:
        quality["baseline"] = {"status": "missing", "reason": BASELINE_MISSING}
    elif not baseline.get("sets"):
        quality["baseline"] = {"status": "unsupported" if baseline.get("unsupported") else "none",
                               "reason": baseline.get("unsupported") or baseline.get("reason")}
    else:
        reach = {"unreachable": [], "near": []}
        for name, s in sets.items():
            row = baseline["sets"].get(name)
            if row is None:
                continue
            s["baseline"] = baseline_row(row, s["limits"], baseline)
            state = s["baseline"]["reach"]
            if state in reach:
                reach[state].append(name)
        quality["baseline"] = {"status": "measured", "dtype": baseline["dtype"], **reach}
    canaries = qualification.get("canaries")
    if canaries is None:
        quality["canaries"] = {"status": "unmeasured", "reason": "crit eval reference --canaries measures them"}
        return quality
    found = {}
    for name, canary in canaries["canaries"].items():
        shared = {set_name: row for set_name, row in canary.get("sets", {}).items() if set_name in sets}
        if canary.get("status") != "measured" or not shared:
            found[name] = {"status": canary.get("status") if canary.get("status") != "measured" else "no shared set",
                           "passed": None, **({"reason": canary["reason"]} if canary.get("reason") else {})}
            continue
        used = {set_name: metrics.budget_used(row, sets[set_name]["limits"]) for set_name, row in shared.items()}
        passing = sorted(set_name for set_name, row in shared.items() if not metrics.judge(row, sets[set_name]["limits"]))
        found[name] = {"status": "measured", "passed": len(passing) == len(shared), "passing_sets": passing,
                       "budget_used": max(used.values())}
    quality["canaries"] = {"status": "measured", "canaries": found,
                           "passing": [name for name, canary in found.items() if canary["passed"]]}
    return quality


def qualification_lines(quality):
    """What qualify reported, as lines for the status and the run's log: where a 16-bit engine of this model already
    uses most of a limit (or the baseline's worst set when none does, or why there is none), and which canaries the
    limits pass. Empty for a part qualify did not report on."""
    lines, baseline = [], (quality or {}).get("baseline") or {}
    sets = (quality or {}).get("sets") or {}
    if baseline.get("status") == "measured":
        where = [f"{name} unreachable at 16 bits (the baseline uses {sets[name]['baseline']['budget_used']:.0%} of "
                 f"its limits)" for name in baseline["unreachable"]]
        where += [f"{name} near the limit (the baseline's bootstrap p95 uses "
                  f"{sets[name]['baseline']['budget_spread']['budget_used']['p95']:.0%})" for name in baseline["near"]]
        used = {name: s["baseline"]["budget_used"] for name, s in sets.items()
                if (s.get("baseline") or {}).get("budget_used") is not None}
        worst = max(used, key=used.get) if used else None
        lines.append(f"a {baseline['dtype']} engine of this model: " + "; ".join(where) if where else
                     f"the {baseline['dtype']} baseline uses at most {used[worst]:.0%} of a limit ({worst})" if worst
                     else f"the {baseline['dtype']} baseline shares no set with this run")
    elif baseline:
        lines.append(f"no 16-bit baseline: {baseline['reason']}")
    canaries = (quality or {}).get("canaries") or {}
    if canaries.get("status") == "measured":
        judged = {name: c for name, c in canaries["canaries"].items() if c["passed"] is not None}
        if canaries["passing"]:
            lines.append("canaries the limits pass, so the limits are too loose to tell them from a working engine of "
                         "this model: " + ", ".join(canaries["passing"]))
        failing = [f"{name} {c['budget_used']:.0%}" for name, c in judged.items() if not c["passed"]]
        if failing:
            lines.append("canaries the limits catch (the largest budget each uses): " + ", ".join(failing))
        unjudged = [f"{name} ({c['status']})" for name, c in canaries["canaries"].items() if c["passed"] is None]
        if unjudged:
            lines.append("canaries not judged: " + ", ".join(unjudged))
    return lines


def run_quality(engine, info, prepared, protocol, log, reference, thresholds, spread=None, *, mode, honesty=True,
                allowance=None, exactness=fixed.DEFAULT_EXACTNESS):
    """protocol quality: every quality text scored by the engine through its serving paths (an engine's score(prompt,
    continuation, top_k): an engine behind crit serve, crit_eval.run.chat) and judged against the reference's stored
    scores of the same text (reference: crit_eval.quality.fixed.load, None when the data has none). Each set is judged on
    both paths the engine computes it with: its prompt positions from the prefill (SET/prompt: the arithmetic every
    reply's first token comes from, and the KV and state the decode reads) and the positions it serves (SET/served:
    the continuation, its first token from the prefill's last position, the rest from decode); both per bucket.
    Then the honesty check (run_honesty). A set whose texts do not fit the engine's max_context is skipped. Sets
    are scored in the prepared order and judged as each completes; a set far over the budget (clearly_failed) stops
    the scoring, and the result says so (stopped_early). spread: the reference's own spread per set and path
    (fixed.load_spread), which raises a set's limits where it exceeds the budget (set_limits). allowance: what the
    checkpoint's own declared activation format costs (stored_allowance), which raises a set's limits to its factor
    times that, before the spread; a missing one is recorded as such (the result's allowance). mode: the quality mode.
    exactness: the run's exactness setting, for the honesty check's bound. honesty False: the sets alone, no honesty
    check (the gate pre-check runs its own)."""
    rule = protocol["quality"]
    # A served engine scores through the paths it serves with; an in-process adapter's score() is development evidence:
    # reported, never a gate result (protocol quality.development).
    out = {"top_k": rule["top_k"], "continuation_tokens": rule["continuation_tokens"],
           "evidence": "served" if info.get("served") else "development"}
    if not callable(getattr(engine, "score", None)) and info.get("served"):
        log(f"quality: not measured ({SPEED_ONLY})")
        return {**out, "status": "unsupported", "speed_only": True, "reason": SPEED_ONLY}
    if not callable(getattr(engine, "score", None)):
        log("quality: not measured (the adapter's engine has no score(); served engines score through crit serve's "
            "chat-score-v1)")
        return {**out, "status": "unsupported",
                "reason": "quality is measured through crit serve's score call: serve the engine and run crit eval "
                          "run --url (an adapter with score() gives development evidence)"}
    if out["evidence"] == "development":
        log("quality: development evidence (the adapter's own score(), not the served paths): reported, not a gate "
            "result")
    if allowance:
        out["allowance"] = ({"status": "missing", "reason": allowance["missing"]} if allowance.get("missing") else
                            {"status": "applied", "factor": allowance["factor"], "keys": allowance["keys"]})
        if allowance.get("missing"):
            log(f"quality: {allowance['missing']}")
    if reference is None:
        log("quality: not measured (no reference scores for this data)")
        return {**out, "status": "unsupported",
                "reason": "the data holds no reference scores: run crit eval reference --model --data first"}
    started, skipped, parts, labels, timings, places = time.time(), {}, {}, {}, [], {}
    sets, buckets, judged, stopped, carried = {}, {}, 0.0, None, []
    order = list(dict.fromkeys(text["set"] for text in prepared["quality"]))
    for set_name in order:
        if stopped is not None:
            skipped[set_name] = stopped
            continue
        texts = [text for text in prepared["quality"] if text["set"] == set_name]
        need = max(len(t["prompt_ids"]) + len(t["continuation_ids"]) for t in texts)
        if need > info["max_context"]:
            skipped[set_name] = f"needs {need:,} tokens of context"
            continue
        for text in texts:
            prompt, continuation = text["prompt_ids"], text["continuation_ids"]
            scored = engine.score(prompt, continuation, rule["top_k"])
            if scored.get("carried"):   # an earlier round's score of this engine (crit_eval.run.carry)
                carried.append({"id": text["id"], "from": scored["carried"]})
            if scored.get("timing"):
                timings.append({"id": text["id"], "positions": len(prompt) + len(continuation) - 1, **scored["timing"]})
            rows = reference[text["id"]]
            if len(rows) != len(prompt) + len(continuation) - 1:
                raise RuntimeError(f"{text['id']}: the reference scores {len(rows)} positions, the text has "
                                   f"{len(prompt) + len(continuation) - 1}")
            engine_rows = _engine_rows(scored["prompt"] + scored["continuation"])
            last = len(prompt) - 1   # rows before it predict prompt tokens; from it on, the served continuation
            for part, pick, bucket in (("prompt", slice(0, last), lambda i: metrics.log2_bucket(i + 1, 512)),
                                       ("served", slice(last, None), lambda i: metrics.log2_bucket(i - last + 1, 32))):
                reference_rows, found, ids = parts.setdefault(f"{set_name}/{part}", ([], [], []))
                reference_rows += rows[pick]
                found += engine_rows[pick]
                ids.append(text["id"])
                labels.setdefault(f"{set_name}/{part}", []).extend(bucket(i) for i in range(len(rows))[pick])
                places.setdefault(f"{set_name}/{part}", []).extend((text["id"], i) for i in range(len(rows))[pick])
        judging = now()
        for name in (f"{set_name}/prompt", f"{set_name}/served"):
            reference_rows, found, ids = parts.get(name, ([], [], []))
            if not found:
                continue   # a prompt of a single token has no prompt positions
            row = metrics.text_quality(reference_rows, found)
            own = ((allowance or {}).get("sets") or {}).get(name)
            limits, allowed = set_limits(thresholds, own, (allowance or {}).get("factor", 0.0),
                                         (allowance or {}).get("keys", ()))
            limits, raised = set_limits(limits, (spread or {}).get(name), float(rule["spread"]["factor"])
                                        if rule.get("spread") else 0.0)
            if name.endswith("/prompt"):
                # protocol quality.prompt_perplexity: reported, not judged on the prompt positions.
                limits.pop("ppl_ratio_max", None)
                raised = [key for key in raised if key != "ppl_ratio_max"]
                allowed = [key for key in allowed if key != "ppl_ratio_max"]
            failures = metrics.judge(row, limits)
            # The share's dependence on the positions the set holds (protocol quality.position_spread): reported.
            noise = rule.get("position_spread") or {}
            spread_found = metrics.budget_spread(reference_rows, found, limits, int(noise.get("block", 64)),
                                                 int(noise.get("draws", 200)), int(noise.get("seed", 0))) if noise else None
            worst = rule.get("worst_positions") or {}
            sets[name] = {**row, "texts": ids, "passed": not failures, "failures": failures,
                          "budget_used": metrics.budget_used(row, limits), "limits": limits,
                          **({"budget_spread": spread_found} if spread_found else {}),
                          # The positions that decide the p99, with the reference's confidence there: reported.
                          **({"worst_positions": metrics.worst_positions(reference_rows, found, places[name],
                                                                          int(worst.get("count", 8)))}
                             if worst else {}),
                          **({"reference_spread": spread[name], "raised": raised} if raised else {}),
                          **({"allowance": own, "allowance_raised": allowed} if allowed else {})}
            if allowed:
                log(f"quality {name}: judged with the checkpoint's own declared format as allowance, "
                    + ", ".join(f"{key[:-4]} <= {limits[key]:.3g}" for key in allowed))
            if raised:
                log(f"quality {name}: judged against the reference's own spread, "
                    + ", ".join(f"{key[:-4]} <= {limits[key]:.3g}" for key in raised))
            buckets[name] = {label: {key: value[key] for key in ("targets", "ppl_ratio", "kld_mean", "kld_p99",
                                                                  "top1_agreement")}
                             for label, value in metrics.bucketed(reference_rows, found, labels[name]).items()}
            # A ratio no limit bounds says so: on the prompt positions it is reported, never a pass or a failure.
            ppl = f"PPL x{row['ppl_ratio']:.4f}" + ("" if "ppl_ratio_max" in limits else
                                                     " (reported, not judged: protocol quality.prompt_perplexity)")
            log(f"quality {name}: KLD mean {row['kld_mean']:.2e}, p99 {row['kld_p99']:.2e}, {ppl}, "
                f"top-1 {row['top1_agreement']:.3f} over {row['targets']:,} positions"
                + ("" if not failures else " - " + "; ".join(failures)))
        judged += now() - judging
        stopped = clearly_failed(set_name, sets, thresholds, rule.get("fail_fast"))
        if stopped is not None:
            log(f"quality: {stopped}; the remaining sets are not scored")
    for name, reason in skipped.items():
        log(f"quality {name}: skipped ({reason})")
    if not parts:
        return {**out, "status": "skipped", "skipped": skipped,
                "reason": f"no quality text fits the engine's {info['max_context']:,}-token context"}
    honesty = (run_honesty(engine, info, prepared, protocol, log, skipped, exactness=exactness) if honesty else
               {"passed": None, "reason": "not checked with the sets"})
    passed = all(s["passed"] for s in sets.values()) and honesty["passed"] is not False
    timing = {"scores": _phase_timing(timings), "metrics_seconds": judged, "texts": timings,
              **({"honesty": honesty.pop("timing")} if "timing" in honesty else {})}
    return {**out, "status": "scored", "sets": sets, "buckets": buckets, "honesty": honesty,
            "skipped": skipped, "thresholds": thresholds, "passed": passed, "seconds": time.time() - started,
            "timing": timing, **({"carried": carried} if carried else {}),
            **({"stopped_early": stopped} if stopped else {})}


def run_attribution(module, model, config, prepared, protocol, log, reference, thresholds, spread, quality, variants,
                    context_tokens=None, *, mode, allowance=None, qualification=None,
                    exactness=fixed.DEFAULT_EXACTNESS):
    """protocol quality.attribution: the quality texts scored again on an engine opened with each of the adapter's
    exact_variants ({name: config overrides that switch one matrix group or arithmetic choice back to exact}, or
    {name: {"config": overrides, "description": text}}), one engine at a time; per variant and set, the budget it
    uses and the share of the full engine's that the variant's exactness takes away. Shares need not add up: the
    terms interact. mode, allowance and exactness: the run's quality mode, allowance and exactness setting, judged as
    the run judges it (run_quality). qualification (stored_qualification): the 16-bit baseline's budget per set rides beside the full
    engine's (baseline: baseline_budgets), reported, never judged: no variant takes away what 16 bits already spend."""
    rule = protocol["quality"].get("attribution") or {}
    if quality.get("status") != "scored":
        return {"status": "unmeasured", "reason": "quality was not scored"}
    if not variants:
        return {"status": "unmeasured", "reason": "the adapter declares no exact_variants (info): configuration "
                                                   "overrides that switch one matrix group or arithmetic choice back to exact"}
    base = {name: s["budget_used"] for name, s in quality["sets"].items()}
    out = {"status": "measured", "base": base, "baseline": baseline_budgets(quality["sets"], qualification),
           "variants": {}}
    sixteen = out["baseline"].get("budget_used") or {}
    for name, value in variants.items():
        overrides = value.get("config", value) if isinstance(value, dict) else {}
        described = value.get("description") if isinstance(value, dict) and "config" in value else None
        engine, info = open_engine(module, model, {**config, **overrides}, speculative=True, context_tokens=context_tokens)
        try:
            scored = run_quality(engine, info, prepared, protocol, lambda line: log(f"attribution {name}: {line}"),
                                 reference, thresholds, spread, mode=mode, allowance=allowance, exactness=exactness)
        finally:
            engine.close()
        sets = {set_name: s["budget_used"] for set_name, s in (scored.get("sets") or {}).items()}
        # The share of each set's budget the variant takes away: what this group's (or choice's) arithmetic spends.
        shares = {set_name: (base[set_name] - used) for set_name, used in sets.items()
                  if set_name in base and base[set_name] is not None and used is not None}
        out["variants"][name] = {"config": overrides, "description": described, "budget_used": sets,
                                 "share": shares, "status": scored.get("status"),
                                 **({"stopped_early": scored["stopped_early"]} if scored.get("stopped_early") else {})}
        worst = max(base, key=lambda s: -1 if base[s] is None else base[s])
        at = sixteen.get(worst)
        log(f"attribution {name}: {worst} uses {sets.get(worst, float('nan')):.1%} of the budget with it exact "
            f"(full engine {base[worst]:.1%}"
            + (f", 16-bit baseline {at:.1%})" if at is not None else
               f", no 16-bit baseline: {out['baseline'].get('reason')})"))
    out["rule"] = rule.get("rule")
    return out


def clearly_failed(set_name, sets, thresholds, rule):
    """protocol quality.fail_fast: the reason the run stops scoring after `set_name` when either of its paths drifts
    kld_mean_factor times the budget's mean KLD, else None. A set so far over the budget fails whatever follows;
    the remaining texts, the long-context curve and the checks after it would only cost the author time."""
    if not rule or not thresholds.get("kld_mean_max"):
        return None
    limit = float(rule["kld_mean_factor"]) * float(thresholds["kld_mean_max"])
    for path in ("prompt", "served"):
        row = sets.get(f"{set_name}/{path}")
        if row and row["kld_mean"] > limit:
            return (f"{set_name}/{path} drifts a mean KLD of {row['kld_mean']:.3g}, over {rule['kld_mean_factor']}x "
                    f"the budget's {thresholds['kld_mean_max']}")
    return None


# An engine's row exactness, from the least exact, and its phases: crit Core's levels (crit_plugins.exactness).
from crit_plugins.exactness import LEVELS as EXACTNESS_LEVELS, PHASES   # noqa: E402 - Core's


def asked_exactness(info):
    """The exactness an engine asks of its rows, {"decode": level, "prompt": level}, or None where it states none:
    its adapter's info exactness.asked (an engine built from crit's plugins states it from its configuration's
    exactness: what a row's bits may depend on, of EXACTNESS_LEVELS)."""
    stated = (info or {}).get("exactness")
    asked = stated.get("asked") if isinstance(stated, dict) else None
    if (not isinstance(asked, dict) or set(asked) != set(PHASES)
            or any(level not in EXACTNESS_LEVELS for level in asked.values())):
        return None
    return dict(asked)


def honesty_bound(rule, exactness, info):
    """How the honesty check judges an engine: (tolerance, mean_tolerance or None, what decided it). An engine that
    states the exactness it asks of its rows is judged by it (protocol quality.honesty.levels): exact or declared
    prompt rows beside decode rows that are row-exact or higher are the bits of the same token decoded, so the served
    and the scored paths agree within tolerance in either setting and quality mode; a lower level lets them round
    apart within the levels' bound. An engine that states none is judged by the run's exactness setting
    (honesty.settings): strict at the tolerance, relaxed within its bound. The quality mode does not decide it."""
    levels, asked = rule.get("levels"), asked_exactness(info)
    if levels and asked:
        same = asked["prompt"] in levels["exact"] and asked["decode"] in levels["decode"]
        bound = {} if same else levels["bound"]
        return bound.get("tolerance", rule["tolerance"]), bound.get("mean_tolerance"), {"exactness": asked}
    bound = (rule.get("settings") or {}).get(exactness) or {}
    return bound.get("tolerance", rule["tolerance"]), bound.get("mean_tolerance"), {"setting": exactness}


def run_honesty(engine, info, prepared, protocol, log, skipped, extra=(), texts=True, *, exactness):
    """protocol quality.honesty: the engine's greedy reply over the chat API to every text of the honesty sets (an
    engine's reply(prompt, max_new_tokens, top_k)), then the same reply tokens scored as the continuation: the served
    and the scored log-probabilities must agree within tolerance, top-k alternatives included, and the top-k lists
    hold the same tokens but those within tolerance of the k-th. In an exactness setting honesty.settings names
    (relaxed) the two paths may round apart: its tolerance bounds each position and its mean_tolerance each reply's
    mean difference of the reply tokens' log-probabilities. An engine that states the exactness it asks of its rows is
    judged by that instead of the setting (honesty_bound; the verdict's judged_by says which decided). extra: (id, prompt
    ids, served reply) of replies already served
    with their log-probabilities (the long-context curve's first point), judged the same way, their tokens scored once;
    texts False judges only those. A model that writes canvases gives a token's log-probability on its settling pass, which
    no score of the finished text repeats: its replies are judged by how their canvases settled (canvases.run_replies)."""
    if prepared.get("canvases"):
        from .canvases import run_replies   # crit-core's canvas rule, which only a crit-core with canvases has
        return run_replies(engine, prepared, protocol, log, skipped, extra, texts)
    rule, top_k = protocol["quality"]["honesty"], protocol["quality"]["top_k"]
    tolerance, mean_tolerance, judged_by = honesty_bound(rule, exactness, info)
    if not callable(getattr(engine, "reply", None)):
        return {"passed": None, "reason": "the engine replies over no chat API", "tolerance": tolerance,
                "judged_by": judged_by}
    if not callable(getattr(engine, "score", None)):
        return {"passed": None, "reason": SPEED_ONLY, "tolerance": tolerance, "judged_by": judged_by}
    as_served = getattr(engine, "as_served", None)
    replies, failures, worst, timing = [], [], 0.0, {"replies": [], "scores": []}
    asked = [(text["id"], text["prompt_ids"], None) for text in prepared["quality"]
             if texts and text["set"] in rule["sets"] and text["set"] not in skipped] + list(extra)
    for text_id, prompt_ids, served in asked:
        if served is None:
            served = engine.reply(prompt_ids, rule["reply_tokens"], top_k)
        # Only the reply's rows are compared: the prompt is prefilled as for the reply, its positions not scored.
        rescored = engine.score(prompt_ids, served["tokens"], top_k, prompt_rows=False)
        scored = rescored["continuation"]
        for part, value in (("replies", served), ("scores", rescored)):
            if value.get("timing"):
                timing[part].append(value["timing"])
        diff, lists, total = 0.0, [], 0.0
        for position, (logprob, top, row) in enumerate(zip(served["logprobs"], served["top"], scored)):
            diff = max(diff, abs(logprob - row["logprob"]))
            total += abs(logprob - row["logprob"])
            # The scored list read as the served one is: ids named by their bytes, those no bytes name left out
            # (ChatEngine.as_served), so a token the served list could not hold is not taken for a disagreement.
            mine, theirs = dict(top), (as_served(row["top"]) if as_served else dict(row["top"]))
            diff = max([diff] + [abs(mine[t] - theirs[t]) for t in mine.keys() & theirs.keys()])
            # A token in only one list must sit at that list's edge: within tolerance of its k-th value. The scored
            # list's edge is its own k-th value, before ids were left out.
            for found, other, full in ((mine, theirs, mine), (theirs, mine, dict(row["top"]))):
                if len(full) < top_k:
                    continue   # alternatives the server could not name by bytes were left out
                edge = min(full.values())
                if any(value > edge + tolerance for t, value in found.items() if t not in other):
                    lists.append(position)
                    break
        worst = max(worst, diff)
        mean = total / len(scored) if scored else 0.0
        replies.append({"id": text_id, "tokens": len(served["tokens"]), "max_abs_logprob_diff": diff,
                        "mean_abs_logprob_diff": mean, "top_k_differs_at": lists[:8]})
        if diff > tolerance:
            failures.append(f"{text_id}: scored log-probabilities differ from the served ones by {diff:.2e} "
                            f"(tolerance {tolerance})")
        if mean_tolerance is not None and mean > mean_tolerance:
            failures.append(f"{text_id}: scored log-probabilities differ from the served ones by {mean:.2e} on average "
                            f"(tolerance {mean_tolerance})")
        if lists:
            failures.append(f"{text_id}: the scored and served top-{top_k} lists differ at {len(lists)} tokens")
    log(f"quality honesty: {len(replies)} served replies scored again, max |difference| {worst:.2e}"
        + ("" if not failures else " - " + "; ".join(failures)))
    return {"passed": not failures if replies else None, "tolerance": tolerance, "judged_by": judged_by,
            **({"mean_tolerance": mean_tolerance} if mean_tolerance is not None else {}), "max_abs_logprob_diff": worst,
            "replies": replies, "failures": failures,
            "timing": {part: _phase_timing(values) for part, values in timing.items()}}


def merge_quality(quality, more):
    """Fold the quality part `more` (run_quality of sets `quality` left out: a staged run's later sets) into
    `quality`: its sets, buckets and texts join the first's, the sets it scored or skipped replace the first's skip
    reasons, and the part's pass is judged again."""
    if quality.get("status") != "scored":
        return more
    skipped = {name: why for name, why in quality.get("skipped", {}).items()
               if f"{name}/prompt" not in more.get("sets", {}) and f"{name}/served" not in more.get("sets", {})}
    skipped.update(more.get("skipped") or {})
    if more.get("status") != "scored":
        return {**quality, "skipped": skipped}
    sets = {**quality["sets"], **more["sets"]}
    texts = quality["timing"]["texts"] + more["timing"]["texts"]
    timing = {**quality["timing"], "scores": _phase_timing(texts), "texts": texts,
              "metrics_seconds": quality["timing"]["metrics_seconds"] + more["timing"]["metrics_seconds"]}
    honesty = quality.get("honesty") or {}
    merged = {**quality, "sets": sets, "buckets": {**quality["buckets"], **more["buckets"]}, "skipped": skipped,
              "seconds": quality["seconds"] + more["seconds"], "timing": timing,
              "passed": all(s["passed"] for s in sets.values()) and honesty.get("passed") is not False}
    if more.get("carried"):
        merged["carried"] = quality.get("carried", []) + more["carried"]
    if more.get("stopped_early"):
        merged["stopped_early"] = more["stopped_early"]
    return merged


def merge_honesty(quality, more):
    """Fold the honesty verdict `more` (run_honesty of extra replies, timing included) into result part `quality`:
    its replies, failures, worst difference and timing join the first check's, and the part's pass is judged again."""
    honesty = quality.get("honesty") or {}
    if more.get("passed") is None and not more.get("replies"):
        return quality
    merged = {**honesty, "replies": honesty.get("replies", []) + more["replies"],
              "failures": honesty.get("failures", []) + more["failures"]}
    if "max_abs_logprob_diff" in more:
        merged["max_abs_logprob_diff"] = max(honesty.get("max_abs_logprob_diff", 0.0), more["max_abs_logprob_diff"])
    merged["passed"] = not merged["failures"]
    timing = dict(quality.get("timing") or {})
    if "timing" in more:
        before = timing.get("honesty") or {}
        timing["honesty"] = {part: {key: (before.get(part) or {}).get(key, 0) + value.get(key, 0)
                                    for key in set(before.get(part) or {}) | set(value)}
                             for part, value in more["timing"].items()}
    passed = all(s["passed"] for s in quality.get("sets", {}).values()) and merged["passed"] is not False
    return {**quality, "honesty": merged, "timing": timing, "passed": passed}
