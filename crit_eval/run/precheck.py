"""The gate pre-check: in minutes, the gates a candidate most often fails a whole Eval round on, before that round
(`crit eval precheck`, and `crit run serve --check --data` for a crit candidate).

A certified round takes most of an hour and judges a gate once it has measured everything before it. The pre-check
asks only what those gates ask, each once: served and scored log-probabilities of the honesty texts and of one
long reply at the curve's first point (honesty), the request history around them (request_history, its forks judged
in the exactness setting relaxed), every quality text scored against the reference by the run's drift budget (quality: a
staged round judges the long texts only from stage 2 on), the device memory left after the load (resources), and,
on an engine that can be opened again, the speed cases at a lower context against the required one (lower_context). Its verdicts are hints with the
protocol's own rules, never a gate. The lower-context comparison is the certified gate's (long_context.compare_lower)
on fewer samples: each case warmed as the certified round warms it (protocol speed.steady_state: one warm-up, more
while a request still moves away from the one before) and timed LOWER_SAMPLES times at both contexts (after the
reopen too), its tolerance the protocol's or the case's own run-to-run spread when that is larger, its first token the engine's own
time where it reports one at both. A case slower by more than that is a failure, unless its spread passes
LOWER_SPREAD_MAX: so few samples then say nothing either way, and the item is unverified. Each item is {name, state,
detail}, state passed, failed or unverified, as crit's serving checks report theirs."""
from pathlib import Path

from .. import EVAL_DIR, load_json
from ..limits.context import curve_points, lower_context
from ..quality.fixed import DEFAULT_EXACTNESS, DEFAULT_QUALITY_MODE, EXACTNESS_SETTINGS, QUALITY_MODES
from ..quality.prepare import PREPARED, check_prepared, check_template
from . import host
from .adapters import load_adapter, open_engine
from .chat import Server
from .forks import ForkJudge
from .history import compare_history, history_cases, history_outputs
from .quality_checks import SPEED_ONLY, run_honesty
from .requests import case_request, curve_case, send

# The lower-context comparison's samples of each case at each context (after one warm-up request), and the spread past
# which they cannot tell a slower engine from a noisy one (the item is then unverified, not failed).
LOWER_SAMPLES = 3
LOWER_SPREAD_MAX = 0.25
# A case whose decode rises on every sample after the reopen, by this much from the first to the last, is still
# warming: the engine opened again in the same host (as the certified round reopens it) has not settled.
WARMING_RISE = 0.05


def _item(name, state, detail, **facts):
    return {"name": name, "state": state, "detail": detail, **facts}


def honesty_item(name, verdict):
    """An item from run_honesty's verdict."""
    if verdict.get("passed") is None:
        return _item(name, "unverified", verdict.get("reason") or "no reply was served with its log-probabilities")
    worst = verdict.get("max_abs_logprob_diff") or 0.0
    if verdict["passed"]:
        return _item(name, "passed", f"{len(verdict['replies'])} replies scored again, max |difference| {worst:.2e} "
                                     f"(tolerance {verdict['tolerance']})", max_abs_logprob_diff=worst)
    return _item(name, "failed", "; ".join(verdict["failures"])[:2000], max_abs_logprob_diff=worst)


def long_reply_item(engine, info, prepared, protocol, settings, required, exactness, log):
    """The honesty check's long reply: one request at the curve's first point with log-probabilities, scored again
    after the prompt the server rendered. The point that failed most Eval rounds: long prompts cross attention and
    selection paths short ones never reach."""
    curve = curve_points(required, settings)
    if not curve or curve[0] > info["max_context"]:
        return _item("precheck_long_honesty", "unverified", "no curve point fits the engine's context"), None
    point = curve[0]
    case = curve_case(prepared["retrieval"], settings, point)
    if case is None:
        return _item("precheck_long_honesty", "unverified", f"no room for the curve's prompt at {point:,}"), None
    if not callable(getattr(engine, "reply", None)):
        return _item("precheck_long_honesty", "unverified", "the engine replies over no chat API"), None
    if not callable(getattr(engine, "score", None)):
        return _item("precheck_long_honesty", "unverified", SPEED_ONLY), None
    # The curve point's own request with log-probabilities (protocol requests.overrides.precheck).
    request = case_request(case, "precheck", protocol, logprobs=protocol["quality"]["top_k"])
    prompt = request["prompt_ids"]
    tokens, sample, _ = send(engine, request)
    reply = sample.pop("reply", None)
    if not reply:
        return _item("precheck_long_honesty", "unverified",
                     sample.pop("reply_unmapped", None) or "the engine returned no log-probabilities"), point
    verdict = run_honesty(engine, info, prepared, protocol, log, {}, texts=False, exactness=exactness,
                          extra=[(f"curve@{point}", reply.pop("prompt_ids", None) or list(prompt), reply)])
    item = honesty_item("precheck_long_honesty", verdict)
    item["context"] = point
    return item, point


def quality_item(engine, info, prepared, protocol, data, mode, budget, log, model=None):
    """The quality gate's drift judgment: every quality text the engine holds scored and judged against the
    reference's stored scores by the run's budget (run_quality, its honesty check left to the honesty items). A staged
    round scores the long sets only from stage 2 on, so an engine whose approximations drift at depth (fewer routed
    experts, a narrower KV) otherwise fails quality most of an hour into a round."""
    from ..quality import fixed
    from ..quality.reference import scores_identity
    from .quality_checks import (baseline_budgets, quality_thresholds, run_quality, stored_allowance,
                                 stored_qualification, stored_spread)
    if not callable(getattr(engine, "score", None)):
        return _item("precheck_quality", "unverified", SPEED_ONLY if info.get("served") else "the engine scores no text")
    identity = scores_identity(prepared, protocol["quality"]["top_k"])
    reference = fixed.load(data, identity)
    if reference is None:
        return _item("precheck_quality", "unverified", "the data holds no reference scores (crit eval reference)")
    thresholds = quality_thresholds(protocol, budget, mode=mode)
    found = run_quality(engine, info, prepared, protocol, lambda line: log("precheck " + line), reference, thresholds,
                        stored_spread(data, prepared, protocol, identity), mode=mode, honesty=False,
                        allowance=stored_allowance(data, protocol, identity, model, budget, mode=mode))
    if found.get("status") != "scored":
        return _item("precheck_quality", "unverified", found.get("reason") or "no quality text was scored")
    sets = found["sets"]
    used = {name: s["budget_used"] for name, s in sets.items() if s.get("budget_used") is not None}
    worst = max(used, key=used.get) if used else None
    facts = {"budget_used": used.get(worst), "worst_set": worst} if worst else {}
    # protocol quality.baseline beside the drift, reported, never judged: what a plain 16-bit engine of this model
    # already uses of the same limits on the same set
    baseline = baseline_budgets(sets, stored_qualification(data, protocol, identity))
    sixteen = (baseline.get("budget_used") or {}).get(worst)
    facts["baseline"] = ({"budget_used": sixteen, "set": worst, "dtype": baseline.get("dtype")}
                         if sixteen is not None else {"status": baseline["status"], "reason": baseline.get("reason")})
    beside = (f"; the 16-bit baseline uses {sixteen:.0%} of it on {worst}" if sixteen is not None else
              f"; no 16-bit baseline ({baseline.get('reason') or baseline['status']})")
    failed = [f"{name}: " + "; ".join(s["failures"]) for name, s in sets.items() if not s["passed"]]
    skipped = [f"{name} ({why})" for name, why in (found.get("skipped") or {}).items()]
    if failed:
        return _item("precheck_quality", "failed", ("; ".join(failed) + (f" (stopped: {found['stopped_early']})"
                                                                        if found.get("stopped_early") else "")
                                                     + beside)[:2000],
                     **facts)
    detail = f"{len(sets)} set paths within the drift budget"
    if worst:
        detail += f", the worst {worst} using {used[worst]:.0%} of it" + beside
    if skipped:
        detail += "; skipped " + ", ".join(skipped)
    return _item("precheck_quality", "passed", detail, **facts)


def history_item(engine, prepared, protocol, cases, fresh, served, exactness):
    """The request history: the cases' outputs right after the engine opened against the same requests after the
    pre-check's other requests. In the exactness setting relaxed a difference passes where it parts at a near-tie
    (protocol forks)."""
    if not cases:
        return _item("precheck_history", "unverified", "no speed case fits the engine's context")
    verdict = compare_history(fresh, history_outputs(engine, cases, "precheck"), served)
    if verdict["passed"]:
        return _item("precheck_history", "passed", f"{len(cases)} requests answered alike after {', '.join(served)}")
    prompts = {case["id"]: case["prompt_ids"] for case in cases}
    judge, failed = ForkJudge(engine, protocol), []
    for case_id, row in verdict["cases"].items():
        if row["identical"]:
            continue
        fork = judge.judge(prompts[case_id], row["fresh"], row["after"]) if exactness == "relaxed" else None
        if fork is not None and fork.get("near_tie"):
            continue
        gap = f", gap {fork['gap']:.2f} nats" if fork and fork.get("gap") is not None else ""
        failed.append(f"{case_id} differs at token {row['first_difference']}{gap}")
    if failed:
        return _item("precheck_history", "failed", "; ".join(failed) + f" (after {', '.join(served)})")
    return _item("precheck_history", "passed", "the replies part only at near-ties (protocol forks)")


def speed_samples(engine, cases, samples=LOWER_SAMPLES, rule=None):
    """The speed cases as the certified gate's speed run reports them ({"cases": {id: {status, decode_tps, ttft_ms,
    samples, warmups}}}), on fewer requests: each case warmed once, then timed `samples` times; its scores the
    medians. With `rule` (protocol speed.steady_state) a request still moving away from the one before it stands as
    one more warm-up, as the certified round warms a case (timing.settling), so an engine reopened in the same host
    is judged at the speed it settles to; `warmups` counts the case's warm-up requests."""
    from ..reports import metrics
    from .timing import settling
    found = {}
    for case in cases:
        request = case_request(case, "precheck")   # the case's own request, as the speed part sends it
        warm = [{**send(engine, request)[1], "warmup": True}]
        first = send(engine, request)[1]
        while settling(warm, first, rule):
            warm.append({**first, "warmup": True})
            first = send(engine, request)[1]
        timed = [first] + [send(engine, request)[1] for _ in range(samples - 1)]
        decode = [s["decode_tps"] for s in timed if s.get("decode_tps")]
        ttft = [s["ttft_ms"] for s in timed if s.get("ttft_ms")]
        found[case["id"]] = {"status": "measured" if decode and ttft else "unmeasured", "samples": timed,
                             "decode_tps": metrics.median(decode) if decode else None,
                             "ttft_ms": metrics.median(ttft) if ttft else None, "warmups": len(warm)}
    return {"cases": found}


def warming(at_lower):
    """{case: rise} for the cases whose decode samples at the lower context rise on every sample, the last WARMING_RISE
    or more above the first: an engine reopened in the same host that is still settling. Its speeds there are not yet
    its own, and a certified round, which reopens it the same way, can stop on its repetitions' spread."""
    out = {}
    for case_id, row in (at_lower.get("cases") or {}).items():
        decode = [s.get("decode_tps") for s in row.get("samples") or []]
        if len(decode) >= 2 and all(decode) and all(b > a for a, b in zip(decode, decode[1:]))                 and decode[-1] / decode[0] - 1 >= WARMING_RISE:
            out[case_id] = decode[-1] / decode[0] - 1
    return out


def lower_item(at_required, at_lower, lower, settings):
    """The certified gate's comparison (long_context.compare_lower) of the speed cases at the lower context
    against the required one: failed where a case is slower than its tolerance, unless the case's spread passes
    LOWER_SPREAD_MAX (unverified: too few samples to judge so noisy a case)."""
    from .long_context import compare_lower
    found = compare_lower(at_required, at_lower, lower, settings)
    rising = warming(at_lower)
    # The warm-ups each case took at the lower context past its first (speed_samples with the protocol's rule)
    settled = {c: int(row.get("warmups") or 1) - 1 for c, row in (at_lower.get("cases") or {}).items()
               if int(row.get("warmups") or 1) > 1 and c not in rising}
    slower, noisy, settling = [], [], []
    for case_id, kinds in found["slower"].items():
        row = found["cases"][case_id]
        for kind in kinds:
            key, unit, fmt = (("decode_tps", "tok/s", "{:.1f}") if kind == "decode" else
                              ("engine_ttft_ms" if row.get("ttft_judged") == "engine" else "ttft_ms", "ms", "{:,.0f}"))
            tolerance = row["decode_tolerance" if kind == "decode" else "ttft_tolerance"]
            text = (f"{case_id} {'decode' if kind == 'decode' else 'first token'} "
                    f"{fmt.format(row[key + '_at_required'])} -> {fmt.format(row[key])} {unit} "
                    f"(tolerance {tolerance:.0%})")
            if case_id in rising:   # still climbing after its warm-ups: the reopen's warm-up, not yet its speed
                settling.append(text)
            elif tolerance > LOWER_SPREAD_MAX:
                noisy.append(text)
            else:
                slower.append(text + (f", slower once settled after {settled[case_id]} more warm-up requests"
                                      if case_id in settled else ""))
    note = ("; still warming after the reopen in the same host (decode rose on every sample: "
            + ", ".join(f"{c} +{r:.0%}" for c, r in sorted(rising.items()))
            + "): the lower context's own cost is not told apart from the reopened engine's warm-up, and a certified "
            "round, which reopens the engine the same way, can stop on its repetitions' spread") if rising else ""
    if settled:
        note += ("; the reopened engine settled after more warm-up requests (as the certified round warms a case): "
                 + ", ".join(f"{c} {n}" for c, n in sorted(settled.items())))
    facts = {"context": lower, **({"warming": {c: round(r, 3) for c, r in rising.items()}} if rising else {}),
             **({"settled_after": settled} if settled else {})}
    if slower:
        return _item("precheck_lower_context", "failed", f"at {lower:,} tokens, over {LOWER_SAMPLES} samples a "
                     "case: " + "; ".join(slower + [s + " (still settling)" for s in settling])
                     + ". Settled, a case slower here is the lower context's own cost or the reopened engine's "
                     "(an engine opened again in the same host that serves slower than its first open)" + note,
                     **facts)
    if settling:
        return _item("precheck_lower_context", "unverified", f"at {lower:,} tokens a case is slower while it is still "
                     "settling after the reopen: " + "; ".join(settling) + ". Its decode rose on every sample past "
                     "the protocol's warm-ups, so the slower speed is the reopened engine's warm-up, not a lower "
                     "context's cost; the certified round can stop on its repetitions' spread" + note, **facts)
    if noisy or found["unmeasured"]:
        return _item("precheck_lower_context", "unverified", f"at {lower:,} tokens the samples spread too wide to "
                     "judge: " + "; ".join(noisy + [f"{c} unmeasured" for c in found["unmeasured"]]) + note, **facts)
    widest = max([max(r["decode_tolerance"], r["ttft_tolerance"]) for r in found["cases"].values()] or [0.0])
    return _item("precheck_lower_context", "passed", f"at {lower:,} tokens no case slower than its tolerance "
                 f"({LOWER_SAMPLES} samples a case, the widest {widest:.0%})" + note, **facts)


def memory_item(memory, headroom_bytes):
    if not memory or memory.get("free_bytes") is None:
        return _item("precheck_device_memory", "unverified", "nvidia-smi gave no device memory")
    free = memory["free_bytes"]
    state = "passed" if headroom_bytes is None or free >= headroom_bytes else "failed"
    return _item("precheck_device_memory", state, f"{free / 2**30:.2f} GiB free after the load"
                 + (f", the headroom is {headroom_bytes / 2**30:.2f} GiB" if headroom_bytes is not None else ""))


def run_precheck(adapter, model, data, context_tokens, quality_mode=DEFAULT_QUALITY_MODE, config=None, url=None,
                 served_model=None, chat_template=None, lower=True, vram_headroom_bytes=None, quality_budget=None,
                 drift=True, log=print, exactness=DEFAULT_EXACTNESS):
    """The pre-check's items. adapter: an eval-v1 adapter file or an object that opens engines as an adapter module
    does (create_eval_engine); url instead: the engine behind that server, which cannot be opened again (no
    lower-context item). context_tokens: the context the engine is built for. quality_mode: the run's (protocol
    quality.modes; speed unless the run names preserve). quality_budget: the run's drift limits over the mode's
    (partial is fine). exactness: the run's setting (protocol exactness; relaxed unless the run names strict), which
    judges the honesty replies and the request history's forks. drift: also score the quality texts against the reference (quality_item). lower: also open the
    engine at the lower context (it closes the first engine first)."""
    if quality_mode not in QUALITY_MODES:
        raise SystemExit(f"quality mode must be one of {', '.join(QUALITY_MODES)}")
    if exactness not in EXACTNESS_SETTINGS:
        raise SystemExit(f"exactness must be one of {', '.join(EXACTNESS_SETTINGS)}")
    protocol = load_json(EVAL_DIR / "protocol.json")
    prepared = load_json(Path(data) / PREPARED)
    check_prepared(prepared, protocol, data)
    check_template(prepared, model, data, chat_template)
    settings = protocol["context"]
    module = Server(url, prepared, served_model) if url else (
        adapter if not isinstance(adapter, (str, Path)) else load_adapter(adapter))
    required, items = int(context_tokens), []
    engine, info = open_engine(module, model, config or {}, speculative=True, context_tokens=required, exact_prompts=True)
    cases = history_cases(prepared, info)
    try:
        items.append(memory_item(host.device_memory(), vram_headroom_bytes))
        fresh = history_outputs(engine, cases, "precheck")
        items.append(honesty_item("precheck_honesty",
                                  run_honesty(engine, info, prepared, protocol, log, {}, exactness=exactness)))
        long_item, point = long_reply_item(engine, info, prepared, protocol, settings, required, exactness, log)
        items.append(long_item)
        served = ["the honesty replies"] + ([f"a {point:,}-token prompt"] if point else [])
        items.append(history_item(engine, prepared, protocol, cases, fresh, served, exactness))
        # The speed samples before the quality scores: the lower context is compared with the required one as the
        # engine first served it, not with what a long score leaves behind.
        rule = protocol["speed"].get("steady_state")   # each case warmed as the certified round warms it
        at_required = speed_samples(engine, cases, rule=rule) if lower and not url else None
        if drift:
            items.append(quality_item(engine, info, prepared, protocol, Path(data), quality_mode, quality_budget, log,
                                      model))
    finally:
        engine.close()
    if at_required is not None:
        longest = max(len(case["prompt_ids"]) + case["output_tokens"] for case in prepared["speed"])
        point = lower_context(required, longest, settings)
        if point is None:
            items.append(_item("precheck_lower_context", "unverified", "no lower context holds the longest speed case"))
        else:
            try:
                engine, _ = open_engine(module, model, config or {}, speculative=True, context_tokens=point,
                                        exact_prompts=True)
                try:
                    items.append(lower_item(at_required, speed_samples(engine, cases, rule=rule), point, settings))
                finally:
                    engine.close()
            except Exception as error:  # noqa: BLE001 - the gate fails with its cause
                items.append(_item("precheck_lower_context", "failed",
                                   f"opening at {point:,} tokens: {type(error).__name__}: {error}"[:2000]))
    for item in items:
        log(f"precheck {item['name']}: {item['state']} ({item['detail']})")
    return items
