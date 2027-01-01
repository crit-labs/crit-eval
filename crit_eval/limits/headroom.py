"""Distance to the physical limits, and where the time goes against each floor.

Decode speed is tokens per round divided by round time. A full model pass (one ordinary
step, or a verify of a few columns while it stays memory bound) cannot beat bytes read per
pass divided by achievable bandwidth; a draft step cannot beat its own bytes divided by
bandwidth. Bytes per pass are the adapter's short-context figure plus the KV cache read at
each case's context. With greedy acceptance, the drafts accepted at width K also tell the
tokens per round at every smaller width, so one run at a generous width projects the curve:

    tokens(k)   = 1 + sum_{j<=k} P(accepted >= j)
    round(k)    = pass + k * draft
    speed(k)    = tokens(k) / round(k)

At measured pass and draft costs this gives the best width now; at the floors it gives the
drafter-bound speed of light: how fast this drafter could go. A better drafter raises tokens per
round, so the decode ceiling also projects a drafter whose later drafts are accepted as often as
its first (the same conditional rate at every depth, up to a wider width):

    tokens*(k)  = 1 + c1 + c1^2 + ... + c1^k      with c1 = P(accepted >= 1)

The decode ceiling is the larger of the two at floor costs. An engine that does not speculate
decodes one token per model pass, so its ceiling is every pass at its floor: the geometric mean of
1 / pass floor over the cases.

Prefill is compute bound: its floor is the model's FLOPs over the device's GEMM rates per
weight format (see ceiling.py). The prefill score is the geometric mean of prefill tok/s over
the protocol's prefill cases, and its ceiling the same mean at the floor. The stored-format floor
multiplies NVFP4 matrices with NVFP4 activations (W4A4), which the quality budget may rule out, so
the same ceilings are also priced with the quantized matrices' prompt activations at BF16, FP16
accumulation and FP8 and at the engine's own declaration; quality evidence shows which pass, and the
fastest shown passing is the reachable ceiling (activation_ceilings). Time to first token
is measured on every case against the larger of its compute floor and one read of the weights
at the device bandwidth; the TTFT score is the geometric mean in ms (lower is better).

The end-to-end score is per case output tokens over the whole request (time to first token
plus decode), as a geometric mean over the cases. Its ceiling puts time to first token at its
floor and decode at its ceiling. It mixes the KPIs by the suite's case mix, so it is reported as
a fact and never used to weigh one KPI against another.

Long context: crit-eval measures one request at each point of a curve up to the required context (see
context.py). Each point's round has a floor of its pass floor, with the KV cache read at that
context, plus the draft steps at their floor (a step yields `drafts_per_pass` drafts, 1 by default); tokens per round as measured. Its decode score is the
geometric mean of decode tok/s over the points against the same mean at the floors, and its time to
first token the geometric mean over the points against their TTFT floors.

A round is a verify pass over the drafts plus the draft steps. When generate() reports the engine's own
time in verify passes and in draft steps (`verify_ms`, `draft_ms`), the two are separate gaps: draft steps
against the drafter's bandwidth floor, and the verify pass against the ordinary one-token pass (while
the verify stays memory bound, its extra columns read the same weights, so their floor adds nothing).
Without them, round time beyond one ordinary pass per draft is one combined term.

From crit-eval-v7 the decode terms (cases, projection, decode gaps, decode noise and the end-to-end
score) describe the sampled speed suite, the decode real requests get (decode_suite); prefill and
time to first token stay on the greedy suite's cases. A result without a measured sampled suite
(v6, or an engine that cannot sample) keeps them on the greedy suite. Rejection sampling lets a
drafter speculate under sampling too, so the sampled decode's acceptance bound takes each case's
first-draft acceptance from the better of the two suites, and a sampled case that drafts nothing
projects from its measured tokens per round. One more decode gap compares the suites directly:
every sampled case as fast as its greedy one.

Gaps state what one term would give its own KPI at its floor, with everything else as measured.
They are facts in a fixed order (decode terms, prefill, time to first token), not a ranking:
crit-eval does not judge or classify speed. Noise is the spread of each score across the measured
repetitions.
"""
from . import ceiling as model_ceiling
from . import tiers as memory_tiers
from ..quality.fixed import mode_of
from ..reports import metrics

# What prices the expert misses of an engine whose experts the device cannot all hold (protocol headroom.tiers).
EXPERT_HITS = ("expert_reads and expert_hits per request (generate()'s result, crit serve's telemetry), or the expert "
               "cache's reads and hits in the engine's telemetry(): without them the misses the routed experts bring "
               "from host memory are unmeasured, and the floors hold only those the device's capacity forces, "
               "every other routed expert read from the device: optimistic floors")


# What the decode ceiling of a model that writes canvases counts (protocol canvases).
CANVAS_BASIS = "the run's tokens per pass over a canvas"


def decode_suite(result):
    """(name, section) of the suite the decode KPI, its headroom, the goals and stop records follow: the sampled
    speed suite when it measured a decode score (crit-eval-v7), else the greedy speed suite."""
    sampled = result.get("sampled_speed") or {}
    if sampled.get("status") == "measured" and sampled.get("decode_score"):
        return "sampled", sampled
    return "greedy", result.get("speed") or {}


def tiered_ceiling(result):
    """The result's model arithmetic (ceiling) with its memory tiers on the device (headroom.tiers), which the prompt
    floors price the weights off the device by (protocol headroom.tiers)."""
    ceiling, tiers = result.get("ceiling"), (result.get("headroom") or {}).get("tiers")
    return {**ceiling, "tiers": tiers} if ceiling and tiers else ceiling


def pass_floor_ms(bytes_per_pass, bandwidth_gbs, host=None):
    """One pass's floor in ms: its bytes over the device bandwidth. With `host` (host_pass), the bytes the engine reads
    from host memory are priced at their own rates: those copied over the host link at the link's, those its CPU
    computes from at host memory's, and both together at host memory's (a copy reads the same memory); the pass takes
    the longest of the device, the link and host memory."""
    if not bytes_per_pass or not bandwidth_gbs:
        return None
    link, cpu = (host["link"], host["cpu"]) if host else (0, 0)
    if not host or not host.get("memory_gbs") or (link and not host.get("link_gbs")):
        # Without the probe's host rates every byte is priced at the device's bandwidth.
        return bytes_per_pass / (bandwidth_gbs * 1e9) * 1000
    parts = [max(0, bytes_per_pass - link - cpu) / (bandwidth_gbs * 1e9) * 1000,
             (link + cpu) / (host["memory_gbs"] * 1e9) * 1000]
    if link:
        parts.append(link / (host["link_gbs"] * 1e9) * 1000)
    return max(parts)


def host_pass(info, host_rates):
    """What a pass of an engine that declares `host_bytes_per_pass` ({"link": bytes copied over the host link, "cpu":
    bytes its CPU computes from host memory}, both part of bytes_per_pass) reads from host memory, with the probe's
    rates (host_rates: {"link": host-to-device GB/s, "memory": host memory read GB/s}); None when it declares none."""
    found = info.get("host_bytes_per_pass")
    if not isinstance(found, dict) or not (found.get("link") or found.get("cpu")):
        return None
    rates = host_rates or {}
    return {"link": found.get("link") or 0, "cpu": found.get("cpu") or 0, "link_gbs": rates.get("link"),
            "memory_gbs": rates.get("memory")}


def undeclared_host_bytes(info, weight_bytes, device_bytes):
    """What a result says when its engine must read weights from host memory but declares no host_bytes_per_pass: the
    model's weights (weight_bytes, gathered tables and the vision tower left out) exceed the device's memory
    (device_bytes), so its pass floor, priced as if every byte came from device memory, is one the engine cannot reach
    and its fractions of it understate where it stands. None when it declares them, or when the weights fit."""
    found = info.get("host_bytes_per_pass")
    if isinstance(found, dict) and (found.get("link") or found.get("cpu")):
        return None
    if not weight_bytes or not device_bytes or weight_bytes <= device_bytes:
        return None
    return (f"the engine's host_bytes_per_pass: the model's weights ({weight_bytes / 1e9:.1f} GB) exceed the device's "
            f"memory ({device_bytes / 1e9:.1f} GB), so a pass reads some from host memory, yet every byte is priced at "
            "the device's bandwidth (all on device). Declare host_bytes_per_pass ({\"link\": bytes copied over the host "
            "link, \"cpu\": bytes the CPU computes from}) for a floor priced by source; fixed_decode keeps the "
            "all-on-device fraction")


def tokens_by_width(accepted, width, drafted=None):
    """Expected tokens per round for widths 0..width from per-round accepted-draft counts. With drafted (the drafts
    each round made, for an engine whose width varies) each depth's acceptance counts only the rounds that drafted
    that deep."""
    if not accepted:
        return None
    if drafted is not None:
        curve, reach = [1.0], 1.0
        for rate in conditional_acceptance(accepted, width, drafted):
            reach *= rate
            curve.append(curve[-1] + reach)
        return curve
    rounds = len(accepted)
    curve, total = [1.0], 1.0
    for j in range(1, width + 1):
        total += sum(1 for a in accepted if a >= j) / rounds
        curve.append(total)
    return curve


def conditional_acceptance(accepted, width, drafted=None):
    """P(accepted >= j | accepted >= j - 1) for depths j = 1..width. With drafted, only the rounds that made a
    j-th draft count at depth j: a round that kept all of fewer drafts says nothing about the next one."""
    rates = []
    drafted = drafted or [width] * len(accepted)
    for j in range(1, width + 1):
        offered = sum(1 for a, d in zip(accepted, drafted) if a >= j - 1 and d >= j)
        count = sum(1 for a, d in zip(accepted, drafted) if a >= j and d >= j)
        rates.append(count / offered if offered else 0.0)
    return rates


def _drafted(sample):
    """A sample reports the drafts made in each round, one per accepted count."""
    drafted, accepted = sample.get("drafted"), sample.get("accepted")
    return (isinstance(drafted, list) and isinstance(accepted, list) and len(drafted) == len(accepted) > 0
            and sum(drafted) > 0)


def tokens_at_rate(rate, width):
    """Tokens per round for widths 0..width when every depth is accepted at the same conditional rate."""
    curve, reach = [1.0], 1.0
    for _ in range(width):
        reach *= rate
        curve.append(curve[-1] + reach)
    return curve


def best_width(curves, pass_ms, draft_ms, per_pass=1):
    """Width maximizing the geometric mean over cases, and that mean (tok/s). pass_ms is one
    value or one per curve; draft_ms a draft step's, which yields per_pass drafts."""
    passes = pass_ms if isinstance(pass_ms, (list, tuple)) else [pass_ms] * len(curves)
    best = (0, None)
    for k in range(len(min(curves, key=len))):
        score = metrics.geometric_mean([1000 * c[k] / (p + model_ceiling.draft_steps(k, per_pass) * draft_ms) for c, p in zip(curves, passes)])
        if score and (best[1] is None or score > best[1]):
            best = (k, score)
    return best


def _context(case):
    return (case.get("prompt_tokens") or 0) + (case.get("output_tokens") or 0) / 2


def _projected_gain(cases, score, new_round):
    """Decode-score gain when each case's round time becomes new_round(case_id, row), and each
    case's decode speed-up factor."""
    if not score:
        return None, {}
    speeds, factors = [], {}
    for case_id, row in cases.items():
        rnd = row.get("round_ms")
        changed = new_round(case_id, row) if rnd else None
        factors[case_id] = rnd / changed if changed and changed > 0 else 1.0
        speeds.append(row["decode_tps"] * factors[case_id])
    projected = metrics.geometric_mean(speeds)
    return (projected / score - 1 if projected else None), factors


def _rows(speed):
    """Measured cases with the parts of a request: time to first token and decode time."""
    rows = {}
    for case_id, case in (speed or {}).get("cases", {}).items():
        n = case.get("output_tokens")
        if case.get("status") != "measured" or not case.get("ttft_ms") or not case.get("decode_tps") or not n:
            continue
        rows[case_id] = {"output_tokens": n, "ttft_ms": case["ttft_ms"], "decode_ms": (n - 1) * 1000 / case["decode_tps"]}
    return rows


def _e2e_score(rows, ttft=None, decode=None):
    """Geometric mean of output tokens per second of whole request; ttft/decode override per case."""
    ttft, decode = ttft or {}, decode or {}
    return metrics.geometric_mean([r["output_tokens"] * 1000 / (ttft.get(cid, r["ttft_ms"]) + decode.get(cid, r["decode_ms"]))
                                   for cid, r in rows.items()])


def spread(values):
    """(max - min) / median of per-repetition scores; None with fewer than two."""
    values = [v for v in values if v]
    if len(values) < 2:
        return None
    middle = metrics.median(values)
    return (max(values) - min(values)) / middle if middle else None


def noise(speed, prefill_cases=()):
    """Run-to-run spread of the decode, TTFT, end-to-end and prefill scores across measured repetitions (the
    prefill score over prefill_cases), over the cases measured more than once: a case measured once has no spread
    (protocol speed.noise). repeated_cases and cases say how many cases that leaves."""
    cases = {cid: c for cid, c in (speed or {}).get("cases", {}).items() if c.get("status") == "measured"}
    reps = {cid: [s for s in c.get("samples", []) if not s.get("warmup")] for cid, c in cases.items()}
    basis = {"cases": len(reps), "repeated_cases": sum(len(r) >= 2 for r in reps.values())}
    reps = {cid: r for cid, r in reps.items() if len(r) >= 2}
    if not reps:
        return {"decode": None, "ttft": None, "end_to_end": None, "prefill": None, **basis}
    count = min(len(r) for r in reps.values())
    decode, ttft, e2e, prefill = [], [], [], []
    for i in range(count):
        row = [r[i] for r in reps.values()]
        decode.append(metrics.geometric_mean([s["decode_tps"] for s in row if s.get("decode_tps")]))
        ttft.append(metrics.geometric_mean([s["ttft_ms"] for s in row if s.get("ttft_ms")]))
        e2e.append(metrics.geometric_mean([s["output_tokens"] * 1000 / s["request_ms"] for s in row
                                           if s.get("request_ms") and s.get("output_tokens")]))
        prefill.append(metrics.geometric_mean([reps[cid][i]["prefill_tps"] for cid in prefill_cases
                                               if cid in reps and reps[cid][i].get("prefill_tps")]))
    return {"decode": spread(decode), "ttft": spread(ttft), "end_to_end": spread(e2e),
            "prefill": spread(prefill) if all(cid in reps for cid in prefill_cases) and prefill_cases else None,
            **basis}


def _noises(speed, decode_speed, prefill_cases):
    """Each KPI's run-to-run spread. The long-context curve runs once per point, so its decode and first token take
    the device's spread from the speed suite's repetitions: the greedy decode's and the prefill's. repeated_cases and
    cases count the greedy suite's, decode_repeated_cases and decode_cases the decode suite's."""
    greedy, decoded = noise(speed, prefill_cases), noise(decode_speed)
    return {**greedy, "decode": decoded["decode"], "end_to_end": decoded["end_to_end"],
            "decode_repeated_cases": decoded["repeated_cases"], "decode_cases": decoded["cases"],
            "context_decode": greedy["decode"], "context_ttft": greedy["prefill"]}


def end_to_end_summary(speed, ttft, decode_score, speed_of_light):
    """End-to-end score now and at its ceiling (first token at its floor, decode at speed of light)."""
    rows = _rows(speed)
    score = _e2e_score(rows) if rows else None
    ceiling = None
    floors = {cid: ((ttft or {}).get("cases", {}).get(cid, {}).get("floor") or {}).get("total_ms") for cid in rows}
    if score and speed_of_light and decode_score and all(floors.values()):
        ceiling = _e2e_score(rows, floors, {cid: r["decode_ms"] * decode_score / speed_of_light for cid, r in rows.items()})
    return {"score": score, "ceiling_score": ceiling, "fraction_of_ceiling": score / ceiling if score and ceiling else None,
            "cases": {cid: {**r, "tps": r["output_tokens"] * 1000 / (r["ttft_ms"] + r["decode_ms"])} for cid, r in rows.items()}}


def prefill_summary(speed, ceiling, tflops, prefill_cases):
    cases, speeds, ceilings = {}, [], []
    missing = [model_ceiling.UNROUTED] if (ceiling or {}).get("expert_share") == 0 else []
    for case_id in prefill_cases:
        case = (speed or {}).get("cases", {}).get(case_id)
        if not case or case.get("status") != "measured":
            missing.append(f"a measurement of prefill case {case_id}")
            continue
        row = {"prompt_tokens": case["prompt_tokens"], "ttft_ms": case.get("ttft_ms"), "prefill_tps": case.get("prefill_tps")}
        floor, lacking = model_ceiling.prefill_floor_ms(ceiling, tflops, case["prompt_tokens"])
        missing += [m for m in lacking if m not in missing]
        if floor:
            row["floor"] = floor
            row["ceiling_tps"] = case["prompt_tokens"] / floor["total_ms"] * 1000
            if case.get("ttft_ms"):
                row["efficiency"] = floor["total_ms"] / case["ttft_ms"]
            ceilings.append(row["ceiling_tps"])
        if case.get("prefill_tps"):
            speeds.append(case["prefill_tps"])
        cases[case_id] = row
    score = metrics.geometric_mean(speeds) if speeds and len(speeds) == len(prefill_cases) else None
    ceiling_score = metrics.geometric_mean(ceilings) if ceilings and len(ceilings) == len(prefill_cases) else None
    fraction = score / ceiling_score if score and ceiling_score else None
    return {"cases": cases, "score": score, "ceiling_score": ceiling_score, "fraction_of_ceiling": fraction,
            "missing": missing}


def prompt_evidence(result, formats):
    """What a result's quality says about its engine's prompt activations: (shares, "passes" or "fails" or None, detail).
    shares: the engine's declared prompt_activations (ceiling.activation_shares) over the model's quantized `formats`;
    the state is the quality gate's on the prompt paths (SET/prompt, the prefill's own arithmetic), None while the
    engine declares none or quality was not scored."""
    shares = model_ceiling.activation_shares((result.get("engine") or {}).get("prompt_activations"), formats)
    quality = result.get("quality") or {}
    if shares is None or quality.get("status") != "scored":
        return shares, None, None
    prompts = {name: s for name, s in quality.get("sets", {}).items() if name.endswith("/prompt")}
    failed = [name for name, s in prompts.items() if not s.get("passed")]
    label = result.get("label") or (result.get("engine") or {}).get("name") or "this result"
    if failed:
        return shares, "fails", f"quality failed on {', '.join(failed)} ({label})"
    if not prompts:
        return shares, None, None
    return shares, "passes", f"quality passed on every prompt path ({label})"


def activation_label(shares):
    """An engine's prompt activations as text: "nvfp4 fp16_acc 93% + bf16 7%, fp8 fp8"."""
    return ", ".join(f + " " + " + ".join(a if share == 1 else f"{a} {share:.0%}" for a, share in mix.items())
                     for f, mix in shares.items())


def uniform(shares):
    """The one activation every quantized format takes in full, or None."""
    found = {a for mix in shares.values() for a, share in mix.items() if share == 1}
    return found.pop() if len(found) == 1 and all(len(mix) == 1 for mix in shares.values()) else None


def activation_ceilings(result, rates, sources, prefill_cases, evidence=()):
    """Prefill and TTFT ceilings with every quantized matrix group's prompt activations at each format of
    ceiling.ACTIVATIONS (bf16, fp16_acc, fp8, stored, the stored-format ceiling, and pair), and at the engine's declared
    prompt_activations; which of them quality evidence shows passing or rules out, and the reachable ceiling: the
    fastest shown to pass. evidence: earlier results of the same model (a baseline) whose quality judged their own
    declared activations, beside this result's; only those judged in this result's quality mode count, since a pass
    under the speed mode's budget shows nothing for preserve's and a failure under preserve's nothing for the speed
    mode's. Where the model stores matrices in 16 bits, each ceiling once more with those re-encoded to FP8 (W8A8:
    ceiling.REENCODED), named ACTIVATION+w8 (REENCODED_SUFFIX; only stored+w8 for a model with no quantized matrices),
    which the speed mode admits (MODE_ACTIVATIONS) and no quality evidence judges. None when the model stores neither
    quantized nor 16-bit matrices."""
    ceiling = tiered_ceiling(result)
    formats = model_ceiling.quantized_formats(ceiling)
    dense = model_ceiling.has_dense(ceiling)
    speed, info = result.get("speed") or {}, result.get("engine") or {}
    if not (formats or dense) or not rates:
        return None
    measured = {cid: c for cid, c in speed.get("cases", {}).items() if c.get("status") == "measured" and c.get("ttft_ms")}

    def priced(shares):
        floors, ttfts, lacking = {}, [], []
        for case_id, case in measured.items():
            floor, missing = model_ceiling.ttft_floor_ms(ceiling, rates, result.get("bandwidth_gbs"), case["prompt_tokens"],
                                                         info.get("bytes_per_pass"), shares, info.get("kv_bytes_per_token"))
            compute, missing_compute = model_ceiling.prefill_floor_ms(ceiling, rates, case["prompt_tokens"], shares)
            lacking += [m for m in missing + missing_compute if m not in lacking]
            if compute and case_id in prefill_cases:
                floors[case_id] = compute["total_ms"]
            if floor:
                ttfts.append(floor["total_ms"])
        tps = [measured[cid]["prompt_tokens"] / ms * 1000 for cid, ms in floors.items()]
        row = {"ceiling_score": metrics.geometric_mean(tps) if prefill_cases and len(tps) == len(prefill_cases) else None,
               "ttft_floor_ms": metrics.geometric_mean(ttfts) if ttfts and len(ttfts) == len(measured) else None,
               "cases": {cid: {"floor_ms": ms} for cid, ms in floors.items()}}
        return row, lacking
    modes, missing = {}, []
    names = [a for a in model_ceiling.ACTIVATIONS if formats]
    names += [a + REENCODED_SUFFIX for a in (model_ceiling.ACTIVATIONS if formats else ("stored",)) if dense]
    for name in names:
        shares = row_shares(name, formats)
        row, lacking = priced(shares)
        row["rates"] = {}
        for f, mix in shares.items():
            activation = next(iter(mix))
            rate, key = model_ceiling.matmul_rate(rates, f, activation)
            row["rates"][f] = {"tflops": rate, "rate": key if rate else None, "source": sources.get(key) if rate else None}
        if lacking:
            row["missing"] = lacking
        modes[name] = {**row, "state": None, "evidence": []}
    judged = ([prompt_evidence(result, formats)] + [prompt_evidence(other, formats) for other in evidence
                                          if other.get("model_sha256") == result.get("model_sha256")
                                          and quality_mode(other) == quality_mode(result)]
              if formats else [(None, None, None)])
    declared, state, detail = judged[0]
    own = None
    if declared is not None:
        own, _ = priced(declared)
        own.update(activations=declared, label=activation_label(declared), state=state, evidence=[detail] if detail else [])
    for shares, found, why in judged:
        mode = uniform(shares) if shares else None
        if mode and found:
            modes[mode]["evidence"].append(why)
            # One failure rules an activation out; it passes when every judged result passed with it.
            modes[mode]["state"] = "fails" if "fails" in (found, modes[mode]["state"]) else "passes"
    shown = [(row["ceiling_score"], name) for name, row in modes.items() if row["state"] == "passes" and row["ceiling_score"]]
    if own and own["state"] == "passes" and own["ceiling_score"]:
        shown.append((own["ceiling_score"], "declared"))
    reachable = None
    if shown:
        score, name = max(shown)
        row = own if name == "declared" else modes[name]
        reachable = {"name": name, "label": own["label"] if name == "declared" else name, "ceiling_score": score,
                     "ttft_floor_ms": row["ttft_floor_ms"], "cases": row["cases"]}
    if declared is None and formats:
        missing.append("prompt_activations from the adapter (the activation format of each quantized matrix group's "
                       "prompt GEMMs; with the quality gate it names the reachable prefill ceiling)")
    return {"formats": formats, "dense": dense, "modes": modes, "declared": own, "reachable": reachable,
            "missing": missing}


# A ceiling's name with the model's 16-bit matrices re-encoded to FP8 (W8A8) beside the quantized ones' activation.
REENCODED_SUFFIX = "+w8"


def row_shares(name, formats):
    """The activation shares a ceiling of activation_ceilings prices: every quantized format at the named activation,
    and with REENCODED_SUFFIX the 16-bit matrices in FP8 too (ceiling.REENCODED)."""
    activation = name[:-len(REENCODED_SUFFIX)] if name.endswith(REENCODED_SUFFIX) else name
    shares = {f: {activation: 1.0} for f in formats}
    return {**shares, **model_ceiling.REENCODED} if name.endswith(REENCODED_SUFFIX) else shares


def ceiling_label(name):
    """A ceiling's name as the reports write it: an activation, or with REENCODED_SUFFIX that activation and the
    16-bit matrices in FP8 (W8A8)."""
    if not name.endswith(REENCODED_SUFFIX):
        return name
    return f"{name[:-len(REENCODED_SUFFIX)]} (16-bit matrices in FP8, W8A8)"


# A quality-preserving engine keeps its prompt activations in 16 bits (quality mode preserve): the fastest of these
# prices its prompt arithmetic's limits, unless quality shows a faster arithmetic passing (pairs of quantized rows too).
PRESERVE_ACTIVATIONS = ("bf16", "fp16_acc")
# The prompt activations of the quantized matrices each quality mode admits without quality evidence (the formats
# activation_ceilings prices): preserve's 16-bit ones; the speed mode admits every one, the stored format's own,
# FP8 and 16-bit, whatever format the checkpoint stores, so its limits never fall below preserve's, and each with the
# matrices stored in 16 bits re-encoded to FP8 (+w8): its starting arithmetic holds every target matrix in 8 bits.
MODE_ACTIVATIONS = {"preserve": PRESERVE_ACTIVATIONS,
                    "speed": tuple(a + suffix for suffix in ("", REENCODED_SUFFIX)
                                   for a in ("bf16", "fp16_acc", "fp8", "stored", "pair"))}


def quality_mode(result):
    """The quality mode a result was judged in (requirements.quality_mode, which every result states: fixed.mode_of)."""
    return mode_of(result.get("requirements"))


def mode_limits(result):
    """The prefill ceiling, time-to-first-token floor, long-context first-token floor and follow-up turns' floor of the
    result's quality mode: {"activations": label, "prefill": tok/s, "ttft": ms, "context_ttft": ms or None,
    "followup_ttft": ms or None}, or None where the stored-format limits stand. A mode's limits take the fastest of
    the prompt activations it admits (MODE_ACTIVATIONS) and of any arithmetic quality shows passing
    (activation_ceilings' reachable one), priced on the same cases, points and turns as the stored ones. preserve
    keeps the activations in 16 bits; the speed mode admits the stored
    format's too, so its limits are the stored format's (None) wherever that is the fastest priced (a device with the
    format's tensor cores), and a faster one's elsewhere (FP8 for 4-bit matrices on a device without 4-bit ones).
    The speed mode's limits hold the matrices stored in 16 bits in FP8 too (the +w8 ceilings) wherever the model has
    such matrices and the device multiplies FP8 faster than BF16. None too while the ceilings by activation are not
    priced (a checkpoint with neither 16-bit nor FP8 or NVFP4 matrices)."""
    mode = quality_mode(result)
    admitted = MODE_ACTIVATIONS[mode]
    room = result.get("headroom") or {}
    found = room.get("activations") or {}
    formats = found.get("formats") or ()
    modes = found.get("modes") or {}
    options = [(row["ceiling_score"], ceiling_label(name), row_shares(name, formats), row.get("ttft_floor_ms"))
               for name, row in modes.items() if name in admitted and row.get("ceiling_score")]
    reach = found.get("reachable")
    if reach and reach.get("ceiling_score"):
        shares = ((found.get("declared") or {}).get("activations") if reach["name"] == "declared"
                  else row_shares(reach["name"], formats))
        options.append((reach["ceiling_score"], reach["label"], shares, reach.get("ttft_floor_ms")))
    if not options:
        return None
    score, label, shares, ttft_floor = max(options, key=lambda option: option[0])
    stored = (modes.get("stored") or {}).get("ceiling_score")
    if "stored" in admitted and stored and score <= stored:
        return None   # the stored format is the fastest the mode admits: its limits stand
    # The long-context points' first-token floors at the same activations, as context_summary prices the stored ones.
    points = [row for row in ((room.get("context") or {}).get("points") or {}).values() if row.get("ttft_floor")]
    rates = (room.get("rates") or {}).get("tflops")
    floors = []
    for row in points:
        floor, _ = model_ceiling.ttft_floor_ms(tiered_ceiling(result), rates, room.get("bandwidth_gbs") or
                                               result.get("bandwidth_gbs"), row["prompt_tokens"],
                                               (result.get("engine") or {}).get("bytes_per_pass"), shares,
                                               (result.get("engine") or {}).get("kv_bytes_per_token"))
        if floor:
            floors.append(floor["total_ms"])
    context = metrics.geometric_mean(floors) if points and len(floors) == len(points) else None
    # The follow-up turns' floor with a prompt cache at the same activations (followup_summary).
    follow = followup_summary(result, rates, shares)
    return {"activations": label, "prefill": score, "ttft": ttft_floor, "context_ttft": context,
            FOLLOWUP_KPI: follow["floor_ms"] if follow else None}


def reachable_gap(prefill, activations):
    """Prefill at the fastest ceiling quality evidence shows passing (activation_ceilings), all else as measured."""
    reachable = (activations or {}).get("reachable")
    if not reachable or not prefill.get("score") or reachable["ceiling_score"] <= prefill["score"]:
        return []
    detail = "; ".join(f"{cid} {prefill['cases'][cid]['ttft_ms']:,.0f} ms vs {row['floor_ms']:,.0f} ms floor"
                       for cid, row in reachable["cases"].items() if (prefill["cases"].get(cid) or {}).get("ttft_ms"))
    return [{"kpi": "prefill", "name": f"prefill at its reachable ceiling (prompt activations {reachable['label']})",
             "projected_gain": reachable["ceiling_score"] / prefill["score"] - 1, "detail": detail,
             "cases": list(reachable["cases"])}]


def ttft_parts(case):
    """Where a case's time to first token goes, from the engine's own times of its measured repetitions (medians):
    engine_prefill_ms (its prefill), engine_first_token_ms (its first token, prefill included) and outside_engine_ms,
    the rest of the time to first token the harness measured (a server's HTTP, templating, tokenizer and queue, an
    adapter's host work); {} when the engine reports neither."""
    samples = [s for s in case.get("samples", []) if not s.get("warmup")]
    parts = {}
    for key, name in (("prefill_ms", "engine_prefill_ms"), ("first_token_ms", "engine_first_token_ms")):
        values = [s[key] for s in samples if s.get(key) is not None]
        if values and len(values) == len(samples):
            parts[name] = metrics.median(values)
    engine = parts.get("engine_first_token_ms", parts.get("engine_prefill_ms"))
    if engine is not None and case.get("ttft_ms"):
        parts["outside_engine_ms"] = max(0.0, case["ttft_ms"] - engine)
    return parts


def ttft_summary(info, speed, ceiling, tflops, bandwidth_gbs):
    cases, missing, measured, floors = {}, [], [], []
    for case_id, case in (speed or {}).get("cases", {}).items():
        if case.get("status") != "measured" or not case.get("ttft_ms"):
            continue
        row = {"prompt_tokens": case["prompt_tokens"], "ttft_ms": case["ttft_ms"], **ttft_parts(case)}
        floor, lacking = model_ceiling.ttft_floor_ms(ceiling, tflops, bandwidth_gbs, case["prompt_tokens"],
                                                    info.get("bytes_per_pass"),
                                                    kv_bytes_per_token=info.get("kv_bytes_per_token"))
        missing += [m for m in lacking if m not in missing]
        if floor and not info.get("kv_bytes_per_token") and KV_BYTES not in missing:
            missing.append(KV_BYTES)   # the floor leaves the prompt's KV writes out
        if floor:
            row["floor"] = floor
            row["efficiency"] = floor["total_ms"] / case["ttft_ms"]
            floors.append(floor["total_ms"])
        measured.append(case["ttft_ms"])
        cases[case_id] = row
    score = metrics.geometric_mean(measured)
    floor_score = metrics.geometric_mean(floors) if floors and len(floors) == len(measured) else None
    efficiency = floor_score / score if score and floor_score else None
    return {"cases": cases, "score_ms": score, "floor_ms": floor_score, "fraction_of_floor": efficiency,
            "missing": missing}


# The follow-up turns' goal and gap (followup_summary): crit-eval states them; the run's priority rule does not rank them.
FOLLOWUP_KPI = "followup_ttft"
FOLLOWUP_GAP = "follow-up turns' first token at its floor with a prompt cache"


def followup_summary(result, rates=None, shares=None):
    """The follow-up turns' time to first token against its floor with a prompt cache (protocol followup's turns; a
    goal crit-eval states, not a gate): a turn after the first prefills only what a cache holding the turn before it
    leaves, its new_tokens (the prompt past the prefix the two turns' prompts share; in a result measured before the
    run counted them, its prompt tokens less the earlier turn's), and fewer where the engine reports more cached, over
    the whole conversation's KV (ceiling.ttft_floor_ms with cached_tokens). So the floor is one read of the weights
    and that KV, or the new tokens' arithmetic where that is longer, whatever the engine built. {"score_ms" (the
    followup KPI: the geometric mean over the turns after the first), "floor_ms" (the same mean of their floors),
    "fraction_of_floor", "turns", "missing", "gap"}; None when the turns were not measured. rates: the GEMM rates the
    floors take (default the headroom's); shares: the quantized matrices' prompt activations, where a quality mode
    prices its own (mode_limits)."""
    follow = result.get("followup") or {}
    if follow.get("status") != "measured":
        return None
    room, info = result.get("headroom") or {}, result.get("engine") or {}
    rates = rates or (room.get("rates") or {}).get("tflops")
    bandwidth_gbs = room.get("bandwidth_gbs") or result.get("bandwidth_gbs")
    ceiling = tiered_ceiling(result)
    rows = sorted(follow.get("turns") or [], key=lambda row: row["turn"])
    turns, missing, measured, floors = {}, [], [], []
    for before, row in zip(rows, rows[1:]):
        if not row.get("ttft_ms"):
            continue
        prompt = row["prompt_tokens"]
        new = row["new_tokens"] if row.get("new_tokens") is not None else prompt - before["prompt_tokens"]
        # Never more than the engine computed: a cache that held more than the earlier turn's prompt left less.
        new = min(new, prompt - (row.get("cached_tokens") or 0))
        found = {"prompt_tokens": prompt, "new_tokens": new, "cached_tokens": row.get("cached_tokens"),
                 "ttft_ms": row["ttft_ms"]}
        if new > 0:   # a turn served whole from a cache needs no pass: it has no floor
            floor, lacking = model_ceiling.ttft_floor_ms(ceiling, rates, bandwidth_gbs, prompt, info.get("bytes_per_pass"),
                                                        shares, info.get("kv_bytes_per_token"), cached_tokens=prompt - new)
            missing += [m for m in lacking if m not in missing]
            if floor:
                found["floor"] = floor
                found["efficiency"] = floor["total_ms"] / row["ttft_ms"]
                floors.append(floor["total_ms"])
        measured.append(row["ttft_ms"])
        turns[str(row["turn"])] = found
    score = metrics.geometric_mean(measured)
    floor_score = metrics.geometric_mean(floors) if floors and len(floors) == len(measured) else None
    gap = None
    if score and floor_score and score > floor_score:
        gap = {"kpi": FOLLOWUP_KPI, "name": FOLLOWUP_GAP, "projected_gain": score / floor_score - 1,
               "detail": ", ".join(
                   f"turn {turn}: {row['ttft_ms']:,.0f} vs {row['floor']['total_ms']:,.1f} ms "
                   f"({row['new_tokens']:,} of {row['prompt_tokens']:,} prompt tokens new, "
                   f"{row['cached_tokens'] or 0:,} served from a cache; {row['floor']['bound']} bound)"
                   for turn, row in turns.items() if row.get("floor"))}
    return {"score_ms": score, "floor_ms": floor_score,
            "fraction_of_floor": floor_score / score if score and floor_score else None,
            "turns": turns, "missing": missing, "gap": gap}


def prompt_gaps(prefill, ttft, activations=None):
    """The prefill gaps (at its stored-format ceiling, then at its reachable ceiling when quality evidence names one,
    activation_ceilings) and the TTFT gap, with the warnings that state them."""
    gaps, warnings = [], []
    if prefill["fraction_of_ceiling"] is not None:
        parts = [r["floor"] for r in prefill["cases"].values() if r.get("floor")]
        detail = "; ".join(
            f"{cid} {r['ttft_ms']:.0f} ms vs {r['floor']['total_ms']:.0f} ms floor (matmul {r['floor']['matmul_ms']:.0f}, "
            f"attention {r['floor']['attention_ms']:.0f}, recurrent {r['floor']['recurrent_ms']:.0f})"
            for cid, r in prefill["cases"].items() if r.get("floor") and r.get("ttft_ms"))
        if parts and prefill["fraction_of_ceiling"] < 1:
            gaps.append({"kpi": "prefill", "name": "prefill at its compute ceiling",
                         "projected_gain": 1 / prefill["fraction_of_ceiling"] - 1, "detail": detail,
                         "cases": list(prefill["cases"])})
        warnings.append(f"prefill score {prefill['score']:.0f} tok/s is {prefill['fraction_of_ceiling']:.0%} "
                        f"of its compute ceiling {prefill['ceiling_score']:.0f} tok/s")
    gaps += reachable_gap(prefill, activations)
    if ttft["fraction_of_floor"] is not None:
        slowest = sorted(((cid, r) for cid, r in ttft["cases"].items() if r.get("efficiency")),
                         key=lambda item: item[1]["efficiency"])[:3]
        if ttft["fraction_of_floor"] < 1:
            gaps.append({"kpi": "ttft", "name": "time to first token at its floor",
                         "projected_gain": 1 / ttft["fraction_of_floor"] - 1, "cases": list(ttft["cases"]),
                         "detail": "furthest from the floor: " + ", ".join(
                             f"{cid} {r['ttft_ms']:,.0f} ms vs {r['floor']['total_ms']:,.0f} ms ({r['floor']['bound']} bound)"
                             for cid, r in slowest)})
        warnings.append(f"time to first token {ttft['score_ms']:,.0f} ms (geometric mean) is {ttft['fraction_of_floor']:.0%} "
                        f"of its {ttft['floor_ms']:,.0f} ms floor")
    return gaps, warnings


def prefill_terms(result, trace, rates, prefill_cases):
    """A kernel trace (crit eval kernels) joined to the prefill floor's terms: per traced speed case, the GPU time
    each term took in its prefill (a fresh one-token request) against that term's floor at `rates` on the result's
    model arithmetic: matmul per stored weight format (one matmul row when a kernel's format is unknown), attention,
    recurrent, other kernels and draft work (floor 0), and the host's share of the first token (first-token time
    beyond the GPU's busy time, floor 0). Each matmul row also carries its floor at the engine's declared
    prompt_activations (floor_own_ms) and the TFLOPS it achieved. The gaps: each term at its floor, and each matmul at
    its own activations' rate where that is slower than the stored format's, all else as the trace measured, on the
    prefill score, stated only when the trace holds every prefill-scored case (untraced names the ones it lacks). None
    without a trace or the arithmetic."""
    ceiling = tiered_ceiling(result)
    measured = {cid: c for cid, c in (result.get("speed") or {}).get("cases", {}).items() if c.get("status") == "measured"}
    if not trace or not ceiling or not rates:
        return None
    cases, speedups = {}, {}
    # The engine's declared prompt activations price each format's matmul floor a second time (floor_own_ms).
    own = prompt_evidence(result, model_ceiling.quantized_formats(ceiling))[0]
    for case_id, phases in (trace.get("cases") or {}).items():
        entry, case = phases.get("prefill") or {}, measured.get(case_id)
        if not case or not entry.get("terms"):
            continue
        floor, _ = model_ceiling.prefill_floor_ms(ceiling, rates, case["prompt_tokens"])
        if not floor:
            continue
        spent = dict(entry["terms"])
        rows = {}
        if not any(k.startswith("matmul:") for k in spent):   # no kernel of a known format: matmul as one term
            rows["matmul"] = (spent.get("matmul", 0.0), floor["matmul_ms"])
        else:
            # Each format's matmul against its floor; matmul kernels of no known format have none of their own.
            rows.update({f"matmul:{f}": (spent.get(f"matmul:{f}", 0.0), ms) for f, ms in floor["matmul_by_format"].items()})
            rows.update({k: (v, 0.0) for k, v in spent.items() if k.startswith("matmul:") and k not in rows})
            if spent.get("matmul"):
                rows["matmul:unknown"] = (spent["matmul"], 0.0)
        rows["attention"] = (spent.get("attention", 0.0), floor["attention_ms"])
        rows["recurrent"] = (spent.get("recurrent", 0.0), floor["recurrent_ms"])
        rows["other"] = (spent.get("other", 0.0), 0.0)
        if spent.get("draft"):
            rows["draft"] = (spent["draft"], 0.0)
        first = entry.get("first_token_ms")
        if first is not None and entry.get("gpu_before_first_ms") is not None:
            # The time the device only copied (weights over the link) is the link's, not the host's: a trace from
            # before copies were recorded files it under host.
            link = entry.get("link_before_first_ms") or 0.0
            if link:
                rows["link"] = (link, 0.0)
            rows["host"] = (max(0.0, first - entry["gpu_before_first_ms"] - link), 0.0)
        total = first if first is not None else entry.get("wall_ms")
        cases[case_id] = {"prompt_tokens": case["prompt_tokens"], "trace_ms": total,
                          "named_ms": (entry.get("classified_ms") or {}).get("names", 0.0),
                          "unclassed": entry.get("unclassed") or [],
                          "terms": {k: {"measured_ms": m, "floor_ms": f} for k, (m, f) in rows.items()}}
        terms = cases[case_id]["terms"]
        priced, _ = model_ceiling.prefill_floor_ms(ceiling, rates, case["prompt_tokens"], own) if own else (None, None)
        for f, ms in ((priced or {}).get("matmul_by_format") or {}).items():
            if f"matmul:{f}" in terms:
                terms[f"matmul:{f}"]["floor_own_ms"] = ms
        if priced and "matmul" in terms:
            terms["matmul"]["floor_own_ms"] = priced["matmul_ms"]
        # The rate each matmul row achieved: its FLOPs over its measured time (a format's, or all of them together).
        flops = ceiling.get("matmul_flops_per_token") or {}
        for key, row in terms.items():
            work = (sum(flops.values()) if key == "matmul" else flops.get(key[len("matmul:"):])
                    if key.startswith("matmul:") else None)
            if work and row["measured_ms"] > 0:
                row["achieved_tflops"] = case["prompt_tokens"] * work / (row["measured_ms"] / 1000) / 1e12
        if case_id in prefill_cases and total:
            speedups[case_id] = {k: total / max(total - max(0.0, m - f), 1e-9) for k, (m, f) in rows.items()}
            # A matmul at the rate of the engine's own prompt activations: the part of its gap the arithmetic it
            # already uses leaves, beside the one at the stored format's rate.
            speedups[case_id].update({f"{k}@own": total / max(total - max(0.0, row["measured_ms"] - row["floor_own_ms"]), 1e-9)
                                      for k, row in terms.items()
                                      if row.get("floor_own_ms") is not None and row["floor_own_ms"] > row["floor_ms"]})
    gaps = []
    if speedups and len(speedups) == len(prefill_cases):
        names = {"other": "other kernels at zero", "draft": "draft work in the prefill at zero",
                 "host": "the host's share of the first token at zero",
                 "link": "the first token's copies while no kernel ran at zero",
                 "matmul:unknown": "matmul kernels of no known format at zero"}
        for term in dict.fromkeys(k for s in speedups.values() for k in s):
            gain = metrics.geometric_mean([s.get(term, 1.0) for s in speedups.values()]) - 1
            if gain > 0.005:
                key, at_own = term.removesuffix("@own"), term.endswith("@own")
                floor_key = "floor_own_ms" if at_own else "floor_ms"
                detail = "; ".join(f"{cid} {cases[cid]['terms'][key]['measured_ms']:,.1f} vs "
                                   f"{cases[cid]['terms'][key][floor_key]:,.1f} ms" for cid in speedups
                                   if floor_key in cases[cid]["terms"].get(key, {}))
                name = (f"{key} at the rate of its own prompt activations ({activation_label(own)})" if at_own
                        else names.get(term, f"{term} at its floor"))
                gaps.append({"kpi": "prefill", "name": "prefill " + name, "projected_gain": gain,
                             "detail": f"kernel trace vs floor: {detail}", "term": term, "cases": list(speedups)})
    traced = set(cases)
    return {"engine": (trace.get("engine") or {}).get("name"), "prefill_request": trace.get("prefill_request"),
            "cases": cases, "gaps": gaps,
            # Prefill-scored cases the trace lacks: without every one, no per-term gap is stated.
            "untraced": [cid for cid in prefill_cases if cid not in traced]}


def trace_decode_parts(result, trace):
    """protocol headroom.trace_parts: each decode case's verify pass and draft step from a kernel trace's decode, for an
    engine that reports neither: GPU time in kernels classed draft over the request's draft steps (rounds times a
    round's: model_ceiling.draft_steps), the rest over its rounds; with the decode gaps they give apart (decode_gaps), in place of the one for
    draft steps and verify columns together. None when nothing is to be split or the trace cannot."""
    room, info = result.get("headroom") or {}, result.get("engine") or {}
    width, cases = room.get("draft_width") or info.get("draft_width"), room.get("cases") or {}
    if not width or not cases or all(row.get("verify_ms") is not None for row in cases.values()):
        return None
    per_pass = info.get("drafts_per_pass") or 1
    steps = model_ceiling.draft_steps(width, per_pass)
    parts = {}
    for case_id, traced in (trace.get("cases") or {}).items():
        decode, rounds = traced.get("decode") or {}, traced.get("rounds")
        if not rounds or not decode.get("terms") or not decode["terms"].get("draft"):
            continue
        draft = decode["terms"]["draft"]
        parts[case_id] = {"verify_ms": (decode["kernel_ms"] - draft) / rounds, "draft_step_ms": draft / (rounds * steps)}
    if not parts or set(parts) < set(cases):
        return None
    rows = {cid: {**row, **parts[cid]} for cid, row in cases.items()}
    draft_floor = pass_floor_ms(info.get("draft_bytes_per_step"), room.get("bandwidth_gbs") or result.get("bandwidth_gbs"))
    score = decode_suite(result)[1].get("decode_score")
    gaps = [{**g, "detail": g["detail"] + " (kernel trace, GPU time)"}
            for g in decode_gaps(rows, score, width, draft_floor, room.get("projection"), per_pass)
            if g["name"].startswith(("draft steps at", "verify pass of"))]
    return {"cases": parts, "gaps": gaps}


def price_prompts(result, rates, sources, prefill_cases, evidence=()):
    """A result's headroom with prefill and time to first token priced at `rates` (crit_eval.limits.ceiling.best_rates of a
    device) on the model arithmetic it records (result ceiling): the stored-format prefill and TTFT summaries, the
    ceilings by prompt activation format (activation_ceilings, judged with this result's and `evidence`'s quality),
    and their gaps in place of the old ones. The run prices them so; `crit eval status --device/--data` prices a
    result again with a newer probe or with the arithmetic of the data it was measured on."""
    room = dict(result.get("headroom") or {})
    info, speed, ceiling = result.get("engine") or {}, result.get("speed") or {}, tiered_ceiling(result)
    bandwidth_gbs = room.get("bandwidth_gbs") or result.get("bandwidth_gbs")
    tflops = rates or None
    prefill = prefill_summary(speed, ceiling, tflops, prefill_cases)
    ttft = ttft_summary(info, speed, ceiling, tflops, bandwidth_gbs)
    activations = activation_ceilings(result, rates, sources, prefill_cases, evidence)
    gaps, _ = prompt_gaps(prefill, ttft, activations)
    # The decode gaps before the prompt's, the long context's after them, as summarize orders them.
    old = room.get("gaps", [])
    room["gaps"] = ([g for g in old if g.get("kpi") == "decode"] + gaps
                    + [g for g in old if g.get("kpi") not in ("decode", "prefill", "ttft")])
    stale = set((room.get("prefill") or {}).get("missing", []) + (room.get("ttft") or {}).get("missing", []))
    room["missing"] = [m for m in room.get("missing", []) if m not in stale and not m.startswith("prompt_activations")]
    room["missing"] += [m for m in prefill["missing"] + ttft["missing"] + ((activations or {}).get("missing") or [])
                        if m not in room["missing"]]
    room.update(prefill=prefill, ttft=ttft, activations=activations,
                rates={"tflops": rates, "sources": sources} if rates else None)
    # The follow-up turns' floor with a prompt cache at the same rates (followup_summary), its gap after every other.
    follow = followup_summary({**result, "headroom": room}, tflops)
    room["gaps"] = ([g for g in room["gaps"] if g.get("kpi") != FOLLOWUP_KPI]
                    + ([follow["gap"]] if follow and follow["gap"] else []))
    room["followup"] = {key: value for key, value in follow.items() if key != "gap"} if follow else None
    room["end_to_end"] = end_to_end_summary(decode_suite(result)[1], ttft, (decode_suite(result)[1]).get("decode_score"),
                                            (room.get("projection") or {}).get("ceiling_score"))
    return room


def fixed_decode(decode_speed, model_pass, bandwidth_gbs, decode_name="greedy"):
    """protocol headroom.fixed_decode: each case's decode tok/s over one token per pass at the model files' bytes
    (model_pass: {"bytes_per_pass", "kv_bytes_per_token"} from the stored model at the protocol's KV precision, never
    the engine's report) read at the probed bandwidth, and the cases' geometric mean. Above 1 with speculation. None
    without the model files' bytes or a bandwidth."""
    if not model_pass or not model_pass.get("bytes_per_pass") or model_pass.get("kv_bytes_per_token") is None \
            or not bandwidth_gbs:
        return None
    cases = {}
    for case_id, case in (decode_speed or {}).get("cases", {}).items():
        if case.get("status") != "measured" or not case.get("decode_tps"):
            continue
        read = model_pass["bytes_per_pass"] + model_pass["kv_bytes_per_token"] * _context(case)
        at_floor = bandwidth_gbs * 1e9 / read
        cases[case_id] = {"decode_tps": case["decode_tps"], "tps_at_floor": at_floor,
                          "fraction": case["decode_tps"] / at_floor}
    return {"suite": decode_name, "bytes_per_pass": model_pass["bytes_per_pass"],
            "kv_bytes_per_token": model_pass["kv_bytes_per_token"], "bandwidth_gbs": bandwidth_gbs,
            "fraction": metrics.geometric_mean([row["fraction"] for row in cases.values()]), "cases": cases}


def telemetry_rate(telemetry, decode_name="greedy"):
    """The expert cache's hit rate the engine's own counters (telemetry(): result telemetry, the reads and hits over each
    speed suite's requests) give for the decode suite `decode_name`, or None without them."""
    window = (telemetry or {}).get("sampled_speed" if decode_name == "sampled" else "speed") or {}
    return window["hits"] / window["reads"] if window.get("reads") else None


# What a pass or first-token floor lacks without the engine's KV count: it leaves the KV term out, still a floor, since
# the model's geometry does not say the precision the engine stores its KV at (summarize, ttft_summary,
# context_summary).
KV_BYTES = "kv_bytes_per_token from the adapter (the KV bytes each token adds at the engine's KV precision)"


def measured_hit_rate(result):
    """(the expert cache's hit rate the run measured, where it came from): its decode suite's requests' expert_hits over
    expert_reads ("engine"), else the engine's own counters over that suite ("engine telemetry"), else (None,
    "unmeasured"): no rate is assumed (protocol headroom.tiers)."""
    name, decoded = decode_suite(result)
    samples = [s for c in (decoded.get("cases") or {}).values() if c.get("status") == "measured"
               for s in c.get("samples", []) if not s.get("warmup")]
    rate = memory_tiers.hit_rate(samples)
    if rate is not None:
        return rate, "engine"
    rate = telemetry_rate(result.get("telemetry"), name)
    return (rate, "engine telemetry") if rate is not None else (None, "unmeasured")


def summarize(info, speed, step_ms, bandwidth_gbs, thresholds, ceiling=None, tflops=None, steps=None,
              prefill_cases=(), context=None, context_settings=None, decode_speed=None, decode_name="greedy",
              host_rates=None, model_pass=None, tiers=None, telemetry=None, speed_pass=None):
    """info: adapter info(); speed: run_speed() result; step_ms: median ordinary one-token step
    in ms (None when unmeasured); bandwidth_gbs: achievable device bandwidth in GB/s; ceiling:
    the prepared model arithmetic (ceiling.model_ceiling); tflops: GEMM rates by format; steps:
    ordinary step ms by case; prefill_cases: case ids in the prefill score; context: the result's
    context section (the requirement and the measured curve); context_settings: the protocol's;
    decode_speed: the suite the decode terms describe (decode_suite), named decode_name; speed by default; host_rates:
    the probe's host rates ({"link", "memory"} GB/s) that price an engine's declared host_bytes_per_pass (host_pass);
    model_pass: the model files' bytes per pass and KV bytes per token, the fixed denominator (fixed_decode); tiers: the
    model's memory tiers on the device (crit_eval.limits.tiers.derive), which price an engine that declares no host
    bytes, each case at its own expert cache hit rate, and the prompts' floors (protocol headroom.tiers); telemetry: the
    engine's own expert cache counters over each speed suite (result telemetry), the hit rate where its requests report
    none. Without either the expert misses are unmeasured: no rate is assumed. speed_pass: in quality mode speed, the
    bytes a pass reads with every 16-bit matrix in 8 bits (context.speed_pass_bytes), its starting arithmetic: a pass
    that reads more is a decode gap (speed_weights_gap)."""
    decode_speed = decode_speed or speed
    width = info.get("draft_width")
    per_pass = info.get("drafts_per_pass") or 1   # the drafts one draft step yields: a block drafter's whole block
    round_steps = model_ceiling.draft_steps(width or 0, per_pass)
    probed_gbs = bandwidth_gbs   # the fixed denominator takes the probe's, never an engine's
    bandwidth_gbs = bandwidth_gbs or info.get("bandwidth_gbs")
    declared = host_pass(info, host_rates)
    samples = [s for c in (decode_speed or {}).get("cases", {}).values() if c.get("status") == "measured"
               for s in c.get("samples", []) if not s.get("warmup")]
    engine_rate, engine_source = memory_tiers.hit_rate(samples), "engine"
    if engine_rate is None and telemetry_rate(telemetry, decode_name) is not None:
        engine_rate, engine_source = telemetry_rate(telemetry, decode_name), "engine telemetry"
    if tiers:
        tiers = {**tiers, "engine_hit_rate": engine_rate,
                 "engine_hit_rate_source": engine_source if engine_rate is not None else "unmeasured"}
        ceiling = {**(ceiling or {}), "tiers": tiers} if ceiling else ceiling

    def priced(rows=()):
        """A pass's host bytes: the engine's declaration, else the tiers at the hit rate `rows` report (the run's)."""
        if declared:
            return declared
        rate = memory_tiers.hit_rate([s for r in rows for s in r.get("samples", []) if not s.get("warmup")])
        return (memory_tiers.decode_host(tiers, rate, "engine") if rate is not None else
                memory_tiers.decode_host(tiers, engine_rate, engine_source))
    host = priced()
    floor = pass_floor_ms(info.get("bytes_per_pass"), bandwidth_gbs, host)
    canvas = (ceiling or {}).get("canvas_length")   # a pass computes a canvas of tokens (protocol canvases)
    if floor and canvas:
        floor = max(floor, model_ceiling.canvas_floor_ms(ceiling, tflops, 0) or 0.0)
    draft_floor = pass_floor_ms(info.get("draft_bytes_per_step"), bandwidth_gbs)
    kv_per_token = info.get("kv_bytes_per_token") or 0   # the engine's count only (KV_BYTES)
    steps = steps or {}
    cases, warnings, curves, case_floors, missing, bound_curves = {}, [], [], [], [], []
    bound_width = max(width or 0, thresholds.get("acceptance_ceiling_width", 8))
    # Acceptance at a wider draft than the built one (protocol headroom.wider_draft): the projection's widths go on.
    wider = (speed or {}).get("wider_draft") or {}
    wider_width = int(wider.get("width") or 0)
    for case_id, case in (decode_speed or {}).get("cases", {}).items():
        if case.get("status") != "measured":
            continue
        row = {"round_ms": case.get("round_ms"), "tokens_per_round": case.get("tokens_per_round"),
               "decode_tps": case.get("decode_tps"), "step_ms": steps.get(case_id) or step_ms}
        if width and case.get("tokens_per_round"):
            row["saturation"] = case["tokens_per_round"] / (width + 1)
        if floor:
            row["pass_floor_ms"] = pass_floor_ms(info["bytes_per_pass"] + kv_per_token * _context(case), bandwidth_gbs,
                                                 priced([case]))
            if canvas:
                row["pass_floor_ms"] = max(row["pass_floor_ms"], model_ceiling.canvas_floor_ms(
                    ceiling, tflops, _context(case)) or 0.0)
            if not declared and tiers:
                row["expert_hit_rate"] = priced([case])["hit_rate"]
            if case.get("round_ms"):
                row["round_over_pass_floor"] = case["round_ms"] / row["pass_floor_ms"]
        measured_samples = [s for s in case.get("samples", []) if not s.get("warmup")]
        parts = [(s["verify_ms"] / s["rounds"], s["draft_ms"] / (
                     sum(model_ceiling.draft_steps(d, per_pass) for d in s["drafted"]) if _drafted(s)
                     else s["rounds"] * round_steps))
                 for s in measured_samples
                 if width and s.get("rounds") and s.get("verify_ms") is not None and s.get("draft_ms") is not None]
        if parts and len(parts) == len(measured_samples):
            row["verify_ms"] = metrics.median([v for v, _ in parts])
            row["draft_step_ms"] = metrics.median([d for _, d in parts])
        accepted = [a for s in measured_samples for a in (s.get("accepted") or [])]
        # Drafts made per round when every sample reports them (an engine whose width varies), else None: each round
        # drafted the full width.
        drafted = ([min(d, width or d) for s in measured_samples for d in s["drafted"]]
                   if accepted and all(_drafted(s) for s in measured_samples if s.get("accepted")) else None)
        greedy = (speed or {}).get("cases", {}).get(case_id) or {} if decode_speed is not speed else {}
        greedy_accepted = [a for s in greedy.get("samples", []) if not s.get("warmup") for a in (s.get("accepted") or [])]
        if width and (accepted or greedy_accepted):
            row["tokens_by_width"] = (tokens_by_width(accepted, width, drafted) if accepted
                                      else [case.get("tokens_per_round") or 1.0] * (width + 1))
            probed = ((wider.get("cases") or {}).get(case_id) or {}).get("accepted")
            if probed and wider_width > width:
                # Beyond the built width, each further draft adds what it added at the probed width.
                far = tokens_by_width(probed, wider_width)
                row["tokens_by_width"] = row["tokens_by_width"] + [row["tokens_by_width"][width] + far[k] - far[width]
                                                                   for k in range(width + 1, wider_width + 1)]
                row["probed_width"] = wider_width
            rate = 0.0
            if accepted:
                row["conditional_acceptance"] = conditional_acceptance(accepted, width, drafted)
                if drafted:
                    row["mean_drafted"] = sum(drafted) / len(drafted)
                rate = row["conditional_acceptance"][0]
            if greedy_accepted:
                rate = max(rate, conditional_acceptance(greedy_accepted, width)[0])
            curves.append(row["tokens_by_width"])
            bound_curves.append(tokens_at_rate(rate, bound_width))
            case_floors.append(row.get("pass_floor_ms"))
        cases[case_id] = row

    efficiency = floor / step_ms if floor and step_ms else None
    if floor and not kv_per_token:
        missing.append(KV_BYTES)
    if host and (not host["memory_gbs"] or (host["link"] and not host["link_gbs"])):
        missing.append("host rates for host_bytes_per_pass (re-run crit eval probe)" if declared else
                       "host rates for the weights off the device (re-run crit eval probe)")
    if tiers and tiers["experts_off_device_bytes"] and engine_rate is None:
        # No rate is assumed: the floors hold the misses the device's capacity forces, and the rest is named (the
        # prompts' floors too where a declared host_bytes_per_pass prices the decode pass).
        missing.append(EXPERT_HITS)
    if host and host.get("hit_rate_source") == "unmeasured":   # a declared host_bytes_per_pass carries no hit rate
        warnings.append("expert misses from host memory unmeasured: the pass floor reads every routed expert from the "
                        "device, an optimistic floor (the engine reports no expert cache hits)")
    if efficiency is None:
        lacking = [name for name, value in (("bytes_per_pass from the adapter", info.get("bytes_per_pass")),
                                            ("device bandwidth (--device)", bandwidth_gbs),
                                            ("an ordinary step (speculative match run or plain decoding)", step_ms)) if not value]
        warnings.append("pass efficiency unmeasured: missing " + ", ".join(lacking))
        missing += lacking
    else:
        warnings.append(f"model pass {step_ms:.2f} ms is {efficiency:.0%} of its {floor:.2f} ms "
                        + ("floor" if canvas else "bandwidth floor"))

    # Draft cost per step: reported by the adapter, else what a round costs beyond one pass.
    rounds = [c["round_ms"] for c in cases.values() if c.get("round_ms")]
    draft_ms = info.get("draft_ms")
    if draft_ms is None and width and step_ms and rounds:
        draft_ms = max(0.0, (metrics.median(rounds) - step_ms) / round_steps)
    projection = None
    score = (decode_speed or {}).get("decode_score")
    if curves and step_ms and draft_ms is not None:
        now_width, now_score = best_width(curves, step_ms, draft_ms, per_pass)
        projection = {"draft_ms": draft_ms, "draft_floor_ms": draft_floor,
                      "best_width_now": now_width, "score_at_best_width_now": now_score}
        if floor and draft_floor is not None:
            floors = case_floors if all(case_floors) else floor
            sol_width, sol_score = best_width(curves, floors, draft_floor, per_pass)
            bound_at, bound_score = best_width(bound_curves, floors, draft_floor, per_pass)
            decode_ceiling = max(sol_score, bound_score or 0)
            projection.update(best_width_at_floor=sol_width, speed_of_light_score=sol_score,
                              fraction_of_speed_of_light=score / sol_score if score else None,
                              acceptance_bound_score=bound_score, acceptance_bound_width=bound_at,
                              ceiling_score=decode_ceiling, fraction_of_ceiling=score / decode_ceiling if score else None)
            if score:
                warnings.append(f"{decode_name} decode score {score:.1f} is {score / decode_ceiling:.0%} of its ceiling {decode_ceiling:.1f} "
                                f"(this drafter at floor costs: {sol_score:.1f} at width {sol_width}; later drafts "
                                f"accepted like the first: {bound_score:.1f} at width {bound_at})")
        widest = max(len(c) for c in curves) - 1 if curves and len({len(c) for c in curves}) == 1 else width
        if widest > width:
            projection["probed_width"] = widest
        if widest in (projection.get("best_width_now"), projection.get("best_width_at_floor")):
            warnings.append(f"best projected width is the widest measured ({widest}); "
                            "measure acceptance at a wider draft to see beyond it")
            missing.append(f"acceptance beyond draft width {widest} (declare wider_draft in the adapter, or run with a "
                           "wider draft)")
    elif width:
        warnings.append("speed-of-light projection needs per-round `accepted` counts from generate() and an ordinary step")
        if not curves:
            missing.append("per-round `accepted` counts from generate()")
    elif not info.get("speculative") and floor and cases:
        # A plain engine decodes one token per model pass: its ceiling is every pass at its bandwidth floor. A canvas
        # engine's is every pass at its floor, for the tokens a pass gave in the run.
        gives = [(row.get("tokens_per_round") or 1.0) if canvas else 1.0 for row in cases.values()]
        ceiling_score = metrics.geometric_mean([n * 1000 / row["pass_floor_ms"] for n, row in zip(gives, cases.values())])
        projection = {"basis": CANVAS_BASIS if canvas else "one token per pass", "ceiling_score": ceiling_score,
                      "fraction_of_ceiling": score / ceiling_score if score else None}
        if score:
            warnings.append(f"{decode_name} decode score {score:.1f} is {score / ceiling_score:.0%} of its ceiling "
                            f"{ceiling_score:.1f} ("
                            + (f"{CANVAS_BASIS}, each at its floor)" if canvas else
                               "one token per model pass at its bandwidth floor)"))
    if width and info.get("draft_bytes_per_step") is None:
        missing.append("draft_bytes_per_step from the adapter")
    if width and cases and not all(row.get("verify_ms") is not None for row in cases.values()):
        missing.append("verify_ms and draft_ms from generate() (separates the draft steps from the verify pass)")

    gaps = decode_gaps(cases, score, width, draft_floor, projection, per_pass)
    gaps += speed_weights_gap(cases, score, info.get("bytes_per_pass"), speed_pass)
    gaps += acceptance_gaps(cases, score, width, bound_width, step_ms, draft_ms, per_pass)
    if decode_speed is not speed:
        gaps += sampling_gaps(decode_speed, speed, score)
    prefill = prefill_summary(speed, ceiling, tflops, prefill_cases)
    ttft = ttft_summary(info, speed, ceiling, tflops, bandwidth_gbs)
    more, said = prompt_gaps(prefill, ttft)
    gaps += more
    warnings += said
    missing += [m for m in prefill["missing"] + ttft["missing"] if m not in missing]
    decode_ceiling = (projection or {}).get("ceiling_score")
    end_to_end = end_to_end_summary(decode_speed, ttft, score, decode_ceiling)
    long_context = None
    if (context or {}).get("points"):
        long_context = context_summary(info, context, ceiling, tflops, bandwidth_gbs, draft_floor, kv_per_token,
                                       context_settings or {}, host, priced)
        gaps += long_context.pop("gaps")
        missing += [m for m in long_context["missing"] if m not in missing]
        if long_context["decode"]["fraction_of_ceiling"] is not None:
            warnings.append(f"long-context decode {long_context['decode']['score']:.1f} tok/s is "
                            f"{long_context['decode']['fraction_of_ceiling']:.0%} of its ceiling "
                            f"{long_context['decode']['ceiling_score']:.1f}")
    return {
        "decode_suite": decode_name, "draft_width": width,
        **({"drafts_per_pass": per_pass} if width and per_pass > 1 else {}), "bytes_per_pass": info.get("bytes_per_pass"), "bandwidth_gbs": bandwidth_gbs,
        "host_pass": host,
        # The model's memory tiers on the device (protocol headroom.tiers), and the run's expert cache hit rate.
        "tiers": tiers,
        "kv_bytes_per_token": kv_per_token or None,
        "pass_floor_ms": floor, "step_ms": step_ms, "pass_efficiency": efficiency,
        "projection": projection, "cases": cases, "prefill": prefill, "ttft": ttft, "gaps": gaps,
        "end_to_end": end_to_end, "noise": _noises(speed, decode_speed, prefill_cases), "context": long_context,
        # Decode over one token per pass at the model files' bytes, whatever the engine reports (reported, not judged).
        "fixed_decode": fixed_decode(decode_speed, model_pass, probed_gbs, decode_name),
        **({"speed_pass_bytes": speed_pass} if speed_pass else {}),
        "missing": missing, "warnings": warnings,
    }


def context_summary(info, context, ceiling, tflops, bandwidth_gbs, draft_floor, kv_per_token, settings, host=None,
                    priced=None):
    """Decode and time to first token over the long-context curve against their floors, and the gaps:
    rounds at their floor, the KV cache at the protocol's precision (with everything else as measured)
    and the first token at its floor. priced(rows): a pass's host bytes at the hit rate rows report (summarize's),
    so each point's floor prices its own expert cache hits; the first-token floors take the ceiling's tiers."""
    width = info.get("draft_width") or 0
    draft_steps = model_ceiling.draft_steps(width, info.get("drafts_per_pass") or 1)
    points, missing, gaps = {}, [], []
    for key, point in sorted(context["points"].items(), key=lambda item: item[1]["context"]):
        if point.get("status") != "measured":
            continue
        row = {k: point.get(k) for k in ("context", "filled_context", "prompt_tokens", "output_tokens", "decode_tps",
                                          "ttft_ms", "prefill_tps", "tokens_per_round", "round_ms")}
        reading = point["prompt_tokens"] + point["output_tokens"] / 2
        point_host = priced([point]) if priced else host
        pass_floor = pass_floor_ms(info["bytes_per_pass"] + kv_per_token * reading, bandwidth_gbs, point_host) if info.get(
            "bytes_per_pass") else None
        if pass_floor is not None:
            pass_floor = max(pass_floor, model_ceiling.canvas_floor_ms(ceiling, tflops, reading) or 0.0)
        if pass_floor is not None and (not width or draft_floor is not None):
            row["round_floor_ms"] = pass_floor + draft_steps * (draft_floor or 0.0)
            row["ceiling_tps"] = (point.get("tokens_per_round") or 1.0) * 1000 / row["round_floor_ms"]
        floor, lacking = model_ceiling.ttft_floor_ms(ceiling, tflops, bandwidth_gbs, point["prompt_tokens"],
                                                    info.get("bytes_per_pass"), kv_bytes_per_token=kv_per_token)
        missing += [m for m in lacking if m not in missing]
        if floor:
            row["ttft_floor"] = floor
        points[key] = row
    if width and draft_floor is None:
        missing.append("draft_bytes_per_step from the adapter (long-context round floor)")
    if not kv_per_token:
        missing.append(KV_BYTES)
    complete = bool(points) and len(points) == len(context["points"])
    decode = [r["decode_tps"] for r in points.values() if r.get("decode_tps")]
    score = metrics.geometric_mean(decode) if decode and len(decode) == len(points) else None
    ceilings = [r["ceiling_tps"] for r in points.values() if r.get("ceiling_tps")]
    ceiling_score = metrics.geometric_mean(ceilings) if ceilings and len(ceilings) == len(points) else None
    ttfts = [r["ttft_ms"] for r in points.values() if r.get("ttft_ms")]
    ttft_score = metrics.geometric_mean(ttfts) if ttfts and len(ttfts) == len(points) else None
    floors = [r["ttft_floor"]["total_ms"] for r in points.values() if r.get("ttft_floor")]
    floor_score = metrics.geometric_mean(floors) if floors and len(floors) == len(points) else None
    if score and ceiling_score and ceiling_score > score:
        gaps.append({"kpi": "context_decode", "name": "long-context rounds at their floor",
                     "projected_gain": ceiling_score / score - 1,
                     "detail": ", ".join(f"{r['context']:,} tokens {r['decode_tps']:.1f} vs {r['ceiling_tps']:.1f} tok/s"
                                         for r in points.values() if r.get("ceiling_tps"))})
    # The KV cache at the protocol's precision: each round reads fewer KV bytes, everything else as measured,
    # and no round faster than its floor at that precision.
    target = (ceiling or {}).get("kv_bytes_per_token")
    target = target / 2 * float(settings.get("kv_bytes_per_element", 1)) if target else None
    if (score and target and info.get("kv_bytes_per_token") and kv_per_token > target and bandwidth_gbs
            and all(r.get("round_ms") for r in points.values())):
        speeds = []
        for r in points.values():
            reading = r["prompt_tokens"] + r["output_tokens"] / 2
            saved = (kv_per_token - target) * reading / (bandwidth_gbs * 1e9) * 1000
            floor = 0.0
            if info.get("bytes_per_pass"):
                floor = pass_floor_ms(info["bytes_per_pass"] + target * reading, bandwidth_gbs, host) + draft_steps * (
                    draft_floor or 0.0)
            projected = max(r["round_ms"] - saved, floor)
            if projected <= 0:
                speeds = []
                break
            speeds.append(r["decode_tps"] * r["round_ms"] / projected)
        gain = metrics.geometric_mean(speeds) / score - 1 if speeds else 0.0
        if gain > 0:
            gaps.append({"kpi": "context_decode", "name": f"KV cache at {settings.get('kv_precision', 'the protocol precision')}",
                         "projected_gain": gain,
                         "detail": f"{kv_per_token:,.0f} -> {target:,.0f} bytes per token read at every point"})
    if ttft_score and floor_score and ttft_score > floor_score:
        gaps.append({"kpi": "context_ttft", "name": "long-context time to first token at its floor",
                     "projected_gain": ttft_score / floor_score - 1,
                     "detail": ", ".join(f"{r['context']:,} tokens {r['ttft_ms']:,.0f} vs {r['ttft_floor']['total_ms']:,.0f} ms "
                                         f"({r['ttft_floor']['bound']} bound)" for r in points.values() if r.get("ttft_floor"))})
    return {"points": points, "complete": complete,
            "decode": {"score": score, "ceiling_score": ceiling_score,
                       "fraction_of_ceiling": score / ceiling_score if score and ceiling_score else None},
            "ttft": {"score_ms": ttft_score, "floor_ms": floor_score,
                     "fraction_of_floor": floor_score / ttft_score if ttft_score and floor_score else None},
            "missing": missing, "gaps": gaps}


def speed_weights_gap(cases, score, bytes_per_pass, speed_pass):
    """protocol headroom.speed_weights: in quality mode speed, the decode gain if each round's model pass read what a
    pass reads with every 16-bit matrix in 8 bits (speed_pass), its time scaled by the bytes, all else as measured;
    [] where the pass already reads no more than that (within 1%), or without the pass's bytes or its step."""
    timed = {cid: row for cid, row in cases.items() if row.get("round_ms") and row.get("decode_tps")
             and row.get("step_ms")}
    if not score or not timed or not bytes_per_pass or not speed_pass or bytes_per_pass <= speed_pass * 1.01:
        return []
    ratio = speed_pass / bytes_per_pass
    gain, factors = _projected_gain(timed, score, lambda cid, row: row["round_ms"] - row["step_ms"] * (1 - ratio))
    if not gain or gain <= 0:
        return []
    return [{"kpi": "decode", "name": "16-bit weights read in 8 bits (quality mode speed's starting arithmetic)",
             "projected_gain": gain, "case_speedup": factors,
             "detail": f"a pass reads {bytes_per_pass / 1e9:.2f} GB, {speed_pass / 1e9:.2f} GB with every matrix "
                       "stored in 16 bits held in FP8"}]


def decode_gaps(cases, score, width, draft_floor, projection, per_pass=1):
    """Decode-score gains if one term were at its floor, with everything else as measured. per_pass: the drafts a draft
    step yields."""
    gaps, steps = [], model_ceiling.draft_steps(width or 0, per_pass)
    timed = {cid: row for cid, row in cases.items() if row.get("round_ms") and row.get("decode_tps")}
    if not score or not timed:
        return gaps
    if all(row.get("pass_floor_ms") and row.get("step_ms") for row in timed.values()):
        slow = {cid: row["step_ms"] - row["pass_floor_ms"] for cid, row in timed.items()}
        gain, factors = _projected_gain(timed, score, lambda cid, row: row["round_ms"] - max(0.0, slow[cid]))
        if gain and gain > 0:
            detail = ", ".join(f"{cid} {row['step_ms']:.2f} vs {row['pass_floor_ms']:.2f} ms"
                               for cid, row in timed.items())
            gaps.append({"kpi": "decode", "name": "model pass at its bandwidth floor", "projected_gain": gain,
                         "detail": "ordinary step vs floor: " + detail, "case_speedup": factors})
    split = width and all(row.get("verify_ms") is not None and row.get("draft_step_ms") is not None
                          for row in timed.values())
    if split and draft_floor is not None and any(row["draft_step_ms"] > draft_floor for row in timed.values()):
        gain, factors = _projected_gain(timed, score, lambda cid, row: row["round_ms"] - steps * max(
            0.0, row["draft_step_ms"] - draft_floor))
        if gain and gain > 0:
            gaps.append({"kpi": "decode", "name": "draft steps at their bandwidth floor", "projected_gain": gain,
                         "detail": f"draft step {metrics.median([r['draft_step_ms'] for r in timed.values()]):.2f} ms "
                                   f"vs {draft_floor:.2f} ms floor (engine-measured)",
                         "case_speedup": factors})
    if split and all(row.get("step_ms") for row in timed.values()) and any(
            row["verify_ms"] > row["step_ms"] for row in timed.values()):
        gain, factors = _projected_gain(timed, score, lambda cid, row: row["round_ms"] - max(
            0.0, row["verify_ms"] - row["step_ms"]))
        if gain and gain > 0:
            detail = ", ".join(f"{cid} {row['verify_ms']:.2f} vs {row['step_ms']:.2f} ms" for cid, row in timed.items())
            gaps.append({"kpi": "decode", "name": f"verify pass of {width + 1} columns at the ordinary pass cost",
                         "projected_gain": gain, "detail": "verify pass vs ordinary step: " + detail,
                         "case_speedup": factors})
    if not split and width and draft_floor is not None and all(row.get("step_ms") for row in timed.values()):
        def at_floor(cid, row):
            draft = max(0.0, (row["round_ms"] - row["step_ms"]) / steps)
            return row["round_ms"] - steps * max(0.0, draft - draft_floor)
        gain, factors = _projected_gain(timed, score, at_floor)
        if gain and gain > 0:
            drafts = [max(0.0, (r["round_ms"] - r["step_ms"]) / steps) for r in timed.values()]
            gaps.append({"kpi": "decode", "name": "draft steps and verify columns at the draft floor",
                         "projected_gain": gain,
                         "detail": f"(round - ordinary step) / {'width' if steps == width else 'draft steps'} {metrics.median(drafts):.2f} ms vs {draft_floor:.2f} ms "
                                   "draft floor; this includes the verify pass's cost beyond an ordinary step",
                         "case_speedup": factors})
    if projection and projection.get("best_width_now") not in (None, width) and projection.get("score_at_best_width_now"):
        gain = projection["score_at_best_width_now"] / score - 1
        if gain > 0:
            gaps.append({"kpi": "decode", "name": f"draft width {width} -> {projection['best_width_now']}",
                         "projected_gain": gain, "detail": "at current pass and draft costs",
                         "case_speedup": {cid: 1 + gain for cid in timed}})
    return gaps


def sampling_gaps(sampled, greedy, score):
    """Sampled requests as fast as greedy ones: each sampled case at its greedy case's decode, where that is faster
    (speculation kept under sampling by rejection sampling)."""
    pairs = {cid: (case, (greedy or {}).get("cases", {}).get(cid) or {}) for cid, case in (sampled or {}).get("cases", {}).items()
             if case.get("status") == "measured" and case.get("decode_tps")}
    if not score or not pairs or not all(g.get("decode_tps") for _, g in pairs.values()):
        return []
    factors = {cid: max(1.0, g["decode_tps"] / s["decode_tps"]) for cid, (s, g) in pairs.items()}
    projected = metrics.geometric_mean([s["decode_tps"] * factors[cid] for cid, (s, _) in pairs.items()])
    gain = projected / score - 1 if projected else 0.0
    if gain <= 0:
        return []
    detail = ", ".join(f"{cid} {s['decode_tps']:.1f} vs {g['decode_tps']:.1f} tok/s"
                       + (f" ({s.get('tokens_per_round') or 0:.2f} vs {g.get('tokens_per_round') or 0:.2f} tokens/round)")
                       for cid, (s, g) in pairs.items())
    canvases = any(sample.get("passes") for case, _ in pairs.values() for sample in case.get("samples") or [])
    return [{"kpi": "decode", "name": "sampled requests decoded as fast as greedy ones"
             + ("" if canvases else " (drafts verified by rejection sampling)"),
             "projected_gain": gain, "detail": "sampled vs greedy: " + detail, "case_speedup": factors}]


def acceptance_gaps(cases, score, width, bound_width, step_ms, draft_ms, per_pass=1):
    """A better drafter: later drafts accepted as often as the first, at current pass and draft costs."""
    timed = {cid: row for cid, row in cases.items() if row.get("conditional_acceptance") and row.get("decode_tps")}
    if not score or not width or not timed or not step_ms or draft_ms is None:
        return []
    passes = [row.get("step_ms") or step_ms for row in timed.values()]
    modeled = metrics.geometric_mean([1000 * row["tokens_by_width"][width] / (p + model_ceiling.draft_steps(width, per_pass) * draft_ms)
                                      for row, p in zip(timed.values(), passes)])
    bound_at, bound_score = best_width([tokens_at_rate(row["conditional_acceptance"][0], bound_width)
                                        for row in timed.values()], passes, draft_ms, per_pass)
    if not modeled or not bound_score or bound_score <= modeled:
        return []
    gain = bound_score / modeled - 1
    depth = [metrics.median([row["conditional_acceptance"][j] for row in timed.values()]) for j in range(width)]
    return [{"kpi": "decode", "name": "drafter acceptance and width: later drafts accepted as often as the first",
             "projected_gain": gain, "case_speedup": {cid: 1 + gain for cid in timed},
             "detail": "conditional acceptance by depth " + ", ".join(f"{d:.2f}" for d in depth)
                       + f"; at width {bound_at} with current costs"}]


def step_ms_from(samples):
    """Median ordinary step from plain greedy speed samples: one token's, or a pass over a canvas (passes)."""
    return metrics.median([s["round_ms"] if s.get("passes") else 1000 / s["decode_tps"] for s in samples
                           if s.get("decode_tps")])
