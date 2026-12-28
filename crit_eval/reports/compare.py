"""Side-by-side comparison of result files: `crit eval compare A.json B.json ...`."""
from pathlib import Path

from .. import load_json, protocol_series
from ..limits import headroom
from ..run.host import summary
from .status import _speculative_record, decode_text_identity, setting_of
from ..run.start import start_text

# A start marked slower than the first result's: 20% longer, and by more than 3 s (a start's own run-to-run noise).
START_GROWTH, START_GROWTH_SECONDS = .20, 3.0


def _fmt(value, spec):
    return "–" if value is None else format(value, spec)


def _major(result):
    try:
        return protocol_series(result.get("protocol"))
    except ValueError:
        return None


def compare(paths):
    results = [load_json(p) for p in paths]
    names = [r.get("label") or r["engine"]["name"] or Path(p).stem for r, p in zip(results, paths)]
    rows = [("Engine", [r["engine"]["name"] for r in results]),
            ("Host", [r["host"]["platform"] for r in results]),
            ("Host hardware", [summary(r["host"]) for r in results]),
            ("Model data", [r["model_sha256"][:12] for r in results])]
    warn = []
    if len({r["model_sha256"] for r in results}) > 1 or len({r["suite_sha256"] for r in results}) > 1:
        warn.append("Results use different prepared data or suites; they are not comparable.")
    if len({_major(r) for r in results}) > 1:
        warn.append("Results use different crit-eval protocol versions (docs/README.md#protocol-versions); their scores are not comparable.")
    if len({r.get("profile") for r in results}) > 1:
        rows.append(("Profile", [r.get("profile") or "full" for r in results]))
        warn.append("Results ran under different crit-eval profiles; their context scores and gates are not "
                    "comparable.")
    modes = [headroom.quality_mode(r) for r in results]
    if len(set(modes)) > 1:
        # Results compare within one quality mode: the budgets and the prefill limits differ.
        rows.append(("Quality mode", modes))
        warn.append("Results were judged in different quality modes; their quality and their prefill limits are not "
                    "comparable.")
    settings = [setting_of(r) for r in results]
    if len(set(settings)) > 1:
        # And within one exactness setting: the gates' forks and the honesty bound differ.
        rows.append(("Exactness", settings))
        warn.append("Results were judged in different exactness settings; the gates that judge forks and the honesty "
                    "check are not comparable.")
    if any((r.get("status") or {}).get("speed_only") for r in results):
        rows.append(("Scope", ["speed only (quality unmeasured)" if (r.get("status") or {}).get("speed_only") else
                               "speed and quality" if (r.get("quality") or {}).get("sets") else "–" for r in results]))
    texts = [decode_text_identity(r) for r in results]
    rows.append(("Decode text", ["–" if t is None else ("pinned " + t[:12]) if t != "generated" else "own output"
                                 for t in texts]))
    if len(set(texts)) > 1:
        warn.append("Results decoded different texts; their decode scores are not comparable.")
    if any(r.get("native_libraries") for r in results):
        rows.append(("Native libraries", [", ".join(f"{Path(e['path']).name} {e.get('sha256', '?')[:12]}"
                                                    for e in r.get("native_libraries") or []) or "–" for r in results]))
    case_ids = []
    for r in results:
        for case in r.get("speed", {}).get("cases", {}):
            if case not in case_ids:
                case_ids.append(case)
    if any(r.get("status") for r in results):
        rows.append(("**Gates**", [_gates((r.get("status") or {}).get("gates")) for r in results]))
    if case_ids:
        if any((r.get("sampled_speed") or {}).get("decode_score") for r in results):
            # crit-eval-v7: the decode at the model's own sampling, which the decode ceiling below describes.
            rows.append(("**Sampled decode score** (geomean tok/s)",
                         [_fmt((r.get("sampled_speed") or {}).get("decode_score"), ".1f") for r in results]))
            rows.append(("Sampling", [_sampling(r.get("sampled_speed") or {}) for r in results]))
        # A greedy decode is a comparison (the same text on each engine), never a speed: decode speed is the sampled row.
        rows.append(("Greedy decode (comparison only, not a speed; geomean tok/s)",
                     [_fmt(r.get("speed", {}).get("decode_score"), ".1f") for r in results]))
        cells = []
        for r in results:
            p = (r.get("headroom") or {}).get("prefill") or {}
            cell = _fmt(p.get("score") or r.get("speed", {}).get("prefill_score"), ",.0f")
            if p.get("ceiling_score"):
                cell += f" ({p['fraction_of_ceiling']:.0%} of {p['ceiling_score']:,.0f} ceiling)"
            cells.append(cell)
        rows.append(("**Prefill score** (geomean tok/s)", cells))
        cells = []
        for r in results:
            t = (r.get("headroom") or {}).get("ttft") or {}
            cell = _fmt(t.get("score_ms") or r.get("speed", {}).get("ttft_score_ms"), ",.0f")
            if t.get("floor_ms"):
                cell += f" ({t['fraction_of_floor']:.0%} of {t['floor_ms']:,.0f} ms floor)"
            cells.append(cell)
        rows.append(("**TTFT** (geomean ms)", cells))
        if any((r.get("followup") or {}).get("status") == "measured" for r in results):
            # The follow-up turns' first token against its floor with a prompt cache (headroom.followup_summary).
            cells = []
            for r in results:
                f = (r.get("headroom") or {}).get("followup") or headroom.followup_summary(r) or {}
                cell = _fmt(f.get("score_ms"), ",.0f")
                if f.get("floor_ms"):
                    cell += f" ({f['fraction_of_floor']:.1%} of {f['floor_ms']:,.1f} ms floor with a prompt cache)"
                cells.append(cell)
            rows.append(("Follow-up TTFT (geomean ms)", cells))
        for case in case_ids:
            cells = []
            for r in results:
                c = r.get("speed", {}).get("cases", {}).get(case)
                if not c or c["status"] != "measured":
                    cells.append("skipped" if c else "–")
                    continue
                cell = f"{c['decode_tps']:.1f}"
                if c.get("tokens_per_round"):
                    cell += f" ({c['tokens_per_round']:.2f}/round"
                    room = r.get("headroom", {})
                    # From v7 the headroom cases are the sampled suite's; these rows are the greedy suite's.
                    saturation = (room.get("cases", {}).get(case, {}).get("saturation")
                                  if room.get("decode_suite", "greedy") == "greedy" else None)
                    cell += f", {saturation:.0%} of cap)" if saturation is not None else ")"
                if c.get("stop_crossed"):
                    cell += " ⚠stop"
                cells.append(cell)
            rows.append((f"Decode tok/s: {case}", cells))
        for case in case_ids:
            if all(r.get("speed", {}).get("cases", {}).get(case, {}).get("prompt_tokens", 0) >= 2048 for r in results):
                rows.append((f"Prefill tok/s: {case}",
                             [_fmt(r["speed"]["cases"][case].get("prefill_tps"), ".0f") for r in results]))
                cells = []
                for r in results:
                    cell = _fmt(r["speed"]["cases"][case].get("ttft_ms"), ",.0f")
                    floor = (((r.get("headroom") or {}).get("prefill") or {}).get("cases", {}).get(case) or {}).get("floor")
                    cells.append(cell + (f" (floor {floor['total_ms']:,.0f})" if floor else ""))
                rows.append((f"TTFT ms: {case}", cells))
    if any(r.get("headroom") for r in results):
        cells = []
        for r in results:
            h = r.get("headroom") or {}
            cells.append("–" if h.get("pass_efficiency") is None else
                         f"{h['step_ms']:.2f} ms vs {h['pass_floor_ms']:.2f} ms floor ({h['pass_efficiency']:.0%})")
        rows.append(("Model pass vs bandwidth floor", cells))
        cells = []
        for r in results:
            p = (r.get("headroom") or {}).get("projection") or {}
            ceiling, fraction = p.get("ceiling_score"), p.get("fraction_of_ceiling")
            cells.append("–" if not ceiling else f"{ceiling:.1f}" + (f" (at {fraction:.0%})" if fraction else ""))
        rows.append(("Decode ceiling" + (" (sampled)" if any((r.get("headroom") or {}).get("decode_suite") == "sampled"
                                                            for r in results) else ""), cells))
    # The concurrency part's aggregate per level, its speedup and the cost model's (protocol concurrency; its gate
    # judges the replies and whether the requests ran together, the speedup is reported).
    levels = sorted({int(n) for r in results for n in ((r.get("concurrency") or {}).get("levels") or {})})
    for clients in levels:
        cells = []
        for r in results:
            row = ((r.get("concurrency") or {}).get("levels") or {}).get(str(clients))
            if not row:
                cells.append("–")
                continue
            cell = "not qualified" if not row["aggregate_tps"] else f"{row['aggregate_tps']:,.1f}"
            if row["fraction_of_ceiling"]:
                cell += f" ({row['fraction_of_ceiling']:.0%} of ceiling)"
            if clients >= 2 and row["speedup"]:
                # The speedup KPI beside the cost model's (protocol concurrency.speedup).
                cell += f", {row['speedup']:.2f}x one client" + (
                    f" ({row['fraction_of_expected']:.0%} of {row['expected_speedup']:.2f}x expected)"
                    if row["fraction_of_expected"] else "")
            consistency = row["consistency"]["fraction"]
            if consistency is not None and consistency < 1:
                cell += f", {consistency:.0%} equal serial"
            cells.append(cell)
        rows.append((f"Concurrency {clients} clients (aggregate tok/s)", cells))
    if any(r.get("start") for r in results):
        # The engine's start (crit_eval.run.start; reported, not judged), each beside the first result's: a start
        # that grows shows in the result that grew it.
        first = (results[0].get("start") or {}).get("seconds")
        cells = []
        for r in results:
            s = r.get("start")
            cell = start_text(s)
            if s and first is not None and r is not results[0]:
                grown = s["seconds"] - first
                slower = grown > START_GROWTH_SECONDS and (first <= 0 or grown / first > START_GROWTH)
                cell += f"; {grown:+,.1f} s vs {names[0]}" + (" ⚠slower" if slower else "")
            cells.append(cell)
        rows.append(("Start (reported, not judged)", cells))
    sets_seen = []
    for r in results:
        for name in (r.get("quality") or {}).get("sets") or {}:
            if name not in sets_seen:
                sets_seen.append(name)
    for name in sets_seen:
        cells = []
        for r in results:
            q = ((r.get("quality") or {}).get("sets") or {}).get(name)
            # A prompt set's perplexity ratio is reported, not judged (protocol quality.prompt_perplexity).
            reported = q is not None and "ppl_ratio_max" not in q["limits"]
            cells.append("–" if q is None else
                         f"PPL ×{q['ppl_ratio']:.4f}{' (reported, not judged)' if reported else ''}, "
                         f"KLD {q['kld_mean']:.1e} (p99 {q['kld_p99']:.1e}), "
                         f"top-1 {q['top1_agreement']:.3f} {'✓' if q['passed'] else '✗'}")
        rows.append((f"Quality: {name}", cells))
    if any(_speculative_record(r) for r in results):
        cells = []
        for r in results:
            e = _speculative_record(r)
            if e is None:
                cells.append("–")
            else:
                same = sum(c["identical"] for c in e["cases"].values())
                cells.append(f"{same}/{len(e['cases'])} cases identical {'✓' if e['passed'] else '✗'}")
        rows.append(("Speculative = plain greedy", cells))
    gap_names = []
    for r in results:
        for gap in _gaps(r):
            if gap["name"] not in gap_names:
                gap_names.append(gap["name"])
    for name in gap_names:
        cells = []
        for r in results:
            gap = next((g for g in _gaps(r) if g["name"] == name), None)
            cells.append("–" if not gap else f"+{gap['projected_gain']:.0%} {gap['kpi']}")
        rows.append((f"Gap: {name}", cells))
    lines = ["| | " + " | ".join(names) + " |", "| --- |" + " --- |" * len(names)]
    lines += ["| " + label + " | " + " | ".join(cells) + " |" for label, cells in rows]
    return "\n".join(warn + lines)


def _gaps(result):
    room = result.get("headroom") or {}
    return room.get("gaps", [])


def _gates(gates):
    if not gates:
        return "–"
    failed = [g["name"] for g in gates if g["state"] == "fail"]
    unmeasured = [g["name"] for g in gates if g["state"] == "unmeasured"]
    return "; ".join(f"{state}: {', '.join(names)}" for state, names in (("fail", failed), ("unmeasured", unmeasured))
                     if names) or "pass"


def _sampling(sampled):
    """The sampled suite's settings, marked when they are not the model's own."""
    if not sampled.get("sampling"):
        return "–"
    text = ", ".join(f"{key} {value}" for key, value in sampled["sampling"].items())
    return text + {"override": " (user override)", "protocol_default": " (protocol default)"}.get(
        sampled.get("sampling_source"), "")
