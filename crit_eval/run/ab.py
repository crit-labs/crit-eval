"""Paired speed runs: `crit eval ab --adapter A --config CA --config-b CB --model M --data D --out FILE`.

A shared device drifts between sessions (other processes, clocks, temperature) by more than the
run-to-run spread inside one session, so two results measured apart cannot confirm a small change.
`ab` measures both engines in one session: each round runs the speed suite for both, in alternating
order (A B, then B A), loading and closing each engine in turn. It reports every round's scores and the
paired ratio B / A per round; the median and spread of those ratios are facts about the pair, measured
under the same conditions.

The engines are built again every round, but the model stays loaded between them where the adapter keeps it: an
adapter may hold host-side weights in the process for the next engine of the same model (docs/ADAPTER.md), as
Core's adapter does for a crit package (`--package`, its plugins' kept stores), and frees them in its optional
module-level release(), which `ab` calls once after its last round. Each round records each engine's load time.
"""
import datetime
from pathlib import Path

from .. import EVAL_DIR, load_json, write_json
from ..reports import metrics
from . import clock, journal
from .pin import load_continuations
from ..quality.prepare import PREPARED, check_prepared
from .adapters import load_adapter, open_engine
from .speed import run_speed

KPIS = ("decode_score", "prefill_score", "ttft_score_ms")


def order(r, first="a", second="b"):
    """The order round r (from 0) runs two engines in: by turns, so neither always runs on the warmer device."""
    return (first, second) if r % 2 == 0 else (second, first)


def measured(module, config, model, context_tokens, measure):
    """An engine opened, measured and closed: (what measure(engine, info) returned, the engine's info, its load
    seconds)."""
    started = journal.clock()
    engine, info = open_engine(module, model, config, speculative=True, context_tokens=context_tokens)
    loaded = journal.clock() - started
    try:
        return measure(engine, info), info, loaded
    finally:
        engine.close()


def run_ab(adapter_a, config_a, adapter_b, config_b, model, data, out, rounds=2, warmups=None, repetitions=None,
           log=print, context_tokens=None):
    protocol = load_json(EVAL_DIR / "protocol.json")
    prepared = load_json(Path(data) / PREPARED)
    check_prepared(prepared, protocol, data)
    if rounds < 1:
        raise SystemExit("--rounds must be at least 1")
    continuations = load_continuations(data, prepared)
    warmups = protocol["speed"]["warmup_runs"] if warmups is None else warmups
    repetitions = protocol["speed"]["repetitions"] if repetitions is None else repetitions
    # One module for both engines when they share an adapter (two configurations, or two packages through Core's
    # adapter): what it keeps in the process between its engines is then one store for both.
    modules = {}
    for adapter in (adapter_a, adapter_b):
        if Path(adapter).resolve() not in modules:
            modules[Path(adapter).resolve()] = load_adapter(adapter)
    engines = {"a": (modules[Path(adapter_a).resolve()], dict(config_a or {})),
               "b": (modules[Path(adapter_b).resolve()], dict(config_b or {}))}
    result = {"started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "model_sha256": prepared["model"]["sha256"], "suite_sha256": prepared["suite_sha256"],
              "warmup_runs": warmups, "repetitions": repetitions, "context_tokens": context_tokens, "rounds": [],
              "engines": {}}
    try:
        for r in range(rounds):
            row = {"order": list(order(r))}
            for key in row["order"]:
                module, config = engines[key]
                started = clock.now()
                speed, info, loaded = measured(module, config, model, context_tokens, lambda engine, info, k=key: run_speed(
                    engine, info, prepared, protocol, warmups, repetitions,
                    lambda message: log(f"round {r + 1} {k}: {message}"), continuations))
                result["engines"].setdefault(key, {"name": info["name"], "configuration": info["configuration"]})
                row[key] = {kpi: speed.get(kpi) for kpi in KPIS} | {"complete": speed["complete"],
                                                                    "decode_text": speed["decode_text"],
                                                                    "load_seconds": loaded,
                                                                    "seconds": clock.now() - started}
            result["rounds"].append(row)
    finally:
        release(module for module, _ in engines.values())
    result["paired"] = paired(result["rounds"])
    result["ended_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_json(out, result)
    return result


def release(modules):
    """Each adapter's release() once (an adapter module that kept host-side weights between its engines frees them),
    where it has one."""
    for module in {id(module): module for module in modules}.values():
        done = getattr(module, "release", None)
        if callable(done):
            done()


def paired(rounds):
    """Per KPI: the B / A ratio in each round, their median and spread (max - min). For time to first
    token the ratio is A / B, so a ratio above 1 means B is faster on every KPI."""
    out = {}
    for kpi in KPIS:
        ratios = []
        for row in rounds:
            a, b = row["a"].get(kpi), row["b"].get(kpi)
            if a and b:
                ratios.append(a / b if kpi == "ttft_score_ms" else b / a)
        out[kpi] = {"ratios": ratios, "median": metrics.median(ratios),
                    "spread": (max(ratios) - min(ratios)) if len(ratios) > 1 else None}
    return out


def render(result):
    names = {k: v["name"] for k, v in result["engines"].items()}
    lines = [f"A = {names.get('a')}, B = {names.get('b')}; {len(result['rounds'])} rounds, order alternating"]
    for i, row in enumerate(result["rounds"], 1):
        cells = []
        for key in ("a", "b"):
            r = row[key]
            cells.append(f"{key.upper()}: decode {_fmt(r['decode_score'], '.1f')}, prefill {_fmt(r['prefill_score'], ',.0f')}, "
                         f"ttft {_fmt(r['ttft_score_ms'], ',.0f')} ms"
                         + (f", loaded in {r['load_seconds']:.1f} s" if r.get("load_seconds") is not None else ""))
        lines.append(f"round {i} ({' '.join(k.upper() for k in row['order'])}): " + "; ".join(cells))
    for kpi, label in (("decode_score", "decode"), ("prefill_score", "prefill"), ("ttft_score_ms", "ttft (speed)")):
        p = result["paired"][kpi]
        if p["median"] is not None:
            lines.append(f"B vs A {label}: {p['median'] - 1:+.1%} median over rounds"
                         + (f", spread {p['spread']:.1%}" if p["spread"] is not None else ""))
    return "\n".join(lines)


def _fmt(value, spec):
    return "–" if value is None else format(value, spec)
