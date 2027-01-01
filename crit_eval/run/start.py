"""The engine's start as a result: how long opening it took, and where the seconds went.

Eval times the engine's open (the result's `load_ms`) and keeps the engine's own account of it where its telemetry
carries one (crit Core's `load.start`: the load's phases, each plugin's import and factory, what it added to the
kernel and plugin caches, and `cold` when it built anything a later start reopens). A served engine (`--url`) was
opened by its server: its start is the server's load, as the engine reports it. The result's `start` is reported,
never judged by a gate: `crit eval status` marks a warm start past its budget (budget_of) and `crit eval compare` puts the
starts of two results side by side, so a start that grows is seen in the result that grew it.
"""

# A warm start's budget (crit Core's crit_core.start.WARM_BUDGET_SECONDS): one that built nothing and took longer
# redoes at every start what it could keep. A Core that gives its start a budget of its own (`budget_seconds`: longer
# for a start that has tens of GiB to read) is held to that one.
WARM_BUDGET_SECONDS = 30.0


def start_of(engine, load_ms, served=False):
    """The result's `start`: {"seconds", "source" ("opened": Eval's own timing of the open; "served": the server's
    load, as its engine reports it), "cold", "phases", "plugins", "built"}, the last four the engine's account (None
    where it reports none), with its `budget_seconds` and `file_bytes` where it reports them. None for a served engine that reports no start."""
    report = getattr(engine, "telemetry", None)
    try:
        telemetry = report() if callable(report) else None
    except Exception:   # noqa: BLE001 - an engine that cannot report has no account of its start
        telemetry = None
    core = ((telemetry or {}).get("load") or {}).get("start") if isinstance(telemetry, dict) else None
    core = core if isinstance(core, dict) else {}
    if served:
        if core.get("seconds") is None:
            return None
        seconds, source = float(core["seconds"]), "served"
    else:
        seconds, source = load_ms / 1000, "opened"
    return {"seconds": round(seconds, 3), "source": source, "cold": core.get("cold"),
            "phases": core.get("phases"), "plugins": core.get("plugins"), "built": core.get("built"),
            **{key: core[key] for key in ("budget_seconds", "file_bytes") if core.get(key) is not None}}


def budget_of(start):
    """The seconds a warm start may take: its engine's word, or WARM_BUDGET_SECONDS."""
    return float((start or {}).get("budget_seconds") or WARM_BUDGET_SECONDS)


def over_budget(start):
    """Whether a start is warm (its engine says it built nothing) and took longer than its budget."""
    return bool(start) and start.get("cold") is False and float(start.get("seconds") or 0.0) > budget_of(start)


def start_text(start):
    """A start in one line: seconds, cold or warm, its longest phases and plugins, what it built, the budget."""
    if not start:
        return "unmeasured"
    kind = {True: "cold", False: "warm"}.get(start.get("cold"), "cold or warm unknown")
    built = {name: count for name, count in (start.get("built") or {}).items() if count}
    if built:
        kind += ", built " + ", ".join(f"{count} {name}" for name, count in built.items())
    text = f"{start['seconds']:,.1f} s {kind}"
    phases = sorted((start.get("phases") or {}).items(), key=lambda item: -item[1])
    shown = [f"{name} {value:,.1f} s" for name, value in phases[:3] if value >= .05]
    plugins = sorted((start.get("plugins") or {}).items(), key=lambda item: -item[1])
    shown += [f"{name} {value:,.1f} s" for name, value in plugins[:2]]
    if shown:
        text += " (" + ", ".join(shown) + ")"
    if over_budget(start):
        text += f"; over the {budget_of(start):.0f} s warm budget"
    elif start.get("cold") is False:
        text += f"; within the {budget_of(start):.0f} s warm budget"
    return text
