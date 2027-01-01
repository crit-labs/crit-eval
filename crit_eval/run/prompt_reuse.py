"""Whether a server answers a prompt it has seen from a cache its usage does not report (protocol speed.prompt_reuse).

Eval times prompts more than once, and its suite's prompts are the same in every run. A server that keeps earlier
prompts serves those from its cache, and one that does not say so (vLLM reports cached prompt tokens only when told to)
would have the cache's speed recorded as its prefill's. So before anything is timed, the server is sent prompts it
cannot have seen, each followed by itself: a repeat that comes back much sooner than new prompts do was not prefilled."""
from ..reports import metrics
from .chat import ServerFault

# The parts whose figures a reused prompt falsifies. Follow-up turns may be served from a cache, and the request history,
# quality and image parts time nothing.
TIMED = ("speed", "heldout", "context", "concurrency")
TURN_OFF = ("start the server with its prompt cache off (vLLM: --no-enable-prefix-caching; SGLang: "
            "--disable-radix-cache; llama-server: --no-cache-prompt --cache-ram 0)")


def judge(found, rule):
    """{"status", "new_ms", "repeated_ms"} of a probe's times: unclear when new prompts come back within `clear_ms`, too
    soon to tell a cache from a fast prefill whatever the repeats took; reused when the repeats' median is at most
    `share` of the fastest new prompt and at least `least_ms` sooner; else none."""
    new, repeated = min(found["new_ms"]), metrics.median(found["repeated_ms"])
    if new < rule["clear_ms"]:
        status = "unclear"
    else:
        status = "reused" if repeated <= rule["share"] * new and new - repeated >= rule["least_ms"] else "none"
    return {"status": status, "new_ms": new, "repeated_ms": repeated}


def check_prompt_reuse(engine, protocol, parts, result, times, log):
    """Records the check in result["prompt_reuse"] (a part of its own in `times`) and raises ServerFault when the server reuses prompts without
    reporting it. Nothing is asked of an engine in process, of a server that prefills on request
    (chat-prompt-cache-v1) or says it keeps no cache (engine fact prompt_cache false), or for a run that times nothing."""
    if not set(parts) & set(TIMED) or not (result.get("engine") or {}).get("reuse_unknown"):
        return
    rule = protocol["speed"]["prompt_reuse"]
    with times.part("prompt_reuse"):
        found = engine.probe_prompt_reuse(rule["prompt_tokens"], rule["pairs"], rule["seconds"])
    result["prompt_reuse"] = verdict = {**judge(found, rule), "prompt_tokens": found["prompt_tokens"], "samples": found}
    times = (f"a new prompt of {found['prompt_tokens']:,} tokens took {verdict['new_ms']:,.0f} ms, the same prompt again "
             f"{verdict['repeated_ms']:,.0f} ms")
    if verdict["status"] == "reused":
        raise ServerFault(f"the server reuses earlier prompts without reporting it ({times}), so its prompt speed would "
                          f"be its cache's: {TURN_OFF}, then run again")
    log(f"prompt reuse: {verdict['status']} ({times})" + (
        "; too fast to tell a cache from a prefill: make sure the server's prompt cache is off"
        if verdict["status"] == "unclear" else ""))
