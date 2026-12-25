"""What a run judges of the replies of a model that writes canvases (protocol canvases): whether each canvas settled as
the checkpoint's generation config says before the engine gave its tokens."""
import math

from crit_core.canvas import temperature

# Over the threshold a rule states: what rounding may add to a mean entropy.
SLACK = 1.1


def entropy(top, heat):
    """The entropy (nats) at temperature `heat` of the law whose ranked raw log-probabilities `top` [[id, value], ...]
    a reply reports. The unreported rest is left out, so a law it matters to reads lower."""
    values = [value / heat for _, value in top]
    most = max(values)
    weights = [math.exp(value - most) for value in values]
    total = sum(weights)
    return -sum(w / total * math.log(w / total) for w in weights if w > 0)


def judge_reply(reply, rule):
    """(per canvas {"tokens", "passes", "entropy", "settled"}, failures) of a served reply ({"tokens", "top", "passes"},
    chat.ChatEngine.reply) under the prepared data's canvases rule ({"length", ...crit_core.canvas.SCHEDULE}).

    A canvas may give its tokens once its settling pass's mean entropy over the canvas, at that pass's temperature, is
    below confidence_threshold, or after max_denoising_steps passes, and gives its most likely tokens. `entropy` is the
    sum over the canvas's tokens in the reply over the canvas's length: a reply that ends inside its last canvas shows
    only some of them, so it reads low there. What the passes before settled on is not in a reply and not judged."""
    length, found, failures = rule["length"], [], []
    rows = list(zip(reply["tokens"], reply["top"]))
    passes = list(reply["passes"])
    if len(passes) * length < len(rows):
        return [], [f"{len(passes)} canvases of {length} tokens reported for a reply of {len(rows)}"]
    for k, taken in enumerate(passes):
        some = rows[k * length:(k + 1) * length]
        if not some:   # the reply ended in the canvas before, at a token it does not name
            break
        mean = sum(entropy(top, temperature(rule, min(taken, rule["max_denoising_steps"]))) for _, top in some) / length
        settled = taken >= rule["max_denoising_steps"] or mean < rule["confidence_threshold"] * SLACK
        found.append({"tokens": len(some), "passes": taken, "entropy": mean, "settled": settled})
        if not settled:
            failures.append(f"canvas {k + 1} gave its tokens after {taken} of at most {rule['max_denoising_steps']} passes "
                            f"at a mean entropy of {mean:.3g} (the checkpoint settles below "
                            f"{rule['confidence_threshold']:g})")
        others = [token for token, top in some if top and dict(top).get(token, -math.inf) < max(v for _, v in top) - 1e-3]
        if others:
            failures.append(f"canvas {k + 1}: {len(others)} tokens are not the settling pass's most likely ones")
    return found, failures


def run_replies(engine, prepared, protocol, log, skipped, extra=(), texts=True):
    """protocol canvases.replies, in place of the honesty check (quality.honesty) for a model that writes canvases: the
    engine's greedy replies to the honesty sets' prompts, and `extra` ones already served, each canvas of which settled
    by the checkpoint's own rule (judge_reply). A record in the honesty check's form."""
    honesty, top_k, rule = protocol["quality"]["honesty"], protocol["quality"]["top_k"], prepared["canvases"]
    out = {"canvases": rule}
    if not callable(getattr(engine, "reply", None)):
        return {**out, "passed": None, "reason": "the engine replies over no chat API"}
    asked = [(text["id"], text["prompt_ids"], None) for text in prepared["quality"]
             if texts and text["set"] in honesty["sets"] and text["set"] not in skipped] + list(extra)
    replies, failures = [], []
    for text_id, prompt_ids, served in asked:
        served = served or engine.reply(prompt_ids, honesty["reply_tokens"], top_k)
        if not served.get("passes"):
            return {**out, "passed": None, "replies": replies, "reason": "the server reports no passes per canvas "
                    "(crit_telemetry passes): whether a reply's canvases settled is not checked"}
        found, why = judge_reply(served, rule)
        replies.append({"id": text_id, "tokens": len(served["tokens"]), "canvases": found})
        failures += [f"{text_id}: {reason}" for reason in why]
    taken = [c["passes"] for reply in replies for c in reply["canvases"]]
    log(f"canvases: {len(replies)} served replies, {len(taken)} canvases"
        + (f" settled after {sum(taken) / len(taken):.1f} passes on average" if taken else "")
        + ("" if not failures else " - " + "; ".join(failures)))
    return {**out, "passed": not failures if replies else None, "replies": replies, "failures": failures,
            "passes_per_canvas": sum(taken) / len(taken) if taken else None}
