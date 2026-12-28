"""The scoring call crit-eval measures quality by, for an engine of your own: POST /v1/crit/score.

Copy score() into your server and give it your engine's own prefill and decode. It only reads logits and never samples,
so an engine that already serves replies has everything it needs. docs/README.md#the-scoring-call is the contract."""
import math


def row(logits, token, top):
    """[token, its log-probability, the `top` most probable tokens as [token, log-probability]] from one position's raw
    logits, natural log, before any temperature or penalty. (With torch: log_softmax and topk on the device.)"""
    peak = max(logits)
    norm = peak + math.log(sum(math.exp(value - peak) for value in logits))
    ranked = sorted(range(len(logits)), key=lambda i: -logits[i])[:top]
    return [token, logits[token] - norm, [[i, logits[i] - norm] for i in ranked]]


def score(request, prefill, decode):
    """The call's answer to `request`, its JSON body. prefill(prompt_ids) runs the prompt as the engine prefills a reply's
    and returns (the logits of every prompt position, a state to decode from); decode(state, token) appends the token
    to the text, one decode step as for a reply, and returns the logits after it."""
    prompt, continuation, top = request["prompt_ids"], request["continuation_ids"], request["top_logprobs"]
    logits, state = prefill(prompt)
    # The logits at a position predict the token after it: the prompt's first token has no row, and the last position's
    # logits give the continuation's first row.
    rows = ([row(logits[i], token, top) for i, token in enumerate(prompt[1:])]
            if request.get("prompt_rows", True) else [])
    after, decoded = logits[-1], []
    for i, token in enumerate(continuation):
        decoded.append(row(after, token, top))
        if i + 1 < len(continuation):
            after = decode(state, token)   # the text's own token, whatever the engine would have chosen
    return {"prompt": rows, "continuation": decoded}
