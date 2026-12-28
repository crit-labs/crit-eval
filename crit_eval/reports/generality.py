"""The generality gate's judgement (protocol heldout.generality) of the paired held-out part's rounds
(crit_eval.run.generality).

Each round gives one figure per prompt, the mean log ratio of candidate to baseline decode speed over the round's
lengths, and one for all prompts together, their mean. A prompt, or the whole, fails when its slowdown is both larger
than the tolerance and significant: a one-sided t test over the rounds. The false alarm rate of an engine compared
with its equal is shared out: half to the overall figure, half over the prompts.
"""
from functools import lru_cache
import math

from . import metrics


@lru_cache(maxsize=None)
def t_quantile(p, df):
    """Student's t quantile for 0.5 < p < 1: Simpson's rule on the density, inverted by bisection."""
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def density(x):
        return scale * (1 + x * x / df) ** (-(df + 1) / 2)

    def below(t, steps=2000):
        h = t / steps
        return 0.5 + h / 3 * (density(0) + density(t) + sum((4 if i % 2 else 2) * density(i * h) for i in range(1, steps)))
    low, high = 0.0, 1.0
    while below(high) < p:
        high *= 2
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if below(middle) < p else (low, middle)
    return high


def log_ratio(cell):
    """The log of candidate over baseline decode speed for one prompt at one length."""
    return math.log(cell["candidate"]["decode_tps"] / cell["baseline"]["decode_tps"])


def judge(values, tolerance, level):
    """One figure's verdict from its value per round (log ratios): the change, the bound its true value lies below with
    1 - level confidence, and whether it fails."""
    n = len(values)
    mean = sum(values) / n
    error = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
    upper = mean + t_quantile(1 - level, n - 1) * error
    return {"change": metrics.change(mean), "standard_error": error, "at_most": metrics.change(upper),
            "tolerance": tolerance, "failed": metrics.change(mean) < -tolerance and upper < 0}


def verdict(measured, settings):
    """Every figure's verdict: {"overall": ..., "prompts": {id: ...}, "failed": [names]}. settings: protocol heldout."""
    rule, rounds = settings["generality"], measured["rounds"]
    by_prompt = {pid: [sum(map(log_ratio, row["prompts"][pid])) / len(row["prompts"][pid]) for row in rounds]
                 for pid in rounds[0]["prompts"]}
    overall = [sum(values) / len(values) for values in zip(*by_prompt.values())]
    share = float(rule["overall_share"])
    level = float(rule["false_alarm"])
    found = {"overall": judge(overall, float(settings["tolerance"]), level * share),
             "prompts": {pid: judge(values, float(settings["prompt_tolerance"]), level * (1 - share) / len(by_prompt))
                         for pid, values in by_prompt.items()}}
    found["failed"] = [name for name, row in (("overall", found["overall"]), *found["prompts"].items()) if row["failed"]]
    return found
