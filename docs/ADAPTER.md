# The eval-v1 adapter

[Overview](README.md) · [Measurements](MEASUREMENTS.md) · [Context](CONTEXT.md) · [Adapter](ADAPTER.md)

An engine joins with a Python file exporting `create_eval_engine(context)`;
[examples/mock_adapter.py](../crit_eval/examples/mock_adapter.py) is a complete example.

The adapter is loaded as a module of a package of its own folder: import the code beside it
relatively (`from .engine import Engine`), so `crit eval ab` can load two packages whose modules
share a name. The folder is also on `sys.path`, but Python keeps one module per top-level name, so
a second adapter whose absolute import names a module the first one's folder provided is refused.

`context` holds `model` (the `--model` directory), `config` (the `--config` JSON, given as text or a file),
`speculative` (false when the harness wants plain one-token decoding for the speculative match check
from a second engine) and, with a [required context](CONTEXT.md), `context_tokens`. Size the KV
cache and every length-dependent table for it at load and report `max_context` of at least it. The returned
object provides:

| Method | Returns |
| --- | --- |
| `info()` | The engine's facts: three required, the rest optional ([below](#what-info-states)) |
| `generate(prompt_ids, max_new_tokens, on_tokens)` | Greedy, stop tokens disabled, exactly `max_new_tokens` tokens. Call `on_tokens(list)` as soon as tokens reach the host. Return `{"tokens": [...], "rounds": int or None}` (target passes after prefill); optional `accepted` (drafts accepted per round), `verify_ms` and `draft_ms` (device time in verify passes and draft steps), `expert_reads` and `expert_hits` (the decode's routed expert reads and those its device expert cache served, integers: the hit rate the [memory tiers](MEASUREMENTS.md#memory-tiers) price), `prefill_ms` and `first_token_ms` (the engine's own time in the prefill and to its first token: the time to first token beyond them is the host's, [Measurements](MEASUREMENTS.md#limits)), and for a model that writes canvases `passes` (the denoising passes of each canvas, a list, [canvas models](MEASUREMENTS.md#canvas-models)). An engine behind a chat API, which sees only text, returns `served` (`prompt_tokens` and `output_tokens` as its server counted them): its reply may end early, and `tokens` only identify the text |
| `replay(prompt_ids, continuation, on_tokens)` | Optional. The speculative loop on a fixed continuation: drafts accepted while they equal its next tokens, each correction or bonus token taken from it, exactly its tokens emitted. Same return fields |
| `generate_plain(prompt_ids, max_new_tokens, on_tokens)` | Optional, speculative engines. Plain greedy on the loaded engine: one token per target pass, no drafting. Same contract as `generate`. crit-eval then runs the speculative match check on this engine instead of opening a second one with `speculative` false |
| `generate_sampled(prompt_ids, max_new_tokens, on_tokens, sampling, logprobs=None)` | Optional. Sample at `sampling`, which names every field (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`; `top_k` 0 is no filter), stop tokens disabled; same return fields as `generate`. An engine that applies only some fields lists them as the attribute `sampling_fields`: crit-eval then sends only those, and needs every field whose value is not neutral. With `logprobs` n, also return `logprobs`: per token `{"token", "logprob", "top": [[token, logprob], ...n]}`, the model's own log-probabilities before temperature and filters. Without it the engine has no sampled decode ([Sampled speed](MEASUREMENTS.md#sampled-speed)) |
| `telemetry()` | Optional. The engine's own counters since it opened, `{"expert_cache": {"reads", "hits", ...}, ...}` (as Core's engine and crit serve's `/health` `engine_telemetry` report them). crit-eval reads it before and after each speed suite (`result.telemetry`); an engine whose experts the device cannot all hold and whose `generate()` results carry no `expert_reads` and `expert_hits` has its expert misses priced at that hit rate ([memory tiers](MEASUREMENTS.md#memory-tiers)). Return None, or leave it out, when there is nothing to report |
| `score(prompt_ids, continuation_ids, top_k, prompt_rows=True)` | Optional. The fixed quality texts scored as the engine computes them, for `crit eval run --only quality` without a server: `{"prompt": [...], "continuation": [...]}`, a row `{"logprob": the token's, "top": [[id, logprob], ...top_k]}` for every prompt token after the first from one prefill (none without `prompt_rows`) and for every continuation token from the decode forced to it. Development evidence ([Quality](MEASUREMENTS.md#quality)): reported, never a gate result |
| `generate_images(messages, max_new_tokens, on_tokens)` | Optional, for an engine that takes images: `generate`'s fields for chat messages holding images, and `prompt_tokens`, the prompt's tokens with its images' rows. Without it the [image cases](MEASUREMENTS.md#images) are not sent |
| `close()` | Release the engine. Optionally return its close's report, `{"returned": true, false or null (not judged), "message", ...}`: whether the device got back what the engine's load took (crit's Core measures every close, `crit_plugins.lifetime`). crit-eval records it where it opens an engine again (the lower-context round: `lower_context.close`, `required_again.close`), and a close that did not return its memory fails that round with the report, since the next engine would open beside the leak |

## What `info()` states

`name`, `configuration` (the settings actually applied) and `max_context` are required, and an engine that drafts says
so with `speculative` true. Every other field is optional: it adds a limit, a gap or a check, and without it the
result says what is unmeasured.

| Field | What it states | What reads it |
| --- | --- | --- |
| `bytes_per_pass` | The weight bytes one target pass reads (no gathered embeddings), plus the recurrent state | The decode's pass floor ([limits](MEASUREMENTS.md#limits)); without it, the stored model's |
| `host_bytes_per_pass` | `{"link": ..., "cpu": ...}`: of those, the bytes copied over the host link and the bytes the CPU computes from host memory | The same floor; without it an engine whose weights exceed the device's memory is priced by the model's [memory tiers](MEASUREMENTS.md#memory-tiers) |
| `kv_bytes_per_token` | The device bytes one more token of context takes in the engine's caches, at the precision it stores them, every cache counted, a draft layer's too | The decode, long-context and first-token floors and the memory fit (`context.fit`); without it they leave the KV out and say it is missing |
| `draft_width`, `draft_bytes_per_step`, `drafts_per_pass`, `draft_ms` | The most tokens drafted a round, the bytes a draft step (one pass of the drafter) reads, the drafts it yields (1 by default; a block drafter's whole block) and its time | The projections over draft widths and the decode ceiling |
| `wider_draft` | `{"width": W, "config": overrides}`, opening the engine with a draft width W wider than its own | The drafts accepted per round beyond its width: the run opens it once more after its own engine |
| `prompt_activations` | The activation format of the quantized matrices' prompt GEMMs, `bf16`, `fp16_acc`, `fp8`, `stored` or `pair` (each activation row the sum of two in the stored format): one for every quantized format, one per stored format (`{"nvfp4": "fp16_acc", "fp8": "fp8"}`), or shares of a format's FLOPs (`{"nvfp4": {"fp16_acc": 0.93, "bf16": 0.07}}`) | With the quality gate, the reachable prefill ceiling |
| `exact_variants` | Configuration overrides that each switch one matrix group or arithmetic choice back to exact: `{"nvfp4 prompt GEMMs exact": {"prompt_fp4": false}}`, or `{name: {"config": overrides, "description": text}}` | `crit eval run --attribute-drift` |
| `exactness` | `{"asked": {...}, ...}`, the levels its decode and prompt rows keep; an engine built from crit's plugins states it | The `exactness` gate and what the honesty check asks ([exactness setting](MEASUREMENTS.md#exactness-setting)) |
| `prompt_cache` | `false` when the engine keeps no prompt cache; leave it out when it has one | The follow-up turns are then not sent (protocol `followup`) |
| `replay`, `plain` | `true` when `replay()` or `generate_plain()` exists | The [pinned continuation](MEASUREMENTS.md#pinned-continuation) and the [speculative match](MEASUREMENTS.md#speculative-match) |
| `native_libraries` | Paths of the native libraries it loaded | The result records each one's SHA-256 and size, its path relative to the checkout or `~`, or the file name alone inside another user's directory |
| `kernel_work` | Work estimates per kernel, and the prefill-floor term and weight format it belongs to | `crit eval kernels` ([Kernel profile](README.md#kernel-profile)) |

## How a run uses it

The adapter calls the engine's code; the harness computes every metric and records the
configuration, host, model and suite identities, every sample and the generated tokens. The quality
gate is judged through crit serve, on the engine's scores of fixed text from the paths it serves with
([Engines behind a server](README.md#engines-behind-a-server)). An adapter whose engine has `score()`
gets the same figures as development evidence (`quality.evidence` `development`): the sets are scored
and judged against the budget, status says so, and the gate stays unmeasured, since nothing shows the
scores come from the serving paths and there are no served replies to check them against.

One `crit eval run` opens engines one after another in the same process, never two at once: at the
lower context, at the required context and, unless the engine declares `plain`, a plain one for
the speculative match. Loading dominates a round for engines that stream weights from host memory, so an
adapter may keep host-side weights (for example pinned expert records) in the process and hand them
to the next engine it opens for the same model. Under `crit run ... eval` the served candidate's engines
are built in one resident host process for the same reason: the run's context is built again where
the lower context ran, and an adapter that keeps host-side weights in the process finds them there.
An adapter that keeps such weights frees them in an optional module-level `release()`, which `crit eval ab` and the generality gate's rounds call
once after its last round; `ab` loads an adapter both engines share once, so its engines find what the other one
kept, and records each engine's load time per round (`load_seconds`). Core's adapter keeps its plugins' host-side
stores this way (a large MoE's experts packed in host memory), so `ab --package` builds its engines again every round
without building those again.
Build everything on the device fresh for each engine:
KV cache, expert or weight caches, workspaces and graphs. Device state carried over from an earlier
engine would bias the lower-context comparison.

Within one engine, nothing a request leaves behind may change a later result. Caches
may stay warm, but their contents must be complete and correct whenever they are read: crit-eval's
request-history gate compares outputs on the freshly opened engine with outputs after every
other part, long-context requests included.

A crit engine needs no adapter of its own: it is a plugin package (`plugins/` and the `configuration.json` whose
`plugins` selection names them, [crit's plugins](https://github.com/crit-labs/crit/blob/main/docs/PLUGINS.md)), and
`crit eval run --package DIR` (also `precheck`, `pin`, `ab --package/--package-b` and `kernels`) measures it through
Core's eval-v1 adapter, `crit_core/eval_adapter.py`, which opens the package through Core's loader with `--config`
over its `configuration.json`.

Core's adapter generates greedily with stops disabled, offers `replay`, `generate_sampled` with log-probabilities,
`score` (for `--only quality` in process) and, when the engine drafts, `generate_plain`, returns each generation's
`prefill_ms` and `first_token_ms`, and reports the engine's facts (`plugins`, `draft_width`, `bytes_per_pass`,
`prompt_activations`, `exact_variants`, `wider_draft` and the rest). Where the package or the chat template names the
markers around reasoning, the adapter says `thinking_budget` and its `generate` takes `thinking_tokens`: the reasoning
ends there as `crit serve` ends it, and the result's `answer_tokens` are the reply without it, which retrieval judges.

An engine behind an OpenAI-compatible server needs no adapter:
[`crit eval run --url`](README.md#engines-behind-a-server) measures it through the server, quality
included.

crit serve reaches a crit engine through Core's loader as well
([serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md)): a package holds no adapter for either. An
adapter file of your own is for an engine outside crit.
