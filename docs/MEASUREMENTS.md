# crit-eval measurements

[Overview](README.md) · [Measurements](MEASUREMENTS.md) · [Context](CONTEXT.md) · [Adapter](ADAPTER.md)

This page explains every measurement, limit and gate. The [guide](README.md) says how to run crit-eval and read a
result.

| To find | Read |
| --- | --- |
| What every request asks | [One request per case](#one-request-per-case) |
| The speed scores | [Speed](#speed) ([scores](#the-scores), [steady state](#steady-state), [stalls](#stalls), [tool calls](#tool-calls), [energy](#energy), [start](#start), [the clock](#the-clock), [host quiet](#host-quiet)), [Sampled speed](#sampled-speed), [Pinned continuation](#pinned-continuation) |
| The physical limits and the gaps to them | [Limits](#limits) ([device](#device-ceilings), [prefill](#prefill-ceiling), [first token](#time-to-first-token-floor), [decode](#decode-headroom), [gaps](#gaps), [noise](#noise), [several GPUs](#several-gpus), [memory tiers](#memory-tiers)) |
| How quality is judged | [Quality](#quality) ([modes](#quality-modes), [how a set is judged](#how-a-set-is-judged), [honesty](#honesty), [the reference](#the-reference), [reference packages](#reference-packages)) |
| What must be exact | [Exactness setting](#exactness-setting), [Speculative match](#speculative-match), [Sampling check](#sampling-check), [Request history](#request-history), [Follow-up turns](#follow-up-turns-and-the-prompt-cache), [Forks](#forks-in-the-relaxed-setting) |
| What a run covers | [Profiles](#profiles), [Run timing](#run-timing), [Held-out prompts](#held-out-prompts-and-generality), [Prompt-length jitter](#prompt-length-jitter), [Closed and open tracks](#closed-and-open-tracks) |
| Several requests at once | [Concurrency](#concurrency), [Open loop](#open-loop) |
| Models that write canvases, engines that take images | [Canvas models](#canvas-models), [Images](#images) |
| Tools beside a run | [Full-vocabulary comparison](#full-vocabulary-comparison), [Served benchmark outcomes](#served-benchmark-outcomes) |

## One request per case

Every request Eval sends for a suite case is built by one function ([requests.py](../crit_eval/run/requests.py)
`case_request`, protocol `requests.cases`) from the case's one definition: its prompt (the token ids `prepare` froze,
and for a server the chat messages and tools they render from) and its output tokens. It decodes greedily, with stop
tokens off, no prompt cache, no log-probabilities and no reasoning budget. The cases are the speed cases, the held-out
prompts, the follow-up turns, and each long-context curve and retrieval point.

A part that asks a case otherwise may change only the fields its entry in `requests.overrides` declares, and the request
records them (`overrides`):

| Part | What it changes |
| --- | --- |
| Sampled suite | Samples at a seed |
| Held-out prompts, the paired rounds too | Sampled at a seed, cut to their drawn length |
| Curve points | Cut to their drawn length; the first asks for log-probabilities |
| Retrieval | Adds the reasoning budget |
| Follow-up turns | May be served from a prompt cache |
| Speculative match | Decodes plain |
| Pinned continuation | Is replayed |

Two replies are compared only when their requests are the same, overrides included: a speed case records the request its
reply answers (`request_sha256`), and the concurrency part compares a batched reply with it only when the level asked
the same.

## Speed

Decode speed is sampled decode: the [sampled suite](#sampled-speed)'s score is the decode KPI. The greedy suite below
measures the same cases at temperature 0 for whatever compares texts (speculative match, repeated requests, the pinned
text). Its decode score is reported as `decode_greedy`, comparison only. Without a measured sampled suite decode is
unmeasured, and `status` says why.

[suite/speed.json](../crit_eval/suite/speed.json) holds six greedy cases, each generating 256 tokens:

| Case | Prompt | Why |
| --- | --- | --- |
| `chat` | short prose question | everyday chat |
| `code` | write a Python module | code drafts most easily |
| `math` | multi-step word problems | reasoning |
| `tool-call` | coding agent with tool definitions and one file read, asked for edit calls | tool calls with code payloads |
| `long-summary` | 3,584-token document, summarize | long-context prefill and decode |
| `agent-long` | 14,336-token agent session: tools, task, a grep, eight file reads, edit request | agent turns over a long history |

Agent cases render [tools.json](../crit_eval/suite/agent/tools.json) and frozen tool results
([suite/agent](../crit_eval/suite/agent)) with the model's chat template. `agent-long` needs 14,592 tokens of context;
an engine with less skips it and its decode score is incomplete. Stop tokens are disabled; output past the model's end
token is flagged `stop_crossed`.

**Repetitions.** A case runs one warmup and one measured repetition, compared with each other. When their decode speed
or time to first token spread by more than 5%, or their outputs differ, the case gets a second repetition, and a third
when those two disagree in turn ([protocol.json](../crit_eval/protocol.json) `speed.extra_repetition`). The case's KPIs
are the medians over its measured repetitions. `--repetitions N` asks for N, a third only when they disagree. One is
enough on a quiet device: re-scored from their first repetition alone, 23 Qwen3.8-27B results kept their scores within
0.1% (4% at worst).

The **repeatable** gate compares every output of a case decoded more than once, the warmup's included. A case decoded
once (a staged run's stage 1, a long case in stage 2) is not compared, and with no case compared the gate is unmeasured.
The run-to-run spread too comes from the cases measured more than once (`headroom.noise` `repeated_cases` of `cases`);
without any, it and the greedy standard error are unmeasured.

### The scores

Time to first token gives prefill, the remaining tokens decode.

| Score | What it is |
| --- | --- |
| **Decode** | The geometric mean of the six case medians; each case also reports tokens per round |
| **Prefill** | The geometric mean of prompt tokens ÷ TTFT over `long-summary` and `agent-long` (`prefill_cases`) |
| **TTFT** | The geometric mean of TTFT in ms over every case, where short prompts expose fixed costs |

A long case has the same prompt tokens for every model, so some models need it fitted (`fitted_cases`). Where the
conversation in the model's chat template is longer than the case's prompt tokens (Inkling-2-Mini writes `agent-long` in
15,909, past 14,336), the last file reads the closing request does not name are left out. Where the document is too few
tokens under the model's tokenizer to fill them (GLM-5.3-Flash, 13,734), it goes on with the suite's long document. The
result's `speed_fitted` says which cases were fitted and how. A case that fits as it is stays as it is.

A model that no fitting helps cannot be asked the case. Prepare records such a case under `speed_unmeasurable` with the reason
(`unmeasurable_cases`), and the scores aggregate over the cases left. The result is **partial**: `status` says so on its
first line (`PARTIAL:` and the cases), its status JSON carries `partial`, and results scored over different case sets
are not compared.

### Steady state

A case is measured at the speed it settles to (protocol `speed.steady_state`), so an engine that adapts to what it
serves, such as a device cache filling with the experts a case routes to, is measured once it has adapted.

- Before the first measured repetition, a request whose decode speed differs from the request's before it by more than
  10% stands as one more warmup, until two consecutive requests agree or the case's warmups are done.
- The warmups are done after four that decoded 1,024 tokens between them, and after 16 in any case. A case still varying
  then is judged by the disturbed check, which like the extra repetition applies from the first measured repetition on.
- In a staged run a case's warmup is its first stage's request, measured before the other cases ran. A first measured
  repetition that agreed only with that one is provisional: when the next request differs from it by more than 10%, it
  stands as one more warmup.
- The sampled suite does the same on the time per target pass, asking the first measured seed again.

Each case records `steady_state`: its `warmup_runs`, how many of them the drift `added`, whether its first measured
repetition agreed with the request before it (`steady`) and the `drift`, its decode speed over the case's first
request's, less one.

### Fresh decode

Reported, not judged (protocol `speed.fresh_decode`). An engine that adapts its cache to a prompt, or drafts from its
earlier replies, decodes a prompt it has just served faster than a new one. Each suite therefore records
`fresh_decode_score`, the geometric mean of each case's first request before its warmups (with a pinned continuation,
its first free generation), and `repeat_speedup`, the settled decode over it. `status` shows the greedy suite's
first-time and settled decode side by side, since that suite runs each prompt first.

### Output that varies

An engine whose greedy reply changes between repetitions (an expert cache that moves experts between CPU and GPU
arithmetic, which round differently) decodes texts whose speeds differ by content. Such a case gets the extra
repetitions and the median over them as any other, and records `output_varies`, its distinct replies and their decode
spread. The disturbed check compares repetitions of the same reply only. The repeatable gate fails on it.

### Stalls

Reported, not judged: a smooth decode average can hide a stream that pauses. Every request records the host time each
streamed chunk arrives (a server's stream events, an adapter's `on_tokens` calls). Each speed case reports `stalls`: the
longest and the p99 gap between chunks after the first token, the larger over its measured repetitions, in ms and over
the case's median `round_ms` (`max_gap_rounds`, `p99_gap_rounds`). A speculative engine sends several tokens per chunk,
so these are chunk gaps, not token gaps. A reply in fewer than three chunks leaves them unmeasured.

### Tool calls

Reported, not judged: a fast agent turn is worth nothing if its calls do not parse. On `tool-call` and `agent-long` Eval
reads the calls in the case's first measured output, up to the model's first end token, in the format the case's own
prompt shows: `<tool_call>` holding `{"name", "arguments"}` JSON (Qwen3, Hermes), a `<function=NAME>` block with one
`<parameter=KEY>` block per argument (Qwen3.5 on, Qwen3-Coder), or the name and an `<arg_key>` and `<arg_value>` pair per
argument (GLM, Hy4.1-flash), plus the calls a server parsed itself (streamed
`tool_calls` deltas). A template in another format leaves it unmeasured. Each case records `tool_calls` (`format`,
`valid`, `invalid`, `truncated`, `calls`):

- **valid**: it parses and names a tool of [tools.json](../crit_eval/suite/agent/tools.json) with arguments it declares,
  of their declared types, and every required one;
- **truncated**: the output-token limit cut it before it closed, which is not counted as invalid;
- **invalid**: anything else, with the first reason in `status`.

### Energy

Reported, not judged ([energy.py](../crit_eval/run/energy.py)). While a round's speed suites run, a side thread reads
the engine's GPUs through NVML every 50 ms: the energy counter (`nvmlDeviceGetTotalEnergyConsumption`) where every GPU's
driver has it, else the power draw (`nvmlDeviceGetPowerUsage`) integrated between readings (`energy.source`
`energy_counter` or `power`). Several GPUs are added up. Before the suite's first request it reads the device at rest
with the engine loaded for 2 s (`energy.idle_watts`).

| Figure | What it is, over a case's measured repetitions |
| --- | --- |
| `joules_per_prompt_token` | The energy from the call to the first token over the prompt tokens (a server's own count) |
| `joules_per_output_token` | The energy from the first token to the last over the tokens after the first |
| `average_watts`, `peak_watts` | The joules over the seconds of the requests, and the highest power reading over them |

Each suite's `energy` holds the geometric means, per prompt token over `prefill_cases`. The figures are the whole
device's, idle draw included, and a power reading the driver averages over its own window lags a short request. Without
NVML or a GPU it can find, with `CUDA_VISIBLE_DEVICES` hiding every GPU, or for requests a resumed round's journal
answered, `energy` is `unmeasured` with the reason.

### Start

Reported, not judged ([start.py](../crit_eval/run/start.py)). The result's `start` is how long the engine took to open:
`seconds`, timed by Eval (`source` `opened`) or, behind a server, the load as the engine reports it (`source` `served`).
Where the engine's telemetry accounts for it (crit Core's `load.start`), it also holds `phases` (the load's steps),
`plugins` (each plugin's import and factory), `built` (new entries in the kernel and plugin caches) and `cold`, true
when it built anything a later start reopens. `status` marks a warm start past its budget, the one crit
serve and `crit run serve --check` hold it to: the engine's own (`budget_seconds`, longer where a start reads tens of GiB),
else 30 s. `compare` marks a start 3 s and 20% slower than the first result's.

### The clock

Eval times with the unsteered clock (`CLOCK_MONOTONIC_RAW`) where the system has one, because time synchronization can
make the usual one run fast or slow: under WSL2 by 3 to 6 % for hours. The result's `timing.clock` compares them over
the run: `system_rate` is how fast the system's clock ran against Eval's, and `run_rate` how fast Eval's ran against the
host's clock, where a virtual machine shows it (Hyper-V, WSL2 and KVM, read as root). `problem` says what is off by more
than 0.1 %, and `crit eval status` starts with it. Nothing is adjusted and no clock is set. With `system_rate` off, Eval's
figures are right and an engine's own are not. With `run_rate` off, Eval's are wrong too: measure again.

### Host quiet

An engine that computes on the host (its `host_bytes_per_pass` declares `cpu` bytes: a CPU expert tier) slows down with
whatever else the host runs. The `host_quiet` gate (protocol `speed.host_quiet`) covers its greedy, sampled and
lower-context speed cases:

- Each case records `host_other_cpu_cores`, the CPU cores other processes kept busy while it ran.
- A case measured while they held more than `max_other_cores` (1) waits up to `wait_seconds` (60) for the host to
  quieten, read over 2 s windows, and is measured once more, warmups included. It keeps the second measurement and
  records `host_quiet` (the limit, and in `measured_again_after` the cores before, the wait, the cores after and whether
  the host quieted).
- The gate fails when a speed or sampled speed case was still measured above the limit, naming the case and its cores.
  Such an attempt is not certified: measure it again with the host to itself.

The gate passes for an engine that computes nothing on the host, and is unmeasured where the host gives no CPU time.

## Sampled speed

Real requests sample, and an engine that speculates only on greedy requests decodes them one token per pass. The six
speed cases therefore run a second time at the model's own sampling.

**The sampling** is the `sampling` that `crit eval prepare` freezes from the model's `generation_config.json`:
temperature, top_p, top_k and min_p when it sets `do_sample` (temperature 1.0 when it names none), else temperature 1.0
with no filters (`sampling_source` `generation_config` or `protocol_default`). Only the user may choose other settings:
`crit eval prepare --sampling temperature=0.6,top_p=0.95,top_k=20` (temperature required; top_p, top_k and min_p
optional) freezes those as `sampling_source` `override`. Engine builders never choose it: a speed won at a lower
temperature is not the speed the model's requests get. Results record the source, `status` and `report` label an
override, and decodes at different settings or sources are not compared.

**What a request names.** Every sampled request names every field, so no engine default (a model card's presence
penalty, say) changes the distribution: the prepared settings, the filters they leave unset off (`top_p` 1, `top_k` 0,
`min_p` 0), `repetition_penalty` 1, `presence_penalty` and `frequency_penalty` 0, and the seed. Greedy requests name the
penalties at those neutral values too. An adapter's engine samples through `generate_sampled` ([Adapter](ADAPTER.md)), a
server gets the fields in the `/chat/completions` body. An engine that lists the fields it applies (crit serve's
`supported_sampling_parameters`, an adapter's `sampling_fields`) gets only those, and one that cannot apply a field the
settings set, or cannot sample, has no sampled decode.

**Seeds.** The warmup has seed 0, repetition 1 seed 1, and there is no extra repetition: different seeds decode
different texts, whose tokens per round differ, so their speeds disagree by content, not noise. For the same reason a
disturbed device is judged on the time per target pass (`round_ms`). One seed is enough for the score: re-scored from
one, 23 Qwen3.8-27B results kept theirs within 0.8%, while single cases moved by up to 23%. The warmup's own speed is
not used, since it asks for the [sampling check](#sampling-check)'s log-probabilities, which cost some engines 4 to 8% a
pass.

**The error.** Each decode score carries its relative standard error (`decode_se`: per case, the spread of the
repetitions' logarithms over the square root of their count, combined over the cases), and each sampled case the
repetitions it would take to reach `sampled_speed.adaptive.target_se` (3%). With one seed both are null and `status`
says the error is unmeasured. `--adaptive-sampled` (off by default) continues a case at the next seeds until its error
reaches the target or it has 9 repetitions; `sampled_speed.adaptive` records the rule, a fixed `--repetitions` is never
extended, and an adaptive decode compares only with decodes measured the same way. A baseline change within two standard
errors of the difference is named as within the noise.

**The score.** The **sampled decode score**, the geometric mean of the case medians, is the decode KPI
(`status.kpis.decode`, with `suite` "sampled"). Its headroom and ceiling, the decode goal and the stop record's decode
follow it, and baselines compare it at the same sampling. The greedy decode stays beside it
(`status.kpis.decode_greedy`), and prefill, time to first token and the speculative match stay on the greedy suite.

## Sampling check

A speculative engine must keep the distribution it samples from. Correct speculative sampling does so exactly: accept a
draft d with probability min(1, p(d) / q(d)), where p is the target's processed distribution and q the drafter's, and on
the first rejection sample from the normalized residual max(p − q, 0); a greedy draft is q one-hot.

Under sampling there is no single right token, so Eval checks the distribution:

1. Each speed case's sampled warmup (seed 0) returns each emitted token's log-probability and its top 20 alternatives
   (`sampling_check.replies` "warmup"). A run without warmups, or an engine that cannot serve one with
   log-probabilities, gets one more sampled reply per case after the suite (seed 7, "own request"). The
   log-probabilities must be the model's own, before temperature and filters, as the [honesty check](#honesty) verifies
   them for greedy replies.
2. For every position Eval rebuilds the processed distribution from them (temperature, then top_k, top_p and min_p),
   with the unreported rest of the vocabulary as one last alternative.
3. A position is judged when the reported alternatives determine that distribution: top_k keeps only reported tokens,
   the top_p or min_p edge falls among them whatever the rest holds, or the rest's processed mass is known within 0.1%.
   The others are reported as `unresolved`, typically flat positions under top_p with top_k above 20 or none.
4. Every judged token gets u = (mass of the more likely alternatives, the unreported rest last) + V × p(token), with V
   uniform from a seeded generator. When every token was drawn from its processed distribution u is uniform on [0, 1],
   so over n tokens z = (mean u − ½) / √(1 / 12n) stays near 0. A sampler that favours likely tokens, such as one that
   accepts drafts by greedy match, pulls z far below 0: taking the likeliest token half the time gives about −19 over
   1,500 tokens.

The `sampling` gate fails when |z| exceeds 4 or a judged token falls outside its processed distribution, and is
unmeasured with fewer than 256 judged tokens. The Kolmogorov-Smirnov distance is reported.

## Pinned continuation

Slightly different arithmetic yields different text and draft acceptance. `crit eval pin` records one engine's plain
greedy output of every speed case (it must repeat exactly) as the data directory's one `continuations.json`, identified
by the sha256 of its token ids. When it exists and the adapter declares `replay`, `run` measures every speed KPI by
replaying that text through the engine's speculative loop, so every engine decodes the same tokens. Two free generations
per case still feed the repeatable gate and the speculative match. `speed.decode_text` records which text was decoded.

## Limits

### Device ceilings

The device's rates come from `crit eval probe` on the target machine; pass its file with `run --device`
(`--bandwidth GBS` overrides the bandwidth). It builds [probe/device_probe.cu](../crit_eval/probe/device_probe.cu) with
`nvcc` for the device's own architecture, runs it three times and keeps medians.

| Field | What is measured |
| --- | --- |
| Copy bandwidth | 2 GiB device-to-device copies, read plus written |
| `tflops` | Dense cuBLASLt GEMMs with FP32 accumulation at prefill-like shapes: BF16, FP8 E4M3 and NVFP4 (16-element E4M3 block scales) |
| `mma_tflops` | Raw tensor cores, `mma.sync` with operands in registers on every SM: `bf16` and `fp16` into FP32, `fp16_acc` FP16 into FP16, `fp8` E4M3 into FP32 from sm_89, and on sm_120a `nvfp4` (E2M1 with E4M3 block scales) and `fp4_fp8` (E2M1 times E4M3). There `fp8` and `fp4_fp8` take the faster of `kind::f8f6f4` and the block-scaled `kind::mxf8f6f4` with unit scales |
| `host_to_device_gbs`, `device_to_host_gbs` | Host link rates by transfer size (64 KiB to 256 MiB, keyed by bytes): pinned copies, pageable copies and, to the device, a kernel reading mapped pinned memory |
| `host_memory_gbs` | Read, write and copy over 1 GiB buffers on every hardware thread, read on one; best of five passes. The [memory tiers](#memory-tiers) and the [batched ceiling](#the-batched-ceiling) price host bytes with it |
| `cpu_gflops` | FP32 fused multiply-adds on every hardware thread and on one, in the widest vectors the build targets (`cpu_isa`, `host_threads`). Both also price arithmetic on the CPU with it |
| `host_expert_gbs`, `host_expert_isa` | The CPU expert lane, below |
| `host_turn_us` | The turn to the host, below |
| Memory | Total and least free device memory, host memory |

Every floor takes each format's best probed rate, GEMM or raw (`headroom.rates` records the rate and whether `cuBLASLt
GEMM` or `raw MMA` achieved it), because cuBLASLt's GEMMs are not every device's best kernels: on an RTX 5090 its BF16
GEMM reached 185 to 215 TFLOPS where the BF16 tensor cores run 251.

**The CPU expert lane** is what a CPU tier computing expert misses reaches: crit's integer block rows (4-bit weights
against int8 activations, one FP32 step a block) as GB/s of weight bytes over 512 MiB at 1, 3 and 8 tokens an expert on
one thread per core, and at 3 tokens beside expert-sized pinned copies, both rates over the same window
(`with_link_cpu`, `with_link_link`). The placement prices misses on the CPU at the one-token rate, never above the read
rate, and a CPU/link split at the two concurrent rates' sum. A probe without the lane prices them at the read rate, an
upper bound.

**The turn to the host** is what a layer pays to send its rows to the host and get the answer back: a row written on the
device, copied to pageable host memory, copied back and synchronized (the median of 64). The placement adds one turn a
routed layer to the floors with misses on the CPU (`cpu`, `split`; `host_turns_ms` is that part), and none to the
link's. It too is a floor: a loaded engine pays more than the idle probe (131 us in the probe on an RTX 5090 under WSL2,
378 to 415 us in an engine with a 65 GiB registered store), so which miss path wins is the engine's to measure. `crit
plugins offload` gives expert-offload `misses: auto` where the floors rank the CPU first.

### Prefill ceiling

`prepare` counts arithmetic per token from safetensors or GGUF headers and config
([ceiling.py](../crit_eval/limits/ceiling.py)):

- 2 × rows × columns for every projection in its stored format: BF16, FP8 or NVFP4, a GGUF's block types at the FP8 rate
  and its MXFP4/NVFP4 at the NVFP4 rate. Gathered embeddings, the vision tower, draft layers and the output head are
  left out. `matmul_flops_stored` keeps the sum over every stored matrix.
- A routed expert's projections by the share of a layer's experts one token uses (`expert_share`). A config that states
  no routing leaves the experts out, and `missing` says so.
- 4 × heads × head dim per query-key pair in each full-attention layer, and the chunked linear-attention recurrence.

The floor is the matmul FLOPs at each format's best probed rate, attention at the faster of the BF16 and FP8 rates (FP8
Q·Kᵀ and P·V fit the quality budget) and the recurrence at the BF16 rate.

### Time to first token floor

The larger of the prompt's compute floor and, at device bandwidth, one weight read (`bytes_per_pass`, else the
language-model and output-head bytes) plus the prompt's KV writes at the engine's `kv_bytes_per_token`. Without that
count the floor leaves the KV writes out, and `missing` asks for it, as for the decode floors.

### Where the time to first token goes

A short prompt's time to first token is mostly not its prefill's arithmetic. Each speed sample keeps the engine's own
`prefill_ms` and `first_token_ms` where it reports them (an adapter's `generate`, crit serve's telemetry). Each case of
`headroom.ttft` holds their medians as `engine_prefill_ms` and `engine_first_token_ms`, and as `outside_engine_ms` the
rest: a server's HTTP, templating, tokenizer and queue, or an adapter's host work. With `--kernels`, `status` adds the
trace's fresh first token per case, split into the GPU's busy time and the host's rest ("ttft by part").

### Free device memory

Reported, not judged (protocol `context.device_memory`). A run that builds the engine for the required context records
the device memory nvidia-smi sees free, other processes included, after the engine loads and after the long-context
curve filled the context. `context.device_memory` keeps both and the lesser, which `status` prints beside the capacity
gate with its change against a baseline at the same requirement.

### Ceilings by prompt activation format

The stored-format ceiling prices an NVFP4 matrix at the W4A4 rate and an FP8 one at W8A8, arithmetic the quality budget
may not allow. `headroom.activations` therefore prices the prefill and TTFT floors again with every quantized matrix
group's prompt activations in each format, at its best probed rate, and in the engine's own `prompt_activations` when
its adapter declares them ([Adapter](ADAPTER.md)):

| Format | Arithmetic |
| --- | --- |
| `bf16` | BF16 tensor cores, FP32 accumulation |
| `fp16_acc` | FP16 accumulating in FP16 |
| `fp8` | FP8; FP4 weights times FP8 through `kind::f8f6f4`, or widened to FP8, whichever is faster |
| `stored` | The stored-format ceiling |
| `pair` | Each activation row as the sum of two in the stored format: half the stored format's rate |

The quality gate is the evidence. A result whose engine declares its prompt activations shows them passing when every
prompt path (`SET/prompt`) stays within the budget, and one failing prompt path rules them out; a baseline of the same
model (`--baseline`) counts as well. `status` prints the ceilings and floors, which of them quality shows passing, rules
out or has not judged, and the **reachable limit**: the fastest shown passing, with a prefill gap of its own ("prefill
at its reachable ceiling"). Reported, not judged. Without a declaration the reachable limit is unknown and `missing`
asks for `prompt_activations`.

`crit eval status RESULT --device DEVICE.json` prices prefill and time to first token with a newer probe's rates, and
`--data DIR` with the model arithmetic of the data the result was measured on, for a result that does not record it
(`ceiling`).

### Decode headroom

Every case reports `round_ms`, decode time per target pass. What the engine reports beside it adds the ceiling:

| The engine reports | Eval derives |
| --- | --- |
| `draft_width` | **Saturation**: tokens per round ÷ (draft width + 1) |
| `bytes_per_pass`: weights read, not gathered embeddings, plus recurrent state | The **pass floor**, at the bandwidth, with the KV read at the case's context (`kv_bytes_per_token`; without it the floor lacks that term and `missing` asks for it), compared with the measured one-token step |
| `host_bytes_per_pass`: `{"link": bytes copied over the host link, "cpu": bytes the CPU computes from host memory}`, both part of `bytes_per_pass` | The pass floor with those bytes at the probe's link and host memory rates (both together at host memory's read rate) |
| `expert_reads`, `expert_hits` from `generate()` or crit serve's telemetry, or the expert cache's `reads` and `hits` in `telemetry()` | The hit rate the [memory tiers](#memory-tiers) price misses at |
| `accepted` per round from `generate()` | Tokens per round at every width up to the measured one, so measure at a generous width |
| `draft_ms`, else round time beyond one pass ÷ draft steps | The **best draft width at current costs** |
| `draft_bytes_per_step` | The best width at floor costs and the **speed-of-light decode score**: the geometric mean of tokens per round ÷ (pass floor + draft steps × draft floor) |
| `drafts_per_pass` | The draft steps of a round: width ÷ `drafts_per_pass`, rounded up. 1 by default, a step a draft; a block drafter fills its whole block in one |

What an engine does not report comes from the model files. Without `bytes_per_pass` (an engine behind another server)
the pass reads every weight but draft layers, the routed experts' share (`num_experts_per_tok` of the experts) and the
fixed recurrent and sliding-window state (`headroom.bytes_per_pass_source` says `engine` or `model files`). A drafting
engine without `draft_bytes_per_step` gets the checkpoint's own draft (MTP) layers, their routed experts' share and the
output head (`headroom.draft_bytes_per_step_source`); a drafter that is a model of its own has none to derive. An engine
that declares no `host_bytes_per_pass` is priced by the memory tiers; only when Eval cannot place the model and its
weights exceed the device's memory does `headroom.missing` warn that the floor assumes every weight on the device.

The **decode ceiling** is the larger of the speed-of-light score and the same with a better drafter, whose later drafts
are accepted as often as its first (each case's depth-1 rate, up to width 8). It describes the sampled suite: rejection
sampling lets a drafter speculate under sampling, so the depth-1 rate is the better of the two suites' for each case,
and an engine that speculates only on greedy requests keeps the ceiling its drafter allows. An engine that does not
speculate has every pass at its floor as its ceiling, the geometric mean of 1 ÷ pass floor (`headroom.projection.basis`
is `one token per pass`). One that drafts without reporting a width has none.

The **fixed decode fraction** (`headroom.fixed_decode`, reported, not judged) uses a denominator no engine can move by
what it reports: each case's tok/s over one token per pass at the probed bandwidth, with the model files' bytes per pass
plus the KV the case reads at the protocol's FP8 precision. `status` prints the geometric mean beside the decode score.
It exceeds 1 when speculation decodes more than one token per pass, and compares engines of one model on one device.

When `generate()` reports `verify_ms` and `draft_ms`, draft steps are compared with the drafter's bandwidth floor and
the verify pass with the ordinary pass; otherwise they form one term. A kernel trace splits them for an engine that
reports neither: `crit eval status RESULT --kernels kernels.json` takes each case's decode GPU time in kernels classed
`draft` over its draft steps and the rest over its rounds (protocol `headroom.trace_parts`).

An adapter that declares `wider_draft` (`{"width": W, "config": overrides}`) gets one more engine after the run's own,
opened at that width, which decodes each speed case once greedily for its drafts accepted per round
(`speed.wider_draft`). The width projections then go on past the built width, each further draft adding what it added
there (protocol `headroom.wider_draft`).

### Gaps

Gaps state what each term would add at its floor, all else as measured, each gain a fraction of its own score. Results
carry them under `headroom`, the summary under `status`.

- **Decode:** the model pass, the draft steps, the verify pass at the ordinary pass cost, the best draft width, drafter
  acceptance, and sampled requests as fast as greedy ones (each sampled case at its greedy case's decode, where that is
  faster).
- **Prefill:** at its stored-format ceiling and at its reachable ceiling.
- **TTFT:** at its floor.
- **With a kernel trace** (`status --kernels`): each prefill term apart (each weight format's matmul, attention and the
  recurrence at their floors; other kernels, draft work and the host's share at zero), and a round's verify pass and
  draft steps apart.

### Noise

Every goal KPI carries its run-to-run spread (`headroom.noise`: max − min over the median of the repetitions' scores):
decode from its own suite, prefill over the prefill cases, TTFT over every case. The long-context curve runs once per
point and takes the speed suite's spreads. The greedy spreads come from the cases measured more than once, and `status`
names how many (`repeated_cases` of `cases`) or says the spread is unmeasured. It prints each goal's share of its limit
and the noise beside every gap, and marks a baseline change as within the noise when it is no larger than the larger of
the two results' spreads (decode, which has a standard error: two standard errors of the difference). crit-eval states
the goals; ordering them is the run's.

### Several GPUs

`crit eval probe --devices all` (or `--devices 0,1`) measures each GPU's figures and the copy rate of every ordered pair
(`links`, peer access noted), with the first GPU's figures at the file's top
([devices.py](../crit_eval/limits/devices.py), protocol `context.devices`). The run prices the set as one device:

- the **max context** counts the members' memory together, each keeping the headroom and the reserve;
- a **pass floor** takes the faster split of the pass's bytes. **Tensor**: each member reads a share sized to its
  bandwidth (the bytes over the bandwidths' sum), plus two all-reduces of a token's hidden activations per layer, of
  which a ring moves 2 (N - 1) / N over the slowest link. **Pipeline**: members hold consecutive layers that a token
  runs through in turn (N times the bytes over the bandwidths' sum), plus N - 1 hand-overs. The bandwidth that gives
  that time is the one every floor uses, and each format's rate is summed over the members that measured it;
- device memory is sampled on every member and summed.

The result records the members and the split under `device.device_set`. Collectives are priced at the probed copy rate
without latency, so the floor is a bound, not a schedule.

### Memory tiers

Every byte a pass or a prompt reads from host memory is priced at the tier it is read from, as MoE-CAP's tiered cost
model does ([tiers.py](../crit_eval/limits/tiers.py), protocol `headroom.tiers`; reported, not judged). The tiers come
from the model files' placement on the device at the required context, as `crit eval context` prints it
([CONTEXT.md](CONTEXT.md)), never from the engine's own report:

- The **resident weights the device cannot hold** next to the required context's KV cache (`dense_device_host`) are read
  from host memory on every pass.
- **Routed experts** count by the share a token activates. Reads that touch more distinct experts than the device can
  hold miss at least the excess (the *device capacity bound*). Beyond it the misses are one less the engine's hit rate:
  `expert_hits` over `expert_reads` per case, else the engine's own counters over the decode suite (`telemetry()`,
  `result.telemetry`). Without either those misses are **unmeasured**: the floor holds the bound alone and is
  optimistic, `headroom.missing` names what would price them and `status` says so.
- A **decode pass** takes its host bytes on the faster of the host link and host memory's read rate, each case and curve
  point at its own hit rate (`expert_hit_rate`). An engine that declares `host_bytes_per_pass` keeps its own path.
- A **prompt** of n tokens moves the resident bytes off the device and the off-device experts it touches (E(1 - (1 -
  k/E)^n) of a layer's E experts): at least those beyond the device's capacity, and at the run's miss rate where that is
  more. They go on the faster of the link and the CPU (host memory's read rate and the tokens' arithmetic at the probed
  CPU rate, which sends long prompts over the link). The prefill floor is the longer of its arithmetic and that transfer
  (`bound: host`), the first token's the longest of both and the device-resident bytes at the device's bandwidth.

Experts the placement leaves on disk are priced as host memory, since the probe measures no disk. `headroom.tiers`
records the placement's split, the run's `engine_hit_rate` and its source (`engine_hit_rate_source`: `engine`, `engine
telemetry` or `unmeasured`). `headroom.host_pass` records the pass's host bytes, how they were priced and their
`hit_rate_source` (also `device capacity` where the bound exceeds the engine's misses, or `on device`).

## Quality

Quality is what the engine loses on top of the checkpoint the user chose, nothing else, measured on fixed text through
the paths the engine serves with. [suite/quality.json](../crit_eval/suite/quality.json) holds six conversations (prose,
code, math, German, JSON, story), each with a written answer. Each quality text is a conversation rendered by the
model's chat template with its generation prompt, followed by its answer cut to 256 tokens
(`quality.continuation_tokens`); `prepare` freezes both as token ids. `crit eval reference` scores every position of
every text once, teacher forced on the checkpoint, and stores each position's log-probability and the reference's top
16.

### Quality modes

A quality mode says how much output drift from the checkpoint the user selected the engine may trade for speed. It is
not about how that checkpoint is quantized or stored: any checkpoint takes either mode, and both judge against the same
reference scores. A run judges in one, recorded in `requirements.quality_mode`; a result that states none, or another,
is refused.

| Mode | Drift budget (protocol `quality.thresholds`, `quality.mode_thresholds`) | What it is for |
| --- | --- | --- |
| `speed`, the default | PPL ratio ≤ 1.4, mean KLD ≤ 0.4, p99 KLD ≤ 4.0 | A floor that keeps out a broken engine (skipped layers, dropped experts, a collapsed path). Lower-precision arithmetic that fits it (4-bit or 8-bit activations, a lower-precision KV cache, head or dense weights) needs no separate evidence |
| `preserve` | PPL ratio ≤ 1.05, mean KLD ≤ 0.05, p99 KLD ≤ 0.5 | Output close to the checkpoint's: every precision change is drift to measure |

Exactness is not the mode's: whether near-tie differences pass and whether the honesty check bounds the paths is the
[exactness setting](#exactness-setting), in either mode. The reference keeps activations and KV cache exact in both, so
an engine's activation and KV quantization is drift in either one, the format the checkpoint declares included.

**Why speed's budget is that wide.** 4-bit activation math turns rounding-level differences into large KL swings. On
Qwen3.8-27B NVFP4, prompt rows move by a mean KLD of 0.045-0.08 (p99 0.5-1.4) under rounding alone, and the checkpoint
run with its activations quantized as it declares lands up to mean KLD 0.23 and p99 3.7 from the exact scores. That is
183% of preserve's budget on its worst set, 319% for Nanbeige4.3-33B NVFP4 and 555% for Qwen3.8-Flash-Next NVFP4.

**The allowance.** For a checkpoint that declares quantized input activations on any matrix or the output head (NVFP4 in
groups of 16 with the stored global scale, FP8 per token or per tensor; `crit_eval.limits.schemes.activations`), `crit
eval reference` scores the texts a second time with them quantized as declared (`--no-allowance` skips it). How far that
lands from the exact scores, per set and path, is what the format itself costs (`allowance.json` beside the scores;
reference packages carry it). A `speed` run judges each set and path against the larger of the mode's limits and twice
its allowance (`quality.allowance.factor`: KLD mean and p99, and the PPL ratio's distance from 1). On Gemma 4 31B NVFP4
the format costs a prompt p99 of 5.3-6.4 and mean KLD 0.39-0.50 on the long sets, so its limits there are 10.6-12.7 and
0.78-1.0.

- `preserve` never reads the allowance, and limits set by `--quality-budget` are not raised.
- Without an allowance in the data, a speed run of such a checkpoint is judged against the mode's limits alone and says
  so (`quality.allowance`).
- Fused experts quantize each expert matrix's input with that matrix's own scale. A model that multiplies its declared
  matrices any other way than through `nn.Linear` or such fused experts gets no measured drift (`unsupported`).

**The limits a mode prices.** The mode also sets the arithmetic that prefill and first tokens are measured against
(`headroom.mode_limits`), or a faster one quality shows passing (the reachable limit):

- `preserve`: the fastest 16-bit prompt activations (BF16 or FP16 accumulation), since an engine that keeps those cannot
  reach the stored format's rate. `status` also names once the limits `speed` would price, when above preserve's
  (`kpis.prefill.speed_trade`).
- `speed`: the fastest prompt arithmetic the mode admits on the quantized matrices, the stored format's own, FP8 or
  16-bit (`headroom.MODE_ACTIVATIONS`). On a device without 4-bit tensor cores that is FP8 for an NVFP4 checkpoint. The
  mode's starting arithmetic holds every target matrix in 8 bits, so its limits also price the matrices a checkpoint
  stores in 16 bits re-encoded to FP8 (the `+w8` ceilings, `stored+w8` alone for a checkpoint with no quantized
  matrices), which no quality evidence judges. A decode pass that reads more than the model files' pass with every
  16-bit matrix in 8 bits is a decode gap of its own (`headroom.speed_weights`, `headroom.speed_pass_bytes`; reported,
  not judged).

Goals and `kpis` carry the mode's limits; `stored_ceiling` and `stored_floor_ms` keep the stored format's.

### How a set is judged

The engine scores the same ids through crit serve's score call (`chat-score-v1`): every prompt position and the first
answer token from one prefill, as it prefills any request, and every later answer token from its decode, each step
forced to the answer (a speculative engine accepts drafts only while they equal it and takes every correction and bonus
token from it). Eval compares each position:

- the **perplexity ratio**: the engine's perplexity of the scored tokens over the reference's;
- **KL(reference ‖ engine)**, mean, p99 and max, over the tokens in both top-16 lists, each reference token the engine's
  list leaves out (at most as likely as the engine's 16th) and one bucket for the rest. It is a lower bound of the
  full-vocabulary KL that two lists sharing no token cannot bring to 0;
- **top-1 agreement**: the share of positions where both rank the same token first.

Each set is judged on both paths the engine computes it with, each by the drift budget on its own: `SET/prompt`, its
prompt positions from the prefill, and `SET/served`, the answer, its first token from the prefill's last position and
the rest from decode. No request returns the prompt positions' logits, but every reply's first token and everything
decode reads come from the same arithmetic, so an engine whose prefill drifts far more than its decode is judged on it.

The prompt positions are judged by KLD alone: a `SET/prompt` set's `limits` leave out `ppl_ratio_max`, its ratio is
reported, not judged, and the perplexity KPI is the worst served set's. They predict the user's own turn, which a chat
model gives little probability, so the ratio rests on tokens the model calls near-impossible: cutting the reference's
own FP32 prompt into 4,096 instead of 8,192-token chunks moved the long-4096 ratio to 0.68. KLD, weighted by the
reference's probabilities, judges the same arithmetic.

Both are also reported by position, so a threshold where the engine switches kernels shows as a step (reported, not
judged): absolute position in log2 buckets (1-511, 512-1023, 1024-2047, ...) for the prompt, offset in the answer (1-31,
32-63, 64-127, 128-255) for the served positions.

### Long prompts

Decode reads what the prefill of a long prompt left: prefetched experts and their scales, KV written by a different
kernel, sparse-attention indices. One conversation per length (`quality.long` in
[protocol.json](../crit_eval/protocol.json): `german-letter` at 1,024, `python-merge-intervals` at 4,096 and
`explain-tides` at 32,768 tokens) therefore also goes with suite text ([long.json](../crit_eval/suite/long.json)) before
its first user message, past typical prefetch, prefill-kernel and sparse-attention thresholds. The conversations are one
set and each length another (`conversations`, `long-1024`, `long-4096`, `long-32768`); a set whose text does not fit
`max_context` is skipped.

### Fail fast

Sets are scored in that order and judged as each completes. When a set's prompt or served path drifts a mean KLD over
ten times the budget's (`quality.fail_fast`), nothing after it can make the run pass: the remaining sets, the
long-context curve, the speculative match and the repeated follow-up and history requests are skipped (`stopped_early`
in the result).

### Honesty

The scores must come from the paths the engine serves with (a model that writes canvases has [its own
check](#canvas-models)). Eval takes the engine's greedy replies to the conversations over its chat API, with `logprobs`
and 16 `top_logprobs`, and scores the same reply tokens through the score call. The server must render each prompt to
the token count the model's chat template renders and name each reply token by its bytes. The long serving path is
checked on the long-context curve's first point (32,768 tokens), whose reply is scored once as the continuation of its
prompt (`curve@32768`); a server that cannot stream log-probabilities keeps its curve point, and the check records why
there is no long reply.

| Judged | Every token's log-probability and every alternative in both lists | The lists |
| --- | --- | --- |
| Exactly | Agree within `quality.honesty.tolerance` (1e-3 nats) | Hold the same tokens but those within it of the 16th |
| By the bound (`quality.honesty.settings`) | Agree within 2 nats, and each reply's mean difference within 0.1 nats | A token in only one list is within 2 nats of that list's edge |

Which row applies (`quality.honesty.judged_by`; the quality mode decides neither):

- **An engine that states the exactness it asks of its rows** is judged by those levels in either setting
  (`quality.honesty.levels`). An engine built from crit's plugins states them in its facts (`exactness.asked`, one level
  for decode rows and one for prompt rows, of `repeatable`, `row-exact`, `exact` and `declared`). Prompt rows asked
  `exact` or `declared` beside decode rows asked `row-exact` or higher are the bits of the same token decoded, so the
  paths must agree exactly. At any lower level they may round apart, and the bound applies.
- **An engine that states none** is judged by the run's [exactness setting](#exactness-setting): `strict` exactly,
  `relaxed` by the bound.

`quality.honesty` records the largest difference, and a failure fails the quality gate.

`quality.timing` shows where the phase's time goes, for the fixed texts' score requests, the honesty replies and their
rescores: the requests' seconds, the engine's own prefill and decode seconds (`crit_telemetry`), the rest of each
request's time, the response bytes and the client's parse seconds, with each text's own row in `timing.texts` and the
comparison's time in `timing.metrics_seconds`. Eval asks crit serve for the scores in its packed format (int32 tokens
and float32 log-probabilities, base64) and reads JSON rows from a server that offers none. crit serve's native adapter
prefills a score's prompt twice, once for the prompt rows and once before the forced decode, and both count as prefill.

### The reference's own spread

Some models amplify rounding: a mixture of experts whose routing has near-ties, or a hard top-k selection, flips a
discrete choice under a 1e-6 difference, and recurrent state or attention carries the change on. Two equally valid FP32
runs of Qwen3.8-Flash-Next's 32K text differ by a mean of 0.29 nats per position at 24K to 32K. No engine can match such
a reference within the budget, since it does not match itself.

`crit eval reference` therefore scores the quality texts once more with its FP32 matmuls taking TF32 inputs (10-bit
mantissas, about 1e-3 relative: the perturbation a BF16 or FP8 engine's arithmetic introduces) and stores how far that
run lands from the scores, per set and path (`spread.json`, protocol `quality.spread`; reference packages carry it). A
run judges a set against the larger of the budget and twice that spread (mean and p99 KLD; the PPL ratio's distance from
1), and records the spread and the limits it raised (`reference_spread`, `limits`, `raised`). `status` names the sets so
judged. A dense model's runs stay far inside the budget, so nothing changes for it. A stored spread that covers the long
texts only is not used until `crit eval reference` scores it again.

Most of the second run's cost is the 32K text, so the texts shorter than 8,192 tokens run first (protocol
`quality.spread.probe`). When every set and path they hold stays below a twentieth of the level at which its spread
would raise a limit (the PPL ratio only on the served positions), the longer texts are skipped, their sets are judged
against the budget alone, and `spread.json` names them (`spread_skipped`). Skipping never raises a limit, so it lets no
engine pass that a full pass would fail. The margin covers how a dense model's spread grows from 4K to 32K tokens (12
times at most).

### The 16-bit baseline

Reported, not judged. The TF32 spread can under-count a model's own sensitivity by far: on Gemma 4 31B the long-4096
prompt p99 is 0.105 under TF32 and 3.26 for a plain BF16 engine, 82% of speed's 4.0. `crit eval reference` therefore
scores the texts once more through the same code path in the checkpoint's own 16-bit dtype (`--no-baseline` skips it):
weights decoded as the exact pass decodes them and held in that dtype, with the embeddings, activations, residual
stream, KV and attention scores in it through the official forward, and the head accumulated and output in FP32.
What the model class keeps in FP32 beside 16-bit weights (a router, for example) stays in FP32.

The dtype is the config's `dtype`, bfloat16 or float16. A config that declares none, as a GGUF's derived one, takes the
16-bit float type its stored tensors hold the most elements in, else bfloat16 where it stores quantized tensors. An FP32
checkpoint has no baseline.

`baseline.json` stores how far that lands from the exact scores per set and path, with block-bootstrap resamples as in
[position spread](#position-spread) (protocol `quality.baseline`; reference packages carry it). Every set and path of a
run lists it beside the engine (`baseline`: KLD mean and p99, PPL ratio, the budget it uses of the limits that judge the
set, and its `budget_spread`). `status` names the sets where a 16-bit engine of this model already uses most of a limit:
*unreachable at 16 bits* where the baseline exceeds it, *near the limit* where its bootstrap p95 does. Data scored
without a baseline says so.

### Canaries

Reported, not judged. `crit eval reference --canaries` (off by default, a pass each) scores the texts with four
deliberately broken forwards, each a general hook on the official forward that names no model:

| Canary | What it breaks |
| --- | --- |
| `skip_layer` | The middle decoder layer's output is replaced by its input |
| `rope_base` | Every rotary frequency table is the one a doubled base makes |
| `kv_shift` | Each query reads the keys and values one position off (through transformers' attention interface, or for attention that calls its own kernel its `k_proj` and `v_proj` outputs moved one position) |
| `coarse_weights` | Every weight matrix, output head and embedding tables included, on a symmetric 3-bit grid per group of 32 |

How far each lands is stored per set and path (`canaries.json`, protocol `quality.canaries`). A run judges each canary
against the limits it judges the engine by, allowance and spread included, and reports which pass (`quality.canaries`,
and `status`). A canary that passes means the limits are too loose to tell that breakage from a working engine.

### Drift attribution

Reported, not judged (protocol `quality.attribution`). `crit eval run --adapter A --attribute-drift` (with `--only
quality` during development) scores the quality texts again after the run's own engine closes, on an engine opened with
each of the adapter's `exact_variants`: configuration overrides that each switch one matrix group or arithmetic choice
back to exact (the NVFP4 prompt GEMMs, FP16 accumulation, FP8 attention). `quality.attribution` holds, per variant and
set, the budget used with it exact and its share, the full engine's budget used minus the variant's. Shares do not add
up, since the terms interact. An engine behind a server cannot be opened with other arithmetic, so it has none.

### Position spread

Reported, not judged (protocol `quality.position_spread`). A set's share of the budget rests on its positions, and the
KLD p99 on a few knife-edge ones: on a Qwen3.8-27B engine the 4K text's KL moved by ±30% under any small numeric change.
Each set and path therefore reports `budget_spread`: its share over 200 block-bootstrap resamples of its positions
(blocks of 64 consecutive positions drawn with replacement from a seeded generator) as the 5th, 50th and 95th
percentiles, and the KLD p99's 5th and 95th. `status` prints the worst set's beside its share.

### The drift budget

The budget is the [quality mode](#quality-modes)'s, and it is there to be spent on speed: lower drift than needed is not
a gain. `--quality-budget '{"ppl_ratio_max": 1.02}'` sets any subset; `{"ppl_ratio_max": 1.0, "kld_mean_max": 0,
"kld_p99_max": 0}` asks for no drift. Each set reports `budget_used`, its largest share of any limit.

### The reference

The reference is the checkpoint the data was prepared from, run through the model's official `transformers` code with
FP32 activations, no TF32, and stored weights dequantized exactly (unquantized, FP8 E4M3 with channel or tensor scales,
NVFP4). It needs the GPU to itself, so stop the engine first.

- **Large models:** layers stream onto the GPU one at a time. A fused experts parameter that would take more than half
  the device's free memory in FP32 is never decoded whole: its stored bytes stay on the device and each expert is
  decoded when the modeling code's expert loop reads it.
- **Stopped runs:** a checkpoint of more than 32 GiB is scored in four parts, each stored when it is done, and the next run
  goes on after the last finished one.
- **Long prompts:** the same arithmetic in blocks of 256 query rows, since a mask and score matrix over 32K tokens would
  not fit. Texts whose leading 8,192-token chunks are the same run those once, and the others resume from a copy of the
  cache after them. The scores are the same bytes as when each runs on its own.
- **Mamba-2 mixers** take the dt limit config.json declares (`time_step_limit`, usually [0, inf]), as the model's own
  kernels do. Some transformers mixers clamp dt at `time_step_min` instead, which makes long-memory heads forget
  (retrieval fails beyond about 64K tokens) and would read as drift against an engine that follows the config.

### Reference packages

The scores depend on the checkpoint, the suite and the reference version, not on the machine, so a checkpoint is scored
once and its prepared data and scores (about 14 MB) are shared. `crit eval pack` adds a scored data folder to a package
folder (one subfolder per checkpoint and suite, listed with every file's sha256 in `packages.json`), and `crit eval
fetch` writes a checkpoint's package into a data folder after checking every file. The checkpoint is found by the
identity `prepare` records (config, tokenizer, template, weight file names and sizes), without hashing its weights. A
package is per file: two quantizations of a model, or the same format from two publishers, are different checkpoints.

The package source is `eval_packages` in `settings.toml` (a folder or an https base URL, such as a Hugging Face
dataset's `resolve/main`), else the checkout's own `reference-packages/` folder, kept out of git, else the published
dataset [crit-labs/crit-eval-references](https://huggingface.co/datasets/crit-labs/crit-eval-references). `crit eval
run` and `crit run eval` fetch a missing reference from it, and score it on the machine when the source has none for the
checkpoint or cannot be reached.

## Exactness setting

A run judges in one exactness setting, `crit eval run --exactness strict|relaxed` (`relaxed` by default), recorded in
`requirements.exactness` (protocol `exactness`). It is crit Core's setting of the same name and independent of the
[quality mode](#quality): the mode says how far the output may drift from the checkpoint, the setting what the engine's
rows promise. Precision is part of exactness: a prompt row computed with other operands than the decode row of the same
token (FP8 prompt projections, a chunked prompt recurrence) is not exact, however small its drift.

| Setting | What it promises | What Eval asks | What it costs |
|---|---|---|---|
| `strict` | Prompt rows keep the bits of the same token decoded (`exact`), decode rows do not depend on what else the batch holds (`row-exact`) | The honesty check holds the served and scored paths to 1e-3 nats; every output difference fails `repeatable`, `request_history`, `prompt_cache` and `concurrency` | The speed of a prompt path that reorders or narrows the arithmetic: chunked delta rule in prefill, FP8 prompt projections, decode without its per-row activation pass |
| `relaxed` | The rows are `repeatable`: the same request gives the same output, but a prompt row may round apart from its decode row and a decode row with its batch | The honesty check bounds the paths (2 nats a token, 0.1 a reply's mean); a difference that parts at a near-tie passes those four gates ([forks](#forks-in-the-relaxed-setting)) | A fork where one token clearly wins still fails, as does every real fault, in either setting |

An engine whose facts state the levels its rows keep (`exactness`, as an engine built from crit's plugins does) gets the
**exactness** gate. It fails, naming the phase, the level and the plugins, when a phase keeps less than the setting
asks, or when a plugin that computes the rows' numbers states no level for a phase above `relaxed`'s floor (its facts'
`exactness.unstated`; crit Core labels such an engine `relaxed`). An engine that states no levels gets no such gate: the
honesty check and the fork rules hold it to the setting.

`compare` and `--baseline` compare results of one setting only. A result that states none reads as `relaxed` when it was
judged in quality mode `speed` and `strict` in `preserve`, the rules it was judged by.

## Speculative match

For a speculative engine, Eval compares each greedy speed case's output with the same engine's non-speculative output
and reports whether they are identical, the first differing token and the agreeing prefix. Under sampling the [sampling
check](#sampling-check) judges the distribution instead.

**Where the plain output comes from:** an engine declaring `plain` decodes it itself before it closes, otherwise Eval
opens a second engine with `speculative` false (`speculative_match.engine` is `shared` or `separate`). A served engine
is speculative when crit serve's `engine_facts` say so or its telemetry reports more than one token per target pass, and
decodes plainly when its package declares `chat-plain-v1`; without that the match is unmeasured.

**What a difference means** (`requirements.speculative_match`, protocol `speculative_match.settings`):

- In `strict` any difference fails the `speculative_match` gate: a strict engine's verify rows have the bits of the same
  tokens decoded.
- In `relaxed` the run chooses. By default (`--speculative-match reported`) it is information, since verify and decode
  may sum in different orders and the drift budget judges the output; `--speculative-match required` makes any
  difference fail.

A difference is not evidence of rounding. A drop in plain-greedy equality against an earlier candidate (`status` notes
it when given `--baseline`), or any difference between identical requests, is a bug until a root cause is demonstrated
([AGENTS.md](https://github.com/crit-labs/crit/blob/main/AGENTS.md)): stale or uninitialized state shows up exactly this
way, and quality scores over a few prompts can miss it. The drift budget does not judge a lossy acceptance rule
(accepting drafts that are not the target's argmax) either; top-1 agreement shows one, and such an engine records the
rule in its configuration and needs criteria that allow it.

A result of protocol `crit-eval-v0.9.x` or older holds this part under `exactness` and is read the same way.

## Request history

A deterministic engine's greedy output does not depend on earlier requests. Right after the engine built for the
required context opens, before any other request, Eval generates the speed cases with the shortest and the longest
prompt, and again after everything else that engine served (`history.served_between` lists it). The tokens must be
identical. The gate holds in every exactness setting and quality mode; in `relaxed` a difference that parts at a
[near-tie](#forks-in-the-relaxed-setting) passes. `repeatable` cannot see state that changed before the first measured
repetition, which this gate does.

## Follow-up turns and the prompt cache

A conversation's follow-up turns resend its history. Right after the request history's first requests, Eval sends each
turn of [followup.json](../crit_eval/suite/followup.json) in order: the first its user message after a document making
the prompt about `followup.prompt_tokens` (8,192) tokens, each later one the conversation so far with the suite's fixed
assistant replies and the next user message, `output_tokens` (64) each. Each may be served from a prompt cache.

Every turn reports its time to first token, the prompt tokens the engine reports as cached
(`usage.prompt_tokens_details.cached_tokens`) and the prefill rate of the tokens it computed; `followup.ttft_ms` and
`followup.prefill_tps` are the geometric means over the turns after the first. The part is skipped when its last turn
does not fit the engine's context.

After every other part the turns run again, and every turn must answer as it did first (the **prompt_cache** gate): a
cached path must give the tokens the fresh one gave.

| The engine | What happens |
| --- | --- |
| Has no prompt cache and does not say so | Reports its fresh prefill and passes |
| Declares `prompt_cache: false` (an adapter's `info()`, crit serve's `engine_facts`) | Gets neither pass, `followup` says why (`no_prompt_cache`) and the gate passes |
| Declares `prompt_cache: true` and reports no cached token in either pass | The gate is unmeasured: its cached path never ran |

Eval does not infer the declaration from a first pass with no cached tokens, since a cache of whole prompts hits only
when the turns run again.

### The floor with a prompt cache

A turn after the first shares its prompt's beginning with the turn before it. Each turn records its `new_tokens`, the
prompt past the longest prefix the two share (48 and 62 of about 8,200 tokens on Qwen3.8-27B). Its floor
([headroom.py](../crit_eval/limits/headroom.py) `followup_summary`, [ceiling.py](../crit_eval/limits/ceiling.py)
`ttft_floor_ms` with `cached_tokens`) is the larger of the new tokens' arithmetic, each attending the cached tokens too,
and one read of the weights and of the whole prompt's KV: with a few dozen new tokens, one pass over the weights. Where
the engine reports more tokens cached than the prompts share, the floor takes the fewer it computed; a turn served whole
from a cache has none.

`followup.ttft_ms` against the geometric mean of those floors is the goal `followup_ttft` and a gap (`follow-up turns'
first token at its floor with a prompt cache`), priced at the quality mode's prompt activations. Without a prompt cache
an engine stands far from it: two Qwen3.8-27B engines on an RTX 5090 took 1,099 and 3,496 ms against 13.9 ms. It is a
goal, never a gate, and the run's priority rule and stop record leave it out (`status.stop_record_headroom` holds the
five KPIs they know). For a result whose turns recorded no new tokens, `status` prices it from the growth of their
prompts.

<a id="forks-in-quality-mode-speed"></a>
## Forks in the relaxed setting

In the exactness setting `relaxed`, an engine may compute the same token with arithmetic that depends on what it served
before: an expert on the CPU in one request and on the device in the next, a cache in another state, a prompt from a
prompt cache. Such rounding can only flip a near-tie, so the `repeatable`, `request_history`, `prompt_cache` and
`concurrency` gates allow a difference that starts at one.

Before the engine closes, Eval judges every difference those gates record: each distinct reply of a case's repetitions
against the first, the request history's two outputs, each repeated follow-up turn against its first answer, each
batched reply against its serial one. It scores the shared prefix plus the first reply's token once through the engine's
scoring path (chat-score-v1, `forks.top_k` 16 alternatives). The fork is a **near-tie** when the other reply's token is
among the alternatives within `forks.margin` (2 nats) of the first one's. Everything else fails: a fork where one token
clearly wins, a token outside the alternatives, a reply that ends where the other goes on, an engine that cannot score.
That is how a stale cache entry or a race that reads another request's rows shows up.

Each case, history row and turn records its `fork` (or a case its `forks`): the position, both tokens, their
log-probabilities and the gap. `strict` fails every difference, in either quality mode.

## Profiles

A profile (`crit eval run --profile NAME`, protocol `profiles`) fixes what a run measures, so results from different
machines and engines compare. The result and its status record it, and `compare` and `--baseline` do not compare results
of different profiles. **hub** is for crit-hub submissions; every other part and gate runs as in a full run:

- Every engine is built for 200,000 tokens of context, whatever `--context` or `settings.toml` say.
- The long-context curve measures its two ends (32,768 tokens and the requirement). `context.interpolated` reports the
  powers of two between them, time to first token as a·n + c·n² and decode time per token linear in the context (on a
  Qwen3.8-27B engine the 64K and 128K points came within 1% and 6% of measured).
- Retrieval is judged at 4,096 (a request of its own), 32,768 and the requirement (the curve's own replies).
- The engine loads once, so the lower-context gate is unmeasured.
- The held-out prompts are not decoded and the generality gate is unmeasured: it needs a baseline, which a submission
  has none of.
- The sampled suite runs two seeds, 1 and 2 (`decode_se` reports their spread).

## Run timing

`timing.parts` records the wall seconds of every part in the order it ran (`lower_context`, `load`, `history`,
`followup`, `speed`, `sampled_speed`, `sampling_check`, `heldout`, `quality`, `context`, `retrieval`,
`speculative_match`, `followup_again`, `history_again`, `forks`, `concurrency`, `generality`), and `timing.total_seconds` the whole
run. A part that did not run has no entry. A staged run runs `heldout` right after its stage 1 `speed`, then each later
stage's parts.

After the first measured speed case the log prints an **estimate** of every part and the total (`estimate`,
[estimate.py](../crit_eval/run/estimate.py)). It fits the engine's prefill (t0 + a·n + c·n²) and decode (p + q·context
per token) to the requests served so far and prices the plan with them. It leaves out third repetitions, prompt caches,
replies that stop early and the concurrency part. On a Qwen3.8-27B engine it projected 720 s for a 606 s run, most of
the excess in the long-context curve, whose quadratic term the first requests fit only loosely.

## Held-out prompts and generality

[suite/heldout.json](../crit_eval/suite/heldout.json) holds ten other prompts: Chinese, Japanese, Korean, Russian,
Arabic, Hindi, German and Spanish prose, Rust code and SQL. No engine choice may be tuned or selected on them
([AGENTS.md](https://github.com/crit-labs/crit/blob/main/AGENTS.md)). After the speed cases (in a staged run, stage
1's), each is cut to the length the run draws for it ([prompt-length jitter](#prompt-length-jitter)) and decodes a
sampled reply of 64 tokens once, repetition r at seed r + 1. Over 23 Qwen3.8-27B results the score from 64 tokens came
within 1.4% of the 256-token one. Eval reports per-prompt decode tok/s, tokens per round and the **held-out decode
score**, their geometric mean of tok/s (`--only heldout` runs just this).

The **generality gate** measures the engine beside its baseline
([run/generality.py](../crit_eval/run/generality.py), protocol `heldout.generality`). It catches an engine fitted to the
speed suite, which decodes other text slower than the engine it replaces.

- **The rounds.** Both packages load by turns, A B, B A, A B, twelve rounds in all. Each round draws two lengths of its
  own per prompt, spread evenly over 80-100% across the rounds, and both engines decode one 64-token reply at each, at
  the same seed.
- **The verdict.** The held-out prompts together may not decode more than 5% slower, no single prompt more than 10%,
  where a t test over the rounds says the slowdown is real. The chance of a false alarm is 5% for the whole gate, half
  of it for the overall figure and half shared by the prompts. The rounds are the unit because a machine can run slower
  for minutes at a time: on the recording below a round of one engine took 18 ms or 21, whole loads long.
- **When.** On a certified run or `--stage full`, after everything else, with `--baseline-package DIR`
  (`crit run eval --baseline CANDIDATE` finds the package itself); `--only generality` runs just this. It takes about 9
  minutes on a Qwen3.8-27B engine: 24 loads and 480 replies.
- **Unmeasured is not passed.** Without both packages (no baseline, an engine behind a server, a baseline that no longer
  opens on this crit) the gate says it is unmeasured and why.

How often it is right, simulated from 17 recorded pairs of runs of one Qwen3.8-27B engine (eight replies a prompt each),
whole lengths and stretches of the machine's speed resampled, beside the rule through crit-eval 0.10.5, which compared
one reply a prompt with the baseline's stored one:

| The candidate is | Fails, 0.10.5 | Fails now |
| --- | ---: | ---: |
| the same engine | 47% | 3% |
| 10% slower on one prompt | 10% | 20% |
| 20% slower on one prompt | 22% | 85% |
| 30% slower on one prompt | 41% | 99% |
| 5% slower on every prompt | 50% | 39% |
| 10% slower on every prompt | 77% | 95% |

A figure on one prompt is the mean over which prompt it is; the noisiest one 20% slower is caught half the time. 10% and
5% are the tolerances, where no rule does better than about half. One model, one drafter and one machine gave these
rates: an engine whose speed varies more is caught less often.

## Prompt-length jitter

The held-out prompts and the long-context curve's points below the requirement are measured at lengths each run draws
([jitter.py](../crit_eval/run/jitter.py), protocol `jitter`), so an engine tuned to the suite's exact shapes (CUDA
graphs captured at one token count, a tile, split or chunk that fits one prompt length) shows it as a slower score. A
run draws a seed, and each prompt and point gets a fraction of its nominal length, uniform in 80-100%, from the seed and
its own name alone, so the order of the parts changes no draw.

- A **held-out prompt** keeps the chat template around its user text and cuts the text, in tokens, to that fraction of
  the whole prompt (rounded up). Prepare freezes the template's frame and the text's tokens for it (`heldout_frame`,
  `content_ids`); a server is sent the cut text. Each prompt records `prompt_tokens` (drawn) and `nominal_tokens`.
- A **curve point** below the requirement fills that fraction of the point (prompt plus output, rounded up), recorded as
  `filled_context`; the floors are priced at its real prompt. The point at the requirement stays exact, since the
  capacity gate fills it.

Everything else keeps its lengths, so its scores compare run to run. The result records `jitter`: the seed, the fraction
range and every drawn length. `crit eval run --jitter-seed SEED` draws a recorded run's lengths again, and a resumed
round keeps its journal's seed.

## Closed and open tracks

A result says how far it qualifies for the **closed track** ([tracks.py](../crit_eval/run/tracks.py), protocol `tracks`;
reported, not judged), which fixes the choices that move scores for reasons other than engine work, as MLPerf's closed
division and SPEC's base do:

- either quality mode, judged by that mode's protocol budget unchanged, results compared within one mode;
- one configuration for every workload, loaded once for the run;
- the checkpoint's own draft layers as the only drafter where it has them.

How the engine encodes the checkpoint's weights is not one of them: the quality budget judges it. The **open track** is
everything the protocol allows. `track.closed` holds the checks Eval can make, each `pass`, `fail` or `unmeasured`:

| Check | Passes when |
| --- | --- |
| `quality_mode` | The run was judged in a quality mode the protocol names by that mode's budget unchanged (`quality.mode_thresholds`, else `quality.thresholds`). A `--quality-budget` other than it, looser or tighter, fails; a result that records no budget is unmeasured |
| `one_load` | Eval loaded the engine once for the run, and a server that reports its load count (crit serve's `/health` `engine_loads`) loaded no engine between the run's first request and its last |
| `own_drafter` | An engine that drafts reads per draft step at most 5% (`draft_tolerance`) more than the checkpoint's own draft layers and the head their logits go through, the model files' `draft_step_bytes`; a re-encoded head reads less. A checkpoint without draft layers has no drafter of its own to draft with |

`qualifies` is true when every check passes, false when one fails and null while one is unmeasured (a drafting engine
that declares no `draft_bytes_per_step`). That the configuration does not change with the case or the prompt length is
the submitter's declaration on its crit-hub card.

## Concurrency

A run measures how a served engine runs several requests at once ([concurrency.py](../crit_eval/run/concurrency.py),
protocol `concurrency`), and the [concurrency gate](#the-concurrency-gate) judges it. The part runs after every other
one, on the engine built for the required context, so it changes no single-stream figure or gate. It needs a server
(`crit eval run --url`, or `crit run ... eval` through crit serve) whose model card reports `max_concurrent_requests`
above 1, as crit serve's does for a package declaring `chat-concurrent-v1`
([Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#concurrent-requests)). An adapter's engine stays
serial, and a server that reports none or 1 leaves the part unmeasured with the reason.

A **level** of N clients is one closed loop: the clients start together and each sends its next request when its
previous reply has ended, 4 requests per client.

- **The pool** is the speed cases with prompts of at most 2,048 tokens, then the held-out prompts, each its case's
  [own request](#one-request-per-case) (256 output tokens for a speed case, 64 for a held-out prompt). Client c's r-th
  request is prompt (c + r) mod the pool's size, so a client never repeats a prompt. The server prefills each one: a
  reply with cached prompt tokens fails.
- **Each level runs twice.** The greedy run's replies are compared with the serial ones and show whether the requests
  ran together. The run sampled at the prepared sampling, each prompt at its own seed (its pool position + 1), gives
  every speed figure below. The greedy aggregate stays beside them as `greedy`, comparison only, and an engine that
  cannot sample has the figures unmeasured (`sampled_missing`).
- **The levels** are N = 1, 2, 4, 8, 16, 32 and 64, up to the server's capacity and while N x (the longest pool prompt
  with its output tokens) fits the required context.

| Figure | Per level |
| --- | --- |
| `aggregate_tps` | Completion tokens of every request over the level's wall interval (first request sent to last reply read), by [validate_cohort](#served-benchmark-outcomes): a failed, missing or duplicated request, or fewer requests in flight at once than clients, disqualifies it (`qualified` false, the rate null, `errors`) |
| `peak_concurrency` | The requests in flight at once at the peak, as the clients see them |
| `streaming_peak`, `ran_together` | The replies streaming at once at the peak (their first and last tokens' intervals overlapping), and whether that is two or more (null: each reply in one chunk, or one client) |
| `ttft_ms_p50`, `ttft_ms_p95`, `decode_tps_p50` | Per request: time to its first reply text, and its tokens after the first over the time from first to last |
| `consistency` | Each reply to a speed-case prompt against that case's serial greedy reply to the same request: the speed part's, which records its request (`request_sha256`), else the request run alone first (`serial_source`); the share that match and each differing reply's first different token (with its `fork` in the exactness setting `relaxed`, [judged](#forks-in-the-relaxed-setting) on the engine). A batch-invariant engine matches every one ([batched steps](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_core/batch.md#batch-invariance)) |
| `ceiling`, `fraction_of_ceiling` | The aggregate against the batched ceiling below |
| `speedup`, `expected_speedup`, `fraction_of_expected`, `expected_missing` | The aggregate over one client's, the cost model's at the run's single-stream hit rate, the share of it reached, and why there is none |

### The batched ceiling

The ceiling of a level ([batched.py](../crit_eval/limits/batched.py)) is N tokens per step over the floor of one decode
step of N rows, the largest of:

- **its device bytes** over the probed bandwidth: the weights read on every pass once, the routed experts the rows
  touch, and each row's KV at the protocol's precision over the pool's mean context plus its fixed state;
- **its host bytes** on the faster of the host link and the CPU (the longer of the bytes over host memory's read rate
  and the rows' arithmetic on their share over the probed CPU rate; `host_path`);
- **its arithmetic**: each row's active matmul FLOPs, the output head and k/E of the experts, at each stored format's
  best rate, plus its attention.

A layer of E experts routing k per token has E(1 - (1 - k/E)^N) of them touched by N rows, so a mixture of experts reads
more of its weights the more rows a step holds. Where the [memory tiers](#memory-tiers) leave weights off the device,
the resident ones off it and the touched experts it cannot hold come from host memory every step, and so do those the
engine's cache misses, at the level's own hit rate where its requests report `expert_reads` and `expert_hits` (`level
requests`), else the run's single-stream one. Each row brings its own misses, so such an engine serves little more at N
rows than at one. Without a hit rate those misses are unmeasured and the ceiling is optimistic, which `status` says. The
bound leaves speculation out.

### The concurrency gate

The gate fails when a measured level did not qualify, when a level of 2 or more clients did not run together, or when a
batched reply differs from its serial one (in `relaxed`, at a fork that is not a near-tie).

A level **ran together** when two or more of its replies were streaming at once (`streaming_peak`, `ran_together`). Only
overlapping replies show it, since clients see every request they sent in flight whether the server queues it or not.
Two are enough: an engine that prefills one request while the others decode may never stream all of them at once.

The gate is unmeasured while the part did not run, no level beyond one client was measured, a level's replies each came
in one chunk, or no batched reply was compared with a serial one. How much more a level serves is not the gate.

### The speedup

Reported, not judged. Each level's speedup is its aggregate over the 1-client level's, beside the one the cost model
expects for the engine's placement (`expected_speedup`: its ceiling over the 1-client level's, both at the run's
single-stream hit rate) and the fraction of that it reached (`fraction_of_expected`). A dense model, read once per step
for every row, expects close to N, a mixture of experts whose misses come from host memory about 1. Without both
ceilings, or with expert misses unmeasured, `expected_missing` says why there is none.

### The concurrency goal

A drafting engine beats the one-token ceiling, so each level also records its ceiling with the drafts counted
(`drafted_ceiling`, [batched.py](../crit_eval/limits/batched.py) `drafted_floor`): a round of the engine's draft width
W, its draft steps (W of them, or W ÷ `drafts_per_pass`) each reading the draft layers' bytes once for every row (`draft_bytes_per_step`, else the
checkpoint's draft layers), then a verify pass of N rows of W + 1 columns each, every row emitting the tokens per round
the greedy speed suite measured on the pool's cases. An engine that does not draft gets the one-token ceiling, and one
that drafts without stating its width gets none (`drafted_missing`).

The aggregate of the level with the most clients against that ceiling is the goal `concurrency` and a gap (`the most
clients' aggregate at its ceiling with the drafts counted`). Like `followup_ttft` it is never a gate, and the run's
priority rule and stop record leave it out. The Qwen3.8-27B speed engine (width 5, 3.73 tokens per round, an RTX 5090)
stands at 77%, 62% and 33% of it at 1, 2 and 4 clients.

### Which levels a run measures

A staged run measures a level while it fits the budget, priced from the best aggregate measured so far (the first has no
price); one that would pass it is named in `concurrency.skipped` and the sweep stops there. A certified run and a
profile measure every level. Each level is one line of the round's [journal](README.md#journal-and-resume), so a resumed
round answers the levels it measured. `status` lists the levels, and `compare` shows their aggregates and speedups side
by side.

### Open loop

A closed loop cannot overload a server, since each client waits for its reply. Users do not wait for each other, so
after the last level the part sends an **open loop** (protocol `concurrency.open_loop`): requests at seeded Poisson
arrival times, each on a connection of its own. It is **reported, never judged**: no gate, goal, gap or stage choice
reads it.

The **capacity**, in requests a second, is the best aggregate a qualified level measured (sampled; greedy for an engine
that cannot sample) over the mean output tokens of the open loop's requests. Three **loads** offer 0.5, 0.9 and 1.5
times it. Every load and run has the same arrival pattern: the first request at 0, each next one after an exponential
gap drawn from the protocol's seed (`random.Random("crit-eval open loop 1").expovariate(1.0)`) over the offered rate. A
load sends 4 x the capacity level's clients requests (at least 16, at most 128), request i the pool's prompt i mod its
size, sampled as the levels send it.

| Figure | Per load |
| --- | --- |
| `offered_rps`, `completed_rps`, `throughput_tps` | The rate offered, and the requests and completion tokens the server completed a second over the load's wall interval (first arrival to last reply read) |
| `completed`, `failed`, `errors` | Requests that ended with a valid reply, and those the server refused or failed (counted and listed; nothing is disqualified) |
| `ttft_ms`, `inter_token_ms`, `latency_ms` | P50, P90, P95 and P99 (nearest rank over the completed requests) of the time to the first reply text, of a request's mean gap between tokens ((last - first) / (tokens - 1)) and of its time in the system. Each counts from the request's **arrival time**, not from when the client got to send it (`send_lag_ms_max`: the furthest it fell behind) |
| `in_flight_peak`, `in_flight_end` | The requests in the system (arrived, not ended) at the peak and as the last request arrived |
| `queue_growth_rps`, `queue_growth_share` | The least-squares slope of that count over the arrivals of the second half of the arrival interval (the first half fills the server), and the slope over the offered rate: the share of the arrivals that pile up |
| `latency_growth` | The median time in the system of the last third of the completed requests over the first third's |
| `overloaded` | True when `queue_growth_share` is at least 0.1 and `latency_growth` at least 1.5: the requests in flight keep growing and each waits longer than the ones before it. Null where either is unmeasured |
| `fairness` | Jain's index, (sum x)^2 / (n sum x^2), over each completed request's completion tokens a second of its time in the system: 1 when every request was served at the same rate, 1/n when one got everything |

Read the three loads together. A server with room serves 1.5 times its closed-loop capacity as it serves half of it. One
at its limit completes no more than the capacity while the first tokens' P99 and the requests in flight grow. A low
fairness index says some requests waited while others ran. Near the capacity a queue of Poisson arrivals swings widely
over a hundred requests, so one run may show it growing and the next not.

A staged run measures a load while it fits the budget (`open_loop.skipped` names one that would pass it); a certified
run and a profile measure every load. Each is one line of the round's journal. An engine whose adapter sends no arrivals
has the open loop unmeasured with the reason.

## Canvas models

A block-diffusion model such as DiffusionGemma does not decode a token a pass. It writes a **canvas** of tokens (its
config's `canvas_length`) together over several denoising passes, and the next canvas after it. `prepare` records the
canvas with the schedule of the checkpoint's `generation_config.json` (`canvases` in the prepared data), and these rules
(protocol `canvases`) replace the ones that assume a token a pass. Budgets, gates and goals are any model's.

**Quality.** No single pass gives such a model's log-probability of a text, so reference and engine score the same
question ([crit_core.canvas](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_core/canvas.py)):
the scored tokens are cut into canvases, half of each canvas's tokens are replaced by random ones that its position
alone draws, and one pass scores every token of the canvas, seeing the text before it and the whole noised canvas. A
prompt's positions are scored as canvases of the prompt, an answer's as canvases after it. The reference does so through
transformers' own forward ([canvases.py](../crit_eval/quality/canvases.py)), and its identity names the canvas and the
noise. A score's single pass does not cover the arithmetic that hands one pass's prediction to the next.

**Served replies.** A score cannot see an engine that stops denoising early, which is faster by a worse text. In place
of the honesty check, every canvas of the greedy replies to the same prompts must therefore have settled by the
checkpoint's own rule: after `max_denoising_steps` passes, or in a pass whose mean entropy over the canvas, at that
pass's temperature, is below `confidence_threshold` (times 1.1, since a reply lists the top 16 of a rounded law). Its
tokens must be that pass's most likely ones. The server reports each canvas's passes (`passes` in `crit_telemetry`);
without them the check is unmeasured. `quality.honesty.canvases` holds the rule, `replies` each canvas's passes and
entropy, and `passes_per_canvas` their mean.

**Speed and limits.** A round is one denoising pass: `tokens_per_round` is a canvas over its passes, `round_ms` the time
of a pass. A canvas can reach the client in one piece, so decode covers every output token, from the end of the engine's
own prefill (`prefill_ms`; without it, the whole request) to the last token. A pass takes at least the longer of its
weights read and a canvas of arithmetic, priced as a prompt's, and usually computes more than it reads. The decode
ceiling counts the run's own tokens per pass at that floor, the batched ceiling the same per row. How few passes settle
a canvas depends on the model and its rule, so no limit is claimed for it.

**Sampling.** A canvas's tokens are the settling pass's most likely ones at any temperature, not draws from a
distribution. The [sampling check](#sampling-check) does not apply (`sampling_check.status` says so, and the `sampling`
gate is left out), and neither does the speculative match, since nothing is drafted.

## Images

An engine that takes images gets the **image cases** (protocol `images`; `--only images` runs them alone). They are
reported, never judged, and are the run's last requests, so no other part sees them. An engine that takes no images is
sent nothing (`images.status` `unmeasured` with the reason).

Eval makes the images itself (`crit_eval.run.images`): flat cells 32 pixels a side, the cell at column cx, row cy the
colour of the first three bytes of `sha256("crit-eval image <case id> <seed> <cx> <cy>")`, as a PNG of 8 bits a channel.
The three cases are 224 x 224, 896 x 320 and 1024 x 1024 pixels. Each is sent as a base64 `data:` URL in an `image_url`
part after the text "Describe this image in one sentence.", as a greedy request of 32 output tokens that prefills its
whole prompt. First the text goes alone, once. Then a case sends its image (seed 1), the same image again and another
image of the same size (seed 2).

| Figure | What it holds |
| --- | --- |
| `prompt_tokens`, `image_tokens`, `other_image_tokens` | The prompt as the engine counts it, and what the first and the second image add over the text alone (their rows and what the chat template puts around them) |
| `ttft_ms`, `decode_tps`, `text_ttft_ms` | The medians of the three requests, and the text's own time to first token. The first token's time holds the image's decoding and its encoder |
| `repeats`, `distinct` | Whether the same image gave the same reply twice, and whether the other image gave another reply |
| `reads_image` | Over the cases, whether some reply changed with the image: false for an engine that accepts images and answers from the text alone |

A case the engine refuses or fails (an image larger than it takes, a context too small) is `failed` with the reason, and
the next case runs.

An engine takes images where it has `generate_images(messages, max_new_tokens, on_tokens)`, which returns what
`generate` returns (and, for an engine that is not behind a server, `prompt_tokens`: the prompt's tokens with its
images' rows). A served engine has it where its model card declares `chat-images-v1`, as crit serve's does for a package
whose model plugin takes images. Core's in-process eval adapter has none, so `crit eval run --package` reports the part
unmeasured: measure such a package through `crit serve` and `--url`.

## Full-vocabulary comparison

When a change trades arithmetic for speed (lower-precision activations, approximate kernels, another accumulation
order), measure the exact shift on full logit rows over a fixed corpus:

- **Host, FP64** ([metrics.py](../crit_eval/reports/metrics.py)): `log_softmax(logits, valid)`
  over the first `valid` outputs, `nll`, `kl_divergence` (KL(reference ‖ candidate) in nats,
  clamped at zero), a streaming `Summary` (perplexity, KL mean, nearest-rank quantiles, maximum)
  and `compare(reference_rows, candidate_rows, targets)`.
- **Device reference** ([logprob_compare.cu](../crit_eval/probe/logprob_compare.cu),
  [logprob_compare.h](../crit_eval/probe/logprob_compare.h)): `enqueue_row_compare(RowCompare, stream)`
  computes each row's log-softmax over a strided FP32 logits matrix and writes the target NLL,
  stores a reference, or writes the KL from a stored one. Fixed-order reductions make it bitwise
  repeatable; an out-of-range target yields NaN. Compile it beside the forward path or fuse the
  same arithmetic; [logprob.py](../crit_eval/quality/logprob.py) builds it with nvcc.

Per corpus window, run the reference path once with `store`, then every output-producing path with `reference` on the
same ids, accumulating on the host. Report the reference perplexity next to the candidate's: the ratio measures the
change, the KL tail rare moved positions. For chat models score assistant-role tokens only.

## Served benchmark outcomes

[outcomes.py](../crit_eval/run/outcomes.py) counts only complete, valid responses.
`validate_completion` checks an OpenAI-style SSE stream: status, in-band errors, finish policy,
`[DONE]` framing and reported usage (request `stream_options.include_usage`). `validate_cohort`
disqualifies an aggregate with a missing, failed or duplicated request or too little
concurrency; its rate is completion tokens over the fixed wall interval. `telemetry_count` keeps
missing telemetry `None`.
