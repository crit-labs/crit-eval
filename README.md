<div align="center">

<h1 align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/logo.png" width="88" alt="crit logo" /><br />
  crit-eval
</h1>

### Speed and quality measurement tool to compare inference engines honestly.

<p align="center">
  <a href="https://github.com/crit-labs/crit-eval/blob/main/docs/README.md"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-docs.svg" alt="Docs" height="34" /></a>
  <a href="https://crit-hub.dev"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-website.svg" alt="Website" height="34" /></a>
  <a href="https://huggingface.co/crit-labs"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-huggingface.svg" alt="Hugging Face" height="34" /></a>
  <a href="https://github.com/crit-labs/crit-eval/releases"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-releases.svg" alt="Releases" height="34" /></a>
  <a href="https://github.com/crit-labs/crit-eval/blob/main/LICENSE"><img src="https://raw.githubusercontent.com/crit-labs/.github/main/brand/button-license.svg" alt="License" height="34" /></a>
</p>

</div>

---

<br>
<br>
<br>

## Summary

**`crit-eval` runs one fixed suite against every inference engine, so results compare.**
> [!IMPORTANT]
> The same prompts, output lengths, stop handling and quality references, through the same
> OpenAI-compatible API a client uses. Every score is reported against its physical limit on your
> GPU, and quality is measured as the drift the engine itself adds to the checkpoint you chose.
> Results from different runs, agents and machines therefore compare, and engines submitted to
> [crit-hub](https://github.com/crit-labs/crit-hub) are measured with its hub profile.

---

## Quick start

```sh
python -m pip install "crit-core @ git+https://github.com/crit-labs/crit#subdirectory=inference/core/python"
python -m pip install "crit-models @ git+https://github.com/crit-labs/crit#subdirectory=models/core/python"
python -m pip install "crit-eval[reference] @ git+https://github.com/crit-labs/crit-eval"
```

Serve your engine behind an OpenAI-compatible API, then measure it:

```sh
crit-eval probe --out device.json
crit-eval fetch --model MODEL_DIR --data EVAL_DATA_DIR --packages PACKAGES
crit-eval run --url http://127.0.0.1:8000/v1 --model MODEL_DIR --data EVAL_DATA_DIR --device device.json \
  --profile hub --out result.json
crit-eval status result.json
```

`fetch` gets the checkpoint's [reference package](docs/MEASUREMENTS.md#quality) from `PACKAGES` (a folder or an
https base URL) when it has one; without it,
`crit-eval reference` scores the reference once on your GPU (the `reference` extra installs torch and
transformers for that). Inside crit the same commands are `crit eval ...`. A crit engine package runs in process
with `--package DIR`, through Core's own adapter; another engine without a server plugs in through a Python
[adapter](docs/ADAPTER.md) instead of `--url`.

---

## What `crit-eval` solves

**There is no shared way to measure a bespoke inference engine.**
> Different bespoke inference engines report vastly different types of numbers. An honest comparison requires
> downloading and running the engines yourself. `crit-eval` finally makes apples-to-apples comparison possible.

**Physics-based evaluation lets you see what performance is left on the table.**
> `crit-eval` measures your GPU's memory bandwidth and matrix-multiply rates and turns them into a limit for each
> score. Its evaluation report can tell your coding agent how much performance can still be squeezed out of your
> inference engine.

**Speed that can't hide a quality loss.**
> Many inference engines push decode and prefill speed with no regard for quality. `crit-eval` treats quality
> as a first-class KPI. It measures not only inference speed but also quality regressions.

**A hardware report rounds out the evaluation.**
> The same model on the same inference engine but on two different machines can also lead to different inference
> speeds, even if the GPU is the same. We make this transparent by also reporting the runner's hardware configuration.

---

## What `crit-eval` measures

| KPI or record | In the result | What it records |
| --- | --- | --- |
| **decode_sampled** | `status.kpis.decode_sampled` | Decode tokens per second at the model's own sampling, the decode speed, and tokens per round for speculative engines; one seed per case (`--adaptive-sampled` repeats a case at further seeds, up to 9, until its standard error is within 3%), and each case's error is reported when it has more than one. Without a sampled suite (an engine that cannot sample, a run that skipped it) it is null and decode is unmeasured |
| decode_greedy | `status.kpis.decode_greedy` | Greedy decode over the same six workloads (chat, code, math, tool calls, a long document, a 14K-token agent session), the speculative match and the repeat checks compare; labelled `comparison_only`: a greedy decode is never a speed and sets no goal |
| **prefill** | `status.kpis.prefill` | Prompt tokens per second on the two long prompts |
| **ttft** | `status.kpis.ttft` | Milliseconds to the first token over every workload |
| **long-context decode and ttft** | `status.kpis.context` | The same scores along a curve of prompts up to the required context (200,000 tokens by default; the required context itself on a certified run) |
| **perplexity** | `status.kpis.perplexity` | The engine's perplexity over the reference's: the worst served set (served tokens, each long length) against its limit; the prompt positions' ratio is reported per set in `quality.sets`, not judged, in either quality mode ([prompt positions](docs/MEASUREMENTS.md#quality)) |
| **kl_divergence** | `status.kpis.kl_divergence` | Mean and p99 KL divergence of the engine's token distributions from the reference's: the worst set against its limits; per set in `quality.sets` |
| limits and gaps | `headroom` | Each KPI's physical limit on this machine, from the probe's best rate per format (cuBLASLt GEMM or raw tensor cores), and what each term (model pass, draft steps, verify pass, draft width, drafter acceptance, prefill, first token) would give at its floor |
| fixed decode fraction | `headroom.fixed_decode` | Decode over one token per pass at the model files' bytes and the probed bandwidth, per case and overall: a denominator the engine's own report cannot move, above 1 with speculation (reported, not judged) |
| prefill by activation format | `headroom.activations` | The prefill and TTFT ceilings with the quantized matrices' prompt activations at BF16, FP16 accumulation, FP8 and the stored format, which of them the quality evidence rules out, and the reachable limit: the fastest shown to pass |
| prefill by term | `crit-eval status --kernels` | With a kernel trace, each prefill term (matmul per weight format, attention, recurrence, other kernels, host) against its floor, a gap per term, and a speculative round split into verify pass and draft steps |
| time to first token by part | `headroom.ttft` | Each case's time to first token split into the engine's own prefill and first token and the rest (server, tokenizer, HTTP) |
| stalls | `status.kpis.stalls` | Each speed case's longest and p99 gap between streamed chunks after the first token, in ms and in decode rounds (reported, not judged) |
| energy | `status.kpis.energy`, `energy`, each speed case's `energy` | Joules per prompt token and per output token, average and peak watts per speed case from NVML's energy counter (or power readings), and the device's idle draw before the suite; unmeasured without NVML (reported, not judged) |
| tool calls | `status.kpis.tool_calls` | Tool calls in the agent cases' output up to the first end token, in the chat template's format: valid, invalid, and truncated by the output limit (reported, not judged) |
| quality noise and attribution | `quality.sets.*.budget_spread`, `quality.attribution` | Each set's share of the drift budget with its spread over its positions; with `--attribute-drift`, each matrix group's share of the budget |
| free device memory | `context.device_memory` | Device memory left free with the engine built for the required context, beside the capacity gate |
| gates | `status.gates` | Repeatable output, request history, prompt cache, retrieval, exactness (the run's setting, strict or relaxed), speculative match, sampling and quality, each passed or not, with every KPI against its limit (`status.kpis`) |
| retrieval | `context.retrieval` | Facts at the start, middle and end of long prompts, found or not |
| exactness | `requirements.exactness` | The exactness setting the run judged in: `strict` (the default) or `relaxed` ([measurements](docs/MEASUREMENTS.md#exactness-setting)) |
| speculative_match | `speculative_match` | Whether speculative output equals plain greedy, case by case |
| sampling | `sampling_check` | Whether sampled tokens follow the model's distribution |
| request history | `history` | Whether the same greedy requests give the same tokens after a long request history |
| prompt cache | `followup`, `headroom.followup` | Follow-up turns answered from a prompt cache: the same answer, their prefill and ttft, and the ttft against its floor with a prompt cache, one read of the weights where a turn adds a few tokens (the goal `followup_ttft`) |
| held-out prompts | `heldout` | Speed on ten prompts in other languages and styles, never used for tuning |
| hardware | `host`, `device` | OS, CPU, RAM and GPUs (name, VRAM, driver, PCIe link), and the measured GPU bandwidth and matmul rates, PCIe transfer rates, host memory bandwidth and CPU throughput |
| engine | `engine` | What the engine reported: name, configuration, max context, drafting, bytes read per pass |
| model | `model`, `model_sha256` | Name, repository and revision, format, architecture and quantization |
| reference | `reference` | The reference that computed the quality scores (version, transformers, torch, GPU) and the package they came from |
| run | `crit_eval_version`, `protocol`, `profile`, `requirements`, `timing` | Which `crit-eval`, protocol and profile measured it, the drift budget it was held to, and how long each part took |

---

## Commands

| Command | Does |
| --- | --- |
| `probe` | Measure the device's bandwidth, cuBLASLt GEMM rates per weight format and raw tensor-core rates per input and accumulator format (needs nvcc) |
| `context` | The max context for a model on a device: the model's positions and the device's memory |
| `prepare` | Freeze the suite as token ids for one model |
| `reference` | Score the prepared quality texts once on the checkpoint |
| `fetch` / `pack` | Get a checkpoint's reference package, or add one to a package folder |
| `pin` | Record an engine's plain greedy output of every speed case as the data's decode text |
| `run` | Evaluate one engine, through `--url` or an `--adapter`; with an adapter, `--only quality` checks quality in process (development evidence) and `--attribute-drift` attributes the drift to matrix groups |
| `status` / `compare` | Gates, goals, KPIs against their limits and gaps (`--kernels` joins a kernel trace to the prefill floor, `--device` and `--data` price a result again); results side by side |
| `ab` | Alternate two engines' speed runs in one session and report paired ratios |
| `kernels` | Trace every kernel of the speed cases (CUPTI, Linux), prefill on a fresh prompt, and rank them by GPU time per phase and prefill-floor term |

---

## Limitations

| Area | Current status |
| --- | --- |
| Quality reference | Quality is measured against the checkpoint as stored, for example an NVFP4 quantization, not against the full-precision model. `crit-eval` reports the drift the engine adds, never the quantization loss of the checkpoint itself, so quality results of two different quantizations of a model do not compare. |
| What quality covers | Drift on fixed texts: six conversations (prose, code, math, tool calls and more) and one long text each at 1K, 4K and 32K tokens, as perplexity ratio and KL divergence. It is not a task benchmark: no accuracy on MMLU-style questions, coding tests or agent tasks. |
| Reference coverage | The reference runs the model through transformers' modeling code in FP32, so it needs an architecture transformers implements and a CUDA GPU with the machine to itself for 5 to 25 minutes. Checkpoints in exl2 are refused. Reference packages for three checkpoints are published on Hugging Face ([crit-labs/crit-eval-references](https://huggingface.co/datasets/crit-labs/crit-eval-references)) and fetched by default. |
| Rounding-sensitive models | Where a model amplifies rounding (MoE routing near-ties, sparse-attention ties, recurrent state), two valid FP32 runs of the reference disagree; quality is then judged against twice the reference's own spread instead of the budget, which is looser for those models. |
| Speed | Single-stream decode, prefill and time to first token are the speed KPIs; an engine that runs several requests at once also gets the concurrency part (closed-loop clients, 1 to 64), whose gate judges that batching changes no reply and that the requests ran together, and whose speedup is reported against the cost model of the engine's placement, not judged; an open loop of Poisson arrivals below, near and above the measured capacity then reports the first-token and inter-token percentiles, queue growth and fairness under load, never judged. The sampled decode runs one seed per case; `--adaptive-sampled` repeats a noisy case at up to nine seeds, so an engine whose speed swings with the drawn text takes longer to measure that way, an option the result records. |
| Hardware | NVIDIA GPUs only: the probe builds with nvcc and measures one GPU. Multi-GPU engines are not measured as such. PCIe, host memory and CPU rates are recorded; an engine that declares the bytes it reads from host memory per pass (`host_bytes_per_pass`) gets them priced at those rates, every other engine gets GPU-only limits. An engine whose experts the device cannot all hold is priced at its own expert cache hit rate (`expert_reads` and `expert_hits`, or its `telemetry()`); without one, the expert misses beyond what the device's capacity forces are unmeasured, never assumed, and its floors and ceilings read every other routed expert from the device: optimistic, as `status` says. On Windows the CPU probe uses AVX2, which under-reports an AVX-512 CPU. |
| Long context | The hub profile measures the long-context curve at its two ends and interpolates the points between; only the full profile measures every point. |
| Comparability | Results compare only under the same protocol series and profile, on prepared data of the same checkpoint. |

---

## Documentation

| To… | Read |
| --- | --- |
| Run `crit-eval` and read its results | [Guide](docs/README.md) |
| See every case, score, limit and gate | [Measurements](docs/MEASUREMENTS.md) |
| Set the required context | [Context](docs/CONTEXT.md) |
| Plug in an engine without a server | [Adapter](docs/ADAPTER.md) |
| Build an engine to measure | [crit](https://github.com/crit-labs/crit) · [Building engines](https://github.com/crit-labs/crit/blob/main/docs/BUILDING_ENGINES.md) |
| See release history | [Changelog](CHANGELOG.md) |

