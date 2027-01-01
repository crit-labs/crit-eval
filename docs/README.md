# crit-eval

[Overview](README.md) · [Measurements](MEASUREMENTS.md) · [Context](CONTEXT.md) · [Adapter](ADAPTER.md)

crit-eval combines physics-based performance targets with common speed and quality tests.
Measured bandwidth and compute throughput set the limits each engine aims to approach.
[Core](https://github.com/crit-labs/crit/blob/main/inference/core/README.md) provides the
runtime, [Inference](https://github.com/crit-labs/crit/blob/main/inference/README.md) supplies techniques,
[Kernels](https://github.com/crit-labs/crit/blob/main/kernels/README.md) helps select kernels, and crit-eval measures the resulting engine.
Every engine runs it the same way: `crit eval` fixes the prompts, output lengths, stop handling
and quality references, so results from different runs, agents and machines compare.

```text
# once per machine
crit eval probe --out device.json
crit eval context --model MODEL_DIR --device device.json

# once per checkpoint: a published reference package, or your own
crit eval fetch --model MODEL_DIR --data EVAL_DATA_DIR [--packages FOLDER_OR_URL]
crit eval prepare --model MODEL_DIR --data EVAL_DATA_DIR
crit eval reference --model MODEL_DIR --data EVAL_DATA_DIR [--no-allowance] [--no-baseline] [--canaries]
crit eval pin --adapter my_adapter.py --model MODEL_DIR --data EVAL_DATA_DIR [--context TOKENS]
crit eval pack --data EVAL_DATA_DIR --packages FOLDER

# each engine
crit eval precheck --url http://127.0.0.1:8000/v1 --model MODEL_DIR --data EVAL_DATA_DIR --context TOKENS
crit eval run --url http://127.0.0.1:8000/v1 --model MODEL_DIR --data EVAL_DATA_DIR --device device.json --context TOKENS [--quality-mode preserve] [--exactness strict] --out result.json
crit eval status result.json [--baseline earlier.json] [--device device.json] [--data EVAL_DATA_DIR] [--kernels kernels.json]
crit eval compare a.json b.json

# engines in process: a crit package (--package DIR) or your adapter (--adapter FILE)
crit eval run --package DIR --model MODEL_DIR --data EVAL_DATA_DIR --device device.json --out result.json
crit eval ab --package DIR --config A.json --config-b B.json --model MODEL_DIR --data EVAL_DATA_DIR --out ab.json
crit eval kernels --package DIR --model MODEL_DIR --data EVAL_DATA_DIR --device device.json --out kernels.json [--work RULES]
```

| To | Read |
| --- | --- |
| Install crit-eval and see what each command needs | [Setup](#setup) |
| Measure a GGUF, or a checkpoint quantized elsewhere | [GGUF models](#gguf-models), [Other weight formats](#other-weight-formats-and-quantization-schemes) |
| Measure an engine through its server | [Engines behind a server](#engines-behind-a-server) |
| Know how far a run goes in the time it has | [Stages](#stages), [Pre-check](#pre-check) |
| Go on from a run that stopped | [Journal and resume](#journal-and-resume) |
| Read a result, and compare two | [Results and status](#results-and-status), [Protocol versions](#protocol-versions) |
| See where the GPU time goes | [Kernel profile](#kernel-profile), [Kernel workbench](#kernel-workbench) |

Results report facts; crit-eval does not classify or rank. The builder reasons from them:

- **Gates**, the only pass/fail checks: every speed case ran, and those decoded more than once repeated their
  output; the same
  greedy requests give the same tokens on the fresh engine and after everything else it served
  (request history); the engine's scores of the served tokens of fixed quality texts (after its own
  prefill, through its decode) stay within the drift budget of the model's checkpoint's in every
  quality set, including texts of 1K-, 4K- and 32K-token prompts (the run's [quality
  mode](MEASUREMENTS.md#quality) sets that budget: how much drift from the checkpoint the engine may
  trade for speed, `speed` by default), and its served replies score
  alike (honesty), as the run's [exactness setting](MEASUREMENTS.md#exactness-setting) asks: `relaxed` by
  default, repeatable rows that may round apart, bounded and allowed to fork at near-ties, or `strict`, the
  bits of the same token on both paths and no output difference anywhere (`--exactness strict`);
  an engine that states the levels its rows keep keeps the setting's (exactness); follow-up turns run again after everything else answer as they did first,
  whatever the engine served from a prompt cache (prompt_cache); the
  engine serves a request at the required context, answers facts placed at the start, middle
  and end of long prompts up to it verbatim (retrieval) and is not slower at a lower context;
  with `--speculative-match required`, speculative output equals plain greedy; sampled tokens follow the
  model's sampling distribution ([sampling](MEASUREMENTS.md#sampling-check)); beside the baseline's package (normally the
  run's first candidate), loaded by turns with this one, the held-out prompts keep up
  ([generality](MEASUREMENTS.md#held-out-prompts-and-generality)); requests served at
  once decode what each decodes alone and ran together (concurrency); an engine that computes on the host was
  measured on a quiet one ([host_quiet](MEASUREMENTS.md#host-quiet)). A failing gate blocks
  qualification whatever the speed.
- **Goals and KPIs:** decode, prefill, time to first token and the long-context scores, each
  against its physical [limit](MEASUREMENTS.md#limits); quality as the share of the drift budget
  the worst set uses. crit-eval states each goal with the fraction of its limit reached and its run-to-run
  spread, and leaves their order to the run (`crit run`). The decode KPI,
  its goal and the stop record's decode are the [sampled decode](MEASUREMENTS.md#sampled-speed), at the
  model's own sampling, with the greedy decode reported next to it. Once the follow-up turns ran, their time to
  first token is a goal too (`followup_ttft`), against its
  [floor with a prompt cache](MEASUREMENTS.md#follow-up-turns-and-the-prompt-cache): stated like the others, and
  outside the run's priority rule and stop record, which rank and account for the five above. So is the aggregate
  of the most clients the [concurrency](MEASUREMENTS.md#concurrency) part measured (`concurrency`), against its
  batched ceiling with the drafts counted.
- **Gaps:** what each term (model pass, draft steps, verify pass, draft width, drafter acceptance,
  prefill at its stored-format and at its reachable ceiling, TTFT) would give at its floor, with a
  kernel trace (`status --kernels`) each prefill term too, plus missing inputs that hide a limit.
- **Concurrency:** a served engine that runs several requests at once gets closed-loop levels of 1 to 64
  clients with each level's aggregate tokens per second against its batched ceiling, its first tokens, its
  per-request decode, whether its replies equal the serial ones and its requests ran together (the concurrency
  gate), and its speedup over one client's beside the cost model's expectation for the engine's placement
  (reported, not judged; [concurrency](MEASUREMENTS.md#concurrency)), then an [open loop](MEASUREMENTS.md#open-loop)
  of Poisson arrivals below, near and above that capacity: first-token and inter-token percentiles, queue growth,
  overload and fairness (reported, never judged).
- **Images:** an engine that takes images (a served one declaring `chat-images-v1`) gets three
  [image cases](MEASUREMENTS.md#images) as its last requests, with images Eval makes itself: the prompt tokens an
  image becomes, the first token and decode with it, and whether the reply changes with the image (reported, never
  judged; any other engine is sent nothing).

## Package layout

| Folder | What it holds |
| --- | --- |
| [crit_eval/](../crit_eval/) | `cli.py` (`crit eval`), the protocol ([protocol.json](../crit_eval/protocol.json)), the suite's texts ([suite/](../crit_eval/suite/)), the CUDA probes ([probe/](../crit_eval/probe/)) and the examples: an adapter and the scoring call ([examples/](../crit_eval/examples/)) |
| [run/](../crit_eval/run/) | Running an engine through the suite: adapters and servers, request outcomes and deadlines, run estimates, `ab`, `pin`, the measuring host |
| [quality/](../crit_eval/quality/) | The quality reference: prepared data, reference scores, the fixed texts and reference packages |
| [limits/](../crit_eval/limits/) | The physical limits: device probe, the model's arithmetic and bytes per token, context, kernel traces, how a checkpoint stores its tensors |
| [reports/](../crit_eval/reports/) | Metrics, `status` and `compare` |
| [architectures/](../crit_eval/architectures/) | The only architecture-specific code: GGUF layouts per architecture and faster forms of modeling code |

## Setup

Install crit-eval as its [README](../README.md#quick-start) says, or run `python -B -m crit_eval ...`
from a checkout on another host (for example WSL) with crit-core installed beside it. `run` prepares missing data; the steps can also run
separately:

| Command | Does | Needs |
| --- | --- | --- |
| `probe` | Device ceilings: free memory, copy bandwidth, GEMM and raw tensor-core TFLOPS per format | CUDA toolkit (`nvcc`, cuBLASLt) on the target machine, or on ROCm `--backend hip` with `hipcc` and hipBLASLt |
| `context` | The max context the engine must serve | the probe result, `config.json`, safetensors or GGUF headers |
| `fetch --model M --data D` | The checkpoint's published [reference package](MEASUREMENTS.md#reference-packages): prepared data and scores | a network connection or a package folder |
| `prepare --model M --data D` | Freeze the suite as token ids, with arithmetic per token; `--chat-template FILE` for a model without a [chat template](#chat-templates) of its own | `tokenizers`, `jinja2` |
| `reference --model M --data D` | Score the quality texts once on the checkpoint `D` was prepared from and store the scores in `D` | `torch`, `transformers`, `safetensors` (`gguf` for a GGUF), a GPU |
| `pin` | Pin the decode text (once per data directory) | the engine's dependencies |
| `run` | Evaluate an engine | Python standard library and the engine's dependencies |
| `precheck` | In minutes, the gates an engine most often fails a whole round on ([Pre-check](#pre-check)) | as `run` |
| `kernels` | Rank kernels by GPU time per phase | Linux, a CUDA toolkit with CUPTI, or ROCm with rocprofiler-sdk (`--backend hip`) |

Use one data directory per model so every engine gets the same prompts. Data prepared for an
earlier protocol series does not run: prepare it again into a new directory and pin it
again. Keep data and results outside product folders, for example in the run's workspace. The
reference needs a compatible CUDA GPU to itself; the engine under test can be CPU or GPU.
`reference`, `pin`, `run --adapter`, `ab` and `kernels` take the machine's engine lock, shared with
`crit run measure` and `crit serve`: one model-loading process at a time, the others wait and say who
holds it ([SERVING.md](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#start-the-server)). `run --url` takes none: the server loaded its engine.

## Chat templates

Prompts render with the model's own chat template, thinking off (`enable_thinking` false, or a `reasoning_effort` of
`no_think` where the template names it). A model that carries none renders
with the one crit ships for its family, by `config.json` `model_type`: DeepSeek V4 (`deepseek_v4`)
publishes a Python encoder instead, and crit's port of it
([deepseek-v4.jinja](../crit_eval/architectures/templates/deepseek-v4.jinja), given to Core's text layer
through its registry when `crit_eval` is imported) renders exactly
what the encoder does, on its golden tests and on every prompt of the suite. Any other model without
one takes `--chat-template FILE` at `prepare`, and at `run` and `fetch` when they prepare or fetch
its data; a model with its own refuses one. `prepared.json` records the template as `chat_template`:
its `origin` (`model`, `crit` or `file`), its `sha256` by name and, for crit's or a file's, its
`file` name and `source`. A template that is none of the model's files is part of the model's
identity, so `reference`, packages and `crit run ... eval` find the checkpoint's data by it, and
`run` refuses data prepared with another one, or with an earlier crit's own. Eval injects that
template into every request to a server that takes a request's own (`chat-request-template-v1`:
`crit serve`, whatever its `--chat-template`), so the engine renders exactly what prepare rendered;
another server must render the same template itself. An adapter loads the text for a
`--chat-template` file with `load_model_text(model, chat_template=SOURCE)`.

## GGUF models

`--model` takes a GGUF as it comes: one `.gguf` file, the first part of a `gguf-split` set, or a
folder holding one of them. Nothing else is needed. GGUF's converter writes the model's
description into the GGUF's metadata, and Core derives the files the rest of crit reads from it
([crit_core.model](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_core/model/README.md#gguf)): `config.json` from the
architecture's shape and RoPE keys, by the config rules crit-eval gives Core for each architecture
([gguf_config.py](../crit_eval/architectures/gguf_config.py)), `tokenizer.json` and `tokenizer_config.json` from the
vocabulary, merges and special tokens, the chat templates from `tokenizer.chat_template`, and
`generation_config.json` from the end-of-generation tokens and any `general.sampling.*` defaults.
crit runs no GGUF runtime for any of it; `reference` needs the `gguf` Python package to decode
the tensors, one that knows the GGUF's architecture: the gguf 0.19.0 release predates `deepseek4`
and `qwen4exp`, so DeepSeek V4 and Qwen3.8-Flash-Next GGUFs need the gguf-py of a GGUF converter checkout
that has them (`PYTHONPATH=CHECKOUT/gguf-py`, or `pip install CHECKOUT/gguf-py`).

```text
crit eval prepare --model ~/models/Qwen3.5-27B-IQ3_S.gguf --data DATA
```

The sampled speed suite runs at the model's own sampling defaults. A user who wants another
sampling measured passes it at prepare, `--sampling temperature=0.6,top_p=0.95,top_k=20`, and every
result from that data records and labels it as an override
([Sampled speed](MEASUREMENTS.md#sampled-speed)).

From a Hugging Face GGUF repository, download the one quantization you want and point at that
file: a folder with several quantizations holds several models and is refused.

Configs are derived for the `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`,
`deepseek4` (DeepSeek V4), `qwen4exp` (Qwen3.8-Flash-Next), `glm5-next` (GLM-5.3-Flash) and `gemma4` (Gemma 4)
architectures (another
architecture gets the generic shape keys when its metadata needs nothing more, and is refused by
name otherwise), tokenizers for byte-level BPE
vocabularies with the `qwen2`, `qwen35`, `llama-bpe`, `deepseek-v3`, `joyai-llm` (DeepSeek V4's)
and `gpt-2` pre-tokenizers. For anything else, put the base model's
own files beside the GGUF in its folder. A folder's own files are used by group (the config; the
tokenizer with its templates; the generation config) and only the groups it lacks are derived.
The files it has must agree with the GGUF: layers, width, heads, head size, MLP and expert widths,
vocabulary, norm epsilon, RoPE base, every token string and BPE merge, so files from another model
are an error rather than a silent drift.

The context, the ceiling and the model identity count the GGUF's stored bytes per block type
(the identity also hashes the derived files). `reference` decodes every block type gguf-py
decodes (bit for bit as ggml's own dequantization) and undoes the converter's layout per
architecture before the official modeling code runs
([gguf_layout.py](../crit_eval/architectures/gguf_layout.py)), for the same architectures; others
are refused by name. DeepSeek V4's converter starts from DeepSeek's own checkpoint and stores its
FP8 matrices as Q8_0 and its FP4 experts as MXFP4 (bit for bit); the reference reads them as stored,
renames every tensor to transformers' DeepseekV4 names and returns the hash-routing tables
([gguf_deepseek4.py](../crit_eval/architectures/gguf_deepseek4.py)). Qwen3.8-Flash-Next's converter
writes matrices that read the same input as one (hyper-connection down and inject, the delta net's
QKV and gate, beta and alpha), splits the indexer's query/key projection, stores its zero-centred
norms as 1 + w and moves the n-gram hash constants to metadata; the reference takes each half back,
joins the projection, subtracts the 1 (one rounding) and reads the constants exactly, from GGUFs
written with or without the merges ([gguf_qwen4exp.py](../crit_eval/architectures/gguf_qwen4exp.py)). A GGUF
whose attention layers have no compress ratio (the converter writes that when transformers renamed
the layer types it read) runs plain attention in GGUF's runtime and is refused. Gemma 4's converter
writes its geometry per layer kind (the sliding layers' and the full layers' own KV heads and head
size, keys equal to values where a full layer holds no value projection, the full layers'
proportional RoPE as a `rope_freqs` tensor) and moves the router's two scale vectors; the config
states each and the reference moves the vectors back, with no rounding
([gguf_gemma4.py](../crit_eval/architectures/gguf_gemma4.py)); it needs a transformers with Gemma 4
and a gguf package that knows `gemma4`. Hy4.1-flash's converter keeps every layer's n-gram table in one and
joins that memory's projections and norms; the reference takes them apart with no rounding, from a GGUF with the release's
`config.json` beside it ([gguf_hy4flash.py](../crit_eval/architectures/gguf_hy4flash.py)), and needs a transformers with
`hy_v4_flash`. Embedding tables are
read by rows: a row of a GGUF tensor is whole blocks of its format, so a lookup reads and decodes only
the rows it needs, never the whole table (Qwen3.8-Flash-Next's n-gram table is about 95 GiB). A
block type the gguf package cannot decode is refused by name: ISTA-DASLab's GSQ-RCO quantizations
store `Q2_0` blocks (type 42), which need a gguf-py that has them, such as a checkout's that
knows `qwen4exp`. The GGUF is the reference: an engine that serves it is judged against the
quantized model as stored. A multimodal projector (`mmproj-*.gguf`) beside it is ignored.

## Other weight formats and quantization schemes

`--model` also takes PyTorch state dicts (`pytorch_model.bin`, sharded with its
`pytorch_model.bin.index.json`, or a `.pt`/`.pth` file) and ONNX graphs exported from a Hugging
Face checkpoint (Optimum, `torch.onnx`), with the model's description files beside them as
usual. Core reads a state dict's pickle without running it, so a file that would run code under
`torch.load` is refused
([crit_core.model](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_core/model/README.md#pytorch-state-dicts)), and names an
ONNX graph's weights as the checkpoint it came from
([ONNX](https://github.com/crit-labs/crit/blob/main/inference/core/python/crit_core/model/README.md#onnx)). Where a repository ships safetensors
beside either, the safetensors are the weights.

Quantized checkpoints are read as stored, whatever writes them
([schemes.py](../crit_eval/limits/schemes.py)): FP8 (per tensor, per row or per block, compressed-
tensors or DeepSeek/Qwen `weight_scale_inv`), NVFP4 (compressed-tensors, ModelOpt), compressed-tensors
int (pack-quantized W4A16/W8A16, symmetric or with zero points, and int-quantized W8A8), AWQ GEMM,
GPTQ (2, 3, 4 and 8 bits, `gptq` and `gptq_v2`), MLX (affine of any width, mixed per-module widths,
`mxfp4`, `nvfp4`, `mxfp8`), bitsandbytes (NF4 and FP4, double-quantized or not, and LLM.int8) and
ONNX Runtime's MatMulNBits. `reference` decodes each to exactly the FP32 values the format's own
library produces (the tests check this against GPTQModel, AutoAWQ, mlx, bitsandbytes,
compressed-tensors and onnxruntime on models those tools wrote, and that the reference scores such
a model exactly as transformers scores its dequantized twin). The ceiling counts each matrix once
at its stored format's rate: weight-only integer codes at bf16 (engines widen them for the GEMM),
8-bit integer weights with per-row scales at fp8 (int8 tensor cores run at the FP8 rate), MXFP4 at
nvfp4. Refused by name: AWQ GEMV layouts, GPTQModel's planar 5/6/7-bit layout, generative ONNX
graphs (a `genai_config.json` beside them: fused, renamed layers), ONNX quantized ops other than
MatMulNBits, and EXL2, which is decoded only in CUDA kernels, so there is no CPU dequantization to
check against. EXL3 is decoded on the CPU: its tiles with the format's own integer arithmetic and FP16
roundings (the tests check every codebook and bitrate against the format's CUDA decoder, bit for bit),
the Hadamard rotations and sign vectors around them in FP32.

`reference` runs the text model's own transformers forward in FP32 and streams its decoder
layers onto the GPU one at a time ([reference.py](../crit_eval/quality/reference.py)). One pass
per prompt records what the forward hands each layer, without running it; each layer is then
loaded once and run for every prompt, and the forward runs again on the last layer's output so
its own tail (final norm or mixer) gives the head its input. Whatever a model does around its
layers, such as embedding scales, repeated residual streams, multi-axis positions, per-layer
inputs and its masks, is therefore its own code. Checkpoint names reach the modeling code's
parameters through transformers' conversion mapping for the model type: per-expert matrices
become fused expert tensors (each expert decoded on its own first), a table stored in shards is
concatenated, and a text model stored under a multimodal prefix is found by its layer names.
Vision towers and draft (MTP) layers are never read.

A model type the installed transformers has no modeling code for is refused, naming the transformers version that has
it where crit-eval knows one (`MODELING_SINCE` in crit_eval/quality/checkpoints.py: `qwen4_moe` needs 5.27, or the
release the checkpoint was saved with), unless its checkpoint ships its own
(config.json's `auto_map`, Python files beside the weights) and you trust it: `--trust-remote-code` on `run` and
`reference`, or `trust_remote_code = true` in settings.toml (which `crit run` reads too). The reference then builds
the model from that code, read from the checkpoint's folder only: an `auto_map` naming another repository, or a
module missing from the folder, is refused, and nothing is downloaded. Where the code maps no `AutoModel`, the
reference takes its causal LM with the output head replaced by an identity, so the forward ends at the final hidden
state as a base model's does, and reads the head's stored weight itself; a matrix the code holds in its stored codes
(an integer parameter of the stored shape, decoded by the code itself) is loaded as stored. Trusting it runs that
Python on your machine. Each layer's stored tensors are read ahead
while the previous layer runs, in large reads in file order into one host buffer (one layer, at
most 8 GiB), and reach the GPU in one transfer, where they are dequantized. Embedding lookups
read and decode only the rows they need, by parallel reads of exactly their bytes (plain, FP8 and
NVFP4 tables, including a sharded table with one scale), so a hashed n-gram table larger than
host memory is never built. Experts
run transformers' eager per-expert loop. The long prompts use chunked attention with boolean
masks only where the modeling code needs one (for example a sparse-attention indexer). Where
modeling code loops in Python over every token, the reference binds a form that computes the same
at once, only to the code it was checked against ([indexers.py](../crit_eval/architectures/indexers.py):
qwen4_exp's sparse-attention indexer, which pools every complete key block once instead of once per
query; floating-point ties at its top-k edge are left to the device, as in the loop).

`reference` scores every position of every prepared quality text (a conversation's prompt
followed by its written answer) once per model, suite and reference version, and stores per
position the target log-probability and the reference's top 16 under `D/reference/`: one
safetensors file per text and `index.json` with the identity (the reference's version, the
transformers and torch versions, the GPU, the model and every text's ids) and each file's sha256,
about 16 MB for the suite. Every engine's scores of the same texts are judged against them, so a
candidate costs only its own engine time. A text runs in chunks of 8,192 tokens that resume the
cache the model's own forward builds (transformers' Cache: keys and values, sliding windows,
linear-attention or Mamba states), kept per decoder layer in scratch files until the text is
scored, so no mask of the whole text's length squared is built. The chunks run layer-major: a
layer, once loaded, runs every chunk it can before the next layer loads, with each chunk's hidden
states on the host. The forward reads the state of a few layers between chunks (usually the first
layer of each kind), so the layers up to those run chunk by chunk and the rest are loaded once;
the reference checks every read of another layer's state and of the cache's own attributes against
what the chunk-major order (each chunk a round through every layer) would see, and runs the texts
that way where they differ; either order gives the same scores. A model whose cache cannot be
resumed runs each text whole. Under `crit run ... eval` the reference scores the data's texts
before the first candidate is served, stopping at the reservation's deadline, which it checks
between layers and texts.

## Engines behind a server

`--url` measures an engine behind any OpenAI-compatible server through its streaming
`/chat/completions`, with no adapter: `crit serve` and other servers alike. `--context` is the
context the server was started with, `--model` the model directory the data was prepared from
(its tokenizer encodes the replies), and `--served-model` names the model when the server lists
several. A key for the server goes in `CRIT_SERVER_KEY`. crit-eval sets no time budget of its own:
each request may take the protocol's floor plus a slack times what the engine's earlier requests
in the same crit-eval say it should (`requests.timeout`: prefill time grows at most quadratically with
the prompt, a decode step at most linearly with the context), and a request past that stops the
crit-eval as hung. The bound is the wait for each streamed event: keep-alive comments a server sends in
between, such as `crit serve`'s `: ping`, are no answer.

The greedy cases send `temperature: 0`; the [sampled speed](MEASUREMENTS.md#sampled-speed) cases send the
model's own sampling (`temperature`, `top_p`, `top_k`, `min_p`) and a `seed`, and the sampling check asks
for `logprobs` and `top_logprobs` on its streamed replies.

Every prompt goes as the chat messages and tools `prepare` froze next to its token ids, rendered with the data's
chat template ([Chat templates](#chat-templates)): the speed cases, held-out prompts, request history, the
long-context curve and retrieval. A server whose card declares `chat-request-template-v1` (crit serve) gets that
template with every request, as `chat_template` (the template prepare rendered the prompt with: `tool_use` for a
prompt with tools where the model has one), so the template it renders other requests with, such as `crit serve
--chat-template`'s, changes nothing measured. Another server applies its own chat template, which must be the
data's. Prompt
and output lengths are the server's `usage` counts, which it must stream
(`stream_options.include_usage`), and every sample records them as `served`
with the finish reason. No standard field turns end tokens off, so a reply that ends early,
typically at a tool call, is measured on the tokens it has. The server must prefill every
timed request: a reply whose usage reports cached prompt tokens
(`usage.prompt_tokens_details.cached_tokens`) fails. Retrieval requests, judged on their text
alone, may be served from a prompt cache. A server whose card declares `chat-prompt-cache-v1` (crit
serve, for an engine built on Core's prompt cache) takes that per request: every request but the
follow-up turns and retrieval carries `"crit": {"prompt_cache": false}`, so an engine with a prompt
cache is timed and scored on a full prefill and still serves the follow-up turns from its cache.
Another server's cache has to be off for the run ([Setting up the server](#setting-up-the-server)).
Prefill and first-token times include the server's HTTP and templating. A running server cannot
be opened at a lower context, so the lower-context gate stays unmeasured, except under
`crit run ... eval`: it serves a run's candidate itself, first at the lower context, then builds it
again at the run's context in the same resident host, which keeps the model's files, device
weights and whatever host-side weights the adapter keeps in the process
([Building engines](https://github.com/crit-labs/crit/blob/main/docs/BUILDING_ENGINES.md#run-the-common-eval-suite)). From `crit serve` crit-eval also
reads the loaded engine's `engine_facts` (whether it speculates, its draft width and the bytes a
pass and a draft step read, [Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#engine-facts-and-plain-decoding)) and each
reply's drafts accepted per round, so a served candidate gets the same decode limits as an
adapter's (any server may stream the same `crit_telemetry` object on an event of its reply: `accepted`, drafts
accepted per round, and `expert_reads` and `expert_hits`, its device expert cache's reads and hits; without them a
speculating engine is priced as one token per pass, and an offloading one has its expert misses beyond what the
device's capacity forces unmeasured (crit serve's `/health` `engine_telemetry`, the expert cache's reads and hits,
prices them too), its floors optimistic, and `status` says which), and checks exactness on the same engine through
plain decoding (`chat-plain-v1`).

A server whose model card reports `max_concurrent_requests` above 1 (crit serve's, for a package declaring
`chat-concurrent-v1`) also gets the [concurrency](MEASUREMENTS.md#concurrency) part after every other one: closed-loop
clients sending the speed and held-out prompts at once. The concurrency gate fails a reply that batching changed
and a level whose requests did not run together (one reply streaming at a time); each level's speedup is reported
beside the cost model's expectation. It changes no single-stream figure.

Quality needs the engine's own scores of the fixed texts, from the paths it serves with: `POST
/v1/crit/score` on `crit serve` for packages declaring `chat-score-v1`
([Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#fixed-text-scores)) returns every prompt position from one prefill of the
prompt and every continuation token from its decode, forced to the continuation
([Measurements](MEASUREMENTS.md#quality)). The honesty check then takes the engine's greedy replies
to the conversations and the 32K-token prompts as quality replies, with `logprobs` and 16
`top_logprobs` (the server renders each prompt to the token count the data's chat template does,
thinking off, and names every reply token by its bytes; `crit serve` does for
packages declaring `chat-logprobs-v1`, [Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#token-log-probabilities)), and
scores the same tokens through the score call: the two must agree. Since that needs the data's
chat template, a round that measures quality requires every prompt sent as its frozen messages
to render to its prepared token count from the first request on: a server on another template
(thinking on, a default system prompt) fails at once, not after the speed parts. Run `crit eval
reference --model M --data D` once before, with no engine on the device. A server without [the
scoring call](#the-scoring-call) gets no quality figures, and its result says it is speed-only; an adapter's engine with `score()` gets them as development evidence
(`crit eval run --adapter A --only quality`, no server needed), which is reported and never a gate
result ([Adapter](ADAPTER.md)).

### Setting up the server

| Setting | What crit-eval needs | Otherwise |
| --- | --- | --- |
| Prompt cache | Off: vLLM `--no-enable-prefix-caching`, SGLang `--disable-radix-cache`, llama-server `--no-cache-prompt --cache-ram 0` | The run stops before anything is timed |
| Chat template | The model's own (or the data's `--chat-template`), thinking off, no default system prompt | With quality measured, the run stops at its first request; a speed-only run measures the prompts as the server renders them |
| Context | At least `--context` tokens for one request | Long prompts fail |
| Tools | Requests with `tools` are accepted: vLLM `--enable-auto-tool-choice --tool-call-parser` and the model's parser (`hermes` for Qwen3) | The run stops at its first tool-call prompt, after the first speed cases |
| Usage | Streamed with `stream_options.include_usage` | The run stops |
| Model name | One model listed by `/v1/models`, or `--served-model` | The run stops |

A server that reuses prompts need not say so in its usage, so crit-eval checks before it times anything (protocol
`speed.prompt_reuse`): it sends prompts of about 8,192 tokens that no server can have seen, each twice in a row. When the
repeats come back much sooner than the new prompts, the server did not prefill them and the run stops. The times are
recorded in the result as `prompt_reuse`, with `status` `none`, or `unclear` where new prompts come back within 20 ms,
too fast to tell. A server whose card declares `chat-prompt-cache-v1`, or whose `engine_facts` say `prompt_cache: false`,
is not asked.

A failure of the server ends the command with one message that says what to change. The result file keeps what was
measured until then, marked `aborted`.

A stock vLLM, SGLang or llama-server has no scoring call. It is measured for speed alone, as a baseline for your own
engine: `status` starts with `SPEED ONLY`, the quality gate is unmeasured and `compare` marks the result. Compare such a
speed only with an engine of the same checkpoint, since nothing judged what the server's arithmetic costs in quality.

### The scoring call

Quality compares your engine's own probabilities for fixed texts with the checkpoint's. An engine you can change gets it
by answering one more request, `POST /v1/crit/score`, with the paths it serves replies with:

```json
{"model": "my-engine", "prompt_ids": [9707, 11, 1879], "continuation_ids": [0, 2585], "top_logprobs": 16, "prompt_rows": true}
```

```json
{"prompt": [[11, -0.41, [[11, -0.41], [0, -1.73]]], [1879, -0.9, [[1879, -0.9], [1052, -2.2]]]],
 "continuation": [[0, -0.2, [[0, -0.2], [13, -2.6]]], [2585, -1.4, [[2585, -1.4], [358, -1.6]]]]}
```

(`top_logprobs` 2 shown for brevity; a row holds exactly as many alternatives as were asked.)

- A row is `[token, log-probability, alternatives]`: the natural-log probability of the text's token from the raw logits,
  before temperature and penalties, then the most probable tokens, best first.
- `prompt` has one row for every prompt token but the first, from one prefill of the prompt as your engine prefills a
  request. With `prompt_rows: false` it is empty.
- `continuation` has one row per continuation token. The first comes from the prefill's last position, the rest from
  your engine's decode steps, each fed the text's own token instead of the one the engine would choose. Scoring the
  whole text in one prefill instead would leave the decode unmeasured, and the honesty check would find it.
- No prompt cache serves a scored prompt.
- crit-eval also sends `"format": "packed"`, a smaller encoding
  ([Serving](https://github.com/crit-labs/crit/blob/main/docs/SERVING.md#fixed-text-scores)). Ignore it and answer as above.
- Any status but 404, 405 or 501 for an empty body tells crit-eval the call is there. A server whose model card lists
  `capabilities` has to list `chat-score-v1` among them.

[examples/score_call.py](../crit_eval/examples/score_call.py) computes the answer from two functions of your engine,
prefill and decode. Behind FastAPI, for example:

```python
from crit_eval.examples.score_call import score

@app.post("/v1/crit/score")
def crit_score(request: dict):
    if "prompt_ids" not in request:
        raise HTTPException(400, "prompt_ids is missing")
    return score(request, engine.prefill, engine.decode)
```

The honesty check needs two more things of the chat endpoint: `logprobs` with 16 `top_logprobs`, each token with its
`bytes`, unstreamed and streamed, and prompts rendered to exactly the token count the data's chat template gives. Then
`crit eval precheck` tells in minutes whether scores and replies agree, before a whole run.

## Stages

A run without a profile measures in stages (protocol `stages`), each a prefix of the next, within a wall-clock
budget of 45 minutes, loads included (`--budget-minutes`). A slow first candidate gets the telemetry that says what
to fix next in minutes; a fast one gets the full telemetry; only the candidate that will ship pays for its
required context.

| Stage | Adds | What it gives |
|---|---|---|
| 1 | each speed case once; the held-out prompts; the sampled suite at one seed, after a warmup that serves the sampling check; quality on every set up to 2,048 tokens with the honesty check; the request history on the shortest speed case | the sampled decode, which is the decode score, and the sampling gate; prefill and time to first token with its floor (`speed.ttft_floor_ms`, the shortest prompt's); the held-out decode, every later Eval's generality baseline, and the generality gate against a baseline; the quality gate; the history gate; the memory the required context needs at the engine's `kv_bytes_per_token` against what the load left free (`context.fit`; unmeasured without that count); decode projected to the required context from every context measured (`context.creep`) |
| 2 | the speed cases under 8,192 prompt tokens once more, compared with their stage 1 request (a second and third time when they disagree); the follow-up turns; the longer quality sets and any stage 1 had no room for; the long-context curve's first point (32,768 tokens) and retrieval below it | the repetitions' spread; prompt-cache KPIs; long-text quality and the honesty check's long reply; long-context time to first token, decode and retrieval |
| 3 | the speculative match on the two shortest cases; the follow-up turns again | the speculative match; the prompt-cache gate |

Stage 1 runs on every engine, but not blindly: after its first speed case it prices each further case and quality set
at the rates measured so far, and leaves out one that would pass the budget (`over_budget`; a speed case left out
makes coverage unmeasured, not failed). An engine that stops answering (a request past its deadline) ends the run as
`aborted` with what it measured until then.

After stage 1 the run prices the next stages' requests at the rates the engine measured
([estimate](../crit_eval/run/estimate.py)) and goes on to the highest that fits what is left of the budget; a part
that would still pass it is skipped and named in `stages.skipped`. `--stage 1|2|3` caps how far a run goes.

After the request history's closing request a run measures the [concurrency](MEASUREMENTS.md#concurrency) part on a
server that runs several requests at once, each level while it fits what is left of the budget (priced from the
level before it); it changes no stage's choice.

No stage serves the required context itself or opens a second engine. The curve stops at its first point,
retrieval at the points below it, and the capacity and lower-context gates are unmeasured. `--certify`, for the
candidate that will ship, runs stage 3 whatever the budget, one request at the requirement (the curve's last point,
retrieval on its reply), which the capacity gate needs, and after the engine closes the speed cases once on an
engine opened at the lower context, which the lower-context gate needs. An engine that serves the requirement serves
every context below it, so the curve's middle points are not measured.

`--stage full` runs every part at the protocol's warmups and repetitions; `--warmups` and
`--repetitions` apply to it alone. A profile (`--profile hub`) fixes its own parts and has no stages.

### Pre-check

`crit eval precheck --adapter A|--url U --model M --data D --context N [--quality-mode preserve] [--exactness relaxed]` asks, in
minutes, the gates a candidate most often fails a whole round on, each once: the honesty check on the short honesty
texts and on one long reply at the curve's first point (scored after the prompt the server rendered), the request
history around those requests (its forks judged in the exactness setting `relaxed`), the device memory left after the
load, with an adapter or a package the speed cases on an engine opened again at the lower context against the required
one (three samples each) and every quality text against the reference by the run's drift budget, which a staged round
does for the long texts only from stage 2 on. `--no-drift` leaves the last out and `--no-lower` the lower context. It prints what failed, exits 4 when something did, and writes
the items with `--out`. Its verdicts are hints under the protocol's rules, never a gate; `crit run ... serve --check
--data D` runs it on a crit candidate.

## Journal and resume

A run journals its round beside its result: `--out R.json` writes `R.journal.jsonl`
([journal.py](../crit_eval/run/journal.py)), one line per engine it opens, part it starts and request it serves
(the method, a digest of its inputs, the tokens each streamed chunk delivered with its offset, the seconds and the
result), each synced to disk the moment it completes, and a last line with how the round ended. A round that stops
before its result (interrupted, crashed, a disturbed device, a hung engine, a failure) writes what it measured to
`R.json`, marked `aborted` with its reason, and loses none of what its journal holds: a killed process leaves every
line it completed.

`--resume R.journal.jsonl` goes on from there in a new round (`--out` another result). It runs the suite from its
first part, and while its requests are the journal's, in the same order with the same inputs, the journal answers
them: their tokens are delivered again and the round's clock gives back the readings the earlier round took, in the
order it took them, so every sample, gate, stage decision and budget check is made again from the same measurements,
to the bit, and the budget counts the journal's seconds. An
engine whose requests the journal holds is never loaded; one with requests left loads at its first live request
(it must answer `info()` with the same name, max context and speculation), and its request deadline learns the
journal's requests first. From the first request the journal does not hold, the round measures live; when the round
takes another path than the journal's (a request with other inputs), the rest is live and the result says where
(`journal.diverged`). A round that stopped on a disturbed device answers only up to the start of the part it stopped
in, so the disturbed case is measured again, and one a request's error ended serves that request again. Host load (`host_other_cpu_cores`) and energy (`energy`) are unmeasured
over requests the journal answered.

The journal answers only a round of the same identity: protocol and crit-eval version, model and suite, adapter
bytes or server, configuration, parts, warmups and repetitions, stages and budget, required context, quality and
exactness terms, and the caller's own (crit's run, candidate and package); `--resume` refuses another round's
journal and names what differs. The resumed round's journal holds every line it answered (marked `replayed`), so it
can be resumed in turn. The result records the journal (`journal`: its file, what it resumed and how that ended,
requests answered and live, `diverged`). The request history and the follow-up comparison read a resumed round's
first requests from the journal and its last from the engine loaded after it, so they also compare two loads of the
same engine. `crit eval journal R.journal.jsonl` says how far a round got; `--no-journal` writes none.

### Carried scores

A staged round that does not certify can take the fixed texts' scores from the journal of an earlier round
([carry.py](../crit_eval/run/carry.py)). They follow from the engine's arithmetic alone; everything else (every speed, the
memory, the request history, the long context, the honesty check's replies and rescores) is measured in every round.
`crit_eval.run.runner.run` takes `scores_key`, which names everything the engine's scores depend on, and `carry`, the
earlier journal; `crit run eval` gives both, and `crit eval run` carries nothing. A score is carried only where

- the earlier round completed, and its journal names the same `scores_key`, crit-eval code (every file of it), model
  identity, context and adapter configuration;
- the text's request is the same: its tokens and the alternatives asked;
- this round's engine, asked for the first such text, scores it as the earlier round did, bit for bit.

Otherwise every text is scored, and the log says why. Carried scores are judged again by the round's own reference, mode and
budget. The result lists each one with the round that measured it (`quality.carried`: the journal, its SHA-256, when, and
the caller's identity), the journal marks its line `carried`, and the summary says `CARRIED:`. A certified round, a full
one (`--stage full`) and a profile carry nothing.

## Protocol versions

Every prepared data directory and result records the protocol it ran under, `protocol` in
[protocol.json](../crit_eval/protocol.json), versioned as crit-eval is. **Scores compare within one series:** one
minor version before 1.0 (0.10.x), one major version from 1.0 on. `compare` warns when results come from different
series, and a baseline compares only with results of its prepared data, suite and series.

| Protocol | crit-eval releases | What it brought |
| --- | --- | --- |
| `crit-eval-v0.10.7` | 0.10.7 | A long speed case is [fitted](MEASUREMENTS.md#speed) to a model whose chat template or tokenizer kept it out; no other model's score moves |
| `crit-eval-v0.10.6` | 0.10.6 | A server that [reuses prompts without reporting it](#setting-up-the-server) is refused. The [generality gate](MEASUREMENTS.md#held-out-prompts-and-generality) measures the baseline again beside the candidate; a result from before it keeps its verdict, named as the old rule's. No score moves |
| `crit-eval-v0.10.5` | 0.10.5 | Models that write [canvases](MEASUREMENTS.md#canvas-models) are measured; no other model's score moves |
| `crit-eval-v0.10.3` | 0.10.3, 0.10.4 | A run that names no exactness setting judges in `relaxed` instead of `strict`; results of one setting compare across the series |
| `crit-eval-v0.10.2` | 0.10.2 | The concurrency part's [open loop](MEASUREMENTS.md#open-loop) and the [image cases](MEASUREMENTS.md#images), reported and never judged |
| `crit-eval-v0.10.0` | 0.10.0, 0.10.1 | New series: [exactness](MEASUREMENTS.md#exactness-setting) is a setting of its own and judges the forks and the honesty check, which the quality mode `speed` judged before |
| `crit-eval-v0.9.1` | 0.9.1 | An engine that computes on the host is measured on a [quiet host](MEASUREMENTS.md#host-quiet) |
| `crit-eval-v0.9.0` | 0.9.0 | New series: [every request built from its case's one definition](MEASUREMENTS.md#one-request-per-case), so the concurrency part asks each prompt at its case's own length |
| `crit-eval-v0.8.2` | 0.8.2 | The quality mode `speed` judges a checkpoint's quantized activations by their measured allowance |
| `crit-eval-v0.8.1` | 0.8.1 | New series: decode speed is sampled decode alone; retrieval lets a reasoning model think first |
| `crit-eval-v0.7.1` | 0.7.1 to 0.7.3 | Honesty judged by the engine's stated levels; steady state in staged runs |
| `crit-eval-v0.7.0` | 0.7.0 | New series: the sampled suite runs in stage 1; a held-out prompt is judged against its own noise; keys equal to values are cached once |
| `crit-eval-v0.6.0` | 0.6.0, 0.6.1 | New series: the quality modes `preserve` and `speed`; concurrency is a gate |
| `crit-eval-v0.5.0` | 0.5.0 to 0.5.3 | New series: one repetition a case at steady state, drawn prompt lengths, near-tie forks |

Older ones are in the [changelog](../CHANGELOG.md). The ids before crit-eval's own releases (`crit-eval-v4` to
`crit-eval-v8`) are a series each.

- **Versions come with releases.** Between releases every change to the protocol or the suite stays under the id of
  the coming release, and a test pins every released version to its protocol and suite, so a released protocol cannot
  change.
- **What starts a series:** a change that can move a score, which the changelog lists as one: the speed, held-out,
  quality or long-context cases and their prompts, output lengths, warmups and repetitions, the aggregation, the
  quality thresholds or scoring rules, and any harness change that measures differently.
- **Data carries over within a series** as long as it froze the suite crit-eval ships; otherwise `run` and `ab` ask to
  prepare it again. Reference scores carry over further: their identity is the model, the texts and the reference
  version, not the protocol.

## Results and status

`--only speed`, `--only quality` and repeated `--only` options help during development;
the speculative match needs speed output (`--only speed --only speculative_match`); `--only history` repeats its
two requests around whatever else runs. `--warmups` and
`--repetitions` override the protocol defaults; report them when comparing. Read coverage
with each score:

- `speed.complete` records whether every case ran; a partial decode score is not the full one.
- `context` records the required context and its source (`given` or `computed`), `max_context`,
  the curve and the lower-context comparison.
- Quality covers the sets whose texts fit the engine's context (`quality.skipped` names the
  others), each judged on its prompt positions (`SET/prompt`, from the prefill, by KLD; their
  perplexity ratio is reported) and its served positions (`SET/served`), with `quality.buckets` by position and `quality.honesty`; it
  is unmeasured until `crit eval
  reference` has stored the reference scores in the data directory.
- The speculative match covers measured speed cases and is a gate only with `--speculative-match required`. A drop
  in plain-greedy equality against `--baseline` (status notes it) and any difference between
  repeated identical requests are bugs until a root cause is shown ([AGENTS.md](https://github.com/crit-labs/crit/blob/main/AGENTS.md)),
  except, in the exactness setting `relaxed`, a difference that parts at a near-tie ([forks](MEASUREMENTS.md#forks-in-the-relaxed-setting)).
  `requirements` records the drift budget, the quality mode, the exactness setting and the speculative match used;
  results of different settings do not compare.
- A result names what it measured and with what: `crit_eval_version`, `model` (its name, the Hugging
  Face repository and revision when the path shows them, format, architectures and quantization;
  `model_sha256` is its identity) and `reference` (the reference version, transformers, torch and
  device that computed the quality scores, and the `package` they were fetched from, null when they
  were computed on this machine).
- `host` records the machine: OS (and WSL), CPU model and cores, physical RAM (the VM's under WSL)
  and each GPU's VRAM, driver and PCIe link. `pcie.gen_current` is sampled idle, when GPUs lower
  their link; `gen_max` is what the GPU and slot allow together, `gen_gpu_max` and `gen_host_max`
  each side's own. Unreadable values are null. Compare engines that move weights over PCIe or
  compute on the CPU only on matching hosts. Paths in results (`adapter`, with `adapter_sha256`,
  `native_libraries`, the probe's and kernel profile's nvcc) name no user: relative to the
  checkout, `~/...` in the home directory, the file name in another user directory, else absolute.
- Physical RAM/VRAM use, cancellation and lifecycle need separate engine measurements.

A round stops early when a speed case's measured decode speeds spread by more than the protocol's
`disturbed_spread` (25%; quiet engines stay near 10% at most) twice: something else was using the device. The
first time, the case is measured once more, warmups included, and records the first try's disturbance as
`measured_again` (an engine opened again in the same host can settle and then move again while its file-backed pages
come back).
The spread is taken over the repetitions measured once the case reached steady state: requests whose speed still
moves away from the one before them stand as further warmups, until four have decoded 1,024 tokens, at most 16;
in a staged run a first repetition that agreed only with stage 1's request is provisional
(protocol `speed.steady_state`,
[measurements](MEASUREMENTS.md)), and the case records them and the drift as `steady_state`. Repetitions that decoded different replies are
compared only with repetitions of the same reply (`speed.output_varies`). The result keeps what was measured, with `aborted` and no status, and `run` exits with code 3.
Measure again when the device is quiet; `--keep-disturbed` finishes the round anyway. Requests
shorter than 100 ms are not judged, since timer jitter dominates them. Each speed case records
`host_other_cpu_cores`, the CPU cores other processes kept busy while it ran (host busy time minus
crit-eval's own process); the disturbed message and a failed `lower_context` gate name it, since engines
that compute on the host slow down with other programs. For such an engine a case measured with more than one core
held by others waits for a quiet host and is measured once more, and the `host_quiet` gate fails a case still
contended then ([host quiet](MEASUREMENTS.md#host-quiet)). Each speed case also records `energy`, the GPU's joules per
prompt and per output token and its average and peak watts, and the result's `energy` how they were read and the
device's idle draw before the suite ([speed](MEASUREMENTS.md#speed); reported, not judged).

`crit eval status result.json` (also printed by `run`, stored as `status`) reports the gates,
goals, each KPI against its limit, the gaps and missing inputs, with no verdict or ranking.
`--baseline earlier.json` adds each KPI's change; `--json` prints the structure. A result of
another protocol series is refused: its status is the one stored in it when it was measured.
`status.stop_record_headroom` holds each goal's start, reached score and limit in the form
[`crit run ... stop`](https://github.com/crit-labs/crit/blob/main/docs/RUN_RECORDS.md#stop) takes. The **end-to-end score** (output tokens over
whole requests) mixes KPIs by the suite's case mix: a fact, not a weighting.

Absolute scores drift a few percent over a day. Compare candidates with `crit eval ab`, which
runs both engines (two adapters, or one with two configurations) in one session in alternating
order (A B, then B A) and reports the paired ratio per round, its median and spread; an adapter's host-side
weights stay loaded between the rounds ([adapter](ADAPTER.md)). Compare
only results with the same data, device file and crit-eval revision. `compare` warns when
model or suite identities differ but does not enforce matching hardware, and the
model identity does not hash every weight byte, so keep the exact identity in the run records.

A successful exit does not mean quality or exactness passed: inspect the fields. Follow
[Building engines](https://github.com/crit-labs/crit/blob/main/docs/BUILDING_ENGINES.md#run-the-common-eval-suite) and
[crit-eval evidence](https://github.com/crit-labs/crit/blob/main/docs/RUN_RECORDS.md#eval-evidence) to retain results.

## Kernel workbench

A kernel an engine writes or adapts lives in a workbench folder that `crit kernels new` scaffolds in crit (kernel.json,
kernel.py, this package's `workbench/harness.py`, src/). crit-eval measures it, running the folder's harness in the
engine's own Python (`--python`):

```sh
crit eval workbench check FOLDER [--python PY] [--shape INDEX]
crit eval workbench bench FOLDER [--python PY] [--shape INDEX] [--iters N] [--device DEVICE_JSON] [--out FILE]
crit eval workbench profile FOLDER [--python PY] [--ncu NCU]
```

- **check** compares `candidate()` with `reference()` (FP64) on every shape and column count of kernel.json: the
  largest error relative to the reference's largest value within the tolerance, the same bits on two more calls
  (atomics, races and reads past a buffer fail it), and with `column_invariant` each column computed alone equal bit
  for bit to the same column in the multi-column call, the property greedy speculation needs. A kernel declared
  `"repeatable": false` in kernel.json (atomics, or a split the workload chooses, for an engine in the exactness
  setting `relaxed`, where near-tie output differences pass) has its repeats judged against the reference within the
  tolerance instead of bit for bit (`repeat_relative_error`). Result: FOLDER/check.json;
  the command fails when any row does.
- **bench** times `candidate()` and `yardstick()` with CUDA events after a quarter second of warm-up, cycling through
  enough input copies to exceed three times the L2 so weights come from memory, and reports the floor of each call
  (its bytes at the probe's bandwidth or its FLOPs at the probe's rate for kernel.json's `rate`), GB/s and TFLOPS for
  both, and their geometric-mean ratio. Result: FOLDER/bench.json with the sources' SHA-256 and the toolchain, the
  evidence a plan's `yardstick` cites.
- **profile** reads every compiled kernel's registers, stack, shared memory and spill bytes (`cuobjdump -res-usage`)
  and, with `--ncu`, Nsight Compute's SpeedOfLight, Occupancy and WarpStateStats sections over one call per column
  count (FOLDER/profile-ncu.txt; needs the GPU's performance counters).

## Kernel profile

`crit eval kernels` shows which kernels spend the GPU time. It runs the speed cases in a child
process with a CUPTI injection library, recording every kernel (CUDA-graph nodes included) without
engine changes. Each case first warms up on a prompt of its length (its own prompt rotated by half), then
prefills a fresh prompt as a request of one output token: its own prompt with the first token changed to
one no earlier request began with, so no prompt cache serves any of it (cases share prefixes such as tool
definitions), then runs the whole request, whose kernels from the first delivered token on are its decode. A
one-token request runs no verify round, so a speculative engine's verify and draft kernels are not
counted as prefill. Each case's prefill also reports its time to first token and the GPU's busy time
in it. The driver takes its phase marks on the tracer's own clock (CUPTI's), since the host's clock drifts
against it by tens of milliseconds over a trace under WSL, enough to put one request's kernels into the
next one's phase. It needs Linux (WSL works) and a CUDA toolkit with CUPTI; `--case` limits the cases. Per phase (prefill, decode) it reports wall, kernel and GPU
idle time, then kernels ranked by total time with calls, average duration and launch width,
flagging launches with fewer blocks than SMs, plus each case's heaviest kernels. The decode also reports its
launches a round (`per_round`, per case and over the cases; a round is a target pass after prefill, from the
`rounds` `generate()` returns: a decode step, or a speculative round with its draft steps): all of them, the
framework's own operations among them (torch's element-wise, copy, reduction and indexing kernels, `at::native::`,
which an engine launches where it computes a step as a chain of tensor operations rather than in a kernel of its
own) and each term's. A kernel in a captured graph costs about a microsecond however little it does, so at a few
hundred tokens a second the count is a cost of its own, and a number to watch between two builds of an engine. The printed line (an illustration, not a measurement):

```text
decode: 5210.4 ms wall over 6 cases, 4873.0 ms in 1375430 kernel launches, GPU idle 337.4 ms (6%)
  2,807 launches a round over 490 rounds, 1,094 of them the framework's own operations (element-wise, copies, indexing); by term: other 1,812, matmul 817, attention 96, recurrent 61, draft 21
```

When `info()` declares `kernel_work`, matching kernels also show achieved
TFLOPS and GB/s against the `--device` ceilings:

```python
"kernel_work": [
    # FLOPs per prompt token summed over all calls of the kernel (prefill), and the matching format.
    {"match": "gemm_fp4", "flops_per_token": 2 * 56 * 3 * 5120 * 17408, "format": "nvfp4"},
    # Bytes one call reads and writes (weights, KV, state): memory-bound decode kernels.
    {"match": "gemv", "bytes_per_call": 89_128_960},
    # The prefill-floor term a kernel's time joins (matmul, attention, recurrent, other, draft) and a matmul's
    # stored weight format.
    {"match": "a16_kernel", "term": "matmul", "format": "nvfp4"},
    {"match": "fp8_kv::", "term": "attention"},
]
```

`match` is a substring of the demangled name; for the work estimates, the first matching rule with
`flops_per_token` or `bytes_per_call` applies, and for the terms the first with a `term`. Kernels no
rule classes are classed by name (`gemm`, `gemv`, `matmul`, weight-only schemes such as `w4a16` and
`marlin`, and crit's `stored_tile` projections as matmul, of the format the name gives (`fp4`, `e2m1`:
nvfp4; `fp8`, `e4m3`: fp8) or else of unknown format; `attn`, `flash`, `fmha` and KV kernels as
attention; `delta`, `scan`, `ssm`, `mamba` and convolutions as recurrent; `draft` and `mtp` as draft
work; anything else as other), and the report says how many milliseconds names classed and lists each
case's largest prefill kernels classed other by name, the ones a rule should class. `--work JSON` (text or a file) puts rules ahead of the adapter's own, to class an
engine's kernels without changing it. Each case's prefill reports its GPU time per term, and `crit eval
status RESULT --kernels kernels.json` joins it to the prefill floor: per traced case, each term's
measured milliseconds against its floor (each stored format's matmul at its best rate, and at the
engine's declared `prompt_activations`; attention; the recurrence; other kernels, draft work and the
host's share of the first token against zero), with a prefill gap per term (each term at its floor, all
else as traced) after the prefill's own. Each matmul row shows the TFLOPS it achieved, and one slower
than the rate of the engine's own prompt activations gets a second gap at that rate: the part of its gap
the arithmetic it already uses leaves open. A matmul faster than its floor is flagged as kernels classed
under other terms. The gaps per term need every case the prefill score takes in the trace, and status
names the ones it lacks. The trace may run at a lower `--context` than the result.
Times are
exclusive: a kernel that starts before the previous one ends (programmatic dependent launch,
another stream) is charged only from that end, so a kernel waiting on its predecessor is not
charged the wait and the kernel total never exceeds wall time; `span_ms` keeps raw durations.
After each candidate, compare the heaviest kernels
with their floors and search [Kernels](https://github.com/crit-labs/crit/blob/main/kernels/README.md) before writing a replacement.
