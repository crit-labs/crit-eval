# Changelog

All notable changes to crit-eval are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
with versions following [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.10.7] - 2027-01-01

### Overview

crit-eval 0.10.7 asks every model all six speed cases. Where a model's chat template or tokenizer kept `agent-long` out, the
case is now fitted to it, so its scores cover every case and do not compare with its earlier partial ones. No other model's
scores move. The protocol is crit-eval-v0.10.7, in the 0.10 series.

Limits are right for drafters that fill a block in one pass: they were charged a pass a draft, and an engine could measure
above its limit. A round that does not certify can carry the fixed texts' scores of an earlier round of the same engine, and
the reference of a large checkpoint goes on where it was stopped. crit-eval 0.10.7 ships with crit 0.37.0 and needs
crit-core and crit-models 0.37.0 or later.

### Added

- Every model is asked `agent-long`. Where a chat template renders its conversation past 14,336 tokens (Inkling-2-Mini:
  15,909), the last file reads the request does not name are left out; where a tokenizer writes its text in too few tokens
  (NemoChonk, GLM-5.3-Flash), the document goes on with the suite's long document. The result says so (`speed_fitted`,
  protocol `speed.fitted_cases`). The case left out of such a model's scores until now is in them, so a new result does not
  compare with an earlier partial one. Models the case fitted keep their prompts and scores; their data stays valid.
- A staged round that does not certify can carry the fixed texts' scores of an earlier round of the same engine
  ([carried scores](docs/README.md#carried-scores)): `crit run eval` names the engine and the round. The result says which
  scores it carried and from where. No measurement and no score changes.
- `pair` among the prompt activations an engine may declare: each activation row as the sum of two in the stored format,
  priced at half that format's rate. No measurement and no score changes.

### Fixed

- The decode limits count a block drafter's passes, not its drafts. A drafter that fills a block of 15 in one pass was
  charged 15 passes a round, so an engine could measure above its limit (325 tok/s against 284). The engine says how many
  drafts a pass yields (`drafts_per_pass`, 1 where it does not). This covers the speed of light, the best widths, the gaps,
  long contexts and the concurrency goal. No measurement and no score changes.
- The quality line prints each worst figure with the limit of the set it is over, and names the p99's set. It printed the
  quality mode's limit (4.0) where the set was judged by its own (6.2, with the checkpoint's allowance).
- An engine that gives a text's token no probability (a head over a part of the vocabulary) is scored and fails its budget.
  Its perplexity overflowed (`OverflowError: math range error`) and ended the run.
- `crit eval reference` scores a model whose own code holds its experts as buffers in their stored codes (NemoChonk): the
  whole model's experts went to the device at once and the reference stopped, and building it took their size in host
  memory (52 GB, now 6.5 GB at the peak).
- The 16-bit baseline keeps in FP32 the modules the model class keeps there (a router beside 16-bit experts), as
  transformers loads them. It held them in 16 bits too, which is not how the model runs in 16 bits. Reported, not judged:
  no score or gate moves.
- The check for unreported prompt reuse no longer refuses a server that answers new prompts within 20 ms. There a few
  milliseconds of scatter look like a cache, so the result says `unclear`, as the protocol does; a repeat 10 ms sooner
  stopped the run.
- Retrieval gives a model that always thinks its 128 reasoning tokens in process too, as it did behind a server: an
  engine opened from its package had 64 tokens for thinking and answer together at the 4,096-token point. Needs the
  crit-core that ends reasoning at a budget in Eval's adapter; with an older one the requests stay as they were.
- `crit eval reference` keeps what it scored when it is stopped. A checkpoint of more than 32 GiB is scored in four parts,
  each stored when it is done, and the next run goes on after the last one. The scores are the same bits.
- A warm start is held to the budget its engine gives it (crit-core's `load.start.budget_seconds`, longer for a start that
  reads tens of GiB), not to 30 seconds whatever it has to read. The start is still reported and never judged.

## [0.10.6] - 2026-12-29

### Overview

crit-eval 0.10.6 judges a slowdown on unseen prompts fairly. The generality gate now loads the baseline and the candidate
by turns and fails only a slowdown beyond both the tolerance and the noise between rounds. The old rule failed an engine
against itself 47 % of the time; the new one does about 3 % of the time, and catches a 20 % slowdown on one prompt 85 %
of the time instead of 22 %. A certified Eval takes about 9 minutes longer for it, and needs the baseline's package.

Servers that crit did not build are measured more honestly. One that reuses earlier prompts without saying so is refused
before anything is timed, since its prompt speed would have been its cache's, and one without the scoring call is
measured for speed alone and marked so, where the run used to crash. Eval times with a clock the system does not steer:
under WSL2 the steered one ran 3 to 6 % fast for hours, and every speed read low by as much. The reference is scored in
a process of its own, so Eval holds no device memory beside the engine it measures.

The protocol is crit-eval-v0.10.6, in the 0.10 series: no score moves. crit-eval 0.10.6 ships with crit 0.36.0 and needs
crit-core and crit-models 0.36.0 or later.

### Added

- Tool calls written as a name and `<arg_key>`/`<arg_value>` pairs (GLM, Hy4.1-flash) are counted. A
  template that shows them as `<tool_call>{function-name}<arg_key>` was taken for JSON. Reported, not judged.
- The reference scores Hy4.1-flash from its GGUF (`hy_v4_flash`), with the release's `config.json` beside it. gguf-py need
  not know an architecture whose rules name every tensor themselves.
- Before it times a server, Eval checks whether the server reuses earlier prompts without reporting it, as vLLM does by
  default, and stops if so: the prompt speed would have been the cache's. The result records the check
  (`prompt_reuse`). The protocol is `crit-eval-v0.10.6`, in the 0.10 series: no score moves.
- A guide to [setting up a server](docs/README.md#setting-up-the-server) and to adding
  [the scoring call](docs/README.md#the-scoring-call) to an engine of your own, with an example
  (`crit_eval/examples/score_call.py`).
- `crit eval run --baseline-package DIR`: the baseline engine's package, which the generality gate measures. The new part
  `generality` runs it, alone with `--only generality`.

### Changed

- The generality gate measures the candidate and the baseline by turns, twelve rounds of loads over 24 prompt lengths, and
  fails a slowdown only where it is beyond the tolerance (5% overall, 10% on one prompt, as before) and beyond the noise
  between rounds. It compared one 64-token reply a prompt with the baseline's stored one, and failed an engine against
  itself 47% of the time; now about 3% (simulated from recorded runs of one Qwen3.8-27B engine). A 20% slowdown on one
  prompt is caught 85% of the time instead of 22%. A certified Eval takes about 9 minutes longer. Without the baseline's
  package the gate is unmeasured and says why. Results from before keep their verdict, marked as the old rule's. The
  protocol stays `crit-eval-v0.10.6`, in the 0.10 series: the held-out decode score is measured as before, no score moves.
- `compare` lists a result's unmeasured gates also where another gate failed.
- A server without the scoring call is measured for speed alone, and its result says so: `status` starts with
  `SPEED ONLY`, `compare` marks it, and it may render prompts with its own chat template. With reference scores in the
  data, the run used to crash at its quality part, and so did `crit eval precheck`. A staged run keeps no time for
  quality texts it cannot score.
- A server's failure (a prompt cache left on, another chat template, no streamed usage, no answer) ends `crit eval run`
  and `crit eval precheck` with one message instead of a traceback.

### Fixed

- Prompts turn thinking off also where the chat template spells it as a `reasoning_effort` of `no_think` (Hy4.1-flash).
  Such a model thought through every reply, and the 4,096-token retrieval check cut it off before its answer. No other
  model's prompts change; data prepared for such a model has to be prepared again.
- Eval keeps right time where the system's clock does not. Under WSL2 the clock Linux steers by time synchronization ran
  3 to 6 % fast for hours, so every time read long and every speed low by that much. Eval, `crit eval probe` and the
  energy meter now read the unsteered clock (`crit_eval.run.clock`), and the result records both clocks' rates
  (`timing.clock`), against the host's clock too where a virtual machine shows it. `crit eval run` and `status` say so
  when one is off by more than 0.1 %. Results measured before under such a clock stay as they are.
- A run in quality mode speed judges a model served from a GGUF whose data holds no allowance. It looked for the folder's
  safetensors to ask whether the checkpoint declares quantized activations, and failed (`crit eval precheck` too).
- Tool calls are counted for templates that first name the tags on their own ("within <tool_call></tool_call> XML tags",
  Qwen3). Their format was not recognised, and the validity stood as unmeasured. Reported, not judged.
- `--resume` serves the request again whose error ended the round. It answered it with the recorded error, so the resumed
  round stopped at the same place, mended engine or not.
- Eval no longer holds device memory beside the engine it measures. `score_data` scores the reference, or finds its
  scores stored, in a process of its own: reading the card's name was enough to open a CUDA context in Eval's process,
  over 500 MiB on an RTX 5090 for the whole run, and an engine sized to fill the card could run out of memory.
- The reference scored a long text's later chunks as if each began the text where a looped model's forward returns no
  cache to resume: such a text now runs whole.

## [0.10.5] - 2026-12-25

### Overview

crit-eval 0.10.5 measures models that write canvases (DiffusionGemma, a block-diffusion model): the reference scores the
noised canvases the engine scores, speed and limits count denoising passes, and a reply is judged by whether its
canvases settled. The protocol is crit-eval-v0.10.5, in the 0.10 series: no other model's score, gate or stored record
moves. The limits of a mixture-of-experts checkpoint that stacks its experts in one parameter (Gemma 4) now count them,
so those models' limits fall, and the reference reads NVIDIA's NVFP4 releases of such models. The measurements page is a
sixth shorter. crit-eval 0.10.5 ships with crit 0.34.0 and needs crit-core and crit-models 0.34.0 or later.

### Added

- Models that write canvases (`canvas_length` in the config: DiffusionGemma, a block-diffusion model) are measured
  ([canvas models](docs/MEASUREMENTS.md#canvas-models), protocol `canvases`). The reference scores the noised canvases
  `crit_core.canvas` defines through transformers' own forward; a round is one denoising pass, and the decode and
  batched ceilings count the run's tokens per pass over the longer of the weights read and a canvas of arithmetic; the
  served replies' canvases must have settled by the checkpoint's own rule, in place of the honesty check; the sampling
  check does not apply. Needs crit-core and crit-models with canvases. The protocol is `crit-eval-v0.10.5`, in
  the 0.10 series: no other model's figure, gate or limit moves.

### Changed

- Docs: the README installs crit-eval from PyPI and lists `precheck`, `journal` and `workbench`; the guide's stages table
  is corrected and the protocol's history is a table; docs/MEASUREMENTS.md has a contents table and sections to link to.
- Docs: docs/MEASUREMENTS.md states today's protocol only; what a protocol version brought is in the table of
  docs/README.md and in this changelog. It is a sixth shorter, with tables for the figures, formats, modes and checks a
  reader looks up, and says that the memory tiers and the batched ceiling read the probe's host memory and CPU rates.

### Fixed

- The prefill, time-to-first-token and batched limits left out experts that a checkpoint stacks in one parameter without
  the `.weight` ending (`experts.gate_up_proj`, `experts.down_proj`: Gemma 4's mixture-of-experts checkpoints). They
  count as one matrix per expert, so those models' arithmetic rises and their limits fall.
- The reference reads a quantized Gemma 4 or DiffusionGemma mixture-of-experts checkpoint (NVIDIA's NVFP4 releases),
  which stores each expert's matrices apart where the models' own releases stack them. It stopped at the first layer.

## [0.10.4] - 2026-12-22

### Overview

crit-eval 0.10.4 keeps protocol crit-eval-v0.10.3: no score, gate or stored record moves. Eval now injects its own
chat template: to crit serve, every chat request carries the template prepare rendered its prompt with, so what Eval
measures no longer depends on the server's `--chat-template`. The prefill and time-to-first-token limits of a
mixture-of-experts model count the experts a token uses instead of every routed expert, so these limits rise (about
four times for a model that routes 8 of 256 experts), and `crit eval probe` times the block-scaled FP8 instruction
of an sm_120a GPU, which reads an RTX 5090 at 945 FP8 TFLOPS instead of 497: probe the device again. The reference
hands its device memory back after scoring, so crit run eval's engine host can load after it, and a model type the
installed transformers lacks is refused with the version that has it. crit-eval 0.10.4 ships with crit 0.33.0 and
needs crit-core and crit-models 0.32.0 or later.

### Changed

- Eval injects its own chat template: to a server that takes a request's own template (`chat-request-template-v1`,
  crit serve), every chat request carries `chat_template`, the template prepare rendered its prompt with (the
  model's own, crit's for its family, or prepare's `--chat-template`; `tool_use` for a prompt with tools where the
  model has one). What Eval measures and certifies no longer depends on the template the server renders other
  requests with, such as crit serve's `--chat-template`; another server must still render that template itself.
  The prompts are the ones the protocol already measures, so its id is unchanged.

### Fixed

- Scoring the reference (`score_data`) left the memory its passes had freed reserved by torch's caching allocator in
  the calling process. crit run eval, which scores a new data folder and then serves the engine from an engine host of
  its own, found 0.89 of 32 GiB free and failed its load. `score_data` now hands the device memory back when it ends,
  also when it refuses.
- The prefill and time-to-first-token limits of a mixture-of-experts model counted every routed expert of every layer
  for every token, as if a token used them all. They now count the experts a token uses (experts per token over
  experts), so these limits rise, and an engine's fraction of them falls, by up to the inverse of that share: a model
  that routes 8 of 256 experts read a limit about four times too low. Results keep their protocol: no measurement or
  gate moves, and a run recomputes the limit of data prepared before. The memory tiers keep the count over every stored
  matrix (`matmul_flops_stored`). A config that states no routing leaves the experts out, and `missing` says so.
- A model type the installed transformers has no modeling code for was refused without saying what to install: a
  Qwen4 MoE checkpoint (`qwen4_moe`) under transformers 5.20 failed with "no modeling code". The refusal now names the
  version that has it, `transformers >= 5.27` for `qwen4_moe`, or the release the checkpoint was saved with where that
  is newer than the installed one.
- `crit eval probe` read the FP8 and the FP4 times FP8 tensor cores of an sm_120a GPU at half their rate: it timed the
  plain instruction alone (`kind::f8f6f4`), and the block-scaled one with unit scales (`kind::mxf8f6f4`) computes the
  same sums faster. An RTX 5090 reads 945 TFLOPS for FP8 instead of 497, and 930 for FP4 times FP8 instead of 496, so
  the prefill limit of a model with FP8 or FP4 matrices rises. A device file from before this change reads as
  outdated: probe the device again.

## [0.10.3] - 2026-12-20

### Overview

crit-eval 0.10.3 releases protocol crit-eval-v0.10.3, in the 0.10 series. A run that names no exactness setting now
judges in `relaxed`, as crit Core's default setting is; `--exactness strict` keeps the former rules. Every result
records its setting, so results of one setting compare with crit-eval-v0.10.0 ones. The reference scores a model that
ships its own modeling code on an explicit opt-in (a NemoChonk checkpoint can now be certified), and scores
GLM-5.3-Flash, from safetensors or GGUF, on a 32 GB device. A speed case whose document is too short under a model's
tokenizer is recorded as unmeasurable instead of stopping prepare, and a long-context prompt is the server's own
render of its cut document. crit-eval's lint now holds crit's fail-fast rules, and a model that is there but cannot
be read stops a run with the reader's error. crit-eval 0.10.3 ships with crit 0.32.0 and needs crit-core and
crit-models 0.32.0 or later, whose default setting is relaxed as the protocol's is.

### Added

- The reference scores a model that ships its own modeling code, on an explicit opt-in: `--trust-remote-code` on
  `run` and `reference`, or `trust_remote_code = true` in settings.toml (crit run reads it too). A model type the
  installed transformers lacks was refused outright, so a checkpoint such as NemoChonk (modeling_nemochonk.py beside
  its weights) could never be certified. The code is read from the checkpoint's folder only (an `auto_map` naming
  another repository, or a missing module, is refused; nothing is downloaded); a causal LM without a base model runs
  with its head taken out, and a matrix the code holds in its stored codes loads as stored. Without the opt-in the
  refusal names the files and the setting.
- The reference scores GLM-5.3-Flash (`glm5-next`) on a 32 GB device, from safetensors or GGUF. GGUF derives its
  config and undoes its converter's layout; the indexer's pool scores run in blocks of query rows (transformers holds
  8.6 GiB of them for one 8,192-token chunk), Kimi delta attention's chunked recurrences run 512 tokens at a time from
  the state the piece before ends in (17 GB of intra-chunk decays otherwise), a chunked attention block caps its
  scores at 1 GiB by taking fewer rows, and the layer-streamed forward keeps the hidden state of a layer that returns
  more (the indexer's shared picks). Each computes what the whole tensor computes.

### Changed

- Lint: ruff now runs crit's fail-fast rules here too (pyproject.toml's `[tool.ruff.lint]`: Pyflakes, syntax errors,
  BLE001 blind `except Exception`, S110 try-except-pass, S112 try-except-continue), in a new `lint` job in CI with
  `tests/test_fail_fast.py`, which requires every kept broad catch to say why in its `# noqa: CODE - REASON`. The 13
  catches that stay (a probe's per-endpoint answer, a stream's teardown, a timing loop's recorded failure and the
  like) each carry their reason. No behaviour change, protocol unchanged.
- Fail fast: a model crit-eval cannot read raises with its cause (crit_core.model's ModelSourceError, a format's own
  error) where three readers turned it into an empty answer: the reference's 16-bit baseline dtype
  (`sixteen_bit_dtype`: no baseline, stored with the wrong reason "the checkpoint's config declares no 16-bit
  dtype"), a speed run's check whether the checkpoint declares quantized activations (`declares_activations`: "no
  allowance missing") and the result's `model` description (`model_description`: null). A path with no model at all
  (a run against a server whose checkpoint is not on this machine) still gives no description and no declared
  activations, as before: model_sha256 comes from the prepared data. Effect on results: none for a run that
  completes. A readable model gives the same values as before, and one that is there but unreadable now stops the run
  or the reference with the reader's error instead of producing a result or a stored baseline that misstates why a
  value is missing. The protocol is unchanged
  (crit-eval-v0.10.3): no score, limit, gate or stored record of a readable checkpoint can differ.
- Protocol `crit-eval-v0.10.3`: a run that names no exactness setting judges in `relaxed` (protocol
  `exactness.default`), as crit Core's `DEFAULT_EXACTNESS` now is, not `strict`. `crit eval run` and `precheck`
  without `--exactness` bound the honesty check and let output differences part at near-ties, and judge the
  speculative match by the run's choice (`reported` unless it names `required`); `--exactness strict` keeps the
  former rules. Every result records its setting, so results compare within one setting as before, and a result
  from before the setting reads as it did.

- The gate pre-check's lower-context item warms each speed case as the certified round does (protocol
  speed.steady_state: a request still moving away from the one before is one more warm-up, up to the protocol's
  bound) at both contexts, so an engine reopened in the same host is judged at the speed it settles to. A case
  slower while still climbing past those warm-ups is unverified, named as the reopened engine's warm-up and not the
  lower context's cost; a case slower once settled fails and says after how many warm-ups it settled
  (`settled_after`). With one warm-up a case, the pre-check flagged reopened engines that were only settling, and one
  build spent 45 minutes chasing such a hint.

- A speed case whose whole document under the model's tokenizer is too few tokens to fill the case's prompt is not
  measurable for that model (protocol `unmeasurable_cases`), as one whose conversation overflows already was: prepare
  lists it under speed_unmeasurable with the reason and prepares the rest of the suite, where it failed (GLM-5.3-Flash:
  agent-long's document is 1,978 tokens of the 2,580 it needs).

### Fixed

- A GGUF reference finds its decoder and head among the parameter names the GGUF presents (they are mapped to Hugging
  Face names when read): every GGUF reference stopped with an AttributeError.
- The reference applies the head's logit multiplier before the soft-cap (`output_multiplier`, `logit_scale`;
  `logits_scaling` divides) and names it in the reference identity: such a family was scored with the wrong
  distribution.
- A long-context case's prompt is the server's render of its cut document: where the cut's last token merges with the
  template's text after it (Glimmer's tokenizer writes ",\n" as one token), the document's window starts up to 8
  tokens later, the first whose render holds the case's prompt tokens, where prepare built a prompt no server renders.

## [0.10.2] - 2026-12-18

### Overview

crit-eval 0.10.2 releases protocol crit-eval-v0.10.2, in the 0.10 series: no score, gate, goal or stage choice
changes, and its results compare with crit-eval-v0.10.0 ones. Two parts are new, both reported and never judged. The
concurrency part ends with an open loop: requests sent at seeded Poisson arrival times at 0.5, 0.9 and 1.5 times the
capacity the levels measured, each load reporting its throughput, latency percentiles, requests in flight, whether
it overloaded the server and its fairness across requests. An engine that takes images (a served one whose model
card declares `chat-images-v1`) is sent three images Eval makes itself and reports what each adds to the prompt, its
first token and decode speed, and whether the reply follows the image. A result measured before has no
`concurrency.open_loop` and no `images`, which `status` and `compare` read as absent. crit-eval 0.10.2 ships with
crit 0.31.0.

### Added

- The concurrency part's open loop (`concurrency.open_loop`, protocol `concurrency.open_loop`; reported, never
  judged). The levels are closed loops, which cannot overload a server: each client waits for its reply. After the
  last level, requests are now sent at seeded Poisson arrival times, whatever the server is doing, at 0.5, 0.9 and
  1.5 times the capacity the levels measured (the best qualified aggregate over the requests' mean output tokens).
  Each load reports the requests and tokens completed a second, the first token, the gap between tokens and the time
  in the system at P50, P90, P95 and P99 (counted from each request's arrival time), the requests in flight and
  their growth, whether the load overloaded the server, and Jain's fairness index across the requests. A load is
  priced inside a staged run's budget as the levels are and is one journal line. Engines send it through a new
  adapter method beside `cohort`, `arrivals(prompts, max_new_tokens, offsets, sampling=None)`; a served engine has
  it, and an engine without it has the open loop unmeasured with the reason (docs/MEASUREMENTS.md, Open loop).
  A run takes longer by the three loads: about the time of two to three sampled runs of the capacity level.
- Image cases (`images`, protocol `images`, the new part `--only images`; reported, never judged). An engine that
  takes images, a served one whose model card declares `chat-images-v1`, is sent three images Eval makes itself
  (seeded flat cells as unfiltered 8-bit PNGs of 224 x 224, 896 x 320 and 1024 x 1024 pixels, no file shipped and no
  picture library needed) beside one text: each image, the same image again and another of its size, 32 greedy
  output tokens each, after the text alone. Per case the result holds the prompt tokens the image adds, the time
  to first token and decode speed with it, whether the same image repeats its reply and whether another image
  changes it (`reads_image` over the cases: an engine that accepts images and answers from the text alone has it
  false); a case the engine refuses is failed with the reason. They are the run's last requests, after the
  concurrency part, so no existing figure, gate or history check sees them, and an engine that takes no images is
  sent nothing: its result gains only `images: {status: unmeasured, reason}`. The adapter method is
  `generate_images(messages, max_new_tokens, on_tokens)`, one journal line a request; `status` prints one line.
  A run on an engine with images takes ten short requests longer, outside a staged run's budget estimate. Core's
  in-process adapter (`--package`) has no `generate_images` yet: measure such a package through `crit serve` and
  `--url` (docs/MEASUREMENTS.md, Images).

## [0.10.1] - 2026-12-14

### Overview

crit-eval 0.10.1 keeps protocol crit-eval-v0.10.0: no score moves, and its results compare with 0.10.0's. A result
now records the engine's start: how long the engine took to open and, where its telemetry carries crit Core's
account of it (crit 0.30.0's `load.start`), its phases, each plugin's import and factory, what it built and whether
it was cold. `status` prints it and marks a warm start past 30 s, and `compare` marks a start that grew. The start is
reported, not judged. crit-eval 0.10.1 ships with crit 0.30.0.

### Added

- The engine's start as a result (`start`, reported, not judged): how long the engine took to open (Eval's timing,
  or a served engine's load as it reports it) and, where its telemetry carries crit Core's account (`load.start`),
  its phases, each plugin's import and factory, what it built and whether it was cold. `status` prints it and marks a
  warm start past 30 s; `compare` puts each start beside the first result's and marks one 3 s and 20% slower, so a
  start that grows shows in the result that grew it (docs/MEASUREMENTS.md, Start).

## [0.10.0] - 2026-12-09

### Overview

crit-eval 0.10.0 releases protocol crit-eval-v0.10.0, which starts a new series: results do not compare with v0.9.x
ones. A run now judges in an exactness setting, crit Core's setting of the same name: `strict` (the default) or
`relaxed` (`crit eval run --exactness`), independent of the quality mode, which now sets only the drift budget and
the prefill limits. The near-tie forks and the honesty check's looser bound come with `relaxed`, no longer with
quality mode `speed`, so a speed-mode engine that relied on them passes as before with `--exactness relaxed`. An
engine whose facts state the levels its rows keep gets the `exactness` gate, and a strict run judges the speculative
match `required`. The speculative check is renamed `speculative_match` (`--speculative-match reported|required`;
the old `--exactness reported|required` is refused with a message naming the new flag). `crit eval kernels` reports a
decode's kernel launches a round. A server that refuses log-probabilities on one case (llama-server with tools and
streaming) no longer stops the run: the sampling check skips that case and lists it. crit 0.29.0 ships with
crit-eval 0.10.0, which needs crit-core and crit-models 0.29.0 or later.

### Added

- `crit eval kernels` reports a decode's kernel launches a round (`per_round` in each case's decode and in the
  decode phase, and a line of the printed report): all launches over the rounds `generate()` returns, the
  framework's own operations among them (torch's element-wise, copy, reduction and indexing kernels, by their
  `at::native::` namespace) and each prefill-floor term's. Each phase and case also keeps `framework_launches` and
  `term_launches`. An engine that reports no rounds gets the counts and nothing a round. Reported, not judged.
  Test: tests/test_eval_kernels.py (a decode of three rounds with framework kernels between its own).
- `crit eval run --exactness strict|relaxed` and `crit eval precheck --exactness`: the exactness setting a run
  judges in, crit Core's setting of the same name, `strict` by default and independent of the quality mode
  (protocol `exactness`, [measurements](docs/MEASUREMENTS.md#exactness-setting)). `strict` asks prompt rows that
  keep the bits of the same token decoded and decode rows that do not depend on the batch: the honesty check holds
  the two paths to 1e-3 nats and every output difference fails. `relaxed` asks repeatable rows: the honesty check
  bounds the paths (2 nats a token, 0.1 a reply's mean) and a difference that parts at a near-tie passes the
  repeatable, request_history, prompt_cache and concurrency gates (forks). A real fault fails in either. The
  result records it (`requirements.exactness`). An engine whose facts state the levels its rows keep gets the
  `exactness` gate, which fails a phase below the setting and names the phase, the level and the plugins, and in
  `strict` fails an engine whose facts name a plugin that states no level for a phase (`exactness.unstated`: crit
  Core labels it `relaxed`, since nothing proves those rows), naming the plugin and the phases.
  Test: tests/test_eval_exactness_setting.py.
- `strict` judges the speculative match `required` whatever `--speculative-match` says: a strict engine's verify rows
  have the bits of the same tokens decoded, so its speculative greedy output is its plain greedy output; `relaxed`
  keeps the run's choice (default `reported`). `fixed.judged_speculative_match` gives the mode, the result records it
  in `requirements.speculative_match`, and protocol `speculative_match.settings` states the rule.
  Tests: tests/test_eval_exactness_setting.py, tests/test_eval.py.

### Changed

- Protocol crit-eval-v0.10.0 starts a new series: the near-tie forks and the honesty check's bound come with the
  exactness setting `relaxed`, no longer with quality mode `speed`, and a run judges in `strict` unless it names
  `relaxed`. A speed-mode engine that relied on forks or the bound passes as before with `--exactness relaxed`.
  An engine that states its levels is still judged by them. `compare` and `--baseline` compare results of one
  setting only; a result from before the setting reads as `relaxed` in `speed` and `strict` in `preserve`, the
  rules it was judged by. The quality mode now sets only the drift budget and the prefill limits.
- The speculative check is named `speculative_match`: `crit eval run --speculative-match reported|required`
  (was `--exactness reported|required`), the part and its `--only` name, the gate, the result key, the
  requirements entry, the protocol section (`speculative_match`, `requests.overrides.speculative_match`) and
  `stages.speculative_match_cases`. `--exactness reported|required` is refused with a message naming the new
  flag. A result from before the rename is read the same way.
- crit-eval reads the exactness settings from crit Core (`crit_plugins.exactness.EXACTNESS_SETTINGS`,
  `DEFAULT_EXACTNESS`), which crit 0.29.0 ships first: crit-core and crit-models 0.29.0 or later.

### Fixed

- A server that refuses log-probabilities on one case no longer stops the run. llama-server answers a request that
  asks for log-probabilities with tools and streaming with a 400, which ended the whole run at the tool-call case's
  sampled warmup. The refusal is now the RuntimeError the warmup already falls back from, and the sampling check
  judges the other cases and lists the skipped one. Tests: tests/test_eval.py, tests/test_eval_server.py,
  tests/test_eval_requests.py.

## [0.9.1] - 2026-12-02

### Overview

crit-eval 0.9.1 releases protocol crit-eval-v0.9.1, in the 0.9 series: its results compare with v0.9.0 ones, and data
prepared under v0.9.0 stays valid. It adds one gate, `host_quiet`: an engine that computes on the host (a CPU expert
tier) is measured on a quiet host. A speed case measured while other processes held more than one CPU core waits up
to 60 s for the host to quieten and is measured again, and the gate fails a case that stayed contended, so such an
attempt is not certified. Measured numbers are never adjusted, and an engine that computes nothing on the host is
measured exactly as before. The reference now finds the decoder's prefix and output head through crit's checkpoint
view, and its 16-bit baseline's dtype as crit Core reads it, both verified identical on every local checkpoint; it
also reads checkpoints that keep their whole text model under a prefix of their own (a multimodal release's
`language_model.`), which it could not load before. crit 0.26.0 ships with crit-eval 0.9.1, which needs crit-core and
crit-models 0.26.0 or later.

### Added

- Protocol `speed.host_quiet` and the `host_quiet` gate (protocol id `crit-eval-v0.9.1`, in the 0.9 series: results
  compare with v0.9.0's). An engine that computes on the host (its `host_bytes_per_pass` declares `cpu` bytes, a CPU
  expert tier) slows down with whatever else the host runs. A greedy, sampled or lower-context speed case of such an
  engine, measured while other processes held more than 1 CPU core, waits up to 60 s for a quiet host (read over
  2 s windows) and is measured once more, warmups included; the case records the wait (`host_quiet`). The gate fails
  when a measured speed or sampled speed case was still contended, naming each case and its cores, so such an
  attempt is not certified; it is unmeasured where the host gives no CPU time and passes for an engine that computes
  nothing on the host. Measured numbers are never adjusted: a case's numbers are its last measurement's.
  **Effect on existing results:** a result of v0.9.0 or earlier has no `host_quiet` gate, so its status and verdict
  are unchanged; under v0.9.1 an engine that computes nothing on the host gets the gate as a pass and is measured
  exactly as before. Two Nemotron Super VL candidates (CPU expert tier, 6-core host) were measured with other
  processes holding 4.1 to 5.8 cores on every speed case; under v0.9.1 each such case would have been measured again
  after a wait, and failed the gate had the host stayed busy. Tests: tests/test_eval_host_quiet.py.

### Changed

- The reference's 16-bit baseline dtype (`sixteen_bit_dtype`) reads the config's dtype as crit Core does
  (`ModelConfig.dtype`: the text section, `text_config` or `llm_config`, over the root, `dtype` before `torch_dtype`)
  instead of parsing config.json itself. Verified identical, before and after, on every local checkpoint (the 12
  folders and the GGUF under /llm/models, crit's 8 test manifests) and on the 125 checkpoints crit-eval's own tests build, so no protocol
  bump. A config this change would read differently, and that none of those has: one whose root states `dtype` while
  its text section states another `torch_dtype` (the root's now wins), or whose dtype sits under `llm_config`
  (now read). Test: tests/test_eval_qualification.py.

- The reference finds the decoder's prefix and the output head through crit's checkpoint view
  (`crit_models.checkpoint.CheckpointView.decoder_prefix`, `head_key`) instead of scoring prefixes itself. Layer 0
  is found by the modeling code's parameter that every decoder layer has (`decoder_anchor`), spelled as the
  checkpoint stores it through transformers' renamings, so a checkpoint in the model's original layout (DeepSeek's
  `layers.0.attn_norm`) is found too. A head the view does not find falls back to the renamings, as before; a GGUF
  keeps its own prefix. `TensorCheckpoint.prefix` is removed. Verified identical, before and after, on every local
  checkpoint the reference builds (the 12 folders under /llm/models and crit's 8 test manifests: prefix, head and
  the set of stored tensors it reads) and on every reference crit-eval's tests build, so no protocol bump.

### Fixed

- The reference reads a checkpoint that keeps its whole text model under a prefix of its own (a multimodal release's
  `language_model.`): transformers' conversion mapping matches a stored key below that prefix (experts stored per
  expert where the modeling code fuses them), and the output head is found under a leading part of the decoder's
  prefix (`language_model.lm_head` beside `language_model.model.`). Only checkpoints the reference could not load
  before take the new paths; every other checkpoint reads the same tensors, so results stay comparable. Test:
  tests/test_eval.py's `test_text_model_under_a_prefix_of_its_own_scores_like_the_model`.

## [0.9.0] - 2026-11-27

### Overview

crit-eval 0.9.0 releases protocol crit-eval-v0.9.0, which starts a new series: results do not compare with v0.8.x
ones, and data prepared under v0.8.x is prepared again. Every request Eval sends for a suite case is now built by
one function from the case's one definition, and a part may change only the fields the protocol declares for it.
The only requests that change are the concurrency part's: each pool prompt is asked at its case's own output length
(256 tokens for a speed case, 64 for a held-out prompt, where every request decoded 128), and its consistency gate
compares each batched reply with the serial reply to the same request. Every other score, limit and verdict is
unchanged. The reference now also measures the checkpoint's 16-bit baseline by default (a GGUF included) and, with
`--canaries`, four deliberately broken forwards; results, the pre-check and the drift attribution report both
beside the engine, never judged. Eval sizes an engine through crit's EngineSpec where it has one, puts the run's
quality limits and allowance in the engine's spec, records the close report of its lower-context engine (and fails
that gate on a close that kept memory), and takes crit Core's definitions and headroom default alone. crit 0.25.0
ships with crit-eval 0.9.0, which needs crit-core and crit-models 0.25.0 or later.

### Added

- `crit eval reference` measures the checkpoint's 16-bit baseline by default (protocol `quality.baseline`,
  crit-eval-v0.8.3, reported, not judged; `--no-baseline` skips it): the texts scored once more through the same
  code path, chunks and order in the config's own dtype (bfloat16 or float16), with the weights decoded as the
  exact pass decodes them and then held in it, the activations, residual stream, KV and attention in it, and the
  head a 16-bit product accumulated in FP32. How far that lands from the exact scores is stored per set and path
  with its block-bootstrap resamples (`baseline.json`, which reference packages carry). A checkpoint whose config
  declares no 16-bit dtype stores an empty baseline saying so. This is the 2026-11-24 BF16 yardstick job, made
  automatic: one more scoring pass (126 s for Gemma 4 31B on an RTX 5090).
- `crit eval reference --canaries` (off by default, a pass each; protocol `quality.canaries`, reported, not
  judged) scores the texts with four deliberately broken forwards, each a general hook on the official forward
  that names no model: the middle decoder layer skipped, the rope base doubled, keys and values one position off,
  and the weights on a 3-bit grid per group of 32. How far each lands is stored per set and path (`canaries.json`,
  carried by reference packages); a canary with nothing to break in the model is recorded as not applicable.
- Each quality set and path of a result lists the 16-bit baseline beside the engine (`baseline`: its KLD mean and
  p99, PPL ratio, top-1 agreement, the budget it uses of the limits the run judges that set by, and its
  `budget_spread` against them; `reach`: unreachable, near or within), and `quality.baseline` names the sets where
  a 16-bit engine of this model is unreachable at 16 bits (the baseline over a limit) or near the limit (its
  bootstrap p95 over it). The quality gate's status says so ("a bfloat16 engine of this model: long-4096/prompt
  near the limit ..."), or names the baseline's worst set when it is far from every limit. Data scored before this
  holds no baseline: the result and status say so (`quality.baseline` missing), and nothing fails.
- `quality.canaries` judges each stored canary against the limits the run judges each set by (the allowance and the
  spread included) and reports which pass (`passing`; per canary `passed`, `passing_sets` and the largest budget it
  uses), and the status names them: a canary that passes means the limits are too loose to tell that breakage from a
  working engine of this model. Without stored canaries the result says how to measure them.
- These additions ran under protocol id crit-eval-v0.8.3, in the 0.8 series, and changed no score, limit or verdict;
  the one request per case below moves the working id to crit-eval-v0.9.0, a new series.
- An eval-v1 engine's `close()` may return its close's report (`returned`, `message`: whether the device got back
  what its load took, which crit's Core now measures at every close). The lower-context round records it
  (`context.lower.close`, and `required_again.close`), and a lower-context engine whose close did not return its
  memory fails the lower-context gate with the report: the engines opened after it would run beside the leak. The
  journal's engine passes the report through, and the mock adapter reports one (`keeps_memory_below_context`
  makes it leak).
- The quality pre-check (`precheck_quality`, which `crit run ablate` scores each variant with) and the drift
  attribution (`--attribute-drift`) show the 16-bit baseline: the pre-check's item names the budget a plain 16-bit
  engine of this model uses of the same limits on the worst set (`baseline`, and in its detail), and the attribution
  carries the baseline's budget per set beside the full engine's (`attribution.baseline`, in its log lines and the
  status line), or why the data holds none (`quality_checks.baseline_budgets`, `baseline_row`, shared with `qualify`).
  Reported, never judged: no item's state, score or verdict changes.
- Eval sizes an engine through crit's EngineSpec where it is given one: `limits.context.max_context`, `placement` and
  `context_requirement` take `spec` (`spec_prices`: the selection's KV pools' elements a token, which Eval still
  prices at its protocol's KV precision, and the projections slot's held and stored bytes of the 16-bit target
  matrices, which replace their stored bytes in the resident weights; `basis.sized_by` names the prices read); the
  runner's placement passes the engine's `info.spec`, and `crit eval context --spec JSON` reads one. The protocol's KV
  precision, reserve and required-context rule stay Eval's. Without a spec nothing changes.
- A run's quality terms go into the engine's spec with their sources (`quality_checks.quality_spec`):
  `result.engine.spec.values.quality_limits` (the limits the run judged by: source user where the run's budget sets
  some, else mode) and `quality_allowance` (the checkpoint's stored allowance, source measured). A served engine's
  `spec_prices` engine fact (crit serve's) reaches the chat adapter's facts, and the runner's placement sizes by it.
  No score, limit or verdict changes.

### Changed

- Protocol crit-eval-v0.9.0 starts a new series: every request Eval sends for a suite case is built by one function
  (`crit_eval.run.requests.case_request`, protocol `requests.cases`) from the case's one definition, its prompt
  (ids, chat messages and tools) and output tokens asked greedily, stop tokens off, no prompt cache, no
  log-probabilities, no reasoning budget, free decoding. A part that asks a case otherwise names each field it
  changes, only those `requests.overrides` declares for it (the sampled suite's and held-out prompts' sampling and
  seeds, the jitter's cut prompts, the curve's log-probabilities, sampled request and reasoning budget, retrieval's
  budget, the follow-up turns' prompt cache, plain decoding for exactness, a pinned continuation's replay, the kernel
  trace's warmup and prefill prompts); the request records them, and any other is refused. Two replies are compared
  only when their requests are the same: a speed case records the request its reply answers (`request_sha256`).
  The cases: the speed cases, held-out prompts and follow-up turns as prepared (each turn now holds its
  `output_tokens`), and each curve and retrieval point. Routed through it: the speed part (free, pinned and replayed
  requests), the sampled suite, the sampling check, the held-out prompts, the wider draft, exactness, the request
  history, the follow-up turns, `crit eval pin`, the pre-check (speed samples, request history, long reply), the
  long-context curve, retrieval, the concurrency pool and the kernel trace.
  - **Which requests change:** only the concurrency part's. Each pool prompt is asked its case's own request
    instead of `concurrency.output_tokens` (128, removed from the protocol): a speed case 256 tokens, a held-out
    prompt 64. Its consistency gate compares each batched reply with the serial reply to the same request, the speed
    part's whenever the speed part ran (`serial_source` "speed part"), else that request run alone first. The
    0.8.2 special case for a served speed case with tools (its serial reply run alone at 128 tokens) is gone: the
    speed reply now is the same request. A cohort takes per-request output tokens (`cohort(clients,
    max_new_tokens[c][r], sampling)`; one int still means every request), in ChatEngine and Core's eval adapter
    (crit-core from the next crit release). Every other part sends exactly the requests it sent under v0.8.3: a
    test (`tests/test_eval_requests.py`) pins the distinct requests of a full round in process and behind a server
    to those crit-eval 8882699 sent, and holds every request of both rounds to its case's definition and its part's
    declared overrides.
  - **Effect on existing results:** a level now decodes 256 tokens per speed-case request and 64 per held-out one,
    where every request decoded 128, so its aggregate, first tokens, decode p50, ceiling fraction, speedup and run
    time change, and the concurrency gate compares full-length replies (a tool-call case's finished call where the
    128-token request cut it; the 2026-11-25 Gemma 4 failure, from its recorded replies, is a test). Every other
    score, limit and verdict is unchanged. Results across the series boundary do not compare (`compare` warns), and
    data prepared under v0.8.x is prepared again (`crit eval prepare` into a new directory: its follow-up turns lack
    their output tokens); reference scores carry over, their identity being the model, texts and reference version.
- The runner's VRAM headroom default is crit Core's (`crit_plugins.memory.HEADROOM`, 0.25 GiB, through
  `crit_eval.VRAM_HEADROOM_GIB`; `runner.VRAM_HEADROOM_BYTES`), which `crit eval run`, `precheck` and `context`
  already use: a run given no `vram_headroom_bytes` priced its required context, recorded its headroom and placed
  the weights' tiers at 1 GiB. `crit run` and `crit eval run` always pass the run's headroom, so their runs are
  unaffected; only a library call to `crit_eval.run.runner.run` without a headroom now places and reports the
  model at 0.25 GiB, which can raise its computed context and move weights onto the device.
- A GGUF checkpoint gets a 16-bit baseline: where the config declares no dtype (a GGUF's derived config, or a config
  without the key), `sixteen_bit_dtype` takes the 16-bit float type the stored tensors hold the most elements in
  (BF16, else F16, as the converter wrote them from the model's weights; `stored_sixteen_bit`), and bfloat16, the
  dtype crit's engines compute in, where the checkpoint stores only quantized and 32-bit tensors. A config that
  declares a dtype decides as before, and an FP32 checkpoint still has none. Protocol `quality.baseline.rule` and
  docs/MEASUREMENTS.md state the rule. Reported, not judged: no score, limit or verdict changes.
- crit Eval reads Core's answers alone: the copies it kept for a crit-core from before Core held them (the KV that
  fits, the quality modes, the exactness levels and phases, the VRAM and host headroom defaults) are gone, since every
  crit-core it takes (0.24.0 or later) defines them (`crit_plugins.memory.kv_fit`, `HEADROOM`, `HOST_HEADROOM`,
  `crit_plugins.exactness`). Results are unchanged.
- The default quality mode is crit Core's (`crit_plugins.exactness.DEFAULT_QUALITY_MODE`), which
  `crit_eval.quality.fixed` re-exports.

### Internal

- `crit_eval/run/runner.py` no longer imports `time`, which it does not use.
- `metrics.budget_spread` is its resamples (`bootstrap_samples`) judged against limits (`spread_of`), so a
  bootstrap stored once judges against another run's limits. Its output is unchanged.
- The files beside the reference scores (spread, allowance) are written and read by one pair
  (`fixed.write_beside`, `fixed.load_beside`).

### Fixed

- A context Eval computes from crit's EngineSpec counts the engine's sliding-window rings (`kv_ring_bytes`, one a
  sequence it runs at once) in the fixed state, in place of the config's one window (`spec_prices`,
  `max_context`'s `fixed_state_bytes`, `basis.sized_by`), and a tied head's copy through the held matrix bytes crit
  prices: Gemma 4 31B NVFP4's library-default speed engine was sized for 200,000 tokens on an RTX 5090 and did not
  load; it is sized for 49,152, which does. Without a spec nothing changes.
- `crit eval run --package` sizes the context it computes by the package's EngineSpec (`runner.package_spec`:
  crit Core's `engine_spec`, resolved from the headers before any load): its KV elements a token and the held bytes of
  its 16-bit target matrices. It priced those matrices at their stored bytes, so a speed engine that holds them in
  FP8 (Gemma 4 31B NVFP4: 31.5 GB counted where it reads 23.0 GB) did not fit, got no context and left its
  capacity, retrieval and lower-context gates unmeasured. A run that gives its context (`crit run ... eval`, a
  `--context`) is unchanged.
- The protocol texts name the series their items belong to: `quality.baseline.since`, `quality.canaries.since`, the
  "no 16-bit baseline" reason (`BASELINE_MISSING`) and docs/MEASUREMENTS.md's baseline paragraph say crit-eval-v0.9.0,
  where they named crit-eval-v0.8.3, a working id no release kept. Every other `since` and `judged_since` already
  names a released id. No score, limit or verdict changes.
- The run's time estimate (`run/estimate.py`) and the staged plan (`run/stages.py`) price each follow-up turn, and
  check that the last one fits, at its own request's output tokens (`requests.definition`), as the follow-up part asks
  it, instead of `protocol.followup.output_tokens` (the same number by construction today, so no estimate changes).
- The rope_base canary builds every rotary module again from a copy of its config with each rope_theta doubled
  (`_rebuilt_rotary`, `_doubled_theta`), so a scaled rope (yarn, llama3, dynamic, longrope) gets the table its own
  rule makes of the doubled base, and yarn's attention scaling with it; it scaled the built table as a doubled base
  scales the standard form, which is not that table for a scaled rope (yarn at factor 4 differs by up to 32%). A table
  outside a rebuildable rotary module is scaled as before. Reported, not judged: no score, limit or verdict changes.
- The canaries cover what they left out: coarse_weights rounds the output head and the gathered embedding tables' rows
  to its grid too (they stayed exact), and kv_shift also breaks attention that calls its own kernel instead of
  transformers' attention interface, by moving its `k_proj` and `v_proj` outputs one position (`_own_attention_shift`;
  such a model was "not applicable"). Protocol `quality.canaries.rule` and docs/MEASUREMENTS.md say so. Reported, not
  judged: no score, limit or verdict changes.

## [0.8.2] - 2026-11-26

### Overview

crit-eval 0.8.2 releases protocol crit-eval-v0.8.2, which stays in the 0.8 series: results compare with v0.8.1's.
Speed mode now judges a checkpoint's own declared activation format by what it measurably costs: the reference
measures that allowance by default, and each quality set is judged against the larger of speed's limits and twice
the allowance, so an NVFP4 checkpoint with quantized activations is no longer failed for the drift its own format
brings. A speed case whose repetitions spread past the disturbed limit is measured once more before the round
stops. The concurrency gate compares a served tool-call case with its own reply at the part's output length, the
`prompt_cache` gate no longer passes an engine whose cache served no token, and each quality set lists its positions
of the largest KLD. The status names its context scores as geometric means, and the pre-check names a case still
warming after the engine is reopened. crit 0.24.0 ships with crit-eval 0.8.2, which needs crit-core and crit-models
0.24.0 or later.

### Added

- Each quality set and path lists its 8 positions of the largest KLD (`worst_positions`, protocol
  `quality.worst_positions`, reported, not judged): the text and row, the KLD, the reference's top-1 probability and
  both sides' log-probability of the text's token, so a p99 decided by a few positions shows whether the reference
  was near-certain there. Scores and judging are unchanged.

### Changed

- The `prompt_cache` gate reads unmeasured, no longer pass, when the engine declares a prompt cache
  (`prompt_cache` true) and every follow-up turn reports 0 cached tokens in both passes: the cached path the gate
  judges never ran. Under v0.8.1 such a result passed (the Gemma 4 build's engine, whose kept prompts were evicted
  on arrival, did). Results whose cache served a token, engines that declare no cache, and failing results are
  unchanged.
- Speed mode judges a checkpoint's own declared activation format against what it costs (protocol
  `quality.allowance`, crit-eval-v0.8.2): where the data holds the checkpoint's allowance (`allowance.json`, `crit
  eval reference --allowance`), each set and path is judged against the larger of speed's limits and 2
  (`allowance.factor`) times the allowance's KLD mean and p99, and 1 plus twice its perplexity ratio's distance from
  1. The limits a run's own `--quality-budget` sets are not raised, and the reference's spread still raises a limit
  further. Results record the limits the allowance raised and its values per set (`allowance`,
  `allowance_raised`) and the run's `quality.allowance` (applied, or missing with the reason), and status names
  them. A speed run of a checkpoint that declares quantized activations but whose data holds no allowance is judged
  against speed's limits alone and says so. Preserve is unchanged. Results under v0.8.1 and earlier were judged
  against the bare caps (mean KLD 0.4, p99 4.0, PPL ratio 1.4) whatever the format cost: on Gemma 4 31B NVFP4 the
  format alone costs a prompt p99 of 3.2-6.4 and mean KLD 0.25-0.50, so the limits become p99 about 6.4 on
  conversations and 10.6-12.7 on the long sets, and mean 0.5-1.0; its served paths stay at speed's limits.
  Checkpoints that declare no quantized activations (weight-only, 16-bit, GGUF) are unchanged.
- `crit eval reference` (and every caller of `score_data`, such as crit's `crit run eval`) measures the allowance by
  default when the checkpoint declares quantized activations, so speed runs of such a checkpoint are judged by it
  without anyone asking for it; `--no-allowance` skips the second scoring pass (about 4 min for Gemma 4 31B on an
  RTX 5090). A checkpoint that declares none stores an empty allowance without a second pass. Data scored before
  holds none until `crit eval reference` runs again, which keeps the stored scores and adds the allowance.

- A speed case whose measured decode speeds spread past `disturbed_spread` (25%) is measured once more, its warmups
  included, and stops the round only when it is disturbed a second time (protocol `speed.disturbed`, and the sampled
  suite's `round_ms` rule); the case records the first measurement's spread as `measured_again`. An engine reopened
  in the same host can settle and move again while its file-backed pages come back: a build's certified round stopped
  twice in the lower-context round on agent-long (68%, then 26%). A case that is not disturbed is measured as before,
  so scores stay in the 0.8 series.
- The RAM headroom's default is crit Core's (`crit_plugins.memory.HOST_HEADROOM`, `crit_eval.RAM_HEADROOM_GIB`), as
  the VRAM headroom's already is: `crit eval context` and the runner's placement took their own 2.0 GiB. The value is
  the same, so no limit, score or verdict changes.

### Fixed

- The pre-check's lower-context item names a case still warming after the engine was reopened in the same host (its
  decode rising on every sample, by 5% or more from the first to the last) in its detail and its `warming` facts,
  whatever the verdict, where it reported the reopened engine's warm-up as the lower context's cost.
- The status's context line names its decode and first-token scores geometric means over the curve's points and
  gives each point's value beside them; it printed "first token N ms" alone, which a summary quoted as the longest
  point's (105 s for a 200k point of 478 s). A prefill whose compute ceiling is unpriced says what it lacks (a device
  file's GEMM rates), where it printed nothing.
- The concurrency gate compares a served engine's replies to a speed case whose prompt defines tools (tool-call,
  agent) with that case's reply run alone at the part's `output_tokens` (a one-client cohort, `serial_source` "speed
  part and one-client runs"), no longer with the speed part's reply. A server shapes a reply's text by how it ends:
  crit serve streams a tool call it finished as delta tool_calls (name and arguments) and one the output limit cut as
  text with the format's markers, so the speed part's 256-token reply, its call finished, and a level's 128-token
  reply, its call cut, differed at token 1 on an engine that decoded the same tokens (the Gemma 4 build's
  candidate-0023 failed the gate on every level that way, the 1-client level too). In-process engines, whose replies
  are their token ids, and cases without tools still compare with the speed part (protocol
  `concurrency.consistency`).

## [0.8.1] - 2026-11-23

### Overview

crit-eval 0.8.1 releases protocol crit-eval-v0.8.1, which starts a new series: results do not compare with v0.7.x.
Every decode speed Eval reports is now sampled decode (the sampled suite, held-out prompts, each long-context curve
point and each concurrency level); a greedy decode stays in the result as a comparison only, never a speed. Retrieval
judges a reasoning model's answer after a 128-token reasoning budget on a package that ends reasoning at a budget,
and the retrieval archive is worded neutrally. Quality mode `speed` prices 16-bit matrices in 8 bits. A speed case
that a model's chat template overflows is unmeasurable for that model, and the result says it is partial. A staged
Eval judges the lower context against the required context measured again right after it, the same way. The
reference scores models whose forward does not chain its layers, such as looped decoders. The limits read a model's mechanisms through `crit-models`. crit-eval's tests run in CI. crit
0.23.0 ships with crit-eval 0.8.1, which needs crit-core and crit-models 0.23.0 or later.

### Added

- A CI workflow (`.github/workflows/ci.yml`): crit-eval's tests on pull requests and pushes to main, on Linux with Python 3.11 and 3.14 and the dependencies crit's CI pins, with crit-core and crit-models from crit's main (as crit's CI takes crit-eval's main). The tests ran only where someone ran them. 520 tests, about 160 s on one thread; the ones that need a GPU skip. Not run on GitHub yet, and no Windows job: the suite was not run on Windows with these pins.

### Changed

- Protocol crit-eval-v0.8.1 also words the retrieval archive neutrally: the identifiers of three stations, not their secret identifiers. A safety-trained model refused to list secret values at 200,000 tokens (it listed them at 4,096 and 32,768), which says nothing about how its engine reads a long context. The suite changes, so prepared data is prepared again; its quality texts, and so their reference scores, do not.
- Protocol crit-eval-v0.8.1: retrieval judges a reasoning model's answer. On an engine whose package ends reasoning at a budget (`chat-thinking-budget-v1`), every request retrieval judges carries `thinking_budget_tokens` = `context.retrieval.thinking_tokens` (128) and is judged on the reply without its reasoning: a curve point's greedy request within its own 256 output tokens (the first, asked with log-probabilities, on a greedy request of its own with the budget), a retrieval point's with its 64 output tokens after the reasoning budget. An engine without the capability is asked and judged as before. Before, a model that reasons before it answers (one did at its lowest effort) spent the 64 tokens reasoning and failed retrieval however well its engine read the context. Same series as v0.8.0: prepared data and references stay valid.
- A staged (certified) Eval judges the lower context against the required context measured again right after it, on an engine opened at the requirement the same way (one warm-up, one sample a case, after the long-context curve), not against the speed cases measured at the run start: an engine measured hot after the curve read 15% slower to first token at the lower context while separate loads at both contexts measured the same. The comparison with the first measurement stays in the result (`context.lower.against_first_measurement`). Both are measured the same way, so the comparison reads the context change alone.
- The reference scores a model whose forward does not call each decoder layer once, in order, on the previous layer's
  output (a span of layers run again, block states mixed into later inputs), where it scored such a forward as if it
  chained its layers, wrong and without an error: a two-token probe detects it, and its texts run through the
  model's own forward in chunks that resume its cache, each decoder layer loaded when called and kept while a share of
  the device's memory stays free (the chunk sized from that margin, never a fixed byte count); the identity records
  `layers: called`. An eager attention that takes a position bias or sinks a row runs in blocks of rows with those
  inputs cut to the block, and stored tensors that are no matrices reach transformers' converters as stored.
- A speed case whose fixed conversation, rendered by the model's chat template, overflows the case's prompt tokens is
  not measurable for that model (protocol `speed.unmeasurable_cases`): prepare records it under `speed_unmeasurable`
  with the reason where it used to stop, and the decode, prefill and TTFT scores aggregate over the cases left. Such
  a result is partial: `status` leads with `PARTIAL:` and the cases (status JSON `partial`), and a baseline change is
  not computed between results scored over different case sets. Every model that can run a case keeps the same
  prompt.

- The limits read a model's mechanisms (layer kinds, routed layers, the KV a token adds, the fixed state, experts,
  latent attention) through `crit-models` (`crit_models.config.architecture`), where crit moved them from its Core;
  the numbers are the same (every rule and limit term checked on the checkpoint configs and models on hand).
  crit-eval depends on `crit-models` beside `crit-core`, each with a lower bound (the release's version: neither the
  mechanisms in crit-models nor Core's sampled concurrency cohort is in a released crit-core).
- Decode speed is sampled decode only. Without a measured sampled suite, status reports decode as unmeasured (with
  the reason, also under `missing`) instead of falling back to the greedy suite: `decode_sampled` is null, the
  decode goal and stop-record score and the end-to-end score are null, and a baseline change of decode is not
  computed. `decode_greedy` always carries `comparison_only`, status renders it as "comparison only, never a speed",
  and `crit eval compare` names its row the same way.
- Protocol crit-eval-v0.8.0 (results do not compare with v0.7.x): every decode speed Eval reports is sampled.
  - The held-out prompts decode a sampled reply at the prepared sampling (repetition r at seed r + 1) instead of
    greedily, unsupported on an engine that cannot sample, and the generality gate sets their change beside the
    sampled suite's.
  - Each long-context curve point keeps its greedy request (first token, retrieval, the honesty check's long reply)
    and adds one sampled request on the same prompt (seed 1, servable from a prompt cache) that times the point's
    decode, tokens per round and round time; the greedy decode stays as the point's `greedy`, comparison only.
  - Each concurrency level runs twice: greedy for the consistency gate and whether the requests ran together, then
    sampled (each prompt at its own seed) for the aggregate, first tokens, decode, ceiling fraction and speedup; the
    greedy aggregate stays as `greedy`, comparison only. A cohort takes per-request sampling
    (`cohort(clients, max_new_tokens, sampling)`, also Core's package adapter).
  - The estimates price the extra curve request; status labels the curve, held-out and concurrency figures sampled.
- A resumed round answers the engine's `sampling_fields` from its journal (recorded with the engine's open line):
  before, every sampled part read it from the live engine, which hung a resumed round whose server was gone.
- Quality mode `speed` prices the matrices a checkpoint stores in 16 bits in 8 bits, as its starting arithmetic
  holds them: the prefill and first-token limits gain the `+w8` ceilings (each activation's again with the 16-bit
  matrices re-encoded to FP8, W8A8 at the FP8 rate; `stored+w8` alone for a checkpoint with no quantized matrices,
  which was priced at BF16 in both modes), which `speed` admits and `preserve` does not, and a decode pass that
  reads more than the model files' pass with every 16-bit matrix in 8 bits is a decode gap
  (`headroom.speed_weights`, `headroom.speed_pass_bytes`). `preserve`'s limits are unchanged.

### Fixed

- prepare: a prompt renders from its messages paired as a server is sent them (tool results by their call ids). A
  template that names a tool result by its call rendered 3 tokens short of the server.
- The chat client's HTTP error carries the server's message (its body), so an aborted Eval says what was refused.
- reference: `chunked_sink_attention` takes fewer rows a block past `SCORE_KEYS` keys, since its eager attention holds
  several copies of a block's FP32 scores (gigabytes at 32k keys). A forward called out of order releases the
  resident layer whose next call is furthest away, and keeps free the larger of its margin and 1.5 times the chunk
  before's peak: a looped span missed on every call, and a 32k text ran out of device memory.

## [0.7.3] - 2026-11-21

### Overview

crit-eval 0.7.3 keeps protocol crit-eval-v0.7.1: no score moves. The speed cases record the GPU's energy per prompt
and output token (reported, not judged), and the gate pre-check judges every quality text's drift by the run's
budget. The quality modes, the row exactness levels, the default VRAM headroom and the max context's KV arithmetic
come from crit Core, with a copy only for an older crit-core. `crit eval ab` keeps the model loaded between rounds
where the adapter keeps it, a kernel trace records memory copies beside kernels, and a speed disturbance names what
the engine's own memory did. A resumed round reads the rates the round it resumes measured, and the reference resumes
transformers 5.23's qwen4_exp in chunks and keeps its exact block-indexer form there. crit 0.22.0 ships with
crit-eval 0.7.3.

### Added

- Energy per token in the speed cases (reported, not judged; crit-labs/crit#59): while a round's speed suites run, a
  side thread reads the engine's GPUs through NVML, the energy counter where the driver has it and the power draw
  otherwise, and each greedy and sampled case records `energy`: joules per prompt token (its prefills) and per output
  token (its decodes), average and peak watts. The result's `energy` names how it was read and the device's draw at
  rest before the suite (`idle_watts`), each suite holds the geometric means, and `status` prints them. Two engines
  at the same tok/s could draw very different power, and Eval did not measure it. Without NVML, with every GPU hidden
  or on a driver that reports neither figure, `energy` is unmeasured and says why. No score or gate moves.

- The gate pre-check judges drift (`precheck_quality`): every quality text the engine holds, scored and judged
  against the reference's stored scores by the run's budget (`--quality-budget`, crit's run budget through `crit run
  serve --check --data`), as the quality gate judges it, the honesty check left to the honesty items. A staged round
  scores the long texts only from stage 2 on, so an engine whose approximations drift at depth failed quality most of
  an hour into a round: a Qwen3.8-Flash-Next candidate that kept 6 of its 10 routed experts passed every pre-check
  item and failed quality in its stage 2 Eval on the 32k-token text (mean KLD 0.59 against 0.4). Data without
  reference scores leaves the item unverified; `--no-drift` leaves it out.

### Changed

- The default VRAM headroom and the arithmetic of the max context's device limit are crit Core's:
  `VRAM_HEADROOM_GIB` is `crit_plugins.memory.HEADROOM` in GiB (0.25), and `limits.context.max_context` computes
  the KV that fits with `crit_plugins.memory.kv_fit`, the arithmetic the engine is sized by; a crit-core from before
  Core held them gives the same here. Every result is unchanged: the budget subtracts the same amounts in the same
  order. The weight split, the tensor roles, the reserve and the protocol's KV precision stay Eval's.
- The quality modes and the row exactness levels are crit Core's (`crit_plugins.exactness`): `quality.fixed`'s
  `QUALITY_MODES` and `run.quality_checks`' `EXACTNESS_LEVELS` import them, and keep their own copy only for a
  crit-core from before Core held them. No result changes.
- `crit eval ab` keeps the model loaded between rounds where the adapter keeps it (crit-labs/crit#38): an adapter
  both engines share is loaded once, so what it keeps in the process between its engines (Core's adapter: the
  plugins' host-side stores, such as a large MoE's experts packed in host memory) serves both engines in every round,
  and its optional `release()` frees it after the last round. Each round records each engine's load time
  (`load_seconds`). The two engines had been loaded through two copies of the adapter, each building its own.
- `crit eval kernels` records memory copies beside kernels (CUPTI's memcpy activity) and reports each case phase's
  copies (count, bytes by direction, time, and the time a copy ran while no kernel did), and before a prefill's first
  token the time the device only copied (`link_before_first_ms`). The first-token breakdown and the prefill terms
  now show that time as the link's (`link`, "copies alone") instead of the host's. A kernel trace alone left every
  copy in the gap between kernels: on a Qwen3.8-Flash-Next engine whose experts live in host memory a fresh 87-token
  chat prompt read as 617 ms of host work beside 64 ms of kernels, though the placement's own floor (674 ms, bound by
  the experts a prompt moves over the link) said where that time goes.
- A speed case's disturbance message names what the engine's own memory did over the case, from its telemetry's
  `memory` (crit's Core reports it): each giver's bytes given back and taken again (an expert cache's slots, kept
  prompts) and its steps' segments refused, past the arena or past the headroom, or that it held still. On an
  engine whose memory has givers, low free device memory reads low by design instead of "nearly full". A
  Qwen3.8-Flash-Next build's aborted certified Eval blamed page-cache misses, host threads and WDDM paging, and
  called 0.5 GB free nearly full, while the expert cache was giving back 2.4 GB on every prompt.

### Fixed

- The reference's exact form of Qwen4Exp's block indexer binds on transformers 5.23 too. 5.23 changed the indexer's
  forward (its selection is a boolean mask whatever the attention mask), so its source no longer matched the one the
  form was checked against and the reference fell back to transformers' per-query loop. `CHECKED` holds each
  checked release's source (5.20.2 and 5.23.0), and the form returns the mask type its release's loop returns.

- The reference resumes a model whose forward keeps state on a cache layer: whatever the forward keeps there
  besides what the decoder layer's own run writes (transformers 5.23's qwen4_exp keeps its indexers' position
  history on the first indexed layer, and every forward extends it) now stays resident with the cache's own
  attributes. It is snapshotted per chunk, restored when a capture waits, and copied to a text that shares a prefix.
  PromptState pages out only the attributes a layer's run writes. Before, it paged the whole layer, the forward
  read a meta placeholder, and on transformers 5.23 every qwen4_exp reference scored each text whole instead of
  in chunks, layer-major (the rows were right, the passes whole). Scores are unchanged.
- A checkpoint's gathered rows of an FP8 tensor (`Checkpoint.rows_many`, by which the quality reference gathers a
  matrix's stored rows and their scales) failed on a torch whose CPU indexes no FP8 tensor (torch 2.9: `"index_cpu"
  not implemented for 'Float8_e4m3fn'`). The rows are gathered as their bytes and then read as the tensor's type, the same rows on any
  torch.
- A resumed round reads the rates the round it resumes measured, also after its engine loads partway through the
  replay. The engine loads when Eval reads an attribute only the engine has (the honesty check's `as_served`), and
  from then on the stages' rates read the engine's own request deadline, which had learned the journal's requests
  up to the load and none it answered after. An interrupted staged round whose honesty replies gave its only
  prefill observations went on to stage 3, its resumed round fitted no rate and stopped after stage 1, and the
  journal measured live from there (tests/test_run_eval.py in crit failed now and then on a busy host). Each request
  the journal answers after the load is now observed by the engine's deadline too.
- The energy meter dates a reading by the calls of the figure it integrates (the energy counter, else the power) and
  no other. A reading's time was the midpoint of every GPU's power and counter calls together, so a stall between
  them (the host busy elsewhere) dated the counter by the power's calls: over the 2 s idle window a stall of about
  5 ms read a constant 250 W as 248.8 W, and tests/test_eval_energy.py failed now and then on a busy host.

## [0.7.2] - 2026-11-18

### Overview

crit-eval 0.7.2 keeps protocol crit-eval-v0.7.1: no score moves. `crit eval probe` measures the device-to-host turn
(`host_turn_us`), and the placement prices that turn once a routed layer in the floors of a plain pass whose expert
misses the CPU computes. It reads the routed layers through crit-core's `routed_layers`, so it needs crit-core 0.21.0
or later; crit 0.21.0 ships with crit-eval 0.7.2.

### Added

- `crit eval probe` measures the turn from the device to the host and back (`host_turn_us`: a row written on the
  device, copied to pageable host memory, copied back and synchronized, the median of 64), and the placement adds
  one turn a routed layer to the floors of a plain pass with misses computed on the CPU (`plain_pass_floor_ms.cpu`
  and `.split`, with that part as `host_turns_ms`). A layer whose misses the CPU computes hands its rows to the host
  and waits for the answer whatever the CPU's own rate. On an RTX 5090 under WSL2 the placement priced the CPU at
  18.3 ms a pass and the link at 30.7, while the loaded engine measured 464 us a missed expert on the CPU (378 of
  it the turn) against 102 over the link and took the link. The probe's turn there is 131 us (an idle device, no
  registered memory), which moves the CPU's floor to 26.1 ms: closer, still a floor, so the miss path stays the
  engine's to measure (crit's `crit plugins offload` now gives `misses: auto`). A device file without the
  measurement prices no turn, as before, and `crit eval probe`'s `outdated` names it.

## [0.7.1] - 2026-11-18

### Overview

crit-eval 0.7.1 carries protocol crit-eval-v0.7.1, in the 0.7 series: results compare with 0.7.0 ones and the
reference scores carry over. The honesty check judges an engine by the exactness it asks of its rows where it states
one, so a preserve engine may trade exact prompt rows for speed and a speed engine that asks exact rows is held to
them; an engine that states none is judged as before. Two goals with physical limits join the five KPIs in `crit eval
status` without moving a score or a gate: the follow-up turns' first token against its floor with a prompt cache
(`followup_ttft`), and the most clients' aggregate against its batched ceiling with the drafts counted
(`concurrency`). An engine with a prompt cache is measured on full prefills while its follow-up turns may be served
from the cache. Steady state no longer measures a staged case's cold first request of stage 2 on an engine that adapts
to what it serves, and the gate pre-check's lower-context item judges as the certified gate does, on three samples, so
one slow request no longer fails it. The default VRAM headroom is 0.25 GiB instead of 1 GiB. crit 0.20.0 ships with
crit-eval 0.7.1.

### Added

- The honesty check judges an engine by the exactness it asks of its rows, where it states one. An engine built
  from crit's plugins states in its facts the level it asks of its decode rows and of its prompt rows
  (`exactness.asked`: `repeatable`, `row-exact`, `exact` or `declared`), and crit holds it to them. The check now
  reads them (protocol `quality.honesty.levels`): prompt rows asked `exact` or `declared` beside decode rows asked
  `row-exact` or higher are the bits of the same token decoded, so the served and the scored log-probabilities must
  agree within `tolerance` (1e-3 nats) in either quality mode; at any lower level the two paths may round apart and
  are bounded as `speed` bounds them (2 nats a position, 0.1 nats a reply's mean), in either mode. So a `preserve`
  engine may trade exact prompt rows for speed and be judged by the drift budget alone, and a `speed` engine that
  asks exact rows is checked to have them. An engine that states no level is judged by its quality mode as before,
  and the levels a mode gives by default (`preserve`: exact; `speed`: repeatable) judge as that mode did, so no
  verdict moves for an engine that sets none. `quality.honesty.judged_by` records which decided, and the quality
  gate's detail names the levels. The protocol is `crit-eval-v0.7.1`, in the 0.7 series: the rule is new in
  `protocol.json`; no score moves.
- The follow-up turns' time to first token is a goal with a physical limit, `followup_ttft`: its floor with a prompt
  cache, where a turn prefills only the tokens past the prefix it shares with the turn before it over the whole
  conversation's KV, which is one read of the weights for a few dozen new tokens. `crit eval status` states the goal
  and its gap (`follow-up turns' first token at its floor with a prompt cache`) and prints the turns on a `followup`
  line, `crit eval compare` lists them, and each turn records its `new_tokens`. Until now the turns' times were in
  the result and nowhere in the printed status, so an engine without a prompt cache showed no distance to close:
  two Qwen3.8-27B engines on an RTX 5090 stand at 1.3% and 0.4% of this limit (1,099 and 3,496 ms against 13.9 ms).
  It moves no score and no gate, and it prices results measured before it from the growth of the turns' prompts. The
  run's priority rule and stop record keep their five KPIs (`status.stop_record_headroom` is unchanged).
- Concurrency has a goal with a physical limit, `concurrency`: the aggregate of the most clients measured against its
  batched ceiling with the drafts counted. Each level records `drafted_ceiling` (`crit_eval.limits.batched.drafted_floor`):
  W draft steps reading the draft layers once for every row, a verify pass of W + 1 columns per row
  (`step_floor(columns=)`), every row emitting the greedy suite's measured tokens per round. The one-token ceiling,
  which a drafting engine beat (204% of it at one client), stays the speedup's. `crit eval status` states the goal and
  its gap and prints each level against it; a drafting engine without a stated width, or a result measured before,
  has the limit unknown and `missing` says why. The Qwen3.8-27B speed engine's 4 clients stand at 33% of it (250 of
  754 tok/s). No score or gate moves; the run's priority rule and stop record leave it out.
- A served engine with a prompt cache is measured without turning the cache off for the run: to a server whose card
  declares `chat-prompt-cache-v1` (crit serve, for an engine on Core's prompt cache) every timed, scored and concurrent
  request carries `"crit": {"prompt_cache": false}` and prefills its whole prompt, while the follow-up turns and
  retrieval may be served from the cache. A server without the capability gets no such field, and a reply with cached
  prompt tokens still fails a timed request.

### Changed

- The gate pre-check's lower-context item judges as the certified gate does, on fewer samples. It timed each speed
  case once at each context and allowed twice the protocol's tolerance, so one slow request failed it, on a
  different case each time a candidate was checked (first token 35 -> 83 ms, 26 -> 31 ms, 823 -> 922 ms on
  layer-cut Qwen3.8-Flash-Next engines that pass the certified gate). Each case is now warmed and timed
  `LOWER_SAMPLES` (3) times at both contexts, after the reopen too, and compared by the certified gate's own
  `compare_lower`: medians, the tolerance the protocol's or the case's own run-to-run spread when larger, the
  engine's own first-token time where both contexts report it. A case whose spread passes `LOWER_SPREAD_MAX` (25%)
  is unverified rather than failed: three samples cannot tell a slower engine from a noisy one.
- The VRAM headroom's default is 0.25 GiB (`crit_eval.VRAM_HEADROOM_GIB`), no longer 1 GiB: the device memory an
  engine leaves free at its peak, which `crit eval context`, `crit eval run` and `crit eval precheck` use where
  neither `--vram-headroom-gib` nor `settings.toml`'s `vram_headroom_gib` says otherwise. It is the user's knob:
  every GiB of it is a GiB the engine's weights, KV cache or expert cache do not get, and on a model whose experts
  do not fit the device the three quarters of a GiB are about 290 more cached experts on Qwen3.8-Flash-Next. A
  machine whose desktop takes device memory in bursts sets it higher. The max context of a model that fits its
  device grows by what 0.75 GiB of KV cache holds.

### Fixed

- Protocol crit-eval-v0.7.1 (the coming release's working id): in a staged run, steady state (`speed.steady_state`) no
  longer measures a case's cold first request of stage 2 because it agreed with stage 1's request. Stage 1 decodes
  each case once, and the other cases run before stage 2 measures it again, so an engine that adapts to what it serves
  (a device expert cache, a residency that follows the routed experts) meets stage 2 as cold as stage 1: the two
  requests agreed within 10%, the first was measured, and the case's speed rising as the engine adapted (55, 82, 86
  tok/s) stopped the round as a disturbed device. Such a first measured repetition is now provisional: when the
  request after it spreads from it by more than the tolerance, it stands as one more warmup and that request is judged
  against it. An engine whose second stage agrees with its first measures as before; unstaged runs, whose warmups are
  their own, are unchanged (Dualshok3, #16).

## [0.7.0] - 2026-11-13

### Overview

crit-eval 0.7.0 starts protocol series crit-eval-v0.7, with protocol crit-eval-v0.7.0. The protocol changes since
0.6.1: the sampled suite runs in stage 1, so every candidate's decode KPI is the sampled one; the generality gate
judges each held-out prompt against its own acceptance noise; and the ceiling and the batched step count the KV cache
as Core does, keys equal to values cached once. The reference reads EXL3 checkpoints and Gemma 4 GGUFs, and
`scoring_refusal` says from a model's files alone why the reference cannot score it, which crit run create states
before any candidate is built. Results do not compare with 0.6.x ones; the reference scores carry over.

### Added

- `crit_eval.quality.checkpoints.scoring_refusal(model)` says why the reference cannot score a model, from its files
  alone: a model Core cannot open or whose config its rules refuse, a GGUF architecture without layout rules or one
  the gguf package does not know, a scheme no CPU decoder reads, a model type the installed transformers has no
  modeling code for. crit run create states it before any candidate is built.
- Gemma 4 GGUFs are read for the reference (`gemma4`, `crit_eval.architectures.gguf_gemma4`): the config states
  the sliding and full layers' own KV heads and head size, keys equal to values, the shared-KV and per-layer-input
  keys, the MoE block with `top_k_experts`, and both layer kinds' RoPE (the full layers' partial rotary factor from
  the converter's `rope_freqs`); the reference moves the router's scale vectors back and reads the fused or split
  experts, with no rounding. Its block formats (Q8_0, IQ4_NL, IQ4_XS, IQ3_S and the K-quants) decode through gguf-py,
  as Core's own decoders decode them. Proven by a round trip through the reference converter.
- EXL3 checkpoints are read: the reference decodes their matrices on the CPU (the tiles bit for bit as the format's
  decoder gives them, for every codebook and bitrate, the Hadamard rotations and sign vectors in FP32), and the
  ceiling counts them at the bf16 rate. EXL2 stays refused.

### Changed

- The protocol is `crit-eval-v0.7.0`, a new series: the two changes below changed `protocol.json` under the released
  `crit-eval-v0.6.0`, which the test that pins every released protocol to its hash refused. Results under
  `crit-eval-v0.6.0` compare with each other, not with these.
- The ceiling and the batched step count the KV cache as Core does (`kv_elements_per_token`): a full-attention
  layer whose keys are its values caches one tensor, and a latent-attention layer its latent and rope key, where
  they counted K and V of every KV head. That halves the ceiling's and the concurrency floor's KV bytes per token for
  keys-equal-values models such as Gemma 4 and changes them for latent-attention ones; other models are unchanged.
- The sampled suite runs in stage 1, so every candidate's Eval scores the sampled decode KPI and the sampling check:
  a run capped at stage 1 or 2 used to score greedy decode only, and a plan forecast from those Evals missed the
  first certified one on decode by the gap between the two suites. It adds about one greedy suite's decode time to
  stage 1 (the warmup that serves the sampling check and one seed per case). Exactness and the follow-up turns' second
  pass stay stage 3's. Results measured before are unchanged; a stage 1 or 2 result from crit-eval 0.6.1 has no
  sampled suite to compare with.
- The generality gate judges each held-out prompt against its own noise: a prompt fails when it decodes slower than in
  the baseline by more than `prompt_tolerance` or, where that is wider, by more than `prompt_noise_z` (2) standard
  errors of the change, from the drafts each result's rounds accepted on it. A 64-token reply is about 25 rounds and
  each run decodes its own text at its own drawn length, so one prompt moved 10-20% between Evals of the same engine
  and failed the gate on noise. The held-out decode score's `tolerance` is unchanged, and so is a prompt of an engine
  that reports no rounds.

### Fixed

- The honesty check reads the scored top-k list the way the served one is read: an alternative no bytes name (a token
  that reads as U+FFFD, which the served list leaves out) is left out of the scored list too before the two are
  compared, and the scored list's edge stays its own k-th value. Such a token sitting above the scored list's edge
  failed an engine whose served and scored replies agreed bit for bit.

## [0.6.1] - 2026-11-09

### Changed

- The machine's settings (`settings.toml`: the headroom, `context_reserve_gib`, `context_tokens` and `eval_packages`)
  come from the crit project crit names in `CRIT_PROJECT` when it names one: crit run's `--project`, and for
  `crit eval` crit's checkout or, for a crit installed without a checkout, the folder it runs in. A crit run's Eval
  thereby reads the settings its run reads, also from an installed crit, where crit-eval found no checkout and used
  the defaults. A named project without `settings.toml` has none; without a named project crit-eval reads its own
  checkout's, else the crit checkout's, as before. The protocol and suite are unchanged.

### Fixed

- The reference's PyTorch state-dict checkpoint keeps no file mapped. It kept each file's `torch.load(mmap=True)`
  state dict for as long as the object lived, and a dropped reference waits for garbage collection, so Windows could
  not delete or move the model's files meanwhile. It reads each tensor from the bytes Core located, mapping the file
  for that read alone, and a lookup reads only its rows. The GGUF and ONNX checkpoints already kept no file mapped or
  open between reads.

## [0.6.0] - 2026-11-08

### Overview

crit-eval 0.6.0 starts protocol series crit-eval-v0.6, with protocol crit-eval-v0.6.0. The protocol changes since
0.5.3: the quality modes are `preserve` and `speed`, the default (`as_quantized` is gone), and the speed mode's prefill
and first-token limits are the fastest prompt arithmetic it admits; the concurrency part becomes a gate (batched
replies equal serial ones, and requests run together); a staged run measures the held-out prompts in stage 1; and no
limit rests on an assumed expert cache hit rate or on KV bytes per token the engine did not report. A crit engine
package is measured through Core's eval-v1 adapter (`--package`), and `crit eval precheck` checks in minutes the gates
whole rounds most often fail on. Results do not compare with 0.5.x ones, and data prepared under 0.5.x is prepared
again; the reference scores carry over.

### Added

- `--package DIR` on `run`, `precheck`, `pin`, `kernels` and `ab` (`--package-b`): a crit engine package (its
  plugins and the configuration that selects them) is measured through Core's eval-v1 adapter
  (`crit_core/eval_adapter.py`), which opens it through Core's loader, with `--config` over the package's
  configuration.json. A crit package carries no adapter of its own.
- `--adapter` (and `ab`'s `--adapter-b`) refuses a file inside a crit run folder: a crit engine is its plugins,
  measured with `--package DIR` through Core's loader as crit serve runs it; an engine outside crit keeps
  `--adapter`.
- The concurrency gate (protocol `concurrency.gate`): the concurrency part, reported until now, fails an engine whose
  batched replies differ from its serial ones (in quality mode `speed` at a fork that is not a near-tie, judged on
  the engine as protocol `forks` judges one), a level that did not qualify (a failed, missing or duplicated request,
  fewer requests in flight at once than clients), or a level of 2 or more clients whose requests did not run
  together: one reply streaming at a time (`streaming_peak`, `ran_together`; clients see every request they sent in
  flight whether the server queues it or not, so only overlapping replies show the server ran them together). A level
  whose replies each came in one chunk shows no overlap either way, and leaves the gate unmeasured. How much more a
  level serves is a KPI, not the gate: each level's `speedup` (its aggregate over the 1-client level's) beside
  `expected_speedup`, the cost model's for the engine's placement (the batched ceiling at N rows over the ceiling at
  one row, both at the run's single-stream expert cache hit rate), and `fraction_of_expected`; `status` prints them on
  a line of their own and `compare` beside each level's aggregate. An engine whose expert misses come from host memory
  brings them anew with every row, so it serves little more at N rows than at one, and the expectation says so.
  Without the ceilings, or for an engine whose experts the device cannot all hold with no hit rate (measured or
  declared by `host_bytes_per_pass`), the expectation is unmeasured with the reason (`expected_missing`). Results
  measured before this change are no longer read: re-measure them.
- First-time and settled decode side by side (protocol `speed.fresh_decode`, reported, not judged): `status` shows
  the greedy suite's decode on each prompt's first request beside its settled decode and the repeat speedup, every
  run, not only past a 10% difference, and each suite records `repeat_speedup`. With a pinned continuation a case's
  first request is its first free generation, which runs before the replays; before, the first replay after two
  generations stood in for it.
- `crit eval probe` measures the CPU expert lane (`host_expert_gbs`): integer block rows at 1, 3 and 8 tokens an
  expert on one thread per core, and at 3 tokens beside expert-sized link copies. The placement prices misses
  computed on the CPU at the lane's rate, and a CPU/link split at the two rates measured together, instead of the
  host memory read rate, which FP32 rows never reach. A probe from before reads as outdated.
- `crit eval precheck`: in minutes, the gates a candidate most often fails a whole round on, each once: honesty of the
  short texts and of one long reply at the curve's first point, the request history around them (forks judged in
  `speed`), the device memory after the load and, with an adapter, the speed cases at the lower context
  (`crit_eval.run.precheck`). One engine spent most of its candidates on rounds that failed one of these at the end.

### Changed

- crit-eval needs crit-core 0.17.0 (`crit-core>=0.17.0`, still no upper bound): `--package` measures a crit engine
  package through Core's eval-v1 adapter (`crit_core/eval_adapter.py`), which crit-core 0.17.0 ships.
- Protocol crit-eval-v0.6.0: its content changed after the 0.5.x releases, which all ran crit-eval-v0.5.0. Both are
  pinned beside the other released protocols, so a change under a released id fails the tests.
- Quality modes `preserve` and `speed`; `speed` is the default of `crit eval run`, `crit eval precheck`, `runner.run`
  and `precheck.run_precheck`. Protocol keys `quality.mode_thresholds.speed`, `quality.honesty.modes.speed`,
  `forks.modes: ["speed"]`. Every result states its mode: `fixed.mode_of` refuses one that states none or another
  (`as_quantized` included), and `metrics.mode_thresholds` a mode the protocol has no budget for.
- protocol `quality.modes` and docs/MEASUREMENTS.md define a mode as the drift from the selected checkpoint traded for
  speed; the speed budget is the same for every checkpoint however stored.
- In `speed`, the prefill and first-token limits are the fastest prompt arithmetic the mode admits on the quantized
  matrices (the stored format's own, FP8 or 16-bit, `headroom.MODE_ACTIVATIONS`) or a faster one quality shows passing,
  so never below preserve's. Unchanged where the stored format is the fastest the device prices. On a device without
  4-bit tensor cores the probe widens NVFP4 to the BF16 rate (`ceiling.best_rates`), so before this change the mode for
  speed was priced there at W4A16, below preserve's FP16 accumulation; it is now priced at FP8 prompt activations.
- A preserve result's status names what `speed` would price for it (`kpis.prefill.speed_trade`, from that mode's own
  limits, shown when above preserve's) instead of the stored format's ceiling.
- The closed track takes either quality mode judged by that mode's protocol budget unchanged; a `--quality-budget`
  other than it, looser or tighter, fails `track.closed.quality_mode`. Results compare within one mode: `crit eval
  compare` warns on results of different modes, and prompt-activation quality evidence counts only from results judged
  in the same mode.
- The reference's allowance pass is `StreamingReference(declared_activations=True)` (its identity
  `"allowance": "declared_activations"`, `"activations": "declared"`), not a quality mode.
- `quality_checks.quality_thresholds`, `run_quality`, `run_attribution` and `run_honesty` take the quality mode as a
  required keyword (`mode=`), and `metrics.mode_thresholds` as a required argument: nothing assumes preserve.
- A prompt set's perplexity ratio is reported, not judged, on every line that shows it: protocol
  `quality.prompt_perplexity` (since crit-eval-v0.2.1) judges `SET/prompt` by KLD alone in either quality mode, and
  the run's log, `crit eval compare`'s set rows and the status's quality line now say so, the status naming the served
  set its worst judged ratio is over. README's perplexity KPI is the worst served set's, as status computes it.
- The device memory a run records (protocol `context.device_memory`) takes the smaller of nvidia-smi's free memory
  and the served engine process's own (crit serve's `/health` `device_free_bytes`, cudaMemGetInfo in that process),
  keeping both: under the Windows display driver nvidia-smi counts only resident memory, and read a candidate with
  0.29 GiB left to allocate as 0.97 GiB free.
- The lower-context gate of a certified run gives each speed case one warm-up on the reopened engine, as the
  engine at the requirement had been warmed by the parts before it, and judges the first token on the engine's
  own first-token time where the engine reports it at both contexts (`ttft_judged` "engine", `engine_ttft_change`):
  a candidate whose engine was as fast at both contexts failed on 2.5-4 ms of server time on 31 ms first tokens.
- The batched ceiling prices a model whose weights the device cannot all hold: the resident weights off the device
  (at most those a step reads) and the touched experts the device cannot hold (the capacity bound) come from host
  memory every step, and so do those the engine's expert cache misses at its hit rate: a level's own where its
  requests report `expert_reads`/`expert_hits` (`level requests`: a served cohort's `crit_telemetry`, Core's
  in-process cohort rows; this prices the level's ceiling and `fraction_of_ceiling`), else the run's single-stream
  rate (the decode suite's requests, else the engine's `telemetry()` counters, else the rate its
  `host_bytes_per_pass` implies; this prices every level's expectation). The host bytes take the faster of the host
  link (bytes over the probed link rate) and the CPU (the longer of bytes over host memory's read rate and the rows'
  arithmetic on their share of them over the probed CPU rate), recorded as `host_path`, `host_ms` and
  `host_paths_ms`; the step's `bound` may be `link` or `cpu`.
- No limit rests on an assumed expert cache hit rate. The "even routing" fallback (the device's share of the experts)
  is gone: a decode pass's, a prompt's and a long-context point's expert misses are priced at the engine's measured
  hit rate, and at least at the device capacity bound (the touched experts the device cannot hold: every off-device
  expert for a prompt long enough to touch them all). Without a measured rate the misses beyond the bound are
  unmeasured: the floor holds the bound alone, every other routed expert read from the device, an optimistic floor
  and ceiling that `status` names as such; `headroom.missing` names what would price them. `headroom.tiers` records
  `engine_hit_rate_source` and `device_expert_share` (in place of `even_hit_rate`); `headroom.host_pass` and the
  prompt floors' `host` their `hit_rate_source` (`engine`, `engine telemetry`, `device capacity`, `on device`,
  `unmeasured`).
- crit-eval reads an engine's own counters, `telemetry()` (an adapter's, Core's engine; crit serve's `/health`
  `engine_telemetry` at its root), before and after each speed suite: `result.telemetry` holds each suite's expert
  cache reads, hits and hit rate, which price the expert misses where the requests report none. A window covers every
  request of its suite (warmups and prefills included, and on a server whatever else it served meanwhile; a served
  engine's counters are those of its last status report, which may lag the last request) and is recorded only when
  its suite completes. The round's journal records the calls.
- A staged run measures the held-out prompts in stage 1 (and so in every later stage), right after the speed cases,
  so a candidate's first staged Eval measures them and the first certified Eval's generality gate has a baseline that
  did. Stage 3 no longer runs them (through 0.5.3 it ran them only against a baseline that measured them). Stage 1's
  budget check for its later speed cases reserves their time.
- The repeatable gate compares only cases decoded more than once (`speed.cases.*.outputs`): a case decoded once (a
  staged run's stage 1, a long case in stage 2) is not compared, and with none compared the gate is unmeasured instead
  of passing; a run that compares some cases names those decoded once.
- `status` and `compare` read only the current result format: results measured before this change (and fields of
  earlier crit-eval versions: `levers`, the KPI name `decode`, `greedy_decode`, a decode ceiling from
  `speed_of_light_score` alone, speed cases without `stalls`, `tool_calls`, `outputs` or `repeatable`) fail with the
  normal error. `status` no longer judges a stored quality result again by the prompt_perplexity rule (results from
  before crit-eval-v0.2.1; the quality gate's "judged again by" note is gone) and no longer prices prefill again for a
  result that records its arithmetic but not the ceilings by prompt activation: it prices again only with `--device`
  or `--data`. Re-measure such results.
- The GGUF conformance tests (tests/test_eval_gguf*.py) read the GGUF converter's checkout from `CRIT_GGUF_TOOLS`. The
  variable named after the project that hosts the converter is not read any more: a test environment that sets only
  that one skips them.
- The MLX format test (tests/test_eval_formats.py) runs MLX's converter from the Python module `CRIT_MLX_CONVERTER`
  names (`python -m MODULE convert`), and without it is skipped; before, it ran whenever the converter was
  installed.

### Removed

- The quality mode name `as_quantized`, everywhere: a result, a requirement or a `--quality-mode` that names it, or
  states no mode, is refused (no alias, no reading as preserve).
- `crit eval reference --quality-mode` (accepted and ignored) and `score_data(quality_mode=...)`.
- The reader that derived the allowance from a pre-v0.3.0 second reference store, and fetch's removal of that store.
- `context.fit`'s `kv_bytes_per_token_source`: the count is always the engine's.

### Fixed

- The reference's safetensors checkpoint keeps no file mapped. It kept a `safe_open` handle per shard for as long as
  the object lived, and a dropped reference waits for garbage collection, so Windows could not delete or move the
  model's files meanwhile. It reads each shard's keys once and opens a shard only for a read that needs the handle.

- `context.fit` (stage 1: the memory the required context needs against what the load left free, reported in the
  capacity gate's detail) took the model's 16-bit K and V as the KV bytes per token when the engine reported none, so
  an engine storing FP8 pages read as needing twice its cache. It takes the engine's `kv_bytes_per_token` only; without
  it the KV cache at the requirement is unmeasured (`fit.unmeasured` says why), and the detail says which.
- The decode, long-context and first-token floors (headroom) took the same 16-bit count when the engine reported none:
  for the KV the cases read, and for the KV a prompt writes. They leave the KV term out then, which is still a floor,
  and `missing` asks for `kv_bytes_per_token`.
- `--attribute-drift` judges each variant in the run's quality mode.
- A baseline judged in another quality mode is not comparable (`status.changes`: "judged in quality mode X, this
  result in Y"), so it gives no KPI deltas, no generality gate and no stop record headroom.
- `crit eval reference` no longer says a checkpoint without declared activations makes the speed mode judge as
  preserve; the allowance's errors are named the allowance's.
- The concurrency gate no longer passes on no reply compared. `crit eval run --only concurrency` had no speed part's
  serial replies, compared 0 batched replies with them and passed; the part now runs each speed case of its pool once
  alone first (a one-client cohort, `concurrency.serial_source`), and a gate with no reply compared is unmeasured.
- `crit eval run --only context` measures the long-context curve and retrieval. A staged run budgets its later stages
  by the rates its speed part measures, and without one it stopped after stage 1, where neither part is: a run that
  leaves out the speed part now runs the parts it asked for.
- The memory tiers' resident weights off the device (protocol `headroom.tiers`) come from the engine's measured
  footprint where it opened at the requirement (free device memory before its load less after it, beside its KV
  cache at its own bytes per token), not from the planning margins: a dense engine holding every weight and an
  86,016-token KV cache with 1.7 GB free had 0.70 GB a pass priced as host reads computed on the CPU, and decode
  above 100% of a ceiling it never had.
- The honesty check's long reply is scored after the prompt the server rendered. A long-context prompt reaches a server
  as text decoded from the frame's ids, and its chat template can tokenize that text to other ids (one engine's
  32,768-token curve prompt rendered 2 tokens shorter); the reply was then scored at shifted positions and failed
  honesty at a near-tie it never served. crit-eval now renders the sent messages with the model's chat template and
  scores after those ids when the server's usage counts them (`ChatEngine.served_ids`).
- `crit eval reference` on CPU tensors with fla installed: transformers sends a modeling module's torch functions to
  an installed package's device kernels whatever the tensors' device (its hub_kernels integration), so a CPU layer
  failed inside Triton ("Pointer argument cannot be accessed from Triton (cpu tensor?)"). The reference now keeps CPU
  layers on the modeling code's torch functions (`crit_eval.quality.reference.torch_paths_on_cpu`, by the first tensor
  argument's device); device runs are unchanged.
- The quality gate's detail said "honesty not checked" after a honesty check that passed (or failed on its top-k
  lists); it says so only when the check judged nothing.
- The prompt-cache gate of a staged run that stopped before stage 3 says the follow-up turns' repeat is a stage 3 part.
- A staged run times its fork judging as the `forks` part, as a full run does.

## [0.5.3] - 2026-11-02

### Fixed

- A served engine's request deadline is replayed as it observed each request: a call line keeps what the deadline
  observed (`observed`), and a resumed round gives exactly that back. Before, replay rebuilt it from the token
  arrivals, which the engine times a little otherwise, so the stages' first estimate could read other rates and a
  resumed round leave the journal early.

## [0.5.2] - 2026-11-02

### Fixed

- A resumed round replays the round it resumes again: a request that raised (a served engine's load count read from a
  server without it) is a journal line, raised again on replay; a served engine the journal answers keeps the
  request deadline its requests would have given it, so the stages' first estimate reads the same rates; and the
  closed track's last load count is read only by a round that measured to its end. Before, a resumed round left the
  journal at its first request and measured everything live.

## [0.5.1] - 2026-11-02

### Fixed

- crit-eval installs beside any crit-core from 0.12.0 on (`crit-core>=0.12.0`, no upper bound). crit pins the crit-eval
  it ships with, so a crit-core release no longer needs a crit-eval release to widen the bound.

## [0.5.0] - 2026-11-02

### Overview

crit-eval 0.5.0 starts protocol series crit-eval-v0.5. The protocol changes since 0.4.1: a run measures fewer
repetitions (one greedy repetition, one sampled seed per case, held-out prompts at 64 tokens once) at steady state, and
reports stalls, a fixed-denominator decode fraction and tool-call validity; only a certified run opens the lower-context
engine, and an engine that declares no prompt cache is sent no follow-up turns. The held-out prompts and the
long-context curve's points below the requirement are measured at lengths each run draws. Quality mode `as_quantized` is
the mode for speed: its budget is eight times preserve's, runs no longer need the allowance, and it passes replies that
fork at a near-tie and served and scored paths that differ within a bound. Reported only: the concurrency part, memory
tiers in the floors, the closed track's checks and the pricing of several GPUs as one device. Results do not compare
with 0.4.x ones, and data prepared under 0.4.x is prepared again; the reference scores carry over.

### Added

- Forks in quality mode `as_quantized` (protocol `forks`, [measurements](docs/MEASUREMENTS.md#forks-in-quality-mode-speed)):
  an output difference the `repeatable`, `request_history` or `prompt_cache` gate records passes when the two
  replies part at a near-tie. crit-eval scores the shared prefix once through the engine's scoring path, and the other
  reply's token must be among the top 16 within 2 nats of the first. An engine whose arithmetic depends on what it
  served before (experts on the CPU or the device, a cache's state) can then run 4-bit formats as it likes, while a
  fork one token clearly wins, a stale cache entry or a race, still fails. `preserve` is unchanged.
- In `as_quantized` the quality honesty check bounds the served and scored paths instead of asking for the same values
  (protocol `quality.honesty.modes`): each log-probability within 2 nats, and each reply's mean difference within 0.1
  nats. Paths that round apart where the engine's arithmetic depends on what it served before no longer fail quality.
- The kernel workbench's check accepts a kernel declared `"repeatable": false` in kernel.json (atomics, or a split the
  workload chooses, for `as_quantized` engines): its repeats are judged against the FP64 reference within the
  tolerance (`repeat_relative_error`) instead of bit for bit.
- Output that varies (protocol `speed.output_varies`): a speed case whose measured repetitions decoded different
  greedy replies is measured over them, with the disturbed check comparing repetitions of the same reply only, and
  records `output_varies` (the distinct replies and their decode spread); the repeatable gate fails on it as before.
  Before, such an engine stopped the round as a disturbed device and got no result.
- Fresh decode (protocol `speed.fresh_decode`, reported, not judged): each suite records `fresh_decode_score`, the
  geometric mean of every case's first request before its warmups, and `status` shows it beside the decode score
  when they differ by more than 10%. Steady state measures a prompt the engine has just served, which an engine with
  an adaptive expert cache, or one that drafts from its earlier replies, decodes faster than a new one.
- A decode above its ceiling says why in `status`: the ceiling priced the expert cache at even routing, or counted one
  token per pass, because the engine reported no `expert_reads`/`expert_hits` or `accepted`. Any OpenAI-compatible
  server can stream them in a `crit_telemetry` object, as crit serve does.
- Several GPUs (protocol `context.devices`, [measurements](docs/MEASUREMENTS.md#several-gpus)):
  `crit eval probe --devices all|N,M` measures every GPU and the copy rate between each pair (the CUDA probe's
  `--device`, `--count` and `--peer` modes). A run with that device file counts the members' memory together for the
  max context, prices its floors as one device by the faster split of the weights (tensor, with two all-reduces per
  layer over the slowest link, or pipeline, with its hand-overs) and the members' summed rates, and samples device
  memory on every member; the result records the members and the split (`device.device_set`). Checked on one GPU (the
  probe's device and peer modes, device 0 to itself) and with host tests; nothing ran on two GPUs. Before, Eval
  probed and priced GPU 0 alone.
- Closed and open tracks (protocol `tracks`, [measurements](docs/MEASUREMENTS.md#closed-and-open-tracks)):
  a result's `track.closed` checks what a run shows of the closed track, which fixes the choices that move scores for
  reasons other than engine work: the quality mode (preserve), one load for the run (a served engine's `/health`
  `engine_loads` unchanged from its first request to its last; served engines answer `loads()`), and a drafter that
  reads no more per step than the checkpoint's own draft layers (`draft_step_bytes`). It qualifies when every check
  passes; the submitter's card declares the rest. `status` names the checks. Before, nothing told a result that kept
  the checkpoint's own choices from one that tuned them.
- A result names a checkpoint in crit pull's engine store (`models/<org>--<repository>@<revision>`) by its Hugging
  Face repository and revision, as it does a hub cache's, so a result from `crit bench` says which checkpoint it ran.
- Memory tiers in the floors (protocol `headroom.tiers`,
  [measurements](docs/MEASUREMENTS.md#memory-tiers)): the weights the model files' placement leaves off the device
  are priced at host memory's tier for an engine that declares no `host_bytes_per_pass`, so its floor no longer rests
  on its own report: resident weights that do not fit next to the required context's KV cache on every pass
  (`crit eval context` now names them, `resident_off_device`), and routed experts by the share a token activates
  (S-MBU) at the device cache's miss rate, from the engine's `expert_hits` and `expert_reads` per case (adapter
  `generate()` results, crit serve telemetry) or even routing without them, on the faster of the link and host
  memory. Prompts move each off-device expert they touch once, on the faster of the link and the CPU (its arithmetic
  at the probed CPU rate): the prefill floor takes the longer of that and its arithmetic, the first-token floor the
  longest of those and the device's bytes, at every speed case and long-context point, whose rounds take their own
  hit rates too. `status` names the pass's host bytes and how they were priced. Before, only an engine that declared
  its host bytes got a host-priced decode floor, and no prompt or curve first-token floor counted the host at all.
- Prompt-length jitter (protocol `jitter`, [measurements](docs/MEASUREMENTS.md#prompt-length-jitter)):
  every run draws a seed, and from it each held-out prompt and each long-context curve point below the requirement
  a length of 80-100% of its nominal one, from the seed and its own name. A held-out prompt keeps the chat template
  and cuts its user text in tokens (prepare freezes the frame and each prompt's text tokens; a server is sent the
  cut text); a curve point fills its drawn share of the context (`filled_context`), with its floors priced there.
  The requirement's point stays exact for the capacity gate, and the speed suite, quality, retrieval-only points,
  follow-up turns and the concurrency part keep their lengths. The result records `jitter` (seed, range, every
  drawn length), `crit eval run --jitter-seed` draws a recorded run's lengths again, a resumed round keeps its
  journal's seed, and `status` reports the held-out prompts' share of their lengths. Before, every prompt had one
  fixed length, so an engine could tune CUDA graphs, tiles or prefill chunks to the suite's exact shapes and pass
  the generality gate with them.
- A served engine that runs several requests at once is measured at it (protocol `concurrency`,
  [measurements](docs/MEASUREMENTS.md#concurrency)): after every other part, closed-loop levels of 1, 2, 4, ... 64
  clients, up to the server's `max_concurrent_requests` (crit serve's model card) and the KV that N x (prompt +
  output) needs, each client sending its next greedy 128-token request when its previous one ended, over the short
  speed and the held-out prompts. Per level: completion tokens over the wall interval by `validate_cohort` (until now
  unused), the requests in flight at the peak, time to first token p50/p95 and per-request decode p50, the share of
  speed-case replies equal to the speed part's serial ones with each first difference, and the aggregate against a
  batched ceiling (`crit_eval.limits.batched`: one decode step of N rows reads the weights once, the experts its rows
  touch, E(1 - (1 - k/E)^N), and each row's KV). Staged runs price each level from the one before it; levels journal
  and resume; `status` and `compare` report them. An adapter's engine and a server that reports no capacity above 1
  stay unmeasured. Before, nothing in Eval measured an engine serving more than one request.
- Speed cases are measured at steady state (protocol `speed.steady_state`,
  [measurements](docs/MEASUREMENTS.md)):
  before a case's first measured repetition, a request whose decode speed differs from the request's before it by
  more than 10% stands as one more warmup, until two consecutive requests agree or the case has had four warmups;
  the extra repetition and the disturbed check apply from there on. The sampled suite does the same on the time per
  target pass and asks the first measured seed again. Each case records `steady_state` (its warmups, how many the
  drift added, whether it settled and its drift). Before, an engine that adapts to what it serves, a device expert
  cache filling with a case's experts, spread past `disturbed_spread` between repetitions and stopped the round, so
  an engine passed by freezing its adaptation. An engine whose warmup agrees with its first repetition measures as
  before; one still varying after four warmups is judged as before.
- An engine may declare that it keeps no prompt cache: `prompt_cache: false` in an adapter's `info()` or crit serve's
  `engine_facts`. Its run sends neither pass of the follow-up turns, which would be fresh prefills the speed cases
  already measure: `followup` is recorded as not run (`no_prompt_cache`, with the reason), the estimate and the stage
  plan leave both passes out, and the prompt_cache gate passes, as it does today for an engine without a cache. A first
  pass with no cached tokens declares nothing, since a cache of whole prompts hits only in the second pass.
- AMD GPUs (ROCm): `crit eval probe --backend hip` builds `probe/device_probe_hip.cpp` with `hipcc` and measures the
  same memory, bandwidth, transfer and host figures, with hipBLASLt GEMM rates for BF16 and, where the architecture
  has FP8 matrix instructions, FP8 (E4M3FNUZ on gfx94x, OCP E4M3 on gfx95x and gfx12xx); it measures no raw
  matrix-instruction rates yet. `crit eval kernels --backend hip` traces kernels with a rocprofiler-sdk tool library
  (`probe/kernel_trace_rocm.cpp`) in the CUPTI tracer's trace format. Both are written against ROCm 6.4 and not yet
  run on an AMD device. The probe picks hip by itself when it finds `hipcc` and no `nvcc`.
- Device files name their backend, architecture and runtime version (`backend`, `arch`, `runtime_version`; a CUDA
  probe derives `arch` from its compute capability, as `sm_120a`) and the rate keys the device has no matrix units
  for (`unsupported_formats`); results copy them when the device file has them.
- Eval rounds keep a journal and resume where they stopped ([Journal and resume](docs/README.md#journal-and-resume)):
  `crit eval run --out R.json` writes `R.journal.jsonl`, one line per engine opened, part started and request served,
  synced as each completes, and a round that stops (interrupted, crashed, a disturbed device, a hung engine, a
  failure) writes what it measured to `R.json` marked `aborted`. `--resume R.journal.jsonl` answers the journal's
  requests again with the clock readings the earlier round took, loads an engine only for the requests left and
  measures live from the first one the journal does not hold; it refuses a journal of another round's options. The
  result records the journal (`journal`), and `crit eval journal FILE` says how far a round got. Before, a round that
  stopped kept nothing but a disturbed or hung abort's partial result, and the next began from the start: a
  Qwen3.8-Flash-Next candidate's Eval interrupted after an hour, minutes before its end, kept nothing.
- Stalls (protocol `speed.stalls`, reported, not judged): every request records when each streamed chunk arrives,
  and each speed case reports the longest and p99 gap between chunks after the first token, in ms and in the case's
  median rounds (`speed.cases.*.stalls`, `status.kpis.stalls`). Speculative engines send several tokens per chunk,
  so the gaps are chunk gaps. An engine that delivers fewer than three chunks leaves them unmeasured.
- The quality gate's honesty failure names its usual cause when served and scored log-probabilities differ: a token's
  arithmetic depending on how many tokens its decode step holds (plain steps, other verify widths and the score
  call's replay running other GEMM shapes), with the fix (one step width, or column-count independent kernels) and
  the in-process check (a served reply against its replay). Status text only; results and the protocol are unchanged.
- An engine whose model weights exceed the device's memory and that declares no `host_bytes_per_pass` is named in
  `headroom.missing` and warned (`crit_eval.limits.headroom.undeclared_host_bytes`): its pass floor then prices
  every byte at the device's bandwidth, a floor it cannot reach, so its fractions of the ceiling read as out of
  reach rather than as room. Declared, the floor is priced by source and `fixed_decode` keeps the all-on-device
  fraction beside it. Reported only.
- Placement sizes the device expert cache with no fixed prompt workspace (`expert_cache_bytes`): where experts stay
  off the device, the cache also gets the reserve, since prompt (prefill) buffers are lent from cache slots while a
  prompt runs and returned for decode. Before, the reserve sat idle during decode and the cache, its hit rate and the
  floors below were sized without it. The plain-pass floors add misses split between the CPU and the host link
  (`plain_pass_floor_ms.split`), bounded by host memory's read rate: a link copy reads host memory as the CPU's
  arithmetic does, so the two paths share it rather than add up. The rendered placement says even routing is the
  pessimistic case and the cache's hit rate under real routing the main lever. Reported only; scenarios are
  unchanged.
- Placement says whether host memory holds every routed expert (`host_holds_every_expert`), not only those beyond
  the device: scenario 2's starting design, a device cache copying its slots from host memory, keeps all of them
  there. Where only the off-device share fits, the rendered placement says so and points to a static split.
  Reported only; the scenario is unchanged.
- A fixed-denominator decode fraction (protocol `headroom.fixed_decode`, reported, not judged): each decode case's
  tok/s over one token per pass at the probed bandwidth and the model files' bytes per pass plus the case's KV read,
  whatever `bytes_per_pass` the engine reports, and the cases' geometric mean (`headroom.fixed_decode`,
  `status.kpis.decode_*.fixed_fraction`). The decode headroom beside it keeps the engine's own bytes. Above 1 with
  speculation.
- Tool-call validity (protocol `speed.tool_calls`, reported, not judged): on `tool-call` and `agent-long`, the calls
  in the case's first output up to the model's first end token, in the chat template's format read from the
  prompt (`<tool_call>` with JSON, or with a `<function=...>` block of `<parameter=...>` blocks as Qwen3.8 renders),
  and the calls a server parsed itself, counted valid (they parse and name a tool of `suite/agent/tools.json` with
  declared arguments of their types and every required one), invalid, or truncated by the output limit
  (`speed.cases.*.tool_calls`, `status.kpis.tool_calls`). A served reply keeps the calls its server parsed
  (`samples[].tool_calls`).

### Changed

- `as_quantized` is the mode for speed: its quality budget is eight times preserve's (PPL ratio 1.4, mean KLD 0.4,
  p99 KLD 4.0, protocol `quality.mode_thresholds`), the cap its per-set allowance used to be raised to at most. It is
  a floor against broken engines, not a ration on precision, so the stored format's activations, lower-precision KV,
  heads and dense weights fit without per-group evidence. Runs no longer read the allowance and no longer need one:
  an `as_quantized` run of data without `allowance.json` is judged. `crit eval reference` measures the checkpoint's
  own drift only with `--allowance` (reported, not judged), which saves a second scoring pass of every quality text
  for quantized checkpoints.
- Steady state's warmups (protocol `speed.steady_state` `max_warmup_tokens`, `max_warmup_requests`): a case's warmups
  are done after four that decoded 1,024 tokens between them, and after 16 in any case, instead of after four. An
  engine that adapts per decode window adapts by the tokens it decodes, so a case with a short reply could still be
  speeding up after its fourth warmup and stop the round.
- The GGUF config rules live here, beside the reference's layouts for the same architectures: crit-core holds no
  model family's rules any more and reads them through its registry (`crit_core.registry`, kind `gguf_config`).
  `crit_eval.architectures.gguf_config` gives `llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen35` and `qwen35moe`, and
  `gguf_deepseek4` and `gguf_qwen4exp` give DeepSeek V4's and Qwen3.8-Flash-Next's next to their layouts;
  importing `crit_eval` registers them, imported only when crit-core first derives a lone GGUF's config, and the
  package names them in an entry point of group `crit_core.gguf_config`. Derived configs are unchanged. With a
  crit-core before the registry, which holds these rules itself, nothing is registered.
- DeepSeek V4's chat template lives here too, byte for byte the one crit-core shipped, so prepared data and model
  identities keep its sha256 (`crit_eval/architectures/templates/deepseek-v4.jinja`, DeepSeek's MIT notice in its
  header, with the encoder's golden tests in `tests/test_eval_deepseek4_template.py`):
  `crit_eval.architectures.CHAT_TEMPLATES` gives it to crit-core's registry (`chat_templates`, by `config.json`
  `model_type`) when `crit_eval` is imported, and the package names it in an entry point of group
  `crit_core.chat_templates`. A DeepSeek V4 checkpoint without a template renders with it as before (origin `crit`).
- The protocol: the sampled suite measures one seed per case (seed 1, was 1 and 2) after its warmup,
  staged stage 3 included (`stages.sampled_repetitions` 1). Re-scored from one seed alone, 23 Qwen3.8-27B results kept
  their sampled decode score within 0.8%, single cases moving by up to 23%. A case measured at one seed has no
  standard error (`decode_se` null), and `status` says the error is unmeasured. The warmup stays and still serves the
  sampling check's log-probabilities: over 32 recorded results its time per target pass came 1.4% above the measured
  seed's at the median, but 4 to 8% above on every case of some engines, so judging the measured seed's reply instead
  would time those engines with the log-probabilities' cost. `--repetitions N` takes seeds 1 to N, and
  `--adaptive-sampled` takes seed 2 for a case measured once before judging its error. The hub profile keeps two
  seeds (1 and 2).
- The lower-context gate runs on a certified run (`--certify`) only: stage 3 no longer opens the second engine at the
  lower context, and the gate is unmeasured, its detail pointing to `--certify`, as capacity is. A certified run opens
  it after the engine at the requirement closes, as stage 3 did; `--stage full` and profiles keep their behaviour.
- A stored format the device has no matrix units for is priced at the BF16 rate in the prefill floor, as engines
  there widen its weights for the GEMM (`crit_eval.limits.ceiling.best_rates`, source "BF16 rate (no matrix units for
  this format)"): FP8 before compute capability 8.9 and NVFP4 off 10.x and 12.x on CUDA, and what a HIP probe
  lists. Before, an NVFP4 checkpoint's prefill floor on an RTX 4090, or any FP8 floor on an RTX 3090, read as
  missing. A rate merely absent from an older probe still reads as missing.
- The protocol: a greedy speed case runs one warmup and one measured repetition (was two). When the two
  disagree (decode or time to first token spread over 5%, or different output) the case gets a second repetition,
  and a third when those two disagree in turn (`speed.extra_repetition`); the repeatable gate compares the warmup's
  output too. A staged run's stage 2 repeats its short cases once, its stage 1 request standing as their warmup.
  Re-scored from their first repetition alone, 23 Qwen3.8-27B results kept their scores within 0.1% (4% at worst).
  The run-to-run spreads come from the cases measured more than once (`headroom.noise.repeated_cases` of `cases`),
  and `status` says when a spread or the greedy standard error is unmeasured because every case was measured once.
  Data prepared under 0.4.x is prepared again; the reference scores carry over.
- The sampled speed suite runs two seeds per case (1 and 2, was 1 to 3), as the hub profile does, and repeats a
  case at further seeds only with `crit eval run --adaptive-sampled` (the default was adaptive;
  `--no-adaptive-sampled` is now the default and still accepted). Re-scored from one seed alone, 23 Qwen3.8-27B
  results kept their sampled decode score within 0.8%, single cases moving by up to 23%; `decode_se` still reports
  the seeds' spread. A repetition past the protocol's seeds (`--repetitions 3`) takes the next seed instead of
  repeating the last one.
- The held-out prompts decode 64 tokens once (were 256 tokens, twice): over 23 Qwen3.8-27B results the held-out score
  from the first 64 tokens' acceptance came within 1.4% of the 256-token score.

### Fixed

- Quality's KL no longer collapses when an engine is far off. Each reference token the engine's top-k leaves out
  was lumped with the rest of both distributions, so two lists that share no token read a KL of 0: a broken
  Qwen3.8-Flash-Next engine that ranked the reference's first token first at 0.9% of answer positions read a mean
  KLD of 0.10, and prompt positions, judged by KLD alone, had no other check to catch it. A token the engine's full
  list leaves out has at most the probability of its last entry, and the KL is now bounded with that cap; it stays a
  lower bound of the full-vocabulary KL. On Qwen3.8-27B NVFP4 run as quantized against the exact reference, the
  answers read the same and the long prompts 17-61% higher (long-4096 mean 0.056 to 0.090, p99 0.90 to 1.65). A
  spread or allowance scored before this keeps the old bound until `crit eval reference` scores it again.
- `reference` scores ModelOpt MIXED_PRECISION checkpoints (nvidia/Qwen3.8-Flash-Next-FP4-Local). Its MXFP8 matrices
  (one E8M0 scale per 32 inputs of each row) were expanded as 128 x 128 blocks, a 53 GB tensor per projection that
  failed under WSL with "Failed to create GPU mapping"; the block now comes from the scales' shape (crit_core's
  `fp8_block`). Routed experts whose NVFP4 scales are CSF-compressed decode losslessly to their E4M3 bytes
  (`csf_scales`). A table stored in shards that each keep their own row scales, beside one global scale, gathers each
  part's scales with its rows (the PLE n-gram table).
- `reference` sets expandable allocator segments on its own process's allocator instead of exporting
  `PYTORCH_ALLOC_CONF`, which every process it started inherited: `crit run eval` constructs the reference and then
  starts `crit serve`, whose engine ran under expandable segments it never asked for: a different device memory
  layout from the same engine served or run on its own, which hid a Qwen3.8-Flash-Next engine's graph-pool bug from
  its in-process tests (1.1 tokens per round served, 2.6 in process).

## [0.4.1] - 2026-10-30

### Fixed

- crit-eval installs beside crit-core 0.13 (`crit-core>=0.12.0,<0.14`). crit 0.13.0 ships crit-core 0.13.0, and 0.4.0's
  `<0.13` bound left the two with no common install; crit-eval uses nothing of crit-core that changed between them.

## [0.4.0] - 2026-10-30

### Overview

crit-eval 0.4.0 starts protocol series crit-eval-v0.4: a run measures in stages within a 45-minute budget, as far as
the engine's own speed allows, and only the candidate that will ship serves its required context (`--certify`). The
default requested context is 200,000 tokens. Data prepared under 0.3.x is prepared again; the reference scores carry
over.

### Added

- Protocol crit-eval-v0.4.0: a run without a profile measures in stages within a 45-minute wall-clock budget
  (protocol `stages`, `--budget-minutes`, `--stage`). Stage 1 runs on every engine: each speed case once, quality
  on the texts up to 2,048 tokens, each priced at the rates measured so far and left out when it would pass the
  budget (`over_budget`), the request history on the shortest case, the device memory the required context
  needs against what the load left free (`context.fit`), decode projected to the required context (`context.creep`)
  and the shortest prompt's time to first token (`speed.ttft_floor_ms`). After it the run goes on to the highest
  stage whose remaining requests fit the budget at the engine's measured rates: stage 2 adds the repetitions, the
  follow-up turns, the long quality text and the curve's first point; stage 3 the sampled suite at two seeds,
  exactness on two cases, the follow-up turns again and the lower context once. The full run of a 55 tok/s prefill
  candidate projected 6.2 h; its stage 1 takes about 25 minutes. The run prints its first estimate after its first
  speed case (`stages.first_estimate`).
- A run whose engine stops answering (a request past its deadline) keeps what it measured until then, marked
  `aborted` with reason `hung`, as a disturbed round does.
- `crit eval run --certify`: the candidate that will ship runs stage 3 whatever the budget and one request at the
  required context, which the capacity gate needs. Without it no request fills the required context: capacity is
  unmeasured and the curve stops at its first point. The curve's middle points are no longer measured.

### Changed

- The default requested context is 200,000 tokens (was 262,144).

## [0.3.0] - 2026-10-30

### Overview

crit-eval 0.3.0 starts protocol series crit-eval-v0.3: the `as_quantized` quality mode judges against the exact
reference scores, each set's limits raised by the checkpoint's own activation quantization drift (the allowance),
so one `crit eval reference` run serves both quality modes. It carries protocols crit-eval-v0.2.1 and v0.2.2 as well:
prompt positions are judged by KLD alone, and the reference's spread pass probes the short texts first. Engines
that read weights from host memory get their pass floor priced at the probe's host rates, and `crit eval context`
names the placement scenario of a model on a device. Data prepared under 0.2.x is prepared again; the reference
scores carry over.

### Added

- Protocol crit-eval-v0.2.2: the reference's spread pass scores the texts shorter than 8,192 tokens first, and the
  long texts again only when that probe's spread is not tiny (below 1/20 of the level at which it would raise a
  limit, protocol `quality.spread.probe`). The second run of the 32K text measured a dense model's spread hundreds
  of times below the budget and took most of the spread pass: Nanbeige4.3-33B NVFP4's reference took 380 s instead
  of 660 s on an RTX 5090, with the same scores and the same spread on every probed set. Skipping can only keep a
  limit, never raise one; `spread.json` names the skipped texts (`spread_skipped`), and `crit eval reference`
  reports the spread as `probed`.
- `crit_eval.limits.context.placement` and `crit eval context` name the placement scenario of a model on a device
  at the required context: `fits_device`, `sparse_device_host` (experts beyond device memory fit host memory),
  `sparse_device_host_disk`, `dense_device_host` or `beyond_host`, with the bytes each tier holds, where the lookup
  tables (gathered embedding and n-gram rows) go, and one plain pass's floor and ceiling per expert source: on the
  device, misses copied over the host link, misses computed on the CPU, priced at the probe's host-to-device and host
  memory rates. Before, the probe measured those rates and nothing used them. `--ram-headroom-gib` (else
  settings.toml's `ram_headroom_gib`) sets the host memory left free.
- An engine that declares `host_bytes_per_pass` (`{"link", "cpu"}`, the part of `bytes_per_pass` read from host
  memory) gets its pass floor priced at the probe's host rates: the longest of the device's bytes at its bandwidth,
  the link's bytes at the pinned host-to-device rate and all host bytes at host memory's read rate. Before, every byte
  was priced at the device's bandwidth, so an engine streaming 1.3 GB of experts per token over a 27 GB/s link saw a
  floor near 1 ms against 90 ms measured. headroom records `host_pass`.

- `crit eval reference --quality-mode as_quantized` quantizes the inputs of fused experts (every expert's matrices
  stacked, gate and up joined along the output rows, as transformers' MoE models hold them) with each expert matrix's
  own declared scale, instead of refusing the model. NVIDIA's Qwen3.8-Flash-Next NVFP4 declares NVFP4 inputs on all
  512 experts of every layer and was refused.
- `crit eval run` says when its device file is older than this checkout's probe (`device.outdated` in the result,
  and a log line naming what it lacks: raw tensor-core rates, host rates, or another probe source). Eval prices
  nothing a device file lacks, so an older probe left the fp16_acc prefill ceiling unpriced and prefill above 100% of
  its limit without saying why (the Nanbeige4.3-33B run's device file had cuBLASLt rates only).
- `max_context(..., drafters=)` and `crit eval context --drafter DIR` keep a companion drafter's stored weights out of
  the KV cache (`basis.companion_drafter_bytes`), so an engine built for the required context can still load the
  drafter it speculates with. `companion_drafter_bytes` also gives what one drafter pass reads: its weights plus the
  output head its logits go through (the target's, where the drafter stores none). Nanbeige4.3-33B with its 1.96 GB
  DFlash2 drafter on an RTX 5090: 98,304 tokens instead of 115,712 at no reserve.
- `crit eval workbench check|bench|profile FOLDER` measures a kernel in a workbench folder crit's `crit kernels new`
  scaffolds, running the folder's harness (shipped here as `crit_eval/workbench/harness.py`) in the engine's Python:
  the kernel against its FP64 reference, repeatable and column invariant; its time and a yardstick provider's on
  inputs cycled past the L2 against the probe's floor (bench.json, a plan's yardstick evidence); the compiled kernels'
  registers, shared memory and spills, and Nsight Compute's sections with `--ncu`.

### Fixed

- `run`, `pin`, `ab` and `kernels` with `--adapter` start from the `configuration.json` packaged beside the adapter,
  the configuration `crit serve` opens the candidate with, and apply `--config` over it. Before, a package's adapter
  opened with its defaults, so `crit eval kernels` on a candidate's package profiled another engine than the one Eval
  measured.
- `prepare` encodes the parts of a render that follow other text (a long case's document and template tail, the
  long-prompt filler, the quality answers, the retrieval facts) as the whole render encodes them. Tokenizers that mark
  the start of their input (Metaspace with `prepend_scheme: "first"`, as SentencePiece-style Llama tokenizers ship)
  gave each part encoded on its own a word marker of its own, so a server rendering the frozen messages counted other
  tokens (Nanbeige4.3-33B: `agent-long` at 14,335 instead of 14,336, and Eval stopped). Byte-level tokenizers encode
  as before; data prepared for a start-marking tokenizer is prepared again, with its reference.

### Changed

- Protocol crit-eval-v0.3.0: quality mode `as_quantized` judges against the exact reference scores, each set's limits
  raised to four times the checkpoint's own quantization drift where that exceeds the mode's budget, at most to four
  times that budget (mean KLD 0.4, p99 4.0, PPL ratio 1.4; protocol `quality.allowance`), instead of against a
  second set of scores of the checkpoint run as quantized. One
  `crit eval reference` run now serves both modes: for a checkpoint that declares quantized input activations it
  scores the texts a second time with them quantized and keeps only how far that lands from the exact scores, per set
  and path (`reference/allowance.json`, carried by reference packages), so a checkpoint has one package and one
  set of scores. A checkpoint that declares none (weight-only schemes) has an empty allowance and runs no second
  pass; one that declares a form crit does not emulate (DeepSeek-V4-Flash W4A16-FP8's dynamic FP8 attention inputs in
  groups of 128) records the allowance as unsupported, and an as_quantized run of it says so. `crit eval reference --quality-mode` is accepted and ignored; the reference derives the
  allowance from an earlier crit-eval's `reference-as-quantized/` store without running again, and `crit eval fetch`
  removes that store. Results record `allowance` and `allowance_raised` per set, and status names the sets.

- A disturbed speed case's message names the engine as the likely cause when other processes kept fewer than 2 CPU
  cores busy (file-backed reads that miss the page cache, host threads, expert misses), and both causes otherwise.
  Before, it always blamed the device, and one engine's own n-gram reads cost a restart on an idle machine.
- A disturbed speed case names the device's free memory, and below 1 GiB says the engine's own memory may be the
  disturbance: under Windows' WDDM a device past its memory pages to host RAM and slows unevenly instead of failing,
  which Eval read as another process using the device (a Nanbeige4.3-33B candidate whose prefill temporaries passed
  32 GB, 45% between repetitions).
- The sampled suite's disturbance check reads an engine whose rounds draft a varying number of tokens at the median
  drafts per round: with `drafted` telemetry in three or more repetitions, each repetition's time per target pass is
  adjusted by a slope fitted over the repetitions (`timing.width_adjusted_rounds`). An adaptive budget that falls back
  to plain steps mixes 1-pass steps and wider rounds by each seed's acceptance, so its time per round followed the
  seed and Eval stopped it as a disturbed device (a Nanbeige4.3-33B candidate with DFlash2, 33% between seeds).
- An engine whose draft width varies is read round by round: with `drafted` (the drafts made in each round, from
  `generate()` or crit serve's `crit_telemetry`) beside `accepted`, a depth's acceptance counts only the rounds that
  drafted that deep, and a draft step's time divides by the drafts made. Before, every round counted as the widest
  draft, so a short round that kept all its drafts looked rejected beyond them and the width projections ran low.
- A lower-context case whose first token came later names where the time went: the engine's own first-token time and
  the time outside the engine at both contexts (`context.lower.cases[*].engine_ttft_ms`, `outside_engine_ms` and their
  `_at_required` values, from the engine's reported prefill time), so a failed `lower_context` gate says whether host
  or server time moved or the prefill did.
- Protocol crit-eval-v0.2.1 (same series: data and scores carry over): a set's prompt positions (`SET/prompt`) report
  their perplexity ratio and are judged by KLD mean and p99 only (protocol `quality.prompt_perplexity`). They predict
  the user's turn, where a chat model calls most tokens near-impossible, so the ratio follows rounding: the Qwen3.8-27B
  NVFP4 as_quantized reference scored again with its FP32 prompt in 4,096-token chunks lands at 0.68 on long-4096
  (TF32 reruns: 0.77 to 1.40 across the sets), and engines with less KLD than those reruns failed on it. Status takes a
  set's own limits for its share of the budget and its worst perplexity ratio from the sets that judge it.
- Status judges a stored result's quality again by today's rules: a result measured before crit-eval-v0.2.1 has its
  prompt sets judged without the perplexity ratio (each changed verdict says `rejudged`, and the gate names them), so
  a status rendered later, as replays do, gives the verdict a measurement today would. The prompt activations' evidence
  (which formats quality passes or rules out, the reachable limit) is priced again from that verdict.

## [0.2.0] - 2026-10-27

### Overview

crit-eval 0.2.0 starts protocol series crit-eval-v0.2: the `as_quantized` quality mode judges by a drift budget twice
`preserve`'s, measured from what 4-bit activation rounding alone moves, and every quality text is judged against the
reference's own spread. Reference packages are published on Hugging Face and fetched by default, and carry the spread
they were judged with. The package is grouped into `run`, `quality`, `limits`, `reports` and `architectures`, with
architecture-specific code in `architectures` alone. How a checkpoint stores its matrices is recognised by crit-core,
so crit-eval 0.2.0 needs crit-core 0.12.

### Added

- Adapters load as a module of a package of their own folder: code beside an adapter is imported relatively
  (`from .engine import Engine`), so `crit eval ab` loads two packages whose modules share a name; a second adapter
  whose absolute import names a module the first adapter's folder provided is refused instead of running the first
  one's code.
- docs/ADAPTER.md: a Python engine with the engine library's interface (`info`, `generate`, `score`, `close`) passes
  the function opening it to crit_core's stock adapter (`eval_engine(context, open_engine, defaults)`) and writes no
  adapter of its own.

### Changed

- JSON options take text or a file: `--config`, `--config-b`, `--quality-budget` and `--work`.
- The `crit_eval` package is grouped by what each module does: `crit_eval.run` (runner, adapters and servers,
  outcomes, deadlines, estimates, `ab`, `pin`, host), `crit_eval.quality` (prepare, reference, fixed texts,
  packages), `crit_eval.limits` (probe, ceiling, context, headroom, kernels, schemes, tensors), `crit_eval.reports`
  (metrics, status, and `compare`, formerly `report`) and `crit_eval.architectures` (the GGUF layouts per architecture
  and the indexer forms, the only architecture-specific code). Code importing `crit_eval.<module>` imports it from
  its subpackage; the `crit eval` commands are unchanged. The two largest modules are split by part: `run.runner`
  keeps `run` with the adapters, timing, speed, quality, context and history parts in `run.adapters`, `run.timing`,
  `run.speed`, `run.quality_checks`, `run.long_context` and `run.history`, and `quality.reference` keeps
  `StreamingReference` with its attention, checkpoint readers and prompt state in `quality.attention`,
  `quality.checkpoints` and `quality.prompt_state`.
- Protocol crit-eval-v0.2.0 (a new series: data prepared under 0.1.x is prepared again; reference scores carry over).
  The `as_quantized` quality mode judges by a drift budget twice `preserve`'s (`quality.mode_thresholds`: PPL ratio
  ≤ 1.10, mean KLD ≤ 0.10, p99 KLD ≤ 1.0): on Qwen3.8-27B NVFP4, 4-bit activation math swings prompt rows by a
  mean KLD of 0.045-0.08 (p99 0.5-1.4) under rounding alone, the preserve budget's size. `preserve` is unchanged.
- The reference's own spread (`quality.spread`) covers every quality text, not only those of at least 8,192
  tokens (`from_tokens` 0), so short sets are judged against it too; a spread stored under the old rule is not used
  until `crit eval reference` scores it again.
- Reference packages carry each store's `spread.json` (`crit eval pack`), so a fetched package judges by the same
  spread as data scored on the machine.
- Reference packages are published on Hugging Face
  ([crit-labs/crit-eval-references](https://huggingface.co/datasets/crit-labs/crit-eval-references)): when neither
  `--packages`, `eval_packages` nor a checkout's `reference-packages/` names a source, `crit eval fetch`, `crit eval
  run` and `crit run eval` fetch from there, and score the reference on the machine when it has no package for the
  checkout or cannot be reached.
- How a checkpoint stores each weight matrix is recognised by `crit_core.model.schemes` (from the crit-core release
  that ships it), the copy engines read too; `crit_eval.limits.schemes` keeps the decoders. No result changes: the
  recognition moved unchanged.
- crit-eval needs crit-core 0.12 (`crit-core>=0.12.0,<0.13`), the release that ships `crit_core.model.schemes`.

## [0.1.2] - 2026-10-26

### Added

- Quality modes (protocol crit-eval-v0.1.2; no score of crit-eval-v0.1.0 moves): `preserve`, the default, judges
  quality against the reference with exact activations as before; `as_quantized` against the checkpoint run as
  quantized, the reference with the activations quantized as its stored scheme declares (NVFP4 in groups of 16 with
  the stored global scale, FP8 per token or per tensor; `crit_eval.schemes.activations` and `quantize_activations`).
  `crit eval reference --quality-mode as_quantized` scores them into `reference-as-quantized/`, reference packages
  carry them, and `crit eval run --quality-mode as_quantized` judges against them; results record
  `requirements.quality_mode`. A checkpoint whose declared matrices are fused experts is refused in that mode.
- Status prices prefill and the first tokens at the quality mode's arithmetic: in `preserve` at the fastest 16-bit
  prompt activations (or a faster one quality shows passing), in `as_quantized` at the stored format. Goals and
  `kpis` carry these limits (`stored_ceiling`, `stored_floor_ms` keep the stored format's), so a quality-preserving
  engine is measured against what it can reach, and status names the mode and the trade once ("as_quantized would
  allow prefill 18,220 tok/s"). Results without a mode are read as `preserve`.

### Changed

- `crit eval kernels` classes weight-only GEMMs (`w4a16`, `marlin`) and crit's `stored_tile` projections as matmul
  by name, with the weight format the name gives (`fp4`, `e2m1`: nvfp4; `fp8`, `e4m3`: fp8). Each traced prefill
  lists its largest kernels classed other by name (`unclassed`), and the trace and `status --kernels` print them,
  so a rule can class them. Before, crit's own BF16-activation prompt GEMMs counted as other kernels, and
  matmul looked faster than its floor.
- `crit eval status --kernels` shows each matmul row's achieved TFLOPS and its floor at the engine's declared
  `prompt_activations` (also when matmul is one row of unknown format), and gives a matmul slower than that rate a
  second prefill gap, at the rate of the arithmetic the engine already uses. A matmul faster than its floor is
  flagged as kernels classed under other terms, and a trace without every prefill-scored case says which it lacks
  (`untraced`), since the gaps per term need them all.
- `crit eval status` names the prompt activation formats faster than the reachable limit that no quality evidence
  judges yet ("not judged by quality"), beside those it shows passing or rules out.

## [0.1.1] - 2026-10-26

### Fixed

- crit-eval imports on Python 3.11 again: a status line's f-string reused its own quotes inside a replacement
  field, which only Python 3.12 parses. The protocol stays crit-eval-v0.1.0.

## [0.1.0] - 2026-10-26

### Added

- `crit-eval probe` measures the raw tensor-core rates beside cuBLASLt's GEMMs (`mma_tflops`: BF16 and FP16 into
  FP32, FP16 into FP16, FP8, and on sm_120a NVFP4 and FP4 times FP8), building the probe for the device's own
  architecture. On an RTX 5090 cuBLASLt's BF16 GEMM reaches 185 to 215 TFLOPS where the BF16 tensor cores run 251,
  and FP16 accumulation runs 499.
- Prefill and TTFT ceilings by prompt activation format (`headroom.activations`): the
  floors again with every quantized matrix group's prompt GEMMs at BF16, FP16 accumulation, FP8 and the stored
  format, and at the engine's own `prompt_activations` when its adapter declares them. The quality gate on the prompt
  paths (this result's and a same-model baseline's) shows them passing or rules them out, and `status` names the
  fastest shown passing as the reachable limit next to the stored-format one, with a prefill gap of its own.
- A result records the model arithmetic it was priced on (`ceiling`). `crit eval status --device` prices prefill and
  time to first token with a newer probe, `--data` with the arithmetic of the data an older result was measured on.
- crit serve's `engine_facts` may carry `prompt_activations`; crit-eval reads it.
- Free device memory at the required context (`context.device_memory`): after the
  engine loads and after the long-context curve, the least of them beside the capacity gate in `status`, and its
  change against a baseline.
- Draft and verify apart: `status --kernels` splits a speculative engine's rounds into
  verify pass and draft steps from the trace's kernels classed `draft`, when the engine reports no `verify_ms` and
  `draft_ms`, and gives their gaps apart. An adapter's `wider_draft` opens one more engine at a wider draft width for
  its acceptance, so the width projections go past the built width.
- Sampled decode noise (`sampled_speed.adaptive`): every sampled case reports its relative
  standard error, its repetitions and the repetitions a 3% target would take, and `status` prints the largest.
  `crit eval run --adaptive-sampled` repeats a case at further seeds until its error reaches the target or 9
  repetitions (the default).
- Drift attribution (`quality.attribution`): `crit eval run --attribute-drift` scores
  quality again on an engine per adapter-declared `exact_variants` (one matrix group or arithmetic choice exact) and
  reports each variant's budget used and share of the full engine's per set; `status` prints the shares on the worst
  set.
- Each quality set and path reports `budget_spread` (`quality.position_spread`): its share of
  the drift budget over 200 block-bootstrap resamples of its positions (blocks of 64), as the 5th, 50th and 95th
  percentiles, and `status` prints the worst set's beside its share. Reported, not judged.
- `crit eval run --adapter A --only quality` scores the quality texts in process when the adapter's engine has
  `score()` (`quality.development`): judged as a served engine's, recorded as
  `quality.evidence` `development`, reported by status as development evidence, and never a gate result.
- The time to first token by part: speed samples keep the engine's own `prefill_ms` and `first_token_ms` (an
  adapter's `generate`, crit serve's streamed telemetry), `headroom.ttft` each case's medians with
  `outside_engine_ms`, the rest of the measured time (server, tokenizer, HTTP, scheduling), and `status` prints them
  per case, with a kernel trace's GPU and host split of a fresh first token under `--kernels`.
- `crit eval status --kernels kernels.json` joins a kernel trace to the prefill floor: per traced case, the GPU time of
  each floor term (matmul per stored weight format, attention, recurrent, other kernels, draft work, and the host's
  share of the first token) against its floor, and a prefill gap per term. `kernel_work` rules take a `term` and a
  `format`; kernels no rule classes are classed by name, and the report says how much. `crit eval kernels --work`
  puts rules ahead of the adapter's own.
- `crit-eval probe` measures the whole machine: device-to-host transfer rates beside host-to-device, host memory
  read, write and copy bandwidth (every hardware thread, and read on one) and CPU FP32 throughput (every hardware
  thread and one, AVX-512 or AVX2). A result's `device` carries them with the GPU's rates and the PCIe curves.
- A result records `crit_eval_version`, the `model` it measured (name, Hugging Face repository and revision when the
  path shows them, format, architectures, quantization) and its `reference`: the reference that computed the
  quality scores and the package they were fetched from.

### Changed

- The sampled speed suite repeats a case whose three seeds leave its relative standard error above 3% at further
  seeds, up to 9 repetitions (`sampled_speed.adaptive`), which moves the sampled decode score against crit-eval-v8.
  `crit eval run --no-adaptive-sampled` keeps the seeds alone (an override the result records), and a sampled decode
  compares only with one measured the same way.
- The prefill, TTFT and kernel-profile floors take each format's best probed rate, the larger of its cuBLASLt GEMM rate
  and its raw tensor-core rate, and `status` names the rate and its source beside the prefill ceiling
  (`headroom.rates`); a ceiling can rise.
- A result's KPIs (`status.kpis`) are named for what they measure: `decode_sampled` (the headline decode, at the
  model's own sampling) and `decode_greedy` instead of `decode` and `greedy_decode`, and `perplexity` and
  `kl_divergence` instead of one `quality`, each with its worst set against its limit. crit reads both namings.
- crit-eval moved out of [crit](https://github.com/crit-labs/crit) into this repository. Its protocol is now
  versioned as crit-eval is: crit-eval-v0.1.0 follows crit-eval-v8 with the changes above, and data prepared for v8
  is prepared again (reference scores carry over). The suite, protocol,
  probes and examples live inside the `crit_eval` package (installed with it), the `crit-eval` command runs what
  `crit eval` runs, and crit-eval depends on crit-core (0.10) alone. Earlier changes are in crit's CHANGELOG.

### Fixed

- `crit eval kernels` traces each case's prefill on a fresh prompt: a warmup on a prompt of the same length, then a
  request of one output token on the case's prompt with its first token changed to one no earlier request began
  with (no prompt cache serves any of it), then the whole request for its decode. The warmup on the same prompt let
  a prompt cache serve the traced request, and splitting one request at its first delivered token counted a
  speculative engine's first verify and draft kernels as prefill. Each case's prefill also reports its first-token
  time and the GPU's busy time in it.
- `crit eval kernels` takes its phase marks on CUPTI's clock (the tracer exports `crit_ktrace_timestamp`): the host
  clock drifted against it far enough under WSL to count a warmup's decode kernels as the next prefill's (short
  cases showed decode GEMVs instead of prompt GEMMs).

[Unreleased]: https://github.com/crit-labs/crit-eval/compare/v0.7.3...HEAD
[0.7.3]: https://github.com/crit-labs/crit-eval/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/crit-labs/crit-eval/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/crit-labs/crit-eval/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/crit-labs/crit-eval/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/crit-labs/crit-eval/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/crit-labs/crit-eval/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/crit-labs/crit-eval/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/crit-labs/crit-eval/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/crit-labs/crit-eval/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/crit-labs/crit-eval/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/crit-labs/crit-eval/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/crit-labs/crit-eval/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/crit-labs/crit-eval/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/crit-labs/crit-eval/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/crit-labs/crit-eval/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/crit-labs/crit-eval/compare/46c7757...v0.1.1
[0.1.0]: https://github.com/crit-labs/crit-eval/releases/tag/v0.1.0
