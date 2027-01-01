"""The model's arithmetic per token, for the prefill floor, its weight bytes, for the memory
floor of a short prompt, and its KV bytes per token, for the decode floor at long context. Counted once from the weight headers and config when the
suite is prepared, so every engine evaluated against one data directory gets the same ceiling.

Prefill is compute bound. Its floor for a prompt of N tokens is

    matmul      N x sum over weight formats of FLOPs per token / that format's GEMM rate
    attention   N(N+1)/2 query-key pairs x FLOPs per pair / the BF16 rate
    recurrent   N x linear-attention FLOPs per token / the BF16 rate (chunked form, approximate)

A projection weight of R x K elements costs 2RK FLOPs per token at the rate of the format it is stored in
(crit_eval.limits.schemes): BF16/F16/F32 (bf16), FP8 (fp8), NVFP4 (nvfp4), weight-only integer codes (AWQ, GPTQ,
MLX, bitsandbytes NF4, compressed-tensors pack-quantized: bf16, as engines widen them for the GEMM) and 8-bit
integer weights with per-row scales (bitsandbytes LLM.int8, compressed-tensors int-quantized: fp8, the int8 rate).
A token multiplies only the experts its layers route it to, so a routed expert's matrix counts by the share of a
layer's experts one token uses (expert_share).
A GGUF's ggml block types
count at the fp8 rate (engines multiply their integer codes on 8-bit tensor cores, which run int8 and FP8 at
the same rate), its MXFP4 and NVFP4 at the nvfp4 rate and its F32/F16/BF16 at bf16. Embedding tables
(gathered), vision towers, norms, convolutions and the output head (one row of logits per
prompt) are left out. Engines may compute in other formats; the floor uses the stored ones, and
prefill_floor_ms prices the quantized matrices with other prompt activations on request (ACTIVATIONS:
BF16, FP16 accumulation, FP8), and the 16-bit ones re-encoded to FP8 (W8A8 at the FP8 rate, REENCODED), as
crit_eval.limits.headroom.activation_ceilings reports them.

Time to first token cannot beat either floor: the prompt's arithmetic, or reading the weights
once (language-model tensors and the output head, not embeddings, vision or draft layers)
plus writing the prompt's KV, at the device bandwidth.
"""
import math
import os

from crit_core.model import open_model, parse_model_config
from crit_models.config import architecture
from crit_core.model.gguf import TYPE_BY_NAME, TensorInfo as GgufTensor

from .schemes import PRIMARY, quantization_of, refuse_unread, stored
from .tiers import prompt_host
from .tensors import tensor_role


def _source(model):
    # A model path that does not exist reads as a model without files, as a folder without them does.
    return open_model(model) if os.path.lexists(model) else None


def model_config(model):
    """The model's config.json read with Core's rules (crit_core.model.ModelSource.config: the folder's own, or the
    one a GGUF's metadata derives; an empty config when the model has none) and its mechanisms with crit Models'
    (crit_models.config.architecture: layer kinds, experts, latent attention, recurrent state, the KV a token adds).
    Rules read the text section (`text_config` over the root)."""
    source = _source(model)
    return architecture(source.config() if source else parse_model_config({}))


def canvas_tokens(config):
    """The tokens a model that writes canvases computes together in a pass (its config's canvas_length); None for one
    that decodes token after token."""
    value = config.get("canvas_length")
    return value if type(value) is int and value > 0 else None


def expert_share(config):
    """The share of a layer's routed experts one token uses (experts_per_token of the experts, taken as equally sized),
    0.0 for a model that states no routing: its experts then add nothing to a floor, which stays one."""
    moe = config.moe
    return min(1.0, moe.experts_per_token / moe.experts) if moe and moe.experts and moe.experts_per_token else 0.0


def weight_files(model, drafts=False):
    """The weight files of the model (a folder or a weight file, crit_core.model.open_model) with the draft blocks
    their tensors' roles need: (files, draft_blocks). Without `drafts`, draft-layer files are left out; with it,
    those beside the checkpoint join it. ([], no blocks) for a folder without weights."""
    source = _source(model)
    return (list(source.weight_files(drafts)), source.draft_blocks) if source else ([], frozenset())


def weight_shards(model, drafts=False):
    """The safetensors files of the model, validated by crit_core.model (weight_files of a safetensors model);
    [] for any other model."""
    source = _source(model)
    return list(source.weight_files(drafts)) if source and source.format == "safetensors" else []


def _read(role):
    # A pass of the language model reads its layers, experts and head; embedding rows are gathered.
    return role.kind in ("layer", "expert", "head") and not role.draft


def weight_bytes(tensors, file_name="", draft_blocks=()):
    """Bytes of the tensors one forward pass reads (crit_eval.limits.tensors: layers, experts and the output head, not
    embeddings, other modalities or draft layers). tensors: {name: crit_core.model.TensorInfo} of one file."""
    return sum(t.nbytes for name, t in tensors.items() if _read(tensor_role(name, file_name, draft_blocks)))


def _ggml_format(dtype):
    """A GGUF tensor's GEMM rate key (see the module docstring); None for the integer types."""
    if dtype in ("F32", "F16", "BF16"):
        return "bf16"
    if dtype in ("MXFP4", "NVFP4"):
        return "nvfp4"
    return "fp8" if TYPE_BY_NAME[dtype].quantized else None


def matmul_flops(tensors, file_name="", draft_blocks=(), quantization=None):
    """FLOPs per token by stored weight format, and how many matrices each format has, over one file's
    {name: TensorInfo}. The output head is left out (one row of logits per prompt). A 3-D expert tensor counts as
    one matrix per expert, as the per-expert matrices of a checkpoint that stores them apart do. quantization: the
    config's quantization_config (or MLX's quantization), which names the scheme of packed integer weights
    (crit_eval.limits.schemes)."""
    flops, matrices, seen = {}, {}, set()
    for name, tensor in tensors.items():
        role = tensor_role(name, file_name, draft_blocks)
        stacked = len(tensor.shape) == 3 and role.kind == "expert"
        if not _read(role) or role.kind == "head":
            continue
        count = tensor.shape[0] if stacked else 1
        if isinstance(tensor, GgufTensor):
            if "conv" in name or (len(tensor.shape) != 2 and not stacked):   # GGUF squeezes conv kernels to 2-D
                continue
            fmt = _ggml_format(tensor.dtype) if name.endswith(".weight") else None
            elements = math.prod(tensor.shape)
        else:
            base = next((name[:-len(suffix)] for suffix in PRIMARY if name.endswith(suffix)), None)
            if base is None and stacked and tensor.dtype.startswith(("F", "BF")):   # a stacked parameter, no module's weight
                base = name
                found = stored({name + ".weight": tensor}, name, None)
            else:
                found = None if base is None or base in seen else stored(tensors, base, quantization)
            # Plain and FP8 weights of other ranks are norms, biases and convolution kernels, not matrices.
            if found is None or (found[0] in ("plain", "fp8") and len(tensor.shape) != 2 and not stacked):
                continue
            seen.add(base)
            _, fmt, elements = found
        if fmt:
            flops[fmt] = flops.get(fmt, 0) + 2 * elements
            matrices[fmt] = matrices.get(fmt, 0) + count
    return flops, matrices


def draft_steps(width, drafts_per_pass=1):
    """The draft steps of a round of `width` drafts: one a draft, or one for each drafts_per_pass of them (the engine
    fact: what one pass of its drafter yields, a block drafter's whole block)."""
    return -(-int(width) // max(1, int(drafts_per_pass)))


def summed(*counts):
    """{key: sum} over dicts of counts."""
    out = {}
    for found in counts:
        for key, value in found.items():
            out[key] = out.get(key, 0) + value
    return out


def matmul_flops_by_role(tensors, file_name="", draft_blocks=(), quantization=None):
    """matmul_flops of one file's tensors apart by role: (the matrices every token multiplies, the routed experts' as
    if a token multiplied every expert, how many matrices each format has). A token multiplies expert_share of the
    second."""
    experts = {name: tensor for name, tensor in tensors.items()
               if tensor_role(name, file_name, draft_blocks).kind == "expert"}
    dense = {name: tensor for name, tensor in tensors.items() if name not in experts}
    (every, matrices), (routed, more) = (matmul_flops(found, file_name, draft_blocks, quantization)
                                         for found in (dense, experts))
    return every, routed, summed(matrices, more)


def model_ceiling(model):
    """Per-token arithmetic and KV bytes of the model, or None for a model without weight files.
    `matmul_flops_per_token` counts what one token multiplies: every dense matrix and expert_share of the routed
    experts'. `matmul_flops_stored` counts every stored matrix once, the arithmetic behind `weight_bytes` (the memory
    tiers' FLOPs per weight byte)."""
    shards, drafts = weight_files(model)
    if not shards:
        return None
    config = model_config(model)
    quantization = quantization_of(config)
    dense, experts, matrices, read = {}, {}, {}, 0
    for shard in shards:
        tensors = {tensor.name: tensor for tensor in shard.tensors}
        refuse_unread(quantization, tensors)
        read += weight_bytes(tensors, shard.path.name, drafts)
        every, routed, count = matmul_flops_by_role(tensors, shard.path.name, drafts, quantization)
        dense, experts, matrices = summed(dense, every), summed(experts, routed), summed(matrices, count)
    share = expert_share(config)
    used = summed(dense, {key: round(value * share) for key, value in experts.items()})
    shape = config.attention_shape()
    out = {"matmul_flops_per_token": {key: value for key, value in used.items() if value},
           "matmul_flops_stored": summed(dense, experts), "expert_share": share if experts else None,
           "matrices": matrices, "weight_bytes": read,
           "attention_layers": None, "attention_flops_per_pair": None, "kv_bytes_per_token": None,
           "recurrent_flops_per_token": 0}
    if shape:
        full, heads, head_dim, _ = shape
        # Scores (QK^T) and weighted values (PV): 2 x 2 x heads x head_dim FLOPs per query-key pair. The cache is
        # Core's count of what a token caches (one tensor where keys are values), in BF16.
        out.update(attention_layers=full, attention_flops_per_pair=4 * heads * head_dim * full,
                   kv_bytes_per_token=(config.kv_elements_per_token() or 0) * 2)
    canvas = canvas_tokens(config)
    if canvas:
        out["canvas_length"] = canvas
    linear = config.layer_types.count("linear_attention")
    attention = config.linear
    hv, dk, dv = ((attention.num_value_heads, attention.key_head_dim, attention.value_head_dim) if attention
                  else (None, None, None))
    if linear and hv and dk and dv:
        chunk = 64  # chunked gated delta rule: state read/update plus intra-chunk scores and values
        out["recurrent_flops_per_token"] = linear * hv * (4 * dk * dv + 2 * chunk * (dk + dv))
    return out


# What a limit leaves out for a model with routed experts whose config does not say how many of them a token uses.
UNROUTED = "the experts a token uses (the config states no routing): the limit leaves the routed experts' arithmetic out"
RATE_SOURCES = (("tflops", "cuBLASLt GEMM"), ("mma_tflops", "raw MMA"))
# The GEMM library each backend's probe times; its raw rates are the backend's matrix instructions.
GEMM_LIBRARIES = {"cuda": "cuBLASLt GEMM", "hip": "hipBLASLt GEMM", "metal": "MPS GEMM", "vulkan": "cooperative-matrix GEMM"}
# Rate keys whose matrix units a CUDA device has from a compute capability on: E4M3 MMA from 8.9, the block-scaled FP4
# MMA on 10.x and 12.x (sm_100a, sm_120a, sm_121a), not on 9.0 or 11.x. Probes of other backends list the formats
# their device lacks themselves (unsupported_formats).
CUDA_FORMATS = {"fp8": lambda cc: cc >= (8, 9), "nvfp4": lambda cc: cc[0] in (10, 12),
                "fp4_fp8": lambda cc: cc[0] in (10, 12)}
WIDENED = "BF16 rate (no matrix units for this format)"


def device_backend(device):
    """The device API a `crit eval probe` result measured: its backend, cuda for a probe from before backends."""
    return (device or {}).get("backend") or "cuda"


def unsupported_formats(device):
    """Rate keys the probed device has no matrix units for: the probe's unsupported_formats, or for a CUDA probe that
    does not list them, those its compute capability lacks (CUDA_FORMATS). [] when it cannot tell."""
    device = device or {}
    if device.get("unsupported_formats") is not None:
        return list(device["unsupported_formats"])
    if device_backend(device) != "cuda":
        return []
    try:
        cc = tuple(int(part) for part in str(device.get("compute_capability")).split("."))[:2]
    except ValueError:
        return []
    return [key for key, has in CUDA_FORMATS.items() if len(cc) == 2 and not has(cc)]


def best_rates(device):
    """The best achievable TFLOPS per format of a `crit eval probe` result, and what achieved each: {key: tflops} and
    {key: "cuBLASLt GEMM", "raw MMA" or WIDENED}. cuBLASLt's GEMMs (bf16, fp8, nvfp4) are not every device's best
    kernels (an RTX 5090's BF16 GEMM reaches 185 TFLOPS where its BF16 tensor cores run 252), so each format takes the
    larger of its GEMM rate and its raw tensor-core rate (bf16, fp16, fp16_acc, fp8, nvfp4, fp4_fp8). A probe from
    before the raw rates has GEMM rates alone. A format the device has no matrix units for (unsupported_formats: FP8 on
    an RTX 3090, FP4 on an RTX 4090 or most AMD and Apple GPUs) is priced at the BF16 rate, as engines there widen its
    weights to 16 bits for the GEMM; a format merely missing from an old probe stays unpriced."""
    rates, sources = {}, {}
    library = GEMM_LIBRARIES.get(device_backend(device), RATE_SOURCES[0][1])
    for key, source in RATE_SOURCES:
        for name, value in ((device or {}).get(key) or {}).items():
            if value and value > rates.get(name, 0):
                rates[name], sources[name] = value, library if key == "tflops" else source
    if rates.get("bf16"):
        for name in unsupported_formats(device):
            if not rates.get(name):
                rates[name], sources[name] = rates["bf16"], WIDENED
    return rates, sources


# The activation formats a quantized matrix's prompt GEMM can take, and the rates (crit_eval.limits.probe keys) each runs at
# for each stored weight format, the best available one counting: BF16 activations on BF16 tensor cores with FP32
# accumulation, FP16 activations accumulating in FP16, FP8 activations (FP4 weights times FP8 through kind::f8f6f4, or
# widened to FP8), the stored format itself (W8A8, W4A4), and pairs: each activation row as the sum of two in the stored
# format, so every weight multiplies twice (PASSES). Weights stored in BF16 stay at the BF16 rate unless
# re-encoded: their matrices (DENSE) take FP8 only as REENCODED, weights and activations in E4M3 (W8A8).
ACTIVATIONS = {"bf16": {"fp8": ("bf16",), "nvfp4": ("bf16",)},
               "fp16_acc": {"fp8": ("fp16_acc",), "nvfp4": ("fp16_acc",)},
               "fp8": {"fp8": ("fp8",), "nvfp4": ("fp4_fp8", "fp8"), "bf16": ("fp8",)},
               "stored": {"fp8": ("fp8",), "nvfp4": ("nvfp4",)},
               "pair": {"fp8": ("fp8",), "nvfp4": ("nvfp4",)}}
PASSES = {"pair": 2}   # how often such an activation multiplies the weights, where it is not once
QUANTIZED = ("fp8", "nvfp4")
DENSE = "bf16"   # the matmul_flops_per_token key of the matrices stored in 16 bits
REENCODED = {DENSE: {"fp8": 1.0}}   # those matrices re-encoded to FP8 rows (W8A8), as activation shares


def quantized_formats(ceiling):
    """The quantized stored formats whose matrices the model's prompt GEMMs multiply (fp8, nvfp4)."""
    return [f for f in QUANTIZED if ((ceiling or {}).get("matmul_flops_per_token") or {}).get(f)]


def has_dense(ceiling):
    """Whether the model's prompt GEMMs multiply matrices stored in 16 bits (DENSE), which REENCODED prices in FP8."""
    return bool(((ceiling or {}).get("matmul_flops_per_token") or {}).get(DENSE))


def activation_shares(activations, formats):
    """{stored format: {activation: share}} from an engine's prompt_activations: one activation for every quantized
    format ("fp16_acc"), one per format ({"nvfp4": "fp16_acc", "fp8": "fp8"}) or shares of a format's FLOPs
    ({"nvfp4": {"fp16_acc": 0.93, "bf16": 0.07}}); None when it names no format of `formats` or an activation that is
    not one of ACTIVATIONS. A format it leaves out keeps its stored activations."""
    if isinstance(activations, str):
        activations = {f: activations for f in formats}
    if not isinstance(activations, dict):
        return None
    shares = {}
    for f in formats:
        value = activations.get(f, "stored")
        value = {value: 1.0} if isinstance(value, str) else value
        if (not isinstance(value, dict) or not value or any(k not in ACTIVATIONS for k in value)
                or any(not isinstance(v, (int, float)) or v < 0 for v in value.values())):
            return None
        total = sum(value.values())
        if total <= 0:
            return None
        shares[f] = {k: v / total for k, v in value.items()}
    return shares if any(f in activations for f in formats) else None


def matmul_rate(tflops, stored, activation=None):
    """(TFLOPS, rate key) a stored format's matrices multiply at with the given activation (ACTIVATIONS; None: the
    stored format's own), the best of the activation's rates; (None, the keys tried) when none was probed."""
    keys = ACTIVATIONS[activation].get(stored, (stored,)) if activation else (stored,)
    found = [(tflops[key] / PASSES.get(activation, 1), key) for key in keys if (tflops or {}).get(key)]
    return max(found) if found else (None, keys)


def prefill_floor_ms(ceiling, tflops, prompt_tokens, activations=None, cached_tokens=0):
    """Floor of one prefill in ms with its parts (matmul_by_format: each stored format's matmul ms), or (None,
    missing rates). activations: {stored format: {activation: share}} (activation_shares) for the quantized
    formats' prompt GEMMs; without it each format multiplies at its own rate. cached_tokens: the prompt's leading
    tokens a prompt cache holds (a follow-up turn's earlier turns): only the tokens after them are computed, each
    attending the cached ones too."""
    if not ceiling or not tflops:
        return None, ["device GEMM rates (--device)"] if not tflops else ["model arithmetic (re-run prepare)"]
    cached = min(max(0, int(cached_tokens or 0)), prompt_tokens)
    missing, by_format, n = [], {}, prompt_tokens - cached
    for f, flops in ceiling["matmul_flops_per_token"].items():
        ms = 0.0
        for activation, share in ((activations or {}).get(f) or {None: 1.0}).items():
            rate, key = matmul_rate(tflops, f, activation)
            if rate is None:
                missing += [k for k in key if k not in missing]
                continue
            ms += share * n * flops / (rate * 1e12) * 1000
        by_format[f] = ms
    if not tflops.get("bf16"):
        missing.append("bf16")
    if missing:
        return None, [f"{f} GEMM rate" for f in sorted(set(missing))]
    matmul = sum(by_format.values())
    pairs = n * cached + n * (n + 1) / 2
    # Attention at the faster of the BF16 and FP8 rates: engines run Q K^T and P V on FP8 tensor cores within
    # the quality budget, so a BF16-only floor is one they beat.
    attention_rate = max(tflops["bf16"], tflops.get("fp8") or 0)
    attention = pairs * (ceiling.get("attention_flops_per_pair") or 0) / (attention_rate * 1e12) * 1000
    recurrent = n * (ceiling.get("recurrent_flops_per_token") or 0) / (tflops["bf16"] * 1e12) * 1000
    compute = matmul + attention + recurrent
    out = {"matmul_ms": matmul, "attention_ms": attention, "recurrent_ms": recurrent, "total_ms": compute,
           "matmul_by_format": by_format}
    # Weights off the device (ceiling's tiers, protocol headroom.tiers): the prompt also moves them, alongside its
    # arithmetic, and takes the longer of the two.
    tiers = ceiling.get("tiers")
    host = prompt_host(tiers, n, tiers["engine_hit_rate"], tiers["engine_hit_rate_source"]) if tiers else None
    if host:
        out.update(compute_ms=compute, host=host, total_ms=max(compute, host["host_ms"]),
                   bound="host" if host["host_ms"] > compute else "compute")
    return out, []


def canvas_floor_ms(ceiling, tflops, context):
    """The compute floor in ms of a pass over a canvas after `context` tokens (protocol canvases): the canvas's tokens
    multiply as a prompt's do, each attending what is before the canvas (of the canvas itself half is counted, as of a
    prompt, and its logits are left out: a floor). None for a model that writes no canvases, or without its rates."""
    length = (ceiling or {}).get("canvas_length")
    if not length:
        return None
    found, _ = prefill_floor_ms({key: value for key, value in ceiling.items() if key != "tiers"}, tflops,
                                int(context) + length, cached_tokens=int(context))
    return found and found["total_ms"]


def ttft_floor_ms(ceiling, tflops, bandwidth_gbs, prompt_tokens, bytes_per_pass=None, activations=None,
                  kv_bytes_per_token=None, cached_tokens=0):
    """Floor of the time to first token: the larger of the prompt's compute floor (with the quantized formats'
    activations, prefill_floor_ms) and one read of the weights (bytes_per_pass when the adapter declares it) plus the
    prompt's KV writes at the engine's kv_bytes_per_token. Without that count the KV writes are left out, still a floor:
    the model's geometry does not say the precision the engine stores its KV at (the callers ask for it, headroom
    KV_BYTES). With the ceiling's tiers (protocol headroom.tiers) the weights off the device are read from host memory
    instead, on their faster path (tiers.prompt_host), and the floor takes the longest of the three. cached_tokens:
    the prompt's leading tokens a prompt cache holds: the compute floor is the other tokens' (prefill_floor_ms), and
    the KV bytes stay the whole prompt's, the cached tokens' read where the others' are written."""
    compute, missing = prefill_floor_ms(ceiling, tflops, prompt_tokens, activations, cached_tokens)
    weights = bytes_per_pass or (ceiling or {}).get("weight_bytes")
    if not weights or not bandwidth_gbs:
        missing = missing + ["device bandwidth (--device)" if not bandwidth_gbs else "model weight bytes (re-run prepare)"]
    if missing:
        return None, missing
    host = compute.get("host")
    arithmetic = compute.get("compute_ms", compute["total_ms"])
    on_device = max(0, weights - host["host_bytes"]) if host else weights
    memory = (on_device + (kv_bytes_per_token or 0) * prompt_tokens) / (bandwidth_gbs * 1e9) * 1000
    parts = {"compute": arithmetic, "memory": memory, **({"host": host["host_ms"]} if host else {})}
    bound = max(parts, key=parts.get)
    return {"compute_ms": arithmetic, "memory_ms": memory, **({"host_ms": host["host_ms"], "host": host} if host else {}),
            "total_ms": parts[bound], "bound": bound}, []
