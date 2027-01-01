"""The quality reference: `crit eval reference --model DIR --data DIR`.

The reference is the checkpoint the data was prepared from, the one the user chose. It runs the model's official
Hugging Face `transformers` modeling code with FP32 activations and the stored weights dequantized exactly to FP32.
Decoder layers are streamed onto the GPU one at a time, so a model larger than device memory still runs; each layer's
stored bytes are read in large reads while the previous layer runs and reach the GPU in one transfer, where they are
dequantized. It scores every position of the prepared quality texts (protocol quality: each conversation's prompt
followed by its written answer) teacher-forced, once per model, suite and reference version, and stores each
position's target log-probability and top-k under the data (score_data, crit_eval.quality.fixed); every engine's scores of
the same texts are judged against them. The conversations use eager attention with the masks the modeling code
builds; the long texts the same FP32 arithmetic in blocks of query rows (chunked_attention), with boolean masks only
where the modeling code requires one (sdpa's mask rules), since a 32K-token float mask and score matrix would not
fit; attention with sinks, which has no sdpa form, takes eager's additive masks instead (chunked_sink_attention).
It needs the device to itself: stop the engine's server first.

The model's own forward drives every pass, so whatever its text model does before, between and after the decoder
layers (embedding scales, repeated residual streams, per-layer inputs, position ids, masks, a final norm or mixer)
is its own code. A pass first records the arguments the forward hands each decoder layer, without running it; then
each layer is loaded once and run for every sequence; finally the forward runs again with the last layer's output,
so its own tail produces the hidden states the head scores. That needs a forward that calls each decoder layer once,
in order, on the previous layer's output (checked, on a two-token probe). A forward that does not (a span of layers
run again, its block states mixed into later layers' inputs) drives every text itself instead, in chunks that resume
the cache it builds, each decoder layer loaded when it is called and kept while the device has room (CALLED_FREE_SHARE);
the identity records it (layers: called). Mixture-of-experts layers use transformers' eager experts loop.

A text runs in chunks of PROMPT_CHUNK tokens that resume the transformers Cache the forward builds, kept per decoder
layer in FP32 scratch files (PromptState) until the text is scored. All chunks run layer-major (_layer_major): each
layer, once loaded, runs every chunk it can, a chunk once the layers whose cache state its forward reads have run
the chunks before it; reads of cache state the chunk-major order (each chunk a round through every layer) would hold
otherwise make the texts run that way, and a model whose cache cannot be resumed runs each text whole.

Checkpoint keys reach the modeling code's parameter names through transformers' own conversion mapping for the
model type (transformers.conversion_mapping): renamings, prefixes and converters such as per-expert matrices merged
into fused expert tensors or a sharded table concatenated. Each source matrix is decoded on its own first, unless the
checkpoint stores the scales of the converted tensor itself (one scale for a table stored in shards), in which case
the stored parts are joined before decoding. Embedding tables are never materialized: a lookup reads only the bytes
of the rows it needs, by parallel reads (Checkpoint.rows_many), and decodes those (plain, FP8 and NVFP4 storage, and
every GGUF block type: GgufCheckpoint.row_source; other schemes decode the table once on the CPU). Tensors outside the
text model (vision towers, draft layers) are never read.

Supported stored formats: safetensors, PyTorch state dicts and ONNX graphs (crit_core.model.open_model), their
weights unquantized or in any scheme of crit_eval.limits.schemes (FP8, NVFP4, compressed-tensors int, AWQ, GPTQ, MLX,
bitsandbytes, ONNX Runtime's MatMulNBits), each decoded to exactly the FP32 values its own library produces.
A GGUF (a lone .gguf, a split set or a folder holding one) is read through crit_eval.architectures.gguf_layout:
every block type gguf-py decodes, with GGUF's reference converter layout undone per architecture, and the
config.json its metadata derives (crit_core.model.gguf_files, by crit_eval.architectures.gguf_config's rules) unless
its folder has the base model's.
Requires torch, transformers and safetensors, gguf for a GGUF and numpy for ONNX. This is the slow, trusted path,
run once per prepared data.

Both quality modes (protocol quality.modes) judge against these scores: the checkpoint's stored weights, exact
activations, whatever format the checkpoint stores. The allowance (protocol quality.allowance, by default): when the
checkpoint declares quantized input activations, the same run scores the texts once more with the activations
quantized as the checkpoint's own inference does: every matrix (and the output head) whose stored scheme declares
input activations (crit_eval.limits.schemes.activations: NVFP4 in groups of 16 with the stored global scale, FP8 per
token or per tensor) multiplies its inputs quantized and dequantized in FP32, the weights as in the exact pass. The KV
cache and every other operation stay exact. Only how far that run lands from the stored scores is kept, per set and
path (store_allowance, fixed.ALLOWANCE): what the declared format itself costs, which speed judges by. That pass
is the one place the reference quantizes activations (StreamingReference declared_activations). Fused experts (MergeModulelist, then Concatenate
along the output rows) quantize each expert matrix's input with that matrix's own declared scale (_FusedInputs). A
matrix with declared activations that the modeling code multiplies any other way is refused rather than left exact.

The 16-bit baseline (protocol quality.baseline, by default; store_baseline): the same texts, chunks and order scored
once more by this code path in the checkpoint's own 16-bit dtype (sixteen_bit_dtype: its config's dtype, bfloat16 or float16, else its stored tensors'): every
weight decoded as in the exact pass, then held in that dtype, the embeddings, activations, residual stream, KV and
attention scores in it through the official forward, the head a 16-bit product accumulated and output in FP32
(StreamingReference dtype). How far that run lands from the stored scores is kept per set and path with its
block-bootstrap resamples (fixed.BASELINE): how much of a limit a plain 16-bit engine of this model already uses.
Reported beside every run's sets, never judged.

The canaries (protocol quality.canaries, on request; store_canaries): deliberately broken forwards, each a general
hook on the official forward that names no model (StreamingReference canary, CANARIES), scored on the same texts in
FP32 and kept like the baseline (fixed.CANARIES). A run reports which of them its own limits would pass: a canary that
passes means the limits are too loose for this model. Reported, never judged.
"""
import hashlib
import json
import math
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

from .. import EVAL_DIR, load_json
from ..architectures.indexers import FORM_VERSIONS, exact_forms
from .prepare import PREPARED, model_identity, prepared_template
from .fixed import STORE
from ..limits.schemes import PRIMARY, SchemeError
from .attention import CHUNKED, CHUNKED_SINKS, _sink_attention, chunked_attention, chunked_sink_attention
from .checkpoints import (STAGE_LIMIT, TORCH_DTYPES, TensorCheckpoint, _Substituted, _model_config, _stored_tensor,
                          _text_section, HEAD_TAKEN_OUT, build_skeleton, canvas_length, open_checkpoint)
from .prompt_state import (PROMPT_CHUNK, CacheUnsupported, PromptState, _Job, _OrderUnsafe, _Own, _Pass, _Prompt,
                           _StateMemory, _apply, _hidden, _shared_chunks, _state, _watched)

# Changes whenever what the reference computes does, so nothing stored by another version is read.
REFERENCE_VERSION = 3
# Schemes whose stored rows are the table's rows, with scales per tensor or per row (crit_eval.limits.schemes; None is
# plain): an embedding stored so is gathered row by row.
GATHERABLE = (None, "fp8", "nvfp4")
# Positions a fixed text scores through the head at once (a full row of logits per position, in FP64).
SCORE_ROWS = 512
# A checkpoint of more bytes than PARTED_BYTES is scored in SCORING_PARTS parts of the texts, each kept beside the
# scores' folder (its name + PARTS) until all are, so a stopped pass loses its last part at most.
PARTED_BYTES, SCORING_PARTS, PARTS = 32 << 30, 4, "-parts"
# The share of the device's memory kept free when a forward that calls its layers out of order
# (StreamingReference._called_texts) loads another layer: below it, the layers called longest ago are released first.
# What a chunk of such a text takes beside the layers (its activations, the forward's own per-chunk tensors) lives in
# that margin, so the chunk is sized from it (called_chunk).
CALLED_FREE_SHARE = 0.2
# The 16-bit dtypes a checkpoint's config may declare, which the baseline computes in (store_baseline).
SIXTEEN_BITS = ("bfloat16", "float16")
# The canaries (protocol quality.canaries), each a deliberately broken forward: the middle decoder layer skipped (its
# output is its input), every rotary frequency table's base doubled, keys and values one position off (each query
# reads the keys and values of the positions before), and every weight matrix rounded to a coarse per-group grid
# (COARSE_BITS signed levels over groups of COARSE_GROUP along its input dimension, scaled by the group's largest
# magnitude).
CANARIES = ("skip_layer", "rope_base", "kv_shift", "coarse_weights")
COARSE_BITS, COARSE_GROUP = 3, 32


def _host_memory():
    """The host's physical memory in bytes: sysconf where the platform has it, GlobalMemoryStatusEx on Windows."""
    if hasattr(os, "sysconf"):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("available", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong),
                    ("page_available", ctypes.c_ulonglong), ("virtual_total", ctypes.c_ulonglong),
                    ("virtual_available", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]
    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.total)
# What a forward that cannot resume a stored cache raises.
RESUME_ERRORS = (RuntimeError, NotImplementedError, TypeError, ValueError, AttributeError)
# The tensor a pre-norm decoder layer stores, the anchor its layer 0 is found by where every layer has it.
ANCHOR = "input_layernorm.weight"


def decoder_anchor(names):
    """The modeling code's layer-0 parameter a decoder's layer 0 is found by, from its parameter names (layers.N.*):
    the one the most layers have (in a pre-norm decoder its input norm), ANCHOR first among equals, then a norm
    weight, then by name; ANCHOR where no layers.0 parameter is named."""
    counts = {}
    for name in names:
        found = re.match(r"layers\.\d+\.(.+)$", name)
        if found:
            counts[found.group(1)] = counts.get(found.group(1), 0) + 1
    zero = [name[len("layers.0."):] for name in names if name.startswith("layers.0.")]
    if not zero:
        return ANCHOR
    return min(zero, key=lambda part: (-counts[part], part != ANCHOR, not part.endswith("norm.weight"), part))


def torch_paths_on_cpu(model):
    """Keep `model`'s CPU work on the modeling code's own torch functions. transformers swaps a modeling module's
    torch functions (a recurrence, a convolution) for a package's device kernels where the package is installed (its
    hub_kernels integration: fla's Triton kernels for a gated delta rule), whatever device the tensors are on, so a
    layer running on CPU tensors fails inside Triton. Each such function of every modeling module `model`'s modules come
    from is replaced, once per process, by one that calls the torch function when its first tensor argument is on the
    CPU and the package's kernel otherwise (the kernel's own device checks then see any mix): device runs are
    unchanged. Not patched: a function a modeling module imports from another modeling module (the importing module
    keeps its own reference to the package kernel's wrapper; only the defining module's name is replaced, when one of
    `model`'s modules comes from it), and modules outside transformers' own package (remote code). Returns the names
    replaced."""
    import functools
    import inspect
    import sys
    import torch
    found = []
    for name in sorted({type(module).__module__ for module in model.modules()}):
        source = sys.modules.get(name)
        if source is None or not name.startswith("transformers."):
            continue
        for key, value in list(vars(source).items()):
            if not inspect.isfunction(value) or getattr(value, "_crit_cpu_dispatch", False):
                continue
            chain, step = [value], value
            while hasattr(step, "__wrapped__") and len(chain) < 8:
                step = step.__wrapped__
                chain.append(step)
            base = chain[-1]
            hub = any(f.__code__.co_filename.replace("\\", "/").endswith("transformers/integrations/hub_kernels.py")
                      for f in chain[:-1] if inspect.isfunction(f))
            if base is value or not hub or not inspect.isfunction(base) or base.__module__ != name:
                continue
            parameters = inspect.signature(base).parameters
            open_ = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())

            def dispatch(*args, _kernel=value, _torch=base, _parameters=parameters, _open=open_, **kwargs):
                first = next((v for v in (*args, *kwargs.values()) if isinstance(v, torch.Tensor)), None)
                if first is None or first.device.type != "cpu":
                    return _kernel(*args, **kwargs)
                return _torch(*args, **(kwargs if _open else {k: v for k, v in kwargs.items() if k in _parameters}))
            dispatch = functools.wraps(base)(dispatch)
            dispatch._crit_cpu_dispatch = True
            setattr(source, key, dispatch)
            found.append(f"{name}.{key}")
    return found


# The most tokens a chunked recurrence of the modeling code runs in one call (recurrences_in_pieces).
RECURRENCE_PIECE = 512


def recurrences_in_pieces(model, tokens=RECURRENCE_PIECE):
    """Run `model`'s chunked linear-attention recurrences on a long text in pieces of `tokens` (a multiple of their
    chunk), each piece starting from the state the one before it ends in. transformers' torch forms materialise their
    intra-chunk decays for every chunk of the call at once: Kimi delta attention's decay a key channel makes that
    [heads][chunks][chunk][chunk][keys] in FP32, 17 GB for one 8192-token reference chunk of GLM-5.3-Flash, which a
    device cannot allocate. Every chunk is computed as in one call (the decays are summed within a chunk, and the state
    carried from one chunk to the next is the same), so the scores are unchanged. Wrapped: each function of a
    transformers modeling module `model`'s modules come from whose parameters are query, ..., chunk_size,
    initial_state and output_final_state (a [batch][tokens][...] layout, as chunk_kimi_delta_attention and
    chunk_gated_delta_rule take), once per process. Returns the names wrapped."""
    import functools
    import inspect
    import sys
    import torch
    found = []
    for name in sorted({type(module).__module__ for module in model.modules()}):
        source = sys.modules.get(name)
        if source is None or not name.startswith("transformers."):
            continue
        for key, value in list(vars(source).items()):
            if not inspect.isfunction(value) or getattr(value, "_crit_pieces", False):
                continue
            base = inspect.unwrap(value)
            try:
                parameters = list(inspect.signature(base).parameters)
            except (TypeError, ValueError):
                continue
            if not parameters or parameters[0] != "query" or base.__module__ != name or \
                    not {"chunk_size", "initial_state", "output_final_state"} <= set(parameters):
                continue

            def pieces(*args, _whole=value, _names=parameters, **kwargs):
                bound = dict(zip(_names, args), **kwargs)
                query = bound["query"]
                chunk = int(bound.get("chunk_size") or 64)
                piece = max(chunk, tokens // chunk * chunk)
                length = query.shape[1] if isinstance(query, torch.Tensor) and query.dim() >= 3 else 0
                if length <= piece:
                    return _whole(*args, **kwargs)
                wanted, state, outputs = bool(bound.get("output_final_state")), bound.get("initial_state"), []
                for start in range(0, length, piece):
                    part = {k: (v[:, start:start + piece] if isinstance(v, torch.Tensor) and v.dim() >= 2
                                and v.shape[1] == length and k != "initial_state" else v) for k, v in bound.items()}
                    out, state = _whole(**dict(part, initial_state=state, output_final_state=True))
                    outputs.append(out)
                return torch.cat(outputs, dim=1), (state if wanted else None)
            pieces = functools.wraps(value)(pieces)
            pieces._crit_pieces = True
            setattr(source, key, pieces)
            found.append(f"{name}.{key}")
    return found


def _kept_in_fp32(model, dtype):
    """name -> whether transformers keeps that tensor of `model` in FP32 when it loads the model in the 16-bit `dtype`:
    its class names them (_keep_in_fp32_modules_strict for either dtype, _keep_in_fp32_modules for float16 alone), and
    its forward computes with them in FP32 (a router beside BF16 experts)."""
    import re
    import torch
    named = set(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    if dtype == torch.float16:
        named |= set(getattr(model, "_keep_in_fp32_modules", None) or ())
    if not named:
        return lambda name: False
    kept = re.compile("|".join(rf"(^|\.){part}($|\.)" for part in sorted(named)))   # as from_pretrained matches them
    return lambda name: kept.search(name) is not None


LAZY_ZEROS = 1 << 20   # bytes from which a skeleton's zero buffer is an untouched mapping


@contextmanager
def _meta_parameters():
    """Build modules with their parameters on the meta device and their buffers real: the checkpoint supplies
    every parameter, while buffers a module computes (rotary frequencies, an embedding's scale) keep their values.
    torch.empty (how modules allocate parameters before initialising them) allocates nothing either, so a table
    larger than host memory can be declared; a buffer filled from torch.empty stays meta and fails loudly if used.
    A large torch.zeros (experts a modeling code registers as buffers in their stored codes) is an untouched mapping,
    which takes host memory only where it is written: the C allocator fills the ones it reuses."""
    import mmap

    import torch
    from torch.overrides import TorchFunctionMode
    register = torch.nn.Module.register_parameter

    def meta(module, name, param):
        register(module, name, None if param is None else
                 torch.nn.Parameter(param.to("meta"), requires_grad=param.requires_grad))

    class EmptyOnMeta(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if func is torch.empty and kwargs.get("device") is None:
                kwargs["device"] = "meta"
            if func is torch.zeros and set(kwargs) <= {"dtype"}:
                like = func(*args, **kwargs, device="meta")
                if like.nbytes >= LAZY_ZEROS:
                    return torch.frombuffer(mmap.mmap(-1, like.nbytes), dtype=torch.uint8).view(like.dtype).view(like.shape)
            return func(*args, **kwargs)
    torch.nn.Module.register_parameter = meta
    try:
        with EmptyOnMeta():
            yield
    finally:
        torch.nn.Module.register_parameter = register


def sixteen_bit_dtype(model):
    """The 16-bit dtype the baseline computes in, one of SIXTEEN_BITS, by one rule:
    1. the dtype the checkpoint's config declares, as Core reads it (crit_core.model.ModelConfig.dtype: the text
       section, text_config or llm_config, over the root, dtype before torch_dtype): that one where it is 16-bit,
       none where it declares another (an FP32 checkpoint has no 16-bit baseline);
    2. a config that declares none (a GGUF's derived config, a config without the key): the 16-bit float type the
       stored tensors hold the most elements in (BF16, else F16; GGUF's and safetensors' type names), as the
       checkpoint's converter wrote them from the model's own weights (stored_sixteen_bit);
    3. no 16-bit tensor stored, but quantized ones (a GGUF whose norms are F32 and every matrix a block type):
       bfloat16, the 16-bit dtype crit's engines compute in.
    None where none applies (only 32- or 64-bit floats stored). A checkpoint it cannot read raises with its cause: a
    baseline recorded as "no 16-bit dtype declared" would misstate why it is missing."""
    from crit_core.model import open_model
    source = open_model(model)
    value = source.config().dtype
    if value:
        value = str(value).removeprefix("torch.")
        return value if value in SIXTEEN_BITS else None
    return stored_sixteen_bit(source.weights.tensors.values())


# Stored tensor types (safetensors' and GGUF's names) of the floats that are not 16-bit: any other type a
# checkpoint stores is a quantized one.
WIDE_FLOATS = ("F32", "F64")


def stored_sixteen_bit(tensors):
    """sixteen_bit_dtype's rules 2 and 3 over tensor headers (each with .dtype and .shape): "bfloat16" or "float16"
    for the 16-bit float type holding the most elements (a tie goes to bfloat16), "bfloat16" where none is 16-bit but
    some are quantized, None where every tensor is a 32- or 64-bit float."""
    elements = {"BF16": 0, "F16": 0}
    quantized = False
    for tensor in tensors:
        kind = str(tensor.dtype).upper()
        count = 1
        for size in tensor.shape:
            count *= int(size)
        if kind in elements:
            elements[kind] += count
        elif kind not in WIDE_FLOATS:
            quantized = True
    if elements["BF16"] or elements["F16"]:
        return "bfloat16" if elements["BF16"] >= elements["F16"] else "float16"
    return "bfloat16" if quantized else None


def _doubled_theta(value):
    """A copy of a config value (a config, a dict, a list) with every rope_theta doubled (the rope_base canary)."""
    import copy
    if isinstance(value, dict):
        return {key: (2 * item if key == "rope_theta" and isinstance(item, (int, float)) else _doubled_theta(item))
                for key, item in value.items()}
    if isinstance(value, list):
        return [_doubled_theta(item) for item in value]
    if hasattr(value, "to_dict") and hasattr(value, "__dict__"):
        found = copy.deepcopy(value)
        for key, item in list(vars(found).items()):
            if key == "rope_theta" and isinstance(item, (int, float)):
                setattr(found, key, 2 * item)
            elif isinstance(item, (dict, list)) or hasattr(item, "to_dict"):
                setattr(found, key, _doubled_theta(item))
        return found
    return value


def _rebuilt_rotary(module):
    """A rotary module (a *RotaryEmbedding with its config) built again on the CPU from its config with every rope
    base doubled, or None where it cannot be (no config, a constructor that takes more)."""
    config = getattr(module, "config", None)
    if config is None or not type(module).__name__.endswith("RotaryEmbedding"):
        return None
    try:
        return type(module)(_doubled_theta(config))
    except Exception:   # noqa: BLE001 - a module built otherwise: its tables are scaled instead
        return None


def coarse_grid(tensor, bits=COARSE_BITS, group=COARSE_GROUP):
    """The coarse_weights canary: `tensor` rounded to a symmetric grid of 2 ** (bits - 1) - 1 levels each side per
    group of `group` values along its last dimension, scaled by the group's largest magnitude, in its own dtype."""
    import torch
    shape, levels = tensor.shape, 2 ** (bits - 1) - 1
    flat = tensor.reshape(-1, shape[-1]).float()
    pad = -shape[-1] % group
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    groups = flat.reshape(flat.shape[0], -1, group)
    scale = groups.abs().amax(dim=-1, keepdim=True) / levels
    rounded = torch.where(scale > 0, torch.round(groups / torch.where(scale > 0, scale, 1)).clamp(-levels, levels)
                          * scale, groups)
    return rounded.reshape(flat.shape)[:, :shape[-1]].reshape(shape).to(tensor.dtype)


def _shifted_attention(inner):
    """The kv_shift canary's attention: `inner` (an attention implementation's name, or "eager": the attention
    module's own modeling code's eager_attention_forward) on keys and values moved one position later along the
    sequence ([batch, heads, positions, dim]: position j reads what position j - 1 stored, the first its own), so each
    query reads every key and value one position off."""
    import sys
    import torch

    def attention(module, query, key, value, *args, **kwargs):
        key = torch.cat([key[:, :, :1], key[:, :, :-1]], dim=2)
        value = torch.cat([value[:, :, :1], value[:, :, :-1]], dim=2)
        if inner == "eager":
            function = getattr(sys.modules[type(module).__module__], "eager_attention_forward", None)
            if function is None:
                raise SchemeError(f"kv_shift: {type(module).__module__} has no eager_attention_forward")
        else:
            from transformers import AttentionInterface
            function = AttentionInterface._global_mapping[inner]
        return function(module, query, key, value, *args, **kwargs)
    return attention


def _calls_interface(module):
    """Whether an attention module's forward reaches transformers' attention interface (ALL_ATTENTION_FUNCTIONS, or
    the eager_attention_forward the interface stands for), read from its source."""
    import inspect
    try:
        source = inspect.getsource(type(module).forward)
    except (OSError, TypeError):
        return True   # cannot tell: left to the interface's shift
    return "ALL_ATTENTION_FUNCTIONS" in source or "AttentionInterface" in source or "_attn_implementation" in source         or "eager_attention_forward" in source


def _own_attention_shift(model, reference):
    """The kv_shift canary for attention modules that call their own kernel instead of transformers' interface (a
    module named *Attention holding k_proj and v_proj whose forward never reaches the interface): each projection's
    output is moved one position later along the sequence (position j holds what j - 1 computed, the first its own),
    so each query reads keys and values one position off, as the interface's shift makes it. Returns the modules
    hooked (marking the canary as applying when one runs); none where every attention goes through the interface."""
    import torch
    hooked = []

    def shift(module, args, output):
        reference.canary_applies = True
        if not torch.is_tensor(output) or output.dim() < 2 or output.shape[-2] < 2:
            return output
        return torch.cat([output[..., :1, :], output[..., :-1, :]], dim=-2)
    for name, module in model.named_modules():
        if not type(module).__name__.endswith("Attention") or _calls_interface(module):
            continue
        projections = [getattr(module, key, None) for key in ("k_proj", "v_proj")]
        if any(projection is None for projection in projections):
            continue
        for projection in projections:
            projection.register_forward_hook(shift)
        hooked.append(name)
    return hooked


# The reference whose kv_shift canary is running (StreamingReference._shifted): the registered attention marks it.
_SHIFTING = {"reference": None}
_GATHERED = {}


def _gathering(module, rows):
    """Turn nn.Embedding `module` into one whose lookups call rows(index) -> FP32 rows instead of reading its
    (meta) weight. A subclass's own forward (an embedding scale) still runs: the gathering class sits between it and
    nn.Embedding in the method order."""
    import torch
    if "base" not in _GATHERED:
        class GatheredRows(torch.nn.Embedding):
            def forward(self, input):
                if self.max_norm is not None:
                    raise SchemeError("the reference does not gather rows of a max_norm embedding")
                found = self._crit_rows(input.reshape(-1).to("cpu", torch.int64))
                return found.reshape(*input.shape, found.shape[-1]).to(input.device)
        _GATHERED["base"] = GatheredRows
    base = _GATHERED["base"]
    cls = type(module)
    if not issubclass(cls, base):
        if cls is not torch.nn.Embedding and cls not in _GATHERED:
            _GATHERED[cls] = type(cls.__name__, (cls, base), {})
        module.__class__ = base if cls is torch.nn.Embedding else _GATHERED[cls]
    module._crit_rows = rows


class _StreamedExperts:
    """A fused experts parameter [experts, ...] that never exists whole on the device. The modeling code's eager
    experts loop reads it one expert at a time (self.gate_up_proj[expert_idx]); indexing this decodes that expert's
    own stored matrices and runs them through the parameter's converter (MergeModulelist, then Concatenate), the
    FP32 values the whole converted tensor holds at that index. The experts' stored bytes stay on the device while
    the layer runs; `placeholder` is the meta parameter it stands for, put back when the layer is released."""

    def __init__(self, reference, name, placeholder):
        self.reference, self.name, self.placeholder = reference, name, placeholder
        self.converter, self.parts = reference.converted[name]
        checkpoint, device = reference.checkpoint, reference.device
        self.held = {key: checkpoint.raw(key).to(device).clone() for sources in self.parts.values()
                     for base, _ in sources for key in reference.members.get(base, ())}
        self.shape, self.dtype = tuple(placeholder.shape), reference.dtype or reference.torch.float32

    def __getitem__(self, index):
        expert = int(index)
        view = _Substituted(self.reference.checkpoint, self.held)
        inputs = {pattern: [view.dense(sources[expert][0], self.reference.device)]
                  for pattern, sources in self.parts.items()}
        for operation in self.converter.operations:
            inputs = operation.convert(inputs, source_patterns=self.converter.source_patterns,
                                       target_patterns=self.converter.target_patterns, full_layer_name=self.name,
                                       config=self.reference.config)
        (tensor,) = inputs.values()
        tensor = self.reference._sixteen(tensor.float()[0])
        if _FusedInputs.active is not None:
            _FusedInputs.active.tag(self, expert, tensor)
        return tensor


class _FusedInputs:
    """The allowance's pass (StreamingReference declared_activations) for a fused experts module
    (StreamingReference._fused_inputs): while its forward
    runs, an expert's matrix read from one of its fused parameters (param[expert], or a _StreamedExperts index) is
    remembered, and a linear with it as the weight multiplies each block of output rows by the input quantized as
    that block's stored matrix declares (crit_eval.limits.schemes.quantize_activations), the rows joined in order."""
    active = None

    def __init__(self, module, fused):
        self.module, self.fused, self.tags = module, fused, {}

    def tag(self, source, expert, tensor):
        attribute = next((name for name in self.fused if getattr(self.module, name, None) is source), None)
        if attribute is not None:
            self.tags[id(tensor)] = (tensor, self.fused[attribute][expert])

    def linear(self, x, weight, bias):
        import torch
        from ..limits.schemes import quantize_activations
        _, parts = self.tags.pop(id(weight))
        out, row = [], 0
        for _, rows, declared in parts:
            block = weight[row: row + rows]
            out.append(torch.nn.functional.linear(quantize_activations(x, *declared) if declared else x, block,
                                                  None if bias is None else bias[row: row + rows]))
            row += rows
        return torch.cat(out, dim=-1)


def _quantize_fused_inputs(module, fused):
    """Run `module`'s forward with _FusedInputs for its fused parameters `fused` (set once per module)."""
    import torch
    from torch.overrides import TorchFunctionMode
    forward = module.forward

    class Mode(TorchFunctionMode):
        def __init__(self, inputs):
            super().__init__()
            self.inputs = inputs

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.Tensor.__getitem__ and isinstance(args[0], torch.nn.Parameter):
                out = func(*args, **kwargs)
                if isinstance(args[1], (int, torch.Tensor)) and (not isinstance(args[1], torch.Tensor)
                                                                 or args[1].numel() == 1):
                    self.inputs.tag(args[0], int(args[1]), out)
                return out
            if func is torch.nn.functional.linear:
                weight = args[1] if len(args) > 1 else kwargs.get("weight")
                if id(weight) in self.inputs.tags and self.inputs.tags[id(weight)][0] is weight:
                    bias = args[2] if len(args) > 2 else kwargs.get("bias")
                    return self.inputs.linear(args[0] if args else kwargs["input"], weight, bias)
            return func(*args, **kwargs)

    def quantized(*args, **kwargs):
        inputs = _FusedInputs(module, fused)
        previous, _FusedInputs.active = _FusedInputs.active, inputs
        try:
            with Mode(inputs):
                return forward(*args, **kwargs)
        finally:
            _FusedInputs.active = previous

    module.forward = quantized


class _NotChained(SchemeError):
    """The model's forward calls its decoder layers other than once each, in order, on the previous layer's output."""


class _Captured(Exception):
    """Raised by the last decoder layer's stand-in once a forward has handed every layer its arguments."""


class StreamingReference:
    # Texts whose leading chunks are the same (the long quality texts share their document) run them once in the
    # layer-major order (_Prompt); the rows are the same bytes as running each text on its own.
    share_prefixes = True
    # Bytes of prompt state score_texts keeps in host memory instead of scratch files (_StateMemory); None: half the
    # memory available when it starts, less the staging buffer.
    state_memory = None
    # Fused expert parameters decoded expert by expert as the forward reads them (_StreamedExperts): None where one
    # would take more than half the device's free memory in FP32, True for every one, False for none.
    stream_experts = None
    # The tokens of a canvas, for a model that writes its reply a canvas at a time (canvases.CanvasReference).
    canvas = None

    def __init__(self, model, device="cuda", declared_activations=False, dtype=None, canary=None):
        import os
        # The reference's own arithmetic, not a run's quality mode: exact activations score what both quality modes
        # judge against; declared_activations quantizes them as the checkpoint declares, the allowance's pass alone
        # (store_allowance), whose distance from the exact scores raises speed's limits, never scores judged against.
        self.declared = declared_activations
        # dtype (one of SIXTEEN_BITS): the baseline's pass alone (store_baseline): weights decoded as in the exact pass,
        # then held in it, the forward's activations, residual stream, KV and attention in it, the head's product of
        # its values accumulated and output in FP32. None: FP32, the scores every run is judged against.
        # canary (one of CANARIES): a canary's pass alone (store_canaries), a deliberately broken forward.
        if canary is not None and canary not in CANARIES:
            raise ValueError(f"canary must be one of {', '.join(CANARIES)}")
        self.canary, self.skipped = canary, None
        # declared_activations: {checkpoint base: crit_eval.limits.schemes.activations} as found, and the output head's
        self.inputs, self.head_inputs = {}, None
        # Chunked attention allocates a score block of another width for every block of query rows; torch's default
        # segments then fragment until the device is full (a 32K-token text on a 31B model), while expandable
        # segments reuse the memory; arithmetic is unchanged. Set on this process's allocator, not in its environment:
        # processes it starts (crit run eval's crit serve) inherit the environment, and their engines would run in a
        # memory layout they never asked for.
        import torch
        if "PYTORCH_ALLOC_CONF" not in os.environ and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
            setting = getattr(torch._C, "_accelerator_setAllocatorSettings", None) or \
                torch.cuda.memory._set_allocator_settings
            setting("expandable_segments:True")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch, self.device = torch, device
        if dtype is not None and str(dtype).removeprefix("torch.") not in SIXTEEN_BITS:
            raise ValueError(f"dtype must be one of {', '.join(SIXTEEN_BITS)}")
        self.dtype = None if dtype is None else getattr(torch, str(dtype).removeprefix("torch."))
        whole = _model_config(model)
        self.config = _text_section(whole)
        self.checkpoint = open_checkpoint(model, self.config)
        with _meta_parameters():
            self.skeleton = self._skeleton(whole)
        if self.dtype is not None:
            # The skeleton's (meta) parameters in the dtype, as from_pretrained(dtype=...) builds them: a module that
            # follows its weight's dtype (an embedding's scale) computes in it. Those the model class keeps in FP32
            # beside 16-bit ones (_kept_in_fp32) stay so, here and where their values are read (_tensor).
            self.fp32 = _kept_in_fp32(self.skeleton, self.dtype)
            for prefix, module in self.skeleton.named_modules():
                for key, parameter in list(module._parameters.items()):
                    if (parameter is not None and parameter.is_floating_point()
                            and not self.fp32(f"{prefix}.{key}" if prefix else key)):
                        module._parameters[key] = torch.nn.Parameter(parameter.to(self.dtype), requires_grad=False)
        if canary == "rope_base":
            self.canary_applies = self._double_rope_base()
        elif canary == "kv_shift":
            self.canary_applies = None   # known once a pass has run: whether any attention read keys (_shifted)
            # attention that calls its own kernel, not transformers' interface: its key and value projections'
            # outputs shifted instead (_own_attention_shift)
            self.own_shifted = _own_attention_shift(self.skeleton, self)
        else:
            self.canary_applies = True
        # Faster forms of modeling-code loops, bound where the code is the one they were checked against
        # (crit_eval.architectures.indexers): the same selection, without a Python loop per token.
        self.forms = exact_forms(self.skeleton)
        # Layers run on CPU tensors (a reference on the CPU) keep the modeling code's torch functions where an installed
        # package's device kernels would take them (torch_paths_on_cpu).
        torch_paths_on_cpu(self.skeleton)
        # A long text's chunked recurrences run in pieces whose intra-chunk decays fit the device (recurrences_in_pieces).
        recurrences_in_pieces(self.skeleton)
        self.names = dict(self.skeleton.state_dict(keep_vars=True))
        self.renamed = self._renamed()
        # The decoder's prefix and output head as crit's checkpoint view finds them (crit_models.checkpoint), by
        # layer 0's anchor in the checkpoint's own spelling (transformers' renamings: a checkpoint in the model's
        # original layout); a GGUF is presented under its own prefix.
        from crit_core.model import open_model
        from crit_models.checkpoint import CheckpointView
        stored = (list(self.checkpoint.where) if hasattr(self.checkpoint, "where")
                  else self.checkpoint.presented(self.names))   # a GGUF: the names it presents, read lazily
        self.view = CheckpointView(open_model(model).config(), stored)
        anchor = decoder_anchor(self.names)
        stored = self._key("layers.0." + anchor, "")
        self.anchor = stored.split("layers.0.", 1)[1] if "layers.0." in stored else anchor
        if isinstance(self.checkpoint, TensorCheckpoint):
            try:
                self.prefix = self.view.decoder_prefix(self.anchor)
            except ValueError as error:
                raise KeyError(f"cannot find the decoder layer prefix in the checkpoint: {error}") from None
        else:
            self.prefix = self.checkpoint.prefix(self.names)
        self.configs = list({id(c): c for m in self.skeleton.modules() for c in [getattr(m, "config", None)]
                             if c is not None and hasattr(c, "_attn_implementation")}.values())
        # The long texts' attention: chunked_attention with sdpa's masks, or for attention with sinks
        # chunked_sink_attention (the modeling code's eager attention in blocks of rows) with eager's.
        self.chunked = CHUNKED_SINKS if _sink_attention(self.skeleton) else CHUNKED
        self.converted, self.members = self._conversions()
        self._stored_buffers_to_meta()
        # The buffers each decoder layer computes when built (rotary frequencies a layer holds itself, as attention
        # compressors do): a used layer is released to meta, and its next load puts them back (_restore).
        self.built = [{name: buffer for name, buffer in layer.named_buffers() if not buffer.is_meta}
                      for layer in self.skeleton.layers]
        self.tables = {}
        # Decoder layers' stored tensors by layer, and the read of the next layer under way (Checkpoint.stage).
        self.layer_keys, self.ahead, self.reader, self.host = None, None, None, None
        if canary == "skip_layer":
            self.skipped = self._layer_count() // 2

    def _skeleton(self, whole):
        """The decoder the reference drives, without weights, of a model with config `whole`."""
        return build_skeleton(self.config)

    def _double_rope_base(self):
        """The rope_base canary: every rotary frequency table the model computed when built (a buffer named
        *inv_freq, the text model's or a layer's own) as the model builds it with its rope base doubled. A rotary
        module (a *RotaryEmbedding holding its config) is built again from a copy of its config whose every
        rope_theta is doubled (_doubled_theta), so a scaled rope (yarn, llama3, dynamic, longrope) is the table its
        own rule makes of the doubled base; any other table is scaled as a doubled base scales the standard form:
        entry i of n by 2 ** (-i / n), theta ** (-2i / d) becoming (2 theta) ** (-2i / d). Returns whether the model
        holds any (a model without rope has nothing to break)."""
        found = False
        rebuilt = set()
        for module in self.skeleton.modules():
            tables = {key: buffer for key, buffer in module._buffers.items()
                      if key.endswith("inv_freq") and buffer is not None and not buffer.is_meta and buffer.numel()}
            if not tables:
                continue
            found = True
            again = _rebuilt_rotary(module)
            for key, buffer in tables.items():
                table = None if again is None else again._buffers.get(key)
                if table is not None and table.shape == buffer.shape:
                    buffer.copy_(table.to(buffer.dtype))
                    rebuilt.add(id(module))
                    continue
                n = buffer.shape[-1]
                scale = 2.0 ** (-self.torch.arange(n, dtype=self.torch.float64) / n)
                buffer.copy_((buffer.double() * scale).to(buffer.dtype))
            if again is not None and id(module) in rebuilt:
                for name, value in vars(again).items():   # the scaling the rule derives with the base (yarn's)
                    if name.endswith("attention_scaling") and isinstance(value, float):
                        setattr(module, name, value)
        return found

    def _skip(self, index, args, kwargs, out):
        """The skip_layer canary: decoder layer `index`'s output replaced by its input where it is the skipped layer
        (it still runs, so the cache it keeps is what the forward expects)."""
        if index != self.skipped:
            return out
        hidden = _hidden(args, kwargs)[1]
        return (hidden,) + tuple(out[1:]) if isinstance(out, tuple) else hidden

    def _sixteen(self, tensor, matrix=True, name=None):
        """A decoded tensor as this pass holds it: floating point in the baseline's dtype (as is in FP32, and where the
        model class keeps the tensor `name` in FP32), rounded to the coarse grid in the coarse_weights canary where it
        is a weight matrix (`matrix`, two dimensions or more)."""
        if tensor is None or not tensor.is_floating_point():
            return tensor
        if self.canary == "coarse_weights" and matrix and tensor.dim() >= 2:
            tensor = coarse_grid(tensor)
        return tensor if self.dtype is None or (name and self.fp32(name)) else tensor.to(self.dtype)

    def _conversions(self):
        """({parameter name: (converter, {source pattern: [(base, stored key), ...]})}, {base: [stored keys]}): the
        checkpoint's tensors that transformers' conversion mapping for the model type turns into a parameter of
        another name or shape (only for checkpoints keyed by Hugging Face names; a GGUF is presented in the
        modeling code's layout already). A matrix is matched under its .weight name in any stored layout and
        decoded; any other stored tensor that is no matrix's companion (base == stored key) as stored, as
        transformers' loader matches it."""
        if not isinstance(self.checkpoint, TensorCheckpoint):
            return {}, {}
        members = {}
        for key in self.checkpoint.where:
            members.setdefault(key.rsplit(".", 1)[0], []).append(key)
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightConverter, WeightRenaming, dot_natural_key, rename_source_key
        transforms = get_model_conversion_mapping(self.skeleton)
        renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
        converters = [t for t in transforms if isinstance(t, WeightConverter)]
        converters += self._expert_converters(converters)
        found = {}
        if not converters:
            return found, members
        matrices = {key[: -len(s)] for key in self.checkpoint.where for s in PRIMARY if key.endswith(s)}
        for key in self.checkpoint.where:
            suffix = next((s for s in PRIMARY if key.endswith(s)), None)
            if suffix is not None:
                base, source = key[: -len(suffix)], key[: -len(suffix)] + ".weight"
            elif key.rsplit(".", 1)[0] in matrices:
                continue   # a matrix's scales and the like: decoded with it
            else:
                base = source = key
            renamed, pattern = rename_source_key(source, renamings, converters,
                                                 self.skeleton.base_model_prefix, self.names)
            if (pattern is None or renamed not in self.names) and self.prefix and source.startswith(self.prefix):
                # a checkpoint that keeps the text model under a prefix of its own (a multimodal release's
                # language_model.): the conversion mapping's patterns match the key below it
                renamed, pattern = rename_source_key(source[len(self.prefix):], renamings, converters,
                                                     self.skeleton.base_model_prefix, self.names)
            if pattern is None or renamed not in self.names:
                continue
            converter = next(c for c in converters if pattern in c.source_patterns)
            found.setdefault(renamed, (converter, {}))[1].setdefault(pattern, []).append((base, key))
        for _, parts in found.values():
            for pattern in parts:
                parts[pattern].sort(key=lambda part: dot_natural_key(part[1]))
        return found, members

    def _expert_converters(self, converters):
        """The converters transformers' mapping lacks for a model whose own release stores its experts fused
        (experts.gate_up_proj, experts.down_proj) and whose quantized releases store each expert's matrices
        (experts.N.gate_proj and the rest, as ModelOpt exports a model): gate over up, the experts stacked, as its
        converters of the same form do."""
        from transformers.core_model_loading import Concatenate, MergeModulelist, WeightConverter
        fused = {"gate_up_proj": ("gate_proj", "up_proj"), "down_proj": ("down_proj",)}
        apart = {part for key in self.checkpoint.where for part in ("gate_proj", "up_proj", "down_proj")
                 if f".experts.0.{part}." in key}
        made = {target.rsplit(".", 1)[-1] for c in converters for target in c.target_patterns if "experts" in target}
        return [WeightConverter(source_patterns=[f"experts.*.{part}.weight" for part in parts],
                                target_patterns=f"experts.{name}",
                                operations=[MergeModulelist(dim=0)] + [Concatenate(dim=1)] * (len(parts) > 1))
                for name, parts in fused.items() if name not in made and apart.issuperset(parts)
                and any(own.endswith(f"experts.{name}") for own in self.names)]

    def _renamed(self):
        """{modeling-code name: stored key} of the checkpoint's tensors that transformers' renamings for the model
        type give another name (a checkpoint in the model's own original layout): a matrix under its
        .weight name in whatever layout it is stored. Read only for a name not stored under the prefix (_key)."""
        if not isinstance(self.checkpoint, TensorCheckpoint):
            return {}
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightRenaming, rename_source_key
        renamings = [t for t in get_model_conversion_mapping(self.skeleton) if isinstance(t, WeightRenaming)]
        found = {}
        for key in self.checkpoint.where if renamings else ():
            suffix = next((s for s in PRIMARY if key.endswith(s)), None)
            source = key[: -len(suffix)] + ".weight" if suffix else key
            renamed, _ = rename_source_key(source, renamings, [], self.skeleton.base_model_prefix, self.names)
            if renamed != source:
                found.setdefault(renamed, source)
        return found

    def _key(self, name, prefix=None):
        """The stored key of modeling-code name `name` (for a matrix, its .weight name in any stored layout): under
        the checkpoint's prefix (`prefix` when given), else where transformers' renamings find it."""
        key = (self.prefix if prefix is None else prefix) + name
        if name in self.renamed and not _stored_tensor(self.checkpoint, key):
            return self.renamed[name]
        return key

    def _target(self, name):
        """The checkpoint base the converted parameter `name` would have if it were stored whole."""
        return self.prefix + (name[: -len(".weight")] if name.endswith(".weight") else name)

    def _convert(self, name, device):
        """Parameter `name` in FP32 from its sources through its converter's operations. Sources are decoded one by
        one, unless the checkpoint stores scales for the converted tensor itself: then they are its stored parts,
        joined before decoding with those scales."""
        from ..limits.schemes import dense
        converter, parts = self.converted[name]
        target = self._target(name)
        joined = target in self.members
        inputs = {pattern: [self.checkpoint.raw(key).to(device) if joined or base == key
                            else self.checkpoint.dense(base, device)
                            for base, key in sources] for pattern, sources in parts.items()}
        for operation in converter.operations:
            inputs = operation.convert(inputs, source_patterns=converter.source_patterns,
                                       target_patterns=converter.target_patterns, full_layer_name=name,
                                       config=self.config)
        (tensor,) = inputs.values()
        if joined:
            suffix = next(key[len(base):] for base, key in next(iter(parts.values())))
            replace = {target + suffix: tensor}
            for companion, keys in self._companions(name).items():
                replace[target + companion] = self.torch.cat([self.checkpoint.raw(key).to(device) for key in keys])
            tensor = dense(_Substituted(self.checkpoint, replace), target, device)
        return tensor.float()

    def _companions(self, name):
        """{suffix: [stored key per part]} of the per-row tensors (such as scales) that each part of the converted
        parameter `name` stores beside its matrix and its target does not: a table stored in shards, each shard with
        its own row scales, the target only with the global one. Joined along the rows like the parts, which they
        are only when the converter concatenates the parts along their rows."""
        from transformers.core_model_loading import Concatenate
        converter, parts = self.converted[name]
        operations = converter.operations
        if len(parts) != 1 or len(operations) != 1 or not isinstance(operations[0], Concatenate) or operations[0].dim:
            return {}
        target, sources = self._target(name), next(iter(parts.values()))
        found = {}
        for base, key in sources:
            rows = self.checkpoint.header(key).shape[0]
            for member in self.members.get(base, ()):
                companion = member[len(base):]
                if (member != key and not self.checkpoint.has(target + companion)
                        and tuple(self.checkpoint.header(member).shape)[:1] == (rows,)):
                    found.setdefault(companion, []).append(member)
        return {companion: keys for companion, keys in found.items() if len(keys) == len(sources)}

    def _tensor(self, name, value):
        """Parameter or persistent buffer `name` (a modeling-code name) on the device: floating point in FP32, other
        buffers in their own dtype; None for a buffer the checkpoint does not store."""
        if name in self.converted:
            tensor = self._convert(name, self.device)
        else:
            key = self._key(name)
            if (name.rsplit(".", 1)[-1] == "weight" and key.endswith(".weight") and not value.is_floating_point()
                    and self.checkpoint.has(key) and tuple(self.checkpoint.header(key).shape) == tuple(value.shape)):
                # Modeling code that holds a matrix in its stored codes and decodes them itself (a checkpoint's own
                # code, own_modeling_code): the codes as stored.
                tensor = self.checkpoint.raw(key).to(self.device).to(value.dtype)
            elif name.rsplit(".", 1)[-1] == "weight" and key.endswith(".weight"):   # a matrix in any stored layout
                tensor = self.checkpoint.dense(key[: -len(".weight")], self.device)
            elif self.checkpoint.has(key) or isinstance(value, self.torch.nn.Parameter):
                tensor = self.checkpoint.raw(key).to(self.device)
                tensor = tensor.float() if tensor.is_floating_point() else tensor.to(value.dtype)
            else:
                return None
            tensor = self.checkpoint.fit(key, tensor, value.shape)
        return self._sixteen(tensor, name.rsplit(".", 1)[-1] == "weight", name)

    def _row_keys(self, base, primary, full_rows):
        """The stored keys whose rows make rows of matrix `base` (stored key `primary`): it and its per-row scales
        (scales per tensor are read whole)."""
        keys = [primary]
        for key in self.members.get(base, ()):
            shape = tuple(self.checkpoint.header(key).shape)
            if key == primary or math.prod(shape) <= 1:
                continue
            if shape[0] != full_rows:
                raise SchemeError(f"{key}: scales not per row or per tensor; cannot gather rows of {base}")
            keys.append(key)
        return keys

    def _decode_rows(self, base, gathered):
        """FP32 rows of matrix `base` on the device from its gathered stored rows ({key: rows})."""
        from ..limits.schemes import dense
        return dense(_Substituted(self.checkpoint, gathered), base, self.device)

    def _gather_rows(self, base, primary, index, full_rows, rows=None, companions=None):
        """FP32 rows `index` of matrix `base` (stored key `primary`), on the device: its stored rows (or `rows`,
        already gathered) decoded with its scales, per-row scales gathered alike (or given, already gathered, in
        `companions` {key: rows})."""
        keys = self._row_keys(base, primary, full_rows)
        wanted = keys if rows is None else keys[1:]
        gathered = dict(zip(wanted, self.checkpoint.rows_many([(key, index) for key in wanted])))
        if rows is not None:
            gathered[primary] = rows
        gathered.update(companions or {})
        return self._decode_rows(base, gathered)

    def _primary(self, base):
        return next((base + s for s in PRIMARY if self.checkpoint.has(base + s)), None)

    def _gatherable(self, base, primary, rows=None, companions=None):
        """Whether matrix `base` is stored as rows of the table (GATHERABLE schemes); `rows` and `companions` stand
        for its joined parts."""
        from ..limits.schemes import scheme
        if primary is None:
            return False
        view = self.checkpoint if rows is None else _Substituted(self.checkpoint, {primary: rows, **(companions or {})})
        return scheme(view, base) in GATHERABLE

    def _row_source(self, name):
        """rows(index) -> FP32 rows of the embedding table parameter `name` (in the baseline's dtype in its pass), read
        without materializing the table where its storage allows (see the module docstring), else from the table
        decoded once on the CPU."""
        source = self._rows_of(name)
        if self.canary == "coarse_weights":
            # the table's rows on the coarse grid: groups run along a row, so a gathered row rounds as the whole
            # table's would
            rounded = source
            source = lambda index: coarse_grid(rounded(index))
        return source if self.dtype is None else lambda index: source(index).to(self.dtype)

    def _rows_of(self, name):
        key = self._key(name)
        base = key[: -len(".weight")]
        if isinstance(self.checkpoint, TensorCheckpoint):
            if name in self.converted:
                source = self._converted_rows(name)
                if source is not None:
                    return source
            else:
                primary = self._primary(base)
                if self._gatherable(base, primary):
                    full = self.checkpoint.header(primary).shape[0]
                    return lambda index: self._gather_rows(base, primary, index, full)
        elif hasattr(self.checkpoint, "row_source"):
            source = self.checkpoint.row_source(key)
            if source is not None:
                return lambda index: source(index).to(self.device)

        def table(index):
            if name not in self.tables:
                self.tables[name] = (self._convert(name, "cpu") if name in self.converted
                                     else self.checkpoint.embedding(base))
            return self.tables[name][index].to(self.device).float()
        return table

    def _converted_rows(self, name):
        """A row source for a table its converter concatenates from parts along its rows, or None."""
        import torch
        from transformers.core_model_loading import Concatenate
        converter, parts = self.converted[name]
        operations = converter.operations
        if len(parts) != 1 or len(operations) != 1 or not isinstance(operations[0], Concatenate) or operations[0].dim:
            return None
        sources = next(iter(parts.values()))
        sizes = [self.checkpoint.header(key).shape[0] for _, key in sources]
        ends = torch.tensor(sizes).cumsum(0)
        target = self._target(name)
        if target in self.members:
            # Parts of one stored tensor, decoded together with the target's own scales.
            first = sources[0][1]
            suffix = first[len(sources[0][0]):]
            header = self.checkpoint.header(first)
            dtype = getattr(torch, next(name for name, short in TORCH_DTYPES.items() if short == header.dtype))
            meta = torch.empty((sum(sizes), *header.shape[1:]), device="meta", dtype=dtype)
            companions = self._companions(name)
            metas = {}
            for column, keys in companions.items():
                part = self.checkpoint.header(keys[0])
                kind = getattr(torch, next(name for name, short in TORCH_DTYPES.items() if short == part.dtype))
                metas[target + column] = torch.empty((sum(sizes), *part.shape[1:]), device="meta", dtype=kind)
            if not self._gatherable(target, target + suffix, meta, metas):
                return None

            def joined(index):
                part = torch.searchsorted(ends, index, right=True)
                picks = [(part == j, j) for j in part.unique().tolist()]
                gathered = {}
                for column, keys in ((suffix, [key for _, key in sources]), *companions.items()):
                    rows = None
                    for (where, j), found in zip(picks, self.checkpoint.rows_many(
                            [(keys[j], index[where] - (ends[j] - sizes[j])) for where, j in picks])):
                        if rows is None:
                            rows = torch.empty((len(index), *found.shape[1:]), dtype=found.dtype)
                        rows[where] = found
                    gathered[target + column] = rows
                rows = gathered.pop(target + suffix)
                return self._gather_rows(target, target + suffix, index, sum(sizes), rows, gathered)
            return joined
        if not all(self._gatherable(base, key) for base, key in sources):
            return None

        def each(index):
            part = torch.searchsorted(ends, index, right=True)
            pieces = []
            for j in part.unique().tolist():
                where = part == j
                base, key = sources[j]
                pieces.append((where, base, self._row_keys(base, key, sizes[j]), index[where] - (ends[j] - sizes[j])))
            found = iter(self.checkpoint.rows_many([(key, local) for _, _, keys, local in pieces for key in keys]))
            out = None
            for where, base, keys, _ in pieces:
                rows = self._decode_rows(base, {key: next(found) for key in keys})
                if out is None:
                    out = torch.empty((len(index), *rows.shape[1:]), dtype=rows.dtype, device=rows.device)
                out[where.to(rows.device)] = rows
            return out
        return each

    def _gather_embeddings(self, module, path):
        """Make every embedding in `module` (at modeling-code path `path`) gather rows; returns their weight names
        relative to `module`, which stay meta."""
        names = set()
        for sub, child in module.named_modules():
            if isinstance(child, self.torch.nn.Embedding):
                weight = (sub + "." if sub else "") + "weight"
                _gathering(child, self._row_source(path + weight))
                names.add(weight)
        return names

    def _load(self, module, path):
        """Load `module` (modeling-code path `path`) from the checkpoint onto the device: parameters and the
        persistent buffers the checkpoint stores, weights dequantized to FP32; embeddings gather rows."""
        gathered = self._gather_embeddings(module, path)
        streamed = self._streamed(module, path)
        state = {}
        for name, value in module.state_dict(keep_vars=True).items():
            tensor = None if name in gathered or name in streamed else self._tensor(path + name, value)
            state[name] = value if tensor is None else tensor
        module.load_state_dict(state, strict=True, assign=True)
        self._place(module)
        if self.declared:
            self._quantize_inputs(module, path)
        for name, experts in streamed.items():
            owner, _, attribute = name.rpartition(".")
            owner = module.get_submodule(owner) if owner else module
            del owner._parameters[attribute]
            owner.__dict__[attribute] = experts
        self._config_dt_limit(module)
        return module

    def declared_activations(self):
        """The input activation formats the checkpoint declares for the text model's matrices and the output head
        (crit_eval.limits.schemes.activations), sorted; empty for a checkpoint that declares none (weight-only schemes,
        plain weights, a GGUF). SchemeError for a declared form crit does not emulate."""
        head = self._head_key()[: -len(".weight")]
        return sorted({declared[0] for base in self.members if base.startswith(self.prefix) or base == head
                       for declared in [self._activations(base)] if declared})

    def _activations(self, base):
        from ..limits.schemes import activations
        if base not in self.inputs:
            self.inputs[base] = activations(self.checkpoint, base)
        return self.inputs[base]

    def _quantize_inputs(self, module, path):
        """The allowance's pass: the nn.Linear matrices of `module` (modeling-code path `path`) whose checkpoint
        declares input activations quantize their inputs as it declares (crit_eval.limits.schemes.quantize_activations), by
        a forward pre-hook set once per module, and fused experts per expert matrix (_fused_inputs). In a decoder layer,
        every stored matrix with declared activations must be one of them: one the modeling code multiplies otherwise
        (a converted parameter of another form) is refused."""
        from ..limits.schemes import quantize_activations
        hooked = set()
        for sub, child in module.named_modules():
            if not isinstance(child, self.torch.nn.Linear):
                continue
            name = path + (sub + "." if sub else "") + "weight"
            if name in self.converted:
                continue
            base = self._key(name)[: -len(".weight")]
            declared = self._activations(base)
            hooked.add(base)
            if declared and getattr(child, "_crit_inputs", None) != declared:
                if getattr(child, "_crit_hook", None) is not None:
                    child._crit_hook.remove()
                kind, scale = declared
                child._crit_hook = child.register_forward_pre_hook(
                    lambda _, args, kind=kind, scale=scale: (quantize_activations(args[0], kind, scale),) + tuple(args[1:]))
                child._crit_inputs = declared
        for sub, child in module.named_modules():
            if getattr(child, "_crit_fused", None) is None:
                fused = self._fused_inputs(child, path + (sub + "." if sub else ""))
                if fused:
                    _quantize_fused_inputs(child, fused)
                child._crit_fused = fused
            hooked.update(base for specs in (child._crit_fused or {}).values() for parts in specs
                          for base, _, _ in parts)
        if path:
            prefix = self.prefix + path
            missed = sorted(base for base in self.members if base.startswith(prefix) and base not in hooked
                            and self._activations(base))
            if missed:
                raise SchemeError(f"allowance: {', '.join(missed[:3])} declare quantized input activations, but the "
                                  "modeling code multiplies them other than through an nn.Linear (fused experts or a "
                                  "converted parameter); crit does not emulate their activations")

    def _fused_inputs(self, module, path):
        """The allowance's pass: {attribute: per expert [(base, rows, activations), ...] in output-row order} for
        `module`'s own fused expert parameters (modeling-code path `path`) whose stored matrices declare input
        activations: the converter only stacks the experts' matrices (MergeModulelist along dim 0) and joins them
        along the output rows (Concatenate along dim 1), so each output row of expert e comes from one stored matrix
        and multiplies the input quantized as that matrix declares. Empty when none declares activations."""
        found = {}
        for attribute, value in module.named_parameters(recurse=False):
            name = path + attribute
            if name not in self.converted or value.dim() != 3 or self._target(name) in self.members:
                continue
            converter, parts = self.converted[name]
            operations = converter.operations
            if not operations or type(operations[0]).__name__ != "MergeModulelist" or operations[0].dim != 0 \
                    or any(type(op).__name__ != "Concatenate" or op.dim != 1 for op in operations[1:]) \
                    or any(len(sources) != value.shape[0] for sources in parts.values()):
                if any(self._activations(base) for sources in parts.values() for base, _ in sources):
                    raise SchemeError(f"allowance: {name} joins matrices that declare quantized input activations "
                                      "in a way crit does not emulate")
                continue
            patterns = [pattern for pattern in converter.source_patterns if pattern in parts]
            specs = [[(parts[pattern][expert][0], int(self.checkpoint.header(parts[pattern][expert][1]).shape[0]),
                       self._activations(parts[pattern][expert][0])) for pattern in patterns]
                     for expert in range(value.shape[0])]
            if sum(rows for _, rows, _ in specs[0]) != value.shape[1]:
                raise SchemeError(f"allowance: {name}: its stored matrices' rows do not make its {value.shape[1]}")
            if any(declared for parts_ in specs for _, _, declared in parts_):
                found[attribute] = specs
        return found

    def _streamed(self, module, path):
        """{name: _StreamedExperts} of `module`'s fused expert parameters to decode expert by expert: those whose
        converter only stacks the experts' own matrices and joins them (MergeModulelist, then Concatenate) and that
        would take more than half the device's free memory in FP32 (stream_experts True: every such parameter;
        False: none)."""
        if self.stream_experts is False:
            return {}
        out = {}
        for name, value in module.state_dict(keep_vars=True).items():
            full = path + name
            if full not in self.converted or value.dim() != 3 or self._target(full) in self.members:
                continue
            converter, parts = self.converted[full]
            kinds = [type(operation).__name__ for operation in converter.operations]
            if not kinds or kinds[0] != "MergeModulelist" or set(kinds) - {"MergeModulelist", "Concatenate"} \
                    or any(len(sources) != value.shape[0] for sources in parts.values()):
                continue
            if self.stream_experts is None:
                if not str(self.device).startswith("cuda"):
                    continue
                free, _ = self.torch.cuda.mem_get_info(self.device)
                if value.numel() * 4 <= free // 2:
                    continue
            out[name] = _StreamedExperts(self, full, value)
        return out

    @staticmethod
    def _release(layer):
        """Put the meta parameters back for a released layer's streamed experts (their stored bytes go with them)."""
        for module in layer.modules():
            for attribute, value in list(vars(module).items()):
                if isinstance(value, _StreamedExperts):
                    del module.__dict__[attribute]
                    module._parameters[attribute] = value.placeholder

    def _stored_buffers_to_meta(self):
        """Put the decoder layers' persistent buffers the checkpoint stores on the meta device, as their parameters are:
        each layer's load supplies them. Modeling code that holds its experts as buffers in their stored codes would
        otherwise keep the whole model's experts real, on the host and, once placed, on the device."""
        for name, value in self.names.items():
            if isinstance(value, self.torch.nn.Parameter) or value.is_meta or not name.startswith("layers.") \
                    or not self.checkpoint.has(self._key(name)):
                continue
            owner, _, attribute = name.rpartition(".")
            self.skeleton.get_submodule(owner)._buffers[attribute] = self.names[name] = value.to("meta")

    def _place(self, module):
        """Move what `module` holds off the device (buffers it computed) onto it; meta tensors stay meta."""
        for child in module.modules():
            for group in (child._parameters, child._buffers):
                for key, tensor in group.items():
                    if tensor is not None and not tensor.is_meta and tensor.device != self.torch.device(self.device):
                        moved = tensor.to(self.device)
                        group[key] = (self.torch.nn.Parameter(moved, requires_grad=tensor.requires_grad)
                                      if isinstance(tensor, self.torch.nn.Parameter) else moved)

    def _load_outer(self):
        """Everything of the text model outside its decoder layers (embeddings, final norm or mixer, rotary
        frequencies)."""
        for name, child in self.skeleton.named_children():
            if child is not self.skeleton.layers:
                self._load(child, name + ".")
        for name, value in self.skeleton.state_dict(keep_vars=True).items():
            tensor = None if "." in name else self._tensor(name, value)
            if tensor is not None:
                setattr(self.skeleton, name, self.torch.nn.Parameter(tensor, requires_grad=False)
                        if isinstance(value, self.torch.nn.Parameter) else tensor)
        self._place(self.skeleton)

    def layer(self, index, upcoming=None):
        """Decoder layer `index` with its parameters and the persistent buffers the checkpoint stores (such as a
        layer scalar), weights dequantized to FP32, on the device. Its stored tensors arrive in one transfer, read
        ahead while the previous layer ran where the checkpoint stages reads (Checkpoint.stage); `upcoming`, the
        layer to load next, is read while this one runs."""
        placed = None
        if hasattr(self.checkpoint, "stage"):
            ahead, self.ahead = self.ahead, None
            staged = ahead[1].result() if ahead is not None else None   # the host buffer is shared: finish it
            if ahead is None or ahead[0] != index:
                staged = self._stage(index)
            if staged is not None:
                placed = self.checkpoint.place(*staged, self.device)
            if upcoming is not None:
                if self.reader is None:
                    from concurrent.futures import ThreadPoolExecutor
                    self.reader = ThreadPoolExecutor(1)
                self.ahead = (upcoming, self.reader.submit(self._stage, upcoming))
        try:
            module = self._load(self._restore(index), f"layers.{index}.")
        finally:
            if placed is not None:
                self.checkpoint.placed = {}
        if placed is not None:
            self._own(module, placed)
        return module

    def _restore(self, index):
        """Decoder layer `index` with the buffers it computed when built (self.built) where a release left meta ones."""
        layer = self.skeleton.layers[index]
        for name, buffer in self.built[index].items():
            owner, _, attribute = name.rpartition(".")
            module = layer.get_submodule(owner) if owner else layer
            if module._buffers.get(attribute) is not None and module._buffers[attribute].is_meta:
                module._buffers[attribute] = buffer
        return layer

    def _stage(self, index):
        """(buffer, layout) of decoder layer `index`'s stored tensors read into the host buffer, or None when it has
        none to stage or more than STAGE_LIMIT bytes. Its embedding tables' tensors are left out: they are gathered
        by rows, never read whole."""
        if self.layer_keys is None:
            self.layer_keys = {}
            pattern = re.compile(re.escape(self.prefix) + r"layers\.(\d+)\.")
            for key in self.checkpoint.where:
                found = pattern.match(key)
                if found:
                    self.layer_keys.setdefault(int(found.group(1)), []).append(key)
        path = f"layers.{index}."
        tables = [path + sub for sub, child in self.skeleton.layers[index].named_modules()
                  if isinstance(child, self.torch.nn.Embedding)]
        skip = {key for name in tables if name + ".weight" in self.converted
                for sources in self.converted[name + ".weight"][1].values() for _, key in sources}
        skip.update(key for name in tables for key in self.members.get(self._target(name + ".weight"), ()))
        stems = tuple(self._key(name + ".weight")[: -len("weight")] for name in tables)
        keys = [key for key in self.layer_keys.get(index, ()) if key not in skip and not key.startswith(stems)]
        if not keys or sum(self.checkpoint.info[key].nbytes for key in keys) > STAGE_LIMIT:
            return None
        self.host, layout = self.checkpoint.stage(keys, self.host, pin=str(self.device).startswith("cuda"))
        return self.host, layout

    def _own(self, module, placed):
        """Give every tensor of `module` that is a view of the placed copy (a stored FP32 tensor as it is) its own
        memory, so the copy is freed once the layer is loaded."""
        storage = placed.untyped_storage().data_ptr()
        for child in module.modules():
            for group in (child._parameters, child._buffers):
                for key, tensor in group.items():
                    if tensor is not None and not tensor.is_meta and tensor.untyped_storage().data_ptr() == storage:
                        group[key] = (self.torch.nn.Parameter(tensor.clone(), requires_grad=tensor.requires_grad)
                                      if isinstance(tensor, self.torch.nn.Parameter) else tensor.clone())

    def _config_dt_limit(self, layer):
        """Mamba-2 mixers take the model's own dt limit. transformers sets some mixers' limit to
        (time_step_min, inf) although config.json declares time_step_limit (usually [0, inf]) and the model's own
        kernels (mamba_chunk_scan_combined) apply that; the clamp makes long-memory heads forget, which shows
        as retrieval failing beyond ~64K tokens and as drift against engines that follow the config."""
        limit = getattr(self.config, "time_step_limit", None)
        if not isinstance(limit, (list, tuple)) or len(limit) != 2:
            return
        lo, hi = (float(v) for v in limit)
        for module in layer.modules():
            current = getattr(module, "time_step_limit", None)
            if isinstance(current, tuple) and len(current) == 2 and tuple(map(float, current)) != (lo, hi):
                module.time_step_limit = (lo, hi)

    def _implementation(self, implementation):
        """Point the model's attention (and the masks its forward builds) at `implementation` ("eager" or
        self.chunked)."""
        if self.canary == "kv_shift":
            implementation = self._shifted(implementation)
        for config in self.configs:
            config._attn_implementation = implementation

    def _shifted(self, implementation):
        """The kv_shift canary's attention implementation in place of `implementation` (_shifted_attention),
        registered with the same masks; the first call marks the canary as applying (canary_applies)."""
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface
        name = f"crit_kv_shift_{implementation}"
        _SHIFTING["reference"] = self
        if name not in AttentionInterface._global_mapping:
            inner = _shifted_attention(implementation)

            def attention(*args, **kwargs):
                if _SHIFTING["reference"] is not None:
                    _SHIFTING["reference"].canary_applies = True
                return inner(*args, **kwargs)
            AttentionInterface.register(name, attention)
            AttentionMaskInterface.register(name, AttentionMaskInterface._global_mapping[implementation])
        return name

    def _layer_count(self):
        return min(len(self.skeleton.layers), self.config.num_hidden_layers)

    def _forward(self, ids, stand_in, cache=None, use_cache=False):
        """Run the model's own forward on `ids` with decoder layer i replaced by stand_in(i) (its weights never
        read), after the prompt `cache` holds (use_cache: let the forward create one); returns the forward's output."""
        layers = self.skeleton.layers
        for i, layer in enumerate(layers):
            layer.forward = stand_in(i)
        try:
            return self.skeleton(input_ids=self.torch.tensor([ids], device=self.device), past_key_values=cache,
                                 use_cache=use_cache or cache is not None)
        finally:
            for layer in layers:
                layer.__dict__.pop("forward", None)

    def _capture(self, ids, cache=None, use_cache=False):
        """[(args, kwargs, slot)] per decoder layer: what the model's forward hands each layer for `ids`."""
        count = self._layer_count()
        calls, handed = [None] * count, []

        def stand_in(i):
            def forward(*args, **kwargs):
                slot, hidden = _hidden(args, kwargs)
                if i >= count or i != len(handed) or (i and hidden is not handed[-1]):
                    raise _NotChained(f"the model's forward calls decoder layer {i} after {len(handed)} calls, not "
                                      f"each layer once in order on the previous layer's output")
                calls[i] = (args, kwargs, slot)
                handed.append(hidden)
                if i == count - 1:
                    raise _Captured
                return self._returned(hidden)
            return forward
        try:
            self._forward(ids, stand_in, cache, use_cache)
        except _Captured:
            return calls
        raise SchemeError("the model's forward did not call every decoder layer")

    def _tail(self, ids, final):
        """The model's own forward after its decoder layers (final norm, mixer) on the last layer's output. It runs
        without a cache: the tail acts on each position's hidden state, and a cache must not be advanced twice."""
        last = self._layer_count() - 1
        out = self._forward(ids, lambda i: lambda *args, **kwargs: self._returned(
            final if i == last else _hidden(args, kwargs)[1]))
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    def chained(self):
        """Whether the model's forward calls each decoder layer once, in order, on the previous layer's output, as
        the layer-streamed orders need (probed once, on a two-token text, with the outer modules loaded)."""
        if getattr(self, "chain", None) is None:
            with self.torch.no_grad():
                self._load_outer()
                self._implementation("eager")
                try:
                    self._capture([0, 1])
                    self.chain = True
                except _NotChained:
                    self.chain = False
                except ValueError as exc:
                    # the forward unpacks more from a layer than its hidden state (GLM-5.3-Flash's layers return the
                    # indexer's picks beside it): the stand-ins return as many, the rest None, and the probe again
                    found = re.search(r"not enough values to unpack \(expected (\d+), got 1\)", str(exc))
                    if found is None or self.outputs:
                        raise
                    self.outputs = int(found[1]) - 1
                    try:
                        self._capture([0, 1])
                        self.chain = True
                    except _NotChained:
                        self.chain = False
        return self.chain

    outputs = 0   # what a decoder layer returns beside its hidden state, for the forward to unpack (chained)

    def _returned(self, hidden):
        """A stand-in layer's return: the hidden state, with None for each further output the forward unpacks."""
        return (hidden,) + (None,) * self.outputs if self.outputs else hidden

    def _kept(self, out):
        """The hidden state of a decoder layer's output: its first where it returns more. The chained orders hand the
        next layer what the forward handed it when captured, where the stand-ins returned None beside the hidden
        state, so an output beside it is refused unless it is None too."""
        if not (self.outputs and isinstance(out, tuple)):
            return out
        if any(extra is not None for extra in out[1:]):
            raise SchemeError("a decoder layer returns more than its hidden state for the next one to read, which the "
                              "layer-streamed orders do not hand on")
        return out[0]

    def _called_margin(self):
        """The device bytes _called_texts keeps free: CALLED_FREE_SHARE of the device's memory (the host's on a CPU)."""
        torch = self.torch
        if str(self.device).startswith("cuda"):
            total = torch.cuda.mem_get_info(self.device)[1]
        else:
            total = _host_memory()
        return int(total * CALLED_FREE_SHARE)

    def _called_chunk(self, chunk, length, margin):
        """The tokens a chunk of a `length`-token text takes in _called_texts: at most `chunk`, and few enough that the
        forward's tensors that grow with chunk x length (an eager attention's FP32 scores and their softmax over every
        head) fit the free margin, a power of two of at least 16."""
        heads = int(getattr(self.config, "num_attention_heads", 0) or 1)
        fits = max(1, margin // max(1, 2 * 4 * heads * length))   # scores and probabilities, FP32 each
        size = 1 << max(4, fits.bit_length() - 1)
        return max(16, min(chunk, size))

    def _called_texts(self, texts, chunk, long, log, check):
        """Each text through the model's own forward in chunks of at most `chunk` tokens that resume the cache it
        builds (on the device), every decoder layer loaded when the forward calls it and kept while room stays free:
        the margin (_called_margin), or 1.5 times the chunk before's peak over the memory it started with where that
        is more, made before each chunk and at each load (released first: the layer whose next call is furthest away
        in the order each chunk calls them, as the first chunk recorded it; a looped span longer than the resident
        layers missed on every call when the layer called longest ago went first), each chunk as large as the margin
        holds its tensors (_called_chunk). A forward that returns no cache runs the text whole. Returns per text (its
        chunks' ids, their final hidden states [1][n][hidden] on the CPU: the forward's own output, its tail
        included)."""
        torch = self.torch
        resident = {}   # layer index -> the loaded layer
        margin = self._called_margin()
        room = [margin]   # the bytes kept free: the margin, or what the chunk before took beyond its start
        cuda = str(self.device).startswith("cuda")
        order, at = [], [0]   # the layers a chunk calls, in order (the first chunk's), and the call under way

        def furthest():
            """The resident layer called next last (never again in a chunk: first), from call at[0] on."""
            if not order:
                return next(iter(resident))
            n = len(order)

            def distance(index):
                return next((d for d in range(1, n + 1) if order[(at[0] + d) % n] == index), n + 1)
            return max(resident, key=distance)

        def free():
            return torch.cuda.mem_get_info(self.device)[0] if str(self.device).startswith("cuda") else 1 << 62

        def release(index):
            layer = resident.pop(index)
            self._release(layer)
            layer.to("meta")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def stand_in(i):
            def forward(*args, **kwargs):
                check()
                if recording[0]:
                    order.append(i)
                elif order and order[at[0] % len(order)] != i:   # this chunk calls them otherwise: forget the order
                    order.clear()
                layer = resident.pop(i, None)
                if layer is None:
                    while resident and free() < room[0]:
                        release(furthest())
                    layer = self.layer(i)
                resident[i] = layer
                at[0] += 1
                # its own forward, not the stand-in
                return self._skip(i, args, kwargs, type(layer).forward(layer, *args, **kwargs))
            return forward

        outputs, recording = [], [True]
        try:
            for t, ids in enumerate(texts):
                started, pieces, cache = time.time(), [], None
                self._implementation(self.chunked if t in long else "eager")
                size = self._called_chunk(chunk, len(ids), margin)
                cut = [ids[c:c + size] for c in range(0, len(ids), size)]
                pending = list(cut)
                while pending:
                    piece = pending.pop(0)
                    check()
                    at[0] = 0
                    while resident and free() < room[0]:
                        release(furthest())
                    if cuda:
                        torch.cuda.reset_peak_memory_stats(self.device)
                        before = torch.cuda.memory_allocated(self.device)
                    out = self._forward(piece, stand_in, cache, use_cache=True)
                    recording[0] = False
                    if cuda:   # its peak over its start, the layers it loaded included (the safe side)
                        room[0] = max(margin, int(1.5 * (torch.cuda.max_memory_allocated(self.device) - before)))
                    cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
                    if cache is None and pending:   # the next chunk would start cold: the text is one pass instead
                        log(f"texts called: text {t + 1}/{len(texts)}: the forward gives no cache to resume; the "
                            "text runs whole")
                        cut, pending = [ids], [ids]
                        del out
                        continue
                    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    pieces.append(hidden.to("cpu"))
                    del out
                outputs.append((cut, pieces))
                del cache
                log(f"texts called: text {t + 1}/{len(texts)} ({len(ids):,} tokens) {time.time() - started:.1f}s, "
                    f"{len(resident)} layers resident")
        finally:
            while resident:
                release(next(iter(resident)))
        return outputs

    def identity(self, model_sha):
        """What the prompt states and scores the reference stores depend on besides their ids."""
        import transformers
        device = self.torch.cuda.get_device_name(self.device) if str(self.device).startswith("cuda") else "cpu"
        return {"reference": REFERENCE_VERSION, "transformers": transformers.__version__,
                "torch": self.torch.__version__, "device": device, "model_sha256": model_sha,
                **({"activations": "declared"} if self.declared else {}),
                **({"dtype": str(self.dtype).removeprefix("torch.")} if self.dtype is not None else {}),
                **({"canary": self.canary} if self.canary else {}),
                # the head's logits multiplied before the cap (logit_multiplier): scores stored without it differ
                **({"logit_multiplier": logit_multiplier(self.config)} if logit_multiplier(self.config) != 1.0 else {}),
                **({} if self.chained() else {"layers": "called"}),
                **({"forms": [f"{name}@{FORM_VERSIONS.get(name, 1)}" for name in self.forms]} if self.forms else {}),
                # Only attention with sinks runs its long texts otherwise (chunked_sink_attention).
                **({"long_attention": self.chunked} if self.chunked != CHUNKED else {})}

    @staticmethod
    def _register():
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, eager_mask, sdpa_mask
        AttentionInterface.register(CHUNKED, chunked_attention)
        AttentionMaskInterface.register(CHUNKED, sdpa_mask)
        AttentionInterface.register(CHUNKED_SINKS, chunked_sink_attention)
        AttentionMaskInterface.register(CHUNKED_SINKS, eager_mask)

    @staticmethod
    def _cache_of(calls):
        """The cache the forward hands its decoder layers (None without one)."""
        from transformers.cache_utils import Cache
        args, kwargs, _ = calls[0]
        return next((value for value in (*args, *kwargs.values()) if isinstance(value, Cache)), None)

    def _resume(self, ids, state):
        """_capture for `ids` after the prompt `state` holds."""
        if state.cache is None and not state.files:
            calls = self._capture(ids, use_cache=True)   # a prompt's first chunk: the forward makes the cache
            state.adopt(self._cache_of(calls))
            return calls
        if state.cache is None:   # a stored prompt: a fresh cache from the forward, made the prompt's
            state.restore(self._cache_of(self._capture(ids[:1], use_cache=True)), self.device)
        return self._capture(ids, state.cache)

    def _stream(self, passes, log, check, label=""):
        """Run `passes` through the decoder layers, each layer loaded once: first capture what the forward hands
        every layer for each pass, then layer by layer run every pass, its cache layer (a pass with a PromptState)
        on the device only while it runs. Returns each pass's last layer output."""
        torch = self.torch
        count = self._layer_count()
        records, states = [], []
        for p in passes:
            check()
            self._implementation(self.chunked if p.long else "eager")
            state = p.state
            if state is None:
                calls = self._capture(p.ids)
            else:
                try:
                    calls = self._resume(p.ids, state)
                except RESUME_ERRORS as exc:
                    raise CacheUnsupported(f"the model's forward cannot resume its cache ({exc})") from exc
            states.append(_hidden(*calls[0][:2])[1])
            records.append(calls)
        for index in range(count):
            started = time.time()
            layer = self.layer(index, index + 1 if index + 1 < count else None)
            loaded = time.time() - started
            for s, (p, calls) in enumerate(zip(passes, records)):
                check()
                self._implementation(self.chunked if p.long else "eager")
                args, kwargs, slot = calls[index]
                if slot == 0:
                    args = (states[s],) + tuple(args[1:])
                else:
                    kwargs = dict(kwargs, hidden_states=states[s])
                if p.state is not None:
                    p.state.enter(index, self.device)
                states[s] = self._kept(self._skip(index, args, kwargs, layer(*args, **kwargs)))
                if p.state is not None:
                    p.state.leave(index, p.keep)
                calls[index] = None
            self._release(layer)
            layer.to("meta")
            del layer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log(f"{label}layer {index + 1}/{count} {time.time() - started:.1f}s (load {loaded:.1f}s)")
        return states

    def _capture_job(self, job):
        """Capture what the forward hands each layer for prompt chunk `job` when the cache state its forward reads
        is the state the chunk-major order hands it: every layer it reads having run exactly the chunks before it.
        Returns whether it did; if not, job.waiting names the layers read too early, and nothing is changed."""
        prompt = job.prompt
        self._implementation(self.chunked if job.long else "eager")
        if job.chunk == 0:
            try:
                calls = self._capture(job.ids, use_cache=True)   # the forward makes the cache
                prompt.state.adopt(self._cache_of(calls))
            except RESUME_ERRORS as exc:
                raise CacheUnsupported(f"the model's forward cannot resume its cache ({exc})") from exc
        else:
            cache, before = prompt.state.cache, prompt.own[job.chunk - 1]
            before.apply(cache)
            calls, seen = None, set()
            try:
                with _watched(cache) as seen:
                    calls = self._capture(job.ids, cache)
            except RESUME_ERRORS as exc:
                if all(prompt.done[j] == job.chunk for j in seen):
                    raise CacheUnsupported(f"the model's forward cannot resume its cache ({exc})") from exc
            job.waiting = {j for j in seen if prompt.done[j] != job.chunk}
            if calls is None or job.waiting:
                before.apply(cache)
                return False
        prompt.own.append(_Own(prompt.state.cache, prompt.state.paged))
        for follower in prompt.followers:
            if follower.shared == job.chunk + 1:
                self._fork(follower, prompt)
        # The job carries its hidden states on the host; the calls (every layer's handed the same tensor) do not.
        job.hidden = _hidden(*calls[0][:2])[1].to("cpu")
        job.calls = [((None,) + tuple(args[1:]), kwargs, slot) if slot == 0 else
                     (args, dict(kwargs, hidden_states=None), slot) for args, kwargs, slot in calls]
        return True

    @staticmethod
    def _runnable(job):
        """Whether prompt chunk `job` can run its next layer: its prompt has run that layer on the chunks before it."""
        return job.calls is not None and job.at < len(job.calls) and job.prompt.done[job.at] == job.chunk

    def _run_job(self, job, layer):
        """Run decoder layer job.at on prompt chunk `job`, with its cache as the chunk-major order holds it then: the
        cache's own attributes as the forward left them for this chunk, and every other layer whose state the layer
        reads as far as that order has run it (raises _OrderUnsafe otherwise)."""
        prompt, index = job.prompt, job.at
        self._implementation(self.chunked if job.long else "eager")
        args, kwargs, slot = job.calls[index]
        hidden = job.hidden.to(self.device)
        if slot == 0:
            args = (hidden,) + tuple(args[1:])
        else:
            kwargs = dict(kwargs, hidden_states=hidden)
        state, own = prompt.state, prompt.own[job.chunk]
        own.apply(state.cache)
        state.enter(index, self.device)
        with _watched(state.cache) as seen:
            out = self._kept(self._skip(index, args, kwargs, layer(*args, **kwargs)))
        if not own.held_by(state.cache, index):
            raise _OrderUnsafe("a decoder layer changes the cache's own state")
        early = sorted(j for j in seen if j != index and prompt.done[j] != job.chunk + (j < index))
        if early:
            raise _OrderUnsafe(f"decoder layer {index} reads the cache of layer {early[0]}")
        state.leave(index, True)
        prompt.done[index] += 1
        for follower in prompt.followers:
            if follower.shared == prompt.done[index]:
                self._fork_layer(follower, prompt, index)
        job.calls[index] = None
        job.at += 1
        job.hidden = out.to("cpu")

    def _fork(self, follower, leader):
        """Give `follower` its cache as the leader's after the chunks they share, the leader having just handed the
        last of them to the layers: a fresh cache from the forward with the leader's own attributes and what its
        forward keeps on the layers copied, every layer the leader has already left after those chunks in place
        (_fork_layer copies the others as it leaves them). The follower's next chunk can then be captured once the
        layers its forward reads are copied."""
        spec, tensors = _state(leader.state.cache, "cache.", skip=("layers",))
        kept = [_state(layer, f"{index}.", skip=leader.state.paged.get(index, ()))
                for index, layer in enumerate(leader.state.cache.layers)]
        state = follower.state
        self._implementation(self.chunked if follower.long else "eager")
        try:
            state.adopt(self._cache_of(self._capture(state.ids[:1], use_cache=True)))
        except RESUME_ERRORS as exc:
            raise CacheUnsupported(f"the model's forward cannot resume its cache ({exc})") from exc
        _apply(state.cache, spec, lambda path: tensors[path].to(self.device))
        state._grow(len(kept))
        for layer, (layer_spec, held) in zip(state.cache.layers, kept):
            _apply(layer, layer_spec, lambda path, held=held: held[path].to(self.device))
        follower.own = [None] * (follower.shared - 1) + [_Own(state.cache, state.paged)]
        for index, done in enumerate(follower.done):
            if done == follower.shared:
                self._place_forked(follower, index)

    def _fork_layer(self, follower, leader, index):
        """Copy the leader's state of decoder layer `index`, just stored after the chunks it shares with `follower`,
        to the follower: its bytes, so the follower resumes exactly where its own run of those chunks would."""
        name = PromptState._layer(index)
        source, target = leader.state, follower.state
        target._put(name, source._bytes(name), source.files[name])
        follower.done[index] = follower.shared
        if target.cache is not None:
            self._place_forked(follower, index)

    @staticmethod
    def _place_forked(follower, index):
        """Meta placeholders of a copied layer's state in the follower's cache, until the layer runs."""
        state = follower.state
        state._grow(index + 1)
        state._placeholders(state.cache.layers[index], *state._header(PromptState._layer(index)))

    def _layer_major(self, prompts, jobs, log, check):
        """Run every prompt chunk (jobs, in order per prompt) through the decoder layers, loading each layer when its
        turn comes and running every chunk it can on it before the next: always the lowest layer that has one. A
        chunk is captured once the layers whose state its forward reads have run the chunks before it (usually the
        first layer of each kind, so only the layers up to those run chunk by chunk), and retried as those layers
        advance. Returns the number of layer loads."""
        torch = self.torch
        count = self._layer_count()

        def capture(prompt):
            """Capture the prompt's next chunk once the layers its last attempt read too early have caught up."""
            for job in jobs:
                if job.prompt is not prompt or job.calls is not None or job.chunk != len(prompt.own):
                    continue
                if any(prompt.done[j] != job.chunk for j in job.waiting):
                    return
                check()
                if not self._capture_job(job):
                    return
        for prompt in prompts:
            capture(prompt)
        loads = 0
        while True:
            waiting = [job.at for job in jobs if self._runnable(job)]
            if not waiting:
                if all(job.calls is not None and job.at == count for job in jobs):
                    return loads
                raise _OrderUnsafe("no chunk can run: the forward reads the cache of layers that cannot run yet")
            index, started = min(waiting), time.time()
            layer = self.layer(index, index + 1 if index + 1 < count else None)
            loaded, ran, loads = time.time() - started, 0, loads + 1
            while True:
                ready = [job for job in jobs if job.at == index and self._runnable(job)]
                if not ready:
                    break
                for job in ready:
                    if job.at == index and self._runnable(job):
                        check()
                        self._run_job(job, layer)
                        ran += 1
                        for prompt in (job.prompt, *job.prompt.followers):
                            capture(prompt)
            self._release(layer)
            layer.to("meta")
            del layer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log(f"layer-major: layer {index + 1}/{count} {time.time() - started:.1f}s (load {loaded:.1f}s), "
                f"{ran} passes")

    def score_texts(self, texts, top_k, valid_vocab, scratch, log=print, long=(), check=lambda: None, chunk=None):
        """Every position of each text (a list of ids) teacher-forced: per text (target log-probabilities of ids[1:]
        [n - 1] float64, the top_k ids [n - 1, top_k] int64 and their log-probabilities [n - 1, top_k] float64).
        Texts run in chunks of `chunk` tokens (PROMPT_CHUNK) that resume the cache, all of them layer-major (_layer_major); the
        chunks' cache states are scratch files in `scratch`, removed after. Where the layer-major order is unsafe
        the texts run chunk-major, and a model whose cache cannot be resumed runs each text whole. The texts whose
        indices are in `long` use chunked_attention."""
        import shutil
        torch = self.torch
        self._register()
        scratch, count = Path(scratch), self._layer_count()
        chunk = chunk or PROMPT_CHUNK
        chunks = [[ids[c:c + chunk] for c in range(0, len(ids), chunk)] for ids in texts]
        self.memory = _StateMemory(_StateMemory.budget() if self.state_memory is None else self.state_memory)
        outputs, unsafe = None, None
        with torch.no_grad():
            self._load_outer()
            if not self.chained():
                log("reference: the forward does not call each decoder layer once in order; each text runs through "
                    "it, its layers loaded as it calls them")
                outputs = self._called_texts(texts, chunk, long, log, check)
                head, cap = self._head(valid_vocab)
                return [self._text_rows(ids, cut, hidden, head, cap, top_k, t in long, tail=False)
                        for t, (ids, (cut, hidden)) in enumerate(zip(texts, outputs))]
            try:
                prompts, jobs, paged = [], [], {}
                sharing = _shared_chunks(chunks, long) if self.share_prefixes else [(None, 0)] * len(texts)
                for t, (ids, (leader, shared)) in enumerate(zip(texts, sharing)):
                    state = PromptState(scratch / f"text-{t:03d}", {}, list(ids), self.memory, paged)
                    prompts.append(_Prompt(state, t in long, count, None if leader is None else prompts[leader], shared,
                                           chunk))
                    jobs += [_Job(prompts[-1], piece, c) for c, piece in enumerate(prompts[-1].chunks) if c >= shared]
                    if shared:
                        log(f"reference: text {t + 1} shares its first {shared * chunk:,} tokens with text "
                            f"{leader + 1}; they run once")
                try:
                    self._layer_major(prompts, jobs, log, check)
                    own = {id(prompt): [job.hidden for job in jobs if job.prompt is prompt] for prompt in prompts}
                    outputs = [own[id(prompt)] if prompt.leader is None else
                               own[id(prompt.leader)][:prompt.shared] + own[id(prompt)] for prompt in prompts]
                except _OrderUnsafe as exc:
                    unsafe = str(exc)   # (outside the handler, so the traceback frees the passes' tensors)
                del prompts, jobs
                if unsafe is not None:
                    log(f"reference: {unsafe}; the texts run chunk by chunk")
                    shutil.rmtree(scratch, ignore_errors=True)
                    self.memory = _StateMemory(self.memory.limit)
                    outputs = self._text_rounds(texts, chunks, long, scratch, log, check)
            except CacheUnsupported as exc:
                log(f"reference: the cache cannot be resumed ({exc}); each text runs whole")
                outputs = self._stream([_Pass(ids, t in long) for t, ids in enumerate(texts)], log, check, "texts: ")
                outputs, chunks = [[out] for out in outputs], [[ids] for ids in texts]
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
                self.memory = None
            head, cap = self._head(valid_vocab)
            return [self._text_rows(ids, pieces, hidden, head, cap, top_k, t in long)
                    for t, (ids, pieces, hidden) in enumerate(zip(texts, chunks, outputs))]

    def _text_rounds(self, texts, chunks, long, scratch, log, check):
        """score_texts' chunk-major order: round c runs every text's chunk c through all layers. Returns per text its
        chunks' last layer outputs."""
        paged = {}
        states = [PromptState(scratch / f"text-{t:03d}", {}, list(ids), self.memory, paged)
                  for t, ids in enumerate(texts)]
        outputs = [[] for _ in texts]
        for c in range(max(map(len, chunks), default=0)):
            todo = [t for t in range(len(texts)) if c < len(chunks[t])]
            passes = [_Pass(chunks[t][c], t in long, states[t], keep=True) for t in todo]
            for t, out in zip(todo, self._stream(passes, log, check, f"texts {c + 1}/{max(map(len, chunks))}: ")):
                outputs[t].append(out.to("cpu"))
        return outputs

    def _head_key(self):
        """The output head's stored key as crit's checkpoint view finds it: lm_head.weight at the checkpoint's root,
        else under a leading part of the decoder's prefix (a multimodal release's language_model.lm_head beside
        language_model.backbone.); where none is stored under those names, where transformers' renamings find it."""
        found = self.view.head_key(self.anchor)
        if found is None and getattr(self.skeleton, HEAD_TAKEN_OUT, None):   # build_skeleton took it out of the model
            found = self._key(getattr(self.skeleton, HEAD_TAKEN_OUT) + ".weight", "")
        return found if found is not None else self._key("lm_head.weight", "")

    def _head(self, valid_vocab):
        """(the output head [valid_vocab, hidden] in FP32 on the device, (the logits' multiplier, the final logit
        soft-cap or None)): logit_multiplier's factor applies before the cap."""
        self.tables.clear()
        stored = self._head_key()
        tied = not _stored_tensor(self.checkpoint, stored) and getattr(self.config, "tie_word_embeddings", False)
        embedding = next(name for name, module in self.skeleton.named_modules()
                         if module is self.skeleton.get_input_embeddings())
        base = (self._key(embedding + ".weight") if tied else stored)[: -len(".weight")]
        head = self.checkpoint.dense(base, self.device)[:valid_vocab]
        if self.canary == "coarse_weights":   # the output head is a weight matrix too
            head = coarse_grid(head)
        if self.dtype is not None:   # the baseline's head: its 16-bit values, the product accumulated in FP32
            head = head.to(self.dtype).float()
        # The allowance's pass: the head's inputs quantized as the checkpoint declares for it (FP8 per token, typically).
        self.head_inputs = self._activations(base) if self.declared else None
        return head, (logit_multiplier(self.config), getattr(self.config, "final_logit_softcapping", None))

    def _text_rows(self, ids, pieces, outputs, head, cap, top_k, long, tail=True):
        """score_texts' rows of one text from its pieces' (consecutive chunks of ids) last layer outputs, through the
        model's tail (tail; else outputs are the forward's final hidden states) and head, SCORE_ROWS positions at a
        time. cap: _head's (multiplier, soft-cap)."""
        torch = self.torch
        rows, start = [], 0
        for piece, out in zip(pieces, outputs):
            self._implementation(self.chunked if long else "eager")
            # FP32 rows: the baseline's 16-bit hidden states as they are, a product of 16-bit values accumulated in FP32.
            hidden = (self._tail(piece, out.to(self.device)) if tail else out.to(self.device))[0].float()
            rows.append(self._head_rows(hidden, ids[start + 1:start + len(piece) + 1], head, cap, top_k))
            start += len(piece)
        return tuple(torch.cat(part) for part in zip(*rows))

    def _head_rows(self, hidden, targets, head, cap, top_k):
        """score_texts' rows of final hidden states [n][hidden] whose first ones predict the ids `targets`: their
        log-probabilities, the top_k ids and theirs, SCORE_ROWS positions at a time. cap: _head's."""
        torch = self.torch
        multiplier, cap = cap
        targets = torch.tensor(targets, dtype=torch.int64, device=self.device)
        found = [(torch.empty(0, dtype=torch.float64), torch.empty(0, top_k, dtype=torch.int64),
                  torch.empty(0, top_k, dtype=torch.float64))]
        for row in range(0, len(targets), SCORE_ROWS):
            rows = hidden[row:row + SCORE_ROWS][:len(targets) - row]
            if self.head_inputs:
                from ..limits.schemes import quantize_activations
                rows = quantize_activations(rows, *self.head_inputs)
            logits = rows @ head.T
            if multiplier != 1.0:
                logits = logits * multiplier
            if cap:
                logits = torch.tanh(logits / cap) * cap
            logprobs = torch.log_softmax(logits.double(), dim=-1)
            block = targets[row:row + SCORE_ROWS]
            top = logprobs.topk(top_k, dim=-1)
            found.append((logprobs.gather(1, block[:, None])[:, 0].cpu(), top.indices.cpu(), top.values.cpu()))
        return tuple(torch.cat(part) for part in zip(*found))


def reference_of(model, device="cuda", **options):
    """The reference of a checkpoint: StreamingReference, or for a model that writes canvases (canvas_length in its
    config) canvases.CanvasReference, whose scores are of noised canvases."""
    if canvas_length(_model_config(model)):
        from .canvases import CanvasReference
        return CanvasReference(model, device, **options)
    return StreamingReference(model, device, **options)


def scores_identity(prepared, top_k):
    """The identity a run asks of the stored scores of `prepared`'s quality texts (fixed.load): every key a reference
    writes that does not depend on the machine it ran on."""
    from . import fixed
    canvas = prepared.get("canvases")
    return {"model_sha256": prepared["model"]["sha256"], "reference": REFERENCE_VERSION,
            **({"canvas": canvas_identity(canvas["length"])} if canvas else {}),
            **fixed.identity(fixed.texts(prepared), top_k, prepared["valid_vocab"])}


def canvas_identity(length):
    """What the scores of noised canvases of `length` tokens depend on besides the texts."""
    from crit_core.canvas import SHARE
    return {"length": length, "noise": SHARE}


def _prompts(reference, names, layout):
    """score_texts' prompt lengths of the texts `names` (layout: {text id: (set, prompt tokens)}), for a reference that
    scores canvases, which begin anew where a text's prompt ends."""
    return {"prompts": [layout[name][1] for name in names]} if reference.canvas else {}


def logit_multiplier(config):
    """The factor a model's own head multiplies its logits by before any soft-cap, from the config keys transformers'
    causal LMs read for it: output_multiplier and logit_scale multiply, logits_scaling divides; 1.0 where none is
    set. The reference applies the head itself (build_skeleton drives the base model), so it applies this too."""
    factor = 1.0
    for key in ("output_multiplier", "logit_scale"):
        value = getattr(config, key, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            factor *= float(value)
    value = getattr(config, "logits_scaling", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value:
        factor /= float(value)
    return factor


def scoring_parts(model):
    """How many parts store_texts scores the texts of `model` in: a checkpoint of more than PARTED_BYTES takes hours,
    which a stop must not lose, and each part reads its layers once more, minutes of them. One for a smaller one."""
    from crit_core.model import open_model
    try:
        size = sum(shard.path.stat().st_size for shard in open_model(model).weight_files())
    except (OSError, ValueError):   # the reference itself says what is wrong with it
        return 1
    return SCORING_PARTS if size > PARTED_BYTES else 1


def _text_parts(texts, count, chunk):
    """The text ids of `texts` ({id: (ids, long)}) in at most `count` parts of about as many tokens each. Texts that
    begin with the same chunk of `chunk` tokens stay together, as score_texts runs what they share once."""
    alike = {}
    for name, (ids, long) in texts.items():
        alike.setdefault((bool(long), tuple(ids[:chunk])), []).append(name)
    parts = [[] for _ in range(max(1, count))]
    sizes = [0] * len(parts)
    for names in sorted(alike.values(), key=lambda names: -sum(len(texts[n][0]) for n in names)):
        at = sizes.index(min(sizes))
        parts[at] += names
        sizes[at] += sum(len(texts[n][0]) for n in names)
    return [part for part in parts if part]


def _scored_in_parts(reference, texts, top_k, valid_vocab, data, model_sha, log, check, layout, store, parts):
    """_scored for the exact pass, as lists: each part of the texts (_text_parts) is stored beside `store` once it is
    scored, so a pass that was stopped goes on from its last finished part."""
    from . import fixed
    found, groups = {}, _text_parts(texts, parts, PROMPT_CHUNK)
    for number, names in enumerate(groups, 1):
        part = {name: texts[name] for name in names}
        identity = dict(reference.identity(model_sha), **fixed.identity(part, top_k, valid_vocab))
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        place = f"{store}{PARTS}/{digest}"
        stored = fixed.load(data, identity, place) if len(groups) > 1 else None
        if stored is not None:
            log(f"reference: part {number} of {len(groups)} was scored before this run")
            rows = {name: tuple([row[key] for row in stored[name]] for key in ("logprob", "top_ids", "top_logprobs"))
                    for name in names}
        else:
            if len(groups) > 1:
                log(f"reference: part {number} of {len(groups)}: {len(names)} texts")
            rows = {name: tuple(values.tolist() for values in row) for name, row in _scored(
                reference, part, top_k, valid_vocab, Path(data) / store / "scratch", log, check, layout).items()}
            if len(groups) > 1:
                fixed.write(data, identity, rows, place)
        found.update(rows)
    return {name: found[name] for name in texts}


def store_texts(reference, texts, top_k, valid_vocab, data, model_sha, log=print, check=lambda: None, spread=None,
                layout=None, store=STORE, budget=None, parts=1):
    """Score every fixed text once per identity and store the scores under prepared data folder `data`
    (crit_eval.quality.fixed: each position's target log-probability, top_k ids and their log-probabilities, with the identity:
    the reference's, top_k, valid_vocab and every text's ids). texts: {text id: (ids, long)}. Returns how they were
    obtained: "stored" when the data holds them under the same identity, else "scored" with its seconds and bytes.
    spread (protocol quality.spread) with layout ({text id: (set, prompt tokens)}): the texts of at least
    spread["from_tokens"] tokens are scored once more under spread["perturbation"] (store_spread), the model's own
    arithmetic perturbed as an engine's would be, and how far that run lands from the stored scores is stored per set
    and path (fixed.write_spread), the spread a run judges those sets against; "spread" says whether it was stored,
    scored or probed (store_spread). store: the scores' folder (crit_eval.quality.fixed STORE). budget: the drift
    budget the spread's probe is measured against (protocol quality.thresholds). parts: how many parts the texts are
    scored in (scoring_parts); a stopped run's finished parts are read, not scored again."""
    import shutil
    from . import fixed
    identity = dict(reference.identity(model_sha), **fixed.identity(texts, top_k, valid_vocab))
    positions = sum(len(ids) - 1 for ids, _ in texts.values())
    if fixed.load(data, identity, store) is not None:
        out = {"method": "stored", "positions": positions}
    else:
        shutil.rmtree(Path(data) / store, ignore_errors=True)
        started = time.time()
        size = fixed.write(data, identity, _scored_in_parts(reference, texts, top_k, valid_vocab, data, model_sha, log,
                                                            check, layout, store, parts), store)
        shutil.rmtree(Path(data) / (store + PARTS), ignore_errors=True)
        out = {"method": "scored", "seconds": round(time.time() - started, 1), "positions": positions, "bytes": size}
    if spread and layout:
        out["spread"] = store_spread(reference, texts, top_k, valid_vocab, data, identity, spread, layout, log, check,
                                     store, budget)
    return out


SPREAD_PERTURBATIONS = ("tf32",)


def store_spread(reference, texts, top_k, valid_vocab, data, identity, rule, layout, log=print, check=lambda: None,
                 store=STORE, budget=None):
    """The reference's own spread on the texts of at least rule["from_tokens"] tokens (store_texts): scored once more
    under rule["perturbation"] and compared with the stored scores by crit_eval.reports.metrics.text_quality per set and path
    (SET/prompt: the prompt positions, SET/served: the continuation's), stored with the identity plus the perturbation
    (fixed.write_spread). "tf32": the FP32 matmuls run with TF32 inputs (10-bit mantissas, about 1e-3 relative), the
    size of perturbation a BF16 or FP8 engine's arithmetic introduces, so a model that amplifies rounding (routing
    near-ties, hard top-k, a recurrent state) shows how far such an engine must be expected to land; FP32 rounding alone
    (another chunking, 1e-6) proved a hundred times too small on a sparse MoE model. On a device without TF32 (the
    CPU) the pass is the same arithmetic and the spread is zero. With rule["probe"] and a budget, the texts shorter
    than probe["below_tokens"] run first, and the longer ones only when the probe's spread is not tiny (_spread_tiny):
    a spread stored so holds the probed sets and names the texts it skipped (spread_skipped), whose sets are judged
    against the budget alone. Returns "stored", "scored", "probed" (the longer texts skipped) or "none" (no text that
    long)."""
    from . import fixed
    perturbation = rule.get("perturbation", "tf32")
    if perturbation not in SPREAD_PERTURBATIONS:
        raise SystemExit(f"quality.spread.perturbation must be one of {', '.join(SPREAD_PERTURBATIONS)}")
    long_texts = {name: ids_long for name, ids_long in texts.items() if len(ids_long[0]) >= int(rule["from_tokens"])}
    spread_identity = {**identity, "spread_perturbation": perturbation, "spread_texts": sorted(long_texts)}
    if not long_texts:
        return "none"
    if fixed.load_spread(data, spread_identity, store) is not None:
        return "stored"
    probe = rule.get("probe") if budget else None
    first = [name for name in long_texts if probe is None or len(long_texts[name][0]) < int(probe["below_tokens"])]
    later = [name for name in long_texts if name not in first]
    if not first or not later:
        first, later = list(long_texts), []
    log(f"reference spread: {len(first)} text(s) scored again with {perturbation} matmuls"
        + (f" (the {len(later)} of at least {int(probe['below_tokens']):,} tokens only if their spread is not tiny)"
           if later else ""))
    rows = _spread_rows(reference, {name: long_texts[name] for name in first}, top_k, valid_vocab, data, store, log,
                        check, layout)
    sets = _spread_sets(rows, fixed.load(data, identity, store), layout)
    skipped = []
    if later:
        tiny = _spread_tiny(sets, budget, float(rule["factor"]), float(probe["margin"]))
        if tiny:
            skipped = sorted(later)
            log(f"reference spread: below 1/{probe['margin']:g} of the budget over factor on every probed set; "
                f"{', '.join(skipped)} not scored again (their sets are judged against the budget alone)")
        else:
            log(f"reference spread: not tiny on the probed sets; {len(later)} more text(s) scored again")
            rows.update(_spread_rows(reference, {name: long_texts[name] for name in later}, top_k, valid_vocab, data,
                                     store, log, check, layout))
            sets = _spread_sets(rows, fixed.load(data, identity, store), layout)
    for name, row in sets.items():
        log(f"reference spread {name}: KLD mean {row['kld_mean']:.2e}, p99 {row['kld_p99']:.2e}, "
            f"PPL x{row['ppl_ratio']:.4f} over {row['targets']:,} positions")
    fixed.write_spread(data, {**spread_identity, **({"spread_skipped": skipped,
                                                      "spread_probe": {key: probe[key] for key in ("below_tokens",
                                                                                                   "margin")}}
                                                     if skipped else {})}, sets, store)
    return "probed" if skipped else "scored"


def _scored(reference, texts, top_k, valid_vocab, scratch, log, check, layout):
    """{text id: rows} of `texts` ({id: (ids, long)}) scored by `reference` (score_texts), the long ones with chunked
    attention, layout {id: (set, prompt tokens)}: every pass (the exact one, the spread's, the allowance's, the
    baseline's, a canary's)."""
    names = list(texts)
    rows = reference.score_texts([texts[name][0] for name in names], top_k, valid_vocab, scratch, log=log,
                                 long={i for i, name in enumerate(names) if texts[name][1]}, check=check,
                                 **_prompts(reference, names, layout))
    return dict(zip(names, rows))


def _spread_rows(reference, texts, top_k, valid_vocab, data, store, log, check, layout):
    """{text id: rows} of `texts` ({id: (ids, long)}) scored with TF32 matmuls (store_spread)."""
    torch = reference.torch
    previous = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    try:
        return _scored(reference, texts, top_k, valid_vocab, Path(data) / store / "scratch-spread", log, check,
                       layout)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def _set_rows(rows, stored, layout):
    """{"SET/path": (the stored rows, the run's rows in an engine's form)} of a run's rows ({text id: (target, top ids,
    top log-probabilities)} tensors), the texts' positions split as crit_eval.run.quality_checks.run_quality splits
    them (SET/prompt: the prompt positions, SET/served: the continuation's); a path without positions left out."""
    parts = {}
    for name, (target, top, values) in rows.items():
        again = [{"logprob": lp, "top": [[int(i), float(v)] for i, v in zip(ids, tops)]}
                 for lp, ids, tops in zip(target.tolist(), top.tolist(), values.tolist())]
        set_name, prompt = layout[name]
        last = prompt - 1
        for part, pick in (("prompt", slice(0, last)), ("served", slice(last, None))):
            reference_rows, found = parts.setdefault(f"{set_name}/{part}", ([], []))
            reference_rows += stored[name][pick]
            found += again[pick]
    return {name: pair for name, pair in parts.items() if pair[1]}


def _spread_sets(rows, stored, layout):
    """{"SET/path": text_quality row} of a run's rows against the stored scores (_set_rows)."""
    from ..reports import metrics
    return {name: metrics.text_quality(*pair) for name, pair in _set_rows(rows, stored, layout).items()}


def _spread_tiny(sets, budget, factor, margin):
    """Whether every set and path's spread stays below 1/margin of the level where it would raise a limit
    (crit_eval.run.quality_checks.set_limits: the budget over factor), the perplexity ratio judged on the served
    positions only (protocol quality.prompt_perplexity)."""
    for name, row in sets.items():
        if row["kld_mean"] * factor * margin > budget["kld_mean_max"] or \
                row["kld_p99"] * factor * margin > budget["kld_p99_max"]:
            return False
        if name.endswith("/served") and abs(row["ppl_ratio"] - 1.0) * factor * margin > budget["ppl_ratio_max"] - 1.0:
            return False
    return True


def store_allowance(model, data, texts, top_k, valid_vocab, identity, layout, declared, log=print,
                    check=lambda: None, device="cuda"):
    """protocol quality.allowance: how far the checkpoint run with its activations quantized as it declares
    (`declared`: StreamingReference.declared_activations) lands from the stored scores, per set and path
    (_compare_sets), stored beside them (fixed.write_allowance): what the declared format itself costs, which raises
    speed's limits (both quality modes judge against the exact scores). A checkpoint that declares none stores an empty
    allowance. Returns "stored", "none", "measured" or "unsupported" (a declared form crit does not emulate, recorded
    so the allowance says why it is missing)."""
    from . import fixed
    allowance_identity = {**identity, "allowance": "declared_activations"}
    if fixed.load_allowance(data, allowance_identity) is not None:
        return "stored"
    if isinstance(declared, Exception):
        fixed.write_allowance(data, allowance_identity, {"unsupported": str(declared), "sets": {}})
        log(f"reference allowance: not measured ({declared})")
        return "unsupported"
    if not declared:
        fixed.write_allowance(data, allowance_identity, {"activations": [], "sets": {}})
        return "none"
    stored = fixed.load(data, identity)
    started = time.time()
    log(f"reference allowance: the texts scored again with the activations quantized as the checkpoint declares "
        f"({', '.join(declared)})")
    try:
        rows = _scored(reference_of(model, device, declared_activations=True), texts, top_k, valid_vocab,
                       Path(data) / STORE / "scratch-allowance", log, check, layout)
    except SchemeError as error:
        fixed.write_allowance(data, allowance_identity, {"unsupported": str(error), "sets": {}})
        log(f"reference allowance: not measured ({error})")
        return "unsupported"
    sets, how = _spread_sets(rows, stored, layout), "measured"
    for name, row in sets.items():
        log(f"reference allowance {name}: KLD mean {row['kld_mean']:.2e}, p99 {row['kld_p99']:.2e}, "
            f"PPL x{row['ppl_ratio']:.4f} over {row['targets']:,} positions")
    fixed.write_allowance(data, allowance_identity, {"activations": declared, "sets": sets, "source": how,
                                                     "seconds": round(time.time() - started, 1)})
    return how


def store_baseline(model, data, texts, top_k, valid_vocab, identity, layout, rule, log=print, check=lambda: None,
                   device="cuda"):
    """protocol quality.baseline: the texts scored once more in the checkpoint's own 16-bit dtype (sixteen_bit_dtype;
    StreamingReference dtype) and how far that lands from the stored scores kept per set and path, its text_quality row
    and its block-bootstrap resamples (metrics.bootstrap_samples, as protocol quality.position_spread draws them for
    every run, so a run judges them against its own limits), beside the scores (fixed.BASELINE) with the identity they
    were computed under. A checkpoint whose config declares no 16-bit dtype stores an empty baseline saying so.
    rule: protocol quality. Returns "stored", "measured", "none" or "unsupported" (a stored form the 16-bit pass
    cannot hold, recorded so the baseline says why it is missing)."""
    from . import fixed
    from ..reports import metrics
    noise = rule.get("position_spread") or {}
    bootstrap = {key: int(noise.get(key, default)) for key, default in (("block", 64), ("draws", 200), ("seed", 0))}
    dtype = sixteen_bit_dtype(model)
    baseline_identity = {**identity, "baseline": dtype or "none", "bootstrap": bootstrap}
    if fixed.load_beside(data, fixed.BASELINE, baseline_identity) is not None:
        return "stored"
    if dtype is None:
        fixed.write_beside(data, fixed.BASELINE, baseline_identity,
                           {"dtype": None, "sets": {}, "reason": "the checkpoint's config declares no 16-bit dtype "
                                                                 f"({' or '.join(SIXTEEN_BITS)})"})
        log("reference baseline: none (the checkpoint's config declares no 16-bit dtype)")
        return "none"
    stored, started = fixed.load(data, identity), time.time()
    log(f"reference baseline: the texts scored again in {dtype}, the checkpoint's own 16-bit dtype")
    try:
        rows = _scored(reference_of(model, device, dtype=dtype), texts, top_k, valid_vocab,
                       Path(data) / STORE / "scratch-baseline", log, check, layout)
    except SchemeError as error:
        fixed.write_beside(data, fixed.BASELINE, baseline_identity, {"dtype": dtype, "sets": {}, "unsupported": str(error)})
        log(f"reference baseline: not measured ({error})")
        return "unsupported"
    budget = metrics.mode_thresholds(rule, fixed.DEFAULT_QUALITY_MODE)
    sets = {}
    for name, (reference_rows, found) in _set_rows(rows, stored, layout).items():
        row = metrics.text_quality(reference_rows, found)
        samples = metrics.bootstrap_samples(reference_rows, found, bootstrap["block"], bootstrap["draws"],
                                            bootstrap["seed"])
        sets[name] = {**row, "bootstrap": samples}
        judged = {k: v for k, v in budget.items() if name.endswith("/served") or k != "ppl_ratio_max"}
        p95 = metrics.spread_of(samples, judged, bootstrap["block"])["kld_p99"]["p95"] if samples else None
        log(f"reference baseline {name}: KLD mean {row['kld_mean']:.2e}, p99 {row['kld_p99']:.3g}"
            + (f" (bootstrap p95 {p95:.3g})" if p95 is not None else "")
            + f", PPL x{row['ppl_ratio']:.4f}: {metrics.budget_used(row, judged):.0%} of {fixed.DEFAULT_QUALITY_MODE}'s "
              f"budget over {row['targets']:,} positions")
    fixed.write_beside(data, fixed.BASELINE, baseline_identity,
                       {"dtype": dtype, "sets": sets, "seconds": round(time.time() - started, 1)})
    return "measured"


def store_canaries(model, data, texts, top_k, valid_vocab, identity, layout, log=print, check=lambda: None,
                   device="cuda", names=CANARIES):
    """protocol quality.canaries: the texts scored once per canary `names` (CANARIES) by a deliberately broken
    forward (StreamingReference canary) and how far each lands from the stored scores kept per set and path
    (_spread_sets) beside the scores (fixed.CANARIES), judged by each run against its own limits. A canary with nothing
    to break in this model (rope_base without rotary frequencies, kv_shift without attention through transformers'
    attention interface) is recorded as not applicable, and one the forward refuses as unsupported. Returns "stored"
    or "measured"."""
    import gc
    from . import fixed
    canary_identity = {**identity, "canaries": list(names)}
    if fixed.load_beside(data, fixed.CANARIES, canary_identity) is not None:
        return "stored"
    stored, found = fixed.load(data, identity), {}
    for name in names:
        started = time.time()
        log(f"reference canary {name}: the texts scored again by a deliberately broken forward")
        try:
            broken = reference_of(model, device, canary=name)
            rows = None if broken.canary_applies is False else _scored(
                broken, texts, top_k, valid_vocab, Path(data) / STORE / f"scratch-{name}", log, check, layout)
            applies = broken.canary_applies
        except SchemeError as error:
            found[name] = {"status": "unsupported", "reason": str(error), "sets": {}}
            log(f"reference canary {name}: not measured ({error})")
            continue
        finally:
            broken, _SHIFTING["reference"] = None, None
            gc.collect()
        if not applies:
            found[name] = {"status": "not applicable", "sets": {},
                           "reason": {"rope_base": "the model holds no rotary frequencies (inv_freq)",
                                      "kv_shift": "no attention of the model runs through transformers' attention "
                                                  "interface or projects its keys and values with k_proj and "
                                                  "v_proj"}.get(name, "nothing to break")}
            log(f"reference canary {name}: not applicable ({found[name]['reason']})")
            continue
        sets = _spread_sets(rows, stored, layout)
        found[name] = {"status": "measured", "sets": sets, "seconds": round(time.time() - started, 1)}
        for set_name, row in sets.items():
            log(f"reference canary {name} {set_name}: KLD mean {row['kld_mean']:.3g}, p99 {row['kld_p99']:.3g}, "
                f"PPL x{row['ppl_ratio']:.4f}")
    fixed.write_beside(data, fixed.CANARIES, canary_identity, {"canaries": found})
    return "measured"


def release_device():
    """Hand the reference's device memory back: what its passes freed stays reserved by torch's caching allocator in
    this process, out of reach of another (crit run eval serves the engine it measures from an engine host of its
    own right after scoring, which then found 0.89 of 32 GiB free)."""
    import gc
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def score_data(model, data, log=print, check=lambda: None, allowance=True, baseline=True, canaries=False):
    """Score the data's quality texts (_score_data) in a process of its own (crit_eval.quality.apart), so a caller that
    measures an engine next holds nothing on the device."""
    from .apart import score
    return score(model, data, log, check, allowance=allowance, baseline=baseline, canaries=canaries)


def score_here(model, data, log=print, check=lambda: None, allowance=True, baseline=True, canaries=False):
    """Score the data's quality texts (_score_data) in this process, then hand the device memory back
    (release_device)."""
    try:
        return _score_data(model, data, log, check, allowance, baseline, canaries)
    finally:
        release_device()


def _score_data(model, data, log=print, check=lambda: None, allowance=True, baseline=True, canaries=False):
    """Score every quality text of the prepared data at every position on the checkpoint it was prepared from and
    store the scores under the data (crit_eval.quality.fixed), with the reference's own spread, unless they are stored
    already under the same identity: both quality modes judge against them. allowance (the default): also measure,
    for a checkpoint that declares quantized activations, how far the checkpoint run with them quantized lands from
    the scores (store_allowance), a second scoring pass that speed judges by (protocol quality.allowance); a
    checkpoint that declares none stores an empty one without a second pass. baseline (the default): also measure the
    checkpoint's 16-bit baseline (store_baseline, protocol quality.baseline: reported beside every run's sets). canaries
    (on request): also score every canary (store_canaries, protocol quality.canaries), a pass each. False skips each.
    check() runs between layers and texts: it raises to stop. Returns how they were obtained."""
    from . import fixed
    protocol = load_json(EVAL_DIR / "protocol.json")
    prepared = load_json(Path(data) / PREPARED)
    if model_identity(model, prepared_template(prepared))["sha256"] != prepared["model"]["sha256"]:
        raise SystemExit(f"{model} is not the checkpoint {data} was prepared from: the reference is that checkpoint")
    layout = {t["id"]: (t["set"], len(t["prompt_ids"])) for t in prepared["quality"]}
    texts, top_k, vocab = fixed.texts(prepared), protocol["quality"]["top_k"], prepared["valid_vocab"]
    reference = reference_of(model)
    out = store_texts(reference, texts, top_k, vocab, data, prepared["model"]["sha256"], log=log,
                      check=check, spread=protocol["quality"].get("spread"), layout=layout,
                      budget=protocol["quality"]["thresholds"], parts=scoring_parts(model))
    if not (allowance or baseline or canaries):
        return out
    identity = dict(reference.identity(prepared["model"]["sha256"]), **fixed.identity(texts, top_k, vocab))
    try:
        declared = reference.declared_activations() if allowance else None
    except SchemeError as error:
        declared = error
    del reference   # its device memory and staging buffers, before another pass builds its own
    import gc
    gc.collect()
    if allowance:
        out["allowance"] = store_allowance(model, data, texts, top_k, vocab, identity, layout, declared, log, check)
    if baseline:
        out["baseline"] = store_baseline(model, data, texts, top_k, vocab, identity, layout, protocol["quality"], log,
                                         check)
    if canaries:
        out["canaries"] = store_canaries(model, data, texts, top_k, vocab, identity, layout, log, check)
    return out
