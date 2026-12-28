"""The checkpoint the reference reads its weights from: safetensors read in staged spans, PyTorch state dicts and
ONNX exports behind one tensor interface, and the text config the modeling code is built from."""
import math
from pathlib import Path
from types import SimpleNamespace

from ..limits.schemes import PRIMARY, quantization_of, refuse_unread

# torch dtype names -> safetensors dtype names
TORCH_DTYPES = {"bfloat16": "BF16", "float16": "F16", "float32": "F32", "float64": "F64", "float8_e4m3fn": "F8_E4M3",
                "float8_e5m2": "F8_E5M2", "float8_e8m0fnu": "F8_E8M0", "uint8": "U8", "int8": "I8", "int16": "I16",
                "int32": "I32", "uint32": "U32", "int64": "I64", "bool": "BOOL"}
# Readers that gather rows at once: enough to keep an NVMe queue busy with small reads.
GATHER_THREADS = 16
# A decoder layer's stored tensors are read ahead of it in large reads (Checkpoint.stage): neighbours in the file
# closer than STAGE_GAP bytes are read with the bytes between them, in pieces of STAGE_READ bytes by STAGE_THREADS
# readers, into one host buffer of at most STAGE_LIMIT bytes (a larger layer is read tensor by tensor).
STAGE_GAP = 1 << 20
STAGE_READ = 64 << 20
STAGE_THREADS = 4
STAGE_LIMIT = 8 << 30


def _read_spans(reads, threads=None, random=True):
    """Fill each (path, offset, out) of `reads` (out a contiguous uint8 numpy array) with the file's bytes at offset,
    by `threads` readers (GATHER_THREADS), each reading its share in file order. random: the files are opened for
    random reads, so the kernel reads no pages around them (Linux; elsewhere the reads are plain)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    threads = threads or GATHER_THREADS
    by_file = {}
    for path, offset, out in reads:
        by_file.setdefault(path, []).append((offset, out.reshape(-1)))
    jobs = []
    for path, spans in by_file.items():
        spans.sort(key=lambda span: span[0])
        share = max(1, math.ceil(len(spans) / (4 * threads)))
        jobs += [(path, spans[i:i + share]) for i in range(0, len(spans), share)]

    def read(job):
        path, spans = job
        with open(path, "rb", buffering=0) as f:
            if random and hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
            for offset, out in spans:
                f.seek(offset)
                view, done = memoryview(out), 0
                while done < len(view):
                    count = f.readinto(view[done:])
                    if not count:
                        raise OSError(f"{path}: ends before byte {offset + len(view)}")
                    done += count
    if len(jobs) == 1:
        read(jobs[0])
    elif jobs:
        with ThreadPoolExecutor(min(threads, len(jobs))) as pool:
            list(pool.map(read, jobs))


def _mapped(tensor, read):
    """read(bytes [rows, row bytes]) over a mapping of the bytes of `tensor` (a crit_core.model TensorInfo), viewed
    as its dtype; None when there is no tensor or it is empty or of a dtype torch lacks. The file is mapped per call:
    the pages read stay in the page cache, not in this process, and no open mapping keeps the file from being moved
    or deleted (Windows)."""
    import numpy as np
    import torch
    name = next((name for name, short in TORCH_DTYPES.items() if short == getattr(tensor, "dtype", None)), None)
    if tensor is None or name is None or not tensor.nbytes:
        return None
    rows = tensor.shape[0] if tensor.shape else 1
    mapped = np.memmap(tensor.shard, dtype=np.uint8, mode="r", offset=tensor.data_begin,
                       shape=(rows, tensor.nbytes // rows))
    picked = torch.from_numpy(np.array(read(mapped)))
    del mapped
    if not picked.numel():   # numpy strides an empty array 0, which no view as a wider dtype takes
        picked = torch.empty(picked.shape, dtype=torch.uint8)
    return picked.view(getattr(torch, name))


def _view(flat, start, nbytes, dtype, shape):
    """Bytes [start, start + nbytes) of uint8 `flat` as a tensor of `dtype` and `shape`; copied first when they do
    not start at a multiple of the dtype's size, as a view of another dtype requires."""
    piece = flat[start:start + nbytes]
    if start % dtype.itemsize:
        piece = piece.clone()
    return piece.view(dtype).reshape(shape)


def _stored_tensor(checkpoint, key):
    """Whether `key` names a stored tensor, or (for a .weight name) a matrix stored in a quantized layout."""
    if checkpoint.has(key):
        return True
    return key.endswith(".weight") and any(checkpoint.has(key[: -len(".weight")] + s) for s in PRIMARY)


class TensorCheckpoint:
    """A checkpoint keyed by Hugging Face tensor names (has, raw, rows), which dense() decodes to FP32 with the scheme
    its tensors are stored in (crit_eval.limits.schemes). quantization: the config's quantization_config (or MLX's
    quantization) as a dict."""
    where = {}
    quantization = {}

    def has(self, key):
        return key in self.where

    def rows(self, key, index):
        """Rows `index` (a 1-D int64 CPU tensor) of stored tensor `key`, as stored."""
        return self.raw(key)[index]

    def rows_many(self, requests):
        """rows(key, index) for each (key, index) of `requests`."""
        return [self.rows(key, index) for key, index in requests]

    def fit(self, key, tensor, shape):
        """The tensor as the module stores it: Hugging Face checkpoints keep the modeling code's shapes."""
        return tensor

    def dense(self, base, device):
        """FP32 weight for module path `base` (without the .weight suffix)."""
        from ..limits.schemes import dense
        return dense(self, base, device)

    def embedding(self, base):
        """The embedding table for gathering rows: as stored when it is plain, else decoded to FP32 on the CPU."""
        from ..limits.schemes import scheme
        if scheme(self, base) is None:
            return self.raw(base + ".weight")
        return self.dense(base, "cpu")


class _Substituted(TensorCheckpoint):
    """A view of `checkpoint` in which the tensors of `replace` ({key: tensor}) stand for stored ones (gathered rows,
    or parts joined), so crit_eval.limits.schemes decodes them with the checkpoint's other tensors."""

    def __init__(self, checkpoint, replace):
        self.checkpoint, self.replace, self.quantization = checkpoint, replace, checkpoint.quantization

    def has(self, key):
        return key in self.replace or self.checkpoint.has(key)

    def raw(self, key):
        return self.replace[key] if key in self.replace else self.checkpoint.raw(key)

    def header(self, key):
        if key not in self.replace:
            return self.checkpoint.header(key)
        tensor = self.replace[key]
        return SimpleNamespace(dtype=TORCH_DTYPES[str(tensor.dtype).removeprefix("torch.")], shape=tuple(tensor.shape))


class Checkpoint(TensorCheckpoint):
    """A safetensors checkpoint."""

    def __init__(self, model, quantization=None):
        from crit_core.model import inspect_model
        from safetensors import safe_open
        self.model = Path(model)
        self.quantization = dict(quantization or {})
        self.files = {}
        self.where = {}
        self.info = {}
        # The files and headers Core validates (crit_core.model.inspect_model) before torch reads any tensor. Each
        # shard's keys are read and its handle closed: no mapping stays open while the checkpoint lives, so its files
        # can be moved or deleted (Windows) once a read is done, however long a reference keeps the object.
        for shard in inspect_model(self.model).shards:
            with safe_open(str(shard.path), "pt", device="cpu") as handle:
                keys = list(handle.keys())
            self.files[shard.path.name] = shard.path
            for key in keys:
                self.where[key] = shard.path
            for tensor in shard.tensors:
                self.info[tensor.name] = tensor

    def raw(self, key):
        if key in self.placed:
            return self.placed[key]
        tensor = _mapped(self.info.get(key), lambda data: data)
        if tensor is None:
            from safetensors import safe_open
            with safe_open(str(self.where[key]), "pt", device="cpu") as handle:
                return handle.get_tensor(key)
        return tensor.reshape(self.info[key].shape)

    placed = {}

    def stage(self, keys, buffer=None, pin=False):
        """Read stored tensors `keys` into one uint8 host buffer (`buffer` when it is large enough, else a new one,
        pinned when `pin`), in large reads in file order: (buffer, {key: (start, nbytes, dtype, shape)}). Each run
        of tensors keeps its offset modulo 64 from the file, so the tensors stay as aligned as they are stored.
        place() then puts them on a device for raw()."""
        import torch
        known = set(TORCH_DTYPES.values())
        keys = [key for key in keys if key in self.info and self.info[key].nbytes and self.info[key].dtype in known]
        runs = []
        for key in sorted(keys, key=lambda k: (str(self.info[k].shard), self.info[k].data_begin)):
            tensor = self.info[key]
            if runs and runs[-1][0] == tensor.shard and tensor.data_begin - runs[-1][2] <= STAGE_GAP:
                runs[-1][2] = max(runs[-1][2], tensor.data_begin + tensor.nbytes)
                runs[-1][3].append(key)
            else:
                runs.append([tensor.shard, tensor.data_begin, tensor.data_begin + tensor.nbytes, [key]])
        layout, starts, size = {}, [], 0
        for _, begin, end, members in runs:
            size += (begin - size) % 64
            starts.append(size)
            for key in members:
                tensor = self.info[key]
                name = next(name for name, short in TORCH_DTYPES.items() if short == tensor.dtype)
                layout[key] = (size + tensor.data_begin - begin, tensor.nbytes, getattr(torch, name), tuple(tensor.shape))
            size += end - begin
        if buffer is None or buffer.numel() < size:
            buffer = None
            try:
                buffer = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
            except RuntimeError:   # no page-locked memory to be had: pageable
                buffer = torch.empty(size, dtype=torch.uint8)
        host = buffer.numpy()
        reads = [(shard, begin + offset, host[start + offset:start + min(end - begin, offset + STAGE_READ)])
                 for (shard, begin, end, _), start in zip(runs, starts)
                 for offset in range(0, end - begin, STAGE_READ)]
        _read_spans(reads, STAGE_THREADS, random=False)
        return buffer, layout

    def place(self, buffer, layout, device):
        """Make raw() read the staged tensors from `device`: the buffer copied there in one transfer (a copy on the
        CPU too, so the buffer can be read into again). Returns the placed copy."""
        size = max((start + nbytes for start, nbytes, _, _ in layout.values()), default=0)
        placed = buffer[:size].to(device, copy=True)
        self.placed = {key: _view(placed, *where) for key, where in layout.items()}
        return placed

    def rows(self, key, index):
        return self.rows_many([(key, index)])[0]

    def rows_many(self, requests):
        """Rows read from the files: each distinct row once, with a read of exactly its bytes (consecutive rows in
        one read), the reads of every request issued together by GATHER_THREADS readers. A lookup touches rows
        scattered over a table far larger than memory; faulting them in through a mapping reads one page at a time
        and around it, the readers keep the device's queue full and the file is read only where asked."""
        import numpy as np
        import torch
        plans, reads = [], []
        for key, index in requests:
            tensor = self.info.get(key)
            name = next((name for name, short in TORCH_DTYPES.items() if short == getattr(tensor, "dtype", None)), None)
            if tensor is None or name is None or not tensor.nbytes or not tensor.shape:
                plans.append(None)
                continue
            unique, inverse = np.unique(index.numpy(), return_inverse=True)
            width = tensor.nbytes // tensor.shape[0]
            out = np.empty((len(unique), width), dtype=np.uint8)
            cuts = np.flatnonzero(np.diff(unique) != 1) + 1
            for start, stop in zip([0, *cuts.tolist()], [*cuts.tolist(), len(unique)]):
                if stop > start:
                    reads.append((tensor.shard, tensor.data_begin + int(unique[start]) * width, out[start:stop]))
            plans.append((out, inverse, name, tensor.shape))
        _read_spans(reads)
        found = []
        for (key, index), plan in zip(requests, plans):
            if plan is None:
                found.append(super().rows(key, index))
                continue
            out, inverse, name, shape = plan
            if not len(index):
                found.append(torch.empty((0, *shape[1:]), dtype=getattr(torch, name)))
                continue
            # Gathered as bytes, then read as the tensor's type: torch indexes no FP8 tensor on the CPU (index_cpu).
            picked = torch.from_numpy(out)[torch.from_numpy(inverse.reshape(-1))]
            found.append(picked.view(getattr(torch, name)).reshape(len(index), *shape[1:]))
        return found

    def header(self, key):
        tensor = self.info[key]   # the shard header Core read, as safetensors states it
        return SimpleNamespace(dtype=tensor.dtype, shape=tuple(tensor.shape))


class StateDictCheckpoint(TensorCheckpoint):
    """PyTorch state dicts (crit_core.model.TorchCheckpoint), read from the bytes Core located in torch.save's
    uncompressed entries when it read their pickles without running them. Each read maps its file for itself (as
    Checkpoint.raw does), so no mapping outlives it and the files can be moved or deleted (Windows) however long a
    reference keeps the object; a lookup reads only its rows. A tensor the bytes do not give as a view (empty, or of a
    dtype outside TORCH_DTYPES) is read by torch.load (weights_only, which keeps torch's own loader to tensors as
    well), its file mapped for that read alone."""

    def __init__(self, weights, quantization=None):
        self.quantization = dict(quantization or {})
        self.where = {}
        self.info = {}
        for shard in weights.shards:
            for tensor in shard.tensors:
                self.where[tensor.name] = shard.path
                self.info[tensor.name] = tensor

    def raw(self, key):
        tensor = _mapped(self.info[key], lambda data: data)
        return self._loaded(key) if tensor is None else tensor.reshape(self.info[key].shape)

    def rows(self, key, index):
        tensor = self.info[key]
        picked = _mapped(tensor, lambda data: data[index.numpy()]) if tensor.shape else None
        return super().rows(key, index) if picked is None else picked.reshape(len(index), *tensor.shape[1:])

    def _loaded(self, key):
        import torch
        state = torch.load(self.where[key], map_location="cpu", weights_only=True, mmap=True)
        return state[key].clone()

    def header(self, key):
        tensor = self.info[key]   # the entry Core read from the pickle, in safetensors' dtype names
        return SimpleNamespace(dtype=tensor.dtype, shape=tuple(tensor.shape))


class OnnxCheckpoint(TensorCheckpoint):
    """An ONNX graph's weights (crit_core.model.OnnxModel) under Hugging Face names, read from the bytes Core
    located; a weight stored as its transpose (a MatMul's [in, out] operand) is transposed back."""

    def __init__(self, weights, quantization=None):
        self.quantization = dict(quantization or {})
        self.where = {tensor.name: tensor for tensor in weights.tensors}

    def raw(self, key):
        import numpy as np
        import torch
        tensor = self.where[key]
        values = np.fromfile(tensor.shard, dtype=np.uint8, count=tensor.nbytes, offset=tensor.data_begin)
        dtype = getattr(torch, next(name for name, short in TORCH_DTYPES.items() if short == tensor.dtype))
        out = torch.from_numpy(values.copy()).view(dtype).reshape(tensor.shape)
        return out.T.contiguous() if tensor.transposed else out

    def header(self, key):
        tensor = self.where[key]
        shape = tuple(reversed(tensor.shape)) if tensor.transposed else tuple(tensor.shape)
        return SimpleNamespace(dtype=tensor.dtype, shape=shape, attributes=tensor.attributes)


def open_checkpoint(model, config):
    """The reference's checkpoint for the model (crit_core.model.open_model): its safetensors (Checkpoint), its
    PyTorch state dicts (StateDictCheckpoint) or its GGUF (GgufCheckpoint). config: transformers' text config."""
    from crit_core.model import open_model
    source = open_model(model)
    if source.format == "gguf":
        from ..architectures.gguf_layout import GgufCheckpoint
        return GgufCheckpoint(source.weights, config)
    quantization = quantization_of(source.config())
    refuse_unread(quantization)
    if source.format == "torch":
        return StateDictCheckpoint(source.weights, quantization)
    if source.format == "onnx":
        return OnnxCheckpoint(source.weights, quantization)
    if source.format != "safetensors":
        raise SystemExit(f"{model}: no weight files the reference reads (safetensors, GGUF, PyTorch or ONNX)")
    return Checkpoint(source.path, quantization)


# The reference runs a checkpoint's own modeling code (config.json's auto_map naming Python files beside its weights,
# for a model type transformers has no code for) only when the user opts in: this variable set to 1 (crit-eval's
# --trust-remote-code sets it), or settings.toml's trust_remote_code = true. Code is only ever read from the
# checkpoint's folder: an auto_map naming another repository ("org/repo--module.Class") is refused, never downloaded.
REMOTE_CODE = "CRIT_EVAL_TRUST_REMOTE_CODE"


def remote_code_trusted():
    """Whether the user opted in to the checkpoint's own modeling code (REMOTE_CODE, else settings.toml)."""
    import os
    given = os.environ.get(REMOTE_CODE, "").strip().lower()
    if given:
        return given in ("1", "true", "yes", "on")
    from .. import machine_settings
    return machine_settings().get("trust_remote_code") is True


def own_modeling_code(folder):
    """The checkpoint's own modeling code its config.json names (auto_map), {auto class: "module.Class"}, or None when
    it names none. Refuses (ValueError) an entry that names another repository or a module with no file in the
    folder: the reference runs only code that ships beside the weights."""
    import json
    if folder is None or not (Path(folder) / "config.json").is_file():
        return None
    mapping = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8")).get("auto_map")
    if not isinstance(mapping, dict) or not mapping:
        return None
    found = {}
    for kind, entry in mapping.items():
        if not kind.startswith(("AutoConfig", "AutoModel")):
            continue   # tokenizer and processor classes: the suite tokenizes with Core's own tokenizer
        if not isinstance(entry, str) or "--" in entry or entry.count(".") != 1:
            raise ValueError(f"{folder}: config.json's auto_map names {kind} as {entry!r}, not a module.Class beside "
                             "the weights; the reference never downloads modeling code")
        module = entry.split(".", 1)[0]
        if not (Path(folder) / f"{module}.py").is_file():
            raise ValueError(f"{folder}: config.json's auto_map names {kind} in {module}.py, which is not in the "
                             "checkpoint's folder; the reference never downloads modeling code")
        found[kind] = entry
    if "AutoConfig" not in found or not any(kind.startswith("AutoModel") for kind in found):
        return None
    return found


# The first transformers release with modeling code for a model type, where a checkpoint's own config.json does not
# say it (its transformers_version is often the dev build it was saved with): the version a refusal names.
MODELING_SINCE = {"qwen4_moe": "5.27", "qwen4_moe_text": "5.27"}


def _release(text):
    """A transformers version as a comparable tuple, or None for a dev or local build (which says nothing of a
    release that has the code)."""
    parts = str(text or "").split(".")
    if len(parts) < 2 or not all(part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def transformers_needed(kind, saved, installed):
    """The transformers version that has modeling code for model type `kind`: MODELING_SINCE's, else the release the
    checkpoint was saved with (`saved`, config.json's transformers_version) where it is newer than `installed`; None
    where neither says."""
    if kind in MODELING_SINCE:
        return MODELING_SINCE[kind]
    found, have = _release(saved), _release(installed)
    return saved if found and have and found > have else None


def scoring_refusal(model):
    """Why crit-eval's reference cannot score `model`, from its files alone (no weight is read), or None. What the
    reference would refuse later: a model Core cannot open or whose config Core's rules refuse (for a lone GGUF, an
    architecture without config rules), a GGUF architecture without layout rules (crit_eval.architectures.gguf_layout)
    or one the gguf package does not know, a scheme no CPU decoder reads, and a model type the installed transformers
    has no modeling code for, unless the checkpoint ships its own and the user trusts it (remote_code_trusted,
    own_modeling_code). crit run create states it before any candidate is built."""
    import importlib.util
    from crit_core.model import open_model
    try:
        source = open_model(model)
        config = source.config()
        if source.format == "gguf":
            from ..architectures.gguf_layout import LAYOUTS, OWN_NAMES
            architecture = source.weights.architecture
            if architecture not in LAYOUTS:
                return (f"GGUF architecture {architecture!r} has no layout rules in crit_eval.architectures.gguf_layout "
                        f"(supported: {', '.join(sorted(LAYOUTS))})")
            if importlib.util.find_spec("gguf") is None:
                return "the reference decodes a GGUF's tensors with the gguf package, which is not installed"
            import gguf
            if architecture not in gguf.MODEL_ARCH_NAMES.values() and architecture not in OWN_NAMES:
                return f"the installed gguf package does not know architecture {architecture!r}"
        else:
            refuse_unread(quantization_of(config))
    except (ValueError, OSError, SystemExit) as error:   # Core's and the schemes' refusals are ValueErrors
        return str(error)
    if importlib.util.find_spec("transformers") is None:
        return "the reference runs the model's transformers modeling code, and transformers is not installed"
    from importlib.metadata import version
    from transformers import CONFIG_MAPPING
    kind = config.text_model_type or config.model_type
    if kind and kind not in CONFIG_MAPPING and config.model_type not in CONFIG_MAPPING:
        missing = f"transformers {version('transformers')} has no modeling code for model type {kind!r}"
        needed = transformers_needed(kind, config.raw.get("transformers_version"), version("transformers"))
        if needed:
            missing += (f"; it needs transformers >= {needed} (pip install \"transformers>={needed}\" in the "
                        "environment crit-eval runs in)")
        try:
            own = own_modeling_code(source.folder) if source.format != "gguf" else None
        except ValueError as error:
            return f"{missing}, and the checkpoint's own cannot be used: {error}"
        if own is None:
            return missing
        if not remote_code_trusted():
            files = ", ".join(sorted({entry.split(".", 1)[0] + ".py" for entry in own.values()}))
            return (f"{missing}; the checkpoint ships its own ({files}), which the reference runs only when you trust "
                    f"it: trust_remote_code = true in settings.toml, or crit eval's --trust-remote-code (it runs that "
                    "Python file on this machine)")
    return None


def _model_config(model):
    """transformers' own config object of the whole model, which its modeling classes need, from the model's config.json (the
    folder's own, or the one a GGUF derives); it must first pass Core's rules (crit_core.model.ModelSource.config),
    as it did when the suite was prepared."""
    import json
    from crit_core.model import CONFIG_NAME, open_model
    from transformers import AutoConfig, CONFIG_MAPPING
    source = open_model(model)
    source.config()
    if CONFIG_NAME in source.derived:
        data = json.loads(source.files.read(CONFIG_NAME))
        if data.get("model_type") not in CONFIG_MAPPING:
            raise SystemExit(f"{model}: the config derived from the GGUF names no transformers model type "
                             f"({data.get('model_type')!r}); the reference needs config rules for its architecture "
                             "(crit_eval.architectures.gguf_config) or the base model's config.json beside it")
        config = CONFIG_MAPPING[data["model_type"]].from_dict(data)
    else:
        folder = str(source.folder or model)
        data = json.loads(source.files.read(CONFIG_NAME))
        own = None
        if data.get("model_type") not in CONFIG_MAPPING and remote_code_trusted():
            try:
                own = own_modeling_code(source.folder or model)
            except ValueError as error:
                raise SystemExit(str(error)) from None
        # The checkpoint's own code from its folder alone (own_modeling_code refused one that lives elsewhere).
        config = (AutoConfig.from_pretrained(folder, trust_remote_code=True, local_files_only=True) if own
                  else AutoConfig.from_pretrained(folder))
    return config


def canvas_length(config):
    """The tokens a model computes together over several passes (a canvas) where its config states them
    (canvas_length), else None: a model that decodes token after token."""
    value = getattr(config, "canvas_length", None)
    return value if type(value) is int and value > 0 else None


def _text_config(model):
    """The text section of the model's config (_model_config), set up as the reference runs it."""
    return _text_section(_model_config(model))


def _text_section(config):
    text = getattr(config, "text_config", None) or config
    text._attn_implementation = "eager"
    # The modeling code's own per-expert loop (FP32 matmuls), not a grouped GEMM kernel.
    text._experts_implementation = "eager"
    return text


# The attribute build_skeleton sets on a causal LM whose output head it took out: the head's name in the model, whose
# stored weight the reference reads as the head.
HEAD_TAKEN_OUT = "crit_eval_head"


def build_skeleton(config):
    """The decoder the reference drives (its .layers, embeddings and final norm), built from `config` without weights:
    transformers' AutoModel for a model type it knows. For one whose config came from the checkpoint's own code
    (_text_config, own_modeling_code), that code's AutoModel class where auto_map names one, else its causal LM with
    the output head taken out (an identity, _head_taken_out), so the forward's first output is the final hidden state, as a base
    model's is; the reference applies the head itself."""
    from transformers import AutoModel, AutoModelForCausalLM, CONFIG_MAPPING
    mapping = getattr(config, "auto_map", None) or {}
    if config.model_type in CONFIG_MAPPING or not mapping:
        return AutoModel.from_config(config)
    if "AutoModel" in mapping:
        return AutoModel.from_config(config, trust_remote_code=True)
    if "AutoModelForCausalLM" not in mapping:
        raise SystemExit(f"the checkpoint's own code maps neither AutoModel nor AutoModelForCausalLM "
                         f"(auto_map: {', '.join(sorted(mapping))})")
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    base = getattr(model, getattr(model, "base_model_prefix", "") or "", None)
    if base is not None and base is not model and hasattr(base, "layers"):
        return base
    head = model.get_output_embeddings()
    named = next((name for name, child in model.named_children() if child is head), None)
    if named is None:
        raise SystemExit("the checkpoint's own causal LM has no base model and no output head the reference can "
                         "take out")
    setattr(model, named, _head_taken_out(head.weight.shape[-1]))
    setattr(model, HEAD_TAKEN_OUT, named)
    return model


def _head_taken_out(width):
    """An output head that returns its input: an identity, also where the modeling code multiplies by the head's
    weight itself (F.linear(hidden, head.weight) gives hidden), its weight a buffer the checkpoint never loads."""
    import torch

    class HeadTakenOut(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.eye(width, device="cpu"), persistent=False)

        def forward(self, x):
            return x
    return HeadTakenOut()
