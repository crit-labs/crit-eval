"""The reference of a model that writes its reply a canvas at a time: its texts scored as noised canvases.

Such a model has no next-token distribution to score a text by: it reads the sequence before a canvas, then computes the
canvas's tokens together, each seeing all of them, over several passes. crit scores its fixed texts by the canvases
crit_core.canvas defines, the same ones an engine's score path "denoise" reads: a text's targets are cut into canvases
of the model's length, half of each canvas's tokens replaced by noise, and one pass over a canvas gives the
log-probability of the text's own token at each target. A text's prompt positions are canvases over the prompt alone,
and its continuation's begin anew where the prompt ends, as a reply's do.

CanvasReference runs them through the model's official transformers code, one layer loaded at a time as
StreamingReference does: the sequence is read once a text, by the model's encoder, whose keys and values at each layer
are what a canvas's pass reads of the tokens before it, and each canvas runs through its decoder. The two are the same
weights but for what the checkpoint stores for the encoder apart (a layer's scalar): the encoder runs on the decoder's
own modules.
"""
import inspect
import time
from types import SimpleNamespace

from crit_core.canvas import canvases, noised

from .checkpoints import canvas_length
from .prompt_state import _hidden
from .reference import StreamingReference, _Captured, canvas_identity
from ..limits.schemes import SchemeError

CACHE = ("cache", "past_key_values")   # a forward's keyword for its cache, by transformers' version


class _Written:
    """The cache one layer of the encoder writes a whole text's keys and values into."""
    def update(self, keys, values, *_, **__):
        self.keys, self.values = keys, values
        return keys, values


class _Before:
    """What the decoder reads of the `tokens` tokens before a canvas: per layer their keys and values, those a sliding
    window keeps of them (the last window - 1), set while the layer runs."""
    is_compileable = False

    def __init__(self, tokens, layers):
        self.tokens, self.layers = tokens, [None] * layers

    def get_seq_length(self, *_, **__):
        return self.tokens

    def of(self, index, written, window):
        first = max(0, self.tokens - window + 1) if window else 0
        self.layers[index] = SimpleNamespace(keys=written.keys[:, :, first:self.tokens],
                                             values=written.values[:, :, first:self.tokens])
        return self


class _Canvas:
    """A canvas under way: the ids it reads, its targets (the text's own ids at its first positions), what is before it,
    what its decoder hands each layer, and the last layer's output."""
    def __init__(self, ids, targets, before, calls):
        self.ids, self.targets, self.before, self.calls = ids, targets, before, calls
        self.hidden = _hidden(*calls[0])[1]


class CanvasReference(StreamingReference):
    def _skeleton(self, whole):
        """The model's decoder; self.encoder is its encoder's text model, on the decoder's modules wherever the two
        have the same (_shared)."""
        from transformers import AutoModel
        # Built in the pass's own dtype (the config's would round the buffers it computes, such as the embeddings' scale).
        model = AutoModel.from_config(whole, dtype=self.dtype or self.torch.float32)
        self.canvas, decoder = canvas_length(whole), model.get_decoder()
        self.encoder = next((module for module in model.get_encoder().modules()
                            if len(getattr(module, "layers", ())) == len(decoder.layers)), None)
        if self.encoder is None:
            raise SchemeError(f"{type(model).__name__} writes canvases, but its encoder has no layer for each of its "
                              "decoder's: the reference cannot read a text for its canvases")
        paths = {id(module): path for path, module in model.named_modules()}
        self.paths = paths[id(decoder)] + ".", paths[id(self.encoder)] + "."
        self.reads = next(key for key in CACHE if key in inspect.signature(decoder.forward).parameters)
        _shared(self.encoder, decoder)
        return decoder

    def chained(self):
        return True   # _handed checks it on every pass

    def identity(self, model_sha):
        return {**super().identity(model_sha), "canvas": canvas_identity(self.canvas)}

    def _apart(self, index):
        """Load what the encoder's layer `index` has apart from the decoder's (_shared left it): the checkpoint's."""
        layer, (decoder, reader) = self.encoder.layers[index], self.paths
        root = self.prefix[: len(self.prefix) - len(decoder)]
        shared = {id(tensor) for tensor in self.skeleton.layers[index].state_dict(keep_vars=True).values()}
        for name, value in layer.state_dict(keep_vars=True).items():
            if id(value) in shared:
                continue
            key = f"{root}{reader}layers.{index}.{name}"
            if not self.checkpoint.has(key):
                raise SchemeError(f"the checkpoint stores no {key}, which its encoder reads apart from its decoder")
            tensor = self.checkpoint.fit(key, self.checkpoint.raw(key).to(self.device).float(), value.shape)
            owner, _, attribute = name.rpartition(".")
            setattr(layer.get_submodule(owner) if owner else layer, attribute, self._sixteen(tensor, matrix=False))
        return layer

    def _walk(self, model, stand_in, **inputs):
        """`model`'s own forward with layer i replaced by stand_in(i, args, kwargs)."""
        for i, layer in enumerate(model.layers):
            layer.forward = lambda *args, i=i, **kwargs: stand_in(i, args, kwargs)
        try:
            return model(**inputs)
        finally:
            for layer in model.layers:
                layer.__dict__.pop("forward", None)

    def _handed(self, model, **inputs):
        """[(args, kwargs)] per layer: what `model`'s forward hands each of its layers."""
        calls, last = [], self._layer_count() - 1

        def stand_in(i, args, kwargs):
            hidden = _hidden(args, kwargs)[1]
            if i != len(calls) or (i and hidden is not _hidden(*calls[-1])[1]):
                raise SchemeError(f"{type(model).__name__} does not call each of its layers once, in order, on the "
                                  "layer before's output: the reference cannot stream them")
            calls.append((args, kwargs))
            if i == last:
                raise _Captured
            return hidden
        try:
            self._walk(model, stand_in, **inputs)
        except _Captured:
            return calls
        raise SchemeError(f"{type(model).__name__} did not call every one of its layers")

    def _run(self, layer, index, call, hidden, cache):
        """Layer `index` (`layer`, the encoder's or the decoder's) on `hidden`, called as its forward called it, with
        `cache` in place of the forward's."""
        args, kwargs = call
        kwargs = {key: cache if key in CACHE else value for key, value in kwargs.items()}
        if args:
            args = (hidden,) + tuple(args[1:])
        else:
            kwargs["hidden_states"] = hidden
        out = self._skip(index, args, kwargs, layer(*args, **kwargs))
        return out[0] if isinstance(out, tuple) else out

    def _canvases(self, ids, prompt):
        """The canvases of a text whose first `prompt` ids are its prompt."""
        found = []
        for text, first in ((ids[:prompt], 1), (ids, prompt)):
            for start, targets in canvases(first, len(text), self.canvas):
                canvas = self.torch.tensor([noised(text, start, self.canvas, self.config.vocab_size)],
                                           device=self.device)
                before = _Before(start, self._layer_count())
                found.append(_Canvas(canvas, text[start:start + targets], before,
                                     self._handed(self.skeleton, decoder_input_ids=canvas, **{self.reads: before})))
        return found

    def score_texts(self, texts, top_k, valid_vocab, scratch, log=print, long=(), check=lambda: None, chunk=None,
                    prompts=None):
        """StreamingReference.score_texts' rows of each text, position i + 1's from the canvas that holds it. prompts:
        each text's prompt tokens (None: the whole text, no continuation). A text is read whole, a layer's keys and
        values held while the layer runs; nothing is kept in scratch."""
        torch, count = self.torch, self._layer_count()
        self._register()
        with torch.no_grad():
            self._load_outer()
            reads, work = [], []
            for t, ids in enumerate(texts):
                self._implementation(self.chunked if t in long else "eager")
                reads.append(self._handed(self.encoder, input_ids=torch.tensor([ids], device=self.device)))
                self._implementation("eager")
                work.append(self._canvases(ids, len(ids) if prompts is None else prompts[t]))
            read = [_hidden(*calls[0])[1] for calls in reads]
            log(f"reference: {len(texts)} text(s) in {sum(map(len, work)):,} canvases of {self.canvas} tokens")
            for index in range(count):
                started = time.time()
                layer = self.layer(index, index + 1 if index + 1 < count else None)
                reader = self._apart(index)
                window = next((module.sliding_window for module in reader.modules()
                               if getattr(module, "sliding_window", None)), None)
                for t, calls in enumerate(reads):
                    check()
                    written = _Written()
                    self._implementation(self.chunked if t in long else "eager")
                    read[t] = self._run(reader, index, calls[index], read[t], written)
                    self._implementation("eager")   # every position sees every other: no order of rows to block by
                    for canvas in work[t]:
                        before = canvas.before.of(index, written, window)
                        canvas.hidden = self._run(layer, index, canvas.calls[index], canvas.hidden, before)
                        before.layers[index] = canvas.calls[index] = None
                    calls[index] = None
                self._release(layer)
                layer.to("meta")
                del layer, reader
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                log(f"canvases: layer {index + 1}/{count} {time.time() - started:.1f}s")
            head, cap = self._head(valid_vocab)
            rows = []
            for made in work:
                parts = [self._head_rows(self._final(canvas), canvas.targets, head, cap, top_k) for canvas in made]
                rows.append(tuple(torch.cat(part) for part in zip(*parts)))
            return rows

    def _final(self, canvas):
        """The decoder's final hidden states [canvas][hidden] in FP32 of its last layer's output."""
        last = self._layer_count() - 1
        out = self._walk(self.skeleton, lambda i, args, kwargs: canvas.hidden if i == last else _hidden(args, kwargs)[1],
                         decoder_input_ids=canvas.ids, **{self.reads: canvas.before})
        return out.last_hidden_state[0].float()


def _shared(reader, decoder):
    """Give `reader` (the encoder) the decoder's own module wherever both have one of the same class and name, so
    loading, releasing or hooking the decoder's is the encoder's too. What is left is what the two compute apart."""
    for name, child in list(reader.named_children()):
        other = getattr(decoder, name, None)
        if type(other) is type(child) and not hasattr(child, "__len__"):
            setattr(reader, name, other)
        elif other is not None and hasattr(child, "__len__"):
            for mine, theirs in zip(child, other):
                _shared(mine, theirs)
        elif other is not None:
            _shared(child, other)
