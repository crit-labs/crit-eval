"""Hy4.1-flash (GGUF architecture "hy_v4_flash"; transformers' hy_v4_flash) for crit-eval's reference: the converter's layout
undone (Hy4FlashLayout, for crit_eval.architectures.gguf_layout). The config is the folder's own config.json, the
release's: no rule derives it from the metadata.

    renamed      most tensors, named here and not through gguf-py's TensorNameMap, which may not know the architecture
    stacked      each layer's routed experts as ffn_{gate,up,down}_exps; transformers' gate_up_proj is gate then up
                 (ExpertLayout)
    split        kv_b_proj into attn_k_b (each head's key rows transposed) and attn_v_b: joined back as whole rows
    joined       an n-gram memory's projections (engram_kv: every stream's key projection, then the value's), their
                 biases, its streams' scales and its heads' lookup norms, each a tensor of rows: taken apart
    multiplied   a stream's key norm and query norm, which only ever multiply each other (engram_gate): the product is
                 the key norm's, the query norm is one
    one table    every memory's n-gram rows one after another in per_layer_token_embd, the hashes' numbers in the
                 metadata: a memory's table is its range of rows, and the metadata's moduli must be the config's
    metadata     the normalized vocabulary's map, for every id of the vocabulary: the modeling code's stops at
                 ple_lookup_table_size (the ids past it are unused placeholders) and is taken from it; the hashes'
                 multipliers, which the modeling code draws from its seed and that map, must be the metadata's

No step rounds.
"""
import re

from .gguf_layout import ExpertLayout, GgufLayoutError

TENSORS = {
    "embed_tokens.weight": "token_embd.weight",
    "norm.weight": "output_norm.weight",
    "hc_head.hc_fn": "output_hc_fn.weight",
    "hc_head.hc_base": "output_hc_base.weight",
    "hc_head.hc_scale": "output_hc_scale.weight",
}
LAYER_TENSORS = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "post_self_attn_layernorm.weight": "post_attention_norm.weight",
    "post_mlp_layernorm.weight": "post_ffw_norm.weight",
    "attn_hc.fn": "hc_attn_fn.weight",
    "attn_hc.base": "hc_attn_base.weight",
    "attn_hc.scale": "hc_attn_scale.weight",
    "ffn_hc.fn": "hc_ffn_fn.weight",
    "ffn_hc.base": "hc_ffn_base.weight",
    "ffn_hc.scale": "hc_ffn_scale.weight",
    "self_attn.sinks": "attn_sinks.weight",
    "self_attn.q_a_proj.weight": "attn_q_a.weight",
    "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight",
    "self_attn.q_b_proj.weight": "attn_q_b.weight",
    "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
    "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.gate_proj.weight": "attn_gate.weight",
    "self_attn.indexer.wq_b.weight": "indexer.attn_q_b.weight",
    "self_attn.indexer.wk.weight": "indexer.attn_k.weight",
    "self_attn.indexer.k_norm.weight": "indexer.k_norm.weight",
    "self_attn.indexer.selector.weights_proj.weight": "indexer.proj.weight",
    "self_attn.indexer.key_compressor.position_bias": "indexer_compressor_ape.weight",
    "self_attn.indexer.key_compressor.gate_proj.weight": "indexer_compressor_gate.weight",
    "self_attn.indexer.key_compressor.value_proj.weight": "indexer_compressor_value.weight",
    "self_attn.indexer.key_compressor.norm.weight": "indexer_compressor_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
    "mlp.pre_expert_proj.weight": "ffn_routed_down.weight",
    "mlp.post_expert_proj.weight": "ffn_routed_up.weight",
    "mlp.post_experts_norm.weight": "post_ffw_norm.weight",
    "mlp.experts.down_proj": "ffn_down_exps.weight",
    "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
    "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
    "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
    "engram_layer.unified_pre_gamma": "engram_pre_gamma.weight",
}
LAYER = re.compile(r"layers\.(\d+)\.(.+)$")
TABLE = "per_layer_token_embd.weight"
MEMORY = re.compile(r"engram_layer\.(?:(?P<norm>lookup_per_head_norms|norm_key|norm_query)\.(?P<n>\d+)\.weight"
                    r"|unified_per_hc_scales\.(?P<scale>\d+)"
                    r"|(?:key_projs\.(?P<key>\d+)|(?P<value>value_proj))\.(?P<part>weight|bias))$")


class Hy4FlashLayout(ExpertLayout):
    def __init__(self, gguf, config):
        super().__init__(gguf, config)
        self.streams = config.hc_mult

    def alias(self, name):
        return ""

    def _memory(self, layer):
        """(the row its table starts at, its rows) of layer `layer`'s n-gram memory in the one table."""
        get = lambda key: list(self.gguf.get(key) or ())  # noqa: E731
        layers, sizes, offsets = get(".ple.layers"), get(".ple.head_vocab_sizes"), get(".ple.head_offsets")
        want = [n for order in self.config.ple_layer_head_vocab_sizes[str(layer + 1)] for n in order]
        heads = len(want)
        if layer not in layers or len(sizes) != heads * len(layers) or len(offsets) != len(sizes):
            raise GgufLayoutError(f"the GGUF's .ple.* metadata holds no n-gram memory of layer {layer} with {heads} heads")
        at = layers.index(layer) * heads
        starts = [offsets[at] + sum(want[:i]) for i in range(heads)]
        if sizes[at:at + heads] != want or offsets[at:at + heads] != starts:
            raise GgufLayoutError(f"layer {layer}'s n-gram moduli in the GGUF are not config.json's, or its rows do not "
                                  "follow one another")
        return offsets[at], sum(want)

    def rows_of(self, name):
        match = LAYER.fullmatch(name.removeprefix("model."))
        if match and match[2] == "engram_layer.multi_head_embedding.embedding.weight" and TABLE in self.gguf.tensors:
            return (TABLE, *self._memory(int(match[1])))
        return None

    def compose(self, name, present):
        experts = super().compose(name, present)
        if experts is not None:
            return experts
        import torch
        if name == "lm_head.weight":
            return None   # one to one (GgufCheckpoint)
        name = name.removeprefix("model.")
        same = lambda tensor: tensor  # noqa: E731
        if name in TENSORS:
            return ((TENSORS[name],), same) if TENSORS[name] in present else None
        match = LAYER.fullmatch(name)
        if not match:
            return None
        layer, part = int(match[1]), match[2]
        at = f"blk.{layer}."
        if part in LAYER_TENSORS:
            stored = at + LAYER_TENSORS[part]
            return ((stored,), same) if stored in present else None
        if part == "self_attn.kv_b_proj.weight":
            parts = (at + "attn_k_b.weight", at + "attn_v_b.weight")
            if not all(p in present for p in parts):
                return None

            def kv_b(k_b, v_b):   # [heads, rank, nope + rope] and [heads, value, rank] -> [heads * (k + v), rank]
                joined = torch.cat([k_b.transpose(1, 2), v_b], dim=1)
                return joined.reshape(-1, joined.shape[-1])
            return parts, kv_b
        if part == "engram_layer.lookup_table":
            words = self.gguf.get(".engram.token_map")
            return None if words is None else ((), lambda: self._words(layer, list(words)))
        if part == "engram_layer.multi_head_embedding.embedding.weight":
            return ((TABLE,), None) if TABLE in present else None   # read by rows alone (rows_of)
        found = MEMORY.fullmatch(part)
        if not found:
            return None
        if found["scale"] is not None:
            stored, pick = "engram_hc_scale.weight", lambda rows: rows[int(found["scale"])]
        elif found["norm"] == "lookup_per_head_norms":
            stored, pick = "engram_lookup_norm.weight", lambda rows: rows[int(found["n"])]
        elif found["norm"] is not None:
            stored = "engram_gate.weight"
            pick = ((lambda rows: rows[int(found["n"])]) if found["norm"] == "norm_key"
                    else (lambda rows: torch.ones_like(rows[int(found["n"])])))
        else:
            row = self.streams if found["value"] else int(found["key"])
            if found["part"] == "bias":
                stored, pick = "engram_kv_b.weight", lambda rows: rows[row]
            else:
                stored, pick = "engram_kv.weight", lambda rows: rows.chunk(self.streams + 1)[row]
        return ((at + stored,), lambda rows: pick(rows).clone()) if at + stored in present else None

    def _words(self, layer, words):
        """The map of layer `layer`'s memory, the hashes it leads the modeling code to checked."""
        import numpy as np
        import torch
        c, words = self.config, words[:self.config.ple_lookup_table_size]
        layers, multipliers = list(self.gguf.get(".ple.layers")), list(self.gguf.get(".ple.layer_multipliers"))
        bound = max(1, np.iinfo(np.int64).max // (max(words) + 1) // 2)
        drawn = np.random.default_rng(c.seed + 10007 * (layer + 1)).integers(0, bound, size=c.ngram_size, dtype=np.int64)
        at = layers.index(layer) * c.ngram_size
        if len(words) < c.ple_lookup_table_size or (drawn * 2 + 1).tolist() != multipliers[at:at + c.ngram_size]:
            raise GgufLayoutError(f"layer {layer}'s n-gram hashes in the GGUF are not those the modeling code draws")
        return torch.tensor(words, dtype=torch.int32)
