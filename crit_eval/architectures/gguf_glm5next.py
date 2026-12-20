"""GLM-5.3-Flash (GGUF architecture "glm5-next"; transformers' glm5_next_text) for crit-eval: the config.json its
metadata derives (glm5next_config, its rule in crit_eval.architectures.gguf_config) and the reference converter's
layout undone for the reference (Glm5NextLayout, for crit_eval.architectures.gguf_layout).

config.json is the inverse of Glm5NextModel.set_gguf_parameters in GGUF's reference converter (conversion/glm.py),
in the keys of transformers' Glm5NextTextConfig:

    layer kinds         attention.head_count_kv per layer: 0 a KDA (linear attention) layer, 1 a latent attention
                        layer with an indexer (layer_types "linear_attention" / "indexed_attention");
                        leading_dense_block_count dense MLPs, then routed experts (mlp_layer_types, and
                        first_k_dense_replace, the key crit's configs read the dense layers from)
    KDA                 ssm.conv_kernel, kda.head_dim, kda.gate_lower_bound; the converter asserts KDA's head count
                        is the attention head count
    latent attention    attention.q_lora_rank, .kv_lora_rank, .key_length_mla (nope head size: the converter asserts
                        rope.dimension_count 0, NoPE), .value_length_mla
    indexer             attention.indexer.head_count, .key_length, .top_k, .kpool, .kpool_select_tail and .types
                        (True a layer running its own indexer, "full"; False one reusing the previous one's, "shared")
    hyper-connections   hyper_connection.count, .sinkhorn_iterations, .epsilon (mHC)
    experts             expert_count, expert_used_count, expert_feed_forward_length, expert_shared_count,
                        expert_weights_scale, expert_weights_norm, expert_group_count, expert_group_used_count,
                        expert_gating_func (sigmoid only: the router's) and one SwiGLU clamp (swiglu_clamp_exp and
                        _shexp, transformers' swiglu_limit)

What transformers' modeling code fixes for the architecture the GGUF must say too, or it is refused: sigmoid routing,
renormalised top-k weights, one clamp for every layer's routed and shared experts, NoPE latent attention, as many KDA
heads as attention heads. attention.layer_norm_epsilon is the converter's constant 1e-6 (add_layer_norm_eps), which
transformers fixes where it uses it (the indexer's key norm and the hyper-connections' floor). So is metadata no rule
here reads (a key a later converter adds means something this does not say). The converter writes the MTP layer
(nextn_predict_layers blocks after the text layers); transformers never builds it, and config.json states it as
num_nextn_predict_layers.

Its tensors: the converter maps every tensor through TensorNameMap except the ones it writes itself, and treats them:

    renamed      most tensors; the mHC fn, base and scale (hc_attn_*, hc_ffn_*) and the indexer's k-pool compressor
                 (indexer_compressor_ape, _gate) take ".weight"; dt_bias becomes ssm_dt.bias
    stacked      each layer's routed experts' gate, up and down as ffn_{gate,up,down}_exps; transformers' gate_up_proj
                 is gate then up (ExpertLayout)
    split        kv_b_proj into attn_k_b (each head's key rows transposed, [heads, kv_lora_rank, nope]) and
                 attn_v_b ([heads, v_head_dim, kv_lora_rank]): joined back as whole rows, no rounding
    transformed  A_log as -exp(A_log) (undone in FP32 by log(-a), one rounding); the q, k and v short convolutions,
                 which transformers holds as one conv1d over q|k|v, each as its own [channels, 1, kernel] tensor
                 (joined back)

The names are given here rather than through gguf-py's TensorNameMap (Glm5NextLayout.alias maps nothing), so the
reference reads exactly the tensors this table names.
"""
import re

from crit_core.model.gguf import GgufError
from crit_core.model.gguf_files import base_config, decimal

from .gguf_layout import ExpertLayout, GgufLayoutError

# Every glm5-next.* key set_gguf_parameters writes (and the generic ones it might): any other is refused.
KNOWN = {
    ".block_count", ".context_length", ".embedding_length", ".feed_forward_length", ".vocab_size",
    ".nextn_predict_layers",
    ".attention.head_count", ".attention.head_count_kv", ".attention.key_length", ".attention.value_length",
    ".attention.key_length_mla", ".attention.value_length_mla", ".attention.layer_norm_rms_epsilon",
    ".attention.layer_norm_epsilon", ".attention.q_lora_rank", ".attention.kv_lora_rank",
    ".attention.indexer.head_count", ".attention.indexer.key_length", ".attention.indexer.top_k",
    ".attention.indexer.kpool", ".attention.indexer.kpool_select_tail", ".attention.indexer.types",
    ".rope.dimension_count",
    ".ssm.conv_kernel", ".kda.head_dim", ".kda.gate_lower_bound",
    ".hyper_connection.count", ".hyper_connection.sinkhorn_iterations", ".hyper_connection.epsilon",
    ".leading_dense_block_count", ".expert_count", ".expert_used_count", ".expert_feed_forward_length",
    ".expert_shared_count", ".expert_weights_scale", ".expert_weights_norm", ".expert_group_count",
    ".expert_group_used_count", ".expert_gating_func", ".swiglu_clamp_exp", ".swiglu_clamp_shexp",
}
SIGMOID = 2   # gguf-py ExpertGatingFuncType.SIGMOID


def _array(get, key, label, count):
    value = get(key)
    if value is None:
        raise GgufError(f"the GGUF has no glm5-next{key}; config.json cannot be derived without its {label}")
    value = list(value) if isinstance(value, tuple) else [value] * count
    if len(value) < count:
        raise GgufError(f"glm5-next{key} gives {len(value)} values for {count} layers")
    return value


def glm5next_config(model, get):
    """config.json for a glm5-next GgufModel (get: crit_core.model.gguf_files.MetadataReader over it), as a dict."""
    unknown = sorted(key for key in model.metadata
                     if key.startswith(f"{model.architecture}.") and key[len(model.architecture):] not in KNOWN)
    if unknown:
        raise GgufError(f"the GGUF has GLM-5.3-Flash metadata the config rules do not state ({', '.join(unknown)})")
    config, layers, drafts = base_config(model, get)
    count = config["num_hidden_layers"]
    heads = config["num_attention_heads"]
    config.pop("head_dim", None)   # the latent attention's key length; transformers derives its own head_dim
    kv = _array(get, ".attention.head_count_kv", "layer kinds", count)[:count]
    if set(kv) - {0, 1}:
        raise GgufError(f"glm5-next.attention.head_count_kv {kv}: 0 marks a KDA layer, 1 a latent attention layer")
    layer_types = ["linear_attention" if n == 0 else "indexed_attention" for n in kv]
    indexer = _array(get, ".attention.indexer.types", "indexer kinds", count)[:count]
    dense = get.require(".leading_dense_block_count", "leading dense layers")
    missing = [i for i in range(dense, count) if f"blk.{i}.ffn_gate_inp.weight" not in model.tensors]
    extra = [i for i in range(dense) if f"blk.{i}.ffn_gate_inp.weight" in model.tensors]
    if missing or extra:
        raise GgufError(f"glm5-next.leading_dense_block_count {dense} does not match the routers in the GGUF (layers "
                        f"{missing} lack one, {extra} have one)")
    if get(".rope.dimension_count", 0) != 0:
        raise GgufError("GLM-5.3-Flash's latent attention has no rotary dimensions (NoPE); the GGUF declares "
                        f"{get('.rope.dimension_count')}")
    kv_lora = get.require(".attention.kv_lora_rank", "KV LoRA rank")
    if get.one(".attention.key_length") != kv_lora or get.one(".attention.value_length") != kv_lora:
        raise GgufError("glm5-next.attention.key_length/value_length differ from the KV LoRA rank; the converter "
                        "writes the absorbed latent width there")
    if get.require(".expert_gating_func", "expert gating function") != SIGMOID:
        raise GgufError("transformers' GLM-5.3-Flash router scores experts with a sigmoid; the GGUF declares gating "
                        f"function {get('.expert_gating_func')}")
    if get.require(".expert_weights_norm", "expert weight normalisation") is not True:
        raise GgufError("the GGUF does not renormalise the top-k expert weights; the converter writes norm_topk_prob")
    clamps = set(_array(get, ".swiglu_clamp_exp", "routed-expert SwiGLU clamp", count + drafts))
    clamps |= set(_array(get, ".swiglu_clamp_shexp", "shared-expert SwiGLU clamp", count + drafts))
    if len(clamps) != 1 or not next(iter(clamps)) > 0:
        raise GgufError(f"glm5-next.swiglu_clamp_exp/_shexp hold {sorted(clamps)}; transformers clamps every MLP and "
                        "expert at one positive swiglu_limit")
    experts = get.require(".expert_feed_forward_length", "expert MLP width")
    out = {"architectures": ["Glm5NextTextModel"], "model_type": "glm5_next_text", **config,
           "num_key_value_heads": heads, "attention_bias": False,
           "layer_types": layer_types, "mlp_layer_types": ["dense"] * dense + ["sparse"] * (count - dense),
           "first_k_dense_replace": dense,
           "indexer_types": ["full" if flag else "shared" for flag in indexer],
           "q_lora_rank": get.require(".attention.q_lora_rank", "query LoRA rank"),
           "kv_lora_rank": kv_lora, "qk_rope_head_dim": 0,
           "qk_nope_head_dim": get.require(".attention.key_length_mla", "latent key head size"),
           "v_head_dim": get.require(".attention.value_length_mla", "latent value head size"),
           "index_n_heads": get.require(".attention.indexer.head_count", "indexer heads"),
           "index_head_dim": get.require(".attention.indexer.key_length", "indexer head size"),
           "index_topk": get.require(".attention.indexer.top_k", "indexer top-k"),
           "index_kpool": get.require(".attention.indexer.kpool", "indexer pool size"),
           "index_kpool_always_select_tail": bool(get(".attention.indexer.kpool_select_tail", True)),
           "linear_num_heads": heads, "linear_head_dim": get.require(".kda.head_dim", "KDA head size"),
           "linear_conv_kernel_dim": get.require(".ssm.conv_kernel", "KDA convolution width"),
           "linear_lower_bound": get(".kda.gate_lower_bound"),
           "hc_mult": get.require(".hyper_connection.count", "hyper-connection streams"),
           "hc_sinkhorn_iters": get.require(".hyper_connection.sinkhorn_iterations", "Sinkhorn iterations"),
           "hc_eps": get.require(".hyper_connection.epsilon", "hyper-connection epsilon"),
           "n_routed_experts": get.require(".expert_count", "expert count"),
           "num_experts_per_tok": get.require(".expert_used_count", "experts per token"),
           "moe_intermediate_size": experts,
           "n_shared_experts": get.require(".expert_shared_count", "shared expert count"),
           "n_group": get(".expert_group_count", 1), "topk_group": get(".expert_group_used_count", 1),
           "norm_topk_prob": True,
           "routed_scaling_factor": get.require(".expert_weights_scale", "routed scaling factor"),
           "swiglu_limit": decimal(clamps.pop())}
    if get("tokenizer.ggml.padding_token_id") is not None:
        out["pad_token_id"] = get("tokenizer.ggml.padding_token_id")
    if drafts:
        out["num_nextn_predict_layers"] = drafts
    return out


# Modeling-code name (under "model.", per layer under layers.N.) -> GGUF tensor (per layer under blk.N.).
TENSORS = {
    "embed_tokens.weight": "token_embd.weight",
    "norm.weight": "output_norm.weight",
}
LAYER_TENSORS = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "attn_hc.fn": "hc_attn_fn.weight",
    "attn_hc.base": "hc_attn_base.weight",
    "attn_hc.scale": "hc_attn_scale.weight",
    "ffn_hc.fn": "hc_ffn_fn.weight",
    "ffn_hc.base": "hc_ffn_base.weight",
    "ffn_hc.scale": "hc_ffn_scale.weight",
    # KDA
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.forget_gate.f_a_proj.weight": "ssm_f_a.weight",
    "self_attn.forget_gate.f_b_proj.weight": "ssm_f_b.weight",
    "self_attn.forget_gate.dt_bias": "ssm_dt.bias",
    "self_attn.forget_gate.A_log": "ssm_a",
    "self_attn.b_proj.weight": "ssm_beta.weight",
    "self_attn.g_a_proj.weight": "ssm_g_a.weight",
    "self_attn.g_b_proj.weight": "ssm_g_b.weight",
    "self_attn.o_norm.weight": "ssm_norm.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    # latent attention and its indexer
    "self_attn.q_a_proj.weight": "attn_q_a.weight",
    "self_attn.q_a_layernorm.weight": "attn_q_a_norm.weight",
    "self_attn.q_b_proj.weight": "attn_q_b.weight",
    "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa.weight",
    "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm.weight",
    "self_attn.indexer.wq_b.weight": "indexer.attn_q_b.weight",
    "self_attn.indexer.wk.weight": "indexer.attn_k.weight",
    "self_attn.indexer.k_norm.weight": "indexer.k_norm.weight",
    "self_attn.indexer.k_norm.bias": "indexer.k_norm.bias",
    "self_attn.indexer.weights_proj.weight": "indexer.proj.weight",
    "self_attn.indexer.index_kpool_compress_ape": "indexer_compressor_ape.weight",
    "self_attn.indexer.index_kpool_compress_gate": "indexer_compressor_gate.weight",
    # MLPs and experts
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
    "mlp.experts.down_proj": "ffn_down_exps.weight",
    "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
    "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
    "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
}
LAYER = re.compile(r"layers\.(\d+)\.(.+)$")


class Glm5NextLayout(ExpertLayout):
    """Every name from the tables above; kv_b_proj, the KDA conv1d and gate_up_proj composed; A_log inverted."""

    def __init__(self, gguf, config):
        super().__init__(gguf, config)
        self.heads = config.num_attention_heads

    def alias(self, name):
        return ""

    @staticmethod
    def gguf_name(name):
        """The GGUF tensor the converter writes for modeling-code tensor `name` (HF key), or None."""
        if name == "lm_head.weight":
            return "output.weight"
        name = name.removeprefix("model.")
        if name in TENSORS:
            return TENSORS[name]
        match = LAYER.fullmatch(name)
        if match and match[2] in LAYER_TENSORS:
            return f"blk.{match[1]}.{LAYER_TENSORS[match[2]]}"
        return None

    def compose(self, name, present):
        experts = super().compose(name, present)
        if experts is not None:
            return experts
        import torch
        match = LAYER.fullmatch(name.removeprefix("model."))
        if match and match[2] == "self_attn.kv_b_proj.weight":
            parts = (f"blk.{match[1]}.attn_k_b.weight", f"blk.{match[1]}.attn_v_b.weight")
            if not all(part in present for part in parts):
                return None

            def kv_b(k_b, v_b):
                # k_b [heads, kv_lora, nope] (transposed per head), v_b [heads, v, kv_lora] -> [heads * (nope + v), kv_lora]
                if k_b.dim() != 3 or v_b.dim() != 3 or k_b.shape[0] != self.heads:
                    raise GgufLayoutError(f"{parts[0]} {list(k_b.shape)} / {parts[1]} {list(v_b.shape)}: expected "
                                          f"[{self.heads}, rank, head] stacks")
                joined = torch.cat([k_b.transpose(1, 2), v_b], dim=1)
                return joined.reshape(-1, joined.shape[-1])
            return parts, kv_b
        if match and match[2] == "self_attn.conv1d.weight":
            parts = tuple(f"blk.{match[1]}.ssm_conv1d_{p}.weight" for p in "qkv")
            if not all(part in present for part in parts):
                return None

            def conv(q, k, v):
                flat = [t.reshape(-1, t.shape[-1]) for t in (q, k, v)]
                return torch.cat(flat, dim=0).unsqueeze(1)
            return parts, conv
        stored = self.gguf_name(name)
        if stored is None or stored not in present:
            return None
        return (stored,), lambda tensor: tensor

    def inverse(self, name, tensor):
        if name.endswith(".forget_gate.A_log"):
            import torch
            return torch.log(-tensor)
        return tensor
