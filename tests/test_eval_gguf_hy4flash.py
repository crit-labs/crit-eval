"""Hy4.1-flash's GGUF layout (crit_eval.architectures.gguf_hy4flash) against transformers' names: a small model written
as the converter writes it comes back tensor for tensor. Needs torch, gguf and a transformers with hy_v4_flash."""
import re
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from transformers import HYV4FlashTextConfig
    from transformers.models.hy_v4_flash.modeling_hy_v4_flash import HYV4FlashTextModel
    import gguf  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"needs torch, gguf and transformers' hy_v4_flash: {error}")

from gguf_writer import INT64, ARRAY, gguf_bytes

HEADS = {"2": [[101, 103], [107, 109]], "4": [[113, 127], [131, 137]]}
WORDS, VOCABULARY = 250, 256


def config():
    return HYV4FlashTextConfig(
        vocab_size=VOCABULARY, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=5,
        routed_expert_hidden_size=48, num_attention_heads=4, num_key_value_heads=4, swa_num_attention_heads=8,
        q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16, head_dim=16,
        sliding_window=24, n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, index_topk=64,
        layer_types=["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention",
                     "sliding_attention", "deepseek_sparse_attention"],
        mlp_layer_types=["dense"] + ["sparse"] * 4, indexer_types=["full"] * 5, index_head_dim=32, index_n_heads=4,
        hc_mult=4, engram_layer_ids=[2, 4], engram_max_ngram_size=3, engram_n_head_per_ngram=2,
        engram_n_embed_per_ngram=32, engram_layer_head_vocab_sizes=HEADS, engram_pad_id=3,
        rope_parameters={kind: {"rope_type": "default", "rope_theta": 1e4, "mrope_section": [4, 2, 2]}
                         for kind in ("deepseek_sparse_attention", "sliding_attention")},
        engram_lookup_table_size=WORDS, pad_token_id=0, bos_token_id=1, eos_token_id=2)


def written(state, layers, multipliers):
    """({GGUF tensor: FP32 rows}, metadata) as the converter writes a model of `state`."""
    from crit_eval.architectures.gguf_hy4flash import LAYER_TENSORS, TENSORS
    out, tables, sizes, offsets, start = {"token_embd.weight": None}, [], [], [], 0
    for name, stored in TENSORS.items():
        out[stored] = state[name]
    for i in range(layers):
        at, to = f"layers.{i}.", f"blk.{i}."
        for name, stored in LAYER_TENSORS.items():
            if at + name in state:
                out[to + stored] = state[at + name]
        heads = 8 if at + "self_attn.indexer.wk.weight" not in state else 4
        rows = state[at + "self_attn.kv_b_proj.weight"]
        rows = rows.view(heads, -1, rows.shape[1])
        out[to + "attn_k_b.weight"] = rows[:, :-16].transpose(1, 2)
        out[to + "attn_v_b.weight"] = rows[:, -16:]
        if at + "mlp.experts.gate_up_proj" in state:
            both = state[at + "mlp.experts.gate_up_proj"]
            out[to + "ffn_gate_exps.weight"], out[to + "ffn_up_exps.weight"] = both.chunk(2, dim=1)
        engram = at + "engram_layer."
        if engram + "value_proj.weight" not in state:
            continue
        rows = lambda name, n: torch.stack([state[engram + name.format(j)] for j in range(n)])  # noqa: E731
        joined = [engram + f"key_projs.{s}" for s in range(4)] + [engram + "value_proj"]
        out[to + "engram_kv.weight"] = torch.cat([state[n + ".weight"] for n in joined])
        out[to + "engram_kv_b.weight"] = torch.stack([state[n + ".bias"] for n in joined])
        out[to + "engram_gate.weight"] = rows("norm_key.{}.weight", 4) * rows("norm_query.{}.weight", 4)
        out[to + "engram_hc_scale.weight"] = rows("unified_per_hc_scales.{}", 4)
        out[to + "engram_lookup_norm.weight"] = rows("lookup_per_head_norms.{}.weight", 4)
        tables.append(state[engram + "multi_head_embedding.embedding.weight"])
        for size in (n for order in HEADS[str(i + 1)] for n in order):
            sizes.append(size)
            offsets.append(start)
            start += size
    out["per_layer_token_embd.weight"] = torch.cat(tables)
    words = state["layers.1.engram_layer.lookup_table"].tolist()
    factors = [n for i in (1, 3) for n in multipliers[i].draw_hash_multipliers(max(words) + 1).tolist()]
    metadata = [("general.architecture", "hy_v4_flash"), ("hy_v4_flash.block_count", layers),
                ("hy_v4_flash.ple.layers", [1, 3]), ("hy_v4_flash.ple.head_vocab_sizes", sizes, ARRAY, INT64),
                ("hy_v4_flash.ple.head_offsets", offsets, ARRAY, INT64),
                ("hy_v4_flash.ple.layer_multipliers", factors, ARRAY, INT64),
                ("hy_v4_flash.engram.token_map", words + list(range(WORDS, VOCABULARY)))]
    return out, metadata


class Hy4FlashLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from crit_core.model import open_model
        from crit_eval.architectures.gguf_layout import GgufCheckpoint
        torch.manual_seed(0)
        cls.config = config()
        cls.model = HYV4FlashTextModel(cls.config)
        cls.state = cls.model.state_dict()
        for name, value in cls.state.items():
            if name.endswith("lookup_table"):
                value.copy_(torch.randint(0, 90, (WORDS,)))
            elif value.is_floating_point():
                value.normal_()
        words = cls.state["layers.1.engram_layer.lookup_table"]
        cls.state["layers.3.engram_layer.lookup_table"].copy_(words)
        tensors, cls.metadata = written(cls.state, 5, {i: cls.model.layers[i].engram_layer for i in (1, 3)})
        cls.tensors = [(n, "F32", tuple(t.shape), t.contiguous().numpy().tobytes()) for n, t in tensors.items()]
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.open = staticmethod(lambda metadata, name: GgufCheckpoint(cls.gguf(open_model, metadata, name), cls.config))
        cls.checkpoint = cls.open(cls.metadata, "whole")

    @classmethod
    def gguf(cls, open_model, metadata, name):
        path = cls.folder / f"{name}.gguf"
        path.write_bytes(gguf_bytes(metadata, cls.tensors))
        return open_model(path).weights

    def test_every_tensor_of_the_model_comes_back(self):
        products = 0
        for name, value in self.state.items():
            key = "model." + name
            with self.subTest(tensor=name):
                self.assertTrue(self.checkpoint.has(key))
                if "multi_head_embedding" in name or name == "embed_tokens.weight":
                    index = torch.tensor([0, len(value) - 1, 5, 5])
                    found = (self.checkpoint.row_source(key) or (lambda i: self.checkpoint.raw(key)[i]))(index)
                    self.assertTrue(torch.equal(found, value[index]))
                    continue
                found = self.checkpoint.fit(key, self.checkpoint.raw(key), value.shape)
                if ".norm_key." in name:   # the product of the two norms, which only ever multiply each other
                    value, products = value * self.state[name.replace("norm_key", "norm_query")], products + 1
                elif ".norm_query." in name:
                    value = torch.ones_like(value)
                self.assertTrue(torch.equal(found, value))
        self.assertEqual(products, 8)
        self.assertEqual(sorted(self.checkpoint.presented(self.state)), sorted("model." + n for n in self.state))

    def test_a_run_reads_that_a_gguf_declares_no_quantized_activations(self):
        # a speed run asks this of any checkpoint whose data holds no allowance: the folder holds no safetensors
        from crit_eval.limits.schemes import declares_activations
        folder = self.folder / "beside"
        folder.mkdir()
        (folder / "model.gguf").write_bytes(gguf_bytes(self.metadata, self.tensors))
        self.config.save_pretrained(folder)
        self.assertFalse(declares_activations(folder))

    def test_hashes_that_are_not_the_configs_are_refused(self):
        from crit_eval.architectures.gguf_layout import GgufLayoutError
        table = "model.layers.3.engram_layer.multi_head_embedding.embedding.weight"
        for name, change, key in (("sizes", lambda v: v[:-1] + [139], table),
                                  ("offsets", lambda v: v[:-1] + [v[-1] + 1], table),
                                  ("layer_multipliers", lambda v: v[:2] + [v[2] + 2] + v[3:],
                                   "model.layers.1.engram_layer.lookup_table")):
            metadata = [(e[0], change(e[1]), *e[2:]) if re.search(name + "$", e[0]) else e for e in self.metadata]
            with self.subTest(changed=name), self.assertRaises(GgufLayoutError):
                checkpoint = self.open(metadata, name)
                (checkpoint.row_source if key == table else checkpoint.raw)(key)

    def test_rows_past_a_memorys_table_are_refused(self):
        rows = self.checkpoint.row_source("model.layers.1.engram_layer.multi_head_embedding.embedding.weight")
        with self.assertRaises(IndexError):
            rows(torch.tensor([sum(n for order in HEADS["2"] for n in order)]))


if __name__ == "__main__":
    unittest.main()
