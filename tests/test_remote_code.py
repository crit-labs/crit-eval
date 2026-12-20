"""A checkpoint whose model type transformers has no modeling code for, shipping its own beside the weights (config.json's
auto_map): the reference refuses it unless the user trusts that code (crit-eval's --trust-remote-code, or
settings.toml's trust_remote_code), then scores it with that code exactly as transformers scores the same weights under
a type it knows. Code is never downloaded: an auto_map naming another repository, or a module missing from the folder,
is refused. Needs torch, transformers, safetensors and tokenizers; CPU only."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_eval_formats import HAS_REFERENCE, scored, sequences, tiny  # noqa: E402

# A Qwen3 under a model type of its own: the code a checkpoint ships for an architecture transformers lacks.
CONFIGURATION = '''from transformers import Qwen3Config


class OwnQwenConfig(Qwen3Config):
    model_type = "ownqwen"
'''
MODELING = '''from transformers import Qwen3ForCausalLM, Qwen3Model

from .configuration_ownqwen import OwnQwenConfig


class OwnQwenModel(Qwen3Model):
    config_class = OwnQwenConfig


class OwnQwenForCausalLM(Qwen3ForCausalLM):
    config_class = OwnQwenConfig
'''
# A causal LM that holds its layers itself, with no base model: the reference takes its head out.
FLAT = '''import torch
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

from .configuration_ownqwen import OwnQwenConfig


class OwnQwenForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = OwnQwenConfig
    base_model_prefix = ""
    _no_split_modules = ["Qwen3DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = torch.nn.ModuleList(Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, past_key_values=None, use_cache=None, **kwargs):
        from transformers import DynamicCache
        from transformers.masking_utils import create_causal_mask
        hidden = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        positions = (torch.arange(hidden.shape[1], device=hidden.device) + seen)[None]
        mask = create_causal_mask(config=self.config, inputs_embeds=hidden, attention_mask=None,
                                  past_key_values=past_key_values, position_ids=positions)
        rotary = self.rotary_emb(hidden, positions)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=mask, position_ids=positions, position_embeddings=rotary,
                           past_key_values=past_key_values, use_cache=use_cache, **kwargs)
        return CausalLMOutputWithPast(logits=self.lm_head(self.norm(hidden)),
                                      past_key_values=past_key_values if use_cache else None)
'''


def own_code(folder, out, modeling=MODELING, auto_map=None):
    """A copy of the tiny model `folder` as a checkpoint of model type ownqwen with its own code beside it."""
    shutil.copytree(folder, out)
    (out / "configuration_ownqwen.py").write_text(CONFIGURATION, encoding="utf-8")
    (out / "modeling_ownqwen.py").write_text(modeling, encoding="utf-8")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    config.update(model_type="ownqwen", architectures=["OwnQwenForCausalLM"],
                  auto_map=auto_map or {"AutoConfig": "configuration_ownqwen.OwnQwenConfig",
                                        "AutoModel": "modeling_ownqwen.OwnQwenModel",
                                        "AutoModelForCausalLM": "modeling_ownqwen.OwnQwenForCausalLM"})
    (out / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return out


@unittest.skipUnless(HAS_REFERENCE, "needs torch, transformers, safetensors and tokenizers")
class RemoteCodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.mkdtemp(prefix="crit-eval-remote-code-")
        cls.plain = tiny(Path(cls.temp) / "plain")
        cls.expected = scored(cls.plain, sequences())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp, ignore_errors=True)

    def setUp(self):
        # Each test opts in itself; settings.toml's trust_remote_code is no input here.
        self.environment = patch.dict(os.environ, {"CRIT_EVAL_TRUST_REMOTE_CODE": "0"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def folder(self, name, **kwargs):
        return own_code(self.plain, Path(self.temp) / name, **kwargs)

    def test_own_code_is_refused_unless_trusted_then_scores_as_transformers_does(self):
        from crit_eval.quality.checkpoints import REMOTE_CODE, scoring_refusal
        model = self.folder("own")
        refusal = scoring_refusal(model)
        self.assertRegex(refusal, r"no modeling code for model type 'ownqwen'; the checkpoint ships its own "
                                  r"\(configuration_ownqwen\.py, modeling_ownqwen\.py\), which the reference runs only "
                                  r"when you trust it: trust_remote_code = true in settings\.toml")
        with patch.dict(os.environ, {REMOTE_CODE: "1"}):
            self.assertIsNone(scoring_refusal(model))
            self.assertEqual(scored(model, sequences()), self.expected)

    def test_a_causal_lm_without_a_base_model_scores_with_its_head_taken_out(self):
        from crit_eval.quality.checkpoints import REMOTE_CODE, scoring_refusal
        model = self.folder("flat", modeling=FLAT, auto_map={
            "AutoConfig": "configuration_ownqwen.OwnQwenConfig",
            "AutoModelForCausalLM": "modeling_ownqwen.OwnQwenForCausalLM"})
        # The flat model's tensors sit at the top level, as a checkpoint of such code stores them.
        from safetensors.torch import load_file, save_file
        weights = load_file(model / "model.safetensors")
        save_file({key.removeprefix("model."): value for key, value in weights.items()}, model / "model.safetensors",
                  metadata={"format": "pt"})
        with patch.dict(os.environ, {REMOTE_CODE: "1"}):
            self.assertIsNone(scoring_refusal(model))
            for (got, *_), (want, *_) in zip(scored(model, sequences()), self.expected):
                for a, b in zip(got, want):
                    self.assertAlmostEqual(a, b, places=4)

    def test_code_from_another_repository_or_missing_from_the_folder_is_refused(self):
        from crit_eval.quality.checkpoints import REMOTE_CODE, scoring_refusal
        elsewhere = self.folder("elsewhere", auto_map={
            "AutoConfig": "someone/repo--configuration_ownqwen.OwnQwenConfig",
            "AutoModel": "someone/repo--modeling_ownqwen.OwnQwenModel"})
        missing = self.folder("missing")
        (missing / "modeling_ownqwen.py").unlink()
        with patch.dict(os.environ, {REMOTE_CODE: "1"}):
            self.assertRegex(scoring_refusal(elsewhere), "the checkpoint's own cannot be used: .*names AutoConfig as "
                                                         "'someone/repo--configuration_ownqwen.OwnQwenConfig'.*never "
                                                         "downloads modeling code")
            self.assertRegex(scoring_refusal(missing), "names AutoModel in modeling_ownqwen.py, which is not in the "
                                                       "checkpoint's folder")

    def test_the_command_line_flag_and_the_setting_opt_in(self):
        from crit_eval import cli
        from crit_eval.quality import checkpoints
        with patch.object(cli, "_command", lambda args: 0):
            cli.main(["run", "--url", "http://127.0.0.1:9/v1", "--model", "m", "--data", "d", "--out", "o",
                      "--trust-remote-code"])
        self.assertTrue(checkpoints.remote_code_trusted())
        os.environ["CRIT_EVAL_TRUST_REMOTE_CODE"] = ""
        with patch("crit_eval.machine_settings", return_value={"trust_remote_code": True}):
            self.assertTrue(checkpoints.remote_code_trusted())
        with patch("crit_eval.machine_settings", return_value={}):
            self.assertFalse(checkpoints.remote_code_trusted())


if __name__ == "__main__":
    unittest.main()
