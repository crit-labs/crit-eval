"""The 16-bit baseline's pass holds a model as transformers loads it in that dtype."""
import unittest

import torch

from crit_eval.quality.reference import _kept_in_fp32


class KeptInFp32(unittest.TestCase):
    def test_the_tensors_a_model_class_keeps_in_fp32_stay_so(self):
        model = torch.nn.Module()
        model._keep_in_fp32_modules_strict = ["mlp.gate.weight", "conv"]
        model._keep_in_fp32_modules = ["down_proj"]
        names = ["layers.0.mlp.gate.weight", "layers.0.conv.conv1d.weight", "layers.0.mlp.gate.weights",
                 "layers.0.preconv.weight", "layers.0.down_proj.weight", "head.weight"]
        kept = {dtype: [n for n in names if _kept_in_fp32(model, dtype)(n)] for dtype in (torch.bfloat16, torch.float16)}
        self.assertEqual(kept[torch.bfloat16], names[:2])
        self.assertEqual(kept[torch.float16], names[:2] + names[4:5])

    def test_a_model_that_names_none_is_16_bit_throughout(self):
        self.assertFalse(_kept_in_fp32(torch.nn.Module(), torch.bfloat16)("layers.0.mlp.gate.weight"))


if __name__ == "__main__":
    unittest.main()
