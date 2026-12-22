"""A model type the installed transformers has no modeling code for: the reference's refusal names the transformers
version that has it (fail fast with what to install, never a bare "no modeling code"). CPU only, no torch."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crit_eval.quality.checkpoints import transformers_needed  # noqa: E402


class TransformersNeededTests(unittest.TestCase):
    def test_a_known_model_type_names_the_release_that_added_it(self):
        self.assertEqual(transformers_needed("qwen4_moe", None, "5.20.2"), "5.27")
        self.assertEqual(transformers_needed("qwen4_moe_text", "5.8.0.dev0", "5.20.2"), "5.27",
                         "a dev build the checkpoint was saved with says nothing")

    def test_otherwise_the_release_the_checkpoint_was_saved_with_where_newer(self):
        self.assertEqual(transformers_needed("newtype", "5.31.0", "5.20.2"), "5.31.0")
        self.assertIsNone(transformers_needed("newtype", "5.10.0", "5.20.2"), "an older one would not have it either")
        self.assertIsNone(transformers_needed("newtype", None, "5.20.2"))


if __name__ == "__main__":
    unittest.main()
