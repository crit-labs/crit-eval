"""The reference's chunked recurrences in pieces (crit_eval.quality.reference.recurrences_in_pieces): a long text's
linear-attention recurrence runs a piece at a time from the state the piece before ends in, with the outputs and the
final state of one call."""
import importlib.util
import sys
import types
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch")
class RecurrencesInPiecesTests(unittest.TestCase):
    def _module(self, function):
        """A stand-in transformers modeling module holding `function`, and a layer whose class comes from it."""
        name = "transformers.models.crit_pieces_probe.modeling_crit_pieces_probe"
        module = types.ModuleType(name)
        function.__module__ = name
        module.rule = function
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name)
        return module, type("Layer", (torch.nn.Module,), {"__module__": name})()

    def test_a_long_call_runs_in_pieces_from_the_state_before_them(self):
        from crit_eval.quality.reference import recurrences_in_pieces
        calls = []

        def rule(query, key, value, g, beta, chunk_size=4, initial_state=None, output_final_state=False):
            # a running sum: each position's output is the state after it, the state the sum so far
            calls.append(query.shape[1])
            state = torch.zeros(query.shape[0], query.shape[-1]) if initial_state is None else initial_state
            out = torch.cumsum(query, dim=1) + state[:, None]
            return out, (out[:, -1] if output_final_state else None)
        module, layer = self._module(rule)
        whole = module.rule
        self.assertEqual(recurrences_in_pieces(layer, tokens=10), [f"{module.__name__}.rule"])
        query = torch.randn(2, 23, 3)
        beta = torch.rand(2, 23)
        expected, state = whole(query, query, query, query, beta, chunk_size=4, output_final_state=True)
        calls.clear()
        found, found_state = module.rule(query, query, query, query, beta, chunk_size=4, output_final_state=True)
        self.assertEqual(calls, [8, 8, 7])   # pieces of whole chunks of 4 within 10 tokens
        self.assertTrue(torch.allclose(found, expected, atol=1e-5))
        self.assertTrue(torch.allclose(found_state, state, atol=1e-5))
        self.assertIsNone(module.rule(query, query, query, query, beta, chunk_size=4)[1])
        calls.clear()
        module.rule(query[:, :8], query[:, :8], query[:, :8], query[:, :8], beta[:, :8], chunk_size=4)
        self.assertEqual(calls, [8])   # a call within a piece runs as it is
        self.assertEqual(recurrences_in_pieces(layer, tokens=10), [])   # once per process

    @unittest.skipUnless(importlib.util.find_spec("transformers.models.glm5_next"), "transformers' glm5_next")
    def test_kimi_delta_attention_in_pieces_is_the_whole_call(self):
        # transformers' torch form of Kimi delta attention: pieces of whole chunks give its outputs and final state
        from transformers.models.glm5_next import modeling_glm5_next as glm
        function = unwrapped(glm.chunk_kimi_delta_attention)
        torch.manual_seed(0)
        b, t, h, d = 1, 200, 2, 16
        q, k, v = (torch.randn(b, t, h, d) for _ in range(3))
        g = -torch.rand(b, t, h, d) * 0.5
        beta = torch.rand(b, t, h)
        expected, state = function(q, k, v, g, beta, initial_state=None, output_final_state=True,
                                   use_qk_l2norm_in_kernel=True)
        from crit_eval.quality import reference
        module, layer = self._module(types.FunctionType(function.__code__, function.__globals__, function.__name__,
                                                        function.__defaults__, function.__closure__))
        reference.recurrences_in_pieces(layer, tokens=64)
        found, found_state = module.rule(q, k, v, g, beta, initial_state=None, output_final_state=True,
                                         use_qk_l2norm_in_kernel=True)
        self.assertLess(float((found - expected).abs().max()), 1e-4)
        self.assertLess(float((found_state - state).abs().max()), 1e-4)


def unwrapped(function):
    """transformers' torch form under its hub-kernel wrappers."""
    import inspect
    return inspect.unwrap(function)


if __name__ == "__main__":
    unittest.main()
