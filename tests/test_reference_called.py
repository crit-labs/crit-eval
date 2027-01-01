"""The reference's out-of-order forward sizes its free margin and its chunks from the device, not from one card."""
from types import SimpleNamespace
import unittest

try:
    from crit_eval.quality import reference
except ImportError:   # the reference's own dependencies (torch, transformers) are not installed here
    reference = None


@unittest.skipIf(reference is None, "the reference's dependencies")
class CalledChunkTests(unittest.TestCase):
    def chunk(self, heads, chunk, length, margin):
        model = SimpleNamespace(config=SimpleNamespace(num_attention_heads=heads))
        return reference.StreamingReference._called_chunk(model, chunk, length, margin)

    def test_a_chunk_fits_its_per_chunk_tensors_in_the_margin(self):
        # 8 bytes a head, a chunk row and a position: 32 heads over 100,000 positions hold 167 rows in 4 GiB, 671 in 16
        self.assertEqual(self.chunk(32, 4096, 100_000, 4 << 30), 128)
        self.assertEqual(self.chunk(32, 4096, 100_000, 16 << 30), 512)
        self.assertEqual(self.chunk(32, 4096, 100_000, 1 << 40), 4096)    # never past the asked chunk
        self.assertEqual(self.chunk(32, 4096, 1000, 4 << 30), 4096)       # a short text keeps the asked chunk
        self.assertEqual(self.chunk(32, 4096, 100_000, 0), 16)            # at least 16 rows

    def test_the_margin_is_a_share_of_the_device(self):
        self.assertTrue(0 < reference.CALLED_FREE_SHARE < 1)


@unittest.skipIf(reference is None, "the reference's dependencies")
class StoredBufferTests(unittest.TestCase):
    def test_a_skeletons_large_zero_buffers_are_untouched_mappings(self):
        import torch
        with reference._meta_parameters():
            large = torch.zeros(1024, 1024, dtype=torch.float32)
            small = torch.zeros(4)
        self.assertEqual((large.shape, large.dtype, large.device.type), ((1024, 1024), torch.float32, "cpu"))
        self.assertTrue((large == 0).all() and (small == 0).all())
        large[0, 0] = 1.0   # ordinary memory: a module may fill it
        self.assertEqual(large.sum().item(), 1.0)

    def test_only_the_layers_stored_buffers_leave_the_host(self):
        import torch
        layer = torch.nn.Module()
        layer.register_buffer("codes", torch.zeros(4, dtype=torch.uint8))
        layer.register_buffer("frequencies", torch.ones(4))
        skeleton = torch.nn.Module()
        skeleton.layers = torch.nn.ModuleList([layer])
        skeleton.register_buffer("scale", torch.ones(1))
        stored = {"model.layers.0.codes", "model.scale"}
        model = SimpleNamespace(torch=torch, skeleton=skeleton, names=dict(skeleton.state_dict(keep_vars=True)),
                                checkpoint=SimpleNamespace(has=stored.__contains__), _key=lambda name: "model." + name)
        reference.StreamingReference._stored_buffers_to_meta(model)
        self.assertTrue(layer.codes.is_meta and model.names["layers.0.codes"].is_meta)   # its load supplies it
        self.assertFalse(layer.frequencies.is_meta or skeleton.scale.is_meta)            # computed, or outside the layers


if __name__ == "__main__":
    unittest.main()
