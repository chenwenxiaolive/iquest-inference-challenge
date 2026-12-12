import os
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from starter.model import Model, attention, rope
from tests.fixtures import make_checkpoint


def tp_rank(rank, directory, init_file):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=2)
    try:
        model = Model(directory, rank, 2, "cpu", 16, torch.float32)
        output = model.forward([1, 2, 3, 4, 5, 6])
        reference = Model(directory, 0, 1, "cpu", 16, torch.float32).forward([1, 2, 3, 4, 5, 6])
        torch.testing.assert_close(output, reference, atol=2e-5, rtol=2e-5)
    finally:
        dist.destroy_process_group()


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory(dir=os.environ["TEST_ARTIFACTS"])
        make_checkpoint(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_chunked_prefill_decode_and_reset(self):
        model = Model(self.temp.name, device="cpu", max_context=16, dtype=torch.float32)
        expected = model.forward([1, 2, 3, 4, 5, 6])
        model.reset()
        model.forward([1, 2])
        model.forward([3, 4, 5])
        actual = model.forward([6])
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        model.reset()
        after_reset = model.forward([7, 8])
        fresh = Model(self.temp.name, device="cpu", max_context=16, dtype=torch.float32).forward([7, 8])
        torch.testing.assert_close(after_reset, fresh)
        with self.assertRaises(ValueError):
            model.forward([1] * 16)

    def test_sink_denominator_and_sliding_window(self):
        q = torch.zeros(1, 2, 4)
        k = torch.zeros(4, 1, 4)
        v = torch.arange(4.0).view(4, 1, 1).expand(4, 1, 4)
        output = attention(q, k, v, torch.tensor([3]), torch.arange(4), 2, torch.zeros(1, 4), 0.5)
        torch.testing.assert_close(output, torch.full_like(output, 5 / 3))

    def test_rope_keeps_unrotated_channels(self):
        x = torch.arange(16.0).reshape(2, 2, 4)
        y = rope(x, torch.tensor([0, 1]), 2, 10000.0)
        torch.testing.assert_close(x[0], y[0])
        self.assertTrue(torch.equal(x[..., 2:], y[..., 2:]))

    def test_tensor_parallel_matches_single_rank(self):
        mp.spawn(tp_rank, args=(self.temp.name, str(Path(self.temp.name) / "gloo")), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
