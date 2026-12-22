"""Small in-memory inputs for the guest's shared range queue."""
import multiprocessing as mp
import unittest

import probe
import stream


class Sample:
    def read(self, start, size, *, block, timing=None):
        assert block == 1024 and size == stream.MIB
        if timing:
            timing(0.01, 0.02, 0)
        return start.to_bytes(8, "little") + bytes(size - 8)


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.ctx = mp.get_context("fork")
        self.table = {b"experts": (Sample(), 33, 12 * stream.MIB, ""),
                      b"engram": (None, 0, 0, "")}

    def test_shared_queue(self):
        for shape in ([2, 1, 1, 1], [1, 2, 1, 1]):
            row = probe.trial(self.ctx, self.table, 5 * stream.MIB, shape, None, 2 * stream.MIB)
            self.assertEqual(row["header_ms"], [10] * 4)
            self.assertEqual(row["body_ms"], [20] * 4)
            expected = 0
            for i in range(2, 7):
                expected ^= 33 + i * stream.MIB
            self.assertEqual(row["sample_xor"], hex(expected))

    def test_bounds_checked_before_launch(self):
        for shape in ([0, 4, 1, 1], [2, 2, 3, 0], [1, 129, 1, 1], [1, 1, 0, 1]):
            with self.assertRaises(ValueError):
                probe.trial(self.ctx, self.table, 8 * stream.MIB, shape, None)
        with self.assertRaises(ValueError):
            probe.trial(self.ctx, self.table, 8 * stream.MIB, [1, 1, 1, 1], None, 6 * stream.MIB)
