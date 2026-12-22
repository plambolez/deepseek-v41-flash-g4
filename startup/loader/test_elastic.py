"""Small synthetic priority archive, no model files, GPU or cloud credentials."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import socket
import struct
import threading
import time
import unittest
from unittest.mock import Mock, patch

import stream
from startup.loader import elastic as e


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Pack:
    def __init__(self):
        # Four two-row blocks, deliberately out of native row order.
        order = (7, 3, 5, 0, 4, 6, 2, 1)
        self.index = struct.pack("<16I", *range(8), *(order.index(n) for n in range(8)))
        self.blocks = [b"".join(bytes([r]) * e.WIDTH for r in order[i:i+2]) for i in range(0, 8, 2)]
        self.info = dict(version=1, pack=stream.PACK_ID, engram="expected", index=sha(self.index),
                         blocks=list(map(sha, self.blocks)))
        self.header = json.dumps(self.info).encode().ljust(e.HEADER, b" ")
        self.raw = bytearray(self.header + self.index + b"".join(self.blocks))

    def read(self, offset, size):
        return self.raw[offset:offset+size]

    def readinto(self, offset, dst):
        dst[:] = self.read(offset, len(dst))
        return len(dst)


class Cache(unittest.TestCase):
    def setUp(self):
        self.pack = Pack()
        patcher = patch.multiple(e, HEADER_SHA=sha(self.pack.header), ROWS=2, BLOCK=2*e.WIDTH,
                                 BLOCKS=4, INDEX=len(self.pack.index), PRIORITY_SLABS=1)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.memory = 8 << 30
        self.cache = e.HotRows(Mock(), lambda: self.memory)

    @contextmanager
    def load(self):
        stop = threading.Event()
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(self.cache.load, self.pack, "expected", stop.is_set)
            try:
                until = time.monotonic() + 3
                while self.cache.peak < 4 and time.monotonic() < until:
                    if job.done():
                        job.result()
                    time.sleep(0.01)
                self.assertEqual(self.cache.peak, 4)
                yield
            finally:
                stop.set()
                job.result(timeout=3)

    def test_priority_eviction_and_regrowth(self):
        with self.load():
            for i in range(8):
                self.assertEqual(self.cache.lookup(i), bytes([i])*e.WIDTH)
            self.assertIsNone(self.cache.lookup(30))
            self.memory = (6 << 30) - 3 * e.BLOCK
            self.cache.reserve(True)
            self.assertEqual(self.cache.evicted, 3)
            self.assertEqual(self.cache.lookup(3), b"\x03"*e.WIDTH)
            self.assertIsNone(self.cache.lookup(5))
            self.memory = 8 << 30
            self.cache.reserve(False)
            until = time.monotonic() + 3
            while self.cache.lookup(5) is None and time.monotonic() < until:
                time.sleep(0.01)
            self.assertEqual(self.cache.lookup(5), b"\x05"*e.WIDTH)
        self.assertIsNone(self.cache.lookup(7))
        self.assertFalse(self.cache.blocks)
        self.assertIsNone(self.cache.index)

    def test_never_allocates_under_pressure(self):
        self.memory = e.FLOOR
        self.pack.readinto = Mock(side_effect=AssertionError)
        self.cache.load(self.pack, "expected", lambda: False)
        self.assertEqual(self.cache.peak, 0)
        self.assertIsNone(self.cache.index)

    def test_loan_is_reserved_once_and_critical_pressure_reclaims_everything(self):
        self.cache.blocks = {0: Mock(), 1: Mock()}
        self.memory = (6 << 30) - e.BLOCK
        self.cache.reserve(True)
        self.assertEqual(list(self.cache.blocks), [0])
        self.memory = e.FLOOR - e.GROW_MARGIN
        self.cache.advance(Mock(), self.pack, self.pack.info["blocks"])
        self.assertEqual(list(self.cache.blocks), [0])
        self.memory = e.FLOOR - e.PRIORITY_MARGIN - e.BLOCK
        self.cache.advance(Mock(), self.pack, self.pack.info["blocks"])
        self.assertFalse(self.cache.blocks)

    def test_inflight_counts_against_free_ram(self):
        self.memory = e.FLOOR + e.GROW_MARGIN + 3*e.BLOCK
        pool = Mock()
        pool.submit.return_value.done.return_value = False
        for _ in range(2):
            self.cache.advance(pool, self.pack, self.pack.info["blocks"])
        self.assertEqual(pool.submit.call_count, 3)
        self.cache.reserve(True)
        self.cache.advance(pool, self.pack, self.pack.info["blocks"])
        self.assertEqual(pool.submit.call_count, 3)

    def test_registration_reserves_the_rest_of_ram_even_when_it_looks_free(self):
        pool = Mock()
        pool.submit.return_value.done.return_value = False
        self.cache.priming = True
        self.cache.advance(pool, self.pack, self.pack.info["blocks"])
        self.assertEqual(list(self.cache.pending), [0])
        self.cache.priming = False
        self.cache.advance(pool, self.pack, self.pack.info["blocks"])
        self.assertEqual(list(self.cache.pending), [0, 1, 2, 3])

    def test_slab_budget_survives_repeated_reservations(self):
        pool = Mock()
        pool.submit.return_value.done.return_value = False
        with patch.object(e, "MAX_SLAB_READS", 2):
            self.cache.advance(pool, self.pack, self.pack.info["blocks"])
            self.cache.pending.clear()
            self.cache.reserve(True)
            self.cache.reserve(False)
            self.cache.advance(pool, self.pack, self.pack.info["blocks"])
        self.assertEqual(pool.submit.call_count, 2)

    def test_predictions_have_a_separate_budget_and_never_block(self):
        worker = e.RowService(Mock(), -1, 0, e.WIDTH*10, Mock(), "test")
        worker.hot.blocks[0] = Mock()
        worker.hot.lookup = lambda row: None
        worker.hot.memory = lambda: 8 << 30
        worker.source.read.side_effect = lambda pos, n: bytes([pos//n])*n
        background = Mock()
        hit, slow, failed = Future(), Future(), Future()
        background.submit.side_effect = [hit, slow, failed]

        def request(rows, hints):
            client, server = socket.socketpair()
            with client, server, ThreadPoolExecutor(1) as pool:
                client.sendall(struct.pack("<QQQ", 5, len(rows), len(hints)) +
                               b"".join(struct.pack("<Q", i) for i in rows+hints))
                worker.batch(server, pool, pool, background)
                self.assertEqual(e.receive(client, 1 + e.WIDTH*len(rows)),
                                 b"\x01" + b"".join(bytes([i])*e.WIDTH for i in rows))

        with patch.object(e, "MAX_PREDICTIONS", 3):
            request([1], [1, 2, 2, 3, 4, 5])
            self.assertEqual([c.args[1] for c in background.submit.call_args_list], [2, 3, 4])
            hit.set_result(bytes([2])*e.WIDTH)
            failed.set_exception(IOError("optional read failed"))
            request([2], [6])
            self.assertEqual(worker.avoided, 1)
            request([3, 4], [7, 8])
            self.assertEqual((worker.issued, worker.useful), (3, 1))
            self.assertEqual(worker.source.read.call_count, 3)
            worker.harvest(discard=True)
            self.assertTrue(slow.cancelled())
            request([6], [7, 8])
            self.assertEqual(worker.issued, 3)

    def test_no_extra_reads_after_hedge_budget_is_spent(self):
        worker = e.RowService(Mock(), -1, 0, e.WIDTH*10, Mock(), "test")
        worker.hedges = e.MAX_HEDGES
        def read(off, n):
            time.sleep(0.09)
            return bytes(n)
        worker.source.read.side_effect = read
        spare = Mock()
        with ThreadPoolExecutor(1) as pool:
            self.assertEqual(worker.misses([3], 0, pool, spare), {3: bytes(e.WIDTH)})
        spare.submit.assert_not_called()

    def test_wrong_table_or_corrupted_pack_is_optional(self):
        with self.assertRaises(ValueError):
            self.cache.load(self.pack, "wrong", lambda: False)
        for offset in (0, e.HEADER, e.HEADER + e.INDEX):
            with self.subTest(offset=offset):
                self.pack.raw[offset] ^= 1
                with self.assertRaises(IOError):
                    self.cache.load(self.pack, "expected", lambda: False)
                self.assertIsNone(self.cache.lookup(7))
                self.assertFalse(self.cache.blocks or self.cache.pending)
                self.pack.raw[offset] ^= 1
        with patch.object(stream.downloads.Source, "open", side_effect=IOError) as op:
            with patch.dict(e.os.environ, DS41_ENGRAM_GENERATION=""):
                self.cache.run(Mock(bucket="test"), "expected", lambda: False)
                op.assert_not_called()
            with patch.dict(e.os.environ, DS41_ENGRAM_GENERATION="987"):
                self.cache.run(Mock(bucket="test"), "expected", lambda: False)
                self.assertEqual(op.call_args.kwargs["generation"], 987)
        self.cache.mark.assert_any_call("engram_cache_skipped", error="OSError")

    def test_bad_rows_and_short_original(self):
        worker = e.RowService(Mock(), -1, 13, 13+8*e.WIDTH, Mock(), "test")
        for op, count, row in ((3, 1, 8), (3, 0, 0), (3, 16385, 0), (4, 2, 0), (2, 1, 0)):
            client, server = socket.socketpair()
            with client, server, self.assertRaises(ValueError):
                client.sendall(struct.pack("<QQQ", op, count, row))
                worker.batch(server, None, None)
        worker.source.read.return_value = bytes(e.WIDTH-1)
        with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second, self.assertRaises(IOError):
            worker.misses([3], 13, first, second)

    def test_stalled_read_replaced_only_by_exact_pinned_range(self):
        worker = e.RowService(Mock(), -1, 13, 13+8*e.WIDTH, Mock(), "test")
        done = threading.Event()
        stuck = threading.Event()
        def read(off, size):
            if not stuck.is_set():
                stuck.set()
                if not done.wait(timeout=2):
                    raise AssertionError("waited for straggler")
            return b"V"*size
        worker.source.read.side_effect = read
        with ThreadPoolExecutor(1) as first, ThreadPoolExecutor(1) as second:
            try:
                self.assertEqual(worker.misses([3], 13, first, second), {3: b"V"*e.WIDTH})
            finally:
                done.set()
        self.assertGreater(worker.hedges, 0)
        self.assertTrue(all(call.args == (13+3*e.WIDTH, e.WIDTH) for call in worker.source.read.call_args_list))


class SharedAllowance(unittest.TestCase):
    def worker(self, limit):
        creds = stream.downloads.Credentials(lambda: "new", "test")
        obj = stream.downloads.Source.gcs("test", "rows", 123, e.WIDTH*10, creds)
        meter = stream.ReadMeter(limit)
        source = stream.downloads.Client(obj, "python", before_attempt=meter.counter("foreground"))
        return e.RowService(source, -1, 0, obj.size, Mock(), "test", meter=meter)

    def test_optional_strategies_share_one_budget_and_preserve_demand(self):
        worker = self.worker(3)
        with patch.object(stream.downloads.Client, "_get", return_value=(0, 0)) as get:
            worker.hot.meter.record("cache")
            worker.read(0, 0, "prediction")
            worker.read(1, 0, "hedge")
            for kind in ("prediction", "hedge"):
                with self.assertRaises(stream.BudgetExhausted):
                    worker.read(2, 0, kind)
            worker.preload()
            self.assertEqual(worker.read(3, 0), bytes(e.WIDTH))
            self.assertEqual(get.call_count, 3)
        counts = worker.meter.snapshot()["attempts"]
        for kind in ("cache", "prediction", "hedge", "foreground"):
            self.assertEqual(counts[kind], 1)

    def test_purely_local_read_does_not_spend(self):
        worker = self.worker(1)
        with patch.object(e.os, "pread", return_value=b"x"*e.WIDTH):
            self.assertEqual(worker.read(0, e.WIDTH), b"x"*e.WIDTH)
        self.assertEqual(sum(worker.meter.snapshot()["attempts"].values()), 0)

    def test_cache_race_keeps_existing_verified_blocks(self):
        worker = self.worker(1)
        worker.hot.memory = lambda: 10 << 30
        worker.hot.blocks[0] = Mock()
        missing = Future()
        missing.set_result(None)
        worker.hot.pending[1] = missing
        worker.meter.record("hedge")
        pool = Mock()
        worker.hot.advance(pool, Mock(), ["", ""])
        self.assertEqual(list(worker.hot.blocks), [0])
        self.assertFalse(worker.hot.pending)
        pool.submit.assert_not_called()
