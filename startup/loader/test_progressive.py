"""Offline cross-language checks with a sparse file and the actual PleReader worker."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

import sidecar
from startup.loader import elastic


class PlacementTest(unittest.TestCase):
    def plan(self, ranges, start=10, end=50):
        client, server = socket.socketpair()
        with client, server:
            client.sendall(sidecar.REQUEST.pack(1, len(ranges)) +
                           b"".join(sidecar.REQUEST.pack(*x) for x in ranges))
            result = sidecar.spill_ranges(server, start, end)
            self.assertEqual(client.recv(1), b"\x01")
            return result

    def test_complement(self):
        self.assertEqual(self.plan([(14, 7), (25, 16), (21, 4)]), [(0, 10, 14), (0, 41, 50)])
        self.assertEqual(self.plan([(22, 28), (10, 12)]), [])
        base = 1 << 38
        self.assertEqual(self.plan([(base + 1, 5)], base, base + 6), [(0, base, base + 1)])

    def test_invalid_plan(self):
        for spans in [[], [(10, 0)], [(9, 8)], [(41, 10)], [(10, 4), (13, 1)], [(10, 9), (10, 9)]]:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                self.plan(spans)

    def test_bad_pages(self):
        worker = sidecar.Engram(Mock(), -1, 63, 6010, Mock())
        for op, count, off in [(2, 1, 8192), (2, 1, 1), (2, 0, 0), (2, 1025, 0), (1, 1, 0)]:
            client, server = socket.socketpair()
            with client, server, self.assertRaises(ValueError):
                client.sendall(struct.pack("<QQQ", op, count, off))
                worker.batch(server, None)


class ProgressiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(dir="/tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        cls.client = cls.work / "pages"
        root = Path(__file__).resolve().parents[2] / "basalt"
        platform = root / "src/platform"
        sources = [platform / (name + ".cpp") for name in ("direct_file", "direct_file_posix", "range_socket")]
        flags = ["-ffunction-sections", "-Wl,--gc-sections"]
        if sys.platform == "darwin":
            flags = ["-DO_DIRECT=0", "-Wl,-dead_strip"]
        else:
            sources.append(platform / "file.cpp")
        subprocess.run(["c++", "-std=c++20", "-pthread", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I" + str(root / "include"), *flags, *sources, root / "src/ngram/ple_reader.cpp",
                        Path(__file__).with_name("test_pages.cpp"), "-o", cls.client], check=True)

    @contextmanager
    def run_reader(self, rows=False):
        with tempfile.TemporaryDirectory(dir=self.work) as tmp, socket.socket(socket.AF_UNIX) as listener:
            path = Path(tmp) / "table"
            listener.bind(str(path) + ".ctl")
            listener.listen(4)
            listener.settimeout(4)
            with path.open("x+b") as table:
                table.truncate(len(self.data))
                args = self.source, table.fileno(), 53, len(self.data), self.mark
                self.reader = elastic.RowService(*args, "fixture") if rows else sidecar.Engram(*args)
                env = dict(os.environ, DS41_ENGRAM_ELASTIC=str(int(rows)))
                with subprocess.Popen([self.client, path, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, env=env) as proc:
                    try:
                        sock, _ = listener.accept()
                        with sock:
                            self.assertEqual(sidecar.spill_ranges(sock, 100, 1000), [(0, 178, 700)])
                        yield listener, proc
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait()

    def setUp(self):
        self.data = bytes(i % 251 for i in range(53 + 264 * 80))
        self.source = Mock()
        self.source.read.side_effect = lambda off, size: self.data[off:off+size]
        self.mark = Mock()

    def test_mixed_pages_then_direct(self):
        rows = [79, 15, 0, 15, 1, 49]
        expected = b"".join(self.data[53+i*264:53+(i+1)*264] for i in rows)
        with self.run_reader() as (listener, proc), ThreadPoolExecutor(1) as service:
            os.pwrite(self.reader.fd, self.data[:4096], 0)
            self.reader.written = 4096
            work = service.submit(self.reader.serve, listener)
            try:
                self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                self.assertEqual(proc.stdout.read(len(expected)), expected)
                self.assertGreater(self.reader.remote, 0)
                self.assertGreater(self.reader.local, 0)
                self.assertTrue(all(call.args[0] >= 4096 for call in self.source.read.call_args_list))
                os.pwrite(self.reader.fd, self.data, 0)
                os.fsync(self.reader.fd)
                self.reader.complete.set()
                out, err = proc.communicate(input=b"xx", timeout=5)
                self.assertEqual(proc.returncode, 0, err)
                self.assertEqual(out, expected * 2)
                self.assertEqual([x.args[0] for x in self.mark.call_args_list].count("engram_direct"), 1)
            finally:
                self.reader.stop.set()
                work.result(timeout=5)

    def test_hot_local_remote_window_then_direct(self):
        ids = [79, 15, 0, 15, 1, 49]
        def row(i):
            return self.data[53+i*264:53+(i+1)*264]
        expected = b"".join(map(row, ids))
        with self.run_reader(rows=True) as (listener, proc), ThreadPoolExecutor(1) as service:
            os.pwrite(self.reader.fd, self.data[:4096], 0)
            self.reader.written = 4096
            self.reader.hot.memory = lambda: 8 << 30
            self.reader.hot.lookup = lambda i: row(i) if i == 79 else None
            work = service.submit(self.reader.serve, listener)
            try:
                self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
                self.assertEqual(proc.stdout.read(len(expected)), expected)
                self.assertEqual((self.reader.batches, self.reader.hits, self.reader.local, self.reader.remote),
                                 (1, 1, 2, 2))
                # Row 15 overlaps the written prefix. Both halves must use the pinned original.
                self.assertCountEqual([c.args for c in self.source.read.call_args_list],
                                      [(53+i*264, 264) for i in (15, 49)])
                os.pwrite(self.reader.fd, self.data, 0)
                os.fsync(self.reader.fd)
                self.reader.complete.set()
                out, err = proc.communicate(input=b"xx", timeout=5)
                self.assertEqual(proc.returncode, 0, err)
                self.assertEqual(out, expected * 2)
                names = [c.args[0] for c in self.mark.call_args_list]
                self.assertEqual(names.count("engram_direct"), 1)
                self.assertEqual(names.count("engram_reserve"), 2)
            finally:
                self.reader.stop.set()
                work.result(timeout=5)

    def test_incomplete_window_cannot_read_sparse_table(self):
        with self.run_reader(rows=True) as (listener, proc):
            for value in (1, 0):
                sock, _ = listener.accept()
                with sock:
                    self.assertEqual(sidecar.REQUEST.unpack(sidecar.receive(sock, 16)), (4, value))
                    sock.sendall(b"\x01")
            sock, _ = listener.accept()
            with sock:
                self.assertEqual(sidecar.REQUEST.unpack(sidecar.receive(sock, 16)), (3, 5))
                sidecar.receive(sock, 5 * 8)
                sock.sendall(b"\x01short")
            out, _ = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 4)
            self.assertEqual(out, b"")

    def test_interrupted_response_never_reads_holes(self):
        with self.run_reader() as (listener, proc):
            sock, _ = listener.accept()
            with sock:
                _, n = sidecar.REQUEST.unpack(sidecar.receive(sock, 16))
                sidecar.receive(sock, 8 * n)
                sock.sendall(b"\x01short")
            out, _ = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 4)
            self.assertEqual(out, b"")

    def test_short_upstream_read_refused(self):
        with self.run_reader() as (listener, proc), ThreadPoolExecutor(2) as pool:
            self.source.read.side_effect = lambda off, size: b""
            sock, _ = listener.accept()
            with sock, self.assertRaisesRegex(IOError, "short Engram"):
                self.reader.batch(sock, pool)
            out, _ = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 4)
            self.assertEqual(out, b"")
