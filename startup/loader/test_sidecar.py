"""Offline loader checks, using a local source and the actual C++ range client."""
import concurrent.futures
import contextlib
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import sidecar


class Pattern:
    def read(self, start, count, *, block=None, timing=None):
        if timing:
            timing(0.02, 0.04, 1)
        return bytes((i % 251 for i in range(start, start+count)))


@contextlib.contextmanager
def exchange(path, source, ready, deadline=0.5, stats=None, slots=None):
    """Serve one request in the background. Propagate its error into the test."""
    def run(listener):
        conn, _ = listener.accept()
        with conn:
            sidecar.handle(conn, source, ready, deadline, stats=stats, slots=slots)
    with socket.socket(socket.AF_UNIX) as listener, concurrent.futures.ThreadPoolExecutor(1) as pool:
        listener.bind(str(path))
        listener.listen()
        listener.settimeout(4)
        future = pool.submit(run, listener)
        try:
            yield
            future.result(timeout=5)
        finally:
            path.unlink()


class SidecarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(dir="/tmp")
        cls.addClassCleanup(temp.cleanup)
        cls.work = Path(temp.name)
        cls.client = cls.work / "client"
        root = Path(__file__).resolve().parents[2] / "basalt"
        subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                        "-I" + str(root / "include"), str(root / "src/platform/range_socket.cpp"),
                        str(Path(__file__).with_name("test_client.cpp")), "-o", str(cls.client)], check=True)

    def setUp(self):
        self.pack = self.work / "part-01.basalt"
        self.ready = self.work / "ready"
        self.sock = Path(str(self.pack) + ".sock")
        self.marker = Path(str(self.pack) + ".streaming")
        self.source = (Pattern(), 1 << 35, 1024)
        for file in (self.pack, self.marker, self.ready, self.sock):
            self.addCleanup(file.unlink, missing_ok=True)

    def call(self, offset=0, size=0):
        return subprocess.run([self.client, self.pack, str(offset), str(size)],
                              capture_output=True, timeout=4)

    def test_marker_fails_closed(self):
        self.assertEqual(self.call().returncode, 2)  # ordinary local file
        self.marker.touch()
        self.assertEqual(self.call().returncode, 1)
        self.sock.touch()
        self.assertEqual(self.call().returncode, 1)

    def test_offsets_and_data(self):
        self.marker.touch()
        with exchange(self.sock, self.source, self.ready):
            pos = self.source[1] + 13
            result = self.call(pos, 1011)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, self.source[0].read(pos, 1011))

    def test_aggregate(self):
        stats = sidecar.TransferStats(mp.get_context("fork"))
        self.marker.touch()
        for size in (3, 5):
            with exchange(self.sock, self.source, self.ready, stats=stats):
                self.assertEqual(self.call(self.source[1], size).returncode, 0)
        row = stats.summary()
        self.assertEqual((row["requests"], row["bytes"], row["retries"]), (2, 8, 2))
        self.assertEqual((row["mean_headers_ms"], row["mean_body_ms"]), (20, 40))

    def test_native_slot_reuse_and_gate_release(self):
        def fill(pos, view, *, timing):
            view[:] = self.source[0].read(pos, len(view), timing=timing)
            return len(view)

        self.marker.touch()
        self.source[0].readinto = fill
        slots = sidecar.Slots()
        self.addCleanup(slots.release)
        used = []
        for n in (33, 5):
            with exchange(self.sock, self.source, self.ready, slots=slots):
                result = self.call(self.source[1], n)
                self.assertEqual(result.stdout, self.source[0].read(self.source[1], n))
            used.append(slots.free[0])
        self.assertIs(used[0], used[1])
        self.ready.touch()
        with exchange(self.sock, self.source, self.ready, slots=slots):
            self.assertEqual(self.call().returncode, 0)
        self.assertTrue(used[0].closed)
        self.assertFalse(slots.free)
        late = slots.take()
        slots.put(late)
        self.assertTrue(late.closed)

    def test_slot_returned_on_failure(self):
        self.marker.touch()
        self.source[0].readinto = lambda *a, **k: 0
        slots = sidecar.Slots()
        self.addCleanup(slots.release)
        with self.assertRaisesRegex(IOError, "short range"):
            with exchange(self.sock, self.source, self.ready, slots=slots):
                self.assertEqual(self.call(self.source[1], 17).returncode, 3)
        self.assertEqual(len(slots.free), 1)

    def test_optional_affinity_stays_in_cpuset(self):
        with patch.dict(os.environ, DS41_RESIDENT_AFFINITY="physical"), \
                patch.object(os, "sched_getaffinity", create=True, return_value={0, 2, 24, 25}), \
                patch.object(os, "sched_setaffinity", create=True) as apply, \
                patch.object(Path, "read_text", side_effect=["0,24", "2,26", "0,24", "1,25"]):
            sidecar.resident_affinity()
            apply.assert_called_once_with(0, {0, 2, 25})

    def test_reject_out_of_section(self):
        self.marker.touch()
        for start, count in [(0, 1), (self.source[1], 1025), (1, 0)]:
            with self.assertRaisesRegex(ValueError, "invalid expert range"):
                with exchange(self.sock, self.source, self.ready):
                    self.assertEqual(self.call(start, count).returncode, 3)

    def test_gate(self):
        self.marker.touch()
        with self.assertRaises(TimeoutError):
            with exchange(self.sock, self.source, self.ready, 0.05):
                self.assertEqual(self.call().returncode, 3)
        with exchange(self.sock, self.source, self.ready, 2):
            release = threading.Timer(0.2, self.ready.touch)
            release.start()
            start = time.monotonic()
            self.assertEqual(self.call().returncode, 0)
            self.assertGreaterEqual(time.monotonic() - start, 0.15)
            release.join()

    def test_wrong_generation(self):
        with patch.multiple(sidecar.stream, BUCKET="test-bucket", GENERATIONS=("101", "202")), \
                patch.object(sidecar.stream, "token", return_value="fake"), patch.object(sidecar.stream, "Object"), \
                patch.object(sidecar.stream, "require_iowa"):
            with self.assertRaisesRegex(ValueError, "generation"):
                sidecar.source_for(self.pack)

    def test_worker_failure(self):
        self.marker.touch()
        with patch.object(self.source[0], "read", return_value=b""):
            with self.assertRaisesRegex(IOError, "short range"):
                with exchange(self.sock, self.source, self.ready):
                    self.assertEqual(self.call(self.source[1], 1).returncode, 3)


if __name__ == "__main__":
    unittest.main()
