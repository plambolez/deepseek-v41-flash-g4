"""Offline checks for the native two-part boot path."""
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch
import sys

from cloud import stream


loader = SourceFileLoader("staging", str(Path(__file__).with_name("start-serving")))
stage = module_from_spec(spec_from_loader(loader.name, loader))
with patch.dict(sys.modules, {"stream": stream}):
    loader.exec_module(stage)


class Part:
    def __init__(self, data):
        self.data = data
        self.size = len(data)

    def read(self, start, size):
        return self.data[start:start+size]


class StagingTest(unittest.TestCase):
    def setUp(self):
        self.parts = [Part(b"H123456789xyz"), Part(b"HH12345678end")]
        self.table = {b"experts": (self.parts[0], 1, 9, ""), b"engram": (self.parts[1], 2, 8, "")}

    def test_exact_coverage(self):
        initial, bulk = stage.split_ranges(self.parts, self.table)
        with tempfile.TemporaryFile() as a, tempfile.TemporaryFile() as b, patch.object(stage, "CHUNK", 3):
            files = [a, b]
            for f, source in zip(files, self.parts):
                f.truncate(source.size)
            stage.init_worker(self.parts, [f.fileno() for f in files])
            with stage.workers, stage.ThreadPoolExecutor(2) as pool:
                for batch in stage.batches(initial):
                    stage.write_batch(batch)
                self.assertEqual(a.read(), b"H" + bytes(9) + b"xyz")
                self.assertEqual(b.read(), b"HH" + bytes(8) + b"end")
                for job in [pool.submit(stage.write_batch, x) for x in stage.batches(bulk)]:
                    job.result()
                for f, source in zip(files, self.parts):
                    f.seek(0)
                    self.assertEqual(f.read(), source.data)

    def test_wrong_part_rejected(self):
        with self.assertRaises(ValueError):
            stage.split_ranges(self.parts[::-1], self.table)

    def test_sparse_native_writer_waits_for_contiguous_prefix(self):
        dl = stream.downloads
        slow = threading.Event()
        part = self.parts[1]
        part.backend = "curl"
        def read(pos, view):
            if pos == 2:
                self.assertTrue(slow.wait(3))
            view[:] = part.read(pos, len(view))
            return len(view)
        part.readinto = read
        table = SimpleNamespace(start=2, written=2, end=10)
        with tempfile.TemporaryFile() as a, tempfile.TemporaryFile() as b, \
             patch.object(stream, "client_for", return_value=part) as client, \
             patch.object(dl.Settings, "choose", return_value=dl.Settings(2, 4, 4)), \
             patch.object(stage, "mark"):
            b.write(b"!" * part.size)
            b.flush()
            def check():
                if not slow.is_set() and stage.os.pread(b.fileno(), 4, 6) == b"5678":
                    self.assertEqual(table.written, 2)
                    slow.set()
            with stage.stager(self.parts, [a.fileno(), b.fileno()]) as writer:
                stage.stage(writer, [], check)
                client.assert_not_called()
                stage.stage(writer, [(1, 2, 10)], check, table)
            self.assertEqual(table.written, 10)
            self.assertTrue(slow.is_set())
            self.assertEqual(stage.os.pread(b.fileno(), part.size, 0), b"!!12345678!!!")

    def test_completed_prefix_and_truncated_stage(self):
        table = SimpleNamespace(start=2, written=2)
        published = []
        pool = SimpleNamespace(imap=lambda *_: iter([3, 3, 2]))
        stage.stage(pool, [(1, 2, 10)], lambda: published.append(table.written), table)
        self.assertEqual(published, [5, 8, 10])
        table.written = 2
        pool.imap = lambda *_: iter([3])
        with self.assertRaisesRegex(IOError, "incomplete staging"):
            stage.stage(pool, [(1, 2, 10)], lambda: None, table)
        self.assertEqual(table.written, 5)

    def test_short_upstream_data_is_never_counted(self):
        with tempfile.TemporaryFile() as output:
            stage.init_worker(self.parts, [output.fileno()])
            with stage.workers, self.assertRaisesRegex(IOError, "short staging"):
                stage.write_batch([(0, 5, 20)])
            self.assertEqual(output.read(), b"")

    @patch.dict(stage.os.environ, DS41_FMX_INDEX="", DS41_ABLITERATE="")
    def test_failure_does_not_publish_ready(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(stage, "SCRATCH", Path(root)), patch.object(Path, "is_mount", return_value=True), \
                 patch.object(stage, "mark"), patch.object(stream, "open_pair", return_value=self.parts), \
                 patch.object(stream, "sections", return_value=self.table), \
                 patch.object(stage, "stage", side_effect=IOError("read failed")), \
                 patch.object(stage.subprocess, "Popen") as start:
                for obj, gen in zip(self.parts, stream.GENERATIONS):
                    obj.generation = gen
                with self.assertRaisesRegex(IOError, "read failed"):
                    stage.main()
                self.assertFalse((Path(root) / "models/experts.ready").exists())
                start.assert_not_called()
