"""Layer-level resume and optional integrity checks without model files or GCE."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from quant import fetch


class Layers:
    backend = "curl"
    data = b"prefix" + b"layerzero" + b"layer-one"
    size = len(data)

    def __init__(self):
        self.reads = []

    def readinto(self, offset, view):
        self.reads.append((offset, len(view)))
        view[:] = self.data[offset:offset+len(view)]
        return len(view)


class FetchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "layers"
        self.root.mkdir(mode=0o700)
        self.client = Layers()
        data = self.client.data[6:]
        self.digest = hashlib.sha256(data).hexdigest()
        self.ref = Path(tmp.name) / "ref"
        self.blocks = tuple(hashlib.sha256(data[i:i+9]).hexdigest() for i in (0, 9))
        fetch.Manifest(18, 9, self.digest, self.blocks).save(self.ref)
        for setting in (patch.multiple(fetch, LAYER=9, LAYERS=2, REFERENCE=self.ref),
                        patch.object(fetch, "source", return_value=(object(), 6, self.digest)),
                        patch.object(fetch, "resources", return_value=(48, 36 << 30, 1024)),
                        patch.object(fetch.stream, "client_for", return_value=self.client)):
            setting.start()
            self.addCleanup(setting.stop)

    def run_fetch(self, **kwargs):
        options = dict(layers=[0, 1], threads=1, workers=2, numa=False, serial=False,
                       chunk_mib=1, backend="auto", verify=False, write_manifest=None)
        with redirect_stdout(StringIO()) as out:
            fetch.fetch(SimpleNamespace(**{**options, **kwargs}), self.root)
        return [json.loads(row) for row in out.getvalue().splitlines()]

    def test_hot_path_and_resume(self):
        with patch.object(fetch, "sequence_sha256", side_effect=AssertionError), \
             patch.object(fetch.Manifest, "load", side_effect=AssertionError):
            self.assertFalse(self.run_fetch()[-1]["verified"])
            self.assertEqual(sorted(self.client.reads), [(6, 9), (15, 9)])
            (self.root / "01").unlink()
            (self.root / "01.part").write_bytes(b"partial")
            self.client.reads.clear()
            self.assertEqual(self.run_fetch()[0]["todo"], [1])
            self.assertEqual(self.client.reads, [(15, 9)])
        self.assertEqual((self.root / "01").read_bytes(), b"layer-one")

    def test_check_new_cached_and_offline(self):
        self.assertEqual(self.run_fetch(verify=True)[-1]["verified"], self.digest)
        self.assertEqual(self.run_fetch(verify=True)[0]["todo"], [])
        (self.root / "00").write_bytes(b"wrongdata")
        with self.assertRaisesRegex(ValueError, "cached layer 0"):
            self.run_fetch(verify=True)
        with patch.object(fetch, "source", side_effect=AssertionError), redirect_stdout(StringIO()):
            fetch.verify_only(self.root, [1], 1)
            with self.assertRaisesRegex(ValueError, "cached layer 0"):
                fetch.verify_only(self.root, [0, 1], None)

    def test_corrupt_layer_never_published_when_checked(self):
        self.client.data = b"prefix" + b"wrongdata" + b"layer-one"
        with self.assertRaisesRegex(ValueError, "downloaded layer 0"):
            self.run_fetch(verify=True)
        self.assertFalse((self.root / "00").exists())

    def test_source_pins_and_certification(self):
        target = self.ref.with_name("copy")
        self.run_fetch(write_manifest=target)
        self.assertEqual(fetch.Manifest.load(target).blocks, self.blocks)
        (self.root / "source.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.run_fetch()


class ReferenceTest(unittest.TestCase):
    def test_bundled_1214_reference(self):
        sha = "5565e69f2ab8deb1a2aa294f3cd0f5d7b6e92d19378b748a07b6100f4dddab12"
        pinned = fetch.Manifest.load(fetch.REFERENCE, size=fetch.LAYERS * fetch.LAYER, sha256=sha)
        self.assertEqual(pinned.block_bytes, fetch.LAYER)
        self.assertEqual(len(set(pinned.blocks)), fetch.LAYERS)
        self.assertEqual(hashlib.sha256(fetch.REFERENCE.read_bytes()).hexdigest(),
                         "ec34cbb85456f254672d858c8a3ce69aaf41d954602cfa1d7b004859c0cfa272")
