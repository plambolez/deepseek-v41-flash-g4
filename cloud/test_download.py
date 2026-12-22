"""Exercise the CLI, native ABI, fallback client and resume path against loopback."""
import hashlib
import importlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from cloud import ds41_download as dl
from cloud.ds41_download import files, source
from cloud.ds41_download.transfer import plan

HERE = Path(__file__).resolve().parent
DATA = bytes(range(251)) * 80 + b"last odd tail"
DIGEST = hashlib.sha256(DATA).hexdigest()


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        start, end = map(int, self.headers["Range"][6:].split("-"))
        case = self.path.split("?")[0]
        self.server.calls.append((case, start, end, self.headers.get("If-Match")))
        code = 206
        if case == "/retry" and len(self.server.calls) == 1:
            code = 503
        if case == "/ignore":
            code = 200
        if self.headers.get("If-Match") not in (None, '"v1"'):
            code = 412
        body = DATA[start:end+1]
        if case == "/short":
            body = body[:-1]
        self.send_response(code)
        if case != "/missing":
            self.send_header("ETag", '"v2"' if case == "/changed" else '"v1"')
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(DATA) + (case == '/wrong')}")
        self.send_header("Content-Length", str(len(body)))
        if case == "/encoded":
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        server.calls = cls.calls = []
        cls.url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.build = Path(temp.name)
        cls.backends = ["python"]
        if shutil.which("curl-config"):
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                            "-fPIC", "-shared", "-pthread", source.HERE / "client.cpp",
                            "-lcurl", "-o", cls.build / "libds41_curl.so"], check=True)
            cls.backends.append("curl")
        cls.addClassCleanup(source._load.cache_clear)
        source._load.cache_clear()

    def setUp(self):
        self.calls.clear()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model"
        self.src = dl.Source(self.url + "/ok", len(DATA), etag='"v1"')
        for item in (patch.object(source, "HERE", self.build),
                     patch.dict(os.environ, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")):
            item.start()
            self.addCleanup(item.stop)

    def test_pins_and_strict_responses(self):
        self.assertEqual(dl.Source.open(self.url + "/ok"), self.src)
        for backend in self.backends:
            self.calls.clear()
            client = dl.Client(self.src, backend)
            self.assertEqual(client.read(3, 17), DATA[3:20])
            self.assertEqual(self.calls, [("/ok", 3, 19, '"v1"')])
            for case in ("changed", "wrong", "ignore", "encoded", "missing", "short"):
                with self.subTest(case=case, backend=backend), self.assertRaises(IOError):
                    obj = dl.Source(f"{self.url}/{case}", len(DATA), etag='"v1"')
                    dl.Client(obj, backend, attempts=1).read(0, 7)
            for pos, buf in [(1, b"x"), (len(DATA), bytearray(1)), (-1, bytearray(1)), (0, bytearray())]:
                with self.assertRaises(ValueError):
                    client.readinto(pos, buf)

    def test_credentials_and_retries(self):
        for backend in self.backends:
            self.calls.clear()
            s = dl.Source(self.url + "/retry", len(DATA), etag='"v1"')
            with patch.object(source.time, "sleep"):
                self.assertEqual(dl.Client(s, backend).read(2, 8), DATA[2:10])
                self.assertEqual(len(self.calls), 2)
        creds = dl.Credentials(lambda: "new", "old")
        obj = dl.Source.gcs("example", "pack/part 1", "123", 10, creds)
        self.assertIn("pack%2Fpart%201?alt=media&generation=123", obj.url)
        client = dl.Client(obj, "python")
        with patch.object(client, "_get", side_effect=[(401, 0), (0, 0)]) as get:
            client.read(1, 2)
            self.assertEqual([x.args[2] for x in get.call_args_list], ["old", "new"])
        with self.assertRaises(ValueError):
            dl.Source(self.url, 1, etag='W/"a"')
        with self.assertRaises(ValueError):
            dl.Source("http://example.org", 1, etag='"v1"')
        with self.assertRaises(ValueError):
            dl.Client(self.src, "grpc")

    def test_default_no_bulk_hash_and_no_duplicate_reads(self):
        original = hashlib.sha256
        with patch.object(files.hashlib, "sha256", wraps=original) as hashed:
            result = dl.download(self.src, self.path, offset=13, size=8193, workers=1,
                                 priority=[(2000, 99)], first_chunk=70, chunk=2500)
            self.assertFalse(result["verified"])
            self.assertTrue(all(call.args and len(call.args[0]) < 256 for call in hashed.call_args_list))
        self.assertEqual(self.path.read_bytes(), DATA[13:8206])
        self.assertEqual(self.calls[0][1:3], (2013, 2082))
        self.assertEqual(sum(end - start + 1 for _, start, end, _ in self.calls), 8193)
        prior = len(self.calls)
        self.assertEqual(dl.download(self.src, self.path, offset=13, size=8193)["bytes"], 0)
        self.assertEqual(len(self.calls), prior)
        self.path.write_bytes(bytes(8193))
        with self.assertRaises(FileExistsError):
            dl.download(self.src, self.path, offset=13, size=8193)

    def test_resume_and_changed_partial(self):
        for mode in ("plain", "corrupt", "removed", "verified"):
            with self.subTest(mode=mode):
                output = self.path.with_name(mode)
                kwargs = dict(workers=1, chunk=4096, mapped=True, sha256=DIGEST if mode == "verified" else None)

                def stop(job, done, size):
                    if done >= 8192:
                        raise InterruptedError("pause")

                with self.assertRaises(InterruptedError):
                    dl.download(self.src, output, progress=stop, **kwargs)
                self.assertFalse(output.exists())
                tmp = output.with_suffix(".part")
                if mode == "removed":
                    tmp.unlink()
                if mode in ("verified", "corrupt"):
                    with tmp.open("r+b") as f:
                        f.write(b"x")
                other = dl.Source(self.url + "/ok", len(DATA), etag='"v2"')
                with self.assertRaisesRegex(ValueError, "different source"):
                    dl.download(other, output, **kwargs)
                row = dl.download(self.src, output, **kwargs)
                self.assertEqual(output.read_bytes(), DATA)
                self.assertEqual(row["skipped_bytes"], {"plain": 8192, "verified": 4096}.get(mode, 0))

    def test_no_resume_and_bad_checksum(self):
        bad = "0"*64
        with self.assertRaisesRegex(ValueError, "mismatch"):
            dl.download(self.src, self.path, sha256=bad, resume=False)
        self.assertFalse(list(self.path.parent.iterdir()))
        for _ in range(2):
            self.calls.clear()
            with self.assertRaisesRegex(ValueError, "mismatch"):
                dl.download(self.src, self.path, sha256=bad)
            self.assertTrue(self.calls)
            self.assertFalse(self.path.exists())
        dl.download(self.src, self.path, sha256=DIGEST, resume=False, priority=[(103, 13)])
        self.assertEqual(self.path.read_bytes(), DATA)

    def test_reference_blocks(self):
        local = self.path.with_name("reference")
        local.write_bytes(DATA)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            dl.make_manifest(local, "0"*64, 4096, 2)
        m = dl.make_manifest(local, DIGEST, 4096, 2)
        path = self.path.with_suffix(".json")
        m.save(path)
        self.assertEqual(dl.Manifest.load(path, size=len(DATA), sha256=DIGEST), m)
        with self.assertRaises(ValueError):
            dl.Manifest.load(path, size=2)
        row = dl.download(self.src, self.path, manifest=m, direct=True, chunk=8192)
        self.assertTrue(row["verified"])
        self.assertEqual(dl.verify_file(self.path, manifest=m), DIGEST)
        self.path.write_bytes(DATA[:-1] + b"*")
        with self.assertRaisesRegex(ValueError, "block"):
            dl.verify_file(self.path, manifest=m)

    def test_no_clobber(self):
        for name in ("model", ".model.ds41", "model.part", "model.part.ranges"):
            p = self.path.with_name(name)
            p.write_bytes(b"belongs to someone else")
            p.chmod(0o600)
            with self.assertRaises((ValueError, FileExistsError)):
                dl.download(self.src, self.path)
            self.assertEqual(p.read_bytes(), b"belongs to someone else")
            p.unlink()
            p.symlink_to(self.path.with_name("unused"))
            with self.assertRaises((ValueError, FileExistsError)):
                dl.download(self.src, self.path)
            p.unlink()
        self.assertFalse(self.calls)

    def test_cli_deferred_verification(self):
        def run(*args, ok=True):
            result = subprocess.run([sys.executable, "-B", HERE / "download", *args],
                                    text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode == 0, ok, result.stderr)
            return json.loads(result.stdout) if result.stdout else None

        self.assertFalse(run(self.src.url, self.path, "--mapped", "--backend", "python")["verified"])
        self.calls.clear()
        self.assertTrue(run("--verify-only", self.path, "--sha256", DIGEST)["verified"])
        ref = self.path.with_name("blocks")
        run("--certify", self.path, ref, "--sha256", DIGEST)
        self.assertTrue(run("--verify-only", self.path, "--manifest", ref)["verified"])
        run("--verify-only", self.path, "--sha256", "0"*64, ok=False)
        self.assertFalse(self.calls)


class PlanTests(unittest.TestCase):
    def test_variable_priorities_and_holes(self):
        spans = [dl.Range(4, 17, 7), dl.Range(25, 4, 30, True)]
        class Local:
            backend = "curl"
            size = len(DATA)
            def readinto(self, pos, view):
                view[:] = DATA[pos:pos+len(view)]
                return len(view)

        output = bytearray(b"_"*40)
        done = []
        dl.transfer(Local(), spans, buffer=output, settings=dl.Settings(1, 8, 3),
                    complete=lambda job, result: done.append(job))
        self.assertEqual(done[0], dl.Range(25, 3, 30, True))
        self.assertEqual(output, b"_"*7 + DATA[4:21] + b"_"*6 + DATA[25:29] + b"_"*6)
        start = (1 << 35) + 71
        jobs = plan([dl.Range(5, 9999, start)], len(DATA), start+9999, dl.Settings(2, 8192, 8), aligned=True)
        self.assertEqual([j.size for j in jobs], [4025, 4096, 1878])
        for bad in ([dl.Range(1, 3), dl.Range(9, 2, 1)], [dl.Range(len(DATA), 1)], [dl.Range(0, 0)]):
            with self.assertRaises(ValueError):
                plan(bad, len(DATA), len(DATA), dl.Settings(1, 4, 2))

    def test_host_limits(self):
        mib = source.MIB
        module = importlib.import_module("cloud.ds41_download.transfer")
        with patch.object(module, "resources", return_value=(48, 36 << 30, 1024)):
            self.assertEqual(dl.Settings.choose("curl").workers, 96)
            self.assertEqual(dl.Settings.choose("curl", disk=True), dl.Settings(24, 16*mib, 8*mib))
            self.assertEqual(dl.Settings.choose("curl", disk=True, budget=35*mib).workers, 2)
            with self.assertRaises(MemoryError):
                dl.Settings.choose("curl", disk=True, budget=mib)
        with patch.object(module, "resources", return_value=(192, 512 << 30, 1024)):
            self.assertEqual(dl.Settings.choose("curl").workers, 256)
