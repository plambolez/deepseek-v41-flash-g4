"""Offline tests, including a real HTTP/1.1 libcurl client against loopback."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bench


BASE = (1 << 35) + 17
DATA = bytes(range(251)) * 1200
SPANS = [
    dict(offset=3, bytes=7, first=False),
    dict(offset=10, bytes=9, first=False),
    dict(offset=19, bytes=1, first=True),
    dict(offset=79, bytes=245767, first=True),
    dict(offset=250000, bytes=31, first=False),
]
EXPECTED = hashlib.sha256(DATA[3:20] + DATA[79:245846] + DATA[250000:250031]).hexdigest()


class Fixture:
    def read(self, offset, size, *, block, timing):
        timing(0, 0, 0)
        return DATA[offset - BASE:offset - BASE + size]


class TestPlan(unittest.TestCase):
    def test_scattered_pages_use_object_alignment(self):
        size = 202758032400
        spans = bench.scattered_pages(BASE, size, 256)
        jobs = bench.plan(spans, BASE, size, 8 * bench.MIB, "first")
        self.assertEqual(len(jobs), 256)
        self.assertTrue(all(j.offset % 4096 == 0 and j.size == 4096 for j in jobs))
        self.assertGreater(jobs[-1].offset - jobs[0].offset, size * 0.99)
        for count in (0, 3):
            with self.assertRaises(ValueError):
                bench.scattered_pages(BASE, 5 * 4096, count)

    def test_example(self):
        spans = json.loads((bench.HERE / "priority.json").read_text())
        for chunk in (8, 32, 64):
            file = bench.plan(spans, 0, 2 << 30, chunk * bench.MIB, "file")
            first = bench.plan(spans, 0, 2 << 30, chunk * bench.MIB, "first")
            self.assertEqual(len(file), 2048 // chunk)
            self.assertEqual(sum(j.size for j in first if j.first), 512 * bench.MIB)
            self.assertEqual(sorted(first), file)
            self.assertEqual([j.first for j in first], [True] * (512 // chunk) + [False] * (1536 // chunk))

    def test_case(self):
        self.assertEqual(bench.parse_case("grpc:8:64:first"), ("grpc", 8, 64, "first"))
        self.assertEqual(bench.parse_case("curl-dir:48:1024:file"), ("curl-dir", 48, 1024, "file"))
        for case in ("curl:8:8", "python:129:8:file", "grpc:0:1:first", "g:1:1:first",
                     "curl:a:2:file", "curl:8:8:reverse", "curl:8:0:file"):
            with self.subTest(case=case), self.assertRaises(argparse.ArgumentTypeError):
                bench.parse_case(case)

    def test_block_digest_includes_short_tail(self):
        body = b"x" * (16 * bench.MIB)
        expected = hashlib.sha256(hashlib.sha256(body).digest() + hashlib.sha256(b"!").digest()).hexdigest()
        self.assertEqual(bench.check_bytes(body + b"!", True), expected)
        self.assertNotEqual(bench.check_bytes(body + b"?", True), expected)
        self.assertNotEqual(bench.check_bytes(body + b"!", False), expected)

    def test_scatter_and_merge(self):
        jobs = bench.plan(SPANS, BASE, len(DATA), 65536, "file")
        self.assertEqual([j.size for j in jobs], [16, 1, 65536, 65536, 65536, 49159, 31])
        first = bench.plan(SPANS, BASE, len(DATA), 65536, "first")
        self.assertEqual(first, jobs[1:-1] + [jobs[0], jobs[-1]])
        self.assertEqual(first[0], bench.Job(BASE + 19, 1, 16, True))
        self.assertEqual(first[-1].dst, 245784)
        mixed = bench.plan(SPANS, BASE, len(DATA), 16, "first", first_limit=65536)
        self.assertEqual(mixed[:-3], first[:-2])
        self.assertEqual([j.size for j in mixed[-3:]], [16, 16, 15])

    def test_bad_inputs(self):
        for spans in ([], SPANS[::-1], SPANS[:2], [SPANS[2]] * 2,
                      [dict(offset=0, bytes=True, first=True)],
                      [dict(offset=-1, bytes=1, first=True)],
                      [dict(offset=0, bytes=0, first=True)],
                      [dict(offset=len(DATA), bytes=1, first=True)],
                      [dict(offset=0, bytes=1, first=1)]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                bench.plan(spans, BASE, len(DATA), 512, "first")

    def test_ready_waits_for_last_required_completion(self):
        jobs = bench.plan(SPANS[:4], BASE, len(DATA), len(DATA), "first")
        times = [bench.Timing(0, 1, 1, 4), bench.Timing(0, 2, 2, 3), bench.Timing(3, 5, 6, 9)]
        row = bench.summary(jobs, times, "curl")
        self.assertEqual((row["required_s"], row["total_s"]), (4, 9))
        self.assertEqual(row["required_bytes"], 245768)
        self.assertEqual(row["payload_wait_ms"], [2000, 2000, 3000])
        for bad in (times[1:], [bench.Timing(0, 2, 1, 4), *times[1:]]):
            with self.assertRaises(ValueError):
                bench.summary(jobs, bad, "curl")

    def test_stragglers_are_weighted_by_bytes(self):
        jobs = [bench.Job(0, 1, 0, True), bench.Job(1, 99, 1, True), bench.Job(100, 100, 100, False)]
        times = [bench.Timing(0, 0, 1, end) for end in (7, 3, 5)]
        row = bench.summary(jobs, times, "grpc")
        self.assertEqual((row["required_p99_bytes_s"], row["p99_bytes_s"]), (3, 5))
        self.assertEqual((row["required_s"], row["total_s"]), (7, 7))
        self.assertNotIn("header_ms", row)

    def test_python_shared_destination(self):
        jobs = bench.plan(SPANS, BASE, len(DATA), 8192, "first")
        row = bench.run_case(Fixture(), "", jobs, 5, "python", None, EXPECTED)
        self.assertIn("header_ms", row)
        self.assertNotIn("first_payload_s", row)
        blocks = hashlib.sha256(bytes.fromhex(EXPECTED)).hexdigest()
        checked = bench.run_case(Fixture(), "", jobs, 5, "python", None, blocks, blocks=True)
        self.assertEqual(checked["block_sha256"], blocks)
        self.assertNotIn("sha256", checked)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.headers.get("Authorization") or not self.path.endswith("?generation=23"):
            self.send_error(403)
            return
        start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
        self.server.reads.append((start, end))
        body = DATA[start - BASE:end + 1 - BASE]
        mode = self.server.mode
        self.send_response(200 if mode == "ignored" else 206)
        if mode != "missing":
            self.send_header("Content-Range", f"bytes {start + (mode == 'wrong')}-{end}/{BASE + len(DATA)}")
        if mode == "encoded":
            self.send_header("Content-Encoding", "gzip")
        if mode == "short":
            body = body[:-1]
        if mode == "long":
            body += b"!"
        if mode != "normal":
            self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            if mode == "normal":
                raise


@unittest.skipUnless(shutil.which("curl-config"), "libcurl development files required")
class TestCurl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        env.start()
        cls.addClassCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.binary = Path(tmp.name) / "curl_reader"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-pthread", str(bench.HERE.parents[2] / "cloud/ds41_download/probe.cpp"), "-lcurl", "-o", str(cls.binary)], check=True)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.addClassCleanup(cls.server.server_close)
        thread = threading.Thread(target=cls.server.serve_forever)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)
        cls.obj = SimpleNamespace(url=f"http://127.0.0.1:{cls.server.server_port}/o/fixture?generation=23",
                                  generation="23", size=BASE + len(DATA))

    def setUp(self):
        self.server.mode = "normal"
        self.server.reads = []
        self.jobs = bench.plan(SPANS, BASE, len(DATA), 65536, "first")

    def test_priority_and_digest(self):
        row = bench.run_case(self.obj, "", self.jobs, 1, "curl", self.binary, EXPECTED)
        self.assertEqual(self.server.reads, [(j.offset, j.offset + j.size - 1) for j in self.jobs])
        self.assertLess(row["required_s"], row["total_s"])
        bench.run_case(self.obj, "", self.jobs, 4, "curl", self.binary, EXPECTED)
        with self.assertRaisesRegex(ValueError, "differs"):
            bench.run_case(self.obj, "", self.jobs, 4, "curl", self.binary, "0" * 64)

    @unittest.skipUnless(shutil.which("openssl"), "test certificate requires openssl")
    def test_untrusted_tls_rejected(self):
        key, cert = self.binary.parent / "key.pem", self.binary.parent / "cert.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-subj", "/CN=127.0.0.1", "-keyout", key, "-out", cert], check=True, capture_output=True)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.socket = ctx.wrap_socket(server.socket, server_side=True)
            server.mode, server.reads = "normal", []
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            obj = SimpleNamespace(url=f"https://127.0.0.1:{server.server_port}/o/fixture?generation=23",
                                  generation="23", size=self.obj.size)
            try:
                for backend in ("curl", "curl-dir"):
                    with self.subTest(backend=backend), self.assertRaises(subprocess.CalledProcessError):
                        bench.run_case(obj, "", self.jobs, 1, backend, self.binary, None)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(server.reads, [])

    def test_invalid_responses(self):
        jobs = [bench.Job(BASE + 11, 77, 0, True)]
        for mode in ("missing", "wrong", "ignored", "short", "long", "encoded"):
            self.server.mode = mode
            with self.subTest(mode=mode), self.assertRaises(subprocess.CalledProcessError):
                bench.run_case(self.obj, "", jobs, 1, "curl", self.binary, None)
        self.assertEqual(len(self.server.reads), 6)

    def test_scratch_writes_do_not_overlap_and_pad_only_the_tail(self):
        size = 17 * 4096 + 123
        jobs = bench.plan([dict(offset=7, bytes=size, first=True)], BASE, len(DATA), 8192, "file")
        with tempfile.TemporaryFile() as f:
            f.truncate(size)
            times = bench.native(self.binary, self.obj, "", jobs[::-1], 4, f.fileno(), False, disk=True)
            self.assertEqual(len(times), len(jobs))
            self.assertEqual(f.read(), DATA[7:7 + size] + bytes(4096 - 123))
            bad = [bench.Job(BASE, 1, 0, True), bench.Job(BASE + 1, size - 1, 1, True)]
            f.truncate(size)
            with self.assertRaises(subprocess.CalledProcessError):
                bench.native(self.binary, self.obj, "", bad, 1, f.fileno(), False, disk=True)
        with tempfile.NamedTemporaryFile() as f:
            f.truncate(size)
            with self.assertRaises(subprocess.CalledProcessError):
                bench.native(self.binary, self.obj, "", jobs, 4, f.fileno(), False, disk=True)

    def test_bad_mapping_and_credentials_rejected_before_fetch(self):
        for jobs, token in (([bench.Job(BASE, 1, 0, True)] * 2, ""),
                            ([bench.Job(self.obj.size, 1, 0, True)], ""),
                            (self.jobs, "fake")):
            with self.assertRaises(subprocess.CalledProcessError):
                bench.run_case(self.obj, token, jobs, 1, "curl", self.binary, None)
        self.assertEqual(self.server.reads, [])
