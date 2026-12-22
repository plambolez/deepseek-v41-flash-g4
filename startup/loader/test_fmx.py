"""Portable archive, supervisor and shared libcurl checks. No model or credentials."""
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import stream
from startup.loader import fmx, fmx_guest

ROOT = Path(__file__).resolve().parents[2]
URI = "gs://bucket/fixture"


def fixture():
    # Change the number of GPU homes between layers. Interleave compact,
    # dense and DMA-coded spans, one larger than the requested slot size.
    table = struct.pack("<4I", fmx.MAGIC, 1024, 10, 2).ljust(fmx.TABLE_BYTES, b"\0")
    meta = dict(format="FMX1", version=2, pack=stream.PACK_ID, generations=list(stream.GENERATIONS),
                tables=b64encode(table).decode(), merged_zeros=True, placement=[], shards={},
                swap_stride=1024, prefix=URI)
    for layer in range(fmx.LAYERS):
        kinds = [0, 3, 1, 3, 2] + [0] * (fmx.EXPERTS - 5)
        if layer:
            kinds[-1] = 1
        meta["placement"].extend([list(fmx.FORMATS[i]) for i in kinds])
        for tier in ("cpu", "gpu"):
            at = [4096]
            for e, kind in enumerate(kinds):
                n = 1280 if e == 3 else 256 if e != 2 else 512
                at.append(at[-1] + (n if (tier == "gpu") == (kind == 1) else 0))
            meta["shards"][fmx.key(tier, layer)] = dict(offsets=at, size=at[-1], generation=layer+1,
                                                       sha256="f" * 64)
    return meta


@patch.object(stream, "GENERATIONS", ("135", "246"))
class Metadata(unittest.TestCase):
    def test_row_codec_identity(self):
        data = fixture()
        data["zero_signs"] = dict(size=1000000, generation=31, sha256="d" * 64)
        for length, bits, width in ((160, 10, 2), (144, 10, 2), (160, 11, 2), (160, 10, 4)):
            table = struct.pack("<4I", fmx.MAGIC, length, bits, width).ljust(fmx.TABLE_BYTES, b"\0")
            data["tables"] = b64encode(table).decode()
            if (length, bits, width) == (160, 10, 2):
                parsed = fmx.parse(data, URI)
                self.assertEqual(parsed.tables, table)
                self.assertTrue(parsed.row_aligned)
                self.assertEqual(list(parsed.sources), fmx.keys())
                for bad in (dict(size=7), dict(generation=0), dict(sha256=None), dict(sha256="g" * 64)):
                    broken = dict(data, zero_signs={**data["zero_signs"], **bad})
                    with self.assertRaises(ValueError):
                        fmx.parse(broken, URI)
                missing = data.copy()
                del missing["zero_signs"]
                with self.assertRaises(ValueError):
                    fmx.parse(missing, URI)
                missing["merged_zeros"] = False
                self.assertEqual(fmx.parse(missing, URI).tables, table)
            else:
                with self.assertRaises(ValueError):
                    fmx.parse(data, URI)

    def test_padding_is_destination_only(self):
        data = fixture()
        before = json.dumps(data)
        a = fmx.parse(data, URI)
        b = fmx.parse(data, URI, swap=False)
        self.assertEqual(json.dumps(data), before)
        self.assertEqual(a.cold_start % 4096, 0)
        self.assertGreater(a.cold_start, a.warm_bytes)
        self.assertEqual(a.cold_start, b.cold_start)
        self.assertEqual(a.cold_bytes, 40 * (1280 + 256))
        self.assertEqual(a.ram_bytes - b.ram_bytes, 40 * 768)
        self.assertEqual(a.gpu_bytes - b.gpu_bytes, 40 * 512 + 39 * 768)
        self.assertEqual(a.summary()["counts"][1:], [79, 40, 80])
        self.assertEqual(a.sources, b.sources)
        self.assertIn("generation=40", a.sources["gpu/39"].url)
        del data["swap_stride"]
        self.assertEqual(b, fmx.parse(data, URI))

    def test_reject_stale_malformed_or_ambiguous(self):
        for change in (
                lambda d: d.update(prefix="gs://other/archive"),
                lambda d: d.update(generations=["1", "2"]),
                lambda d: d.update(tables="AA=="),
                lambda d: d.update(swap_stride=7),
                lambda d: d["placement"].pop(),
                lambda d: d["placement"][1].__setitem__(2, "cpu"),
                lambda d: d["placement"][1].__setitem__(1, "vram"),
                lambda d: d["shards"].pop("cpu/04"),
                lambda d: d["shards"]["gpu/06"].update(generation=0),
                lambda d: d["shards"]["gpu/06"].update(size=4096),
                lambda d: d["shards"]["cpu/02"]["offsets"].__setitem__(1, 4096),
                lambda d: d["shards"]["cpu/02"]["offsets"].__setitem__(3, 4864),
                lambda d: d["shards"]["cpu/01"]["offsets"].__setitem__(1, 4101)):
            data = fixture()
            change(data)
            with self.subTest(change=change), self.assertRaises(ValueError):
                fmx.parse(data, URI)
        for spec in (URI, URI + "/index.json", URI + "/index.json#0"):
            with self.assertRaises(ValueError):
                fmx.prepare(spec, None, None)

    def test_metadata_only(self):
        data = json.dumps(fixture()).encode()
        with tempfile.TemporaryDirectory() as tmp, patch.object(fmx.Source, "open") as op, \
                patch.object(fmx, "Client") as client:
            op.return_value.size = len(data)
            client.return_value.read.return_value = data
            dest = Path(tmp) / "archive"
            native = fmx.Source.gcs("bucket", "native", 7, 123, None)
            a = fmx.prepare(URI + "/index.json#992", dest, native)
            self.assertEqual(op.call_args.kwargs["generation"], 992)
            self.assertEqual((dest / "placement").read_bytes(), a.placement)
            self.assertEqual((dest / "tables.bin").read_bytes(), a.tables)
            self.assertTrue((dest / "sources").read_text().startswith("992 1024 "))
            for name in fmx.keys():
                self.assertEqual((dest / name).stat().st_size, fmx.INDEX.size)
            self.assertEqual((dest / "complete").read_bytes(), b"FMX1-stream\n")

    def test_handshake(self):
        a = fmx.parse(fixture(), URI)
        plan = (12, a.stride, a.ram_bytes, a.gpu_bytes, 0)
        msg = (a.warm_bytes + a.cold_bytes, a.device_bytes, 8192, 32, 35, a.cold_bytes+a.host_padding, 15360, 7)
        for hello, body, error in ((plan, msg, None), ((13, *plan[1:]), msg, ValueError),
                                   (plan, (0, *msg[1:]), IOError), (plan, msg[:-1], EOFError)):
            meter = stream.ReadMeter()
            x, y = socket.socketpair()
            mark = Mock()
            with x, y, patch.object(stream, "token", return_value="token") as auth:
                x.sendall(struct.pack("<5Q", *hello) + struct.pack(f"<{len(body)}Q", *body))
                x.shutdown(socket.SHUT_WR)
                if error:
                    with self.assertRaises(error):
                        fmx_guest.handoff(y, a, 12, False, mark, meter)
                    if error is ValueError:
                        auth.assert_not_called()
                    self.assertFalse(any(c.args[0] == "expert_stream_ready" for c in mark.call_args_list))
                else:
                    fmx_guest.handoff(y, a, 12, False, mark, meter)
                    self.assertEqual(meter.snapshot()["attempts"]["experts"], 15367)
                    self.assertEqual(meter.snapshot()["retries"]["experts"], 7)
                    self.assertEqual(x.recv(13), struct.pack("<Q", 5) + b"token")
                    self.assertEqual(mark.call_args.kwargs["disk_bytes"], 0)

    def test_early_metadata_excludes_bulk_and_drafter(self):
        parts = [object(), object()]
        initial = [(0, 0, 128), (0, 256, 512), (1, 0, 65536), (1, 70000, 90000)]
        sections = {b"meta": (parts[1], 89000, 1000, ""),
                    b"vision/mmproj": (parts[1], 86000, 3000, ""),
                    b"dspark/gguf": (parts[1], 80000, 6000, ""),
                    b"gguf": (parts[1], 70000, 10000, "")}
        header, dense = fmx_guest.split_dense(parts, initial, sections)
        self.assertEqual(header, initial[:3] + [(1, 89000, 90000)])
        self.assertEqual(dense, [(1, 70000, 80000), (1, 86000, 89000)])
        for bad in ((parts[1], 66000, 1000, ""), (parts[0], 128, 128, "")):
            sections[b"gguf"] = bad
            with self.assertRaises(ValueError):
                fmx_guest.split_dense(parts, initial, sections)

    def test_server_profiles(self):
        for oracle in (False, True):
            env, args = fmx_guest.server_profile(True, True, oracle)
            self.assertEqual(env["FASTMX_WINDOW"], "8")
            self.assertEqual(env["FASTMX_STAGE"], "4")
            self.assertEqual(env["FASTMX_CHUNK"], "1024")
            self.assertEqual(env["FASTMX_KERNEL"], "3")
            self.assertEqual(env.get("FASTMX_TILE"), None if oracle else "16")
            self.assertIn("--reproducible", args)
            for flag, value in [("--spec", "8"), ("--draft-experts", "32"), ("--suffix-draft", "3"),
                                ("--conversation-cache-mib", "512"), ("--conversation-cache-slots", "4")]:
                self.assertEqual(args[args.index(flag) + 1], value)
        for row in (True, False):
            env, args = fmx_guest.server_profile(row, False, False)
            self.assertNotIn("FASTMX_TILE", env)
            self.assertEqual(env["FASTMX_WINDOW"], "1")
            self.assertEqual(env["FASTMX_KERNEL"], "3" if row else "2")
            self.assertEqual(args[:2], ["--spec", "0"])
            self.assertNotIn("--draft-experts", args)

    def test_draft_planning_blocks_and_full_section_gate(self):
        def sha(data):
            return hashlib.sha256(data).hexdigest()

        data = bytes(range(96))
        main, vision = (1, 8, 40), (1, 72, 80)
        part = object()
        section = (part, 40, 29, sha(data[40:69]))
        for bad in (None, 19, 40, 68):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp, \
                    patch.multiple(fmx_guest, BLOCK=8, MASK_BLOCK=8, MASK_SHA=sha(data[16:24]),
                                   DIRECTORY_SHA=sha(data[40:48])), \
                    patch.dict(os.environ, DS41_ABLITERATE="0"):
                paths = [Path(tmp)/"one", Path(tmp)/"two"]
                plan = Path(str(paths[0]) + ".dspark.plan")
                ready = Path(str(paths[0]) + ".dspark.ready")
                dense_ready = Path(str(paths[0]) + ".dense.ready")
                events, written = [], set()

                def stage(files, spans, check):
                    self.assertFalse(ready.exists() or dense_ready.exists())
                    check()
                    for i, lo, hi in spans:
                        self.assertEqual(i, 1)
                        self.assertTrue(written.isdisjoint(range(lo, hi)))
                        written.update(range(lo, hi))
                        os.pwrite(files[1], data[lo:hi], lo)
                        if bad in range(lo, hi):
                            os.pwrite(files[1], b"!", bad)

                def launch(oracle):
                    self.assertTrue(plan.is_file())
                    self.assertEqual(written, set(range(16, 24)) | set(range(40, 48)))
                    events.append("launch")
                    return Mock()

                with paths[1].open("w+b") as f:
                    f.truncate(len(data))
                    fds = [11, f.fileno()]
                    def boot():
                        dense, draft = fmx_guest.prepare_draft(paths[0], part, section, [(1, 8, 96)],
                                                              fds, [main, vision], stage, Mock(), events.append)
                        fmx_guest.start_resident(Mock(row_aligned=True), paths, fds, dense, stage,
                                                 Mock(), launch, lambda name, **_: events.append(name), draft)
                    if bad is not None:
                        with self.assertRaisesRegex(ValueError, "digest mismatch"):
                            boot()
                        self.assertFalse(ready.exists() or dense_ready.exists())
                        self.assertEqual(plan.exists(), bad == 68)
                    else:
                        boot()
                        self.assertEqual(events, ["draft_plan_ready", "launch", "dense_flushed",
                                                  "draft_ready", "metadata_dense_ready"])
                        self.assertEqual(ready.read_text(), section[3])
                        self.assertTrue(dense_ready.is_file())
                        self.assertEqual(written, set(range(8, 69)) | set(range(72, 80)))

    def test_row_writeback_overlaps_registration_and_precedes_dense_reads(self):
        for row, edit in ((False, False), (True, False), (True, True)):
            with self.subTest(row=row, edit=edit), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, DS41_ABLITERATE=str(int(edit))):
                paths = [Path(tmp) / str(i) for i in range(2)]
                ready = Path(str(paths[0]) + ".dense.ready")
                loaded, events = Mock(), []

                def launch(oracle):
                    self.assertFalse(oracle)
                    events.append("launch")
                    return loaded

                def stage(files, ranges, check):
                    self.assertFalse(ready.exists())
                    self.assertEqual(ranges, [(1, 2, 6)])
                    self.assertEqual(files[0], fds[0])
                    check()
                    self.assertEqual(os.pwrite(files[1], b"data", 2), 4)
                    events.append("dense")

                with paths[1].open("w+b") as part, \
                        patch.object(os, "open", wraps=os.open) as op, \
                        patch.object(os, "fsync", side_effect=lambda fd: events.append(fd)):
                    part.truncate(8)
                    fds = [11, part.fileno()]
                    result = fmx_guest.start_resident(Mock(row_aligned=row), paths, fds, [(1, 2, 6)],
                                                      stage, Mock(), launch, events.append)
                    if row:
                        op.assert_called_once_with(paths[1], os.O_WRONLY | os.O_DSYNC)
                    else:
                        op.assert_not_called()
                    self.assertEqual(os.pread(fds[1], 8, 0), b"\0\0data\0\0")
                    expected = ["dense", fds[1], "dense_flushed"] if row else ["dense"]
                    expected.append("metadata_dense_ready")
                    self.assertEqual(events, expected + ["launch"] if edit else ["launch"] + expected)
                    self.assertTrue(ready.is_file())
                    self.assertIs(result, loaded)

    def test_failed_row_writeback_never_releases_dense_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / str(i) for i in range(2)]
            paths[1].touch()
            for edit in ("0", "1"):
                launch = Mock()
                with patch.dict(os.environ, DS41_ABLITERATE=edit), \
                        patch.object(os, "fsync", side_effect=OSError("writeback failed")), \
                        self.assertRaisesRegex(OSError, "writeback failed"):
                    fmx_guest.start_resident(Mock(row_aligned=True), paths, [11, 12], [], Mock(),
                                             Mock(), launch, Mock())
                self.assertFalse(Path(str(paths[0]) + ".dense.ready").exists())
                self.assertEqual(launch.call_count, int(edit == "0"))

    def test_boot_gate_rejects_closed_or_partial_signal(self):
        import io
        gate = runpy.run_path(str(ROOT / "startup/start-serving"))["boot_gate"]
        for message in (b"", b"ready", b"error\n"):
            with self.assertRaises(RuntimeError):
                gate(io.BytesIO(message))
        gate(io.BytesIO(b"ready\n"))

    def test_hole_guard(self):
        with tempfile.TemporaryFile() as f:
            f.truncate(1 << 20)
            with patch.object(os, "lseek", return_value=950000):
                fmx_guest.check_hole(f.fileno(), (0, 100000, 900000))
            with patch.object(os, "lseek", return_value=200000), self.assertRaises(IOError):
                fmx_guest.check_hole(f.fileno(), (0, 100000, 900000))

@unittest.skipUnless(shutil.which("curl-config"), "libcurl development headers required")
class Transport(unittest.TestCase):
    def test_native_ranges_and_event_lifetime(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if mode == "missing":
                    self.send_error(404)
                    return
                start, end = map(int, self.headers["Range"][6:].split("-"))
                data = bytes((i + int(self.path[-1])*43) % 256 for i in range(start, end+1))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start + (mode == 'bounds')}-{end}/{(1 << 35)+211}")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[:-1] if mode == "short" else data)

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            binary = Path(tmp) / "test"
            flags = subprocess.check_output(["curl-config", "--cflags", "--libs"], text=True).split()
            subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
                            "-I" + str(ROOT / "cloud/ds41_download"), "-I" + str(ROOT / "basalt/src/fmx"),
                            Path(__file__).with_suffix(".cpp"),
                            "-o", binary, *flags], check=True)
            task = threading.Thread(target=server.serve_forever)
            task.start()
            try:
                for mode in ("good", "missing", "short", "bounds"):
                    result = subprocess.run([binary, f"http://127.0.0.1:{server.server_port}"], timeout=10)
                    self.assertEqual(result.returncode, 0 if mode == "good" else 7)
            finally:
                server.shutdown()
                task.join()


class Publisher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.publisher = runpy.run_path(str(ROOT / "cloud/publish-fmx"))

    @patch.object(stream, "BUCKET", "test-bucket")
    def test_unsafe_destination_stops_before_upload_sessions(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "check_output", return_value="token"), \
                patch("http.client.HTTPSConnection") as conn, patch("requests.post") as post:
            conn.return_value.getresponse.return_value.__enter__.return_value.status = 403
            with self.assertRaisesRegex(RuntimeError, "403"):
                self.publisher["sessions"](f"gs://{stream.BUCKET}/fixture", Path(tmp) / "new")
            post.assert_not_called()

    def test_resumable_cursor(self):
        from unittest.mock import MagicMock
        session = MagicMock()
        steps = [Mock(status_code=503), Mock(status_code=308, headers={"Range": "bytes=0-4"}),
                 Mock(status_code=201)]
        steps[-1].json.return_value = dict(size=8)
        session.put.return_value.__enter__.side_effect = steps
        with patch("time.sleep"):
            result = self.publisher["put"](session, "https://example", b"abcdefgh", 0, 8)
        self.assertEqual(result["size"], 8)
        self.assertEqual([x.kwargs["headers"]["Content-Range"] for x in session.put.call_args_list],
                         ["bytes 0-7/8", "bytes */8", "bytes 5-7/8"])
        self.assertEqual(bytes(session.put.call_args.kwargs["data"]), b"fgh")

    def test_zero_sign_plane(self):
        import hashlib
        upload = self.publisher["upload"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "zero-signs.bin"
            args = root, URI, name, "https://storage.googleapis.com/upload", bytes([1, 0, 3])
            body = b"FMX1ZS1\n" + struct.pack("<IBII", 1, 128, 0, 0)
            reply = dict(bucket="bucket", name="fixture/" + name, size=len(body), generation="12",
                         md5Hash=b64encode(hashlib.md5(body).digest()).decode())
            with patch.dict(upload.__globals__, put=Mock(return_value=reply)):
                for bad in (body[1:], body[:-1], body + b"x", body[:13] + struct.pack("<IBI", 1, 1, 0)):
                    (root / name).write_bytes(bad)
                    with self.assertRaises(ValueError):
                        upload(*args)
                (root / name).write_bytes(body)
                self.assertEqual(upload(*args), dict(generation=12, size=len(body),
                                                     sha256=hashlib.sha256(body).hexdigest()))

    def test_upload_must_match_encoding_and_checksum(self):
        import hashlib
        upload = self.publisher["upload"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gpu").mkdir()
            path = root / "gpu/00"
            body = fmx.INDEX.pack(4096, *([4352]*384)).ljust(4096, b"\0") + struct.pack("<I", fmx.MAGIC).ljust(256, b"\0")
            path.write_bytes(body)
            reply = dict(bucket="bucket", name="fixture/gpu/00", size=len(body), generation="12",
                         md5Hash=b64encode(hashlib.md5(body).digest()).decode())
            give = Mock(return_value=reply)
            with patch.dict(upload.__globals__, put=give):
                args = (root, URI, "gpu/00", "https://storage.googleapis.com/upload")
                with self.assertRaises(ValueError):
                    upload(*args, bytes(384))
                give.assert_not_called()
                placement = b"\x01" + bytes(383)
                result = upload(*args, placement)
                self.assertEqual(result["generation"], 12)
                self.assertEqual(result["sha256"], hashlib.sha256(body).hexdigest())
                reply["md5Hash"] = ""
                with self.assertRaises(IOError):
                    upload(*args, placement)
