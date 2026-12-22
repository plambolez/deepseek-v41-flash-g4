"""Offline regression tests for the G4 transfer probe."""
import hashlib
import os
import struct
import tempfile
import time
import unittest
from unittest.mock import patch, Mock

from cloud import stream


class Part:
    def __init__(self, number, pack, entries):
        self.body = b"abcdefg" * 2500
        self.size = 65536 + len(self.body)
        self.header = (struct.pack("<8sIIQBB6s32s", b"BASALTMF", 3, len(entries),
                                   self.size, number, 1, bytes(6), pack) + b"".join(entries)).ljust(65536, b"\0")

    def read(self, start, size):
        return (self.header + self.body)[start:start+size]


class ConfiguredProbe(unittest.TestCase):
    def setUp(self):
        settings = patch.multiple(stream, BUCKET="test-bucket", GENERATIONS=("135", "246"))
        settings.start()
        self.addCleanup(settings.stop)


class StreamTest(ConfiguredProbe):
    def test_sections_and_split_writes(self):
        digest = hashlib.sha256()
        entries = []
        for i, name in enumerate((b"experts", b"engram")):
            digest.update(name + b"\0" + struct.pack("<BQQ", i, 65536, 17500) + bytes(32))
            entries.append(struct.pack("<64sQQ32sB15s", name, 65536, 17500, bytes(32), i, bytes(15)))
        parts = [Part(0, digest.digest(), entries), Part(1, digest.digest(), entries[1:])]
        with patch.object(stream, "PACK_ID", digest.hexdigest()):
            table = stream.sections(parts)
            self.assertIs(table[b"engram"][0], parts[1])
            with tempfile.TemporaryFile() as output:
                fd = output.fileno()
                result, sample = stream.transfer(table[b"engram"], 13, 16543, 3, 4096,
                    lambda offset, data: stream.disk_write(fd, offset, data),
                    lambda: os.fsync(fd), time.monotonic())
                self.assertEqual(result["bytes"], 16543)
                self.assertEqual(output.read(), parts[1].body[13:13+16543])
                self.assertEqual(sample, parts[1].body[13:13+4096])
            parts[1] = Part(1, bytes(32), [])
            with self.assertRaisesRegex(ValueError, "identity"):
                stream.sections(parts)

    def test_exact_generation_and_range(self):
        with patch.object(stream.requests, "get") as get, patch.object(stream, "LOCAL") as local:
            get.return_value.json.return_value = {"generation": "135", "size": "50", "storageClass": "STANDARD"}
            obj = stream.Object(1, "fake")
            response = Mock(status_code=206, content=b"abc", headers={"Content-Range": "bytes 5-7/50"})
            response.iter_content.return_value = iter([b"a", b"bc"])
            local.session.get.return_value.__enter__.return_value = response
            self.assertEqual(obj.read(5, 3), b"abc")
            self.assertIn("/b/test-bucket/o/native-1214%2F", get.call_args.args[0])
            self.assertIn("generation=135", local.session.get.call_args.args[0])
            self.assertEqual(local.session.get.call_args.kwargs["headers"]["Range"], "bytes=5-7")
            response.iter_content.assert_called_once_with(chunk_size=3)
            response.iter_content.return_value = iter([b"a"])
            with self.assertRaises(IOError):
                obj.read(5, 3)
            response.status_code = 200
            with self.assertRaises(ValueError):
                obj.read(5, 3)

    def test_validate_headers_before_reading(self):
        with patch.object(stream.requests, "get") as get, patch.object(stream, "LOCAL") as local:
            get.return_value.json.return_value = {"generation": "135", "size": "50", "storageClass": "STANDARD"}
            obj = stream.Object(1, "fake")
            for invalid in [{"Content-Length": "50"}, {"Content-Encoding": "gzip"},
                            {"Content-Range": "bytes 5-7/51"}]:
                response = Mock(status_code=206, headers={"Content-Range": "bytes 5-7/50", **invalid})
                local.session.get.return_value.__enter__.return_value = response
                with self.assertRaises(ValueError):
                    obj.read(5, 3)
                response.iter_content.assert_not_called()
            local.session.get.reset_mock()
            for off, count in [(-1, 1), (50, 1), (0, 0), (12, 39)]:
                with self.assertRaises(ValueError):
                    obj.read(off, count)
            local.session.get.assert_not_called()

    def test_retry_and_control_mode(self):
        with patch.object(stream.requests, "get") as get, patch.object(stream, "LOCAL") as local, \
                patch.object(stream.time, "sleep"):
            get.return_value.json.return_value = {"generation": "135", "size": "50", "storageClass": "STANDARD"}
            obj = stream.Object(1, "fake")
            response = Mock(status_code=206, content=b"abc", headers={"Content-Range": "bytes 5-7/50"})
            response.iter_content.side_effect = [stream.requests.ConnectionError(), iter([b"abc"])]
            local.session.get.return_value.__enter__.return_value = response
            timing = Mock()
            self.assertEqual(obj.read(5, 3, block=2, timing=timing), b"abc")
            self.assertEqual(timing.call_args.args[2], 1)
            self.assertEqual(local.session.get.return_value.__exit__.call_count, 2)
            self.assertEqual(obj.read(5, 3, block=0), b"abc")
            self.assertEqual(response.iter_content.call_count, 2)


if __name__ == "__main__":
    unittest.main()


class Locality(ConfiguredProbe):
    def test_require_pins_before_network(self):
        for bucket, pins in (("", ("1", "2")), ("gs://test-bucket", ("1", "2")),
                             ("test-bucket", ("0", "2")), ("test-bucket", ("1", ""))):
            with patch.multiple(stream, BUCKET=bucket, GENERATIONS=pins), \
                    patch.object(stream.requests, "get") as get, self.assertRaises(ValueError):
                stream.open_pair()
            get.assert_not_called()

    def test_reject_different_native_generations(self):
        with patch.object(stream, "require_iowa"), patch.object(stream, "token"), \
                patch.object(stream, "Object") as obj:
            obj.return_value.generation = "222"
            with self.assertRaisesRegex(ValueError, "generation"):
                stream.open_pair()
            obj.return_value.read.assert_not_called()

    @patch.object(stream.requests, "get")
    def test_only_iowa_before_model_reads(self, get):
        get.return_value.headers = {"Metadata-Flavor": "Google"}
        get.return_value.text = "projects/123/zones/us-central1-f"
        stream.require_iowa()
        with patch.object(stream, "token") as auth:
            for zone in ("us-east1-b", "us-central10-b", "europe-west4-a", ""):
                get.return_value.text = f"projects/123/zones/{zone}"
                with self.assertRaisesRegex(RuntimeError, "Iowa"):
                    stream.open_pair()
            auth.assert_not_called()

    def test_no_payload_on_wrong_storage_class(self):
        for value in (None, "NEARLINE", "COLDLINE", "ARCHIVE"):
            with patch.object(stream.requests, "get") as get:
                get.return_value.json.return_value = dict(size="10", generation="55", storageClass=value)
                with self.assertRaisesRegex(ValueError, "Standard"):
                    stream.Object(1, "fake")
                self.assertEqual(get.call_count, 1)


class Meter(ConfiguredProbe):
    def test_shared_optional_ceiling_under_contention(self):
        meter = stream.ReadMeter(101)
        def charge(i):
            try:
                meter.record(meter.OPTIONAL[i % 3])
                return 1
            except stream.BudgetExhausted:
                return 0
        with stream.cf.ThreadPoolExecutor(32) as pool:
            self.assertEqual(sum(pool.map(charge, range(1000))), 101)
        meter.record("foreground", 4, 3)
        snapshot = meter.snapshot()
        self.assertEqual(snapshot["optional"], 101)
        self.assertEqual(snapshot["attempts"]["foreground"], 4)
        self.assertEqual(snapshot["retries"]["foreground"], 3)
        self.assertEqual(meter.remaining(), 0)
        self.assertEqual(stream.ReadMeter().remaining(), 20_000)
        for limit in (-1, 20001):
            with self.assertRaises(ValueError):
                stream.ReadMeter(limit)

    def test_raw_native_and_forked_counts(self):
        meter = stream.ReadMeter(0, shared=True)
        with patch.object(stream.requests, "get") as get, patch.object(stream, "LOCAL") as local, \
                patch.object(stream.time, "sleep"):
            get.return_value.json.return_value = dict(size=65536, generation="1", storageClass="STANDARD")
            obj = stream.Object(1, "fake", meter=meter)
            response = Mock(status_code=206, headers={"Content-Range": "bytes 0-65535/65536"})
            response.iter_content.side_effect = [stream.requests.ConnectionError(), iter([bytes(65536)])]
            local.session.get.return_value.__enter__.return_value = response
            obj.header = obj.read(0, 65536)
            obj.read(0, 65536)
        proc = stream.mp.get_context("fork").Process(target=meter.record, args=("bulk", 4, 1))
        proc.start()
        proc.join(5)
        self.assertEqual(proc.exitcode, 0)
        self.assertEqual(meter.snapshot()["attempts"]["metadata"], 3)
        self.assertEqual(meter.snapshot()["retries"]["metadata"], 1)
        self.assertEqual(meter.snapshot()["attempts"]["bulk"], 4)

    def test_retry_spends_allowance_before_the_network(self):
        meter = stream.ReadMeter(2)
        creds = stream.downloads.Credentials(lambda: "new", "test")
        obj = stream.downloads.Source.gcs("test", "rows", 123, 80, creds)
        dl = stream.downloads.Client(obj, "python", before_attempt=meter.counter("cache"))
        with patch.object(dl, "_get", return_value=(503, 0)) as get, patch.object(stream.time, "sleep"):
            with self.assertRaises(stream.BudgetExhausted):
                dl.read(0, 10)
            self.assertEqual(get.call_count, 2)
        self.assertEqual(meter.snapshot()["retries"]["cache"], 1)
        self.assertEqual(meter.remaining(), 0)
