"""No credential, storage, or compute access."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cold
import storage


class Preflight(unittest.TestCase):
    def setUp(self):
        self.bucket = dict(location="US-CENTRAL1", storageClass="STANDARD")
        self.objects = {storage.NATIVE + i + ".basalt": {"1": "STANDARD"} for i in ("01", "02")}
        self.shards = {f"x/{tier}/{n:02}": {"4": "STANDARD"} for n in range(40) for tier in ("cpu", "gpu")}
        self.shards["x/index.json"] = {"7": "STANDARD"}
        self.index = "gs://test-bucket/x/index.json#7"

    def preflight(self, index, **kwargs):
        return storage.preflight(index, bucket="test-bucket", generations=("1", "1"), **kwargs)

    def test_location_class_and_namespace_before_listing(self):
        for bad in (dict(location="US"), dict(location="EUROPE-WEST4"), dict(storageClass="NEARLINE"),
                    dict(hierarchicalNamespace={"enabled": True}), dict(autoclass={"enabled": True})):
            with self.subTest(bad=bad), patch.object(storage.http.client, "HTTPSConnection") as conn:
                conn.return_value.getresponse.return_value = self.response(dict(self.bucket, **bad))
                with self.assertRaises(ValueError):
                    storage.inventory("bucket", "test", ["cpu/"])
                self.assertEqual(conn.return_value.request.call_count, 1)

    @staticmethod
    def response(data, status=200):
        response = io.BytesIO(json.dumps(data).encode())
        response.status = status
        return response

    def test_pages_and_unreadable_bucket(self):
        with patch.object(storage.http.client, "HTTPSConnection") as conn:
            item = dict(name="cpu/00", storageClass="STANDARD", generation="55")
            conn.return_value.getresponse.side_effect = [
                self.response(self.bucket), self.response(dict(nextPageToken="more")),
                self.response(dict(items=[item])), self.response({}, 403)]
            self.assertEqual(storage.inventory("bucket", "test", ["cpu/"]), ({"cpu/00": {"55": "STANDARD"}}, 2))
            self.assertIn("pageToken=more", conn.return_value.request.call_args.args[1])
            with self.assertRaisesRegex(RuntimeError, "403"):
                storage.inventory("bucket", "test", ["cpu/"])

    @patch("storage.subprocess.check_output", return_value="token")
    def test_validate_objects_and_pinned_generation(self, auth):
        objects = {**self.objects, **self.shards, "unrelated": {"1": "ARCHIVE"}}
        with patch.object(storage, "inventory", return_value=(objects, 2)) as ls:
            self.assertEqual(self.preflight(self.index), dict(bucket_gets=1, lists=2))
            ls.assert_called_once()
            with self.assertRaisesRegex(ValueError, "02.basalt"):
                storage.preflight(self.index, bucket="test-bucket", generations=("1", "2"))
            for name in (storage.NATIVE + "01.basalt", "x/gpu/07", "x/cpu/39", "x/index.json"):
                with self.subTest(name=name), patch.dict(objects, {name: {"4": "STANDARD", "5": "COLDLINE"}}):
                    with self.assertRaises(ValueError):
                        self.preflight(self.index)
            with self.assertRaises(ValueError):
                self.preflight(self.index[:-1] + "1")
            with patch.dict(objects, {"engram-1214/a/rows.bin": {"1": "NEARLINE"}}):
                self.preflight(None)
                with self.assertRaises(ValueError):
                    self.preflight(self.index, cache=True)

    @patch("storage.subprocess.check_output", return_value="token")
    def test_alternate_archive_bucket_checked(self, auth):
        def inventory(bucket, token, prefix):
            if bucket == "test-bucket":
                return self.objects, 1
            self.assertEqual((bucket, prefix), ("second", ["x/"]))
            return self.shards, 2

        with patch.object(storage, "inventory", side_effect=inventory):
            self.assertEqual(self.preflight("gs://second/x/index.json#7"), dict(bucket_gets=2, lists=3))


class Accounting(unittest.TestCase):
    checks = dict(bucket_gets=1, lists=1)

    def test_progress_snapshot_replay_and_partial_tail(self):
        first = dict(attempts=dict(engram=60), retries={}, optional=0, limit=20_000)
        last = dict(attempts=dict(engram=100, foreground=2, cache=8, prediction=1, replay=10),
                    retries=dict(engram=2, cache=1), optional=9, limit=20_000)
        rows = [dict(event="memory", gcs=first)]
        self.assertEqual(storage.estimate(rows, self.checks)["status"], "partial")
        rows += [dict(event="engram_ready", gcs=first), dict(event="expert_stream_ready", gcs=last)]
        with tempfile.TemporaryDirectory() as tmp:
            trace = cold.Trace(Path(tmp) / "trace")
            (trace.path / "watch.log").write_text("DS41_CONNECTED\n" + "".join(json.dumps(r)+"\n" for r in rows)
                                                  + '{"event":"half')
            row = storage.report(trace, self.checks, announce=False)
            self.assertEqual(row, json.loads((trace.path / "storage.json").read_text()))
            self.assertEqual(row["status"], "metered")
            self.assertEqual(row["gets"], 122)
            self.assertEqual(row["optional_gets"], 9)
            self.assertEqual(row["estimated_usd"], 0.0000538)
            self.assertEqual(row["startup_usd"], 0.0000498)
            self.assertEqual(row["replay_usd"], 0.000004)

    def test_old_images_never_report_zero_retries_as_measured(self):
        events = [dict(event="stage_ranges", requests=7), dict(event="expert_stream_ready"),
                  dict(event="engram_pages", remote=3), dict(event="engram_direct", remote=5)]
        cost = storage.estimate(events, self.checks)
        self.assertEqual(cost["status"], "legacy_partial")
        self.assertEqual(cost["gets"], 15373)
        self.assertIsNone(cost["retries"])
        self.assertIsNone(cost["optional_gets"])
        self.assertEqual(storage.estimate([], self.checks)["status"], "unavailable")
