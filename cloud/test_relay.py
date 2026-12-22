"""Check resumable upload recovery and precommit verification without cloud credentials."""
import hashlib
import os
from unittest import TestCase
from unittest.mock import Mock, patch

import requests

from cloud import relay


class RelayTest(TestCase):
    def test_partial_upload(self):
        session = Mock()
        session.put.side_effect = [
            requests.Timeout(), Mock(status_code=308, headers={"Range": "bytes=0-5"}),
            Mock(status_code=201, json=lambda: {"size": "8"})]
        with patch.object(relay.time, "sleep"):
            relay.put(session, "session", b"abcd", 4, 8)
        self.assertEqual(session.put.call_args_list[1].kwargs["headers"]["Content-Range"], "bytes */8")
        self.assertEqual(session.put.call_args_list[2].kwargs["data"], b"cd")

    @patch.dict(os.environ, BUCKET="test-bucket")
    def test_bad_digest_never_commits_last_chunk(self):
        payload = b"small private test fixture"
        with patch.object(relay, "STEP", 8), patch.dict(relay.PARTS, {"02": (len(payload), "bad")}), \
                patch.object(relay, "fetch", side_effect=lambda url, a, b, size, auth: payload[a:b]), \
                patch.object(relay.requests, "get"), patch.object(relay.requests, "Session") as sessions, \
                patch.object(relay, "put") as put:
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                relay.relay("02")
            self.assertEqual(put.call_count, 3)
            self.assertTrue(sessions.return_value.post.call_args.args[0].endswith("/b/test-bucket/o"))
            relay.PARTS["02"] = (len(payload), hashlib.sha256(payload).hexdigest())
            put.reset_mock()
            relay.relay("02")
            self.assertEqual(b"".join(call.args[2] for call in put.call_args_list), payload)
