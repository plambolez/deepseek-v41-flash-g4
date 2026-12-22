"""Guest trial lifecycle with a fake service and no cloud or CUDA dependencies."""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import resident


class GuestTrial(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        stack.enter_context(patch.dict(resident.os.environ))
        stack.enter_context(patch.object(resident.os, "getuid", return_value=123))
        stack.enter_context(patch.object(resident, "received", return_value=1024))
        stack.enter_context(patch.object(resident, "available_kib", return_value=1024))
        stack.enter_context(patch.object(Path, "is_mount", return_value=True))
        stack.enter_context(patch.object(Path, "exists", return_value=False))
        stack.enter_context(patch.object(resident.tempfile, "mkdtemp", return_value=str(self.work)))
        self.start = stack.enter_context(patch.object(resident.subprocess, "Popen"))
        self.kill = stack.enter_context(patch.object(resident.os, "killpg"))
        self.start.return_value.poll.return_value = None
        self.start.return_value.pid = 876
        conn = stack.enter_context(patch.object(resident.http.client, "HTTPConnection"))
        self.reply = conn.return_value.getresponse.return_value
        self.reply.status = 200
        self.reply.read.return_value = b'{"loaded":true}'
        self.consume = stack.enter_context(patch.object(resident, "consume"))
        self.consume.return_value = {"answer": "42", "usage": {"prompt_tokens_details": {"cached_tokens": 0}}}

    def test_isolated_service(self):
        resident.main()
        self.assertTrue(self.start.call_args.kwargs["start_new_session"])
        self.kill.assert_called_once_with(876, signal.SIGTERM)
        self.assertEqual(json.loads((self.work / "client/result.json").read_text())["answer"], "42")

    def test_failure_stops_group(self):
        self.consume.return_value["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        with self.assertRaisesRegex(RuntimeError, "prefix reuse"):
            resident.main()
        self.kill.assert_called_once_with(876, signal.SIGTERM)

    def test_existing_models_refused(self):
        with patch.object(Path, "exists", return_value=True), self.assertRaisesRegex(RuntimeError, "unused scratch"):
            resident.main()
        self.start.assert_not_called()
