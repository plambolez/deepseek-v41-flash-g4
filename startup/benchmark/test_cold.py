"""Offline cold-controller tests. No cloud account, SSH or GPU required."""
import argparse
import contextlib
import io
import json
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import abliterate
import cold
import curve


def event(delta=None, finish=None, **fields):
    choice = dict(index=0, delta=delta or {}, finish_reason=finish)
    return b"data: " + json.dumps(dict(choices=[choice], **fields)).encode() + b"\n"


USAGE = event(usage=dict(prompt_tokens=23, completion_tokens=7))
FINISH = event(finish="stop", timings=dict(prompt_ms=14.5, read_ms=13))
DONE = b"data: [DONE]\n"


ROW = "gs://test-bucket/row/index.json#303"
UNIFORM = "gs://test-bucket/uniform/index.json#404"
CLOUD = dict(PROJECT="test-project", BUCKET="test-bucket", READER_SA="reader@example.invalid",
             OWNER_LABEL="test-owner", DS41_GENERATION_01="101", DS41_GENERATION_02="202",
             DS41_FMX_INDEX=ROW, DS41_LEGACY_INDEX=UNIFORM, DS41_ENGRAM_GENERATION="505")


class ColdTest(unittest.TestCase):
    def test_delivery_rate_includes_stalls_and_excludes_handoff(self):
        samples = [4, 4, 6, 10, 12, 12.5, 13, 14, 14, 27.5, 28]
        data = curve.summary(samples, 12.5, 123)
        self.assertEqual(data["delivered"], 5)
        self.assertEqual(data["mean"], 5/12.5)
        self.assertEqual(data["warm"], 2/14)
        self.assertEqual([b["tokens_s"] for b in data["intervals"]], [0.3, 0.8])
        for bad in ([], [1, 2, 3], [13, 14, 29]):
            with self.assertRaises(ValueError):
                curve.summary(bad, 12.5, 123)

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(cold.os.environ, CLOUD))
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.checked = stack.enter_context(patch("storage.preflight", return_value=dict(bucket_gets=1, lists=1)))
        self.trace = cold.Trace(self.root / "trace")
        self.trace.mark("request_sent")

    def test_sse_ignores_control_and_does_not_store_reasoning(self):
        events = [b": keep-alive\n", event({"role": "assistant", "content": ""}),
                  event(prompt_progress={"processed": 3}), event({"content": None}),
                  event({"reasoning_content": "scratch"}), event({"content": " "}),
                  event({"content": "42"}), FINISH, USAGE, DONE]
        result = cold.consume(events, self.trace)
        log = (self.trace.path / "timeline.jsonl").read_text()
        self.assertNotIn("scratch", log + json.dumps(result))
        self.assertEqual(result["answer"], " 42")
        self.assertEqual(result["server_timings"]["prompt_ms"], 14.5)
        self.assertLess(log.index("prompt_progress"), log.index("first_text"))
        self.assertLess(log.index("first_text"), log.index("first_visible"))

    def test_no_false_success(self):
        answer = event({"content": "42"})
        for rows in ([answer, FINISH, USAGE], [answer, USAGE, DONE], [answer, FINISH, DONE],
                     [event({"reasoning_content": "private"}), FINISH, USAGE, DONE],
                     [event({"content": "  "}), FINISH, USAGE, DONE],
                     [answer, event(error={"message": "failure"}), DONE]):
            with self.subTest(rows=rows), self.assertRaises(RuntimeError):
                cold.consume(rows, self.trace)

    def test_cleanup_refuses_replaced_vm(self):
        vm = cold.VM(argparse.Namespace(zone="test", existing=None), self.trace)
        vm.identity = "123"
        for labels, identity in [({}, "123"), ({"purpose": "ds41-ttft", "ds41-run": vm.nonce}, "456")]:
            with patch.object(vm, "command", return_value=json.dumps(dict(id=identity, labels=labels))) as cmd:
                with self.assertRaises(RuntimeError):
                    vm.cleanup()
                self.assertEqual(cmd.call_count, 1)

    def test_capacity_fallback_keeps_identity_and_uses_the_successful_zone(self):
        vm = cold.VM(argparse.Namespace(zone=None, existing=None), self.trace)
        seen = []
        def fake(cmd, **kwargs):
            if cmd[3] == "list":
                self.assertIn("--filter=name=" + vm.name, cmd)
                return "[]"
            self.assertEqual(cmd[4], vm.name)
            seen.append(next(x.split("=")[1] for x in cmd if x.startswith("--zone=")))
            if len(seen) <= len(cold.IOWA_G4) + 1:
                print("code: ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS", file=kwargs["stderr"], flush=True)
                raise subprocess.CalledProcessError(1, cmd)
            return '[{"id":123,"status":"RUNNING"}]'
        with patch.object(subprocess, "check_output", side_effect=fake):
            vm.create(["instances", "create", vm.name])
        self.assertEqual(seen, [*cold.IOWA_G4, *cold.IOWA_G4[:2]])
        self.assertEqual(vm.identity, "123")
        self.assertFalse(vm.absent)
        events = [json.loads(row) for row in (self.trace.path / "timeline.jsonl").read_text().splitlines()]
        self.assertEqual([x["zone"] for x in events if x["event"] == "stockout"], seen[:-1])
        self.assertEqual(events[-1]["zone"], cold.IOWA_G4[1])
        self.assertIn("--zone=" + cold.IOWA_G4[1], vm.flags)

    def test_no_retry_on_ambiguous_result_or_explicit_zone(self):
        for zone, error, absent, calls in [
                (None, "QUOTA_EXCEEDED", True, 1), (None, "timed out", True, 1),
                (None, "ZONE_RESOURCE_POOL_EXHAUSTED", False, 1),
                ("us-central1-c", "ZONE_RESOURCE_POOL_EXHAUSTED", True, 1),
                (None, "ZONE_RESOURCE_POOL_EXHAUSTED", True, 2 * len(cold.IOWA_G4))]:
            with self.subTest(zone=zone, error=error, absent=absent):
                vm = cold.VM(argparse.Namespace(zone=zone, existing=None), self.trace)
                failed = subprocess.CalledProcessError(1, "gcloud", stderr=error)
                with patch.object(vm, "command", side_effect=failed) as command, \
                        patch.object(vm, "resources_absent", return_value=absent), \
                        self.assertRaises(subprocess.CalledProcessError):
                    vm.create(["instances", "create", vm.name])
                self.assertEqual(command.call_count, calls)
                self.assertEqual(vm.absent, absent and "EXHAUSTED" in error)

    def test_stockout_cannot_leave_a_disk_in_another_zone(self):
        vm = cold.VM(argparse.Namespace(zone=None, existing=None), self.trace)
        with patch.object(subprocess, "check_output", side_effect=["[]", '[{"name":"pending"}]']):
            self.assertFalse(vm.resources_absent())

    def test_preempted_vm_needs_confirmed_cleanup(self):
        vm = cold.VM(argparse.Namespace(zone="test", existing=None), self.trace)
        error = subprocess.CalledProcessError(1, ["gcloud"])
        with patch.object(vm, "command", side_effect=error), \
                patch.object(vm, "resources_absent", side_effect=[False, True]):
            with self.assertRaises(subprocess.CalledProcessError):
                vm.cleanup()
            vm.cleanup()
        self.assertIn("already_deleted", self.trace.marks)

    def test_incomplete_settings_fail_before_cloud_access(self):
        for key in ("PROJECT", "BUCKET", "READER_SA", "DS41_GENERATION_01", "DS41_GENERATION_02", "DS41_FMX_INDEX"):
            with self.subTest(key=key), patch.dict(cold.os.environ):
                del cold.os.environ[key]
                with self.assertRaises(SystemExit):
                    cold.parse_args(["--serve"])
        for setting in ({"BUCKET": "gs://test-bucket"}, {"OWNER_LABEL": "x,owner=y"},
                        {"DS41_GENERATION_02": "0"}, {"DS41_ENGRAM_GENERATION": "wrong"},
                        {"DS41_FMX_INDEX": "gs://test-bucket/row/index.json"}):
            with self.subTest(setting=setting), patch.dict(cold.os.environ, setting), self.assertRaises(SystemExit):
                cold.parse_args(["--serve"])
        with patch.dict(cold.os.environ, {"PROJECT": "test-project"}, clear=True):
            self.assertEqual(cold.parse_args(["--serve", "--existing", "vm"]).existing, "vm")
        self.checked.assert_not_called()

    def test_project_and_object_pins_reach_guest(self):
        args = cold.parse_args(["--serve"])
        cmd = cold.launch(args, "test", "nonce")
        self.assertIn("--image-project=test-project", cmd)
        self.assertIn("--service-account=reader@example.invalid", cmd)
        metadata = next(s for s in cmd if s.startswith("--metadata="))
        for field in ("ds41-project=test-project", "ds41-bucket=test-bucket", "ds41-native-01=101",
                      "ds41-native-02=202", "ds41-engram-generation=505"):
            self.assertIn(field, metadata.split(","))
        with patch.dict(cold.os.environ, DS41_ENGRAM_GENERATION=""):
            self.assertNotIn("ds41-engram-generation=", " ".join(cold.launch(args, "test", "nonce")))

    def test_launch_defaults_and_rollback(self):
        for flags, image, index in [
                ([], cold.PRODUCTION, ROW),
                (["--plain"], cold.PRODUCTION, ROW),
                (["--rollback"], cold.PREVIOUS, ROW),
                (["--rollback", "--plain"], cold.PREVIOUS, ROW),
                (["--image", cold.PREVIOUS], cold.PREVIOUS, ROW),
                (["--image", cold.LEGACY], cold.LEGACY, UNIFORM),
                (["--image", cold.V1], cold.V1, None),
                (["--image", "custom"], "custom", None),
                (["--existing", "borrowed"], None, None)]:
            for mode in (["--serve"], ["--prompt", "p", "--output", "results"]):
                args = cold.parse_args(mode + flags)
                self.assertEqual((args.image, args.fmx_index), (image, index))
                self.assertEqual(args.port, 8080 if args.serve else None)
                if index:
                    launch = cold.launch(args, "test", "nonce")
                    self.assertIn("--image=" + image, launch)
                    meta = next(f for f in launch if f.startswith("--metadata="))
                    self.assertIn("ds41-fmx-index=" + index, meta)
                    self.assertIn("ds41-fmx-verify=0", meta)
                    self.assertEqual("ds41-fmx-plain=1" in meta, args.plain)
        with patch.dict(cold.os.environ, DS41_LEGACY_INDEX=ROW), self.assertRaises(SystemExit):
            cold.parse_args(["--serve", "--image", cold.LEGACY])
        for conflict in (["--plain", "--image", cold.LEGACY], ["--rollback", "--existing", "other"],
                         ["--rollback", "--fmx-index", ROW], ["--port", "0"],
                         ["--image", cold.LEGACY, "--fmx-index", ROW],
                         ["--verify-fmx"], ["--prompt", "p"]):
            with self.assertRaises(SystemExit):
                cold.parse_args(["--serve", *conflict])

    def test_occupied_port_fails_before_provisioning(self):
        with socket.socket() as sock, patch("fmx_trial.check_slot"), patch.object(cold.VM, "create") as create:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            args = cold.parse_args(["--serve", "--port", str(sock.getsockname()[1]),
                                    "--output", str(self.root / "busy")])
            with self.assertRaises(OSError):
                cold.run(args)
            create.assert_not_called()

    def test_reject_expensive_launch_before_vm_create(self):
        for args in (["--zone", "us-east1-b"], ["--zone", "us-central1-a"],
                     ["--optional-gets", "20001"], ["--optional-gets", "-1"],
                     ["--rollback", "--optional-gets", "0"], ["--image", "example-dev-fmx-other"]):
            with self.assertRaises(SystemExit):
                cold.parse_args(["--serve", *args])
        args = cold.parse_args(["--serve", "--optional-gets", "0", "--output", str(self.root / "denied")])
        self.assertIn("ds41-optional-gets=0", " ".join(cold.launch(args, "test", "nonce")))
        self.checked.side_effect = ValueError("non-Standard")
        with patch("fmx_trial.check_slot"), patch.object(cold.VM, "create") as create, \
                patch.object(cold.VM, "cleanup") as cleanup, self.assertRaisesRegex(ValueError, "non-Standard"):
            cold.run(args)
        create.assert_not_called()
        cleanup.assert_not_called()

    def test_provisioning_failure_not_masked_by_missing_vm(self):
        args = argparse.Namespace(zone="us-central1-b", prompt_file=None, prompt="p", max_tokens=1, output=self.root/"fail",
                                  existing=None, image="baked", startup_script=None, model="ds41", reasoning="none", timeout=5)
        with patch.object(cold.VM, "create", side_effect=RuntimeError("capacity")), \
                patch.object(cold.VM, "cleanup", side_effect=RuntimeError("not found")):
            with self.assertRaisesRegex(RuntimeError, "capacity"):
                cold.run(args)
        self.assertIn("cleanup_unconfirmed", (args.output/"timeline.jsonl").read_text())

    def test_guest_error_interrupts_blocked_request(self):
        args = argparse.Namespace(zone="us-central1-b", prompt_file=None, prompt="p", max_tokens=1, output=self.root/"fail",
                                  existing="test", image="baked", startup_script=None, model="ds41", reasoning="none", timeout=5)

        def hang(vm, payload, deadline):
            vm.trace.mark("request_sent")
            (vm.trace.path/"watch.log").write_text('{"event":"serving_failed"}\n')
            time.sleep(3)
            self.fail("guest failure should interrupt the wait")

        cold.check_guest('{"event":')
        with patch.object(cold, "receive", hang), patch.object(cold.VM, "collect") as collect:
            with self.assertRaisesRegex(RuntimeError, "serving_failed"):
                cold.run(args)
            collect.assert_called_once_with(True)
        self.assertFalse((args.output/"result.json").exists())

    def test_controller(self):
        # gcloud stand-in runs a real loopback server and exercises the SSH command,
        # request, SSE parser, retries, evidence collection, and ownership checks.
        fake = self.root / "gcloud"
        fake.write_text('''#!/usr/bin/env python3
import http.server, json, os, sys, pathlib
root = pathlib.Path(__file__).parent
args = sys.argv[1:]
def find(prefix):
    return next(x[len(prefix):] for x in args if x.startswith(prefix))
with (root/"calls").open("a") as out:
    print(" ".join(args), file=out)
if args[:3] == ["compute", "instances", "create"]:
    label = dict(pair.split("=") for pair in find("--labels=").split(","))
    boot = dict(boot=True, autoDelete=True, source="zone/disks/" + args[3])
    rec = dict(id="123", status="RUNNING", labels=label, name=args[3],
               zone="zones/" + find("--zone="), disks=[boot, dict(type="SCRATCH")])
    (root/"instance").write_text(json.dumps(rec))
    if "ds41-autostart=abliterate" in find("--metadata="):
        (root/"edited").touch()
    print(json.dumps([rec]))
elif args[:3] == ["compute", "instances", "describe"]:
    print((root/"instance").read_text())
elif args[:3] == ["compute", "instances", "list"]:
    print("[]")
elif args[1] == "ssh" and "-L" in args:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            ready = (root/"ready").exists()
            if ready and (root/"edited").exists() and not (root/"announced").exists():
                print(json.dumps(dict(event="abliteration_ready")), flush=True)
                (root/"announced").touch()
            self.send_response(200 if (root/"listener").exists() else 503)
            self.end_headers()
            self.wfile.write(json.dumps({"loading": False, "loaded": ready}).encode())
            if (root/"listener").exists():
                (root/"ready").touch()
            (root/"listener").touch()
        def do_POST(self):
            (root/"posted").touch()
            assert (root/"ready").exists()
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert req["messages"][0]["content"] == "private test"
            if not (root/"retried").exists():
                (root/"retried").touch()
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.end_headers()
            for chunk in [{"choices":[{"delta":{"content":"42"}}]},
                          {"choices":[{"finish_reason":"stop"}],"timings":{"prompt_ms":20}},
                          {"choices":[],"usage":{"completion_tokens":1,"prompt_tokens":3}}]:
                self.wfile.write(("data: "+json.dumps(chunk)+chr(10)*2).encode())
            self.wfile.write(("data: [DONE]"+chr(10)*2).encode())
    port = int(args[args.index("-L")+1].split(":")[1])
    httpd = http.server.HTTPServer(("127.0.0.1",port),Handler)
    print("DS41_CONNECTED", flush=True)
    httpd.serve_forever()
''')
        fake.chmod(0o700)
        args = argparse.Namespace(zone="us-central1-b", prompt_file=None, prompt="private test", max_tokens=64,
                                  image="baked", startup_script=None, model="ds41", reasoning="none", timeout=20)
        for existing, edited in ((None, False), ("borrowed", False), (None, True)):
            args.abliterate = edited
            args.existing = existing
            args.output = self.root / ("edited-run" if edited else existing or "result")
            with patch.object(abliterate, "prepare", side_effect=Path.touch), \
                    patch.dict(cold.os.environ, PATH=str(self.root) + ":" + cold.os.environ["PATH"]):
                cold.run(args)
            result = json.loads((args.output / "result.json").read_text())
            marks = [json.loads(row) for row in (args.output/"timeline.jsonl").read_text().splitlines()]
            self.assertTrue(next(m["loaded"] for m in marks if m["event"] == "engine_available"))
            self.assertEqual(result["answer"], "42")
            self.assertEqual(result["cold_start"], existing is None)
            self.assertEqual("storage" in result, existing is None)
            self.assertEqual((args.output / "storage.json").exists(), existing is None)
            if edited:
                events = [m["event"] for m in marks]
                self.assertLess(events.index("abliteration_ready"), events.index("request_sent"))
                self.assertEqual(result["abliteration"], "piecrust-1214-r2")
            self.assertNotIn("private test", (args.output / "timeline.jsonl").read_text())
        commands = (self.root / "calls").read_text()
        self.assertEqual(commands.count("instances delete"), 2)
        self.assertNotIn("private test", commands)
        # A normal serving launch stops on Ctrl+C without submitting a
        # synthetic prompt or fetching any server conversation logs.
        (self.root/"posted").unlink()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = cold.parse_args(["--serve", "--port", str(port), "--output", str(self.root/"live"),
                                "--timeout", "15"])
        messages = []
        def stop_after_handoff(message, **kwargs):
            messages.append(message)
            if message.startswith("Ready at "):
                self.assertIn(f"127.0.0.1:{port}/v1", message)
                with (args.output/"watch.log").open("a") as log:
                    log.write('{"event":"engram_ready"}\n')
            elif message.startswith("Engram is local"):
                raise KeyboardInterrupt
        with patch.dict(cold.os.environ, PATH=str(self.root) + ":" + cold.os.environ["PATH"]), \
                patch("cold.print", side_effect=stop_after_handoff), patch.object(cold.VM, "collect") as collect:
            cold.run(args)
            collect.assert_not_called()
        self.assertTrue(any("while Engram downloads" in m for m in messages))
        self.assertFalse((self.root/"posted").exists())
        self.assertFalse((args.output/"result.json").exists())
        self.assertEqual(json.loads((args.output/"storage.json").read_text())["status"], "legacy_partial")
        self.assertEqual(self.checked.call_count, 3)
        self.assertEqual((self.root/"calls").read_text().count("instances delete"), 3)


if __name__ == "__main__":
    unittest.main()
