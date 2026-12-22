"""Fresh FMX1 controller checks including clock separation and native replay."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cold
import fmx_trial


@patch.dict("os.environ", PROJECT="test-project", BUCKET="test-bucket", READER_SA="reader@example.invalid",
            OWNER_LABEL="trial-owner", DS41_GENERATION_01="101", DS41_GENERATION_02="202",
            DS41_FMX_INDEX="gs://test-bucket/row/index.json#303", DS41_LEGACY_INDEX="gs://test-bucket/v/index.json#404",
            DS41_ENGRAM_GENERATION="")
class Trial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.trace = cold.Trace(Path(tmp.name) / "cold")
        self.args = SimpleNamespace(zone="us-central1-c", existing=None, startup_script=None,
                                    image="dev-fmx", fmx_index="gs://test/v/index.json#999",
                                    verify_fmx=True, no_swap=False)

    def test_skip_busy_slot(self):
        with patch.object(fmx_trial.subprocess, "check_output") as run:
            vm = dict(machineType="zones/other/machineTypes/g4-standard-48", status="PROVISIONING", name="sibling")
            run.return_value = json.dumps([vm])
            with self.assertRaisesRegex(RuntimeError, "already in use"):
                fmx_trial.check_slot("test")
            self.assertEqual(run.call_args.args[0][:4], ["gcloud", "compute", "instances", "list"])
            run.return_value = json.dumps([dict(vm, machineType="c4n-standard-192")])
            fmx_trial.check_slot("test")

    def test_launch_and_cleanup(self):
        vm = cold.VM(self.args, self.trace)
        args = cold.launch(self.args, vm.name, vm.nonce)
        labels = dict(item.split("=") for item in next(x for x in args if x.startswith("--labels="))[9:].split(","))
        self.assertEqual(labels["owner"], "trial-owner")
        self.assertIn("ds41-fmx-index=" + vm.fmx, " ".join(args))
        self.assertIn("ds41-fmx-swap=1", " ".join(args))
        boot = dict(boot=True, autoDelete=True, source="zone/disks/" + vm.name)
        state = dict(name=vm.name, id="123", labels=labels, zone="zones/" + vm.zone,
                     disks=[boot, dict(type="SCRATCH")])
        vm.identity = "123"
        with patch.object(vm, "command", return_value=json.dumps(state)) as cmd:
            vm.cleanup()
            self.assertEqual(cmd.call_count, 2)
        for changes in (dict(labels=dict(labels, owner="other")), dict(zone="zones/other"), dict(name="different"), dict(disks=[dict(boot, source="other")]),
                        dict(disks=state["disks"] + [dict(type="PERSISTENT")])):
            with patch.object(vm, "command", return_value=json.dumps(dict(state, **changes))) as cmd, \
                    self.assertRaises(RuntimeError):
                vm.cleanup()
            self.assertEqual(cmd.call_count, 1)

    def test_native_mismatch(self):
        ref = dict(answer="42", finish="stop", probabilities=[dict(top_logprobs=[1]*5)])
        self.assertEqual(fmx_trial.compare(ref, ref), 1)
        for change in (dict(answer="43"), dict(finish="length"), dict(probabilities=[dict(top_logprobs=[2]*5)])):
            with self.assertRaisesRegex(ValueError, "parity mismatch"):
                fmx_trial.compare(ref, dict(ref, **change))
        with self.assertRaisesRegex(ValueError, "missing"):
            fmx_trial.compare(dict(ref, probabilities=[]), dict(ref, probabilities=[]))

    def test_row_profile_and_pooled_rate(self):
        vm = cold.VM(cold.parse_args(["--serve"]), self.trace)
        planned = dict(event="expert_plan", generation=int(vm.fmx.split("#")[1]),
                       stride=16406528, cold_bytes=70574824704, host_padding=321820928)
        server = dict(event="server_start", spec=8, FASTMX_KERNEL="3", FASTMX_WINDOW="8",
                      FASTMX_CHUNK="1024", FASTMX_STAGE="4", FASTMX_TILE="16")
        stream = dict(event="expert_stream_ready", registered_bytes=76540491264)
        draft = dict(event="draft_ready", uptime_s=15, bytes=7959266880,
                     sha256="03a636bcf6e3f46a44e8aa74036bea8dd9b727f4b2ad815bd319e79413c849fc")
        rows = [planned, server, stream, dict(event="metadata_dense_ready", uptime_s=16), draft]
        cases = [("a", "fixture", 100), ("b", "fixture", 100)]
        replies = dict(a=dict(timings=dict(predicted_n=100, predicted_ms=500, draft_n=80, draft_n_accepted=60)),
                       b=dict(timings=dict(predicted_n=100, predicted_ms=1500, draft_n=60, draft_n_accepted=30)))
        self.assertEqual(fmx_trial.check_row(vm, rows, cases, replies),
                         dict(spec=8, tokens=200, decode_ms=2000, tokens_s=100, drafts=140, accepted=90))
        for obj, change in [(draft, dict(sha256="wrong")), (draft, dict(uptime_s=17)),
                            (stream, dict(registered_bytes=73784194560)), (server, dict(spec=0))]:
            with patch.dict(obj, change), self.assertRaises(ValueError):
                fmx_trial.check_row(vm, rows, cases, replies)
        for row in replies.values():
            del row["timings"]["draft_n"], row["timings"]["draft_n_accepted"]
        with self.assertRaisesRegex(ValueError, "draft counters"):
            fmx_trial.check_row(vm, rows, cases, replies)
        vm.plain = True
        server.update(spec=0, FASTMX_WINDOW="1")
        server.pop("FASTMX_TILE")
        stream.update(registered_bytes=73784194560)
        self.assertEqual(fmx_trial.check_row(vm, rows[:-1], cases, replies)["spec"], 0)

    def test_follow(self):
        vm = cold.VM(self.args, self.trace)
        self.trace.marks.update(create_requested=0.15, create_returned=21.5)
        guest = [dict(event=name, uptime_s=t, disk_bytes=0) for name, t in [
            ("fmx_start", 10), ("expert_plan", 11), ("server_start", 12), ("expert_stream_ready", 32),
            ("loaded", 33), ("engram_ready", 165), ("memory", 166)]]
        guest.extend([dict(event="engram_direct", uptime_s=167, local=42, remote=77),
                      dict(event="resident_stopped", uptime_s=170), dict(event="loaded", uptime_s=193, oracle=True)])
        (self.trace.path / "watch.log").write_text("DS41_CONNECTED\n" + "".join(json.dumps(x)+"\n" for x in guest))
        probs = [dict(top_logprobs=[1]*5)]
        result = dict(answer="42", probabilities=probs, finish_reason="stop")
        answers = ["42", ", ".join(map(str, range(1, 13))), "items[::-1]", "Red"]
        replies = [dict(answer=s, probabilities=probs, finish="stop", rows=1,
                        first_content_s=1., p95_chunk_ms=10, times=[1., 1.01])
                   for s in answers[1:] + answers]
        vm.command = Mock()
        with patch("quant.fast.run.answer", side_effect=replies):
            fmx_trial.follow(vm, 123, result, time.monotonic()+2)
        self.assertEqual(result["native_parity"], dict(arithmetic=1, count=1, slice=1, vision=1))
        self.assertAlmostEqual(result["provisioning_s"], 21.35)
        self.assertEqual(result["guest_load_s"], 23)
        self.assertEqual(result["engram_direct_s"], 157)
        self.assertEqual(vm.command.call_count, 1)

    def test_early_then_warm_and_exact_replay_order(self):
        from quant.fast.run import SHORT
        args = cold.parse_args(["--prompt", SHORT[0][1], "--output", "results", "--verify-engram"])
        vm = cold.VM(args, self.trace)
        self.assertTrue(vm.verify and vm.row and vm.early)
        self.trace.marks.update(create_requested=0, create_returned=10)
        guest = [dict(event=name, uptime_s=t, disk_bytes=0, unix_ms=10**14) for name, t in [
            ("fmx_start", 10), ("expert_plan", 11), ("server_start", 12), ("expert_stream_ready", 32),
            ("loaded", 33), ("engram_ready", 165), ("memory", 166)]]
        guest.extend([dict(event="engram_direct", uptime_s=167, local=42, remote=77),
                      dict(event="resident_stopped", uptime_s=170), dict(event="loaded", uptime_s=193, oracle=True)])
        (self.trace.path / "watch.log").write_text("".join(json.dumps(x)+"\n" for x in guest))
        probs = [dict(top_logprobs=[1]*5)]
        result = dict(answer="42", probabilities=probs, finish_reason="stop")
        mixed = ["code", "prose", "reason", "structured"]
        answers = ["42", ", ".join(map(str, range(1, 13))), *mixed, "items[::-1]", *mixed, "Red"]
        replies = [dict(answer=s, probabilities=probs, finish="stop", rows=1,
                        first_content_s=1., p95_chunk_ms=10, times=[1., 1.01])
                   for s in answers[1:] + answers]
        vm.command = Mock()
        with patch("quant.fast.run.answer", side_effect=replies), \
                patch.object(fmx_trial, "check_row", side_effect=[dict(tokens_s=21), dict(tokens_s=98)]):
            fmx_trial.follow(vm, 123, result, time.monotonic()+2)
        self.assertEqual(result["early_decode"]["tokens_s"], 21)
        self.assertEqual(result["decode"]["tokens_s"], 98)
        self.assertEqual(list(result["native_parity"]), ["arithmetic", "count", *["early-"+k for k in mixed],
                                                         "slice", *mixed, "vision"])
        for flags in (["--plain"], ["--image", cold.LEGACY]):
            with self.assertRaises(SystemExit):
                cold.parse_args(["--prompt", SHORT[0][1], "--output", "results", "--verify-engram", *flags])
