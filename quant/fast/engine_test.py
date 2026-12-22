"""Offline Basalt FMX1 planner, profiler and loopback client tests."""

import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from types import SimpleNamespace

import longctx
import longctx_report
import run


def event(**kw):
    return b"data: " + json.dumps(kw).encode() + b"\n"


def part(text, n=1):
    probs = [{"token": str(i), "top_logprobs": [1, 2, 3, 4, 5]} for i in range(n)]
    return event(choices=[{"delta": {"content": text}, "logprobs": {"content": probs}}])


class Planner(unittest.TestCase):
    def test_reuse_verified_boot_draft_before_legacy_marker(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(longctx, "mark") as mark:
            pack = Path(tmp) / "01.basalt"
            second = SimpleNamespace(size=70000)
            parts = [None, second]
            section = (second, 65536, 1024, "verified")
            (pack.parent / "dspark.ready").write_text("verified")
            longctx.stage_draft(parts, [pack, None], section)
            mark.assert_called_once_with("draft_reused", bytes=1024, sha256="verified")
            Path(str(pack) + ".dspark.ready").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                longctx.stage_draft(parts, [pack, None], section)

    def test_stage_accounting_and_long_chunks(self):
        src = Path(__file__).resolve().parents[2] / "basalt"
        # Compile the actual policy in both modes. A check of plan_chunk
        # alone misses the post-allocation check in make_prefill_fit.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"test.cpp").write_text('''#include "models/deepseek41/prefill_plan.hpp"
#include <cassert>
using namespace basalt::models::deepseek41::prefillp;
constexpr size_t blob = 18800640;
int slots;
uint8_t* basalt::fmx::prefill_stage(int, size_t bytes) {
    static uint8_t marker;
    return slots * blob >= 2 * bytes ? &marker : nullptr;
}
int main() {
    Dims d;
    if (!basalt::fmx::enabled()) {
        assert(decode_rows(8) == 8);
        assert(kStageExperts == 32 && kShortChunk == 1024 && kStepPrompt == 12);
        d.expert_blob_bytes = blob;
        assert(ahead_bytes(d) == kAheadSlots * blob * kStageExperts);
        return 0;
    }
    assert(decode_rows(8) == std::min(8, std::atoi(std::getenv("FASTMX_WINDOW"))));
    assert(decode_rows(1) == 1 && decode_rows(6) == 6);
    assert(kStageExperts == 4 && kShortChunk == 256 && ahead_bytes(d) == 0);
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 384; d.n_ff_exp = 2304;
    d.expert_blob_bytes = blob;
    constexpr int n = 20480;
    for (int cap : {1024, 2048, 4096, 8192}) {
        slots = 0;
        const auto unshared = workspace_bytes(d, cap);
        for (int tile : {0, 6, 8, 16, 36}) {
            slots = tile;
            const auto shared = tile >= 8 ? 8 * blob : 0;
            const auto budget = unshared - shared + kMargin;
            assert(plan_chunk(d, budget, kMargin, n, cap).chunk == cap);
            assert(plan_chunk(d, budget - 1, kMargin, n, cap).chunk == cap / 2);
            assert(chunk_bytes(d, cap, n) == workspace_bytes(d, cap));
            assert(stage_rows(d.n_used, cap) >= cap);
        }
    }
#ifdef BASALT_FMX1
    assert(stage_count(1024) == 2 && stage_count(8192) == 4 && kFmxChunk == 8192);
#endif
}
''')
            for enabled in (False, True):
                flags = ["-DBASALT_FMX1=1"] if enabled else []
                subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", *flags, "-I", src/"include",
                                "-I", src/"src", "test.cpp", "-o", "test"], cwd=root, check=True)
                for directory in ("", "archive"):
                    for window in (6, 8, 16):
                        env = dict(os.environ, FASTMX_DIR=directory, FASTMX_STAGE="4", FASTMX_CHUNK="256",
                                   FASTMX_WINDOW=str(window))
                        subprocess.run([root/"test"], env=env, check=True)


class Analysis(unittest.TestCase):
    def test_sanitized_tables_and_intervening_vision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trial"
            work = path/"workload"
            work.mkdir(parents=True)
            (path/"memory.csv").write_text("time,free_vram,available,rss,hwm\n0,1,1,120,125\n"
                                           "3,72,211,88,103\n4,67,218,87,104\n6,4,1,141,151\n")
            def boundary(name, t, n):
                return dict(event="boundary", time=t, name=name, **dict.fromkeys(longctx_report.COUNTERS, n))
            log = [dict(event="launch", sha256="test", argv=["--spec", "6"], fastmx={}),
                   dict(event="direct_warm", time=1, disk_bytes=0), boundary("warm", 2, 1),
                   boundary("resume.read", 3, 10), boundary("vision", 4, 17), boundary("resume.return", 5, 23),
                   dict(event="complete", disk_bytes=0)]
            path.with_suffix(".log").write_text("".join(json.dumps(r)+"\n" for r in log))
            result = dict(plan_sha256="plan", order="switched", elapsed_s=1.5, expected=["resume.read", "resume.return"])
            result["calls"] = [dict(name=k, generated=2, decode_ms=40, prefill_ms=100, issues=[], reply="private")
                               for k in result["expected"]]
            (work/"result.json").write_text(json.dumps(result))
            log_path = path/"engine.log"
            log_path.write_text("fastmx ready mode=resident scratch_bytes=0\n"
                                "fastmx prompt loan bytes=500\nfastmx prompt loan bytes=250\n"
                                "fastmx compact DMA experts=9 bytes=444\nfastmx balance experts=3 rows=6 bytes=135\n")
            longctx_report.write_metrics([path], Path(tmp))
            def rows(stem):
                body = (Path(tmp)/f"longctx_{stem}.csv").read_text()
                self.assertNotIn("private", body)
                return list(csv.DictReader(body.splitlines()))
            run_row, = rows("runs")
            self.assertEqual((run_row["serving_bytes_free_vram"], run_row["serving_bytes_hwm"]), ("67", "104"))
            self.assertEqual((run_row["transfers_eviction_bytes"], run_row["vision_transfers_eviction_bytes"]), ("22", "7"))
            self.assertEqual((run_row["process_decode_scratch_bytes"], run_row["process_peak_loan_bytes"],
                              run_row["process_compact_bytes"], run_row["process_spill_rows"]), ("0", "500", "444", "6"))
            self.assertEqual([r["eviction_bytes"] for r in rows("calls")], ["9", "6"])
            log_path.write_text("fastmx native control only: temporary_file_bytes=45065134080\n")
            with self.assertRaisesRegex(ValueError, "non-native scratch"):
                longctx_report.summarize(path)
            with self.assertRaisesRegex(ValueError, "counter reset"):
                longctx_report.transfers(log[4], log[3])

    def test_paired_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            layout = SimpleNamespace(row_aligned=True, cold_bytes=60, host_padding=4, stride=16,
                                     placement=bytes([0, 0, 1, 1, 1, 3]))
            engine = home / "engine.log"
            engine.write_text("fastmx placement compact=2 displaced=1 stride=18 gpu_extra=20\n"
                              "fastmx compact registered_bytes=54 cold_bytes=80\n"
                              "fastmx compact hits=15 exchanges=3 busy=1\n"
                              "fastmx predicted issued=19 hits=9 wasted=300\n"
                              "reused 8192 distant system tokens\nreused 4096 distant system tokens\n")
            longctx.check_registration(home, layout, 80)
            stats = longctx_report.engine_counters(home)
            self.assertEqual((stats["compact_evicted_bytes"], stats["shared_prefix_tokens"],
                              stats["prediction_hits"]), (54, 12288, 9))
            for wrong in [0, 64, 81, 96]:
                with self.assertRaisesRegex(ValueError, "unpinned"):
                    longctx.check_registration(home, layout, wrong)
            engine.write_text("fastmx placement compact=2 displaced=1 stride=18 gpu_extra=20\n"
                              "fastmx compact registered_bytes=0 cold_bytes=80\n")
            with self.assertRaisesRegex(ValueError, "invalid compact"):
                longctx.check_registration(home, layout, 80)
            layout.row_aligned = False
            longctx.check_registration(home, layout, 64)
            with self.assertRaisesRegex(ValueError, "unpinned"):
                longctx.check_registration(home, layout, 80)

    def test_profile_verification_widths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "layers.csv"
            with path.open("w") as f:
                print("seq,phase,pos,rows,layer,op,start_us,end_us,host_us,bytes", file=f)
                for seq, width in enumerate([1, 2, 3, 5, 6, 8], 1):
                    for layer in range(-1, 40):
                        for op in (["head"] if layer == -1 else ["layer", "dense"]):
                            print(f"{seq},d,70,{width},{layer},{op},0,12,8,0", file=f)
            self.assertEqual({k[0] for k in longctx_report.layers(path, 8)},
                             {"verify2", "verify3", "verify5", "verify6", "verify8"})
            self.assertEqual({k[0] for k in longctx_report.layers(path, 0)}, {"plain"})

    def test_exposed_waits(self):
        ops = dict(stage_wait=[(3, 10), (12, 14)], restore=[(1, 5)], patch=[(5, 6)],
                   cold_wait=[(7, 9)], cold=[(2, 9)], expanded_h2d=[(9, 15)])
        self.assertEqual(longctx_report.split_waits(ops), dict(restore=2, patch=1, cold_wait=2, expanded_h2d=3))

    def test_edit_log_cross_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"draft.log"
            p.write_text("R temp=0 S=6\nW 1 0 0\nW 6 4 1\nK 20 5 6\n")
            rows = [{"name": "edit.write"}]
            calls = {"edit.write": dict(drafts=5, accepted=4)}
            result = longctx_report.edit_windows(p, rows, calls)["edit.write"]
            self.assertEqual((result["windows"], result["selected"], result["suffix_accepted"]), (2, 1, 4))
            p.write_text("R temp=0 S=8\nW 8 6 1\n")
            calls["edit.write"] = dict(drafts=7, accepted=6)
            result = longctx_report.edit_windows(p, rows, calls)["edit.write"]
            self.assertEqual(result["suffix_accepted"], 6)
            calls["edit.write"]["accepted"] = 5
            with self.assertRaises(ValueError):
                longctx_report.edit_windows(p, rows, calls)


class Client(unittest.TestCase):
    def setUp(self):
        self.lines = [
            b": ping",
            event(choices=[{"delta": {"role": "assistant", "content": ""}}]),
            part("one", 1), part(" two", 2),
            event(choices=[{"delta": {}, "finish_reason": "length"}], timings={"predicted_n": 3}),
            event(choices=[], usage={"completion_tokens": 3}),
            b"data: [DONE]\n",
        ]

    def test_visible_delivery(self):
        with patch.object(run.time, "monotonic", side_effect=[11, 12, 12.25, 13, 14, 15]):
            result = run.collect(self.lines, 10, True)
        self.assertEqual(result["answer"], "one two")
        self.assertEqual(result["token_times"], [2, 2.25, 2.25])
        self.assertEqual(result["p95_token_delivery_ms"], 250)
        self.assertEqual(result["p95_chunk_ms"], 250)
        self.assertEqual(result["first_content_s"], 2)
        self.assertEqual(result["finish"], "length")
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["seconds"], 5)

    def test_reject_incomplete_reply(self):
        for lines in (self.lines[:-1], self.lines[:-2] + self.lines[-1:],
                      [event(error="engine gone")], [part("lost", 0)] + self.lines[4:]):
            with self.assertRaises(RuntimeError):
                run.collect(lines, 0, True)

    def test_malformed_top_five(self):
        self.lines[2] = event(choices=[{"delta": {"content": "one"}, "logprobs": {"content": [{}]}}])
        with self.assertRaisesRegex(RuntimeError, "top-five"):
            run.collect(self.lines, 0, True)

    def test_short_answer_without_scores(self):
        out = run.collect([part("42", 0)] + self.lines[4:], 0, False)
        self.assertEqual(out["rows"], 0)
        self.assertIsNone(out["p95_token_delivery_ms"])
        self.assertIsNone(out["p95_chunk_ms"])

    def test_programming_input(self):
        for size in (512, 1024, 2048):
            text = run.sized_prompt(len, size)
            self.assertTrue(text.endswith("\n"))
            self.assertTrue(size - 26 < len(text) <= size)
            for i, line in enumerate(text.splitlines()[2:]):
                fields = line.split(",")
                self.assertEqual(len(fields), 4)
                self.assertEqual(int(fields[0]), 1 + i)


if __name__ == "__main__":
    unittest.main()
