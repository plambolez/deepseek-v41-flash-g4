"""Exercise trace handling and the byte-constrained assignment without model files."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import plan
import reuse


class Planner(unittest.TestCase):
    def setUp(self):
        self.rank = plan.ranks()
        self.cols = np.argsort(self.rank, axis=1)
        self.selection = (self.rank < 131).astype(np.uint8)
        self.empty = np.empty((40, 0, 6), int)
        self.sizes = np.broadcast_to(np.array([1024, 512, 768]), (40, 384, 3))

    def test_explicit_cold(self):
        self.selection[self.rank >= 252] = 3
        sizes = np.concatenate((self.sizes, self.sizes[..., 1:2]), axis=2)
        cpu, gpu = plan.usage(self.selection, sizes)
        self.assertEqual(cpu, 40 * (121 * 1024 + 132 * 512))
        self.assertEqual(gpu, 40 * 131 * 512)

    def test_fit(self):
        initial = plan.usage(self.selection, self.sizes)
        plan.fit_host(self.selection, self.sizes, initial[0] - 7*256, self.rank, self.empty)
        self.assertEqual((self.selection == 2).sum(), 7)
        self.assertTrue((self.rank[self.selection == 2] == 383).all())
        with self.assertRaises(ValueError):
            plan.fit_host(self.selection, self.sizes, 0, self.rank, self.empty)

    def test_critical_path(self):
        cpu = np.arange(7) * .14
        gpu = np.arange(7) * .05
        train = self.cols[:, None, -6:]
        changed = plan.improve(self.rank, train, 131, cpu, gpu, 2, 0)
        self.assertTrue((changed.sum(axis=1) == 131).all())
        self.assertLess(plan.score(changed, train, cpu, gpu, .5),
                        plan.score(self.selection, train, cpu, gpu, .5))

    def test_trace_and_causal_swaps(self):
        with tempfile.TemporaryDirectory() as d:
            log, trace = Path(d)/"log", Path(d)/"trace"
            text = "".join(f"d,{l},1," + ",".join(map(str, self.cols[l, -6:])) + "\n"
                           for _ in range(5) for l in range(40))
            trace.write_text(text)
            msg = {"event": "response", "name": "x", "trace_bytes": len(text),
                   "timings": {"predicted_n": 5}}
            log.write_text(json.dumps(msg))
            self.assertEqual(plan.traces(log, trace)["x"].shape, (40, 5, 6))
            results = reuse.simulate(log, trace)["x"]
            self.assertEqual(results["static"], 5 * 40 * 6)
            self.assertEqual(results["evictions"], 40 * 6)
            self.assertEqual(results["adaptive"], 3 * 40 * 6)
            trace.write_text(text + text)
            with self.assertRaises(ValueError):
                plan.traces(log, trace)

    def test_layer_homes_and_build_plan(self):
        unif = plan.layer_homes(131)
        self.assertTrue((unif == 131).all())
        weights = np.linspace(0.85, 1.25, plan.LAYERS)
        alloc = plan.layer_homes(131, weights)
        self.assertEqual(int(alloc.sum()), 40 * 131)
        self.assertLess(alloc[0], alloc[-1])
        p = plan.build_plan(self.rank, alloc, cold=88)
        self.assertTrue(((p == 1).sum(axis=1) == alloc).all())
        self.assertTrue(((p == 3).sum(axis=1) == 88).all())
        self.assertTrue(((p == 0).sum(axis=1) == 384 - alloc - 88).all())
        with self.assertRaises(ValueError):
            plan.build_plan(self.rank, alloc, cold=384 - int(alloc.max()))

    def test_bounded_redistribution(self):
        for weights in ([10000] + [1]*39, [1]*39 + [0.0001]):
            h = plan.layer_homes(131, weights, lo=120, hi=150)
            self.assertEqual(h.sum(), 40*131)
            self.assertTrue(((120 <= h) & (h <= 150)).all())
        with self.assertRaises(ValueError):
            plan.layer_homes([131.5]*40)

    def test_cli_compatibility(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            catalog = root/"sizes.csv"
            catalog.write_text("".join(f"{l},{e},1024,512,768\n" for l, e in np.ndindex(self.rank.shape)))
            def invoke(name, *args):
                out = root/name
                result = subprocess.run([sys.executable, "-B", plan.__file__, catalog, out, *args],
                                        capture_output=True, text=True)
                return result, out
            for cold in (0, 132):
                r, out = invoke(str(cold), *(["--cold", str(cold)] if cold else []))
                self.assertEqual(r.returncode, 0, r.stderr)
                expected = self.selection.copy()
                expected[self.rank >= 384 - cold] = 3
                self.assertEqual(out.read_bytes(), expected.tobytes())
                self.assertNotIn("bus_balance", json.loads(r.stdout.splitlines()[-1]))
            r, out = invoke("bad", "--train", "x", "--cold", "132")
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(out.exists())
            self.assertIn("--cold", r.stderr)
            weights = ",".join(map(str, np.linspace(0.9, 1.1, 40)))
            r, out = invoke("weighted", "--layer-weights", weights, "--bus-balance", "--swap-stride", "0")
            self.assertEqual(r.returncode, 0, r.stderr)
            summary = json.loads(r.stdout.splitlines()[-1])["bus_balance"]
            h = plan.layer_homes(131, plan._parse_weights(weights))
            self.assertEqual(out.read_bytes(), plan.build_plan(self.rank, h, summary["cold"]).tobytes())

    def test_alignment_and_staging(self):
        p = plan.build_plan(self.rank, 131, cold=132)
        sizes = plan._sizes4(self.sizes).astype(np.uint64)
        sizes[0, self.cols[0, -1], 3] = 2048
        sizes[0, self.cols[0, 131], 0] += 256
        mem = plan.memory_budget(p, sizes, swap_stride=1024)
        self.assertEqual(mem["alignment_bytes"], 4096 - 256)
        self.assertEqual(mem["swap_host_pad_bytes"], (40*132 - 1)*512)
        self.assertEqual(mem["staging_gpu_bytes"], 12*18_800_640)
        self.assertEqual(mem["total_pinned_bytes"], mem["total_host_bytes"])
        # A cold slab need not end on a page boundary. Keep the final
        # partial page off the compact prefix, even with swap padding.
        g4 = np.broadcast_to(np.array([17838336, 16338944, 17297408]), (40, 384, 3)).copy()
        g4[0, self.cols[0, -1], 1] = plan.SWAP_STRIDE + 256
        mem = plan.memory_budget(p, g4, swap_stride=plan.SWAP_STRIDE)
        self.assertEqual(mem["compact_pinned_bytes"] % 4096, 0)
        self.assertEqual(mem["total_pinned_bytes"], plan.PIN_LIMIT - (4096 - 256))
        plain = plan.memory_budget(self.selection, self.sizes, swap_stride=1024)
        self.assertEqual(plain["total_pinned_bytes"] + plain["staging_gpu_bytes"] + plain["swap_gpu_pad_bytes"], 0)
        with self.assertRaises(ValueError):
            plan.memory_budget(p, sizes, swap_stride=257)
        with self.assertRaises(ValueError):
            plan.sweep_cold(self.rank, sizes, rank_weights=np.full(384, np.nan))

    def test_memory_budget_and_bus_balance(self):
        # Realistic G4 per-expert sizes (bytes): compact 17.838 MB, GPU/cold paired 16.250 MB, dense 17.297 MB
        g4_sizes = np.broadcast_to(np.array([17838336, 16250624, 17297408], dtype=np.int64), (40, 384, 3))
        p132 = plan.build_plan(self.rank, 131, cold=132)
        mem132 = plan.memory_budget(p132, g4_sizes, swap_stride=plan.SWAP_STRIDE)
        self.assertAlmostEqual(mem132["host_bytes"] / plan.GIB, 160.3, delta=0.2)
        self.assertAlmostEqual(mem132["gpu_bytes"] / plan.GIB, 79.3, delta=0.2)
        self.assertEqual(mem132["total_pinned_bytes"], 144*plan.GIB)
        self.assertEqual(mem132["compact_pinned_bytes"], 144*plan.GIB - 40*132*plan.SWAP_STRIDE)
        self.assertGreater(mem132["swap_host_pad_bytes"], 0)
        self.assertGreater(mem132["swap_gpu_pad_bytes"], 0)

        # Reconstruct the recorded reference before testing counterfactual moves.
        with Path(plan.__file__).with_name("phase2_layers.csv").open() as f:
            layers = [r for r in csv.DictReader(f) if r["run"] == "pipeprof" and r["phase"] == "verify6"]
        self.assertEqual(len(layers), 41)
        ref, = plan.sweep_cold(self.rank, g4_sizes, min_cold=132)
        for key, fields in [("verify6_ms", ["layer_us", "head_us"]), ("cold_dma_ms", ["cold_us"]),
                            ("exposed_cold_wait_ms", ["exposed_cold_wait_us"]),
                            ("gpu_routed_ms", ["fused_gu_us", "fused_down_us", "spill_products_us",
                                               "spill_wait_us", "exposed_cold_wait_us"])]:
            ms = sum(float(r[field] or 0) for field in fields for r in layers) / 1000
            self.assertAlmostEqual(ref[key], ms, delta=0.002)
        with self.assertRaises(ValueError):
            plan.sweep_cold(self.rank, g4_sizes, min_cold=132, gpu_gib=80.1)

        cold_opt, best = plan.recommend_cold(self.rank, g4_sizes, 131, host_gib=165.0, gpu_gib=82.0, pin_gib=144.0)
        self.assertTrue(0 < cold_opt < 132)
        self.assertLess(best["verify6_ms"], 60.0)
        self.assertLess(abs(best["gpu_routed_ms"] - best["cpu_routed_ms"]), 4.0)

        # Tight host RAM budget forces keeping more experts in compressed cold-DMA storage.
        cold_tight, tight = plan.recommend_cold(self.rank, g4_sizes, 131, host_gib=161.8, gpu_gib=82.0, pin_gib=144.0)
        self.assertGreater(cold_tight, cold_opt)
        self.assertLessEqual(tight["host_gib"], 161.8)

        # Tight cudaHostRegister pin budget caps cold storage from above.
        cold_pin, pinned = plan.recommend_cold(self.rank, g4_sizes, 131, host_gib=168.0, gpu_gib=82.0, pin_gib=45.0)
        self.assertLessEqual(pinned["pinned_gib"], 45.0)
        self.assertLess(cold_pin, 75)
        self.assertEqual(pinned["FASTMX_COMPACT"], 0)


if __name__ == "__main__":
    unittest.main()
