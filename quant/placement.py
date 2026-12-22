"""Model the GPU decoder speed needed on an actual trace. No simulated TPS is a benchmark."""

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path
from statistics import median

GIB = 1 << 30
BLOB = 18_800_640
BLOCKS = 368_640
DIRECTORY = 40 * 9472
PROFILE = Path(__file__).resolve().parents[1] / "basalt/data/profiles/deepseek41-40x384.prof"
LO, HI = 2 * 40, 36 * 40  # 34 complete counting intervals
VECTORS = ("ctx_exact", "ctx_zero")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def costs(root):
    host, gpu = Counter(), {m: {} for m in VECTORS}
    with (root / "profile.jsonl").open() as f:
        for line in f:
            a = json.loads(line)
            exceptions = sum(sum(c) // 32 for s, c in a["scales"].items() if s not in ("120", "121"))
            groups = 320 if a["role"] == 2 else 144
            size = BLOCKS * 16 + BLOCKS // 8 + 4 * (groups + 1) + 2 * exceptions
            host[a["layer"], a["expert"]] += (size + 255) // 256 * 256
    with (root / "vecexp.jsonl").open() as f:
        for line in f:
            a = json.loads(line)
            if a["mode"] in gpu:
                check(all(x[1:] == [0, 0] for x in a["matrices"]), "unexpected numerical loss")
                gpu[a["mode"]][a["layer"], a["expert"]] = sum(
                    (x[0] + 255) // 256 * 256 for x in a["matrices"]
                )
    check(all(len(t) == 40 * 384 for t in (host, *gpu.values())), "incomplete size table")
    return host, gpu


def rank_and_trace(root):
    profile = PROFILE.read_bytes()
    check(
        hashlib.sha256(profile).hexdigest()
        == "4acb3b1defb9a2fc791b7e6a0a86fbec69577903b7df76bcca36e9375bce87c4",
        "profile changed",
    )
    by_layer = [[] for _ in range(40)]
    order = {}
    for pair in struct.iter_unpack("<HH", profile[20 : 20 + 40 * 384 * 4]):
        l, e = pair
        order[pair] = len(by_layer[l])
        by_layer[l].append(e)
    check(len(order) == 15360, "incomplete rank list")
    data = (root / "public-activations.bin").read_bytes()
    check(len(data) == 42 * 40 * 20508, "unexpected fixture length")
    trace = []
    for i in range(LO, HI):
        l, *ids = struct.unpack_from("<7i", data, i * 20508)
        check(l == i % 40 and len(set(ids)) == 6, "bad route")
        trace.append(tuple(order[l, e] for e in ids))
    return order, trace


def baseline(root, trace):
    cpu, gpu = [[] for _ in range(7)], [[] for _ in range(7)]
    periods = []
    for trial in ("oracle01", "oracle02"):
        with (root / "traces" / trial / "timing.csv").open() as f:
            samples = list(csv.reader(f))
        d = [list(map(int, r[1:])) for r in samples if r[0] == "D"]
        g = [list(map(float, r[1:])) for r in samples if r[0] == "G"]
        check(len(d) == 1680 and len(g) >= HI, "short timing series")
        periods.append((d[HI][2] - d[LO][2]) / 34e6)
        for i, row in enumerate(trace, LO):
            hits = sum(r < 114 for r in row)
            check(d[i][1] == 6 - hits and g[i][:3] == [i, i % 40, hits], "trace and native run differ")
        for r in d:
            cpu[r[1]].append((r[8] - r[5]) / 1e6)
        for r in g:
            gpu[int(r[2])].append(r[3])
    return sum(periods) / 2, [0.0] + [median(x) for x in cpu[1:]], [median(x) for x in gpu]


def budget(period, cpu, gpu, trace, homes, raw):
    # Rebase on the measured all-native active set. Estimate only the
    # change in the critical path. Keep stalls, launch cost, the dense path
    # and other work fixed. GPU reconstruction occurs after IDs are known.
    counts = Counter(
        (sum(i < 114 for i in row), sum(i < homes for i in row), sum(raw <= i < homes for i in row))
        for row in trace
    )

    def step(ms_per_expert, host_factor=1.0, launch_ms=0.0):
        delta = 0.0
        for (old, new, packed), n in counts.items():
            ref = max(cpu[6 - old], gpu[old])
            add = launch_ms + ms_per_expert * packed if packed else 0
            delta += n * (max(cpu[6 - new] * host_factor, gpu[new] + add) - ref)
        return period + delta / 34

    def threshold(target, factor, launch):
        if step(0, factor, launch) > 1000 / target:
            return None
        a, b = 0.0, 5.0
        for _ in range(42):
            x = (a + b) / 2
            if step(x, factor, launch) <= 1000 / target:
                a = x
            else:
                b = x
        return {"us_per_expert": round(a * 1000, 3), "native_GB_s": round(BLOB / a / 1e6, 3)}

    return {
        "gpu_hits_per_step": round(sum(n * k[1] for k, n in counts.items()) / 34, 3),
        "compressed_gpu_hits_per_step": round(sum(n * k[2] for k, n in counts.items()) / 34, 3),
        "gpu_hits_histogram": [sum(n for (_, new, _), n in counts.items() if new == i) for i in range(7)],
        "no_decode_cost_ms": round(step(0), 4),
        "limits": {
            name: {target: threshold(target, factor, launch) for target in (30, 35)}
            for name, factor, launch in (
                ("native_host", 1.0, 0.0),
                ("host_10pct_slower_plus_10us_launch", 1.1, 0.01),
            )
        },
    }


def report(root):
    host, gpu = costs(root)
    order, trace = rank_and_trace(root)
    period, cpu, gpu_time = baseline(root, trace)
    control = 114 * 40 * BLOB
    overhead = 6 * BLOB
    check(
        sum(n for k, n in gpu["ctx_exact"].items() if order[k] >= 114) + DIRECTORY == 179769550336,
        "size model does not reproduce physical archive",
    )
    output = {
        "native_period_ms": round(period, 5),
        "cpu_median_ms": [round(x, 7) for x in cpu],
        "gpu_median_ms": [round(x, 7) for x in gpu_time],
        "measured_expert_vram_bytes": control,
        "measured_min_free_mib": 3564,
        "scratch_bytes": overhead,
        "cases": [],
    }
    for homes, mode, raw in (
        (131, "ctx_exact", 0),
        (132, "ctx_exact", 0),
        (132, "ctx_exact", 4),
        (133, "ctx_exact", 0),
        (132, "ctx_zero", 0),
        (132, "ctx_zero", 24),
        (133, "ctx_zero", 0),
        (133, "ctx_zero", 20),
    ):
        c = sum(cost for k, cost in host.items() if order[k] >= homes) + DIRECTORY
        g = (
            sum(BLOB if order[k] < raw else cost for k, cost in gpu[mode].items() if order[k] < homes)
            + DIRECTORY
        )
        output["cases"].append(
            dict(
                gpu_per_layer=homes,
                mode=mode,
                native_prefix=raw,
                host_gib=round(c / GIB, 6),
                gpu_gib=round(g / GIB, 6),
                host_remaining_gib=round(2.5211 + (179769171456 - c) / GIB, 5),
                gpu_remaining_gib=round((control + (3564 << 20) - g - overhead) / GIB, 5),
                **budget(period, cpu, gpu_time, trace, homes, raw),
            )
        )
    # Apply only the measured size delta on the eight held-out CPU experts.
    # The GPU complement was never re-encoded in paired-symbol form.
    sample = (root / "traces/sample.sha").read_text().splitlines()[:-1]
    ids = [tuple(map(int, line.split()[1:3])) for i, line in enumerate(sample) if i % 3]
    check(len(ids) == len(set(ids)) == 8, "paired-symbol evaluation sample changed")
    paired = []
    table = Path(__file__).parent / "results" / "pairs.jsonl"
    for row in map(json.loads, table.read_text().splitlines()):
        mode = row["mode"]
        original = sum(gpu[mode][k] for k in ids)
        delta = (row["bytes"] - original) * 132 * 40 / len(ids) / GIB
        length = row["blocks_per_group"]
        check(row["weights"] == len(ids) * 3 * BLOCKS * 32, "bad paired sample size")
        base = next(
            x
            for x in output["cases"]
            if x["gpu_per_layer"] == 132 and x["mode"] == mode and not x["native_prefix"]
        )
        paired.append(
            {
                "mode": mode,
                "blocks_per_group": length,
                "warps_per_expert": 3 * BLOCKS // length if length else 608,
                "original_sample_bpw": round(8 * original / row["weights"], 7),
                "paired_sample_bpw": row["bpw"],
                "estimated_extra_gib": round(delta, 5),
                "estimated_gpu_remaining_gib": round(base["gpu_remaining_gib"] - delta, 5),
            }
        )
    output["paired_extrapolation"] = paired
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    print(json.dumps(report(parser.parse_args().run_directory), indent=2))
