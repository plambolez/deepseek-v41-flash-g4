"""Summarize private Linux timing and route logs. No prompts, weights or IDs in output."""

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

BLOB = 18_800_640
STEPS = 42
LAYERS = 40
TAGS = ("diag01", "oracle01", "aligned01", "oracle02", "diag02", "aligned02", "even01")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def milliseconds(ns):
    return round(ns / 1e6, 5)


def routes(directory):
    p, d = [], []
    for line in (directory / "routes.txt").read_text().splitlines():
        phase, value = line.split()
        check(phase in ("p", "d") and 0 <= int(value) < LAYERS * 384, "unknown route")
        (p if phase == "p" else d).append(int(value))
    check((len(p), len(d)) == (3620, 5926), "incomplete route log")
    # Prefill threads can finish in any order. Decode is strictly ordered.
    return sorted(p), d


def locality(root, p, d):
    profile = Path(__file__).resolve().parents[2] / "basalt/data/profiles/deepseek41-40x384.prof"
    raw = profile.read_bytes()
    check(
        hashlib.sha256(raw).hexdigest()
        == "4acb3b1defb9a2fc791b7e6a0a86fbec69577903b7df76bcca36e9375bce87c4",
        "profile changed",
    )
    seen = Counter()
    order = []
    for l, e in struct.iter_unpack("<HH", raw[20 : 20 + 40 * 384 * 4]):
        seen[l] += 1
        if seen[l] > 114:
            order.append(l * 384 + e)
    check(len(set(order)) == 10800 and set(p + d) <= set(order), "placement mismatch")
    # Charge actual padded-matrix sizes when replacing the most highly
    # ranked host slots with raw MXFP4. Hold the GPU homes fixed.
    size = {}
    with (root.parent / "vecexp.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["mode"] == "ctx_exact":
                size[row["layer"] * 384 + row["expert"]] = sum(
                    (x[0] + 255) // 256 * 256 for x in row["matrices"]
                )
    check(sum(size[i] for i in order) + 40 * 9472 == 179769550336, "different archive")
    curve = {}
    for n in (256, 512, 1024, 2048, 4096, 8192, 10800):
        selected = set(order[:n])
        curve[n] = {
            "additional_GiB": round(sum(BLOB - size[i] for i in selected) / 2**30, 5),
            "prefill_hit_fraction": round(sum(i in selected for i in p) / len(p), 5),
            "decode_hit_fraction": round(sum(i in selected for i in d) / len(d), 5),
        }
    return curve


def timeline(directory, expected_routes):
    p, d = routes(directory)
    check((p, d) == expected_routes, "CPU expert selection changed")
    by_type = defaultdict(list)
    with (directory / "timing.csv").open() as f:
        for kind, *row in csv.reader(f):
            check(kind in ("D", "P", "G", "W", "H", "K"), "unknown timeline")
            by_type[kind].append(list(map(int if kind in ("D", "P") else float, row)))
    decode, prompt = by_type["D"], by_type["P"]
    # Decode columns after D: layer, # CPU, eight monotonic host marks,
    # worker wall time GU/down, restore GU/down, jobs GU/down, 16-row
    # tiles GU/down, active workers (incl. driver), max worker time, CPU mask.
    check(len(decode) == STEPS * LAYERS and sum(r[1] for r in decode) == len(d), "decode shape")
    offset = 0
    for i, r in enumerate(decode):
        check(len(r) == 21 and r[0] == i % LAYERS and sorted(r[2:10]) == r[2:10], "host marks")
        check(0 <= r[1] <= 6 and 0 <= r[18] <= 24 and r[10] >= r[12] and r[11] >= r[13], "worker totals")
        check(all(e // 384 == r[0] for e in d[offset : offset + r[1]]), "dispatch mismatch")
        offset += r[1]
    check(sum(r[2] for r in prompt) == len(p), "incomplete prompt host coverage")
    for kind, host, convert in (
        ("G", decode, lambda r: 6 - r[1]),
        ("W", [r for r in decode if r[1]], lambda r: r[1]),
        ("H", prompt, lambda r: r[2]),
    ):
        marks = by_type[kind]
        # Last event can still be queued at shutdown. Never force a sync.
        check(0 <= len(host) - len(marks) <= 1, "missing CUDA events")
        for i, (device, cpu) in enumerate(zip(marks, host)):
            check(device[:3] == [i, cpu[0], convert(cpu)] and device[3] >= 0, "CUDA event pairing")
    # The second fixture has 35 consecutive single-token steps. Measure all
    # 34 complete intervals locally, excluding client, prefill and shutdown.
    lo, hi = 2 * LAYERS, 36 * LAYERS
    ns = (decode[hi][2] - decode[lo][2]) / 34
    row_sums = [sum(v) / 34 for v in zip(*decode[lo:hi])]
    waits = by_type["W"]
    first = sum(r[1] > 0 for r in decode[:lo])
    last = first + sum(r[1] > 0 for r in decode[lo:hi])
    wall = {
        "period_ms": milliseconds(ns),
        "steps_s": round(1e9 / ns, 4),
        "cpu_experts": round(row_sums[1], 3),
        "host_ids_ms": milliseconds(row_sums[4] - row_sums[3]),
        "host_cpu_launch_to_join_ms": milliseconds(row_sums[8] - row_sums[5]),
        "host_join_ms": milliseconds(row_sums[8] - row_sums[7]),
        "gpu_routed_ms": round(sum(x[-1] for x in by_type["G"][lo:hi]) / 34, 5),
        "gpu_wait_word_ms": round(sum(x[-1] for x in waits[first:last]) / 34, 5),
    }
    sums = list(map(sum, zip(*decode)))
    work = sums[10] + sums[11]
    busy = sums[8] - sums[5]
    overview = {
        "cpu_layers": sum(r[1] > 0 for r in decode),
        "gpu_events": {k: len(by_type[k]) for k in "GWHK"},
        "cpu_tasks": sums[14] + sums[15],
        "task_ms": milliseconds(work),
        "restore_ms": milliseconds(sums[12] + sums[13]),
        "restore_share": round((sums[12] + sums[13]) / work, 6),
        "active_row_tasks_mean": round(work / busy, 4),
        "gu_tiles": sums[16],
        "down_tiles": sums[17],
        "tile_byte_ratio": round((sums[16] * 43520 + sums[17] * 19584) / (len(d) * BLOB), 6),
    }
    # P columns: layer, launch size, CPU count, before/after old buffer
    # reuse wait, before/after collecting the batch on the host.
    prefill = {
        "staging_ms": milliseconds(sum(r[6] - r[5] for r in prompt)),
        "wait_copy_slots_ms": milliseconds(sum(r[4] - r[3] for r in prompt)),
        "h2d_ms": round(sum(r[3] for r in by_type["H"]), 4),
        "gpu_expert_ms": round(sum(r[3] for r in by_type["K"]), 4),
    }
    per_count = {}
    for n in range(1, 7):
        a = [r for r in decode if r[1] == n]
        per_count[n] = {
            "layers": len(a),
            "cpu_ms": milliseconds(median(r[8] - r[5] for r in a)),
            "row_tasks": round(median((r[10] + r[11]) / (r[8] - r[5]) for r in a), 3),
            "gu_tiles": a[0][16],
            "down_tiles": a[0][17],
        }
    return {"counting": wall, "all_steps": overview, "prefill": prefill, "by_cpu_experts": per_count}


def replay(path):
    data = defaultdict(list)
    for line in path.read_text().splitlines():
        x = json.loads(line)
        data[x["threads"], x["kernel"]].append((x["rep"], x["ms"]))
    result = {}
    check(len(data) == 42, "incomplete replay modes")
    for (n, mode), values in sorted(data.items()):
        check(sorted(i for i, _ in values) == list(range(10)), "incomplete replay")
        result.setdefault(n, {})[mode] = round(median(ms for _, ms in values), 6)
    return result


def samples(path):
    counts = Counter()
    for line in path.read_text().splitlines():
        for key in (
            "Encoded::decode",
            "ExpertPool::worker",
            "wait_done",
            "wait_ready",
            "mxfp4_512_gu_rows",
            "down_rows<",
            "clock_gettime",
            "[vdso]",
        ):
            if key in line:
                counts[key] += 1
                break
        else:
            counts["other"] += 1
    check(sum(counts.values()) > 5000, "short software sampling interval")
    return dict(counts)


def summary(root):
    p, d = routes(root / "diag01")
    out = {
        "cpu_routes": {
            "prefill": len(p),
            "decode": len(d),
            "distinct_prefill": len(set(p)),
            "distinct_decode": len(set(d)),
            "distinct_total": len(set(p + d)),
        },
        "static_raw_host_estimates": locality(root, p, d),
        "times": {tag: timeline(root / tag, (p, d)) for tag in TAGS},
        "cpu_clock_samples": {tag: samples(root / tag / "samples.txt") for tag in ("diag02", "aligned01")},
        "replay_median_ms": replay(root / "replay.jsonl"),
    }
    digest = hashlib.sha256()
    with (root / "replay.bin").open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    check(
        digest.hexdigest() == (root / "sample.sha").read_text().splitlines()[-1].split()[0], "sample hash"
    )
    out["replay_sha256"] = digest.hexdigest()
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    print(json.dumps(summary(parser.parse_args().traces), indent=2))
