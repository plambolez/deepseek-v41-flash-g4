"""Validate the CPU probe logs and emit public aggregate measurements only."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import struct
from collections import Counter
from pathlib import Path

GIB = 1 << 30
LAYERS, EXPERTS, ROLES, BLOCKS = 40, 384, 3, 368640
WEIGHTS = LAYERS * EXPERTS * ROLES * BLOCKS * 32
MATRICES = LAYERS * EXPERTS * ROLES
HELD_BLOCKS = LAYERS * (EXPERTS - 16) * ROLES * BLOCKS
ENTRIES = range(LAYERS)
PROFILE = Path(__file__).resolve().parents[1] / "basalt/data/profiles/deepseek41-40x384.prof"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def unique(rows, keys, expected):
    require(
        len(rows) == len({tuple(r[k] for k in keys) for r in rows}) == expected,
        f"incomplete or duplicate {keys}",
    )


def check_layers(rows):
    require(sorted(r["layer"] for r in rows) == list(ENTRIES), "expected every layer exactly once")


def rate(nbytes):
    return {"bytes": nbytes, "GiB": round(nbytes / GIB, 6), "bpw": round(nbytes * 8 / WEIGHTS, 7)}


def placements(path):
    raw = PROFILE.read_bytes()
    require(struct.unpack_from("<5I", raw) == (1, 40, 384, 15360, 15360), "unexpected expert profile")
    ranks = [[] for _ in ENTRIES]
    # Follow the Basalt reader. Only the ranked pairs after the header are relevant.
    for l, e in struct.iter_unpack("<HH", raw[20 : 20 + 4 * LAYERS * EXPERTS]):
        ranks[l].append(e)
    require(all(sorted(v) == list(range(EXPERTS)) for v in ranks), "rank list incomplete")
    sizes = {}
    for row in lines(path):
        k = row["mode"]
        key = (row["layer"], row["expert"])
        table = sizes.setdefault(k, {})
        require(key not in table and len(row["matrices"]) == 3, "invalid expert")
        table[key] = sum((v[0] + 255) // 256 * 256 for v in row["matrices"])
    plan = {}
    for m, t in sizes.items():
        require(len(t) == LAYERS * EXPERTS, "missing expert")
        plan[m] = {}
        for take in (101, 112, 114, 118):
            cpu = sum(t[l, e] for l, a in enumerate(ranks) for e in a[take:]) + LAYERS * 9472
            minimum = (
                sum(sum(sorted(t[l, e] for e in a)[: EXPERTS - take]) for l, a in enumerate(ranks))
                + LAYERS * 9472
            )
            plan[m][take] = {
                "profile_host_bytes": cpu,
                "min_host_bytes": minimum,
                "gpu_native_bytes": take * LAYERS * 18_800_640,
            }
    return plan


def projection_errors(path, col):
    sums = {}
    with path.open() as f:
        for row in csv.reader(f):
            v = list(map(float, row[col:]))
            for k in (row[0], "all"):
                count, a = sums.setdefault(k, [0, [0.0] * len(v)])
                sums[k][0] = count + 1
                for j, val in enumerate(v):
                    a[j] += val
    require(sums["all"][0] == 20160, "incomplete activation test")
    return {
        k: {"n": n, "relative_rms": [round(math.sqrt(u / a[0]), 8) for u in a[1:]]}
        for k, (n, a) in sums.items()
    }


def timings(rows):
    unique(rows, ("threads", "columns", "kernel", "rep"), len(rows))
    results = {}
    for nt, col in sorted({(r["threads"], r["columns"]) for r in rows}):
        sub = [r for r in rows if (r["threads"], r["columns"]) == (nt, col)]
        checks = {r["checksum"] for r in sub if r["kernel"] != "adaptive3"}
        require(len(checks) == 1, "lossless dot checksum mismatch")
        section = results[f"{nt}x{col}"] = {}
        for name in sorted({r["kernel"] for r in sub}):
            times = [r["ms"] for r in sub if r["kernel"] == name]
            require(len(times) == 12, "incomplete timing series")
            section[name] = round(statistics.median(times), 5)
    return results


def four_nodes(path):
    results = {}
    for i, chunk in enumerate(path.read_text().split("NODE")[1:]):
        index, *rows = chunk.strip().splitlines()
        require(int(index) == i and len(rows) == 144, "missing node timing series")
        results[i] = timings(list(map(json.loads, rows)))
    require(len(results) == 4, "expected four NUMA nodes")
    return results


def archive(root, mode, size):
    log = "finalarchive.log" if mode == "exact" else "recover.log"
    records = [json.loads(line) for line in (root / log).read_text().splitlines() if line.startswith("{")]
    layers = [x for x in records if "layer" in x]
    verified = [x for x in records if "verified" in x]
    check_layers(layers)
    require(sum(x["bytes"] for x in layers) == size, "wrong placement or incomplete shard")
    require(
        sorted((r["quad"], r["verified"]) for r in verified) == [(i, 3240) for i in range(10)],
        "incomplete independent shard check",
    )
    hashes = (root / ("finalarchive.log" if mode == "exact" else "archive.log")).read_text()
    sums = sorted(re.findall(r"^([0-9a-f]{64}  \d\d)$", hashes, re.MULTILINE))
    expected = Path(__file__).parent / "results" / (mode + ".sha256")
    require(
        len(sums) == 40 and sums == sorted(expected.read_text().splitlines()),
        "archive checksum list changed",
    )
    return {
        "bytes": size,
        "GiB": round(size / GIB, 6),
        "matrix_checks": sum(x["verified"] for x in verified),
        "build_and_check_s": round(sum(x["s"] for x in layers) / 4, 5),
    }


def fetch(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith("{")]
    check_layers(rows[1:-1])
    require(rows[0]["experts_sha256"] == rows[-1]["verified"], "bad source digest")
    return {
        "section_sha256": rows[-1]["verified"],
        "generations": rows[0]["generations"],
        "processes": rows[0]["workers"],
        "threads_each": rows[0]["threads"],
        "read_s": round(rows[-2]["elapsed_s"], 3),
        "verified_s": round(rows[-1]["elapsed_s"], 3),
    }


def mix(path, denom, escaped):
    # Estimated payload before indexing and alignment. Either a 3-bit
    # table tag + 8 indices, or the tag + raw nibbles and a 1-bit or 8-bit scale.
    points = [[0, 0, 0] for _ in range(256)]
    with path.open() as f:
        for i, row in enumerate(csv.reader(f)):
            q, price, a, b, c = map(int, row)
            require((q, price) == (i // 256, (i % 256) * 8), "incomplete mixed VQ pass")
            for j, u in enumerate((a, b, c)):
                points[i % 256][j] += u
    require(i + 1 == 2560, "missing mixed VQ prices")
    curve = []
    for i, (a, b, c) in enumerate(points):
        raw = HELD_BLOCKS - a - b
        require(raw >= escaped, "bad raw count")
        bits = 3 * HELD_BLOCKS + 96 * a + 104 * b + 129 * raw + 7 * escaped
        curve.append(
            {
                "price": i * 8,
                "payload_bpw": round(bits / HELD_BLOCKS / 32, 7),
                "native_fraction": round(raw / HELD_BLOCKS, 7),
                "relative_rms": round(math.sqrt(c / denom), 8),
            }
        )
    return [
        min((p for p in curve if p["payload_bpw"] <= budget), key=lambda p: p["relative_rms"])
        for budget in (3.25, 3.27, 3.5)
    ]


def report(root):
    def read(name):
        return list(lines(root / (name + ".jsonl")))

    scales, packed, score = map(read, ("scales", "packed", "score"))
    check_layers(scales)
    check_layers(packed)
    unique(score, ("layer", "role", "first"), 240)
    denom = sum(r["energy256"] for r in score if r["first"] == 16) / 256
    require(all(r["mismatches"] == 0 for r in scales), "exponent mismatch")
    for p in packed:
        layer = [r for r in score if r["layer"] == p["layer"]]
        for k, f in (("loss", "adaptive"), ("escaped", "escaped")):
            require(p[k] == sum(r[f] for r in layer), "packed and offline costs differ")
    for r in score:
        require(
            r["escaped"] + sum(x[1] for x in r["hist"]) == (r["end"] - r["first"]) * BLOCKS,
            "bad block count",
        )
        require(r["adaptive"] == sum(x[2] for x in r["hist"]), "bad loss sum")
    prof = read("profile")
    unique(prof, ("layer", "expert", "role"), MATRICES)
    counts = Counter()
    for r in prof:
        counts.update({k: sum(v) // 32 for k, v in r["scales"].items()})
    require(sum(counts.values()) == WEIGHTS // 32, "bad scale count")
    patches = sum(r["patches"] for r in scales)
    require(patches == WEIGHTS // 32 - counts["120"] - counts["121"], "bad exception count")
    stats = {
        "weights": WEIGHTS,
        "scales": counts,
        "patches": patches,
        "entropy_bpw": {
            k: round(statistics.mean(r[k] for r in prof), 7) for k in prof[0] if k.startswith("H_")
        },
    }
    data = {
        "profile": stats,
        "fetch": {k: fetch(root / f) for k, f in (("n4d", "fetch.log"), ("c4n", "fetch192.log"))},
    }
    require(
        data["fetch"]["n4d"]["section_sha256"] == data["fetch"]["c4n"]["section_sha256"],
        "different input checkpoints",
    )
    # Keep bucket-specific generation numbers out of the public report.
    pins = data["fetch"]["n4d"]["generations"]
    require(len(pins) == 2 and pins == data["fetch"]["c4n"]["generations"], "different native generations")
    for result in data["fetch"].values():
        result["generations"] = ["native-01", "native-02"]
    out = data["codecs"] = {"native": rate(WEIGHTS // 32 * 17)}
    out["compact_scales"] = rate(WEIGHTS // 2 + sum(r["bytes"] for r in scales))
    # Account for the 254 x 8-byte inference dictionary independently of the layer shards.
    out["adaptive3"] = rate(2032 + sum(r["bytes"] for r in packed))
    out["adaptive3"].update(
        pack_verify_s=round(sum(r["quad_s"] for r in packed) / 4, 6),
        local_pages=sum(r["local_pages"] for r in packed),
        pages=sum(r["pages"] for r in packed),
    )
    for k in ("fixed", "adaptive"):
        out["adaptive3"][k + "_heldout_relative_rms"] = round(
            math.sqrt(sum(r[k] for r in score if r["first"]) / denom), 8
        )
    for f in ("ans", "contexts", "vec"):
        records = read(f)
        for label in sorted({r["mode"] for r in records}):
            subset = [r for r in records if r["mode"] == label]
            check_layers(subset)
            if label not in ("fit", "near"):
                require(not any(r["loss"] or r["changed"] for r in subset), "unexpected altered value")
            # Matrix sizes include offsets and alignment. The layer directory
            # and the decoder's shared frequency/remap parameters are charged here.
            n = sum(r["bytes"] for r in subset) + LAYERS * 9472 + (144 if label.startswith("ctx") else 96)
            out[f + "_" + label] = dict(
                **rate(n),
                changed=sum(r["changed"] for r in subset),
                heldout_relative_rms=round(math.sqrt(sum(r["held_loss"] for r in subset) / denom), 8),
            )
    place = read("placement")
    check_layers(place)
    data["numa_pages"] = {k: [sum(r[k][i] for r in place) for i in range(4)] for k in ("before", "after")}
    data["host_placements"] = placements(root / "vecexp.jsonl")
    data["cpu_shards"] = {
        m: archive(root, m, data["host_placements"]["ctx_" + m][114]["profile_host_bytes"])
        for m in ("exact", "zero")
    }
    data["physical_rows_bit_equal"] = sum(r["bitwise_equal"] for r in read("rows"))
    require(data["physical_rows_bit_equal"] == LAYERS * EXPERTS * (2 * 2304 + 5120), "missing CPU rows")
    data["median_ms"] = {f: timings(read(f)) for f in ("bench", "intel32")}
    data["concurrent_nodes_median_ms"] = four_nodes(root / "four.log")
    s = read("compare")
    unique(s, ("kernel", "threads", "local", "rep"), 48)
    data["search_s"] = {
        f"{k}_{n}_{loc}": round(
            statistics.median(r["s"] for r in s if (r["kernel"], r["threads"], r["local"]) == (k, n, loc)),
            7,
        )
        for k, n, loc in sorted({(r["kernel"], r["threads"], r["local"]) for r in s})
    }
    data["activation_checks"] = {
        k: projection_errors(root / (k + ".csv"), col)
        for k, col in (("cross", 4), ("weighted", 3), ("sensitivity", 3))
    }
    data["order"] = {k: sum(r[k] for r in read("order")) for k in read("order")[0] if k != "quad"}
    patterns = read("patterns")
    data["distinct_numerical_values"] = [sum(r["distinct"][k] for r in patterns) for k in range(16)]
    data["simple_blocks"] = sum(sum(r["counts"][0]) for r in patterns) // 32
    data["vq"] = {}
    escaped = sum(x["escaped"] for x in score if x["first"] == 16)
    data["mixed_vq_estimates"] = {
        name: mix(root / (name + ".csv"), denom, escaped) for name in ("mix", "mix2")
    }
    for label in ("vq", "vq2"):
        costs = [0] * 3
        with (root / (label + ".csv")).open() as f:
            for i, row in enumerate(csv.reader(f)):
                layer, e, m, a, b, c, _esc = map(int, row)
                require(i == ((layer * EXPERTS + e) * 3 + m), "misordered VQ evaluations")
                if e >= 16:
                    for j, v in enumerate((a, b, c)):
                        costs[j] += v
        require(i + 1 == MATRICES, "incomplete VQ pass")
        data["vq"][label] = [round(math.sqrt(v / denom), 8) for v in costs]
    data["dictionary_sha256"] = hashlib.sha256((root / "books.txt").read_bytes()).hexdigest()
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log_directory", type=Path)
    print(json.dumps(report(p.parse_args().log_directory), indent=2))
