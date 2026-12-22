"""Reduce private captures to public numerical evidence, without prompt data or routes."""

import argparse
import json
import re
from pathlib import Path

MIX = ["code", "prose", "reason", "structured"]
TEXT = ["arithmetic", "count", "slice", *MIX]
GIB = 1 << 30


def check(ok, why):
    if not ok:
        raise ValueError(why)


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def read_trial(root, name):
    report = lines(root / (name + ".jsonl"))
    start = report[0]
    check(start["event"] == "start" and report[-1]["event"] == "complete", f"incomplete {name}")
    log, = (root / name).rglob("engine.log")
    engine = log.read_text()
    params = start["fastmx"]
    ready = re.search(r"fastmx ready mode=(\w+) cpu=(\d+) gpu=(\d+) host_bytes=(\d+) gpu_bytes=(\d+) scratch_bytes=(\d+)", engine)
    check(ready and ready[1] == start["mode"], "missing engine memory summary")
    out = {"mode": start["mode"], "spec": int(start["argv"][start["argv"].index("--spec") + 1]),
           "fixed_costs": "--reproducible" in start["argv"], "vision": start["argv"][start["argv"].index("--vision") + 1],
           "settings": {k: v for k, v in params.items() if not k.endswith(("_DIR", "_TRACE", "_ORACLE", "_PROFILE", "_IO"))},
           "allocated_bytes": dict(zip(("host", "device", "native_scratch"), map(int, ready.groups()[3:]))),
           "full_device_check": "verified every CUDA reconstruction" in engine}
    if start["mode"] == "resident":
        checks = [r for r in report if r["event"] in ("watched", "observed")]
        check(len(checks) == 2, "missing disk evidence")
        clean = all(not (r["archive_event"] or r["cpu_pages"] or r["gpu_pages"] or r["native_pages"]) for r in checks)
        out["no_expert_io_observed"] = clean
        out["all_raid_read_bytes"] = checks[1]["raid_read_bytes"] - next(r["raid_read_bytes"] for r in report if r["event"] == "loaded")
    for field in ("swap", "cold"):
        for row in engine.splitlines():
            if "fastmx " + field + " " in row:
                out[field] = {k: v for k, v in re.findall(r"(\w+)=([.\w]+)", row)}
                break
    out["cases"] = cases = {}
    for r in report:
        if r["event"] != "response":
            continue
        t = r["timings"]
        label = r["name"]
        raw = json.loads((root / name / (label + ".json")).read_text())
        check(len(raw["probabilities"]) == r["rows"] > 0, "missing probability records")
        check(t["cache_n"] == 0, "prefix reuse")
        case = {k: r[k] for k in ("rows", "finish", "matched", "free_vram_mib", "available_kib",
                                  "cold", "swaps") if k in r}
        case.update({k: t[k] for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
                                       "predicted_per_second", "draft_n", "draft_n_accepted")})
        case["first_content_ms"] = round(r["first_content_s"] * 1000, 2)
        case["p95_gap_ms"] = round(r["p95_token_delivery_ms"], 3) if r["p95_token_delivery_ms"] else None
        if label == "vision":
            case["red"] = raw["answer"].lower().strip(" .\n") == "red"
        cases[label] = case
    if all(k in cases for k in MIX):
        total = sum(cases[k]["predicted_n"] for k in MIX)
        check(total == 768, "mixed set length differs")
        out["mixed_tokens_s"] = round(1000 * total / sum(cases[k]["predicted_ms"] for k in MIX), 3)
        out["mixed_min_vram_mib"] = min(cases[k]["free_vram_mib"] for k in MIX)
        if all("cold" in cases[k] for k in MIX):
            out["mixed_decode_upload_gib"] = round(sum(cases[k]["cold"]["decode_bytes"] for k in MIX) / GIB, 4)
            if all("swaps" in cases[k] for k in MIX):
                out["mixed_eviction_gib"] = round(sum(cases[k]["swaps"]["eviction_bytes"] for k in MIX) / GIB, 4)
    return out


def parity(root, left, right, cases):
    count = 0
    for label in cases:
        a, b = [json.loads((root / name / (label + ".json")).read_text()) for name in (left, right)]
        for field in ("answer", "finish", "probabilities"):
            check(a[field] == b[field], f"{left} vs {right}: {label} {field} differ")
        count += len(a["probabilities"])
    return {"runs": [left, right], "cases": len(cases), "positions": count}


def kernels(root):
    out = []
    sizes = {r[0]: r[1:] for r in map(str.split, (root / "cpu/sweep.log").read_text().splitlines())}
    for path in sorted([*(root / "logs").glob("bench-*"), *(root / "tune").glob("bench-*")]):
        layout, kernel = path.name[6:].rsplit("-", 1)
        n, _, bpw, _, _ = sizes[layout]
        values = [r.split() for r in path.read_text().splitlines()]
        check([int(r[1]) for r in values] == [1, 2, 3, 4, 5, 6], "missing GPU batch")
        out.append(dict(layout=layout, kernel=int(kernel), size_experts=int(n), bpw=float(bpw),
                        median_us=[float(r[2]) for r in values], p95_us=[float(r[3]) for r in values]))
    return out


def main(root):
    a = root / "cpu"
    check((a / "anchor.sha").read_bytes() == (root / "anchor.sha").read_bytes(), "C4N vs G4")
    def layer_sizes(file):
        return [list(map(int, row.split()[1:4])) for row in file.read_text().splitlines() if row.startswith("layer ")]
    check(layer_sizes(a / "full.log") == layer_sizes(root / "pack.log"), "layer sizes")
    out = {"archive_gib": {}, "trials": {}, "parity": [], "c4n_anchor": (a / "anchor.sha").read_text().splitlines(),
           "transfer": lines(root / "transfer.jsonl"), "pin": lines(root / "pin-first.jsonl"),
           "cuda": kernels(root)}
    out["c4n"] = {
        "source": lines(a/"fetch.log")[-1], "complete_pack_s": float((a/"full.log").read_text().split()[-1]),
        "catalog_s": float((a/"catalog.log").read_text().split()[-2]),
        "sweep_s": round(sum(float(line.split()[-1]) for line in (a/"sweep.log").read_text().splitlines()), 3)
    }
    rows = [list(map(int, row.split(","))) for row in (a/"catalog.csv").read_text().splitlines()]
    check(len(rows) == 15360 and all(row[:2] == list(divmod(i,384)) for i,row in enumerate(rows)), "catalog")
    out["c4n"]["all_expert_gib"] = {name: round(sum(row[j] for row in rows) / GIB, 6)
                                    for j,name in enumerate(("compact","paired","dense"),2)}
    for layout in ("pack", "mixed", "zero", "cold"):
        file = root / (layout + ".log")
        if not file.exists():
            continue
        data = layer_sizes(file)
        check([r[0] for r in data] == list(range(40)), "missing layer")
        out["archive_gib"][layout] = [round(sum(r[i] for r in data)/GIB, 6) for i in [1, 2]]
    for name in ("paired01", "native02", "draft01", "mix06", "zero06", "native06", "cold06", "swap06", "coldnative", "early06"):
        if (root / name).exists():
            out["trials"][name] = read_trial(root, name)
    for left, right in (("paired01", "native02"), ("zero06", "native06"), ("cold06", "swap06"), ("cold06", "coldnative"), ("cold06", "early06")):
        if right in out["trials"]:
            cases = TEXT + (["vision"] if left == "cold06" and right != "early06" else [])
            out["parity"].append(parity(root, left, right, cases))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    main(parser.parse_args().capture)
