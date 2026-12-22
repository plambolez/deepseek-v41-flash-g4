"""Reduce private guest results. Only counters and timings leave the run directory."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
import re


def require(ok, why):
    if not ok:
        raise ValueError(why)


def intervals(row):
    return float(row["start_us"]), float(row["end_us"])


def split_waits(ops):
    """Intersect the actual compute-stream stall with its staging-stream cause.

    Cold DMA can overlap a restore. Charge only the part still blocking that
    stream when compute is waiting for its stage. Preserve unattributed gaps.
    """
    exposed = Counter()
    waits = ops["stage_wait"]
    for key in ("restore", "patch", "cold_wait", "expanded_h2d", "upload_wait", "compact_unpack"):
        cursor = 0
        for start, end in ops.get(key, ()):
            while cursor < len(waits) and waits[cursor][1] <= start:
                cursor += 1
            for i in range(cursor, len(waits)):
                a, b = waits[i]
                if a >= end:
                    break
                exposed[key] += max(0, min(b, end) - max(a, start))
    return exposed


def layers(path, spec):
    totals = defaultdict(Counter)
    last = 0
    with path.open() as f:
        for number, seq in groupby(csv.DictReader(f), lambda e: int(e["seq"])):
            require(number == last+1, "profile sequence gap")
            last = number
            groups = defaultdict(list)
            for event in seq:
                # Exclude warm-up and one-row anchors of speculative requests.
                if event["phase"] == "p":
                    key = f"prefill{spec}_{event['rows']}"
                elif event["phase"] != "d" or int(event["pos"]) < 32:
                    continue
                else:
                    width = int(event["rows"])
                    if spec and 2 <= width <= spec:
                        key = f"verify{width}"
                    elif not spec and width == 1:
                        key = "plain"
                    else:
                        continue
                groups[key, int(event["layer"])].append(event)
            if groups:
                visited = {l for _, l in groups}
                if key.startswith("prefill"):
                    require(visited == set(range(max(visited)+1)), "incomplete prefill pass")
                else:
                    require(visited == set(range(-1, 40)), "incomplete decode pass")
            for (phase, layer), rows in groups.items():
                ops = defaultdict(list)
                item = Counter(samples=1)
                for r in rows:
                    op = r["op"]
                    a, b = intervals(r)
                    require(a <= b, "negative event duration")
                    ops[op].append((a, b))
                    item[op+"_us"] += b-a if op not in ("engram_io", "compact_expand", "compact_stage", "cpu_join", "swap_retire") else float(r["host_us"])
                    if int(r["bytes"]):
                        item[op+"_bytes"] += int(r["bytes"])
                if layer == -1:
                    require(len(ops["head"]) == 1, "missing LM head")
                else:
                    require(len(ops["layer"]) == len(ops["dense"]) == 1, "missing layer markers")
                if phase.startswith("prefill"):
                    ex = split_waits(ops)
                    require(sum(ex.values()) <= item["stage_wait_us"]+1, "double-counted stage waits")
                    item["exposed_stage_other_us"] = max(0, item["stage_wait_us"]-sum(ex.values()))
                else:
                    ex = {op:item[op+"_us"] for op in ("restore", "patch", "cold_wait")}
                for op, value in ex.items():
                    item["exposed_"+op+"_us"] = value
                totals[phase, layer].update(item)
    return totals


def per_layer(paths, output):
    totals = defaultdict(Counter)
    for path in paths:
        events = [json.loads(line) for line in path.with_suffix(".log").read_text().splitlines() if line.startswith("{")]
        require(events[-1]["event"] == "complete", "incomplete profile")
        args = next(e["argv"] for e in events if e["event"] == "launch")
        for k, item in layers(path/"layers.csv", int(args[args.index("--spec")+1])).items():
            totals[k].update(item)
    fields = sorted(set().union(*(row.keys() for row in totals.values()))-{"samples"})
    with output.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["phase", "layer", "samples", *fields])
        for (phase, layer), r in sorted(totals.items()):
            out.writerow([phase, layer, r["samples"], *(round(r[k]/r["samples"], 3) for k in fields)])
    for phase in sorted({p for p, _ in totals}):
        rows = [r for (p, l), r in totals.items() if p == phase]
        n = totals[phase, 0]["samples"]
        require(n > 0, "missing first layer")
        print(phase, n, "passes, ms/pass", {k[:-3]:round(sum(r[k] for r in rows)/(1000*n), 3)
                                              for k in fields if k.endswith("_us")})


def memory(path, start, end):
    result = {}
    with path.open() as f:
        for sample in csv.DictReader(f):
            if not start <= float(sample["time"]) <= end:
                continue
            for k, agg in (("available", min), ("free_vram", min), ("rss", max), ("hwm", max)):
                v = int(sample[k])
                result[k] = agg(result.get(k, v), v)
    require(result and result["rss"] > 0, "no memory samples")
    return result


COUNTERS = ("prompt_experts", "prompt_bytes", "decode_experts", "decode_bytes",
            "promotions", "eviction_bytes", "device_copy_bytes", "oversize")


def transfers(before, after):
    result = {k:after[k]-before[k] for k in COUNTERS}
    require(min(result.values()) >= 0, "counter reset within trial")
    return result


def engine_counters(path):
    """Keep process totals (including warm-up) separate from per-call paired DMA."""
    logs = list(path.rglob("engine.log"))
    if not logs:
        return {}
    require(len(logs) == 1, "ambiguous engine log")
    text = logs[0].read_text(errors="replace")
    result = {}
    for pattern, keys in [
        (r"fastmx native control only: temporary_file_bytes=(\d+)", ("oracle_scratch_bytes",)),
        (r"fastmx ready .*? scratch_bytes=(\d+)", ("decode_scratch_bytes",)),
        (r"fastmx compact registered_bytes=(\d+) cold_bytes=(\d+)",
         ("compact_registered_bytes", "cold_slab_bytes")),
        (r"fastmx placement compact=(\d+) displaced=(\d+) stride=(\d+) gpu_extra=(\d+)",
         ("compact_slots", "displaced_slots", "compact_stride", "extra_gpu_bytes")),
        (r"fastmx received ram=(\d+) gpu=(\d+)", ("payload_to_host_bytes", "payload_to_device_bytes")),
        (r"fastmx compact hits=(\d+) exchanges=(\d+) busy=(\d+)", ("compact_hits", "compact_exchanges", "compact_busy")),
        (r"fastmx predicted issued=(\d+) hits=(\d+) wasted=(\d+)", ("predictions", "prediction_hits", "unused_dma_bytes")),
        (r"fastmx compact DMA experts=(\d+) bytes=(\d+)", ("compact_experts", "compact_bytes")),
        (r"fastmx balance experts=(\d+) rows=(\d+) bytes=(\d+)", ("spill_experts", "spill_rows", "spill_bytes")),
    ]:
        match = re.search(pattern, text)
        if match:
            result.update(zip(keys, map(int, match.groups())))
    if "compact_exchanges" in result and "compact_stride" in result:
        result["compact_evicted_bytes"] = result["compact_exchanges"] * result["compact_stride"]
    result["shared_prefix_tokens"] = sum(map(int, re.findall(r"reused (\d+) distant system tokens", text)))
    loans = re.findall(r"fastmx prompt loan bytes=(\d+)", text)
    if loans:
        result["peak_loan_bytes"] = max(map(int, loans))
    return result


def edit_windows(path, boundaries, calls):
    """Use only the line-flushed diagnostic build. Reject a misattributed call."""
    groups = []
    for line in path.read_text().splitlines():
        kind, *data = line.split()
        if kind == "R":
            groups.append(Counter())
        elif kind == "W":
            width, accepted, lookup = map(int, data[:3])
            require(0 <= accepted < width <= 16 and lookup in (0, 1), "invalid draft window")
            group = groups[-1]
            group.update(windows=1, offered=width-1, accepted=accepted, selected=lookup,
                         suffix_offered=lookup*(width-1), suffix_accepted=lookup*accepted)
        elif kind == "K":
            groups[-1]["skipped_launches"] += 1
        else:
            raise ValueError("unexpected draft log")
    require(len(groups) == len(boundaries), "draft request count")
    stats = {}
    for row, counts in zip(boundaries, groups):
        name = row["name"]
        if name.startswith("edit."):
            ref = calls[name]
            require((counts["offered"], counts["accepted"]) == (ref["drafts"], ref["accepted"]),
                    "window counts disagree with API, use the flushed diagnostic build")
            stats[name] = dict(counts)
    return stats


def summarize(path):
    events = [json.loads(line) for line in path.with_suffix(".log").read_text().splitlines() if line.startswith("{")]
    require(events[-1]["event"] == "complete" and events[-1]["disk_bytes"] == 0, "incomplete run")
    boundaries = [e for e in events if e["event"] == "boundary"]
    require(len(boundaries) >= 2 and boundaries[0]["name"] == "warm", "missing warm boundary")
    start, end = boundaries[0]["time"], boundaries[-1]["time"]
    require(any(e["event"] == "direct_warm" and e["time"] <= start and e["disk_bytes"] == 0
                for e in events), "missing warm-up after direct handoff")
    launch = next(e for e in events if e["event"] == "launch")
    argv, env = launch["argv"], launch["fastmx"]
    config = {k:int(argv[argv.index("--"+k)+1]) if "--"+k in argv else 0
              for k in ("spec", "suffix-draft", "max-context", "conversation-cache-mib")}
    config.update({k:int(env.get("FASTMX_"+k.upper(), 0)) for k in ("kernel", "stage", "tile", "chunk")})
    archive = next((e for e in events if e["event"] == "archive"), None)
    if archive:
        config.update(generation=archive["index"].rsplit("#", 1)[1],
                      host_pool_bytes=archive["ram_bytes"], device_pool_bytes=archive["gpu_bytes"])
    config.update(adaptive="--reproducible" not in argv, swap_threshold=float(env.get("FASTMX_SWAP_THRESHOLD", 2)),
                  mode="oracle" if "FASTMX_ORACLE" in env else "packed",
                  trace="FASTMX_TRACE" in env, profile="FASTMX_PROFILE" in env)
    summary = dict(run=path.name, engine=launch["sha256"], config=config, disk_bytes=events[-1]["disk_bytes"],
                   serving_bytes=memory(path/"memory.csv", start, end))
    process = engine_counters(path)
    if process:
        summary["process"] = process
    require(not process.get("oracle_scratch_bytes") or config["mode"] == "oracle", "non-native scratch")
    if "FASTMX_LARGE_ORACLE" in env:
        require("oracle_scratch_bytes" in process or "decode_scratch_bytes" in process, "missing native log")
    for e in events:
        if e["event"] == "resume_check":
            summary["resume_check"] = dict(request=e["request"], chunks=" ".join(map(str, e["chunks"])),
                                           top5_sha256=e["digest"], flagged=bool(e["issues"]))
    if "promotions" in boundaries[0]:
        summary["transfers"] = transfers(boundaries[0], boundaries[-1])
    if (path/"workload").is_dir():
        result = json.loads((path/"workload/result.json").read_bytes())
        calls = result["calls"]
        require([c["name"] for c in calls] == result["expected"], "missing calls")
        require([b["name"] for b in boundaries[1:] if b["name"] != "vision"] == result["expected"],
                "missing or extra call boundaries")
        summary.update(plan=result["plan_sha256"], order=result["order"], elapsed_s=result["elapsed_s"],
                       generated=sum(c["generated"] for c in calls),
                       decode_s=round(sum(c["decode_ms"] for c in calls)/1000, 4),
                       prefill_s=round(sum(c["prefill_ms"] for c in calls)/1000, 4),
                       decode_tps=round(1000*sum(c["generated"] for c in calls)/sum(c["decode_ms"] for c in calls), 3))
        keys = ("prompt", "cached", "generated", "first_visible_ms", "tool_ready_ms", "total_ms", "prefill_ms",
                "decode_ms", "prefill_tps", "decode_tps", "p95_token_delivery_ms", "delivered_positions",
                "drafts", "accepted", "issues")
        summary["calls"] = {c["name"]:{k:c[k] for k in keys if k in c and c[k] is not None} for c in calls}
        if "transfers" in summary:
            for first, last in zip(boundaries, boundaries[1:]):
                moved = transfers(first, last)
                if last["name"] == "vision":
                    summary["vision_transfers"] = moved
                else:
                    summary["calls"][last["name"]].update(moved)
        if (path/"layers.csv").exists() and (path/"draft.log").exists():
            summary["edit_windows"] = edit_windows(path/"draft.log", boundaries, summary["calls"])
    fixtures = [e for e in events if e["event"] == "fixture"]
    if fixtures:
        summary["fixture_positions"] = {e["name"]:e["rows"] for e in fixtures}
        if "resume_check" in summary:
            require(len(fixtures) == 1 and fixtures[0]["name"] == "resume.read", "expected one lookup")
            timings = fixtures[0]["timings"]
            summary["resume_check"].update(prompt=timings["prompt_n"], prefill_tps=timings["prompt_per_second"])
        if any(e["matched"] for e in fixtures):
            require(all(e["matched"] for e in fixtures), "partial fixture comparison")
            summary["matched_reference"] = True
        if "vision" in summary["fixture_positions"]:
            require(json.loads((path/"vision.json").read_bytes())["answer"].strip() == "Red", "vision check")
            summary["vision_pass"] = True
        mixed = [e for e in fixtures if e["name"] in ("code", "prose", "reason", "structured")]
        if len(mixed) == 4 and "FASTMX_ORACLE" not in env:
            summary["mixed_tps"] = round(1000*sum(e["timings"]["predicted_n"] for e in mixed) /
                                         sum(e["timings"]["predicted_ms"] for e in mixed), 3)
            summary["mixed_p95_ms"] = {e["name"]:round(e["p95_token_delivery_ms"], 3) for e in mixed}
            summary["fixture_tps"] = {e["name"]:e["timings"]["predicted_per_second"] for e in mixed}
            summary["fixture_first_ms"] = {
                e["name"]:round(1000*json.loads((path/(e["name"]+".json")).read_bytes())["first_content_s"], 3)
                for e in mixed if not e["timings"]["cache_n"]}
    return summary


def write_metrics(paths, directory):
    runs, calls = [], []
    for path in paths:
        result = summarize(path)
        name = result["run"]
        for key, row in result.pop("calls", {}).items():
            row["issues"] = " | ".join(row["issues"])
            calls.append(dict(run=name, call=key, **row))
        flat = {}
        for key, value in result.items():
            if isinstance(value, dict):
                for field, column in value.items():
                    if isinstance(column, dict):
                        for k, v in column.items():
                            flat[f"{field}_{k}"] = v
                    else:
                        flat[f"{key}_{field}"] = column
            else:
                flat[key] = value
        runs.append(flat)
    for stem, data in (("runs", runs), ("calls", calls)):
        if not data:
            continue
        keys = dict.fromkeys(k for row in data for k in row)
        with (directory/f"longctx_{stem}.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs="+", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--layers", type=Path, help="write layer averages for a pair of diagnostic runs")
    mode.add_argument("--tables", type=Path, help="directory for aggregate run and call CSVs")
    args = cli.parse_args()
    if args.layers:
        per_layer(args.paths, args.layers)
    elif args.tables:
        write_metrics(args.paths, args.tables)
    else:
        print(json.dumps([summarize(path) for path in args.paths], indent=2))
