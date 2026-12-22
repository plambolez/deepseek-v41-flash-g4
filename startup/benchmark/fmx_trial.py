"""Follow a fresh streamed startup through direct Engram and optional native replay."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def check_slot(project):
    raw = subprocess.check_output(["gcloud", "compute", "instances", "list", "--project=" + project,
                                   "--format=json(name,machineType,status,labels)"], text=True, timeout=60)
    for row in json.loads(raw):
        if (row["machineType"].split("/")[-1].startswith("g4-")
                and row["status"] not in ("TERMINATED", "SUSPENDED")):
            raise RuntimeError(f"G4 already in use: {row['name']} ({row['status']})")


def events(trace):
    lines = (trace.path / "watch.log").read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.startswith("{") and line.endswith("\n")]


def wait(trace, name, deadline, oracle=False):
    while time.monotonic() < deadline:
        for event in events(trace):
            if event["event"] == name and event.get("oracle", False) == oracle:
                return event
        time.sleep(0.25)
    raise TimeoutError(f"no {name} event")


def compare(reference, actual):
    for field in ("answer", "finish", "probabilities"):
        if actual[field] != reference[field]:
            raise ValueError(f"native parity mismatch in {field}")
    rows = actual["probabilities"]
    if not rows or any(len(row["top_logprobs"]) != 5 for row in rows):
        raise ValueError("missing returned probability rows")
    return len(rows)


def check_row(vm, rows, workloads, resident):
    """Make sure a successful smoke test did not silently fall back to another profile."""
    events = {r["event"]: r for r in rows if not r.get("oracle")}
    plan = events["expert_plan"]
    profile = events["server_start"]
    spec = 0 if vm.plain else 8
    expected = dict(spec=spec, FASTMX_KERNEL="3", FASTMX_CHUNK="1024",
                    FASTMX_STAGE="4", FASTMX_WINDOW=str(spec or 1))
    if spec:
        expected["FASTMX_TILE"] = "16"
        ready = events["draft_ready"]
        if (ready["bytes"] != 7959266880 or
                ready["sha256"] != "03a636bcf6e3f46a44e8aa74036bea8dd9b727f4b2ad815bd319e79413c849fc" or
                ready["uptime_s"] > events["metadata_dense_ready"]["uptime_s"]):
            raise ValueError("unexpected DSpark staging")
    elif "draft_ready" in events:
        raise ValueError("unexpected DSpark in plain mode")
    if (any(profile.get(k) != v for k, v in expected.items()) or
            plan["generation"] != int(vm.fmx.rsplit("#", 1)[1])):
        raise ValueError("wrong row launch profile or archive")
    if plan["stride"]:
        # Whole paired slots displaced by the compact experts live in pinned RAM.
        pinned = plan["cold_bytes"] + plan["host_padding"] + (344 if spec else 176) * plan["stride"]
        if events["expert_stream_ready"]["registered_bytes"] != pinned:
            raise ValueError("unexpected row placement or incomplete registration")
    timings = [resident[case[0]]["timings"] for case in workloads]
    tokens = sum(t["predicted_n"] for t in timings)
    elapsed = sum(t["predicted_ms"] for t in timings)
    drafts = sum(t.get("draft_n", 0) for t in timings)
    accepted = sum(t.get("draft_n_accepted", 0) for t in timings)
    if (spec and not 0 < accepted <= drafts) or (not spec and (drafts or accepted)):
        raise ValueError("unexpected draft counters")
    return dict(spec=spec, tokens=tokens, decode_ms=round(elapsed, 3),
                tokens_s=round(1000 * tokens / elapsed, 3), drafts=drafts, accepted=accepted)


def follow(vm, port, result, deadline):
    # Reuse the public parity fixtures and stream parser without changing
    # the separate workload runner. The cold answer is the first fixture.
    sys.path.insert(0, str(ROOT))
    try:
        from quant.fast.run import MIXED, SHORT, answer, vision_case
    finally:
        sys.path.pop(0)
    trace = vm.trace
    api = f"http://127.0.0.1:{port}"
    workloads = MIXED if vm.verify and vm.row else []
    early = [("early-" + name, text, n) for name, text, n in workloads] if vm.early else []
    cases = [*SHORT[:2], *early, *SHORT[2:], *workloads, ("vision", vision_case(), 16)]
    resident = {}
    if vm.verify:
        if result["answer"].strip() != "42":
            raise ValueError("arithmetic smoke failed")
        resident["arithmetic"] = dict(answer=result["answer"], finish=result["finish_reason"],
                                      probabilities=result.pop("probabilities"))
        trace.save("resident-arithmetic.json", resident["arithmetic"])

    def request(case, native=False):
        name, prompt, cap = case
        raw = answer(api, prompt, cap)
        mode = "native" if native else "resident"
        trace.save(f"{mode}-{name}.json", raw)
        if name == "count" and list(map(int, re.findall(r"\d+", raw["answer"]))) != list(range(1, 13)):
            raise ValueError("count smoke failed")
        if name == "vision" and raw["answer"].strip().lower().rstrip(".") != "red":
            raise ValueError("vision smoke failed")
        trace.mark("fixture", mode=mode, name=name, positions=raw["rows"],
                   first_content_s=raw["first_content_s"], p95_gap_ms=raw["p95_chunk_ms"],
                   max_gap_s=max((b-a for a, b in zip(raw["times"], raw["times"][1:])), default=0))
        return raw

    resident["count"] = request(cases[1])
    for case in early:
        resident[case[0]] = request(case)
    if early:
        finished_ms = time.time_ns() // 1_000_000
        result["early_decode"] = check_row(vm, events(trace), early, resident)
        trace.mark("early_decode", **result["early_decode"])
    ready = wait(trace, "engram_ready", deadline)
    if early and finished_ms >= ready["unix_ms"]:
        raise ValueError("early decode crossed the Engram handoff")
    resident["slice"] = request(SHORT[2])
    direct = wait(trace, "engram_direct", deadline)
    if not direct["remote"] or direct["uptime_s"] < ready["uptime_s"]:
        raise ValueError("foreground misses or handoff not observed")
    trace.mark("direct_observed", remote=direct["remote"], local=direct["local"])
    if vm.verify:
        for case in cases[len(SHORT)+len(early):]:
            resident[case[0]] = request(case)
        if vm.row:
            result["decode"] = check_row(vm, events(trace), workloads, resident)
            trace.mark("decode", **result["decode"])
        vm.command(vm.ssh + ["--command=sudo -n -u ds41 touch /mnt/ds41/models/start-oracle"])
        wait(trace, "loaded", deadline, oracle=True)
        matched = {case[0]: compare(resident[case[0]], request(case, True)) for case in cases}
        result["native_parity"] = matched
        trace.mark("parity", **matched)

    rows = events(trace)
    def mark(name):
        return next(r for r in rows if r["event"] == name)
    start = mark("fmx_start")["uptime_s"]
    for name in ("expert_plan", "expert_stream_ready", "loaded", "engram_ready"):
        if mark(name)["disk_bytes"] != 0:
            raise ValueError("expert disk spill")
    cutoff = mark("resident_stopped")["uptime_s"] if vm.verify else rows[-1]["uptime_s"]
    peak = [r for r in rows if r["event"] == "memory" and r["uptime_s"] <= cutoff][-1]
    result.update(guest_load_s=mark("loaded")["uptime_s"] - start,
                  engine_load_s=mark("loaded")["uptime_s"] - mark("server_start")["uptime_s"],
                  engram_ready_s=ready["uptime_s"] - start, engram_direct_s=direct["uptime_s"] - start,
                  expert=mark("expert_stream_ready"), memory=peak,
                  provisioning_s=trace.marks["create_returned"] - trace.marks["create_requested"])
