"""Check returned choices, route agreement, file observations and diagnostic samples."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from measure import TAGS, check, summary

EARLY = ("control01", "resident01", "exact01", "workers01", "exactworkers01", "prepared02")


def trial(path):
    events = list(map(json.loads, path.read_text().splitlines()))
    first, last = events[0], events[-1]
    check(
        first["event"] == "start" and last["event"] == "complete" and first["mode"] == last["mode"],
        "incomplete trial",
    )
    (loaded,) = (r for r in events if r["event"] == "loaded")
    replies = [r for r in events if r["event"] == "response"]
    check([r["i"] for r in replies] == [0, 1, 2], "incomplete fixtures")
    check([r["rows"] for r in replies] == [1, 34, 4], "unexpected completion length")
    check(
        all(r["finish"] == "stop" and r["timings"]["cache_n"] == 0 for r in replies),
        "abnormal termination or prefix reuse",
    )
    details = {
        "mode": first["mode"],
        "load_s": round(loaded["time"] - first["time"], 3),
        "prompt_ms": [r["timings"]["prompt_ms"] for r in replies],
        "counting_predicted_ms": replies[1]["timings"]["predicted_ms"],
        "counting_reported_tps": replies[1]["timings"]["predicted_per_second"],
        "min_available_gib": round(
            min(r["available_kib"] for r in events if "available_kib" in r) / 2**20, 4
        ),
        "min_free_vram_mib": min(r["free_vram_mib"] for r in replies),
    }
    if "raid_read_bytes" in loaded:
        details["raid_read_bytes"] = replies[-1]["raid_read_bytes"] - loaded["raid_read_bytes"]
    if first["mode"] == "prepared":
        for tag in ("watched", "observed"):
            (row,) = (r for r in events if r["event"] == tag)
            check(
                row["files"] == 41
                and row["events"] == []
                and row["host_pages"] == 0
                and row["native_pages"] == 0,
                "observed expert file activity",
            )
        details["watched_files"] = 41
    return [(r["answer"], r["digest"]) for r in replies], details


def instruction_samples(root):
    # These boundaries apply only to the specific disassembly sampled live.
    asm = (root / "decode.asm").read_text().splitlines()
    base = int(asm[0].split()[0], 16)
    code = {int(s.split(":")[0], 16) - base: s for s in asm[1:] if ":" in s}
    for pc, op in (
        (0x26B, "vpgatherdd"),
        (0x2DB, "vpgatherdd"),
        (0x2C1, "vpexpandw"),
        (0x322, "vpexpandw"),
        (0x34B, "j"),
    ):
        check(op in code[pc], "decoder build differs")
    hist = Counter()
    for line in (root / "annotated.txt").read_text().splitlines():
        m = re.search(r"trial::Encoded::decode.*\+0x([0-9a-f]+)", line)
        if m:
            hist[int(m[1], 16)] += 1
    check(sum(hist.values()) > 5000, "insufficient instruction samples")
    return {
        "decoder_samples": sum(hist.values()),
        "state_update_and_refill_region": sum(v for k, v in hist.items() if 0x26B <= k <= 0x342),
        "loop_total": sum(v for k, v in hist.items() if 0x230 <= k < 0x390),
    }


def report(root):
    traces = root / "traces"
    out = summary(traces)
    out["instruction_sampling"] = instruction_samples(traces / "diag02")
    trials = out["runs"] = {}
    reference = None
    native_choices = []
    for i in range(3):
        response = json.loads((traces / "control01" / f"{i}.json").read_text())
        native_choices.append(response["choices"][0])
    for name in (*EARLY, *TAGS):
        path = (traces if name in TAGS else root) / (name + ".jsonl")
        replies, details = trial(path)
        if reference is None:
            reference = replies
        check(replies == reference, "choice or top logprob digest mismatch in " + name)
        for i, (text, digest) in enumerate(replies):
            choice = json.loads((traces / name / f"{i}.json").read_text())["choices"][0]
            rows = choice["logprobs"]["content"]
            check(
                choice == native_choices[i] and choice["message"]["content"] == text,
                "stored response disagrees with control",
            )
            check(
                len(rows) == (1, 34, 4)[i] and all(len(r["top_logprobs"]) == 5 for r in rows),
                "missing returned top-five choices",
            )
            check(
                hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == digest,
                "stored response digest mismatch",
            )
        trials[name] = details
    out["reference_logprob_sha256"] = [d for _, d in reference]
    out["identical_returned_positions_per_run"] = 39
    check(
        sorted(re.findall(r"^(\d\d): OK$", (traces / "exact-verify.log").read_text(), re.MULTILINE))
        == [f"{i:02}" for i in range(40)],
        "incomplete cross-machine archive verification",
    )
    out["matching_layer_hashes"] = 40
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    print(json.dumps(report(parser.parse_args().run_directory), indent=2))
