"""Pair only identical requests. Omission is arithmetic on recorded rows, never a new run."""


def paired(a, b, switching):
    if a["plan_sha256"] != b["plan_sha256"]:
        raise ValueError("plans differ, run both configurations with the same plan file")
    if ((switching and (a["order"], b["order"]) != ("together", "switched")) or
            (not switching and a["order"] != b["order"])):
        raise ValueError("for an order comparison use --switch with together first, switched second")
    for run in (a, b):
        names = [r["name"] for r in run["calls"]]
        if (run["status"] not in ("complete", "flagged") or not names or
                names != run["expected"] or len(set(names)) != len(names)):
            raise ValueError("incomplete or duplicated calls")
    if (sorted(a["expected"]) != sorted(b["expected"]) or
            not switching and a["expected"] != b["expected"]):
        raise ValueError("request sequence mismatch")
    right = {row["name"]: row for row in b["calls"]}
    pairs = [(r, right[r["name"]]) for r in a["calls"]]
    if any(x["request_sha256"] != y["request_sha256"] or x["prompt"] != y["prompt"] for x, y in pairs):
        raise ValueError("request or rendered prompt length changed")
    if switching:
        if a["suite"] != "routine" or a["label"] != b["label"] or "resume.return" not in right:
            raise ValueError("switch comparison requires the same build and full routine")
        pairs = [(x, y) for x, y in pairs if x["name"] == "resume.return"]
    return pairs


def saving(pairs):
    old = sum(a["total_ms"] for a, _ in pairs)
    new = sum(b["total_ms"] for _, b in pairs)
    return 100 * (old - new) / old


def compare(a, b, minimum=5, switching=False):
    pairs = paired(a, b, switching)
    tokens = any("delivered_positions" in r for pair in pairs for r in pair)
    gap = "p95_token_delivery_ms" if tokens else "p95_chunk_ms"
    column = "tok p95" if tokens else "p95 gap"
    print("Candidate minus baseline, milliseconds. Negative means less waiting.")
    print(f"call              text     tool     total   prefill    decode   cached   output  {column}  reply")
    regressions = []
    for x, y in pairs:
        def delta(k):
            return "-" if None in (x.get(k), y.get(k)) else f"{y[k]-x[k]:+.1f}"
        same = x["answer_sha256"] == y["answer_sha256"]
        print(f"{x['name']:14} {delta('first_visible_ms'):>7} {delta('tool_ready_ms'):>8} "
              f"{delta('total_ms'):>9} {delta('prefill_ms'):>9} {delta('decode_ms'):>9} "
              f"{y['cached']-x['cached']:+8} {y['generated']-x['generated']:+8}"
              f" {delta(gap):>8}  {'same' if same else 'changed'}")
        if x["name"].startswith("chat."):
            if any(x[k] and y[k] and y[k] > x[k]*(1+minimum/100)
                   for k in ("first_visible_ms", "total_ms")):
                regressions.append(x["name"])

    families = sorted({x["name"].split(".")[0] for x, _ in pairs})
    saved = saving(pairs)
    omitted = {f: saving([(x, y) for x, y in pairs if x["name"].split(".")[0] != f])
               for f in families if len(families) > 1}
    print(f"Elapsed request time saved {saved:+.1f}%")
    if omitted:
        print("Omitting each conversation  " + "  ".join(f"{k} {v:+.1f}%" for k, v in omitted.items()))
    changed = any(x["answer_sha256"] != y["answer_sha256"] for x, y in pairs)
    if a["status"] != "complete" or b["status"] != "complete":
        advice = "Review failed checks before interpreting speed."
    elif a["calls"][0]["cached"] != b["calls"][0]["cached"]:
        advice = "Opening cache state differs. Check the starting conditions."
    elif switching and changed:
        advice = "The return reply changed. Review it before attributing time to the switch."
    elif switching:
        advice = "Return after the web exchange compared with the uninterrupted return."
    elif regressions:
        advice = "Inspect slower opening waits in " + ", ".join(regressions) + "."
    elif omitted and min([saved, *omitted.values()]) < 0 < max([saved, *omitted.values()]):
        advice = "The direction changes without one conversation. No general winner."
    elif len(families) == 1:
        advice = "Targeted check only. No cross-conversation inference."
    elif saved < minimum:
        advice = "Stop here unless a specific latency or memory result matters."
    elif any(x["generated"] != y["generated"] for x, y in pairs):
        advice = "Output lengths differ. Check the replies and decode rates before attributing a speedup."
    elif changed:
        advice = "Replies changed at the same output lengths. Check their quality before attributing a speedup."
    elif any(v < minimum for v in omitted.values()):
        advice = "One conversation drives the material gain. Check that workload separately."
    elif a["split"] == "holdout":
        advice = "Gain survives this holdout. Check output changes and foreground waits."
    else:
        advice = "Promising screen. Use one fresh holdout pair if the decision depends on it."
    print(advice)
    return saved, omitted, advice
