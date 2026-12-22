"""Private, sequential replay against one loaded Basalt server on loopback."""
import hashlib
import http.client
import json
import math
import re
import signal
import time


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def schedule(plan, together=False):
    f = plan["families"]
    rows = list(f.get("chat", []))
    resume, web = f.get("resume", []), f.get("web", [])
    if together:
        rows.extend(resume + web)
    else:
        rows.extend(resume[:1] + web + resume[1:])
    return rows + f.get("edit", [])


def request(plan, row, model):
    system = plan["systems"][row["name"].split(".")[0]]
    body = dict(model=model, messages=[{"role": "system", "content": system}, *row["messages"]],
                tools=plan["tools"], stream=True, stream_options={"include_usage": True},
                parallel_tool_calls=False, max_tokens=row["limit"], temperature=0, reasoning_effort=plan["effort"])
    if "tool" in row["check"]:
        body["tool_choice"] = {"type": "function", "function": {"name": row["check"]["tool"]}}
    return body


def issues(check, reply):
    """Cheap structural checks. Never invoke a tool from either the plan or the stream."""
    answer, calls = reply["answer"], reply["calls"]
    if reply["finish"] == "length":
        return ["truncated"]
    if "tool" in check:
        if reply["finish"] != "tool_calls" or len(calls) != 1 or calls[0]["name"] != check["tool"]:
            return ["wrong tool"]
        try:
            args = json.loads(calls[0]["arguments"])
        except ValueError:
            return ["invalid tool JSON"]
        if not isinstance(args, dict):
            return ["invalid tool arguments"]
        if check["tool"] == "web_search":
            q = args.get("query")
            return [] if isinstance(q, str) and q.strip() and set(args) == {"query"} else ["invalid search"]
        if isinstance(args.get("content"), str):
            args["content"] = args["content"].rstrip("\n")
        return [] if args == check["args"] else ["tool argument mismatch"]
    if calls or reply["finish"] != "stop" or not answer.strip():
        return ["expected a text answer"]
    problems = []
    if "answers" in check:
        text = " ".join(answer.replace(check.get("cite", "\x00"), "").casefold().split())
        if not any(re.search(r"(?<!\w)" + re.escape(" ".join(a.casefold().split())) + r"(?!\w)", text)
                   for a in check["answers"]):
            problems.append("missing fact")
    if "cite" in check and check["cite"] not in answer:
        problems.append("missing citation")
    return problems


def collect(lines, started):
    """Read Basalt SSE as lines. Token bursts are one client delivery."""
    usage = timings = finish = reasoning = tool_ready = None
    content, calls, times, tokens = [], {}, [], []

    def now():
        return round((time.monotonic() - started) * 1000, 3)

    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        at = now()
        obj = json.loads(data)
        if obj.get("error"):
            raise ValueError("server error in stream")
        usage = obj.get("usage") or usage
        timings = obj.get("timings") or timings
        for choice in obj["choices"]:
            # Optional logprobs expose delivered positions, including calls
            # whose arguments are buffered until the tool event. Never infer
            # token spacing by dividing a chunk into equal intervals.
            lp = choice.get("logprobs")
            if lp:
                n = len(lp.get("content") or []) + len(lp.get("reasoning_content") or [])
                n += sum(len(call["content"]) for call in lp.get("tool_calls", []))
                tokens.extend([at] * n)
            delta = choice.get("delta") or {}
            s = delta.get("content") or ""
            if s:
                content.append(s)
                if times or s.strip():
                    times.append(at)
            if reasoning is None and (delta.get("reasoning_content") or "").strip():
                reasoning = at
            for part in delta.get("tool_calls") or []:
                fn = part["function"]
                entry = calls.setdefault(part["index"], {"name": "", "arguments": ""})
                entry["name"] += fn.get("name", "")
                entry["arguments"] += fn.get("arguments", "")
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
                if finish == "tool_calls":
                    tool_ready = at
    else:
        raise ValueError("missing stream terminator")
    elapsed = now()
    if not usage or not timings or finish not in ("stop", "length", "tool_calls"):
        raise ValueError("missing usage, timings or normal finish")
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    generated = usage["completion_tokens"]
    thought = usage.get("completion_tokens_details", {}).get("reasoning_tokens")
    if not (0 <= cached <= prompt and generated > 0 and
            timings["cache_n"] == cached and timings["prompt_n"] == prompt - cached and
            timings["predicted_n"] == generated and timings["predicted_ms"] >= 0 and timings["prompt_ms"] >= 0):
        raise ValueError("inconsistent usage and timings")
    reply = dict(answer="".join(content), calls=list(calls.values()), finish=finish)
    gaps = sorted(round(b-a, 3) for a, b in zip(times, times[1:]))
    metrics = dict(total_ms=elapsed, first_visible_ms=times[0] if times else None, first_reasoning_ms=reasoning,
                   tool_ready_ms=tool_ready, p95_chunk_ms=gaps[math.ceil(0.95 * len(gaps))-1] if gaps else None,
                   max_chunk_ms=gaps[-1] if gaps else None, prompt=prompt, cached=cached, computed=prompt-cached,
                   generated=generated, reasoning=thought, finish=finish, answer_sha256=digest(reply),
                   prefill_ms=timings["prompt_ms"], decode_ms=timings["predicted_ms"],
                   prefill_tps=timings.get("prompt_per_second"), decode_tps=timings.get("predicted_per_second"),
                   drafts=timings.get("draft_n"), accepted=timings.get("draft_n_accepted"))
    if tokens:
        gaps = sorted(round(b-a, 3) for a, b in zip(tokens, tokens[1:]))
        metrics.update(delivered_positions=len(tokens),
                       p95_token_delivery_ms=gaps[math.ceil(0.95 * len(gaps))-1] if gaps else None)
    return metrics, reply


def status(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/v1/status")
        with conn.getresponse() as r:
            if r.status != 200:
                raise ValueError(f"status returned HTTP {r.status}")
            data = json.load(r)
        if not data.get("loaded") or data.get("asleep"):
            raise ValueError("benchmark requires an already loaded server")
        return {key: data.get(key) for key in ("model", "engine", "started", "context", "concurrency",
                                               "vision", "machine", "activity")}
    finally:
        conn.close()


def stream(port, body, session, timeout):
    payload = encoded(body)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", payload,
                     {"Content-Type": "application/json", "X-Session-Id": session})
        with conn.getresponse() as r:
            if r.status != 200:
                raise ValueError(f"completion returned HTTP {r.status}")
            return collect(r, start)
    finally:
        conn.close()


def timeout(*_):
    raise TimeoutError("workload budget exhausted")


def show(row, token_gaps=False):
    def fmt(key):
        value = row.get(key)
        return "-" if value is None else f"{value:.1f}"
    gap = "p95_token_delivery_ms" if token_gaps else "p95_chunk_ms"
    return (f"{row['name']:14} {row['prompt']:7} {row['cached']:7} {fmt('prefill_tps'):>7} {fmt('first_visible_ms'):>9}"
            f" {fmt('tool_ready_ms'):>9} {fmt('total_ms'):>10} {row['generated']:5}"
            f" {fmt('decode_tps'):>6} {fmt(gap):>7}  {', '.join(row['issues'])}")


def run(plan, output, port, label, budget, together, *, token_gaps=False, after_call=None):
    steps = schedule(plan, together)
    info = status(port)
    model = info["model"]
    cap = (info["context"] or {}).get("max_positions")
    if cap and any(c["estimated_input"] + c["limit"] + 32 > cap for c in steps):
        raise ValueError(f"plan exceeds {cap} positions including output room")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    order = "together" if together else "switched" if plan["suite"] == "routine" else "targeted"
    report = dict(plan_sha256=digest(plan), seed=plan["seed"], split=plan["split"], suite=plan["suite"],
                  order=order, label=label, budget_s=budget, server=info,
                  expected=[row["name"] for row in steps], calls=[], status="incomplete")
    column = "tok_p95" if token_gaps else "p95_gap"
    print(f"call             input  cached  pp_t/s   text_ms   tool_ms   total_ms   out tg_t/s {column}  checks", flush=True)
    before = signal.signal(signal.SIGALRM, timeout)
    start = time.monotonic()
    try:
        signal.setitimer(signal.ITIMER_REAL, budget)
        with (output / "replies.jsonl").open("xb") as replies:
            for row in steps:
                name = row["name"]
                body = request(plan, row, model)
                if token_gaps:
                    body.update(logprobs=True, top_logprobs=0)
                session = report["plan_sha256"][:16] + "-" + name.split(".")[0]
                result, reply = stream(port, body, session, budget)
                result.update(name=name, request_sha256=digest(body), issues=issues(row["check"], reply))
                replies.write(encoded(dict(name=name, **reply)) + b"\n")
                replies.flush()
                report["calls"].append(result)
                print(show(result, token_gaps), flush=True)
                if after_call:
                    after_call(result)
        report["status"] = "flagged" if any(r["issues"] for r in report["calls"]) else "complete"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
        report["elapsed_s"] = round(time.monotonic()-start, 3)
        (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
