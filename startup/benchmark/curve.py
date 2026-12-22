"""Measure delivered positions from the first request through the Engram handoff."""
import argparse
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import subprocess
import time

PROMPTS = [
    "Write a detailed chapter on designing and implementing an embedded database in Python. Cover storage, indexes, transactions, error recovery, concurrency, and testing. Include runnable code and explain the design tradeoffs for each component. Aim for 4,000 words.",
    "Teach me to build a simple compiler in Python from scratch. Give a complete implementation with nested functions, a parser, a type checker, bytecode, an interpreter, example programs and a test suite. Explain the tradeoffs in detail as you go.",
    "Design a distributed job queue. Explain the data model, delivery guarantees, retry policy and testing in depth. Provide working Python code and an example client, with detailed explanations. Include a section on operational pitfalls.",
    "Describe the geography, history and ecology of the major river systems of South America. Walk me through the principal tributaries, including an evaluation of how people have used each river. Give a detailed field guide.",
]


def events(path):
    return [json.loads(l) for l in path.read_text().splitlines(keepends=True)
            if l.startswith("{") and l.endswith("\n")]


def summary(deliveries, ready, wall):
    # All stalls count, starting before the first POST. Keep the final partial
    # interval separate and exclude every position received after the handoff.
    n = sum(t < ready for t in deliveries)
    if not 0 < ready <= 300 or not n or deliveries[-1] < ready+15:
        raise ValueError("incomplete delivery interval")
    direct = sum(ready+1 <= t < ready+15 for t in deliveries)
    intervals = []
    for lo in range(0, int(ready)+1, 10):
        hi = min(lo+10, ready)
        if lo < hi:
            count = sum(lo <= t < hi for t in deliveries)
            intervals.append(dict(start_s=lo, end_s=hi, positions=count, tokens_s=count/(hi-lo)))
    milestones = {str(k): deliveries[k-1] for k in (1, 1000, 3000, 5000) if len(deliveries) >= k}
    return dict(ready_s=ready, delivered=n, mean=n/ready, warm=direct/14, milestones_s=milestones,
                first_s=deliveries[0], unix_s=wall, intervals=intervals)


def measure(path, port):
    now = time.monotonic
    start = now()
    wall = time.time()
    last, seen, t_next, ready = start, 0, start+10, None
    check_at = start
    peak = 0
    deliveries = []
    with (path / "arrivals.jsonl").open("x") as log:
        def save(event, at=None, **fields):
            elapsed = (now() if at is None else at) - start
            print(json.dumps(dict(event=event, elapsed=elapsed, **fields)), file=log, flush=True)

        save("start", unix_s=wall)
        for i, prompt in enumerate(PROMPTS):
            body = dict(model="ds41", temperature=0, reasoning_effort="none", max_tokens=8192,
                        stream=True, stream_options={"include_usage": True}, logprobs=True, top_logprobs=0,
                        messages=[dict(role="user", content=prompt)])
            save("post", index=i)
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=220)) as c:
                c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                with c.getresponse() as r:
                    if r.status != 200:
                        raise ValueError(f"HTTP {r.status}")
                    for line in r:
                        if not line.startswith(b"data:"):
                            continue
                        chunk = line[5:].strip()
                        if chunk == b"[DONE]":
                            break
                        data = json.loads(chunk)
                        if data.get("error"):
                            raise RuntimeError("completion failed")
                        if data.get("usage"):
                            save("usage", usage=data["usage"], timings=data.get("timings"))
                        for choice in data["choices"]:
                            tokens = (choice.get("logprobs") or {}).get("content") or []
                            if not tokens:
                                continue
                            at = now()
                            if not deliveries:
                                print("First position", round(at-start, 3), flush=True)
                            else:
                                peak = max(peak, at-last)
                            last = at
                            deliveries.extend([at-start]*len(tokens))
                            save("delivery", at=at, count=len(tokens))
                            while at >= t_next:
                                t = t_next - start
                                n = sum(v < t for v in deliveries)
                                print(f"{t:.0f}s  {(n-seen)/10:.2f} tok/s  avg {n/t:.2f}  peak gap {peak:.3f}s",
                                      flush=True)
                                t_next += 10
                                seen, peak = n, 0
                            if ready is None and at >= check_at:
                                check_at = at + 0.5
                                ready = next((e["unix_ms"]/1000-wall for e in events(path/"watch.log")
                                              if e["event"] == "engram_ready"), None)
                            if ready is not None and at-start > ready+15 and len(deliveries) >= 5000:
                                result = summary(deliveries, ready, wall)
                                save("summary", **result)
                                print(json.dumps(result, indent=2), flush=True)
                                return
                            if at-start > 330:
                                raise TimeoutError("no handoff")
    raise ValueError("workload ended before handoff")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--fmx-index")
    args = parser.parse_args()
    path = args.output.resolve()
    if any((p / ".git").exists() for p in (path, *path.parents)):
        parser.error("keep run output outside the checkout")
    if path.exists():
        parser.error("choose a new run directory")
    os.umask(0o077)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(Path(__file__).resolve().parents[1] / "serve"),
               "--port", str(port), "--output", str(path), "--timeout", "780"]
    if args.image:
        command += ["--image", args.image]
    if args.fmx_index:
        command += ["--fmx-index", args.fmx_index]
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    with path.with_suffix(".stderr").open("x") as err:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                if not selector.select(timeout=810):
                    raise TimeoutError("API did not start")
            msg = proc.stdout.readline()
            if f"127.0.0.1:{port}/v1" not in msg:
                raise RuntimeError("endpoint not ready")
            print(msg, flush=True)
            measure(path, port)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            code = proc.wait(timeout=310)
        if code:
            raise RuntimeError(f"server controller exited with status {code}, check {path.with_suffix('.stderr')}")
        if events(path/"timeline.jsonl")[-1]["event"] != "deleted":
            raise RuntimeError("unconfirmed cleanup")


if __name__ == "__main__":
    main()
