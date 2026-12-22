#!/usr/bin/env python3
"""Measure a fresh service start inside an isolated dev VM. See startup/loader/README.md."""
import contextlib
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from cold import Trace, consume


def received():
    return sum(int(p.read_text()) for p in Path("/sys/class/net").glob("*/statistics/rx_bytes")
               if p.parents[1].name != "lo")


def available_kib():
    info = Path("/proc/meminfo").read_text().splitlines()
    return int(next(row for row in info if row.startswith("MemAvailable:")).split()[1])


def main():
    scratch = Path("/mnt/ds41")
    if os.getuid() == 0 or not scratch.is_mount() or (scratch / "models").exists():
        raise RuntimeError("run as the serving user on freshly mounted, unused scratch")
    work = Path(tempfile.mkdtemp(dir=scratch, prefix="resident-"))
    os.environ.update(HOME=str(work), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    print("Trial:", work, flush=True)
    trace = Trace(work / "client")
    body = dict(model="ds41", max_tokens=64, temperature=0, stream=True,
                stream_options={"include_usage": True}, return_progress=True, reasoning_effort="none",
                messages=[{"role": "user", "content": "Reply with only the result of 17 + 25."}])
    rx0 = received()
    low = float("inf")
    trace.mark("launch")
    # Keep the loader and its write pool in their own group. Killing only the parent
    # leaves workers writing results into closed pipes until systemd reaps them.
    with (work / "service.log").open("w") as log:
        proc = subprocess.Popen(["/opt/ds41/start-serving"], cwd="/opt/basalt",
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while time.monotonic() - trace.start < 600:
                if proc.poll() is not None:
                    raise RuntimeError("service exited")
                low = min(low, available_kib())
                try:
                    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", 8080, timeout=2)) as conn:
                        conn.request("GET", "/health")
                        response = conn.getresponse()
                        state = json.loads(response.read() or b"{}")
                        if response.status == 200 and state.get("loaded") is True and not state.get("loading"):
                            break
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError("service startup timed out")
            trace.mark("loaded", minimum_available_kib=low, rx_bytes=received() - rx0)
            with contextlib.closing(http.client.HTTPConnection("127.0.0.1", 8080, timeout=120)) as conn:
                trace.mark("request_sent")
                conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"chat HTTP {response.status}")
                result = consume(response, trace)
                trace.save("result.json", result)
                if result["answer"].strip() != "42" or result["usage"]["prompt_tokens_details"]["cached_tokens"]:
                    raise RuntimeError("incorrect answer or unexpected prefix reuse")
            print(json.dumps(dict(workers=os.getenv("DS41_RESIDENT_WORKERS"), body_kib=os.getenv("DS41_RESIDENT_BODY_KIB"),
                                  loaded_s=trace.marks["loaded"], minimum_available_kib=low, rx_bytes=received()-rx0,
                                  **result)), flush=True)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            for path in [work / "service.log", *work.glob(".cache/basalt/*/engine.log")]:
                for line in path.read_text(errors="replace").splitlines():
                    if any(key in line for key in ("ds41 resident", "basalt loader:", "expert homes of",
                                                   "'event':", "s1 done", "memory", "failed", "Error")):
                        print(line, flush=True)


if __name__ == "__main__":
    main()
