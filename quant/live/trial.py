"""Private, loopback-only short-prompt integration probe on an isolated G4."""

import hashlib
import json
import os
import re
import signal
import subprocess as sp
import sys
import time
from pathlib import Path

import requests

ROOT = Path("/mnt/ds41")
PACK = ROOT / "reference/DeepSeek-V4.1-Flash-1214-01.basalt"
API = "http://127.0.0.1:18213"
PROMPTS = [
    "Reply with only the result of 17 + 25.",
    "Count from 1 to 12 in order, comma separated. No introduction or extra text.",
    "Write one Python expression that reverses a list named items. No Markdown.",
]


def emit(event, **details):
    print(json.dumps({"event": event, "time": time.time(), **details}), flush=True)


def memory():
    available = int(
        next(
            l.split()[1]
            for l in Path("/proc/meminfo").read_text().splitlines()
            if l.startswith("MemAvailable:")
        )
    )
    free = sp.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    )
    dev = ROOT.stat().st_dev
    stats = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/stat")
    sectors = int(stats.read_text().split()[2])
    return {
        "available_kib": available,
        "free_vram_mib": int(free.strip()),
        "raid_read_bytes": sectors * 512,
    }


def run(mode, tag):
    if mode not in ("control", "resident", "exact", "prepared", "oracle"):
        raise ValueError(mode)
    if not re.fullmatch(r"[a-z0-9-]+", tag):
        raise ValueError("use a new guest-local run name")
    pack = ROOT / "prepared-exact" / PACK.name if mode == "prepared" else PACK
    if not (pack.parent / "complete").exists():
        raise ValueError("pack incomplete")
    home = ROOT / tag
    home.mkdir(mode=0o700)
    env = dict(
        os.environ,
        HOME=str(home),
        OMP_WAIT_POLICY="PASSIVE",
        MALLOC_MMAP_THRESHOLD_="131072",
        OMP_DYNAMIC="FALSE",
        PYTHONUNBUFFERED="1",
    )
    for key in ("MX_PUBLIC_CAPTURE", "MX_TABLES", "MX_KEEP_ZERO_SIGN", "MX_ARCHIVE", "MX_ROUTES"):
        env.pop(key, None)
    if mode == "oracle":
        if not env.get("MX_WORKERS") or not Path(env.get("MX_NATIVE_SET", "")).is_file():
            raise ValueError("oracle needs a previous trace and the worker overlay")
    else:
        env.pop("MX_NATIVE_SET", None)
    if env.get("MX_WORKERS"):
        for name in ("native_expert", "pool"):
            if "qtest::compressed" not in Path(f"/opt/basalt/src/kernels/cpu/{name}.cpp").read_text():
                raise ValueError("install both workers.py and pool.py before testing worker handles")
    if env.get("MX_TIMING"):
        env["MX_TIMING"] = str(home / "timing.csv")
        env["MX_ROUTES"] = str(home / "routes.txt")
    if mode != "control":
        env["MX_PUBLIC_CAPTURE"] = str(home / "public-activations.bin")
        env["MX_TABLES"] = str(Path(__file__).resolve().parents[1] / "results" / "contexts.txt")
    if mode in ("exact", "prepared"):
        env["MX_KEEP_ZERO_SIGN"] = "1"
    if mode == "prepared":
        if (pack.parent / "complete").read_text().strip() != "exact":
            raise ValueError("expected checksummed exact shards")
        env["MX_ARCHIVE"] = str(pack.parent)
    cmd = [
        "bin/basalt",
        "serve",
        str(pack),
        "--alias",
        "ds41",
        "--host",
        "127.0.0.1",
        "--port",
        "18213",
        "--vision",
        "off",
        "--gpu",
        "0",
        "--max-context",
        "131072",
        "--kv",
        "fp8",
        "--max-running",
        "1",
        "--spec",
        "0",
        "--diag-tier-frozen",
        "--diag-tier-ram",
        "0",
        "--diag-tier-vram",
        "114",
    ]
    watch = None
    emit(
        "start",
        mode=mode,
        workers=bool(env.get("MX_WORKERS")),
        timed=bool(env.get("MX_TIMING")),
        aligned=bool(env.get("MX_ALIGNED")),
        batch=bool(env.get("MX_BATCH")),
        even=bool(env.get("MX_EVEN")),
        **memory(),
    )
    with (home / "server.log").open("xb") as log:
        proc = sp.Popen(
            cmd, env=env, cwd="/opt/basalt", stdout=log, stderr=sp.STDOUT, start_new_session=True
        )
    try:
        until = time.monotonic() + 1200
        ping = 0
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            if time.monotonic() > ping:
                emit("loading", **memory())
                ping = time.monotonic() + 20
            try:
                status = requests.get(API + "/health", timeout=3).json()
                if status.get("loaded"):
                    break
            except requests.RequestException:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("load")
        emit("loaded", **memory())
        if mode == "prepared":
            from observe import ArchiveWatch

            watch = ArchiveWatch(pack)
            emit("watched", **watch.snapshot(), **memory())
        for i, prompt in enumerate(PROMPTS):
            body = {
                "model": "ds41",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 40,
                "reasoning_effort": "none",
                "logprobs": True,
                "top_logprobs": 5,
            }
            start = time.monotonic()
            response = requests.post(API + "/v1/chat/completions", json=body, timeout=420)
            if response.status_code != 200:
                raise RuntimeError(response.text[:1000])
            r = response.json()
            (home / f"{i}.json").write_text(json.dumps(r))
            choice = r["choices"][0]
            probs = choice.get("logprobs", {}).get("content", [])
            if not probs or choice["finish_reason"] != "stop":
                raise ValueError("missing logprobs or abnormal termination")
            emit(
                "response",
                i=i,
                answer=choice["message"]["content"],
                seconds=time.monotonic() - start,
                finish=choice["finish_reason"],
                usage=r.get("usage"),
                timings=r.get("timings"),
                rows=len(probs),
                digest=hashlib.sha256(json.dumps(probs, sort_keys=True).encode()).hexdigest(),
                **memory(),
            )
        if watch:
            emit("observed", **watch.snapshot(), **memory())
        emit("complete", mode=mode)
    finally:
        if watch:
            watch.close()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        print((home / "server.log").read_text()[-2500:], file=sys.stderr)
        for f in home.rglob("engine.log"):
            print(f.read_text()[-3000:], file=sys.stderr)


if __name__ == "__main__":
    run(*sys.argv[1:])
