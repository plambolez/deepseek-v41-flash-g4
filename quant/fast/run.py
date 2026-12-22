"""One loopback trial on a G4 with a local FMX1 archive."""

import argparse
import base64
import struct
import zlib
import ctypes
import hashlib
import http.client
import json
import math
import mmap
import os
import re
import signal
import socket
import subprocess as sp
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

ROOT = Path("/mnt/ds41")
DEFAULT_PACK = ROOT / "reference/DeepSeek-V4.1-Flash-1214-01.basalt"
SHORT = [
    ("arithmetic", "Reply with only the result of 17 + 25.", 40),
    ("count", "Count from 1 to 12 in order, comma separated. No introduction or extra text.", 40),
    ("slice", "Write one Python expression that reverses a list named items. No Markdown.", 40),
]
MIXED = [
    ("code", "Implement an LRU cache in Python using OrderedDict. Include the constructor, get, put and a unit test. Output code only.", 192),
    ("prose", "Explain how glaciers create valleys and lakes in three paragraphs for a science student. Describe one real landscape.", 192),
    ("reason", "A test suite runs 72 tests on 6 identical workers, each test takes 3 seconds. Two workers stop after 12 seconds. Explain how to find the shortest possible remaining time and the total elapsed time.", 192),
    ("structured", "Generate a JSON array with 12 objects. Each object has integer fields n, square, and cube, with n from 1 through 12 in order. Return the array only.", 192),
]
SUITES = {"short": SHORT, "mixed": MIXED, "all": SHORT + MIXED, "count": SHORT[1:2], "long": []}


def emit(event, **details):
    print(json.dumps({"event": event, "time": time.time(), **details}), flush=True)


def memory():
    available = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines()
                         if l.startswith("MemAvailable:")))
    free = sp.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           text=True)
    dev = ROOT.stat().st_dev
    stats = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}/stat")
    return dict(available_kib=available, free_vram_mib=int(free.strip()),
                raid_read_bytes=int(stats.read_text().split()[2]) * 512)


class Watch:
    """Linux-only. Monitor both archive tiers and just the experts of the native file."""

    def __init__(self, path, pack):
        self.lib = lib = ctypes.CDLL(None, use_errno=True)
        lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.c_long]
        lib.mmap.restype = ctypes.c_void_p
        lib.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        lib.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        self.fd = lib.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify")
        self.ranges = []
        for tier in ("cpu", "gpu"):
            for i in range(40):
                file = path / tier / f"{i:02}"
                if lib.inotify_add_watch(self.fd, os.fsencode(file), 3) < 0:
                    raise OSError(ctypes.get_errno(), "watch")
                self.ranges.append((file, 0, file.stat().st_size))
        self.ranges.append((pack, 14680064, 288777830400))
        for file, pos, size in self.ranges:
            with file.open("rb") as f:
                os.posix_fadvise(f.fileno(), pos, size, os.POSIX_FADV_DONTNEED)

    def resident(self, file, pos, size):
        with file.open("rb") as f:
            p = self.lib.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), pos)
        if p == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap")
        try:
            pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            v = (ctypes.c_ubyte * pages)()
            if self.lib.mincore(p, size, v):
                raise OSError(ctypes.get_errno(), "mincore")
            return bytes(v).count(b"\x01")
        finally:
            self.lib.munmap(p, size)

    def observe(self):
        counts = [self.resident(*r) for r in self.ranges]
        try:
            touched = bool(os.read(self.fd, 65536))
        except BlockingIOError:
            touched = False
        return dict(cpu_pages=sum(counts[:40]), gpu_pages=sum(counts[40:80]),
                    native_pages=counts[80], archive_event=touched)


def long_prompt(api, target):
    """Use the guest's own tokenizer to size a complete-record fixture."""
    def measure(prompt):
        body = {"model": "ds41", "messages": [{"role": "user", "content": prompt}], "reasoning_effort": "none"}
        rendered = requests.post(api + "/apply-template", json=body, timeout=10)
        rendered.raise_for_status()
        ids = requests.post(api + "/tokenize", json={"content": rendered.json()["prompt"]}, timeout=10)
        ids.raise_for_status()
        return len(ids.json()["tokens"])

    return sized_prompt(measure, target)


def sized_prompt(measure, target):
    prefix = (
        "Write a standalone Python 3 program to read a CSV of HTTP requests from stdin. "
        "Report the number of successes, error rate and nearest-rank p95 latency per route. "
        "Validate inputs, report bad rows separately and include unit tests for an empty file, "
        "a bad row and the highest latency in this sample. Include a short explanation.\n"
        "request_id,route,status,elapsed_ms\n"
    )
    routes = ("search", "items", "orders", "cart", "index", "events")
    rows = [f"{i + 1},/{routes[(i * 13 + i // 7) % len(routes)]},"
            f"{503 if i % 17 == 3 else 404 if i % 11 == 2 else 200},{7 + (i * 43) % 691}\n"
            for i in range(target // 3)]
    lo, hi = 0, len(rows)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if measure(prefix + "".join(rows[:mid])) <= target:
            lo = mid
        else:
            hi = mid - 1
    if not lo:
        raise ValueError("input target too small for the task")
    return prefix + "".join(rows[:lo])


def gaps_ms(times):
    gaps = sorted((b - a) * 1000 for a, b in zip(times, times[1:]))
    return gaps[math.ceil(0.95 * len(gaps)) - 1] if gaps else None


def collect(lines, t0, logprobs):
    times, token_times, text, rows = [], [], [], []
    finish = usage = timings = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        elapsed = time.monotonic() - t0
        chunk = json.loads(data)
        if chunk.get("error"):
            raise RuntimeError(chunk["error"])
        timings = chunk.get("timings") or timings
        usage = chunk.get("usage") or usage
        for choice in chunk["choices"]:
            s = choice.get("delta", {}).get("content")
            if s:
                times.append(elapsed)
                text.append(s)
            probs = (choice.get("logprobs") or {}).get("content") or []
            rows.extend(probs)
            # All positions delivered in the same event share an arrival
            # time. No estimate of their internal generation times is made.
            token_times.extend([elapsed] * len(probs))
            finish = choice.get("finish_reason") or finish
    else:
        raise RuntimeError("missing stream terminator")
    if not text or not usage or not timings or (logprobs and not rows) or finish not in ("stop", "length"):
        raise RuntimeError(f"incomplete reply: {finish=} {usage=} {timings=} content={len(text)} rows={len(rows)}")
    if logprobs and any(len(p.get("top_logprobs", [])) != 5 for p in rows):
        raise RuntimeError("incomplete top-five log probabilities")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() if rows else None
    meta = dict(seconds=time.monotonic() - t0, first_content_s=times[0], chunks=len(times),
                p95_chunk_ms=gaps_ms(times), p95_token_delivery_ms=gaps_ms(token_times),
                finish=finish, usage=usage, timings=timings, rows=len(rows), digest=digest)
    return dict(answer="".join(text), probabilities=rows, times=times, token_times=token_times, **meta)


def vision_case():
    """Deterministic synthetic red square, with no files or network required."""
    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", 384, 384, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 384) * 384))
           + chunk(b"IEND", b""))
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return [{"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "Name the color of this image. Answer in one word."}]


def answer(api, prompt, cap, logprobs=True):
    body = {"model": "ds41", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": cap, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=5)
    conn = http.client.HTTPConnection(urlsplit(api).netloc, timeout=420)
    t0 = time.monotonic()
    try:
        # HTTP/1.0 SSE. Read full lines so a fixed-size read cannot delay
        # a partial last chunk until the following token arrives.
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(response.read(1000).decode(errors="replace"))
            return collect(response, t0, logprobs)
    finally:
        conn.close()


def run(args):
    if not re.fullmatch(r"[a-z0-9-]+", args.tag):
        raise ValueError("use a new guest-local run name")
    archive = Path(os.environ["FASTMX_DIR"]).resolve(strict=True)
    pack = args.pack.resolve(strict=True)
    if not (archive / "cpu/00").is_file() or not (archive / "gpu/39").is_file():
        raise ValueError("missing archive")
    home = ROOT / args.tag
    home.mkdir(mode=0o700)
    env = dict(os.environ, HOME=str(home), OMP_WAIT_POLICY="PASSIVE", OMP_DYNAMIC="FALSE",
               MALLOC_MMAP_THRESHOLD_="131072", PYTHONUNBUFFERED="1", FASTMX_DIR=str(archive),
               FASTMX_WINDOW=str(max(args.window, args.spec)))
    for k in ("FASTMX_TRACE", "FASTMX_NATIVE", "FASTMX_ORACLE"):
        env.pop(k, None)
    if args.oracle:
        env["FASTMX_ORACLE"] = str(args.oracle.resolve(strict=True))
    if args.native:
        env["FASTMX_NATIVE"] = "1"
    if args.trace:
        env["FASTMX_TRACE"] = str(home / "routes.csv")
    mode = "oracle" if args.oracle else "native" if args.native else "resident"
    io = home / "cold.bin"
    env.pop("FASTMX_IO", None)
    if env.get("FASTMX_COLD") and mode == "resident":
        env["FASTMX_IO"] = str(io)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        port = sock.getsockname()[1]
    api = f"http://127.0.0.1:{port}"
    cmd = ["bin/basalt", "serve", str(pack), "--alias", "ds41", "--host", "127.0.0.1", "--port", str(port),
           "--vision", "dynamic" if args.vision else "off", "--gpu", "0", "--max-context", str(args.context), "--kv", "fp8",
           "--max-running", "1", "--spec", str(args.spec), "--diag-tier-frozen", "--diag-tier-ram", "0",
           "--diag-tier-vram", "6"]
    if args.draft_log:
        cmd.extend(["--draft-log", str(home / "draft.log")])
    if args.reproducible:
        cmd.append("--reproducible")
    if args.workers:
        cmd.extend(["--pool-workers", str(args.workers)])
    if args.spec:
        cmd.extend(["--draft-experts", str(args.draft_experts)])
    emit("start", tag=args.tag, mode=mode, argv=cmd, suite=args.suite, trace=args.trace,
         fastmx={k: v for k, v in env.items() if k.startswith("FASTMX_")}, **memory())
    watch = None
    t0 = time.monotonic()
    with (home / "server.log").open("xb") as log:
        proc = sp.Popen(cmd, cwd="/opt/basalt", env=env, stdout=log, stderr=sp.STDOUT, start_new_session=True)
    try:
        until = t0 + 480
        ping = 0
        while time.monotonic() < until:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            if time.monotonic() >= ping:
                emit("loading", **memory())
                ping = time.monotonic() + 20
            try:
                if requests.get(api + "/health", timeout=3).json().get("loaded"):
                    break
            except requests.RequestException:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("load")
        emit("loaded", seconds=time.monotonic() - t0, **memory())
        if mode == "resident" and not args.no_watch:
            watch = Watch(archive, pack)
            emit("watched", **watch.observe())
        cases = SUITES[args.suite].copy()
        if args.suite == "long" or args.input_target:
            cases.append(("long", long_prompt(api, args.input_target or 1024), 512))
        if args.prefix:
            cases = cases[:args.prefix]
        if args.vision and not args.text_only:
            cases.append(("vision", vision_case(), 16))
        previous = prev_swaps = (0, 0, 0, 0)
        for i, (name, prompt, cap) in enumerate(cases):
            raw = answer(api, prompt, args.limit or cap, not args.no_logprobs)
            (home / f"{name}.json").write_text(json.dumps(raw))
            if args.compare:
                ref = json.loads((args.compare / f"{name}.json").read_text())
                for field in ("answer", "probabilities", "finish"):
                    if raw[field] != ref[field]:
                        raise ValueError(f"{name} mismatch in {field}")
            metrics = {k: v for k, v in raw.items() if k not in ("times", "token_times", "probabilities", "answer")}
            if "FASTMX_IO" in env:
                current = struct.unpack("<4Q", io.read_bytes())
                names = ("prefill_experts", "prefill_bytes", "decode_experts", "decode_bytes")
                metrics["cold"] = {k: a - b for k, a, b in zip(names, current, previous)}
                previous = current
                if env.get("FASTMX_SWAP") == "1":
                    swaps = struct.unpack("<4Q", Path(str(io) + ".swaps").read_bytes())
                    names = ("promotions", "eviction_bytes", "device_copy_bytes", "oversize_hits")
                    metrics["swaps"] = {k: a - b for k, a, b in zip(names, swaps, prev_swaps)}
                    prev_swaps = swaps
            emit("response", i=i, name=name, matched=bool(args.compare), limit=args.limit or cap,
                 prompt_sha256=hashlib.sha256((prompt if isinstance(prompt, str) else json.dumps(prompt)).encode()).hexdigest(),
                 answer_sha256=hashlib.sha256(raw["answer"].encode()).hexdigest(),
                 trace_bytes=(home / "routes.csv").stat().st_size if args.trace else None,
                 **metrics, **memory())
        if watch:
            emit("observed", **watch.observe(), **memory())
        emit("complete", tag=args.tag, mode=mode)
    finally:
        if watch:
            os.close(watch.fd)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=12)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        for f in [home / "server.log", *home.rglob("engine.log")]:
            body = f.read_text(errors="replace")
            print(*(line for line in body.splitlines() if "fastmx ready" in line or "fastmx cold" in line), sep="\n", file=sys.stderr)
            print(body[-3500:], file=sys.stderr)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--suite", choices=SUITES, default="short")
    parser.add_argument("--spec", type=int, choices=[0, 2, 3, 4, 5, 6, 8], default=0)
    parser.add_argument("--draft-experts", type=int, default=32)
    parser.add_argument("--window", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--draft-log", action="store_true", help="enable Basalt window timing diagnostics")
    parser.add_argument("--reproducible", action="store_true", help="use fixed draft policy costs for parity trials")
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--limit", type=int, help="override each generation limit")
    parser.add_argument("--input-target", type=int, help="append a CSV programming task near this token count")
    parser.add_argument("--prefix", type=int, help="first N prompts of the suite, for a bounded native oracle")
    parser.add_argument("--text-only", action="store_true", help="skip the image case even if dynamic vision is on")
    parser.add_argument("--vision", action="store_true", help="enable dynamic vision and append the red image test")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--no-watch", action="store_true")
    parser.add_argument("--no-logprobs", action="store_true")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--port", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oracle", type=Path)
    mode.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.input_target is not None and not 256 <= args.input_target <= 16384:
        parser.error("--input-target must be between 256 and 16384")
    if args.limit is not None and not 1 <= args.limit <= args.context:
        parser.error("--limit exceeds context or is not positive")
    run(args)
