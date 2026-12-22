#!/usr/bin/env python3
"""Measure the GCS part of resident loading on one Linux guest, without launching CUDA."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import tempfile
import time

import stream


def percentiles(values):
    ordered = sorted(values)
    return [round(1000 * ordered[int((len(ordered) - 1) * q)], 2) for q in (0.50, 0.95, 0.99, 1)]


def fetch(result, index, cursor, count, source, base, size, block, barrier):
    timings = []

    def observe(headers, body, retries):
        timings.append((headers, body, retries))

    # Everyone reads the same contiguous sample across cases, in bounded buffers.
    source.read(base + index * size, size, block=block)
    barrier.wait(timeout=120)
    start, cpu = time.monotonic(), time.thread_time()
    sample = 0
    while True:
        with cursor.get_lock():
            i = cursor.value
            cursor.value += 1
        if i >= count:
            break
        data = source.read(base + i * size, size, block=block, timing=observe)
        sample ^= int.from_bytes(data[:8], "little")
        del data
    result.put((start, time.monotonic(), time.thread_time() - cpu, timings, sample))


def stage(index, stride, source, start, end, fd, ready, stop, result):
    size = 8 * stream.MIB
    pos = start + index * size
    while not stop.is_set() and pos + size <= end:
        data = source.read(pos, size)
        stream.disk_write(fd, pos - start, data)
        result.put((time.monotonic(), size))
        ready.set()
        pos += stride * size


def run_threads(func, jobs):
    with ThreadPoolExecutor(len(jobs)) as pool:
        for fut in [pool.submit(func, *args) for args in jobs]:
            fut.result()


def trial(ctx, sections, sample, spec, scratch, offset=0):
    # processes x threads per process x MiB per GET x KiB per body read (0 = response.content).
    processes, threads, mib, kib = spec
    size = mib * stream.MIB
    width = processes * threads
    obj, base, length, _ = sections[b"experts"]
    bg, begin, length_bg, _ = sections[b"engram"]
    if not (processes >= 1 and threads >= 1 and 1 <= width <= 128 and 1 <= mib <= 32 and 0 <= kib <= 32768 and
            offset >= 0 and offset + sample <= length and sample % size == 0 and sample >= size * width):
        raise ValueError("invalid trial size or worker count")
    result, background = ctx.Queue(), ctx.Queue()
    ready, stop = ctx.Event(), ctx.Event()
    barrier = ctx.Barrier(width)
    cursor = ctx.Value("Q", 0)
    children = []

    def launch(func, jobs):
        proc = ctx.Process(target=run_threads, args=(func, jobs))
        proc.start()
        children.append(proc)

    with tempfile.TemporaryFile(dir=scratch) if scratch else open(os.devnull, "wb") as file:
        try:
            if scratch:
                for p in range(8):
                    launch(stage, [(p*4+t, 32, bg, begin, begin + length_bg, file.fileno(),
                                    ready, stop, background) for t in range(4)])
                if not ready.wait(30):
                    raise RuntimeError("no concurrent traffic")
            for p in range(processes):
                launch(fetch, [(result, p*threads+t, cursor, sample // size, obj, base + offset, size,
                                kib * 1024, barrier) for t in range(threads)])
            rows = []
            deadline = time.monotonic() + 600
            while len(rows) < width:
                try:
                    rows.append(result.get(timeout=1))
                except queue.Empty:
                    if any(c.exitcode not in (0, None) for c in children):
                        raise RuntimeError("probe worker failed")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("probe transfer timed out")
            stop.set()
            bg_rows = []
            if scratch:
                while any(c.is_alive() for c in children[:8]):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("probe staging timed out")
                    try:
                        bg_rows.append(background.get(timeout=0.1))
                    except queue.Empty:
                        continue
                # Every producer has closed its feeder thread by this point.
                while True:
                    try:
                        bg_rows.append(background.get_nowait())
                    except queue.Empty:
                        break
                os.fsync(file.fileno())
            for proc in children:
                proc.join(10)
                if proc.exitcode != 0:
                    raise RuntimeError("probe worker failed")
        finally:
            for proc in children:
                if proc.is_alive():
                    proc.terminate()
                proc.join()
    t0 = min(r[0] for r in rows)
    t1 = max(r[1] for r in rows)
    elapsed = t1 - t0
    active_bg = sum(n for t, n in bg_rows if t0 <= t <= t1)
    if scratch and not active_bg:
        raise RuntimeError("background finished before sampling")
    measurements = [item for r in rows for item in r[3]]
    if len(measurements) * size != sample:
        raise IOError("incomplete sample")
    checksum = 0
    for r in rows:
        checksum ^= r[4]
    active = sum(h + b for h, b, _ in measurements) / elapsed
    return dict(shape=spec, active=round(active, 2), seconds=round(elapsed, 4), GiB_s=round(sample / 2**30 / elapsed, 3),
                background_GiB_s=round(active_bg / 2**30 / elapsed, 3),
                cores=round(sum(r[2] for r in rows) / elapsed, 2),
                header_ms=percentiles([h for h, b, r in measurements]),
                body_ms=percentiles([b for h, b, r in measurements]),
                retries=sum(r for h, b, r in measurements), sample_xor=hex(checksum))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gib", type=int, default=8)
    cli.add_argument("--offset-gib", type=int, default=0)
    cli.add_argument("--scratch", type=Path, help="overlap with Engram writes on a separate filesystem")
    cli.add_argument("cases", nargs="+", help="processes x threads x MiB per GET x KiB per read (0 for default Requests)")
    args = cli.parse_args()
    if args.scratch and (args.scratch.stat().st_dev == os.stat("/").st_dev or not os.access(args.scratch, os.W_OK)):
        cli.error("use a writable scratch directory on a separate filesystem")
    ctx = mp.get_context("fork")
    stream.require_native()
    auth = stream.token()
    parts = [stream.Object(i, auth) for i in (1, 2)]
    if tuple(p.generation for p in parts) != stream.GENERATIONS:
        raise ValueError("wrong generations")
    sections = stream.sections(parts)
    stream.LOCAL.session.close()
    del stream.LOCAL.session
    print(json.dumps(dict(generations=stream.GENERATIONS, gib=args.gib, offset_gib=args.offset_gib,
                          requests=stream.requests.__version__, background=bool(args.scratch))), flush=True)
    for case in args.cases:
        print(json.dumps(trial(ctx, sections, args.gib << 30,
                               list(map(int, case.split("x"))), args.scratch, args.offset_gib << 30)), flush=True)
