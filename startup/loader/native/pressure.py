#!/usr/bin/env python3
"""Hold a resident sample and measure bounded Engram writes on a Linux test guest."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import bench

GIB = 1 << 30


def memory():
    fields = {"MemFree", "MemAvailable", "AnonPages", "Shmem", "ShmemHugePages", "Dirty", "Writeback"}
    with open("/proc/meminfo") as f:
        return {key[:-1]: int(value) for key, value, *_ in map(str.split, f) if key[:-1] in fields}


@contextmanager
def observe():
    rows = [memory()]
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.1):
            rows.append(memory())

    stats = {}
    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        yield stats
    finally:
        stop.set()
        thread.join()
        rows.append(memory())
        stats.update(samples=len(rows), initial_kib=rows[0],
                     min_free_kib=min(r["MemFree"] for r in rows),
                     min_available_kib=min(r["MemAvailable"] for r in rows),
                     max_dirty_writeback_kib=max(r["Dirty"] + r["Writeback"] for r in rows),
                     peak_anon_kib=max(r["AnonPages"] for r in rows))


def direct(fd):
    fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
    if not fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT:
        raise OSError("O_DIRECT unavailable")


def readback(fd, size):
    """Verify on disk without pulling the table back through the page cache."""
    digest = hashlib.sha256()
    block = 8 * bench.MIB
    with mmap.mmap(-1, block) as buf, memoryview(buf) as view:
        for pos in range(0, size, block):
            n = os.preadv(fd, [buf], pos)
            if n != min(block, size - pos):
                raise OSError("short scratch read")
            digest.update(view[:n])
    return digest.hexdigest()


def stage(args, section, token, size, bypass, expected):
    obj, base, total, _ = section
    chunk = args.chunk_mib * bench.MIB
    jobs = bench.plan([dict(offset=0, bytes=size, first=True)], base, total, chunk, "file")
    if shutil.disk_usage(args.scratch).free < size + GIB:
        raise ValueError("insufficient free scratch")
    mode = "direct" if bypass else "buffered"
    with tempfile.TemporaryFile(dir=args.scratch) as out:
        fd = out.fileno()
        with observe() as stats:
            start = time.monotonic()
            os.posix_fallocate(fd, 0, (size + 4095) & ~4095)
            # The writer checks exact coverage and pads only the final physical write.
            out.truncate(size)
            if bypass:
                direct(fd)
            times = bench.native(args.curl, obj, token, jobs, args.workers, fd, True, disk=True)
            out.truncate(size)
            written = time.monotonic()
            os.fsync(fd)
            flushed = time.monotonic()
        elapsed = flushed - start
        print(json.dumps(dict(mode=mode, bytes=size, slots_mib=args.workers * args.chunk_mib,
                              write_s=round(written - start, 4), flush_s=round(flushed - written, 4),
                              durable_s=round(elapsed, 4), durable_GiB_s=round(size / GIB / elapsed, 3),
                              memory=stats, reader=bench.summary(jobs, times, "curl"))), flush=True)
        direct(fd)
        digest = readback(fd, size)
    if expected is not None and digest != expected:
        raise ValueError("scratch readback mismatch")
    print(json.dumps(dict(mode=mode, readback_bytes=size, sha256=digest, verified=expected is not None)),
          flush=True)
    return digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scratch", type=Path, required=True, help="private directory on the test NVMe mount")
    cli.add_argument("--tmpfs", type=Path, required=True, help="resident destination on a RAM filesystem")
    cli.add_argument("--grpc", type=Path, default=bench.HERE / "grpc_reader")
    cli.add_argument("--curl", type=Path, default=bench.HERE / "curl_reader")
    cli.add_argument("--resident-gib", type=int, default=136)
    cli.add_argument("--reserve-gib", type=int, default=20, help="additional committed memory for other uses")
    cli.add_argument("--sample-gib", type=int, default=24)
    cli.add_argument("--workers", type=int, default=24)
    cli.add_argument("--chunk-mib", type=int, default=16)
    cli.add_argument("--full", action="store_true", help="also write and verify the full Engram section")
    args = cli.parse_args()
    if (min(args.resident_gib, args.reserve_gib, args.sample_gib, args.chunk_mib) < 1
            or not 1 <= args.workers <= 128):
        cli.error("invalid size or worker count")
    if subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", args.tmpfs], text=True).strip() != "tmpfs":
        cli.error("resident destination must be on tmpfs")
    if args.scratch.stat().st_dev in (Path("/").stat().st_dev, args.tmpfs.stat().st_dev):
        cli.error("use separate NVMe scratch")
    needed = (args.resident_gib + args.reserve_gib + 8) * GIB + args.workers * args.chunk_mib * bench.MIB
    if memory()["MemAvailable"] * 1024 < needed:
        cli.error("insufficient memory for the pressure trial")

    import stream
    stream.require_native()
    token = stream.token()
    parts = [stream.Object(i, token) for i in (1, 2)]
    if tuple(p.generation for p in parts) != stream.GENERATIONS:
        raise ValueError("wrong generations")
    table = stream.sections(parts)
    obj, base, total, _ = table[b"experts"]
    engram = table[b"engram"]
    size = args.resident_gib * GIB
    jobs = bench.plan([dict(offset=0, bytes=size, first=True)], base, total, 128 * bench.MIB, "file")
    flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    with mmap.mmap(-1, args.reserve_gib * GIB, flags=flags) as reserve, bench.destination(size, args.tmpfs) as (fd, buf):
        reserve.madvise(mmap.MADV_HUGEPAGE)
        reserve.madvise(getattr(mmap, "MADV_POPULATE_WRITE", 23))  # Linux MADV_POPULATE_WRITE
        times = bench.native(args.grpc, obj, "", jobs, 96, fd, False)
        initial = bench.check_bytes(buf, True)
        print(json.dumps(dict(resident=bench.summary(jobs, times, "grpc"), block_sha256=initial,
                              reserve_gib=args.reserve_gib, held_kib=memory())), flush=True)
        sample = args.sample_gib * GIB
        reference = stage(args, engram, token, sample, False, None)
        stage(args, engram, token, sample, True, reference)
        if args.full:
            stage(args, engram, token, engram[2], True, engram[3])
        if bench.check_bytes(buf, True) != initial:
            raise ValueError("resident data changed")
        print(json.dumps(dict(resident_rechecked=True, held_kib=memory())), flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.stderr or str(e)) from None
