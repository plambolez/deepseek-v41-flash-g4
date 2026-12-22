#!/usr/bin/env python3
"""Compare readers on the exact same pinned bytes. No Basalt or GPU required."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile
import time
from typing import NamedTuple
from urllib.parse import unquote, urlsplit

MIB = 1 << 20
HERE = Path(__file__).resolve().parent


class Job(NamedTuple):
    offset: int
    size: int
    dst: int
    first: bool


class Timing(NamedTuple):
    start: float
    headers: float  # 0 when gRPC does not expose this boundary
    payload: float  # 0 when Requests consumes the response in stream.Object.read
    end: float
    connected: float = 0
    secure: float = 0


def scattered_pages(base, size, count):
    """Synthetic misses across a section, aligned to pages of the original object."""
    page = 4096
    skip = -base % page
    available = (size - skip) // page
    if not 1 <= count <= min(1000000, available // 2):
        raise ValueError("not enough separate pages")
    return [dict(offset=skip + ((2 * i + 1) * available // (2 * count)) * page, bytes=page, first=True)
            for i in range(count)]


def plan(spans, base, size, limit, order, first_limit=None):
    """Section-relative input. Merge only adjacent spans with the same readiness requirement."""
    if (not isinstance(spans, list) or not spans or limit <= 0 or order not in ("first", "file")
            or first_limit is not None and first_limit <= 0):
        raise ValueError("invalid transfer plan")
    merged = []
    end = dst = 0
    for span in spans:
        if not isinstance(span, dict) or set(span) != {"offset", "bytes", "first"}:
            raise ValueError("expected offset, bytes, first")
        pos, n, first = span["offset"], span["bytes"], span["first"]
        if (type(pos) is not int or type(n) is not int or type(first) is not bool
                or pos < end or n <= 0 or pos + n > size):
            raise ValueError("invalid, unsorted or overlapping interval")
        if merged and pos == end and first == merged[-1].first:
            prev = merged.pop()
            merged.append(prev._replace(size=prev.size + n))
        else:
            merged.append(Job(base + pos, n, dst, first))
        end, dst = pos + n, dst + n
    if not any(j.first for j in merged):
        raise ValueError("mark at least one required range")
    jobs = []
    for j in merged:
        cap = first_limit if j.first and first_limit else limit
        if len(jobs) + (j.size + cap - 1) // cap > 1000000:
            raise ValueError("too many requests")
        jobs.extend(Job(j.offset + i, min(cap, j.size - i), j.dst + i, j.first)
                    for i in range(0, j.size, cap))
    if order == "first":
        jobs.sort(key=lambda j: not j.first)
    return jobs


@contextmanager
def destination(size, tmpfs=None):
    # A shared memory file on Linux. The Mac loopback tests use an unlinked temporary file.
    if tmpfs is not None:
        if shutil.disk_usage(tmpfs).free < size:
            raise ValueError("insufficient free tmpfs space")
        out = tempfile.TemporaryFile(dir=tmpfs)
    elif hasattr(os, "memfd_create"):
        out = os.fdopen(os.memfd_create("ds41-probe"), "w+b")
    else:
        out = tempfile.TemporaryFile()
    with out:
        out.truncate(size)
        with mmap.mmap(out.fileno(), size) as buf:
            yield out.fileno(), buf


def native(binary, obj, token, jobs, threads, fd, use_dir, *, disk=False):
    # The libcurl bearer travels only over the local stdin pipe. The SDK uses ADC.
    u = urlsplit(obj.url)
    bucket, _, path = u.path.removeprefix("/storage/v1/b/").partition("/o/")
    args = [obj.url, token, bucket, unquote(path),
            f"{obj.generation} {obj.size} {fd} {threads} {len(jobs)} {int(use_dir)}"]
    args.extend(f"{j.offset} {j.size} {j.dst}" for j in jobs)
    cmd = [str(binary.resolve())] + (["--pwrite"] if disk else [])
    proc = subprocess.run(cmd, input="\n".join(args) + "\n", text=True, pass_fds=(fd,),
                          capture_output=True, timeout=300, check=True)
    return [Timing(*map(float, s.split())) for s in proc.stdout.splitlines()]


def init_python(cursor, obj, jobs, buf, epoch, use_dir):
    global state
    state = cursor, obj, jobs, buf, epoch, use_dir


def python_group(width):
    cursor, obj, jobs, buf, epoch, use_dir = state

    def read():
        if use_dir:
            import stream
            stream.LOCAL.session = stream.requests.Session()
            stream.LOCAL.session.verify = "/etc/ssl/certs"
        results = []
        while True:
            with cursor.get_lock():
                i = cursor.value
                cursor.value += 1
            if i >= len(jobs):
                break
            j = jobs[i]
            timing = []
            start = time.monotonic()
            data = obj.read(j.offset, j.size, block=8 * MIB, timing=lambda h, b, r: timing.append(h))
            if len(data) != j.size:
                raise IOError("short Python read")
            buf[j.dst:j.dst + j.size] = data
            del data
            results.append((i, Timing(start - epoch, start - epoch + timing[0], 0, time.monotonic() - epoch)))
        return results

    with ThreadPoolExecutor(width) as pool:
        futures = [pool.submit(read) for _ in range(width)]
        return [r for f in futures for r in f.result()]


def python_read(obj, jobs, threads, buf, use_dir, per_process):
    ctx = mp.get_context("fork")
    cursor = ctx.Value("Q", 0)
    widths = [min(per_process, threads - i) for i in range(0, threads, per_process)]
    with ctx.Pool(len(widths), initializer=init_python,
                  initargs=(cursor, obj, jobs, buf, time.monotonic(), use_dir)) as pool:
        results = pool.map_async(python_group, widths, chunksize=1).get(300)
    return [timing for _, timing in sorted(row for group in results for row in group)]


def summary(jobs, times, backend):
    if len(times) != len(jobs):
        raise ValueError("bad reader timings")
    for t in times:
        headers = t.start if backend == "grpc" else t.headers
        payload = t.end if backend == "python" else t.payload
        if not (0 <= t.start <= headers <= payload <= t.end and 0 < t.end < math.inf):
            raise ValueError("bad reader timings")
    last = max(t.end for t in times)
    ready = max(t.end for j, t in zip(jobs, times) if j.first)
    total = sum(j.size for j in jobs)
    row = dict(requests=len(jobs), bytes=total, required_bytes=sum(j.size for j in jobs if j.first),
               required_s=round(ready, 6), total_s=round(last, 6), GiB_s=round(total / 2**30 / last, 3),
               active=round(sum(t.end - t.start for t in times) / last, 2))
    # Whole-range completion, weighted by useful bytes even for unequal jobs.
    done = first_done = 0
    for j, t in sorted(zip(jobs, times), key=lambda pair: pair[1].end):
        done += j.size
        if j.first:
            first_done += j.size
        if done * 100 >= 99 * total:
            row.setdefault("p99_bytes_s", round(t.end, 6))
        if first_done * 100 >= 99 * row["required_bytes"]:
            row.setdefault("required_p99_bytes_s", round(t.end, 6))
        if "p99_bytes_s" in row and "required_p99_bytes_s" in row:
            break

    def percentiles(seconds):
        waits = sorted(t * 1000 for t in seconds)
        return [round(waits[int(p * (len(waits)-1))], 3) for p in (0.50, 0.95, 1)]

    row.update(request_ms=percentiles(t.end - t.start for t in times))
    if backend != "grpc":
        row.update(header_ms=percentiles(t.headers - t.start for t in times))
    if backend != "python":
        row.update(first_payload_s=round(min(t.payload for t in times), 6),
                   payload_wait_ms=percentiles(t.payload - t.start for t in times))
    connections = [t for t in times if t.secure]
    if connections:
        row.update(connections=len(connections), tls_ms=percentiles(t.secure - t.connected for t in connections))
    return row


def check_bytes(buf, blocks):
    if not blocks:
        return hashlib.sha256(buf).hexdigest()
    # Compare every byte, in source order, even when requests arrive out of order.
    # A separate name keeps this digest distinct from the ordinary SHA-256.
    block = 16 * MIB
    with memoryview(buf) as view, ThreadPoolExecutor(max_workers=16) as pool:
        def part(i):
            return hashlib.sha256(view[i:i + block]).digest()
        return hashlib.sha256(b"".join(pool.map(part, range(0, len(view), block)))).hexdigest()


def run_case(obj, token, jobs, threads, backend, binary, expected, blocks=False, per_process=4, tmpfs=None):
    size = sum(j.size for j in jobs)
    client, use_dir = backend.removesuffix("-dir"), backend.endswith("-dir")
    with destination(size, tmpfs) as (fd, buf):
        start, before = time.monotonic(), resource.getrusage(resource.RUSAGE_CHILDREN)
        if client == "python":
            times = python_read(obj, jobs, threads, buf, use_dir, per_process)
        else:
            times = native(binary, obj, token if client == "curl" else "", jobs, threads, fd, use_dir)
        wall_s, after = time.monotonic() - start, resource.getrusage(resource.RUSAGE_CHILDREN)
        user, kernel = after.ru_utime - before.ru_utime, after.ru_stime - before.ru_stime
        row = summary(jobs, times, client)
        row.update(wall_s=round(wall_s, 6), cpu_s=round(user + kernel, 4), system_s=round(kernel, 4),
                   minor_faults=after.ru_minflt - before.ru_minflt)
        digest = check_bytes(buf, blocks)
        if expected is not None and digest != expected:
            raise ValueError("payload differs from reference")
    row["block_sha256" if blocks else "sha256"] = digest
    if client == "python":
        row["threads_per_process"] = min(threads, per_process)
    return dict(backend=backend, workers=threads, **row)


def parse_case(case):
    try:
        backend, width, chunk, order = case.split(":")
        width, chunk = int(width), int(chunk)
    except ValueError:
        raise argparse.ArgumentTypeError("expected backend:workers:MiB:order") from None
    if (backend not in ("python", "python-dir", "curl", "curl-dir", "grpc") or not 1 <= width <= 128
            or chunk < 1 or order not in ("first", "file")):
        raise argparse.ArgumentTypeError("bad backend, worker count, range size or order")
    return backend, width, chunk, order


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--section", choices=("experts", "engram"), default="experts")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--plan", type=Path, help="sorted JSON spans relative to the selected section")
    source.add_argument("--pages", type=int, help="synthetic scattered 4 KiB pages across this section")
    cli.add_argument("--python-threads", type=int, default=4, help="threads per Python worker process")
    cli.add_argument("--tmpfs", type=Path, help="existing RAM filesystem for comparing page allocation policies")
    cli.add_argument("--mib", type=int, help="contiguous sample without --plan (default 256)")
    cli.add_argument("--offset-mib", type=int)
    cli.add_argument("--first-mib", type=int, help="override the range cap for priority spans in the plan")
    check = cli.add_mutually_exclusive_group()
    check.add_argument("--sha256", help="expected digest, otherwise the first case sets the reference")
    check.add_argument("--blocks", action="store_true", help="compare parallel 16 MiB block hashes")
    check.add_argument("--block-sha256", help="use --blocks with an existing block digest")
    cli.add_argument("--curl", type=Path, default=HERE / "curl_reader")
    cli.add_argument("--grpc", type=Path, default=HERE / "bazel-bin/grpc_reader")
    cli.add_argument("cases", type=parse_case, nargs="+", help="backend:workers:MiB:order, e.g. curl:8:64:first")
    args = cli.parse_args()
    if (args.plan or args.pages is not None) and (args.mib is not None or args.offset_mib is not None):
        cli.error("--plan and --pages replace --mib and --offset-mib")
    if args.first_mib is not None and (not args.plan or args.first_mib < 1):
        cli.error("--first-mib needs a plan and a positive range size")
    if not 1 <= args.python_threads <= 128:
        cli.error("expected 1 to 128 threads per process")
    if args.tmpfs is not None:
        fstype = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", args.tmpfs], text=True)
        if fstype.strip() != "tmpfs":
            cli.error("--tmpfs must be on a tmpfs mount")
    blocks = args.blocks or args.block_sha256 is not None
    expected = args.block_sha256 if blocks else args.sha256
    if expected is not None and (len(expected) != 64 or set(expected) - set("0123456789abcdef")):
        cli.error("expected a lowercase SHA-256 digest")
    spans = (json.loads(args.plan.read_text()) if args.plan else
             [dict(offset=(args.offset_mib or 0) * MIB,
                   bytes=(args.mib if args.mib is not None else 256) * MIB, first=True)])
    import stream
    stream.require_native()
    token = stream.token()
    parts = [stream.Object(i, token) for i in (1, 2)]
    if tuple(p.generation for p in parts) != stream.GENERATIONS:
        raise ValueError("wrong generations")
    obj, base, size, _ = stream.sections(parts)[args.section.encode()]
    if args.pages is not None:
        spans = scattered_pages(base, size, args.pages)
    stream.LOCAL.session.close()
    del stream.LOCAL.session
    for backend, width, chunk, order in args.cases:
        jobs = plan(spans, base, size, chunk * MIB, order, (args.first_mib or chunk) * MIB)
        payload = sum(j.size for j in jobs)
        available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))) * 1024
        client = backend.removesuffix("-dir")
        scratch = 2 * max(j.size for j in jobs) * min(width, len(jobs)) if client == "python" else 0
        if payload + (2 << 30) + scratch > available:
            cli.error("sample exceeds host memory budget")
        row = run_case(obj, token, jobs, width, backend, getattr(args, client, None), expected,
                       blocks, args.python_threads, args.tmpfs)
        print(json.dumps(dict(section=args.section, generation=obj.generation, order=order, chunk_mib=chunk,
                              first_mib=args.first_mib or chunk,
                              destination="tmpfs" if args.tmpfs else "memfd",
                              verified=expected is not None, **row)), flush=True)
        expected = row["block_sha256" if blocks else "sha256"]


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.stderr or str(e)) from None
