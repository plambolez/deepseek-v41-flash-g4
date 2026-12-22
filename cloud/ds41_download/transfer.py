"""Plan variable-length reads independently of their final placement."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import mmap
import os
from pathlib import Path
import resource
import threading
import time
from typing import NamedTuple

from .source import MIB


class Range(NamedTuple):
    offset: int
    size: int
    dst: int = 0
    first: bool = False


def resources():
    """Respect CPU affinity, Linux container limits and the process fd limit."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        mem = Path("/proc/meminfo").read_text().splitlines()
        free = 1024 * int(next(line.split()[1] for line in mem if line.startswith("MemAvailable:")))
    except (OSError, StopIteration):
        free = 2 << 30
    try:
        path = next(x[3:] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
        root = Path("/sys/fs/cgroup")
        cg = root / path.lstrip("/")
        if ".." in cg.parts:
            cg = root
        while cg == root or root in cg.parents:
            if (cg / "cpu.max").is_file():
                quota, period = (cg / "cpu.max").read_text().split()
                if quota != "max":
                    cpus = min(cpus, max(1, int(quota) // int(period)))
            if (cg / "memory.max").is_file():
                limit = (cg / "memory.max").read_text().strip()
                if limit != "max":
                    free = min(free, max(0, int(limit) - int((cg / "memory.current").read_text())))
            cg = cg.parent
    except (OSError, StopIteration):
        pass
    fds = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    return cpus, free, fds - 32 if fds != resource.RLIM_INFINITY else 1024


@dataclass(frozen=True)
class Settings:
    workers: int
    chunk: int
    first_chunk: int

    @classmethod
    def choose(cls, backend, *, disk=False, workers=None, chunk=None, first_chunk=None, budget=None):
        cpus, available, fds = resources()
        if any(n is not None and n <= 0 for n in (workers, chunk, first_chunk, budget)):
            raise ValueError("transfer limits must be positive")
        # A CPU or network budget is a ceiling. A file writer also needs a
        # reusable slot per worker. The caller budgets final allocations separately.
        cap = min(256, 2 * cpus)
        if disk:
            cap = min(cap, 24)
        chunk = chunk or (16 if disk else 128 if backend == "grpc" else 64) * MIB
        first_chunk = first_chunk or min(chunk, 8 * MIB)
        transient = {"grpc": 32, "curl": 1, "python": 16}[backend] * MIB
        slot = (max(chunk, first_chunk) if disk else 0) + transient
        target = budget or min(available // 3, (512 * MIB if disk else 12 << 30))
        width = min(workers or cap, fds, min(target, available) // slot)
        if width < 1:
            raise MemoryError("insufficient headroom for one transfer worker")
        return cls(width, chunk, first_chunk)


def plan(spans, source_size, destination_size, settings, *, aligned=False):
    """Preserve holes and tails. Split off partial disk pages for buffered I/O."""
    if min(settings.workers, settings.chunk, settings.first_chunk) <= 0:
        raise ValueError("invalid transfer settings")
    jobs = []
    end = 0
    for span in sorted(spans, key=lambda x: x.dst):
        start, size, dst, first = span
        if (min(start, dst) < 0 or dst < end or size <= 0 or start + size > source_size
                or dst + size > destination_size):
            raise ValueError("overlapping or invalid destination or source range")
        end = dst + size
        cap = settings.first_chunk if first else settings.chunk
        if len(jobs) + (size + cap - 1) // cap > 1_000_000:
            raise ValueError("too many requests, increase chunk size or split the plan")
        while size:
            n = min(size, cap)
            if aligned:
                if dst % 4096:
                    n = min(n, 4096 - dst % 4096)
                elif n >= 4096:
                    n -= n % 4096
            jobs.append(Range(start, n, dst, first))
            start, size, dst = start + n, size - n, dst + n
    return sorted(jobs, key=lambda j: not j.first)


@contextmanager
def direct_writer(fd, enabled):
    """Separate descriptor so buffered boundary reads never inherit O_DIRECT."""
    direct = None
    if enabled and hasattr(os, "O_DIRECT"):
        try:
            direct = os.open(f"/proc/self/fd/{fd}", os.O_WRONLY | os.O_DIRECT)
        except OSError as err:
            if err.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOENT):
                raise
    try:
        yield direct
    finally:
        if direct is not None:
            os.close(direct)


def _write(fd, offset, view):
    while view:
        count = os.pwrite(fd, view, offset)
        if not count:
            raise IOError("short destination write")
        offset += count
        view = view[count:]


def transfer(client, spans, *, fd=None, buffer=None, settings=None, direct=False,
             complete=None, check=None, skip=None, validate=None):
    """Fill a pre-sized file or writable buffer. Callbacks run after successful writes.

    complete(job, result) runs on the coordinator in completion order. validate(job, view)
    runs on the worker before a file write and may not keep the borrowed view.
    """
    if (fd is None) == (buffer is None) or (direct and fd is None):
        raise ValueError("choose a single destination")
    settings = settings or Settings.choose(client.backend, disk=fd is not None)
    start = time.monotonic()
    size = os.fstat(fd).st_size if fd is not None else memoryview(buffer).nbytes
    jobs = plan(spans, client.size, size, settings, aligned=direct)
    pending = [j for j in jobs if not skip or not skip(j)]
    local = threading.local()
    stop = threading.Event()
    with direct_writer(fd, direct) as raw:
        def execute(job):
            if stop.is_set():
                return
            if fd is not None:
                if not hasattr(local, "slot"):
                    local.slot = mmap.mmap(-1, capacity)
                view = memoryview(local.slot)[:job.size]
            else:
                view = memoryview(buffer).cast("B")[job.dst:job.dst + job.size]
            with view:
                if client.readinto(job.offset, view) != job.size:
                    raise IOError("incomplete range")
                result = validate(job, view) if validate else None
                if fd is not None:
                    if raw is not None and job.dst % 4096 == job.size % 4096 == 0:
                        if os.pwrite(raw, view, job.dst) != job.size:
                            raise IOError("short direct write")
                    else:
                        _write(fd, job.dst, view)
                return result

        capacity = max((j.size for j in pending), default=0)
        width = min(len(pending), settings.workers)
        remaining = iter(pending)
        if width:
            with ThreadPoolExecutor(width) as pool:
                live = {}
                try:
                    while True:
                        while len(live) < 2 * width:
                            job = next(remaining, None)
                            if job is None:
                                break
                            live[pool.submit(execute, job)] = job
                        if not live:
                            break
                        done, _ = wait(live, timeout=0.25, return_when=FIRST_COMPLETED)
                        if check:
                            check()
                        for task in done:
                            job = live.pop(task)
                            result = task.result()
                            if complete:
                                complete(job, result)
                finally:
                    stop.set()
                    for task in live:
                        task.cancel()
    return dict(backend=client.backend, workers=width, requests=len(pending),
                bytes=sum(j.size for j in pending), skipped_bytes=sum(j.size for j in jobs)-sum(j.size for j in pending),
                direct=raw is not None, seconds=round(time.monotonic() - start, 6))
