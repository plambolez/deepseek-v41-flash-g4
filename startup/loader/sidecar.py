"""Private, read-only range server for the pinned 1214 expert section on a G4."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import struct
import threading
import time

import stream  # cloud/stream.py on PYTHONPATH


REQUEST = struct.Struct("<QQ")
MAX_BYTES = 8 << 20
GATE_SECONDS = 1500


def source_for(pack, meter=None):
    """Check both headers before publishing the endpoint. Refuse mixed or mutable sources."""
    parts = stream.open_pair(meter)
    obj, base, size, _ = stream.sections(parts)[b"experts"]
    if parts[0] is not obj or not pack.name.endswith("-01.basalt"):
        raise ValueError("expected part 1 with the expert section")
    files = [pack, pack.with_name(pack.name[:-len("01.basalt")] + "02.basalt")]
    for path, part in zip(files, parts):
        with path.open("rb") as f:
            if os.fstat(f.fileno()).st_size != part.size or f.read(65536) != part.read(0, 65536):
                raise ValueError(f"{path} does not match pinned object")
    return stream.client_for(obj, kind="experts"), base, size


def receive(sock, size):
    data = bytearray()
    while len(data) < size:
        block = sock.recv(size - len(data))
        if not block:
            raise EOFError("short request")
        data.extend(block)
    return data


def spill_ranges(sock, start, end):
    """The complement of the engine's exact resident reads, including any section padding."""
    sock.settimeout(30)
    op, count = REQUEST.unpack(receive(sock, REQUEST.size))
    if op != 1 or not 1 <= count <= 65536:
        raise ValueError("invalid expert plan")
    spans = REQUEST.iter_unpack(receive(sock, count * REQUEST.size))
    spill = []
    pos = start
    for offset, length in sorted(spans):
        if not length or offset < pos or offset + length > end:
            raise ValueError("overlapping or invalid resident range")
        if offset > pos:
            spill.append((0, pos, offset))
        pos = offset + length
    if pos < end:
        spill.append((0, pos, end))
    sock.sendall(b"\x01")
    return spill


PAGE = 4096


class Engram:
    """One reader per G4. Bulk writes publish a contiguous prefix, only after completion."""
    def __init__(self, source, fd, start, end, mark):
        self.source = source
        self.fd = fd
        self.start = self.written = start
        self.end = end
        self.mark = mark
        self.complete = threading.Event()
        self.stop = threading.Event()
        self.batches = self.remote = self.local = 0

    def serve(self, listener):
        # The foreground has dedicated HTTPS connections even when bulk staging is saturated.
        listener.settimeout(0.5)
        width = int(os.environ.get("DS41_ENGRAM_WORKERS", "32"))
        if not 1 <= width <= 128:
            raise ValueError("invalid Engram worker count")
        with ThreadPoolExecutor(width) as pool:
            while not self.stop.is_set():
                try:
                    sock, _ = listener.accept()
                except socket.timeout:
                    continue
                with sock:
                    self.batch(sock, pool)

    def batch(self, sock, pool):
        sock.settimeout(30)
        op, count = REQUEST.unpack(receive(sock, REQUEST.size))
        if op != 2 or not 1 <= count <= 1024:
            raise ValueError("invalid Engram batch")
        offsets = struct.unpack(f"<{count}Q", receive(sock, 8 * count))
        if any(off % PAGE or off + PAGE <= self.start or off >= self.end for off in offsets):
            raise ValueError("page outside Engram")
        if self.complete.is_set():
            sock.sendall(b"\x02")  # explicit handoff to the engine's normal direct reader
            self.mark("engram_direct", batches=self.batches, remote=self.remote, local=self.local)
            return
        prefix = self.written

        def read(off):
            first, last = max(off, self.start), min(off + PAGE, self.end)
            size = last - first
            if last <= prefix:
                data = os.pread(self.fd, size, first)
            else:
                data = self.source.read(first, size)
            if len(data) != size:
                raise IOError("short Engram page")
            # Only bytes outside the table on the two boundary pages can be padding.
            return bytes(first - off) + data + bytes(off + PAGE - last)

        unique = dict.fromkeys(offsets)
        pages = dict(zip(unique, pool.map(read, unique)))
        sock.sendall(b"\x01" + b"".join(pages[off] for off in offsets))
        self.batches += 1
        self.local += sum(min(off + PAGE, self.end) <= prefix for off in unique)
        self.remote += sum(min(off + PAGE, self.end) > prefix for off in unique)
        if self.batches == 1 or self.batches % 32 == 0:
            self.mark("engram_pages", batches=self.batches, remote=self.remote, local=self.local,
                      written=prefix - self.start, total=self.end - self.start)


class TransferStats:
    """One aggregate per startup, with no request paths, tokens or per-expert logs."""
    def __init__(self, context, meter=None):
        self.meter = meter
        self.shared = context.Array("d", 8)

    def record(self, count, headers, body, retries, send, cpu):
        with self.shared.get_lock():
            values = self.shared.get_obj()
            for i, value in enumerate((1, count, headers, body, retries, send, cpu)):
                values[i] += value
            values[7] = max(values[7], headers + body + send)

    def summary(self):
        requests, size, headers, body, retries, send, cpu, longest = self.shared[:]
        ms = 1000 / max(1, requests)
        return dict(requests=int(requests), bytes=int(size), retries=int(retries),
                    mean_headers_ms=round(headers * ms, 2), mean_body_ms=round(body * ms, 2),
                    mean_send_ms=round(send * ms, 2), max_request_ms=round(longest * 1000, 2),
                    cpu_s=round(cpu, 3))


class Slots:
    """One reusable response per active socket. Drop idle pages at the expert gate."""
    def __init__(self):
        self.lock = threading.Lock()
        self.free = []
        self.done = False

    def take(self):
        with self.lock:
            if self.free:
                return self.free.pop()
        return mmap.mmap(-1, MAX_BYTES, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)

    def put(self, slot):
        with self.lock:
            if self.done:
                slot.close()
            else:
                self.free.append(slot)

    def release(self):
        with self.lock:
            self.done = True
            for slot in self.free:
                slot.close()
            self.free.clear()


def handle(sock, source, ready, deadline=GATE_SECONDS, *, stats=None, block=None, slots=None):
    """Respond with 1 and the exact range. Errors close the connection without success."""
    sock.settimeout(30)
    offset, count = REQUEST.unpack(receive(sock, REQUEST.size))
    obj, base, size = source
    if count == 0 and offset == 0:
        if slots:
            slots.release()
        stop = time.monotonic() + deadline
        while not ready.is_file():
            if time.monotonic() >= stop:
                raise TimeoutError("local staging incomplete")
            time.sleep(0.1)
        if stats is not None:
            if stats.meter and os.getenv("DS41_RESIDENT_READS"):
                Path(os.environ["DS41_RESIDENT_READS"]).write_text(json.dumps(stats.meter.snapshot()))
            print("ds41 resident " + json.dumps(stats.summary()), flush=True)
        print("ds41 loader released expert spill gate", flush=True)
        sock.sendall(b"\x01")
        return
    if not (0 < count <= MAX_BYTES and base <= offset and offset + count <= base + size):
        raise ValueError("invalid expert range")
    start_cpu = time.thread_time()
    timing = []
    def record(*row):
        timing.extend(row)

    def send(data):
        if len(data) != count:
            raise IOError("short range response")
        before = time.monotonic()
        sock.sendall(b"\x01")
        sock.sendall(data)
        return time.monotonic() - before

    if slots:
        slot = slots.take()
        try:
            with memoryview(slot)[:count] as view:
                if obj.readinto(offset, view, timing=record) != count:
                    raise IOError("short range response")
                elapsed = send(view)
        finally:
            slots.put(slot)
    else:
        elapsed = send(obj.read(offset, count, block=block, timing=record))
    if stats is not None:
        stats.record(count, *timing, elapsed, time.thread_time() - start_cpu)


def accept_loop(listener, source, ready, stats, block, slots):
    while True:
        conn, _ = listener.accept()
        with conn:
            try:
                handle(conn, source, ready, stats=stats, block=block, slots=slots)
            except Exception as exc:
                # Do not log request headers, tokens or exception bodies.
                print(f"ds41 loader range failed ({type(exc).__name__})", flush=True)


def worker(listener, source, ready, stats, block, threads):
    slots = Slots() if getattr(source[0], "backend", "python") != "python" else None
    args = (listener, source, ready, stats, block, slots)
    for _ in range(threads - 1):
        threading.Thread(target=accept_loop, args=args, daemon=True).start()
    accept_loop(*args)


def resident_affinity():
    """Optionally keep the sidecar on a single allowed sibling of each core."""
    mode = os.environ.get("DS41_RESIDENT_AFFINITY", "inherit")
    if mode == "inherit":
        return
    if mode != "physical":
        raise ValueError("expected inherit or physical for DS41_RESIDENT_AFFINITY")
    selected = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        selected.setdefault(siblings, cpu)
    if not selected or "" in selected:
        raise ValueError("missing Linux sibling topology")
    os.sched_setaffinity(0, set(selected.values()))
    print(f"ds41 loader affinity {len(selected)} physical cores", flush=True)


def serve(pack, ready):
    directory = pack.parent.stat()
    if directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
        raise PermissionError("use a private directory owned by the serving user")
    endpoint = Path(str(pack) + ".sock")
    marker = Path(str(pack) + ".streaming")
    # Keep this marker after errors. The engine may never fall back to incomplete local files.
    marker.touch(mode=0o600, exist_ok=False)
    resident_affinity()
    meter = stream.ReadMeter(shared=True)
    source = source_for(pack, meter)
    context = mp.get_context("fork")
    workers = int(os.environ.get("DS41_RESIDENT_WORKERS", "32"))
    block = int(os.environ.get("DS41_RESIDENT_BODY_KIB", "8192")) * 1024
    if not 4 <= workers <= 128 or workers % 4 or not 0 <= block <= MAX_BYTES:
        raise ValueError("invalid resident worker or block setting")
    stats = TransferStats(context, meter)
    children = []
    backend = getattr(source[0], "backend", "python")
    # Native calls release the GIL. In particular, share one SDK client
    # across all gRPC readers instead of opening a channel pool per process.
    threads = 4 if backend == "python" else workers
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(endpoint))
        try:
            listener.listen(128)
            for _ in range(workers // threads):
                proc = context.Process(target=worker, args=(listener, source, ready, stats, block, threads), daemon=True)
                proc.start()
                children.append(proc)
            signal.signal(signal.SIGTERM, lambda *_: exit_cleanly())
            print(f"ds41 loader serving {source[2]} expert bytes from generation {source[0].generation} "
                  f"with {backend}, {len(children)} processes x {threads} threads", flush=True)
            while all(p.is_alive() for p in children):
                time.sleep(0.25)
            raise RuntimeError("range worker exited unexpectedly")
        finally:
            endpoint.unlink(missing_ok=True)
            for proc in children:
                proc.terminate()
            for proc in children:
                proc.join(3)


def exit_cleanly():
    raise SystemExit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--experts-ready", required=True, type=Path)
    args = parser.parse_args()
    serve(args.pack, args.experts_ready)
