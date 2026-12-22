"""Optional, immutable copies of frequent 1214 rows during the local SSD fill."""
from bisect import bisect_left
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import mmap
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time

import stream
from .sidecar import Engram, REQUEST, receive

MIB = 1 << 20
WIDTH = 264
ROWS = 65536
BLOCK = ROWS * WIDTH
BLOCKS = 256
HEADER = 32768
INDEX = BLOCKS * ROWS * 8
OBJECT = "engram-1214/f057d471930f0c7d/rows.bin"
HEADER_SHA = "fb27722d5c3e85b11fefef491f98713310ae9dbbd140230b461ba63e72e232ab"
FLOOR = 3584 * MIB
GROW_MARGIN = 192 * MIB
PARALLEL = 12
# Per-strategy ceilings inside the shared per-launch allowance. A prediction
# burst must leave room for stragglers and the small verified cache.
MAX_PREDICTIONS = 10_000
MAX_HEDGES = 10_000
MAX_SLAB_READS = 3 * BLOCKS
PRIORITY_SLABS = 16
# A small priority prefix can survive the transient loan. Both margins
# still leave at least 3 GiB above the operating system's own reserves.
PRIORITY_MARGIN = 384 * MIB


def available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def mapping(size):
    return mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)


def checked_header(client, digest):
    data = client.read(0, HEADER)
    if len(data) != HEADER or hashlib.sha256(data).hexdigest() != HEADER_SHA:
        raise IOError("invalid row cache manifest")
    info = json.loads(data)
    if (sys.byteorder != "little" or info["version"] != 1 or info["pack"] != stream.PACK_ID
            or info["engram"] != digest or len(info["blocks"]) != BLOCKS):
        raise ValueError("wrong Engram row cache")
    return info


class HotRows:
    """Only verified slabs are published. All capacity is unpinned and revocable."""
    def __init__(self, mark, memory=available, *, meter=None):
        self.meter = meter or stream.ReadMeter()
        self.mark = mark
        self.memory = memory
        self.lock = threading.Lock()
        self.index = None
        self.blocks = {}
        self.pending = {}
        self.reserved = False
        self.priming = False
        self.peak = self.evicted = self.downloads = 0

    def lookup(self, row):
        with self.lock:
            if self.index is None or not self.blocks:
                return None
            ids, ranks = self.index
            i = bisect_left(ids, row)
            if i == len(ids) or ids[i] != row:
                return None
            block, offset = divmod(ranks[i], ROWS)
            data = self.blocks.get(block)
            if data is not None:
                return data[offset * WIDTH:(offset + 1) * WIDTH]
        return None

    def trim(self, before_loan=False):
        # Subtract outstanding writes even when their first pages are already
        # resident. The host loan may need up to 3 GiB above its own 3 GiB floor.
        floor = 6 << 30 if before_loan else FLOOR
        room = self.memory() - floor - len(self.pending) * BLOCK
        while self.blocks and room < 0:
            if max(self.blocks) < PRIORITY_SLABS and room >= -PRIORITY_MARGIN:
                break
            self.blocks.pop(max(self.blocks)).close()
            self.evicted += 1
            room += BLOCK
        return room

    def reserve(self, active):
        with self.lock:
            self.reserved = active
            if active:
                # Reserve once. As the loan lands, MemAvailable already
                # accounts for it. Continue enforcing the normal pressure floor.
                self.trim(before_loan=True)
                self.mark("engram_reserve", slabs=len(self.blocks), pending=len(self.pending),
                          evicted=self.evicted)

    def advance(self, pool, client, hashes):
        def fetch(i):
            block = mapping(BLOCK)
            try:
                if (client.readinto(HEADER + INDEX + i * BLOCK, block) != BLOCK or
                        hashlib.sha256(block).hexdigest() != hashes[i]):
                    raise IOError("unverified Engram slab")
                return block
            except stream.BudgetExhausted:
                block.close()
                return None  # Keep already verified slabs alive under the usual RAM floor.
            except BaseException:
                block.close()
                raise

        with self.lock:
            for i, job in list(self.pending.items()):
                if job.done():
                    block = self.pending.pop(i).result()
                    if block is not None:
                        self.blocks[i] = block
            room = self.trim() - GROW_MARGIN
            if len(self.blocks) > self.peak:
                if not self.peak or len(self.blocks) // 32 > self.peak // 32:
                    self.mark("engram_cache", slabs=len(self.blocks), bytes=INDEX + len(self.blocks)*BLOCK)
                self.peak = len(self.blocks)
            if self.reserved or not self.meter.remaining():
                return
            limit = min(PRIORITY_SLABS, len(hashes)) if self.priming else len(hashes)
            for i in range(limit):
                allowance = PRIORITY_MARGIN if i < PRIORITY_SLABS else 0
                if room + allowance < BLOCK or len(self.pending) >= PARALLEL or self.downloads >= MAX_SLAB_READS:
                    break
                if i not in self.blocks and i not in self.pending:
                    self.pending[i] = pool.submit(fetch, i)
                    self.downloads += 1
                    room -= BLOCK

    def load(self, client, digest, done):
        info = checked_header(client, digest)
        if self.memory() < FLOOR + INDEX + GROW_MARGIN or done():
            return
        with ThreadPoolExecutor(PARALLEL) as pool, mapping(INDEX) as raw:
            def read(i):
                with memoryview(raw)[i:i+(8 << 20)] as view:
                    if client.readinto(HEADER+i, view) != len(view):
                        raise IOError("short row cache index")
            # Drain all writers before unmapping, even on a failed range.
            jobs = [pool.submit(read, i) for i in range(0, INDEX, 8 << 20)]
            wait(jobs)
            for job in jobs:
                job.result()
            if hashlib.sha256(raw).hexdigest() != info["index"]:
                raise IOError("invalid row cache index")
            with memoryview(raw).cast("I") as words:
                with self.lock:
                    self.index = words[:len(words)//2], words[len(words)//2:]
                try:
                    while not done():
                        self.advance(pool, client, info["blocks"])
                        time.sleep(0.02 if self.pending else 0.1)
                finally:
                    with self.lock:
                        self.index = None
                        for block in self.blocks.values():
                            block.close()
                        self.blocks.clear()
                        for job in self.pending.values():
                            job.cancel()
                        self.pending.clear()

    def run(self, source, digest, done):
        try:
            generation = os.environ.get("DS41_ENGRAM_GENERATION")
            if not generation or not self.meter.remaining() or done():
                return
            # The cache is optional even if its storage class or generation changed.
            self.meter.record("cache")
            obj = stream.downloads.Source.open(f"gs://{source.bucket}/{OBJECT}", generation=int(generation),
                                               credentials=source.credentials, standard=True)
            if obj.size != HEADER + INDEX + BLOCKS*BLOCK:
                raise ValueError("wrong priority archive size")
            client = stream.downloads.Client(obj, attempts=2, before_attempt=self.meter.counter("cache"))
            self.load(client, digest, done)
        except Exception as exc:
            # Cache misses still go to the pinned original. No cache I/O gates readiness.
            self.mark("engram_cache_skipped", error=type(exc).__name__)
        finally:
            self.mark("engram_cache_released", peak_slabs=self.peak, evicted=self.evicted,
                      slab_reads=self.downloads)


class RowService(Engram):
    """Serve exact row IDs until the writer has flushed the entire table."""
    def __init__(self, source, fd, start, end, mark, digest, *, meter=None):
        super().__init__(source, fd, start, end, mark)
        self.meter = meter or stream.ReadMeter()
        self.hot = HotRows(mark, meter=self.meter)
        self.digest = digest
        self.optional = {kind: stream.downloads.Client(source.source, source.backend, attempts=1,
                                                       before_attempt=self.meter.counter(kind))
                         if isinstance(source, stream.downloads.Client) else source
                         for kind in ("prediction", "hedge")}
        self.hits = self.hedges = 0
        self.spare_slots = threading.BoundedSemaphore(80)
        self.pending = {}
        self.predicted = OrderedDict()
        self.issued = self.useful = self.avoided = 0

    def preload(self):
        self.hot.run(self.source.source, self.digest, lambda: self.complete.is_set() or self.stop.is_set())

    def serve(self, listener):
        listener.settimeout(0.5)
        width = int(os.environ.get("DS41_ENGRAM_WORKERS", "128"))
        if not 1 <= width <= 256:
            raise ValueError("invalid Engram worker count")
        with (ThreadPoolExecutor(width) as primary, ThreadPoolExecutor(80) as spare,
              ThreadPoolExecutor(64) as background):
            while not self.stop.is_set():
                try:
                    sock, _ = listener.accept()
                except socket.timeout:
                    continue
                with sock:
                    self.batch(sock, primary, spare, background)

    def read(self, row, prefix, optional=None):
        offset = self.start + row * WIDTH
        if offset + WIDTH <= prefix:
            data = os.pread(self.fd, WIDTH, offset)
        else:
            data = self.optional.get(optional, self.source).read(offset, WIDTH)
        if len(data) != WIDTH:
            raise IOError("short Engram row")
        return data

    def harvest(self, discard=False):
        # A guess has no ticket. Never join a prediction, even when it turns
        # out to be correct. The foreground can always read the pinned row.
        for row, job in list(self.pending.items()):
            if discard:
                job.cancel()
                del self.pending[row]
            elif job.done():
                del self.pending[row]
                if not job.cancelled() and job.exception() is None:
                    self.predicted[row] = job.result()
                    if len(self.predicted) > 32768:
                        self.predicted.popitem(last=False)
        if discard:
            self.predicted.clear()

    def speculate(self, hints, demand, background):
        if (not hints or self.issued >= MAX_PREDICTIONS or not self.hot.blocks
                or self.hot.reserved or self.complete.is_set()):
            return
        for row in hints:
            if len(self.pending) >= 128 or self.issued >= MAX_PREDICTIONS or not self.meter.remaining():
                break
            if (row in demand or row in self.pending or row in self.predicted
                    or self.start + (row+1) * WIDTH <= self.written or self.hot.lookup(row) is not None):
                continue
            try:
                self.pending[row] = background.submit(self.read, row, self.written, "prediction")
            except (MemoryError, RuntimeError):
                return
            self.issued += 1

    def misses(self, rows, prefix, primary, spare, hints=(), background=None):
        # A long prefill can submit thousands of rows together. Keep the
        # worker queue full without repeatedly scanning the entire batch.
        if len(rows) > 256:
            return dict(zip(rows, primary.map(lambda row: self.read(row, self.written), rows)))
        # Dedicate connections to the foreground. Race a bounded number of
        # stragglers, never queuing redundant work ahead of a new window.
        started = time.monotonic()
        pending = {primary.submit(self.read, row, prefix): row for row in rows}
        self.speculate(hints, set(rows), background)
        out = {}
        try:
            for delay, limit in ((0.045, 64), (0.080, 16), (None, 0)):
                deadline = started + delay if delay else None
                while pending:
                    timeout = max(0, deadline - time.monotonic()) if deadline else None
                    ready, _ = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                    if not ready:
                        break
                    for job in ready:
                        row = pending.pop(job)
                        if row in out:
                            continue
                        try:
                            out[row] = job.result()
                        except IOError:
                            if row not in pending.values():
                                raise
                    if len(out) == len(rows):
                        return out
                if not pending:
                    continue
                for row in dict.fromkeys(pending.values()):
                    if row in out or self.start + (row+1) * WIDTH <= self.written:
                        continue
                    if (not limit or self.hedges >= MAX_HEDGES or not self.meter.remaining()
                            or not self.spare_slots.acquire(blocking=False)):
                        break
                    try:
                        job = spare.submit(self.read, row, self.written, "hedge")
                    except (MemoryError, RuntimeError):
                        self.spare_slots.release()
                        break
                    job.add_done_callback(lambda _: self.spare_slots.release())
                    pending[job] = row
                    self.hedges += 1
                    limit -= 1
        finally:
            for job in pending:
                job.cancel()
        return out

    def batch(self, sock, primary, spare, background=None):
        sock.settimeout(30)
        op, count = REQUEST.unpack(receive(sock, REQUEST.size))
        if op == 4 and count in (0, 1):
            if count:
                self.harvest(discard=True)
            self.hot.reserve(bool(count))
            sock.sendall(b"\x01")
            return
        if op not in (3, 5) or not 1 <= count <= 16384:
            raise ValueError("invalid Engram row request")
        n = struct.unpack("<Q", receive(sock, 8))[0] if op == 5 else 0
        if n > 1536:
            raise ValueError("invalid Engram prediction count")
        rows = struct.unpack(f"<{count}Q", receive(sock, 8 * count))
        hints = struct.unpack(f"<{n}Q", receive(sock, 8 * n))
        if any(self.start + (row+1) * WIDTH > self.end for row in rows + hints):
            raise ValueError("row outside Engram")
        if self.complete.is_set():
            self.harvest(discard=True)
            sock.sendall(b"\x02")
            self.mark("engram_direct", batches=self.batches, remote=self.remote, local=self.local,
                      hits=self.hits, hedges=self.hedges, predicted=self.issued,
                      useful=self.useful, avoided=self.avoided)
            for pool in (primary, spare, background):
                if pool:
                    pool.shutdown(wait=False, cancel_futures=True)
            return
        start = time.monotonic()
        prefix = self.written
        self.harvest()
        data = {}
        missing = []
        saved = 0
        for row in dict.fromkeys(rows):
            hit = self.hot.lookup(row)
            if hit is None and row in self.predicted:
                hit = self.predicted.pop(row)
                saved += 1
            if hit is None:
                missing.append(row)
            else:
                data[row] = hit
        self.hits += len(data) - saved
        self.useful += saved
        self.avoided += int(saved > 0 and not missing)
        local = sum(self.start + (row+1) * WIDTH <= prefix for row in missing)
        self.local += local
        self.remote += len(missing) - local
        if missing:
            data.update(self.misses(missing, prefix, primary, spare, hints, background))
        sock.sendall(b"\x01" + b"".join(data[row] for row in rows))
        self.batches += 1
        if self.batches <= 12 or self.batches % 32 == 0:
            self.mark("engram_rows", batches=self.batches, remote=self.remote, local=self.local,
                      hits=self.hits, hedges=self.hedges, written=prefix - self.start,
                      predicted=self.issued, useful=self.useful, avoided=self.avoided,
                      last_rows=count, last_remote=len(missing)-local,
                      last_ms=round((time.monotonic()-start)*1000, 2))
