"""Measure GCS range reads into real CPU, GPU and file allocations on GCE."""
import argparse
import concurrent.futures as cf
import ctypes as ct
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import re
from pathlib import Path
import shutil
import struct
import threading
import time
from urllib.parse import quote, unquote, urlsplit

import requests

try:
    if __package__:
        from . import ds41_download as downloads
    else:
        import ds41_download as downloads
except ModuleNotFoundError as e:
    # Legacy v1 boots and historical one-file probes inject only stream.py.
    if e.name != "ds41_download":
        raise
    downloads = None

MIB = 1 << 20
BUCKET = os.environ.get("BUCKET", "")
PREFIX = "native-1214/DeepSeek-V4.1-Flash-1214-"
GENERATIONS = tuple(os.environ.get("DS41_GENERATION_" + part, "") for part in ("01", "02"))
PACK_ID = "55421a919b0093208d370a3c87ed36bb8e544f8cdcc198feaff9d1dd8bf75b6b"
LOCAL = threading.local()


class BudgetExhausted(IOError):
    """No more optional GCS calls on this guest."""


class ReadMeter:
    """One launch. Count application attempts, including failed and raced reads."""
    OPTIONAL = ("prediction", "hedge", "cache")
    KINDS = OPTIONAL + ("metadata", "bulk", "engram", "experts", "foreground", "replay")
    LIMIT = 20_000

    def __init__(self, limit=LIMIT, *, shared=False):
        if not 0 <= limit <= self.LIMIT:
            raise ValueError(f"optional GET limit must be in 0..{self.LIMIT}")
        self.limit = limit
        # The legacy native writer forks after reading the two headers.
        ctx = mp.get_context("fork") if shared else None
        self.lock = ctx.Lock() if ctx else threading.Lock()
        n = len(self.KINDS) * 2
        self.counts = ctx.RawArray("Q", n) if ctx else [0] * n

    def remaining(self):
        with self.lock:
            return self.limit - sum(self.counts[:len(self.OPTIONAL)])

    def record(self, kind, attempts=1, retries=0):
        i = self.KINDS.index(kind)
        with self.lock:
            if i < len(self.OPTIONAL) and sum(self.counts[:len(self.OPTIONAL)]) + attempts > self.limit:
                raise BudgetExhausted("optional storage allowance spent")
            self.counts[i] += attempts
            self.counts[i+len(self.KINDS)] += retries

    def counter(self, kind):
        return lambda attempt: self.record(kind, retries=int(attempt > 0))

    def snapshot(self):
        with self.lock:
            counts = self.counts[:]
        return dict(attempts=dict(zip(self.KINDS, counts)),
                    retries=dict(zip(self.KINDS, counts[len(self.KINDS):])),
                    optional=sum(counts[:len(self.OPTIONAL)]), limit=self.limit)


def require_iowa():
    response = requests.get("http://metadata.google.internal/computeMetadata/v1/instance/zone",
                            headers={"Metadata-Flavor": "Google"}, timeout=5, allow_redirects=False)
    response.raise_for_status()
    zone = response.text.strip().rsplit("/", 1)[-1]
    if response.headers.get("Metadata-Flavor") != "Google" or zone.rpartition("-")[0] != "us-central1":
        raise RuntimeError("model transfers require an Iowa (us-central1) VM")


def source_for(obj):
    """Adapt a checked Basalt part without a second metadata request."""
    bucket, _, name = urlsplit(obj.url).path.removeprefix("/storage/v1/b/").partition("/o/")
    credentials = downloads.Credentials(token, obj.headers["Authorization"].removeprefix("Bearer "))
    source = downloads.Source.gcs(bucket, unquote(name), obj.generation, obj.size, credentials)
    if source.url != obj.url:
        raise ValueError("unexpected storage URL")
    return source


def client_for(obj, backend=None, *, kind="bulk"):
    backend = backend or os.environ.get("DS41_DOWNLOAD_BACKEND", "auto")
    if downloads is None:
        if backend not in ("auto", "python"):
            raise RuntimeError("missing ds41_download package")
        return obj
    meter = getattr(obj, "meter", None)
    client = downloads.Client(source_for(obj), backend)
    if meter:
        client.before_attempt = meter.counter(kind)
    return client


def token():
    response = requests.get(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"}, timeout=5)
    response.raise_for_status()
    return response.json()["access_token"]


def require_native():
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]+[a-z0-9]", BUCKET):
        raise ValueError("set BUCKET to a bucket name without gs://")
    if not all(re.fullmatch(r"[1-9][0-9]*", gen) for gen in GENERATIONS):
        raise ValueError("set DS41_GENERATION_01 and DS41_GENERATION_02 to your native object generations")


class Object:
    def __init__(self, number, auth, *, session=requests, meter=None):
        name = quote(f"{PREFIX}{number:02d}.basalt", safe="")
        self.url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o/{name}"
        self.headers = {"Authorization": "Bearer " + auth, "Accept-Encoding": "identity"}
        self.meter = meter
        if meter:
            meter.record("metadata")
        response = session.get(self.url, headers=self.headers, timeout=30, allow_redirects=False)
        response.raise_for_status()
        meta = response.json()
        if meta.get("storageClass") != "STANDARD":
            raise ValueError("native model must use Standard storage")
        self.generation = meta["generation"]
        self.size = int(meta["size"])
        self.url += "?alt=media&generation=" + self.generation

    def read(self, start, size, *, block=None, timing=None):
        """One exact range. block=0 reproduces Requests' default response assembly."""
        if start < 0 or size <= 0 or start + size > self.size:
            raise ValueError("range outside object")
        if start == 0 and size == 65536 and hasattr(self, "header"):
            return self.header
        if not hasattr(LOCAL, "session"):
            LOCAL.session = requests.Session()
        end = start + size - 1
        begin = time.monotonic()
        for attempt in range(5):
            try:
                if self.meter:
                    self.meter.record("metadata" if not hasattr(self, "header") else "bulk", retries=int(attempt > 0))
                with LOCAL.session.get(
                        self.url, headers={**self.headers, "Range": f"bytes={start}-{end}"},
                        stream=True, timeout=(10, 90), allow_redirects=False) as response:
                    headers = time.monotonic()
                    response.raise_for_status()
                    if (response.status_code != 206 or
                            response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}" or
                            response.headers.get("Content-Encoding", "identity").lower() != "identity" or
                            int(response.headers.get("Content-Length", size)) != size):
                        raise ValueError("GCS did not return the exact requested range")
                    # Each response already has a bounded destination. Avoid iterating through
                    # hundreds of 10 KiB pieces and retaining them alongside the joined bytes.
                    if block == 0:
                        data = response.content
                    else:
                        chunks = response.iter_content(chunk_size=min(block or size, size))
                        data = b"".join(chunks)
                    if len(data) != size:
                        raise IOError("short or oversized range response")
                    if timing is not None:
                        timing(headers - begin, time.monotonic() - headers, attempt)
                    return data
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)


def open_pair(meter=None):
    """Fetch both generations and headers in parallel, reusing each metadata connection."""
    require_native()
    require_iowa()
    auth = token()

    def open_part(i):
        with requests.Session() as session:
            LOCAL.session = session
            try:
                part = Object(i, auth, session=session, meter=meter)
                if part.generation != GENERATIONS[i - 1]:
                    raise ValueError("unexpected native pack object generation")
                part.header = part.read(0, 65536)
                return part
            finally:
                del LOCAL.session

    with cf.ThreadPoolExecutor(2) as pool:
        return list(pool.map(open_part, (1, 2)))


def sections(parts):
    result = {}
    identity = None
    for i, part in enumerate(parts):
        header = part.read(0, 65536)
        magic, version, count, size, number, extra, _, pack = struct.unpack_from("<8sIIQBB6s32s", header)
        if (magic, version, size, number, extra) != (b"BASALTMF", 3, part.size, i, 1):
            raise ValueError("unexpected Basalt v3 header")
        if i and pack != identity:
            raise ValueError("pack identity mismatch")
        if i:
            continue
        identity = pack
        digest = hashlib.sha256()
        for j in range(count):
            name, offset, length, sha, index = struct.unpack_from("<64sQQ32sB", header, 64 + 128*j)
            name = name.rstrip(b"\0")
            digest.update(name + b"\0" + struct.pack("<BQQ", index, offset, length) + sha)
            if offset < 65536 or offset + length > parts[index].size or name in result:
                raise ValueError("invalid section bounds or duplicate")
            result[name] = (parts[index], offset, length, sha.hex())
        if digest.digest() != identity:
            raise ValueError("bad section table digest")
    if identity.hex() != PACK_ID:
        raise ValueError("unexpected native pack")
    return result


def transfer_sections(parts, backend=None):
    if tuple(p.generation for p in parts) != GENERATIONS:
        raise ValueError("unexpected source generations")
    table = sections(parts)
    for name in (b"experts", b"engram"):
        part, start, size, digest = table[name]
        table[name] = (client_for(part, backend), start, size, digest)
    return table


class GPU:
    def __init__(self, size):
        self.lib = ct.CDLL("libcuda.so.1")
        self.ctx = ct.c_void_p()
        self.ptr = ct.c_uint64()
        self.call("cuInit", 0)
        self.call("cuDevicePrimaryCtxRetain", ct.byref(self.ctx), 0)
        self.bind()
        self.call("cuMemAlloc_v2", ct.byref(self.ptr), ct.c_size_t(size))

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA error {status}")

    def bind(self):
        self.call("cuCtxSetCurrent", self.ctx)

    def write(self, offset, data):
        self.bind()
        ptr = ct.c_char_p(data) if isinstance(data, bytes) else ct.c_void_p(ct.addressof(ct.c_char.from_buffer(data)))
        self.call("cuMemcpyHtoD_v2", ct.c_uint64(self.ptr.value + offset),
                  ptr, ct.c_size_t(len(data)))

    def read(self, offset, size):
        self.bind()
        buffer = ct.create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", buffer, ct.c_uint64(self.ptr.value + offset), ct.c_size_t(size))
        return buffer.raw


def transfer(section, start, size, workers, chunk, write, finish, epoch):
    obj, base, total, _ = section
    if start < 0 or start + size > total:
        raise ValueError("transfer outside section")
    def copy(offset):
        data = obj.read(base + start + offset, min(chunk, size - offset))
        write(offset, data)
        if offset == 0:
            return data[:4096]
    with cf.ThreadPoolExecutor(workers) as pool:
        samples = list(pool.map(copy, range(0, size, chunk)))
    finish()
    elapsed = time.monotonic() - epoch
    return {"bytes": size, "seconds": elapsed, "GiB_s": size / elapsed / (1024*MIB)}, samples[0]


def disk_write(fd, offset, data):
    while data:
        written = os.pwrite(fd, data, offset)
        if not written:
            raise IOError("short disk write")
        offset += written
        data = memoryview(data)[written:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ram-mib", type=int, default=0)
    parser.add_argument("--gpu-mib", type=int, default=0)
    parser.add_argument("--engram-mib", type=int, default=0, help="-1 for the complete table")
    parser.add_argument("--output", type=Path, help="new file on mounted local NVMe")
    parser.add_argument("--workers", type=int, default=8, help="per destination")
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--backend", choices=("auto", "curl", "grpc", "python"))
    args = parser.parse_args()
    if (min(args.ram_mib, args.gpu_mib) < 0 or args.engram_mib < -1 or
            min(args.workers, args.chunk_mib) < 1 or bool(args.output) != bool(args.engram_mib)):
        parser.error("use positive worker/chunk sizes and specify --output exactly for disk runs")
    begin = time.monotonic()
    parts = open_pair()
    table = transfer_sections(parts, args.backend)
    experts, engram = table[b"experts"], table[b"engram"]
    sizes = [args.ram_mib*MIB, args.gpu_mib*MIB,
             engram[2] if args.engram_mib == -1 else args.engram_mib*MIB]
    if sum(sizes[:2]) > experts[2] or sizes[2] > engram[2] or not any(sizes):
        parser.error("select nonempty ranges within the two sections")
    available = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines()
                         if x.startswith("MemAvailable:"))) * 1024
    if sizes[0] + (6*1024 + 3*args.chunk_mib*args.workers*sum(map(bool, sizes)))*MIB > available:
        parser.error("insufficient free RAM for payload, workers and OS")
    tasks = {}
    noop = lambda: None
    if sizes[0]:
        ram = mmap.mmap(-1, sizes[0])
        tasks["ram"] = (experts, 0, sizes[0], lambda i, b: ram.__setitem__(slice(i, i+len(b)), b),
                        noop, lambda n: ram[:n])
    if sizes[1]:
        gpu = GPU(sizes[1])
        tasks["vram"] = (experts, sizes[0], sizes[1], gpu.write, noop, lambda n: gpu.read(0, n))
    if sizes[2]:
        if (args.output.parent.stat().st_dev == os.stat("/").st_dev or
                shutil.disk_usage(args.output.parent).free < sizes[2] + 1024*MIB):
            parser.error("use a separate scratch filesystem with sufficient free space")
        fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        tasks["engram"] = (engram, 0, sizes[2], lambda i, b: disk_write(fd, i, b),
                           lambda: os.fsync(fd), lambda n: os.pread(fd, n, 0))
    epoch = time.monotonic()
    results = {}
    with cf.ThreadPoolExecutor(len(tasks)) as pool:
        futures = {name: pool.submit(transfer, section, offset, size, args.workers, args.chunk_mib*MIB,
                                     write, finish, epoch)
                   for name, (section, offset, size, write, finish, _) in tasks.items()}
        for name, future in futures.items():
            results[name], sample = future.result()
            if tasks[name][-1](len(sample)) != sample:
                raise IOError(f"{name} destination sample mismatch")
    if sizes[2]:
        os.close(fd)
    print(json.dumps({"generations": [p.generation for p in parts], "workers_per_path": args.workers,
                      "backend": getattr(experts[0], "backend", "python"),
                      "chunk_mib": args.chunk_mib, "setup_seconds": epoch - begin, "paths": results,
                      "transfer_seconds": max(r["seconds"] for r in results.values()),
                      "expected_full_engram_sha256": engram[3]}, indent=2))


if __name__ == "__main__":
    main()
