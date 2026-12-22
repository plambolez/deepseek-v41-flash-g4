"""One private streaming image, one pinned index, no expert file fallback."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
import errno
import hashlib
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import threading
import time

import requests
import stream
from . import fmx
from .elastic import RowService
from .sidecar import Engram, receive


def check_hole(fd, experts):
    """Linux ext4 on the scratch stripe reports the first byte backed by data."""
    _, start, end = experts
    try:
        pos = os.lseek(fd, start, os.SEEK_DATA)
    except OSError as exc:
        if exc.errno != errno.ENXIO:
            raise
        pos = os.fstat(fd).st_size
    if pos < end or os.fstat(fd).st_size < end:
        raise IOError("native expert extent is populated or truncated")


def handoff(sock, layout, generation, oracle, mark, meter=None):
    sock.settimeout(300)
    hello = struct.unpack("<5Q", receive(sock, 40))
    if hello != (generation, layout.stride, layout.ram_bytes, layout.gpu_bytes, int(oracle)):
        raise ValueError("FMX1 plan mismatch")
    token = stream.token().encode()
    sock.sendall(struct.pack("<Q", len(token)) + token)
    mark("expert_stream_start", oracle=oracle)
    host, device, staging, copied, landed, locked, jobs, retries = struct.unpack("<8Q", receive(sock, 64))
    if not 0 < jobs <= fmx.LAYERS * fmx.EXPERTS or retries > jobs * 3:
        raise IOError("invalid FMX1 request counts")
    if meter:
        meter.record("replay" if oracle else "experts", jobs + retries, retries)
    if not oracle and (host != layout.warm_bytes + layout.cold_bytes or device != layout.device_bytes):
        raise IOError("incomplete FMX1 payload")
    mark("expert_stream_ready", oracle=oracle, host_bytes=host, device_bytes=device,
         stage_bytes=staging, gpu_copy_s=copied / 1e6, all_ranges_s=landed / 1e6,
         registered_bytes=locked, disk_bytes=0, requests=jobs, retries=retries)


class GpuMemory(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ("total", "free", "used")]


def monitor(stop, engine, mark):
    # VmLck and VmPin need not include NVIDIA driver registrations. Report
    # actual registration sizes from the engine independently.
    lib = ct.CDLL("libnvidia-ml.so.1")
    handle = ct.c_void_p()
    if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)):
        raise RuntimeError("NVML unavailable")
    gpu = GpuMemory()
    last = 0
    peak = {}
    while not stop.is_set():
        values = {}
        for path in (Path("/proc/meminfo"), Path(f"/proc/{engine[0]}/status") if engine else None):
            if path:
                try:
                    for line in path.read_text().splitlines():
                        name, _, value = line.partition(":")
                        if name in ("MemTotal", "MemAvailable", "Dirty", "Writeback", "Mlocked",
                                    "VmLck", "VmPin", "VmHWM", "VmRSS"):
                            values[name] = int(value.split()[0]) * 1024
                except FileNotFoundError:
                    pass
        if lib.nvmlDeviceGetMemoryInfo(handle, ct.byref(gpu)):
            raise RuntimeError("GPU memory query failed")
        values["gpu_free"] = gpu.free
        for key, n in values.items():
            reduce = min if key in ("MemAvailable", "gpu_free") else max
            peak[key] = reduce(peak.get(key, n), n)
        if time.monotonic() - last >= 1:
            mark("memory", **peak)
            last = time.monotonic()
        stop.wait(0.1)
    mark("memory", **peak)
    lib.nvmlShutdown()


def split_dense(parts, initial, sections):
    """Keep the tokenizer, section tables, layout and tensor directory ahead of the weights."""
    header = [r for r in initial if r[0] == 0] + [(1, 0, 65536)]
    dense = []
    for name in (b"meta", b"gguf", b"vision/mmproj"):
        obj, start, size, _ = sections[name]
        if (obj is not parts[1] or size <= 0 or start < 65536 or
                not any(i == 1 and lo <= start and start + size <= hi for i, lo, hi in initial)):
            raise ValueError("unexpected part 2 section")
        (header if name == b"meta" else dense).append((1, start, start + size))
    return header, dense


# Planning reads two blocks of the pinned 1214 pack. The DSpark directory
# ends at byte 5,263,936. Its mask is token 128799 in token_embd.weight
# (offset 1,078,370,304 in the main GGUF, 5120 BF16 values per row).
BLOCK = 8 << 20
MASK_BLOCK = (1078370304 + 128799 * 5120 * 2) // BLOCK * BLOCK
MASK_SHA = "1c5f81b3aa7fbb99d368a3539fb72c7f86a1dc4faa4381bf86190bd1ba376b5a"
DIRECTORY_SHA = "71a3b786e46ccb6eadc175ede983c057e344edbea48d748a114e9ca1e7d19cf9"


def verify_range(fd, start, size, expected):
    digest = hashlib.sha256()
    for pos in range(start, start + size, BLOCK):
        length = min(BLOCK, start + size - pos)
        data = os.pread(fd, length, pos)
        if len(data) != length:
            raise IOError("short DSpark read")
        digest.update(data)
    if digest.hexdigest() != expected:
        raise ValueError("DSpark digest mismatch")


def prepare_draft(pack, part, section, initial, fds, dense, stage, check, mark):
    obj, start, size, digest = section
    _, main, end = dense[0]
    mask = main + MASK_BLOCK
    if (obj is not part or size <= BLOCK or start < end or mask + BLOCK > end
            or start + size > dense[1][1]
            or not any(i == 1 and lo <= start and start + size <= hi for i, lo, hi in initial)):
        raise ValueError("unexpected DSpark section")
    stage(fds, [(1, start, start + BLOCK), (1, mask, mask + BLOCK)], check)
    verify_range(fds[1], start, BLOCK, DIRECTORY_SHA)
    verify_range(fds[1], mask, BLOCK, MASK_SHA)
    Path(str(pack) + ".dspark.plan").touch(exist_ok=False)
    mark("draft_plan_ready")
    # Never overwrite the mask embedding while the engine is reading it.
    return [(1, main, mask), (1, mask + BLOCK, end), *dense[1:]], (start, size, digest)


def start_resident(layout, paths, fds, dense, stage, check, launch, mark, draft=None):
    # The optional editor uses its own writable mappings and FP32 scratch.
    # Keep that step separate from the row archive's large CUDA registrations.
    editing = layout.row_aligned and os.getenv("DS41_ABLITERATE") == "1"
    loaded = None if editing else launch(False)

    def guard():
        check()
        if loaded is not None and loaded.done():
            loaded.result()

    if layout.row_aligned:
        # Planning can pin expert RAM before Basalt checks .dense.ready.
        # Complete each 8 MiB write before recycling its worker, retaining
        # clean cached pages for the engine. Engram keeps its original fd.
        fd = os.open(paths[1], os.O_WRONLY | os.O_DSYNC)
        try:
            writers = [fds[0], fd]
            if draft:
                start, size, digest = draft
                stage(writers, [(1, start + BLOCK, start + size)], guard)
                # Hash the complete local section while the same bounded
                # downloader fills the main weights and vision projector.
                with ThreadPoolExecutor(1) as pool:
                    verified = pool.submit(verify_range, fds[1], start, size, digest)
                    stage(writers, dense, guard)
                    verified.result()
            else:
                stage(writers, dense, guard)
        finally:
            os.close(fd)
    else:
        stage(fds, dense, guard)
    if layout.row_aligned:
        os.fsync(fds[1])
        guard()
        mark("dense_flushed")
    if draft:
        Path(str(paths[0]) + ".dspark.ready").write_text(digest)
        mark("draft_ready", bytes=size, sha256=digest)
    Path(str(paths[0]) + ".dense.ready").touch(exist_ok=False)
    mark("metadata_dense_ready")
    return launch(False) if loaded is None else loaded


def server_profile(row, draft, oracle):
    env = dict(FASTMX_WINDOW="8" if draft else "1", FASTMX_KERNEL="3" if row else "2",
               FASTMX_STAGE="4" if row else "8", FASTMX_CHUNK="1024" if row else "256")
    args = ["--spec", "8" if draft else "0"]
    if row:
        args += ["--suffix-draft", "3", "--reproducible",
                 "--conversation-cache-mib", "512", "--conversation-cache-slots", "4"]
    if draft:
        args += ["--draft-experts", "32"]
        if not oracle:
            env["FASTMX_TILE"] = "16"
    return env, args


def serve(spec, paths, parts, initial, bulk, stage, mark):
    pack = paths[0]
    root = pack.parent
    directory = root / "fmx"
    experts, table = bulk
    generation = int(spec.rpartition("#")[2])
    meter = parts[0].meter
    verify = os.getenv("DS41_FMX_VERIFY") == "1"
    if int(Path("/proc/meminfo").read_text().split("SwapTotal:")[1].split()[0]):
        raise RuntimeError("FMX1 requires a guest without swap")
    if experts[1:] != (14680064, 14680064 + 18800640 * fmx.LAYERS * fmx.EXPERTS):
        raise ValueError("wrong native expert extent")
    for idx, start, stop in initial:
        if idx == 0 and stop > experts[1] and start < experts[2]:
            raise ValueError("attempted expert staging")
    process = None
    monitored = []
    engine = []
    stop = threading.Event()

    def check():
        for future in monitored:
            if future.done():
                future.result()
                raise RuntimeError("FMX1 service exited")
        if process and process.poll() is not None:
            raise RuntimeError(f"server exited ({process.returncode})")

    def terminate():
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(5))
        stack.callback(stop.set)
        monitored.append(pool.submit(monitor, stop, engine, mark))
        planned = pool.submit(fmx.prepare, spec, directory, stream.source_for(parts[0]),
                              swap=os.getenv("DS41_FMX_SWAP", "1") != "0", meter=meter)
        files = [stack.enter_context(path.open("x+b")) for path in paths]
        for file, obj in zip(files, parts):
            file.truncate(obj.size)
        fds = [file.fileno() for file in files]
        sections = stream.sections(parts)
        header, dense = split_dense(parts, initial, sections)
        stage(fds, header, check)
        mark("metadata_ready")
        layout = planned.result()
        check_hole(fds[0], experts)
        mark("expert_plan", generation=generation, disk_bytes=0, **layout.summary())
        draft = None
        if layout.row_aligned and os.getenv("DS41_FMX_PLAIN") != "1":
            dense, draft = prepare_draft(pack, parts[1], sections[b"dspark/gguf"], initial,
                                         fds, dense, stage, check, mark)
        Path(str(pack) + ".streaming").touch(exist_ok=False)

        def listen(suffix):
            listener = stack.enter_context(socket.socket(socket.AF_UNIX))
            listener.bind(str(pack) + suffix)
            listener.listen(4)
            listener.settimeout(0.5)
            return listener

        data, control = listen(".sock"), listen(".sock.ctl")
        pages = stream.client_for(parts[1], os.environ.get("DS41_ENGRAM_BACKEND"), kind="foreground")
        elastic = bool(draft) and os.getenv("DS41_ENGRAM_ELASTIC", "1") != "0"
        if elastic:
            engram = RowService(pages, fds[1], *table[1:], mark, sections[b"engram"][3], meter=meter)
            engram.hot.priming = True
        else:
            engram = Engram(pages, fds[1], *table[1:], mark)
        stack.callback(engram.stop.set)
        monitored.append(pool.submit(engram.serve, control))
        stack.callback(terminate)

        def report(oracle):
            while not stop.is_set():
                try:
                    sock, _ = data.accept()
                except socket.timeout:
                    continue
                with sock:
                    engine[:] = [struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]]
                    handoff(sock, layout, generation, oracle, mark, meter)
                    # Most free RAM during startup belongs to outstanding expert
                    # allocations. Grow beyond the priority prefix only after registration.
                    if elastic and not oracle:
                        engram.hot.priming = False
                break
            while not stop.is_set():
                try:
                    state = requests.get("http://127.0.0.1:8080/health", timeout=1).json()
                    if state.get("loaded") is True and not state.get("loading"):
                        check_hole(fds[0], experts)
                        mark("loaded", oracle=oracle, disk_bytes=0)
                        return
                except requests.RequestException:
                    pass
                stop.wait(0.05)

        def launch(oracle):
            nonlocal process
            profile, args = server_profile(layout.row_aligned, bool(draft), oracle)
            env = dict(os.environ, FASTMX_DIR=str(directory), FASTMX_COLD="pin", FASTMX_COLD_OVERLAP="1",
                       **profile,
                       OMP_WAIT_POLICY="PASSIVE", OMP_DYNAMIC="FALSE", MALLOC_MMAP_THRESHOLD_="131072")
            env["DS41_ENGRAM_ELASTIC"] = str(int(elastic))
            if "FASTMX_TILE" not in profile:
                env.pop("FASTMX_TILE", None)
            trace = root / "routes.csv"
            if verify:
                env["FASTMX_ORACLE" if oracle else "FASTMX_TRACE"] = str(trace)
            mark("server_start", oracle=oracle, spec=8 if draft else 0, **profile)
            process = subprocess.Popen([
                # Use the same entry point as basalt serve. The immutable
                # interpreter and package versions were checked at capture.
                "/opt/basalt/.venv/bin/python", "-m", "serve.server",
                "--engine-bin", "/opt/basalt/bin/basalt", "--model", str(pack), "--alias", "ds41",
                "--host", "127.0.0.1", "--port", "8080", "--vision", "dynamic",
                "--gpu", "0", "--max-context", "131072", "--kv", "fp8", "--max-running", "1",
                *args, "--diag-tier-frozen", "--diag-tier-ram", "0", "--diag-tier-vram", "6",
            ], env=env, start_new_session=True)
            return pool.submit(report, oracle)

        loaded = start_resident(layout, paths, fds, dense, stage, check, launch, mark, draft)
        if elastic:
            # Overlap the index and first sixteen slabs with the tail of
            # expert streaming. Neither API readiness nor a request waits here.
            pool.submit(engram.preload)

        def check_start():
            check()
            if loaded.done():
                loaded.result()

        stage(fds, [table], check_start, engram)
        os.fsync(fds[1])
        check_start()
        check_hole(fds[0], experts)
        mark("engram_ready", table_bytes=table[2] - table[1], disk_bytes=0)
        engram.complete.set()
        while True:
            check_start()
            if verify and (root / "start-oracle").is_file():
                loaded.result()
                terminate()
                check_hole(fds[0], experts)
                mark("resident_stopped", disk_bytes=0)
                loaded = launch(True)
                verify = False
            time.sleep(0.25)
