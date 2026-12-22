"""Replay a frozen workload or native fixtures on a warm, disposable FMX1 guest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import ctypes as ct
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import signal
import socket
import struct
import subprocess as sp
import sys
import threading
import time

import requests
import run
from workload import client

ROOT = Path("/mnt/ds41")
MODEL = ROOT / "models"
# The boot archive supplies no resident expert bytes to subsequent runs.
# Each trial opens its own generation, table, placement and supervisor.
ARCHIVES = {
    "2016d": (os.environ.get("DS41_LEGACY_INDEX"),
              "33ead40c26cc6442a81ea2b447c485b4f1dfdeabb905beb5855ac4d3612b7ec8",
              "07e2fbcfbd46b0933551aeff16c56f5d81367ea5d2567dc7f21b9178a56fd7e4"),
    "row": (os.environ.get("DS41_FMX_INDEX"),
            "5ce6cbc57fb7e004031ace5a974477c32f8a765bce1a72d03286e85a09abc819",
            "b6c8d121a37e82700d9bebe17ec6a3997836180ecc33177200c19dd5139eb68c"),
}
PORT = 18241
API = f"http://127.0.0.1:{PORT}"
GUEST = Path("/opt/ds41")
BASALT = Path("/opt/basalt")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def mark(event, **info):
    print(json.dumps(dict(event=event, time=time.monotonic(), **info)), flush=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def draft_marker(pack):
    """Production verifies DSpark at boot. Older guests can stage it on demand."""
    ready = Path(str(pack) + ".dspark.ready")
    return ready if ready.exists() else pack.parent / "dspark.ready"


def stage_draft(parts, paths, section):
    obj, start, n, digest = section
    require(obj is parts[1] and start >= 65536 and n > 0 and start+n <= obj.size, "bad drafter extent")
    ready = draft_marker(paths[0])
    if ready.exists():
        require(ready.read_text() == digest, "drafter digest mismatch")
        mark("draft_reused", bytes=n, sha256=digest)
        return
    with paths[1].open("r+b") as f:
        writer = runpy.run_path(str(GUEST / "start-serving"))["RangeWriter"]
        writer(parts, [None, f.fileno()]).stage([(1, start, start+n)], lambda: None, None)
        os.fsync(f.fileno())
        h = hashlib.sha256()
        for i in range(0, n, 8 << 20):
            h.update(os.pread(f.fileno(), min(8 << 20, n-i), start+i))
        require(h.hexdigest() == digest, "drafter digest mismatch")
    ready.write_text(digest)
    mark("draft_ready", bytes=n, sha256=digest)


def prepare_archive(name, directory, source):
    from loader import fmx
    index, table, placement = ARCHIVES[name]
    layout = fmx.prepare(index, directory, source)
    require(sha(directory/"tables.bin") == table and sha(directory/"placement") == placement
            and layout.stride == 16406528, "unexpected placement")
    mark("archive", index=index, **layout.summary())
    return layout


def check_registration(home, layout, locked):
    """Check all paired RAM, including whole slots displaced by GPU-resident CPU1."""
    expected = layout.cold_bytes + layout.host_padding
    if layout.row_aligned:
        logs = list(home.rglob("engine.log"))
        require(len(logs) == 1, "missing or ambiguous engine placement log")
        report = logs[0].read_text(errors="replace")
        move = re.search(r"fastmx placement compact=(\d+) displaced=(\d+)", report)
        if move:
            compact, displaced = map(int, move.groups())
            require(0 < compact <= layout.placement.count(0) and displaced <= layout.placement.count(1),
                    "impossible physical placement")
            expected += displaced * layout.stride
            pin = re.search(r"fastmx compact registered_bytes=(\d+) cold_bytes=(\d+)", report)
            require(pin and int(pin[1]) > 0 and int(pin[2]) == expected and
                    int(pin[1]) + expected <= 144 << 30, "invalid compact registration")
    require(locked == expected, "unpinned cold RAM")


def sample_archive(parts, experts, name):
    """Make bench.cu inputs in tmpfs directly from pinned hot, cold and native ranges."""
    import stream
    from ds41_download import Client
    from loader import fmx
    dest = Path("/dev/shm/fmxbench" if name == "2016d" else "/dev/shm/fmxbench-" + name)
    dest.mkdir(mode=0o700)
    layout = prepare_archive(name, dest/"fmx", stream.source_for(parts[0]))
    (dest/"fmx/zeros-merged").touch()
    blob = 18_800_640
    with (dest/"replay.bin").open("xb") as replay:
        def copy(i):
            layer = (0, 5, 11, 17, 22, 28, 33, 39)[i]
            cold = i % 2
            start = layer * fmx.EXPERTS
            e = layout.placement[start:start+fmx.EXPERTS].index(3 if cold else 1)
            name = fmx.key("cpu" if cold else "gpu", layer)
            offsets = fmx.INDEX.unpack((dest/"fmx"/name).read_bytes())
            n = offsets[e+1] - offsets[e]
            packet = Client(layout.sources[name], "curl").read(offsets[e], n)
            native = stream.client_for(parts[0], "curl").read(experts[1]+(start+e)*blob, blob)
            (dest/"fmx"/str(i)).write_bytes(packet)
            # Only fill the eight checked native blobs in the replay format.
            off = (blob+20492)*(1+i+i//2)+20492
            require(os.pwrite(replay.fileno(), native, off) == blob, "short replay write")

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(copy, range(8)))
    mark("sample_ready", directory=str(dest))


def inputs():
    import stream
    from loader.fmx_guest import check_hole
    events = [json.loads(line) for line in Path("/var/log/ds41/events.jsonl").read_text().splitlines()]
    require(any(r["event"] == "engram_ready" and r["disk_bytes"] == 0 for r in events), "wait for Engram flush")
    approved = {int(v[0].rsplit("#", 1)[1]) for v in ARCHIVES.values() if v[0]}
    require(any(r["event"] == "expert_plan" and r["generation"] in approved for r in events),
            "uncertified archive at boot")
    parts = stream.open_pair()
    paths = sorted(MODEL.glob("*.basalt"))
    require(len(paths) == 2, "expected one native pair")
    for p, obj in zip(paths, parts):
        with p.open("rb") as f:
            require(p.stat().st_size == obj.size and f.read(65536) == obj.header, "native pair mismatch")
    sections = stream.sections(parts)
    _, offset, size, _ = sections[b"experts"]
    experts = (0, offset, offset + size)
    with paths[0].open("rb") as f:
        check_hole(f.fileno(), experts)
    return parts, paths, sections, experts


def sample(stop, pid, path):
    from loader.fmx_guest import GpuMemory
    lib = ct.CDLL("libnvidia-ml.so.1")
    h = ct.c_void_p()
    require(not lib.nvmlInit_v2() and not lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(h)), "NVML init")
    mem = GpuMemory()
    try:
        with path.open("x", buffering=1) as out:
            print("time,free_vram,available,rss,hwm", file=out)
            while not stop.is_set():
                require(not lib.nvmlDeviceGetMemoryInfo(h, ct.byref(mem)), "NVML read")
                try:
                    data = Path("/proc/meminfo").read_text() + Path(f"/proc/{pid}/status").read_text()
                except FileNotFoundError:
                    break
                values = {k:int(v)*1024 for k, v in re.findall(r"^(VmRSS|VmHWM|MemAvailable):\s+(\d+)", data, re.M)}
                print(time.monotonic(), mem.free, values["MemAvailable"], values.get("VmRSS", 0),
                      values.get("VmHWM", 0), sep=",", file=out)
                stop.wait(0.01)
    finally:
        lib.nvmlShutdown()


def server(home, args, pack, sha256):
    env = dict(os.environ, HOME=str(home), FASTMX_DIR=str(home/"fmx"), FASTMX_COLD="pin",
               FASTMX_COLD_OVERLAP="1", FASTMX_WINDOW=str(max(1, args.spec)), FASTMX_KERNEL=str(args.kernel),
               FASTMX_STAGE=str(args.stage), FASTMX_CHUNK=str(args.short_chunk), FASTMX_SWAP_THRESHOLD=str(args.swap_threshold),
               OMP_WAIT_POLICY="PASSIVE", OMP_DYNAMIC="FALSE", MALLOC_MMAP_THRESHOLD_="131072")
    for key in ("FASTMX_TRACE", "FASTMX_ORACLE", "FASTMX_IO", "FASTMX_PROFILE", "FASTMX_TILE",
                "FASTMX_LARGE_ORACLE", "FASTMX_MAX_CHUNK", "FASTMX_CHUNK_LOG"):
        env.pop(key, None)
    if args.max_chunk:
        env["FASTMX_MAX_CHUNK"] = str(args.max_chunk)
    if args.resume_check:
        env["FASTMX_CHUNK_LOG"] = "1"
    if args.large_oracle:
        env["FASTMX_LARGE_ORACLE"] = "1"
    if args.tile and not args.oracle:
        env["FASTMX_TILE"] = str(args.tile)
    if args.oracle:
        env["FASTMX_ORACLE"] = str(args.oracle.resolve(strict=True))
    else:
        env["FASTMX_IO"] = str(home/"cold.bin")
        if args.trace:
            env["FASTMX_TRACE"] = str(home/"routes.csv")
    if args.profile:
        env["FASTMX_PROFILE"] = str(home/"layers.csv")
    cmd = [str(BASALT/".venv/bin/python"), "-m", "serve.server", "--engine-bin", str(args.engine),
           "--model", str(pack), "--alias", "ds41", "--host", "127.0.0.1", "--port", str(PORT),
           "--vision", "dynamic", "--gpu", "0", "--max-context", str(args.context), "--kv", "fp8",
           "--max-running", "1", "--spec", str(args.spec), "--diag-tier-frozen", "--diag-tier-ram", "0",
           "--diag-tier-vram", "6", "--suffix-draft", str(args.suffix)]
    if not args.adaptive:
        cmd.append("--reproducible")
    if args.spec:
        cmd.extend(["--draft-experts", "32", "--draft-log", str(home/"draft.log")])
    if args.cache_mib:
        cmd.extend(["--conversation-cache-mib", str(args.cache_mib), "--conversation-cache-slots", "4"])
    mark("launch", sha256=sha256, argv=cmd, fastmx={k:v for k,v in env.items() if k.startswith("FASTMX_")})
    with (home/"server.log").open("xb") as log:
        return sp.Popen(cmd, cwd=BASALT, env=env, stdout=log, stderr=sp.STDOUT, start_new_session=True)


def terminate(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except sp.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


@contextmanager
def loaded(home, args, parts, paths, sections, experts):
    import stream
    from loader.fmx_guest import check_hole, handoff
    from loader.sidecar import Engram
    # Link only the checked inputs. Each engine has fresh sockets, prefix
    # cache, policy state and HOME. The shared expert hole remains sparse.
    for p in paths:
        os.link(p, home/p.name)
    pack = home/paths[0].name
    if args.spec:
        os.link(draft_marker(paths[0]), str(pack)+".dspark.ready")
    layout = prepare_archive(args.archive, home/"fmx", stream.source_for(parts[0]))
    generation = int(ARCHIVES[args.archive][0].split("#")[1])
    require(not int(Path("/proc/meminfo").read_text().split("SwapTotal:")[1].split()[0]), "guest swap enabled")
    for suffix in (".streaming", ".dense.ready"):
        Path(str(pack)+suffix).touch(exist_ok=False)
    direct = threading.Event()

    def marks(event, **details):
        if event == "engram_direct":
            direct.set()
        if event == "expert_stream_ready" and not args.oracle:
            check_registration(home, layout, details["registered_bytes"])
        mark(event, **details)

    with ExitStack() as stack:
        def listen(suffix):
            listener = stack.enter_context(socket.socket(socket.AF_UNIX))
            listener.bind(str(pack)+suffix)
            listener.listen(4)
            listener.settimeout(0.5)
            return listener

        data, control = listen(".sock"), listen(".sock.ctl")
        native = stack.enter_context(pack.open("rb"))
        stripe = stack.enter_context(paths[1].open("rb"))
        _, start, size, _ = sections[b"engram"]
        reader = Engram(None, stripe.fileno(), start, start+size, marks)
        reader.complete.set()
        pool = stack.enter_context(ThreadPoolExecutor(2))
        serving = pool.submit(reader.serve, control)
        stack.callback(reader.stop.set)
        digest = sha(args.engine)
        proc = server(home, args, pack, digest)
        stack.callback(terminate, proc)
        deadline = time.monotonic()+300
        monitor = None
        while time.monotonic() < deadline:
            if serving.done():
                serving.result()
                raise RuntimeError("Engram service exited")
            if proc.poll() is not None:
                raise RuntimeError(f"server exited ({proc.returncode})")
            if not monitor:
                try:
                    sock, _ = data.accept()
                except socket.timeout:
                    continue
                with sock:
                    pid = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]
                    monitor = pool.submit(sample, reader.stop, pid, home/"memory.csv")
                    handoff(sock, layout, generation, bool(args.oracle), marks)
            try:
                status = requests.get(API+"/health", timeout=1).json()
                if status.get("loaded") and not status.get("loading"):
                    break
            except requests.RequestException:
                pass
            time.sleep(0.1)
        else:
            raise TimeoutError("load")
        check_hole(native.fileno(), experts)
        warm = run.answer(API, run.SHORT[0][1], 8)
        require(warm["answer"].strip() == "42" and direct.wait(3), "direct handoff or warm response failed")
        mark("direct_warm", positions=warm["rows"], disk_bytes=0)
        policy = "adaptive" if args.adaptive else "fixed"
        label = f"{digest}-{args.archive}-{policy}-spec{args.spec}-suffix{args.suffix}-k{args.kernel}-stage{args.stage}-ctx{args.context}"
        yield label + (f"-ram{args.cache_mib}" if args.cache_mib else "") + (f"-tile{args.tile}" if args.tile else "")
        check_hole(native.fileno(), experts)
        if args.profile:
            require((home/"layers.csv").stat().st_size > 100, "missing diagnostic layer trace")
        reader.stop.set()
        monitor.result()
        serving.result()
        mark("complete", disk_bytes=0)


def replay(home, args, label):
    def counters(name):
        stats = {}
        for file, fields in [
            ("cold.bin", ["prompt_experts", "prompt_bytes", "decode_experts", "decode_bytes"]),
            ("cold.bin.swaps", ["promotions", "eviction_bytes", "device_copy_bytes", "oversize"]),
        ]:
            if not args.oracle:
                stats.update(zip(fields, struct.unpack("<4Q", (home/file).read_bytes())))
        mark("boundary", name=name, **stats)

    def check_fixture(name, row):
        (home/(name+".json")).write_text(json.dumps(row))
        if args.compare:
            ref = json.loads((args.compare/(name+".json")).read_bytes())
            for key in ("answer", "finish", "probabilities"):
                require(row[key] == ref[key], f"{name} mismatch in {key}")
        if name == "vision":
            require(row["answer"].strip() == "Red", "vision check failed")
        mark("fixture", name=name, rows=row["rows"], timings=row["timings"],
             p95_token_delivery_ms=row["p95_token_delivery_ms"], matched=bool(args.compare))
        counters(name)

    def fixture(name, text, limit):
        check_fixture(name, run.answer(API, text, limit))

    def after(row):
        counters(row["name"])
        if args.vision and row["name"] == "resume.read":
            fixture("vision", run.vision_case(), 16)

    counters("warm")
    if args.plan:
        plan = json.loads(args.plan.read_bytes())
        require(plan["version"] == 1 and client.schedule(plan), "unknown or empty workload")
        if args.resume_check:
            if args.prime_root:
                # A different conversation shares only the system prefix.
                first = next(r for r in client.schedule(plan) if r["name"] == "chat.1")
                prime = client.request(plan, first, "ds41")
                prime["max_tokens"] = 1
                started = time.monotonic()
                with requests.post(API+"/v1/chat/completions", json=prime, stream=True, timeout=args.budget) as response:
                    response.raise_for_status()
                    client.collect(response.iter_lines(chunk_size=1), started)
                counters("prime")
            case = next(r for r in client.schedule(plan) if r["name"] == "resume.read")
            body = client.request(plan, case, "ds41")
            body.update(logprobs=True, top_logprobs=5)
            started = time.monotonic()
            with requests.post(API+"/v1/chat/completions", json=body, stream=True, timeout=args.budget) as response:
                response.raise_for_status()
                row = run.collect(response.iter_lines(chunk_size=1), started, True)
            chunks = []
            for path in home.rglob("engine.log"):
                for count, pos in re.findall(r"fastmx chunk rows=(\d+) pos=(\d+)", path.read_text()):
                    if int(pos) == 0:
                        chunks.clear()
                    chunks.append(int(count))
            # Warm-up runs first and has its own short prompt.
            rows = row["timings"]["prompt_n"]
            if args.prime_root:
                cached = row["usage"]["prompt_tokens_details"]["cached_tokens"]
                # Run both builds after the same first chat. The reference
                # recomputes the root, the candidate must actually reuse it.
                expected = args.max_chunk if args.compare else 0
                require(cached == expected and row["timings"]["cache_n"] == cached, "unexpected shared system chunk")
                row["prime"] = client.digest(prime)
                require(row["usage"]["prompt_tokens"] == rows + cached, "inconsistent prefix accounting")
                rows += cached
            require(chunks and max(chunks) == args.max_chunk, f"requested chunk did not run: {chunks}")
            # The server reserves the final prompt token for the prediction step.
            require(sum(chunks) in (rows, rows-1), f"incomplete chunk record for {rows} rows: {chunks}")
            row.update(chunks=chunks, request=client.digest(body))
            if args.compare:
                ref = json.loads((args.compare/"resume.read.json").read_bytes())
                require(ref["chunks"] == chunks and ref["request"] == row["request"], "different request or chunking")
                require(ref.get("prime") == row.get("prime"), "different preceding chat")
            issues = client.issues(case["check"], dict(row, calls=[]))
            mark("resume_check", chunks=chunks, issues=issues, digest=row["digest"], request=client.digest(body))
            check_fixture("resume.read", row)
            return 0
        require(not args.vision or "resume" in plan["families"], "vision requires a resume turn")
        require(not args.together or plan["suite"] == "routine", "control requires a full routine")
        report = client.run(plan, home/"workload", PORT, label, args.budget, args.together,
                            token_gaps=True, after_call=after)
        mark("workload", status=report["status"], elapsed_s=report["elapsed_s"])
        return 2 if report["status"] == "flagged" else 0
    for case in run.SUITES[args.suite]:
        fixture(*case)
    if args.vision:
        fixture("vision", run.vision_case(), 16)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="fresh guest tag, stage to fetch DSpark, or sample to create CUDA fixtures")
    parser.add_argument("--archive", choices=ARCHIVES, default="2016d")
    parser.add_argument("--swap-threshold", type=float, default=2, help="score advantage needed for a promotion")
    parser.add_argument("--adaptive", action="store_true", help="choose windows using observed verification time")
    parser.add_argument("--engine", type=Path, default=BASALT/"bin/basalt")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--together", action="store_true")
    parser.add_argument("--budget", type=int, default=1800)
    parser.add_argument("--spec", type=int, choices=[0, 6, 8], default=6)
    parser.add_argument("--context", type=int, choices=[131072, 262144], default=131072)
    parser.add_argument("--cache-mib", type=int, default=0, help="host budget for four parked conversations")
    parser.add_argument("--kernel", type=int, choices=range(4), default=2)
    parser.add_argument("--tile", type=int, default=0, help="maximum GPU experts per verification tile (6-36)")
    parser.add_argument("--stage", type=int, default=4, choices=range(4, 33))
    parser.add_argument("--short-chunk", type=int, default=256, choices=(256, 512, 1024))
    parser.add_argument("--max-chunk", type=int, choices=(512, 1024, 2048, 4096, 8192))
    parser.add_argument("--resume-check", action="store_true", help="compare resume.read and top five probabilities")
    parser.add_argument("--prime-root", action="store_true", help="prime chat.1 before a shared-prefix resume check")
    parser.add_argument("--large-oracle", action="store_true", help="allow a temporary native-only file for excess reference weights")
    parser.add_argument("--suffix", type=int, choices=[0, 3], default=3)
    parser.add_argument("--vision", action="store_true", help="insert Red after resume.read or after fixtures")
    parser.add_argument("--suite", choices=["all", "mixed", "short"], default="all")
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--profile", action="store_true", help="use with the diagnostic build")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--trace", action="store_true")
    group.add_argument("--oracle", type=Path)
    args = parser.parse_args()
    for archive, (index, _, _) in ARCHIVES.items():
        if index or args.archive == archive:
            require(re.fullmatch(r"gs://[a-z0-9._-]+/[a-zA-Z0-9._/-]+/index\.json#[1-9][0-9]*", index or ""),
                    f"set a pinned {'DS41_FMX_INDEX' if archive == 'row' else 'DS41_LEGACY_INDEX'}")
    require(re.fullmatch("[a-z0-9-]{1,24}", args.tag), "invalid tag")
    require(ROOT.is_mount() and os.geteuid() == MODEL.stat().st_uid != 0, "use the unprivileged serving account")
    require(args.budget > 0 and args.cache_mib >= 0, "invalid workload or cache budget")
    require(0 <= args.swap_threshold <= 128, "invalid swap threshold")
    require(not args.adaptive or (args.spec and not args.oracle and not args.compare),
            "adaptive timing is only for speculative performance runs")
    require(not args.tile or (args.spec > 1 and 6 <= args.tile <= 36 and not args.oracle),
            "tiles require packed speculative verification and 6-36 slots")
    require(not args.resume_check or (args.plan and args.max_chunk), "resume check needs plan and exact chunk")
    require(not args.prime_root or (args.resume_check and args.cache_mib and not args.oracle),
            "root check needs resume check and RAM cache on the packed engine")
    require(not args.large_oracle or (args.oracle and args.resume_check), "large native control only for resume checks")
    require(args.resume_check or not args.plan or not args.compare, "use workload compare for plans")
    args.engine = args.engine.resolve(strict=True)
    # A probe and a serving trial must never share the card. Opening the
    # lock on private scratch also serializes consecutive engine restarts.
    lock = (ROOT/"lab"/".gpu.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    sys.path.insert(0, str(GUEST))
    os.environ["DS41_FMX_INDEX"] = ARCHIVES[args.archive][0]
    parts, paths, sections, experts = inputs()
    if args.tag == "stage":
        return stage_draft(parts, paths, sections[b"dspark/gguf"])
    if args.tag == "sample":
        return sample_archive(parts, experts, args.archive)
    if args.spec:
        require(draft_marker(paths[0]).read_text() == sections[b"dspark/gguf"][3], "stage the drafter first")
    home = ROOT/"lab"/args.tag
    home.mkdir(mode=0o700)
    try:
        with loaded(home, args, parts, paths, sections, experts) as label:
            return replay(home, args, label)
    except Exception:
        for p in (home/"server.log", *home.rglob("engine.log")):
            if p.exists():
                print(p.read_text(errors="replace")[-2400:], file=sys.stderr)
        raise


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
