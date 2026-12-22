"""Linux diagnostic. Compare identical GCS ranges with threads split across processes.

Run from cloud/ on the guest. The process pool is created before any CUDA use.
Each process owns its slice of each destination. This is a bandwidth experiment,
not an allocation strategy for the single-process engine.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import stream


def slices(total, count, align):
    """Chunk-aligned contiguous partitions, including a possible short last chunk."""
    chunks = (total + align - 1) // align
    if chunks < count:
        raise ValueError("use at least one chunk per process per active destination")
    edges = [min(total, (i*chunks//count) * align) for i in range(count+1)]
    return list(zip(edges, edges[1:]))


def worker(index):
    try:
        tasks = {}
        for dest, (section, base, bounds) in plan.items():
            lo, hi = bounds[index]
            length = hi - lo
            if dest == "ram":
                ram = mmap.mmap(-1, length)
                write = lambda i, b: ram.__setitem__(slice(i, i+len(b)), b)
                read = lambda n: ram[:n]
            elif dest == "vram":
                gpu = stream.GPU(length)
                write = gpu.write
                read = lambda n: gpu.read(0, n)
            else:
                write = lambda i, b, pos=lo: stream.disk_write(fd, pos+i, b)
                read = lambda n, pos=lo: os.pread(fd, n, pos)
            tasks[dest] = section, base+lo, length, write, read
        ready.wait(timeout=90)
        start = time.monotonic()
        result = {}
        with ThreadPoolExecutor(len(tasks)) as pool:
            jobs = {k: pool.submit(stream.transfer, s, pos, size, threads, chunk, write,
                                   lambda: None, start)
                    for k, (s, pos, size, write, _) in tasks.items()}
            for k, job in jobs.items():
                timing, sample = job.result()
                if tasks[k][-1](len(sample)) != sample:
                    raise IOError(f"bad {k} sample")
                result[k] = (timing["bytes"], start + timing["seconds"])
        # Hold all destination allocations until all writers have finished.
        ready.wait(timeout=1800)
        return start, result
    except BaseException:
        ready.abort()
        raise


def run(args):
    global plan, fd, ready, threads, chunk
    ctx = mp.get_context("fork")
    count, threads, chunk = args.processes, args.threads, args.chunk_mib * stream.MIB
    if min(count, threads, chunk) < 1 or min(args.ram_mib, args.gpu_mib) < 0:
        raise ValueError("invalid worker count, chunk size or memory allocation")
    begin = time.monotonic()
    parts = stream.open_pair()
    table = stream.transfer_sections(parts, args.backend)
    experts, engram = table[b"experts"], table[b"engram"]
    cpu, gpu = args.ram_mib*stream.MIB, args.gpu_mib*stream.MIB
    if cpu + gpu > experts[2]:
        raise ValueError("expert ranges exceed section")
    plan = {}
    if cpu:
        plan["ram"] = experts, 0, slices(cpu, count, chunk)
    if gpu:
        plan["vram"] = experts, cpu, slices(gpu, count, chunk)
    if args.output:
        parent = args.output.parent
        if parent.stat().st_dev == os.stat("/").st_dev or shutil.disk_usage(parent).free < engram[2]+2**30:
            raise ValueError("use a separate scratch filesystem with room for all Engram rows")
        plan["engram"] = engram, 0, slices(engram[2], count, chunk)
    if not plan:
        raise ValueError("select at least one destination")
    available = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines()
                         if x.startswith("MemAvailable:"))) * 1024
    if cpu + (6 << 30) + count*(3*chunk*threads*len(plan) + (128 << 20)) > available:
        raise ValueError("insufficient free host memory")
    ready = ctx.Barrier(count)
    fd = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600) if args.output else None
    with ctx.Pool(count) as pool:
        results = pool.map_async(worker, range(count), chunksize=1).get(2000)
        if fd is not None:
            os.fsync(fd)
            os.close(fd)
        finish = time.monotonic()
    epoch = min(t for t, _ in results)
    print(json.dumps({
        "processes": count, "threads_per_process_per_path": threads, "chunk_mib": args.chunk_mib,
        "backend": getattr(experts[0], "backend", "python"),
        "setup_seconds": epoch - begin, "transfer_seconds": finish - epoch,
        "generations": [p.generation for p in parts],
        "paths": {dest: {"bytes": sum(r[dest][0] for _, r in results),
                         "write_seconds_before_final_sync": max(r[dest][1] for _, r in results) - epoch}
                  for dest in plan},
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processes", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--backend", choices=("auto", "curl", "grpc", "python"))
    parser.add_argument("--ram-mib", type=int, default=0)
    parser.add_argument("--gpu-mib", type=int, default=0)
    parser.add_argument("--output", type=Path, help="new file for the full Engram section")
    run(parser.parse_args())
