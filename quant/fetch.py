"""Read the pinned 1214 expert section into a private guest tmpfs, one layer per file."""

import argparse
import concurrent.futures as cf
import hashlib
import json
import fcntl
import mmap
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cloud"))
import stream
from ds41_download import Range, Settings, resources, transfer
from ds41_download.checksums import Manifest, sequence_sha256

GENERATIONS = list(stream.GENERATIONS)
LAYERS, EXPERTS, BLOB = 40, 384, 18_800_640
LAYER = EXPERTS * BLOB


def source():
    parts = stream.open_pair()
    table = stream.sections(parts)
    obj, base, size, digest = table[b"experts"]
    if obj is not parts[0] or size != LAYERS * LAYER:
        raise ValueError("unexpected native section")
    part, offset, length, sha = table[b"experts.layout"]
    layout = part.read(offset, length)
    rows = [list(map(int, s.split())) for s in layout.splitlines() if s and not s.startswith(b"#")]
    if (
        not layout.startswith(b"# experts v5")
        or hashlib.sha256(layout).hexdigest() != sha
        or rows != [[i, 39, 39, i * LAYER, BLOB] for i in range(LAYERS)]
    ):
        raise ValueError("unexpected layout or checksum")
    return obj, base, digest


def cpus(ranges):
    result = set()
    for part in ranges.strip().split(","):
        a, _, b = part.partition("-")
        result.update(range(int(a), int(b or a) + 1))
    return result


REFERENCE = Path(stream.__file__).with_name("1214-experts.json")


def verify_only(root, layers, workers):
    """Local check, including cache hits. No credentials or remote metadata needed."""
    stamp = root / "source.json"
    if stamp.is_symlink():
        raise ValueError("unexpected symlink")
    meta = json.loads(stamp.read_text())
    if meta["pack"] != stream.PACK_ID or meta["generations"] != GENERATIONS:
        raise ValueError("wrong pack in cache")
    hashes = Manifest.load(REFERENCE, size=LAYER*LAYERS, sha256=meta["experts_sha256"])
    if hashes.block_bytes != LAYER:
        raise ValueError("unexpected layer digest size")

    def check(i):
        path = root / f"{i:02}"
        if (path.is_symlink() or path.stat().st_size != LAYER
                or sequence_sha256([path]) != hashes.blocks[i]):
            raise ValueError(f"cached layer {i} failed SHA-256")

    start = time.monotonic()
    with cf.ThreadPoolExecutor(min(workers or resources()[0], len(layers))) as pool:
        list(pool.map(check, layers))
    print(json.dumps({"verified_layers": len(layers), "verification": "trusted-layer-sha256",
                      "elapsed_s": time.monotonic()-start}), flush=True)


def fetch_layer(layer, client, base, root, nodes, settings, expected):
    # The network workers inherit the calling thread's affinity on Linux.
    if nodes:
        os.sched_setaffinity(0, nodes[layer % len(nodes)])
    path = root / f"{layer:02}"
    tmp = path.with_suffix(".part")
    if path.is_symlink() or tmp.is_symlink():
        raise ValueError("unexpected symlink")
    if path.exists():
        if path.stat().st_size != LAYER:
            raise ValueError(f"wrong size for completed layer {layer}")
        if expected is not None:
            actual = sequence_sha256([path])
            if actual != expected:
                raise ValueError(f"cached layer {layer} failed SHA-256, remove it before resuming")
        return layer, "cached", 0
    if tmp.exists():
        if not tmp.is_file() or tmp.stat().st_nlink != 1:
            raise ValueError("unexpected partial file")
        tmp.unlink()
    with tmp.open("x+b") as f:
        f.truncate(LAYER)
        with mmap.mmap(f.fileno(), LAYER) as data:
            result = transfer(client, [Range(base + layer * LAYER, LAYER)], buffer=data, settings=settings)
            if expected is not None and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"downloaded layer {layer} failed SHA-256")
    tmp.replace(path)
    return layer, "fetched", result["seconds"]


def fetch(args, root):
    obj, base, digest = source()
    meta = {"generations": GENERATIONS, "pack": stream.PACK_ID, "experts_sha256": digest, "offset": base}
    stamp = root / "source.json"
    if stamp.is_symlink() or (any(root.iterdir()) and json.loads(stamp.read_text()) != meta):
        raise ValueError("source changed")
    if not stamp.exists():
        with stamp.open("x") as f:
            json.dump(meta, f)
    hashes = Manifest.load(REFERENCE, size=LAYER*LAYERS, sha256=digest) if args.verify else None
    if hashes and hashes.block_bytes != LAYER:
        raise ValueError("expected one checksum per layer")
    todo = [l for l in args.layers if not (root / f"{l:02}").exists()]
    required = len(todo) * LAYER
    cpu, available, _ = resources()
    spare = available - required - (8 << 30)
    if required > shutil.disk_usage(root).free or spare <= 0:
        raise MemoryError("insufficient free memory or tmpfs space")
    client = stream.client_for(obj, args.backend)
    nodes = []
    if args.numa is not False:
        allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()
        files = sorted(Path("/sys/devices/system/node").glob("node[0-9]*/cpulist"))
        nodes = [mask for path in files if (mask := cpus(path.read_text()) & allowed)]
        if args.numa and not nodes:
            raise ValueError("NUMA nodes unavailable to this process")
        if len(nodes) == 1:
            nodes = []
    width = args.workers or min(LAYERS, max(1, cpu // 4))
    net = Settings.choose(client.backend, workers=width * args.threads if args.threads else None,
                          chunk=args.chunk_mib << 20 if args.chunk_mib else None, budget=spare)
    width = min(width, len(args.layers), net.workers)
    threads = min(args.threads or net.workers, net.workers // width)
    settings = Settings(threads, net.chunk, net.first_chunk)
    print(json.dumps({**meta, "workers": width, "threads": threads, "nodes": len(nodes), "todo": todo,
                      "backend": client.backend, "chunk_mib": net.chunk >> 20}), flush=True)
    t = time.monotonic()
    with cf.ThreadPoolExecutor(width) as pool:
        futures = [pool.submit(fetch_layer, l, client, base, root, nodes, settings, hashes.blocks[l] if hashes else None)
                   for l in args.layers]
        try:
            for i, done in enumerate(cf.as_completed(futures), 1):
                layer, state, seconds = done.result()
                print(json.dumps({"layer": layer, "state": state, "total": i, "transfer_s": seconds,
                                  "verified": bool(hashes), "elapsed_s": time.monotonic()-t}), flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    if not (hashes or args.serial or args.write_manifest):
        print(json.dumps({"verification": "generation-and-ranges", "verified": False,
                          "elapsed_s": time.monotonic()-t}), flush=True)
    elif len(args.layers) == LAYERS:
        paths = [root / f"{l:02}" for l in range(LAYERS)]
        if args.serial or args.write_manifest:
            if sequence_sha256(paths) != digest:
                raise ValueError("experts section SHA-256 mismatch, discard the guest files")
            if args.write_manifest:
                with cf.ThreadPoolExecutor(width) as pool:
                    blocks = tuple(pool.map(lambda p: sequence_sha256([p]), paths))
                Manifest(LAYERS*LAYER, LAYER, digest, blocks).save(args.write_manifest)
            verification = "sequential-sha256"
        else:
            verification = "trusted-layer-sha256"
        print(json.dumps({"verified": digest, "verification": verification,
                          "elapsed_s": time.monotonic()-t}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, help="parallel layers")
    p.add_argument("--threads", type=int, help="network workers per layer")
    p.add_argument("--chunk-mib", type=int)
    p.add_argument("--layers", type=int, nargs="+", default=list(range(LAYERS)))
    p.add_argument("--numa", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--backend", choices=("auto", "grpc", "curl", "python"))
    p.add_argument("--verify", action="store_true", help="check the trusted hash of each new or cached layer")
    p.add_argument("--verify-only", action="store_true", help="verify local layers offline without downloading")
    p.add_argument("--serial", action="store_true", help="also recompute the canonical full digest")
    p.add_argument("--write-manifest", type=Path, help="certify reference hashes from a full verified section")
    args = p.parse_args()
    if (not set(args.layers) <= set(range(LAYERS)) or len(set(args.layers)) != len(args.layers)
            or any(x is not None and x < 1 for x in (args.threads, args.workers, args.chunk_mib))):
        p.error("unique layers 0..39 and positive worker/thread counts required")
    if (args.serial or args.write_manifest) and len(args.layers) != LAYERS:
        p.error("full SHA-256 requires every layer")
    root = args.directory
    if args.verify_only and (args.verify or args.serial or args.write_manifest):
        p.error("--verify-only is a local check and cannot be combined with download checks")
    if not args.verify_only:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        p.error("use a private directory owned by the current user")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.verify_only:
            verify_only(root, args.layers, args.workers)
        else:
            fetch(args, root)
    finally:
        os.close(fd)


if __name__ == "__main__":
    os.umask(0o077)
    main()
