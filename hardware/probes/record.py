"""Record one local probe with raw output, identity and timing summaries."""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(argv):
    if not shutil.which(str(argv[0])):
        return {"error": "unavailable"}
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=15, cwd=ROOT)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}


def summarize(output):
    rows = list(csv.DictReader(io.StringIO(output)))
    if not rows or "sample" not in rows[0]:
        raise ValueError("expected non-empty sample CSV")
    if [int(row["sample"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("invalid sample numbering")
    summary = {"samples": len(rows)}
    for key in ("span_ns", "slowest_ns", "start_skew_ns", "wall_ns", "submit_ns", "event_ms"):
        if key not in rows[0]:
            continue
        data = sorted(float(r[key]) for r in rows)
        if not all(math.isfinite(x) and x >= 0 for x in data):
            raise ValueError("invalid timing")
        stats = {"min": data[0], "median": statistics.median(data), "max": data[-1]}
        for percentile in (95, 99):
            if len(data) * (100 - percentile) >= 1000:
                stats["p" + str(percentile)] = data[math.ceil(len(data) * percentile / 100) - 1]
        summary[key] = stats
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="existing output directory")
    parser.add_argument("--bin", type=Path, default=ROOT / "build")
    parser.add_argument("--build", required=True, help="actual compiler, versions and flags or build log ID")
    parser.add_argument("--placement", required=True, help="machine, CPU/NUMA/GPU placement, concurrent loads")
    parser.add_argument("program", choices=["host", "gpu", "gpu-fma", "fma", "mma", "packer"])
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    exe = (args.bin / args.program).resolve()
    if not exe.is_file() or not os.access(exe, os.X_OK):
        parser.error("build the executable first")
    if not args.out.is_dir():
        parser.error("--out must be an existing directory")
    dst = Path(tempfile.mkdtemp(prefix="probe-", dir=str(args.out.resolve())))
    print(dst, flush=True)
    metadata = {
        "command": [str(exe), *args.args], "binary_sha256": digest(exe),
        "build": args.build, "placement": args.placement, "pack": "N/A (synthetic)",
        "os": [platform.system(), platform.release(), platform.machine()],
        "commit": describe(["git", "rev-parse", "HEAD"]),
        "changes": describe(["git", "status", "--short", "--", "."]),
        "sources_sha256": {str(p.relative_to(ROOT)): digest(p) for p in [
            ROOT / "Makefile", *ROOT.glob("probes/*.cu"), *ROOT.glob("probes/*.cpp"),
            ROOT / "arithmetic/mma_sm120.cu", ROOT / "host/fma.cpp"]},
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cpu": describe(["lscpu"]), "compiler": describe(["c++", "--version"]),
    }
    if args.program in ("gpu", "mma", "gpu-fma"):
        metadata["nvcc"] = describe(["nvcc", "--version"])
        metadata["gpu"] = describe([str(exe.parent / "gpu"), "info"])
        metadata["driver"] = describe(["nvidia-smi", "--query-gpu=name,pci.bus_id,driver_version,pstate,"
                                       "power.limit,clocks.sm,clocks.mem", "--format=csv"])
    metadata["started_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest = dst / "run.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    with (dst / "stdout").open("w") as out, (dst / "stderr").open("w") as err:
        proc = subprocess.run(metadata["command"], stdout=out, stderr=err)
    metadata["returncode"] = proc.returncode
    metadata["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    if proc.returncode:
        raise SystemExit(proc.returncode if proc.returncode > 0 else 128 - proc.returncode)
    if args.program in ("host", "gpu-fma") or (args.program == "gpu" and args.args != ["info"]):
        summary = summarize((dst / "stdout").read_text())
        (dst / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
