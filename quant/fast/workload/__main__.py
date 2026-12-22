"""Sample once, run on loaded Basalt servers, compare offline."""
import argparse
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys

from cases import make_plan
from client import digest, encoded, run, schedule
from compare import compare


def outside_git(path):
    resolved = path.expanduser().resolve()
    if any((p / ".git").exists() for p in (resolved, *resolved.parents)):
        raise ValueError("keep the cache, plans and run directories outside Git")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="python3 -B quant/fast/workload")
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan", help="freeze public inputs outside Git, before renting a GPU")
    p.add_argument("plan", type=Path)
    p.add_argument("--seed", type=int, help="reproduce a draw, otherwise generate a fresh seed")
    p.add_argument("--holdout", action="store_true", help="use disjoint trees, article titles and repositories")
    p.add_argument("--suite", choices=["routine", "opening", "web", "edit", "resume"], default="routine")
    p.add_argument("--history", type=int, default=20480, help="target total input tokens at resume.read")
    p.add_argument("--effort", choices=["none", "low", "medium", "high"], default="none")
    p.add_argument("--cache", type=Path, default=Path.home()/".cache"/"ds41-workload")
    r = sub.add_parser("run", help="stream one plan against a loaded server on loopback")
    r.add_argument("plan", type=Path)
    r.add_argument("output", type=Path, help="fresh private directory outside Git")
    r.add_argument("--port", type=int, default=8080)
    r.add_argument("--label", required=True, help="identify the engine build and settings")
    r.add_argument("--budget", type=int, default=300, help="wall seconds after readiness, default 300")
    r.add_argument("--together", action="store_true", help="keep the two resume calls adjacent for a control")
    r.add_argument("--token-gaps", action="store_true", help="request token logprobs for delivery gaps, including tools")
    c = sub.add_parser("compare", help="pair two result directories and check sensitivity")
    c.add_argument("baseline", type=Path)
    c.add_argument("candidate", type=Path)
    c.add_argument("--minimum", type=float, default=5, help="worthwhile percent saving for this decision")
    c.add_argument("--switch", action="store_true", help="compare together vs switched on the same configuration")
    a = parser.parse_args()
    if a.action == "plan":
        path = outside_git(a.plan)
        if path.exists():
            raise ValueError("plan exists, reuse it or specify a fresh path")
        if not 16384 <= a.history <= 262144:
            raise ValueError("use a history target between 16384 and 262144 tokens")
        seed = a.seed if a.seed is not None else secrets.randbits(32)
        plan = make_plan(outside_git(a.cache), seed, a.holdout, a.suite, a.history, a.effort)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(encoded(plan))
        print(f"{plan['split']} seed {seed}   plan {digest(plan)}")
        print("Estimated prompt tokens including the template. Actual counts come from the server.")
        for row in schedule(plan):
            print(f"{row['name']:14} {row['estimated_input']:7}  output limit {row['limit']}")
    elif a.action == "run":
        if a.budget <= 0 or not 1 <= a.port <= 65535:
            raise ValueError("use a positive budget and a valid port")
        plan = json.loads(a.plan.read_bytes())
        if plan["version"] != 1 or not schedule(plan):
            raise ValueError("unsupported or empty plan")
        if a.together and plan["suite"] != "routine":
            raise ValueError("--together requires the full routine")
        result = run(plan, outside_git(a.output), a.port, a.label, a.budget, a.together, token_gaps=a.token_gaps)
        print(f"{result['status']} in {result['elapsed_s']:.1f}s   plan {result['plan_sha256']}")
        return 0 if result["status"] == "complete" else 2
    else:
        if not math.isfinite(a.minimum) or not 0 <= a.minimum < 100:
            raise ValueError("invalid minimum saving")
        runs = [json.loads((d / "result.json").read_bytes()) for d in (a.baseline, a.candidate)]
        compare(*runs, a.minimum, a.switch)
        return 2 if any(r["status"] != "complete" for r in runs) else 0
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"workload: {exc}")
