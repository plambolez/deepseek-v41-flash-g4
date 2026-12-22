"""Causal simulation of compressed expert promotion on recorded decode routes.

A GPU miss is already uploaded to run. Retaining it needs a device copy
and evicting an expert needs a host copy. No swap timings are assumed.
"""

import argparse
import csv
import json
from pathlib import Path

from plan import ranks


def simulate(log, trace, hot=131, cold=132, threshold=2):
    if not (hot > 0 and cold > 0 and hot + cold < 384 and threshold >= 0):
        raise ValueError("invalid counts")
    rank = ranks().tolist()
    original = [{i for i, x in enumerate(r) if x < hot} for r in rank]
    eligible = [{i for i, x in enumerate(r) if x < hot or x >= 384 - cold} for r in rank]
    resident = [s.copy() for s in original]
    scores = [[0.] * 384 for _ in range(40)]
    raw = trace.read_bytes()
    start = 0
    results = {}
    for item in map(json.loads, log.read_text().splitlines()):
        if item["event"] != "response":
            continue
        stop = item["trace_bytes"]
        base = misses = swaps = multi = visits = 0
        for phase, index, width, *ids in csv.reader(raw[start:stop].decode().splitlines()):
            if phase == "p":
                continue
            l = int(index)
            if phase != "d" or len(ids) != 6 * int(width) or l != visits % 40:
                raise ValueError("incomplete layer trace")
            active = set(map(int, ids)) & eligible[l]
            pool = resident[l]
            fault = active - pool
            # Make the current decision before updating the pool. Repeated
            # IDs across speculative rows consume a single upload.
            visits += 1
            base += len(active - original[l])
            misses += len(fault)
            multi += len(fault) >= 2
            s = scores[l]
            # Half-life of 64 verification windows. Break ties by profile rank.
            for e in eligible[l]:
                s[e] *= 2 ** (-1 / 64)
            for e in active:
                s[e] += 1
            if fault:
                def value(e):
                    return (s[e], -rank[l][e])
                for e in sorted(fault, key=value, reverse=True):
                    old = min(pool - active, key=value, default=None)
                    if old is None or s[e] < s[old] + threshold:
                        break
                    pool.remove(old)
                    pool.add(e)
                    swaps += 1
        if not visits or visits % 40:
            raise ValueError("missing window")
        results[item["name"]] = dict(tokens=item["timings"]["predicted_n"], windows=visits//40,
                                     static=base, adaptive=misses, evictions=swaps, multi=multi)
        start = stop
    if len(raw) != start:
        raise ValueError("trailing route data")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--cold", type=int, default=132)
    p.add_argument("--threshold", type=float, default=2)
    a = p.parse_args()
    print(json.dumps(simulate(a.log, a.trace, cold=a.cold, threshold=a.threshold), indent=2))
