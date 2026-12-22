"""Fit rounding on training experts. Fit optional lossless contexts on observed magnitudes."""

import argparse
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

VALUES = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]


def frequencies(hist, mapping):
    counts = Counter()
    for i, j in enumerate(mapping):
        counts[j] += hist[i]
    # Reserve one slot per possible symbol and distribute the remaining mass.
    unit = (4096 - len(counts)) / sum(hist)
    f = [0] * 16
    for j in counts:
        f[j] = 1 + int(unit * counts[j])
    for j in sorted(counts, key=lambda j: counts[j] * unit % 1, reverse=True)[: 4096 - sum(f)]:
        f[j] += 1
    return f


def candidates(hist, scale):
    # Sign-symmetric contiguous partitions of the eight E2M1 magnitudes.
    # Choose the least-squares native level in each nonzero cluster.
    h = [hist[i] + hist[8 + i] for i in range(8)]
    for mask in range(128):
        ends = [i + 1 for i in range(7) if mask & (1 << i)] + [8]
        lut = []
        for end in ends:
            r = range(len(lut), end)
            best = min(r, key=lambda j: sum(h[i] * (VALUES[i] - VALUES[j]) ** 2 for i in r)) if lut else 0
            lut.extend([best] * len(r))
        lut += [j + 8 if j else 0 for j in lut]
        freq = frequencies(hist, lut)
        bits = sum(hist[i] * math.log2(4096 / freq[lut[i]]) for i in range(16))
        loss = sum(hist[i] * (VALUES[i] - VALUES[lut[i]]) ** 2 for i in range(16)) * 4 ** (scale - 120)
        yield bits, loss, lut, freq


def models(profile):
    h = [[0] * 16 for _ in range(12)]
    with profile.open() as f:
        for line in f:
            r = json.loads(line)
            if r["expert"] < 16:
                for s, counts in r["scales"].items():
                    row = h[int(s) - 116]
                    for i, n in enumerate(counts):
                        row[i] += n
    total = sum(map(sum, h))
    outliers = (total - sum(h[4]) - sum(h[5])) * 4
    energy = sum(n * VALUES[i] ** 2 * 4 ** (s - 4) for s, row in enumerate(h) for i, n in enumerate(row))
    same = list(range(16))
    yield "exact", [(same, frequencies(row, same)) for row in h[4:6]]
    options = []
    for a, b in product(candidates(h[4], 120), candidates(h[5], 121)):
        # Approximate indexing, state and scale cost. Confirm with actual coding.
        rate = (a[0] + b[0] + outliers) / total + 0.034
        error = math.sqrt((a[1] + b[1]) / energy)
        options.append((error, rate, [a[2:], b[2:]]))
    for label, budget in [("merge_zero", 4), ("near", 3.50), ("fit", 3.26)]:
        error, rate, tables = min(opt for opt in options if opt[1] <= budget)
        print(label, round(rate, 6), round(error, 6), [m for m, f in tables])
        yield label, tables


def contexts(path):
    # The n=0 row holds blocks without E2M1 magnitudes 0.5 and 1.5.
    groups = [[0] * 8 for _ in range(3)]
    with path.open() as f:
        for line in f:
            counts = json.loads(line)["counts"]
            for i, row in enumerate(counts[:66]):
                dest = groups[2 if i == 0 else int(i >= 33)]
                for k, n in enumerate(row):
                    dest[k] += n
    for label in ("ctx_exact", "ctx_zero"):
        lut = list(range(16))
        if label == "ctx_zero":
            lut[8] = 0
        yield label, [(lut, frequencies(g + g, lut)) for g in groups]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--patterns", type=Path)
    args = p.parse_args()
    with args.output.open("w") as f:
        plans = contexts(args.patterns) if args.patterns else models(args.profile)
        for label, tables in plans:
            print(label, file=f)
            for lut, freq in tables:
                print(*lut, *freq, file=f)
