"""Make a private CPU replay sample from one public-fixture trace and the native pack."""

import argparse
import hashlib
import os
import struct
from pathlib import Path

EXPERT = 18_800_640
STEP = 20_508
OFFSET = 14_680_064
PROFILE = "4acb3b1defb9a2fc791b7e6a0a86fbec69577903b7df76bcca36e9375bce87c4"


def select(profile, capture):
    p = profile.read_bytes()
    if hashlib.sha256(p).hexdigest() != PROFILE:
        raise ValueError("unexpected placement policy")
    ranks = [[] for _ in range(40)]
    for layer, expert in struct.iter_unpack("<HH", p[20 : 20 + 40 * 384 * 4]):
        ranks[layer].append(expert)
    data = capture.read_bytes()
    if len(data) != 42 * 40 * STEP:
        raise ValueError("expected three public fixtures")
    for i in range(12):
        layer, step = round(i * 39 / 11), 2 + 3 * i
        at = STEP * (step * 40 + layer)
        l, *ids = struct.unpack_from("<7i", data, at)
        cpu = [e for e in ids if e not in ranks[layer][:114]]
        if l != layer or not cpu or not all(0 <= e < 384 for e in ids):
            raise ValueError("unexpected route")
        yield step, layer, cpu[0], data[at + 28 : at + STEP]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "profile", "capture", "sample"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.pack.stat().st_size != 288_792_511_757:
        raise ValueError("expected 1214 native part 1")
    digest = hashlib.sha256()
    with a.pack.open("rb") as pack, a.sample.open("xb") as out:
        for step, layer, expert, activation in select(a.profile, a.capture):
            pos = OFFSET + (layer * 384 + expert) * EXPERT
            weights = os.pread(pack.fileno(), EXPERT, pos)
            if len(weights) != EXPERT:
                raise ValueError("short expert read")
            print(step, layer, expert, hashlib.sha256(weights).hexdigest(), flush=True)
            for block in (struct.pack("<3i", step, layer, expert), activation, weights):
                out.write(block)
                digest.update(block)
    print(digest.hexdigest(), a.sample.name, sep="  ", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
