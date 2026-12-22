"""Standard SHA-256 per block, pinned by a previously verified reference."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import re


def digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256")
    return value


@dataclass(frozen=True)
class Manifest:
    size: int
    block_bytes: int
    sha256: str
    blocks: tuple

    def __post_init__(self):
        if (type(self.size) is not int or type(self.block_bytes) is not int
                or min(self.size, self.block_bytes) <= 0
                or len(self.blocks) != (self.size + self.block_bytes - 1) // self.block_bytes):
            raise ValueError("invalid verification block geometry")
        digest(self.sha256)
        for block in self.blocks:
            digest(block)

    @classmethod
    def load(cls, path, *, size=None, sha256=None):
        value = json.loads(Path(path).read_text())
        result = cls(value["size"], value["block_bytes"], value["sha256"], tuple(value["blocks"]))
        if (size is not None and result.size != size) or (sha256 and result.sha256 != sha256):
            raise ValueError("wrong reference manifest")
        return result

    def save(self, path):
        with Path(path).open("x") as f:
            json.dump(vars(self), f, indent=2)
            f.write("\n")


def sequence_sha256(paths):
    """Canonical digest over files in order, without concatenating or copying them."""
    h = hashlib.sha256()
    for path in paths:
        with Path(path).open("rb") as f:
            if os.fstat(f.fileno()).st_size:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    h.update(data)
    return h.hexdigest()


def make_manifest(path, expected, block_bytes, workers):
    """Certify block hashes only after checking the entire original byte stream."""
    digest(expected)
    if min(block_bytes, workers) <= 0:
        raise ValueError("expected positive block size and workers")
    with Path(path).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        before = os.fstat(f.fileno())

        def block(i):
            with memoryview(data)[i:i + block_bytes] as view:
                return hashlib.sha256(view).hexdigest()

        with ThreadPoolExecutor(workers) as pool:
            jobs = pool.map(block, range(0, len(data), block_bytes))
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("source SHA-256 mismatch")
            blocks = tuple(jobs)
        after = os.fstat(f.fileno())
        if before.st_ctime_ns != after.st_ctime_ns or before.st_size != after.st_size:
            raise ValueError("source changed during verification")
        return Manifest(len(data), block_bytes, expected, blocks)
