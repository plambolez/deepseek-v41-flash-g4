"""Stage the pinned local control on freshly mounted disposable G4 scratch."""

import importlib.machinery
import importlib.util
import os
import sys
import time
from pathlib import Path

base = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(base / "cloud"))
import stream

loader = importlib.machinery.SourceFileLoader("stager", str(base / "startup" / "start-serving"))
module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
sys.modules[module.__name__] = module
loader.exec_module(module)
root = Path("/mnt/ds41")
if not root.is_mount():
    raise RuntimeError("expected scratch filesystem")
os.umask(0o077)
d = root / "reference"
d.mkdir()
module.EVENTS = d / "events.jsonl"
parts = stream.open_pair()
table = stream.sections(parts)
initial, bulk = module.split_ranges(parts, table)
fds = []
t = time.monotonic()
for i, part in enumerate(parts, 1):
    path = d / Path(f"{stream.PREFIX}{i:02d}.basalt").name
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    os.ftruncate(fd, part.size)
    fds.append(fd)
with module.stager(parts, fds) as pool:
    module.stage(pool, initial, lambda: None)
    module.stage(pool, bulk, lambda: None)
for fd in fds:
    os.fsync(fd)
    os.close(fd)
print("complete", time.monotonic() - t, flush=True)
(d / "complete").touch()
