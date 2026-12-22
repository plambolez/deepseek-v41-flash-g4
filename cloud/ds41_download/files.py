"""Resumable, no-clobber publication for full objects and slices."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time

from .checksums import digest, sequence_sha256
from .source import Client, Source
from .transfer import Range, Settings, resources, transfer


def _spans(offset, size, priority):
    cursor = 0
    for pos, count in sorted(priority):
        if pos < cursor or count <= 0 or pos + count > size:
            raise ValueError("invalid or overlapping priority interval")
        if cursor < pos:
            yield Range(offset + cursor, pos - cursor, cursor)
        yield Range(offset + pos, count, pos, True)
        cursor = pos + count
    if cursor < size:
        yield Range(offset + cursor, size - cursor, cursor)


def _identity(source, offset, size, expected):
    value = [source.url, source.generation, source.etag, source.size, offset, size, expected]
    return "ds41-v1:" + hashlib.sha256(json.dumps(value).encode()).hexdigest()


@contextmanager
def _open_private(path, create):
    flags = os.O_RDWR | os.O_NOFOLLOW
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "r+b", buffering=0) as f:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o077):
            raise PermissionError("unsafe partial download")
        yield f


def _stamp(info):
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


def _journal(f, identity, stamp, *, new):
    header = (identity + "\n").encode()
    if new:
        f.write(header)
        os.fsync(f.fileno())
        return {}
    if f.readline() != header:
        raise ValueError("partial download belongs to a different source or generation")
    results = {}
    checkpoint = None
    while True:
        pos = f.tell()
        line = f.readline()
        if not line.endswith(b"\n"):
            f.truncate(pos)  # discard an interrupted final record
            break
        if line.startswith(b"@"):
            checkpoint = line[1:].decode("ascii").strip()
            continue
        checkpoint = None
        start, size, value = line.decode("ascii").split()
        results[int(start), int(size)] = value if value == "-" else digest(value)
    if stamp is None or checkpoint != stamp:
        # A partial output changed or a crash lost the final checkpoint.
        # Only individually rechecked ranges can be reused in this case.
        results = {k: v for k, v in results.items() if v != "-"} if stamp else {}
        f.seek(len(header))
        f.truncate()
        for (start, count), value in results.items():
            f.write(f"{start} {count} {value}\n".encode())
    return results


def _receipt(path):
    """Only update receipts from our own previously published files."""
    if path.is_symlink():
        raise ValueError("unsafe receipt")
    if path.exists():
        with _open_private(path, False) as f:
            if not re.fullmatch(rb"ds41-v1:[0-9a-f]{64} \d+(:\d+){4}", f.read(256)):
                raise FileExistsError("unrecognized receipt")


def _verify_blocks(data, manifest, workers):
    def verify(i):
        start = i * manifest.block_bytes
        with memoryview(data)[start:start + manifest.block_bytes] as piece:
            if hashlib.sha256(piece).hexdigest() != manifest.blocks[i]:
                raise ValueError(f"SHA-256 mismatch in block {i}")

    with ThreadPoolExecutor(min(workers, len(manifest.blocks))) as pool:
        list(pool.map(verify, range(len(manifest.blocks))))


def verify_file(path, *, sha256=None, manifest=None, workers=None):
    """Verify local bytes without opening a network connection."""
    path = Path(path)
    if manifest:
        if path.stat().st_size != manifest.size or (sha256 is not None and sha256 != manifest.sha256):
            raise ValueError("wrong reference for local file")
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            _verify_blocks(data, manifest, workers or min(32, resources()[0]))
        return manifest.sha256
    expected = digest(sha256)
    if sequence_sha256([path]) != expected:
        raise ValueError("file SHA-256 mismatch")
    return expected


def download(source, path, *, offset=0, size=None, sha256=None, manifest=None,
             backend="auto", workers=None, chunk=None, first_chunk=None, priority=(),
             budget=None, mapped=False, direct=False, resume=True, progress=None):
    """Fill and publish a complete pinned slice. Offsets and sizes are in bytes.

    No bulk hashing unless sha256 or a trusted manifest is explicitly supplied.
    """
    begin = time.monotonic()
    if isinstance(source, str):
        source = Source.open(source)
    size = source.size - offset if size is None else size
    if offset < 0 or size <= 0 or offset + size > source.size or (mapped and direct):
        raise ValueError("invalid file range or output mode")
    if manifest:
        if manifest.size != size or (sha256 is not None and manifest.sha256 != sha256):
            raise ValueError("wrong reference for requested file")
        sha256 = manifest.sha256
    if sha256 is not None:
        digest(sha256)
    spans = list(_spans(offset, size, priority))
    path = Path(path)
    identity = _identity(source, offset, size, sha256)
    receipt = path.with_name("." + path.name + ".ds41")
    if path.is_symlink():
        raise ValueError("symlink destination")
    if path.exists():
        if not resume or not path.is_file() or path.stat().st_size != size:
            raise FileExistsError(path)
        if sha256:
            verify_file(path, sha256=sha256, manifest=manifest, workers=workers)
        elif (receipt.is_symlink() or not receipt.is_file()
              or receipt.read_text() != identity + " " + _stamp(path.stat())):
            raise FileExistsError("existing output has no matching receipt")
        return dict(bytes=0, skipped_bytes=size, sha256=sha256, verified=bool(sha256),
                    elapsed_s=round(time.monotonic() - begin, 6))

    with ExitStack() as stack:
        directory = path.parent if resume else Path(stack.enter_context(
            tempfile.TemporaryDirectory(dir=path.parent, prefix=".ds41-")))
        part = directory / (path.name + ".part")
        journal = directory / (path.name + ".part.ranges")
        if part.is_symlink() or journal.is_symlink() or (part.exists() and not journal.exists()):
            raise FileExistsError("unrecognized partial download")
        if resume and sha256 is None:
            _receipt(receipt)
        cpus, available, _ = resources()
        allocated = part.stat().st_blocks * 512 if part.exists() else 0
        needed = max(0, size - allocated)
        if mapped and shutil.disk_usage(directory).free < needed:
            raise MemoryError("not enough space for mapped destination")
        spare = available - (needed if mapped else 0)
        if spare <= 0:
            raise MemoryError("not enough available memory for mapped destination")
        client = Client(source, backend)
        if budget is None:
            budget = min(spare // 3, 12 << 30 if mapped else 512 << 20)
        settings = Settings.choose(client.backend, disk=not mapped, workers=workers, chunk=chunk,
                                   first_chunk=first_chunk, budget=min(budget, spare))
        new = not journal.exists()
        log = stack.enter_context(_open_private(journal, new))
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fresh = not part.exists()
        history = _journal(log, identity, None if fresh else _stamp(part.lstat()), new=new)
        out = stack.enter_context(_open_private(part, fresh))
        fd = out.fileno()
        if not fresh and os.fstat(fd).st_size not in (0, size):
            raise ValueError("unexpected partial file size")
        if hasattr(os, "posix_fallocate") and not mapped:
            os.posix_fallocate(fd, 0, size)
        out.truncate(size)
        active = stack.enter_context(ExitStack())
        data = active.enter_context(mmap.mmap(fd, size)) if mapped or sha256 else None
        pending = {}
        hashed = 0
        completed = 0
        full = hashlib.sha256() if sha256 and not manifest else None
        # One ordered consumer handles ordinary SHA-256. The network queue
        # keeps advancing even on machines where a single hash core is slower.
        verifier = active.enter_context(ThreadPoolExecutor(1)) if full else None
        checks = []

        def update(start, end):
            with memoryview(data)[start:end] as view:
                full.update(view)

        def finish(job, value):
            nonlocal hashed, completed
            if value is not None:
                record = f"{job.dst} {job.size} {value}\n".encode()
                if log.write(record) != len(record):
                    raise IOError("short resume journal write")
            completed += job.size
            if full:
                pending[job.dst] = job.size
                start = hashed
                while hashed in pending:
                    hashed += pending.pop(hashed)
                if start != hashed:
                    checks.append(verifier.submit(update, start, hashed))
            if progress:
                progress(job, completed, size)

        def skip(job):
            expected = history.get((job.dst, job.size))
            if expected is None:
                return False
            if expected != "-":
                with memoryview(data)[job.dst:job.dst + job.size] as view:
                    if hashlib.sha256(view).hexdigest() != expected:
                        return False
            finish(job, None)
            return True

        def validate(job, view):
            # Only canonical SHA downloads keep per-request hashes across abrupt
            # interruptions. A trusted manifest already checks every block.
            if resume and sha256 and not manifest:
                return hashlib.sha256(view).hexdigest()
            return "-"

        try:
            info = transfer(client, spans, buffer=data if mapped else None, fd=None if mapped else fd,
                            direct=direct, settings=settings, skip=skip if history else None,
                            validate=validate, complete=finish)
            if completed != size:
                raise IOError("incomplete download")
            actual = None
            if manifest:
                _verify_blocks(data, manifest, min(workers or cpus, 32))
                actual = manifest.sha256
            elif full:
                if not checks or hashed != size:
                    raise IOError("checksum stream incomplete")
                for task in checks:
                    task.result()
                actual = full.hexdigest()
                if actual != sha256:
                    raise ValueError("file SHA-256 mismatch")
        except ValueError:
            # A local per-range hash says nothing about a corrupt upstream byte.
            # Invalidate those records so a retry actually fetches new data.
            log.seek(len(identity) + 1)
            log.truncate()
            raise
        finally:
            # Even closing a writable mapping can advance ctime on macOS.
            active.close()
            os.fsync(fd)
            log.write(("@" + _stamp(os.fstat(fd)) + "\n").encode())
            os.fsync(log.fileno())
        if not os.path.samestat(os.stat(part, follow_symlinks=False), os.fstat(fd)):
            raise ValueError("partial destination replaced")
        os.link(part, path, follow_symlinks=False)
        part.unlink()
        journal.unlink()
        if resume and sha256 is None:
            _receipt(receipt)
            with _open_private(receipt, not receipt.exists()) as done:
                done.truncate(0)
                done.write((identity + " " + _stamp(os.fstat(fd))).encode())
        return dict(**info, sha256=actual, verified=sha256 is not None,
                    elapsed_s=round(time.monotonic() - begin, 6))
