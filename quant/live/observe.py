"""Observe only the scratch archive and its sparse GPU companion on Linux."""

import ctypes as c
import mmap
import os
import struct
from pathlib import Path

libc = c.CDLL(None, use_errno=True)
libc.mmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_long]
libc.mmap.restype = c.c_void_p
libc.munmap.argtypes = [c.c_void_p, c.c_size_t]
libc.mincore.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p]
libc.inotify_add_watch.argtypes = [c.c_int, c.c_char_p, c.c_uint32]


def cached_pages(fd):
    size = os.fstat(fd).st_size
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    cache = (c.c_ubyte * pages)()
    # This view is never touched. mincore reads the kernel's residency bitmap.
    address = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    if address == c.c_void_p(-1).value:
        raise OSError(c.get_errno(), "mmap")
    try:
        if libc.mincore(address, size, cache):
            raise OSError(c.get_errno(), "mincore")
    finally:
        libc.munmap(address, size)
    return bytes(cache).count(b"\x01")


class ArchiveWatch:
    """Check page cache before/after, plus ordinary reads throughout a trial."""

    def __init__(self, pack: Path):
        self.events = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.events < 0:
            raise OSError(c.get_errno(), "inotify_init1")
        self.paths = {}
        self.files = []
        paths = [pack.parent / f"{i:02}" for i in range(40)] + [pack]
        for path in paths:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            self.files.append(fd)
            # IN_ACCESS, IN_MODIFY. Reads through existing mappings can bypass
            # inotify, hence the independent page cache check.
            wd = libc.inotify_add_watch(self.events, os.fsencode(path), 3)
            if wd < 0 or wd in self.paths:
                raise RuntimeError("could not watch independent scratch inputs")
            self.paths[wd] = path.name

    def snapshot(self):
        pages = [cached_pages(fd) for fd in self.files]
        observed = []
        while True:
            try:
                block = os.read(self.events, 65536)
            except BlockingIOError:
                break
            pos = 0
            while pos < len(block):
                wd, mask, _, size = struct.unpack_from("iIII", block, pos)
                pos += 16 + size
                if wd not in self.paths:
                    raise RuntimeError("dropped inotify events")
                observed.append([self.paths[wd], mask])
        return {
            "files": len(pages),
            "host_pages": sum(pages[:-1]),
            "native_pages": pages[-1],
            "events": observed,
        }

    def close(self):
        for fd in self.files + [self.events]:
            os.close(fd)
