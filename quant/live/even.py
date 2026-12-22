"""Ablate the pool's tiny end tasks with the same 16-row boundary and task count."""

from pathlib import Path

path = Path("/opt/basalt/src/kernels/cpu/pool.cpp")
s = path.read_text()
needle = "    const int nblk = rows / gran;"
if s.count(needle) != 1 or "MX_ALIGNED" not in s or "MX_EVEN" in s:
    raise ValueError("expected the v3 pool probe")
path.write_text(
    s.replace(
        needle,
        needle
        + """
    static const bool even = std::getenv("MX_EVEN")!=nullptr;
    if (even && gran==16) return (int) ((int64_t) nblk * part / parts) * gran;""",
    )
)
