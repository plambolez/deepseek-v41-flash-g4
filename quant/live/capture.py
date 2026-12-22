"""Instrument only the disposable test binary. Use public fixtures exclusively."""

from pathlib import Path

p = Path("/opt/basalt/src/models/deepseek41/ops_kernels_routed.cpp")
s = p.read_text()
needle = "if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;"
if s.count(needle) != 1 or "MX_PUBLIC_CAPTURE" in s:
    raise RuntimeError("expected clean v3 routed code")
s = s.replace(
    needle,
    needle
    + """
    if (const char* path = std::getenv("MX_PUBLIC_CAPTURE")) {
        static FILE* fp = std::fopen(path,"wbx");
        if (!fp || K!=6 || g_.n_embd!=5120 ||
            std::fwrite(&tl, sizeof(int), 1, fp)!=1 ||
            std::fwrite(h_ids_, sizeof(int32_t), 6, fp)!=6 ||
            std::fwrite(h_x_, sizeof(float), 5120, fp)!=5120) std::abort();
        if (tl==39) std::fflush(fp);
    }
""",
)
p.write_text("#include <cstdio>\n#include <cstdlib>\n" + s)
