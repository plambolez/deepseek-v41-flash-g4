"""Disable native-address prefetch for opaque handles in the v3 probe."""

from pathlib import Path

here = Path(__file__).resolve().parent
src = Path("/opt/basalt/src/kernels/cpu/pool.cpp")
s = src.read_text()
if "qtest::" in s:
    raise RuntimeError("pool already instrumented")
replacements = [
    (
        "    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0)\n        help_until_ready(",
        """    if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0 && qtest::compressed(mjobs_[e].blob))
        wait_ready(e);
    else if (fused_[(size_t) e].ready.load(std::memory_order_acquire) == 0)
        help_until_ready(""",
    ),
    (
        "                    prefetch_until_ready(e, mjobs_[e].blob",
        "                    if (!qtest::compressed(mjobs_[e].blob)) prefetch_until_ready(e, mjobs_[e].blob",
    ),
    (
        "void ExpertPool::warm_expert(const NativeFmt& f, const uint8_t* blob) {",
        "void ExpertPool::warm_expert(const NativeFmt& f, const uint8_t* blob) {\n    if (qtest::compressed(blob)) return;",
    ),
    (
        "    fused_d_gran_ = 1;",
        """    fused_d_gran_ = 1;
    if (qtest::compressed(jobs[0].blob) && std::getenv("MX_ALIGNED")) {
        fused_gu_gran_ = fused_d_gran_ = 16;
        fused_gu_parts_ = (std::min)(fused_gu_parts_, (int) f.n_ff/16);
        fused_d_parts_ = (std::min)(fused_d_parts_, (int) f.n_embd/16);
    }""",
    ),
]
for needle, replacement in replacements:
    if s.count(needle) != 1:
        raise ValueError(needle)
    s = s.replace(needle, replacement)
src.write_text(f'#include "{here}/hook.hpp"\n' + s)
