"""Instrument the isolated v3 guest after overlay.py, capture.py and workers.py."""

from pathlib import Path

here = Path(__file__).resolve().parent
engine = Path("/opt/basalt")
if Path.cwd() != engine:
    raise RuntimeError("run in the disposable guest's /opt/basalt")
files = {}


def patch(name, edits, header, after=None):
    path = engine / "src" / name
    body = path.read_text()
    pos = body.index(after) if after else 0
    prefix, s = body[:pos], body[pos:]
    if header in body:
        raise ValueError(f"{name} already instrumented")
    for needle, replacement in edits:
        if s.count(needle) != 1:
            raise ValueError((name, needle, s.count(needle)))
        s = s.replace(needle, replacement)
    files[path] = f'#include "{here}/{header}"\n' + prefix + s


patch(
    "kernels/cpu/native_expert.cpp",
    [
        (
            "        if (qtest::compressed(blob)) {\n            if (nt!=1 || n!=5120)",
            "        qtest::Task qtask(0);\n        if (qtest::compressed(blob)) {\n            if (nt!=1 || n!=5120)",
        ),
        (
            "        if (qtest::compressed(blob)) {\n            if (nt!=1 || n!=2304)",
            "        qtest::Task qtask(1);\n        if (qtest::compressed(blob)) {\n            if (nt!=1 || n!=2304)",
        ),
    ],
    "timing.hpp",
)

patch(
    "models/deepseek41/ops_kernels_routed.cpp",
    [
        (
            "    const int tl = il - tier_lo_;",
            "    auto qa=qtest::now();\n    const int tl = il - tier_lo_;",
        ),
        (
            "    if (shared_out) await_ids(st, K);",
            "    auto qb=qtest::now();\n    if (shared_out) await_ids(st, K);",
        ),
        (
            "    core::ExpertTier::Lookup lk;",
            """    auto qc=qtest::now();
    qtest::h2d.flush(); qtest::prefill_compute.flush();
    core::ExpertTier::Lookup lk;""",
        ),
        (
            "    core::JoinWord jw;",
            """    int cpu_count=0;
    for (int k=0;k<K;++k) cpu_count+=lk.host[k]!=nullptr;
    auto qd=qtest::now();
    core::JoinWord jw;""",
        ),
        (
            "    // the GPU's share:",
            """    auto qe=qtest::now();
    qtest::share.start(st,il,K-cpu_count);
    // the GPU's share:""",
        ),
        (
            "    RowPtrs rp{};",
            """    qtest::share.end(st);
    RowPtrs rp{};""",
        ),
        (
            "        kernels::wait_word(d_join_, jw.value, stream);",
            """        qtest::wait_word.start(st,il,cpu_count);
        kernels::wait_word(d_join_, jw.value, stream);
        qtest::wait_word.end(st);""",
        ),
        (
            "    if (cpu) join.now();",
            "    auto qf=qtest::now();\n    if (cpu) join.now();\n    auto qg=qtest::now();",
        ),
        (
            "    jw.raise();",
            """    jw.raise();
    qtest::record(il,cpu_count,qa,qb,qc,qd,qe,qf,qg,qtest::now());""",
        ),
    ],
    "gpu_times.hpp",
    "bool KernelOps::routed_run(",
)

patch(
    "models/deepseek41/prefill_ffn.cpp",
    [
        (
            "        cudaEventSynchronize(B.copied);",
            """        auto qp0=qtest::now();
        cudaEventSynchronize(B.copied);
        auto qp1=qtest::now();""",
        ),
        (
            "            std::atomic<bool> read_ok{true};",
            """            auto qp2=qtest::now();
            if (qtest::resident() && std::getenv("MX_BATCH")) {
                qtest::batch(il,used.data()+b0,from_file.data(),(int)from_file.size(),B.host,slot_,L.bytes);
            } else {
            std::atomic<bool> read_ok{true};""",
        ),
        (
            "            for (int q : from_file)",
            r"""            }
            if (qtest::timed())
                std::fprintf(qtest::log_file(),"P,%d,%d,%zu,%lld,%lld,%lld,%lld\n",
                             il,nb,from_file.size(),qp0,qp1,qp2,qtest::now());
            qtest::h2d.start(copy_,il,(int)from_file.size());
            for (int q : from_file)""",
        ),
        (
            "                                cudaMemcpyHostToDevice, copy_);",
            "                                cudaMemcpyHostToDevice, copy_);\n            qtest::h2d.end(copy_);",
        ),
        (
            "        cudaStreamWaitEvent(st, B.copied, 0);",
            """        cudaStreamWaitEvent(st, B.copied, 0);
        qtest::prefill_compute.start(st,il,nb);""",
        ),
        (
            "        cudaEventRecord(B.done, st);",
            """        qtest::prefill_compute.end(st);
        cudaEventRecord(B.done, st);""",
        ),
    ],
    "gpu_times.hpp",
)
for path, s in files.items():
    path.write_text(s)
