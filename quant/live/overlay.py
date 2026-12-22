"""One-off probe in a disposable v3 development guest only."""

from pathlib import Path

here = Path(__file__).resolve().parent
engine = Path("/opt/basalt")
if (
    Path.cwd() != engine
    or Path("/opt/ds41/source.sha256").read_text().strip()
    != "86eaa8c754f36a7c2bc35ff5ea5149c68b94cf1034d7870cac0087daf0996fc2"
):
    raise ValueError("use the pinned v3 guest")
files = {}


def change(relative, old, new):
    path = engine / relative
    s = files.setdefault(path, path.read_text())
    if s.count(old) != 1:
        raise ValueError((relative, old))
    files[path] = s.replace(old, new)


change("src/models/deepseek41/model.cpp", "s.diag_tier_ram = diag_tier_ram_;", "s.diag_tier_ram = 0;")
change("src/models/deepseek41/model.cpp", "s.diag_tier_vram = diag_tier_vram_;", "s.diag_tier_vram = 114;")
change(
    "src/models/deepseek41/model.cpp",
    "s.diag_tier_frozen = tiers_.diag_tier_frozen;",
    "s.diag_tier_frozen = true;",
)
change(
    "src/models/deepseek41/ops_kernels.cpp",
    "r.homes = prompt_room + prefillp::ahead_bytes(d) + prefillp::kMargin + mod_room + (card == 0 && pack_.vision.bytes ? kVisionRoom : 0);",
    "(void) prompt_room; r.homes = caches + prefillp::workspace_bytes(d,1024) + prefillp::kShortMargin + mod_room;",
)
change(
    "src/core/expert_tier.cpp",
    "if (s_.host.set_ring && !s_.host.set_ring(s_.ring_pieces, err)) return false;",
    "// No long-prompt ring in this probe.",
)
change(
    "src/core/expert_tier.cpp",
    "if (homes_.file > 0) {\n        std::optional<platform::MappedFile>",
    "if (homes_.file > 0 && !qtest::resident()) {\n        std::optional<platform::MappedFile>",
)
change(
    "src/core/expert_tier_ram.cpp",
    "if (!land_ram(err)) return false;",
    """if (!land_ram(err)) return false;
    if (homes_.main!=114 || cover_!=0 || !s_.diag_tier_frozen) { err="unexpected placement"; return false; }
    if (qtest::resident()) qtest::load(s_.path.c_str(),s_.range.offset,res_.data(),n_layers_,n_expert_,homes_.main);""",
)
change(
    "src/core/expert_tier_lookup.cpp",
    "return file_.data() + blob_off_at(layer, e);",
    "if (qtest::resident()) std::abort();\n    return file_.data() + blob_off_at(layer, e);",
)
change(
    "src/core/expert_tier_lookup.cpp",
    "lk.host[i] = blob_of(layer, e);",
    "lk.host[i] = qtest::resident() ? qtest::handle(layer,e) : blob_of(layer, e);",
)
change(
    "src/core/expert_tier_lookup.cpp",
    "++cpu_;\n        }\n    }\n    return true;",
    """++cpu_;
        }
    }
    if (qtest::resident()) qtest::expand(layer,lk.experts,k,lk.host);
    return true;""",
)
change(
    "src/models/deepseek41/prefill_ffn.cpp",
    "if (!platform::pread_all(m_.experts_fd(), B.host + slot_ * (size_t) q, L.bytes, off)) read_ok = false;",
    """if (qtest::resident()) qtest::stage(il,e,B.host + slot_ * (size_t) q,L.bytes);
                    else if (!platform::pread_all(m_.experts_fd(), B.host + slot_ * (size_t) q, L.bytes, off)) read_ok = false;""",
)
change(
    "src/models/deepseek41/prefill_ffn_ahead.cpp",
    "if (!platform::pread_all(m_.experts_fd(), at(i), el.blob_bytes, off)) ok = false;",
    """if (qtest::resident()) std::abort();
                    if (!platform::pread_all(m_.experts_fd(), at(i), el.blob_bytes, off)) ok = false;""",
)
for path, text in files.items():
    path.write_text(f'#include "{here}/hook.hpp"\n' + text)
with (engine / "CMakeLists.txt").open("a") as f:
    f.write(f'''
target_sources(basalt PRIVATE "{here}/hook.cpp")
set_source_files_properties("{here}/hook.cpp" PROPERTIES COMPILE_OPTIONS "-O3;-march=native;-fopenmp")
target_link_libraries(basalt PRIVATE gomp)
''')
