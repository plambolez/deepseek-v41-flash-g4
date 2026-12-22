"""Apply all guest-only patches to excerpts from the pre-streaming Basalt v3 build.

The fixture keeps the original indentation, order and duplicate anchors.
It lets a single-commit checkout test the historical experiment offline.
"""

import os
import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        guest = root / "opt/basalt"
        for section in (HERE / "v3-patch-sites.txt").read_text().split("=== ")[1:]:
            name, content = section.split("\n", 1)
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"invalid fixture path: {name}")
            p = guest / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
        pin = root / "opt/ds41/source.sha256"
        pin.parent.mkdir()
        pin.write_text("86eaa8c754f36a7c2bc35ff5ea5149c68b94cf1034d7870cac0087daf0996fc2\n")

        class GuestPath:
            cwd = type(root).cwd

            def __new__(cls, *args):
                path = type(root)(*args)
                if path.is_relative_to("/opt"):
                    path = root / path.relative_to("/")
                return path

        old = Path.cwd()
        try:
            os.chdir(guest)
            with patch("pathlib.Path", GuestPath):
                for name in ("overlay", "workers", "pool", "capture", "diagnose", "even"):
                    runpy.run_path(str(HERE / f"{name}.py"))
        finally:
            os.chdir(old)
        checks = {
            "CMakeLists.txt": "target_link_libraries(basalt PRIVATE gomp)",
            "src/core/expert_tier_lookup.cpp": "qtest::handle(layer,e)",
            "src/kernels/cpu/pool.cpp": "MX_EVEN",
            "src/kernels/cpu/native_expert.cpp": "qtest::Task qtask(1)",
            "src/models/deepseek41/ops_kernels_routed.cpp": "qtest::record(",
            "src/models/deepseek41/prefill_ffn.cpp": "qtest::batch(",
        }
        for name, needle in checks.items():
            if (guest / name).read_text().count(needle) != 1:
                raise RuntimeError(f"probe missing from {name}")


if __name__ == "__main__":
    main()
