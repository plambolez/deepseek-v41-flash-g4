"""Offline checks for the build inputs, image ancestry and boot gating."""
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).parent.resolve()
PAIR = run_path(str(HERE / "pair"))


@patch.dict(os.environ, PROJECT="test-project", BUCKET="test-bucket", READER_SA="reader@example.invalid",
            IMAGE_PREFIX="test-engine", OWNER_LABEL="test-owner")
class Images(unittest.TestCase):
    def test_scratch_guard_only_extends_names_for_serving_guests(self):
        # Stop just before the device checks. No block device is ever opened.
        script = (PAIR["ROOT"] / "cloud/scratch").read_text().split(': "${SUDO_UID:', 1)[0]
        self.assertNotIn("mdadm", script)
        fake = """curl() {
    case "${!#}" in
        */instance/name) echo "$name_arg" ;;
        */project/project-id) echo "$project_arg" ;;
        */attributes/ds41-project) echo "$PROJECT" ;;
        */attributes/ds41-autostart) echo "$mode_arg" ;;
        *) return 1 ;;
    esac
}
"""
        for name, mode, ok in [
                ("ds41-test", "", True), ("ds41-ttft-001122aabbcc", "", True),
                ("ds41-lab-001122aabbcc", "1", True), ("ds41-chat-001122aabbcc", "abliterate", True),
                ("ds41-lab-001122aabbcc", "0", False), ("ds41-lab-001122aabbcc", "", False),
                ("ds41-lab-001122aabbcc", "other", False), ("ds41-lab-001122aabbc", "1", False),
                ("ds41-bake-dev-001122aabbcc", "1", False), ("other-lab-001122aabbcc", "1", False)]:
            for project in (os.environ["PROJECT"], "another-project"):
                with self.subTest(name=name, mode=mode, project=project):
                    run = subprocess.run(["bash", "-c", fake + script], capture_output=True,
                                         env=dict(os.environ, name_arg=name, mode_arg=mode, project_arg=project))
                    self.assertEqual(run.returncode == 0, ok and project == os.environ["PROJECT"])

    def test_launch_wrappers_forward_project_accounts_and_bucket(self):
        # A shell function intercepts every call, even if the SDK is installed.
        shell = """
gcloud() {
    echo "$CLOUDSDK_CORE_PROJECT $*"
}
source "$@"
"""
        env = dict(os.environ, TRANSFER_SA="importer@example.invalid", CLOUDSDK_CORE_PROJECT="other")
        for args, expected in [
                (["prepare", "import"], ["test-project compute", "--service-account=importer@example.invalid",
                                         "ds41-bucket=test-bucket"]),
                (["prepare", "build"], ["test-project compute", "--service-account=reader@example.invalid",
                                        "ds41-bucket=test-bucket"]),
                (["spot", "us-central1-f"], ["--project=test-project", "--image-project=test-project",
                                             "--image=test-engine-v1", "--service-account=reader@example.invalid",
                                             "ds41-project=test-project", "--zone=us-central1-f"])]:
            cmd = ["bash", "-c", shell, "test", str(PAIR["ROOT"] / "cloud" / args[0]), args[1]]
            result = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
            for flag in expected:
                self.assertIn(flag, result.stdout)
            bad = dict(env, PROJECT="")
            result = subprocess.run(cmd, capture_output=True, text=True, env=bad)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_boot_exports_model_pins_and_requires_an_index(self):
        boot = (HERE / "boot").read_text()
        settings = boot[boot.index("BUCKET=$(metadata"):boot.index("    ulimit -c")]
        shell = """set -eu
base=$PWD
metadata() {
    case "$1" in
        ds41-bucket) echo test-bucket ;;
        ds41-native-01) echo 101 ;;
        ds41-native-02) echo 202 ;;
        ds41-fmx-index) echo "$pin" ;;
        ds41-engram-generation) echo 404 ;;
        *) return 1 ;;
    esac
}
""" + settings + "fi\nenv\n"
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "fmx-image").touch()
            for pin in ("gs://test-bucket/row/index.json#303", ""):
                result = subprocess.run(["bash", "-c", shell], cwd=work, env={"pin": pin},
                                        capture_output=True, text=True)
                if pin:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for key in ("BUCKET=test-bucket", "DS41_GENERATION_01=101", "DS41_GENERATION_02=202",
                                "DS41_FMX_INDEX=" + pin, "DS41_ENGRAM_GENERATION=404"):
                        self.assertIn(key, result.stdout.splitlines())
                else:
                    self.assertNotEqual(result.returncode, 0)

    def test_digest_and_permissions(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            tracked = "basalt/CMakeLists.txt"
            files = [tracked, "startup/start-serving", "cloud/stream.py", "cloud/scratch",
                     "startup/image/boot", "startup/image/ds41.service", "startup/image/finalize",
                     "startup/loader/sidecar.py", "cloud/1214-experts.json", "cloud/download", "cloud/relay.py"]
            files.extend("cloud/ds41_download/" + name for name in
                         ["__init__.py", "source.py", "transfer.py", "checksums.py", "files.py",
                          "build", "transport.hpp", "client.cpp"])
            for name in files + ["basalt/.env", "startup/image/test_pair.py"]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
                path.chmod(0o600)
            (root / "startup/image/boot").chmod(0o700)
            target = root / "test.gz"
            make = PAIR["bundle"]
            with patch.dict(make.__globals__, ROOT=root), patch.object(
                    subprocess, "check_output", return_value=tracked.encode() + b"\0"):
                original = make(target)
                os.utime(root / tracked, (2, 2))
                self.assertEqual(original, make(target))
                with tarfile.open(target) as archive:
                    self.assertEqual(len(archive.getnames()), len(files))
                    self.assertEqual(archive.getmember(tracked).mode, 0o644)
                    self.assertEqual(archive.getmember("ds41/boot").mode, 0o755)
                    self.assertNotIn("basalt/.env", archive.getnames())
                (root / tracked).write_text("changed")
                self.assertNotEqual(original, make(target))

    def test_fmx_bundle_keeps_tracked_engine_sources_verbatim(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "fmx.tar.gz"
            PAIR["bundle"](path, True)
            with tarfile.open(path) as archive:
                files = set()
                for member in archive:
                    name = member.name
                    files.add(name)
                    if name.startswith("basalt/"):
                        self.assertEqual(archive.extractfile(member).read(), (PAIR["ROOT"]/name).read_bytes(), name)
                self.assertTrue({"ds41/fmx-image", "ds41/loader/fmx.py", "ds41/loader/fmx_guest.py",
                                 "ds41/loader/elastic.py", "ds41/ds41_download/transport.hpp", "basalt/src/fmx/engine.cpp",
                                 "basalt/src/fmx/device.cu", "basalt/src/fmx/fused.cu",
                                 "basalt/src/fmx/fmx_load.inc"}.issubset(files))

    def test_dev_then_prod(self):
        build = PAIR["build"]
        for role in ("dev", "prod"):
            calls = []
            def fake(*args, **kwargs):
                calls.append(args)
                return "DS41 PAIR COMPLETE " + role
            with patch.dict(build.__globals__, gcloud=fake, bundle=lambda path: "a"*64), \
                    patch("time.sleep"):
                build(role, "v2")
            by_action = {cmd[1:3]: cmd for cmd in calls if cmd[0] == "compute"}
            self.assertIn(("instances", "delete"), by_action)
            self.assertIn(f"test-engine-{role}-v2", by_action["images", "create"])
            create = by_action["instances", "create"]
            self.assertIn("--scopes=storage-ro", create)
            self.assertIn("--service-account=reader@example.invalid", create)
            self.assertIn("ds41-bucket=test-bucket", " ".join(create))
            self.assertNotIn("ds41-autostart=1", " ".join(create))
            if role == "prod":
                self.assertIn("--image=test-engine-dev-v2", create)
                self.assertNotIn("storage", [cmd[0] for cmd in calls])
            else:
                self.assertIn("ds41-build-digest=" + "a"*64, " ".join(create))
                self.assertEqual(calls[0][-1], "gs://test-bucket/build/" + "a"*64 + ".tar.gz")

    def test_fmx_builder_identity_and_family(self):
        build = PAIR["build"]
        for replace in (False, True):
            calls = []
            name = "ds41-bake-prod-test"
            state = dict(name=name, zone="zones/us-central1-b", labels=dict(owner="test-owner"),
                         disks=[dict(autoDelete=True, source="zone/disks/" + name)], id="100")

            def fake(*args, **kwargs):
                calls.append(args)
                if args[1:3] == ("instances", "describe"):
                    return json.dumps(state)
                if args[1:3] == ("instances", "get-serial-port-output"):
                    if replace:
                        state["id"] = "101"
                    return "DS41 PAIR COMPLETE prod"

            with patch.dict(build.__globals__, gcloud=fake), patch("time.sleep"):
                if replace:
                    with self.assertRaisesRegex(RuntimeError, "builder replaced"):
                        build("prod", "test", True)
                    self.assertFalse(any(c[2] in ("stop", "delete") for c in calls))
                else:
                    build("prod", "test", True)
                    self.assertIn("--family=test-engine-prod-fmx", next(c for c in calls if c[1] == "images"))
                    self.assertIn("owner=test-owner", " ".join(calls[0]))
                    self.assertEqual(calls[-1][1:3], ("instances", "delete"))

    def test_read_ahead_uses_only_the_captured_list_on_gpu(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            script = (HERE / "fmx-image").read_text().replace("cd /opt/ds41", "cd .")
            script = script.replace("/sys/bus/pci/devices/*/vendor", "vendor").replace("/proc/uptime", "uptime")
            (root / "uptime").write_text("2.7 3.1")
            (root / "vendor").write_text("0x8086\n")
            result = subprocess.run(["bash", "-c", script], cwd=root, capture_output=True, check=True)
            self.assertEqual(result.stdout, b"")
            (root / "vendor").write_text("0x10de\n")
            (root / "one file").write_text("discard this")
            (root / "boot.files").write_bytes(b"one file\0")
            result = subprocess.run(["bash", "-c", script], cwd=root, capture_output=True, check=True)
            self.assertIn(b"read-ahead done", result.stdout)
            self.assertNotIn(b"discard this", result.stdout)

    def test_launcher_only_released_after_successful_preparation(self):
        boot = (HERE / "boot").read_text()
        start = boot.index("    mark launcher_start")
        commands = boot[start:boot.index("    exit 0", start)]
        commands = commands.replace(">>/var/log/ds41-serve.log", ">/dev/null")
        shell = """set -euo pipefail
base=/nonexistent
mark() { true; }
prepare_device() { echo diagnostic; "$1"; }
setpriv() { cat; }
"""
        for status in ("true", "false"):
            script = shell.replace('"$1"', status) + commands
            result = subprocess.run(["bash", "-c", script], capture_output=True)
            self.assertEqual(result.returncode == 0, status == "true")
            self.assertEqual(result.stdout, b"ready\n" if status == "true" else b"")

    def test_failed_build_is_never_captured(self):
        build = PAIR["build"]
        calls = []
        def fake(*args, **kwargs):
            calls.append(args)
            return "DS41 BUILD FAILED line 21"
        with patch.dict(build.__globals__, gcloud=fake), patch("time.sleep"), self.assertRaises(RuntimeError):
            build("prod", "bad")
        self.assertNotIn("images", [cmd[1] for cmd in calls])

    def test_disabled_start_does_nothing(self):
        script = (HERE / "boot").read_text()
        # Guard against mutating host state even on a regression.
        snippet = script[:script.index("install -d")] + 'exit 9\n'
        request = snippet[snippet.index("metadata()"):snippet.index("mark()")]
        for mode in ("return 22", "echo 0", "echo false"):
            subprocess.run(["bash", "-c", snippet.replace(request, "metadata() { " + mode + "; }\n")],
                           check=True)


if __name__ == "__main__":
    unittest.main()
