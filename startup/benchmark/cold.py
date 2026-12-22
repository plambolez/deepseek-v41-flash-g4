#!/usr/bin/env python3
"""Serve Basalt on a fresh G4 or time a prompt from submission to streamed reply."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
import re
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time

import storage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud"))
import gce_config as gce

PREFIX = os.environ.get("IMAGE_PREFIX", gce.DEFAULT_IMAGE_PREFIX)
V1 = f"{PREFIX}-v1"
TAG = os.environ.get("IMAGE_TAG", "fmx-1221m")
PRODUCTION = f"{PREFIX}-prod-{TAG}"
DEVELOPMENT = f"{PREFIX}-dev-{TAG}"
ELASTIC = f"{PREFIX}-prod-fmx-1221g"
PREVIOUS = f"{PREFIX}-prod-" + os.environ.get("ROLLBACK_TAG", "fmx-1221a")
LEGACY = f"{PREFIX}-prod-fmx-2016d"
IOWA_G4 = ("us-central1-b", "us-central1-c", "us-central1-f")


class Trace:
    def __init__(self, path):
        self.path = path
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.marks = {}

    def mark(self, event, **data):
        seconds = round(time.monotonic() - self.start, 6)
        row = dict(event=event, elapsed_s=seconds, unix_ms=time.time_ns() // 1000000, **data)
        with (self.path / "timeline.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
        self.marks.setdefault(event, seconds)
        if event == "storage_cost":
            optional = (f", {data['optional_gets']:,}/{data['optional_limit']:,} optional"
                        if data["optional_limit"] is not None else "")
            retries = ""
            if data["retries"] is not None:
                count = sum(data["retries"].values())
                retries = f", {count:,} {'retry' if count == 1 else 'retries'}"
            print(f"GCS ({data['status']}): {data['gets']:,} GETs{retries}{optional}, "
                  f"{data['lists']} lists, estimated ${data['estimated_usd']:.6f}.", file=sys.stderr, flush=True)
        elif event != "delta":
            print(f"{seconds:9.3f}s {event} {data}", file=sys.stderr, flush=True)

    def save(self, name, data):
        (self.path / name).write_text(json.dumps(data, indent=2) + "\n")


def consume(lines, trace, *, probabilities=False):
    """Parse Basalt's one-JSON-per-data-line SSE. Chunks need not match token boundaries."""
    rows = []
    deliveries = []
    answer = []
    usage = timings = finish = None
    generated = visible = None
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError(f"server stream failed: {chunk['error']}")
        usage = chunk.get("usage") or usage
        timings = chunk.get("timings") or timings
        if chunk.get("prompt_progress"):
            trace.mark("prompt_progress", progress=chunk["prompt_progress"])
        for choice in chunk.get("choices", []):
            finish = choice.get("finish_reason") or finish
            if probabilities:
                rows.extend((choice.get("logprobs") or {}).get("content") or [])
            delta = choice.get("delta") or {}
            content = delta.get("content") or ""
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if not (content or thought):
                continue
            if generated is None and (content.strip() or thought.strip()):
                trace.mark("first_text", channel="reasoning" if thought.strip() else "answer")
                generated = trace.marks["first_text"]
            if visible is None and content.strip():
                trace.mark("first_visible")
                visible = trace.marks["first_visible"]
            if content:
                deliveries.append(time.monotonic())
            answer.append(content)
            trace.mark("delta", answer_bytes=len(content.encode()), reasoning_bytes=len(thought.encode()))
    else:
        raise RuntimeError("truncated stream, no [DONE]")
    if finish not in ("stop", "length") or not usage or usage.get("completion_tokens", 0) <= 0:
        raise RuntimeError("missing normal finish or generated token count")
    if generated is None or visible is None:
        raise RuntimeError("no visible answer")
    trace.mark("completed", reason=finish, usage=usage)
    return dict(first_text_s=generated, first_visible_s=visible,
                max_gap_s=max((b-a for a, b in zip(deliveries, deliveries[1:])), default=0),
                **({"probabilities": rows} if probabilities else {}),
                post_to_visible_s=round(visible - trace.marks["request_sent"], 6),
                completion_s=trace.marks["completed"], answer="".join(answer),
                usage=usage, server_timings=timings, finish_reason=finish)


def launch(args, name, nonce):
    ablate = getattr(args, "abliterate", False)
    mode = "abliterate" if ablate else "1"
    project = gce.project()
    first, second = gce.generations()
    metadata = (f"block-project-ssh-keys=TRUE,ds41-autostart={mode},ds41-project={project}"
                f",ds41-bucket={gce.bucket()},ds41-native-01={first},ds41-native-02={second}")
    labels = f"purpose=ds41-ttft,ds41-run={nonce}"
    if getattr(args, "fmx_index", None):
        metadata += (f",ds41-fmx-index={args.fmx_index},ds41-fmx-verify={int(args.verify_fmx)}"
                     f",ds41-fmx-swap={int(not args.no_swap)}")
        metadata += f",ds41-optional-gets={getattr(args, 'optional_gets', 20000)}"
        if getattr(args, "plain", False):
            metadata += ",ds41-fmx-plain=1"
        if os.environ.get("DS41_ENGRAM_GENERATION"):
            metadata += ",ds41-engram-generation=" + gce.setting("DS41_ENGRAM_GENERATION", r"[1-9][0-9]*")
        labels += ",owner=" + gce.owner()
    cmd = ["instances", "create", name, "--machine-type=g4-standard-48", "--image=" + args.image,
           "--image-project=" + project, "--provisioning-model=SPOT", "--maintenance-policy=TERMINATE",
           "--instance-termination-action=DELETE", "--max-run-duration=1h",
           "--boot-disk-type=hyperdisk-balanced", "--boot-disk-size=80GB",
           *(["--local-ssd=interface=NVME"] * 4),
           "--network-interface=network=default,nic-type=GVNIC",
           "--service-account=" + gce.reader(), "--scopes=storage-ro",
           "--metadata=" + metadata, "--labels=" + labels, "--format=json"]
    if ablate or args.startup_script or args.image == V1:
        files = {"startup-script": args.startup_script or ROOT / "startup/image/boot",
                 "ds41-scratch": ROOT / "cloud/scratch", "ds41-stream": ROOT / "cloud/stream.py",
                 "ds41-start-serving": ROOT / "startup/start-serving"}
        if ablate:
            import abliterate
            recipe = args.output / "recipe.b64"
            abliterate.prepare(recipe)
            files.update({"ds41-recipe": recipe, "ds41-edit": Path(abliterate.__file__)})
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        cmd.append("--metadata-from-file=" + ",".join(f"{key}={path}" for key, path in files.items()))
    return cmd


class VM:
    def __init__(self, args, trace):
        self.trace = trace
        self.project = gce.project()
        self.nonce = secrets.token_hex(6)
        self.name = args.existing or "ds41-ttft-" + self.nonce
        self.gcloud = ["gcloud", "compute"]
        self.zone = args.zone or IOWA_G4[0]
        # A caller pinning a zone may be using a zonal disk. For an ordinary
        # fresh launch give transient stockouts one more pass through Iowa.
        self.zones = (self.zone,) if args.zone or args.existing else IOWA_G4 * 2
        self.absent = False
        self.validation = None
        self.ssh = ["ssh", self.name, "--ssh-key-expire-after=1h"]
        self.identity = None
        self.fmx = getattr(args, "fmx_index", None)
        self.owner = gce.owner() if self.fmx else None
        self.row = bool(self.fmx and self.fmx == os.environ.get("DS41_FMX_INDEX"))
        self.plain = getattr(args, "plain", False)
        self.port = getattr(args, "port", None) or 0
        self.abliterate = getattr(args, "abliterate", False)
        self.verify = getattr(args, "verify_fmx", False)
        self.early = getattr(args, "verify_engram", False)

    @property
    def flags(self):
        return ["--project=" + self.project, "--zone=" + self.zone, "--quiet"]

    def command(self, cmd, timeout=90):
        with (self.trace.path / "gcloud.log").open("a+") as err:
            start = err.tell()
            try:
                return subprocess.check_output(self.gcloud + cmd + self.flags, stderr=err,
                                               text=True, timeout=timeout)
            except subprocess.CalledProcessError as exc:
                err.seek(start)
                exc.stderr = err.read()
                raise

    def resources_absent(self):
        # A failed insert may have spent time in STAGING with a boot disk.
        # Never retry an ambiguous result or leave resources in another zone.
        for kind in ("instances", "disks"):
            rows = subprocess.check_output(self.gcloud + [kind, "list", "--project=" + self.project,
                                           "--filter=name=" + self.name, "--format=json(name,zone)"],
                                           text=True, timeout=60)
            if json.loads(rows) != []:
                return False
        return True

    def create(self, cmd):
        for attempt, zone in enumerate(self.zones, 1):
            self.zone = zone
            self.trace.mark("create_requested", zone=zone, attempt=attempt)
            self.absent = False
            try:
                info = json.loads(self.command(cmd, timeout=420))
                break
            except subprocess.CalledProcessError as exc:
                if not re.search(r"\bZONE_RESOURCE_POOL_EXHAUSTED(?:_WITH_DETAILS)?\b", exc.stderr or ""):
                    raise
                self.trace.mark("stockout", zone=zone, attempt=attempt)
                self.absent = self.resources_absent()
                if not self.absent or attempt == len(self.zones):
                    raise
        if isinstance(info, list):
            info = info[0]
        self.identity = str(info["id"])
        self.trace.mark("create_returned", zone=self.zone, instance_id=self.identity, status=info.get("status"),
                        created=info.get("creationTimestamp"), started=info.get("lastStartTimestamp"))

    def collect(self, failed):
        for path, cmd in [
            ("guest.jsonl", self.ssh + ["--command=sudo -n cat /var/log/ds41/events.jsonl"]),
            ("serve.log", self.ssh + ["--command=sudo -n tail -n 250 /var/log/ds41-serve.log"]),
            # Preserve placement at the top even when hundreds of progress lines follow it.
            ("engine.log", self.ssh + ["--command=sudo -n sh -c 'grep -v basalt.load: "
                                       "/mnt/ds41/home/.cache/basalt/*/engine.log | tail -n 250'"]),
            ("hardware.log", self.ssh + ["--command=nvidia-smi --query-gpu=name,power.limit,driver_version,"
                                         "memory.total --format=csv && /opt/basalt/bin/basalt --version && "
                                         "sha256sum /opt/basalt/bin/basalt && "
                                         "grep '^oom_kill ' /proc/vmstat; "
                                         "if test -f /opt/ds41-image; then cat /opt/ds41-image; fi; "
                                         "if test -f /opt/ds41/source.sha256; then cat /opt/ds41/source.sha256; fi; "
                                         "if test -f /opt/ds41/boot.files; then sudo -n journalctl -b --no-pager "
                                         "-u ds41-readahead.service -o cat; fi"]),
            ("serial.log", ["instances", "get-serial-port-output", self.name] if failed else None)
        ]:
            if cmd:
                try:
                    (self.trace.path / path).write_text(self.command(cmd, timeout=45))
                except (OSError, subprocess.SubprocessError) as exc:
                    self.trace.mark("collection_failed", path=path, error=str(exc))

    def cleanup(self):
        # Even a timed-out create can leave an instance. A unique run label
        # binds cleanup to this invocation if the create response was lost.
        try:
            current = json.loads(self.command(["instances", "describe", self.name, "--format=json"]))
        except subprocess.CalledProcessError:
            if not self.resources_absent():
                raise
            self.trace.mark("already_deleted", instance=self.name)
            return
        labels = current.get("labels", {})
        if (labels.get("ds41-run") != self.nonce or labels.get("purpose") != "ds41-ttft"
                or (self.identity is not None and str(current["id"]) != self.identity)):
            raise RuntimeError("refusing to delete an instance with mismatched ownership")
        if self.fmx:
            disks = current["disks"]
            boot = [d for d in disks if d.get("boot")]
            if (labels.get("owner") != self.owner or current["name"] != self.name
                    or not current["zone"].endswith("/" + self.zone)
                    or len(boot) != 1 or not boot[0]["autoDelete"]
                    or not boot[0]["source"].endswith("/disks/" + self.name)
                    or any(d["type"] != "SCRATCH" for d in disks if not d.get("boot"))):
                raise RuntimeError("unexpected FMX1 VM or disks")
        self.command(["instances", "delete", self.name], timeout=240)
        self.trace.mark("deleted", instance=self.name)

    def local_port(self):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", self.port))
            return sock.getsockname()[1]

    @contextlib.contextmanager
    def tunnel(self):
        port = self.local_port()
        args = self.gcloud + self.ssh + self.flags + [
            "--command=echo DS41_CONNECTED; exec tail -n +1 -F /var/log/ds41/events.jsonl",
            "--", "-T", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=20",
            "-L", f"127.0.0.1:{port}:127.0.0.1:8080"]
        with (self.trace.path / "gcloud.log").open("a") as err, \
                (self.trace.path / "watch.log").open("w+") as output:
            proc = subprocess.Popen(args, start_new_session=True, stderr=err, stdout=output)
            try:
                yield port, proc
            finally:
                if proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()


def check_guest(message):
    # The watch file can end in a partial line while SSH appends a record.
    if message.startswith("{") and message.endswith("\n"):
        event = json.loads(message)
        if event.get("event") in ("guest_failed", "serving_failed"):
            raise RuntimeError(f"guest startup failed: {message.rstrip()}")
        return event.get("event")


def receive(vm, payload, deadline):
    trace = vm.trace
    attempts = 0
    while time.monotonic() < deadline:
        attempts += 1
        trace.mark("opening_ssh", attempt=attempts)
        with vm.tunnel() as (port, proc), (trace.path / "watch.log").open() as watch:
            connected = False
            serving = False
            engram_local = False
            partial = ""
            while proc.poll() is None and (serving or time.monotonic() < deadline):
                for message in watch.readlines():
                    message = partial + message
                    partial = ""
                    if not message.endswith("\n"):
                        partial = message
                        continue
                    if message.strip() == "DS41_CONNECTED":
                        trace.mark("ssh_ready")
                        connected = True
                    elif message.startswith("{"):
                        event = check_guest(message)
                        if payload is not None:
                            print(message.rstrip(), file=sys.stderr, flush=True)
                        elif event == "engram_ready":
                            engram_local = True
                            if vm.validation:
                                storage.report(trace, vm.validation)
                            if serving:
                                print("Engram is local. New requests can use direct disk reads.", flush=True)
                        elif not serving and event in ("gpu_ready", "scratch_ready", "server_start",
                                                       "expert_stream_start", "draft_ready", "expert_stream_ready"):
                            trace.mark(event)
                        if event == "abliteration_ready":
                            trace.mark("abliteration_ready")
                if serving:
                    time.sleep(1)
                    continue
                if not connected:
                    time.sleep(0.5)
                    continue
                try:
                    with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=3)) as probe:
                        probe.request("GET", "/health")
                        health = probe.getresponse()
                        status = health.status
                        state = json.loads(health.read() or b"{}")
                except (OSError, http.client.HTTPException):
                    time.sleep(1)
                    continue
                if status not in (200, 503):
                    raise RuntimeError(f"unexpected health status {status}")
                if "http_available" not in trace.marks:
                    trace.mark("http_available", status=status)
                # Keep the prompt on the controller during registration and weight loading.
                if status == 503 or state.get("loading") or state.get("loaded") is not True:
                    time.sleep(0.25)
                    continue
                if vm.abliterate and "abliteration_ready" not in trace.marks:
                    time.sleep(0.25)
                    continue
                if "engine_available" not in trace.marks:
                    trace.mark("engine_available", loaded=state.get("loaded"))
                if payload is None:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    serving = True
                    if vm.fmx and not engram_local:
                        print("Replies can pause while Engram downloads in the background.", file=sys.stderr)
                    print(f"Ready at http://127.0.0.1:{port}/v1 (model ds41). "
                          "Press Ctrl+C to stop.", flush=True)
                    continue
                timeout = max(1, deadline - time.monotonic())
                with contextlib.closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as conn:
                    trace.marks.pop("request_sent", None)
                    trace.mark("request_sent")
                    conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    trace.mark("response_headers", status=response.status)
                    if response.status == 503:
                        time.sleep(2)
                        continue
                    if response.status != 200:
                        raise RuntimeError(f"chat HTTP {response.status}: {response.read(2048)!r}")
                    result = consume(response, trace, probabilities=vm.verify)
                if vm.fmx:
                    import fmx_trial
                    trace.save("first-reply.json", result)
                    fmx_trial.follow(vm, port, result, deadline)
                return result
            if serving:
                raise RuntimeError("SSH tunnel closed while serving")
            time.sleep(2)
    raise TimeoutError("no live Basalt endpoint before deadline")


def run(args):
    serving = getattr(args, "serve", False)
    prompt = args.prompt_file.read_text() if args.prompt_file else args.prompt
    if not serving and not prompt.strip():
        raise ValueError("empty prompt")
    if args.output is None:
        args.output = Path(tempfile.mkdtemp(prefix="ds41-serve-")) / "trace"
        print(f"Startup logs in {args.output}", file=sys.stderr)
    trace = Trace(args.output)
    vm = VM(args, trace)
    payload = None
    if serving:
        request = dict(port=vm.local_port())  # Fail on a busy port before provisioning.
    else:
        options = dict(model=args.model, max_tokens=args.max_tokens, temperature=0, stream=True,
                       stream_options={"include_usage": True}, return_progress=True, reasoning_effort=args.reasoning)
        if vm.verify:
            options.update(logprobs=True, top_logprobs=5)
        payload = json.dumps(dict(options, messages=[{"role": "user", "content": prompt}])).encode()
        request = dict(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), options=options)
    trace.mark("submitted", abliterate=vm.abliterate, instance=vm.name, zone=vm.zone, existing=bool(args.existing),
               image=None if args.existing else args.image, **request,
               **(dict(fmx_index=vm.fmx, swap=not args.no_swap, plain=vm.plain) if vm.fmx else {}))
    if not args.existing:
        if vm.zone not in IOWA_G4:
            raise ValueError("fresh G4 launches require an Iowa zone (b, c or f)")
        with ThreadPoolExecutor(1) as pool:
            # New images check the exact optional cache generation themselves.
            old_cache = vm.fmx and not vm.plain and args.image in (ELASTIC, f"{PREFIX}-dev-fmx-1221g")
            checked = pool.submit(storage.preflight, vm.fmx, bucket=gce.bucket(),
                                  generations=gce.generations(), cache=old_cache)
            if vm.fmx:
                import fmx_trial
                fmx_trial.check_slot(vm.project)
            vm.validation = checked.result()
        trace.mark("storage_checked", **vm.validation)
    cmd = None if args.existing else launch(args, vm.name, vm.nonce)
    success = False
    deadline = trace.start + args.timeout
    watch = trace.path / "watch.log"

    def tick(*_):
        # A POST can be blocked on model readiness before any SSE bytes.
        if time.monotonic() >= deadline:
            raise TimeoutError("cold-start deadline reached")
        if "request_sent" in trace.marks and watch.exists():
            for line in watch.read_text(errors="replace").splitlines(keepends=True):
                check_guest(line)

    previous = signal.signal(signal.SIGALRM, tick)
    signal.setitimer(signal.ITIMER_REAL, 1, 1)
    try:
        if cmd:
            vm.create(cmd)
        result = receive(vm, payload, deadline)
        if vm.abliterate:
            result["abliteration"] = "piecrust-1214-r2"
        if vm.validation:
            result["storage"] = storage.report(trace, vm.validation)
        trace.save("result.json", dict(result, cold_start=bool(cmd), instance=vm.name, zone=vm.zone))
        success = True
        print(json.dumps(result, indent=2), flush=True)
    except KeyboardInterrupt:
        if not serving:
            raise
        trace.mark("stopping")
        success = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        try:
            if not success:
                trace.mark("failed", log="gcloud.log")
            if not serving and (vm.identity or args.existing):
                vm.collect(not success)
            if vm.validation and (serving or not success):
                try:
                    storage.report(trace, vm.validation)
                except (OSError, ValueError, KeyError) as exc:
                    trace.mark("storage_report_failed", error=type(exc).__name__)
        finally:
            if cmd and not vm.absent:
                try:
                    vm.cleanup()
                except Exception as exc:
                    trace.mark("cleanup_unconfirmed", instance=vm.name, error=str(exc))
                    if success:
                        raise  # Otherwise preserve the original provisioning or stream failure.


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="See cloud/README.md for the required project, bucket, service account, image and object pins.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--serve", action="store_true", help="keep a local API open until Ctrl+C")
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path)
    parser.add_argument("--port", type=int, help="local loopback port for --serve (default 8080)")
    parser.add_argument("--output", type=Path, help="new directory for this run (optional for --serve)")
    parser.add_argument("--zone", choices=IOWA_G4, help="pin one zone (default: retry Iowa G4 stockouts, existing VMs use us-central1-b)")
    parser.add_argument("--image", help=f"VM image (default {PRODUCTION})")
    parser.add_argument("--rollback", action="store_true", help=f"use {PREVIOUS} with DS41_FMX_INDEX")
    parser.add_argument("--optional-gets", type=int, help="cap optional Engram GET attempts (0..20000)")
    parser.add_argument("--plain", action="store_true", help="run the row archive without DSpark")
    parser.add_argument("--startup-script", type=Path)
    parser.add_argument("--fmx-index", help="pinned gs://.../index.json#generation, wait through direct Engram")
    parser.add_argument("--verify-fmx", action="store_true", help="trace and replay public parity and vision cases")
    parser.add_argument("--verify-engram", action="store_true",
                        help="include four long replies before the SSD handoff in --verify-fmx")
    parser.add_argument("--no-swap", action="store_true", help="disable FMX1 swap padding and promotion")
    parser.add_argument("--abliterate", action="store_true", help="apply the pinned Piecrust 1214 edit on fresh VM scratch")
    parser.add_argument("--existing", help="debug a running VM without creating or deleting it")
    parser.add_argument("--timeout", type=int, default=3120, help="startup or benchmark deadline in seconds")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--model", default="ds41")
    parser.add_argument("--reasoning", default="none")
    options = parser.parse_args(argv)
    if options.verify_engram:
        options.verify_fmx = True
    if options.serve:
        if options.port is None:
            options.port = 8080
        if not 1 <= options.port <= 65535 or options.verify_fmx:
            parser.error("--serve needs a port in 1..65535 and cannot run --verify-fmx")
    elif options.output is None or options.port is not None:
        parser.error("benchmarks require --output and use an ephemeral port")
    row_index = os.environ.get("DS41_FMX_INDEX")
    if options.rollback:
        if options.existing or options.image or options.startup_script or options.fmx_index:
            parser.error("--rollback selects both image and index for a fresh VM")
        options.image = PREVIOUS
    if not options.existing:
        if not options.image:
            options.image = V1 if options.startup_script else PRODUCTION
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", options.image):
            parser.error("supply a valid Compute Engine image name")
        image = options.image.replace(f"{PREFIX}-dev-", f"{PREFIX}-prod-", 1)
        if image == LEGACY:
            options.fmx_index = options.fmx_index or os.environ.get("DS41_LEGACY_INDEX")
            if not options.fmx_index:
                parser.error("set DS41_LEGACY_INDEX or supply --fmx-index for the uniform archive")
            if options.fmx_index == row_index:
                parser.error("2016d cannot serve the row archive")
        elif image in (PRODUCTION, ELASTIC, PREVIOUS):
            options.fmx_index = options.fmx_index or row_index
            if not options.fmx_index:
                parser.error("set DS41_FMX_INDEX or supply --fmx-index (see cloud/README.md)")
        if "-fmx-" in image and not options.fmx_index:
            parser.error("supply --fmx-index for a custom FMX image so its storage can be checked")
    if options.optional_gets is None:
        options.optional_gets = 0 if options.plain else 20_000
    elif (not 0 <= options.optional_gets <= 20_000 or options.plain or
          options.image not in (PRODUCTION, DEVELOPMENT)):
        parser.error("--optional-gets requires the metered DSpark image and a limit in 0..20000")
    if options.plain and (not row_index or options.fmx_index != row_index):
        parser.error("--plain requires the row archive specified by DS41_FMX_INDEX")
    if options.verify_engram and (options.plain or not row_index or options.fmx_index != row_index):
        parser.error("--verify-engram requires DS41_FMX_INDEX and drafting")
    if options.abliterate and (options.existing or options.startup_script):
        parser.error("--abliterate requires a fresh VM and the standard boot script")
    if options.fmx_index:
        if (options.existing or options.image == V1 or options.startup_script or
                not re.fullmatch(r"gs://[a-z0-9._-]+/[a-zA-Z0-9._/-]+/index\.json#[1-9][0-9]*", options.fmx_index)):
            parser.error("FMX1 needs a pinned index and a fresh matched image")
        if options.verify_fmx:
            sys.path.insert(0, str(ROOT))
            try:
                from quant.fast.run import SHORT
            finally:
                sys.path.pop(0)
            if (options.prompt != SHORT[0][1] or options.model != "ds41" or options.reasoning != "none"):
                parser.error("use the public arithmetic prompt and default model and reasoning for native replay")
            options.max_tokens = SHORT[0][2]
    elif options.verify_fmx or options.no_swap:
        parser.error("--verify-fmx and --no-swap require --fmx-index")
    if options.max_tokens <= 0 or not 1 <= options.timeout <= 3300:
        parser.error("use positive max tokens and a timeout of 1..3300 seconds")
    try:
        gce.project()
        if not options.existing:
            gce.image_prefix()
            gce.bucket()
            gce.reader()
            gce.generations()
            if options.fmx_index:
                gce.owner()
                if os.environ.get("DS41_ENGRAM_GENERATION"):
                    gce.setting("DS41_ENGRAM_GENERATION", r"[1-9][0-9]*")
    except ValueError as exc:
        parser.error(str(exc))
    return options


if __name__ == "__main__":
    options = parse_args()
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if options.serve:
        signal.signal(signal.SIGHUP, interrupt)
    run(options)
