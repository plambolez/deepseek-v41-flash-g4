# From a sleeping G4 to a useful answer

Optimize for one person returning in bursts. The controller already has the
prompt when it asks for a GPU. Start the user clock **before** provisioning
and stop it on the first non-whitespace streamed answer at the client.
Also record reasoning separately, the end of the reply and the largest
visible pause. A short wait for a token followed by a long stall matters.
Interactive follow-ups and uninterrupted tool use remain important after startup.

* [Real G4 results](results/README.md) include the cold-start timeline, failures and placement.
* [Serve on a G4](#serve-on-a-g4) keeps the API open for local clients.
* [Resident loading](loader/diagnosis.md) isolates upstream delays and checks changes in the real engine.
* [Cold-start experiments](#run-a-cold-start) measure a real server.
* [Image pair](image/README.md) explains the common binary and boot contract.
* [Optimization notes](research.md) cover the rest of the design space.
* [Storage measurements](../cloud/README.md) are transfer probes only.
  [Hardware](../G4.md), [pack](../MODEL.md) and [execution](../BASALT.md)
  each have their own reference.

## Serve on a G4

First [configure your project](../cloud/README.md#configure-your-project),
[stage the native pair and FMX1 archive](loader/README.md#publish-on-c4n)
and [build the matching images](image/README.md#fmx1-images). These
resources are external to this repository. Export the settings in the
controller shell, then run `startup/serve` from the repository root.
It requests one **billable** Spot VM in Iowa, starts the model and
opens a loopback SSH tunnel.

Wait for `Ready`, point clients at `http://127.0.0.1:8080/v1` and use
model `ds41`. Early replies can pause on network reads while the 203 GB
Engram table downloads. The launcher announces when it is local. The
reported sustained decode rates apply after that handoff.

A busy port fails before provisioning. Set `--port 8081`
to choose another. Keep the terminal running. Ctrl+C removes the tunnel
and its VM. Spot preemption can end a session early and Compute Engine
deletes the VM after one hour. Scratch and conversation state are temporary.
Startup events go to a private temporary directory. The launcher sends no
test prompt and skips collecting server logs in this mode.

| Command | Launch |
|---|---|
| `startup/serve` | `${IMAGE_PREFIX}-prod-${IMAGE_TAG}`, `DS41_FMX_INDEX`, DSpark 8 and optional Engram cache |
| `startup/serve --plain` | Same release without drafting or the DSpark download |
| `startup/serve --rollback` | Your `ROLLBACK_TAG` image (default `fmx-1221a`) with the same row index |
| `startup/serve --image "${IMAGE_PREFIX}-prod-fmx-2016d"` | Your compatible historical image and `DS41_LEGACY_INDEX` for the [uniform archive](results/fmx1.md#certified-iowa-archive) |

A rollback requires a previously built image compatible with the row archive.
Historical images are not distributed. The default uses dynamic vision, FP8 KV,
131,072 positions and one active request. Four parked conversation slots
share a 512 MiB cache. The [controller](benchmark/cold.py) pins both the
image and the archive generation. The same choices apply to benchmarks.

### Storage cost per launch

Before creating a VM, the controller checks the Iowa buckets and the actual
storage classes for both native parts, the selected index and its expert
shards. It needs bucket read and object list access. These checks overlap
the G4 availability check. The submission clock includes both. A different
region, a multi-region, missing metadata or a non-Standard source stops the
launch. The optional cache can fall back to the original rows on its own.

The default image shares 20,000 optional GET attempts across **all** early
requests, including cache initialization and refills, guesses, duplicate
reads and their retries. Lower it with `startup/serve --optional-gets 500`.
Zero disables these extra reads. Required reads continue, so this caps
[optional spending](results/storage.md)
at $0.008 at the checked rate. A long prompt can still cost more.

At handoff and shutdown the controller reports GCS operations and saves
`storage.json` in the private trace directory. Benchmarks include the same
breakdown in `result.json`. Attempts already include retries. The estimate
counts application calls at list price, including failed attempts that may
be free. It excludes VM, disk, retained storage and network charges.
`startup_usd` excludes the additional native replay in `estimated_usd`.
Interrupted runs report the latest snapshot. Experts report on completion,
so a failed transfer can be missing. Historical images report partial
counts and retain their original policies. Only the metered pair accepts
a custom allowance. Existing servers have no new launch to charge.

## Plan a validation batch

Run `startup/check` from the repo root for offline protocol, C++ socket,
guest and image tests. They use Python 3, NumPy, requests, a C++20 compiler,
temporary Unix and loopback sockets and a mock cloud CLI. With `curl-config`
available the suite also tests the [native transfer probe](loader/native/README.md)
against a local HTTP server.

For repeated requests against a running test server, use `--existing NAME`
in place of `--image` in the command below. Verify that the server is running
the intended build and configuration. This mode leaves cleanup with the VM
owner. Use a fresh launch for measurements that include provisioning and
staging. Keep warm and cold results separate.

## Run a cold start

Run [the offline checks](check) first.

The following **billable** benchmark uses the [same configuration](#serve-on-a-g4)
as the API server. Check your [Spot quota](../cloud/README.md#spot-capacity-and-quotas). Run one
controller at a time. From the repository root with gcloud authenticated,
choose a new path outside Git. Keep private prompts out of shell history
by using a protected file with `--prompt-file`.

```bash
run=$(mktemp -d)
python3 -B startup/benchmark/cold.py --output "$run/production" \
    --prompt 'Reply with only the result of 17 + 25.'
```

The benchmark sends the prompt as soon as the engine is ready and stays
through the switch to local Engram reads. For the historical native trial
add `--image "${IMAGE_PREFIX}-v1"` with a compatible v1 image. The v3 images also use the complete-file gate.
Keep the same prompt, sampling, context and image tag across comparisons.
A fresh trial has a unique VM name and owner label, a local
ephemeral tunnel port, a controller deadline and a one-hour VM deletion cap.
The server binds to guest loopback. The controller collects diagnostics
before deleting its own VM. Confirm deletion after a controller crash or
a `cleanup_unconfirmed` event. Preemption and no capacity count as failed
attempts in the availability report, never successful latency samples.

By default a fresh launch tries Iowa zones b, c and f, then repeats
that sequence once if all three report capacity exhaustion. Each retry
requires confirmation that the previous VM and disk are absent. The
original deadline and submission clock cover every attempt. The trace
records each stockout and the result identifies the serving zone.
Use `--zone us-central1-b` to pin a trial to one zone. For `--existing`,
specify the actual zone if it differs from us-central1-b.

### Optional launch-time abliteration

Add `--abliterate` to a fresh native or FMX1 command in this guide.
Omit it for the original model. The selection lasts for the instance.
Changing it requires a fresh launch. The cold controller still deletes
its VM after the trial. Existing servers and custom boot scripts cannot
take this flag.

Before requesting the VM, the controller downloads the 41,780-byte
[Piecrust 1214 recipe](https://huggingface.co/Piecrust/DeepSeek-V4.1-Flash-1214-Abliterated/blob/c0e40dc1261420661da49d8df8aac7057584ffb1/abliteration-edit.npz)
and checks its pinned SHA-256. The guest checks it again and applies
`W − s Q (Qᵀ W)` to 32 attention outputs and 30 shared expert down
projections on local scratch. The [editor](benchmark/abliterate.py)
uses FP32 and seeded stochastic rounding back to MXFP8. Its bytes may
differ from the publisher's checkpoint. The local part no longer matches
the original section checksum and should be discarded with the instance.
Stored weights, routed experts and the FMX1 archive stay unchanged.

Look for `abliteration_ready` in the timeline before `request_sent`.
Allow extra boot time for the metadata startup script and CPU edit.
This experimental mode can reduce refusals and change answer quality.

### Stream the certified FMX1 archive

The production verification replays eight public fixtures. It submits
arithmetic from cold, counts while Engram fills, checks slicing at handoff
and runs code, prose, reasoning, JSON and vision. It records draft counters
and pooled decode speed for the four longer requests. It then restarts
the server with the original native weights for the same routes and compares
answers, finish reasons and every returned top-five probability row.

```bash
run=$(mktemp -d)
python3 -B startup/benchmark/cold.py --output "$run/verify" --verify-fmx \
    --prompt 'Reply with only the result of 17 + 25.'
```

Use `--verify-engram` in place of `--verify-fmx` to run the four longer
requests both during the fill and after handoff. This also replays all
twelve requests in order against native weights. The controller rejects an
early run that finishes after the flush. Both verification modes enable
private route tracing. Omit both flags to time the first answer without
tracing or native replay. Use `--no-swap` for unpadded
slots. For a different [matched build](image/README.md#fmx1-images),
pass both `--image` and `--fmx-index 'gs://…/index.json#generation'`.

For a continuous [delivery curve](results/engram.md), run
`python3 -B startup/benchmark/curve.py "$run/curve"` on the controller.
It launches a fresh billable Spot VM through `startup/serve`, submits a
long public prompt immediately and counts positions at the client. The
average starts at the first POST and stops at `engram_ready`, including
prompt time and stalls. Keep the controller clock synchronized with the
guest. The runner samples at least 15 more seconds, stops after at least
5,000 positions and closes its guest. Use a new directory outside Git.

The [FMX1 path](loader/README.md#stream-into-basalt) bypasses the native
spill plan in steps 3–5 below. `guest_load_s` starts before resolving the native pair and archive
and ends at the guest's first local `loaded=true` response. `engine_load_s`
starts at server launch. `first_visible_s` starts at controller submission.
Check the guest's registration bytes alongside sampled Linux lock counters.

## How the native baseline runs

1. [The controller](benchmark/cold.py) accepts the prompt, starts a monotonic
   clock and requests the VM. SSH and guest preparation overlap. The request
   stays on the controller through HTTP registration and weight loading. The controller does no remote
   prompt preprocessing yet.
2. [Boot](image/boot) starts the NVIDIA check and [guarded NVMe setup](../cloud/scratch)
   concurrently. It runs the model service as an unprivileged user. The
   `gpu_ready` mark means that nvidia-smi works. CUDA allocation and model
   initialization are separate work. The v1 trial injects the scripts via
   metadata. The paired images include them in the image.
3. [Guest staging](start-serving) pins both object generations, checks the
   section table and writes headers, tokenizer, layout, dense tensors and
   the remaining non-bulk bytes first. The original sections retain their
   offsets. The v1 binary waits for both complete files. In the
   [progressive path](loader/README.md) the engine's final placement
   determines which expert ranges the guest writes and which it streams
   directly into RAM and VRAM. The expert file remains sparse.
4. After the expert spill flushes, the guest fills Engram in the background.
   The engine can serve once all experts and normal runtime state are
   ready. Engram reads use the completed local prefix and a separate
   foreground pool for missing pages until the full table is available.
5. The client sends a streaming text request with thinking disabled, greedy
   sampling and one active slot. The service uses a 131,072-position ceiling,
   FP8 KV, a 136 GiB resident expert budget, no vision and no drafting. The benchmark requires visible content,
   completion tokens, a normal finish and the stream terminator. Check response
   correctness against the prompt as well. A valid stream alone cannot show
   numerical parity or general answer quality.

## Reading the evidence

Read `timeline.jsonl` for client elapsed times and `result.json` for answer,
usage, timing and finish reason. `first_text_s` can include reasoning.
`first_visible_s` measures submission to nonblank answer. Streaming
chunks can contain multiple tokens. Neither measures the instant of an
individual GPU sample. `post_to_visible_s` excludes launch and can include
engine queueing. The controller polls for readiness every 250 ms once
HTTP opens.

Use `guest.jsonl` uptime differences for boot, disk, metadata, engine launch
and expert and Engram readiness. `hardware.log` records the GPU model, power limit,
driver, binary version, Linux OOM kill count since boot and, on paired
images, source digest. Do not subtract a guest uptime from a controller timestamp.
Guest UTC can help align traces approximately. `serve.log` and `engine.log`
supply placement, throughput, streamed bytes and expert gate wait.
The v1 `--decode-timing` option is [restricted to Qwen](../basalt/data/flags.toml).
Use server timings when returned. Never assign unobserved gaps to prefill.

Keep private output, guest logs and gcloud diagnostics outside the repo.
Commit only reviewed public-fixture evidence. Include failed trials,
tool and image versions, source digest, prompt identity, actual placement,
clock definitions and exclusions. Compare distributions across independent
launches before claiming a stable latency target.
