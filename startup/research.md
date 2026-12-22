# Where startup time can go

See [measured cold starts](results/README.md) before choosing an experiment.
The [progressive loader](loader/README.md) supports a sparse expert file
and on-demand Engram pages. Decisions about accepting different model
behavior or anticipating user activity belong to the product owner.

## Find the critical path

For one waiting user, latency is the time to acquire a machine, boot enough
of the guest, satisfy the dependencies of the first forward pass and deliver
the resulting text. Model this as a sequence of dependencies. Concurrent
disk and network work often share CPU and memory bandwidth. Adding the two
isolated durations overstates the time. Taking their maximum can understate
contention. Always compare against a real combined run.

| Phase | Experiment | Evidence to collect |
|---|---|---|
| Before submission | Optionally warm on a high-confidence signal. Keep prompts and cancellation on the controller. | Lead time, abandoned starts, false positives and billable seconds |
| Spot allocation | Rank eligible zones using recent launch success. Retry capacity failures sequentially under the one-GPU quota. | API latency, failure type, attempts, region, actual endpoint readiness |
| Guest boot | Start early with a baked service. Compare the same binary on dev and prod. | Boot marks, startup services, driver readiness, scratch and network time |
| Loading | Remove unnecessary layout conversions, deduplicate transfers and precompute placement hints with live memory validation. | Bytes by source and destination, peak pinned RAM, VRAM and disk, CPU utilization, late waits |
| Prefill | Restore a matching prefix or execute completed layers while later layers load. | Newly computed tokens, prompt latency, last unresolved weight or row per layer |
| Generation | Start without drafting, defer optional work, then measure whether enabling it later pays for itself. | First answer, first 32/128 tokens if available, inter-token gaps, total answer time and quality |
| Idle | Persist reusable state and retire the G4 on an adaptive timeout. | Next-request gap, prefix hits, cost per completed task, restart failures and interruptions |

Measure first, then remove work on the critical path. Keep compatibility,
integrity, ownership and recovery checks. A smaller filesystem is useful
only if it reduces I/O, setup time, cost or maintenance. Prioritize duplicated
large reads over deleting small amounts of inactive code. Store a common
engine artifact and dev/prod runtime manifest. Run quick changes on dev,
validate prod when runtime files, libraries, boot or image contents change,
and periodically repeat the end-to-end control.

## Treat Engram separately

All required row IDs for a known text prompt follow from token IDs, the
previous three tokens and the [pinned hash parameters](../basalt/src/models/deepseek41/kernels/engram_hash.cpp).
Compute those while the VM is being allocated. Generated tokens introduce
new dependencies. Prioritize layer 1 before layer 14, measure exposed waits
and give the background writer only the bandwidth the foreground can spare.

An exploratory local replay used the 1214 tokenizer metadata, BPE with the
pack's pre-tokenization patterns and Basalt's native hash function. Inputs
were prefixes of concatenated project prose and sorted DeepSeek 4.1 C++
sources, without a chat template. These samples describe locality, not
representative user traffic or measured remote latency.

| Input | Unique useful row data | Fraction of 8 MiB Engram chunks touched |
|---|---:|---:|
| 128 tokens, prose / code | 1.50 / 1.14 MiB | 21.7% / 17.1% |
| 2,048 tokens, prose / code | 20.72 / 17.43 MiB | 96.7% / 93.6% |
| 8,192 tokens, prose / code | 77.11 / 54.22 MiB | 100% / 99.9% |
| 131,072 tokens, code | 549.21 MiB | 100% |

Reordering large requests alone offers little benefit for long prompts.
Compare prepacked hot rows, prompt-specific gathers, and [GCS gRPC
multi-range reads](https://docs.cloud.google.com/storage/docs/reference/rpc/google.storage.v2#bidireadobjectrequest).
Account for requests, tail latency, read amplification and actual pages,
including straddling rows. Coalesce duplicate fetches. Keep a separate
high-priority cache for missing ranges. Publish a disk chunk only once its
write is complete and verified. An unwritten sparse extent reads as zeros
and can silently change the model. The progressive reader uses an ordered
prefix and explicit handoff to prevent that failure. Extend the
[short-request check](results/README.md#progressive-loading-on-an-existing-dev-vm)
with exact parity against the complete table on longer token traces
at pinned placement. Measure stalls through the transition.

## Reduce the amount needed for the first answer

* **Exact artifacts.** A compact checkpoint optimized for loading can group
  precomputed tensor layouts and immutable GPU homes in transfer order.
  Keep a byte-verified native reference. A load-once expert may still need
  backing storage after eviction. Prove its lifetime before omitting a copy.
* **Layer overlap.** Prefill early layers as their dependencies become ready.
  Each layer is still needed before the first sampled token. Measure gains
  on long uncached prompts separately from short follow-ups.
* **Expert priorities.** Compare a static profile with the user's previous
  routing history, then measure on later held-out sessions. Actual routes
  depend on activations. A short prompt can span far more than six distinct
  experts per layer. Exact demand misses still block computation.
* **Temporary approximation.** Evaluate startup-specific quantization,
  progressive refinement, or mixed precision by expert. Routing only to
  resident experts changes model behavior. Keep the final reference and
  avoid assuming a low-bit prefix of MXFP4 is a useful quantization.
  KV state computed with early weights survives a weight change. Compare
  finishing the turn on one representation, replaying the prefix on the
  better model, and switching at a validated boundary. A separate small
  model adds tokenizer, answer continuity and state handoff problems.
* **Resume.** Test [Basalt conversation checkpoints](../basalt/docs/running.md#conversations-on-disk---conversation-cache-disk-mib)
  across independent VMs. Persist only with user permission and bind to the
  exact weights, tokenizer, template, cache format and compatible engine.
  Include tool definitions and prefix changes in the invalidation tests.
  A stored conversation or user-specific routing trace can contain private
  information. Keep these out of the public model-artifact workflow.

## When to pay for storage

Use current rates at experiment time. If an extra artifact costs D dollars
per month and there are N starts at H dollars per GPU hour, it must save
3,600 × D / (N × H) billable seconds per start to pay for itself through
compute savings alone. Include request fees, storage lifetime and any
minimum billing interval. A shorter idle timeout can save much more than
the startup seconds. Replay actual request gaps against candidate timeouts,
including capacity retries, missed predictions and time to useful answers.
[GPU suspension](https://docs.cloud.google.com/compute/docs/troubleshooting/troubleshooting-suspend-resume)
cannot preserve this VM's RAM and VRAM. Keep state outside the disposable
guest. Same-region Standard storage remains the starting point.

Related approaches include [ServerlessLLM](https://arxiv.org/abs/2401.14351)
for loading-oriented checkpoints, [Medusa](https://minhui-xie.github.io/papers/asplos25-medusa.pdf)
for precomputing startup state and [DuoServe-MoE](https://arxiv.org/abs/2509.07379)
for prefill and decode prefetching. Their reported performance does not
establish latency on this G4.
