# DeepSeek V4.1 Flash on one G4

This project runs [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
on one Google Cloud `g4-standard-48` Spot VM. It targets interactive use
with one active generation. A [modified Basalt 0.10.0](basalt/README.md#changes-for-single-g4-inference)
keeps the routed experts in GPU and host memory, decodes packed weights
on the GPU and serves requests while the Engram table fills local SSD.

View the [visual showcase and interactive cutaway](https://plambolez.github.io/deepseek-v41-flash-g4/) or read the [full technical report](https://plambolez.github.io/deepseek-v41-flash-g4/technical.html).

## Measurements

On the [four warm decode fixtures](startup/results/dspark.md), one G4
averaged **58.86 tokens/s** without drafting and **100.10 tokens/s** with
DSpark. On a short arithmetic prompt, the drafting build reached the first
visible answer in **60.43 seconds** on an ordinary launch (and **115.06 s**
on a slower boot); an earlier no-drafting trial averaged a median
**59.77 seconds** across three fresh VMs ([fmx1.md](startup/results/fmx1.md)).
Spot capacity and early network reads can add delays. See
[delivery during startup](startup/results/engram.md) and
[request costs](startup/results/storage.md).

## Try the offline checks

Run from the repository root with Bash, Python 3.9+, NumPy, Requests and
a C++20 compiler. The checks use temporary local sockets. Install libcurl
development files for the native transfer tests.

```sh
startup/check
quant/check
```

## Reproduce the cloud setup

**`startup/serve` creates a billable VM.** This repository contains the
code and measurements; it distributes no weights, archives or VM images.

> **Warning on Google Cloud networking and storage costs:** Every cold start
> streams ~480 GB from Cloud Storage. Transfer is free only inside the
> **same region** from a **single-region Standard** bucket (~2–3¢ in read
> operations). Reading across regions, using dual/multi-region or colder
> storage classes, or pulling over the public internet incurs per-GB
> egress/retrieval fees on every launch and can easily cost more than the
> VM itself. Keep the bucket and VM in the exact same region (retry
> stockouts in another zone of the same region) and check
> [Cloud Storage pricing](https://cloud.google.com/storage/pricing) before
> modifying `startup/serve`.

Prerequisites:

- A `git clone` of this repository (image scripts call `git ls-files`, so a ZIP download will not work)
- Authenticated `gcloud` CLI and a Google Cloud project with a regional Standard bucket in `us-central1`
- Regional GPU quota for **1 × NVIDIA RTX PRO 6000** (`g4-standard-48` Spot)

Steps:

1. [Configure your project and bucket](cloud/README.md#configure-your-project)
   and stage the [two native model parts](MODEL.md#artifact-identity).
2. [Build and verify the FMX1 archive](quant/fast/README.md#make-the-archive)
   (runs on the G4 itself in ~6 min, or ~2 min on a high-core CPU VM such as
   `c4n-standard-192`) and [build matching images](startup/image/README.md).
3. [Start the server](startup/README.md#serve-on-a-g4) and connect to
   `http://127.0.0.1:8080/v1` with model `ds41`. Ctrl+C closes the tunnel
   and requests VM deletion.

[Hardware](G4.md) · [Engine walkthrough](BASALT.md) · [Expert kernels](quant/fast/kernels.md) · [Interactive workload](quant/fast/workload/README.md)

Project code is [MIT licensed](LICENSE). See [Basalt's license](basalt/LICENSE)
and [third-party notices](basalt/THIRD_PARTY_LICENSES). Model terms are separate.
