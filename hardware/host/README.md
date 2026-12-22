# The G4 host viewed from Linux

This reference covers guest-visible x86-64 code and storage on **g4-standard-48**. All throughput examples below are calculations or measurements on other systems. There are no G4 results yet.

| Question | Start here |
|---|---|
| Can a wider vector instruction accelerate this loop? | [Zen 5 execution and C++](zen5.md) and [register-only FMA probe](fma.cpp) |
| Why does a worker pool stop scaling? | [Linux placement, pages and coordination](linux.md) |
| Which requests reach the disks? | [File I/O, queues and storage](storage.md) and [read-only fio sweep](read-sweep.sh) |

## Establish the boundary

Google's [G4 table and notes](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines#g4-machine-types) assign **48 hardware threads** and label instance memory **180 GB**. Its [CPU platform table](https://docs.cloud.google.com/compute/docs/cpu-platforms) maps G4 to AMD EPYC 9B45, fifth-generation Turin, 2.7 GHz base, 3.5 effective, 4.1 maximum boost. Two threads per core by default implies 24 cores. Check affinity, quota and sibling exposure before using that count. Published clocks cannot convert a measured interval into core cycles.

AMD documents processor-family possibilities. Its [9005 architecture overview, 58462, chapters 2–4](https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/user-guides/58462_amd-epyc-9005-tg-architecture-overview.pdf) describes one core complex (CCX) per core die (CCD), up to 8 classic or 16 dense cores sharing 32 MB L3 per CCX, with CCDs connected through the I/O die. The I/O die connects memory controllers and I/O. Disabled cores, link count, memory interleaving and NUMA configuration vary. The [EPYC processor white paper, pp. 7–10](https://docs.amd.com/api/khub/documents/UIqhAbjRhgnzgzzdVU4pUw/content) describes 48 KB L1 data, 1 MB L2 per core and a configurable execution width for AVX-512.

**Unknown for the guest** are CCD coverage, effective slice of each cache, physical DIMM rate, channel share, BIOS width setting, and contention outside the VM. Even a coherent guest topology is a view through the hypervisor. Two AMD documents above give 6000 and 6400 MT/s in different platform tables. With twelve independent 64-bit channels those produce 576 and 614.4 decimal GB/s respectively before overhead. Neither describes a G4 memory entitlement. Dividing by a guessed number of VMs has no evidentiary basis.

## Measurement record

Capture VM shape, region/zone, provisioning type, guest image and kernel, container limits, compiler and flags, binary digest, loaded libraries, affinity and SMT policy, placement and first-touch policy, working set, operation mix, data type, iterations, warmup and concurrent activity. Record CUDA driver/toolkit, GPU load and storage configuration even for host runs. For standalone probes mark pack and model placement inapplicable. For integrated runs include immutable input identity, actual placement and request trace. Save raw runs, including slow samples, on persistent storage after collection. Review mount paths and identifiers before sharing.

Google's [PMU enablement documentation](https://docs.cloud.google.com/compute/docs/enable-pmu-in-vms) omits G4 from its supported series. Treat hardware events and AMD IBS as optional. Check `perf list` and an actual counting run. Distinguish unsupported, access denied, multiplexed and genuinely zero. Reproducible wall-clock experiments should survive without PMU access.
