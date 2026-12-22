# Linux placement, memory and synchronization

## Inspect the actual allocation

Run inside the same container and affinity mask as the program. This inventory assumes a conventional cgroup v2 mount. For delegated subtrees inspect `/proc/self/mountinfo` to resolve the actual mount root. Hidden ancestors may impose further limits.

```bash
lscpu -e=CPU,SOCKET,CORE,NODE,CACHE,ONLINE
grep -E '^(Cpus|Mems)_allowed_list' /proc/self/status
python3 - <<'PY'
import os, pathlib
for cpu in sorted(os.sched_getaffinity(0)):
    base = pathlib.Path(f"/sys/devices/system/cpu/cpu{cpu}")
    def read(path):
        try: return path.read_text().strip()
        except OSError: return "?"
    print(cpu, 'siblings', read(base/'topology/thread_siblings_list'),
          [(read(p/'level'),read(p/'type'),read(p/'size'),read(p/'coherency_line_size'),
            read(p/'shared_cpu_list')) for p in sorted(base.glob('cache/index*'))])
PY
cat /proc/self/cgroup
cg=/sys/fs/cgroup$(awk -F: '$1=="0" {print $3}' /proc/self/cgroup)
if test -d "$cg"; then
    for f in cpu.max cpu.stat cpuset.cpus.effective cpuset.mems.effective \
             memory.current memory.high memory.max memory.events memory.stat io.stat; do
        if test -r "$cg/$f"; then echo "$f"; cat "$cg/$f"; fi
    done
fi
cat /proc/pressure/{cpu,memory,io}
cat /sys/kernel/mm/transparent_hugepage/{enabled,defrag}
grep -E '^(MemAvailable|AnonHugePages|Mlocked|Unevictable|PageTables|SwapFree)' /proc/meminfo
```

[Linux cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) distinguishes CPU affinity from bandwidth. A cpu.max of 400000 100000 gives four CPU equivalents over each period. A pool spanning 24 CPUs can consume that budget in a burst, then stall. Compare changes in nr_throttled, throttled_usec and usage_usec with latency spikes. Read memory.events to separate high-limit reclaim, hard limit and OOM events. [Pressure stall information](https://docs.kernel.org/accounting/psi.html) reports time during which tasks are delayed. Use deltas in total microseconds for short windows. Compare cgroup pressure with system pressure, faults, context switches, migrations and steal time.

## Separate locality, parallelism and capacity

1. Choose one allowed CPU per distinct sibling set. Bind each worker separately with [pthread_setaffinity_np](https://man7.org/linux/man-pages/man3/pthread_setaffinity_np.3.html) and read back effective affinity. A process mask alone permits migration within the set. Sweep a compact shared-cache placement and a spread placement at equal worker counts. Repeat with siblings added. If topology is hidden, compare measured worker pair interference and cache-to-cache round trips before assigning labels.
2. Allocate fresh anonymous pages per trial. Have bound workers **write** their own disjoint page-aligned regions before timing. A read may return the shared zero page. Default [NUMA policy](https://docs.kernel.org/admin-guide/mm/numa_memory_policy.html) prefers local allocation subject to cpusets and fallback. Serial initialization can concentrate pages. Compare parallel first touch, serial first touch and interleave only where multiple guest nodes exist. Inspect `/proc/$pid/numa_maps` and `numastat -p "$pid"` before and after. Guest node IDs cannot establish host physical placement.
3. Sweep working sets from 8 KiB through multiple times the visible LLC. Separate contiguous reads, one randomized dependent chain per 64-byte line, 2/4/8 independent chains and one random line per page. Randomize intra-page offsets too to separate TLB effects from repeated cache-set conflicts. Report ns per dependent load versus aggregate lines/s. Vary prefetch distance from zero in units of independent work. Look for useful latency overlap followed by extra traffic or premature eviction.
4. Repeat with [THP](https://docs.kernel.org/admin-guide/mm/transhuge.html) advised and disabled per anonymous mapping before touching. Count AnonHugePages and RSS in smaps and changes in vmstat thp counters. A 2 MiB page spans 512 base 4 KiB pages. Potential translation savings trade against sparse allocation, compaction and first-touch tails. Guest huge mappings leave host translation choices unknown. Time provisioning and steady state separately.
5. Introduce a simultaneous host-device copy, then a direct storage reader, then both. Measure bandwidth loss on **each** operation and time blocked on the slowest completion. For example, an ordinary cold CPU copy may consume one line read, one destination ownership read and one writeback per output line. A GPU upload reads the output again. This is a traffic model. Caching, write combining and ownership optimizations can change it.

[glibc 2.41's x86 move implementation](https://github.com/bminor/glibc/blob/glibc-2.41/sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S#L19-L48) uses size, overlap, relative page offsets and runtime thresholds to select vector, repeated byte move and non-temporal paths. Compare the installed libc and compiler-inlined copy separately. For non-temporal experiments use aligned complete output lines with little near-term CPU reuse, include the required store fence before publication and test a subsequent consumer. A fast producer can leave a cold consumer.

## Coordinate workers

Use per-worker output and padded counters, then reduce once. [False sharing](https://docs.kernel.org/kernel-hacking/false-sharing.html) requires shared lines and writes. Compare adjacent counters, one cache line per counter and one shared atomic. Check stride as well as base alignment. More padding increases cache and translation pressure.

For a single producer and consumer, publish a fully populated slot with a release store to a generation counter and acquire that generation before reading. The consumer must release ownership back and the producer must acquire it before overwriting. Relaxed statistics counters provide no publication ordering. C++ atomics alone cannot signal completion of asynchronous DMA. Wait for the corresponding completion first. Benchmark bounded spinning with pause, then blocking wait with a predicate recheck. A preempted producer or shared SMT core can make a spinner expensive. Track queue residence, wakeups and idle CPU cost. Avoid nested pools by independently counting application, BLAS, OpenMP, submission and I/O threads.
