// Included inside the FMX1 adapter's private namespace in streaming images.
struct Upload {
    uint8_t* slot;
    size_t capacity;
    cudaStream_t stream{};
    cudaEvent_t copied{};
    bool pending = false;
    Upload(uint8_t* base, size_t size) : slot(base), capacity(size) {
        cuda_ok(cudaSetDevice(0));
        cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_ok(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming | cudaEventBlockingSync));
    }
    Upload(const Upload&) = delete;
    ~Upload() {
        wait();
        cudaEventDestroy(copied);
        cudaStreamDestroy(stream);
    }
    uint8_t* target(const fmx_read::Job& j) {
        check(!pending && j.bytes <= capacity, "invalid GPU receive slot");
        return slot;
    }
    void submit(const fmx_read::Job& j) {
        cuda_ok(cudaMemcpyAsync(j.dst, slot, j.bytes, cudaMemcpyHostToDevice, stream));
        cuda_ok(cudaEventRecord(copied, stream));
        pending = true;
    }
    void wait() {
        if (pending) cuda_ok(cudaEventSynchronize(copied));
        pending = false;
    }
};

// Do this before the asynchronous reader starts. Tier planning can
// query the physical allocations while the reader is still running.
void State::place_compact(bool plain) {
    auto layout = std::make_unique<CompactTier::Layout>();
    const auto bytes = [&](int id) {
        const auto& shard = (archive.kinds[id] == 1 ? gpu : cpu)[id / experts];
        return shard.span(id % experts);
    };
    if (!layout->plan(archive.kinds, policy->rank, bytes, warm_size, policy->stride, plain)) return;
    const size_t shift = layout->moved * policy->stride;
    warm_size = layout->host_bytes;
    cold.count += layout->moved;
    cold.bytes += shift;
    ram_size = warm_size + cold.bytes;
    vram_size += layout->card_bytes - shift;
    check(ram_size <= archive.ram, "compact tier exceeds RAM plan");
    std::fprintf(stderr, "fastmx placement compact=%d displaced=%zu stride=%zu gpu_extra=%zu\n",
                 layout->count, layout->moved, layout->stride, vram_size - archive.device);
    hot.layout = std::move(layout);
}

void State::stream_load() try {
    using fmx_read::Job;
    const bool oracle = mode == Mode::oracle;
    cuda_ok(cudaSetDevice(0));
    if (scratch_size) scratch = device_alloc(scratch_size);
    fastmx::Tables tables{};
    if (!oracle) {
        File(dir + "/tables.bin").read(&tables, sizeof(tables), 0);
        fastmx::gpu_init(dir.c_str());
        if (fused) fastmx::init_dots(tables);
    } else {
        warm_size = ram_size;
    }
    fmx_stream::Channel channel;
    channel.connect_to(model + ".sock", archive, oracle);
    ram = anonymous(oracle ? ram_size - reference_bytes : warm_size + cold.bytes);
    if (oracle && reference_bytes) {
        int fd = ::open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
        check(fd >= 0 && !posix_fallocate(fd, 0, reference_bytes), "native control scratch");
        void* p = mmap(nullptr, reference_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        check(p != MAP_FAILED, "native control mapping");
        reference = static_cast<uint8_t*>(p);
        std::fprintf(stderr, "fastmx native control only: temporary_file_bytes=%zu\n", reference_bytes);
    }
    vram = device_alloc(vram_size);
    fmx_read::Partition warm{0, warm_size}, pinned{0, oracle ? 0 : cold.bytes}, card{0, vram_size};
    std::vector<Job> host_jobs, device_jobs;
    // The supervisor checks the archive's CPU/GPU objects independently.
    // The job queues check the actual physical destinations independently.
    size_t largest = 0, payload[2]{}, physical[2]{};
    const auto* layout = hot.layout.get();
    if (layout) {
        hot.base = vram;
        hot.spare_device = vram + card.reserve(layout->stride, 0);
        hot.spare_host = ram + warm.reserve(layout->stride, 0);
    }
    // Distribute the registered CPU1 prefix across all layers. With
    // layer-major RAM, the last layers cannot spill even on idle PCIe.
    // The GPU and cold partitions keep their original relative order.
    std::vector<int> order(total);
    std::iota(order.begin(), order.end(), 0);
    if (!oracle && policy && tables.length == fastmx::row::gu && (balance || layout)) {
        auto key = [&](int id) {
            if (layout && layout->on_card[id]) return -1;
            return archive.kinds[id] == 0 ? policy->rank[id] : 0;
        };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key(a) < key(b); });
    }
    for (int id : order) {
        if (oracle && !selected[id]) continue;
        const int l = id / experts, e = id % experts;
        const bool device = oracle ? native_device[id] : gpu[l].span(e) != 0;
        const bool dma = !oracle && (cold_id[id] || (layout && layout->displaced[id]));
        const bool on_card = (device && !dma) || (layout && layout->on_card[id]);
        const auto& shard = (device ? gpu : cpu)[l];
        const auto bytes = oracle ? blob : shard.span(e);
        const size_t stride = policy && (device || dma) ? policy->stride : layout ? layout->stride : 0;
        auto& part = on_card ? card : dma ? pinned : warm;
        const auto at = part.reserve(bytes, stride);
        const auto split = ram_size - reference_bytes;
        auto* dst = oracle && !device && at >= split ? reference + (at - split)
                                                     : (on_card ? vram : dma ? ram + warm_size : ram) + at;
        by_id[id] = dst;
        int source = oracle ? layers * 2 : (device ? layers : 0) + l;
        size_t start = oracle ? offset + id * blob : shard.at[e];
        (on_card ? device_jobs : host_jobs).push_back({id, source, start, bytes, dst});
        payload[device] += bytes;
        physical[on_card] += bytes;
        if (on_card) largest = std::max(largest, bytes);
    }
    card.finish();
    pinned.finish();
    check(warm.capacity - warm.used < 4096 && (layout ? warm.capacity : warm.used) + pinned.used == ram_size,
          "RAM partition mismatch");

    // Both row partitions must be pinned before their first writes. Start
    // downloading completed ranges while the driver pins the rest.
    fmx_read::PinPlan plan;
    size_t cold_ranges = 0;
    if (layout) {
        plan.append(host_jobs, ram + warm_size, cold.bytes, policy->stride);
        cold_ranges = plan.ranges.size();
        plan.append(host_jobs, ram, compact_limit(), layout->stride, layout->stride);
        for (const auto& j : host_jobs) by_id[j.id] = j.dst;
    }

    // Spread concurrent reads across shards within each available batch.
    if (!oracle) {
        auto stripe = [](const Job& a, const Job& b) { return a.id % experts < b.id % experts; };
        std::stable_sort(host_jobs.begin(), host_jobs.end(), [&](const Job& a, const Job& b) {
            return a.batch != b.batch ? a.batch < b.batch : stripe(a, b);
        });
        std::stable_sort(device_jobs.begin(), device_jobs.end(), stripe);
        if (!layout)
            std::stable_partition(host_jobs.begin(), host_jobs.end(), [&](const Job& j) { return cold_id[j.id]; });
    }
    std::atomic<size_t> remaining{oracle ? 0 : cold.count}, retries{0};
    auto validate = [&](const Job& job, uint8_t* p) {
        if (oracle) return;
        auto kind = archive.kinds[job.id];
        if (kind == 1 || kind == 3) {
            check(fastmx::gpu_valid(p, job.bytes), "bad paired expert");
            fastmx::Header h;
            std::memcpy(&h, p, sizeof(h));
            check(tables.width == 2 && fastmx::matches(h, tables), "wrong paired tables");
            if (policy) policy->len[job.id] = h.end;
            if ((kind == 3 || (layout && layout->displaced[job.id])) && --remaining == 0 && !layout && !cold.base) {
                cuda_ok(cudaSetDevice(0));
                double before = omp_get_wtime();
                cold.open(ram + warm_size);
                std::fprintf(stderr, "fastmx registration start_s=%.4f duration_s=%.4f\n",
                             before - archive.begin, omp_get_wtime() - before);
            }
        } else {
            check(fastmx::host_valid(p, job.bytes) &&
                  fastmx::host::get32(p) == (kind == 0 ? fastmx::host::magic : fastmx::host::dense_magic),
                  "wrong host encoding");
        }
    };
    constexpr int gpu_workers = 88, cpu_workers = 176;
    std::atomic<size_t> ready{0};
    std::future<void> registration;
    if (layout) {
        compact_dma = true;
        registrations.reserve(plan.ranges.size());
        registration = std::async(std::launch::async, [&] {
            cuda_ok(cudaSetDevice(0));
            const double before = omp_get_wtime();
            cudaError_t result = cudaSuccess;
            for (size_t i = 0; i < plan.ranges.size(); ++i) {
                const auto& range = plan.ranges[i];
                result = register_ram(range.base, range.bytes);
                if (result != cudaSuccess) {
                    cudaGetLastError();
                    // A partial tier cannot serve DMA. Keep a complete cold
                    // tier if only the optional compact registration failed.
                    cold.pin = i >= cold_ranges;
                    unregister_ram(cold.pin ? cold_ranges : 0);
                    break;
                }
                ready.store(i + 1);
                ready.notify_all();
            }
            if (result == cudaSuccess) compact_pin = compact_limit();
            ready.store(SIZE_MAX); // release the pageable tail, also on fallback
            ready.notify_all();
            std::fprintf(stderr, "fastmx compact registered_bytes=%zu cold_bytes=%zu seconds=%.4f status=%s ranges=%zu\n",
                         compact_pin, cold.bytes, omp_get_wtime() - before, cudaGetErrorString(result), registrations.size());
            cold.open(ram + warm_size, true);
        });
    }
    auto host = std::async(std::launch::async, [&] {
        if (!oracle && !layout) {
            cuda_ok(cudaSetDevice(0));
            pin_compact();
            if (compact_dma) {
                // Long-term pinning of already populated huge pages can
                // get stuck migrating CMA pages. Fault both registered
                // partitions in their final homes before the first GET.
                double before = omp_get_wtime();
                cold.open(ram + warm_size);
                std::fprintf(stderr, "fastmx early cold registration seconds=%.4f\n", omp_get_wtime() - before);
            }
        }
        auto n = fmx_read::fill(archive.objects, host_jobs, cpu_workers,
                                [&](int) { return fmx_read::Direct{layout ? &ready : nullptr}; }, validate, &retries);
        std::fprintf(stderr, "fastmx RAM received bytes=%zu seconds=%.4f\n", n, omp_get_wtime() - archive.begin);
        return n;
    });
    const auto staging = largest * gpu_workers;
    uint8_t* slab = nullptr;
    cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&slab), staging, cudaHostAllocDefault));
    size_t card_bytes = fmx_read::fill(archive.objects, device_jobs, gpu_workers,
        [&](int i) { return Upload(slab + i * largest, largest); }, validate, &retries);
    auto copied = omp_get_wtime() - archive.begin;
    cuda_ok(cudaFreeHost(slab));
    auto host_bytes = host.get();
    if (registration.valid()) registration.get();
    auto landed = omp_get_wtime() - archive.begin;
    check(host_bytes == physical[0] && card_bytes == physical[1], "incomplete FMX1 transfer");
    std::fprintf(stderr, "fastmx received ram=%zu gpu=%zu\n", host_bytes, card_bytes);
    check(!remaining, "incomplete cold partition");
    // All workers have finished updating policy lengths before fallback.
    if (policy && !cold.pin) {
        policy->close();
        policy.reset();
    }
    std::fprintf(stderr, "fastmx workers host=%d gpu=%d retries=%zu\n", cpu_workers, gpu_workers, retries.load());
    channel.send_words({payload[0], payload[1], staging, uint64_t(copied * 1e6), uint64_t(landed * 1e6),
                        cold.pin && !oracle ? cold.bytes : 0, host_jobs.size() + device_jobs.size(), retries.load()});
    archive.objects.clear();
} catch (const std::exception& e) {
    fail(e.what());
}
