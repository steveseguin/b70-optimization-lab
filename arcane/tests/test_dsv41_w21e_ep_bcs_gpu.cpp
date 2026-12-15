// Wave-21E #453. Imported destination, source-side push. CPU by default
// through test_dsv41_w21e_ep_bcs_gpu.py. One GPU topology per process.
#include "runtime/dsv41_ep_bcs.hpp"

#include <csignal>
#include <memory>
#include <set>

namespace {
using namespace b70::dsv41_ep::bcs;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

constexpr Layout layouts[] = {
    Layout::contiguous(4096),
    {4099, 1, 3, 7, 4099, 4099, 37},
    {259, 17, 5, 11, 283, 301, 43},
};
constexpr uint8_t poison = 0xad;

// Include the full directed identity and step in every block, and mix in
// position so a stale row or a shifted tail cannot pass a repeated-byte test.
void nonce(uint8_t* bytes, size_t n, Edge e, uint32_t step) {
    const uint64_t key = (uint64_t(step) << 16) | (uint64_t(e.src) << 8) | uint64_t(e.dst);
    for (size_t i = 0; i < n; i += 8) {
        uint64_t word = (key + i / 8 * 0x9e3779b97f4a7c15ULL) * 0xd6e8feb86659fd93ULL;
        word ^= word >> 32;
        std::memcpy(bytes + i, &word, std::min(n - i, sizeof(word)));
    }
    // An omitted byte must always differ from an untouched guard.
    std::replace(bytes, bytes + n, poison, uint8_t(~poison));
}

bool exact(const uint8_t* src, const uint8_t* dst, Layout l) {
    size_t pos = 0;
    for (size_t row = 0; row < l.rows; ++row) {
        const size_t start = l.dst_offset + row * l.dst_pitch;
        for (; pos < start; ++pos) if (dst[pos] != poison) return false;
        if (std::memcmp(src + l.src_offset + row * l.src_pitch, dst + start, l.width)) return false;
        pos += l.width;
    }
    for (; pos < l.dst_bytes(); ++pos) if (dst[pos] != poison) return false;
    return true;
}

#ifdef B70_SHARED_HOST_ONLY
template<class Exception, class F> void rejects(F f) {
    try { f(); } catch (const Exception&) { return; }
    throw std::runtime_error("missing expected failure");
}

void cpu_tests() {
    const QueueGroupDesc groups[] = {{1, 3, 64, 128}, {2, 2, 0, 1}, {3, 4, 9, 1},
                                     {7, 2, 1, 4}, {6, 6, 3, 8}, {4, 2, 3, 16}};
    rejects<std::runtime_error>([] { select_bcs_queue_group({}); });
    rejects<std::runtime_error>([&] { select_bcs_queue_group({groups, 3}); });
    CHECK(select_bcs_queue_group({groups, 4}).ordinal == 7);
    CHECK(select_bcs_queue_group({groups, 5}).ordinal == 6);
    CHECK(select_bcs_queue_group(groups).ordinal == 4);
    CHECK(select_bcs_queue_group(groups).maxMemoryFillPatternSize == 16);
    for (int n : {2, 6}) {
        std::set<std::pair<int, int>> seen;
        for (auto e : directed_edges(n)) {
            CHECK(e.src != e.dst && seen.emplace(e.src, e.dst).second);
        }
        CHECK(seen.size() == (n == 2 ? 2u : 30u));
        for (int s = 0; s < n; ++s)
            for (int d = 0; d < n; ++d) CHECK(seen.contains({s, d}) == (s != d));
    }
    for (int n : {-1, 0, 1, 3, 7}) rejects<std::invalid_argument>([=] { directed_edges(n); });

    CHECK(layouts[1].src_bytes() == 4139 && layouts[1].dst_bytes() == 4143);
    CHECK(layouts[2].src_bytes() == 4835 && layouts[2].dst_bytes() == 5129);
    for (auto l : layouts) {
        std::vector<uint8_t> src(l.src_bytes()), dst(l.dst_bytes(), poison);
        nonce(src.data(), src.size(), {0, 1}, 13);
        for (size_t row = 0; row < l.rows; ++row)
            std::memcpy(dst.data() + l.dst_offset + row * l.dst_pitch,
                        src.data() + l.src_offset + row * l.src_pitch, l.width);
        CHECK(exact(src.data(), dst.data(), l));
        for (size_t row = 0; row < l.rows; ++row) {
            const size_t tail = l.dst_offset + row * l.dst_pitch + l.width - 1;
            const auto saved = dst[tail];
            dst[tail] = poison;
            CHECK(!exact(src.data(), dst.data(), l));
            dst[tail] = saved;
        }
        for (size_t p : {size_t(0), l.dst_offset + l.width - 1, dst.size() - 1, dst.size() - l.guard - 1}) {
            dst[p] ^= 1;
            CHECK(!exact(src.data(), dst.data(), l));
            dst[p] ^= 1;
        }
        if (l.rows > 1) {
            dst[l.dst_offset + l.width] ^= 1;
            CHECK(!exact(src.data(), dst.data(), l));
            dst[l.dst_offset + l.width] ^= 1;
        }
        nonce(src.data(), src.size(), {1, 0}, 13);
        CHECK(!exact(src.data(), dst.data(), l));
        nonce(src.data(), src.size(), {0, 1}, 14);
        CHECK(!exact(src.data(), dst.data(), l));
        if (l.rows > 1) {
            // Row three ends on a low byte that must also vary across steps.
            const size_t tail = 3 * l.src_pitch + l.src_offset + l.width - 1;
            CHECK(tail % 8 == 0);
            CHECK(src[tail] != dst[3 * l.dst_pitch + l.dst_offset + l.width - 1]);
        }
    }
    for (Layout bad : {Layout::contiguous(0), Layout{1, 0, 0, 0, 1, 1, 0},
                       Layout{3, 2, 0, 0, 2, 3, 0}, Layout{1, 3, 0, 0, SIZE_MAX, 1, 0},
                       Layout{1, 1, SIZE_MAX, 0, 1, 1, 0}, Layout{1, 1, 0, 0, 1, 1, SIZE_MAX}})
        rejects<std::invalid_argument>([=] { bad.src_bytes(); });

    Pending p;
    int waits = 0;
    auto timeout = [&](uint64_t ns) { ++waits; CHECK(ns == 0); return false; };
    CHECK(p.drain({}, timeout) && waits == 0);
    p.start();
    CHECK(!p.drain({}, timeout) && waits == 1 && p.active());
    rejects<std::logic_error>([&] { p.start(); });
    CHECK(p.drain(deadline(), [&](uint64_t ns) { ++waits; return ns && ns <= 5000000000ULL; }));
    CHECK(!p.active() && waits == 2);
    p.start();
    CHECK(p.drain({}, [](uint64_t ns) { return ns == 0; }));
    std::puts("CPU groups=PASS edges=2,30 layouts=3 nonce=PASS bounded_drain=PASS failures=0");
}
#elif defined(B70_DSV41_EP_HAS_L0)
constexpr size_t sizes[] = {4096, 65536, 524288, 4194304, 16777216};
constexpr size_t capacity = sizes[4], work_items = 256 * 1024;
constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
volatile std::sig_atomic_t stop_requested = 0;
void request_stop(int) { stop_requested = 1; }
void check_stop() {
    if (stop_requested) throw std::runtime_error("stop requested, draining queues");
}

inline uint32_t arithmetic(uint32_t x) {
    for (int i = 0; i < 512; ++i) x = (x ^ (x >> 13)) * 0x85ebca6bu + 17u;
    return x;
}

struct Rank {
    sycl::context context;
    sycl::queue compute;
    sycl::event kernel;
    Pending running;
    ze_context_handle_t ctx;
    ze_device_handle_t dev;
    ze_event_pool_handle_t pool = nullptr;
    Stream local, ccs, bcs;
    void *seed = nullptr, *src = nullptr, *dst = nullptr, *work = nullptr;
    ze_ipc_mem_handle_t handle{};
    std::array<void*, 6> peer{};
    uint32_t nonce_step = 0;
    b70::PageAlignedBuffer<uint8_t> input, output;

    Rank(const Api& api, const sycl::device& d)
        : context(d), compute(context, d, [](sycl::exception_list errors) {
              for (auto& err : errors) std::rethrow_exception(err);
          }, sycl::property::queue::in_order{}),
          ctx(sycl::get_native<backend>(context)), dev(sycl::get_native<backend>(d)),
          local(api), ccs(api), bcs(api) {}

    void init(const Api& api, int rank) {
        const auto groups = api.groups(dev);
        for (auto g : groups)
            std::printf("GROUP rank=%d ordinal=%u flags=%u numQueues=%u maxMemoryFillPatternSize=%zu\n",
                        rank, g.ordinal, g.flags, g.numQueues, g.maxMemoryFillPatternSize);
        const auto copy = select_bcs_queue_group(groups);
        const auto it = std::find_if(groups.begin(), groups.end(), [](auto g) {
            return g.numQueues && (g.flags & compute_flag) && (g.flags & copy_flag) && g.maxMemoryFillPatternSize;
        });
        if (it == groups.end()) throw std::runtime_error("missing compute+copy group with fill support");
        std::printf("SELECT rank=%d compute=%u bcs=%u index=0\n", rank, it->ordinal, copy.ordinal);
        ze_event_pool_desc_t p{};
        p.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        p.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
        p.count = 3;
        check(api.zeEventPoolCreate(ctx, &p, 1, &dev, &pool), "event pool");
        local.create(ctx, dev, it->ordinal, pool, 0);
        ccs.create(ctx, dev, it->ordinal, pool, 1);
        bcs.create(ctx, dev, copy.ordinal, pool, 2);
        ze_device_mem_alloc_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
        for (auto ptr : {&seed, &src, &dst, &work}) {
            const size_t bytes = ptr == &work ? work_items * sizeof(uint32_t) : capacity;
            check(api.zeMemAllocDevice(ctx, &desc, bytes, 4096, dev, ptr), "device allocation");
            CHECK(*ptr);
        }
        check(api.zeMemGetIpcHandle(ctx, dst, &handle), "export destination");
        input.resize(capacity);
        output.resize(capacity);
    }

    // Pageable host transfers are for test input and independent owner
    // readback only. Finish each one before submitting another operation.
    void local_copy(void* to, const void* from, size_t bytes) {
        local.begin();
        local.copy(to, from, bytes);
        local.close();
        local.execute();
        local.finish(deadline());
    }

    void launch(uint32_t step) {
        auto out = static_cast<uint32_t*>(work);
        kernel = compute.parallel_for(sycl::range<1>(work_items), [=](sycl::id<1> i) {
            out[i[0]] = arithmetic(uint32_t(i[0]) + step);
        });
        running.start();
    }

    bool join(Clock::time_point end) {
        return running.drain(end, [&](uint64_t) {
            while (kernel.get_info<sycl::info::event::command_execution_status>() !=
                   sycl::info::event_command_status::complete) {
                if (Clock::now() >= end) return false;
            }
            kernel.wait_and_throw();
            return true;
        });
    }

    void check_work(uint32_t step) {
        local_copy(output.data(), work, work_items * sizeof(uint32_t));
        for (size_t j : {size_t(0), work_items / 2, work_items - 1}) {
            uint32_t got;
            std::memcpy(&got, output.data() + j * sizeof(got), sizeof(got));
            CHECK(got == arithmetic(uint32_t(j) + step));
        }
    }
};

struct Probe {
    Api api;
    std::vector<std::unique_ptr<Rank>> ranks;
    uint32_t step = 0;

    void setup(int cards) {
        std::vector<sycl::device> devices;
        for (const auto& platform : sycl::platform::get_platforms())
            if (platform.get_backend() == backend)
                for (const auto& dev : platform.get_devices(sycl::info::device_type::gpu)) devices.push_back(dev);
        if (int(devices.size()) < cards) throw std::runtime_error("insufficient Level Zero GPUs");
        std::set<std::string> seen;
        for (int i = 0; i < cards; ++i) {
            check_stop();
            const auto& d = devices[i];
            const auto pci = b70::dsv41_ep::ep_device_pci_bdf(d);
            const std::string arch = b70::device_arch_name(d);
            CHECK(!pci.empty() && seen.insert(pci).second);
            CHECK(arch == "BMG-G31" || arch == "BMG-G21");
            CHECK(d.has(sycl::aspect::ext_intel_free_memory));
            auto free = d.get_info<sycl::ext::intel::info::device::free_memory>();
            std::printf("DEVICE rank=%d bdf=%s arch=%s free_mib=%zu\n", i, pci.c_str(), arch.c_str(), size_t(free >> 20));
            CHECK(free >= 128u * 1024 * 1024);
            ranks.push_back(std::make_unique<Rank>(api, d));
            ranks.back()->init(api, i);
        }
        for (auto [s, d] : directed_edges(cards)) {
            check_stop();
            auto& a = *ranks[s];
            auto& b = *ranks[d];
            ze_bool_t can = 0;
            CHECK(a.ctx != b.ctx && a.dev != b.dev);
            check(api.zeDeviceCanAccessPeer(a.dev, b.dev, &can), "peer access");
            std::printf("IPC src=%d dst=%d can_access=%d\n", s, d, int(can));
            CHECK(can);
            void*& p = a.peer[d];
            check(api.zeMemOpenIpcHandle(a.ctx, a.dev, b.handle, 0, &p), "import destination");
            CHECK(p && p != a.src && p != a.dst && p != a.seed && p != a.work);
            for (int j = 0; j < d; ++j) CHECK(p != a.peer[j]);
        }
    }

    // One budget across all outstanding submissions, even on partial setup.
    bool drain() noexcept {
        auto end = deadline();
        bool ok = true;
        for (auto& r : ranks) {
            for (Stream* q : {&r->local, &r->ccs, &r->bcs}) ok &= q->drain(end);
            try { ok &= r->join(end); } catch (...) { ok = false; }
        }
        return ok;
    }

    ~Probe() {
        if (!drain()) {
            std::fprintf(stderr, "FAIL drain deadline or device error, cannot free in-flight IPC memory\n");
            std::_Exit(2);
        }
        bool ok = true;
        auto release = [&](ze_result_t rc, const char* op) {
            if (rc != ZE_RESULT_SUCCESS) {
                std::fprintf(stderr, "FAIL teardown %s rc=%u\n", op, unsigned(rc));
                ok = false;
            }
        };
        for (auto& r : ranks) {
            for (Stream* q : {&r->local, &r->ccs, &r->bcs}) {
                if (q->list) release(api.zeCommandListDestroy(q->list), "list");
                if (q->queue) release(api.zeCommandQueueDestroy(q->queue), "queue");
            }
            for (Stream* q : {&r->local, &r->ccs, &r->bcs})
                if (q->done) release(api.zeEventDestroy(q->done), "event");
            if (r->pool) release(api.zeEventPoolDestroy(r->pool), "pool");
            for (void* p : r->peer) if (p) release(api.zeMemCloseIpcHandle(r->ctx, p), "import");
        }
        // As in dsv41_ep.hpp, keep exports alive through every import close.
        // NEO releases the dma-buf FD at free. No new exports in this process.
        for (auto& r : ranks)
            for (void* p : {r->seed, r->src, r->dst, r->work})
                if (p) release(api.zeMemFree(r->ctx, p), "allocation");
        if (!ok) std::_Exit(3);
    }

    void clear(Edge e, Layout l) {
        check_stop();
        auto& b = *ranks[e.dst];
        CHECK(l.dst_bytes() <= capacity);
        b.local.begin();
        check(api.zeCommandListAppendMemoryFill(b.local.list, b.dst, &poison, 1, l.dst_bytes(),
                                                 nullptr, 0, nullptr), "destination guard fill");
        b.local.close();
        b.local.execute();
        b.local.finish(deadline());
    }

    Stream& prepare(Edge e, Layout l, bool copy_engine, bool timed) {
        auto& a = *ranks[e.src];
        CHECK(l.src_bytes() <= capacity);
        a.nonce_step = ++step;
        nonce(a.input.data(), l.src_bytes(), e, a.nonce_step);
        a.local_copy(a.seed, a.input.data(), l.src_bytes());
        // The producer is a device-side copy on the compute group. For
        // validation the BCS dependency is live. Exclude production from ABBA.
        a.local.begin();
        // Produce the final payload byte with a compute-queue fill. Leave
        // the suffix guard intact and join both commands before signaling.
        const size_t tail = l.src_bytes() - l.guard - 1;
        if (tail) a.local.copy(a.src, a.seed, tail);
        if (l.guard) a.local.copy(static_cast<uint8_t*>(a.src) + tail + 1,
                                  static_cast<uint8_t*>(a.seed) + tail + 1, l.guard);
        check(api.zeCommandListAppendMemoryFill(a.local.list, static_cast<uint8_t*>(a.src) + tail,
                                                 a.input.data() + tail, 1, 1, nullptr, 0, nullptr), "producer fill");
        a.local.close();
        auto& q = copy_engine ? a.bcs : a.ccs;
        q.begin(a.local.done);
        for (size_t row = 0; row < l.rows; ++row)
            q.copy(static_cast<uint8_t*>(a.peer[e.dst]) + l.dst_offset + row * l.dst_pitch,
                   static_cast<uint8_t*>(a.src) + l.src_offset + row * l.src_pitch, l.width);
        q.close();
        a.local.execute();
        if (timed) a.local.finish(deadline());
        return q;
    }

    // Host synchronization bridges independent contexts. Only the owner
    // reads back the result, after the source's peer write has completed.
    void verify(Edge e, Layout l) {
        auto& b = *ranks[e.dst];
        b.local_copy(b.output.data(), b.dst, l.dst_bytes());
        if (!exact(ranks[e.src]->input.data(), b.output.data(), l))
            throw std::runtime_error("nonce/guard mismatch " + std::to_string(e.src) + "->" +
                                     std::to_string(e.dst) + " step=" + std::to_string(ranks[e.src]->nonce_step));
    }

    void validate(Edge e, Layout l, bool inject) {
        clear(e, l);
        auto& q = prepare(e, l, true, false);
        struct Injected {};
        try {
            q.execute();
            if (inject) throw Injected{};
        } catch (Injected&) {
            CHECK(drain());
            std::puts("INJECT after_submit=PASS drain=PASS");
        }
        const auto end = deadline();
        q.finish(end);
        ranks[e.src]->local.finish(end);
        verify(e, l);
        std::printf("EXACT src=%d dst=%d nonce=%u width=%zu rows=%zu memcmp=0\n",
                    e.src, e.dst, step, l.width, l.rows);
    }

    double latency(Edge e, Layout l, bool copy_engine) {
        clear(e, l);
        auto& q = prepare(e, l, copy_engine, true);
        const auto start = Clock::now();
        q.execute();
        q.finish(deadline());
        const auto elapsed = Clock::now() - start;
        verify(e, l);
        return std::chrono::duration<double, std::micro>(elapsed).count();
    }

    // All ranks run the same arithmetic and push one disjoint ring edge.
    // The only schedule difference is the placement of the compute join.
    double overlap(Layout l, bool concurrent) {
        const int n = int(ranks.size());
        auto edge = [n](int i) { return Edge{i, (i + 1) % n}; };
        for (int i = 0; i < n; ++i) clear(edge(i), l);
        for (int i = 0; i < n; ++i) prepare(edge(i), l, true, true);
        const auto end = deadline();
        auto join = [&] { for (auto& r : ranks) CHECK(r->join(end)); };
        const auto start = Clock::now();
        for (auto& r : ranks) r->launch(step);
        if (!concurrent) join();
        for (auto& r : ranks) r->bcs.execute();
        if (concurrent) join();
        for (auto& r : ranks) r->bcs.finish(end);
        const auto elapsed = Clock::now() - start;
        for (int i = 0; i < n; ++i) {
            verify(edge(i), l);
            ranks[i]->check_work(step);
        }
        return std::chrono::duration<double, std::micro>(elapsed).count();
    }
};

template<class F> std::pair<double, double> abba(F sample) {
    constexpr int rounds = 3;
    std::array<double, 2 * rounds> us[2]{};
    int count[2]{};
    for (int i = 0; i < rounds; ++i)
        for (bool b : {false, true, true, false}) us[b][count[b]++] = sample(b);
    auto median = [](auto& values) {
        std::sort(values.begin(), values.end());
        CHECK(values.front() > 0);
        return (values[rounds - 1] + values[rounds]) / 2;
    };
    return {median(us[0]), median(us[1])};
}

void run(int cards, bool bench) {
    Probe p;
    p.setup(cards);
    const auto edges = directed_edges(cards);
    for (auto e : edges)
        for (auto l : layouts) p.validate(e, l, p.step == 0);
    std::printf("MATRIX cards=%d edges=%zu layouts=3 staged=0\n", cards, edges.size());
    if (!bench) return;
    for (auto bytes : sizes) {
        auto l = Layout::contiguous(bytes);
        for (auto e : edges) {
            auto [a, b] = abba([&](bool use_bcs) { return p.latency(e, l, use_bcs); });
            std::printf("ABBA cards=%d src=%d dst=%d bytes=%zu compute_us=%.3f bcs_us=%.3f "
                        "compute_GBps=%.5f bcs_GBps=%.5f\n",
                        cards, e.src, e.dst, bytes, a, b, bytes / (1000 * a), bytes / (1000 * b));
        }
    }
    // Load and check the arithmetic kernel on every context outside ABBA.
    for (auto& r : p.ranks) {
        check_stop();
        r->launch(0);
        CHECK(r->join(deadline()));
        r->check_work(0);
    }
    for (auto bytes : sizes) {
        auto [a, b] = abba([&](bool concurrent) { return p.overlap(Layout::contiguous(bytes), concurrent); });
        std::printf("OVERLAP cards=%d ring_bytes_per_rank=%zu serial_us=%.3f concurrent_us=%.3f speedup=%.5f\n",
                    cards, bytes, a, b, a / b);
    }
}
#else
#error "Wave-21E GPU/syntax checks require Level Zero and SYCL interop headers"
#endif
}  // namespace

#ifdef B70_SHARED_HOST_ONLY
int main() try {
    cpu_tests();
#else
int main(int argc, char** argv) try {
    std::signal(SIGTERM, request_stop);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CHECK(argc == 3);
    const std::string mode = argv[1], count = argv[2];
    CHECK((mode == "--validate" || mode == "--bench") && (count == "2" || count == "6"));
    run(std::stoi(count), mode == "--bench");
    std::puts("GPU failures=0");
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
