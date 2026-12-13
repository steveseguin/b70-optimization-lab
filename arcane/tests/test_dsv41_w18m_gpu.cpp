// Wave-18M (Z115). Build with -DB70_SHARED_HOST_ONLY for the mock gate,
// or with SYCL, -fp-model=precise -ffp-contract=off and ONEAPI_DEVICE_SELECTOR=level_zero:5.
// Six queues share one GPU context. Cross-card PCIe bandwidth requires a separate hardware run.
#include "../include/runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_ep;
using b70::PageAlignedBuffer;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Failure {
    char op;
    int rank;
};

struct MockQueue {
    int rank;
    std::string& trace;
    Failure fail;
    int drain_fail;
    void record(char op) {
        trace += op;
        trace += char('0' + rank);
        if ((op == fail.op && rank == fail.rank) || (op == 'D' && rank == drain_fail))
            throw Failure{op, rank};
    }
    void wait_and_throw() { record('W'); }
    void wait() { record('D'); }
};

void test_mock(int requested, Failure fail, int drain_fail = -1) {
    std::string trace;
    std::vector<MockQueue> queues;
    for (int r = 0; r < kEpRanks; ++r) queues.push_back({r, trace, fail, drain_fail});
    bool committed = false;
    try {
        hc_batched_rank_copies(kEpRanks, requested,
            [&](int r) { queues[r].record('V'); },
            [&](int r) -> MockQueue& { queues[r].record('Q'); return queues[r]; },
            [&](int r) { queues[r].record('S'); });
        committed = true;
    } catch (Failure e) {
        check(e.op == fail.op && e.rank == fail.rank, "lost original exception");
    }
    check(committed == (fail.op == '-'), "wrong commit state");

    // Check the entire sequence, including get_q, so an early access or excess drain fails.
    std::string expected;
    auto add = [&](char op, int r) { expected += op; expected += char('0' + r); };
    for (int r = 0; r < kEpRanks; ++r) {
        add('V', r);
        if (fail.op == 'V' && r == fail.rank) break;
    }
    if (fail.op != 'V') {
        const int width = std::clamp(requested, 1, kEpRanks);
        const int start = committed ? kEpRanks : fail.rank / width * width;
        const int end = committed ? kEpRanks : std::min(start + width, kEpRanks);
        const int submitted = fail.op == 'S' ? fail.rank + 1 : end;
        const int waited = fail.op == 'S' ? start : fail.op == 'W' ? fail.rank + 1 : end;
        for (int b = 0; b < submitted; b += width) {
            for (int r = b; r < std::min(b + width, submitted); ++r) add('S', r);
            for (int r = b; r < std::min(b + width, waited); ++r) { add('Q', r); add('W', r); }
        }
        for (int r = start; r < submitted; ++r) { add('Q', r); add('D', r); }
    }
    if (trace != expected) throw std::runtime_error("queue trace " + trace + " expected " + expected);
}

void test_host() {
    for (int width : {0, 1, 2, 4, 6, 7}) {
        test_mock(width, {'-', -1});
        for (int r = 0; r < kEpRanks; ++r) {
            test_mock(width, {'V', r});
            test_mock(width, {'S', r});
            test_mock(width, {'W', r});
            test_mock(width, {'S', r}, 0);
            test_mock(width, {'W', r}, 1);
        }
    }
    std::puts("HC validation, submit, wait and drain traces PASS");
}

#ifndef B70_SHARED_HOST_ONLY
using Queues = std::array<sycl::queue*, kEpRanks>;
constexpr int max_m = 256;
constexpr size_t max_n = size_t(max_m) * kEmbd;

template<class T>
struct DeviceBuffer {
    sycl::queue& q;
    T* p;
    DeviceBuffer(sycl::queue& queue, size_t count) : q(queue), p(sycl::malloc_device<T>(count, q)) {
        if (!p) throw std::bad_alloc();
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { sycl::free(p, q); }
};

void copy_waited(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    try {
        q.memcpy(dst, src, bytes);
        q.wait_and_throw();
    } catch (...) {
        try { q.wait(); } catch (...) {}
        throw;
    }
}

void test_batch_gpu(const Queues& qs) {
    constexpr size_t n = 16384;
    PageAlignedBuffer<uint8_t> in, out;
    in.resize(n * kEpRanks);
    out.resize(n * kEpRanks);
    DeviceBuffer<uint8_t> dev(*qs[0], n * kEpRanks);
    for (int width : {1, 2, 6}) {
        std::array<RankCopyTiming, kEpRanks> times{};
        for (size_t i = 0; i < in.count; ++i) in[i] = uint8_t(i + i / n + width);
        for (bool upload : {true, false}) {
            hc_batched_rank_copies(kEpRanks, width, [&](int r) { check(qs[r]->is_in_order(), "queue order"); },
                [&](int r) -> sycl::queue& { return *qs[r]; },
                [&](int r) {
                    const size_t off = size_t(r) * n;
                    if (upload) qs[r]->memcpy(dev.p + off, in.data() + off, n);
                    else qs[r]->memcpy(out.data() + off, dev.p + off, n);
                }, times.data());
            for (int r = 0; r < kEpRanks; ++r) {
                const auto& t = times[r];
                check(t.enq_ms >= 0 && t.wait_ms >= 0, "HC timing");
                if (r % width == 0) check(t.batch_ms >= t.enq_ms + t.wait_ms, "HC batch timing");
            }
        }
        check(!std::memcmp(in.data(), out.data(), in.count), "HC GPU round trip");
    }
    std::puts("HC pageable round trips (1/2/6 queues per batch) PASS");
}

// Force the scalar kernel with an odd width and reverse the hit order in device memory.
void test_slot_map(sycl::queue& q) {
    constexpr int M = 17, D = 13, slots = kTopK * M, n = M * D;
    PageAlignedBuffer<uint16_t> map;
    PageAlignedBuffer<float> rows, expected, got;
    map.resize(slots);
    rows.resize(slots * D);
    expected.resize(n);
    got.resize(n);
    DeviceBuffer<float> src(q, slots * D), dst(q, n);
    DeviceBuffer<uint16_t> dmap(q, slots);
    for (int s = 0; s < slots; ++s) {
        map[s] = uint16_t((slots - 1 - s) << 3);
        for (int d = 0; d < D; ++d) rows[s * D + d] = float(s - d) / 19.0f;
        rows[s * D] = -0.0f;  // final +0.0f must clear the sign
        constexpr float cancellation[kTopK] = {0x1p25f, 1.0f, -0x1p25f, 0.5f, 0.0f, 0.0f};
        rows[s * D + 1] = cancellation[s % kTopK];
    }
    combine_ep6_slots_cpu(rows.data(), nullptr, expected.data(), M, D);
    for (int s = 0; s < slots / 2; ++s)
        for (int d = 0; d < D; ++d) std::swap(rows[s * D + d], rows[(slots - 1 - s) * D + d]);
    copy_waited(q, src.p, rows.data(), rows.count * sizeof(float));
    copy_waited(q, dmap.p, map.data(), slots * sizeof(uint16_t));
    auto launch = [&](const uint16_t* dm, const float* sh, int cap) {
        launch_direct_combine_ptr<kTopK>(q, src.p, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         sh, dst.p, dm, map.data(), M, D, cap);
        q.wait_and_throw();
    };
    launch(dmap.p, nullptr, M);
    copy_waited(q, got.data(), dst.p, n * sizeof(float));
    check(!std::memcmp(got.data(), expected.data(), n * sizeof(float)), "scalar combine");
    auto reject = [&](const uint16_t* dm, const float* sh, int cap) {
        try { launch(dm, sh, cap); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted invalid pointer combine");
    };
    reject(dmap.p, nullptr, M - 1);
    reject(nullptr, nullptr, M);
    reject(dmap.p, dst.p, M);
    reject(reinterpret_cast<uint16_t*>(dst.p), nullptr, M);
    reject(reinterpret_cast<uint16_t*>(src.p), nullptr, M);
    map[slots - 1] = 1; // missing active pointer
    reject(dmap.p, nullptr, M);
    map[slots - 1] = 6; // invalid rank
    reject(dmap.p, nullptr, M);
    map[slots - 1] = uint16_t(slots << 3); // invalid hit
    reject(dmap.p, nullptr, M);
    std::puts("Pointer slot map scalar combine and validation PASS");
}

struct ExchangeTest {
    PageAlignedBuffer<float> x, sh, expected, slots, got;
    PageAlignedBuffer<EpRankHit> meta;
    DeviceBuffer<float> dx, dsh, dout;
    DeviceBuffer<EpRankHit> dmeta;
    Ep6BlockPlacement place{};
    explicit ExchangeTest(sycl::queue& q)
        : dx(q, max_n), dsh(q, max_n), dout(q, max_n), dmeta(q, kEpRanks * max_m * kTopK) {
        x.resize(max_n);
        sh.resize(max_n);
        expected.resize(max_n);
        slots.resize(max_n * kTopK);
        got.resize(max_n * kTopK);
        meta.resize(max_m * kTopK);
        auto table = make_identity_placement().global_of;
        for (auto& rank : table)
            for (auto& e : rank) e = uint16_t((e * 17 + 37) % kTotalExperts);
        check(validate_block_placement(table, place) && !place.is_identity, "placement");
    }

    template<int K>
    void run(Dsv41Ep6Comm& comm, int M, int owner, bool sparse, bool shared) {
        const size_t n = size_t(M) * kEmbd, bytes = n * sizeof(float);
        std::array<int32_t, max_m * K> ids{};
        std::array<float, max_m * K> weights{};
        for (size_t i = 0; i < n; ++i) {
            x[i] = float(int((i * 151 + M + 47 * owner) % 2039) - 1019) / 701.0f;
            sh[i] = float(int((i * 61 + M) % 997) - 498) / 911.0f;
        }
        for (int s = 0; s < M * K; ++s) {
            const int rank = sparse ? (owner + 1 + (s % 2) * 2) % kEpRanks : (s + owner) % kEpRanks;
            const int local = (s * 19 + M) % (K == kTopK ? kExpertsPerRank : kDsparkRankExperts[rank]);
            if constexpr (K == kTopK) ids[s] = place.global_of[rank][local];
            else {
                ids[s] = local;
                for (int r = 0; r < rank; ++r) ids[s] += kDsparkRankExperts[r];
            }
            weights[s] = float(1 + (s * 29 + M) % 89) / 83.0f;
            const float bias = float(rank * 16 - local) / 32.0f;
            for (int d = 0; d < kEmbd; ++d)
                slots[s * kEmbd + d] = (x[(s / K) * kEmbd + d] + bias) * weights[s];
        }
        if constexpr (K == kTopK) combine_ep6_slots_cpu(slots.data(), shared ? sh.data() : nullptr, expected.data(), M);
        else combine_dspark_ep6_slots_cpu(slots.data(), shared ? sh.data() : nullptr, expected.data(), M);

        auto& qo = comm.queue(owner);
        copy_waited(qo, dx.p, x.data(), bytes);
        if (shared) copy_waited(qo, dsh.p, sh.data(), bytes);
        qo.memset(dout.p, 0xff, bytes);
        int ready = 0;
        auto on_ready = [&] { ++ready; };
        auto run_local = [&](int r, const EpRankHit* hits, int count, const float* xr, float* out) {
            check(ready == 1 && count > 0, "local callback order or empty rank");
            auto& q = comm.queue(r);
            auto* entries = dmeta.p + r * max_m * kTopK;
            std::copy_n(hits, count, meta.data());
            copy_waited(q, entries, meta.data(), size_t(count) * sizeof(EpRankHit));
            q.parallel_for(sycl::range<1>(size_t(count) * kEmbd), [=](sycl::id<1> i) {
                const auto hit = entries[i[0] / kEmbd];
                const float bias = float(r * 16 - hit.local_expert) / 32.0f;
                out[i[0]] = (xr[hit.token_idx * kEmbd + i[0] % kEmbd] + bias) * hit.weight;
            });
        };
        auto* sh_ptr = shared ? dsh.p : nullptr;
        Ep6RoutePlan plan;
        if constexpr (K == kTopK)
            plan = comm.exchange_moe_ep6(owner, M, dx.p, ids.data(), weights.data(), run_local,
                                         sh_ptr, dout.p, on_ready, &place);
        else
            plan = comm.exchange_dspark_ep6(owner, M, dx.p, ids.data(), weights.data(), run_local,
                                            sh_ptr, dout.p, on_ready);
        check(ready == 1 && plan.total_hits() == size_t(M * K), "owner callback or hit count");
        if (sparse) check(plan.n_active_ranks() == 2 && plan.rank_hits[owner].empty(), "sparse placement");
        // Request the gather before waiting on the owner. This must fence the slot-map reader.
        const float* gathered = comm.last_gather_dev(owner);
        copy_waited(qo, got.data(), gathered, bytes * K);
        check(!std::memcmp(got.data(), slots.data(), bytes * K), "gather mismatch");
        copy_waited(qo, got.data(), dout.p, bytes);
        check(!std::memcmp(got.data(), expected.data(), bytes), "combine mismatch");
    }
};

void flag(const char* name, bool enabled) {
#ifdef _WIN32
    check(_putenv_s(name, enabled ? "1" : "0") == 0, name);
#else
    check(setenv(name, enabled ? "1" : "0", 1) == 0, name);
#endif
}

void test_gpu() {
    sycl::device dev(sycl::gpu_selector_v);
    std::printf("Device %s BDF %s\n", dev.get_info<sycl::info::device::name>().c_str(), ep_device_pci_bdf(dev).c_str());
    sycl::context ctx(dev);
    std::vector<sycl::queue> queues;
    queues.reserve(kEpRanks);
    Queues qs{};
    for (auto& q : qs) q = &queues.emplace_back(ctx, dev, sycl::property::queue::in_order{});
    test_batch_gpu(qs);
    test_slot_map(*qs[0]);
    ExchangeTest test(*qs[0]);
    flag("B70_DSV41_EP_OVERLAP", true);
    flag("B70_DSV41_EP_DIRECT_COMBINE", true);
    size_t allocation = 0;
    int cases = 0;
    for (bool parallel : {false, true})
        for (bool large : {false, true})
            for (bool async : {false, true}) {
                flag("B70_DSV41_EP_PARALLEL_PULL", parallel);
                flag("B70_DSV41_EP_LARGE_DIRECT_COMBINE", large);
                flag("B70_DSV41_EP_ASYNC_COMBINE", async);
                Dsv41Ep6Comm comm(qs, max_m, 1, 1, EpP2pMode::On, false);
                check(comm.same_device() && comm.p2p_edge_count() == 30 && comm.overlap_enabled() &&
                      comm.direct_combine_enabled() && comm.parallel_pull_enabled() == parallel &&
                      comm.large_direct_combine_enabled() == large && comm.async_combine_enabled() == async, "EP flags");
                if (!allocation) allocation = comm.total_exchange_bytes();
                check(allocation == comm.total_exchange_bytes() && allocation == comm.per_rank_bytes() * kEpRanks,
                      "EP VRAM changed");
                for (int M : {1, 6, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256})
                    for (bool shared : {false, true}) {
                        const bool sparse = shared != bool(M % 2);
                        const int owner = cases / 2 % kEpRanks;
                        try {
                            test.run<kTopK>(comm, M, owner, sparse, shared);
                            test.run<kDsparkTopK>(comm, M, owner, sparse, shared);
                        } catch (...) {
                            std::fprintf(stderr, "parallel=%d large=%d async=%d M=%d shared=%d sparse=%d\n",
                                         parallel, large, async, M, shared, sparse);
                            for (auto* q : qs) try { q->wait(); } catch (...) {}
                            throw;
                        }
                        cases += 2;
                    }
                std::printf("parallel=%d large=%d async=%d exact PASS\n", parallel, large, async);
            }
    std::printf("%d EP6 and DSpark exchanges, gathers and CPU sums bit-exact, %zu B EP allocation\n", cases, allocation);
}
#endif
} // namespace

int main() {
    try {
        test_host();
#ifndef B70_SHARED_HOST_ONLY
        test_gpu();
#else
        std::puts("SKIPPED SYCL tests (host-only build)");
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Wave-18M FAIL: %s\n", e.what());
        return 1;
    }
}
