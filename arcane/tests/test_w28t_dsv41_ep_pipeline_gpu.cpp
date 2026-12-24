// Wave-28T Card 4 gate for the DeepSeek-V4.1 EP6 host pipeline (router overlap, sorted dispatch, single-hop handoff).
// Six in-order queues, each in its own SYCL context on ONE card, joined by Level Zero IPC: the transport and queue
// code of the six-card run without its PCIe peers. Every bit check drains the queue before its D2H copy.
//   icpx -fsycl -std=c++20 -O2 -fp-model=precise -ffp-contract=off <arcane includes> <this file> -lze_loader
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out
#include "dsv41_ep.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
namespace ep = b70::dsv41_ep;
namespace hc = b70::dsv41_hc;
using Clock = std::chrono::steady_clock;
constexpr int R = ep::kEpRanks, K = ep::kTopK, E = ep::kEmbd, MaxM = 512;
constexpr size_t S = ep::kStreamFloats;

#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #x); } while (0)
double us(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Cards {
    std::vector<sycl::queue> q;
    std::array<sycl::queue*, R> p{};
    std::vector<std::pair<int, void*>> mem;
    Cards() {
        const sycl::device dev(sycl::gpu_selector_v);
        for (int r = 0; r < R; ++r)
            q.emplace_back(sycl::context(dev), dev, sycl::property::queue::in_order{});
        for (int r = 0; r < R; ++r) p[size_t(r)] = &q[size_t(r)];
    }
    ~Cards() {
        for (auto& x : q) x.wait();
        for (auto [r, m] : mem) sycl::free(m, q[size_t(r)]);
    }
    template <class T> T* dev(int r, size_t n) {
        T* m = sycl::aligned_alloc_device<T>(256, n, q[size_t(r)]);
        CHECK(m);
        mem.push_back({r, m});
        return m;
    }
    template <class T> T* host(int r, size_t n) {
        T* m = sycl::malloc_host<T>(n, q[size_t(r)]);
        CHECK(m);
        mem.push_back({r, m});
        return m;
    }
    void random(int r, float* d, size_t n, uint32_t seed) {
        q[size_t(r)].parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            uint32_t x = uint32_t(i[0]) * 2654435761u ^ seed;
            x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
            d[i[0]] = (float(x & 0xFFFFFFu) - 8388608.f) * 0x1p-22f;
        });
    }
    std::vector<uint32_t> bits(int r, const void* d, size_t words) {
        std::vector<uint32_t> v(words);
        q[size_t(r)].wait_and_throw();
        q[size_t(r)].memcpy(v.data(), d, words * 4);
        q[size_t(r)].wait_and_throw();
        return v;
    }
};

uint32_t word(uint32_t i, uint32_t it) { return (i * 2654435761u) ^ (it * 0x9E3779B1u + 0x28u); }

// A: exact fresh words from ev.wait_and_throw() while the FP16 pack (and, in one arm, much longer work) is queued.
void router_overlap(Cards& c, ep::Dsv41Ep6Comm& comm) {
    for (int M : {1, 16, 32, 256, 512}) {
        const size_t slots = size_t(M) * K, words = slots * 2;
        auto& q = c.q[2];
        auto* packet = c.dev<uint32_t>(2, words);
        auto* pinned = c.host<std::byte>(2, words * 4);
        float* cur = c.dev<float>(2, size_t(M) * E);
        c.random(2, cur, size_t(M) * E, 7u);
        std::vector<int32_t> ids(slots);
        std::vector<float> w(slots);
        std::array<std::vector<double>, 2> t;
        uint32_t it = 0;
        size_t stale = 0;
        int before = 0;
        const int iters = 1000;
        for (int i = 0; i < iters; ++i)
            for (int arm : {0, 1, 1, 0}) {
                ++it;
                const uint32_t tag = it;
                q.parallel_for(sycl::range<1>(words), [=](sycl::id<1> j) { packet[j[0]] = word(uint32_t(j[0]), tag); });
                const auto t0 = Clock::now();
                const auto* src = reinterpret_cast<const std::byte*>(packet);
                if (arm) {
                    auto ev = ep::enqueue_ep6_router_packet_pinned(q, src, pinned, slots);
                    CHECK(comm.try_enqueue_preexport_x_half(2, cur, M));
                    sycl::event last;
                    const bool heavy = i % 8 == 0;
                    if (heavy)
                        for (int k = 0; k < 20; ++k)
                            last = q.parallel_for(sycl::range<1>(size_t(M) * E), [=](sycl::id<1> j) { cur[j[0]] = cur[j[0]] + 0.f; });
                    ep::finish_ep6_router_packet_pinned(ev, pinned, ids.data(), w.data(), slots);
                    if (!heavy) t[1].push_back(us(t0));
                    else if (last.get_info<sycl::info::event::command_execution_status>() !=
                             sycl::info::event_command_status::complete) ++before;
                } else {
                    CHECK(comm.try_enqueue_preexport_x_half(2, cur, M));
                    ep::read_ep6_router_packet_pinned(q, src, pinned, ids.data(), w.data(), slots);
                    t[0].push_back(us(t0));
                }
                for (size_t j = 0; j < slots; ++j) {
                    uint32_t fw;
                    std::memcpy(&fw, &w[j], 4);
                    stale += uint32_t(ids[j]) != word(uint32_t(j), tag);
                    stale += fw != word(uint32_t(slots + j), tag);
                }
            }
        q.wait_and_throw();
        CHECK(stale == 0);
        std::printf("A M=%-3d reads=%u stale=0 | words ready: pack first %.2f us, store first %.2f us (median) | "
                    "returned before the queued successor finished %d/%d\n",
                    M, it, median(t[0]), median(t[1]), before, 2 * (iters + 7) / 8);
        std::fflush(stdout);
    }
}

// B: skewed routes, sorted vs ascending submission, bit-equal combine; the callback records the order.
void sorted_dispatch(Cards& c, ep::Dsv41Ep6Comm& off, ep::Dsv41Ep6Comm& on) {
    std::mt19937 rng(28);
    size_t compared = 0;
    int moved = 0;
    for (int M : {6, 32, 200})
        for (int owner = 0; owner < R; ++owner) {
            const size_t n = size_t(M) * K;
            std::vector<int32_t> ids(n);
            std::vector<float> w(n);
            for (size_t j = 0; j < n; ++j) {
                const int rank = rng() % 2 ? (owner + 5) % R : int(rng() % 6);
                ids[j] = rank * 64 + int(j % 64);
                w[j] = float(rng() % 900 + 50) / 1024.f;
            }
            float* x = c.dev<float>(owner, size_t(M) * E);
            float* sh = c.dev<float>(owner, size_t(M) * E);
            float* out = c.dev<float>(owner, size_t(M) * E);
            c.random(owner, x, size_t(M) * E, uint32_t(owner + 1));
            c.random(owner, sh, size_t(M) * E, uint32_t(owner + 100));
            std::vector<uint32_t> ref;
            std::vector<int> plain;
            for (auto* comm : {&off, &on, &on, &off}) {
                std::vector<int> seen;
                std::array<size_t, R> load{};
                std::vector<std::vector<int32_t>> keep;
                CHECK(comm->try_enqueue_preexport_x_half(owner, x, M));
                comm->exchange_moe_ep6_prepared(
                    owner, M, x, ids.data(), w.data(),
                    [&](int r, const ep::EpRankHit* h, int nh, const float*, float* o, const sycl::half* xh) {
                        seen.push_back(r);
                        load[size_t(r)] = size_t(nh);
                        auto& q = c.q[size_t(r)];
                        struct Hit { int32_t tok; float w; };
                        auto* hd = c.host<Hit>(r, size_t(nh));
                        for (int j = 0; j < nh; ++j) hd[j] = {h[j].token_idx, h[j].weight};
                        q.parallel_for(sycl::range<1>(size_t(nh) * E), [=](sycl::id<1> i) {
                            const size_t j = i[0] / E;
                            o[i[0]] = float(xh[size_t(hd[j].tok) * E + i[0] % E]) * hd[j].w;
                        });
                    },
                    sh, out, [] {}, [](int, const ep::EpRankHit*, int) {}, nullptr, true, false);
                comm->wait_pending_combines();
                const auto got = c.bits(owner, out, size_t(M) * E);
                if (ref.empty()) ref = got, plain = seen;
                CHECK(got == ref);
                compared += got.size();
                std::vector<int> peers;
                for (int r : seen) if (r != owner) peers.push_back(r);
                if (comm == &on) {
                    for (size_t i = 1; i < peers.size(); ++i)
                        CHECK(load[size_t(peers[i - 1])] > load[size_t(peers[i])] ||
                              (load[size_t(peers[i - 1])] == load[size_t(peers[i])] && peers[i - 1] < peers[i]));
                    moved += seen != plain;
                } else {
                    CHECK(std::is_sorted(peers.begin(), peers.end()) && seen == plain);
                }
            }
        }
    CHECK(moved > 0);
    std::printf("B sorted vs ascending: %zu floats bit-equal, order changed in %d/36 exchanges\n", compared, moved);
}

// C: post-combine -> handoff -> first kernels on the new owner. Arm 0 is the prior path (rank buffer, two copies).
void handoff(Cards& c, ep::Dsv41Ep6Comm& off, ep::Dsv41Ep6Comm& on) {
    std::array<float*, R> st{}, pre{}, f{}, post{}, comb{}, next{};
    for (int r = 0; r < R; ++r) {
        st[size_t(r)] = c.dev<float>(r, MaxM * S);
        next[size_t(r)] = c.dev<float>(r, MaxM * S);
        pre[size_t(r)] = c.dev<float>(r, MaxM * 4);
        f[size_t(r)] = c.dev<float>(r, size_t(MaxM) * E);
        post[size_t(r)] = c.dev<float>(r, MaxM * 4);
        comb[size_t(r)] = c.dev<float>(r, MaxM * 16);
        c.random(r, f[size_t(r)], size_t(MaxM) * E, uint32_t(r + 11));
        c.random(r, post[size_t(r)], MaxM * 4, uint32_t(r + 22));
        c.random(r, comb[size_t(r)], MaxM * 16, uint32_t(r + 33));
        c.q[size_t(r)].wait_and_throw();
    }
    for (int M : {1, 6, 17, 32, 160, 512}) {
        std::array<std::vector<double>, 3> t;
        size_t compared = 0;
        const int iters = 100;
        for (int i = 0; i < iters; ++i) {
            const int s = i % R, d = (i * 5 + 1 + i / R) % R == s ? (s + 1) % R : (i * 5 + 1 + i / R) % R;
            std::vector<uint32_t> ref;
            for (int arm : {0, 1, 2}) {
                auto& comm = arm ? on : off;
                auto &qs = c.q[size_t(s)], &qd = c.q[size_t(d)];
                c.random(s, st[size_t(s)], size_t(M) * S, uint32_t(i + 1000));
                c.random(s, pre[size_t(s)], size_t(M) * 4, uint32_t(i + 5000));
                qs.wait_and_throw();
                const auto t0 = Clock::now();
                float* direct = comm.direct_handoff_streams(s, d, M);
                CHECK((direct != nullptr) == (arm != 0));
                float* src = direct ? direct : st[size_t(s)];
                hc::launch_dsv41_hc_post_combine(qs, f[size_t(s)], st[size_t(s)], post[size_t(s)], comb[size_t(s)], src,
                                                 uint32_t(M));
                comm.handoff_owner_state(s, d, src, pre[size_t(s)], st[size_t(d)], pre[size_t(d)], M, arm != 2);
                for (int k = 0; k < 8; ++k)  // the new owner's first launches, queued behind the copies in arm 2
                    hc::launch_dsv41_hc_post_combine(qd, f[size_t(d)], st[size_t(d)], post[size_t(d)], comb[size_t(d)],
                                                     next[size_t(d)], uint32_t(M));
                qd.wait_and_throw();
                t[size_t(arm)].push_back(us(t0));
                auto got = c.bits(d, st[size_t(d)], size_t(M) * S);
                for (auto [ptr, n] : {std::pair{pre[size_t(d)], size_t(M) * 4}, {next[size_t(d)], size_t(M) * S}}) {
                    const auto more = c.bits(d, ptr, n);
                    got.insert(got.end(), more.begin(), more.end());
                }
                if (ref.empty()) ref = std::move(got);
                else { CHECK(got == ref); compared += got.size(); }
            }
        }
        std::printf("C M=%-3d %d handoffs/arm, %zu words bit-equal | two-hop %.1f us, single-hop %.1f us, "
                    "single-hop deferred %.1f us (median, incl. post-combine + 8 launches)\n",
                    M, iters, compared, median(t[0]), median(t[1]), median(t[2]));
        std::fflush(stdout);
    }
    // Back-to-back deferred ring without host waits: each phase slot is reused while earlier readers may be pending.
    constexpr int M = 32;
    std::vector<uint32_t> ref;
    for (int arm : {0, 1}) {
        auto& comm = arm ? on : off;
        c.random(0, st[0], M * S, 99u);
        c.random(0, pre[0], M * 4, 98u);
        for (int i = 0; i < 240; ++i) {
            const int s = i % 2, d = 1 - s;  // the same two slots over and over
            float* direct = comm.direct_handoff_streams(s, d, M);
            float* src = direct ? direct : st[size_t(s)];
            // zero comb and a changing f: values stay bounded and every hop changes every element
            c.random(s, f[size_t(s)], size_t(M) * E, uint32_t(i + 7));
            hc::launch_dsv41_hc_post_combine(c.q[size_t(s)], f[size_t(s)], st[size_t(s)], post[size_t(s)],
                                             comb[size_t(s)], src, M);
            comm.handoff_owner_state(s, d, src, pre[size_t(s)], st[size_t(d)], pre[size_t(d)], M, false);
            float* sd = st[size_t(d)];
            c.q[size_t(d)].parallel_for(sycl::range<1>(M * S), [=](sycl::id<1> j) {
                sd[j[0]] = sycl::clamp(sd[j[0]], -4.f, 4.f);
            });
        }
        const auto got = c.bits(0, st[0], M * S);
        if (!arm) ref = got;
        else CHECK(got == ref);
    }
    // NEO 26.44: a later block may upload pageable host rows while the deferred peer copies are still queued.
    std::vector<uint32_t> host(32 * 1024);
    auto* up = c.dev<uint32_t>(1, host.size());
    for (uint32_t i = 0; i < 300; ++i) {
        float* slot = on.direct_handoff_streams(0, 1, M);
        CHECK(slot);
        c.random(0, slot, M * S, i);
        const auto sent = i % 25 == 0 ? c.bits(0, slot, M * S) : std::vector<uint32_t>{};
        on.handoff_owner_state(0, 1, slot, pre[0], st[1], pre[1], M, false);
        for (size_t j = 0; j < host.size(); ++j) host[j] = word(uint32_t(j), i);
        c.q[1].memcpy(up, host.data(), host.size() * 4);
        c.q[1].wait_and_throw();
        if (sent.empty()) continue;
        CHECK(c.bits(1, up, host.size()) == host && c.bits(1, st[1], M * S) == sent);
    }
    std::puts("C 300 pageable uploads behind deferred copies: no hang, bit-equal");
    // A stale or foreign pointer still copies correctly: take the slot, flip the phase with another handoff, use it.
    float* direct = on.direct_handoff_streams(0, 1, M);
    CHECK(direct);
    hc::launch_dsv41_hc_post_combine(c.q[0], f[0], st[0], post[0], comb[0], direct, M);
    const auto want = c.bits(0, direct, M * S);
    on.handoff_owner_state(2, 3, st[2], pre[2], st[3], pre[3], M);
    on.handoff_owner_state(0, 1, direct, pre[0], st[1], pre[1], M, false);
    CHECK(c.bits(1, st[1], M * S) == want);
    CHECK(!on.direct_handoff_streams(1, 1, M) && !on.direct_handoff_streams(-1, 1, M) &&
          !on.direct_handoff_streams(1, 6, M) && !on.direct_handoff_streams(1, 2, 0) &&
          !on.direct_handoff_streams(1, 2, MaxM + 1) && !off.direct_handoff_streams(0, 1, M));
    std::puts("C ring of 240 deferred handoffs, phase mismatch and rejected arguments: bit-equal");
}
}  // namespace

int main() {
    try {
        const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
        if (!sel || std::strcmp(sel, "level_zero:4")) throw std::runtime_error("needs ONEAPI_DEVICE_SELECTOR=level_zero:4");
        Cards c;
        std::printf("%s pci=%s\n", c.q[0].get_device().get_info<sycl::info::device::name>().c_str(),
                    c.q[0].get_device().get_info<sycl::ext::intel::info::device::pci_address>().c_str());
        setenv("B70_DSV41_EP_SORT_DISPATCH", "0", 1);
        setenv("B70_DSV41_SINGLE_HOP_HANDOFF", "0", 1);
        ep::Dsv41Ep6Comm off(c.p, MaxM, 0, 1, ep::EpP2pMode::On, false);
        unsetenv("B70_DSV41_EP_SORT_DISPATCH");
        unsetenv("B70_DSV41_SINGLE_HOP_HANDOFF");
        ep::Dsv41Ep6Comm on(c.p, MaxM, 0, 1, ep::EpP2pMode::On, false);
        std::printf("p2p edges %d/30\n", on.p2p_edge_count());
        CHECK(on.p2p_edge_count() == 30 && off.p2p_edge_count() == 30);
        router_overlap(c, on);
        sorted_dispatch(c, off, on);
        handoff(c, off, on);
        std::puts("w28t gpu PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
