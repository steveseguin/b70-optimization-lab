// Wave-29H, Card 4 (level_zero:4), six in-order queues on one card. The pinned slot map and a pinned double-buffered hit
// upload, with shared-expert work already queued behind the pre-export, against the pageable path: outputs bit for bit.
// Same-device queues keep the rank workers off, so this does not cover the parallel dispatch (test_w29h_ep_cpu.cpp does).
// icpx -fsycl -std=c++20 -O2 -fp-model=precise -ffp-contract=off -Iarcane/include -Iarcane/include/runtime ...
#include "dsv41_ep.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ep = b70::dsv41_ep;
constexpr int M = 512, D = ep::kEmbd, K = ep::kTopK, kLayers = 24;
struct Free {
    sycl::queue* q = nullptr;
    void operator()(uint8_t* p) const noexcept { try { q->wait(); sycl::free(p, *q); } catch (...) {} }
};
using Stage = ep::detail::PinnedDoubleStage<sycl::event, Free>;

int main() try {
    sycl::device dev{sycl::gpu_selector_v};
    sycl::context ctx{dev};
    std::vector<sycl::queue> qs;
    for (int r = 0; r < 6; ++r) qs.emplace_back(ctx, dev, sycl::property::queue::in_order{});
    std::array<sycl::queue*, 6> qp{};
    std::array<ep::EpRankHit*, 6> meta{};
    std::array<Stage, 6> stage;
    std::array<std::vector<ep::EpRankHit>, 6> pageable;
    for (size_t r = 0; r < 6; ++r) {
        qp[r] = &qs[r];
        meta[r] = sycl::malloc_device<ep::EpRankHit>(M * K, qs[r]);
        const size_t n = M * K * sizeof(ep::EpRankHit);
        if (!stage[r].allocate(n, Free{&qs[r]}, [&](size_t b) { return sycl::aligned_alloc_host<uint8_t>(64, b, qs[r]); }))
            throw std::runtime_error("pinned stage");
        pageable[r].resize(M * K);
    }
    auto& q0 = qs[0];
    auto* x = sycl::malloc_device<float>(size_t(M) * D, q0);
    auto* sh = sycl::malloc_device<float>(size_t(M) * D, q0);
    auto* out = sycl::malloc_device<float>(size_t(M) * D, q0);
    const auto pass = [&](bool pin, bool readback) {
        setenv("B70_DSV41_EP_PINNED_META", pin ? "1" : "0", 1);
        ep::Dsv41Ep6Comm comm(qp, M, 0, 64, ep::EpP2pMode::Auto, false);
        for (int r = 0; r < 6; ++r)
            if (comm.pinned_map_ready(r) != pin) throw std::runtime_error("pinned_map_ready");
        std::mt19937 rng(29);
        std::vector<std::vector<float>> got;
        int prev_owner = -1;
        for (int l = 0; l < kLayers; ++l) {
            const int owner = l < 8 ? 0 : (l * 5) % 6;   // same owner in a row, then alternating owners
            auto& qo = qs[size_t(owner)];
            if (!readback && prev_owner >= 0 && prev_owner != owner) {
                // Shared x/sh/out are written on independent queues across alternating owners.
                comm.wait_pending_combines();
                qs[size_t(prev_owner)].wait_and_throw();
            }
            prev_owner = owner;
            std::vector<int32_t> ids(M * K);
            std::vector<float> w(M * K);
            for (int m = 0; m < M; ++m)
                for (int k = 0; k < K; ++k) {
                    ids[size_t(m * K + k)] = int((rng() % 64) * 6 + (l % 3 ? size_t(k) : rng() % 6));
                    w[size_t(m * K + k)] = float(rng() % 1000 + 1) / 997.f;
                }
            const auto shexp = [&] {
                qo.parallel_for(sycl::range<1>(size_t(M) * D), [=, sh = sh, x = x](sycl::id<1> i) {
                    float a = x[i];
                    for (int t = 0; t < 400; ++t) a = a * 0.99f + 0.013f;   // long enough to still run at the upload
                    sh[i] = a;
                });
            };
            qo.parallel_for(sycl::range<1>(size_t(M) * D), [=, x = x](sycl::id<1> i) { x[i] = float((i[0] * 31 + size_t(l)) % 8191) / 77.f; });
            if (!comm.try_enqueue_preexport_x(owner, x, M)) throw std::runtime_error("pre-export");
            if (pin) shexp();
            const auto prepare = [&](int r, const ep::EpRankHit* h, int n) {
                const size_t b = size_t(n) * sizeof(*h), i = size_t(r);
                if (pin) {
                    auto* p = stage[i].acquire();
                    std::memcpy(p, h, b);
                    stage[i].commit(qs[i].memcpy(meta[i], p, b));
                } else {
                    std::memcpy(pageable[i].data(), h, b);
                    qs[i].memcpy(meta[i], pageable[i].data(), b);
                    qs[i].wait_and_throw();
                }
            };
            const auto run = [&](int r, const ep::EpRankHit*, int n, const float* xr, float* o) {
                qs[size_t(r)].parallel_for(sycl::range<1>(size_t(n) * D), [=, h = meta[size_t(r)]](sycl::id<1> i) {
                    const auto& e = h[i[0] / D];
                    o[i] = e.weight * (xr[size_t(e.token_idx) * D + i[0] % D] + float(e.local_expert));
                });
            };
            comm.exchange_moe_ep6_prepared(owner, M, x, ids.data(), w.data(), run, sh, out, [&] { if (!pin) shexp(); }, prepare,
                                           nullptr, false, false, false, nullptr, pin);
            // NEO 26.44: drain any async combine before submitting pageable D2H copies.
            if (readback) {
                comm.wait_pending_combines();
                got.emplace_back(size_t(M) * D);
                qo.memcpy(got.back().data(), out, got.back().size() * 4).wait_and_throw();
                if (l % 5 == 0) {   // rebuilds the gather from the host copy of the slot map
                    got.emplace_back(size_t(M) * K * D);
                    qo.memcpy(got.back().data(), comm.last_gather_dev(owner), got.back().size() * 4).wait_and_throw();
                }
            }
        }
        if (!readback) {
            comm.wait_pending_combines();
            const int last_owner = prev_owner;
            got.emplace_back(size_t(M) * D);
            qs[size_t(last_owner)].memcpy(got.back().data(), out, got.back().size() * 4).wait_and_throw();
        }
        return got;
    };
    const auto a = pass(false, true), b = pass(true, true);
    const auto async_a = pass(false, false), async_b = pass(true, false);
    size_t bytes = 0, nonzero = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size() || std::memcmp(a[i].data(), b[i].data(), a[i].size() * 4)) {
            std::printf("W29H_EP_GPU_FAIL buffer %zu\n", i);
            return 1;
        }
        bytes += a[i].size() * 4;
        for (size_t j = 0; j < a[i].size(); j += 997) nonzero += a[i][j] != 0.f;
    }
    for (size_t i = 0; i < async_a.size(); ++i) {
        if (async_a[i].size() != async_b[i].size() || std::memcmp(async_a[i].data(), async_b[i].data(), async_a[i].size() * 4)) {
            std::printf("W29H_EP_GPU_FAIL async buffer %zu\n", i);
            return 1;
        }
    }
    if (nonzero == 0) {
        std::printf("W29H_EP_GPU_FAIL no nonzero samples\n");
        return 1;
    }
    for (auto& s : stage) s.reset();
    for (size_t r = 0; r < 6; ++r) sycl::free(meta[r], qs[r]);
    for (auto* p : {x, sh, out}) sycl::free(p, q0);
    std::printf("W29H_EP_GPU_PASS layers=%d buffers=%zu MiB=%zu nonzero_samples=%zu max_ulp=0\n", kLayers, a.size(), bytes >> 20, nonzero);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W29H_EP_GPU_FAIL %s\n", e.what());
    return 1;
}
