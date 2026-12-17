// Wave-22J Track A: 0-ULP WG_SG=16 + hot12 lossless routed-MoE prefill gate.
#include "deepseek41_lossless_hits_mr.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace b70;
namespace fast = b70::dsv41_lossless_hits_mr;
namespace pd = fast::prefill_detail;
using Hit = dsv41_ep::EpRankHit;

size_t g_checks = 0;
void require(bool ok, const char* what) {
    ++g_checks;
    if (!ok) throw std::runtime_error(what);
}

bool env_on(const char* name) {
    const char* s = std::getenv(name);
    return !(s && std::strcmp(s, "0") == 0);
}

constexpr std::array<uint32_t, 6> kTypes{GGML_IQ1_M, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS};
constexpr std::array<fast::Pass, 2> kPasses{fast::Pass::gate_up, fast::Pass::down};
[[maybe_unused]] constexpr int EXPERTS = 64, FF = 2304, K = 5120, E = 5120;

void host_checks() {
    const bool h8 = env_on("B70_DSV41_LOSSLESS_HITS_PF_HOT8");
    const bool wj = env_on("B70_DSV41_LOSSLESS_HITS_W22J");
    require(fast::prefill_hot8_env_enabled() == h8, "hot8 env");
    require(fast::prefill_w22j_env_enabled() == wj, "w22j env");
    for (uint32_t t : kTypes) {
        for (auto p : kPasses) {
            const int expect_w22j = !h8 ? 4 : (!wj ? 8 : (fast::prefill_w22j_hot12_fits(t) ? 12 : 8));
            require(fast::prefill_w22j_hot_max(t, p, h8, wj) == expect_w22j, "hot_max mismatch");
            require(fast::prefill_effective_hot_max(t, p) == expect_w22j, "effective hot_max");
        }
    }
    require(!fast::prefill_w22j_hot12_eligible(GGML_IQ2_S, fast::Pass::gate_up), "IQ2_S excludes hot12");
    for (uint32_t t : {GGML_Q2_K, GGML_Q4_K, GGML_IQ4_XS, GGML_Q8_0})
        for (auto p : kPasses) require(fast::prefill_w22j_hot_max(t, p, true, true) == 4, "unsupported stays 4");

    for (int n = 1; n <= 80; ++n) {
        int sum = 0;
        pd::split_run(n, 12, [&](int, int c) {
            require(c >= 1 && c <= 12, "hot12 split bound");
            sum += c;
        });
        require(sum == n, "hot12 split sum");
    }
    std::vector<Hit> hits(512);
    for (int i = 0; i < 512; ++i)
        hits[size_t(i)] = Hit{i, i % 6, i < 12 ? 0 : (i < 20 ? 1 : (i % 62) + 2), 0.25f};
    std::vector<uint8_t> slot(pd::kMetaBytes + 64);
    std::vector<uint16_t> order;
    std::vector<pd::Group> scratch;
    pd::SlotPlan plan;
    pd::build_plan(plan, slot.data(), hits.data(), int(hits.size()), 12, true, order, scratch);
    require(plan.gate_up.hot12.count == 1 && plan.gate_up.buckets[uint8_t(pd::Bucket::hot)].count >= 1,
            "plan hot12+hot8");
    std::printf("HOST checks=%zu h8=%d w22j=%d FAIL=0\n", g_checks, int(h8), int(wj));
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
constexpr size_t kRingBytes = 270ull * 1024ull * 1024ull;

struct Slab {
    const uint8_t* p;
    size_t exp_bytes, total;
};
Slab alloc_bank(sycl::queue& q, uint32_t wtype, int rows, int cols, uint32_t seed) {
    const size_t rb = dsv41_hits_detail::hits_row_bytes(wtype, cols);
    const size_t exp_b = size_t(rows) * rb;
    const size_t total = EXPERTS * exp_b;
    std::vector<uint8_t> h(total);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < total; i += 4) {
        const uint32_t v = rng();
        std::memcpy(h.data() + i, &v, std::min<size_t>(4, total - i));
    }
    const size_t bpb = dsv41_hits_detail::hits_block_bytes(wtype);
    const uint16_t ok16 = 0x3400;
    for (size_t off = 0; off < total; off += bpb) {
        if (wtype == GGML_IQ1_S || wtype == GGML_IQ1_M || wtype == GGML_IQ2_XXS) std::memcpy(h.data() + off, &ok16, 2);
        else if (wtype == GGML_IQ2_XS || wtype == GGML_IQ2_S || wtype == GGML_IQ3_XXS) {
            std::memcpy(h.data() + off, &ok16, 2);
            if (wtype == GGML_IQ2_S) h[off + bpb - 1] = 0;
        }
    }
    auto* d = sycl::malloc_device<uint8_t>(total, q);
    if (!d) throw std::runtime_error("bank alloc failed");
    q.memcpy(d, h.data(), total).wait_and_throw();
    return {d, exp_b, total};
}

struct Banks { Slab gate, up, down; };
Banks make_banks(sycl::queue& q, uint32_t t, uint32_t seed) {
    return {alloc_bank(q, t, FF, K, seed), alloc_bank(q, t, FF, K, seed + 1), alloc_bank(q, t, E, FF, seed + 2)};
}
void free_banks(sycl::queue& q, const Banks& b) {
    sycl::free(const_cast<uint8_t*>(b.gate.p), q);
    sycl::free(const_cast<uint8_t*>(b.up.p), q);
    sycl::free(const_cast<uint8_t*>(b.down.p), q);
}

std::vector<Hit> fixed_hits(int hits_per_exp, int M) {
    const int n_exp = std::min(EXPERTS, 512 / hits_per_exp);
    std::vector<Hit> out;
    out.reserve(size_t(n_exp) * hits_per_exp);
    for (int e = 0; e < n_exp; ++e)
        for (int h = 0; h < hits_per_exp; ++h)
            out.push_back(Hit{(e * hits_per_exp + h) % M, h % dsv41_ep::kTopK, e,
                              float(((e + h) & 7) - 3) * 0.03125f + 0.375f});
    return out;
}

std::vector<Hit> zipf_hits(int n, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    std::array<int, EXPERTS> perm{};
    for (int i = 0; i < EXPERTS; ++i) perm[size_t(i)] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    std::array<double, EXPERTS> cdf{};
    double acc = 0;
    for (int i = 0; i < EXPERTS; ++i) cdf[size_t(i)] = (acc += 1.0 / std::sqrt(double(i + 1)));
    std::uniform_real_distribution<double> u(0.0, acc);
    std::vector<Hit> hits(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int r = int(std::lower_bound(cdf.begin(), cdf.end(), u(rng)) - cdf.begin());
        hits[size_t(i)] = Hit{int(rng() % uint32_t(M)), i % dsv41_ep::kTopK, perm[size_t(std::min(r, EXPERTS - 1))],
                              float(int(i % 7) - 3) * 0.03125f + 0.375f};
    }
    return hits;
}

void exact(sycl::queue& q, const char* what, const float* ref, const float* got, size_t n) {
    std::vector<float> a(n), b(n);
    q.memcpy(a.data(), ref, n * sizeof(float));
    q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) throw std::runtime_error(what);
}

void run_parity(sycl::queue& q) {
    require(fast::prefill_w22j_env_enabled(), "B70_DSV41_LOSSLESS_HITS_W22J must be enabled for parity");
    constexpr int maxH = fast::kMaxPrefillHits;
    auto* x = sycl::malloc_device<float>(size_t(512) * K, q);
    auto* ref_act = sycl::malloc_device<float>(size_t(maxH) * FF, q);
    auto* got_act = sycl::malloc_device<float>(size_t(maxH) * FF, q);
    auto* ref_out = sycl::malloc_device<float>(size_t(maxH) * E, q);
    auto* got_out = sycl::malloc_device<float>(size_t(maxH) * E, q);
    std::vector<float> hx(size_t(512) * K);
    std::mt19937 rng(0x22a11);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (float& v : hx) v = dist(rng);
    q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();

    struct Case { const char* name; int hp, n, M; };
    const std::array<Case, 11> cases{{
        {"f9", 9, 0, 512}, {"f12", 12, 0, 512}, {"f16", 16, 0, 512}, {"f24", 24, 0, 512},
        {"f31", 31, 0, 512}, {"f32", 32, 0, 512}, {"f48", 48, 0, 512}, {"f64", 64, 0, 512},
        {"zipf256", 0, 256, 256}, {"zipf512", 0, 512, 512}, {"heavy4096", 0, 4096, 512}
    }};
    int total_memcmp = 0;
    for (int ti = 0; ti < int(kTypes.size()); ++ti) {
        const uint32_t t = kTypes[size_t(ti)];
        Banks b = make_banks(q, t, uint32_t(0x8800 + ti * 31));
        for (const Case& cs : cases) {
            const auto hits = cs.hp ? fixed_hits(cs.hp, cs.M)
                                    : zipf_hits(cs.n, cs.M, uint32_t(0x3300 + ti * 97 + cs.n));
            const int n = int(hits.size());
            const size_t na = size_t(n) * FF, no = size_t(n) * E;
            require(pd::launch_gate_up_hot(q, t, b.gate.p, b.gate.exp_bytes, b.up.p, b.up.exp_bytes,
                                           x, ref_act, hits.data(), n, cs.M, EXPERTS, FF, K, 30.0f, 8, false, false),
                    "ref gate");
            require(pd::launch_down_hot(q, t, b.down.p, b.down.exp_bytes, ref_act, ref_out, hits.data(), n,
                                         EXPERTS, E, FF, 8, false), "ref down");
            q.memset(got_act, 0xff, na * sizeof(float));
            q.memset(got_out, 0xff, no * sizeof(float));
            auto& c = pd::cache(q);
            const uint64_t up0 = c.upload_count, re0 = c.down_reuse_count;
            require(fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(
                        q, t, b.gate.p, b.gate.exp_bytes, b.up.p, b.up.exp_bytes, x, got_act,
                        hits.data(), n, cs.M, EXPERTS, FF, K, 30.0f), "pub gate");
            require(fast::try_launch_dsv41_routed_hits_prefill_down_scale(
                        q, t, b.down.p, b.down.exp_bytes, got_act, got_out, hits.data(), n, EXPERTS, E, FF),
                    "pub down");
            require(c.upload_count == up0 + 1 && c.down_reuse_count == re0 + 1, "paired reuse");
            exact(q, "gate_up memcmp", ref_act, got_act, na);
            exact(q, "down memcmp", ref_out, got_out, no);
            total_memcmp += 2;
        }
        free_banks(q, b);
    }
    // Verify single-upload hybrid plan reuse (gate=IQ2_S [8] <-> down=IQ3_XXS [12]) with 0-ULP parity.
    {
        Banks bs = make_banks(q, GGML_IQ2_S, 0x9910), b3 = make_banks(q, GGML_IQ3_XXS, 0x9920);
        const auto hits = zipf_hits(512, 512, 0x9930);
        const int n = int(hits.size());
        const size_t na = size_t(n) * FF, no = size_t(n) * E;
        auto check_hyb = [&](uint32_t gt, const Banks& bg, uint32_t dt, const Banks& bd) {
            require(pd::launch_gate_up_hot(q, gt, bg.gate.p, bg.gate.exp_bytes, bg.up.p, bg.up.exp_bytes,
                                           x, ref_act, hits.data(), n, 512, EXPERTS, FF, K, 30.0f, 8, false, false),
                    "hyb ref gate");
            require(pd::launch_down_hot(q, dt, bd.down.p, bd.down.exp_bytes, ref_act, ref_out, hits.data(), n,
                                         EXPERTS, E, FF, 8, false), "hyb ref down");
            q.memset(got_act, 0xff, na * sizeof(float));
            q.memset(got_out, 0xff, no * sizeof(float));
            auto& c = pd::cache(q);
            const uint64_t up0 = c.upload_count, re0 = c.down_reuse_count;
            require(fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(
                        q, gt, bg.gate.p, bg.gate.exp_bytes, bg.up.p, bg.up.exp_bytes, x, got_act,
                        hits.data(), n, 512, EXPERTS, FF, K, 30.0f), "hyb pub gate");
            require(fast::try_launch_dsv41_routed_hits_prefill_down_scale(
                        q, dt, bd.down.p, bd.down.exp_bytes, got_act, got_out, hits.data(), n, EXPERTS, E, FF),
                    "hyb pub down");
            require(c.upload_count == up0 + 1 && c.down_reuse_count == re0 + 1, "hybrid paired reuse");
            exact(q, "hybrid gate_up memcmp", ref_act, got_act, na);
            exact(q, "hybrid down memcmp", ref_out, got_out, no);
            total_memcmp += 2;
        };
        check_hyb(GGML_IQ2_S, bs, GGML_IQ3_XXS, b3);
        check_hyb(GGML_IQ3_XXS, b3, GGML_IQ2_S, bs);
        free_banks(q, bs); free_banks(q, b3);
    }
    sycl::free(x, q); sycl::free(ref_act, q); sycl::free(got_act, q);
    sycl::free(ref_out, q); sycl::free(got_out, q);
    std::printf("PARITY_DONE memcmp=%d/%d failures=0\nW22J_MOE_PARITY_PASS\n",
                total_memcmp, int(kTypes.size() * cases.size() * 2 + 4));
}

template<class Fn>
double time_us(sycl::queue& q, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void run_abba(sycl::queue& q, int run_id) {
    require(fast::prefill_w22j_env_enabled(), "w22j env must be enabled for abba");
    auto* x = sycl::malloc_device<float>(size_t(512) * K, q);
    auto* ref_act = sycl::malloc_device<float>(size_t(512) * FF, q);
    auto* got_act = sycl::malloc_device<float>(size_t(512) * FF, q);
    auto* ref_out = sycl::malloc_device<float>(size_t(512) * E, q);
    auto* got_out = sycl::malloc_device<float>(size_t(512) * E, q);
    std::vector<float> hx(size_t(512) * K);
    std::mt19937 rng(0x22c00 + uint32_t(run_id));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (float& v : hx) v = dist(rng);
    q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();

    int cells = 0;
    for (int ti = 0; ti < int(kTypes.size()); ++ti) {
        const uint32_t t = kTypes[size_t(ti)];
        const size_t sb = std::min(2 * EXPERTS * size_t(FF) * dsv41_hits_detail::hits_row_bytes(t, K),
                                   EXPERTS * size_t(E) * dsv41_hits_detail::hits_row_bytes(t, FF));
        const int slots = int(std::max<size_t>(2, (kRingBytes + sb - 1) / sb));
        std::vector<Banks> ring;
        for (int s = 0; s < slots; ++s) ring.push_back(make_banks(q, t, uint32_t(0x9500 + ti * 64 + s)));
        for (const char* wname : {"hits12", "zipf512"}) {
            const auto hits = std::strcmp(wname, "hits12") == 0
                ? fixed_hits(12, 512) : zipf_hits(512, 512, uint32_t(0x5500 + ti * 13 + run_id));
            const int n = int(hits.size());
            const int reps = 3;
            for (auto pass : kPasses) {
                auto arm = [&](bool use_w22j) {
                    const int hot = use_w22j ? fast::prefill_effective_hot_max(t, pass)
                                             : fast::prefill_hot_max(t, pass, true);
                    for (int r = 0; r < reps; ++r) {
                        for (const Banks& b : ring) {
                            if (pass == fast::Pass::gate_up) {
                                require(pd::launch_gate_up_hot(q, t, b.gate.p, b.gate.exp_bytes, b.up.p,
                                    b.up.exp_bytes, x, use_w22j ? got_act : ref_act, hits.data(), n, 512,
                                    EXPERTS, FF, K, 30.0f, hot, false, use_w22j), "abba gate");
                            } else {
                                require(pd::launch_down_hot(q, t, b.down.p, b.down.exp_bytes, ref_act,
                                    use_w22j ? got_out : ref_out, hits.data(), n, EXPERTS, E, FF, hot, use_w22j),
                                    "abba down");
                            }
                        }
                    }
                };
                arm(false); arm(true);
                if (pass == fast::Pass::gate_up) exact(q, "abba gate", ref_act, got_act, size_t(n) * FF);
                else exact(q, "abba down", ref_out, got_out, size_t(n) * E);
                const double a1 = time_us(q, [&] { arm(false); });
                const double b1 = time_us(q, [&] { arm(true); });
                const double b2 = time_us(q, [&] { arm(true); });
                const double a2 = time_us(q, [&] { arm(false); });
                const double sp = (a1 + a2) / (b1 + b2);
                std::printf("SPEEDUP run=%d wtype=%s pass=%s work=%s slots=%d ring_MiB=%.1f A_us=%.1f B_us=%.1f "
                            "SPEEDUP=%.4fx memcmp=0\n",
                            run_id, ggml_type_name(t), pass == fast::Pass::gate_up ? "gate_up" : "down",
                            wname, slots, double(slots) * double(sb) / double(1ull << 20),
                            (a1 + a2) * 0.5, (b1 + b2) * 0.5, sp);
                ++cells;
            }
        }
        for (const Banks& b : ring) free_banks(q, b);
    }
    sycl::free(x, q); sycl::free(ref_act, q); sycl::free(got_act, q);
    sycl::free(ref_out, q); sycl::free(got_out, q);
    std::printf("ABBA_DONE run=%d cells=%d failures=0\n", run_id, cells);
}
#endif
} // namespace

int main(int argc, char** argv) {
    host_checks();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    bool want_parity = false, want_abba = false;
    int run_id = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity") == 0) want_parity = true;
        else if (std::strcmp(argv[i], "--abba") == 0) want_abba = true;
        else if (std::strcmp(argv[i], "--run") == 0 && i + 1 < argc) run_id = std::atoi(argv[++i]);
    }
    if (!want_parity && !want_abba) return 0;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    require(mask && std::strcmp(mask, "4") == 0 && pci == "0000:a3:00.0", "Card 4 ZE_AFFINITY_MASK=4 required");
    if (want_parity) run_parity(q);
    if (want_abba) run_abba(q, run_id);
#else
    (void)argc;
    (void)argv;
#endif
    return 0;
}
