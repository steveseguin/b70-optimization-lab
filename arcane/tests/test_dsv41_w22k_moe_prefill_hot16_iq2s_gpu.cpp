// Wave-22K Track A: 0-ULP lossless IQ2_S hot12 + all-format hot16 routed-MoE prefill gate.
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
#include <utility>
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
// Hybrid gate_up -> down blocks of the UD-IQ2_XXS release (Wave-22A table) plus the IQ1_S <-> IQ2_XS mix.
constexpr std::array<std::pair<uint32_t, uint32_t>, 8> kHybrids{{
    {GGML_IQ2_S, GGML_IQ3_XXS}, {GGML_IQ3_XXS, GGML_IQ2_S}, {GGML_IQ1_S, GGML_IQ2_XS}, {GGML_IQ2_XS, GGML_IQ1_S},
    {GGML_IQ1_S, GGML_IQ2_XXS}, {GGML_IQ2_XXS, GGML_IQ2_S}, {GGML_IQ2_XXS, GGML_IQ3_XXS}, {GGML_IQ1_M, GGML_IQ2_S}}};
[[maybe_unused]] constexpr int EXPERTS = 64, FF = 2304, K = 5120, E = 5120;
constexpr int H12 = fast::kPrefillHot12Max, H16 = fast::kPrefillHot16Max;

const char* pass_name(fast::Pass p) { return p == fast::Pass::gate_up ? "gate_up" : "down"; }

// Hot max the default (public) path stages for the gate_up view's complementary down view.
int public_extra_hot(uint32_t gt, bool h8, bool wj, bool wk) {
    if (!h8) return 0;
    if (wj && wk) return fast::prefill_w22k_extra_hot(gt, h8, wj, wk);
    const int g = fast::prefill_w22j_hot_max(gt, fast::Pass::gate_up, h8, wj);
    return wj && g == fast::kPrefillHot8Max ? H12
         : (fast::prefill_any_hot8(fast::Pass::down) && g != fast::kPrefillHot8Max ? fast::kPrefillHot8Max : 0);
}
bool hybrid_reuses(uint32_t gt, uint32_t dt, bool h8, bool wj, bool wk) {
    const int g = fast::prefill_w22k_hot_max(gt, fast::Pass::gate_up, h8, wj, wk);
    const int d = fast::prefill_w22k_hot_max(dt, fast::Pass::down, h8, wj, wk);
    return d == fast::kPrefillHot4Max || d == g || d == public_extra_hot(gt, h8, wj, wk);
}

void check_plan_views(const pd::SlotPlan& plan, const uint8_t* slot, const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    const auto* sorted = reinterpret_cast<const pd::Hit*>(slot + plan.hit_offset);
    auto check_view = [&](const pd::PassPlan& v, int hot_max) {
        const auto* g = reinterpret_cast<const pd::Group*>(slot + v.group_offset);
        std::vector<int> seen(size_t(n), 0);
        uint32_t total = 0;
        for (int b = 0; b < 3; ++b) total += v.buckets[size_t(b)].count;
        require(total + v.hot12.count + v.hot16.count == v.n_groups, "view group count");
        require(v.hot12.first == total && v.hot16.first == total + v.hot12.count, "view range order");
        for (uint32_t i = 0; i < v.n_groups; ++i) {
            const int c = g[i].count;
            require(c >= 1 && c <= hot_max, "group bound");
            const bool in12 = i >= v.hot12.first && i < v.hot12.first + v.hot12.count;
            const bool in16 = i >= v.hot16.first && i < v.hot16.first + v.hot16.count;
            require(in16 == (c >= 13) && in12 == (c >= 9 && c <= 12), "tier range membership");
            for (int k = 0; k < c; ++k) {
                const pd::Hit h = sorted[g[i].first + k];
                require(hits[h.hit_slot].local_expert == g[i].local_expert, "group expert");
                ++seen[h.hit_slot];
            }
        }
        for (int s : seen) require(s == 1, "hit covered once");
    };
    check_view(plan.gate_up, plan.gate_hot);
    check_view(plan.down, fast::kPrefillHot4Max);
    if (plan.has_down8) check_view(plan.down8, plan.down_extra_hot);
}

void host_checks() {
    const bool h8 = env_on("B70_DSV41_LOSSLESS_HITS_PF_HOT8");
    const bool wj = env_on("B70_DSV41_LOSSLESS_HITS_W22J");
    const bool wk = env_on("B70_DSV41_LOSSLESS_HITS_W22K");
    require(fast::prefill_w22k_env_enabled() == wk, "w22k env");
    for (uint32_t t : kTypes) {
        require(fast::prefill_w22k_slm_bytes(t, H16) <= fast::kPrefillW22KSlmCap, "hot16 SLM cap");
        require(fast::prefill_w22k_slm_bytes(t, H16) == size_t(16384) + fast::prefill_w22j_grid_bytes(t), "SLM size");
        for (auto p : kPasses) {
            require(fast::prefill_w22k_tier_on<true>(t, p, H16), "forced hot16 for every format");
            require(fast::prefill_w22k_tier_on<true>(t, p, H12) == (t == GGML_IQ2_S), "forced W22K hot12 IQ2_S only");
            const int base = fast::prefill_w22j_hot_max(t, p, h8, wj);
            const bool on16 = fast::prefill_w22k_tier_on(t, p, H16), on12 = fast::prefill_w22k_tier_on(t, p, H12);
            require(!on16 || fast::prefill_w22k_speedup(t, p, H16) >= fast::kPrefillW22KThreshold, "hot16 table");
            require(!on12 || fast::prefill_w22k_speedup(t, p, H12) >= fast::kPrefillW22KThreshold, "hot12 table");
            const int expect = !(h8 && wj && wk) ? base : (on16 ? H16 : (on12 ? H12 : base));
            require(fast::prefill_w22k_hot_max(t, p, h8, wj, wk) == expect, "hot_max mismatch");
            require(fast::prefill_effective_hot_max(t, p) == expect, "effective hot_max");
            // W22K=0 is exactly the Wave-22J hot max.
            require(fast::prefill_w22k_hot_max(t, p, h8, wj, false) == base, "W22K=0 == Wave-22J");
            std::printf("TABLE wtype=%s pass=%s hot16=%d (%.4f) hot12_w22k=%d (%.4f) effective=%d\n",
                        ggml_type_name(t), pass_name(p), int(on16), fast::prefill_w22k_speedup(t, p, H16), int(on12),
                        fast::prefill_w22k_speedup(t, p, H12), expect);
        }
        const int extra = public_extra_hot(t, h8, wj, wk);
        require(extra == 0 || extra == fast::kPrefillHot8Max || extra == H12 || extra == H16, "extra hot value");
        require(extra != fast::prefill_w22k_hot_max(t, fast::Pass::gate_up, h8, wj, wk) || extra == 0, "extra != gate");
    }
    // Under Wave-22J alone the generic complementary rule is the shipped 8 <-> 12 rule.
    for (uint32_t t : kTypes)
        require(fast::prefill_w22k_extra_hot(t, true, true, false) == public_extra_hot(t, true, true, false),
                "W22J extra rule");
    for (uint32_t t : {GGML_Q2_K, GGML_Q4_K, GGML_IQ4_XS, GGML_Q8_0})
        for (auto p : kPasses) {
            require(fast::prefill_w22k_hot_max(t, p, true, true, true) == 4, "unsupported stays 4");
            require(!fast::prefill_w22k_tier_on<true>(t, p, H16), "unsupported no hot16");
        }
    for (auto [gt, dt] : kHybrids)
        std::printf("HYBRID gate=%s down=%s gate_hot=%d down_hot=%d extra=%d single_upload=%d\n",
                    ggml_type_name(gt), ggml_type_name(dt),
                    fast::prefill_w22k_hot_max(gt, fast::Pass::gate_up, h8, wj, wk),
                    fast::prefill_w22k_hot_max(dt, fast::Pass::down, h8, wj, wk),
                    public_extra_hot(gt, h8, wj, wk), int(hybrid_reuses(gt, dt, h8, wj, wk)));
    if (h8 && wj && wk) {
        require(hybrid_reuses(GGML_IQ2_S, GGML_IQ3_XXS, h8, wj, wk) && hybrid_reuses(GGML_IQ3_XXS, GGML_IQ2_S, h8, wj, wk),
                "IQ2_S <-> IQ3_XXS single upload");
        require(hybrid_reuses(GGML_IQ1_S, GGML_IQ2_XS, h8, wj, wk) && hybrid_reuses(GGML_IQ2_XS, GGML_IQ1_S, h8, wj, wk),
                "IQ1_S <-> IQ2_XS single upload");
    }

    for (int n = 1; n <= 96; ++n) {
        int sum = 0, groups = 0;
        pd::split_run(n, H16, [&](int, int c) {
            require(c >= 1 && c <= H16, "hot16 split bound");
            require(n < 5 || c >= 5 || n == c, "hot16 tail balanced");
            sum += c;
            ++groups;
        });
        require(sum == n, "hot16 split sum");
        if (n >= 13 && n <= 16) require(groups == 1, "13..16 is one group");
        pd::split_run(n, H12, [&](int, int c) { require(c <= H12, "hot12 never produces 13+"); });
    }
    require(pd::bucket_code(16) == 4 && pd::bucket_code(13) == 4 && pd::bucket_code(12) == 3 && pd::bucket_code(9) == 3 &&
            pd::bucket_code(8) == 0 && pd::bucket_code(4) == 1 && pd::bucket_code(1) == 2, "bucket codes");

    std::vector<Hit> hits(512);
    for (int i = 0; i < 512; ++i)
        hits[size_t(i)] = Hit{i, i % 6, i < 16 ? 0 : (i < 28 ? 1 : (i < 36 ? 2 : (i % 61) + 3)), 0.25f};
    std::vector<uint8_t> slot(pd::kMetaBytes + 64);
    std::vector<uint16_t> order;
    std::vector<pd::Group> scratch;
    for (int extra : {0, 8, 12, 16}) {
        pd::SlotPlan plan;
        pd::build_plan(plan, slot.data(), hits.data(), int(hits.size()), H16, extra == 8, order, scratch, extra);
        require(plan.gate_up.hot16.count == 1 && plan.gate_up.hot12.count == 1 &&
                plan.gate_up.buckets[uint8_t(pd::Bucket::hot)].count >= 1, "plan hot16+hot12+hot8");
        require(plan.has_down8 == (extra > 4) && plan.down_extra_hot == (extra > 4 ? extra : 0), "extra view");
        require(plan.bytes <= pd::kMetaBytes, "plan bytes");
        check_plan_views(plan, slot.data(), hits);
    }
    {
        pd::SlotPlan plan;
        pd::build_plan(plan, slot.data(), hits.data(), int(hits.size()), H12, false, order, scratch, H16);
        require(plan.gate_up.hot16.count == 0 && plan.down8.hot16.count == 1, "12 gate + 16 down view");
        check_plan_views(plan, slot.data(), hits);
    }
    std::printf("HOST checks=%zu h8=%d w22j=%d w22k=%d FAIL=0\n", g_checks, int(h8), int(wj), int(wk));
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
        if (wtype == GGML_IQ1_M) {
            const uint16_t scale = 0x2c00u;
            for (int s = 0; s < 4; ++s) {
                uint16_t v = uint16_t(h[off + 48 + 2 * s] | (uint16_t(h[off + 49 + 2 * s]) << 8));
                v = uint16_t((v & 0x0fffu) | (((scale >> (4 * s)) & 15u) << 12));
                h[off + 48 + 2 * s] = uint8_t(v);
                h[off + 49 + 2 * s] = uint8_t(v >> 8);
            }
        } else {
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

constexpr size_t kTail = 128;

void exact_tail(sycl::queue& q, const char* what, const float* ref, const float* got, size_t n) {
    std::vector<float> a(n + kTail), b(n + kTail);
    q.memcpy(a.data(), ref, (n + kTail) * sizeof(float));
    q.memcpy(b.data(), got, (n + kTail) * sizeof(float));
    q.wait_and_throw();
    if (std::memcmp(a.data(), b.data(), (n + kTail) * sizeof(float)) != 0) throw std::runtime_error(what);
    for (size_t i = n; i < n + kTail; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != UINT32_MAX || ub != UINT32_MAX) throw std::runtime_error("tail sentinel overwritten");
    }
}

struct Bufs {
    float *x, *ref_act, *got_act, *ref_out, *got_out;
};
Bufs alloc_bufs(sycl::queue& q, uint32_t seed, int max_hits) {
    Bufs b{sycl::malloc_device<float>(size_t(512) * K, q),
           sycl::malloc_device<float>(size_t(max_hits) * FF + kTail, q),
           sycl::malloc_device<float>(size_t(max_hits) * FF + kTail, q),
           sycl::malloc_device<float>(size_t(max_hits) * E + kTail, q),
           sycl::malloc_device<float>(size_t(max_hits) * E + kTail, q)};
    if (!b.x || !b.ref_act || !b.got_act || !b.ref_out || !b.got_out) throw std::runtime_error("buffer alloc failed");
    std::vector<float> hx(size_t(512) * K);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (float& v : hx) v = dist(rng);
    q.memcpy(b.x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    q.memset(b.ref_act, 0xff, (size_t(max_hits) * FF + kTail) * sizeof(float)).wait_and_throw();
    q.memset(b.ref_out, 0xff, (size_t(max_hits) * E + kTail) * sizeof(float)).wait_and_throw();
    return b;
}
void free_bufs(sycl::queue& q, const Bufs& b) {
    sycl::free(b.x, q); sycl::free(b.ref_act, q); sycl::free(b.got_act, q);
    sycl::free(b.ref_out, q); sycl::free(b.got_out, q);
}

// Reference: Wave-22G hot8 (bitwise the shipped max=4 grouping).
void ref_pair(sycl::queue& q, uint32_t gt, const Banks& bg, uint32_t dt, const Banks& bd, const Bufs& u,
              const std::vector<Hit>& hits, int M) {
    const int n = int(hits.size());
    require(pd::launch_gate_up_hot(q, gt, bg.gate.p, bg.gate.exp_bytes, bg.up.p, bg.up.exp_bytes, u.x, u.ref_act,
                                   hits.data(), n, M, EXPERTS, FF, K, 30.0f, 8, false, false), "ref gate");
    require(pd::launch_down_hot(q, dt, bd.down.p, bd.down.exp_bytes, u.ref_act, u.ref_out, hits.data(), n,
                                EXPERTS, E, FF, 8, false), "ref down");
}

void run_parity(sycl::queue& q) {
    require(fast::prefill_w22k_env_enabled() && fast::prefill_w22j_env_enabled() && fast::prefill_hot8_env_enabled(),
            "W22K/W22J/PF_HOT8 must be enabled for parity");
    const Bufs u = alloc_bufs(q, 0x22b11, fast::kMaxPrefillHits);
    struct Case { int hp, n, M; };
    std::vector<Case> cases;
    for (int hp = 1; hp <= 32; ++hp) cases.push_back({hp, 0, 512});
    cases.push_back({0, 256, 256});
    cases.push_back({0, 512, 512});
    cases.push_back({0, 512, 256});
    cases.push_back({0, 3072, 512});
    cases.push_back({0, 4096, 512});
    auto make_hits = [](const Case& cs, uint32_t seed) {
        return cs.hp ? fixed_hits(cs.hp, cs.M) : zipf_hits(cs.n, cs.M, seed + uint32_t(cs.n + cs.M));
    };
    int forced = 0, pub = 0, hyb = 0;
    for (int ti = 0; ti < int(kTypes.size()); ++ti) {
        const uint32_t t = kTypes[size_t(ti)];
        Banks b = make_banks(q, t, uint32_t(0x8a00 + ti * 31));
        for (const Case& cs : cases) {
            const auto hits = make_hits(cs, uint32_t(0x3400 + ti * 97));
            const int n = int(hits.size());
            const size_t na = size_t(n) * FF, no = size_t(n) * E;
            q.memset(u.ref_act, 0xff, (na + kTail) * sizeof(float));
            q.memset(u.ref_out, 0xff, (no + kTail) * sizeof(float));
            ref_pair(q, t, b, t, b, u, hits, cs.M);
            // Forced Wave-22K tiers (every format hot16; IQ2_S also hot12) against the hot8 reference.
            for (int tier : {H16, H12}) {
                if (tier == H12 && t != GGML_IQ2_S) continue;
                q.memset(u.got_act, 0xff, (na + kTail) * sizeof(float));
                q.memset(u.got_out, 0xff, (no + kTail) * sizeof(float));
                require(pd::launch_gate_up_hot<false, 0, true>(q, t, b.gate.p, b.gate.exp_bytes, b.up.p,
                            b.up.exp_bytes, u.x, u.got_act, hits.data(), n, cs.M, EXPERTS, FF, K, 30.0f, tier, false,
                            true, 0, true), "forced gate");
                require(pd::launch_down_hot<false, 0, true>(q, t, b.down.p, b.down.exp_bytes, u.got_act, u.got_out,
                            hits.data(), n, EXPERTS, E, FF, tier, true, true), "forced down");
                exact_tail(q, "forced gate_up memcmp", u.ref_act, u.got_act, na);
                exact_tail(q, "forced down memcmp", u.ref_out, u.got_out, no);
                forced += 2;
            }
            // Public default path: one upload, down reuses it, 0-ULP; assert down8 boundary vs clamp.
            q.memset(u.got_act, 0xff, (na + kTail) * sizeof(float));
            q.memset(u.got_out, 0xff, (no + kTail) * sizeof(float));
            auto& c = pd::cache(q);
            const uint64_t up0 = c.upload_count, re0 = c.down_reuse_count;
            require(fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(
                        q, t, b.gate.p, b.gate.exp_bytes, b.up.p, b.up.exp_bytes, u.x, u.got_act,
                        hits.data(), n, cs.M, EXPERTS, FF, K, 30.0f), "pub gate");
            if (n == pd::kMaxDown8Hits) require(c.plans[c.last_slot].has_down8, "3072 has_down8");
            if (n == 4096) require(!c.plans[c.last_slot].has_down8, "4096 down8 clamp");
            require(fast::try_launch_dsv41_routed_hits_prefill_down_scale(
                        q, t, b.down.p, b.down.exp_bytes, u.got_act, u.got_out, hits.data(), n, EXPERTS, E, FF),
                    "pub down");
            require(c.upload_count == up0 + 1 && c.down_reuse_count == re0 + 1, "paired reuse");
            exact_tail(q, "public gate_up memcmp", u.ref_act, u.got_act, na);
            exact_tail(q, "public down memcmp", u.ref_out, u.got_out, no);
            pub += 2;
        }
        free_banks(q, b);
        std::printf("PARITY wtype=%s forced+public memcmp=0\n", ggml_type_name(t));
    }
    // Hybrid gate_up -> down blocks through the public path: 0-ULP and the expected single upload.
    for (auto [gt, dt] : kHybrids) {
        Banks bg = make_banks(q, gt, 0x9a10 + gt), bd = make_banks(q, dt, 0x9b20 + dt);
        const bool reuse = hybrid_reuses(gt, dt, true, true, true);
        for (const Case& cs : {Case{12, 0, 512}, Case{16, 0, 512}, Case{32, 0, 512}, Case{0, 512, 512}}) {
            const auto hits = make_hits(cs, 0x9c30 + gt * 7 + dt);
            const int n = int(hits.size());
            const size_t na = size_t(n) * FF, no = size_t(n) * E;
            q.memset(u.ref_act, 0xff, (na + kTail) * sizeof(float));
            q.memset(u.ref_out, 0xff, (no + kTail) * sizeof(float));
            ref_pair(q, gt, bg, dt, bd, u, hits, cs.M);
            q.memset(u.got_act, 0xff, (na + kTail) * sizeof(float));
            q.memset(u.got_out, 0xff, (no + kTail) * sizeof(float));
            auto& c = pd::cache(q);
            const uint64_t up0 = c.upload_count, re0 = c.down_reuse_count;
            require(fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(
                        q, gt, bg.gate.p, bg.gate.exp_bytes, bg.up.p, bg.up.exp_bytes, u.x, u.got_act,
                        hits.data(), n, cs.M, EXPERTS, FF, K, 30.0f), "hyb pub gate");
            require(fast::try_launch_dsv41_routed_hits_prefill_down_scale(
                        q, dt, bd.down.p, bd.down.exp_bytes, u.got_act, u.got_out, hits.data(), n, EXPERTS, E, FF),
                    "hyb pub down");
            require(reuse ? (c.upload_count == up0 + 1 && c.down_reuse_count == re0 + 1)
                          : (c.upload_count == up0 + 2 && c.down_reuse_count == re0), "hybrid upload count");
            exact_tail(q, "hybrid gate_up memcmp", u.ref_act, u.got_act, na);
            exact_tail(q, "hybrid down memcmp", u.ref_out, u.got_out, no);
            hyb += 2;
        }
        std::printf("PARITY hybrid gate=%s down=%s single_upload=%d memcmp=0\n", ggml_type_name(gt),
                    ggml_type_name(dt), int(reuse));
        free_banks(q, bg); free_banks(q, bd);
    }
    free_bufs(q, u);
    std::printf("PARITY_DONE forced=%d public=%d hybrid=%d failures=0\nW22K_MOE_PARITY_PASS\n", forced, pub, hyb);
}

template<class Fn>
double time_us(sycl::queue& q, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

// Cold-DRAM ABBA: A = W22K=0 (exact Wave-22J), B = the Wave-22K tier forced on (hot16, or hot12 for IQ2_S).
void run_abba(sycl::queue& q, int run_id) {
    const Bufs u = alloc_bufs(q, 0x22d00 + uint32_t(run_id), 512);
    int cells = 0;
    for (int ti = 0; ti < int(kTypes.size()); ++ti) {
        const uint32_t t = kTypes[size_t(ti)];
        const size_t sb = std::min(2 * EXPERTS * size_t(FF) * dsv41_hits_detail::hits_row_bytes(t, K),
                                   EXPERTS * size_t(E) * dsv41_hits_detail::hits_row_bytes(t, FF));
        const int slots = int(std::max<size_t>(2, (kRingBytes + sb - 1) / sb));
        std::vector<Banks> ring;
        for (int s = 0; s < slots; ++s) ring.push_back(make_banks(q, t, uint32_t(0x9600 + ti * 64 + s)));
        for (int tier : {H16, H12}) {
            if (tier == H12 && t != GGML_IQ2_S) continue;
            struct Work { const char* name; int hp, M; };
            const std::array<Work, 3> works{{{tier == H16 ? "hits16" : "hits12", tier, 512},
                                             {"zipf512_M512", 0, 512}, {"zipf512_M256", 0, 256}}};
            for (const Work& w : works) {
                const auto hits = w.hp ? fixed_hits(w.hp, w.M)
                                       : zipf_hits(512, w.M, uint32_t(0x5600 + ti * 13 + w.M + run_id));
                const int n = int(hits.size());
                const int reps = 3;
                for (auto pass : kPasses) {
                    const int hot_a = fast::prefill_w22j_hot_max(t, pass, true, true);
                    auto arm = [&](bool b_arm) {
                        for (int r = 0; r < reps; ++r) {
                            for (const Banks& b : ring) {
                                if (pass == fast::Pass::gate_up) {
                                    float* dst = b_arm ? u.got_act : u.ref_act;
                                    const bool ok = b_arm
                                        ? pd::launch_gate_up_hot<false, 0, true>(q, t, b.gate.p, b.gate.exp_bytes,
                                              b.up.p, b.up.exp_bytes, u.x, dst, hits.data(), n, w.M, EXPERTS, FF, K,
                                              30.0f, tier, false, true, 0, true)
                                        : pd::launch_gate_up_hot(q, t, b.gate.p, b.gate.exp_bytes, b.up.p,
                                              b.up.exp_bytes, u.x, dst, hits.data(), n, w.M, EXPERTS, FF, K, 30.0f,
                                              hot_a, false, true, 0, false);
                                    require(ok, "abba gate");
                                } else {
                                    float* dst = b_arm ? u.got_out : u.ref_out;
                                    const bool ok = b_arm
                                        ? pd::launch_down_hot<false, 0, true>(q, t, b.down.p, b.down.exp_bytes,
                                              u.ref_act, dst, hits.data(), n, EXPERTS, E, FF, tier, true, true)
                                        : pd::launch_down_hot(q, t, b.down.p, b.down.exp_bytes, u.ref_act, dst,
                                              hits.data(), n, EXPERTS, E, FF, hot_a, true, false);
                                    require(ok, "abba down");
                                }
                            }
                        }
                    };
                    arm(false); arm(true);
                    if (pass == fast::Pass::gate_up) exact(q, "abba gate", u.ref_act, u.got_act, size_t(n) * FF);
                    else exact(q, "abba down", u.ref_out, u.got_out, size_t(n) * E);
                    const double a1 = time_us(q, [&] { arm(false); });
                    const double b1 = time_us(q, [&] { arm(true); });
                    const double b2 = time_us(q, [&] { arm(true); });
                    const double a2 = time_us(q, [&] { arm(false); });
                    const double sp = (a1 + a2) / (b1 + b2);
                    std::printf("SPEEDUP run=%d wtype=%s pass=%s tier=%d work=%s hot_a=%d slots=%d ring_MiB=%.1f "
                                "A_us=%.1f B_us=%.1f SPEEDUP=%.4fx memcmp=0\n",
                                run_id, ggml_type_name(t), pass_name(pass), tier, w.name, hot_a, slots,
                                double(slots) * double(sb) / double(1ull << 20), (a1 + a2) * 0.5, (b1 + b2) * 0.5, sp);
                    std::fflush(stdout);
                    ++cells;
                }
            }
        }
        for (const Banks& b : ring) free_banks(q, b);
    }
    free_bufs(q, u);
    std::printf("ABBA_DONE run=%d cells=%d failures=0\n", run_id, cells);
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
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
    } catch (const std::exception& e) {
        std::printf("FAIL: %s (checks=%zu)\n", e.what(), g_checks);
        return 1;
    }
    return 0;
}
