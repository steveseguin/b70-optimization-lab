// Wave-22G Track A: 0-ULP hot8 (5..8 hits per group) lossless routed-MoE prefill bucket for
// DeepSeek-V4.1-Flash-1214 Unsloth I-quants (dsv41_lossless_hits_mr::prefill_detail).
//
//   (host-only, -DB70_SHARED_HOST_ONLY)  hot8 policy table / B70_DSV41_LOSSLESS_HITS_PF_HOT8 env
//                override / plan grouping checks (max=4 grouping == the shipped Wave-21Z split)
//   --gpu        Card 4 (0000:a3:00.0): per format, forced hot8 vs forced shipped max=4 vs public
//                policy path vs 36-hit reference oracle (and one-hit M=1 oracle) memcmp == 0
//   --gpu-abba --run=N   Card 4 cold-DRAM ring (>= 256 MiB distinct weights, >= 2 banks) A/B/B/A:
//                A = shipped max=4 prefill pass, B = hot8 pass, per (wtype, pass, M) with Zipf hits
//                at EP=6 density (M hits per rank over 64 local experts), M in {256, 512}.
// W22G_GATE_R / W22G_DOWN_R (default 0 = hot8_rows table) force hot8 rows per subgroup (screening builds).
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
#include <string>
#include <vector>

#ifndef W22G_GATE_R
#define W22G_GATE_R 0
#endif
#ifndef W22G_DOWN_R
#define W22G_DOWN_R 0
#endif

namespace {
using namespace b70;
namespace fast = b70::dsv41_lossless_hits_mr;
namespace pd = fast::prefill_detail;
using Hit = dsv41_ep::EpRankHit;

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

bool env_on(const char* name) {
    const char* s = std::getenv(name);
    return !(s && std::strcmp(s, "0") == 0);
}

constexpr std::array<uint32_t, 6> kTypes{GGML_IQ1_M, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS};
constexpr std::array<fast::Pass, 2> kPasses{fast::Pass::gate_up, fast::Pass::down};
constexpr int EXPERTS = 64;

[[maybe_unused]] const char* pass_name(fast::Pass p) { return p == fast::Pass::gate_up ? "gate_up" : "down"; }

// The Wave-21Z make_plan build_pass loop, copied verbatim, as the shipped-grouping oracle.
std::vector<std::array<int, 3>> shipped_groups(const std::vector<int>& sorted_experts, int hot_max) {
    std::vector<std::array<int, 3>> out;  // {expert, first, count}
    const int n_hits = int(sorted_experts.size());
    for (int first = 0; first < n_hits;) {
        const int expert = sorted_experts[size_t(first)];
        int end = first + 1;
        while (end < n_hits && sorted_experts[size_t(end)] == expert) ++end;
        int at = first;
        while (at < end) {
            const int remaining = end - at;
            int count = std::min(hot_max, remaining);
            if (remaining > hot_max && remaining - count < 5)
                count = std::min(hot_max, (remaining + 1) / 2);
            out.push_back({expert, at, count});
            at += count;
        }
        first = end;
    }
    return out;
}

std::vector<int> split_sizes(int n, int hot_max) {
    std::vector<int> v;
    pd::split_run(n, hot_max, [&](int, int count) { v.push_back(count); });
    return v;
}

// Zipf(s=0.5) over 64 local experts behind a seeded permutation: at M hits/rank the hottest
// expert carries ~7 % of the hits (12..35 at M=512), the average is M/64.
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
        const double r = u(rng);
        const int rank = int(std::lower_bound(cdf.begin(), cdf.end(), r) - cdf.begin());
        hits[size_t(i)] = Hit{int(rng() % uint32_t(M)), i % dsv41_ep::kTopK, perm[size_t(std::min(rank, EXPERTS - 1))],
                              float(int(i % 7) - 3) * 0.03125f + 0.375f};
    }
    return hits;
}

enum class Pattern { mixed, zipf, heavy, uniform, single };
[[maybe_unused]] const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::mixed: return "mixed";
        case Pattern::zipf: return "zipf";
        case Pattern::heavy: return "heavy";
        case Pattern::uniform: return "uniform";
        case Pattern::single: return "single";
    }
    return "?";
}

std::vector<Hit> make_hits(int n, int M, Pattern pattern, uint32_t seed) {
    if (pattern == Pattern::zipf) return zipf_hits(n, M, seed);
    std::vector<Hit> hits(static_cast<size_t>(n));
    std::mt19937 rng(seed);
    for (int i = 0; i < n; ++i) {
        int expert = 0;
        if (pattern == Pattern::uniform) expert = i % EXPERTS;
        else if (pattern == Pattern::single) expert = 7;
        else if (pattern == Pattern::heavy) {  // Wave-22A "zipf": 35 % on 4 experts, 35 % on 12 more
            const int r = int(rng() % 100);
            expert = r < 35 ? int(rng() % 4) : (r < 70 ? 4 + int(rng() % 12) : int(rng() % 64));
        } else expert = int(rng() & 63u);
        hits[size_t(i)] = Hit{(i * 5 + i / 3) % M, i % dsv41_ep::kTopK, expert,
                              float(int(i % 7) - 3) * 0.03125f + 0.375f};
    }
    if (pattern == Pattern::mixed && n > 1) hits[1] = hits[0];  // exact duplicate hit
    if (pattern == Pattern::mixed && n > 8) {
        hits[7].token_idx = hits[2].token_idx;
        hits[7].local_expert = hits[2].local_expert;
    }
    return hits;
}

void plan_checks(const std::vector<Hit>& hits, int gate_hot, bool want_down8) {
    const int n = int(hits.size());
    std::vector<uint8_t> slot(pd::kMetaBytes + 64, 0xcd);
    std::vector<uint16_t> order;
    std::vector<pd::Group> scratch;
    pd::SlotPlan plan;
    pd::build_plan(plan, slot.data(), hits.data(), n, gate_hot, want_down8, order, scratch);
    require(plan.gate_hot == gate_hot, "plan gate_hot");
    require(plan.has_down8 == (want_down8 && n <= pd::kMaxDown8Hits), "plan has_down8");
    require(plan.hit_offset == 2 * size_t(n) * sizeof(pd::Group), "hit offset");
    require(plan.bytes == size_t(plan.has_down8 ? 4 : 3) * size_t(n) * 8 && plan.bytes <= pd::kMetaBytes, "plan bytes");
    const auto* sorted = reinterpret_cast<const pd::Hit*>(slot.data() + plan.hit_offset);
    std::vector<int> experts(static_cast<size_t>(n));
    std::vector<int> seen(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        const int orig = sorted[i].hit_slot;
        require(orig >= 0 && orig < n && !seen[size_t(orig)]++, "sorted hit permutation");
        require(sorted[i].token_idx == uint16_t(hits[size_t(orig)].token_idx) &&
                std::bit_cast<uint32_t>(sorted[i].weight) == std::bit_cast<uint32_t>(hits[size_t(orig)].weight),
                "sorted hit payload");
        experts[size_t(i)] = hits[size_t(orig)].local_expert;
        if (i) {
            require(experts[size_t(i - 1)] <= experts[size_t(i)], "expert order");
            if (experts[size_t(i - 1)] == experts[size_t(i)])
                require(sorted[i - 1].hit_slot < sorted[i].hit_slot, "stable sort");
        }
    }
    auto check_view = [&](const pd::PassPlan& view, int hot_max) {
        const auto* g = reinterpret_cast<const pd::Group*>(slot.data() + view.group_offset);
        auto want = shipped_groups(experts, hot_max);
        require(view.n_groups == want.size(), "group count");
        std::vector<int> cover(static_cast<size_t>(n), 0);
        uint32_t at = 0;
        for (auto bucket : {pd::Bucket::hot, pd::Bucket::medium, pd::Bucket::single}) {
            const auto range = view.buckets[uint8_t(bucket)];
            require(range.first == at, "bucket order");
            for (uint32_t i = range.first; i < range.first + range.count; ++i) {
                require(pd::bucket_of(g[i].count) == bucket && g[i].count >= 1 && g[i].count <= hot_max, "bucket count");
                for (int c = 0; c < g[i].count; ++c) {
                    require(experts[size_t(g[i].first + c)] == g[i].local_expert, "group expert");
                    ++cover[size_t(g[i].first + c)];
                }
            }
            at += range.count;
        }
        require(at == view.n_groups, "bucket total");
        for (int v : cover) require(v == 1, "each hit in exactly one group");
        // Same groups as the shipped loop, bucket-stable order.
        std::vector<std::array<int, 3>> got;
        for (auto bucket : {pd::Bucket::hot, pd::Bucket::medium, pd::Bucket::single})
            for (const auto& w : want)
                if (pd::bucket_of(w[2]) == bucket) got.push_back(w);
        for (uint32_t i = 0; i < view.n_groups; ++i)
            require(g[i].local_expert == got[i][0] && g[i].first == got[i][1] && g[i].count == got[i][2],
                    "grouping differs from the shipped split");
    };
    check_view(plan.gate_up, gate_hot);
    check_view(plan.down, 4);
    if (plan.has_down8) {
        require(plan.down8.group_offset == 3 * size_t(n) * sizeof(pd::Group), "down8 offset");
        check_view(plan.down8, 8);
    }
}

void host_checks() {
    for (uint32_t t : kTypes) {
        for (auto p : kPasses) {
            const double s = fast::prefill_hot8_speedup(t, p);
            const bool el = fast::prefill_hot8_eligible(t, p);
            require(el == (s >= fast::kPrefillHot8Threshold), "eligible matches table");
            require(fast::prefill_hot_max(t, p, false) == 4, "env=0 forces max=4");
            require(fast::prefill_hot_max(t, p, true) == (el ? 8 : 4), "env=1 follows table");
            require(fast::prefill_hot_max(t, p) == fast::prefill_hot_max(t, p, env_on("B70_DSV41_LOSSLESS_HITS_PF_HOT8")),
                    "env override matches");
            if (el) require(fast::prefill_any_hot8(p), "any_hot8");
        }
    }
    for (uint32_t t : {GGML_Q2_K, GGML_Q4_K, GGML_IQ4_XS, GGML_Q8_0})
        for (auto p : kPasses) require(!fast::prefill_hot8_eligible(t, p) && fast::prefill_hot_max(t, p, true) == 4,
                                       "unsupported format stays max=4");
    require(fast::prefill_hot8_env_enabled() == env_on("B70_DSV41_LOSSLESS_HITS_PF_HOT8"), "env flag");
    require(fast::kPrefillHot8Threshold == 1.03, "threshold");

    using V = std::vector<int>;
    const std::array<std::pair<int, V>, 9> s4{{{1, {1}}, {2, {2}}, {4, {4}}, {5, {3, 2}}, {6, {3, 3}}, {7, {4, 3}},
                                               {8, {4, 4}}, {9, {4, 3, 2}}, {12, {4, 4, 4}}}};
    for (const auto& [n, want] : s4) require(split_sizes(n, 4) == want, "max=4 split");
    const std::array<std::pair<int, V>, 10> s8{{{1, {1}}, {4, {4}}, {5, {5}}, {8, {8}}, {9, {5, 4}}, {10, {5, 5}},
                                                {12, {6, 6}}, {13, {8, 5}}, {17, {8, 5, 4}}, {32, {8, 8, 8, 8}}}};
    for (const auto& [n, want] : s8) require(split_sizes(n, 8) == want, "max=8 split");
    for (int hm : {4, 8})
        for (int n = 1; n <= 80; ++n) {
            int sum = 0;
            for (int c : split_sizes(n, hm)) { require(c >= 1 && c <= hm, "split bound"); sum += c; }
            require(sum == n, "split sum");
        }
    int plans = 0;
    for (int n : {1, 9, 37, 256, 512, 1024, 3072, 3073, 4096}) {
        for (Pattern pat : {Pattern::mixed, Pattern::zipf, Pattern::heavy, Pattern::single}) {
            const auto hits = make_hits(n, 512, pat, uint32_t(0x22a0 + n * 7 + int(pat)));
            for (int gh : {4, 8})
                for (bool d8 : {false, true}) { plan_checks(hits, gh, d8); ++plans; }
        }
    }
    // The ABBA fixture must actually exercise hot groups at both M.
    for (int M : {256, 512}) {
        std::array<int, EXPERTS> cnt{};
        for (const auto& h : zipf_hits(M, M, 0x5a00u + uint32_t(M))) ++cnt[size_t(h.local_expert)];
        require(*std::max_element(cnt.begin(), cnt.end()) >= 12, "Zipf fixture has a hot expert");
    }
    std::printf("HOST plans=%d env_hot8=%d\n", plans, int(fast::prefill_hot8_env_enabled()));
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
constexpr int E = 5120, FF = 2304, K = 5120, MAXM = 512;
constexpr size_t kRingBytes = size_t(256) << 20;
constexpr int kMaxHits = fast::kMaxPrefillHits;
using Floats = std::vector<float>;

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

// Random block bytes with a sane per-block scale (IQ1_M keeps its scale in the sc nibbles).
struct GenBlocks {
    uint8_t* w;
    uint32_t type, block, seed, n_blocks;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const uint32_t bi = uint32_t(it.get_global_linear_id());
        if (bi >= n_blocks) return;
        uint8_t* b = w + size_t(bi) * block;
        for (uint32_t off = 0; off < block; ++off)
            b[off] = uint8_t(mix32(seed ^ (bi * 0x9e3779b9u) ^ (off * 0x85ebca6bu)) >> 7);
        const uint32_t h = mix32(seed + bi * 0x27d4eb2fu);
        if (type == GGML_IQ1_M) {
            const uint16_t scale = uint16_t(0x2800u + (h & 0x7ffu));
            for (int s = 0; s < 4; ++s) {
                uint16_t v = uint16_t(b[48 + 2 * s] | (uint16_t(b[49 + 2 * s]) << 8));
                v = uint16_t((v & 0x0fffu) | (((scale >> (4 * s)) & 15u) << 12));
                b[48 + 2 * s] = uint8_t(v);
                b[49 + 2 * s] = uint8_t(v >> 8);
            }
        } else {
            const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800u : 0x1800u) + (h & 0x7ffu));
            b[0] = uint8_t(scale);
            b[1] = uint8_t(scale >> 8);
        }
    }
};

struct Bank {
    uint8_t* p = nullptr;
    size_t stride = 0;
};
struct Banks {
    Bank gate, up, down;
};

size_t bank_bytes(uint32_t type, int rows, int cols) {
    return size_t(EXPERTS) * size_t(rows) * dsv41_hits_detail::hits_row_bytes(type, cols);
}

Bank make_bank(sycl::queue& q, uint32_t type, int rows, int cols, uint32_t seed) {
    const size_t block = dsv41_hits_detail::hits_block_bytes(type);
    const size_t stride = size_t(rows) * dsv41_hits_detail::hits_row_bytes(type, cols);
    auto* p = sycl::malloc_device<uint8_t>(EXPERTS * stride, q);
    require(p != nullptr, "bank allocation");
    const size_t n_blocks = EXPERTS * stride / block;
    q.parallel_for(sycl::nd_range<1>((n_blocks + 127) / 128 * 128, 128),
                   GenBlocks{p, type, uint32_t(block), seed, uint32_t(n_blocks)});
    return {p, stride};
}

Banks make_banks(sycl::queue& q, uint32_t type, uint32_t seed) {
    return {make_bank(q, type, FF, K, seed * 3 + 1), make_bank(q, type, FF, K, seed * 3 + 2),
            make_bank(q, type, E, FF, seed * 3 + 3)};
}

void free_banks(sycl::queue& q, Banks& b) {
    q.wait_and_throw();
    for (Bank* x : {&b.gate, &b.up, &b.down})
        if (x->p) sycl::free(x->p, q);
    b = {};
}

Dsv41HitPack36 slice_pack(const std::vector<Hit>& hits, int base, int count, bool token_zero = false) {
    Dsv41HitPack36 p{};
    for (int j = 0; j < count; ++j) {
        const auto& h = hits[size_t(base + j)];
        p.token_idx[j] = uint16_t(token_zero ? 0 : h.token_idx);
        p.local_expert[j] = uint16_t(h.local_expert);
        p.weight[j] = h.weight;
    }
    return p;
}

// Independent oracle: reference I-quant hit kernels over contiguous 36-hit slices.
void oracle36_gate(sycl::queue& q, uint32_t type, const Banks& b, const float* x, float* act,
                   const std::vector<Hit>& hits, int M) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        launch_dsv41_routed_hits_gate_up_clamp(q, type, b.gate.p, b.gate.stride, b.up.p, b.up.stride, x,
            act + size_t(base) * FF, slice_pack(hits, base, count), count, M, EXPERTS, FF, K, 30.0f, true, true);
    }
}

void oracle36_down(sycl::queue& q, uint32_t type, const Banks& b, const float* act, float* out,
                   const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        launch_dsv41_routed_hits_down_scale(q, type, b.down.p, b.down.stride, act + size_t(base) * FF,
            out + size_t(base) * E, slice_pack(hits, base, count), count, EXPERTS, E, FF, true, true);
    }
}

// M=1 oracle: every hit alone through the reference kernel with its token as the only row.
void oracle_m1(sycl::queue& q, uint32_t type, const Banks& b, const float* x, float* act, float* out,
               const float* act_in, const std::vector<Hit>& hits) {
    for (int i = 0; i < int(hits.size()); ++i) {
        const auto p = slice_pack(hits, i, 1, true);
        launch_dsv41_routed_hits_gate_up_clamp(q, type, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
            x + size_t(hits[size_t(i)].token_idx) * K, act + size_t(i) * FF, p, 1, 1, EXPERTS, FF, K, 30.0f, true, true);
        launch_dsv41_routed_hits_down_scale(q, type, b.down.p, b.down.stride, act_in + size_t(i) * FF,
            out + size_t(i) * E, p, 1, EXPERTS, E, FF, true, true);
    }
}

void gate_arm(sycl::queue& q, uint32_t type, const Banks& b, const float* x, float* act,
              const std::vector<Hit>& hits, int M, int hot) {
    const int n = int(hits.size());
    bool ok;
    if (hot == 0)
        ok = fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(q, type, b.gate.p, b.gate.stride,
            b.up.p, b.up.stride, x, act, hits.data(), n, M, EXPERTS, FF, K, 30.0f);
    else
        ok = pd::launch_gate_up_hot<true, W22G_GATE_R>(q, type, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
            x, act, hits.data(), n, M, EXPERTS, FF, K, 30.0f, hot, false);
    require(ok, "prefill gate_up declined");
}

void down_arm(sycl::queue& q, uint32_t type, const Banks& b, const float* act, float* out,
              const std::vector<Hit>& hits, int hot) {
    const int n = int(hits.size());
    bool ok;
    if (hot == 0)
        ok = fast::try_launch_dsv41_routed_hits_prefill_down_scale(q, type, b.down.p, b.down.stride,
            act, out, hits.data(), n, EXPERTS, E, FF);
    else
        ok = pd::launch_down_hot<true, W22G_DOWN_R>(q, type, b.down.p, b.down.stride, act, out, hits.data(), n,
            EXPERTS, E, FF, hot);
    require(ok, "prefill down declined");
}

void exact(sycl::queue& q, const char* label, const float* ref, const float* got, size_t n) {
    Floats a(n), b(n);
    q.memcpy(a.data(), ref, n * sizeof(float));
    q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i)
            if (std::memcmp(&a[i], &b[i], sizeof(float))) {
                std::fprintf(stderr, "%s idx=%zu ref=%08x got=%08x\n", label, i, std::bit_cast<uint32_t>(a[i]),
                             std::bit_cast<uint32_t>(b[i]));
                break;
            }
        throw std::runtime_error("0-ULP memcmp failed");
    }
}

struct Bufs {
    float *x, *ref_act, *got_act, *ref_out, *got_out;
};

uint32_t last_hot_groups(sycl::queue& q, bool down8) {
    const auto& c = pd::cache(q);
    const auto& plan = c.plans[c.last_slot];
    const auto& view = (down8 && plan.has_down8) ? plan.down8 : plan.gate_up;
    return view.buckets[uint8_t(pd::Bucket::hot)].count;
}

int parity_case(sycl::queue& q, uint32_t type, const Banks& b, const Bufs& u, const std::vector<Hit>& hits, int M,
                const char* pattern, bool m1) {
    const int n = int(hits.size());
    const size_t na = size_t(n) * FF, no = size_t(n) * E;
    oracle36_gate(q, type, b, u.x, u.ref_act, hits, M);
    oracle36_down(q, type, b, u.ref_act, u.ref_out, hits);
    int done = 0;
    uint32_t hot_gate = 0, hot_down = 0;
    for (int hot : {4, 8, 0}) {
        q.memset(u.got_act, 0xff, na * sizeof(float));
        gate_arm(q, type, b, u.x, u.got_act, hits, M, hot);
        if (hot == 8) hot_gate = last_hot_groups(q, false);
        if (hot == 4) require(last_hot_groups(q, false) == 0, "max=4 plan has hot groups");
        exact(q, "gate_up", u.ref_act, u.got_act, na);
        q.memset(u.got_out, 0xff, no * sizeof(float));
        down_arm(q, type, b, u.ref_act, u.got_out, hits, hot);
        if (hot == 8 && n <= pd::kMaxDown8Hits) hot_down = last_hot_groups(q, true);
        exact(q, "down", u.ref_out, u.got_out, no);
        done += 2;
    }
    // Paired public gate_up -> down must reuse the gate's single upload.
    auto& c = pd::cache(q);
    q.memset(u.got_act, 0xff, na * sizeof(float));
    gate_arm(q, type, b, u.x, u.got_act, hits, M, 0);
    require(c.plans[c.last_slot].gate_hot == fast::prefill_effective_hot_max(type, fast::Pass::gate_up),
            "public gate hot max");
    const uint64_t uploads = c.upload_count, reuses = c.down_reuse_count;
    q.memset(u.got_out, 0xff, no * sizeof(float));
    down_arm(q, type, b, u.got_act, u.got_out, hits, 0);
    require(c.upload_count == uploads && c.down_reuse_count == reuses + 1, "paired public down did not reuse the plan");
    exact(q, "paired gate_up", u.ref_act, u.got_act, na);
    exact(q, "paired down", u.ref_out, u.got_out, no);
    done += 2;
    if (m1) {
        q.memset(u.got_act, 0xff, na * sizeof(float));
        q.memset(u.got_out, 0xff, no * sizeof(float));
        oracle_m1(q, type, b, u.x, u.got_act, u.got_out, u.ref_act, hits);
        exact(q, "M=1 gate_up", u.ref_act, u.got_act, na);
        exact(q, "M=1 down", u.ref_out, u.got_out, no);
        done += 2;
    }
    std::printf("PARITY wtype=%s hits=%d M=%d pattern=%s hot8_groups_gate=%u hot8_groups_down=%u m1=%d "
                "arms=shipped4,hot8,public,paired memcmp=0\n", ggml_type_name(type), n, M, pattern, hot_gate, hot_down,
                int(m1));
    return done;
}

void check_device(const sycl::device& dev, size_t need) {
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    const size_t free_b = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    const char* affinity = std::getenv("ZE_AFFINITY_MASK");
    require(affinity && std::strcmp(affinity, "4") == 0, "ZE_AFFINITY_MASK=4 required");
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
            name.find("B70") != std::string::npos, "Card 4 B70 (0000:a3:00.0) required");
    require(free_b >= need, "not enough free VRAM on Card 4");
    std::printf("DEVICE name=%s pci=%s affinity=%s free_GiB=%.3f forced_rows=%d/%d\n", name.c_str(), pci.c_str(),
                affinity, double(free_b) / double(1ull << 30), W22G_GATE_R, W22G_DOWN_R);
}

Bufs alloc_bufs(DeviceContext& dev) {
    Bufs u{};
    u.x = dev.alloc_dev<float>(size_t(MAXM) * K);
    u.ref_act = dev.alloc_dev<float>(size_t(kMaxHits) * FF);
    u.got_act = dev.alloc_dev<float>(size_t(kMaxHits) * FF);
    u.ref_out = dev.alloc_dev<float>(size_t(kMaxHits) * E);
    u.got_out = dev.alloc_dev<float>(size_t(kMaxHits) * E);
    Floats hx(size_t(MAXM) * K);
    std::mt19937 rng(0x22900);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : hx) v = dist(rng);
    dev.q.memcpy(u.x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    return u;
}

void parity(DeviceContext& dev) {
    auto& q = dev.q;
    require(fast::prefill_hot8_env_enabled(), "B70_DSV41_LOSSLESS_HITS_PF_HOT8 must be enabled for parity");
    const Bufs u = alloc_bufs(dev);
    require(sycl::get_pointer_type(pd::cache(q).host_ring, dev.ctx) == sycl::usm::alloc::host, "pinned host ring");
    struct Case { int n, M; Pattern pattern; bool m1; };
    constexpr std::array<Case, 9> cases{{{37, 512, Pattern::mixed, false}, {256, 256, Pattern::zipf, false},
        {512, 512, Pattern::zipf, true}, {512, 512, Pattern::heavy, false}, {512, 512, Pattern::single, false},
        {512, 512, Pattern::uniform, false}, {1024, 512, Pattern::heavy, false}, {3072, 512, Pattern::zipf, false},
        {4096, 512, Pattern::heavy, false}}};
    int done = 0;
    for (int ti = 0; ti < int(kTypes.size()); ++ti) {
        const uint32_t type = kTypes[size_t(ti)];
        Banks b = make_banks(q, type, uint32_t(0x7100 + ti * 17));
        for (const Case& cs : cases)
            done += parity_case(q, type, b, u, make_hits(cs.n, cs.M, cs.pattern, uint32_t(0x2200 + ti * 1009 + cs.n)),
                                cs.M, pattern_name(cs.pattern), cs.m1);
        free_banks(q, b);
    }
    const int expected = int(kTypes.size()) * (int(cases.size()) * 8 + 2);
    std::printf("PARITY_DONE types=%zu cases=%zu memcmp=%d/%d failures=0\n", kTypes.size(), cases.size(), done, expected);
    require(done == expected, "parity coverage");
    std::puts("W22G_HOT8_GPU_PASS");
}

template<class Fn>
double timed_us(sycl::queue& q, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

constexpr int kReps = 3;  // ring sweeps per ABBA segment

void abba(DeviceContext& dev, int run) {
    auto& q = dev.q;
    const Bufs u = alloc_bufs(dev);
    int cells = 0;
    for (int ti = 0; ti < int(kTypes.size()); ++ti) {
        const uint32_t type = kTypes[size_t(ti)];
        const size_t gate_bytes = 2 * bank_bytes(type, FF, K), down_bytes = bank_bytes(type, E, FF);
        const int slots = int(std::max<size_t>(2, (kRingBytes + std::min(gate_bytes, down_bytes) - 1) /
                                                      std::min(gate_bytes, down_bytes)));
        std::vector<Banks> ring;
        for (int s = 0; s < slots; ++s) ring.push_back(make_banks(q, type, uint32_t(0x9100 + ti * 97 + s)));
        q.wait_and_throw();
        for (int M : {256, 512}) {
            const auto hits = zipf_hits(M, M, uint32_t(0x5a00 + M + ti * 131 + run * 7919));
            const int n = int(hits.size());
            const size_t na = size_t(n) * FF, no = size_t(n) * E;
            // Prove the timed fixture: hot8 == shipped max=4 on slot 0, both passes.
            gate_arm(q, type, ring[0], u.x, u.ref_act, hits, M, 4);
            gate_arm(q, type, ring[0], u.x, u.got_act, hits, M, 8);
            const uint32_t hot_gate = last_hot_groups(q, false);
            exact(q, "abba gate_up", u.ref_act, u.got_act, na);
            down_arm(q, type, ring[0], u.ref_act, u.ref_out, hits, 4);
            down_arm(q, type, ring[0], u.ref_act, u.got_out, hits, 8);
            const uint32_t hot_down = last_hot_groups(q, true);
            exact(q, "abba down", u.ref_out, u.got_out, no);
            for (auto pass : kPasses) {
                // A (max=4) writes the ref buffers and B (hot8) the got buffers, so after each arm's
                // last sweep both hold the same (last) ring slot's output and must match bitwise.
                // The down arms both read ref_act, which no down launch writes.
                auto sweep = [&](int hot) {
                    for (int r = 0; r < kReps; ++r)
                        for (const Banks& b : ring) {
                            if (pass == fast::Pass::gate_up)
                                gate_arm(q, type, b, u.x, hot == 4 ? u.ref_act : u.got_act, hits, M, hot);
                            else down_arm(q, type, b, u.ref_act, hot == 4 ? u.ref_out : u.got_out, hits, hot);
                        }
                };
                sweep(4);
                sweep(8);
                const double a1 = timed_us(q, [&] { sweep(4); }), b1 = timed_us(q, [&] { sweep(8); });
                const double b2 = timed_us(q, [&] { sweep(8); }), a2 = timed_us(q, [&] { sweep(4); });
                const double per = double(kReps * slots);
                const double a_us = (a1 + a2) / (2 * per), b_us = (b1 + b2) / (2 * per);
                if (pass == fast::Pass::gate_up) exact(q, "timed gate_up", u.ref_act, u.got_act, na);
                else exact(q, "timed down", u.ref_out, u.got_out, no);
                std::printf("SPEEDUP run=%d wtype=%s pass=%s M=%d hits=%d slots=%d reps=%d ring_MiB=%.0f "
                            "hot8_groups=%u A1_us=%.1f B1_us=%.1f B2_us=%.1f A2_us=%.1f A_us=%.3f B_us=%.3f "
                            "SPEEDUP=%.4fx mismatches=0\n", run, ggml_type_name(type), pass_name(pass), M, n, slots,
                            kReps, double((pass == fast::Pass::gate_up ? gate_bytes : down_bytes) * size_t(slots)) /
                            double(1 << 20), pass == fast::Pass::gate_up ? hot_gate : hot_down,
                            a1 / per, b1 / per, b2 / per, a2 / per, a_us, b_us, a_us / b_us);
                std::fflush(stdout);
                ++cells;
            }
        }
        for (auto p : kPasses)
            std::printf("POLICY wtype=%s pass=%s recorded=%.6f hot8=%d rows=%d\n", ggml_type_name(type), pass_name(p),
                        fast::prefill_hot8_speedup(type, p), int(fast::prefill_hot8_eligible(type, p)),
                        pd::hot8_rows(type, p));
        for (Banks& b : ring) free_banks(q, b);
    }
    std::printf("ABBA_DONE run=%d cells=%d failures=0\n", run, cells);
    require(cells == int(kTypes.size()) * 4, "ABBA coverage");
    std::puts("W22G_HOT8_ABBA_PASS");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)argc; (void)argv;
    host_checks();
    std::printf("CPU W22G hot8 host checks=%zu failures=0\n", checks);
    return 0;
#else
    if (argc == 1) {
        host_checks();
        std::printf("CPU W22G hot8 host checks=%zu failures=0\n", checks);
        return 0;
    }
    const std::string mode = argv[1];
    int run = 1;
    if (argc == 3 && std::sscanf(argv[2], "--run=%d", &run) != 1) throw std::invalid_argument("bad --run=N");
    if (!((mode == "--gpu" && argc == 2) || (mode == "--gpu-abba" && argc == 3 && run >= 1 && run <= 2)))
        throw std::invalid_argument("use --gpu or --gpu-abba --run=1|2");
    host_checks();
    const sycl::device device{sycl::gpu_selector_v};
    check_device(device, 6ull << 30);
    DeviceContext dev(device, 4);
    if (mode == "--gpu") parity(dev); else abba(dev, run);
    dev.q.wait_and_throw();
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
