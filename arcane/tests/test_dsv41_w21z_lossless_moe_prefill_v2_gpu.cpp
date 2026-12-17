// Wave-21Z Track B: pinned/reused bucketed prefill parity, resources, async and sorted-live cold ABBA.
#ifdef B70_SHARED_HOST_ONLY
#include "gguf.hpp"
#else
#include "deepseek41_lossless_hits_mr.hpp"
#include "deepseek41_prefill_fast.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

#ifdef B70_SHARED_HOST_ONLY
static_assert(b70::GGML_IQ1_S != b70::GGML_IQ1_M && b70::GGML_IQ2_XXS != b70::GGML_IQ3_XXS);
void host_only_test() { std::puts("HOST_ONLY_SYNTAX_OK"); }
#else
using namespace b70;
namespace fast = b70::dsv41_lossless_hits_mr;
static_assert(!fast::prefill_eligible(GGML_Q2_K, fast::Pass::gate_up));
static_assert(fast::prefill_eligible(GGML_IQ1_S, fast::Pass::down) ==
              (fast::prefill_speedup(GGML_IQ1_S, fast::Pass::down) >= 1.05));
#ifndef B70_XE_LPG
namespace pd = fast::prefill_detail;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Hit = dsv41_ep::EpRankHit;
constexpr int E = 5120, FF = 2304, K = 5120, M = 512, EXPERTS = 64;
constexpr std::array<uint32_t, 6> types{
    GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS};
static_assert(fast::kMaxPrefillHits == 4096 && pd::kMetaBytes == 98304);

struct Bank { const uint8_t* p; size_t stride; };
struct Banks { Bank gate, up, down; };

Bank make_bank(DeviceContext& dev, uint32_t type, int rows, int cols, uint32_t seed, Bytes& host) {
    const size_t rb = iquant_detail::row_bytes(type, cols), stride = rows * rb;
    host.resize(EXPERTS * stride);
    std::mt19937 rng(seed);
    for (auto& v : host) v = uint8_t(rng());
    const size_t block = iquant_detail::block_bytes(type);
    for (size_t off = 0; off < host.size(); off += block) {
        if (type == GGML_IQ1_M) {
            const uint16_t scale = uint16_t(0x2800 + (rng() & 0x7ff));
            for (int s = 0; s < 4; ++s) {
                uint16_t v = uint16_t(host[off + 48 + 2 * s]) |
                             (uint16_t(host[off + 49 + 2 * s]) << 8);
                v = uint16_t((v & 0x0fffu) | (((scale >> (4 * s)) & 15u) << 12));
                host[off + 48 + 2 * s] = uint8_t(v);
                host[off + 49 + 2 * s] = uint8_t(v >> 8);
            }
        } else {
            const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800 : 0x1800) + (rng() & 0x7ff));
            host[off] = uint8_t(scale);
            host[off + 1] = uint8_t(scale >> 8);
        }
    }
    auto* p = dev.alloc_dev<uint8_t>(host.size());
    dev.q.memcpy(p, host.data(), host.size()).wait_and_throw();
    return {p, stride};
}

enum class Pattern { mixed, zipf, uniform, single, sparse };
const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::mixed: return "mixed";
        case Pattern::zipf: return "zipf";
        case Pattern::uniform: return "uniform";
        case Pattern::single: return "single";
        case Pattern::sparse: return "sparse";
    }
    return "unknown";
}

std::vector<Hit> make_hits(int n, Pattern pattern, uint32_t seed) {
    require(n >= 1 && n <= fast::kMaxPrefillHits, "test hit count");
    std::vector<Hit> hits(static_cast<size_t>(n));
    std::mt19937 rng(seed);
    for (int i = 0; i < n; ++i) {
        int expert = 0;
        if (pattern == Pattern::uniform) expert = i % EXPERTS;
        else if (pattern == Pattern::single) expert = 7;
        else if (pattern == Pattern::sparse) expert = (i * 37 + int(rng() & 7)) % EXPERTS;
        else if (pattern == Pattern::zipf) {
            const int r = int(rng() % 100);
            expert = r < 35 ? int(rng() % 4) : (r < 70 ? 4 + int(rng() % 12) : int(rng() % 64));
        } else expert = int(rng() & 63u);
        hits[size_t(i)] = Hit{(i * 5 + i / 3) % M, i % dsv41_ep::kTopK, expert,
                              float(int(i % 7) - 3) * 0.03125f + 0.375f};
    }
    if (pattern == Pattern::mixed && n > 1) hits[1] = hits[0];
    if (pattern == Pattern::mixed && n > 8) {
        hits[7].token_idx = hits[2].token_idx;
        hits[7].local_expert = hits[2].local_expert;
    }
    if (pattern == Pattern::zipf && n == 512) {
        std::array<int, EXPERTS> counts{};
        for (const auto& h : hits) ++counts[size_t(h.local_expert)];
        const auto has = [&](int lo, int hi) {
            return std::any_of(counts.begin(), counts.end(), [=](int c) { return c >= lo && c <= hi; });
        };
        require(has(1, 1) && has(2, 4) && has(5, 1000), "Zipf fixture lacks S/M/H buckets");
    }
    return hits;
}

Dsv41HitPack36 slice_pack(const std::vector<Hit>& hits, int base, int count) {
    Dsv41HitPack36 p{};
    for (int j = 0; j < count; ++j) {
        const auto& h = hits[size_t(base + j)];
        p.token_idx[j] = uint16_t(h.token_idx);
        p.local_expert[j] = uint16_t(h.local_expert);
        p.weight[j] = h.weight;
    }
    return p;
}

void reference_gate(DeviceContext& dev, uint32_t type, Bank gate, Bank up, const float* x, float* act,
                    const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        const auto p = slice_pack(hits, base, count);
        launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride, up.p, up.stride,
            x, act + size_t(base) * FF, p, count, M, EXPERTS, FF, K, 30.0f, true, true);
    }
}

void reference_down(DeviceContext& dev, uint32_t type, Bank down, const float* act, float* out,
                    const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        const auto p = slice_pack(hits, base, count);
        launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
            act + size_t(base) * FF, out + size_t(base) * E, p, count, EXPERTS, E, FF, true, true);
    }
}

bool mr_baseline(uint32_t type) {
    return type == GGML_IQ1_M || type == GGML_IQ1_S || type == GGML_IQ2_XS;
}

void sorted_gate_with_plan(DeviceContext& dev, uint32_t type, Bank gate, Bank up, const float* x, float* act,
                           const dsv41_fast::Dsv41GlobalGroupedPlan& plan) {
    int base = 0;
    for (int si = 0; si < plan.n_slices; ++si) {
        const auto& sl = plan.slices[size_t(si)];
        const auto p = sl.to_hit_pack();
        if (mr_baseline(type)) {
            require(fast::try_launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride,
                up.p, up.stride, x, act + size_t(base) * FF, p, sl.n_hits, M, EXPERTS, FF, K, 30.0f,
                true, true), "sorted MR baseline gate declined");
        } else {
            launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride, up.p, up.stride,
                x, act + size_t(base) * FF, p, sl.n_hits, M, EXPERTS, FF, K, 30.0f, true, true);
        }
        base += sl.n_hits;
    }
}

void sorted_down_with_plan(DeviceContext& dev, uint32_t type, Bank down, const float* act, float* out,
                           const dsv41_fast::Dsv41GlobalGroupedPlan& plan) {
    int base = 0;
    for (int si = 0; si < plan.n_slices; ++si) {
        const auto& sl = plan.slices[size_t(si)];
        const auto p = sl.to_hit_pack();
        if (mr_baseline(type)) {
            require(fast::try_launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
                act + size_t(base) * FF, out, p, sl.n_hits, EXPERTS, E, FF, true, true,
                sl.out_slots, plan.total_hits), "sorted MR baseline down declined");
        } else {
            launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
                act + size_t(base) * FF, out, p, sl.n_hits, EXPERTS, E, FF, true, true,
                sl.out_slots, plan.total_hits);
        }
        base += sl.n_hits;
    }
}

dsv41_fast::Dsv41GlobalGroupedPlan sorted_plan(const std::vector<Hit>& hits) {
    dsv41_fast::Dsv41GlobalGroupedPlan plan;
    require(dsv41_fast::build_global_grouped_moe_plan(hits.data(), int(hits.size()), M, EXPERTS, plan),
            "live sorted baseline plan rejected");
    return plan;
}

void baseline_gate(DeviceContext& dev, uint32_t type, Bank gate, Bank up, const float* x, float* act,
                   const std::vector<Hit>& hits) {
    const auto plan = sorted_plan(hits);
    sorted_gate_with_plan(dev, type, gate, up, x, act, plan);
}

void baseline_down(DeviceContext& dev, uint32_t type, Bank down, const float* act, float* out,
                   const std::vector<Hit>& hits) {
    const auto plan = sorted_plan(hits);
    sorted_down_with_plan(dev, type, down, act, out, plan);
}

void baseline_pair(DeviceContext& dev, uint32_t type, const Banks& b, const float* x, float* act, float* out,
                   const std::vector<Hit>& hits) {
    const auto plan = sorted_plan(hits);
    sorted_gate_with_plan(dev, type, b.gate, b.up, x, act, plan);
    sorted_down_with_plan(dev, type, b.down, act, out, plan);
}

void new_gate(DeviceContext& dev, uint32_t type, Bank gate, Bank up, const float* x, float* act,
              const std::vector<Hit>& hits) {
    require(fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, type, gate.p, gate.stride,
        up.p, up.stride, x, act, hits.data(), int(hits.size()), M, EXPERTS, FF, K, 30.0f),
        "prefill gate declined");
}

void new_down(DeviceContext& dev, uint32_t type, Bank down, const float* act, float* out,
              const std::vector<Hit>& hits) {
    require(fast::try_launch_dsv41_routed_hits_prefill_down_scale(dev.q, type, down.p, down.stride,
        act, out, hits.data(), int(hits.size()), EXPERTS, E, FF), "prefill down declined");
}

void exact(DeviceContext& dev, const char* label, const float* ref, const float* got, size_t n) {
    Floats a(n), b(n);
    dev.q.memcpy(a.data(), ref, n * sizeof(float));
    dev.q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) if (std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::fprintf(stderr, "%s idx=%zu ref=%08x got=%08x ref_f=%a got_f=%a\n", label, i,
                std::bit_cast<uint32_t>(a[i]), std::bit_cast<uint32_t>(b[i]), a[i], b[i]);
            break;
        }
        throw std::runtime_error("0-ULP memcmp failed");
    }
}

void invalid_inputs(DeviceContext& dev, const Banks& b, const float* x, float* act, float* out) {
    auto hits = make_hits(1, Pattern::mixed, 91);
    auto throws = [&](auto&& fn, const char* label) {
        bool caught = false;
        try { fn(); } catch (const std::invalid_argument&) { caught = true; }
        require(caught, label);
    };
    auto gate_call = [&](const Hit* h, int n, int m) {
        return fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, GGML_IQ1_S,
            b.gate.p, b.gate.stride, b.up.p, b.up.stride, x, act, h, n, m, EXPERTS, FF, K, 30.0f);
    };
    throws([&] { (void)gate_call(hits.data(), 0, M); }, "zero hits accepted");
    throws([&] { (void)gate_call(hits.data(), fast::kMaxPrefillHits + 1, M); }, "oversize hits accepted");
    throws([&] { (void)gate_call(hits.data(), 1, 0); }, "zero M accepted");
    throws([&] { (void)gate_call(nullptr, 1, M); }, "null hits accepted");
    auto bad = hits;
    bad[0].token_idx = M;
    throws([&] { (void)gate_call(bad.data(), 1, M); }, "bad token accepted");
    bad = hits;
    bad[0].local_expert = -1;
    throws([&] { (void)gate_call(bad.data(), 1, M); }, "bad expert accepted");
    bad = hits;
    bad[0].weight = std::numeric_limits<float>::quiet_NaN();
    throws([&] { (void)gate_call(bad.data(), 1, M); }, "NaN weight accepted");
    throws([&] {
        (void)fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, GGML_IQ1_S,
            b.gate.p, b.gate.stride, b.up.p, b.up.stride, x, act, hits.data(), 1, M, EXPERTS, FF, K, 0.0f);
    }, "zero clamp accepted");
    require(!fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, GGML_Q2_K,
        b.gate.p, b.gate.stride, b.up.p, b.up.stride, x, act, hits.data(), 1, M, EXPERTS, FF, K, 30.0f),
        "unsupported type accepted");
    require(!fast::try_launch_dsv41_routed_hits_prefill_down_scale(dev.q, GGML_IQ1_S,
        b.down.p, b.down.stride, act, out, hits.data(), 1, EXPERTS, E, FF - 256), "bad down shape accepted");
    sycl::queue unordered(dev.ctx, dev.dev);
    require(!fast::try_launch_dsv41_routed_hits_prefill_down_scale(unordered, GGML_IQ1_S,
        b.down.p, b.down.stride, act, out, hits.data(), 1, EXPERTS, E, FF), "out-of-order queue accepted");
    std::puts("INVALID_INPUTS rejected=8 declined=3 failures=0");
}

struct FlushKernel {
    uint64_t* p;
    size_t words;
    void operator()(sycl::nd_item<1> it) const {
        const size_t stride = it.get_global_range(0);
        for (size_t i = it.get_global_linear_id(); i < words; i += stride) p[i] += 0x9e3779b97f4a7c15ULL;
    }
};

void cold_flush(DeviceContext& dev, uint64_t* flush) {
    constexpr size_t bytes = size_t(256) << 20;
    constexpr size_t global = size_t(2) << 20;
    dev.q.parallel_for(sycl::nd_range<1>(global, 128), FlushKernel{flush, bytes / sizeof(uint64_t)});
}

template<class Launch>
double timed_cold(DeviceContext& dev, uint64_t* flush, Launch&& launch) {
    dev.q.wait_and_throw();
    cold_flush(dev, flush);
    dev.q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    launch();
    dev.q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

template<class A, class B>
std::array<double, 6> abba_time(DeviceContext& dev, uint64_t* flush, A&& a, B&& b) {
    auto segment = [&](bool use_b) {
        double sum = 0;
        for (int i = 0; i < 2; ++i) sum += use_b ? timed_cold(dev, flush, b) : timed_cold(dev, flush, a);
        return sum / 2;
    };
    const double a1 = segment(false), b1 = segment(true), b2 = segment(true), a2 = segment(false);
    const double base = (a1 + a2) / 2, candidate = (b1 + b2) / 2;
    return {a1, b1, b2, a2, base, candidate};
}

template<int MaxCnt, int R, fast::Pass P>
void launch_shape(DeviceContext& dev, uint32_t type, const Banks& b, const float* x,
                  float* out, const pd::Group* groups, const pd::Hit* hits, int n_groups, size_t rb) {
    const int rows = P == fast::Pass::gate_up ? FF : E;
    const pd::Layout layout(rb, rows, n_groups, R);
    fast::detail::dispatch_type(dev.q, type, [&]<uint32_t T>(const pd::DeviceLut* lut, const uint16_t* packed) {
        if constexpr (P == fast::Pass::gate_up) {
            fast::detail::launch_nd(dev.q, layout.jobs, pd::PrefillGateUpKernel<T, MaxCnt, R>{{},
                b.gate.p, b.up.p, b.gate.stride, b.up.stride, x, out, groups, hits, 30.0f,
                layout, lut, packed});
        } else {
            fast::detail::launch_nd(dev.q, layout.jobs, pd::PrefillDownKernel<T, MaxCnt, R>{{},
                b.down.p, b.down.stride, x, out, groups, hits, layout, lut, packed});
        }
    });
}

struct ShapeMeta {
    std::vector<Hit> hits;
    std::vector<pd::Group> groups;
    std::vector<pd::Hit> sorted;
};

ShapeMeta shape_meta(int count, int groups) {
    ShapeMeta m;
    const int n = count * groups;
    m.hits.reserve(n);
    m.groups.reserve(groups);
    m.sorted.reserve(n);
    for (int g = 0; g < groups; ++g) {
        m.groups.push_back(pd::Group{uint16_t(g % EXPERTS), uint16_t(g * count), uint8_t(count), {0, 0, 0}});
        for (int c = 0; c < count; ++c) {
            const int i = g * count + c;
            Hit h{(i * 5 + i / 3) % M, i % dsv41_ep::kTopK, g % EXPERTS,
                  float((i % 7) + 1) * 0.03125f};
            m.hits.push_back(h);
            m.sorted.push_back(pd::Hit{uint16_t(h.token_idx), uint16_t(i), h.weight});
        }
    }
    return m;
}

template<int ACount, int AR, int BCount, int BR, fast::Pass P>
void shape_compare(DeviceContext& dev, uint64_t* flush, uint32_t type, const Banks& b,
                   const float* x, float* ref_act, float* got_act, float* ref_out, float* got_out,
                   int bucket_count, int& parity) {
    auto meta = shape_meta(bucket_count, 128 / bucket_count);
    const int n = int(meta.hits.size());
    auto* groups = dev.alloc_dev<pd::Group>(meta.groups.size());
    auto* hits = dev.alloc_dev<pd::Hit>(meta.sorted.size());
    dev.q.memcpy(groups, meta.groups.data(), meta.groups.size() * sizeof(pd::Group));
    dev.q.memcpy(hits, meta.sorted.data(), meta.sorted.size() * sizeof(pd::Hit)).wait_and_throw();
    const int cols = P == fast::Pass::gate_up ? K : FF;
    const size_t rb = iquant_detail::row_bytes(type, cols);
    if constexpr (P == fast::Pass::gate_up) {
        reference_gate(dev, type, b.gate, b.up, x, ref_act, meta.hits);
        launch_shape<ACount, AR, P>(dev, type, b, x, got_act, groups, hits, int(meta.groups.size()), rb);
        exact(dev, "shape A gate", ref_act, got_act, size_t(n) * FF);
        ++parity;
        launch_shape<BCount, BR, P>(dev, type, b, x, got_act, groups, hits, int(meta.groups.size()), rb);
        exact(dev, "shape B gate", ref_act, got_act, size_t(n) * FF);
        ++parity;
    } else {
        reference_down(dev, type, b.down, ref_act, ref_out, meta.hits);
        launch_shape<ACount, AR, P>(dev, type, b, ref_act, got_out, groups, hits, int(meta.groups.size()), rb);
        exact(dev, "shape A down", ref_out, got_out, size_t(n) * E);
        ++parity;
        launch_shape<BCount, BR, P>(dev, type, b, ref_act, got_out, groups, hits, int(meta.groups.size()), rb);
        exact(dev, "shape B down", ref_out, got_out, size_t(n) * E);
        ++parity;
    }
    auto a = [&] {
        if constexpr (P == fast::Pass::gate_up)
            launch_shape<ACount, AR, P>(dev, type, b, x, got_act, groups, hits, int(meta.groups.size()), rb);
        else
            launch_shape<ACount, AR, P>(dev, type, b, ref_act, got_out, groups, hits, int(meta.groups.size()), rb);
    };
    auto candidate = [&] {
        if constexpr (P == fast::Pass::gate_up)
            launch_shape<BCount, BR, P>(dev, type, b, x, got_act, groups, hits, int(meta.groups.size()), rb);
        else
            launch_shape<BCount, BR, P>(dev, type, b, ref_act, got_out, groups, hits, int(meta.groups.size()), rb);
    };
    const auto t = abba_time(dev, flush, a, candidate);
    std::printf("SCREEN type=%s pass=%s bucket_count=%d A=%d,%d B=%d,%d A1_us=%.3f B1_us=%.3f "
                "B2_us=%.3f A2_us=%.3f A_us=%.3f B_us=%.3f B_speedup=%.4fx\n",
        ggml_type_name(type), P == fast::Pass::gate_up ? "gate_up" : "down", bucket_count,
        ACount, AR, BCount, BR, t[0], t[1], t[2], t[3], t[4], t[5], t[4] / t[5]);
}

void run_parity_case(DeviceContext& dev, uint32_t type, const Banks& b, const float* x,
                     float* ref_act, float* got_act, float* ref_out, float* got_out,
                     const std::vector<Hit>& hits, int& parity) {
    const int n = int(hits.size());
    reference_gate(dev, type, b.gate, b.up, x, ref_act, hits);
    reference_down(dev, type, b.down, ref_act, ref_out, hits);
    new_gate(dev, type, b.gate, b.up, x, got_act, hits);
    auto& c = pd::cache(dev.q);
    const uint64_t uploads = c.upload_count, reuses = c.down_reuse_count;
    new_down(dev, type, b.down, got_act, got_out, hits);
    require(c.upload_count == uploads && c.down_reuse_count == reuses + 1, "paired down did not reuse plan");
    exact(dev, "prefill gate_up", ref_act, got_act, size_t(n) * FF);
    ++parity;
    exact(dev, "prefill down", ref_out, got_out, size_t(n) * E);
    ++parity;
}

struct BusyKernel {
    uint64_t* p;
    void operator()(sycl::nd_item<1> it) const {
        uint64_t v = p[it.get_global_linear_id()] + 1;
        #pragma unroll 1
        for (int i = 0; i < 32768; ++i) v = v * 0x9e3779b185ebca87ULL + 0x27d4eb2f165667c5ULL;
        p[it.get_global_linear_id()] = v;
    }
};

void async_test(DeviceContext& dev, const Banks& b, const float* x, float* ref_act, float* got_act,
                float* ref_out, float* got_out, uint64_t* flush, const std::vector<Hit>& hits, int& parity) {
    dev.q.parallel_for(sycl::nd_range<1>(size_t(1) << 20, 128), BusyKernel{flush});
    auto& c = pd::cache(dev.q);
    const uint64_t uploads = c.upload_count, reuses = c.down_reuse_count;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 6; ++i) {
        new_gate(dev, GGML_IQ1_S, b.gate, b.up, x, got_act, hits);
        new_down(dev, GGML_IQ1_S, b.down, got_act, got_out, hits);
    }
    const double enqueue_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    require(enqueue_us < 3000.0, "blocking host enqueue: possible synchronous Level Zero drain");
    require(c.upload_count == uploads + 6 && c.down_reuse_count == reuses + 6,
            "async pairs did not use one upload plus one reuse each");
    std::printf("ASYNC pairs=6 api_launches=12 cpu_enqueue_us=%.3f limit_us=3000 uploads=6 reuses=6\n", enqueue_us);
    dev.q.wait_and_throw();
    reference_gate(dev, GGML_IQ1_S, b.gate, b.up, x, ref_act, hits);
    reference_down(dev, GGML_IQ1_S, b.down, ref_act, ref_out, hits);
    exact(dev, "async gate", ref_act, got_act, hits.size() * FF);
    ++parity;
    exact(dev, "async down", ref_out, got_out, hits.size() * E);
    ++parity;
}

void abba(DeviceContext& dev, uint64_t* flush, int run, Pattern pattern, fast::Pass pass, uint32_t type,
          const Banks& b, const float* x, float* ref_act, float* got_act, float* ref_out, float* got_out,
          const std::vector<Hit>& hits) {
    // Prepare the two equivalent activation layouts outside the measured region.
    baseline_gate(dev, type, b.gate, b.up, x, ref_act, hits);
    new_gate(dev, type, b.gate, b.up, x, got_act, hits);
    dev.q.wait_and_throw();
    auto alternate0 = hits, alternate1 = hits;
    int down_call = 0;
    auto baseline = [&] {
        if (pass == fast::Pass::gate_up) baseline_gate(dev, type, b.gate, b.up, x, ref_act, hits);
        else baseline_down(dev, type, b.down, ref_act, ref_out, hits);
    };
    auto candidate = [&] {
        if (pass == fast::Pass::gate_up) {
            new_gate(dev, type, b.gate, b.up, x, got_act, hits);
        } else {
            // Different pointers force the standalone cache-miss path. Plan and
            // upload cost are therefore included in every Down measurement.
            const auto& cold = (down_call++ & 1) ? alternate0 : alternate1;
            new_down(dev, type, b.down, got_act, got_out, cold);
        }
    };
    const auto t = abba_time(dev, flush, baseline, candidate);
    std::printf("ABBA run=%d dist=%s hits=%zu type=%s pass=%s A1_us=%.3f B1_us=%.3f B2_us=%.3f A2_us=%.3f "
                "base_us=%.3f fast_us=%.3f speedup=%.6fx cold_flush_MiB=256 plan_included=1 standalone_down=1\n",
        run, pattern_name(pattern), hits.size(), ggml_type_name(type),
        pass == fast::Pass::gate_up ? "gate_up" : "down", t[0], t[1], t[2], t[3], t[4], t[5], t[4] / t[5]);
}

void pair_abba(DeviceContext& dev, uint64_t* flush, int run, uint32_t type, const Banks& b, const float* x,
               float* ref_act, float* got_act, float* ref_out, float* got_out, const std::vector<Hit>& hits) {
    auto baseline = [&] { baseline_pair(dev, type, b, x, ref_act, ref_out, hits); };
    auto candidate = [&] {
        new_gate(dev, type, b.gate, b.up, x, got_act, hits);
        new_down(dev, type, b.down, got_act, got_out, hits);
    };
    const auto t = abba_time(dev, flush, baseline, candidate);
    std::printf("PAIR_ABBA run=%d dist=zipf hits=%zu type=%s A1_us=%.3f B1_us=%.3f B2_us=%.3f A2_us=%.3f "
                "base_us=%.3f fast_us=%.3f speedup=%.6fx cold_flush_MiB=256 plan_once=1 down_reuse=1\n",
        run, hits.size(), ggml_type_name(type), t[0], t[1], t[2], t[3], t[4], t[5], t[4] / t[5]);
}

void gpu_tests(bool abba_only, int run) {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
        device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
        device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (6ull << 30), "low free VRAM");
    std::printf("Card 5 PCI 0000:e3:00.0 WAVE_21Z=1 run=%d abba_only=%d\n", run, int(abba_only));
    DeviceContext dev(device, 5);
    auto* x = dev.alloc_dev<float>(M * K);
    auto* ref_act = dev.alloc_dev<float>(fast::kMaxPrefillHits * FF);
    auto* got_act = dev.alloc_dev<float>(fast::kMaxPrefillHits * FF);
    auto* ref_out = dev.alloc_dev<float>(fast::kMaxPrefillHits * E);
    auto* got_out = dev.alloc_dev<float>(fast::kMaxPrefillHits * E);
    auto* flush = dev.alloc_dev<uint64_t>((size_t(256) << 20) / sizeof(uint64_t));
    dev.q.memset(flush, 0, size_t(256) << 20);
    Floats hx(size_t(M) * K);
    std::mt19937 input_rng(0x21f00);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : hx) v = dist(input_rng);
    dev.q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    int parity = 0;
    Bytes host;
    std::array<Banks, types.size()> banks{};
    for (int ti = 0; ti < int(types.size()); ++ti) {
        const uint32_t type = types[size_t(ti)];
        banks[size_t(ti)] = Banks{
            make_bank(dev, type, FF, K, 0x7100 + ti, host),
            make_bank(dev, type, FF, K, 0x7200 + ti, host),
            make_bank(dev, type, E, FF, 0x7300 + ti, host)};
    }
    if (!abba_only) invalid_inputs(dev, banks[0], x, got_act, got_out);
    require(sycl::get_pointer_type(pd::cache(dev.q).host_ring, dev.ctx) == sycl::usm::alloc::host,
            "metadata host ring is not pinned host USM");

    for (int ti = 0; ti < int(types.size()); ++ti) {
        const uint32_t type = types[size_t(ti)];
        const Banks& b = banks[size_t(ti)];
        if (!abba_only) {
            const std::array<std::pair<int, Pattern>, 7> cases{{
                {37, Pattern::mixed}, {64, Pattern::mixed}, {512, Pattern::zipf},
                {512, Pattern::uniform}, {512, Pattern::single}, {512, Pattern::mixed},
                {1024, Pattern::zipf}}};
            for (const auto& [n, pattern] : cases) {
                const auto hits = make_hits(n, pattern, 0x2100 + ti * 1009 + n + int(pattern));
                run_parity_case(dev, type, b, x, ref_act, got_act, ref_out, got_out, hits, parity);
                std::printf("PARITY type=%s hits=%d M=512 pattern=%s buckets=H/M/S duplicates=%d memcmp=0\n",
                    ggml_type_name(type), n, pattern_name(pattern), int(pattern == Pattern::mixed));
            }
            auto hits = make_hits(512, Pattern::zipf, 0x8100 + ti);
            reference_gate(dev, type, b.gate, b.up, x, ref_act, hits);
            reference_down(dev, type, b.down, ref_act, ref_out, hits);
            auto cold = hits;
            auto& c = pd::cache(dev.q);
            uint64_t uploads = c.upload_count;
            new_down(dev, type, b.down, ref_act, got_out, cold);
            require(c.upload_count == uploads + 1, "standalone down cache miss did not upload a fresh plan");
            exact(dev, "standalone down", ref_out, got_out, hits.size() * E);
            ++parity;

            new_gate(dev, type, b.gate, b.up, x, got_act, hits);
            hits[3].weight += 0.125f;  // same pointer, changed contents: digest must reject reuse
            reference_down(dev, type, b.down, got_act, ref_out, hits);
            uploads = c.upload_count;
            new_down(dev, type, b.down, got_act, got_out, hits);
            require(c.upload_count == uploads + 1, "same-pointer mutation reused stale metadata");
            exact(dev, "digest-miss down", ref_out, got_out, hits.size() * E);
            ++parity;

            shape_compare<4, 2, 2, 2, fast::Pass::gate_up>(dev, flush, type, b, x,
                                                           ref_act, got_act, ref_out, got_out, 2, parity);
            shape_compare<4, 2, 2, 2, fast::Pass::down>(dev, flush, type, b, x,
                                                        ref_act, got_act, ref_out, got_out, 2, parity);
            shape_compare<4, 1, 4, 2, fast::Pass::gate_up>(dev, flush, type, b, x,
                                                           ref_act, got_act, ref_out, got_out, 4, parity);
            shape_compare<4, 1, 4, 2, fast::Pass::down>(dev, flush, type, b, x,
                                                        ref_act, got_act, ref_out, got_out, 4, parity);
            shape_compare<1, 4, 1, 8, fast::Pass::gate_up>(dev, flush, type, b, x,
                                                           ref_act, got_act, ref_out, got_out, 1, parity);
            shape_compare<1, 4, 1, 8, fast::Pass::down>(dev, flush, type, b, x,
                                                        ref_act, got_act, ref_out, got_out, 1, parity);
        }

        // Every process, including the fresh second ABBA process, proves the
        // candidate output before collecting timing rows.
        const auto check = make_hits(512, Pattern::zipf, 0x5100 + ti);
        run_parity_case(dev, type, b, x, ref_act, got_act, ref_out, got_out, check, parity);
        for (Pattern pattern : {Pattern::uniform, Pattern::sparse, Pattern::zipf}) {
            const int n = pattern == Pattern::sparse ? 64 : 512;
            const auto hits = make_hits(n, pattern, 0x6100 + ti * 17 + int(pattern));
            for (auto pass : {fast::Pass::gate_up, fast::Pass::down})
                abba(dev, flush, run, pattern, pass, type, b, x, ref_act, got_act, ref_out, got_out, hits);
        }
        pair_abba(dev, flush, run, type, b, x, ref_act, got_act, ref_out, got_out, check);
        for (auto pass : {fast::Pass::gate_up, fast::Pass::down}) {
            const double ratio = fast::prefill_speedup(type, pass);
            std::printf("POLICY run=%d type=%s pass=%s recorded_speedup=%.6fx eligible=%d threshold=1.05\n",
                run, ggml_type_name(type), pass == fast::Pass::gate_up ? "gate_up" : "down", ratio,
                int(fast::prefill_eligible(type, pass)));
        }
    }
    if (!abba_only) {
        async_test(dev, banks[0], x, ref_act, got_act, ref_out, got_out, flush,
                   make_hits(512, Pattern::zipf, 0x9100), parity);
        std::printf("GPU 0-ULP memcmp==0: %d/%d failures=0\n", parity, parity);
        require(parity == 182, "GPU coverage count");
    } else {
        std::printf("ABBA_PROCESS_PARITY %d/%d failures=0\n", parity, parity);
        require(parity == 12, "fresh ABBA process parity count");
    }
    std::puts("WAVE_21Z_MEASURED");
}
#endif // !B70_XE_LPG
#endif // !B70_SHARED_HOST_ONLY
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "host-only syntax executable takes no arguments");
    host_only_test();
#elif defined(B70_XE_LPG)
    (void)argv;
    require(argc == 1, "XE_LPG syntax executable takes no arguments");
    std::puts("XE_LPG_SYNTAX_OK");
#else
    bool abba_only = false;
    int run = 1;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--abba-only") == 0) abba_only = true;
        else if (std::sscanf(argv[i], "--run=%d", &run) == 1) {}
        else throw std::invalid_argument("unknown GPU test argument");
    }
    require(argc >= 2 && std::strcmp(argv[1], "--gpu") == 0 && (run == 1 || run == 2),
            "device execution requires --gpu [--abba-only] --run=1|2");
    gpu_tests(abba_only, run);
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
