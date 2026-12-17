// Wave-22A Track A: hybrid per-pass lossless routed-MoE prefill for blocks where one
// (or neither) pass is Wave-21Z prefill-eligible. Card 4 parity + two-process cold-DRAM ABBA.
//
// Arms for one routed-expert block (same in-order queue, same Zipf hits):
//   BASE   production Wave-21Z fallback (deepseek41_graph.hpp global_group_hits_ branch):
//          global grouped 36-hit slices, gate_up -> down per slice, slice-local ex_a rows,
//          out_slots scatter; MR kernels exactly where the decode table selects them.
//   PAIR   Wave-21Z pinned-USM prefill for both passes (one plan upload, down reuses it).
//   HYB_A  prefill gate_up over the hits listed in global-plan order, so ex_a row p holds the
//          hit at plan position p; then the global grouped sliced down reads each slice's
//          contiguous rows and scatters to out_slots. No kernel change, full cross-slice grouping.
//   HYB_B  contiguous 36-hit sliced gate_up (ex_a row = original hit) + prefill down.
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
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

#ifdef B70_SHARED_HOST_ONLY
static_assert(b70::GGML_IQ2_S != b70::GGML_IQ3_XXS && b70::GGML_IQ1_S != b70::GGML_IQ2_XXS);
void host_only_test() { std::puts("HOST_ONLY_SYNTAX_OK"); }
#else
using namespace b70;
namespace fast = b70::dsv41_lossless_hits_mr;

// The three one-pass-eligible UD-IQ2_XXS (1214) mixes plus the neither-pass-eligible mix.
struct Mix { uint32_t gate, down; char kind; };
constexpr std::array<Mix, 4> kMixes{{
    {GGML_IQ2_S, GGML_IQ3_XXS, 'A'},    // 10 blocks: gate_up eligible only
    {GGML_IQ1_S, GGML_IQ2_XXS, 'A'},    //  3 blocks: gate_up eligible only
    {GGML_IQ2_XXS, GGML_IQ2_S, 'B'},    // 10 blocks: down eligible only
    {GGML_IQ2_XXS, GGML_IQ3_XXS, 'N'},  //  5 blocks: neither pass individually eligible
}};
constexpr bool kind_matches(const Mix& m) {
    const bool gu = fast::prefill_eligible(m.gate, fast::Pass::gate_up);
    const bool dn = fast::prefill_eligible(m.down, fast::Pass::down);
    return m.kind == 'A' ? (gu && !dn) : (m.kind == 'B' ? (!gu && dn) : (!gu && !dn));
}
static_assert(kind_matches(kMixes[0]) && kind_matches(kMixes[1]) && kind_matches(kMixes[2]) &&
              kind_matches(kMixes[3]));
// B70_DSV41_LOSSLESS_HITS_MR_PF_HYBRID=0 restores the Wave-21Z both-pass rule for every mix here.
constexpr bool wave21z_rule(const Mix& m) { return fast::prefill_pair_eligible(m.gate, m.down, false); }
static_assert(!wave21z_rule(kMixes[0]) && !wave21z_rule(kMixes[1]) && !wave21z_rule(kMixes[2]) &&
              !wave21z_rule(kMixes[3]));

#ifndef B70_XE_LPG
namespace pd = fast::prefill_detail;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Hit = dsv41_ep::EpRankHit;
using Plan = dsv41_fast::Dsv41GlobalGroupedPlan;
constexpr int E = 5120, FF = 2304, K = 5120, M = 512, EXPERTS = 64;
constexpr int kMaxHits = dsv41_fast::kMaxGlobalHits;
static_assert(kMaxHits == 1536 && kMaxHits <= fast::kMaxPrefillHits);

struct Bank { const uint8_t* p; size_t stride; };
struct Banks { Bank gate, up, down; };

Bank make_bank(DeviceContext& dev, uint32_t type, int rows, int cols, uint32_t seed, Bytes& host) {
    const size_t rb = iquant_detail::row_bytes(type, cols), stride = rows * rb;
    host.resize(EXPERTS * stride);
    std::mt19937 rng(seed);
    for (auto& v : host) v = uint8_t(rng());
    const size_t block = iquant_detail::block_bytes(type);
    for (size_t off = 0; off < host.size(); off += block) {
        const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800 : 0x1800) + (rng() & 0x7ff));
        host[off] = uint8_t(scale);
        host[off + 1] = uint8_t(scale >> 8);
    }
    auto* p = dev.alloc_dev<uint8_t>(host.size());
    dev.q.memcpy(p, host.data(), host.size()).wait_and_throw();
    return {p, stride};
}

enum class Pattern { mixed, zipf, uniform, single };
const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::mixed: return "mixed";
        case Pattern::zipf: return "zipf";
        case Pattern::uniform: return "uniform";
        case Pattern::single: return "single";
    }
    return "unknown";
}

std::vector<Hit> make_hits(int n, Pattern pattern, uint32_t seed) {
    require(n >= 1 && n <= kMaxHits, "test hit count");
    std::vector<Hit> hits(static_cast<size_t>(n));
    std::mt19937 rng(seed);
    for (int i = 0; i < n; ++i) {
        int expert = 0;
        if (pattern == Pattern::uniform) expert = i % EXPERTS;
        else if (pattern == Pattern::single) expert = 7;
        else if (pattern == Pattern::zipf) {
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

// Production selects the Wave-21M MR kernel per pass from the decode table
// (deepseek41_graph.hpp lossless_hits_mr_speedup >= 1.05): IQ1_M, IQ1_S and IQ2_XS on both passes.
bool mr_decode(uint32_t type) { return type == GGML_IQ1_M || type == GGML_IQ1_S || type == GGML_IQ2_XS; }

void slice_gate(DeviceContext& dev, uint32_t type, const Banks& b, const float* x, float* act,
                const Dsv41HitPack36& p, int n) {
    if (mr_decode(type)) {
        require(fast::try_launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, b.gate.p, b.gate.stride,
            b.up.p, b.up.stride, x, act, p, n, M, EXPERTS, FF, K, 30.0f, true, true), "MR gate declined");
    } else {
        launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
            x, act, p, n, M, EXPERTS, FF, K, 30.0f, true, true);
    }
}

void slice_down(DeviceContext& dev, uint32_t type, const Banks& b, const float* act, float* out,
                const Dsv41HitPack36& p, int n, const uint16_t* out_slots, int out_rows) {
    if (mr_decode(type)) {
        require(fast::try_launch_dsv41_routed_hits_down_scale(dev.q, type, b.down.p, b.down.stride,
            act, out, p, n, EXPERTS, E, FF, true, true, out_slots, out_rows), "MR down declined");
    } else {
        launch_dsv41_routed_hits_down_scale(dev.q, type, b.down.p, b.down.stride, act, out, p, n,
            EXPERTS, E, FF, true, true, out_slots, out_rows);
    }
}

void pf_gate(DeviceContext& dev, uint32_t type, const Banks& b, const float* x, float* act,
             const Hit* hits, int n) {
    require(fast::try_launch_dsv41_routed_hits_prefill_gate_up_clamp(dev.q, type, b.gate.p, b.gate.stride,
        b.up.p, b.up.stride, x, act, hits, n, M, EXPERTS, FF, K, 30.0f), "prefill gate declined");
}

void pf_down(DeviceContext& dev, uint32_t type, const Banks& b, const float* act, float* out,
             const Hit* hits, int n) {
    require(fast::try_launch_dsv41_routed_hits_prefill_down_scale(dev.q, type, b.down.p, b.down.stride,
        act, out, hits, n, EXPERTS, E, FF), "prefill down declined");
}

// Independent oracle: reference I-quant kernels over contiguous slices (Wave-21Z parity reference).
void reference_block(DeviceContext& dev, const Mix& m, const Banks& b, const float* x, float* act, float* out,
                     const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    for (int base = 0; base < n; base += kDsv41HitPackMax) {
        const int count = std::min(n - base, kDsv41HitPackMax);
        const auto p = slice_pack(hits, base, count);
        launch_dsv41_routed_hits_gate_up_clamp(dev.q, m.gate, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
            x, act + size_t(base) * FF, p, count, M, EXPERTS, FF, K, 30.0f, true, true);
        launch_dsv41_routed_hits_down_scale(dev.q, m.down, b.down.p, b.down.stride,
            act + size_t(base) * FF, out + size_t(base) * E, p, count, EXPERTS, E, FF, true, true);
    }
}

struct Scratch {
    Plan plan;
    std::vector<Hit> perm;
    // Two equal copies at distinct addresses: alternating them keeps a standalone prefill down
    // from reusing an earlier call's device plan, as in production (upload cost always included).
    std::array<std::vector<Hit>, 2> alt;
    int alt_next = 0;
    void load(const std::vector<Hit>& hits) { alt[0] = hits; alt[1] = hits; }
};

const Hit* fresh_ptr(Scratch& s, const std::vector<Hit>& hits) {
    auto& v = s.alt[size_t(s.alt_next++ & 1)];
    require(v.size() == hits.size() && std::equal(v.begin(), v.end(), hits.begin(), [](const Hit& a, const Hit& b) {
        return a.token_idx == b.token_idx && a.local_expert == b.local_expert &&
               std::bit_cast<uint32_t>(a.weight) == std::bit_cast<uint32_t>(b.weight);
    }), "alternate hit copy is stale");
    return v.data();
}

enum class Arm { base, pair, hyb_a, hyb_b };
const char* arm_name(Arm a) {
    switch (a) {
        case Arm::base: return "BASE";
        case Arm::pair: return "PAIR";
        case Arm::hyb_a: return "HYB_A";
        case Arm::hyb_b: return "HYB_B";
    }
    return "?";
}

void run_arm(DeviceContext& dev, Arm arm, const Mix& m, const Banks& b, const float* x, float* act, float* out,
             const std::vector<Hit>& hits, Scratch& s) {
    const int n = int(hits.size());
    switch (arm) {
        case Arm::base: {
            require(dsv41_fast::build_global_grouped_moe_plan(hits.data(), n, M, EXPERTS, s.plan), "plan");
            for (int si = 0; si < s.plan.n_slices; ++si) {
                const auto& sl = s.plan.slices[size_t(si)];
                const auto p = sl.to_hit_pack();
                slice_gate(dev, m.gate, b, x, act, p, sl.n_hits);
                slice_down(dev, m.down, b, act, out, p, sl.n_hits, sl.out_slots, n);
            }
            return;
        }
        case Arm::pair:
            pf_gate(dev, m.gate, b, x, act, hits.data(), n);
            pf_down(dev, m.down, b, act, out, hits.data(), n);
            return;
        case Arm::hyb_a: {
            require(dsv41_fast::build_global_grouped_moe_plan(hits.data(), n, M, EXPERTS, s.plan), "plan");
            s.perm.clear();
            for (int si = 0; si < s.plan.n_slices; ++si) {
                const auto& sl = s.plan.slices[size_t(si)];
                for (int i = 0; i < sl.n_hits; ++i) s.perm.push_back(hits[sl.out_slots[i]]);
            }
            require(int(s.perm.size()) == n, "plan permutation size");
            pf_gate(dev, m.gate, b, x, act, s.perm.data(), n);
            int base = 0;
            for (int si = 0; si < s.plan.n_slices; ++si) {
                const auto& sl = s.plan.slices[size_t(si)];
                slice_down(dev, m.down, b, act + size_t(base) * FF, out, sl.to_hit_pack(), sl.n_hits,
                           sl.out_slots, n);
                base += sl.n_hits;
            }
            return;
        }
        case Arm::hyb_b:
            for (int base = 0; base < n; base += kDsv41HitPackMax) {
                const int count = std::min(n - base, kDsv41HitPackMax);
                slice_gate(dev, m.gate, b, x, act + size_t(base) * FF, slice_pack(hits, base, count), count);
            }
            pf_down(dev, m.down, b, act, out, fresh_ptr(s, hits), n);
            return;
    }
}

void exact(DeviceContext& dev, const char* label, const float* ref, const float* got, size_t n) {
    Floats a(n), b(n);
    dev.q.memcpy(a.data(), ref, n * sizeof(float));
    dev.q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) if (std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::fprintf(stderr, "%s idx=%zu ref=%08x got=%08x\n", label, i,
                std::bit_cast<uint32_t>(a[i]), std::bit_cast<uint32_t>(b[i]));
            break;
        }
        throw std::runtime_error("0-ULP memcmp failed");
    }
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
    dev.q.parallel_for(sycl::nd_range<1>(size_t(2) << 20, 128), FlushKernel{flush, bytes / sizeof(uint64_t)});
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

constexpr int kSegment = 4;  // cold launches averaged per ABBA segment

template<class A, class B>
std::array<double, 6> abba_time(DeviceContext& dev, uint64_t* flush, A&& a, B&& b) {
    auto segment = [&](bool use_b) {
        double sum = 0;
        for (int i = 0; i < kSegment; ++i) sum += use_b ? timed_cold(dev, flush, b) : timed_cold(dev, flush, a);
        return sum / kSegment;
    };
    const double a1 = segment(false), b1 = segment(true), b2 = segment(true), a2 = segment(false);
    return {a1, b1, b2, a2, (a1 + a2) / 2, (b1 + b2) / 2};
}

struct Bufs {
    float *x, *act_ref, *act_got, *out_ref, *out_got;
    uint64_t* flush;
};

int parity_mix(DeviceContext& dev, const Mix& m, const Banks& b, const Bufs& u, Scratch& s,
               const std::vector<Hit>& hits, const char* pattern) {
    const int n = int(hits.size());
    s.load(hits);
    reference_block(dev, m, b, u.x, u.act_ref, u.out_ref, hits);
    int checked = 0;
    for (Arm arm : {Arm::base, Arm::pair, Arm::hyb_a, Arm::hyb_b}) {
        // Poison every output row so a hit the arm never writes cannot pass the memcmp.
        dev.q.memset(u.out_got, 0xff, size_t(n) * E * sizeof(float));
        dev.q.memset(u.act_got, 0xff, size_t(n) * FF * sizeof(float));
        run_arm(dev, arm, m, b, u.x, u.act_got, u.out_got, hits, s);
        exact(dev, arm_name(arm), u.out_ref, u.out_got, size_t(n) * E);
        ++checked;
        std::printf("PARITY gate=%s down=%s arm=%s hits=%d M=512 pattern=%s memcmp=0\n",
            ggml_type_name(m.gate), ggml_type_name(m.down), arm_name(arm), n, pattern);
    }
    return checked;
}

void block_abba(DeviceContext& dev, int run, const Mix& m, const Banks& b, const Bufs& u, Scratch& s,
                const std::vector<Hit>& hits) {
    s.load(hits);
    for (Arm arm : {Arm::pair, Arm::hyb_a, Arm::hyb_b}) {
        auto base = [&] { run_arm(dev, Arm::base, m, b, u.x, u.act_ref, u.out_ref, hits, s); };
        auto cand = [&] { run_arm(dev, arm, m, b, u.x, u.act_got, u.out_got, hits, s); };
        const auto t = abba_time(dev, u.flush, base, cand);
        std::printf("BLOCK_ABBA run=%d kind=%c gate=%s down=%s arm=%s dist=zipf hits=%zu A1_us=%.3f B1_us=%.3f "
                    "B2_us=%.3f A2_us=%.3f base_us=%.3f fast_us=%.3f speedup=%.6fx cold_flush_MiB=256 "
                    "segment=%d\n",
            run, m.kind, ggml_type_name(m.gate), ggml_type_name(m.down), arm_name(arm), hits.size(),
            t[0], t[1], t[2], t[3], t[4], t[5], t[4] / t[5], kSegment);
        // Timed outputs must still be the oracle's bytes.
        exact(dev, "timed arm", u.out_ref, u.out_got, hits.size() * E);
    }
}

// No-regression screen for the enabled policy (PAIR) away from the 512-hit gate point.
void size_abba(DeviceContext& dev, int run, const Mix& m, const Banks& b, const Bufs& u, Scratch& s,
               const std::vector<Hit>& hits) {
    s.load(hits);
    reference_block(dev, m, b, u.x, u.act_ref, u.out_ref, hits);
    auto base = [&] { run_arm(dev, Arm::base, m, b, u.x, u.act_ref, u.out_ref, hits, s); };
    auto cand = [&] { run_arm(dev, Arm::pair, m, b, u.x, u.act_got, u.out_got, hits, s); };
    const auto t = abba_time(dev, u.flush, base, cand);
    exact(dev, "size arm", u.out_ref, u.out_got, hits.size() * E);
    std::printf("SIZE_ABBA run=%d kind=%c gate=%s down=%s arm=PAIR dist=zipf hits=%zu A1_us=%.3f B1_us=%.3f "
                "B2_us=%.3f A2_us=%.3f base_us=%.3f fast_us=%.3f speedup=%.6fx cold_flush_MiB=256 segment=%d\n",
        run, m.kind, ggml_type_name(m.gate), ggml_type_name(m.down), hits.size(),
        t[0], t[1], t[2], t[3], t[4], t[5], t[4] / t[5], kSegment);
}

// Per-pass decomposition: production sliced pass vs the single-launch prefill pass.
void pass_abba(DeviceContext& dev, int run, uint32_t type, bool gate_pass, const Banks& b, const Bufs& u,
               Scratch& s, const std::vector<Hit>& hits) {
    const int n = int(hits.size());
    s.load(hits);
    auto base = [&] {
        require(dsv41_fast::build_global_grouped_moe_plan(hits.data(), n, M, EXPERTS, s.plan), "plan");
        int off = 0;
        for (int si = 0; si < s.plan.n_slices; ++si) {
            const auto& sl = s.plan.slices[size_t(si)];
            const auto p = sl.to_hit_pack();
            if (gate_pass) slice_gate(dev, type, b, u.x, u.act_ref + size_t(off) * FF, p, sl.n_hits);
            else slice_down(dev, type, b, u.act_ref + size_t(off) * FF, u.out_ref, p, sl.n_hits, sl.out_slots, n);
            off += sl.n_hits;
        }
    };
    auto cand = [&] {
        if (gate_pass) pf_gate(dev, type, b, u.x, u.act_got, hits.data(), n);
        else pf_down(dev, type, b, u.act_ref, u.out_got, fresh_ptr(s, hits), n);
    };
    const auto t = abba_time(dev, u.flush, base, cand);
    std::printf("PASS_ABBA run=%d type=%s pass=%s dist=zipf hits=%d A1_us=%.3f B1_us=%.3f B2_us=%.3f "
                "A2_us=%.3f base_us=%.3f fast_us=%.3f speedup=%.6fx cold_flush_MiB=256 segment=%d\n",
        run, ggml_type_name(type), gate_pass ? "gate_up" : "down", n, t[0], t[1], t[2], t[3], t[4], t[5],
        t[4] / t[5], kSegment);
}

void gpu_tests(bool abba_only, int run) {
    const sycl::device device{sycl::gpu_selector_v};
    const auto pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:a3:00.0" &&
            device.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
            "expected Card 4 B70 (PCI 0000:a3:00.0)");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (6ull << 30), "low free VRAM");
    std::printf("Card 4 PCI %s WAVE_22A=1 run=%d abba_only=%d\n", pci.c_str(), run, int(abba_only));
    DeviceContext dev(device, 4);
    Bufs u{};
    u.x = dev.alloc_dev<float>(size_t(M) * K);
    u.act_ref = dev.alloc_dev<float>(size_t(kMaxHits) * FF);
    u.act_got = dev.alloc_dev<float>(size_t(kMaxHits) * FF);
    u.out_ref = dev.alloc_dev<float>(size_t(kMaxHits) * E);
    u.out_got = dev.alloc_dev<float>(size_t(kMaxHits) * E);
    u.flush = dev.alloc_dev<uint64_t>((size_t(256) << 20) / sizeof(uint64_t));
    dev.q.memset(u.flush, 0, size_t(256) << 20);
    Floats hx(size_t(M) * K);
    std::mt19937 input_rng(0x22a00);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& v : hx) v = dist(input_rng);
    dev.q.memcpy(u.x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    require(sycl::get_pointer_type(pd::cache(dev.q).host_ring, dev.ctx) == sycl::usm::alloc::host,
            "metadata host ring is not pinned host USM");

    auto s = std::make_unique<Scratch>();
    s->perm.reserve(kMaxHits);
    Bytes host;
    int parity = 0;
    for (int mi = 0; mi < int(kMixes.size()); ++mi) {
        const Mix& m = kMixes[size_t(mi)];
        // Production-shaped banks: gate/up [64, 2304, 5120] and down [64, 5120, 2304].
        const Banks b{make_bank(dev, m.gate, FF, K, 0x7100 + mi, host),
                      make_bank(dev, m.gate, FF, K, 0x7200 + mi, host),
                      make_bank(dev, m.down, E, FF, 0x7300 + mi, host)};
        if (!abba_only) {
            const std::array<std::pair<int, Pattern>, 8> cases{{
                {37, Pattern::mixed}, {64, Pattern::mixed}, {512, Pattern::zipf}, {512, Pattern::uniform},
                {512, Pattern::single}, {512, Pattern::mixed}, {1024, Pattern::zipf}, {1536, Pattern::zipf}}};
            for (const auto& [n, pattern] : cases)
                parity += parity_mix(dev, m, b, u, *s, make_hits(n, pattern, 0x2200 + mi * 1009 + n + int(pattern)),
                                     pattern_name(pattern));
        }
        // Every process (including the fresh ABBA-only one) proves the timed fixture first.
        // Each run uses its own Zipf draw, so a pass must hold across two hit patterns.
        const auto hits = make_hits(512, Pattern::zipf, 0x5200 + mi * 31 + run * 7919);
        parity += parity_mix(dev, m, b, u, *s, hits, "zipf");
        block_abba(dev, run, m, b, u, *s, hits);
        std::printf("POLICY run=%d kind=%c gate=%s down=%s recorded_speedup=%.6fx eligible=%d wave21z=%d "
                    "threshold=%.2f\n", run, m.kind, ggml_type_name(m.gate), ggml_type_name(m.down),
                    fast::prefill_pair_speedup(m.gate, m.down), int(fast::prefill_pair_eligible(m.gate, m.down, true)),
                    int(wave21z_rule(m)), fast::kPrefillPairThreshold);
        if (mi < 3) {
            pass_abba(dev, run, m.gate, true, b, u, *s, hits);
            pass_abba(dev, run, m.down, false, b, u, *s, hits);
        }
        for (int n : {64, 192, 1536})
            size_abba(dev, run, m, b, u, *s, make_hits(n, Pattern::zipf, 0x6200 + mi * 131 + n + run * 7919));
        dev.q.wait_and_throw();
    }
    const int expected = abba_only ? 16 : 144;
    std::printf("GPU 0-ULP memcmp==0: %d/%d failures=0\n", parity, expected);
    require(parity == expected, "GPU parity coverage count");
    std::puts("WAVE_22A_MEASURED");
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
