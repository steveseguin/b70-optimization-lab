// Wave-33A. 0-ULP ESIMD routed-expert Lossless prefill of DeepSeek V4.1 (deepseek41_lossless_moe_pf_fast.hpp) against the
// grouped prefill kernels of deepseek41_lossless_hits_mr.hpp, on Card 4 only.
//
//   (no argument) | gate | abba
//   gate   plan checks, bit compare of both passes (5 data patterns, uniform and mixed group sizes, canary rows), argument
//          guards, rollback switch. Run once more with B70_DSV41_LL_MOE_PF_FAST=0 to see the environment switch decline.
//   abba   cold DRAM A/B/B/A over a >= 256 MiB weight ring, Zipf s = 0.5; A = hits_mr with its production tiers, B = new.
//
// -DW33A_FMT=0..3 (IQ2_XXS, IQ2_S, IQ3_XXS, IQ1_S) compiles one format: 8 new + 10 baseline (IQ2_S: 9) + 3 test
// kernels. Without it all four formats are in one object (8 + 39 + 3 kernels), which takes far longer to compile.
#include <cstdio>
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() {
    std::puts("SKIPPED: W33A_MOE_PF_FAST_GPU needs a B70 device build");
    return 0;
}
#else
#include "device.hpp"
#include "gguf.hpp"
#include "iquant_lut_cache.hpp"
#include "xe2_iquant_gguf.hpp"
#include "deepseek41_lossless_hits_mr.hpp"
#include "deepseek41_lossless_moe_pf_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace w33a {
using namespace b70;
namespace mr = b70::dsv41_lossless_hits_mr;
namespace pd = b70::dsv41_lossless_hits_mr::prefill_detail;
namespace llm = b70::dsv41_ll_moe_pf_fast;
using Hit = dsv41_ep::EpRankHit;

constexpr int FF = 2304, E = 5120, EXPERTS = 64, MAXM = 512, MAXHITS = 1536;
constexpr float LIMIT = 10.0f;
constexpr size_t kRingBytes = size_t(256) << 20;

size_t checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
        std::fflush(stdout);
    }
}
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline uint32_t hash3(uint32_t seed, uint32_t a, uint32_t b) { return mix32(seed ^ mix32(a ^ mix32(b + 0x9e3779b9u))); }

// Random blocks: every index and sign pattern is valid; the 2-byte scale is a finite half (mode 1 adds +-0, subnormals and
// scales up to 65504).
struct GenWeights33 {
    uint8_t* w;
    uint32_t seed, bb;
    int mode;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        uint8_t* blk = w + size_t(i) * bb;
        for (uint32_t j = 0; j < bb; j += 4) {
            const uint32_t r = hash3(seed, i, j + 1);
            for (uint32_t k = 0; k < 4 && j + k < bb; ++k) blk[j + k] = uint8_t(r >> (8 * k));
        }
        const uint32_t h = hash3(seed, i, 0);
        uint16_t d = uint16_t(0x1800u + (h & 0x7ffu));
        if (mode == 1) switch ((h >> 12) & 7u) {
            case 0: case 1: d = uint16_t(1u + (h & 0x3feu)); break;
            case 2: d = 0; break;
            case 5: case 6: d = uint16_t(0x7000u + (h & 0x3ffu)); break;
            case 7: d = 0x7bffu; break;
            default: break;
        }
        d = uint16_t(d | ((h >> 31) << 15));
        blk[0] = uint8_t(d); blk[1] = uint8_t(d >> 8);
    }
};
// 0 uniform [-2, 2); 1 subnormal / tiny / +-0; 2 large (clamped SwiGLU); 3 +-1, +-2^24, -0, negatives;
// 4 uniform with sparse Inf / -Inf / NaN, one kind per row.
struct GenX33 {
    float* x;
    uint32_t seed;
    int mode, pitch;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]), h = hash3(seed, i, 0x51u), sign = h & 0x80000000u, sel = (h >> 24) & 7u;
        float v = float(h >> 8) * 0x1p-22f - 2.0f;
        if (mode == 1)
            v = (sel & 3) == 0 ? sycl::bit_cast<float>(sign | (h & 0x007fffffu))
              : (sel & 3) == 1 ? sycl::bit_cast<float>(sign | ((1u + (h & 15u)) << 23) | (h & 0x7fffffu))
              : (sel & 3) == 2 ? sycl::bit_cast<float>(sign) : float(int32_t(h & 0xffffu) - 32768) * 0x1p-15f;
        else if (mode == 2)
            v = sycl::bit_cast<float>(sign | ((143u + (h & 7u)) << 23) | ((h >> 3) & 0x7fffffu));
        else if (mode == 3)
            v = sel == 0 ? 0x1p24f : sel == 1 ? -0x1p24f : sel == 2 ? 1.0f : sel == 3 ? -1.0f : sel == 4 ? -0.0f
                : -float(h & 0xffffu) * 0x1p-12f;
        else if (mode == 4 && hash3(seed, i, 0x77u) % 9001u < 3u) {
            const uint32_t kind = i / uint32_t(pitch) % 4;
            v = kind == 0 ? std::numeric_limits<float>::infinity() : kind == 1 ? -std::numeric_limits<float>::infinity()
              : kind == 2 ? sycl::bit_cast<float>(0x7fc00000u) : v;
        }
        x[i] = v;
    }
};
struct Diff33 {
    const uint32_t *a, *b;
    uint32_t* bad;
    size_t live;
    uint32_t fill;
    void operator()(sycl::id<1> i) const {
        if (b[i] != (i[0] < live ? a[i] : fill))
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*bad).fetch_add(1u);
    }
};

template <class T>
struct Dev {
    sycl::queue& q;
    T* p;
    size_t n;
    Dev(sycl::queue& queue, size_t count) : q(queue), p(sycl::aligned_alloc_device<T>(64, count, queue)), n(count) {
        require(p != nullptr, "device allocation");
    }
    ~Dev() {
        try { q.wait(); } catch (...) {}
        sycl::free(p, q);
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

// Values [0, live) equal the reference bit for bit, everything behind them still holds the fill.
uint32_t diff(sycl::queue& q, const float* a, const float* b, size_t live, size_t total, uint32_t fill) {
    static uint32_t* bad = sycl::malloc_device<uint32_t>(1, q);
    require(bad != nullptr, "device allocation");
    uint32_t n = 0;
    q.memset(bad, 0, sizeof(uint32_t));
    q.parallel_for(sycl::range<1>(total), Diff33{reinterpret_cast<const uint32_t*>(a), reinterpret_cast<const uint32_t*>(b),
                                                bad, live, fill});
    q.memcpy(&n, bad, sizeof(uint32_t)).wait_and_throw();
    return n;
}
void show_first(sycl::queue& q, const float* a, const float* b, size_t n, int pitch) {
    std::vector<uint32_t> ha(n), hb(n);
    q.memcpy(ha.data(), a, n * 4).wait_and_throw();
    q.memcpy(hb.data(), b, n * 4).wait_and_throw();
    size_t nan_only = 0;
    int shown = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ha[i] == hb[i]) continue;
        nan_only += (ha[i] & 0x7fffffffu) > 0x7f800000u && (hb[i] & 0x7fffffffu) > 0x7f800000u;
        if (shown++ < 4)
            std::printf("  hit=%zu row=%zu ref=%08x got=%08x\n", i / size_t(pitch), i % size_t(pitch), ha[i], hb[i]);
    }
    std::printf("  of these, both NaN with different payload: %zu\n", nan_only);
}

struct Banks {
    const uint8_t *w0, *w1;   // gate and up, or down and null
    size_t stride;
};

// The production tiers of hits_mr (all of its switches on), one format only: its public launchers instantiate six.
template <uint32_t T, bool GATE>
void launch_base(sycl::queue& q, const Banks& b, const float* x, float* y, const std::vector<Hit>& hits) {
    constexpr mr::Pass pass = GATE ? mr::Pass::gate_up : mr::Pass::down;
    const int n = int(hits.size());
    int hot = mr::prefill_w22k_hot_max(T, pass, true, true, true);
    if (!GATE && n > mr::prefill_detail::kMaxDown8Hits) hot = mr::kPrefillHot4Max;
    auto& c = pd::cache(q);
    std::lock_guard<std::mutex> lock(*c.mu);
    const size_t slot = (c.next_slot++) % pd::kRingSlots;
    pd::SlotPlan& plan = pd::upload_plan(c, q, slot, hits.data(), n, pd::hits_digest(hits.data(), n), hot);
    const auto* lut = iquant_detail::device_lut(q);
    require(lut != nullptr, "I-quant LUT");
    const uint16_t* packed = T == GGML_IQ1_S ? mr::detail::packed_iq1_lut(q) : nullptr;
    const size_t rb = llm::row_bytes(T, GATE ? E : FF);
    if constexpr (GATE)
        pd::launch_gate_buckets<T>(q, b.w0, b.stride, b.w1, b.stride, x, y, c, slot, plan, rb, LIMIT, lut, packed,
                                   c.ev_k[slot], true, true);
    else   // the gate_up view holds the groups of `hot`
        pd::launch_down_buckets<T>(q, b.w0, b.stride, x, y, c, slot, plan, plan.gate_up, rb, lut, packed, c.ev_k[slot],
                                   true, true);
}
template <uint32_t T, bool GATE>
bool launch_new(sycl::queue& q, const Banks& b, const float* x, float* y, const std::vector<Hit>& hits, int M,
                bool new_plan) {
    if (new_plan) {
        auto& c = llm::cache(q);
        std::lock_guard<std::mutex> lock(c.mu);
        c.last_groups = 0;
    }
    if constexpr (GATE)
        return llm::try_launch_gate_up(q, T, b.w0, b.stride, b.w1, b.stride, x, y, hits.data(), int(hits.size()), M, EXPERTS,
                                       FF, E, LIMIT);
    else
        return llm::try_launch_down(q, T, b.w0, b.stride, x, y, hits.data(), int(hits.size()), EXPERTS, E, FF);
}

// counts[i] hits for expert (i * 11 + 5) % 64, in shuffled order; tokens are distinct within an expert.
std::vector<Hit> make_hits(const std::vector<int>& counts, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Hit> hits;
    for (size_t i = 0; i < counts.size(); ++i)
        for (int j = 0, t0 = int(rng() % uint32_t(M)); j < counts[i]; ++j)
            hits.push_back(Hit{(t0 + j * 7) % M, j % 6, int((i * 11 + 5) % EXPERTS), 0.0f});
    std::shuffle(hits.begin(), hits.end(), rng);
    for (size_t i = 0; i < hits.size(); ++i) hits[i].weight = float(int(i % 7) - 3) * 0.03125f + 0.0625f;
    return hits;
}
// n hits, expert rank r drawn with probability ~ (r + 1)^-0.5.
std::vector<int> zipf_counts(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<double> cdf(size_t(EXPERTS), 0.0);
    double sum = 0.0;
    for (int r = 0; r < EXPERTS; ++r) cdf[size_t(r)] = sum += 1.0 / std::sqrt(double(r + 1));
    std::vector<int> counts(size_t(EXPERTS), 0);
    for (int i = 0; i < n; ++i) {
        const double u = double(rng()) / 4294967296.0 * sum;
        const auto it = std::upper_bound(cdf.begin(), cdf.end(), u);
        ++counts[size_t(std::min<std::ptrdiff_t>(it - cdf.begin(), EXPERTS - 1))];
    }
    return counts;
}

void plan_checks() {
    auto g = std::vector<llm::Group>(size_t(llm::kMaxGroups));
    auto h = std::vector<llm::Hit>(size_t(llm::kMaxHits));
    std::vector<std::vector<Hit>> cases;
    for (int n : {1, 8, 9, 12, 13, 16, 17, 24, 25, 33, 512}) cases.push_back(make_hits({n}, MAXM, uint32_t(n)));
    cases.push_back(make_hits(zipf_counts(512, 3), MAXM, 3));
    cases.push_back(make_hits(zipf_counts(4096, 4), MAXM, 4));
    for (const int cap : {llm::kMinGroupCap, llm::kMaxGroup})
    for (const auto& hits : cases) {
        const int n = int(hits.size()), ng = llm::build_plan(hits.data(), n, cap, g.data(), h.data());
        bool ok = ng >= 1 && ng <= llm::kMaxGroups;
        std::vector<int> seen(size_t(n), 0), last(size_t(EXPERTS), -1);
        uint32_t next = 0;
        for (int i = 0; ok && i < ng; ++i) {
            const auto& r = g[size_t(i)];
            const uint32_t expert = r.expert_first & 0xffffu, first = r.expert_first >> 16;
            ok = first == next && r.count >= 1 && r.count <= uint32_t(cap) && r.chunk < r.chunks &&
                 (r.chunk == 0 || (g[size_t(i - 1)].expert_first & 0xffffu) == expert);
            for (uint32_t k = first; ok && k < first + r.count; ++k) {
                const uint32_t src = h[k].token_slot >> 16;
                ok = src < uint32_t(n) && !seen[src]++ && uint32_t(hits[src].local_expert) == expert &&
                     uint32_t(hits[src].token_idx) == (h[k].token_slot & 0xffffu) && hits[src].weight == h[k].weight &&
                     int(src) > last[expert];
                if (ok) last[expert] = int(src);
            }
            next += r.count;
        }
        check(ok && next == uint32_t(n), "plan of " + std::to_string(n) + " hits, cap " + std::to_string(cap));
    }
}

// format_pass_enabled() decides per block without a ModeScope; Mode::on takes every supported pair.
void pair_checks() {
    const uint32_t formats[] = {GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ1_S};
    for (const uint32_t g : formats) {
        check(llm::supported_format(g), "supported_format " + std::string(ggml_type_name(g)));
        check(llm::gate_up_pass_enabled(g, g) == llm::format_pass_enabled(g, true),
              "gate_up_pass_enabled " + std::string(ggml_type_name(g)));
        check(llm::down_pass_enabled(g) == llm::format_pass_enabled(g, false),
              "down_pass_enabled " + std::string(ggml_type_name(g)));
        for (const uint32_t d : formats) {
            const std::string what = std::string(ggml_type_name(g)) + " + " + ggml_type_name(d);
            const bool want = llm::format_pass_enabled(g, true) && llm::format_pass_enabled(d, false);
            check(llm::supported_block(g, g, d) == want, "pair table " + what);
            llm::ModeScope on(llm::Mode::on);
            const uint32_t other = g == formats[0] ? formats[1] : formats[0];
            check(llm::supported_block(g, g, d) && !llm::supported_block(g, other, d), "pair Mode::on " + what);
        }
    }
    llm::ModeScope on(llm::Mode::on);
    check(llm::supported_block(GGML_IQ2_XS, GGML_IQ2_XS, GGML_IQ2_S), "pair of supported IQ2_XS gate + IQ2_S down");
    check(!llm::supported_format(GGML_IQ1_M) && !llm::supported_format(GGML_Q2_K),
          "unsupported formats rejected by supported_format");
    check(!llm::gate_up_pass_enabled(GGML_IQ1_M, GGML_IQ1_M) && !llm::down_pass_enabled(GGML_Q2_K),
          "unsupported formats rejected by pass_enabled helpers");
    check(!llm::supported_block(GGML_IQ1_M, GGML_IQ1_M, GGML_IQ2_S), "pair of an unsupported gate format (IQ1_M)");
    check(!llm::supported_block(GGML_IQ2_S, GGML_IQ2_S, GGML_Q2_K), "pair of an unsupported down format (Q2_K)");
}

template <uint32_t T, bool GATE>
struct Pass {
    static constexpr int ROWS = GATE ? FF : E, KD = GATE ? E : FF;
    static constexpr const char* name() { return GATE ? "gate_up" : "down"; }
    static std::string label() { return std::string(ggml_type_name(T)) + " " + name(); }
    static size_t stride() { return size_t(ROWS) * llm::row_bytes(T, KD); }
    static size_t bank() { return stride() * size_t(EXPERTS); }
    static void fill_weights(sycl::queue& q, uint8_t* w, size_t bytes, uint32_t seed, int mode) {
        const size_t bb = size_t(llm::block_bytes(T));
        q.parallel_for(sycl::range<1>(bytes / bb), GenWeights33{w, seed, uint32_t(bb), mode}).wait_and_throw();
    }

    static void gate(sycl::queue& q) {
        Dev<uint8_t> w(q, bank() * (GATE ? 2 : 1));
        const int in_rows = GATE ? MAXM : MAXHITS;
        Dev<float> x(q, size_t(in_rows) * KD), ref(q, size_t(MAXHITS + 1) * ROWS), got(q, size_t(MAXHITS + 1) * ROWS);
        const Banks b{w.p, GATE ? w.p + bank() : nullptr, stride()};
        struct Case { std::string name; std::vector<Hit> hits; int M; };
        std::vector<Case> cases;
        for (int C : {1, 4, 8, 12, 16, 24})
            cases.push_back({"C=" + std::to_string(C), make_hits(std::vector<int>(5, C), MAXM, uint32_t(C)), MAXM});
        std::vector<int> every;
        for (int c = 1; c <= 18; ++c) every.push_back(c);
        for (int c : {24, 31, 33, 40}) every.push_back(c);
        cases.push_back({"C=1..40", make_hits(every, 256, 99), 256});
        cases.push_back({"zipf512", make_hits(zipf_counts(512, 7), MAXM, 7), MAXM});
        cases.push_back({"one_expert", make_hits({MAXM}, MAXM, 8), MAXM});
        const size_t f0 = failures;
        size_t values = 0;
        for (int pattern = 0; pattern < 5; ++pattern) {
            fill_weights(q, w.p, w.n, 0x33a0u + uint32_t(pattern) * 2u + (GATE ? 1u : 0u), pattern == 1 || pattern == 2);
            q.parallel_for(sycl::range<1>(x.n), GenX33{x.p, 0x733u + uint32_t(pattern), pattern, KD}).wait_and_throw();
            for (const auto& c : cases) {
                const size_t live = c.hits.size() * size_t(ROWS);
                const uint32_t fa = 0xffffffffu, fb = 0x7f7f0000u + uint32_t(c.hits.size());
                q.fill(ref.p, sycl::bit_cast<float>(fa), ref.n);
                q.fill(got.p, sycl::bit_cast<float>(fb), got.n);
                launch_base<T, GATE>(q, b, x.p, ref.p, c.hits);
                const std::string what = label() + " pattern=" + std::to_string(pattern) + " " + c.name;
                check((launch_new<T, GATE>(q, b, x.p, got.p, c.hits, c.M, false)), what + " declined");
                q.wait_and_throw();
                const uint32_t bad = diff(q, ref.p, got.p, live, got.n, fb);
                values += live;
                check(bad == 0, what + " differing words=" + std::to_string(bad));
                if (bad) show_first(q, ref.p, got.p, live, ROWS);
            }
        }
        std::printf("GATE %-7s %-7s cases=%zu patterns=5 values=%zu failures=%zu\n", ggml_type_name(T), name(), cases.size(),
                    values, failures - f0);
        std::fflush(stdout);
    }

    static void abba(sycl::queue& q, int reps) {
        const size_t one = bank() * (GATE ? 2 : 1);
        const int ring = std::max(2, int((kRingBytes + one - 1) / one));
        Dev<uint8_t> w(q, one * size_t(ring));
        fill_weights(q, w.p, w.n, 0x5eedu, 0);
        Dev<float> x(q, size_t(MAXM) * KD), a(q, size_t(MAXM) * ROWS), b(q, size_t(MAXM) * ROWS);
        q.parallel_for(sycl::range<1>(x.n), GenX33{x.p, 0x911u, 0, KD}).wait_and_throw();
        for (int M : {256, 512})
            for (int n : {256, 512}) {
                const auto hits = make_hits(zipf_counts(n, uint32_t(M + n)), M, uint32_t(M * 3 + n));
                std::vector<int> per(size_t(EXPERTS), 0);
                for (const auto& h : hits) ++per[size_t(h.local_expert)];
                const int hot = *std::max_element(per.begin(), per.end());
                require(hot > llm::group_hits(T), "ABBA: the hot expert must span several groups");
                std::vector<double> ta, tb;
                const auto run = [&](bool fast, int slot, float* y) {
                    const uint8_t* p = w.p + one * size_t(slot % ring);
                    const Banks bk{p, GATE ? p + bank() : nullptr, stride()};
                    const auto t0 = std::chrono::steady_clock::now();
                    if (fast) require((launch_new<T, GATE>(q, bk, x.p, y, hits, M, true)), "ABBA: new kernel declined");
                    else launch_base<T, GATE>(q, bk, x.p, y, hits);
                    q.wait_and_throw();
                    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                };
                for (int s = 0; s < ring; ++s) { run(false, s, a.p); run(true, s, b.p); }   // warm-up, not recorded
                for (int r = 0, s = 0; r < reps; ++r, s += 4) {
                    ta.push_back(run(false, s, a.p));
                    tb.push_back(run(true, s + 1, b.p));
                    tb.push_back(run(true, s + 2, b.p));
                    ta.push_back(run(false, s + 3, a.p));
                }
                run(false, 0, a.p);
                run(true, 0, b.p);
                const uint32_t bad = diff(q, a.p, b.p, size_t(n) * ROWS, size_t(n) * ROWS, 0u);
                check(bad == 0, label() + " ABBA outputs differ");
                const auto median = [](std::vector<double> v) {
                    std::sort(v.begin(), v.end());
                    return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
                };
                const double ma = median(ta), mb = median(tb), flop = 2.0 * n * (GATE ? 2.0 : 1.0) * ROWS * KD;
                std::printf("ABBA %-7s %-7s M=%d hits=%d ring_MiB=%zu A_us=%.1f B_us=%.1f speedup=%.3fx A=%.2f B=%.2f TFLOP/s "
                            "diff=%u hot=%d\n", ggml_type_name(T), name(), M, n, w.n >> 20, ma, mb, ma / mb, flop / ma * 1e-6,
                            flop / mb * 1e-6, bad, hot);
                std::fflush(stdout);
            }
    }
};

// Every call here must be declined before anything is submitted, so small buffers are enough: the ranges are never read.
void guards(sycl::queue& q) {
    constexpr uint32_t T = GGML_IQ2_XXS;
    const size_t sg = size_t(FF) * llm::row_bytes(T, E), sd = size_t(E) * llm::row_bytes(T, FF);
    sycl::queue ooo(q.get_context(), q.get_device());
    // Addresses only: far enough apart that every full range is disjoint.
    const uintptr_t base = uintptr_t(1) << 40, step = uintptr_t(1) << 32;
    const auto* w = reinterpret_cast<const uint8_t*>(base);
    const auto* u = reinterpret_cast<const uint8_t*>(base + step);
    auto* x = reinterpret_cast<float*>(base + 2 * step);
    auto* y = reinterpret_cast<float*>(base + 3 * step);
    std::vector<Hit> good = make_hits({3, 5}, 64, 1);
    good[0].token_idx = 63;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();

    llm::ModeScope on(llm::Mode::on);
    check(llm::gate_up_ok(true, T, w, sg, u, sg, x, y, good.data(), 8, 64, 64, FF, E, LIMIT), "guard control gate_up");
    check(llm::down_ok(true, T, w, sd, x, y, good.data(), 8, 64, E, FF), "guard control down");
    const size_t sg_xs = size_t(FF) * llm::row_bytes(GGML_IQ2_XS, E);
    const size_t sd_xs = size_t(E) * llm::row_bytes(GGML_IQ2_XS, FF);
    check(llm::gate_up_ok(true, GGML_IQ2_XS, w, sg_xs, u, sg_xs, x, y, good.data(), 8, 64, 64, FF, E, LIMIT),
          "guard positive policy IQ2_XS gate_up (host-only, no submission)");
    check(llm::down_ok(true, GGML_IQ2_XS, w, sd_xs, x, y, good.data(), 8, 64, E, FF),
          "guard positive policy IQ2_XS down (host-only, no submission)");
    const auto gate = [&](const char* what, sycl::queue& qq, uint32_t t, const uint8_t* g, size_t gs, const uint8_t* up,
                          size_t us, const float* in, float* out, const Hit* h, int n, int M, int nl, int ff, int k, float lim) {
        check(!llm::try_launch_gate_up(qq, t, g, gs, up, us, in, out, h, n, M, nl, ff, k, lim),
              std::string("guard accepted gate_up: ") + what);
    };
    const auto down = [&](const char* what, sycl::queue& qq, uint32_t t, const uint8_t* d, size_t ds, const float* in,
                          float* out, const Hit* h, int n, int nl, int e, int ff) {
        check(!llm::try_launch_down(qq, t, d, ds, in, out, h, n, nl, e, ff), std::string("guard accepted down: ") + what);
    };
    const Hit* h = good.data();
    gate("out of order", ooo, T, w, sg, u, sg, x, y, h, 8, 64, 64, FF, E, LIMIT);
    // Only genuinely unsupported formats may enter this dummy-address refusal loop (IQ2_XS is supported since W34B1
    // and would pass format checks and submit dummy pointers to the GPU). Verify IQ2_XS policy purely on host instead.
    check(llm::supported_format(GGML_IQ2_XS) && llm::format_pass_enabled(GGML_IQ2_XS, true) &&
              llm::format_pass_enabled(GGML_IQ2_XS, false) && llm::gate_up_pass_enabled(GGML_IQ2_XS, GGML_IQ2_XS) &&
              llm::down_pass_enabled(GGML_IQ2_XS),
          "guard policy: IQ2_XS is supported and must never use dummy-address refusal");
    for (uint32_t t : {uint32_t(GGML_IQ1_M), uint32_t(GGML_Q2_K)}) {
        gate("format", q, t, w, sg * 4, u, sg * 4, x, y, h, 8, 64, 64, FF, E, LIMIT);
        down("format", q, t, w, sd * 4, x, y, h, 8, 64, E, FF);
    }
    gate("null gate", q, T, nullptr, sg, u, sg, x, y, h, 8, 64, 64, FF, E, LIMIT);
    gate("null up", q, T, w, sg, nullptr, sg, x, y, h, 8, 64, 64, FF, E, LIMIT);
    gate("null x", q, T, w, sg, u, sg, nullptr, y, h, 8, 64, 64, FF, E, LIMIT);
    gate("null out", q, T, w, sg, u, sg, x, nullptr, h, 8, 64, 64, FF, E, LIMIT);
    gate("null hits", q, T, w, sg, u, sg, x, y, nullptr, 8, 64, 64, FF, E, LIMIT);
    gate("weight alignment", q, T, w + 2, sg, u, sg, x, y, h, 8, 64, 64, FF, E, LIMIT);
    gate("short stride", q, T, w, sg - 4, u, sg, x, y, h, 8, 64, 64, FF, E, LIMIT);
    gate("odd stride", q, T, w, sg, u, sg + 2, x, y, h, 8, 64, 64, FF, E, LIMIT);
    gate("stride overflow", q, T, w, (std::numeric_limits<size_t>::max() / 64 + 4) & ~size_t(3), u, sg, x, y, h, 8, 64, 64,
         FF, E, LIMIT);
    gate("out in x", q, T, w, sg, u, sg, x, x + 64, h, 8, 64, 64, FF, E, LIMIT);
    gate("out in up", q, T, w, sg, u, sg, x, reinterpret_cast<float*>(base + step + 4096), h, 8, 64, 64, FF, E, LIMIT);
    for (int M : {-1, 0, 63, 513}) gate("M", q, T, w, sg, u, sg, x, y, h, 8, M, 64, FF, E, LIMIT);   // 63: a token is 63
    for (int n : {-1, 0, 4097}) gate("n_hits", q, T, w, sg, u, sg, x, y, h, n, 64, 64, FF, E, LIMIT);
    for (float lim : {0.0f, -1.0f, nan, inf}) gate("limit", q, T, w, sg, u, sg, x, y, h, 8, 64, 64, FF, E, lim);
    gate("experts", q, T, w, sg, u, sg, x, y, h, 8, 64, 32, FF, E, LIMIT);
    gate("FF", q, T, w, sg, u, sg, x, y, h, 8, 64, 64, 2048, E, LIMIT);
    gate("K", q, T, w, sg, u, sg, x, y, h, 8, 64, 64, FF, 4096, LIMIT);
    down("out of order", ooo, T, w, sd, x, y, h, 8, 64, E, FF);
    down("null down", q, T, nullptr, sd, x, y, h, 8, 64, E, FF);
    down("null act", q, T, w, sd, nullptr, y, h, 8, 64, E, FF);
    down("null out", q, T, w, sd, x, nullptr, h, 8, 64, E, FF);
    down("out in act", q, T, w, sd, x, x + 64, h, 8, 64, E, FF);
    down("short stride", q, T, w, sd - 4, x, y, h, 8, 64, E, FF);
    down("E", q, T, w, sd, x, y, h, 8, 64, 4096, FF);
    down("FF", q, T, w, sd, x, y, h, 8, 64, E, 2048);
    for (int kind = 0; kind < 4; ++kind) {
        auto bad = good;
        if (kind == 0) bad[3].token_idx = -1;
        if (kind == 1) bad[3].local_expert = 64;
        if (kind == 2) bad[3].local_expert = -1;
        if (kind == 3) bad[3].weight = nan;
        gate("hit", q, T, w, sg, u, sg, x, y, bad.data(), 8, 64, 64, FF, E, LIMIT);
        down("hit", q, T, w, sd, x, y, bad.data(), 8, 64, E, FF);
    }
    {
        llm::ModeScope off(llm::Mode::off);
        gate("mode off", q, T, w, sg, u, sg, x, y, h, 8, 64, 64, FF, E, LIMIT);
        down("mode off", q, T, w, sd, x, y, h, 8, 64, E, FF);
    }
    check(llm::enabled(), "ModeScope restore");
}

// The environment switch decides without a ModeScope: exactly "0" declines, anything else launches the passes that
// format_pass_enabled() keeps.
template <uint32_t T>
void rollback(sycl::queue& q) {
    const char* s = std::getenv("B70_DSV41_LL_MOE_PF_FAST");
    const bool want = !(s && std::strcmp(s, "0") == 0);
    using P = Pass<T, false>;
    Dev<uint8_t> w(q, P::bank());
    Dev<float> x(q, size_t(64) * FF), y(q, size_t(64) * E);
    P::fill_weights(q, w.p, w.n, 5u, 0);
    q.fill(x.p, 1.0f, x.n);
    const auto hits = make_hits({40, 8}, 64, 2);
    const bool launched = launch_new<T, false>(q, Banks{w.p, nullptr, P::stride()}, x.p, y.p, hits, 64, false);
    q.wait_and_throw();
    check(launched == (want && llm::format_pass_enabled(T, false)) && llm::env_enabled() == want, "environment switch");
    std::printf("ROLLBACK B70_DSV41_LL_MOE_PF_FAST=%s launched=%d\n", s ? s : "(unset)", int(launched));
}

// A down pass on the hits of the gate/up pass before it reuses the uploaded plan.
template <uint32_t T>
void plan_reuse(sycl::queue& q) {
    using G = Pass<T, true>;
    using D = Pass<T, false>;
    Dev<uint8_t> w(q, G::bank() * 2), wd(q, D::bank());
    Dev<float> x(q, size_t(MAXM) * E), act(q, size_t(48) * FF), y(q, size_t(48) * E);
    G::fill_weights(q, w.p, w.n, 6u, 0);
    D::fill_weights(q, wd.p, wd.n, 7u, 0);
    q.fill(x.p, 0.5f, x.n);
    const auto hits = make_hits({40, 8}, MAXM, 3);
    const auto &c = llm::cache(q);
    const uint64_t up0 = c.uploads, re0 = c.reuses;
    check((launch_new<T, true>(q, Banks{w.p, w.p + G::bank(), G::stride()}, x.p, act.p, hits, MAXM, true)), "reuse gate_up");
    check((launch_new<T, false>(q, Banks{wd.p, nullptr, D::stride()}, act.p, y.p, hits, MAXM, false)), "reuse down");
    q.wait_and_throw();
    check(c.uploads == up0 + 1 && c.reuses == re0 + 1, "one plan upload per block");
}

#ifdef W33A_FMT
static_assert(W33A_FMT >= 0 && W33A_FMT <= 3);
#define W33A_HAS(i) (W33A_FMT == (i))
#else
#define W33A_HAS(i) 1
#endif
template <class Fn>
void each_format(Fn fn) {
#if W33A_HAS(0)
    fn.template operator()<GGML_IQ2_XXS>();
#endif
#if W33A_HAS(1)
    fn.template operator()<GGML_IQ2_S>();
#endif
#if W33A_HAS(2)
    fn.template operator()<GGML_IQ3_XXS>();
#endif
#if W33A_HAS(3)
    fn.template operator()<GGML_IQ1_S>();
#endif
}
} // namespace w33a

int main(int argc, char** argv) {
    using namespace w33a;
    try {
        const std::string mode = argc > 1 ? argv[1] : "all";
        if (mode != "all" && mode != "gate" && mode != "abba") {
            std::puts("usage: [all|gate|abba]");
            return 2;
        }
        int reps = 8;
        if (const char* r = std::getenv("W33A_REPS"); r && *r) reps = std::clamp(std::atoi(r), 1, 1000);
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
        const auto dev = q.get_device();
        const std::string pci = dev.has(sycl::aspect::ext_intel_pci_address)
                                    ? dev.get_info<sycl::ext::intel::info::device::pci_address>() : std::string("?");
        std::printf("DEVICE %s pci=%s\n", dev.get_info<sycl::info::device::name>().c_str(), pci.c_str());
        if (pci != "0000:a3:00.0") {
            std::puts("FAIL: this test runs on Card 4 (0000:a3:00.0) only");
            return 2;
        }
        if (mode != "abba") {
            plan_checks();
            pair_checks();
            guards(q);
            each_format([&]<uint32_t T>() {
                rollback<T>(q);
                llm::ModeScope on(llm::Mode::on);
                plan_reuse<T>(q);
                Pass<T, true>::gate(q);
                Pass<T, false>::gate(q);
            });
        }
        if (mode != "gate") {
            llm::ModeScope on(llm::Mode::on);
            each_format([&]<uint32_t T>() {
                Pass<T, true>::abba(q, reps);
                Pass<T, false>::abba(q, reps);
            });
        }
        std::printf("W33A_MOE_PF_FAST_GPU %s checks=%zu failures=%zu\n", failures ? "FAIL" : "PASS", checks, failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
#endif
