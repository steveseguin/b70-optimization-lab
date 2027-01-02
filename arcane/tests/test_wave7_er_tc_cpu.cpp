// SPDX-License-Identifier: MIT-0
// arcane/tests/test_wave7_er_tc_cpu.cpp
//
// Wave 7 Track 7B: host-only tests for runtime/early_reduction_policy.hpp and
// runtime/twincore_cpu_expert.hpp. No SYCL, no GPU, no model files.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -I arcane/include arcane/tests/test_wave7_er_tc_cpu.cpp -o /tmp/test_wave7_er_tc_cpu
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -I arcane/include arcane/tests/test_wave7_er_tc_cpu.cpp -o /tmp/test_wave7_er_tc_cpu_asan
//
// Simulator checks exercise [MODEL_ASSUMPTION] inputs; they are not measurements.

#include "runtime/early_reduction_policy.hpp"
#include "runtime/twincore_cpu_expert.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <vector>

namespace er = b70::early_reduction;
namespace tc = b70::twincore;

static_assert(sizeof(er::CompletionWord) == 64u, "completion word must be exactly 64 bytes");
static_assert(er::kDefaultWddmSpinCapUs <= 50000.0);

namespace {

std::size_t g_checks = 0u;
std::size_t g_failures = 0u;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failures;                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kMinSub = std::numeric_limits<float>::denorm_min();
constexpr std::uint32_t kPoison32 = 0x7FC01234u;
constexpr std::uint64_t kPoison64 = 0x7FF8000012345678ull;

std::uint32_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }
std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }

void poison(std::vector<float>& v) { std::fill(v.begin(), v.end(), std::bit_cast<float>(kPoison32)); }
void poison(std::vector<double>& v) { std::fill(v.begin(), v.end(), std::bit_cast<double>(kPoison64)); }
bool poisoned(const std::vector<float>& v) {
    return std::all_of(v.begin(), v.end(), [](float f) { return bits(f) == kPoison32; });
}
bool poisoned(const std::vector<double>& v) {
    return std::all_of(v.begin(), v.end(), [](double d) { return bits(d) == kPoison64; });
}
template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](T x, T y) { return bits(x) == bits(y); });
}

struct Rng {
    std::uint32_t s;
    std::uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next() & 0xFFFFFFu) / 16777216.0f);
    }
    std::vector<float> vec(std::size_t n, float lo, float hi) {
        std::vector<float> v(n);
        for (float& f : v) f = uniform(lo, hi);
        return v;
    }
};

// 128-byte aligned, exactly sized allocation so ASan sees any overrun.
struct Slab {
    explicit Slab(std::size_t n)
        : size(n), p(static_cast<std::uint8_t*>(::operator new(n, std::align_val_t{128}))) {
        std::memset(p.get(), 0, n);
    }
    struct Del {
        void operator()(std::uint8_t* q) const { ::operator delete(q, std::align_val_t{128}); }
    };
    std::uint8_t* data() const { return p.get(); }
    std::size_t size;
    std::unique_ptr<std::uint8_t, Del> p;
};

/* ======================================================================
 * Early Reduction
 * ====================================================================== */
er::Config er_config(std::uint32_t ranks, std::uint32_t hidden, std::uint32_t cpu_experts) {
    er::Config c = er::default_config(ranks, hidden);
    c.num_cpu_experts = cpu_experts;
    c.num_total_experts = c.num_gpu_experts + cpu_experts;
    c.step_seq = 7u;
    c.layer_id = 3u;
    return c;
}

struct ErRun {
    explicit ErRun(const er::Config& c)
        : f64(c.hidden_dim), ranks(static_cast<std::size_t>(c.num_ranks) * c.hidden_dim) {
        poison(f64);
        poison(ranks);
    }
    er::Status run(const er::Config& c, const std::vector<float>& gpu, const std::vector<float>& cpu,
                   const std::uint32_t* perm = nullptr) {
        return er::run_early_reduction(&c, gpu.data(), cpu.data(), perm, f64.data(), ranks.data(), &cw, &diag);
    }
    bool untouched() const { return poisoned(f64) && poisoned(ranks); }
    std::vector<double> f64;
    std::vector<float> ranks;
    er::CompletionWord cw{};
    er::Diagnostics diag{};
};

void test_er_topology_sweep() {
    Rng rng{0xC0FFEE42u};
    for (std::uint32_t n : {2u, 4u, 6u}) {
        for (std::uint32_t h : {64u, 256u, 2048u}) {
            const std::uint32_t m = 12u;
            const er::Config c = er_config(n, h, m);
            const auto gpu = rng.vec(static_cast<std::size_t>(n) * h, -2.5f, 2.5f);
            const auto cpu = rng.vec(static_cast<std::size_t>(m) * h, -0.75f, 0.75f);
            ErRun r(c);
            CHECK(r.run(c, gpu, cpu) == er::Status::kOk);
            CHECK(r.diag.executed_mode == er::Mode::kEarlyReduction);

            // Independent plain-loop oracle written here, not in the header.
            const double k = n + m;
            const double u = std::ldexp(1.0, -24);
            const double gamma = k * u / (1.0 - k * u);
            std::vector<float> delta(h);
            bool exact = true, bounded = true;
            double max_ratio = 0.0;
            for (std::uint32_t i = 0; i < h; ++i) {
                float gf = 0.0f, cf = 0.0f;
                double gd = 0.0, cd = 0.0, l1 = 0.0;
                for (std::uint32_t q = 0; q < n; ++q) {
                    const float v = gpu[static_cast<std::size_t>(q) * h + i];
                    gf += v; gd += v; l1 += std::fabs(v);
                }
                for (std::uint32_t e = 0; e < m; ++e) {
                    const float v = cpu[static_cast<std::size_t>(e) * h + i];
                    cf += v; cd += v; l1 += std::fabs(v);
                }
                delta[i] = cf;
                exact = exact && bits(r.f64[i]) == bits(gd + cd);
                for (std::uint32_t q = 0; q < n; ++q) {
                    exact = exact && bits(r.ranks[static_cast<std::size_t>(q) * h + i]) == bits(gf + cf);
                }
                const double err = std::fabs(static_cast<double>(gf + cf) - (gd + cd));
                max_ratio = std::max(max_ratio, err / (gamma * l1));
                bounded = bounded && err <= gamma * l1;
            }
            CHECK(exact);
            CHECK(bounded);

            std::vector<float> s32(h);
            std::vector<double> s64(h);
            CHECK(er::reduce_serial_f32(&c, gpu.data(), cpu.data(), false, s32.data(), nullptr) == er::Status::kOk);
            CHECK(er::reduce_serial_f64(&c, gpu.data(), cpu.data(), false, s64.data(), nullptr) == er::Status::kOk);
            CHECK(std::memcmp(s32.data(), r.ranks.data(), h * sizeof(float)) == 0);
            CHECK(same_bits(s64, r.f64));

            // The published word validates against the delta it describes, and
            // the consumer path rebuilds the same rank outputs.
            CHECK(er::completion_validate(&c, &r.cw, delta.data()) == er::Status::kOk);
            er::Config gpu_only = c;
            gpu_only.num_cpu_experts = 0u;
            std::vector<float> ar(h), out(r.ranks.size());
            CHECK(er::reduce_serial_f32(&gpu_only, gpu.data(), nullptr, false, ar.data(), nullptr) == er::Status::kOk);
            CHECK(er::consume_and_combine_f32(&c, ar.data(), delta.data(), &r.cw, out.data()) == er::Status::kOk);
            CHECK(same_bits(out, r.ranks));
            er::DiffMetrics dm{};
            er::compare_f32_to_f64(r.ranks.data(), s64.data(), h, &dm);
            CHECK(dm.non_finite_mismatch_count == 0u);
            std::printf("  [er] N=%u H=%-4u fp32==serial fp64==oracle max_abs=%.2e err/gamma=%.3f\n",
                        n, h, dm.max_abs_err, max_ratio);
        }
    }
}

void test_er_rank_order_and_cancellation() {
    // 1e8 + 1 - 1e8 + 1: canonical order loses one unit, so order is observable.
    er::Config c = er_config(4u, 1u, 1u);
    const std::vector<float> gpu{1.0e8f, 1.0f, -1.0e8f, 1.0f};
    const std::vector<float> cpu{0.0f};
    const std::array<std::uint32_t, 4> cancel_first{0u, 2u, 1u, 3u};
    ErRun strict(c);
    CHECK(strict.run(c, gpu, cpu, cancel_first.data()) == er::Status::kOk);
    CHECK(strict.ranks[0] == 1.0f);
    CHECK(strict.f64[0] == 2.0);
    CHECK((strict.diag.flags & er::kFlagDetRankOrder) != 0u);
    c.strict_deterministic_order = false;
    ErRun loose(c);
    CHECK(loose.run(c, gpu, cpu, cancel_first.data()) == er::Status::kOk);
    CHECK(loose.ranks[0] == 2.0f);
    CHECK((loose.diag.flags & er::kFlagDetRankOrder) == 0u);

    // Every one of the 720 arrival orders gives the same bits on all 6 ranks.
    Rng rng{0x1234567u};
    const er::Config c6 = er_config(6u, 16u, 5u);
    auto g6 = rng.vec(6u * 16u, -1.0f, 1.0f);
    for (std::size_t i = 0; i < 16u; ++i) {
        g6[i] = 3.0e7f;
        g6[3u * 16u + i] = -3.0e7f;
    }
    const auto x6 = rng.vec(5u * 16u, -1.0f, 1.0f);
    ErRun base(c6);
    CHECK(base.run(c6, g6, x6) == er::Status::kOk);
    std::array<std::uint32_t, 6> perm{};
    std::iota(perm.begin(), perm.end(), 0u);
    bool identical = true;
    unsigned orders = 0u;
    do {
        ErRun r(c6);
        identical = identical && r.run(c6, g6, x6, perm.data()) == er::Status::kOk &&
                    same_bits(r.ranks, base.ranks) && same_bits(r.f64, base.f64) &&
                    std::memcmp(&r.cw, &base.cw, sizeof(r.cw)) == 0;
        ++orders;
    } while (std::next_permutation(perm.begin(), perm.end()));
    CHECK(identical && orders == 720u);
    std::printf("  [er] cancellation canonical=%.1f arrival-order=%.1f fp64=%.1f; %u arrival orders bit-identical\n",
                static_cast<double>(strict.ranks[0]), static_cast<double>(loose.ranks[0]), strict.f64[0], orders);

    ErRun bad(c6);
    perm = {0u, 1u, 2u, 3u, 4u, 4u};
    CHECK(bad.run(c6, g6, x6, perm.data()) == er::Status::kErrInvalidArg && bad.untouched());
    perm = {0u, 1u, 2u, 3u, 4u, 6u};
    CHECK(bad.run(c6, g6, x6, perm.data()) == er::Status::kErrInvalidArg && bad.untouched());
}

void test_er_denormals() {
    er::Config c = er_config(2u, 2u, 1u);
    const std::vector<float> gpu{kMinSub, -kMinSub, kMinSub, 1.0f};
    const std::vector<float> cpu{kMinSub, 0.0f};
    ErRun ieee(c);
    CHECK(ieee.run(c, gpu, cpu) == er::Status::kOk);
    CHECK(bits(ieee.ranks[0]) == 3u);
    CHECK(ieee.f64[0] == 3.0 * static_cast<double>(kMinSub));
    CHECK(ieee.diag.denormal_input_count == 4u && ieee.diag.denormal_output_count == 1u);
    CHECK((ieee.diag.flags & er::kFlagDenormalFlushed) == 0u);

    c.flush_subnormals_ftz = true;
    ErRun ftz(c);
    CHECK(ftz.run(c, gpu, cpu) == er::Status::kOk);
    CHECK(ftz.ranks[0] == 0.0f && ftz.ranks[1] == 1.0f && ftz.f64[0] == 0.0);
    CHECK((ftz.diag.flags & er::kFlagDenormalFlushed) != 0u && ftz.diag.denormal_output_count == 0u);

    // Normal inputs whose sum is subnormal are flushed too.
    const std::vector<float> g2{1.5f * FLT_MIN, 0.0f, -FLT_MIN, 0.0f};
    const std::vector<float> z(2u, 0.0f);
    ErRun mid(c);
    CHECK(mid.run(c, g2, z) == er::Status::kOk && mid.ranks[0] == 0.0f);
    c.flush_subnormals_ftz = false;
    ErRun mid_ieee(c);
    CHECK(mid_ieee.run(c, g2, z) == er::Status::kOk && mid_ieee.ranks[0] == 0.5f * FLT_MIN);
}

void test_er_fail_closed() {
    const er::Config c = er_config(4u, 8u, 3u);
    const std::vector<float> gpu(32u, 1.0f), cpu(24u, 0.5f);
    for (float v : {kNaN, kInf, -kInf}) {
        auto g = gpu;
        g[2u * 8u + 7u] = v;
        ErRun r(c);
        CHECK(r.run(c, g, cpu) == er::Status::kErrNonFinite && r.untouched());
        CHECK(r.diag.first_bad_source == 1 && r.diag.first_bad_id == 2 && r.diag.first_bad_idx == 7u);
        CHECK(r.cw.status == static_cast<std::int32_t>(er::Status::kErrNonFinite));
        auto x = cpu;
        x[1u * 8u + 7u] = v;
        ErRun r2(c);
        CHECK(r2.run(c, gpu, x) == er::Status::kErrNonFinite && r2.untouched());
        CHECK(r2.diag.first_bad_source == 2 && r2.diag.first_bad_id == 1);
        std::vector<float> s(8u);
        std::vector<double> d(8u);
        poison(s);
        poison(d);
        CHECK(er::reduce_serial_f32(&c, g.data(), cpu.data(), false, s.data(), nullptr) == er::Status::kErrNonFinite && poisoned(s));
        CHECK(er::reduce_serial_f64(&c, g.data(), cpu.data(), true, d.data(), nullptr) == er::Status::kErrNonFinite && poisoned(d));
    }

    // Finite inputs that overflow in the last column: GPU lane, CPU lane, combine.
    auto g = gpu;
    auto x = cpu;
    g[7] = g[15] = FLT_MAX;
    ErRun lane(c);
    CHECK(lane.run(c, g, cpu) == er::Status::kErrNonFinite && lane.untouched());
    x[7] = x[15] = FLT_MAX;
    ErRun lane2(c);
    CHECK(lane2.run(c, gpu, x) == er::Status::kErrNonFinite && lane2.untouched());
    g = gpu;
    x = cpu;
    g[7] = FLT_MAX;
    x[7] = FLT_MAX;
    ErRun comb(c);
    CHECK(comb.run(c, g, x) == er::Status::kErrNonFinite && comb.untouched());
    // The word published for a failed combine must not claim success.
    CHECK(comb.cw.status != static_cast<std::int32_t>(er::Status::kOk) && comb.cw.num_cpu_experts_done == 0u);
    CHECK(comb.diag.non_finite_count == 1u && comb.diag.first_bad_idx == 7u);

    // Overlapping buffers are rejected rather than read after being written.
    std::vector<float> shared = gpu;
    CHECK(er::run_early_reduction(&c, shared.data(), cpu.data(), nullptr, nullptr, shared.data(), nullptr, nullptr) ==
          er::Status::kErrInvalidArg);
    CHECK(shared == gpu);

    for (auto mutate : std::array<void (*)(er::Config&), 7>{
             [](er::Config& k) { k.num_ranks = 0u; }, [](er::Config& k) { k.num_ranks = er::kMaxRanks + 1u; },
             [](er::Config& k) { k.hidden_dim = 0u; }, [](er::Config& k) { k.hidden_dim = er::kMaxHidden + 1u; },
             [](er::Config& k) { k.batch_size = 0u; }, [](er::Config& k) { k.wddm_spin_cap_us = 50000.1; },
             [](er::Config& k) { k.wddm_spin_cap_us = std::numeric_limits<double>::quiet_NaN(); }}) {
        er::Config bad = c;
        mutate(bad);
        ErRun r(c);
        CHECK(r.run(bad, gpu, cpu) == er::Status::kErrInvalidArg && r.untouched());
    }
    ErRun r(c);
    CHECK(er::run_early_reduction(&c, nullptr, cpu.data(), nullptr, r.f64.data(), r.ranks.data(), &r.cw, &r.diag) ==
          er::Status::kErrInvalidArg && r.untouched());
}

void test_er_completion_word() {
    const er::Config c = er_config(4u, 16u, 3u);
    std::vector<float> delta(16u, 1.0f);
    const std::vector<float> ar(16u, 2.0f);
    er::CompletionWord cw{};
    CHECK(er::completion_pack(&c, delta.data(), er::kFlagHasCpuDelta, 0, &cw) == er::Status::kOk);
    CHECK(cw.magic == er::kCompletionWordMagic && cw.rank_mask == 0xFu && cw.num_cpu_experts_done == 3u);
    CHECK(er::completion_validate(&c, &cw, delta.data()) == er::Status::kOk);
    CHECK(er::completion_validate(&c, &cw, nullptr) == er::Status::kErrInvalidArg);

    struct Case {
        void (*mutate)(er::CompletionWord&);
        er::Status want;
    };
    const Case cases[] = {
        {[](er::CompletionWord& w) { w.magic ^= 1u; }, er::Status::kErrBadMagic},
        {[](er::CompletionWord& w) { w.version = 2u; }, er::Status::kErrBadVersion},
        {[](er::CompletionWord& w) { ++w.step_seq; }, er::Status::kErrBadSeq},
        {[](er::CompletionWord& w) { ++w.layer_id; }, er::Status::kErrBadSeq},
        {[](er::CompletionWord& w) { w.rank_mask = 0x7u; }, er::Status::kErrBadRankMask},
        {[](er::CompletionWord& w) { ++w.hidden_dim; }, er::Status::kErrBadHidden},
        {[](er::CompletionWord& w) { w.flags |= er::kFlagSpinTimeout; }, er::Status::kErrSpinTimeout},
        {[](er::CompletionWord& w) { w.flags |= er::kFlagNanGuardTrip; }, er::Status::kErrNonFinite},
        {[](er::CompletionWord& w) { w.status = -2; }, er::Status::kErrCwStatus},
        {[](er::CompletionWord& w) { --w.num_cpu_experts_done; }, er::Status::kErrInvalidArg},
        {[](er::CompletionWord& w) { w.payload_fnv1a64 ^= 1u; }, er::Status::kErrBadDigest},
    };
    for (const Case& k : cases) {
        er::CompletionWord bad = cw;
        k.mutate(bad);
        std::vector<float> out(64u);
        poison(out);
        CHECK(er::completion_validate(&c, &bad, delta.data()) == k.want);
        CHECK(er::consume_and_combine_f32(&c, ar.data(), delta.data(), &bad, out.data()) == k.want && poisoned(out));
    }
    std::vector<float> out(64u);
    poison(out);
    auto bad_ar = ar;
    bad_ar[15] = kNaN;
    CHECK(er::consume_and_combine_f32(&c, bad_ar.data(), delta.data(), &cw, out.data()) == er::Status::kErrNonFinite && poisoned(out));
    std::vector<float> in_place(64u, 2.0f);
    CHECK(er::consume_and_combine_f32(&c, in_place.data(), delta.data(), &cw, in_place.data()) == er::Status::kErrInvalidArg);
    delta[7] = std::nextafter(1.0f, 2.0f);
    CHECK(er::completion_validate(&c, &cw, delta.data()) == er::Status::kErrBadDigest);
}

void test_er_adaptive_cutoff() {
    Rng rng{99u};
    const auto gpu = rng.vec(4u * 32u, -1.0f, 1.0f);
    const auto cpu = rng.vec(6u * 32u, -1.0f, 1.0f);
    er::Config c = er_config(4u, 32u, 6u);
    ErRun base(c);
    CHECK(base.run(c, gpu, cpu) == er::Status::kOk);
    for (std::uint32_t b : {1u, 2u, 4u, 5u, 8u, 16u}) {
        c.batch_size = b;
        ErRun r(c);
        CHECK(r.run(c, gpu, cpu) == er::Status::kOk);
        CHECK(r.diag.executed_mode == (b <= 4u ? er::Mode::kEarlyReduction : er::Mode::kSerialFallback));
        CHECK(((r.diag.flags & er::kFlagFallbackSerial) != 0u) == (b > 4u));
        CHECK(same_bits(r.ranks, base.ranks));  // the mode never changes the result
    }
    er::Config no_cpu = er_config(4u, 32u, 0u);
    ErRun n(no_cpu);
    CHECK(n.run(no_cpu, gpu, {}) == er::Status::kOk && n.diag.executed_mode == er::Mode::kSerialFallback);
    er::Config no_gpu = er_config(4u, 32u, 6u);
    no_gpu.num_gpu_experts = 0u;
    ErRun z(no_gpu);
    CHECK(z.run(no_gpu, {}, cpu) == er::Status::kOk && (z.diag.flags & er::kFlagZeroGpuPartial) != 0u);
}

void test_er_wddm_timeout() {
    const er::Config c = er_config(4u, 2048u, 88u);
    er::TimingParams tp = er::default_timing_params(4u);
    CHECK(tp.wddm_spin_cap_us == 50000.0);
    er::TimingResult t{};
    CHECK(er::simulate_layer_us(&c, &tp, 80.0, 0.0, &t) == er::Status::kOk);
    CHECK(!t.spin_timeout_tripped && t.saved_us > 0.0);
    CHECK(t.early_reduction_gpu_bcast_us >= t.serial_us);

    // Stalls past the cap trip the timeout and must never be booked as a saving.
    for (double cpu_us : {51000.0, 60000.0, 200000.0}) {
        CHECK(er::simulate_layer_us(&c, &tp, cpu_us, 0.0, &t) == er::Status::kOk);
        CHECK(t.spin_timeout_tripped && t.saved_us <= 0.0 && t.ar_recovery_fraction <= 0.0);
    }
    CHECK(er::simulate_layer_us(&c, &tp, 80.0, 60000.0, &t) == er::Status::kOk && t.spin_timeout_tripped);

    // Exact boundary: a wait of cap trips, one microsecond less does not.
    tp = er::TimingParams{};
    tp.wddm_spin_cap_us = 50000.0;
    CHECK(er::simulate_layer_us(&c, &tp, 50000.0, 0.0, &t) == er::Status::kOk && t.spin_timeout_tripped);
    CHECK(er::simulate_layer_us(&c, &tp, 49999.0, 0.0, &t) == er::Status::kOk && !t.spin_timeout_tripped);

    for (double cap : {0.0, -1.0, 50001.0, std::numeric_limits<double>::quiet_NaN()}) {
        tp.wddm_spin_cap_us = cap;
        CHECK(er::simulate_layer_us(&c, &tp, 80.0, 0.0, &t) == er::Status::kErrInvalidArg);
    }
    tp = er::default_timing_params(4u);
    tp.fence_poll_us = std::numeric_limits<double>::quiet_NaN();
    CHECK(er::simulate_layer_us(&c, &tp, 80.0, 0.0, &t) == er::Status::kErrInvalidArg);

    // The timeout drives the guard to serial, through cooldown, and back.
    er::TailGuard g{};
    er::tail_guard_init(&g, nullptr);
    auto step = [&](bool timeout) { return er::tail_guard_update(&g, 80.0, 1u, 4u, 88u, timeout, false); };
    for (unsigned i = 0; i < 20u; ++i) CHECK(step(false) == er::Mode::kEarlyReduction);
    CHECK(step(true) == er::Mode::kSerialFallback && g.spin_timeout_count == 1u && g.trip_count == 1u);
    const unsigned serial_steps = g.cfg.cooldown_steps + g.cfg.recover_consecutive_windows - 1u;
    for (unsigned i = 0; i < serial_steps; ++i) CHECK(step(false) == er::Mode::kSerialFallback);
    CHECK(step(false) == er::Mode::kEarlyReduction && g.recover_count == 1u);
}

void test_er_tail_guard() {
    er::GuardConfig gc = er::default_guard_config();
    gc.cooldown_steps = 10u;
    er::TailGuard g{};
    er::tail_guard_init(&g, &gc);
    auto step = [&](double us) { return er::tail_guard_update(&g, us, 1u, 4u, 88u, false, false); };
    for (int i = 0; i < 64; ++i) CHECK(step(i % 2 ? 78.0 : 82.0) == er::Mode::kEarlyReduction);
    // p99/p50 >= 1.45: two bad windows are debounced, the third trips.
    CHECK(step(160.0) == er::Mode::kEarlyReduction && g.bad_streak == 1u);
    CHECK(step(160.0) == er::Mode::kEarlyReduction && g.bad_streak == 2u);
    CHECK(step(160.0) == er::Mode::kSerialFallback && g.trip_count == 1u);
    // Dead band (1.25 < 1.35 < 1.45): neither trips nor recovers.
    for (int i = 0; i < 200; ++i) CHECK(step(i % 32 == 0 ? 108.0 : 80.0) == er::Mode::kSerialFallback);
    CHECK(g.last_p99_ratio > gc.recover_p99_ratio_threshold && g.last_p99_ratio < gc.trip_p99_ratio_threshold);
    CHECK(g.trip_count == 1u && g.recover_count == 0u);
    // Calm samples recover exactly once.
    er::Mode m = er::Mode::kSerialFallback;
    for (int i = 0; i < 100; ++i) m = step(i % 2 ? 79.0 : 81.0);
    CHECK(m == er::Mode::kEarlyReduction && g.recover_count == 1u && g.trip_count == 1u);
    // The same dead-band ratio does not trip from the early-reduction side.
    for (int i = 0; i < 200; ++i) CHECK(step(i % 32 == 0 ? 108.0 : 80.0) == er::Mode::kEarlyReduction);
    CHECK(g.trip_count == 1u);
    std::printf("  [er] tail guard: trips=%llu recovers=%llu dead-band p99/p50=%.2f\n",
                static_cast<unsigned long long>(g.trip_count), static_cast<unsigned long long>(g.recover_count),
                g.last_p99_ratio);

    CHECK(er::tail_guard_update(&g, 80.0, 8u, 4u, 88u, false, false) == er::Mode::kSerialFallback && g.forced_batch_fallback_count == 1u);
    CHECK(step(std::numeric_limits<double>::quiet_NaN()) == er::Mode::kSerialFallback && g.non_finite_fallback_count == 1u);
    CHECK(er::tail_guard_update(nullptr, 80.0, 1u, 4u, 88u, false, false) == er::Mode::kSerialFallback);

    // Configs that could never trip keep the guard in serial fallback.
    for (auto mutate : std::array<void (*)(er::GuardConfig&), 4>{
             [](er::GuardConfig& k) { k.trip_cv_threshold = std::numeric_limits<double>::quiet_NaN(); },
             [](er::GuardConfig& k) { k.min_samples = er::kGuardWindow + 1u; },
             [](er::GuardConfig& k) { k.recover_p99_ratio_threshold = 2.0; },
             [](er::GuardConfig& k) { k.trip_consecutive_windows = 0u; }}) {
        er::GuardConfig bad = er::default_guard_config();
        mutate(bad);
        er::TailGuard b{};
        er::tail_guard_init(&b, &bad);
        bool serial = b.mode == er::Mode::kSerialFallback;
        for (int i = 0; i < 100; ++i) {
            serial = serial && er::tail_guard_update(&b, 80.0, 1u, 4u, 88u, false, false) == er::Mode::kSerialFallback;
        }
        CHECK(serial);
    }
}

/* ======================================================================
 * TwinCore
 * ====================================================================== */
// Uniform names over the Q8_0 and Q4_K entry points.
struct Q8 {
    using Layout = tc::Q8_0PlanarLayout;
    using View = tc::Q8_0PlanarView;
    static constexpr const char* name = "Q8_0";
    static constexpr std::uint32_t block = 32u;
    static constexpr auto layout = tc::q8_0_planar_compute_layout;
    static constexpr auto bind = tc::q8_0_planar_bind;
    static constexpr auto quantize = tc::q8_0_planar_quantize_expert;
    static constexpr auto dequantize = tc::q8_0_planar_dequantize_expert;
    static constexpr auto gemv = tc::gemv_q8_0_planar;
    static constexpr auto ref = tc::gemv_q8_0_scalar_ref;
    static constexpr auto naive = tc::gemv_q8_0_naive_seq_f32;
    static constexpr auto oracle = tc::gemv_q8_0_fp64_oracle;
    static constexpr auto swiglu = tc::swiglu_q8_0_planar;
    static constexpr auto swiglu_oracle = tc::swiglu_q8_0_fp64_oracle;
    static std::size_t scale_offset(const Layout& l) { return l.scales_offset; }
};
struct Q4 {
    using Layout = tc::Q4_KPlanarLayout;
    using View = tc::Q4_KPlanarView;
    static constexpr const char* name = "Q4_K";
    static constexpr std::uint32_t block = 256u;
    static constexpr auto layout = tc::q4_k_planar_compute_layout;
    static constexpr auto bind = tc::q4_k_planar_bind;
    static constexpr auto quantize = tc::q4_k_planar_quantize_expert;
    static constexpr auto dequantize = tc::q4_k_planar_dequantize_expert;
    static constexpr auto gemv = tc::gemv_q4_k_planar;
    static constexpr auto ref = tc::gemv_q4_k_scalar_ref;
    static constexpr auto naive = tc::gemv_q4_k_naive_seq_f32;
    static constexpr auto oracle = tc::gemv_q4_k_fp64_oracle;
    static constexpr auto swiglu = tc::swiglu_q4_k_planar;
    static constexpr auto swiglu_oracle = tc::swiglu_q4_k_fp64_oracle;
    static std::size_t scale_offset(const Layout& l) { return l.d_offset; }
};

constexpr auto kIeee = tc::SubnormalPolicy::kAllowIeee;
constexpr auto kFtz = tc::SubnormalPolicy::kFtzXe2;
constexpr auto kReject = tc::SubnormalPolicy::kRejectFailClosed;
constexpr auto kOk = tc::Status::kOk;

template <class K>
typename K::Layout make_layout(std::uint32_t experts, std::uint32_t out, std::uint32_t in,
                               tc::ScaleDtype dt = tc::ScaleDtype::kFp32, std::uint32_t align = 128u) {
    typename K::Layout l{};
    CHECK(K::layout(experts, out, in, dt, align, &l) == kOk);
    return l;
}

template <class K>
struct Weights {
    Weights(std::uint32_t experts, std::uint32_t out, std::uint32_t in, tc::ScaleDtype dt = tc::ScaleDtype::kFp32)
        : layout(make_layout<K>(experts, out, in, dt)), slab(layout.total_bytes) {
        CHECK(K::bind(&layout, slab.data(), slab.size, &view) == kOk);
    }
    void fill(Rng& rng, float amp) {
        for (std::uint32_t e = 0; e < layout.num_experts; ++e) {
            const auto w = rng.vec(static_cast<std::size_t>(layout.out_dim) * layout.in_dim, -amp, amp);
            CHECK(K::quantize(&layout, slab.data(), slab.size, e, w.data()) == kOk);
        }
    }
    // First scale plane (Q8_0 d, Q4_K d) as FP32; only valid for kFp32 layouts.
    void set_scale(std::size_t i, float v) {
        std::memcpy(slab.data() + K::scale_offset(layout) + i * sizeof(float), &v, sizeof v);
    }
    void set_scale16(std::size_t i, std::uint16_t v) {
        std::memcpy(slab.data() + K::scale_offset(layout) + i * sizeof v, &v, sizeof v);
    }
    typename K::Layout layout;
    Slab slab;
    typename K::View view{};
};

// Weight = scale * 1 on the chosen columns of the first block of `row`.
void set_unit_weights(Weights<Q8>& w, std::uint32_t row, const std::vector<int>& q, float scale) {
    const std::size_t g = static_cast<std::size_t>(row) * w.layout.groups_per_row;
    for (std::size_t k = 0; k < q.size(); ++k) w.slab.data()[g * 32u + k] = static_cast<std::uint8_t>(q[k]);
    w.set_scale(g, scale);
}
void set_unit_weights(Weights<Q4>& w, std::uint32_t row, const std::vector<int>& q, float scale) {
    const std::size_t g = static_cast<std::size_t>(row) * w.layout.sblocks_per_row;
    for (std::size_t k = 0; k < q.size(); ++k) w.slab.data()[g * 128u + k] = static_cast<std::uint8_t>(q[k]);
    CHECK(tc::q4_k_pack_scale_min(0u, w.slab.data() + w.layout.scales_packed_offset + g * 12u, 1u, 0u) == kOk);
    w.set_scale(g, scale);
}

void test_tc_fp16_codec() {
    bool round_trip = true, values = true, classes = true;
    for (std::uint32_t h = 0; h <= 0xFFFFu; ++h) {
        bool sub = false, nf = false;
        const float f = tc::fp16_bits_to_f32(static_cast<std::uint16_t>(h), &sub, &nf);
        const std::uint32_t e = (h >> 10) & 31u, m = h & 1023u;
        classes = classes && sub == (e == 0u && m != 0u) && nf == (e == 31u);
        if (e == 31u && m != 0u) {
            values = values && std::isnan(f) && std::isnan(tc::fp16_bits_to_f32(tc::f32_to_fp16_bits(f), nullptr, nullptr));
            continue;
        }
        if (e != 31u) {
            const double mag = e == 0u ? std::ldexp(m, -24) : std::ldexp(1024.0 + m, static_cast<int>(e) - 25);
            values = values && static_cast<double>(f) == ((h & 0x8000u) ? -mag : mag);
        }
        values = values && std::signbit(f) == ((h & 0x8000u) != 0u);
        round_trip = round_trip && tc::f32_to_fp16_bits(f) == h;
    }
    CHECK(classes);
    CHECK(values);
    CHECK(round_trip);

    // Ties go to even between every pair of adjacent finite values.
    bool ties = true;
    for (std::uint32_t h = 0; h < 0x7BFFu; ++h) {
        const float a = tc::fp16_bits_to_f32(static_cast<std::uint16_t>(h), nullptr, nullptr);
        const float b = tc::fp16_bits_to_f32(static_cast<std::uint16_t>(h + 1u), nullptr, nullptr);
        const float mid = a + (b - a) * 0.5f;
        ties = ties && tc::f32_to_fp16_bits(mid) == ((h & 1u) ? h + 1u : h) &&
               tc::f32_to_fp16_bits(std::nextafter(mid, 0.0f)) == h &&
               tc::f32_to_fp16_bits(std::nextafter(mid, kInf)) == h + 1u;
    }
    CHECK(ties);
    CHECK(tc::f32_to_fp16_bits(65504.0f) == 0x7BFFu);
    CHECK(tc::f32_to_fp16_bits(std::nextafter(65520.0f, 0.0f)) == 0x7BFFu && tc::f32_to_fp16_bits(65520.0f) == 0x7C00u);
    CHECK(tc::f32_to_fp16_bits(-kInf) == 0xFC00u && tc::f32_to_fp16_bits(-0.0f) == 0x8000u);
    CHECK(tc::f32_to_fp16_bits(kMinSub) == 0u);
}

void test_tc_q4k_scale_codec() {
    bool ok = true;
    for (std::uint32_t s = 0; s < 8u; ++s) {
        for (std::uint32_t sc = 0; sc < 64u; ++sc) {
            for (std::uint32_t mn = 0; mn < 64u; ++mn) {
                std::uint8_t q[12];
                std::memset(q, 0, sizeof q);
                // Neighbours hold distinct values that must survive the write.
                for (std::uint32_t j = 0; j < 8u; ++j) {
                    ok = ok && tc::q4_k_pack_scale_min(j, q, static_cast<std::uint8_t>(63u - 5u * j), static_cast<std::uint8_t>(7u * j)) == kOk;
                }
                ok = ok && tc::q4_k_pack_scale_min(s, q, static_cast<std::uint8_t>(sc), static_cast<std::uint8_t>(mn)) == kOk;
                for (std::uint32_t j = 0; j < 8u; ++j) {
                    std::uint8_t a = 0u, b = 0u;
                    ok = ok && tc::q4_k_unpack_scale_min(j, q, &a, &b) == kOk &&
                         a == (j == s ? sc : 63u - 5u * j) && b == (j == s ? mn : 7u * j);
                }
            }
        }
    }
    CHECK(ok);
    // Fixed vector for the GGML 12-byte layout: scale 4 = 0b110101, min 4 = 0b101001.
    std::uint8_t q[12] = {};
    CHECK(tc::q4_k_pack_scale_min(4u, q, 0x35u, 0x29u) == kOk);
    CHECK(q[8] == 0x95u && q[0] == 0xC0u && q[4] == 0x80u);
    std::uint8_t a = 9u, b = 9u;
    CHECK(tc::q4_k_pack_scale_min(8u, q, 1u, 1u) == tc::Status::kErrInvalidArg);
    CHECK(tc::q4_k_pack_scale_min(0u, q, 64u, 1u) == tc::Status::kErrInvalidArg);
    CHECK(tc::q4_k_pack_scale_min(0u, q, 1u, 64u) == tc::Status::kErrInvalidArg);
    CHECK(tc::q4_k_unpack_scale_min(8u, q, &a, &b) == tc::Status::kErrInvalidArg && a == 9u && b == 9u);
    CHECK(tc::q4_k_unpack_scale_min(0u, nullptr, &a, &b) == tc::Status::kErrInvalidArg);
}

template <class K>
void test_tc_bind() {
    using S = tc::Status;
    constexpr auto f32 = tc::ScaleDtype::kFp32;
    typename K::Layout l{};
    CHECK(K::layout(0u, 8u, K::block, f32, 128u, &l) == S::kErrBadDim);
    CHECK(K::layout(tc::kMaxExperts + 1u, 8u, K::block, f32, 128u, &l) == S::kErrBadDim);
    CHECK(K::layout(1u, 0u, K::block, f32, 128u, &l) == S::kErrBadDim);
    CHECK(K::layout(1u, tc::kMaxDim + 1u, K::block, f32, 128u, &l) == S::kErrBadDim);
    CHECK(K::layout(1u, 8u, K::block + 1u, f32, 128u, &l) == S::kErrBadDim);
    CHECK(K::layout(1u, 8u, K::block, f32, 48u, &l) == S::kErrBadAlignment);
    CHECK(K::layout(1u, 8u, K::block, static_cast<tc::ScaleDtype>(9), 128u, &l) == S::kErrBadDtype);
    CHECK(K::layout(1u, 8u, K::block, f32, 128u, nullptr) == S::kErrInvalidArg);
    CHECK(l.magic == 0u && l.total_bytes == 0u);
    // Largest legal shape still has exact, non-wrapping extents.
    CHECK(K::layout(tc::kMaxExperts, tc::kMaxDim, tc::kMaxDim, f32, 128u, &l) == kOk);
    CHECK(l.qs_bytes == (std::size_t{1} << 56) / (K::block == 32u ? 1u : 2u) && l.total_bytes > l.qs_bytes);

    for (std::uint32_t align : {32u, 64u, 128u}) {
        for (auto dt : {f32, tc::ScaleDtype::kFp16}) {
            const auto good = make_layout<K>(2u, 3u, 2u * K::block, dt, align);
            Slab slab(good.total_bytes + align);
            const std::vector<std::uint8_t> before(slab.data(), slab.data() + slab.size);
            typename K::View v{};
            CHECK(K::bind(&good, slab.data(), good.total_bytes, &v) == kOk);
            CHECK(static_cast<const void*>(v.qs) == slab.data() + good.qs_offset);  // points into the slab, no copy
            CHECK(v.slab_base == slab.data());
            CHECK(std::memcmp(before.data(), slab.data(), slab.size) == 0);

            typename K::View w{};
            auto rejects = [&](const typename K::Layout& bad, S want) {
                return K::bind(&bad, slab.data(), good.total_bytes, &w) == want && w.qs == nullptr && w.slab_base == nullptr;
            };
            CHECK(K::bind(&good, slab.data() + 1, good.total_bytes, &w) == S::kErrBadAlignment);
            CHECK(K::bind(&good, slab.data() + align / 2u, good.total_bytes, &w) == S::kErrBadAlignment);
            CHECK(K::bind(&good, slab.data(), good.total_bytes - 1u, &w) == S::kErrTruncatedBuffer);
            CHECK(K::bind(&good, nullptr, good.total_bytes, &w) == S::kErrInvalidArg);
            CHECK(K::bind(nullptr, slab.data(), good.total_bytes, &w) == S::kErrInvalidArg);
            auto bad = good; bad.magic ^= 1u;                     CHECK(rejects(bad, S::kErrBadMagic));
            bad = good; bad.version = 2u;                         CHECK(rejects(bad, S::kErrBadVersion));
            bad = good; bad.in_dim += K::block;                   CHECK(rejects(bad, S::kErrBadDim));
            bad = good; bad.qs_bytes -= 1u;                       CHECK(rejects(bad, S::kErrBadDim));
            bad = good; bad.qs_offset = 8u;                       CHECK(rejects(bad, S::kErrBadAlignment));
            bad = good; bad.total_bytes = good.qs_bytes;          CHECK(rejects(bad, S::kErrTruncatedBuffer));
            bad = good; bad.qs_offset = (~std::size_t{0} - align) + 1u;  // offset + bytes wraps size_t
            CHECK(rejects(bad, S::kErrSizeOverflow));
            bad = good;
            if constexpr (K::block == 32u) {
                bad.scales_offset = 0u;                           CHECK(rejects(bad, S::kErrOverlapPlanes));
            } else {
                bad.dmin_offset = bad.d_offset;                   CHECK(rejects(bad, S::kErrOverlapPlanes));
                bad = good; bad.scales_packed_offset = 0u;        CHECK(rejects(bad, S::kErrOverlapPlanes));
            }

            // A view whose pointers were tampered with is refused at use time.
            std::vector<float> x(good.in_dim, 1.0f), y(good.out_dim);
            poison(y);
            auto t = v;
            t.qs += align;
            CHECK(K::gemv(&t, 0u, x.data(), x.size(), y.data(), y.size(), nullptr) == S::kErrInvalidArg && poisoned(y));
            t = v;
            t.slab_bytes = good.total_bytes - 1u;
            CHECK(K::gemv(&t, 0u, x.data(), x.size(), y.data(), y.size(), nullptr) == S::kErrTruncatedBuffer && poisoned(y));
        }
    }
}

template <class K>
void test_tc_gemv() {
    Rng rng{0xBADC0DEu};
    double worst = 0.0;
    for (auto dt : {tc::ScaleDtype::kFp32, tc::ScaleDtype::kFp16}) {
        for (std::uint32_t out : {1u, 128u, 129u, 200u}) {  // both sides of the stack-commit limit
            for (std::uint32_t blocks : {1u, 2u, 3u}) {
                const std::uint32_t in = blocks * K::block;
                Weights<K> w(2u, out, in, dt);
                w.fill(rng, 1.5f);
                const auto x = rng.vec(in, -2.0f, 2.0f);
                // Error bound over the dequantized FP32 weights, independent of the oracle.
                std::vector<float> dq(static_cast<std::size_t>(out) * in);
                CHECK(K::dequantize(&w.view, 1u, kIeee, dq.data(), dq.size()) == kOk);
                std::vector<float> y(out), r(out), s(out), scratch(out);
                std::vector<double> d(out), cond(out);
                std::uint32_t telem = 0u;
                tc::ExecOpts o{};
                o.telem_flags_out = &telem;
                CHECK(K::gemv(&w.view, 1u, x.data(), in, y.data(), out, &o) == kOk);
                CHECK(((telem & tc::kTelemUsedTwoPass) != 0u) == (out > tc::kStackCommitElems));
                o.commit_scratch = scratch.data();
                o.commit_scratch_len = out;
                CHECK(K::gemv(&w.view, 1u, x.data(), in, s.data(), out, &o) == kOk);
                CHECK(K::ref(&w.view, 1u, x.data(), in, r.data(), out, kIeee) == kOk);
                CHECK(K::oracle(&w.view, 1u, x.data(), in, d.data(), cond.data(), out, kIeee) == kOk);
                CHECK(same_bits(y, r));
                CHECK(same_bits(y, s));
                bool in_bound = true, oracle_ok = true;
                for (std::uint32_t i = 0; i < out; ++i) {
                    const double ratio = std::fabs(y[i] - d[i]) / (tc::higham_gamma_f32(in + 16u) * cond[i]);
                    worst = std::max(worst, ratio);
                    in_bound = in_bound && ratio <= 1.0;
                    double own = 0.0;
                    for (std::uint32_t k = 0; k < in; ++k) {
                        own += static_cast<double>(dq[static_cast<std::size_t>(i) * in + k]) * static_cast<double>(x[k]);
                    }
                    oracle_ok = oracle_ok && std::fabs(own - d[i]) <= tc::higham_gamma_f32(4u) * cond[i];
                }
                CHECK(in_bound);
                CHECK(oracle_ok);
            }
        }
    }
    std::printf("  [tc] %s GEMV: 24 shapes bit-identical to scalar ref, max err/bound vs FP64=%.4f\n", K::name, worst);
}

template <class K>
void test_tc_swiglu() {
    Rng rng{0x5EEDu};
    double worst = 0.0;
    for (auto dt : {tc::ScaleDtype::kFp32, tc::ScaleDtype::kFp16}) {
        for (std::uint32_t h : {K::block, K::block == 32u ? 160u : 512u}) {  // second size exceeds the stack-commit limit
            const std::uint32_t ff = 2u * K::block;
            Weights<K> gate(2u, ff, h, dt), up(2u, ff, h, dt), down(2u, h, ff, dt);
            gate.fill(rng, 0.2f);
            up.fill(rng, 0.2f);
            down.fill(rng, 0.2f);
            const auto x = rng.vec(h, -1.0f, 1.0f);
            std::vector<float> fs(ff), y(h), y2(h), scratch(h), g(ff), u(ff), act(ff), dn(h);
            std::vector<double> fs64(ff), d(h);
            const float rw = 0.375f;
            CHECK(K::swiglu(&gate.view, &up.view, &down.view, 1u, x.data(), h, rw, fs.data(), ff, y.data(), h, nullptr) == kOk);
            tc::ExecOpts o{};
            o.commit_scratch = scratch.data();
            o.commit_scratch_len = h;
            CHECK(K::swiglu(&gate.view, &up.view, &down.view, 1u, x.data(), h, rw, fs.data(), ff, y2.data(), h, &o) == kOk);
            CHECK(same_bits(y, y2));

            // Recompose from the scalar-reference GEMVs: must match bit for bit.
            CHECK(K::ref(&gate.view, 1u, x.data(), h, g.data(), ff, kIeee) == kOk);
            CHECK(K::ref(&up.view, 1u, x.data(), h, u.data(), ff, kIeee) == kOk);
            for (std::uint32_t i = 0; i < ff; ++i) act[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            CHECK(K::ref(&down.view, 1u, act.data(), ff, dn.data(), h, kIeee) == kOk);
            for (float& v : dn) v *= rw;
            CHECK(same_bits(y, dn));

            CHECK(K::swiglu_oracle(&gate.view, &up.view, &down.view, 1u, x.data(), h, static_cast<double>(rw),
                                   fs64.data(), ff, d.data(), h, kIeee) == kOk);
            double peak = 0.0, err = 0.0;
            for (std::uint32_t i = 0; i < h; ++i) {
                peak = std::max(peak, std::fabs(d[i]));
                err = std::max(err, std::fabs(y[i] - d[i]));
            }
            CHECK(peak > 1e-3);
            CHECK(err <= 5e-6 * peak);
            worst = std::max(worst, err / peak);
        }
    }
    std::printf("  [tc] %s SwiGLU: bit-identical to recomposed ref, max |err|/peak vs FP64=%.2e\n", K::name, worst);
}

template <class K>
void test_tc_cancellation() {
    Weights<K> w(1u, 1u, K::block);
    set_unit_weights(w, 0u, {1, 1, 1, 2}, 1.0f);
    std::vector<float> x(K::block, 0.0f);
    x[0] = 1.0e8f; x[1] = 1.0f; x[2] = -1.0e8f; x[3] = 1.0f;
    float dual = 0.0f, ref = 0.0f, naive = 0.0f;
    double d = 0.0;
    CHECK(K::gemv(&w.view, 0u, x.data(), x.size(), &dual, 1u, nullptr) == kOk);
    CHECK(K::ref(&w.view, 0u, x.data(), x.size(), &ref, 1u, kIeee) == kOk);
    CHECK(K::naive(&w.view, 0u, x.data(), x.size(), &naive, 1u) == kOk);
    CHECK(K::oracle(&w.view, 0u, x.data(), x.size(), &d, nullptr, 1u, kIeee) == kOk);
    CHECK(dual == 3.0f && ref == 3.0f && d == 3.0);
    CHECK(naive == 2.0f);
    std::printf("  [tc] %s cancellation: dual-chain=%.1f naive=%.1f fp64=%.1f\n",
                K::name, static_cast<double>(dual), static_cast<double>(naive), d);
}

template <class K>
void test_tc_subnormals() {
    Weights<K> w(1u, 1u, K::block);
    set_unit_weights(w, 0u, {1}, 1.0f);
    std::vector<float> x(K::block, 0.0f), y(1u);
    std::uint32_t telem = 0u;
    tc::ExecOpts o{};
    o.telem_flags_out = &telem;
    auto run = [&](tc::SubnormalPolicy p) {
        o.subnormal_policy = p;
        telem = 0u;
        poison(y);
        return K::gemv(&w.view, 0u, x.data(), x.size(), y.data(), 1u, &o);
    };
    // Subnormal input.
    x[0] = kMinSub;
    CHECK(run(kIeee) == kOk && bits(y[0]) == 1u && telem == tc::kTelemInPlaceVerified);
    CHECK(run(kFtz) == kOk && bits(y[0]) == 0u && (telem & tc::kTelemFtzInput) != 0u);
    CHECK(run(kReject) == tc::Status::kErrSubnormal && poisoned(y) && telem == 0u);
    // Subnormal scale.
    x[0] = 1.0f;
    w.set_scale(0u, 2.0f * kMinSub);
    CHECK(run(kIeee) == kOk && bits(y[0]) == 2u);
    CHECK(run(kFtz) == kOk && bits(y[0]) == 0u && (telem & tc::kTelemFtzScale) != 0u);
    CHECK(run(kReject) == tc::Status::kErrSubnormal && poisoned(y));
    // Normal operands, subnormal product: 2^-70 * 2^-70.
    x[0] = 0x1p-70f;
    w.set_scale(0u, 0x1p-70f);
    CHECK(run(kIeee) == kOk && y[0] == 0x1p-140f);
    CHECK(run(kFtz) == kOk && bits(y[0]) == 0u && (telem & tc::kTelemFtzIntermediate) != 0u);
    CHECK(run(kReject) == tc::Status::kErrSubnormal && poisoned(y));
    CHECK(run(static_cast<tc::SubnormalPolicy>(7)) == tc::Status::kErrInvalidArg && poisoned(y));

    // FP16 subnormal scale 0x0001 = 2^-24 is a normal FP32 but still follows the policy.
    Weights<K> h(1u, 1u, K::block, tc::ScaleDtype::kFp16);
    h.slab.data()[0] = 1u;
    if constexpr (K::block == 256u) {
        CHECK(tc::q4_k_pack_scale_min(0u, h.slab.data() + h.layout.scales_packed_offset, 1u, 0u) == kOk);
    }
    h.set_scale16(0u, 0x0001u);
    x[0] = 1.0f;
    poison(y);
    CHECK(K::ref(&h.view, 0u, x.data(), x.size(), y.data(), 1u, kIeee) == kOk && y[0] == 0x1p-24f);
    CHECK(K::ref(&h.view, 0u, x.data(), x.size(), y.data(), 1u, kFtz) == kOk && bits(y[0]) == 0u);
    poison(y);
    o.subnormal_policy = kReject;
    CHECK(K::gemv(&h.view, 0u, x.data(), x.size(), y.data(), 1u, &o) == tc::Status::kErrSubnormal && poisoned(y));
}

template <class K>
void test_tc_atomic_failures() {
    using S = tc::Status;
    const std::uint32_t in = K::block;
    for (std::uint32_t out : {128u, 130u}) {
        Weights<K> w(2u, out, in);
        for (std::uint32_t r = 0; r < out; ++r) set_unit_weights(w, r, {2}, 1.0f);
        std::vector<float> x(in, 1.0f), y(out), scratch(out);
        std::vector<double> d(out), cond(out);
        // Every entry point and commit path must report `want` with outputs untouched.
        auto fails = [&](std::uint32_t e, const float* xp, std::size_t xn, std::size_t yn, S want) {
            poison(y);
            poison(d);
            poison(cond);
            tc::ExecOpts o{};
            o.commit_scratch = scratch.data();
            o.commit_scratch_len = out;
            return K::gemv(&w.view, e, xp, xn, y.data(), yn, nullptr) == want &&
                   K::gemv(&w.view, e, xp, xn, y.data(), yn, &o) == want &&
                   K::ref(&w.view, e, xp, xn, y.data(), yn, kIeee) == want &&
                   K::naive(&w.view, e, xp, xn, y.data(), yn) == want &&
                   (want == S::kErrOverflow ||
                    K::oracle(&w.view, e, xp, xn, d.data(), cond.data(), yn, kIeee) == want) &&
                   poisoned(y) && poisoned(d) && poisoned(cond);
        };
        CHECK(fails(2u, x.data(), in, out, S::kErrBadExpertId));
        CHECK(fails(0xFFFFFFFFu, x.data(), in, out, S::kErrBadExpertId));
        CHECK(fails(0u, x.data(), in - 1u, out, S::kErrBadDim));
        CHECK(fails(0u, x.data(), in, out - 1u, S::kErrBadDim));
        CHECK(fails(0u, nullptr, in, out, S::kErrInvalidArg));
        CHECK(K::gemv(&w.view, 0u, x.data(), in, nullptr, out, nullptr) == S::kErrInvalidArg);
        CHECK(K::gemv(nullptr, 0u, x.data(), in, y.data(), out, nullptr) == S::kErrInvalidArg);
        for (float v : {kNaN, kInf, -kInf}) {
            x[in - 1u] = v;
            CHECK(fails(0u, x.data(), in, out, S::kErrNonFinite));
            x[in - 1u] = 1.0f;
            w.set_scale(out - 1u, v);  // last row only
            CHECK(fails(0u, x.data(), in, out, S::kErrNonFinite));
        }
        w.set_scale(out - 1u, FLT_MAX);  // finite inputs, last row overflows
        CHECK(fails(0u, x.data(), in, out, S::kErrOverflow));
        std::vector<float> dq(static_cast<std::size_t>(out) * in);
        poison(dq);
        CHECK(K::dequantize(&w.view, 0u, kIeee, dq.data(), dq.size()) == S::kErrOverflow && poisoned(dq));
        CHECK(K::dequantize(&w.view, 0u, kIeee, dq.data(), dq.size() - 1u) == S::kErrTruncatedBuffer && poisoned(dq));
        w.set_scale(out - 1u, 1.0f);

        tc::ExecOpts o{};
        o.commit_scratch = scratch.data();
        o.commit_scratch_len = out - 1u;
        poison(y);
        CHECK(K::gemv(&w.view, 0u, x.data(), in, y.data(), out, &o) == S::kErrScratchTooSmall && poisoned(y));
        // Overlap of y with x, scratch or the weight slab.
        std::vector<float> both(static_cast<std::size_t>(in) + out, 1.0f);
        const auto before = both;
        CHECK(K::gemv(&w.view, 0u, both.data(), in, both.data() + in - 1u, out, nullptr) == S::kErrInvalidArg && both == before);
        CHECK(K::gemv(&w.view, 0u, both.data(), in, both.data() + in, out, nullptr) == kOk);
        o.commit_scratch_len = out;
        o.commit_scratch = y.data();
        CHECK(K::gemv(&w.view, 0u, x.data(), in, y.data(), out, &o) == S::kErrInvalidArg);
        CHECK(K::gemv(&w.view, 0u, x.data(), in, reinterpret_cast<float*>(w.slab.data()), out, nullptr) == S::kErrInvalidArg);
    }

    // SwiGLU: every failure leaves y untouched, including one in the last down row.
    const std::uint32_t n = K::block;
    Weights<K> a(1u, n, n), down(1u, n, n);
    for (std::uint32_t r = 0; r < n; ++r) {
        set_unit_weights(a, r, {1}, 1.0f);
        set_unit_weights(down, r, {2}, 1.0f);
    }
    std::vector<float> x(n, 2.0f), fs(n), y(n);
    std::vector<double> fs64(n), d(n);
    auto sw = [&](float rw, std::size_t ffn) {
        poison(y);
        return K::swiglu(&a.view, &a.view, &down.view, 0u, x.data(), n, rw, fs.data(), ffn, y.data(), n, nullptr);
    };
    CHECK(sw(1.0f, n) == kOk && !poisoned(y));
    CHECK(sw(kInf, n) == S::kErrNonFinite && poisoned(y));
    CHECK(sw(kNaN, n) == S::kErrNonFinite && poisoned(y));
    CHECK(sw(1.0f, n - 1u) == S::kErrScratchTooSmall && poisoned(y));
    down.set_scale(n - 1u, FLT_MAX);
    CHECK(sw(1.0f, n) == S::kErrOverflow && poisoned(y));
    down.set_scale(n - 1u, kNaN);
    CHECK(sw(1.0f, n) == S::kErrNonFinite && poisoned(y));
    poison(d);
    CHECK(K::swiglu_oracle(&a.view, &a.view, &down.view, 0u, x.data(), n, 1.0, fs64.data(), n, d.data(), n, kIeee) ==
          S::kErrNonFinite && poisoned(d));
    CHECK(K::swiglu_oracle(&a.view, &a.view, &a.view, 0u, nullptr, n, 1.0, fs64.data(), n, d.data(), n, kIeee) ==
          S::kErrInvalidArg && poisoned(d));
    poison(y);
    CHECK(K::swiglu(&a.view, &a.view, &a.view, 0u, x.data(), n, 1.0f, x.data(), n, y.data(), n, nullptr) ==
          S::kErrInvalidArg && poisoned(y));
    CHECK(K::swiglu(&a.view, &a.view, &a.view, 1u, x.data(), n, 1.0f, fs.data(), n, y.data(), n, nullptr) ==
          S::kErrBadExpertId && poisoned(y));

    // Quantize: a bad value in the last block leaves the slab untouched.
    for (auto dt : {tc::ScaleDtype::kFp32, tc::ScaleDtype::kFp16}) {
        Weights<K> q(1u, 2u, n, dt);
        std::memset(q.slab.data(), 0xA5, q.slab.size);
        const std::vector<std::uint8_t> before(q.slab.data(), q.slab.data() + q.slab.size);
        auto intact = [&] { return std::memcmp(before.data(), q.slab.data(), q.slab.size) == 0; };
        std::vector<float> src(2u * n, 1.0f);
        src.back() = kNaN;
        CHECK(K::quantize(&q.layout, q.slab.data(), q.slab.size, 0u, src.data()) == S::kErrNonFinite && intact());
        src[2u * n - 2u] = FLT_MAX;
        src.back() = -FLT_MAX;
        const bool q8_fp32 = K::block == 32u && dt == tc::ScaleDtype::kFp32;  // the only case that can hold FLT_MAX
        const S st = K::quantize(&q.layout, q.slab.data(), q.slab.size, 0u, src.data());
        CHECK(q8_fp32 ? st == kOk : (st == S::kErrOverflow && intact()));
    }
}

void test_tc_simulator() {
    tc::SimParams p{};
    tc::SimResult r{};
    CHECK(tc::sim_get_profile(static_cast<tc::SimProfileId>(99), &p) == tc::Status::kErrInvalidArg && p.name == nullptr);
    for (auto id : {tc::SimProfileId::kPaperAnchorB8Bf16, tc::SimProfileId::kNemoChonk95B, tc::SimProfileId::kDeepSeekV41Flash}) {
        CHECK(tc::sim_get_profile(id, &p) == kOk && tc::sim_run(&p, &r) == kOk);
        CHECK(std::strstr(p.name, "[MODEL_ASSUMPTION]") != nullptr);
        CHECK(r.avg_prefix_reused_twincore >= r.avg_prefix_reused_nonexact && r.ttft_ms_twincore <= r.ttft_ms_nonexact);
    }
    p.cold_expert_frac = 0.0;
    CHECK(tc::sim_run(&p, &r) == kOk && r.bytes_staged_per_tok_mb == 0.0 && r.speedup_vs_staging == 1.0);
    // A cold pool below one expert used to take pow() of a negative base.
    p.cold_expert_frac = 0.5;
    p.num_experts = 1u;
    p.active_experts_per_tok = 1u;
    p.batch_size = 3u;
    CHECK(tc::sim_run(&p, &r) == kOk && std::isfinite(r.tok_s_staging) && r.bytes_staged_per_tok_mb > 0.0);
    r.tok_s_staging = -1.0;
    p.cold_expert_frac = 1.1;
    CHECK(tc::sim_run(&p, &r) == tc::Status::kErrInvalidArg && r.tok_s_staging == -1.0);
    CHECK(std::strcmp(tc::status_str(tc::Status::kErrOverlapPlanes), "kErrOverlapPlanes") == 0);
}

void run(const char* name, void (*fn)()) {
    const std::size_t before = g_failures;
    fn();
    std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", name);
}
#define RUN(...) run(#__VA_ARGS__, __VA_ARGS__)

}  // namespace

int main() {
    RUN(test_er_topology_sweep);
    RUN(test_er_rank_order_and_cancellation);
    RUN(test_er_denormals);
    RUN(test_er_fail_closed);
    RUN(test_er_completion_word);
    RUN(test_er_adaptive_cutoff);
    RUN(test_er_wddm_timeout);
    RUN(test_er_tail_guard);
    RUN(test_tc_fp16_codec);
    RUN(test_tc_q4k_scale_codec);
    RUN(test_tc_bind<Q8>);
    RUN(test_tc_bind<Q4>);
    RUN(test_tc_gemv<Q8>);
    RUN(test_tc_gemv<Q4>);
    RUN(test_tc_swiglu<Q8>);
    RUN(test_tc_swiglu<Q4>);
    RUN(test_tc_cancellation<Q8>);
    RUN(test_tc_cancellation<Q4>);
    RUN(test_tc_subnormals<Q8>);
    RUN(test_tc_subnormals<Q4>);
    RUN(test_tc_atomic_failures<Q8>);
    RUN(test_tc_atomic_failures<Q4>);
    RUN(test_tc_simulator);
    std::printf("test_wave7_er_tc_cpu: %zu checks, %zu failures\n", g_checks, g_failures);
    return g_failures == 0u ? 0 : 1;
}
