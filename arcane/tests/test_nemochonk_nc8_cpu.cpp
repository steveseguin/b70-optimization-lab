// Wave-NC8 Track B standalone CPU tests: P2-3 size_t HC indexing, P2-4 snap_stride byte-overflow guard and
// P2-5 launch_gdp_rec_gate_norm output-overlap validation (src/models/nemochonk_ops.hpp). No SYCL, no GPU, no model file.
//
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude tests/test_nemochonk_nc8_cpu.cpp -o /tmp/test_nemochonk_nc8_cpu
//   /tmp/test_nemochonk_nc8_cpu
//
// Contract note: P2-4/P2-5 call b70::nemochonk::validate_gdp_rec_gate_norm_args directly. When that pure host
// validator (and its helpers gdp_snap_stride_ok / hc_ranges_overlap) sits inside the header's
// #ifndef B70_SHARED_HOST_ONLY block, compile with a tiny shim translation unit containing the verbatim extracted
// host definitions (see report); once hoisted to host-only scope the plain command above links it directly.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/nemochonk_ops.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <vector>

namespace nc = b70::nemochonk;

// Identical re-declaration is well-formed after the in-header definition and lets a tiny external host-validator
// shim TU satisfy linkage while the validator still lives behind the header's SYCL guard.
namespace b70::nemochonk {
void validate_gdp_rec_gate_norm_args(const float* mixed, const float* beta_raw, const float* alpha_raw,
                                     const float* dt_b, const float* a, const float* S, const float* gate,
                                     const float* norm_w, const float* out, int M, const float* snap,
                                     size_t snap_stride);
} // namespace b70::nemochonk

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 50) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

template <class F> void expect_invalid(F&& f, const std::string& what) {
    try {
        f();
        check(false, what + " (expected std::invalid_argument, call succeeded)");
    } catch (const std::invalid_argument&) {
        check(true, what);
    } catch (const std::exception& e) {
        check(false, what + std::string(" (threw wrong exception: ") + e.what() + ")");
    } catch (...) {
        check(false, what + " (threw non-standard exception)");
    }
}

template <class F> void expect_ok(F&& f, const std::string& what) {
    try {
        f();
        check(true, what);
    } catch (const std::exception& e) {
        check(false, what + std::string(" (unexpected throw: ") + e.what() + ")");
    } catch (...) {
        check(false, what + " (unexpected non-standard throw)");
    }
}

// Non-overlapping arena for overlap/stride argument tests. One slot per named buffer, slot_pitch far larger than
// any tested (out_size + buffer_size) pair, and a 64-float guard prefix inside every slot so ptr - 1 is always a
// well-defined pointer inside the same std::vector allocation (never UB to form).
struct ArgArena {
    static constexpr size_t kSlotPitch = size_t(1) << 19;   // 524288 floats (2 MiB) per slot
    static constexpr size_t kGuard = 64;
    static constexpr size_t kNumSlots = 12;

    std::vector<float> mem;
    float* mixed = nullptr;
    float* beta_raw = nullptr;
    float* alpha_raw = nullptr;
    float* dt_b = nullptr;
    float* a = nullptr;
    float* S = nullptr;
    float* gate = nullptr;
    float* norm_w = nullptr;
    float* out = nullptr;
    float* snap = nullptr;

    explicit ArgArena(int M) : mem(kSlotPitch * kNumSlots, 0.0f) {
        auto slot = [&](size_t i) { return mem.data() + i * kSlotPitch + kGuard; };
        mixed = slot(0);
        beta_raw = slot(1);
        alpha_raw = slot(2);
        dt_b = slot(3);
        a = slot(4);
        S = slot(5);
        gate = slot(6);
        norm_w = slot(7);
        out = slot(8);
        snap = slot(9);
        // Seed deterministic nonzero values (never read by validator, useful to keep buffers live and distinct).
        for (size_t i = 0; i < kNumSlots; ++i) mem[i * kSlotPitch + kGuard] = float(i + 1) + float(M);
    }

    void validate(int M, const float* o, const float* sn, size_t stride) const {
        nc::validate_gdp_rec_gate_norm_args(mixed, beta_raw, alpha_raw, dt_b, a, S, gate, norm_w, o, M, sn, stride);
    }
};

// ---- P2-3: size_t indexing math + exact numerical parity ---------------------------------------------------------

void test_p2_3_index_math() {
    static_assert(sizeof(size_t) >= 8, "Wave-NC8 size_t overflow safety requires a 64-bit size_t");
    static_assert(size_t(2) * size_t(std::numeric_limits<int>::max()) == 2u * size_t(std::numeric_limits<int>::max()));
    // 2 * D for D = 2^30 would overflow a 32-bit signed int (UB); size_t(2) * size_t(D) must be exact.
    constexpr size_t kD = size_t(1) << 30;
    static_assert(size_t(2) * kD == (size_t(1) << 31), "2*D must stay exact past INT32_MAX");
    check(size_t(2) * kD == (size_t(1) << 31), "P2-3 static 2*D exceeds 32-bit signed range without overflow");

    const std::array<unsigned long long, 6> dims = {
        1u, 37u, (1u << 30) + 1u, (1u << 31) - 1u, unsigned(std::numeric_limits<int>::max()), 0xFFFFFFFFu,
    };
    for (unsigned long long d : dims) {
        const __uint128_t wide_d = static_cast<__uint128_t>(d);
        const size_t pitch2 = size_t(2) * size_t(d);
        check(static_cast<__uint128_t>(pitch2) == wide_d * 2u, "P2-3 size_t(2)*size_t(D) exact for D=" + std::to_string(d));
        for (int m = 0; m < 4; ++m) {
            for (size_t so = 0; so < size_t(nc::kStreams); ++so) {
                const size_t idx = (size_t(m) * size_t(nc::kStreams) + so) * size_t(d) + size_t(d) - 1u;
                const __uint128_t wide_idx = (static_cast<__uint128_t>(m) * nc::kStreams + so) * wide_d + (wide_d - 1u);
                check(static_cast<__uint128_t>(idx) == wide_idx, "P2-3 stream element offset matches 128-bit math");
                if (d > static_cast<unsigned long long>(std::numeric_limits<int>::max() / 2))
                    check(pitch2 > static_cast<size_t>(std::numeric_limits<int>::max()),
                          "P2-3 pitch2 exceeds INT32_MAX where int 2*D would overflow");
            }
        }
    }
}

float pseudo_rand(int i, int salt) {
    // Deterministic, well-conditioned values (avoid huge magnitudes so float vs double stays tight).
    uint32_t x = uint32_t(i + 1) * 2654435761u ^ uint32_t(salt * 977 + 13);
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    return (float(int32_t(x % 20001u) - 10000) / 2500.0f);   // [-4, 4]
}

void test_p2_3_hc_parity() {
    const std::array<int, 9> ds = {1, 3, 17, 37, 64, 127, 129, 257, 3072};
    const std::array<int, 4> ms = {1, 2, 3, 5};
    double worst_write_rel = 0.0, worst_read_rel = 0.0;
    for (int D : ds) {
        for (int M : ms) {
            const size_t row = size_t(M) * size_t(D);
            std::vector<float> streams(size_t(M) * size_t(nc::kStreams) * size_t(D));
            std::vector<float> u(row);
            std::vector<float> mix(size_t(nc::kStreams) * size_t(nc::kStreams));
            std::vector<float> write_w(size_t(nc::kStreams));
            std::vector<float> w(size_t(nc::kStreams));
            std::vector<float> rms_w(static_cast<size_t>(D));
            for (size_t i = 0; i < streams.size(); ++i) streams[i] = pseudo_rand(int(i), 1);
            for (size_t i = 0; i < u.size(); ++i) u[i] = pseudo_rand(int(i), 2);
            for (size_t i = 0; i < mix.size(); ++i) mix[i] = pseudo_rand(int(i), 3) * 0.25f;
            for (size_t i = 0; i < write_w.size(); ++i) write_w[i] = pseudo_rand(int(i), 4) * 0.5f;
            for (size_t i = 0; i < w.size(); ++i) w[i] = 0.3f + 0.2f * float(i);
            for (size_t i = 0; i < rms_w.size(); ++i) rms_w[i] = 0.8f + 0.1f * pseudo_rand(int(i), 5);

            // 1) hc_write: bit-exact parity against the documented float evaluation order and tight double check.
            std::vector<float> got_w = streams, exp_w = streams;
            nc::ref::hc_write(got_w.data(), mix.data(), write_w.data(), u.data(), M, D);
            for (int m = 0; m < M; ++m)
                for (int d = 0; d < D; ++d) {
                    const size_t base = (size_t(m) * size_t(nc::kStreams)) * size_t(D) + size_t(d);
                    const float a = exp_w[base], b = exp_w[base + size_t(D)], c = exp_w[base + size_t(2) * size_t(D)];
                    const float x = u[size_t(m) * size_t(D) + size_t(d)];
                    for (int so = 0; so < nc::kStreams; ++so)
                        exp_w[base + size_t(so) * size_t(D)] =
                            ((mix[so * 3] * a + mix[so * 3 + 1] * b) + mix[so * 3 + 2] * c) + write_w[so] * x;
                }
            bool bits_equal = true;
            double local_max_rel = 0.0;
            for (size_t i = 0; i < got_w.size(); ++i) {
                if (std::bit_cast<uint32_t>(got_w[i]) != std::bit_cast<uint32_t>(exp_w[i])) bits_equal = false;
                const double denom = std::max(1.0, std::abs(double(exp_w[i])));
                local_max_rel = std::max(local_max_rel, std::abs(double(got_w[i]) - double(exp_w[i])) / denom);
            }
            worst_write_rel = std::max(worst_write_rel, local_max_rel);
            check(bits_equal, "P2-3 hc_write bit-exact parity M=" + std::to_string(M) + " D=" + std::to_string(D));

            // Independent double-precision hc_write from pristine inputs (formula-level cross-check).
            double dmax = 0.0;
            for (int m = 0; m < M; ++m)
                for (int d = 0; d < D; ++d) {
                    const size_t sbase = (size_t(m) * size_t(nc::kStreams)) * size_t(D) + size_t(d);
                    for (int so = 0; so < nc::kStreams; ++so) {
                        double acc = 0.0;
                        for (int si = 0; si < nc::kStreams; ++si)
                            acc += double(mix[so * 3 + si]) * double(streams[sbase + size_t(si) * size_t(D)]);
                        acc += double(write_w[so]) * double(u[size_t(m) * size_t(D) + size_t(d)]);
                        dmax = std::max(dmax, std::abs(acc - double(got_w[sbase + size_t(so) * size_t(D)])));
                    }
                }
            check(dmax < 1e-5, "P2-3 hc_write matches independent double reference (max abs " + std::to_string(dmax) + ")");

            // 2) hc_read_norm: independent double-precision weighted stream mix + RMS norm.
            std::vector<float> got_r(size_t(M) * size_t(D), 0.0f);
            nc::ref::hc_read_norm(streams.data(), w.data(), rms_w.data(), got_r.data(), M, D, nc::kRmsEps);
            double rmax = 0.0;
            for (int m = 0; m < M; ++m) {
                std::vector<double> v(static_cast<size_t>(D));
                double sq = 0.0;
                for (int d = 0; d < D; ++d) {
                    const size_t base = size_t(m) * size_t(nc::kStreams) * size_t(D) + size_t(d);
                    v[d] = double(w[0]) * double(streams[base])
                         + double(w[1]) * double(streams[base + size_t(D)])
                         + double(w[2]) * double(streams[base + size_t(2) * size_t(D)]);
                    sq += v[d] * v[d];
                }
                const double scale = 1.0 / std::sqrt(sq / double(D) + double(nc::kRmsEps));
                for (int d = 0; d < D; ++d) {
                    const double expected = v[d] * scale * double(rms_w[d]);
                    const double denom = std::max(1.0, std::abs(expected));
                    rmax = std::max(rmax, std::abs(expected - double(got_r[size_t(m) * size_t(D) + size_t(d)])) / denom);
                }
            }
            worst_read_rel = std::max(worst_read_rel, rmax);
            check(rmax < 1e-5, "P2-3 hc_read_norm matches independent double reference M=" + std::to_string(M)
                              + " D=" + std::to_string(D) + " (max rel " + std::to_string(rmax) + ")");
        }
    }
    std::printf("P2-3 parity max_rel: hc_write=%.3g hc_read_norm=%.3g\n", worst_write_rel, worst_read_rel);
}

// ---- P2-4: snap_stride byte-overflow and minimum-size validation --------------------------------------------------

void test_p2_4_snap_stride() {
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t max_floats = max_sz / sizeof(float);
    const size_t min_state = size_t(nc::kGdpStateElems);   // one layer's S snapshot: kGdpHeads * kGdpKey * kGdpValue

    for (int M : {2, 3, 4}) {
        ArgArena ar(M);
        const size_t boundary = max_floats / size_t(M - 1);

        expect_ok([&] { ar.validate(M, ar.out, ar.snap, min_state); }, "P2-4 M=" + std::to_string(M) + " min_stride accepted");
        expect_ok([&] { ar.validate(M, ar.out, ar.snap, boundary); },
                  "P2-4 M=" + std::to_string(M) + " boundary size_t::max()/sizeof(float)/(M-1) accepted with snap!=nullptr");

        if (boundary + 1u != 0)
            expect_invalid([&] { ar.validate(M, ar.out, ar.snap, boundary + 1u); },
                           "P2-4 M=" + std::to_string(M) + " boundary+1 rejected");
        expect_invalid([&] { ar.validate(M, ar.out, ar.snap, size_t(1) << 62); },
                       "P2-4 M=" + std::to_string(M) + " snap_stride = 1<<62 rejected");
        expect_invalid([&] { ar.validate(M, ar.out, ar.snap, 0); },
                       "P2-4 M=" + std::to_string(M) + " snap_stride=0 (< min_elems) rejected");
        expect_invalid([&] { ar.validate(M, ar.out, ar.snap, 1); },
                       "P2-4 M=" + std::to_string(M) + " snap_stride=1 (< min_elems) rejected");
        expect_invalid([&] { ar.validate(M, ar.out, ar.snap, min_state - 1u); },
                       "P2-4 M=" + std::to_string(M) + " snap_stride=min_elems-1 rejected");

        // When snap == nullptr, snap_stride is ignored completely (even huge, 0, or below min_elems).
        expect_ok([&] { ar.validate(M, ar.out, nullptr, max_sz); },
                  "P2-4 M=" + std::to_string(M) + " snap==nullptr ignores size_t::max() stride");
        expect_ok([&] { ar.validate(M, ar.out, nullptr, size_t(1) << 62); },
                  "P2-4 M=" + std::to_string(M) + " snap==nullptr ignores 1<<62 stride");
        expect_ok([&] { ar.validate(M, ar.out, nullptr, 0); },
                  "P2-4 M=" + std::to_string(M) + " snap==nullptr ignores 0 stride");
    }

    // M == 1 (single token, zero rollback snapshot slots): snap_stride is ignored even when snap != nullptr.
    {
        ArgArena ar(1);
        expect_ok([&] { ar.validate(1, ar.out, ar.snap, 0); }, "P2-4 M=1 snap!=nullptr ignores snap_stride=0");
        expect_ok([&] { ar.validate(1, ar.out, ar.snap, size_t(1) << 62); },
                  "P2-4 M=1 snap!=nullptr ignores snap_stride=1<<62");
        expect_ok([&] { ar.validate(1, ar.out, ar.snap, max_sz); },
                  "P2-4 M=1 snap!=nullptr ignores snap_stride=SIZE_MAX");
    }

    // Sanity: invalid M or missing required pointer still rejected by the shared validator.
    {
        ArgArena ar(3);
        expect_invalid([&] { ar.validate(0, ar.out, ar.snap, min_state); }, "P2-4 M=0 rejected");
        expect_invalid([&] { ar.validate(-1, ar.out, ar.snap, min_state); }, "P2-4 M=-1 rejected");
        expect_invalid([&] {
            nc::validate_gdp_rec_gate_norm_args(nullptr, ar.beta_raw, ar.alpha_raw, ar.dt_b, ar.a, ar.S, ar.gate,
                                                ar.norm_w, ar.out, 3, ar.snap, min_state);
        }, "P2-4 null mixed rejected");
        expect_invalid([&] {
            nc::validate_gdp_rec_gate_norm_args(ar.mixed, ar.beta_raw, ar.alpha_raw, ar.dt_b, ar.a, ar.S, ar.gate,
                                                ar.norm_w, nullptr, 3, ar.snap, min_state);
        }, "P2-4 null out rejected");
    }
}

// ---- P2-5: out overlap rejection for every forbidden buffer ------------------------------------------------------

void test_p2_5_overlap() {
    const size_t min_state = size_t(nc::kGdpStateElems);

    for (int M : {1, 3}) {
        ArgArena ar(M);
        const std::array<std::pair<const char*, float*>, 8> always = {{
            {"gate", ar.gate}, {"norm_w", ar.norm_w}, {"mixed", ar.mixed}, {"beta_raw", ar.beta_raw},
            {"alpha_raw", ar.alpha_raw}, {"dt_b", ar.dt_b}, {"a", ar.a}, {"S", ar.S},
        }};

        expect_ok([&] { ar.validate(M, ar.out, ar.snap, min_state); },
                  "P2-5 non-overlapping valid pointers pass (M=" + std::to_string(M) + ")");
        expect_ok([&] { ar.validate(M, ar.out, nullptr, 0); },
                  "P2-5 non-overlapping valid pointers with snap=nullptr pass (M=" + std::to_string(M) + ")");

        for (const auto& [name, ptr] : always) {
            const std::string tag = std::string("M=") + std::to_string(M) + " " + name;
            expect_invalid([&] { ar.validate(M, ptr, ar.snap, min_state); }, "P2-5 exact alias out==ptr rejected: " + tag);
            expect_invalid([&] { ar.validate(M, ptr + 1, ar.snap, min_state); },
                           "P2-5 partial overlap out==ptr+1 rejected: " + tag);
            expect_invalid([&] { ar.validate(M, ptr - 1, ar.snap, min_state); },
                           "P2-5 partial overlap out+1==ptr rejected: " + tag);
            // Also test non-overlapping out restored afterwards.
            expect_ok([&] { ar.validate(M, ar.out, ar.snap, min_state); }, "P2-5 clean out still passes after " + tag);
        }

        // snap overlap: contract checks snapshot slots only when snap != nullptr && M > 1 (slots m = 0 .. M-2).
        if (M > 1) {
            const std::string tag = std::string("M=") + std::to_string(M) + " snap";
            expect_invalid([&] { ar.validate(M, ar.snap, ar.snap, min_state); },
                           "P2-5 exact alias out==ptr rejected: " + tag);
            expect_invalid([&] { ar.validate(M, ar.snap + 1, ar.snap, min_state); },
                           "P2-5 partial overlap out==ptr+1 rejected: " + tag);
            expect_invalid([&] { ar.validate(M, ar.snap - 1, ar.snap, min_state); },
                           "P2-5 partial overlap out+1==ptr rejected: " + tag);
            // Later snapshot slot (m = M-2 = 1) at snap + snap_stride.
            expect_invalid([&] { ar.validate(M, ar.snap + min_state, ar.snap, min_state); },
                           "P2-5 exact overlap out==snap+snap_stride rejected: " + tag);
            expect_invalid([&] { ar.validate(M, ar.snap + min_state + 1, ar.snap, min_state); },
                           "P2-5 partial overlap out==snap+snap_stride+1 rejected: " + tag);
            // Non-overlapping out with snap present must pass.
            expect_ok([&] { ar.validate(M, ar.out, ar.snap, min_state); },
                      "P2-5 non-overlapping out and snap pass together (M=" + std::to_string(M) + ")");
        } else {
            // M == 1 has zero snapshot slots (m < M-1 is empty): overlapping snap alone is not read/written.
            expect_ok([&] { ar.validate(M, ar.snap, ar.snap, min_state); },
                      "P2-5 M=1 has zero snap slots so out==snap does not trip slot overlap");
        }
    }
}

} // namespace

int main() {
    try {
        test_p2_3_index_math();
        test_p2_3_hc_parity();
        test_p2_4_snap_stride();
        test_p2_5_overlap();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("NEMOCHONK_NC8_CPU_%s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
