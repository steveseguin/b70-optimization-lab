// Dual-mode host/SYCL GPU 3-way comparator for Table-Free IQ4_XS 8-Nibble SWAR Decode (#693).
//
// Host CPU mode (registered in .github/workflows/repository-hygiene.yml):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -DB70_SHARED_HOST_ONLY
//       -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Iarcane/include -Iarcane/include/kernels/quant
//       arcane/tests/test_iq4_xs_tablefree_693_gpu.cpp -o /tmp/test_iq4_xs_693_host
//
// Standalone SYCL GPU mode (for live Card-0 B70 ABBA + .ze_info 0-spill qualification):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -ffp-contract=off
//       -Iarcane/include -Iarcane/include/kernels/quant
//       arcane/tests/test_iq4_xs_tablefree_693_gpu.cpp -o /tmp/test_iq4_xs_693_gpu

#include "kernels/quant/xe2_iq4_swar.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace b70::iq4_swar;

inline uint32_t lcg_next(uint32_t& state) noexcept {
    state = state * 1664525u + 1013904223u;
    return state;
}

inline uint16_t f32_to_f16_bits(float f) noexcept {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const uint32_t exp = (x >> 23u) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        return static_cast<uint16_t>(sign | 0x7c00u | (mant ? (0x0200u | (mant >> 13u)) : 0u));
    }
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>(sign);
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10u) | (mant >> 13u));
}

// Strict bit-identical FP32 comparison (distinguishes +0.0 vs -0.0 and checks exact NaN payload parity).
bool bit_exact_f32_vec(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void build_deterministic_iq4_xs_matrix(std::vector<uint8_t>& W, int N, int K, uint32_t seed, bool extreme_scales) {
    const int nblocks = K / kIq4XsBlockElems;
    W.assign(static_cast<size_t>(N) * static_cast<size_t>(nblocks) * kIq4XsBlockBytes, 0u);
    uint32_t rng = seed;
    const std::array<uint16_t, 8> extreme_d = {
        0x0000u, // +0.0
        0x8000u, // -0.0
        0x0001u, // min subnormal
        0x0400u, // min normal
        0x3c00u, // +1.0
        0xbc00u, // -1.0
        0x7bffu, // max finite f16 (65504)
        0x0400u  // normal small
    };
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < nblocks; ++b) {
            uint8_t* blk = W.data() + (static_cast<size_t>(n) * nblocks + b) * kIq4XsBlockBytes;
            uint16_t d_bits = 0;
            if (extreme_scales && ((n + b) % 5 == 0)) {
                d_bits = extreme_d[(n * 7 + b * 3) % extreme_d.size()];
            } else {
                const float d = (static_cast<float>(static_cast<int>(lcg_next(rng) % 2001u) - 1000) / 1000.0f) * 0.05f;
                d_bits = f32_to_f16_bits(d);
            }
            blk[0] = static_cast<uint8_t>(d_bits & 0xffu);
            blk[1] = static_cast<uint8_t>((d_bits >> 8u) & 0xffu);
            for (size_t i = 2; i < kIq4XsBlockBytes; ++i) {
                blk[i] = static_cast<uint8_t>(lcg_next(rng) >> 24u);
            }
        }
    }
}

void test_exhaustive_byte_and_lcg_swar_proof() {
    const Iq4NlLut lut = make_canonical_lut();
    uint64_t checked_lanes = 0;
    uint64_t mismatches = 0;

    auto verify_word = [&](uint32_t w) {
        const Swar8Nibbles sw = decode_8nibbles_swar(w);
        int32_t dot_lut = 0, dot_ink = 0, dot_swar = 0;
        for (int j = 0; j < 4; ++j) {
            const uint8_t byte_val = static_cast<uint8_t>((w >> (8u * static_cast<unsigned>(j))) & 0xffu);
            const uint8_t qlo = byte_val & 15u;
            const uint8_t qhi = byte_val >> 4u;

            const int8_t a_lo = decode_nibble_lut(qlo, &lut);
            const int8_t b_lo = decode_nibble_inkling_const(qlo);
            const int8_t c_lo = sw.lo(j);

            const int8_t a_hi = decode_nibble_lut(qhi, &lut);
            const int8_t b_hi = decode_nibble_inkling_const(qhi);
            const int8_t c_hi = sw.hi(j);

            if (a_lo != b_lo || a_lo != c_lo) ++mismatches;
            if (a_hi != b_hi || a_hi != c_hi) ++mismatches;
            checked_lanes += 2u;

            const int32_t x_lo = (j * 5) - 7;
            const int32_t x_hi = (j * 3) + 2;
            dot_lut += static_cast<int32_t>(a_lo) * x_lo + static_cast<int32_t>(a_hi) * x_hi;
            dot_ink += static_cast<int32_t>(b_lo) * x_lo + static_cast<int32_t>(b_hi) * x_hi;
            dot_swar += static_cast<int32_t>(c_lo) * x_lo + static_cast<int32_t>(c_hi) * x_hi;
        }
        if (dot_lut != dot_ink || dot_lut != dot_swar) ++mismatches;
    };

    // 1. Exhaustive 65,536 two-byte patterns x 4 neighbor combinations = 262,144 words = 2,097,152 lanes!
    for (uint32_t p = 0; p < 65536u; ++p) {
        verify_word(p | (p << 16u));
        verify_word(p | ((p ^ 0xffffu) << 16u));
        verify_word(p);
        verify_word(p | 0xffff0000u);
    }
    // 2. 100,000 deterministic LCG 32-bit words = 800,000 lanes!
    uint32_t rng = 0x69304159u;
    for (uint32_t i = 0; i < 100000u; ++i) {
        verify_word(lcg_next(rng));
    }

    CHECK(checked_lanes == 2897152ull);
    CHECK(mismatches == 0ull);
    std::printf("EXHAUSTIVE_SWAR_PROOF: lanes=%llu mismatches=%llu\n",
                static_cast<unsigned long long>(checked_lanes),
                static_cast<unsigned long long>(mismatches));
}

void test_host_gemv_zero_ulp_parity() {
    const Iq4NlLut lut = make_canonical_lut();
    const int N = 32;
    const int K = 512;

    std::vector<uint8_t> W_gate, W_up;
    build_deterministic_iq4_xs_matrix(W_gate, N, K, 0x1111u, /*extreme_scales=*/true);
    build_deterministic_iq4_xs_matrix(W_up, N, K, 0x2222u, /*extreme_scales=*/false);

    std::vector<float> bias(N, 0.0f);
    for (int n = 0; n < N; ++n) bias[n] = (n % 3 == 0) ? -0.0f : (static_cast<float>(n - 16) * 0.125f);

    // 1. Test M = {1, 2, 4, 8} across normal + extreme scales + bias + add_to_y + fused/separate gate/up!
    for (int M : {1, 2, 4, 8}) {
        std::vector<float> X(static_cast<size_t>(M) * K, 0.0f);
        uint32_t rng = 0xabcdu + static_cast<uint32_t>(M) * 31u;
        for (size_t i = 0; i < X.size(); ++i) {
            if (i % 19 == 0) X[i] = -0.0f;
            else X[i] = (static_cast<float>(static_cast<int>(lcg_next(rng) % 2001u) - 1000) / 500.0f);
        }

        for (bool use_bias : {false, true}) {
            for (bool add_to_y : {false, true}) {
                std::vector<float> y_lut(static_cast<size_t>(M) * N, add_to_y ? 0.375f : 0.0f);
                std::vector<float> y_ink = y_lut;
                std::vector<float> y_swar = y_lut;

                gemm_iq4_xs_host<Iq4DecodeVariant::DeviceLut>(
                    W_gate.data(), X.data(), y_lut.data(), N, K, M, use_bias ? bias.data() : nullptr, add_to_y, &lut);
                gemm_iq4_xs_host<Iq4DecodeVariant::InklingConst>(
                    W_gate.data(), X.data(), y_ink.data(), N, K, M, use_bias ? bias.data() : nullptr, add_to_y, &lut);
                gemm_iq4_xs_host<Iq4DecodeVariant::SwarTableFree>(
                    W_gate.data(), X.data(), y_swar.data(), N, K, M, use_bias ? bias.data() : nullptr, add_to_y, &lut);

                CHECK(bit_exact_f32_vec(y_lut, y_ink));
                CHECK(bit_exact_f32_vec(y_lut, y_swar));
            }
        }

        // Host visit_iq4_xs_lane + SwiGLU 0-ULP parity (separate host gate/up projections;
        // no fused GPU path is claimed here).
        std::vector<float> g_lut(static_cast<size_t>(M) * N), u_lut(static_cast<size_t>(M) * N);
        std::vector<float> g_ink(static_cast<size_t>(M) * N), u_ink(static_cast<size_t>(M) * N);
        std::vector<float> g_swar(static_cast<size_t>(M) * N), u_swar(static_cast<size_t>(M) * N);
        gemm_iq4_xs_host<Iq4DecodeVariant::DeviceLut>(W_gate.data(), X.data(), g_lut.data(), N, K, M, nullptr, false, &lut);
        gemm_iq4_xs_host<Iq4DecodeVariant::DeviceLut>(W_up.data(), X.data(), u_lut.data(), N, K, M, nullptr, false, &lut);
        gemm_iq4_xs_host<Iq4DecodeVariant::InklingConst>(W_gate.data(), X.data(), g_ink.data(), N, K, M, nullptr, false, &lut);
        gemm_iq4_xs_host<Iq4DecodeVariant::InklingConst>(W_up.data(), X.data(), u_ink.data(), N, K, M, nullptr, false, &lut);
        gemm_iq4_xs_host<Iq4DecodeVariant::SwarTableFree>(W_gate.data(), X.data(), g_swar.data(), N, K, M, nullptr, false, &lut);
        gemm_iq4_xs_host<Iq4DecodeVariant::SwarTableFree>(W_up.data(), X.data(), u_swar.data(), N, K, M, nullptr, false, &lut);
        std::vector<float> act_lut(static_cast<size_t>(M) * N), act_ink(static_cast<size_t>(M) * N),
            act_swar(static_cast<size_t>(M) * N);
        for (size_t i = 0; i < act_lut.size(); ++i) {
            act_lut[i] = (g_lut[i] / (1.0f + std::exp(-g_lut[i]))) * u_lut[i];
            act_ink[i] = (g_ink[i] / (1.0f + std::exp(-g_ink[i]))) * u_ink[i];
            act_swar[i] = (g_swar[i] / (1.0f + std::exp(-g_swar[i]))) * u_swar[i];
        }
        CHECK(bit_exact_f32_vec(act_lut, act_ink));
        CHECK(bit_exact_f32_vec(act_lut, act_swar));
    }

    // 2. Non-finite & signed-zero IEEE-754 parity (+/-0.0, +Inf, -Inf, qNaN)!
    {
        const int M = 1;
        std::vector<uint8_t> W_spec;
        build_deterministic_iq4_xs_matrix(W_spec, 8, 256, 0x3333u, false);
        // Set special f16 scales on rows 0..4: +0.0, -0.0, +Inf, -Inf, qNaN!
        const uint16_t special_d[5] = {0x0000u, 0x8000u, 0x7c00u, 0xfc00u, 0x7e00u};
        for (int r = 0; r < 5; ++r) {
            W_spec[static_cast<size_t>(r) * kIq4XsBlockBytes + 0] = static_cast<uint8_t>(special_d[r] & 0xffu);
            W_spec[static_cast<size_t>(r) * kIq4XsBlockBytes + 1] = static_cast<uint8_t>(special_d[r] >> 8u);
        }
        std::vector<float> X(256, 0.25f);
        X[0] = -0.0f;
        X[17] = std::numeric_limits<float>::infinity();
        X[33] = -std::numeric_limits<float>::infinity();
        X[65] = std::numeric_limits<float>::quiet_NaN();

        std::vector<float> y_lut(8), y_ink(8), y_swar(8);
        gemm_iq4_xs_host<Iq4DecodeVariant::DeviceLut>(W_spec.data(), X.data(), y_lut.data(), 8, 256, M, nullptr, false, &lut);
        gemm_iq4_xs_host<Iq4DecodeVariant::InklingConst>(W_spec.data(), X.data(), y_ink.data(), 8, 256, M, nullptr, false, &lut);
        gemm_iq4_xs_host<Iq4DecodeVariant::SwarTableFree>(W_spec.data(), X.data(), y_swar.data(), 8, 256, M, nullptr, false, &lut);

        CHECK(bit_exact_f32_vec(y_lut, y_ink));
        CHECK(bit_exact_f32_vec(y_lut, y_swar));
    }
}

#ifndef B70_SHARED_HOST_ONLY
template <Iq4DecodeVariant Variant>
struct Iq4XsGemmKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const Iq4NlLut* lut;
    int N;
    int K;
    int M;

    [[intel::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> item) const {
        const auto sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row_idx = static_cast<int>(item.get_global_linear_id() / 16u);
        const int m = row_idx / N;
        const int n = row_idx % N;
        if (m >= M || n >= N) return;

        const int nblocks = K / kIq4XsBlockElems;
        const uint8_t* row = W + static_cast<size_t>(n) * static_cast<size_t>(nblocks) * kIq4XsBlockBytes;
        const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
        float acc = 0.0f;
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* blk = row + static_cast<size_t>(b) * kIq4XsBlockBytes;
            visit_iq4_xs_lane<Variant>(blk, lut, b * kIq4XsBlockElems, lane, [&](int k, float w) noexcept {
                acc += w * xm[k];
            });
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>{});
        if (lane == 0) Y[static_cast<size_t>(m) * N + n] = sum;
    }
};

void run_sycl_gpu_abba_and_parity() {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("SYCL_GPU_DEVICE: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    const int N = 4096;
    const int K = 6656;
    const size_t guard_elems = 1024;
    const float kGuardCanary = -12345.625f;

    std::vector<uint8_t> h_W;
    build_deterministic_iq4_xs_matrix(h_W, N, K, 0x6930u, false);
    const Iq4NlLut h_lut = make_canonical_lut();

    uint8_t* d_W = sycl::malloc_device<uint8_t>(h_W.size(), q);
    Iq4NlLut* d_lut = sycl::malloc_device<Iq4NlLut>(1, q);
    q.memcpy(d_W, h_W.data(), h_W.size());
    q.memcpy(d_lut, &h_lut, sizeof(Iq4NlLut));
    q.wait_and_throw();

    for (int M : {1, 2, 4, 8}) {
        std::vector<float> h_X(static_cast<size_t>(M) * K);
        uint32_t rng = 0x7777u + static_cast<uint32_t>(M);
        for (size_t i = 0; i < h_X.size(); ++i) {
            h_X[i] = (static_cast<float>(static_cast<int>(lcg_next(rng) % 1001u) - 500) / 500.0f);
        }
        const size_t y_elems = static_cast<size_t>(M) * N;
        float* d_X = sycl::malloc_device<float>(h_X.size(), q);
        float* d_Y_buf = sycl::malloc_device<float>(y_elems + 2 * guard_elems, q);
        float* d_Y = d_Y_buf + guard_elems;
        q.memcpy(d_X, h_X.data(), h_X.size() * sizeof(float));
        q.wait_and_throw();

        auto run_variant = [&](auto tag_variant, std::vector<float>& out, bool& canary_ok, int iters) -> double {
            constexpr Iq4DecodeVariant V = decltype(tag_variant)::value;
            std::vector<float> init_buf(y_elems + 2 * guard_elems, kGuardCanary);
            q.memcpy(d_Y_buf, init_buf.data(), init_buf.size() * sizeof(float)).wait_and_throw();
            const size_t global_wi = static_cast<size_t>(M) * N * 16u;
            const size_t local_wi = 128u;
            const size_t padded_global = ((global_wi + local_wi - 1u) / local_wi) * local_wi;
            auto launch = [&]() {
                q.submit([&](sycl::handler& h) {
                    sycl::ext::oneapi::experimental::properties props{
                        sycl::ext::intel::experimental::grf_size<128>};
                    h.parallel_for(sycl::nd_range<1>(padded_global, local_wi), props,
                                   Iq4XsGemmKernel<V>{d_W, d_X, d_Y, d_lut, N, K, M});
                });
            };
            for (int w = 0; w < 3; ++w) launch();
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) launch();
            q.wait_and_throw();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() / static_cast<double>(iters);

            std::vector<float> full(y_elems + 2 * guard_elems);
            q.memcpy(full.data(), d_Y_buf, full.size() * sizeof(float)).wait_and_throw();
            canary_ok = true;
            for (size_t g = 0; g < guard_elems; ++g) {
                if (full[g] != kGuardCanary || full[guard_elems + y_elems + g] != kGuardCanary) {
                    canary_ok = false;
                }
            }
            CHECK(canary_ok);
            out.assign(full.begin() + static_cast<std::ptrdiff_t>(guard_elems),
                       full.begin() + static_cast<std::ptrdiff_t>(guard_elems + y_elems));
            return ms;
        };

        // Retain BOTH arm-1 and arm-2 outputs & canary verdicts for all 3 variants (all 6 outputs)!
        std::vector<float> y_lut1, y_ink1, y_swar1, y_swar2, y_ink2, y_lut2;
        bool c_lut1 = false, c_ink1 = false, c_swar1 = false, c_swar2 = false, c_ink2 = false, c_lut2 = false;
        const double t_lut1 = run_variant(std::integral_constant<Iq4DecodeVariant, Iq4DecodeVariant::DeviceLut>{}, y_lut1, c_lut1, 20);
        const double t_ink1 = run_variant(std::integral_constant<Iq4DecodeVariant, Iq4DecodeVariant::InklingConst>{}, y_ink1, c_ink1, 20);
        const double t_sw1 = run_variant(std::integral_constant<Iq4DecodeVariant, Iq4DecodeVariant::SwarTableFree>{}, y_swar1, c_swar1, 20);
        const double t_sw2 = run_variant(std::integral_constant<Iq4DecodeVariant, Iq4DecodeVariant::SwarTableFree>{}, y_swar2, c_swar2, 20);
        const double t_ink2 = run_variant(std::integral_constant<Iq4DecodeVariant, Iq4DecodeVariant::InklingConst>{}, y_ink2, c_ink2, 20);
        const double t_lut2 = run_variant(std::integral_constant<Iq4DecodeVariant, Iq4DecodeVariant::DeviceLut>{}, y_lut2, c_lut2, 20);

        // Sanity-check GPU reference y_lut1 against host DeviceLut reference on first 16 rows per batch
        // (within FP32 reduction-order tolerance), then enforce strict 0-ULP bit-exact equality across
        // ALL 6 ABBA outputs + ALL 6 guard-canary checks!
        const int check_rows = std::min(N, 16);
        std::vector<float> y_host_ref(static_cast<size_t>(M) * static_cast<size_t>(check_rows), 0.0f);
        gemm_iq4_xs_host<Iq4DecodeVariant::DeviceLut>(
            h_W.data(), h_X.data(), y_host_ref.data(), check_rows, K, M, nullptr, false, &h_lut);
        bool ref_close_ok = true;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < check_rows; ++n) {
                const float g_val = y_lut1[static_cast<size_t>(m) * N + n];
                const float h_val = y_host_ref[static_cast<size_t>(m) * check_rows + n];
                const float tol = 1e-3f * (1.0f + std::fabs(h_val));
                if (!std::isfinite(g_val) || std::fabs(g_val - h_val) > tol) {
                    ref_close_ok = false;
                }
            }
        }
        const bool eq_lut2 = bit_exact_f32_vec(y_lut1, y_lut2);
        const bool eq_ink1 = bit_exact_f32_vec(y_lut1, y_ink1);
        const bool eq_ink2 = bit_exact_f32_vec(y_lut1, y_ink2);
        const bool eq_swar1 = bit_exact_f32_vec(y_lut1, y_swar1);
        const bool eq_swar2 = bit_exact_f32_vec(y_lut1, y_swar2);
        const bool all_canaries_ok = c_lut1 && c_ink1 && c_swar1 && c_swar2 && c_ink2 && c_lut2;
        const bool all_ok = ref_close_ok && eq_lut2 && eq_ink1 && eq_ink2 && eq_swar1 && eq_swar2 && all_canaries_ok;

        CHECK(ref_close_ok);
        CHECK(eq_lut2);
        CHECK(eq_ink1);
        CHECK(eq_ink2);
        CHECK(eq_swar1);
        CHECK(eq_swar2);
        CHECK(all_canaries_ok);
        std::printf("GPU_ABBA M=%d N=%d K=%d: DeviceLut=%.4f ms, InklingConst=%.4f ms, SwarTableFree=%.4f ms (0-ULP=%s)\n",
                    M, N, K, 0.5 * (t_lut1 + t_lut2), 0.5 * (t_ink1 + t_ink2), 0.5 * (t_sw1 + t_sw2),
                    all_ok ? "PASS" : "FAIL");

        sycl::free(d_X, q);
        sycl::free(d_Y_buf, q);
    }

    sycl::free(d_W, q);
    sycl::free(d_lut, q);
}
#endif

} // namespace

int main() {
    test_exhaustive_byte_and_lcg_swar_proof();
    test_host_gemv_zero_ulp_parity();
#ifndef B70_SHARED_HOST_ONLY
    run_sycl_gpu_abba_and_parity();
#endif

    std::printf("test_iq4_xs_tablefree_693_gpu: %d/%d checks passed\n",
                g_checks - g_failures, g_checks);
    return (g_failures == 0) ? 0 : 1;
}
