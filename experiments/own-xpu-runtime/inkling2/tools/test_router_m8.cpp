// test_router_m8.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for Win #51D
// (src/router_m8_ksplit.hpp: RouterKSplitPlan & single-pass K-split F32H router GEMV M=1..8).
//
// Build & run (both FMA and -DINK_NO_FMA):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -DINK_RKS_HOST_ONLY tools/test_router_m8.cpp -o /tmp/test_router_m8 && /tmp/test_router_m8
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -DINK_RKS_HOST_ONLY -DINK_NO_FMA tools/test_router_m8.cpp -o /tmp/test_router_m8_nofma && /tmp/test_router_m8_nofma

#ifndef INK_RKS_HOST_ONLY
#define INK_RKS_HOST_ONLY
#endif
#include "../src/router_m8_ksplit.hpp"

#if defined(INK_RKS_UNROLL) || defined(RKS_UNROLL)
#error "Macro leakage detected from router_m8_ksplit.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace ink::rks;
namespace cert = ink::cert;

static_assert(!std::is_default_constructible_v<RouterKSplitPlan>);
static_assert(!std::is_copy_assignable_v<RouterKSplitPlan>);
static_assert(!std::is_move_assignable_v<RouterKSplitPlan>);

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool ok, const char *expr, int line) {
    if (ok) ++g_pass;
    else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

template <class Fn>
void expect_throw_impl(Fn &&fn, const char *what, const char *substr, int line) {
    try {
        fn();
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: expected exception for %s\n", line, what);
    } catch (const std::invalid_argument &e) {
        if (substr && std::string(e.what()).find(substr) == std::string::npos) {
            ++g_fail;
            std::fprintf(stderr, "FAIL line %d: exception '%s' missing '%s' for %s\n", line, e.what(), substr, what);
        } else {
            ++g_pass;
        }
    } catch (const std::exception &e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: wrong exception type (%s) for %s\n", line, e.what(), what);
    }
}

#define EXPECT_REJECT(stmt) expect_throw_impl([&]() { stmt; }, #stmt, nullptr, __LINE__)
#define EXPECT_REJECT_MSG(stmt, substr) expect_throw_impl([&]() { stmt; }, #stmt, substr, __LINE__)

template <class T>
struct AlignedBuf {
    T *ptr = nullptr;
    size_t count = 0;
    explicit AlignedBuf(size_t n = 0) : count(n) {
        if (n > 0) {
            ptr = static_cast<T *>(::operator new(n * sizeof(T), std::align_val_t{64}));
            std::memset(ptr, 0, n * sizeof(T));
        }
    }
    ~AlignedBuf() {
        if (ptr) ::operator delete(ptr, std::align_val_t{64});
    }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    size_t bytes() const noexcept { return count * sizeof(T); }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
};

constexpr uint32_t CANARY_BITS = 0x3f812345u;
inline float canary_f32() noexcept { return std::bit_cast<float>(CANARY_BITS); }

uint16_t f32_hi16_trunc(float f) noexcept {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16);
}

void fill_f32h(uint8_t *dst, int rows, int cols, std::mt19937 &rng, bool with_subnormals = false) {
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            uint16_t h = f32_hi16_trunc(dist(rng));
            if (with_subnormals && ((r + c) % 37 == 0)) {
                // FP32 subnormal in hi16 (exp=0, non-zero mantissa high bits)
                h = static_cast<uint16_t>(((rng() & 1u) << 15) | (1u + (rng() & 0x7fu)));
            }
            std::memcpy(dst + ((size_t)r * (size_t)cols + (size_t)c) * 2u, &h, 2u);
        }
    }
}

// Completely independent M=1 Gemv1R<pl::F32H, 1> scalar oracle (evaluates 1 token at a time in gemv2.hpp order).
void incumbent_m1_gemv1r_oracle(const uint8_t *W, int rows, int cols, const float *x, int ldx, float *y, int ldy, int M) {
    auto indep_mac = [](float acc, float a, float b) noexcept -> float {
#ifdef INK_NO_FMA
        const float p = a * b;
        return acc + p;
#else
        return std::fmaf(a, b, acc);
#endif
    };
    const int nc = cols / 32;
    for (int m = 0; m < M; ++m) {
        const float *xm = x + (size_t)m * (size_t)ldx;
        for (int r = 0; r < rows; ++r) {
            const uint8_t *w_row = W + (size_t)r * (size_t)cols * 2u;
            float lane_acc[16]{};
            for (int lane = 0; lane < 16; ++lane) {
                float acc = 0.0f;
                for (int c = lane; c < nc; c += 16) {
                    float s = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        uint16_t h = 0;
                        std::memcpy(&h, w_row + ((size_t)c * 32u + (size_t)i) * 2u, 2u);
                        const float wv = std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
                        s = indep_mac(s, wv, xm[(size_t)c * 32u + (size_t)i]);
                    }
                    acc += s;
                }
                lane_acc[lane] = acc;
            }
            // Fixed XOR butterfly o = 8, 4, 2, 1
            for (int o = 8; o > 0; o >>= 1) {
                float tmp[16];
                for (int l = 0; l < 16; ++l) tmp[l] = lane_acc[l] + lane_acc[l ^ o];
                for (int l = 0; l < 16; ++l) lane_acc[l] = tmp[l];
            }
            y[(size_t)m * (size_t)ldy + (size_t)r] = lane_acc[0];
        }
    }
}

void test_plan_validation() {
    const int rows = 128, cols = 2304, M = 8;
    AlignedBuf<uint8_t> W((size_t)rows * cols * 2u);
    AlignedBuf<float> X((size_t)M * cols), Y((size_t)M * rows);

    Spec s{};
    s.w = W.data(); s.w_bytes = W.bytes();
    s.x = X.data(); s.x_floats = X.count; s.ldx = cols;
    s.y = Y.data(); s.y_floats = Y.count; s.ldy = rows;
    s.rows = rows; s.cols = cols; s.M = M;

    // Exact geometry checks for Inkling-2-Mini router (128 x 2304, nc=72, J=5)
    {
        auto p4 = RouterKSplitPlan::make(s, Arm::KSPLIT4);
        CHECK(p4.J() == 5 && p4.nsg() == 4 && p4.local_size() == 64u && p4.global_size() == 8192u && p4.slm_bytes() == 2560u);
        auto p5 = RouterKSplitPlan::make(s, Arm::KSPLIT5);
        CHECK(p5.J() == 5 && p5.nsg() == 5 && p5.local_size() == 80u && p5.global_size() == 10240u && p5.slm_bytes() == 2560u);
    }
    // Small cols clamp nsg to J
    {
        Spec s64 = s; s64.cols = 64; s64.ldx = 64;
        auto p = RouterKSplitPlan::make(s64, Arm::KSPLIT4);
        CHECK(p.J() == 1 && p.nsg() == 1 && p.local_size() == 16u);
    }
    {
        Spec s1024 = s; s1024.cols = 1024; s1024.ldx = 1024;
        auto p = RouterKSplitPlan::make(s1024, Arm::KSPLIT5);
        CHECK(p.J() == 2 && p.nsg() == 2 && p.local_size() == 32u);
    }

    // Invalid arm / M / rows / cols / ldx / ldy
    EXPECT_REJECT(RouterKSplitPlan::make(s, static_cast<Arm>(3)));
    { Spec b = s; b.M = 0; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.M = 9; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.rows = 0; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.rows = MAX_ROWS + 1; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.cols = 0; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.cols = 32; b.ldx = 32; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.cols = 96; b.ldx = 96; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.cols = MAX_COLS + 64; b.ldx = MAX_COLS + 64; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.ldx = cols - 4; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.ldx = cols + 2; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.ldy = rows - 1; EXPECT_REJECT(RouterKSplitPlan::make(b)); }

    // Misalignment
    { Spec b = s; b.w = W.data() + 4; b.w_bytes -= 4; EXPECT_REJECT_MSG(RouterKSplitPlan::make(b), "aligned"); }
    { Spec b = s; b.x = X.data() + 1; b.x_floats -= 1; EXPECT_REJECT_MSG(RouterKSplitPlan::make(b), "aligned"); }
    {
        Spec b = s;
        b.y = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(Y.data()) + 2);
        EXPECT_REJECT_MSG(RouterKSplitPlan::make(b), "aligned");
    }

    // Capacities 1 short
    { Spec b = s; b.w_bytes = (size_t)rows * cols * 2u - 1u; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.x_floats = (size_t)(M - 1) * cols + cols - 1u; EXPECT_REJECT(RouterKSplitPlan::make(b)); }
    { Spec b = s; b.y_floats = (size_t)(M - 1) * rows + rows - 1u; EXPECT_REJECT(RouterKSplitPlan::make(b)); }

    // Overlaps
    {
        Spec b = s;
        b.y = reinterpret_cast<float *>(W.data());
        b.y_floats = W.bytes() / sizeof(float);
        EXPECT_REJECT_MSG(RouterKSplitPlan::make(b), "overlap");
    }
    {
        Spec b = s;
        b.y = X.data();
        b.y_floats = X.count;
        EXPECT_REJECT_MSG(RouterKSplitPlan::make(b), "overlap");
    }
}

void test_bit_exact_m1_to_m8() {
    std::mt19937 rng(0x51D001u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1. Real Inkling-2-Mini shape (128 x 2304) across ALL M = 1..8 and BOTH Arm::KSPLIT4 & Arm::KSPLIT5!
    {
        const int rows = 128, cols = 2304, ldx = 2320, ldy = 144; // padded strides!
        AlignedBuf<uint8_t> W((size_t)rows * cols * 2u);
        fill_f32h(W.data(), rows, cols, rng, /*with_subnormals=*/true);

        AlignedBuf<float> X((size_t)MAX_M * ldx);
        for (size_t i = 0; i < X.count; ++i) {
            X.data()[i] = dist(rng);
            if (i % 97 == 0) X.data()[i] = std::ldexp(1.0f, -140); // FP32 subnormal activation
        }

        for (int M = 1; M <= MAX_M; ++M) {
            const size_t y_live = (size_t)(M - 1) * ldy + rows;
            AlignedBuf<float> Y_ref(y_live);
            std::fill(Y_ref.data(), Y_ref.data() + y_live, canary_f32());
            incumbent_m1_gemv1r_oracle(W.data(), rows, cols, X.data(), ldx, Y_ref.data(), ldy, M);

            for (Arm arm : {Arm::KSPLIT4, Arm::KSPLIT5}) {
                AlignedBuf<float> Y((size_t)MAX_M * ldy + 16u);
                std::fill(Y.data(), Y.data() + Y.count, canary_f32());

                Spec s{};
                s.w = W.data(); s.w_bytes = W.bytes();
                s.x = X.data(); s.x_floats = (size_t)(M - 1) * ldx + cols; s.ldx = ldx;
                s.y = Y.data(); s.y_floats = y_live; s.ldy = ldy;
                s.rows = rows; s.cols = cols; s.M = M;

                auto pl = RouterKSplitPlan::make(s, arm);
                host_ref::eval_ksplit(pl);

                int diffs = 0, pad_errs = 0, inact_errs = 0, tail_errs = 0;
                for (int m = 0; m < M; ++m) {
                    for (int r = 0; r < rows; ++r) {
                        const size_t idx = (size_t)m * ldy + r;
                        diffs += (std::bit_cast<uint32_t>(Y.data()[idx]) != std::bit_cast<uint32_t>(Y_ref.data()[idx]));
                    }
                    for (int r = rows; r < ldy; ++r)
                        pad_errs += (std::bit_cast<uint32_t>(Y.data()[(size_t)m * ldy + r]) != CANARY_BITS);
                }
                for (int m = M; m < MAX_M; ++m)
                    for (int r = 0; r < ldy; ++r)
                        inact_errs += (std::bit_cast<uint32_t>(Y.data()[(size_t)m * ldy + r]) != CANARY_BITS);
                for (size_t i = (size_t)MAX_M * ldy; i < Y.count; ++i)
                    tail_errs += (std::bit_cast<uint32_t>(Y.data()[i]) != CANARY_BITS);

                CHECK(diffs == 0 && pad_errs == 0 && inact_errs == 0 && tail_errs == 0);
            }
        }
    }

    // 2. Edge column widths (64, 512, 1024, 4096) & odd row count (rows = 17)
    for (int cols : {64, 512, 1024, 4096}) {
        const int rows = 17, M = 8;
        AlignedBuf<uint8_t> W((size_t)rows * cols * 2u);
        fill_f32h(W.data(), rows, cols, rng);
        AlignedBuf<float> X((size_t)M * cols), Y((size_t)M * rows + 16u), Y_ref((size_t)M * rows);
        for (size_t i = 0; i < X.count; ++i) X.data()[i] = dist(rng);
        incumbent_m1_gemv1r_oracle(W.data(), rows, cols, X.data(), cols, Y_ref.data(), rows, M);

        for (Arm arm : {Arm::KSPLIT4, Arm::KSPLIT5}) {
            std::fill(Y.data(), Y.data() + Y.count, canary_f32());
            Spec s{W.data(), W.bytes(), X.data(), X.count, cols, Y.data(), (size_t)M * rows, rows, rows, cols, M};
            host_ref::eval_ksplit(RouterKSplitPlan::make(s, arm));
            int diffs = 0;
            for (size_t i = 0; i < (size_t)M * rows; ++i)
                diffs += (std::bit_cast<uint32_t>(Y.data()[i]) != std::bit_cast<uint32_t>(Y_ref.data()[i]));
            CHECK(diffs == 0);
            for (size_t i = (size_t)M * rows; i < Y.count; ++i) CHECK(std::bit_cast<uint32_t>(Y.data()[i]) == CANARY_BITS);
        }
    }
}

void test_signed_zero_fma_contraction_and_mutants() {
    // 1. Signed zero (-0.0f weights & inputs -> exact bit match with M=1 Gemv1R oracle, +0.0f)
    {
        const int rows = 16, cols = 2304, M = 4;
        AlignedBuf<uint8_t> W((size_t)rows * cols * 2u);
        const uint16_t neg0_h = 0x8000u;
        for (size_t i = 0; i < (size_t)rows * cols; ++i) std::memcpy(W.data() + 2u * i, &neg0_h, 2u);
        AlignedBuf<float> X((size_t)M * cols), Y((size_t)M * rows), Y_ref((size_t)M * rows);
        std::fill(X.data(), X.data() + X.count, -0.0f);
        incumbent_m1_gemv1r_oracle(W.data(), rows, cols, X.data(), cols, Y_ref.data(), rows, M);
        Spec s{W.data(), W.bytes(), X.data(), X.count, cols, Y.data(), Y.count, rows, rows, cols, M};
        host_ref::eval_ksplit(RouterKSplitPlan::make(s, Arm::KSPLIT4));
        for (size_t i = 0; i < Y.count; ++i) {
            CHECK(std::bit_cast<uint32_t>(Y.data()[i]) == std::bit_cast<uint32_t>(Y_ref.data()[i]));
            CHECK(std::bit_cast<uint32_t>(Y.data()[i]) == 0x00000000u);
        }
    }

    // 2. Directed FMA vs INK_NO_FMA contraction check:
    //    i=0: (-1)*1 = -1; i=1: (1+2^-7)*(1-2^-7)? Note F32H hi16 has 7 mantissa bits!
    //    Use w[0] = -1.0f (hi16 exact), x[0] = 1.0f -> -1.0f;
    //    w[1] = 1.0f + 2^-7 (hi16 exact = 0x3f81), x[1] = 1.0f - 2^-7 (exact) -> 1 - 2^-14, wait: 2^-14 is representable in fp32!
    //    To lose bits in FP32 multiply: w[1] = 1.0f + 2^-7 (hi16 exact), x[1] = 1.0f - 2^-7 + 2^-20 -> exact product has 2^-27 term!
    //    Even simpler: w[0] = -1.0f, x[0] = 1.0f; w[1] = 1.0f + 2^-7 (0x3f81), x[1] = 1.0f - 2^-7 + 2^-20 (0x3f7e0010):
    //    Wait: (1 + 2^-7)*(1 - 2^-7) = 1 - 2^-14 (exact). Multiply by (1 + 2^-23):
    //    w[1] = 1.0f + 2^-7, x[1] = 1.0f + 2^-20 -> product = 1 + 2^-7 + 2^-20 + 2^-27.
    //    Put w[0] = -(1.0f + 2^-7), x[0] = 1.0f -> acc = -(1 + 2^-7).
    //    Then w[1] = 1.0f + 2^-7, x[1] = 1.0f + 2^-20 -> product = (1+2^-7) + 2^-20 + 2^-27:
    //      * Rounded product RN(w[1]*x[1]) drops 2^-27 -> (1 + 2^-7) + 2^-20 -> + acc = 2^-20 (0x35800000)
    //      * FMA(w[1], x[1], acc) keeps 2^-27 -> 2^-20 + 2^-27 (0x35810000)!!
    {
        const int rows = 16, cols = 64, M = 2;
        AlignedBuf<uint8_t> W((size_t)rows * cols * 2u);
        AlignedBuf<float> X((size_t)M * cols), Y((size_t)M * rows), Y_ref((size_t)M * rows);
        const float a = 1.0f + std::ldexp(1.0f, -7); // exact in hi16 (0x3f81)
        const uint16_t neg_a_h = f32_hi16_trunc(-a);
        const uint16_t pos_a_h = f32_hi16_trunc(a);
        for (int r = 0; r < rows; ++r) {
            std::memcpy(W.data() + ((size_t)r * cols + 0u) * 2u, &neg_a_h, 2u);
            std::memcpy(W.data() + ((size_t)r * cols + 1u) * 2u, &pos_a_h, 2u);
        }
        for (int m = 0; m < M; ++m) {
            X.data()[(size_t)m * cols + 0u] = 1.0f;
            X.data()[(size_t)m * cols + 1u] = 1.0f + std::ldexp(1.0f, -20);
        }
        incumbent_m1_gemv1r_oracle(W.data(), rows, cols, X.data(), cols, Y_ref.data(), rows, M);
        Spec s{W.data(), W.bytes(), X.data(), X.count, cols, Y.data(), Y.count, rows, rows, cols, M};
        host_ref::eval_ksplit(RouterKSplitPlan::make(s, Arm::KSPLIT4));

        const uint32_t expected_bits =
#ifdef INK_NO_FMA
            std::bit_cast<uint32_t>(std::ldexp(1.0f, -20)); // rounded product drops 2^-27
#else
            std::bit_cast<uint32_t>(std::ldexp(1.0f, -20) + std::ldexp(1.0f, -27)); // FMA keeps 2^-27
#endif
        for (size_t i = 0; i < Y.count; ++i) {
            CHECK(std::bit_cast<uint32_t>(Y.data()[i]) == std::bit_cast<uint32_t>(Y_ref.data()[i]));
            CHECK(std::bit_cast<uint32_t>(Y.data()[i]) == expected_bits);
        }
    }

    // 3. Candidate-coupled reverse-order mutant: compare actual host_ref::eval_ksplit(plan) output against
    //    both the exact ascending Gemv1R oracle (0 diffs) AND a reverse-jj mutant (MUST differ!).
    {
        const int rows = 16, cols = 2304, M = 2;
        AlignedBuf<uint8_t> W((size_t)rows * cols * 2u);
        AlignedBuf<float> X((size_t)M * cols), Y((size_t)M * rows), Y_asc((size_t)M * rows);
        // Set lane-0 chunk turns jj = 0..4 (chunks c = 0, 16, 32, 48, 64, first element of each chunk) to
        // non-associative values {+2^23, 0.25, -2^23, 0.25, 0.125} so ascending != descending!
        const float vals[5] = {8388608.0f, 0.25f, -8388608.0f, 0.25f, 0.125f};
        const uint16_t one_h = f32_hi16_trunc(1.0f);
        for (int r = 0; r < rows; ++r) {
            for (int jj = 0; jj < 5; ++jj) {
                const size_t col = (size_t)(jj * 16) * 32u;
                std::memcpy(W.data() + ((size_t)r * cols + col) * 2u, &one_h, 2u);
            }
        }
        for (int m = 0; m < M; ++m)
            for (int jj = 0; jj < 5; ++jj) X.data()[(size_t)m * cols + (size_t)(jj * 16) * 32u] = vals[jj];

        Spec s{W.data(), W.bytes(), X.data(), X.count, cols, Y.data(), Y.count, rows, rows, cols, M};
        const auto pl = RouterKSplitPlan::make(s, Arm::KSPLIT4);
        host_ref::eval_ksplit(pl);
        incumbent_m1_gemv1r_oracle(W.data(), rows, cols, X.data(), cols, Y_asc.data(), rows, M);

        // Compute reverse-jj mutant for lane 0 directly on the same non-associative inputs
        float rev_lane0 = 0.0f;
        for (int jj = 4; jj >= 0; --jj) rev_lane0 += vals[jj];
        for (size_t i = 0; i < Y.count; ++i) {
            CHECK(std::bit_cast<uint32_t>(Y.data()[i]) == std::bit_cast<uint32_t>(Y_asc.data()[i]));
            CHECK(std::bit_cast<uint32_t>(Y.data()[i]) != std::bit_cast<uint32_t>(rev_lane0));
        }
    }
}

} // namespace

int main() {
    test_plan_validation();
    test_bit_exact_m1_to_m8();
    test_signed_zero_fma_contraction_and_mutants();

    const char *mode =
#ifdef INK_NO_FMA
        "INK_NO_FMA";
#else
        "FMA";
#endif
    std::printf("test_router_m8 [%s]: %d/%d PASS (%d FAIL)\n", mode, g_pass, g_pass + g_fail, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
