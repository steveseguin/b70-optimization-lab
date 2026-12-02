// test_df2_inj_gemv.cpp: Tier-0 pure-host ASan+UBSan test for Mega-Win #56A (src/df2_inj_gemv.hpp).
// Verifies fail-closed Plan validation and 0-ULP bit-exactness of all 4 Arms vs incumbent GemvMR<Q8_0P, 2, M>
// across M=1..8, cols in {32, 64, 256, 2304, 9216}, rows in {1, 3, 64, 65, 1024, 2304}, padded ldx/ldy,
// and NaN / +-Inf / +-0.0 / subnormal fp16 scales in BOTH FMA and -DINK_NO_FMA.
#define INK_DF2INJ_HOST_ONLY 1
#include "df2_inj_gemv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace df2 = ink::df2inj;

constexpr uint32_t GUARD_PAT_A = 0x7FC0DEADu;
constexpr uint32_t GUARD_PAT_B = 0x7FC0BEEFu;
constexpr size_t GUARD_EL = 32u;

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }
float ffrom(uint32_t u) noexcept { return std::bit_cast<float>(u); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

// Aligned host buffer (64B aligned so W/x/y satisfy 16B alignment).
template <class T>
struct AlignedBuf {
    T *ptr = nullptr;
    size_t n = 0;
    explicit AlignedBuf(size_t count) : n(count) {
        const size_t bytes = std::max<size_t>(64u, ((count * sizeof(T) + 63u) / 64u) * 64u);
        ptr = static_cast<T *>(std::aligned_alloc(64u, bytes));
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, bytes);
    }
    ~AlignedBuf() { std::free(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
};

size_t padded_rb(int cols) noexcept {
    const size_t min_rb = static_cast<size_t>(cols / 32) * df2::Q8P_BLK_BYTES;
    return ((min_rb + df2::W_ALIGN - 1u) / df2::W_ALIGN) * df2::W_ALIGN;
}

uint16_t encode_f16_normal(float v) noexcept {
    // Simple exact encoder for modest finite values (used for test weights)
    const uint32_t u = fbits(v);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp < -14) return sign;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint16_t he = static_cast<uint16_t>((exp + 15) << 10);
    const uint16_t hm = static_cast<uint16_t>(mant >> 13);
    return static_cast<uint16_t>(sign | he | hm);
}

void fill_q8p_random(uint8_t *W, int rows, int cols, size_t rb, uint64_t seed) noexcept {
    Rng rng(seed);
    const int nc = cols / 32;
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = W + static_cast<size_t>(r) * rb;
        for (int i = 0; i < cols; ++i) {
            row[i] = static_cast<uint8_t>(static_cast<int8_t>((int)(rng.next_u32() % 255u) - 127));
        }
        for (int c = 0; c < nc; ++c) {
            // Mix normal, negative, and near-unit scales so FMA vs NO_FMA differs meaningfully
            const float s = (rng.next_u32() & 7u) == 0u ? (rng.next_f32(-0.02f, 0.02f)) : rng.next_f32(-0.5f, 0.5f);
            const uint16_t dh = encode_f16_normal(s);
            std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
        }
        for (size_t pad = static_cast<size_t>(nc) * df2::Q8P_BLK_BYTES; pad < rb; ++pad) row[pad] = 0xAAu;
    }
}

void fill_x_random(float *x, int M, int cols, int ldx, uint64_t seed) noexcept {
    Rng rng(seed);
    for (int m = 0; m < M; ++m) {
        float *xm = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        for (int i = 0; i < cols; ++i) xm[i] = rng.next_f32(-2.0f, 2.0f);
        for (int i = cols; i < ldx; ++i) xm[i] = ffrom(0x7FC01234u); // poison padding (must never be read!)
    }
}

int g_pass = 0;
int g_fail = 0;

void expect_ok(bool cond, const char *what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

template <class Fn>
void expect_throws_invalid(Fn &&fn, const char *what) {
    try {
        fn();
        ++g_fail;
        std::fprintf(stderr, "FAIL (expected std::invalid_argument): %s\n", what);
    } catch (const std::invalid_argument &) {
        ++g_pass;
    } catch (const std::exception &e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL (wrong exception '%s'): %s\n", e.what(), what);
    }
}

void test_plan_validation() {
    constexpr int ROWS = 64, COLS = 256, M = 8;
    const size_t rb = padded_rb(COLS);
    AlignedBuf<uint8_t> W(static_cast<size_t>(ROWS) * rb + 64u);
    AlignedBuf<float> X(static_cast<size_t>(M) * COLS + 64u);
    AlignedBuf<float> Y(static_cast<size_t>(M) * ROWS + 64u);

    auto base_spec = [&]() {
        df2::Spec s{};
        s.W = W.data(); s.rb = rb; s.w_bytes = static_cast<size_t>(ROWS) * rb;
        s.rows = ROWS; s.cols = COLS; s.M = M;
        s.x = X.data(); s.ldx = COLS; s.x_cap = static_cast<size_t>(M) * COLS;
        s.y = Y.data(); s.ldy = ROWS; s.y_cap = static_cast<size_t>(M) * ROWS;
        s.sgw = 0;
        return s;
    };

    // Valid default & all 4 arms
    for (int a = 0; a < df2::NUM_ARMS; ++a) {
        const auto arm = static_cast<df2::Arm>(a);
        const df2::Plan p = df2::Plan::make(base_spec(), arm);
        expect_ok(p.arm() == arm && p.sgw() == df2::arm_default_sgw(arm), "Plan valid default arm");
    }
    // Valid explicit sgw in {1, 2, 4, 8}
    for (int sgw : {1, 2, 4, 8}) {
        auto s = base_spec();
        s.sgw = sgw;
        const df2::Plan p = df2::Plan::make(s, df2::Arm::R1_SEQ_G128);
        expect_ok(p.sgw() == sgw, "Plan valid explicit sgw");
    }
    // Valid packed adjacent non-overlapping arena [W | X | Y]
    {
        const size_t wb = static_cast<size_t>(ROWS) * rb;
        const size_t xb = static_cast<size_t>(M) * COLS * sizeof(float);
        const size_t yb = static_cast<size_t>(M) * ROWS * sizeof(float);
        AlignedBuf<uint8_t> arena(wb + xb + yb + 64u);
        df2::Spec s = base_spec();
        s.W = arena.data();
        s.x = reinterpret_cast<const float *>(arena.data() + wb);
        s.y = reinterpret_cast<float *>(arena.data() + wb + xb);
        const df2::Plan p = df2::Plan::make(s, df2::Arm::R2_SEQ_G128);
        expect_ok(p.spec().W == arena.data(), "Plan valid adjacent non-overlapping arena");
    }

    // Invalid Arm
    expect_throws_invalid([&] { (void)df2::Plan::make(base_spec(), static_cast<df2::Arm>(-1)); }, "invalid Arm -1");
    expect_throws_invalid([&] { (void)df2::Plan::make(base_spec(), static_cast<df2::Arm>(df2::NUM_ARMS)); }, "invalid Arm NUM_ARMS");

    // Invalid M
    for (int bad_m : {-1, 0, 9, 16}) {
        auto s = base_spec(); s.M = bad_m;
        expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "invalid M");
    }
    // Invalid rows
    for (int bad_r : {-1, 0, INT_MAX}) {
        auto s = base_spec(); s.rows = bad_r;
        expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "invalid rows");
    }
    // Invalid cols
    for (int bad_c : {-32, 0, 16, 48}) {
        auto s = base_spec(); s.cols = bad_c;
        expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "invalid cols");
    }
    // Invalid sgw
    for (int bad_sgw : {-1, 3, 5, 16}) {
        auto s = base_spec(); s.sgw = bad_sgw;
        expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "invalid sgw");
    }
    // Invalid rb
    { auto s = base_spec(); s.rb = rb - 16u; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "rb < min_rb"); }
    { auto s = base_spec(); s.rb = rb + 8u; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "rb misaligned"); }
    // Invalid ldx / ldy
    { auto s = base_spec(); s.ldx = COLS - 4; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "ldx < cols"); }
    { auto s = base_spec(); s.ldx = COLS + 2; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "ldx % 4 != 0"); }
    { auto s = base_spec(); s.ldy = ROWS - 1; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "ldy < rows"); }
    // Null / misaligned pointers
    { auto s = base_spec(); s.W = nullptr; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "W null"); }
    { auto s = base_spec(); s.W = W.data() + 8; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "W misaligned"); }
    { auto s = base_spec(); s.x = nullptr; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "x null"); }
    { auto s = base_spec(); s.x = X.data() + 1; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "x misaligned"); }
    { auto s = base_spec(); s.y = nullptr; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y null"); }
    { auto s = base_spec(); s.y = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(Y.data()) + 2);
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y misaligned"); }
    // Undersized capacities (off-by-1)
    { auto s = base_spec(); s.w_bytes -= 1u; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "w_bytes short"); }
    { auto s = base_spec(); s.x_cap -= 1u; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "x_cap short"); }
    { auto s = base_spec(); s.y_cap -= 1u; expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y_cap short"); }
    // 64-bit overflow & address wrap
    { auto s = base_spec(); s.rb = std::numeric_limits<size_t>::max() - 15u; s.w_bytes = std::numeric_limits<size_t>::max();
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "W size overflow"); }
    { auto s = base_spec(); s.w_bytes = std::numeric_limits<size_t>::max();
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "W addr wrap"); }
    { auto s = base_spec(); s.x_cap = std::numeric_limits<size_t>::max() / 2u;
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "x cap overflow/wrap"); }
    { auto s = base_spec(); s.y_cap = std::numeric_limits<size_t>::max() / 2u;
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y cap overflow/wrap"); }
    // Overlap between y and W / x
    { auto s = base_spec(); s.y = reinterpret_cast<float *>(W.data());
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y overlaps W exact"); }
    { auto s = base_spec(); s.y = reinterpret_cast<float *>(W.data() + static_cast<size_t>(ROWS) * rb - 16u);
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y overlaps W tail"); }
    { auto s = base_spec(); s.y = const_cast<float *>(X.data());
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y overlaps x exact"); }
    { auto s = base_spec(); s.y = const_cast<float *>(X.data() + (static_cast<size_t>(M) * COLS - 4u));
      expect_throws_invalid([&] { (void)df2::Plan::make(s); }, "y overlaps x tail"); }
}

void check_case(int rows, int cols, int M, int ldx, int ldy, uint64_t seed, int edge_mode, uint64_t &digest) {
    const size_t rb = padded_rb(cols);
    const size_t w_bytes = static_cast<size_t>(rows) * rb;
    const size_t x_el = static_cast<size_t>(M) * static_cast<size_t>(ldx);
    const size_t y_el = static_cast<size_t>(M) * static_cast<size_t>(ldy);

    AlignedBuf<uint8_t> W(w_bytes);
    AlignedBuf<float> X(x_el);
    fill_q8p_random(W.data(), rows, cols, rb, seed);
    fill_x_random(X.data(), M, cols, ldx, seed + 101u);

    if (edge_mode == 1) {
        // Signed zero: -0.0h scales and +0.0f / -0.0f activations
        const int nc = cols / 32;
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = W.data() + static_cast<size_t>(r) * rb;
            std::memset(row, 0, static_cast<size_t>(cols));
            for (int c = 0; c < nc; ++c) {
                const uint16_t dh = (c & 1) ? 0x8000u : 0x0000u; // -0.0h / +0.0h
                std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
            }
        }
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < cols; ++i) {
                X.data()[static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(i)] =
                    ((m + i) & 1) ? -0.0f : +0.0f;
            }
        }
    } else if (edge_mode == 2) {
        // Subnormal fp16 scales, max finite fp16 -> Inf, -Inf, and qNaN in both W scales and X
        const int nc = cols / 32;
        const uint16_t special_d[8] = {0x0001u, 0x8001u, 0x03FFu, 0x83FFu, 0x7BFFu, 0xFBFFu, 0x7C00u, 0x7E01u};
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = W.data() + static_cast<size_t>(r) * rb;
            for (int c = 0; c < nc; ++c) {
                const uint16_t dh = special_d[(r + c) & 7];
                std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
            }
        }
        for (int m = 0; m < M; ++m) {
            float *xm = X.data() + static_cast<size_t>(m) * static_cast<size_t>(ldx);
            if (cols >= 4) {
                xm[0] = std::numeric_limits<float>::infinity();
                xm[1] = -std::numeric_limits<float>::infinity();
                xm[2] = ffrom(0x7FC01337u);
                xm[3] = -0.0f;
            }
        }
    } else if (edge_mode == 3) {
        // Cancellation stress: adjacent near-canceling products to expose any FMA vs NO_FMA or reordering drift
        const int nc = cols / 32;
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = W.data() + static_cast<size_t>(r) * rb;
            for (int i = 0; i < cols; ++i) {
                row[i] = static_cast<uint8_t>(static_cast<int8_t>((i & 1) ? -127 : 127));
            }
            for (int c = 0; c < nc; ++c) {
                const uint16_t dh = 0x3C01u; // 1.0 + 2^-10
                std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(c) * 2u, &dh, 2u);
            }
        }
        for (int m = 0; m < M; ++m) {
            float *xm = X.data() + static_cast<size_t>(m) * static_cast<size_t>(ldx);
            for (int i = 0; i < cols; ++i) {
                xm[i] = (i & 1) ? (1.0f + 1e-6f * static_cast<float>((m + 1) * ((i & 7) + 1)))
                                : (1.0f - 1e-6f * static_cast<float>((m + 1) * ((i & 7) + 1)));
            }
        }
    }

    const size_t y_tot = GUARD_EL + y_el + GUARD_EL;
    AlignedBuf<float> Yref(y_tot);
    for (size_t i = 0; i < y_tot; ++i) Yref.data()[i] = ffrom(GUARD_PAT_A);

    df2::Spec ref_s{};
    ref_s.W = W.data(); ref_s.rb = rb; ref_s.w_bytes = w_bytes;
    ref_s.rows = rows; ref_s.cols = cols; ref_s.M = M;
    ref_s.x = X.data(); ref_s.ldx = ldx; ref_s.x_cap = x_el;
    ref_s.y = Yref.data() + GUARD_EL; ref_s.ldy = ldy; ref_s.y_cap = y_el;
    const df2::Plan ref_p = df2::Plan::make(ref_s, df2::Arm::R1_SEQ_G128);
    df2::host_ref::eval_incumbent_gemvmr(ref_p);

    for (int a = 0; a < df2::NUM_ARMS; ++a) {
        const auto arm = static_cast<df2::Arm>(a);
        AlignedBuf<float> Ycand(y_tot);
        for (size_t i = 0; i < y_tot; ++i) Ycand.data()[i] = ffrom(GUARD_PAT_B);

        df2::Spec cs = ref_s;
        cs.y = Ycand.data() + GUARD_EL;
        const df2::Plan cp = df2::Plan::make(cs, arm);
        df2::host_ref::eval_arm(cp);

        int diffs = 0, guard_err = 0, pad_err = 0;
        for (size_t i = 0; i < GUARD_EL; ++i) {
            if (fbits(Ycand.data()[i]) != GUARD_PAT_B) ++guard_err;
            if (fbits(Ycand.data()[GUARD_EL + y_el + i]) != GUARD_PAT_B) ++guard_err;
        }
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < rows; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                const float vr = Yref.data()[idx];
                const float vc = Ycand.data()[idx];
                const uint32_t br = fbits(vr);
                const uint32_t bc = fbits(vc);
                const bool both_nan = std::isnan(vr) && std::isnan(vc);
                if (!both_nan && br != bc) ++diffs;
                if (bc == GUARD_PAT_B) ++diffs; // poison sentinel must never survive in output
                const uint32_t hbits = both_nan ? 0x7FC00000u : bc;
                digest = fnv1a_u64(&hbits, sizeof(hbits), digest);
            }
            for (int r = rows; r < ldy; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                if (fbits(Ycand.data()[idx]) != GUARD_PAT_B) ++pad_err;
            }
        }
        if (diffs == 0 && guard_err == 0 && pad_err == 0) {
            ++g_pass;
        } else {
            ++g_fail;
            std::fprintf(stderr, "FAIL exact arm=%s rows=%d cols=%d M=%d ldx=%d ldy=%d edge=%d diffs=%d guard=%d pad=%d\n",
                         df2::arm_name(arm), rows, cols, M, ldx, ldy, edge_mode, diffs, guard_err, pad_err);
        }
    }
}

void test_h2f_exhaustive_spot() {
    // Verify host_h2f_u16 on canonical IEEE-754 half bit patterns
    expect_ok(fbits(df2::detail::host_h2f_u16(0x0000u)) == 0x00000000u, "h2f +0.0");
    expect_ok(fbits(df2::detail::host_h2f_u16(0x8000u)) == 0x80000000u, "h2f -0.0");
    expect_ok(fbits(df2::detail::host_h2f_u16(0x3C00u)) == fbits(1.0f), "h2f 1.0");
    expect_ok(fbits(df2::detail::host_h2f_u16(0xBC00u)) == fbits(-1.0f), "h2f -1.0");
    expect_ok(fbits(df2::detail::host_h2f_u16(0x0001u)) == fbits(1.0f / 16777216.0f), "h2f +min_subnorm");
    expect_ok(fbits(df2::detail::host_h2f_u16(0x8001u)) == fbits(-1.0f / 16777216.0f), "h2f -min_subnorm");
    expect_ok(fbits(df2::detail::host_h2f_u16(0x7BFFu)) == fbits(65504.0f), "h2f max_finite");
    expect_ok(fbits(df2::detail::host_h2f_u16(0x7C00u)) == 0x7F800000u, "h2f +Inf");
    expect_ok(fbits(df2::detail::host_h2f_u16(0xFC00u)) == 0xFF800000u, "h2f -Inf");
    expect_ok(std::isnan(df2::detail::host_h2f_u16(0x7E00u)), "h2f qNaN");
}

} // namespace

int main() {
    test_h2f_exhaustive_spot();
    test_plan_validation();

    uint64_t digest = 14695981039346656037ull;

    // 1. All M=1..8 across cols in {32, 64, 256} and odd/even rows in {1, 3, 64, 65}, tight & padded strides
    for (int M = 1; M <= 8; ++M) {
        check_case(1, 32, M, 32, 1, 1000u + (uint64_t)M, 0, digest);
        check_case(3, 64, M, 80, 11, 2000u + (uint64_t)M, 0, digest);
        check_case(64, 256, M, 256, 64, 3000u + (uint64_t)M, 0, digest);
        check_case(65, 256, M, 272, 77, 4000u + (uint64_t)M, 0, digest);
    }

    // 2. Edge FP cases (signed-zero, subnormal/Inf/NaN, FMA vs NO_FMA cancellation) across M=1, 2, 7, 8
    for (int M : {1, 2, 7, 8}) {
        for (int edge : {1, 2, 3}) {
            check_case(17, 256, M, 272, 23, 5000u + (uint64_t)(M * 10 + edge), edge, digest);
        }
    }

    // 3. Exact DFlash2 production shapes (1024x2304 K/V and 2304x9216 FC) at M=1, 4, 8 (tight & padded)
    check_case(1024, 2304, 1, 2304, 1024, 6001u, 0, digest);
    check_case(1024, 2304, 4, 2320, 1037, 6004u, 0, digest);
    check_case(1024, 2304, 8, 2304, 1024, 6008u, 0, digest);
    check_case(2304, 9216, 1, 9216, 2304, 7001u, 0, digest);
    check_case(2304, 9216, 8, 9216, 2304, 7008u, 0, digest);
    check_case(2304, 9216, 8, 9216, 2304, 7018u, 3, digest);

    std::printf("[test_df2_inj_gemv] mode=%s PASS=%d FAIL=%d digest=0x%016llx\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                g_pass, g_fail, (unsigned long long)digest);
    return g_fail == 0 ? 0 : 1;
}
