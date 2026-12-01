// test_out_q6_m28.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for Win #51B (src/out_q6_m28.hpp).
// Compile & run in BOTH FMA and -DINK_NO_FMA modes:
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror tools/test_out_q6_m28.cpp -o /tmp/test_out_q6_m28 && /tmp/test_out_q6_m28
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -DINK_NO_FMA tools/test_out_q6_m28.cpp -o /tmp/test_out_q6_m28_nf && /tmp/test_out_q6_m28_nf

#define INK_OQ6_HOST_ONLY 1
#include "../src/out_q6_m28.hpp"
#undef INK_OQ6_HOST_ONLY

// Verify zero macro leakage from out_q6_m28.hpp
#if defined(INK_OQ6_UNROLL)
#error "Macro leaked from out_q6_m28.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace oq6 = ink::oq6;

namespace {

int g_pass = 0, g_fail = 0;
uint64_t g_digest = 14695981039346656037ull;

void check(bool cond, const char *what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

template <class Fn>
void expect_throw(Fn &&fn, const char *what) {
    try {
        fn();
        ++g_fail;
        std::fprintf(stderr, "FAIL (did not throw invalid_argument): %s\n", what);
    } catch (const std::invalid_argument &) {
        ++g_pass;
    } catch (const std::exception &e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL (wrong exception '%s'): %s\n", e.what(), what);
    }
}

uint32_t fbits(float f) noexcept { return std::bit_cast<uint32_t>(f); }
float u2f(uint32_t u) noexcept { return std::bit_cast<float>(u); }

void mix_bytes(const void *p, size_t n) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        g_digest ^= static_cast<uint64_t>(b[i]);
        g_digest *= 1099511628211ull;
    }
}

template <class T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T *ptr = nullptr;
    size_t count = 0;
    void alloc(size_t n, size_t align = 64) {
        count = n;
        raw.assign(n * sizeof(T) + align + 64u, 0u);
        const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t aligned = (base + align - 1u) & ~(align - 1u);
        ptr = reinterpret_cast<T *>(aligned);
    }
    T *data() { return ptr; }
    const T *data() const { return ptr; }
    size_t size() const { return count; }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

inline size_t xlane_at_host(int i) noexcept {
    const int c = i / 32, r = i % 32, j = c / 16, l = c % 16, q = r / 4;
    return (static_cast<size_t>(j * 8 + q) * 16u + static_cast<size_t>(l)) * 4u + static_cast<size_t>(r % 4);
}

// Independent reference mirror of pl::Q6_KP::decode32 + GemvMultiM<M, true, true> (src/planar.hpp + src/multi.hpp).
void ref_gemv_multi_m_q6kp(const uint8_t *W, size_t rb, int rows, int cols,
                           const float *x_plain, int M, float *y, int ldy) {
    const int nc = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row = W + static_cast<size_t>(r) * rb;
        std::array<std::array<float, 16>, 8> acc{};
        for (int ln = 0; ln < 16; ++ln) {
            for (int c = ln; c < nc; c += 16) {
                // Exact pl::Q6_KP::decode32
                const int sb = c >> 3, ib = c & 7, n = ib >> 2, w = ib & 3;
                const uint8_t *ql = row + 128 * sb + 64 * n + 32 * (w & 1);
                const uint8_t *qh = row + cols / 2 + 64 * sb + 32 * n;
                const int8_t *sc = reinterpret_cast<const int8_t *>(row + cols / 2 + cols / 4) + 16 * sb + 8 * n + 2 * w;
                const float d = oq6::h2f_ptr(row + cols / 2 + cols / 4 + cols / 16 + 2 * sb);
                const int lo_shift = (w >> 1) * 4, hi_shift = 2 * w;
                const float ds[2] = {oq6::mul_f32(d, static_cast<float>(sc[0])),
                                     oq6::mul_f32(d, static_cast<float>(sc[1]))};
                float o[32];
                for (int i = 0; i < 8; ++i) {
                    uint32_t wl = 0, wh = 0;
                    std::memcpy(&wl, ql + 4 * i, 4);
                    std::memcpy(&wh, qh + 4 * i, 4);
                    const uint32_t q6 = ((wl >> lo_shift) & 0x0F0F0F0Fu) | (((wh >> hi_shift) & 0x03030303u) << 4);
                    for (int b = 0; b < 4; ++b) {
                        const uint8_t qb = static_cast<uint8_t>((q6 >> (8 * b)) & 0xFFu);
                        o[4 * i + b] = oq6::mul_f32(ds[i >> 2], oq6::sub_f32(static_cast<float>(qb), 32.0f));
                    }
                }
                for (int m = 0; m < M; ++m) {
                    const float *xv = x_plain + static_cast<size_t>(m) * static_cast<size_t>(cols) + static_cast<size_t>(32 * c);
                    float s = 0.0f;
                    for (int i = 0; i < 32; ++i) s = oq6::mac_f32(s, o[i], xv[i]);
                    acc[static_cast<size_t>(m)][static_cast<size_t>(ln)] =
                        oq6::add_f32(acc[static_cast<size_t>(m)][static_cast<size_t>(ln)], s);
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)] =
                oq6::host_sg_sum16(acc[static_cast<size_t>(m)]);
        }
    }
}

void fill_q6kp_rows(uint8_t *W, size_t rb, int rows, int cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    // Mix of normal, negative, subnormal, and -0.0f FP16 scales
    const uint16_t scales[8] = {0x2c00u, 0x3000u, 0x3400u, 0xbc00u, 0x0001u, 0x8000u, 0x3555u, 0xb123u};
    const int nsb = cols / 256;
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = W + static_cast<size_t>(r) * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int sb = 0; sb < nsb; ++sb) {
            const uint16_t sc = scales[(rng() + static_cast<uint64_t>(r + sb)) & 7u];
            uint8_t *dp = row + cols / 2 + cols / 4 + cols / 16 + 2 * sb;
            dp[0] = static_cast<uint8_t>(sc & 0xFFu);
            dp[1] = static_cast<uint8_t>(sc >> 8);
        }
    }
}

void test_plan_validation() {
    const int cols = 2304;
    const size_t rb = oq6::q6kp_min_rb(cols);
    const size_t lx = oq6::xlane_floats_exact(cols);
    check(rb == 1904u && lx == 2560u, "Inkling-2-Mini Q6_KP rb==1904 & xlane_floats==2560");

    // Verify Plan accepts production 1xB70 (201,024), TP=2 (100,512), TP=4 (50,256 & 49,290 rank-3 tail!) geometries
    // using synthetic valid extents (without actually dereferencing them)
    AlignedBuf<uint8_t> W;
    AlignedBuf<float> X, Y;
    const int rows = 64;
    W.alloc(static_cast<size_t>(rows) * rb, 64);
    X.alloc(8u * lx, 64);
    Y.alloc(8u * (static_cast<size_t>(rows) + 32u), 64);

    oq6::Spec base{};
    base.W = W.data(); base.rb = rb; base.w_bytes = W.size();
    base.x = X.data(); base.ldx = static_cast<int>(lx); base.x_floats = X.size();
    base.y = Y.data(); base.ldy = rows + 32; base.y_floats = Y.size();
    base.rows = rows; base.cols = cols; base.M = 8; base.arm = oq6::Arm::R2_STREAM;

    for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM}) {
        for (int M = oq6::M_MIN; M <= oq6::M_MAX; ++M) {
            auto s = base; s.arm = arm; s.M = M;
            const auto p = oq6::OutQ6Plan::make(s);
            check(p.valid() && p.arm() == arm && p.nwg() == 4u, "valid OutQ6Plan across M=2..8 & both arms");
        }
    }

    // Production shape validation via actual OutQ6Plan::make(...) (1xB70, TP=2, TP=4, Rank-3 tail, small/odd)
    for (int prod_rows : {201024, 100512, 50256, 50192, 49290, 1, 17}) {
        const size_t nsg = (static_cast<size_t>(prod_rows) + 1u) / 2u;
        const size_t exp_nwg = (nsg + 7u) / 8u;
        if (prod_rows <= 64) {
            auto s = base; s.rows = prod_rows; s.ldy = prod_rows;
            const auto p = oq6::OutQ6Plan::make(s);
            check(p.nwg() == exp_nwg, "OutQ6Plan exact nwg on small/odd row counts");
        } else {
            // Non-overlapping 64B-aligned synthetic device addresses (OutQ6Plan::make never dereferences pointers)
            const size_t w_cap = static_cast<size_t>(prod_rows) * rb;
            const size_t x_cap = 8u * lx;
            const size_t y_cap = 8u * static_cast<size_t>(prod_rows);
            for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM}) {
                oq6::Spec s{};
                s.W = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(0x100000000ull));
                s.rb = rb;
                s.w_bytes = w_cap;
                s.x = reinterpret_cast<const float *>(static_cast<uintptr_t>(0x200000000ull));
                s.ldx = static_cast<int>(lx);
                s.x_floats = x_cap;
                s.y = reinterpret_cast<float *>(static_cast<uintptr_t>(0x300000000ull));
                s.ldy = prod_rows;
                s.y_floats = y_cap;
                s.rows = prod_rows;
                s.cols = cols;
                s.M = 8;
                s.arm = arm;
                const auto p = oq6::OutQ6Plan::make(s);
                check(p.valid() && p.arm() == arm && p.nwg() == exp_nwg &&
                          p.nwg() * 16u >= static_cast<size_t>(prod_rows) &&
                          (p.nwg() - 1u) * 16u < static_cast<size_t>(prod_rows),
                      "OutQ6Plan::make accepts production 1xB70/TP=2/TP=4/tail row counts");
            }
        }
    }

    // Negative / fail-closed rejection checks
    expect_throw([&] { auto s = base; s.M = 1; (void)oq6::OutQ6Plan::make(s); }, "reject M=1");
    expect_throw([&] { auto s = base; s.M = 9; (void)oq6::OutQ6Plan::make(s); }, "reject M=9");
    expect_throw([&] { auto s = base; s.cols = 200; (void)oq6::OutQ6Plan::make(s); }, "reject cols < 256");
    expect_throw([&] { auto s = base; s.cols = 384; (void)oq6::OutQ6Plan::make(s); }, "reject cols % 256 != 0");
    expect_throw([&] { auto s = base; s.rows = 0; (void)oq6::OutQ6Plan::make(s); }, "reject rows == 0");
    expect_throw([&] { auto s = base; s.rows = oq6::ROWS_MAX + 1; (void)oq6::OutQ6Plan::make(s); }, "reject rows > ROWS_MAX");
    expect_throw([&] { auto s = base; s.rb = rb - 16u; (void)oq6::OutQ6Plan::make(s); }, "reject rb < q6kp_min_rb");
    expect_throw([&] { auto s = base; s.rb = rb + 8u; (void)oq6::OutQ6Plan::make(s); }, "reject rb % 16 != 0");
    expect_throw([&] { auto s = base; s.ldx = static_cast<int>(lx) - 4; (void)oq6::OutQ6Plan::make(s); }, "reject ldx < xlane_floats");
    expect_throw([&] { auto s = base; s.ldx = static_cast<int>(lx) + 2; (void)oq6::OutQ6Plan::make(s); }, "reject ldx % 4 != 0");
    expect_throw([&] { auto s = base; s.ldy = rows - 1; (void)oq6::OutQ6Plan::make(s); }, "reject ldy < rows");
    expect_throw([&] { auto s = base; s.W = nullptr; (void)oq6::OutQ6Plan::make(s); }, "reject null W");
    expect_throw([&] { auto s = base; s.W = W.data() + 4; (void)oq6::OutQ6Plan::make(s); }, "reject misaligned W");
    expect_throw([&] { auto s = base; s.x = X.data() + 1; (void)oq6::OutQ6Plan::make(s); }, "reject misaligned x");
    expect_throw([&] { auto s = base; s.y = nullptr; (void)oq6::OutQ6Plan::make(s); }, "reject null y");
    expect_throw([&] { auto s = base; s.w_bytes = static_cast<size_t>(rows) * rb - 1u; (void)oq6::OutQ6Plan::make(s); }, "reject short w_bytes");
    expect_throw([&] { auto s = base; s.x_floats = 7u * lx + lx - 1u; (void)oq6::OutQ6Plan::make(s); }, "reject short x_floats");
    expect_throw([&] { auto s = base; s.y_floats = 7u * static_cast<size_t>(s.ldy) + static_cast<size_t>(rows) - 1u; (void)oq6::OutQ6Plan::make(s); }, "reject short y_floats");
    expect_throw([&] { auto s = base; s.y = X.data(); s.y_floats = X.size(); (void)oq6::OutQ6Plan::make(s); }, "reject y overlapping x");
    expect_throw([&] { auto s = base; s.y = reinterpret_cast<float *>(W.data()); s.y_floats = W.size() / 4u; (void)oq6::OutQ6Plan::make(s); }, "reject y overlapping W");
    expect_throw([&] { auto s = base; s.arm = static_cast<oq6::Arm>(99); (void)oq6::OutQ6Plan::make(s); }, "reject invalid arm");
}

void test_bit_exact_parity() {
    // Test cols=2304 (exact Inkling-2-Mini E, partial tail turn j=4 with 8 active lanes) and cols=512 (exact 1 turn)
    constexpr uint32_t CANARY_F32 = 0x7fc0babeu;
    constexpr uint32_t POISON_X_NAN = 0x7fc0deadu; // poisons unwritten finl padding lanes (j*16 + ln >= nc)
    std::mt19937_64 rng(0x51B051Bull);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (int cols : {512, 2304}) {
        const size_t rb = oq6::q6kp_min_rb(cols);
        const size_t lx = oq6::xlane_floats_exact(cols);
        for (int rows : {1, 2, 7, 15, 16, 17, 33, 64}) {
            AlignedBuf<uint8_t> W;
            W.alloc(static_cast<size_t>(rows) * rb, 64);
            fill_q6kp_rows(W.data(), rb, rows, cols, 0x1000u + static_cast<uint64_t>(cols) * 13u + static_cast<uint64_t>(rows));

            // Plain inputs + xlane-repacked inputs (including -0.0f & subnormal lanes; unwritten tail lanes poisoned with NaN!)
            std::vector<float> x_plain(8u * static_cast<size_t>(cols), 0.0f);
            AlignedBuf<float> x_lane;
            const int ldx = static_cast<int>(lx) + 16; // test non-minimal ldx stride
            x_lane.alloc(8u * static_cast<size_t>(ldx), 64);
            std::fill_n(x_lane.data(), x_lane.size(), u2f(POISON_X_NAN));

            for (int m = 0; m < 8; ++m) {
                for (int i = 0; i < cols; ++i) {
                    float v = dist(rng);
                    if (m == 0 && (i % 64) == 0) v = -0.0f;
                    if (m == 1 && (i % 64) == 7) v = 1.40129846e-45f; // subnormal
                    if (m == 2 && i < 32) v = 0.0f;
                    x_plain[static_cast<size_t>(m) * static_cast<size_t>(cols) + static_cast<size_t>(i)] = v;
                    x_lane[static_cast<size_t>(m) * static_cast<size_t>(ldx) + xlane_at_host(i)] = v;
                }
            }

            const int ldy = rows + 13; // padded ldy with trailing canaries
            for (int M : {2, 3, 4, 5, 6, 7, 8}) {
                std::vector<float> y_ref(static_cast<size_t>(M) * static_cast<size_t>(ldy), u2f(CANARY_F32));
                ref_gemv_multi_m_q6kp(W.data(), rb, rows, cols, x_plain.data(), M, y_ref.data(), ldy);

                for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM}) {
                    AlignedBuf<float> y_got;
                    y_got.alloc(static_cast<size_t>(M) * static_cast<size_t>(ldy), 64);
                    std::fill_n(y_got.data(), y_got.size(), u2f(CANARY_F32));

                    oq6::Spec sp{};
                    sp.W = W.data(); sp.rb = rb; sp.w_bytes = W.size();
                    sp.x = x_lane.data(); sp.ldx = ldx; sp.x_floats = x_lane.size();
                    sp.y = y_got.data(); sp.ldy = ldy; sp.y_floats = y_got.size();
                    sp.rows = rows; sp.cols = cols; sp.M = M; sp.arm = arm;

                    oq6::eval_host(oq6::OutQ6Plan::make(sp));

                    int diffs = 0, canary_broken = 0;
                    for (int m = 0; m < M; ++m) {
                        for (int r = 0; r < ldy; ++r) {
                            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                            const uint32_t br = fbits(y_ref[idx]);
                            const uint32_t bg = fbits(y_got[idx]);
                            diffs += (br != bg);
                            if (r >= rows) canary_broken += (bg != CANARY_F32);
                        }
                    }
                    check(diffs == 0 && canary_broken == 0,
                          "OutQ6KM 0-ULP bit-exact vs pl::Q6_KP GemvMultiM & trailing canaries intact");
                    if (arm == oq6::Arm::R2_STREAM && cols == 2304 && rows == 33) {
                        mix_bytes(y_got.data(), y_got.size() * sizeof(float));
                    }
                }
            }
        }
    }

    // Production odd non-multiple-of-16 tail (rows = 49,290, 3,081 WGs -> last WG has 10 rows = 5 SGs!)
    // exercised end-to-end through OutQ6Plan::make + eval_host on BOTH arms.
    {
        const int cols = 256, rows = 49290, M = 2;
        const size_t rb = oq6::q6kp_min_rb(cols); // 224 B -> ~11.04 MB
        const size_t lx = oq6::xlane_floats_exact(cols);
        AlignedBuf<uint8_t> W;
        W.alloc(static_cast<size_t>(rows) * rb, 64);
        fill_q6kp_rows(W.data(), rb, rows, cols, 0x49290ull);
        std::vector<float> x_plain(static_cast<size_t>(M) * static_cast<size_t>(cols), 0.0f);
        AlignedBuf<float> x_lane;
        x_lane.alloc(static_cast<size_t>(M) * lx, 64);
        std::fill_n(x_lane.data(), x_lane.size(), u2f(POISON_X_NAN));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < cols; ++i) {
                const float v = dist(rng);
                x_plain[static_cast<size_t>(m) * static_cast<size_t>(cols) + static_cast<size_t>(i)] = v;
                x_lane[static_cast<size_t>(m) * lx + xlane_at_host(i)] = v;
            }
        }
        const int ldy = rows + 7;
        std::vector<float> y_ref(static_cast<size_t>(M) * static_cast<size_t>(ldy), u2f(CANARY_F32));
        ref_gemv_multi_m_q6kp(W.data(), rb, rows, cols, x_plain.data(), M, y_ref.data(), ldy);
        for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM}) {
            AlignedBuf<float> y_got;
            y_got.alloc(static_cast<size_t>(M) * static_cast<size_t>(ldy), 64);
            std::fill_n(y_got.data(), y_got.size(), u2f(CANARY_F32));
            oq6::Spec sp{W.data(), rb, W.size(), x_lane.data(), static_cast<int>(lx), x_lane.size(),
                         y_got.data(), ldy, y_got.size(), rows, cols, M, arm};
            const auto plan = oq6::OutQ6Plan::make(sp);
            check(plan.nwg() == 3081u, "rows=49290 exact nwg==3081");
            oq6::eval_host(plan);
            int diffs = 0, canary_broken = 0;
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < ldy; ++r) {
                    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                    diffs += (fbits(y_ref[idx]) != fbits(y_got[idx]));
                    if (r >= rows) canary_broken += (fbits(y_got[idx]) != CANARY_F32);
                }
            }
            check(diffs == 0 && canary_broken == 0, "rows=49290 tail 0-ULP bit-exact & trailing canaries intact");
        }
    }

    // Signed-zero exactness: all-zero Q6_KP weights (q = 32 -> 0.0f) x -0.0f input -> must match GemvMultiM bit-for-bit!
    {
        const int cols = 256, rows = 16, M = 4;
        const size_t rb = oq6::q6kp_min_rb(cols);
        const size_t lx = oq6::xlane_floats_exact(cols);
        AlignedBuf<uint8_t> W;
        W.alloc(static_cast<size_t>(rows) * rb, 64);
        // Set every q6 code to 32 (ql = 0x00, qh = 0xAA -> hi bits = 2 -> 2<<4 = 32), sc = 1, d = -0.0f (0x8000)
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = W.data() + static_cast<size_t>(r) * rb;
            std::memset(row, 0, rb);
            std::memset(row + cols / 2, 0xAA, cols / 4);
            std::memset(row + cols / 2 + cols / 4, 1, cols / 16);
            row[cols / 2 + cols / 4 + cols / 16 + 0] = 0x00u;
            row[cols / 2 + cols / 4 + cols / 16 + 1] = 0x80u; // -0.0f
        }
        std::vector<float> x_plain(static_cast<size_t>(M) * static_cast<size_t>(cols), -0.0f);
        AlignedBuf<float> x_lane;
        x_lane.alloc(static_cast<size_t>(M) * lx, 64);
        std::fill_n(x_lane.data(), x_lane.size(), u2f(POISON_X_NAN));
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < cols; ++i)
                x_lane[static_cast<size_t>(m) * lx + xlane_at_host(i)] = -0.0f;
        }
        std::vector<float> y_ref(static_cast<size_t>(M) * static_cast<size_t>(rows), 0.0f);
        ref_gemv_multi_m_q6kp(W.data(), rb, rows, cols, x_plain.data(), M, y_ref.data(), rows);

        for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM}) {
            AlignedBuf<float> y_got;
            y_got.alloc(static_cast<size_t>(M) * static_cast<size_t>(rows), 64);
            oq6::Spec sp{W.data(), rb, W.size(), x_lane.data(), static_cast<int>(lx), x_lane.size(),
                         y_got.data(), rows, y_got.size(), rows, cols, M, arm};
            oq6::eval_host(oq6::OutQ6Plan::make(sp));
            int diffs = 0;
            for (size_t i = 0; i < y_ref.size(); ++i) diffs += (fbits(y_ref[i]) != fbits(y_got[i]));
            check(diffs == 0, "OutQ6KM signed-zero exactness matches GemvMultiM bit-for-bit");
        }
    }
}

} // namespace

int main() {
    test_plan_validation();
    test_bit_exact_parity();
    std::printf("[test_out_q6_m28] mode=%s digest=0x%016llx PASS=%d FAIL=%d\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                (unsigned long long)g_digest, g_pass, g_fail);
    return g_fail ? 1 : 0;
}
