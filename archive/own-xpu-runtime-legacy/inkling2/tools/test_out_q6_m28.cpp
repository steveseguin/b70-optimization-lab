// test_out_q6_m28.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for Win #51B + Win #52A (src/out_q6_m28.hpp).
// Compile & run in BOTH FMA and -DINK_NO_FMA modes:
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror tools/test_out_q6_m28.cpp -o /tmp/test_out_q6_m28 && /tmp/test_out_q6_m28
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -DINK_NO_FMA tools/test_out_q6_m28.cpp -o /tmp/test_out_q6_m28_nf && /tmp/test_out_q6_m28_nf

#ifndef INK_OQ6_HOST_ONLY
#define INK_OQ6_HOST_ONLY 1
#endif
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

    for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM, oq6::Arm::R4_STREAM_256}) {
        const size_t exp_nwg64 = (arm == oq6::Arm::R4_STREAM_256) ? 2u : 4u;
        for (int M = oq6::M_MIN; M <= oq6::M_MAX; ++M) {
            auto s = base; s.arm = arm; s.M = M;
            const auto p = oq6::OutQ6Plan::make(s);
            check(p.valid() && p.arm() == arm && p.nwg() == exp_nwg64, "valid OutQ6Plan across M=2..8 & all 3 arms");
        }
    }

    // Production shape validation via actual OutQ6Plan::make(...) (1xB70, TP=2, TP=4, Rank-3 tail, small/odd/WG-boundary)
    for (int prod_rows : {201024, 197120, 100512, 98560, 50256, 50192, 49290, 49280, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33}) {
        for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM, oq6::Arm::R4_STREAM_256}) {
            const size_t r_wg = static_cast<size_t>(oq6::rows_per_sg(arm)) * static_cast<size_t>(oq6::SGW);
            const size_t exp_nwg = (static_cast<size_t>(prod_rows) + r_wg - 1u) / r_wg;
            if (prod_rows <= 64) {
                auto s = base; s.arm = arm; s.rows = prod_rows; s.ldy = prod_rows;
                const auto p = oq6::OutQ6Plan::make(s);
                check(p.valid() && p.arm() == arm && p.nwg() == exp_nwg &&
                          p.nwg() * r_wg >= static_cast<size_t>(prod_rows) &&
                          (p.nwg() - 1u) * r_wg < static_cast<size_t>(prod_rows),
                      "OutQ6Plan exact nwg on small/odd/boundary row counts across all 3 arms");
            } else {
                // Non-overlapping 64B-aligned synthetic device addresses (OutQ6Plan::make never dereferences pointers)
                const size_t w_cap = static_cast<size_t>(prod_rows) * rb;
                const size_t x_cap = 8u * lx;
                const size_t y_cap = 8u * static_cast<size_t>(prod_rows);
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
                          p.nwg() * r_wg >= static_cast<size_t>(prod_rows) &&
                          (p.nwg() - 1u) * r_wg < static_cast<size_t>(prod_rows),
                      "OutQ6Plan::make accepts production 1xB70/TP=2/TP=4/tail row counts across all 3 arms");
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
    expect_throw([&] { auto s = base; s.arm = static_cast<oq6::Arm>(-1); (void)oq6::OutQ6Plan::make(s); }, "reject invalid arm -1");
    expect_throw([&] { auto s = base; s.arm = static_cast<oq6::Arm>(3); (void)oq6::OutQ6Plan::make(s); }, "reject invalid arm 3");
    expect_throw([&] { auto s = base; s.arm = static_cast<oq6::Arm>(99); (void)oq6::OutQ6Plan::make(s); }, "reject invalid arm 99");
    expect_throw([&] { auto s = base; s.arm = oq6::Arm::R4_STREAM_256; s.M = 9; (void)oq6::OutQ6Plan::make(s); }, "reject R4_STREAM_256 M=9");
    expect_throw([&] { auto s = base; s.arm = oq6::Arm::R4_STREAM_256; s.rows = 0; (void)oq6::OutQ6Plan::make(s); }, "reject R4_STREAM_256 rows==0");
    expect_throw([&] { auto s = base; s.arm = oq6::Arm::R4_STREAM_256; s.w_bytes = static_cast<size_t>(rows) * rb - 1u; (void)oq6::OutQ6Plan::make(s); }, "reject R4_STREAM_256 short w_bytes");
}

void test_bit_exact_parity() {
    // Test cols=2304 (exact Inkling-2-Mini E, partial tail turn j=4 with 8 active lanes), cols=512 (exact 1 turn),
    // and non-2304 widths {1536, 3072, 4096} including odd/boundary row counts such as 31.
    constexpr uint32_t CANARY_F32 = 0x7fc0babeu;
    constexpr uint32_t POISON_X_NAN = 0x7fc0deadu; // poisons unwritten finl padding lanes (j*16 + ln >= nc)
    constexpr size_t Y_TAIL_GUARD = 256u;
    std::mt19937_64 rng(0x51B051Bull);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (int cols : {512, 1536, 2304, 3072, 4096}) {
        const size_t rb = oq6::q6kp_min_rb(cols);
        const size_t lx = oq6::xlane_floats_exact(cols);
        const std::vector<int> row_list =
            (cols == 512 || cols == 2304) ? std::vector<int>{1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64}
                                          : std::vector<int>{1, 3, 4, 7, 15, 31, 33};
        for (int rows : row_list) {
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
            const size_t y_guard_len = static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(ldy) + Y_TAIL_GUARD;
            for (int M : {2, 3, 4, 5, 6, 7, 8}) {
                std::vector<float> y_ref(y_guard_len, u2f(CANARY_F32));
                ref_gemv_multi_m_q6kp(W.data(), rb, rows, cols, x_plain.data(), M, y_ref.data(), ldy);

                for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM, oq6::Arm::R4_STREAM_256}) {
                    AlignedBuf<float> y_got;
                    y_got.alloc(y_guard_len, 64);
                    std::fill_n(y_got.data(), y_got.size(), u2f(CANARY_F32));

                    oq6::Spec sp{};
                    sp.W = W.data(); sp.rb = rb; sp.w_bytes = W.size();
                    sp.x = x_lane.data(); sp.ldx = ldx; sp.x_floats = x_lane.size();
                    sp.y = y_got.data(); sp.ldy = ldy; sp.y_floats = static_cast<size_t>(M) * static_cast<size_t>(ldy);
                    sp.rows = rows; sp.cols = cols; sp.M = M; sp.arm = arm;

                    oq6::eval_host(oq6::OutQ6Plan::make(sp));

                    int diffs = 0, canary_broken = 0, nonfinite = 0;
                    for (int m = 0; m < M; ++m) {
                        for (int r = 0; r < ldy; ++r) {
                            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                            const uint32_t br = fbits(y_ref[idx]);
                            const uint32_t bg = fbits(y_got[idx]);
                            diffs += (br != bg);
                            if (r < rows) {
                                nonfinite += (!std::isfinite(y_got[idx]) || !std::isfinite(y_ref[idx]));
                            } else {
                                canary_broken += (bg != CANARY_F32);
                            }
                        }
                    }
                    // Verify inactive vectors [M..7] and trailing guard past 8*ldy are untouched.
                    for (size_t idx = static_cast<size_t>(M) * static_cast<size_t>(ldy); idx < y_guard_len; ++idx) {
                        canary_broken += (fbits(y_got[idx]) != CANARY_F32);
                    }
                    check(diffs == 0 && canary_broken == 0 && nonfinite == 0,
                          "OutQ6KM 0-ULP bit-exact finite vs pl::Q6_KP GemvMultiM & trailing/guard canaries intact");
                    if (arm == oq6::Arm::R2_STREAM && cols == 2304 && rows == 33) {
                        mix_bytes(y_got.data(), static_cast<size_t>(M) * static_cast<size_t>(ldy) * sizeof(float));
                    }
                }
            }
        }
    }

    // Large production & odd-tail row counts exercised end-to-end through OutQ6Plan::make + eval_host at cols=256:
    //   49,280 (R2=3080, R4=1540), 49,290 (odd non-mul-16/non-mul-32: R2=3081, R4=1541),
    //   98,560 (R2=6160, R4=3080), 197,120 (R2=12320, R4=6160).
    {
        const int cols = 256;
        const int max_rows = 197120;
        const size_t rb = oq6::q6kp_min_rb(cols); // 224 B -> ~44.15 MB for 197,120 rows
        const size_t lx = oq6::xlane_floats_exact(cols);
        AlignedBuf<uint8_t> W;
        W.alloc(static_cast<size_t>(max_rows) * rb, 64);
        fill_q6kp_rows(W.data(), rb, max_rows, cols, 0x49290ull);
        std::vector<float> x_plain(static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(cols), 0.0f);
        AlignedBuf<float> x_lane;
        x_lane.alloc(static_cast<size_t>(oq6::M_MAX) * lx, 64);
        std::fill_n(x_lane.data(), x_lane.size(), u2f(POISON_X_NAN));
        for (int m = 0; m < oq6::M_MAX; ++m) {
            for (int i = 0; i < cols; ++i) {
                const float v = dist(rng);
                x_plain[static_cast<size_t>(m) * static_cast<size_t>(cols) + static_cast<size_t>(i)] = v;
                x_lane[static_cast<size_t>(m) * lx + xlane_at_host(i)] = v;
            }
        }
        for (int rows : {49280, 49290, 98560, 197120}) {
            const int ldy = rows + 7;
            const std::vector<int> m_list = (rows == 49290) ? std::vector<int>{2} : std::vector<int>{2, 8};
            const std::vector<oq6::Arm> arm_list =
                (rows == 49290) ? std::vector<oq6::Arm>{oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM, oq6::Arm::R4_STREAM_256}
                                : std::vector<oq6::Arm>{oq6::Arm::R2_STREAM, oq6::Arm::R4_STREAM_256};
            for (int M : m_list) {
                const size_t active_nf = static_cast<size_t>(M) * static_cast<size_t>(ldy);
                const size_t y_guard_len = active_nf + Y_TAIL_GUARD;
                std::vector<float> y_ref(y_guard_len, u2f(CANARY_F32));
                ref_gemv_multi_m_q6kp(W.data(), rb, rows, cols, x_plain.data(), M, y_ref.data(), ldy);
                for (auto arm : arm_list) {
                    AlignedBuf<float> y_got;
                    y_got.alloc(y_guard_len, 64);
                    std::fill_n(y_got.data(), y_got.size(), u2f(CANARY_F32));
                    oq6::Spec sp{W.data(), rb, static_cast<size_t>(rows) * rb,
                                 x_lane.data(), static_cast<int>(lx), x_lane.size(),
                                 y_got.data(), ldy, active_nf, rows, cols, M, arm};
                    const auto plan = oq6::OutQ6Plan::make(sp);
                    const size_t r_wg = static_cast<size_t>(oq6::rows_per_sg(arm)) * static_cast<size_t>(oq6::SGW);
                    const size_t exp_nwg = (static_cast<size_t>(rows) + r_wg - 1u) / r_wg;
                    check(plan.nwg() == exp_nwg, "large/tail row count exact nwg");
                    oq6::eval_host(plan);
                    int diffs = 0, canary_broken = 0, nonfinite = 0;
                    for (int m = 0; m < M; ++m) {
                        for (int r = 0; r < ldy; ++r) {
                            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                            diffs += (fbits(y_ref[idx]) != fbits(y_got[idx]));
                            if (r < rows) nonfinite += (!std::isfinite(y_got[idx]) || !std::isfinite(y_ref[idx]));
                            else canary_broken += (fbits(y_got[idx]) != CANARY_F32);
                        }
                    }
                    for (size_t idx = active_nf; idx < y_guard_len; ++idx) {
                        canary_broken += (fbits(y_got[idx]) != CANARY_F32);
                    }
                    check(diffs == 0 && canary_broken == 0 && nonfinite == 0,
                          "large/tail rows 0-ULP bit-exact finite & trailing/guard canaries intact");
                }
            }
        }
    }

    // Disjoint exceptional IEEE rows so qNaN NEVER masks +Inf / -Inf / FP32 subnormals / signed-zero:
    //   rows  0.. 5: pure +Inf (d(sb=0) = +Inf, d(sb>0) = +0.25f, q6 = 33 -> +1, sc = +1)
    //   rows  6..11: pure -Inf (d(sb=0) = -Inf, d(sb>0) = -0.25f, q6 = 33 -> +1, sc = +1)
    //   rows 12..17: pure FP32 subnormal at m=1 (d(sb=0) = FP16 subnormal 0x0001, d(sb>0) = 0, x[1][0..255] = 1e-35f)
    //   rows 18..23: pure signed-zero (q6 = 32 -> 0, d = -0.0f)
    //   rows 24..30: active qNaN (d(sb=0) = 0x7E00 qNaN)
    // Vectors m=0..6 keep clean positive/subnormal/zero x so every row category produces its unmasked special class;
    // vector m=7 (active at M=8) also injects active +Inf, subnormal, -0.0f, and qNaN directly into x.
    {
        const int cols = 2304, rows = 31;
        const size_t rb = oq6::q6kp_min_rb(cols);
        const size_t lx = oq6::xlane_floats_exact(cols);
        AlignedBuf<uint8_t> W;
        W.alloc(static_cast<size_t>(rows) * rb, 64);
        const int nsb = cols / 256;
        for (int r = 0; r < rows; ++r) {
            uint8_t *row = W.data() + static_cast<size_t>(r) * rb;
            std::memset(row, 0, rb);
            const bool zero_row = (r >= 18 && r <= 23);
            std::memset(row, zero_row ? 0x00 : 0x11, static_cast<size_t>(cols / 2));            // ql: 0 (q6=32) or 1 (q6=33)
            std::memset(row + cols / 2, 0xAA, static_cast<size_t>(cols / 4));                   // qh: hi bits = 2 -> +32
            std::memset(row + cols / 2 + cols / 4, 1, static_cast<size_t>(cols / 16));          // sc = +1
            for (int sb = 0; sb < nsb; ++sb) {
                uint16_t sc = 0x3400u; // +0.25f
                if (r <= 5) sc = (sb == 0) ? 0x7C00u : 0x3400u;       // +Inf
                else if (r <= 11) sc = (sb == 0) ? 0xFC00u : 0xB400u; // -Inf
                else if (r <= 17) sc = (sb == 0) ? 0x0001u : 0x0000u; // FP16 subnormal (2^-24)
                else if (r <= 23) sc = 0x8000u;                       // -0.0f
                else sc = (sb == 0) ? 0x7E00u : 0x3400u;              // qNaN
                uint8_t *dp = row + cols / 2 + cols / 4 + cols / 16 + 2 * sb;
                dp[0] = static_cast<uint8_t>(sc & 0xFFu);
                dp[1] = static_cast<uint8_t>(sc >> 8);
            }
        }
        std::vector<float> x_plain(8u * static_cast<size_t>(cols), 0.0f);
        AlignedBuf<float> x_lane;
        x_lane.alloc(8u * lx, 64);
        std::fill_n(x_lane.data(), x_lane.size(), u2f(POISON_X_NAN));
        for (int m = 0; m < 8; ++m) {
            for (int i = 0; i < cols; ++i) {
                float v = 0.25f + 0.01f * static_cast<float>((m + i) % 13);
                if (m == 1) v = (i < 256) ? 1.0e-35f : 0.0f; // produces true FP32 subnormal output on rows 12..17
                else if (m == 2 && i >= 256) v = -0.0f;      // signed-zero x lanes without masking sb=0 Inf
                else if (m == 7) {
                    if (i == 0) v = std::numeric_limits<float>::infinity();
                    else if (i == 32) v = 1.40129846e-45f;
                    else if (i == 64) v = -0.0f;
                    else if (i == 256) v = u2f(0x7FC01234u);
                }
                x_plain[static_cast<size_t>(m) * static_cast<size_t>(cols) + static_cast<size_t>(i)] = v;
                x_lane[static_cast<size_t>(m) * lx + xlane_at_host(i)] = v;
            }
        }
        const int ldy = rows + 11;
        const size_t y_guard_len = static_cast<size_t>(oq6::M_MAX) * static_cast<size_t>(ldy) + Y_TAIL_GUARD;
        for (int M = oq6::M_MIN; M <= oq6::M_MAX; ++M) {
            std::vector<float> y_ref(y_guard_len, u2f(CANARY_F32));
            ref_gemv_multi_m_q6kp(W.data(), rb, rows, cols, x_plain.data(), M, y_ref.data(), ldy);
            for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM, oq6::Arm::R4_STREAM_256}) {
                AlignedBuf<float> y_got;
                y_got.alloc(y_guard_len, 64);
                std::fill_n(y_got.data(), y_got.size(), u2f(CANARY_F32));
                oq6::Spec sp{W.data(), rb, W.size(), x_lane.data(), static_cast<int>(lx), x_lane.size(),
                             y_got.data(), ldy, static_cast<size_t>(M) * static_cast<size_t>(ldy), rows, cols, M, arm};
                oq6::eval_host(oq6::OutQ6Plan::make(sp));
                int diffs = 0, canary_broken = 0, cat_err = 0;
                int saw_pos_inf = 0, saw_neg_inf = 0, saw_subnorm = 0, saw_zero = 0, saw_nan = 0;
                for (int m = 0; m < M; ++m) {
                    for (int r = 0; r < ldy; ++r) {
                        const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                        diffs += (fbits(y_ref[idx]) != fbits(y_got[idx]));
                        if (r >= rows) {
                            canary_broken += (fbits(y_got[idx]) != CANARY_F32);
                        } else if (m < 7) {
                            const float g = y_got[idx];
                            if (r <= 5) {
                                if (std::isinf(g) && g > 0.0f) ++saw_pos_inf; else ++cat_err;
                            } else if (r <= 11) {
                                if (std::isinf(g) && g < 0.0f) ++saw_neg_inf; else ++cat_err;
                            } else if (r <= 17) {
                                if (m == 1) {
                                    if (std::fpclassify(g) == FP_SUBNORMAL && g > 0.0f) ++saw_subnorm; else ++cat_err;
                                } else {
                                    if (!std::isfinite(g) || g <= 0.0f) ++cat_err;
                                }
                            } else if (r <= 23) {
                                if (g == 0.0f && std::isfinite(g)) ++saw_zero; else ++cat_err;
                            } else {
                                if (std::isnan(g)) ++saw_nan; else ++cat_err;
                            }
                        }
                    }
                }
                for (size_t idx = static_cast<size_t>(M) * static_cast<size_t>(ldy); idx < y_guard_len; ++idx) {
                    canary_broken += (fbits(y_got[idx]) != CANARY_F32);
                }
                check(diffs == 0 && canary_broken == 0 && cat_err == 0 &&
                          saw_pos_inf > 0 && saw_neg_inf > 0 && saw_subnorm > 0 && saw_zero > 0 && saw_nan > 0,
                      "OutQ6KM disjoint exceptional IEEE (+Inf/-Inf/subnormal/zero/qNaN) raw bit parity & categories");
            }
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
        constexpr size_t SZ_TAIL_GUARD = 256u;
        constexpr uint32_t SZ_POISON = 0x7fc0deadU;
        const size_t y_active = static_cast<size_t>(M) * static_cast<size_t>(rows);
        std::vector<float> y_ref(y_active, u2f(0x7fc0beefU));
        ref_gemv_multi_m_q6kp(W.data(), rb, rows, cols, x_plain.data(), M, y_ref.data(), rows);

        for (auto arm : {oq6::Arm::R2_STREAM, oq6::Arm::R2_SLM, oq6::Arm::R4_STREAM_256}) {
            AlignedBuf<float> y_got;
            y_got.alloc(y_active + SZ_TAIL_GUARD, 64);
            std::fill_n(y_got.data(), y_got.size(), u2f(SZ_POISON));
            oq6::Spec sp{W.data(), rb, W.size(), x_lane.data(), static_cast<int>(lx), x_lane.size(),
                         y_got.data(), rows, y_active, rows, cols, M, arm};
            oq6::eval_host(oq6::OutQ6Plan::make(sp));
            int diffs = 0, guard_err = 0, poison_err = 0;
            for (size_t i = 0; i < y_active; ++i) {
                diffs += (fbits(y_ref[i]) != fbits(y_got[i]));
                poison_err += (fbits(y_got[i]) == SZ_POISON);
            }
            for (size_t i = y_active; i < y_got.size(); ++i) {
                guard_err += (fbits(y_got[i]) != SZ_POISON);
            }
            check(diffs == 0 && poison_err == 0 && guard_err == 0,
                  "OutQ6KM signed-zero exactness matches GemvMultiM bit-for-bit with poisoned active & 256-float guard");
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
