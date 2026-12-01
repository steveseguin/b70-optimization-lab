// test_xdense_pipe.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for src/xmx_dense_pipe.hpp.
// Compile & run in ALL 4 modes (FMA & -DINK_NO_FMA x explicit -DINK_XDP_HOST_ONLY & default):
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -DINK_XDP_HOST_ONLY tools/test_xdense_pipe.cpp -o /tmp/test_xdense_pipe && /tmp/test_xdense_pipe

#ifndef INK_XDP_HOST_ONLY
#define INK_XDP_HOST_ONLY
#endif

#if defined(INK_XDR2_HOST_ONLY)
#define TEST_HAD_XDR2_HOST_ONLY 1
#endif

#include "../src/xmx_dense_pipe.hpp"

// Verify zero macro leakage from xmx_dense_pipe.hpp
#if defined(INK_XDP_DEFINED_XDR2_HOST_ONLY)
#error "INK_XDP_DEFINED_XDR2_HOST_ONLY leaked from xmx_dense_pipe.hpp"
#endif
#if !defined(TEST_HAD_XDR2_HOST_ONLY) && defined(INK_XDR2_HOST_ONLY)
#error "INK_XDR2_HOST_ONLY leaked from xmx_dense_pipe.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;
using xdp::InArm;
using xdp::WoArm;

namespace {

int g_pass = 0, g_fail = 0;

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
        std::fprintf(stderr, "FAIL (expected std::invalid_argument, did not throw): %s\n", what);
    } catch (const std::invalid_argument &) {
        ++g_pass;
    } catch (const std::exception &e) {
        ++g_fail;
        std::fprintf(stderr, "FAIL (wrong exception '%s'): %s\n", e.what(), what);
    }
}

uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }
float u2f(uint32_t u) { return std::bit_cast<float>(u); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <class T, size_t Align = 64>
struct AlignedAllocator {
    using value_type = T;
    static_assert(Align >= alignof(T) && (Align & (Align - 1u)) == 0u, "Align must be power of 2 >= alignof(T)");

    AlignedAllocator() noexcept = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U, Align> &) noexcept {}
    template <class U>
    struct rebind {
        using other = AlignedAllocator<U, Align>;
    };

    T *allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
        const size_t bytes = std::max<size_t>(1u, n * sizeof(T));
        return static_cast<T *>(::operator new(bytes, std::align_val_t{Align}));
    }
    void deallocate(T *p, size_t) noexcept {
        ::operator delete(p, std::align_val_t{Align});
    }
    template <class U>
    bool operator==(const AlignedAllocator<U, Align> &) const noexcept { return true; }
    template <class U>
    bool operator!=(const AlignedAllocator<U, Align> &) const noexcept { return false; }
};

template <class T, size_t Align = 64>
using AlignedVec = std::vector<T, AlignedAllocator<T, Align>>;

constexpr size_t GUARD_EL = 256u;
constexpr uint32_t POISON_A = 0x7fc0beefU;
constexpr uint32_t POISON_B = 0x7fc0deadU;

uint16_t rand_fp16_normal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((10u + (rng() % 8u)) << 10) | (rng() & 0x3ffu));
}

uint16_t rand_fp16_subnormal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | (1u + (rng() % 1023u)));
}

void fill_q8e(AlignedVec<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    buf.assign(nrb * ng * xdp::TG_Q8, 0u);
    for (size_t u = 0; u < nrb * ng; ++u) {
        uint8_t *o = buf.data() + u * xdp::TG_Q8;
        for (int i = 0; i < 4096; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 255u) - 127);
        for (int j = 0; j < 8; ++j)
            for (int n = 0; n < 16; ++n) {
                const uint16_t h = (n % 5 == 0) ? rand_fp16_subnormal(rng) : rand_fp16_normal(rng);
                std::memcpy(o + 4096 + 32 * j + 2 * n, &h, 2);
            }
    }
}

void fill_q6e(AlignedVec<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    buf.assign(nrb * ng * xdp::TG_Q6E, 0u);
    for (size_t u = 0; u < nrb * ng; ++u) {
        uint8_t *o = buf.data() + u * xdp::TG_Q6E;
        for (int i = 0; i < 4096; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 64u) - 32);
        for (int st = 0; st < 16; ++st)
            for (int n = 0; n < 16; ++n) {
                const uint16_t h = (n & 1) ? rand_fp16_normal(rng) : rand_fp16_subnormal(rng);
                const int8_t sc = static_cast<int8_t>((int)(rng() % 63u) - 31);
                const float ds = xdr2::host_ref::fp16_to_f32_exact(h) * static_cast<float>(sc);
                std::memcpy(o + 4096 + 64 * st + 4 * n, &ds, 4);
            }
    }
}

void fill_q6c(AlignedVec<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t nrb = (size_t)(rows / 16), ng = (size_t)(cols / 256);
    const size_t nt = nrb * ng;
    buf.assign(nt * xdp::Q6C_TILE, 0u);
    const size_t db_base = nt * xdp::Q6C_BODY;
    for (size_t u = 0; u < nt; ++u) {
        uint8_t *o = buf.data() + u * xdp::Q6C_BODY;
        for (size_t i = 0; i < xdp::Q6C_SC_OFF; ++i) o[i] = static_cast<uint8_t>(rng() & 0xffu);
        for (size_t i = xdp::Q6C_SC_OFF; i < xdp::Q6C_BODY; ++i)
            o[i] = static_cast<uint8_t>((int)(rng() % 63u) - 31);
        uint8_t *dp = buf.data() + db_base + u * xdp::Q6C_DB;
        for (int n = 0; n < 16; ++n) {
            const uint16_t h = (n % 4 == 0) ? rand_fp16_normal(rng) : rand_fp16_subnormal(rng);
            std::memcpy(dp + 2 * n, &h, 2);
        }
    }
}

void fill_bfe(AlignedVec<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const size_t nrb = (size_t)((rows + 15) / 16), ng = (size_t)(cols / 256);
    buf.assign(nrb * ng * xdp::TG_BF, 0u);
    for (size_t r16 = 0; r16 < nrb; ++r16)
        for (size_t g = 0; g < ng; ++g) {
            uint8_t *o = buf.data() + (r16 * ng + g) * xdp::TG_BF;
            for (int j = 0; j < 8; ++j)
                for (int s = 0; s < 2; ++s)
                    for (int n = 0; n < 16; ++n)
                        for (int k = 0; k < 16; ++k) {
                            const uint16_t bh = ((int)(r16 * 16u) + n < rows) ? xdr2::host_ref::bf16_rn(dist(rng)) : 0u;
                            const size_t off = (size_t)(1024 * j + 512 * s) + (size_t)(k / 2) * 64u +
                                               (size_t)n * 4u + (size_t)(k % 2) * 2u;
                            std::memcpy(o + off, &bh, 2);
                        }
        }
}

void pack_pe_host(const float *x, int mst, int mr, int cols, AlignedVec<uint16_t> &P) {
    const size_t ps = (size_t)cols * (size_t)mr;
    P.assign(3u * ps, 0u);
    const int nsteps = cols / 16;
    for (int st = 0; st < nsteps; ++st) {
        for (int t = 0; t < mst; ++t) {
            for (int k = 0; k < 16; ++k) {
                uint16_t a, b, c;
                xdr2::host_ref::split3_f32(x[(size_t)t * (size_t)cols + (size_t)st * 16u + (size_t)k], a, b, c);
                const size_t idx = (size_t)st * (size_t)mr * 16u + (size_t)t * 16u + (size_t)k;
                P[idx] = a;
                P[ps + idx] = b;
                P[2u * ps + idx] = c;
            }
        }
    }
}

struct GuardedF32 {
    AlignedVec<float> buf;
    size_t live = 0;
    uint32_t poison = POISON_A;

    void init(size_t n, uint32_t p) {
        live = n;
        poison = p;
        buf.assign(GUARD_EL + n + GUARD_EL, u2f(p));
    }
    float *data() { return buf.data() + GUARD_EL; }
    const float *data() const { return buf.data() + GUARD_EL; }
    int check_guards() const {
        int err = 0;
        for (size_t i = 0; i < GUARD_EL; ++i) {
            err += (fbits(buf[i]) != poison);
            err += (fbits(buf[GUARD_EL + live + i]) != poison);
        }
        return err;
    }
};

void cmp_2d_exact(const GuardedF32 &ref, const GuardedF32 &got, int mst, int rows, int ldy,
                  const char *what, uint64_t &digest) {
    int diffs = 0, gerr = ref.check_guards() + got.check_guards(), psurv = 0, nf = 0;
    for (int t = 0; t < mst; ++t) {
        for (int c = 0; c < ldy; ++c) {
            const size_t idx = (size_t)t * (size_t)ldy + (size_t)c;
            if (idx >= ref.live) continue;
            const uint32_t br = fbits(ref.data()[idx]);
            const uint32_t bg = fbits(got.data()[idx]);
            if (c < rows) {
                diffs += (br != bg);
                psurv += (br == ref.poison) + (bg == got.poison);
                nf += !std::isfinite(got.data()[idx]);
            } else {
                gerr += (br != ref.poison) + (bg != got.poison);
            }
        }
    }
    check(diffs == 0 && gerr == 0 && psurv == 0 && nf == 0, what);
    for (int t = 0; t < mst; ++t)
        digest = fnv1a_u64(got.data() + (size_t)t * (size_t)ldy, (size_t)rows * sizeof(float), digest);
}

void cmp_1d_exact(const GuardedF32 &ref, const GuardedF32 &got, size_t n, const char *what, uint64_t &digest) {
    int diffs = 0, gerr = ref.check_guards() + got.check_guards(), psurv = 0, nf = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t br = fbits(ref.data()[i]);
        const uint32_t bg = fbits(got.data()[i]);
        diffs += (br != bg);
        psurv += (br == ref.poison) + (bg == got.poison);
        nf += !std::isfinite(got.data()[i]);
    }
    check(diffs == 0 && gerr == 0 && psurv == 0 && nf == 0, what);
    digest = fnv1a_u64(got.data(), n * sizeof(float), digest);
}

// ---- Test 1: XWoPipeM1 across ALL 3 WoArms x cols x TAIL x res x in-place so==si --------------------------------

void test_wo_m1(uint64_t &digest) {
    int pass = 0;
    for (int cols : {3072, 1536, 768, 256}) {
        const int rows = (cols == 256) ? 32 : 64;
        AlignedVec<uint8_t> W;
        fill_q8e(W, rows, cols, 0x53D100u + (uint32_t)cols);
        std::mt19937 rng(0x53D110u + (uint32_t)cols);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        AlignedVec<float> X((size_t)cols), cv((size_t)rows * 4u), si_orig((size_t)rows * 3u), res((size_t)rows);
        for (float &v : X) v = dist(rng);
        for (float &v : cv) v = dist(rng) * 0.25f;
        for (float &v : si_orig) v = dist(rng);
        for (float &v : res) v = dist(rng);

        for (bool tail : {false, true}) {
            for (bool use_res : {false, true}) {
                if (!tail && use_res) continue;
                for (bool ip : {false, true}) {
                    if (!tail && ip) continue;
                    const uint32_t pa = (pass & 1) ? POISON_B : POISON_A;
                    const uint32_t pb = (pass & 1) ? POISON_A : POISON_B;
                    ++pass;

                    for (int ai = 0; ai < xdp::NUM_WO_ARMS; ++ai) {
                        const WoArm arm = static_cast<WoArm>(ai);
                        GuardedF32 y_ref, y_got, so_ref, so_got, fo_ref, fo_got;
                        y_ref.init((size_t)rows, pa); y_got.init((size_t)rows, pb);
                        so_ref.init((size_t)rows * 3u, pa); so_got.init((size_t)rows * 3u, pb);
                        fo_ref.init((size_t)rows, pa); fo_got.init((size_t)rows, pb);
                        AlignedVec<float> si_r = si_orig, si_g = si_orig;

                        xdp::TailSpec ts_r{}, ts_g{};
                        if (tail) {
                            ts_r.cv = cv.data(); ts_r.cv_floats = cv.size();
                            ts_r.si = si_r.data(); ts_r.si_floats = si_r.size();
                            ts_r.so = ip ? si_r.data() : so_ref.data(); ts_r.so_floats = si_r.size();
                            if (use_res) { ts_r.res = res.data(); ts_r.res_floats = res.size(); ts_r.fo = fo_ref.data(); ts_r.fo_floats = res.size(); }
                            ts_r.sc = 0.375f;

                            ts_g = ts_r;
                            ts_g.si = si_g.data();
                            ts_g.so = ip ? si_g.data() : so_got.data();
                            if (use_res) ts_g.fo = fo_got.data();
                        }

                        auto pl_ref = xdr2::WoG2M1Plan::make(rows, cols, W.data(), W.size(), X.data(), X.size() * 4u,
                                                             y_ref.data(), (size_t)rows * 4u, tail ? &ts_r : nullptr);
                        auto pl_got = xdp::WoM1Plan::make(arm, rows, cols, W.data(), W.size(), X.data(), X.size() * 4u,
                                                          y_got.data(), (size_t)rows * 4u, tail ? &ts_g : nullptr);
                        xdr2::host_ref::eval_wo_g2_m1(pl_ref);
                        xdp::host_ref::run_wo_m1_host(pl_got);

                        cmp_1d_exact(y_ref, y_got, (size_t)rows, "WO_M1 y exact", digest);
                        if (tail) {
                            if (ip) {
                                int d = 0;
                                for (size_t i = 0; i < si_r.size(); ++i) d += (fbits(si_r[i]) != fbits(si_g[i]));
                                check(d == 0, "WO_M1 in-place so==si exact");
                                digest = fnv1a_u64(si_g.data(), si_g.size() * 4u, digest);
                            } else {
                                cmp_1d_exact(so_ref, so_got, (size_t)rows * 3u, "WO_M1 so exact", digest);
                            }
                            if (use_res) cmp_1d_exact(fo_ref, fo_got, (size_t)rows, "WO_M1 fo exact", digest);
                        }
                    }
                }
            }
        }
    }

    // Directed FMA vs NO_FMA cancellation test on M=1 coalesced tail
    constexpr int R = 32, C = 3072;
    AlignedVec<uint8_t> W0((size_t)(R / 16) * (size_t)(C / 256) * xdp::TG_Q8, 0u);
    AlignedVec<float> X0(C, 0.0f), cv0((size_t)R * 4u, 0.0f), si0((size_t)R * 3u, 0.0f);
    const float p = 1.0f + std::ldexp(1.0f, -13), q = 1.0f - std::ldexp(1.0f, -13);
    for (int r = 0; r < R; ++r) {
        si0[3 * r + 0] = -1.0f; si0[3 * r + 1] = p;
        cv0[4 * r + 0] = 1.0f;  cv0[4 * r + 1] = q;
    }
    const uint32_t exp_bits =
#ifdef INK_NO_FMA
        0x00000000u;
#else
        fbits(-std::ldexp(1.0f, -26));
#endif
    for (int ai = 0; ai < xdp::NUM_WO_ARMS; ++ai) {
        GuardedF32 y_g, so_g;
        y_g.init(R, POISON_A); so_g.init((size_t)R * 3u, POISON_B);
        xdp::TailSpec ts{};
        ts.cv = cv0.data(); ts.cv_floats = cv0.size();
        ts.si = si0.data(); ts.si_floats = si0.size();
        ts.so = so_g.data(); ts.so_floats = si0.size();
        ts.sc = 1.0f;
        auto pl = xdp::WoM1Plan::make(static_cast<WoArm>(ai), R, C, W0.data(), W0.size(), X0.data(), X0.size() * 4u,
                                      y_g.data(), (size_t)R * 4u, &ts);
        xdp::host_ref::run_wo_m1_host(pl);
        int diffs = 0;
        for (int r = 0; r < R; ++r) diffs += (fbits(y_g.data()[r]) != exp_bits);
        check(diffs == 0 && y_g.check_guards() == 0 && so_g.check_guards() == 0, "WO_M1 directed FMA/NO_FMA tail");
    }
}

// ---- Test 2: XWoPipeM28 across ALL 3 WoArms x MR {2,4,8} x mst {2,3,4,5,8} x cols x TAIL/res/ip/stok -----------

void test_wo_m28(uint64_t &digest) {
    struct Cfg { int mr; int mst; int cols; };
    const std::array<Cfg, 7> cfgs = {{
        {2, 2, 3072}, {4, 3, 3072}, {4, 4, 1536}, {8, 5, 3072}, {8, 8, 3072}, {8, 5, 768}, {4, 4, 256}
    }};
    int pass = 0;
    for (const auto &c : cfgs) {
        const int rows = 48;
        const int ldy = rows + 16;
        AlignedVec<uint8_t> W;
        fill_q8e(W, rows, c.cols, 0x53D200u + (uint32_t)pass * 17u);
        std::mt19937 rng(0x53D210u + (uint32_t)pass * 19u);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        AlignedVec<float> X((size_t)c.mst * (size_t)c.cols);
        for (float &v : X) v = dist(rng);
        AlignedVec<uint16_t> P;
        pack_pe_host(X.data(), c.mst, c.mr, c.cols, P);

        AlignedVec<float> cv((size_t)rows * 4u), si_orig((size_t)rows * 3u), res((size_t)c.mst * (size_t)ldy);
        for (float &v : cv) v = dist(rng) * 0.25f;
        for (float &v : si_orig) v = dist(rng);
        for (float &v : res) v = dist(rng);

        const size_t y_live = (size_t)(c.mst - 1) * (size_t)ldy + (size_t)rows;
        const size_t st_n = (size_t)rows * 3u;

        const std::vector<bool> tails =
#ifdef INK_NO_FMA
            {false};
#else
            {false, true};
#endif
        for (bool tail : tails) {
            const std::vector<bool> res_opts = tail ? std::vector<bool>{false, true} : std::vector<bool>{false};
            for (bool use_res : res_opts) {
                const bool ip = tail && ((pass & 1) != 0);
                const size_t sst = st_n + ((pass & 1) ? 1u : 16u);  // covers both 16-float-padded and odd sst
                const size_t stok_n = (c.mst > 1) ? ((size_t)(c.mst - 2) * sst + st_n) : st_n;
                const uint32_t pa = (pass & 1) ? POISON_B : POISON_A;
                const uint32_t pb = (pass & 1) ? POISON_A : POISON_B;
                ++pass;

                for (int ai = 0; ai < xdp::NUM_WO_ARMS; ++ai) {
                    const WoArm arm = static_cast<WoArm>(ai);
                    GuardedF32 y_ref, y_got, so_ref, so_got, stok_ref, stok_got, fo_ref, fo_got;
                    y_ref.init(y_live, pa); y_got.init(y_live, pb);
                    so_ref.init(st_n, pa); so_got.init(st_n, pb);
                    stok_ref.init(stok_n, pa); stok_got.init(stok_n, pb);
                    fo_ref.init(y_live, pa); fo_got.init(y_live, pb);
                    AlignedVec<float> si_r = si_orig, si_g = si_orig;

                    xdp::TailSpec ts_r{}, ts_g{};
                    if (tail) {
                        ts_r.cv = cv.data(); ts_r.cv_floats = cv.size();
                        ts_r.si = si_r.data(); ts_r.si_floats = st_n;
                        ts_r.so = ip ? si_r.data() : so_ref.data(); ts_r.so_floats = st_n;
                        ts_r.stok = stok_ref.data(); ts_r.stok_floats = stok_n; ts_r.sst = sst;
                        if (use_res) { ts_r.res = res.data(); ts_r.res_floats = y_live; ts_r.fo = fo_ref.data(); ts_r.fo_floats = y_live; }
                        ts_r.sc = 0.25f;

                        ts_g = ts_r;
                        ts_g.si = si_g.data();
                        ts_g.so = ip ? si_g.data() : so_got.data();
                        ts_g.stok = stok_got.data();
                        if (use_res) ts_g.fo = fo_got.data();
                    }

                    auto pl_ref = xdr2::WoG2M28Plan::make(c.mr, rows, c.cols, c.mst, ldy, W.data(), W.size(),
                                                          P.data(), P.size() * 2u, y_ref.data(), y_live * 4u, tail ? &ts_r : nullptr);
                    auto pl_got = xdp::WoM28Plan::make(arm, c.mr, rows, c.cols, c.mst, ldy, W.data(), W.size(),
                                                       P.data(), P.size() * 2u, y_got.data(), y_live * 4u, tail ? &ts_g : nullptr);
                    xdr2::host_ref::eval_wo_g2_m28(pl_ref);
                    xdp::host_ref::run_wo_m28_host(pl_got);

                    cmp_2d_exact(y_ref, y_got, c.mst, rows, ldy, "WO_M28 y exact", digest);
                    if (tail) {
                        if (ip) {
                            int d = 0;
                            for (size_t i = 0; i < st_n; ++i) d += (fbits(si_r[i]) != fbits(si_g[i]));
                            check(d == 0, "WO_M28 in-place so==si exact");
                        } else {
                            cmp_1d_exact(so_ref, so_got, st_n, "WO_M28 so exact", digest);
                        }
                        if (c.mst > 1) {
                            int sd = 0, sg = stok_ref.check_guards() + stok_got.check_guards();
                            for (int t = 0; t < c.mst - 1; ++t)
                                for (size_t i = 0; i < st_n; ++i)
                                    sd += (fbits(stok_ref.data()[(size_t)t * sst + i]) != fbits(stok_got.data()[(size_t)t * sst + i]));
                            check(sd == 0 && sg == 0, "WO_M28 stok exact");
                        }
                        if (use_res) cmp_2d_exact(fo_ref, fo_got, c.mst, rows, ldy, "WO_M28 fo exact", digest);
                    }
                }
            }
        }
    }
}

// ---- Test 3: XInPipeM1 & XInPipeM28 across BOTH InArms (IN_G1_PIPE, IN_G3_BALANCED) x Q8E/Q6E/Q6C/BFE -----------

void test_in_m1_m28(uint64_t &digest) {
    constexpr int NJ = 6;
    const int rows[NJ] = {64, 32, 24, 8, 40, 48};
    const int kinds[NJ] = {xdp::EK_Q8, xdp::EK_Q8, xdp::EK_BF, xdp::EK_BF, xdp::EK_BF, xdp::EK_Q6};
    int pass = 0;

    for (int cols : {2304, 3072, 768, 256}) {
        for (bool has_q6c : {false, true}) {
            std::vector<AlignedVec<uint8_t>> Ws(NJ);
            for (int k = 0; k < NJ; ++k) {
                const uint32_t sd = 0x53D300u + (uint32_t)cols + (uint32_t)(has_q6c * 100 + k);
                if (kinds[k] == xdp::EK_Q8) fill_q8e(Ws[(size_t)k], rows[k], cols, sd);
                else if (kinds[k] == xdp::EK_BF) fill_bfe(Ws[(size_t)k], rows[k], cols, sd);
                else if (has_q6c) fill_q6c(Ws[(size_t)k], rows[k], cols, sd);
                else fill_q6e(Ws[(size_t)k], rows[k], cols, sd);
            }

            // --- M=1 ---
            {
                std::mt19937 rng(0x53D400u + (uint32_t)cols);
                std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
                AlignedVec<float> X((size_t)cols);
                for (float &v : X) v = dist(rng);

                const uint32_t pa = (pass & 1) ? POISON_B : POISON_A;
                const uint32_t pb = (pass & 1) ? POISON_A : POISON_B;
                ++pass;

                for (int ai = 0; ai < xdp::NUM_IN_ARMS; ++ai) {
                    const InArm arm = static_cast<InArm>(ai);
                    std::vector<GuardedF32> y_ref(NJ), y_got(NJ);
                    xdp::JobSpecM1 js_r[NJ]{}, js_g[NJ]{};
                    for (int k = 0; k < NJ; ++k) {
                        y_ref[(size_t)k].init((size_t)rows[k], pa);
                        y_got[(size_t)k].init((size_t)rows[k], pb);
                        js_r[k] = {Ws[(size_t)k].data(), Ws[(size_t)k].size(), kinds[k], rows[k],
                                   X.data(), X.size() * 4u, y_ref[(size_t)k].data(), (size_t)rows[k] * 4u, rows[k]};
                        js_g[k] = js_r[k];
                        js_g[k].y = y_got[(size_t)k].data();
                    }
                    auto pl_r = xdr2::EjG2M1Plan::make(has_q6c, cols, js_r, NJ);
                    auto pl_g = xdp::InM1Plan::make(arm, has_q6c, cols, js_g, NJ);
                    xdr2::host_ref::eval_ej_g2_m1(pl_r);
                    xdp::host_ref::run_in_m1_host(pl_g);
                    for (int k = 0; k < NJ; ++k) cmp_1d_exact(y_ref[(size_t)k], y_got[(size_t)k], (size_t)rows[k], "IN_M1 exact", digest);
                }
            }

            // --- M=2..8 ---
            for (const auto &[mr, mst] : std::array<std::pair<int, int>, 3>{{{2, 2}, {4, 3}, {8, 5}}}) {
                std::mt19937 rng(0x53D500u + (uint32_t)(cols + mr * 7 + mst));
                std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
                AlignedVec<float> X((size_t)mst * (size_t)cols);
                for (float &v : X) v = dist(rng);
                AlignedVec<uint16_t> P;
                pack_pe_host(X.data(), mst, mr, cols, P);

                const uint32_t pa = (pass & 1) ? POISON_B : POISON_A;
                const uint32_t pb = (pass & 1) ? POISON_A : POISON_B;
                ++pass;

                for (int ai = 0; ai < xdp::NUM_IN_ARMS; ++ai) {
                    const InArm arm = static_cast<InArm>(ai);
                    std::vector<GuardedF32> y_ref(NJ), y_got(NJ);
                    xdp::JobSpecM28 js_r[NJ]{}, js_g[NJ]{};
                    for (int k = 0; k < NJ; ++k) {
                        const int ldy = rows[k] + 8;
                        const size_t y_live = (size_t)(mst - 1) * (size_t)ldy + (size_t)rows[k];
                        y_ref[(size_t)k].init(y_live, pa);
                        y_got[(size_t)k].init(y_live, pb);
                        js_r[k] = {Ws[(size_t)k].data(), Ws[(size_t)k].size(), kinds[k], rows[k],
                                   P.data(), P.size() * 2u, y_ref[(size_t)k].data(), y_live * 4u, ldy};
                        js_g[k] = js_r[k];
                        js_g[k].y = y_got[(size_t)k].data();
                    }
                    auto pl_r = xdr2::EjG2M28Plan::make(mr, has_q6c, cols, mst, js_r, NJ);
                    auto pl_g = xdp::InM28Plan::make(arm, mr, has_q6c, cols, mst, js_g, NJ);
                    xdr2::host_ref::eval_ej_g2_m28(pl_r);
                    xdp::host_ref::run_in_m28_host(pl_g);
                    for (int k = 0; k < NJ; ++k) {
                        cmp_2d_exact(y_ref[(size_t)k], y_got[(size_t)k], mst, rows[k], rows[k] + 8, "IN_M28 exact", digest);
                    }
                }
            }
        }
    }
}

// ---- Test 4: Special IEEE Signed-Zero & Cancellation Fixture ----------------------------------------------------

void test_special_ieee(uint64_t &digest) {
    constexpr int ROWS = 32, COLS = 768;
    AlignedVec<uint8_t> W((size_t)(ROWS / 16) * (size_t)(COLS / 256) * xdp::TG_Q8, 0u);
    // Row block 0: scale = 1.0 (0x3C00), codes alternating +1/-1 so dot with +1.0 cancels to exact +0.0f
    for (size_t u = 0; u < (size_t)(ROWS / 16) * (size_t)(COLS / 256); ++u) {
        uint8_t *o = W.data() + u * xdp::TG_Q8;
        for (int i = 0; i < 4096; ++i) o[i] = (i & 1) ? static_cast<uint8_t>(-1) : static_cast<uint8_t>(1);
        const uint16_t one_h = 0x3c00u;
        for (int j = 0; j < 8; ++j)
            for (int n = 0; n < 16; ++n) std::memcpy(o + 4096 + 32 * j + 2 * n, &one_h, 2);
    }
    AlignedVec<float> X(COLS, 1.0f);
    for (int ai = 0; ai < xdp::NUM_WO_ARMS; ++ai) {
        GuardedF32 y_g;
        y_g.init(ROWS, POISON_A);
        auto pl = xdp::WoM1Plan::make(static_cast<WoArm>(ai), ROWS, COLS, W.data(), W.size(),
                                      X.data(), X.size() * 4u, y_g.data(), (size_t)ROWS * 4u);
        xdp::host_ref::run_wo_m1_host(pl);
        int ok_zero = 0;
        for (int r = 0; r < ROWS; ++r) ok_zero += (fbits(y_g.data()[r]) == 0x00000000u);
        check(ok_zero == ROWS && y_g.check_guards() == 0, "special IEEE +1/-1 cancellation -> +0.0f");
        digest = fnv1a_u64(y_g.data(), (size_t)ROWS * 4u, digest);
    }
}

// ---- Test 5: Exhaustive Fail-Closed Plan Validation -------------------------------------------------------------

void test_plan_validation() {
    constexpr int ROWS = 32, COLS_WO = 3072, COLS_IN = 2304;
    AlignedVec<uint8_t> W_wo((size_t)(ROWS / 16) * (size_t)(COLS_WO / 256) * xdp::TG_Q8, 0u);
    AlignedVec<uint8_t> W_in((size_t)(ROWS / 16) * (size_t)(COLS_IN / 256) * xdp::TG_Q8, 0u);
    AlignedVec<float> X_wo(COLS_WO, 0.0f), X_in(COLS_IN, 0.0f), Y((size_t)8 * (size_t)ROWS, 0.0f);
    AlignedVec<uint16_t> P_wo((size_t)3 * 8 * COLS_WO, 0u), P_in((size_t)3 * 8 * COLS_IN, 0u);
    AlignedVec<float> cv((size_t)ROWS * 4u, 0.0f), si((size_t)ROWS * 3u, 0.0f), so((size_t)ROWS * 3u, 0.0f);

    // Valid baselines
    (void)xdp::WoM1Plan::make(WoArm::WO_SCALE_COAL_TAIL, ROWS, COLS_WO, W_wo.data(), W_wo.size(),
                              X_wo.data(), X_wo.size() * 4u, Y.data(), (size_t)ROWS * 4u);
    (void)xdp::WoM28Plan::make(WoArm::WO_PINGPONG_TAIL, 8, ROWS, COLS_WO, 5, ROWS, W_wo.data(), W_wo.size(),
                               P_wo.data(), P_wo.size() * 2u, Y.data(), (size_t)5 * ROWS * 4u);
    xdp::JobSpecM1 j1{W_in.data(), W_in.size(), xdp::EK_Q8, ROWS, X_in.data(), X_in.size() * 4u, Y.data(), (size_t)ROWS * 4u, ROWS};
    (void)xdp::InM1Plan::make(InArm::IN_G3_BALANCED, false, COLS_IN, &j1, 1);
    xdp::JobSpecM28 j2{W_in.data(), W_in.size(), xdp::EK_Q8, ROWS, P_in.data(), P_in.size() * 2u, Y.data(), (size_t)5 * ROWS * 4u, ROWS};
    (void)xdp::InM28Plan::make(InArm::IN_G1_PIPE, 8, false, COLS_IN, 5, &j2, 1);
    g_pass += 4;

    // Invalid arms
    expect_throw([&] { (void)xdp::WoM1Plan::make((WoArm)-1, ROWS, COLS_WO, W_wo.data(), W_wo.size(), X_wo.data(), X_wo.size() * 4u, Y.data(), (size_t)ROWS * 4u); }, "WoM1 arm=-1");
    expect_throw([&] { (void)xdp::WoM1Plan::make((WoArm)xdp::NUM_WO_ARMS, ROWS, COLS_WO, W_wo.data(), W_wo.size(), X_wo.data(), X_wo.size() * 4u, Y.data(), (size_t)ROWS * 4u); }, "WoM1 arm=NUM");
    expect_throw([&] { (void)xdp::WoM28Plan::make((WoArm)99, 8, ROWS, COLS_WO, 5, ROWS, W_wo.data(), W_wo.size(), P_wo.data(), P_wo.size() * 2u, Y.data(), (size_t)5 * ROWS * 4u); }, "WoM28 bad arm");
    expect_throw([&] { (void)xdp::InM1Plan::make((InArm)-1, false, COLS_IN, &j1, 1); }, "InM1 arm=-1");
    expect_throw([&] { (void)xdp::InM28Plan::make((InArm)xdp::NUM_IN_ARMS, 8, false, COLS_IN, 5, &j2, 1); }, "InM28 arm=NUM");

    // Bounds / alignment / overlap / tail validation
    expect_throw([&] { (void)xdp::WoM1Plan::make(WoArm::WO_G1_COAL_TAIL, ROWS, 3000, W_wo.data(), W_wo.size(), X_wo.data(), X_wo.size() * 4u, Y.data(), (size_t)ROWS * 4u); }, "WoM1 cols % 256");
    expect_throw([&] { (void)xdp::WoM28Plan::make(WoArm::WO_G1_COAL_TAIL, 3, ROWS, COLS_WO, 2, ROWS, W_wo.data(), W_wo.size(), P_wo.data(), P_wo.size() * 2u, Y.data(), (size_t)2 * ROWS * 4u); }, "WoM28 non-pow2 MR");
    expect_throw([&] { (void)xdp::WoM28Plan::make(WoArm::WO_G1_COAL_TAIL, 8, ROWS, COLS_WO, 9, ROWS, W_wo.data(), W_wo.size(), P_wo.data(), P_wo.size() * 2u, Y.data(), (size_t)9 * ROWS * 4u); }, "WoM28 mst > mr");
    expect_throw([&] { (void)xdp::WoM28Plan::make(WoArm::WO_G1_COAL_TAIL, 8, ROWS, COLS_WO, 5, ROWS - 4, W_wo.data(), W_wo.size(), P_wo.data(), P_wo.size() * 2u, Y.data(), (size_t)5 * ROWS * 4u); }, "WoM28 ldy < rows");
    expect_throw([&] { (void)xdp::WoM1Plan::make(WoArm::WO_SCALE_COAL_TAIL, ROWS, COLS_WO, W_wo.data(), W_wo.size() - 1, X_wo.data(), X_wo.size() * 4u, Y.data(), (size_t)ROWS * 4u); }, "WoM1 w_bytes short");
    expect_throw([&] { (void)xdp::WoM1Plan::make(WoArm::WO_SCALE_COAL_TAIL, ROWS, COLS_WO, W_wo.data(), W_wo.size(), X_wo.data(), X_wo.size() * 4u, X_wo.data(), (size_t)ROWS * 4u); }, "WoM1 y overlaps x");
    {
        AlignedVec<float> si_ov((size_t)ROWS * 3u + 1u, 0.0f);
        xdp::TailSpec ts{};
        ts.cv = cv.data(); ts.cv_floats = cv.size();
        ts.si = si_ov.data(); ts.si_floats = (size_t)ROWS * 3u;
        ts.so = si_ov.data() + 1; ts.so_floats = (size_t)ROWS * 3u;
        ts.sc = 0.25f;
        expect_throw([&] { (void)xdp::WoM1Plan::make(WoArm::WO_SCALE_COAL_TAIL, ROWS, COLS_WO, W_wo.data(), W_wo.size(), X_wo.data(), X_wo.size() * 4u, Y.data(), (size_t)ROWS * 4u, &ts); }, "WoM1 partial so/si overlap");
    }
    {
        xdp::TailSpec ts{};
        ts.cv = cv.data(); ts.cv_floats = cv.size();
        ts.si = si.data(); ts.si_floats = si.size();
        ts.so = so.data(); ts.so_floats = so.size();
        ts.sc = std::numeric_limits<float>::quiet_NaN();
        expect_throw([&] { (void)xdp::WoM1Plan::make(WoArm::WO_SCALE_COAL_TAIL, ROWS, COLS_WO, W_wo.data(), W_wo.size(), X_wo.data(), X_wo.size() * 4u, Y.data(), (size_t)ROWS * 4u, &ts); }, "WoM1 NaN sc");
    }
#ifdef INK_NO_FMA
    {
        xdp::TailSpec ts{};
        ts.cv = cv.data(); ts.cv_floats = cv.size();
        ts.si = si.data(); ts.si_floats = si.size();
        ts.so = so.data(); ts.so_floats = so.size();
        ts.sc = 0.25f;
        expect_throw([&] { (void)xdp::WoM28Plan::make(WoArm::WO_SCALE_COAL_TAIL, 8, ROWS, COLS_WO, 5, ROWS, W_wo.data(), W_wo.size(), P_wo.data(), P_wo.size() * 2u, Y.data(), (size_t)5 * ROWS * 4u, &ts); }, "WoM28 tail rejected in NO_FMA");
    }
#endif
    {
        xdp::JobSpecM28 dup[2] = {j2, j2};
        expect_throw([&] { (void)xdp::InM28Plan::make(InArm::IN_G3_BALANCED, 8, false, COLS_IN, 5, dup, 2); }, "InM28 overlapping job outputs");
    }
}

} // namespace

int main() {
    uint64_t digest = 14695981039346656037ull;
    test_wo_m1(digest);
    test_wo_m28(digest);
    test_in_m1_m28(digest);
    test_special_ieee(digest);
    test_plan_validation();

    std::printf("[test_xdense_pipe] mode=%s PASS=%d FAIL=%d digest=0x%016llx\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                g_pass, g_fail, (unsigned long long)digest);
    return (g_fail == 0) ? 0 : 1;
}
