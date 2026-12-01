// test_xdense_r2.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for Win #50B-v2
// (src/xmx_dense_r2.hpp: WoG2M1Plan, EjG2M1Plan, WoG2M28Plan, EjG2M28Plan & G2 K-group folding).
//
// Build & run (both FMA and -DINK_NO_FMA):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -DINK_XDR2_HOST_ONLY tools/test_xdense_r2.cpp -o /tmp/test_xdense_r2 && /tmp/test_xdense_r2
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -DINK_XDR2_HOST_ONLY -DINK_NO_FMA tools/test_xdense_r2.cpp -o /tmp/test_xdense_r2_nofma && /tmp/test_xdense_r2_nofma

#ifndef INK_XDR2_HOST_ONLY
#define INK_XDR2_HOST_ONLY
#endif
#ifndef INK_Q6C_HOST_ONLY
#define INK_Q6C_HOST_ONLY
#endif
#include "../src/xmx_dense_r2.hpp"
#include "../src/xmx_q6e_compact.hpp"

// Verify zero internal macros leaked from xmx_dense_r2.hpp.
#if defined(INK_XDR2_UNROLL) || defined(XDR2_UNROLL)
#error "Macro leakage detected from xmx_dense_r2.hpp"
#endif

#include <algorithm>
#include <bit>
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
#include <type_traits>
#include <vector>

using namespace ink::xdr2;
namespace q6c = ink::q6c;

static_assert(!std::is_default_constructible_v<WoG2M1Plan>);
static_assert(!std::is_copy_assignable_v<WoG2M1Plan>);
static_assert(!std::is_move_assignable_v<WoG2M1Plan>);
static_assert(!std::is_default_constructible_v<EjG2M1Plan>);
static_assert(!std::is_copy_assignable_v<EjG2M1Plan>);
static_assert(!std::is_move_assignable_v<EjG2M1Plan>);
static_assert(!std::is_default_constructible_v<WoG2M28Plan>);
static_assert(!std::is_copy_assignable_v<WoG2M28Plan>);
static_assert(!std::is_move_assignable_v<WoG2M28Plan>);
static_assert(!std::is_default_constructible_v<EjG2M28Plan>);
static_assert(!std::is_copy_assignable_v<EjG2M28Plan>);
static_assert(!std::is_move_assignable_v<EjG2M28Plan>);
static_assert(sizeof(EjG2Job) == 32);
static_assert(sizeof(EjG2Jobs) == 264);

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool ok, const char *expr, int line) {
    if (ok) {
        ++g_pass;
    } else {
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
    AlignedBuf(AlignedBuf &&o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    size_t bytes() const noexcept { return count * sizeof(T); }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
};

constexpr uint32_t CANARY_BITS = 0x3f812345u;
inline float canary_f32() noexcept { return std::bit_cast<float>(CANARY_BITS); }

void pack_pe_host(const float *x, int mst, int mr, int cols, uint16_t *P) {
    const size_t ps = (size_t)cols * (size_t)mr;
    const int steps = cols / 16;
    std::memset(P, 0, 3u * ps * sizeof(uint16_t));
    for (int st = 0; st < steps; ++st)
        for (int t = 0; t < mr; ++t)
            for (int k = 0; k < 16; ++k) {
                const float v = (t < mst) ? x[(size_t)t * (size_t)cols + (size_t)st * 16u + (size_t)k] : 0.0f;
                uint16_t a = 0, b = 0, c = 0;
                host_ref::split3_f32(v, a, b, c);
                const size_t off = (size_t)st * (size_t)mr * 16u + (size_t)t * 16u + (size_t)k;
                P[0 * ps + off] = a;
                P[1 * ps + off] = b;
                P[2 * ps + off] = c;
            }
}

uint16_t rand_fp16_normal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | ((10u + (rng() % 8u)) << 10) | (rng() & 0x3ffu));
}

uint16_t rand_fp16_subnormal(std::mt19937 &rng) {
    return static_cast<uint16_t>(((rng() & 1u) << 15) | (1u + (rng() % 1023u)));
}

void fill_q8e(uint8_t *dst, int rows, int cols, std::mt19937 &rng) {
    const int nrb = rows / 16, ng = cols / 256;
    for (int u = 0; u < nrb * ng; ++u) {
        uint8_t *o = dst + (size_t)u * TG_Q8;
        for (int i = 0; i < 4096; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 255u) - 127);
        for (int j = 0; j < 8; ++j)
            for (int n = 0; n < 16; ++n) {
                const uint16_t h = rand_fp16_normal(rng);
                std::memcpy(o + 4096 + 32 * j + 2 * n, &h, 2);
            }
    }
}

void fill_q6e(uint8_t *dst, int rows, int cols, std::mt19937 &rng) {
    const int nrb = rows / 16, ng = cols / 256;
    for (int u = 0; u < nrb * ng; ++u) {
        uint8_t *o = dst + (size_t)u * TG_Q6E;
        for (int i = 0; i < 4096; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 64u) - 32);
        for (int st = 0; st < 16; ++st)
            for (int n = 0; n < 16; ++n) {
                const uint16_t h = (n % 2 == 0) ? rand_fp16_subnormal(rng) : rand_fp16_normal(rng);
                const int8_t sc = static_cast<int8_t>((int)(rng() % 63u) - 31);
                const float ds = q6c::scale_word(h, sc);
                std::memcpy(o + 4096 + 64 * st + 4 * n, &ds, 4);
            }
    }
}

void fill_q6c(uint8_t *dst, int rows, int cols, std::mt19937 &rng, bool force_subnormal) {
    const int nrb = rows / 16, ng = cols / 256;
    const size_t db_base = (size_t)nrb * (size_t)ng * Q6C_BODY;
    for (int u = 0; u < nrb * ng; ++u) {
        uint8_t *o = dst + (size_t)u * Q6C_BODY;
        for (size_t i = 0; i < Q6C_SC_OFF; ++i) o[i] = static_cast<uint8_t>(rng() & 0xffu);
        for (size_t i = Q6C_SC_OFF; i < Q6C_BODY; ++i) o[i] = static_cast<uint8_t>((int)(rng() % 63u) - 31);
        uint8_t *dp = dst + db_base + (size_t)u * Q6C_DB;
        for (int n = 0; n < 16; ++n) {
            const uint16_t h = (force_subnormal || (n % 2 == 0)) ? rand_fp16_subnormal(rng) : rand_fp16_normal(rng);
            std::memcpy(dp + 2 * n, &h, 2);
        }
    }
}

void fill_bfe(uint8_t *dst, int rows, int cols, std::mt19937 &rng) {
    const int nrb = (rows + 15) / 16, ng = cols / 256;
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    for (int r16 = 0; r16 < nrb; ++r16)
        for (int g = 0; g < ng; ++g) {
            uint8_t *o = dst + ((size_t)r16 * ng + g) * TG_BF;
            for (int j = 0; j < 8; ++j)
                for (int s = 0; s < 2; ++s)
                    for (int n = 0; n < 16; ++n)
                        for (int k = 0; k < 16; ++k) {
                            const uint16_t bh = (r16 * 16 + n < rows) ? host_ref::bf16_rn(dist(rng)) : (uint16_t)0;
                            const size_t off = (size_t)(1024 * j + 512 * s) + (size_t)(k / 2) * 64u +
                                               (size_t)n * 4u + (size_t)(k % 2) * 2u;
                            std::memcpy(o + off, &bh, 2);
                        }
        }
}

// Independent non-shared incumbent Q6C group evaluator using q6c::code_q6c and q6c::scale_word directly.
void incumbent_q6c_group_oracle(const uint8_t *wp, const uint8_t *dp, const uint16_t *pg, size_t ps, int mr,
                                float *g_out) noexcept {
    for (int i = 0; i < mr * 16; ++i) g_out[i] = 0.0f;
    uint16_t dh[16];
    for (int n = 0; n < 16; ++n) std::memcpy(&dh[n], dp + 2 * n, 2);
    for (int st = 0; st < 16; ++st) {
        float c[8 * 16]{};
        for (int p = 0; p < 3; ++p) {
            const uint16_t *pa = pg + p * ps + (size_t)st * (size_t)mr * 16u;
            for (int t = 0; t < mr; ++t) {
                for (int n = 0; n < 16; ++n) {
                    float acc = (p == 0) ? 0.0f : c[t * 16 + n];
                    for (int k = 0; k < 16; ++k) {
                        const float a = std::bit_cast<float>(static_cast<uint32_t>(pa[t * 16 + k]) << 16);
                        const float w = static_cast<float>(q6c::code_q6c(wp, st, k, n));
                        acc = std::fmaf(a, w, acc);
                    }
                    c[t * 16 + n] = acc;
                }
            }
        }
        for (int n = 0; n < 16; ++n) {
            const int8_t sc = static_cast<int8_t>(wp[q6c::SC_OFF + 16 * st + n]);
            const float ds = q6c::scale_word(dh[n], sc);
            for (int t = 0; t < mr; ++t) g_out[t * 16 + n] = std::fmaf(ds, c[t * 16 + n], g_out[t * 16 + n]);
        }
    }
}

void independent_tail_oracle(const EjG2Tail &tl, int r16, int mst, int ldy, const float *tot_mr16, float *y) noexcept {
    auto indep_mac = [](float acc, float a, float b) noexcept -> float {
#ifdef INK_NO_FMA
        const float prod = a * b;
        return acc + prod;
#else
        return std::fmaf(a, b, acc);
#endif
    };
    float a0[16], a1[16], a2[16], w0[16], w1[16], w2[16], w3[16];
    for (int n = 0; n < 16; ++n) {
        const size_t c = (size_t)r16 * 16u + (size_t)n;
        a0[n] = tl.si[3 * c + 0]; a1[n] = tl.si[3 * c + 1]; a2[n] = tl.si[3 * c + 2];
        w0[n] = tl.cv[4 * c + 0]; w1[n] = tl.cv[4 * c + 1]; w2[n] = tl.cv[4 * c + 2]; w3[n] = tl.cv[4 * c + 3];
    }
    for (int t = 0; t < mst; ++t) {
        for (int n = 0; n < 16; ++n) {
            const float x3 = tot_mr16[t * 16 + n];
            float s = indep_mac(0.0f, a0[n], w0[n]);
            s = indep_mac(s, a1[n], w1[n]);
            s = indep_mac(s, a2[n], w2[n]);
            s = indep_mac(s, x3, w3[n]);
            const float o = (x3 + s) * tl.sc;
            y[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] = o;
            if (tl.res)
                tl.fo[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] =
                    tl.res[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] + o;
            float *sv = (t == mst - 1) ? tl.so : (tl.stok ? tl.stok + (size_t)t * tl.sst : nullptr);
            if (sv) {
                const size_t c = (size_t)r16 * 16u + (size_t)n;
                sv[3 * c + 0] = a1[n]; sv[3 * c + 1] = a2[n]; sv[3 * c + 2] = x3;
            }
            a0[n] = a1[n]; a1[n] = a2[n]; a2[n] = x3;
        }
    }
}

void incumbent_ej_m1_oracle(const JobSpecM1 *js, int nj, bool has_q6c, int cols, std::vector<std::vector<float>> &out_y) {
    const int ng = cols / COLS_BLK;
    out_y.resize((size_t)nj);
    for (int k = 0; k < nj; ++k) {
        const JobSpecM1 &J = js[k];
        const int nrb = (J.rows + 15) / 16;
        out_y[(size_t)k].assign((size_t)J.rows, canary_f32());
        const auto *W = static_cast<const uint8_t *>(J.w);
        for (int r16 = 0; r16 < nrb; ++r16) {
            float grp[NGM][16]{};
            for (int gi = 0; gi < ng; ++gi) {
                uint16_t pe[3 * 256];
                host_ref::split_m1_group_to_pe(J.x + (size_t)gi * 256u, pe);
                const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
                if (J.kind == EK_BF) host_ref::group_bf_m28_host(W + u * TG_BF, pe, 256u, 1, grp[gi]);
                else if (J.kind == EK_Q6) {
                    if (has_q6c) {
                        const uint8_t *dp = W + (size_t)(J.rows >> 4) * (size_t)ng * q6c::BODY + u * q6c::DB;
                        incumbent_q6c_group_oracle(W + u * q6c::BODY, dp, pe, 256u, 1, grp[gi]);
                    } else {
                        host_ref::group_q6e_m28_host(W + u * TG_Q6E, pe, 256u, 1, grp[gi]);
                    }
                } else {
                    host_ref::group_q8_m28_host(W + u * TG_Q8, pe, 256u, 1, grp[gi]);
                }
            }
            const int valid = (J.rows - r16 * 16 < 16) ? 8 : 16;
            for (int n = 0; n < valid; ++n) {
                float tot = 0.0f;
                for (int q = 0; q < ng; ++q) tot = tot + grp[q][n];
                out_y[(size_t)k][(size_t)r16 * 16u + (size_t)n] = tot;
            }
        }
    }
}

void incumbent_ej_m28_oracle(const JobSpecM28 *js, int nj, int mr, bool has_q6c, int cols, int mst,
                             std::vector<std::vector<float>> &out_y) {
    const int ng = cols / COLS_BLK;
    const size_t ps = (size_t)cols * (size_t)mr;
    out_y.resize((size_t)nj);
    for (int k = 0; k < nj; ++k) {
        const JobSpecM28 &J = js[k];
        const int nrb = (J.rows + 15) / 16;
        const size_t y_elems = (size_t)(mst - 1) * (size_t)J.ldy + (size_t)J.rows;
        out_y[(size_t)k].assign(y_elems, canary_f32());
        const auto *W = static_cast<const uint8_t *>(J.w);
        for (int r16 = 0; r16 < nrb; ++r16) {
            float grp[NGM][8 * 16]{};
            for (int gi = 0; gi < ng; ++gi) {
                const uint16_t *pg = J.p + (size_t)gi * 8u * 2u * (size_t)mr * 16u;
                const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
                if (J.kind == EK_BF) host_ref::group_bf_m28_host(W + u * TG_BF, pg, ps, mr, grp[gi]);
                else if (J.kind == EK_Q6) {
                    if (has_q6c) {
                        const uint8_t *dp = W + (size_t)(J.rows >> 4) * (size_t)ng * q6c::BODY + u * q6c::DB;
                        incumbent_q6c_group_oracle(W + u * q6c::BODY, dp, pg, ps, mr, grp[gi]);
                    } else {
                        host_ref::group_q6e_m28_host(W + u * TG_Q6E, pg, ps, mr, grp[gi]);
                    }
                } else {
                    host_ref::group_q8_m28_host(W + u * TG_Q8, pg, ps, mr, grp[gi]);
                }
            }
            const int valid = (J.rows - r16 * 16 < 16) ? 8 : 16;
            for (int t = 0; t < mst; ++t)
                for (int n = 0; n < valid; ++n) {
                    float tot = 0.0f;
                    for (int q = 0; q < ng; ++q) tot = tot + grp[q][t * 16 + n];
                    out_y[(size_t)k][(size_t)t * (size_t)J.ldy + (size_t)r16 * 16u + (size_t)n] = tot;
                }
        }
    }
}

void incumbent_wo_m1_oracle(const uint8_t *W, int rows, int cols, const float *x, float *y, const EjG2Tail *tl) {
    const int ng = cols / COLS_BLK, nrb = rows / 16;
    for (int r16 = 0; r16 < nrb; ++r16) {
        float grp[NGM][16]{};
        for (int gi = 0; gi < ng; ++gi)
            host_ref::group_m1_host(EK_Q8, false, W, rows, ng, r16, gi, x + (size_t)gi * 256u, grp[gi]);
        float tot[16];
        for (int n = 0; n < 16; ++n) {
            float s = 0.0f;
            for (int q = 0; q < ng; ++q) s = s + grp[q][n];
            tot[n] = s;
        }
        if (tl && tl->cv) independent_tail_oracle(*tl, r16, 1, rows, tot, y);
        else
            for (int n = 0; n < 16; ++n) y[(size_t)r16 * 16u + (size_t)n] = tot[n];
    }
}

void incumbent_wo_m28_oracle(const uint8_t *W, int rows, int cols, int mr, int mst, int ldy, const uint16_t *P,
                             float *y, const EjG2Tail *tl) {
    const int ng = cols / COLS_BLK, nrb = rows / 16;
    const size_t ps = (size_t)cols * (size_t)mr;
    for (int r16 = 0; r16 < nrb; ++r16) {
        float grp[NGM][8 * 16]{};
        for (int gi = 0; gi < ng; ++gi)
            host_ref::group_q8_m28_host(W + ((size_t)r16 * ng + gi) * TG_Q8,
                                        P + (size_t)gi * 8u * 2u * (size_t)mr * 16u, ps, mr, grp[gi]);
        float tot[8 * 16]{};
        for (int t = 0; t < mst; ++t)
            for (int n = 0; n < 16; ++n) {
                float s = 0.0f;
                for (int q = 0; q < ng; ++q) s = s + grp[q][t * 16 + n];
                tot[t * 16 + n] = s;
            }
        if (tl && tl->cv) independent_tail_oracle(*tl, r16, mst, ldy, tot, y);
        else {
            for (int t = 0; t < mst; ++t)
                for (int n = 0; n < 16; ++n) y[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] = tot[t * 16 + n];
        }
    }
}

size_t count_f32_bit_diffs(const float *a, const float *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) ++d;
    return d;
}

void test_q6c_and_fp16_parity() {
    int fp16_diffs = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint32_t got = std::bit_cast<uint32_t>(host_ref::fp16_to_f32_exact(static_cast<uint16_t>(h)));
        const uint32_t ref = q6c::h2f_bits<q6c::HostLanes>(h);
        if (got != ref) ++fp16_diffs;
    }
    CHECK(fp16_diffs == 0);
    CHECK(std::bit_cast<uint32_t>(host_ref::fp16_to_f32_exact(0x7c01u)) == 0x7fc02000u);
    CHECK(std::bit_cast<uint32_t>(host_ref::fp16_to_f32_exact(0xfc01u)) == 0xffc02000u);

    std::vector<uint8_t> zeros(Q6C_BODY, 0u);
    int zero_diffs = 0;
    for (int st = 0; st < 16; ++st)
        for (int k = 0; k < 16; ++k)
            for (int n = 0; n < 16; ++n) {
                const int8_t got = host_ref::q6c_decode_code(zeros.data(), st, k, n);
                const int8_t ref = q6c::code_q6c(zeros.data(), st, k, n);
                if (got != 0 || got != ref) ++zero_diffs;
            }
    CHECK(zero_diffs == 0);

    std::mt19937 rng(0x6C0DEC0u);
    std::vector<uint8_t> rand_body(Q6C_BODY);
    for (uint8_t &b : rand_body) b = static_cast<uint8_t>(rng() & 0xffu);
    int rand_diffs = 0;
    for (int st = 0; st < 16; ++st)
        for (int k = 0; k < 16; ++k)
            for (int n = 0; n < 16; ++n) {
                const int8_t got = host_ref::q6c_decode_code(rand_body.data(), st, k, n);
                const int8_t ref = q6c::code_q6c(rand_body.data(), st, k, n);
                if (got != ref) ++rand_diffs;
            }
    CHECK(rand_diffs == 0);
}

void test_plan_validations() {
    // 1. WoG2M1Plan (supports ALL ng in 1..12, incl. odd ng=1,3,9 and even ng=6,12!)
    {
        const int rows = 2304;
        AlignedBuf<uint8_t> W((size_t)(rows / 16) * 12u * TG_Q8);
        AlignedBuf<float> x(3072), y(rows), cv(rows * 4), si(rows * 3 + 16), so(rows * 3), res(rows), fo(rows), stok(rows * 3);

        auto p12 = WoG2M1Plan::make(rows, 3072, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes());
        CHECK(p12.num_wgs() == 144 && p12.local_size() == 6 && p12.threads() == 864u);
        auto p6 = WoG2M1Plan::make(rows, 1536, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes());
        CHECK(p6.num_wgs() == 144 && p6.local_size() == 3 && p6.threads() == 432u);
        auto p3 = WoG2M1Plan::make(rows, 768, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes());
        CHECK(p3.num_wgs() == 144 && p3.local_size() == 2 && p3.threads() == 288u);
        auto p1 = WoG2M1Plan::make(rows, 256, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes());
        CHECK(p1.num_wgs() == 144 && p1.local_size() == 1 && p1.threads() == 144u);

        EXPECT_REJECT(WoG2M1Plan::make(rows, 0, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes()));
        EXPECT_REJECT(WoG2M1Plan::make(rows, 3328, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes()));
        EXPECT_REJECT(WoG2M1Plan::make(8, 3072, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes()));

        TailSpec ts{};
        ts.cv = cv.data(); ts.cv_floats = cv.count;
        ts.si = si.data(); ts.si_floats = (size_t)rows * 3u;
        ts.so = so.data(); ts.so_floats = so.count;
        ts.res = res.data(); ts.res_floats = res.count;
        ts.fo = fo.data(); ts.fo_floats = fo.count;
        ts.sc = -1e30f;
        CHECK(WoG2M1Plan::make(rows, 3072, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes(), &ts).has_tail());
        {
            TailSpec ts_ip = ts; ts_ip.so = si.data(); ts_ip.so_floats = (size_t)rows * 3u;
            CHECK(WoG2M1Plan::make(rows, 3072, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes(), &ts_ip).has_tail());
        }
        {
            TailSpec bad = ts; bad.so = si.data() + 1; bad.so_floats = (size_t)rows * 3u;
            EXPECT_REJECT_MSG(WoG2M1Plan::make(rows, 3072, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes(), &bad), "overlap");
        }
        {
            TailSpec bad = ts; bad.stok = stok.data(); bad.stok_floats = stok.count; bad.sst = (size_t)rows * 3u;
            EXPECT_REJECT(WoG2M1Plan::make(rows, 3072, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes(), &bad));
        }
        for (float bad_sc : {-1.0001e30f, std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
            TailSpec bad = ts; bad.sc = bad_sc;
            EXPECT_REJECT(WoG2M1Plan::make(rows, 3072, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes(), &bad));
        }
    }

    // 2. EjG2M1Plan & EjG2M28Plan (incl. 64B Q6C alignment vs 16B Q6E alignment)
    {
        const int cols = 2304, ng = 9, mr = 8, mst = 5;
        AlignedBuf<uint8_t> w0(3u * ng * TG_Q8), w1(2u * ng * TG_BF), w2(2u * ng * Q6C_TILE + 64u), w2_q6e(2u * ng * TG_Q6E + 64u);
        AlignedBuf<float> x0(cols), y0((size_t)mst * 64), y1((size_t)mst * 32), y2((size_t)mst * 32);
        AlignedBuf<uint16_t> p0((size_t)3 * cols * mr);

        JobSpecM1 js1[3]{};
        js1[0] = {w0.data(), w0.bytes(), EK_Q8, 48, x0.data(), x0.bytes(), y0.data(), y0.bytes(), 64};
        js1[1] = {w1.data(), w1.bytes(), EK_BF, 24, x0.data(), x0.bytes(), y1.data(), y1.bytes(), 32};
        js1[2] = {w2.data(), 2u * ng * Q6C_TILE, EK_Q6, 32, x0.data(), x0.bytes(), y2.data(), y2.bytes(), 32};
        auto pl1 = EjG2M1Plan::make(true, cols, js1, 3);
        CHECK(pl1.num_wgs() == 7 && pl1.local_size() == 5 && pl1.threads() == 35u);

        {
            JobSpecM1 bad_q6c = js1[2]; bad_q6c.w = w2.data() + 16;
            EXPECT_REJECT_MSG(EjG2M1Plan::make(true, cols, &bad_q6c, 1), "alignment");
            JobSpecM1 ok_q6e = js1[2]; ok_q6e.w = w2_q6e.data() + 16; ok_q6e.w_bytes = 2u * ng * TG_Q6E;
            CHECK(EjG2M1Plan::make(false, cols, &ok_q6e, 1).num_wgs() == 2);
        }

        JobSpecM28 js28[3]{};
        js28[0] = {w0.data(), w0.bytes(), EK_Q8, 48, p0.data(), p0.bytes(), y0.data(), y0.bytes(), 64};
        js28[1] = {w1.data(), w1.bytes(), EK_BF, 24, p0.data(), p0.bytes(), y1.data(), y1.bytes(), 32};
        js28[2] = {w2.data(), 2u * ng * Q6C_TILE, EK_Q6, 32, p0.data(), p0.bytes(), y2.data(), y2.bytes(), 32};
        auto pl28 = EjG2M28Plan::make(mr, true, cols, mst, js28, 3);
        CHECK(pl28.num_wgs() == 7 && pl28.local_size() == 5 && pl28.threads() == 35u);

        {
            JobSpecM28 bad_q6c = js28[2]; bad_q6c.w = w2.data() + 16;
            EXPECT_REJECT_MSG(EjG2M28Plan::make(mr, true, cols, mst, &bad_q6c, 1), "alignment");
            JobSpecM28 ov[2] = {js28[0], js28[1]}; ov[1].y = js28[0].y; ov[1].y_bytes = js28[0].y_bytes;
            EXPECT_REJECT_MSG(EjG2M28Plan::make(mr, false, cols, mst, ov, 2), "overlap");
        }
        EXPECT_REJECT(EjG2M28Plan::make(3, false, cols, 2, js28, 1));
        EXPECT_REJECT(EjG2M28Plan::make(8, false, cols, 9, js28, 1));
    }

    // 3. WoG2M28Plan
    {
        const int rows = 2304, ldy = 2304, mr = 8, mst = 5;
        AlignedBuf<uint8_t> W((size_t)(rows / 16) * 12u * TG_Q8);
        AlignedBuf<uint16_t> P((size_t)3 * 3072 * mr);
        AlignedBuf<float> y((size_t)mst * ldy), cv(rows * 4), si(rows * 3 + 16), so(rows * 3),
            res((size_t)mst * ldy), fo((size_t)mst * ldy), stok((size_t)(mst - 1) * rows * 3);

        auto p12 = WoG2M28Plan::make(mr, rows, 3072, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), y.data(), y.bytes());
        CHECK(p12.num_wgs() == 144 && p12.local_size() == 6 && p12.threads() == 864u);
        auto p6 = WoG2M28Plan::make(mr, rows, 1536, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), y.data(), y.bytes());
        CHECK(p6.num_wgs() == 144 && p6.local_size() == 3 && p6.threads() == 432u);
        auto p3 = WoG2M28Plan::make(mr, rows, 768, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), y.data(), y.bytes());
        CHECK(p3.num_wgs() == 144 && p3.local_size() == 2 && p3.threads() == 288u);

        TailSpec ts{};
        ts.cv = cv.data(); ts.cv_floats = cv.count;
        ts.si = si.data(); ts.si_floats = (size_t)rows * 3u;
        ts.so = so.data(); ts.so_floats = so.count;
        ts.stok = stok.data(); ts.stok_floats = stok.count; ts.sst = (size_t)rows * 3u;
        ts.res = res.data(); ts.res_floats = res.count;
        ts.fo = fo.data(); ts.fo_floats = fo.count;
        ts.sc = 0.25f;
#ifdef INK_NO_FMA
        EXPECT_REJECT(WoG2M28Plan::make(mr, rows, 3072, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), y.data(), y.bytes(), &ts));
#else
        CHECK(WoG2M28Plan::make(mr, rows, 3072, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), y.data(), y.bytes(), &ts).has_tail());
        TailSpec bad = ts; bad.so = si.data() + 1; bad.so_floats = (size_t)rows * 3u;
        EXPECT_REJECT_MSG(WoG2M28Plan::make(mr, rows, 3072, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), y.data(), y.bytes(), &bad), "overlap");
#endif
    }
}

void test_g2_bit_exact_all_4_families() {
    std::mt19937 rng(0x50B201u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int col_list[] = {256, 768, 1536, 2304, 3072};

    // Family 1: WoG2M1 (all widths incl. odd ng=1,3,9 + tail + in-place so==si)
    for (int cols : col_list) {
        const int ng = cols / COLS_BLK;
        for (int rows : {16, 48, 64}) {
            AlignedBuf<uint8_t> W((size_t)(rows / 16) * ng * TG_Q8);
            fill_q8e(W.data(), rows, cols, rng);
            AlignedBuf<float> x(cols), cv(rows * 4), si_init(rows * 3), res(rows);
            for (size_t i = 0; i < x.count; ++i) x.data()[i] = dist(rng);
            for (size_t i = 0; i < cv.count; ++i) cv.data()[i] = dist(rng);
            for (size_t i = 0; i < si_init.count; ++i) si_init.data()[i] = dist(rng);
            for (size_t i = 0; i < res.count; ++i) res.data()[i] = dist(rng);

            {
                AlignedBuf<float> y(rows + 16), y_ref(rows);
                std::fill(y.data(), y.data() + y.count, canary_f32());
                auto pl = WoG2M1Plan::make(rows, cols, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), (size_t)rows * sizeof(float));
                host_ref::eval_wo_g2_m1(pl);
                incumbent_wo_m1_oracle(W.data(), rows, cols, x.data(), y_ref.data(), nullptr);
                CHECK(count_f32_bit_diffs(y.data(), y_ref.data(), rows) == 0);
                for (size_t c = 0; c < 16u; ++c) CHECK(std::bit_cast<uint32_t>(y.data()[rows + c]) == CANARY_BITS);
            }
            for (bool ip : {false, true}) {
                for (bool use_res : {false, true}) {
                    AlignedBuf<float> y(rows + 16), y_ref(rows), si(rows * 3), so(rows * 3 + 16), fo(rows + 16);
                    AlignedBuf<float> si_r(rows * 3), so_r(rows * 3), fo_r(rows);
                    std::memcpy(si.data(), si_init.data(), si_init.bytes());
                    std::memcpy(si_r.data(), si_init.data(), si_init.bytes());
                    std::fill(y.data(), y.data() + y.count, canary_f32());
                    std::fill(so.data(), so.data() + so.count, canary_f32());
                    std::fill(fo.data(), fo.data() + fo.count, canary_f32());

                    TailSpec ts{};
                    ts.cv = cv.data(); ts.cv_floats = cv.count;
                    ts.si = si.data(); ts.si_floats = si.count;
                    ts.so = ip ? si.data() : so.data(); ts.so_floats = (size_t)rows * 3u;
                    if (use_res) { ts.res = res.data(); ts.res_floats = res.count; ts.fo = fo.data(); ts.fo_floats = rows; }
                    ts.sc = 0.375f;

                    auto pl = WoG2M1Plan::make(rows, cols, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), (size_t)rows * sizeof(float), &ts);
                    host_ref::eval_wo_g2_m1(pl);

                    EjG2Tail tl_r{cv.data(), si_r.data(), ip ? si_r.data() : so_r.data(), nullptr,
                                  use_res ? res.data() : nullptr, use_res ? fo_r.data() : nullptr, 0, ts.sc};
                    incumbent_wo_m1_oracle(W.data(), rows, cols, x.data(), y_ref.data(), &tl_r);

                    CHECK(count_f32_bit_diffs(y.data(), y_ref.data(), rows) == 0);
                    CHECK(count_f32_bit_diffs(ip ? si.data() : so.data(), ip ? si_r.data() : so_r.data(), (size_t)rows * 3u) == 0);
                    if (use_res) CHECK(count_f32_bit_diffs(fo.data(), fo_r.data(), rows) == 0);
                }
            }
        }
    }

    // Family 2: EjG2M1 (multi-job M=1 mixed Q8E + BFE incl. 8-row tails + Q6E / Q6C)
    for (int cols : col_list) {
        const int ng = cols / COLS_BLK;
        for (bool has_q6c : {false, true}) {
            const int rows[5] = {48, 24, 32, 8, 40};
            const int kinds[5] = {EK_Q8, EK_BF, EK_Q6, EK_BF, EK_BF};
            AlignedBuf<float> x((size_t)cols);
            for (size_t i = 0; i < x.count; ++i) x.data()[i] = dist(rng);

            std::vector<AlignedBuf<uint8_t>> W;
            std::vector<AlignedBuf<float>> Y;
            JobSpecM1 js[5]{};
            for (int k = 0; k < 5; ++k) {
                const int nrb = (rows[k] + 15) / 16;
                W.emplace_back((size_t)nrb * ng * detail::unit_bytes(kinds[k], has_q6c));
                if (kinds[k] == EK_Q8) fill_q8e(W.back().data(), rows[k], cols, rng);
                else if (kinds[k] == EK_BF) fill_bfe(W.back().data(), rows[k], cols, rng);
                else if (has_q6c) fill_q6c(W.back().data(), rows[k], cols, rng, true);
                else fill_q6e(W.back().data(), rows[k], cols, rng);

                Y.emplace_back((size_t)rows[k] + 16u);
                std::fill(Y.back().data(), Y.back().data() + Y.back().count, canary_f32());
                js[k] = {W.back().data(), W.back().bytes(), kinds[k], rows[k],
                         x.data(), x.bytes(), Y.back().data(), (size_t)rows[k] * sizeof(float), rows[k]};
            }
            auto pl = EjG2M1Plan::make(has_q6c, cols, js, 5);
            host_ref::eval_ej_g2_m1(pl);
            std::vector<std::vector<float>> ref_y;
            incumbent_ej_m1_oracle(js, 5, has_q6c, cols, ref_y);
            for (int k = 0; k < 5; ++k) {
                CHECK(count_f32_bit_diffs(Y[(size_t)k].data(), ref_y[(size_t)k].data(), (size_t)rows[k]) == 0);
                for (size_t c = 0; c < 16u; ++c) CHECK(std::bit_cast<uint32_t>(Y[(size_t)k].data()[(size_t)rows[k] + c]) == CANARY_BITS);
            }
        }
    }

    // Family 3 & 4: WoG2M28 & EjG2M28
    for (int mr : {2, 4, 8}) {
        const int mst = (mr == 8) ? 5 : ((mr == 4) ? 4 : 2);
        for (int cols : col_list) {
            const int ng = cols / COLS_BLK;
            AlignedBuf<float> x_raw((size_t)mst * cols);
            for (size_t i = 0; i < x_raw.count; ++i) x_raw.data()[i] = dist(rng);
            AlignedBuf<uint16_t> P((size_t)3 * cols * mr);
            pack_pe_host(x_raw.data(), mst, mr, cols, P.data());

            // WoG2M28
            {
                const int rows = 48, ldy = 64;
                const size_t y_elems = (size_t)(mst - 1) * ldy + rows;
                AlignedBuf<uint8_t> W((size_t)(rows / 16) * ng * TG_Q8);
                fill_q8e(W.data(), rows, cols, rng);
                AlignedBuf<float> y(y_elems + 16), y_ref(y_elems);
                std::fill(y.data(), y.data() + y.count, canary_f32());
                std::fill(y_ref.data(), y_ref.data() + y_ref.count, canary_f32());
                auto pl = WoG2M28Plan::make(mr, rows, cols, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), y.data(), y_elems * sizeof(float));
                host_ref::eval_wo_g2_m28(pl);
                incumbent_wo_m28_oracle(W.data(), rows, cols, mr, mst, ldy, P.data(), y_ref.data(), nullptr);
                CHECK(count_f32_bit_diffs(y.data(), y_ref.data(), y_elems) == 0);
#ifndef INK_NO_FMA
                const size_t sst = (size_t)rows * 3u + 12u;
                const size_t stok_elems = (size_t)(mst - 2) * sst + (size_t)rows * 3u;
                AlignedBuf<float> cv(rows * 4), si(rows * 3), si_r(rows * 3), stok(stok_elems + 16), stok_r(stok_elems),
                    res(y_elems), fo(y_elems + 16), fo_r(y_elems), yt(y_elems + 16), yt_r(y_elems);
                for (size_t i = 0; i < cv.count; ++i) cv.data()[i] = dist(rng);
                for (size_t i = 0; i < si.count; ++i) si.data()[i] = si_r.data()[i] = dist(rng);
                for (size_t i = 0; i < res.count; ++i) res.data()[i] = dist(rng);
                std::fill(yt.data(), yt.data() + yt.count, canary_f32());
                std::fill(yt_r.data(), yt_r.data() + yt_r.count, canary_f32());
                std::fill(fo.data(), fo.data() + fo.count, canary_f32());
                std::fill(fo_r.data(), fo_r.data() + fo_r.count, canary_f32());
                std::fill(stok.data(), stok.data() + stok.count, canary_f32());
                std::fill(stok_r.data(), stok_r.data() + stok_r.count, canary_f32());
                TailSpec ts{};
                ts.cv = cv.data(); ts.cv_floats = cv.count;
                ts.si = si.data(); ts.si_floats = si.count;
                ts.so = si.data(); ts.so_floats = si.count; // in-place so == si!
                ts.stok = stok.data(); ts.stok_floats = stok_elems; ts.sst = sst;
                ts.res = res.data(); ts.res_floats = y_elems;
                ts.fo = fo.data(); ts.fo_floats = y_elems;
                ts.sc = 0.5f;
                auto plt = WoG2M28Plan::make(mr, rows, cols, mst, ldy, W.data(), W.bytes(), P.data(), P.bytes(), yt.data(), y_elems * sizeof(float), &ts);
                host_ref::eval_wo_g2_m28(plt);
                EjG2Tail tlr{cv.data(), si_r.data(), si_r.data(), stok_r.data(), res.data(), fo_r.data(), sst, ts.sc};
                incumbent_wo_m28_oracle(W.data(), rows, cols, mr, mst, ldy, P.data(), yt_r.data(), &tlr);
                CHECK(count_f32_bit_diffs(yt.data(), yt_r.data(), y_elems) == 0);
                CHECK(count_f32_bit_diffs(fo.data(), fo_r.data(), y_elems) == 0);
                CHECK(count_f32_bit_diffs(si.data(), si_r.data(), (size_t)rows * 3u) == 0);
                CHECK(count_f32_bit_diffs(stok.data(), stok_r.data(), stok_elems) == 0);
#endif
            }

            // EjG2M28 (Q6E & Q6C)
            for (bool has_q6c : {false, true}) {
                const int rows[5] = {48, 24, 32, 8, 40};
                const int kinds[5] = {EK_Q8, EK_BF, EK_Q6, EK_BF, EK_BF};
                const int ldys[5] = {64, 32, 48, 16, 48};
                std::vector<AlignedBuf<uint8_t>> W;
                std::vector<AlignedBuf<float>> Y;
                JobSpecM28 js[5]{};
                for (int k = 0; k < 5; ++k) {
                    const int nrb = (rows[k] + 15) / 16;
                    W.emplace_back((size_t)nrb * ng * detail::unit_bytes(kinds[k], has_q6c));
                    if (kinds[k] == EK_Q8) fill_q8e(W.back().data(), rows[k], cols, rng);
                    else if (kinds[k] == EK_BF) fill_bfe(W.back().data(), rows[k], cols, rng);
                    else if (has_q6c) fill_q6c(W.back().data(), rows[k], cols, rng, true);
                    else fill_q6e(W.back().data(), rows[k], cols, rng);
                    const size_t y_elems = (size_t)(mst - 1) * ldys[k] + rows[k];
                    Y.emplace_back(y_elems + 16u);
                    std::fill(Y.back().data(), Y.back().data() + Y.back().count, canary_f32());
                    js[k] = {W.back().data(), W.back().bytes(), kinds[k], rows[k],
                             P.data(), P.bytes(), Y.back().data(), y_elems * sizeof(float), ldys[k]};
                }
                auto pl = EjG2M28Plan::make(mr, has_q6c, cols, mst, js, 5);
                host_ref::eval_ej_g2_m28(pl);
                std::vector<std::vector<float>> ref_y;
                incumbent_ej_m28_oracle(js, 5, mr, has_q6c, cols, mst, ref_y);
                for (int k = 0; k < 5; ++k) {
                    const size_t y_elems = ref_y[(size_t)k].size();
                    CHECK(count_f32_bit_diffs(Y[(size_t)k].data(), ref_y[(size_t)k].data(), y_elems) == 0);
                    for (size_t c = 0; c < 16u; ++c) CHECK(std::bit_cast<uint32_t>(Y[(size_t)k].data()[y_elems + c]) == CANARY_BITS);
                }
            }
        }
    }
}

void test_signed_zero_directed_tail_and_mutants() {
    float neg_zeros[12];
    for (int q = 0; q < 12; ++q) neg_zeros[q] = -0.0f;
    for (int ng : {1, 3, 6, 9, 12}) CHECK(std::bit_cast<uint32_t>(host_ref::fold_ascending(neg_zeros, ng)) == 0x00000000u);
    float mutant_no_init = neg_zeros[0];
    for (int q = 1; q < 12; ++q) mutant_no_init = mutant_no_init + neg_zeros[q];
    CHECK(std::bit_cast<uint32_t>(mutant_no_init) == 0x80000000u);

    // Directed M1 FMA vs INK_NO_FMA tail test: (-1)*1 + (1+2^-13)*(1-2^-13)
    {
        const int rows = 32, cols = 512;
        AlignedBuf<uint8_t> W(2u * 2u * TG_Q8);
        AlignedBuf<float> x(cols), y(rows), y_ref(rows), cv(rows * 4), si(rows * 3), so(rows * 3), so_ref(rows * 3);
        const float p = 1.0f + std::ldexp(1.0f, -13), q = 1.0f - std::ldexp(1.0f, -13);
        for (int r = 0; r < rows; ++r) {
            si.data()[3 * r + 0] = -1.0f; si.data()[3 * r + 1] = p;
            cv.data()[4 * r + 0] = 1.0f; cv.data()[4 * r + 1] = q;
        }
        TailSpec ts{};
        ts.cv = cv.data(); ts.cv_floats = cv.count;
        ts.si = si.data(); ts.si_floats = si.count;
        ts.so = so.data(); ts.so_floats = so.count;
        ts.sc = 1.0f;
        auto pl = WoG2M1Plan::make(rows, cols, W.data(), W.bytes(), x.data(), x.bytes(), y.data(), y.bytes(), &ts);
        host_ref::eval_wo_g2_m1(pl);
        EjG2Tail tl_r{cv.data(), si.data(), so_ref.data(), nullptr, nullptr, nullptr, 0, 1.0f};
        incumbent_wo_m1_oracle(W.data(), rows, cols, x.data(), y_ref.data(), &tl_r);
        CHECK(count_f32_bit_diffs(y.data(), y_ref.data(), rows) == 0);
        const uint32_t expected_bits =
#ifdef INK_NO_FMA
            0x00000000u;
#else
            std::bit_cast<uint32_t>(-std::ldexp(1.0f, -26));
#endif
        for (int r = 0; r < rows; ++r) CHECK(std::bit_cast<uint32_t>(y.data()[r]) == expected_bits);
    }

    // Reverse K-group fold mutant
    {
        const float slm[12] = {1e7f, 0.3f, -1e7f, 0.1f, 0.2f, -0.7f, 1e-4f, 3.1415927f, -2.7182818f, 0.05f, -0.05f, 1e-5f};
        const float asc = host_ref::fold_ascending(slm, 12);
        float desc = 0.0f;
        for (int q = 11; q >= 0; --q) desc = desc + slm[q];
        CHECK(std::bit_cast<uint32_t>(asc) != std::bit_cast<uint32_t>(desc));
    }
}

} // namespace

int main() {
    test_q6c_and_fp16_parity();
    test_plan_validations();
    test_g2_bit_exact_all_4_families();
    test_signed_zero_directed_tail_and_mutants();

    const char *mode =
#ifdef INK_NO_FMA
        "INK_NO_FMA";
#else
        "FMA";
#endif
    std::printf("test_xdense_r2 [%s]: %d/%d PASS (%d FAIL)\n", mode, g_pass, g_pass + g_fail, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
