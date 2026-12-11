// test_q6c_dense: host-only ASan/UBSan verification of src/xmx_q6c_dense.hpp (super-tiled Q6C prompt GEMM for T > 8).
// No SYCL, no card. Verifies bit-exact parity against xd::dense<4,4,2,2,4,false,8,false,true,false,true> (K_Q6_KE) in
// BOTH FMA and -DINK_NO_FMA builds:
//  1. Super-tile geometry & dense_decode_lane against incumbent Q6E chain (random + edge fp16 d incl. subnormals, +-0,
//     +-Inf, NaNs x all 256 int8 sc values).
//  2. DensePlan::make: valid plans accepted; every negative shape/alignment/capacity/overflow/overlap case refused.
//  3. Faithful XDenseQ6C emulation (64x128 work-groups, 16 sub-groups, double-buffered SLM bs/ss, c % CPG == 0 base-d
//     caching, exact DPAS/FMA/group-fold/tail-store schedule, strict OOB bounds checks, dual poisons + red-zone guards)
//     against independent xd::dense Q6E emulation across T = 9, 16, 64, 300, 512, ldy == rows and ldy > rows, pp > mpad *
//     cols, random and witness inputs, and edge-d matrices.
//  4. All 18 real GGUF Q6_K attention matrices (22 uses/pass, 34,848,000 B saved/pass): 100% of tiles decoded and
//     verified against Q6E, plus emulated XDenseQ6C vs xd::dense Q6E on real matrices (T = 9, 16, 64, and 512).
//  5. Mutants: 14 one-fault variants of XDenseQ6C (decode, subnormal flush, stale d across groups, SLM indexing, group
//     fold, pair order, tail guard) — every fault caught, control at 0.
//
// Build (both FMA and -DINK_NO_FMA; delete temp binaries after running):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_q6c_dense.cpp -o /tmp/test_q6c_dense && /tmp/test_q6c_dense [model.gguf]
// Exit: 0 PASS, 1 FAIL, 2 usage, 5 NO VERDICT (--no-gguf).
#ifdef INK_Q6CD_HOST_ONLY
#include "../src/xmx_q6c_dense.hpp"
#define Q6CD_TEST_CMDLINE_HOST_ONLY 1
#else
#define INK_Q6CD_HOST_ONLY
#include "../src/xmx_q6c_dense.hpp"
#undef INK_Q6CD_HOST_ONLY
#endif
#include "../src/gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#if (defined(INK_Q6CD_HOST_ONLY) && !defined(Q6CD_TEST_CMDLINE_HOST_ONLY)) || defined(INK_Q6C_HOST_ONLY) || defined(INK_Q6CD_ISA_ONLY)
#error "xmx_q6c_dense.hpp leaked a mode macro"
#endif

using namespace ink;
namespace q = ink::q6c;

namespace {
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

int fails = 0;
uint64_t compared_words = 0;
uint64_t digest = 0x9E3779B97F4A7C15ull;

#define CHECK(c, ...) do { \
    if (!(c)) { \
        ++fails; \
        if (fails <= 60) { \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__); \
            std::printf("\n"); \
        } \
    } \
} while (0)

uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }
uint16_t ld16(const uint8_t *p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
size_t round16(size_t b) { return (b + 15) / 16 * 16; }

void dig(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        digest ^= b[i];
        digest *= 0x100000001B3ull;
    }
}

// ---- independent IEEE fp16->fp32 & incumbent Q6_K -> Q6_KP -> Q6_KU -> Q6E chain ----
float ref_h2f(uint16_t h) {
    const bool neg = (h >> 15) != 0;
    const int e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) return bf((neg ? 0x80000000u : 0u) | 0x7f800000u | (m ? 0x00400000u | (static_cast<uint32_t>(m) << 13) : 0u));
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(1024 + m), e - 25);
    return neg ? -v : v;
}

void ref_q6kp_block(const uint8_t *src, uint8_t *dst, int cols, int b) {
    const uint8_t *s = src + 210 * b;
    for (int i = 0; i < 128; ++i) dst[128 * b + i] = s[i];
    for (int i = 0; i < 64; ++i) dst[cols / 2 + 64 * b + i] = s[128 + i];
    for (int i = 0; i < 16; ++i) dst[cols / 2 + cols / 4 + 16 * b + i] = s[192 + i];
    dst[cols / 2 + cols / 4 + cols / 16 + 2 * b] = s[208];
    dst[cols / 2 + cols / 4 + cols / 16 + 2 * b + 1] = s[209];
}

void ref_q6ku_from_p(const uint8_t *src, size_t srb, uint8_t *dst, size_t drb, int cols, size_t nrows) {
    const int nc = cols / 32;
    for (size_t r = 0; r < nrows; ++r)
        for (int c = 0; c < nc; ++c) {
            const uint8_t *row = src + r * srb;
            uint8_t *out = dst + r * drb;
            const int sb = c >> 3, ib = c & 7, n = ib >> 2, w = ib & 3;
            const uint8_t *ql = row + 128 * sb + 64 * n + 32 * (w & 1);
            const uint8_t *qh = row + cols / 2 + 64 * sb + 32 * n;
            const int8_t *sc = reinterpret_cast<const int8_t *>(row + cols / 2 + cols / 4) + 16 * sb + 8 * n + 2 * w;
            const float d = ref_h2f(ld16(row + cols / 2 + cols / 4 + cols / 16 + 2 * sb));
            const int lo_shift = (w >> 1) * 4, hi_shift = 2 * w;
            for (int i = 0; i < 32; ++i) {
                const uint32_t q6 = ((ql[i] >> lo_shift) & 0xFu) | (((qh[i] >> hi_shift) & 3u) << 4);
                out[32 * c + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q6) - 32));
            }
            const float s0 = d * static_cast<float>(sc[0]), s1 = d * static_cast<float>(sc[1]);
            std::memcpy(out + cols + 4 * (2 * c), &s0, 4);
            std::memcpy(out + cols + 4 * (2 * c + 1), &s1, 4);
        }
}

void ref_repack_q6e(const uint8_t *src, size_t srb, int rows, int cols, uint8_t *dst) {
    const int ng = cols / 256;
    for (int u = 0; u < (rows / 16) * ng; ++u)
        for (int n = 0; n < 16; ++n) {
            const int r16 = u / ng, g = u % ng;
            const uint8_t *row = src + static_cast<size_t>(r16 * 16 + n) * srb;
            uint8_t *o = dst + static_cast<size_t>(u) * 5120;
            for (int s = 0; s < 16; ++s)
                for (int k = 0; k < 16; ++k) o[256 * s + 64 * (k / 4) + 4 * n + k % 4] = row[g * 256 + 16 * s + k];
            for (int s = 0; s < 16; ++s)
                for (int b = 0; b < 4; ++b) o[4096 + 64 * s + 4 * n + b] = row[cols + 4 * (g * 16 + s) + b];
        }
}

struct Chain {
    std::vector<uint8_t> planar, q6ku, q6e;
    size_t prb = 0, urb = 0;
};

Chain incumbent_chain(const uint8_t *raw, int rows, int cols) {
    Chain c;
    const size_t rb = static_cast<size_t>(cols / 256) * 210;
    c.prb = round16(rb);
    c.urb = round16(static_cast<size_t>(cols) + static_cast<size_t>(cols / 4));
    c.planar.assign(c.prb * rows, 0);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 256; ++b)
            ref_q6kp_block(raw + static_cast<size_t>(r) * rb, c.planar.data() + static_cast<size_t>(r) * c.prb, cols, b);
    c.q6ku.assign(c.urb * rows, 0);
    ref_q6ku_from_p(c.planar.data(), c.prb, c.q6ku.data(), c.urb, cols, static_cast<size_t>(rows));
    c.q6e.assign(static_cast<size_t>(rows / 16) * (cols / 256) * 5120, 0);
    ref_repack_q6e(c.q6ku.data(), c.urb, rows, cols, c.q6e.data());
    return c;
}

std::vector<uint8_t> pack_raw(const uint8_t *raw, int rows, int cols) {
    const q::Geo g = q::Geo::make(rows, cols);
    std::vector<uint8_t> out(g.bytes(), 0xEE);
    q::pack_matrix(raw, static_cast<size_t>(cols / 256) * 210, q::SRC_RAW, rows, cols, out.data(), out.size());
    return out;
}

// ---- deterministic IEEE floating point & BF16 split3 (xd::split) ----
float quiet(float x) { return bf(fb(x) | 0x00400000u); }
float r_add(float a, float b) {
    if (std::isnan(a)) return quiet(a);
    if (std::isnan(b)) return quiet(b);
    return a + b;
}
float r_mul(float a, float b) {
    if (std::isnan(a)) return quiet(a);
    if (std::isnan(b)) return quiet(b);
    return a * b;
}
float r_fma(float a, float b, float c) {
    if (std::isnan(a)) return quiet(a);
    if (std::isnan(b)) return quiet(b);
    if (std::isnan(c)) return quiet(c);
    return std::fma(a, b, c);
}
uint16_t bf_rn(float f) {
    const uint32_t u = fb(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf_f(uint16_t b) { return bf(static_cast<uint32_t>(b) << 16); }
void split3(float x, uint16_t &a, uint16_t &b, uint16_t &c) {
    a = bf_rn(x);
    const float r1 = x - bf_f(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf_f(b));
}

// ---- tracked aligned memory with strict bounds checks ----
struct Mem {
    struct R {
        uint8_t *p;
        size_t n;
        std::unique_ptr<uint8_t[]> own;
    };
    std::vector<R> rs;
    uint8_t *alloc(size_t n, uint8_t fill = 0) {
        std::unique_ptr<uint8_t[]> o(new uint8_t[n + 128]);
        uint8_t *p = o.get() + (64 - reinterpret_cast<uintptr_t>(o.get()) % 64);
        std::memset(o.get(), fill, n + 128);
        rs.push_back(R{p, n, std::move(o)});
        return p;
    }
    void clear() { rs.clear(); }
    bool in(const void *a, size_t n) const {
        const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
        for (const R &r : rs) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(r.p);
            if (ua >= base && ua - base <= r.n && n <= r.n - (ua - base)) return true;
        }
        return false;
    }
};

Mem mem;
long oob_count = 0;
void need(const void *p, size_t n) {
    if (!mem.in(p, n)) ++oob_count;
}

// ---- deterministic 8x16 DPAS model ----
// C[8][16], B[128] (dword 16*d + n = bf16(2d, n) | bf16(2d+1, n) << 16), A[8][16] (bf16), D[8][16]
void dpas8(const float C[8][16], const uint32_t B[128], const uint16_t A[8][16], float D[8][16]) {
    for (int t = 0; t < 8; ++t)
        for (int n = 0; n < 16; ++n) {
            float acc = C[t][n];
            for (int d = 0; d < 8; ++d) {
                const uint32_t w = B[16 * d + n];
                const float p0 = r_mul(bf_f(A[t][2 * d]), bf_f(static_cast<uint16_t>(w & 0xffffu)));
                const float p1 = r_mul(bf_f(A[t][2 * d + 1]), bf_f(static_cast<uint16_t>(w >> 16)));
                acc = r_add(acc, r_add(p0, p1));
            }
            D[t][n] = acc;
        }
}

// ---- xd::split host port: P[3][mpad][cols] with part stride pp (tokens >= mst zeroed) ----
void host_xd_split(const float *x, int mst, int mpad, int cols, uint16_t *P, size_t pp) {
    for (int t = 0; t < mpad; ++t)
        for (int c = 0; c < cols; ++c) {
            const float v = t < mst ? x[static_cast<size_t>(t) * cols + c] : 0.0f;
            uint16_t p0, p1, p2;
            split3(v, p0, p1, p2);
            const size_t idx = static_cast<size_t>(t) * cols + c;
            P[idx] = p0;
            P[pp + idx] = p1;
            P[2 * pp + idx] = p2;
        }
}

// ---- independent reference: xd::dense<4, 4, 2, 2, 4, false, 8, false, true, false, true> on Q6E ----
void ref_xdense_q6e(const uint8_t *W_q6e, int rows, int cols, const uint16_t *P, size_t pp, int mpad, int mst, float *Y, int ldy) {
    const int ng = cols / 256;
    const int nch = (cols / 16) / q::D_KC;
    for (int r16 = 0; r16 < rows / 16; ++r16) {
        for (int t0 = 0; t0 < mpad; t0 += 8) {
            float tot[8][16] = {};
            float gs[8][16] = {};
            float c1[8][16] = {};
            const float cz[8][16] = {};
            for (int c = 0; c < nch; ++c) {
                for (int kk = 0; kk < q::D_KC; ++kk) {
                    const int k = c * q::D_KC + kk;
                    const int g = k / 16, s = k % 16;
                    const size_t u_tile = static_cast<size_t>(r16) * ng + g;
                    uint32_t B[128], sw[16];
                    q::step_q6e(W_q6e + u_tile * q::Q6E_TILE, s, B, sw);
                    uint16_t a0[8][16], a1[8][16], a2[8][16];
                    for (int r = 0; r < 8; ++r)
                        for (int e = 0; e < 16; ++e) {
                            const size_t idx = static_cast<size_t>(t0 + r) * cols + static_cast<size_t>(k) * 16 + e;
                            a0[r][e] = P[idx];
                            a1[r][e] = P[pp + idx];
                            a2[r][e] = P[2 * pp + idx];
                        }
                    dpas8(cz, B, a0, c1);
                    dpas8(c1, B, a1, c1);
                    dpas8(c1, B, a2, c1);
                    for (int r = 0; r < 8; ++r)
                        for (int n = 0; n < 16; ++n) gs[r][n] = r_fma(bf(sw[n]), c1[r][n], gs[r][n]);
                }
                if ((c + 1) % q::D_CPG == 0) {
                    for (int r = 0; r < 8; ++r)
                        for (int n = 0; n < 16; ++n) {
                            tot[r][n] = r_add(tot[r][n], gs[r][n]);
                            gs[r][n] = 0.0f;
                        }
                }
            }
            for (int r = 0; r < 8 && t0 + r < mst; ++r)
                for (int n = 0; n < 16; ++n) Y[static_cast<size_t>(t0 + r) * ldy + r16 * 16 + n] = tot[r][n];
        }
    }
}

// ---- faithful emulation of XDenseQ6C (with optional mutant id mu; 0 = exact kernel) ----
void emul_xdense_q6c(const q::DensePlan &plan, int mu = 0) {
    constexpr int SM = q::D_SM, SR = q::D_SR, NM = q::D_NM, NB = q::D_NB, KC = q::D_KC;
    constexpr int NSG = q::D_NSG, NU = q::D_NU, CPG = q::D_CPG;
    constexpr int TILE_W = q::D_TILE, BUF = q::D_BUF, SBUF = q::D_SBUF;

    const uint8_t *W = plan.w();
    const uint16_t *P = plan.p();
    float *Y = plan.y();
    const size_t nt = plan.nt();
    const size_t pp = plan.pp();
    const int cols = plan.cols();
    const int Mst = plan.mst();
    const int ldy = plan.ldy();
    const int ng = plan.ng();
    const int nch = (cols / 16) / KC;
    const uint8_t *d_base = W + nt * static_cast<size_t>(q::BODY);

    std::vector<uint32_t> bw(2 * BUF);
    std::vector<float> ss(2 * SBUF);
    std::vector<float> stg(NSG * 128);

    for (size_t gm = 0; gm < plan.wg_m(); ++gm) {
        for (size_t gr = 0; gr < plan.wg_r(); ++gr) {
            const int r16w = static_cast<int>(gr) * SR * NB;
            // Per-SG, per-lane persistent state matching XDenseQ6C
            uint32_t raw_n[NSG][16][NU][2] = {};
            uint32_t raw_c[NSG][16][NU] = {};
            int8_t raw_sc[NSG][16][NU] = {};
            uint16_t raw_dh[NSG][16][NU] = {};
            float df[NSG][16][NU] = {};
            float tot[NSG][NB][NM][8][16] = {};
            float gs[NSG][NB][NM][8][16] = {};
            const float cz[8][16] = {};

            auto fetch = [&](int c) {
                const int g = c / CPG;
                const int s0 = (c % CPG) * KC;
                const bool new_g = (mu == 8) ? (c == 0) : ((c % CPG) == 0);
                for (int sgi = 0; sgi < NSG; ++sgi) {
                    for (int i = 0; i < NU; ++i) {
                        const int u = sgi + i * NSG;
                        const int tile = u / KC;
                        const int kk = u % KC;
                        const int s = s0 + kk;
                        const size_t u_tile = static_cast<size_t>(r16w + tile) * static_cast<size_t>(ng) + static_cast<size_t>(g);
                        const uint8_t *bd = W + u_tile * static_cast<size_t>(mu == 6 ? q::TILE : q::BODY);
                        const uint8_t *nib_p = bd + q::NIB_OFF + 128 * s;
                        const uint8_t *cr_p = bd + q::CR_OFF + 64 * s;
                        const int sc_s = (mu == 9) ? (s ^ 1) : s;
                        const uint8_t *sc_p = bd + q::SC_OFF + 16 * sc_s;
                        if (mu == 0) {
                            need(nib_p, 128);
                            need(cr_p, 64);
                            need(sc_p, 16);
                        }
                        for (int ln = 0; ln < 16; ++ln) {
                            std::memcpy(&raw_n[sgi][ln][i][0], nib_p + 4 * ln, 4);
                            std::memcpy(&raw_n[sgi][ln][i][1], nib_p + 64 + 4 * ln, 4);
                            std::memcpy(&raw_c[sgi][ln][i], cr_p + 4 * ln, 4);
                            raw_sc[sgi][ln][i] = static_cast<int8_t>(sc_p[ln]);
                        }
                        if (new_g) {
                            const size_t ud = (mu == 7) ? ((u_tile + 1) % nt) : u_tile;
                            const uint8_t *dp = d_base + ud * static_cast<size_t>(q::DB);
                            if (mu == 0) need(dp, 32);
                            for (int ln = 0; ln < 16; ++ln) raw_dh[sgi][ln][i] = ld16(dp + 2 * ln);
                        }
                    }
                }
            };

            auto put = [&](int buf, int c) {
                const bool new_g = (mu == 8) ? (c == 0) : ((c % CPG) == 0);
                for (int sgi = 0; sgi < NSG; ++sgi) {
                    for (int i = 0; i < NU; ++i) {
                        const int u = sgi + i * NSG;
                        const int tile = u / KC;
                        const int kk = u % KC;
                        for (int ln = 0; ln < 16; ++ln) {
                            uint32_t n0 = raw_n[sgi][ln][i][0];
                            uint32_t n1 = raw_n[sgi][ln][i][1];
                            if (mu == 3) std::swap(n0, n1);
                            const uint32_t cr = raw_c[sgi][ln][i];
                            uint32_t d[4];
                            if (mu == 1 || mu == 2) {
                                for (int kq = 0; kq < 4; ++kq) {
                                    const uint32_t nib = kq < 2 ? n0 : n1;
                                    const uint32_t lo = (kq % 2 == 0) ? (nib & 0x0F0F0F0Fu) : ((nib >> (mu == 2 ? 3 : 4)) & 0x0F0F0F0Fu);
                                    const int sh = 4 - 2 * kq;
                                    const uint32_t cs = sh >= 0 ? (cr << sh) : (cr >> -sh);
                                    const uint32_t hi = cs & 0x30303030u;
                                    const uint32_t sg = cs & 0x20202020u;
                                    d[kq] = lo | hi | (sg * (mu == 1 ? 0u : 6u));
                                }
                            } else {
                                d[0] = q::codes4<0>(n0, cr);
                                d[1] = q::codes4<1>(n0, cr);
                                d[2] = q::codes4<2>(n1, cr);
                                d[3] = q::codes4<3>(n1, cr);
                            }
                            uint32_t *dst = bw.data() + buf * BUF + (tile * KC + kk) * TILE_W + ln;
                            for (int w = 0; w < 4; ++w)
                                for (int h = 0; h < 2; ++h) {
                                    const uint32_t v = d[w] >> (16 * h);
                                    const int8_t c0 = static_cast<int8_t>(v & 0xffu);
                                    const int8_t c1 = static_cast<int8_t>((v >> 8) & 0xffu);
                                    if (mu == 13)
                                        dst[(2 * w + h) * 16] = q::dense_bf_bits_host(c1) | (q::dense_bf_bits_host(c0) << 16);
                                    else
                                        dst[(2 * w + h) * 16] = q::dense_bf_bits_host(c0) | (q::dense_bf_bits_host(c1) << 16);
                                }
                            if (new_g) {
                                const uint32_t dh = raw_dh[sgi][ln][i];
                                if (mu == 4) {
                                    const uint32_t e = (dh >> 10) & 31u;
                                    df[sgi][ln][i] = (e == 0) ? bf((dh & 0x8000u) << 16) : bf(q::h2f_bits<q::HostLanes>(dh));
                                } else if (mu == 5) {
                                    const uint32_t sgn = (dh & 0x8000u) << 16, a = dh & 0x7fffu, e = a >> 10;
                                    df[sgi][ln][i] = (e > 0 && e < 31) ? bf(((a << 13) + (111u << 23)) | sgn) : bf(q::h2f_bits<q::HostLanes>(dh));
                                } else {
                                    df[sgi][ln][i] = bf(q::h2f_bits<q::HostLanes>(dh));
                                }
                            }
                            ss[buf * SBUF + u * 16 + ln] = r_mul(df[sgi][ln][i], static_cast<float>(raw_sc[sgi][ln][i]));
                        }
                    }
                }
            };

            fetch(0);
            put(0, 0);
            for (int c = 0; c < nch; ++c) {
                const int buf = c & 1;
                if (c + 1 < nch) fetch(c + 1);
                for (int sgi = 0; sgi < NSG; ++sgi) {
                    const int mi = sgi % SM, ri = sgi / SM;
                    const int t0 = (static_cast<int>(gm) * SM + mi) * NM * 8;
                    for (int kk = 0; kk < KC; ++kk) {
                        const int k = c * KC + kk;
                        const int b_kk = (mu == 11) ? (kk ^ 1) : kk;
                        uint32_t b_tile[NB][128];
                        for (int j = 0; j < NB; ++j)
                            std::memcpy(b_tile[j], bw.data() + buf * BUF + ((ri * NB + j) * KC + b_kk) * TILE_W, 128 * 4);
                        float c1[NB][NM][8][16];
                        for (int m = 0; m < NM; ++m) {
                            uint16_t a0[8][16], a1[8][16], a2[8][16];
                            for (int r = 0; r < 8; ++r) {
                                const size_t row_off = static_cast<size_t>(t0 + m * 8 + r) * cols + static_cast<size_t>(k) * 16;
                                if (mu == 0) {
                                    need(P + row_off, 32);
                                    need(P + pp + row_off, 32);
                                    need(P + 2 * pp + row_off, 32);
                                }
                                std::memcpy(a0[r], P + row_off, 32);
                                std::memcpy(a1[r], P + pp + row_off, 32);
                                std::memcpy(a2[r], P + 2 * pp + row_off, 32);
                            }
                            for (int j = 0; j < NB; ++j) {
                                dpas8(cz, b_tile[j], a0, c1[j][m]);
                                dpas8(c1[j][m], b_tile[j], a1, c1[j][m]);
                                dpas8(c1[j][m], b_tile[j], a2, c1[j][m]);
                            }
                        }
                        const int s_buf = (mu == 10) ? (buf ^ 1) : buf;
                        for (int j = 0; j < NB; ++j) {
                            const float *dj = ss.data() + s_buf * SBUF + ((ri * NB + j) * KC + kk) * 16;
                            for (int m = 0; m < NM; ++m)
                                for (int r = 0; r < 8; ++r)
                                    for (int ln = 0; ln < 16; ++ln)
                                        gs[sgi][j][m][r][ln] = r_fma(dj[ln], c1[j][m][r][ln], gs[sgi][j][m][r][ln]);
                        }
                    }
                    const bool do_fold = (mu == 12) ? (c + 1 == nch) : ((c + 1) % CPG == 0);
                    if (do_fold) {
                        for (int j = 0; j < NB; ++j)
                            for (int m = 0; m < NM; ++m)
                                for (int r = 0; r < 8; ++r)
                                    for (int ln = 0; ln < 16; ++ln) {
                                        tot[sgi][j][m][r][ln] = r_add(tot[sgi][j][m][r][ln], gs[sgi][j][m][r][ln]);
                                        gs[sgi][j][m][r][ln] = 0.0f;
                                    }
                    }
                }
                if (c + 1 < nch) put(buf ^ 1, c + 1);
            }

            // Output stores
            for (int sgi = 0; sgi < NSG; ++sgi) {
                const int mi = sgi % SM, ri = sgi / SM;
                const int t0 = (static_cast<int>(gm) * SM + mi) * NM * 8;
                for (int j = 0; j < NB; ++j) {
                    const int row = (r16w + ri * NB + j) * 16;
                    for (int m = 0; m < NM; ++m) {
                        const int tm = t0 + m * 8;
                        if (tm + 8 <= Mst || mu == 14) {
                            for (int r = 0; r < 8; ++r) {
                                if (tm + r >= plan.mpad()) continue;
                                float *dst = Y + static_cast<size_t>(tm + r) * ldy + row;
                                if (mu == 0) need(dst, 64);
                                std::memcpy(dst, tot[sgi][j][m][r], 64);
                            }
                        } else if (tm < Mst) {
                            float *sp = stg.data() + static_cast<size_t>(sgi) * 128;
                            for (int r = 0; r < 8; ++r) std::memcpy(sp + r * 16, tot[sgi][j][m][r], 64);
                            for (int r = 0; r < 8 && tm + r < Mst; ++r) {
                                float *dst = Y + static_cast<size_t>(tm + r) * ldy + row;
                                if (mu == 0) need(dst, 64);
                                std::memcpy(dst, sp + r * 16, 64);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- generators ----
std::vector<uint8_t> random_q6k(int rows, int cols, std::mt19937 &rng, bool subnormal_heavy) {
    const size_t rb = static_cast<size_t>(cols / 256) * 210;
    std::vector<uint8_t> raw(static_cast<size_t>(rows) * rb);
    for (auto &b : raw) b = static_cast<uint8_t>(rng());
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < cols / 256; ++g) {
            uint8_t *blk = raw.data() + static_cast<size_t>(r) * rb + 210 * g;
            uint16_t d = 0;
            if (subnormal_heavy && (rng() % 5 != 0)) {
                d = static_cast<uint16_t>((rng() & 1u ? 0x8000u : 0u) | (1u + (rng() % 1023u))); // fp16 subnormal
            } else {
                const uint32_t e = 1u + (rng() % 20u); // normal finite
                d = static_cast<uint16_t>((rng() & 1u ? 0x8000u : 0u) | (e << 10) | (rng() & 0x3ffu));
            }
            blk[208] = static_cast<uint8_t>(d);
            blk[209] = static_cast<uint8_t>(d >> 8);
        }
    return raw;
}

std::vector<float> make_x(int T, int cols, std::mt19937 &rng, bool witness) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(T) * cols);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < cols; ++c) {
            const size_t i = static_cast<size_t>(t) * cols + c;
            float v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
            if (i % 257 == 3) v = -0.0f;
            else if (i % 257 == 11) v = std::ldexp(1.0f, -140);
            if (witness) {
                switch (t % 6) {
                case 1: v = std::ldexp(1.0f + static_cast<float>(rng() % 1000) / 1000.0f, -(130 + c % 10)) * (rng() % 2 ? -1.0f : 1.0f); break;
                case 2: if (c % 7 == 0) v = std::ldexp((c / 7) % 2 ? -1.0f : 1.0f, 118); break;
                case 3: if (c == (37 * t) % cols) v = std::numeric_limits<float>::quiet_NaN(); break;
                case 4: if (c == (53 * t + 5) % cols) v = (t % 2 ? -1.0f : 1.0f) * std::numeric_limits<float>::infinity(); break;
                case 5: v = -0.0f; break;
                default: break;
                }
            }
            x[i] = v;
        }
    return x;
}

// Run both Q6E reference and Q6C emulated dense kernel with dual poisons & red zones
long compare_dense(const char *what, const uint8_t *q6e, const uint8_t *q6c, int rows, int cols,
                   const std::vector<float> &x, int mst, int mpad, int ldy, size_t pp, int mu = 0) {
    constexpr size_t GUARD = 64;
    const uint32_t poisons[2] = {0xA5A5A5A5u, 0x5A5A5A5Au};
    const q::Geo g = q::Geo::make(rows, cols);
    const size_t p_elems = 2 * pp + static_cast<size_t>(mpad) * cols;
    const size_t y_tot_elems = static_cast<size_t>(mpad) * ldy;
    const size_t y_need_elems = static_cast<size_t>(mst - 1) * ldy + rows;

    std::vector<uint16_t> hp(p_elems, 0x7E01u); // BF16 NaN poison in any gap between parts
    host_xd_split(x.data(), mst, mpad, cols, hp.data(), pp);

    std::vector<float> yref(y_tot_elems, 0.0f);
    ref_xdense_q6e(q6e, rows, cols, hp.data(), pp, mpad, mst, yref.data(), ldy);

    long bad = 0;
    const int n_passes = (mu == 0) ? 2 : 1;
    for (int pass = 0; pass < n_passes; ++pass) {
        mem.clear();
        uint8_t *mw = mem.alloc(g.bytes(), 0xCC);
        std::memcpy(mw, q6c, g.bytes());
        uint16_t *mp = reinterpret_cast<uint16_t *>(mem.alloc(p_elems * 2, 0xDD));
        std::memcpy(mp, hp.data(), p_elems * 2);
        // Allocate Y with red zones before and after; register exact y_need_bytes window in DenseSpec
        std::unique_ptr<uint8_t[]> yown(new uint8_t[(y_tot_elems + 2 * GUARD) * 4 + 128]);
        uint8_t *ybase = yown.get() + (64 - reinterpret_cast<uintptr_t>(yown.get()) % 64);
        float *yraw = reinterpret_cast<float *>(ybase);
        float *my = yraw + GUARD;
        const uint32_t poison = poisons[pass];
        for (size_t i = 0; i < y_tot_elems + 2 * GUARD; ++i) {
            const float pf = bf(poison);
            std::memcpy(yraw + i, &pf, 4);
        }
        // Register exact writable window [my, my + y_need_elems) for strict OOB check
        mem.rs.push_back(Mem::R{reinterpret_cast<uint8_t *>(my), y_need_elems * 4, nullptr});

        q::DenseSpec sp{};
        sp.w = mw;
        sp.w_bytes = g.bytes();
        sp.rows = rows;
        sp.cols = cols;
        sp.p = mp;
        sp.p_bytes = p_elems * 2;
        sp.pp = pp;
        sp.mpad = mpad;
        sp.mst = mst;
        sp.y = my;
        sp.y_bytes = y_need_elems * 4;
        sp.ldy = ldy;

        const q::DensePlan plan = q::DensePlan::make(sp);
        const long o0 = oob_count;
        emul_xdense_q6c(plan, mu);
        if (mu == 0) CHECK(oob_count == o0, "%s: %ld OOB accesses", what, oob_count - o0);

        for (size_t i = 0; i < y_tot_elems + 2 * GUARD; ++i) {
            uint32_t got = 0;
            std::memcpy(&got, yraw + i, 4);
            const bool in_y = i >= GUARD && i < GUARD + y_tot_elems;
            const size_t o = in_y ? (i - GUARD) : 0;
            const bool written = in_y && (o / ldy) < static_cast<size_t>(mst) && (o % ldy) < static_cast<size_t>(rows);
            if (written) {
                const uint32_t want = fb(yref[o]);
                if (got != want) ++bad;
                if (mu == 0) ++compared_words;
            } else {
                if (got != poison) ++bad;
            }
        }
        if (mu == 0 && pass == 0) dig(my, y_need_elems * 4);
    }
    if (mu == 0) CHECK(bad == 0, "%s: %ld differing/corrupted words (rows=%d cols=%d T=%d mpad=%d ldy=%d)", what, bad, rows, cols, mst, mpad, ldy);
    return bad;
}

} // namespace

int main(int argc, char **argv) {
    bool use_gguf = true;
    std::string path = "/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-gguf") == 0) use_gguf = false;
        else if (argv[i][0] == '-') {
            std::fprintf(stderr, "usage: test_q6c_dense [model.gguf] [--no-gguf]\n");
            return 2;
        } else {
            path = argv[i];
        }
    }
    bool full = false;
    if (const char *ef = std::getenv("Q6CD_FULL"); ef && *ef) {
        if (ef[0] < '0' || ef[0] > '9') {
            std::fprintf(stderr, "Q6CD_FULL: 0 or 1 required, got '%s'\n", ef);
            return 2;
        }
        errno = 0;
        char *end = nullptr;
        const long long v = std::strtoll(ef, &end, 10);
        if (errno == ERANGE || end == ef || *end != '\0' || (v != 0 && v != 1)) {
            std::fprintf(stderr, "Q6CD_FULL: 0 or 1 required, got '%s'\n", ef);
            return 2;
        }
        full = v != 0;
    }

    std::printf("test_q6c_dense (%s build): XDenseQ6C %dx%d super-tile (%d B/tile vs Q6E %d B/tile)\n",
                BUILD_MODE, q::D_MTILE, q::D_RTILE, q::TILE, q::Q6E_TILE);
    std::mt19937 rng(20261130u);

    try {
        // ---- 1. Geometry & dense_decode_lane (random + edge fp16 d x all 256 sc) ----
        {
            const int f0 = fails;
            CHECK(q::D_SM == 4 && q::D_SR == 4 && q::D_NM == 2 && q::D_NB == 2 && q::D_KC == 4, "geometry: tile dims");
            CHECK(q::D_MTILE == 64 && q::D_RTILE == 128 && q::D_CPG == 4 && q::D_NU == 2, "geometry: derived");
            const uint16_t edge_d[] = {
                0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
                0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01, 0xfdff
            };
            long lane_bad = 0;
            size_t lane_steps = 0;
            for (size_t ei = 0; ei < sizeof(edge_d) / sizeof(edge_d[0]); ++ei) {
                std::vector<uint8_t> raw = random_q6k(128, 256, rng, false);
                for (int r = 0; r < 128; ++r) {
                    uint8_t *blk = raw.data() + static_cast<size_t>(r) * 210;
                    for (int s = 0; s < 16; ++s) blk[192 + s] = static_cast<uint8_t>((r * 2 + s) & 0xff);
                    blk[208] = static_cast<uint8_t>(edge_d[ei]);
                    blk[209] = static_cast<uint8_t>(edge_d[ei] >> 8);
                }
                const Chain ch = incumbent_chain(raw.data(), 128, 256);
                const std::vector<uint8_t> c = pack_raw(raw.data(), 128, 256);
                const q::Geo g = q::Geo::make(128, 256);
                for (size_t u = 0; u < g.nt; ++u) {
                    for (int s = 0; s < 16; ++s) {
                        uint32_t b_ref[128], sw_ref[16];
                        q::step_q6e(ch.q6e.data() + u * q::Q6E_TILE, s, b_ref, sw_ref);
                        for (int ln = 0; ln < 16; ++ln) {
                            uint32_t b8[8];
                            float sc = 0.0f;
                            q::dense_decode_lane(c.data() + g.body(u), c.data() + g.dpos(u), s, ln, b8, sc);
                            for (int j = 0; j < 8; ++j) {
                                lane_bad += (b8[j] != b_ref[16 * j + ln]);
                                ++compared_words;
                            }
                            lane_bad += (fb(sc) != sw_ref[ln]);
                            ++compared_words;
                            ++lane_steps;
                        }
                    }
                }
            }
            CHECK(lane_bad == 0, "decode_lane: %ld mismatches across %zu edge (d, sc) lane-steps", lane_bad, lane_steps);
            std::printf("1. decode_lane: %zu lane-steps across %zu edge fp16 d classes (subnormals/+-0/+-Inf/NaNs) x 256 sc: %s\n",
                        lane_steps, sizeof(edge_d) / sizeof(edge_d[0]), fails == f0 ? "ok" : "FAIL");
        }

        // ---- 2. DensePlan::make positive + exhaustive negative rejections ----
        {
            const int f0 = fails;
            mem.clear();
            uint8_t *W = mem.alloc(1 << 22);
            uint8_t *Pp = mem.alloc(1 << 22);
            uint8_t *Yp = mem.alloc(1 << 22);

            auto make_good = [&]() {
                q::DenseSpec s{};
                s.rows = 256;
                s.cols = 512;
                s.mpad = 128;
                s.mst = 73;
                s.ldy = 256;
                s.pp = static_cast<size_t>(s.mpad) * s.cols;
                s.w = W;
                s.w_bytes = q::Geo::make(s.rows, s.cols).bytes();
                s.p = Pp;
                s.p_bytes = (2 * s.pp + static_cast<size_t>(s.mpad) * s.cols) * sizeof(uint16_t);
                s.y = reinterpret_cast<float *>(Yp);
                s.y_bytes = (static_cast<size_t>(s.mst - 1) * s.ldy + s.rows) * sizeof(float);
                return s;
            };

            // Positive cases
            try {
                const q::DenseSpec s = make_good();
                const q::DensePlan p = q::DensePlan::make(s);
                CHECK(p.nt() == 32 && p.wg_m() == 2 && p.wg_r() == 2 && p.ng() == 2, "plan: derived fields");
                CHECK(p.w_bytes() == 32u * q::TILE && p.p_bytes() == s.p_bytes && p.y_bytes() == s.y_bytes, "plan: exact byte counts");
                q::DenseSpec s2 = s;
                s2.ldy = 260;
                s2.pp = s.pp + 16;
                s2.p_bytes = (2 * s2.pp + static_cast<size_t>(s2.mpad) * s2.cols) * sizeof(uint16_t);
                s2.y_bytes = (static_cast<size_t>(s2.mst - 1) * s2.ldy + s2.rows) * sizeof(float);
                const q::DensePlan p2 = q::DensePlan::make(s2);
                CHECK(p2.ldy() == 260 && p2.pp() == s2.pp, "plan: padded ldy and pp accepted");
            } catch (const std::exception &e) {
                CHECK(false, "plan: valid DenseSpec refused (%s)", e.what());
            }

            struct Bad {
                const char *want;
                std::function<void(q::DenseSpec &)> f;
            };
            const std::vector<Bad> bads = {
                {"rows", [](q::DenseSpec &s) { s.rows = 0; }},
                {"rows", [](q::DenseSpec &s) { s.rows = -128; }},
                {"rows", [](q::DenseSpec &s) { s.rows = 144; s.ldy = 144; }},
                {"rows", [](q::DenseSpec &s) { s.rows = (1 << 30) + 128; s.ldy = s.rows; }},
                {"cols", [](q::DenseSpec &s) { s.cols = 0; }},
                {"cols", [](q::DenseSpec &s) { s.cols = -256; }},
                {"cols", [](q::DenseSpec &s) { s.cols = 384; }},
                {"mpad", [](q::DenseSpec &s) { s.mpad = 0; }},
                {"mpad", [](q::DenseSpec &s) { s.mpad = 96; }},
                {"mst", [](q::DenseSpec &s) { s.mst = 0; }},
                {"mst", [](q::DenseSpec &s) { s.mst = s.mpad + 1; }},
                {"ldy", [](q::DenseSpec &s) { s.ldy = s.rows - 4; }},
                {"ldy", [](q::DenseSpec &s) { s.ldy = s.rows + 2; }},
                {"part stride pp", [](q::DenseSpec &s) { s.pp -= 8; }},
                {"part stride pp", [](q::DenseSpec &s) { s.pp += 4; s.p_bytes += 64; }},
                {"null pointer", [](q::DenseSpec &s) { s.w = nullptr; }},
                {"null pointer", [](q::DenseSpec &s) { s.p = nullptr; }},
                {"null pointer", [](q::DenseSpec &s) { s.y = nullptr; }},
                {"weights alignment", [](q::DenseSpec &s) { s.w = static_cast<const uint8_t *>(s.w) + 32; }},
                {"inputs alignment", [](q::DenseSpec &s) { s.p = static_cast<const uint8_t *>(s.p) + 8; }},
                {"outputs alignment", [](q::DenseSpec &s) { s.y = s.y + 1; }},
                {"weights capacity", [](q::DenseSpec &s) { s.w_bytes -= 1; }},
                {"inputs capacity", [](q::DenseSpec &s) { s.p_bytes -= 2; }},
                {"inputs capacity", [](q::DenseSpec &s) { s.pp += 64; /* p_bytes too small for strided pp */ }},
                {"outputs capacity", [](q::DenseSpec &s) { s.y_bytes -= 4; }},
                {"inputs size overflow", [](q::DenseSpec &s) { s.pp = (SIZE_MAX / 2) & ~size_t(7); s.p_bytes = SIZE_MAX; }},
                {"address range overflow", [](q::DenseSpec &s) { s.w = reinterpret_cast<const void *>(UINTPTR_MAX - 63); s.w_bytes = SIZE_MAX; }},
                {"address range overflow", [](q::DenseSpec &s) { s.p = reinterpret_cast<const void *>(UINTPTR_MAX - 15); s.p_bytes = SIZE_MAX; }},
                {"address range overflow", [](q::DenseSpec &s) { s.y = reinterpret_cast<float *>(UINTPTR_MAX - 15); s.y_bytes = SIZE_MAX; }},
                {"output overlaps weights", [](q::DenseSpec &s) { s.y = reinterpret_cast<float *>(const_cast<void *>(s.w)); }},
                {"output overlaps weights", [](q::DenseSpec &s) { s.y = reinterpret_cast<float *>(const_cast<uint8_t *>(static_cast<const uint8_t *>(s.w)) + s.w_bytes - 16); }},
                {"output overlaps weights", [](q::DenseSpec &s) { s.y = reinterpret_cast<float *>(const_cast<void *>(s.p)) + 32; }},
            };

            int refused = 0, wrong_msg = 0;
            for (const Bad &b : bads) {
                q::DenseSpec s = make_good();
                b.f(s);
                try {
                    (void)q::DensePlan::make(s);
                    CHECK(false, "plan: accepted invalid spec (%s)", b.want);
                } catch (const std::invalid_argument &e) {
                    ++refused;
                    const std::string msg = e.what();
                    if (msg.find(b.want) == std::string::npos) {
                        ++wrong_msg;
                        std::printf("  plan: expected '%s', got '%s'\n", b.want, msg.c_str());
                    }
                }
            }
            CHECK(refused == static_cast<int>(bads.size()) && wrong_msg == 0,
                  "plan: %d/%zu refused, %d wrong reasons", refused, bads.size(), wrong_msg);
            std::printf("2. DensePlan::make: valid specs accepted, %d of %zu negative specs refused with exact reasons: %s\n",
                        refused, bads.size(), fails == f0 ? "ok" : "FAIL");
        }

        // ---- 3. Emulated XDenseQ6C vs xd::dense Q6E across T = 9, 16, 64, 300, 512 ----
        {
            const int f0 = fails;
            const uint64_t w0 = compared_words;
            int cases = 0;
            // Synthetic shapes: (128x256), (256x512), (128x768)
            struct Shape { int rows, cols; };
            const Shape shapes[] = {{128, 256}, {256, 512}, {128, 768}};
            const int ts[] = {9, 16, 64, 300, 512};
            for (const Shape &sh : shapes) {
                const std::vector<uint8_t> raw = random_q6k(sh.rows, sh.cols, rng, true);
                const Chain ch = incumbent_chain(raw.data(), sh.rows, sh.cols);
                const std::vector<uint8_t> c = pack_raw(raw.data(), sh.rows, sh.cols);
                for (int T : ts) {
                    if (sh.rows == 256 && T == 300) continue; // keep runtime brisk while covering T=9,16,64,512 on 256x512
                    const int mpad = (T + 63) / 64 * 64;
                    for (int wit = 0; wit < 2; ++wit) {
                        if (T >= 300 && wit == 1 && sh.cols != 512) continue;
                        const std::vector<float> x = make_x(T, sh.cols, rng, wit != 0);
                        const int ldy = (T == 9 || T == 512) ? sh.rows + 16 : sh.rows;
                        const size_t pp = static_cast<size_t>(mpad) * sh.cols + ((T == 16) ? 64u : 0u);
                        const std::string tag = "syn " + std::to_string(sh.rows) + "x" + std::to_string(sh.cols) +
                                                " T=" + std::to_string(T) + (wit ? " witness" : " random");
                        compare_dense(tag.c_str(), ch.q6e.data(), c.data(), sh.rows, sh.cols, x, T, mpad, ldy, pp);
                        ++cases;
                    }
                }
            }
            // Edge-d matrix (subnormals, +-0, +-Inf, max/min normals) through full emulated kernel at T=9 and T=64
            {
                std::vector<uint8_t> raw = random_q6k(128, 512, rng, false);
                const uint16_t ds[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x3c00};
                for (int r = 0; r < 128; ++r)
                    for (int g = 0; g < 2; ++g) {
                        uint8_t *blk = raw.data() + static_cast<size_t>(r) * 2 * 210 + 210 * g;
                        const uint16_t d = ds[(r + g * 5) % (sizeof(ds) / sizeof(ds[0]))];
                        blk[208] = static_cast<uint8_t>(d);
                        blk[209] = static_cast<uint8_t>(d >> 8);
                    }
                const Chain ch = incumbent_chain(raw.data(), 128, 512);
                const std::vector<uint8_t> c = pack_raw(raw.data(), 128, 512);
                for (int T : {9, 64}) {
                    const int mpad = 64;
                    const std::vector<float> x = make_x(T, 512, rng, true);
                    compare_dense(("edge-d T=" + std::to_string(T)).c_str(), ch.q6e.data(), c.data(), 128, 512, x, T, mpad, 128,
                                  static_cast<size_t>(mpad) * 512);
                    ++cases;
                }
            }
            std::printf("3. emulated XDenseQ6C vs xd::dense Q6E (synthetic + edge-d, T=9/16/64/300/512, dual poisons + red zones): %d cases, %llu words: %s\n",
                        cases, static_cast<unsigned long long>(compared_words - w0), fails == f0 ? "ok" : "FAIL");
        }

        // ---- 4. Mutants: 14 one-fault mutants of XDenseQ6C ----
        {
            const int f0 = fails;
            // Matrix with 2 super-blocks (cols=512) and subnormal + normal d so every fault triggers
            std::vector<uint8_t> raw = random_q6k(128, 512, rng, true);
            const Chain ch = incumbent_chain(raw.data(), 128, 512);
            const std::vector<uint8_t> c = pack_raw(raw.data(), 128, 512);
            const std::vector<float> x = make_x(19, 512, rng, false); // T=19 (< mpad=64) exercises tail store too!

            const char *const mname[15] = {
                "control (no fault, must be 0)",
                "codes4 drops sign extension",
                "codes4 odd-kq nibble shift 3",
                "n0 / n1 nibble dwords swapped",
                "h2f_bits flushes subnormal d to 0",
                "h2f_bits normal bias 111",
                "body stride 3360 instead of 3328",
                "d trailer off-by-one tile",
                "stale d across groups (no reload)",
                "scale reads step s^1",
                "ss SLM reads wrong double-buffer",
                "bs SLM reads step kk^1",
                "gs not folded per 256-input group",
                "d_q8_pairs swaps BF16 pair order",
                "tail store guard Mst omitted",
            };
            int caught = 0;
            for (int mu = 0; mu <= 14; ++mu) {
                const long diff = compare_dense(mname[mu], ch.q6e.data(), c.data(), 128, 512, x, 19, 64, 128, 64u * 512, mu);
                if (mu == 0) {
                    CHECK(diff == 0, "mutant control differed on %ld words", diff);
                } else {
                    CHECK(diff > 0, "mutant %d (%s) NOT caught!", mu, mname[mu]);
                    caught += (diff > 0);
                }
                std::printf("   mutant %2d %-36s %6ld words differ%s\n", mu, mname[mu], diff, mu == 0 ? " (must be 0)" : "");
            }
            CHECK(caught == 14, "mutants: caught %d of 14", caught);
            std::printf("4. mutants: %d of 14 one-fault XDenseQ6C variants caught, control at 0: %s\n", caught, fails == f0 ? "ok" : "FAIL");
        }

        // ---- 5. All 18 real GGUF Q6_K matrices ----
        if (!use_gguf) {
            std::printf("5. real GGUF matrices: skipped (--no-gguf)\n");
        } else {
            const int f0 = fails;
            const uint64_t w0 = compared_words;
            GGUF gf(path);
            const std::string a = "inkling2.";
            const int n_app = static_cast<int>(gf.i(a + "block_count"));
            const int cs = static_cast<int>(gf.i(a + "loop.core_start"));
            const int ce = static_cast<int>(gf.i(a + "loop.core_end"));
            const int passes = static_cast<int>(gf.i(a + "num_loops"));
            auto phys = [&](int il) {
                const int ll = ce - cs;
                if (il < cs) return il;
                if (il < cs + passes * ll) return cs + (il - cs) % ll;
                return il - (passes - 1) * ll;
            };
            const char *const names[6] = {"attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_rel"};
            std::map<std::string, const Tensor *> q6;
            for (const Tensor &t : gf.tensors) {
                if (t.type != G_Q6_K || t.name.compare(0, 4, "blk.") != 0) continue;
                for (const char *nm : names)
                    if (t.name.size() > 7 && t.name.find(std::string(".") + nm + ".weight") != std::string::npos &&
                        t.ne[0] % 256 == 0 && t.ne[0] <= 3072 && t.rows() % 128 == 0)
                        q6[t.name] = &t;
            }
            size_t apps = 0, pass_e = 0, pass_c = 0;
            for (int il = 0; il < n_app; ++il)
                for (const char *nm : names) {
                    const auto it = q6.find("blk." + std::to_string(phys(il)) + "." + nm + ".weight");
                    if (it == q6.end()) continue;
                    const q::Geo g = q::Geo::make(static_cast<int>(it->second->rows()), static_cast<int>(it->second->ne[0]));
                    ++apps;
                    pass_e += g.bytes(q::V_Q6E);
                    pass_c += g.bytes(q::V_Q6C);
                }
            CHECK(q6.size() == 18 && apps == 22 && pass_e == 101376000u && pass_c == 66528000u,
                  "model: %zu Q6_K matrices, %zu uses/pass, %zu -> %zu B/pass", q6.size(), apps, pass_e, pass_c);

            size_t tot_tiles = 0, tot_vram_e = 0, tot_vram_c = 0;
            int idx_m = 0;
            for (const auto &kv : q6) {
                const Tensor &t = *kv.second;
                const int rows = static_cast<int>(t.rows()), cols = static_cast<int>(t.ne[0]);
                const size_t rb = static_cast<size_t>(cols / 256) * 210;
                std::vector<uint8_t> raw(t.bytes);
                if (pread(gf.fd, raw.data(), raw.size(), static_cast<off_t>(gf.data_off + t.off)) != static_cast<ssize_t>(raw.size()))
                    throw std::runtime_error("read " + t.name);

                const Chain ch = incumbent_chain(raw.data(), rows, cols);
                const std::vector<uint8_t> c = pack_raw(raw.data(), rows, cols);
                const q::Geo g = q::Geo::make(rows, cols);

                // Planar-source Q6C must equal raw-source Q6C byte-for-byte
                std::vector<uint8_t> cp(g.bytes(), 0x22);
                q::pack_matrix(ch.planar.data(), ch.prb, q::SRC_PLANAR, rows, cols, cp.data(), cp.size());
                CHECK(cp == c, "model %s: planar Q6C != raw Q6C", t.name.c_str());

                // 100% tile-level dense_decode_lane verification against Q6E
                long tdiff = 0;
                for (size_t u = 0; u < g.nt; ++u)
                    for (int s = 0; s < 16; ++s) {
                        uint32_t b_ref[128], sw_ref[16];
                        q::step_q6e(ch.q6e.data() + u * q::Q6E_TILE, s, b_ref, sw_ref);
                        for (int ln = 0; ln < 16; ++ln) {
                            uint32_t b8[8];
                            float sc = 0.0f;
                            q::dense_decode_lane(c.data() + g.body(u), c.data() + g.dpos(u), s, ln, b8, sc);
                            for (int j = 0; j < 8; ++j) tdiff += (b8[j] != b_ref[16 * j + ln]);
                            tdiff += (fb(sc) != sw_ref[ln]);
                            compared_words += 9;
                        }
                    }
                CHECK(tdiff == 0, "model %s: %ld tile decode diffs", t.name.c_str(), tdiff);

                // Emulated XDenseQ6C vs xd::dense Q6E on 128-row WG slice(s) of this real matrix
                const int nwg = rows / 128;
                std::vector<int> wgs;
                if (full) {
                    for (int w = 0; w < nwg; ++w) wgs.push_back(w);
                } else {
                    wgs.push_back(0);
                    if (nwg > 1) wgs.push_back(nwg - 1);
                }
                for (int w : wgs) {
                    const uint8_t *sraw = raw.data() + static_cast<size_t>(w) * 128 * rb;
                    const Chain sch = incumbent_chain(sraw, 128, cols);
                    const std::vector<uint8_t> sc = pack_raw(sraw, 128, cols);
                    const std::vector<int> t_list = (full || (w == 0 && (idx_m == 0 || idx_m == 17)))
                                                        ? std::vector<int>{9, 16, 64, 512}
                                                        : std::vector<int>{9, 64};
                    for (int T : t_list) {
                        const int mpad = (T + 63) / 64 * 64;
                        const std::vector<float> x = make_x(T, cols, rng, (T == 9));
                        compare_dense((t.name + " wg=" + std::to_string(w) + " T=" + std::to_string(T)).c_str(),
                                      sch.q6e.data(), sc.data(), 128, cols, x, T, mpad, 128, static_cast<size_t>(mpad) * cols);
                    }
                }
                tot_tiles += g.nt;
                tot_vram_e += ch.q6e.size();
                tot_vram_c += c.size();
                ++idx_m;
            }
            CHECK(tot_tiles == 18936 && tot_vram_e == 96952320u && tot_vram_c == 63624960u, "model: VRAM/tile totals");
            std::printf("5. real GGUF matrices: %zu matrices (%zu uses/pass, %zu -> %zu B/pass, %zu B saved), %zu tiles 100%% decoded, "
                        "emulated XDenseQ6C vs xd::dense Q6E (%s): %llu words: %s\n",
                        q6.size(), apps, pass_e, pass_c, pass_e - pass_c, tot_tiles,
                        full ? "all 128-row WGs x T=9/16/64/512" : "first+last 128-row WGs x T=9/64 + T=16/512 on bookend matrices",
                        static_cast<unsigned long long>(compared_words - w0), fails == f0 ? "ok" : "FAIL");
        }
    } catch (const std::exception &e) {
        std::printf("FAIL: uncaught exception: %s\n", e.what());
        ++fails;
    }

    std::printf("%s: %d failures, %llu compared words, digest %016llx (%s build)\n",
                fails ? "FAIL" : use_gguf ? "PASS" : "NO VERDICT",
                fails, static_cast<unsigned long long>(compared_words),
                static_cast<unsigned long long>(digest), BUILD_MODE);
    return fails ? 1 : use_gguf ? 0 : 5;
}
