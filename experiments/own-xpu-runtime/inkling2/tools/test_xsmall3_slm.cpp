// test_xsmall3_slm.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for src/xmx_nvfp4_slm.hpp (no SYCL).
// Compile & run in BOTH FMA and -DINK_NO_FMA modes:
//   g++ -std=c++20 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -DINK_NVSP_HOST_ONLY
//       tools/test_xsmall3_slm.cpp -o /tmp/test_xsmall3_slm && /tmp/test_xsmall3_slm
//   g++ -std=c++20 -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -DINK_NVSP_HOST_ONLY
//       -DINK_NO_FMA tools/test_xsmall3_slm.cpp -o /tmp/test_xsmall3_slm_nf && /tmp/test_xsmall3_slm_nf

#include "../src/xmx_nvfp4_slm.hpp"

// Verify zero macro leakage from xmx_nvfp4_slm.hpp
#if defined(INK_NVSP_SLM_UNROLL) || defined(INK_NVSP_UNROLL) || defined(INK_NVSP_NOUNROLL)
#error "Macro leaked from xmx_nvfp4_slm.hpp"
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

using namespace ink;
using nvsp::Arm;
using nvsp::Cert;
using nvsp::CertView;
using nvsp::Geo;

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

// 64-byte aligned vector backed by over-allocated storage (ASan-safe, no custom new)
template <class T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T *ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n, size_t align = 64) {
        count = n;
        raw.assign(n * sizeof(T) + align + 64u, 0u);
        uintptr_t base = reinterpret_cast<uintptr_t>(raw.data());
        uintptr_t aligned = (base + align - 1u) & ~(align - 1u);
        ptr = reinterpret_cast<T *>(aligned);
    }
    T *data() { return ptr; }
    const T *data() const { return ptr; }
    size_t size() const { return count; }
    T &operator[](size_t i) { return ptr[i]; }
    const T &operator[](size_t i) const { return ptr[i]; }
};

// Build a synthetic NVFP4 tile-layout tensor and pack it in-place on host via nvsp::pack_tensor_host.
struct PackedFixture {
    Geo geo{};
    AlignedBuf<uint8_t> tile;
    AlignedBuf<uint8_t> packed;
    Cert cert_pack{};
    Cert cert_raw8{};
    Cert cert_inc{};
};

PackedFixture make_fixture(int rows, int cols, int ne, uint64_t seed) {
    PackedFixture f;
    const size_t estride = (size_t)(rows / 16) * (size_t)(cols / 16) * (size_t)nvsp::TB;
    const char *err = Geo::make(rows, cols, ne, estride, f.geo);
    check(err == nullptr, "Geo::make fixture");
    f.tile.alloc(f.geo.tensor_bytes, 64);
    f.packed.alloc(f.geo.tensor_bytes, 64);
    std::mt19937_64 rng(seed);
    // Populate realistic NVFP4 codes & clustered scales so SEP_PACK exercises all widths {0, 4, 5, 6, 8}
    const int nblk = rows / 16, steps = cols / 16;
    for (int e = 0; e < ne; ++e) {
        uint8_t *te = f.tile.data() + (size_t)e * f.geo.estride;
        for (int b = 0; b < nblk; ++b) {
            uint8_t *tb = te + (size_t)b * (size_t)steps * (size_t)nvsp::TB;
            for (int g = 0; g < f.geo.ngroups; ++g) {
                const uint32_t base_sc = 52u + (uint32_t)((e * 7 + b * 3 + g * 5) % 24);
                // Exercise all width classes {0, 4, 5, 6, 8} while staying comfortably within Geo::pay_cap
                const uint32_t spread = (b == 0 && g == 0) ? 100u
                                      : (g % 5 == 0) ? 0u
                                      : (g % 5 == 1) ? 8u
                                      : (g % 5 == 2) ? 14u
                                      : (g % 5 == 3) ? 24u
                                                     : 44u;
                const int k0 = g * nvsp::SEG, ns = nvsp::imin(nvsp::SEG, steps - k0);
                for (int kk = 0; kk < ns; ++kk) {
                    const int k = k0 + kk;
                    const int s = k & 3;
                    uint8_t *pb = tb + (size_t)(k - s) * (size_t)nvsp::TB;
                    for (int r = 0; r < 16; ++r) {
                        const uint64_t cw = rng();
                        std::memcpy(pb + (size_t)128u * (size_t)s + (size_t)r * 8u, &cw, 8);
                        const uint32_t sc = std::min<uint32_t>(254u, base_sc + (spread ? (uint32_t)(rng() % (spread + 1u)) : 0u));
                        pb[512u + (size_t)r * 4u + (size_t)s] = (uint8_t)sc;
                    }
                }
            }
        }
    }
    f.cert_pack = nvsp::pack_tensor_host(f.geo, Arm::SEP_PACK, f.tile.data(), f.packed.data(), f.packed.data());
    check(f.cert_pack.ok && f.cert_pack.mismatches == 0 && f.cert_pack.bad == 0, "pack_tensor_host SEP_PACK");
    AlignedBuf<uint8_t> tmp;
    tmp.alloc(f.geo.tensor_bytes, 64);
    f.cert_raw8 = nvsp::pack_tensor_host(f.geo, Arm::SEP_RAW8, f.tile.data(), tmp.data(), tmp.data());
    f.cert_inc = nvsp::cert_incumbent(f.geo, f.tile.data());
    return f;
}

// ---- 16-lane Host Emulation of s3_pack + XSmall3S (incumbent) + XSmall3SLM --------------------------------------

template <int M>
struct HostA {
    std::array<std::array<uint16_t, 16>, M> v{};
};

template <int M>
struct HostC {
    std::array<std::array<float, 16>, M> v{};
};

// Exact BF16xBF16->FP32 DPAS (8xM, K=16) over 16 lanes (matching nvd::DecPP<nvd::HostOps> word layout).
template <int M>
HostC<M> host_dpas(const HostA<M> &a, const std::array<std::array<uint32_t, 8>, 16> &b, const HostC<M> &acc) {
    HostC<M> out = acc;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < 16; ++n) {
            float s = acc.v[m][n];
            for (int k = 0; k < 16; ++k) {
                const uint16_t aw = a.v[m][k];
                const uint32_t bw = b[n][k >> 1];
                const uint16_t bhw = (uint16_t)((k & 1) ? (bw >> 16) : (bw & 0xFFFFu));
                const float fa = nvsp::slm_bf_f_host(aw);
                const float fb = nvsp::slm_bf_f_host(bhw);
                s = s + fa * fb;
            }
            out.v[m][n] = s;
        }
    }
    return out;
}

// Emulate one 16-lane sub-group running s3_pack<M> on SEP_PACK weights; returns (branch0, branch1) M x 16 float tiles.
template <int M>
void emu_s3_pack_sg(const uint8_t *We, const Geo &geo, int blk0, int blk1, int seg,
                    const uint16_t *pa, size_t pp, int cols,
                    HostC<M> &out0, HostC<M> &out1) {
    const int k0 = seg * nvsp::SEG;
    const int ns = nvsp::slm_seg_ns(geo.steps, seg);
    const uint8_t *c0 = We + (size_t)blk0 * (size_t)geo.steps * (size_t)nvsp::CSB;
    const uint8_t *c1 = We + (size_t)blk1 * (size_t)geo.steps * (size_t)nvsp::CSB;
    const uint32_t d0 = nvsp::ldg<uint32_t>(We + geo.desc_off + ((size_t)blk0 * (size_t)geo.ngroups + (size_t)seg) * 4u);
    const uint32_t d1 = nvsp::ldg<uint32_t>(We + geo.desc_off + ((size_t)blk1 * (size_t)geo.ngroups + (size_t)seg) * 4u);

    std::array<nvsp::Words4, 16> x0{}, x1{};
    for (int ln = 0; ln < 16; ++ln) {
        x0[ln] = nvsp::expand_row(nvsp::load_row(We + geo.pay_off, geo.pay_cap, d0, ns, ln), d0, ns);
        x1[ln] = nvsp::expand_row(nvsp::load_row(We + geo.pay_off, geo.pay_cap, d1, ns, ln), d1, ns);
    }

    HostC<M> c1a{}, c23a{}, c1b{}, c23b{};
    for (int b = 0; b < ns; b += nvsp::TP) {
        std::array<uint32_t, 16> q0{}, q1{};
        for (int ln = 0; ln < 16; ++ln) {
            q0[ln] = x0[ln].w[0];
            q1[ln] = x1[ln].w[0];
        }
        for (int i = 0; i < nvsp::TP; ++i) {
            const int kk = b + i;
            std::array<std::array<uint32_t, 8>, 16> bw0{}, bw1{};
            for (int ln = 0; ln < 16; ++ln) {
                const uint64_t cw0 = nvsp::code_fetch1(c0, k0 + kk, ln);
                const uint64_t cw1 = nvsp::code_fetch1(c1, k0 + kk, ln);
                uint32_t w0[8], w1[8];
                nvd::DecPP<nvd::HostOps>::words(cw0, q0[ln] & 0xFFu, w0);
                nvd::DecPP<nvd::HostOps>::words(cw1, q1[ln] & 0xFFu, w1);
                for (int j = 0; j < 8; ++j) {
                    bw0[ln][j] = w0[j];
                    bw1[ln][j] = w1[j];
                }
                q0[ln] >>= 8;
                q1[ln] >>= 8;
            }
            HostA<M> a0{}, a1{}, a2{};
            for (int r = 0; r < M; ++r) {
                for (int k = 0; k < 16; ++k) {
                    a0.v[r][k] = pa[s3p::a_off(0, pp, r, cols, kk) + (size_t)k];
                    a1.v[r][k] = pa[s3p::a_off(1, pp, r, cols, kk) + (size_t)k];
                    a2.v[r][k] = pa[s3p::a_off(2, pp, r, cols, kk) + (size_t)k];
                }
            }
            c1a = host_dpas<M>(a0, bw0, c1a);
            c23a = host_dpas<M>(a1, bw0, c23a);
            c23a = host_dpas<M>(a2, bw0, c23a);
            c1b = host_dpas<M>(a0, bw1, c1b);
            c23b = host_dpas<M>(a1, bw1, c23b);
            c23b = host_dpas<M>(a2, bw1, c23b);
        }
        for (int ln = 0; ln < 16; ++ln) {
            x0[ln].w[0] = x0[ln].w[1]; x0[ln].w[1] = x0[ln].w[2]; x0[ln].w[2] = x0[ln].w[3];
            x1[ln].w[0] = x1[ln].w[1]; x1[ln].w[1] = x1[ln].w[2]; x1[ln].w[2] = x1[ln].w[3];
        }
    }
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < 16; ++n) {
            out0.v[m][n] = c1a.v[m][n] + c23a.v[m][n];
            out1.v[m][n] = c1b.v[m][n] + c23b.v[m][n];
        }
}

// Host emulation of incumbent XSmall3S<MODE=0> -> S -> mfo fold -> Hp
void emu_incumbent_gu(const Cert &cert, int cols, int nff, int ntiles,
                      const int32_t *tile_exp, const int32_t *tile_s0, const int32_t *tile_n,
                      const uint16_t *P, size_t pp, const float *escale, float beta, float lb,
                      uint16_t *Hp, size_t hpp) {
    const int nseg = nvsp::SLM_GU_NSEG, ncol = 2 * nff, nrb = nff / 16;
    std::vector<float> S((size_t)ntiles * (size_t)nseg * (size_t)nvsp::SLM_MMAX * (size_t)ncol, 0.0f);
    for (int t = 0; t < ntiles; ++t) {
        const int cnt = tile_n[t], s0 = tile_s0[t];
        const uint8_t *We = cert.W + (size_t)tile_exp[t] * cert.geo.estride;
        for (int rbk = 0; rbk < nrb; ++rbk) {
            const int blk0 = s3p::blkof<0>(nff, rbk, 0), blk1 = s3p::blkof<0>(nff, rbk, 1);
            for (int seg = 0; seg < nseg; ++seg) {
                const uint16_t *pa = P + (size_t)s0 * (size_t)cols + (size_t)seg * (size_t)nvsp::SEG * 16u;
                float *sb = S.data() + s3p::s_base(t, nseg, seg, nvsp::SLM_MMAX, ncol);
                float *so = sb + s3p::colof<0>(nff, rbk, 0), *so1 = sb + s3p::colof<0>(nff, rbk, 1);
                auto run = [&]<int M>() {
                    HostC<M> o0{}, o1{};
                    emu_s3_pack_sg<M>(We, cert.geo, blk0, blk1, seg, pa, pp, cols, o0, o1);
                    for (int m = 0; m < M; ++m)
                        for (int n = 0; n < 16; ++n) {
                            so[(size_t)m * (size_t)ncol + (size_t)n] = o0.v[m][n];
                            so1[(size_t)m * (size_t)ncol + (size_t)n] = o1.v[m][n];
                        }
                };
                if (cnt <= 1) run.template operator()<1>();
                else if (cnt <= 2) run.template operator()<2>();
                else if (cnt <= 4) run.template operator()<4>();
                else run.template operator()<8>();
            }
        }
    }
    // Incumbent mfo fold: ascending s = 0..8 from +0.0f
    for (int t = 0; t < ntiles; ++t) {
        const int cnt = tile_n[t], s0 = tile_s0[t];
        const bool sc = escale != nullptr;
        const float es = sc ? escale[tile_exp[t]] : 1.0f;
        for (int r = 0; r < cnt; ++r) {
            for (int c = 0; c < nff; ++c) {
                float tg = 0.0f, tu = 0.0f;
                for (int s = 0; s < nseg; ++s) {
                    const size_t base = ((size_t)(t * nseg + s) * (size_t)nvsp::SLM_MMAX + (size_t)r) * (size_t)ncol;
                    tg = tg + S[base + (size_t)c];
                    tu = tu + S[base + (size_t)nff + (size_t)c];
                }
                uint16_t a, b, d;
                nvsp::slm_split3_host(nvsp::slm_act_host(tg, tu, es, sc, beta, lb), a, b, d);
                const size_t off = (size_t)(s0 + r) * (size_t)nff + (size_t)c;
                Hp[off] = a;
                Hp[hpp + off] = b;
                Hp[2u * hpp + off] = d;
            }
        }
    }
}

// Shared fold helpers exercised by BOTH emu_slm_gu/dn AND test_signed_zero_fold()
template <int NSEG>
float host_slm_gu_fold_cell(const std::vector<float> &slm, int r, int ln, int mut) {
    float seg_vals[NSEG];
    for (int s = 0; s < NSEG; ++s) seg_vals[s] = slm[nvsp::slm_gu_index(s, r, ln)];
    if (mut == 1) {
        float acc = 0.0f;
        for (int s = NSEG - 1; s >= 0; --s) acc = acc + seg_vals[s];
        return acc;
    }
    if (mut == 2) {
        float acc = seg_vals[0];
        for (int s = 1; s < NSEG; ++s) acc = acc + seg_vals[s];
        return acc;
    }
    return nvsp::slm_fold_asc<NSEG>(seg_vals);
}

template <int NSEG>
float host_slm_fold_cell(const std::vector<float> &slm, int r, int branch, int ln, int mut) {
    float seg_vals[NSEG];
    for (int s = 0; s < NSEG; ++s) seg_vals[s] = slm[nvsp::slm_index(s, r, branch, ln)];
    if (mut == 1) {
        float acc = 0.0f;
        for (int s = NSEG - 1; s >= 0; --s) acc = acc + seg_vals[s];
        return acc;
    }
    if (mut == 2) {
        float acc = seg_vals[0];
        for (int s = 1; s < NSEG; ++s) acc = acc + seg_vals[s];
        return acc;
    }
    return nvsp::slm_fold_asc<NSEG>(seg_vals);
}

// Host emulation of Win #51A branch-split 4,608 B SLM XSmall3SlmGu (with optional deliberate mutant code)
// mut: 0 = exact, 1 = reverse fold order 8..0, 2 = init from slm[0] (breaks -0.0f), 3 = swap blk0/blk1, 4 = s0 + 1
void emu_slm_gu(const nvsp::Small3SlmGuPlan &plan, int ntiles_dev, int mut = 0) {
    const auto &a = plan.args();
    const Geo &geo = plan.geo();
    const int nrb = a.nff / 16;
    const int nseg = nvsp::SLM_GU_NSEG;
    for (int t = 0; t < a.tiles; ++t) {
        if (ntiles_dev <= 0 || t >= ntiles_dev) continue;
        const int cnt = a.g.tile_n[t];
        if (cnt <= 0 || cnt > nvsp::SLM_TILE_MAX) continue;
        const int last_sub = (cnt > nvsp::SLM_MMAX) ? nvsp::SLM_MMAX : 0;
        const int p_need = a.one ? s3p::width_of(nvsp::SLM_MMAX, nvsp::imin(nvsp::SLM_MMAX, cnt))
                                 : (last_sub + s3p::width_of(nvsp::SLM_MMAX, cnt - last_sub));
        const int hp_s0 = a.g.tile_s0[t];
        const int s0 = a.one ? 0 : hp_s0;
        if (s0 < 0 || s0 > a.p_rows - p_need) continue;
        if (hp_s0 < 0 || hp_s0 > a.hp_rows - cnt) continue;
        const int raw_e = a.g.tile_exp[t];
        if (a.escale != nullptr && (raw_e < 0 || raw_e >= geo.ne)) continue; // matches mfo::ROW_C2 skip
        const int e = std::clamp(raw_e, 0, geo.ne - 1);
        const uint8_t *We = a.cert.W() + (size_t)e * geo.estride;

        for (int rbk = 0; rbk < nrb; ++rbk) {
            const int blk0 = s3p::blkof<0>(a.nff, rbk, mut == 3 ? 1 : 0);
            const int blk1 = s3p::blkof<0>(a.nff, rbk, mut == 3 ? 0 : 1);
            for (int sub = 0; sub < cnt; sub += nvsp::SLM_MMAX) {
                const int scnt = nvsp::imin(nvsp::SLM_MMAX, cnt - sub);
                const int sub_s0 = a.one ? 0 : (s0 + sub);
                // Exact 4,608 B (1,152 floats) branch-split SLM mirror: gate written -> folded -> up written -> folded
                std::vector<float> slm(nvsp::SLM_GU_FLOATS, u2f(0x7fc01234u)); // poison NaN to prove padded SLM never read
                std::array<std::array<std::array<float, 16>, nvsp::SLM_MMAX>, nvsp::SLM_GU_NSEG> up_reg{};
                for (int seg = 0; seg < nseg; ++seg) {
                    const uint16_t *pa = a.P + (size_t)sub_s0 * (size_t)a.cols + (size_t)seg * (size_t)nvsp::SEG * 16u;
                    auto run = [&]<int M>() {
                        HostC<M> o0{}, o1{};
                        emu_s3_pack_sg<M>(We, geo, blk0, blk1, seg, pa, a.pp, a.cols, o0, o1);
                        for (int m = 0; m < M; ++m)
                            if (m < scnt)
                                for (int ln = 0; ln < 16; ++ln) {
                                    slm[nvsp::slm_gu_index(seg, m, ln)] = o0.v[m][ln];
                                    up_reg[(size_t)seg][(size_t)m][(size_t)ln] = o1.v[m][ln];
                                }
                    };
                    if (scnt <= 1) run.template operator()<1>();
                    else if (scnt <= 2) run.template operator()<2>();
                    else if (scnt <= 4) run.template operator()<4>();
                    else run.template operator()<8>();
                }
                // Barrier #1 -> fold gate into tg[r][ln]
                std::array<std::array<float, 16>, nvsp::SLM_MMAX> tg_arr{};
                for (int r = 0; r < scnt; ++r)
                    for (int ln = 0; ln < 16; ++ln)
                        tg_arr[(size_t)r][(size_t)ln] = host_slm_gu_fold_cell<nvsp::SLM_GU_NSEG>(slm, r, ln, mut);
                // Barrier #2 -> reuse same 4,608 B SLM for up_reg (re-poison padded slots to prove no stale gate read)
                std::fill(slm.begin(), slm.end(), u2f(0x7fc04321u));
                for (int seg = 0; seg < nseg; ++seg)
                    for (int m = 0; m < scnt; ++m)
                        for (int ln = 0; ln < 16; ++ln)
                            slm[nvsp::slm_gu_index(seg, m, ln)] = up_reg[(size_t)seg][(size_t)m][(size_t)ln];
                // Barrier #3 -> fold up into tu, compute act(tg, tu) -> split3_store
                const bool sc = a.escale != nullptr;
                const float es = sc ? a.escale[e] : 1.0f;
                for (int r = 0; r < scnt; ++r) {
                    for (int ln = 0; ln < 16; ++ln) {
                        const float tg = tg_arr[(size_t)r][(size_t)ln];
                        const float tu = host_slm_gu_fold_cell<nvsp::SLM_GU_NSEG>(slm, r, ln, mut);
                        uint16_t p0, p1, p2;
                        nvsp::slm_split3_host(nvsp::slm_act_host(tg, tu, es, sc, a.beta, a.lb), p0, p1, p2);
                        const int dst_row = hp_s0 + sub + r + (mut == 4 ? 1 : 0);
                        if (dst_row < a.hp_rows) {
                            const size_t off = (size_t)dst_row * (size_t)a.nff + (size_t)rbk * 16u + (size_t)ln;
                            a.Hp[off] = p0;
                            a.Hp[a.hpp + off] = p1;
                            a.Hp[2u * a.hpp + off] = p2;
                        }
                    }
                }
            }
        }
    }
}

// Host emulation of incumbent XSmall3S<MODE=1> -> S, returning flat Y[orig_slot][E] folded identically to combine_seg.
void emu_incumbent_dn(const Cert &cert, int cols, int E, int ntiles,
                      const int32_t *tile_exp, const int32_t *tile_s0, const int32_t *tile_n,
                      const int32_t *slots, const uint16_t *P, size_t pp, float *Y, int ldy) {
    const int nseg = nvsp::SLM_DN_NSEG, nrb = E / 32;
    std::vector<float> S((size_t)ntiles * (size_t)nseg * (size_t)nvsp::SLM_MMAX * (size_t)E, 0.0f);
    for (int t = 0; t < ntiles; ++t) {
        const int cnt = tile_n[t], s0 = tile_s0[t];
        const uint8_t *We = cert.W + (size_t)tile_exp[t] * cert.geo.estride;
        for (int rbk = 0; rbk < nrb; ++rbk) {
            const int blk0 = s3p::blkof<1>(cols, rbk, 0), blk1 = s3p::blkof<1>(cols, rbk, 1);
            for (int seg = 0; seg < nseg; ++seg) {
                const uint16_t *pa = P + (size_t)s0 * (size_t)cols + (size_t)seg * (size_t)nvsp::SEG * 16u;
                float *sb = S.data() + s3p::s_base(t, nseg, seg, nvsp::SLM_MMAX, E);
                float *so = sb + s3p::colof<1>(cols, rbk, 0), *so1 = sb + s3p::colof<1>(cols, rbk, 1);
                auto run = [&]<int M>() {
                    HostC<M> o0{}, o1{};
                    emu_s3_pack_sg<M>(We, cert.geo, blk0, blk1, seg, pa, pp, cols, o0, o1);
                    for (int m = 0; m < M; ++m)
                        for (int n = 0; n < 16; ++n) {
                            so[(size_t)m * (size_t)E + (size_t)n] = o0.v[m][n];
                            so1[(size_t)m * (size_t)E + (size_t)n] = o1.v[m][n];
                        }
                };
                if (cnt <= 1) run.template operator()<1>();
                else if (cnt <= 2) run.template operator()<2>();
                else if (cnt <= 4) run.template operator()<4>();
                else run.template operator()<8>();
            }
        }
    }
    // Fold per slot identical to fz::combine_seg / TP2LocalCombineSegK
    for (int t = 0; t < ntiles; ++t) {
        const int cnt = tile_n[t], s0 = tile_s0[t];
        for (int r = 0; r < cnt; ++r) {
            const int orig_slot = slots[s0 + r];
            for (int c = 0; c < E; ++c) {
                float acc = 0.0f;
                for (int g = 0; g < nseg; ++g) {
                    acc = acc + S[((size_t)(t * nseg + g) * (size_t)nvsp::SLM_MMAX + (size_t)r) * (size_t)E + (size_t)c];
                }
                Y[(size_t)orig_slot * (size_t)ldy + (size_t)c] = acc;
            }
        }
    }
}

// Host emulation of XSmall3SlmDn (mut: 0 exact, 1 reverse fold 4..0, 5 wrong orig_slot)
void emu_slm_dn(const nvsp::Small3SlmDnPlan &plan, int ntiles_dev, int mut = 0) {
    const auto &a = plan.args();
    const Geo &geo = plan.geo();
    const int nrb = a.E / 32;
    const int nseg = nvsp::SLM_DN_NSEG;
    const int slots_lim = (int)std::min<size_t>(a.slots_cap, (size_t)INT_MAX);
    for (int t = 0; t < a.tiles; ++t) {
        if (ntiles_dev <= 0 || t >= ntiles_dev) continue;
        const int cnt = a.g.tile_n[t];
        if (cnt <= 0 || cnt > nvsp::SLM_TILE_MAX) continue;
        const int last_sub = (cnt > nvsp::SLM_MMAX) ? nvsp::SLM_MMAX : 0;
        const int p_need = a.one ? s3p::width_of(nvsp::SLM_MMAX, nvsp::imin(nvsp::SLM_MMAX, cnt))
                                 : (last_sub + s3p::width_of(nvsp::SLM_MMAX, cnt - last_sub));
        const int slot_s0 = a.g.tile_s0[t];
        const int s0 = a.one ? 0 : slot_s0;
        if (s0 < 0 || s0 > a.p_rows - p_need) continue;
        if (slot_s0 < 0 || slot_s0 > slots_lim - cnt) continue;
        const int e = std::clamp(a.g.tile_exp[t], 0, geo.ne - 1);
        const uint8_t *We = a.cert.W() + (size_t)e * geo.estride;

        for (int rbk = 0; rbk < nrb; ++rbk) {
            const int blk0 = s3p::blkof<1>(a.cols, rbk, 0);
            const int blk1 = s3p::blkof<1>(a.cols, rbk, 1);
            for (int sub = 0; sub < cnt; sub += nvsp::SLM_MMAX) {
                const int scnt = nvsp::imin(nvsp::SLM_MMAX, cnt - sub);
                const int sub_s0 = a.one ? 0 : (s0 + sub);
                std::vector<float> slm(nvsp::SLM_DN_FLOATS, u2f(0x7fc05678u));
                for (int seg = 0; seg < nseg; ++seg) {
                    const uint16_t *pa = a.P + (size_t)sub_s0 * (size_t)a.cols + (size_t)seg * (size_t)nvsp::SEG * 16u;
                    auto run = [&]<int M>() {
                        HostC<M> o0{}, o1{};
                        emu_s3_pack_sg<M>(We, geo, blk0, blk1, seg, pa, a.pp, a.cols, o0, o1);
                        for (int m = 0; m < M; ++m)
                            if (m < scnt)
                                for (int ln = 0; ln < 16; ++ln) {
                                    slm[nvsp::slm_index(seg, m, 0, ln)] = o0.v[m][ln];
                                    slm[nvsp::slm_index(seg, m, 1, ln)] = o1.v[m][ln];
                                }
                    };
                    if (scnt <= 1) run.template operator()<1>();
                    else if (scnt <= 2) run.template operator()<2>();
                    else if (scnt <= 4) run.template operator()<4>();
                    else run.template operator()<8>();
                }
                for (int seg = 0; seg < nseg; ++seg) {
                    for (int r = seg; r < scnt; r += nseg) {
                        const int32_t raw_slot = a.slots[slot_s0 + sub + r];
                        const int32_t orig_slot = mut == 5 ? ((raw_slot + 1) % a.y_rows) : raw_slot;
                        if (orig_slot < 0 || orig_slot >= a.y_rows) continue;
                        for (int ln = 0; ln < 16; ++ln) {
                            const float y0 = host_slm_fold_cell<nvsp::SLM_DN_NSEG>(slm, r, 0, ln, mut);
                            const float y1 = host_slm_fold_cell<nvsp::SLM_DN_NSEG>(slm, r, 1, ln, mut);
                            float *yo = a.Y + (size_t)orig_slot * (size_t)a.ldy + (size_t)rbk * 32u + (size_t)ln;
                            yo[0] = y0;
                            yo[16] = y1;
                        }
                    }
                }
            }
        }
    }
}

void test_plan_validation() {
    // Small valid shapes with exact production nseg: GU cols=2304 (nseg=9), nff=64 (4 rbk); DN cols=1152 (nseg=5), E=64 (2 rbk)
    for (int ne : {32, 64, 128}) {
        auto gu = make_fixture(128, 2304, ne, 100u + (uint64_t)ne);
        auto dn = make_fixture(64, 1152, ne, 200u + (uint64_t)ne);

        AlignedBuf<int32_t> ntiles, texp, ts0, tn, slots;
        ntiles.alloc(1, 64); texp.alloc(64, 64); ts0.alloc(64, 64); tn.alloc(64, 64); slots.alloc(64, 64);
        AlignedBuf<uint16_t> P, Hp;
        const int p_rows = 72, hp_rows = 64;
        const size_t pp_gu = (size_t)p_rows * 2304u, hpp = (size_t)hp_rows * 64u;
        const size_t pp_dn = (size_t)p_rows * 1152u;
        P.alloc(3u * pp_gu, 64);
        Hp.alloc(3u * std::max(hpp, pp_dn), 64);
        AlignedBuf<float> escale, Y;
        escale.alloc((size_t)ne, 64);
        Y.alloc(64u * 96u, 64);

        // Positive GU plan (escale non-null, null, tiles=0, one=true)
        nvsp::Small3SlmGuViewArgs ga{};
        ga.cert = CertView::from(gu.cert_pack);
        ga.cols = 2304; ga.nff = 64; ga.tiles = 32;
        ga.g = {ntiles.data(), texp.data(), ts0.data(), tn.data(), 64};
        ga.P = P.data(); ga.pp = pp_gu; ga.p_cap = P.size(); ga.p_rows = p_rows; ga.one = false;
        ga.escale = escale.data(); ga.escale_cap = escale.size(); ga.beta = 1.5f; ga.lb = 0.0f;
        ga.Hp = Hp.data(); ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = hp_rows;
        {
            auto p = nvsp::Small3SlmGuPlan::make(ga);
            check(p.arm() == Arm::SEP_PACK && p.geo().ne == ne, "GU plan valid with escale");
        }
        {
            auto ga2 = ga; ga2.escale = nullptr; ga2.escale_cap = 0; ga2.lb = 2.0f;
            auto p = nvsp::Small3SlmGuPlan::make(ga2);
            check(p.args().escale == nullptr, "GU plan valid without escale & lb > 0");
        }
        {
            auto ga2 = ga; ga2.tiles = 0;
            auto p = nvsp::Small3SlmGuPlan::make(ga2);
            check(p.args().tiles == 0, "GU plan valid tiles == 0 no-op");
        }
        {
            auto ga2 = ga; ga2.one = true; ga2.p_rows = 8;
            auto p = nvsp::Small3SlmGuPlan::make(ga2);
            check(p.args().one, "GU plan valid one == true");
        }

        // Positive DN plan (ldy == E, tiles=0, one=true)
        nvsp::Small3SlmDnViewArgs da{};
        da.cert = CertView::from(dn.cert_pack);
        da.cols = 1152; da.E = 64; da.tiles = 32;
        da.g = {ntiles.data(), texp.data(), ts0.data(), tn.data(), 64};
        da.slots = slots.data(); da.slots_cap = 64;
        da.P = Hp.data(); da.pp = pp_dn; da.p_cap = 3u * pp_dn; da.p_rows = p_rows; da.one = false;
        da.Y = Y.data(); da.ldy = 64; da.y_rows = 64; da.y_cap = 64u * 64u;
        {
            auto p = nvsp::Small3SlmDnPlan::make(da);
            check(p.arm() == Arm::SEP_PACK && p.geo().ne == ne && p.args().ldy == 64, "DN plan valid ldy == E");
        }
        {
            auto da2 = da; da2.one = true; da2.p_rows = 8;
            auto p = nvsp::Small3SlmDnPlan::make(da2);
            check(p.args().one, "DN plan valid one == true");
        }
        {
            auto da2 = da; da2.tiles = 0;
            auto p = nvsp::Small3SlmDnPlan::make(da2);
            check(p.args().tiles == 0, "DN plan valid tiles == 0");
        }

        if (ne == 32) {
            // Negative GU plan tests
            expect_throw([&] { auto x = ga; x.cert = CertView{}; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU empty cert");
            expect_throw([&] { auto x = ga; x.cert = CertView::from(gu.cert_inc); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU INCUMBENT cert");
            expect_throw([&] { auto x = ga; x.cert = CertView::from(gu.cert_raw8); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU SEP_RAW8 cert");
            expect_throw([&] { auto x = ga; x.cols = 2048; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU wrong nseg (8)");
            expect_throw([&] { auto x = ga; x.nff = 56; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU nff % 16 != 0");
            expect_throw([&] { auto x = ga; x.tiles = -1; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU tiles < 0");
            expect_throw([&] { auto x = ga; x.tiles = 65; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU tiles > g.cap");
            expect_throw([&] { auto x = ga; x.P = P.data() + 1; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU P misaligned");
            expect_throw([&] { auto x = ga; x.p_cap = 2u * pp_gu + (size_t)p_rows * 2304u - 1u; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU p_cap 1 short");
            expect_throw([&] { auto x = ga; x.one = true; x.p_rows = 7; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU one p_rows < 8");
            expect_throw([&] { auto x = ga; x.hp_rows = 0; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU hp_rows == 0");
            expect_throw([&] { auto x = ga; x.hp_cap = 3u * hpp - 1u; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU hp_cap 1 short");
            expect_throw([&] { auto x = ga; x.beta = 0.0f; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU beta == 0");
            expect_throw([&] { auto x = ga; x.beta = -1.0f; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU beta < 0");
            expect_throw([&] { auto x = ga; x.beta = std::numeric_limits<float>::quiet_NaN(); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU beta NaN");
            expect_throw([&] { auto x = ga; x.beta = std::numeric_limits<float>::infinity(); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU beta inf");
            expect_throw([&] { auto x = ga; x.lb = std::numeric_limits<float>::quiet_NaN(); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU lb NaN");
            expect_throw([&] { auto x = ga; x.lb = -std::numeric_limits<float>::infinity(); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU lb -inf");
            expect_throw([&] { auto x = ga; x.escale_cap = (size_t)ne - 1u; (void)nvsp::Small3SlmGuPlan::make(x); }, "GU escale_cap short");
            expect_throw([&] { auto x = ga; x.Hp = const_cast<uint16_t *>(P.data()); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU Hp overlaps P");
            expect_throw([&] { auto x = ga; x.Hp = reinterpret_cast<uint16_t *>(gu.packed.data()); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU Hp overlaps W");
            expect_throw([&] { auto x = ga; x.escale = reinterpret_cast<const float *>(Hp.data()); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU Hp overlaps escale");
            expect_throw([&] { auto x = ga; x.g.tile_exp = reinterpret_cast<const int32_t *>(Hp.data()); (void)nvsp::Small3SlmGuPlan::make(x); }, "GU Hp overlaps tiles");

            // Negative DN plan tests
            expect_throw([&] { auto x = da; x.cert = CertView{}; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN empty cert");
            expect_throw([&] { auto x = da; x.cert = CertView::from(dn.cert_inc); (void)nvsp::Small3SlmDnPlan::make(x); }, "DN INCUMBENT cert");
            expect_throw([&] { auto x = da; x.cert = CertView::from(dn.cert_raw8); (void)nvsp::Small3SlmDnPlan::make(x); }, "DN SEP_RAW8 cert");
            expect_throw([&] { auto x = da; x.cols = 1024; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN wrong nseg (4)");
            expect_throw([&] { auto x = da; x.E = 48; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN E % 32 != 0");
            expect_throw([&] { auto x = da; x.slots = nullptr; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN null slots");
            expect_throw([&] { auto x = da; x.slots_cap = 0; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN slots_cap == 0");
            expect_throw([&] { auto x = da; x.p_cap = 3u * pp_dn - 1u; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN p_cap 1 short");
            expect_throw([&] { auto x = da; x.one = true; x.p_rows = 7; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN one p_rows < 8");
            expect_throw([&] { auto x = da; x.Y = Y.data() + 1; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN Y misaligned");
            expect_throw([&] { auto x = da; x.ldy = 63; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN ldy < E");
            expect_throw([&] { auto x = da; x.ldy = 96; x.y_cap = 64u * 96u; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN ldy > E rejected");
            expect_throw([&] { auto x = da; x.y_rows = 0; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN y_rows == 0");
            expect_throw([&] { auto x = da; x.y_cap = 64u * 64u - 1u; (void)nvsp::Small3SlmDnPlan::make(x); }, "DN y_cap 1 short");
            expect_throw([&] { auto x = da; x.Y = reinterpret_cast<float *>(Hp.data()); (void)nvsp::Small3SlmDnPlan::make(x); }, "DN Y overlaps P");
            expect_throw([&] { auto x = da; x.Y = reinterpret_cast<float *>(dn.packed.data()); (void)nvsp::Small3SlmDnPlan::make(x); }, "DN Y overlaps W");
            expect_throw([&] { auto x = da; x.slots = reinterpret_cast<const int32_t *>(Y.data()); (void)nvsp::Small3SlmDnPlan::make(x); }, "DN Y overlaps slots");
            expect_throw([&] { auto x = da; x.g.tile_n = reinterpret_cast<const int32_t *>(Y.data()); (void)nvsp::Small3SlmDnPlan::make(x); }, "DN Y overlaps tiles");
        }
    }
}

void test_signed_zero_fold() {
    // Verify Win #51A SLM byte budgets & slm_max_tiles mathematical upper bound
    check(nvsp::SLM_GU_BYTES == 4608u && nvsp::SLM_GU_BYTES <= 8192u &&
          nvsp::SLM_DN_BYTES == 5120u && nvsp::SLM_DN_BYTES <= 8192u,
          "Win #51A SLM_GU_BYTES == 4,608 B and SLM_DN_BYTES == 5,120 B (both <= 8 KiB Xe2 slot)");

    // Exact production TP=1 / TP=2 / TP=4 tile bounds + edge / negative / INT_MAX overflow safety
    check(nvsp::slm_max_tiles(0, 32) == 0 && nvsp::slm_max_tiles(64, 0) == 0 &&
          nvsp::slm_max_tiles(-5, 32) == 0 && nvsp::slm_max_tiles(64, -1) == 0,
          "slm_max_tiles returns 0 for non-positive inputs");
    check(nvsp::slm_max_tiles(64, 128) == 64 && nvsp::slm_max_tiles(64, 64) == 64 &&
          nvsp::slm_max_tiles(64, 32) == 36 && nvsp::slm_max_tiles(48, 32) == 34 &&
          nvsp::slm_max_tiles(32, 32) == 32 && nvsp::slm_max_tiles(16, 32) == 16 &&
          nvsp::slm_max_tiles(64, 1) == 8 && nvsp::slm_max_tiles(INT_MAX, 32) == 32 + (INT_MAX - 32) / 8,
          "slm_max_tiles exact TP=1/TP=2/TP=4 and INT_MAX bounds");

    // Exhaustive brute-force partition proof for all (K in 1..28, ne_loc in 1..8) over both H=8 and H=16:
    // verify slm_max_tiles(K, ne_loc) is ALWAYS >= exact worst-case tile count AND tight for H=8!
    bool bound_ok = true;
    for (int K = 1; K <= 28 && bound_ok; ++K) {
        for (int ne = 1; ne <= 8 && bound_ok; ++ne) {
            int max_h8 = 0, max_h16 = 0;
            // DP: dp[rem_slots][bins_used] -> max tiles (using sum_{i=1..ne} ceil(c_i / H) for sum c_i <= K)
            std::vector<int> dp8((size_t)(K + 1), 0), dp16((size_t)(K + 1), 0);
            for (int e = 0; e < ne; ++e) {
                std::vector<int> ndp8 = dp8, ndp16 = dp16;
                for (int s = 0; s <= K; ++s) {
                    for (int c = 1; s + c <= K; ++c) {
                        const int t8 = dp8[(size_t)s] + (c + 7) / 8;
                        const int t16 = dp16[(size_t)s] + (c + 15) / 16;
                        if (t8 > ndp8[(size_t)(s + c)]) ndp8[(size_t)(s + c)] = t8;
                        if (t16 > ndp16[(size_t)(s + c)]) ndp16[(size_t)(s + c)] = t16;
                    }
                }
                dp8 = std::move(ndp8);
                dp16 = std::move(ndp16);
            }
            max_h8 = dp8[(size_t)K];
            max_h16 = dp16[(size_t)K];
            const int bound = nvsp::slm_max_tiles(K, ne);
            if (bound != max_h8 || bound < max_h16) bound_ok = false;
        }
    }
    check(bound_ok, "slm_max_tiles exact tightness (H=8) & dominance (H=16) across exhaustive DP K=1..28, ne=1..8");

    // Route signed-zero test through the EXACT host_slm_gu_fold_cell / host_slm_fold_cell helpers
    std::vector<float> slm_gu(nvsp::SLM_GU_FLOATS, u2f(0x7fc01234u));
    for (int s = 0; s < nvsp::SLM_GU_NSEG; ++s) {
        slm_gu[nvsp::slm_gu_index(s, 3, 7)] = -0.0f;
    }
    const float r9_g = host_slm_gu_fold_cell<nvsp::SLM_GU_NSEG>(slm_gu, 3, 7, 0);
    check(fbits(r9_g) == 0x00000000u,
          "GU host_slm_gu_fold_cell all -0.0f segments fold to +0.0f (0x00000000)");
    const float bad9 = host_slm_gu_fold_cell<nvsp::SLM_GU_NSEG>(slm_gu, 3, 7, 2);
    check(fbits(bad9) == 0x80000000u && fbits(bad9) != fbits(r9_g), "GU signed-zero mutant (mut=2) caught");

    std::vector<float> slm_dn(nvsp::SLM_DN_FLOATS, u2f(0x7fc05678u));
    for (int s = 0; s < nvsp::SLM_DN_NSEG; ++s) {
        slm_dn[nvsp::slm_index(s, 5, 0, 11)] = -0.0f;
        slm_dn[nvsp::slm_index(s, 5, 1, 11)] = -0.0f;
    }
    const float r5_0 = host_slm_fold_cell<nvsp::SLM_DN_NSEG>(slm_dn, 5, 0, 11, 0);
    const float r5_1 = host_slm_fold_cell<nvsp::SLM_DN_NSEG>(slm_dn, 5, 1, 11, 0);
    check(fbits(r5_0) == 0x00000000u && fbits(r5_1) == 0x00000000u,
          "DN host_slm_fold_cell all -0.0f segments fold to +0.0f (0x00000000)");
    const float bad5 = host_slm_fold_cell<nvsp::SLM_DN_NSEG>(slm_dn, 5, 0, 11, 2);
    check(fbits(bad5) == 0x80000000u && fbits(bad5) != fbits(r5_0), "DN signed-zero mutant (mut=2) caught");
}

void test_host_emulation_and_mutants() {
    // Representative Inkling-2-Mini K dimensions (2304 GU -> nseg=9; 1152 DN -> nseg=5) with compact N (nff=64, E=64)
    const int E_GU = 2304, NFF = 64, E_DN = 64, NE = 32;
    auto gu = make_fixture(2 * NFF, E_GU, NE, 0x50A1ull);
    auto dn = make_fixture(E_DN, 1152, NE, 0x50A2ull);

    // Tile set covering EVERY cnt in {1, 2, 3, 4, 5, 6, 7, 8} (total live sorted rows = 36) + sparse TP=4 orig_slots in [0, 64)
    const std::array<int32_t, 8> cnts = {1, 2, 3, 4, 5, 6, 7, 8};
    const int ntiles = (int)cnts.size();
    const int K_live = 36;
    const int K_tot = 64;
    const int p_rows = K_tot + 8;

    AlignedBuf<int32_t> ntiles_b, texp, ts0, tn, slots, sloc;
    ntiles_b.alloc(1, 64); texp.alloc(64, 64); ts0.alloc(64, 64); tn.alloc(64, 64); slots.alloc(64, 64); sloc.alloc(64, 64);
    ntiles_b[0] = ntiles;
    for (int i = 0; i < K_tot; ++i) sloc[i] = -1;

    // Sparse TP=4 mapping: assign 36 live sorted positions to scattered original slots in [0, 64)
    std::vector<int32_t> orig_pool;
    for (int s = 0; s < K_tot; ++s)
        if ((s * 7 + 3) % 16 < 9) orig_pool.push_back(s);
    while ((int)orig_pool.size() < K_live) orig_pool.push_back((int)orig_pool.size());
    std::mt19937_64 rng(0xBEEF50Aull);
    std::shuffle(orig_pool.begin(), orig_pool.end(), rng);

    int pos = 0;
    for (int t = 0; t < ntiles; ++t) {
        texp[t] = (t * 3 + 1) % NE;
        ts0[t] = pos;
        tn[t] = cnts[(size_t)t];
        for (int r = 0; r < tn[t]; ++r) {
            const int32_t os = orig_pool[(size_t)(pos + r)];
            slots[pos + r] = os;
            sloc[os] = (t << 4) | r;
        }
        pos += tn[t];
    }
    check(pos == K_live, "fixture K_live == 36 covering cnt 1..8");

    // Populate P (3-plane BF16 inputs) for GU (cols = 2304) and DN (cols = 1152)
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    AlignedBuf<uint16_t> P_gu, P_dn;
    const size_t pp_gu = (size_t)p_rows * (size_t)E_GU;
    const size_t pp_dn = (size_t)p_rows * 1152u;
    P_gu.alloc(3u * pp_gu, 64);
    P_dn.alloc(3u * pp_dn, 64);
    for (int r = 0; r < p_rows; ++r) {
        for (int c = 0; c < E_GU; ++c) {
            uint16_t a, b, d;
            nvsp::slm_split3_host(dist(rng), a, b, d);
            const size_t off = (size_t)r * (size_t)E_GU + (size_t)c;
            P_gu[off] = a; P_gu[pp_gu + off] = b; P_gu[2u * pp_gu + off] = d;
        }
        for (int c = 0; c < 1152; ++c) {
            uint16_t a, b, d;
            nvsp::slm_split3_host(dist(rng), a, b, d);
            const size_t off = (size_t)r * 1152u + (size_t)c;
            P_dn[off] = a; P_dn[pp_dn + off] = b; P_dn[2u * pp_dn + off] = d;
        }
    }
    AlignedBuf<float> escale;
    escale.alloc((size_t)NE, 64);
    for (int e = 0; e < NE; ++e) escale[e] = 0.5f + 0.03f * (float)e;

    // 1. GU bit-exactness across {escale on/off} x {lb = 0, lb = 4.0f} + padded-row poison sentinel
    const size_t hpp = (size_t)K_tot * (size_t)NFF;
    const uint16_t POISON_U16 = 0xA55Au;
    uint64_t digest_gu = 14695981039346656037ull;
    for (int use_es = 0; use_es <= 1; ++use_es) {
        for (float lb : {0.0f, 4.0f}) {
            AlignedBuf<uint16_t> Hp_ref, Hp_slm;
            Hp_ref.alloc(3u * hpp, 64);
            Hp_slm.alloc(3u * hpp, 64);
            std::fill_n(Hp_ref.data(), 3u * hpp, POISON_U16);
            std::fill_n(Hp_slm.data(), 3u * hpp, POISON_U16);

            const float *es_ptr = use_es ? escale.data() : nullptr;
            emu_incumbent_gu(gu.cert_pack, E_GU, NFF, ntiles, texp.data(), ts0.data(), tn.data(),
                             P_gu.data(), pp_gu, es_ptr, 1.5f, lb, Hp_ref.data(), hpp);

            nvsp::Small3SlmGuViewArgs ga{};
            ga.cert = CertView::from(gu.cert_pack);
            ga.cols = E_GU; ga.nff = NFF; ga.tiles = ntiles;
            ga.g = {ntiles_b.data(), texp.data(), ts0.data(), tn.data(), 64};
            ga.P = P_gu.data(); ga.pp = pp_gu; ga.p_cap = P_gu.size(); ga.p_rows = p_rows; ga.one = false;
            ga.escale = es_ptr; ga.escale_cap = use_es ? escale.size() : 0u; ga.beta = 1.5f; ga.lb = lb;
            ga.Hp = Hp_slm.data(); ga.hpp = hpp; ga.hp_cap = Hp_slm.size(); ga.hp_rows = K_tot;
            auto plan = nvsp::Small3SlmGuPlan::make(ga);
            emu_slm_gu(plan, ntiles, 0);

            int diffs = 0, poison_broken = 0;
            for (size_t i = 0; i < 3u * hpp; ++i) diffs += (Hp_ref[i] != Hp_slm[i]);
            for (int p = 0; p < 3; ++p)
                for (int r = K_live; r < K_tot; ++r)
                    for (int c = 0; c < NFF; ++c)
                        poison_broken += (Hp_slm[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] != POISON_U16);
            check(diffs == 0, "GU XSmall3SlmGu 0-ULP bit-exact vs XSmall3S + mfo");
            check(poison_broken == 0, "GU XSmall3SlmGu never writes padded rows >= k_live");
            digest_gu = fnv1a_u64(Hp_slm.data(), 3u * hpp * sizeof(uint16_t), digest_gu);
        }
    }

    // 2. GU mutant sensitivity checks (mut 1: reverse fold, 3: swap blk0/1, 4: off-by-1 s0)
    {
        AlignedBuf<uint16_t> Hp_ref, Hp_mut;
        Hp_ref.alloc(3u * hpp, 64); Hp_mut.alloc(3u * hpp, 64);
        std::fill_n(Hp_ref.data(), 3u * hpp, POISON_U16);
        emu_incumbent_gu(gu.cert_pack, E_GU, NFF, ntiles, texp.data(), ts0.data(), tn.data(),
                         P_gu.data(), pp_gu, escale.data(), 1.5f, 4.0f, Hp_ref.data(), hpp);
        for (int mut : {1, 3, 4}) {
            std::fill_n(Hp_mut.data(), 3u * hpp, POISON_U16);
            nvsp::Small3SlmGuViewArgs ga{};
            ga.cert = CertView::from(gu.cert_pack);
            ga.cols = E_GU; ga.nff = NFF; ga.tiles = ntiles;
            ga.g = {ntiles_b.data(), texp.data(), ts0.data(), tn.data(), 64};
            ga.P = P_gu.data(); ga.pp = pp_gu; ga.p_cap = P_gu.size(); ga.p_rows = p_rows; ga.one = false;
            ga.escale = escale.data(); ga.escale_cap = escale.size(); ga.beta = 1.5f; ga.lb = 4.0f;
            ga.Hp = Hp_mut.data(); ga.hpp = hpp; ga.hp_cap = Hp_mut.size(); ga.hp_rows = K_tot;
            emu_slm_gu(nvsp::Small3SlmGuPlan::make(ga), ntiles, mut);
            int diffs = 0;
            for (size_t i = 0; i < 3u * hpp; ++i) diffs += (Hp_ref[i] != Hp_mut[i]);
            check(diffs > 0, mut == 1 ? "GU mutant 1 (reverse fold) caught"
                             : mut == 3 ? "GU mutant 3 (swapped blk0/1) caught"
                                        : "GU mutant 4 (off-by-1 s0) caught");
        }
    }

    // 3. DN bit-exactness (sparse TP=4 slots[] + unmapped row poison sentinel + TP2LocalCombineFlat vs Seg parity)
    const uint32_t POISON_F32 = 0x7fc0deadU;
    AlignedBuf<float> Y_ref, Y_slm;
    Y_ref.alloc((size_t)K_tot * (size_t)E_DN, 64);
    Y_slm.alloc((size_t)K_tot * (size_t)E_DN, 64);
    for (size_t i = 0; i < Y_ref.size(); ++i) {
        Y_ref[i] = u2f(POISON_F32);
        Y_slm[i] = u2f(POISON_F32);
    }
    emu_incumbent_dn(dn.cert_pack, 1152, E_DN, ntiles, texp.data(), ts0.data(), tn.data(),
                     slots.data(), P_dn.data(), pp_dn, Y_ref.data(), E_DN);

    nvsp::Small3SlmDnViewArgs da{};
    da.cert = CertView::from(dn.cert_pack);
    da.cols = 1152; da.E = E_DN; da.tiles = ntiles;
    da.g = {ntiles_b.data(), texp.data(), ts0.data(), tn.data(), 64};
    da.slots = slots.data(); da.slots_cap = 64;
    da.P = P_dn.data(); da.pp = pp_dn; da.p_cap = P_dn.size(); da.p_rows = p_rows; da.one = false;
    da.Y = Y_slm.data(); da.ldy = E_DN; da.y_rows = K_tot; da.y_cap = Y_slm.size();
    emu_slm_dn(nvsp::Small3SlmDnPlan::make(da), ntiles, 0);

    int dn_diffs = 0, dn_poison_broken = 0;
    for (int s = 0; s < K_tot; ++s) {
        for (int c = 0; c < E_DN; ++c) {
            const size_t idx = (size_t)s * (size_t)E_DN + (size_t)c;
            dn_diffs += (fbits(Y_ref[idx]) != fbits(Y_slm[idx]));
            if (sloc[s] < 0) dn_poison_broken += (fbits(Y_slm[idx]) != POISON_F32);
        }
    }
    check(dn_diffs == 0, "DN XSmall3SlmDn 0-ULP bit-exact vs XSmall3S + combine_seg (all cnt 1..8, sparse slots)");
    check(dn_poison_broken == 0, "DN XSmall3SlmDn never touches unmapped TP=4 slots");
    const uint64_t digest_dn = fnv1a_u64(Y_slm.data(), Y_slm.size() * sizeof(float));

    // Verify TP2LocalCombineFlatK semantics over sparse TP=4 sloc[] match Y_ref 0-ULP
    std::vector<float> wts(K_tot), comb_ref(8u * (size_t)E_DN, 0.0f), comb_slm(8u * (size_t)E_DN, 0.0f);
    std::vector<int32_t> eids(K_tot, 0);
    for (int s = 0; s < K_tot; ++s) {
        wts[(size_t)s] = 0.05f + 0.01f * (float)(s % 8);
        if (sloc[s] >= 0) eids[(size_t)s] = texp[(size_t)(sloc[s] >> 4)];
    }
    for (int tok = 0; tok < 8; ++tok) {
        for (int c = 0; c < E_DN; ++c) {
            float a_ref = 0.0f, a_slm = 0.0f;
            int na = 0;
            for (int k = 0; k < 8; ++k) {
                const int s = tok * 8 + k;
                if (sloc[s] < 0) continue;
                const float vr = Y_ref[(size_t)s * (size_t)E_DN + (size_t)c] * escale[(size_t)eids[(size_t)s]] * wts[(size_t)s];
                const float vs = Y_slm[(size_t)s * (size_t)E_DN + (size_t)c] * escale[(size_t)eids[(size_t)s]] * wts[(size_t)s];
                a_ref = (na > 0) ? (a_ref + vr) : vr;
                a_slm = (na > 0) ? (a_slm + vs) : vs;
                ++na;
            }
            comb_ref[(size_t)tok * (size_t)E_DN + (size_t)c] = a_ref;
            comb_slm[(size_t)tok * (size_t)E_DN + (size_t)c] = a_slm;
        }
    }
    int comb_diffs = 0;
    for (size_t i = 0; i < comb_ref.size(); ++i) comb_diffs += (fbits(comb_ref[i]) != fbits(comb_slm[i]));
    check(comb_diffs == 0, "DN sparse TP=4 local combine 0-ULP bit-exact");

    // 4. DN mutant sensitivity checks (mut 1: reverse fold, 5: wrong orig_slot)
    for (int mut : {1, 5}) {
        AlignedBuf<float> Y_mut;
        Y_mut.alloc((size_t)K_tot * (size_t)E_DN, 64);
        for (size_t i = 0; i < Y_mut.size(); ++i) Y_mut[i] = u2f(POISON_F32);
        auto da_m = da; da_m.Y = Y_mut.data();
        emu_slm_dn(nvsp::Small3SlmDnPlan::make(da_m), ntiles, mut);
        int diffs = 0;
        for (size_t i = 0; i < Y_mut.size(); ++i) diffs += (fbits(Y_ref[i]) != fbits(Y_mut[i]));
        check(diffs > 0, mut == 1 ? "DN mutant 1 (reverse fold) caught" : "DN mutant 5 (wrong orig_slot) caught");
    }

    // 5. Explicit multi-slot contiguous stride-E read regression (slot 0 and slot 1 both populated & verified)
    {
        AlignedBuf<int32_t> nt2, te2, s02, tn2, sl2;
        nt2.alloc(1, 64); te2.alloc(4, 64); s02.alloc(4, 64); tn2.alloc(4, 64); sl2.alloc(4, 64);
        nt2[0] = 1; te2[0] = 3; s02[0] = 0; tn2[0] = 2; sl2[0] = 0; sl2[1] = 1;
        AlignedBuf<float> Y_ms_ref, Y_ms_slm;
        Y_ms_ref.alloc(2u * (size_t)E_DN, 64);
        Y_ms_slm.alloc(2u * (size_t)E_DN, 64);
        for (size_t i = 0; i < 2u * (size_t)E_DN; ++i) {
            Y_ms_ref[i] = u2f(POISON_F32);
            Y_ms_slm[i] = u2f(POISON_F32);
        }
        emu_incumbent_dn(dn.cert_pack, 1152, E_DN, 1, te2.data(), s02.data(), tn2.data(), sl2.data(),
                         P_dn.data(), pp_dn, Y_ms_ref.data(), E_DN);
        nvsp::Small3SlmDnViewArgs dms{};
        dms.cert = CertView::from(dn.cert_pack);
        dms.cols = 1152; dms.E = E_DN; dms.tiles = 1;
        dms.g = {nt2.data(), te2.data(), s02.data(), tn2.data(), 4};
        dms.slots = sl2.data(); dms.slots_cap = 4;
        dms.P = P_dn.data(); dms.pp = pp_dn; dms.p_cap = P_dn.size(); dms.p_rows = p_rows; dms.one = false;
        dms.Y = Y_ms_slm.data(); dms.ldy = E_DN; dms.y_rows = 2; dms.y_cap = Y_ms_slm.size();
        emu_slm_dn(nvsp::Small3SlmDnPlan::make(dms), 1, 0);
        int s1_diffs = 0;
        for (int c = 0; c < E_DN; ++c) {
            s1_diffs += (fbits(Y_ms_ref[(size_t)c]) != fbits(Y_ms_slm[(size_t)c]));
            s1_diffs += (fbits(Y_ms_ref[(size_t)E_DN + (size_t)c]) != fbits(Y_ms_slm[(size_t)E_DN + (size_t)c]));
        }
        check(s1_diffs == 0 && fbits(Y_ms_slm[(size_t)E_DN]) != POISON_F32,
              "DN contiguous slot-0 & slot-1 stride-E read 0-ULP exact");
    }

    // 6. Scaled GU invalid-expert skip parity (matches mfo::ROW_C2: out-of-range tile_exp skips writing Hp)
    {
        AlignedBuf<int32_t> nt_bad, te_bad, s0_bad, tn_bad;
        nt_bad.alloc(1, 64); te_bad.alloc(4, 64); s0_bad.alloc(4, 64); tn_bad.alloc(4, 64);
        nt_bad[0] = 2;
        te_bad[0] = -1; s0_bad[0] = 0; tn_bad[0] = 2;
        te_bad[1] = NE; s0_bad[1] = 2; tn_bad[1] = 2;
        AlignedBuf<uint16_t> Hp_bad;
        Hp_bad.alloc(3u * hpp, 64);
        std::fill_n(Hp_bad.data(), 3u * hpp, POISON_U16);
        nvsp::Small3SlmGuViewArgs gbad{};
        gbad.cert = CertView::from(gu.cert_pack);
        gbad.cols = E_GU; gbad.nff = NFF; gbad.tiles = 2;
        gbad.g = {nt_bad.data(), te_bad.data(), s0_bad.data(), tn_bad.data(), 4};
        gbad.P = P_gu.data(); gbad.pp = pp_gu; gbad.p_cap = P_gu.size(); gbad.p_rows = p_rows; gbad.one = false;
        gbad.escale = escale.data(); gbad.escale_cap = escale.size(); gbad.beta = 1.5f; gbad.lb = 0.0f;
        gbad.Hp = Hp_bad.data(); gbad.hpp = hpp; gbad.hp_cap = Hp_bad.size(); gbad.hp_rows = K_tot;
        emu_slm_gu(nvsp::Small3SlmGuPlan::make(gbad), 2, 0);
        int touched = 0;
        for (size_t i = 0; i < 3u * hpp; ++i) touched += (Hp_bad[i] != POISON_U16);
        check(touched == 0, "GU scaled invalid tile_exp (-1 / ne) leaves Hp untouched (mfo::ROW_C2 parity)");
    }

    // 7. one == true with nonzero dst_off (tile_s0 > 0) for both GU and DN
    {
        AlignedBuf<int32_t> nt1, te1, s01, tn1, sl1;
        nt1.alloc(1, 64); te1.alloc(4, 64); s01.alloc(4, 64); tn1.alloc(4, 64); sl1.alloc(8, 64);
        nt1[0] = 1; te1[0] = 5; s01[0] = 3; tn1[0] = 3; // nonzero dst_off = 3, cnt = 3
        sl1[3] = 7; sl1[4] = 1; sl1[5] = 4;

        // Compare one=true at tile_s0=3 against one=false at tile_s0=0 (same P[0..2] rows!)
        AlignedBuf<int32_t> s00, sl0;
        s00.alloc(4, 64); sl0.alloc(8, 64);
        s00[0] = 0; sl0[0] = 7; sl0[1] = 1; sl0[2] = 4;

        AlignedBuf<uint16_t> Hp_o0, Hp_o1;
        Hp_o0.alloc(3u * hpp, 64); Hp_o1.alloc(3u * hpp, 64);
        std::fill_n(Hp_o0.data(), 3u * hpp, POISON_U16);
        std::fill_n(Hp_o1.data(), 3u * hpp, POISON_U16);
        emu_incumbent_gu(gu.cert_pack, E_GU, NFF, 1, te1.data(), s00.data(), tn1.data(),
                         P_gu.data(), pp_gu, escale.data(), 1.5f, 0.0f, Hp_o0.data(), hpp);
        nvsp::Small3SlmGuViewArgs go{};
        go.cert = CertView::from(gu.cert_pack);
        go.cols = E_GU; go.nff = NFF; go.tiles = 1;
        go.g = {nt1.data(), te1.data(), s01.data(), tn1.data(), 4};
        go.P = P_gu.data(); go.pp = pp_gu; go.p_cap = P_gu.size(); go.p_rows = p_rows; go.one = true;
        go.escale = escale.data(); go.escale_cap = escale.size(); go.beta = 1.5f; go.lb = 0.0f;
        go.Hp = Hp_o1.data(); go.hpp = hpp; go.hp_cap = Hp_o1.size(); go.hp_rows = K_tot;
        emu_slm_gu(nvsp::Small3SlmGuPlan::make(go), 1, 0);
        int gu1_diffs = 0;
        for (int p = 0; p < 3; ++p)
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < NFF; ++c)
                    gu1_diffs += (Hp_o0[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] !=
                                  Hp_o1[(size_t)p * hpp + (size_t)(3 + r) * (size_t)NFF + (size_t)c]);
        check(gu1_diffs == 0 && Hp_o1[0] == POISON_U16, "GU one=true nonzero dst_off=3 0-ULP exact");

        AlignedBuf<float> Y_o0, Y_o1;
        Y_o0.alloc(8u * (size_t)E_DN, 64); Y_o1.alloc(8u * (size_t)E_DN, 64);
        for (size_t i = 0; i < 8u * (size_t)E_DN; ++i) { Y_o0[i] = u2f(POISON_F32); Y_o1[i] = u2f(POISON_F32); }
        emu_incumbent_dn(dn.cert_pack, 1152, E_DN, 1, te1.data(), s00.data(), tn1.data(), sl0.data(),
                         P_dn.data(), pp_dn, Y_o0.data(), E_DN);
        nvsp::Small3SlmDnViewArgs dno{};
        dno.cert = CertView::from(dn.cert_pack);
        dno.cols = 1152; dno.E = E_DN; dno.tiles = 1;
        dno.g = {nt1.data(), te1.data(), s01.data(), tn1.data(), 4};
        dno.slots = sl1.data(); dno.slots_cap = 8;
        dno.P = P_dn.data(); dno.pp = pp_dn; dno.p_cap = P_dn.size(); dno.p_rows = p_rows; dno.one = true;
        dno.Y = Y_o1.data(); dno.ldy = E_DN; dno.y_rows = 8; dno.y_cap = Y_o1.size();
        emu_slm_dn(nvsp::Small3SlmDnPlan::make(dno), 1, 0);
        int dn1_diffs = 0;
        for (size_t i = 0; i < 8u * (size_t)E_DN; ++i) dn1_diffs += (fbits(Y_o0[i]) != fbits(Y_o1[i]));
        check(dn1_diffs == 0, "DN one=true nonzero dst_off=3 0-ULP exact");
    }

    // 8. Audit #139 regression: degenerate cnt in [9, 16] (M=4 all -Inf router biases -> 2 tiles of 16 rows on expert 0,
    //    plus odd cnt=9 & cnt=13 sub-tile passes) verified bit-for-bit against split-8 reference
    {
        // Case A: M=4 all-32-slots-to-expert-0 (2 tiles of 16 rows vs 4 split-8 reference tiles)
        AlignedBuf<int32_t> nt16, te16, s016, tn16, sl16;
        nt16.alloc(1, 64); te16.alloc(8, 64); s016.alloc(8, 64); tn16.alloc(8, 64); sl16.alloc(64, 64);
        nt16[0] = 2;
        te16[0] = 0; s016[0] = 0;  tn16[0] = 16;
        te16[1] = 0; s016[1] = 16; tn16[1] = 16;
        for (int i = 0; i < 32; ++i) sl16[i] = i;

        const std::array<int32_t, 4> te_ref = {0, 0, 0, 0};
        const std::array<int32_t, 4> s0_ref = {0, 8, 16, 24};
        const std::array<int32_t, 4> tn_ref = {8, 8, 8, 8};

        AlignedBuf<uint16_t> Hp16_ref, Hp16_slm;
        Hp16_ref.alloc(3u * hpp, 64); Hp16_slm.alloc(3u * hpp, 64);
        std::fill_n(Hp16_ref.data(), 3u * hpp, POISON_U16);
        std::fill_n(Hp16_slm.data(), 3u * hpp, POISON_U16);
        emu_incumbent_gu(gu.cert_pack, E_GU, NFF, 4, te_ref.data(), s0_ref.data(), tn_ref.data(),
                         P_gu.data(), pp_gu, escale.data(), 1.5f, 4.0f, Hp16_ref.data(), hpp);

        nvsp::Small3SlmGuViewArgs g16{};
        g16.cert = CertView::from(gu.cert_pack);
        g16.cols = E_GU; g16.nff = NFF; g16.tiles = 2;
        g16.g = {nt16.data(), te16.data(), s016.data(), tn16.data(), 8};
        g16.P = P_gu.data(); g16.pp = pp_gu; g16.p_cap = P_gu.size(); g16.p_rows = p_rows; g16.one = false;
        g16.escale = escale.data(); g16.escale_cap = escale.size(); g16.beta = 1.5f; g16.lb = 4.0f;
        g16.Hp = Hp16_slm.data(); g16.hpp = hpp; g16.hp_cap = Hp16_slm.size(); g16.hp_rows = K_tot;
        emu_slm_gu(nvsp::Small3SlmGuPlan::make(g16), 2, 0);

        int gu16_diffs = 0, gu16_poison = 0;
        for (size_t i = 0; i < 3u * hpp; ++i) gu16_diffs += (Hp16_ref[i] != Hp16_slm[i]);
        for (int p = 0; p < 3; ++p)
            for (int r = 32; r < K_tot; ++r)
                for (int c = 0; c < NFF; ++c)
                    gu16_poison += (Hp16_slm[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] != POISON_U16);
        check(gu16_diffs == 0 && gu16_poison == 0, "GU cnt=16 (2x16 tiles, 32 live rows) 0-ULP exact & canary intact");

        AlignedBuf<float> Y16_ref, Y16_slm;
        Y16_ref.alloc((size_t)K_tot * (size_t)E_DN, 64); Y16_slm.alloc((size_t)K_tot * (size_t)E_DN, 64);
        for (size_t i = 0; i < Y16_ref.size(); ++i) { Y16_ref[i] = u2f(POISON_F32); Y16_slm[i] = u2f(POISON_F32); }
        emu_incumbent_dn(dn.cert_pack, 1152, E_DN, 4, te_ref.data(), s0_ref.data(), tn_ref.data(), sl16.data(),
                         P_dn.data(), pp_dn, Y16_ref.data(), E_DN);

        nvsp::Small3SlmDnViewArgs d16{};
        d16.cert = CertView::from(dn.cert_pack);
        d16.cols = 1152; d16.E = E_DN; d16.tiles = 2;
        d16.g = {nt16.data(), te16.data(), s016.data(), tn16.data(), 8};
        d16.slots = sl16.data(); d16.slots_cap = 64;
        d16.P = P_dn.data(); d16.pp = pp_dn; d16.p_cap = P_dn.size(); d16.p_rows = p_rows; d16.one = false;
        d16.Y = Y16_slm.data(); d16.ldy = E_DN; d16.y_rows = K_tot; d16.y_cap = Y16_slm.size();
        emu_slm_dn(nvsp::Small3SlmDnPlan::make(d16), 2, 0);

        int dn16_diffs = 0, dn16_poison = 0;
        for (size_t i = 0; i < Y16_ref.size(); ++i) dn16_diffs += (fbits(Y16_ref[i]) != fbits(Y16_slm[i]));
        for (int s = 32; s < K_tot; ++s)
            for (int c = 0; c < E_DN; ++c)
                dn16_poison += (fbits(Y16_slm[(size_t)s * (size_t)E_DN + (size_t)c]) != POISON_F32);
        check(dn16_diffs == 0 && dn16_poison == 0, "DN cnt=16 (2x16 tiles, 32 live rows) 0-ULP exact & poison intact");

        // Case B: exhaustive two-pass counts cnt = 9..16 (second-pass scnt = 1..8, covering run_seg<1,2,4,8>) for BOTH GU & DN
        for (int cnt = 9; cnt <= 16; ++cnt) {
            const int scnt2 = cnt - 8;
            const int e_sel = cnt % 6;
            nt16[0] = 1;
            te16[0] = e_sel; s016[0] = 0; tn16[0] = cnt;
            const std::array<int32_t, 2> te_sp = {e_sel, e_sel};
            const std::array<int32_t, 2> s0_sp = {0, 8};
            const std::array<int32_t, 2> tn_sp = {8, scnt2};
            std::fill_n(Hp16_ref.data(), 3u * hpp, POISON_U16);
            std::fill_n(Hp16_slm.data(), 3u * hpp, POISON_U16);
            emu_incumbent_gu(gu.cert_pack, E_GU, NFF, 2, te_sp.data(), s0_sp.data(), tn_sp.data(),
                             P_gu.data(), pp_gu, escale.data(), 1.5f, 4.0f, Hp16_ref.data(), hpp);
            emu_slm_gu(nvsp::Small3SlmGuPlan::make(g16), 1, 0);
            int gu_c_diffs = 0, gu_c_poison = 0;
            for (size_t i = 0; i < 3u * hpp; ++i) gu_c_diffs += (Hp16_ref[i] != Hp16_slm[i]);
            for (int p = 0; p < 3; ++p)
                for (int r = cnt; r < K_tot; ++r)
                    for (int c = 0; c < NFF; ++c)
                        gu_c_poison += (Hp16_slm[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] != POISON_U16);
            check(gu_c_diffs == 0 && gu_c_poison == 0, ("GU two-pass cnt=" + std::to_string(cnt) + " 0-ULP exact & canary intact").c_str());

            for (size_t i = 0; i < Y16_ref.size(); ++i) { Y16_ref[i] = u2f(POISON_F32); Y16_slm[i] = u2f(POISON_F32); }
            emu_incumbent_dn(dn.cert_pack, 1152, E_DN, 2, te_sp.data(), s0_sp.data(), tn_sp.data(), sl16.data(),
                             P_dn.data(), pp_dn, Y16_ref.data(), E_DN);
            emu_slm_dn(nvsp::Small3SlmDnPlan::make(d16), 1, 0);
            int dn_c_diffs = 0, dn_c_poison = 0;
            for (size_t i = 0; i < Y16_ref.size(); ++i) dn_c_diffs += (fbits(Y16_ref[i]) != fbits(Y16_slm[i]));
            for (int s = cnt; s < K_tot; ++s)
                for (int c = 0; c < E_DN; ++c)
                    dn_c_poison += (fbits(Y16_slm[(size_t)s * (size_t)E_DN + (size_t)c]) != POISON_F32);
            check(dn_c_diffs == 0 && dn_c_poison == 0, ("DN two-pass cnt=" + std::to_string(cnt) + " 0-ULP exact & poison intact").c_str());
        }

        // Case C: multi-tile mixed two-pass counts cnt=9 (8+1) and cnt=13 (8+5) for BOTH GU and DN
        nt16[0] = 2;
        te16[0] = 2; s016[0] = 0; tn16[0] = 9;
        te16[1] = 5; s016[1] = 9; tn16[1] = 13;
        const std::array<int32_t, 4> te_odd = {2, 2, 5, 5};
        const std::array<int32_t, 4> s0_odd = {0, 8, 9, 17};
        const std::array<int32_t, 4> tn_odd = {8, 1, 8, 5};
        std::fill_n(Hp16_ref.data(), 3u * hpp, POISON_U16);
        std::fill_n(Hp16_slm.data(), 3u * hpp, POISON_U16);
        emu_incumbent_gu(gu.cert_pack, E_GU, NFF, 4, te_odd.data(), s0_odd.data(), tn_odd.data(),
                         P_gu.data(), pp_gu, escale.data(), 1.5f, 4.0f, Hp16_ref.data(), hpp);
        emu_slm_gu(nvsp::Small3SlmGuPlan::make(g16), 2, 0);
        int gu_odd_diffs = 0, gu_odd_poison = 0;
        for (size_t i = 0; i < 3u * hpp; ++i) gu_odd_diffs += (Hp16_ref[i] != Hp16_slm[i]);
        for (int p = 0; p < 3; ++p)
            for (int r = 22; r < K_tot; ++r)
                for (int c = 0; c < NFF; ++c)
                    gu_odd_poison += (Hp16_slm[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] != POISON_U16);
        check(gu_odd_diffs == 0 && gu_odd_poison == 0, "GU odd sub-tile counts cnt=9 (8+1) and cnt=13 (8+5) 0-ULP exact & canary intact");

        for (size_t i = 0; i < Y16_ref.size(); ++i) { Y16_ref[i] = u2f(POISON_F32); Y16_slm[i] = u2f(POISON_F32); }
        emu_incumbent_dn(dn.cert_pack, 1152, E_DN, 4, te_odd.data(), s0_odd.data(), tn_odd.data(), sl16.data(),
                         P_dn.data(), pp_dn, Y16_ref.data(), E_DN);
        emu_slm_dn(nvsp::Small3SlmDnPlan::make(d16), 2, 0);
        int odd_diffs = 0;
        for (size_t i = 0; i < Y16_ref.size(); ++i) odd_diffs += (fbits(Y16_ref[i]) != fbits(Y16_slm[i]));
        check(odd_diffs == 0, "DN odd sub-tile counts cnt=9 (8+1) and cnt=13 (8+5) 0-ULP exact");
    }

    std::printf("[test_xsmall3_slm] mode=%s digest_gu=0x%016llx digest_dn=0x%016llx\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                (unsigned long long)digest_gu, (unsigned long long)digest_dn);
}

} // namespace

int main() {
    test_plan_validation();
    test_signed_zero_fold();
    test_host_emulation_and_mutants();
    std::printf("[test_xsmall3_slm] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
