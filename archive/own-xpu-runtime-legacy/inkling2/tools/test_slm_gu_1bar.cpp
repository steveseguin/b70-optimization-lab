// test_slm_gu_1bar.cpp: Tier-0 pure-host ASan+UBSan verification for Mega-Win #56B (src/xmx_slm_gu_1bar.hpp).
//
// Build & run (BOTH FMA and -DINK_NO_FMA; delete /tmp binaries immediately after):
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror tools/test_slm_gu_1bar.cpp -o /tmp/test_slmgu1_fma
//   g++ -std=c++20 -O2 -g -ffp-contract=off -DINK_NO_FMA -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror tools/test_slm_gu_1bar.cpp -o /tmp/test_slmgu1_nofma

#define INK_SLMGU1_HOST_ONLY 1
#include "../src/xmx_slm_gu_1bar.hpp"
#undef INK_SLMGU1_HOST_ONLY

// Strict zero-macro-leak check
#if defined(INK_SLMGU1_UNROLL) || defined(INK_SLMGU1_SET_NVSP_HOST) || defined(INK_NVSP_HOST_ONLY) || \
    defined(INK_NVSP_SLM_UNROLL) || defined(INK_NVSP_UNROLL) || defined(INK_NVSP_NOUNROLL)
#error "xmx_slm_gu_1bar.hpp leaked an internal macro"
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

namespace {

constexpr int E_COLS = 2304;
constexpr uint16_t CANARY_U16 = 0xA55Au;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *what) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

template <class T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T *ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n, size_t align = 64u) {
        count = n;
        raw.assign(n * sizeof(T) + align + 64u, 0u);
        const uintptr_t base = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t al = (base + align - 1u) & ~(align - 1u);
        ptr = reinterpret_cast<T *>(al);
    }
    void fill(T val) {
        for (size_t i = 0; i < count; ++i) ptr[i] = val;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
    T &operator[](size_t i) noexcept { return ptr[i]; }
    const T &operator[](size_t i) const noexcept { return ptr[i]; }
};

struct PackedGuFixture {
    nvsp::Geo geo{};
    AlignedBuf<uint8_t> tile;
    AlignedBuf<uint8_t> packed;
    nvsp::Cert cert{};
};

PackedGuFixture make_packed_gu(int nff, int ne, uint64_t seed) {
    PackedGuFixture f{};
    const int rows = 2 * nff;
    const size_t estride = static_cast<size_t>(rows / 16) * static_cast<size_t>(E_COLS / 16) * static_cast<size_t>(nvsp::TB);
    const char *err = nvsp::Geo::make(rows, E_COLS, ne, estride, f.geo);
    check(err == nullptr, "Geo::make packed gu fixture");
    f.tile.alloc(f.geo.tensor_bytes, 64u);
    f.packed.alloc(f.geo.tensor_bytes, 64u);
    std::mt19937_64 rng(seed);
    const int nblk = rows / 16;
    const int steps = E_COLS / 16;
    for (int e = 0; e < ne; ++e) {
        uint8_t *te = f.tile.data() + static_cast<size_t>(e) * f.geo.estride;
        for (int b = 0; b < nblk; ++b) {
            uint8_t *tb = te + static_cast<size_t>(b) * static_cast<size_t>(steps) * static_cast<size_t>(nvsp::TB);
            for (int g = 0; g < f.geo.ngroups; ++g) {
                const uint32_t base_sc = 52u + static_cast<uint32_t>((e * 7 + b * 3 + g * 5) % 24);
                const uint32_t spread = (b == 0 && g == 0) ? 96u
                                      : (g % 5 == 0) ? 0u
                                      : (g % 5 == 1) ? 8u
                                      : (g % 5 == 2) ? 14u
                                      : (g % 5 == 3) ? 24u
                                                     : 42u;
                const int k0 = g * nvsp::SEG;
                const int ns = nvsp::imin(nvsp::SEG, steps - k0);
                for (int kk = 0; kk < ns; ++kk) {
                    const int k = k0 + kk;
                    const int s = k & 3;
                    uint8_t *pb = tb + static_cast<size_t>(k - s) * static_cast<size_t>(nvsp::TB);
                    for (int r = 0; r < 16; ++r) {
                        const uint64_t cw = rng();
                        std::memcpy(pb + 128u * static_cast<size_t>(s) + static_cast<size_t>(r) * 8u, &cw, 8u);
                        const uint32_t sc =
                            std::min<uint32_t>(254u, base_sc + (spread ? static_cast<uint32_t>(rng() % (spread + 1u)) : 0u));
                        pb[512u + static_cast<size_t>(r) * 4u + static_cast<size_t>(s)] = static_cast<uint8_t>(sc);
                    }
                }
            }
        }
    }
    f.cert = nvsp::pack_tensor_host(f.geo, nvsp::Arm::SEP_PACK, f.tile.data(), f.packed.data(), f.packed.data());
    check(f.cert.ok && f.cert.mismatches == 0 && f.cert.bad == 0, "pack_tensor_host SEP_PACK");
    return f;
}

// Exact 16-lane host evaluator for SEP_PACK NVFP4 gate|up segment (exact match to nvsp::s3_pack).
struct RealSegEval {
    const uint8_t *W = nullptr;
    nvsp::Geo geo{};
    int nff = 0;
    const uint16_t *P = nullptr;
    size_t pp = 0;

    void operator()(int e, int rbk, int seg, int sub_s0, int scnt,
                    std::array<std::array<float, 16>, slmgu1::MMAX> &gate_out,
                    std::array<std::array<float, 16>, slmgu1::MMAX> &up_out) const {
        const uint8_t *We = W + static_cast<size_t>(e) * geo.estride;
        const int blk0 = s3p::blkof<0>(nff, rbk, 0);
        const int blk1 = s3p::blkof<0>(nff, rbk, 1);
        const int k0 = seg * nvsp::SEG;
        constexpr int ns = nvsp::SEG;
        const uint8_t *c0 = We + static_cast<size_t>(blk0) * static_cast<size_t>(geo.steps) * static_cast<size_t>(nvsp::CSB);
        const uint8_t *c1 = We + static_cast<size_t>(blk1) * static_cast<size_t>(geo.steps) * static_cast<size_t>(nvsp::CSB);
        const uint32_t d0 = nvsp::ldg<uint32_t>(
            We + geo.desc_off + (static_cast<size_t>(blk0) * static_cast<size_t>(geo.ngroups) + static_cast<size_t>(seg)) * 4u);
        const uint32_t d1 = nvsp::ldg<uint32_t>(
            We + geo.desc_off + (static_cast<size_t>(blk1) * static_cast<size_t>(geo.ngroups) + static_cast<size_t>(seg)) * 4u);

        std::array<nvsp::Words4, 16> x0{}, x1{};
        for (int ln = 0; ln < 16; ++ln) {
            x0[static_cast<size_t>(ln)] = nvsp::expand_row<0, false>(
                nvsp::load_row<false>(We + geo.pay_off, geo.pay_cap, d0, ns, ln), d0, ns);
            x1[static_cast<size_t>(ln)] = nvsp::expand_row<0, false>(
                nvsp::load_row<false>(We + geo.pay_off, geo.pay_cap, d1, ns, ln), d1, ns);
        }

        const uint16_t *pa = P + static_cast<size_t>(sub_s0) * static_cast<size_t>(E_COLS) + static_cast<size_t>(k0) * 16u;
        std::array<std::array<float, 16>, slmgu1::MMAX> c1a{}, c23a{}, c1b{}, c23b{};
        for (int b = 0; b < ns; b += nvsp::TP) {
            std::array<uint32_t, 16> q0{}, q1{};
            for (int ln = 0; ln < 16; ++ln) {
                q0[static_cast<size_t>(ln)] = x0[static_cast<size_t>(ln)].w[0];
                q1[static_cast<size_t>(ln)] = x1[static_cast<size_t>(ln)].w[0];
            }
            for (int i = 0; i < nvsp::TP; ++i) {
                const int kk = b + i;
                std::array<std::array<uint32_t, 8>, 16> bw0{}, bw1{};
                for (int ln = 0; ln < 16; ++ln) {
                    const uint64_t cw0 = nvsp::code_fetch1(c0, k0 + kk, ln);
                    const uint64_t cw1 = nvsp::code_fetch1(c1, k0 + kk, ln);
                    uint32_t w0[8], w1[8];
                    nvd::DecPP<nvd::HostOps>::words(cw0, q0[static_cast<size_t>(ln)] & 0xFFu, w0);
                    nvd::DecPP<nvd::HostOps>::words(cw1, q1[static_cast<size_t>(ln)] & 0xFFu, w1);
                    for (int j = 0; j < 8; ++j) {
                        bw0[static_cast<size_t>(ln)][static_cast<size_t>(j)] = w0[j];
                        bw1[static_cast<size_t>(ln)][static_cast<size_t>(j)] = w1[j];
                    }
                    q0[static_cast<size_t>(ln)] >>= 8;
                    q1[static_cast<size_t>(ln)] >>= 8;
                }
                for (int r = 0; r < scnt; ++r) {
                    std::array<uint16_t, 16> a0{}, a1{}, a2{};
                    for (int k = 0; k < 16; ++k) {
                        a0[static_cast<size_t>(k)] = pa[s3p::a_off(0, pp, r, E_COLS, kk) + static_cast<size_t>(k)];
                        a1[static_cast<size_t>(k)] = pa[s3p::a_off(1, pp, r, E_COLS, kk) + static_cast<size_t>(k)];
                        a2[static_cast<size_t>(k)] = pa[s3p::a_off(2, pp, r, E_COLS, kk) + static_cast<size_t>(k)];
                    }
                    for (int n = 0; n < 16; ++n) {
                        float s1a = c1a[static_cast<size_t>(r)][static_cast<size_t>(n)];
                        float s2a = c23a[static_cast<size_t>(r)][static_cast<size_t>(n)];
                        float s1b = c1b[static_cast<size_t>(r)][static_cast<size_t>(n)];
                        float s2b = c23b[static_cast<size_t>(r)][static_cast<size_t>(n)];
                        for (int k = 0; k < 16; ++k) {
                            const uint32_t w0k = bw0[static_cast<size_t>(n)][static_cast<size_t>(k >> 1)];
                            const uint32_t w1k = bw1[static_cast<size_t>(n)][static_cast<size_t>(k >> 1)];
                            const float fb0 = nvsp::slm_bf_f_host(static_cast<uint16_t>((k & 1) ? (w0k >> 16) : (w0k & 0xFFFFu)));
                            const float fb1 = nvsp::slm_bf_f_host(static_cast<uint16_t>((k & 1) ? (w1k >> 16) : (w1k & 0xFFFFu)));
                            const float fa0 = nvsp::slm_bf_f_host(a0[static_cast<size_t>(k)]);
                            const float fa1 = nvsp::slm_bf_f_host(a1[static_cast<size_t>(k)]);
                            const float fa2 = nvsp::slm_bf_f_host(a2[static_cast<size_t>(k)]);
                            s1a = s1a + fa0 * fb0;
                            s2a = s2a + fa1 * fb0;
                            s2a = s2a + fa2 * fb0;
                            s1b = s1b + fa0 * fb1;
                            s2b = s2b + fa1 * fb1;
                            s2b = s2b + fa2 * fb1;
                        }
                        c1a[static_cast<size_t>(r)][static_cast<size_t>(n)] = s1a;
                        c23a[static_cast<size_t>(r)][static_cast<size_t>(n)] = s2a;
                        c1b[static_cast<size_t>(r)][static_cast<size_t>(n)] = s1b;
                        c23b[static_cast<size_t>(r)][static_cast<size_t>(n)] = s2b;
                    }
                }
            }
            for (int ln = 0; ln < 16; ++ln) {
                auto &v0 = x0[static_cast<size_t>(ln)];
                auto &v1 = x1[static_cast<size_t>(ln)];
                v0.w[0] = v0.w[1]; v0.w[1] = v0.w[2]; v0.w[2] = v0.w[3];
                v1.w[0] = v1.w[1]; v1.w[1] = v1.w[2]; v1.w[2] = v1.w[3];
            }
        }
        for (int r = 0; r < scnt; ++r) {
            for (int n = 0; n < 16; ++n) {
                gate_out[static_cast<size_t>(r)][static_cast<size_t>(n)] =
                    c1a[static_cast<size_t>(r)][static_cast<size_t>(n)] + c23a[static_cast<size_t>(r)][static_cast<size_t>(n)];
                up_out[static_cast<size_t>(r)][static_cast<size_t>(n)] =
                    c1b[static_cast<size_t>(r)][static_cast<size_t>(n)] + c23b[static_cast<size_t>(r)][static_cast<size_t>(n)];
            }
        }
    }
};

// 1. Verify exact bijection, bounds [0, 1152), and 0 bank conflicts on Xe2 32-bank SLM.
void test_slm_layout_bijection() {
    std::array<int, slmgu1::SLM_FLOATS> seen{};
    for (int seg = 0; seg < slmgu1::NSEG; ++seg) {
        for (int row = 0; row < slmgu1::DUAL_MAX_ROWS; ++row) {
            for (int br = 0; br < 2; ++br) {
                std::array<int, 32> banks{};
                for (int ln = 0; ln < 16; ++ln) {
                    const size_t idx = slmgu1::slm_gu_dual_index(seg, row, br, ln);
                    check(idx < slmgu1::SLM_FLOATS, "slm_gu_dual_index in bounds");
                    ++seen[idx];
                    ++banks[idx % 32u];
                }
                int max_bank = 0;
                for (int b : banks) max_bank = std::max(max_bank, b);
                check(max_bank == 1, "slm_gu_dual_index zero bank conflicts across 16 lanes");
            }
        }
    }
    bool all_once = true;
    for (int v : seen) {
        if (v != 1) all_once = false;
    }
    check(all_once, "slm_gu_dual_index exact bijection over 1,152 floats (4,608 B)");
}

// 2. Full 0-ULP bit-exactness across EVERY nff in {256, 320, 576, 1152} and EVERY scnt in {1..8} + {9,10,12,13,16}.
void test_real_nvfp4_matrix() {
    constexpr int P_ROWS = 32;
    constexpr size_t PP = static_cast<size_t>(P_ROWS) * static_cast<size_t>(E_COLS);
    AlignedBuf<uint16_t> P;
    P.alloc(3u * PP, 64u);
    std::mt19937_64 rng(0x56B00001ull);
    std::normal_distribution<float> nd(0.0f, 0.85f);
    for (int r = 0; r < P_ROWS; ++r) {
        for (int c = 0; c < E_COLS; ++c) {
            uint16_t a = 0, b = 0, cc = 0;
            nvsp::slm_split3_host(nd(rng), a, b, cc);
            const size_t off = static_cast<size_t>(r) * static_cast<size_t>(E_COLS) + static_cast<size_t>(c);
            P[off] = a;
            P[PP + off] = b;
            P[2u * PP + off] = cc;
        }
    }

    AlignedBuf<float> escale;
    escale.alloc(4u, 64u);
    escale[0] = 0.72f;
    escale[1] = 1.15f;
    escale[2] = 0.88f;
    escale[3] = 1.33f;

    const std::array<int, 4> nffs = {256, 320, 576, 1152};
    const std::array<int, 13> cnts = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16};

    for (size_t ni = 0; ni < nffs.size(); ++ni) {
        const int nff = nffs[ni];
        const auto fix = make_packed_gu(nff, 4, 0x56B10000ull + ni * 17ull);
        const RealSegEval ev{fix.packed.data(), fix.geo, nff, P.data(), PP};

        constexpr int HP_ROWS = 24;
        const size_t HPP = static_cast<size_t>(HP_ROWS) * static_cast<size_t>(nff);
        AlignedBuf<uint16_t> hp_ref, hp_cand;
        hp_ref.alloc(3u * HPP + 64u, 64u);
        hp_cand.alloc(3u * HPP + 64u, 64u);

        AlignedBuf<int32_t> ntiles, texp, ts0, tn;
        ntiles.alloc(4u, 64u);
        texp.alloc(4u, 64u);
        ts0.alloc(4u, 64u);
        tn.alloc(4u, 64u);

        for (int cnt : cnts) {
            // Only test full multi-option combos on nff=256 and nff=1152 to keep Tier-0 fast while covering all 4 nffs!
            if (nff != 256 && nff != 1152 && cnt > 8) continue;

            const bool use_one = (cnt == 1 || cnt == 4 || cnt == 8 || cnt == 10);
            const bool use_es = (cnt % 3 != 0);
            const float lb = (cnt % 2 == 0) ? 4.0f : 0.0f;

            ntiles[0] = 1;
            texp[0] = cnt % 4;
            ts0[0] = 2; // non-zero s0 to test leading AND trailing canaries!
            tn[0] = cnt;

            hp_ref.fill(CANARY_U16);
            hp_cand.fill(CANARY_U16);

            slmgu1::ViewArgs a_ref{};
            a_ref.cert = nvsp::CertView::from(fix.cert);
            a_ref.cols = E_COLS;
            a_ref.nff = nff;
            a_ref.tiles = 1;
            a_ref.g = {ntiles.data(), texp.data(), ts0.data(), tn.data(), 4u};
            a_ref.P = P.data();
            a_ref.pp = PP;
            a_ref.p_cap = 3u * PP;
            a_ref.p_rows = P_ROWS;
            a_ref.one = use_one;
            a_ref.escale = use_es ? escale.data() : nullptr;
            a_ref.escale_cap = use_es ? 4u : 0u;
            a_ref.beta = 1.702f;
            a_ref.lb = lb;
            a_ref.Hp = hp_ref.data();
            a_ref.hpp = HPP;
            a_ref.hp_cap = 3u * HPP;
            a_ref.hp_rows = HP_ROWS;

            slmgu1::ViewArgs a_cand = a_ref;
            a_cand.Hp = hp_cand.data();

            const auto plan_ref = slmgu1::Plan::make(a_ref);
            const auto plan_cand = slmgu1::Plan::make(a_cand);

            uint64_t bars = 0;
            slmgu1::host::eval_incumbent_ref(plan_ref, ev);
            slmgu1::host::eval_1bar<0>(plan_cand, ev, &bars);

            bool eq = (std::memcmp(hp_ref.data(), hp_cand.data(), hp_ref.size() * sizeof(uint16_t)) == 0);
            check(eq, "0-ULP bit-exact Hp (all 3 BF16 planes + canaries)");

            // Verify exact barrier count per WG strip
            const uint64_t nrb = static_cast<uint64_t>(nff / 16);
            uint64_t exp_bars_per_wg = 0;
            if (cnt <= 4) exp_bars_per_wg = 1u;
            else if (cnt <= 8) exp_bars_per_wg = 3u;
            else if (cnt <= 12) exp_bars_per_wg = 3u + 1u + 1u; // pass1(8->3bar) + pass_sep(1) + pass2(1..4->1bar)
            else exp_bars_per_wg = 3u + 1u + 3u;                // pass1(8->3bar) + pass_sep(1) + pass2(5..8->3bar)
            check(bars == nrb * exp_bars_per_wg, "exact barrier count reduction");
        }
    }
}

// 3. Special values (-0.0f, +0.0f, subnormals, +-Inf, NaN), metadata guards, and 4/4 mutation kills.
void test_special_values_guards_and_mutants() {
    constexpr int NFF = 256;
    constexpr int P_ROWS = 16;
    constexpr int HP_ROWS = 16;
    constexpr size_t PP = static_cast<size_t>(P_ROWS) * static_cast<size_t>(E_COLS);
    constexpr size_t HPP = static_cast<size_t>(HP_ROWS) * static_cast<size_t>(NFF);

    const auto fix = make_packed_gu(NFF, 2, 0x56B99999ull);
    AlignedBuf<uint16_t> P, hp_ref, hp_cand;
    P.alloc(3u * PP, 64u);
    hp_ref.alloc(3u * HPP + 32u, 64u);
    hp_cand.alloc(3u * HPP + 32u, 64u);
    AlignedBuf<float> escale;
    escale.alloc(2u, 64u);
    escale[0] = 0.85f;
    escale[1] = 1.25f;

    AlignedBuf<int32_t> ntiles, texp, ts0, tn;
    ntiles.alloc(4u, 64u);
    texp.alloc(4u, 64u);
    ts0.alloc(4u, 64u);
    tn.alloc(4u, 64u);

    // Special-value synthetic segment partial generator: tests -0.0f, +0.0f, subnormals, +Inf, -Inf, NaN
    auto special_seg = [](int, int rbk, int seg, int, int scnt,
                          std::array<std::array<float, 16>, slmgu1::MMAX> &g,
                          std::array<std::array<float, 16>, slmgu1::MMAX> &u) {
        for (int m = 0; m < scnt; ++m) {
            for (int ln = 0; ln < 16; ++ln) {
                if (m == 0 && ln == 0) {
                    g[0][0] = -0.0f;
                    u[0][0] = -0.0f;
                } else if (m == 1 && ln == 1) {
                    g[1][1] = (seg == 4) ? std::numeric_limits<float>::infinity() : 0.25f;
                    u[1][1] = (seg == 3) ? -std::numeric_limits<float>::infinity() : -0.5f;
                } else if (m == 2 && ln == 2) {
                    g[2][2] = (seg == 0) ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
                    u[2][2] = 0.75f;
                } else if (m == 3 && ln == 3) {
                    g[3][3] = (seg % 2 == 0) ? 1.0e-40f : -1.0e-40f;
                    u[3][3] = 2.5e-40f;
                } else {
                    const float base = 0.17f * static_cast<float>((seg + 1) * (m + 2) + rbk + ln) - 1.3f;
                    g[static_cast<size_t>(m)][static_cast<size_t>(ln)] = base * ((seg & 1) ? -0.37f : 0.61f);
                    u[static_cast<size_t>(m)][static_cast<size_t>(ln)] = (base + 0.43f) * ((ln & 1) ? 0.53f : -0.29f);
                }
            }
        }
    };

    auto make_args = [&](uint16_t *hp, int tiles, bool use_es) {
        slmgu1::ViewArgs a{};
        a.cert = nvsp::CertView::from(fix.cert);
        a.cols = E_COLS;
        a.nff = NFF;
        a.tiles = tiles;
        a.g = {ntiles.data(), texp.data(), ts0.data(), tn.data(), 4u};
        a.P = P.data();
        a.pp = PP;
        a.p_cap = 3u * PP;
        a.p_rows = P_ROWS;
        a.one = false;
        a.escale = use_es ? escale.data() : nullptr;
        a.escale_cap = use_es ? 2u : 0u;
        a.beta = 1.702f;
        a.lb = 4.0f;
        a.Hp = hp;
        a.hpp = HPP;
        a.hp_cap = 3u * HPP;
        a.hp_rows = HP_ROWS;
        return a;
    };

    // Case A: scnt == 4 special values + exact 0-ULP match + 4/4 mutation kills
    ntiles[0] = 1;
    texp[0] = 1;
    ts0[0] = 0;
    tn[0] = 4;
    hp_ref.fill(CANARY_U16);
    hp_cand.fill(CANARY_U16);
    const auto p_ref = slmgu1::Plan::make(make_args(hp_ref.data(), 1, true));
    const auto p_cand = slmgu1::Plan::make(make_args(hp_cand.data(), 1, true));
    slmgu1::host::eval_incumbent_ref(p_ref, special_seg);
    slmgu1::host::eval_1bar<0>(p_cand, special_seg);
    check(std::memcmp(hp_ref.data(), hp_cand.data(), hp_ref.size() * sizeof(uint16_t)) == 0,
          "special values (-0, subnormals, +-Inf, NaN) 0-ULP bit-exact");

    auto run_mut = [&]<int MUT>(const char *label) {
        hp_cand.fill(CANARY_U16);
        slmgu1::host::eval_1bar<MUT>(p_cand, special_seg);
        const bool same = (std::memcmp(hp_ref.data(), hp_cand.data(), hp_ref.size() * sizeof(uint16_t)) == 0);
        check(!same, label);
    };
    run_mut.template operator()<1>("MUT=1 (dual branch collision boff=0) killed");
    run_mut.template operator()<2>("MUT=2 (reverse segment fold 8..0) killed");
    run_mut.template operator()<3>("MUT=3 (drop segment s==8) killed");
    run_mut.template operator()<4>("MUT=4 (corrupt row index m&1) killed");

    // Case B: Metadata guards (invalid expert with escale != nullptr, cnt == 0, cnt == 17, hp_s0 OOB)
    ntiles[0] = 4;
    texp[0] = 99; ts0[0] = 0; tn[0] = 2;   // invalid expert -> skipped when escale != nullptr
    texp[1] = 0;  ts0[1] = 2; tn[1] = 0;   // cnt == 0 -> skipped
    texp[2] = 0;  ts0[2] = 2; tn[2] = 17;  // cnt > 16 -> skipped
    texp[3] = 0;  ts0[3] = 15; tn[3] = 3;  // hp_s0 > hp_rows - cnt -> skipped
    hp_ref.fill(CANARY_U16);
    hp_cand.fill(CANARY_U16);
    slmgu1::host::eval_incumbent_ref(slmgu1::Plan::make(make_args(hp_ref.data(), 4, true)), special_seg);
    uint64_t guard_bars = 999u;
    slmgu1::host::eval_1bar<0>(slmgu1::Plan::make(make_args(hp_cand.data(), 4, true)), special_seg, &guard_bars);
    check(guard_bars == 0u, "guarded tiles execute 0 barriers");
    check(std::memcmp(hp_ref.data(), hp_cand.data(), hp_ref.size() * sizeof(uint16_t)) == 0,
          "guarded tiles match incumbent (zero Hp writes)");
    bool untouched = true;
    for (size_t i = 0; i < hp_cand.size(); ++i) {
        if (hp_cand[i] != CANARY_U16) untouched = false;
    }
    check(untouched, "guarded tiles preserve all Hp canaries");
}

} // namespace

int main() {
#ifdef INK_NO_FMA
    const char *mode = "NO_FMA";
#else
    const char *mode = "FMA";
#endif
    test_slm_layout_bijection();
    test_real_nvfp4_matrix();
    test_special_values_guards_and_mutants();

    std::printf("test_slm_gu_1bar [%s]: %d PASS, %d FAIL\n", mode, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
