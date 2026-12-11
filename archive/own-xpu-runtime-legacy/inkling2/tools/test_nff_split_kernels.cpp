// test_nff_split_kernels.cpp: Pure-host C++20 ASan+UBSan Tier-0 verification suite for Mega-Win #54 Track A
// (n_ff-Split Row/Col-Parallel MoE TP kernels & plans: NVSP ns=4, XSmall3SlmDn<NSEG>, XSmallQSlmDn<F,NSEG>,
// TP2LocalCombineSegK<NSEG>, all_experts [0,128), and 0-ULP M=1 == M=2..8 == Prefill parity).
//
// Compile & run in BOTH FMA and -DINK_NO_FMA modes:
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -pthread tools/test_nff_split_kernels.cpp -o /tmp/test_nff_split_kernels && /tmp/test_nff_split_kernels
//   g++ -std=c++20 -O2 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all
//       -Wall -Wextra -Werror -pthread -DINK_NO_FMA tools/test_nff_split_kernels.cpp -o /tmp/test_nff_split_kernels_nf && /tmp/test_nff_split_kernels_nf

#include "../src/nff_split_plan.hpp"

#define INK_NVSP_EXT_HOST_ONLY 1
#include "../src/xmx_nvfp4_scale_pack_ext.hpp"
#undef INK_NVSP_EXT_HOST_ONLY

#define INK_NVSP_HOST_ONLY 1
#include "../src/xmx_nvfp4_slm.hpp"
#undef INK_NVSP_HOST_ONLY

#define INK_XQS_HOST_ONLY 1
#include "../src/xmx_q_slm.hpp"
#undef INK_XQS_HOST_ONLY

#define INK_TP2M_HOST_ONLY 1
#include "../src/tp2_moe.hpp"
#undef INK_TP2M_HOST_ONLY

// Strict zero macro leakage check across all Track A headers
#if defined(INK_NVSP_UNROLL) || defined(INK_NVSP_NOUNROLL) || defined(INK_NVSP_SLM_UNROLL) || \
    defined(INK_NVSP_EXT_UNROLL) || defined(INK_NVSP_EXT_OWNS_NVSP_HOST) || defined(INK_NVSP_EXT_OWNS_NVSP_ISA) || \
    defined(INK_NVSP_EXT_OWNS_PP2_HOST) || defined(INK_PROD2_PPAIR_HOST_ONLY) || \
    defined(INK_XQS_UNROLL) || defined(INK_TP2M_SET_RGO_HOST_ONLY) || defined(INK_ROUTE_GRP_HOST_ONLY)
#error "Macro leaked from Track A Win #54 headers"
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
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace nvsp = ink::nvsp;
namespace xqs = ink::xqs;
namespace tp2m = ink::tp2m;
namespace nffsp = ink::nffsp;

uint64_t g_checks = 0, g_fails = 0, g_digest = 14695981039346656037ull;

void check(bool cond, const char *what) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void mix_u32(uint32_t v) noexcept {
    g_digest ^= static_cast<uint64_t>(v);
    g_digest *= 1099511628211ull;
}

template <class Fn>
void expect_throw(Fn &&fn, const char *what) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, what);
}

template <class T>
struct AlignedBuf {
    T *p = nullptr;
    size_t n = 0;
    size_t al = 64;
    AlignedBuf() = default;
    ~AlignedBuf() { clear(); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf &operator=(const AlignedBuf &) = delete;
    AlignedBuf(AlignedBuf &&o) noexcept : p(o.p), n(o.n), al(o.al) { o.p = nullptr; o.n = 0; }
    AlignedBuf &operator=(AlignedBuf &&o) noexcept {
        if (this != &o) {
            clear();
            p = o.p; n = o.n; al = o.al;
            o.p = nullptr; o.n = 0;
        }
        return *this;
    }
    void clear() {
        if (p) ::operator delete(p, std::align_val_t{al});
        p = nullptr;
        n = 0;
    }
    void alloc(size_t count, size_t align = 64) {
        clear();
        n = count;
        al = align;
        p = static_cast<T *>(::operator new(std::max<size_t>(1u, count) * sizeof(T), std::align_val_t{align}));
        std::memset(p, 0, count * sizeof(T));
    }
    T *data() noexcept { return p; }
    const T *data() const noexcept { return p; }
    size_t size() const noexcept { return n; }
};

inline float u2f(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline uint32_t f2u(float f) noexcept { return std::bit_cast<uint32_t>(f); }

// Exact FP4 E2M1 table & UE4M3 scale helper matching xmx_nvfp4_dec.hpp / test_xsmall3_slm.cpp
inline float fp4_val(uint32_t nib) noexcept {
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return lut[nib & 15u];
}
inline float ue4m3_host(uint8_t s) noexcept {
    const int e = (s >> 3) & 15;
    const int m = s & 7;
    if (e == 0) return std::ldexp(static_cast<float>(m), -9);
    return std::ldexp(static_cast<float>(8 + m), e - 10);
}
inline uint16_t bf_rn(float f) noexcept { return nvsp::slm_bf_rn_host(f); }
inline float bf_f(uint16_t b) noexcept { return nvsp::slm_bf_f_host(b); }

// Exact host model of bf16 x bf16 -> fp32 DPAS (k=16) with NVFP4 weights (code64 + ue4m3 scale byte).
inline float dpas16_nvfp4_host(const uint16_t *a_row, uint64_t cw, uint8_t sc, float acc) noexcept {
    const float sf = ue4m3_host(sc);
    float sum = acc;
    for (int k = 0; k < 16; ++k) {
        const float w = fp4_val(static_cast<uint32_t>((cw >> (4 * k)) & 0xFu)) * sf;
        const float bw = bf_f(bf_rn(w));
        const float av = bf_f(a_row[k]);
        sum = std::fma(av, bw, sum);
    }
    return sum;
}

// Fill realistic NVFP4 canonical SOA-4 tile tensor (matching xm::fetch4t / nvsp::inc_fetch1:
// 4-step pass pb = blk + (k - s)*TB -> codes at pb + 128*s + 8*r, scales at pb + 512 + 4*r + s)
// with mixed clustered & wide scales so ALL widths {0, 4, 5, 6, 8} are hit (including on ns == 4 tail groups!).
void fill_nvfp4_tiles(uint8_t *dst, const nvsp::Geo &geo, uint64_t seed) {
    std::mt19937_64 rng(seed);
    for (int e = 0; e < geo.ne; ++e) {
        uint8_t *te = dst + static_cast<size_t>(e) * geo.estride;
        for (int b = 0; b < geo.nblk; ++b) {
            uint8_t *blk = te + static_cast<size_t>(b) * static_cast<size_t>(geo.steps) * nvsp::TB;
            for (int g = 0; g < geo.ngroups; ++g) {
                const int k0 = g * nvsp::SEG;
                const int ns = nvsp::imin(nvsp::SEG, geo.steps - k0);
                // Force every group width tier across blocks: 0 (const), 4 (span<=15), 5/6 (span 16..63), 8 (wide)
                const int tier = (b + e + g) % 5;
                const uint8_t base = static_cast<uint8_t>(0x30u + ((b * 7 + g * 13 + e * 5) & 0x3Fu));
                const uint8_t span = (tier == 0) ? 0u : (tier == 1) ? 11u : (tier == 2) ? 25u : (tier == 3) ? 55u : 90u;
                for (int i = 0; i < ns; ++i) {
                    const int k = k0 + i;
                    const int s = k & (nvsp::TP - 1);
                    uint8_t *pb = blk + static_cast<size_t>(k - s) * nvsp::TB;
                    for (int r = 0; r < 16; ++r) {
                        const uint64_t cw = rng();
                        std::memcpy(pb + static_cast<size_t>(s) * 128u + static_cast<size_t>(r) * 8u, &cw, 8);
                        const uint8_t off = (span == 0u) ? 0u : static_cast<uint8_t>(rng() % (span + 1u));
                        const uint8_t sc = static_cast<uint8_t>(std::min<int>(126, static_cast<int>(base) + static_cast<int>(off)));
                        pb[512 + 4 * r + s] = sc;
                    }
                }
            }
        }
    }
}

struct PackedFixture {
    nvsp::Geo geo{};
    AlignedBuf<uint8_t> tile;
    AlignedBuf<uint8_t> pack;
    nvsp::Cert cert_pack;
};

PackedFixture make_nvfp4_fixture(int rows, int cols, int ne, uint64_t seed) {
    PackedFixture f;
    const size_t es = static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 16) * static_cast<size_t>(nvsp::TB);
    const char *err = nvsp::Geo::make(rows, cols, ne, es, f.geo);
    check(err == nullptr, "Geo::make fixture");
    f.tile.alloc(f.geo.tensor_bytes, 64);
    f.pack.alloc(f.geo.tensor_bytes, 64);
    fill_nvfp4_tiles(f.tile.data(), f.geo, seed);
    f.cert_pack = nvsp::pack_tensor_host(f.geo, nvsp::Arm::SEP_PACK, f.tile.data(), f.pack.data(), f.pack.data());
    check(f.cert_pack.ok, "pack_tensor_host SEP_PACK ok");
    return f;
}

// ---- Suite 1: NVSP ns=4 lossless codec + Geo::make fail-closed invariants --------------------------------------

void test_suite1_nvsp_ns4_codec() {
    // Width rules for ns=4 vs ns=8/16
    check(nvsp::width_ok_ns(0, 4) && nvsp::width_ok_ns(4, 4) && !nvsp::width_ok_ns(5, 4) &&
              nvsp::width_ok_ns(6, 4) && nvsp::width_ok_ns(8, 4),
          "NVSP ns=4 allows exactly w in {0, 4, 6, 8} and rejects w=5");
    check(nvsp::width_ok_ns(5, 8) && nvsp::width_ok_ns(5, 16),
          "NVSP ns=8/16 still allow w=5");
    check(nvsp::width_for_ns(0, 4) == 0 && nvsp::width_for_ns(15, 4) == 4 &&
              nvsp::width_for_ns(16, 4) == 6 && nvsp::width_for_ns(31, 4) == 6 &&
              nvsp::width_for_ns(63, 4) == 6 && nvsp::width_for_ns(64, 4) == 8,
          "NVSP width_for_ns promotes span 16..31 to w=6 for ns=4");
    check(nvsp::width_for_ns(16, 8) == 5 && nvsp::width_for_ns(31, 16) == 5,
          "NVSP width_for_ns keeps w=5 for ns=8 and ns=16");
    check(nvsp::group_bytes(0, 4) == 0u && nvsp::group_bytes(4, 4) == 32u &&
              nvsp::group_bytes(6, 4) == 48u && nvsp::group_bytes(8, 4) == 64u,
          "NVSP group_bytes(w, 4) exact 16B-aligned sizes {0, 32, 48, 64}");

    // Exhaustive roundtrip of write_row/encode_row -> load_row -> expand_row across all ns=4 widths {0, 4, 6, 8}
    std::mt19937 rng(54001u);
    const std::array<uint32_t, 4> ws = {0u, 4u, 6u, 8u};
    const std::array<int, 4> max_d = {0, 15, 63, 255};
    for (size_t wi = 0; wi < ws.size(); ++wi) {
        const uint32_t w = ws[wi];
        const size_t gb = nvsp::group_bytes(w, 4);
        std::vector<uint8_t> pay(std::max<size_t>(gb, 64u), 0xCDu);
        uint8_t expected[16][4]{};
        const uint8_t base = (w == 8u) ? 0u : static_cast<uint8_t>(10 + wi * 20);
        const uint32_t d = nvsp::desc_make(base, w, 0u);
        for (int r = 0; r < 16; ++r) {
            uint8_t res[16]{};
            for (int k = 0; k < 4; ++k) {
                const int delta = (max_d[wi] == 0) ? 0 : static_cast<int>(rng() % (max_d[wi] + 1));
                const int val = (w == 8u) ? static_cast<int>(rng() & 0xFFu)
                                          : std::min(255, static_cast<int>(base) + delta);
                res[k] = static_cast<uint8_t>(val - static_cast<int>(base));
                expected[r][k] = static_cast<uint8_t>(val);
            }
            if (gb > 0) nvsp::write_row(pay.data(), d, 4, r, res);
        }
        bool row_ok = true;
        for (int r = 0; r < 16; ++r) {
            const nvsp::RowWords rw = nvsp::load_row(pay.data(), pay.size(), d, 4, r);
            const nvsp::Words4 ex = nvsp::expand_row(rw, d, 4);
            for (int k = 0; k < 4; ++k) {
                const uint8_t got = static_cast<uint8_t>((ex.w[0] >> (8 * k)) & 0xFFu);
                if (got != expected[r][k]) row_ok = false;
                mix_u32(got);
            }
            // Unused pass words 1..3 must equal splat4(base)
            const uint32_t exp_pad = static_cast<uint32_t>(base) * 0x01010101u;
            if (ex.w[1] != exp_pad || ex.w[2] != exp_pad || ex.w[3] != exp_pad) row_ok = false;
        }
        check(row_ok, "NVSP ns=4 write_row/load_row/expand_row exact roundtrip");
    }

    // Geo::make accept/reject matrix (rows = 128 so even cols = 64 has 512 B scale area >= PAY_SLACK 256 B)
    for (const int cols : {64, 128, 256, 320, 384, 512, 576, 640, 768, 1088, 1152, 2304}) {
        nvsp::Geo g{};
        const size_t es = 8u * static_cast<size_t>(cols / 16) * nvsp::TB;
        const char *err = nvsp::Geo::make(128, cols, 2, es, g);
        check(err == nullptr && g.cols == cols, "NVSP Geo::make accepts valid align=64 cols");
    }
    for (const int bad_cols : {0, 16, 32, 48, 80, 96, 192, 448, 704, 1216}) {
        nvsp::Geo g{};
        const size_t es = 8u * static_cast<size_t>(std::max(16, bad_cols) / 16) * nvsp::TB;
        const char *err = nvsp::Geo::make(128, bad_cols, 2, es, g);
        check(err != nullptr, "NVSP Geo::make fail-closed rejects bad/ns=12 cols");
    }

    // Full pack_tensor_host + certify_expert across all Win #54 nff_loc shapes + corrupted w=5 detection
    for (const int nff_loc : {256, 320, 576, 1152}) {
        auto f_dn = make_nvfp4_fixture(64, nff_loc, 4, 0x54100u + static_cast<uint64_t>(nff_loc));
        check(f_dn.cert_pack.mismatches == 0 && f_dn.cert_pack.bad == 0 && f_dn.cert_pack.experts == 4,
              "NVSP DN pack_tensor_host 0 mismatches for nff_loc");
        // Verify ns=4 tail group rejects corrupted w=5 in certify_expert
        if ((nff_loc / 16) % 16 == 4) {
            std::vector<uint8_t> corrupt(f_dn.geo.estride);
            std::memcpy(corrupt.data(), f_dn.pack.data(), f_dn.geo.estride);
            const int last_g = f_dn.geo.ngroups - 1;
            const size_t d_off = f_dn.geo.desc_off + static_cast<size_t>(last_g) * 4u;
            uint32_t d_orig = 0;
            std::memcpy(&d_orig, corrupt.data() + d_off, 4);
            const uint32_t d_bad = nvsp::desc_make(nvsp::desc_base(d_orig), 5u, nvsp::desc_off16(d_orig));
            std::memcpy(corrupt.data() + d_off, &d_bad, 4);
            const nvsp::ExpertCert ec = nvsp::certify_expert(f_dn.geo, nvsp::Arm::SEP_PACK, corrupt.data(), f_dn.tile.data());
            check(!ec.ok && ec.bad_desc > 0, "NVSP certify_expert catches illegal w=5 on ns=4 tail group");
        }
    }
}

// ---- Suite 2: NVSP Ext (gp_make/gp_rows_ns/gp_words_ns, Prod2PackStepper & unpack_block_scales_lane) for ns=4 --

void test_suite2_nvsp_ext_ns4() {
    // Verify gp_make / gp_rows_ns / gp_words_ns exact bounds & decoding on ns=4 across all widths {0, 4, 6, 8}
    {
        const uint32_t e0 = nvsp::gp_make(nvsp::desc_make(16, 0, 0), 4, 64);
        const uint32_t e4 = nvsp::gp_make(nvsp::desc_make(16, 4, 0), 4, 32);
        const uint32_t e4_short = nvsp::gp_make(nvsp::desc_make(16, 4, 0), 4, 31);
        const uint32_t e6 = nvsp::gp_make(nvsp::desc_make(16, 6, 0), 4, 48);
        const uint32_t e6_short = nvsp::gp_make(nvsp::desc_make(16, 6, 0), 4, 47);
        const uint32_t e8 = nvsp::gp_make(nvsp::desc_make(16, 8, 0), 4, 64);
        const uint32_t e8_short = nvsp::gp_make(nvsp::desc_make(16, 8, 0), 4, 63);
        check(!nvsp::gp_ok(e0) && nvsp::gp_base(e0) == 16u, "gp_make w=0 !ok");
        check(nvsp::gp_ok(e4) && !nvsp::gp_ok(e4_short) && nvsp::gp_width(e4) == 4u, "gp_make ns=4 w=4 exact 32B boundary");
        check(nvsp::gp_ok(e6) && !nvsp::gp_ok(e6_short) && nvsp::gp_width(e6) == 6u, "gp_make ns=4 w=6 exact 48B boundary");
        check(nvsp::gp_ok(e8) && !nvsp::gp_ok(e8_short) && nvsp::gp_width(e8) == 8u, "gp_make ns=4 w=8 exact 64B boundary");
    }

    for (const int cols : {64, 256, 320, 576, 1152}) {
        auto fx = make_nvfp4_fixture(128, cols, 2, 0x54200u + static_cast<uint64_t>(cols));
        const nvsp::Geo &geo = fx.geo;
        bool gp_ok_all = true;
        bool stepper_ok = true;
        bool unpack_ok = true;

        for (int e = 0; e < geo.ne; ++e) {
            const uint8_t *te = fx.tile.data() + static_cast<size_t>(e) * geo.estride;
            const uint8_t *pe = fx.pack.data() + static_cast<size_t>(e) * geo.estride;
            const uint8_t *pay = pe + geo.pay_off;

            for (int blk = 0; blk < geo.nblk; ++blk) {
                const uint8_t *dp = pe + geo.desc_off + static_cast<size_t>(blk * geo.ngroups) * 4u;

                // 1. gp_make + gp_rows_ns + gp_words_ns == load_row + expand_row + pack_chunk_scales4
                uint32_t el[16]{};
                for (int g = 0; g < geo.ngroups; ++g) {
                    const uint32_t d = nvsp::ldg<uint32_t>(dp + static_cast<size_t>(g) * 4u);
                    const int ns = geo.ns_of(g);
                    el[g] = nvsp::gp_make(d, ns, geo.pay_cap);
                    for (int ln = 0; ln < 16; ++ln) {
                        const nvsp::RowWords rw = nvsp::gp_rows_ns(pay, el[g], ns, ln);
                        const nvsp::RowWords ref_rw = nvsp::load_row(pay, geo.pay_cap, d, ns, ln);
                        if (rw.lo0 != ref_rw.lo0 || rw.lo1 != ref_rw.lo1 || rw.hi0 != ref_rw.hi0 || rw.hi1 != ref_rw.hi1)
                            gp_ok_all = false;
                        uint32_t pw[4]{};
                        nvsp::gp_words_ns<0, 4>(rw, el[g], ns, 0, pw);
                        const nvsp::Words4 ref_x = nvsp::expand_row(ref_rw, d, ns);
                        for (int kk = 0; kk < 4; ++kk) {
                            if (pw[kk] != nvsp::pack_chunk_scales4(ref_x, kk)) gp_ok_all = false;
                            mix_u32(pw[kk]);
                        }
                    }
                }

                // 2. unpack_block_scales_lane with trailing poison guard (proves ZERO OOB write on ns=4!)
                const size_t npass = static_cast<size_t>(geo.steps / nvsp::TP);
                const size_t blk_u32 = npass * 16u;
                constexpr size_t GUARD = 32u;
                std::vector<uint32_t> sc_out(blk_u32 + GUARD, 0xA5A5A5A5u);
                auto bc = [&](int g) -> uint32_t { return el[g]; };
                for (int ln = 0; ln < 16; ++ln) {
                    nvsp::unpack_block_scales_lane<0>(pay, geo.steps, geo.ngroups, ln, bc, sc_out.data());
                }
                for (int step = 0; step < geo.steps; ++step) {
                    const int pass = step >> 2;
                    const int bi = step & 3;
                    for (int ln = 0; ln < 16; ++ln) {
                        const uint32_t w = sc_out[static_cast<size_t>(pass) * 16u + static_cast<size_t>(ln)];
                        const uint8_t got = static_cast<uint8_t>((w >> (8 * bi)) & 0xFFu);
                        const uint8_t ref = static_cast<uint8_t>(
                            nvsp::inc_fetch1(te + static_cast<size_t>(blk) * geo.steps * nvsp::TB, step, ln).sc);
                        if (got != ref) unpack_ok = false;
                    }
                }
                for (size_t i = 0; i < GUARD; ++i) {
                    if (sc_out[blk_u32 + i] != 0xA5A5A5A5u) unpack_ok = false;
                }
            }

            // 3. Prod2PackStepper<4, 4, 4, 1> across all 16 sub-groups & all chunks (including ns=4 tail!)
            using Stp = nvsp::Prod2PackStepper<4, 4, 4, 1, 0>;
            const int nch = geo.steps / 4;
            for (int sgi = 0; sgi < 16; ++sgi) {
                std::vector<Stp> lanes;
                lanes.reserve(16);
                for (int ln = 0; ln < 16; ++ln) {
                    lanes.emplace_back(pe, geo.pay_off, geo.pay_cap, geo.desc_off, geo.ngroups, geo.steps, cols, 0, sgi, ln);
                }
                std::array<std::array<nvsp::LRaw, Stp::NU>, 16> raw{};
                for (int ln = 0; ln < 16; ++ln) lanes[ln].begin_lanes(raw[ln].data());
                auto bc_sg = [&](int b, int g) -> uint32_t { return lanes[g].el[b]; };
                for (int ln = 0; ln < 16; ++ln) lanes[ln].begin_seg0(bc_sg, raw[ln].data());
                for (int c = 0; c < nch; ++c) {
                    for (int ln = 0; ln < 16; ++ln) {
                        for (int i = 0; i < Stp::NU; ++i) {
                            const auto u = Stp::unit(sgi, i);
                            const int blk = Stp::G::blk(1, cols, u.r, u.j);
                            const int step = c * 4 + u.kk;
                            const nvsp::LRaw ref = nvsp::inc_fetch1(te + static_cast<size_t>(blk) * geo.steps * nvsp::TB, step, ln);
                            if (raw[ln][i].cw != ref.cw || raw[ln][i].sc != ref.sc) stepper_ok = false;
                        }
                    }
                    if (c + 1 < nch) {
                        if ((c & 3) == 0) {
                            for (int ln = 0; ln < 16; ++ln) lanes[ln].seg_top(c / 4, bc_sg);
                        }
                        for (int ln = 0; ln < 16; ++ln) lanes[ln].fetch(c + 1, raw[ln].data());
                    }
                }
            }
        }
        check(gp_ok_all, "NVSP Ext gp_make/gp_rows_ns/gp_words_ns exact on ns=4 cols");
        check(unpack_ok, "NVSP Ext unpack_block_scales_lane bit-exact & 0 OOB on ns=4 cols");
        check(stepper_ok, "NVSP Ext Prod2PackStepper<4,4,4,1> bit-exact across all chunks on ns=4 cols");
    }
}

// ---- Suite 3: NVFP4 XSmall3SlmGu/Dn + xfull_pack + s3_pack + Combine 0-ULP M=1 == M=2..8 == Prefill ------------

// Host emulation of one segment of s3_pack over SEP_PACK (matching XSmall3SlmDn & XSmall3S bit-for-bit).
void emu_nvfp4_seg(const uint8_t *We, const nvsp::Geo &geo, int blk0, int blk1, int seg,
                   const uint16_t *pa, size_t pp, int cols, int scnt,
                   float out0[8][16], float out1[8][16], int mut = 0) {
    const int k0 = seg * nvsp::SEG;
    const int ns = nvsp::imin(nvsp::SEG, geo.steps - k0);
    const uint8_t *c0 = We + static_cast<size_t>(blk0) * geo.steps * nvsp::CSB;
    const uint8_t *c1 = We + static_cast<size_t>(blk1) * geo.steps * nvsp::CSB;
    uint32_t d0 = 0, d1 = 0;
    std::memcpy(&d0, We + geo.desc_off + static_cast<size_t>(blk0 * geo.ngroups + seg) * 4u, 4);
    std::memcpy(&d1, We + geo.desc_off + static_cast<size_t>(blk1 * geo.ngroups + seg) * 4u, 4);
    const uint8_t *pay = We + geo.pay_off;

    for (int ln = 0; ln < 16; ++ln) {
        const nvsp::Words4 x0 = (mut == 1) ? nvsp::expand_row<4>(nvsp::load_row(pay, geo.pay_cap, d0, ns, ln), d0, ns)
                                           : nvsp::expand_row<0>(nvsp::load_row(pay, geo.pay_cap, d0, ns, ln), d0, ns);
        const nvsp::Words4 x1 = nvsp::expand_row<0>(nvsp::load_row(pay, geo.pay_cap, d1, ns, ln), d1, ns);
        for (int r = 0; r < scnt; ++r) {
            float c1a = 0.0f, c23a = 0.0f, c1b = 0.0f, c23b = 0.0f;
            for (int b = 0; b < ns; ++b) {
                const int kb = k0 + b;
                uint64_t cw0 = 0, cw1 = 0;
                std::memcpy(&cw0, c0 + static_cast<size_t>(kb) * nvsp::CSB + static_cast<size_t>(ln) * 8u, 8);
                std::memcpy(&cw1, c1 + static_cast<size_t>(kb) * nvsp::CSB + static_cast<size_t>(ln) * 8u, 8);
                const uint8_t sc0 = static_cast<uint8_t>((x0.w[b >> 2] >> (8 * (b & 3))) & 0xFFu);
                const uint8_t sc1 = static_cast<uint8_t>((x1.w[b >> 2] >> (8 * (b & 3))) & 0xFFu);
                const uint16_t *pk = pa + static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 16u;
                c1a = dpas16_nvfp4_host(pk, cw0, sc0, c1a);
                c23a = dpas16_nvfp4_host(pk + pp, cw0, sc0, c23a);
                c23a = dpas16_nvfp4_host(pk + 2u * pp, cw0, sc0, c23a);
                c1b = dpas16_nvfp4_host(pk, cw1, sc1, c1b);
                c23b = dpas16_nvfp4_host(pk + pp, cw1, sc1, c23b);
                c23b = dpas16_nvfp4_host(pk + 2u * pp, cw1, sc1, c23b);
            }
            out0[r][ln] = c1a + c23a;
            out1[r][ln] = c1b + c23b;
        }
    }
}

void test_suite3_nvfp4_slm_and_parity() {
    constexpr int E = 64;
    constexpr int NE = 8;

    // 1. Verify Small3SlmGuPlan accepts nff_loc in {256, 320, 576, 1152}
    for (const int nff_loc : {256, 320, 576, 1152}) {
        auto fgu = make_nvfp4_fixture(2 * nff_loc, 2304, 2, 0x54300u + static_cast<uint64_t>(nff_loc));
        AlignedBuf<uint16_t> P, Hp;
        P.alloc(3u * 16u * 2304u, 64);
        Hp.alloc(3u * 16u * static_cast<size_t>(nff_loc), 64);
        std::array<int32_t, 16> te{}, ts0{}, tn{};
        int32_t nt = 1;
        nvsp::Small3SlmGuArgs ga{};
        ga.cert = fgu.cert_pack;
        ga.cols = 2304;
        ga.nff = nff_loc;
        ga.tiles = 8;
        ga.g = {&nt, te.data(), ts0.data(), tn.data(), 16u};
        ga.P = P.data(); ga.pp = 16u * 2304u; ga.p_cap = P.size(); ga.p_rows = 16;
        ga.beta = 1.0f; ga.lb = 10.0f;
        ga.Hp = Hp.data(); ga.hpp = 16u * static_cast<size_t>(nff_loc); ga.hp_cap = Hp.size(); ga.hp_rows = 16;
        const auto plan = nvsp::Small3SlmGuPlan::make(ga);
        check(plan.args().nff == nff_loc, "Small3SlmGuPlan accepts nff_loc");
    }

    // 2. Verify Small3SlmDnPlan accept/reject matrix + 0-ULP M=1 == M=2..8 SLM == M=2..8 Seg == Prefill
    const std::array<std::pair<int, int>, 4> shapes = {{{256, 1}, {320, 2}, {576, 3}, {1152, 5}}};
    std::mt19937 rng(54321u);
    std::uniform_real_distribution<float> udist(-1.5f, 1.5f);

    for (const auto &[nff_loc, exp_nseg] : shapes) {
        auto fdn = make_nvfp4_fixture(E, nff_loc, NE, 0x54310u + static_cast<uint64_t>(nff_loc));
        constexpr int ntok = 4;
        constexpr int K = ntok * 8; // 32 slots
        constexpr int p_rows = K + 8;
        const size_t pp = static_cast<size_t>(p_rows) * static_cast<size_t>(nff_loc);

        AlignedBuf<uint16_t> Hp;
        Hp.alloc(3u * pp, 64);
        for (int s = 0; s < K; ++s) {
            for (int c = 0; c < nff_loc; ++c) {
                uint16_t a = 0, b = 0, d = 0;
                nvsp::slm_split3_host(udist(rng), a, b, d);
                const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(nff_loc) + static_cast<size_t>(c);
                Hp.data()[idx] = a;
                Hp.data()[pp + idx] = b;
                Hp.data()[2u * pp + idx] = d;
            }
        }

        // Build routing covering all NE experts with varying tile heights 1..8
        std::vector<int32_t> ids(K), slots(K, 0), sloc(K, -1), tile_exp(K, 0), tile_s0(K, 0), tile_n(K, 0);
        std::vector<float> wts(K), escale(tp2m::NE_EXPERTS, 1.0f);
        for (int s = 0; s < K; ++s) {
            ids[s] = (s * 3 + s / 4) % NE;
            wts[s] = 0.05f + 0.1f * static_cast<float>((s % 8) + 1);
        }
        for (int e = 0; e < tp2m::NE_EXPERTS; ++e) escale[e] = 0.7f + 0.01f * static_cast<float>(e);

        int32_t ntiles = 0;
        {
            tp2m::FilterSpec fs{};
            fs.ids = ids.data(); fs.ids_cap = ids.size();
            fs.ntiles = &ntiles; fs.ntiles_cap = 1;
            fs.tile_exp = tile_exp.data(); fs.tile_exp_cap = tile_exp.size();
            fs.tile_s0 = tile_s0.data(); fs.tile_s0_cap = tile_s0.size();
            fs.tile_n = tile_n.data(); fs.tile_n_cap = tile_n.size();
            fs.slots = slots.data(); fs.slots_cap = slots.size();
            fs.sloc = sloc.data(); fs.sloc_cap = sloc.size();
            fs.ntok = ntok; fs.e_lo = 0; fs.e_hi = tp2m::NE_EXPERTS;
            tp2m::eval_filter_host(tp2m::FilterPlan::make(fs));
        }

        // Build sorted Hp matching tile_s0 ordering (so sorted position pos corresponds to orig_slot = slots[pos])
        AlignedBuf<uint16_t> Hp_sorted;
        Hp_sorted.alloc(3u * pp, 64);
        for (int pos = 0; pos < K; ++pos) {
            const int os = slots[pos];
            for (int plane = 0; plane < 3; ++plane) {
                std::memcpy(Hp_sorted.data() + static_cast<size_t>(plane) * pp + static_cast<size_t>(pos) * nff_loc,
                            Hp.data() + static_cast<size_t>(plane) * pp + static_cast<size_t>(os) * nff_loc,
                            static_cast<size_t>(nff_loc) * sizeof(uint16_t));
            }
        }

        // Validate Small3SlmDnPlan::make
        AlignedBuf<float> Y_slm;
        Y_slm.alloc(static_cast<size_t>(K) * E, 64);
        nvsp::Small3SlmDnArgs da{};
        da.cert = fdn.cert_pack;
        da.cols = nff_loc;
        da.E = E;
        da.tiles = K;
        da.g = {&ntiles, tile_exp.data(), tile_s0.data(), tile_n.data(), static_cast<size_t>(K)};
        da.slots = slots.data(); da.slots_cap = slots.size();
        da.P = Hp_sorted.data(); da.pp = pp; da.p_cap = Hp_sorted.size(); da.p_rows = p_rows;
        da.Y = Y_slm.data(); da.ldy = E; da.y_rows = K; da.y_cap = Y_slm.size();
        const auto dn_plan = nvsp::Small3SlmDnPlan::make(da);
        check(dn_plan.nseg() == exp_nseg, "Small3SlmDnPlan::nseg matches expected {1,2,3,5}");

        // Negative tests on Small3SlmDnPlan (rejected nseg=4 or tail_steps=12)
        if (nff_loc == 256) {
            expect_throw([&] { auto x = da; x.cols = 192; (void)nvsp::Small3SlmDnPlan::make(x); },
                         "Small3SlmDnPlan rejects cols=192 (tail_steps=12)");
            expect_throw([&] { auto x = da; x.cols = 1024; (void)nvsp::Small3SlmDnPlan::make(x); },
                         "Small3SlmDnPlan rejects cols=1024 (nseg=4)");
            expect_throw([&] { auto x = da; x.cols = 2304; (void)nvsp::Small3SlmDnPlan::make(x); },
                         "Small3SlmDnPlan rejects cols=2304 (nseg=9)");
        }

        // Path A: M=1 per-slot (xfull_pack semantics: ascending segments 0..nseg-1 from +0.0f)
        std::vector<float> Y_m1(static_cast<size_t>(K) * E, 0.0f);
        for (int s = 0; s < K; ++s) {
            const uint8_t *We = fdn.pack.data() + static_cast<size_t>(ids[s]) * fdn.geo.estride;
            for (int rbk = 0; rbk < E / 32; ++rbk) {
                float acc0[16]{}, acc1[16]{};
                for (int seg = 0; seg < exp_nseg; ++seg) {
                    float o0[8][16]{}, o1[8][16]{};
                    const uint16_t *pa = Hp.data() + static_cast<size_t>(s) * nff_loc + static_cast<size_t>(seg) * nvsp::SEG * 16u;
                    emu_nvfp4_seg(We, fdn.geo, 2 * rbk, 2 * rbk + 1, seg, pa, pp, nff_loc, 1, o0, o1);
                    for (int ln = 0; ln < 16; ++ln) {
                        acc0[ln] = acc0[ln] + o0[0][ln];
                        acc1[ln] = acc1[ln] + o1[0][ln];
                    }
                }
                for (int ln = 0; ln < 16; ++ln) {
                    Y_m1[static_cast<size_t>(s) * E + rbk * 32 + ln] = acc0[ln];
                    Y_m1[static_cast<size_t>(s) * E + rbk * 32 + 16 + ln] = acc1[ln];
                }
            }
        }

        // Path B: XSmall3SlmDn<NSEG> host emulation with NaN-poisoned SLM (exact nseg * 256 floats)
        // Path C: XSmall3S segmented S -> TP2LocalCombineSegK<NSEG>
        std::vector<float> S_buf(static_cast<size_t>(K) * static_cast<size_t>(exp_nseg) * 8u * E, u2f(0x7fc0bad0u));
        std::fill(Y_slm.data(), Y_slm.data() + Y_slm.size(), u2f(0x7fc0deadU));
        std::vector<float> Y_slm_mut(static_cast<size_t>(K) * E, 0.0f);

        for (int t = 0; t < ntiles; ++t) {
            const int cnt = tile_n[t];
            const int s0 = tile_s0[t];
            const uint8_t *We = fdn.pack.data() + static_cast<size_t>(tile_exp[t]) * fdn.geo.estride;
            for (int rbk = 0; rbk < E / 32; ++rbk) {
                std::vector<float> slm(nvsp::slm_dn_floats_of(exp_nseg), u2f(0x7fc01234u));
                std::vector<float> slm_mut(nvsp::slm_dn_floats_of(exp_nseg), u2f(0x7fc01234u));
                for (int seg = 0; seg < exp_nseg; ++seg) {
                    float o0[8][16]{}, o1[8][16]{}, o0m[8][16]{}, o1m[8][16]{};
                    const uint16_t *pa = Hp_sorted.data() + static_cast<size_t>(s0) * nff_loc + static_cast<size_t>(seg) * nvsp::SEG * 16u;
                    emu_nvfp4_seg(We, fdn.geo, 2 * rbk, 2 * rbk + 1, seg, pa, pp, nff_loc, cnt, o0, o1, 0);
                    emu_nvfp4_seg(We, fdn.geo, 2 * rbk, 2 * rbk + 1, seg, pa, pp, nff_loc, cnt, o0m, o1m, (seg == exp_nseg - 1) ? 1 : 0);
                    for (int r = 0; r < cnt; ++r) {
                        for (int ln = 0; ln < 16; ++ln) {
                            slm[nvsp::slm_index(seg, r, 0, ln)] = o0[r][ln];
                            slm[nvsp::slm_index(seg, r, 1, ln)] = o1[r][ln];
                            slm_mut[nvsp::slm_index(seg, r, 0, ln)] = o0m[r][ln];
                            slm_mut[nvsp::slm_index(seg, r, 1, ln)] = o1m[r][ln];
                            const size_t sb = (static_cast<size_t>(t * exp_nseg + seg) * 8u + static_cast<size_t>(r)) * E + rbk * 32;
                            S_buf[sb + ln] = o0[r][ln];
                            S_buf[sb + 16 + ln] = o1[r][ln];
                        }
                    }
                }
                for (int r = 0; r < cnt; ++r) {
                    const int os = slots[s0 + r];
                    for (int ln = 0; ln < 16; ++ln) {
                        float y0 = 0.0f, y1 = 0.0f, ym0 = 0.0f;
                        for (int s = 0; s < exp_nseg; ++s) {
                            y0 = y0 + slm[nvsp::slm_index(s, r, 0, ln)];
                            y1 = y1 + slm[nvsp::slm_index(s, r, 1, ln)];
                            ym0 = ym0 + slm_mut[nvsp::slm_index(s, r, 0, ln)];
                        }
                        Y_slm.data()[static_cast<size_t>(os) * E + rbk * 32 + ln] = y0;
                        Y_slm.data()[static_cast<size_t>(os) * E + rbk * 32 + 16 + ln] = y1;
                        Y_slm_mut[static_cast<size_t>(os) * E + rbk * 32 + ln] = ym0;
                    }
                }
            }
        }

        // Verify 0-ULP bit equality between M=1 (Y_m1) and XSmall3SlmDn<NSEG> (Y_slm)
        size_t diffs_slm = 0, diffs_mut = 0;
        for (size_t i = 0; i < Y_m1.size(); ++i) {
            if (f2u(Y_m1[i]) != f2u(Y_slm.data()[i])) ++diffs_slm;
            if (f2u(Y_m1[i]) != f2u(Y_slm_mut[i])) ++diffs_mut;
            mix_u32(f2u(Y_slm.data()[i]));
        }
        check(diffs_slm == 0u, "NVFP4 M=1 == XSmall3SlmDn<NSEG> 0-ULP bit-exact");
        check(diffs_mut > 0u, "NVFP4 mutation (drop base on tail segment) killed");

        // Now combine via all 3 combine paths: Flat Combine (SLM), Seg Combine (nseg), Prefill Combine ([0, 128))
        std::vector<float> out_flat(ntok * E, 0.0f), out_seg(ntok * E, 0.0f), out_pf(ntok * E, 0.0f);
        {
            tp2m::CombineSpec cs{};
            cs.y_src = Y_slm.data(); cs.y_src_cap = Y_slm.size();
            cs.sloc = sloc.data(); cs.sloc_cap = sloc.size();
            cs.ids = ids.data(); cs.ids_cap = ids.size();
            cs.wts = wts.data(); cs.wts_cap = wts.size();
            cs.escale = escale.data(); cs.escale_cap = escale.size();
            cs.y_out = out_flat.data(); cs.y_out_cap = out_flat.size();
            cs.ntok = ntok; cs.E = E; cs.segmented = false;
            tp2m::eval_combine_host(tp2m::CombinePlan::make(cs));

            cs.y_src = S_buf.data(); cs.y_src_cap = S_buf.size();
            cs.y_out = out_seg.data(); cs.y_out_cap = out_seg.size();
            cs.tiles = K; cs.nseg = exp_nseg; cs.mmax = 8; cs.segmented = true;
            tp2m::eval_combine_host(tp2m::CombinePlan::make(cs));

            tp2m::PrefillCombineSpec pcs{};
            pcs.y_src = Y_m1.data(); pcs.y_src_cap = Y_m1.size();
            pcs.ids = ids.data(); pcs.ids_cap = ids.size();
            pcs.wts = wts.data(); pcs.wts_cap = wts.size();
            pcs.escale = escale.data(); pcs.escale_cap = escale.size();
            pcs.y_out = out_pf.data(); pcs.y_out_cap = out_pf.size();
            pcs.ntok = ntok; pcs.E = E; pcs.e_lo = 0; pcs.e_hi = tp2m::NE_EXPERTS;
            tp2m::eval_prefill_combine_host(tp2m::PrefillCombinePlan::make(pcs));
        }
        bool comb_ok = true;
        for (size_t i = 0; i < out_flat.size(); ++i) {
            if (f2u(out_flat[i]) != f2u(out_seg[i]) || f2u(out_flat[i]) != f2u(out_pf[i])) comb_ok = false;
            mix_u32(f2u(out_flat[i]));
        }
        check(comb_ok, "NVFP4 CombineFlat(SLM) == CombineSeg<NSEG> == PrefillCombine[0,128) 0-ULP");
    }
}

// ---- Suite 4: XQ XSmallQSlmGu/Dn (F_Q5_0, F_IQ4_NL, NSEG in {1,2,3,5}) 0-ULP Parity ----------------------------

template <int F>
void fill_xq_weights(uint8_t *dst, size_t estride, int ne, int nblk, int cols, uint64_t seed) {
    using LF = xqs::Lay<F>;
    std::mt19937_64 rng(seed);
    const int nb = cols / 32;
    const size_t r16 = LF::rb16(cols);
    for (int e = 0; e < ne; ++e) {
        uint8_t *We = dst + static_cast<size_t>(e) * estride;
        for (int blk = 0; blk < nblk; ++blk) {
            uint8_t *wb = We + static_cast<size_t>(blk) * r16;
            for (int b = 0; b < nb; ++b) {
                uint8_t *u = wb + LF::unit(b);
                for (int ln = 0; ln < 16; ++ln) {
                    const uint64_t v0 = rng(), v1 = rng();
                    std::memcpy(u + 8 * ln, &v0, 8);
                    std::memcpy(u + 128 + 8 * ln, &v1, 8);
                    if constexpr (LF::HB) {
                        const uint32_t hb = static_cast<uint32_t>(rng());
                        std::memcpy(u + 256 + 4 * ln, &hb, 4);
                    }
                    // Finite modest FP16 scale in [0x2400, 0x3800] (~0.015 .. 0.5)
                    const uint16_t d16 = static_cast<uint16_t>(0x2400u + (rng() & 0x13FFu));
                    std::memcpy(u + LF::RD0 + 2 * ln, &d16, 2);
                }
            }
        }
    }
}

template <int F>
void test_xq_dn_format() {
    using LF = xqs::Lay<F>;
    constexpr int E = 64;
    constexpr int NE = 4;
    constexpr int K = 12; // tests cnt = 12 two-pass overflow + single-pass tiles!
    const std::array<std::pair<int, int>, 4> shapes = {{{256, 1}, {320, 2}, {576, 3}, {1152, 5}}};
    std::mt19937 rng(54400u + static_cast<uint32_t>(F));
    std::uniform_real_distribution<float> udist(-1.2f, 1.2f);

    for (const auto &[nff_loc, exp_nseg] : shapes) {
        const size_t r16 = LF::rb16(nff_loc);
        const size_t estride = static_cast<size_t>(E / 16) * r16;
        AlignedBuf<uint8_t> W;
        W.alloc(static_cast<size_t>(NE) * estride, 64);
        fill_xq_weights<F>(W.data(), estride, NE, E / 16, nff_loc, 0x5440u + static_cast<uint64_t>(nff_loc) + F);

        constexpr int p_rows = K + 8;
        const size_t pp = static_cast<size_t>(p_rows) * static_cast<size_t>(nff_loc);
        AlignedBuf<uint16_t> P;
        P.alloc(3u * pp, 64);
        for (int s = 0; s < K; ++s) {
            for (int c = 0; c < nff_loc; ++c) {
                uint16_t a = 0, b = 0, d = 0;
                xqs::host::split3_host(udist(rng), a, b, d);
                const size_t idx = static_cast<size_t>(s) * nff_loc + c;
                P.data()[idx] = a;
                P.data()[pp + idx] = b;
                P.data()[2u * pp + idx] = d;
            }
        }

        // Tile 0: cnt=10 (2-pass 8+2), Tile 1: cnt=2 -> total 12 slots
        int32_t nt = 2;
        std::array<int32_t, 4> texp = {1, 3, 0, 0};
        std::array<int32_t, 4> ts0 = {0, 10, 0, 0};
        std::array<int32_t, 4> tn = {10, 2, 0, 0};
        std::array<int32_t, K> slots{};
        for (int i = 0; i < K; ++i) slots[i] = K - 1 - i; // reversed slot permutation

        AlignedBuf<float> Y_slm, Y_mut;
        Y_slm.alloc(static_cast<size_t>(K) * E, 64);
        Y_mut.alloc(static_cast<size_t>(K) * E, 64);

        xqs::SmallQSlmDnArgs da{};
        da.fmt = F;
        da.W = W.data(); da.estride = estride; da.w_bytes = W.size(); da.n_expert = NE;
        da.cols = nff_loc; da.E = E; da.tiles = 2;
        da.g = {&nt, texp.data(), ts0.data(), tn.data(), 4u};
        da.slots = slots.data(); da.slots_cap = slots.size();
        da.P = P.data(); da.pp = pp; da.p_cap = P.size(); da.p_rows = p_rows;
        da.Y = Y_slm.data(); da.ldy = E; da.y_rows = K; da.y_cap = Y_slm.size();

        const auto plan = xqs::SmallQSlmDnPlan::make(da);
        check(plan.nseg() == exp_nseg, "SmallQSlmDnPlan::nseg matches expected {1,2,3,5}");
        xqs::host::eval_dn_host<F, 0>(plan);

        // Negative plan checks on first shape
        if (nff_loc == 256) {
            expect_throw([&] { auto x = da; x.cols = 32; (void)xqs::SmallQSlmDnPlan::make(x); }, "SmallQSlmDnPlan rejects cols=32");
            expect_throw([&] { auto x = da; x.cols = 1024; (void)xqs::SmallQSlmDnPlan::make(x); }, "SmallQSlmDnPlan rejects nseg=4");
            expect_throw([&] { auto x = da; x.cols = 2304; (void)xqs::SmallQSlmDnPlan::make(x); }, "SmallQSlmDnPlan rejects nseg=9");
        }

        // Independent sequential XFullQ / M=1 reference (fold_after: (b & 7) == 7 || b == nb - 1)
        std::vector<float> Y_ref(static_cast<size_t>(K) * E, 0.0f);
        std::array<uint32_t, 256> lut{};
        if constexpr (LF::NL) {
            for (int i = 0; i < 256; ++i) lut[i] = xqs::lut_pair<F>(i);
        }
        const int nb = nff_loc / 32;
        for (int t = 0; t < 2; ++t) {
            const uint8_t *We = W.data() + static_cast<size_t>(texp[t]) * estride;
            for (int r = 0; r < tn[t]; ++r) {
                const int pos = ts0[t] + r;
                const int os = slots[pos];
                for (int blk = 0; blk < E / 16; ++blk) {
                    const uint8_t *wb = We + static_cast<size_t>(blk) * r16;
                    for (int ln = 0; ln < 16; ++ln) {
                        float tot = 0.0f, gs = 0.0f;
                        for (int b = 0; b < nb; ++b) {
                            const auto raw = xqs::host::fetch_host<F>(wb + LF::unit(b), nullptr, ln);
                            float sf = 0.0f, nm = 0.0f;
                            xqs::host::scale_host<F>(raw, sf, nm);
                            float c = 0.0f;
                            for (int h = 0; h < 2; ++h) {
                                uint32_t bw[8];
                                xqs::host::decode_step_words_host<F>(raw, h, bw, LF::NL ? lut.data() : nullptr);
                                const uint16_t *pa = P.data() + static_cast<size_t>(pos) * nff_loc + static_cast<size_t>(2 * b + h) * 16u;
                                c = xqs::host::dpas16_host(pa, bw, c);
                                c = xqs::host::dpas16_host(pa + pp, bw, c);
                                c = xqs::host::dpas16_host(pa + 2u * pp, bw, c);
                            }
                            gs = std::fma(sf, c, gs);
                            if ((b & 7) == 7 || b == nb - 1) {
                                tot = tot + gs;
                                gs = 0.0f;
                            }
                        }
                        Y_ref[static_cast<size_t>(os) * E + blk * 16 + ln] = tot;
                    }
                }
            }
        }

        size_t diffs = 0;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            if (f2u(Y_ref[i]) != f2u(Y_slm.data()[i])) ++diffs;
            mix_u32(f2u(Y_slm.data()[i]));
        }
        check(diffs == 0u, "XSmallQSlmDn<F, NSEG> 0-ULP bit-exact vs sequential XFullQ M=1 ref (incl. cnt=10 2-pass)");

        // Mutation check (MUT=3 reverse fold) for nseg >= 3
        if (exp_nseg >= 3) {
            auto da_m = da;
            da_m.Y = Y_mut.data();
            xqs::host::eval_dn_host<F, 3>(xqs::SmallQSlmDnPlan::make(da_m));
            size_t mdiffs = 0;
            for (size_t i = 0; i < Y_ref.size(); ++i) {
                if (f2u(Y_ref[i]) != f2u(Y_mut.data()[i])) ++mdiffs;
            }
            check(mdiffs > 0u, "XSmallQSlmDn MUT=3 reverse fold killed");
        }
    }
}

void test_suite4_xq_slm_nff_split() {
    // Verify SmallQSlmGuPlan accepts nff_loc in {256, 320, 576, 1152} across Q5_K, Q4_K, IQ4_XS
    for (const int fmt : {static_cast<int>(xqs::F_Q5_K), static_cast<int>(xqs::F_Q4_K), static_cast<int>(xqs::F_IQ4_XS)}) {
        for (const int nff_loc : {256, 320, 576, 1152}) {
            const size_t es = static_cast<size_t>(2 * (nff_loc / 16)) * xqs::rb16_of(fmt, 2304);
            AlignedBuf<uint8_t> W; W.alloc(2u * es, 64);
            AlignedBuf<uint16_t> P, Hp;
            P.alloc(3u * 16u * 2304u, 64);
            Hp.alloc(3u * 16u * static_cast<size_t>(nff_loc), 64);
            AlignedBuf<float> X; X.alloc(8u * (2304u / 32u), 64);
            std::array<int32_t, 16> te{}, ts0{}, tn{}, sl{};
            int32_t nt = 1;
            xqs::SmallQSlmGuArgs ga{};
            ga.fmt = fmt; ga.W = W.data(); ga.estride = es; ga.w_bytes = W.size(); ga.n_expert = 2;
            ga.cols = 2304; ga.nff = nff_loc; ga.tiles = 4;
            ga.g = {&nt, te.data(), ts0.data(), tn.data(), 16u};
            ga.slots = sl.data(); ga.slots_cap = sl.size();
            ga.P = P.data(); ga.pp = 16u * 2304u; ga.p_cap = P.size(); ga.p_rows = 16;
            ga.X = X.data(); ga.x_cap = X.size(); ga.x_rows = 8; ga.xdiv = 8;
            ga.beta = 1.0f; ga.lb = 10.0f;
            ga.Hp = Hp.data(); ga.hpp = 16u * static_cast<size_t>(nff_loc); ga.hp_cap = Hp.size(); ga.hp_rows = 16;
            const auto plan = xqs::SmallQSlmGuPlan::make(ga);
            check(plan.valid() && plan.args().nff == nff_loc, "SmallQSlmGuPlan accepts nff_loc");
        }
    }
    test_xq_dn_format<xqs::F_Q5_0>();
    test_xq_dn_format<xqs::F_IQ4_NL>();
}

// ---- Suite 5: End-to-End NffSplitPlan (TP=2 576+576, TP=4 320+320+256+256) Multi-Rank Sum Check ----------------

void test_suite5_nff_split_plan_integration() {
    for (const int world : {2, 4}) {
        const auto plan = nffsp::NffSplitPlan::make(nffsp::NffSplitCfg{1152, world, 64});
        int sum_nff = 0;
        for (int r = 0; r < world; ++r) {
            const auto &sh = plan.rank(r);
            sum_nff += sh.nff_loc;
            const int nv_nseg = nvsp::slm_dn_nseg_of(sh.nff_loc);
            const int xq_nseg = xqs::slm_dn_nseg_of(sh.nff_loc);
            check(nvsp::slm_dn_nseg_ok(nv_nseg) && xqs::slm_dn_nseg_ok(xq_nseg) && nv_nseg == xq_nseg,
                  "NffSplitPlan shard nff_loc maps to supported SLM DN nseg in {1,2,3,5}");
            check(nvsp::slm_dn_bytes_of(nv_nseg) <= 8192u, "NffSplitPlan shard NVFP4 DN SLM <= 8 KiB");
            nvsp::Geo g{};
            const size_t es = (2304u / 16u) * static_cast<size_t>(sh.nff_loc / 16) * nvsp::TB;
            check(nvsp::Geo::make(2304, sh.nff_loc, 128, es, g) == nullptr,
                  "NffSplitPlan shard nff_loc accepted by NVSP Geo::make (ne=128)");
            mix_u32(static_cast<uint32_t>(sh.nff_loc));
            mix_u32(static_cast<uint32_t>(nv_nseg));
        }
        check(sum_nff == 1152, "NffSplitPlan shard widths sum to 1152");
    }
}

} // namespace

int main() {
    test_suite1_nvsp_ns4_codec();
    test_suite2_nvsp_ext_ns4();
    test_suite3_nvfp4_slm_and_parity();
    test_suite4_xq_slm_nff_split();
    test_suite5_nff_split_plan_integration();
#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "FMA";
#endif
    std::printf("test_nff_split_kernels (%s): checks=%llu fails=%llu digest=%016llx\n",
                mode, static_cast<unsigned long long>(g_checks),
                static_cast<unsigned long long>(g_fails),
                static_cast<unsigned long long>(g_digest));
    return g_fails == 0 ? 0 : 1;
}
