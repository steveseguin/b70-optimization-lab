// test_w60d_ctl_ffntail.cpp: Comprehensive 0-ULP & resource gate test for Mega-Win #60 Track D Builder #60D:
//   - src/ctl_down_direct_m.hpp (CtlDownFusedMDirectK<16,3>, <16,1>, CtlDownWideTok2DirectK<32,3>, <16,1>)
//   - src/ffn_tail_fast_m68_wide.hpp (FfnTailWideK<HAS_ESCALE, TW>, FfnTailReuseFastK<HAS_ESCALE, IS_YSEG>)
//
// Verifies in BOTH FMA and -DINK_NO_FMA builds:
//   1. Fail-hard 0 B private & 0 B spill on every new kernel.
//   2. Plan negative validation tests.
//   3. Raw uint32 bit-exact (0-ULP) parity vs incumbents (cdfm, cdfw, fz::ffn_tail, fz::ffn_tail_reuse, ftrp)
//      across M in {2..8}, W in {9,10,15,16,17,31,32}, NM in {1,3}, HAS_ESCALE in {false,true},
//      IS_YSEG in {true,false}, st_tok null/non-null (partial acceptance rollback), signed-zero (-0.0f),
//      subnormals, cancellation, tail strips (E % 16 != 0), and guard-band integrity.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/device.hpp"
#include "../src/fused.hpp"
#include "../src/ctl_down_fused_m.hpp"
#include "../src/ctl_down_fused_wide.hpp"
#include "../src/ffn_tail_reuse_par.hpp"
#include "../src/ctl_down_direct_m.hpp"
#include "../src/ffn_tail_fast_m68_wide.hpp"

using namespace ink;

namespace {

constexpr uint32_t POISON_A = 0x41234567u;
constexpr uint32_t POISON_B = 0x41765432u;
constexpr size_t GUARD_EL = 32u;

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }
float ffrom(uint32_t u) noexcept { return std::bit_cast<float>(u); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -2.0f, float hi = 2.0f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    uint16_t next_bf16_bits() noexcept {
        // Finite non-NaN/non-Inf bf16 upper 16 bits of IEEE f32.
        float v = next_f32(-1.5f, 1.5f);
        return static_cast<uint16_t>(fbits(v) >> 16);
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n) : q(&qq), count(n) {
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, std::max<size_t>(1u, n) * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count) { o.q = nullptr; o.ptr = nullptr; o.count = 0; }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) { reset(); q = o.q; ptr = o.ptr; count = o.count; o.q = nullptr; o.ptr = nullptr; o.count = 0; }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            try { q->wait_and_throw(); } catch (...) {}
            try { sycl::free(ptr, *q); } catch (...) {}
        }
        q = nullptr; ptr = nullptr; count = 0;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
};

template <class T>
void upload(sycl::queue &q, T *dst, const T *src, size_t n) {
    if (n) q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
}
template <class T>
void download(sycl::queue &q, T *dst, const T *src, size_t n) {
    if (n) q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
}
void fill_u32(sycl::queue &q, float *dst, size_t n, uint32_t bits) {
    if (n) q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dst), bits, n).wait_and_throw();
}

void check_guards(const std::vector<float> &v, size_t payload_el, uint32_t poison, const char *ctx) {
    for (size_t i = 0; i < GUARD_EL; ++i) {
        if (fbits(v[i]) != poison || fbits(v[GUARD_EL + payload_el + i]) != poison) {
            throw std::runtime_error(std::string("guard corrupted in ") + ctx);
        }
    }
}

void compare_exact_guarded(const std::vector<float> &ref, const std::vector<float> &cand,
                           size_t payload_el, uint32_t poison_a, uint32_t poison_b, const char *ctx) {
    check_guards(ref, payload_el, poison_a, ctx);
    check_guards(cand, payload_el, poison_b, ctx);
    for (size_t i = 0; i < payload_el; ++i) {
        const uint32_t ra = fbits(ref[GUARD_EL + i]);
        const uint32_t cb = fbits(cand[GUARD_EL + i]);
        if (ra != cb) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s: bit mismatch at %zu: ref=0x%08x (%g) cand=0x%08x (%g)",
                          ctx, i, ra, static_cast<double>(ref[GUARD_EL + i]), cb, static_cast<double>(cand[GUARD_EL + i]));
            throw std::runtime_error(buf);
        }
    }
}

template <class KN>
void gate_kernel_resource(Device &d, const char *label) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    unsigned nargs = 0;
    try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    size_t spill = 0;
    const bool has_spill = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
    if (has_spill) spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    std::printf("[resource] %-42s args=%2u  priv=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
    if (priv != 0u || (has_spill && spill != 0u)) {
        throw std::runtime_error(std::string("resource gate FAILED for ") + label);
    }
}

// ---- 1. Test CtlDownFusedMDirectK<16, NM> (M = 2..8, NM in {1, 3}) ----

template <int NM>
void test_ctl_down_direct_m(Device &d, int M, int ld_z, bool adversarial, uint64_t seed) {
    constexpr int E = cdfd::E;
    constexpr int ROWS = cdfd::ROWS;
    const size_t ab_el = static_cast<size_t>(M) * E;
    const size_t w_u16 = static_cast<size_t>(ROWS) * cdfd::COLS;
    const size_t z_span = static_cast<size_t>(M - 1) * static_cast<size_t>(ld_z) + ROWS;
    const size_t z_tot = GUARD_EL + z_span + GUARD_EL;

    Rng rng(seed);
    std::array<std::vector<float>, NM> ha, hb, hzr, hzc, hzh;
    std::array<std::vector<uint16_t>, NM> hw;
    std::array<DevBuf<float>, NM> da, db, dzr, dzc;
    std::array<DevBuf<uint16_t>, NM> dw;

    for (int m = 0; m < NM; ++m) {
        ha[m].resize(ab_el);
        hb[m].resize(ab_el);
        hw[m].resize(w_u16);
        hzr[m].assign(z_tot, ffrom(POISON_A));
        hzc[m].assign(z_tot, ffrom(POISON_B));
        hzh[m].assign(z_tot, ffrom(POISON_B));

        for (size_t i = 0; i < ab_el; ++i) {
            ha[m][i] = rng.next_f32(-1.5f, 1.5f);
            hb[m][i] = rng.next_f32(-1.5f, 1.5f);
        }
        for (size_t i = 0; i < w_u16; ++i) hw[m][i] = rng.next_bf16_bits();

        if (adversarial) {
            // Token 0: all -0.0f
            for (int c = 0; c < E; ++c) {
                ha[m][c] = -0.0f;
                hb[m][c] = -0.0f;
            }
            // Token 1: tiny subnormals + cancellation pairs
            if (M >= 2) {
                for (int c = 0; c < E; ++c) {
                    ha[m][E + c] = (c & 1) ? -1e-20f : 1e-20f;
                    hb[m][E + c] = (c & 1) ? -ffrom(0x00000001u) : ffrom(0x00000001u);
                }
            }
            // Row 0 weights: -0.0f bf16 (0x8000)
            for (int c = 0; c < cdfd::COLS; ++c) hw[m][c] = 0x8000u;
        }

        da[m] = DevBuf<float>(d.q, ab_el);
        db[m] = DevBuf<float>(d.q, ab_el);
        dw[m] = DevBuf<uint16_t>(d.q, w_u16);
        dzr[m] = DevBuf<float>(d.q, z_tot);
        dzc[m] = DevBuf<float>(d.q, z_tot);
        upload(d.q, da[m].data(), ha[m].data(), ab_el);
        upload(d.q, db[m].data(), hb[m].data(), ab_el);
        upload(d.q, dw[m].data(), hw[m].data(), w_u16);
        fill_u32(d.q, dzr[m].data(), z_tot, POISON_A);
        fill_u32(d.q, dzc[m].data(), z_tot, POISON_B);
    }

    // Incumbent cdfm::CtlDownFusedMK (<8, 3, TOK1> or <4, 1, TOK1>)
    constexpr int INC_RWG = (NM == 3) ? 8 : 4;
    std::array<cdfm::ModuleInput, NM> inc_in{};
    std::array<cdfd::ModuleInput, NM> cand_in{};
    std::array<cdfd::ModuleInput, NM> host_in{};
    for (int m = 0; m < NM; ++m) {
        const float *a_dev = (adversarial && NM == 3) ? da[0].data() : da[m].data(); // test SWA shared a[] aliasing!
        const float *a_hst = (adversarial && NM == 3) ? ha[0].data() : ha[m].data();
        inc_in[m] = {a_dev, db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzr[m].data() + GUARD_EL,
                     cdfm::ROW_BYTES_F32H, ROWS, cdfd::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd::W_BYTES_F32H, z_span};
        cand_in[m] = {a_dev, db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzc[m].data() + GUARD_EL,
                      cdfd::ROW_BYTES_F32H, ROWS, cdfd::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd::W_BYTES_F32H, z_span};
        host_in[m] = {a_hst, hb[m].data(), reinterpret_cast<const uint8_t *>(hw[m].data()), hzh[m].data() + GUARD_EL,
                      cdfd::ROW_BYTES_F32H, ROWS, cdfd::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd::W_BYTES_F32H, z_span};
    }

    cdfm::launch_cfg<INC_RWG, NM, cdfm::Arm::TOK1>(d.q, cdfm::Plan<NM>::make(inc_in, M, INC_RWG, cdfm::Arm::TOK1, 1e-6f))
        .wait_and_throw();
    cdfd::launch_direct_m<16, NM>(d.q, cdfd::DirectMPlan<NM>::make(cand_in, M, 16, 1e-6f)).wait_and_throw();
    cdfd::eval_direct_m_host(cdfd::DirectMPlan<NM>::make(host_in, M, 16, 1e-6f));

    for (int m = 0; m < NM; ++m) {
        download(d.q, hzr[m].data(), dzr[m].data(), z_tot);
        download(d.q, hzc[m].data(), dzc[m].data(), z_tot);
        char ctx[128];
        std::snprintf(ctx, sizeof(ctx), "CtlDownFusedMDirectK<16,%d> M=%d ld=%d adv=%d mod=%d",
                      NM, M, ld_z, adversarial ? 1 : 0, m);
        check_guards(hzr[m], z_span, POISON_A, ctx);
        check_guards(hzc[m], z_span, POISON_B, ctx);
        check_guards(hzh[m], z_span, POISON_B, ctx);
        for (int t = 0; t < M; ++t) {
            for (int r = 0; r < ROWS; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(r);
                const uint32_t b_inc = fbits(hzr[m][idx]);
                const uint32_t b_cnd = fbits(hzc[m][idx]);
                const uint32_t b_hst = fbits(hzh[m][idx]);
                if (b_inc != b_cnd || b_cnd != b_hst) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "%s t=%d r=%d mismatch: inc=0x%08x cand=0x%08x host=0x%08x",
                                  ctx, t, r, b_inc, b_cnd, b_hst);
                    throw std::runtime_error(buf);
                }
            }
            // Verify ld_z padding untouched
            for (int r = ROWS; r < ld_z && t < M - 1; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(r);
                if (fbits(hzc[m][idx]) != POISON_B) throw std::runtime_error(std::string(ctx) + ": ld_z padding clobbered");
            }
        }
    }
}

// ---- 2. Test CtlDownWideTok2DirectK<RWG, NM> (W = 9..32, NM in {1, 3}) ----

template <int NM>
void test_ctl_down_wide_3bar(Device &d, int W, int ld_z, bool adversarial, uint64_t seed) {
    constexpr int E = cdfd::E;
    constexpr int ROWS = cdfd::ROWS;
    const size_t ab_el = static_cast<size_t>(W) * E;
    const size_t w_u16 = static_cast<size_t>(ROWS) * cdfd::COLS;
    const size_t z_span = static_cast<size_t>(W - 1) * static_cast<size_t>(ld_z) + ROWS;
    const size_t z_tot = GUARD_EL + z_span + GUARD_EL;

    Rng rng(seed);
    std::array<std::vector<float>, NM> ha, hb, hzr, hzc, hzh;
    std::array<std::vector<uint16_t>, NM> hw;
    std::array<DevBuf<float>, NM> da, db, dzr, dzc;
    std::array<DevBuf<uint16_t>, NM> dw;

    for (int m = 0; m < NM; ++m) {
        ha[m].resize(ab_el);
        hb[m].resize(ab_el);
        hw[m].resize(w_u16);
        hzr[m].assign(z_tot, ffrom(POISON_A));
        hzc[m].assign(z_tot, ffrom(POISON_B));
        hzh[m].assign(z_tot, ffrom(POISON_B));

        for (size_t i = 0; i < ab_el; ++i) {
            ha[m][i] = rng.next_f32(-1.5f, 1.5f);
            hb[m][i] = rng.next_f32(-1.5f, 1.5f);
        }
        for (size_t i = 0; i < w_u16; ++i) hw[m][i] = rng.next_bf16_bits();
        if (adversarial) {
            for (int c = 0; c < E; ++c) {
                ha[m][c] = -0.0f;
                hb[m][c] = -0.0f;
                ha[m][static_cast<size_t>(W - 1) * E + c] = (c & 1) ? -1e-20f : 1e-20f;
                hb[m][static_cast<size_t>(W - 1) * E + c] = -0.0f;
            }
            for (int c = 0; c < cdfd::COLS; ++c) hw[m][c] = 0x8000u;
        }
        da[m] = DevBuf<float>(d.q, ab_el);
        db[m] = DevBuf<float>(d.q, ab_el);
        dw[m] = DevBuf<uint16_t>(d.q, w_u16);
        dzr[m] = DevBuf<float>(d.q, z_tot);
        dzc[m] = DevBuf<float>(d.q, z_tot);
        upload(d.q, da[m].data(), ha[m].data(), ab_el);
        upload(d.q, db[m].data(), hb[m].data(), ab_el);
        upload(d.q, dw[m].data(), hw[m].data(), w_u16);
        fill_u32(d.q, dzr[m].data(), z_tot, POISON_A);
        fill_u32(d.q, dzc[m].data(), z_tot, POISON_B);
    }

    std::array<cdfw::ModuleInput, NM> inc_in{};
    std::array<cdfd::ModuleInput, NM> cand_in{};
    std::array<cdfd::ModuleInput, NM> host_in{};
    for (int m = 0; m < NM; ++m) {
        inc_in[m] = {da[m].data(), db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzr[m].data() + GUARD_EL,
                     cdfw::ROW_BYTES_F32H, ROWS, cdfd::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd::W_BYTES_F32H, z_span};
        cand_in[m] = {da[m].data(), db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzc[m].data() + GUARD_EL,
                      cdfd::ROW_BYTES_F32H, ROWS, cdfd::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd::W_BYTES_F32H, z_span};
        host_in[m] = {ha[m].data(), hb[m].data(), reinterpret_cast<const uint8_t *>(hw[m].data()), hzh[m].data() + GUARD_EL,
                      cdfd::ROW_BYTES_F32H, ROWS, cdfd::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd::W_BYTES_F32H, z_span};
    }

    cdfw::launch_tok2<NM>(d.q, cdfw::Plan<NM>::make(inc_in, W, 1e-6f)).wait_and_throw();
    cdfd::launch_wide_tok2_3bar<NM>(d.q, cdfd::WidePlan<NM>::make(cand_in, W, 1e-6f)).wait_and_throw();
    cdfd::eval_wide_host(cdfd::WidePlan<NM>::make(host_in, W, 1e-6f));

    for (int m = 0; m < NM; ++m) {
        download(d.q, hzr[m].data(), dzr[m].data(), z_tot);
        download(d.q, hzc[m].data(), dzc[m].data(), z_tot);
        char ctx[128];
        std::snprintf(ctx, sizeof(ctx), "CtlDownWideTok2DirectK<%d,%d> W=%d ld=%d adv=%d mod=%d",
                      cdfd::wide_rwg<NM>(), NM, W, ld_z, adversarial ? 1 : 0, m);
        check_guards(hzr[m], z_span, POISON_A, ctx);
        check_guards(hzc[m], z_span, POISON_B, ctx);
        for (int t = 0; t < W; ++t) {
            for (int r = 0; r < ROWS; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(r);
                if (fbits(hzr[m][idx]) != fbits(hzc[m][idx]) || fbits(hzc[m][idx]) != fbits(hzh[m][idx])) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "%s t=%d r=%d mismatch: inc=0x%08x cand=0x%08x host=0x%08x",
                                  ctx, t, r, fbits(hzr[m][idx]), fbits(hzc[m][idx]), fbits(hzh[m][idx]));
                    throw std::runtime_error(buf);
                }
            }
        }
    }
}

// ---- 3. Test FfnTailWideK<HAS_ESCALE, TW> vs fz::ffn_tail (mrows, flat y) ----

template <int TW>
void test_ffn_tail_wide(Device &d, int W, int E, bool has_escale, bool signed_zero, uint64_t seed) {
    constexpr int NU = 8;
    constexpr int NEXP = 64;
    const int off = 2 * 256 + E;
    const float scale = fz::conv_scale(false);
    const size_t K = static_cast<size_t>(W) * NU;
    const size_t y_el = K * static_cast<size_t>(E);
    const size_t te_el = static_cast<size_t>(W) * static_cast<size_t>(E);
    const size_t te_tot = GUARD_EL + te_el + GUARD_EL;
    const size_t st_el = static_cast<size_t>(off + E) * 3u;
    const size_t st_tot = GUARD_EL + st_el + GUARD_EL;
    const size_t cw_el = static_cast<size_t>(E) * 4u;

    Rng rng(seed);
    std::vector<float> hy(y_el), hwts(K), hesc(NEXP), hcw(cw_el), hfi(te_el);
    std::vector<int32_t> hids(K);
    for (float &v : hy) v = rng.next_f32(-1.5f, 1.5f);
    for (float &v : hwts) v = rng.next_f32(-1.0f, 1.0f);
    for (float &v : hesc) v = rng.next_f32(0.5f, 1.5f);
    for (float &v : hcw) v = rng.next_f32(-0.5f, 0.5f);
    for (float &v : hfi) v = rng.next_f32(-2.0f, 2.0f);
    for (int32_t &id : hids) id = static_cast<int32_t>(rng.next_u32() % NEXP);

    if (signed_zero) {
        // Token 0, channel 0..15: every slot yields -0.0f -> combine MUST produce -0.0f (not +0.0f)
        for (int k = 0; k < NU; ++k) {
            hwts[k] = 1.0f;
            hesc[hids[k]] = 1.0f;
            for (int c = 0; c < std::min(16, E); ++c) {
                hy[static_cast<size_t>(k) * E + c] = -0.0f;
            }
        }
        for (int c = 0; c < std::min(16, E); ++c) {
            for (int i = 0; i < 4; ++i) hcw[static_cast<size_t>(c) * 4 + i] = -0.0f;
            hfi[c] = -0.0f;
        }
    }

    // Per-row states (distinct buffers per row)
    std::vector<std::vector<float>> h_stin(W, std::vector<float>(st_el));
    std::vector<DevBuf<float>> d_stin(W), d_stout_r(W), d_stout_c(W);
    std::vector<fz::SeqRow> h_mr_r(W), h_mr_c(W), h_mr_h(W);
    std::vector<std::vector<float>> h_stout_h(W, std::vector<float>(st_tot, ffrom(POISON_B)));

    for (int t = 0; t < W; ++t) {
        for (float &v : h_stin[t]) v = rng.next_f32(-1.0f, 1.0f);
        if (signed_zero && t == 0) {
            for (int c = 0; c < std::min(16, E); ++c) {
                for (int k = 0; k < 3; ++k) h_stin[t][(off + c) * 3 + k] = -0.0f;
            }
        }
        d_stin[t] = DevBuf<float>(d.q, st_el);
        d_stout_r[t] = DevBuf<float>(d.q, st_tot);
        d_stout_c[t] = DevBuf<float>(d.q, st_tot);
        upload(d.q, d_stin[t].data(), h_stin[t].data(), st_el);
        fill_u32(d.q, d_stout_r[t].data(), st_tot, POISON_A);
        fill_u32(d.q, d_stout_c[t].data(), st_tot, POISON_B);
        h_mr_r[t] = {d_stin[t].data(), d_stout_r[t].data() + GUARD_EL, nullptr, nullptr, nullptr, t, 0};
        h_mr_c[t] = {d_stin[t].data(), d_stout_c[t].data() + GUARD_EL, nullptr, nullptr, nullptr, t, 0};
        h_mr_h[t] = {h_stin[t].data(), h_stout_h[t].data() + GUARD_EL, nullptr, nullptr, nullptr, t, 0};
    }

    DevBuf<float> dy(d.q, y_el), dwts(d.q, K), desc(d.q, NEXP), dcw(d.q, cw_el), dfi(d.q, te_el);
    DevBuf<int32_t> dids(d.q, K);
    DevBuf<fz::SeqRow> dmr_r(d.q, W), dmr_c(d.q, W);
    DevBuf<float> dffn_r(d.q, te_tot), dffn_c(d.q, te_tot), dout_r(d.q, te_tot), dout_c(d.q, te_tot);

    upload(d.q, dy.data(), hy.data(), y_el);
    upload(d.q, dwts.data(), hwts.data(), K);
    upload(d.q, desc.data(), hesc.data(), NEXP);
    upload(d.q, dids.data(), hids.data(), K);
    upload(d.q, dcw.data(), hcw.data(), cw_el);
    upload(d.q, dfi.data(), hfi.data(), te_el);
    upload(d.q, dmr_r.data(), h_mr_r.data(), W);
    upload(d.q, dmr_c.data(), h_mr_c.data(), W);
    fill_u32(d.q, dffn_r.data(), te_tot, POISON_A);
    fill_u32(d.q, dffn_c.data(), te_tot, POISON_B);
    fill_u32(d.q, dout_r.data(), te_tot, POISON_A);
    fill_u32(d.q, dout_c.data(), te_tot, POISON_B);

    // Incumbent fz::ffn_tail
    fz::ffn_tail(d.q, dy.data(), has_escale ? desc.data() : nullptr, dids.data(), dwts.data(), NU,
                 nullptr, nullptr, off, dcw.data(), scale, dffn_r.data() + GUARD_EL, dfi.data(),
                 dout_r.data() + GUARD_EL, E, W, nullptr, 0, dmr_r.data(), {})
        .wait_and_throw();

    // Candidate FfnTailWideK<HAS_ESCALE, TW>
    ftfw::WideInput wi{};
    wi.y = dy.data(); wi.escale = has_escale ? desc.data() : nullptr; wi.ids = has_escale ? dids.data() : nullptr;
    wi.wts = dwts.data(); wi.mr = dmr_c.data(); wi.cw = dcw.data(); wi.fi = dfi.data();
    wi.ffn_out = dffn_c.data() + GUARD_EL; wi.out = dout_c.data() + GUARD_EL;
    wi.ntok = W; wi.E = E; wi.nu = NU; wi.n_expert = has_escale ? NEXP : 0; wi.off = off; wi.scale = scale;
    wi.y_floats = y_el; wi.ids_i32 = has_escale ? K : 0; wi.escale_floats = has_escale ? NEXP : 0;
    wi.wts_floats = K; wi.mr_rows = W; wi.mr_host = h_mr_c.data(); wi.st_slot_floats = st_el;
    wi.cw_floats = cw_el; wi.fi_floats = te_el;
    wi.ffn_out_floats = te_el; wi.out_floats = te_el;
    if constexpr (TW == 8) {
        // Also verify zero-SLM FfnTailWideNoSlmK<HAS_ESCALE, 8> 0-ULP parity before overwriting with FfnTailWideK!
        ftfw::launch_wide_noslm<8>(d.q, ftfw::WidePlan::make(wi)).wait_and_throw();
        std::vector<float> hffn_ns(te_tot), hout_ns(te_tot), hffn_r0(te_tot), hout_r0(te_tot);
        download(d.q, hffn_r0.data(), dffn_r.data(), te_tot);
        download(d.q, hout_r0.data(), dout_r.data(), te_tot);
        download(d.q, hffn_ns.data(), dffn_c.data(), te_tot);
        download(d.q, hout_ns.data(), dout_c.data(), te_tot);
        compare_exact_guarded(hffn_r0, hffn_ns, te_el, POISON_A, POISON_B, "FfnTailWideNoSlmK ffn_out");
        compare_exact_guarded(hout_r0, hout_ns, te_el, POISON_A, POISON_B, "FfnTailWideNoSlmK out");
        std::vector<float> hsr0(st_tot), hsc0(st_tot);
        for (int t = 0; t < W; ++t) {
            download(d.q, hsr0.data(), d_stout_r[t].data(), st_tot);
            download(d.q, hsc0.data(), d_stout_c[t].data(), st_tot);
            check_guards(hsc0, st_el, POISON_B, "FfnTailWideNoSlmK st_out");
            for (int c = 0; c < E; ++c)
                for (int k = 0; k < 3; ++k)
                    if (fbits(hsr0[GUARD_EL + static_cast<size_t>(off + c) * 3u + k]) !=
                        fbits(hsc0[GUARD_EL + static_cast<size_t>(off + c) * 3u + k]))
                        throw std::runtime_error("FfnTailWideNoSlmK st_out mismatch");
        }
        fill_u32(d.q, dffn_c.data(), te_tot, POISON_B);
        fill_u32(d.q, dout_c.data(), te_tot, POISON_B);
        for (int t = 0; t < W; ++t) fill_u32(d.q, d_stout_c[t].data(), st_tot, POISON_B);
    }
    ftfw::launch_wide<TW>(d.q, ftfw::WidePlan::make(wi)).wait_and_throw();

    // Host reference
    std::vector<float> hffn_h(te_tot, ffrom(POISON_B)), hout_h(te_tot, ffrom(POISON_B));
    ftfw::WideInput wih = wi;
    wih.y = hy.data(); wih.escale = has_escale ? hesc.data() : nullptr; wih.ids = has_escale ? hids.data() : nullptr;
    wih.wts = hwts.data(); wih.mr = h_mr_h.data(); wih.mr_host = h_mr_h.data(); wih.cw = hcw.data(); wih.fi = hfi.data();
    wih.ffn_out = hffn_h.data() + GUARD_EL; wih.out = hout_h.data() + GUARD_EL;
    ftfw::eval_wide_host(ftfw::WidePlan::make(wih));

    std::vector<float> hffn_r(te_tot), hffn_c(te_tot), hout_r(te_tot), hout_c(te_tot);
    download(d.q, hffn_r.data(), dffn_r.data(), te_tot);
    download(d.q, hffn_c.data(), dffn_c.data(), te_tot);
    download(d.q, hout_r.data(), dout_r.data(), te_tot);
    download(d.q, hout_c.data(), dout_c.data(), te_tot);

    char ctx[160];
    std::snprintf(ctx, sizeof(ctx), "FfnTailWideK<esc=%d,TW=%d> W=%d E=%d sz=%d", has_escale ? 1 : 0, TW, W, E, signed_zero ? 1 : 0);
    compare_exact_guarded(hffn_r, hffn_c, te_el, POISON_A, POISON_B, (std::string(ctx) + " ffn_out").c_str());
    compare_exact_guarded(hout_r, hout_c, te_el, POISON_A, POISON_B, (std::string(ctx) + " out").c_str());
    compare_exact_guarded(hffn_r, hffn_h, te_el, POISON_A, POISON_B, (std::string(ctx) + " host_ffn").c_str());
    compare_exact_guarded(hout_r, hout_h, te_el, POISON_A, POISON_B, (std::string(ctx) + " host_out").c_str());

    std::vector<float> hstr(st_tot), hstc(st_tot);
    for (int t = 0; t < W; ++t) {
        download(d.q, hstr.data(), d_stout_r[t].data(), st_tot);
        download(d.q, hstc.data(), d_stout_c[t].data(), st_tot);
        check_guards(hstr, st_el, POISON_A, ctx);
        check_guards(hstc, st_el, POISON_B, ctx);
        for (int c = 0; c < E; ++c) {
            for (int k = 0; k < 3; ++k) {
                const size_t idx = GUARD_EL + static_cast<size_t>(off + c) * 3u + k;
                if (fbits(hstr[idx]) != fbits(hstc[idx]) || fbits(hstc[idx]) != fbits(h_stout_h[t][idx])) {
                    throw std::runtime_error(std::string(ctx) + " st_out mismatch at t=" + std::to_string(t));
                }
            }
        }
    }
}

// ---- 4. Test FfnTailReuseFastK<HAS_ESCALE, IS_YSEG> vs fz::ffn_tail_reuse (and ftrp) ----

void test_ffn_tail_reuse_fast(Device &d, int M, int E, bool has_escale, bool is_yseg, bool use_st_tok,
                              bool signed_zero, uint64_t seed) {
    constexpr int NU = 8;
    constexpr int NSEG = 5;
    constexpr int MMAX = 8;
    constexpr int NEXP = 64;
    const int tiles = M * NU; // plenty of tiles
    const int off = 2 * 256 + E;
    const float scale = fz::conv_scale(false);
    const size_t K = static_cast<size_t>(M) * NU;
    const size_t ys_el = static_cast<size_t>(tiles) * NSEG * MMAX * static_cast<size_t>(E);
    const size_t y_el = K * static_cast<size_t>(E);
    const size_t te_el = static_cast<size_t>(M) * static_cast<size_t>(E);
    const size_t te_tot = GUARD_EL + te_el + GUARD_EL;
    const size_t st_el = static_cast<size_t>(off + E) * 3u;
    const size_t st_tot = GUARD_EL + st_el + GUARD_EL;
    const size_t sst = st_el + 17u; // non-trivial stride between rollback states
    const size_t st_tok_el = use_st_tok ? (static_cast<size_t>(M - 2) * sst + st_el) : 1u;
    const size_t st_tok_tot = GUARD_EL + st_tok_el + GUARD_EL;
    const size_t cw_el = static_cast<size_t>(E) * 4u;

    Rng rng(seed);
    std::vector<float> hys(is_yseg ? ys_el : 1u), hy(is_yseg ? 1u : y_el);
    std::vector<int32_t> hsloc(K), hids(K);
    std::vector<float> hwts(K), hesc(NEXP), hstin(st_el), hcw(cw_el), hfi(te_el);

    if (is_yseg) {
        for (float &v : hys) v = rng.next_f32(-0.8f, 0.8f);
        for (size_t s = 0; s < K; ++s) {
            const int tl = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(tiles));
            const int r = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(M));
            hsloc[s] = (tl << 4) | r;
        }
    } else {
        for (float &v : hy) v = rng.next_f32(-1.5f, 1.5f);
    }
    for (float &v : hwts) v = rng.next_f32(-1.0f, 1.0f);
    for (float &v : hesc) v = rng.next_f32(0.5f, 1.5f);
    for (float &v : hstin) v = rng.next_f32(-1.0f, 1.0f);
    for (float &v : hcw) v = rng.next_f32(-0.5f, 0.5f);
    for (float &v : hfi) v = rng.next_f32(-2.0f, 2.0f);
    for (int32_t &id : hids) id = static_cast<int32_t>(rng.next_u32() % NEXP);

    if (signed_zero) {
        // Force token 0 channels 0..15 to produce -0.0f across all 8 slots!
        for (int k = 0; k < NU; ++k) {
            hwts[k] = -1.0f;
            hesc[hids[k]] = 1.0f;
            if (is_yseg) {
                const int tl = hsloc[k] >> 4, r = hsloc[k] & 15;
                for (int c = 0; c < std::min(16, E); ++c) {
                    const size_t base = ftfw::ys_base_offset(tl, r, MMAX, E, c);
                    const size_t ss = ftfw::ys_seg_stride(MMAX, E);
                    for (int g = 0; g < NSEG; ++g) hys[base + static_cast<size_t>(g) * ss] = 0.0f;
                }
            } else {
                for (int c = 0; c < std::min(16, E); ++c) hy[static_cast<size_t>(k) * E + c] = 0.0f;
            }
        }
        for (int c = 0; c < std::min(16, E); ++c) {
            for (int k = 0; k < 3; ++k) hstin[(off + c) * 3 + k] = -0.0f;
            for (int i = 0; i < 4; ++i) hcw[static_cast<size_t>(c) * 4 + i] = -0.0f;
            hfi[c] = -0.0f;
        }
    }

    DevBuf<float> dys(d.q, is_yseg ? ys_el : 1u), dy(d.q, is_yseg ? 1u : y_el);
    DevBuf<int32_t> dsloc(d.q, K), dids(d.q, K);
    DevBuf<float> dwts(d.q, K), desc(d.q, NEXP), dstin(d.q, st_el), dcw(d.q, cw_el), dfi(d.q, te_el);
    DevBuf<float> dffn_r(d.q, te_tot), dffn_c(d.q, te_tot), dout_r(d.q, te_tot), dout_c(d.q, te_tot);
    DevBuf<float> dstout_r(d.q, st_tot), dstout_c(d.q, st_tot);
    DevBuf<float> dsttok_r(d.q, st_tok_tot), dsttok_c(d.q, st_tok_tot);

    if (is_yseg) { upload(d.q, dys.data(), hys.data(), ys_el); upload(d.q, dsloc.data(), hsloc.data(), K); }
    else { upload(d.q, dy.data(), hy.data(), y_el); }
    upload(d.q, dids.data(), hids.data(), K);
    upload(d.q, dwts.data(), hwts.data(), K);
    upload(d.q, desc.data(), hesc.data(), NEXP);
    upload(d.q, dstin.data(), hstin.data(), st_el);
    upload(d.q, dcw.data(), hcw.data(), cw_el);
    upload(d.q, dfi.data(), hfi.data(), te_el);

    fill_u32(d.q, dffn_r.data(), te_tot, POISON_A);
    fill_u32(d.q, dffn_c.data(), te_tot, POISON_B);
    fill_u32(d.q, dout_r.data(), te_tot, POISON_A);
    fill_u32(d.q, dout_c.data(), te_tot, POISON_B);
    fill_u32(d.q, dstout_r.data(), st_tot, POISON_A);
    fill_u32(d.q, dstout_c.data(), st_tot, POISON_B);
    fill_u32(d.q, dsttok_r.data(), st_tok_tot, POISON_A);
    fill_u32(d.q, dsttok_c.data(), st_tok_tot, POISON_B);

    // Incumbent fz::ffn_tail_reuse
    fz::YSeg yseg{};
    if (is_yseg) yseg = fz::YSeg{dys.data(), dsloc.data(), NSEG, MMAX};
    fz::ffn_tail_reuse(d.q, is_yseg ? nullptr : dy.data(), has_escale ? desc.data() : nullptr, dids.data(), dwts.data(),
                       NU, dstin.data(), dstout_r.data() + GUARD_EL, off, dcw.data(), scale,
                       dffn_r.data() + GUARD_EL, dfi.data(), dout_r.data() + GUARD_EL, E, M,
                       use_st_tok ? (dsttok_r.data() + GUARD_EL) : nullptr, use_st_tok ? sst : 0, yseg)
        .wait_and_throw();

    // Candidate FfnTailReuseFastK
    ftfw::ReuseInput ri{};
    if (is_yseg) {
        ri.ys = dys.data(); ri.sloc = dsloc.data(); ri.nseg = NSEG; ri.tiles = tiles; ri.mmax = MMAX;
        ri.ys_floats = ys_el; ri.sloc_i32 = K;
    } else {
        ri.y = dy.data(); ri.y_floats = y_el;
    }
    ri.escale = has_escale ? desc.data() : nullptr; ri.ids = has_escale ? dids.data() : nullptr;
    ri.wts = dwts.data(); ri.st_in = dstin.data(); ri.st_out = dstout_c.data() + GUARD_EL;
    ri.cw = dcw.data(); ri.fi = dfi.data(); ri.ffn_out = dffn_c.data() + GUARD_EL; ri.out = dout_c.data() + GUARD_EL;
    ri.st_tok = use_st_tok ? (dsttok_c.data() + GUARD_EL) : nullptr;
    ri.ntok = M; ri.E = E; ri.nu = NU; ri.n_expert = has_escale ? NEXP : 0; ri.off = off;
    ri.sst = use_st_tok ? sst : 0; ri.scale = scale;
    ri.ids_i32 = has_escale ? K : 0; ri.escale_floats = has_escale ? NEXP : 0;
    ri.wts_floats = K; ri.st_in_floats = st_el; ri.st_out_floats = st_el; ri.cw_floats = cw_el;
    ri.fi_floats = te_el; ri.ffn_out_floats = te_el; ri.out_floats = te_el;
    ri.st_tok_floats = use_st_tok ? st_tok_el : 0;
    ftfw::launch_reuse_fast(d.q, ftfw::ReusePlan::make(ri)).wait_and_throw();

    // Host reference
    std::vector<float> hffn_h(te_tot, ffrom(POISON_B)), hout_h(te_tot, ffrom(POISON_B));
    std::vector<float> hstout_h(st_tot, ffrom(POISON_B)), hsttok_h(st_tok_tot, ffrom(POISON_B));
    ftfw::ReuseInput rih = ri;
    if (is_yseg) { rih.ys = hys.data(); rih.sloc = hsloc.data(); } else { rih.y = hy.data(); }
    rih.escale = has_escale ? hesc.data() : nullptr; rih.ids = has_escale ? hids.data() : nullptr;
    rih.wts = hwts.data(); rih.st_in = hstin.data(); rih.st_out = hstout_h.data() + GUARD_EL;
    rih.cw = hcw.data(); rih.fi = hfi.data(); rih.ffn_out = hffn_h.data() + GUARD_EL; rih.out = hout_h.data() + GUARD_EL;
    rih.st_tok = use_st_tok ? (hsttok_h.data() + GUARD_EL) : nullptr;
    ftfw::eval_reuse_host(ftfw::ReusePlan::make(rih));

    std::vector<float> hffn_r(te_tot), hffn_c(te_tot), hout_r(te_tot), hout_c(te_tot);
    std::vector<float> hstout_r(st_tot), hstout_c(st_tot), hsttok_r(st_tok_tot), hsttok_c(st_tok_tot);
    download(d.q, hffn_r.data(), dffn_r.data(), te_tot);
    download(d.q, hffn_c.data(), dffn_c.data(), te_tot);
    download(d.q, hout_r.data(), dout_r.data(), te_tot);
    download(d.q, hout_c.data(), dout_c.data(), te_tot);
    download(d.q, hstout_r.data(), dstout_r.data(), st_tot);
    download(d.q, hstout_c.data(), dstout_c.data(), st_tot);
    download(d.q, hsttok_r.data(), dsttok_r.data(), st_tok_tot);
    download(d.q, hsttok_c.data(), dsttok_c.data(), st_tok_tot);

    char ctx[160];
    std::snprintf(ctx, sizeof(ctx), "FfnTailReuseFastK<esc=%d,yseg=%d> M=%d E=%d st_tok=%d sz=%d",
                  has_escale ? 1 : 0, is_yseg ? 1 : 0, M, E, use_st_tok ? 1 : 0, signed_zero ? 1 : 0);
    compare_exact_guarded(hffn_r, hffn_c, te_el, POISON_A, POISON_B, (std::string(ctx) + " ffn_out").c_str());
    compare_exact_guarded(hout_r, hout_c, te_el, POISON_A, POISON_B, (std::string(ctx) + " out").c_str());
    compare_exact_guarded(hffn_r, hffn_h, te_el, POISON_A, POISON_B, (std::string(ctx) + " host_ffn").c_str());
    compare_exact_guarded(hout_r, hout_h, te_el, POISON_A, POISON_B, (std::string(ctx) + " host_out").c_str());

    check_guards(hstout_r, st_el, POISON_A, ctx);
    check_guards(hstout_c, st_el, POISON_B, ctx);
    for (int c = 0; c < E; ++c) {
        for (int k = 0; k < 3; ++k) {
            const size_t idx = GUARD_EL + static_cast<size_t>(off + c) * 3u + k;
            if (fbits(hstout_r[idx]) != fbits(hstout_c[idx]) || fbits(hstout_c[idx]) != fbits(hstout_h[idx])) {
                throw std::runtime_error(std::string(ctx) + " st_out mismatch");
            }
        }
    }
    if (use_st_tok) {
        check_guards(hsttok_r, st_tok_el, POISON_A, ctx);
        check_guards(hsttok_c, st_tok_el, POISON_B, ctx);
        for (int t = 0; t < M - 1; ++t) {
            for (int c = 0; c < E; ++c) {
                for (int k = 0; k < 3; ++k) {
                    const size_t idx = GUARD_EL + static_cast<size_t>(t) * sst + static_cast<size_t>(off + c) * 3u + k;
                    if (fbits(hsttok_r[idx]) != fbits(hsttok_c[idx]) || fbits(hsttok_c[idx]) != fbits(hsttok_h[idx])) {
                        throw std::runtime_error(std::string(ctx) + " st_tok mismatch at t=" + std::to_string(t));
                    }
                }
            }
        }
    }
}

void test_negative_plans() {
    auto expect_throw = [](auto &&fn, const char *name) {
        bool threw = false;
        try { fn(); } catch (const std::invalid_argument &) { threw = true; }
        if (!threw) throw std::runtime_error(std::string("expected throw: ") + name);
    };
    std::array<cdfd::ModuleInput, 1> mi{};
    expect_throw([&] { (void)cdfd::DirectMPlan<1>::make(mi, 1, 16); }, "DirectMPlan ntok=1");
    expect_throw([&] { (void)cdfd::DirectMPlan<1>::make(mi, 9, 16); }, "DirectMPlan ntok=9");
    expect_throw([&] { (void)cdfd::DirectMPlan<1>::make(mi, 4, 8); }, "DirectMPlan rwg=8");
    expect_throw([&] { (void)cdfd::WidePlan<1>::make(mi, 8); }, "WidePlan ntok=8");
    expect_throw([&] { (void)cdfd::WidePlan<1>::make(mi, 33); }, "WidePlan ntok=33");

    ftfw::WideInput wi{};
    expect_throw([&] { (void)ftfw::WidePlan::make(wi); }, "WidePlan empty");
    ftfw::ReuseInput ri{};
    expect_throw([&] { (void)ftfw::ReusePlan::make(ri); }, "ReusePlan empty");
    std::printf("NEGATIVE_PLANS: PASS\n");
}

} // namespace

int main(int argc, char **argv) {
    try {
        int card = 1;
        if (argc > 1) card = std::atoi(argv[1]);
        else if (const char *e = std::getenv("INK_CARD")) card = std::atoi(e);
        Device d(card);
        std::printf("test_w60d_ctl_ffntail on card %d (%s)%s\n",
                    card, d.name().c_str(),
#ifdef INK_NO_FMA
                    " [INK_NO_FMA]"
#else
                    " [FMA]"
#endif
        );

        // 1. Fail-hard resource gate (0 B priv, 0 B spill) on ALL new kernels.
        gate_kernel_resource<cdfd::CtlDownFusedMDirectK<16, 3>>(d, "cdfd::CtlDownFusedMDirectK<16,3>");
        gate_kernel_resource<cdfd::CtlDownFusedMDirectK<16, 1>>(d, "cdfd::CtlDownFusedMDirectK<16,1>");
        gate_kernel_resource<cdfd::CtlDownWideTok2DirectK<32, 3>>(d, "cdfd::CtlDownWideTok2DirectK<32,3>");
        gate_kernel_resource<cdfd::CtlDownWideTok2DirectK<16, 1>>(d, "cdfd::CtlDownWideTok2DirectK<16,1>");
        gate_kernel_resource<ftfw::FfnTailWideK<false, 4>>(d, "ftfw::FfnTailWideK<false,4>");
        gate_kernel_resource<ftfw::FfnTailWideK<true, 4>>(d, "ftfw::FfnTailWideK<true,4>");
        gate_kernel_resource<ftfw::FfnTailWideK<false, 8>>(d, "ftfw::FfnTailWideK<false,8>");
        gate_kernel_resource<ftfw::FfnTailWideK<true, 8>>(d, "ftfw::FfnTailWideK<true,8>");
        gate_kernel_resource<ftfw::FfnTailWideNoSlmK<false, 8>>(d, "ftfw::FfnTailWideNoSlmK<false,8>");
        gate_kernel_resource<ftfw::FfnTailWideNoSlmK<true, 8>>(d, "ftfw::FfnTailWideNoSlmK<true,8>");
        gate_kernel_resource<ftfw::FfnTailReuseFastK<false, true>>(d, "ftfw::FfnTailReuseFastK<false,yseg>");
        gate_kernel_resource<ftfw::FfnTailReuseFastK<true, true>>(d, "ftfw::FfnTailReuseFastK<true,yseg>");
        gate_kernel_resource<ftfw::FfnTailReuseFastK<false, false>>(d, "ftfw::FfnTailReuseFastK<false,flat>");
        gate_kernel_resource<ftfw::FfnTailReuseFastK<true, false>>(d, "ftfw::FfnTailReuseFastK<true,flat>");
        std::printf("RESOURCE_GATE: PASS (all 12 kernels 0 B priv, 0 B spill)\n");

        // 2. Negative plan validation
        test_negative_plans();

        // 3. CtlDownFusedMDirectK<16, 3> and <16, 1> across M = 2..8
        for (int M : {2, 3, 4, 5, 6, 7, 8}) {
            test_ctl_down_direct_m<3>(d, M, 64, false, 0x60D100u + static_cast<uint64_t>(M * 17));
            test_ctl_down_direct_m<1>(d, M, 64, false, 0x60D200u + static_cast<uint64_t>(M * 19));
        }
        test_ctl_down_direct_m<3>(d, 8, 80, true, 0x60D301u);
        test_ctl_down_direct_m<1>(d, 6, 80, true, 0x60D302u);
        std::printf("CTL_DOWN_DIRECT_M: PASS (M=2..8, NM=1,3, adv/ld_z=80, 0-ULP)\n");

        // 4. CtlDownWideTok2DirectK<32, 3> and <16, 1> across W = 9..32
        for (int W : {9, 10, 15, 16, 17, 31, 32}) {
            test_ctl_down_wide_3bar<3>(d, W, 64, false, 0x60D400u + static_cast<uint64_t>(W * 23));
            test_ctl_down_wide_3bar<1>(d, W, 64, false, 0x60D500u + static_cast<uint64_t>(W * 29));
        }
        test_ctl_down_wide_3bar<3>(d, 31, 80, true, 0x60D601u);
        test_ctl_down_wide_3bar<1>(d, 17, 80, true, 0x60D602u);
        std::printf("CTL_DOWN_WIDE_3BAR: PASS (W=9,10,15,16,17,31,32, NM=1,3, adv/odd-tail, 0-ULP)\n");

        // 5. FfnTailWideK<HAS_ESCALE, TW> across W = 9, 13, 16, 17, 31, 32, E = 2304 & 2309, signed-zero
        for (bool esc : {false, true}) {
            for (int W : {9, 13, 16, 17, 31, 32}) {
                test_ffn_tail_wide<4>(d, W, 2304, esc, false, 0x60D700u + W * 31u + (esc ? 1u : 0u));
                test_ffn_tail_wide<8>(d, W, 2304, esc, false, 0x60D800u + W * 37u + (esc ? 1u : 0u));
            }
            test_ffn_tail_wide<4>(d, 17, 2309, esc, true, 0x60D901u + (esc ? 10u : 0u));
            test_ffn_tail_wide<8>(d, 31, 2309, esc, true, 0x60D902u + (esc ? 10u : 0u));
        }
        std::printf("FFN_TAIL_WIDE: PASS (TW=4,8, W=9..32, E=2304/2309, esc=0/1, signed-zero, 0-ULP)\n");

        // 6. FfnTailReuseFastK<HAS_ESCALE, IS_YSEG> across M = 2..8, st_tok null/non-null, signed-zero, E = 2304 & 2311
        for (bool esc : {false, true}) {
            for (bool yseg : {true, false}) {
                for (int M : {2, 3, 4, 5, 6, 7, 8}) {
                    const bool st_tok = (M >= 6) || (M == 3);
                    test_ffn_tail_reuse_fast(d, M, 2304, esc, yseg, st_tok, false,
                                             0x60DA00u + M * 41u + (esc ? 1u : 0u) + (yseg ? 2u : 0u));
                }
                // Partial-acceptance rollback (both st_tok=false & st_tok=true) + signed-zero + tail strip E=2311
                test_ffn_tail_reuse_fast(d, 8, 2304, esc, yseg, false, true, 0x60DB01u + (esc ? 1u : 0u) + (yseg ? 2u : 0u));
                test_ffn_tail_reuse_fast(d, 7, 2311, esc, yseg, true, true, 0x60DB11u + (esc ? 1u : 0u) + (yseg ? 2u : 0u));
            }
        }
        std::printf("FFN_TAIL_REUSE_FAST: PASS (M=2..8, yseg/flat, esc=0/1, st_tok=0/1, E=2304/2311, signed-zero, 0-ULP)\n");

        std::printf("ALL_TESTS_PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
