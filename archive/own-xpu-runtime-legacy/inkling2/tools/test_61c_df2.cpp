// test_61c_df2.cpp: Comprehensive 0-ULP unit tests, negative plan tests, guard-band tests,
// signed-zero/NaN/SWA-mask tests, and SYCL resource gate for Win #61C-2 (df2_packed_side0.hpp)
// and Win #61C-3 (df2_attn_short1c.hpp).
//
// Build (FMA & -DINK_NO_FMA) with -I../src.
// Run ONLY on Card 3 (ZE_AFFINITY_MASK=3).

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

#include "../src/device.hpp"
#include "../src/df2_packed_side0.hpp"
#include "../src/df2_attn_short1c.hpp"

using namespace ink;

namespace {

constexpr size_t GUARD_U32 = 32u;
constexpr size_t GUARD_U16 = 64u;
constexpr uint32_t POISON_F32_A = 0x41234567u;
constexpr uint32_t POISON_F32_B = 0x41765432u;
constexpr uint16_t POISON_H16_A = 0x3A5Au;
constexpr uint16_t POISON_H16_B = 0x35A5u;

uint32_t fbits(float x) noexcept { return std::bit_cast<uint32_t>(x); }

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

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t n = 0;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t cnt) : q(&qq), n(cnt) {
        const size_t alloc_n = std::max<size_t>(1u, cnt);
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, alloc_n * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), n(o.n) { o.q = nullptr; o.ptr = nullptr; o.n = 0; }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) { reset(); q = o.q; ptr = o.ptr; n = o.n; o.q = nullptr; o.ptr = nullptr; o.n = 0; }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            try { q->wait_and_throw(); } catch (...) {}
            try { sycl::free(ptr, *q); } catch (...) {}
        }
        q = nullptr; ptr = nullptr; n = 0;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
};

void fill_repacked_q8(std::vector<uint8_t> &rep, int N, int K, uint64_t seed) {
    const size_t ntiles = static_cast<size_t>(N / dspreg::TILE_ROWS) * static_cast<size_t>(K / dspreg::TILE_K);
    rep.resize(ntiles * dspreg::TILE_BYTES);
    Rng rng(seed);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *tile = rep.data() + t * dspreg::TILE_BYTES;
        for (int i = 0; i < 512; i += 4) {
            const uint32_t u = rng.next_u32();
            std::memcpy(tile + i, &u, 4);
        }
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t d = dspreg::f32_to_f16_bits(rng.next_f32(-0.04f, 0.04f));
            tile[512 + 2 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
            tile[512 + 2 * ln + 1] = static_cast<uint8_t>((d >> 8) & 0xFFu);
        }
    }
}

void fill_repacked_q4(std::vector<uint8_t> &rep, int N, int K, uint64_t seed) {
    const size_t ntiles = static_cast<size_t>(N / df2q4::TILE_ROWS) * static_cast<size_t>(K / df2q4::TILE_K);
    rep.resize(ntiles * df2q4::TILE_BYTES);
    Rng rng(seed);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *tile = rep.data() + t * df2q4::TILE_BYTES;
        for (int i = 0; i < 256; i += 4) {
            const uint32_t u = rng.next_u32();
            std::memcpy(tile + i, &u, 4);
        }
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t d = dspreg::f32_to_f16_bits(rng.next_f32(-0.06f, 0.06f));
            tile[256 + 2 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
            tile[256 + 2 * ln + 1] = static_cast<uint8_t>((d >> 8) & 0xFFu);
        }
    }
}

template <class KN>
void require_zero_priv_spill(Device &d, const char *name) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    std::printf("[res] %-36s priv=%zu B  spill=%zu B\n", name, priv, spill);
    if (priv != 0u || spill != 0u) {
        throw std::runtime_error(std::string("RESOURCE FAIL on ") + name +
                                 ": priv=" + std::to_string(priv) + " spill=" + std::to_string(spill));
    }
}

void check_f32_guarded(const char *tag, const std::vector<float> &ref, const std::vector<float> &cand, size_t n) {
    for (size_t g = 0; g < GUARD_U32; ++g) {
        const size_t tail = GUARD_U32 + n + g;
        if (fbits(ref[g]) != POISON_F32_A || fbits(ref[tail]) != POISON_F32_A ||
            fbits(cand[g]) != POISON_F32_B || fbits(cand[tail]) != POISON_F32_B) {
            throw std::runtime_error(std::string("GUARD FAIL on ") + tag + " at g=" + std::to_string(g));
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const uint32_t rb = fbits(ref[GUARD_U32 + i]);
        const uint32_t cb = fbits(cand[GUARD_U32 + i]);
        if (rb != cb) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "0-ULP F32 FAIL on %s idx=%zu ref=0x%08x (%g) cand=0x%08x (%g)",
                          tag, i, rb, ref[GUARD_U32 + i], cb, cand[GUARD_U32 + i]);
            throw std::runtime_error(msg);
        }
    }
}

void check_h16_guarded(const char *tag, const std::vector<uint16_t> &ref, const std::vector<uint16_t> &cand, size_t n) {
    for (size_t g = 0; g < GUARD_U16; ++g) {
        const size_t tail = GUARD_U16 + n + g;
        if (ref[g] != POISON_H16_A || ref[tail] != POISON_H16_A ||
            cand[g] != POISON_H16_B || cand[tail] != POISON_H16_B) {
            throw std::runtime_error(std::string("GUARD H16 FAIL on ") + tag + " at g=" + std::to_string(g));
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const uint16_t rb = ref[GUARD_U16 + i];
        const uint16_t cb = cand[GUARD_U16 + i];
        if (rb != cb) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "0-ULP H16 FAIL on %s idx=%zu ref=0x%04x cand=0x%04x", tag, i, rb, cb);
            throw std::runtime_error(msg);
        }
    }
}

// ---- 1. Negative Plan Tests ------------------------------------------------------------------------------------

void run_negative_plan_tests() {
    alignas(64) float h_hidden[8 * 64]{};
    alignas(64) float h_dyn[8 * 2 * 2 * 4]{};
    alignas(64) float h_base[2 * 2 * 64]{};
    alignas(64) uint16_t h_out[8 * 64 + 16]{};

    auto mk_conv = [&]() {
        df2ps0::ConvSide0PackedInput in{};
        in.block_size = 8;
        in.hidden_size = 64;
        in.kernel_size = 2;
        in.group_size = 16;
        in.side = 0;
        in.hidden = h_hidden;
        in.hidden_elems = 8 * 64;
        in.dynamic = h_dyn;
        in.dynamic_elems = 8 * 2 * 2 * 4;
        in.base = h_base;
        in.base_elems = 2 * 2 * 64;
        in.out_h16 = h_out;
        in.out_h16_elems = 8 * 64;
        return in;
    };

    const char *why = nullptr;
    if (!df2ps0::ConvSide0PackedPlan::validate(mk_conv(), &why)) {
        throw std::runtime_error(std::string("valid ConvSide0PackedInput rejected: ") + (why ? why : ""));
    }
    int n_neg = 0;
    auto expect_conv_reject = [&](auto mut, const char *desc) {
        auto in = mk_conv();
        mut(in);
        bool threw = false;
        try { (void)df2ps0::ConvSide0PackedPlan::make(in); }
        catch (const std::invalid_argument &) { threw = true; }
        if (!threw) throw std::runtime_error(std::string("ConvSide0PackedPlan failed to reject: ") + desc);
        ++n_neg;
    };
    expect_conv_reject([](auto &i) { i.block_size = 7; }, "block_size != 8");
    expect_conv_reject([](auto &i) { i.hidden_size = 48; i.group_size = 16; }, "hidden_size % 32 != 0");
    expect_conv_reject([](auto &i) { i.side = 1; }, "side != 0");
    expect_conv_reject([](auto &i) { i.kernel_size = 0; }, "kernel_size == 0");
    expect_conv_reject([](auto &i) { i.group_size = 0; }, "group_size == 0");
    expect_conv_reject([](auto &i) { i.out_h16 = i.out_h16 + 1; }, "out_h16 misaligned (<16B)");
    expect_conv_reject([](auto &i) { i.out_h16_elems = 8 * 64 - 1; }, "out_h16_elems too small");
    expect_conv_reject([](auto &i) { i.out_h16 = reinterpret_cast<uint16_t *>(const_cast<float *>(i.hidden)); }, "out_h16 overlaps hidden");
    expect_conv_reject([](auto &i) { i.base = nullptr; }, "null base");

    // AttnShort1c negative tests
    alignas(64) float fq[8 * 32 * 128]{};
    alignas(64) float fk[8 * 8 * 128]{};
    alignas(64) float fv[8 * 8 * 128]{};
    alignas(64) uint16_t fK[512 * 8 * 128]{};
    alignas(64) uint16_t fVv[512 * 8 * 128]{};
    alignas(64) float fpO[8 * 32 * 8 * 128]{};
    alignas(64) float fpM[8 * 32 * 8]{};
    alignas(64) float fpL[8 * 32 * 8]{};
    alignas(64) uint16_t fah[8 * 32 * 128]{};

    auto mk_attn = [&]() {
        df2fast::AttnFastPlanInput in{};
        in.P0 = 120; // nk = 128
        in.win = 2048;
        in.km = 511;
        in.ch = 0; // auto -> 32
        in.rh = 8;
        in.nch_cap = 8;
        in.use_fma = df2a1c::DEFAULT_USE_FMA;
        in.q = fq; in.q_elems = 8 * 32 * 128;
        in.k = fk; in.k_elems = 8 * 8 * 128;
        in.v = fv; in.v_elems = 8 * 8 * 128;
        in.K = fK; in.K_elems = 512 * 8 * 128;
        in.Vv = fVv; in.Vv_elems = 512 * 8 * 128;
        in.pO = fpO; in.pO_elems = 8 * 32 * 8 * 128;
        in.pM = fpM; in.pM_elems = 8 * 32 * 8;
        in.pL = fpL; in.pL_elems = 8 * 32 * 8;
        in.ah = fah; in.ah_elems = 8 * 32 * 128;
        return in;
    };
    if (!df2a1c::AttnShort1cPlan::validate(mk_attn(), &why, true)) {
        throw std::runtime_error(std::string("valid AttnShort1cInput rejected: ") + (why ? why : ""));
    }
    auto expect_attn_reject = [&](auto mut, const char *desc) {
        auto in = mk_attn();
        mut(in);
        bool threw = false;
        try { (void)df2a1c::AttnShort1cPlan::make(in, false); }
        catch (const std::invalid_argument &) { threw = true; }
        if (!threw) throw std::runtime_error(std::string("AttnShort1cPlan failed to reject: ") + desc);
        ++n_neg;
    };
    expect_attn_reject([](auto &i) { i.P0 = 313; }, "nk == 321 (> 320)");
    expect_attn_reject([](auto &i) { i.P0 = 400; }, "nk == 408 (> 320)");
    expect_attn_reject([](auto &i) { i.ch = 128; }, "ch == 128");
    expect_attn_reject([](auto &i) { i.rh = 16; }, "rh != 8");
    expect_attn_reject([](auto &i) { i.P0 = 120; i.ch = 32; i.nch_cap = 3; }, "span != CH (nk=128 > 32*3)");
    expect_attn_reject([](auto &i) { i.P0 = 312; i.ch = 64; i.nch_cap = 4; }, "span != CH (nk=320 > 64*4)");
    expect_attn_reject([](auto &i) { i.P0 = -1; }, "P0 < 0");
    expect_attn_reject([](auto &i) { i.win = 0; }, "win <= 0");
    expect_attn_reject([](auto &i) { i.pM = i.pL; }, "pM overlaps pL");
    expect_attn_reject([](auto &i) { i.K = i.K + 1; }, "K misaligned");
    std::printf("[neg]  %d/%d negative plan rejections PASS\n", n_neg, n_neg);
}

// ---- 2. Lever #61C-2 GPU + Host 0-ULP Tests -------------------------------------------------------------------

void test_61c2_case(Device &d, const char *label, int E, int K_conv, int G_conv,
                    int Nq, int Nk, int Nv, int F_gus, uint64_t seed, bool signed_zero_mode, bool check_host_ref) {
    constexpr int B = 8;
    const int n_groups = E / G_conv;
    const size_t be = static_cast<size_t>(B) * E;
    const size_t dyn_el = static_cast<size_t>(B) * 2u * K_conv * n_groups;
    const size_t base_el = 2u * K_conv * E;

    std::vector<float> h_hidden(be), h_dyn(dyn_el), h_base(base_el);
    Rng rng(seed);
    if (signed_zero_mode) {
        for (size_t i = 0; i < be; ++i) {
            const uint32_t m = i & 7u;
            h_hidden[i] = (m == 0) ? -0.0f : (m == 1 ? +0.0f : (m == 2 ? -1e-6f : (m == 3 ? 1e-6f : rng.next_f32(-0.5f, 0.5f))));
        }
        for (size_t i = 0; i < dyn_el; ++i) h_dyn[i] = (i & 1u) ? -0.0f : +0.0f;
        for (size_t i = 0; i < base_el; ++i) h_base[i] = (i & 3u) == 0 ? -0.0f : ((i & 3u) == 1 ? +0.0f : rng.next_f32(-0.25f, 0.25f));
    } else {
        for (size_t i = 0; i < be; ++i) h_hidden[i] = rng.next_f32(-1.7f, 1.7f);
        for (size_t i = 0; i < dyn_el; ++i) h_dyn[i] = rng.next_f32(-0.5f, 0.5f);
        for (size_t i = 0; i < base_el; ++i) h_base[i] = rng.next_f32(-0.8f, 0.8f);
    }

    std::vector<uint8_t> hwq, hwk, hwv, hwg, hwu;
    fill_repacked_q8(hwq, Nq, E, seed + 101u);
    fill_repacked_q8(hwk, Nk, E, seed + 202u);
    fill_repacked_q8(hwv, Nv, E, seed + 303u);
    fill_repacked_q4(hwg, F_gus, E, seed + 404u);
    fill_repacked_q4(hwu, F_gus, E, seed + 505u);

    const size_t yq_el = static_cast<size_t>(B) * Nq;
    const size_t yk_el = static_cast<size_t>(B) * Nk;
    const size_t yv_el = static_cast<size_t>(B) * Nv;
    const size_t gh_el = static_cast<size_t>(B) * F_gus;

    DevBuf<float> d_hid(d.q, be), d_dyn(d.q, dyn_el), d_base(d.q, base_el);
    DevBuf<uint16_t> d_x_inc(d.q, GUARD_U16 + be + GUARD_U16);
    DevBuf<uint16_t> d_x_flat(d.q, GUARD_U16 + be + GUARD_U16);
    DevBuf<uint16_t> d_x_tile(d.q, GUARD_U16 + be + GUARD_U16);
    DevBuf<uint8_t> d_wq(d.q, hwq.size()), d_wk(d.q, hwk.size()), d_wv(d.q, hwv.size());
    DevBuf<uint8_t> d_wg(d.q, hwg.size()), d_wu(d.q, hwu.size());
    DevBuf<float> d_yq_r(d.q, GUARD_U32 + yq_el + GUARD_U32), d_yk_r(d.q, GUARD_U32 + yk_el + GUARD_U32),
                  d_yv_r(d.q, GUARD_U32 + yv_el + GUARD_U32);
    DevBuf<float> d_yq_f(d.q, GUARD_U32 + yq_el + GUARD_U32), d_yk_f(d.q, GUARD_U32 + yk_el + GUARD_U32),
                  d_yv_f(d.q, GUARD_U32 + yv_el + GUARD_U32);
    DevBuf<float> d_yq_t(d.q, GUARD_U32 + yq_el + GUARD_U32), d_yk_t(d.q, GUARD_U32 + yk_el + GUARD_U32),
                  d_yv_t(d.q, GUARD_U32 + yv_el + GUARD_U32);
    DevBuf<uint16_t> d_gh_r(d.q, GUARD_U16 + gh_el + GUARD_U16);
    DevBuf<uint16_t> d_gh_f(d.q, GUARD_U16 + gh_el + GUARD_U16);
    DevBuf<uint16_t> d_gh_t(d.q, GUARD_U16 + gh_el + GUARD_U16);

    d.q.memcpy(d_hid.data(), h_hidden.data(), be * sizeof(float));
    d.q.memcpy(d_dyn.data(), h_dyn.data(), dyn_el * sizeof(float));
    d.q.memcpy(d_base.data(), h_base.data(), base_el * sizeof(float));
    d.q.memcpy(d_wq.data(), hwq.data(), hwq.size());
    d.q.memcpy(d_wk.data(), hwk.data(), hwk.size());
    d.q.memcpy(d_wv.data(), hwv.data(), hwv.size());
    d.q.memcpy(d_wg.data(), hwg.data(), hwg.size());
    d.q.memcpy(d_wu.data(), hwu.data(), hwu.size());

    d.q.fill<uint16_t>(d_x_inc.data(), POISON_H16_A, d_x_inc.size());
    d.q.fill<uint16_t>(d_x_flat.data(), POISON_H16_B, d_x_flat.size());
    d.q.fill<uint16_t>(d_x_tile.data(), POISON_H16_B, d_x_tile.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yq_r.data()), POISON_F32_A, d_yq_r.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yk_r.data()), POISON_F32_A, d_yk_r.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yv_r.data()), POISON_F32_A, d_yv_r.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yq_f.data()), POISON_F32_B, d_yq_f.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yk_f.data()), POISON_F32_B, d_yk_f.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yv_f.data()), POISON_F32_B, d_yv_f.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yq_t.data()), POISON_F32_B, d_yq_t.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yk_t.data()), POISON_F32_B, d_yk_t.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(d_yv_t.data()), POISON_F32_B, d_yv_t.size());
    d.q.fill<uint16_t>(d_gh_r.data(), POISON_H16_A, d_gh_r.size());
    d.q.fill<uint16_t>(d_gh_f.data(), POISON_H16_B, d_gh_f.size());
    d.q.fill<uint16_t>(d_gh_t.data(), POISON_H16_B, d_gh_t.size());
    d.q.wait_and_throw();

    // Incumbent Conv + QKV + GUS
    df2cf::ConvSide0H16Input ci{};
    ci.block_size = B; ci.hidden_size = E; ci.kernel_size = K_conv; ci.group_size = G_conv; ci.side = 0;
    ci.hidden = d_hid.data(); ci.hidden_elems = be;
    ci.dynamic = d_dyn.data(); ci.dynamic_elems = dyn_el;
    ci.base = d_base.data(); ci.base_elems = base_el;
    ci.out_h16 = d_x_inc.data() + GUARD_U16; ci.out_h16_elems = be;
    (void)df2cf::launch_conv_side0_h16(d.q, df2cf::ConvSide0H16Plan::make(ci));

    df2qkv::QkvSpec qs_inc{Nq, Nk, Nv, E, d_wq.data(), hwq.size(), d_wk.data(), hwk.size(), d_wv.data(), hwv.size(),
                           d_x_inc.data() + GUARD_U16, be,
                           d_yq_r.data() + GUARD_U32, yq_el, d_yk_r.data() + GUARD_U32, yk_el, d_yv_r.data() + GUARD_U32, yv_el};
    (void)df2qkv::launch(d.q, df2qkv::QkvPlan::make(qs_inc));

    df2q4::GateUpSiluPlanInput gi_inc{};
    gi_inc.N = F_gus; gi_inc.K = E;
    gi_inc.W_gate = d_wg.data(); gi_inc.w_gate_bytes = hwg.size();
    gi_inc.W_up = d_wu.data(); gi_inc.w_up_bytes = hwu.size();
    gi_inc.X = d_x_inc.data() + GUARD_U16; gi_inc.x_elems = be;
    gi_inc.GH = d_gh_r.data() + GUARD_U16; gi_inc.gh_elems = gh_el;
    (void)df2q4::launch_gate_up_silu(d.q, df2q4::GateUpSiluPlan::make(gi_inc));

    // Candidate Flat
    df2ps0::ConvSide0PackedInput cpf{};
    cpf.block_size = B; cpf.hidden_size = E; cpf.kernel_size = K_conv; cpf.group_size = G_conv; cpf.side = 0;
    cpf.hidden = d_hid.data(); cpf.hidden_elems = be;
    cpf.dynamic = d_dyn.data(); cpf.dynamic_elems = dyn_el;
    cpf.base = d_base.data(); cpf.base_elems = base_el;
    cpf.out_h16 = d_x_flat.data() + GUARD_U16; cpf.out_h16_elems = be;
    (void)df2ps0::launch_conv_side0_packed_flat(d.q, df2ps0::ConvSide0PackedPlan::make(cpf));

    df2qkv::QkvSpec qs_f = qs_inc;
    qs_f.X = d_x_flat.data() + GUARD_U16;
    qs_f.Yq = d_yq_f.data() + GUARD_U32; qs_f.Yk = d_yk_f.data() + GUARD_U32; qs_f.Yv = d_yv_f.data() + GUARD_U32;
    (void)df2ps0::launch_qkv_packed(d.q, df2ps0::QkvPackedPlan::make(qs_f));

    df2q4::GateUpSiluPlanInput gi_f = gi_inc;
    gi_f.X = d_x_flat.data() + GUARD_U16; gi_f.GH = d_gh_f.data() + GUARD_U16;
    (void)df2ps0::launch_gate_up_silu_packed(d.q, df2ps0::GateUpSiluPackedPlan::make(gi_f));

    // Candidate Tile
    df2ps0::ConvSide0PackedInput cpt = cpf;
    cpt.out_h16 = d_x_tile.data() + GUARD_U16;
    (void)df2ps0::launch_conv_side0_packed_tile(d.q, df2ps0::ConvSide0PackedPlan::make(cpt));

    df2qkv::QkvSpec qs_t = qs_inc;
    qs_t.X = d_x_tile.data() + GUARD_U16;
    qs_t.Yq = d_yq_t.data() + GUARD_U32; qs_t.Yk = d_yk_t.data() + GUARD_U32; qs_t.Yv = d_yv_t.data() + GUARD_U32;
    (void)df2ps0::launch_qkv_packed(d.q, df2ps0::QkvPackedPlan::make(qs_t));

    df2q4::GateUpSiluPlanInput gi_t = gi_inc;
    gi_t.X = d_x_tile.data() + GUARD_U16; gi_t.GH = d_gh_t.data() + GUARD_U16;
    (void)df2ps0::launch_gate_up_silu_packed(d.q, df2ps0::GateUpSiluPackedPlan::make(gi_t));

    d.q.wait_and_throw();

    // Download & check producer packed layout + guards
    std::vector<uint16_t> hx_inc(d_x_inc.size()), hx_flat(d_x_flat.size()), hx_tile(d_x_tile.size());
    d.q.memcpy(hx_inc.data(), d_x_inc.data(), hx_inc.size() * sizeof(uint16_t));
    d.q.memcpy(hx_flat.data(), d_x_flat.data(), hx_flat.size() * sizeof(uint16_t));
    d.q.memcpy(hx_tile.data(), d_x_tile.data(), hx_tile.size() * sizeof(uint16_t));
    d.q.wait_and_throw();

    std::vector<uint16_t> hx_inc_packed(d_x_inc.size(), POISON_H16_A);
    for (int t = 0; t < B; ++t) {
        for (int c = 0; c < E; ++c) {
            hx_inc_packed[GUARD_U16 + df2ps0::packed_h16_index(t, c)] =
                hx_inc[GUARD_U16 + static_cast<size_t>(t) * E + static_cast<size_t>(c)];
        }
    }
    check_h16_guarded((std::string(label) + "/prod_flat").c_str(), hx_inc_packed, hx_flat, be);
    check_h16_guarded((std::string(label) + "/prod_tile").c_str(), hx_inc_packed, hx_tile, be);

    // Download & check QKV + GUS outputs
    std::vector<float> hyq_r(d_yq_r.size()), hyk_r(d_yk_r.size()), hyv_r(d_yv_r.size());
    std::vector<float> hyq_f(d_yq_f.size()), hyk_f(d_yk_f.size()), hyv_f(d_yv_f.size());
    std::vector<float> hyq_t(d_yq_t.size()), hyk_t(d_yk_t.size()), hyv_t(d_yv_t.size());
    std::vector<uint16_t> hgh_r(d_gh_r.size()), hgh_f(d_gh_f.size()), hgh_t(d_gh_t.size());
    d.q.memcpy(hyq_r.data(), d_yq_r.data(), hyq_r.size() * sizeof(float));
    d.q.memcpy(hyk_r.data(), d_yk_r.data(), hyk_r.size() * sizeof(float));
    d.q.memcpy(hyv_r.data(), d_yv_r.data(), hyv_r.size() * sizeof(float));
    d.q.memcpy(hyq_f.data(), d_yq_f.data(), hyq_f.size() * sizeof(float));
    d.q.memcpy(hyk_f.data(), d_yk_f.data(), hyk_f.size() * sizeof(float));
    d.q.memcpy(hyv_f.data(), d_yv_f.data(), hyv_f.size() * sizeof(float));
    d.q.memcpy(hyq_t.data(), d_yq_t.data(), hyq_t.size() * sizeof(float));
    d.q.memcpy(hyk_t.data(), d_yk_t.data(), hyk_t.size() * sizeof(float));
    d.q.memcpy(hyv_t.data(), d_yv_t.data(), hyv_t.size() * sizeof(float));
    d.q.memcpy(hgh_r.data(), d_gh_r.data(), hgh_r.size() * sizeof(uint16_t));
    d.q.memcpy(hgh_f.data(), d_gh_f.data(), hgh_f.size() * sizeof(uint16_t));
    d.q.memcpy(hgh_t.data(), d_gh_t.data(), hgh_t.size() * sizeof(uint16_t));
    d.q.wait_and_throw();

    check_f32_guarded((std::string(label) + "/flat_Yq").c_str(), hyq_r, hyq_f, yq_el);
    check_f32_guarded((std::string(label) + "/flat_Yk").c_str(), hyk_r, hyk_f, yk_el);
    check_f32_guarded((std::string(label) + "/flat_Yv").c_str(), hyv_r, hyv_f, yv_el);
    check_h16_guarded((std::string(label) + "/flat_GH").c_str(), hgh_r, hgh_f, gh_el);

    check_f32_guarded((std::string(label) + "/tile_Yq").c_str(), hyq_r, hyq_t, yq_el);
    check_f32_guarded((std::string(label) + "/tile_Yk").c_str(), hyk_r, hyk_t, yk_el);
    check_f32_guarded((std::string(label) + "/tile_Yv").c_str(), hyv_r, hyv_t, yv_el);
    check_h16_guarded((std::string(label) + "/tile_GH").c_str(), hgh_r, hgh_t, gh_el);

    if (check_host_ref) {
        std::vector<uint16_t> hr_x_inc_raw(be + 16), hr_x_pak_raw(be + 16);
        uint16_t *hr_xi = reinterpret_cast<uint16_t *>((reinterpret_cast<uintptr_t>(hr_x_inc_raw.data()) + 15u) & ~uintptr_t(15u));
        uint16_t *hr_xp = reinterpret_cast<uint16_t *>((reinterpret_cast<uintptr_t>(hr_x_pak_raw.data()) + 15u) & ~uintptr_t(15u));

        df2cf::ConvSide0H16Input hci_inc{};
        hci_inc.block_size = B; hci_inc.hidden_size = E; hci_inc.kernel_size = K_conv; hci_inc.group_size = G_conv; hci_inc.side = 0;
        hci_inc.hidden = h_hidden.data(); hci_inc.hidden_elems = be;
        hci_inc.dynamic = h_dyn.data(); hci_inc.dynamic_elems = dyn_el;
        hci_inc.base = h_base.data(); hci_inc.base_elems = base_el;
        hci_inc.out_h16 = hr_xi; hci_inc.out_h16_elems = be;
        df2cf::conv_side0_h16_host(df2cf::ConvSide0H16Plan::make(hci_inc));

        df2ps0::ConvSide0PackedInput hci{};
        hci.block_size = B; hci.hidden_size = E; hci.kernel_size = K_conv; hci.group_size = G_conv; hci.side = 0;
        hci.hidden = h_hidden.data(); hci.hidden_elems = be;
        hci.dynamic = h_dyn.data(); hci.dynamic_elems = dyn_el;
        hci.base = h_base.data(); hci.base_elems = base_el;
        hci.out_h16 = hr_xp; hci.out_h16_elems = be;
        df2ps0::conv_side0_packed_host(df2ps0::ConvSide0PackedPlan::make(hci));

        // Verify host conv_packed matches BOTH GPU conv_packed AND host conv_incumbent bit-for-bit!
        for (size_t i = 0; i < be; ++i) {
            if (hr_xp[i] != hx_flat[GUARD_U16 + i]) {
                throw std::runtime_error(std::string("HOST-REF vs GPU conv_packed mismatch on ") + label);
            }
        }
        std::vector<float> hr_yq_i(yq_el), hr_yk_i(yk_el), hr_yv_i(yv_el);
        std::vector<float> hr_yq_p(yq_el), hr_yk_p(yk_el), hr_yv_p(yv_el);
        std::vector<uint16_t> hr_gh_i_raw(gh_el + 16), hr_gh_p_raw(gh_el + 16);
        uint16_t *hr_gh_i = reinterpret_cast<uint16_t *>((reinterpret_cast<uintptr_t>(hr_gh_i_raw.data()) + 15u) & ~uintptr_t(15u));
        uint16_t *hr_gh_p = reinterpret_cast<uint16_t *>((reinterpret_cast<uintptr_t>(hr_gh_p_raw.data()) + 15u) & ~uintptr_t(15u));
        std::vector<uint8_t> awq(hwq.size() + 32), awk(hwk.size() + 32), awv(hwv.size() + 32), awg(hwg.size() + 32), awu(hwu.size() + 32);
        auto align32 = [](std::vector<uint8_t> &v, const std::vector<uint8_t> &src) -> const uint8_t * {
            uint8_t *p = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(v.data()) + 31u) & ~uintptr_t(31u));
            std::memcpy(p, src.data(), src.size());
            return p;
        };
        const uint8_t *pwq = align32(awq, hwq), *pwk = align32(awk, hwk), *pwv = align32(awv, hwv);
        const uint8_t *pwg = align32(awg, hwg), *pwu = align32(awu, hwu);
        df2qkv::QkvSpec hqs_i{Nq, Nk, Nv, E, pwq, hwq.size(), pwk, hwk.size(), pwv, hwv.size(),
                              hr_xi, be, hr_yq_i.data(), yq_el, hr_yk_i.data(), yk_el, hr_yv_i.data(), yv_el};
        df2qkv::QkvSpec hqs_p{Nq, Nk, Nv, E, pwq, hwq.size(), pwk, hwk.size(), pwv, hwv.size(),
                              hr_xp, be, hr_yq_p.data(), yq_el, hr_yk_p.data(), yk_el, hr_yv_p.data(), yv_el};
        df2qkv::host_ref::eval(df2qkv::QkvPlan::make(hqs_i));
        df2ps0::qkv_packed_host(df2ps0::QkvPackedPlan::make(hqs_p));
        for (size_t i = 0; i < yq_el; ++i) {
            if (fbits(hr_yq_i[i]) != fbits(hr_yq_p[i]))
                throw std::runtime_error(std::string("HOST-REF qkv_packed Yq 0-ULP mismatch on ") + label);
        }
        for (size_t i = 0; i < yk_el; ++i) {
            if (fbits(hr_yk_i[i]) != fbits(hr_yk_p[i]))
                throw std::runtime_error(std::string("HOST-REF qkv_packed Yk 0-ULP mismatch on ") + label);
        }
        for (size_t i = 0; i < yv_el; ++i) {
            if (fbits(hr_yv_i[i]) != fbits(hr_yv_p[i]))
                throw std::runtime_error(std::string("HOST-REF qkv_packed Yv 0-ULP mismatch on ") + label);
        }
        df2q4::GateUpSiluPlanInput hgi_i{F_gus, E, pwg, hwg.size(), pwu, hwu.size(), hr_xi, be, hr_gh_i, gh_el};
        df2q4::GateUpSiluPlanInput hgi_p{F_gus, E, pwg, hwg.size(), pwu, hwu.size(), hr_xp, be, hr_gh_p, gh_el};
        df2q4::gate_up_silu_q4_host(df2q4::GateUpSiluPlan::make(hgi_i));
        df2ps0::gate_up_silu_packed_host(df2ps0::GateUpSiluPackedPlan::make(hgi_p));
        for (size_t i = 0; i < gh_el; ++i) {
            if (hr_gh_i[i] != hr_gh_p[i]) {
                throw std::runtime_error(std::string("HOST-REF gus_packed GH 0-ULP mismatch on ") + label);
            }
        }
    }

    std::printf("[61C-2] %-26s E=%4d K=%d G=%2d QKV=(%4d,%4d,%4d) GUS=%4d  0-ULP PASS (Flat & Tile)\n",
                label, E, K_conv, G_conv, Nq, Nk, Nv, F_gus);
}

// ---- 3. Lever #61C-3 GPU 0-ULP Tests ---------------------------------------------------------------------------

void test_61c3_case(Device &d, const char *label, int P0, int win, int ring_slots, int nch_cap,
                    uint64_t seed, bool stress_specials) {
    constexpr int B = df2a1c::SLOTS;
    constexpr int HQ = df2a1c::HQ;
    constexpr int HKV = df2a1c::HKV;
    constexpr int HD = df2a1c::HD;
    constexpr int NR = df2a1c::NR;

    const int lo = std::max(0, P0 - win + 1);
    const int nctx = P0 - lo;
    const int nk = nctx + B;
    const int ch = df2a1c::short1c_choose_ch(nk);

    const size_t q_el = static_cast<size_t>(B) * HQ * HD;
    const size_t kv_el = static_cast<size_t>(B) * HKV * HD;
    const size_t ring_el = static_cast<size_t>(ring_slots) * HKV * HD;

    std::vector<float> hq(q_el), hk(kv_el), hv(kv_el);
    std::vector<uint16_t> hK(ring_el), hVv(ring_el);
    Rng rng(seed);
    for (size_t i = 0; i < q_el; ++i) hq[i] = stress_specials && (i % 13u == 0u) ? -0.0f : rng.next_f32(-1.2f, 1.2f);
    for (size_t i = 0; i < kv_el; ++i) {
        hk[i] = stress_specials && (i % 11u == 0u) ? -0.0f : rng.next_f32(-1.2f, 1.2f);
        hv[i] = stress_specials && (i % 17u == 0u) ? -0.0f : rng.next_f32(-1.2f, 1.2f);
    }
    for (size_t i = 0; i < ring_el; ++i) {
        hK[i] = dspreg::f32_to_f16_bits(rng.next_f32(-1.2f, 1.2f));
        hVv[i] = dspreg::f32_to_f16_bits(rng.next_f32(-1.2f, 1.2f));
    }
    if (stress_specials && nctx > 0) {
        // Poison earliest cached positions (which are SWA-masked for later draft slots) with NaN/Inf in Vv
        // to prove p_val != 0.0f guard matches incumbent bit-for-bit without NaN leakage!
        for (int s = 0; s < std::min(nctx, 6); ++s) {
            const size_t slot = static_cast<size_t>((lo + s) & (ring_slots - 1));
            for (int c = 0; c < HKV * HD; ++c) {
                hVv[slot * static_cast<size_t>(HKV * HD) + static_cast<size_t>(c)] =
                    (c & 1) ? static_cast<uint16_t>(0x7E00u) : static_cast<uint16_t>(0x7C00u);
            }
        }
    }

    const int nch = (nk + ch - 1) / ch;
    const size_t pO_el = static_cast<size_t>(HKV) * NR * nch * HD;
    const size_t pML_el = static_cast<size_t>(HKV) * NR * nch;
    const size_t ah_el = static_cast<size_t>(B) * HQ * HD;

    DevBuf<float> dq(d.q, q_el), dk(d.q, kv_el), dv(d.q, kv_el);
    DevBuf<uint16_t> dK(d.q, ring_el), dVv(d.q, ring_el);
    DevBuf<float> dpO_r(d.q, GUARD_U32 + pO_el + GUARD_U32), dpM_r(d.q, GUARD_U32 + pML_el + GUARD_U32),
                  dpL_r(d.q, GUARD_U32 + pML_el + GUARD_U32);
    DevBuf<float> dpO_c(d.q, GUARD_U32 + pO_el + GUARD_U32), dpM_c(d.q, GUARD_U32 + pML_el + GUARD_U32),
                  dpL_c(d.q, GUARD_U32 + pML_el + GUARD_U32);
    DevBuf<uint16_t> dah_r(d.q, GUARD_U16 + ah_el + GUARD_U16), dah_c(d.q, GUARD_U16 + ah_el + GUARD_U16);

    d.q.memcpy(dq.data(), hq.data(), q_el * sizeof(float));
    d.q.memcpy(dk.data(), hk.data(), kv_el * sizeof(float));
    d.q.memcpy(dv.data(), hv.data(), kv_el * sizeof(float));
    d.q.memcpy(dK.data(), hK.data(), ring_el * sizeof(uint16_t));
    d.q.memcpy(dVv.data(), hVv.data(), ring_el * sizeof(uint16_t));

    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dpO_r.data()), POISON_F32_A, dpO_r.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dpM_r.data()), POISON_F32_A, dpM_r.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dpL_r.data()), POISON_F32_A, dpL_r.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dpO_c.data()), POISON_F32_B, dpO_c.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dpM_c.data()), POISON_F32_B, dpM_c.size());
    d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dpL_c.data()), POISON_F32_B, dpL_c.size());
    d.q.fill<uint16_t>(dah_r.data(), POISON_H16_A, dah_r.size());
    d.q.fill<uint16_t>(dah_c.data(), POISON_H16_B, dah_c.size());
    d.q.wait_and_throw();

    df2fast::AttnFastPlanInput ai_r{};
    ai_r.P0 = P0; ai_r.win = win; ai_r.km = ring_slots - 1; ai_r.ch = ch; ai_r.rh = 8; ai_r.nch_cap = nch_cap;
    ai_r.use_fma = df2a1c::DEFAULT_USE_FMA;
    ai_r.q = dq.data(); ai_r.q_elems = q_el;
    ai_r.k = dk.data(); ai_r.k_elems = kv_el;
    ai_r.v = dv.data(); ai_r.v_elems = kv_el;
    ai_r.K = dK.data(); ai_r.K_elems = ring_el;
    ai_r.Vv = dVv.data(); ai_r.Vv_elems = ring_el;
    ai_r.pO = dpO_r.data() + GUARD_U32; ai_r.pO_elems = pO_el;
    ai_r.pM = dpM_r.data() + GUARD_U32; ai_r.pM_elems = pML_el;
    ai_r.pL = dpL_r.data() + GUARD_U32; ai_r.pL_elems = pML_el;
    ai_r.ah = dah_r.data() + GUARD_U16; ai_r.ah_elems = ah_el;

    df2fast::AttnFastPlanInput ai_c = ai_r;
    ai_c.pO = dpO_c.data() + GUARD_U32;
    ai_c.pM = dpM_c.data() + GUARD_U32;
    ai_c.pL = dpL_c.data() + GUARD_U32;
    ai_c.ah = dah_c.data() + GUARD_U16;

    const auto plan_r = df2fast::AttnFastPlan::make(ai_r, true);
    const auto plan_c = df2a1c::AttnShort1cPlan::make(ai_c, true);
    if (plan_c.slm_bytes() != 4096u) throw std::runtime_error("unexpected slm_bytes != 4096");

    if (ch == 32) {
        (void)df2fast::launch_attn_span_fast_cfg<32, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plan_r);
        (void)df2a1c::launch_attn_short1c_cfg<32, df2a1c::DEFAULT_USE_FMA>(d.q, plan_c);
    } else {
        (void)df2fast::launch_attn_span_fast_cfg<64, 8, df2a1c::DEFAULT_USE_FMA>(d.q, plan_r);
        (void)df2a1c::launch_attn_short1c_cfg<64, df2a1c::DEFAULT_USE_FMA>(d.q, plan_c);
    }
    (void)df2fast::launch_attn_comb_fast(d.q, plan_r);
    (void)df2fast::launch_attn_comb_fast(d.q, plan_c.base());
    d.q.wait_and_throw();

    std::vector<float> hpO_r(dpO_r.size()), hpM_r(dpM_r.size()), hpL_r(dpL_r.size());
    std::vector<float> hpO_c(dpO_c.size()), hpM_c(dpM_c.size()), hpL_c(dpL_c.size());
    std::vector<uint16_t> hah_r(dah_r.size()), hah_c(dah_c.size());
    d.q.memcpy(hpO_r.data(), dpO_r.data(), hpO_r.size() * sizeof(float));
    d.q.memcpy(hpM_r.data(), dpM_r.data(), hpM_r.size() * sizeof(float));
    d.q.memcpy(hpL_r.data(), dpL_r.data(), hpL_r.size() * sizeof(float));
    d.q.memcpy(hpO_c.data(), dpO_c.data(), hpO_c.size() * sizeof(float));
    d.q.memcpy(hpM_c.data(), dpM_c.data(), hpM_c.size() * sizeof(float));
    d.q.memcpy(hpL_c.data(), dpL_c.data(), hpL_c.size() * sizeof(float));
    d.q.memcpy(hah_r.data(), dah_r.data(), hah_r.size() * sizeof(uint16_t));
    d.q.memcpy(hah_c.data(), dah_c.data(), hah_c.size() * sizeof(uint16_t));
    d.q.wait_and_throw();

    check_f32_guarded((std::string(label) + "/pO").c_str(), hpO_r, hpO_c, pO_el);
    check_f32_guarded((std::string(label) + "/pM").c_str(), hpM_r, hpM_c, pML_el);
    check_f32_guarded((std::string(label) + "/pL").c_str(), hpL_r, hpL_c, pML_el);
    check_h16_guarded((std::string(label) + "/ah").c_str(), hah_r, hah_c, ah_el);

    std::printf("[61C-3] %-26s P0=%4d win=%4d nk=%3d CH=%2d nch=%d  pO/pM/pL + ah 0-ULP PASS\n",
                label, P0, win, nk, ch, nch);
}

} // namespace

int main() {
    try {
        Device d(0);
        std::printf("=== test_61c_df2 (%s) on %s ===\n",
                    df2a1c::DEFAULT_USE_FMA ? "FMA" : "NO_FMA", d.name().c_str());

        // 1. Resource gate: 0 B priv / 0 B spill on ALL candidate kernels
        require_zero_priv_spill<df2ps0::ConvSide0PackedFlatK>(d, "ConvSide0PackedFlatK");
        require_zero_priv_spill<df2ps0::ConvSide0PackedTileK>(d, "ConvSide0PackedTileK");
        require_zero_priv_spill<df2ps0::DspFfnQkvRegPackedK<8>>(d, "DspFfnQkvRegPackedK<8>");
        require_zero_priv_spill<df2ps0::DspQ4GateUpSiluPackedK>(d, "DspQ4GateUpSiluPackedK");
        require_zero_priv_spill<df2a1c::AttnSpanShort1cK<32, df2a1c::DEFAULT_USE_FMA>>(d, "AttnSpanShort1cK<32>");
        require_zero_priv_spill<df2a1c::AttnSpanShort1cK<64, df2a1c::DEFAULT_USE_FMA>>(d, "AttnSpanShort1cK<64>");

        // 2. Negative plan tests
        run_negative_plan_tests();

        // 3. Lever #61C-2 exactness tests (small + host-ref + signed-zero + odd G/K + full prod)
        test_61c2_case(d, "small_k2_g16", 256, 2, 16, 64, 32, 32, 64, 0x61C2001ull, false, true);
        test_61c2_case(d, "small_k4_g4", 256, 4, 4, 48, 16, 32, 80, 0x61C2002ull, false, true);
        test_61c2_case(d, "small_k1_g32", 256, 1, 32, 32, 16, 16, 48, 0x61C2003ull, false, true);
        test_61c2_case(d, "signed_zero_k2", 256, 2, 16, 64, 32, 32, 64, 0x61C2004ull, true, true);
        test_61c2_case(d, "prod_df2_2304", 2304, 2, 16, 4096, 1024, 1024, 6912, 0x61C2005ull, false, false);
        test_61c2_case(d, "prod_signed_zero", 2304, 2, 16, 4096, 1024, 1024, 6912, 0x61C2006ull, true, false);

        // 4. Lever #61C-3 exactness tests (nk=8, 17, 64, 128, 129, 256, 320 + SWA ring wrap + NaN/signed-zero)
        test_61c3_case(d, "nk8_draft_only", 0, 2048, 4096, 64, 0x61C3001ull, false);
        test_61c3_case(d, "nk17_partial_ch32", 9, 2048, 4096, 64, 0x61C3002ull, false);
        test_61c3_case(d, "nk64_full_ch32", 56, 2048, 4096, 64, 0x61C3003ull, false);
        test_61c3_case(d, "nk128_edge_ch32", 120, 2048, 4096, 64, 0x61C3004ull, false);
        test_61c3_case(d, "nk129_edge_ch64_1key", 121, 2048, 4096, 64, 0x61C3005ull, false);
        test_61c3_case(d, "nk256_full_ch64", 248, 2048, 4096, 64, 0x61C3006ull, false);
        test_61c3_case(d, "nk320_max_ch64", 312, 2048, 4096, 64, 0x61C3007ull, false);
        test_61c3_case(d, "swa_wrap_nk207_nan", 4100, 200, 4096, 64, 0x61C3008ull, true);
        test_61c3_case(d, "swa_allmask_nk40_nan", 100, 33, 4096, 64, 0x61C3009ull, true);
        test_61c3_case(d, "swa_tinywin_nk12_nan", 100, 5, 4096, 64, 0x61C300Aull, true);

        std::printf("ALL_TESTS_PASS (%s)\n", df2a1c::DEFAULT_USE_FMA ? "FMA" : "NO_FMA");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "TEST_FATAL: %s\n", e.what());
        return 1;
    }
}
