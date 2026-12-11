// test_w61d2.cpp: Comprehensive 0-ULP, guard-band, negative-plan, signed-zero, and resource gate test
// for Win 61D-2 (#61D-2a ctl_down_direct8, #61D-2b ctl_down_wide_tok4_tiled, #61D-3 ctl_out_norm_splitk).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include "../src/fused.hpp"
#include "../src/ops.hpp"
#include "../src/ctl_down_fused.hpp"
#include "../src/ctl_down_fused_m.hpp"
#include "../src/ctl_down_fused_wide.hpp"
#include "../src/ctl_out_pack64.hpp"
#include "../src/ctl_out_norm_fused.hpp"

#include "../src/ctl_down_direct8.hpp"
#include "../src/ctl_down_wide_tok4_tiled.hpp"
#include "../src/ctl_out_norm_splitk.hpp"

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

template <class KN>
void gate_resource(Device &d, const char *label, bool fail_hard = true) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    unsigned nargs = 0;
    try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    size_t spill = 0;
    const bool has_spill = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
    if (has_spill) spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    std::printf("[resource] %-48s args=%2u  priv=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
    if (fail_hard && (priv != 0u || (has_spill && spill != 0u))) {
        throw std::runtime_error(std::string("resource gate FAILED for ") + label);
    }
}

template <class Fn>
void expect_throw(const char *name, Fn &&fn) {
    bool threw = false;
    try { fn(); } catch (const std::invalid_argument &) { threw = true; }
    if (!threw) throw std::runtime_error(std::string("negative plan test did NOT throw: ") + name);
}

// ---- Negative Plan Tests ----

void test_negative_plans() {
    alignas(64) std::vector<float> a(32 * 2304, 0.0f), b(32 * 2304, 0.0f), z(32 * 64, 0.0f);
    alignas(64) std::vector<uint8_t> w(cdfd8::W_BYTES_F32H, 0u);

    auto base_d8 = [&]() -> cdfd8::ModuleInput {
        return {a.data(), b.data(), w.data(), z.data(),
                cdfd8::ROW_BYTES_F32H, cdfd8::ROWS, cdfd8::COLS, cdfd8::KIND_F32H, cdfd8::TYPE_F32,
                64, a.size(), b.size(), w.size(), z.size()};
    };
    expect_throw("d8 ntok=0", [&] { (void)cdfd8::Direct8Plan<1>::make({base_d8()}, 0, 8); });
    expect_throw("d8 ntok=9", [&] { (void)cdfd8::Direct8Plan<1>::make({base_d8()}, 9, 8); });
    expect_throw("d8 rwg=16", [&] { (void)cdfd8::Direct8Plan<1>::make({base_d8()}, 4, 16); });
    expect_throw("d8 eps<0", [&] { (void)cdfd8::Direct8Plan<1>::make({base_d8()}, 4, 8, -1e-6f); });
    expect_throw("d8 eps=NaN", [&] { (void)cdfd8::Direct8Plan<1>::make({base_d8()}, 4, 8, std::numeric_limits<float>::quiet_NaN()); });
    expect_throw("d8 null a", [&] { auto m = base_d8(); m.a = nullptr; (void)cdfd8::Direct8Plan<1>::make({m}, 4, 8); });
    expect_throw("d8 bad kind", [&] { auto m = base_d8(); m.kind = 0; (void)cdfd8::Direct8Plan<1>::make({m}, 4, 8); });
    expect_throw("d8 bad gtype", [&] { auto m = base_d8(); m.gtype = 1u; (void)cdfd8::Direct8Plan<1>::make({m}, 4, 8); });
    expect_throw("d8 bad ld_z", [&] { auto m = base_d8(); m.ld_z = 32; (void)cdfd8::Direct8Plan<1>::make({m}, 4, 8); });
    expect_throw("d8 misaligned W", [&] { auto m = base_d8(); m.W = w.data() + 2; (void)cdfd8::Direct8Plan<1>::make({m}, 4, 8); });
    expect_throw("d8 z overlaps a", [&] { auto m = base_d8(); m.z = a.data(); (void)cdfd8::Direct8Plan<1>::make({m}, 4, 8); });
    expect_throw("d8 z overlaps z", [&] {
        auto m0 = base_d8();
        (void)cdfd8::Direct8Plan<3>::make({m0, m0, m0}, 4, 8);
    });

    auto base_wt4 = [&]() -> cdfwt4::ModuleInput {
        return {a.data(), b.data(), w.data(), z.data(),
                cdfwt4::ROW_BYTES_F32H, cdfwt4::ROWS, cdfwt4::COLS, cdfwt4::KIND_F32H, cdfwt4::TYPE_F32,
                64, a.size(), b.size(), w.size(), z.size()};
    };
    expect_throw("wt4 ntok=8", [&] { (void)cdfwt4::WideTok4Plan<1>::make({base_wt4()}, 8, 16); });
    expect_throw("wt4 ntok=33", [&] { (void)cdfwt4::WideTok4Plan<1>::make({base_wt4()}, 33, 16); });
    expect_throw("wt4 nm=1 rwg=32", [&] { (void)cdfwt4::WideTok4Plan<1>::make({base_wt4()}, 16, 32); });
    expect_throw("wt4 nm=3 rwg=8", [&] { (void)cdfwt4::WideTok4Plan<3>::make({base_wt4(), base_wt4(), base_wt4()}, 16, 8); });
    expect_throw("wt4 small a_floats", [&] { auto m = base_wt4(); m.a_floats = 100; (void)cdfwt4::WideTok4Plan<1>::make({m}, 16, 16); });

    // PlanSplitFfn negative tests (64-byte aligned backing buffers)
    auto align64 = [](auto &vec) {
        uintptr_t p = reinterpret_cast<uintptr_t>(vec.data());
        uintptr_t a = (p + 63u) & ~uintptr_t(63u);
        return reinterpret_cast<decltype(vec.data())>(a);
    };
    std::vector<uint8_t> gf_raw(ctlnorm::F32_BYTES + 64, 0u);
    std::vector<float> x_raw(8 * 64 + 16, 0.0f), cur_raw(8 * 2304 + 16, 0.0f), msg_raw(8 * 2304 + 16, 0.0f);
    std::vector<float> nw_raw(2304 + 16, 1.0f), cy_raw(8 * 2304 + 16, 0.0f), y_raw(8 * 2304 + 16, 0.0f), ss_raw(8 * 16 + 16, 0.0f);
    std::vector<uint32_t> dc_raw(8 * 16 + 16, 0u);
    auto base_sk = [&]() -> ctlnorm_sk::SplitFfnSpec {
        ctlnorm_sk::SplitFfnSpec s{};
        s.g = align64(gf_raw); s.g_bytes = ctlnorm::F32_BYTES;
        s.f = align64(gf_raw); s.f_bytes = ctlnorm::F32_BYTES;
        s.x = align64(x_raw); s.ldx = 64; s.x_floats = 8 * 64;
        s.cur = align64(cur_raw); s.cur_floats = 8 * 2304;
        s.msg = align64(msg_raw); s.msg_floats = 8 * 2304;
        s.w = align64(nw_raw); s.w_floats = 2304;
        s.ctl_y = align64(cy_raw); s.ctl_y_floats = 8 * 2304;
        s.y = align64(y_raw); s.ldy = 2304; s.y_floats = 8 * 2304;
        s.ss_buf = align64(ss_raw); s.ss_floats = 8 * 16;
        s.done_ctr = align64(dc_raw); s.done_u32 = 8 * 16;
        s.packed_verified = true; s.nt = 4; s.eps = 1e-6f;
        return s;
    };
    expect_throw("sk packed_verified=false", [&] { auto s = base_sk(); s.packed_verified = false; (void)ctlnorm_sk::PlanSplitFfn::make(s); });
    expect_throw("sk nt=0", [&] { auto s = base_sk(); s.nt = 0; (void)ctlnorm_sk::PlanSplitFfn::make(s); });
    expect_throw("sk nt=9", [&] { auto s = base_sk(); s.nt = 9; (void)ctlnorm_sk::PlanSplitFfn::make(s); });
    expect_throw("sk ctl_y==cur", [&] { auto s = base_sk(); s.ctl_y = align64(cur_raw); (void)ctlnorm_sk::PlanSplitFfn::make(s); });
    expect_throw("sk g misaligned", [&] { auto s = base_sk(); s.g = align64(gf_raw) + 4; (void)ctlnorm_sk::PlanSplitFfn::make(s); });
    // y == cur MUST succeed!
    { auto s = base_sk(); s.y = align64(cur_raw); (void)ctlnorm_sk::PlanSplitFfn::make(s); }
    std::printf("[neg-plans] 22/22 negative & aliasing plan tests PASSED\n");
}

// ---- Test #61D-2a: CtlDownDirect8K ----

template <int RWG, int NM, bool RELOAD_L1>
void test_direct8_case(Device &d, int M, int ld_z, bool adversarial, uint64_t seed) {
    constexpr int E = cdfd8::E;
    constexpr int ROWS = cdfd8::ROWS;
    const size_t ab_el = static_cast<size_t>(M) * E;
    const size_t w_u16 = static_cast<size_t>(ROWS) * cdfd8::COLS;
    const size_t z_span = static_cast<size_t>(M - 1) * static_cast<size_t>(ld_z) + ROWS;
    const size_t z_tot = GUARD_EL + z_span + GUARD_EL;

    Rng rng(seed);
    std::array<std::vector<float>, NM> ha, hb, hzr, hzc, hzh;
    std::array<std::vector<uint16_t>, NM> hw;
    std::array<DevBuf<float>, NM> da, db, dzr, dzc;
    std::array<DevBuf<uint16_t>, NM> dw;

    for (int m = 0; m < NM; ++m) {
        ha[m].resize(ab_el); hb[m].resize(ab_el); hw[m].resize(w_u16);
        hzr[m].assign(z_tot, ffrom(POISON_A));
        hzc[m].assign(z_tot, ffrom(POISON_B));
        hzh[m].assign(z_tot, ffrom(POISON_B));
        for (size_t i = 0; i < ab_el; ++i) { ha[m][i] = rng.next_f32(-1.5f, 1.5f); hb[m][i] = rng.next_f32(-1.5f, 1.5f); }
        for (size_t i = 0; i < w_u16; ++i) hw[m][i] = rng.next_bf16_bits();
        if (adversarial) {
            for (int c = 0; c < E; ++c) { ha[m][c] = -0.0f; hb[m][c] = -0.0f; }
            if (M >= 2) {
                for (int c = 0; c < E; ++c) {
                    ha[m][E + c] = (c & 1) ? -1e-20f : 1e-20f;
                    hb[m][E + c] = (c & 1) ? -ffrom(0x00000001u) : ffrom(0x00000001u);
                }
            }
            for (int c = 0; c < cdfd8::COLS; ++c) hw[m][c] = 0x8000u; // -0.0f bf16
        }
        da[m] = DevBuf<float>(d.q, ab_el); db[m] = DevBuf<float>(d.q, ab_el);
        dw[m] = DevBuf<uint16_t>(d.q, w_u16);
        dzr[m] = DevBuf<float>(d.q, z_tot); dzc[m] = DevBuf<float>(d.q, z_tot);
        upload(d.q, da[m].data(), ha[m].data(), ab_el);
        upload(d.q, db[m].data(), hb[m].data(), ab_el);
        upload(d.q, dw[m].data(), hw[m].data(), w_u16);
        fill_u32(d.q, dzr[m].data(), z_tot, POISON_A);
        fill_u32(d.q, dzc[m].data(), z_tot, POISON_B);
    }

    std::array<cdfd8::ModuleInput, NM> cand_in{}, host_in{};
    for (int m = 0; m < NM; ++m) {
        const float *a_dev = (adversarial && NM == 3) ? da[0].data() : da[m].data();
        const float *a_hst = (adversarial && NM == 3) ? ha[0].data() : ha[m].data();
        cand_in[m] = {a_dev, db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzc[m].data() + GUARD_EL,
                      cdfd8::ROW_BYTES_F32H, ROWS, cdfd8::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd8::W_BYTES_F32H, z_span};
        host_in[m] = {a_hst, hb[m].data(), reinterpret_cast<const uint8_t *>(hw[m].data()), hzh[m].data() + GUARD_EL,
                      cdfd8::ROW_BYTES_F32H, ROWS, cdfd8::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfd8::W_BYTES_F32H, z_span};
    }

    // Incumbent launch
    if (M == 1) {
        std::array<cdf::ModuleInput, NM> inc1{};
        for (int m = 0; m < NM; ++m) {
            const float *a_dev = (adversarial && NM == 3) ? da[0].data() : da[m].data();
            inc1[m] = {a_dev, db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzr[m].data() + GUARD_EL,
                       cdf::ROW_BYTES_F32H, ROWS, cdf::COLS, K_F32H, G_F32, ab_el, ab_el, cdf::W_BYTES_F32H, ROWS};
        }
        constexpr int INC_RWG = (NM == 3) ? 8 : 2;
        cdf::launch_rwg<INC_RWG, NM>(d.q, cdf::Plan<NM>::make(inc1, INC_RWG, 1e-6f)).wait_and_throw();
    } else {
        std::array<cdfm::ModuleInput, NM> incm{};
        for (int m = 0; m < NM; ++m) {
            const float *a_dev = (adversarial && NM == 3) ? da[0].data() : da[m].data();
            incm[m] = {a_dev, db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzr[m].data() + GUARD_EL,
                       cdfm::ROW_BYTES_F32H, ROWS, cdfm::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfm::W_BYTES_F32H, z_span};
        }
        constexpr int INC_RWG = (NM == 3) ? 8 : 4;
        cdfm::launch_cfg<INC_RWG, NM, cdfm::Arm::TOK1>(d.q, cdfm::Plan<NM>::make(incm, M, INC_RWG, cdfm::Arm::TOK1, 1e-6f))
            .wait_and_throw();
    }

    cdfd8::launch_direct8<RWG, NM, RELOAD_L1>(d.q, cdfd8::Direct8Plan<NM>::make(cand_in, M, RWG, 1e-6f)).wait_and_throw();
    cdfd8::eval_direct8_host(cdfd8::Direct8Plan<NM>::make(host_in, M, RWG, 1e-6f));

    for (int m = 0; m < NM; ++m) {
        download(d.q, hzr[m].data(), dzr[m].data(), z_tot);
        download(d.q, hzc[m].data(), dzc[m].data(), z_tot);
        char ctx[128];
        std::snprintf(ctx, sizeof(ctx), "CtlDownDirect8K<%d,%d,%d> M=%d ld=%d adv=%d mod=%d",
                      RWG, NM, RELOAD_L1 ? 1 : 0, M, ld_z, adversarial ? 1 : 0, m);
        check_guards(hzr[m], z_span, POISON_A, ctx);
        check_guards(hzc[m], z_span, POISON_B, ctx);
        check_guards(hzh[m], z_span, POISON_B, ctx);
        for (int t = 0; t < M; ++t) {
            for (int r = 0; r < ROWS; ++r) {
                const size_t idx = GUARD_EL + static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(r);
                if (fbits(hzr[m][idx]) != fbits(hzc[m][idx]) || fbits(hzc[m][idx]) != fbits(hzh[m][idx])) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf), "%s t=%d r=%d mismatch: inc=0x%08x cand=0x%08x host=0x%08x",
                                  ctx, t, r, fbits(hzr[m][idx]), fbits(hzc[m][idx]), fbits(hzh[m][idx]));
                    throw std::runtime_error(buf);
                }
            }
            for (int pad = ROWS; pad < ld_z && t + 1 < M; ++pad) {
                const size_t idx = GUARD_EL + static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(pad);
                if (fbits(hzc[m][idx]) != POISON_B) throw std::runtime_error(std::string("stride pad corrupted: ") + ctx);
            }
        }
    }
}

// ---- Test #61D-2b: CtlDownWideTok4TiledK ----

template <int RWG, int NM, bool DOUBLE_BUF>
void test_wide_tok4_case(Device &d, int W, int ld_z, bool adversarial, uint64_t seed) {
    constexpr int E = cdfwt4::E;
    constexpr int ROWS = cdfwt4::ROWS;
    const size_t ab_el = static_cast<size_t>(W) * E;
    const size_t w_u16 = static_cast<size_t>(ROWS) * cdfwt4::COLS;
    const size_t z_span = static_cast<size_t>(W - 1) * static_cast<size_t>(ld_z) + ROWS;
    const size_t z_tot = GUARD_EL + z_span + GUARD_EL;

    Rng rng(seed);
    std::array<std::vector<float>, NM> ha, hb, hzr, hzc, hzh;
    std::array<std::vector<uint16_t>, NM> hw;
    std::array<DevBuf<float>, NM> da, db, dzr, dzc;
    std::array<DevBuf<uint16_t>, NM> dw;

    for (int m = 0; m < NM; ++m) {
        ha[m].resize(ab_el); hb[m].resize(ab_el); hw[m].resize(w_u16);
        hzr[m].assign(z_tot, ffrom(POISON_A));
        hzc[m].assign(z_tot, ffrom(POISON_B));
        hzh[m].assign(z_tot, ffrom(POISON_B));
        for (size_t i = 0; i < ab_el; ++i) { ha[m][i] = rng.next_f32(-1.5f, 1.5f); hb[m][i] = rng.next_f32(-1.5f, 1.5f); }
        for (size_t i = 0; i < w_u16; ++i) hw[m][i] = rng.next_bf16_bits();
        if (adversarial) {
            for (int c = 0; c < E; ++c) { ha[m][c] = -0.0f; hb[m][c] = -0.0f; }
            for (int c = 0; c < E; ++c) {
                ha[m][(W - 1) * E + c] = (c & 1) ? -1e-20f : 1e-20f;
                hb[m][(W - 1) * E + c] = (c & 1) ? -ffrom(0x00000001u) : ffrom(0x00000001u);
            }
            for (int c = 0; c < cdfwt4::COLS; ++c) hw[m][c] = 0x8000u;
        }
        da[m] = DevBuf<float>(d.q, ab_el); db[m] = DevBuf<float>(d.q, ab_el);
        dw[m] = DevBuf<uint16_t>(d.q, w_u16);
        dzr[m] = DevBuf<float>(d.q, z_tot); dzc[m] = DevBuf<float>(d.q, z_tot);
        upload(d.q, da[m].data(), ha[m].data(), ab_el);
        upload(d.q, db[m].data(), hb[m].data(), ab_el);
        upload(d.q, dw[m].data(), hw[m].data(), w_u16);
        fill_u32(d.q, dzr[m].data(), z_tot, POISON_A);
        fill_u32(d.q, dzc[m].data(), z_tot, POISON_B);
    }

    std::array<cdfw::ModuleInput, NM> inc_in{};
    std::array<cdfwt4::ModuleInput, NM> cand_in{}, host_in{};
    for (int m = 0; m < NM; ++m) {
        const float *a_dev = (adversarial && NM == 3) ? da[0].data() : da[m].data();
        const float *a_hst = (adversarial && NM == 3) ? ha[0].data() : ha[m].data();
        inc_in[m] = {a_dev, db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzr[m].data() + GUARD_EL,
                     cdfw::ROW_BYTES_F32H, ROWS, cdfw::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfw::W_BYTES_F32H, z_span};
        cand_in[m] = {a_dev, db[m].data(), reinterpret_cast<const uint8_t *>(dw[m].data()), dzc[m].data() + GUARD_EL,
                      cdfwt4::ROW_BYTES_F32H, ROWS, cdfwt4::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfwt4::W_BYTES_F32H, z_span};
        host_in[m] = {a_hst, hb[m].data(), reinterpret_cast<const uint8_t *>(hw[m].data()), hzh[m].data() + GUARD_EL,
                      cdfwt4::ROW_BYTES_F32H, ROWS, cdfwt4::COLS, K_F32H, G_F32, ld_z, ab_el, ab_el, cdfwt4::W_BYTES_F32H, z_span};
    }

    cdfw::launch_tok2<NM>(d.q, cdfw::Plan<NM>::make(inc_in, W, 1e-6f)).wait_and_throw();
    cdfwt4::launch_wide_tok4_tiled<RWG, NM, DOUBLE_BUF>(d.q, cdfwt4::WideTok4Plan<NM>::make(cand_in, W, RWG, 1e-6f)).wait_and_throw();
    cdfwt4::eval_wide_tok4_host(cdfwt4::WideTok4Plan<NM>::make(host_in, W, RWG, 1e-6f));

    for (int m = 0; m < NM; ++m) {
        download(d.q, hzr[m].data(), dzr[m].data(), z_tot);
        download(d.q, hzc[m].data(), dzc[m].data(), z_tot);
        char ctx[128];
        std::snprintf(ctx, sizeof(ctx), "CtlDownWideTok4TiledK<%d,%d,db=%d> W=%d ld=%d adv=%d mod=%d",
                      RWG, NM, DOUBLE_BUF ? 1 : 0, W, ld_z, adversarial ? 1 : 0, m);
        check_guards(hzr[m], z_span, POISON_A, ctx);
        check_guards(hzc[m], z_span, POISON_B, ctx);
        check_guards(hzh[m], z_span, POISON_B, ctx);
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
            for (int pad = ROWS; pad < ld_z && t + 1 < W; ++pad) {
                const size_t idx = GUARD_EL + static_cast<size_t>(t) * static_cast<size_t>(ld_z) + static_cast<size_t>(pad);
                if (fbits(hzc[m][idx]) != POISON_B) throw std::runtime_error(std::string("stride pad corrupted: ") + ctx);
            }
        }
    }
}

// ---- Test #61D-3: CtlOutNormSplitK<G> ----

template <int G>
void test_splitk_case(Device &d, int M, bool in_place, bool adversarial, uint64_t seed) {
    constexpr int E = ctlnorm_sk::ROWS;
    constexpr int R = ctlnorm_sk::COLS;
    const size_t x_el = static_cast<size_t>(M) * R;
    const size_t r_el = static_cast<size_t>(M) * E;
    const size_t y_tot = GUARD_EL + r_el + GUARD_EL;

    Rng rng(seed);
    auto align64 = [](auto &vec) {
        uintptr_t p = reinterpret_cast<uintptr_t>(vec.data());
        uintptr_t a = (p + 63u) & ~uintptr_t(63u);
        return reinterpret_cast<decltype(vec.data())>(a);
    };
    std::vector<uint8_t> hg_raw(ctlnorm::F32_BYTES + 64u, 0u), hf_raw(ctlnorm::F32_BYTES + 64u, 0u);
    uint8_t *hg = align64(hg_raw);
    uint8_t *hf = align64(hf_raw);
    {
        std::vector<uint16_t> hi_raw(static_cast<size_t>(E) * R + 32u, 0u);
        uint16_t *hi = align64(hi_raw);
        for (size_t i = 0; i < static_cast<size_t>(E) * R; ++i) hi[i] = rng.next_bf16_bits();
        if (adversarial) for (int c = 0; c < R; ++c) hi[c] = 0x8000u;
        std::memcpy(hg, hi, ctlnorm::HI16_BYTES);
        ctl64::repack_host(hi, reinterpret_cast<uint32_t *>(hg + ctlnorm::PACK_OFFSET), E, R);
        for (size_t i = 0; i < static_cast<size_t>(E) * R; ++i) hi[i] = rng.next_bf16_bits();
        std::memcpy(hf, hi, ctlnorm::HI16_BYTES);
        ctl64::repack_host(hi, reinterpret_cast<uint32_t *>(hf + ctlnorm::PACK_OFFSET), E, R);
    }
    std::vector<float> hx(x_el), hcur(r_el), hmsg(r_el), hw(E);
    for (auto &v : hx) v = rng.next_f32(-1.0f, 1.0f);
    for (auto &v : hcur) v = rng.next_f32(-1.5f, 1.5f);
    for (auto &v : hmsg) v = rng.next_f32(-1.5f, 1.5f);
    for (auto &v : hw) v = rng.next_f32(0.5f, 2.0f);
    if (adversarial) {
        for (int i = 0; i < E; ++i) { hcur[i] = -0.0f; hmsg[i] = -0.0f; }
        for (int i = 0; i < R; ++i) hx[i] = -0.0f;
    }

    DevBuf<uint8_t> dg(d.q, ctlnorm::F32_BYTES), df(d.q, ctlnorm::F32_BYTES);
    DevBuf<float> dx(d.q, x_el), dcur_r(d.q, r_el), dcur_c(d.q, y_tot), dmsg(d.q, r_el), dw(d.q, E);
    DevBuf<float> dcy_r(d.q, r_el), dcy_c(d.q, r_el), dyr(d.q, y_tot), dyc(d.q, y_tot);
    DevBuf<float> dss(d.q, ctlnorm_sk::ss_buf_floats(M));
    DevBuf<uint32_t> ddc(d.q, ctlnorm_sk::done_ctr_u32(M));

    upload(d.q, dg.data(), hg, ctlnorm::F32_BYTES);
    upload(d.q, df.data(), hf, ctlnorm::F32_BYTES);
    upload(d.q, dx.data(), hx.data(), x_el);
    upload(d.q, dcur_r.data(), hcur.data(), r_el);
    fill_u32(d.q, dcur_c.data(), y_tot, POISON_B);
    upload(d.q, dcur_c.data() + GUARD_EL, hcur.data(), r_el);
    upload(d.q, dmsg.data(), hmsg.data(), r_el);
    upload(d.q, dw.data(), hw.data(), E);
    fill_u32(d.q, dyr.data(), y_tot, POISON_A);
    fill_u32(d.q, dyc.data(), y_tot, POISON_B);
    d.q.fill<uint32_t>(ddc.data(), 0u, ctlnorm_sk::done_ctr_u32(M)).wait_and_throw();

    // Incumbent: ctl64::ctl_rows64 + ops::rms_norm
    CtlJobs cj{};
    cj.nj = 1; cj.nsg = E; cj.nt = M; cj.kind = K_F32H;
    cj.j[0].A = dg.data(); cj.j[0].B = df.data();
    cj.j[0].rb = static_cast<size_t>(R) * 2u; cj.j[0].rows = E; cj.j[0].cols = R;
    cj.j[0].x = dx.data(); cj.j[0].ldx = R; cj.j[0].sg0 = 0;
    cj.j[0].op = CtlOp{dcur_r.data(), dmsg.data(), dcy_r.data(), E};
    ctl64::ctl_rows64(d.q, cj, ctl64::CTL64_PACK16);
    ops::rms_norm(d.q, dcy_r.data(), dyr.data() + GUARD_EL, dw.data(), E, M, 1e-6f).wait_and_throw();

    // Candidate: launch 5 consecutive times (checking done_ctr auto-reset!)
    ctlnorm_sk::SplitFfnSpec sp{};
    sp.g = dg.data(); sp.g_bytes = ctlnorm::F32_BYTES;
    sp.f = df.data(); sp.f_bytes = ctlnorm::F32_BYTES;
    sp.x = dx.data(); sp.ldx = R; sp.x_floats = x_el;
    sp.cur = dcur_c.data() + GUARD_EL; sp.cur_floats = r_el;
    sp.msg = dmsg.data(); sp.msg_floats = r_el;
    sp.w = dw.data(); sp.w_floats = E;
    sp.ctl_y = dcy_c.data(); sp.ctl_y_floats = r_el;
    sp.y = in_place ? (dcur_c.data() + GUARD_EL) : (dyc.data() + GUARD_EL);
    sp.ldy = E; sp.y_floats = r_el;
    sp.ss_buf = dss.data(); sp.ss_floats = ctlnorm_sk::ss_buf_floats(M);
    sp.done_ctr = ddc.data(); sp.done_u32 = ctlnorm_sk::done_ctr_u32(M);
    sp.packed_verified = true; sp.nt = M; sp.eps = 1e-6f;
    auto plan = ctlnorm_sk::PlanSplitFfn::make(sp);

    const int n_reps = in_place ? 1 : 5;
    for (int rep = 0; rep < n_reps; ++rep) {
        ctlnorm_sk::launch_split_ffn<G>(d.q, plan);
    }
    d.q.wait_and_throw();

    std::vector<float> hyr(y_tot), hyc(y_tot);
    std::vector<uint32_t> hdc(ctlnorm_sk::done_ctr_u32(M));
    download(d.q, hyr.data(), dyr.data(), y_tot);
    download(d.q, hyc.data(), in_place ? dcur_c.data() : dyc.data(), y_tot);
    download(d.q, hdc.data(), ddc.data(), hdc.size());

    char ctx[128];
    std::snprintf(ctx, sizeof(ctx), "CtlOutNormSplitK<%d> M=%d inplace=%d adv=%d", G, M, in_place ? 1 : 0, adversarial ? 1 : 0);
    check_guards(hyr, r_el, POISON_A, ctx);
    check_guards(hyc, r_el, POISON_B, ctx);
    for (size_t i = 0; i < hdc.size(); ++i) {
        if (hdc[i] != 0u) throw std::runtime_error(std::string("done_ctr not reset to 0 in ") + ctx);
    }
    for (size_t i = 0; i < r_el; ++i) {
        if (fbits(hyr[GUARD_EL + i]) != fbits(hyc[GUARD_EL + i])) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s idx=%zu mismatch: inc=0x%08x cand=0x%08x",
                          ctx, i, fbits(hyr[GUARD_EL + i]), fbits(hyc[GUARD_EL + i]));
            throw std::runtime_error(buf);
        }
    }
}

} // namespace

int main() {
    try {
        Device d(0);
        std::printf("Device: %s\n", d.dev.get_info<sycl::info::device::name>().c_str());
#ifdef INK_NO_FMA
        std::printf("Build mode: -DINK_NO_FMA (-ffp-contract=off)\n");
#else
        std::printf("Build mode: FMA (-ffp-contract=off, explicit sycl::fma)\n");
#endif

        // 1. Resource gate (0 B priv / 0 B spill at grf_size<128>)
        gate_resource<cdfd8::CtlDownDirect8K<8, 1, false>>(d, "CtlDownDirect8K<8,1,regs>", true);
        gate_resource<cdfd8::CtlDownDirect8K<8, 3, false>>(d, "CtlDownDirect8K<8,3,regs>", true);
        gate_resource<cdfd8::CtlDownDirect8K<4, 1, false>>(d, "CtlDownDirect8K<4,1,regs>", true);
        gate_resource<cdfd8::CtlDownDirect8K<4, 1, true>>(d,  "CtlDownDirect8K<4,1,reload>", true);
        gate_resource<cdfwt4::CtlDownWideTok4TiledK<32, 3, false>>(d, "CtlDownWideTok4TiledK<32,3,1buf>", true);
        gate_resource<cdfwt4::CtlDownWideTok4TiledK<32, 3, true>>(d,  "CtlDownWideTok4TiledK<32,3,2buf>", true);
        gate_resource<cdfwt4::CtlDownWideTok4TiledK<16, 3, false>>(d, "CtlDownWideTok4TiledK<16,3,1buf>", true);
        gate_resource<cdfwt4::CtlDownWideTok4TiledK<16, 3, true>>(d,  "CtlDownWideTok4TiledK<16,3,2buf>", true);
        gate_resource<cdfwt4::CtlDownWideTok4TiledK<16, 1, false>>(d, "CtlDownWideTok4TiledK<16,1,1buf>", true);
        gate_resource<cdfwt4::CtlDownWideTok4TiledK<16, 1, true>>(d,  "CtlDownWideTok4TiledK<16,1,2buf>", true);
        gate_resource<ctlnorm_sk::CtlOutNormSplitK<2>>(d,  "CtlOutNormSplitK<2>", true);
        gate_resource<ctlnorm_sk::CtlOutNormSplitK<4>>(d,  "CtlOutNormSplitK<4>", true);
        gate_resource<ctlnorm_sk::CtlOutNormSplitK<8>>(d,  "CtlOutNormSplitK<8>", true);
        gate_resource<ctlnorm_sk::CtlOutNormSplitK<16>>(d, "CtlOutNormSplitK<16>", true);

        // 2. Negative Plan tests
        test_negative_plans();

        // 3. 0-ULP Exactness tests for #61D-2a
        int n_d8 = 0;
        for (int M = 1; M <= 8; ++M) {
            const int ld = (M == 1) ? 64 : ((M & 1) ? 64 : 96);
            test_direct8_case<8, 1, false>(d, M, ld, false, 0x1000u + M); ++n_d8;
            test_direct8_case<8, 1, false>(d, M, ld, true,  0x2000u + M); ++n_d8;
            test_direct8_case<8, 3, false>(d, M, ld, false, 0x3000u + M); ++n_d8;
            test_direct8_case<8, 3, false>(d, M, ld, true,  0x4000u + M); ++n_d8;
            test_direct8_case<4, 1, false>(d, M, ld, false, 0x5000u + M); ++n_d8;
            test_direct8_case<4, 1, true>(d,  M, ld, false, 0x6000u + M); ++n_d8;
            test_direct8_case<4, 1, true>(d,  M, ld, true,  0x7000u + M); ++n_d8;
        }
        std::printf("[0-ULP #61D-2a] %d/%d CtlDownDirect8K cases PASSED (0 diffs vs incumbent & host)\n", n_d8, n_d8);

        // 4. 0-ULP Exactness tests for #61D-2b
        int n_wt4 = 0;
        for (int W : {9, 10, 11, 12, 13, 15, 16, 17, 19, 24, 31, 32}) {
            const int ld = (W & 1) ? 64 : 80;
            test_wide_tok4_case<32, 3, false>(d, W, ld, false, 0xA000u + W); ++n_wt4;
            test_wide_tok4_case<32, 3, true>(d,  W, ld, false, 0xB000u + W); ++n_wt4;
            test_wide_tok4_case<16, 3, false>(d, W, ld, false, 0xC000u + W); ++n_wt4;
            test_wide_tok4_case<16, 3, true>(d,  W, ld, false, 0xD000u + W); ++n_wt4;
            test_wide_tok4_case<16, 1, false>(d, W, ld, false, 0xE000u + W); ++n_wt4;
            test_wide_tok4_case<16, 1, true>(d,  W, ld, false, 0xF000u + W); ++n_wt4;
        }
        // Adversarial signed-zero / subnormal / SWA aliasing tests across all W % 4 remainders
        for (int W : {9, 10, 11, 16, 31, 32}) {
            test_wide_tok4_case<32, 3, false>(d, W, 64, true, 0xAA00u + W); ++n_wt4;
            test_wide_tok4_case<32, 3, true>(d,  W, 64, true, 0xBB00u + W); ++n_wt4;
            test_wide_tok4_case<16, 1, false>(d, W, 64, true, 0xCC00u + W); ++n_wt4;
            test_wide_tok4_case<16, 1, true>(d,  W, 64, true, 0xDD00u + W); ++n_wt4;
        }
        std::printf("[0-ULP #61D-2b] %d/%d CtlDownWideTok4TiledK cases PASSED (0 diffs vs incumbent & host)\n", n_wt4, n_wt4);

        // 5. 0-ULP Exactness tests for #61D-3
        int n_sk = 0;
        for (int M : {1, 2, 3, 4, 5, 6, 7, 8}) {
            test_splitk_case<2>(d,  M, false, false, 0x10000u + M); ++n_sk;
            test_splitk_case<4>(d,  M, false, false, 0x11000u + M); ++n_sk;
            test_splitk_case<8>(d,  M, false, false, 0x12000u + M); ++n_sk;
            test_splitk_case<16>(d, M, false, false, 0x13000u + M); ++n_sk;
            test_splitk_case<2>(d,  M, true,  M == 1 || M == 8, 0x13800u + M); ++n_sk;
            test_splitk_case<4>(d,  M, true,  M == 1 || M == 4, 0x14000u + M); ++n_sk;
            test_splitk_case<8>(d,  M, true,  M == 1 || M == 8, 0x15000u + M); ++n_sk;
            test_splitk_case<16>(d, M, true,  M == 1 || M == 8, 0x16000u + M); ++n_sk;
        }
        std::printf("[0-ULP #61D-3]  %d/%d CtlOutNormSplitK cases PASSED (0 diffs vs ctl64+rms_norm, in-place + 5x reuse)\n", n_sk, n_sk);

        std::printf("ALL TESTS PASSED.\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
