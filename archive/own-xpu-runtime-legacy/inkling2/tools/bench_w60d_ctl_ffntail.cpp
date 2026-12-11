// bench_w60d_ctl_ffntail.cpp: Tier-1 cold-L2 16-round paired ABBA microbenchmark on Card 1
// for Mega-Win #60 Track D Builder #60D:
//   - Lever #1a: CtlDownFusedMDirectK<16, 3> vs cdfm::CtlDownFusedMK<8, 3, TOK1> (24 launches/step, M=3..8)
//   - Lever #1b: CtlDownFusedMDirectK<16, 1> & cdfm<8,1> vs cdfm::CtlDownFusedMK<4, 1, TOK1> (24 launches/step, M=3..8)
//   - Lever #1c: CtlDownWideTok2DirectK<32, 3> & <16, 1> (3-bar) vs cdfw::CtlDownWideTok2K (4-bar) (24 launches/step, W=16,32)
//   - Lever #3a: FfnTailWideK<HAS_ESCALE, TW=4/8> vs fz::ffn_tail (48 launches/step, W=16,32 mrows)
//   - Lever #3b: FfnTailReuseFastK<HAS_ESCALE, IS_YSEG> vs fz::ffn_tail_reuse & ftrp::FfnTailPar2BarK<4>
//                (48 launches/step: 44 YSeg escale=true + 4 flat escale=false, with st_tok rollback, M=3..8)

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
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

constexpr int MODEL_E = 2304;
constexpr int MODEL_ROWS = 64;
constexpr int MODEL_COLS = 2 * MODEL_E;
constexpr int CTL_LAUNCHES = 24;
constexpr int FFN_LAUNCHES = 48;
constexpr int FFN_YSEG_APPS = 44;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

int parse_env_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    if (!v) return def;
    errno = 0;
    char *end = nullptr;
    long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < lo || x > hi)
        throw std::invalid_argument(std::string("invalid ") + name);
    return static_cast<int>(x);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    uint16_t next_bf16() noexcept {
        return static_cast<uint16_t>(std::bit_cast<uint32_t>(next_f32(-1.0f, 1.0f)) >> 16);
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
    size_t size() const noexcept { return count; }
};

struct L2FlushK {
    uint32_t *buf;
    size_t n;
    uint32_t salt;
    void operator()(sycl::id<1> idx) const {
        const size_t i = idx[0];
        if (i < n) buf[i] = buf[i] ^ salt;
    }
};

void flush_l2(sycl::queue &q, DevBuf<uint32_t> &fbuf, uint32_t salt) {
    q.parallel_for(sycl::range<1>(fbuf.size()), L2FlushK{fbuf.data(), fbuf.size(), salt}).wait_and_throw();
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

template <class KN>
void check_resource(Device &d, const char *label, bool fail_hard) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    unsigned nargs = 0;
    try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    size_t spill = 0;
    if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size))
        spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    std::printf("[resource] %-42s args=%2u  priv=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
    if (fail_hard && (priv != 0u || spill != 0u)) {
        throw std::runtime_error(std::string("resource gate FAILED: ") + label);
    }
}

template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, const char *label, int rounds,
                   FInc &&run_inc, FCand &&run_cand) {
    // Warmup
    flush_l2(q, fbuf, 0x11111111u);
    run_inc();
    flush_l2(q, fbuf, 0x22222222u);
    run_cand();

    std::vector<double> va, vb, vd;
    va.reserve(static_cast<size_t>(rounds));
    vb.reserve(static_cast<size_t>(rounds));
    vd.reserve(static_cast<size_t>(rounds));
    int wins = 0;
    for (int r = 0; r < rounds; ++r) {
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 1));
        const double a1 = run_inc();
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 2));
        const double b1 = run_cand();
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 3));
        const double b2 = run_cand();
        flush_l2(q, fbuf, static_cast<uint32_t>(r * 4 + 4));
        const double a2 = run_inc();
        const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
        va.push_back(ma); vb.push_back(mb); vd.push_back(ma - mb);
        if (mb < ma) ++wins;
    }
    const double med_a = median_val(va);
    const double med_b = median_val(vb);
    const double med_d = median_val(vd); // +us = faster
    const double pct = (med_a > 0.0) ? (100.0 * med_d / med_a) : 0.0;
    std::printf("%-42s | %7.1f us | %7.1f us | %+7.1f us (%+5.1f%%) | %2d/%-2d\n",
                label, med_a, med_b, med_d, pct, wins, rounds);
}

// ---- Lever #1: ctl_down_fused3 / ctl_down_fused1 (DF2 M=3..8) & ctl_down_fused*_w (Wide W=16,32) ----

void bench_ctl_down(Device &d, DevBuf<uint32_t> &fbuf, int rounds) {
    std::printf("\n=== LEVER #1: ctl_down_direct_m.hpp (24 launches/step, cold-L2 ABBA) ===\n");
    std::printf("%-42s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------+------------+------------+--------------------+------\n");

    // Allocate 24 distinct layers x 3 modules of weights (24*3*589824 B = 42.5 MiB) + max 32 tokens of a/b/z.
    constexpr int MAX_TOK = 32;
    constexpr size_t W_U16 = static_cast<size_t>(MODEL_ROWS) * MODEL_COLS;
    constexpr size_t AB_EL = static_cast<size_t>(MAX_TOK) * MODEL_E;
    constexpr size_t Z_EL = static_cast<size_t>(MAX_TOK) * MODEL_ROWS;

    DevBuf<uint16_t> dW(d.q, static_cast<size_t>(CTL_LAUNCHES) * 3u * W_U16);
    DevBuf<float> dA(d.q, static_cast<size_t>(CTL_LAUNCHES) * 3u * AB_EL);
    DevBuf<float> dB(d.q, static_cast<size_t>(CTL_LAUNCHES) * 3u * AB_EL);
    DevBuf<float> dZ(d.q, static_cast<size_t>(CTL_LAUNCHES) * 3u * Z_EL);

    // Initialize weights and activations
    Rng rng(0x60D10001u);
    {
        std::vector<uint16_t> hw(3u * W_U16);
        std::vector<float> hab(3u * AB_EL);
        for (uint16_t &v : hw) v = rng.next_bf16();
        for (float &v : hab) v = rng.next_f32(-1.0f, 1.0f);
        for (int l = 0; l < CTL_LAUNCHES; ++l) {
            d.q.memcpy(dW.data() + static_cast<size_t>(l) * 3u * W_U16, hw.data(), hw.size() * sizeof(uint16_t));
            d.q.memcpy(dA.data() + static_cast<size_t>(l) * 3u * AB_EL, hab.data(), hab.size() * sizeof(float));
            d.q.memcpy(dB.data() + static_cast<size_t>(l) * 3u * AB_EL, hab.data(), hab.size() * sizeof(float));
        }
        d.q.wait_and_throw();
    }

    auto make_mod_cdfm = [&](int l, int m, int ntok) -> cdfm::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(ntok) * MODEL_E;
        const size_t z_f = static_cast<size_t>(ntok) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfm::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfm::W_BYTES_F32H, z_f};
    };
    auto make_mod_cdfd = [&](int l, int m, int ntok) -> cdfd::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(ntok) * MODEL_E;
        const size_t z_f = static_cast<size_t>(ntok) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfd::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfd::W_BYTES_F32H, z_f};
    };
    auto make_mod_cdfw = [&](int l, int m, int ntok) -> cdfw::ModuleInput {
        const size_t idx = static_cast<size_t>(l * 3 + m);
        const size_t ab_f = static_cast<size_t>(ntok) * MODEL_E;
        const size_t z_f = static_cast<size_t>(ntok) * MODEL_ROWS;
        return {dA.data() + idx * AB_EL, dB.data() + idx * AB_EL,
                reinterpret_cast<const uint8_t *>(dW.data() + idx * W_U16), dZ.data() + idx * Z_EL,
                cdfw::ROW_BYTES_F32H, MODEL_ROWS, MODEL_COLS, K_F32H, G_F32, MODEL_ROWS, ab_f, ab_f,
                cdfw::W_BYTES_F32H, z_f};
    };

    // 1a. DF2 NM=3 (M=3..8): cdfm<8,3,TOK1> vs cdfd<16,3>
    for (int M : {3, 4, 5, 6, 7, 8}) {
        std::vector<cdfm::Plan<3>> inc_pl;
        std::vector<cdfd::DirectMPlan<3>> cnd_pl;
        for (int l = 0; l < CTL_LAUNCHES; ++l) {
            std::array<cdfm::ModuleInput, 3> mi = {make_mod_cdfm(l, 0, M), make_mod_cdfm(l, 1, M), make_mod_cdfm(l, 2, M)};
            std::array<cdfd::ModuleInput, 3> ci = {make_mod_cdfd(l, 0, M), make_mod_cdfd(l, 1, M), make_mod_cdfd(l, 2, M)};
            inc_pl.push_back(cdfm::Plan<3>::make(mi, M, 8, cdfm::Arm::TOK1, 1e-6f));
            cnd_pl.push_back(cdfd::DirectMPlan<3>::make(ci, M, 16, 1e-6f));
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "ctl_down3 M=%d (cdfm<8> vs direct<16>)", M);
        run_abba_cold(d.q, fbuf, lbl, rounds,
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfm::launch_cfg<8, 3, cdfm::Arm::TOK1>(d.q, inc_pl[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            },
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfd::launch_direct_m<16, 3>(d.q, cnd_pl[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            });
    }

    // 1b. DF2 NM=1 (M=3..8): cdfm<4,1,TOK1> vs cdfd<16,1> (and also vs cdfm<8,1,TOK1>)
    for (int M : {3, 4, 5, 6, 7, 8}) {
        std::vector<cdfm::Plan<1>> inc4_pl, inc8_pl;
        std::vector<cdfd::DirectMPlan<1>> cnd16_pl;
        for (int l = 0; l < CTL_LAUNCHES; ++l) {
            std::array<cdfm::ModuleInput, 1> mi = {make_mod_cdfm(l, 0, M)};
            std::array<cdfd::ModuleInput, 1> ci = {make_mod_cdfd(l, 0, M)};
            inc4_pl.push_back(cdfm::Plan<1>::make(mi, M, 4, cdfm::Arm::TOK1, 1e-6f));
            inc8_pl.push_back(cdfm::Plan<1>::make(mi, M, 8, cdfm::Arm::TOK1, 1e-6f));
            cnd16_pl.push_back(cdfd::DirectMPlan<1>::make(ci, M, 16, 1e-6f));
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "ctl_down1 M=%d (cdfm<4> vs direct<16>)", M);
        run_abba_cold(d.q, fbuf, lbl, rounds,
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfm::launch_cfg<4, 1, cdfm::Arm::TOK1>(d.q, inc4_pl[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            },
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfd::launch_direct_m<16, 1>(d.q, cnd16_pl[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            });
        if (M <= 6) {
            std::snprintf(lbl, sizeof(lbl), "ctl_down1 M=%d (cdfm<4> vs cdfm<8>)", M);
            run_abba_cold(d.q, fbuf, lbl, rounds,
                [&] {
                    const double t0 = ink::now_s();
                    for (int l = 0; l < CTL_LAUNCHES; ++l) cdfm::launch_cfg<4, 1, cdfm::Arm::TOK1>(d.q, inc4_pl[l]);
                    d.q.wait_and_throw();
                    return (ink::now_s() - t0) * 1e6;
                },
                [&] {
                    const double t0 = ink::now_s();
                    for (int l = 0; l < CTL_LAUNCHES; ++l) cdfm::launch_cfg<8, 1, cdfm::Arm::TOK1>(d.q, inc8_pl[l]);
                    d.q.wait_and_throw();
                    return (ink::now_s() - t0) * 1e6;
                });
        }
    }

    // 1c. Wide TOK2 3-bar (W=16, 32, NM=3 and NM=1)
    for (int W : {16, 32}) {
        std::vector<cdfw::Plan<3>> inc3;
        std::vector<cdfd::WidePlan<3>> cnd3;
        std::vector<cdfw::Plan<1>> inc1;
        std::vector<cdfd::WidePlan<1>> cnd1;
        for (int l = 0; l < CTL_LAUNCHES; ++l) {
            inc3.push_back(cdfw::Plan<3>::make({make_mod_cdfw(l, 0, W), make_mod_cdfw(l, 1, W), make_mod_cdfw(l, 2, W)}, W, 1e-6f));
            cnd3.push_back(cdfd::WidePlan<3>::make({make_mod_cdfd(l, 0, W), make_mod_cdfd(l, 1, W), make_mod_cdfd(l, 2, W)}, W, 1e-6f));
            inc1.push_back(cdfw::Plan<1>::make({make_mod_cdfw(l, 0, W)}, W, 1e-6f));
            cnd1.push_back(cdfd::WidePlan<1>::make({make_mod_cdfd(l, 0, W)}, W, 1e-6f));
        }
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "ctl_down3_w W=%d (4-bar vs 3-bar)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds,
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfw::launch_tok2<3>(d.q, inc3[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            },
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfd::launch_wide_tok2_3bar<3>(d.q, cnd3[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            });
        std::snprintf(lbl, sizeof(lbl), "ctl_down1_w W=%d (4-bar vs 3-bar)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds,
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfw::launch_tok2<1>(d.q, inc1[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            },
            [&] {
                const double t0 = ink::now_s();
                for (int l = 0; l < CTL_LAUNCHES; ++l) cdfd::launch_wide_tok2_3bar<1>(d.q, cnd1[l]);
                d.q.wait_and_throw();
                return (ink::now_s() - t0) * 1e6;
            });
    }
}

// ---- Lever #3a: FfnTailWideK (Wide W=16, 32 mrows, 48 launches/step) ----

void bench_ffn_tail_wide(Device &d, DevBuf<uint32_t> &fbuf, int rounds) {
    std::printf("\n=== LEVER #3a: FfnTailWideK<HAS_ESCALE, TW> (48 launches/step, cold-L2 ABBA) ===\n");
    std::printf("%-42s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------+------------+------------+--------------------+------\n");

    constexpr int E = MODEL_E;
    constexpr int NU = 8;
    constexpr int NEXP = 64;
    constexpr int OFF = 2 * 256 + E;
    constexpr int NBANKS = 12; // 12 distinct banks across 48 launches -> huge cold footprint
    const float scale = fz::conv_scale(false);

    for (int W : {16, 32}) {
        const size_t K = static_cast<size_t>(W) * NU;
        const size_t y_el = K * E;
        const size_t te_el = static_cast<size_t>(W) * E;
        const size_t st_el = static_cast<size_t>(OFF + E) * 3u;
        const size_t cw_el = static_cast<size_t>(E) * 4u;

        DevBuf<float> dy(d.q, NBANKS * y_el);
        DevBuf<float> dwts(d.q, NBANKS * K);
        DevBuf<int32_t> dids(d.q, NBANKS * K);
        DevBuf<float> desc(d.q, NBANKS * NEXP);
        DevBuf<float> dcw(d.q, NBANKS * cw_el);
        DevBuf<float> dfi(d.q, NBANKS * te_el);
        DevBuf<float> dffn(d.q, NBANKS * te_el);
        DevBuf<float> dout(d.q, NBANKS * te_el);
        DevBuf<float> dst_in(d.q, NBANKS * static_cast<size_t>(W) * st_el);
        DevBuf<float> dst_out(d.q, NBANKS * static_cast<size_t>(W) * st_el);
        DevBuf<fz::SeqRow> dmr(d.q, NBANKS * static_cast<size_t>(W));

        Rng rng(0x60D3A000u + static_cast<uint64_t>(W));
        std::vector<fz::SeqRow> hmr(NBANKS * static_cast<size_t>(W));
        {
            std::vector<float> hy(y_el), hwts(K), hesc(NEXP), hcw(cw_el), hfi(te_el), hst(st_el);
            std::vector<int32_t> hids(K);
            for (float &v : hy) v = rng.next_f32(-1.0f, 1.0f);
            for (float &v : hwts) v = rng.next_f32(-1.0f, 1.0f);
            for (float &v : hesc) v = rng.next_f32(0.5f, 1.5f);
            for (float &v : hcw) v = rng.next_f32(-0.5f, 0.5f);
            for (float &v : hfi) v = rng.next_f32(-1.0f, 1.0f);
            for (float &v : hst) v = rng.next_f32(-1.0f, 1.0f);
            for (int32_t &id : hids) id = static_cast<int32_t>(rng.next_u32() % NEXP);

            for (int b = 0; b < NBANKS; ++b) {
                d.q.memcpy(dy.data() + b * y_el, hy.data(), y_el * sizeof(float));
                d.q.memcpy(dwts.data() + b * K, hwts.data(), K * sizeof(float));
                d.q.memcpy(dids.data() + b * K, hids.data(), K * sizeof(int32_t));
                d.q.memcpy(desc.data() + b * NEXP, hesc.data(), NEXP * sizeof(float));
                d.q.memcpy(dcw.data() + b * cw_el, hcw.data(), cw_el * sizeof(float));
                d.q.memcpy(dfi.data() + b * te_el, hfi.data(), te_el * sizeof(float));
                for (int t = 0; t < W; ++t) {
                    const size_t idx = (static_cast<size_t>(b) * W + t);
                    d.q.memcpy(dst_in.data() + idx * st_el, hst.data(), st_el * sizeof(float));
                    hmr[idx] = {dst_in.data() + idx * st_el, dst_out.data() + idx * st_el, nullptr, nullptr, nullptr, t, 0};
                }
            }
            d.q.memcpy(dmr.data(), hmr.data(), hmr.size() * sizeof(fz::SeqRow));
            d.q.wait_and_throw();
        }

        // Build 48 plans (44 HAS_ESCALE=true + 4 HAS_ESCALE=false, matching Inkling-2-Mini 48 apps)
        std::vector<ftfw::WidePlan> plans;
        plans.reserve(FFN_LAUNCHES);
        for (int a = 0; a < FFN_LAUNCHES; ++a) {
            const int b = a % NBANKS;
            const bool esc = (a < FFN_YSEG_APPS);
            ftfw::WideInput wi{};
            wi.y = dy.data() + b * y_el;
            wi.escale = esc ? (desc.data() + b * NEXP) : nullptr;
            wi.ids = esc ? (dids.data() + b * K) : nullptr;
            wi.wts = dwts.data() + b * K;
            wi.mr = dmr.data() + b * W;
            wi.cw = dcw.data() + b * cw_el;
            wi.fi = dfi.data() + b * te_el;
            wi.ffn_out = dffn.data() + b * te_el;
            wi.out = dout.data() + b * te_el;
            wi.ntok = W; wi.E = E; wi.nu = NU; wi.n_expert = esc ? NEXP : 0; wi.off = OFF; wi.scale = scale;
            wi.y_floats = y_el; wi.ids_i32 = esc ? K : 0; wi.escale_floats = esc ? NEXP : 0;
            wi.wts_floats = K; wi.mr_rows = W; wi.mr_host = hmr.data() + b * W; wi.st_slot_floats = st_el;
            wi.cw_floats = cw_el; wi.fi_floats = te_el;
            wi.ffn_out_floats = te_el; wi.out_floats = te_el;
            plans.push_back(ftfw::WidePlan::make(wi));
        }

        auto run_inc = [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) {
                const int b = a % NBANKS;
                const bool esc = (a < FFN_YSEG_APPS);
                fz::ffn_tail(d.q, dy.data() + b * y_el, esc ? (desc.data() + b * NEXP) : nullptr,
                             dids.data() + b * K, dwts.data() + b * K, NU, nullptr, nullptr, OFF,
                             dcw.data() + b * cw_el, scale, dffn.data() + b * te_el, dfi.data() + b * te_el,
                             dout.data() + b * te_el, E, W, nullptr, 0, dmr.data() + b * W, {});
            }
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "ffn_tail_wide W=%d (fz vs WideK TW=8)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) ftfw::launch_wide<8>(d.q, plans[a]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });

        std::snprintf(lbl, sizeof(lbl), "ffn_tail_wide W=%d (fz vs WideK TW=4)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) ftfw::launch_wide<4>(d.q, plans[a]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });

        // Realistic ink_run_multi layout: shared engine scratch (y/fi/ffn_out/out bank 0, hot in L2 after moe_down)
        // + distinct per-app cold conv weights & per-row conv states across all 12 banks, with 36 MiB L2 flush before each half.
        std::vector<ftfw::WidePlan> plans_live;
        plans_live.reserve(FFN_LAUNCHES);
        for (int a = 0; a < FFN_LAUNCHES; ++a) {
            const int b = a % NBANKS;
            const bool esc = (a < FFN_YSEG_APPS);
            ftfw::WideInput wi{};
            wi.y = dy.data();
            wi.escale = esc ? (desc.data() + b * NEXP) : nullptr;
            wi.ids = esc ? dids.data() : nullptr;
            wi.wts = dwts.data();
            wi.mr = dmr.data() + b * W;
            wi.cw = dcw.data() + b * cw_el;
            wi.fi = dfi.data();
            wi.ffn_out = dffn.data();
            wi.out = dout.data();
            wi.ntok = W; wi.E = E; wi.nu = NU; wi.n_expert = esc ? NEXP : 0; wi.off = OFF; wi.scale = scale;
            wi.y_floats = y_el; wi.ids_i32 = esc ? K : 0; wi.escale_floats = esc ? NEXP : 0;
            wi.wts_floats = K; wi.mr_rows = W; wi.mr_host = hmr.data() + b * W; wi.st_slot_floats = st_el;
            wi.cw_floats = cw_el; wi.fi_floats = te_el;
            wi.ffn_out_floats = te_el; wi.out_floats = te_el;
            plans_live.push_back(ftfw::WidePlan::make(wi));
        }
        auto run_inc_live = [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) {
                const int b = a % NBANKS;
                const bool esc = (a < FFN_YSEG_APPS);
                fz::ffn_tail(d.q, dy.data(), esc ? (desc.data() + b * NEXP) : nullptr,
                             dids.data(), dwts.data(), NU, nullptr, nullptr, OFF,
                             dcw.data() + b * cw_el, scale, dffn.data(), dfi.data(),
                             dout.data(), E, W, nullptr, 0, dmr.data() + b * W, {});
            }
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };
        std::snprintf(lbl, sizeof(lbl), "ffn_tail_wide LIVE W=%d (fz vs TW=8)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_live, [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) ftfw::launch_wide<8>(d.q, plans_live[a]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ffn_tail_wide LIVE W=%d (fz vs TW=4)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_live, [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) ftfw::launch_wide<4>(d.q, plans_live[a]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ffn_tail_wide COLD W=%d (fz vs NoSlm8)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) ftfw::launch_wide_noslm<8>(d.q, plans[a]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
        std::snprintf(lbl, sizeof(lbl), "ffn_tail_wide LIVE W=%d (fz vs NoSlm8)", W);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_live, [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) ftfw::launch_wide_noslm<8>(d.q, plans_live[a]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        });
    }
}

// ---- Lever #3b: FfnTailReuseFastK (1x DF2 M=3..8, 48 launches/step = 44 YSeg + 4 flat, with st_tok) ----

void bench_ffn_tail_reuse(Device &d, DevBuf<uint32_t> &fbuf, int rounds) {
    std::printf("\n=== LEVER #3b: FfnTailReuseFastK (48 launches/step: 44 YSeg + 4 flat, st_tok, cold-L2 ABBA) ===\n");
    std::printf("%-42s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------+------------+------------+--------------------+------\n");

    constexpr int E = MODEL_E;
    constexpr int NU = 8;
    constexpr int NSEG = 5;
    constexpr int MMAX = 8;
    constexpr int NEXP = 64;
    constexpr int OFF = 2 * 256 + E;
    constexpr int NBANKS = 8;
    const float scale = fz::conv_scale(false);

    for (int M : {3, 4, 5, 6, 7, 8}) {
        const int tiles = std::min(NEXP, M * NU);
        const size_t K = static_cast<size_t>(M) * NU;
        const size_t ys_el = static_cast<size_t>(tiles) * NSEG * MMAX * E;
        const size_t y_el = K * E;
        const size_t te_el = static_cast<size_t>(M) * E;
        const size_t st_el = static_cast<size_t>(OFF + E) * 3u;
        const size_t sst = st_el;
        const size_t st_tok_el = static_cast<size_t>(M - 1) * sst;
        const size_t cw_el = static_cast<size_t>(E) * 4u;

        DevBuf<float> dys(d.q, NBANKS * ys_el);
        DevBuf<int32_t> dsloc(d.q, NBANKS * K);
        DevBuf<float> dy(d.q, NBANKS * y_el);
        DevBuf<int32_t> dids(d.q, NBANKS * K);
        DevBuf<float> dwts(d.q, NBANKS * K);
        DevBuf<float> desc(d.q, NBANKS * NEXP);
        DevBuf<float> dst_in(d.q, NBANKS * st_el);
        DevBuf<float> dst_out(d.q, NBANKS * st_el);
        DevBuf<float> dst_tok(d.q, NBANKS * st_tok_el);
        DevBuf<float> dcw(d.q, NBANKS * cw_el);
        DevBuf<float> dfi(d.q, NBANKS * te_el);
        DevBuf<float> dffn(d.q, NBANKS * te_el);
        DevBuf<float> dout(d.q, NBANKS * te_el);

        Rng rng(0x60D3B000u + static_cast<uint64_t>(M * 13));
        {
            std::vector<float> hys(ys_el), hy(y_el), hwts(K), hesc(NEXP), hst(st_el), hcw(cw_el), hfi(te_el);
            std::vector<int32_t> hsloc(K), hids(K);
            for (float &v : hys) v = rng.next_f32(-0.8f, 0.8f);
            for (float &v : hy) v = rng.next_f32(-1.0f, 1.0f);
            for (float &v : hwts) v = rng.next_f32(-1.0f, 1.0f);
            for (float &v : hesc) v = rng.next_f32(0.5f, 1.5f);
            for (float &v : hst) v = rng.next_f32(-1.0f, 1.0f);
            for (float &v : hcw) v = rng.next_f32(-0.5f, 0.5f);
            for (float &v : hfi) v = rng.next_f32(-1.0f, 1.0f);
            for (size_t s = 0; s < K; ++s) {
                const int tl = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(tiles));
                const int r = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(M));
                hsloc[s] = (tl << 4) | r;
                hids[s] = static_cast<int32_t>(rng.next_u32() % NEXP);
            }
            for (int b = 0; b < NBANKS; ++b) {
                d.q.memcpy(dys.data() + b * ys_el, hys.data(), ys_el * sizeof(float));
                d.q.memcpy(dsloc.data() + b * K, hsloc.data(), K * sizeof(int32_t));
                d.q.memcpy(dy.data() + b * y_el, hy.data(), y_el * sizeof(float));
                d.q.memcpy(dids.data() + b * K, hids.data(), K * sizeof(int32_t));
                d.q.memcpy(dwts.data() + b * K, hwts.data(), K * sizeof(float));
                d.q.memcpy(desc.data() + b * NEXP, hesc.data(), NEXP * sizeof(float));
                d.q.memcpy(dst_in.data() + b * st_el, hst.data(), st_el * sizeof(float));
                d.q.memcpy(dcw.data() + b * cw_el, hcw.data(), cw_el * sizeof(float));
                d.q.memcpy(dfi.data() + b * te_el, hfi.data(), te_el * sizeof(float));
            }
            d.q.wait_and_throw();
        }

        // Build 48 candidate plans (44 YSeg escale=true + 4 flat escale=false) & 44 ftrp plans
        std::vector<ftfw::ReusePlan> cnd_plans;
        std::vector<ftrp::Plan> ftrp_plans;
        cnd_plans.reserve(FFN_LAUNCHES);
        ftrp_plans.reserve(FFN_YSEG_APPS);
        for (int a = 0; a < FFN_LAUNCHES; ++a) {
            const int b = a % NBANKS;
            const bool is_yseg = (a < FFN_YSEG_APPS);
            const bool esc = is_yseg;
            ftfw::ReuseInput ri{};
            if (is_yseg) {
                ri.ys = dys.data() + b * ys_el; ri.sloc = dsloc.data() + b * K;
                ri.nseg = NSEG; ri.tiles = tiles; ri.mmax = MMAX;
                ri.ys_floats = ys_el; ri.sloc_i32 = K;
            } else {
                ri.y = dy.data() + b * y_el; ri.y_floats = y_el;
            }
            ri.escale = esc ? (desc.data() + b * NEXP) : nullptr;
            ri.ids = esc ? (dids.data() + b * K) : nullptr;
            ri.wts = dwts.data() + b * K;
            ri.st_in = dst_in.data() + b * st_el;
            ri.st_out = dst_out.data() + b * st_el;
            ri.cw = dcw.data() + b * cw_el;
            ri.fi = dfi.data() + b * te_el;
            ri.ffn_out = dffn.data() + b * te_el;
            ri.out = dout.data() + b * te_el;
            ri.st_tok = dst_tok.data() + b * st_tok_el;
            ri.ntok = M; ri.E = E; ri.nu = NU; ri.n_expert = esc ? NEXP : 0; ri.off = OFF;
            ri.sst = sst; ri.scale = scale;
            ri.ids_i32 = esc ? K : 0; ri.escale_floats = esc ? NEXP : 0;
            ri.wts_floats = K; ri.st_in_floats = st_el; ri.st_out_floats = st_el; ri.cw_floats = cw_el;
            ri.fi_floats = te_el; ri.ffn_out_floats = te_el; ri.out_floats = te_el; ri.st_tok_floats = st_tok_el;
            cnd_plans.push_back(ftfw::ReusePlan::make(ri));

            if (is_yseg) {
                ftrp::TailInput ti{};
                ti.ys = ri.ys; ti.sloc = ri.sloc; ti.escale = ri.escale; ti.ids = ri.ids; ti.wts = ri.wts;
                ti.st_in = ri.st_in; ti.st_out = ri.st_out; ti.cw = ri.cw; ti.fi = ri.fi;
                ti.ffn_out = ri.ffn_out; ti.out = ri.out; ti.st_tok = ri.st_tok;
                ti.ntok = M; ti.E = E; ti.nu = NU; ti.nseg = NSEG; ti.tiles = tiles; ti.mmax = MMAX;
                ti.n_expert = NEXP; ti.off = OFF; ti.sst = sst; ti.scale = scale;
                ti.ys_floats = ys_el; ti.sloc_i32 = K; ti.ids_i32 = K; ti.escale_floats = NEXP;
                ti.wts_floats = K; ti.st_in_floats = st_el; ti.st_out_floats = st_el; ti.cw_floats = cw_el;
                ti.fi_floats = te_el; ti.ffn_out_floats = te_el; ti.out_floats = te_el; ti.st_tok_floats = st_tok_el;
                ftrp_plans.push_back(ftrp::Plan::make(ti, ftrp::Arm::WG4_2BAR));
            }
        }

        // Production incumbent for M<=5 is ftrp (44 YSeg) + fz::ffn_tail_reuse (4 flat);
        // Production incumbent for M=6..8 is fz::ffn_tail_reuse (all 48).
        auto run_fz_all48 = [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) {
                const int b = a % NBANKS;
                const bool is_yseg = (a < FFN_YSEG_APPS);
                fz::YSeg yseg = is_yseg ? fz::YSeg{dys.data() + b * ys_el, dsloc.data() + b * K, NSEG, MMAX} : fz::YSeg{};
                fz::ffn_tail_reuse(d.q, is_yseg ? nullptr : (dy.data() + b * y_el),
                                   is_yseg ? (desc.data() + b * NEXP) : nullptr, dids.data() + b * K,
                                   dwts.data() + b * K, NU, dst_in.data() + b * st_el, dst_out.data() + b * st_el, OFF,
                                   dcw.data() + b * cw_el, scale, dffn.data() + b * te_el, dfi.data() + b * te_el,
                                   dout.data() + b * te_el, E, M, dst_tok.data() + b * st_tok_el, sst, yseg);
            }
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };

        auto run_ftrp_44_plus_4 = [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_YSEG_APPS; ++a) ftrp::launch_arm<ftrp::Arm::WG4_2BAR>(d.q, ftrp_plans[a]);
            for (int a = FFN_YSEG_APPS; a < FFN_LAUNCHES; ++a) {
                const int b = a % NBANKS;
                fz::ffn_tail_reuse(d.q, dy.data() + b * y_el, nullptr, dids.data() + b * K,
                                   dwts.data() + b * K, NU, dst_in.data() + b * st_el, dst_out.data() + b * st_el, OFF,
                                   dcw.data() + b * cw_el, scale, dffn.data() + b * te_el, dfi.data() + b * te_el,
                                   dout.data() + b * te_el, E, M, dst_tok.data() + b * st_tok_el, sst, {});
            }
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };

        auto run_fast_all48 = [&] {
            const double t0 = ink::now_s();
            for (int a = 0; a < FFN_LAUNCHES; ++a) ftfw::launch_reuse_fast(d.q, cnd_plans[a]);
            d.q.wait_and_throw();
            return (ink::now_s() - t0) * 1e6;
        };

        char lbl[64];
        if (M >= 6) {
            std::snprintf(lbl, sizeof(lbl), "ffn_tail_reuse M=%d (fz_reuse vs FastK)", M);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_fz_all48, run_fast_all48);
        } else {
            std::snprintf(lbl, sizeof(lbl), "ffn_tail_reuse M=%d (ftrp<4> vs FastK)", M);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_ftrp_44_plus_4, run_fast_all48);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        int card = 1;
        if (argc > 1) card = std::atoi(argv[1]);
        else if (const char *e = std::getenv("INK_CARD")) card = std::atoi(e);
        const int rounds = parse_env_int("BENCH_ROUNDS", 16, 2, 200);

        Device d(card);
        std::printf("bench_w60d_ctl_ffntail on card %d (%s), rounds=%d\n", card, d.name().c_str(), rounds);

        // Stage 1: Fail-hard resource gate on all candidates
        check_resource<cdfd::CtlDownFusedMDirectK<16, 3>>(d, "CAND::CtlDownFusedMDirectK<16,3>", true);
        check_resource<cdfd::CtlDownFusedMDirectK<16, 1>>(d, "CAND::CtlDownFusedMDirectK<16,1>", true);
        check_resource<cdfd::CtlDownWideTok2DirectK<32, 3>>(d, "CAND::CtlDownWideTok2DirectK<32,3>", true);
        check_resource<cdfd::CtlDownWideTok2DirectK<16, 1>>(d, "CAND::CtlDownWideTok2DirectK<16,1>", true);
        check_resource<ftfw::FfnTailWideK<false, 4>>(d, "CAND::FfnTailWideK<false,TW=4>", true);
        check_resource<ftfw::FfnTailWideK<true, 4>>(d, "CAND::FfnTailWideK<true,TW=4>", true);
        check_resource<ftfw::FfnTailWideK<false, 8>>(d, "CAND::FfnTailWideK<false,TW=8>", true);
        check_resource<ftfw::FfnTailWideK<true, 8>>(d, "CAND::FfnTailWideK<true,TW=8>", true);
        check_resource<ftfw::FfnTailWideNoSlmK<false, 8>>(d, "CAND::FfnTailWideNoSlmK<false,TW=8>", true);
        check_resource<ftfw::FfnTailWideNoSlmK<true, 8>>(d, "CAND::FfnTailWideNoSlmK<true,TW=8>", true);
        check_resource<ftfw::FfnTailReuseFastK<false, true>>(d, "CAND::FfnTailReuseFastK<false,yseg>", true);
        check_resource<ftfw::FfnTailReuseFastK<true, true>>(d, "CAND::FfnTailReuseFastK<true,yseg>", true);
        check_resource<ftfw::FfnTailReuseFastK<false, false>>(d, "CAND::FfnTailReuseFastK<false,flat>", true);
        check_resource<ftfw::FfnTailReuseFastK<true, false>>(d, "CAND::FfnTailReuseFastK<true,flat>", true);

        DevBuf<uint32_t> fbuf(d.q, L2_FLUSH_U32);
        d.q.fill<uint32_t>(fbuf.data(), 0xA5A5A5A5u, L2_FLUSH_U32).wait_and_throw();

        bench_ctl_down(d, fbuf, rounds);
        bench_ffn_tail_wide(d, fbuf, rounds);
        bench_ffn_tail_reuse(d, fbuf, rounds);

        std::printf("\nBENCH_DONE ZERO_GPU_FAULTS\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "BENCH_FAIL: %s\n", e.what());
        return 1;
    }
}
