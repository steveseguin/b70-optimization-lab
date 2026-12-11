// test_w61d1.cpp: Comprehensive Host (ASan/UBSan) + GPU (Card 1, FMA & -DINK_NO_FMA)
// exactness, guard-band, signed-zero, negative-plan, and resource (0 B priv / 0 B spill)
// verification suite for Mega-Win #61D-1:
//   - Lever #61D-1a: mix_ctl_down_fused.hpp (ink::mcd)
//   - Lever #61D-1b: mix_pe_nopriv_wide.hpp (ink::mpnp)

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

#ifdef TEST_HOST_ONLY
#define INK_MCD_HOST_ONLY 1
#define INK_MPNP_HOST_ONLY 1
#include "../src/mix_ctl_down_fused.hpp"
#include "../src/mix_pe_nopriv_wide.hpp"
#undef INK_MCD_HOST_ONLY
#undef INK_MPNP_HOST_ONLY
#else
#include "../src/device.hpp"
#include "../src/fused.hpp"
#include "../src/mix_live_nopriv.hpp"
#include "../src/ctl_down_fused.hpp"
#include "../src/ctl_down_fused_m.hpp"
#include "../src/ctl_down_direct_m.hpp"
#include "../src/ctl_down_fused_wide.hpp"
#include "../src/attn_in_pe_only.hpp"
#include "../src/mix_ctl_down_fused.hpp"
#include "../src/mix_pe_nopriv_wide.hpp"

namespace ink::xd_inc {
// Verbatim copy of ink::xd::splite<MP> and ink::xd::splite3<MP> from xmx_esimd.hpp:132-165
template <int MP> inline sycl::event splite(sycl::queue &q, const float *x, int ldx, int M, int cols, uint16_t *Pe) {
    const size_t ps = (size_t)cols * MP;
    return q.parallel_for(sycl::range<2>(MP, (size_t)cols), [=](sycl::id<2> i) {
        const int t = (int)i[0], k = (int)i[1];
        const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
        const float v = t < M ? x[(size_t)t * ldx + k] : 0.0f;
        uint16_t a, b, c;
        split3(v, a, b, c);
        const size_t o = ((((size_t)g * 8 + j) * 2 + s) * MP + t) * 16 + e;
        Pe[o] = a; Pe[ps + o] = b; Pe[2 * ps + o] = c;
    });
}
template <int MP>
inline sycl::event splite3(sycl::queue &q, const float *x0, const float *x1, const float *x2, int ldx, int M, int cols,
                           uint16_t *Pe, size_t ss) {
    const size_t ps = (size_t)cols * MP;
    return q.parallel_for(sycl::range<2>((size_t)3 * MP, (size_t)cols), [=](sycl::id<2> i) {
        const int u = (int)i[0], bi = u / MP, t = u - bi * MP, k = (int)i[1];
        const float *x = bi == 0 ? x0 : bi == 1 ? x1 : x2;
        uint16_t *Po = Pe + (size_t)bi * ss;
        const int g = k / 256, j = (k % 256) / 32, s = (k % 32) / 16, e = k % 16;
        const float v = t < M ? x[(size_t)t * ldx + k] : 0.0f;
        uint16_t a, b, c;
        split3(v, a, b, c);
        const size_t o = ((((size_t)g * 8 + j) * 2 + s) * MP + t) * 16 + e;
        Po[o] = a; Po[ps + o] = b; Po[2 * ps + o] = c;
    });
}
} // namespace ink::xd_inc
#endif

namespace {

using namespace ink;

constexpr uint32_t GUARD_U32 = 0xDEADBEEFu;
constexpr uint16_t GUARD_U16 = 0xBEEFu;
constexpr size_t GUARD_EL = 256;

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
    uint16_t next_f32h() noexcept {
        const float v = next_f32(-0.75f, 0.75f);
        return static_cast<uint16_t>(std::bit_cast<uint32_t>(v) >> 16);
    }
};

void fill_edge_floats(std::vector<float> &v, Rng &rng, bool edge_mode) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (!edge_mode) {
            v[i] = rng.next_f32(-1.5f, 1.5f);
        } else {
            switch (i % 13u) {
            case 0: v[i] = -0.0f; break;
            case 1: v[i] = +0.0f; break;
            case 2: v[i] = std::bit_cast<float>(0x00000001u); break; // min pos subnormal
            case 3: v[i] = std::bit_cast<float>(0x80000001u); break; // max neg subnormal
            case 4: v[i] = 1e-20f; break;
            case 5: v[i] = -1e-20f; break;
            case 6: v[i] = 1024.0f; break;
            case 7: v[i] = -1024.0f; break;
            case 8: v[i] = 0.0001220703125f; break; // exact 2^-13
            case 9: v[i] = -0.0001220703125f; break;
            default: v[i] = rng.next_f32(-2.0f, 2.0f); break;
            }
        }
    }
}

void require_true(bool cond, const char *msg) {
    if (!cond) throw std::runtime_error(std::string("TEST FAIL: ") + msg);
}

// ---- Negative Plan Tests (both Host and GPU builds) ------------------------------------------------------------

void run_negative_plan_tests() {
    constexpr int E = mcd::E;
    alignas(64) std::vector<float> st_buf(5 * 4 * E, 0.5f);
    alignas(64) std::vector<float> q_buf(3 * E, 0.25f);
    alignas(64) std::vector<float> tinv_buf(8 * 8, 1.0f);
    alignas(64) std::vector<float> tsc_buf(8 * 8 * 16, 0.1f);
    alignas(64) std::vector<float> out_buf(3 * 4 * E, 0.0f);
    alignas(64) std::vector<float> b_buf(3 * 4 * E, 0.3f);
    alignas(64) std::vector<uint8_t> w_buf(3 * mcd::W_BYTES_F32H, 0u);
    alignas(64) std::vector<float> z_buf(3 * 4 * mcd::ROWS, 0.0f);
    alignas(64) std::vector<uint32_t> sink_buf(4, 0u);

    auto make_valid_mcd3 = [&]() {
        mcd::PlanInput<3> in{};
        in.ns = 4;
        for (int s = 0; s < 4; ++s) {
            in.st[s] = st_buf.data() + static_cast<size_t>(s) * 4 * E;
            in.st_floats[s] = 4 * E;
        }
        in.slot = {0, 1, 2, 0};
        in.ld = E;
        in.query = q_buf.data(); in.query_floats = 3 * E;
        in.nq = 3;
        in.tinv = tinv_buf.data(); in.tinv_floats = tinv_buf.size();
        in.tsc = tsc_buf.data(); in.tsc_floats = tsc_buf.size();
        in.T = 8; in.NQA = 16; in.qi0 = 2; in.t0 = 1; in.ntok = 2; in.slot_cap = 8;
        in.mk_slot = -1;
        in.out = out_buf.data(); in.out_floats = out_buf.size();
        in.eps = 1e-6f;
        for (int m = 0; m < 3; ++m) {
            in.mods[m].b = b_buf.data() + static_cast<size_t>(m) * 4 * E;
            in.mods[m].W = w_buf.data() + static_cast<size_t>(m) * mcd::W_BYTES_F32H;
            in.mods[m].z = z_buf.data() + static_cast<size_t>(m) * 4 * mcd::ROWS;
            in.mods[m].rb = mcd::ROW_BYTES_F32H;
            in.mods[m].rows = mcd::ROWS; in.mods[m].cols = mcd::COLS;
            in.mods[m].kind = mcd::KIND_F32H; in.mods[m].gtype = mcd::TYPE_F32;
            in.mods[m].ld_z = mcd::ROWS;
            in.mods[m].b_floats = 4 * E; in.mods[m].w_bytes = mcd::W_BYTES_F32H; in.mods[m].z_floats = 4 * mcd::ROWS;
        }
        return in;
    };

    int neg_count = 0;
    auto expect_mcd_reject = [&](mcd::PlanInput<3> bad, const char *label) {
        std::string why;
        if (mcd::Plan<3>::validate(bad, &why)) {
            throw std::runtime_error(std::string("mcd::Plan<3> failed to reject: ") + label);
        }
        ++neg_count;
    };

    require_true(mcd::Plan<3>::validate(make_valid_mcd3()), "valid mcd3 plan must pass");
    { auto x = make_valid_mcd3(); x.ns = 1; expect_mcd_reject(x, "ns=1"); }
    { auto x = make_valid_mcd3(); x.ns = 6; expect_mcd_reject(x, "ns=6"); }
    { auto x = make_valid_mcd3(); x.ntok = 0; expect_mcd_reject(x, "ntok=0"); }
    { auto x = make_valid_mcd3(); x.ntok = 33; expect_mcd_reject(x, "ntok=33"); }
    { auto x = make_valid_mcd3(); x.mk_slot = 3; expect_mcd_reject(x, "mk_slot>=0"); }
    { auto x = make_valid_mcd3(); x.nq = 2; expect_mcd_reject(x, "NM=3 nq=2"); }
    { auto x = make_valid_mcd3(); x.t0 = 7; x.ntok = 2; expect_mcd_reject(x, "t0+ntok>T"); }
    { auto x = make_valid_mcd3(); x.qi0 = 14; x.nq = 3; expect_mcd_reject(x, "qi0+nq>NQA"); }
    { auto x = make_valid_mcd3(); x.ld = E + 2; expect_mcd_reject(x, "ld % 4 != 0"); }
    { auto x = make_valid_mcd3(); x.eps = -1e-6f; expect_mcd_reject(x, "neg eps"); }
    { auto x = make_valid_mcd3(); x.eps = std::numeric_limits<float>::quiet_NaN(); expect_mcd_reject(x, "NaN eps"); }
    { auto x = make_valid_mcd3(); x.st[0] = st_buf.data() + 1; expect_mcd_reject(x, "st misaligned 16B"); }
    { auto x = make_valid_mcd3(); x.st_floats[0] = 100; expect_mcd_reject(x, "st_floats too small"); }
    { auto x = make_valid_mcd3(); x.out = nullptr; expect_mcd_reject(x, "null out"); }
    { auto x = make_valid_mcd3(); x.out = const_cast<float *>(x.st[0]); expect_mcd_reject(x, "out overlaps st"); }
    { auto x = make_valid_mcd3(); x.mods[1].z = x.mods[0].z; expect_mcd_reject(x, "z1 overlaps z0"); }
    { auto x = make_valid_mcd3(); x.mods[0].z = x.out; expect_mcd_reject(x, "z overlaps out"); }
    { auto x = make_valid_mcd3(); x.mods[0].kind = 0; expect_mcd_reject(x, "bad W kind"); }
    { auto x = make_valid_mcd3(); x.mods[0].W = w_buf.data() + 4; expect_mcd_reject(x, "W misaligned 16B"); }
    { auto x = make_valid_mcd3(); x.warm.nW = 4; x.warm.sink = nullptr; expect_mcd_reject(x, "warm null sink"); }
    { auto x = make_valid_mcd3(); x.warm.nW = 4; x.warm.sink = reinterpret_cast<uint32_t *>(x.out); expect_mcd_reject(x, "warm sink overlaps out"); }

    // mpnp negative tests
    alignas(64) std::vector<float> y_buf(3 * 32 * E, 0.0f);
    alignas(64) std::vector<float> w_norm(3 * E, 1.0f);
    alignas(64) std::vector<uint16_t> pe_buf(4 * mpnp::XW_SLOT, 0u);
    auto make_valid_mpnp_norm = [&](int m) {
        mpnp::NormDesc nd{};
        nd.nj = 3; nd.m = m; nd.mp = mpnp::pe_mp_wide(m); nd.cols = E; nd.eps = 1e-6f;
        for (int j = 0; j < 3; ++j) {
            nd.j[j] = {b_buf.data(), E, static_cast<size_t>(m) * E,
                       w_norm.data() + static_cast<size_t>(j) * E, E,
                       y_buf.data() + static_cast<size_t>(j) * 32 * E, E, static_cast<size_t>(m) * E,
                       nullptr, 0};
        }
        mpnp::Consumer kc{};
        for (int k = 0; k < mpnp::NMAT; ++k) { kc.present[k] = true; kc.xe[k] = true; }
        for (int j = 0; j < 3; ++j) kc.in[j] = nd.j[j].y;
        kc.launch = true; kc.pe_base = pe_buf.data(); kc.pe_cap = pe_buf.size();
        kc.slot_stride = mpnp::default_slot_stride(m);
        return std::make_pair(nd, kc);
    };
    {
        auto [nd, kc] = make_valid_mpnp_norm(4);
        require_true(mpnp::plan_norm(nd, kc).route() == mpnp::ROUTE_PE, "valid mpnp norm M=4");
        auto [nd32, kc32] = make_valid_mpnp_norm(32);
        // note b_buf only has 12*E, adjust x_cap for M=32 test
        std::vector<float> big_x(32 * E, 0.2f);
        for (int j = 0; j < 3; ++j) nd32.j[j].x = big_x.data();
        require_true(mpnp::plan_norm(nd32, kc32).route() == mpnp::ROUTE_PE, "valid mpnp norm M=32");
        nd32.mp = 16;
        require_true(mpnp::plan_norm(nd32, kc32).route() == mpnp::ROUTE_MALFORMED, "bad mp for M=32");
        ++neg_count;
        nd32.mp = 32; kc32.slot_stride = mpnp::XE_SLOT;
        require_true(mpnp::plan_norm(nd32, kc32).route() == mpnp::ROUTE_MALFORMED, "too small slot_stride for M=32");
        ++neg_count;
        kc32.slot_stride = mpnp::XW_SLOT; kc32.pe_base = pe_buf.data() + 1;
        require_true(mpnp::plan_norm(nd32, kc32).route() == mpnp::ROUTE_MALFORMED, "pe_base misaligned 16B");
        ++neg_count;
        kc32.pe_base = pe_buf.data(); kc32.other_reader = true;
        require_true(mpnp::plan_norm(nd32, kc32).route() == mpnp::ROUTE_FALLBACK, "other_reader -> fallback");
        ++neg_count;
        kc32.other_reader = false; kc32.xe[0] = false;
        require_true(mpnp::plan_norm(nd32, kc32).route() == mpnp::ROUTE_FALLBACK, "mixed format -> fallback");
        ++neg_count;
    }

    std::printf("[neg-plan] PASS (%d negative/fallback assertions verified)\n", neg_count);
}

#ifdef TEST_HOST_ONLY

void run_host_tests() {
    run_negative_plan_tests();
    Rng rng(0x61D1AA01ull);
    constexpr int E = mcd::E;

    // Test mcd::eval_host_ref with normal and edge/signed-zero inputs
    for (int edge = 0; edge < 2; ++edge) {
        for (int nm_idx = 0; nm_idx < 2; ++nm_idx) {
            const int ntok = (edge == 0) ? 4 : 2;
            const int ns = 4;
            const int nq = (nm_idx == 0) ? 1 : 3;
            const int T = 6, t0 = 1, NQA = 12, qi0 = 3, slot_cap = 6;
            const size_t ld = E + 16;

            std::vector<std::vector<float>> st(ns, std::vector<float>(T * ld));
            for (int s = 0; s < ns; ++s) fill_edge_floats(st[s], rng, edge != 0);
            std::vector<float> q(nq * E), tinv(slot_cap * T), tsc(slot_cap * T * NQA);
            fill_edge_floats(q, rng, edge != 0);
            for (auto &x : tinv) x = rng.next_f32(0.25f, 2.0f);
            for (auto &x : tsc) x = rng.next_f32(-3.0f, 3.0f);

            std::vector<float> out(nq * ntok * E, -99.0f);
            std::vector<std::vector<float>> b(3, std::vector<float>(ntok * E));
            std::vector<std::vector<uint16_t>> W(3, std::vector<uint16_t>(mcd::ROWS * mcd::COLS));
            std::vector<std::vector<float>> z(3, std::vector<float>(ntok * (mcd::ROWS + 8), -99.0f));
            for (int m = 0; m < 3; ++m) {
                fill_edge_floats(b[m], rng, edge != 0);
                for (auto &w : W[m]) w = rng.next_f32h();
            }

            if (nm_idx == 0) {
                mcd::PlanInput<1> in{};
                in.ns = ns; in.ld = ld; in.nq = 1; in.T = T; in.NQA = NQA; in.qi0 = qi0; in.t0 = t0;
                in.ntok = ntok; in.slot_cap = slot_cap; in.mk_slot = -1; in.eps = 1e-6f;
                for (int s = 0; s < ns; ++s) { in.st[s] = st[s].data(); in.st_floats[s] = st[s].size(); }
                in.slot = {0, 2, 4, 0};
                in.query = q.data(); in.query_floats = q.size();
                in.tinv = tinv.data(); in.tinv_floats = tinv.size();
                in.tsc = tsc.data(); in.tsc_floats = tsc.size();
                in.out = out.data(); in.out_floats = out.size();
                in.mods[0] = {b[0].data(), reinterpret_cast<const uint8_t *>(W[0].data()), z[0].data(),
                              mcd::ROW_BYTES_F32H, mcd::ROWS, mcd::COLS, mcd::KIND_F32H, mcd::TYPE_F32,
                              mcd::ROWS + 8, b[0].size(), W[0].size() * 2, z[0].size()};
                auto plan = mcd::Plan<1>::make(in);
                mcd::eval_host_ref(plan);
                for (int t = 0; t < ntok; ++t)
                    for (int r = 0; r < mcd::ROWS; ++r)
                        require_true(std::isfinite(z[0][t * (mcd::ROWS + 8) + r]), "host mcd<1> finite");
            } else {
                mcd::PlanInput<3> in{};
                in.ns = ns; in.ld = ld; in.nq = 3; in.T = T; in.NQA = NQA; in.qi0 = qi0; in.t0 = t0;
                in.ntok = ntok; in.slot_cap = slot_cap; in.mk_slot = -1; in.eps = 1e-6f;
                for (int s = 0; s < ns; ++s) { in.st[s] = st[s].data(); in.st_floats[s] = st[s].size(); }
                in.slot = {0, 2, 4, 0};
                in.query = q.data(); in.query_floats = q.size();
                in.tinv = tinv.data(); in.tinv_floats = tinv.size();
                in.tsc = tsc.data(); in.tsc_floats = tsc.size();
                in.out = out.data(); in.out_floats = out.size();
                for (int m = 0; m < 3; ++m) {
                    in.mods[m] = {b[m].data(), reinterpret_cast<const uint8_t *>(W[m].data()), z[m].data(),
                                  mcd::ROW_BYTES_F32H, mcd::ROWS, mcd::COLS, mcd::KIND_F32H, mcd::TYPE_F32,
                                  mcd::ROWS + 8, b[m].size(), W[m].size() * 2, z[m].size()};
                }
                auto plan = mcd::Plan<3>::make(in);
                mcd::eval_host_ref(plan);
                for (int m = 0; m < 3; ++m)
                    for (int t = 0; t < ntok; ++t)
                        for (int r = 0; r < mcd::ROWS; ++r)
                            require_true(std::isfinite(z[m][t * (mcd::ROWS + 8) + r]), "host mcd<3> finite");
            }
        }
    }

    // Host test mpnp eval_rms_pe_host & eval_mix_pe_host across M=2,8,16,31,32
    for (int m : {2, 4, 8, 9, 16, 17, 32}) {
        const int mp = mpnp::pe_mp_wide(m);
        const size_t stride = mpnp::default_slot_stride(m);
        std::vector<float> x(m * E), w(E), y(m * E);
        fill_edge_floats(x, rng, m == 9);
        fill_edge_floats(w, rng, m == 9);
        alignas(64) std::vector<uint16_t> pe(4 * stride, GUARD_U16);
        mpnp::NormDesc nd{};
        nd.nj = 1; nd.m = m; nd.mp = mp; nd.cols = E; nd.eps = 1e-6f;
        nd.j[0] = {x.data(), E, x.size(), w.data(), w.size(), y.data(), E, y.size(), nullptr, 0};
        mpnp::Consumer kc{};
        for (int k = 0; k < mpnp::NMAT; ++k) { kc.present[k] = true; kc.xe[k] = true; }
        kc.in[0] = kc.in[1] = kc.in[2] = y.data();
        kc.launch = true; kc.pe_base = pe.data(); kc.pe_cap = pe.size(); kc.slot_stride = stride;
        auto np = mpnp::admit_norm(nd, kc);
        require_true(np.route() == mpnp::ROUTE_PE, "host rms_pe route");
        mpnp::eval_rms_pe_host(np);
        // Verify row padding m..mp-1 is exact zero
        const size_t ps = mpnp::pe_plane(mp);
        for (int u = m; u < mp; ++u) {
            for (int k = 0; k < E; ++k) {
                const size_t z = ink::pe_index(mp, u, k);
                require_true(pe[z] == 0u && pe[z + ps] == 0u && pe[z + 2 * ps] == 0u, "host pe zero-pad");
            }
        }
        // Verify guard beyond 3*ps untouched
        for (size_t i = 3 * ps; i < stride; ++i) require_true(pe[i] == GUARD_U16, "host pe guard");
    }

    std::printf("[host] ALL ASan/UBSan host tests PASS\n");
}

#else // GPU SYCL tests on Card 1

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

template <class KN>
void check_resource(Device &d, const char *label, bool fail_hard) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    size_t spill = 0;
    if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size))
        spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    std::printf("[resource] %-48s priv=%4zu B  spill=%zu B\n", label, priv, spill);
    if (fail_hard && (priv != 0u || spill != 0u)) {
        throw std::runtime_error(std::string("RESOURCE GATE FAILED: ") + label +
                                 " priv=" + std::to_string(priv) + " spill=" + std::to_string(spill));
    }
}

size_t diff_u32(const std::vector<float> &a, const std::vector<float> &b, size_t n, const char *tag) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ua = std::bit_cast<uint32_t>(a[i]);
        const uint32_t ub = std::bit_cast<uint32_t>(b[i]);
        if (ua != ub) {
            if (diffs < 4) {
                std::printf("  DIFF %s[%zu]: ref=0x%08x (%.8g) vs cand=0x%08x (%.8g)\n",
                            tag, i, ua, a[i], ub, b[i]);
            }
            ++diffs;
        }
    }
    return diffs;
}

size_t diff_u16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t n, const char *tag) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (diffs < 4) {
                std::printf("  DIFF %s[%zu]: ref=0x%04x vs cand=0x%04x\n", tag, i, a[i], b[i]);
            }
            ++diffs;
        }
    }
    return diffs;
}

void verify_guard_f32(const std::vector<float> &buf, size_t pre, size_t body, const char *tag) {
    for (size_t i = 0; i < pre; ++i) {
        if (std::bit_cast<uint32_t>(buf[i]) != GUARD_U32)
            throw std::runtime_error(std::string("PRE-GUARD CORRUPTED: ") + tag);
    }
    for (size_t i = pre + body; i < buf.size(); ++i) {
        if (std::bit_cast<uint32_t>(buf[i]) != GUARD_U32)
            throw std::runtime_error(std::string("POST-GUARD CORRUPTED: ") + tag);
    }
}

void verify_guard_u16(const std::vector<uint16_t> &buf, size_t pre, size_t body, const char *tag) {
    for (size_t i = 0; i < pre; ++i) {
        if (buf[i] != GUARD_U16) throw std::runtime_error(std::string("PRE-GUARD U16 CORRUPTED: ") + tag);
    }
    for (size_t i = pre + body; i < buf.size(); ++i) {
        if (buf[i] != GUARD_U16) throw std::runtime_error(std::string("POST-GUARD U16 CORRUPTED: ") + tag);
    }
}

// Helper to test Lever #61D-1a (MixCtlDownK) for one (NM, NS, nq, ntok, edge, sched)
template <int NM>
void test_mcd_case(Device &d, int ns, int nq, int ntok, int t0, size_t ld, int ld_z,
                   bool edge_mode, bool use_warm, mcd::Schedule sched, uint64_t seed) {
    Rng rng(seed);
    constexpr int E = mcd::E;
    const int T = t0 + ntok + 2;
    const int NQA = 16;
    const int qi0 = 2;
    const int slot_cap = 8;

    std::vector<DevBuf<float>> d_st;
    std::vector<std::vector<float>> h_st(ns, std::vector<float>(T * ld));
    for (int s = 0; s < ns; ++s) {
        fill_edge_floats(h_st[s], rng, edge_mode);
        d_st.emplace_back(d.q, h_st[s].size());
        d.q.memcpy(d_st.back().data(), h_st[s].data(), h_st[s].size() * sizeof(float));
    }

    std::vector<float> h_q(nq * E), h_tinv(slot_cap * T), h_tsc(slot_cap * T * NQA);
    fill_edge_floats(h_q, rng, edge_mode);
    for (auto &x : h_tinv) x = edge_mode ? ((rng.next_u32() & 1) ? 1.0f : 0.5f) : rng.next_f32(0.25f, 2.0f);
    for (auto &x : h_tsc) x = rng.next_f32(-3.0f, 3.0f);

    DevBuf<float> d_q(d.q, h_q.size()), d_tinv(d.q, h_tinv.size()), d_tsc(d.q, h_tsc.size());
    d.q.memcpy(d_q.data(), h_q.data(), h_q.size() * sizeof(float));
    d.q.memcpy(d_tinv.data(), h_tinv.data(), h_tinv.size() * sizeof(float));
    d.q.memcpy(d_tsc.data(), h_tsc.data(), h_tsc.size() * sizeof(float));

    std::vector<DevBuf<float>> d_b;
    std::vector<DevBuf<uint16_t>> d_W;
    std::vector<std::vector<float>> h_b(NM, std::vector<float>(ntok * E));
    std::vector<std::vector<uint16_t>> h_W(NM, std::vector<uint16_t>(mcd::ROWS * mcd::COLS));
    for (int m = 0; m < NM; ++m) {
        fill_edge_floats(h_b[m], rng, edge_mode);
        for (auto &w : h_W[m]) w = rng.next_f32h();
        d_b.emplace_back(d.q, h_b[m].size());
        d_W.emplace_back(d.q, h_W[m].size());
        d.q.memcpy(d_b.back().data(), h_b[m].data(), h_b[m].size() * sizeof(float));
        d.q.memcpy(d_W.back().data(), h_W[m].data(), h_W[m].size() * sizeof(uint16_t));
    }

    const size_t out_n = static_cast<size_t>(nq) * ntok * E;
    const size_t z_n = static_cast<size_t>(ntok - 1) * ld_z + mcd::ROWS;
    const float gval = std::bit_cast<float>(GUARD_U32);

    DevBuf<float> d_out_ref(d.q, out_n), d_out_cand(d.q, out_n + 2 * GUARD_EL);
    std::vector<float> init_out(out_n + 2 * GUARD_EL, gval);
    d.q.memcpy(d_out_cand.data(), init_out.data(), init_out.size() * sizeof(float));

    std::vector<DevBuf<float>> d_z_ref, d_z_cand;
    std::vector<float> init_z(z_n + 2 * GUARD_EL, gval);
    for (int m = 0; m < NM; ++m) {
        d_z_ref.emplace_back(d.q, z_n);
        d_z_cand.emplace_back(d.q, z_n + 2 * GUARD_EL);
        d.q.memcpy(d_z_cand.back().data(), init_z.data(), init_z.size() * sizeof(float));
    }

    DevBuf<uint32_t> d_sink(d.q, 4);
    uint32_t zero_u32[4] = {0, 0, 0, 0};
    d.q.memcpy(d_sink.data(), zero_u32, sizeof(zero_u32));
    d.q.wait_and_throw();

    // ---- Run Exact GPU Incumbent: mixnp::mix_live_nopriv (or fz::mix_fused for W>8 if !INK_WIDE_MULTI) + ctl_down ----
    fz::MixF mf{};
    mf.ns = ns;
    for (int s = 0; s < ns; ++s) mf.st[s] = d_st[s].data();
    for (int b = 0; b + 1 < ns; ++b) mf.slot[b] = b + 1;
    mf.query = d_q.data(); mf.nq = nq;
    mf.tinv = d_tinv.data(); mf.tsc = d_tsc.data();
    mf.T = T; mf.NQA = NQA; mf.qi0 = qi0; mf.t0 = t0; mf.mk_slot = -1;
    fz::Warm wm{};
    if (ntok <= mlo::NTOK_MAX) {
        mixnp::mix_live_nopriv(d.q, mlo::MIX_NS_RMS, mf, slot_cap, ld, d_out_ref.data(), nullptr, 1e-6f, E, ntok, wm, 1);
    } else {
        fz::mix_fused(d.q, mf, ld, d_out_ref.data(), nullptr, 1e-6f, E, ntok, wm, 1);
    }

    // Incumbent ctl_down
    Tensor t_desc{};
    t_desc.n_dims = 2;
    t_desc.ne = {mcd::COLS, mcd::ROWS, 1, 1};
    t_desc.type = G_F32;
    t_desc.bytes = static_cast<uint64_t>(mcd::ROWS) * mcd::COLS * sizeof(float);

    if (ntok == 1) {
        std::array<cdf::ModuleInput, NM> mis{};
        for (int m = 0; m < NM; ++m) {
            const int q_idx = (NM == 1 || nq == 1) ? 0 : m;
            WView wv{&t_desc, reinterpret_cast<const uint8_t *>(d_W[m].data()), mcd::ROW_BYTES_F32H, K_F32H};
            mis[m] = cdf::from_wview(wv, d_out_ref.data() + static_cast<size_t>(q_idx) * ntok * E, E,
                                     d_b[m].data(), E, mcd::W_BYTES_F32H, d_z_ref[m].data(), mcd::ROWS);
        }
        if constexpr (NM == 1) cdf::launch_rwg<2, 1>(d.q, cdf::Plan<1>::make(mis, 2, 1e-6f));
        else cdf::launch_rwg<8, 3>(d.q, cdf::Plan<3>::make(mis, 8, 1e-6f));
    } else if (ntok <= 8) {
        std::array<cdfm::ModuleInput, NM> mis{};
        for (int m = 0; m < NM; ++m) {
            const int q_idx = (NM == 1 || nq == 1) ? 0 : m;
            WView wv{&t_desc, reinterpret_cast<const uint8_t *>(d_W[m].data()), mcd::ROW_BYTES_F32H, K_F32H};
            mis[m] = cdfm::from_wview(wv, d_out_ref.data() + static_cast<size_t>(q_idx) * ntok * E,
                                      static_cast<size_t>(ntok) * E, d_b[m].data(), static_cast<size_t>(ntok) * E,
                                      mcd::W_BYTES_F32H, d_z_ref[m].data(), z_n, ld_z);
        }
        if constexpr (NM == 1) cdfm::launch_cfg<4, 1, cdfm::Arm::TOK1>(d.q, cdfm::Plan<1>::make(mis, ntok, 4, cdfm::Arm::TOK1, 1e-6f));
        else cdfm::launch_cfg<8, 3, cdfm::Arm::TOK1>(d.q, cdfm::Plan<3>::make(mis, ntok, 8, cdfm::Arm::TOK1, 1e-6f));
    } else {
        std::array<cdfw::ModuleInput, NM> mis{};
        for (int m = 0; m < NM; ++m) {
            const int q_idx = (NM == 1 || nq == 1) ? 0 : m;
            WView wv{&t_desc, reinterpret_cast<const uint8_t *>(d_W[m].data()), mcd::ROW_BYTES_F32H, K_F32H};
            mis[m] = cdfw::from_wview(wv, d_out_ref.data() + static_cast<size_t>(q_idx) * ntok * E,
                                      static_cast<size_t>(ntok) * E, d_b[m].data(), static_cast<size_t>(ntok) * E,
                                      mcd::W_BYTES_F32H, d_z_ref[m].data(), z_n, ld_z);
        }
        cdfw::launch_tok2<NM>(d.q, cdfw::Plan<NM>::make(mis, ntok, 1e-6f));
    }

    // ---- Run Candidate: mcd::launch ----
    mcd::PlanInput<NM> in{};
    in.ns = ns;
    for (int s = 0; s < ns; ++s) { in.st[s] = d_st[s].data(); in.st_floats[s] = d_st[s].size(); }
    for (int b = 0; b + 1 < ns; ++b) in.slot[b] = b + 1;
    in.ld = ld;
    in.query = d_q.data(); in.query_floats = d_q.size();
    in.nq = nq;
    in.tinv = d_tinv.data(); in.tinv_floats = d_tinv.size();
    in.tsc = d_tsc.data(); in.tsc_floats = d_tsc.size();
    in.T = T; in.NQA = NQA; in.qi0 = qi0; in.t0 = t0; in.ntok = ntok; in.slot_cap = slot_cap;
    in.mk_slot = -1;
    in.out = d_out_cand.data() + GUARD_EL; in.out_floats = out_n;
    in.eps = 1e-6f;
    for (int m = 0; m < NM; ++m) {
        in.mods[m] = {d_b[m].data(), reinterpret_cast<const uint8_t *>(d_W[m].data()),
                      d_z_cand[m].data() + GUARD_EL, mcd::ROW_BYTES_F32H, mcd::ROWS, mcd::COLS,
                      mcd::KIND_F32H, mcd::TYPE_F32, ld_z, d_b[m].size(), mcd::W_BYTES_F32H, z_n};
    }
    if (use_warm) {
        in.warm.nW = 4;
        in.warm.k = 1;
        in.warm.sink = d_sink.data();
        in.warm.p[0] = reinterpret_cast<const uint8_t *>(d_W[0].data());
        in.warm.n[0] = mcd::W_BYTES_F32H;
    }
    auto plan = mcd::Plan<NM>::make(in);
    mcd::launch<NM>(d.q, plan, sched);
    d.q.wait_and_throw();

    // Compare bit-exact 0-ULP!
    std::vector<float> h_out_ref(out_n), h_out_cand_all(out_n + 2 * GUARD_EL);
    d.q.memcpy(h_out_ref.data(), d_out_ref.data(), out_n * sizeof(float));
    d.q.memcpy(h_out_cand_all.data(), d_out_cand.data(), h_out_cand_all.size() * sizeof(float));
    d.q.wait_and_throw();
    verify_guard_f32(h_out_cand_all, GUARD_EL, out_n, "mcd out");
    std::vector<float> h_out_cand(h_out_cand_all.begin() + GUARD_EL, h_out_cand_all.begin() + GUARD_EL + out_n);
    if (diff_u32(h_out_ref, h_out_cand, out_n, "mcd.out") != 0)
        throw std::runtime_error("0-ULP FAIL on mcd.out");

    for (int m = 0; m < NM; ++m) {
        std::vector<float> h_zr(z_n), h_zc_all(z_n + 2 * GUARD_EL);
        d.q.memcpy(h_zr.data(), d_z_ref[m].data(), z_n * sizeof(float));
        d.q.memcpy(h_zc_all.data(), d_z_cand[m].data(), h_zc_all.size() * sizeof(float));
        d.q.wait_and_throw();
        verify_guard_f32(h_zc_all, GUARD_EL, z_n, "mcd z");
        for (int t = 0; t < ntok; ++t) {
            for (int r = 0; r < mcd::ROWS; ++r) {
                const size_t idx = static_cast<size_t>(t) * ld_z + r;
                const uint32_t ur = std::bit_cast<uint32_t>(h_zr[idx]);
                const uint32_t uc = std::bit_cast<uint32_t>(h_zc_all[GUARD_EL + idx]);
                if (ur != uc) {
                    std::printf("  DIFF mcd.z[m=%d,t=%d,r=%d]: ref=0x%08x (%.8g) vs cand=0x%08x (%.8g)\n",
                                m, t, r, ur, h_zr[idx], uc, h_zc_all[GUARD_EL + idx]);
                    throw std::runtime_error("0-ULP FAIL on mcd.z");
                }
            }
        }
    }

    // Also verify against independent host reference on small/edge cases!
    if (edge_mode) {
        std::vector<float> h_out_host(out_n, 0.0f);
        std::vector<std::vector<float>> h_z_host(NM, std::vector<float>(z_n, 0.0f));
        mcd::PlanInput<NM> hin{};
        hin.ns = ns;
        for (int s = 0; s < ns; ++s) { hin.st[s] = h_st[s].data(); hin.st_floats[s] = h_st[s].size(); }
        for (int b = 0; b + 1 < ns; ++b) hin.slot[b] = b + 1;
        hin.ld = ld;
        hin.query = h_q.data(); hin.query_floats = h_q.size();
        hin.nq = nq;
        hin.tinv = h_tinv.data(); hin.tinv_floats = h_tinv.size();
        hin.tsc = h_tsc.data(); hin.tsc_floats = h_tsc.size();
        hin.T = T; hin.NQA = NQA; hin.qi0 = qi0; hin.t0 = t0; hin.ntok = ntok; hin.slot_cap = slot_cap;
        hin.mk_slot = -1;
        hin.out = h_out_host.data(); hin.out_floats = out_n;
        hin.eps = 1e-6f;
        for (int m = 0; m < NM; ++m) {
            hin.mods[m] = {h_b[m].data(), reinterpret_cast<const uint8_t *>(h_W[m].data()),
                           h_z_host[m].data(), mcd::ROW_BYTES_F32H, mcd::ROWS, mcd::COLS,
                           mcd::KIND_F32H, mcd::TYPE_F32, ld_z, h_b[m].size(), mcd::W_BYTES_F32H, z_n};
        }
        mcd::eval_host_ref(mcd::Plan<NM>::make(hin));
        // Host std::exp vs GPU sycl::exp can differ by <=2 ULP on softmax weights (amplified by +-1024 cancellation
        // in edge_mode); GPU candidate vs GPU incumbent above was already verified strict 0-ULP bit-exact!
        for (size_t i = 0; i < out_n; ++i) {
            const float ha = h_out_host[i], ga = h_out_cand[i];
            const float diff = std::fabs(ha - ga);
            const float scale = std::fmax(1.0f, std::fmax(std::fabs(ha), std::fabs(ga)));
            if (diff > 1e-4f * scale && !(std::isnan(ha) && std::isnan(ga))) {
                std::printf("  HOST SANITY DIFF[%zu]: host=%.8g vs gpu=%.8g\n", i, ha, ga);
                throw std::runtime_error("Host sanity check exceeded 1e-4 rel");
            }
        }
    }
}

// Helper to test Lever #61D-1b (RmsPeNoPrivK) for DF2 & Wide
void test_rms_pe_case(Device &d, int nj, int m, bool edge_mode, uint64_t seed) {
    Rng rng(seed);
    constexpr int E = mpnp::E;
    const int mp = mpnp::pe_mp_wide(m);
    const size_t stride = mpnp::default_slot_stride(m);
    const size_t pe_total = 4 * stride;

    std::vector<DevBuf<float>> d_x, d_w, d_y;
    for (int j = 0; j < nj; ++j) {
        std::vector<float> hx(m * E), hw(E);
        fill_edge_floats(hx, rng, edge_mode);
        fill_edge_floats(hw, rng, edge_mode);
        d_x.emplace_back(d.q, hx.size());
        d_w.emplace_back(d.q, hw.size());
        d_y.emplace_back(d.q, m * E);
        d.q.memcpy(d_x.back().data(), hx.data(), hx.size() * sizeof(float));
        d.q.memcpy(d_w.back().data(), hw.data(), hw.size() * sizeof(float));
    }

    DevBuf<uint16_t> d_pe_ref(d.q, pe_total), d_pe_cand(d.q, pe_total + 2 * GUARD_EL);
    std::vector<uint16_t> init_ref(pe_total, GUARD_U16), init_cand(pe_total + 2 * GUARD_EL, GUARD_U16);
    d.q.memcpy(d_pe_ref.data(), init_ref.data(), init_ref.size() * sizeof(uint16_t));
    d.q.memcpy(d_pe_cand.data(), init_cand.data(), init_cand.size() * sizeof(uint16_t));
    d.q.wait_and_throw();

    // Incumbent GPU reference
    if (m <= 8) {
        aip::NormDesc nd{};
        nd.nj = nj; nd.m = m; nd.mp = mp; nd.cols = E; nd.eps = 1e-6f;
        for (int j = 0; j < nj; ++j)
            nd.j[j] = {d_x[j].data(), E, static_cast<size_t>(m) * E, d_w[j].data(), E,
                       d_y[j].data(), E, static_cast<size_t>(m) * E, nullptr, 0};
        aip::Consumer kc{};
        for (int k = 0; k < aip::NMAT; ++k) { kc.present[k] = true; kc.xe[k] = true; }
        for (int j = 0; j < 3; ++j) kc.in[j] = d_y[(nj == 1) ? 0 : j].data();
        kc.launch = true; kc.xdPe = d_pe_ref.data(); kc.pe_cap = pe_total;
        aip::rms_norm_pe_m(d.q, aip::admit_norm(nd, kc));
    } else {
        // Wide incumbent: fz::rms_norm_multi + xd::splite<16|32> / xd::splite3<16|32>
        fz::NormJob jobs[3];
        for (int j = 0; j < nj; ++j) jobs[j] = {d_x[j].data(), d_y[j].data(), d_w[j].data(), E, E, nullptr};
        fz::rms_norm_multi(d.q, jobs, nj, E, m, 1e-6f);
        if (nj == 3) {
            if (mp == 16) xd_inc::splite3<16>(d.q, d_y[0].data(), d_y[1].data(), d_y[2].data(), E, m, E, d_pe_ref.data(), stride);
            else xd_inc::splite3<32>(d.q, d_y[0].data(), d_y[1].data(), d_y[2].data(), E, m, E, d_pe_ref.data(), stride);
        } else {
            if (mp == 16) xd_inc::splite<16>(d.q, d_y[0].data(), E, m, E, d_pe_ref.data());
            else xd_inc::splite<32>(d.q, d_y[0].data(), E, m, E, d_pe_ref.data());
        }
    }

    // Candidate: mpnp::launch_rms_pe
    mpnp::NormDesc nd{};
    nd.nj = nj; nd.m = m; nd.mp = mp; nd.cols = E; nd.eps = 1e-6f;
    for (int j = 0; j < nj; ++j)
        nd.j[j] = {d_x[j].data(), E, static_cast<size_t>(m) * E, d_w[j].data(), E,
                   d_y[j].data(), E, static_cast<size_t>(m) * E, nullptr, 0};
    mpnp::Consumer kc{};
    for (int k = 0; k < mpnp::NMAT; ++k) { kc.present[k] = true; kc.xe[k] = true; }
    for (int j = 0; j < 3; ++j) kc.in[j] = d_y[(nj == 1) ? 0 : j].data();
    kc.launch = true; kc.pe_base = d_pe_cand.data() + GUARD_EL; kc.pe_cap = pe_total; kc.slot_stride = stride;
    mpnp::launch_rms_pe(d.q, mpnp::admit_norm(nd, kc));
    d.q.wait_and_throw();

    std::vector<uint16_t> h_ref(pe_total), h_cand_all(pe_total + 2 * GUARD_EL);
    d.q.memcpy(h_ref.data(), d_pe_ref.data(), pe_total * sizeof(uint16_t));
    d.q.memcpy(h_cand_all.data(), d_pe_cand.data(), h_cand_all.size() * sizeof(uint16_t));
    d.q.wait_and_throw();
    verify_guard_u16(h_cand_all, GUARD_EL, pe_total, "rms_pe");
    std::vector<uint16_t> h_cand(h_cand_all.begin() + GUARD_EL, h_cand_all.begin() + GUARD_EL + pe_total);
    if (diff_u16(h_ref, h_cand, pe_total, "rms_pe") != 0)
        throw std::runtime_error("0-ULP FAIL on RmsPeNoPrivK");
}

// Helper to test Lever #61D-1b (MixPeNoPrivK<NS, SAVE>) for DF2 & Wide
void test_mix_pe_case(Device &d, int ns, int nq, int m, bool save, bool edge_mode, uint64_t seed) {
    Rng rng(seed);
    constexpr int E = mpnp::E;
    const int mp = mpnp::pe_mp_wide(m);
    const size_t stride = mpnp::default_slot_stride(m);
    const size_t pe_total = 4 * stride;
    const int T = m + 3, t0 = 1, NQA = 19, qi0 = 2, slot_cap = 8;
    const size_t ld = E + 16;
    const int mk_slot = save ? 6 : -1;

    std::vector<DevBuf<float>> d_st;
    for (int s = 0; s < ns; ++s) {
        std::vector<float> hst(T * ld);
        fill_edge_floats(hst, rng, edge_mode);
        d_st.emplace_back(d.q, hst.size());
        d.q.memcpy(d_st.back().data(), hst.data(), hst.size() * sizeof(float));
    }

    std::vector<float> h_q(NQA * E), h_tinv(slot_cap * T), h_tsc(slot_cap * T * NQA);
    fill_edge_floats(h_q, rng, edge_mode);
    for (auto &x : h_tinv) x = rng.next_f32(0.25f, 2.0f);
    for (auto &x : h_tsc) x = rng.next_f32(-3.0f, 3.0f);

    DevBuf<float> d_q(d.q, h_q.size());
    DevBuf<float> d_tinv_ref(d.q, h_tinv.size()), d_tsc_ref(d.q, h_tsc.size());
    DevBuf<float> d_tinv_cand(d.q, h_tinv.size()), d_tsc_cand(d.q, h_tsc.size());
    d.q.memcpy(d_q.data(), h_q.data(), h_q.size() * sizeof(float));
    d.q.memcpy(d_tinv_ref.data(), h_tinv.data(), h_tinv.size() * sizeof(float));
    d.q.memcpy(d_tsc_ref.data(), h_tsc.data(), h_tsc.size() * sizeof(float));
    d.q.memcpy(d_tinv_cand.data(), h_tinv.data(), h_tinv.size() * sizeof(float));
    d.q.memcpy(d_tsc_cand.data(), h_tsc.data(), h_tsc.size() * sizeof(float));

    std::vector<uint64_t> h_qall(NQA);
    std::vector<size_t> h_qext(NQA, E);
    for (int i = 0; i < NQA; ++i)
        h_qall[i] = reinterpret_cast<uint64_t>(d_q.data() + static_cast<size_t>(i) * E);
    DevBuf<uint64_t> d_qall(d.q, NQA);
    d.q.memcpy(d_qall.data(), h_qall.data(), h_qall.size() * sizeof(uint64_t));

    std::vector<DevBuf<float>> d_w, d_y;
    for (int j = 0; j < nq; ++j) {
        std::vector<float> hw(E);
        fill_edge_floats(hw, rng, edge_mode);
        d_w.emplace_back(d.q, E);
        d_y.emplace_back(d.q, m * E);
        d.q.memcpy(d_w.back().data(), hw.data(), E * sizeof(float));
    }

    DevBuf<uint16_t> d_pe_ref(d.q, pe_total), d_pe_cand(d.q, pe_total + 2 * GUARD_EL);
    std::vector<uint16_t> init_ref(pe_total, GUARD_U16), init_cand(pe_total + 2 * GUARD_EL, GUARD_U16);
    d.q.memcpy(d_pe_ref.data(), init_ref.data(), init_ref.size() * sizeof(uint16_t));
    d.q.memcpy(d_pe_cand.data(), init_cand.data(), init_cand.size() * sizeof(uint16_t));
    d.q.wait_and_throw();

    // Incumbent GPU reference
    if (m <= 8) {
        aip::MixDesc md{};
        md.ns = ns;
        for (int s = 0; s < ns; ++s) { md.st[s] = d_st[s].data(); md.st_cap[s] = d_st[s].size(); }
        for (int b = 0; b + 1 < ns; ++b) md.slot[b] = b + 1;
        md.ld = ld; md.t0 = t0; md.m = m; md.mp = mp; md.cols = E;
        md.query = d_q.data() + static_cast<size_t>(qi0) * E; md.q_cap = static_cast<size_t>(nq) * E;
        md.nq = nq; md.qi0 = qi0; md.tinv = d_tinv_ref.data(); md.tsc = d_tsc_ref.data();
        md.T = T; md.NQA = NQA; md.slot_cap = slot_cap; md.mk_slot = mk_slot;
        md.qall = save ? d_qall.data() : nullptr; md.qall_cap = save ? NQA : 0;
        md.qall_host = save ? h_qall.data() : nullptr; md.qall_ext = save ? h_qext.data() : nullptr;
        for (int j = 0; j < nq; ++j) {
            md.w[j] = d_w[j].data(); md.w_cap[j] = E;
            md.y[j] = d_y[j].data(); md.y_cap[j] = static_cast<size_t>(m) * E;
        }
        md.eps = 1e-6f;
        aip::Consumer kc{};
        for (int k = 0; k < aip::NMAT; ++k) { kc.present[k] = true; kc.xe[k] = true; }
        for (int j = 0; j < 3; ++j) kc.in[j] = d_y[(nq == 1) ? 0 : j].data();
        kc.launch = true; kc.xdPe = d_pe_ref.data(); kc.pe_cap = pe_total;
        aip::mix_live_pe_m(d.q, aip::admit_mix(md, kc));
    } else {
        // Wide incumbent: fz::mix_fused (or mixnp when !save) + xd::splite<16|32> / splite3<16|32>
        fz::MixF mf{};
        mf.ns = ns;
        for (int s = 0; s < ns; ++s) mf.st[s] = d_st[s].data();
        for (int b = 0; b + 1 < ns; ++b) mf.slot[b] = b + 1;
        mf.query = d_q.data() + static_cast<size_t>(qi0) * E; mf.nq = nq;
        mf.tinv = d_tinv_ref.data(); mf.tsc = d_tsc_ref.data();
        mf.T = T; mf.NQA = NQA; mf.qi0 = qi0; mf.t0 = t0; mf.mk_slot = mk_slot;
        mf.qall = save ? d_qall.data() : nullptr;
        fz::NormOut no{};
        for (int j = 0; j < nq; ++j) { no.y[j] = d_y[j].data(); no.w[j] = d_w[j].data(); }
        fz::Warm wm{};
        fz::mix_fused(d.q, mf, ld, nullptr, &no, 1e-6f, E, m, wm, 1);
        if (nq == 3) {
            if (mp == 16) xd_inc::splite3<16>(d.q, d_y[0].data(), d_y[1].data(), d_y[2].data(), E, m, E, d_pe_ref.data(), stride);
            else xd_inc::splite3<32>(d.q, d_y[0].data(), d_y[1].data(), d_y[2].data(), E, m, E, d_pe_ref.data(), stride);
        } else {
            if (mp == 16) xd_inc::splite<16>(d.q, d_y[0].data(), E, m, E, d_pe_ref.data());
            else xd_inc::splite<32>(d.q, d_y[0].data(), E, m, E, d_pe_ref.data());
        }
    }

    // Candidate: mpnp::launch_mix_pe
    mpnp::MixDesc md{};
    md.ns = ns;
    for (int s = 0; s < ns; ++s) { md.st[s] = d_st[s].data(); md.st_cap[s] = d_st[s].size(); }
    for (int b = 0; b + 1 < ns; ++b) md.slot[b] = b + 1;
    md.ld = ld; md.t0 = t0; md.m = m; md.mp = mp; md.cols = E;
    md.query = d_q.data() + static_cast<size_t>(qi0) * E; md.q_cap = static_cast<size_t>(nq) * E;
    md.nq = nq; md.qi0 = qi0; md.tinv = d_tinv_cand.data(); md.tsc = d_tsc_cand.data();
    md.T = T; md.NQA = NQA; md.slot_cap = slot_cap; md.mk_slot = mk_slot;
    md.qall = save ? d_qall.data() : nullptr; md.qall_cap = save ? NQA : 0;
    md.qall_host = save ? h_qall.data() : nullptr; md.qall_ext = save ? h_qext.data() : nullptr;
    for (int j = 0; j < nq; ++j) {
        md.w[j] = d_w[j].data(); md.w_cap[j] = E;
        md.y[j] = d_y[j].data(); md.y_cap[j] = static_cast<size_t>(m) * E;
    }
    md.eps = 1e-6f;
    mpnp::Consumer kc{};
    for (int k = 0; k < mpnp::NMAT; ++k) { kc.present[k] = true; kc.xe[k] = true; }
    for (int j = 0; j < 3; ++j) kc.in[j] = d_y[(nq == 1) ? 0 : j].data();
    kc.launch = true; kc.pe_base = d_pe_cand.data() + GUARD_EL; kc.pe_cap = pe_total; kc.slot_stride = stride;
    mpnp::launch_mix_pe(d.q, mpnp::admit_mix(md, kc));
    d.q.wait_and_throw();

    // Verify PE bits
    std::vector<uint16_t> h_ref(pe_total), h_cand_all(pe_total + 2 * GUARD_EL);
    d.q.memcpy(h_ref.data(), d_pe_ref.data(), pe_total * sizeof(uint16_t));
    d.q.memcpy(h_cand_all.data(), d_pe_cand.data(), h_cand_all.size() * sizeof(uint16_t));
    d.q.wait_and_throw();
    verify_guard_u16(h_cand_all, GUARD_EL, pe_total, "mix_pe");
    std::vector<uint16_t> h_cand(h_cand_all.begin() + GUARD_EL, h_cand_all.begin() + GUARD_EL + pe_total);
    if (diff_u16(h_ref, h_cand, pe_total, "mix_pe") != 0)
        throw std::runtime_error("0-ULP FAIL on MixPeNoPrivK PE output");

    // Verify Role B table outputs if save
    if (save) {
        std::vector<float> tir(h_tinv.size()), tic(h_tinv.size()), tsr(h_tsc.size()), tsc(h_tsc.size());
        d.q.memcpy(tir.data(), d_tinv_ref.data(), tir.size() * sizeof(float));
        d.q.memcpy(tic.data(), d_tinv_cand.data(), tic.size() * sizeof(float));
        d.q.memcpy(tsr.data(), d_tsc_ref.data(), tsr.size() * sizeof(float));
        d.q.memcpy(tsc.data(), d_tsc_cand.data(), tsc.size() * sizeof(float));
        d.q.wait_and_throw();
        if (diff_u32(tir, tic, tir.size(), "mix_pe.tinv") != 0)
            throw std::runtime_error("0-ULP FAIL on MixPeNoPrivK Role B tinv");
        if (diff_u32(tsr, tsc, tsr.size(), "mix_pe.tsc") != 0)
            throw std::runtime_error("0-ULP FAIL on MixPeNoPrivK Role B tsc");
    }
}

void run_gpu_tests() {
    run_negative_plan_tests();
    Device d(0);
    std::printf("[gpu] Device: %s\n", d.dev.get_info<sycl::info::device::name>().c_str());

    // 1. Lever #61D-1a: MixCtlDown*K GPU 0-ULP matrix
    int mcd_cases = 0;
    for (int ns : {2, 3, 4, 5}) {
        // M = 1 (all schedules + warm test)
        test_mcd_case<1>(d, ns, 1, 1, 0, mcd::E, 64, false, false, mcd::Schedule::SPLIT_2, 100 + ns); ++mcd_cases;
        test_mcd_case<1>(d, ns, 1, 1, 0, mcd::E, 64, false, false, mcd::Schedule::SPLIT_4, 110 + ns); ++mcd_cases;
        test_mcd_case<1>(d, ns, 1, 1, 0, mcd::E, 64, false, false, mcd::Schedule::DIRECT_8, 120 + ns); ++mcd_cases;
        test_mcd_case<1>(d, ns, 1, 1, 0, mcd::E, 64, false, false, mcd::Schedule::DIRECT_16, 130 + ns); ++mcd_cases;
        test_mcd_case<3>(d, ns, 1, 1, 0, mcd::E, 64, false, true,  mcd::Schedule::SPLIT_8, 140 + ns); ++mcd_cases;
        test_mcd_case<3>(d, ns, 3, 1, 1, mcd::E + 16, 72, ns == 4, true, mcd::Schedule::DIRECT_8, 150 + ns); ++mcd_cases;
        test_mcd_case<3>(d, ns, 3, 1, 0, mcd::E, 64, false, true,  mcd::Schedule::DIRECT_16, 160 + ns); ++mcd_cases;

        // M = 4, 8 (DF2)
        for (int ntok : {4, 8}) {
            test_mcd_case<1>(d, ns, 1, ntok, 1, mcd::E + 16, 72, ns == 3 && ntok == 4, false, mcd::Schedule::DIRECT_8, 200 + ns * 10 + ntok); ++mcd_cases;
            test_mcd_case<1>(d, ns, 1, ntok, 0, mcd::E, 64, false, false, mcd::Schedule::DIRECT_16, 210 + ns * 10 + ntok); ++mcd_cases;
            test_mcd_case<1>(d, ns, 1, ntok, 0, mcd::E, 64, false, false, mcd::Schedule::SPLIT_4, 220 + ns * 10 + ntok); ++mcd_cases;
            test_mcd_case<3>(d, ns, 1, ntok, 0, mcd::E, 64, false, false, mcd::Schedule::DIRECT_8, 230 + ns * 10 + ntok); ++mcd_cases;
            test_mcd_case<3>(d, ns, 3, ntok, 1, mcd::E + 16, 72, ns == 5 && ntok == 8, false, mcd::Schedule::DIRECT_16, 240 + ns * 10 + ntok); ++mcd_cases;
        }

        // Wide W = 9, 16, 17, 32
        for (int w : {9, 16, 17, 32}) {
            test_mcd_case<1>(d, ns, 1, w, 0, mcd::E, 64, false, false, mcd::Schedule::WIDE_TOK2, 300 + ns * 40 + w); ++mcd_cases;
            test_mcd_case<3>(d, ns, (w == 17 ? 3 : 1), w, 1, mcd::E + 16, 72, ns == 2 && w == 17, false, mcd::Schedule::WIDE_TOK2, 310 + ns * 40 + w); ++mcd_cases;
            if (w == 16 || w == 32) {
                test_mcd_case<1>(d, ns, 1, w, 0, mcd::E, 64, false, false, mcd::Schedule::DIRECT_16, 320 + ns * 40 + w); ++mcd_cases;
                test_mcd_case<3>(d, ns, 3, w, 0, mcd::E, 64, false, false, mcd::Schedule::DIRECT_16, 330 + ns * 40 + w); ++mcd_cases;
            }
        }
    }
    std::printf("[gpu-61D-1a] MixCtlDown*K 0-ULP PASS (%d GPU cases incl. signed-zero/subnormal/guards)\n", mcd_cases);

    // 2. Lever #61D-1b: RmsPeNoPrivK & MixPeNoPrivK<NS, SAVE> GPU 0-ULP matrix (DF2 & Wide)
    int mpnp_cases = 0;
    for (int m : {2, 3, 4, 5, 8, 9, 15, 16, 17, 31, 32}) {
        test_rms_pe_case(d, 1, m, m == 9 || m == 3, 400 + m); ++mpnp_cases;
        test_rms_pe_case(d, 3, m, m == 17 || m == 8, 450 + m); ++mpnp_cases;
    }
    for (int ns : {2, 3, 4, 5}) {
        for (int m : {2, 4, 8, 9, 16, 17, 32}) {
            test_mix_pe_case(d, ns, 1, m, false, ns == 2 && m == 9, 500 + ns * 50 + m); ++mpnp_cases;
            test_mix_pe_case(d, ns, 3, m, false, ns == 5 && m == 4, 600 + ns * 50 + m); ++mpnp_cases;
            if (m == 4 || m == 8 || m == 16 || m == 32) {
                test_mix_pe_case(d, ns, 1, m, true, ns == 3 && m == 16, 700 + ns * 50 + m); ++mpnp_cases;
                test_mix_pe_case(d, ns, 3, m, true, ns == 4 && m == 32, 800 + ns * 50 + m); ++mpnp_cases;
            }
        }
    }
    std::printf("[gpu-61D-1b] RmsPeNoPrivK + MixPeNoPrivK 0-ULP PASS (%d GPU cases incl. DF2 + Wide + SAVE)\n", mpnp_cases);

    // 3. Strict Resource Gate (0 B priv / 0 B spill at grf_size<128> for EVERY candidate kernel!)
    std::printf("\n=== RESOURCE GATE (0 B priv / 0 B spill at grf_size<128>) ===\n");
    // Incumbent comparison (informational, fail_hard=false)
    check_resource<aip::RmsPeK>(d, "INCUMBENT aip::RmsPeK", false);
    check_resource<aip::MixPeK<5, false>>(d, "INCUMBENT aip::MixPeK<5,false>", false);
    check_resource<aip::MixPeK<5, true>>(d, "INCUMBENT aip::MixPeK<5,true>", false);

    // Lever #61D-1a candidates (fail_hard=true!)
    check_resource<mcd::MixCtlDownDirect16K<2, 1, false>>(d, "mcd::Direct16K<2,1,false>", true);
    check_resource<mcd::MixCtlDownDirect16K<5, 1, false>>(d, "mcd::Direct16K<5,1,false>", true);
    check_resource<mcd::MixCtlDownDirect16K<2, 3, false>>(d, "mcd::Direct16K<2,3,false>", true);
    check_resource<mcd::MixCtlDownDirect16K<5, 3, false>>(d, "mcd::Direct16K<5,3,false>", true);
    check_resource<mcd::MixCtlDownDirect16K<5, 3, true>>(d, "mcd::Direct16K<5,3,true>", true);
    check_resource<mcd::MixCtlDownDirect8K<2, 1, false>>(d, "mcd::Direct8K<2,1,false>", true);
    check_resource<mcd::MixCtlDownDirect8K<5, 1, false>>(d, "mcd::Direct8K<5,1,false>", true);
    check_resource<mcd::MixCtlDownDirect8K<5, 3, false>>(d, "mcd::Direct8K<5,3,false>", true);
    check_resource<mcd::MixCtlDownDirect8K<5, 3, true>>(d, "mcd::Direct8K<5,3,true>", true);
    check_resource<mcd::MixCtlDownTaskSplitK<5, 2, 1, false>>(d, "mcd::TaskSplitK<5,2,1,false>", true);
    check_resource<mcd::MixCtlDownTaskSplitK<5, 4, 1, false>>(d, "mcd::TaskSplitK<5,4,1,false>", true);
    check_resource<mcd::MixCtlDownTaskSplitK<5, 8, 3, true>>(d, "mcd::TaskSplitK<5,8,3,true>", true);
    check_resource<mcd::MixCtlDownWideTok2K<2, 16, 1>>(d, "mcd::WideTok2K<2,16,1>", true);
    check_resource<mcd::MixCtlDownWideTok2K<5, 16, 1>>(d, "mcd::WideTok2K<5,16,1>", true);
    check_resource<mcd::MixCtlDownWideTok2K<2, 32, 3>>(d, "mcd::WideTok2K<2,32,3>", true);
    check_resource<mcd::MixCtlDownWideTok2K<5, 32, 3>>(d, "mcd::WideTok2K<5,32,3>", true);

    // Lever #61D-1b candidates (fail_hard=true!)
    check_resource<mpnp::RmsPeNoPrivK>(d, "mpnp::RmsPeNoPrivK", true);
    check_resource<mpnp::MixPeNoPrivK<2, false>>(d, "mpnp::MixPeNoPrivK<2,false>", true);
    check_resource<mpnp::MixPeNoPrivK<3, false>>(d, "mpnp::MixPeNoPrivK<3,false>", true);
    check_resource<mpnp::MixPeNoPrivK<4, false>>(d, "mpnp::MixPeNoPrivK<4,false>", true);
    check_resource<mpnp::MixPeNoPrivK<5, false>>(d, "mpnp::MixPeNoPrivK<5,false>", true);
    check_resource<mpnp::MixPeNoPrivK<2, true>>(d, "mpnp::MixPeNoPrivK<2,true>", true);
    check_resource<mpnp::MixPeNoPrivK<5, true>>(d, "mpnp::MixPeNoPrivK<5,true>", true);

    std::printf("\n[ALL GPU GATES PASS]\n");
}
#endif

} // namespace

int main() {
    try {
#ifdef TEST_HOST_ONLY
        run_host_tests();
#else
        run_gpu_tests();
#endif
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
