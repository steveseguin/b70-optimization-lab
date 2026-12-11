// bench_w61d1.cpp: Cold-L2 16-round paired ABBA microbenchmark on Card 1 (ZE_AFFINITY_MASK=1)
// for Mega-Win #61 Track D Builder #61D-1:
//   - Lever #61D-1a (mix_ctl_down_fused.hpp): MixCtlDown*K vs exact mix_out + ctl_down_fused{1,3}[_w]
//     across M=1, M=4, M=8 (24 Attn + 24 FFN = 48 apps) and Wide W=16, W=32 (24 Attn + 24 FFN = 48 apps).
//   - Lever #61D-1b (mix_pe_nopriv_wide.hpp): RmsPeNoPrivK + MixPeNoPrivK vs exact incumbents
//     across DF2 M=4, M=8 (vs aip::RmsPeK + aip::MixPeK) and Wide W=16, W=32 (vs mix_norm/rms_norm + xw_split, -24L).

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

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
// (avoids pulling in 500 unrelated XMX/MoE ESIMD kernels during bench compilation).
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

using namespace ink;

namespace {

constexpr int E = 2304;
constexpr int ROWS = 64;
constexpr int COLS = 2 * E;
constexpr int N_APPS = 24; // 24 looped Attn + 24 looped FFN = 48 apps; 24 non-looped Attn apps
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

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
        return static_cast<uint16_t>(std::bit_cast<uint32_t>(next_f32(-0.75f, 0.75f)) >> 16);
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

template <class FInc, class FCand>
void run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, const char *label, int rounds,
                   FInc &&run_inc, FCand &&run_cand) {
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
    const double med_d = median_val(vd);
    const double pct = (med_a > 0.0) ? (100.0 * med_d / med_a) : 0.0;
    std::printf("%-48s | %7.1f us | %7.1f us | %+7.1f us (%+5.1f%%) | %2d/%-2d\n",
                label, med_a, med_b, med_d, pct, wins, rounds);
    std::fflush(stdout);
}

// Realistic NS distribution across the 24 looped apps (apps 18..41, passes 1-2):
// il=18: NS=2, 19..23: NS=3, 24: NS=3, 25..29: NS=4, 30: NS=2, 31..35: NS=3, 36: NS=3, 37..41: NS=4
// (For FFN, bstart shifts 18,24,30,36 up by +1 -> NS=3..4; we also include NS=5 in non-looped epilogue).
constexpr int LOOP_ATTN_NS[N_APPS] = {
    2, 3, 3, 3, 3, 3,  3, 4, 4, 4, 4, 4,
    2, 3, 3, 3, 3, 3,  3, 4, 4, 4, 4, 4
};
constexpr int LOOP_FFN_NS[N_APPS] = {
    3, 3, 3, 3, 3, 3,  4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3,  4, 4, 4, 4, 4, 4
};
// Full-attn apps among 18..41 are indices 5, 11, 17, 23 (ip = 11, 17 x 2 passes) -> nq = 3; rest SWA -> nq = 1
constexpr int LOOP_ATTN_NQ[N_APPS] = {
    1, 1, 1, 1, 1, 3,  1, 1, 1, 1, 1, 3,
    1, 1, 1, 1, 1, 3,  1, 1, 1, 1, 1, 3
};

// Non-looped Attn apps (il = 0..17, 42..47: App 0 is rms_norm_pe, 23 are mix_norm_pe):
// Full-attn apps among non-looped: il = 5, 11, 17, 47 (indices 5, 11, 17, 23) -> nq = 3
// Save-bearing apps (mk_slot >= 0): il = 6, 12, 42 (indices 6, 12, 18) -> SAVE = true
constexpr int NONLOOP_ATTN_NS[N_APPS] = {
    0, 2, 2, 2, 2, 2,  2, 3, 3, 3, 3, 3,
    3, 4, 4, 4, 4, 4,  4, 5, 5, 5, 5, 5
};
constexpr int NONLOOP_ATTN_NQ[N_APPS] = {
    1, 1, 1, 1, 1, 3,  1, 1, 1, 1, 1, 3,
    1, 1, 1, 1, 1, 3,  1, 1, 1, 1, 1, 3
};
constexpr bool NONLOOP_ATTN_SAVE[N_APPS] = {
    false, false, false, false, false, false,
    true,  false, false, false, false, false,
    true,  false, false, false, false, false,
    true,  false, false, false, false, false
};

// ---- Part A: Lever #61D-1a Benchmark ---------------------------------------------------------------------------

void bench_61d1a(Device &d, DevBuf<uint32_t> &fbuf, int rounds) {
    std::printf("\n=== LEVER #61D-1a: MixCtlDown*K vs mix_out + ctl_down_fused (cold-L2 ABBA, %d rounds) ===\n", rounds);
    std::printf("%-48s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------------+------------+------------+--------------------+------\n");

    constexpr int MAX_TOK = 32;
    constexpr int T = 32;
    constexpr int NQA = 64;
    constexpr int SLOT_CAP = 8;
    constexpr size_t W_U16 = static_cast<size_t>(ROWS) * COLS;
    constexpr size_t TOK_E = static_cast<size_t>(MAX_TOK) * E;
    constexpr size_t Z_EL = static_cast<size_t>(MAX_TOK) * ROWS;

    // Allocate realistic distinct layer weights: 24 apps x 4 modules (0..2 Attn, 3 FFN) = 56.6 MiB!
    DevBuf<uint16_t> dW(d.q, static_cast<size_t>(N_APPS) * 4u * W_U16);
    // 5 live state buffers (per app reuse of shared lbuf slots like real engine: 8 slots x 32*E)
    DevBuf<float> dStates(d.q, static_cast<size_t>(SLOT_CAP) * TOK_E);
    // Queries per app: 24 apps x 4 queries (3 attn + 1 ffn) x E
    DevBuf<float> dQueries(d.q, static_cast<size_t>(N_APPS) * 4u * E);
    DevBuf<float> dTinv(d.q, static_cast<size_t>(SLOT_CAP) * T);
    DevBuf<float> dTsc(d.q, static_cast<size_t>(SLOT_CAP) * T * NQA);
    // Loop messages b (mg[0..3]) distinct per app: 24 x 4 x 32*E
    DevBuf<float> dB(d.q, static_cast<size_t>(N_APPS) * 4u * TOK_E);
    // Output cur (mixb/fx): 3 x 32*E (reused across apps just like engine mixb/fx)
    DevBuf<float> dOut(d.q, 3u * TOK_E);
    // Output z: 3 x 32*64 (reused across apps just like ctl_z3/P)
    DevBuf<float> dZ(d.q, 3u * Z_EL);

    Rng rng(0x61D1A001ull);
    {
        std::vector<uint16_t> hw(4u * W_U16);
        for (int a = 0; a < N_APPS; ++a) {
            for (auto &w : hw) w = rng.next_f32h();
            d.q.memcpy(dW.data() + static_cast<size_t>(a) * 4u * W_U16, hw.data(), hw.size() * sizeof(uint16_t));
        }
        std::vector<float> hst(static_cast<size_t>(SLOT_CAP) * TOK_E);
        for (auto &x : hst) x = rng.next_f32(-1.0f, 1.0f);
        d.q.memcpy(dStates.data(), hst.data(), hst.size() * sizeof(float));

        std::vector<float> hq(static_cast<size_t>(N_APPS) * 4u * E);
        for (auto &x : hq) x = rng.next_f32(-1.0f, 1.0f);
        d.q.memcpy(dQueries.data(), hq.data(), hq.size() * sizeof(float));

        std::vector<float> hti(dTinv.size()), hts(dTsc.size());
        for (auto &x : hti) x = rng.next_f32(0.5f, 1.5f);
        for (auto &x : hts) x = rng.next_f32(-2.0f, 2.0f);
        d.q.memcpy(dTinv.data(), hti.data(), hti.size() * sizeof(float));
        d.q.memcpy(dTsc.data(), hts.data(), hts.size() * sizeof(float));

        std::vector<float> hb(4u * TOK_E);
        for (int a = 0; a < N_APPS; ++a) {
            for (auto &x : hb) x = rng.next_f32(-1.0f, 1.0f);
            d.q.memcpy(dB.data() + static_cast<size_t>(a) * 4u * TOK_E, hb.data(), hb.size() * sizeof(float));
        }
        d.q.wait_and_throw();
    }

    Tensor t_desc{};
    t_desc.n_dims = 2; t_desc.ne = {COLS, ROWS, 1, 1}; t_desc.type = G_F32;
    t_desc.bytes = static_cast<uint64_t>(ROWS) * COLS * sizeof(float);

    auto state_ptr = [&](int sl) -> const float * { return dStates.data() + static_cast<size_t>(sl) * TOK_E; };
    auto w_ptr = [&](int a, int m) -> const uint8_t * {
        return reinterpret_cast<const uint8_t *>(dW.data() + (static_cast<size_t>(a) * 4u + m) * W_U16);
    };
    auto b_ptr = [&](int a, int m) -> const float * {
        return dB.data() + (static_cast<size_t>(a) * 4u + m) * TOK_E;
    };
    auto q_ptr = [&](int a, int is_ffn) -> const float * {
        return dQueries.data() + (static_cast<size_t>(a) * 4u + (is_ffn ? 3u : 0u)) * E;
    };

    auto bench_for_ntok = [&](int ntok, const char *mode_tag) {
        const size_t ab_f = static_cast<size_t>(ntok) * E;
        const size_t z_f = static_cast<size_t>(ntok) * ROWS;

        // Prebuild all 24 Attn and 24 FFN plans (both incumbent and candidate) outside timing loop!
        std::vector<fz::MixF> mf_attn(N_APPS), mf_ffn(N_APPS);
        std::vector<mcd::Plan<3>> cand_attn; cand_attn.reserve(N_APPS);
        std::vector<mcd::Plan<1>> cand_ffn;  cand_ffn.reserve(N_APPS);

        std::vector<cdf::Plan<3>> inc_a_m1;
        std::vector<cdf::Plan<1>> inc_f_m1;
        std::vector<cdfm::Plan<3>> inc_a_m4;
        std::vector<cdfd::DirectMPlan<3>> inc_a_m8;
        std::vector<cdfm::Plan<1>> inc_f_m28;
        std::vector<cdfw::Plan<3>> inc_a_w;
        std::vector<cdfw::Plan<1>> inc_f_w;

        for (int a = 0; a < N_APPS; ++a) {
            const int ns_a = LOOP_ATTN_NS[a];
            const int nq_a = LOOP_ATTN_NQ[a];
            const int ns_f = LOOP_FFN_NS[a];

            // Attn MixF + mcd::Plan<3>
            fz::MixF mfa{};
            mfa.ns = ns_a;
            for (int s = 0; s < ns_a; ++s) mfa.st[s] = state_ptr(s);
            for (int b = 0; b + 1 < ns_a; ++b) mfa.slot[b] = b;
            mfa.query = q_ptr(a, 0); mfa.nq = nq_a;
            mfa.tinv = dTinv.data(); mfa.tsc = dTsc.data();
            mfa.T = T; mfa.NQA = NQA; mfa.qi0 = (a * 2) % (NQA - 3); mfa.t0 = 0; mfa.mk_slot = -1;
            mf_attn[a] = mfa;

            mcd::PlanInput<3> pa{};
            pa.ns = ns_a;
            for (int s = 0; s < ns_a; ++s) { pa.st[s] = state_ptr(s); pa.st_floats[s] = TOK_E; }
            for (int b = 0; b + 1 < ns_a; ++b) pa.slot[b] = b;
            pa.ld = E; pa.query = mfa.query; pa.query_floats = static_cast<size_t>(nq_a) * E;
            pa.nq = nq_a; pa.tinv = dTinv.data(); pa.tinv_floats = dTinv.size();
            pa.tsc = dTsc.data(); pa.tsc_floats = dTsc.size();
            pa.T = T; pa.NQA = NQA; pa.qi0 = mfa.qi0; pa.t0 = 0; pa.ntok = ntok; pa.slot_cap = SLOT_CAP;
            pa.mk_slot = -1; pa.out = dOut.data(); pa.out_floats = 3u * TOK_E; pa.eps = 1e-6f;
            for (int m = 0; m < 3; ++m) {
                pa.mods[m] = {b_ptr(a, m), w_ptr(a, m), dZ.data() + static_cast<size_t>(m) * Z_EL,
                              mcd::ROW_BYTES_F32H, ROWS, COLS, K_F32H, G_F32, ROWS, TOK_E, mcd::W_BYTES_F32H, Z_EL};
            }
            cand_attn.push_back(mcd::Plan<3>::make(pa));

            // FFN MixF + mcd::Plan<1>
            fz::MixF mff{};
            mff.ns = ns_f;
            for (int s = 0; s < ns_f; ++s) mff.st[s] = state_ptr(s + 1);
            for (int b = 0; b + 1 < ns_f; ++b) mff.slot[b] = b + 1;
            mff.query = q_ptr(a, 1); mff.nq = 1;
            mff.tinv = dTinv.data(); mff.tsc = dTsc.data();
            mff.T = T; mff.NQA = NQA; mff.qi0 = (a * 2 + 1) % (NQA - 1); mff.t0 = 0; mff.mk_slot = -1;
            mf_ffn[a] = mff;

            mcd::PlanInput<1> pf{};
            pf.ns = ns_f;
            for (int s = 0; s < ns_f; ++s) { pf.st[s] = state_ptr(s + 1); pf.st_floats[s] = TOK_E; }
            for (int b = 0; b + 1 < ns_f; ++b) pf.slot[b] = b + 1;
            pf.ld = E; pf.query = mff.query; pf.query_floats = E;
            pf.nq = 1; pf.tinv = dTinv.data(); pf.tinv_floats = dTinv.size();
            pf.tsc = dTsc.data(); pf.tsc_floats = dTsc.size();
            pf.T = T; pf.NQA = NQA; pf.qi0 = mff.qi0; pf.t0 = 0; pf.ntok = ntok; pf.slot_cap = SLOT_CAP;
            pf.mk_slot = -1; pf.out = dOut.data(); pf.out_floats = TOK_E; pf.eps = 1e-6f;
            pf.mods[0] = {b_ptr(a, 3), w_ptr(a, 3), dZ.data(),
                          mcd::ROW_BYTES_F32H, ROWS, COLS, K_F32H, G_F32, ROWS, TOK_E, mcd::W_BYTES_F32H, Z_EL};
            cand_ffn.push_back(mcd::Plan<1>::make(pf));

            // Incumbent ctl_down plans
            if (ntok == 1) {
                std::array<cdf::ModuleInput, 3> ma{};
                for (int m = 0; m < 3; ++m) {
                    const int qi = (nq_a == 1) ? 0 : m;
                    WView wv{&t_desc, w_ptr(a, m), mcd::ROW_BYTES_F32H, K_F32H};
                    ma[m] = cdf::from_wview(wv, dOut.data() + static_cast<size_t>(qi) * E, E,
                                            b_ptr(a, m), E, mcd::W_BYTES_F32H, dZ.data() + static_cast<size_t>(m) * Z_EL, ROWS);
                }
                inc_a_m1.push_back(cdf::Plan<3>::make(ma, 8, 1e-6f));
                WView wvf{&t_desc, w_ptr(a, 3), mcd::ROW_BYTES_F32H, K_F32H};
                inc_f_m1.push_back(cdf::Plan<1>::make({cdf::from_wview(wvf, dOut.data(), E, b_ptr(a, 3), E, mcd::W_BYTES_F32H, dZ.data(), ROWS)}, 2, 1e-6f));
            } else if (ntok <= 8) {
                if (ntok >= 5) {
                    std::array<cdfd::ModuleInput, 3> ma{};
                    for (int m = 0; m < 3; ++m) {
                        const int qi = (nq_a == 1) ? 0 : m;
                        WView wv{&t_desc, w_ptr(a, m), mcd::ROW_BYTES_F32H, K_F32H};
                        ma[m] = cdfd::from_wview(wv, dOut.data() + static_cast<size_t>(qi) * ab_f, ab_f,
                                                 b_ptr(a, m), ab_f, mcd::W_BYTES_F32H, dZ.data() + static_cast<size_t>(m) * Z_EL, z_f, ROWS);
                    }
                    inc_a_m8.push_back(cdfd::DirectMPlan<3>::make(ma, ntok, 16, 1e-6f));
                } else {
                    std::array<cdfm::ModuleInput, 3> ma{};
                    for (int m = 0; m < 3; ++m) {
                        const int qi = (nq_a == 1) ? 0 : m;
                        WView wv{&t_desc, w_ptr(a, m), mcd::ROW_BYTES_F32H, K_F32H};
                        ma[m] = cdfm::from_wview(wv, dOut.data() + static_cast<size_t>(qi) * ab_f, ab_f,
                                                 b_ptr(a, m), ab_f, mcd::W_BYTES_F32H, dZ.data() + static_cast<size_t>(m) * Z_EL, z_f, ROWS);
                    }
                    inc_a_m4.push_back(cdfm::Plan<3>::make(ma, ntok, 8, cdfm::Arm::TOK1, 1e-6f));
                }
                WView wvf{&t_desc, w_ptr(a, 3), mcd::ROW_BYTES_F32H, K_F32H};
                inc_f_m28.push_back(cdfm::Plan<1>::make(
                    {cdfm::from_wview(wvf, dOut.data(), ab_f, b_ptr(a, 3), ab_f, mcd::W_BYTES_F32H, dZ.data(), z_f, ROWS)},
                    ntok, 4, cdfm::Arm::TOK1, 1e-6f));
            } else {
                std::array<cdfw::ModuleInput, 3> ma{};
                for (int m = 0; m < 3; ++m) {
                    const int qi = (nq_a == 1) ? 0 : m;
                    WView wv{&t_desc, w_ptr(a, m), mcd::ROW_BYTES_F32H, K_F32H};
                    ma[m] = cdfw::from_wview(wv, dOut.data() + static_cast<size_t>(qi) * ab_f, ab_f,
                                             b_ptr(a, m), ab_f, mcd::W_BYTES_F32H, dZ.data() + static_cast<size_t>(m) * Z_EL, z_f, ROWS);
                }
                inc_a_w.push_back(cdfw::Plan<3>::make(ma, ntok, 1e-6f));
                WView wvf{&t_desc, w_ptr(a, 3), mcd::ROW_BYTES_F32H, K_F32H};
                inc_f_w.push_back(cdfw::Plan<1>::make(
                    {cdfw::from_wview(wvf, dOut.data(), ab_f, b_ptr(a, 3), ab_f, mcd::W_BYTES_F32H, dZ.data(), z_f, ROWS)},
                    ntok, 1e-6f));
            }
        }

        fz::Warm wm{};
        auto run_inc_attn = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            for (int a = 0; a < N_APPS; ++a) {
                mixnp::mix_live_nopriv(d.q, mlo::MIX_NS_RMS, mf_attn[a], SLOT_CAP, E, dOut.data(), nullptr, 1e-6f, E, ntok, wm, 1);
                if (ntok == 1) cdf::launch_rwg<8, 3>(d.q, inc_a_m1[a]);
                else if (ntok <= 4) cdfm::launch_cfg<8, 3, cdfm::Arm::TOK1>(d.q, inc_a_m4[a]);
                else if (ntok <= 8) cdfd::launch_direct_m<16, 3>(d.q, inc_a_m8[a]);
                else cdfw::launch_tok2<3>(d.q, inc_a_w[a]);
            }
            d.q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };

        auto run_inc_ffn = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            for (int a = 0; a < N_APPS; ++a) {
                mixnp::mix_live_nopriv(d.q, mlo::MIX_NS_RMS, mf_ffn[a], SLOT_CAP, E, dOut.data(), nullptr, 1e-6f, E, ntok, wm, 1);
                if (ntok == 1) cdf::launch_rwg<2, 1>(d.q, inc_f_m1[a]);
                else if (ntok <= 8) cdfm::launch_cfg<4, 1, cdfm::Arm::TOK1>(d.q, inc_f_m28[a]);
                else cdfw::launch_tok2<1>(d.q, inc_f_w[a]);
            }
            d.q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };

        auto run_inc_all48 = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            for (int a = 0; a < N_APPS; ++a) {
                mixnp::mix_live_nopriv(d.q, mlo::MIX_NS_RMS, mf_attn[a], SLOT_CAP, E, dOut.data(), nullptr, 1e-6f, E, ntok, wm, 1);
                if (ntok == 1) cdf::launch_rwg<8, 3>(d.q, inc_a_m1[a]);
                else if (ntok <= 4) cdfm::launch_cfg<8, 3, cdfm::Arm::TOK1>(d.q, inc_a_m4[a]);
                else if (ntok <= 8) cdfd::launch_direct_m<16, 3>(d.q, inc_a_m8[a]);
                else cdfw::launch_tok2<3>(d.q, inc_a_w[a]);

                mixnp::mix_live_nopriv(d.q, mlo::MIX_NS_RMS, mf_ffn[a], SLOT_CAP, E, dOut.data(), nullptr, 1e-6f, E, ntok, wm, 1);
                if (ntok == 1) cdf::launch_rwg<2, 1>(d.q, inc_f_m1[a]);
                else if (ntok <= 8) cdfm::launch_cfg<4, 1, cdfm::Arm::TOK1>(d.q, inc_f_m28[a]);
                else cdfw::launch_tok2<1>(d.q, inc_f_w[a]);
            }
            d.q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };

        auto run_cand_attn = [&](mcd::Schedule sc) {
            return [&, sc]() -> double {
                const auto t0 = std::chrono::steady_clock::now();
                for (int a = 0; a < N_APPS; ++a) mcd::launch<3>(d.q, cand_attn[a], sc);
                d.q.wait_and_throw();
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            };
        };

        auto run_cand_ffn = [&](mcd::Schedule sc) {
            return [&, sc]() -> double {
                const auto t0 = std::chrono::steady_clock::now();
                for (int a = 0; a < N_APPS; ++a) mcd::launch<1>(d.q, cand_ffn[a], sc);
                d.q.wait_and_throw();
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            };
        };

        auto run_cand_all48 = [&](mcd::Schedule sa, mcd::Schedule sf) {
            return [&, sa, sf]() -> double {
                const auto t0 = std::chrono::steady_clock::now();
                for (int a = 0; a < N_APPS; ++a) {
                    mcd::launch<3>(d.q, cand_attn[a], sa);
                    mcd::launch<1>(d.q, cand_ffn[a], sf);
                }
                d.q.wait_and_throw();
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            };
        };

        char lbl[96];
        if (ntok == 1) {
            std::snprintf(lbl, sizeof(lbl), "%s Attn 24L [SPLIT_8 WG256]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_attn, run_cand_attn(mcd::Schedule::SPLIT_8));
            std::snprintf(lbl, sizeof(lbl), "%s Attn 24L [DIRECT_8 WG128]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_attn, run_cand_attn(mcd::Schedule::DIRECT_8));
            std::snprintf(lbl, sizeof(lbl), "%s FFN  24L [SPLIT_2 WG256]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_ffn, run_cand_ffn(mcd::Schedule::SPLIT_2));
            std::snprintf(lbl, sizeof(lbl), "%s FFN  24L [SPLIT_4 WG256]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_ffn, run_cand_ffn(mcd::Schedule::SPLIT_4));
            std::snprintf(lbl, sizeof(lbl), "%s ALL  48L [S8 + S2]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_all48, run_cand_all48(mcd::Schedule::SPLIT_8, mcd::Schedule::SPLIT_2));
        } else if (ntok <= 8) {
            std::snprintf(lbl, sizeof(lbl), "%s Attn 24L [DIRECT_16 WG256]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_attn, run_cand_attn(mcd::Schedule::DIRECT_16));
            std::snprintf(lbl, sizeof(lbl), "%s Attn 24L [SPLIT_8 WG256]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_attn, run_cand_attn(mcd::Schedule::SPLIT_8));
            std::snprintf(lbl, sizeof(lbl), "%s FFN  24L [SPLIT_4 WG256]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_ffn, run_cand_ffn(mcd::Schedule::SPLIT_4));
            std::snprintf(lbl, sizeof(lbl), "%s FFN  24L [DIRECT_8 WG128]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_ffn, run_cand_ffn(mcd::Schedule::DIRECT_8));
            std::snprintf(lbl, sizeof(lbl), "%s ALL  48L [D16 + S4]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_all48, run_cand_all48(mcd::Schedule::DIRECT_16, mcd::Schedule::SPLIT_4));
            std::snprintf(lbl, sizeof(lbl), "%s ALL  48L [S8 + S4]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_all48, run_cand_all48(mcd::Schedule::SPLIT_8, mcd::Schedule::SPLIT_4));
        } else {
            std::snprintf(lbl, sizeof(lbl), "%s Attn 24L [WIDE_TOK2 <32,3>]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_attn, run_cand_attn(mcd::Schedule::WIDE_TOK2));
            std::snprintf(lbl, sizeof(lbl), "%s FFN  24L [WIDE_TOK2 <16,1>]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_ffn, run_cand_ffn(mcd::Schedule::WIDE_TOK2));
            std::snprintf(lbl, sizeof(lbl), "%s FFN  24L [DIRECT_16 TOK1]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_ffn, run_cand_ffn(mcd::Schedule::DIRECT_16));
            std::snprintf(lbl, sizeof(lbl), "%s ALL  48L [TOK2 + D16]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_all48, run_cand_all48(mcd::Schedule::WIDE_TOK2, mcd::Schedule::DIRECT_16));
            std::snprintf(lbl, sizeof(lbl), "%s ALL  48L [TOK2 + TOK2]", mode_tag);
            run_abba_cold(d.q, fbuf, lbl, rounds, run_inc_all48, run_cand_all48(mcd::Schedule::WIDE_TOK2, mcd::Schedule::WIDE_TOK2));
        }
    };

    bench_for_ntok(1,  "M=1 ");
    bench_for_ntok(4,  "M=4 ");
    bench_for_ntok(8,  "M=8 ");
    bench_for_ntok(16, "W=16");
    bench_for_ntok(32, "W=32");
}

// ---- Part B: Lever #61D-1b Benchmark ---------------------------------------------------------------------------

void bench_61d1b(Device &d, DevBuf<uint32_t> &fbuf, int rounds) {
    std::printf("\n=== LEVER #61D-1b: MixPeNoPrivK + RmsPeNoPrivK vs incumbents (cold-L2 ABBA, %d rounds) ===\n", rounds);
    std::printf("%-48s | %10s | %10s | %18s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-------------------------------------------------+------------+------------+--------------------+------\n");

    constexpr int MAX_TOK = 32;
    constexpr int T = 32;
    constexpr int NQA = 64;
    constexpr int SLOT_CAP = 8;
    constexpr size_t TOK_E = static_cast<size_t>(MAX_TOK) * E;

    DevBuf<float> dStates(d.q, static_cast<size_t>(SLOT_CAP) * TOK_E);
    DevBuf<float> dQueries(d.q, static_cast<size_t>(NQA) * E);
    DevBuf<float> dNormW(d.q, static_cast<size_t>(N_APPS) * 3u * E);
    DevBuf<float> dTinv(d.q, static_cast<size_t>(SLOT_CAP) * T);
    DevBuf<float> dTsc(d.q, static_cast<size_t>(SLOT_CAP) * T * NQA);
    DevBuf<float> dY(d.q, 3u * TOK_E);
    DevBuf<uint16_t> dPe(d.q, 4u * mpnp::XW_SLOT);
    DevBuf<uint64_t> dQall(d.q, NQA);

    std::vector<uint64_t> hQall(NQA);
    std::vector<size_t> hQext(NQA, E);
    for (int i = 0; i < NQA; ++i)
        hQall[i] = reinterpret_cast<uint64_t>(dQueries.data() + static_cast<size_t>(i) * E);

    Rng rng(0x61D1B001ull);
    {
        std::vector<float> hst(dStates.size()), hq(dQueries.size()), hw(dNormW.size());
        std::vector<float> hti(dTinv.size()), hts(dTsc.size());
        for (auto &x : hst) x = rng.next_f32(-1.0f, 1.0f);
        for (auto &x : hq) x = rng.next_f32(-1.0f, 1.0f);
        for (auto &x : hw) x = rng.next_f32(0.5f, 1.5f);
        for (auto &x : hti) x = rng.next_f32(0.5f, 1.5f);
        for (auto &x : hts) x = rng.next_f32(-2.0f, 2.0f);
        d.q.memcpy(dStates.data(), hst.data(), hst.size() * sizeof(float));
        d.q.memcpy(dQueries.data(), hq.data(), hq.size() * sizeof(float));
        d.q.memcpy(dNormW.data(), hw.data(), hw.size() * sizeof(float));
        d.q.memcpy(dTinv.data(), hti.data(), hti.size() * sizeof(float));
        d.q.memcpy(dTsc.data(), hts.data(), hts.size() * sizeof(float));
        d.q.memcpy(dQall.data(), hQall.data(), hQall.size() * sizeof(uint64_t));
        d.q.wait_and_throw();
    }

    auto state_ptr = [&](int sl) -> const float * { return dStates.data() + static_cast<size_t>(sl) * TOK_E; };
    auto nw_ptr = [&](int a, int j) -> const float * { return dNormW.data() + (static_cast<size_t>(a) * 3u + j) * E; };

    for (int m : {4, 8, 16, 32}) {
        const int mp = mpnp::pe_mp_wide(m);
        const size_t stride = mpnp::default_slot_stride(m);
        const size_t pe_cap = 4u * stride;

        // Build candidate plans (1 RmsPe + 23 MixPe = 24 apps)
        mpnp::NormDesc cnd0{};
        cnd0.nj = 1; cnd0.m = m; cnd0.mp = mp; cnd0.cols = E; cnd0.eps = 1e-6f;
        cnd0.j[0] = {state_ptr(0), E, TOK_E, nw_ptr(0, 0), E, dY.data(), E, TOK_E, nullptr, 0};
        mpnp::Consumer ckc0{};
        for (int k = 0; k < mpnp::NMAT; ++k) { ckc0.present[k] = true; ckc0.xe[k] = true; }
        ckc0.in[0] = ckc0.in[1] = ckc0.in[2] = dY.data();
        ckc0.launch = true; ckc0.pe_base = dPe.data(); ckc0.pe_cap = pe_cap; ckc0.slot_stride = stride;
        const mpnp::NormPlan cand_rms0 = mpnp::admit_norm(cnd0, ckc0);

        std::vector<mpnp::MixPlan> cand_mix; cand_mix.reserve(N_APPS - 1);
        std::vector<aip::MixPlan> inc_aip_mix;
        std::vector<fz::MixF> inc_wide_mf;
        std::vector<fz::NormOut> inc_wide_no;

        aip::NormDesc ind0{};
        ind0.nj = 1; ind0.m = m; ind0.mp = mp; ind0.cols = E; ind0.eps = 1e-6f;
        ind0.j[0] = {state_ptr(0), E, TOK_E, nw_ptr(0, 0), E, dY.data(), E, TOK_E, nullptr, 0};
        aip::Consumer ikc0{};
        for (int k = 0; k < aip::NMAT; ++k) { ikc0.present[k] = true; ikc0.xe[k] = true; }
        ikc0.in[0] = ikc0.in[1] = ikc0.in[2] = dY.data();
        ikc0.launch = true; ikc0.xdPe = dPe.data(); ikc0.pe_cap = 4u * aip::XE_SLOT;
        std::optional<aip::NormPlan> inc_aip_rms0;
        if (m <= 8) inc_aip_rms0.emplace(aip::admit_norm(ind0, ikc0));

        for (int a = 1; a < N_APPS; ++a) {
            const int ns = NONLOOP_ATTN_NS[a];
            const int nq = NONLOOP_ATTN_NQ[a];
            const bool save = NONLOOP_ATTN_SAVE[a];
            const int qi0 = (a * 2) % (NQA - 3);
            const int mk_slot = save ? 6 : -1;

            mpnp::MixDesc md{};
            md.ns = ns;
            for (int s = 0; s < ns; ++s) { md.st[s] = state_ptr(s); md.st_cap[s] = TOK_E; }
            for (int b = 0; b + 1 < ns; ++b) md.slot[b] = b;
            md.ld = E; md.t0 = 0; md.m = m; md.mp = mp; md.cols = E;
            md.query = dQueries.data() + static_cast<size_t>(qi0) * E; md.q_cap = static_cast<size_t>(nq) * E;
            md.nq = nq; md.qi0 = qi0; md.tinv = dTinv.data(); md.tsc = dTsc.data();
            md.T = T; md.NQA = NQA; md.slot_cap = SLOT_CAP; md.mk_slot = mk_slot;
            md.qall = save ? dQall.data() : nullptr; md.qall_cap = save ? NQA : 0;
            md.qall_host = save ? hQall.data() : nullptr; md.qall_ext = save ? hQext.data() : nullptr;
            for (int j = 0; j < nq; ++j) {
                md.w[j] = nw_ptr(a, j); md.w_cap[j] = E;
                md.y[j] = dY.data() + static_cast<size_t>(j) * TOK_E; md.y_cap[j] = TOK_E;
            }
            md.eps = 1e-6f;
            mpnp::Consumer ckc{};
            for (int k = 0; k < mpnp::NMAT; ++k) { ckc.present[k] = true; ckc.xe[k] = true; }
            for (int j = 0; j < 3; ++j) ckc.in[j] = dY.data() + static_cast<size_t>((nq == 1) ? 0 : j) * TOK_E;
            ckc.launch = true; ckc.pe_base = dPe.data(); ckc.pe_cap = pe_cap; ckc.slot_stride = stride;
            cand_mix.push_back(mpnp::admit_mix(md, ckc));

            if (m <= 8) {
                aip::MixDesc amd{};
                amd.ns = ns;
                for (int s = 0; s < ns; ++s) { amd.st[s] = state_ptr(s); amd.st_cap[s] = TOK_E; }
                for (int b = 0; b + 1 < ns; ++b) amd.slot[b] = b;
                amd.ld = E; amd.t0 = 0; amd.m = m; amd.mp = mp; amd.cols = E;
                amd.query = md.query; amd.q_cap = md.q_cap;
                amd.nq = nq; amd.qi0 = qi0; amd.tinv = dTinv.data(); amd.tsc = dTsc.data();
                amd.T = T; amd.NQA = NQA; amd.slot_cap = SLOT_CAP; amd.mk_slot = mk_slot;
                amd.qall = md.qall; amd.qall_cap = md.qall_cap;
                amd.qall_host = md.qall_host; amd.qall_ext = md.qall_ext;
                for (int j = 0; j < nq; ++j) {
                    amd.w[j] = md.w[j]; amd.w_cap[j] = E;
                    amd.y[j] = md.y[j]; amd.y_cap[j] = TOK_E;
                }
                amd.eps = 1e-6f;
                aip::Consumer ikc{};
                for (int k = 0; k < aip::NMAT; ++k) { ikc.present[k] = true; ikc.xe[k] = true; }
                for (int j = 0; j < 3; ++j) ikc.in[j] = ckc.in[j];
                ikc.launch = true; ikc.xdPe = dPe.data(); ikc.pe_cap = 4u * aip::XE_SLOT;
                inc_aip_mix.push_back(aip::admit_mix(amd, ikc));
            } else {
                fz::MixF mf{};
                mf.ns = ns;
                for (int s = 0; s < ns; ++s) mf.st[s] = state_ptr(s);
                for (int b = 0; b + 1 < ns; ++b) mf.slot[b] = b;
                mf.query = md.query; mf.nq = nq;
                mf.tinv = dTinv.data(); mf.tsc = dTsc.data();
                mf.T = T; mf.NQA = NQA; mf.qi0 = qi0; mf.t0 = 0; mf.mk_slot = mk_slot;
                mf.qall = md.qall;
                fz::NormOut no{};
                for (int j = 0; j < nq; ++j) { no.y[j] = dY.data() + static_cast<size_t>(j) * TOK_E; no.w[j] = md.w[j]; }
                inc_wide_mf.push_back(mf);
                inc_wide_no.push_back(no);
            }
        }

        fz::Warm wm{};
        auto run_inc = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            if (m <= 8) {
                aip::rms_norm_pe_m(d.q, *inc_aip_rms0);
                for (int a = 0; a < N_APPS - 1; ++a) aip::mix_live_pe_m(d.q, inc_aip_mix[a]);
            } else {
                // Wide incumbent: rms_norm + xw_split + 23x (mix_norm + xw_split) = 48 launches!
                ops::rms_norm(d.q, state_ptr(0), dY.data(), nw_ptr(0, 0), E, m, 1e-6f);
                if (mp == 16) xd_inc::splite<16>(d.q, dY.data(), E, m, E, dPe.data());
                else xd_inc::splite<32>(d.q, dY.data(), E, m, E, dPe.data());
                for (int a = 0; a < N_APPS - 1; ++a) {
                    const auto &mf = inc_wide_mf[a];
                    const auto &no = inc_wide_no[a];
                    if (mf.mk_slot < 0) {
                        mixnp::mix_live_nopriv(d.q, mlo::MIX_NS_RMS, mf, SLOT_CAP, E, nullptr, &no, 1e-6f, E, m, wm, 1);
                    } else {
                        fz::mix_fused(d.q, mf, E, nullptr, &no, 1e-6f, E, m, wm, 1);
                    }
                    if (mf.nq == 3) {
                        if (mp == 16) xd_inc::splite3<16>(d.q, no.y[0], no.y[1], no.y[2], E, m, E, dPe.data(), stride);
                        else xd_inc::splite3<32>(d.q, no.y[0], no.y[1], no.y[2], E, m, E, dPe.data(), stride);
                    } else {
                        if (mp == 16) xd_inc::splite<16>(d.q, no.y[0], E, m, E, dPe.data());
                        else xd_inc::splite<32>(d.q, no.y[0], E, m, E, dPe.data());
                    }
                }
            }
            d.q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };

        auto run_cand = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            mpnp::launch_rms_pe(d.q, cand_rms0);
            for (int a = 0; a < N_APPS - 1; ++a) mpnp::launch_mix_pe(d.q, cand_mix[a]);
            d.q.wait_and_throw();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };

        char lbl[96];
        if (m <= 8)
            std::snprintf(lbl, sizeof(lbl), "DF2  M=%-2d (1 rms_pe + 23 mix_pe vs aip)", m);
        else
            std::snprintf(lbl, sizeof(lbl), "Wide W=%-2d (24 PE vs 24 norm + 24 xw_split)", m);
        run_abba_cold(d.q, fbuf, lbl, rounds, run_inc, run_cand);
    }
}

} // namespace

int main() {
    try {
        Device d(0);
        std::printf("[bench] Device: %s\n", d.dev.get_info<sycl::info::device::name>().c_str());
        DevBuf<uint32_t> fbuf(d.q, L2_FLUSH_U32);
        d.q.fill<uint32_t>(fbuf.data(), 0x5A5A5A5Au, fbuf.size()).wait_and_throw();

        const int rounds = 16;
        bench_61d1a(d, fbuf, rounds);
        bench_61d1b(d, fbuf, rounds);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "BENCH FATAL: %s\n", e.what());
        return 1;
    }
}
