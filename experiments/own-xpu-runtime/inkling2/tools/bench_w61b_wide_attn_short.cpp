// bench_w61b_wide_attn_short.cpp: Tier-1 Cold-L2 Paired ABBA Microbenchmark on Card 2 ONLY
// for Win 61B (WideAttnWinShortK<WGT> + Folded WidePrepDirectK + Optional B2-PE xw_split).
//
// 16 rounds, 36 MiB L2 flush before EVERY A1/B1/B2/A2 run, 40 windowed apps/step,
// 8 distinct KV sets (~2.0 GiB total KV -> genuinely L2-cold across sets even at nk=40).
// Covers W in {9, 16, 32}, nk in {40, 110, 128, 129, 256, 512, 1024}, ring9 AND mask.

#ifndef INK_WIDE_MULTI
#define INK_WIDE_MULTI 1
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include "../src/fused.hpp"
#include "../src/attn_prep_opt.hpp"
#include "../src/attn_win_short.hpp"
#include "../src/swa_ring_wide.hpp"
#include "../src/wide_attn_prep.hpp"
#include "../src/wide_attn_win_norm.hpp"
#include "../src/xmx_dense_wide.hpp"
#include "../src/wide_attn_win_short.hpp"

using namespace ink;

namespace {

constexpr int NH = 24;
constexpr int NKVH = 8;
constexpr int HD = 128;
constexpr int KD = NKVH * HD; // 1024
constexpr int NR = 16;
constexpr int EXT = 1024;
constexpr int WIN = 1024;
constexpr int CONV_W = 4;
constexpr int MAX_W = 32;
constexpr int CALLS = 40; // 40 windowed attention apps per step
constexpr int SETS = 8;   // 8 distinct KV cache sets (~2.0 GiB) -> L2-cold even at nk=40!
constexpr int MASK_VLD = 2048;
constexpr int MASK_KM = 2047;
constexpr int R9_VLD = swa9::RING; // 1152
constexpr size_t ST_SLOT_F = awns::PROD_ST_SLOT_F; // 19,968
constexpr size_t L2_FLUSH_BYTES = 36ull << 20;     // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

std::vector<std::string> g_async_errors;
void on_async(sycl::exception_list el) {
    for (const std::exception_ptr &e : el) {
        try { std::rethrow_exception(e); }
        catch (const std::exception &x) { g_async_errors.emplace_back(x.what()); }
        catch (...) { g_async_errors.emplace_back("(unknown async exception)"); }
    }
}
void check_async() {
    if (!g_async_errors.empty()) {
        std::string msg = "SYCL async error: " + g_async_errors.front();
        g_async_errors.clear();
        throw std::runtime_error(msg);
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t u32() noexcept {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        return lo + (hi - lo) * (static_cast<float>(u32() & 0xFFFFFFu) * (1.0f / 16777216.0f));
    }
    sycl::half f16(float lo = -1.5f, float hi = 1.5f) noexcept { return static_cast<sycl::half>(f32(lo, hi)); }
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
    check_async();
}

double gpu_span_us(const std::vector<sycl::event> &evs) {
    const uint64_t t0 = evs.front().get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t t1 = evs.back().get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(t1 - t0) * 1e-3;
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct AbbaRes {
    double med_a = 0, med_b = 0, med_d = 0, pct = 0;
    int wins = 0, rounds = 0;
};

template <class FInc, class FCand>
AbbaRes run_abba_cold(sycl::queue &q, DevBuf<uint32_t> &fbuf, const char *label, int rounds,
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
    AbbaRes res;
    res.med_a = median_val(va);
    res.med_b = median_val(vb);
    res.med_d = median_val(vd);
    res.pct = (res.med_a > 0.0) ? (100.0 * res.med_d / res.med_a) : 0.0;
    res.wins = wins;
    res.rounds = rounds;
    std::printf("%-50s | %8.1f us | %8.1f us | %+8.1f us (%+5.1f%%) | %2d/%-2d\n",
                label, res.med_a, res.med_b, res.med_d, res.pct, res.wins, res.rounds);
    std::fflush(stdout);
    return res;
}

void print_hdr(const char *title) {
    std::printf("\n=== %s ===\n", title);
    std::printf("%-50s | %11s | %11s | %19s | %s\n", "Scenario (40 windowed apps/step)", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("---------------------------------------------------+-------------+-------------+---------------------+------\n");
    std::fflush(stdout);
}

struct Arena {
    size_t q_n, qc_n, kv_n, cv_n, r_n, rc_clip_n, rb_n, tab_n, sink_n, k_slot_h, v_slot_h, pe_n;
    DevBuf<float> dQ_raw, dQ_work, dQc, dKr, dVr, dKconv, dVconv, dR, dRc, dRelClip, dRelBias, dTab, dSink, dGate;
    DevBuf<float> dOutA, dOutB;
    DevBuf<uint16_t> dPeA, dPeB;
    DevBuf<float> dStIn, dStOut;
    DevBuf<sycl::half> dK, dV;
    std::array<DevBuf<fz::SeqRow>, SETS> dMr, dMr_r9_prep;

    explicit Arena(sycl::queue &q)
        : q_n(static_cast<size_t>(MAX_W) * NH * HD),
          qc_n(static_cast<size_t>(NH) * HD),
          kv_n(static_cast<size_t>(MAX_W) * KD),
          cv_n(static_cast<size_t>(KD) * CONV_W),
          r_n(static_cast<size_t>(MAX_W) * NH * NR),
          rc_clip_n(static_cast<size_t>(NH) * NR),
          rb_n(static_cast<size_t>(EXT) * NR),
          tab_n(static_cast<size_t>(MAX_W) * NH * EXT),
          sink_n(static_cast<size_t>(MAX_W) * NH),
          k_slot_h(static_cast<size_t>(MASK_VLD) * KD),
          v_slot_h(static_cast<size_t>(MASK_VLD) * KD),
          pe_n(3u * static_cast<size_t>(NH * HD) * 32u),
          dQ_raw(q, q_n), dQ_work(q, q_n), dQc(q, qc_n), dKr(q, kv_n), dVr(q, kv_n),
          dKconv(q, cv_n), dVconv(q, cv_n), dR(q, r_n), dRc(q, r_n), dRelClip(q, rc_clip_n),
          dRelBias(q, rb_n), dTab(q, tab_n), dSink(q, sink_n), dGate(q, q_n),
          dOutA(q, q_n), dOutB(q, q_n), dPeA(q, pe_n), dPeB(q, pe_n),
          dStIn(q, static_cast<size_t>(SETS) * MAX_W * ST_SLOT_F),
          dStOut(q, static_cast<size_t>(SETS) * MAX_W * ST_SLOT_F),
          dK(q, static_cast<size_t>(SETS) * MAX_W * k_slot_h),
          dV(q, static_cast<size_t>(SETS) * MAX_W * v_slot_h) {
        for (int s = 0; s < SETS; ++s) {
            dMr[s] = DevBuf<fz::SeqRow>(q, MAX_W);
            dMr_r9_prep[s] = DevBuf<fz::SeqRow>(q, MAX_W);
        }
        Rng rng(0x61BBE4C4ull);
        auto init_f = [&](DevBuf<float> &b, float lo, float hi) {
            std::vector<float> h(b.size());
            for (float &v : h) v = rng.f32(lo, hi);
            q.memcpy(b.data(), h.data(), h.size() * sizeof(float)).wait_and_throw();
        };
        init_f(dQ_raw, -1.0f, 1.0f);
        q.memcpy(dQ_work.data(), dQ_raw.data(), q_n * sizeof(float)).wait_and_throw();
        init_f(dQc, 0.7f, 1.3f);
        init_f(dKr, -1.0f, 1.0f);
        init_f(dVr, -1.0f, 1.0f);
        init_f(dKconv, -0.4f, 0.4f);
        init_f(dVconv, -0.4f, 0.4f);
        init_f(dR, -0.8f, 0.8f);
        init_f(dRelClip, 0.7f, 1.3f);
        init_f(dRelBias, -0.3f, 0.3f);
        init_f(dTab, -0.3f, 0.3f);
        init_f(dSink, -1.0f, 1.0f);
        init_f(dGate, -2.0f, 2.0f);
        {
            std::vector<float> hSt(MAX_W * ST_SLOT_F);
            for (float &v : hSt) v = rng.f32(-0.5f, 0.5f);
            for (int s = 0; s < SETS; ++s) {
                q.memcpy(dStIn.data() + static_cast<size_t>(s) * MAX_W * ST_SLOT_F, hSt.data(), hSt.size() * sizeof(float));
            }
            q.wait_and_throw();
        }
        {
            std::vector<sycl::half> hSlice(k_slot_h);
            for (size_t i = 0; i < k_slot_h; ++i) hSlice[i] = rng.f16(-1.0f, 1.0f);
            for (int s = 0; s < SETS; ++s) {
                for (int t = 0; t < MAX_W; ++t) {
                    const size_t off = (static_cast<size_t>(s) * MAX_W + static_cast<size_t>(t)) * k_slot_h;
                    q.memcpy(dK.data() + off, hSlice.data(), k_slot_h * sizeof(sycl::half));
                    q.memcpy(dV.data() + off, hSlice.data(), v_slot_h * sizeof(sycl::half));
                }
            }
            q.wait_and_throw();
        }
    }
};

template <int WGT>
void run_cell_wgt(sycl::queue &q, DevBuf<uint32_t> &fbuf, Arena &ar, int W, int nk_target, bool is_ring9, int rounds) {
    const int vld = is_ring9 ? R9_VLD : MASK_VLD;
    const int km = is_ring9 ? 0 : MASK_KM;
    const int k_cap_pos = is_ring9 ? R9_VLD : MASK_VLD;
    const size_t ks = static_cast<size_t>(k_cap_pos) * KD;
    const size_t vs = static_cast<size_t>(vld) * KD;
    const int pe_mp = awns::wide_pe_mp(W);
    const float scale = 0.0883883476f;
    const float qk_clip = 5.0f;
    const float rel_clip_thr = 3.0f;
    const float eps = 1e-6f;
    const float kv_scale = fz::conv_scale(false);

    // Build realistic positions around nk_target (max live keys == nk_target)
    std::array<std::vector<fz::SeqRow>, SETS> mr_host, mr_r9_host;
    int pmax = 0;
    for (int s = 0; s < SETS; ++s) {
        mr_host[s].resize(static_cast<size_t>(W));
        mr_r9_host[s].resize(static_cast<size_t>(W));
        for (int t = 0; t < W; ++t) {
            const size_t kv_off = (static_cast<size_t>(s) * MAX_W + static_cast<size_t>(t)) * ar.k_slot_h;
            const size_t st_off = (static_cast<size_t>(s) * MAX_W + static_cast<size_t>(t)) * ST_SLOT_F;
            int pos;
            if (nk_target == 1024) {
                pos = 1200 + (t * 13 + s * 7) % 415; // full 1024-key window
            } else {
                // Realistic heterogeneous batch with max nk == nk_target (spread ~15% below nk_target)
                const int spread = std::max(1, nk_target / 6);
                pos = (t == 0) ? (nk_target - 1) : std::max(0, (nk_target - 1) - ((t * 7 + s * 3) % spread));
            }
            pmax = std::max(pmax, pos);
            mr_host[s][t].st_in = ar.dStIn.data() + st_off;
            mr_host[s][t].st_out = ar.dStOut.data() + st_off;
            mr_host[s][t].Kc = ar.dK.data() + kv_off;
            mr_host[s][t].Vc = ar.dV.data() + kv_off;
            mr_host[s][t].pos = pos;
            mr_r9_host[s][t] = mr_host[s][t];
            mr_r9_host[s][t].pos = swa9::ring_slot_mod9(pos);
        }
        q.memcpy(ar.dMr[s].data(), mr_host[s].data(), static_cast<size_t>(W) * sizeof(fz::SeqRow));
        q.memcpy(ar.dMr_r9_prep[s].data(), mr_r9_host[s].data(), static_cast<size_t>(W) * sizeof(fz::SeqRow));
    }
    q.wait_and_throw();

    const int tab_live = bias_live_dist(EXT, pmax);

    // Pre-build plans per set
    std::vector<awp::Plan> p_prep;
    std::vector<fz::PrepArgs> p_prep_apo;
    std::vector<awnw::Plan> p_awnw;
    std::vector<awns::ShortPlan<WGT>> p_short;
    std::vector<awns::FusedPlan<WGT, false>> p_fused;
    std::vector<awns::FusedPlan<WGT, true>> p_fused_pe;
    std::vector<awns::FusedPlan<WGT, true>> p_fused_pe_only;

    for (int s = 0; s < SETS; ++s) {
        if (W >= awp::M_MIN) {
            awp::Spec sp{};
            sp.ntok = W; sp.nh = NH; sp.nkvh = NKVH; sp.hd = HD; sp.nr = NR; sp.ext = EXT; sp.tab_live = tab_live;
            sp.k_cap_pos = k_cap_pos; sp.vld = vld; sp.km = km; sp.full = false; sp.is_ring9 = is_ring9;
            sp.qk_clip = qk_clip; sp.rel_clip_thr = rel_clip_thr; sp.eps = eps; sp.kv_scale = kv_scale;
            sp.Q = ar.dQ_work.data(); sp.q_clip = ar.dQc.data(); sp.Kr = ar.dKr.data(); sp.Vr = ar.dVr.data();
            sp.k_conv = ar.dKconv.data(); sp.v_conv = ar.dVconv.data();
            sp.R = ar.dR.data(); sp.Rc = ar.dRc.data(); sp.rel_clip = ar.dRelClip.data(); sp.rel_bias = ar.dRelBias.data();
            sp.tab = ar.dTab.data(); sp.mr = ar.dMr[s].data(); sp.mr_host = mr_host[s].data(); sp.mr_count = W;
            sp.q_floats = ar.q_n; sp.q_clip_floats = ar.qc_n; sp.kr_floats = ar.kv_n; sp.vr_floats = ar.kv_n;
            sp.k_conv_floats = ar.cv_n; sp.v_conv_floats = ar.cv_n; sp.r_floats = ar.r_n; sp.rc_floats = ar.r_n;
            sp.rel_clip_floats = ar.rc_clip_n; sp.rel_bias_floats = ar.rb_n; sp.tab_floats = ar.tab_n;
            sp.st_slot_floats = ST_SLOT_F; sp.k_slot_halves = ks; sp.v_slot_halves = vs;
            p_prep.push_back(awp::Plan::make(sp));
        } else {
            fz::PrepArgs pa{};
            pa.ntok = W; pa.pos0 = 0; pa.nh = NH; pa.nkvh = NKVH; pa.hd = HD; pa.nr = NR; pa.ext = EXT;
            pa.full = false; pa.Q = ar.dQ_work.data(); pa.q_clip = ar.dQc.data(); pa.qk_clip = qk_clip;
            pa.Kr = ar.dKr.data(); pa.Vr = ar.dVr.data(); pa.k_conv = ar.dKconv.data(); pa.v_conv = ar.dVconv.data();
            pa.vld = vld; pa.km = is_ring9 ? 0x7fffffff : km;
            pa.eps = eps; pa.kv_scale = kv_scale;
            pa.R = ar.dR.data(); pa.Rc = ar.dRc.data(); pa.rel_clip = ar.dRelClip.data(); pa.rel_clip_thr = rel_clip_thr;
            pa.rel_bias = ar.dRelBias.data(); pa.tab = ar.dTab.data(); pa.tab_live = tab_live;
            pa.mr = is_ring9 ? ar.dMr_r9_prep[s].data() : ar.dMr[s].data();
            p_prep_apo.push_back(pa);
        }

        if (is_ring9 || W >= 16) {
            awnw::Input in{};
            in.Q = ar.dQ_work.data(); in.tab = ar.dTab.data(); in.sink = ar.dSink.data(); in.gate = ar.dGate.data();
            in.out = ar.dOutA.data(); in.mr = ar.dMr[s].data(); in.mr_host = mr_host[s].data();
            in.vld = vld; in.ntok = W; in.nh = NH; in.nkvh = NKVH; in.hd = HD; in.ext = EXT; in.win = WIN;
            in.scale = scale; in.km = km; in.is_ring9 = is_ring9; in.skip = true;
            in.q_floats = ar.q_n; in.tab_floats = ar.tab_n; in.sink_floats = ar.sink_n; in.gate_floats = ar.q_n; in.out_floats = ar.q_n;
            in.mr_count = W; in.k_slot_halves = ks; in.v_slot_halves = vs; in.st_slot_floats = ST_SLOT_F;
            p_awnw.push_back(awnw::Plan::make(in));
        }

        {
            awns::Input in{};
            in.Q = ar.dQ_work.data(); in.tab = ar.dTab.data(); in.sink = ar.dSink.data(); in.gate = ar.dGate.data();
            in.out = ar.dOutB.data(); in.mr = ar.dMr[s].data(); in.mr_host = mr_host[s].data();
            in.vld = vld; in.ntok = W; in.nh = NH; in.nkvh = NKVH; in.hd = HD; in.ext = EXT; in.win = WIN;
            in.scale = scale; in.km = km; in.is_ring9 = is_ring9; in.skip = true;
            in.q_floats = ar.q_n; in.tab_floats = ar.tab_n; in.sink_floats = ar.sink_n; in.gate_floats = ar.q_n; in.out_floats = ar.q_n;
            in.mr_count = W; in.k_slot_halves = ks; in.v_slot_halves = vs; in.st_slot_floats = ST_SLOT_F;
            p_short.push_back(awns::ShortPlan<WGT>::make(in));
        }

        {
            awns::FusedInput fi{};
            fi.ntok = W; fi.nh = NH; fi.nkvh = NKVH; fi.hd = HD; fi.nr = NR; fi.ext = EXT; fi.win = WIN;
            fi.k_cap_pos = k_cap_pos; fi.vld = vld; fi.km = km; fi.is_ring9 = is_ring9; fi.skip = true;
            fi.scale = scale; fi.qk_clip = qk_clip; fi.rel_clip_thr = rel_clip_thr; fi.eps = eps; fi.kv_scale = kv_scale;
            fi.Q = ar.dQ_raw.data(); fi.q_clip = ar.dQc.data(); fi.Kr = ar.dKr.data(); fi.Vr = ar.dVr.data();
            fi.k_conv = ar.dKconv.data(); fi.v_conv = ar.dVconv.data(); fi.R = ar.dR.data(); fi.rel_clip = ar.dRelClip.data();
            fi.rel_bias = ar.dRelBias.data(); fi.sink = ar.dSink.data(); fi.gate = ar.dGate.data();
            fi.out = ar.dOutB.data(); fi.mr = ar.dMr[s].data(); fi.mr_host = mr_host[s].data();
            fi.q_floats = ar.q_n; fi.q_clip_floats = ar.qc_n; fi.kr_floats = ar.kv_n; fi.vr_floats = ar.kv_n;
            fi.k_conv_floats = ar.cv_n; fi.v_conv_floats = ar.cv_n; fi.r_floats = ar.r_n; fi.rel_clip_floats = ar.rc_clip_n;
            fi.rel_bias_floats = ar.rb_n; fi.sink_floats = ar.sink_n; fi.gate_floats = ar.q_n; fi.out_floats = ar.q_n;
            fi.mr_count = W; fi.st_slot_floats = ST_SLOT_F; fi.k_slot_halves = ks; fi.v_slot_halves = vs;
            p_fused.push_back(awns::FusedPlan<WGT, false>::make(fi));

            fi.pe_out = ar.dPeB.data(); fi.pe_mp = pe_mp; fi.pe_u16_cap = ar.pe_n;
            p_fused_pe.push_back(awns::FusedPlan<WGT, true>::make(fi));

            fi.out = nullptr; fi.out_floats = 0;
            p_fused_pe_only.push_back(awns::FusedPlan<WGT, true>::make(fi));
        }
    }

    auto launch_inc_prep = [&](int s) -> sycl::event {
        if (W >= awp::M_MIN) return awp::launch_wide_prep_tr16_s2(q, p_prep[s]);
        return apo::attn_prep_tiles<8, true>(q, p_prep_apo[s], 2, true);
    };
    auto launch_inc_attn = [&](int s) -> sycl::event {
        if (!is_ring9 && nk_target <= 512) {
            // Exact production engine.hpp:6291 mask short path
            return fz::attn_win_fused_short<512, 1>(q, ar.dQ_work.data(), nullptr, ar.dTab.data(), nullptr, vld,
                                                    ar.dSink.data(), ar.dGate.data(), 0, W, NH, NKVH, HD, EXT, WIN,
                                                    scale, km, ar.dOutA.data(), 0, ar.dMr[s].data(), true, {}, nk_target);
        }
        if (is_ring9 || W >= 16) return awnw::launch_wide_attn_win_norm(q, p_awnw[s]);
        return fz::attn_win_fused<3, 3, 1>(q, ar.dQ_work.data(), nullptr, ar.dTab.data(), nullptr, vld,
                                           ar.dSink.data(), ar.dGate.data(), 0, W, NH, NKVH, HD, EXT, WIN,
                                           scale, km, ar.dOutA.data(), 0, ar.dMr[s].data(), true);
    };

    const char *ring_s = is_ring9 ? "ring9" : "mask ";
    char lab[128];

    // 1) #61B-1 Standalone Attn (for WGT < 1024)
    if constexpr (WGT < 1024) {
        auto run_inc_attn_only = [&]() {
            std::vector<sycl::event> evs; evs.reserve(CALLS);
            for (int c = 0; c < CALLS; ++c) evs.push_back(launch_inc_attn(c % SETS));
            q.wait_and_throw(); check_async();
            return gpu_span_us(evs);
        };
        auto run_b1_attn_only = [&]() {
            std::vector<sycl::event> evs; evs.reserve(CALLS);
            for (int c = 0; c < CALLS; ++c) evs.push_back(awns::launch_short<WGT>(q, p_short[c % SETS]));
            q.wait_and_throw(); check_async();
            return gpu_span_us(evs);
        };
        std::snprintf(lab, sizeof(lab), "[B1-attn] W=%2d nk=%4d %s WGT=%4d vs inc", W, nk_target, ring_s, WGT);
        run_abba_cold(q, fbuf, lab, rounds, run_inc_attn_only, run_b1_attn_only);
    }

    // 2) Prep + Attn: Incumbent vs #61B-1 (for WGT < 1024)
    auto run_inc_pa = [&]() {
        std::vector<sycl::event> evs; evs.reserve(CALLS * 2);
        for (int c = 0; c < CALLS; ++c) {
            evs.push_back(launch_inc_prep(c % SETS));
            evs.push_back(launch_inc_attn(c % SETS));
        }
        q.wait_and_throw(); check_async();
        return gpu_span_us(evs);
    };
    auto run_b1_pa = [&]() {
        std::vector<sycl::event> evs; evs.reserve(CALLS * 2);
        for (int c = 0; c < CALLS; ++c) {
            evs.push_back(launch_inc_prep(c % SETS));
            evs.push_back(awns::launch_short<WGT>(q, p_short[c % SETS]));
        }
        q.wait_and_throw(); check_async();
        return gpu_span_us(evs);
    };
    auto run_b2_fused = [&]() {
        std::vector<sycl::event> evs; evs.reserve(CALLS);
        for (int c = 0; c < CALLS; ++c) evs.push_back(awns::launch_fused<WGT, false>(q, p_fused[c % SETS]));
        q.wait_and_throw(); check_async();
        return gpu_span_us(evs);
    };

    if constexpr (WGT < 1024) {
        std::snprintf(lab, sizeof(lab), "[B1 P+A ] W=%2d nk=%4d %s WGT=%4d vs inc", W, nk_target, ring_s, WGT);
        run_abba_cold(q, fbuf, lab, rounds, run_inc_pa, run_b1_pa);
    }

    // 3) #61B-1 + #61B-2 Fused vs Incumbent (Prep+Attn) AND vs #61B-1 (Prep+Short)
    std::snprintf(lab, sizeof(lab), "[B1+B2  ] W=%2d nk=%4d %s WGT=%4d vs inc", W, nk_target, ring_s, WGT);
    run_abba_cold(q, fbuf, lab, rounds, run_inc_pa, run_b2_fused);

    if constexpr (WGT < 1024) {
        std::snprintf(lab, sizeof(lab), "[B2-incr] W=%2d nk=%4d %s WGT=%4d vs B1 ", W, nk_target, ring_s, WGT);
        run_abba_cold(q, fbuf, lab, rounds, run_b1_pa, run_b2_fused);
    }

    // 4) #61B-1 + #61B-2 + xw_split (B2-PE) vs Incumbent (Prep+Attn+Split) AND vs B2+Split
    auto run_inc_pas = [&]() {
        std::vector<sycl::event> evs; evs.reserve(CALLS * 3);
        for (int c = 0; c < CALLS; ++c) {
            evs.push_back(launch_inc_prep(c % SETS));
            evs.push_back(launch_inc_attn(c % SETS));
            evs.push_back(xdw::split(q, pe_mp, ar.dOutA.data(), NH * HD, W, NH * HD, ar.dPeA.data()));
        }
        q.wait_and_throw(); check_async();
        return gpu_span_us(evs);
    };
    auto run_b2_plus_split = [&]() {
        std::vector<sycl::event> evs; evs.reserve(CALLS * 2);
        for (int c = 0; c < CALLS; ++c) {
            evs.push_back(awns::launch_fused<WGT, false>(q, p_fused[c % SETS]));
            evs.push_back(xdw::split(q, pe_mp, ar.dOutB.data(), NH * HD, W, NH * HD, ar.dPeB.data()));
        }
        q.wait_and_throw(); check_async();
        return gpu_span_us(evs);
    };
    auto run_b2_pe = [&]() {
        std::vector<sycl::event> evs; evs.reserve(CALLS);
        for (int c = 0; c < CALLS; ++c) evs.push_back(awns::launch_fused<WGT, true>(q, p_fused_pe[c % SETS]));
        q.wait_and_throw(); check_async();
        return gpu_span_us(evs);
    };
    auto run_b2_pe_only = [&]() {
        std::vector<sycl::event> evs; evs.reserve(CALLS);
        for (int c = 0; c < CALLS; ++c) evs.push_back(awns::launch_fused<WGT, true>(q, p_fused_pe_only[c % SETS]));
        q.wait_and_throw(); check_async();
        return gpu_span_us(evs);
    };

    std::snprintf(lab, sizeof(lab), "[B2+PE  ] W=%2d nk=%4d %s WGT=%4d vs inc", W, nk_target, ring_s, WGT);
    run_abba_cold(q, fbuf, lab, rounds, run_inc_pas, run_b2_pe);

    std::snprintf(lab, sizeof(lab), "[PE-incr] W=%2d nk=%4d %s WGT=%4d vs B2+s", W, nk_target, ring_s, WGT);
    run_abba_cold(q, fbuf, lab, rounds, run_b2_plus_split, run_b2_pe);

    std::snprintf(lab, sizeof(lab), "[PE-only] W=%2d nk=%4d %s WGT=%4d vs B2+s", W, nk_target, ring_s, WGT);
    run_abba_cold(q, fbuf, lab, rounds, run_b2_plus_split, run_b2_pe_only);
}

void run_cell(sycl::queue &q, DevBuf<uint32_t> &fbuf, Arena &ar, int W, int nk, bool is_ring9, int rounds) {
    const int wgt = awns::select_wgt(nk);
    switch (wgt) {
    case 128:  run_cell_wgt<128>(q, fbuf, ar, W, nk, is_ring9, rounds); break;
    case 256:  run_cell_wgt<256>(q, fbuf, ar, W, nk, is_ring9, rounds); break;
    case 512:  run_cell_wgt<512>(q, fbuf, ar, W, nk, is_ring9, rounds); break;
    case 1024: run_cell_wgt<1024>(q, fbuf, ar, W, nk, is_ring9, rounds); break;
    default: throw std::invalid_argument("bad wgt");
    }
}

} // namespace

int main() {
    try {
        const char *aff = std::getenv("ZE_AFFINITY_MASK");
        if (!aff || std::strcmp(aff, "2") != 0)
            throw std::runtime_error("MUST run with ZE_AFFINITY_MASK=2 (Card 2 only!)");
        const int rounds = std::getenv("BENCH_ROUNDS") ? std::atoi(std::getenv("BENCH_ROUNDS")) : 16;
        std::printf("bench_w61b_wide_attn_short ZE_AFFINITY_MASK=%s rounds=%d CALLS=%d SETS=%d L2_FLUSH=36MiB\n",
                    aff, rounds, CALLS, SETS);

        Device d(0);
        d.q.wait();
        std::printf("Device: %s\n", d.dev.get_info<sycl::info::device::name>().c_str());
        sycl::queue q(d.ctx, d.dev, on_async,
                      sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        DevBuf<uint32_t> fbuf(q, L2_FLUSH_U32);
        q.memset(fbuf.data(), 0x55, L2_FLUSH_BYTES).wait_and_throw();

        Arena ar(q);

        // Full requested matrix: W in {32, 16, 9}, nk in {40, 110, 128, 129, 256, 512, 1024}, ring9 & mask
        for (int W : {32, 16, 9}) {
            for (bool is_ring9 : {true, false}) {
                char hdr[96];
                std::snprintf(hdr, sizeof(hdr), "W=%d %s (40 windowed apps/step, cold-L2 ABBA %d rounds)",
                              W, is_ring9 ? "RING9 (vld=1152)" : "MASK (vld=2048)", rounds);
                print_hdr(hdr);
                for (int nk : {40, 110, 128, 129, 256, 512, 1024}) {
                    run_cell(q, fbuf, ar, W, nk, is_ring9, rounds);
                }
            }
        }

        check_async();
        std::printf("\nBENCH_COMPLETE: ZERO_GPU_FAULTS\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
