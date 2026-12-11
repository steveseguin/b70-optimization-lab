// bench_w60b_wide_attn_dense.cpp: Tier-1 cold-L2 paired ABBA microbenchmark on Card 4
// for Mega-Win #60 Track B Builder #60B:
//   - #60B-1a: attn_win (40 calls/step, W=16 & W=32, ring9 & mask) — awnw2::WideAttnWin2WGK (WG=512) vs awnw::WideAttnWinNormK (WG=1024)
//   - #60B-1b: attn_pv_full (8 calls/step, W=16 & W=32) — fz::attn_flash_dec<3,1,1> vs incumbent <3,1,0>
//   - #60B-2a: w:attn_in_xe (48 calls/step, 24 physical layers x 2 passes, W=16 & W=32) — xdwr2::XWideEJR2 vs xdw::XWideEJ
//   - #60B-2b: w:attn_output (48 calls/step, 24 physical layers x 2 passes, W=16 & W=32) — xdwr2::XWideWoTailR2K vs xwt::XWideWoTailK
//              AND unfused xdwr2::XWideEJR2<...,12> vs xdw::XWideEJ<...,12>

#ifndef INK_WIDE_MULTI
#define INK_WIDE_MULTI 1
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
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
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "../src/fused.hpp"
#include "../src/attn_flash.hpp"
#include "../src/wide_attn_win_2wg.hpp"
#include "../src/wide_attn_win_norm.hpp"
#include "../src/wide_ej_tail.hpp"
#include "../src/xmx_dense_wide.hpp"
#include "../src/xmx_dense_wide_r2.hpp"

using namespace ink;

namespace {

constexpr int E = 2304;
constexpr int AO = 3072;
constexpr int NH = 24;
constexpr int NKVH = 8;
constexpr int HD = 128;
constexpr int EXT = 1024;
constexpr int WIN = 1024;
constexpr int NRL = 16;
constexpr int KD = NKVH * HD;
constexpr int WO_OFF = 2 * KD;
constexpr size_t ST_SLOT_F = static_cast<size_t>(2 * NKVH * HD + 2 * E) * 3u;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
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
    uint16_t bf16(float lo = -1.5f, float hi = 1.5f) noexcept {
        return static_cast<uint16_t>(std::bit_cast<uint32_t>(f32(lo, hi)) >> 16);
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
    check_async();
}

double gpu_span_us(const std::vector<sycl::event> &evs) {
    // Exact GPU hardware execution span (command_end of last - command_start of first) in microseconds
    const uint64_t t0 = evs.front().get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t t1 = evs.back().get_profiling_info<sycl::info::event_profiling::command_end>();
    return static_cast<double>(t1 - t0) * 1e-3;
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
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
    std::printf("%-46s | %8.1f us | %8.1f us | %+8.1f us (%+5.1f%%) | %2d/%-2d\n",
                label, med_a, med_b, med_d, pct, wins, rounds);
    std::fflush(stdout);
}

void print_table_hdr(const char *title) {
    std::printf("\n=== %s ===\n", title);
    std::printf("%-46s | %11s | %11s | %19s | %s\n", "Scenario", "Incumbent", "Candidate", "Saved (+=faster)", "Wins");
    std::printf("-----------------------------------------------+-------------+-------------+---------------------+------\n");
}

void fill_q8e_buf(sycl::queue &q, uint8_t *dst, int rows, int cols, Rng &rng) {
    const size_t nunits = static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 256);
    std::vector<uint8_t> h(nunits * xdw::UNIT_Q8);
    for (size_t u = 0; u < nunits; ++u) {
        uint8_t *p = h.data() + u * xdw::UNIT_Q8;
        for (int i = 0; i < 4096; ++i) p[i] = static_cast<uint8_t>(static_cast<int8_t>((rng.u32() % 255u) - 127));
        sycl::half *sc = reinterpret_cast<sycl::half *>(p + 4096);
        for (int i = 0; i < 128; ++i) sc[i] = rng.f16(0.002f, 0.05f);
    }
    q.memcpy(dst, h.data(), h.size()).wait_and_throw();
}

void fill_q6e_buf(sycl::queue &q, uint8_t *dst, int rows, int cols, Rng &rng) {
    const size_t nunits = static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 256);
    std::vector<uint8_t> h(nunits * xdw::UNIT_Q6);
    for (size_t u = 0; u < nunits; ++u) {
        uint8_t *p = h.data() + u * xdw::UNIT_Q6;
        for (int i = 0; i < 4096; ++i) p[i] = static_cast<uint8_t>(static_cast<int8_t>((rng.u32() % 63u) - 31));
        float *sc = reinterpret_cast<float *>(p + 4096);
        for (int i = 0; i < 256; ++i) sc[i] = rng.f32(-0.04f, 0.04f);
    }
    q.memcpy(dst, h.data(), h.size()).wait_and_throw();
}

void fill_bfe_buf(sycl::queue &q, uint8_t *dst, int rows, int cols, Rng &rng) {
    const int rbs = (rows + 15) / 16;
    const size_t nunits = static_cast<size_t>(rbs) * static_cast<size_t>(cols / 256);
    std::vector<uint16_t> h(nunits * (xdw::UNIT_BF / 2));
    for (uint16_t &v : h) v = rng.bf16(-0.5f, 0.5f);
    q.memcpy(dst, h.data(), h.size() * sizeof(uint16_t)).wait_and_throw();
}

// ---- Bench #60B-1a: attn_win (40 calls/step) ----
void bench_attn_win(sycl::queue &q, DevBuf<uint32_t> &fbuf, int rounds) {
    print_table_hdr("#60B-1a: attn_win (40 calls/step, cold-L2 ABBA)");
    constexpr int CALLS = 40;
    constexpr int SETS = 4; // 4 distinct layer KV sets (~1.07 GB max -> completely cold every call)
    constexpr int MAX_W = 32;
    constexpr int MASK_VLD = 2048;
    constexpr int MASK_KM = 2047;
    constexpr int R9_VLD = swa9::RING;
    constexpr float SCALE = 0.0883883476f;

    const size_t q_n = static_cast<size_t>(MAX_W) * NH * HD;
    const size_t tab_n = static_cast<size_t>(MAX_W) * NH * EXT;
    const size_t sink_n = static_cast<size_t>(MAX_W) * NH;
    const size_t k_slot_h = static_cast<size_t>(MASK_VLD) * NKVH * HD;
    const size_t v_slot_h = static_cast<size_t>(NKVH) * HD * MASK_VLD;

    DevBuf<float> dQ(q, q_n), dTab(q, tab_n), dSink(q, sink_n), dGate(q, q_n);
    DevBuf<float> dOutA(q, q_n), dOutB(q, q_n);
    DevBuf<sycl::half> dK(q, static_cast<size_t>(SETS) * MAX_W * k_slot_h);
    DevBuf<sycl::half> dV(q, static_cast<size_t>(SETS) * MAX_W * v_slot_h);
    std::array<DevBuf<fz::SeqRow>, SETS> dMr;
    for (int s = 0; s < SETS; ++s) dMr[s] = DevBuf<fz::SeqRow>(q, MAX_W);

    Rng rng(0x60B1A100u);
    {
        std::vector<float> hQ(q_n), hTab(tab_n), hSink(sink_n), hGate(q_n);
        for (float &v : hQ) v = rng.f32(-1.0f, 1.0f);
        for (float &v : hTab) v = rng.f32(-0.4f, 0.4f);
        for (float &v : hSink) v = rng.f32(-1.0f, 1.0f);
        for (float &v : hGate) v = rng.f32(-2.0f, 2.0f);
        q.memcpy(dQ.data(), hQ.data(), q_n * sizeof(float));
        q.memcpy(dTab.data(), hTab.data(), tab_n * sizeof(float));
        q.memcpy(dSink.data(), hSink.data(), sink_n * sizeof(float));
        q.memcpy(dGate.data(), hGate.data(), q_n * sizeof(float));
        // Fast pattern fill for KV caches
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

    for (int W : {16, 32}) {
        for (bool is_ring9 : {true, false}) {
            const int vld = is_ring9 ? R9_VLD : MASK_VLD;
            const int km = is_ring9 ? 0 : MASK_KM;
            const size_t ks = is_ring9 ? static_cast<size_t>(R9_VLD) * NKVH * HD : k_slot_h;
            const size_t vs = is_ring9 ? static_cast<size_t>(NKVH) * HD * R9_VLD : v_slot_h;

            std::vector<awnw::Plan> plans_inc;
            std::vector<awnw2::Plan> plans_cand;
            std::array<std::vector<fz::SeqRow>, SETS> mr_host;
            for (int s = 0; s < SETS; ++s) {
                mr_host[s].resize(static_cast<size_t>(W));
                for (int t = 0; t < W; ++t) {
                    const size_t off = (static_cast<size_t>(s) * MAX_W + static_cast<size_t>(t)) * k_slot_h;
                    mr_host[s][t].Kc = dK.data() + off;
                    mr_host[s][t].Vc = dV.data() + off;
                    mr_host[s][t].pos = 1200 + (t * 13 + s * 7) % 415; // realistic full-window pos ~1200..1614 (nk=1024)
                }
                q.memcpy(dMr[s].data(), mr_host[s].data(), static_cast<size_t>(W) * sizeof(fz::SeqRow)).wait_and_throw();

                awnw::Input in1{};
                in1.Q = dQ.data(); in1.tab = dTab.data(); in1.sink = dSink.data(); in1.gate = dGate.data();
                in1.out = dOutA.data(); in1.mr = dMr[s].data(); in1.mr_host = mr_host[s].data();
                in1.vld = vld; in1.ntok = W; in1.nh = NH; in1.nkvh = NKVH; in1.hd = HD;
                in1.ext = EXT; in1.win = WIN; in1.scale = SCALE; in1.km = km;
                in1.is_ring9 = is_ring9; in1.skip = true;
                in1.q_floats = q_n; in1.tab_floats = tab_n; in1.sink_floats = sink_n;
                in1.gate_floats = q_n; in1.out_floats = q_n; in1.mr_count = static_cast<size_t>(W);
                in1.k_slot_halves = ks; in1.v_slot_halves = vs;
                plans_inc.push_back(awnw::Plan::make(in1));

                awnw2::Input in2{};
                in2.Q = dQ.data(); in2.tab = dTab.data(); in2.sink = dSink.data(); in2.gate = dGate.data();
                in2.out = dOutB.data(); in2.mr = dMr[s].data(); in2.mr_host = mr_host[s].data();
                in2.vld = vld; in2.ntok = W; in2.nh = NH; in2.nkvh = NKVH; in2.hd = HD;
                in2.ext = EXT; in2.win = WIN; in2.scale = SCALE; in2.km = km;
                in2.is_ring9 = is_ring9; in2.skip = true;
                in2.q_floats = q_n; in2.tab_floats = tab_n; in2.sink_floats = sink_n;
                in2.gate_floats = q_n; in2.out_floats = q_n; in2.mr_count = static_cast<size_t>(W);
                in2.k_slot_halves = ks; in2.v_slot_halves = vs;
                plans_cand.push_back(awnw2::Plan::make(in2));
            }

            auto run_inc = [&]() {
                std::vector<sycl::event> evs;
                evs.reserve(CALLS);
                for (int c = 0; c < CALLS; ++c) evs.push_back(awnw::launch_wide_attn_win_norm(q, plans_inc[c % SETS]));
                q.wait_and_throw();
                check_async();
                return gpu_span_us(evs);
            };
            auto run_cand = [&]() {
                std::vector<sycl::event> evs;
                evs.reserve(CALLS);
                for (int c = 0; c < CALLS; ++c) evs.push_back(awnw2::launch_wide_attn_win_2wg(q, plans_cand[c % SETS]));
                q.wait_and_throw();
                check_async();
                return gpu_span_us(evs);
            };

            char lab[96];
            std::snprintf(lab, sizeof(lab), "attn_win 40x W=%2d %-5s (WG512 vs WG1024)", W, is_ring9 ? "ring9" : "mask");
            run_abba_cold(q, fbuf, lab, rounds, run_inc, run_cand);

            // Spot-check bit-exactness on final output buffer
            const size_t used = static_cast<size_t>(W) * NH * HD;
            std::vector<float> hA(used), hB(used);
            q.memcpy(hA.data(), dOutA.data(), used * sizeof(float));
            q.memcpy(hB.data(), dOutB.data(), used * sizeof(float));
            q.wait_and_throw();
            for (size_t i = 0; i < used; ++i)
                if (std::bit_cast<uint32_t>(hA[i]) != std::bit_cast<uint32_t>(hB[i]))
                    throw std::runtime_error(std::string("bit mismatch in ") + lab);
        }
    }
}

// ---- Bench #60B-1b: attn_pv_full (8 calls/step) ----
void bench_attn_pv_full(sycl::queue &q, DevBuf<uint32_t> &fbuf, int rounds) {
    print_table_hdr("#60B-1b: attn_pv_full (8 calls/step, cold-L2 ABBA)");
    constexpr int CALLS = 8;
    constexpr int SETS = 4;
    constexpr int MAX_W = 32;
    constexpr int VLD = 2048;
    constexpr int KM = 2047;
    constexpr int MAX_POS = 1614;
    constexpr int NBLK = MAX_POS / fz::PVB + 1; // 13
    constexpr float SCALE = 0.0883883476f;

    const size_t q_n = static_cast<size_t>(MAX_W) * NH * HD;
    const size_t tab_n = static_cast<size_t>(MAX_W) * NH * EXT;
    const size_t rc_n = static_cast<size_t>(MAX_W) * NH * NRL;
    const size_t rb_n = static_cast<size_t>(EXT) * NRL;
    const size_t sink_n = static_cast<size_t>(MAX_W) * NH;
    const size_t part_n = static_cast<size_t>(MAX_W) * NH * NBLK * HD;
    const size_t pml_n = static_cast<size_t>(MAX_W) * NH * NBLK * 2u;
    const size_t k_slot_h = static_cast<size_t>(VLD) * NKVH * HD;
    const size_t v_slot_h = static_cast<size_t>(NKVH) * HD * VLD;

    DevBuf<float> dQ(q, q_n), dTab(q, tab_n), dRc(q, rc_n), dRb(q, rb_n);
    DevBuf<float> dSink(q, sink_n), dGate(q, q_n);
    DevBuf<float> dPart0(q, part_n), dPart1(q, part_n);
    DevBuf<float> dPml0(q, pml_n), dPml1(q, pml_n);
    DevBuf<float> dOut0(q, q_n), dOut1(q, q_n);
    DevBuf<sycl::half> dK(q, static_cast<size_t>(SETS) * MAX_W * k_slot_h);
    DevBuf<sycl::half> dV(q, static_cast<size_t>(SETS) * MAX_W * v_slot_h);
    std::array<DevBuf<fz::SeqRow>, SETS> dMr;
    for (int s = 0; s < SETS; ++s) dMr[s] = DevBuf<fz::SeqRow>(q, MAX_W);

    Rng rng(0x60B1B200u);
    auto init_f = [&](DevBuf<float> &b, float lo, float hi) {
        std::vector<float> h(b.size());
        for (float &v : h) v = rng.f32(lo, hi);
        q.memcpy(b.data(), h.data(), h.size() * sizeof(float));
    };
    init_f(dQ, -1.0f, 1.0f);
    init_f(dTab, -0.4f, 0.4f);
    init_f(dRc, -0.5f, 0.5f);
    init_f(dRb, -0.5f, 0.5f);
    init_f(dSink, -1.0f, 1.0f);
    init_f(dGate, -2.0f, 2.0f);
    {
        std::vector<sycl::half> hSlice(k_slot_h);
        for (size_t i = 0; i < k_slot_h; ++i) hSlice[i] = rng.f16(-1.0f, 1.0f);
        for (int s = 0; s < SETS; ++s)
            for (int t = 0; t < MAX_W; ++t) {
                const size_t off = (static_cast<size_t>(s) * MAX_W + static_cast<size_t>(t)) * k_slot_h;
                q.memcpy(dK.data() + off, hSlice.data(), k_slot_h * sizeof(sycl::half));
                q.memcpy(dV.data() + off, hSlice.data(), v_slot_h * sizeof(sycl::half));
            }
        q.wait_and_throw();
    }

    for (int W : {16, 32}) {
        for (int s = 0; s < SETS; ++s) {
            std::vector<fz::SeqRow> mrh(static_cast<size_t>(W));
            for (int t = 0; t < W; ++t) {
                const size_t off = (static_cast<size_t>(s) * MAX_W + static_cast<size_t>(t)) * k_slot_h;
                mrh[t].Kc = dK.data() + off;
                mrh[t].Vc = dV.data() + off;
                mrh[t].pos = 1200 + (t * 13 + s * 11) % 415; // pos in [1200, 1614] -> nblk = 13
            }
            q.memcpy(dMr[s].data(), mrh.data(), static_cast<size_t>(W) * sizeof(fz::SeqRow)).wait_and_throw();
        }

        auto run_dec0 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(CALLS);
            for (int c = 0; c < CALLS; ++c) {
                evs.push_back(fz::attn_flash_dec<3, 1, 0>(q, dQ.data(), nullptr, dTab.data(), dRc.data(), dRb.data(), NRL,
                                                          nullptr, VLD, 0, W, NH, NKVH, HD, EXT, SCALE,
                                                          dPart0.data(), dPml0.data(), NBLK, KM, 0, dMr[c % SETS].data()));
            }
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        auto run_dec1 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(CALLS);
            for (int c = 0; c < CALLS; ++c) {
                evs.push_back(fz::attn_flash_dec<3, 1, 1>(q, dQ.data(), nullptr, dTab.data(), dRc.data(), dRb.data(), NRL,
                                                          nullptr, VLD, 0, W, NH, NKVH, HD, EXT, SCALE,
                                                          dPart1.data(), dPml1.data(), NBLK, KM, 0, dMr[c % SETS].data()));
            }
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };

        char lab[96];
        std::snprintf(lab, sizeof(lab), "attn_pv_full 8x W=%2d (VAR1 vs VAR0, dec only)", W);
        run_abba_cold(q, fbuf, lab, rounds, run_dec0, run_dec1);

        // Verify post-sum exactness
        fz::attn_flash_sum(q, dPart0.data(), dPml0.data(), NBLK, 0, W, NH, HD,
                           dSink.data(), dGate.data(), dOut0.data(), 0, nullptr, 0, 0, dMr[0].data()).wait_and_throw();
        fz::attn_flash_sum(q, dPart1.data(), dPml1.data(), NBLK, 0, W, NH, HD,
                           dSink.data(), dGate.data(), dOut1.data(), 0, nullptr, 0, 0, dMr[0].data()).wait_and_throw();
        const size_t used = static_cast<size_t>(W) * NH * HD;
        std::vector<float> h0(used), h1(used);
        q.memcpy(h0.data(), dOut0.data(), used * sizeof(float));
        q.memcpy(h1.data(), dOut1.data(), used * sizeof(float));
        q.wait_and_throw();
        for (size_t i = 0; i < used; ++i)
            if (std::bit_cast<uint32_t>(h0[i]) != std::bit_cast<uint32_t>(h1[i]))
                throw std::runtime_error(std::string("bit mismatch in ") + lab);
    }
}

// ---- Bench #60B-2a: w:attn_in_xe (48 calls/step = 24 distinct physical layers x 2 passes) ----
void bench_attn_in_r2(sycl::queue &q, DevBuf<uint32_t> &fbuf, int rounds) {
    print_table_hdr("#60B-2a: w:attn_in_xe (48 calls/step, cold-L2 ABBA)");
    constexpr int NPHYS = 24;
    constexpr int NAPP = 48;
    constexpr int MAX_W = 32;
    // Exact production matrix shapes for attn_in_xe (cols = 2304, NG = 9)
    const int rows[8] = {3072, 1024, 1024, 32, 32, 384, 24, 3072};
    const int in_idx[8] = {0, 1, 2, 1, 2, 0, 0, 0};
    // Match realistic Q8E/Q6E/BFE mix across layers
    auto mat_kind = [](int p, int k) {
        if (k == 3 || k == 4 || k == 6) return xd::EK_BF;
        if ((p % 6 == 2 && k == 2) || (p % 8 == 5 && k == 7)) return xd::EK_Q6;
        return xd::EK_Q8;
    };
    // 8 full-attention apps out of 48 (4 physical layers x 2 passes)
    auto is_swa_app = [](int il) { return (il % 6) != 5; };

    Rng rng(0x60B2A300u);
    // Compute total weight bytes for 24 physical layers (~510 MB)
    std::array<std::array<size_t, 8>, NPHYS> w_off{};
    size_t total_w_bytes = 0;
    for (int p = 0; p < NPHYS; ++p) {
        for (int k = 0; k < 8; ++k) {
            w_off[p][k] = total_w_bytes;
            const int kd = mat_kind(p, k);
            const size_t nunits = static_cast<size_t>((rows[k] + 15) / 16) * static_cast<size_t>(E / 256);
            total_w_bytes += nunits * xdw::unit_bytes(kd);
        }
    }
    DevBuf<uint8_t> dW(q, total_w_bytes);
    // Initialize one representative layer of each kind and memcpy across layers for fast setup
    {
        std::array<DevBuf<uint8_t>, 3> tmpl;
        const size_t max_u = static_cast<size_t>(3072 / 16) * static_cast<size_t>(E / 256);
        tmpl[0] = DevBuf<uint8_t>(q, max_u * xdw::UNIT_Q8);
        tmpl[1] = DevBuf<uint8_t>(q, static_cast<size_t>(32 / 16) * (E / 256) * xdw::UNIT_BF);
        tmpl[2] = DevBuf<uint8_t>(q, max_u * xdw::UNIT_Q6);
        fill_q8e_buf(q, tmpl[0].data(), 3072, E, rng);
        fill_bfe_buf(q, tmpl[1].data(), 32, E, rng);
        fill_q6e_buf(q, tmpl[2].data(), 3072, E, rng);
        for (int p = 0; p < NPHYS; ++p) {
            for (int k = 0; k < 8; ++k) {
                const int kd = mat_kind(p, k);
                const size_t nb = static_cast<size_t>((rows[k] + 15) / 16) * static_cast<size_t>(E / 256) * xdw::unit_bytes(kd);
                q.memcpy(dW.data() + w_off[p][k], tmpl[kd].data(), nb);
            }
        }
        q.wait_and_throw();
    }

    std::array<DevBuf<float>, 3> dIn;
    std::array<DevBuf<uint16_t>, 3> dPe16, dPe32;
    for (int i = 0; i < 3; ++i) {
        dIn[i] = DevBuf<float>(q, static_cast<size_t>(MAX_W) * E);
        dPe16[i] = DevBuf<uint16_t>(q, 3u * xdw::pe_part(16, E));
        dPe32[i] = DevBuf<uint16_t>(q, 3u * xdw::pe_part(32, E));
        std::vector<float> hx(static_cast<size_t>(MAX_W) * E);
        for (float &v : hx) v = rng.f32(-1.5f, 1.5f);
        q.memcpy(dIn[i].data(), hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    }
    std::array<DevBuf<float>, 8> dYA, dYB;
    for (int k = 0; k < 8; ++k) {
        dYA[k] = DevBuf<float>(q, static_cast<size_t>(MAX_W) * rows[k]);
        dYB[k] = DevBuf<float>(q, static_cast<size_t>(MAX_W) * rows[k]);
    }

    auto build_step_jobs = [&](int mp, std::array<DevBuf<uint16_t>, 3> &pe, std::array<DevBuf<float>, 8> &Y) {
        std::vector<xd::EJobs> jobs(NAPP);
        for (int il = 0; il < NAPP; ++il) {
            const int p = il % NPHYS;
            const bool swa = is_swa_app(il);
            const bool share = swa && (il < NPHYS);
            xd::EJobs &jb = jobs[il];
            for (int k = 0; k < 8; ++k) {
                if (swa && (k == 3 || k == 4)) continue;
                const int sl = share ? 0 : in_idx[k];
                xd::ejob_add(jb, dW.data() + w_off[p][k], rows[k], pe[sl].data(), Y[k].data(), rows[k], mat_kind(p, k));
            }
        }
        (void)mp;
        return jobs;
    };

    // W = 16: XWideEJR2<2,1,9> vs XWideEJ<2,1,9>
    {
        constexpr int W = 16;
        for (int i = 0; i < 3; ++i) xdw::split(q, 16, dIn[i].data(), E, W, E, dPe16[i].data()).wait_and_throw();
        const auto jobsA = build_step_jobs(16, dPe16, dYA);
        const auto jobsB = build_step_jobs(16, dPe16, dYB);
        auto run_inc = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdw::wide_ej<2, 1, 9>(q, jobsA[il], E, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        auto run_r2 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdwr2::wide_ej_r2<2, 1, 9>(q, jobsB[il], E, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        run_abba_cold(q, fbuf, "w:attn_in_xe 48x W=16 R2<2,1,9> vs EJ<2,1,9>", rounds, run_inc, run_r2);
    }

    // W = 32: XWideEJR2<2,2,9> vs XWideEJ<2,2,9>
    {
        constexpr int W = 32;
        for (int i = 0; i < 3; ++i) xdw::split(q, 32, dIn[i].data(), E, W, E, dPe32[i].data()).wait_and_throw();
        const auto jobsA = build_step_jobs(32, dPe32, dYA);
        const auto jobsB = build_step_jobs(32, dPe32, dYB);
        auto run_inc = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdw::wide_ej<2, 2, 9>(q, jobsA[il], E, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        auto run_r2_22 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdwr2::wide_ej_r2<2, 2, 9>(q, jobsB[il], E, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        run_abba_cold(q, fbuf, "w:attn_in_xe 48x W=32 R2<2,2,9> vs EJ<2,2,9>", rounds, run_inc, run_r2_22);

        // Verify bit-exactness on last layer's Q output
        std::vector<float> hA(static_cast<size_t>(W) * 3072), hB(static_cast<size_t>(W) * 3072);
        q.memcpy(hA.data(), dYA[0].data(), hA.size() * sizeof(float));
        q.memcpy(hB.data(), dYB[0].data(), hB.size() * sizeof(float));
        q.wait_and_throw();
        for (size_t i = 0; i < hA.size(); ++i)
            if (std::bit_cast<uint32_t>(hA[i]) != std::bit_cast<uint32_t>(hB[i]))
                throw std::runtime_error("bit mismatch in bench_attn_in_r2");
    }
}

// ---- Bench #60B-2b: w:attn_output (48 calls/step = 24 distinct physical layers x 2 passes) ----
void bench_attn_output_r2(sycl::queue &q, DevBuf<uint32_t> &fbuf, int rounds) {
    print_table_hdr("#60B-2b: w:attn_output (48 calls/step, cold-L2 ABBA)");
    constexpr int NPHYS = 24;
    constexpr int NAPP = 48;
    constexpr int MAX_W = 32;
    const float SCALE = fz::conv_scale(false);
    const size_t w_layer_b = static_cast<size_t>(E / 16) * static_cast<size_t>(AO / 256) * xdw::UNIT_Q8; // 7.52 MB

    Rng rng(0x60B2B400u);
    DevBuf<uint8_t> dW(q, static_cast<size_t>(NPHYS) * w_layer_b);
    {
        DevBuf<uint8_t> tmpl(q, w_layer_b);
        fill_q8e_buf(q, tmpl.data(), E, AO, rng);
        for (int p = 0; p < NPHYS; ++p)
            q.memcpy(dW.data() + static_cast<size_t>(p) * w_layer_b, tmpl.data(), w_layer_b);
        q.wait_and_throw();
    }

    DevBuf<float> dAtt(q, static_cast<size_t>(MAX_W) * AO);
    DevBuf<uint16_t> dPe16(q, 3u * xdw::pe_part(16, AO));
    DevBuf<uint16_t> dPe32(q, 3u * xdw::pe_part(32, AO));
    DevBuf<float> dCw(q, static_cast<size_t>(NPHYS) * E * 4u);
    DevBuf<float> dInpSA(q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dOutA(q, static_cast<size_t>(MAX_W) * E), dOutB(q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dFfnA(q, static_cast<size_t>(MAX_W) * E), dFfnB(q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dStIn(q, static_cast<size_t>(MAX_W) * ST_SLOT_F);
    DevBuf<float> dStOutA(q, static_cast<size_t>(MAX_W) * ST_SLOT_F), dStOutB(q, static_cast<size_t>(MAX_W) * ST_SLOT_F);
    DevBuf<fz::SeqRow> dMrA(q, MAX_W), dMrB(q, MAX_W);

    {
        std::vector<float> hAtt(static_cast<size_t>(MAX_W) * AO);
        for (float &v : hAtt) v = rng.f32(-1.5f, 1.5f);
        q.memcpy(dAtt.data(), hAtt.data(), hAtt.size() * sizeof(float));
        std::vector<float> hCw(static_cast<size_t>(E) * 4u);
        for (float &v : hCw) v = rng.f32(-0.5f, 0.5f);
        for (int p = 0; p < NPHYS; ++p)
            q.memcpy(dCw.data() + static_cast<size_t>(p) * E * 4u, hCw.data(), hCw.size() * sizeof(float));
        std::vector<float> hSa(static_cast<size_t>(MAX_W) * E);
        for (float &v : hSa) v = rng.f32(-1.0f, 1.0f);
        q.memcpy(dInpSA.data(), hSa.data(), hSa.size() * sizeof(float));
        std::vector<float> hSt(static_cast<size_t>(MAX_W) * ST_SLOT_F);
        for (float &v : hSt) v = rng.f32(-1.0f, 1.0f);
        q.memcpy(dStIn.data(), hSt.data(), hSt.size() * sizeof(float));
        std::vector<fz::SeqRow> mrA(MAX_W), mrB(MAX_W);
        for (int t = 0; t < MAX_W; ++t) {
            mrA[t].st_in = dStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
            mrA[t].st_out = dStOutA.data() + static_cast<size_t>(t) * ST_SLOT_F;
            mrB[t].st_in = dStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
            mrB[t].st_out = dStOutB.data() + static_cast<size_t>(t) * ST_SLOT_F;
        }
        q.memcpy(dMrA.data(), mrA.data(), MAX_W * sizeof(fz::SeqRow));
        q.memcpy(dMrB.data(), mrB.data(), MAX_W * sizeof(fz::SeqRow));
        q.wait_and_throw();
    }

    // 1. Fused w:attn_output + attn_tail (production FMA path)
#ifndef INK_NO_FMA
    {
        constexpr int W = 16;
        xdw::split(q, 16, dAtt.data(), AO, W, AO, dPe16.data()).wait_and_throw();
        auto run_inc = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) {
                const int p = il % NPHYS;
                evs.push_back(q.parallel_for(sycl::nd_range<1>(sycl::range<1>(144u * 12u), sycl::range<1>(12u)),
                                             xwt::XWideWoTailK<2, 1>{dW.data() + static_cast<size_t>(p) * w_layer_b, dPe16.data(),
                                                                     dCw.data() + static_cast<size_t>(p) * E * 4u, dMrA.data(),
                                                                     dOutA.data(), dInpSA.data(), dFfnA.data(), WO_OFF, W, SCALE}));
            }
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        auto run_r2 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) {
                const int p = il % NPHYS;
                evs.push_back(xdwr2::launch_wo_tail_r2<2, 1>(q, dW.data() + static_cast<size_t>(p) * w_layer_b, dPe16.data(),
                                                             dCw.data() + static_cast<size_t>(p) * E * 4u, dMrB.data(),
                                                             dOutB.data(), dInpSA.data(), dFfnB.data(), WO_OFF, W, SCALE));
            }
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        run_abba_cold(q, fbuf, "w:attn_output(tail) 48x W=16 R2<2,1> vs <2,1>", rounds, run_inc, run_r2);
    }
    {
        constexpr int W = 32;
        xdw::split(q, 32, dAtt.data(), AO, W, AO, dPe32.data()).wait_and_throw();
        auto run_inc = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) {
                const int p = il % NPHYS;
                evs.push_back(q.parallel_for(sycl::nd_range<1>(sycl::range<1>(144u * 24u), sycl::range<1>(24u)),
                                             xwt::XWideWoTailK<2, 2>{dW.data() + static_cast<size_t>(p) * w_layer_b, dPe32.data(),
                                                                     dCw.data() + static_cast<size_t>(p) * E * 4u, dMrA.data(),
                                                                     dOutA.data(), dInpSA.data(), dFfnA.data(), WO_OFF, W, SCALE}));
            }
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        auto run_r2_22 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) {
                const int p = il % NPHYS;
                evs.push_back(xdwr2::launch_wo_tail_r2<2, 2>(q, dW.data() + static_cast<size_t>(p) * w_layer_b, dPe32.data(),
                                                             dCw.data() + static_cast<size_t>(p) * E * 4u, dMrB.data(),
                                                             dOutB.data(), dInpSA.data(), dFfnB.data(), WO_OFF, W, SCALE));
            }
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        run_abba_cold(q, fbuf, "w:attn_output(tail) 48x W=32 R2<2,2> vs <2,2>", rounds, run_inc, run_r2_22);
    }
#endif

    // 2. Unfused w:attn_output (XWideEJR2<..., 12> vs XWideEJ<..., 12>)
    {
        constexpr int W = 16;
        xdw::split(q, 16, dAtt.data(), AO, W, AO, dPe16.data()).wait_and_throw();
        std::vector<xd::EJobs> jA(NAPP), jB(NAPP);
        for (int il = 0; il < NAPP; ++il) {
            const int p = il % NPHYS;
            xd::ejob_add(jA[il], dW.data() + static_cast<size_t>(p) * w_layer_b, E, dPe16.data(), dOutA.data(), E, xd::EK_Q8);
            xd::ejob_add(jB[il], dW.data() + static_cast<size_t>(p) * w_layer_b, E, dPe16.data(), dOutB.data(), E, xd::EK_Q8);
        }
        auto run_inc = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdw::wide_ej<2, 1, 12>(q, jA[il], AO, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        auto run_r2 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdwr2::wide_ej_r2<2, 1, 12>(q, jB[il], AO, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        run_abba_cold(q, fbuf, "w:attn_output(EJ) 48x W=16 R2<2,1,12> vs <2,1>", rounds, run_inc, run_r2);
    }
    {
        constexpr int W = 32;
        xdw::split(q, 32, dAtt.data(), AO, W, AO, dPe32.data()).wait_and_throw();
        std::vector<xd::EJobs> jA(NAPP), jB(NAPP);
        for (int il = 0; il < NAPP; ++il) {
            const int p = il % NPHYS;
            xd::ejob_add(jA[il], dW.data() + static_cast<size_t>(p) * w_layer_b, E, dPe32.data(), dOutA.data(), E, xd::EK_Q8);
            xd::ejob_add(jB[il], dW.data() + static_cast<size_t>(p) * w_layer_b, E, dPe32.data(), dOutB.data(), E, xd::EK_Q8);
        }
        auto run_inc = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdw::wide_ej<2, 2, 12>(q, jA[il], AO, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        auto run_r2_22 = [&]() {
            std::vector<sycl::event> evs;
            evs.reserve(NAPP);
            for (int il = 0; il < NAPP; ++il) evs.push_back(xdwr2::wide_ej_r2<2, 2, 12>(q, jB[il], AO, W));
            q.wait_and_throw();
            check_async();
            return gpu_span_us(evs);
        };
        run_abba_cold(q, fbuf, "w:attn_output(EJ) 48x W=32 R2<2,2,12> vs <2,2>", rounds, run_inc, run_r2_22);
    }
}

} // namespace

int main(int argc, char **argv) {
    const int card = (argc >= 2) ? std::atoi(argv[1]) : (std::getenv("INK_CARD") ? std::atoi(std::getenv("INK_CARD")) : 4);
    const int rounds = std::getenv("BENCH_ROUNDS") ? std::atoi(std::getenv("BENCH_ROUNDS")) : 12;
    std::printf("bench_w60b_wide_attn_dense card=%d rounds=%d (cold-L2 36 MiB flush ABBA, GPU hw timestamps)\n", card, rounds);
    try {
        Device d(card);
        d.q.wait();
        sycl::queue q(d.ctx, d.dev, on_async,
                      sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        DevBuf<uint32_t> fbuf(q, L2_FLUSH_U32);
        q.memset(fbuf.data(), 0x55, L2_FLUSH_BYTES).wait_and_throw();

        bench_attn_win(q, fbuf, rounds);
        bench_attn_pv_full(q, fbuf, rounds);
        bench_attn_in_r2(q, fbuf, rounds);
        bench_attn_output_r2(q, fbuf, rounds);

        check_async();
        std::printf("\nBENCH_COMPLETE: ZERO_GPU_FAULTS\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
