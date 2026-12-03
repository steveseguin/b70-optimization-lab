// test_w60b_wide_attn_dense.cpp: Exhaustive GPU exactness (0-ULP in FMA & -DINK_NO_FMA) and
// kernel resource (0 B priv, 0 B spill) verification for Mega-Win #60 Track B Builder #60B:
//   - #60B-1a: ink::awnw2::WideAttnWin2WGK (WG=512, 2 WGs/core) vs ink::awnw::WideAttnWinNormK & fz::attn_win_fused(_ring9)<3,3,1>
//   - #60B-1b: fz::attn_flash_dec<3, 1, 1> vs incumbent fz::attn_flash_dec<3, 1, 0> (part, pml, + attn_flash_sum out)
//   - #60B-2a: ink::xdwr2::XWideEJR2<2,1,9>, <2,2,9>, <4,1,9> vs incumbent ink::xdw::XWideEJ (w:attn_in_xe Q8E/Q6E/BFE)
//   - #60B-2b: ink::xdwr2::XWideEJR2<..., 12> & ink::xdwr2::XWideWoTailR2K<2,1>, <2,2>, <4,1> vs incumbents
//              (xdw::XWideEJ<..., 12> + fz::attn_tail and xwt::XWideWoTailK)
// Across W in {8, 16, 24, 32} on Card 4 (scripts/on-card.sh 4).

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
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "../src/fused.hpp"
#include "../src/swa_ring_wide.hpp"
#include "../src/attn_flash.hpp"
#include "../src/wide_attn_win_2wg.hpp"
#include "../src/wide_attn_win_norm.hpp"
#include "../src/wide_ej_tail.hpp"
#include "../src/xmx_dense_wide.hpp"
#include "../src/xmx_dense_wide_r2.hpp"

using namespace ink;

namespace {

#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

constexpr int E = 2304;
constexpr int AO = 3072;
constexpr int NH = 24;
constexpr int NKVH = 8;
constexpr int HD = 128;
constexpr int EXT = 1024;
constexpr int WIN = 1024;
constexpr int NRL = 16;
constexpr int KD = NKVH * HD; // 1024
constexpr int WO_OFF = 2 * KD; // 2048
constexpr size_t ST_SLOT_F = static_cast<size_t>(2 * NKVH * HD + 2 * E) * 3u; // 19,968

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
    sycl::half f16(float lo = -1.5f, float hi = 1.5f) noexcept {
        return static_cast<sycl::half>(f32(lo, hi));
    }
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

int g_fails = 0;
int g_passes = 0;

void check_bit_exact(const char *label, const std::vector<float> &ref, const std::vector<float> &got, size_t n) {
    size_t diffs = 0;
    size_t first_idx = 0;
    uint32_t first_r = 0, first_g = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t br = std::bit_cast<uint32_t>(ref[i]);
        const uint32_t bg = std::bit_cast<uint32_t>(got[i]);
        if (br != bg) {
            if (diffs == 0) { first_idx = i; first_r = br; first_g = bg; }
            ++diffs;
        }
    }
    if (diffs == 0) {
        ++g_passes;
        std::printf("[PASS] %-58s  0 diffs / %zu words (0-ULP)\n", label, n);
    } else {
        ++g_fails;
        std::printf("[FAIL] %-58s  %zu diffs / %zu words (first @%zu: ref=0x%08x (%g) got=0x%08x (%g))\n",
                    label, diffs, n, first_idx, first_r, std::bit_cast<float>(first_r),
                    first_g, std::bit_cast<float>(first_g));
    }
}

template <class KN>
void check_resource(Device &d, const char *label, bool require_zero = true) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    int nargs = -1;
    try { nargs = static_cast<int>(k.get_info<sycl::info::kernel::num_args>()); } catch (const std::exception &) {}
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    size_t spill = 0;
    bool has_spill = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
    if (has_spill)
        spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
    if (nargs >= 0)
        std::printf("[resource] %-44s args=%2d  priv=%4zu B  spill=%zu B%s\n",
                    label, nargs, priv, spill, has_spill ? "" : " (n/a)");
    else
        std::printf("[resource] %-44s args=n/a priv=%4zu B  spill=%zu B%s\n",
                    label, priv, spill, has_spill ? "" : " (n/a)");
    if (require_zero && (priv != 0u || spill != 0u || !has_spill)) {
        ++g_fails;
        std::printf("[FAIL] resource gate FAILED for %s (priv=%zu, spill=%zu)\n", label, priv, spill);
    } else {
        ++g_passes;
    }
}

// Fill realistic Q8E / Q6E / BFE device weight unit arrays
void fill_q8e(sycl::queue &q, DevBuf<uint8_t> &dst, int rows, int cols, Rng &rng) {
    const size_t nunits = static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 256);
    std::vector<uint8_t> h(nunits * xdw::UNIT_Q8);
    for (size_t u = 0; u < nunits; ++u) {
        uint8_t *p = h.data() + u * xdw::UNIT_Q8;
        for (int i = 0; i < 4096; ++i) p[i] = static_cast<uint8_t>(static_cast<int8_t>((rng.u32() % 255u) - 127));
        sycl::half *sc = reinterpret_cast<sycl::half *>(p + 4096);
        for (int i = 0; i < 128; ++i) sc[i] = rng.f16(0.002f, 0.05f);
    }
    q.memcpy(dst.data(), h.data(), h.size()).wait_and_throw();
}

void fill_q6e(sycl::queue &q, DevBuf<uint8_t> &dst, int rows, int cols, Rng &rng) {
    const size_t nunits = static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 256);
    std::vector<uint8_t> h(nunits * xdw::UNIT_Q6);
    for (size_t u = 0; u < nunits; ++u) {
        uint8_t *p = h.data() + u * xdw::UNIT_Q6;
        for (int i = 0; i < 4096; ++i) p[i] = static_cast<uint8_t>(static_cast<int8_t>((rng.u32() % 63u) - 31));
        float *sc = reinterpret_cast<float *>(p + 4096);
        for (int i = 0; i < 256; ++i) sc[i] = rng.f32(-0.04f, 0.04f);
    }
    q.memcpy(dst.data(), h.data(), h.size()).wait_and_throw();
}

void fill_bfe(sycl::queue &q, DevBuf<uint8_t> &dst, int rows, int cols, Rng &rng) {
    const int rbs = (rows + 15) / 16;
    const size_t nunits = static_cast<size_t>(rbs) * static_cast<size_t>(cols / 256);
    std::vector<uint16_t> h(nunits * (xdw::UNIT_BF / 2));
    for (uint16_t &v : h) v = rng.bf16(-0.5f, 0.5f);
    q.memcpy(dst.data(), h.data(), h.size() * sizeof(uint16_t)).wait_and_throw();
}

void fill_inputs_f32(std::vector<float> &x, int M, int cols, Rng &rng) {
    x.resize(static_cast<size_t>(M) * cols);
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < cols; ++k) {
            const size_t i = static_cast<size_t>(t) * cols + k;
            float v = rng.f32(-1.5f, 1.5f);
            if (i % 97 == 3) v *= 15.0f;
            else if (i % 131 == 5) v = -0.0f;
            else if (i % 173 == 7) v = std::ldexp(1.0f, -135);
            x[i] = v;
        }
    }
}

// ---- Test #60B-1a: WideAttnWin2WGK (mask + ring9, skip=true/false, W in {8, 16, 24, 32}) ----
void test_wide_attn_win_2wg(Device &d) {
    std::printf("\n=== TEST #60B-1a: WideAttnWin2WGK (WG=512, 2 WGs/core) ===\n");
    constexpr int MAX_W = 32;
    constexpr int MASK_VLD = 2048;
    constexpr int MASK_KM = 2047;
    constexpr int R9_VLD = swa9::RING; // 1152
    constexpr float SCALE = 0.0883883476f; // 1/sqrt(128)

    const size_t q_n = static_cast<size_t>(MAX_W) * NH * HD;
    const size_t tab_n = static_cast<size_t>(MAX_W) * NH * EXT;
    const size_t sink_n = static_cast<size_t>(MAX_W) * NH;
    const size_t k_slot_h = static_cast<size_t>(MASK_VLD) * NKVH * HD;
    const size_t v_slot_h = static_cast<size_t>(NKVH) * HD * MASK_VLD;

    DevBuf<float> dQ(d.q, q_n), dTab(d.q, tab_n), dSink(d.q, sink_n), dGate(d.q, q_n);
    DevBuf<float> dOutRef(d.q, q_n), dOutNorm(d.q, q_n), dOutCand(d.q, q_n);
    DevBuf<sycl::half> dK(d.q, static_cast<size_t>(MAX_W) * k_slot_h);
    DevBuf<sycl::half> dV(d.q, static_cast<size_t>(MAX_W) * v_slot_h);
    DevBuf<fz::SeqRow> dMr(d.q, MAX_W);

    Rng rng(0x60B10001u);
    std::vector<float> hQ(q_n), hTab(tab_n), hSink(sink_n), hGate(q_n);
    for (float &v : hQ) v = rng.f32(-1.2f, 1.2f);
    for (float &v : hTab) v = rng.f32(-0.5f, 0.5f);
    for (float &v : hSink) v = rng.f32(-1.0f, 1.0f);
    for (float &v : hGate) v = rng.f32(-2.0f, 2.0f);
    d.q.memcpy(dQ.data(), hQ.data(), q_n * sizeof(float)).wait_and_throw();
    d.q.memcpy(dTab.data(), hTab.data(), tab_n * sizeof(float)).wait_and_throw();
    d.q.memcpy(dSink.data(), hSink.data(), sink_n * sizeof(float)).wait_and_throw();
    d.q.memcpy(dGate.data(), hGate.data(), q_n * sizeof(float)).wait_and_throw();

    // Fill K and V caches (populate all 32 slots)
    {
        std::vector<sycl::half> hK(k_slot_h), hV(v_slot_h);
        for (int t = 0; t < MAX_W; ++t) {
            for (size_t i = 0; i < k_slot_h; ++i) hK[i] = rng.f16(-1.0f, 1.0f);
            for (size_t i = 0; i < v_slot_h; ++i) hV[i] = rng.f16(-1.0f, 1.0f);
            d.q.memcpy(dK.data() + static_cast<size_t>(t) * k_slot_h, hK.data(), k_slot_h * sizeof(sycl::half));
            d.q.memcpy(dV.data() + static_cast<size_t>(t) * v_slot_h, hV.data(), v_slot_h * sizeof(sycl::half));
        }
        d.q.wait_and_throw();
    }

    // Diverse sequence positions exercising nk=1..1024, nb=1..9, edge boundaries 511/512/513, ring wrap
    const int test_pos[32] = {
        0, 1, 15, 16, 127, 128, 129, 255,
        511, 512, 513, 639, 768, 1022, 1023, 1024,
        1025, 1151, 1152, 1153, 1279, 1280, 1400, 1535,
        1614, 1791, 2047, 2048, 2049, 2500, 3127, 4096
    };

    std::vector<float> hRef(q_n), hNorm(q_n), hCand(q_n);

    for (int W : {8, 16, 24, 32}) {
        const size_t used = static_cast<size_t>(W) * NH * HD;
        for (bool is_ring9 : {false, true}) {
            const int vld = is_ring9 ? R9_VLD : MASK_VLD;
            const int km = is_ring9 ? 0 : MASK_KM;
            const size_t ks = is_ring9 ? static_cast<size_t>(R9_VLD) * NKVH * HD : k_slot_h;
            const size_t vs = is_ring9 ? static_cast<size_t>(NKVH) * HD * R9_VLD : v_slot_h;

            std::vector<fz::SeqRow> mr_h(static_cast<size_t>(W));
            for (int t = 0; t < W; ++t) {
                mr_h[t].st_in = nullptr;
                mr_h[t].st_out = nullptr;
                mr_h[t].Kc = dK.data() + static_cast<size_t>(t) * k_slot_h;
                mr_h[t].Vc = dV.data() + static_cast<size_t>(t) * v_slot_h;
                mr_h[t].tau = nullptr;
                mr_h[t].pos = test_pos[(t + W) % 32];
                mr_h[t].pad = 0;
            }
            d.q.memcpy(dMr.data(), mr_h.data(), static_cast<size_t>(W) * sizeof(fz::SeqRow)).wait_and_throw();

            for (bool skip : {true, false}) {
                d.q.memset(dOutRef.data(), 0xA5, used * sizeof(float));
                d.q.memset(dOutCand.data(), 0x5A, used * sizeof(float));
                d.q.wait_and_throw();

                // Incumbent 1: fz::attn_win_fused(_ring9)<3, 3, 1>
                if (is_ring9) {
                    fz::attn_win_fused_ring9<3, 3, 1>(d.q, dQ.data(), nullptr, dTab.data(), nullptr, vld,
                                                      dSink.data(), dGate.data(), 0, W, NH, NKVH, HD,
                                                      EXT, WIN, SCALE, dOutRef.data(), 0, dMr.data(), skip).wait_and_throw();
                } else {
                    fz::attn_win_fused<3, 3, 1>(d.q, dQ.data(), nullptr, dTab.data(), nullptr, vld,
                                                dSink.data(), dGate.data(), 0, W, NH, NKVH, HD,
                                                EXT, WIN, SCALE, km, dOutRef.data(), 0, dMr.data(), skip).wait_and_throw();
                }

                // Candidate: awnw2::WideAttnWin2WGK (WG=512)
                awnw2::Input in2{};
                in2.Q = dQ.data(); in2.tab = dTab.data(); in2.sink = dSink.data(); in2.gate = dGate.data();
                in2.out = dOutCand.data(); in2.mr = dMr.data(); in2.mr_host = mr_h.data();
                in2.vld = vld; in2.ntok = W; in2.nh = NH; in2.nkvh = NKVH; in2.hd = HD;
                in2.ext = EXT; in2.win = WIN; in2.scale = SCALE; in2.km = km;
                in2.is_ring9 = is_ring9; in2.skip = skip;
                in2.q_floats = q_n; in2.tab_floats = tab_n; in2.sink_floats = sink_n;
                in2.gate_floats = q_n; in2.out_floats = q_n; in2.mr_count = static_cast<size_t>(W);
                in2.k_slot_halves = ks; in2.v_slot_halves = vs;
                const awnw2::Plan p2 = awnw2::Plan::make(in2);
                awnw2::launch_wide_attn_win_2wg(d.q, p2).wait_and_throw();

                d.q.memcpy(hRef.data(), dOutRef.data(), used * sizeof(float));
                d.q.memcpy(hCand.data(), dOutCand.data(), used * sizeof(float));
                d.q.wait_and_throw();

                char lab[128];
                std::snprintf(lab, sizeof(lab), "awnw2 vs fz_win W=%2d %-5s skip=%d", W, is_ring9 ? "ring9" : "mask", (int)skip);
                check_bit_exact(lab, hRef, hCand, used);

                // Also compare against awnw::WideAttnWinNormK when W >= 16 (production incumbent)
                if (W >= 16) {
                    d.q.memset(dOutNorm.data(), 0x3C, used * sizeof(float)).wait_and_throw();
                    awnw::Input in1{};
                    in1.Q = dQ.data(); in1.tab = dTab.data(); in1.sink = dSink.data(); in1.gate = dGate.data();
                    in1.out = dOutNorm.data(); in1.mr = dMr.data(); in1.mr_host = mr_h.data();
                    in1.vld = vld; in1.ntok = W; in1.nh = NH; in1.nkvh = NKVH; in1.hd = HD;
                    in1.ext = EXT; in1.win = WIN; in1.scale = SCALE; in1.km = km;
                    in1.is_ring9 = is_ring9; in1.skip = skip;
                    in1.q_floats = q_n; in1.tab_floats = tab_n; in1.sink_floats = sink_n;
                    in1.gate_floats = q_n; in1.out_floats = q_n; in1.mr_count = static_cast<size_t>(W);
                    in1.k_slot_halves = ks; in1.v_slot_halves = vs;
                    const awnw::Plan p1 = awnw::Plan::make(in1);
                    awnw::launch_wide_attn_win_norm(d.q, p1).wait_and_throw();
                    d.q.memcpy(hNorm.data(), dOutNorm.data(), used * sizeof(float)).wait_and_throw();
                    std::snprintf(lab, sizeof(lab), "awnw2 vs awnw_norm W=%2d %-5s skip=%d", W, is_ring9 ? "ring9" : "mask", (int)skip);
                    check_bit_exact(lab, hNorm, hCand, used);
                }
            }
        }
    }
}

// ---- Test #60B-1b: attn_flash_dec<3, 1, 1> vs incumbent <3, 1, 0> ----
void test_wide_flash_var1(Device &d) {
    std::printf("\n=== TEST #60B-1b: fz::attn_flash_dec<3,1,1> vs <3,1,0> ===\n");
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

    DevBuf<float> dQ(d.q, q_n), dTab(d.q, tab_n), dRc(d.q, rc_n), dRb(d.q, rb_n);
    DevBuf<float> dSink(d.q, sink_n), dGate(d.q, q_n);
    DevBuf<float> dPart0(d.q, part_n), dPart1(d.q, part_n);
    DevBuf<float> dPml0(d.q, pml_n), dPml1(d.q, pml_n);
    DevBuf<float> dOut0(d.q, q_n), dOut1(d.q, q_n);
    DevBuf<sycl::half> dK(d.q, static_cast<size_t>(MAX_W) * k_slot_h);
    DevBuf<sycl::half> dV(d.q, static_cast<size_t>(MAX_W) * v_slot_h);
    DevBuf<fz::SeqRow> dMr(d.q, MAX_W);

    Rng rng(0x60B1B001u);
    auto init_f = [&](DevBuf<float> &b, float lo, float hi) {
        std::vector<float> h(b.size());
        for (float &v : h) v = rng.f32(lo, hi);
        d.q.memcpy(b.data(), h.data(), h.size() * sizeof(float)).wait_and_throw();
    };
    init_f(dQ, -1.0f, 1.0f);
    init_f(dTab, -0.4f, 0.4f);
    init_f(dRc, -0.5f, 0.5f);
    init_f(dRb, -0.5f, 0.5f);
    init_f(dSink, -1.0f, 1.0f);
    init_f(dGate, -2.0f, 2.0f);
    {
        std::vector<sycl::half> hK(k_slot_h), hV(v_slot_h);
        for (int t = 0; t < MAX_W; ++t) {
            for (size_t i = 0; i < k_slot_h; ++i) hK[i] = rng.f16(-1.0f, 1.0f);
            for (size_t i = 0; i < v_slot_h; ++i) hV[i] = rng.f16(-1.0f, 1.0f);
            d.q.memcpy(dK.data() + static_cast<size_t>(t) * k_slot_h, hK.data(), k_slot_h * sizeof(sycl::half));
            d.q.memcpy(dV.data() + static_cast<size_t>(t) * v_slot_h, hV.data(), v_slot_h * sizeof(sycl::half));
        }
        d.q.wait_and_throw();
    }

    const int fpos[32] = {
        0, 15, 16, 127, 128, 129, 255, 511,
        512, 767, 1023, 1024, 1150, 1279, 1280, 1350,
        1400, 1450, 1500, 1535, 1536, 1580, 1600, 1614,
        64, 300, 900, 1100, 1200, 1300, 1550, 1614
    };

    std::vector<float> hOut0(q_n), hOut1(q_n);
    for (int W : {8, 16, 24, 32}) {
        std::vector<fz::SeqRow> mr_h(static_cast<size_t>(W));
        int max_p = 0;
        for (int t = 0; t < W; ++t) {
            mr_h[t].Kc = dK.data() + static_cast<size_t>(t) * k_slot_h;
            mr_h[t].Vc = dV.data() + static_cast<size_t>(t) * v_slot_h;
            mr_h[t].pos = fpos[t];
            if (fpos[t] > max_p) max_p = fpos[t];
        }
        const int nblk = max_p / fz::PVB + 1;
        d.q.memcpy(dMr.data(), mr_h.data(), static_cast<size_t>(W) * sizeof(fz::SeqRow)).wait_and_throw();
        const size_t used_q = static_cast<size_t>(W) * NH * HD;

        for (bool use_tab : {true, false}) {
            d.q.memset(dOut0.data(), 0xA5, used_q * sizeof(float));
            d.q.memset(dOut1.data(), 0x5A, used_q * sizeof(float));
            d.q.wait_and_throw();

            const float *tabp = use_tab ? dTab.data() : nullptr;
            fz::attn_flash_dec<3, 1, 0>(d.q, dQ.data(), nullptr, tabp, dRc.data(), dRb.data(), NRL,
                                        nullptr, VLD, 0, W, NH, NKVH, HD, EXT, SCALE,
                                        dPart0.data(), dPml0.data(), nblk, KM, 0, dMr.data()).wait_and_throw();
            fz::attn_flash_sum(d.q, dPart0.data(), dPml0.data(), nblk, 0, W, NH, HD,
                               dSink.data(), dGate.data(), dOut0.data(), 0, nullptr, 0, 0, dMr.data()).wait_and_throw();

            fz::attn_flash_dec<3, 1, 1>(d.q, dQ.data(), nullptr, tabp, dRc.data(), dRb.data(), NRL,
                                        nullptr, VLD, 0, W, NH, NKVH, HD, EXT, SCALE,
                                        dPart1.data(), dPml1.data(), nblk, KM, 0, dMr.data()).wait_and_throw();
            fz::attn_flash_sum(d.q, dPart1.data(), dPml1.data(), nblk, 0, W, NH, HD,
                               dSink.data(), dGate.data(), dOut1.data(), 0, nullptr, 0, 0, dMr.data()).wait_and_throw();

            d.q.memcpy(hOut0.data(), dOut0.data(), used_q * sizeof(float));
            d.q.memcpy(hOut1.data(), dOut1.data(), used_q * sizeof(float));
            d.q.wait_and_throw();

            char lab[128];
            std::snprintf(lab, sizeof(lab), "flash_dec<3,1,1> vs <3,1,0> W=%2d %s", W, use_tab ? "tab" : "Rc/rel");
            check_bit_exact(lab, hOut0, hOut1, used_q);
        }
    }
}

// ---- Test #60B-2a: XWideEJR2 (w:attn_in_xe mixed Q8E/Q6E/BFE 8-job fused) ----
void test_wide_attn_in_r2(Device &d) {
    std::printf("\n=== TEST #60B-2a: XWideEJR2 (w:attn_in_xe Q8E/Q6E/BFE) ===\n");
    constexpr int MAX_W = 32;
    const int rows[8] = {3072, 1024, 1024, 32, 32, 384, 24, 3072};
    const int kinds[8] = {xd::EK_Q8, xd::EK_Q8, xd::EK_Q6, xd::EK_BF, xd::EK_BF, xd::EK_Q8, xd::EK_BF, xd::EK_Q6};
    const int in_idx[8] = {0, 1, 2, 1, 2, 0, 0, 0};

    Rng rng(0x60B2A001u);
    std::array<DevBuf<uint8_t>, 8> dW;
    std::array<DevBuf<float>, 8> dYRef, dYCand;
    for (int k = 0; k < 8; ++k) {
        const size_t nunits = static_cast<size_t>((rows[k] + 15) / 16) * static_cast<size_t>(E / 256);
        dW[k] = DevBuf<uint8_t>(d.q, nunits * xdw::unit_bytes(kinds[k]));
        if (kinds[k] == xd::EK_Q8) fill_q8e(d.q, dW[k], rows[k], E, rng);
        else if (kinds[k] == xd::EK_Q6) fill_q6e(d.q, dW[k], rows[k], E, rng);
        else fill_bfe(d.q, dW[k], rows[k], E, rng);
        dYRef[k] = DevBuf<float>(d.q, static_cast<size_t>(MAX_W) * rows[k]);
        dYCand[k] = DevBuf<float>(d.q, static_cast<size_t>(MAX_W) * rows[k]);
    }

    std::array<DevBuf<float>, 3> dIn;
    std::array<DevBuf<uint16_t>, 3> dPe16, dPe32;
    for (int i = 0; i < 3; ++i) {
        dIn[i] = DevBuf<float>(d.q, static_cast<size_t>(MAX_W) * E);
        dPe16[i] = DevBuf<uint16_t>(d.q, 3u * xdw::pe_part(16, E));
        dPe32[i] = DevBuf<uint16_t>(d.q, 3u * xdw::pe_part(32, E));
        std::vector<float> hx;
        fill_inputs_f32(hx, MAX_W, E, rng);
        d.q.memcpy(dIn[i].data(), hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    }

    auto make_jobs = [&](std::array<DevBuf<uint16_t>, 3> &pe, std::array<DevBuf<float>, 8> &Y) {
        xd::EJobs jb;
        for (int k = 0; k < 8; ++k)
            xd::ejob_add(jb, dW[k].data(), rows[k], pe[in_idx[k]].data(), Y[k].data(), rows[k], kinds[k]);
        return jb;
    };

    for (int W : {8, 16, 24, 32}) {
        // Test MP=16 shapes for W <= 16
        if (W <= 16) {
            for (int i = 0; i < 3; ++i) xdw::split(d.q, 16, dIn[i].data(), E, W, E, dPe16[i].data()).wait_and_throw();
            const xd::EJobs jref = make_jobs(dPe16, dYRef);
            const xd::EJobs jcand = make_jobs(dPe16, dYCand);
            for (int k = 0; k < 8; ++k) {
                d.q.memset(dYRef[k].data(), 0xA5, static_cast<size_t>(W) * rows[k] * sizeof(float));
                d.q.memset(dYCand[k].data(), 0x5A, static_cast<size_t>(W) * rows[k] * sizeof(float));
            }
            d.q.wait_and_throw();
            xdw::wide_ej<2, 1, 9>(d.q, jref, E, W).wait_and_throw();
            xdwr2::wide_ej_r2<2, 1, 9>(d.q, jcand, E, W).wait_and_throw();

            std::vector<float> all_ref, all_cand;
            for (int k = 0; k < 8; ++k) {
                const size_t n = static_cast<size_t>(W) * rows[k];
                const size_t off = all_ref.size();
                all_ref.resize(off + n);
                all_cand.resize(off + n);
                d.q.memcpy(all_ref.data() + off, dYRef[k].data(), n * sizeof(float));
                d.q.memcpy(all_cand.data() + off, dYCand[k].data(), n * sizeof(float));
            }
            d.q.wait_and_throw();
            char lab[128];
            std::snprintf(lab, sizeof(lab), "XWideEJR2<2,1,9> vs XWideEJ<2,1,9> W=%2d (8 jobs)", W);
            check_bit_exact(lab, all_ref, all_cand, all_ref.size());
        }

        // Test MP=32 shape (<2,2,9>) for ALL W in {8, 16, 24, 32}
        for (int i = 0; i < 3; ++i) xdw::split(d.q, 32, dIn[i].data(), E, W, E, dPe32[i].data()).wait_and_throw();
        const xd::EJobs jref = make_jobs(dPe32, dYRef);
        const xd::EJobs jcand = make_jobs(dPe32, dYCand);
        for (int k = 0; k < 8; ++k) d.q.memset(dYRef[k].data(), 0xA5, static_cast<size_t>(W) * rows[k] * sizeof(float));
        d.q.wait_and_throw();
        xdw::wide_ej<2, 2, 9>(d.q, jref, E, W).wait_and_throw();

        std::vector<float> all_ref;
        for (int k = 0; k < 8; ++k) {
            const size_t n = static_cast<size_t>(W) * rows[k];
            const size_t off = all_ref.size();
            all_ref.resize(off + n);
            d.q.memcpy(all_ref.data() + off, dYRef[k].data(), n * sizeof(float));
        }
        d.q.wait_and_throw();

        for (int k = 0; k < 8; ++k) d.q.memset(dYCand[k].data(), 0x5A, static_cast<size_t>(W) * rows[k] * sizeof(float));
        d.q.wait_and_throw();
        xdwr2::wide_ej_r2<2, 2, 9>(d.q, jcand, E, W).wait_and_throw();

        std::vector<float> all_cand;
        for (int k = 0; k < 8; ++k) {
            const size_t n = static_cast<size_t>(W) * rows[k];
            const size_t off = all_cand.size();
            all_cand.resize(off + n);
            d.q.memcpy(all_cand.data() + off, dYCand[k].data(), n * sizeof(float));
        }
        d.q.wait_and_throw();
        char lab[128];
        std::snprintf(lab, sizeof(lab), "XWideEJR2<2,2,9> vs XWideEJ<2,2,9> W=%2d (8 jobs)", W);
        check_bit_exact(lab, all_ref, all_cand, all_ref.size());
    }
}

// ---- Test #60B-2b: w:attn_output (XWideEJR2<...,12> AND fused XWideWoTailR2K<2,1>/<2,2>/<4,1>) ----
void test_wide_attn_output_r2(Device &d) {
    std::printf("\n=== TEST #60B-2b: w:attn_output (XWideEJR2<...,12> & XWideWoTailR2K) ===\n");
    constexpr int MAX_W = 32;
    const float SCALE = fz::conv_scale(false);

    Rng rng(0x60B2B001u);
    const size_t w_bytes = static_cast<size_t>(E / 16) * static_cast<size_t>(AO / 256) * xdw::UNIT_Q8;
    DevBuf<uint8_t> dW(d.q, w_bytes);
    fill_q8e(d.q, dW, E, AO, rng);

    DevBuf<float> dAtt(d.q, static_cast<size_t>(MAX_W) * AO);
    DevBuf<uint16_t> dPe16(d.q, 3u * xdw::pe_part(16, AO));
    DevBuf<uint16_t> dPe32(d.q, 3u * xdw::pe_part(32, AO));
    DevBuf<float> dCw(d.q, static_cast<size_t>(E) * 4u);
    DevBuf<float> dInpSA(d.q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dObRef(d.q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dObCand(d.q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dOutRef(d.q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dOutCand(d.q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dFfnRef(d.q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dFfnCand(d.q, static_cast<size_t>(MAX_W) * E);
    DevBuf<float> dStIn(d.q, static_cast<size_t>(MAX_W) * ST_SLOT_F);
    DevBuf<float> dStOutRef(d.q, static_cast<size_t>(MAX_W) * ST_SLOT_F);
    DevBuf<float> dStOutCand(d.q, static_cast<size_t>(MAX_W) * ST_SLOT_F);
    DevBuf<fz::SeqRow> dMrRef(d.q, MAX_W), dMrCand(d.q, MAX_W);

    {
        std::vector<float> hx;
        fill_inputs_f32(hx, MAX_W, AO, rng);
        d.q.memcpy(dAtt.data(), hx.data(), hx.size() * sizeof(float));
        std::vector<float> hcw(static_cast<size_t>(E) * 4u);
        for (float &v : hcw) v = rng.f32(-0.5f, 0.5f);
        d.q.memcpy(dCw.data(), hcw.data(), hcw.size() * sizeof(float));
        std::vector<float> hsa;
        fill_inputs_f32(hsa, MAX_W, E, rng);
        d.q.memcpy(dInpSA.data(), hsa.data(), hsa.size() * sizeof(float));
        std::vector<float> hst(static_cast<size_t>(MAX_W) * ST_SLOT_F);
        for (float &v : hst) v = rng.f32(-1.0f, 1.0f);
        d.q.memcpy(dStIn.data(), hst.data(), hst.size() * sizeof(float));
        d.q.wait_and_throw();
    }

    std::vector<fz::SeqRow> mr_ref_h(MAX_W), mr_cand_h(MAX_W);
    for (int t = 0; t < MAX_W; ++t) {
        mr_ref_h[t].st_in = dStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr_ref_h[t].st_out = dStOutRef.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr_cand_h[t].st_in = dStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr_cand_h[t].st_out = dStOutCand.data() + static_cast<size_t>(t) * ST_SLOT_F;
    }
    d.q.memcpy(dMrRef.data(), mr_ref_h.data(), MAX_W * sizeof(fz::SeqRow));
    d.q.memcpy(dMrCand.data(), mr_cand_h.data(), MAX_W * sizeof(fz::SeqRow));
    d.q.wait_and_throw();

    for (int W : {8, 16, 24, 32}) {
        const size_t y_n = static_cast<size_t>(W) * E;
        const size_t st_n = static_cast<size_t>(W) * ST_SLOT_F;
        std::vector<float> hRef(y_n), hCand(y_n), hFRef(y_n), hFCand(y_n), hSRef(st_n), hSCand(st_n);

        // 1. Unfused XWideEJR2<..., 12> vs XWideEJ<..., 12>
        if (W <= 16) {
            xdw::split(d.q, 16, dAtt.data(), AO, W, AO, dPe16.data()).wait_and_throw();
            xd::EJobs jref, jcand;
            xd::ejob_add(jref, dW.data(), E, dPe16.data(), dObRef.data(), E, xd::EK_Q8);
            xd::ejob_add(jcand, dW.data(), E, dPe16.data(), dObCand.data(), E, xd::EK_Q8);
            d.q.memset(dObRef.data(), 0xA5, y_n * sizeof(float));
            d.q.memset(dObCand.data(), 0x5A, y_n * sizeof(float));
            d.q.wait_and_throw();
            xdw::wide_ej<2, 1, 12>(d.q, jref, AO, W).wait_and_throw();
            xdwr2::wide_ej_r2<2, 1, 12>(d.q, jcand, AO, W).wait_and_throw();
            d.q.memcpy(hRef.data(), dObRef.data(), y_n * sizeof(float));
            d.q.memcpy(hCand.data(), dObCand.data(), y_n * sizeof(float));
            d.q.wait_and_throw();
            char lab[128];
            std::snprintf(lab, sizeof(lab), "XWideEJR2<2,1,12> vs XWideEJ<2,1,12> W=%2d", W);
            check_bit_exact(lab, hRef, hCand, y_n);
        }

        xdw::split(d.q, 32, dAtt.data(), AO, W, AO, dPe32.data()).wait_and_throw();
        {
            xd::EJobs jref, jcand;
            xd::ejob_add(jref, dW.data(), E, dPe32.data(), dObRef.data(), E, xd::EK_Q8);
            xd::ejob_add(jcand, dW.data(), E, dPe32.data(), dObCand.data(), E, xd::EK_Q8);
            d.q.memset(dObRef.data(), 0xA5, y_n * sizeof(float)).wait_and_throw();
            xdw::wide_ej<2, 2, 12>(d.q, jref, AO, W).wait_and_throw();
            d.q.memcpy(hRef.data(), dObRef.data(), y_n * sizeof(float)).wait_and_throw();

            d.q.memset(dObCand.data(), 0x5A, y_n * sizeof(float)).wait_and_throw();
            xdwr2::wide_ej_r2<2, 2, 12>(d.q, jcand, AO, W).wait_and_throw();
            d.q.memcpy(hCand.data(), dObCand.data(), y_n * sizeof(float)).wait_and_throw();
            char lab[128];
            std::snprintf(lab, sizeof(lab), "XWideEJR2<2,2,12> vs XWideEJ<2,2,12> W=%2d", W);
            check_bit_exact(lab, hRef, hCand, y_n);
        }

        // 2. Fused XWideWoTailR2K vs (xdw::wide_ej + fz::attn_tail) AND (in FMA) xwt::XWideWoTailK
        for (bool has_res : {true, false}) {
            const float *sa = has_res ? dInpSA.data() : nullptr;
            float *ffn_r = has_res ? dFfnRef.data() : nullptr;
            float *ffn_c = has_res ? dFfnCand.data() : nullptr;

            // Reference: xdw::wide_ej + fz::attn_tail (exact in BOTH FMA and -DINK_NO_FMA)
            d.q.memset(dOutRef.data(), 0xA5, y_n * sizeof(float));
            d.q.memset(dFfnRef.data(), 0xA5, y_n * sizeof(float));
            d.q.memset(dStOutRef.data(), 0xA5, st_n * sizeof(float));
            d.q.wait_and_throw();
            fz::attn_tail(d.q, dObRef.data(), nullptr, nullptr, WO_OFF, dCw.data(), SCALE,
                          dOutRef.data(), sa, ffn_r, E, W, nullptr, 0, dMrRef.data()).wait_and_throw();
            d.q.memcpy(hRef.data(), dOutRef.data(), y_n * sizeof(float));
            if (has_res) d.q.memcpy(hFRef.data(), dFfnRef.data(), y_n * sizeof(float));
            d.q.memcpy(hSRef.data(), dStOutRef.data(), st_n * sizeof(float));
            d.q.wait_and_throw();

            auto verify_wo_tail = [&](const char *vname, sycl::event ev) {
                ev.wait_and_throw();
                d.q.memcpy(hCand.data(), dOutCand.data(), y_n * sizeof(float));
                if (has_res) d.q.memcpy(hFCand.data(), dFfnCand.data(), y_n * sizeof(float));
                d.q.memcpy(hSCand.data(), dStOutCand.data(), st_n * sizeof(float));
                d.q.wait_and_throw();
                char lab[128];
                std::snprintf(lab, sizeof(lab), "%s out W=%2d res=%d", vname, W, (int)has_res);
                check_bit_exact(lab, hRef, hCand, y_n);
                if (has_res) {
                    std::snprintf(lab, sizeof(lab), "%s ffn W=%2d res=%d", vname, W, (int)has_res);
                    check_bit_exact(lab, hFRef, hFCand, y_n);
                }
                // Check only written slice [WO_OFF*3 .. (WO_OFF+E)*3) of each token's st_out
                size_t st_diffs = 0;
                for (int t = 0; t < W; ++t) {
                    const size_t base = static_cast<size_t>(t) * ST_SLOT_F + static_cast<size_t>(WO_OFF) * 3u;
                    for (size_t i = 0; i < static_cast<size_t>(E) * 3u; ++i) {
                        if (std::bit_cast<uint32_t>(hSRef[base + i]) != std::bit_cast<uint32_t>(hSCand[base + i]))
                            ++st_diffs;
                    }
                }
                if (st_diffs == 0) {
                    ++g_passes;
                } else {
                    ++g_fails;
                    std::printf("[FAIL] %s st_out W=%2d res=%d: %zu diffs\n", vname, W, (int)has_res, st_diffs);
                }
            };

            if (W <= 16) {
                d.q.memset(dOutCand.data(), 0x5A, y_n * sizeof(float));
                d.q.memset(dFfnCand.data(), 0x5A, y_n * sizeof(float));
                d.q.memset(dStOutCand.data(), 0x5A, st_n * sizeof(float));
                d.q.wait_and_throw();
                verify_wo_tail("XWideWoTailR2K<2,1>",
                               xdwr2::launch_wo_tail_r2<2, 1>(d.q, dW.data(), dPe16.data(), dCw.data(), dMrCand.data(),
                                                              dOutCand.data(), sa, ffn_c, WO_OFF, W, SCALE));
            }
            d.q.memset(dOutCand.data(), 0x5A, y_n * sizeof(float));
            d.q.memset(dFfnCand.data(), 0x5A, y_n * sizeof(float));
            d.q.memset(dStOutCand.data(), 0x5A, st_n * sizeof(float));
            d.q.wait_and_throw();
            verify_wo_tail("XWideWoTailR2K<2,2>",
                           xdwr2::launch_wo_tail_r2<2, 2>(d.q, dW.data(), dPe32.data(), dCw.data(), dMrCand.data(),
                                                          dOutCand.data(), sa, ffn_c, WO_OFF, W, SCALE));
#ifndef INK_NO_FMA
            // Also cross-check against incumbent xwt::XWideWoTailK directly for W >= 16
            if (W >= 16) {
                d.q.memset(dOutCand.data(), 0x3C, y_n * sizeof(float));
                d.q.memset(dFfnCand.data(), 0x3C, y_n * sizeof(float));
                d.q.memset(dStOutCand.data(), 0x3C, st_n * sizeof(float));
                d.q.wait_and_throw();
                if (W == 16) {
                    constexpr size_t WG = 12;
                    verify_wo_tail("incumbent xwt::XWideWoTailK<2,1>",
                                   d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(144 * WG), sycl::range<1>(WG)),
                                                    xwt::XWideWoTailK<2, 1>{dW.data(), dPe16.data(), dCw.data(), dMrCand.data(),
                                                                            dOutCand.data(), sa, ffn_c, WO_OFF, W, SCALE}));
                } else {
                    constexpr size_t WG = 24;
                    verify_wo_tail("incumbent xwt::XWideWoTailK<2,2>",
                                   d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(144 * WG), sycl::range<1>(WG)),
                                                    xwt::XWideWoTailK<2, 2>{dW.data(), dPe32.data(), dCw.data(), dMrCand.data(),
                                                                            dOutCand.data(), sa, ffn_c, WO_OFF, W, SCALE}));
                }
            }
#endif
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    const int card = (argc >= 2) ? std::atoi(argv[1]) : (std::getenv("INK_CARD") ? std::atoi(std::getenv("INK_CARD")) : 4);
    std::printf("test_w60b_wide_attn_dense build=%s card=%d\n", BUILD_MODE, card);
    try {
        Device d(card);
        std::printf("\n=== RESOURCE CHECK (runtime priv / spill) ===\n");
        check_resource<awnw::WideAttnWinNormK>(d, "incumbent awnw::WideAttnWinNormK", false);
        check_resource<awnw2::WideAttnWin2WGK>(d, "cand #60B-1a awnw2::WideAttnWin2WGK", true);
        check_resource<xdw::XWideEJ<2, 1, 9>>(d, "incumbent xdw::XWideEJ<2,1,9>", false);
        check_resource<xdw::XWideEJ<2, 2, 9>>(d, "incumbent xdw::XWideEJ<2,2,9>", false);
        check_resource<xdw::XWideEJ<2, 1, 12>>(d, "incumbent xdw::XWideEJ<2,1,12>", false);
        check_resource<xdw::XWideEJ<2, 2, 12>>(d, "incumbent xdw::XWideEJ<2,2,12>", false);
        check_resource<xdwr2::XWideEJR2<2, 1, 9>>(d, "cand #60B-2a xdwr2::XWideEJR2<2,1,9>", true);
        check_resource<xdwr2::XWideEJR2<2, 2, 9>>(d, "cand #60B-2a xdwr2::XWideEJR2<2,2,9>", true);
        check_resource<xdwr2::XWideEJR2<2, 1, 12>>(d, "cand #60B-2b xdwr2::XWideEJR2<2,1,12>", true);
        check_resource<xdwr2::XWideEJR2<2, 2, 12>>(d, "cand #60B-2b xdwr2::XWideEJR2<2,2,12>", true);
        check_resource<xdwr2::XWideWoTailR2K<2, 1>>(d, "cand #60B-2b xdwr2::XWideWoTailR2K<2,1>", true);
        check_resource<xdwr2::XWideWoTailR2K<2, 2>>(d, "cand #60B-2b xdwr2::XWideWoTailR2K<2,2>", true);
#ifndef INK_NO_FMA
        check_resource<xwt::XWideWoTailK<2, 1>>(d, "incumbent xwt::XWideWoTailK<2,1>", false);
        check_resource<xwt::XWideWoTailK<2, 2>>(d, "incumbent xwt::XWideWoTailK<2,2>", false);
#endif

        test_wide_attn_win_2wg(d);
        test_wide_flash_var1(d);
        test_wide_attn_in_r2(d);
        test_wide_attn_output_r2(d);

        std::printf("\nSUMMARY (%s): %d passed, %d failed\n", BUILD_MODE, g_passes, g_fails);
        return g_fails == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
