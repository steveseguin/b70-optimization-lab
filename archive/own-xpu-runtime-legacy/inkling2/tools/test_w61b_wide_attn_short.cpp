// test_w61b_wide_attn_short.cpp: Comprehensive 0-ULP GPU + host + negative-plan unit tests
// for Win 61B (WideAttnWinShortK<WGT> + Folded WidePrepDirectK + Optional B2-PE xw_split).
// Run on Card 2 ONLY (ZE_AFFINITY_MASK=2). Compiles cleanly in both FMA and -DINK_NO_FMA builds.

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
constexpr int CONV_W = 4;
constexpr int CONV_ST = 3;
constexpr size_t ST_SLOT_F = awns::PROD_ST_SLOT_F; // 19,968
constexpr size_t GUARD_F = 128;
constexpr size_t GUARD_H = 128;
constexpr size_t GUARD_U16 = 128;
constexpr uint32_t CANARY_F = 0xDEADBEEFu;
constexpr uint16_t CANARY_H = 0xBEEFu;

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

void require_true(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("TEST FAIL: " + msg);
}

template <class Fn>
void expect_throw(Fn &&fn, const char *label) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require_true(threw, std::string("expected std::invalid_argument for: ") + label);
}

void check_guard_f32(const std::vector<float> &buf, size_t guard, const std::string &tag) {
    for (size_t i = 0; i < guard; ++i) {
        require_true(std::bit_cast<uint32_t>(buf[i]) == CANARY_F, tag + " leading guard corrupted");
        require_true(std::bit_cast<uint32_t>(buf[buf.size() - guard + i]) == CANARY_F, tag + " trailing guard corrupted");
    }
}
void check_guard_u16(const std::vector<uint16_t> &buf, size_t guard, const std::string &tag) {
    for (size_t i = 0; i < guard; ++i) {
        require_true(buf[i] == CANARY_H, tag + " leading guard corrupted");
        require_true(buf[buf.size() - guard + i] == CANARY_H, tag + " trailing guard corrupted");
    }
}

void compare_f32_exact(const std::vector<float> &a, const std::vector<float> &b, size_t off, size_t n, const std::string &tag) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ba = std::bit_cast<uint32_t>(a[off + i]);
        const uint32_t bb = std::bit_cast<uint32_t>(b[off + i]);
        if (ba != bb) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s mismatch at idx=%zu: ref=0x%08x (%.8g) got=0x%08x (%.8g)",
                          tag.c_str(), i, ba, a[off + i], bb, b[off + i]);
            throw std::runtime_error(buf);
        }
    }
}

void compare_u16_exact(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t off, size_t n, const std::string &tag) {
    for (size_t i = 0; i < n; ++i) {
        if (a[off + i] != b[off + i]) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s mismatch at idx=%zu: ref=0x%04x got=0x%04x",
                          tag.c_str(), i, a[off + i], b[off + i]);
            throw std::runtime_error(buf);
        }
    }
}

// ---- 1. Negative Plan Tests ----
void run_negative_plan_tests() {
    std::printf("[1/4] Running negative Plan / FusedPlan validation tests...\n");
    constexpr int W = 16;
    constexpr int VLD = swa9::RING;
    const size_t q_n = static_cast<size_t>(W) * NH * HD;
    const size_t tab_n = static_cast<size_t>(W) * NH * EXT;
    const size_t sink_n = static_cast<size_t>(W) * NH;
    const size_t kv_n = static_cast<size_t>(W) * KD;
    const size_t conv_n = static_cast<size_t>(KD) * CONV_W;
    const size_t r_n = static_cast<size_t>(W) * NH * NR;
    const size_t rb_n = static_cast<size_t>(EXT) * NR;
    const size_t k_slot_h = static_cast<size_t>(VLD) * KD;
    const size_t v_slot_h = static_cast<size_t>(VLD) * KD;
    const size_t pe_n = 3u * static_cast<size_t>(NH * HD) * 16u;

    alignas(64) std::vector<float> bQ(q_n), bQc(NH * HD), bKr(kv_n), bVr(kv_n), bKc(conv_n), bVc(conv_n);
    alignas(64) std::vector<float> bR(r_n), bRc(NH * NR), bRb(rb_n), bTab(tab_n), bSink(sink_n), bGate(q_n), bOut(q_n);
    alignas(64) std::vector<uint16_t> bPe(pe_n);
    std::vector<float> bStIn(static_cast<size_t>(W) * ST_SLOT_F), bStOut(static_cast<size_t>(W) * ST_SLOT_F);

    // Ensure 32B aligned Kc/Vc slots
    std::vector<sycl::half *> pKc(W), pVc(W);
    std::vector<void *> raw_allocs;
    auto alloc32 = [&](size_t nhalves) -> sycl::half * {
        void *p = nullptr;
        if (posix_memalign(&p, 64, nhalves * sizeof(sycl::half)) != 0 || !p) throw std::bad_alloc();
        raw_allocs.push_back(p);
        return static_cast<sycl::half *>(p);
    };
    struct Cleanup {
        std::vector<void *> &v;
        ~Cleanup() { for (void *p : v) std::free(p); }
    } cleanup{raw_allocs};

    std::vector<fz::SeqRow> mr(W);
    for (int t = 0; t < W; ++t) {
        pKc[t] = alloc32(k_slot_h);
        pVc[t] = alloc32(v_slot_h);
        mr[t].st_in = bStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr[t].st_out = bStOut.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr[t].Kc = pKc[t];
        mr[t].Vc = pVc[t];
        mr[t].pos = 64 + t;
    }

    auto make_valid_short = [&]() {
        awns::Input in{};
        in.Q = bQ.data(); in.tab = bTab.data(); in.sink = bSink.data(); in.gate = bGate.data(); in.out = bOut.data();
        in.mr = mr.data(); in.mr_host = mr.data();
        in.vld = VLD; in.ntok = W; in.nh = NH; in.nkvh = NKVH; in.hd = HD; in.ext = EXT; in.win = 1024;
        in.scale = 0.0883883476f; in.km = 0; in.is_ring9 = true; in.skip = true;
        in.q_floats = q_n; in.tab_floats = tab_n; in.sink_floats = sink_n; in.gate_floats = q_n; in.out_floats = q_n;
        in.mr_count = W; in.k_slot_halves = k_slot_h; in.v_slot_halves = v_slot_h; in.st_slot_floats = ST_SLOT_F;
        return in;
    };

    // Valid baseline succeeds
    {
        auto p = awns::ShortPlan<128>::make(make_valid_short());
        require_true(p.valid() && p.nk_max() == 64 + W, "valid ShortPlan<128>");
    }
    // Negative ShortPlan checks
    { auto in = make_valid_short(); in.ntok = 8; expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short ntok=8"); }
    { auto in = make_valid_short(); in.ntok = 33; expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short ntok=33"); }
    { auto in = make_valid_short(); in.km = 1023; expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short ring9 km!=0"); }
    { auto in = make_valid_short(); in.vld = 1024; expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short ring9 vld!=1152"); }
    { auto in = make_valid_short(); in.is_ring9 = false; in.km = 100; expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short mask bad km"); }
    { auto in = make_valid_short(); in.out = bQ.data(); expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short out overlaps Q"); }
    { auto in = make_valid_short(); in.scale = NAN; expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short NaN scale"); }
    {
        auto mr2 = mr; mr2[3].pos = 128; // nk = 129 > WGT=128
        auto in = make_valid_short(); in.mr = mr2.data(); in.mr_host = mr2.data();
        expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short nk=129 > WGT=128");
        auto p256 = awns::ShortPlan<256>::make(in);
        require_true(p256.valid() && p256.nk_max() == 129, "nk=129 accepted on WGT=256");
    }
    {
        auto mr2 = mr; mr2[0].Kc = pKc[0] + 1; // misaligned 2B
        auto in = make_valid_short(); in.mr = mr2.data(); in.mr_host = mr2.data();
        expect_throw([&]{ (void)awns::ShortPlan<128>::make(in); }, "short Kc misaligned");
    }

    auto make_valid_fused = [&](bool with_pe) {
        awns::FusedInput s{};
        s.ntok = W; s.nh = NH; s.nkvh = NKVH; s.hd = HD; s.nr = NR; s.ext = EXT; s.win = 1024;
        s.k_cap_pos = VLD; s.vld = VLD; s.km = 0; s.is_ring9 = true; s.skip = true;
        s.scale = 0.0883883476f; s.qk_clip = 5.0f; s.rel_clip_thr = 3.0f; s.eps = 1e-6f; s.kv_scale = 0.4472136f;
        s.Q = bQ.data(); s.q_clip = bQc.data(); s.Kr = bKr.data(); s.Vr = bVr.data();
        s.k_conv = bKc.data(); s.v_conv = bVc.data(); s.R = bR.data(); s.rel_clip = bRc.data();
        s.rel_bias = bRb.data(); s.sink = bSink.data(); s.gate = bGate.data();
        s.out = bOut.data();
        if (with_pe) { s.pe_out = bPe.data(); s.pe_mp = 16; s.pe_u16_cap = pe_n; }
        s.mr = mr.data(); s.mr_host = mr.data();
        s.q_floats = q_n; s.q_clip_floats = NH * HD; s.kr_floats = kv_n; s.vr_floats = kv_n;
        s.k_conv_floats = conv_n; s.v_conv_floats = conv_n; s.r_floats = r_n; s.rel_clip_floats = NH * NR;
        s.rel_bias_floats = rb_n; s.sink_floats = sink_n; s.gate_floats = q_n; s.out_floats = q_n;
        s.mr_count = W; s.st_slot_floats = ST_SLOT_F; s.k_slot_halves = k_slot_h; s.v_slot_halves = v_slot_h;
        return s;
    };

    {
        auto p = awns::FusedPlan<128, false>::make(make_valid_fused(false));
        require_true(p.valid(), "valid FusedPlan<128, false>");
        auto p2 = awns::FusedPlan<128, true>::make(make_valid_fused(true));
        require_true(p2.valid(), "valid FusedPlan<128, true>");
        auto s_no_out = make_valid_fused(true); s_no_out.out = nullptr; s_no_out.out_floats = 0;
        auto p3 = awns::FusedPlan<128, true>::make(s_no_out);
        require_true(p3.valid(), "valid FusedPlan<128, true> with out=nullptr");
    }
    // Negative FusedPlan checks
    { auto s = make_valid_fused(false); s.out = nullptr; expect_throw([&]{ (void)awns::FusedPlan<128, false>::make(s); }, "fused !PE null out"); }
    { auto s = make_valid_fused(true); s.pe_out = nullptr; expect_throw([&]{ (void)awns::FusedPlan<128, true>::make(s); }, "fused PE null pe_out"); }
    { auto s = make_valid_fused(true); s.pe_mp = 32; expect_throw([&]{ (void)awns::FusedPlan<128, true>::make(s); }, "fused PE wrong pe_mp=32 for W=16"); }
    { auto s = make_valid_fused(true); s.pe_out = bPe.data() + 1; expect_throw([&]{ (void)awns::FusedPlan<128, true>::make(s); }, "fused PE misaligned"); }
    { auto s = make_valid_fused(false); s.pe_out = bPe.data(); expect_throw([&]{ (void)awns::FusedPlan<128, false>::make(s); }, "fused !PE non-null pe_out"); }
    { auto s = make_valid_fused(false); s.qk_clip = 0.0f; expect_throw([&]{ (void)awns::FusedPlan<128, false>::make(s); }, "fused qk_clip=0"); }
    { auto s = make_valid_fused(false); s.eps = -1e-6f; expect_throw([&]{ (void)awns::FusedPlan<128, false>::make(s); }, "fused eps<0"); }
    {
        auto mr2 = mr; mr2[1].Kc = mr2[0].Kc; // duplicate sequence Kc
        auto s = make_valid_fused(false); s.mr = mr2.data(); s.mr_host = mr2.data();
        expect_throw([&]{ (void)awns::FusedPlan<128, false>::make(s); }, "fused duplicate Kc across rows");
    }
    {
        auto mr2 = mr; mr2[0].st_out = const_cast<float *>(mr2[0].st_in); // st_out overlaps st_in
        auto s = make_valid_fused(false); s.mr = mr2.data(); s.mr_host = mr2.data();
        expect_throw([&]{ (void)awns::FusedPlan<128, false>::make(s); }, "fused st_out overlaps st_in");
    }
    {
        // Mask ring collision: km = 127 (128 slots), nk = 129 on WGT=256 -> slot_of(p) collides with lo!
        auto mr2 = mr; mr2[0].pos = 128;
        auto s = make_valid_fused(false);
        s.is_ring9 = false; s.km = 127; s.k_cap_pos = 128; s.vld = 128;
        s.mr = mr2.data(); s.mr_host = mr2.data();
        expect_throw([&]{ (void)awns::FusedPlan<256, false>::make(s); }, "fused mask slot collision nk=129 > km+1=128");
    }
    std::printf("  PASS: all negative Plan / FusedPlan tests rejected invalid configs.\n");
}

// ---- 2. GPU 0-ULP Exactness Test Case Runner ----
struct TestCase {
    std::string name;
    int W;
    int win;
    bool is_ring9;
    int km;
    int vld;
    int wgt;
    std::vector<int> positions;
    bool edge_values = false;
    bool check_host_emul = false;
};

template <int WGT>
void run_gpu_case_wgt(sycl::queue &q, const TestCase &tc, uint64_t seed) {
    const int W = tc.W;
    const int win = tc.win;
    const int vld = tc.vld;
    const int km = tc.km;
    const int k_cap_pos = tc.is_ring9 ? swa9::RING : vld;
    const int pe_mp = awns::wide_pe_mp(W);

    const float scale = 0.0883883476f;
    const float qk_clip = 4.5f;
    const float rel_clip_thr = 2.75f;
    const float eps = 1e-6f;
    const float kv_scale = fz::conv_scale(false);

    const size_t q_n = static_cast<size_t>(W) * NH * HD;
    const size_t qc_n = static_cast<size_t>(NH) * HD;
    const size_t kv_n = static_cast<size_t>(W) * KD;
    const size_t cv_n = static_cast<size_t>(KD) * CONV_W;
    const size_t r_n = static_cast<size_t>(W) * NH * NR;
    const size_t rc_clip_n = static_cast<size_t>(NH) * NR;
    const size_t rb_n = static_cast<size_t>(EXT) * NR;
    const size_t tab_n = static_cast<size_t>(W) * NH * EXT;
    const size_t sink_n = static_cast<size_t>(W) * NH;
    const size_t k_slot_h = static_cast<size_t>(k_cap_pos) * KD;
    const size_t v_slot_h = static_cast<size_t>(vld) * KD;
    const size_t pe_n = 3u * static_cast<size_t>(NH * HD) * static_cast<size_t>(pe_mp);

    Rng rng(seed);
    std::vector<float> hQ_raw(q_n), hQc(qc_n), hKr(kv_n), hVr(kv_n), hKconv(cv_n), hVconv(cv_n);
    std::vector<float> hR(r_n), hRelClip(rc_clip_n), hRelBias(rb_n), hSink(sink_n), hGate(q_n);
    std::vector<float> hStIn(static_cast<size_t>(W) * ST_SLOT_F);

    auto fill_f = [&](std::vector<float> &v, float lo, float hi) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (tc.edge_values) {
                const uint32_t m = rng.u32() % 16u;
                if (m == 0) v[i] = 0.0f;
                else if (m == 1) v[i] = -0.0f;
                else if (m == 2) v[i] = 1e-5f;
                else if (m == 3) v[i] = -1e-5f;
                else if (m == 4) v[i] = 25.0f;
                else if (m == 5) v[i] = -25.0f;
                else v[i] = rng.f32(lo, hi);
            } else {
                v[i] = rng.f32(lo, hi);
            }
        }
    };
    fill_f(hQ_raw, -1.2f, 1.2f);
    fill_f(hQc, 0.5f, 1.5f);
    fill_f(hKr, -1.2f, 1.2f);
    fill_f(hVr, -1.2f, 1.2f);
    fill_f(hKconv, -0.5f, 0.5f);
    fill_f(hVconv, -0.5f, 0.5f);
    fill_f(hR, -1.0f, 1.0f);
    fill_f(hRelClip, 0.5f, 1.5f);
    fill_f(hRelBias, -0.4f, 0.4f);
    fill_f(hSink, -1.5f, 1.5f);
    fill_f(hGate, -2.0f, 2.0f);
    fill_f(hStIn, -1.0f, 1.0f);

    // Pre-existing KV cache (shared init pattern across rows, distinct per-row offset noise)
    std::vector<uint16_t> hK_init(static_cast<size_t>(W) * k_slot_h);
    std::vector<uint16_t> hV_init(static_cast<size_t>(W) * v_slot_h);
    {
        std::vector<uint16_t> baseK(k_slot_h), baseV(v_slot_h);
        for (size_t i = 0; i < k_slot_h; ++i) {
            if (tc.edge_values && (i % 19 == 0)) baseK[i] = (i & 1) ? 0x8000u : 0x0000u; // -0.0h / +0.0h
            else baseK[i] = std::bit_cast<uint16_t>(rng.f16(-1.0f, 1.0f));
        }
        for (size_t i = 0; i < v_slot_h; ++i) {
            if (tc.edge_values && (i % 23 == 0)) baseV[i] = (i & 1) ? 0x8000u : 0x0000u;
            else baseV[i] = std::bit_cast<uint16_t>(rng.f16(-1.0f, 1.0f));
        }
        for (int t = 0; t < W; ++t) {
            std::memcpy(hK_init.data() + static_cast<size_t>(t) * k_slot_h, baseK.data(), k_slot_h * sizeof(uint16_t));
            std::memcpy(hV_init.data() + static_cast<size_t>(t) * v_slot_h, baseV.data(), v_slot_h * sizeof(uint16_t));
            // Give each row slight uniqueness
            hK_init[static_cast<size_t>(t) * k_slot_h + static_cast<size_t>(t * 17) % k_slot_h] = std::bit_cast<uint16_t>(rng.f16(-1.0f, 1.0f));
            hV_init[static_cast<size_t>(t) * v_slot_h + static_cast<size_t>(t * 31) % v_slot_h] = std::bit_cast<uint16_t>(rng.f16(-1.0f, 1.0f));
        }
    }

    // Device buffers
    DevBuf<float> dQ_ref(q, q_n), dQ_raw(q, q_n), dQc(q, qc_n), dKr(q, kv_n), dVr(q, kv_n);
    DevBuf<float> dKconv(q, cv_n), dVconv(q, cv_n), dR(q, r_n), dRc(q, r_n), dRelClip(q, rc_clip_n);
    DevBuf<float> dRelBias(q, rb_n), dTab(q, tab_n), dSink(q, sink_n), dGate(q, q_n);
    DevBuf<float> dStIn(q, static_cast<size_t>(W) * ST_SLOT_F);

    // Guarded output buffers (leading + trailing guard bands)
    const size_t out_g_n = q_n + 2 * GUARD_F;
    const size_t pe_g_n = pe_n + 2 * GUARD_U16;
    const size_t st_stride_g = ST_SLOT_F + 2 * GUARD_F;
    const size_t k_stride_g = k_slot_h + 2 * GUARD_H;
    const size_t v_stride_g = v_slot_h + 2 * GUARD_H;
    static_assert((GUARD_H * 2) % 64 == 0, "guard keeps 32B/64B alignment");

    DevBuf<float> dOut_ref(q, out_g_n), dOut_b1(q, out_g_n), dOut_b2(q, out_g_n), dOut_b2pe(q, out_g_n);
    DevBuf<uint16_t> dPe_ref(q, pe_g_n), dPe_b2pe(q, pe_g_n), dPe_b2pe_noout(q, pe_g_n);
    DevBuf<float> dStOut_ref(q, static_cast<size_t>(W) * st_stride_g);
    DevBuf<float> dStOut_b2(q, static_cast<size_t>(W) * st_stride_g);
    DevBuf<float> dStOut_b2pe(q, static_cast<size_t>(W) * st_stride_g);
    DevBuf<sycl::half> dK_ref(q, static_cast<size_t>(W) * k_stride_g);
    DevBuf<sycl::half> dV_ref(q, static_cast<size_t>(W) * v_stride_g);
    DevBuf<sycl::half> dK_b2(q, static_cast<size_t>(W) * k_stride_g);
    DevBuf<sycl::half> dV_b2(q, static_cast<size_t>(W) * v_stride_g);
    DevBuf<sycl::half> dK_b2pe(q, static_cast<size_t>(W) * k_stride_g);
    DevBuf<sycl::half> dV_b2pe(q, static_cast<size_t>(W) * v_stride_g);
    DevBuf<fz::SeqRow> dMr_ref(q, W), dMr_b2(q, W), dMr_b2pe(q, W), dMr_r9_prep(q, W);

    // Upload inputs
    q.memcpy(dQ_ref.data(), hQ_raw.data(), q_n * sizeof(float));
    q.memcpy(dQ_raw.data(), hQ_raw.data(), q_n * sizeof(float));
    q.memcpy(dQc.data(), hQc.data(), qc_n * sizeof(float));
    q.memcpy(dKr.data(), hKr.data(), kv_n * sizeof(float));
    q.memcpy(dVr.data(), hVr.data(), kv_n * sizeof(float));
    q.memcpy(dKconv.data(), hKconv.data(), cv_n * sizeof(float));
    q.memcpy(dVconv.data(), hVconv.data(), cv_n * sizeof(float));
    q.memcpy(dR.data(), hR.data(), r_n * sizeof(float));
    q.memcpy(dRelClip.data(), hRelClip.data(), rc_clip_n * sizeof(float));
    q.memcpy(dRelBias.data(), hRelBias.data(), rb_n * sizeof(float));
    q.memcpy(dSink.data(), hSink.data(), sink_n * sizeof(float));
    q.memcpy(dGate.data(), hGate.data(), q_n * sizeof(float));
    q.memcpy(dStIn.data(), hStIn.data(), hStIn.size() * sizeof(float));

    // Poison guarded output buffers with canaries (wait before temporary host vector is destroyed!)
    auto poison_f = [&](DevBuf<float> &b) {
        std::vector<float> p(b.size(), std::bit_cast<float>(CANARY_F));
        q.memcpy(b.data(), p.data(), p.size() * sizeof(float)).wait_and_throw();
    };
    auto poison_u16 = [&](DevBuf<uint16_t> &b) {
        std::vector<uint16_t> p(b.size(), CANARY_H);
        q.memcpy(b.data(), p.data(), p.size() * sizeof(uint16_t)).wait_and_throw();
    };
    poison_f(dOut_ref); poison_f(dOut_b1); poison_f(dOut_b2); poison_f(dOut_b2pe);
    poison_u16(dPe_ref); poison_u16(dPe_b2pe); poison_u16(dPe_b2pe_noout);
    poison_f(dStOut_ref); poison_f(dStOut_b2); poison_f(dStOut_b2pe);

    // Fill guarded KV caches
    {
        std::vector<uint16_t> gk(static_cast<size_t>(W) * k_stride_g, CANARY_H);
        std::vector<uint16_t> gv(static_cast<size_t>(W) * v_stride_g, CANARY_H);
        for (int t = 0; t < W; ++t) {
            std::memcpy(gk.data() + static_cast<size_t>(t) * k_stride_g + GUARD_H,
                        hK_init.data() + static_cast<size_t>(t) * k_slot_h, k_slot_h * sizeof(uint16_t));
            std::memcpy(gv.data() + static_cast<size_t>(t) * v_stride_g + GUARD_H,
                        hV_init.data() + static_cast<size_t>(t) * v_slot_h, v_slot_h * sizeof(uint16_t));
        }
        q.memcpy(dK_ref.data(), gk.data(), gk.size() * sizeof(uint16_t));
        q.memcpy(dV_ref.data(), gv.data(), gv.size() * sizeof(uint16_t));
        q.memcpy(dK_b2.data(), gk.data(), gk.size() * sizeof(uint16_t));
        q.memcpy(dV_b2.data(), gv.data(), gv.size() * sizeof(uint16_t));
        q.memcpy(dK_b2pe.data(), gk.data(), gk.size() * sizeof(uint16_t));
        q.memcpy(dV_b2pe.data(), gv.data(), gv.size() * sizeof(uint16_t));
        q.wait_and_throw();
    }

    std::vector<fz::SeqRow> mr_ref(W), mr_b2(W), mr_b2pe(W), mr_r9_prep(W);
    int pmax = 0;
    for (int t = 0; t < W; ++t) {
        const int p = tc.positions[static_cast<size_t>(t)];
        pmax = std::max(pmax, p);
        mr_ref[t].st_in = dStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr_ref[t].st_out = dStOut_ref.data() + static_cast<size_t>(t) * st_stride_g + GUARD_F;
        mr_ref[t].Kc = dK_ref.data() + static_cast<size_t>(t) * k_stride_g + GUARD_H;
        mr_ref[t].Vc = dV_ref.data() + static_cast<size_t>(t) * v_stride_g + GUARD_H;
        mr_ref[t].pos = p;

        mr_r9_prep[t] = mr_ref[t];
        mr_r9_prep[t].pos = swa9::ring_slot_mod9(p);

        mr_b2[t].st_in = dStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr_b2[t].st_out = dStOut_b2.data() + static_cast<size_t>(t) * st_stride_g + GUARD_F;
        mr_b2[t].Kc = dK_b2.data() + static_cast<size_t>(t) * k_stride_g + GUARD_H;
        mr_b2[t].Vc = dV_b2.data() + static_cast<size_t>(t) * v_stride_g + GUARD_H;
        mr_b2[t].pos = p;

        mr_b2pe[t].st_in = dStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
        mr_b2pe[t].st_out = dStOut_b2pe.data() + static_cast<size_t>(t) * st_stride_g + GUARD_F;
        mr_b2pe[t].Kc = dK_b2pe.data() + static_cast<size_t>(t) * k_stride_g + GUARD_H;
        mr_b2pe[t].Vc = dV_b2pe.data() + static_cast<size_t>(t) * v_stride_g + GUARD_H;
        mr_b2pe[t].pos = p;
    }
    q.memcpy(dMr_ref.data(), mr_ref.data(), W * sizeof(fz::SeqRow));
    q.memcpy(dMr_r9_prep.data(), mr_r9_prep.data(), W * sizeof(fz::SeqRow));
    q.memcpy(dMr_b2.data(), mr_b2.data(), W * sizeof(fz::SeqRow));
    q.memcpy(dMr_b2pe.data(), mr_b2pe.data(), W * sizeof(fz::SeqRow));
    q.wait_and_throw();

    // ---- Run Oracle: Incumbent Prep + Incumbent Attn + xdw::split ----
    const int tab_live = bias_live_dist(EXT, pmax);
    if (W >= awp::M_MIN) {
        awp::Spec sp{};
        sp.ntok = W; sp.nh = NH; sp.nkvh = NKVH; sp.hd = HD; sp.nr = NR; sp.ext = EXT; sp.tab_live = tab_live;
        sp.k_cap_pos = k_cap_pos; sp.vld = vld; sp.km = km; sp.full = false; sp.is_ring9 = tc.is_ring9;
        sp.qk_clip = qk_clip; sp.rel_clip_thr = rel_clip_thr; sp.eps = eps; sp.kv_scale = kv_scale;
        sp.Q = dQ_ref.data(); sp.q_clip = dQc.data(); sp.Kr = dKr.data(); sp.Vr = dVr.data();
        sp.k_conv = dKconv.data(); sp.v_conv = dVconv.data();
        sp.R = dR.data(); sp.Rc = dRc.data(); sp.rel_clip = dRelClip.data(); sp.rel_bias = dRelBias.data(); sp.tab = dTab.data();
        sp.mr = dMr_ref.data(); sp.mr_host = mr_ref.data(); sp.mr_count = W;
        sp.q_floats = q_n; sp.q_clip_floats = qc_n; sp.kr_floats = kv_n; sp.vr_floats = kv_n;
        sp.k_conv_floats = cv_n; sp.v_conv_floats = cv_n; sp.r_floats = r_n; sp.rc_floats = r_n;
        sp.rel_clip_floats = rc_clip_n; sp.rel_bias_floats = rb_n; sp.tab_floats = tab_n;
        sp.st_slot_floats = ST_SLOT_F; sp.k_slot_halves = k_slot_h; sp.v_slot_halves = v_slot_h;
        awp::launch_wide_prep_tr16_s2(q, awp::Plan::make(sp)).wait_and_throw();
    } else {
        fz::PrepArgs pa{};
        pa.ntok = W; pa.pos0 = 0; pa.nh = NH; pa.nkvh = NKVH; pa.hd = HD; pa.nr = NR; pa.ext = EXT;
        pa.full = false; pa.Q = dQ_ref.data(); pa.q_clip = dQc.data(); pa.qk_clip = qk_clip;
        pa.Kr = dKr.data(); pa.Vr = dVr.data(); pa.k_conv = dKconv.data(); pa.v_conv = dVconv.data();
        pa.vld = vld; pa.km = tc.is_ring9 ? 0x7fffffff : km;
        pa.eps = eps; pa.kv_scale = kv_scale;
        pa.R = dR.data(); pa.Rc = dRc.data(); pa.rel_clip = dRelClip.data(); pa.rel_clip_thr = rel_clip_thr;
        pa.rel_bias = dRelBias.data(); pa.tab = dTab.data(); pa.tab_live = tab_live;
        pa.mr = tc.is_ring9 ? dMr_r9_prep.data() : dMr_ref.data();
        apo::attn_prep_tiles<8, true>(q, pa, 2, true).wait_and_throw();
    }

    // Incumbent Attn
    if (tc.is_ring9 || W >= 16) {
        awnw::Input in{};
        in.Q = dQ_ref.data(); in.tab = dTab.data(); in.sink = dSink.data(); in.gate = dGate.data();
        in.out = dOut_ref.data() + GUARD_F; in.mr = dMr_ref.data(); in.mr_host = mr_ref.data();
        in.vld = vld; in.ntok = W; in.nh = NH; in.nkvh = NKVH; in.hd = HD; in.ext = EXT; in.win = win;
        in.scale = scale; in.km = km; in.is_ring9 = tc.is_ring9; in.skip = true;
        in.q_floats = q_n; in.tab_floats = tab_n; in.sink_floats = sink_n; in.gate_floats = q_n; in.out_floats = q_n;
        in.mr_count = W; in.k_slot_halves = k_slot_h; in.v_slot_halves = v_slot_h; in.st_slot_floats = ST_SLOT_F;
        awnw::launch_wide_attn_win_norm(q, awnw::Plan::make(in)).wait_and_throw();
    } else {
        fz::attn_win_fused<3, 3, 1>(q, dQ_ref.data(), nullptr, dTab.data(), nullptr, vld,
                                    dSink.data(), dGate.data(), 0, W, NH, NKVH, HD, EXT, win,
                                    scale, km, dOut_ref.data() + GUARD_F, 0, dMr_ref.data(), true).wait_and_throw();
    }

    // Incumbent xdw::split
    xdw::split(q, pe_mp, dOut_ref.data() + GUARD_F, NH * HD, W, NH * HD, dPe_ref.data() + GUARD_U16).wait_and_throw();

    // ---- Arm 1 (#61B-1): launch_short<WGT> (only WGT in {128,256,512} or 1024) ----
    {
        awns::Input in{};
        in.Q = dQ_ref.data(); in.tab = dTab.data(); in.sink = dSink.data(); in.gate = dGate.data();
        in.out = dOut_b1.data() + GUARD_F; in.mr = dMr_ref.data(); in.mr_host = mr_ref.data();
        in.vld = vld; in.ntok = W; in.nh = NH; in.nkvh = NKVH; in.hd = HD; in.ext = EXT; in.win = win;
        in.scale = scale; in.km = km; in.is_ring9 = tc.is_ring9; in.skip = true;
        in.q_floats = q_n; in.tab_floats = tab_n; in.sink_floats = sink_n; in.gate_floats = q_n; in.out_floats = q_n;
        in.mr_count = W; in.k_slot_halves = k_slot_h; in.v_slot_halves = v_slot_h; in.st_slot_floats = ST_SLOT_F;
        awns::launch_short<WGT>(q, awns::ShortPlan<WGT>::make(in)).wait_and_throw();
    }

    // ---- Arm 2 (#61B-2): launch_fused<WGT, false> ----
    {
        awns::FusedInput s{};
        s.ntok = W; s.nh = NH; s.nkvh = NKVH; s.hd = HD; s.nr = NR; s.ext = EXT; s.win = win;
        s.k_cap_pos = k_cap_pos; s.vld = vld; s.km = km; s.is_ring9 = tc.is_ring9; s.skip = true;
        s.scale = scale; s.qk_clip = qk_clip; s.rel_clip_thr = rel_clip_thr; s.eps = eps; s.kv_scale = kv_scale;
        s.Q = dQ_raw.data(); s.q_clip = dQc.data(); s.Kr = dKr.data(); s.Vr = dVr.data();
        s.k_conv = dKconv.data(); s.v_conv = dVconv.data(); s.R = dR.data(); s.rel_clip = dRelClip.data();
        s.rel_bias = dRelBias.data(); s.sink = dSink.data(); s.gate = dGate.data();
        s.out = dOut_b2.data() + GUARD_F;
        s.mr = dMr_b2.data(); s.mr_host = mr_b2.data();
        s.q_floats = q_n; s.q_clip_floats = qc_n; s.kr_floats = kv_n; s.vr_floats = kv_n;
        s.k_conv_floats = cv_n; s.v_conv_floats = cv_n; s.r_floats = r_n; s.rel_clip_floats = rc_clip_n;
        s.rel_bias_floats = rb_n; s.sink_floats = sink_n; s.gate_floats = q_n; s.out_floats = q_n;
        s.mr_count = W; s.st_slot_floats = ST_SLOT_F; s.k_slot_halves = k_slot_h; s.v_slot_halves = v_slot_h;
        awns::launch_fused<WGT, false>(q, awns::FusedPlan<WGT, false>::make(s)).wait_and_throw();
    }

    // ---- Arm 3 (#61B-2 + B2-PE): launch_fused<WGT, true> (both with out and out=nullptr) ----
    {
        awns::FusedInput s{};
        s.ntok = W; s.nh = NH; s.nkvh = NKVH; s.hd = HD; s.nr = NR; s.ext = EXT; s.win = win;
        s.k_cap_pos = k_cap_pos; s.vld = vld; s.km = km; s.is_ring9 = tc.is_ring9; s.skip = true;
        s.scale = scale; s.qk_clip = qk_clip; s.rel_clip_thr = rel_clip_thr; s.eps = eps; s.kv_scale = kv_scale;
        s.Q = dQ_raw.data(); s.q_clip = dQc.data(); s.Kr = dKr.data(); s.Vr = dVr.data();
        s.k_conv = dKconv.data(); s.v_conv = dVconv.data(); s.R = dR.data(); s.rel_clip = dRelClip.data();
        s.rel_bias = dRelBias.data(); s.sink = dSink.data(); s.gate = dGate.data();
        s.out = dOut_b2pe.data() + GUARD_F;
        s.pe_out = dPe_b2pe.data() + GUARD_U16; s.pe_mp = pe_mp; s.pe_u16_cap = pe_n;
        s.mr = dMr_b2pe.data(); s.mr_host = mr_b2pe.data();
        s.q_floats = q_n; s.q_clip_floats = qc_n; s.kr_floats = kv_n; s.vr_floats = kv_n;
        s.k_conv_floats = cv_n; s.v_conv_floats = cv_n; s.r_floats = r_n; s.rel_clip_floats = rc_clip_n;
        s.rel_bias_floats = rb_n; s.sink_floats = sink_n; s.gate_floats = q_n; s.out_floats = q_n;
        s.mr_count = W; s.st_slot_floats = ST_SLOT_F; s.k_slot_halves = k_slot_h; s.v_slot_halves = v_slot_h;
        awns::launch_fused<WGT, true>(q, awns::FusedPlan<WGT, true>::make(s)).wait_and_throw();

        // Also verify PE-only (out == nullptr) writes identical pe_out
        s.out = nullptr; s.out_floats = 0;
        s.pe_out = dPe_b2pe_noout.data() + GUARD_U16;
        awns::launch_fused<WGT, true>(q, awns::FusedPlan<WGT, true>::make(s)).wait_and_throw();
    }

    // ---- Readback & strict 0-ULP + guard verification ----
    std::vector<float> hOut_ref(out_g_n), hOut_b1(out_g_n), hOut_b2(out_g_n), hOut_b2pe(out_g_n);
    std::vector<uint16_t> hPe_ref(pe_g_n), hPe_b2pe(pe_g_n), hPe_b2pe_noout(pe_g_n);
    std::vector<float> hSt_ref(W * st_stride_g), hSt_b2(W * st_stride_g), hSt_b2pe(W * st_stride_g);
    std::vector<uint16_t> hK_ref(W * k_stride_g), hV_ref(W * v_stride_g);
    std::vector<uint16_t> hK_b2(W * k_stride_g), hV_b2(W * v_stride_g);
    std::vector<uint16_t> hK_b2pe(W * k_stride_g), hV_b2pe(W * v_stride_g);

    q.memcpy(hOut_ref.data(), dOut_ref.data(), out_g_n * sizeof(float));
    q.memcpy(hOut_b1.data(), dOut_b1.data(), out_g_n * sizeof(float));
    q.memcpy(hOut_b2.data(), dOut_b2.data(), out_g_n * sizeof(float));
    q.memcpy(hOut_b2pe.data(), dOut_b2pe.data(), out_g_n * sizeof(float));
    q.memcpy(hPe_ref.data(), dPe_ref.data(), pe_g_n * sizeof(uint16_t));
    q.memcpy(hPe_b2pe.data(), dPe_b2pe.data(), pe_g_n * sizeof(uint16_t));
    q.memcpy(hPe_b2pe_noout.data(), dPe_b2pe_noout.data(), pe_g_n * sizeof(uint16_t));
    q.memcpy(hSt_ref.data(), dStOut_ref.data(), hSt_ref.size() * sizeof(float));
    q.memcpy(hSt_b2.data(), dStOut_b2.data(), hSt_b2.size() * sizeof(float));
    q.memcpy(hSt_b2pe.data(), dStOut_b2pe.data(), hSt_b2pe.size() * sizeof(float));
    q.memcpy(hK_ref.data(), dK_ref.data(), hK_ref.size() * sizeof(uint16_t));
    q.memcpy(hV_ref.data(), dV_ref.data(), hV_ref.size() * sizeof(uint16_t));
    q.memcpy(hK_b2.data(), dK_b2.data(), hK_b2.size() * sizeof(uint16_t));
    q.memcpy(hV_b2.data(), dV_b2.data(), hV_b2.size() * sizeof(uint16_t));
    q.memcpy(hK_b2pe.data(), dK_b2pe.data(), hK_b2pe.size() * sizeof(uint16_t));
    q.memcpy(hV_b2pe.data(), dV_b2pe.data(), hV_b2pe.size() * sizeof(uint16_t));
    q.wait_and_throw();

    check_guard_f32(hOut_ref, GUARD_F, tc.name + " Out_ref");
    check_guard_f32(hOut_b1, GUARD_F, tc.name + " Out_b1");
    check_guard_f32(hOut_b2, GUARD_F, tc.name + " Out_b2");
    check_guard_f32(hOut_b2pe, GUARD_F, tc.name + " Out_b2pe");
    check_guard_u16(hPe_ref, GUARD_U16, tc.name + " Pe_ref");
    check_guard_u16(hPe_b2pe, GUARD_U16, tc.name + " Pe_b2pe");
    check_guard_u16(hPe_b2pe_noout, GUARD_U16, tc.name + " Pe_b2pe_noout");

    compare_f32_exact(hOut_ref, hOut_b1, GUARD_F, q_n, tc.name + " #61B-1 att");
    compare_f32_exact(hOut_ref, hOut_b2, GUARD_F, q_n, tc.name + " #61B-2 att");
    compare_f32_exact(hOut_ref, hOut_b2pe, GUARD_F, q_n, tc.name + " #61B-2+PE att");
    compare_u16_exact(hPe_ref, hPe_b2pe, GUARD_U16, pe_n, tc.name + " #61B-2+PE pe_out");
    compare_u16_exact(hPe_ref, hPe_b2pe_noout, GUARD_U16, pe_n, tc.name + " #61B-2+PE(no_out) pe_out");

    for (int t = 0; t < W; ++t) {
        // Check st_out KV slice [0..6143] AND untouched FFN suffix [6144..19967] AND guard bands!
        const size_t soff = static_cast<size_t>(t) * st_stride_g;
        for (size_t g = 0; g < GUARD_F; ++g) {
            require_true(std::bit_cast<uint32_t>(hSt_b2[soff + g]) == CANARY_F, tc.name + " st_b2 lead guard");
            require_true(std::bit_cast<uint32_t>(hSt_b2[soff + GUARD_F + ST_SLOT_F + g]) == CANARY_F, tc.name + " st_b2 trail guard");
        }
        compare_f32_exact(hSt_ref, hSt_b2, soff + GUARD_F, ST_SLOT_F, tc.name + " #61B-2 st_out");
        compare_f32_exact(hSt_ref, hSt_b2pe, soff + GUARD_F, ST_SLOT_F, tc.name + " #61B-2+PE st_out");

        const size_t koff = static_cast<size_t>(t) * k_stride_g;
        const size_t voff = static_cast<size_t>(t) * v_stride_g;
        for (size_t g = 0; g < GUARD_H; ++g) {
            require_true(hK_b2[koff + g] == CANARY_H && hK_b2[koff + GUARD_H + k_slot_h + g] == CANARY_H, tc.name + " K_b2 guard");
            require_true(hV_b2[voff + g] == CANARY_H && hV_b2[voff + GUARD_H + v_slot_h + g] == CANARY_H, tc.name + " V_b2 guard");
        }
        compare_u16_exact(hK_ref, hK_b2, koff + GUARD_H, k_slot_h, tc.name + " #61B-2 Kc");
        compare_u16_exact(hV_ref, hV_b2, voff + GUARD_H, v_slot_h, tc.name + " #61B-2 Vc");
        compare_u16_exact(hK_ref, hK_b2pe, koff + GUARD_H, k_slot_h, tc.name + " #61B-2+PE Kc");
        compare_u16_exact(hV_ref, hV_b2pe, voff + GUARD_H, v_slot_h, tc.name + " #61B-2+PE Vc");
    }

    // Optional host emulation check
    if (tc.check_host_emul) {
        std::vector<float> hOut_em(q_n, 0.0f);
        std::vector<uint16_t> hPe_em(pe_n, 0);
        std::vector<float> hSt_em(static_cast<size_t>(W) * ST_SLOT_F, std::bit_cast<float>(CANARY_F));
        std::vector<void *> allocs;
        auto a32 = [&](size_t nh) -> sycl::half * {
            void *p = nullptr;
            if (posix_memalign(&p, 64, nh * sizeof(sycl::half)) != 0 || !p) throw std::bad_alloc();
            allocs.push_back(p);
            return static_cast<sycl::half *>(p);
        };
        struct Cln { std::vector<void *> &v; ~Cln() { for (void *p : v) std::free(p); } } cln{allocs};
        std::vector<fz::SeqRow> mr_em(W);
        for (int t = 0; t < W; ++t) {
            mr_em[t].Kc = a32(k_slot_h);
            mr_em[t].Vc = a32(v_slot_h);
            std::memcpy(mr_em[t].Kc, hK_init.data() + static_cast<size_t>(t) * k_slot_h, k_slot_h * sizeof(uint16_t));
            std::memcpy(mr_em[t].Vc, hV_init.data() + static_cast<size_t>(t) * v_slot_h, v_slot_h * sizeof(uint16_t));
            mr_em[t].st_in = hStIn.data() + static_cast<size_t>(t) * ST_SLOT_F;
            mr_em[t].st_out = hSt_em.data() + static_cast<size_t>(t) * ST_SLOT_F;
            mr_em[t].pos = tc.positions[static_cast<size_t>(t)];
        }
        awns::FusedInput s{};
        s.ntok = W; s.nh = NH; s.nkvh = NKVH; s.hd = HD; s.nr = NR; s.ext = EXT; s.win = win;
        s.k_cap_pos = k_cap_pos; s.vld = vld; s.km = km; s.is_ring9 = tc.is_ring9; s.skip = true;
        s.scale = scale; s.qk_clip = qk_clip; s.rel_clip_thr = rel_clip_thr; s.eps = eps; s.kv_scale = kv_scale;
        s.Q = hQ_raw.data(); s.q_clip = hQc.data(); s.Kr = hKr.data(); s.Vr = hVr.data();
        s.k_conv = hKconv.data(); s.v_conv = hVconv.data(); s.R = hR.data(); s.rel_clip = hRelClip.data();
        s.rel_bias = hRelBias.data(); s.sink = hSink.data(); s.gate = hGate.data();
        s.out = hOut_em.data(); s.pe_out = hPe_em.data(); s.pe_mp = pe_mp; s.pe_u16_cap = pe_n;
        s.mr = mr_em.data(); s.mr_host = mr_em.data();
        s.q_floats = q_n; s.q_clip_floats = qc_n; s.kr_floats = kv_n; s.vr_floats = kv_n;
        s.k_conv_floats = cv_n; s.v_conv_floats = cv_n; s.r_floats = r_n; s.rel_clip_floats = rc_clip_n;
        s.rel_bias_floats = rb_n; s.sink_floats = sink_n; s.gate_floats = q_n; s.out_floats = q_n;
        s.mr_count = W; s.st_slot_floats = ST_SLOT_F; s.k_slot_halves = k_slot_h; s.v_slot_halves = v_slot_h;
        awns::host::emulate_fused<WGT, true>(awns::FusedPlan<WGT, true>::make(s));

        // Check K, V, st_out bit-exact vs GPU! (sqrt/div/FMA are IEEE exact; exp can differ by <=2 ULP on host libm vs GPU)
        for (int t = 0; t < W; ++t) {
            const size_t soff = static_cast<size_t>(t) * st_stride_g + GUARD_F;
            for (size_t i = 0; i < ST_SLOT_F; ++i)
                require_true(std::bit_cast<uint32_t>(hSt_em[t * ST_SLOT_F + i]) == std::bit_cast<uint32_t>(hSt_b2[soff + i]),
                             tc.name + " host emul st_out mismatch");
            const uint16_t *k_em = reinterpret_cast<const uint16_t *>(mr_em[t].Kc);
            const uint16_t *v_em = reinterpret_cast<const uint16_t *>(mr_em[t].Vc);
            const size_t koff = static_cast<size_t>(t) * k_stride_g + GUARD_H;
            const size_t voff = static_cast<size_t>(t) * v_stride_g + GUARD_H;
            for (size_t i = 0; i < k_slot_h; ++i)
                require_true(k_em[i] == hK_b2[koff + i], tc.name + " host emul Kc mismatch");
            for (size_t i = 0; i < v_slot_h; ++i)
                require_true(v_em[i] == hV_b2[voff + i], tc.name + " host emul Vc mismatch");
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < q_n; ++i) max_diff = std::max(max_diff, std::fabs(hOut_em[i] - hOut_b2[GUARD_F + i]));
        require_true(max_diff < 1e-5f, tc.name + " host emul att max_diff=" + std::to_string(max_diff));
    }
}

void run_gpu_case(sycl::queue &q, const TestCase &tc, uint64_t seed) {
    switch (tc.wgt) {
    case 128:  run_gpu_case_wgt<128>(q, tc, seed); break;
    case 256:  run_gpu_case_wgt<256>(q, tc, seed); break;
    case 512:  run_gpu_case_wgt<512>(q, tc, seed); break;
    case 1024: run_gpu_case_wgt<1024>(q, tc, seed); break;
    default: throw std::invalid_argument("bad wgt");
    }
}

template <class KernelT>
void check_kernel_spill(const sycl::device &dev, const sycl::context &ctx, const char *name) {
    auto bid = sycl::get_kernel_id<KernelT>();
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx, {dev}, {bid});
    auto k = bundle.get_kernel(bid);
    size_t spill = 0;
    if (dev.has(sycl::aspect::ext_intel_spill_memory_size))
        spill = k.template get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(dev);
    std::printf("  %-44s | spill = %zu B\n", name, spill);
    require_true(spill == 0u, std::string(name) + " has non-zero spill: " + std::to_string(spill));
}

} // namespace

int main() {
    try {
#ifdef INK_NO_FMA
        const char *mode = "NO_FMA";
#else
        const char *mode = "FMA";
#endif
        std::printf("=== Win 61B Unit Test Suite (%s) ===\n", mode);
        run_negative_plan_tests();

        const char *aff = std::getenv("ZE_AFFINITY_MASK");
        require_true(aff && std::strcmp(aff, "2") == 0, "MUST run with ZE_AFFINITY_MASK=2 (Card 2 only!)");
        Device d(0);
        std::printf("[2/4] Device (ZE_AFFINITY_MASK=%s): %s\n", aff, d.dev.get_info<sycl::info::device::name>().c_str());

        std::printf("[3/4] Querying SYCL spill_memory_size for all 11 kernels...\n");
        check_kernel_spill<awns::WideAttnWinShortK<128, false, false>>(d.dev, d.q.get_context(), "WideAttnWinShortK<128,  false, false>");
        check_kernel_spill<awns::WideAttnWinShortK<256, false, false>>(d.dev, d.q.get_context(), "WideAttnWinShortK<256,  false, false>");
        check_kernel_spill<awns::WideAttnWinShortK<512, false, false>>(d.dev, d.q.get_context(), "WideAttnWinShortK<512,  false, false>");
        check_kernel_spill<awns::WideAttnWinShortK<128, true,  false>>(d.dev, d.q.get_context(), "WideAttnWinShortK<128,  true,  false>");
        check_kernel_spill<awns::WideAttnWinShortK<256, true,  false>>(d.dev, d.q.get_context(), "WideAttnWinShortK<256,  true,  false>");
        check_kernel_spill<awns::WideAttnWinShortK<512, true,  false>>(d.dev, d.q.get_context(), "WideAttnWinShortK<512,  true,  false>");
        check_kernel_spill<awns::WideAttnWinShortK<1024, true, false>>(d.dev, d.q.get_context(), "WideAttnWinShortK<1024, true,  false>");
        check_kernel_spill<awns::WideAttnWinShortK<128, true,  true >>(d.dev, d.q.get_context(), "WideAttnWinShortK<128,  true,  true >");
        check_kernel_spill<awns::WideAttnWinShortK<256, true,  true >>(d.dev, d.q.get_context(), "WideAttnWinShortK<256,  true,  true >");
        check_kernel_spill<awns::WideAttnWinShortK<512, true,  true >>(d.dev, d.q.get_context(), "WideAttnWinShortK<512,  true,  true >");
        check_kernel_spill<awns::WideAttnWinShortK<1024, true, true >>(d.dev, d.q.get_context(), "WideAttnWinShortK<1024, true,  true >");

        std::printf("[4/4] Running strict 0-ULP GPU bit-exactness matrix...\n");
        std::vector<TestCase> cases;

        auto make_uniform_pos = [](int W, int base, int span) {
            std::vector<int> v(W);
            for (int t = 0; t < W; ++t) v[t] = base + (span > 0 ? (t * 7) % span : 0);
            return v;
        };

        // Core grid: W in {9, 16, 20, 31, 32} x key counts {40, 110, 128, 129, 256, 512, 1024} x {ring9, mask}
        for (bool is_r9 : {true, false}) {
            const int km = is_r9 ? 0 : 2047;
            const int vld = is_r9 ? swa9::RING : 2048;
            const std::string ring_s = is_r9 ? "ring9" : "mask2048";

            for (int W : {9, 16, 20, 31, 32}) {
                // nk = 40 (WGT=128)
                cases.push_back({"W" + std::to_string(W) + "_" + ring_s + "_nk40", W, 1024, is_r9, km, vld, 128,
                                 make_uniform_pos(W, 25, 15), false, (W == 16 && is_r9)});
                // nk = 110 (WGT=128)
                cases.push_back({"W" + std::to_string(W) + "_" + ring_s + "_nk110", W, 1024, is_r9, km, vld, 128,
                                 make_uniform_pos(W, 80, 30), false, false});
                // nk = 128 exact boundary p=127 (full 128-key block containing p!)
                {
                    auto p = make_uniform_pos(W, 110, 18);
                    p[0] = 0; p[1] = 15; p[2] = 16; p[3] = 127; // exercises p=0, (p&15)==15, (p&127)==127!
                    cases.push_back({"W" + std::to_string(W) + "_" + ring_s + "_nk128_bnd", W, 1024, is_r9, km, vld, 128, p, false, false});
                }
                // nk = 129 (WGT=256)
                {
                    auto p = make_uniform_pos(W, 115, 14);
                    p[W - 1] = 128; // nk = 129
                    cases.push_back({"W" + std::to_string(W) + "_" + ring_s + "_nk129", W, 1024, is_r9, km, vld, 256, p, false, false});
                }
                // nk = 256 (WGT=256, includes p=255)
                {
                    auto p = make_uniform_pos(W, 200, 56);
                    p[0] = 255; p[1] = 127; p[2] = 128;
                    cases.push_back({"W" + std::to_string(W) + "_" + ring_s + "_nk256", W, 1024, is_r9, km, vld, 256, p, false, (W == 32 && !is_r9)});
                }
                // nk = 512 (WGT=512, includes p=511)
                {
                    auto p = make_uniform_pos(W, 420, 92);
                    p[0] = 511; p[1] = 255; p[2] = 256;
                    cases.push_back({"W" + std::to_string(W) + "_" + ring_s + "_nk512", W, 1024, is_r9, km, vld, 512, p, false, false});
                }
                // nk = 1024 (WGT=1024, ring wrap across 1152 and 2048!)
                {
                    std::vector<int> p(W);
                    const int wrap_vals[] = {0, 15, 127, 511, 1023, 1024, 1151, 1152, 1153, 1279, 2047, 2048, 2303, 2304, 2400};
                    for (int t = 0; t < W; ++t) p[t] = wrap_vals[t % 15];
                    cases.push_back({"W" + std::to_string(W) + "_" + ring_s + "_nk1024_wrap", W, 1024, is_r9, km, vld, 1024, p, false, false});
                }
            }

            // Ring-wrap with small window win=128 on WGT=128 (nb = 2!) and win=256 on WGT=256 (nb = 3!)
            {
                std::vector<int> p(32);
                const int wvals[] = {1151, 1152, 1153, 1200, 1279, 1280, 2047, 2048, 2049, 2303, 2304, 2305};
                for (int t = 0; t < 32; ++t) p[t] = wvals[t % 12];
                cases.push_back({"W32_" + ring_s + "_win128_wrap_nb2", 32, 128, is_r9, km, vld, 128, p, false, false});
                cases.push_back({"W32_" + ring_s + "_win256_wrap_nb3", 32, 256, is_r9, km, vld, 256, p, false, false});
            }

            // Edge FP values (signed zero ±0.0f, ±0.0h, large/small)
            {
                std::vector<int> p(16);
                for (int t = 0; t < 16; ++t) p[t] = (t == 0) ? 0 : (t == 1 ? 15 : (t == 2 ? 127 : 30 + t * 5));
                cases.push_back({"W16_" + ring_s + "_edge_fp_wgt128", 16, 1024, is_r9, km, vld, 128, p, true, true});
            }
            {
                std::vector<int> p(32);
                for (int t = 0; t < 32; ++t) p[t] = 1140 + t * 3;
                cases.push_back({"W32_" + ring_s + "_edge_fp_wgt1024", 32, 1024, is_r9, km, vld, 1024, p, true, false});
            }
        }

        // Tight mask ring (km = 1023, vld = 1024)
        {
            std::vector<int> p(32);
            for (int t = 0; t < 32; ++t) p[t] = 1015 + t; // wraps across 1024!
            cases.push_back({"W32_mask1024_nk1024_wrap", 32, 1024, false, 1023, 1024, 1024, p, false, false});
        }

        uint64_t seed = 0x61B00001ull;
        for (size_t i = 0; i < cases.size(); ++i) {
            run_gpu_case(d.q, cases[i], seed + i * 97u);
            std::printf("  [%2zu/%2zu] PASS 0-ULP: %s\n", i + 1, cases.size(), cases[i].name.c_str());
        }

        std::printf("\nALL %zu GPU 0-ULP CASES + NEGATIVE PLANS + 0-SPILL CHECKS PASSED (%s)!\n", cases.size(), mode);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
