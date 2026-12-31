// Track 2 committed Card-0 GPU regression test for GqaSplitKPartEsimd256SlmKernel
// via the production launcher b70::launch_gqa_splitk_if_applicable<false>.
//
// Decoupled: includes ONLY kernels/attention/xe2_gqa_splitk.hpp plus standard/SYCL headers.
// Build:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Iarcane/include -Iarcane/include/runtime -Iarcane/include/kernels/attention arcane/tests/test_gqa_splitk_esimd256_gpu.cpp -o /tmp/w_bugfix_q35/test_gqa_splitk_esimd256_gpu

#include "kernels/attention/xe2_gqa_splitk.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct Stats {
    size_t checks = 0, failures = 0;
    void expect(bool ok, const std::string& msg) {
        ++checks;
        if (!ok) {
            if (failures < 40) std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
            ++failures;
        }
    }
};

constexpr int HD = 256;

void fill_data(std::vector<sycl::half>& k, std::vector<sycl::half>& v, std::vector<float>& qv, uint32_t seed) {
    for (size_t i = 0; i < k.size(); ++i) {
        const float x = static_cast<float>((i + seed) % 97u) * 0.13f;
        const float y = static_cast<float>((i + seed * 3u) % 89u) * 0.17f;
        k[i] = sycl::half(0.05f * std::sin(x));
        v[i] = sycl::half(0.05f * std::cos(y));
    }
    for (size_t i = 0; i < qv.size(); ++i) {
        const float z = static_cast<float>((i + seed * 7u) % 67u) * 0.21f;
        qv[i] = 0.25f * std::sin(z);
    }
}

std::vector<float> run_splitk(
    sycl::queue& q, const float* dq, const sycl::half* dk, const sycl::half* dv,
    float* dscr, size_t cap, float* dout,
    int M, int pos0, int H, int KVH, float scale, int swa, bool esimd, Stats& st, const char* tag,
    bool dpas = false) {
    const size_t n = size_t(M) * H * HD;
    // Use +Inf sentinel (not NaN) so unwritten expected-NaN lanes cannot pass falsely!
    std::vector<float> sentinel(n, std::numeric_limits<float>::infinity());
    q.memcpy(dout, sentinel.data(), n * sizeof(float)).wait_and_throw();
    const bool ok = b70::launch_gqa_splitk_if_applicable<false>(
        q, dq, dk, dv, nullptr, nullptr, nullptr, nullptr,
        dout, M, pos0, H, KVH, HD, scale, swa, dscr, cap, true, nullptr, esimd, dpas);
    st.expect(ok, std::string("launch_gqa_splitk_if_applicable returned false: ") + tag);
    q.wait_and_throw();
    std::vector<float> out(n);
    q.memcpy(out.data(), dout, n * sizeof(float)).wait_and_throw();
    return out;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

// Fail-closed max_abs_diff: returns +Inf if ANY operand is non-finite.
double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return std::numeric_limits<double>::infinity();
        m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    }
    return m;
}

void run_adversarial_cancellation(sycl::queue& q, Stats& st, int H, int KVH, const char* gname) {
    // Proves ESIMD tree reduction (not silent V0 fallback) actually executed for BOTH GQA=4 and GQA=8.
    constexpr int P = 255;
    constexpr size_t FULL_CAP = 8u * 1024u * 1024u / sizeof(float);
    std::vector<float> aq(size_t(H) * HD, 0.0f);
    std::vector<sycl::half> ak(size_t(256) * KVH * HD, sycl::half(0.0f));
    std::vector<sycl::half> av(size_t(256) * KVH * HD, sycl::half(0.25f));
    for (int h = 0; h < H; ++h) {
        aq[h * HD + 0] = std::ldexp(1.0f, 30);
        aq[h * HD + 1] = 16.0f;
        aq[h * HD + 128] = -std::ldexp(1.0f, 30);
    }
    for (int t = 0; t < 256; ++t) {
        for (int kv = 0; kv < KVH; ++kv) {
            if (t == 0) {
                ak[(t * KVH + kv) * HD + 0] = sycl::half(1.0f);
                ak[(t * KVH + kv) * HD + 1] = sycl::half(1.0f);
                ak[(t * KVH + kv) * HD + 128] = sycl::half(1.0f);
            }
            av[(t * KVH + kv) * HD + 0] = sycl::half(t == 0 ? 1.0f : -1.0f);
        }
    }
    auto* dk = sycl::aligned_alloc_device<sycl::half>(64, ak.size(), q);
    auto* dv = sycl::aligned_alloc_device<sycl::half>(64, av.size(), q);
    auto* dq = sycl::aligned_alloc_device<float>(64, aq.size(), q);
    auto* dscr = sycl::aligned_alloc_device<float>(64, FULL_CAP, q);
    auto* dout = sycl::aligned_alloc_device<float>(64, size_t(H) * HD, q);
    q.memcpy(dk, ak.data(), ak.size() * 2).wait_and_throw();
    q.memcpy(dv, av.data(), av.size() * 2).wait_and_throw();
    q.memcpy(dq, aq.data(), aq.size() * 4).wait_and_throw();
    const auto oe = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, P, H, KVH, 1.0f / 16.0f, 0, true, st, "adv_e");
    const auto ov = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, P, H, KVH, 1.0f / 16.0f, 0, false, st, "adv_v0");
    st.expect(all_finite(oe) && all_finite(ov), std::string(gname) + " adversarial cancellation stays finite");
    st.expect(max_abs_diff(oe, ov) > 1e-3, std::string(gname) + " adversarial cancellation confirms ESIMD reached");
    sycl::free(dk, q); sycl::free(dv, q); sycl::free(dq, q);
    sycl::free(dscr, q); sycl::free(dout, q);
}

void run_geometry(sycl::queue& q, Stats& st, int H, int KVH, const char* gname) {
    const std::string pfx = std::string(gname) + " ";
    const float scale = 1.0f / std::sqrt(float(HD));
    constexpr int M_MAX = 8;
    constexpr int MAX_POS = 4861;
    constexpr size_t FULL_CAP = 8u * 1024u * 1024u / sizeof(float);
    const size_t kv_n = size_t(MAX_POS + M_MAX + 8) * KVH * HD;

    std::vector<sycl::half> hk(kv_n), hv(kv_n);
    std::vector<float> hq(size_t(M_MAX) * H * HD);
    fill_data(hk, hv, hq, uint32_t(H * 31 + KVH));

    auto* dk = sycl::aligned_alloc_device<sycl::half>(64, kv_n, q);
    auto* dv = sycl::aligned_alloc_device<sycl::half>(64, kv_n, q);
    auto* dq = sycl::aligned_alloc_device<float>(64, hq.size(), q);
    auto* dscr = sycl::aligned_alloc_device<float>(64, FULL_CAP, q);
    auto* dout = sycl::aligned_alloc_device<float>(64, size_t(M_MAX) * H * HD, q);
    q.memcpy(dk, hk.data(), kv_n * sizeof(sycl::half)).wait_and_throw();
    q.memcpy(dv, hv.data(), kv_n * sizeof(sycl::half)).wait_and_throw();
    q.memcpy(dq, hq.data(), hq.size() * sizeof(float)).wait_and_throw();

    // 1. ALL M=1..8 0-ULP M-invariance + close agreement vs V0 rollback (esimd=false).
    const auto m8_esimd = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 8, MAX_POS, H, KVH, scale, 0, true, st, "m8_e");
    st.expect(all_finite(m8_esimd), pfx + "m8_esimd all finite");
    for (int m = 1; m <= 7; ++m) {
        const auto mm = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, m, MAX_POS, H, KVH, scale, 0, true, st, "mm_e");
        st.expect(all_finite(mm) && std::memcmp(mm.data(), m8_esimd.data(), size_t(m) * H * HD * sizeof(float)) == 0,
                  pfx + "0-ULP M-invariance M=" + std::to_string(m));
    }
    const auto m1_v0 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, false, st, "m1_v0");
    std::vector<float> m1_e(m8_esimd.begin(), m8_esimd.begin() + H * HD);
    st.expect(all_finite(m1_v0) && max_abs_diff(m1_e, m1_v0) < 1e-5, pfx + "close to V0 rollback");

    // 2. SWA > 0 M-invariance & explicit finiteness on BOTH ESIMD and V0.
    const auto swa_m4 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 4, MAX_POS, H, KVH, scale, 1024, true, st, "swa_m4");
    const auto swa_m1 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 1024, true, st, "swa_m1");
    const auto swa_v0 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 1024, false, st, "swa_v0");
    st.expect(all_finite(swa_m4) && all_finite(swa_m1) && all_finite(swa_v0), pfx + "swa all finite");
    st.expect(std::memcmp(swa_m1.data(), swa_m4.data(), H * HD * sizeof(float)) == 0, pfx + "swa 0-ULP M-invariance");
    st.expect(max_abs_diff(swa_m1, swa_v0) < 1e-5, pfx + "swa close to V0");

    // 3. Partial 4-token tails (row_len % 4 in {1, 2, 3}, plus short pos0=127), explicit V0 finiteness.
    for (int pos0 : {127, 128, 129, 130, 513, 514, 515}) {
        const auto te = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, pos0, H, KVH, scale, 0, true, st, "tail_e");
        const auto tv = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, pos0, H, KVH, scale, 0, false, st, "tail_v0");
        st.expect(all_finite(te) && all_finite(tv) && max_abs_diff(te, tv) < 1e-5, pfx + "tail pos0=" + std::to_string(pos0));
    }

    // 4. Chunking (M > chunk_m via tight scratch cap fitting only 1 row).
    const int last_len = MAX_POS + 4;
    const int max_sp = b70::detail::gqa_splitk_row_splits(last_len, H, HD);
    const size_t row_floats = size_t(H) * max_sp * (HD + 2);
    const auto ch_e = run_splitk(q, dq, dk, dv, dscr, row_floats, dout, 4, MAX_POS, H, KVH, scale, 0, true, st, "chunk_e");
    st.expect(all_finite(ch_e) && std::memcmp(ch_e.data(), m8_esimd.data(), size_t(4) * H * HD * sizeof(float)) == 0,
              pfx + "chunked M=4 equals unchunked 0-ULP");

    // 5. Poisoned future KV immunity (t >= MAX_POS + 1 for M=1).
    const sycl::half hnan = sycl::half(std::numeric_limits<float>::quiet_NaN());
    std::vector<sycl::half> pnan(size_t(KVH) * HD, hnan);
    q.memcpy(dk + size_t(MAX_POS + 1) * KVH * HD, pnan.data(), pnan.size() * 2).wait_and_throw();
    q.memcpy(dv + size_t(MAX_POS + 1) * KVH * HD, pnan.data(), pnan.size() * 2).wait_and_throw();
    const auto fut_e = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "fut_e");
    st.expect(all_finite(fut_e) && std::memcmp(fut_e.data(), m1_e.data(), H * HD * sizeof(float)) == 0,
              pfx + "future KV NaN immune");

    // 6. Single-KV-head K NaN isolation (+Inf sentinel ensures NaN was actually written!).
    const int gqa = H / KVH;
    const size_t k_idx = size_t(17) * KVH * HD + 5;
    q.memcpy(dk + k_idx, &hnan, 2).wait_and_throw();
    const auto knan_e = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "knan_e");
    q.memcpy(dk + k_idx, &hk[k_idx], 2).wait_and_throw();
    for (int h = 0; h < H; ++h) {
        int nans = 0;
        for (int d = 0; d < HD; ++d) if (std::isnan(knan_e[h * HD + d])) ++nans;
        st.expect(h < gqa ? (nans == HD) : (nans == 0), pfx + "K NaN single-KV-head isolation h=" + std::to_string(h));
    }

    // 7. Single-KV-head V NaN isolation (lane-exact match vs V0).
    const size_t v_idx = size_t(2000) * KVH * HD + size_t(1) * HD + 13;
    q.memcpy(dv + v_idx, &hnan, 2).wait_and_throw();
    const auto vnan_e = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "vnan_e");
    const auto vnan_v = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, false, st, "vnan_v");
    q.memcpy(dv + v_idx, &hv[v_idx], 2).wait_and_throw();
    for (int h = 0; h < H; ++h) {
        int nans = 0; bool lane_match = true;
        for (int d = 0; d < HD; ++d) {
            if (std::isnan(vnan_e[h * HD + d])) ++nans;
            if (std::isnan(vnan_e[h * HD + d]) != std::isnan(vnan_v[h * HD + d])) lane_match = false;
        }
        const bool affected = (h >= gqa && h < 2 * gqa);
        st.expect(lane_match && (affected ? (nans == 1 && std::isnan(vnan_e[h * HD + 13])) : (nans == 0)),
                  pfx + "V NaN single-KV-head lane-exact h=" + std::to_string(h));
    }

    // 8. Underflowed bt == 0.0f with V=NaN and V=+Inf stays finite & matches V0 0-ULP.
    {
        std::vector<float> uq(size_t(H) * HD, 0.0f);
        for (int h = 0; h < H; ++h) uq[h * HD] = 1000.0f;
        std::vector<sycl::half> uk(size_t(256) * KVH * HD, sycl::half(0.0f));
        std::vector<sycl::half> uv(size_t(256) * KVH * HD, sycl::half(0.5f));
        for (int kv = 0; kv < KVH; ++kv) {
            uk[(0 * KVH + kv) * HD] = sycl::half(1.0f);
            uk[(1 * KVH + kv) * HD] = sycl::half(-1.0f);
            uv[(1 * KVH + kv) * HD + 3] = hnan;
            uk[(2 * KVH + kv) * HD] = sycl::half(-1.0f);
            uv[(2 * KVH + kv) * HD + 5] = sycl::half(std::numeric_limits<float>::infinity());
        }
        q.memcpy(dq, uq.data(), uq.size() * 4).wait_and_throw();
        q.memcpy(dk, uk.data(), uk.size() * 2).wait_and_throw();
        q.memcpy(dv, uv.data(), uv.size() * 2).wait_and_throw();
        const auto ue = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, 255, H, KVH, 1.0f, 0, true, st, "uf_e");
        const auto uv0 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, 255, H, KVH, 1.0f, 0, false, st, "uf_v0");
        st.expect(all_finite(ue) && all_finite(uv0), pfx + "underflow bt==0 with V=NaN/Inf stays finite");
        st.expect(std::memcmp(ue.data(), uv0.data(), ue.size() * sizeof(float)) == 0,
                  pfx + "underflow bt==0 matches V0 0-ULP");
    }

    sycl::free(dk, q); sycl::free(dv, q); sycl::free(dq, q);
    sycl::free(dscr, q); sycl::free(dout, q);
}

void run_qwen38_gqa6_fallback(sycl::queue& q, Stats& st) {
    constexpr int H = 24, KVH = 4, P = 512;
    constexpr size_t FULL_CAP = 8u * 1024u * 1024u / sizeof(float);
    const size_t kv_n = size_t(P + 2) * KVH * HD;
    std::vector<sycl::half> hk(kv_n), hv(kv_n);
    std::vector<float> hq(size_t(H) * HD);
    fill_data(hk, hv, hq, 777u);
    auto* dk = sycl::aligned_alloc_device<sycl::half>(64, kv_n, q);
    auto* dv = sycl::aligned_alloc_device<sycl::half>(64, kv_n, q);
    auto* dq = sycl::aligned_alloc_device<float>(64, hq.size(), q);
    auto* dscr = sycl::aligned_alloc_device<float>(64, FULL_CAP, q);
    auto* dout = sycl::aligned_alloc_device<float>(64, size_t(H) * HD, q);
    q.memcpy(dk, hk.data(), kv_n * 2).wait_and_throw();
    q.memcpy(dv, hv.data(), kv_n * 2).wait_and_throw();
    q.memcpy(dq, hq.data(), hq.size() * 4).wait_and_throw();
    const float sc = 1.0f / std::sqrt(float(HD));
    const auto oe = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, P, H, KVH, sc, 0, true, st, "gqa6_e");
    const auto ov = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, P, H, KVH, sc, 0, false, st, "gqa6_v0");
    st.expect(all_finite(oe) && all_finite(ov) && std::memcmp(oe.data(), ov.data(), oe.size() * sizeof(float)) == 0,
              "GQA=6 (24/4) must fall back to V0 0-ULP");
    sycl::free(dk, q); sycl::free(dv, q); sycl::free(dq, q);
    sycl::free(dscr, q); sycl::free(dout, q);
}

} // namespace

void run_dpas256_suite(sycl::queue& q, Stats& st, int H, int KVH, const char* gname) {
    const std::string pfx = std::string(gname) + " DPAS256 ";
    const float scale = 1.0f / std::sqrt(float(HD));
    constexpr int M_MAX = 8;
    constexpr int MAX_POS = 4861; // >= kDpasHd256MinLen (4096)
    constexpr size_t FULL_CAP = 8u * 1024u * 1024u / sizeof(float);
    const size_t kv_n = size_t(MAX_POS + M_MAX + 8) * KVH * HD;

    std::vector<sycl::half> hk(kv_n), hv(kv_n);
    std::vector<float> hq(size_t(M_MAX) * H * HD);
    fill_data(hk, hv, hq, uint32_t(H * 53 + KVH * 7));

    auto* dk = sycl::aligned_alloc_device<sycl::half>(64, kv_n, q);
    auto* dv = sycl::aligned_alloc_device<sycl::half>(64, kv_n, q);
    auto* dq = sycl::aligned_alloc_device<float>(64, hq.size(), q);
    auto* dscr = sycl::aligned_alloc_device<float>(64, FULL_CAP, q);
    auto* dout = sycl::aligned_alloc_device<float>(64, size_t(M_MAX) * H * HD, q);
    q.memcpy(dk, hk.data(), kv_n * 2).wait_and_throw();
    q.memcpy(dv, hv.data(), kv_n * 2).wait_and_throw();
    q.memcpy(dq, hq.data(), hq.size() * 4).wait_and_throw();

    // 1. ALL M=1..8 0-ULP M-invariance + parity vs V0 & E7.
    const auto m8_d = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 8, MAX_POS, H, KVH, scale, 0, true, st, "dp_m8", true);
    st.expect(all_finite(m8_d), pfx + "m8 finite");
    for (int m = 1; m <= 7; ++m) {
        const auto mm = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, m, MAX_POS, H, KVH, scale, 0, true, st, "dp_mm", true);
        st.expect(all_finite(mm) && std::memcmp(mm.data(), m8_d.data(), size_t(m) * H * HD * 4) == 0,
                  pfx + "0-ULP M-invariance M=" + std::to_string(m));
    }
    const auto m1_v0 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, false, st, "dp_v0", false);
    const auto m1_e7 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "dp_e7", false);
    std::vector<float> m1_d(m8_d.begin(), m8_d.begin() + H * HD);
    st.expect(all_finite(m1_v0) && all_finite(m1_e7) && max_abs_diff(m1_d, m1_v0) < 1e-4, pfx + "close to V0");
    // Confirms DPAS path actually ran (differs slightly from E7 due to FP16 Q/P rounding).
    st.expect(max_abs_diff(m1_d, m1_e7) > 1e-8, pfx + "confirms DPAS path reached (differs from E7)");

    // 2. Crossover fallback: below kDpasHd256MinLen (4096) AND swa_window > 0 must fall back to E7 0-ULP!
    for (int pos0 : {127, 513, 2048, 4094}) {
        const auto td = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, pos0, H, KVH, scale, 0, true, st, "dp_short_d", true);
        const auto te = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, pos0, H, KVH, scale, 0, true, st, "dp_short_e", false);
        st.expect(all_finite(td) && all_finite(te) && std::memcmp(td.data(), te.data(), td.size() * 4) == 0,
                  pfx + "below crossover falls back to E7 0-ULP pos0=" + std::to_string(pos0));
    }
    {
        const auto sd = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 1024, true, st, "dp_swa_d", true);
        const auto se = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 1024, true, st, "dp_swa_e", false);
        st.expect(all_finite(sd) && all_finite(se) && std::memcmp(sd.data(), se.data(), sd.size() * 4) == 0,
                  pfx + "swa_window > 0 falls back to E7 0-ULP");
    }

    // 3. Non-multiple-of-16 tail positions >= 4096.
    for (int pos0 : {4095, 4096, 4097, 4098, 4111, 4112}) {
        const auto td = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, pos0, H, KVH, scale, 0, true, st, "dp_tail_d", true);
        const auto tv = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, pos0, H, KVH, scale, 0, false, st, "dp_tail_v", false);
        st.expect(all_finite(td) && all_finite(tv) && max_abs_diff(td, tv) < 1e-4, pfx + "tail pos0=" + std::to_string(pos0));
    }

    // 4. Chunking (M > chunk_m via tight scratch cap).
    const int max_sp = b70::detail::gqa_splitk_row_splits(MAX_POS + 4, H, HD);
    const size_t row_floats = size_t(H) * max_sp * (HD + 2);
    const auto ch_d = run_splitk(q, dq, dk, dv, dscr, row_floats, dout, 4, MAX_POS, H, KVH, scale, 0, true, st, "dp_ch", true);
    st.expect(all_finite(ch_d) && std::memcmp(ch_d.data(), m8_d.data(), size_t(4) * H * HD * 4) == 0,
              pfx + "chunked M=4 equals unchunked 0-ULP");

    // 5. Poisoned future KV immunity.
    const sycl::half hnan = sycl::half(std::numeric_limits<float>::quiet_NaN());
    std::vector<sycl::half> pnan(size_t(KVH) * HD, hnan);
    q.memcpy(dk + size_t(MAX_POS + 1) * KVH * HD, pnan.data(), pnan.size() * 2).wait_and_throw();
    q.memcpy(dv + size_t(MAX_POS + 1) * KVH * HD, pnan.data(), pnan.size() * 2).wait_and_throw();
    const auto fut_d = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "dp_fut", true);
    st.expect(all_finite(fut_d) && std::memcmp(fut_d.data(), m1_d.data(), H * HD * 4) == 0, pfx + "future KV NaN immune");

    // 6. Single-KV-head K NaN isolation (unaffected heads strictly finite!).
    const int gqa = H / KVH;
    const size_t k_idx = size_t(17) * KVH * HD + 5;
    q.memcpy(dk + k_idx, &hnan, 2).wait_and_throw();
    const auto knan_d = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "dp_knan", true);
    q.memcpy(dk + k_idx, &hk[k_idx], 2).wait_and_throw();
    for (int h = 0; h < H; ++h) {
        int nans = 0, nonfin = 0;
        for (int d = 0; d < HD; ++d) {
            if (std::isnan(knan_d[h * HD + d])) ++nans;
            if (!std::isfinite(knan_d[h * HD + d])) ++nonfin;
        }
        st.expect(h < gqa ? (nans == HD) : (nonfin == 0), pfx + "K NaN single-KV-head isolation h=" + std::to_string(h));
    }

    // 7. Single-head Q NaN isolation (verifies row-level poison_mask doesn't leak across heads in same KV group!).
    const float fqnan = std::numeric_limits<float>::quiet_NaN();
    const size_t q_idx = 13; // head 0 only
    q.memcpy(dq + q_idx, &fqnan, 4).wait_and_throw();
    const auto qnan_d = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "dp_qnan", true);
    q.memcpy(dq + q_idx, &hq[q_idx], 4).wait_and_throw();
    for (int h = 0; h < H; ++h) {
        int nans = 0, nonfin = 0;
        for (int d = 0; d < HD; ++d) {
            if (std::isnan(qnan_d[h * HD + d])) ++nans;
            if (!std::isfinite(qnan_d[h * HD + d])) ++nonfin;
        }
        st.expect(h == 0 ? (nans == HD) : (nonfin == 0), pfx + "Q NaN single-head isolation h=" + std::to_string(h));
    }

    // 8. Single-KV-head V NaN isolation (lane-exact match vs V0, unaffected heads strictly finite!).
    const size_t v_idx = size_t(2000) * KVH * HD + size_t(1) * HD + 13;
    q.memcpy(dv + v_idx, &hnan, 2).wait_and_throw();
    const auto vnan_d = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, true, st, "dp_vnan", true);
    const auto vnan_v = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, scale, 0, false, st, "dp_vnan_v", false);
    q.memcpy(dv + v_idx, &hv[v_idx], 2).wait_and_throw();
    for (int h = 0; h < H; ++h) {
        int nans = 0, nonfin = 0; bool lane_match = true;
        for (int d = 0; d < HD; ++d) {
            if (std::isnan(vnan_d[h * HD + d])) ++nans;
            if (!std::isfinite(vnan_d[h * HD + d])) ++nonfin;
            if (std::isnan(vnan_d[h * HD + d]) != std::isnan(vnan_v[h * HD + d])) lane_match = false;
        }
        const bool affected = (h >= gqa && h < 2 * gqa);
        st.expect(lane_match && (affected ? (nans == 1 && std::isnan(vnan_d[h * HD + 13])) : (nonfin == 0)),
                  pfx + "V NaN lane-exact isolation h=" + std::to_string(h));
    }

    // 8b. P1-01 regression: intermediate FP16-only probability underflow (score delta 20:
    //     FP32 w = exp(-20) = 2.06e-9 > 0, FP16 w = 0) MUST propagate V=NaN, +Inf, -Inf
    //     in BOTH D-slices (d=3, d=128, d=255) on affected KV head 0 only!
    {
        std::vector<float> mq(size_t(H) * HD, 0.0f);
        for (int h = 0; h < H; ++h) mq[h * HD] = 1.0f;
        std::vector<sycl::half> mk(size_t(MAX_POS + 2) * KVH * HD, sycl::half(-20.0f));
        std::vector<sycl::half> mv(size_t(MAX_POS + 2) * KVH * HD, sycl::half(0.5f));
        for (int kv = 0; kv < KVH; ++kv) {
            mk[(0 * KVH + kv) * HD] = sycl::half(0.0f);   // key 0: score = 0 (w = 1.0)
            mk[(1 * KVH + kv) * HD] = sycl::half(-20.0f); // key 1: FP32 w > 0, FP16 w == 0
        }
        // Only kv head 0 gets non-finite V lanes in tile 0 (same tile as key 0!).
        mv[(1 * KVH + 0) * HD + 3] = hnan;
        mv[(1 * KVH + 0) * HD + 128] = sycl::half(std::numeric_limits<float>::infinity());
        mv[(1 * KVH + 0) * HD + 255] = sycl::half(-std::numeric_limits<float>::infinity());
        q.memcpy(dq, mq.data(), mq.size() * 4).wait_and_throw();
        q.memcpy(dk, mk.data(), mk.size() * 2).wait_and_throw();
        q.memcpy(dv, mv.data(), mv.size() * 2).wait_and_throw();
        const auto md = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, 1.0f, 0, true, st, "dp_p1_01", true);
        for (int h = 0; h < H; ++h) {
            if (h < gqa) {
                st.expect(std::isnan(md[h * HD + 3]), pfx + "P1-01 FP16-underflow V=NaN propagates d=3 h=" + std::to_string(h));
                st.expect(std::isinf(md[h * HD + 128]) && md[h * HD + 128] > 0.0f,
                          pfx + "P1-01 FP16-underflow V=+Inf propagates d=128 h=" + std::to_string(h));
                st.expect(std::isinf(md[h * HD + 255]) && md[h * HD + 255] < 0.0f,
                          pfx + "P1-01 FP16-underflow V=-Inf propagates d=255 h=" + std::to_string(h));
                int nonfin = 0;
                for (int d = 0; d < HD; ++d) if (!std::isfinite(md[h * HD + d])) ++nonfin;
                st.expect(nonfin == 3, pfx + "P1-01 exactly 3 nonfinite lanes h=" + std::to_string(h));
            } else {
                int nonfin = 0;
                for (int d = 0; d < HD; ++d) if (!std::isfinite(md[h * HD + d])) ++nonfin;
                st.expect(nonfin == 0, pfx + "P1-01 unaffected head strictly finite h=" + std::to_string(h));
            }
        }
    }

    // 8c. P2-01 straddle invariance across kDpasHd256MinLen=4096 (pos0=4093, 4094, 4095 x M=2,4,8 + tight chunking!).
    {
        q.memcpy(dq, hq.data(), hq.size() * 4).wait_and_throw();
        q.memcpy(dk, hk.data(), kv_n * 2).wait_and_throw();
        q.memcpy(dv, hv.data(), kv_n * 2).wait_and_throw();
        for (int sp0 : {4093, 4094, 4095}) {
            const auto ref_m8 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 8, sp0, H, KVH, scale, 0, true, st, "strad_m8", true);
            st.expect(all_finite(ref_m8), pfx + "straddle M=8 finite pos0=" + std::to_string(sp0));
            const int l_sp = b70::detail::gqa_splitk_row_splits(sp0 + 8, H, HD);
            const size_t rf = size_t(H) * l_sp * (HD + 2);
            const auto ch_m8 = run_splitk(q, dq, dk, dv, dscr, rf, dout, 8, sp0, H, KVH, scale, 0, true, st, "strad_ch8", true);
            st.expect(all_finite(ch_m8) && std::memcmp(ch_m8.data(), ref_m8.data(), size_t(8) * H * HD * 4) == 0,
                      pfx + "straddle chunked==unchunked 0-ULP pos0=" + std::to_string(sp0));
            for (int r = 0; r < 8; ++r) {
                const auto ser = run_splitk(q, dq + size_t(r) * H * HD, dk, dv, dscr, FULL_CAP, dout, 1, sp0 + r, H, KVH, scale, 0, true, st, "strad_s1", true);
                st.expect(all_finite(ser) && std::memcmp(ser.data(), ref_m8.data() + size_t(r) * H * HD, size_t(H) * HD * 4) == 0,
                          pfx + "straddle serial==batch 0-ULP pos0=" + std::to_string(sp0) + " r=" + std::to_string(r));
            }
        }
    }

    // 9. Underflowed bt == 0.0f with V=NaN and V=+Inf stays finite & matches V0 closely (bad_v guard!).
    {
        std::vector<float> uq(size_t(H) * HD, 0.0f);
        for (int h = 0; h < H; ++h) uq[h * HD] = 1000.0f;
        std::vector<sycl::half> uk(size_t(MAX_POS + 2) * KVH * HD, sycl::half(0.0f));
        std::vector<sycl::half> uv(size_t(MAX_POS + 2) * KVH * HD, sycl::half(0.5f));
        for (int kv = 0; kv < KVH; ++kv) {
            uk[(0 * KVH + kv) * HD] = sycl::half(1.0f);
            uk[(1 * KVH + kv) * HD] = sycl::half(-1.0f);
            uv[(1 * KVH + kv) * HD + 3] = hnan;
            uk[(2 * KVH + kv) * HD] = sycl::half(-1.0f);
            uv[(2 * KVH + kv) * HD + 5] = sycl::half(std::numeric_limits<float>::infinity());
        }
        q.memcpy(dq, uq.data(), uq.size() * 4).wait_and_throw();
        q.memcpy(dk, uk.data(), uk.size() * 2).wait_and_throw();
        q.memcpy(dv, uv.data(), uv.size() * 2).wait_and_throw();
        const auto ud = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, 1.0f, 0, true, st, "dp_uf", true);
        const auto uv0 = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, 1.0f, 0, false, st, "dp_uf_v0", false);
        st.expect(all_finite(ud) && all_finite(uv0), pfx + "underflow bt==0 with V=NaN/Inf stays finite");
        st.expect(max_abs_diff(ud, uv0) < 1e-4, pfx + "underflow bt==0 matches V0");
    }

    // 10. Valid +Inf score poison (Inf - Inf -> NaN fail-closed; unaffected heads strictly finite!).
    {
        std::vector<float> iq(size_t(H) * HD, 0.0f);
        for (int h = 0; h < H; ++h) iq[h * HD] = 1.0f;
        std::vector<sycl::half> ik(size_t(MAX_POS + 2) * KVH * HD, sycl::half(0.0f));
        std::vector<sycl::half> iv(size_t(MAX_POS + 2) * KVH * HD, sycl::half(0.5f));
        ik[(7 * KVH + 0) * HD] = sycl::half(std::numeric_limits<float>::infinity());
        q.memcpy(dq, iq.data(), iq.size() * 4).wait_and_throw();
        q.memcpy(dk, ik.data(), ik.size() * 2).wait_and_throw();
        q.memcpy(dv, iv.data(), iv.size() * 2).wait_and_throw();
        const auto id = run_splitk(q, dq, dk, dv, dscr, FULL_CAP, dout, 1, MAX_POS, H, KVH, 1.0f, 0, true, st, "dp_inf", true);
        for (int h = 0; h < H; ++h) {
            int nans = 0, nonfin = 0;
            for (int d = 0; d < HD; ++d) {
                if (std::isnan(id[h * HD + d])) ++nans;
                if (!std::isfinite(id[h * HD + d])) ++nonfin;
            }
            st.expect(h < gqa ? (nans == HD) : (nonfin == 0), pfx + "+Inf score poisons only affected KV head h=" + std::to_string(h));
        }
    }

    sycl::free(dk, q); sycl::free(dv, q); sycl::free(dq, q);
    sycl::free(dscr, q); sycl::free(dout, q);
}

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::fprintf(stderr, "GQA split-K ESIMD256+DPAS256 test device: %s\n",
                     q.get_device().get_info<sycl::info::device::name>().c_str());
        Stats st;
        run_geometry(q, st, 16, 4, "GQA4(16/4)");
        run_geometry(q, st, 16, 2, "GQA8(16/2)");
        run_qwen38_gqa6_fallback(q, st);
        run_adversarial_cancellation(q, st, 16, 4, "GQA4(16/4)");
        run_adversarial_cancellation(q, st, 16, 2, "GQA8(16/2)");
        run_dpas256_suite(q, st, 16, 4, "GQA4(16/4)");
        run_dpas256_suite(q, st, 16, 2, "GQA8(16/2)");
        if (st.failures != 0) {
            std::printf("GQA_SPLITK_ESIMD256_GPU FAIL checks=%zu failures=%zu\n", st.checks, st.failures);
            return 1;
        }
        std::printf("GQA_SPLITK_ESIMD256_GPU PASS checks=%zu failures=0\n", st.checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GQA_SPLITK_ESIMD256_GPU EXCEPTION: %s\n", e.what());
        std::printf("GQA_SPLITK_ESIMD256_GPU FAIL checks=0 failures=1\n");
        return 1;
    }
}
