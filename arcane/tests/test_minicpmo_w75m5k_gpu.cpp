// Standalone decoupled Card-0 GPU parity & microbenchmark test for Wave 5 (W75M5K):
// MiniCPM-o 5.5 Thinker visual prefill (Conv1d+SiLU+split+L2 0-ULP fusion, GDN XMX chunk-prep
// grouped-2 scratch byte parity, and expert-major bucketized MoE FFN parity/timing).
//
// Includes ONLY qwen35_dense_prefill_fast.hpp, xe2_gdn_xmx.hpp, <sycl/sycl.hpp> and std headers.
// NEVER includes xe2_gemv.hpp, xe2_ops.hpp, or qwen35_graph.hpp. Zero environment reads.
//
// Build (Card 0, Step 2; needs -Iarcane/include/runtime for kernel_plan_types.hpp / prof_sink.hpp):
//   source /opt/intel/oneapi/setvars.sh --force
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra \
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//        -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
//        -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/dpas \
//        -Iarcane/src \
//        arcane/tests/test_minicpmo_w75m5k_gpu.cpp \
//        -o /tmp/w75m5k/test_minicpmo_w75m5k_gpu
//
// Run (Card 0):
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 /tmp/w75m5k/test_minicpmo_w75m5k_gpu

#include "../src/models/qwen35_dense_prefill_fast.hpp"
#include "../include/kernels/ssm/xe2_gdn_xmx.hpp"

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#include <new>
#include <random>

namespace moe_pf = b70::qwen35::moe_pf;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

double median_of(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 0) ? 0.5 * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
}

int64_t ulp_diff(float a, float b) {
    uint32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia == ib) return 0;  // distinguishes -0.0f from +0.0f
    if ((ia ^ ib) == 0x80000000u && (ia | ib) == 0x80000000u) return 1;
    // Reject NaN comparisons as a huge difference.
    if ((ia & 0x7fffffffu) > 0x7f800000u || (ib & 0x7fffffffu) > 0x7f800000u) return INT64_C(1) << 60;
    auto ordered = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? -(int64_t)(u & 0x7fffffffu) : (int64_t)u;
    };
    int64_t d = ordered(ia) - ordered(ib);
    return d < 0 ? -d : d;
}

// ---------------------------------------------------------------------------
// IEEE binary16 conversions (host only, exact round-to-nearest-even for normals)
// ---------------------------------------------------------------------------
float f16_bits_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    int e = static_cast<int>((h >> 10) & 0x1Fu);
    uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) {
            uint32_t bits = s;
            float out;
            std::memcpy(&out, &bits, 4);
            return out;
        }
        float f = static_cast<float>(m) * (1.0f / 16777216.0f);
        return (s != 0) ? -f : f;
    }
    uint32_t bits = s | static_cast<uint32_t>(e + 112) << 23 | (m << 13);
    if (e == 31) bits = s | 0x7F800000u | (m << 13);
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint16_t f32_to_f16_bits_pos(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    uint32_t s = (b >> 16) & 0x8000u;
    int exp = static_cast<int>((b >> 23) & 0xFFu) - 127;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp < -14) {
        // Subnormal half: mant_full * 2^(exp-23) == (mant_full >> (-exp-1)) * 2^-24.
        if (exp < -25) return static_cast<uint16_t>(s);
        uint32_t m_full = mant | 0x800000u;
        int sh = -exp - 1;  // 13..24
        uint32_t q = m_full >> sh;
        uint32_t rem = m_full & ((1u << sh) - 1u);
        uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return static_cast<uint16_t>(s | q);
    }
    uint32_t e2 = static_cast<uint32_t>(exp + 15);
    uint32_t m10 = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u))) {
        ++m10;
        if (m10 == 1024u) {
            m10 = 0;
            ++e2;
        }
    }
    return static_cast<uint16_t>(s | (e2 << 10) | m10);
}

uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

void wr_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

// Exact copy of ggml_types.hpp get_scale_min_k4.
void ref_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// CPU Q4_K row dequant: 144 B per 256 elems -> out[0..n) with n % 256 == 0.
void dequant_q4k_row(const uint8_t* src, int n, float* out) {
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 144;
        const float d = f16_bits_to_f32(rd_u16(blk));
        const float dmin = f16_bits_to_f32(rd_u16(blk + 2));
        float* dst = out + static_cast<size_t>(b) * 256;
        for (int grp = 0; grp < 4; ++grp) {
            uint8_t sc0, mn0, sc1, mn1;
            ref_get_scale_min_k4(grp * 2 + 0, blk + 4, sc0, mn0);
            ref_get_scale_min_k4(grp * 2 + 1, blk + 4, sc1, mn1);
            const float d0 = d * sc0, m0 = dmin * mn0;
            const float d1 = d * sc1, m1 = dmin * mn1;
            const uint8_t* q = blk + 16 + grp * 32;
            for (int l = 0; l < 32; ++l) {
                dst[grp * 64 + l]      = d0 * static_cast<float>(q[l] & 0x0F) - m0;
                dst[grp * 64 + 32 + l] = d1 * static_cast<float>(q[l] >> 4) - m1;
            }
        }
    }
}

// CPU Q6_K row dequant: 210 B per 256 elems -> out[0..n) with n % 256 == 0.
void dequant_q6k_row(const uint8_t* src, int n, float* out) {
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 210;
        const float d = f16_bits_to_f32(rd_u16(blk + 208));
        float* dst = out + static_cast<size_t>(b) * 256;
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const uint8_t* ql = blk + half_idx * 64;
            const uint8_t* qh = blk + 128 + half_idx * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + half_idx * 8;
            float* ho = dst + half_idx * 128;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                ho[l + 0]  = d * sc[is + 0] * q1;
                ho[l + 32] = d * sc[is + 2] * q2;
                ho[l + 64] = d * sc[is + 4] * q3;
                ho[l + 96] = d * sc[is + 6] * q4;
            }
        }
    }
}

void make_q4k_row(uint8_t* dst, int n, std::mt19937& rng, float d_lo, float d_span) {
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
    std::uniform_int_distribution<int> ub(0, 255);
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        uint8_t* blk = dst + static_cast<size_t>(b) * 144;
        wr_u16(blk, f32_to_f16_bits_pos(d_lo + d_span * uf(rng)));
        wr_u16(blk + 2, f32_to_f16_bits_pos(0.0004f + 0.0008f * uf(rng)));
        for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(ub(rng));
        for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(ub(rng));
    }
}

void make_q6k_row(uint8_t* dst, int n, std::mt19937& rng, float d_lo, float d_span) {
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
    std::uniform_int_distribution<int> ub(0, 255);
    std::uniform_int_distribution<int> usc(-16, 15);
    const int nb = n / 256;
    for (int b = 0; b < nb; ++b) {
        uint8_t* blk = dst + static_cast<size_t>(b) * 210;
        for (int i = 0; i < 192; ++i) blk[i] = static_cast<uint8_t>(ub(rng));
        for (int i = 0; i < 16; ++i) {
            int s = usc(rng);
            if (s == 0) s = 3;
            blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(s));
        }
        wr_u16(blk + 208, f32_to_f16_bits_pos(d_lo + d_span * uf(rng)));
    }
}

// ---------------------------------------------------------------------------
// Device buffer RAII + copies
// ---------------------------------------------------------------------------
template <typename T>
struct DevBuf {
    sycl::queue q{};
    T* p = nullptr;
    size_t n = 0;

    DevBuf() = default;
    DevBuf(sycl::queue& q_, size_t count) : q(q_), p(count > 0 ? sycl::malloc_device<T>(count, q_) : nullptr), n(count) {
        if (count > 0 && !p) throw std::bad_alloc();
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : q(o.q), p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; p = o.p; n = o.n;
            o.p = nullptr; o.n = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (p) {
            try { q.wait(); } catch (...) {}
            try { sycl::free(p, q); } catch (...) {}
            p = nullptr; n = 0;
        }
    }
    ~DevBuf() { reset(); }

    void upload(const T* src, size_t count) {
        q.memcpy(p, src, count * sizeof(T)).wait();
    }
    void download(T* dst, size_t count) {
        q.memcpy(dst, p, count * sizeof(T)).wait();
    }
    void fill_bytes(uint8_t v, size_t bytes) {
        q.memset(p, v, bytes).wait();
    }
};

// ---------------------------------------------------------------------------
// Standalone GPU reference: exact copy of arithmetic from xe2_ops.hpp:3302-3355
// (separate conv1d_silu_split + head_l2_norm(Q) + head_l2_norm(K)).
// ---------------------------------------------------------------------------
void ref_conv1d_silu_split(sycl::queue& q, const float* qkv_in, const float* conv_w, float* conv_state,
                           float* q_out, float* k_out, float* v_out, int M, int qk_dim, int v_dim) {
    const int conv_dim = 2 * qk_dim + v_dim;
    const int wg = 256;
    const int glob = ((conv_dim + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) {
        int c = static_cast<int>(it.get_global_id(0));
        if (c >= conv_dim) return;
        const float* cw = conv_w + static_cast<size_t>(c) * 4;
        float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
        float* st = conv_state + static_cast<size_t>(c) * 3;
        float s0 = st[0], s1 = st[1], s2 = st[2];

        for (int m = 0; m < M; ++m) {
            float cur = qkv_in[static_cast<size_t>(m) * conv_dim + c];
            float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            s0 = s1; s1 = s2; s2 = cur;
            float act = y / (1.0f + sycl::exp(-y));
            if (c < qk_dim)          q_out[static_cast<size_t>(m) * qk_dim + c] = act;
            else if (c < 2 * qk_dim) k_out[static_cast<size_t>(m) * qk_dim + (c - qk_dim)] = act;
            else                     v_out[static_cast<size_t>(m) * v_dim  + (c - 2 * qk_dim)] = act;
        }
        st[0] = s0; st[1] = s1; st[2] = s2;
    });
}

void ref_head_l2_norm(sycl::queue& q, float* buf, int M, int n_heads, int head_dim, float eps) {
    constexpr int SG = 16;
    const int total_heads = M * n_heads;
    const int wg_heads = 16;
    const int num_wgs = (total_heads + wg_heads - 1) / wg_heads;
    q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg_heads * SG, wg_heads * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int idx   = static_cast<int>(it.get_group(0)) * wg_heads + sg_id;
            if (idx >= total_heads) return;
            float* hptr = buf + static_cast<size_t>(idx) * head_dim;
            float s = 0.0f;
            for (int i = lane; i < head_dim; i += SG) { float v = hptr[i]; s += v * v; }
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            float inv = sycl::rsqrt(s + eps);
            for (int i = lane; i < head_dim; i += SG) hptr[i] *= inv;
        });
}

void launch_ref_3kernel(sycl::queue& q, const float* qkv_in, const float* conv_w, float* conv_state,
                        float* q_out, float* k_out, float* v_out, int M, int H_k, int hv_local, int S, float eps) {
    ref_conv1d_silu_split(q, qkv_in, conv_w, conv_state, q_out, k_out, v_out, M, H_k * S, hv_local * S);
    ref_head_l2_norm(q, q_out, M, H_k, S, eps);
    ref_head_l2_norm(q, k_out, M, H_k, S, eps);
}

// ============================================================================
// Section 1: Fused conv1d+silu+split+L2 0-ULP parity & microbenchmark
// ============================================================================
void test_conv_l2(sycl::queue& q, bool& suite_ok) {
    constexpr int H_k = 16, hv_local = 32, S = 128;
    constexpr int qk_dim = H_k * S, v_dim = hv_local * S, conv_dim = 2 * qk_dim + v_dim;
    constexpr float eps = 1.0e-6f;
    const int Ms[] = {1, 2, 3, 4, 5, 16, 64, 85, 256, 384, 512, 597, 768};  // M < 3 keeps part of the old conv_state
    const int M_max = 768;

    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> us(-2.0f, 2.0f);

    std::vector<float> h_qkv(static_cast<size_t>(M_max) * conv_dim);
    std::vector<float> h_w(static_cast<size_t>(conv_dim) * 4);
    std::vector<float> h_st0(static_cast<size_t>(conv_dim) * 3);
    for (auto& x : h_qkv) x = nd(rng);
    for (auto& x : h_w) x = 0.4f * nd(rng);
    for (auto& x : h_st0) x = us(rng);  // non-zero initial conv_state

    DevBuf<float> d_qkv(q, h_qkv.size()), d_w(q, h_w.size());
    d_qkv.upload(h_qkv.data(), h_qkv.size());
    d_w.upload(h_w.data(), h_w.size());
    DevBuf<float> d_st_ref(q, h_st0.size()), d_st_fus(q, h_st0.size());
    DevBuf<float> d_qr(q, static_cast<size_t>(M_max) * qk_dim), d_kr(q, static_cast<size_t>(M_max) * qk_dim),
        d_vr(q, static_cast<size_t>(M_max) * v_dim);
    DevBuf<float> d_qf(q, static_cast<size_t>(M_max) * qk_dim), d_kf(q, static_cast<size_t>(M_max) * qk_dim),
        d_vf(q, static_cast<size_t>(M_max) * v_dim);

    std::vector<float> o_qr(d_qr.n), o_kr(d_kr.n), o_vr(d_vr.n), o_sr(h_st0.size());
    std::vector<float> o_qf(d_qf.n), o_kf(d_kf.n), o_vf(d_vf.n), o_sf(h_st0.size());

    bool sec_ok = true;
    std::printf("=== [1] Conv1D+SiLU+Split+L2Norm_128 0-ULP parity ===\n");
    for (int M : Ms) {
        d_st_ref.upload(h_st0.data(), h_st0.size());
        d_st_fus.upload(h_st0.data(), h_st0.size());
        launch_ref_3kernel(q, d_qkv.p, d_w.p, d_st_ref.p, d_qr.p, d_kr.p, d_vr.p, M, H_k, hv_local, S, eps);
        q.wait();
        bool ret = b70::try_launch_conv1d_silu_split_l2norm_128(
            q, d_qkv.p, d_w.p, d_st_fus.p, d_qf.p, d_kf.p, d_vf.p, M, H_k, hv_local, S, eps);
        q.wait();
        check(ret, "try_launch_conv1d_silu_split_l2norm_128 returned true");
        if (!ret) sec_ok = false;

        d_qr.download(o_qr.data(), static_cast<size_t>(M) * qk_dim);
        d_kr.download(o_kr.data(), static_cast<size_t>(M) * qk_dim);
        d_vr.download(o_vr.data(), static_cast<size_t>(M) * v_dim);
        d_st_ref.download(o_sr.data(), o_sr.size());
        d_qf.download(o_qf.data(), static_cast<size_t>(M) * qk_dim);
        d_kf.download(o_kf.data(), static_cast<size_t>(M) * qk_dim);
        d_vf.download(o_vf.data(), static_cast<size_t>(M) * v_dim);
        d_st_fus.download(o_sf.data(), o_sf.size());

        int64_t u_q = 0, u_k = 0, u_v = 0, u_s = 0;
        size_t bad_elems = 0;
        for (size_t i = 0; i < static_cast<size_t>(M) * qk_dim; ++i) {
            int64_t d = ulp_diff(o_qr[i], o_qf[i]);
            if (d > 0) ++bad_elems;
            if (d > u_q) u_q = d;
        }
        for (size_t i = 0; i < static_cast<size_t>(M) * qk_dim; ++i) {
            int64_t d = ulp_diff(o_kr[i], o_kf[i]);
            if (d > 0) ++bad_elems;
            if (d > u_k) u_k = d;
        }
        for (size_t i = 0; i < static_cast<size_t>(M) * v_dim; ++i) {
            int64_t d = ulp_diff(o_vr[i], o_vf[i]);
            if (d > 0) ++bad_elems;
            if (d > u_v) u_v = d;
        }
        for (size_t i = 0; i < o_sr.size(); ++i) {
            int64_t d = ulp_diff(o_sr[i], o_sf[i]);
            if (d > 0) ++bad_elems;
            if (d > u_s) u_s = d;
        }
        // Sanity: conv_state slot 2 must equal the last token's raw qkv input for every channel.
        size_t st_last_ok = 0;
        for (int c = 0; c < conv_dim; ++c) {
            if (o_sf[static_cast<size_t>(c) * 3 + 2] ==
                h_qkv[static_cast<size_t>(M - 1) * conv_dim + c]) ++st_last_ok;
        }
        int64_t max_ulp = std::max(std::max(u_q, u_k), std::max(u_v, u_s));
        bool pass = ret && max_ulp == 0 && bad_elems == 0 && st_last_ok == static_cast<size_t>(conv_dim);
        check(pass, "conv_l2 0-ULP parity across q/k/v/state and updated conv_state tail");
        sec_ok = sec_ok && pass;
        std::printf("[CONV_L2_PARITY] M=%d max_ulp_q=%lld max_ulp_k=%lld max_ulp_v=%lld max_ulp_state=%lld "
                    "max_ulp=%lld diff_elems=%zu st_tail_ok=%zu/%d %s\n",
                    M, static_cast<long long>(u_q), static_cast<long long>(u_k),
                    static_cast<long long>(u_v), static_cast<long long>(u_s),
                    static_cast<long long>(max_ulp), bad_elems, st_last_ok, conv_dim,
                    pass ? "PASS" : "FAIL");
    }

    std::printf("=== [1b] Conv1D+SiLU+Split+L2Norm_128 timing (20 timed iters after 3 warmup) ===\n");
    const int Bm[] = {64, 256, 512, 597};
    for (int M : Bm) {
        std::vector<double> t_base, t_fus;
        for (int i = 0; i < 3; ++i) {
            launch_ref_3kernel(q, d_qkv.p, d_w.p, d_st_ref.p, d_qr.p, d_kr.p, d_vr.p, M, H_k, hv_local, S, eps);
            q.wait();
            (void)b70::try_launch_conv1d_silu_split_l2norm_128(
                q, d_qkv.p, d_w.p, d_st_fus.p, d_qf.p, d_kf.p, d_vf.p, M, H_k, hv_local, S, eps);
            q.wait();
        }
        for (int i = 0; i < 20; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            launch_ref_3kernel(q, d_qkv.p, d_w.p, d_st_ref.p, d_qr.p, d_kr.p, d_vr.p, M, H_k, hv_local, S, eps);
            q.wait();
            auto t1 = std::chrono::steady_clock::now();
            (void)b70::try_launch_conv1d_silu_split_l2norm_128(
                q, d_qkv.p, d_w.p, d_st_fus.p, d_qf.p, d_kf.p, d_vf.p, M, H_k, hv_local, S, eps);
            q.wait();
            auto t2 = std::chrono::steady_clock::now();
            t_base.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            t_fus.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        double mb = median_of(t_base), mf = median_of(t_fus);
        double sp = (mf > 0.0) ? (mb / mf) : 0.0;
        std::printf("[CONV_L2_BENCH] M=%d base_3k_ms=%.4f fused_ms=%.4f speedup=%.3fx\n", M, mb, mf, sp);
    }
    suite_ok = suite_ok && sec_ok;
}

// ============================================================================
// Section 2: GDN XMX chunk prep grouped-2 byte parity & microbenchmark
// ============================================================================
void run_orig_chunk_prep(sycl::queue& q, const float* Q, const float* K, const float* g, const float* beta,
                         uint8_t* scr, int M, int H_k, int H_v, int hv_offset, float q_scale) {
    using KA = b70::GdnXmxChunkPrepKernel<b70::GDN_XMX_F16X3>;
    const int n_items = ((M + 15) / 16) * H_v;
    constexpr int WGA = 16;
    const size_t ga = static_cast<size_t>((n_items + WGA - 1) / WGA) * WGA;
    q.parallel_for(sycl::nd_range<1>(ga, WGA),
                   KA{Q, K, g, beta, scr, M, H_k, H_v, hv_offset, 0, n_items, q_scale});
}

void test_chunk_prep_g2(sycl::queue& q, bool& suite_ok) {
    constexpr int H_k = 16, H_v = 32, S = 128, ITEM_BYTES = 2304;
    const int hv_offset = 0;
    const float q_scale = 1.0f / std::sqrt(128.0f);
    const int M_max = 768;
    const size_t scr_bytes_max = static_cast<size_t>((M_max + 15) / 16) * H_v * ITEM_BYTES;

    std::mt19937 rng(773355u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ug(-0.35f, -0.01f), ub(0.05f, 0.95f);

    std::vector<float> h_Q(static_cast<size_t>(M_max) * H_k * S);
    std::vector<float> h_K(h_Q.size());
    std::vector<float> h_g(static_cast<size_t>(M_max) * H_v);
    std::vector<float> h_beta(h_g.size());
    for (auto& x : h_Q) x = nd(rng);
    for (auto& x : h_K) x = nd(rng);
    for (auto& x : h_g) x = ug(rng);
    for (auto& x : h_beta) x = ub(rng);

    DevBuf<float> d_Q(q, h_Q.size()), d_K(q, h_K.size()), d_g(q, h_g.size()), d_beta(q, h_beta.size());
    d_Q.upload(h_Q.data(), h_Q.size());
    d_K.upload(h_K.data(), h_K.size());
    d_g.upload(h_g.data(), h_g.size());
    d_beta.upload(h_beta.data(), h_beta.size());
    DevBuf<uint8_t> scr_a(q, scr_bytes_max), scr_b(q, scr_bytes_max);

    std::vector<uint8_t> pre(scr_bytes_max, 0xA5), o_a(scr_bytes_max), o_b(scr_bytes_max);
    const int Ms[] = {16, 64, 85, 256, 384, 512, 597, 768};

    bool sec_ok = true;
    std::printf("=== [2] GDN XMX ChunkPrep grouped-2 byte parity ===\n");
    for (int off : {0, H_k}) {
        for (int M : Ms) {
            if (off != 0 && M != 384 && M != 597 && M != 768) continue;
            const size_t bytes = static_cast<size_t>((M + 15) / 16) * H_v * ITEM_BYTES;
            scr_a.upload(pre.data(), bytes);
            scr_b.upload(pre.data(), bytes);
            run_orig_chunk_prep(q, d_Q.p, d_K.p, d_g.p, d_beta.p, scr_a.p, M, H_k, H_v, off, q_scale);
            q.wait();
            (void)b70::launch_gdn_xmx_chunk_prep_g2<b70::GDN_XMX_F16X3>(
                q, d_Q.p, d_K.p, d_g.p, d_beta.p, scr_b.p, M, H_k, H_v, off, q_scale);
            q.wait();
            scr_a.download(o_a.data(), bytes);
            scr_b.download(o_b.data(), bytes);
            int mc = std::memcmp(o_a.data(), o_b.data(), bytes);
            size_t diff_bytes = 0;
            for (size_t i = 0; i < bytes; ++i)
                if (o_a[i] != o_b[i]) ++diff_bytes;
            bool pass = (mc == 0) && (diff_bytes == 0);
            check(pass, "chunk_prep_g2 memcmp == 0 across all ceil(M/16)*H_v*2304 bytes");
            sec_ok = sec_ok && pass;
            std::printf("[CHUNK_PREP_G2_PARITY] M=%d hv_offset=%d bytes=%zu memcmp=%d differing_bytes=%zu %s\n",
                        M, off, bytes, mc, diff_bytes, pass ? "PASS" : "FAIL");
        }
    }

    std::printf("=== [2b] GDN XMX ChunkPrep timing (20 timed iters after 3 warmup) ===\n");
    const int Bm[] = {64, 256, 512, 597};
    for (int M : Bm) {
        std::vector<double> t_a, t_b;
        for (int i = 0; i < 3; ++i) {
            run_orig_chunk_prep(q, d_Q.p, d_K.p, d_g.p, d_beta.p, scr_a.p, M, H_k, H_v, hv_offset, q_scale);
            q.wait();
            (void)b70::launch_gdn_xmx_chunk_prep_g2<b70::GDN_XMX_F16X3>(
                q, d_Q.p, d_K.p, d_g.p, d_beta.p, scr_b.p, M, H_k, H_v, hv_offset, q_scale);
            q.wait();
        }
        for (int i = 0; i < 20; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            run_orig_chunk_prep(q, d_Q.p, d_K.p, d_g.p, d_beta.p, scr_a.p, M, H_k, H_v, hv_offset, q_scale);
            q.wait();
            auto t1 = std::chrono::steady_clock::now();
            (void)b70::launch_gdn_xmx_chunk_prep_g2<b70::GDN_XMX_F16X3>(
                q, d_Q.p, d_K.p, d_g.p, d_beta.p, scr_b.p, M, H_k, H_v, hv_offset, q_scale);
            q.wait();
            auto t2 = std::chrono::steady_clock::now();
            t_a.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            t_b.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        double ma = median_of(t_a), mb = median_of(t_b);
        double sp = (mb > 0.0) ? (ma / mb) : 0.0;
        std::printf("[CHUNK_PREP_G2_BENCH] M=%d orig_ms=%.4f g2_ms=%.4f speedup=%.3fx\n", M, ma, mb, sp);
    }
    suite_ok = suite_ok && sec_ok;
}

// ============================================================================
// Section 3: Expert-major bucketized MoE FFN (moe_pf::try_launch_moe_em_ffn)
// ============================================================================
struct Routing {
    std::vector<int32_t> exp_ids;
    std::vector<float> exp_wts;
    int hot_c = 0;
    int empty_experts = 0;
    int active_experts = 0;
};

Routing make_routing(int M, int top_k, int n_exp, int regime, uint32_t seed) {
    // regime 0: uniform; regime 1: skewed Zipf (no forced hot override);
    // regime 2: Zipf + forced hot expert 0 (c_hot = min(130, M)) + guaranteed empty tail experts.
    Routing r;
    r.exp_ids.assign(static_cast<size_t>(M) * top_k, 0);
    r.exp_wts.assign(static_cast<size_t>(M) * top_k, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> ud(1e-6, 1.0);
    std::uniform_real_distribution<float> uw(0.2f, 1.0f);

    const bool is_zipf = (regime >= 1);
    const int hot_exp = 0;
    const int target_hot = (regime == 2 && M >= 4) ? std::min(130, M) : -1;
    const int pool_lo = (target_hot >= 0) ? 1 : 0;
    const int pool_hi = (regime == 2) ? (n_exp - (n_exp >= 32 ? 8 : 2)) : n_exp;  // guaranteed empty tail experts

    for (int m = 0; m < M; ++m) {
        if (!is_zipf) {
            // Uniform distinct top-k via partial Fisher-Yates on [pool_lo, pool_hi).
            std::vector<int> perm;
            perm.reserve(pool_hi - pool_lo);
            for (int e = pool_lo; e < pool_hi; ++e) perm.push_back(e);
            for (int s = 0; s < top_k; ++s) {
                std::uniform_int_distribution<int> ui(s, static_cast<int>(perm.size()) - 1);
                int j = ui(rng);
                std::swap(perm[s], perm[j]);
                r.exp_ids[static_cast<size_t>(m) * top_k + s] = static_cast<int32_t>(perm[s]);
            }
        } else {
            // Weighted sampling without replacement with p(e) ~ 1/(e+4)^1.15.
            std::vector<int> pool;
            std::vector<double> w;
            for (int e = pool_lo; e < pool_hi; ++e) {
                pool.push_back(e);
                w.push_back(std::pow(static_cast<double>(e) + 4.0, -1.15));
            }
            for (int s = 0; s < top_k; ++s) {
                double tot = 0.0;
                for (double x : w) tot += x;
                double pick = ud(rng) * tot;
                int idx = static_cast<int>(pool.size()) - 1;
                for (int i = 0; i < static_cast<int>(pool.size()); ++i) {
                    pick -= w[i];
                    if (pick <= 0.0) { idx = i; break; }
                }
                r.exp_ids[static_cast<size_t>(m) * top_k + s] = static_cast<int32_t>(pool[idx]);
                pool.erase(pool.begin() + idx);
                w.erase(w.begin() + idx);
            }
        }
        if (target_hot >= 0 && m < target_hot) {
            r.exp_ids[static_cast<size_t>(m) * top_k + 0] = static_cast<int32_t>(hot_exp);
        }
        float wsum = 0.0f;
        for (int s = 0; s < top_k; ++s) {
            float wv = uw(rng);
            r.exp_wts[static_cast<size_t>(m) * top_k + s] = wv;
            wsum += wv;
        }
        for (int s = 0; s < top_k; ++s) r.exp_wts[static_cast<size_t>(m) * top_k + s] /= wsum;
    }

    std::vector<int> counts(n_exp, 0);
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < top_k; ++s) {
            int e = r.exp_ids[static_cast<size_t>(m) * top_k + s];
            ++counts[e];
            for (int s2 = 0; s2 < s; ++s2) {
                if (r.exp_ids[static_cast<size_t>(m) * top_k + s2] == e) {
                    check(false, "routing produced duplicate expert inside one token");
                }
            }
        }
    }
    for (int e = 0; e < n_exp; ++e) {
        if (counts[e] == 0) ++r.empty_experts;
        else ++r.active_experts;
        if (e == hot_exp) r.hot_c = counts[e];
    }
    if (target_hot >= 0) check(r.hot_c == target_hot, "hot expert count matches requested c_e");
    return r;
}

// CPU reference MoE: dequant per active expert + exact dot + SwiGLU + ascending-k combine.
void cpu_moe_oracle(uint32_t down_type, const uint8_t* wg_raw, const uint8_t* wu_raw, const uint8_t* wd_raw,
                    const float* X, const int32_t* exp_ids, const float* exp_wts, const float* out_init,
                    bool add_to_out, int M, int top_k, int FF_exp, int E, int n_exp,
                    std::vector<float>& out_cpu) {
    const int total_pairs = M * top_k;
    const size_t gu_blk_per_row = static_cast<size_t>(E / 256);
    const size_t d_blk_per_row = static_cast<size_t>(FF_exp / 256);
    const size_t gu_row_bytes = gu_blk_per_row * 144;
    const size_t d_row_bytes = d_blk_per_row * (down_type == b70::GGML_Q4_K ? 144 : 210);
    const size_t gu_exp_bytes = gu_row_bytes * FF_exp;
    const size_t d_exp_bytes = d_row_bytes * E;

    std::vector<std::vector<int>> exp_slots(n_exp);
    for (int t = 0; t < total_pairs; ++t) {
        int m = t / top_k;
        int e = exp_ids[t];
        if (e >= 0 && e < n_exp) exp_slots[e].push_back(t);
        (void)m;
    }

    std::vector<float> wg(static_cast<size_t>(FF_exp) * E);
    std::vector<float> wu(static_cast<size_t>(FF_exp) * E);
    std::vector<float> wd(static_cast<size_t>(E) * FF_exp);
    std::vector<float> slot_act(static_cast<size_t>(total_pairs) * FF_exp, 0.0f);
    std::vector<float> y_slot(static_cast<size_t>(total_pairs) * E, 0.0f);

    for (int le = 0; le < n_exp; ++le) {
        const auto& slots = exp_slots[le];
        if (slots.empty()) continue;
        const uint8_t* ge = wg_raw + static_cast<size_t>(le) * gu_exp_bytes;
        const uint8_t* ue = wu_raw + static_cast<size_t>(le) * gu_exp_bytes;
        for (int f = 0; f < FF_exp; ++f) {
            dequant_q4k_row(ge + static_cast<size_t>(f) * gu_row_bytes, E, wg.data() + static_cast<size_t>(f) * E);
            dequant_q4k_row(ue + static_cast<size_t>(f) * gu_row_bytes, E, wu.data() + static_cast<size_t>(f) * E);
        }
        for (int t : slots) {
            const float* xrow = X + static_cast<size_t>(t / top_k) * E;
            float* arow = slot_act.data() + static_cast<size_t>(t) * FF_exp;
            for (int f = 0; f < FF_exp; ++f) {
                const float* grow = wg.data() + static_cast<size_t>(f) * E;
                const float* urow = wu.data() + static_cast<size_t>(f) * E;
                float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
                float gb0 = 0.0f, gb1 = 0.0f, gb2 = 0.0f, gb3 = 0.0f;
                float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;
                float ub0 = 0.0f, ub1 = 0.0f, ub2 = 0.0f, ub3 = 0.0f;
                for (int k = 0; k < E; k += 8) {
                    ga0 += xrow[k + 0] * grow[k + 0];
                    ga1 += xrow[k + 1] * grow[k + 1];
                    ga2 += xrow[k + 2] * grow[k + 2];
                    ga3 += xrow[k + 3] * grow[k + 3];
                    gb0 += xrow[k + 4] * grow[k + 4];
                    gb1 += xrow[k + 5] * grow[k + 5];
                    gb2 += xrow[k + 6] * grow[k + 6];
                    gb3 += xrow[k + 7] * grow[k + 7];
                    ua0 += xrow[k + 0] * urow[k + 0];
                    ua1 += xrow[k + 1] * urow[k + 1];
                    ua2 += xrow[k + 2] * urow[k + 2];
                    ua3 += xrow[k + 3] * urow[k + 3];
                    ub0 += xrow[k + 4] * urow[k + 4];
                    ub1 += xrow[k + 5] * urow[k + 5];
                    ub2 += xrow[k + 6] * urow[k + 6];
                    ub3 += xrow[k + 7] * urow[k + 7];
                }
                float ga = ((ga0 + ga1) + (ga2 + ga3)) + ((gb0 + gb1) + (gb2 + gb3));
                float ua = ((ua0 + ua1) + (ua2 + ua3)) + ((ub0 + ub1) + (ub2 + ub3));
                float gv = ga / (1.0f + std::exp(-ga));
                arow[f] = gv * ua;
            }
        }
    }

    // Down projection per active expert (Q4_K or Q6_K row dequant).
    for (int le = 0; le < n_exp; ++le) {
        const auto& slots = exp_slots[le];
        if (slots.empty()) continue;
        const uint8_t* de = wd_raw + static_cast<size_t>(le) * d_exp_bytes;
        for (int e_col = 0; e_col < E; ++e_col) {
            if (down_type == b70::GGML_Q4_K)
                dequant_q4k_row(de + static_cast<size_t>(e_col) * d_row_bytes, FF_exp,
                                wd.data() + static_cast<size_t>(e_col) * FF_exp);
            else
                dequant_q6k_row(de + static_cast<size_t>(e_col) * d_row_bytes, FF_exp,
                                wd.data() + static_cast<size_t>(e_col) * FF_exp);
            const float* wrow = wd.data() + static_cast<size_t>(e_col) * FF_exp;
            for (int t : slots) {
                const float* arow = slot_act.data() + static_cast<size_t>(t) * FF_exp;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
                for (int j = 0; j < FF_exp; j += 8) {
                    s0 += arow[j + 0] * wrow[j + 0];
                    s1 += arow[j + 1] * wrow[j + 1];
                    s2 += arow[j + 2] * wrow[j + 2];
                    s3 += arow[j + 3] * wrow[j + 3];
                    s4 += arow[j + 4] * wrow[j + 4];
                    s5 += arow[j + 5] * wrow[j + 5];
                    s6 += arow[j + 6] * wrow[j + 6];
                    s7 += arow[j + 7] * wrow[j + 7];
                }
                y_slot[static_cast<size_t>(t) * E + e_col] =
                    ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
            }
        }
    }

    out_cpu.resize(static_cast<size_t>(M) * E);
    for (int m = 0; m < M; ++m) {
        for (int e_col = 0; e_col < E; ++e_col) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int t = m * top_k + k;
                sum += exp_wts[t] * y_slot[static_cast<size_t>(t) * E + e_col];
            }
            out_cpu[static_cast<size_t>(m) * E + e_col] =
                add_to_out ? (out_init[static_cast<size_t>(m) * E + e_col] + sum) : sum;
        }
    }
}

struct MoeBankSet {
    int n_exp = 0, E = 0, FF_exp = 0;
    uint32_t down_type = 0;
    std::vector<uint8_t> hg_bank, hu_bank, hd_bank;
    DevBuf<uint8_t> Wg, Wu, Wd;
    DevBuf<int32_t> d_num_items, d_item_exp, d_item_start, d_item_len, d_sorted_tok, d_slot_to_pos;
    DevBuf<float> d_work, d_sx_in, d_sx_down;
    DevBuf<sycl::half> d_p_in, d_p_down;
    DevBuf<float> d_X, d_out;
    DevBuf<int32_t> d_exp_ids;
    DevBuf<float> d_exp_wts;

    MoeBankSet() = default;
    MoeBankSet(const MoeBankSet&) = delete;
    MoeBankSet& operator=(const MoeBankSet&) = delete;

    void init(sycl::queue& q, int n_exp_, int E_, int FF_exp_, uint32_t down_type_, int max_M_, int top_k_,
              uint32_t seed) {
        n_exp = n_exp_; E = E_; FF_exp = FF_exp_; down_type = down_type_;
        const size_t gu_bytes = static_cast<size_t>(n_exp) * (E / 256) * 144 * FF_exp;
        const size_t d_bytes = static_cast<size_t>(n_exp) * (FF_exp / 256) *
                               (down_type == b70::GGML_Q4_K ? 144 : 210) * E;
        hg_bank.assign(gu_bytes, 0);
        hu_bank.assign(gu_bytes, 0);
        hd_bank.assign(d_bytes, 0);
        std::mt19937 rng(seed);
        for (int le = 0; le < n_exp; ++le) {
            make_q4k_row(hg_bank.data() + static_cast<size_t>(le) * (E / 256) * 144 * FF_exp, E * FF_exp, rng, 0.002f, 0.004f);
            make_q4k_row(hu_bank.data() + static_cast<size_t>(le) * (E / 256) * 144 * FF_exp, E * FF_exp, rng, 0.002f, 0.004f);
            if (down_type == b70::GGML_Q4_K) {
                make_q4k_row(hd_bank.data() + static_cast<size_t>(le) * (FF_exp / 256) * 144 * E,
                             E * FF_exp, rng, 0.002f, 0.004f);
            } else {
                make_q6k_row(hd_bank.data() + static_cast<size_t>(le) * (FF_exp / 256) * 210 * E,
                             E * FF_exp, rng, 0.0015f, 0.002f);
            }
        }
        Wg = DevBuf<uint8_t>(q, gu_bytes);
        Wu = DevBuf<uint8_t>(q, gu_bytes);
        Wd = DevBuf<uint8_t>(q, d_bytes);
        Wg.upload(hg_bank.data(), gu_bytes);
        Wu.upload(hu_bank.data(), gu_bytes);
        Wd.upload(hd_bank.data(), d_bytes);

        const int total_pairs_max = max_M_ * top_k_;
        const int max_items_cap = moe_pf::moe_em_max_items(total_pairs_max, n_exp) + 8;
        const int Mpad_cap = moe_pf::moe_em_mpad(total_pairs_max) + 32;
        d_num_items = DevBuf<int32_t>(q, 2);
        d_item_exp = DevBuf<int32_t>(q, static_cast<size_t>(max_items_cap));
        d_item_start = DevBuf<int32_t>(q, static_cast<size_t>(max_items_cap));
        d_item_len = DevBuf<int32_t>(q, static_cast<size_t>(max_items_cap));
        d_sorted_tok = DevBuf<int32_t>(q, static_cast<size_t>(total_pairs_max) + 16);
        d_slot_to_pos = DevBuf<int32_t>(q, static_cast<size_t>(total_pairs_max) + 16);
        d_work = DevBuf<float>(q, static_cast<size_t>(total_pairs_max) * E);
        d_sx_in = DevBuf<float>(q, static_cast<size_t>(Mpad_cap) * (E / 32));
        d_sx_down = DevBuf<float>(q, static_cast<size_t>(Mpad_cap) * (FF_exp / 32));
        d_p_in = DevBuf<sycl::half>(q, static_cast<size_t>(Mpad_cap) * E);
        d_p_down = DevBuf<sycl::half>(q, static_cast<size_t>(Mpad_cap) * FF_exp);
        d_X = DevBuf<float>(q, static_cast<size_t>(max_M_) * E);
        d_out = DevBuf<float>(q, static_cast<size_t>(max_M_) * E);
        d_exp_ids = DevBuf<int32_t>(q, static_cast<size_t>(total_pairs_max));
        d_exp_wts = DevBuf<float>(q, static_cast<size_t>(total_pairs_max));
    }

    // Host banks kept for CPU oracle reference (owned by hg_bank/hu_bank/hd_bank).
    const uint8_t* cpu_g() const { return hg_bank.data(); }
    const uint8_t* cpu_u() const { return hu_bank.data(); }
    const uint8_t* cpu_d() const { return hd_bank.data(); }

    moe_pf::MoeEmArgs make_args(int M, int top_k, bool add_to_out, float* out_ptr) {
        const int total_pairs = M * top_k;
        moe_pf::MoeEmArgs a{};
        a.w_down_type = down_type;
        a.W_gate = Wg.p;
        a.W_up = Wu.p;
        a.W_down = Wd.p;
        a.X = d_X.p;
        a.exp_ids = d_exp_ids.p;
        a.exp_wts = d_exp_wts.p;
        a.out = out_ptr;
        a.M = M;
        a.top_k = top_k;
        a.FF_exp = FF_exp;
        a.E = E;
        a.add_to_out = add_to_out;
        a.exp_lo = 0;
        a.exp_hi = n_exp;
        a.d_num_items = d_num_items.p;
        a.d_item_exp = d_item_exp.p;
        a.d_item_start = d_item_start.p;
        a.d_item_len = d_item_len.p;
        a.d_sorted_tok = d_sorted_tok.p;
        a.d_slot_to_pos = d_slot_to_pos.p;
        a.d_work = d_work.p;
        a.d_p_in = d_p_in.p;
        a.d_sx_in = d_sx_in.p;
        a.d_p_down = d_p_down.p;
        a.d_sx_down = (down_type == b70::GGML_Q4_K) ? d_sx_down.p : nullptr;
        a.max_items = moe_pf::moe_em_max_items(total_pairs, n_exp);
        a.Mpad = moe_pf::moe_em_mpad(total_pairs);
        return a;
    }
};

// Median wall time of each launch of try_launch_moe_em_ffn(), in its order. A wait follows every launch, so each stage also holds
// one submit and one wait: the sum is larger than total_ms, which has a single wait.
struct MoeStageMs {
    double plan = 0.0, gather = 0.0, gu = 0.0, down = 0.0, reduce = 0.0;
};

MoeStageMs time_moe_stages(sycl::queue& q, const moe_pf::MoeEmArgs& a, int iters) {
    using Launch = void (*)(sycl::queue&, const moe_pf::MoeEmArgs&, moe_pf::EventSink);
    const Launch launches[5] = {moe_pf::launch_moe_group_plan_em, moe_pf::launch_moe_gather_split_f16,
                                moe_pf::launch_moe_em_gate_up_swiglu_q4, moe_pf::launch_moe_em_down,
                                moe_pf::launch_moe_em_weighted_reduce};
    std::vector<double> t[5];
    q.wait();
    for (int i = 0; i < iters; ++i) {
        for (int s = 0; s < 5; ++s) {
            const auto t0 = std::chrono::steady_clock::now();
            launches[s](q, a, nullptr);
            q.wait();
            const auto t1 = std::chrono::steady_clock::now();
            t[s].push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    return {median_of(t[0]), median_of(t[1]), median_of(t[2]), median_of(t[3]), median_of(t[4])};
}

// run_one_moe_case: uploads inputs, runs GPU, optionally runs CPU oracle, reports metrics.
void run_moe_case(sycl::queue& q, MoeBankSet& bs, int M, int top_k, uint32_t down_type, int regime,
                  bool add_to_out, bool do_cpu_oracle, uint32_t seed, bool is_bench, int bench_iters,
                  bool& suite_ok) {
    const int E = bs.E, FF_exp = bs.FF_exp, n_exp = bs.n_exp;
    const size_t x_elems = static_cast<size_t>(M) * E;
    Routing rt = make_routing(M, top_k, n_exp, regime, seed);

    std::mt19937 rng(seed ^ 0x5bd1e995u);
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
    std::vector<float> h_X(x_elems), h_out_init(x_elems), h_out(x_elems);
    for (auto& x : h_X) x = ux(rng);
    for (auto& x : h_out_init) x = ux(rng);

    bs.d_X.upload(h_X.data(), x_elems);
    bs.d_exp_ids.upload(rt.exp_ids.data(), static_cast<size_t>(M) * top_k);
    bs.d_exp_wts.upload(rt.exp_wts.data(), static_cast<size_t>(M) * top_k);
    bs.d_out.upload(h_out_init.data(), x_elems);
    bs.d_work.fill_bytes(0x7F, static_cast<size_t>(M) * top_k * E * sizeof(float));

    auto a = bs.make_args(M, top_k, add_to_out, bs.d_out.p);
    bool args_ok = moe_pf::moe_em_args_ok(a);
    bool ret = moe_pf::try_launch_moe_em_ffn(q, a);
    q.wait();
    check(args_ok, "moe_em_args_ok true on valid test args");
    check(ret, "try_launch_moe_em_ffn returned true");
    if (!ret) suite_ok = false;

    if (is_bench) {
        for (int i = 0; i < 5; ++i) {   // warm-up: the clock ramp must not land on the first M
            bool ok_w = moe_pf::try_launch_moe_em_ffn(q, a);
            q.wait();
            if (!ok_w) suite_ok = false;
        }
        std::vector<double> times;
        for (int i = 0; i < bench_iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            bool ok_b = moe_pf::try_launch_moe_em_ffn(q, a);
            q.wait();
            auto t1 = std::chrono::steady_clock::now();
            if (!ok_b) suite_ok = false;
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        double ms = median_of(times);
        const MoeStageMs st = time_moe_stages(q, a, bench_iters);
        // Active-expert-only weight bytes and standard 3-GEMM FLOPs.
        const double blocks_per_exp_per_mat = static_cast<double>(FF_exp) * E / 256.0;
        const double d_blk_bytes = (down_type == b70::GGML_Q4_K) ? 144.0 : 210.0;
        const double w_bytes_per_exp = blocks_per_exp_per_mat * (144.0 + 144.0 + d_blk_bytes);
        const double active_w_bytes = static_cast<double>(rt.active_experts) * w_bytes_per_exp;
        const double gbps = (ms > 0.0) ? (active_w_bytes / (ms * 1.0e6)) : 0.0;
        const double flops = 6.0 * M * top_k * E * FF_exp;
        const double tflops = (ms > 0.0) ? (flops / (ms * 1.0e9)) : 0.0;
        const char* down_name = (down_type == b70::GGML_Q4_K) ? "Q4_K" : "Q6_K";
        const char* reg_name = (regime == 0) ? "uniform" : "zipf";
        std::printf("[MOE_EM_BENCH] down=%s M=%d regime=%s add=%d active_exp=%d/%d hot_c=%d ms=%.4f "
                    "active_weight_GB/s=%.2f TFLOP/s=%.2f\n",
                    down_name, M, reg_name, add_to_out ? 1 : 0, rt.active_experts, n_exp, rt.hot_c,
                    ms, gbps, tflops);
        std::printf("[MOE_EM_STAGES] down=%s M=%d regime=%s plan_ms=%.4f gather_ms=%.4f gu_ms=%.4f down_ms=%.4f "
                    "reduce_ms=%.4f stage_sum_ms=%.4f total_ms=%.4f\n",
                    down_name, M, reg_name, st.plan, st.gather, st.gu, st.down, st.reduce,
                    st.plan + st.gather + st.gu + st.down + st.reduce, ms);
        check(ms > 0.0, "moe_em microbench positive median ms");
        return;
    }

    bs.d_out.download(h_out.data(), x_elems);
    bool finite = true;
    for (float v : h_out) {
        if (!std::isfinite(v)) { finite = false; break; }
    }

    double max_abs = 0.0, rel_rmse = 0.0;
    bool pass = ret && args_ok && finite;
    if (do_cpu_oracle && bs.cpu_g() != nullptr) {
        std::vector<float> cpu_out;
        cpu_moe_oracle(down_type, bs.cpu_g(), bs.cpu_u(), bs.cpu_d(), h_X.data(), rt.exp_ids.data(),
                       rt.exp_wts.data(), h_out_init.data(), add_to_out, M, top_k, FF_exp, E, n_exp, cpu_out);
        double se = 0.0, ss = 0.0;
        for (size_t i = 0; i < cpu_out.size(); ++i) {
            double diff = static_cast<double>(h_out[i]) - static_cast<double>(cpu_out[i]);
            se += diff * diff;
            ss += static_cast<double>(cpu_out[i]) * cpu_out[i];
            double ad = std::fabs(diff);
            if (ad > max_abs) max_abs = ad;
        }
        rel_rmse = (ss > 1e-30) ? std::sqrt(se / ss) : std::sqrt(se);
        if (!(rel_rmse < 2.0e-2)) pass = false;
    }
    check(pass, "MoE EM parity: finite outputs and rel_rmse < 2e-2 vs CPU oracle");
    suite_ok = suite_ok && pass;
    const char* down_name = (down_type == b70::GGML_Q4_K) ? "Q4_K" : "Q6_K";
    const char* reg_name = (regime == 0) ? "uniform" : (regime == 1 ? "zipf" : "zipf_hot_empty");
    std::printf("[MOE_EM_PARITY] down=%s E=%d FF=%d n_exp=%d top_k=%d M=%d regime=%s add=%d hot_c=%d empty=%d "
                "active=%d max_abs=%.5f rel_rmse=%.6f finite=%d oracle=%d %s\n",
                down_name, E, FF_exp, n_exp, top_k, M, reg_name, add_to_out ? 1 : 0, rt.hot_c,
                rt.empty_experts, rt.active_experts, max_abs, rel_rmse, finite ? 1 : 0,
                do_cpu_oracle ? 1 : 0, pass ? "PASS" : "FAIL");
}

void test_moe_em(sycl::queue& q, bool& suite_ok) {
    std::printf("=== [3] MoE expert-major FFN (moe_pf) parity & microbench ===\n");
    check(moe_pf::kMoeEmGroupRows == 32, "kMoeEmGroupRows == 32");
    check(moe_pf::moe_em_mpad(512) == 544 && moe_pf::moe_em_mpad(513) == 560, "moe_em_mpad leaves at least 32 rows");

    // Host-only negative checks of moe_em_args_ok (isolated per guard).
    {
        moe_pf::MoeEmArgs bad{};
        bad.w_down_type = b70::GGML_Q4_K;
        bad.E = 250;  // not a multiple of 256
        bad.FF_exp = 256;
        check(!moe_pf::moe_em_args_ok(bad), "moe_em_args_ok rejects E=250 and null pointers");

        // Signed-zero ULP self-check (-0.0f vs +0.0f must be non-zero diff).
        check(ulp_diff(-0.0f, +0.0f) == 0 ? false : true, "ulp_diff distinguishes -0.0f from +0.0f");
    }

    // (A) Small sanity shapes: E=256, FF=256, n_exp=16, top_k=2, M in {1, 16, 33, 64}.
    {
        const int E = 256, FF = 256, n_exp = 16, top_k = 2, max_M = 64;
        for (uint32_t dt : {uint32_t(b70::GGML_Q4_K), uint32_t(b70::GGML_Q6_K)}) {
            MoeBankSet bs;
            bs.init(q, n_exp, E, FF, dt, max_M, top_k, 101u + dt);
            // Isolated negative-arg checks starting from a valid MoeEmArgs struct.
            {
                const int M_neg = 16;
                auto base = bs.make_args(M_neg, top_k, false, bs.d_out.p);
                check(moe_pf::moe_em_args_ok(base), "moe_em_args_ok accepts valid baseline struct");

                auto bad_align = base;
                bad_align.d_p_in = reinterpret_cast<sycl::half*>(reinterpret_cast<uint8_t*>(base.d_p_in) + 2);
                check(!moe_pf::moe_em_args_ok(bad_align), "moe_em_args_ok rejects unaligned d_p_in");

                auto bad_p_overlap = base;
                bad_p_overlap.d_p_down = base.d_p_in;
                check(!moe_pf::moe_em_args_ok(bad_p_overlap), "moe_em_args_ok rejects overlapping d_p_in/d_p_down");

                if (dt == b70::GGML_Q4_K) {
                    auto bad_sx_overlap = base;
                    bad_sx_overlap.d_sx_down = base.d_sx_in;
                    check(!moe_pf::moe_em_args_ok(bad_sx_overlap), "moe_em_args_ok rejects overlapping d_sx_in/d_sx_down");
                }
            }
            // num_items == 0 test: all exp_ids outside [exp_lo, exp_hi).
            {
                const int M_z = 32;
                const size_t x_elems = static_cast<size_t>(M_z) * E;
                std::vector<float> h_X(x_elems, 0.5f), h_init(x_elems, 3.25f), h_out(x_elems, -1.0f);
                std::vector<int32_t> h_ids(static_cast<size_t>(M_z) * top_k, n_exp + 3);
                std::vector<float> h_wts(static_cast<size_t>(M_z) * top_k, 0.5f);
                bs.d_X.upload(h_X.data(), x_elems);
                bs.d_exp_ids.upload(h_ids.data(), h_ids.size());
                bs.d_exp_wts.upload(h_wts.data(), h_wts.size());
                for (bool add : {false, true}) {
                    bs.d_out.upload(h_init.data(), x_elems);
                    auto a = bs.make_args(M_z, top_k, add, bs.d_out.p);
                    bool ok_launch = moe_pf::try_launch_moe_em_ffn(q, a);
                    q.wait();
                    bs.d_out.download(h_out.data(), x_elems);
                    const float expect = add ? 3.25f : 0.0f;
                    bool match = ok_launch;
                    for (float v : h_out) {
                        if (v != expect) { match = false; break; }
                    }
                    check(match, "moe_em num_items==0 preserves residual (add=1) or zeroes out (add=0)");
                    suite_ok = suite_ok && match;
                }
            }
            const int Ms[] = {1, 16, 33, 64};
            int idx = 0;
            for (int M : Ms) {
                for (int reg = 0; reg < 2; ++reg) {
                    bool add = ((idx++) % 2) != 0;
                    run_moe_case(q, bs, M, top_k, dt, reg, add, true, 1000u + M * 17u + dt + reg,
                                 false, 0, suite_ok);
                }
            }
            // Explicit add_to_out=false and add_to_out=true pair on M=33.
            run_moe_case(q, bs, 33, top_k, dt, 1, false, true, 33001u + dt, false, 0, suite_ok);
            run_moe_case(q, bs, 33, top_k, dt, 1, true, true, 33001u + dt, false, 0, suite_ok);
        }
    }

    // (B) Real geometry E=2048, FF_exp=512, top_k=8:
    //   - n_exp=64 banks for fast full CPU-oracle parity across all 6 ragged Ms, both down types,
    //     both add_to_out settings, uniform & Zipf+hot(130 rows: 5 items)+empty routing.
    {
        const int E = 2048, FF = 512, n_exp = 64, top_k = 8, max_M = 597;
        const int Ms[] = {64, 85, 256, 444, 512, 597};
        for (uint32_t dt : {uint32_t(b70::GGML_Q4_K), uint32_t(b70::GGML_Q6_K)}) {
            MoeBankSet bs;
            bs.init(q, n_exp, E, FF, dt, max_M, top_k, 202u + dt);
            for (int i = 0; i < 6; ++i) {
                int M = Ms[i];
                // Alternate add_to_out across Ms and cover both values in each regime family.
                run_moe_case(q, bs, M, top_k, dt, 0, (i % 2) == 0, true, 5000u + M + dt, false, 0, suite_ok);
                run_moe_case(q, bs, M, top_k, dt, 2, (i % 2) == 1, true, 9000u + M + dt, false, 0, suite_ok);
            }
        }
    }

    //   - n_exp=256 real MiniCPM-o 5.5 geometry: parity spot checks + full GPU timing microbench
    //     for both Q4_K and Q6_K Down across all 6 lengths and uniform & Zipf routing.
    {
        const int E = 2048, FF = 512, n_exp = 256, top_k = 8, max_M = 597;
        const int Ms[] = {64, 85, 256, 444, 512, 597};
        for (uint32_t dt : {uint32_t(b70::GGML_Q4_K), uint32_t(b70::GGML_Q6_K)}) {
            MoeBankSet bs;
            bs.init(q, n_exp, E, FF, dt, max_M, top_k, 303u + dt);
            run_moe_case(q, bs, 64, top_k, dt, 0, false, true, 64001u + dt, false, 0, suite_ok);
            run_moe_case(q, bs, 85, top_k, dt, 2, true, true, 85002u + dt, false, 0, suite_ok);
            for (int M : Ms) {
                run_moe_case(q, bs, M, top_k, dt, 0, false, false, 70000u + M + dt, true, 10, suite_ok);
                run_moe_case(q, bs, M, top_k, dt, 1, false, false, 80000u + M + dt, true, 10, suite_ok);
            }
        }
    }
}

}  // namespace

int main() {
    int rc = 0;
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
        std::printf("W75M5K GPU test device: %s (in_order=%d)\n",
                    q.get_device().get_info<sycl::info::device::name>().c_str(),
                    q.is_in_order() ? 1 : 0);

        bool conv_ok = true, g2_ok = true, moe_ok = true;
        test_conv_l2(q, conv_ok);
        test_chunk_prep_g2(q, g2_ok);
        test_moe_em(q, moe_ok);
        q.wait();

        const bool all_ok = (g_fails == 0) && conv_ok && g2_ok && moe_ok;
        std::printf("W75M5K_GPU_SUMMARY checks=%d fails=%d conv_l2=%s chunk_prep_g2=%s moe_em=%s %s\n",
                    g_checks, g_fails, conv_ok ? "PASS" : "FAIL", g2_ok ? "PASS" : "FAIL",
                    moe_ok ? "PASS" : "FAIL", all_ok ? "PASS" : "FAIL");
        rc = all_ok ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        rc = 2;
    } catch (...) {
        std::fprintf(stderr, "Unknown non-SYCL exception caught\n");
        rc = 3;
    }
    std::fflush(stdout);
    std::fflush(stderr);
    return rc;
}
