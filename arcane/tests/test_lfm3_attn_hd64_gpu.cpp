// Wave-LFM2: decoupled standalone AOT GPU test + microbenchmark for arcane/src/models/lfm3_attn_hd64.hpp.
// Includes ONLY lfm3_attn_hd64.hpp + <sycl/sycl.hpp> (no xe2_gemv.hpp / xe2_ops.hpp / lfm3_graph.hpp).
// The 0-ULP oracle is a verbatim copy of launch_gqa_attn_kernel<Q8_KV, 16, false> from
// arcane/include/kernels/norm_hc/xe2_ops.hpp (lines 914-1012), wrapped in namespace ref_oracle with a local
// pass-through prof_emit so the kernel body below is unchanged.
//
// Build (run from /home/steve/llm-optimizations/arcane, Card 0):
//   INCS="-Iinclude -Iinclude/runtime -Iinclude/loaders -Iinclude/kernels/dpas -Iinclude/kernels/moe -Iinclude/kernels/attention -Iinclude/kernels/ssm -Iinclude/kernels/norm_hc -Iinclude/kernels/quant -Iinclude/kernels/sampling"
//   Syntax-only:
//     icpx -fsycl -std=c++20 -fsyntax-only -Wall -Wextra -Werror -Wno-deprecated-declarations $INCS tests/test_lfm3_attn_hd64_gpu.cpp
//   AOT (BK_V=32 bench sweep enabled via B70_LFM3_ATTN_HD64_BENCH_SWEEP defined in this TU):
//     icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O3 -Wall -Wextra -Werror -Wno-overriding-option -Wno-pass-failed -Wno-deprecated-declarations -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -mavx2 -mfma -fno-math-errno $INCS tests/test_lfm3_attn_hd64_gpu.cpp -ldl -pthread -o /tmp/test_lfm3_attn_hd64_gpu
//   Run:
//     ONEAPI_DEVICE_SELECTOR=level_zero:0 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 timeout 300 /tmp/test_lfm3_attn_hd64_gpu [--skip-bench|--bench-only]

#include <sycl/sycl.hpp>

#ifndef B70_LFM3_ATTN_HD64_BENCH_SWEEP
#define B70_LFM3_ATTN_HD64_BENCH_SWEEP
#endif
#include "../src/models/lfm3_attn_hd64.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace ref_oracle {

// Pass-through replacement for b70::prof_emit so xe2_ops.hpp is not needed.
inline sycl::event prof_emit(sycl::event ev) { return ev; }

template <bool Q8_KV, int NSG, bool WIDE>
inline void launch_gqa_attn_kernel(
    sycl::queue& q,
    const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out,
    int M, int pos0,
    const int32_t* d_slot, const int32_t* d_pos, int slot_ctx,
    int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window
) {
    constexpr int SG = 16;
    constexpr int MAX_HD_PER_LANE = 32;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_blks = kv_dim / 32;
    const int hd_blks = head_dim / 32;
    const int gqa_ratio = n_heads / n_kv_heads;
    const int total_wg = M * n_heads;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * head_dim, h);

        h.parallel_for(
            sycl::nd_range<1>(total_wg * NSG * SG, NSG * SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                int wg_id = static_cast<int>(it.get_group(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int m = wg_id / n_heads;
                int qh = wg_id % n_heads;
                int kvh = qh / gqa_ratio;

                int seq_len = WIDE ? (d_pos[m] + 1) : (pos0 + m + 1);
                size_t base_pos = WIDE ? (static_cast<size_t>(d_slot[m]) * slot_ctx) : 0u;
                int t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;

                const float* qptr = Q + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                float q_reg[MAX_HD_PER_LANE];
                float acc[MAX_HD_PER_LANE];
                int n_per_lane = head_dim / SG;
                for (int j = 0; j < n_per_lane; ++j) {
                    q_reg[j] = qptr[lane + j * SG];
                    acc[j] = 0.0f;
                }

                float max_s = -1e38f;
                float sum_e = 0.0f;

                for (int t = t_start + sg_id; t < seq_len; t += NSG) {
                    size_t tg = base_pos + static_cast<size_t>(t);
                    size_t kv_off = tg * kv_dim + static_cast<size_t>(kvh) * head_dim;
                    float dot = 0.0f;
                    if constexpr (!Q8_KV) {
                        const sycl::half* kp = k_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                    } else {
                        const int8_t* kp = k_q8 + kv_off;
                        const sycl::half* ksp = k_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                        }
                    }
                    float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;

                    float new_max = (score > max_s) ? score : max_s;
                    float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
                    float beta = sycl::exp(score - new_max);
                    sum_e = sum_e * alpha + beta;
                    max_s = new_max;

                    if constexpr (!Q8_KV) {
                        const sycl::half* vp = v_f16 + kv_off;
                        for (int j = 0; j < n_per_lane; ++j) acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                    } else {
                        const int8_t* vp = v_q8 + kv_off;
                        const sycl::half* vsp = v_sc + tg * kv_blks + static_cast<size_t>(kvh) * hd_blks;
                        for (int j = 0; j < n_per_lane; ++j) {
                            int d = lane + j * SG;
                            acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                        }
                    }
                }

                if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
                for (int j = 0; j < n_per_lane; ++j) sout[sg_id * head_dim + lane + j * SG] = acc[j];
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float g_max = -1e38f;
                    for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
                    float g_sum = 0.0f, w[NSG];
                    for (int s = 0; s < NSG; ++s) {
                        w[s] = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                        g_sum += ssum[s] * w[s];
                    }
                    float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
                    float* optr = out + (static_cast<size_t>(m) * n_heads + qh) * head_dim;
                    for (int j = 0; j < n_per_lane; ++j) {
                        int d = lane + j * SG;
                        float val = 0.0f;
                        for (int s = 0; s < NSG; ++s) val += sout[s * head_dim + d] * w[s];
                        optr[d] = val * inv_sum;
                    }
                }
            }
        );
    }));
}

}  // namespace ref_oracle

namespace {

namespace m = b70::lfm3::attn_hd64;
using Clock = std::chrono::steady_clock;

// LFM2.5 attention geometry.
constexpr int kNH = 32;
constexpr int kNKH = 8;
constexpr int kHD = 64;
constexpr int kGQA = kNH / kNKH;
constexpr int kKvDim = kNKH * kHD;     // 512
constexpr int kKvBlks = kKvDim / 32;   // 16
constexpr int kHdBlks = kHD / 32;      // 2
constexpr int kQRowFloats = kNH * kHD; // 2048 floats per M row
constexpr float kScale = 1.0f / 8.0f;
constexpr size_t kTCap = 33280;        // > max pos0 (32768) + max M (256), with room for poisoned tails
constexpr size_t kScratchFloats = size_t(8) * 1024 * 1024;  // 8M floats (32 MiB) decode scratch

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 60) std::cerr << "FAIL: " << what << "\n";
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        uint64_t z = x * 0x2545F4914F6CDD1Dull;
        z ^= z >> 33;
        return z;
    }
    float next_float_sym(float scale) {
        const uint32_t u = static_cast<uint32_t>(next_u64() >> 40);
        return (static_cast<float>(u) * (1.0f / 8388607.0f) - 1.0f) * scale;
    }
};

float half_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

uint16_t float_to_half_bits(float f) {
    const sycl::half h = static_cast<sycl::half>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

// Explicit 64-byte-aligned device buffer over sycl::malloc_device; freed via sycl::free on destruction.
struct DevMem {
    sycl::context ctx;
    void* raw = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DevMem(sycl::queue& q, size_t nbytes) : ctx(q.get_context()), bytes(nbytes) {
        raw = sycl::malloc_device(nbytes + 128u, q.get_device(), ctx);
        if (!raw) throw std::bad_alloc();
        const uintptr_t p = reinterpret_cast<uintptr_t>(raw);
        ptr = reinterpret_cast<void*>((p + 63u) & ~uintptr_t(63u));
    }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
    ~DevMem() {
        if (raw) sycl::free(raw, ctx);
    }
    template <typename T>
    T* as() {
        return static_cast<T*>(ptr);
    }
};

struct Buffers {
    DevMem q, kf, vf, kq, vq, ksc, vsc;
    DevMem out_ref, out_test, scratch, flush;

    explicit Buffers(sycl::queue& qq)
        : q(qq, size_t(256) * kQRowFloats * sizeof(float)),
          kf(qq, kTCap * kKvDim * sizeof(uint16_t)),
          vf(qq, kTCap * kKvDim * sizeof(uint16_t)),
          kq(qq, kTCap * kKvDim),
          vq(qq, kTCap * kKvDim),
          ksc(qq, kTCap * kKvBlks * sizeof(uint16_t)),
          vsc(qq, kTCap * kKvBlks * sizeof(uint16_t)),
          out_ref(qq, size_t(256) * kQRowFloats * sizeof(float)),
          out_test(qq, size_t(256) * kQRowFloats * sizeof(float)),
          scratch(qq, kScratchFloats * sizeof(float)),
          flush(qq, size_t(64) * 1024 * 1024) {
    }
};

struct HostData {
    std::vector<float> q;
    std::vector<uint16_t> kf, vf, ksc, vsc;
    std::vector<int8_t> kq, vq;
};

void fill_random_host(HostData& h, Rng& rng) {
    h.q.resize(size_t(256) * kQRowFloats);
    h.kf.resize(kTCap * kKvDim);
    h.vf.resize(kTCap * kKvDim);
    h.kq.resize(kTCap * kKvDim);
    h.vq.resize(kTCap * kKvDim);
    h.ksc.resize(kTCap * kKvBlks);
    h.vsc.resize(kTCap * kKvBlks);
    for (float& f : h.q) f = rng.next_float_sym(1.5f);
    for (uint16_t& u : h.kf) u = float_to_half_bits(rng.next_float_sym(2.0f));
    for (uint16_t& u : h.vf) u = float_to_half_bits(rng.next_float_sym(2.0f));
    for (int8_t& c : h.kq) c = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 255u) - 127);
    for (int8_t& c : h.vq) c = static_cast<int8_t>(static_cast<int>(rng.next_u64() % 255u) - 127);
    for (uint16_t& u : h.ksc) {
        const float u01 = static_cast<float>(rng.next_u64() >> 40) * (1.0f / 16777215.0f);
        u = float_to_half_bits(0.02f + 0.03f * u01);
    }
    for (uint16_t& u : h.vsc) {
        const float u01 = static_cast<float>(rng.next_u64() >> 40) * (1.0f / 16777215.0f);
        u = float_to_half_bits(0.02f + 0.03f * u01);
    }
}

void upload_q(sycl::queue& q, Buffers& b, const HostData& h) {
    q.memcpy(b.q.ptr, h.q.data(), h.q.size() * sizeof(float)).wait_and_throw();
}

void upload_kv(sycl::queue& q, Buffers& b, const HostData& h) {
    q.memcpy(b.kf.ptr, h.kf.data(), h.kf.size() * sizeof(uint16_t)).wait_and_throw();
    q.memcpy(b.vf.ptr, h.vf.data(), h.vf.size() * sizeof(uint16_t)).wait_and_throw();
    q.memcpy(b.kq.ptr, h.kq.data(), h.kq.size() * sizeof(int8_t)).wait_and_throw();
    q.memcpy(b.vq.ptr, h.vq.data(), h.vq.size() * sizeof(int8_t)).wait_and_throw();
    q.memcpy(b.ksc.ptr, h.ksc.data(), h.ksc.size() * sizeof(uint16_t)).wait_and_throw();
    q.memcpy(b.vsc.ptr, h.vsc.data(), h.vsc.size() * sizeof(uint16_t)).wait_and_throw();
}

void upload_all(sycl::queue& q, Buffers& b, const HostData& h) {
    upload_q(q, b, h);
    upload_kv(q, b, h);
}

// Poison KV rows [r0, r1) with quiet NaN scales (Q8) or NaN K/V half values (FP16).
void poison_kv_rows(sycl::queue& q, Buffers& b, size_t r0, size_t r1, bool q8_kv) {
    if (r1 <= r0) return;
    const size_t nrows = r1 - r0;
    if (q8_kv) {
        std::vector<uint16_t> nan_sc(nrows * kKvBlks, 0x7E00u);
        std::vector<int8_t> junk_code(nrows * kKvDim, static_cast<int8_t>(127));
        q.memcpy(b.ksc.as<uint16_t>() + r0 * kKvBlks, nan_sc.data(), nan_sc.size() * sizeof(uint16_t)).wait_and_throw();
        q.memcpy(b.vsc.as<uint16_t>() + r0 * kKvBlks, nan_sc.data(), nan_sc.size() * sizeof(uint16_t)).wait_and_throw();
        q.memcpy(b.kq.as<int8_t>() + r0 * kKvDim, junk_code.data(), junk_code.size()).wait_and_throw();
        q.memcpy(b.vq.as<int8_t>() + r0 * kKvDim, junk_code.data(), junk_code.size()).wait_and_throw();
    } else {
        std::vector<uint16_t> nan_kv(nrows * kKvDim, 0x7E00u);
        q.memcpy(b.kf.as<uint16_t>() + r0 * kKvDim, nan_kv.data(), nan_kv.size() * sizeof(uint16_t)).wait_and_throw();
        q.memcpy(b.vf.as<uint16_t>() + r0 * kKvDim, nan_kv.data(), nan_kv.size() * sizeof(uint16_t)).wait_and_throw();
    }
}

struct KvPtrs {
    const sycl::half *kf = nullptr, *vf = nullptr, *ksc = nullptr, *vsc = nullptr;
    const int8_t *kq = nullptr, *vq = nullptr;
};

template <bool Q8_KV>
KvPtrs kv_ptrs(Buffers& b) {
    KvPtrs p;
    if constexpr (Q8_KV) {
        p.kq = b.kq.as<int8_t>();
        p.vq = b.vq.as<int8_t>();
        p.ksc = b.ksc.as<sycl::half>();
        p.vsc = b.vsc.as<sycl::half>();
    } else {
        p.kf = b.kf.as<sycl::half>();
        p.vf = b.vf.as<sycl::half>();
    }
    return p;
}

template <bool Q8_KV>
void launch_legacy(sycl::queue& q, const float* Qp, const KvPtrs& kv, float* out, int M, int pos0) {
    ref_oracle::launch_gqa_attn_kernel<Q8_KV, 16, false>(
        q, Qp, kv.kf, kv.vf, kv.kq, kv.ksc, kv.vq, kv.vsc, out, M, pos0,
        nullptr, nullptr, 0, kNH, kNKH, kHD, kScale, /*swa_window=*/0);
}

template <bool Q8_KV>
void launch_exact(sycl::queue& q, const float* Qp, const KvPtrs& kv, float* out, int M, int pos0) {
    m::launch_exact_hd64<Q8_KV>(q, Qp, kv.kf, kv.vf, kv.kq, kv.ksc, kv.vq, kv.vsc,
                                out, M, pos0, kNH, kNKH, kScale);
}

template <bool Q8_KV, int BK_V>
void launch_fa2(sycl::queue& q, const float* Qp, const KvPtrs& kv, float* out, int M, int pos0) {
    m::launch_fa2_hd64<Q8_KV, BK_V>(q, Qp, kv.kf, kv.vf, kv.kq, kv.ksc, kv.vq, kv.vsc,
                                    out, M, pos0, kNH, kNKH, kScale);
}

template <bool Q8_KV>
void launch_dec(sycl::queue& q, Buffers& b, const KvPtrs& kv, float* out, int M, int pos0,
                int max_splits, int override_splits) {
    m::launch_decode_hd64_split<Q8_KV>(q, b.q.as<float>(), kv.kf, kv.vf, kv.kq, kv.ksc, kv.vq, kv.vsc,
                                       out, M, pos0, kNH, kNKH, kScale, b.scratch.as<float>(),
                                       kScratchFloats, max_splits, override_splits);
}

// Two-pass CPU attention reference (FP64 with AccT=double, or FP32 with AccT=float), causal rows 0..pos0+m.
// Q8 layout matches oracle: code at t*kKvDim + kvh*kHD + d, scale at t*kKvBlks + kvh*kHdBlks + (d >> 5).
// fp16_operands: Q and the dequantized Q8 K/V are clamped to +-65504 and rounded to FP16, as in the FA2 kernel.
float to_fp16_clamped(float v) { return static_cast<float>(static_cast<sycl::half>(std::clamp(v, -65504.0f, 65504.0f))); }

template <bool Q8_KV, typename AccT>
void cpu_attn_ref(const HostData& h, int M, int pos0, bool fp16_operands, std::vector<float>& out) {
    out.assign(size_t(M) * kQRowFloats, 0.0f);
    std::vector<AccT> scores(static_cast<size_t>(pos0 + M + 2));
    const size_t kv_stride = kKvDim;
    const size_t sc_stride = kKvBlks;

    for (int m_idx = 0; m_idx < M; ++m_idx) {
        const int seq_len = pos0 + m_idx + 1;
        for (int qh = 0; qh < kNH; ++qh) {
            const int kvh = qh / kGQA;
            float qv[kHD];
            const size_t q_off = (static_cast<size_t>(m_idx) * kNH + qh) * kHD;
            for (int d = 0; d < kHD; ++d) {
                float v = h.q[q_off + d];
                if (fp16_operands) v = to_fp16_clamped(v);
                qv[d] = v;
            }

            for (int t = 0; t < seq_len; ++t) {
                const size_t k_off = static_cast<size_t>(t) * kv_stride + static_cast<size_t>(kvh) * kHD;
                const size_t sc_off = static_cast<size_t>(t) * sc_stride + static_cast<size_t>(kvh) * kHdBlks;
                AccT s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                if constexpr (!Q8_KV) {
                    const uint16_t* kp = h.kf.data() + k_off;
                    for (int d = 0; d < kHD; d += 4) {
                        s0 += AccT(qv[d]) * AccT(half_bits_to_float(kp[d]));
                        s1 += AccT(qv[d + 1]) * AccT(half_bits_to_float(kp[d + 1]));
                        s2 += AccT(qv[d + 2]) * AccT(half_bits_to_float(kp[d + 2]));
                        s3 += AccT(qv[d + 3]) * AccT(half_bits_to_float(kp[d + 3]));
                    }
                } else {
                    const int8_t* kp = h.kq.data() + k_off;
                    const uint16_t* ksp = h.ksc.data() + sc_off;
                    for (int d = 0; d < kHD; d += 4) {
                        auto deq_k = [&](int dd) -> float {
                            const float kv = half_bits_to_float(ksp[dd >> 5]) * static_cast<float>(kp[dd]);
                            return fp16_operands ? to_fp16_clamped(kv) : kv;
                        };
                        const float k0 = deq_k(d);
                        const float k1 = deq_k(d + 1);
                        const float k2 = deq_k(d + 2);
                        const float k3 = deq_k(d + 3);
                        s0 += AccT(qv[d]) * AccT(k0);
                        s1 += AccT(qv[d + 1]) * AccT(k1);
                        s2 += AccT(qv[d + 2]) * AccT(k2);
                        s3 += AccT(qv[d + 3]) * AccT(k3);
                    }
                }
                scores[t] = ((s0 + s1) + (s2 + s3)) * AccT(kScale);
            }

            AccT m_max = scores[0];
            for (int t = 1; t < seq_len; ++t) {
                if (scores[t] > m_max) m_max = scores[t];
            }
            AccT acc[kHD] = {};
            AccT sum = 0;
            for (int t = 0; t < seq_len; ++t) {
                const AccT w = std::exp(scores[t] - m_max);
                sum += w;
                const size_t v_off = static_cast<size_t>(t) * kv_stride + static_cast<size_t>(kvh) * kHD;
                const size_t sc_off = static_cast<size_t>(t) * sc_stride + static_cast<size_t>(kvh) * kHdBlks;
                if constexpr (!Q8_KV) {
                    const uint16_t* vp = h.vf.data() + v_off;
                    for (int d = 0; d < kHD; ++d) acc[d] += w * AccT(half_bits_to_float(vp[d]));
                } else {
                    const int8_t* vp = h.vq.data() + v_off;
                    const uint16_t* vsp = h.vsc.data() + sc_off;
                    for (int d = 0; d < kHD; ++d) {
                        const float vv = half_bits_to_float(vsp[d >> 5]) * static_cast<float>(vp[d]);
                        acc[d] += w * AccT(fp16_operands ? to_fp16_clamped(vv) : vv);
                    }
                }
            }
            const AccT inv_sum = (sum > AccT(0)) ? (AccT(1) / sum) : AccT(0);
            for (int d = 0; d < kHD; ++d) out[q_off + d] = static_cast<float>(acc[d] * inv_sum);
        }
    }
}

struct CmpStats {
    double rel_l2 = 0.0;
    int nonfinite = 0;
    size_t word_diffs = 0;
};

CmpStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    CmpStats cs;
    long double diff2 = 0.0L, ref2 = 0.0L;
    const size_t n = got.size();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) ++cs.nonfinite;
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) ++cs.word_diffs;
        const long double d = static_cast<long double>(got[i]) - static_cast<long double>(ref[i]);
        diff2 += d * d;
        const long double r = static_cast<long double>(ref[i]);
        ref2 += r * r;
    }
    if (cs.nonfinite > 0 || !std::isfinite(static_cast<double>(diff2))) {
        cs.rel_l2 = std::numeric_limits<double>::infinity();
    } else {
        const double denom = std::sqrt(static_cast<double>(ref2));
        cs.rel_l2 = std::sqrt(static_cast<double>(diff2)) / (denom > 1e-30 ? denom : 1e-30);
    }
    return cs;
}

std::vector<float> read_out(sycl::queue& q, const DevMem& dev, size_t nfloats) {
    std::vector<float> v(nfloats);
    q.memcpy(v.data(), dev.ptr, nfloats * sizeof(float)).wait_and_throw();
    return v;
}

void fill_device_out(sycl::queue& q, DevMem& dev, size_t nfloats, uint32_t pattern) {
    std::vector<uint32_t> tmp(nfloats, pattern);
    q.memcpy(dev.ptr, tmp.data(), nfloats * sizeof(uint32_t)).wait_and_throw();
}

void run_exact_hd64_suite(sycl::queue& q, Buffers& b, bool q8_kv, HostData& h, Rng& rng) {
    const std::string tag = q8_kv ? " [Q8_KV=true]" : " [Q8_KV=false]";

    auto run_pair_and_memcmp = [&](int M, int pos0, const std::string& label) {
        const size_t nf = static_cast<size_t>(M) * kQRowFloats;
        fill_device_out(q, b.out_ref, nf, 0xAAAAAAAAu);
        fill_device_out(q, b.out_test, nf, 0xBBBBBBBBu);
        if (q8_kv) {
            const KvPtrs k = kv_ptrs<true>(b);
            launch_legacy<true>(q, b.q.as<float>(), k, b.out_ref.as<float>(), M, pos0);
            launch_exact<true>(q, b.q.as<float>(), k, b.out_test.as<float>(), M, pos0);
        } else {
            const KvPtrs k = kv_ptrs<false>(b);
            launch_legacy<false>(q, b.q.as<float>(), k, b.out_ref.as<float>(), M, pos0);
            launch_exact<false>(q, b.q.as<float>(), k, b.out_test.as<float>(), M, pos0);
        }
        q.wait_and_throw();
        const std::vector<float> got = read_out(q, b.out_test, nf);
        const std::vector<float> ref = read_out(q, b.out_ref, nf);
        const CmpStats cs = compare_f32(got, ref);
        check(cs.word_diffs == 0 && cs.nonfinite == 0, label + tag + " memcmp!=0 word_diffs=" +
              std::to_string(cs.word_diffs) + " nonfinite=" + std::to_string(cs.nonfinite));
    };

    // 1. Main exact grid: M in {1,2,7,8,32,33,255,256}, pos0 in {0,1,15,16,31,127,128,511,2048}.
    fill_random_host(h, rng);
    upload_all(q, b, h);
    for (int M : {1, 2, 7, 8, 32, 33, 255, 256}) {
        for (int pos0 : {0, 1, 15, 16, 31, 127, 128, 511, 2048}) {
            run_pair_and_memcmp(M, pos0, "ExactHd64 M=" + std::to_string(M) + " pos0=" + std::to_string(pos0));
        }
    }

    // 2a. Subnormals (FP32 subnormal Q, FP16 subnormal K/V and Q8 subnormal scales).
    fill_random_host(h, rng);
    const float denorm = std::numeric_limits<float>::denorm_min();
    for (size_t i = 0; i < h.q.size(); ++i) {
        if (i % 3 != 0) {
            const int mag = 1 + static_cast<int>(i % 64u);
            h.q[i] = (i % 7 == 0) ? -denorm * static_cast<float>(mag) : denorm * static_cast<float>(mag);
        }
    }
    const uint16_t sub_h_bits[] = {0x0001u, 0x0002u, 0x0003u, 0x03FFu, 0x8001u, 0x8003u, 0x83FFu};
    for (size_t i = 0; i < h.kf.size(); ++i) {
        if (i % 5 == 0) {
            const uint16_t bits = sub_h_bits[(i / 5) % 7];
            h.kf[i] = bits;
            h.vf[i] = sub_h_bits[(i / 5 + 3) % 7];
        }
    }
    for (size_t i = 0; i < h.ksc.size(); ++i) {
        if (i % 7 == 0) {
            h.ksc[i] = sub_h_bits[(i / 7) % 5];
            h.vsc[i] = sub_h_bits[(i / 7 + 2) % 5];
        }
    }
    upload_all(q, b, h);
    for (int M : {1, 7, 8, 32, 33}) {
        for (int pos0 : {0, 15, 16, 128, 511}) {
            run_pair_and_memcmp(M, pos0, "ExactHd64 subnormals M=" + std::to_string(M) + " pos0=" + std::to_string(pos0));
        }
    }

    // 2b. Negative-zero (-0.0f) values in Q, K/V and Q8 scales.
    fill_random_host(h, rng);
    for (size_t i = 0; i < h.q.size(); ++i) if (i % 7 == 0) h.q[i] = -0.0f;
    for (size_t i = 0; i < h.kf.size(); ++i) {
        if (i % 5 == 0) { h.kf[i] = 0x8000u; h.vf[i] = 0x8000u; }
    }
    for (size_t i = 0; i < h.ksc.size(); ++i) {
        if (i % 11 == 0) { h.ksc[i] = 0x8000u; h.vsc[i] = 0x8000u; }
    }
    upload_all(q, b, h);
    for (int M : {1, 2, 8, 32, 33}) {
        for (int pos0 : {0, 15, 16, 127}) {
            run_pair_and_memcmp(M, pos0, "ExactHd64 -0.0f M=" + std::to_string(M) + " pos0=" + std::to_string(pos0));
        }
    }

    // 2c. Tied scores: K rows periodic with period 1 and period 3 (exact score ties, distinct V rows).
    for (size_t period : {size_t(1), size_t(3)}) {
        fill_random_host(h, rng);
        for (size_t t = period; t < kTCap; ++t) {
            const size_t src = (t % period) * kKvDim;
            const size_t dst = t * kKvDim;
            std::memcpy(h.kf.data() + dst, h.kf.data() + src, kKvDim * sizeof(uint16_t));
            std::memcpy(h.kq.data() + dst, h.kq.data() + src, kKvDim * sizeof(int8_t));
        }
        for (size_t t = period; t < kTCap; ++t) {
            std::memcpy(h.ksc.data() + t * kKvBlks, h.ksc.data() + (t % period) * kKvBlks, kKvBlks * sizeof(uint16_t));
        }
        upload_kv(q, b, h);
        upload_q(q, b, h);
        for (int M : {1, 8, 32, 255}) {
            for (int pos0 : {0, 15, 16, 31, 128, 511}) {
                run_pair_and_memcmp(M, pos0, "ExactHd64 tied K period=" + std::to_string(period) +
                                      " M=" + std::to_string(M) + " pos0=" + std::to_string(pos0));
            }
        }
    }

    // 2d. NaN-poisoned KV rows beyond all rows' causal max_k (rows >= pos0 + M).
    {
        HostData clean;
        fill_random_host(clean, rng);
        const int cases[][2] = {{1, 0}, {7, 15}, {8, 16}, {32, 31}, {33, 127}, {255, 511}, {256, 2048}};
        for (const auto& pr : cases) {
            const int M = pr[0], pos0 = pr[1];
            upload_q(q, b, clean);
            upload_kv(q, b, clean);
            const size_t r0 = static_cast<size_t>(pos0 + M);
            const size_t r1 = std::min(kTCap, r0 + 4096);
            poison_kv_rows(q, b, r0, r1, q8_kv);
            run_pair_and_memcmp(M, pos0, "ExactHd64 NaN-poisoned KV>=max_k M=" + std::to_string(M) +
                                  " pos0=" + std::to_string(pos0));
        }
    }
}

template <int BK_V>
void run_fa2_one_config(sycl::queue& q, Buffers& b, bool q8_kv, int M, int pos0,
                        const std::vector<float>& ref64, const std::string& label) {
    const size_t nf = static_cast<size_t>(M) * kQRowFloats;
    fill_device_out(q, b.out_test, nf, 0xCCCCCCCCu);
    if (q8_kv) {
        const KvPtrs k = kv_ptrs<true>(b);
        launch_fa2<true, BK_V>(q, b.q.as<float>(), k, b.out_test.as<float>(), M, pos0);
    } else {
        const KvPtrs k = kv_ptrs<false>(b);
        launch_fa2<false, BK_V>(q, b.q.as<float>(), k, b.out_test.as<float>(), M, pos0);
    }
    q.wait_and_throw();
    const std::vector<float> got = read_out(q, b.out_test, nf);
    const CmpStats cs = compare_f32(got, ref64);
    const double tol = q8_kv ? 6e-3 : 2e-3;
    check(cs.nonfinite == 0 && cs.rel_l2 <= tol,
          label + " BK_V=" + std::to_string(BK_V) + (q8_kv ? " [Q8]" : " [F16]") +
              " relL2=" + std::to_string(cs.rel_l2) + " tol=" + std::to_string(tol) +
              " nonfinite=" + std::to_string(cs.nonfinite));
}

void run_fa2_hd64_suite(sycl::queue& q, Buffers& b, bool q8_kv, Rng& rng) {
    HostData clean;
    fill_random_host(clean, rng);
    upload_q(q, b, clean);
    upload_kv(q, b, clean);

    for (int M : {32, 33, 255, 256}) {
        for (int pos0 : {0, 15, 16, 128, 511}) {
            std::vector<float> ref64;
            if (q8_kv) cpu_attn_ref<true, double>(clean, M, pos0, false, ref64);
            else cpu_attn_ref<false, double>(clean, M, pos0, false, ref64);
            const std::string label = "Fa2Hd64 M=" + std::to_string(M) + " pos0=" + std::to_string(pos0);
            run_fa2_one_config<16>(q, b, q8_kv, M, pos0, ref64, label);
            run_fa2_one_config<32>(q, b, q8_kv, M, pos0, ref64, label);
        }
    }

    // |Q| > 65504.0f clamp test (Q entries at +-1e5f alongside non-clamped normal entries).
    HostData bigq = clean;
    for (size_t i = 0; i < bigq.q.size(); ++i) {
        if (i % 4 != 0) {
            const bool neg = (bigq.q[i] < 0.0f);
            bigq.q[i] = neg ? -1e5f : 1e5f;
        }
    }
    upload_q(q, b, bigq);
    for (int M : {32, 33, 256}) {
        for (int pos0 : {0, 16, 128}) {
            std::vector<float> ref64;
            if (q8_kv) cpu_attn_ref<true, double>(bigq, M, pos0, true, ref64);
            else cpu_attn_ref<false, double>(bigq, M, pos0, true, ref64);
            const std::string label = "Fa2Hd64 Q-clamp(1e5->65504) M=" + std::to_string(M) + " pos0=" + std::to_string(pos0);
            run_fa2_one_config<16>(q, b, q8_kv, M, pos0, ref64, label);
            run_fa2_one_config<32>(q, b, q8_kv, M, pos0, ref64, label);
        }
    }
    upload_q(q, b, clean);  // restore normal Q

    // NaN-poisoned KV rows beyond max_k for Fa2Hd64<16> and <32>.
    const int poison_cases[][2] = {{32, 0}, {33, 16}, {255, 128}, {256, 511}};
    for (const auto& pr : poison_cases) {
        const int M = pr[0], pos0 = pr[1];
        upload_kv(q, b, clean);
        upload_q(q, b, clean);
        const size_t r0 = static_cast<size_t>(pos0 + M);
        const size_t r1 = std::min(kTCap, r0 + 4096);
        poison_kv_rows(q, b, r0, r1, q8_kv);
        std::vector<float> ref64;
        if (q8_kv) cpu_attn_ref<true, double>(clean, M, pos0, false, ref64);
        else cpu_attn_ref<false, double>(clean, M, pos0, false, ref64);
        const std::string label = "Fa2Hd64 NaN-poisoned KV>=max_k M=" + std::to_string(M) + " pos0=" + std::to_string(pos0);
        run_fa2_one_config<16>(q, b, q8_kv, M, pos0, ref64, label);
        run_fa2_one_config<32>(q, b, q8_kv, M, pos0, ref64, label);
    }
}

// Q8 scales at both ends of FP16: subnormal ones (flushed to zero without denorm_allow), and 516, where 127 * 516 = 65532
// is finite in FP32 but rounds to inf in FP16.
void run_fa2_q8_scale_edges(sycl::queue& q, Buffers& b, Rng& rng) {
    for (bool subnormal : {true, false}) {
        HostData h;
        fill_random_host(h, rng);
        if (subnormal) {
            for (uint16_t& u : h.ksc) u = static_cast<uint16_t>(1u + rng.next_u64() % 0x3FFu);   // 0x0001 .. 0x03FF
            for (uint16_t& u : h.vsc) u = static_cast<uint16_t>(1u + rng.next_u64() % 0x3FFu);
            for (float& f : h.q) f = rng.next_float_sym(2000.0f);   // keys near 0.003: scores of order 1, so K matters too
        } else {
            const uint16_t big = float_to_half_bits(516.0f);
            check(half_bits_to_float(big) == 516.0f, "516 is an FP16 value");
            std::fill(h.ksc.begin(), h.ksc.end(), big);
            std::fill(h.vsc.begin(), h.vsc.end(), big);
            // A quarter of the codes overflow, and Q has zeros for 0 * inf.
            for (int8_t& c : h.kq) if (rng.next_u64() % 4u == 0) c = (rng.next_u64() & 1u) ? 127 : -127;
            for (int8_t& c : h.vq) if (rng.next_u64() % 4u == 0) c = (rng.next_u64() & 1u) ? 127 : -127;
            for (size_t i = 0; i < h.q.size(); ++i) h.q[i] = i % 5 == 0 ? 0.0f : rng.next_float_sym(1e-4f);
        }
        upload_all(q, b, h);
        for (int M : {32, 33, 256}) {
            for (int pos0 : {0, 15, 128, 511}) {
                std::vector<float> ref64;
                cpu_attn_ref<true, double>(h, M, pos0, true, ref64);
                double norm2 = 0.0;
                for (float f : ref64) norm2 += double(f) * double(f);
                check(std::isfinite(norm2) && norm2 > 0.0, "Fa2Hd64 scale edge reference is finite and not zero");
                const std::string label = std::string("Fa2Hd64 ") + (subnormal ? "subnormal scales" : "scale 516 (127 * 516 > 65504)") +
                                          " M=" + std::to_string(M) + " pos0=" + std::to_string(pos0);
                run_fa2_one_config<16>(q, b, true, M, pos0, ref64, label);
                run_fa2_one_config<32>(q, b, true, M, pos0, ref64, label);
            }
        }
    }
}

void run_decode_hd64_suite(sycl::queue& q, Buffers& b, bool q8_kv, HostData& h, Rng& rng) {
    const std::string tag = q8_kv ? " [Q8_KV=true]" : " [Q8_KV=false]";
    fill_random_host(h, rng);
    upload_all(q, b, h);
    const size_t nf = static_cast<size_t>(2) * kQRowFloats;

    // 1. Splits sweep {1..128}, each as the split count of the launch too (<= 16: Reduce<true>), across pos0 {0,64,127,128,2048,32768} at M=2 vs CPU FP32 reference.
    for (int pos0 : {0, 64, 127, 128, 2048, 32768}) {
        std::vector<float> ref32;
        if (q8_kv) cpu_attn_ref<true, float>(h, 2, pos0, false, ref32);
        else cpu_attn_ref<false, float>(h, 2, pos0, false, ref32);
        const double tol = q8_kv ? 1e-4 : 5e-5;

        for (int splits : {1, 2, 3, 4, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128}) {
            fill_device_out(q, b.out_test, nf, 0xD0D0D0D0u);
            if (q8_kv) launch_dec<true>(q, b, kv_ptrs<true>(b), b.out_test.as<float>(), 2, pos0, splits, splits);
            else launch_dec<false>(q, b, kv_ptrs<false>(b), b.out_test.as<float>(), 2, pos0, splits, splits);
            q.wait_and_throw();
            const std::vector<float> got = read_out(q, b.out_test, nf);
            const CmpStats cs = compare_f32(got, ref32);
            check(cs.nonfinite == 0 && cs.rel_l2 <= tol,
                  "DecodeSplit M=2 pos0=" + std::to_string(pos0) + " splits=" + std::to_string(splits) + tag +
                      " relL2=" + std::to_string(cs.rel_l2) + " tol=" + std::to_string(tol) +
                      " nonfinite=" + std::to_string(cs.nonfinite));
        }

        // 2. M-invariance: M in {2, 4, 8} row m memcmp==0 vs M=1 launched at (pos0 + m, Q row m).
        for (int override_sp : {0, 1, 3, 4, 16, 17, 64}) {
            const int max_sp = override_sp > 0 ? override_sp : m::kMaxSplits;
            std::vector<float> ref_rows(size_t(8) * kQRowFloats, 0.0f);
            for (int m_row = 0; m_row < 8; ++m_row) {
                fill_device_out(q, b.out_ref, kQRowFloats, 0xA5A5A5A5u);
                if (q8_kv) {
                    const KvPtrs k = kv_ptrs<true>(b);
                    m::launch_decode_hd64_split<true>(
                        q, b.q.as<float>() + static_cast<size_t>(m_row) * kQRowFloats,
                        k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_ref.as<float>(), 1, pos0 + m_row,
                        kNH, kNKH, kScale, b.scratch.as<float>(), kScratchFloats, max_sp, override_sp);
                } else {
                    const KvPtrs k = kv_ptrs<false>(b);
                    m::launch_decode_hd64_split<false>(
                        q, b.q.as<float>() + static_cast<size_t>(m_row) * kQRowFloats,
                        k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_ref.as<float>(), 1, pos0 + m_row,
                        kNH, kNKH, kScale, b.scratch.as<float>(), kScratchFloats, max_sp, override_sp);
                }
                q.wait_and_throw();
                q.memcpy(ref_rows.data() + static_cast<size_t>(m_row) * kQRowFloats,
                         b.out_ref.ptr, kQRowFloats * sizeof(float)).wait_and_throw();
            }
            for (int M : {2, 4, 8}) {
                const size_t nf_m = static_cast<size_t>(M) * kQRowFloats;
                fill_device_out(q, b.out_test, nf_m, 0xE1E1E1E1u);
                if (q8_kv) launch_dec<true>(q, b, kv_ptrs<true>(b), b.out_test.as<float>(), M, pos0, max_sp, override_sp);
                else launch_dec<false>(q, b, kv_ptrs<false>(b), b.out_test.as<float>(), M, pos0, max_sp, override_sp);
                q.wait_and_throw();
                const std::vector<float> got = read_out(q, b.out_test, nf_m);
                size_t wdiffs = 0;
                int nf_cnt = 0;
                for (size_t i = 0; i < nf_m; ++i) {
                    if (std::memcmp(&got[i], &ref_rows[i], sizeof(float)) != 0) ++wdiffs;
                    if (!std::isfinite(got[i])) ++nf_cnt;
                }
                check(wdiffs == 0 && nf_cnt == 0,
                      "DecodeSplit M-invariance M=" + std::to_string(M) + " vs M=1 at pos0+m, base_pos0=" +
                          std::to_string(pos0) + " override=" + std::to_string(override_sp) + tag +
                          " word_diffs=" + std::to_string(wdiffs) + " nonfinite=" + std::to_string(nf_cnt));
            }
        }
    }
}

// KV rows from pos0 + M on are NaN: the decode kernels must not read them.
void run_decode_hd64_poison(sycl::queue& q, Buffers& b, bool q8_kv, HostData& h, Rng& rng) {
    fill_random_host(h, rng);
    upload_q(q, b, h);
    const int cases[][2] = {{1, 0}, {2, 15}, {8, 127}, {1, 511}, {2, 510}, {4, 1534}, {8, 2048}};
    for (const auto& pr : cases) {
        const int M = pr[0], pos0 = pr[1];
        upload_kv(q, b, h);
        const size_t r0 = static_cast<size_t>(pos0 + M);
        poison_kv_rows(q, b, r0, std::min(kTCap, r0 + 4096), q8_kv);
        std::vector<float> ref32;
        if (q8_kv) cpu_attn_ref<true, float>(h, M, pos0, false, ref32);
        else cpu_attn_ref<false, float>(h, M, pos0, false, ref32);
        for (int splits : {0, 1, 3, 16, 17, 64, 128}) {   // 0: automatic
            const int max_sp = splits > 0 ? splits : m::kMaxSplits;
            const size_t nf = static_cast<size_t>(M) * kQRowFloats;
            fill_device_out(q, b.out_test, nf, 0xD0D0D0D0u);
            if (q8_kv) launch_dec<true>(q, b, kv_ptrs<true>(b), b.out_test.as<float>(), M, pos0, max_sp, splits);
            else launch_dec<false>(q, b, kv_ptrs<false>(b), b.out_test.as<float>(), M, pos0, max_sp, splits);
            q.wait_and_throw();
            const CmpStats cs = compare_f32(read_out(q, b.out_test, nf), ref32);
            check(cs.nonfinite == 0 && cs.rel_l2 <= (q8_kv ? 1e-4 : 5e-5),
                  "DecodeSplit NaN-poisoned KV>=pos0+M M=" + std::to_string(M) + " pos0=" + std::to_string(pos0) +
                      " splits=" + std::to_string(splits) + (q8_kv ? " [Q8_KV=true]" : " [Q8_KV=false]") +
                      " relL2=" + std::to_string(cs.rel_l2) + " nonfinite=" + std::to_string(cs.nonfinite));
        }
    }
}

template <bool Q8_KV>
bool launch_try(sycl::queue& q, Buffers& b, int first_row, float* out, int M, int pos0, const m::Hd64EnvConfig& env,
                float* scratch, size_t scratch_floats) {
    const KvPtrs k = kv_ptrs<Q8_KV>(b);
    return m::try_launch_attn_hd64<Q8_KV>(q, b.q.as<float>() + static_cast<size_t>(first_row) * kQRowFloats, k.kf, k.vf, k.kq,
                                          k.ksc, k.vq, k.vsc, out, M, pos0, kNH, kNKH, kHD, kScale, 0, true, env, scratch,
                                          scratch_floats);
}

// Through try_launch_attn_hd64: the bits of a row must not depend on M, whatever mix of exact and split launches it takes.
template <bool Q8_KV>
void run_try_launch_invariance(sycl::queue& q, Buffers& b, HostData& h, Rng& rng) {
    fill_random_host(h, rng);
    upload_all(q, b, h);
    constexpr size_t kRow64 = size_t(kNH) * 64 * m::kScratchFloatsPerHeadSplit;   // one row with 64 splits
    enum class Want { Exact, Split };   // Split: at least one row leaves the exact kernel
    struct Case {
        const char* name;
        int pos0, M, override_sp;
        bool splitk;
        size_t scratch_offset, scratch_floats;   // in floats
        Want want;
    };
    const Case cases[] = {
        // Automatic: exact below 512 keys, 32 splits up to 1535, then 64.
        {"auto", 0, 8, 0, true, 0, kScratchFloats, Want::Exact},
        {"auto", 126, 2, 0, true, 0, kScratchFloats, Want::Exact},
        {"auto straddle 512", 510, 2, 0, true, 0, kScratchFloats, Want::Split},
        {"auto straddle 512", 507, 8, 0, true, 0, kScratchFloats, Want::Split},
        {"auto straddle 1536", 1534, 4, 0, true, 0, kScratchFloats, Want::Split},
        {"auto", 2048, 8, 0, true, 0, kScratchFloats, Want::Split},
        // Override: exact below 128 keys.
        {"override straddle 128", 126, 2, 16, true, 0, kScratchFloats, Want::Split},
        {"override straddle 128", 124, 8, 17, true, 0, kScratchFloats, Want::Split},
        {"override straddle 128", 124, 8, 128, true, 0, kScratchFloats, Want::Split},
        {"override", 510, 2, 16, true, 0, kScratchFloats, Want::Split},
        {"override", 1534, 4, 16, true, 0, kScratchFloats, Want::Split},
        {"override", 2048, 8, 3, true, 0, kScratchFloats, Want::Split},
        {"override 1", 1534, 4, 1, true, 0, kScratchFloats, Want::Exact},
        // Scratch for fewer rows than M (step 1, 1, and 2 with a rest), then for fewer splits than wanted.
        {"scratch of one row", 1534, 4, 0, true, 0, kRow64, Want::Split},
        {"scratch of one row", 2048, 8, 64, true, 0, kRow64, Want::Split},
        {"scratch of two rows", 2048, 7, 0, true, 0, 2 * kRow64, Want::Split},
        {"scratch of 5 splits", 1534, 4, 0, true, 0, size_t(kNH) * 5 * m::kScratchFloatsPerHeadSplit, Want::Split},
        {"scratch of 5 splits", 126, 4, 16, true, 0, size_t(kNH) * 5 * m::kScratchFloatsPerHeadSplit, Want::Split},
        {"scratch too small", 1534, 4, 0, true, 0, size_t(kNH) * m::kScratchFloatsPerHeadSplit - 1, Want::Exact},
        // No split-K at all.
        {"global_splitk=false", 1534, 4, 0, false, 0, kScratchFloats, Want::Exact},
        {"global_splitk=false", 2048, 8, 16, false, 0, kScratchFloats, Want::Exact},
        {"misaligned scratch", 510, 2, 0, true, 1, kScratchFloats - 4, Want::Exact},
        {"misaligned scratch", 1534, 4, 0, true, 2, kScratchFloats - 4, Want::Exact},
        {"misaligned scratch", 2048, 8, 16, true, 3, kScratchFloats - 4, Want::Exact},
    };
    for (const Case& c : cases) {
        const m::Hd64EnvConfig env{true, true, true, c.splitk, c.override_sp};
        float* const scratch = b.scratch.as<float>() + c.scratch_offset;
        const size_t nf = static_cast<size_t>(c.M) * kQRowFloats;
        const std::string label = std::string("try_launch ") + c.name + " pos0=" + std::to_string(c.pos0) + " M=" +
                                  std::to_string(c.M) + " override=" + std::to_string(c.override_sp) +
                                  (Q8_KV ? " [Q8_KV=true]" : " [Q8_KV=false]");

        fill_device_out(q, b.out_ref, nf, 0xA5A5A5A5u);
        bool ok = true;
        for (int row = 0; row < c.M; ++row)
            ok = launch_try<Q8_KV>(q, b, row, b.out_ref.as<float>() + static_cast<size_t>(row) * kQRowFloats, 1, c.pos0 + row,
                                   env, scratch, c.scratch_floats) && ok;
        fill_device_out(q, b.out_test, nf, 0xE1E1E1E1u);
        ok = launch_try<Q8_KV>(q, b, 0, b.out_test.as<float>(), c.M, c.pos0, env, scratch, c.scratch_floats) && ok;
        q.wait_and_throw();
        const std::vector<float> got = read_out(q, b.out_test, nf);
        const CmpStats inv = compare_f32(got, read_out(q, b.out_ref, nf));
        check(ok && inv.word_diffs == 0 && inv.nonfinite == 0,
              label + " M-invariance word_diffs=" + std::to_string(inv.word_diffs) + " nonfinite=" + std::to_string(inv.nonfinite));

        launch_exact<Q8_KV>(q, b.q.as<float>(), kv_ptrs<Q8_KV>(b), b.out_ref.as<float>(), c.M, c.pos0);
        q.wait_and_throw();
        const size_t exact_diffs = compare_f32(got, read_out(q, b.out_ref, nf)).word_diffs;
        // Thousands of FP32 sums in another order: a split launch without one different bit did not happen.
        check((exact_diffs == 0) == (c.want == Want::Exact),
              label + (c.want == Want::Exact ? " takes ExactHd64" : " leaves ExactHd64") + " exact_diffs=" + std::to_string(exact_diffs));

        std::vector<float> ref32;
        cpu_attn_ref<Q8_KV, float>(h, c.M, c.pos0, false, ref32);
        const CmpStats cs = compare_f32(got, ref32);
        check(cs.nonfinite == 0 && cs.rel_l2 <= (Q8_KV ? 1e-4 : 5e-5), label + " relL2=" + std::to_string(cs.rel_l2));
    }
}

void run_try_launch_smoke(sycl::queue& q, Buffers& b, bool q8_kv, HostData& h, Rng& rng) {
    fill_random_host(h, rng);
    upload_all(q, b, h);
    m::Hd64EnvConfig env{true, true, true, true, 0};
    const std::string tag = q8_kv ? " [Q8_KV=true]" : " [Q8_KV=false]";

    // allow_fast=false must dispatch Exact bit-identically to launch_exact_hd64.
    {
        const size_t nfe = size_t(16) * kQRowFloats;
        fill_device_out(q, b.out_ref, nfe, 0x11111111u);
        fill_device_out(q, b.out_test, nfe, 0x22222222u);
        bool ok_exact = false;
        if (q8_kv) {
            const KvPtrs k = kv_ptrs<true>(b);
            launch_exact<true>(q, b.q.as<float>(), k, b.out_ref.as<float>(), 16, 128);
            ok_exact = m::try_launch_attn_hd64<true>(
                q, b.q.as<float>(), k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_test.as<float>(),
                16, 128, kNH, kNKH, kHD, kScale, 0, false, env, b.scratch.as<float>(), kScratchFloats);
        } else {
            const KvPtrs k = kv_ptrs<false>(b);
            launch_exact<false>(q, b.q.as<float>(), k, b.out_ref.as<float>(), 16, 128);
            ok_exact = m::try_launch_attn_hd64<false>(
                q, b.q.as<float>(), k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_test.as<float>(),
                16, 128, kNH, kNKH, kHD, kScale, 0, false, env, b.scratch.as<float>(), kScratchFloats);
        }
        q.wait_and_throw();
        const std::vector<float> exact_out = read_out(q, b.out_ref, nfe);
        const std::vector<float> try_out = read_out(q, b.out_test, nfe);
        check(ok_exact && compare_f32(try_out, exact_out).word_diffs == 0,
              "try_launch_attn_hd64 allow_fast=false M=16 matches ExactHd64 0-ULP" + tag);
    }

    // M=1 allow_fast=true -> DecodeSplit tolerance vs CPU FP32 reference.
    {
        bool ok_m1 = false;
        if (q8_kv) {
            const KvPtrs k = kv_ptrs<true>(b);
            ok_m1 = m::try_launch_attn_hd64<true>(
                q, b.q.as<float>(), k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_test.as<float>(),
                1, 512, kNH, kNKH, kHD, kScale, 0, true, env, b.scratch.as<float>(), kScratchFloats);
        } else {
            const KvPtrs k = kv_ptrs<false>(b);
            ok_m1 = m::try_launch_attn_hd64<false>(
                q, b.q.as<float>(), k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_test.as<float>(),
                1, 512, kNH, kNKH, kHD, kScale, 0, true, env, b.scratch.as<float>(), kScratchFloats);
        }
        q.wait_and_throw();
        std::vector<float> ref32;
        if (q8_kv) cpu_attn_ref<true, float>(h, 1, 512, false, ref32);
        else cpu_attn_ref<false, float>(h, 1, 512, false, ref32);
        const std::vector<float> got = read_out(q, b.out_test, kQRowFloats);
        const CmpStats cs = compare_f32(got, ref32);
        check(ok_m1 && cs.nonfinite == 0 && cs.rel_l2 <= (q8_kv ? 1e-4 : 5e-5),
              "try_launch_attn_hd64 M=1 allow_fast=true DecodeSplit output within tolerance" + tag +
                  " relL2=" + std::to_string(cs.rel_l2));
    }

    // M=32 allow_fast=true -> Fa2Xmx tolerance vs CPU FP64 reference.
    {
        bool ok_m32 = false;
        if (q8_kv) {
            const KvPtrs k = kv_ptrs<true>(b);
            ok_m32 = m::try_launch_attn_hd64<true>(
                q, b.q.as<float>(), k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_test.as<float>(),
                32, 256, kNH, kNKH, kHD, kScale, 0, true, env, b.scratch.as<float>(), kScratchFloats);
        } else {
            const KvPtrs k = kv_ptrs<false>(b);
            ok_m32 = m::try_launch_attn_hd64<false>(
                q, b.q.as<float>(), k.kf, k.vf, k.kq, k.ksc, k.vq, k.vsc, b.out_test.as<float>(),
                32, 256, kNH, kNKH, kHD, kScale, 0, true, env, b.scratch.as<float>(), kScratchFloats);
        }
        q.wait_and_throw();
        std::vector<float> ref64;
        if (q8_kv) cpu_attn_ref<true, double>(h, 32, 256, false, ref64);
        else cpu_attn_ref<false, double>(h, 32, 256, false, ref64);
        const std::vector<float> got = read_out(q, b.out_test, size_t(32) * kQRowFloats);
        const CmpStats cs = compare_f32(got, ref64);
        check(ok_m32 && cs.nonfinite == 0 && cs.rel_l2 <= (q8_kv ? 6e-3 : 2e-3),
              "try_launch_attn_hd64 M=32 allow_fast=true Fa2Xmx output within tolerance" + tag +
                  " relL2=" + std::to_string(cs.rel_l2));
    }
}

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Effective KV read bytes for M causal rows ending at pos0+m, across n_kv_heads KV heads (K+V codes + Q8 scales).
size_t shape_kv_bytes(bool q8_kv, int M, int pos0) {
    size_t row_bytes = q8_kv ? (size_t(kKvDim) * 2u + size_t(kKvBlks) * 2u * 2u)
                             : (size_t(kKvDim) * 2u * sizeof(uint16_t));
    size_t visited = 0;
    for (int m_idx = 0; m_idx < M; ++m_idx) visited += static_cast<size_t>(pos0 + m_idx + 1);
    return visited * row_bytes + size_t(M) * kQRowFloats * sizeof(float) * 2u;
}

void run_perf_suite(sycl::queue& q, Buffers& b, HostData& h, Rng& rng) {
    // 64 MiB cold-DRAM L2 flush buffer initialized with incompressible PRNG bytes.
    {
        const size_t flush_bytes = size_t(64) * 1024 * 1024;
        std::vector<uint64_t> words(flush_bytes / sizeof(uint64_t));
        for (uint64_t& w : words) w = rng.next_u64();
        q.memcpy(b.flush.ptr, words.data(), flush_bytes).wait_and_throw();
    }
    uint64_t* const flush_ptr = b.flush.as<uint64_t>();
    const size_t flush_words = (size_t(64) * 1024 * 1024) / sizeof(uint64_t);
    auto flush_l2 = [&]() {
        q.parallel_for(sycl::range<1>(flush_words), [=](sycl::id<1> idx) {
            const size_t i = idx[0];
            flush_ptr[i] = (flush_ptr[i] ^ (0x9E3779B97F4A7C15ull + static_cast<uint64_t>(i))) + 1ull;
        });
        q.wait_and_throw();
    };

    std::cout << std::fixed << std::setprecision(4);

    // Prefill: M=256, pos0 in {0, 256, 1024, 1792, 4096, 8192}, Q8_KV=false and true.
    // Compare Legacy ref_oracle, ExactHd64, Fa2Hd64<16>, Fa2Hd64<32> with ABBA 0->1->1->0 (cold-DRAM + warm-L2).
    for (bool q8_kv : {false, true}) {
        fill_random_host(h, rng);
        upload_all(q, b, h);
        std::cout << "\n[PERF PREFILL M=256 Q8_KV=" << (q8_kv ? "true" : "false") << "]\n";
        for (int pos0 : {0, 256, 1024, 1792, 4096, 8192}) {
            const size_t kv_bytes = shape_kv_bytes(q8_kv, 256, pos0);
            auto call0 = [&]() {
                if (q8_kv) launch_legacy<true>(q, b.q.as<float>(), kv_ptrs<true>(b), b.out_ref.as<float>(), 256, pos0);
                else launch_legacy<false>(q, b.q.as<float>(), kv_ptrs<false>(b), b.out_ref.as<float>(), 256, pos0);
            };
            std::vector<double> legacy_cold, legacy_warm;

            // First measure Legacy warm baseline once (3 warmups + 10 reps).
            call0(); q.wait_and_throw();
            for (int w = 0; w < 3; ++w) { call0(); }
            q.wait_and_throw();
            for (int r = 0; r < 10; ++r) {
                const auto t0 = Clock::now();
                call0(); q.wait_and_throw();
                legacy_warm.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }

            std::vector<double> exact_cold, exact_warm;
            std::vector<double> fa16_cold, fa16_warm;
            std::vector<double> fa32_cold, fa32_warm;

            // 3 ABBA pairs: (Legacy, Exact), (Legacy, Fa2<16>), (Legacy, Fa2<32>), 3 rounds of 0->1->1->0 each.
            for (int cand = 0; cand < 3; ++cand) {
                auto call1 = [&]() {
                    if (cand == 0) {
                        if (q8_kv) launch_exact<true>(q, b.q.as<float>(), kv_ptrs<true>(b), b.out_test.as<float>(), 256, pos0);
                        else launch_exact<false>(q, b.q.as<float>(), kv_ptrs<false>(b), b.out_test.as<float>(), 256, pos0);
                    } else if (cand == 1) {
                        if (q8_kv) launch_fa2<true, 16>(q, b.q.as<float>(), kv_ptrs<true>(b), b.out_test.as<float>(), 256, pos0);
                        else launch_fa2<false, 16>(q, b.q.as<float>(), kv_ptrs<false>(b), b.out_test.as<float>(), 256, pos0);
                    } else {
                        if (q8_kv) launch_fa2<true, 32>(q, b.q.as<float>(), kv_ptrs<true>(b), b.out_test.as<float>(), 256, pos0);
                        else launch_fa2<false, 32>(q, b.q.as<float>(), kv_ptrs<false>(b), b.out_test.as<float>(), 256, pos0);
                    }
                };
                // Warmup once outside timed loops; verify output nonfinite == 0 once.
                call1(); q.wait_and_throw();
                {
                    const std::vector<float> chk = read_out(q, b.out_test, size_t(256) * kQRowFloats);
                    int nf_cnt = 0;
                    for (float f : chk) if (!std::isfinite(f)) ++nf_cnt;
                    check(nf_cnt == 0, "perf prefill candidate output finite");
                }
                for (int r = 0; r < 3; ++r) {
                    const int order[4] = {0, 1, 1, 0};
                    for (int which : order) {
                        flush_l2();
                        const auto t0 = Clock::now();
                        if (which == 0) call0(); else call1();
                        q.wait_and_throw();
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                        if (which == 0) legacy_cold.push_back(ms);
                        else if (cand == 0) exact_cold.push_back(ms);
                        else if (cand == 1) fa16_cold.push_back(ms);
                        else fa32_cold.push_back(ms);
                    }
                }
                std::vector<double>& warm_c = (cand == 0) ? exact_warm : (cand == 1) ? fa16_warm : fa32_warm;
                for (int w = 0; w < 3; ++w) call1();
                q.wait_and_throw();
                for (int r = 0; r < 10; ++r) {
                    const auto t0 = Clock::now();
                    call1(); q.wait_and_throw();
                    warm_c.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
            }

            const double leg_ms = median_vec(legacy_cold);
            const double leg_w = median_vec(legacy_warm);
            std::cout << "  Q8_KV=" << (q8_kv ? 1 : 0) << " pos0=" << pos0
                      << " Legacy: cold=" << leg_ms << " ms warm=" << leg_w << " ms"
                      << " cold_GB/s=" << (static_cast<double>(kv_bytes) / (leg_ms * 1e-3) / 1e9) << "\n";
            const char* names[3] = {"ExactHd64", "Fa2Hd64<16>", "Fa2Hd64<32>"};
            const std::vector<double>* colds[3] = {&exact_cold, &fa16_cold, &fa32_cold};
            const std::vector<double>* warms[3] = {&exact_warm, &fa16_warm, &fa32_warm};
            for (int c = 0; c < 3; ++c) {
                const double cm = median_vec(*colds[c]);
                const double wm = median_vec(*warms[c]);
                std::cout << "    " << names[c] << ": cold=" << cm << " ms warm=" << wm
                          << " ms speedup_cold=" << (leg_ms / cm) << "x speedup_warm=" << (leg_w / wm)
                          << "x cold_GB/s=" << (static_cast<double>(kv_bytes) / (cm * 1e-3) / 1e9) << "\n";
            }
        }

        // Decode: M=1, pos0 in {64, 512, 2048, 8192, 32768}, Legacy / Exact / DecodeSplit across splits 1..128.
        std::cout << "\n[PERF DECODE M=1 Q8_KV=" << (q8_kv ? "true" : "false") << "]\n";
        for (int pos0 : {64, 512, 2048, 8192, 32768}) {
            const size_t kv_bytes = shape_kv_bytes(q8_kv, 1, pos0);
            auto call_legacy = [&]() {
                if (q8_kv) launch_legacy<true>(q, b.q.as<float>(), kv_ptrs<true>(b), b.out_ref.as<float>(), 1, pos0);
                else launch_legacy<false>(q, b.q.as<float>(), kv_ptrs<false>(b), b.out_ref.as<float>(), 1, pos0);
            };
            std::vector<double> leg_cold, leg_warm;
            call_legacy(); q.wait_and_throw();
            for (int w = 0; w < 3; ++w) call_legacy();
            q.wait_and_throw();
            for (int r = 0; r < 20; ++r) {
                const auto t0 = Clock::now();
                call_legacy(); q.wait_and_throw();
                leg_warm.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count() * 1e3);
            }

            // 9 candidates: index 0 = Exact, 1..8 = DecodeSplit with override_splits = 1<<idx.
            std::vector<std::vector<double>> c_cold(9), c_warm(9);
            for (int cand = 0; cand < 9; ++cand) {
                auto call1 = [&]() {
                    if (cand == 0) {
                        if (q8_kv) launch_exact<true>(q, b.q.as<float>(), kv_ptrs<true>(b), b.out_test.as<float>(), 1, pos0);
                        else launch_exact<false>(q, b.q.as<float>(), kv_ptrs<false>(b), b.out_test.as<float>(), 1, pos0);
                    } else {
                        const int ov = 1 << (cand - 1);
                        if (q8_kv) launch_dec<true>(q, b, kv_ptrs<true>(b), b.out_test.as<float>(), 1, pos0, ov, ov);
                        else launch_dec<false>(q, b, kv_ptrs<false>(b), b.out_test.as<float>(), 1, pos0, ov, ov);
                    }
                };
                call1(); q.wait_and_throw();
                {
                    const std::vector<float> chk = read_out(q, b.out_test, kQRowFloats);
                    int nf_cnt = 0;
                    for (float f : chk) if (!std::isfinite(f)) ++nf_cnt;
                    check(nf_cnt == 0, "perf decode candidate output finite");
                }
                for (int r = 0; r < 3; ++r) {
                    const int order[4] = {0, 1, 1, 0};
                    for (int which : order) {
                        flush_l2();
                        const auto t0 = Clock::now();
                        if (which == 0) call_legacy(); else call1();
                        q.wait_and_throw();
                        const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                        if (which == 0) leg_cold.push_back(us);
                        else c_cold[cand].push_back(us);
                    }
                }
                for (int w = 0; w < 3; ++w) call1();
                q.wait_and_throw();
                for (int r = 0; r < 20; ++r) {
                    const auto t0 = Clock::now();
                    call1(); q.wait_and_throw();
                    c_warm[cand].push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
                }
            }

            const double leg_c = median_vec(leg_cold);
            const double leg_wu = median_vec(leg_warm);
            std::cout << "  Q8_KV=" << (q8_kv ? 1 : 0) << " pos0=" << pos0
                      << " Legacy: cold=" << std::setprecision(2) << leg_c << " us warm=" << leg_wu
                      << " us GB/s=" << std::setprecision(1) << (static_cast<double>(kv_bytes) / (leg_c * 1e-6) / 1e9) << "\n"
                      << std::setprecision(4);
            for (int cand = 0; cand < 9; ++cand) {
                const std::string name = (cand == 0) ? "ExactHd64" : ("DecodeSplit[" + std::to_string(1 << (cand - 1)) + "]");
                const double cc = median_vec(c_cold[cand]);
                const double cw = median_vec(c_warm[cand]);
                std::cout << "    " << name << ": cold=" << std::setprecision(2) << cc << " us"
                          << " GB/s=" << std::setprecision(1) << (static_cast<double>(kv_bytes) / (cc * 1e-6) / 1e9)
                          << " warm=" << std::setprecision(2) << cw << " us"
                          << " speedup_cold=" << std::setprecision(4) << (leg_c / cc)
                          << "x speedup_warm=" << (leg_wu / cw) << "x\n" << std::setprecision(4);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool run_correctness = true;
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--skip-bench") run_bench = false;
        else if (a == "--bench-only") run_correctness = false;
        else if (a == "--help") {
            std::cout << "Usage: " << argv[0] << " [--skip-bench|--bench-only]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (!run_correctness && !run_bench) {
        std::cerr << "--skip-bench and --bench-only exclude each other: nothing would run\n";
        return 2;
    }

    try {
        const auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (devs.empty()) {
            std::cerr << "No GPU device found\n";
            return 1;
        }
        const sycl::device dev = devs.front();
        sycl::context ctx{dev};
        sycl::queue q{ctx, dev, sycl::property::queue::in_order{}};
        std::cout << "Device: " << dev.get_info<sycl::info::device::name>() << "\n";

        Buffers b(q);
        HostData h;
        Rng rng(0x1F2F3F4F5F607080ull);

        if (run_correctness) {
            std::cout << "=== Correctness: ExactHd64 (0-ULP memcmp vs verbatim oracle) ===\n";
            run_exact_hd64_suite(q, b, false, h, rng);
            run_exact_hd64_suite(q, b, true, h, rng);
            std::cout << "ExactHd64 section checks so far: " << (g_checks - g_failures) << "/" << g_checks << "\n";

            std::cout << "=== Correctness: EsimdFa2Hd64 BK_V=16,32 vs CPU FP64 ===\n";
            run_fa2_hd64_suite(q, b, false, rng);
            run_fa2_hd64_suite(q, b, true, rng);
            run_fa2_q8_scale_edges(q, b, rng);
            std::cout << "After Fa2Hd64 checks: " << (g_checks - g_failures) << "/" << g_checks << "\n";

            std::cout << "=== Correctness: DecodeHd64Split vs CPU FP32 + M-invariance ===\n";
            run_decode_hd64_suite(q, b, false, h, rng);
            run_decode_hd64_suite(q, b, true, h, rng);
            run_decode_hd64_poison(q, b, false, h, rng);
            run_decode_hd64_poison(q, b, true, h, rng);
            std::cout << "After DecodeSplit checks: " << (g_checks - g_failures) << "/" << g_checks << "\n";

            run_try_launch_smoke(q, b, false, h, rng);
            run_try_launch_smoke(q, b, true, h, rng);
            run_try_launch_invariance<false>(q, b, h, rng);
            run_try_launch_invariance<true>(q, b, h, rng);
        }

        if (run_bench) {
            std::cout << "=== Performance: 64 MiB cold-DRAM L2 flush + warm-L2, ABBA 0->1->1->0 ===\n";
            run_perf_suite(q, b, h, rng);
        }

        q.wait_and_throw();
    } catch (const std::exception& e) {
        std::cerr << "FATAL exception: " << e.what() << "\n";
        return 2;
    }

    if (g_failures != 0) {
        std::cerr << "FAILED: " << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
        return 1;
    }
    const int passed = g_checks - g_failures;
    if (passed <= 0) {
        std::cerr << "FAILED: no check ran\n";
        return 1;
    }
    std::cout << "PASS: " << passed << "/" << g_checks << "\n";
    return 0;
}
