// Wave-22F Track A. 0-ULP Q8_0 dual QKV for DeepSeek V4.1: wq_a rows keep GemvMRKernel<GGML_Q8_0, M, 1>,
// wkv rows keep launch_gemv_kpar_typed<GGML_Q8_0, 8, M> (what launch_gemm runs at M = 1 for N = 1280 / 512).
//
//   (host-only)  validator / geometry / chain-major block-order checks
//   --gpu        oracle = transcribed shipped kernels at M = 1, one token per launch (xe2_gemv.hpp:658-1249 Q8_0
//                branch and 6114-6131 / 6297-6426; the .py pins those source lines), then the fused launchers
//                memcmp == 0 for every M, 4 patterns, both outputs, canary past M rows.
//   --gpu-abba   cold-DRAM (>= 256 MiB ring) A/B/B/A: A = separate (GemvMR wq_a or the wq_a prefill launch +
//                kpar wkv in <= 8-row chunks), B = fused; every cell output-compared.
// xe2_gemv.hpp is not included (compile time); the transcriptions below are pinned by the .py.
#include "xe2_dsv41_lossless_q8_0.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace q8 = b70::dsv41_lossless_q8_0;
namespace qd = b70::dsv41_lossless_q8_0::detail;

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}
void* fake(uintptr_t p) { return reinterpret_cast<void*>(p); }

void host_checks() {
    constexpr uintptr_t T = uintptr_t(1) << 40;
    constexpr uintptr_t W = T, W2 = 2 * T, X = 3 * T, Y = 4 * T, Y2 = 5 * T;
    for (int M = 1; M <= 8; ++M)
        for (int R : {1, 2})
            require(qd::valid_dual_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M, R), "dual ok");
    for (int M : {0, 9, -1}) require(!qd::valid_dual_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M, 1), "M");
    require(!qd::valid_dual_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), 1, 4), "R=4");
    require(!qd::valid_dual_io(false, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), 1, 1), "in order");
    require(!qd::valid_dual_io(true, fake(W), fake(W), fake(X), fake(Y), fake(Y2), 1, 1), "wq == wkv");
    require(!qd::valid_dual_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y + 64), 2, 1), "qa / kv overlap");
    require(!qd::valid_dual_io(true, fake(W + 1), fake(W2), fake(X), fake(Y), fake(Y2), 1, 1), "odd wq");
    require(!qd::valid_dual_io(true, fake(W), fake(W2), fake(X + 16), fake(Y), fake(Y2), 1, 1), "x align");
    for (int M : {9, 16, 512, q8::pf::max_m})
        require(qd::valid_pf_dual_qkv_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M), "pf ok");
    for (int M : {1, 8, q8::pf::max_m + 1})
        require(!qd::valid_pf_dual_qkv_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M), "pf M");
    const auto c = qd::pf_cfg(q8::pf::dual_qkv);
    require(qd::pf_geometry_ok(q8::pf::dual_qkv, 0, qd::kqkv, c), "pf geometry");
    require(qd::pf_row_blocks(q8::pf::dual_qkv, 0, c) == qd::nq / (c.wgsg * c.r) + qd::nkv / (c.wgsg * qd::pf_kv_r),
            "blocks");
    const auto pm = qd::pf_cfg(q8::pf::multi);
    require(qd::pf_row_blocks(q8::pf::multi, qd::nq_b, pm) == qd::nq_b / (pm.wgsg * pm.r), "multi blocks");
    // Chain-major order: chain s visits exactly b = s, s + 8, ... in increasing order (= gemv_kpar sub-group s).
    const int kc_blocks = c.kc / 32, cpc = (qd::kqkv / 32 / qd::kpar_sg) / kc_blocks;
    std::vector<int> seen(qd::kqkv / 32, 0);
    for (int s = 0; s < qd::kpar_sg; ++s) {
        int prev = -1;
        for (int j = 0; j < cpc; ++j)
            for (int ib = 0; ib < kc_blocks; ++ib) {
                const int b = s + qd::kpar_sg * (j * kc_blocks + ib);
                require(b % qd::kpar_sg == s && b > prev && b < qd::kqkv / 32, "chain order");
                prev = b;
                ++seen[size_t(b)];
            }
    }
    for (int v : seen) require(v == 1, "chain cover");
}
} // namespace

#ifdef B70_SHARED_HOST_ONLY
int main() {
    try {
        host_checks();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("CPU W22F host checks=%zu failures=0\n", checks);
    return 0;
}
#elif defined(B70_XE_LPG)
int main() {
    host_checks();
    sycl::queue q{sycl::property::queue::in_order()};
    require(!q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, nullptr, nullptr, nullptr, nullptr, nullptr, 1), "lpg");
    std::printf("XE_LPG W22F checks=%zu\n", checks);
    return 0;
}
#else
namespace {
constexpr int NQ = 1280, NKV = 512, K = 5120, NB = K / 32, MAXM = 512;
constexpr size_t RB = size_t(NB) * 34;
constexpr std::array PARITY_M{1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 128, 256, 512};
constexpr std::array ABBA_M{1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256, 512};
constexpr size_t RING_BYTES = size_t(256) << 20;

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline uint32_t hash3(uint32_t seed, uint32_t a, uint32_t b) { return mix32(seed ^ mix32(a ^ mix32(b + 0x9e3779b9u))); }

// Scale modes: 0 normal (signed), 1 mixed subnormal / +-0 / normal / large / 65504.
struct GenWeights {
    uint8_t* w;
    uint32_t seed;
    int mode;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        const uint32_t h = hash3(seed, i, 0);
        uint16_t d = uint16_t(0x1800u + (h & 0x7ffu));
        if (mode == 1) {
            switch ((h >> 12) & 7u) {
                case 0: case 1: d = uint16_t(1u + (h & 0x3feu)); break;
                case 2: d = 0; break;
                case 5: case 6: d = uint16_t(0x7000u + (h & 0x3ffu)); break;
                case 7: d = 0x7bffu; break;
                default: break;
            }
        }
        d = uint16_t(d | ((h >> 31) << 15));
        uint8_t* blk = w + size_t(i) * 34;
        blk[0] = uint8_t(d & 0xffu);
        blk[1] = uint8_t(d >> 8);
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = hash3(seed, i, uint32_t(j + 1));
            for (int k = 0; k < 4; ++k) blk[2 + j * 4 + k] = uint8_t(r >> (8 * k));
        }
    }
};

// X modes: 0 uniform [-2, 2); 1 subnormal / tiny / +-0; 2 large +-2^16..2^24; 3 specials, -0, negatives.
struct GenX {
    float* x;
    uint32_t seed;
    int mode;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        const uint32_t h = hash3(seed, i, 0x51u);
        const uint32_t sign = h & 0x80000000u;
        float v;
        if (mode == 0) {
            v = float(h >> 8) * 0x1p-22f - 2.0f;
        } else if (mode == 1) {
            const uint32_t sel = (h >> 24) & 3u;
            v = sel == 0 ? sycl::bit_cast<float>(sign | (h & 0x007fffffu))
              : sel == 1 ? sycl::bit_cast<float>(sign | ((1u + (h & 15u)) << 23) | (h & 0x7fffffu))
              : sel == 2 ? sycl::bit_cast<float>(sign)
                         : float(int32_t(h & 0xffffu) - 32768) * 0x1p-15f;
        } else if (mode == 2) {
            v = sycl::bit_cast<float>(sign | ((127u + 16u + (h & 7u)) << 23) | ((h >> 3) & 0x7fffffu));
        } else {
            const uint32_t sel = (h >> 28) & 7u;
            v = sel == 0 ? 0x1p24f : sel == 1 ? -0x1p24f : sel == 2 ? 1.0f : sel == 3 ? -1.0f
              : sel == 4 ? -0.0f : -float(h & 0xffffu) * 0x1p-12f;
        }
        x[i] = v;
    }
};

// Transcription of GemvMRKernel<GGML_Q8_0, MB, 1> (xe2_gemv.hpp:658-809 Q8_0 branch, 1236-1249 store).
template<int MB>
struct RefGemvMR {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    size_t row_bytes;
    int N, Kk, n_blocks;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row0 = static_cast<int>(it.get_group(0)) * 8 + sg_id;
        if (row0 >= N) return;
        const uint8_t* wr = W + static_cast<size_t>(row0) * row_bytes;
        float acc[MB];
#pragma unroll
        for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            const int k0 = b * 32 + lane * 2;
            const size_t boff = static_cast<size_t>(b) * 34;
            if constexpr (MB >= 5) {
                const uint8_t* blk = wr + boff;
                const float d = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
                const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const sycl::float2 xv = *reinterpret_cast<const sycl::float2*>(X + static_cast<size_t>(m) * Kk + k0);
                    acc[m] = mac(acc[m], d, w0 * xv.x() + w1 * xv.y());
                }
            } else {
                float x0[MB], x1[MB];
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    sycl::float2 xv = *reinterpret_cast<const sycl::float2*>(X + static_cast<size_t>(m) * Kk + k0);
                    x0[m] = xv.x();
                    x1[m] = xv.y();
                }
                const uint8_t* blk = wr + boff;
                const float d = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
                const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[m] = mac(acc[m], d, w0 * x0[m] + w1 * x1[m]);
            }
        }
        const float bv = bias ? bias[row0] : 0.0f;
#pragma unroll
        for (int m = 0; m < MB; ++m) {
            const float tot = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) Y[static_cast<size_t>(m) * N + row0] = tot + bv;
        }
    }
};

template<int MB>
void ref_gemv_mr(sycl::queue& q, const uint8_t* W, const float* X, float* Y) {
    q.parallel_for(sycl::nd_range<1>(size_t(NQ / 8) * 128, 128), RefGemvMR<MB>{W, X, Y, nullptr, RB, NQ, K, NB});
}

// Transcription of launch_gemv_kpar_typed<GGML_Q8_0, 8, MB> (xe2_gemv.hpp:6114-6131, 6297-6315, 6404-6426).
template<int MB>
void ref_kpar(sycl::queue& q, const uint8_t* W, const float* X, float* Y) {
    constexpr int WG_SG = 8;
    const float* bias = nullptr;
    const bool add_to_y = false;
    const int N = NKV, Kk = K, n_blocks = NB;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_acc(MB * WG_SG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * WG_SG * 16, WG_SG * 16),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int row = static_cast<int>(it.get_group(0));
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const uint8_t* wrow = W + static_cast<size_t>(row) * RB;
            float acc[MB];
#pragma unroll
            for (int m = 0; m < MB; ++m) acc[m] = 0.0f;
            for (int b = sg_id; b < n_blocks; b += WG_SG) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                float d = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float w0 = static_cast<float>(qs[lane]);
                float w1 = static_cast<float>(qs[lane + 16]);
                int k0 = b * 32 + lane;
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float* xm = X + static_cast<size_t>(m) * Kk + k0;
                    acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                }
            }
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                float sg_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) s_acc[m * WG_SG + sg_id] = sg_sum;
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                float bv = bias ? bias[row] : 0.0f;
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    float v = (lane < WG_SG) ? s_acc[m * WG_SG + lane] : 0.0f;
                    float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                    if (lane == 0) {
                        size_t idx = static_cast<size_t>(m) * N + row;
                        if (add_to_y) Y[idx] += tot + bv;
                        else Y[idx] = tot + bv;
                    }
                }
            }
        });
    });
}

// Separate path as launch_gemm runs it under VerifyScope: <= 8-row chunks (wq_a: the single-launch
// prefill when M >= 32, q8pf::min_m(wq_a)).
void separate(sycl::queue& q, const uint8_t* wq, const uint8_t* wkv, const float* x, float* qa, float* kv, int M) {
    const bool wqa_pf = M >= 32 && q8::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, wq, x, qa, M);
    for (int off = 0; off < M; off += 8) {
        const int n = std::min(8, M - off);
        qd::with_rows(n, [&](auto rows) {
            constexpr int m = decltype(rows)::value;
            if (!wqa_pf) ref_gemv_mr<m>(q, wq, x + size_t(off) * K, qa + size_t(off) * NQ);
            ref_kpar<m>(q, wkv, x + size_t(off) * K, kv + size_t(off) * NKV);
        });
    }
}

bool fused(sycl::queue& q, const uint8_t* wq, const uint8_t* wkv, const float* x, float* qa, float* kv, int M,
           int R = 0) {
    return M <= 8 ? q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, wq, wkv, x, qa, kv, M, R)
                  : q8::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, wq, wkv, x, qa, kv, M);
}

template<class T>
T* dalloc(sycl::queue& q, size_t count) {
    auto* p = static_cast<T*>(sycl::aligned_alloc_device(64, std::max<size_t>(count, 1) * sizeof(T), q));
    require(p != nullptr, "device allocation");
    return p;
}

void gen(sycl::queue& q, uint8_t* wq, uint8_t* wkv, float* x, uint32_t seed, int pattern) {
    const int smode = pattern == 1 || pattern == 2 ? 1 : 0;
    q.parallel_for(sycl::range<1>(size_t(NQ) * NB), GenWeights{wq, seed * 2 + 1, smode});
    q.parallel_for(sycl::range<1>(size_t(NKV) * NB), GenWeights{wkv, seed * 2 + 2, smode});
    q.parallel_for(sycl::range<1>(size_t(MAXM) * K), GenX{x, seed * 7 + 3, pattern});
}

std::vector<uint32_t> fetch(sycl::queue& q, const float* d, size_t n) {
    std::vector<uint32_t> h(n);
    q.memcpy(h.data(), d, n * sizeof(float)).wait_and_throw();
    return h;
}

void compare(const char* what, int M, int pattern, const std::vector<uint32_t>& ref, const std::vector<uint32_t>& got,
             size_t pitch) {
    const size_t n = size_t(M) * pitch;
    for (size_t i = 0; i < n; ++i)
        if (ref[i] != got[i]) {
            std::fprintf(stderr, "%s M=%d pattern=%d mismatch i=%zu tok=%zu col=%zu ref=%08x got=%08x\n", what, M,
                         pattern, i, i / pitch, i % pitch, ref[i], got[i]);
            throw std::runtime_error("0-ULP parity failed");
        }
    for (size_t i = n; i < got.size(); ++i)
        if (got[i] != UINT32_MAX) throw std::runtime_error("canary overwritten");
}

void parity(sycl::queue& q) {
    uint8_t* wq = dalloc<uint8_t>(q, qd::weight_bytes(NQ, K));
    uint8_t* wkv = dalloc<uint8_t>(q, qd::weight_bytes(NKV, K));
    float* x = dalloc<float>(q, size_t(MAXM) * K);
    const size_t nq_all = size_t(MAXM) * NQ + 64, nkv_all = size_t(MAXM) * NKV + 64;
    float *rq = dalloc<float>(q, nq_all), *rk = dalloc<float>(q, nkv_all);
    float *gq = dalloc<float>(q, nq_all), *gk = dalloc<float>(q, nkv_all);
    size_t cases = 0, floats = 0;
    for (int pattern = 0; pattern < 4; ++pattern) {
        gen(q, wq, wkv, x, uint32_t(0x22f0 + pattern), pattern);
        for (int t = 0; t < MAXM; ++t) {  // oracle: shipped M = 1 kernels, one token per launch
            ref_gemv_mr<1>(q, wq, x + size_t(t) * K, rq + size_t(t) * NQ);
            ref_kpar<1>(q, wkv, x + size_t(t) * K, rk + size_t(t) * NKV);
        }
        const auto oq = fetch(q, rq, nq_all), ok = fetch(q, rk, nkv_all);
        // The separate (<= 8-row chunk) path is itself row-invariant.
        q.memset(gq, 0xff, nq_all * 4);
        q.memset(gk, 0xff, nkv_all * 4);
        separate(q, wq, wkv, x, gq, gk, MAXM);
        compare("separate_q", MAXM, pattern, oq, fetch(q, gq, nq_all), NQ);
        compare("separate_kv", MAXM, pattern, ok, fetch(q, gk, nkv_all), NKV);
        std::printf("SEPARATE pattern=%d tokens=%d memcmp=0\n", pattern, MAXM);
        for (int M : PARITY_M) {
            for (int R : (M <= 8 ? std::vector<int>{1, 2} : std::vector<int>{0})) {
                q.memset(gq, 0xff, nq_all * 4);
                q.memset(gk, 0xff, nkv_all * 4);
                require(fused(q, wq, wkv, x, gq, gk, M, R), "fused launch declined");
                compare("fused_q", M, pattern, oq, fetch(q, gq, nq_all), NQ);
                compare("fused_kv", M, pattern, ok, fetch(q, gk, nkv_all), NKV);
                ++cases;
                floats += size_t(M) * (NQ + NKV);
                std::printf("PARITY M=%d R=%d pattern=%d qa_memcmp=0 kv_memcmp=0\n", M, R, pattern);
            }
        }
    }
    for (void* p : {static_cast<void*>(wq), static_cast<void*>(wkv), static_cast<void*>(x), static_cast<void*>(rq),
                    static_cast<void*>(rk), static_cast<void*>(gq), static_cast<void*>(gk)})
        sycl::free(p, q);
    std::printf("GPU 0-ULP parity_cases=%zu floats=%zu failures=0\n", cases, floats);
}

template<class Fn>
long long timed(sycl::queue& q, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

void abba(sycl::queue& q, int reps) {
    const size_t wb = qd::weight_bytes(NQ, K) + qd::weight_bytes(NKV, K);
    const int slots = int((RING_BYTES + wb - 1) / wb);
    std::vector<uint8_t*> wq(static_cast<size_t>(slots)), wkv(static_cast<size_t>(slots));
    float* x = dalloc<float>(q, size_t(MAXM) * K);
    float *aq = dalloc<float>(q, size_t(MAXM) * NQ), *ak = dalloc<float>(q, size_t(MAXM) * NKV);
    float *bq = dalloc<float>(q, size_t(MAXM) * NQ), *bk = dalloc<float>(q, size_t(MAXM) * NKV);
    for (int i = 0; i < slots; ++i) {
        wq[size_t(i)] = dalloc<uint8_t>(q, qd::weight_bytes(NQ, K));
        wkv[size_t(i)] = dalloc<uint8_t>(q, qd::weight_bytes(NKV, K));
        gen(q, wq[size_t(i)], wkv[size_t(i)], x, uint32_t(0x5f00 + i), 0);
    }
    q.wait_and_throw();
    for (int M : ABBA_M) {
        auto A = [&] { for (int i = 0; i < slots; ++i) separate(q, wq[size_t(i)], wkv[size_t(i)], x, aq, ak, M); };
        auto B = [&] {
            for (int i = 0; i < slots; ++i) require(fused(q, wq[size_t(i)], wkv[size_t(i)], x, bq, bk, M), "B");
        };
        A();
        B();
        long long sa = 0, sb = 0;
        for (int rep = 0; rep < reps; ++rep) {
            const long long a1 = timed(q, A), b1 = timed(q, B), b2 = timed(q, B), a2 = timed(q, A);
            sa += a1 + a2;
            sb += b1 + b2;
        }
        require(fetch(q, aq, size_t(M) * NQ) == fetch(q, bq, size_t(M) * NQ), "ABBA qa mismatch");
        require(fetch(q, ak, size_t(M) * NKV) == fetch(q, bk, size_t(M) * NKV), "ABBA kv mismatch");
        const double per = double(slots) * 2 * reps;
        std::printf("SPEEDUP M=%d slots=%d A_us=%.3f B_us=%.3f SPEEDUP=%.4fx mismatches=0\n", M, slots,
                    double(sa) / per / 1e3, double(sb) / per / 1e3, double(sa) / double(sb));
        if (M <= 8) {  // R = 2 vs the default R = 1 for the wq_a half (information only)
            auto C = [&] {
                for (int i = 0; i < slots; ++i) require(fused(q, wq[size_t(i)], wkv[size_t(i)], x, bq, bk, M, 2), "C");
            };
            C();
            long long s1 = 0, s2 = 0;
            for (int rep = 0; rep < reps; ++rep) {
                const long long b1 = timed(q, B), c1 = timed(q, C), c2 = timed(q, C), b2 = timed(q, B);
                s1 += b1 + b2;
                s2 += c1 + c2;
            }
            std::printf("RCHECK M=%d R1_us=%.3f R2_us=%.3f R2_over_R1=%.4fx\n", M, double(s1) / per / 1e3,
                        double(s2) / per / 1e3, double(s1) / double(s2));
        }
    }
    for (int i = 0; i < slots; ++i) {
        sycl::free(wq[size_t(i)], q);
        sycl::free(wkv[size_t(i)], q);
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(aq), static_cast<void*>(ak), static_cast<void*>(bq),
                    static_cast<void*>(bk)})
        sycl::free(p, q);
    std::printf("ABBA_DONE failures=0\n");
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    try {
        host_checks();
        std::printf("HOST checks=%zu failures=0\n", checks);
        if (mode != "--gpu" && mode != "--gpu-abba") {
            std::printf("SKIPPED GPU stages (pass --gpu or --gpu-abba)\n");
            return 0;
        }
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        const auto dev = q.get_device();
        std::string pci = "unknown";
        if (dev.has(sycl::aspect::ext_intel_pci_address))
            pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
        std::printf("DEVICE name=%s pci=%s\n", dev.get_info<sycl::info::device::name>().c_str(), pci.c_str());
        if (mode == "--gpu") parity(q);
        else {
            const char* r = std::getenv("W22F_ABBA_REPS");
            abba(q, std::max(1, r ? std::atoi(r) : 2));
        }
        q.wait_and_throw();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL FAIL: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("W22F_%s_PASS\n", mode == "--gpu" ? "GPU" : "ABBA");
    return 0;
}
#endif
