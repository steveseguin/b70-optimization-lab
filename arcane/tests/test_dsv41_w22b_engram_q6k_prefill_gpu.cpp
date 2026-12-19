// Wave-22B Track B: single-launch 0-ULP Q6_K engram_kv (25600 x 6144) prefill gate for DeepSeek-V4.1-Flash-1214.
//
//   (host-only, -DB70_SHARED_HOST_ONLY)  validator / geometry / policy / plan checks (incl. env overrides)
//   --gpu        Card 5 (0000:e3:00.0): independent M = 1 oracle == shipped M = 1 (512 tokens, 4 patterns),
//                try_launch_sliced_multirow_lossless + direct prefill memcmp == 0 for M in PARITY_M, guards.
//   --gpu-abba   cold-DRAM (369 MiB ring of distinct weights) A/B/B/A: A = Mode::legacy M = 8 slices vs
//                B = single-launch Q6_K prefill for M in {16, 32, 64, 256, 512}; verifies selected iff min >= 1.05x.
//
// Built with B70_DSV41_KQUANT_PF_STANDALONE: no xe2_gemv.hpp / xe2_dsv41_woa_strided.hpp.
#ifndef B70_DSV41_KQUANT_PF_STANDALONE
#define B70_DSV41_KQUANT_PF_STANDALONE 1
#endif
#include "deepseek41_lossless_prefill_slice.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace q6 = b70::dsv41_lossless_q6k;
namespace q6d = b70::dsv41_lossless_q6k::detail;
namespace pfs = b70::dsv41_lossless_pf_slice;
namespace kpf = b70::dsv41_lossless_pf_slice::kpf;

constexpr int kN = q6d::n_engram;  // 25600
constexpr int kK = q6d::k_engram;  // 6144
#ifndef B70_SHARED_HOST_ONLY
constexpr size_t kRingBytes = size_t(256) << 20;
#ifdef B70_DSV41_WIDE_TEST
constexpr int kMaxM = 1024;
constexpr std::array kParityM{513, 641, 1023, 1024};
#else
constexpr int kMaxM = 512;
constexpr std::array kParityM{9, 16, 32, 37, 64, 255, 256, 511, 512};
#endif
constexpr std::array kAbbaM{16, 32, 64, 256, 512};
#endif

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}
void* fake(uintptr_t p) { return reinterpret_cast<void*>(p); }
float* fake_f(uintptr_t p) { return reinterpret_cast<float*>(p); }

bool env_on(const char* name) {
    const char* s = std::getenv(name);
    return !(s && std::strcmp(s, "0") == 0);
}

void host_checks() {
    constexpr uintptr_t T = uintptr_t(1) << 40;
    constexpr uintptr_t W = T, X = 2 * T, Y = 3 * T;

    require(kN == 25600 && kK == 6144, "engram_kv shape constants");
    require(q6d::supported_shape(kN, kK) && q6d::supported_pf_shape(kN, kK), "engram_kv supported");
    for (int m = 1; m <= 8; ++m) require(q6d::q6k_mr_cfg(kN, kK, m) == 0, "decode table unchanged for engram_kv");

    const size_t rb = ggml_row_bytes(GGML_Q6_K, kK);
    require(rb == q6d::row_bytes(kK), "q6k row_bytes");
    for (int M : {9, 16, 32, 63, 64, 255, 512})
        require(q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, kN, kK), "engram valid_pf_multi_io");
    for (int M : {-1, 0, 1, 8, 513, 1 << 16})
        require(!q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, kN, kK), "engram rejects invalid M");

    require(!q6d::valid_pf_multi_io(false, fake(W), fake(X), fake(Y), 64, kN, kK), "engram requires in_order");
    require(!q6d::valid_pf_multi_io(true, nullptr, fake(X), fake(Y), 64, kN, kK), "engram null weight");
    require(!q6d::valid_pf_multi_io(true, fake(W + 8), fake(X), fake(Y), 64, kN, kK), "engram align weight");
    require(!q6d::valid_pf_multi_io(true, fake(W), fake(X + 16), fake(Y), 64, kN, kK), "engram align x");
    require(!q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y + 16), 64, kN, kK), "engram align y");
    require(!q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(X + 64), 64, kN, kK), "engram overlap x/y");
    require(!q6d::valid_pf_multi_io(true, fake(UINTPTR_MAX - 4095), fake(X), fake(Y), 64, kN, kK), "engram overflow");

    const auto cfg = q6d::pf_cfg(q6::pf::multi);
    require(q6d::pf_geometry_ok(q6::pf::multi, kN, kK, cfg), "engram pf geometry ok");
    require(2 * cfg.mt * q6::pf::kc * 4 <= 16384 && cfg.r == 2, "engram 16 KiB SLM R=2");

    require(kpf::multi_family(GGML_Q6_K, kN, kK) == kpf::Family::q6k_engram, "kpf multi_family q6k_engram");
    require(kpf::min_m(kpf::Family::q6k_engram) == 256, "kpf min_m(q6k_engram) == 256");

    const bool expected_auto = env_on("B70_DSV41_LOSSLESS_KQUANT_PF") &&
                               env_on("B70_DSV41_LOSSLESS_ENGRAM_Q6K_PF");
    require(pfs::plan_multirow(true, GGML_Q6_K, fake(W), rb, fake_f(X), fake_f(Y), 256, kN, kK, true).total_rows == 0,
            "engram plan_multirow declines without VerifyScope");
    VerifyScope vs;
    const int prev_width = verify_chunk_width();
    set_verify_chunk_width(kVerifyChunkMax);
    for (int M : {1, 8, 9, 16, 32, 64, 255}) {
        require(!kpf::selected(kpf::Family::q6k_engram, M), "engram automatic disabled below M=256");
        if (M > 8) {
            const auto plan = pfs::plan_multirow(true, GGML_Q6_K, fake(W), rb, fake_f(X), fake_f(Y), M, kN, kK, true);
            require(plan.total_rows == 0, "engram plan_multirow declines M < 256 in automatic mode");
        }
    }
    for (int M : {256, 511, 512}) {
        require(kpf::selected(kpf::Family::q6k_engram, M) == expected_auto, "engram automatic M >= 256");
        const auto plan = pfs::plan_multirow(true, GGML_Q6_K, fake(W), rb, fake_f(X), fake_f(Y), M, kN, kK, true);
        require((plan.total_rows == M) == expected_auto, "engram plan_multirow obeys env at M >= 256");
    }
    {
        kpf::ModeScope single(kpf::Mode::single);
        for (int M : {9, 37, 256, 512}) {
            require(kpf::selected(kpf::Family::q6k_engram, M), "engram Mode::single selected");
            const auto plan = pfs::plan_multirow(true, GGML_Q6_K, fake(W), rb, fake_f(X), fake_f(Y), M, kN, kK, true);
            require(plan.total_rows == M, "engram plan_multirow allows Mode::single");
        }
        {
            kpf::ModeScope legacy(kpf::Mode::legacy);
            for (int M : {9, 37, 256, 512}) {
                require(!kpf::selected(kpf::Family::q6k_engram, M), "engram Mode::legacy declined");
                const auto plan = pfs::plan_multirow(true, GGML_Q6_K, fake(W), rb, fake_f(X), fake_f(Y), M, kN, kK, true);
                require(plan.total_rows == M, "engram plan_multirow allows Mode::legacy");
            }
        }
        require(kpf::selected(kpf::Family::q6k_engram, 256), "engram ModeScope restore");
        set_verify_chunk_width(4);
        require(!kpf::selected(kpf::Family::q6k_engram, 512), "engram verify_chunk_width < 8 declined");
        set_verify_chunk_width(kVerifyChunkMax);
    }
    set_verify_chunk_width(prev_width);
}

#ifndef B70_SHARED_HOST_ONLY
inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline uint32_t hash3(uint32_t seed, uint32_t a, uint32_t b) { return mix32(seed ^ mix32(a ^ mix32(b + 0x9e3779b9u))); }

auto props() {
    namespace oneapi = sycl::ext::oneapi::experimental;
    return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
}

inline uint16_t f32_bits_to_f16(uint32_t f) {
    const uint32_t sign = (f >> 16) & 0x8000u, a = f & 0x7fffffffu;
    if (a >= 0x47800000u) return uint16_t(sign | 0x7bffu);
    if (a < 0x38800000u) {
        const uint32_t shift = 113u - (a >> 23);
        const uint32_t m = (a & 0x7fffffu) | 0x800000u;
        return shift >= 24 ? uint16_t(sign) : uint16_t(sign | ((m + (1u << (shift - 1)) - 1u) >> shift));
    }
    const uint32_t h = a - 0x38000000u;
    return uint16_t(sign | ((h + 0xfffu + ((h >> 13) & 1u)) >> 13));
}

struct GenQ6kWeights {
    uint8_t* dst;
    uint32_t seed;
    int scale_mode;
    void operator()(sycl::id<1> id) const {
        const size_t bi = id[0];
        uint8_t* blk = dst + bi * 210u;
        const uint32_t h = mix32(seed ^ uint32_t(bi) * 0x9e3779b9u);
        for (size_t off = 0; off < 208u; off += 4) {
            const uint32_t w = mix32(h + uint32_t(off));
            blk[off + 0] = uint8_t(w);
            blk[off + 1] = uint8_t(w >> 8);
            blk[off + 2] = uint8_t(w >> 16);
            blk[off + 3] = uint8_t(w >> 24);
        }
        uint32_t ex = 127u - 7u + ((h >> 8) & 11u);
        if (scale_mode == 1) {
            const uint32_t k = (h >> 20) & 3u;
            ex = k == 0 ? 127u - 18u : k == 1 ? 127u + 12u : k == 2 ? 127u : 127u - 12u;
        }
        const uint32_t fbits = ((h & 1u) << 31) | (ex << 23) | ((h >> 1) & 0x7fffffu);
        const uint16_t d = f32_bits_to_f16(fbits);
        blk[208] = uint8_t(d & 0xffu);
        blk[209] = uint8_t(d >> 8);
    }
};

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
            v = sycl::bit_cast<float>(sign | ((127u + 10u + (h & 7u)) << 23) | ((h >> 3) & 0x7fffffu));
        } else {
            const uint32_t sel = (h >> 28) & 7u;
            v = sel == 0 ? 0x1p17f : sel == 1 ? -0x1p17f : sel == 2 ? 1.0f : sel == 3 ? -1.0f
              : sel == 4 ? -0.0f : -float(h & 0xffffu) * 0x1p-12f;
        }
        x[i] = v;
    }
};

inline uint16_t u16(const uint8_t* p) { return uint16_t(p[0] | (uint16_t(p[1]) << 8)); }

// Independent transcription of GemvMRKernel<GGML_Q6_K> M=1 chain.
struct OracleQ6k {
    const uint8_t* w;
    const float* x;
    float* y;
    int rows, K, M;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return props(); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const size_t id = it.get_global_linear_id() / 16;
        const int row = int(id % size_t(rows)), tok = int(id / size_t(rows));
        if (tok >= M) return;
        const uint8_t* wr = w + size_t(row) * size_t(K / 256) * 210u;
        const float* xr = x + size_t(tok) * K;
        const int q_sel = lane >> 3, l4 = (lane & 7) * 4, is = (lane >> 2) & 1;
        float acc = 0.0f;
        for (int b = 0; b < K / 256; ++b) {
            const uint8_t* blk = wr + size_t(b) * 210u;
            const float d = f16_bits_to_f32(u16(blk + 208));
            for (int h = 0; h < 2; ++h) {
                const float sc_lo = d * float(int8_t(blk[192 + h * 8 + q_sel * 2 + is]));
                const float sc_hi = d * float(int8_t(blk[192 + h * 8 + 4 + q_sel * 2 + is]));
                const float* xl = xr + b * 256 + h * 128 + q_sel * 32 + l4;
                const float* xh = xl + 64;
                float wl[4], wh[4];
                for (int j = 0; j < 4; ++j) {
                    const uint32_t ql = blk[h * 64 + lane * 4 + j], qh = blk[128 + h * 32 + l4 + j];
                    wl[j] = float(int((ql & 15u) | (((qh >> (q_sel * 2)) & 3u) << 4)) - 32);
                    wh[j] = float(int((ql >> 4) | (((qh >> (4 + q_sel * 2)) & 3u) << 4)) - 32);
                }
                const float dl = mac(mac(mac(wl[0] * xl[0], wl[1], xl[1]), wl[2], xl[2]), wl[3], xl[3]);
                const float dh = mac(mac(mac(wh[0] * xh[0], wh[1], xh[1]), wh[2], xh[2]), wh[3], xh[3]);
                acc = mac(mac(acc, sc_lo, dl), sc_hi, dh);
            }
        }
        const float v = sycl::reduce_over_group(sg, acc, sycl::plus<float>()) + 0.0f;
        if (lane == 0) y[size_t(tok) * rows + row] = v;
    }
};

struct Mismatch {
    const uint32_t *a, *b;
    uint32_t* count;
    void operator()(sycl::id<1> i) const {
        if (a[i] != b[i]) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*count)++;
    }
};

template<class T>
T* dalloc(sycl::queue& q, size_t count) {
    auto* p = static_cast<T*>(sycl::aligned_alloc_device(64, std::max<size_t>(count, 1) * sizeof(T), q));
    require(p != nullptr, "device allocation");
    return p;
}

struct Slot {
    uint8_t* w = nullptr;
    float *x = nullptr, *a = nullptr, *b = nullptr;
};

Slot alloc_slot(sycl::queue& q, bool ab) {
    Slot s;
    s.w = dalloc<uint8_t>(q, q6d::weight_bytes(kN, kK));
    s.x = dalloc<float>(q, size_t(kMaxM) * kK);
    s.a = dalloc<float>(q, size_t(kMaxM) * kN + 64);
    if (ab) s.b = dalloc<float>(q, size_t(kMaxM) * kN + 64);
    return s;
}

void free_slot(sycl::queue& q, Slot& s) {
    for (void* p : {static_cast<void*>(s.w), static_cast<void*>(s.x), static_cast<void*>(s.a), static_cast<void*>(s.b)})
        if (p) sycl::free(p, q);
    s = {};
}

void gen_slot(sycl::queue& q, const Slot& s, uint32_t seed, int pattern) {
    const int smode = pattern == 1 || pattern == 2 ? 1 : 0;
    q.parallel_for(sycl::range<1>(size_t(kN) * (kK / 256)), GenQ6kWeights{s.w, seed * 2 + 1, smode});
    q.parallel_for(sycl::range<1>(size_t(kMaxM) * kK), GenX{s.x, seed * 7 + 3, pattern});
}

struct Host {
    sycl::queue& q;
    float* p;
    Host(sycl::queue& queue, size_t count) : q(queue), p(sycl::malloc_host<float>(count, queue)) {
        require(p != nullptr, "host allocation");
    }
    ~Host() { sycl::free(p, q); }
    void get(const float* d, size_t count) { q.memcpy(p, d, count * sizeof(float)).wait_and_throw(); }
};

void compare_prefix(int M, int pattern, const char* path, const float* ref, const float* got, size_t total) {
    const size_t n = size_t(M) * kN;
    if (std::memcmp(ref, got, n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t a, b;
            std::memcpy(&a, ref + i, 4);
            std::memcpy(&b, got + i, 4);
            if (a != b) {
                std::fprintf(stderr, "q6k_engram %s M=%d pattern=%d first mismatch i=%zu ref=%08x got=%08x\n",
                             path, M, pattern, i, a, b);
                break;
            }
        }
        throw std::runtime_error("0-ULP parity failed");
    }
    for (size_t i = n; i < total; ++i) {
        uint32_t b;
        std::memcpy(&b, got + i, 4);
        if (b != UINT32_MAX) throw std::runtime_error("canary overwritten past M rows");
    }
}

void parity(sycl::queue& q) {
    Slot s = alloc_slot(q, true);
    const size_t total = size_t(kMaxM) * kN + 64;
    const size_t rb = ggml_row_bytes(GGML_Q6_K, kK);
    Host r0(q, total), g0(q, total);
    size_t cases = 0, floats = 0;
    for (int pattern = 0; pattern < 4; ++pattern) {
        gen_slot(q, s, uint32_t(0x22b0 + pattern), pattern);
        q.parallel_for(sycl::nd_range<1>(size_t(kN) * kMaxM * 16, 128), OracleQ6k{s.w, s.x, s.a, kN, kK, kMaxM});
        for (int m = 0; m < kMaxM; ++m) {
            require(q6::try_launch_dsv41_lossless_multirow_q6k(
                        q, s.w, s.x + size_t(m) * kK, s.b + size_t(m) * kN, 1, kN, kK, 2),
                    "shipped M=1 R=2 declined");
        }
        r0.get(s.a, size_t(kMaxM) * kN);
        g0.get(s.b, size_t(kMaxM) * kN);
        require(std::memcmp(r0.p, g0.p, size_t(kMaxM) * kN * sizeof(float)) == 0, "oracle != shipped M=1");
        std::printf("ORACLE family=q6k_engram pattern=%d tokens=%d shipped_m1_memcmp=0\n", pattern, kMaxM);

        VerifyScope vs;
        auto run_case = [&](const char* path, int M, auto&& launch) {
            q.memset(s.b, 0xff, total * sizeof(float));
            require(launch(M), "parity launch declined");
            g0.get(s.b, total);
            compare_prefix(M, pattern, path, r0.p, g0.p, total);
            ++cases;
            floats += size_t(M) * kN;
            std::printf("PARITY family=q6k_engram path=%s M=%d pattern=%d memcmp=0 max_ulp_diff=0\n", path, M, pattern);
        };
        for (int M : kParityM) {
            if (M >= 256) {
                run_case("auto", M, [&](int m) {
                    return pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb, s.x, s.b, m, kN, kK, true);
                });
            } else {
                kpf::ModeScope mk(kpf::Mode::single);
                run_case("single", M, [&](int m) {
                    return pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb, s.x, s.b, m, kN, kK, true);
                });
            }
        }
        {
            kpf::ModeScope mk(kpf::Mode::legacy);
            run_case("legacy", 37, [&](int m) {
                return pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb, s.x, s.b, m, kN, kK, true);
            });
        }
        run_case("direct", 255, [&](int m) {
            return q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, s.w, s.x, s.b, m, kN, kK);
        });
    }
    free_slot(q, s);
    std::printf("GPU 0-ULP parity_cases=%zu floats=%zu failures=0\n", cases, floats);
}

void guard_checks(sycl::queue& q) {
    Slot s = alloc_slot(q, false);
    const size_t on = size_t(kMaxM) * kN + 64;
    const size_t rb = ggml_row_bytes(GGML_Q6_K, kK);
    float* out = dalloc<float>(q, on);
    q.memset(out, 0xff, on * sizeof(float)).wait_and_throw();
    sycl::queue ooo(q.get_context(), q.get_device());
    size_t guards = 0;
    auto expect = [&](bool launched, const char* what) {
        if (launched) {
            std::fprintf(stderr, "guard accepted: %s\n", what);
            throw std::runtime_error("guard failed");
        }
        ++guards;
    };
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, s.w, s.x, out, 8, kN, kK), "direct M=8");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, s.w, s.x, out, 513, kN, kK), "direct M=513");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(ooo, s.w, s.x, out, 64, kN, kK), "direct ooo");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, s.w + 8, s.x, out, 64, kN, kK), "direct w align");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, s.w, s.x + 4, out, 64, kN, kK), "direct x align");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, s.w, s.x, s.x, 64, kN, kK), "direct overlap");
    for (int M : {1, 8, 9, 16, 32, 64, 255, 256, 512}) {
        // Without VerifyScope all >8 should decline; inside VerifyScope M=9..255 should decline automatically.
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb, s.x, out, M, kN, kK, true),
               "wrapper without VerifyScope");
    }
    {
        VerifyScope vs;
        for (int M : {1, 8, 9, 16, 32, 64, 255})
            expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb, s.x, out, M, kN, kK, true),
                   "wrapper automatic below min_m");
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb + 2, s.x, out, 256, kN, kK, true),
               "wrapper rb");
        expect(pfs::try_launch_sliced_multirow_lossless(ooo, GGML_Q6_K, s.w, rb, s.x, out, 256, kN, kK, true),
               "wrapper ooo");
        set_verify_chunk_width(4);
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb, s.x, out, 256, kN, kK, true),
               "wrapper verify chunk");
        set_verify_chunk_width(kVerifyChunkMax);
    }
    q.wait_and_throw();
    Host host(q, on);
    host.get(out, on);
    for (size_t i = 0; i < on; ++i) {
        uint32_t b;
        std::memcpy(&b, host.p + i, 4);
        require(b == UINT32_MAX, "rejected launch wrote output");
    }
    sycl::free(out, q);
    free_slot(q, s);
    std::printf("GUARDS rejected=%zu canary_intact=1\n", guards);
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
    const size_t wb = q6d::weight_bytes(kN, kK);
    const size_t rb = ggml_row_bytes(GGML_Q6_K, kK);
    const int slots = int(std::max<size_t>(2, (kRingBytes + wb - 1) / wb));
    std::vector<Slot> ring;
    for (int i = 0; i < slots; ++i) {
        ring.push_back(alloc_slot(q, true));
        gen_slot(q, ring.back(), uint32_t(0x5b00 + i), 0);
    }
    q.wait_and_throw();
    const double ring_mib = double(wb) * slots / double(1 << 20);
    uint32_t* count = sycl::malloc_shared<uint32_t>(1, q);
    require(count != nullptr, "shared count alloc");
    for (int M : kAbbaM) {
        VerifyScope vs;
        auto pass = [&](bool single, bool b) {
            kpf::ModeScope mk(single ? kpf::Mode::single : kpf::Mode::legacy);
            for (auto& s : ring) {
                float* y = b ? s.b : s.a;
                require(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, s.w, rb, s.x, y, M, kN, kK, true),
                        "ABBA launch");
            }
        };
        auto A = [&] { pass(false, false); };
        auto B = [&] { pass(true, true); };
        A();
        B();
        long long sa = 0, sb = 0;
        for (int rep = 0; rep < reps; ++rep) {
            const long long a1 = timed(q, A), b1 = timed(q, B), b2 = timed(q, B), a2 = timed(q, A);
            sa += a1 + a2;
            sb += b1 + b2;
            std::printf("ABBA family=q6k_engram M=%d slots=%d ring_mib=%.0f rep=%d A1_ns=%lld B1_ns=%lld "
                        "B2_ns=%lld A2_ns=%lld\n", M, slots, ring_mib, rep, a1, b1, b2, a2);
        }
        *count = 0;
        for (auto& s : ring) {
            q.parallel_for(sycl::range<1>(size_t(M) * kN),
                           Mismatch{reinterpret_cast<const uint32_t*>(s.a),
                                    reinterpret_cast<const uint32_t*>(s.b), count});
        }
        q.wait_and_throw();
        require(*count == 0, "ABBA output mismatch");
        const double a_us = double(sa) / (2.0 * reps * slots * 1e3);
        const double b_us = double(sb) / (2.0 * reps * slots * 1e3);
        std::printf("SPEEDUP family=q6k_engram M=%d slots=%d A_us=%.3f B_us=%.3f SPEEDUP=%.4fx mismatches=0\n",
                    M, slots, a_us, b_us, a_us / b_us);
        std::printf("POLICY family=q6k_engram M=%d single=%d min_m=%d\n",
                    M, kpf::selected(kpf::Family::q6k_engram, M) ? 1 : 0, kpf::min_m(kpf::Family::q6k_engram));
    }
    sycl::free(count, q);
    for (auto& s : ring) free_slot(q, s);
    std::printf("ABBA_DONE family=q6k_engram failures=0\nW22B_ENGRAM_ABBA_PASS\n");
}
#endif
} // namespace

int main(int argc, char** argv) try {
    host_checks();
#ifdef B70_SHARED_HOST_ONLY
    (void)argc; (void)argv;
    std::printf("CPU W22B engram host checks=%zu failures=0\n", checks);
#else
    bool gpu = false, abba_mode = false;
    int reps = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu") gpu = true;
        else if (a == "--gpu-abba") { gpu = true; abba_mode = true; }
        else if (a.rfind("--reps=", 0) == 0) reps = std::max(1, std::atoi(a.c_str() + 7));
        else throw std::invalid_argument(a);
    }
    if (!gpu) {
        std::printf("CPU W22B engram host checks=%zu failures=0\n", checks);
        return 0;
    }
    const sycl::device dev{sycl::gpu_selector_v};
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:e3:00.0" &&
            name.find("B70") != std::string::npos, "Card 5 B70 (0000:e3:00.0) required");
    const size_t free_b = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require(free_b >= (6ull << 30), "Card 5 < 6 GiB free");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("DEVICE name=%s pci=%s free_GiB=%.1f\n", name.c_str(), pci.c_str(), double(free_b) / double(1ull << 30));
    if (abba_mode) {
        abba(q, reps);
    } else {
        parity(q);
        guard_checks(q);
        std::printf("W22B_ENGRAM_GPU_PASS host_checks=%zu failures=0\n", checks);
    }
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
