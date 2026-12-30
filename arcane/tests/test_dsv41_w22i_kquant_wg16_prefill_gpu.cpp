// Wave-22I Track B. 0-ULP WG_SG=16 (256 work-items) Q6_K / Q5_K prefill (M > 8), DeepSeek V4.1.
//
//   (host-only, -DB70_SHARED_HOST_ONLY=1)     geometry, policy, env toggle checks
//   --gpu                                    memcmp == 0 across M = {17, 32, 64, 128, 131, 256, 509, 512}
//   --bench-wg8 / --bench-wg16               single-arm cold-DRAM (>= 256 MiB ring) throughput for two-process ABBA
//
// Built with -DB70_DSV41_KQUANT_PF_STANDALONE=1: no xe2_gemv.hpp / xe2_dsv41_woa_strided.hpp.
#ifndef B70_DSV41_KQUANT_PF_STANDALONE
#define B70_DSV41_KQUANT_PF_STANDALONE 1
#endif
#include "deepseek41_lossless_prefill_slice.hpp"
#include "dsv41_plan_config.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace q6 = b70::dsv41_lossless_q6k;
namespace q6d = b70::dsv41_lossless_q6k::detail;
namespace q5 = b70::dsv41_lossless_q5k;
namespace q5d = b70::dsv41_lossless_q5k::detail;
namespace shx = b70::dsv41_lossless_shexp;

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}
void* fake(uintptr_t p) { return reinterpret_cast<void*>(p); }

void host_checks() {
    // 1. Q6_K WG_SG=16 geometry checks (MT=8 and MT=16, R=1 and R=2; wq_a stays WG_SG=8).
    for (int mt : {8, 16}) {
        for (int r : {1, 2}) {
            const q6d::PfCfg c{mt, r, 16};
            require(q6d::pf_geometry_ok(q6::pf::multi, q6d::nq_b, q6d::kq_b, c, 8), "q6 wq_b wg8");
            require(q6d::pf_geometry_ok(q6::pf::multi, q6d::nq_b, q6d::kq_b, c, 16), "q6 wq_b wg16");
            require(q6d::pf_geometry_ok(q6::pf::multi, q6d::no_b, q6d::ko_b, c, 16), "q6 wo_b wg16");
            require(q6d::pf_geometry_ok(q6::pf::multi, q6d::n_engram, q6d::k_engram, c, 16), "q6 engram wg16");
            require(q6d::pf_geometry_ok(q6::pf::dual_qkv, 0, q6d::kqkv, c, 16), "q6 qkv wg16");
            require(q6d::pf_geometry_ok(q6::pf::woa, 0, q6d::woa_k, c, 16), "q6 woa wg16");
        }
    }
    require(!q6d::pf_geometry_ok(q6::pf::multi, q6d::nq_b, q6d::kq_b, {8, 2, 16}, 12), "q6 invalid wgsg");

    // 2. Q6_K pf_use_wg16 policy checks (promoted verified shapes at M >= 64; wq_a stays false).
    for (int M : {64, 128, 256, 512}) {
        require(q6d::pf_use_wg16(q6::pf::multi, q6d::nq_b, q6d::kq_b, M, 16, 2), "q6 wq_b M>=64 wg16");
        require(q6d::pf_use_wg16(q6::pf::multi, q6d::no_b, q6d::ko_b, M, 16, 2), "q6 wo_b M>=64 wg16");
        require(q6d::pf_use_wg16(q6::pf::multi, q6d::n_engram, q6d::k_engram, M, 16, 2), "q6 eng M>=64 wg16");
        require(q6d::pf_use_wg16(q6::pf::dual_qkv, q6d::nq + q6d::nkv, q6d::kqkv, M, 16, 2), "q6 qkv M>=64 wg16");
        require(q6d::pf_use_wg16(q6::pf::woa, q6d::woa_y_pitch, q6d::woa_k, M, 16, 2), "q6 woa M>=64 wg16");
        require(!q6d::pf_use_wg16(q6::pf::multi, q6d::nq, q6d::kqkv, M, 16, 2), "q6 wq_a stays wg8");
    }
    require(!q6d::pf_use_wg16(q6::pf::multi, q6d::nq_b, q6d::kq_b, 8, 8, 2), "q6 M<=8 off");
    require(!q6d::pf_use_wg16(q6::pf::multi, q6d::nq_b, q6d::kq_b, 63, 8, 2), "q6 M<64 off");
    require(!q6d::pf_use_wg16(q6::pf::multi, q6d::nq_b, q6d::kq_b, 513, 16, 2), "q6 M>512 off");

    // 3. Q5_K geometry & selective policy checks (only shexp M=128 uses wg16; wq_b/wo_b/sh_down stay wg8).
    require(q5d::pf_geometry_ok(q5::pf::multi, q5d::nq_b, q5d::kq_b, q5d::pf_cfg(q5::pf::multi), 16), "q5 wq_b wg16");
    require(q5d::pf_geometry_ok(q5::pf::shexp, q5d::ff, q5d::kqkv, q5d::pf_cfg(q5::pf::shexp), 16), "q5 shexp wg16");
    require(!q5d::pf_use_wg16(q5::pf::multi, q5d::nq_b, q5d::kq_b, 128, 8, 2), "q5 wq_b M128 stays wg8");
    require(q5d::pf_use_wg16(q5::pf::shexp, q5d::ff, q5d::kqkv, 128, 8, 1), "q5 shexp M128 wg16");
    require(!q5d::pf_use_wg16(q5::pf::multi, q5d::no_b, q5d::ko_b, 128, 8, 2), "q5 wo_b stays wg8");
    require(!q5d::pf_use_wg16(q5::pf::multi, q5d::nsh, q5d::ksh, 128, 8, 2), "q5 sh_down stays wg8");
    require(!q5d::pf_use_wg16(q5::pf::multi, q5d::nq_b, q5d::kq_b, 512, 8, 2), "q5 wq_b M512 stays wg8");
    require(!q5d::pf_use_wg16(q5::pf::shexp, q5d::ff, q5d::kqkv, 512, 8, 1), "q5 shexp M512 stays wg8");

    // 4. Env toggle contract.
    const char* env = std::getenv("B70_DSV41_LOSSLESS_KQUANT_WG16");
    const bool expect_on = !(env && std::strcmp(env, "0") == 0);
    const auto plan = b70::kernel_plan::dsv41_plan();
    require(q6d::pf_wg16_env_enabled(plan) == expect_on, "q6 env toggle");
    require(q5d::pf_wg16_env_enabled(plan) == expect_on, "q5 env toggle");

    // Dummy alignment checks remain active.
    constexpr uintptr_t T = uintptr_t(1) << 40;
    require(q6d::valid_pf_multi_io(true, fake(T), fake(2 * T), fake(3 * T), 128, q6d::nq_b, q6d::kq_b), "q6 io");
    require(q5d::valid_pf_multi_io(true, fake(T), fake(2 * T), fake(3 * T), 128, q5d::nq_b, q5d::kq_b), "q5 io");
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct FamSpec {
    const char* name;
    bool is_q6;
    int fam;
    int N, K;
    int N0, N1;
    int x_pitch, y0_pitch, y1_pitch;
};

constexpr FamSpec kFams[] = {
    {"q6k_wq_b",      true,  q6::pf::multi,    q6d::nq_b,          q6d::kq_b,    q6d::nq_b, 0,        q6d::kq_b,       q6d::nq_b,       0},
    {"q6k_wo_b",      true,  q6::pf::multi,    q6d::no_b,          q6d::ko_b,    q6d::no_b, 0,        q6d::ko_b,       q6d::no_b,       0},
    {"q6k_engram_kv", true,  q6::pf::multi,    q6d::n_engram,      q6d::k_engram,q6d::n_engram,0,     q6d::k_engram,   q6d::n_engram,   0},
    {"q6k_woa",       true,  q6::pf::woa,      q6d::woa_y_pitch,   q6d::woa_k,   q6d::woa_y_pitch,0,  q6d::woa_x_pitch,q6d::woa_y_pitch,0},
    {"q6k_dual_qkv",  true,  q6::pf::dual_qkv, q6d::nq + q6d::nkv, q6d::kqkv,    q6d::nq,   q6d::nkv, q6d::kqkv,       q6d::nq,         q6d::nkv},
    {"q5k_wq_b",      false, q5::pf::multi,    q5d::nq_b,          q5d::kq_b,    q5d::nq_b, 0,        q5d::kq_b,       q5d::nq_b,       0},
    {"q5k_shexp",     false, q5::pf::shexp,    q5d::ff,            q5d::kqkv,    q5d::ff,   q5d::ff,  q5d::kqkv,       q5d::ff,         0},
};
constexpr int NFAM = int(sizeof(kFams) / sizeof(kFams[0]));

void fill_random_u32(std::vector<uint8_t>& buf, uint32_t seed) {
    uint32_t x = seed * 0x9e3779b9u + 0x1234567u;
    uint32_t* p = reinterpret_cast<uint32_t*>(buf.data());
    const size_t n = buf.size() / 4;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        p[i] = x;
    }
}

void make_q6k_valid_scales(std::vector<uint8_t>& w, int rows, int K) {
    // Clamp FP16 d bytes to reasonable finite floats to keep 0-ULP comparison free of NaN/Inf divergence.
    const size_t rb = q6d::row_bytes(K);
    const int blocks = K / 256;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + size_t(r) * rb;
        for (int b = 0; b < blocks; ++b) {
            uint8_t* blk = row + size_t(b) * 210;
            // Small well-behaved FP16 d values in [2^-8, 2^-4]
            const uint16_t d = uint16_t(0x2800u + ((r * 31 + b * 17) & 0x03ffu));
            blk[208] = uint8_t(d & 0xffu);
            blk[209] = uint8_t(d >> 8);
        }
    }
}

void make_q5k_valid_scales(std::vector<uint8_t>& w, int rows, int K) {
    const size_t rb = q5d::row_bytes(K);
    const int blocks = K / 256;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = w.data() + size_t(r) * rb;
        for (int b = 0; b < blocks; ++b) {
            uint8_t* blk = row + size_t(b) * 176;
            const uint16_t d = uint16_t(0x2800u + ((r * 23 + b * 13) & 0x03ffu));
            const uint16_t dm = uint16_t(0x2400u + ((r * 19 + b * 11) & 0x03ffu));
            blk[0] = uint8_t(d & 0xffu);
            blk[1] = uint8_t(d >> 8);
            blk[2] = uint8_t(dm & 0xffu);
            blk[3] = uint8_t(dm >> 8);
        }
    }
}

void fill_x_pattern(std::vector<float>& x, int pat, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < x.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = float(int(s >> 8) - (1 << 23)) / float(1 << 23);
        if (pat == 0) x[i] = u * 0.5f;
        else if (pat == 1) x[i] = (i % 7 == 0) ? 0.0f : -u * 1.25f;
        else if (pat == 2) x[i] = u * 1e-3f;
        else x[i] = (i & 1) ? 1.5f * u : -2.0f * u;
    }
}

void dispatch_kernel(sycl::queue& q, const FamSpec& f, const uint8_t* w0, const uint8_t* w1,
                     const float* x, float* y0, float* y1, int M, bool use_wg16) {
    if (f.is_q6) {
        const q6d::PfArgs a{w0, w1, x, y0, y1, M, f.N, f.K};
        const bool mt16 = q6d::pf_use_mt16(f.fam, f.N, f.K, M);
        if (f.fam == q6::pf::multi) {
            if (mt16) {
                if (use_wg16) q6d::submit_prefill<q6::pf::multi, 16, 2, 16>(q, a, 16);
                else q6d::submit_prefill<q6::pf::multi, 16, 2, 8>(q, a, 16);
            } else {
                if (use_wg16) q6d::submit_prefill<q6::pf::multi, 8, 2, 16>(q, a, 16);
                else q6d::submit_prefill<q6::pf::multi, 8, 2, 8>(q, a, 16);
            }
        } else if (f.fam == q6::pf::woa) {
            if (mt16) {
                if (use_wg16) q6d::submit_prefill<q6::pf::woa, 16, 2, 16>(q, a, 16);
                else q6d::submit_prefill<q6::pf::woa, 16, 2, 8>(q, a, 16);
            } else {
                if (use_wg16) q6d::submit_prefill<q6::pf::woa, 8, 2, 16>(q, a, 16);
                else q6d::submit_prefill<q6::pf::woa, 8, 2, 8>(q, a, 16);
            }
        } else {
            if (mt16) {
                if (use_wg16) q6d::submit_prefill<q6::pf::dual_qkv, 16, 2, 16>(q, a, 16);
                else q6d::submit_prefill<q6::pf::dual_qkv, 16, 2, 8>(q, a, 16);
            } else {
                if (use_wg16) q6d::submit_prefill<q6::pf::dual_qkv, 8, 2, 16>(q, a, 16);
                else q6d::submit_prefill<q6::pf::dual_qkv, 8, 2, 8>(q, a, 16);
            }
        }
    } else {
        const q5d::PfArgs a{w0, w1, x, y0, M, f.N, f.K, 10.0f};
        if (f.fam == q5::pf::multi) {
            if (use_wg16) q5d::submit_prefill<q5::pf::multi, 8, 2, 16>(q, a, 16);
            else q5d::submit_prefill<q5::pf::multi, 8, 2, 8>(q, a, 16);
        } else {
            if (use_wg16) q5d::submit_prefill<q5::pf::shexp, 8, 1, 16>(q, a, 16);
            else q5d::submit_prefill<q5::pf::shexp, 8, 1, 8>(q, a, 16);
        }
    }
}

void dispatch_public(sycl::queue& q, const FamSpec& f, const uint8_t* w0, const uint8_t* w1,
                     const float* x, float* y0, float* y1, int M) {
    const auto plan = b70::kernel_plan::dsv41_plan();
    if (f.is_q6) {
        if (f.fam == q6::pf::multi)
            require(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w0, x, y0, M, f.N, f.K, plan), "pub q6 multi");
        else if (f.fam == q6::pf::woa)
            require(q6::try_launch_dsv41_lossless_prefill_strided_woa_q6k(q, w0, x, y0, M, plan), "pub q6 woa");
        else
            require(q6::try_launch_dsv41_lossless_prefill_dual_qkv_q6k(q, w0, w1, x, y0, y1, M, plan), "pub q6 qkv");
    } else {
        if (f.fam == q5::pf::multi)
            require(q5::try_launch_dsv41_lossless_prefill_multirow_q5k(q, w0, x, y0, M, f.N, f.K, plan), "pub q5 multi");
        else
            require(shx::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(q, w0, w1, x, y0, 10.0f, M, 2304, 5120, plan),
                    "pub q5 shexp");
    }
}

void run_parity(sycl::queue& q) {
    constexpr int PARITY_M[] = {17, 32, 64, 128, 131, 256, 509, 512};
    size_t memcmp_ok = 0;
    for (int fi = 0; fi < NFAM; ++fi) {
        const auto& f = kFams[fi];
        const size_t w0b = f.is_q6 ? q6d::weight_bytes(f.N0, f.K) : q5d::weight_bytes(f.N0, f.K);
        const size_t w1b = f.N1 ? (f.is_q6 ? q6d::weight_bytes(f.N1, f.K) : q5d::weight_bytes(f.N1, f.K)) : 0;
        std::vector<uint8_t> hw0(w0b), hw1(w1b);
        fill_random_u32(hw0, uint32_t(100 + fi));
        if (f.is_q6) make_q6k_valid_scales(hw0, f.N0, f.K);
        else make_q5k_valid_scales(hw0, f.N0, f.K);
        if (w1b) {
            fill_random_u32(hw1, uint32_t(200 + fi));
            if (f.is_q6) make_q6k_valid_scales(hw1, f.N1, f.K);
            else make_q5k_valid_scales(hw1, f.N1, f.K);
        }
        uint8_t* dw0 = sycl::malloc_device<uint8_t>(w0b, q);
        uint8_t* dw1 = w1b ? sycl::malloc_device<uint8_t>(w1b, q) : nullptr;
        q.memcpy(dw0, hw0.data(), w0b);
        if (dw1) q.memcpy(dw1, hw1.data(), w1b);

        constexpr int MAX_M = 512;
        const size_t x_elems = size_t(MAX_M) * f.x_pitch;
        const size_t y0_elems = size_t(MAX_M) * f.y0_pitch;
        const size_t y1_elems = size_t(MAX_M) * f.y1_pitch;
        float* dx = sycl::malloc_device<float>(x_elems, q);
        float* da0 = sycl::malloc_device<float>(y0_elems, q);
        float* db0 = sycl::malloc_device<float>(y0_elems, q);
        float* dp0 = sycl::malloc_device<float>(y0_elems, q);
        float* da1 = y1_elems ? sycl::malloc_device<float>(y1_elems, q) : nullptr;
        float* db1 = y1_elems ? sycl::malloc_device<float>(y1_elems, q) : nullptr;
        float* dp1 = y1_elems ? sycl::malloc_device<float>(y1_elems, q) : nullptr;

        std::vector<float> hx(x_elems), ha0(y0_elems), hb0(y0_elems), hp0(y0_elems);
        std::vector<float> ha1(y1_elems), hb1(y1_elems), hp1(y1_elems);
        for (int pat = 0; pat < 2; ++pat) {
            fill_x_pattern(hx, pat, uint32_t(300 + fi * 10 + pat));
            q.memcpy(dx, hx.data(), x_elems * sizeof(float)).wait_and_throw();
            for (int M : PARITY_M) {
                const size_t b0 = size_t(M) * f.y0_pitch * sizeof(float);
                const size_t b1 = size_t(M) * f.y1_pitch * sizeof(float);
                q.memset(da0, 0xA5, b0);
                q.memset(db0, 0x5A, b0);
                q.memset(dp0, 0x3C, b0);
                if (b1) {
                    q.memset(da1, 0xA5, b1);
                    q.memset(db1, 0x5A, b1);
                    q.memset(dp1, 0x3C, b1);
                }
                q.wait_and_throw();
                dispatch_kernel(q, f, dw0, dw1, dx, da0, da1, M, false);
                dispatch_kernel(q, f, dw0, dw1, dx, db0, db1, M, true);
                dispatch_public(q, f, dw0, dw1, dx, dp0, dp1, M);
                q.memcpy(ha0.data(), da0, b0);
                q.memcpy(hb0.data(), db0, b0);
                q.memcpy(hp0.data(), dp0, b0);
                if (b1) {
                    q.memcpy(ha1.data(), da1, b1);
                    q.memcpy(hb1.data(), db1, b1);
                    q.memcpy(hp1.data(), dp1, b1);
                }
                q.wait_and_throw();
                require(std::memcmp(ha0.data(), hb0.data(), b0) == 0, "wg16 vs wg8 y0 memcmp");
                require(std::memcmp(ha0.data(), hp0.data(), b0) == 0, "public vs wg8 y0 memcmp");
                if (b1) {
                    require(std::memcmp(ha1.data(), hb1.data(), b1) == 0, "wg16 vs wg8 y1 memcmp");
                    require(std::memcmp(ha1.data(), hp1.data(), b1) == 0, "public vs wg8 y1 memcmp");
                }
                memcmp_ok += b1 ? 4 : 2;
            }
        }
        sycl::free(dw0, q);
        if (dw1) sycl::free(dw1, q);
        sycl::free(dx, q);
        sycl::free(da0, q);
        sycl::free(db0, q);
        sycl::free(dp0, q);
        if (da1) sycl::free(da1, q);
        if (db1) sycl::free(db1, q);
        if (dp1) sycl::free(dp1, q);
    }
    std::printf("W22I_PARITY_PASS memcmp_ok=%zu\n", memcmp_ok);
}

void run_bench(sycl::queue& q, bool use_wg16) {
    constexpr size_t RING_BYTES = size_t(256) << 20;
    constexpr int BENCH_M[] = {64, 128, 256, 512};
    const char* arm = use_wg16 ? "wg16" : "wg8";
    for (int fi = 0; fi < NFAM; ++fi) {
        const auto& f = kFams[fi];
        const size_t w0b = f.is_q6 ? q6d::weight_bytes(f.N0, f.K) : q5d::weight_bytes(f.N0, f.K);
        const size_t w1b = f.N1 ? (f.is_q6 ? q6d::weight_bytes(f.N1, f.K) : q5d::weight_bytes(f.N1, f.K)) : 0;
        const size_t wb = w0b + w1b;
        const int slots = int(std::max<size_t>(2, (RING_BYTES + wb - 1) / wb));
        std::vector<uint8_t*> dw0(slots), dw1(slots, nullptr);
        std::vector<float*> dx(slots), dy0(slots), dy1(slots, nullptr);
        std::vector<uint8_t> hw0(w0b), hw1(w1b);
        fill_random_u32(hw0, uint32_t(500 + fi));
        if (f.is_q6) make_q6k_valid_scales(hw0, f.N0, f.K);
        else make_q5k_valid_scales(hw0, f.N0, f.K);
        if (w1b) {
            fill_random_u32(hw1, uint32_t(600 + fi));
            if (f.is_q6) make_q6k_valid_scales(hw1, f.N1, f.K);
            else make_q5k_valid_scales(hw1, f.N1, f.K);
        }
        std::vector<float> hx(size_t(512) * f.x_pitch);
        fill_x_pattern(hx, 0, uint32_t(700 + fi));
        for (int s = 0; s < slots; ++s) {
            dw0[s] = sycl::malloc_device<uint8_t>(w0b, q);
            q.memcpy(dw0[s], hw0.data(), w0b);
            if (w1b) {
                dw1[s] = sycl::malloc_device<uint8_t>(w1b, q);
                q.memcpy(dw1[s], hw1.data(), w1b);
            }
            dx[s] = sycl::malloc_device<float>(size_t(512) * f.x_pitch, q);
            dy0[s] = sycl::malloc_device<float>(size_t(512) * f.y0_pitch, q);
            if (f.y1_pitch) dy1[s] = sycl::malloc_device<float>(size_t(512) * f.y1_pitch, q);
            q.memcpy(dx[s], hx.data(), size_t(512) * f.x_pitch * sizeof(float));
        }
        q.wait_and_throw();

        for (int M : BENCH_M) {
            for (int w = 0; w < 2; ++w)
                for (int s = 0; s < slots; ++s) dispatch_kernel(q, f, dw0[s], dw1[s], dx[s], dy0[s], dy1[s], M, use_wg16);
            q.wait_and_throw();
            constexpr int REPS = 4;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < REPS; ++r)
                for (int s = 0; s < slots; ++s) dispatch_kernel(q, f, dw0[s], dw1[s], dx[s], dy0[s], dy1[s], M, use_wg16);
            q.wait_and_throw();
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            std::printf("BENCH arm=%s family=%s M=%d slots=%d ring_mib=%.0f us=%.3f\n",
                        arm, f.name, M, slots, double(wb) * slots / double(1 << 20), ns / double(REPS * slots) / 1e3);
            std::fflush(stdout);
        }

        for (int s = 0; s < slots; ++s) {
            sycl::free(dw0[s], q);
            if (dw1[s]) sycl::free(dw1[s], q);
            sycl::free(dx[s], q);
            sycl::free(dy0[s], q);
            if (dy1[s]) sycl::free(dy1[s], q);
        }
        q.wait_and_throw();
    }
}
#endif
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    try {
        host_checks();
        std::printf("HOST checks=%zu failures=0\n", checks);
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
        (void)mode;
        std::printf("SKIPPED GPU stages (host/xe_lpg build)\n");
        return 0;
#else
        if (mode != "--gpu" && mode != "--bench-wg8" && mode != "--bench-wg16") {
            std::printf("SKIPPED GPU stages (pass --gpu, --bench-wg8, or --bench-wg16)\n");
            return 0;
        }
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        const auto dev = q.get_device();
        std::string pci = dev.has(sycl::aspect::ext_intel_pci_address)
                              ? dev.get_info<sycl::ext::intel::info::device::pci_address>() : "unknown";
        std::printf("DEVICE name=%s pci=%s\n", dev.get_info<sycl::info::device::name>().c_str(), pci.c_str());
        if (mode == "--gpu") run_parity(q);
        else run_bench(q, mode == "--bench-wg16");
        q.wait_and_throw();
        std::printf("W22I_KQUANT_%s_PASS\n", mode.c_str());
        return 0;
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
