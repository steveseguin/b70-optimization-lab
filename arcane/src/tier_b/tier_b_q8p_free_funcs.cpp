// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Tier B Q8 planar device translation unit: ESIMD free-function kernels.
// Exported kernel names are __sycl_kernel_<function> (extern "C" keeps them unmangled).
//
// The parameter order is the argument contract: arcane_tier_b_q8p.cpp sets arguments by this index and checks the
// .zebin against it. Compile with -fno-sycl-dead-args-optimization so every parameter keeps its index, and with
// -Iarcane/include/loaders -Iarcane/include/runtime for the Tier A header.
//
// Every kernel here is ESIMD, and this file must stay that way: SIMT and ESIMD kernels never share a .zebin. Build
// through sycl-post-link (-save-offload-code) with -fsycl-device-code-split=off so all free-function kernels land in
// one SPIR-V image (without it, sycl-post-link splits by work_group_size<1, WK>), then ocloc on that image.
// On icpx 2026.3.0 + ocloc 26.44.40734.11, the emitted ABI has one implicit arg (private_base_stateless at offset 0,
// 8 B) and explicit args starting at offset 8. The raw device-only SPIR-V still imports __esimd_* and ocloc rejects it.
// Each variant has to show 0 spill, 0 private memory and no per-thread buffer, in .ze_info and in what ocloc prints.
#include "../../include/tier_b/tier_b_q8p_kernels.hpp"

#ifdef TIER_B_Q8P_HOST_ONLY
#error "This is the device translation unit: build it without TIER_B_Q8P_HOST_ONLY and B70_SHARED_HOST_ONLY"
#endif
#ifndef SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS
#error "This compiler does not define SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS"
#endif

namespace tb = tier_b_q8p;

// The variants in the .zebin. A plan for any other gets ARCANE_TB_ERR_KERNEL_MISSING. The default covers the shapes the
// Tier A header names; replace it with what the captured real-weight shapes select once they are recorded.
//   shortlist    wg 16: k 2048, 4096   wg 20: k 5120   wg 24: k 6144   wg 8: heads of 65536 rows and more
//   generalized  wg 11: k 2112, 2816   nt 2: k 2816 with 2816 or 4096 rows   wg 16: k 4096, 8192
//                wg 4: a head of 65536 rows and more at k 2816
//   qkv          wg 16: k 2048, 4096   wg 20: k 5120
#ifdef TIER_B_Q8P_ALL_VARIANTS
#define TIER_B_Q8P_BUILD_SHORTLIST(X) TIER_B_Q8P_SHORTLIST_VARIANTS(X)
#define TIER_B_Q8P_BUILD_GENERALIZED(X) TIER_B_Q8P_GENERALIZED_VARIANTS(X)
#define TIER_B_Q8P_BUILD_QKV(X) TIER_B_Q8P_QKV_VARIANTS(X)
#else
#define TIER_B_Q8P_BUILD_SHORTLIST(X) \
    X(4, 1, 8) X(4, 1, 16) X(4, 1, 20) X(4, 1, 24) X(8, 1, 8) X(8, 1, 16) X(8, 1, 20) X(8, 1, 24)
#define TIER_B_Q8P_BUILD_GENERALIZED(X) \
    X(4, 1, 4) X(4, 1, 11) X(4, 2, 11) X(4, 1, 16) X(8, 1, 4) X(8, 1, 11) X(8, 2, 11) X(8, 1, 16)
#define TIER_B_Q8P_BUILD_QKV(X) X(4, 1, 16) X(4, 1, 20) X(8, 1, 16) X(8, 1, 20)
#endif

#define TIER_B_PROPERTY(...) SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((__VA_ARGS__))
#define TIER_B_Q8P_KERNEL(WK)                                \
    extern "C" TIER_B_PROPERTY(tb::syclexp::nd_range_kernel<2>) \
    TIER_B_PROPERTY(tb::syclexp::work_group_size<1, WK>)     \
    TIER_B_PROPERTY(tb::syclexp::sub_group_size<1>)          \
    TIER_B_PROPERTY(tb::intelexp::grf_size<128>)             \
    SYCL_ESIMD_KERNEL void

// The Tier A functor calls slm_init, which has to end up in the kernel itself, so its call must be inlined. The scale
// plane is found from weight_rows here, never from n.
#define TIER_B_Q8P_GEMM(NAME, RC, NT, WK, GENERALIZED)                                                                \
    TIER_B_Q8P_KERNEL(WK)                                                                                            \
    NAME(const uint8_t* w, const float* x, float* y, const float* bias, uint32_t n, uint32_t k, uint32_t m,          \
         uint32_t weight_rows, uint32_t add_to_y) {                                                                  \
        const b70::q8p_dpas::EsimdQ8PDpasKernel<RC, NT, WK, GENERALIZED> kernel{                                     \
            w,                                                                                                       \
            reinterpret_cast<const uint32_t*>(w + tb::scale_offset(weight_rows, k)),                                 \
            x,                                                                                                       \
            y,                                                                                                       \
            bias,                                                                                                    \
            static_cast<int>(n),                                                                                     \
            static_cast<int>(k),                                                                                     \
            static_cast<int>(m),                                                                                     \
            add_to_y != 0};                                                                                          \
        [[clang::always_inline]] kernel(sycl::ext::oneapi::this_work_item::get_nd_item<2>());                        \
    }
#define TIER_B_Q8P_SHORTLIST_KERNEL(RC, NT, WK) \
    TIER_B_Q8P_GEMM(TIER_B_Q8P_SHORTLIST_NAME(RC, NT, WK), RC, NT, WK, false)
#define TIER_B_Q8P_GENERALIZED_KERNEL(RC, NT, WK) \
    TIER_B_Q8P_GEMM(TIER_B_Q8P_GENERALIZED_NAME(RC, NT, WK), RC, NT, WK, true)

#define TIER_B_Q8P_QKV_KERNEL(RC, NT, WK)                                                                           \
    static_assert(NT == 1);                                                                                          \
    TIER_B_Q8P_KERNEL(WK)                                                                                            \
    TIER_B_Q8P_QKV_NAME(RC, NT, WK)(const float* x, const float* gamma, const uint8_t* w_q, const uint8_t* w_k,      \
                                    const uint8_t* w_v, float* y_q, float* y_k, float* y_v, uint32_t n_q,            \
                                    uint32_t n_k, uint32_t n_v, uint32_t k, uint32_t m, float eps) {                 \
        const tb::QkvArgs args{x, gamma, {w_q, w_k, w_v}, {y_q, y_k, y_v}, {n_q, n_k, n_v}, k, m, eps};              \
        tb::rms_norm_q8_planar_qkv_core<RC, WK>(sycl::ext::oneapi::this_work_item::get_nd_item<2>(), args);          \
    }

TIER_B_Q8P_BUILD_SHORTLIST(TIER_B_Q8P_SHORTLIST_KERNEL)
TIER_B_Q8P_BUILD_GENERALIZED(TIER_B_Q8P_GENERALIZED_KERNEL)
TIER_B_Q8P_BUILD_QKV(TIER_B_Q8P_QKV_KERNEL)
