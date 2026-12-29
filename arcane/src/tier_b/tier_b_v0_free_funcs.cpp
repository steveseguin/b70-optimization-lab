// Tier B v0 device translation unit: free-function kernels over the cores in tier_b_v0_kernels.hpp.
// Exported kernel names are __sycl_kernel_<function> (extern "C" keeps them unmangled).
//
// The parameter order is the argument contract: arcane_tier_b_v0.cpp sets arguments by this index and checks the
// .zebin against it. Compile with -fno-sycl-dead-args-optimization so every parameter keeps its index.
//
// SIMT and ESIMD kernels never share a device image, so a build makes two .zebin files:
//   SIMT   -DTIER_B_V0_SIMT_ONLY -fsycl-device-only -fsycl-device-obj=spirv, then ocloc
//   ESIMD  a build through sycl-post-link (-save-offload-code), then ocloc on the image that holds the ESIMD
//          kernel. The raw device-only SPIR-V still imports __esimd_* and ocloc rejects it.
// arcane/tests/tier_b/run_tier_b_g4.sh does both.
#include "../../include/kernels/tier_b/tier_b_v0_kernels.hpp"

#ifndef SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS
#error "This compiler does not define SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS"
#endif

namespace tb = tier_b_v0;

#define TIER_B_PROPERTY(...) SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((__VA_ARGS__))

extern "C" TIER_B_PROPERTY(tb::syclexp::nd_range_kernel<1>)
TIER_B_PROPERTY(tb::syclexp::work_group_size<tb::kRmsLanes>)
TIER_B_PROPERTY(tb::syclexp::sub_group_size<tb::kRmsSubGroup>)
TIER_B_PROPERTY(tb::intelexp::grf_size<128>)
void arcane_tb_rms_norm_row(const float* x, const float* gamma, float* out, float eps, uint32_t k) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    tb::RmsSlm& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<tb::RmsSlm>(it.get_group());
    tb::rms_norm_row_core(it, slm, x, gamma, out, eps, k);
}

extern "C" TIER_B_PROPERTY(tb::syclexp::nd_range_kernel<1>)
TIER_B_PROPERTY(tb::syclexp::work_group_size<tb::kRmsLanes>)
TIER_B_PROPERTY(tb::syclexp::sub_group_size<tb::kRmsSubGroup>)
TIER_B_PROPERTY(tb::intelexp::grf_size<128>)
void arcane_tb_fused_residual_rms_norm(const float* x, const float* residual, const float* gamma, float* y_resid,
                                       float* out, float alpha, float eps, uint32_t k) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    tb::RmsSlm& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<tb::RmsSlm>(it.get_group());
    tb::fused_residual_rms_norm_core(it, slm, x, residual, gamma, y_resid, out, alpha, eps, k);
}

#ifndef TIER_B_V0_SIMT_ONLY
extern "C" TIER_B_PROPERTY(tb::syclexp::nd_range_kernel<1>)
TIER_B_PROPERTY(tb::syclexp::work_group_size<tb::kVecWg>)
TIER_B_PROPERTY(tb::syclexp::sub_group_size<1>)
TIER_B_PROPERTY(tb::intelexp::grf_size<128>)
TIER_B_PROPERTY(tb::intelexp::fp_control<tb::kFpMode>)
SYCL_ESIMD_KERNEL void arcane_tb_vec_scale_add(const float* x, const float* y, float* out, float alpha) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    tb::vec_scale_add_core(it.get_global_id(0), x, y, out, alpha);
}
#endif
