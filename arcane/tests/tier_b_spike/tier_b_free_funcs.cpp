// Tier B device translation unit: free-function kernels over the cores in tier_b_spike_kernels.hpp.
// Exported kernel names are __sycl_kernel_<function> (extern "C" keeps them unmangled).
//
// The parameter order below is the Tier B argument contract: tier_b_l0_runner.cpp sets arguments by
// this index. work_group_size is part of it, so a wrong group size is refused by the driver too.
//
// The ESIMD kernel sits behind TIER_B_ENABLE_ESIMD_FREE_FUNC so that run_tier_b_spike.sh can record
// honestly whether the compiler takes it, without putting the SIMT result at risk. ESIMD needs the
// lowering done by sycl-post-link: the raw -fsycl-device-only SPIR-V still imports __esimd_* and ocloc
// rejects it ("Unsupported required sub group size"). The script therefore builds it post-link.
#include "tier_b_spike_kernels.hpp"

#ifndef SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS
#error "This compiler does not define SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS"
#endif

namespace spike = tier_b_spike;

#define TIER_B_PROPERTY(...) SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((__VA_ARGS__))

extern "C" TIER_B_PROPERTY(spike::syclexp::nd_range_kernel<1>)
TIER_B_PROPERTY(spike::syclexp::work_group_size<spike::kRmsLanes>)
TIER_B_PROPERTY(spike::syclexp::sub_group_size<32>)
TIER_B_PROPERTY(spike::intelexp::grf_size<128>)
void tier_b_rms_norm_row(const float* x, const float* gamma, float* out, float eps, uint32_t k) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    float (&slm)[spike::kRmsLanes] =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[spike::kRmsLanes]>(it.get_group());
    spike::rms_norm_row_core(it, slm, x, gamma, out, eps, k);
}

#ifdef TIER_B_ENABLE_ESIMD_FREE_FUNC
extern "C" TIER_B_PROPERTY(spike::syclexp::nd_range_kernel<1>)
TIER_B_PROPERTY(spike::syclexp::work_group_size<spike::kVecWg>)
TIER_B_PROPERTY(spike::syclexp::sub_group_size<1>)
TIER_B_PROPERTY(spike::intelexp::grf_size<128>)
TIER_B_PROPERTY(spike::intelexp::fp_control<spike::kFpMode>)
SYCL_ESIMD_KERNEL void tier_b_vec_scale_add(const float* x, const float* y, float* out, float alpha) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    spike::vec_scale_add_core(it.get_global_id(0), x, y, out, alpha);
}
#endif
