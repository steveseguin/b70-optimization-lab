// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Tier B v0 facade (arcane/include/tier_b/arcane_tier_b_v0.h): plain C++ over Level Zero, no SYCL.
//
//   g++ -std=c++20 -O2 -fPIC -shared -fvisibility=hidden arcane_tier_b_v0.cpp -o libarcane_tier_b_v0.so -ldl
//
// The library does not link the Level Zero loader: it opens libze_loader.so.1 when no table is passed. The .ze_info
// check and the calls around Level Zero are in tier_b_zebin_abi.hpp.
#ifndef TIER_B_V0_HOST_ONLY
#define TIER_B_V0_HOST_ONLY
#endif
#include "../../include/kernels/tier_b/tier_b_v0_kernels.hpp"
#include "../../include/tier_b/arcane_tier_b_v0.h"
#include "tier_b_zebin_abi.hpp"

#include <cmath>
#include <iterator>

namespace tb = tier_b_v0;
namespace abi = arcane_tb_internal;

static_assert(ARCANE_TB_BUFFER_ALIGN == tb::kBufferAlign);

// ---- objects ------------------------------------------------------------------------------------

struct __attribute__((visibility("hidden"))) arcane_tb_module {
    abi::ModuleCore core;
};
struct __attribute__((visibility("hidden"))) arcane_tb_plan {
    abi::PlanCore core;
    arcane_tb_plan(abi::ModuleCore& m, size_t index) : core(m, index) {}
};

namespace {

// ---- kernel contracts --------------------------------------------------------------------------

enum Op : uint32_t { kRms, kVec, kFused, kOps };

constexpr const abi::CompilerZebinFingerprint* kSimt[] = {&abi::kIcpx2026Simt};
constexpr const abi::CompilerZebinFingerprint* kEsimd[] = {&abi::kIcpx2026EsimdFunctor};

// The RMS kernels keep one float per lane in SLM. Their group is a single hardware thread, so the barrier in their
// source needs no hardware barrier and the compiler records none.
constexpr uint32_t kRmsSlm = tb::kRmsLanes * sizeof(float);
static_assert(tb::kRmsLanes == tb::kRmsSubGroup);

constexpr abi::KernelContract kContracts[kOps] = {
    {{.name = "arcane_tb_rms_norm_row", .op = kRms, .op_mask = ARCANE_TB_KERNEL_RMS_NORM, .pointers = 3, .scalars = 2,
      .group_size = tb::kRmsLanes, .simd_size = tb::kRmsSubGroup, .min_slm_bytes = kRmsSlm}, kSimt},
    {{.name = "arcane_tb_vec_scale_add", .op = kVec, .op_mask = ARCANE_TB_KERNEL_VEC_SCALE_ADD, .pointers = 3,
      .scalars = 1, .group_size = tb::kVecWg, .simd_size = 1}, kEsimd},
    {{.name = "arcane_tb_fused_residual_rms_norm", .op = kFused, .op_mask = ARCANE_TB_KERNEL_FUSED_RESIDUAL_RMS_NORM,
      .pointers = 5, .scalars = 3, .group_size = tb::kRmsLanes, .simd_size = tb::kRmsSubGroup,
      .min_slm_bytes = kRmsSlm}, kSimt},
};

void check_driver_slm(const abi::LogicalKernelSpec& spec, const ze_kernel_properties_t& props) {
    abi::valid(props.localMemSize >= spec.min_slm_bytes);
}

// fill(plan) sets the scalars, the group count and the extents.
template <class Fill>
abi::Status create_plan(arcane_tb_module* m, Op op, bool scalars_ok, bool shape_ok, arcane_tb_plan** out, Fill&& fill) {
    if (!out) return ARCANE_TB_ERR_INVALID_ARG;
    *out = nullptr;
    if (!m || !scalars_ok) return ARCANE_TB_ERR_INVALID_ARG;
    if (!shape_ok) return ARCANE_TB_ERR_SHAPE;
    if (!(m->core.match.found >> op & 1)) return ARCANE_TB_ERR_KERNEL_MISSING;
    return abi::guarded([&] {
        auto p = std::make_unique<arcane_tb_plan>(m->core, op);
        abi::open_kernel(p->core, check_driver_slm);
        fill(p->core);
        *out = p.release();
    });
}

bool eps_ok(float eps) { return std::isfinite(eps) && eps > 0.0f; }

abi::Status append(arcane_tb_plan* plan, Op op, const abi::Launch& c) noexcept {
    return abi::append(plan ? &plan->core : nullptr, op, c);
}

}  // namespace

// ---- exported functions ---------------------------------------------------------------------------

const char* arcane_tb_status_string(arcane_tb_status_t status) { return abi::status_text(status); }

arcane_tb_status_t arcane_tb_zebin_check(const uint8_t* zebin, size_t zebin_bytes, uint32_t* out_kernels) {
    if (out_kernels) *out_kernels = 0;
    return abi::guarded([&] {
        const abi::ZebinMatch match = abi::check_zebin(zebin, zebin_bytes, kContracts);
        if (out_kernels) *out_kernels = abi::kernel_mask(match.found, kContracts);
    });
}

arcane_tb_status_t arcane_tb_module_create(const arcane_tb_l0_ops_t* ops_or_null, ze_context_handle_t context,
                                           ze_device_handle_t device, const uint8_t* zebin, size_t zebin_bytes,
                                           arcane_tb_module_t** out_module) {
    return abi::create_module(ops_or_null, context, device, zebin, zebin_bytes, kContracts, nullptr, out_module);
}

arcane_tb_status_t arcane_tb_module_kernels(const arcane_tb_module_t* module, uint32_t* out_kernels) {
    if (!module || !out_kernels) return ARCANE_TB_ERR_INVALID_ARG;
    *out_kernels = abi::kernel_mask(module->core.match.found, kContracts);
    return ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_module_destroy(arcane_tb_module_t* module) {
    return module ? abi::destroy_module(module) : ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_plan_create_rms_norm(arcane_tb_module_t* module, uint32_t rows, uint32_t k, float eps,
                                                  arcane_tb_plan_t** out_plan) {
    return create_plan(module, kRms, eps_ok(eps), tb::rms_shape_ok(rows, k), out_plan, [&](abi::PlanCore& p) {
        const size_t row = size_t{k} * sizeof(float), all = row * rows;
        p.groups.groupCountX = rows;
        p.bytes[0] = p.bytes[2] = all;
        p.bytes[1] = row;
        abi::set_scalars(p, eps, k);
    });
}

arcane_tb_status_t arcane_tb_plan_create_vec_scale_add(arcane_tb_module_t* module, uint32_t n, float alpha,
                                                       arcane_tb_plan_t** out_plan) {
    return create_plan(module, kVec, std::isfinite(alpha), tb::vec_shape_ok(n), out_plan, [&](abi::PlanCore& p) {
        p.groups.groupCountX = n / (tb::kVecTile * tb::kVecWg);
        p.bytes[0] = p.bytes[1] = p.bytes[2] = size_t{n} * sizeof(float);
        abi::set_scalars(p, alpha);
    });
}

arcane_tb_status_t arcane_tb_plan_create_fused_residual_rms_norm(arcane_tb_module_t* module, uint32_t rows, uint32_t k,
                                                                 float alpha, float eps, arcane_tb_plan_t** out_plan) {
    const bool scalars_ok = std::isfinite(alpha) && eps_ok(eps);
    return create_plan(module, kFused, scalars_ok, tb::fused_shape_ok(rows, k), out_plan, [&](abi::PlanCore& p) {
        const size_t row = size_t{k} * sizeof(float), all = row * rows;
        p.groups.groupCountX = rows;
        p.bytes[0] = p.bytes[1] = p.bytes[3] = p.bytes[4] = all;
        p.bytes[2] = row;
        abi::set_scalars(p, alpha, eps, k);
    });
}

arcane_tb_status_t arcane_tb_plan_workspace_bytes(const arcane_tb_plan_t* plan, size_t* out_bytes) {
    if (!plan || !out_bytes) return ARCANE_TB_ERR_INVALID_ARG;
    constexpr size_t bytes[kOps] = {tb::rms_norm_row_workspace_bytes(), tb::vec_scale_add_workspace_bytes(),
                                    tb::fused_residual_rms_norm_workspace_bytes()};
    *out_bytes = bytes[plan->core.spec().op];
    return ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_plan_destroy(arcane_tb_plan_t* plan) {
    return plan ? abi::destroy_plan(plan) : ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_append_rms_norm(arcane_tb_plan_t* plan, ze_command_list_handle_t list, const float* x,
                                             const float* gamma, float* out, ze_event_handle_t signal_event,
                                             uint32_t num_wait_events, ze_event_handle_t* wait_events) {
    const abi::Operand operands[] = {{x, false}, {gamma, false}, {out, true}};
    return append(plan, kRms, {operands, list, signal_event, num_wait_events, wait_events});
}

arcane_tb_status_t arcane_tb_append_vec_scale_add(arcane_tb_plan_t* plan, ze_command_list_handle_t list,
                                                  const float* x, const float* y, float* out,
                                                  ze_event_handle_t signal_event, uint32_t num_wait_events,
                                                  ze_event_handle_t* wait_events) {
    const abi::Operand operands[] = {{x, false}, {y, false}, {out, true}};
    return append(plan, kVec, {operands, list, signal_event, num_wait_events, wait_events});
}

arcane_tb_status_t arcane_tb_append_fused_residual_rms_norm(arcane_tb_plan_t* plan, ze_command_list_handle_t list,
                                                            const float* x, const float* residual, const float* gamma,
                                                            float* y_resid, float* out, ze_event_handle_t signal_event,
                                                            uint32_t num_wait_events, ze_event_handle_t* wait_events) {
    const abi::Operand operands[] = {{x, false}, {residual, false}, {gamma, false}, {y_resid, true}, {out, true}};
    return append(plan, kFused, {operands, list, signal_event, num_wait_events, wait_events});
}
