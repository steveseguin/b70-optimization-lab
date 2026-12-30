// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Tier B Q8 planar facade (arcane/include/tier_b/arcane_tier_b_q8p.h): plain C++ over Level Zero, no SYCL.
//
//   g++ -std=c++20 -O2 -fPIC -shared -fvisibility=hidden arcane_tier_b_q8p.cpp -o libarcane_tier_b_q8p.so -ldl
//
// It does not link the Level Zero loader: it opens libze_loader.so.1 when no table is passed. It can be linked together
// with arcane_tier_b_v0.cpp and does not need it. The .ze_info check and the calls around Level Zero are in
// tier_b_zebin_abi.hpp.
#ifndef TIER_B_Q8P_HOST_ONLY
#define TIER_B_Q8P_HOST_ONLY
#endif
#include "../../include/tier_b/tier_b_q8p_kernels.hpp"
#include "../../include/tier_b/arcane_tier_b_q8p.h"
#include "tier_b_zebin_abi.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>

namespace tb = tier_b_q8p;
namespace abi = arcane_tb_internal;

static_assert(ARCANE_TB_BUFFER_ALIGN == tb::kBufferAlign);
static_assert(ARCANE_TB_Q8P_SHORTLIST == static_cast<uint32_t>(tb::Contract::kShortlist) &&
              ARCANE_TB_Q8P_GENERALIZED == static_cast<uint32_t>(tb::Contract::kGeneralized));
static_assert(((ARCANE_TB_KERNEL_Q8_PLANAR_GEMM | ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV) &
               (ARCANE_TB_KERNEL_RMS_NORM | ARCANE_TB_KERNEL_VEC_SCALE_ADD | ARCANE_TB_KERNEL_FUSED_RESIDUAL_RMS_NORM)) == 0);

// ---- objects ------------------------------------------------------------------------------------
// The handle types already keep v0 objects out at compile time. The tag, which comes first, still refuses one that got
// here through a cast or an untyped binding: a v0 module starts with a small size and a v0 plan with a pointer.

struct __attribute__((visibility("hidden"))) arcane_tb_q8p_module {
    static constexpr uint64_t kTag = 0xa7cab8f3514d4f44u;
    const uint64_t tag = kTag;
    abi::ModuleCore core;
};
struct __attribute__((visibility("hidden"))) arcane_tb_q8p_plan {
    static constexpr uint64_t kTag = 0xa7cab8f351504c4eu;
    const uint64_t tag = kTag;
    abi::PlanCore core;
    arcane_tb_q8p_plan(abi::ModuleCore& m, size_t index) : core(m, index) {}
};

namespace {

using Module = arcane_tb_q8p_module;
using Plan = arcane_tb_q8p_plan;

static_assert(std::is_standard_layout_v<Module> && offsetof(Module, tag) == 0);
static_assert(std::is_standard_layout_v<Plan> && offsetof(Plan, tag) == 0);

// The handle, or null when it is null or not one of this library.
template <class T>
T* checked(T* handle) {
    if (!handle) return nullptr;
    uint64_t have;
    std::memcpy(&have, static_cast<const void*>(handle), sizeof have);
    return have == T::kTag ? handle : nullptr;
}

// ---- kernel contracts --------------------------------------------------------------------------

enum Op : uint32_t { kGemm, kQkv };

// The names come from the same lists as the functions in tier_b_q8p_free_funcs.cpp.
struct Variant {
    std::string_view name;
    Op op;
    tb::Contract contract;
    uint32_t row_tile;
    tb::Config config;
};
#define TIER_B_Q8P_STRING2(name) #name
#define TIER_B_Q8P_STRING(name) TIER_B_Q8P_STRING2(name)
#define TIER_B_Q8P_SHORTLIST_ROW(RC, NT, WK) \
    {TIER_B_Q8P_STRING(TIER_B_Q8P_SHORTLIST_NAME(RC, NT, WK)), kGemm, tb::Contract::kShortlist, RC, {NT, WK}},
#define TIER_B_Q8P_GENERALIZED_ROW(RC, NT, WK) \
    {TIER_B_Q8P_STRING(TIER_B_Q8P_GENERALIZED_NAME(RC, NT, WK)), kGemm, tb::Contract::kGeneralized, RC, {NT, WK}},
#define TIER_B_Q8P_QKV_ROW(RC, NT, WK) \
    {TIER_B_Q8P_STRING(TIER_B_Q8P_QKV_NAME(RC, NT, WK)), kQkv, tb::Contract::kShortlist, RC, {NT, WK}},
constexpr Variant kVariants[] = {TIER_B_Q8P_SHORTLIST_VARIANTS(TIER_B_Q8P_SHORTLIST_ROW)
                                     TIER_B_Q8P_GENERALIZED_VARIANTS(TIER_B_Q8P_GENERALIZED_ROW)
                                         TIER_B_Q8P_QKV_VARIANTS(TIER_B_Q8P_QKV_ROW)};
static_assert(std::size(kVariants) == 14 + 20 + 14 && std::size(kVariants) <= 64);  // ZebinMatch::found

constexpr const abi::CompilerZebinFingerprint* kEsimd[] = {&abi::kIcpx2026EsimdFreeFn};

constexpr abi::LogicalKernelSpec logical_spec(const Variant& v) {
    abi::LogicalKernelSpec s;
    s.name = v.name;
    s.op = v.op;
    s.group_size = v.config.wg_k;
    s.simd_size = 1;
    s.needs_barrier = v.op == kQkv || v.config.wg_k > 1;
    if (v.op == kQkv) {
        s.op_mask = ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV;
        s.pointers = 8;  // x, gamma, w_*, y_*
        s.scalars = 6;   // n_q, n_k, n_v, k, m, eps
        s.min_slm_bytes = 68u * v.row_tile * v.config.wg_k;
    } else {
        s.op_mask = ARCANE_TB_KERNEL_Q8_PLANAR_GEMM;
        s.pointers = 4;  // w, x, y, bias
        s.scalars = 5;   // n, k, m, weight_rows, add_to_y
        s.min_slm_bytes = v.config.wg_k > 1 ? 64u * v.row_tile * v.config.n_tiles * v.config.wg_k : 0;
    }
    return s;
}
// kContracts[i] is the contract of kVariants[i].
constexpr auto kContracts = [] {
    std::array<abi::KernelContract, std::size(kVariants)> all{};
    for (size_t i = 0; i < all.size(); ++i) all[i] = {logical_spec(kVariants[i]), kEsimd};
    return all;
}();

// ---- setup --------------------------------------------------------------------------------------

void check_driver_slm(const abi::LogicalKernelSpec& spec, const ze_kernel_properties_t& props) {
    abi::valid(props.localMemSize >= spec.min_slm_bytes);
}

// A copy of the part of the descriptor this version knows.
template <class Desc>
Desc known_part(const Desc* given) {
    abi::require(given != nullptr, ARCANE_TB_ERR_INVALID_ARG);
    size_t struct_size;
    std::memcpy(&struct_size, given, sizeof struct_size);
    abi::require(struct_size >= sizeof(Desc), ARCANE_TB_ERR_ABI_MISMATCH);
    Desc desc;
    std::memcpy(&desc, given, sizeof desc);
    return desc;
}

// The plan with its kernel object. The caller sets scalars, group count and extents.
std::unique_ptr<Plan> open_plan(Module& m, Op op, tb::Contract contract, uint32_t rows_per_tile, tb::Config config) {
    for (size_t i = 0; i < std::size(kVariants); ++i) {
        const Variant& v = kVariants[i];
        if (v.op != op || v.contract != contract || v.row_tile != rows_per_tile || !(v.config == config)) continue;
        abi::require(m.core.match.found >> i & 1, ARCANE_TB_ERR_KERNEL_MISSING);
        auto p = std::make_unique<Plan>(m.core, i);
        abi::open_kernel(p->core, check_driver_slm);
        return p;
    }
    abi::fail(ARCANE_TB_ERR_SHAPE);  // not reached: every configuration the shape rules allow is in the table
}

// make(module) returns the finished plan.
template <class Make>
abi::Status create_plan(Module* handle, Plan** out, Make&& make) {
    if (!out) return ARCANE_TB_ERR_INVALID_ARG;
    *out = nullptr;
    Module* const m = checked(handle);
    if (!m) return ARCANE_TB_ERR_INVALID_ARG;
    return abi::guarded([&] { *out = make(*m).release(); });
}

abi::Status append(Plan* handle, Op op, const abi::Launch& c) noexcept {
    Plan* const p = checked(handle);
    return abi::append(p ? &p->core : nullptr, op, c);
}

}  // namespace

// ---- exported functions ---------------------------------------------------------------------------

const char* arcane_tb_q8p_status_string(arcane_tb_status_t status) { return abi::status_text(status); }

arcane_tb_status_t arcane_tb_q8p_zebin_check(const uint8_t* zebin, size_t zebin_bytes, uint32_t* out_kernels) {
    if (out_kernels) *out_kernels = 0;
    return abi::guarded([&] {
        const abi::ZebinMatch match = abi::check_zebin(zebin, zebin_bytes, kContracts);
        if (out_kernels) *out_kernels = abi::kernel_mask(match.found, kContracts);
    });
}

arcane_tb_status_t arcane_tb_q8p_module_create(const arcane_tb_l0_ops_t* ops_or_null, ze_context_handle_t context,
                                               ze_device_handle_t device, const uint8_t* zebin, size_t zebin_bytes,
                                               arcane_tb_q8p_module_t** out_module) {
    return abi::create_module(ops_or_null, context, device, zebin, zebin_bytes, kContracts, check_driver_slm,
                              out_module);
}

arcane_tb_status_t arcane_tb_q8p_module_kernels(const arcane_tb_q8p_module_t* module, uint32_t* out_kernels) {
    const Module* const m = checked(module);
    if (!m || !out_kernels) return ARCANE_TB_ERR_INVALID_ARG;
    *out_kernels = abi::kernel_mask(m->core.match.found, kContracts);
    return ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_q8p_module_destroy(arcane_tb_q8p_module_t* module) {
    if (!module) return ARCANE_TB_OK;
    Module* const m = checked(module);
    return m ? abi::destroy_module(m) : ARCANE_TB_ERR_INVALID_ARG;
}

arcane_tb_status_t arcane_tb_plan_create_q8_planar_gemm(arcane_tb_q8p_module_t* module,
                                                        const arcane_tb_q8_planar_gemm_desc_t* desc,
                                                        arcane_tb_q8p_plan_t** out_plan) {
    return create_plan(module, out_plan, [&](Module& m) {
        const auto d = known_part(desc);
        abi::require(d.contract == ARCANE_TB_Q8P_SHORTLIST || d.contract == ARCANE_TB_Q8P_GENERALIZED,
                     ARCANE_TB_ERR_INVALID_ARG);
        abi::require(!(d.flags & ~(ARCANE_TB_Q8P_BIAS | ARCANE_TB_Q8P_ADD_TO_Y)), ARCANE_TB_ERR_INVALID_ARG);
        const auto contract = static_cast<tb::Contract>(d.contract);
        abi::require(tb::gemm_shape_ok({contract, d.n, d.k, d.m, d.weight_rows, d.geometry_rows}), ARCANE_TB_ERR_SHAPE);

        const tb::Config config = tb::select(contract, d.geometry_rows, d.k);
        auto p = open_plan(m, kGemm, contract, tb::row_tile(d.m), config);
        p->core.groups.groupCountY = tb::tile_groups(d.n, config.n_tiles);
        p->core.bytes[0] = tb::weight_bytes(d.weight_rows, d.k);
        p->core.bytes[1] = size_t{d.m} * d.k * sizeof(float);
        p->core.bytes[2] = size_t{d.m} * d.n * sizeof(float);
        p->core.bytes[3] = d.flags & ARCANE_TB_Q8P_BIAS ? size_t{d.n} * sizeof(float) : 0;
        abi::set_scalars(p->core, d.n, d.k, d.m, d.weight_rows, uint32_t{(d.flags & ARCANE_TB_Q8P_ADD_TO_Y) != 0});
        return p;
    });
}

arcane_tb_status_t arcane_tb_plan_create_rms_norm_q8_planar_qkv(arcane_tb_q8p_module_t* module,
                                                                const arcane_tb_rms_norm_q8_planar_qkv_desc_t* desc,
                                                                arcane_tb_q8p_plan_t** out_plan) {
    return create_plan(module, out_plan, [&](Module& m) {
        const auto d = known_part(desc);
        abi::require(d.flags == 0 && std::isnormal(d.eps) && d.eps > 0.0f, ARCANE_TB_ERR_INVALID_ARG);
        abi::require(tb::qkv_shape_ok(d.n_q, d.n_k, d.n_v, d.k, d.m), ARCANE_TB_ERR_SHAPE);

        auto p = open_plan(m, kQkv, tb::Contract::kShortlist, tb::row_tile(d.m), tb::shortlist_config(d.n_q, d.k));
        p->core.bytes[0] = size_t{d.m} * d.k * sizeof(float);
        p->core.bytes[1] = size_t{d.k} * sizeof(float);
        const uint32_t n[] = {d.n_q, d.n_k, d.n_v};
        uint32_t groups = 0;
        for (int i = 0; i < 3; ++i) {
            groups += tb::tile_groups(n[i], 1);
            p->core.bytes[2 + i] = tb::weight_bytes(n[i], d.k);
            p->core.bytes[5 + i] = size_t{d.m} * n[i] * sizeof(float);
        }
        p->core.groups.groupCountY = groups;
        abi::set_scalars(p->core, d.n_q, d.n_k, d.n_v, d.k, d.m, d.eps);
        return p;
    });
}

arcane_tb_status_t arcane_tb_q8p_plan_workspace_bytes(const arcane_tb_q8p_plan_t* plan, size_t* out_bytes) {
    const Plan* const p = checked(plan);
    if (!p || !out_bytes) return ARCANE_TB_ERR_INVALID_ARG;
    *out_bytes = p->core.spec().op == kGemm ? tb::q8_planar_gemm_workspace_bytes()
                                            : tb::rms_norm_q8_planar_qkv_workspace_bytes();
    return ARCANE_TB_OK;
}

arcane_tb_status_t arcane_tb_q8p_plan_destroy(arcane_tb_q8p_plan_t* plan) {
    if (!plan) return ARCANE_TB_OK;
    Plan* const p = checked(plan);
    return p ? abi::destroy_plan(p) : ARCANE_TB_ERR_INVALID_ARG;
}

arcane_tb_status_t arcane_tb_append_q8_planar_gemm(arcane_tb_q8p_plan_t* plan, ze_command_list_handle_t list,
                                                   const uint8_t* w, const float* x, float* y, const float* bias,
                                                   ze_event_handle_t signal_event, uint32_t num_wait_events,
                                                   ze_event_handle_t* wait_events) {
    const abi::Operand operands[] = {{w, false}, {x, false}, {y, true}, {bias, false}};
    return append(plan, kGemm, {operands, list, signal_event, num_wait_events, wait_events});
}

arcane_tb_status_t arcane_tb_append_rms_norm_q8_planar_qkv(arcane_tb_q8p_plan_t* plan, ze_command_list_handle_t list,
                                                           const float* x, const float* gamma, const uint8_t* w_q,
                                                           const uint8_t* w_k, const uint8_t* w_v, float* y_q,
                                                           float* y_k, float* y_v, ze_event_handle_t signal_event,
                                                           uint32_t num_wait_events, ze_event_handle_t* wait_events) {
    const abi::Operand operands[] = {{x, false},   {gamma, false}, {w_q, false}, {w_k, false},
                                     {w_v, false}, {y_q, true},    {y_k, true},  {y_v, true}};
    return append(plan, kQkv, {operands, list, signal_event, num_wait_events, wait_events});
}
