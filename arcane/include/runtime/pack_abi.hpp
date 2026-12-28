#pragma once
// Internal, lockstep C++ ABI. Only symbol lookup is C. Graph ownership, STL
// objects and exceptions require matching compilers, runtimes and headers.
// The host needs GGUF metadata only. Device TUs retain their own dequantizers.
#if !defined(ARCANE_BUILD_PACK) && !defined(B70_GGUF_METADATA_ONLY) && !defined(B70_SHARED_HOST_ONLY)
#define B70_GGUF_METADATA_ONLY
#include "models/model_factories.hpp"
#undef B70_GGUF_METADATA_ONLY
#else
#include "models/model_factories.hpp"
#endif
#include "dense_prefix_ckpt.hpp"
#include "models/qwen4_wide_cache_api.hpp"
#include "models/dsv41_wide_cache_api.hpp"
#include "models/inkling2_wide_cache_api.hpp"
#include <cstdint>
#include <string_view>
#include <type_traits>

inline constexpr uint32_t ARCANE_PACK_ABI_VERSION = 1;

namespace arcane {
enum class Family : uint32_t { qwen4 = 1, qwen35, lfm3, muse, other_models, mla_moe, inkling2, nemochonk };
using Ink = b70::NativeInklingEngine;
template <class R, class T, class... A> auto thunk_type(R (T::*)(A...)) -> R (*)(T&, A...);
template <class R, class T, class... A> auto thunk_type(R (T::*)(A...) const) -> R (*)(const T&, A...);

struct InkOps {
    Ink* (*create)(const std::string&, const std::vector<int>&, int, int, bool, const std::string&, int,
                   b70::QualityMode, const std::string&, const std::string&, const std::string&, bool);
    void (*destroy)(Ink*) noexcept;
#define ARCANE_INK_OP(name) decltype(thunk_type(&Ink::name)) name
    ARCANE_INK_OP(host_cache_active);
    ARCANE_INK_OP(finish_request);
    ARCANE_INK_OP(is_picture);
    ARCANE_INK_OP(add_picture);
    ARCANE_INK_OP(image_test);
    ARCANE_INK_OP(prefill);
    ARCANE_INK_OP(feed);
    ARCANE_INK_OP(wide_request_error);
    ARCANE_INK_OP(decode_wide);
    ARCANE_INK_OP(decode_wide_masked);
#undef ARCANE_INK_OP
    bool complete() const noexcept {
        return create && destroy && host_cache_active && finish_request && is_picture && add_picture &&
               image_test && prefill && feed && wide_request_error && decode_wide && decode_wide_masked;
    }
};

struct PackV1 {
    uint32_t abi = 0, bytes = 0;
    Family family{};
    const char* abi_id = nullptr;
#define ARCANE_OP(name) decltype(&b70::name) name = nullptr
    ARCANE_OP(engine_card_bdfs);
    ARCANE_OP(engine_set_shared_multi_gpu);
    ARCANE_OP(engine_apply_xebit4_int8_prefill);
    ARCANE_OP(set_verify_chunk_width);
    ARCANE_OP(verify_chunk_width);
    ARCANE_OP(set_esimd_hc_up_enabled);
    ARCANE_OP(esimd_hc_up_enabled);
    ARCANE_OP(set_vit_fast_fp16);
    ARCANE_OP(vit_fast_fp16_enabled);
    ARCANE_OP(make_qwen4_graph_safetensors);
    ARCANE_OP(make_qwen4_graph_gguf);
    ARCANE_OP(validate_qwen4_mtp_layer);
    ARCANE_OP(qwen4_supports_wide_prefix_cache);
    ARCANE_OP(qwen4_restore_wide_slot_prefix);
    ARCANE_OP(make_qwen35_graph);
    ARCANE_OP(make_lfm3_graph);
    ARCANE_OP(check_muse_dflash_file);
    ARCANE_OP(make_muse_glimmer_graph);
    ARCANE_OP(make_dense_graph);
    ARCANE_OP(make_dense_graph_with_ckpt_digest);
    ARCANE_OP(make_gemma4_graph);
    decltype(&b70::pckpt::make_dense_graph_ops) make_dense_graph_ops = nullptr;
    ARCANE_OP(make_mla_moe_graph);
    ARCANE_OP(make_deepseek41_graph);
    ARCANE_OP(dsv41_supports_wide_prefix_cache);
    ARCANE_OP(dsv41_restore_wide_slot_prefix);
    ARCANE_OP(inkling2_supports_wide_prefix_cache);
    ARCANE_OP(inkling2_restore_wide_slot_prefix);
    ARCANE_OP(make_nemochonk_graph);
#undef ARCANE_OP
    const InkOps* ink = nullptr;
};
static_assert(std::is_standard_layout_v<InkOps> && std::is_trivially_copyable_v<InkOps>);
static_assert(std::is_standard_layout_v<PackV1> && std::is_trivially_copyable_v<PackV1>);

inline bool accepts(const PackV1* p, Family wanted, std::string_view id) noexcept {
    if (!p || p->abi != ARCANE_PACK_ABI_VERSION || p->bytes != sizeof(PackV1) || p->family != wanted ||
        !p->abi_id || id.empty() || id != p->abi_id || !p->engine_card_bdfs || !p->verify_chunk_width ||
        !p->set_verify_chunk_width || !p->esimd_hc_up_enabled || !p->set_esimd_hc_up_enabled ||
        !p->set_vit_fast_fp16 || !p->vit_fast_fp16_enabled || !p->engine_apply_xebit4_int8_prefill)
        return false;
    if (wanted != Family::qwen4 && wanted != Family::inkling2 && !p->engine_set_shared_multi_gpu)
        return false;
    switch (wanted) {
        case Family::qwen4:
            return p->make_qwen4_graph_safetensors && p->make_qwen4_graph_gguf && p->validate_qwen4_mtp_layer &&
                   p->qwen4_supports_wide_prefix_cache && p->qwen4_restore_wide_slot_prefix;
        case Family::qwen35:
            return p->make_qwen35_graph;
        case Family::lfm3:
            return p->make_lfm3_graph;
        case Family::muse:
            return p->check_muse_dflash_file && p->make_muse_glimmer_graph;
        case Family::other_models:
            return p->make_dense_graph && p->make_dense_graph_with_ckpt_digest && p->make_gemma4_graph &&
                   p->make_dense_graph_ops;
        case Family::mla_moe:
            return p->make_mla_moe_graph && p->make_deepseek41_graph && p->dsv41_supports_wide_prefix_cache &&
                   p->dsv41_restore_wide_slot_prefix;
        case Family::inkling2:
            return p->ink && p->ink->complete() && p->inkling2_supports_wide_prefix_cache &&
                   p->inkling2_restore_wide_slot_prefix;
        case Family::nemochonk:
            return p->make_nemochonk_graph;
    }
    return false;
}
} // namespace arcane

#if defined(_WIN32) && defined(ARCANE_BUILD_PACK)
#define ARCANE_EXPORT __declspec(dllexport)
#elif defined(_WIN32)
#define ARCANE_EXPORT
#else
#define ARCANE_EXPORT __attribute__((visibility("default")))
#endif
extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept;
using ArcaneGetPack = decltype(&arcane_get_pack_v1);
