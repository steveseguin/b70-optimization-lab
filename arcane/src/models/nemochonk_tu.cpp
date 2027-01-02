#include "model_factories.hpp"
#include "nemochonk_graph.hpp"

#include <stdlib.h>   // unsetenv (POSIX) / _putenv_s (Windows CRT)

#include <charconv>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <system_error>

namespace b70 {

namespace {
// Reads a private b70_engine handoff and clears it, so that no failure on the way leaves it behind.
std::string take_env(const char* key) {
    const char* v = std::getenv(key);
    std::string text(v ? v : "");
#ifdef _WIN32
    (void)::_putenv_s(key, "");
#else
    (void)::unsetenv(key);
#endif
    return text;
}
} // namespace

std::unique_ptr<ModelGraphBase> make_nemochonk_graph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit,
                                                 bool use_q8_kv, int num_slots) {
    // Wave-NC4: --draft <mtp-NemoChonk-*.gguf> and --spec. B70_NEMOCHONK_MTP=0 (read by the graph) runs without them.
    // Wave-NC6: B70_NEMOCHONK_MTP_SPEC sets the drafts per step beyond what --spec takes. All three are taken before any is checked, so
    // none reaches a later graph, and a bad number is an error even without a drafter.
    const std::string draft = take_env("B70_NEMOCHONK_MTP_DRAFT"), depth = take_env("B70_NEMOCHONK_MTP_K"),
                      spec = take_env("B70_NEMOCHONK_MTP_SPEC");
    int spec_k = NemoChonkGraph::kDefaultSpec;
    if (!depth.empty()) {
        const auto [end, ec] = std::from_chars(depth.data(), depth.data() + depth.size(), spec_k);
        if (ec != std::errc{} || end != depth.data() + depth.size() || spec_k < 1 || spec_k > NemoChonkGraph::kDefaultSpec)
            throw std::invalid_argument("B70_NEMOCHONK_MTP_K must be 1..3 (got '" + depth + "')");
    }
    if (!spec.empty()) {
        const auto [end, ec] = std::from_chars(spec.data(), spec.data() + spec.size(), spec_k);
        if (ec != std::errc{} || end != spec.data() + spec.size() || spec_k < 1 || spec_k > NemoChonkGraph::kMaxSpec)
            throw std::invalid_argument("B70_NEMOCHONK_MTP_SPEC must be 1..5 (got '" + spec + "')");
    }
    if ((cards.size() != 1 && cards.size() != 2 && cards.size() != 4) || num_slots != 1)
        throw std::invalid_argument("nemochonk requires one, two or four GPUs and one sequence slot (got " + std::to_string(cards.size()) +
                                    " GPUs, " + std::to_string(num_slots) + " slots)");
    if (use_q8_kv) throw std::invalid_argument("nemochonk supports FP16 KV only (--kv f16)");
    return std::make_unique<NemoChonkGraph>(gguf, cards, ctx_limit, draft, spec_k);
}

} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "pack_adapter.hpp"

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::nemochonk,
    .make_nemochonk_graph = b70::make_nemochonk_graph,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
