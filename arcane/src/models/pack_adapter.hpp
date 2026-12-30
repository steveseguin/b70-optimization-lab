#pragma once
// Host callbacks compiled into each model TU, after its graph and XeBit4 declarations.
// In particular the setters must see the same inline storage as this pack's launchers.
#include "runtime/pack_abi.hpp"
#include "runtime/xebit4_int8_mode.hpp"
#include "runtime/xebit4_tp_mode.hpp"

namespace {

constexpr arcane::PackV1 with_common_hooks(arcane::PackV1 p) noexcept {
    p.abi = ARCANE_PACK_ABI_VERSION;
    p.bytes = sizeof(p);
    p.abi_id = ARCANE_PACK_ABI_ID;
    p.engine_card_bdfs = [](const std::vector<int>& cards) noexcept -> std::vector<std::string> {
        try {
            if (cards.empty()) return b70::enumerate_intel_gpu_pci_bdfs();
            const auto gpus = b70::enumerate_intel_gpus();
            std::vector<std::string> bdfs;
            for (int c : cards)
                bdfs.push_back(c >= 0 && size_t(c) < gpus.size() ? b70::l0_device_pci_bdf(gpus[c]) : std::string{});
            return bdfs;
        } catch (...) { return {}; }
    };
    p.engine_set_shared_multi_gpu = [](const std::vector<int>& cards) {
        bool all_neo_2644 = false;
        if (cards.size() > 1) {
            try {
                const auto gpus = b70::enumerate_intel_gpus();
                all_neo_2644 = std::all_of(cards.begin(), cards.end(), [&](int c) {
                    return c >= 0 && size_t(c) < gpus.size() && b70::l0_driver_at_least_neo_26_44(gpus[c]);
                });
            } catch (...) { all_neo_2644 = false; }
        }
        b70::xebit4_set_multi_gpu(cards.size() > 1, all_neo_2644);
    };
    p.engine_apply_xebit4_int8_prefill = [](b70::QualityMode m) {
        b70::set_xebit4_int8_prefill_enabled(b70::xebit4_int8_prefill_for_mode(m));
    };
    p.set_verify_chunk_width = b70::set_verify_chunk_width;
    p.verify_chunk_width = b70::verify_chunk_width;
    p.set_esimd_hc_up_enabled = b70::set_esimd_hc_up_enabled;
    p.esimd_hc_up_enabled = b70::esimd_hc_up_enabled;
    p.set_vit_fast_fp16 = b70::set_vit_fast_fp16;
    p.vit_fast_fp16_enabled = b70::vit_fast_fp16_enabled;
    return p;
}

} // namespace
