#ifndef ARCANE_PP_PLANNER_HPP
#define ARCANE_PP_PLANNER_HPP
// Header-only, CPU-only asymmetric pipeline-parallel planner (Phase 1 RFC §4).
// Pure deterministic C++20, standard library only plus the C backend ABI.

#include "arcane_backend_abi.h"

#include <algorithm>
#include <map>
#include <tuple>
#include <utility>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace arcane::hybrid {

inline constexpr uint64_t kPlannerGiB = UINT64_C(1024) * 1024 * 1024;
inline constexpr uint64_t kPlannerMiB = UINT64_C(1024) * 1024;

struct DeviceProfile {
    int id = 0;
    arcane_vendor_t vendor = ARCANE_VENDOR_UNKNOWN;
    std::string pci_bdf;
    uint64_t usable_vram_bytes = 0;
    double mem_bandwidth_gbps = 0.0;
    double peak_fp16_tflops = 0.0;
    int numa_node = -1;
    uint64_t caps_mask = 0;
    bool supports_vision_tower = false;
    bool supports_audio_tower = false;
    double pcie_link_gbps = 25.0;
};

struct LayerProfile {
    uint32_t layer_idx = 0;
    uint64_t weight_bytes = 0;            // full resident weights (all experts for MoE)
    uint64_t kv_bytes_per_token = 0;      // BF16/FP16 KV bytes per token for this layer
    bool is_swa = false;
    uint32_t swa_window_tokens = 0;
    bool is_moe = false;
    uint64_t active_bytes_per_token = 0;  // MoE active expert bytes read per token
    double compute_flops_per_token = 0.0;
};

struct ModelProfile {
    std::string model_name;
    uint32_t hidden_size = 0;
    uint32_t vocab_size = 0;
    uint64_t embedding_bytes = 0;
    uint64_t lm_head_bytes = 0;
    uint64_t kv_overhead_bytes = 0;       // per-stage KV pool metadata overhead
    uint64_t scratch_bytes = 0;           // per-stage activation/workspace reserve
    uint32_t default_ctx_tokens = 4096;
    uint32_t default_slots = 1;
    uint64_t vision_tower_bytes = 0;
    uint64_t audio_tower_bytes = 0;
    std::vector<LayerProfile> layers;
};

struct PlannerConfig {
    double vram_reserve_fraction = 0.08;
    uint64_t min_vram_reserve_bytes = 512ULL * 1024ULL * 1024ULL;
    bool allow_fewer_stages = true;      // try smaller counts if the largest cannot fit
    uint32_t ctx_tokens = 0;              // 0 -> model.default_ctx_tokens
    uint32_t slots = 0;                   // 0 -> model.default_slots
    bool enable_role_split = true;       // otherwise both towers must fit on stage zero
    uint32_t activation_elem_bytes = 2;   // FP16/BF16 wire (2 bytes); FP32 control = 4
    double transport_latency_ms_per_boundary = 0.015;
};

struct RoleAssignment {
    int vision_device_idx = -1;           // index into input devices vector, -1 if unassigned
    int audio_device_idx = -1;
};

struct StagePlan {
    int device_idx = -1;                  // index into input devices vector
    int device_id = -1;
    arcane_vendor_t vendor = ARCANE_VENDOR_UNKNOWN;
    uint32_t layer_begin = 0;             // half-open [layer_begin, layer_end)
    uint32_t layer_end = 0;
    bool has_embedding = false;
    bool has_lm_head = false;
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;                // KV tensor bytes only (excludes kv_overhead_bytes)
    uint64_t scratch_bytes = 0;
    uint64_t transport_bytes = 0;         // double-buffered incoming/outgoing activations
    uint64_t tower_bytes = 0;
    uint64_t total_bytes = 0;             // all resident bytes charged to this stage (incl. towers)
    uint64_t headroom_bytes = 0;          // usable_vram - runtime_reserve - total_bytes
    double estimated_step_ms = 0.0;
    uint64_t boundary_activation_bytes_per_tok = 0; // bytes sent to next stage per token (0 on last)
};

struct PlanResult {
    bool ok = false;
    std::string error;
    std::vector<StagePlan> stages;
    RoleAssignment roles;
    uint64_t total_model_bytes = 0;       // weights + embedding + lm_head + towers (parameters)
    uint64_t total_pool_usable_bytes = 0;
    double estimated_decode_ms_per_tok = 0.0;
    double estimated_transport_ms_per_tok = 0.0;
    double imbalance_ratio = 1.0;         // max/min estimated stage step time
};

namespace detail {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline uint64_t reserve_for(const DeviceProfile& d, const PlannerConfig& cfg) {
    // Exact ceil(bytes * binary fraction), including where long double is
    // only 53 bits. Consume the significand from the least significant end.
    // ceil((integer + x)/2) == ceil((integer + ceil(x))/2).
    if (!cfg.vram_reserve_fraction) return cfg.min_vram_reserve_bytes;
    int exponent = 0;
    const double mantissa = std::frexp(cfg.vram_reserve_fraction, &exponent);
    constexpr int digits = std::numeric_limits<double>::digits;
    static_assert(std::numeric_limits<double>::radix == 2 && digits <= 64);
    auto bits = static_cast<uint64_t>(std::ldexp(mantissa, digits));
    uint64_t amount = 0;
    for (int n = digits - exponent; n > 0; --n, bits >>= 1) {
        const uint64_t add = (bits & 1) ? d.usable_vram_bytes : 0;
        amount = (amount >> 1) + (add >> 1) + ((amount | add) & 1);
    }
    return std::max(cfg.min_vram_reserve_bytes, amount);
}

inline uint64_t budget_for(const DeviceProfile& d, const PlannerConfig& cfg) {
    const uint64_t reserve = reserve_for(d, cfg);
    return d.usable_vram_bytes > reserve ? d.usable_vram_bytes - reserve : 0;
}

inline bool device_has_vision(const DeviceProfile& d) {
    return d.supports_vision_tower || (d.caps_mask & ARCANE_CAP_VISION_TOWER) != 0;
}

inline bool device_has_audio(const DeviceProfile& d) {
    return d.supports_audio_tower || (d.caps_mask & ARCANE_CAP_AUDIO_TOWER) != 0;
}

} // namespace detail

inline PlanResult plan_asymmetric_pp(const ModelProfile& model,
                                     const std::vector<DeviceProfile>& devices,
                                     const PlannerConfig& cfg = {}) {
    PlanResult result;
    const size_t L_sz = model.layers.size();
    const size_t N = devices.size();

    if (N == 0) {
        result.error = "no devices provided";
        return result;
    }
    if (L_sz == 0) {
        result.error = "model has zero layers";
        return result;
    }
    if (L_sz > UINT32_MAX || N > 64 || (N > 10 && std::min(N, L_sz) > 3)) {
        result.error = "profile exceeds exact subset search (10 devices, or 64 for up to 3 layers)";
        return result;
    }
    if (!std::isfinite(cfg.vram_reserve_fraction) || cfg.vram_reserve_fraction < 0 ||
        cfg.vram_reserve_fraction >= 1 || !std::isfinite(cfg.transport_latency_ms_per_boundary) ||
        cfg.transport_latency_ms_per_boundary < 0) {
        result.error = "invalid reserve fraction or boundary latency";
        return result;
    }
    const uint32_t ctx = cfg.ctx_tokens ? cfg.ctx_tokens : model.default_ctx_tokens;
    const uint32_t slots = cfg.slots ? cfg.slots : model.default_slots;
    if (!ctx || !slots || !model.hidden_size ||
        (cfg.activation_elem_bytes != 2 && cfg.activation_elem_bytes != 4)) {
        result.error = "invalid context, slot count, hidden size or wire width";
        return result;
    }
    if (!cfg.allow_fewer_stages && L_sz < N) {
        result.error = "more required stages than layers";
        return result;
    }

    using detail::checked_add_u64;
    using detail::checked_mul_u64;
    std::vector<uint64_t> budgets;
    std::vector<int> visions, audios;
    if (!model.vision_tower_bytes) visions.push_back(-1);
    if (!model.audio_tower_bytes) audios.push_back(-1);
    for (const auto& d : devices) {
        if (!d.usable_vram_bytes || !std::isfinite(d.mem_bandwidth_gbps) ||
            d.mem_bandwidth_gbps <= 0 || !std::isfinite(d.pcie_link_gbps) ||
            d.pcie_link_gbps <= 0 || !std::isfinite(d.peak_fp16_tflops) ||
            d.peak_fp16_tflops < 0) {
            result.error = "invalid VRAM, bandwidth, PCIe link or compute rate";
            return result;
        }
        if (!checked_add_u64(result.total_pool_usable_bytes, d.usable_vram_bytes,
                             result.total_pool_usable_bytes)) {
            result.error = "device capacity overflow";
            return result;
        }
        const int i = static_cast<int>(budgets.size());
        if (model.vision_tower_bytes && detail::device_has_vision(d)) visions.push_back(i);
        if (model.audio_tower_bytes && detail::device_has_audio(d)) audios.push_back(i);
        budgets.push_back(detail::budget_for(d, cfg));
    }

    struct Costs { uint64_t weight = 0, kv = 0, active = 0, live = 0; };
    std::vector<Costs> prefix(1);
    for (const auto& l : model.layers) {
        if ((l.is_swa && !l.swa_window_tokens) || !std::isfinite(l.compute_flops_per_token) ||
            l.compute_flops_per_token < 0 || (l.is_moe && l.active_bytes_per_token > l.weight_bytes)) {
            result.error = "invalid window, compute cost or active expert size";
            return result;
        }
        const uint32_t tokens = l.is_swa ? std::min(ctx, l.swa_window_tokens) : ctx;
        const uint64_t active = l.is_moe && l.active_bytes_per_token ?
                                l.active_bytes_per_token : l.weight_bytes;
        Costs c = prefix.back();
        uint64_t live, kv;
        if (!checked_mul_u64(tokens, l.kv_bytes_per_token, live) ||
            !checked_mul_u64(live, slots, kv) || !checked_add_u64(c.kv, kv, c.kv) ||
            !checked_add_u64(c.live, live, c.live) ||
            !checked_add_u64(c.active, active, c.active) ||
            !checked_add_u64(c.weight, l.weight_bytes, c.weight)) {
            result.error = "layer or KV byte overflow";
            return result;
        }
        prefix.push_back(c);
    }
    auto& total = result.total_model_bytes;
    total = prefix.back().weight;
    for (auto bytes : {model.embedding_bytes, model.lm_head_bytes,
                       model.vision_tower_bytes, model.audio_tower_bytes}) {
        if (!checked_add_u64(total, bytes, total)) {
            result.error = "model byte overflow";
            return result;
        }
    }
    const uint64_t boundary = uint64_t{model.hidden_size} * cfg.activation_elem_bytes;
    const uint64_t buffers = 2 * boundary; // hidden is uint32_t, element width <= 4
    constexpr double limit = std::numeric_limits<double>::max();
    auto divide = [](double numerator, double rate) {
        if (rate < 1 && numerator > limit * rate) return std::numeric_limits<double>::infinity();
        return numerator / rate;
    };

    // Fixed requested context. Keep every nondominated prefix for each used
    // device set, last device and layer boundary. A slower prefix can still
    // win after a later bottleneck hides its cost, or via cheaper transport.
    using Key = std::tuple<uint64_t, int, size_t>;
    struct Path {
        double peak = 0, transport = 0, serial = 0;
        uint64_t room = UINT64_MAX;
        std::vector<StagePlan> stages;
    };
    using Level = std::map<Key, std::vector<Path>>;
    auto dominates = [](const Path& a, const Path& b) {
        return a.peak <= b.peak && a.transport <= b.transport && a.room >= b.room;
    };
    double best_cost = 0;
    uint64_t best_room = 0;
    const int count = static_cast<int>(N);
    for (size_t target = std::min(N, L_sz); target; --target) {
        // Reserve both towers before partitioning, including on idle devices.
        for (int vision : visions) for (int audio : audios) {
            std::vector<uint64_t> towers(N);
            if (vision >= 0) towers[vision] = model.vision_tower_bytes;
            if (audio >= 0 && !checked_add_u64(towers[audio], model.audio_tower_bytes,
                                                towers[audio])) continue;
            if ((vision >= 0 && towers[vision] > budgets[vision]) ||
                (audio >= 0 && towers[audio] > budgets[audio])) continue;

            Level level;
            level[{0, -1, 0}].emplace_back();
            for (size_t depth = 0; depth < target && !level.empty(); ++depth) {
                Level next;
                const bool first = depth == 0, last = depth + 1 == target;
                const size_t end_max = L_sz - (target - depth - 1);
                for (const auto& [key, paths] : level) {
                    const auto [mask, prev, begin] = key;
                    for (int i = 0; i < count; ++i) {
                        const auto bit = UINT64_C(1) << i;
                        if ((mask & bit) || !budgets[i]) continue;
                        if (first && !cfg.enable_role_split &&
                            ((vision >= 0 && i != vision) || (audio >= 0 && i != audio))) continue;
                        const auto& d = devices[i];
                        double link_ms = 0;
                        if (!first) {
                            const double link = std::min(devices[prev].pcie_link_gbps, d.pcie_link_gbps);
                            link_ms = divide(buffers / 1e6, link);
                            if (link_ms > limit - cfg.transport_latency_ms_per_boundary) continue;
                            link_ms += cfg.transport_latency_ms_per_boundary;
                        }
                        StagePlan sp;
                        sp.device_idx = i;
                        sp.device_id = d.id;
                        sp.vendor = d.vendor;
                        sp.layer_begin = static_cast<uint32_t>(begin);
                        sp.has_embedding = first;
                        sp.has_lm_head = last;
                        sp.tower_bytes = towers[i];
                        sp.scratch_bytes = model.scratch_bytes;
                        sp.transport_bytes = (first ? 0 : buffers) + (last ? 0 : buffers);
                        sp.boundary_activation_bytes_per_tok = last ? 0 : boundary;
                        uint64_t fixed = sp.tower_bytes;
                        if (!checked_add_u64(fixed, sp.scratch_bytes, fixed) ||
                            !checked_add_u64(fixed, model.kv_overhead_bytes, fixed) ||
                            !checked_add_u64(fixed, sp.transport_bytes, fixed) ||
                            (first && !checked_add_u64(fixed, model.embedding_bytes, fixed)) ||
                            (last && !checked_add_u64(fixed, model.lm_head_bytes, fixed)) ||
                            fixed > budgets[i]) continue;

                        double gflops = 0;
                        for (size_t end = begin + 1; end <= end_max; ++end) {
                            const auto& l = model.layers[end - 1];
                            // Zero capability mask denotes an analytical profile.
                            if (d.caps_mask && ((l.is_moe && !(d.caps_mask & ARCANE_CAP_MOE_STAGE)) ||
                                (l.is_swa && !(d.caps_mask & ARCANE_CAP_SWA_RING)))) break;
                            const double extra = l.compute_flops_per_token / 1e9;
                            if (extra > limit - gflops) break;
                            gflops += extra;
                            if (last && end != L_sz) continue;
                            const auto& a = prefix[begin];
                            const auto& b = prefix[end];
                            sp.layer_end = static_cast<uint32_t>(end);
                            sp.weight_bytes = b.weight - a.weight;
                            sp.kv_bytes = b.kv - a.kv;
                            if (!checked_add_u64(fixed, sp.weight_bytes, sp.total_bytes) ||
                                !checked_add_u64(sp.total_bytes, sp.kv_bytes, sp.total_bytes) ||
                                sp.total_bytes > budgets[i]) break;
                            sp.headroom_bytes = budgets[i] - sp.total_bytes;
                            uint64_t reads;
                            if (!checked_add_u64(b.active - a.active, b.live - a.live, reads)) break;
                            const double memory = divide(reads / 1e6, d.mem_bandwidth_gbps);
                            const double compute = divide(gflops, d.peak_fp16_tflops > 0 ?
                                                                 d.peak_fp16_tflops : 50.0);
                            sp.estimated_step_ms = std::max(memory, compute) + 0.002 * (end - begin);
                            if (!std::isfinite(sp.estimated_step_ms)) break;
                            auto& dest = next[{mask | bit, i, end}];
                            for (const auto& path : paths) {
                                if (path.transport > limit - link_ms ||
                                    path.serial > limit - sp.estimated_step_ms) continue;
                                Path candidate;
                                candidate.peak = std::max(path.peak, sp.estimated_step_ms);
                                candidate.transport = path.transport + link_ms;
                                candidate.serial = path.serial + sp.estimated_step_ms;
                                candidate.room = std::min(path.room, sp.headroom_bytes);
                                if (candidate.serial > limit - candidate.transport ||
                                    std::any_of(dest.begin(), dest.end(), [&](const Path& x) {
                                        return dominates(x, candidate);
                                    })) continue;
                                std::erase_if(dest, [&](const Path& x) { return dominates(candidate, x); });
                                candidate.stages = path.stages;
                                candidate.stages.push_back(sp);
                                dest.push_back(std::move(candidate));
                            }
                        }
                    }
                }
                level = std::move(next);
            }
            for (const auto& [key, paths] : level) for (const auto& path : paths) {
                const double cost = path.peak + path.transport;
                uint64_t room = path.room;
                for (int i : {vision, audio})
                    if (i >= 0 && !(std::get<0>(key) & (UINT64_C(1) << i)))
                        room = std::min(room, budgets[i] - towers[i]);
                if (result.ok && (cost > best_cost || (cost == best_cost && room <= best_room))) continue;
                double fastest = limit;
                for (const auto& sp : path.stages) fastest = std::min(fastest, sp.estimated_step_ms);
                const double ratio = divide(path.peak, fastest);
                if (!std::isfinite(ratio)) continue;
                result.ok = true;
                result.stages = path.stages;
                result.roles = {vision, audio};
                result.estimated_transport_ms_per_tok = path.transport;
                result.estimated_decode_ms_per_tok = path.serial + path.transport;
                result.imbalance_ratio = ratio;
                best_cost = cost;
                best_room = room;
            }
        }
        if (result.ok) return result;
        if (!cfg.allow_fewer_stages) break;
    }
    result.error = "no supported contiguous partition fits reserves, transport and towers";
    return result;
}

// Representative analytical model profiles for planner testing (not measured run specs).

inline ModelProfile make_mistral5_nano_95b_profile() {
    ModelProfile m;
    m.model_name = "Mistral-5-Nano-95B-Q4-analytical";
    m.hidden_size = 8192;
    m.vocab_size = 131072;
    m.embedding_bytes = 768ULL * kPlannerMiB;
    m.lm_head_bytes = 768ULL * kPlannerMiB;
    m.kv_overhead_bytes = 16ULL * kPlannerMiB;
    m.scratch_bytes = 512ULL * kPlannerMiB;
    m.default_ctx_tokens = 4096;
    m.default_slots = 1;
    m.layers.resize(64);
    for (size_t i = 0; i < m.layers.size(); ++i) {
        LayerProfile& l = m.layers[i];
        l.layer_idx = static_cast<uint32_t>(i);
        l.weight_bytes = 704ULL * kPlannerMiB; // 44 GiB resident weights total
        l.kv_bytes_per_token = 8192;           // 8 KiB BF16 KV per token per layer
        l.is_swa = (i % 4 != 3);               // 48 SWA + 16 global hybrid layers
        l.swa_window_tokens = 2048;
        l.is_moe = false;
        l.compute_flops_per_token = 3.0e9;
    }
    return m;
}

inline ModelProfile make_deepseek_v41_profile() {
    ModelProfile m;
    m.model_name = "DeepSeek-V4.1-MLA-MoE-Q4-analytical";
    m.hidden_size = 7168;
    m.vocab_size = 160000;
    m.embedding_bytes = 716ULL * kPlannerMiB;
    m.lm_head_bytes = 716ULL * kPlannerMiB;
    m.kv_overhead_bytes = 16ULL * kPlannerMiB;
    m.scratch_bytes = 512ULL * kPlannerMiB;
    m.default_ctx_tokens = 8192;
    m.default_slots = 1;
    m.layers.resize(61);
    for (size_t i = 0; i < m.layers.size(); ++i) {
        LayerProfile& l = m.layers[i];
        l.layer_idx = static_cast<uint32_t>(i);
        l.is_moe = i >= 3;
        l.weight_bytes = (l.is_moe ? 1485ULL : 1638ULL) * kPlannerMiB; // ~88.7 GiB total
        l.kv_bytes_per_token = 1152; // MLA BF16 latent KV per token per layer
        l.active_bytes_per_token = l.is_moe ? 180ULL * kPlannerMiB : l.weight_bytes;
        l.compute_flops_per_token = l.is_moe ? 4.5e9 : 5.2e9;
    }
    return m;
}

inline ModelProfile make_gemma4_26b_profile() {
    ModelProfile m;
    m.model_name = "Gemma-4-26B-A4B-MoE-SWA-Q4-analytical";
    m.hidden_size = 2816;
    m.vocab_size = 262144;
    m.embedding_bytes = 256ULL * kPlannerMiB;
    m.lm_head_bytes = 256ULL * kPlannerMiB;
    m.kv_overhead_bytes = 16ULL * kPlannerMiB;
    m.scratch_bytes = 384ULL * kPlannerMiB;
    m.default_ctx_tokens = 32768;
    m.default_slots = 1;
    m.layers.resize(32);
    for (size_t i = 0; i < m.layers.size(); ++i) {
        LayerProfile& l = m.layers[i];
        l.layer_idx = static_cast<uint32_t>(i);
        l.weight_bytes = 448ULL * kPlannerMiB; // 14 GiB Q4 footprint
        l.kv_bytes_per_token = 16384;          // 16 KiB BF16 KV per token per layer
        l.is_swa = (i % 6 != 5);               // 27 SWA (window 1024) + 5 global layers
        l.swa_window_tokens = 1024;
        l.is_moe = true;
        l.active_bytes_per_token = 64ULL * kPlannerMiB;
        l.compute_flops_per_token = 0.9e9;
    }
    return m;
}

inline ModelProfile make_minicpm_o55_profile() {
    ModelProfile m;
    m.model_name = "MiniCPM-o-5.5-Omni-Q4-analytical";
    m.hidden_size = 4096;
    m.vocab_size = 151936;
    m.embedding_bytes = 600ULL * kPlannerMiB;
    m.lm_head_bytes = 600ULL * kPlannerMiB;
    m.kv_overhead_bytes = 16ULL * kPlannerMiB;
    m.scratch_bytes = 384ULL * kPlannerMiB;
    m.default_ctx_tokens = 8192;
    m.default_slots = 1;
    m.vision_tower_bytes = 1200ULL * kPlannerMiB;
    m.audio_tower_bytes = 900ULL * kPlannerMiB;
    m.layers.resize(36);
    for (size_t i = 0; i < m.layers.size(); ++i) {
        LayerProfile& l = m.layers[i];
        l.layer_idx = static_cast<uint32_t>(i);
        l.weight_bytes = 384ULL * kPlannerMiB; // 13.5 GiB thinker weights
        l.kv_bytes_per_token = 8192;
        l.is_swa = (i % 4 != 0);
        l.swa_window_tokens = 4096;
        l.compute_flops_per_token = 0.8e9;
    }
    return m;
}

} // namespace arcane::hybrid

#endif // ARCANE_PP_PLANNER_HPP
