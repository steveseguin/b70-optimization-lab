#pragma once
// Host-only Muse Glimmer 1.5 KV layout & Wave-2AO global FP4 KV policy (#714).
// Shared by muse_glimmer_fp4_kv.hpp / muse_glimmer_graph.hpp, tools/b70_engine.cpp,
// and pure-CPU unit tests without pulling SYCL or model headers into host TUs.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

namespace b70::muse::fp4kv {

enum class Fp4ScaleFmt : uint8_t { F16, E8M0 };
enum class KvFmt : uint8_t { F16, Q8, Fp4 };
// The format of the scales of the global layers, or nothing when they are not FP4.
using GlobalFp4 = std::optional<Fp4ScaleFmt>;

inline constexpr const char* fp4_fmt_name(Fp4ScaleFmt f) noexcept { return f == Fp4ScaleFmt::F16 ? "f16" : "e8m0"; }
inline constexpr const char* kv_fmt_name(KvFmt f) noexcept { return f == KvFmt::F16 ? "f16" : f == KvFmt::Q8 ? "q8_0" : "fp4"; }

// The format of a layer once the switches have passed check_global_fp4(). window: 0 for a global layer.
inline constexpr KvFmt layer_kv_fmt(bool q8_kv, bool hybrid_kv, bool global_fp4, int window) noexcept {
    if (!q8_kv) return KvFmt::F16;
    if (window != 0) return hybrid_kv || global_fp4 ? KvFmt::F16 : KvFmt::Q8;
    return global_fp4 ? KvFmt::Fp4 : KvFmt::Q8;
}

// Refuses FP4 where it must not run: std::invalid_argument.
inline void check_global_fp4(bool lossless, bool q8_kv, bool global_fp4, int tp) {
    if (!global_fp4) return;
    if (!q8_kv) throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 requires --kv q8_0; --kv f16 and --mode lossless keep FP16 K/V");
    if (lossless) throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 changes the output and cannot run with --mode lossless");
    if (tp != 1) throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 requires one card");
}

// Both in one call.
inline KvFmt resolve_kv_fmt(bool lossless, bool q8_kv, bool hybrid_kv, bool global_fp4, int tp, int window) {
    check_global_fp4(lossless, q8_kv, global_fp4, tp);
    return layer_kv_fmt(q8_kv, hybrid_kv, global_fp4, window);
}

// "f16" (also null or empty) or "e8m0", in any case. Anything else: std::invalid_argument.
inline Fp4ScaleFmt parse_fp4_fmt(const char* value) {
    std::string v = value ? value : "";
    for (char& ch : v) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (v.empty() || v == "f16") return Fp4ScaleFmt::F16;
    if (v == "e8m0") return Fp4ScaleFmt::E8M0;
    throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4_FMT=" + v + "; f16 or e8m0 expected");
}

// Off for null, "", "0", "off" and "false"; on for "1", "on" and "true". Anything else: std::invalid_argument.
inline bool parse_fp4_switch(const char* value) {
    std::string v = value ? value : "";
    for (char& ch : v) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (v.empty() || v == "0" || v == "off" || v == "false") return false;
    if (v == "1" || v == "on" || v == "true") return true;
    throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=" + v + "; 0 or 1 expected");
}

// The two switches of the environment. The format is only read when the first one is on.
inline GlobalFp4 env_global_fp4() {
    if (!parse_fp4_switch(std::getenv("B70_MUSE_GLOBAL_KV_FP4"))) return std::nullopt;
    return parse_fp4_fmt(std::getenv("B70_MUSE_GLOBAL_KV_FP4_FMT"));
}

// Wave-2AO (#714): actual allocated K/V layout and optional FP4 scale format emitted from the loaded
// graph. Distinguishes all-F16 ("f16"), all-Q8 ("q8_0"), hybrid F16+Q8 ("hybrid(39f16+13q8)"), and
// hybrid F16+FP4 ("hybrid(39f16+13fp4)") with scale "f16" or "e8m0".
struct ActualKvLayout {
    std::string layout;
    std::string scale;
};

inline ActualKvLayout describe_actual_kv_layout(bool q8_kv, bool hybrid_kv, const GlobalFp4& global_fp4,
                                                int n_layers, int n_swa_layers) {
    const int swa = std::max(0, std::min(n_swa_layers, n_layers));
    const int global = std::max(0, n_layers - swa);
    if (!q8_kv) return {"f16", {}};
    if (global_fp4.has_value()) {
        if (swa > 0 && global > 0) {
            return {"hybrid(" + std::to_string(swa) + "f16+" + std::to_string(global) + "fp4)",
                    fp4_fmt_name(*global_fp4)};
        }
        return {"fp4", fp4_fmt_name(*global_fp4)};
    }
    if (hybrid_kv && swa > 0 && global > 0) {
        return {"hybrid(" + std::to_string(swa) + "f16+" + std::to_string(global) + "q8)", {}};
    }
    return {"q8_0", {}};
}

} // namespace b70::muse::fp4kv
