#pragma once
// gguf_m2_rope_policy.hpp — M2 `<arch>.rope.section_order` policy (llama.cpp#35686).
//
// Pure C++17 host-only policy: zero SYCL, zero external dependencies.
// `cfg.rope_sections` is populated from `<arch>.rope.dimension_sections` in gguf.hpp; when it is
// non-empty on an M-RoPE architecture we expect `<arch>.rope.section_order` to be "zyxt".

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace b70::m2_rope {

enum class SectionOrderStatus { Ok, WarnDefaultZyxt, Conflict, InvalidString };

struct SectionOrderResult {
    SectionOrderStatus status = SectionOrderStatus::Ok;
    std::string message;
};

// Superset of `is_qwen35_family_arch` in arcane/include/loaders/gguf.hpp, which matches verbatim:
//   arch == "qwen35" || arch == "qwen35moe" || arch == "minicpmo5_5" || arch == "zyxt"
// (the last two via `is_qwen35_alias_arch`). Also includes the unaliased MiniCPM-o 5 GGUF name
// (`minicpmo5`, llama.cpp#35686), Qwen4 M-RoPE (`qwen4exp`), and Qwen3.5/3.6/3.8 GGUF spellings.
inline bool is_m2_rope_order_arch(std::string_view arch) {
    return arch == "qwen35" || arch == "qwen35moe" || arch == "minicpmo5_5" || arch == "zyxt" ||
           arch == "minicpmo5" || arch == "qwen4exp" ||
           arch == "qwen3_5" || arch == "qwen3_5_moe" ||
           arch == "qwen36" || arch == "qwen36moe" ||
           arch == "qwen38" || arch == "qwen38moe";
}

// Bounded ASCII identifier `[A-Za-z0-9_.-]`, length in [1, 64]. Rejects embedded NUL, control,
// whitespace, non-ASCII bytes, and shell/injection punctuation.
inline bool is_valid_ident_str(std::string_view s) {
    if (s.empty() || s.size() > 64) return false;
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline SectionOrderResult check_m2_rope_section_order(
    std::string_view arch,
    const std::vector<int>& rope_sections,
    const std::unordered_map<std::string, std::string>& meta_s) {
    if (rope_sections.empty() || !is_m2_rope_order_arch(arch)) return {SectionOrderStatus::Ok, ""};

    const std::string key = std::string(arch) + ".rope.section_order";
    const auto it = meta_s.find(key);
    if (it == meta_s.end()) {
        return {SectionOrderStatus::WarnDefaultZyxt,
                std::string(arch) + ".rope.section_order missing with rope.dimension_sections present; defaulting to zyxt"};
    }

    if (!is_valid_ident_str(it->second)) {
        return {SectionOrderStatus::InvalidString,
                key + " has invalid section_order string (len=" + std::to_string(it->second.size()) + ")"};
    }
    if (it->second == "zyxt") return {SectionOrderStatus::Ok, ""};

    return {SectionOrderStatus::Conflict,
            key + " expected zyxt with rope.dimension_sections, got '" + it->second + "'"};
}

} // namespace b70::m2_rope
