#pragma once
// Host-only Muse Glimmer 1.5 DFlash-2 speculative depth policy.
// Shared by the host CLI (tools/b70_engine.cpp) and muse_tu.cpp without
// pulling SYCL or GGUF headers into host-only CLI tests.
#include "dispatch_m.hpp"
#include "platform.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace b70::muse::df2 {

inline constexpr int kPolicyMaxRows = kVerifyChunkMax;

struct SpecPolicy {
    int start = 0, lo = 0, hi = 0;
    bool adaptive = false;
};

inline int parse_depth(const char*& text, const char* error) {
    if (!text || *text < '0' || *text > '9') throw std::invalid_argument(error);
    errno = 0;
    char* end = nullptr;
    const long k = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || k < 1 || k >= kPolicyMaxRows) throw std::invalid_argument(error);
    text = end;
    return int(k);
}

inline SpecPolicy parse_bal_spec(const char* text) {
    if (!text || !*text) return {6, 3, 7, true};
    constexpr const char* error = "Muse: B70_MUSE_BAL_SPEC must be K or START,LO,HI with 1 <= LO <= START <= HI <= 7";
    const int start = parse_depth(text, error);
    if (!*text) return {start, start, start, false};
    if (*text++ != ',') throw std::invalid_argument(error);
    const int lo = parse_depth(text, error);
    if (*text++ != ',') throw std::invalid_argument(error);
    const int hi = parse_depth(text, error);
    if (*text || lo > start || start > hi) throw std::invalid_argument(error);
    return {start, lo, hi, lo < hi};
}

// mode follows QualityMode (0 Lossless, 1 Balanced, 2 Speed).
inline SpecPolicy resolve_spec_policy(int mode, bool has_assistant, bool spec_explicit, int explicit_k,
                                      const char* adapt_env, const char* bal_spec_env, bool bf16x2_on, bool xmx_on) {
    if (!has_assistant) return {};
    const int base = spec_explicit ? explicit_k : 3;
    if (adapt_env && *adapt_env) {
        constexpr const char* error = "Muse: B70_MUSE_DEPTH_ADAPT=LO,HI needs 1 <= LO <= --spec <= HI <= 7";
        const int lo = parse_depth(adapt_env, error);
        if (*adapt_env++ != ',') throw std::invalid_argument(error);
        const int hi = parse_depth(adapt_env, error);
        if (*adapt_env || lo > base || base > hi) throw std::invalid_argument(error);
        return {base, lo, hi, lo < hi};
    }
    if (spec_explicit || mode == 0 || !bf16x2_on || !xmx_on) {
        if (base < 1 || base >= kPolicyMaxRows)
            throw std::invalid_argument("Muse: --spec 1..7 requires the DFlash-2 companion");
        return {base, base, base, false};
    }
    return parse_bal_spec(bal_spec_env);
}

} // namespace b70::muse::df2

namespace b70 {

inline int default_muse_dflash_spec(QualityMode mode) {
    const bool xmx = env_flag("B70_MUSE_XMX", true);
#ifndef B70_XE_LPG
    const bool bf16x2 = env_flag("B70_MUSE_BF16X2_DPAS", true);
#else
    const bool bf16x2 = false;
#endif
    return muse::df2::resolve_spec_policy(int(mode), true, false, 3, std::getenv("B70_MUSE_DEPTH_ADAPT"),
                                          std::getenv("B70_MUSE_BAL_SPEC"), bf16x2, xmx).start;
}

} // namespace b70
