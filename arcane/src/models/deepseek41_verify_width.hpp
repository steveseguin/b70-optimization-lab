#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace b70::dsv41_verify_width {

inline constexpr float kDefaultBalancedPMin = 0.30f;
inline constexpr float kDefaultLosslessPMin = 0.50f;

// A lab-only ceiling on proposals submitted to target verification, not on
// the attached drafter's block allocation or the proposals it computes.
inline int parse_cap(const char* value, int draft_depth) {
    if (!value) return draft_depth;
    if (value[0] < '1' || value[0] > '9' || value[1] != '\0' || value[0] - '0' > draft_depth)
        throw std::invalid_argument("DeepSeek41: B70_DSV41_DSPARK_VERIFY_CAP must be 1..attached draft depth");
    return value[0] - '0';
}

inline int limit_proposals(int proposed, int verify_cap) noexcept {
    return std::min(proposed, verify_cap);
}

struct VerifyWidthPolicy {
    float p_min = kDefaultBalancedPMin;
    int min_nd = 1;
    int tail_from = 3;         // First zero-based proposal index subject to the tail cutoff (0..draft_depth-1).
    float tail_p_min = 0.0f;   // Zero disables the extra cutoff.
    int verify_cap = 5;
    float cum_p_min = 0.0f;    // Zero disables the cumulative survival cutoff.

    bool needs_confidence(bool conf_stats = false) const noexcept {
        return p_min > 0.0f || tail_p_min > 0.0f || cum_p_min > 0.0f || conf_stats;
    }
};

inline int parse_tail_from(const char* value, int draft_depth) {
    if (draft_depth <= 0)
        throw std::invalid_argument("DeepSeek41: draft_depth must be positive");
    if (!value) return std::min(3, draft_depth - 1);
    const bool valid_digits =
        (value[0] == '0' && value[1] == '\0') || (value[0] >= '1' && value[0] <= '9');
    char* end = nullptr;
    const long long index = std::strtoll(value, &end, 10);
    if (!valid_digits || *end || index < 0 || index >= draft_depth)
        throw std::invalid_argument(
            "DeepSeek41: B70_DSV41_DSPARK_TAIL_FROM must be a zero-based index in 0..(attached draft depth - 1)");
    return static_cast<int>(index);
}

inline float parse_confidence_cutoff(const char* value, float fallback, const char* error) {
    if (!value) return fallback;
    errno = 0;
    char* end = nullptr;
    const float p = std::strtof(value, &end);
    // strtof skips leading whitespace. Require the whole string to be the number and avoid underflow to 0.
    if (*value == ' ' || (*value >= '\t' && *value <= '\r') || end == value || *end ||
        (errno == ERANGE && p == 0.0f) || !std::isfinite(p) || p < 0.0f || p > 1.0f)
        throw std::invalid_argument(error);
    return p;
}

inline float parse_tail_p_min(const char* value) {
    return parse_confidence_cutoff(value, 0.0f, "DeepSeek41: B70_DSV41_DSPARK_TAIL_PMIN must be in [0, 1]");
}

// Wave-23I: the offload regime reuses this parser with its own default and variable name in the error.
inline float parse_cum_p_min(const char* value, float fallback = 0.0f,
                             const char* error = "DeepSeek41: B70_DSV41_DSPARK_CUM_PMIN must be in [0, 1]") {
    return parse_confidence_cutoff(value, fallback, error);
}

// Wave-23I: a guaranteed-proposal count in [0, max_nd]. Only plain decimal digits (no sign, whitespace, exponent or
// trailing text); nullptr keeps fallback. Unlike B70_DSV41_DSPARK_MIN_ND (clamped to the block), out of range throws.
inline int parse_min_nd(const char* value, int fallback, int max_nd, const char* error) {
    if (!value) return fallback;
    if (max_nd < 0 || *value < '0' || *value > '9') throw std::invalid_argument(error);
    int n = 0;
    for (const char* p = value; *p; ++p) {
        if (*p < '0' || *p > '9') throw std::invalid_argument(error);
        const int digit = *p - '0';
        if (n > max_nd / 10 || digit > max_nd - n * 10) throw std::invalid_argument(error);
        n = n * 10 + digit;
    }
    return n;
}

// Wave-23I: the drafter's min_nd was set by the user (read_min_nd: B70_DSV41_DSPARK_MIN_ND, else B70_MTP_MIN_ND;
// an empty value counts as unset there too).
inline bool min_nd_user_set(const char* dspark_min_nd, const char* mtp_min_nd) noexcept {
    return (dspark_min_nd && *dspark_min_nd) || (mtp_min_nd && *mtp_min_nd);
}

inline float parse_lossless_p_min(const char* value, float fallback = kDefaultLosslessPMin) {
    return parse_confidence_cutoff(value, fallback, "DeepSeek41: B70_DSV41_DSPARK_LOSSLESS_PMIN must be in [0, 1]");
}

inline float resolve_p_min_for_mode(bool balanced, const char* p_min, const char* lossless_p_min) {
    if (!balanced && lossless_p_min) return parse_lossless_p_min(lossless_p_min);
    if (!p_min || !*p_min) return balanced ? kDefaultBalancedPMin : kDefaultLosslessPMin;

    // Preserve the original PMIN parser and its explicit overrides (including zero) in both modes.
    char* end = nullptr;
    const float p = std::strtof(p_min, &end);
    if (end == p_min || *end || !std::isfinite(p) || p < 0.0f || p > 1.0f)
        throw std::invalid_argument(std::string("DSpark: B70_DSV41_DSPARK_PMIN must be in [0, 1], got ") + p_min);
    return p;
}

// Keep a contiguous prefix. Guaranteed proposals count toward cumulative
// survival even though no confidence cutoff can prune them.
inline int select_verify_proposals(const float* conf, int produced, const VerifyWidthPolicy& policy) noexcept {
    if (produced <= 0) return 0;
    const int cap = std::max(0, std::min(produced, policy.verify_cap));
    if (!conf || !policy.needs_confidence()) return cap;
    double cum = 1.0;
    for (int n = 0; n < cap; ++n) {
        if (policy.cum_p_min > 0.0f)
            cum = (std::isfinite(conf[n]) && conf[n] >= 0.0f) ? cum * double(std::min(conf[n], 1.0f)) : 0.0;
        if (n < policy.min_nd) continue;
        float threshold = std::max(0.0f, policy.p_min);
        if (policy.tail_p_min > 0.0f && n >= policy.tail_from)
            threshold = std::max(threshold, policy.tail_p_min);
        if (threshold > 0.0f && !(conf[n] >= threshold)) return n;
        if (policy.cum_p_min > 0.0f && !(cum >= double(policy.cum_p_min))) return n;
    }
    return cap;
}

}  // namespace b70::dsv41_verify_width
