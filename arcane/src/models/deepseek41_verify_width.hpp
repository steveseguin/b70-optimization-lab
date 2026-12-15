#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace b70::dsv41_verify_width {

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
    float p_min = 0.30f;
    int min_nd = 1;
    int tail_from = 3;         // First zero-based proposal index subject to the tail cutoff (0..draft_depth-1).
    float tail_p_min = 0.0f;   // Zero disables the extra cutoff.
    int verify_cap = 5;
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

inline float parse_tail_p_min(const char* value) {
    if (!value) return 0.0f;
    errno = 0;
    char* end = nullptr;
    const float p = std::strtof(value, &end);
    // strtof skips leading whitespace. Require the whole string to be the number and avoid underflow to 0.
    if (*value == ' ' || (*value >= '\t' && *value <= '\r') || end == value || *end ||
        (errno == ERANGE && p == 0.0f) || !std::isfinite(p) || p < 0.0f || p > 1.0f)
        throw std::invalid_argument("DeepSeek41: B70_DSV41_DSPARK_TAIL_PMIN must be in [0, 1]");
    return p;
}

// Keep a contiguous prefix. Neither confidence cutoff can shorten the guaranteed
// prefix, and a tail cutoff below the base cutoff cannot widen the draft.
inline int select_verify_proposals(const float* conf, int produced, const VerifyWidthPolicy& policy) noexcept {
    if (produced <= 0) return 0;
    const int cap = std::max(0, std::min(produced, policy.verify_cap));
    if (!conf || (!(policy.p_min > 0.0f) && !(policy.tail_p_min > 0.0f))) return cap;
    for (int n = 0; n < cap; ++n) {
        if (n < policy.min_nd) continue;
        float threshold = std::max(0.0f, policy.p_min);
        if (policy.tail_p_min > 0.0f && n >= policy.tail_from)
            threshold = std::max(threshold, policy.tail_p_min);
        if (threshold > 0.0f && !(conf[n] >= threshold)) return n;
    }
    return cap;
}

}  // namespace b70::dsv41_verify_width
