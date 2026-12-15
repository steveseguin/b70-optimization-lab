#pragma once

#include <algorithm>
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

}  // namespace b70::dsv41_verify_width
