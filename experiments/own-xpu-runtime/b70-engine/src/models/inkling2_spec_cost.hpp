#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>

namespace b70::inkling_spec {

// Match Win #62: a valid prefix overrides the same number of costs. Invalid
// lists leave the entire table untouched, including any valid prefix.
template <std::size_t N>
inline bool apply_cost_override(const char* text, double (&costs)[N]) {
    if (!text || !*text) return false;

    std::array<double, N> parsed;
    std::size_t count = 0;
    const char* field = text;
    while (count < N) {
        char* end = nullptr;
        errno = 0;
        const double value = std::strtod(field, &end);
        if (errno == ERANGE || end == field || !std::isfinite(value) || !(value > 0.0)) return false;
        parsed[count++] = value;
        while (*end == ' ' || *end == '\t') ++end;
        if (*end == '\0') {
            std::copy_n(parsed.begin(), count, costs);
            return true;
        }
        if (*end != ',') return false;
        field = end + 1;
    }
    return false;
}

// Wave-8S rejects malformed nonempty overrides before drafter allocation.
template <std::size_t N>
inline bool apply_checked_cost_override(const char* text, double (&costs)[N]) {
    if (!text || !*text) return false;
    if (!apply_cost_override(text, costs))
        throw std::invalid_argument("INK_SPEC_COST must contain 1 to 8 comma-separated finite positive numbers");
    return true;
}

}  // namespace b70::inkling_spec
