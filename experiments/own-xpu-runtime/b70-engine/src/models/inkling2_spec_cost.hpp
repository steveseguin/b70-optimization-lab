#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>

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
        const double value = std::strtod(field, &end);
        if (end == field || !std::isfinite(value) || !(value > 0.0)) return false;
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

}  // namespace b70::inkling_spec
