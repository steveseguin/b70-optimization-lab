#pragma once
// Unicode NFC over valid scalar values. See UNICODE-NFC-LICENSE.txt for data terms.
#include "tokenizer_nfc_data.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <utility>
#include <vector>

namespace b70::nfc {
namespace detail {
constexpr uint32_t s_base = 0xAC00, l_base = 0x1100, v_base = 0x1161, t_base = 0x11A7;
constexpr uint32_t l_count = 19, v_count = 21, t_count = 28;
constexpr uint32_t n_count = v_count * t_count, s_count = l_count * n_count;

inline uint8_t ccc(uint32_t cp) {
    const auto last = std::end(nfc_data::classes);
    const auto it = std::lower_bound(std::begin(nfc_data::classes), last, cp,
                                    [](auto row, uint32_t v) { return row.cp < v; });
    return it != last && it->cp == cp ? it->cls : 0;
}

struct Scalar { uint32_t cp; uint8_t cls; };

inline void decompose(uint32_t cp, std::vector<Scalar>& out) {
    if (cp < 0x80) {
        out.push_back({cp, 0});
        return;
    }
    const uint32_t s = cp - s_base;
    if (s < s_count) {
        out.push_back({l_base + s / n_count, 0});
        out.push_back({v_base + (s % n_count) / t_count, 0});
        if (const uint32_t t = s % t_count) out.push_back({t_base + t, 0});
        return;
    }
    const auto last = std::end(nfc_data::decompositions);
    const auto it = std::lower_bound(std::begin(nfc_data::decompositions), last, cp,
                                    [](auto row, uint32_t v) { return row.cp < v; });
    if (it == last || it->cp != cp) {
        out.push_back({cp, ccc(cp)});
        return;
    }
    decompose(it->first, out);
    if (it->second) decompose(it->second, out);
}

inline uint32_t compose(uint32_t a, uint32_t b) {
    const uint32_t l = a - l_base, v = b - v_base;
    if (l < l_count && v < v_count) return s_base + (l * v_count + v) * t_count;
    const uint32_t s = a - s_base, t = b - t_base;
    if (s < s_count && s % t_count == 0 && t > 0 && t < t_count) return a + t;
    const auto last = std::end(nfc_data::compositions);
    const auto key = std::pair{a, b};
    const auto it = std::lower_bound(std::begin(nfc_data::compositions), last, key,
                                    [](auto row, auto pair) { return std::pair{row.first, row.second} < pair; });
    return it != last && it->first == a && it->second == b ? it->cp : 0;
}
} // namespace detail

// Sufficient (not necessary) for NFC: no decomposition changes the scalar,
// no canonical ordering can change, and no composition can end at the scalar.
inline bool stable_starter(uint32_t cp) {
    if (cp < 0x80u) return true;
    const auto end = std::end(nfc_data::not_stable_starters);
    const auto it = std::lower_bound(std::begin(nfc_data::not_stable_starters), end, cp,
                                    [](auto range, uint32_t v) { return range.last < v; });
    return it == end || cp < it->first;
}

inline std::vector<uint32_t> normalize(std::span<const uint32_t> input) {
    if (std::all_of(input.begin(), input.end(), [](uint32_t c) { return c < 0x80; })) {
        return {input.begin(), input.end()};
    }

    std::vector<detail::Scalar> decomposed;
    decomposed.reserve(input.size());
    for (auto cp : input) detail::decompose(cp, decomposed);

    // Stable order within each non-starter run, including before the first starter.
    // Avoid quadratic insertion for long sequences of combining marks.
    for (auto first = decomposed.begin(), end = decomposed.end(); first != end;) {
        if (!first->cls) { ++first; continue; }
        auto last = first + 1;
        while (last != end && last->cls) ++last;
        const auto by_ccc = [](auto a, auto b) { return a.cls < b.cls; };
        if (!std::is_sorted(first, last, by_ccc)) std::stable_sort(first, last, by_ccc);
        first = last;
    }

    std::vector<uint32_t> out;
    out.reserve(decomposed.size());
    size_t starter = 0;
    bool have_starter = false;
    uint8_t previous = 0;
    for (auto [cp, cls] : decomposed) {
        if (have_starter && (previous == 0 || previous < cls)) {
            if (const auto composed = detail::compose(out[starter], cp)) {
                out[starter] = composed;
                continue;
            }
        }
        if (cls == 0) {
            starter = out.size();
            have_starter = true;
        }
        out.push_back(cp);
        previous = cls;
    }
    return out;
}
} // namespace b70::nfc
