#pragma once
// b70-engine/tools/b70_cli_args.hpp — host-only parsing and validation of b70_engine's numeric arguments, card lists,
// slot counts and backend topologies, and of the serve protocol's numeric fields. No SYCL, so test_shared_cpu checks
// it with g++. --print-dispatch and a launch run the same checks before anything is printed or loaded; an invalid
// argument is exit 2.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace b70::cli {

// A decimal integer: optional '-', at least one digit, nothing else (no spaces, no '+', no trailing text), in int range.
inline bool parse_int(std::string_view s, int& out) {
    if (s.empty()) return false;
    bool neg = false;
    size_t i = 0;
    if (s[0] == '-') {
        neg = true;
        i = 1;
    }
    if (i == s.size()) return false;
    int64_t v = 0;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
        if (v > int64_t(std::numeric_limits<int>::max()) + 1) return false;
    }
    if (neg) v = -v;
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
    out = int(v);
    return true;
}

// "0,1,2,3": distinct non-negative card ids. Returns "" or the reason; out is set only on success.
inline std::string parse_cards(std::string_view csv, std::vector<int>& out) {
    std::vector<int> cards;
    if (csv.empty()) return "--cards: empty list";
    size_t at = 0;
    while (true) {
        const size_t comma = csv.find(',', at);
        const std::string_view item = csv.substr(at, comma == std::string_view::npos ? std::string_view::npos : comma - at);
        int c = 0;
        if (!parse_int(item, c)) return "--cards: '" + std::string(item) + "' is not a card number";
        if (c < 0) return "--cards: card " + std::to_string(c) + " is negative";
        for (int seen : cards)
            if (seen == c) return "--cards: card " + std::to_string(c) + " is listed twice";
        cards.push_back(c);
        if (comma == std::string_view::npos) break;
        at = comma + 1;
    }
    out = std::move(cards);
    return {};
}

constexpr int max_slots = 64;
inline std::string check_slots(int slots) {
    if (slots < 1 || slots > max_slots)
        return "--slots must be 1.." + std::to_string(max_slots) + " (got " + std::to_string(slots) + ")";
    return {};
}

// InklingLegacySingle / InklingLegacyWide: the Mega-Win #62 backend retired in M9. b70_engine never dispatches them
// (its legacy entry points exit 2); the values and their old topology rules stay only for the shared CPU test.
enum class Backend { InklingNative, InklingNativeWide, InklingLegacySingle, InklingLegacyWide, Universal };

inline const char* backend_name(Backend b) {
    switch (b) {
        case Backend::InklingNative: return "inkling2-native";
        case Backend::InklingNativeWide: return "inkling2-wide-native";
        case Backend::InklingLegacySingle: return "inkling2-retired-m9-single";
        case Backend::InklingLegacyWide: return "inkling2-retired-m9-wide";
        default: return "b70-universal";
    }
}

// Card count and sequence count a backend runs: native single sequence on 1, 2 or 4 cards; native wide 1..32
// sequences on one card; the retired legacy values keep their old rules (single: 1, 2 or 4 cards; wide: one card).
// The universal backend's graphs check their own card counts.
inline std::string check_topology(Backend b, size_t ncards, int seqs) {
    if (ncards == 0) return "no card selected";
    switch (b) {
        case Backend::InklingNative:
            if (ncards != 1 && ncards != 2 && ncards != 4)
                return "native Inkling-2 runs one sequence on 1, 2 or 4 cards (got " + std::to_string(ncards) + ")";
            return {};
        case Backend::InklingNativeWide:
            if (ncards != 1)
                return "native Inkling-2 wide decoding runs on one card (got " + std::to_string(ncards) +
                       "); use --slots 1 with --cards 0,1 / 0,1,2,3 for TP";
            if (seqs < 1 || seqs > 32)
                return "native Inkling-2 wide decoding takes 1..32 sequences (got " + std::to_string(seqs) + ")";
            return {};
        case Backend::InklingLegacySingle:
            if (ncards != 1 && ncards != 2 && ncards != 4)
                return "retired Inkling-2-Mini legacy backend ran on 1, 2 or 4 cards (got " + std::to_string(ncards) + ")";
            return {};
        case Backend::InklingLegacyWide:
            if (ncards != 1)
                return "retired Inkling-2-Mini legacy wide backend ran on one card (got " + std::to_string(ncards) + ")";
            return {};
        default:
            return {};
    }
}

// ---- Serve protocol fields ----------------------------------------------------------------------------------------
// Splits a request's arguments on spaces (any run of ' ' or '\t').
inline std::vector<std::string_view> split_fields(std::string_view s) {
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) ++i;
        const size_t st = i;
        while (i < s.size() && s[i] != ' ' && s[i] != '\t' && s[i] != '\r') ++i;
        if (i > st) out.push_back(s.substr(st, i - st));
    }
    return out;
}
// Token ids in [0, vocab): "" or the reason.
inline std::string parse_token_fields(const std::vector<std::string_view>& fields, size_t first, int vocab,
                                      std::vector<int32_t>& out) {
    std::vector<int32_t> ids;
    ids.reserve(fields.size() > first ? fields.size() - first : 0);
    for (size_t i = first; i < fields.size(); ++i) {
        int t = 0;
        if (!parse_int(fields[i], t)) return "token '" + std::string(fields[i]) + "' is not an integer";
        if (t < 0 || t >= vocab) return "token " + std::to_string(t) + " is outside the vocabulary";
        ids.push_back(t);
    }
    out = std::move(ids);
    return {};
}
struct WideTuple {
    int slot = 0, pos = 0, tok = 0;
};
// "W <B> <slot:pos:tok> x B" (fields after "W"): exactly B well-formed tuples, distinct slots in [0, slots),
// positions in [0, ctx), tokens in [0, vocab). "" or the reason.
inline std::string parse_wide_fields(const std::vector<std::string_view>& fields, size_t first, int slots, int ctx,
                                     int vocab, std::vector<WideTuple>& out) {
    if (fields.size() <= first) return "missing batch size";
    int B = 0;
    if (!parse_int(fields[first], B) || B < 1 || B > slots)
        return "batch size must be 1.." + std::to_string(slots);
    if (fields.size() - first - 1 != size_t(B)) return "expected " + std::to_string(B) + " slot:pos:tok tuples";
    std::vector<WideTuple> tuples;
    tuples.reserve(size_t(B));
    for (size_t i = first + 1; i < fields.size(); ++i) {
        const std::string_view t = fields[i];
        const size_t c1 = t.find(':');
        const size_t c2 = c1 == std::string_view::npos ? c1 : t.find(':', c1 + 1);
        WideTuple w;
        if (c2 == std::string_view::npos || !parse_int(t.substr(0, c1), w.slot) ||
            !parse_int(t.substr(c1 + 1, c2 - c1 - 1), w.pos) || !parse_int(t.substr(c2 + 1), w.tok))
            return "'" + std::string(t) + "' is not slot:pos:tok";
        if (w.slot < 0 || w.slot >= slots) return "slot " + std::to_string(w.slot) + " is out of range";
        if (w.pos < 0 || w.pos >= ctx) return "position " + std::to_string(w.pos) + " is outside the context";
        if (w.tok < 0 || w.tok >= vocab) return "token " + std::to_string(w.tok) + " is outside the vocabulary";
        for (const auto& seen : tuples)
            if (seen.slot == w.slot) return "slot " + std::to_string(w.slot) + " is listed twice";
        tuples.push_back(w);
    }
    out = std::move(tuples);
    return {};
}

} // namespace b70::cli
