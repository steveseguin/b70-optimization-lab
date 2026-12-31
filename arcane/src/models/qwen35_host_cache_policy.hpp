#pragma once
// Host prefix cache policy for the generation-prompt think tail of qwen35 / qwen35moe chat templates (the Issue #817
// scheme of lfm3_host_cache_policy.hpp). Pure host C++20: no SYCL, no environment reads, no mutable global state, no
// allocation.
//
// The chat template ends a prompt with "<think>\n" (or "<think>\n\n</think>\n\n" with thinking off), and the next turn
// drops that tail from the history. A snapshot taken after the tail is therefore never a prefix of the next prompt, and
// the recurrent GDN state cannot be rewound. Qwen35Graph saves one more snapshot at the cut just before the tail.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

namespace b70::qwen35_hc {

struct ThinkTailTokens {
    int32_t open = -1;      // <think>
    int32_t close = -1;     // </think>
    int32_t newline = -1;   // the single-token "\n" of this vocabulary
    int32_t newline2 = -1;  // its single-token "\n\n"
};

namespace detail {

// Bounds-checked forward reader. Every method returns false, and moves nothing, when the bytes are not there.
struct HeaderCursor {
    const uint8_t* data;
    size_t size;
    size_t pos;

    size_t remaining() const noexcept { return size - pos; }   // invariant: pos <= size

    template <class T>
    bool read(T& out) noexcept {
        if (sizeof(T) > remaining()) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    bool skip(uint64_t bytes) noexcept {
        if (bytes > static_cast<uint64_t>(remaining())) return false;
        pos += static_cast<size_t>(bytes);
        return true;
    }
    bool read_string(std::string_view& out) noexcept {
        const size_t start = pos;
        uint64_t len = 0;
        if (!read(len)) return false;
        const size_t text = pos;
        if (!skip(len)) {
            pos = start;
            return false;
        }
        out = std::string_view(reinterpret_cast<const char*>(data + text), static_cast<size_t>(len));
        return true;
    }
};

// Bytes of a fixed-size GGUF wire type; 0 for a string (8), an array (9) and unknown types.
constexpr size_t wire_scalar_size(uint32_t type) noexcept {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

} // namespace detail

// Finds the think tokens in the key/value header of a GGUF v2/v3 image (wire types as in loaders/gguf.hpp).
// A malformed or truncated header gives all -1, which switches the cut off.
[[nodiscard]] inline ThinkTailTokens scan_gguf_think_tail_tokens(const uint8_t* data, size_t size,
                                                                 int32_t vocab_size) noexcept {
    constexpr uint32_t kString = 8, kArray = 9;
    constexpr uint64_t kMinKvBytes = 8 + 4 + 1;   // empty key, value type, one-byte value
    constexpr ThinkTailTokens kNone{};

    if (!data || size < 24 || std::memcmp(data, "GGUF", 4) != 0) return kNone;
    detail::HeaderCursor in{data, size, 4};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!in.read(version) || version < 2 || version > 3) return kNone;
    if (!in.read(n_tensors) || !in.read(n_kv)) return kNone;
    if (n_tensors > static_cast<uint64_t>(size / 16)) return kNone;   // the loader's own limit
    if (n_kv > static_cast<uint64_t>(in.remaining()) / kMinKvBytes) return kNone;

    ThinkTailTokens found{};
    int32_t nl_gpt2 = -1, nl_raw = -1, nl_byte = -1;
    int32_t nl2_gpt2 = -1, nl2_raw = -1;
    std::string_view tok_model;
    bool seen_model = false;
    bool seen_tokens = false;
    const auto note_first = [](int32_t& slot, uint64_t i) noexcept {
        if (slot < 0) slot = static_cast<int32_t>(i);
    };

    for (uint64_t kv = 0; kv < n_kv; ++kv) {
        std::string_view key;
        uint32_t type = 0;
        if (!in.read_string(key) || !in.read(type)) return kNone;

        const bool is_model = key == "tokenizer.ggml.model";
        const bool is_vocab = key == "tokenizer.ggml.tokens";
        if (is_model) {
            if (seen_model) return kNone;   // duplicate key (any wire type): malformed header, fail closed
            seen_model = true;
        }
        if (is_vocab) {
            if (seen_tokens) return kNone;   // duplicate vocab key (any wire type): fail closed instead of merging IDs
            seen_tokens = true;
        }

        if (type == kString) {
            std::string_view value;
            if (!in.read_string(value)) return kNone;
            if (is_model) tok_model = value;
            continue;
        }
        if (type != kArray) {
            const size_t bytes = detail::wire_scalar_size(type);
            if (bytes == 0 || !in.skip(bytes)) return kNone;
            continue;
        }

        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!in.read(elem_type) || !in.read(count)) return kNone;
        const size_t min_elem_bytes = elem_type == kString ? sizeof(uint64_t) : detail::wire_scalar_size(elem_type);
        if (min_elem_bytes == 0) return kNone;   // nested array or unknown type
        if (count > static_cast<uint64_t>(in.remaining() / min_elem_bytes)) return kNone;
        if (elem_type != kString) {
            if (!in.skip(count * min_elem_bytes)) return kNone;   // no overflow: the product is <= remaining()
            continue;
        }

        for (uint64_t i = 0; i < count; ++i) {
            std::string_view text;
            if (!in.read_string(text)) return kNone;
            if (!is_vocab || i > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
                (vocab_size > 0 && i >= static_cast<uint64_t>(vocab_size)))
                continue;
            if (text == "<think>") note_first(found.open, i);
            else if (text == "</think>") note_first(found.close, i);
            else if (text == "\xC4\x8A") note_first(nl_gpt2, i);   // U+010A, "\n" in GPT-2 byte-level BPE
            else if (text == "\n") note_first(nl_raw, i);
            else if (text == "<0x0A>") note_first(nl_byte, i);
            else if (text == "\xC4\x8A\xC4\x8A") note_first(nl2_gpt2, i);
            else if (text == "\n\n") note_first(nl2_raw, i);
        }
    }

    const auto first_valid = [](int32_t a, int32_t b, int32_t c) noexcept { return a >= 0 ? a : (b >= 0 ? b : c); };
    const bool gpt2 = tok_model == "gpt2";
    found.newline = gpt2 ? first_valid(nl_gpt2, nl_raw, nl_byte) : first_valid(nl_raw, nl_byte, nl_gpt2);
    found.newline2 = gpt2 ? first_valid(nl2_gpt2, nl2_raw, -1) : first_valid(nl2_raw, nl2_gpt2, -1);
    return found;
}

namespace detail {

enum class TailSym : uint8_t { Open, Close, Nl, Nl2 };
struct TailPattern {
    uint8_t len;
    TailSym sym[6];
};

// Every accepted empty think tail, longest first. No pattern has text between or after the tags.
inline constexpr TailPattern kThinkTails[] = {
    {6, {TailSym::Open, TailSym::Nl, TailSym::Nl, TailSym::Close, TailSym::Nl, TailSym::Nl}},
    {5, {TailSym::Open, TailSym::Nl2, TailSym::Close, TailSym::Nl, TailSym::Nl}},
    {5, {TailSym::Open, TailSym::Nl, TailSym::Nl, TailSym::Close, TailSym::Nl2}},
    {5, {TailSym::Open, TailSym::Nl, TailSym::Close, TailSym::Nl, TailSym::Nl}},
    {5, {TailSym::Open, TailSym::Nl, TailSym::Nl, TailSym::Close, TailSym::Nl}},
    {4, {TailSym::Open, TailSym::Nl2, TailSym::Close, TailSym::Nl2}},   // Qwen3.5, thinking off
    {4, {TailSym::Open, TailSym::Nl, TailSym::Close, TailSym::Nl2}},
    {4, {TailSym::Open, TailSym::Nl2, TailSym::Close, TailSym::Nl}},
    {4, {TailSym::Open, TailSym::Nl, TailSym::Close, TailSym::Nl}},
    {4, {TailSym::Open, TailSym::Close, TailSym::Nl, TailSym::Nl}},
    {3, {TailSym::Open, TailSym::Close, TailSym::Nl2}},
    {3, {TailSym::Open, TailSym::Close, TailSym::Nl}},
    {3, {TailSym::Open, TailSym::Nl, TailSym::Nl}},
    {2, {TailSym::Open, TailSym::Close}},
    {2, {TailSym::Open, TailSym::Nl2}},
    {2, {TailSym::Open, TailSym::Nl}},   // Qwen3.5, thinking on
    {1, {TailSym::Open}},
};

} // namespace detail

// Tokens in the empty think tail that ends the prompt; 0 without one. A pattern that needs a token this vocabulary does
// not have (id < 0) never matches.
[[nodiscard]] inline size_t detect_transient_think_tail(const int32_t* tokens, size_t n,
                                                        const ThinkTailTokens& tt) noexcept {
    if (!tokens || n == 0 || tt.open < 0) return 0;
    const int32_t ids[] = {tt.open, tt.close, tt.newline, tt.newline2};   // in TailSym order
    for (const auto& p : detail::kThinkTails) {
        if (p.len > n) continue;
        const int32_t* tail = tokens + (n - p.len);
        size_t i = 0;
        for (; i < p.len; ++i) {
            const int32_t id = ids[static_cast<size_t>(p.sym[i])];
            if (id < 0 || tail[i] != id) break;
        }
        if (i == p.len) return p.len;
    }
    return 0;
}

// Prompt length before the think tail, or 0 when there is no tail or the rest is too short to be cached.
[[nodiscard]] inline size_t derive_think_cut(const int32_t* tokens, size_t n, const ThinkTailTokens& tt,
                                             size_t min_tokens) noexcept {
    const size_t tail = detect_transient_think_tail(tokens, n, tt);
    return (tail > 0 && n > tail && (n - tail) >= min_tokens) ? (n - tail) : 0;
}

// Rows of the next prefill chunk at `off`: up to eff_chunk, but never across `cut` (0: no cut).
[[nodiscard]] inline size_t next_prefill_chunk_len(size_t off, size_t n, size_t eff_chunk, size_t cut) noexcept {
    if (off >= n || eff_chunk == 0) return 0;
    size_t step = std::min(eff_chunk, n - off);
    if (cut > off && cut < off + step) step = cut - off;
    return step;
}

} // namespace b70::qwen35_hc
