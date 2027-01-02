#pragma once
// Host prefix cache policy of NemoChonkGraph: the layout of a snapshot, and the cut before a think tail. Pure host C++20: no
// SYCL, no environment reads, no mutable global state, no allocation.
//
// A snapshot after `pos` tokens is one blob:
//   for each full-attention layer: key [pos][head_dim], value [pos][head_dim], indexer key [pos][dsa_dim], all 16-bit
//   the GDP state and the conv state of all recurrent layers, FP32
//   with the drafter: its own three caches of pos - 1 rows, then the hidden state [embd] that waits for the next token, FP32

#include "lfm3_host_cache_policy.hpp"   // the GGUF header reader and the chunk rule, which are the same here

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

namespace b70::nemochonk_hc {

struct Section {
    size_t offset = 0, bytes = 0;
};

struct Layout {
    bool ok = false;   // false: every other field is 0
    // Layer i of the full-attention layers, in graph order, has its rows at i * layer_stride + the offsets of these three.
    Section kv_k, kv_v, kv_ix;
    size_t layer_stride = 0;
    Section state, conv_state;
    Section mtp_k, mtp_v, mtp_ix, mtp_h;   // empty without the drafter; the first three also when pos is 1
    size_t total_bytes = 0;
};

// ok is false for pos <= 0, a negative layer count, or a size that does not fit in size_t.
[[nodiscard]] constexpr Layout compute_nemochonk_hc_layout(int pos, int n_attn_layers, size_t head_dim, size_t dsa_dim,
                                                           size_t state_elems, size_t conv_elems, bool include_mtp,
                                                           size_t embd) noexcept {
    if (pos <= 0 || n_attn_layers < 0) return {};
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    Layout l;
    size_t end = 0;
    bool fits = true;
    // Appends [rows][cols] elements.
    const auto place = [&](Section& s, size_t rows, size_t cols, size_t elem_bytes) {
        if (!fits) return;
        if (cols != 0 && rows > kMax / cols) { fits = false; return; }
        const size_t n = rows * cols;
        if (n > (kMax - end) / elem_bytes) { fits = false; return; }
        s = {end, n * elem_bytes};
        end += s.bytes;
    };
    const size_t rows = static_cast<size_t>(pos), layers = static_cast<size_t>(n_attn_layers);
    if (layers > 0) {
        place(l.kv_k, rows, head_dim, sizeof(uint16_t));
        place(l.kv_v, rows, head_dim, sizeof(uint16_t));
        place(l.kv_ix, rows, dsa_dim, sizeof(uint16_t));
        if (!fits || (end != 0 && layers > kMax / end)) return {};
        l.layer_stride = end;
        end *= layers;
    }
    place(l.state, 1, state_elems, sizeof(float));
    place(l.conv_state, 1, conv_elems, sizeof(float));
    if (include_mtp) {
        place(l.mtp_k, rows - 1, head_dim, sizeof(uint16_t));
        place(l.mtp_v, rows - 1, head_dim, sizeof(uint16_t));
        place(l.mtp_ix, rows - 1, dsa_dim, sizeof(uint16_t));
        place(l.mtp_h, 1, embd, sizeof(float));
    }
    if (!fits) return {};
    l.total_bytes = end;
    l.ok = true;
    return l;
}

// The chat template of the NemoChonk GGUF (mistral_common v15) ends a prompt with [/INST]: the model writes [THINK] itself, and
// the next turn's prompt still starts with this one. So no cut applies to it, and the snapshot at the end of the prompt is the
// one the next turn finds. Only a client that appends [THINK] (or [THINK][/THINK]) itself, and drops it again from the history,
// gets a cut: the recurrent state cannot be rewound to before the tail.
struct ThinkTailTokens {
    int32_t open = -1;    // [THINK]
    int32_t close = -1;   // [/THINK]
};

// Finds both in the key/value header of a GGUF v2/v3 image. {-1, -1}, which switches the cut off, for a malformed header and
// unless the vocabulary has each of them exactly once.
[[nodiscard]] inline ThinkTailTokens scan_nemochonk_think_tokens(const uint8_t* data, size_t size, int32_t vocab_size) noexcept {
    namespace gguf = lfm3_hc::detail;
    constexpr uint32_t kString = 8, kArray = 9;
    constexpr uint64_t kMinKvBytes = 8 + 4 + 1;   // empty key, value type, one-byte value
    constexpr ThinkTailTokens kNone{};

    if (!data || size < 24 || std::memcmp(data, "GGUF", 4) != 0) return kNone;
    gguf::HeaderCursor in{data, size, 4};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!in.read(version) || version < 2 || version > 3 || !in.read(n_tensors) || !in.read(n_kv)) return kNone;
    if (n_kv > static_cast<uint64_t>(in.remaining()) / kMinKvBytes) return kNone;

    ThinkTailTokens found{};
    bool seen_tokens = false;
    for (uint64_t kv = 0; kv < n_kv; ++kv) {
        std::string_view key;
        uint32_t type = 0;
        if (!in.read_string(key) || !in.read(type)) return kNone;
        const bool is_vocab = key == "tokenizer.ggml.tokens";
        if (is_vocab && seen_tokens) return kNone;
        seen_tokens = seen_tokens || is_vocab;

        if (type == kString) {
            std::string_view value;
            if (!in.read_string(value)) return kNone;
            continue;
        }
        if (type != kArray) {
            const size_t bytes = gguf::wire_scalar_size(type);
            if (bytes == 0 || !in.skip(bytes)) return kNone;
            continue;
        }
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!in.read(elem_type) || !in.read(count)) return kNone;
        const size_t min_elem_bytes = elem_type == kString ? sizeof(uint64_t) : gguf::wire_scalar_size(elem_type);
        if (min_elem_bytes == 0 || count > static_cast<uint64_t>(in.remaining() / min_elem_bytes)) return kNone;
        if (elem_type != kString) {
            if (!in.skip(count * min_elem_bytes)) return kNone;   // no overflow: the product is <= remaining()
            continue;
        }
        for (uint64_t i = 0; i < count; ++i) {
            std::string_view text;
            if (!in.read_string(text)) return kNone;
            if (!is_vocab || (text != "[THINK]" && text != "[/THINK]")) continue;
            int32_t& id = text == "[THINK]" ? found.open : found.close;
            if (id >= 0 || i > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
                (vocab_size > 0 && i >= static_cast<uint64_t>(vocab_size)))
                return kNone;
            id = static_cast<int32_t>(i);
        }
    }
    return found.open >= 0 && found.close >= 0 ? found : kNone;
}

// Prompt length before a trailing [THINK] or [THINK][/THINK]; 0 when there is none or the rest is too short to be cached.
[[nodiscard]] inline size_t derive_nemochonk_think_cut(const int32_t* tokens, size_t n, const ThinkTailTokens& tt,
                                                       size_t min_tokens) noexcept {
    if (!tokens || n == 0 || tt.open < 0 || tt.close < 0) return 0;
    size_t tail = 0;
    if (tokens[n - 1] == tt.open) tail = 1;
    else if (n >= 2 && tokens[n - 2] == tt.open && tokens[n - 1] == tt.close) tail = 2;
    return tail > 0 && n > tail && n - tail >= min_tokens ? n - tail : 0;
}

// Rows of the next prefill chunk at `off`: up to eff_chunk, but never across `cut` (0: no cut).
using lfm3_hc::next_prefill_chunk_len;

} // namespace b70::nemochonk_hc
