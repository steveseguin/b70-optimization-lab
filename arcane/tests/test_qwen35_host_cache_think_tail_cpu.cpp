// Standalone pure-C++20 CPU tests for the Qwen3.5 host prefix cache think-tail policy
// (arcane/src/models/qwen35_host_cache_policy.hpp, namespace b70::qwen35_hc) and the production
// Qwen35Graph prefill / snapshot / finish_request control flow (issues #811, #817 and #817 c1) with
// MiniCPM-o 5.5 (qwen35moe) GPT-2 token IDs. Zero SYCL, zero GPU, zero environment reads.
//
// Build from repository root (once arcane/src/models/qwen35_host_cache_policy.hpp exists):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I arcane/include \
//       arcane/tests/test_qwen35_host_cache_think_tail_cpu.cpp -pthread
//   ASan+UBSan: -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
//   TSan:       -O1 -g -fsanitize=thread -fno-omit-frame-pointer  (run via `setarch x86_64 -R`)
//
// Threading contract: b70::qwen35_hc helpers are pure/stateless and safe for concurrent calls on shared
// immutable inputs. HostPrefixCache and the graph driver mutate per-slot LRU/token-history state without
// internal locks and are single-threaded per instance (serialized by the engine/slot owner). The concurrency
// test below exercises shared immutable policy inputs across threads.

#include "../src/models/qwen35_host_cache_policy.hpp"
#include "runtime/xe2_host_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::fflush(stderr);                                                          \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

void report_pass(const char* name) {
    std::printf("[PASS] %s\n", name);
}

constexpr int32_t kMcoNewline = 198;        // single newline token ID in MiniCPM-o GPT-2 vocab
constexpr int32_t kMcoNewline2 = 271;       // double newline token ID in MiniCPM-o GPT-2 vocab
constexpr int32_t kMcoImStart = 248045;     // chat turn start token ID
constexpr int32_t kMcoImEnd = 248046;       // chat turn end token ID
constexpr int32_t kMcoThinkOpen = 248068;   // thinking open tag token ID
constexpr int32_t kMcoThinkClose = 248069;  // thinking close tag token ID
constexpr int32_t kMcoAssistant = 74455;    // assistant role token ID
constexpr int32_t kMcoUser = 74453;         // synthetic user-role token for history bodies

constexpr int32_t kGenericOpen = 101;
constexpr int32_t kGenericClose = 102;
constexpr int32_t kGenericNl = 103;
constexpr int32_t kGenericNl2 = 104;
constexpr int32_t kVocabSize = 200000;

const b70::qwen35_hc::ThinkTailTokens kGenericTT{kGenericOpen, kGenericClose, kGenericNl, kGenericNl2};
const b70::qwen35_hc::ThinkTailTokens kMcoTT{kMcoThinkOpen, kMcoThinkClose, kMcoNewline, kMcoNewline2};

bool same_tokens(const b70::qwen35_hc::ThinkTailTokens& a, int32_t o, int32_t c, int32_t nl, int32_t nl2) noexcept {
    return a.open == o && a.close == c && a.newline == nl && a.newline2 == nl2;
}

bool is_none(const b70::qwen35_hc::ThinkTailTokens& t) noexcept {
    return same_tokens(t, -1, -1, -1, -1);
}

constexpr size_t gguf_scalar_bytes(uint32_t type) noexcept {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

struct ByteWriter {
    std::vector<uint8_t> bytes;

    void u32(uint32_t v) {
        for (unsigned i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
    void u64(uint64_t v) {
        for (unsigned i = 0; i < 8; ++i) bytes.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
    void str_bytes(std::string_view s) {
        u64(static_cast<uint64_t>(s.size()));
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
};

struct GgufImage {
    uint32_t version = 3;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    ByteWriter body;

    explicit GgufImage(uint32_t v = 3) : version(v) {}

    void kv_string(std::string_view key, std::string_view value) {
        body.str_bytes(key);
        body.u32(8);
        body.str_bytes(value);
        ++n_kv;
    }

    void kv_scalar(uint32_t type, uint64_t salt = 1) {
        const std::string key = "scalar." + std::to_string(type) + "." + std::to_string(n_kv);
        const size_t n = gguf_scalar_bytes(type);
        CHECK(n > 0);
        body.str_bytes(key);
        body.u32(type);
        for (size_t i = 0; i < n; ++i) body.bytes.push_back(static_cast<uint8_t>((salt + i) & 0xffu));
        ++n_kv;
    }

    void kv_nonstring_array(uint32_t elem_type, uint64_t count, uint64_t salt = 7) {
        const size_t esz = gguf_scalar_bytes(elem_type);
        CHECK(esz > 0);
        const std::string key = "arr." + std::to_string(elem_type) + "." + std::to_string(n_kv);
        body.str_bytes(key);
        body.u32(9);
        body.u32(elem_type);
        body.u64(count);
        for (uint64_t i = 0; i < count * esz; ++i)
            body.bytes.push_back(static_cast<uint8_t>((salt + i * 13u) & 0xffu));
        ++n_kv;
    }

    void kv_string_array(std::string_view key, const std::vector<std::string>& values) {
        body.str_bytes(key);
        body.u32(9);
        body.u32(8);
        body.u64(static_cast<uint64_t>(values.size()));
        for (const std::string& s : values) body.str_bytes(s);
        ++n_kv;
    }

    std::vector<uint8_t> build() const {
        ByteWriter out;
        out.bytes.push_back('G');
        out.bytes.push_back('G');
        out.bytes.push_back('U');
        out.bytes.push_back('F');
        out.u32(version);
        out.u64(n_tensors);
        out.u64(n_kv);
        out.bytes.insert(out.bytes.end(), body.bytes.begin(), body.bytes.end());
        return out.bytes;
    }
};

b70::qwen35_hc::ThinkTailTokens scan_exact(const uint8_t* data, size_t size, int32_t vocab_size = 0) {
    return b70::qwen35_hc::scan_gguf_think_tail_tokens(data, size, vocab_size);
}

b70::qwen35_hc::ThinkTailTokens scan_vec(const std::vector<uint8_t>& v, int32_t vocab_size = 0) {
    if (v.empty()) return scan_exact(nullptr, 0, vocab_size);
    // Fresh exact-length heap block so ASan catches any read even 1 byte past size.
    auto mem = std::make_unique<uint8_t[]>(v.size());
    std::memcpy(mem.get(), v.data(), v.size());
    return scan_exact(mem.get(), v.size(), vocab_size);
}

void write_u64_le(std::vector<uint8_t>& b, size_t offset, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[offset + static_cast<size_t>(i)] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

void write_u32_le(std::vector<uint8_t>& b, size_t offset, uint32_t v) {
    for (int i = 0; i < 4; ++i) b[offset + static_cast<size_t>(i)] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

const std::string kThinkOpenStr = "<think>";
const std::string kThinkCloseStr = "</think>";
const std::string kGpt2Nl = "\xC4\x8A";
const std::string kGpt2Nl2 = "\xC4\x8A\xC4\x8A";
const std::string kByteNl = "<0x0A>";

std::vector<uint8_t> make_compact_gpt2_gguf(uint32_t version, const std::vector<std::string>& vocab,
                                            bool rich_kv = true) {
    GgufImage g(version);
    g.kv_string("tokenizer.ggml.model", "gpt2");
    if (rich_kv) {
        for (uint32_t t = 0; t <= 12; ++t) {
            if (t == 8 || t == 9) continue;
            g.kv_scalar(t, 11 + t);
            g.kv_nonstring_array(t, 3, 100 + t);
        }
        g.kv_string_array("tokenizer.ggml.merges", {kThinkOpenStr, kThinkCloseStr, kGpt2Nl, kGpt2Nl2});
    }
    g.kv_string_array("tokenizer.ggml.tokens", vocab);
    return g.build();
}

// Full-size MiniCPM-o-like vocab so indices 198, 271, 248068, 248069 are real positions, with decoy raw
// newline tokens ("\n" at 500, "\n\n" at 501, "<0x0A>" at 502) that GPT-2 mode must pass over.
std::vector<uint8_t> make_minicpmo_gguf(uint32_t version, const std::string& model, bool include_model = true,
                                        bool model_last = false, bool include_raw_decoys = true) {
    std::vector<std::string> vocab(248070, "tok");
    vocab[198] = kGpt2Nl;
    vocab[271] = kGpt2Nl2;
    vocab[248068] = kThinkOpenStr;
    vocab[248069] = kThinkCloseStr;
    if (include_raw_decoys) {
        vocab[500] = "\n";
        vocab[501] = "\n\n";
        vocab[502] = kByteNl;
    }
    GgufImage g(version);
    if (include_model && !model_last) g.kv_string("tokenizer.ggml.model", model);
    g.kv_string_array("tokenizer.ggml.tokens", vocab);
    if (include_model && model_last) g.kv_string("tokenizer.ggml.model", model);
    return g.build();
}

// ---------------------------------------------------------------------------------------------
// 1. GGUF scanner tests
// ---------------------------------------------------------------------------------------------
void test_gguf_minicpmo55_real_ids_v2_v3() {
    for (uint32_t version : {2u, 3u}) {
        for (bool model_last : {false, true}) {
            const auto gpt2 = scan_vec(make_minicpmo_gguf(version, "gpt2", true, model_last));
            CHECK(same_tokens(gpt2, 248068, 248069, 198, 271));

            // Non-gpt2 models prefer raw newline over byte and over GPT-2 Ċ (and raw "\n\n" over ĊĊ).
            for (const std::string model : {std::string("llama"), std::string("qwen2")}) {
                const auto other = scan_vec(make_minicpmo_gguf(version, model, true, model_last));
                CHECK(same_tokens(other, 248068, 248069, 500, 501));
            }
            // Missing tokenizer.ggml.model also takes the non-gpt2 chain.
            const auto no_model = scan_vec(make_minicpmo_gguf(version, "", false, false));
            CHECK(same_tokens(no_model, 248068, 248069, 500, 501));

            // Non-gpt2 without raw newline: byte "<0x0A>" (502) comes before GPT-2 Ċ (198).
            std::vector<std::string> vocab(248070, "tok");
            vocab[198] = kGpt2Nl;
            vocab[271] = kGpt2Nl2;
            vocab[502] = kByteNl;
            vocab[248068] = kThinkOpenStr;
            vocab[248069] = kThinkCloseStr;
            GgufImage g(version);
            g.kv_string("tokenizer.ggml.model", "llama");
            g.kv_string_array("tokenizer.ggml.tokens", vocab);
            CHECK(same_tokens(scan_vec(g.build()), 248068, 248069, 502, 271));
        }
    }
    report_pass("gguf_v2_v3_minicpmo55_real_gpt2_ids_and_non_gpt2_preference");
}

void test_gguf_gpt2_preference_and_first_match_wins() {
    for (uint32_t version : {2u, 3u}) {
        for (bool model_last : {false, true}) {
            const std::vector<std::string> vocab = {
                "pad", kGpt2Nl2, "\n\n", kGpt2Nl, "\n", kByteNl,
                kThinkOpenStr, kThinkCloseStr, kGpt2Nl2, kThinkOpenStr, kThinkCloseStr, kGpt2Nl};
            GgufImage g(version);
            if (!model_last) g.kv_string("tokenizer.ggml.model", "gpt2");
            g.kv_string_array("tokenizer.ggml.tokens", vocab);
            if (model_last) g.kv_string("tokenizer.ggml.model", "gpt2");
            CHECK(same_tokens(scan_vec(g.build()), 6, 7, 3, 1));   // first index wins for all four

            // GPT-2 without ĊĊ falls back to raw double newline for newline2 while newline uses Ċ.
            GgufImage only_single_bpe(version);
            only_single_bpe.kv_string("tokenizer.ggml.model", "gpt2");
            only_single_bpe.kv_string_array("tokenizer.ggml.tokens",
                                            {"x", "\n\n", "\n", kGpt2Nl, kByteNl, kThinkOpenStr, kThinkCloseStr});
            CHECK(same_tokens(scan_vec(only_single_bpe.build()), 5, 6, 3, 1));

            // Non-gpt2: raw newline2 ("\n\n") preferred over GPT-2 ĊĊ, raw "\n" over "<0x0A>" and Ċ.
            GgufImage non_gpt2(version);
            non_gpt2.kv_string("tokenizer.ggml.model", "qwen3");
            non_gpt2.kv_string_array("tokenizer.ggml.tokens",
                                     {kGpt2Nl2, "\n\n", kGpt2Nl, kByteNl, "\n", kThinkOpenStr, kThinkCloseStr});
            CHECK(same_tokens(scan_vec(non_gpt2.build()), 5, 6, 4, 1));

            // Non-gpt2 without raw "\n": byte "<0x0A>" beats GPT-2 Ċ (raw/byte/gpt2 order).
            GgufImage non_gpt2_byte(version);
            non_gpt2_byte.kv_string("tokenizer.ggml.model", "llama");
            non_gpt2_byte.kv_string_array("tokenizer.ggml.tokens",
                                          {kGpt2Nl, kByteNl, kThinkOpenStr, kThinkCloseStr});
            CHECK(same_tokens(scan_vec(non_gpt2_byte.build()), 2, 3, 1, -1));

            // GPT-2 fallback order when Ċ is absent: raw "\n" before byte "<0x0A>".
            GgufImage gpt2_fallback(version);
            gpt2_fallback.kv_string("tokenizer.ggml.model", "gpt2");
            gpt2_fallback.kv_string_array("tokenizer.ggml.tokens",
                                          {kByteNl, "\n", "\n\n", kThinkOpenStr, kThinkCloseStr});
            CHECK(same_tokens(scan_vec(gpt2_fallback.build()), 3, 4, 1, 2));
        }
    }
    report_pass("gguf_gpt2_and_non_gpt2_preference_order_first_match_wins");
}

void test_gguf_vocab_size_clamping() {
    const auto mco_bytes = make_minicpmo_gguf(3, "gpt2", true, false, true);

    struct ClampCase {
        int32_t vocab_size;
        int32_t open;
        int32_t close;
        int32_t nl;
        int32_t nl2;
    };
    const ClampCase cases[] = {
        {198, -1, -1, -1, -1},          // all four special tokens sit at >= 198
        {199, -1, -1, 198, -1},         // only newline index 198 < 199
        {271, -1, -1, 198, -1},         // nl2 index 271 == vocab_size excluded
        {272, -1, -1, 198, 271},        // nl2 index 271 < 272 included
        {248068, -1, -1, 198, 271},     // open at index 248068 excluded at exact boundary
        {248069, 248068, -1, 198, 271}, // close 248069 excluded, open 248068 kept
        {248070, 248068, 248069, 198, 271},
        {0, 248068, 248069, 198, 271},  // 0 disables clamping
    };
    for (const ClampCase& c : cases) {
        const auto got = scan_vec(mco_bytes, c.vocab_size);
        CHECK(same_tokens(got, c.open, c.close, c.nl, c.nl2));
    }

    std::vector<std::string> big_vocab(1024, "pad");
    big_vocab[700] = kThinkOpenStr;
    big_vocab[701] = kThinkOpenStr;   // duplicate open beyond a 701 clamp
    big_vocab[999] = kThinkCloseStr;
    big_vocab[1000] = kGpt2Nl2;
    big_vocab[1023] = kGpt2Nl;
    const auto big_img = make_compact_gpt2_gguf(3, big_vocab, false);

    const auto unclamped = scan_vec(big_img, 0);
    CHECK(same_tokens(unclamped, 700, 999, 1023, 1000));
    const auto max_clamp = scan_vec(big_img, std::numeric_limits<int32_t>::max());
    CHECK(same_tokens(max_clamp, 700, 999, 1023, 1000));
    const auto at_1000 = scan_vec(big_img, 1000);
    CHECK(same_tokens(at_1000, 700, 999, -1, -1));   // nl2 at 1000 and nl at 1023 both >= 1000 excluded
    const auto at_1024 = scan_vec(big_img, 1024);
    CHECK(same_tokens(at_1024, 700, 999, 1023, 1000));
    const auto below_701 = scan_vec(big_img, 701);
    CHECK(same_tokens(below_701, 700, -1, -1, -1));
    report_pass("gguf_vocab_size_clamping_all_four_fields_and_zero_unclamped");
}

void test_gguf_skips_wire_types_and_non_vocab_strings() {
    GgufImage g(3);
    const uint32_t scalar_types[] = {0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12};
    for (uint32_t t : scalar_types) {
        g.kv_scalar(t, 3);
        g.kv_nonstring_array(t, 4, 9);
        g.kv_nonstring_array(t, 0, 0);
    }
    g.kv_string_array("tokenizer.ggml.merges",
                      {kThinkOpenStr, kThinkCloseStr, kGpt2Nl, "\n", kGpt2Nl2, "\n\n"});
    g.kv_string("tokenizer.chat_template", "<think> and two newlines");
    g.kv_string("tokenizer.ggml.model", "gpt2");
    // Vocab without any double-newline token: newline2 must stay -1 (not conflated with newline).
    g.kv_string_array("tokenizer.ggml.tokens", {"a", kGpt2Nl, kThinkOpenStr, kThinkCloseStr});
    for (uint32_t t : scalar_types) {
        g.kv_nonstring_array(t, 5, 21);
        g.kv_scalar(t, 37);
    }
    const auto got_v3 = scan_vec(g.build());
    CHECK(same_tokens(got_v3, 2, 3, 1, -1));

    g.version = 2;
    const auto got_v2 = scan_vec(g.build());
    CHECK(same_tokens(got_v2, 2, 3, 1, -1));

    GgufImage g2(3);
    g2.kv_string_array("tokenizer.ggml.merges", {});
    g2.kv_string("tokenizer.ggml.model", "gpt2");
    g2.kv_string_array("tokenizer.ggml.tokens", {"\n\n", kThinkOpenStr, kGpt2Nl2, kThinkCloseStr, kGpt2Nl, "\n"});
    const auto got_all4 = scan_vec(g2.build());
    CHECK(same_tokens(got_all4, 1, 3, 4, 2));   // Ċ at 4 (not raw "\n" at 5), ĊĊ at 2 (not raw "\n\n" at 0)
    report_pass("gguf_skips_all_wire_types_non_vocab_strings_and_missing_nl2");
}

void test_gguf_malformed_fail_closed() {
    CHECK(is_none(scan_exact(nullptr, 0)));
    CHECK(is_none(scan_exact(nullptr, 4096)));
    const uint8_t tiny[24] = {};
    CHECK(is_none(scan_exact(tiny, sizeof(tiny))));
    CHECK(is_none(scan_exact(tiny, 23)));

    const std::vector<std::string> toks = {"a", kGpt2Nl, kGpt2Nl2, kThinkOpenStr, kThinkCloseStr};
    const auto valid_small = make_compact_gpt2_gguf(3, toks, true);
    CHECK(same_tokens(scan_vec(valid_small), 3, 4, 1, 2));

    // Every strict prefix of a rich compact header fails closed (never a partial result).
    for (size_t len = 0; len < valid_small.size(); ++len) {
        auto mem = std::make_unique<uint8_t[]>(len ? len : 1);
        if (len) std::memcpy(mem.get(), valid_small.data(), len);
        const auto got = scan_exact(mem.get(), len);
        CHECK(is_none(got));
    }

    // Boundary prefixes on the multi-megabyte MiniCPM-o image without O(N^2) copying.
    const auto mco_img = make_minicpmo_gguf(3, "gpt2", true, false, true);
    for (size_t len = 0; len < 64; ++len) {
        auto mem = std::make_unique<uint8_t[]>(len ? len : 1);
        if (len) std::memcpy(mem.get(), mco_img.data(), len);
        CHECK(is_none(scan_exact(mem.get(), len)));
    }
    for (size_t back = 1; back <= 64; ++back) {
        const size_t len = mco_img.size() - back;
        auto mem = std::make_unique<uint8_t[]>(len);
        std::memcpy(mem.get(), mco_img.data(), len);
        CHECK(is_none(scan_exact(mem.get(), len)));
    }

    // Bad magic and unsupported versions 0, 1, 4, 99, UINT32_MAX.
    {
        auto b = valid_small;
        b[0] = 'X';
        CHECK(is_none(scan_vec(b)));
        b = valid_small;
        b[3] = ' ';
        CHECK(is_none(scan_vec(b)));
        for (uint32_t v : {0u, 1u, 4u, 99u, 0xffffffffu}) {
            auto ver = valid_small;
            write_u32_le(ver, 4, v);
            CHECK(is_none(scan_vec(ver)));
        }
    }

    // Excessive n_tensors (> size/16 or UINT64_MAX) and excessive n_kv (> remaining()/13 or UINT64_MAX).
    {
        auto b = valid_small;
        write_u64_le(b, 8, static_cast<uint64_t>(b.size() / 16u) + 1u);
        CHECK(is_none(scan_vec(b)));
        b = valid_small;
        write_u64_le(b, 8, std::numeric_limits<uint64_t>::max());
        CHECK(is_none(scan_vec(b)));
        b = valid_small;
        write_u64_le(b, 16, std::numeric_limits<uint64_t>::max());
        CHECK(is_none(scan_vec(b)));

        GgufImage g;
        g.kv_scalar(0);
        g.n_kv = 100;
        CHECK(is_none(scan_vec(g.build())));

        // Exact 13-byte minimal KV (empty key + uint8 type + 1 value byte): n_kv = 2 exceeds 13/13 = 1.
        g = GgufImage(2);
        g.body.u64(0);
        g.body.u32(0);
        g.body.bytes.push_back(0);
        g.n_kv = 2;
        CHECK(is_none(scan_vec(g.build())));

        // Same 13-byte KV followed by a valid vocab array with n_kv = 2 parses cleanly.
        GgufImage ok13(2);
        ok13.body.u64(0);
        ok13.body.u32(0);
        ok13.body.bytes.push_back(0);
        ok13.kv_string_array("tokenizer.ggml.tokens", toks);
        ok13.n_kv = 2;
        const auto got2 = scan_vec(ok13.build());
        CHECK(same_tokens(got2, 3, 4, 1, 2));
    }
}

void test_gguf_truncated_and_overflow_lengths_fail_closed() {
    // Truncated KV headers: 12 trailing bytes, partial uint32 type field, partial array count field.
    GgufImage g12;
    g12.n_kv = 1;
    for (int i = 0; i < 12; ++i) g12.body.bytes.push_back(0);
    CHECK(is_none(scan_vec(g12.build())));

    GgufImage gtype;   // 2-byte key + uint64 (type 12) but only 3 value bytes: remaining()=17 >= 13 passes n_kv gate
    gtype.body.u64(2);
    gtype.body.bytes.push_back('a');
    gtype.body.bytes.push_back('b');
    gtype.body.u32(12);
    for (int i = 0; i < 3; ++i) gtype.body.bytes.push_back(0);
    gtype.n_kv = 1;
    CHECK(is_none(scan_vec(gtype.build())));

    GgufImage gval_len;   // 1-char key + string type (8) but only 4 of 8 bytes of value length present (17 bytes total)
    gval_len.body.u64(1);
    gval_len.body.bytes.push_back('v');
    gval_len.body.u32(8);
    for (int i = 0; i < 4; ++i) gval_len.body.bytes.push_back(1);
    gval_len.n_kv = 1;
    CHECK(is_none(scan_vec(gval_len.build())));

    GgufImage garr;   // empty key + array type (9) with only 3 bytes of elem_type: remaining()=15 >= 13 passes n_kv gate
    garr.body.u64(0);
    garr.body.u32(9);
    for (int i = 0; i < 3; ++i) garr.body.bytes.push_back(8);
    garr.n_kv = 1;
    CHECK(is_none(scan_vec(garr.build())));

    // Key length overrun (100 claimed, only 16 payload bytes present).
    GgufImage gkey;
    gkey.body.u64(100);
    for (int i = 0; i < 16; ++i) gkey.body.bytes.push_back('k');
    gkey.n_kv = 1;
    CHECK(is_none(scan_vec(gkey.build())));

    // Valid model KV first, then a second KV whose string value length overruns the buffer.
    GgufImage gval;
    gval.kv_string("tokenizer.ggml.model", "gpt2");
    gval.n_kv = 2;
    gval.body.str_bytes("tokenizer.ggml.chat_template");
    gval.body.u32(8);
    gval.body.u64(5000);
    for (int i = 0; i < 32; ++i) gval.body.bytes.push_back('x');
    CHECK(is_none(scan_vec(gval.build())));

    // Token array whose 3rd element string length overruns: never return partial (open, close) matches.
    GgufImage gtok;
    gtok.kv_string("tokenizer.ggml.model", "gpt2");
    gtok.body.str_bytes("tokenizer.ggml.tokens");
    gtok.body.u32(9);
    gtok.body.u32(8);
    gtok.body.u64(3);
    gtok.body.str_bytes(kThinkOpenStr);
    gtok.body.str_bytes(kThinkCloseStr);
    gtok.body.u64(500);
    for (int i = 0; i < 4; ++i) gtok.body.bytes.push_back('x');
    gtok.n_kv = 2;
    CHECK(is_none(scan_vec(gtok.build())));

    // uint64 overflow lengths (UINT64_MAX or near-max) in every string/count position.
    const uint64_t big_lens[] = {std::numeric_limits<uint64_t>::max(),
                                 std::numeric_limits<uint64_t>::max() - 7};
    for (uint64_t big : big_lens) {
        GgufImage gk;
        gk.body.u64(big);
        for (int i = 0; i < 24; ++i) gk.body.bytes.push_back('z');
        gk.n_kv = 1;
        CHECK(is_none(scan_vec(gk.build())));

        GgufImage gv;
        gv.body.str_bytes("huge.key");
        gv.body.u32(8);
        gv.body.u64(big);
        for (int i = 0; i < 16; ++i) gv.body.bytes.push_back('x');
        gv.n_kv = 1;
        CHECK(is_none(scan_vec(gv.build())));

        GgufImage ge;
        ge.body.str_bytes("tokenizer.ggml.tokens");
        ge.body.u32(9);
        ge.body.u32(8);
        ge.body.u64(2);
        ge.body.str_bytes("ok");
        ge.body.u64(big);
        for (int i = 0; i < 8; ++i) ge.body.bytes.push_back(0);
        ge.n_kv = 1;
        CHECK(is_none(scan_vec(ge.build())));

        for (uint32_t elem : {0u, 2u, 4u, 8u, 12u}) {
            GgufImage ga;
            ga.body.str_bytes("arr");
            ga.body.u32(9);
            ga.body.u32(elem);
            ga.body.u64(big);
            for (int i = 0; i < 16; ++i) ga.body.bytes.push_back(0);
            ga.n_kv = 1;
            CHECK(is_none(scan_vec(ga.build())));
        }
    }
    report_pass("gguf_truncated_kv_strings_and_uint64_overflow_fail_closed");
}

void test_gguf_nested_unknown_and_duplicate_keys_fail_closed() {
    // Nested arrays (elem_type == 9, count 0 and count 1) are rejected even with 0 elements.
    for (uint64_t count : {uint64_t(0), uint64_t(1)}) {
        GgufImage g;
        g.body.str_bytes("nested");
        g.body.u32(9);
        g.body.u32(9);
        g.body.u64(count);
        for (int i = 0; i < 16; ++i) g.body.bytes.push_back(0);
        g.n_kv = 1;
        CHECK(is_none(scan_vec(g.build())));
    }

    // Unknown wire types in scalar or array position (also nested inside non-vocab arrays after tokens).
    for (uint32_t bad_type : {13u, 14u, 77u, 0xffffffffu}) {
        GgufImage gs;
        gs.body.str_bytes("k");
        gs.body.u32(bad_type);
        for (int i = 0; i < 16; ++i) gs.body.bytes.push_back(0);
        gs.n_kv = 1;
        CHECK(is_none(scan_vec(gs.build())));

        GgufImage ga;
        ga.body.str_bytes("arr");
        ga.body.u32(9);
        ga.body.u32(bad_type);
        ga.body.u64(0);
        for (int i = 0; i < 16; ++i) ga.body.bytes.push_back(0);
        ga.n_kv = 1;
        CHECK(is_none(scan_vec(ga.build())));

        GgufImage after;
        after.kv_string("tokenizer.ggml.model", "gpt2");
        after.kv_string_array("tokenizer.ggml.tokens", {kThinkOpenStr, kThinkCloseStr, kGpt2Nl, kGpt2Nl2});
        after.body.str_bytes("late.unknown.array");
        after.body.u32(9);
        after.body.u32(bad_type);
        after.body.u64(0);
        after.body.u64(0);   // extra padding so n_kv bounds check is satisfied and type check must fire
        after.n_kv = 3;
        CHECK(is_none(scan_vec(after.build())));
    }

    const std::vector<std::string> toks = {kThinkOpenStr, kThinkCloseStr, kGpt2Nl, kGpt2Nl2};
    // Duplicate model (identical value too) and duplicate tokens (even empty second array).
    {
        GgufImage g;
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string_array("tokenizer.ggml.tokens", toks);
        CHECK(is_none(scan_vec(g.build())));
    }
    {
        GgufImage g;
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string("tokenizer.ggml.model", "llama");
        g.kv_string_array("tokenizer.ggml.tokens", toks);
        CHECK(is_none(scan_vec(g.build())));
    }
    {
        GgufImage g;
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string_array("tokenizer.ggml.tokens", toks);
        g.kv_string_array("tokenizer.ggml.tokens", std::vector<std::string>{});
        CHECK(is_none(scan_vec(g.build())));
    }
    {
        GgufImage g;
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string_array("tokenizer.ggml.tokens", toks);
        g.kv_string("tokenizer.ggml.model", "gpt2");   // duplicate model AFTER tokens must still fail closed
        CHECK(is_none(scan_vec(g.build())));
    }
    report_pass("gguf_nested_unknown_wire_types_and_duplicate_keys_fail_closed");
}

// ---------------------------------------------------------------------------------------------
// 2 & 3. detect_transient_think_tail
// ---------------------------------------------------------------------------------------------
std::vector<std::vector<int32_t>> all_positive_patterns() {
    return {
        {kGenericOpen, kGenericNl, kGenericNl, kGenericClose, kGenericNl, kGenericNl},
        {kGenericOpen, kGenericNl2, kGenericClose, kGenericNl, kGenericNl},
        {kGenericOpen, kGenericNl, kGenericNl, kGenericClose, kGenericNl2},
        {kGenericOpen, kGenericNl, kGenericClose, kGenericNl, kGenericNl},
        {kGenericOpen, kGenericNl, kGenericNl, kGenericClose, kGenericNl},
        {kGenericOpen, kGenericNl2, kGenericClose, kGenericNl2},
        {kGenericOpen, kGenericNl, kGenericClose, kGenericNl2},
        {kGenericOpen, kGenericNl2, kGenericClose, kGenericNl},
        {kGenericOpen, kGenericNl, kGenericClose, kGenericNl},
        {kGenericOpen, kGenericClose, kGenericNl, kGenericNl},
        {kGenericOpen, kGenericClose, kGenericNl2},
        {kGenericOpen, kGenericClose, kGenericNl},
        {kGenericOpen, kGenericNl, kGenericNl},
        {kGenericOpen, kGenericClose},
        {kGenericOpen, kGenericNl2},
        {kGenericOpen, kGenericNl},
        {kGenericOpen},
    };
}

std::vector<int32_t> remap_to_mco(const std::vector<int32_t>& pat) {
    std::vector<int32_t> out;
    for (int32_t t : pat) {
        if (t == kGenericOpen) out.push_back(kMcoThinkOpen);
        else if (t == kGenericClose) out.push_back(kMcoThinkClose);
        else if (t == kGenericNl) out.push_back(kMcoNewline);
        else if (t == kGenericNl2) out.push_back(kMcoNewline2);
        else out.push_back(t);
    }
    return out;
}

void test_detect_all_17_positive_patterns() {
    const auto patterns = all_positive_patterns();
    CHECK(patterns.size() == 17);

    for (const auto& pat : patterns) {
        const size_t len = pat.size();
        CHECK(len >= 1 && len <= 6);

        // 1) Exact-size heap allocation (ASan catches any read before index 0 or past n).
        auto heap = std::make_unique<int32_t[]>(len);
        std::memcpy(heap.get(), pat.data(), len * sizeof(int32_t));
        CHECK(b70::qwen35_hc::detect_transient_think_tail(heap.get(), len, kGenericTT) == len);

        // 2) Embedded after a non-think prefix of unrelated tokens (not starting or ending in think/newline).
        std::vector<int32_t> embedded = {9001, 9002, 9003, 9004, 9005};
        embedded.insert(embedded.end(), pat.begin(), pat.end());
        CHECK(b70::qwen35_hc::detect_transient_think_tail(embedded.data(), embedded.size(), kGenericTT) == len);

        // 3) Exact n with trailing garbage after the pattern: must only match at the very end.
        std::vector<int32_t> trailing = pat;
        trailing.push_back(7777);   // last token is neither open, close, nl nor nl2
        CHECK(b70::qwen35_hc::detect_transient_think_tail(trailing.data(), trailing.size(), kGenericTT) == 0);

        // 4) Same 17 patterns under real MiniCPM-o IDs.
        const auto mco_pat = remap_to_mco(pat);
        CHECK(b70::qwen35_hc::detect_transient_think_tail(mco_pat.data(), mco_pat.size(), kMcoTT) == len);
    }
    report_pass("detect_all_17_positive_patterns_generic_and_minicpmo_ids");
}

void test_detect_exact_minicpmo_prompt_tails() {
    // Real MiniCPM-o generation-prompt suffixes from the tokenizer template:
    // thinking=False ends with [198, 248045, 74455, 198, <think>, 271, </think>, 271] -> tail 4 (nl2/nl2 pair).
    std::vector<int32_t> p_off(80, 3100);
    const int32_t suffix_off[] = {198, 248045, 74455, 198, 248068, 271, 248069, 271};
    p_off.insert(p_off.end(), std::begin(suffix_off), std::end(suffix_off));
    CHECK(b70::qwen35_hc::detect_transient_think_tail(p_off.data(), p_off.size(), kMcoTT) == 4);
    CHECK(b70::qwen35_hc::derive_think_cut(p_off.data(), p_off.size(), kMcoTT, 16) == p_off.size() - 4);

    // thinking=True ends with [271, 248046, 198, 248045, 74455, 198, <think>, 198] -> tail 2 ([open, nl]).
    std::vector<int32_t> p_on(80, 3100);
    const int32_t suffix_on[] = {271, 248046, 198, 248045, 74455, 198, 248068, 198};
    p_on.insert(p_on.end(), std::begin(suffix_on), std::end(suffix_on));
    CHECK(b70::qwen35_hc::detect_transient_think_tail(p_on.data(), p_on.size(), kMcoTT) == 2);
    CHECK(b70::qwen35_hc::derive_think_cut(p_on.data(), p_on.size(), kMcoTT, 16) == p_on.size() - 2);

    // Prompt consisting ONLY of the tail has n == tail -> derive_think_cut returns 0 even at min_tokens=0.
    const int32_t just_off[] = {248068, 271, 248069, 271};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(just_off, 4, kMcoTT) == 4);
    CHECK(b70::qwen35_hc::derive_think_cut(just_off, 4, kMcoTT, 0) == 0);
    CHECK(b70::qwen35_hc::derive_think_cut(just_off, 4, kMcoTT, 1) == 0);
    report_pass("detect_and_cut_exact_minicpmo_thinking_on_off_prompt_tails");
}

void test_detect_negative_cases() {
    const int32_t dummy[] = {kGenericOpen, kGenericClose, kGenericNl};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nullptr, 0, kGenericTT) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nullptr, 3, kGenericTT) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(dummy, 0, kGenericTT) == 0);
    const b70::qwen35_hc::ThinkTailTokens default_tt{};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(dummy, 3, default_tt) == 0);

    // open = -1 disables every pattern: verify across all 17 positive token sequences.
    const b70::qwen35_hc::ThinkTailTokens no_open{-1, kGenericClose, kGenericNl, kGenericNl2};
    for (const auto& pat : all_positive_patterns()) {
        const size_t got = b70::qwen35_hc::detect_transient_think_tail(pat.data(), pat.size(), no_open);
        CHECK(got == 0);
    }

    const std::vector<std::vector<int32_t>> negatives = {
        {kGenericClose, kGenericNl, kGenericNl},                    // standalone </think>\n\n
        {kGenericClose, kGenericNl2},                               // </think> + double newline
        {kGenericClose},                                            // bare close
        {kGenericNl, kGenericNl},                                   // trailing \n\n without <think>
        {kGenericNl2},                                              // trailing nl2 alone
        {5555, kGenericNl, kGenericNl, kGenericNl},                 // body + trailing newlines only
        {kGenericOpen, kGenericClose, kGenericClose},               // double close
        {kGenericOpen, kGenericClose, kGenericClose, kGenericNl},   // close, close, nl
        {kGenericOpen, kGenericClose, kGenericNl, kGenericClose},   // trailing close
        {kGenericOpen, 5555, kGenericClose, kGenericNl, kGenericNl},   // non-empty <think>foo</think>\n\n
        {kGenericOpen, 5555, kGenericClose, kGenericNl2},              // non-empty <think>foo</think>\n\n (nl2)
        {kGenericOpen, 5555, kGenericClose},                        // non-empty <think>foo</think>
        {kGenericOpen, 5555},                                       // <think>foo (word right after open)
        {kGenericOpen, kGenericClose, 5555},                        // <think></think>foo
        {kGenericClose, kGenericOpen, 5555},                        // wrong trailing token after think-like pair
    };
    for (const auto& seq : negatives) {
        const size_t got = b70::qwen35_hc::detect_transient_think_tail(seq.data(), seq.size(), kGenericTT);
        CHECK(got == 0);
        const auto mco_seq = remap_to_mco(seq);
        const size_t got_mco = b70::qwen35_hc::detect_transient_think_tail(mco_seq.data(), mco_seq.size(), kMcoTT);
        CHECK(got_mco == 0);
    }
    report_pass("detect_negative_think_foo_double_close_standalone_and_plain_tails");
}

void test_detect_missing_optional_ids_and_sentinel_guards() {
    // newline2 = -1 disables all nl2 patterns; pure-nl patterns still match.
    const b70::qwen35_hc::ThinkTailTokens no_nl2{kGenericOpen, kGenericClose, kGenericNl, -1};
    const std::vector<int32_t> s4_a{kGenericOpen, kGenericNl2, kGenericClose, kGenericNl2};
    const std::vector<int32_t> s3_a{kGenericOpen, kGenericClose, kGenericNl2};
    const std::vector<int32_t> s2_a{kGenericOpen, kGenericNl2};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(s4_a.data(), s4_a.size(), no_nl2) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(s3_a.data(), s3_a.size(), no_nl2) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(s2_a.data(), s2_a.size(), no_nl2) == 0);

    const std::vector<int32_t> nl4{kGenericOpen, kGenericNl, kGenericClose, kGenericNl};
    const std::vector<int32_t> nl5{kGenericOpen, kGenericNl, kGenericNl, kGenericClose, kGenericNl};
    const std::vector<int32_t> cnl3{kGenericOpen, kGenericClose, kGenericNl};
    const std::vector<int32_t> nlnl3{kGenericOpen, kGenericNl, kGenericNl};
    const std::vector<int32_t> onl2{kGenericOpen, kGenericNl};
    const std::vector<int32_t> oc2{kGenericOpen, kGenericClose};
    const std::vector<int32_t> o1{kGenericOpen};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nl4.data(), nl4.size(), no_nl2) == 4);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nl5.data(), nl5.size(), no_nl2) == 5);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(cnl3.data(), cnl3.size(), no_nl2) == 3);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nlnl3.data(), nlnl3.size(), no_nl2) == 3);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(onl2.data(), onl2.size(), no_nl2) == 2);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(oc2.data(), oc2.size(), no_nl2) == 2);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(o1.data(), o1.size(), no_nl2) == 1);

    // close = -1 disables all close-bearing patterns, leaving [O,N,N], [O,N2], [O,N], [O].
    const b70::qwen35_hc::ThinkTailTokens no_close{kGenericOpen, -1, kGenericNl, kGenericNl2};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(cnl3.data(), cnl3.size(), no_close) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nl4.data(), nl4.size(), no_close) == 0);
    const std::vector<int32_t> ocn2{kGenericOpen, kGenericClose, kGenericNl2};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(ocn2.data(), ocn2.size(), no_close) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(oc2.data(), oc2.size(), no_close) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nlnl3.data(), nlnl3.size(), no_close) == 3);
    const std::vector<int32_t> on2{kGenericOpen, kGenericNl2};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(on2.data(), on2.size(), no_close) == 2);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(onl2.data(), onl2.size(), no_close) == 2);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(o1.data(), o1.size(), no_close) == 1);

    // newline = -1 (with newline2 valid) leaves nl2 patterns plus [O,C] and [O].
    const b70::qwen35_hc::ThinkTailTokens no_nl{kGenericOpen, kGenericClose, -1, kGenericNl2};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(cnl3.data(), cnl3.size(), no_nl) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(nlnl3.data(), nlnl3.size(), no_nl) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(onl2.data(), onl2.size(), no_nl) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(s4_a.data(), s4_a.size(), no_nl) == 4);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(ocn2.data(), ocn2.size(), no_nl) == 3);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(on2.data(), on2.size(), no_nl) == 2);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(oc2.data(), oc2.size(), no_nl) == 2);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(o1.data(), o1.size(), no_nl) == 1);

    // Only open valid; and sentinel tokens equal to -1 in input must never alias missing IDs.
    const b70::qwen35_hc::ThinkTailTokens only_open{kGenericOpen, -1, -1, -1};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(o1.data(), 1, only_open) == 1);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(oc2.data(), 2, only_open) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(onl2.data(), 2, only_open) == 0);
    CHECK(b70::qwen35_hc::detect_transient_think_tail(on2.data(), 2, only_open) == 0);

    const b70::qwen35_hc::ThinkTailTokens all_neg_except_open_close_nl2{kGenericOpen, -1, -1, kGenericNl2};
    const int32_t neg_sentinel[] = {kGenericOpen, -1};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(neg_sentinel, 2, all_neg_except_open_close_nl2) == 0);
    const b70::qwen35_hc::ThinkTailTokens only_open_and_close{kGenericOpen, kGenericClose, -1, -1};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(neg_sentinel, 2, only_open_and_close) == 0);
    const int32_t neg_nl[] = {kGenericOpen, -1, -1};
    const b70::qwen35_hc::ThinkTailTokens no_nl_or_close{kGenericOpen, -1, -1, kGenericNl2};
    CHECK(b70::qwen35_hc::detect_transient_think_tail(neg_nl, 3, no_nl_or_close) == 0);
    report_pass("detect_missing_optional_ids_and_no_minus1_sentinel_matching");
}

// ---------------------------------------------------------------------------------------------
// 4. derive_think_cut and 5. next_prefill_chunk_len
// ---------------------------------------------------------------------------------------------
void test_derive_think_cut_boundaries() {
    const auto pats = all_positive_patterns();
    const std::vector<std::vector<int32_t>> tails = {pats[16], pats[5], pats[0], remap_to_mco(pats[5])};
    const b70::qwen35_hc::ThinkTailTokens tts[] = {kGenericTT, kGenericTT, kGenericTT, kMcoTT};
    const size_t min_tokens_vals[] = {0, 1, 16, 64};

    for (size_t ti = 0; ti < tails.size(); ++ti) {
        const auto& tail_seq = tails[ti];
        const b70::qwen35_hc::ThinkTailTokens& tt = tts[ti];
        const size_t tail = tail_seq.size();
        for (size_t min_tokens : min_tokens_vals) {
            auto make_prompt = [&](size_t len) {
                std::vector<int32_t> p(len, 4242);
                std::copy(tail_seq.begin(), tail_seq.end(), p.end() - static_cast<ptrdiff_t>(tail));
                return p;
            };
            {
                auto p = make_prompt(tail);
                CHECK(b70::qwen35_hc::derive_think_cut(p.data(), p.size(), tt, min_tokens) == 0);
            }
            if (min_tokens >= 1) {
                auto p_below = make_prompt(tail + min_tokens - 1);
                auto p_exact = make_prompt(tail + min_tokens);
                CHECK(b70::qwen35_hc::derive_think_cut(p_below.data(), p_below.size(), tt, min_tokens) == 0);
                CHECK(b70::qwen35_hc::derive_think_cut(p_exact.data(), p_exact.size(), tt, min_tokens) == min_tokens);
            }
            {
                auto p_above = make_prompt(tail + min_tokens + 5);
                CHECK(b70::qwen35_hc::derive_think_cut(p_above.data(), p_above.size(), tt, min_tokens) == min_tokens + 5);
            }
        }
        CHECK(b70::qwen35_hc::derive_think_cut(tail_seq.data(), tail, tt, 0) == 0);
        CHECK(b70::qwen35_hc::derive_think_cut(tail_seq.data(), tail, tt, 1) == 0);
    }

    const std::vector<int32_t> no_tail(128, 77);
    CHECK(b70::qwen35_hc::derive_think_cut(no_tail.data(), no_tail.size(), kMcoTT, 16) == 0);
    CHECK(b70::qwen35_hc::derive_think_cut(nullptr, 0, kGenericTT, 0) == 0);
    CHECK(b70::qwen35_hc::derive_think_cut(nullptr, 64, kGenericTT, 16) == 0);
    const int32_t tiny_tail[] = {1, 2, kGenericOpen};
    CHECK(b70::qwen35_hc::derive_think_cut(tiny_tail, 3, kGenericTT, std::numeric_limits<size_t>::max()) == 0);
    report_pass("derive_think_cut_min_tokens_and_n_eq_tail_boundaries");
}

void test_next_prefill_chunk_len_boundaries() {
    struct ChunkCase {
        size_t off;
        size_t n;
        size_t eff_chunk;
        size_t cut;
        size_t expected;
    };
    const ChunkCase cases[] = {
        {100, 500, 64, 130, 30},   // cut inside chunk -> clamp to cut - off
        {100, 500, 64, 101, 1},    // cut = off + 1
        {100, 500, 64, 164, 64},   // cut == off + eff_chunk -> full chunk lands on cut
        {100, 500, 64, 200, 64},   // cut after chunk -> full chunk
        {100, 500, 64, 100, 64},   // cut == off -> normal chunk
        {100, 500, 64, 40, 64},    // cut < off -> normal chunk
        {100, 500, 64, 0, 64},     // cut == 0 -> no cut
        {480, 500, 64, 0, 20},     // clamp at prompt end
        {480, 500, 64, 490, 10},   // clamped step still clamps to cut
        {480, 500, 64, 480, 20},   // cut == off at end of prompt
        {500, 500, 64, 0, 0},      // off == n
        {500, 500, 64, 520, 0},    // off == n even if cut > off
        {600, 500, 64, 620, 0},    // off > n
        {100, 500, 0, 130, 0},     // eff_chunk == 0 with cut inside
        {100, 500, 0, 0, 0},       // eff_chunk == 0
        {0, 10, 100, 4, 4},        // short prompt with cut inside first chunk
        {0, 10, 4, 4, 4},          // eff_chunk smaller than n, lands on cut
        {SIZE_MAX - 5, SIZE_MAX, 256, SIZE_MAX - 2, 3},
        {SIZE_MAX - 10, SIZE_MAX, SIZE_MAX, SIZE_MAX - 5, 5},
    };
    for (const ChunkCase& c : cases) {
        const size_t got = b70::qwen35_hc::next_prefill_chunk_len(c.off, c.n, c.eff_chunk, c.cut);
        CHECK(got == c.expected);
    }

    // Walk a full prompt: chunking must hit cut exactly and never step across it while off < cut.
    for (size_t chunk_sz : {size_t(1), size_t(7), size_t(64), size_t(256)}) {
        const size_t n = 605, cut = 131;
        size_t off = 0;
        bool hit_cut = false;
        while (off < n) {
            const size_t step = b70::qwen35_hc::next_prefill_chunk_len(off, n, chunk_sz, cut);
            CHECK(step > 0 && off + step <= n);
            if (off < cut) CHECK(off + step <= cut);
            off += step;
            if (off == cut) hit_cut = true;
        }
        CHECK(off == n && hit_cut);
    }
    report_pass("next_prefill_chunk_len_cut_inside_at_after_and_overflow_edges");
}

// ---------------------------------------------------------------------------------------------
// 6. Production-faithful CPU mock of Qwen35Graph's host-cache think-tail flow (issues #811, #817, #817 c1).
// Mirrors lfm3_graph.hpp lfm3_prefill / finish_request (which use hc_glue::save_snapshot / restore_snapshot)
// over the real b70::HostPrefixCache and b70::qwen35_hc helpers. Single-threaded per instance by contract.
// ---------------------------------------------------------------------------------------------
using b70::HostCacheEntry;
using b70::HostCacheKey;
using b70::HostPrefixCache;

struct PrefillCacheStats {
    double restore_ms = 0;
    double keep_ms = 0;
    size_t restored = 0;
    size_t evaluated = 0;
};

struct MockGraphHostCache {
    HostPrefixCache cache;
    bool hist_ok = true;
    std::vector<int32_t> hist;
    PrefillCacheStats last{};
    size_t last_prompt_snapshot_len = 0;

    bool active(int wide_slots) const noexcept { return wide_slots == 1 && cache.enabled(); }
    void on_reset() noexcept {
        hist.clear();
        hist_ok = true;
        last_prompt_snapshot_len = 0;
    }
    void on_tokens(int wide_slots, const int32_t* t, int M) {
        if (!active(wide_slots) || !hist_ok) return;
        hist.insert(hist.end(), t, t + M);
    }
};

struct MockQueue {
    void wait() {}
};

void restore_entry_into_graph(class MockQwen35Graph& g, const HostCacheEntry& entry);

struct MockQwen35Graph {
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr size_t kConvChannels = 32;

    MockGraphHostCache hc;
    int max_ctx = 131072;
    int vocab_size = kVocabSize;
    HostCacheKey key{};
    b70::qwen35_hc::ThinkTailTokens think_tail_tokens_{kMcoTT};
    size_t last_cut_len_ = 0;
    bool enable_pre_think_cut = true;
    bool protect_cut_prefix = true;             // negative-control knob for #811/#817 protection
    bool skip_cut_residency_check = false;      // negative-control knob for #817 c1 residency check
    bool sampling_flag = false;
    bool json_flag = false;
    bool cancel_all_ = false;
    int cancel_trigger_pos_ = -1;
    bool cancel_on_restore_ = false;
    bool cancel_on_save_ = false;
    int cancel_on_save_pos_ = -1;
    int throw_at_chunk_ = -1;
    bool throw_on_save_ = false;
    int throw_on_save_pos_ = -1;
    bool last_prefill_cancelled_ = false;
    bool last_req_cancelled_ = false;
    bool in_prefill_ = false;
    int prefill_future_tokens_ = 0;
    int cur_pos_ = 0;
    size_t kv_bytes_per_tok_ = 64;
    double finish_keep_ms_ = 0.0;
    size_t last_finish_prot_len_ = SIZE_MAX;

    std::vector<float> conv_state_;
    std::vector<float> decay_;
    std::vector<float> weight_;
    std::vector<uint8_t> kv_blob_;
    MockQueue queue_;

    size_t chunk_calls = 0;
    size_t cut_save_calls = 0;
    size_t saves_attempted = 0;
    size_t saves_succeeded = 0;
    size_t d2h_bytes_copied = 0;

    MockQwen35Graph(bool enabled, size_t max_bytes, size_t min_tokens = 16)
        : conv_state_(kConvChannels, 0.0f), decay_(kConvChannels), weight_(kConvChannels) {
        hc.cache.configure(enabled, max_bytes, min_tokens);
        key.quality_mode = 0;
        key.q8_kv = false;
        for (size_t c = 0; c < kConvChannels; ++c) {
            decay_[c] = 0.5f + 0.01f * static_cast<float>(c % 32);
            weight_[c] = 0.125f + 0.002f * static_cast<float>(c);
        }
    }

    uint64_t conv_hash() const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        const auto* p = reinterpret_cast<const uint8_t*>(conv_state_.data());
        for (size_t i = 0; i < conv_state_.size() * sizeof(float); ++i) {
            h ^= uint64_t(p[i]);
            h *= 0x100000001b3ull;
        }
        return h;
    }

    int32_t predict_next() const noexcept {
        const uint64_t slot = conv_hash() % 50000u;
        if (json_flag) return static_cast<int32_t>(120000u + slot);
        if (sampling_flag) return static_cast<int32_t>(60000u + slot);
        return static_cast<int32_t>(1000u + slot);
    }

    size_t snap_bytes(size_t pos) const noexcept {
        return conv_state_.size() * sizeof(float) + pos * kv_bytes_per_tok_;
    }

    bool cancel_requested() const noexcept {
        return cancel_all_ || (cancel_trigger_pos_ >= 0 && cur_pos_ >= cancel_trigger_pos_);
    }
    void set_last_prefill_cancelled(bool v) noexcept { last_prefill_cancelled_ = v; }
    bool last_prefill_cancelled() const noexcept { return last_prefill_cancelled_; }
    void set_last_req_cancelled(bool v) noexcept { last_req_cancelled_ = v; }
    bool last_req_cancelled() const noexcept { return last_req_cancelled_; }
    void set_prefill_future_tokens(int v) noexcept { prefill_future_tokens_ = v; }
    bool sampling_active() const noexcept { return sampling_flag; }
    bool json_active() const noexcept { return json_flag; }
    int current_pos() const noexcept { return cur_pos_; }
    int hc_max_ctx() const noexcept { return max_ctx; }
    HostCacheKey hc_key() const noexcept { return key; }

    void reset() {
        cur_pos_ = 0;
        last_cut_len_ = 0;
        last_finish_prot_len_ = SIZE_MAX;
        last_prefill_cancelled_ = false;
        hc.on_reset();
        hc.last = {};
        std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
        kv_blob_.clear();
        in_prefill_ = false;
        prefill_future_tokens_ = 0;
    }

    template <class Fn>
    size_t hc_visit(int /*r*/, int pos, Fn&& fn) {
        size_t off = 0;
        fn(static_cast<void*>(conv_state_.data()), off, conv_state_.size() * sizeof(float), false);
        off += conv_state_.size() * sizeof(float);
        const size_t kv_bytes = static_cast<size_t>(pos) * kv_bytes_per_tok_;
        if (kv_bytes > 0) {
            CHECK(kv_blob_.size() >= kv_bytes);
            fn(static_cast<void*>(kv_blob_.data()), off, kv_bytes, false);
            off += kv_bytes;
        }
        return off;
    }

    void hc_copy(bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes) {
        if (to_dev) {
            std::memcpy(dev_ptr, host_ptr, bytes);
        } else {
            std::memcpy(host_ptr, dev_ptr, bytes);
            d2h_bytes_copied += bytes;
        }
    }

    void hc_before_restore(int pos) {
        cur_pos_ = 0;
        kv_blob_.assign(static_cast<size_t>(pos) * kv_bytes_per_tok_, uint8_t(0));
    }
    void hc_after_restore(int pos) { cur_pos_ = pos; }

    void commit_tokens(const int32_t* tokens, int n) {
        const size_t old_pos = static_cast<size_t>(cur_pos_);
        cur_pos_ += n;
        hc.on_tokens(1, tokens, n);
        kv_blob_.resize(static_cast<size_t>(cur_pos_) * kv_bytes_per_tok_);
        for (int i = 0; i < n; ++i) {
            const size_t row = old_pos + static_cast<size_t>(i);
            const uint32_t t = static_cast<uint32_t>(tokens[i]);
            for (size_t b = 0; b < kv_bytes_per_tok_; ++b) {
                kv_blob_[row * kv_bytes_per_tok_ + b] =
                    static_cast<uint8_t>(((t >> (b % 24u)) ^ (b * 131u) ^ (row * 17u)) & 0xffu);
            }
        }
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) {
        if (!tokens || M <= 0 || M > MAX_PREFILL_CHUNK) throw std::invalid_argument("Invalid Qwen35 chunk size");
        if (M > max_ctx - cur_pos_) throw std::out_of_range("Qwen35 context limit exceeded");
        if (throw_at_chunk_ >= 0 && static_cast<int>(chunk_calls) == throw_at_chunk_) {
            throw std::runtime_error("injected forward_chunk failure");
        }
        ++chunk_calls;
        for (int i = 0; i < M; ++i) {
            const uint32_t t = static_cast<uint32_t>(tokens[i]);
            const float x = static_cast<float>((t * 2654435761u) % 1021u) * 0.015625f;
            for (size_t c = 0; c < kConvChannels; ++c)
                conv_state_[c] = conv_state_[c] * decay_[c] + x * weight_[c];
        }
        commit_tokens(tokens, M);
        return compute_logits ? predict_next() : -1;
    }

    bool save_snapshot_now(int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {
        if (already_present) *already_present = false;
        ++saves_attempted;
        if (throw_on_save_ && (throw_on_save_pos_ < 0 || current_pos() == throw_on_save_pos_))
            throw std::runtime_error("injected save failure");
        if (cancel_on_save_ && (cancel_on_save_pos_ < 0 || current_pos() == cancel_on_save_pos_))
            cancel_all_ = true;
        if (last_req_cancelled()) return false;
        if (!hc.active(1) || !hc.hist_ok) return false;
        const int pos = current_pos();
        if (pos <= 0 || pos > max_ctx || static_cast<size_t>(pos) < hc.cache.min_tokens()) return false;
        if (hc.hist.size() != static_cast<size_t>(pos)) return false;
        const HostCacheKey k = hc_key();
        size_t total = 0;
        HostCacheEntry entry;
        const size_t ov_before = hc.cache.skips_oversize();
        const size_t pr_before = hc.cache.skips_protected();
        total = hc_visit(0, pos, [](void*, size_t, size_t, bool) noexcept {});
        if (!hc.cache.prepare_slot(k, hc.hist.data(), hc.hist.size(), total, next_tok, protected_prefix_len)) {
            if (already_present && total > 0 && hc.cache.skips_oversize() == ov_before &&
                hc.cache.skips_protected() == pr_before) {
                *already_present = true;
            }
            return false;
        }
        entry.key = k;
        entry.tokens = hc.hist;
        entry.next_tok = next_tok;
        entry.rank_blobs.resize(1);
        entry.rank_blobs[0].resize(total);
        uint8_t* base = entry.rank_blobs[0].data();
        const size_t got = hc_visit(0, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool /*vmm*/) {
            hc_copy(/*to_dev=*/false, dev_ptr, base + off, bytes);
        });
        CHECK(got == total);
        const bool ok = hc.cache.insert(std::move(entry), protected_prefix_len);
        if (ok) ++saves_succeeded;
        return ok;
    }
};

void restore_entry_into_graph(MockQwen35Graph& g, const HostCacheEntry& entry) {
    const int pos = static_cast<int>(entry.tokens.size());
    if (pos <= 0 || pos > g.hc_max_ctx()) throw std::runtime_error("host cache: invalid cached prefix length");
    g.hc_before_restore(pos);
    CHECK(entry.rank_blobs.size() == 1u);
    uint8_t* base = const_cast<uint8_t*>(entry.rank_blobs[0].data());
    const size_t blob = entry.rank_blobs[0].count;
    const size_t want = g.hc_visit(0, pos, [](void*, size_t, size_t, bool) noexcept {});
    if (want != blob) throw std::runtime_error("host cache: snapshot layout mismatch");
    g.hc_visit(0, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool /*vmm*/) {
        g.hc_copy(/*to_dev=*/true, dev_ptr, base + off, bytes);
    });
    g.hc_after_restore(pos);
    g.hc.hist = entry.tokens;
    g.hc.hist_ok = true;
}

inline int32_t qwen35_prefill_like_prod(MockQwen35Graph& g, const int32_t* tokens, size_t n, int max_chunk) {
    MockGraphHostCache& hc = g.hc;
    hc.last = {};
    g.set_last_prefill_cancelled(false);
    g.last_cut_len_ = 0;
    if (!tokens || n == 0) return -1;
    struct CutGuard {
        size_t& cut;
        size_t& prompt;
        size_t prompt_len = 0;
        bool commit = false;
        ~CutGuard() {
            if (!commit) cut = 0;
            prompt = commit ? prompt_len : 0;
        }
    } cut_guard{g.last_cut_len_, hc.last_prompt_snapshot_len};
    const int cur = g.current_pos();
    if (cur == 0) hc.last_prompt_snapshot_len = 0;
    const size_t prev_prompt_len = hc.last_prompt_snapshot_len;
    if (n > static_cast<size_t>(std::max(0, g.max_ctx - cur)))
        throw std::runtime_error("Context limit exceeded (" + std::to_string(g.max_ctx) + ")");
    const int eff_chunk = std::max(1, std::min(max_chunk, MockQwen35Graph::MAX_PREFILL_CHUNK));
    const size_t derived_cut = (g.enable_pre_think_cut && hc.active(1) && cur == 0)
                                   ? b70::qwen35_hc::derive_think_cut(tokens, n, g.think_tail_tokens_, hc.cache.min_tokens())
                                   : 0;
    size_t restored = 0;
    int32_t next_tok = -1;
    const bool sampling = g.sampling_active() || g.json_active();
    const size_t lookup_n = sampling ? n - 1 : n;
    if (hc.active(1) && cur == 0 && lookup_n > 0) {
        if (const HostCacheEntry* hit = hc.cache.find_longest_prefix(g.hc_key(), tokens, lookup_n, true, sampling)) {
            restore_entry_into_graph(g, *hit);
            if (g.cancel_on_restore_) g.cancel_all_ = true;
            restored = hit->tokens.size();
            if (restored == n) {
                if (g.cancel_requested()) {
                    g.set_last_prefill_cancelled(true);
                    hc.last.restored = restored;
                    hc.last.evaluated = 0;
                    return -1;
                }
                next_tok = hit->next_tok;
            }
        }
    }
    if (derived_cut > 0) {
        if (restored == derived_cut) {
            g.last_cut_len_ = derived_cut;
        } else if (restored > derived_cut) {
            if (g.skip_cut_residency_check) {
                g.last_cut_len_ = derived_cut;   // mutation only: pretend missing cut is resident
            } else {
                const HostCacheEntry* cut_hit = hc.cache.find_longest_prefix(
                    g.hc_key(), tokens, derived_cut, /*touch=*/true, /*allow_exact_without_next=*/true);
                if (cut_hit && cut_hit->tokens.size() == derived_cut) g.last_cut_len_ = derived_cut;
            }
        }
    }
    cut_guard.prompt_len = (cur == 0) ? restored : prev_prompt_len;
    if (restored < n) {
        struct FutureGuard {
            MockQwen35Graph& g;
            ~FutureGuard() { g.set_prefill_future_tokens(0); }
        } guard{g};
        const size_t cut = (derived_cut > restored) ? derived_cut : 0;
        size_t off = restored;
        bool cancelled = false;
        while (off < n && !(cancelled = g.cancel_requested())) {
            const size_t step = b70::qwen35_hc::next_prefill_chunk_len(off, n, static_cast<size_t>(eff_chunk), cut);
            const bool is_last = (off + step == n);
            const size_t rem = n - (off + step);
            g.set_prefill_future_tokens(rem > static_cast<size_t>(std::numeric_limits<int>::max())
                                            ? std::numeric_limits<int>::max() : static_cast<int>(rem));
            next_tok = g.forward_chunk(tokens + off, static_cast<int>(step), is_last);
            off += step;
            if (cut > 0 && off == cut && hc.active(1) && !g.cancel_requested() &&
                static_cast<size_t>(g.current_pos()) == cut) {
                ++g.cut_save_calls;
                bool cut_already = false;
                const bool cut_saved = g.save_snapshot_now(/*next_tok=*/-1, /*protected_prefix_len=*/0, &cut_already);
                if (cut_saved || cut_already) {
                    g.last_cut_len_ = derived_cut;
                    cut_guard.prompt_len = derived_cut;
                }
            }
        }
        if (cancelled || g.cancel_requested()) {
            g.set_last_prefill_cancelled(true);
            hc.last.restored = restored;
            hc.last.evaluated = off - restored;
            return -1;
        }
        if (hc.active(1) && static_cast<size_t>(g.current_pos()) == static_cast<size_t>(cur) + n) {
            const size_t prot = g.protect_cut_prefix ? g.last_cut_len_ : 0;
            bool already_present = false;
            const bool saved = g.save_snapshot_now(sampling ? -1 : next_tok, prot, &already_present);
            if (saved || already_present) cut_guard.prompt_len = static_cast<size_t>(g.current_pos());
        }
    }
    if (g.cancel_requested()) {
        g.set_last_prefill_cancelled(true);
        hc.last.restored = restored;
        hc.last.evaluated = n - restored;
        return -1;
    }
    hc.last.restored = restored;
    hc.last.evaluated = n - restored;
    cut_guard.commit = true;
    return next_tok;
}

inline void qwen35_finish_request_like_prod(MockQwen35Graph& g) {
    if (g.hc.active(1)) {
        const size_t prot = g.last_cut_len_ ? g.last_cut_len_ : g.hc.last_prompt_snapshot_len;
        g.last_finish_prot_len_ = prot;
        if (g.save_snapshot_now(/*next_tok=*/-1, prot)) g.finish_keep_ms_ += 0.001;
    }
}

constexpr int32_t kMcoOpen = kMcoThinkOpen;
constexpr int32_t kMcoClose = kMcoThinkClose;
constexpr int32_t kMcoNl = kMcoNewline;
constexpr int32_t kMcoNl2 = kMcoNewline2;

std::vector<int32_t> make_body(size_t n, int32_t seed) {
    std::vector<int32_t> v;
    v.reserve(n);
    for (size_t i = 0; i < n; ++i) v.push_back(seed + static_cast<int32_t>((i * 37u + 11u) % 9000u));
    return v;
}

void append_seq(std::vector<int32_t>& dst, std::initializer_list<int32_t> items) {
    dst.insert(dst.end(), items.begin(), items.end());
}

void test_oracle_minicpmo_thinking_off_3_turn_warm_hits() {
    MockQwen35Graph oracle(false, 0, 16);
    MockQwen35Graph cached(true, 1u << 20, 16);

    auto t1 = make_body(60, 100);
    append_seq(t1, {kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});  // cut=60, len=64

    oracle.reset();
    const int32_t o1 = qwen35_prefill_like_prod(oracle, t1.data(), t1.size(), 32);
    cached.reset();
    const int32_t c1 = qwen35_prefill_like_prod(cached, t1.data(), t1.size(), 32);
    CHECK(c1 == o1);
    CHECK(cached.hc.last.restored == 0);
    CHECK(cached.last_cut_len_ == 60);
    int32_t dec1[] = {5001, 5002, 5003, 5004};
    cached.forward_chunk(dec1, 4, false);
    qwen35_finish_request_like_prod(cached);
    CHECK(cached.last_finish_prot_len_ == 60);

    auto t2 = make_body(60, 100);
    append_seq(t2, {700, 701, 702, 703, kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});  // cut=64, len=68
    oracle.reset();
    const int32_t o2 = qwen35_prefill_like_prod(oracle, t2.data(), t2.size(), 32);
    cached.reset();
    const int32_t c2 = qwen35_prefill_like_prod(cached, t2.data(), t2.size(), 32);
    CHECK(c2 == o2);
    CHECK(cached.hc.last.restored == 60);
    CHECK(cached.hc.last.evaluated == 8);
    CHECK(cached.last_cut_len_ == 64);
    qwen35_finish_request_like_prod(cached);
    CHECK(cached.last_finish_prot_len_ == 64);

    auto t3 = make_body(60, 100);
    append_seq(t3, {700, 701, 702, 703, 800, 801, 802, kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});
    oracle.reset();
    const int32_t o3 = qwen35_prefill_like_prod(oracle, t3.data(), t3.size(), 32);
    cached.reset();
    const int32_t c3 = qwen35_prefill_like_prod(cached, t3.data(), t3.size(), 32);
    CHECK(c3 == o3);
    CHECK(cached.hc.last.restored == 64);
    CHECK(cached.hc.last.evaluated == t3.size() - 64);
    report_pass("oracle_minicpmo_thinking_off_3_turn_warm_hits");
}

void test_oracle_minicpmo_thinking_on_2_turn_warm_hits() {
    MockQwen35Graph oracle(false, 0, 16);
    MockQwen35Graph cached(true, 1u << 20, 16);

    auto t1 = make_body(50, 200);
    append_seq(t1, {kMcoOpen, kMcoNl});  // cut=50, len=52
    oracle.reset();
    const int32_t o1 = qwen35_prefill_like_prod(oracle, t1.data(), t1.size(), 32);
    cached.reset();
    const int32_t c1 = qwen35_prefill_like_prod(cached, t1.data(), t1.size(), 32);
    CHECK(c1 == o1);
    CHECK(cached.last_cut_len_ == 50);
    qwen35_finish_request_like_prod(cached);

    auto t2 = make_body(50, 200);
    append_seq(t2, {901, 902, 903, kMcoOpen, kMcoNl});
    oracle.reset();
    const int32_t o2 = qwen35_prefill_like_prod(oracle, t2.data(), t2.size(), 32);
    cached.reset();
    const int32_t c2 = qwen35_prefill_like_prod(cached, t2.data(), t2.size(), 32);
    CHECK(c2 == o2);
    CHECK(cached.hc.last.restored == 50);
    CHECK(cached.hc.last.evaluated == 5);
    report_pass("oracle_minicpmo_thinking_on_2_turn_warm_hits");
}

void test_oracle_tight_budget_protects_cut_from_finish() {
    MockQwen35Graph probe(true, 1u << 20, 16);
    // Budget fits S_cut (60) + S_prompt (64), NOT S_finish (80).
    const size_t tight_cap = probe.snap_bytes(60) + probe.snap_bytes(64);
    MockQwen35Graph good(true, tight_cap, 16);
    MockQwen35Graph bad(true, tight_cap, 16);
    bad.protect_cut_prefix = false;

    auto t1 = make_body(60, 300);
    append_seq(t1, {kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});
    auto dec = make_body(16, 400);
    auto t2 = make_body(60, 300);
    append_seq(t2, {777, 778, kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});

    good.reset();
    qwen35_prefill_like_prod(good, t1.data(), t1.size(), 32);
    good.forward_chunk(dec.data(), static_cast<int>(dec.size()), false);
    qwen35_finish_request_like_prod(good);
    CHECK(good.hc.cache.skips_protected() >= 1);
    good.reset();
    qwen35_prefill_like_prod(good, t2.data(), t2.size(), 32);
    CHECK(good.hc.last.restored == 60);

    // Negative control without protection loses S_cut when S_finish (80) evicts it.
    bad.reset();
    qwen35_prefill_like_prod(bad, t1.data(), t1.size(), 32);
    bad.forward_chunk(dec.data(), static_cast<int>(dec.size()), false);
    bad.last_cut_len_ = 0;
    bad.hc.last_prompt_snapshot_len = 0;
    qwen35_finish_request_like_prod(bad);
    bad.reset();
    qwen35_prefill_like_prod(bad, t2.data(), t2.size(), 32);
    CHECK(bad.hc.last.restored == 0);
    report_pass("oracle_tight_budget_protects_cut_from_finish");
}

void test_oracle_issue_817_c1_retry_residency_check() {
    MockQwen35Graph g(true, 1u << 20, 16);
    auto t1 = make_body(60, 500);
    append_seq(t1, {kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});  // cut=60, len=64

    // Case A: Both S_cut and S_prompt survive exact retry -> last_cut_len_ == 60.
    g.reset();
    const int32_t first = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
    g.reset();
    const int32_t retry = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
    CHECK(retry == first);
    CHECK(g.hc.last.restored == 64);
    CHECK(g.last_cut_len_ == 60);
    qwen35_finish_request_like_prod(g);
    CHECK(g.last_finish_prot_len_ == 60);

    // Case B: Simulate S_cut missing while S_prompt (64) survives (restored > derived_cut).
    // Build a fresh cache containing only S_prompt (64).
    MockQwen35Graph g2(true, 1u << 20, 16);
    g2.enable_pre_think_cut = false;
    g2.reset();
    qwen35_prefill_like_prod(g2, t1.data(), t1.size(), 32);
    g2.enable_pre_think_cut = true;
    g2.reset();
    qwen35_prefill_like_prod(g2, t1.data(), t1.size(), 32);
    CHECK(g2.hc.last.restored == 64);
    CHECK(g2.last_cut_len_ == 0);
    CHECK(g2.hc.last_prompt_snapshot_len == 64);
    qwen35_finish_request_like_prod(g2);
    CHECK(g2.last_finish_prot_len_ == 64);
    report_pass("oracle_issue_817_c1_retry_residency_check");
}

void test_oracle_cancel_paths_clear_state() {
    auto t1 = make_body(60, 600);
    append_seq(t1, {kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});  // cut=60, len=64

    // Cancel before cut
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.reset();
        g.cancel_trigger_pos_ = 20;
        const int32_t r = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 16);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
        CHECK(g.hc.cache.entry_count() == 0);
    }
    // Cancel at cut boundary (cur_pos == 60 before cut save poll -> save skipped)
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.reset();
        g.cancel_trigger_pos_ = 60;
        const int32_t r = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
        CHECK(g.cut_save_calls == 0);
    }
    // Cancel after cut save (cur_pos == 64 -> cut saved, prompt save skipped, state cleared)
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.reset();
        g.cancel_trigger_pos_ = 64;
        const int32_t r = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
        CHECK(g.cut_save_calls == 1);
    }
    // Cancel on exact full hit (restored == n)
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.reset();
        qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        g.reset();
        g.cancel_on_restore_ = true;
        const int32_t r = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
    }
    report_pass("oracle_cancel_paths_clear_state");
}

void test_oracle_sampling_and_json_mode() {
    MockQwen35Graph oracle(false, 0, 16);
    MockQwen35Graph cached(true, 1u << 20, 16);
    oracle.sampling_flag = true;
    cached.sampling_flag = true;

    auto t1 = make_body(60, 700);
    append_seq(t1, {kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});  // cut=60, len=64
    oracle.reset();
    const int32_t o1 = qwen35_prefill_like_prod(oracle, t1.data(), t1.size(), 32);
    cached.reset();
    const int32_t c1 = qwen35_prefill_like_prod(cached, t1.data(), t1.size(), 32);
    CHECK(c1 == o1);
    CHECK(cached.last_cut_len_ == 60);

    // Retry under sampling re-evaluates last row (lookup_n = n - 1) and restores n - 1 == 63 if no exact next_tok.
    cached.reset();
    const int32_t c1_retry = qwen35_prefill_like_prod(cached, t1.data(), t1.size(), 32);
    CHECK(c1_retry == o1);
    CHECK(cached.hc.last.restored == 60);  // no 63-tok entry; falls back to S_cut (60)
    CHECK(cached.hc.last.evaluated == 4);
    report_pass("oracle_sampling_and_json_mode");
}

void test_thread_safety_concurrent_readonly_policy() {
    const auto gguf = make_minicpmo_gguf(3, "gpt2", true, false);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            const int32_t tail4[] = {1, 2, 3, kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2};
            for (int i = 0; i < 200; ++i) {
                const auto tt = b70::qwen35_hc::scan_gguf_think_tail_tokens(gguf.data(), gguf.size(), 248168);
                if (tt.open != kMcoOpen || tt.close != kMcoClose || tt.newline != kMcoNl || tt.newline2 != kMcoNl2)
                    ok.store(false, std::memory_order_relaxed);
                if (b70::qwen35_hc::detect_transient_think_tail(tail4, 7, tt) != 4)
                    ok.store(false, std::memory_order_relaxed);
                if (b70::qwen35_hc::derive_think_cut(tail4, 7, tt, 3) != 3)
                    ok.store(false, std::memory_order_relaxed);
                if (b70::qwen35_hc::next_prefill_chunk_len(0, 7, 10, 3) != 3)
                    ok.store(false, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(ok.load());
    report_pass("thread_safety_concurrent_readonly_policy");
}

void test_gguf_cross_type_duplicate_keys_fail_closed() {
    std::vector<std::string> vocab(10, "tok");
    vocab[1] = kGpt2Nl;
    vocab[2] = kGpt2Nl2;
    vocab[3] = kThinkOpenStr;
    vocab[4] = kThinkCloseStr;

    // Cross-type duplicate tokenizer.ggml.model: scalar uint32 followed by valid string.
    {
        GgufImage g(3);
        g.body.str_bytes("tokenizer.ggml.model");
        g.body.u32(4);  // uint32
        g.body.u32(42);
        ++g.n_kv;
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string_array("tokenizer.ggml.tokens", vocab);
        CHECK(same_tokens(scan_vec(g.build()), -1, -1, -1, -1));
    }
    // Cross-type duplicate tokenizer.ggml.model: valid string followed by scalar uint32.
    {
        GgufImage g(3);
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.body.str_bytes("tokenizer.ggml.model");
        g.body.u32(4);
        g.body.u32(99);
        ++g.n_kv;
        g.kv_string_array("tokenizer.ggml.tokens", vocab);
        CHECK(same_tokens(scan_vec(g.build()), -1, -1, -1, -1));
    }
    // Cross-type duplicate tokenizer.ggml.tokens: non-string array followed by string array.
    {
        GgufImage g(3);
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.body.str_bytes("tokenizer.ggml.tokens");
        g.body.u32(9);  // array
        g.body.u32(4);  // uint32 elements
        g.body.u64(2);
        g.body.u32(1);
        g.body.u32(2);
        ++g.n_kv;
        g.kv_string_array("tokenizer.ggml.tokens", vocab);
        CHECK(same_tokens(scan_vec(g.build()), -1, -1, -1, -1));
    }
    // Cross-type duplicate tokenizer.ggml.tokens: string scalar followed by string array.
    {
        GgufImage g(3);
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string("tokenizer.ggml.tokens", "not-an-array");
        g.kv_string_array("tokenizer.ggml.tokens", vocab);
        CHECK(same_tokens(scan_vec(g.build()), -1, -1, -1, -1));
    }
    report_pass("gguf_cross_type_duplicate_keys_fail_closed");
}

void test_oracle_v2_hardening_edges() {
    auto t1 = make_body(60, 800);
    append_seq(t1, {kMcoOpen, kMcoNl2, kMcoClose, kMcoNl2});  // cut=60, len=64

    // 1a. Empty input returns before CutGuard (matches qwen35_graph.hpp:2297-2298):
    // clears last_cut_len_ while leaving hc.last_prompt_snapshot_len untouched.
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.last_cut_len_ = 55;
        g.hc.last_prompt_snapshot_len = 59;
        const int32_t r = qwen35_prefill_like_prod(g, nullptr, 0, 32);
        CHECK(r == -1);
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 59);
    }
    // 1b. Non-empty dirty-state entry without reset(): CutGuard clears both stale lengths on cancel.
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.last_cut_len_ = 55;
        g.hc.last_prompt_snapshot_len = 59;
        g.cancel_all_ = true;
        const int32_t r = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
    }
    // 2. throw_at_chunk_ before and after cut cleans CutGuard & FutureGuard.
    for (int bad_chunk : {0, 2}) {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.last_cut_len_ = 17;
        g.hc.last_prompt_snapshot_len = 21;
        g.throw_at_chunk_ = bad_chunk;
        bool threw = false;
        try {
            qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
        CHECK(g.prefill_future_tokens_ == 0);
    }
    // 3. throw_on_save_ at cut (60) and at prompt (64) cleans CutGuard & FutureGuard.
    for (int bad_pos : {60, 64}) {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.throw_on_save_ = true;
        g.throw_on_save_pos_ = bad_pos;
        bool threw = false;
        try {
            qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
        CHECK(g.prefill_future_tokens_ == 0);
    }
    // 4. JSON constrained mode (json_active() == true, lookup_n = n - 1, next_tok = -1).
    {
        MockQwen35Graph oracle(false, 0, 16);
        MockQwen35Graph cached(true, 1u << 20, 16);
        oracle.json_flag = true;
        cached.json_flag = true;
        oracle.reset();
        const int32_t o1 = qwen35_prefill_like_prod(oracle, t1.data(), t1.size(), 32);
        cached.reset();
        const int32_t c1 = qwen35_prefill_like_prod(cached, t1.data(), t1.size(), 32);
        CHECK(c1 == o1);
        CHECK(cached.last_cut_len_ == 60);
        cached.reset();
        const int32_t c1_retry = qwen35_prefill_like_prod(cached, t1.data(), t1.size(), 32);
        CHECK(c1_retry == o1);
        CHECK(cached.hc.last.restored == 60);
        CHECK(cached.hc.last.evaluated == 4);
    }
    // 5. #817 c1 negative control: skip_cut_residency_check=true leaves stale last_cut_len_=60 when cut missing.
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.enable_pre_think_cut = false;
        g.reset();
        qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        g.enable_pre_think_cut = true;
        g.skip_cut_residency_check = true;
        g.reset();
        qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        CHECK(g.hc.last.restored == 64);
        CHECK(g.last_cut_len_ == 60);  // proves Case B actually tests the residency guard
    }
    // 6. Cancel during final prompt snapshot (pos == 64): returns -1, marks cancelled, clears cut/prompt.
    {
        MockQwen35Graph g(true, 1u << 20, 16);
        g.reset();
        g.cancel_on_save_ = true;
        g.cancel_on_save_pos_ = 64;
        const int32_t r = qwen35_prefill_like_prod(g, t1.data(), t1.size(), 32);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last_prompt_snapshot_len == 0);
    }
    report_pass("oracle_v2_hardening_edges");
}

}  // namespace

int main() {
    test_gguf_minicpmo55_real_ids_v2_v3();
    test_gguf_gpt2_preference_and_first_match_wins();
    test_gguf_vocab_size_clamping();
    test_gguf_skips_wire_types_and_non_vocab_strings();
    test_gguf_malformed_fail_closed();
    test_gguf_truncated_and_overflow_lengths_fail_closed();
    test_gguf_nested_unknown_and_duplicate_keys_fail_closed();
    test_gguf_cross_type_duplicate_keys_fail_closed();
    test_detect_all_17_positive_patterns();
    test_detect_exact_minicpmo_prompt_tails();
    test_detect_negative_cases();
    test_detect_missing_optional_ids_and_sentinel_guards();
    test_derive_think_cut_boundaries();
    test_next_prefill_chunk_len_boundaries();
    test_oracle_minicpmo_thinking_off_3_turn_warm_hits();
    test_oracle_minicpmo_thinking_on_2_turn_warm_hits();
    test_oracle_tight_budget_protects_cut_from_finish();
    test_oracle_issue_817_c1_retry_residency_check();
    test_oracle_cancel_paths_clear_state();
    test_oracle_sampling_and_json_mode();
    test_oracle_v2_hardening_edges();
    test_thread_safety_concurrent_readonly_policy();
    std::printf("ALL 22 QWEN35 HOST CACHE THINK TAIL CPU TESTS PASSED (0 failures, 0 skipped)\n");
    return 0;
}
