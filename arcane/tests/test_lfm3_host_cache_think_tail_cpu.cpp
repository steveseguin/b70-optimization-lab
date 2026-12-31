// Standalone pure-C++20 CPU tests for the LFM3 host prefix cache think-tail policy (issue #817) and the
// production Lfm3Graph prefill / snapshot / finish_request control flow (issues #811 and #817 c1).
// Zero SYCL, zero GPU, zero environment reads. Build from repository root:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I arcane/include arcane/tests/test_lfm3_host_cache_think_tail_cpu.cpp

#include "../src/models/lfm3_host_cache_policy.hpp"
#include "runtime/xe2_host_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
            std::fflush(stderr);                                                                                 \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

void report_pass(const char* name) {
    std::printf("[PASS] %s\n", name);
}

constexpr int32_t kTokBos = 1;
constexpr int32_t kTokImStart = 6;
constexpr int32_t kTokImEnd = 7;
constexpr int32_t kTokUser = 10;
constexpr int32_t kTokAssistant = 11;
constexpr int32_t kTokNewline = 12;
constexpr int32_t kTokThinkOpen = 13;
constexpr int32_t kTokThinkClose = 14;
constexpr int32_t kVocabSize = 200000;

const b70::lfm3_hc::ThinkTailTokens kTestTT{kTokThinkOpen, kTokThinkClose, kTokNewline};

bool same_tokens(const b70::lfm3_hc::ThinkTailTokens& a, int32_t o, int32_t c, int32_t nl) noexcept {
    return a.open == o && a.close == c && a.newline == nl;
}

bool is_none(const b70::lfm3_hc::ThinkTailTokens& t) noexcept {
    return same_tokens(t, -1, -1, -1);
}

// ---------------------------------------------------------------------------------------------
// Synthetic little-endian GGUF v2/v3 image builder (wire types match loaders/gguf.hpp and the scanner).
// ---------------------------------------------------------------------------------------------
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
    void raw_bytes(const uint8_t* p, size_t n) { bytes.insert(bytes.end(), p, p + n); }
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

b70::lfm3_hc::ThinkTailTokens scan_exact(const uint8_t* data, size_t size, int32_t vocab_size = 0) {
    return b70::lfm3_hc::scan_gguf_think_tail_tokens(data, size, vocab_size);
}

b70::lfm3_hc::ThinkTailTokens scan_vec(const std::vector<uint8_t>& v, int32_t vocab_size = 0) {
    // Fresh exact-length heap block so ASan catches any read even 1 byte past size.
    if (v.empty()) return scan_exact(nullptr, 0, vocab_size);
    auto mem = std::make_unique<uint8_t[]>(v.size());
    std::memcpy(mem.get(), v.data(), v.size());
    return scan_exact(mem.get(), v.size(), vocab_size);
}

std::vector<uint8_t> make_gpt2_gguf(uint32_t version, const std::vector<std::string>& vocab,
                                    bool model_last = false, bool rich_kv = true) {
    GgufImage g(version);
    const std::string model = "gpt2";
    if (!model_last) g.kv_string("tokenizer.ggml.model", model);

    const auto add_padding_kvs = [&]() {
        if (!rich_kv) return;
        for (uint32_t t = 0; t <= 12; ++t) {
            if (t == 8 || t == 9) continue;
            g.kv_scalar(t, 11 + t);
        }
        for (uint32_t t = 0; t <= 12; ++t) {
            if (t == 8 || t == 9) continue;
            g.kv_nonstring_array(t, 3, 100 + t);
        }
        g.kv_nonstring_array(0, 0, 1);     // empty non-string array
        g.kv_nonstring_array(12, 0, 2);    // empty 8-byte non-string array
        // Non-vocab string array containing think strings must never populate think IDs.
        g.kv_string_array("tokenizer.ggml.merges", {"<think>", "</think>", "\xC4\x8A", "\n"});
        g.kv_string("some.other.string.kv", "<think>");
    };

    add_padding_kvs();
    g.kv_string_array("tokenizer.ggml.tokens", vocab);
    // Repeat non-string scalars/arrays AFTER tokens so the reader continues correctly past the vocab too.
    add_padding_kvs();
    if (model_last) g.kv_string("tokenizer.ggml.model", model);
    return g.build();
}

// ---------------------------------------------------------------------------------------------
// Test 1: GGUF scanner
// ---------------------------------------------------------------------------------------------
void test_gguf_gpt2_and_first_match_wins() {
    for (uint32_t version : {2u, 3u}) {
        for (bool model_last : {false, true}) {
            std::vector<std::string> vocab = {
                "tok0", "\n", "\xC4\x8A", "<0x0A>", "<think>", "</think>",
                "<0x0A>", "\xC4\x8A", "tok8", "<think>", "</think>", "tok11"};
            const auto got = scan_vec(make_gpt2_gguf(version, vocab, model_last));
            CHECK(same_tokens(got, 4, 5, 2));   // GPT-2 prefers byte-BPE Ċ over raw \n; first index wins.

            // GPT-2 without Ċ falls back to raw "\n", then "<0x0A>".
            const auto raw_nl = scan_vec(make_gpt2_gguf(version, {"a", "\n", "<0x0A>", "<think>", "</think>"}, model_last));
            CHECK(same_tokens(raw_nl, 3, 4, 1));
            const auto hex_nl = scan_vec(make_gpt2_gguf(version, {"a", "<0x0A>", "<think>", "</think>"}, model_last));
            CHECK(same_tokens(hex_nl, 2, 3, 1));
            const auto byte_nl = scan_vec(make_gpt2_gguf(version, {"a", "\xC4\x8A", "<think>", "</think>"}, model_last));
            CHECK(same_tokens(byte_nl, 2, 3, 1));

            // Pure byte-BPE vocabulary with NO raw "\n" at all.
            const auto no_raw = scan_vec(make_gpt2_gguf(version, {"x", "\xC4\x8A", "<think>", "</think>", "<think>"}, model_last));
            CHECK(same_tokens(no_raw, 2, 3, 1));
        }
    }
    report_pass("gguf_v2_v3_gpt2_byte_bpe_and_first_match_wins");
}

void test_gguf_non_gpt2_newline_fallbacks() {
    for (uint32_t version : {2u, 3u}) {
        for (bool model_last : {false, true}) {
            GgufImage g(version);
            if (!model_last) g.kv_string("tokenizer.ggml.model", "llama");
            g.kv_string_array("tokenizer.ggml.tokens", {"a", "\xC4\x8A", "<0x0A>", "\n", "<think>", "</think>"});
            if (model_last) g.kv_string("tokenizer.ggml.model", "llama");
            CHECK(same_tokens(scan_vec(g.build()), 4, 5, 3));   // raw "\n" preferred over "<0x0A>" and Ċ

            GgufImage no_raw(version);
            no_raw.kv_string("tokenizer.ggml.model", "llama");
            no_raw.kv_string_array("tokenizer.ggml.tokens", {"a", "\xC4\x8A", "<0x0A>", "<think>", "</think>"});
            CHECK(same_tokens(scan_vec(no_raw.build()), 3, 4, 2));   // fallback "<0x0A>"

            GgufImage only_bpe(version);
            only_bpe.kv_string("tokenizer.ggml.model", "lfm2");
            only_bpe.kv_string_array("tokenizer.ggml.tokens", {"a", "\xC4\x8A", "<think>", "</think>"});
            CHECK(same_tokens(scan_vec(only_bpe.build()), 2, 3, 1));   // fallback "\xC4\x8A"

            // Missing model key also takes the non-GPT-2 preference chain.
            GgufImage no_model(version);
            no_model.kv_string_array("tokenizer.ggml.tokens", {"<think>", "\xC4\x8A", "<0x0A>", "</think>"});
            CHECK(same_tokens(scan_vec(no_model.build()), 0, 3, 2));
        }
    }
    report_pass("gguf_non_gpt2_newline_preference_and_fallbacks");
}

void test_gguf_vocab_size_clamping() {
    const std::vector<std::string> vocab = {"t0", "\xC4\x8A", "t2", "<think>", "<think>", "</think>"};
    const auto img = make_gpt2_gguf(3, vocab, false, false);
    // vocab_size = 4: newline at index 1 and first open at 3 accepted; duplicate open at 4 (>= vocab_size) ignored.
    CHECK(same_tokens(scan_vec(img, 4), 3, -1, 1));
    // vocab_size = 6: all indices 0..5 accepted.
    CHECK(same_tokens(scan_vec(img, 6), 3, 5, 1));
    // vocab_size = 3: close (5) and newline (1 is < 3, so newline survives); open at 3 (== vocab_size) ignored.
    CHECK(same_tokens(scan_vec(img, 3), -1, -1, 1));
    // Boundary: token at index exactly vocab_size ignored.
    const auto boundary = make_gpt2_gguf(2, {"<think>", "</think>", "\xC4\x8A"}, false, false);
    CHECK(same_tokens(scan_vec(boundary, 2), 0, 1, -1));   // index 2 == vocab_size ignored
    CHECK(same_tokens(scan_vec(boundary, 1), 0, -1, -1));  // close at index 1 == vocab_size ignored

    // vocab_size == 0 disables the clamp and accepts all indices up to INT32_MAX.
    std::vector<std::string> big_vocab(1024, "pad");
    big_vocab[700] = "<think>";
    big_vocab[999] = "</think>";
    big_vocab[1023] = "\xC4\x8A";
    const auto big_img = make_gpt2_gguf(3, big_vocab, false, false);
    CHECK(same_tokens(scan_vec(big_img, 0), 700, 999, 1023));
    CHECK(same_tokens(scan_vec(big_img, std::numeric_limits<int32_t>::max()), 700, 999, 1023));
    CHECK(same_tokens(scan_vec(big_img, 1000), 700, 999, -1));   // index 1023 >= 1000 ignored; 999 < 1000 kept
    report_pass("gguf_vocab_size_clamping_and_zero_unclamped");
}

void test_gguf_skips_all_wire_types_and_arrays() {
    // Detailed check that scalar KVs (0..7, 10..12) and non-string arrays of every element width (plus empty and
    // multi-element arrays) before AND after tokenizer.ggml.tokens are skipped to the exact byte.
    GgufImage g(3);
    const uint32_t scalar_types[] = {0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12};
    for (uint32_t t : scalar_types) {
        g.kv_scalar(t, 3);
        g.kv_nonstring_array(t, 4, 9);
        g.kv_nonstring_array(t, 0, 0);
    }
    g.kv_string("tokenizer.ggml.model", "gpt2");
    g.kv_string_array("tokenizer.ggml.tokens", {"x", "\xC4\x8A", "<think>", "</think>"});
    for (uint32_t t : scalar_types) {
        g.kv_nonstring_array(t, 5, 21);
        g.kv_scalar(t, 37);
    }
    CHECK(same_tokens(scan_vec(g.build()), 2, 3, 1));

    g.version = 2;
    CHECK(same_tokens(scan_vec(g.build()), 2, 3, 1));
    report_pass("gguf_skips_all_valid_scalar_wire_types_and_nonstring_arrays");
}

void test_gguf_malformed_fail_closed() {
    CHECK(is_none(scan_exact(nullptr, 0)));
    CHECK(is_none(scan_exact(nullptr, 4096)));
    const uint8_t tiny[23] = {};
    CHECK(is_none(scan_exact(tiny, sizeof(tiny))));

    const std::vector<std::string> toks = {"a", "\xC4\x8A", "<think>", "</think>"};
    const auto valid = make_gpt2_gguf(3, toks, false, true);
    CHECK(!is_none(scan_vec(valid)));

    // Every strict prefix (sizes 0..size-1, all < full length; includes all size < 24) fails closed.
    for (size_t len = 0; len < valid.size(); ++len) {
        auto mem = std::make_unique<uint8_t[]>(len ? len : 1);
        std::memcpy(mem.get(), valid.data(), len);
        CHECK(is_none(scan_exact(mem.get(), len)));
    }

    // Bad magic and unsupported versions 0, 1, 4 (and huge versions).
    {
        auto bad = valid;
        bad[0] = 'X';
        CHECK(is_none(scan_vec(bad)));
        bad = valid;
        bad[3] = ' ';
        CHECK(is_none(scan_vec(bad)));
        for (uint32_t v : {0u, 1u, 4u, 99u, 0xffffffffu}) {
            auto b = valid;
            for (int i = 0; i < 4; ++i) b[4 + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
            CHECK(is_none(scan_vec(b)));
        }
        GgufImage v1(1);
        v1.kv_string_array("tokenizer.ggml.tokens", toks);
        CHECK(is_none(scan_vec(v1.build())));
        GgufImage v4(4);
        v4.kv_string_array("tokenizer.ggml.tokens", toks);
        CHECK(is_none(scan_vec(v4.build())));
    }

    // Excessive n_tensors / n_kv.
    {
        auto b = valid;
        const uint64_t huge_t = static_cast<uint64_t>(b.size() / 16u) + 1u;
        for (int i = 0; i < 8; ++i) b[8 + i] = static_cast<uint8_t>((huge_t >> (8 * i)) & 0xffu);
        CHECK(is_none(scan_vec(b)));

        b = valid;
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        for (int i = 0; i < 8; ++i) b[8 + i] = static_cast<uint8_t>((max_u64 >> (8 * i)) & 0xffu);
        CHECK(is_none(scan_vec(b)));

        // n_kv > remaining() / 13
        GgufImage g;
        g.kv_scalar(0);
        g.n_kv = 100;
        CHECK(is_none(scan_vec(g.build())));

        g = GgufImage(2);
        g.n_kv = std::numeric_limits<uint64_t>::max();
        CHECK(is_none(scan_vec(g.build())));
    }

    // Truncated KV header: 12 trailing bytes (< 13 min KV), and 14 trailing bytes with 2-byte truncated type field.
    {
        GgufImage g;
        g.n_kv = 1;
        for (int i = 0; i < 12; ++i) g.body.bytes.push_back(0);
        CHECK(is_none(scan_vec(g.build())));

        ByteWriter raw;
        raw.u64(4);   // key length
        raw.bytes.push_back('a');
        raw.bytes.push_back('b');
        raw.bytes.push_back('c');
        raw.bytes.push_back('d');
        raw.bytes.push_back(0x08);   // only 1 byte of uint32 type
        raw.bytes.push_back(0);      // pad remaining past 13 bytes
        raw.bytes.push_back(0);
        g.body = raw;
        g.n_kv = 1;
        CHECK(g.body.bytes.size() >= 13);
        CHECK(is_none(scan_vec(g.build())));
    }

    // Truncated string length (key length overruns buffer; string value length overruns buffer).
    {
        GgufImage g;
        g.n_kv = 1;
        g.body.u64(100);   // key says 100 bytes, only ~16 follow
        for (int i = 0; i < 16; ++i) g.body.bytes.push_back('k');
        CHECK(is_none(scan_vec(g.build())));

        g = GgufImage();
        g.kv_string("tokenizer.ggml.model", "gpt2");   // first valid KV
        g.n_kv = 2;   // lie: claim a second KV whose string payload is truncated
        g.body.str_bytes("tokenizer.ggml.chat_template");
        g.body.u32(8);
        g.body.u64(5000);
        for (int i = 0; i < 32; ++i) g.body.bytes.push_back('x');
        CHECK(is_none(scan_vec(g.build())));
    }

    // uint64_t overflow lengths on strings and arrays (key string, value string, token element string, array count).
    {
        GgufImage g;
        g.body.u64(std::numeric_limits<uint64_t>::max());   // key length UINT64_MAX
        for (int i = 0; i < 24; ++i) g.body.bytes.push_back('z');
        g.n_kv = 1;
        CHECK(is_none(scan_vec(g.build())));

        g = GgufImage();
        g.body.str_bytes("huge.key");
        g.body.u32(8);
        g.body.u64(std::numeric_limits<uint64_t>::max());   // string value length UINT64_MAX
        g.n_kv = 1;
        CHECK(is_none(scan_vec(g.build())));

        g = GgufImage();
        g.body.str_bytes("tokenizer.ggml.tokens");
        g.body.u32(9);
        g.body.u32(8);
        g.body.u64(2);
        g.body.str_bytes("ok");
        g.body.u64(std::numeric_limits<uint64_t>::max() - 7);   // element string length overflow
        g.n_kv = 1;
        CHECK(is_none(scan_vec(g.build())));

        for (uint32_t elem : {0u, 4u, 8u, 12u}) {
            g = GgufImage();
            g.body.str_bytes("arr");
            g.body.u32(9);
            g.body.u32(elem);
            g.body.u64(std::numeric_limits<uint64_t>::max());   // array count UINT64_MAX
            g.n_kv = 1;
            CHECK(is_none(scan_vec(g.build())));
        }

        // Array header itself truncated (elem_type present, partial uint64 count).
        g = GgufImage();
        g.body.str_bytes("a");
        g.body.u32(9);
        g.body.u32(12);
        g.body.bytes.push_back(1);
        g.body.bytes.push_back(2);
        g.body.bytes.push_back(3);
        g.body.bytes.push_back(4);
        g.body.bytes.push_back(0);   // pad so remaining >= 13 after u64 key length
        g.n_kv = 1;
        CHECK(is_none(scan_vec(g.build())));
    }

    // Nested array (elem_type == 9) and unknown wire types 13 / 77 in scalar or array position.
    {
        for (uint64_t count : {uint64_t(0), uint64_t(1)}) {
            GgufImage g;
            g.body.str_bytes("nested");
            g.body.u32(9);
            g.body.u32(9);
            g.body.u64(count);
            g.n_kv = 1;
            CHECK(is_none(scan_vec(g.build())));
        }
        for (uint32_t bad_type : {13u, 14u, 77u, 0xffffffffu}) {
            GgufImage g;
            g.body.str_bytes("k");
            g.body.u32(bad_type);
            for (int i = 0; i < 16; ++i) g.body.bytes.push_back(0);
            g.n_kv = 1;
            CHECK(is_none(scan_vec(g.build())));

            g = GgufImage();
            g.body.str_bytes("arr");
            g.body.u32(9);
            g.body.u32(bad_type);
            g.body.u64(0);
            g.n_kv = 1;
            CHECK(is_none(scan_vec(g.build())));
        }
    }

    // Duplicate tokenizer.ggml.tokens and duplicate tokenizer.ggml.model must fail closed to {-1, -1, -1}.
    {
        GgufImage g(3);
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string_array("tokenizer.ggml.tokens", {"<think>"});
        g.kv_string_array("tokenizer.ggml.tokens", {"</think>", "\xC4\x8A"});
        CHECK(is_none(scan_vec(g.build())));
    }
    {
        GgufImage g(3);
        g.kv_string("tokenizer.ggml.model", "gpt2");
        g.kv_string("tokenizer.ggml.model", "llama");
        g.kv_string_array("tokenizer.ggml.tokens", {"<think>", "</think>", "\xC4\x8A"});
        CHECK(is_none(scan_vec(g.build())));
    }

    report_pass("gguf_malformed_inputs_fail_closed_to_minus1_triple");
}

// ---------------------------------------------------------------------------------------------
// Tests 2, 3, 4: pure policy helpers
// ---------------------------------------------------------------------------------------------
void test_detect_transient_think_tail() {
    const int32_t t3[] = {100, 200, kTokThinkOpen, kTokThinkClose, kTokNewline};
    const int32_t t2[] = {100, 200, kTokThinkOpen, kTokThinkClose};
    const int32_t t1[] = {100, 200, kTokThinkOpen};
    const int32_t n2[] = {kTokThinkOpen, kTokNewline};
    const int32_t plain[] = {100, 200, 300};

    CHECK(b70::lfm3_hc::detect_transient_think_tail(nullptr, 3, kTestTT) == 0);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(nullptr, 0, kTestTT) == 0);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t3, 0, kTestTT) == 0);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t3, 5, {-1, kTokThinkClose, kTokNewline}) == 0);

    CHECK(b70::lfm3_hc::detect_transient_think_tail(t3 + 2, 3, kTestTT) == 3);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t3, 5, kTestTT) == 3);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t2 + 2, 2, kTestTT) == 2);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t1 + 2, 1, kTestTT) == 1);

    // newline < 0 disables the 3-token match; 2-token and 1-token suffixes still work.
    const b70::lfm3_hc::ThinkTailTokens no_nl{kTokThinkOpen, kTokThinkClose, -1};
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t3, 5, no_nl) == 0);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t2, 4, no_nl) == 2);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t1, 3, no_nl) == 1);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(n2, 2, no_nl) == 0);   // trailing [open, other]: last != open -> 0

    // close < 0 disables both close-bearing matches; bare <think> suffix still gives 1.
    const b70::lfm3_hc::ThinkTailTokens no_close{kTokThinkOpen, -1, kTokNewline};
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t3, 5, no_close) == 0);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t2, 4, no_close) == 0);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(t1, 3, no_close) == 1);
    const int32_t tail_open[] = {42, 43, kTokThinkOpen};
    CHECK(b70::lfm3_hc::detect_transient_think_tail(tail_open, 3, no_close) == 1);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(tail_open, 3, no_nl) == 1);

    // Non-matching trailing tokens -> 0.
    CHECK(b70::lfm3_hc::detect_transient_think_tail(plain, 3, kTestTT) == 0);
    const int32_t wrong_order[] = {kTokThinkClose, kTokThinkOpen, kTokNewline};
    CHECK(b70::lfm3_hc::detect_transient_think_tail(wrong_order, 3, kTestTT) == 0);

    // Short lengths n=1, n=2 with matching suffix.
    CHECK(b70::lfm3_hc::detect_transient_think_tail(&t1[2], 1, kTestTT) == 1);
    CHECK(b70::lfm3_hc::detect_transient_think_tail(&t2[2], 2, kTestTT) == 2);
    report_pass("detect_transient_think_tail_suffixes_and_degenerate_tokens");
}

void test_derive_think_cut() {
    constexpr size_t min_tokens = 16;
    // tail = 3: n - tail == min_tokens -> cut = min_tokens.
    std::vector<int32_t> exact(min_tokens + 3, 500);
    exact[min_tokens] = kTokThinkOpen;
    exact[min_tokens + 1] = kTokThinkClose;
    exact[min_tokens + 2] = kTokNewline;
    CHECK(b70::lfm3_hc::derive_think_cut(exact.data(), exact.size(), kTestTT, min_tokens) == min_tokens);

    // n - tail == min_tokens - 1 -> 0.
    std::vector<int32_t> below(min_tokens + 2, 500);
    below[min_tokens - 1] = kTokThinkOpen;
    below[min_tokens] = kTokThinkClose;
    below[min_tokens + 1] = kTokNewline;
    CHECK(b70::lfm3_hc::derive_think_cut(below.data(), below.size(), kTestTT, min_tokens) == 0);

    // n == tail -> 0 (even with min_tokens == 0 or 1).
    const int32_t only3[] = {kTokThinkOpen, kTokThinkClose, kTokNewline};
    const int32_t only1[] = {kTokThinkOpen};
    CHECK(b70::lfm3_hc::derive_think_cut(only3, 3, kTestTT, 0) == 0);
    CHECK(b70::lfm3_hc::derive_think_cut(only3, 3, kTestTT, 1) == 0);
    CHECK(b70::lfm3_hc::derive_think_cut(only1, 1, kTestTT, 0) == 0);
    CHECK(b70::lfm3_hc::derive_think_cut(only1, 1, kTestTT, 1) == 0);

    // No tail -> 0.
    const int32_t no_tail[64] = {};
    CHECK(b70::lfm3_hc::derive_think_cut(no_tail, 64, kTestTT, min_tokens) == 0);
    CHECK(b70::lfm3_hc::derive_think_cut(nullptr, 64, kTestTT, min_tokens) == 0);
    report_pass("derive_think_cut_min_tokens_boundary_and_no_tail");
}

void test_next_prefill_chunk_len() {
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(100, 500, 64, 130) == 30);   // straddling cut
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(100, 500, 64, 164) == 64);   // cut == off + eff_chunk
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(100, 500, 64, 200) == 64);   // cut beyond chunk
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(100, 500, 64, 100) == 64);   // cut == off -> normal
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(100, 500, 64, 40) == 64);    // cut < off -> normal
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(100, 500, 64, 0) == 64);     // cut == 0 -> normal
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(480, 500, 64, 0) == 20);     // tail of prompt clamp
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(480, 500, 64, 490) == 10);   // clamped step straddling cut
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(500, 500, 64, 0) == 0);      // off == n
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(600, 500, 64, 0) == 0);      // off > n
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(100, 500, 0, 130) == 0);     // eff_chunk == 0
    CHECK(b70::lfm3_hc::next_prefill_chunk_len(SIZE_MAX - 5, SIZE_MAX, 256, SIZE_MAX - 2) == 3);
    report_pass("next_prefill_chunk_len_cut_and_boundary_rules");
}

// ---------------------------------------------------------------------------------------------
// Production-faithful CPU mock of Lfm3Graph's host-cache hooks.
// Mirrors lfm3_graph.hpp:886-935 (prefill_tokens / finish_request), 1297-1422 (lfm3_save_snapshot /
// lfm3_prefill) and hc_glue.hpp:225-254 (restore_snapshot), with real HostPrefixCache.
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

    bool active(int wide_slots) const noexcept { return wide_slots == 1 && cache.enabled(); }
    void on_reset() noexcept { hist.clear(); hist_ok = true; }
    void on_tokens(int wide_slots, const int32_t* t, int M) {
        if (!active(wide_slots) || !hist_ok) return;
        hist.insert(hist.end(), t, t + M);
    }
    void invalidate() noexcept { hist.clear(); hist_ok = false; }
};

struct MockQueue {
    void wait_and_throw() {}
    void wait() {}
};

struct MockLfm3Graph;
namespace mock_hc_glue {
template <class G>
void restore_snapshot(G& g, const HostCacheEntry& entry) {
    const int pos = static_cast<int>(entry.tokens.size());
    if (pos <= 0 || pos > g.hc_max_ctx()) throw std::runtime_error("host cache: invalid cached prefix length");
    g.hc_before_restore(pos);
    for (int r = 0; r < g.hc_ranks(); ++r) {
        if (static_cast<size_t>(r) >= entry.rank_blobs.size())
            throw std::runtime_error("host cache: rank count drift");
        uint8_t* base = const_cast<uint8_t*>(entry.rank_blobs[static_cast<size_t>(r)].data());
        const size_t blob = entry.rank_blobs[static_cast<size_t>(r)].count;
        if (g.hc_visit(r, pos, [](void*, size_t, size_t, bool) noexcept {}) != blob)
            throw std::runtime_error("host cache: snapshot layout mismatch");
        b70::with_host_cache_copy_batch(g.hc_queue(r), [&] {
            g.hc_visit(r, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                g.hc_copy(r, /*to_dev=*/true, dev_ptr, base + off, bytes, vmm);
            });
        });
    }
    g.hc_after_restore(pos);
    g.hc.hist = entry.tokens;
    g.hc.hist_ok = true;
}
} // namespace mock_hc_glue

struct MockLfm3Graph {
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr size_t kConvChannels = 32;

    MockGraphHostCache hc;
    int max_ctx = 131072;
    int vocab_size = kVocabSize;
    HostCacheKey key{};
    b70::lfm3_hc::ThinkTailTokens think_tail_tokens_{kTestTT};
    size_t last_cut_len_ = 0;
    bool seq_had_picture_ = false;
    bool vision_ = false;
    bool enable_pre_think_cut = true;
    bool protect_cut_prefix = true;
    bool sampling_flag = false;
    bool json_flag = false;
    bool cancel_all_ = false;
    int cancel_trigger_pos_ = -1;
    bool cancel_on_restore_ = false;
    int throw_at_chunk_ = -1;
    bool throw_on_save_ = false;
    bool last_prefill_cancelled_ = false;
    bool last_req_cancelled_ = false;
    bool in_prefill_ = false;
    int prefill_future_tokens_ = 0;
    int cur_pos_ = 0;
    size_t kv_bytes_per_tok_ = 64;

    std::vector<float> conv_state_;
    std::vector<float> decay_;
    std::vector<float> weight_;
    std::vector<uint8_t> kv_blob_;
    MockQueue queue_;

    // Instrumentation counters for negative assertions.
    size_t chunk_calls = 0;
    size_t cut_save_calls = 0;
    size_t saves_attempted = 0;
    size_t saves_succeeded = 0;
    size_t d2h_bytes_copied = 0;
    std::vector<size_t> evaluated_chunk_sizes;

    MockLfm3Graph(bool enabled, size_t max_bytes, size_t min_tokens = 16)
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
        const size_t n = conv_state_.size() * sizeof(float);
        for (size_t i = 0; i < n; ++i) {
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

    bool supports_host_prefill() const noexcept { return hc.active(1) || vision_; }

    // ---- ModelGraphBase cancel / prefill hooks (model_graph.hpp:293-299) ----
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
    int hc_wide_slots() const noexcept { return 1; }
    int hc_ranks() const noexcept { return 1; }
    MockQueue& hc_queue(int /*r*/) { return queue_; }
    HostCacheKey hc_key() const noexcept { return key; }

    void reset() {
        cur_pos_ = 0;
        seq_had_picture_ = false;
        hc.on_reset();
        last_cut_len_ = 0;
        std::fill(conv_state_.begin(), conv_state_.end(), 0.0f);
        kv_blob_.clear();
        in_prefill_ = false;
        prefill_future_tokens_ = 0;
    }

    // ---- hc_visit / hc_copy over live conv state + logical KV prefix rows ----
    template <class Fn>
    size_t hc_visit(int /*r*/, int pos, Fn&& fn) {
        size_t off = 0;
        auto emit = [&](void* p, size_t bytes, bool vmm) {
            if (!p || bytes == 0) return;
            fn(p, off, bytes, vmm);
            off += bytes;
        };
        emit(static_cast<void*>(conv_state_.data()), conv_state_.size() * sizeof(float), false);
        emit(static_cast<void*>(kv_blob_.data()), static_cast<size_t>(pos) * kv_bytes_per_tok_, false);
        return off;
    }

    void hc_copy(int /*r*/, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool /*vmm*/) {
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
        if (!seq_had_picture_) hc.on_tokens(1, tokens, n);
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
        if (!tokens || M <= 0 || M > MAX_PREFILL_CHUNK) throw std::invalid_argument("Invalid LFM3 chunk size");
        if (M > max_ctx - cur_pos_) throw std::out_of_range("LFM3 context limit exceeded");
        if (throw_at_chunk_ >= 0 && static_cast<int>(chunk_calls) == throw_at_chunk_) {
            throw std::runtime_error("injected forward_chunk failure");
        }
        ++chunk_calls;
        evaluated_chunk_sizes.push_back(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) {
            const uint32_t t = static_cast<uint32_t>(tokens[i]);
            const float x = static_cast<float>((t * 2654435761u) % 1021u) * 0.015625f;
            for (size_t c = 0; c < kConvChannels; ++c)
                conv_state_[c] = conv_state_[c] * decay_[c] + x * weight_[c];
        }
        commit_tokens(tokens, M);
        return compute_logits ? predict_next() : -1;
    }

    // Mirrors lfm3_graph.hpp lfm3_save_snapshot.
    bool lfm3_save_snapshot(int32_t next_tok, size_t protected_prefix_len = 0) {
        ++saves_attempted;
        if (throw_on_save_) throw std::runtime_error("injected save failure");
        if (last_req_cancelled()) return false;   // finish_request() of a cancelled request
        if (!hc.active(1) || !hc.hist_ok) return false;
        const int pos = current_pos();
        if (pos <= 0 || pos > max_ctx || static_cast<size_t>(pos) < hc.cache.min_tokens()) return false;
        if (hc.hist.size() != static_cast<size_t>(pos)) return false;
        const HostCacheKey k = hc_key();
        size_t total = 0;
        HostCacheEntry entry;
        try {
            total = hc_visit(0, pos, [](void*, size_t, size_t, bool) noexcept {});
            if (!hc.cache.prepare_slot(k, hc.hist.data(), hc.hist.size(), total, next_tok, protected_prefix_len))
                return false;
            entry.key = k;
            entry.tokens = hc.hist;
            entry.next_tok = next_tok;
            entry.rank_blobs.resize(1);
            entry.rank_blobs[0].resize(total);
        } catch (const std::bad_alloc&) {
            return false;
        }
        b70::with_host_cache_copy_batch(hc_queue(0), [&] {
            uint8_t* base = entry.rank_blobs[0].data();
            const size_t got = hc_visit(0, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                hc_copy(0, /*to_dev=*/false, dev_ptr, base + off, bytes, vmm);
            });
            if (got != total) throw std::logic_error("host cache: snapshot size drift");
        });
        try {
            const bool ok = hc.cache.insert(std::move(entry), protected_prefix_len);
            if (ok) ++saves_succeeded;
            return ok;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    // Mirrors lfm3_graph.hpp lfm3_prefill (incl. CutGuard and exact full-hit cancel poll).
    int32_t lfm3_prefill(const int32_t* tokens, size_t n, int max_chunk) {
        hc.last = {};
        set_last_prefill_cancelled(false);
        last_cut_len_ = 0;
        struct CutGuard {
            size_t& cut;
            bool commit = false;
            ~CutGuard() { if (!commit) cut = 0; }
        } cut_guard{last_cut_len_};
        if (!tokens || n == 0) return -1;
        const int cur = current_pos();
        if (n > static_cast<size_t>(std::max(0, max_ctx - cur)))
            throw std::runtime_error("Context limit exceeded (" + std::to_string(max_ctx) + ")");
        const int eff_chunk = std::max(1, std::min(max_chunk, MAX_PREFILL_CHUNK));
        const size_t derived_cut = (enable_pre_think_cut && hc.active(1) && cur == 0)
                                       ? b70::lfm3_hc::derive_think_cut(tokens, n, think_tail_tokens_, hc.cache.min_tokens())
                                       : 0;
        last_cut_len_ = derived_cut;
        size_t restored = 0;
        int32_t next_tok = -1;
        const bool sampling = sampling_active() || json_active();
        const size_t lookup_n = sampling ? n - 1 : n;
        if (hc.active(1) && cur == 0 && lookup_n > 0) {
            if (const HostCacheEntry* hit = hc.cache.find_longest_prefix(hc_key(), tokens, lookup_n, /*touch=*/true,
                                                                         /*allow_exact_without_next=*/sampling)) {
                const double t0 = b70::now_s();
                try {
                    mock_hc_glue::restore_snapshot(*this, *hit);
                } catch (...) {
                    try { reset(); } catch (...) {}
                    throw;
                }
                if (cancel_on_restore_) cancel_all_ = true;
                hc.last.restore_ms = (b70::now_s() - t0) * 1e3;
                restored = hit->tokens.size();
                if (restored == n) {
                    if (cancel_requested()) {
                        set_last_prefill_cancelled(true);
                        hc.last.restored = restored;
                        hc.last.evaluated = 0;
                        return -1;
                    }
                    next_tok = hit->next_tok;
                }
            }
        }
        if (restored < n) {
            struct FutureGuard {
                MockLfm3Graph& g;
                ~FutureGuard() { g.set_prefill_future_tokens(0); }
            } guard{*this};
            const size_t cut = (derived_cut > restored) ? derived_cut : 0;
            size_t off = restored;
            bool cancelled = false;
            while (off < n && !(cancelled = cancel_requested())) {
                const size_t step = b70::lfm3_hc::next_prefill_chunk_len(off, n, static_cast<size_t>(eff_chunk), cut);
                const bool is_last = (off + step == n);
                const size_t rem = n - (off + step);
                set_prefill_future_tokens(rem > static_cast<size_t>(std::numeric_limits<int>::max())
                                              ? std::numeric_limits<int>::max() : static_cast<int>(rem));
                next_tok = forward_chunk(tokens + off, static_cast<int>(step), is_last);
                off += step;
                if (cut > 0 && off == cut && hc.active(1) && !cancel_requested() &&
                    static_cast<size_t>(current_pos()) == cut) {
                    ++cut_save_calls;
                    const double t0 = b70::now_s();
                    if (lfm3_save_snapshot(/*next_tok=*/-1, /*protected_prefix_len=*/0))
                        hc.last.keep_ms += (b70::now_s() - t0) * 1e3;
                }
            }
            if (cancelled || cancel_requested()) {
                set_last_prefill_cancelled(true);
                hc.last.restored = restored;
                hc.last.evaluated = off - restored;
                return -1;
            }
            if (hc.active(1) && static_cast<size_t>(current_pos()) == static_cast<size_t>(cur) + n) {
                const double t0 = b70::now_s();
                const size_t prot = protect_cut_prefix ? last_cut_len_ : 0;
                if (lfm3_save_snapshot(sampling ? -1 : next_tok, prot))
                    hc.last.keep_ms += (b70::now_s() - t0) * 1e3;
            }
        }
        hc.last.restored = restored;
        hc.last.evaluated = n - restored;
        cut_guard.commit = true;
        return next_tok;
    }

    // Mirrors lfm3_graph.hpp prefill_tokens (incl. PrefillGuard and vision bypass).
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) {
        const int start = cur_pos_;
        struct PrefillGuard {
            MockLfm3Graph& g;
            ~PrefillGuard() { g.in_prefill_ = false; }
        } guard{*this};
        in_prefill_ = true;
        if (vision_ && tokens && n && n <= size_t(max_ctx - start)) {
            bool has_picture = false;
            for (size_t i = 0; i < n && !has_picture; ++i) has_picture = tokens[i] >= vocab_size;
            if (has_picture || seq_had_picture_) {
                seq_had_picture_ = true;
                hc.invalidate();
                last_cut_len_ = 0;
                hc.last = {};
                const size_t chunk_size = size_t(std::clamp(max_chunk, 1, MAX_PREFILL_CHUNK));
                int32_t next_tok = -1;
                for (size_t off = 0; off < n;) {
                    const size_t chunk = std::min(chunk_size, n - off);
                    next_tok = forward_chunk(tokens + off, static_cast<int>(chunk), off + chunk == n);
                    off += chunk;
                }
                hc.last.evaluated = n;
                return next_tok;
            }
        }
        return lfm3_prefill(tokens, n, max_chunk);
    }

    // Mirrors lfm3_graph.hpp:926-935 finish_request (save uses next_tok=-1 and last_cut_len_).
    void finish_request() {
        if (!seq_had_picture_ && hc.active(1)) (void)lfm3_save_snapshot(/*next_tok=*/-1, protect_cut_prefix ? last_cut_len_ : 0);
    }

    // Serve-loop cancel finish wrapper (b70_engine.cpp:2025-2034).
    void finish_cancelled_request_like_server() {
        set_last_req_cancelled(true);
        finish_request();
        set_last_req_cancelled(false);
    }

    void decode_tokens(const std::vector<int32_t>& toks) {
        for (int32_t t : toks) (void)forward_chunk(&t, 1, true);
    }
};

// Independent cold reference over pure token recurrence (no cache, no prefill driver).
struct ColdState {
    std::vector<float> conv = std::vector<float>(MockLfm3Graph::kConvChannels, 0.0f);
    std::vector<float> decay;
    std::vector<float> weight;
    ColdState() : decay(MockLfm3Graph::kConvChannels), weight(MockLfm3Graph::kConvChannels) {
        for (size_t c = 0; c < MockLfm3Graph::kConvChannels; ++c) {
            decay[c] = 0.5f + 0.01f * static_cast<float>(c % 32);
            weight[c] = 0.125f + 0.002f * static_cast<float>(c);
        }
    }
    uint64_t run(const std::vector<int32_t>& toks) {
        for (int32_t t : toks) {
            const float x = static_cast<float>((static_cast<uint32_t>(t) * 2654435761u) % 1021u) * 0.015625f;
            for (size_t c = 0; c < conv.size(); ++c) conv[c] = conv[c] * decay[c] + x * weight[c];
        }
        uint64_t h = 0xcbf29ce484222325ull;
        const auto* p = reinterpret_cast<const uint8_t*>(conv.data());
        for (size_t i = 0; i < conv.size() * sizeof(float); ++i) {
            h ^= uint64_t(p[i]);
            h *= 0x100000001b3ull;
        }
        return h;
    }
};

uint64_t cold_conv_hash(const std::vector<int32_t>& toks) {
    ColdState s;
    return s.run(toks);
}

std::vector<int32_t> make_body(int32_t base, size_t len) {
    std::vector<int32_t> v(len);
    for (size_t i = 0; i < len; ++i) v[i] = base + static_cast<int32_t>(i % 4000);
    return v;
}

void append_vec(std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

std::vector<int32_t> concat(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> out = a;
    append_vec(out, b);
    return out;
}

// Mirrors lfm2_chat_parts + universal_server.py generation tail: historical assistant turns strip think blocks.
std::vector<int32_t> build_lfm2_prompt(const std::vector<std::vector<int32_t>>& user_turns,
                                       const std::vector<std::vector<int32_t>>& assistant_replies,
                                       bool thinking_on) {
    CHECK(user_turns.size() == assistant_replies.size() + 1);
    std::vector<int32_t> out;
    out.push_back(kTokBos);
    for (size_t t = 0; t < user_turns.size(); ++t) {
        out.push_back(kTokImStart);
        out.push_back(kTokUser);
        out.push_back(kTokNewline);
        append_vec(out, user_turns[t]);
        out.push_back(kTokImEnd);
        out.push_back(kTokNewline);
        if (t < assistant_replies.size()) {
            out.push_back(kTokImStart);
            out.push_back(kTokAssistant);
            out.push_back(kTokNewline);
            append_vec(out, assistant_replies[t]);
            out.push_back(kTokImEnd);
            out.push_back(kTokNewline);
        }
    }
    out.push_back(kTokImStart);
    out.push_back(kTokAssistant);
    out.push_back(kTokNewline);
    out.push_back(kTokThinkOpen);
    if (!thinking_on) {
        out.push_back(kTokThinkClose);
        out.push_back(kTokNewline);
    }
    return out;
}

const HostCacheEntry* find_entry_of_size(const MockLfm3Graph& g, const std::vector<int32_t>& full_tokens, size_t len) {
    if (len == 0 || len > full_tokens.size()) return nullptr;
    auto& cache = const_cast<HostPrefixCache&>(g.hc.cache);
    const HostCacheEntry* hit = cache.find_longest_prefix(g.hc_key(), full_tokens.data(), len,
                                                          /*touch=*/false, /*allow_exact_without_next=*/true);
    if (hit && hit->tokens.size() == len) return hit;
    return nullptr;
}

// ---------------------------------------------------------------------------------------------
// Test 5: production-faithful driver tests
// ---------------------------------------------------------------------------------------------
void run_rolling_turns(bool thinking_on, int max_chunk) {
    MockLfm3Graph g(true, 64u << 20, 16);
    const auto u1 = make_body(2000, 8000);
    const auto a1_vis = make_body(12000, 10);
    const auto u2 = make_body(16000, 10);
    const auto a2_vis = make_body(18000, 10);
    const auto u3 = make_body(21000, 10);

    const auto p1 = build_lfm2_prompt({u1}, {}, thinking_on);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1_vis}, thinking_on);
    const auto p3 = build_lfm2_prompt({u1, u2, u3}, {a1_vis, a2_vis}, thinking_on);
    const size_t tail1 = thinking_on ? 1u : 3u;
    const size_t cut1 = p1.size() - tail1;
    const size_t cut2 = p2.size() - tail1;

    // T1: cold.
    g.reset();
    const int32_t n1 = g.prefill_tokens(p1.data(), p1.size(), max_chunk);
    CHECK(!g.in_prefill_);
    CHECK(g.last_cut_len_ == cut1);
    CHECK(g.hc.last.restored == 0 && g.hc.last.evaluated == p1.size());
    CHECK(n1 >= 0);
    CHECK(g.conv_hash() == cold_conv_hash(p1));   // 0-ULP parity vs cold reference
    CHECK(g.prefill_future_tokens_ == 0 && !g.last_prefill_cancelled());
    g.decode_tokens(a1_vis);
    g.finish_request();

    // T2: warm from S_cut, >= 99% cached.
    g.reset();
    const size_t hits_before_t2 = g.hc.cache.hits();
    const int32_t n2 = g.prefill_tokens(p2.data(), p2.size(), max_chunk);
    const double warm2 = static_cast<double>(g.hc.last.restored) / static_cast<double>(p2.size());
    CHECK(g.hc.last.restored == cut1);
    CHECK(warm2 >= 0.99);
    CHECK(g.hc.cache.hits() > hits_before_t2);
    CHECK(n2 >= 0);
    CHECK(g.conv_hash() == cold_conv_hash(p2));
    CHECK(g.last_cut_len_ == cut2);
    g.decode_tokens(a1_vis);   // historical assistant content continues; decode a bit more before finishing
    g.finish_request();

    // T3: warm from S_cut2, >= 99% cached.
    g.reset();
    const size_t hits_before_t3 = g.hc.cache.hits();
    const int32_t n3 = g.prefill_tokens(p3.data(), p3.size(), max_chunk);
    const double warm3 = static_cast<double>(g.hc.last.restored) / static_cast<double>(p3.size());
    CHECK(g.hc.last.restored == cut2);
    CHECK(warm3 >= 0.99);
    CHECK(g.hc.cache.hits() > hits_before_t3);
    CHECK(n3 >= 0);
    CHECK(g.conv_hash() == cold_conv_hash(p3));
    CHECK(g.prefill_future_tokens_ == 0);
    (void)n1;
}

void test_rolling_thinking_off_warm_hits() {
    for (int chunk : {7, 64, 256}) run_rolling_turns(false, chunk);
    report_pass("mock_driver_thinking_off_rolling_T1_T2_T3_warm_hits_0ulp");
}

void test_rolling_thinking_on_warm_hits() {
    for (int chunk : {5, 64, 256}) run_rolling_turns(true, chunk);
    report_pass("mock_driver_thinking_on_rolling_T1_T2_T3_warm_hits_0ulp");
}

void test_greedy_exact_at_cut_never_minus_one() {
    MockLfm3Graph g(true, 64u << 20, 16);
    const auto u1 = make_body(2000, 2000);
    const auto p1 = build_lfm2_prompt({u1}, {}, false);
    const size_t cut = p1.size() - 3;

    const int32_t n1 = g.prefill_tokens(p1.data(), p1.size(), 128);
    CHECK(n1 >= 0);
    CHECK(g.hc.cache.entry_count() == 2);   // S_cut (next_tok=-1) and S_full (next_tok>=0)
    const HostCacheEntry* s_cut = find_entry_of_size(g, p1, cut);
    CHECK(s_cut != nullptr && s_cut->next_tok == -1);
    CHECK(find_entry_of_size(g, p1, p1.size()) != nullptr);
    CHECK(find_entry_of_size(g, p1, p1.size())->next_tok >= 0);

    // Greedy exact lookup with n == S_cut size must NOT accept S_cut's next_tok == -1.
    std::vector<int32_t> exact_cut(p1.begin(), p1.begin() + static_cast<ptrdiff_t>(cut));
    g.reset();
    const size_t chunk_calls_before = g.chunk_calls;
    const int32_t r_cut = g.prefill_tokens(exact_cut.data(), exact_cut.size(), 128);
    CHECK(r_cut >= 0);
    CHECK(g.hc.last.restored == 0);   // S_cut was skipped for greedy exact lookup; rows recomputed
    CHECK(g.chunk_calls > chunk_calls_before);
    CHECK(g.conv_hash() == cold_conv_hash(exact_cut));
    CHECK(g.last_cut_len_ == 0);

    // Greedy exact hit on full P1 uses cached next_tok >= 0 without re-running chunks.
    g.reset();
    const size_t cc = g.chunk_calls;
    const int32_t r_full = g.prefill_tokens(p1.data(), p1.size(), 128);
    CHECK(r_full == n1 && r_full >= 0);
    CHECK(g.hc.last.restored == p1.size() && g.hc.last.evaluated == 0);
    CHECK(g.chunk_calls == cc);
    CHECK(g.conv_hash() == cold_conv_hash(p1));

    CHECK(find_entry_of_size(g, p1, cut) != nullptr && find_entry_of_size(g, p1, cut)->next_tok >= 0);
    report_pass("mock_driver_greedy_exact_match_at_cut_never_returns_minus1");
}

void test_sampling_and_json_lookup_recompute_and_store_minus_one() {
    for (int mode = 0; mode < 2; ++mode) {   // 0 = sampling, 1 = json constraint
        MockLfm3Graph g(true, 64u << 20, 16);
        const auto u1 = make_body(3000, 1000);
        const auto p1 = build_lfm2_prompt({u1}, {}, false);
        const size_t n = p1.size();
        const size_t cut = n - 3;

        // Seed ONLY S_cut (next_tok = -1) using a tight budget + cut protection so S_full is skipped,
        // then grow the budget so the post-recompute save can store S_full.
        const size_t cut_bytes = g.snap_bytes(cut);
        g.hc.cache.configure(true, cut_bytes + 10, 16);
        CHECK(g.prefill_tokens(p1.data(), n, 64) >= 0);
        CHECK(g.hc.cache.entry_count() == 1);
        const HostCacheEntry* seeded_cut = find_entry_of_size(g, p1, cut);
        CHECK(seeded_cut != nullptr && seeded_cut->next_tok == -1);
        CHECK(find_entry_of_size(g, p1, n) == nullptr);

        g.hc.cache.configure(true, 64u << 20, 16);
        g.reset();
        g.sampling_flag = (mode == 0);
        g.json_flag = (mode == 1);
        const int32_t sampled = g.prefill_tokens(p1.data(), n, 128);
        CHECK(sampled >= 0);
        CHECK(g.hc.last.restored == cut);          // lookup_n = n - 1 restored S_cut
        CHECK(g.hc.last.evaluated == n - cut);     // tail recomputed
        CHECK(g.conv_hash() == cold_conv_hash(p1));
        CHECK(sampled != 0 && sampled < g.vocab_size);
        CHECK(sampled != (1000 + static_cast<int32_t>(g.conv_hash() % 50000u)));

        // Stored entry for the full prompt has next_tok == -1 (never a sampled or constrained token).
        const HostCacheEntry* stored_full = find_entry_of_size(g, p1, n);
        CHECK(stored_full != nullptr && stored_full->next_tok == -1);
        CHECK(g.last_cut_len_ == cut);

        // Greedy exact prefill on the SAME cache with S_full(next_tok=-1) MUST refuse S_full,
        // fall back to S_cut (restored == cut), recompute the 3-token tail, and return greedy next_tok >= 0.
        g.reset();
        g.sampling_flag = false;
        g.json_flag = false;
        const int32_t greedy = g.prefill_tokens(p1.data(), n, 128);
        CHECK(greedy >= 0);
        CHECK(g.hc.last.restored == cut);
        CHECK(g.hc.last.evaluated == n - cut);
        CHECK(g.conv_hash() == cold_conv_hash(p1));
        CHECK(greedy == (1000 + static_cast<int32_t>(g.conv_hash() % 50000u)));

        // Also explicitly verify an exact (n - 1) sampling hit (allow_exact_without_next=true):
        // seed an entry of length n - 1 with next_tok == -1, then run sampling on length n.
        MockLfm3Graph g2(true, 64u << 20, 16);
        std::vector<int32_t> prefix_n_minus_1(p1.begin(), p1.end() - 1);
        g2.reset();
        CHECK(g2.prefill_tokens(prefix_n_minus_1.data(), prefix_n_minus_1.size(), 128) >= 0);
        // Save with next_tok = -1 directly (matching a sampled/finish snapshot at n - 1).
        g2.hc.cache.clear();
        CHECK(g2.lfm3_save_snapshot(/*next_tok=*/-1, /*protected_prefix_len=*/0));
        const HostCacheEntry* s_nm1 = find_entry_of_size(g2, p1, n - 1);
        CHECK(s_nm1 != nullptr && s_nm1->next_tok == -1);

        g2.reset();
        g2.sampling_flag = (mode == 0);
        g2.json_flag = (mode == 1);
        const int32_t s_exact_nm1 = g2.prefill_tokens(p1.data(), n, 128);
        CHECK(s_exact_nm1 >= 0);
        CHECK(g2.hc.last.restored == n - 1);
        CHECK(g2.hc.last.evaluated == 1);
        CHECK(g2.conv_hash() == cold_conv_hash(p1));
        const HostCacheEntry* g2_full = find_entry_of_size(g2, p1, n);
        CHECK(g2_full != nullptr && g2_full->next_tok == -1);
    }
    report_pass("mock_driver_sampling_json_lookup_n_minus1_restores_cut_stores_next_tok_minus1");
}

void test_tight_64k_budget_protection_and_contrast() {
    // Exact 1024/572 ratio: choose u1 so one_snap is an exact multiple of 572 bytes, then budget = 1024/572 * one_snap.
    // With conv bytes = 128 and 64 B/token: cut1 = 4002 -> one_snap = 128 + 64*4002 = 256256 = 572 * 448 bytes,
    // and budget = 448 * 1024 = 458752 units (exact ratio 1024:572 = 1.79020979x, fits 1 snapshot but never 2).
    const auto u1 = make_body(5000, 3993);
    const auto a1_vis = make_body(12000, 12);
    const auto u2 = make_body(14000, 12);
    const auto a2_vis = make_body(16000, 12);
    const auto u3 = make_body(18000, 12);

    const auto p1 = build_lfm2_prompt({u1}, {}, false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1_vis}, false);
    const auto p3 = build_lfm2_prompt({u1, u2, u3}, {a1_vis, a2_vis}, false);
    const size_t cut1 = p1.size() - 3;
    const size_t cut2 = p2.size() - 3;
    CHECK(cut1 == 4002);

    const auto one_snap = static_cast<size_t>(128u + 64u * cut1);
    const size_t budget = (one_snap / 572u) * 1024u;
    CHECK(one_snap % 572u == 0);
    CHECK(budget * 572u == one_snap * 1024u);   // exact 1024/572 ratio, no rounding
    CHECK(double(budget) / double(one_snap) > 1.7902 - 1e-9 && double(budget) / double(one_snap) < 1.7903);

    MockLfm3Graph g(true, budget, 16);
    CHECK(g.snap_bytes(cut1) <= budget);
    CHECK(2u * g.snap_bytes(cut1) > budget);
    CHECK(g.snap_bytes(p1.size()) + g.snap_bytes(cut1) > budget);   // 2 snapshots never fit

    // T1 cold: S_cut saved; post-prefill S_full and finish_request save are BOTH blocked by cut protection.
    g.reset();
    CHECK(g.prefill_tokens(p1.data(), p1.size(), 256) >= 0);
    CHECK(g.hc.cache.entry_count() == 1);
    CHECK(g.hc.cache.skips_protected() >= 1);
    const size_t skips_after_t1_prefill = g.hc.cache.skips_protected();
    g.decode_tokens(a1_vis);
    g.finish_request();
    CHECK(g.hc.cache.skips_protected() > skips_after_t1_prefill);
    CHECK(g.hc.cache.entry_count() == 1);
    CHECK(g.hc.cache.used_bytes() <= g.hc.cache.max_bytes());

    // T2: warm hit on S_cut (#811 protection preserved S_cut through T1 saves) and 0-ULP parity.
    g.reset();
    const int32_t r2 = g.prefill_tokens(p2.data(), p2.size(), 256);
    CHECK(g.hc.last.restored == cut1);
    CHECK(static_cast<double>(g.hc.last.restored) / double(p2.size()) >= 0.99);
    CHECK(r2 >= 0 && g.conv_hash() == cold_conv_hash(p2));
    g.decode_tokens(a2_vis);
    g.finish_request();
    CHECK(g.hc.cache.used_bytes() <= g.hc.cache.max_bytes());

    // T3: ALSO warm hit (now on S_cut2 saved during T2) with 0-ULP parity.
    g.reset();
    const size_t hits_before_t3 = g.hc.cache.hits();
    const int32_t r3 = g.prefill_tokens(p3.data(), p3.size(), 256);
    CHECK(g.hc.last.restored == cut2);
    CHECK(static_cast<double>(g.hc.last.restored) / double(p3.size()) >= 0.99);
    CHECK(g.hc.cache.hits() > hits_before_t3);
    CHECK(r3 >= 0 && g.conv_hash() == cold_conv_hash(p3));
    CHECK(g.hc.cache.used_bytes() <= g.hc.cache.max_bytes());

    // Contrast control: same budget, protect=false -> S_cut self-evicted during T1; T2 restored == 0.
    MockLfm3Graph unprot(true, budget, 16);
    unprot.protect_cut_prefix = false;
    unprot.reset();
    CHECK(unprot.prefill_tokens(p1.data(), p1.size(), 256) >= 0);
    unprot.decode_tokens(a1_vis);
    unprot.finish_request();
    unprot.reset();
    CHECK(unprot.prefill_tokens(p2.data(), p2.size(), 256) >= 0);
    CHECK(unprot.hc.last.restored == 0);
    report_pass("mock_driver_tight_1024_to_572_lru_ratio_protects_cut_warm_T2_T3_vs_unprotected_miss");
}

void test_issue_817_c1_aborted_prefill_exact_hit_retry() {
    MockLfm3Graph g(true, 130000, 16);
    const auto u1 = make_body(10000, 1000);
    const auto a1_vis = make_body(12000, 12);
    const auto u2 = make_body(13000, 40);
    const auto p1 = build_lfm2_prompt({u1}, {}, false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1_vis}, false);
    CHECK(p1.size() == 1012);
    const size_t cut = p1.size() - 3;   // 1009
    CHECK(cut == 1009);
    CHECK(g.snap_bytes(cut) + g.snap_bytes(p1.size() + 1) <= 130000);   // cut + decode coexist
    CHECK(g.snap_bytes(cut) + g.snap_bytes(p1.size()) <= 130000);       // cut + full coexist

    // R1 prefills P1 (saves cut and n), aborts before finish_request.
    g.reset();
    const int32_t r1_next = g.prefill_tokens(p1.data(), p1.size(), 256);
    CHECK(r1_next >= 0);
    CHECK(g.hc.cache.entry_count() == 2);
    CHECK(find_entry_of_size(g, p1, cut) != nullptr);
    CHECK(find_entry_of_size(g, p1, p1.size()) != nullptr);
    // Aborted before finish_request: no serve-loop finish save; next request starts from cur_pos == 0 via reset().
    g.reset();
    CHECK(g.hc.cache.entry_count() == 2);

    // R2 retries exact P1: restored == n, evaluated == 0, skips chunk loop yet retains last_cut_len_ == cut.
    const size_t chunks_before = g.chunk_calls;
    const size_t saves_before = g.saves_attempted;
    const int32_t r2_next = g.prefill_tokens(p1.data(), p1.size(), 256);
    CHECK(r2_next == r1_next && r2_next >= 0);
    CHECK(g.hc.last.restored == p1.size());
    CHECK(g.hc.last.evaluated == 0);
    CHECK(g.chunk_calls == chunks_before);
    CHECK(g.saves_attempted == saves_before);
    CHECK(g.last_cut_len_ == cut);
    CHECK(g.conv_hash() == cold_conv_hash(p1));

    // R2 decodes 1 token and calls finish_request() -> protects cut, evicts n (keeping S_{n+1} and S_cut).
    const int32_t one_decode = 7777;
    g.decode_tokens({one_decode});
    const uint64_t after_decode_hash = g.conv_hash();
    const size_t evictions_before = g.hc.cache.evictions();
    g.finish_request();
    CHECK(g.hc.cache.evictions() > evictions_before);
    CHECK(g.hc.cache.entry_count() == 2);
    CHECK(find_entry_of_size(g, p1, cut) != nullptr);
    CHECK(find_entry_of_size(g, p1, p1.size()) == nullptr);   // n evicted
    // Cache state untouched by the lookup verification; device state still matches cold decode.
    CHECK(g.conv_hash() == after_decode_hash);

    // P2 hits cut warm with 0-ULP parity.
    g.reset();
    const int32_t p2_next = g.prefill_tokens(p2.data(), p2.size(), 256);
    CHECK(p2_next >= 0);
    CHECK(g.hc.last.restored == cut);
    CHECK(g.hc.last.evaluated == p2.size() - cut);
    CHECK(g.conv_hash() == cold_conv_hash(p2));
    const size_t cut2 = p2.size() - 3;
    CHECK(g.last_cut_len_ == cut2);

    // Cut-hit dedup on P2 retry: under this cap S_cut2 was saved and S_n2 skipped (protected); retry restores S_cut2,
    // derives the same cut2 (== restored), runs no cut re-capture and leaves entry count/dedup unchanged.
    CHECK(find_entry_of_size(g, p2, cut2) != nullptr);
    CHECK(find_entry_of_size(g, p2, p2.size()) == nullptr);
    g.reset();
    const size_t cut_saves_before = g.cut_save_calls;
    const size_t d2h_before_retry = g.d2h_bytes_copied;
    const size_t chunks_before_retry = g.chunk_calls;
    const size_t entries_before_retry = g.hc.cache.entry_count();
    const int32_t p2_retry_next = g.prefill_tokens(p2.data(), p2.size(), 256);
    CHECK(p2_retry_next >= 0);
    CHECK(g.hc.last.restored == cut2);
    CHECK(g.hc.last.evaluated == p2.size() - cut2);
    CHECK(g.last_cut_len_ == cut2);
    CHECK(g.cut_save_calls == cut_saves_before);   // dedup: no re-save of cut when already restored from it
    CHECK(g.d2h_bytes_copied == d2h_before_retry); // zero redundant D2H copies on cut-hit retry
    CHECK(g.chunk_calls > chunks_before_retry);
    CHECK(g.hc.cache.entry_count() == entries_before_retry);
    CHECK(g.conv_hash() == cold_conv_hash(p2));

    // Verify zero redundant D2H copies on exact full-hit replay and on cut-hit retry.
    MockLfm3Graph dedup_g(true, 64u << 20, 16);
    dedup_g.reset();
    dedup_g.prefill_tokens(p1.data(), p1.size(), 256);
    const size_t cnt = dedup_g.hc.cache.entry_count();
    const size_t d2h_after_cold = dedup_g.d2h_bytes_copied;
    const size_t saves_after_cold = dedup_g.saves_attempted;
    CHECK(cnt == 2);
    CHECK(d2h_after_cold == dedup_g.snap_bytes(cut) + dedup_g.snap_bytes(p1.size()));
    dedup_g.reset();
    dedup_g.prefill_tokens(p1.data(), p1.size(), 256);
    CHECK(dedup_g.hc.cache.entry_count() == cnt);
    CHECK(dedup_g.d2h_bytes_copied == d2h_after_cold);
    CHECK(dedup_g.saves_attempted == saves_after_cold);
    report_pass("mock_driver_issue_817_c1_exact_hit_retry_finish_protect_cut_dedup");
}

void test_cancel_before_and_after_cut() {
    const auto body = make_body(1000, 600);
    std::vector<int32_t> prompt = body;
    prompt.push_back(kTokThinkOpen);
    prompt.push_back(kTokThinkClose);
    prompt.push_back(kTokNewline);
    const size_t n = prompt.size();   // 603
    const size_t cut = 600;

    // 1) Cancel BEFORE cut (triggered while cur_pos crosses 300, well before cut=600).
    {
        MockLfm3Graph g(true, 64u << 20, 16);
        g.cancel_trigger_pos_ = 300;
        const int32_t r = g.prefill_tokens(prompt.data(), n, 256);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.cache.entry_count() == 0);
        CHECK(g.saves_succeeded == 0);
        CHECK(g.prefill_future_tokens_ == 0);   // FutureGuard reset the hint
        CHECK(!g.in_prefill_);                  // PrefillGuard reset prefill flag
        CHECK(g.hc.last.evaluated == static_cast<size_t>(g.current_pos()));
        const size_t d2h_before = g.d2h_bytes_copied;
        g.finish_cancelled_request_like_server();   // last_req_cancelled=true skips finish_request save
        CHECK(g.d2h_bytes_copied == d2h_before);
        CHECK(g.hc.cache.entry_count() == 0);
        CHECK(g.last_prefill_cancelled());
    }

    // 2) Cancel AFTER cut during the think tail: cut snapshot was saved, post-prefill save skipped,
    //    last_cut_len_ cleared, second cancel poll catches X during the last chunk.
    {
        MockLfm3Graph g(true, 64u << 20, 16);
        g.cancel_trigger_pos_ = static_cast<int>(cut + 1);   // becomes true during final [cut, n) chunk
        const int32_t r = g.prefill_tokens(prompt.data(), n, 256);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.cache.entry_count() == 1);   // only S_cut survived
        CHECK(find_entry_of_size(g, prompt, cut) != nullptr);
        CHECK(find_entry_of_size(g, prompt, n) == nullptr);   // post-prefill save skipped
        CHECK(g.saves_succeeded == 1);
        CHECK(g.prefill_future_tokens_ == 0);
        const size_t d2h_before = g.d2h_bytes_copied;
        g.finish_cancelled_request_like_server();
        CHECK(g.d2h_bytes_copied == d2h_before);   // finish_request save skipped on cancelled request
        CHECK(g.hc.cache.entry_count() == 1);
    }

    // 3) Cancel landing exactly at cut: !cancel_requested() guard blocks even the cut snapshot.
    {
        MockLfm3Graph g(true, 64u << 20, 16);
        g.cancel_trigger_pos_ = static_cast<int>(cut);
        const int32_t r = g.prefill_tokens(prompt.data(), n, 256);
        CHECK(r == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.cache.entry_count() == 0);
        CHECK(g.prefill_future_tokens_ == 0);
    }
    report_pass("mock_driver_cancel_before_and_after_cut_skips_post_and_finish_saves");
}

void test_continuation_cur_pos_nonzero_clears_cut() {
    MockLfm3Graph g(true, 64u << 20, 16);
    const auto p1 = build_lfm2_prompt({make_body(2000, 800)}, {}, false);
    CHECK(g.prefill_tokens(p1.data(), p1.size(), 128) >= 0);
    const int cur = g.current_pos();
    CHECK(cur == static_cast<int>(p1.size()) && cur > 0);

    // Continuation tokens also end in a think tail, which must NOT create a cut when cur > 0.
    std::vector<int32_t> cont = make_body(30000, 150);
    cont.push_back(kTokThinkOpen);
    cont.push_back(kTokThinkClose);
    cont.push_back(kTokNewline);
    const size_t cut_saves_before = g.cut_save_calls;
    const int32_t next = g.prefill_tokens(cont.data(), cont.size(), 64);
    CHECK(next >= 0);
    CHECK(g.last_cut_len_ == 0);
    CHECK(g.hc.last.restored == 0);   // no host-cache restore on continuation
    CHECK(g.hc.last.evaluated == cont.size());
    CHECK(g.cut_save_calls == cut_saves_before);
    CHECK(g.current_pos() == cur + static_cast<int>(cont.size()));
    CHECK(g.conv_hash() == cold_conv_hash(concat(p1, cont)));

    const std::vector<int32_t> all = concat(p1, cont);
    const size_t spurious_cut_pos = static_cast<size_t>(cur) + cont.size() - 3;
    CHECK(find_entry_of_size(g, all, spurious_cut_pos) == nullptr);
    report_pass("mock_driver_continuation_cur_pos_nonzero_no_restore_no_spurious_cut");
}

void test_dspark_host_cache_off_guard() {
    MockLfm3Graph g(false, 0, 16);
    g.hc.cache.configure(false, 0);   // Lfm3Graph DSpark setup: hc.cache.configure(false, 0)
    g.hc.on_reset();
    g.last_cut_len_ = 0;
    CHECK(!g.hc.active(1));
    CHECK(!g.supports_host_prefill());
    CHECK(g.hc.cache.entry_count() == 0 && g.hc.cache.used_bytes() == 0);

    const auto u1 = make_body(2000, 500);
    const auto a1 = make_body(9000, 10);
    const auto u2 = make_body(12000, 10);
    const auto p1 = build_lfm2_prompt({u1}, {}, false);
    const auto p2 = build_lfm2_prompt({u1, u2}, {a1}, false);

    CHECK(g.prefill_tokens(p1.data(), p1.size(), 128) >= 0);
    CHECK(g.last_cut_len_ == 0);
    CHECK(g.hc.last.restored == 0 && g.hc.last.evaluated == p1.size());
    CHECK(g.conv_hash() == cold_conv_hash(p1));
    g.decode_tokens(a1);
    g.finish_request();
    g.reset();
    CHECK(g.prefill_tokens(p2.data(), p2.size(), 128) >= 0);
    CHECK(g.hc.last.restored == 0);
    CHECK(g.hc.cache.entry_count() == 0);
    CHECK(g.hc.cache.used_bytes() == 0);
    CHECK(g.conv_hash() == cold_conv_hash(p2));
    report_pass("mock_driver_dspark_host_cache_off_guard_zero_entries_zero_bytes");
}

void test_vision_seq_had_picture_bypass() {
    MockLfm3Graph g(true, 64u << 20, 16);
    g.vision_ = true;
    g.vocab_size = 64000;
    CHECK(g.supports_host_prefill());

    // Pre-populate cache with a normal text prompt containing a think tail (runs host-cache path).
    auto base_prompt = build_lfm2_prompt({make_body(2000, 300)}, {}, false);
    CHECK(g.prefill_tokens(base_prompt.data(), base_prompt.size(), 128) >= 0);
    CHECK(g.hc.cache.entry_count() > 0);
    const size_t entries_before = g.hc.cache.entry_count();
    g.reset();
    CHECK(!g.seq_had_picture_);

    // Picture prompt whose leading tokens match the cached cut prefix: without bypass it would restore S_cut.
    const size_t cached_cut = base_prompt.size() - 3;
    std::vector<int32_t> vis_prompt(base_prompt.begin(), base_prompt.begin() + static_cast<ptrdiff_t>(cached_cut));
    const int32_t picture_ids[] = {g.vocab_size + 100, g.vocab_size + 101, g.vocab_size + 102};
    for (int32_t p : picture_ids) vis_prompt.push_back(p);
    const auto extra = make_body(30000, 60);
    append_vec(vis_prompt, extra);
    vis_prompt.push_back(kTokThinkOpen);
    vis_prompt.push_back(kTokThinkClose);
    vis_prompt.push_back(kTokNewline);

    const size_t d2h_before = g.d2h_bytes_copied;
    const int32_t vn = g.prefill_tokens(vis_prompt.data(), vis_prompt.size(), 128);
    CHECK(vn >= 0);
    CHECK(g.seq_had_picture_);
    CHECK(g.last_cut_len_ == 0);
    CHECK(g.hc.last.restored == 0);   // restore skipped despite matching cached S_cut
    CHECK(g.hc.last.evaluated == vis_prompt.size());
    CHECK(!g.hc.hist_ok);             // hc.invalidate() cleared token-history validity
    CHECK(g.d2h_bytes_copied == d2h_before);   // no prefill snapshot saves
    CHECK(g.conv_hash() == cold_conv_hash(vis_prompt));

    g.finish_request();
    CHECK(g.d2h_bytes_copied == d2h_before);   // finish_request skips save when seq_had_picture_
    CHECK(g.hc.cache.entry_count() == entries_before);

    // Subsequent sequence rows with seq_had_picture_ set also bypass host cache and clear any stale cut marker.
    g.last_cut_len_ = 99;
    const auto more = make_body(40000, 40);
    CHECK(g.prefill_tokens(more.data(), more.size(), 32) >= 0);
    CHECK(g.seq_had_picture_ && g.last_cut_len_ == 0);
    CHECK(g.hc.last.restored == 0 && g.hc.last.evaluated == more.size());
    g.finish_request();
    CHECK(g.d2h_bytes_copied == d2h_before);
    CHECK(g.hc.cache.entry_count() == entries_before);
    report_pass("mock_driver_vision_seq_had_picture_bypass_clears_cut_skips_restore_and_save");
}

void test_negative_mutations_fail_expected_tests() {
    // Mutation A: disabling cut protection must fail the tight 64K budget test (restored == 0 on T2).
    {
        const auto p1 = build_lfm2_prompt({make_body(5000, 3993)}, {}, false);
        const auto p2 = build_lfm2_prompt({make_body(5000, 3993), make_body(14000, 12)},
                                          {make_body(12000, 12)}, false);
        const size_t cut1 = p1.size() - 3;
        const size_t budget = ((128u + 64u * cut1) / 572u) * 1024u;
        MockLfm3Graph g(true, budget, 16);
        g.protect_cut_prefix = false;
        g.prefill_tokens(p1.data(), p1.size(), 256);
        g.decode_tokens(make_body(12000, 12));
        g.finish_request();
        g.reset();
        CHECK(g.prefill_tokens(p2.data(), p2.size(), 256) >= 0);
        CHECK(g.hc.last.restored == 0);   // negative check: mutation breaks T2 warm hit
    }

    // Mutation B: disabling pre-think cut gives restored == 0 on thinking=off T2 (generous budget).
    {
        const auto p1 = build_lfm2_prompt({make_body(5000, 4000)}, {}, false);
        const auto p2 = build_lfm2_prompt({make_body(5000, 4000), make_body(14000, 12)},
                                          {make_body(12000, 12)}, false);
        MockLfm3Graph g(true, 64u << 20, 16);
        g.enable_pre_think_cut = false;
        g.prefill_tokens(p1.data(), p1.size(), 256);
        CHECK(g.last_cut_len_ == 0);
        g.decode_tokens(make_body(12000, 12));
        g.finish_request();
        g.reset();
        CHECK(g.prefill_tokens(p2.data(), p2.size(), 256) >= 0);
        CHECK(g.hc.last.restored == 0);   // negative check: no cut snapshot -> T2 misses
    }
    report_pass("negative_mutations_disable_cut_protection_or_prethink_cut_break_warm_hits");
}

void test_thread_safety_pure_functions_tsan() {
    const std::vector<uint8_t> gguf = make_gpt2_gguf(3, {"a", "\xC4\x8A", "<think>", "</think>"}, false, true);
    const auto expected_tt = b70::lfm3_hc::scan_gguf_think_tail_tokens(gguf.data(), gguf.size(), 0);
    CHECK(same_tokens(expected_tt, 2, 3, 1));

    const std::vector<int32_t> toks = {100, 200, 300, expected_tt.open, expected_tt.close, expected_tt.newline};
    const size_t n = toks.size();
    constexpr int kThreads = 4;
    constexpr int kIters = 4000;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> failures{0};

    auto worker = [&](int /*tid*/) {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        for (int it = 0; it < kIters; ++it) {
            const auto got = b70::lfm3_hc::scan_gguf_think_tail_tokens(gguf.data(), gguf.size(), 0);
            if (!same_tokens(got, expected_tt.open, expected_tt.close, expected_tt.newline))
                failures.fetch_add(1, std::memory_order_relaxed);
            if (b70::lfm3_hc::detect_transient_think_tail(toks.data(), n, expected_tt) != 3)
                failures.fetch_add(1, std::memory_order_relaxed);
            if (b70::lfm3_hc::derive_think_cut(toks.data(), n, expected_tt, 3) != 3)
                failures.fetch_add(1, std::memory_order_relaxed);
            for (size_t off = 0; off < n;) {
                const size_t step = b70::lfm3_hc::next_prefill_chunk_len(off, n, 2, 3);
                if (step == 0 || off + step > n || (off < 3 && off + step > 3)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                off += step;
            }
            // Also exercise vocab clamping concurrently on the same immutable image.
            if (!same_tokens(b70::lfm3_hc::scan_gguf_think_tail_tokens(gguf.data(), gguf.size(), 2), -1, -1, 1))
                failures.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::array<std::thread, kThreads> threads;
    for (int t = 0; t < kThreads; ++t) threads[static_cast<size_t>(t)] = std::thread(worker, t);
    while (ready.load(std::memory_order_acquire) != kThreads) std::this_thread::yield();
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();
    CHECK(failures.load(std::memory_order_relaxed) == 0);
    report_pass("thread_safety_4_threads_concurrent_readonly_scanner_and_policy_functions");
}

void test_exact_hit_cancel_and_exception_cleanup() {
    const auto u1 = make_body(4000, 600);
    const auto p1 = build_lfm2_prompt({u1}, {}, false);
    const size_t n = p1.size();

    // 1) Cancellation arriving during exact full-hit restore must return -1, mark cancelled, and clear last_cut_len_.
    {
        MockLfm3Graph g(true, 64u << 20, 16);
        CHECK(g.prefill_tokens(p1.data(), n, 256) >= 0);
        g.reset();
        g.cancel_on_restore_ = true;
        const size_t d2h_before = g.d2h_bytes_copied;
        CHECK(g.prefill_tokens(p1.data(), n, 256) == -1);
        CHECK(g.last_prefill_cancelled());
        CHECK(g.last_cut_len_ == 0);
        CHECK(g.hc.last.restored == n && g.hc.last.evaluated == 0);
        g.finish_cancelled_request_like_server();
        CHECK(g.d2h_bytes_copied == d2h_before);
    }

    // 2) Exception thrown during forward_chunk clears last_cut_len_ via CutGuard.
    {
        MockLfm3Graph g(true, 64u << 20, 16);
        g.throw_at_chunk_ = 0;
        bool threw = false;
        try {
            (void)g.prefill_tokens(p1.data(), n, 256);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw && g.last_cut_len_ == 0);
    }

    // 3) Exception thrown during lfm3_save_snapshot clears last_cut_len_ via CutGuard.
    {
        MockLfm3Graph g(true, 64u << 20, 16);
        g.throw_on_save_ = true;
        bool threw = false;
        try {
            (void)g.prefill_tokens(p1.data(), n, 256);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw && g.last_cut_len_ == 0);
    }

    report_pass("mock_driver_exact_hit_cancel_and_exception_cleanup");
}

} // namespace

int main() {
    // 1. GGUF scanner.
    test_gguf_gpt2_and_first_match_wins();
    test_gguf_non_gpt2_newline_fallbacks();
    test_gguf_vocab_size_clamping();
    test_gguf_skips_all_wire_types_and_arrays();
    test_gguf_malformed_fail_closed();

    // 2-4. Policy helpers.
    test_detect_transient_think_tail();
    test_derive_think_cut();
    test_next_prefill_chunk_len();

    // 5. Production-faithful mock Lfm3Graph driver.
    test_rolling_thinking_off_warm_hits();
    test_rolling_thinking_on_warm_hits();
    test_greedy_exact_at_cut_never_minus_one();
    test_sampling_and_json_lookup_recompute_and_store_minus_one();
    test_tight_64k_budget_protection_and_contrast();
    test_issue_817_c1_aborted_prefill_exact_hit_retry();
    test_cancel_before_and_after_cut();
    test_exact_hit_cancel_and_exception_cleanup();
    test_continuation_cur_pos_nonzero_clears_cut();
    test_dspark_host_cache_off_guard();
    test_vision_seq_had_picture_bypass();
    test_negative_mutations_fail_expected_tests();
    test_thread_safety_pure_functions_tsan();

    std::printf("ALL LFM3 HOST CACHE THINK TAIL CPU TESTS PASSED (0 failures, 0 skipped)\n");
    return 0;
}
