// Standalone pure-C++20 host tests for Wave [steve-b70s-nemochonk-host-prefix-cache]:
// nemochonk_hc snapshot layout, GGUF [THINK]/[/THINK] scan, think-tail cut, prefill chunk rule,
// and HostPrefixCache integration contracts (df2_valid_from MTP flag, #811 prompt protection,
// allow_exact_without_next, key isolation, and 4-thread TSan stress on separate cache instances).
//
// Zero SYCL, zero GPU. Build & run from repository root:
//   ASan+UBSan (one line):
//     g++ -std=c++20 -O2 -g -DB70_SHARED_HOST_ONLY -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -I arcane/include -I arcane/include/runtime arcane/tests/test_nemochonk_hc_cpu.cpp -o /tmp/w_nchc/test_nemochonk_hc_asan
//     /tmp/w_nchc/test_nemochonk_hc_asan
//   TSan (one line):
//     g++ -std=c++20 -O1 -g -DB70_SHARED_HOST_ONLY -Wall -Wextra -Werror -pthread -fsanitize=thread -fno-omit-frame-pointer -I arcane/include -I arcane/include/runtime arcane/tests/test_nemochonk_hc_cpu.cpp -o /tmp/w_nchc/test_nemochonk_hc_tsan
//     setarch $(uname -m) -R /tmp/w_nchc/test_nemochonk_hc_tsan

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif

#include "../src/models/nemochonk_hc_policy.hpp"
#include "runtime/xe2_host_cache.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace nhc = b70::nemochonk_hc;

uint64_t g_checks_passed = 0;
uint64_t g_checks_failed = 0;
uint64_t g_suites_passed = 0;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (cond) {                                                                                              \
            ++g_checks_passed;                                                                                   \
        } else {                                                                                                 \
            ++g_checks_failed;                                                                                   \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
        }                                                                                                        \
    } while (0)

void begin_suite(const char* name) {
    std::printf("[RUN ] %s\n", name);
    std::fflush(stdout);
}

void end_suite(const char* name, uint64_t failed_before) {
    if (g_checks_failed == failed_before) {
        ++g_suites_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s (%llu new failures)\n", name,
                    static_cast<unsigned long long>(g_checks_failed - failed_before));
    }
    std::fflush(stdout);
}

constexpr size_t kMiB = size_t{1024} * size_t{1024};
constexpr int kNAttn = 8;
constexpr size_t kHeadDim = 256;
constexpr size_t kDsaDim = 128;
constexpr size_t kStateElems = size_t{32} * 24 * 128 * 64;   // 6,291,456
constexpr size_t kConvElems = size_t{32} * 3 * 16896;        // 1,622,016
constexpr size_t kEmbd = 3072;

// ---------------------------------------------------------------------------------------------
// 1. compute_nemochonk_hc_layout
// ---------------------------------------------------------------------------------------------

struct ExpectedLayout {
    bool ok = true;
    size_t kv_k_off = 0, kv_k_b = 0;
    size_t kv_v_off = 0, kv_v_b = 0;
    size_t kv_ix_off = 0, kv_ix_b = 0;
    size_t layer_stride = 0;
    size_t state_off = 0, state_b = 0;
    size_t conv_off = 0, conv_b = 0;
    size_t mtp_k_off = 0, mtp_k_b = 0;
    size_t mtp_v_off = 0, mtp_v_b = 0;
    size_t mtp_ix_off = 0, mtp_ix_b = 0;
    size_t mtp_h_off = 0, mtp_h_b = 0;
    size_t total = 0;
};

// Independent oracle using 64-bit arithmetic (only called with non-overflowing test dimensions).
ExpectedLayout expected_layout(int pos, int layers, size_t head_dim, size_t dsa_dim, size_t state_elems,
                               size_t conv_elems, bool include_mtp, size_t embd) {
    ExpectedLayout e;
    const uint64_t rows = static_cast<uint64_t>(pos);
    uint64_t cur = 0;
    if (layers > 0) {
        e.kv_k_off = 0;
        e.kv_k_b = static_cast<size_t>(rows * head_dim * 2);
        cur += e.kv_k_b;
        e.kv_v_off = static_cast<size_t>(cur);
        e.kv_v_b = static_cast<size_t>(rows * head_dim * 2);
        cur += e.kv_v_b;
        e.kv_ix_off = static_cast<size_t>(cur);
        e.kv_ix_b = static_cast<size_t>(rows * dsa_dim * 2);
        cur += e.kv_ix_b;
        e.layer_stride = static_cast<size_t>(cur);
        cur *= static_cast<uint64_t>(layers);
    }
    e.state_off = static_cast<size_t>(cur);
    e.state_b = state_elems * 4;
    cur += e.state_b;
    e.conv_off = static_cast<size_t>(cur);
    e.conv_b = conv_elems * 4;
    cur += e.conv_b;
    if (include_mtp) {
        e.mtp_k_off = static_cast<size_t>(cur);
        e.mtp_k_b = static_cast<size_t>((rows - 1) * head_dim * 2);
        cur += e.mtp_k_b;
        e.mtp_v_off = static_cast<size_t>(cur);
        e.mtp_v_b = static_cast<size_t>((rows - 1) * head_dim * 2);
        cur += e.mtp_v_b;
        e.mtp_ix_off = static_cast<size_t>(cur);
        e.mtp_ix_b = static_cast<size_t>((rows - 1) * dsa_dim * 2);
        cur += e.mtp_ix_b;
        e.mtp_h_off = static_cast<size_t>(cur);
        e.mtp_h_b = embd * 4;
        cur += e.mtp_h_b;
    }
    e.total = static_cast<size_t>(cur);
    return e;
}

void check_matches_expected(const nhc::Layout& l, const ExpectedLayout& e) {
    CHECK(l.ok == e.ok);
    CHECK(l.kv_k.offset == e.kv_k_off && l.kv_k.bytes == e.kv_k_b);
    CHECK(l.kv_v.offset == e.kv_v_off && l.kv_v.bytes == e.kv_v_b);
    CHECK(l.kv_ix.offset == e.kv_ix_off && l.kv_ix.bytes == e.kv_ix_b);
    CHECK(l.layer_stride == e.layer_stride);
    CHECK(l.state.offset == e.state_off && l.state.bytes == e.state_b);
    CHECK(l.conv_state.offset == e.conv_off && l.conv_state.bytes == e.conv_b);
    CHECK(l.mtp_k.offset == e.mtp_k_off && l.mtp_k.bytes == e.mtp_k_b);
    CHECK(l.mtp_v.offset == e.mtp_v_off && l.mtp_v.bytes == e.mtp_v_b);
    CHECK(l.mtp_ix.offset == e.mtp_ix_off && l.mtp_ix.bytes == e.mtp_ix_b);
    CHECK(l.mtp_h.offset == e.mtp_h_off && l.mtp_h.bytes == e.mtp_h_b);
    CHECK(l.total_bytes == e.total);
}

void check_rejected_zeroed(const nhc::Layout& l) {
    CHECK(!l.ok);
    CHECK(l.total_bytes == 0 && l.layer_stride == 0);
    CHECK(l.kv_k.bytes == 0 && l.kv_v.bytes == 0 && l.kv_ix.bytes == 0);
    CHECK(l.state.bytes == 0 && l.conv_state.bytes == 0);
    CHECK(l.mtp_k.bytes == 0 && l.mtp_v.bytes == 0 && l.mtp_ix.bytes == 0 && l.mtp_h.bytes == 0);
}

// Mirrors hc_visit in nemochonk_graph.hpp: per-layer offsets relative to i * layer_stride, then
// state/conv/MTP offsets from blob start, emitting only non-empty sections in visit order.
std::vector<std::pair<size_t, size_t>> visit_spans(const nhc::Layout& l, int n_attn_layers, bool include_mtp) {
    std::vector<std::pair<size_t, size_t>> spans;
    const auto add = [&](const nhc::Section& s, size_t base) {
        if (s.bytes > 0) spans.emplace_back(base + s.offset, s.bytes);
    };
    for (int i = 0; i < n_attn_layers; ++i) {
        const size_t base = static_cast<size_t>(i) * l.layer_stride;
        add(l.kv_k, base);
        add(l.kv_v, base);
        add(l.kv_ix, base);
    }
    add(l.state, 0);
    add(l.conv_state, 0);
    if (include_mtp) {
        add(l.mtp_k, 0);
        add(l.mtp_v, 0);
        add(l.mtp_ix, 0);
        add(l.mtp_h, 0);
    }
    return spans;
}

void check_contiguous_non_overlapping(const nhc::Layout& l, int n_attn_layers, bool include_mtp) {
    const auto spans = visit_spans(l, n_attn_layers, include_mtp);
    size_t cursor = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        CHECK(spans[i].first == cursor);   // contiguous with previous, never overlapping
        CHECK(spans[i].second > 0);
        cursor += spans[i].second;
        CHECK(cursor <= l.total_bytes);
    }
    CHECK(cursor == l.total_bytes);
    // Expected span count: 3 per attention layer + state + conv + (4 MTP sections when non-empty).
    size_t expected_spans = static_cast<size_t>(std::max(0, n_attn_layers)) * 3 + 2;
    if (include_mtp) {
        expected_spans += (l.mtp_k.bytes > 0 ? 1 : 0) + (l.mtp_v.bytes > 0 ? 1 : 0) +
                          (l.mtp_ix.bytes > 0 ? 1 : 0) + (l.mtp_h.bytes > 0 ? 1 : 0);
    }
    CHECK(spans.size() == expected_spans);
}

void test_hc_layout() {
    const uint64_t failed0 = g_checks_failed;
    begin_suite("compute_nemochonk_hc_layout");

    for (const int pos : {1, 4096, 24576, 32768}) {
        for (const bool include_mtp : {false, true}) {
            const nhc::Layout l = nhc::compute_nemochonk_hc_layout(
                pos, kNAttn, kHeadDim, kDsaDim, kStateElems, kConvElems, include_mtp, kEmbd);
            check_matches_expected(
                l, expected_layout(pos, kNAttn, kHeadDim, kDsaDim, kStateElems, kConvElems, include_mtp, kEmbd));
            check_contiguous_non_overlapping(l, kNAttn, include_mtp);
            CHECK(l.state.offset == static_cast<size_t>(kNAttn) * l.layer_stride);
            CHECK(l.kv_k.offset == 0);
            CHECK(l.kv_v.offset == l.kv_k.bytes);
            CHECK(l.kv_ix.offset == l.kv_k.bytes + l.kv_v.bytes);
            CHECK(l.layer_stride == l.kv_k.bytes + l.kv_v.bytes + l.kv_ix.bytes);
            if (!include_mtp) {
                CHECK(l.mtp_k.offset == 0 && l.mtp_k.bytes == 0);
                CHECK(l.mtp_v.offset == 0 && l.mtp_v.bytes == 0);
                CHECK(l.mtp_ix.offset == 0 && l.mtp_ix.bytes == 0);
                CHECK(l.mtp_h.offset == 0 && l.mtp_h.bytes == 0);
            }
        }
    }

    // Exact 24K (24576) arithmetic: 240 MiB + 24 MiB + 6.1875 MiB = 283,312,128 B = 270.1875 MiB.
    const nhc::Layout s0 = nhc::compute_nemochonk_hc_layout(
        24576, 8, 256, 128, size_t{32} * 24 * 128 * 64, size_t{32} * 3 * 16896, false, 3072);
    CHECK(s0.ok);
    CHECK(s0.total_bytes == 283312128ULL);
    CHECK(s0.total_bytes == 270ULL * kMiB + 3ULL * kMiB / 16ULL);
    CHECK(s0.total_bytes * 16ULL == 4323ULL * kMiB);   // 270.1875 * 16 = 4323 exactly
    CHECK(s0.layer_stride == 30ULL * kMiB);
    CHECK(s0.kv_k.bytes == 12ULL * kMiB && s0.kv_v.bytes == 12ULL * kMiB && s0.kv_ix.bytes == 6ULL * kMiB);
    CHECK(s0.state.offset == 240ULL * kMiB && s0.state.bytes == 24ULL * kMiB);
    CHECK(s0.conv_state.offset == 264ULL * kMiB && s0.conv_state.bytes == 6488064ULL);
    CHECK(s0.conv_state.bytes * 16ULL == 99ULL * kMiB);   // 6.1875 * 16 = 99

    const nhc::Layout s3 = nhc::compute_nemochonk_hc_layout(
        24576, 8, 256, 128, size_t{32} * 24 * 128 * 64, size_t{32} * 3 * 16896, true, 3072);
    CHECK(s3.ok);
    CHECK(s3.total_bytes - s0.total_bytes == 24575ULL * 1280ULL + 3072ULL * 4ULL);
    CHECK(s3.total_bytes - s0.total_bytes == 31468288ULL);
    CHECK(s3.mtp_k.bytes == 24575ULL * 512ULL && s3.mtp_v.bytes == 24575ULL * 512ULL);
    CHECK(s3.mtp_ix.bytes == 24575ULL * 256ULL);
    CHECK(s3.mtp_h.bytes == 12288ULL && s3.mtp_h.offset + s3.mtp_h.bytes == s3.total_bytes);

    // pos = 1 with include_mtp = true: mtp_k/mtp_v/mtp_ix are 0 bytes, mtp_h is 3072*4 = 12288 bytes.
    const nhc::Layout p1 = nhc::compute_nemochonk_hc_layout(1, 8, 256, 128, kStateElems, kConvElems, true, 3072);
    CHECK(p1.ok);
    CHECK(p1.mtp_k.bytes == 0 && p1.mtp_v.bytes == 0 && p1.mtp_ix.bytes == 0);
    CHECK(p1.mtp_h.bytes == 12288ULL);
    CHECK(p1.mtp_k.offset == p1.conv_state.offset + p1.conv_state.bytes);
    CHECK(p1.mtp_h.offset == p1.mtp_k.offset);
    CHECK(p1.total_bytes == p1.conv_state.offset + p1.conv_state.bytes + 12288ULL);

    // Degenerate-but-valid boundaries: zero attention layers, zero embd with MTP.
    const nhc::Layout zero_layers = nhc::compute_nemochonk_hc_layout(16, 0, 256, 128, 64, 32, true, 16);
    CHECK(zero_layers.ok && zero_layers.layer_stride == 0 && zero_layers.state.offset == 0);
    check_contiguous_non_overlapping(zero_layers, 0, true);
    const nhc::Layout zero_embd = nhc::compute_nemochonk_hc_layout(4, 2, 16, 8, 16, 8, true, 0);
    CHECK(zero_embd.ok && zero_embd.mtp_h.bytes == 0);
    CHECK(visit_spans(zero_embd, 2, true).size() == 11);   // 2*3 + 2 + 3 non-empty MTP sections

    // Rejections (ok == false and all other fields zeroed).
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(0, 8, kHeadDim, kDsaDim, kStateElems, kConvElems, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(0, 8, kHeadDim, kDsaDim, kStateElems, kConvElems, true, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(-1, 8, kHeadDim, kDsaDim, kStateElems, kConvElems, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(std::numeric_limits<int>::min(), 8, kHeadDim, kDsaDim,
                                                          kStateElems, kConvElems, true, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, -1, kHeadDim, kDsaDim, kStateElems, kConvElems, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(1, -8, kHeadDim, kDsaDim, kStateElems, kConvElems, true, kEmbd));

    const size_t kMax = std::numeric_limits<size_t>::max();
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kHeadDim, kDsaDim, kMax / 2, kConvElems, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kHeadDim, kDsaDim, kStateElems, kMax / 2, true, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kHeadDim, kDsaDim, kMax / 4 + 1, kConvElems, true, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kHeadDim, kDsaDim, kStateElems, kMax / 4 + 1, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kMax, kDsaDim, kStateElems, kConvElems, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kMax / 2 + 1, kDsaDim, kStateElems, kConvElems, true, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kHeadDim, kMax, kStateElems, kConvElems, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kHeadDim, kMax / 2 + 1, kStateElems, kConvElems, false, kEmbd));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(24576, kNAttn, kHeadDim, kDsaDim, kStateElems, kConvElems, true, kMax / 4 + 1));
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(std::numeric_limits<int>::max(), std::numeric_limits<int>::max(),
                                                          65536, 4096, kStateElems, kConvElems, false, kEmbd));
    // rows * cols overflow where rows > kMax / cols, plus embd overflow only applying with MTP on.
    check_rejected_zeroed(nhc::compute_nemochonk_hc_layout(std::numeric_limits<int>::max(), 1, kMax / 1024, 1, 1, 1, false, 1));
    const nhc::Layout no_mtp_embd_ignored =
        nhc::compute_nemochonk_hc_layout(2, 1, 16, 8, 4, 4, false, kMax / 4 + 1);
    CHECK(no_mtp_embd_ignored.ok);

    end_suite("compute_nemochonk_hc_layout", failed0);
}

// ---------------------------------------------------------------------------------------------
// 2. GGUF v2/v3 scanner
// ---------------------------------------------------------------------------------------------

size_t wire_scalar_bytes(uint32_t type) noexcept {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

void put_u32_at(std::vector<uint8_t>& v, size_t off, uint32_t x) {
    for (unsigned i = 0; i < 4; ++i) v[off + i] = static_cast<uint8_t>((x >> (8u * i)) & 0xffu);
}

void put_u64_at(std::vector<uint8_t>& v, size_t off, uint64_t x) {
    for (unsigned i = 0; i < 8; ++i) v[off + i] = static_cast<uint8_t>((x >> (8u * i)) & 0xffu);
}

struct ByteWriter {
    std::vector<uint8_t> b;

    void byte(uint8_t x) { b.push_back(x); }
    void u32(uint32_t v) {
        for (unsigned i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
    void u64(uint64_t v) {
        for (unsigned i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
    }
    void str(std::string_view s) {
        u64(static_cast<uint64_t>(s.size()));
        b.insert(b.end(), s.begin(), s.end());
    }
};

struct GgufBuilder {
    uint32_t version = 3;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    ByteWriter body;

    explicit GgufBuilder(uint32_t v = 3) : version(v) {}

    void start_kv(std::string_view key, uint32_t type) {
        body.str(key);
        body.u32(type);
        ++n_kv;
    }
    void kv_str(std::string_view key, std::string_view val) {
        start_kv(key, 8);
        body.str(val);
    }
    void kv_u32(std::string_view key, uint32_t val) {
        start_kv(key, 4);
        body.u32(val);
    }
    void kv_u64(std::string_view key, uint64_t val) {
        start_kv(key, 10);
        body.u64(val);
    }
    void kv_scalars(std::string_view key, uint32_t type, uint64_t count) {
        const size_t esz = wire_scalar_bytes(type);
        start_kv(key, 9);
        body.u32(type);
        body.u64(count);
        for (uint64_t i = 0; i < count * esz; ++i) body.byte(static_cast<uint8_t>((i * 37u + 11u) & 0xffu));
    }
    void kv_str_array(std::string_view key, const std::vector<std::string>& vals) {
        start_kv(key, 9);
        body.u32(8);
        body.u64(static_cast<uint64_t>(vals.size()));
        for (const std::string& s : vals) body.str(s);
    }

    std::vector<uint8_t> build() const {
        ByteWriter out;
        out.byte('G'); out.byte('G'); out.byte('U'); out.byte('F');
        out.u32(version);
        out.u64(n_tensors);
        out.u64(n_kv);
        out.b.insert(out.b.end(), body.b.begin(), body.b.end());
        return out.b;
    }
};

std::vector<std::string> vocab_with(int32_t open_id, int32_t close_id, size_t n = 64) {
    std::vector<std::string> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = "tok_" + std::to_string(i);
    if (open_id >= 0 && static_cast<size_t>(open_id) < n) v[static_cast<size_t>(open_id)] = "[THINK]";
    if (close_id >= 0 && static_cast<size_t>(close_id) < n) v[static_cast<size_t>(close_id)] = "[/THINK]";
    return v;
}

std::vector<uint8_t> clean_gguf(uint32_t version, int32_t open_id, int32_t close_id, size_t n_vocab = 64) {
    GgufBuilder g(version);
    g.n_tensors = 7;
    g.kv_str("general.architecture", "nemochonk");
    g.kv_u32("n_layer", 40);
    g.kv_u64("n_vocab_hint", 999999);
    g.kv_scalars("attention.head_dim_arr", 4, 6);
    g.kv_scalars("rope.theta.arr", 10, 3);
    g.kv_str_array("other.model.strings", {"[THINK]", "[/THINK]", "[THINK]"});   // decoy non-vocab key
    g.kv_str_array("tokenizer.ggml.tokens", vocab_with(open_id, close_id, n_vocab));
    g.kv_str("tokenizer.ggml.model", "mistral_common_v15");
    return g.build();
}

bool is_none_tt(const nhc::ThinkTailTokens& t) noexcept {
    return t.open == -1 && t.close == -1;
}

void test_gguf_scanner() {
    const uint64_t failed0 = g_checks_failed;
    begin_suite("scan_nemochonk_think_tokens");

    // Clean unique [THINK] and [/THINK] in GGUF v2 and v3, at exact non-trivial and zero indices.
    for (const uint32_t ver : {2u, 3u}) {
        const std::vector<uint8_t> img = clean_gguf(ver, 13, 29, 64);
        for (const int32_t vs : {int32_t{0}, int32_t{30}, int32_t{64}, int32_t{100000}, int32_t{-1}}) {
            const nhc::ThinkTailTokens tt = nhc::scan_nemochonk_think_tokens(img.data(), img.size(), vs);
            CHECK(tt.open == 13 && tt.close == 29);
        }
        const std::vector<uint8_t> img01 = clean_gguf(ver, 0, 1, 4);
        const nhc::ThinkTailTokens tt01 = nhc::scan_nemochonk_think_tokens(img01.data(), img01.size(), 2);
        CHECK(tt01.open == 0 && tt01.close == 1);

        const std::vector<uint8_t> img_rev = clean_gguf(ver, 7, 0, 8);
        const nhc::ThinkTailTokens tt_rev = nhc::scan_nemochonk_think_tokens(img_rev.data(), img_rev.size(), 8);
        CHECK(tt_rev.open == 7 && tt_rev.close == 0);

        // Trailing padding after the complete KV stream is not required to be absent.
        std::vector<uint8_t> padded = img;
        padded.resize(padded.size() + 41, 0);
        const nhc::ThinkTailTokens ttp = nhc::scan_nemochonk_think_tokens(padded.data(), padded.size(), 64);
        CHECK(ttp.open == 13 && ttp.close == 29);

        // Exhaustive truncation at every byte boundary before the end fails closed.
        bool all_prefixes_none = true;
        for (size_t cut = 0; cut < img.size(); ++cut) {
            if (!is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), cut, 64))) all_prefixes_none = false;
        }
        CHECK(all_prefixes_none);
        for (const size_t cut : {size_t{0}, size_t{1}, size_t{4}, size_t{7}, size_t{8}, size_t{16}, size_t{23}}) {
            CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), cut, 64)));
        }
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(nullptr, img.size(), 64)));

        // Out-of-vocab rejection (vocab_size <= 0 disables the bound).
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 29)));
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 14)));
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 1)));
        const std::vector<uint8_t> oob_img = clean_gguf(ver, 3, 8, 10);
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(oob_img.data(), oob_img.size(), 8)));
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(oob_img.data(), oob_img.size(), 3)));
        const nhc::ThinkTailTokens ok_v = nhc::scan_nemochonk_think_tokens(oob_img.data(), oob_img.size(), 9);
        CHECK(ok_v.open == 3 && ok_v.close == 8);
    }

    // Duplicate token rejection inside vocabulary.
    {
        GgufBuilder g;
        std::vector<std::string> v = vocab_with(5, 10, 40);
        v[17] = "[THINK]";   // second [THINK]
        g.kv_str_array("tokenizer.ggml.tokens", v);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        GgufBuilder g;
        std::vector<std::string> v = vocab_with(5, 10, 40);
        v[19] = "[/THINK]";  // second [/THINK]
        g.kv_str_array("tokenizer.ggml.tokens", v);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }

    // Missing token rejection.
    for (const auto& pair : {std::pair<int32_t, int32_t>{5, -1}, {-1, 10}, {-1, -1}}) {
        const auto img = clean_gguf(3, pair.first, pair.second, 32);
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        GgufBuilder g;
        g.kv_str_array("tokenizer.ggml.tokens", {});
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    // Tokens present under a non-vocab key only do not count.
    {
        GgufBuilder g;
        g.kv_str_array("not.the.vocab", {"[THINK]", "[/THINK]"});
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }

    // Duplicate tokenizer.ggml.tokens key rejection (no merging, even across types or partial lists).
    {
        GgufBuilder g;
        g.kv_str_array("tokenizer.ggml.tokens", vocab_with(5, 10, 32));
        g.kv_str_array("tokenizer.ggml.tokens", vocab_with(5, 10, 32));
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        GgufBuilder g;
        g.kv_str_array("tokenizer.ggml.tokens", vocab_with(5, -1, 32));
        g.kv_str_array("tokenizer.ggml.tokens", vocab_with(-1, 10, 32));
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        GgufBuilder g;
        g.kv_str_array("tokenizer.ggml.tokens", vocab_with(5, 10, 32));
        g.kv_str("tokenizer.ggml.tokens", "duplicate-as-string");
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }

    // Malformed headers, bad magic/versions, overflow n_kv, unknown types and count overflows.
    const std::vector<uint8_t> base = clean_gguf(3, 13, 29, 64);
    {
        std::vector<uint8_t> m = base;
        m[0] = 'X';
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(m.data(), m.size(), 64)));
        m = base;
        m[0] = 'g'; m[1] = 'g'; m[2] = 'u'; m[3] = 'f';
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(m.data(), m.size(), 64)));
        for (const uint32_t bad_ver : {0u, 1u, 4u, 0xFFFFFFFFu}) {
            m = base;
            put_u32_at(m, 4, bad_ver);
            CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(m.data(), m.size(), 64)));
        }
        for (const uint64_t bad_nkv : {uint64_t{0}, uint64_t{1}, std::numeric_limits<uint64_t>::max(),
                                       std::numeric_limits<uint64_t>::max() / uint64_t{13}, uint64_t{1000000}}) {
            m = base;
            put_u64_at(m, 16, bad_nkv);
            CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(m.data(), m.size(), 64)));
        }
        // Huge n_kv with empty body cannot pass the minimum KV byte pre-check.
        GgufBuilder empty_g;
        empty_g.n_kv = 0;
        auto empty_hdr = empty_g.build();
        put_u64_at(empty_hdr, 16, 1);
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(empty_hdr.data(), empty_hdr.size(), 0)));
        put_u64_at(empty_hdr, 16, std::numeric_limits<uint64_t>::max());
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(empty_hdr.data(), empty_hdr.size(), 0)));
    }
    {
        // Key length = UINT64_MAX (size_t overflow bait) -> rejected without OOB read.
        GgufBuilder g;
        g.body.u64(std::numeric_limits<uint64_t>::max());
        for (int i = 0; i < 32; ++i) g.body.byte(0x41);
        g.n_kv = 1;
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        // String value length = UINT64_MAX.
        GgufBuilder g;
        g.start_kv("meta", 8);
        g.body.u64(std::numeric_limits<uint64_t>::max());
        for (int i = 0; i < 32; ++i) g.body.byte(0x41);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        // Truncated string value text (declared 100 bytes, only 5 present, enough body for n_kv min check).
        GgufBuilder g;
        g.start_kv("meta", 8);
        g.body.u64(100);
        for (int i = 0; i < 20; ++i) g.body.byte(0x41);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        // Truncated string element inside the vocab array.
        GgufBuilder g;
        g.start_kv("tokenizer.ggml.tokens", 9);
        g.body.u32(8);
        g.body.u64(3);
        g.body.str("a");
        g.body.u64(std::numeric_limits<uint64_t>::max());   // second element length overflows
        g.body.str("[THINK]");
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    for (const uint32_t bad_type : {13u, 14u, 99u, 0xFFFFFFFFu}) {
        GgufBuilder g;
        g.kv_u32("k", 1);   // ensure n_kv min pre-check has body bytes
        g.start_kv("bad_type", bad_type);
        for (int i = 0; i < 16; ++i) g.body.byte(1);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    for (const uint32_t bad_elem : {9u, 13u, 99u}) {
        GgufBuilder g;
        g.start_kv("bad_arr", 9);
        g.body.u32(bad_elem);
        g.body.u64(1);
        for (int i = 0; i < 32; ++i) g.body.byte(2);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    for (const uint32_t elem : {4u, 8u}) {
        GgufBuilder g;
        g.start_kv("huge_arr", 9);
        g.body.u32(elem);
        g.body.u64(std::numeric_limits<uint64_t>::max());
        for (int i = 0; i < 64; ++i) g.body.byte(3);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 0)));
    }
    {
        // A malformed trailing KV AFTER a complete valid vocab still fails the whole scan.
        GgufBuilder g;
        g.kv_str_array("tokenizer.ggml.tokens", vocab_with(4, 9, 16));
        g.start_kv("trailing_bad", 99);
        g.body.u64(0);
        const auto img = g.build();
        CHECK(is_none_tt(nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 16)));
    }

    end_suite("scan_nemochonk_think_tokens", failed0);
}

// ---------------------------------------------------------------------------------------------
// 3. derive_nemochonk_think_cut and next_prefill_chunk_len
// ---------------------------------------------------------------------------------------------

void test_think_cut_and_chunk() {
    const uint64_t failed0 = g_checks_failed;
    begin_suite("derive_nemochonk_think_cut + next_prefill_chunk_len");

    const nhc::ThinkTailTokens tt{101, 102};
    const int32_t kInst = 2;
    std::vector<int32_t> base(40);
    for (size_t i = 0; i < base.size(); ++i) base[i] = static_cast<int32_t>(1000 + i);

    // Trailing [THINK].
    {
        std::vector<int32_t> t = base;
        t.push_back(101);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 1) == 40);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 40) == 40);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 41) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 1000) == 0);
    }
    // Trailing [THINK][/THINK].
    {
        std::vector<int32_t> t = base;
        t.push_back(101);
        t.push_back(102);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 1) == 40);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 40) == 40);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 41) == 0);
    }
    // Prompt ending in [/INST] (no think tail) -> 0; close alone -> 0.
    {
        std::vector<int32_t> t = base;
        t.push_back(kInst);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 1) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), tt, 0) == 0);
        std::vector<int32_t> close_only = base;
        close_only.push_back(102);
        CHECK(nhc::derive_nemochonk_think_cut(close_only.data(), close_only.size(), tt, 1) == 0);
        std::vector<int32_t> inst_close = base;
        inst_close.push_back(kInst);
        inst_close.push_back(102);
        CHECK(nhc::derive_nemochonk_think_cut(inst_close.data(), inst_close.size(), tt, 1) == 0);
    }
    // Degenerate sizes, min_tokens boundaries, null/empty, invalid tt.
    {
        const int32_t one_open = 101;
        CHECK(nhc::derive_nemochonk_think_cut(&one_open, 1, tt, 0) == 0);   // n - tail == 0, not n > tail
        CHECK(nhc::derive_nemochonk_think_cut(&one_open, 1, tt, 1) == 0);
        const int32_t two_tail[2] = {101, 102};
        CHECK(nhc::derive_nemochonk_think_cut(two_tail, 2, tt, 0) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(nullptr, 10, tt, 1) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(nullptr, 0, tt, 1) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(base.data(), 0, tt, 1) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(nullptr, 0, nhc::ThinkTailTokens{}, 0) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(base.data(), base.size(), nhc::ThinkTailTokens{-1, -1}, 1) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(base.data(), base.size(), nhc::ThinkTailTokens{101, -1}, 1) == 0);
        CHECK(nhc::derive_nemochonk_think_cut(base.data(), base.size(), nhc::ThinkTailTokens{-1, 102}, 1) == 0);
    }
    // End-to-end scanner -> derive: IDs from scanned GGUF drive the cut.
    {
        const std::vector<uint8_t> img = clean_gguf(3, 77, 155, 256);
        const nhc::ThinkTailTokens stt = nhc::scan_nemochonk_think_tokens(img.data(), img.size(), 256);
        std::vector<int32_t> t(50, 9);
        t.push_back(stt.open);
        t.push_back(stt.close);
        CHECK(nhc::derive_nemochonk_think_cut(t.data(), t.size(), stt, 16) == 50);
    }

    // next_prefill_chunk_len: explicit edge cases.
    CHECK(nhc::next_prefill_chunk_len(10, 10, 4, 0) == 0);
    CHECK(nhc::next_prefill_chunk_len(11, 10, 4, 0) == 0);
    CHECK(nhc::next_prefill_chunk_len(0, 10, 0, 0) == 0);
    CHECK(nhc::next_prefill_chunk_len(5, 10, 0, 7) == 0);
    // cut == 0: never cuts.
    CHECK(nhc::next_prefill_chunk_len(0, 100, 16, 0) == 16);
    CHECK(nhc::next_prefill_chunk_len(90, 100, 16, 0) == 10);
    // cut <= off: never cuts behind or at current offset.
    CHECK(nhc::next_prefill_chunk_len(20, 100, 16, 20) == 16);
    CHECK(nhc::next_prefill_chunk_len(20, 100, 16, 19) == 16);
    CHECK(nhc::next_prefill_chunk_len(20, 100, 16, 1) == 16);
    // cut > off + eff_chunk: no cut this chunk; cut == off + eff_chunk lands exactly on cut.
    CHECK(nhc::next_prefill_chunk_len(0, 100, 16, 17) == 16);
    CHECK(nhc::next_prefill_chunk_len(0, 100, 16, 16) == 16);
    CHECK(nhc::next_prefill_chunk_len(0, 100, 16, 500) == 16);
    // cut strictly inside (off, off + eff_chunk): clipped to cut - off.
    CHECK(nhc::next_prefill_chunk_len(0, 100, 16, 5) == 5);
    CHECK(nhc::next_prefill_chunk_len(16, 100, 16, 20) == 4);
    CHECK(nhc::next_prefill_chunk_len(16, 100, 16, 17) == 1);
    // eff_chunk > n - off near the end of prompt.
    CHECK(nhc::next_prefill_chunk_len(95, 100, 32, 0) == 5);
    CHECK(nhc::next_prefill_chunk_len(95, 100, 32, 200) == 5);

    // Chunk-loop simulation: never crosses cut, always makes progress, sums to n, lands on cut.
    for (const size_t n : {size_t{1}, size_t{17}, size_t{64}, size_t{24576}}) {
        for (const size_t eff : {size_t{1}, size_t{7}, size_t{64}, size_t{4096}}) {
            for (const size_t cut : {size_t{0}, size_t{1}, size_t{7}, size_t{64}, size_t{n > 3 ? n - 3 : n}, n}) {
                size_t off = 0;
                bool landed_on_cut = cut == 0 || cut > n;   // cut beyond prompt end is never reached before n
                bool ok = true;
                size_t guard = 0;
                while (off < n && ++guard <= n + 2) {
                    const size_t step = nhc::next_prefill_chunk_len(off, n, eff, cut);
                    if (step == 0 || step > eff || off + step > n) { ok = false; break; }
                    if (cut > off && cut <= n && off + step > cut) { ok = false; break; }
                    if (cut > 0 && off + step == cut) landed_on_cut = true;
                    off += step;
                }
                CHECK(ok && off == n && landed_on_cut);
            }
        }
    }

    end_suite("derive_nemochonk_think_cut + next_prefill_chunk_len", failed0);
}

// ---------------------------------------------------------------------------------------------
// 4. HostPrefixCache integration (scaled real compute_nemochonk_hc_layout snapshots)
// ---------------------------------------------------------------------------------------------

constexpr int kCacheAttnLayers = 4;
constexpr size_t cHd = 32, cDd = 16, cSe = 256, cCe = 64, cEmb = 32;

nhc::Layout cache_layout(int pos, bool include_mtp) {
    return nhc::compute_nemochonk_hc_layout(pos, kCacheAttnLayers, cHd, cDd, cSe, cCe, include_mtp, cEmb);
}

b70::HostCacheEntry make_entry(const b70::HostCacheKey& key, const std::vector<int32_t>& tokens,
                               int32_t next_tok, int df2_valid_from, size_t bytes, uint8_t seed) {
    b70::HostCacheEntry e{};
    e.key = key;
    e.tokens = tokens;
    e.next_tok = next_tok;
    e.df2_valid_from = df2_valid_from;
    e.rank_blobs.resize(1);
    e.rank_blobs[0].resize(bytes);
    uint8_t* p = e.rank_blobs[0].data();
    for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<uint8_t>((uint32_t(seed) + i * 31u) & 0xffu);
    return e;
}

struct SaveOutcome {
    bool saved = false;
    bool already_present = false;
};

// Mirrors nemochonk_save_snapshot's host-side cache calls in nemochonk_graph.hpp: mtp_saved from
// mtp && mtp->pos == pos - 1, layout from hc_layout(pos, mtp_saved), prepare_slot before allocating
// the blob, df2_valid_from = mtp_saved ? 1 : 0, then insert(entry, protected_prefix_len).
SaveOutcome save_like_nemochonk(b70::HostPrefixCache& cache, const b70::HostCacheKey& key,
                                const std::vector<int32_t>& hist, bool mtp_attached, int64_t mtp_pos,
                                int32_t next_tok, size_t protected_prefix_len) {
    const int pos = static_cast<int>(hist.size());
    if (pos <= 0) return {};
    const bool mtp_saved = mtp_attached && mtp_pos == static_cast<int64_t>(pos) - 1;
    const nhc::Layout l = cache_layout(pos, mtp_saved);
    if (!l.ok || l.total_bytes == 0) return {};
    const size_t oversize = cache.skips_oversize();
    const size_t protect = cache.skips_protected();
    if (!cache.prepare_slot(key, hist.data(), hist.size(), l.total_bytes, next_tok, protected_prefix_len)) {
        const bool already = cache.skips_oversize() == oversize && cache.skips_protected() == protect;
        return {false, already};
    }
    b70::HostCacheEntry entry = make_entry(key, hist, next_tok, mtp_saved ? 1 : 0, l.total_bytes,
                                           static_cast<uint8_t>(pos & 0x7f));
    return {cache.insert(std::move(entry), protected_prefix_len), false};
}

// Mirrors nemochonk_restore_snapshot's host-side layout and MTP bookkeeping checks.
bool restore_like_nemochonk(const b70::HostCacheEntry& entry, bool mtp_attached, int max_ctx,
                            int& out_cur_pos, int64_t& out_mtp_pos) {
    if (entry.tokens.empty() || entry.tokens.size() > static_cast<size_t>(max_ctx)) return false;
    const int pos = static_cast<int>(entry.tokens.size());
    const bool restore_mtp = entry.df2_valid_from == 1;
    const nhc::Layout l = cache_layout(pos, restore_mtp);
    if ((restore_mtp && !mtp_attached) || !l.ok || entry.rank_blobs.size() != 1 ||
        entry.rank_blobs[0].count != l.total_bytes)
        return false;
    out_cur_pos = pos;
    out_mtp_pos = restore_mtp ? static_cast<int64_t>(pos) - 1 : -1;
    return true;
}

std::vector<int32_t> seq_tokens(size_t n, int32_t salt = 0) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(10 + salt + i * 3);
    return v;
}

void test_df2_valid_from_mtp_flag() {
    const uint64_t failed0 = g_checks_failed;
    begin_suite("HostPrefixCache df2_valid_from MTP flag & restore");

    b70::HostCacheKey key;
    key.has_mtp = true;
    key.quality_mode = 0;
    key.decode_wire_req = 2;

    // Valid drafter state (mtp->pos == pos - 1): saved with flag 1, restored into MTP layout at pos - 1.
    {
        b70::HostPrefixCache cache(true, 4ULL * kMiB, 1);
        const std::vector<int32_t> hist = seq_tokens(64, 100);
        const SaveOutcome s = save_like_nemochonk(cache, key, hist, true, 63, 321, 0);
        CHECK(s.saved);
        const b70::HostCacheEntry* hit = cache.find_longest_prefix(key, hist.data(), hist.size(), true, false);
        CHECK(hit != nullptr);
        if (hit) {
            CHECK(hit->df2_valid_from == 1);
            CHECK(hit->next_tok == 321);
            CHECK(hit->rank_blobs[0].count == cache_layout(64, true).total_bytes);
            CHECK(hit->rank_blobs[0].count != cache_layout(64, false).total_bytes);
            int cur_pos = -1;
            int64_t mtp_pos = -99;
            CHECK(restore_like_nemochonk(*hit, true, 4096, cur_pos, mtp_pos));
            CHECK(cur_pos == 64 && mtp_pos == 63);
            // Restore is rejected if the graph has no MTP attached even though the flag says 1.
            CHECK(!restore_like_nemochonk(*hit, false, 4096, cur_pos, mtp_pos));
        }
    }

    // Invalid / sampled drafter position (mtp->pos != pos - 1) after sampled tokens: flag 0, no MTP blob,
    // restore rewinds drafter to -1 (one token per step until reset) and succeeds with or without MTP.
    {
        b70::HostPrefixCache cache(true, 4ULL * kMiB, 1);
        const std::vector<int32_t> hist = seq_tokens(64, 200);
        const SaveOutcome s = save_like_nemochonk(cache, key, hist, true, 62, -1, 0);
        CHECK(s.saved);
        const b70::HostCacheEntry* hit =
            cache.find_longest_prefix(key, hist.data(), hist.size(), true, true);
        CHECK(hit != nullptr);
        if (hit) {
            CHECK(hit->df2_valid_from == 0);
            CHECK(hit->next_tok == -1);
            CHECK(hit->rank_blobs[0].count == cache_layout(64, false).total_bytes);
            int cur_pos = -1;
            int64_t mtp_pos = 999;
            CHECK(restore_like_nemochonk(*hit, true, 4096, cur_pos, mtp_pos));
            CHECK(cur_pos == 64 && mtp_pos == -1);
            cur_pos = -1;
            mtp_pos = 999;
            CHECK(restore_like_nemochonk(*hit, false, 4096, cur_pos, mtp_pos));
            CHECK(cur_pos == 64 && mtp_pos == -1);

            // Direct insert + lookup also preserves df2_valid_from across other entries.
            b70::HostCacheEntry e = make_entry(key, seq_tokens(20, 300), 77, 0, cache_layout(20, false).total_bytes, 7);
            CHECK(cache.insert(std::move(e), 0));
            const b70::HostCacheEntry* hit2 =
                cache.find_longest_prefix(key, hist.data(), hist.size(), false, true);
            CHECK(hit2 != nullptr && hit2->df2_valid_from == 0);
        }
    }

    // No MTP attached even at pos - 1 -> flag 0; blob byte count mismatch rejected on restore.
    {
        b70::HostPrefixCache cache(true, 4ULL * kMiB, 1);
        const std::vector<int32_t> hist = seq_tokens(32, 400);
        CHECK(save_like_nemochonk(cache, key, hist, false, 31, 55, 0).saved);
        const b70::HostCacheEntry* hit = cache.find_longest_prefix(key, hist.data(), hist.size(), false, false);
        CHECK(hit != nullptr && hit->df2_valid_from == 0);
        if (hit) {
            b70::HostCacheEntry copy = make_entry(key, hit->tokens, hit->next_tok, 1, cache_layout(32, false).total_bytes, 1);
            int cur_pos = -1;
            int64_t mtp_pos = -1;
            CHECK(!restore_like_nemochonk(copy, true, 4096, cur_pos, mtp_pos));
            copy.df2_valid_from = 0;
            copy.rank_blobs[0].resize(cache_layout(32, false).total_bytes + 16);
            CHECK(!restore_like_nemochonk(copy, false, 4096, cur_pos, mtp_pos));
            copy.rank_blobs[0].resize(cache_layout(32, false).total_bytes);
            CHECK(restore_like_nemochonk(copy, false, 4096, cur_pos, mtp_pos));
        }
    }

    end_suite("HostPrefixCache df2_valid_from MTP flag & restore", failed0);
}

void test_811_tight_budget_protection() {
    const uint64_t failed0 = g_checks_failed;
    begin_suite("HostPrefixCache #811 tight-budget prompt protection");

    const size_t kPromptLen = 64;
    const size_t kDecodeLen = 96;
    const nhc::Layout lp = cache_layout(static_cast<int>(kPromptLen), false);
    const nhc::Layout ld = cache_layout(static_cast<int>(kDecodeLen), false);
    CHECK(lp.ok && ld.ok && lp.total_bytes < ld.total_bytes);
    const size_t budget = ld.total_bytes;   // holds ONE snapshot of either size, never both

    b70::HostCacheKey key;
    key.has_mtp = false;
    const std::vector<int32_t> prompt_ids = seq_tokens(kPromptLen, 11);
    std::vector<int32_t> full_ids = prompt_ids;
    for (int32_t i = 0; i < 32; ++i) full_ids.push_back(static_cast<int32_t>(7000 + i));

    // Protected decode-end save is skipped by prepare_slot; prompt is never evicted and stays findable twice.
    {
        b70::HostPrefixCache cache(true, budget, 1);
        CHECK(save_like_nemochonk(cache, key, prompt_ids, false, -1, 42, 0).saved);
        CHECK(cache.max_bytes() == budget && cache.used_bytes() == lp.total_bytes);
        CHECK(cache.entry_count() == 1);

        const size_t prot0 = cache.skips_protected();
        const size_t over0 = cache.skips_oversize();
        const size_t ev0 = cache.evictions();

        const SaveOutcome dec = save_like_nemochonk(cache, key, full_ids, false, -1, 43, kPromptLen);
        CHECK(!dec.saved);
        CHECK(!dec.already_present);
        CHECK(cache.skips_protected() >= prot0 + 1);
        CHECK(cache.skips_protected() >= 1);
        CHECK(cache.skips_oversize() == over0);   // protection skip, not oversize skip
        CHECK(cache.evictions() == ev0);
        CHECK(cache.entry_count() == 1 && cache.used_bytes() == lp.total_bytes);

        const b70::HostCacheEntry* h1 = cache.find_longest_prefix(key, prompt_ids.data(), prompt_ids.size(), true, false);
        const b70::HostCacheEntry* h2 = cache.find_longest_prefix(key, prompt_ids.data(), prompt_ids.size(), true, false);
        CHECK(h1 != nullptr && h2 != nullptr);
        if (h1) {
            CHECK(h1->tokens == prompt_ids && h1->next_tok == 42);
            CHECK(h1->rank_blobs[0].count == lp.total_bytes);
        }
        const b70::HostCacheEntry* hp =
            cache.find_longest_prefix(key, full_ids.data(), full_ids.size(), true, false);
        CHECK(hp != nullptr && hp->tokens.size() == kPromptLen);

        // Direct insert() path (without prepare_slot) also refuses to evict the protected prompt.
        b70::HostCacheEntry direct = make_entry(key, full_ids, 43, 0, ld.total_bytes, 9);
        const size_t prot1 = cache.skips_protected();
        CHECK(!cache.insert(std::move(direct), kPromptLen));
        CHECK(cache.skips_protected() >= prot1 + 1);
        CHECK(cache.entry_count() == 1 && cache.used_bytes() == lp.total_bytes);
        CHECK(cache.find_longest_prefix(key, prompt_ids.data(), prompt_ids.size(), true, false) != nullptr);
    }

    // Control 1: without protection (protected_prefix_len = 0), the tight budget evicts the prompt.
    {
        b70::HostPrefixCache cache(true, budget, 1);
        CHECK(save_like_nemochonk(cache, key, prompt_ids, false, -1, 42, 0).saved);
        const size_t ev0 = cache.evictions();
        const SaveOutcome dec = save_like_nemochonk(cache, key, full_ids, false, -1, 43, 0);
        CHECK(dec.saved);
        CHECK(cache.evictions() > ev0);
        CHECK(cache.entry_count() == 1 && cache.used_bytes() == ld.total_bytes);
        CHECK(cache.find_longest_prefix(key, prompt_ids.data(), prompt_ids.size(), true, false) == nullptr);
    }

    // Control 2: budget for two snapshots -> decode save succeeds without skips and both are cached.
    {
        b70::HostPrefixCache cache(true, lp.total_bytes + ld.total_bytes, 1);
        CHECK(save_like_nemochonk(cache, key, prompt_ids, false, -1, 42, 0).saved);
        CHECK(save_like_nemochonk(cache, key, full_ids, false, -1, 43, kPromptLen).saved);
        CHECK(cache.skips_protected() == 0 && cache.evictions() == 0);
        CHECK(cache.entry_count() == 2);
        CHECK(cache.used_bytes() <= cache.max_bytes());
        CHECK(cache.find_longest_prefix(key, prompt_ids.data(), prompt_ids.size(), true, false) != nullptr);
        const b70::HostCacheEntry* hd =
            cache.find_longest_prefix(key, full_ids.data(), full_ids.size(), true, false);
        CHECK(hd != nullptr && hd->tokens.size() == kDecodeLen && hd->next_tok == 43);
    }

    end_suite("HostPrefixCache #811 tight-budget prompt protection", failed0);
}

void test_exact_without_next_and_keys() {
    const uint64_t failed0 = g_checks_failed;
    begin_suite("HostPrefixCache allow_exact_without_next & key isolation");

    b70::HostCacheKey base;
    base.quality_mode = 0;
    base.q8_kv = false;
    base.moe_top_k = 2;
    base.has_mtp = true;
    base.decode_wire_req = 5;

    const std::vector<int32_t> ids = seq_tokens(32, 5);

    // Greedy entry (next_tok >= 0) satisfies an exact lookup even without allow_exact_without_next.
    {
        b70::HostPrefixCache cache(true, 1ULL * kMiB, 1);
        CHECK(cache.insert(make_entry(base, ids, 777, 1, 2048, 3), 0));
        const b70::HostCacheEntry* h0 = cache.find_longest_prefix(base, ids.data(), ids.size(), true, false);
        CHECK(h0 != nullptr && h0->next_tok == 777);
        const b70::HostCacheEntry* h1 = cache.find_longest_prefix(base, ids.data(), ids.size(), true, true);
        CHECK(h1 != nullptr && h1->next_tok == 777);
    }

    // Sampled entry (next_tok == -1): exact match needs allow_exact_without_next=true, unless the query
    // is longer (caller will evaluate the suffix, so the entry is only a proper prefix).
    {
        b70::HostPrefixCache cache(true, 1ULL * kMiB, 1);
        CHECK(cache.insert(make_entry(base, ids, -1, 0, 2048, 4), 0));
        const size_t m0 = cache.misses();
        const size_t h0 = cache.hits();
        CHECK(cache.find_longest_prefix(base, ids.data(), ids.size(), true, false) == nullptr);
        CHECK(cache.misses() == m0 + 1 && cache.hits() == h0);
        const b70::HostCacheEntry* ha = cache.find_longest_prefix(base, ids.data(), ids.size(), true, true);
        CHECK(ha != nullptr && ha->next_tok == -1);

        std::vector<int32_t> longer = ids;
        longer.push_back(9999);
        longer.push_back(10000);
        const b70::HostCacheEntry* hl =
            cache.find_longest_prefix(base, longer.data(), longer.size(), true, false);
        CHECK(hl != nullptr && hl->tokens.size() == ids.size());

        // Null tokens and n == 0 are misses regardless of allow_exact_without_next.
        CHECK(cache.find_longest_prefix(base, nullptr, ids.size(), true, true) == nullptr);
        CHECK(cache.find_longest_prefix(base, ids.data(), 0, true, true) == nullptr);
    }

    // When exact is sampled and disallowed, a shorter greedy prefix can still win; with allow=true
    // the longer sampled entry wins so prefill only recomputes the suffix after it.
    {
        b70::HostPrefixCache cache(true, 1ULL * kMiB, 1);
        CHECK(cache.insert(make_entry(base, ids, -1, 0, 2048, 6), 0));   // len 32 sampled
        const std::vector<int32_t> short_ids(ids.begin(), ids.begin() + 16);
        CHECK(cache.insert(make_entry(base, short_ids, 11, 1, 1024, 7), 0));   // len 16 greedy
        const b70::HostCacheEntry* h_dis =
            cache.find_longest_prefix(base, ids.data(), ids.size(), true, false);
        CHECK(h_dis != nullptr && h_dis->tokens.size() == 16 && h_dis->next_tok == 11);
        const b70::HostCacheEntry* h_all =
            cache.find_longest_prefix(base, ids.data(), ids.size(), true, true);
        CHECK(h_all != nullptr && h_all->tokens.size() == 32 && h_all->next_tok == -1);
    }

    // Key mismatch isolation: quality_mode, has_mtp, decode_wire_req (each bit from hc_key()) must match.
    {
        b70::HostPrefixCache cache_only(true, 4ULL * kMiB, 1);
        CHECK(cache_only.insert(make_entry(base, ids, 101, 1, 2048, 8), 0));

        std::vector<b70::HostCacheKey> mismatches;
        {
            b70::HostCacheKey k = base; k.quality_mode = 1; mismatches.push_back(k);
            k = base; k.quality_mode = 2; mismatches.push_back(k);
            k = base; k.has_mtp = false; mismatches.push_back(k);
            k = base; k.decode_wire_req = base.decode_wire_req ^ 1; mismatches.push_back(k);   // q8_planar bit
            k = base; k.decode_wire_req = base.decode_wire_req ^ 2; mismatches.push_back(k);   // mtp_hnorm_post bit
            k = base; k.decode_wire_req = base.decode_wire_req ^ 4; mismatches.push_back(k);   // ep_active bit
            k = base; k.decode_wire_req = 0; mismatches.push_back(k);
            k = base; k.q8_kv = true; mismatches.push_back(k);
            k = base; k.moe_top_k = 4; mismatches.push_back(k);
        }
        for (const b70::HostCacheKey& bad : mismatches) {
            const size_t m0 = cache_only.misses();
            CHECK(cache_only.find_longest_prefix(bad, ids.data(), ids.size(), true, true) == nullptr);
            CHECK(cache_only.misses() == m0 + 1);
        }

        // Coexisting entries under distinct keys never cross-contaminate one another.
        b70::HostPrefixCache multi(true, 4ULL * kMiB, 1);
        for (size_t i = 0; i < mismatches.size(); ++i) {
            CHECK(multi.insert(make_entry(mismatches[i], ids, static_cast<int32_t>(1000 + i), 0, 2048,
                                          static_cast<uint8_t>(i + 20)),
                               0));
        }
        CHECK(multi.insert(make_entry(base, ids, 101, 1, 2048, 8), 0));
        CHECK(multi.entry_count() == mismatches.size() + 1);
        const b70::HostCacheEntry* hb = multi.find_longest_prefix(base, ids.data(), ids.size(), true, true);
        CHECK(hb != nullptr && hb->next_tok == 101);
        for (size_t i = 0; i < mismatches.size(); ++i) {
            const b70::HostCacheEntry* hi =
                multi.find_longest_prefix(mismatches[i], ids.data(), ids.size(), true, true);
            CHECK(hi != nullptr && hi->next_tok == static_cast<int32_t>(1000 + i));
        }
    }

    end_suite("HostPrefixCache allow_exact_without_next & key isolation", failed0);
}

// ---------------------------------------------------------------------------------------------
// 5. 4-thread TSan stress: separate HostPrefixCache instances per thread, shared immutable policy data
// ---------------------------------------------------------------------------------------------

struct alignas(64) ThreadStats {
    uint64_t passed = 0;
    uint64_t failed = 0;
};

size_t expected_chunk(size_t off, size_t n, size_t eff, size_t cut) noexcept {
    if (off >= n || eff == 0) return 0;
    size_t step = std::min(eff, n - off);
    if (cut > off && cut - off < step) step = cut - off;
    return step;
}

void test_multithread_tsan() {
    const uint64_t failed0 = g_checks_failed;
    begin_suite("4-thread TSan stress (separate caches, shared immutable policy)");

    // Build shared immutable fixtures before any thread starts, then never mutate them.
    const uint32_t kSharedVer = 3;
    const int32_t kSharedOpen = 13;
    const int32_t kSharedClose = 29;
    const int32_t kSharedVocab = 128;
    const std::vector<uint8_t> shared_gguf = clean_gguf(kSharedVer, kSharedOpen, kSharedClose, 128);

    const nhc::ThinkTailTokens scanned =
        nhc::scan_nemochonk_think_tokens(shared_gguf.data(), shared_gguf.size(), kSharedVocab);
    CHECK(scanned.open == kSharedOpen && scanned.close == kSharedClose);
    const nhc::ThinkTailTokens shared_tt{scanned.open, scanned.close};

    const std::vector<int32_t> shared_think_prompt = [] {
        std::vector<int32_t> v(50, 12);
        v.push_back(13);
        v.push_back(29);
        return v;   // n = 52, cut = 50
    }();
    const std::vector<int32_t> shared_inst_prompt = [] {
        std::vector<int32_t> v(40, 15);
        v.push_back(2);   // [/INST]
        return v;
    }();

    constexpr size_t kThreads = 4;
    constexpr size_t kIters = 1200;
    std::array<ThreadStats, kThreads> stats{};
    std::vector<std::thread> pool;
    pool.reserve(kThreads);

    for (size_t tid = 0; tid < kThreads; ++tid) {
        pool.emplace_back([&, tid]() {
            ThreadStats& st = stats[tid];
            const auto expect = [&st](bool ok) {
                if (ok) ++st.passed; else ++st.failed;
            };

            // Every HostPrefixCache instance is created inside and owned by exactly one thread.
            b70::HostPrefixCache cache(true, 64ULL * 1024ULL, 4);
            std::vector<int32_t> tokens = seq_tokens(40, static_cast<int32_t>(1000 + tid * 10000));

            for (size_t it = 0; it < kIters; ++it) {
                // Pure shared policy/layout calls concurrently on shared immutable inputs.
                const nhc::ThinkTailTokens tt = nhc::scan_nemochonk_think_tokens(
                    shared_gguf.data(), shared_gguf.size(), kSharedVocab);
                expect(tt.open == kSharedOpen && tt.close == kSharedClose);
                expect(shared_tt.open == kSharedOpen && shared_tt.close == kSharedClose);
                expect(nhc::derive_nemochonk_think_cut(shared_think_prompt.data(), shared_think_prompt.size(),
                                                       shared_tt, 16) == 50);
                expect(nhc::derive_nemochonk_think_cut(shared_think_prompt.data(), shared_think_prompt.size(),
                                                       shared_tt, 51) == 0);
                expect(nhc::derive_nemochonk_think_cut(shared_inst_prompt.data(), shared_inst_prompt.size(),
                                                       shared_tt, 1) == 0);

                const size_t off = (it * 13 + tid) % 128;
                const size_t eff = 1 + ((it + tid * 3) % 32);
                const size_t cut = (it % 4 == 0) ? 0 : (it % 129);
                expect(nhc::next_prefill_chunk_len(off, 128, eff, cut) == expected_chunk(off, 128, eff, cut));

                const int pos = 1 + static_cast<int>((it + tid * 37) % 2048);
                const bool inc_mtp = (it % 3) != 0;
                const nhc::Layout l = nhc::compute_nemochonk_hc_layout(
                    pos, kNAttn, kHeadDim, kDsaDim, kStateElems, kConvElems, inc_mtp, kEmbd);
                const uint64_t layer_b = uint64_t(pos) * (256ULL + 256ULL + 128ULL) * 2ULL;
                const uint64_t exp_total = uint64_t(kNAttn) * layer_b + kStateElems * 4ULL + kConvElems * 4ULL +
                                           (inc_mtp ? uint64_t(pos - 1) * 1280ULL + kEmbd * 4ULL : 0ULL);
                expect(l.ok && l.total_bytes == exp_total);
                expect(l.layer_stride == layer_b && l.state.offset == uint64_t(kNAttn) * layer_b);
                expect(l.mtp_h.bytes == (inc_mtp ? kEmbd * 4ULL : 0ULL));
                expect(visit_spans(l, kNAttn, inc_mtp).size() ==
                       static_cast<size_t>(kNAttn * 3 + 2 + (inc_mtp ? 4 : 0)));

                // Concurrent deterministic cache operations on this thread's OWN HostPrefixCache.
                cache.clear();
                expect(cache.used_bytes() == 0 && cache.entry_count() == 0);
                tokens.back() = static_cast<int32_t>(500000 + it * 7 + tid);
                b70::HostCacheKey key;
                key.quality_mode = static_cast<int>(tid % 3);
                key.has_mtp = (tid % 2) == 0;
                key.decode_wire_req = static_cast<int32_t>((it % 8) & 7);

                const bool greedy = (it % 2) == 0;
                const int32_t next_tok = greedy ? static_cast<int32_t>(1000 + (it % 97)) : int32_t{-1};
                const size_t blob_bytes = cache_layout(40, false).total_bytes;
                expect(cache.prepare_slot(key, tokens.data(), tokens.size(), blob_bytes, next_tok, 0));
                b70::HostCacheEntry entry = make_entry(key, tokens, next_tok, greedy ? 1 : 0, blob_bytes,
                                                       static_cast<uint8_t>((it + tid) & 0xffu));
                expect(cache.insert(std::move(entry), 0));
                expect(cache.entry_count() == 1 && cache.used_bytes() == blob_bytes);
                expect(cache.used_bytes() <= cache.max_bytes());

                const b70::HostCacheEntry* exact_dis =
                    cache.find_longest_prefix(key, tokens.data(), tokens.size(), true, false);
                const b70::HostCacheEntry* exact_all =
                    cache.find_longest_prefix(key, tokens.data(), tokens.size(), false, true);
                if (greedy) {
                    expect(exact_dis != nullptr && exact_dis->next_tok == next_tok);
                } else {
                    expect(exact_dis == nullptr);
                }
                expect(exact_all != nullptr && exact_all->next_tok == next_tok);
                if (exact_all && exact_all->rank_blobs[0].count > 0) {
                    expect(exact_all->rank_blobs[0].data()[0] == static_cast<uint8_t>((it + tid) & 0xffu));
                }
                // Flip one key field on the fly -> must miss concurrently.
                b70::HostCacheKey wrong = key;
                wrong.decode_wire_req = key.decode_wire_req ^ 8;
                expect(cache.find_longest_prefix(wrong, tokens.data(), tokens.size(), true, true) == nullptr);

                // Tight-budget protection on the thread-local cache (scaled to two 16/32-token snapshots).
                const nhc::Layout p_l = cache_layout(16, false);
                const nhc::Layout d_l = cache_layout(32, false);
                cache.configure(true, d_l.total_bytes, 4);
                cache.clear();
                const std::vector<int32_t> p_ids = seq_tokens(16, static_cast<int32_t>(tid * 100));
                std::vector<int32_t> d_ids = p_ids;
                for (int32_t k = 0; k < 16; ++k) d_ids.push_back(static_cast<int32_t>(90000 + it * 31 + k));
                expect(cache.insert(make_entry(key, p_ids, 5, 1, p_l.total_bytes, 1), 0));
                const size_t sp0 = cache.skips_protected();
                expect(!cache.insert(make_entry(key, d_ids, 6, 1, d_l.total_bytes, 2), p_ids.size()));
                expect(cache.skips_protected() >= sp0 + 1);
                expect(cache.entry_count() == 1 && cache.used_bytes() == p_l.total_bytes);
                expect(cache.find_longest_prefix(key, p_ids.data(), p_ids.size(), true, false) != nullptr);
                cache.configure(true, 64ULL * 1024ULL, 4);
            }
        });
    }
    for (std::thread& t : pool) t.join();

    uint64_t thread_passed = 0, thread_failed = 0;
    for (size_t tid = 0; tid < kThreads; ++tid) {
        CHECK(stats[tid].failed == 0);
        CHECK(stats[tid].passed > 0);
        thread_passed += stats[tid].passed;
        thread_failed += stats[tid].failed;
    }
    g_checks_passed += thread_passed;
    g_checks_failed += thread_failed;
    std::printf("        threads=%zu iters/thread=%zu thread-checks passed=%llu failed=%llu\n",
                kThreads, kIters, static_cast<unsigned long long>(thread_passed),
                static_cast<unsigned long long>(thread_failed));

    end_suite("4-thread TSan stress (separate caches, shared immutable policy)", failed0);
}

}   // namespace

int main() {
    test_hc_layout();
    test_gguf_scanner();
    test_think_cut_and_chunk();
    test_df2_valid_from_mtp_flag();
    test_811_tight_budget_protection();
    test_exact_without_next_and_keys();
    test_multithread_tsan();

    std::printf("SUMMARY: checks passed=%llu, checks failed=%llu, suites passed=%llu/7\n",
                static_cast<unsigned long long>(g_checks_passed),
                static_cast<unsigned long long>(g_checks_failed),
                static_cast<unsigned long long>(g_suites_passed));
    if (g_checks_failed != 0 || g_suites_passed != 7) {
        std::printf("FAILED\n");
        return 1;
    }
    std::printf("ALL NEMOCHONK HOST PREFIX CACHE CPU CHECKS PASSED\n");
    return 0;
}
