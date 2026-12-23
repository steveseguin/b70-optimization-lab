#pragma once
// Host-only Muse Glimmer 1.5 DFlash-2 geometry constants and GGUF admission.
// Shared by the host CLI (tools/b70_engine.cpp) and muse_tu.cpp without pulling
// model-private tree, ring or graph headers into the CLI translation unit.
#include "gguf.hpp"
#include "muse_spec_policy.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::muse::df2 {
inline constexpr int layers = 5, embd = 6656, ff = 19968, vocab = 202048;
inline constexpr int head_dim = 128, heads = 32, kv_heads = 8, q_dim = heads * head_dim, kv_dim = kv_heads * head_dim;
inline constexpr int block = 16, max_rows = 16, window = 2048, ring = 4096;
inline constexpr int proposals = max_rows - 1;
inline constexpr int conv_taps = 2, group_size = 16, groups = embd / group_size, dynamic = 2 * conv_taps * groups;
inline constexpr int rank = 256, topk = 16, mask = 201818, chunks = 32;
inline constexpr float theta = 500000.f, eps = 1e-5f;
// GGUF records the incoming residual at layer i, equivalent to the output of layer i-1.
inline constexpr std::array<int, 5> taps{2, 14, 26, 38, 50};
inline constexpr int features = embd * int(taps.size());
static_assert(embd % group_size == 0 && ring >= window + max_rows && (ring & (ring - 1)) == 0);
static_assert(max_rows == kPolicyMaxRows && max_rows <= 16);

inline size_t validate(const GGUFFile& gg) {
    const auto fail = [](const std::string& key) {
        throw std::invalid_argument("Muse DFlash-2: incompatible " + key);
    };
    if (auto it = gg.meta_s.find("general.architecture"); it == gg.meta_s.end() || it->second != "dflash")
        fail("architecture");
    auto integer = [&](const std::string& key, int64_t want) {
        const auto it = gg.meta_i.find(key);
        if (it == gg.meta_i.end() || it->second != want) fail(key);
    };
    auto real = [&](const std::string& key, float want) {
        const auto it = gg.meta_f.find(key);
        if (it == gg.meta_f.end() || float(it->second) != want) fail(key);
    };
    integer("dflash.block_count", layers);
    integer("dflash.block_size", block);
    integer("dflash.context_length", 1048576);
    integer("dflash.embedding_length", embd);
    integer("dflash.feed_forward_length", ff);
    integer("dflash.attention.head_count", heads);
    integer("dflash.attention.head_count_kv", kv_heads);
    integer("dflash.attention.key_length", head_dim);
    integer("dflash.attention.value_length", head_dim);
    integer("dflash.attention.sliding_window", window);
    integer("dflash.attention.causal", 0);
    integer("dflash.conv_kernel_size", conv_taps);
    integer("dflash.conv_group_size", group_size);
    integer("dflash.selector_rank", rank);
    integer("dflash.selector_top_k", topk);
    integer("tokenizer.ggml.mask_token_id", mask);
    integer("tokenizer.ggml.eos_token_id", 200001);
    integer("tokenizer.ggml.eot_token_id", 200008);
    real("dflash.rope.freq_base", theta);
    real("dflash.attention.layer_norm_rms_epsilon", eps);
    // This assistant shares the raw target embedding and output tables. Its
    // selector has no target logit scale or softcap.
    for (const char* k : {"dflash.logit_scale", "dflash.final_logit_softcapping", "dflash.embedding_scale",
                          "dflash.attention.scale", "dflash.attention.value_scale", "dflash.rope.dimension_sections"})
        if (gg.meta_f.count(k) || gg.meta_i.count(k) || gg.meta_ia.count(k)) fail(k);
    if (gg.meta_i.count("dflash.rope.dimension_count")) integer("dflash.rope.dimension_count", head_dim);
    if (auto it = gg.meta_s.find("dflash.hidden_activation"); it != gg.meta_s.end() && it->second != "silu")
        fail(it->first);
    const auto indices = gg.meta_ia.find("dflash.target_layers");
    if (indices == gg.meta_ia.end() || indices->second != std::vector<int64_t>(taps.begin(), taps.end()))
        fail("target tap order");
    const auto pattern = gg.meta_ia.find("dflash.attention.sliding_window_pattern");
    if (pattern == gg.meta_ia.end() || pattern->second != std::vector<int64_t>(layers, 1))
        fail("sliding window pattern");

    size_t total = 0, count = 0;
    auto tensor = [&](const std::string& key, uint32_t type, std::initializer_list<uint64_t> dims) {
        const auto& t = gg.require(key);
        if (t.type != type || t.n_dims != dims.size() || !std::equal(dims.begin(), dims.end(), t.ne))
            fail(key);
        size_t bytes = ggml_row_bytes(type, t.ne[0]);
        for (uint32_t d = 1; d < t.n_dims; ++d) bytes *= t.ne[d];
        if (t.nbytes != bytes) fail(key);
        total += bytes;
        ++count;
    };
    tensor("fc.weight", GGML_Q4_K, {features, embd});
    tensor("enc.output_norm.weight", GGML_F32, {embd});
    tensor("output_norm.weight", GGML_F32, {embd});
    tensor("selector_hidden.weight", GGML_BF16, {embd, rank});
    tensor("selector_predecessor.weight", GGML_BF16, {rank, vocab});
    tensor("selector_successor.weight", GGML_BF16, {rank, vocab});
    for (int il = 0; il < layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char* sub : {"attn", "ffn"}) {
            tensor(p + sub + "_norm.weight", GGML_F32, {embd});
            tensor(p + sub + "_conv_base", GGML_F32, {embd, conv_taps, 2});
            tensor(p + sub + "_conv_proj.weight", GGML_BF16, {embd, dynamic});
        }
        for (const char* proj : {"q", "k"}) tensor(p + "attn_" + proj + "_norm.weight", GGML_F32, {head_dim});
        tensor(p + "attn_q.weight", GGML_Q4_K, {embd, q_dim});
        tensor(p + "attn_k.weight", GGML_Q4_K, {embd, kv_dim});
        tensor(p + "attn_v.weight", GGML_Q4_K, {embd, kv_dim});
        tensor(p + "attn_output.weight", GGML_Q4_K, {q_dim, embd});
        tensor(p + "ffn_gate.weight", GGML_Q4_K, {embd, ff});
        tensor(p + "ffn_up.weight", GGML_Q4_K, {embd, ff});
        tensor(p + "ffn_down.weight", GGML_Q4_K, {ff, embd});
    }
    if (gg.tensors.size() != count) fail("tensor set");
    return total;
}
} // namespace b70::muse::df2
