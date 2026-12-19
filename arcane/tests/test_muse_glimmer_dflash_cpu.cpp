// Metadata and failure paths for the explicitly selected Glimmer assistant.
#include "muse_glimmer_dflash_host.hpp"
#include <iostream>

using namespace b70;
namespace df = b70::muse::df2;

static int checks = 0;
#define CHECK(ok) do { if (!(ok)) throw std::runtime_error("line " + std::to_string(__LINE__) + " failed: " #ok); ++checks; } while (false)
static void inspect(const char* path) {
    GGUFFile f(path, GGUFFile::SingleFileOnly{});
    constexpr size_t expected = 1870902272;
    CHECK(df::validate(f) == expected);
    CHECK(f.tensors.size() == 81);
    auto invalid = [&](auto& field, auto bad) {
        auto original = field;
        field = bad;
        bool rejected = false;
        try { df::validate(f); } catch (const std::exception&) { rejected = true; }
        CHECK(rejected);
        field = original;
    };
    invalid(f.meta_s.at("general.architecture"), "muse-glimmer");
    for (const char* k : {"dflash.attention.causal", "dflash.attention.sliding_window",
                          "dflash.attention.head_count_kv", "dflash.attention.value_length",
                          "dflash.block_size", "dflash.block_count", "dflash.conv_group_size",
                          "dflash.conv_kernel_size", "dflash.selector_rank", "dflash.selector_top_k",
                          "tokenizer.ggml.mask_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"})
        invalid(f.meta_i.at(k), f.meta_i.at(k) + 1);
    invalid(f.meta_f.at("dflash.rope.freq_base"), 1000000.);
    invalid(f.meta_ia.at("dflash.target_layers"), std::vector<int64_t>{1, 13, 25, 37, 49});
    invalid(f.meta_ia.at("dflash.target_layers"), std::vector<int64_t>{14, 2, 26, 38, 50});
    invalid(f.meta_ia.at("dflash.attention.sliding_window_pattern"), std::vector<int64_t>{1, 1, 1, 0, 1});
    invalid(f.tensors.at("blk.4.attn_conv_base").ne[1], 1);
    invalid(f.tensors.at("blk.0.ffn_conv_proj.weight").ne[1], 832);
    invalid(f.tensors.at("selector_predecessor.weight").type, GGML_F16);
    invalid(f.tensors.at("selector_successor.weight").ne[1], 202000);
    invalid(f.tensors.at("selector_hidden.weight").ne[0], 256);
    invalid(f.tensors.at("fc.weight").nbytes, 0);
    invalid(f.tensors.at("enc.output_norm.weight").n_dims, 2);
    auto reject = [&] {
        try { df::validate(f); } catch (const std::exception&) { ++checks; return; }
        throw std::runtime_error("invalid schema passed");
    };
    for (auto k : {"dflash.logit_scale", "dflash.embedding_scale", "dflash.attention.scale",
                   "dflash.attention.value_scale", "dflash.final_logit_softcapping"}) {
        f.meta_f.emplace(k, 0.5);
        reject();
        f.meta_f.erase(k);
    }
    f.meta_s["dflash.hidden_activation"] = "silu";
    f.meta_i["dflash.rope.dimension_count"] = 128;
    invalid(f.meta_s.at("dflash.hidden_activation"), "gelu");
    invalid(f.meta_i.at("dflash.rope.dimension_count"), 64);
    f.meta_ia["dflash.rope.dimension_sections"] = {64, 0, 0, 0};
    reject();
    f.meta_ia.erase("dflash.rope.dimension_sections");
    f.tensors.emplace("output.weight", TensorInfo{});
    reject();
    f.tensors.erase("output.weight");
    CHECK(df::validate(f) == expected);
    f.tensors.erase("blk.4.attn_v.weight");
    reject();
}
int main(int argc, char** argv) {
    try {
        CHECK(argc > 1);
        for (int i = 1; i < argc; ++i) inspect(argv[i]);
        std::cout << "Muse DFlash-2 CPU: " << checks << " checks passed, " << argc-1 << " files\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
