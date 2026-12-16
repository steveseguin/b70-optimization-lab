// CPU-only regression tests for #441. No model downloads or SYCL required.
#include "ple_compat_check.hpp"
#include "tokenizer.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

struct TempDir {
    fs::path path = fs::temp_directory_path() / ("arcane-441-" + std::to_string(std::random_device{}()));
    TempDir() {
        if (!fs::create_directory(path)) throw std::runtime_error("temporary directory already exists");
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

static void tokenizer_tests(const fs::path& dir) {
    const auto json = dir / "tokenizer.json", ranks = dir / "tiktoken.model";
    auto load = [&] { return b70::GGUFTokenizer::from_gguf(dir.string()); };
    auto error = [&]() -> std::string {
        try {
            (void)load();
        } catch (const std::runtime_error& e) {
            return e.what();
        }
        throw std::runtime_error("expected tokenizer load failure");
    };

    std::ofstream(dir / "tokenizer_config.json") << "{}";
    assert(error() == "GGUFTokenizer: directory missing tokenizer.json and tiktoken.model: " + dir.string());
    std::ofstream(json) << R"({"model":{"type":"Unigram","vocab":[]}})";
    const auto msg = error();
    assert(msg.find("tokenizer.json is present") != std::string::npos);
    assert(msg.find("tokenizer.json vocab not object") != std::string::npos);
    assert(msg.find("tiktoken.model is missing") != std::string::npos);

    {
        std::ofstream out(ranks);
        constexpr char base64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int b = 0; b < 256; ++b)
            out << base64[b >> 2] << base64[(b & 3) << 4] << "== " << b << '\n';
        out << "YWI= 256\n";
    }
    assert(load().encode("ab") == std::vector<int32_t>{256});
    std::ofstream(json) << R"({"model":{"vocab":{"a":0}})";
    assert(load().vocab_size() == 257); // truncated after a complete model object
    std::ofstream(json) << R"({"model":{"vocab":{"a":0},"merges":[}})";
    assert(load().vocab_size() == 257);
    fs::remove(json);
    assert(load().vocab_size() == 257);
    fs::create_symlink("cached.json", json);
    assert(load().vocab_size() == 257);
    fs::remove(ranks);
    assert(error().find("tokenizer.json is a dangling symlink") != std::string::npos);
    std::ofstream(dir / "cached.json") << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}})";
    assert((load().encode("ab") == std::vector<int32_t>{0, 1}));
    std::ofstream(ranks) << "invalid";
    assert(load().vocab_size() == 2); // compatible JSON takes priority
    std::puts("[PASS] HF tokenizer discovery, JSON diagnostics, symlinks and tiktoken fallback");
}

static void write_bin(const fs::path& path, uint64_t bos) {
    std::array<char, 4096> data{};
    auto put = [&](size_t offset, auto value) { std::memcpy(data.data() + offset, &value, sizeof(value)); };
    std::memcpy(data.data(), "XE4NGR1\0", 8);
    put(8, uint32_t{1});
    put(12, uint32_t{1});
    put(16, uint64_t{16});
    put(24, uint32_t{128});
    put(28, uint32_t{130});
    put(32, bos);
    for (uint64_t i = 0; i < 16; ++i) {
        put(64 + 8 * i, uint64_t{1});
        put(192 + 8 * i, i);
    }
    std::ofstream out(path, std::ios::binary);
    out.write(data.data(), data.size());
    out.seekp(4096 + 16 * 130 - 1);
    out.put('\0');
}

static void write_gguf(const fs::path& path, std::string_view arch, std::string_view name,
                       uint32_t vocab = 0, uint32_t bos = 0) {
    std::ofstream out(path, std::ios::binary);
    auto pod = [&](auto v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto str = [&](std::string_view s) { pod(uint64_t(s.size())); out << s; };
    out << "GGUF";
    pod(uint32_t{3});
    pod(uint64_t{0});
    pod(uint64_t(2 + !!vocab + !!bos));
    str("general.architecture"); pod(uint32_t{8}); str(arch);
    str("general.name"); pod(uint32_t{8}); str(name);
    if (vocab) { str(std::string(arch) + ".vocab_size"); pod(uint32_t{4}); pod(vocab); }
    if (bos) { str("tokenizer.ggml.bos_token_id"); pod(uint32_t{4}); pod(bos); }
}

static void ple_tests(const fs::path& dir) {
    const auto hf = dir / "custom-repack";
    fs::create_directory(hf);
    const auto bin = hf / "ngram_int8_row128.bin";
    const auto first = dir / "Qwen4-35B-A3B-00001-of-00002.gguf";
    const auto second = dir / "Qwen4-35B-A3B-00002-of-00002.gguf";
    auto warns = [](const fs::path& model, const fs::path& table) {
        return b70::ple_compat_check(model.string(), table.string());
    };
    std::ofstream(hf / "config.json") << R"({
        "architectures":["Qwen4MoeForConditionalGeneration"], "bos_token_id":41,
        "text_config":{"model_type":"qwen4_moe_text","vocab_size":1000,"eos_token_id":[42,43],
                       "split_ngram_parts":128,"ngram_size":3,"heads_per_ngram":8}
    })";
    write_bin(bin, 41);
    assert(!warns(hf, bin));
    write_bin(bin, 43);
    assert(!warns(hf, bin));
    write_bin(bin, 0);
    assert(!warns(hf, bin));
    write_bin(bin, 44);
    assert(warns(hf, bin));

    write_gguf(first, "qwen4exp", "Qwen4-35B-A3B", 1000, 41);
    write_gguf(second, "qwen4exp", "Qwen4-35B-A3B shard 2", 1000, 41);
    assert(!warns(first, second));
    assert(!warns(hf, second));
    assert(warns(first, bin));
    const auto other = dir / "other.gguf";
    write_gguf(other, "llama", "Llama-3");
    assert(warns(first, other));
    assert(warns(hf, other));
    write_gguf(other, "", "DeepSeek-V4.1-Flash-1214");
    assert(warns(first, other));
    write_gguf(other, "qwen4exp", "Qwen4", 1100);
    assert(warns(first, other));
    write_gguf(other, "", "");
    assert(!warns(first, other));
    const auto variant = dir / "Qwen4-80B-A3B-XeBit4";
    fs::create_directory(variant);
    fs::copy_file(other, variant / "ngram_bf16.gguf");
    assert(warns(first, variant / "ngram_bf16.gguf"));
    std::ofstream(hf / "config.json") << R"({"architectures":["Qwen4MoeForConditionalGeneration"]})";
    assert(!warns(hf, second));
    assert(!warns(hf, variant / "ngram_bf16.gguf")); // no model size in config or path
    const auto ds = dir / "DeepSeek-V4.1-Flash-1214-IQ2_XXS.gguf";
    const auto engram = dir / "DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file";
    write_gguf(ds, "deepseek41", "DeepSeek-V4.1-Flash-1214");
    write_gguf(engram, "", "");
    assert(!warns(ds, engram));
    assert(warns(hf, engram));
    std::ofstream(other) << "GGUF";
    assert(!warns(first, other));
    assert(!warns(first, dir / "absent.bin"));
    std::puts("[PASS] PLE compatibility for HF, XE4NGR1, GGUF shards and DeepSeek Engram");
}

int main() {
    TempDir tmp;
    tokenizer_tests(tmp.path);
    ple_tests(tmp.path);
}
