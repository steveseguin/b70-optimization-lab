#pragma once
// Host CLI diagnostic only. Leave validation and loading to the checkpoint readers.
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace b70::ple_compat {
namespace fs = std::filesystem;

struct Identity {
    std::string arch, name;
    uint32_t bos = 0, vocab = 0, row_dim = 0, heads = 0;
    std::vector<uint32_t> eos;
};

inline uint32_t positive_id(uint64_t v) {
    return v <= INT32_MAX ? static_cast<uint32_t>(v) : 0;
}

inline Identity hf_identity(const fs::path& dir) {
    const auto file = dir / "config.json";
    if (!fs::is_regular_file(file)) return {};
    const auto size = fs::file_size(file);
    if (!size || size > 65536) return {};
    std::string json(static_cast<size_t>(size), '\0');
    std::ifstream in(file, std::ios::binary);
    if (!in.read(json.data(), static_cast<std::streamsize>(size))) return {};
    const auto root = parse_json(json);
    const auto* text = root.find("text_config");
    auto field = [&](const char* key) {
        const auto* v = text ? text->find(key) : nullptr;
        return v && !v->is_null() ? v : root.find(key);
    };
    auto number = [&](const char* key) {
        const auto* v = field(key);
        return v && v->is_int() ? positive_id(v->i) : 0u;
    };
    Identity id;
    if (const auto* type = field("model_type")) id.arch = type->as_str();
    if (const auto* arch = field("architectures"); arch && !arch->arr.empty())
        id.name = arch->arr.front().as_str();
    id.bos = number("bos_token_id");
    if (auto eos = number("eos_token_id")) id.eos.push_back(eos);
    if (const auto* eos = field("eos_token_id")) {
        for (const auto& token : eos->arr)
            if (token.is_int() && positive_id(token.i)) id.eos.push_back(positive_id(token.i));
    }
    id.vocab = number("vocab_size");
    id.row_dim = number("split_ngram_parts");
    const auto n = number("ngram_size");
    if (n > 1) id.heads = positive_id(uint64_t(n - 1) * number("heads_per_ngram"));
    return id;
}

// One bounded read, including for multi-GB shards. GGUF v2/v3 metadata
// usually precedes the large tokenizer arrays. Keep only fully read fields.
inline Identity peek(const fs::path& file) {
    if (!fs::is_regular_file(file)) throw std::runtime_error("not a regular file");
    std::array<char, 4096> header;
    std::ifstream in;
    in.rdbuf()->pubsetbuf(nullptr, 0);
    in.open(file, std::ios::binary);
    in.read(header.data(), header.size());
    std::string_view bytes(header.data(), static_cast<size_t>(in.gcount()));
    Identity id;
    if (bytes.size() == header.size() && std::memcmp(header.data(), "XE4NGR1\0", 8) == 0) {
        // parse_ple_ngram_bin_header layout. The 16 head vocabularies are
        // hash buckets, unrelated to the tokenizer vocabulary.
        uint32_t version, format;
        uint64_t bos;
        std::memcpy(&version, header.data() + 8, 4);
        std::memcpy(&format, header.data() + 12, 4);
        if (version != 1 || format != 1) throw std::runtime_error("unknown XE4NGR1 version");
        std::memcpy(&id.row_dim, header.data() + 24, 4);
        std::memcpy(&bos, header.data() + 32, 8);
        id.bos = positive_id(bos);
        id.heads = 16;
        return id;
    }

    auto read = [&](auto& v) {
        if (bytes.size() < sizeof(v)) return false;
        std::memcpy(&v, bytes.data(), sizeof(v));
        bytes.remove_prefix(sizeof(v));
        return true;
    };
    auto str = [&](std::string_view& s) {
        uint64_t len;
        if (!read(len) || len > bytes.size()) return false;
        s = bytes.substr(0, len);
        bytes.remove_prefix(len);
        return true;
    };
    uint32_t version;
    uint64_t tensors, count;
    if (!bytes.starts_with("GGUF")) throw std::runtime_error("unrecognized table");
    bytes.remove_prefix(4);
    if (!read(version) || (version != 2 && version != 3) ||
        !read(tensors) || !read(count)) throw std::runtime_error("invalid GGUF header");
    constexpr unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    for (uint64_t i = 0; i < count; ++i) {
        std::string_view key, value;
        uint32_t type;
        if (!str(key) || !read(type) || type >= std::size(widths)) break;
        if (type == 8) {
            if (!str(value)) break;
            if (key == "general.architecture") id.arch = value;
            if (key == "general.name") id.name = value;
        } else if (type == 9) {
            uint64_t n;
            if (!read(type) || !read(n) || type >= std::size(widths)) break;
            if (type == 8) {
                if (n > bytes.size() / 8) break;
                for (uint64_t j = 0; j < n; ++j) if (!str(value)) return id;
            } else {
                if (!widths[type] || n > bytes.size() / widths[type]) break;
                bytes.remove_prefix(n * widths[type]);
            }
        } else {
            if (bytes.size() < widths[type]) break;
            uint64_t raw = 0;
            std::memcpy(&raw, bytes.data(), widths[type]);
            bytes.remove_prefix(widths[type]);
            if (type == 6 || type == 7 || type == 12) continue;
            const auto number = positive_id(raw);
            if (key == "tokenizer.ggml.bos_token_id") id.bos = number;
            if (number && (key == "tokenizer.ggml.eos_token_id" || key.ends_with(".ple.eos_token_id")))
                id.eos.push_back(number);
            // Exclude *.engram.vocab_size and other nested table dimensions.
            constexpr std::string_view suffix = ".vocab_size";
            if (key.ends_with(suffix) && key.find('.') == key.size() - suffix.size()) id.vocab = number;
        }
    }
    return id;
}

// Compare recognizable model identities only. Quantization, shard numbers,
// symlink targets and custom repack directory names are not identities.
inline std::string_view family(std::string s) {
    for (auto& c : s) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    for (std::string_view f : {"qwen4", "qwen3", "qwen2", "deepseek", "llama", "gemma", "inkling"})
        if (s.starts_with(f)) return f;
    return {};
}

// Only an explicit Qwen4-<size>B tag identifies a size. Never infer it from
// digits in a quantization label, shard suffix or release date.
inline std::string qwen4_size(const std::string& name) {
    if (family(name) != "qwen4" || name.size() < 8 || name[5] != '-') return {};
    const auto end = name.find_first_not_of("0123456789", 6);
    if (end == 6 || end == std::string::npos || (name[end] != 'B' && name[end] != 'b')) return {};
    if (end + 1 < name.size() && std::string_view("-_. ").find(name[end + 1]) == std::string_view::npos) return {};
    return name.substr(6, end - 6);
}

inline const char* mismatch(const fs::path& model, const fs::path& table) {
    const bool hf = fs::is_directory(model);
    const auto m = hf ? hf_identity(model) : peek(model);
    const auto t = peek(table);
    if (t.bos && (m.bos || !m.eos.empty()) && t.bos != m.bos &&
        std::find(m.eos.begin(), m.eos.end(), t.bos) == m.eos.end()) return "BOS token ID differs";
    if (m.vocab && t.vocab && m.vocab != t.vocab) return "vocabulary size differs";
    if (m.row_dim && t.row_dim && m.row_dim != t.row_dim) return "PLE row dimension differs";
    if (m.heads && t.heads && m.heads != t.heads) return "PLE head count differs";
    const auto model_dir = hf ? (model.has_filename() ? model : model.parent_path()) : model.parent_path();
    auto model_name = model.filename().string();
    if (family(model_name).empty()) model_name = model_dir.filename().string();
    auto table_name = table.filename().string();
    if (family(table_name).empty() && table.parent_path() != model_dir)
        table_name = table.parent_path().filename().string();
    auto identify = [](const Identity& id, const std::string& filename) {
        if (auto f = family(id.arch); !f.empty()) return f;
        if (auto f = family(id.name); !f.empty()) return f;
        return family(filename);
    };
    const auto mf = identify(m, model_name), tf = identify(t, table_name);
    if (!mf.empty() && !tf.empty() && mf != tf) return "model family differs";
    if (mf == "qwen4" && tf == mf) {
        auto ms = qwen4_size(m.name), ts = qwen4_size(t.name);
        if (ms.empty()) ms = qwen4_size(model_name);
        if (ts.empty()) ts = qwen4_size(table_name);
        if (!ms.empty() && !ts.empty() && ms != ts) return "Qwen4 model size differs";
    }
    return nullptr;
}
} // namespace b70::ple_compat

namespace b70 {
inline bool ple_compat_check(const std::string& model, const std::string& table) noexcept {
    try {
        if (const auto* reason = ple_compat::mismatch(model, table)) {
            std::fprintf(stderr, "[b70_engine] WARN: --ple table %s may not match model %s: %s "
                         "(mismatched PLE tables can silently degrade quality and ~13%% decode speed)\n",
                         table.c_str(), model.c_str(), reason);
            return true;
        }
    } catch (const std::exception&) {
        // Missing, unreadable or malformed metadata is not evidence of a mismatch.
    }
    return false;
}
} // namespace b70
