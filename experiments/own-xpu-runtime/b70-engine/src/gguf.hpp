#pragma once
// gguf.hpp — Zero-copy GGUF v2/v3 reader + unified ModelConfig for llama / qwen2 / qwen3 / phi3.

#include "platform.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace b70 {

enum GGMLType : uint32_t {
    GGML_F32    = 0,
    GGML_F16    = 1,
    GGML_Q4_0   = 2,
    GGML_Q8_0   = 8,
    GGML_Q4_K   = 12,
    GGML_Q5_K   = 13,
    GGML_Q6_K   = 14,
    GGML_IQ4_NL = 20,
    GGML_IQ4_XS = 23,
    GGML_BF16   = 30,
};

inline size_t ggml_block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 1;
        case GGML_F16:    return 1;
        case GGML_BF16:   return 1;
        case GGML_Q4_0:   return 32;
        case GGML_Q8_0:   return 32;
        case GGML_Q4_K:   return 256;
        case GGML_Q5_K:   return 256;
        case GGML_Q6_K:   return 256;
        case GGML_IQ4_NL: return 32;
        case GGML_IQ4_XS: return 256;
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

inline size_t ggml_block_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 4;
        case GGML_F16:    return 2;
        case GGML_BF16:   return 2;
        case GGML_Q4_0:   return 18;
        case GGML_Q8_0:   return 34;
        case GGML_Q4_K:   return 144;
        case GGML_Q5_K:   return 176;
        case GGML_Q6_K:   return 210;
        case GGML_IQ4_NL: return 18;
        case GGML_IQ4_XS: return 136;
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

inline size_t ggml_row_bytes(uint32_t t, uint64_t ne0) {
    size_t bl = ggml_block_elems(t);
    size_t bb = ggml_block_bytes(t);
    if (ne0 % bl != 0) throw std::runtime_error("Tensor ne0 not divisible by block size");
    return static_cast<size_t>(ne0 / bl) * bb;
}

inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_F32:    return "F32";
        case GGML_F16:    return "F16";
        case GGML_BF16:   return "BF16";
        case GGML_Q4_0:   return "Q4_0";
        case GGML_Q8_0:   return "Q8_0";
        case GGML_Q4_K:   return "Q4_K";
        case GGML_Q5_K:   return "Q5_K";
        case GGML_Q6_K:   return "Q6_K";
        case GGML_IQ4_NL: return "IQ4_NL";
        case GGML_IQ4_XS: return "IQ4_XS";
        default:          return "UNKNOWN";
    }
}

struct TensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t nbytes = 0;
    const uint8_t* host_ptr = nullptr;
};

struct ModelConfig {
    std::string arch;
    std::string name;
    int n_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int vocab_size = 0;
    int max_ctx_train = 4096;
    int orig_ctx_len = 4096;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float rope_attn_factor = 1.0f;
    bool rope_neox = false;
    int bos_id = -1;
    int eos_id = -1;
    int eot_id = -1;
};

class GGUFFile {
public:
    MappedFile file;
    ModelConfig cfg;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, int64_t> meta_i;
    std::unordered_map<std::string, double> meta_f;
    std::unordered_map<std::string, std::string> meta_s;
    uint64_t data_offset = 0;
    uint64_t alignment = 32;

    explicit GGUFFile(const std::string& path) : file(path) { parse(); }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const TensorInfo& require(const std::string& name) const {
        const TensorInfo* t = find(name);
        if (!t) throw std::runtime_error("Missing required GGUF tensor: " + name);
        return *t;
    }

private:
    size_t pos_ = 0;

    template <typename T>
    T read_pod() {
        if (pos_ + sizeof(T) > file.size) throw std::runtime_error("GGUF truncated");
        T v{};
        std::memcpy(&v, file.data + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read_pod<uint64_t>();
        if (pos_ + len > file.size) throw std::runtime_error("GGUF string truncated");
        std::string s(reinterpret_cast<const char*>(file.data + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return s;
    }

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: throw std::runtime_error("Unknown GGUF scalar type: " + std::to_string(t));
        }
    }

    void skip_val(uint32_t t) {
        if (t == 8) {
            uint64_t len = read_pod<uint64_t>();
            pos_ += static_cast<size_t>(len);
        } else if (t == 9) {
            uint32_t at = read_pod<uint32_t>();
            uint64_t cnt = read_pod<uint64_t>();
            if (at == 8) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t len = read_pod<uint64_t>();
                    pos_ += static_cast<size_t>(len);
                }
            } else {
                pos_ += scalar_size(at) * static_cast<size_t>(cnt);
            }
        } else {
            pos_ += scalar_size(t);
        }
    }

    void parse() {
        if (file.size < 24 || std::memcmp(file.data, "GGUF", 4) != 0)
            throw std::runtime_error("Not a valid GGUF file");
        pos_ = 4;
        uint32_t ver = read_pod<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version: " + std::to_string(ver));
        uint64_t n_tensors = read_pod<uint64_t>();
        uint64_t n_kv = read_pod<uint64_t>();

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t t = read_pod<uint32_t>();
            switch (t) {
                case 0:  meta_i[k] = read_pod<uint8_t>(); break;
                case 1:  meta_i[k] = read_pod<int8_t>(); break;
                case 2:  meta_i[k] = read_pod<uint16_t>(); break;
                case 3:  meta_i[k] = read_pod<int16_t>(); break;
                case 4:  meta_i[k] = read_pod<uint32_t>(); break;
                case 5:  meta_i[k] = read_pod<int32_t>(); break;
                case 6:  meta_f[k] = read_pod<float>(); break;
                case 7:  meta_i[k] = read_pod<uint8_t>(); break;
                case 8: {
                    std::string s = read_str();
                    if (s.size() <= 4096) meta_s[k] = std::move(s);
                    break;
                }
                case 10: meta_i[k] = static_cast<int64_t>(read_pod<uint64_t>()); break;
                case 11: meta_i[k] = read_pod<int64_t>(); break;
                case 12: meta_f[k] = read_pod<double>(); break;
                default: skip_val(t); break;
            }
        }

        if (meta_i.count("general.alignment")) alignment = static_cast<uint64_t>(meta_i["general.alignment"]);

        std::vector<TensorInfo> list;
        list.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            ti.n_dims = read_pod<uint32_t>();
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                uint64_t dim = read_pod<uint64_t>();
                if (d < 4) ti.ne[d] = dim;
            }
            ti.type = read_pod<uint32_t>();
            ti.offset = read_pod<uint64_t>();
            uint64_t rows = ti.ne[1] * ti.ne[2] * ti.ne[3];
            ti.nbytes = ggml_row_bytes(ti.type, ti.ne[0]) * static_cast<size_t>(rows);
            list.push_back(std::move(ti));
        }

        data_offset = (pos_ + alignment - 1) & ~(alignment - 1);
        for (auto& ti : list) {
            if (data_offset + ti.offset + ti.nbytes > file.size)
                throw std::runtime_error("Tensor out of bounds: " + ti.name);
            ti.host_ptr = file.data + data_offset + ti.offset;
            tensors[ti.name] = ti;
        }

        // Populate unified ModelConfig
        cfg.arch = meta_s.count("general.architecture") ? meta_s["general.architecture"] : "llama";
        cfg.name = meta_s.count("general.name") ? meta_s["general.name"] : cfg.arch;
        const std::string p = cfg.arch + ".";

        auto gi = [&](const std::string& suffix, int def) -> int {
            auto it = meta_i.find(p + suffix);
            return it == meta_i.end() ? def : static_cast<int>(it->second);
        };
        auto gf = [&](const std::string& suffix, float def) -> float {
            auto it = meta_f.find(p + suffix);
            return it == meta_f.end() ? def : static_cast<float>(it->second);
        };

        cfg.n_layers = gi("block_count", 0);
        cfg.n_embd = gi("embedding_length", 0);
        cfg.n_ff = gi("feed_forward_length", 0);
        cfg.n_heads = gi("attention.head_count", 0);
        cfg.n_kv_heads = gi("attention.head_count_kv", cfg.n_heads);
        cfg.head_dim = gi("attention.key_length", cfg.n_heads > 0 ? cfg.n_embd / cfg.n_heads : 0);
        cfg.rope_dim = gi("rope.dimension_count", cfg.head_dim);
        cfg.max_ctx_train = gi("context_length", 4096);
        cfg.orig_ctx_len = gi("rope.scaling.original_context_length", cfg.max_ctx_train);
        cfg.rms_eps = gf("attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.rope_theta = gf("rope.freq_base", 10000.0f);
        cfg.rope_attn_factor = gf("rope.scaling.attn_factor", 1.0f);

        // Exact RoPE convention matching llama.cpp
        cfg.rope_neox = (cfg.arch == "qwen2" || cfg.arch == "qwen3" || cfg.arch == "phi3");

        const TensorInfo& emb = require("token_embd.weight");
        cfg.vocab_size = static_cast<int>(emb.ne[1]);

        if (meta_i.count("tokenizer.ggml.bos_token_id")) cfg.bos_id = static_cast<int>(meta_i["tokenizer.ggml.bos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eos_token_id")) cfg.eos_id = static_cast<int>(meta_i["tokenizer.ggml.eos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eot_token_id")) cfg.eot_id = static_cast<int>(meta_i["tokenizer.ggml.eot_token_id"]);
    }
};

} // namespace b70
