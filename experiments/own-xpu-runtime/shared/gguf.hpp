#pragma once
// shared/gguf.hpp — Canonical GGML Type Registry, IEEE-754 Dequant / BF16-Split Primitives,
// Zero-Copy GGUF v2/v3 Reader, and Unified ModelConfig (dense, Gemma 4 dense/MoE, Qwen 3.5/3.6/3.8 dense/MoE).
//
// Host-safe under -DB70_SHARED_HOST_ONLY (no SYCL dependency required for parsing/unit-tests).
// Bit-identical type IDs, block sizes, and scalar helpers to inkling2/src/{gguf,formats,bfsplit}.hpp.

#include "platform.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef B70_SHARED_HOST_ONLY
  #include <sycl/sycl.hpp>
#endif

namespace b70 {

// Canonical GGML tensor type IDs (matches ggml/include/ggml.h & inkling2/src/gguf.hpp bit-for-bit)
enum GGMLType : uint32_t {
    GGML_F32     = 0,
    GGML_F16     = 1,
    GGML_Q4_0    = 2,
    GGML_Q4_1    = 3,
    GGML_Q5_0    = 6,
    GGML_Q5_1    = 7,
    GGML_Q8_0    = 8,
    GGML_Q8_1    = 9,
    GGML_Q2_K    = 10,
    GGML_Q3_K    = 11,
    GGML_Q4_K    = 12,
    GGML_Q5_K    = 13,
    GGML_Q6_K    = 14,
    GGML_Q8_K    = 15,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS  = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S   = 19,
    GGML_IQ4_NL  = 20,
    GGML_IQ3_S   = 21,
    GGML_IQ2_S   = 22,
    GGML_IQ4_XS  = 23,
    GGML_I8      = 24,
    GGML_I16     = 25,
    GGML_I32     = 26,
    GGML_I64     = 27,
    GGML_F64     = 28,
    GGML_IQ1_M   = 29,
    GGML_BF16    = 30,
    GGML_MXFP4   = 39,
    GGML_NVFP4   = 40,
};

inline size_t ggml_block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 1;
        case GGML_F16:    return 1;
        case GGML_BF16:   return 1;
        case GGML_I32:    return 1;
        case GGML_Q4_0:   return 32;
        case GGML_Q5_0:   return 32;
        case GGML_Q8_0:   return 32;
        case GGML_Q4_K:   return 256;
        case GGML_Q5_K:   return 256;
        case GGML_Q6_K:   return 256;
        case GGML_IQ4_NL: return 32;
        case GGML_IQ4_XS: return 256;
        case GGML_NVFP4:  return 64;
        default: throw std::runtime_error("Unsupported GGML tensor type: " + std::to_string(t));
    }
}

inline size_t ggml_block_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 4;
        case GGML_F16:    return 2;
        case GGML_BF16:   return 2;
        case GGML_I32:    return 4;
        case GGML_Q4_0:   return 18;
        case GGML_Q5_0:   return 22;
        case GGML_Q8_0:   return 34;
        case GGML_Q4_K:   return 144;
        case GGML_Q5_K:   return 176;
        case GGML_Q6_K:   return 210;
        case GGML_IQ4_NL: return 18;
        case GGML_IQ4_XS: return 136;
        case GGML_NVFP4:  return 36;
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
        case GGML_I32:    return "I32";
        case GGML_Q4_0:   return "Q4_0";
        case GGML_Q5_0:   return "Q5_0";
        case GGML_Q8_0:   return "Q8_0";
        case GGML_Q4_K:   return "Q4_K";
        case GGML_Q5_K:   return "Q5_K";
        case GGML_Q6_K:   return "Q6_K";
        case GGML_IQ4_NL: return "IQ4_NL";
        case GGML_IQ4_XS: return "IQ4_XS";
        case GGML_NVFP4:  return "NVFP4";
        default:          return "UNKNOWN";
    }
}

// -----------------------------------------------------------------------------
// Shared Host+Device IEEE-754 Scalar Helpers (bit-identical to inkling2/src/{formats,bfsplit}.hpp)
// -----------------------------------------------------------------------------

inline float mac(float acc, float a, float b) {
#if defined(B70_NO_FMA) || defined(INK_NO_FMA)
    const float p = a * b;
    return acc + p;
#elif !defined(B70_SHARED_HOST_ONLY)
    return sycl::fma(a, b, acc);
#else
    return std::fma(a, b, acc);
#endif
}

inline float f16_bits_to_f32(uint16_t h) {
#ifndef B70_SHARED_HOST_ONLY
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
#endif
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

// Exact round-to-nearest-even FP32 -> BF16 bits & 3-part exact split (x = a + b + c exact!)
// Matches inkling2/src/bfsplit.hpp bit-for-bit.
inline uint16_t bf_rn(float f) {
#ifndef B70_SHARED_HOST_ONLY
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
#else
    const uint32_t u = std::bit_cast<uint32_t>(f);
#endif
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline void bf16_split3(float x, uint16_t& a, uint16_t& b, uint16_t& c) {
    a = bf_rn(x);
    const float r1 = x - bf16_bits_to_f32(a);
    b = bf_rn(r1);
    c = bf_rn(r1 - bf16_bits_to_f32(b));
}

inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline float rd_f32(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0])
               | (static_cast<uint32_t>(p[1]) << 8)
               | (static_cast<uint32_t>(p[2]) << 16)
               | (static_cast<uint32_t>(p[3]) << 24);
#ifndef B70_SHARED_HOST_ONLY
    return sycl::bit_cast<float>(u);
#else
    return std::bit_cast<float>(u);
#endif
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

inline float iq4nl_val(int idx) {
    constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return static_cast<float>(kvalues_iq4nl[idx & 15]);
}

inline float nvfp4_val(int idx) {
    constexpr int8_t kvalues_mxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    return static_cast<float>(kvalues_mxfp4[idx & 15]);
}

inline float ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF, m = x & 0x7;
#ifndef B70_SHARED_HOST_ONLY
    float raw = (e == 0) ? sycl::ldexp(static_cast<float>(m), -9)
                         : sycl::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
#else
    float raw = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                         : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
#endif
    return raw * 0.5f;
}

// -----------------------------------------------------------------------------
// GGUF Tensor & Unified ModelConfig
// -----------------------------------------------------------------------------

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

    // MoE extensions (Gemma-4-26B-A4B, Qwen3.6-35B-A3B / qwen35moe, qwen3moe)
    int expert_count = 0;
    int expert_used_count = 0;
    int expert_ff_len = 0;
    int expert_shared_ff_len = 0;

    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float rope_attn_factor = 1.0f;
    bool rope_neox = false;
    int bos_id = -1;
    int eos_id = -1;
    int eot_id = -1;

    // Gemma 4 extensions
    int swa_window = 0;
    int head_dim_swa = 0;
    int rope_dim_swa = 0;
    float rope_theta_swa = 10000.0f;
    float final_logit_softcap = 0.0f;
    int shared_kv_layers = 0;
    int n_embd_per_layer = 0;
    std::vector<int> layer_kv_heads;
    std::vector<bool> layer_is_swa;

    // Qwen 3.5 / 3.6 / 3.8 hybrid Gated DeltaNet extensions
    int full_attn_interval = 4;
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 32;
    int ssm_inner_size = 0;
    std::vector<bool> layer_is_recurrent;
};

class GGUFFile {
public:
    MappedFile file;
    ModelConfig cfg;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, int64_t> meta_i;
    std::unordered_map<std::string, double> meta_f;
    std::unordered_map<std::string, std::string> meta_s;
    std::unordered_map<std::string, std::vector<int64_t>> meta_ia;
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

    int64_t read_int_scalar(uint32_t t) {
        switch (t) {
            case 0:  return read_pod<uint8_t>();
            case 1:  return read_pod<int8_t>();
            case 2:  return read_pod<uint16_t>();
            case 3:  return read_pod<int16_t>();
            case 4:  return read_pod<uint32_t>();
            case 5:  return read_pod<int32_t>();
            case 7:  return read_pod<uint8_t>();
            case 10: return static_cast<int64_t>(read_pod<uint64_t>());
            case 11: return read_pod<int64_t>();
            default: throw std::runtime_error("Not an integer GGUF scalar type");
        }
    }

    void read_or_skip_array(const std::string& k) {
        uint32_t at = read_pod<uint32_t>();
        uint64_t cnt = read_pod<uint64_t>();
        if (at == 8) {
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t len = read_pod<uint64_t>();
                pos_ += static_cast<size_t>(len);
            }
        } else if (cnt <= 512 && (at == 0 || at == 1 || at == 2 || at == 3 || at == 4 || at == 5 || at == 7 || at == 10 || at == 11)) {
            std::vector<int64_t> arr;
            arr.reserve(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) arr.push_back(read_int_scalar(at));
            meta_ia[k] = std::move(arr);
        } else {
            pos_ += scalar_size(at) * static_cast<size_t>(cnt);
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
                case 0: case 1: case 2: case 3: case 4: case 5: case 7: case 10: case 11:
                    meta_i[k] = read_int_scalar(t); break;
                case 6:  meta_f[k] = read_pod<float>(); break;
                case 12: meta_f[k] = read_pod<double>(); break;
                case 8: {
                    std::string s = read_str();
                    if (s.size() <= 4096) meta_s[k] = std::move(s);
                    break;
                }
                case 9:
                    read_or_skip_array(k); break;
                default:
                    throw std::runtime_error("Unknown GGUF kv type: " + std::to_string(t));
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

        cfg.expert_count = gi("expert_count", 0);
        cfg.expert_used_count = gi("expert_used_count", 0);
        cfg.expert_ff_len = gi("expert_feed_forward_length", cfg.n_ff);
        cfg.expert_shared_ff_len = gi("expert_shared_feed_forward_length", cfg.expert_ff_len);

        cfg.rms_eps = gf("attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.rope_theta = gf("rope.freq_base", 10000.0f);
        cfg.rope_attn_factor = gf("rope.scaling.attn_factor", 1.0f);

        cfg.rope_neox = (cfg.arch == "qwen2" || cfg.arch == "qwen3" || cfg.arch == "qwen3moe" ||
                         cfg.arch == "phi3" || cfg.arch == "gemma4" ||
                         cfg.arch == "qwen35" || cfg.arch == "qwen35moe");

        // Gemma 4 per-layer arrays & parameters
        cfg.swa_window = gi("attention.sliding_window", 0);
        cfg.head_dim_swa = gi("attention.key_length_swa", cfg.head_dim);
        cfg.rope_dim_swa = gi("rope.dimension_count_swa", cfg.head_dim_swa);
        cfg.rope_theta_swa = gf("rope.freq_base_swa", 10000.0f);
        cfg.final_logit_softcap = gf("final_logit_softcapping", 0.0f);
        cfg.shared_kv_layers = gi("attention.shared_kv_layers", 0);
        cfg.n_embd_per_layer = gi("embedding_length_per_layer_input", 0);

        cfg.layer_kv_heads.assign(cfg.n_layers, cfg.n_kv_heads);
        if (auto it = meta_ia.find(p + "attention.head_count_kv"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_kv_heads[l] = static_cast<int>(it->second[l]);
            if (!cfg.layer_kv_heads.empty()) cfg.n_kv_heads = cfg.layer_kv_heads[0];
        }
        cfg.layer_is_swa.assign(cfg.n_layers, false);
        if (auto it = meta_ia.find(p + "attention.sliding_window_pattern"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_is_swa[l] = (it->second[l] != 0);
        }

        // Qwen 3.5 / 3.6 / 3.8 hybrid Gated DeltaNet parameters
        cfg.full_attn_interval = gi("full_attention_interval", 4);
        cfg.ssm_conv_kernel = gi("ssm.conv_kernel", 4);
        cfg.ssm_state_size = gi("ssm.state_size", 128);
        cfg.ssm_group_count = gi("ssm.group_count", 16);
        cfg.ssm_time_step_rank = gi("ssm.time_step_rank", 32);
        cfg.ssm_inner_size = gi("ssm.inner_size", 0);
        cfg.layer_is_recurrent.assign(cfg.n_layers, false);
        if (cfg.arch == "qwen35" || cfg.arch == "qwen35moe") {
            if (auto it = meta_ia.find(p + "attention.recurrent_layers"); it != meta_ia.end()) {
                for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                    cfg.layer_is_recurrent[l] = (it->second[l] != 0);
            } else {
                for (int l = 0; l < cfg.n_layers; ++l)
                    cfg.layer_is_recurrent[l] = ((l + 1) % cfg.full_attn_interval != 0);
            }
        }

        if (const TensorInfo* emb = find("token_embd.weight")) {
            cfg.vocab_size = static_cast<int>(emb->ne[1]);
        }

        if (meta_i.count("tokenizer.ggml.bos_token_id")) cfg.bos_id = static_cast<int>(meta_i["tokenizer.ggml.bos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eos_token_id")) cfg.eos_id = static_cast<int>(meta_i["tokenizer.ggml.eos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eot_token_id")) cfg.eot_id = static_cast<int>(meta_i["tokenizer.ggml.eot_token_id"]);
    }
};

} // namespace b70
