#pragma once
// shared/gguf.hpp — Canonical GGML Type Registry, IEEE-754 Dequant / BF16-Split Primitives,
// Zero-Copy GGUF v2/v3 Reader, and Unified ModelConfig (dense, Gemma 4 dense/MoE, Qwen 3.5/3.6/3.8 dense/MoE).
//
// Host-safe under -DB70_SHARED_HOST_ONLY (no SYCL dependency required for parsing/unit-tests).
// Bit-identical type IDs, block sizes, and scalar helpers to inkling2/src/{gguf,formats,bfsplit}.hpp.

#include "ggml_types.hpp"
#include "platform.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_GGUF_METADATA_ONLY)
  #include <sycl/sycl.hpp>
#endif

namespace b70 {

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
    const MappedFile* file_ptr = nullptr;
};

class GGUFFile;

inline constexpr const char kLcoUnsupportedMsg[] =
    "Unsupported LCO expert-major packed GGUF format (les.moe.layout=moe.expert_major_packed_v1 / "
    "*.moe_exps_packed.weight); use standard GGUF quantizations.";

// MiniCPM-o 5.5 / ZYXT exports with general.architecture minicpmo5_5 or zyxt run on the Qwen3.5 graph.
// cfg.arch and the metadata prefix p = arch + "." stay original; use is_qwen35_family_arch for dispatch.
constexpr bool is_qwen35_alias_arch(std::string_view arch) noexcept {
    return arch == "minicpmo5_5" || arch == "zyxt";
}
constexpr bool is_qwen35_family_arch(std::string_view arch) noexcept {
    return arch == "qwen35" || arch == "qwen35moe" || is_qwen35_alias_arch(arch);
}

// A layer-only tensor directory. Each view points directly into its source mmap.
struct Qwen4MtpWeights {
    std::unique_ptr<GGUFFile> gguf_source;
    std::vector<std::unique_ptr<MappedFile>> shards;
    std::unordered_map<std::string, TensorInfo> tensors;
    bool hf_layout = false; // HF RMSNorm weights need a unit offset at upload.

    const TensorInfo* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorInfo& require(const std::string& name) const {
        if (const auto* view = find(name)) return *view;
        throw std::runtime_error("Missing required --mtp-weights tensor: " + name);
    }
};

struct ModelConfig {
    std::string arch;
    std::string name;
    int n_layers = 0;
    int nextn_predict_layers = 0;
    int n_embd = 0;
    int n_ff = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int vocab_size = 0;
    int max_ctx_train = 4096;
    int orig_ctx_len = 4096;

    int n_trunk_layers() const { return n_layers - nextn_predict_layers; }

    // MoE extensions (Gemma-4-26B-A4B, Qwen3.6-35B-A3B / qwen35moe, qwen3moe, qwen4exp)
    int expert_count = 0;
    int expert_used_count = 0;
    int expert_ff_len = 0;
    int expert_shared_ff_len = 0;
    float expert_weights_scale = 1.0f;

    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float rope_attn_factor = 1.0f;
    bool rope_neox = false;
    int bos_id = -1;
    int eos_id = -1;
    int eot_id = -1;
    std::vector<int32_t> control_token_ids;

    // Sliding attention and output transforms (Gemma 4 / Muse Glimmer).
    int swa_window = 0;
    int head_dim_swa = 0;
    int rope_dim_swa = 0;
    float rope_theta_swa = 10000.0f;
    float final_logit_softcap = 0.0f;
    float logit_scale = 1.0f;
    int shared_kv_layers = 0;
    int n_embd_per_layer = 0;
    std::vector<int> layer_kv_heads;
    std::vector<bool> layer_is_swa;

    // Qwen 3.5 / 3.6 / 3.8 / 4 hybrid Gated DeltaNet extensions
    int full_attn_interval = 4;
    void set_full_attn_interval(int64_t interval) {
        if (interval <= 0 || interval > std::numeric_limits<int>::max())
            throw std::runtime_error("Invalid full_attention_interval: " + std::to_string(interval));
        full_attn_interval = static_cast<int>(interval);
    }
    int ssm_conv_kernel = 4;
    int ssm_state_size = 128;
    int ssm_group_count = 16;
    int ssm_time_step_rank = 32;
    int ssm_inner_size = 0;
    std::vector<bool> layer_is_recurrent;

    // Qwen 4 (qwen4exp) Hyper-Connections, QSA MQA Indexer, & PLE n-gram hash extensions
    int hc_mult = 0;
    int hc_low_rank = 0;
    int indexer_n_head = 0;
    int indexer_head_dim = 0;
    int indexer_top_k = 0;
    int indexer_kpool = 0;
    std::vector<int> compress_ratios;
    std::vector<int> rope_sections;

    std::vector<bool> layer_is_ple;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_n_heads = 0;
    int ple_conv_kernel = 0;
    int ple_eos_token_id = -1;
    int ple_image_token_id = 0;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    // HuggingFace Safetensors checkpoint metadata (BF16 and XeBit4)
    bool is_bf16_hf = false;
    bool is_xebit4_hf = false;
    bool hf_gdn_grouped = false; // HF interleaved GDN V-head ordering: h_k = (hv_offset + h_v) / (H_v / H_k)
    int had_seed = 101;
    int had_block = 128;

    // Wave-16B MLA + sparse MoE (deepseek2: DeepSeek-V2 / Coder-V2-Lite, GLM-4.7-Flash; glm4moelite). Semantics follow
    // llama.cpp src/models/deepseek2.cpp + llama-context.cpp (YaRN) so the absorbed-latent graph reproduces it.
    int head_dim_v = 0;                 // attention.value_length (as stored: 128 V2-Lite, 512 GLM absorbed width)
    int q_lora_rank = 0;                // 0: plain attn_q (V2-Lite); > 0: attn_q_a -> attn_q_a_norm -> attn_q_b
    int kv_lora_rank = 0;               // latent width (512)
    int key_length_mla = 0;             // per-head q/k width (nope + rope): key_length_mla, else key_length
    int value_length_mla = 0;           // per-head v width after W_vb: value_length_mla, else value_length
    int leading_dense_block_count = 0;  // blk.[0, n) use the dense ffn_{gate,up,down}
    int expert_shared_count = 0;
    int expert_gating_func = 0;         // 1 softmax, 2 sigmoid, 3 softmax_weight, 4 sqrt_softplus
    bool expert_weights_norm = false;
    int expert_group_count = 0;
    int expert_group_used_count = 0;
    std::string rope_scaling_type = "linear";   // none | linear | yarn | longrope
    float rope_freq_scale = 1.0f;       // 1 / rope.scaling.factor (1 when the type is none or no factor)
    float yarn_factor = 1.0f;           // rope.scaling.factor (1 when absent)
    int yarn_orig_ctx = 0;              // rope.scaling.original_context_length (else context_length)
    float yarn_log_mul = 0.0f;          // llama.cpp hparams.rope_yarn_log_mul: GGUF value / 0.1 for deepseek2
    float yarn_ext_factor = 0.0f;       // resolved: 1 for yarn, 0 otherwise (unless the file sets it)
    float yarn_attn_factor = 1.0f;      // resolved llama.cpp cparams.yarn_attn_factor (passed to ggml_rope_ext)
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    // Derived deepseek2 constants (finalize_config): the RoPE cos/sin multiplier ggml applies, and the kq scale.
    float mla_rope_mscale = 1.0f;       // attn_factor * (1 + 0.1 ln(1 / freq_scale)) when ext_factor != 0
    float mla_attn_scale = 0.0f;        // mscale^2 / sqrt(key_length_mla)

    // mistral3 (Ministral 3, Devstral Small 2), resolved by finalize_mistral3_config. The yarn_* fields above hold its YaRN
    // parameters; there yarn_log_mul is the GGUF value as stored (no / 0.1). Every other arch keeps these defaults.
    bool use_yarn_rope = false;         // the graph synthesizes RoPE divisors (compute_yarn_rope_factors)
    float rope_mscale_sq = 1.0f;        // (cos/sin multiplier)^2, folded into the attention scale: Q and K both carry it
    float attn_temp_scale = 0.0f;       // attention.temperature_scale (0: no temperature)
    int attn_temp_length = 0;           // positions per temperature step: llama.cpp n_attn_temp_floor_scale
    float attn_temp_offset = 0.0f;      // llama.cpp f_attn_temp_offset

    bool is_mla_moe_arch() const { return arch == "deepseek2" || arch == "glm4moelite"; }
};

// -----------------------------------------------------------------------------
// YaRN RoPE and attention temperature (mistral3). Host math, shared with the unit test.
// -----------------------------------------------------------------------------

// llama.cpp llama_context: the net multiplier of cos and sin with YaRN on. Its 1 / (1 + 0.1 ln factor) correction cancels the
// one in ggml's rope_yarn(), so neither appears here.
inline float compute_yarn_mscale(float factor, float log_mul) {
    auto get_mscale = [](float scale, float m) { return scale <= 1.0f ? 1.0f : 0.1f * m * std::log(scale) + 1.0f; };
    return log_mul != 0.0f ? get_mscale(factor, 1.0f) / get_mscale(factor, log_mul) : get_mscale(factor, 1.0f);
}

// Divisors of the rope_dim / 2 inverse frequencies, as launch_rope() applies them (freq / rope_factors[i], i = rotation pair).
// ggml rope_yarn(): angle = interp * (1 - mix) + extrap * mix with interp = extrap / factor and mix = (1 - ramp) * ext_factor.
// ext_factor 1 keeps the fast pairs (divisor 1) and interpolates the slow ones (divisor `factor`); 0 is linear scaling.
inline std::vector<float> compute_yarn_rope_factors(int rope_dim, float theta, float factor, int orig_ctx, float beta_fast,
                                                    float beta_slow, float ext_factor) {
    auto positive = [](float v) { return std::isfinite(v) && v > 0.0f; };
    if (rope_dim <= 0 || rope_dim > 512 || rope_dim % 2 != 0 || !positive(theta) || theta <= 1.0f || !positive(factor) ||
        !std::isfinite(ext_factor) || ext_factor < 0.0f || ext_factor > 1.0f ||
        (ext_factor != 0.0f && (orig_ctx <= 0 || !positive(beta_fast) || !positive(beta_slow))))
        throw std::runtime_error("invalid YaRN RoPE parameters");
    float low = 0.0f, high = 0.0f;
    if (ext_factor != 0.0f) {
        // ggml_rope_yarn_corr_dims, in float like the reference. Its upper bound is rope_dim - 1, not rope_dim / 2 - 1.
        constexpr float two_pi = 6.283185307179586f;
        auto corr_dim = [&](float n_rot) {
            return static_cast<float>(rope_dim) * std::log(static_cast<float>(orig_ctx) / (n_rot * two_pi)) / (2.0f * std::log(theta));
        };
        low = std::max(0.0f, std::floor(corr_dim(beta_fast)));
        high = std::min(static_cast<float>(rope_dim - 1), std::ceil(corr_dim(beta_slow)));
    }
    std::vector<float> divisors(static_cast<size_t>(rope_dim / 2));
    for (size_t i = 0; i < divisors.size(); ++i) {
        const float ramp = std::clamp((static_cast<float>(i) - low) / std::max(0.001f, high - low), 0.0f, 1.0f);
        const double mix = static_cast<double>(1.0f - ramp) * ext_factor;
        divisors[i] = static_cast<float>(1.0 / ((1.0 - mix) / factor + mix));
    }
    return divisors;
}

// Q multiplier at one position (llama.cpp llm_graph_input_attn_temp): 1 + scale * ln(1 + floor((pos + offset) / length)).
// The first `length` positions get exactly 1. FP32 only, and Math supplies log and floor, so that the SYCL kernel runs this too.
struct HostFloatMath {
    static float log(float v) { return std::log(v); }
    static float floor(float v) { return std::floor(v); }
};
template <class Math = HostFloatMath>
inline float compute_attn_temp_scale(int pos, float offset, int length, float temp_scale) {
    const float step = Math::floor((static_cast<float>(pos) + offset) / static_cast<float>(length));
    return step > 0.0f ? Math::log(step + 1.0f) * temp_scale + 1.0f : 1.0f;
}
// False while every position up to max_pos has the multiplier 1: the launch can be skipped.
inline bool attn_temp_active(const ModelConfig& cfg, int max_pos) {
    return cfg.attn_temp_scale != 0.0f &&
           static_cast<float>(max_pos) + cfg.attn_temp_offset >= static_cast<float>(cfg.attn_temp_length);
}

class GGUFFile {
public:
    MappedFile file;
    std::vector<std::unique_ptr<MappedFile>> extra_files;
    ModelConfig cfg;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, int64_t> meta_i;
    std::unordered_map<std::string, double> meta_f;
    std::unordered_map<std::string, std::string> meta_s;
    std::unordered_map<std::string, std::vector<int64_t>> meta_ia;
    std::unordered_map<std::string, std::vector<std::string>> meta_sa;
    uint64_t data_offset = 0;
    uint64_t alignment = 32;
    std::vector<std::string> split_alignment_warnings;
    Qwen4MtpWeights mtp_override;

    // The cross-format implementation lives with the safetensors header parser.
    size_t load_mtp_override(const std::string& path);

    struct SingleFileOnly {};
    GGUFFile(const std::string& path, SingleFileOnly) : file(path) {
        parse_file(file, true);
        check_prism_version_present();
    }

    explicit GGUFFile(const std::string& path, const std::string& extra_ple_path = "")
        : file(path) {
        ShardAlignmentInfo primary_align = parse_file(file, true);
        primary_align.path = path;
        discover_and_load_splits(path, extra_ple_path, primary_align);
        check_prism_version_present();
        finalize_config();
    }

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
    struct ShardAlignmentInfo {
        std::string path;
        bool has_explicit = false;
        uint64_t alignment = 32;
    };

    const MappedFile* cur_file_ = nullptr;
    size_t pos_ = 0;
    std::vector<int32_t> control_token_ids_;
    bool has_prism_metadata_ = false;

    void check_prism_version_present() const {
        if (has_prism_metadata_ && !meta_i.count("prism.hadamard.version"))
            throw std::runtime_error("missing prism.hadamard.version");
    }

    // GGUF wire types used by the Prism v1 metadata in llama.cpp PR #29077.
    static void check_prism_field_type(const std::string& key, uint32_t type) {
        int expected = -1;
        if (key == "prism.hadamard.version" || key == "prism.hadamard.block_size") expected = 4;
        else if (key == "prism.hadamard.gdn_v_grouped") expected = 7;
        else if (key == "prism.hadamard.transform" || key == "prism.hadamard.axis" ||
                 key == "prism.hadamard.sign_mode") expected = 8;
        else if (key == "prism.hadamard.weight_names" || key == "prism.hadamard.inverse_weight_names" ||
                 key == "prism.hadamard.sign_widths" || key == "prism.hadamard.sign_values") expected = 9;
        if (expected >= 0 && type != static_cast<uint32_t>(expected))
            throw std::runtime_error("invalid GGUF field type for " + key);
    }

    template <typename T>
    T read_pod() {
        if (sizeof(T) > cur_file_->size - pos_) throw std::runtime_error("GGUF truncated");
        T v{};
        std::memcpy(&v, cur_file_->data + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read_pod<uint64_t>();
        if (len > static_cast<uint64_t>(cur_file_->size - pos_)) throw std::runtime_error("GGUF string truncated");
        std::string s(reinterpret_cast<const char*>(cur_file_->data + pos_), static_cast<size_t>(len));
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

    void read_or_skip_array(const std::string& k, bool store_meta) {
        uint32_t at = read_pod<uint32_t>();
        uint64_t cnt = read_pod<uint64_t>();
        const bool prism_names = k == "prism.hadamard.weight_names" || k == "prism.hadamard.inverse_weight_names";
        const bool prism_signs = k == "prism.hadamard.sign_widths" || k == "prism.hadamard.sign_values";
        if ((prism_names && at != 8) || (prism_signs && at != 5))
            throw std::runtime_error("invalid GGUF array element type for " + k);
        const size_t min_element_bytes = at == 8 ? sizeof(uint64_t) : scalar_size(at);
        if (cnt > (cur_file_->size - pos_) / min_element_bytes)
            throw std::runtime_error("GGUF array truncated: " + k);
        if (at == 8) {
            const bool save_strings = store_meta && prism_names;
            std::vector<std::string> strings;
            if (save_strings) strings.reserve(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t len = read_pod<uint64_t>();
                if (len > static_cast<uint64_t>(cur_file_->size - pos_)) {
                    throw std::runtime_error("GGUF string array truncated");
                }
                if (save_strings) {
                    strings.emplace_back(reinterpret_cast<const char*>(cur_file_->data + pos_), static_cast<size_t>(len));
                }
                pos_ += static_cast<size_t>(len);
            }
            if (save_strings) meta_sa[k] = std::move(strings);
        } else if (store_meta && k == "tokenizer.ggml.token_type" && (at == 4 || at == 5)) {
            control_token_ids_.clear();
            for (uint64_t i = 0; i < cnt; ++i) {
                int64_t v = read_int_scalar(at);
                // LLAMA_TOKEN_TYPE_CONTROL == 3 (e.g. <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>)
                if (v == 3 && control_token_ids_.size() < 1024u) {
                    control_token_ids_.push_back(static_cast<int32_t>(i));
                }
            }
        } else if (store_meta && (cnt <= 512 || prism_signs) &&
                   (at == 0 || at == 1 || at == 2 || at == 3 || at == 4 || at == 5 || at == 7 || at == 10 || at == 11)) {
            std::vector<int64_t> arr;
            arr.reserve(static_cast<size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) arr.push_back(read_int_scalar(at));
            meta_ia[k] = std::move(arr);
        } else {
            pos_ += min_element_bytes * static_cast<size_t>(cnt);
        }
    }

    ShardAlignmentInfo parse_file(const MappedFile& mf, bool is_primary, bool is_ple_sidecar = false) {
        cur_file_ = &mf;
        if (mf.size < 24 || std::memcmp(mf.data, "GGUF", 4) != 0)
            throw std::runtime_error("Not a valid GGUF file");
        pos_ = 4;
        uint32_t ver = read_pod<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version: " + std::to_string(ver));
        uint64_t n_tensors = read_pod<uint64_t>();
        uint64_t n_kv = read_pod<uint64_t>();

        uint64_t file_align = 32;
        bool has_explicit_align = false;
        std::unordered_set<std::string> prism_keys;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t t = read_pod<uint32_t>();
            if (k.rfind("prism.hadamard.", 0) == 0) {
                has_prism_metadata_ = true;
                check_prism_field_type(k, t);
                if (!prism_keys.insert(k).second) throw std::runtime_error("duplicate GGUF field: " + k);
            }
            switch (t) {
                case 0: case 1: case 2: case 3: case 4: case 5: case 7: case 10: case 11: {
                    int64_t v = read_int_scalar(t);
                    if (k == "prism.hadamard.gdn_v_grouped" && v > 1)
                        throw std::runtime_error("invalid boolean for " + k);
                    if (k == "general.alignment") {
                        file_align = static_cast<uint64_t>(v);
                        has_explicit_align = true;
                    }
                    if (is_primary || !meta_i.count(k)) meta_i[k] = v;
                    break;
                }
                case 6: {
                    float v = read_pod<float>();
                    if (is_primary || !meta_f.count(k)) meta_f[k] = v;
                    break;
                }
                case 12: {
                    double v = read_pod<double>();
                    if (is_primary || !meta_f.count(k)) meta_f[k] = v;
                    break;
                }
                case 8: {
                    std::string s = read_str();
                    if (k == "les.moe.layout" && s == "moe.expert_major_packed_v1")
                        throw std::runtime_error(kLcoUnsupportedMsg);
                    if (s.size() <= 4096 && (is_primary || !meta_s.count(k))) meta_s[k] = std::move(s);
                    break;
                }
                case 9:
                    read_or_skip_array(k, is_primary || (!meta_ia.count(k) && !meta_sa.count(k)));
                    break;
                default:
                    throw std::runtime_error("Unknown GGUF kv type: " + std::to_string(t));
            }
        }

        if (file_align == 0 || (file_align & (file_align - 1)) != 0) {
            throw std::runtime_error("Invalid GGUF alignment (must be non-zero power of two)");
        }
        if (is_primary) alignment = file_align;

        if (n_tensors > static_cast<uint64_t>(mf.size / 16)) {
            throw std::runtime_error("GGUF n_tensors exceeds file capacity");
        }
        std::vector<TensorInfo> list;
        list.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str();
            static constexpr std::string_view kLcoPackedSuffix = ".moe_exps_packed.weight";
            if (ti.name.size() >= kLcoPackedSuffix.size() &&
                ti.name.compare(ti.name.size() - kLcoPackedSuffix.size(), kLcoPackedSuffix.size(), kLcoPackedSuffix) == 0)
                throw std::runtime_error(kLcoUnsupportedMsg);
            ti.n_dims = read_pod<uint32_t>();
            if (ti.n_dims == 0 || ti.n_dims > 4) {
                throw std::runtime_error("Invalid tensor n_dims=" + std::to_string(ti.n_dims) + " for " + ti.name);
            }
            for (uint32_t d = 0; d < ti.n_dims; ++d) {
                uint64_t dim = read_pod<uint64_t>();
                if (dim == 0) {
                    throw std::runtime_error("Zero tensor dimension for " + ti.name);
                }
                ti.ne[d] = dim;
            }
            ti.type = read_pod<uint32_t>();
            // Runtime row sizes can omit auxiliary data such as XeBit4's trailing d_row scales.
            if (ti.type >= GGML_Q8_0_P)
                throw std::runtime_error("Runtime-only GGUF tensor type " + std::to_string(ti.type) + " for " + ti.name);
            ti.offset = read_pod<uint64_t>();
            uint64_t rows = 1;
            for (uint32_t d = 1; d < 4; ++d) {
                if (ti.ne[d] > std::numeric_limits<uint64_t>::max() / rows) {
                    throw std::runtime_error("Tensor dimension overflow: " + ti.name);
                }
                rows *= ti.ne[d];
            }
            size_t rb = ggml_row_bytes(ti.type, ti.ne[0]);
            if (rb > 0 && rows > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / rb)) {
                throw std::runtime_error("Tensor byte size overflow: " + ti.name);
            }
            ti.nbytes = rb * static_cast<size_t>(rows);
            list.push_back(std::move(ti));
        }

        if (static_cast<uint64_t>(pos_) > std::numeric_limits<uint64_t>::max() - (file_align - 1)) {
            throw std::runtime_error("GGUF data offset overflow");
        }
        uint64_t d_off = (static_cast<uint64_t>(pos_) + file_align - 1) & ~(file_align - 1);
        if (is_primary) data_offset = d_off;

        for (auto& ti : list) {
            if (d_off > mf.size || ti.offset > mf.size - d_off || ti.nbytes > mf.size - d_off - ti.offset)
                throw std::runtime_error("Tensor out of bounds: " + ti.name);
            // An explicit PLE file may replace the token table, not base weights.
            const bool replace_ple_table = is_ple_sidecar && ti.name == "per_layer_token_embd.weight";
            if (tensors.count(ti.name) && !replace_ple_table)
                throw std::runtime_error("Duplicate GGUF tensor name: " + ti.name);
            ti.host_ptr = mf.data + d_off + ti.offset;
            ti.file_ptr = &mf;
            if (ti.name == "per_layer_token_embd.weight") {
                mf.advise_random(ti.host_ptr, ti.nbytes);
            }
            tensors[ti.name] = std::move(ti);
        }
        return ShardAlignmentInfo{"", has_explicit_align, file_align};
    }

    void check_split_alignment_consistency(std::vector<ShardAlignmentInfo>& split_shards) {
        if (split_shards.size() < 2) return;
        std::sort(split_shards.begin(), split_shards.end(),
                  [](const ShardAlignmentInfo& a, const ShardAlignmentInfo& b) { return a.path < b.path; });

        std::vector<std::string> custom_desc;
        std::vector<std::string> undeclared_names;
        for (const auto& s : split_shards) {
            std::string base = std::filesystem::path(s.path).filename().string();
            if (base.empty()) base = s.path;
            if (s.has_explicit && s.alignment != 32) {
                custom_desc.push_back(base + " (general.alignment=" + std::to_string(s.alignment) + ")");
            } else if (!s.has_explicit) {
                undeclared_names.push_back(base);
            }
        }
        if (custom_desc.empty() || undeclared_names.empty()) return;

        auto join_list = [](const std::vector<std::string>& items) {
            std::string out;
            for (size_t i = 0; i < items.size(); ++i) {
                if (i) out += ", ";
                out += items[i];
            }
            return out;
        };
        std::string msg =
            "GGUF split alignment mismatch: sibling shard(s) [" + join_list(undeclared_names) +
            "] omit general.alignment (using per-file default 32) while sibling shard(s) [" +
            join_list(custom_desc) +
            "] declare non-default general.alignment. Per-file alignment is preserved without guessing; "
            "if tensor data is corrupted or shifted (upstream llama.cpp #36147 / ce546230), "
            "re-export the split GGUF so every shard explicitly writes general.alignment.";
        split_alignment_warnings.push_back(msg);
        std::fprintf(stderr, "WARNING: %s\n", msg.c_str());
    }

    void discover_and_load_splits(
        const std::string& primary_path,
        const std::string& extra_ple_path,
        const ShardAlignmentInfo& primary_align
    ) {
        std::vector<std::string> loaded_paths;
        loaded_paths.push_back(primary_path);
        std::vector<ShardAlignmentInfo> split_shards;

        // Auto-discover sibling GGUF shards matching "*-NNNNN-of-MMMMM.gguf"
        // (e.g. Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -> -00002-of-00002.gguf)
        const std::string suffix = ".gguf";
        if (primary_path.size() > 20 &&
            primary_path.compare(primary_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            // Pattern length: "-00001-of-00002.gguf" = 20 chars
            const size_t pat_pos = primary_path.size() - 20;
            if (primary_path[pat_pos] == '-' &&
                primary_path.compare(pat_pos + 6, 4, "-of-") == 0) {
                auto parse5 = [&](size_t p) -> int {
                    int val = 0;
                    for (int i = 0; i < 5; ++i) {
                        char c = primary_path[p + i];
                        if (c < '0' || c > '9') return -1;
                        val = val * 10 + (c - '0');
                    }
                    return val;
                };
                int cur_idx = parse5(pat_pos + 1);
                int total_n = parse5(pat_pos + 10);
                if (cur_idx >= 1 && total_n >= 2 && total_n <= 99999) {
                    split_shards.push_back(primary_align);
                    std::string prefix = primary_path.substr(0, pat_pos);
                    for (int s = 1; s <= total_n; ++s) {
                        if (s == cur_idx) continue;
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", s, total_n);
                        std::string sib = prefix + buf;
                        if (std::filesystem::exists(sib)) {
                            // Shard 2+ may hold lazy mmap PLE table; use random access advice on extra shards
                            auto mf = std::make_unique<MappedFile>(sib, true);
                            ShardAlignmentInfo sib_align = parse_file(*mf, false);
                            sib_align.path = sib;
                            split_shards.push_back(std::move(sib_align));
                            extra_files.push_back(std::move(mf));
                            loaded_paths.push_back(sib);
                        }
                    }
                }
            }
        }
        check_split_alignment_consistency(split_shards);

        if (!extra_ple_path.empty()) {
            bool already = false;
            std::error_code ec;
            auto canon_extra = std::filesystem::weakly_canonical(extra_ple_path, ec);
            for (const auto& lp : loaded_paths) {
                if (lp == extra_ple_path || (!ec && std::filesystem::weakly_canonical(lp, ec) == canon_extra)) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                auto mf = std::make_unique<MappedFile>(extra_ple_path, true);
                parse_file(*mf, false, /*is_ple_sidecar=*/true);
                extra_files.push_back(std::move(mf));
            }
        }
    }

    // Wave-16B: deepseek2 / glm4moelite MLA + MoE hyper-parameters, resolved exactly as llama.cpp does
    // (llama_model_deepseek2::load_arch_hparams, llama_context YaRN setup, deepseek2 graph kq_scale).
    void finalize_mla_moe_config(const std::string& p) {
        auto gi = [&](const std::string& suffix, int def) -> int {
            auto it = meta_i.find(p + suffix);
            return it == meta_i.end() ? def : static_cast<int>(it->second);
        };
        auto gf = [&](const std::string& suffix, float def) -> float {
            auto it = meta_f.find(p + suffix);
            return it == meta_f.end() ? def : static_cast<float>(it->second);
        };
        auto has_f = [&](const std::string& suffix) { return meta_f.count(p + suffix) != 0; };

        cfg.head_dim_v = gi("attention.value_length", cfg.head_dim);
        cfg.q_lora_rank = gi("attention.q_lora_rank", 0);
        cfg.kv_lora_rank = gi("attention.kv_lora_rank", 0);
        // llama_hparams::is_mla(): both *_mla keys set; otherwise the MHA head sizes (key_length / value_length).
        const int k_mla = gi("attention.key_length_mla", 0);
        const int v_mla = gi("attention.value_length_mla", 0);
        const bool is_mla = (k_mla != 0 && v_mla != 0);
        cfg.key_length_mla = is_mla ? k_mla : cfg.head_dim;
        cfg.value_length_mla = is_mla ? v_mla : cfg.head_dim_v;
        cfg.leading_dense_block_count = gi("leading_dense_block_count", 0);
        cfg.expert_shared_count = gi("expert_shared_count", 0);
        cfg.expert_group_count = gi("expert_group_count", 0);
        cfg.expert_group_used_count = gi("expert_group_used_count", 0);
        cfg.expert_weights_norm = gi("expert_weights_norm", 0) != 0;
        cfg.expert_gating_func = gi("expert_gating_func", 0);
        int n_vocab = gi("vocab_size", 0);
        if (n_vocab == 0) {
            if (const TensorInfo* emb = find("token_embd.weight")) n_vocab = static_cast<int>(emb->ne[1]);
        }
        if (cfg.expert_gating_func == 0) {
            // llama.cpp: older DeepSeek-V2 / V2.5 GGUFs carry no gating key (softmax); GLM 4.7 Lite uses sigmoid.
            cfg.expert_gating_func = ((cfg.n_layers == 47 || cfg.n_layers == 48) && n_vocab == 154880) ? 2 : 1;
        }
        if (cfg.expert_shared_count > 0 && meta_i.count(p + "expert_shared_feed_forward_length") == 0)
            cfg.expert_shared_ff_len = cfg.expert_ff_len * cfg.expert_shared_count;

        // RoPE scaling (llama_model::load_hparams + llama_context): factor -> freq_scale, yarn -> ext_factor 1.
        if (auto it = meta_s.find(p + "rope.scaling.type"); it != meta_s.end()) cfg.rope_scaling_type = it->second;
        float factor = gf("rope.scaling.factor", 0.0f);
        if (factor == 0.0f) factor = gf("rope.scale_linear", 0.0f);
        cfg.yarn_factor = factor == 0.0f ? 1.0f : factor;
        cfg.rope_freq_scale = factor == 0.0f ? 1.0f : 1.0f / factor;
        if (cfg.rope_scaling_type == "none") cfg.rope_freq_scale = 1.0f;
        cfg.yarn_orig_ctx = cfg.orig_ctx_len > 0 ? cfg.orig_ctx_len : cfg.max_ctx_train;
        cfg.yarn_beta_fast = gf("rope.scaling.yarn_beta_fast", 32.0f);
        cfg.yarn_beta_slow = gf("rope.scaling.yarn_beta_slow", 1.0f);
        cfg.yarn_ext_factor = gf("rope.scaling.yarn_ext_factor", -1.0f);
        if (cfg.yarn_ext_factor < 0.0f) cfg.yarn_ext_factor = (cfg.rope_scaling_type == "yarn") ? 1.0f : 0.0f;
        // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]: the convert script stores 0.1 * mscale_all_dim; llama.cpp divides it out.
        cfg.yarn_log_mul = has_f("rope.scaling.yarn_log_multiplier") ? gf("rope.scaling.yarn_log_multiplier", 0.0f) / 0.1f
                                                                     : 0.0f;
        float attn_factor = gf("rope.scaling.yarn_attn_factor", 1.0f);
        if (cfg.yarn_ext_factor != 0.0f) {
            auto get_mscale = [](float scale, float mscale) {
                return scale <= 1.0f ? 1.0f : (0.1f * mscale * std::log(scale) + 1.0f);
            };
            const float f = 1.0f / cfg.rope_freq_scale;
            if (cfg.yarn_log_mul != 0.0f) {
                float mscale = 1.0f;
                const float mscale_all_dims = cfg.yarn_log_mul;
                if (mscale_all_dims != 1.0f) mscale = mscale_all_dims;   // special case for LLM_ARCH_DEEPSEEK2
                attn_factor = get_mscale(f, mscale) / get_mscale(f, mscale_all_dims);
            } else {
                attn_factor = get_mscale(f, 1.0f);
            }
            attn_factor *= 1.0f / (1.0f + 0.1f * std::log(f));
        }
        attn_factor *= cfg.rope_attn_factor;
        cfg.yarn_attn_factor = attn_factor;
        // ggml rope_yarn: cos/sin carry attn_factor * (1 + 0.1 ln(1 / freq_scale)) when ext_factor != 0.
        cfg.mla_rope_mscale = cfg.yarn_ext_factor != 0.0f
            ? attn_factor * (1.0f + 0.1f * std::log(1.0f / cfg.rope_freq_scale)) : attn_factor;
        // deepseek2 graph: undo the RoPE adjustment, then kq_scale = mscale^2 / sqrt(n_embd_head_k_mla).
        const float attn_factor_org = attn_factor * (1.0f + 0.1f * std::log(1.0f / cfg.rope_freq_scale));
        const float mscale = attn_factor_org * (1.0f + 0.1f * cfg.yarn_log_mul * std::log(1.0f / cfg.rope_freq_scale));
        cfg.mla_attn_scale = cfg.key_length_mla > 0
            ? 1.0f * mscale * mscale / std::sqrt(static_cast<float>(cfg.key_length_mla)) : 0.0f;
        cfg.rope_neox = false;   // LLAMA_ROPE_TYPE_NORM: interleaved pairs
    }

    // mistral3: llama.cpp src/models/mistral3.cpp plus the YaRN setup of llama_context. Anything the dense graph could only run
    // with wrong positions is refused here.
    void finalize_mistral3_config(const std::string& p) {
        auto reject_not_in = [&](const std::string& key, bool allow_f, bool allow_i, bool allow_s) {
            if (!allow_f && meta_f.count(key)) throw std::runtime_error("mistral3: wrong metadata type for " + key);
            if (!allow_i && meta_i.count(key)) throw std::runtime_error("mistral3: wrong metadata type for " + key);
            if (!allow_s && meta_s.count(key)) throw std::runtime_error("mistral3: wrong metadata type for " + key);
            if (meta_ia.count(key) || meta_sa.count(key))
                throw std::runtime_error("mistral3: wrong metadata type for " + key);
        };
        auto check_int_range = [&](const char* suffix, int64_t lo, int64_t hi, bool required) {
            const std::string k = p + suffix;
            reject_not_in(k, false, true, false);
            const auto it = meta_i.find(k);
            if (it == meta_i.end()) {
                if (required) throw std::runtime_error("mistral3: missing required integer metadata " + k);
                return int64_t{0};
            }
            if (it->second < lo || it->second > hi)
                throw std::runtime_error("mistral3: integer metadata out of range for " + k);
            return it->second;
        };
        auto gf = [&](const char* suffix, float def) {
            const std::string k = p + suffix;
            reject_not_in(k, true, false, false);
            auto it = meta_f.find(k);
            return it == meta_f.end() ? def : static_cast<float>(it->second);
        };
        auto positive = [](float v) { return std::isfinite(v) && v > 0.0f; };
        cfg.rope_neox = false;   // LLAMA_ROPE_TYPE_NORM: interleaved pairs
        const int64_t key_len = check_int_range("attention.key_length", 2, 512, false);
        const int64_t rope_dim_raw = check_int_range("rope.dimension_count", 2, 512, false);
        const int64_t embd_raw = check_int_range("embedding_length", 1, 65536, true);
        const int64_t heads_raw = check_int_range("attention.head_count", 1, 1024, true);
        const int64_t kv_heads_raw = check_int_range("attention.head_count_kv", 1, 1024, true);
        if (key_len != 0) cfg.head_dim = static_cast<int>(key_len);
        else if (embd_raw % heads_raw == 0) cfg.head_dim = static_cast<int>(embd_raw / heads_raw);
        if (rope_dim_raw != 0) cfg.rope_dim = static_cast<int>(rope_dim_raw);
        (void)kv_heads_raw;
        (void)check_int_range("block_count", 1, 4096, true);
        (void)check_int_range("context_length", 1, std::numeric_limits<int>::max(), true);
        if (cfg.head_dim <= 0 || cfg.head_dim > 512 || (cfg.head_dim % 2) != 0)
            throw std::runtime_error("mistral3: attention.key_length must be an even integer in 2..512");
        if (cfg.rope_dim != cfg.head_dim)
            throw std::runtime_error("mistral3: rope.dimension_count must equal attention.key_length");
        // Reject integer/string-typed float fields so wrong metadata never silently falls back to defaults.
        cfg.rope_theta = gf("rope.freq_base", 10000.0f);
        if (!positive(cfg.rope_theta) || cfg.rope_theta <= 1.0f)
            throw std::runtime_error("mistral3: rope.freq_base must be finite and > 1");
        cfg.rope_attn_factor = gf("rope.scaling.attn_factor", 1.0f);

        const std::string scale_type_key = p + "rope.scaling.type";
        reject_not_in(scale_type_key, false, false, true);
        const bool has_scale_type = meta_s.count(scale_type_key) != 0;
        if (has_scale_type) cfg.rope_scaling_type = meta_s[scale_type_key];
        const bool yarn = cfg.rope_scaling_type == "yarn";
        if (!yarn && cfg.rope_scaling_type != "linear" && cfg.rope_scaling_type != "none")
            throw std::runtime_error("mistral3: unsupported rope.scaling.type '" + cfg.rope_scaling_type + "'");

        float factor = gf("rope.scaling.factor", 1.0f);
        if (!meta_f.count(p + "rope.scaling.factor")) {
            const float lin = gf("rope.scale_linear", 0.0f);
            if (meta_f.count(p + "rope.scale_linear")) {
                if (!positive(lin)) throw std::runtime_error("mistral3: rope.scale_linear must be finite and positive");
                factor = lin;
                if (!has_scale_type) cfg.rope_scaling_type = "linear";
            }
        }
        if (!positive(factor)) throw std::runtime_error("mistral3: rope.scaling.factor must be finite and positive");
        cfg.yarn_factor = cfg.rope_scaling_type == "none" ? 1.0f : factor;
        cfg.rope_freq_scale = 1.0f / cfg.yarn_factor;

        const bool has_ext = meta_f.count(p + "rope.scaling.yarn_ext_factor") != 0;
        const float raw_ext = gf("rope.scaling.yarn_ext_factor", -1.0f);
        if (has_ext && !std::isfinite(raw_ext))
            throw std::runtime_error("mistral3: rope.scaling.yarn_ext_factor must be finite");
        if (!yarn) cfg.yarn_ext_factor = 0.0f;
        else if (!has_ext || raw_ext < 0.0f) cfg.yarn_ext_factor = 1.0f;
        else cfg.yarn_ext_factor = raw_ext;

        cfg.yarn_beta_fast = gf("rope.scaling.yarn_beta_fast", 32.0f);
        cfg.yarn_beta_slow = gf("rope.scaling.yarn_beta_slow", 1.0f);
        cfg.yarn_log_mul = gf("rope.scaling.yarn_log_multiplier", 0.0f);
        if (!std::isfinite(cfg.yarn_log_mul))
            throw std::runtime_error("mistral3: rope.scaling.yarn_log_multiplier must be finite");
        if (!positive(cfg.rope_attn_factor))
            throw std::runtime_error("mistral3: rope.scaling.attn_factor must be finite and positive");
        cfg.yarn_orig_ctx = cfg.orig_ctx_len;
        cfg.use_yarn_rope = yarn || cfg.yarn_factor != 1.0f;
        // llama.cpp would fall back to context_length, which moves the ramp: a YaRN file has to say what it was trained on.
        reject_not_in(p + "rope.scaling.original_context_length", false, true, false);
        if (yarn && (!meta_i.count(p + "rope.scaling.original_context_length") || cfg.orig_ctx_len <= 0))
            throw std::runtime_error("mistral3: YaRN needs a positive rope.scaling.original_context_length");
        if (cfg.use_yarn_rope)   // refuses bad betas, theta or ext_factor before any weight is read
            (void)compute_yarn_rope_factors(cfg.rope_dim, cfg.rope_theta, cfg.yarn_factor, cfg.yarn_orig_ctx, cfg.yarn_beta_fast,
                                            cfg.yarn_beta_slow, cfg.yarn_ext_factor);
        const float mscale = cfg.rope_attn_factor *
                             (cfg.yarn_ext_factor != 0.0f ? compute_yarn_mscale(cfg.yarn_factor, cfg.yarn_log_mul) : 1.0f);
        if (!positive(mscale) || !positive(mscale * mscale)) throw std::runtime_error("mistral3: invalid RoPE magnitude scale");
        cfg.yarn_attn_factor = mscale;
        cfg.rope_mscale_sq = mscale * mscale;

        cfg.attn_temp_scale = gf("attention.temperature_scale", 0.0f);
        cfg.attn_temp_offset = 0.0f;
        const std::string len_key = p + "attention.temperature_length";
        reject_not_in(len_key, false, true, false);
        const auto len = meta_i.find(len_key);
        const int64_t length = len == meta_i.end() ? cfg.orig_ctx_len : len->second;
        if (!std::isfinite(cfg.attn_temp_scale)) throw std::runtime_error("mistral3: invalid attention.temperature_scale");
        if (cfg.attn_temp_scale != 0.0f && (length <= 0 || length > std::numeric_limits<int>::max()))
            throw std::runtime_error("mistral3: attention temperature needs a positive original context length");
        cfg.attn_temp_length = cfg.attn_temp_scale != 0.0f ? static_cast<int>(length) : 0;
    }

    void finalize_config() {
        if (auto it = meta_s.find("les.moe.layout");
            it != meta_s.end() && it->second == "moe.expert_major_packed_v1")
            throw std::runtime_error(kLcoUnsupportedMsg);
        cfg.arch = meta_s.count("general.architecture") ? meta_s["general.architecture"] : "llama";
        cfg.name = meta_s.count("general.name") ? meta_s["general.name"] : cfg.arch;
        const std::string p = cfg.arch + ".";

        // Native CLI and Wide readers use the original Inkling metadata namespace.
        // Keep the file's physical layer count intact for geometry validation.
        if (cfg.arch == "inkling2_loop") {
            for (const char* suffix : {"context_length", "embedding_length", "block_count", "vocab_size_unpadded"}) {
                const auto src = meta_i.find(p + suffix);
                if (src == meta_i.end()) continue;
                const int64_t value = src->second;
                const auto [dst, inserted] = meta_i.try_emplace(std::string("inkling2.") + suffix, value);
                if (!inserted && dst->second != value)
                    throw std::runtime_error(std::string("Conflicting Inkling metadata for ") + suffix);
            }
        }

        auto gi = [&](const std::string& suffix, int def) -> int {
            auto it = meta_i.find(p + suffix);
            if (it == meta_i.end()) return def;
            if (has_prism_metadata_ && (it->second < std::numeric_limits<int>::min() ||
                                       it->second > std::numeric_limits<int>::max()))
                throw std::runtime_error("Prism model integer out of range: " + p + suffix);
            return static_cast<int>(it->second);
        };
        auto gf = [&](const std::string& suffix, float def) -> float {
            auto it = meta_f.find(p + suffix);
            return it == meta_f.end() ? def : static_cast<float>(it->second);
        };

        cfg.n_layers = gi("block_count", 0);
        if (cfg.arch == "mistral3") {
            const auto bc = meta_i.find(p + "block_count");
            if (bc == meta_i.end() || bc->second < 1 || bc->second > 4096)
                throw std::runtime_error("mistral3: block_count must be an integer in 1..4096");
            cfg.n_layers = static_cast<int>(bc->second);
        }
        cfg.nextn_predict_layers = gi("nextn_predict_layers", 0);
        // Wave-16B: qwen35 / qwen35moe GGUFs with an embedded MTP block but no nextn_predict_layers key (41-layer files)
        // would otherwise look for the trunk's blk.<n-1>.attn_norm.weight.
        if (is_qwen35_family_arch(cfg.arch) && cfg.nextn_predict_layers == 0 && cfg.n_layers > 1) {
            const std::string last = "blk." + std::to_string(cfg.n_layers - 1) + ".";
            if (find(last + "nextn.eh_proj.weight") && !find(last + "attn_norm.weight")) cfg.nextn_predict_layers = 1;
        }
        if (has_prism_metadata_ && (cfg.n_layers <= 0 || static_cast<size_t>(cfg.n_layers) > tensors.size() ||
                                   cfg.nextn_predict_layers < 0 || cfg.nextn_predict_layers >= cfg.n_layers))
            throw std::runtime_error("invalid Prism model layer counts");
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
        if (cfg.expert_ff_len == 0) {
            if (auto it = meta_ia.find(p + "expert_feed_forward_length"); it != meta_ia.end() && !it->second.empty()) {
                cfg.expert_ff_len = static_cast<int>(it->second[0]);
            }
        }
        if (cfg.arch == "nemochonk") {
            // Per-block arrays with zeros for blocks that lack the part: the scalar is the first non-zero entry.
            auto first_nonzero = [&](const char* suffix, int& out) {
                const auto it = meta_ia.find(p + suffix);
                if (it == meta_ia.end()) return;
                for (int64_t v : it->second)
                    if (v > 0 && v <= std::numeric_limits<int>::max()) { out = static_cast<int>(v); return; }
            };
            first_nonzero("feed_forward_length", cfg.n_ff);
            first_nonzero("expert_feed_forward_length", cfg.expert_ff_len);
            first_nonzero("attention.head_count_kv", cfg.n_kv_heads);
        }
        cfg.expert_shared_ff_len = gi("expert_shared_feed_forward_length", cfg.expert_ff_len);
        cfg.expert_weights_scale = gf("expert_weights_scale", 1.0f);

        cfg.rms_eps = gf("attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.rope_theta = gf("rope.freq_base", 10000.0f);
        cfg.rope_attn_factor = gf("rope.scaling.attn_factor", 1.0f);

        cfg.rope_neox = (cfg.arch == "qwen2" || cfg.arch == "qwen3" || cfg.arch == "qwen3moe" ||
                         cfg.arch == "phi3" || cfg.arch == "gemma4" ||
                         is_qwen35_family_arch(cfg.arch) ||
                         cfg.arch == "qwen4exp");

        // Gemma 4 and Muse Glimmer per-layer arrays & parameters
        cfg.swa_window = gi("attention.sliding_window", 0);
        cfg.head_dim_swa = gi("attention.key_length_swa", cfg.head_dim);
        cfg.rope_dim_swa = gi("rope.dimension_count_swa", cfg.head_dim_swa);
        cfg.rope_theta_swa = gf("rope.freq_base_swa", cfg.arch == "muse-glimmer" ? cfg.rope_theta : 10000.0f);
        cfg.final_logit_softcap = gf("final_logit_softcapping", 0.0f);
        if (cfg.arch == "muse-glimmer") cfg.logit_scale = gf("logit_scale", 1.0f);
        cfg.shared_kv_layers = gi("attention.shared_kv_layers", 0);
        cfg.n_embd_per_layer = gi("embedding_length_per_layer_input", 0);

        cfg.layer_kv_heads.assign(cfg.n_layers, cfg.n_kv_heads);
        if (auto it = meta_ia.find(p + "attention.head_count_kv"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_kv_heads[l] = static_cast<int>(it->second[l]);
            // nemochonk block 0 is recurrent (0 KV heads); its n_kv_heads was resolved above.
            if (!cfg.layer_kv_heads.empty() && cfg.arch != "nemochonk") cfg.n_kv_heads = cfg.layer_kv_heads[0];
        }
        cfg.layer_is_swa.assign(cfg.n_layers, false);
        if (auto it = meta_ia.find(p + "attention.sliding_window_pattern"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                cfg.layer_is_swa[l] = (it->second[l] != 0);
        }

        // Qwen 3.5 / 3.6 / 3.8 / 4 hybrid Gated DeltaNet parameters
        if (auto it = meta_i.find(p + "full_attention_interval"); it != meta_i.end())
            cfg.set_full_attn_interval(it->second);
        cfg.ssm_conv_kernel = gi("ssm.conv_kernel", 4);
        cfg.ssm_state_size = gi("ssm.state_size", 128);
        cfg.ssm_group_count = gi("ssm.group_count", 16);
        cfg.ssm_time_step_rank = gi("ssm.time_step_rank", 32);
        cfg.ssm_inner_size = gi("ssm.inner_size", 0);
        cfg.layer_is_recurrent.assign(cfg.n_layers, false);
        if (is_qwen35_family_arch(cfg.arch) || cfg.arch == "qwen4exp") {
            const int n_trunk = cfg.n_trunk_layers();
            if (auto it = meta_ia.find(p + "attention.recurrent_layers"); it != meta_ia.end()) {
                for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l)
                    cfg.layer_is_recurrent[l] = (it->second[l] != 0);
            } else {
                for (int l = 0; l < cfg.n_layers; ++l)
                    cfg.layer_is_recurrent[l] = (l < n_trunk) && ((l + 1) % cfg.full_attn_interval != 0);
            }
        }

        // Qwen 4 (qwen4exp) Hyper-Connections, QSA Indexer, & PLE n-gram hash parameters
        cfg.hc_mult = gi("hyper_connection.count", 0);
        cfg.hc_low_rank = gi("hyper_connection.low_rank", 0);
        cfg.indexer_n_head = gi("attention.indexer.head_count", 0);
        cfg.indexer_head_dim = gi("attention.indexer.key_length", 0);
        cfg.indexer_top_k = gi("attention.indexer.top_k", 0);

        cfg.compress_ratios.assign(cfg.n_layers, 0);
        if (auto it = meta_ia.find(p + "attention.compress_ratios"); it != meta_ia.end()) {
            for (int l = 0; l < cfg.n_layers && l < static_cast<int>(it->second.size()); ++l) {
                cfg.compress_ratios[l] = static_cast<int>(it->second[l]);
                if (cfg.compress_ratios[l] > 0 && cfg.indexer_kpool == 0)
                    cfg.indexer_kpool = cfg.compress_ratios[l];
            }
        } else if (int r_scalar = gi("attention.compress_ratios", 0); r_scalar > 0) {
            cfg.compress_ratios.assign(cfg.n_layers, r_scalar);
            cfg.indexer_kpool = r_scalar;
        }
        if (auto it = meta_ia.find(p + "rope.dimension_sections"); it != meta_ia.end()) {
            cfg.rope_sections.reserve(it->second.size());
            for (int64_t v : it->second) cfg.rope_sections.push_back(static_cast<int>(v));
        }

        cfg.layer_is_ple.assign(cfg.n_layers, false);
        if (auto it = meta_ia.find(p + "ple.layers"); it != meta_ia.end() && !it->second.empty()) {
            for (int64_t il : it->second) {
                if (il >= 0 && il < cfg.n_layers) cfg.layer_is_ple[static_cast<size_t>(il)] = true;
            }
            cfg.ple_ngram_size = gi("ple.ngram_size", 0);
            cfg.ple_heads_per_ngram = gi("ple.heads_per_ngram", 0);
            cfg.ple_n_heads = (cfg.ple_ngram_size > 1) ? (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram : 0;
            cfg.ple_conv_kernel = gi("ple.conv_kernel", 0);
            cfg.ple_eos_token_id = gi("ple.eos_token_id", -1);
            cfg.ple_image_token_id = gi("ple.image_token_id", 0);

            if (auto mit = meta_ia.find(p + "ple.layer_multipliers"); mit != meta_ia.end()) {
                cfg.ple_layer_multipliers.reserve(mit->second.size());
                for (int64_t v : mit->second) cfg.ple_layer_multipliers.push_back(static_cast<uint64_t>(v));
            }
            if (auto oit = meta_ia.find(p + "ple.head_offsets"); oit != meta_ia.end()) {
                cfg.ple_head_offsets.reserve(oit->second.size());
                for (int64_t v : oit->second) {
                    if (v < 0 || static_cast<uint64_t>(v) > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("PLE head_offsets value out of uint32 range");
                    }
                    cfg.ple_head_offsets.push_back(static_cast<uint32_t>(v));
                }
            }
            if (auto vit = meta_ia.find(p + "ple.head_vocab_sizes"); vit != meta_ia.end()) {
                cfg.ple_head_vocab_sizes.reserve(vit->second.size());
                for (int64_t v : vit->second) {
                    if (v <= 0 || static_cast<uint64_t>(v) > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error("PLE head_vocab_sizes value out of valid positive uint32 range");
                    }
                    cfg.ple_head_vocab_sizes.push_back(static_cast<uint32_t>(v));
                }
            }
        }

        if (const TensorInfo* emb = find("token_embd.weight")) {
            cfg.vocab_size = static_cast<int>(emb->ne[1]);
        }

        if (cfg.is_mla_moe_arch()) finalize_mla_moe_config(p);
        if (cfg.arch == "mistral3") finalize_mistral3_config(p);

        if (meta_i.count("tokenizer.ggml.bos_token_id")) cfg.bos_id = static_cast<int>(meta_i["tokenizer.ggml.bos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eos_token_id")) cfg.eos_id = static_cast<int>(meta_i["tokenizer.ggml.eos_token_id"]);
        if (meta_i.count("tokenizer.ggml.eot_token_id")) cfg.eot_id = static_cast<int>(meta_i["tokenizer.ggml.eot_token_id"]);
        cfg.control_token_ids = control_token_ids_;
    }
};

// Lossless F32 -> BF16 certification: returns true iff every FP32 element has zero lower 16 bits
// ((u32 & 0xFFFF) == 0), guaranteeing 0-ULP bit-identical IEEE-754 round-trip via hi16 packing.
inline bool certify_f32_exact_bf16(const uint8_t* src, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i * 4u, 4u);
        if ((bits & 0xFFFFu) != 0u) return false;
    }
    return true;
}

inline void pack_f32_to_bf16_exact(const uint8_t* src, uint16_t* dst, size_t n_elems) noexcept {
    for (size_t i = 0; i < n_elems; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, src + i * 4u, 4u);
        dst[i] = static_cast<uint16_t>(bits >> 16);
    }
}

// Build strictly ascending deduplicated MTP draft shortlist of exact size min(target_size, vocab_size).
// Includes all valid special/control token IDs in [0, vocab_size) plus lowest-ID (highest-frequency BPE) tokens.
inline std::vector<int32_t> build_mtp_shortlist_ids(
    int vocab_size, int target_size, const std::vector<int32_t>& special_ids
) {
    if (vocab_size <= 0 || target_size <= 0) return {};
    const int S = std::min(target_size, vocab_size);
    std::vector<int32_t> specials;
    specials.reserve(special_ids.size());
    for (int32_t id : special_ids) {
        if (id >= 0 && id < vocab_size) specials.push_back(id);
    }
    std::sort(specials.begin(), specials.end());
    specials.erase(std::unique(specials.begin(), specials.end()), specials.end());
    if (static_cast<int>(specials.size()) > S) {
        specials.resize(static_cast<size_t>(S));
    }

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(S));
    const int need_low = S - static_cast<int>(specials.size());
    int low_added = 0;
    size_t sp_idx = 0;
    for (int32_t id = 0; id < vocab_size && low_added < need_low; ++id) {
        while (sp_idx < specials.size() && specials[sp_idx] < id) ++sp_idx;
        if (sp_idx < specials.size() && specials[sp_idx] == id) continue;
        out.push_back(id);
        ++low_added;
    }
    for (int32_t id : specials) out.push_back(id);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace b70
