#pragma once
// Host-only Qwen4 override checks shared by the CLI dispatch probe and UniversalEngine.
#include "safetensors.hpp"

namespace b70 {

// Keep in lockstep with the original qwen4_tu.cpp validator (checked by test_qwen4_mtp_preflight_209_cpu.py).
inline void validate_qwen4_mtp_layer_host(const Qwen4MtpWeights& weights, const ModelConfig& cfg) {
    const std::string prefix = "blk.40.";
    auto expect = [&](const std::string& name, uint64_t k, uint64_t n = 1, uint64_t e = 1) {
        const auto& t = weights.require(prefix + name + ".weight");
        if (t.ne[0] != k || t.ne[1] != n || t.ne[2] != e || t.ne[3] != 1)
            throw std::invalid_argument("--mtp-weights has incompatible dimensions for " + t.name);
        if (n == 1 && e == 1 && t.type != GGML_BF16 && t.type != GGML_F16 && t.type != GGML_F32)
            throw std::invalid_argument("--mtp-weights requires a floating-point vector for " + t.name);
        return t.type;
    };
    auto fused = [&](const std::string& combined, const std::string& first, const std::string& second) {
        if (!weights.find(prefix + combined + ".weight")) return false;
        if (weights.find(prefix + first + ".weight") || weights.find(prefix + second + ".weight"))
            throw std::invalid_argument("--mtp-weights contains both fused and split tensors for " + combined);
        return true;
    };
    const uint64_t emb = cfg.n_embd, hc = cfg.hc_mult, lr = cfg.hc_low_rank;
    const uint64_t hdim = cfg.head_dim, qdim = hdim * cfg.n_heads, kvdim = hdim * cfg.n_kv_heads;
    const uint64_t ff = cfg.expert_ff_len, ex = cfg.expert_count;
    const uint64_t sff = cfg.expert_shared_ff_len ? cfg.expert_shared_ff_len : ff;
    const uint64_t idim = cfg.indexer_head_dim > 0 ? cfg.indexer_head_dim : 128;
    const uint64_t iqdim = idim * (cfg.indexer_n_head > 0 ? cfg.indexer_n_head : 4);

    if (fused("nextn.eh_proj", "nextn.fc_embedding", "nextn.fc_hidden")) {
        expect("nextn.eh_proj", 2 * emb, emb);
    } else {
        expect("nextn.fc_embedding", emb, emb);
        expect("nextn.fc_hidden", emb, emb);
    }
    expect("nextn.enorm", emb);
    expect("nextn.hnorm", hc * emb);
    expect("nextn.hc_head_norm", hc * emb);
    expect("nextn.hc_head_down", hc * emb, lr);
    expect("nextn.hc_head_up", lr, hc * emb);
    for (const std::string mixer : {"hc_attn", "hc_ffn"}) {
        expect(mixer + "_norm", hc * emb);
        expect(mixer + "_up", lr, hc * emb);
        if (fused(mixer + "_down_inject", mixer + "_down", mixer + "_inject")) {
            expect(mixer + "_down_inject", hc * emb, lr + hc);
        } else {
            expect(mixer + "_down", hc * emb, lr);
            expect(mixer + "_inject", hc * emb, hc);
        }
    }
    expect("attn_q", emb, 2 * qdim);
    expect("attn_k", emb, kvdim);
    expect("attn_v", emb, kvdim);
    expect("attn_output", qdim, emb);
    expect("attn_q_norm", hdim);
    expect("attn_k_norm", hdim);
    if (fused("indexer.qk_proj", "indexer.q_proj", "indexer.k_proj")) {
        expect("indexer.qk_proj", emb, iqdim + idim);
    } else {
        expect("indexer.q_proj", emb, iqdim);
        expect("indexer.k_proj", emb, idim);
    }
    expect("indexer.q_norm", idim);
    expect("indexer.k_norm", idim);
    expect("ffn_gate_inp", emb, ex);
    if (fused("ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps")) {
        expect("ffn_gate_up_exps", emb, 2 * ff, ex);
    } else {
        const auto gate_type = expect("ffn_gate_exps", emb, ff, ex);
        if (expect("ffn_up_exps", emb, ff, ex) != gate_type)
            throw std::invalid_argument("--mtp-weights routed gate and up expert types must match");
    }
    expect("ffn_down_exps", ff, emb, ex);
    expect("ffn_gate_inp_shexp", emb);
    if (fused("ffn_gate_up_shexp", "ffn_gate_shexp", "ffn_up_shexp")) {
        expect("ffn_gate_up_shexp", emb, 2 * sff);
    } else {
        expect("ffn_gate_shexp", emb, sff);
        expect("ffn_up_shexp", emb, sff);
    }
    expect("ffn_down_shexp", sff, emb);
}

// The native HF reader implements Qwen4. Check the checkpoint's own identity before
// accepting a Qwen4-only override, including on host-only dispatch probes.
inline std::string safetensors_target_arch(const JsonVal& config) {
    bool recognized = false;
    for (const JsonVal* section : {&config, config.find("text_config")}) {
        if (!section) continue;
        const auto* model_type = section->find("model_type");
        if (!model_type) continue;
        const auto& type = model_type->as_str();
        if (type != "qwen4exp" && type != "qwen4_exp" && type != "qwen4_moe" && type != "qwen4_moe_text")
            return type.empty() ? "unknown" : type;
        recognized = true;
    }
    return recognized ? "qwen4exp" : "unknown";
}

inline std::string safetensors_target_arch(const std::string& path) {
    return safetensors_target_arch(parse_json_file((std::filesystem::path(path) / "config.json").string()));
}

// Check before load_mtp_override normalizes the layer counts. qwen4_config_with_mtp
// also accepts 41/0, which would replace an actual trunk layer with the drafter.
inline void check_qwen4_mtp_trunk(const ModelConfig& cfg) {
    if (cfg.nextn_predict_layers < 0 || cfg.nextn_predict_layers > 1 ||
        cfg.n_layers != 40 + cfg.nextn_predict_layers)
        throw std::invalid_argument("--mtp-weights requires a qwen4exp model with 40 trunk layers");
}

inline void check_qwen4_mtp_arch(const std::string& arch) {
    if (arch != "qwen4exp")
        throw std::invalid_argument("--mtp-weights requires qwen4exp (got " +
                                    (arch.empty() ? "unknown" : arch) + ")");
}

namespace qwen4_mtp_detail {

inline int config_int(int64_t value, const std::string& key) {
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
        throw std::runtime_error("target integer out of range: " + key);
    return static_cast<int>(value);
}

// Only the text config determines the expected head geometry. The external head
// replaces any embedded MTP, so there is no need to inspect the base shard index.
inline ModelConfig hf_config(const std::string& path) {
    const auto root = parse_json_file((std::filesystem::path(path) / "config.json").string());
    ModelConfig cfg;
    cfg.arch = safetensors_target_arch(root);
    check_qwen4_mtp_arch(cfg.arch);
    const auto& tc = root.find("text_config") ? *root.find("text_config") : root;
    auto get = [&](const char* key, int fallback = 0) {
        const auto* val = tc.find(key);
        return val ? config_int(val->as_int(fallback), key) : fallback;
    };
    const int trunk = get("num_hidden_layers");
    cfg.n_layers = trunk;
    check_qwen4_mtp_trunk(cfg);
    cfg.nextn_predict_layers = get("mtp_num_hidden_layers") > 0 ? 1 : 0;
    cfg.n_layers += cfg.nextn_predict_layers;
    cfg.n_embd = get("hidden_size");
    cfg.n_heads = get("num_attention_heads");
    cfg.n_kv_heads = get("num_key_value_heads");
    cfg.head_dim = get("head_dim");
    cfg.vocab_size = get("vocab_size");
    cfg.max_ctx_train = get("max_position_embeddings", 1048576);
    cfg.expert_count = get("num_experts");
    cfg.expert_used_count = get("num_experts_per_tok");
    cfg.n_ff = cfg.expert_ff_len = get("moe_intermediate_size");
    cfg.expert_shared_ff_len = get("shared_expert_intermediate_size");
    cfg.hc_mult = get("hc_count", 4);
    cfg.hc_low_rank = get("hc_lowrank", 256);
    cfg.indexer_n_head = get("indexer_n_heads", 4);
    cfg.indexer_head_dim = get("indexer_head_dim", 128);
    cfg.indexer_kpool = get("indexer_compress_ratio", 4);
    cfg.indexer_top_k = get("indexer_budget", 2048);
    if (const auto* interval = tc.find("full_attention_interval"); interval && !interval->is_null())
        cfg.set_full_attn_interval(interval->as_int());
    const auto* types = tc.find("layer_types");
    cfg.layer_is_recurrent.assign(cfg.n_layers, false);
    cfg.compress_ratios.assign(cfg.n_layers, cfg.indexer_kpool);
    for (int l = 0; l < trunk; ++l) {
        cfg.layer_is_recurrent[l] = types && types->is_arr() && size_t(l) < types->arr.size()
            ? types->arr[l].as_str() == "linear_attention" : (l + 1) % cfg.full_attn_interval != 0;
        if (cfg.layer_is_recurrent[l]) cfg.compress_ratios[l] = 0;
    }
    return cfg;
}

// GGUFFile maps the entire file and discovers sibling shards. Stop at the end
// of the primary KV table instead, even if it advertises a large tensor table.
class GgufMetadata {
    std::ifstream file;
    uint64_t remaining;
    std::string arch;
    std::map<std::string, int64_t> ints;
    std::map<std::string, std::vector<int64_t>> arrays;

    template<class T> T read() {
        T value{};
        if (sizeof(T) > remaining || !file.read(reinterpret_cast<char*>(&value), sizeof(T)))
            throw std::runtime_error("truncated GGUF metadata");
        remaining -= sizeof(T);
        return value;
    }
    void skip(uint64_t bytes) {
        if (bytes > remaining) throw std::runtime_error("truncated GGUF metadata");
        if (bytes < 8192) file.ignore(static_cast<std::streamsize>(bytes));
        else file.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
        if (!file.good()) throw std::runtime_error("cannot skip GGUF metadata");
        remaining -= bytes;
    }
    // Some GGUFs put block_count after half a million tokenizer strings. Walk
    // length prefixes in batches, never reading beyond the array. Each remaining
    // string occupies at least eight bytes, even when its payload is empty.
    void skip_strings(uint64_t count) {
        char buf[32768];
        size_t carry = 0;
        while (count) {
            const size_t end = std::min<uint64_t>(sizeof(buf), count * sizeof(uint64_t));
            if (end - carry > remaining || !file.read(buf + carry, end - carry))
                throw std::runtime_error("truncated GGUF string array");
            remaining -= end - carry;
            size_t pos = 0;
            while (end - pos >= sizeof(uint64_t)) {
                uint64_t len;
                std::memcpy(&len, buf + pos, sizeof(len));
                pos += sizeof(len);
                --count;
                if (len > end - pos) {
                    skip(len - (end - pos));
                    pos = end;
                    break;
                }
                pos += static_cast<size_t>(len);
            }
            carry = end - pos; // partial length prefix
            if (carry) std::memmove(buf, buf + pos, carry);
        }
    }
    std::string string() {
        const auto len = read<uint64_t>();
        if (len > remaining || len > (1u << 24)) throw std::runtime_error("invalid GGUF metadata string");
        std::string s(static_cast<size_t>(len), '\0');
        if (!file.read(s.data(), static_cast<std::streamsize>(len)))
            throw std::runtime_error("truncated GGUF metadata string");
        remaining -= len;
        return s;
    }
    int64_t integer(uint32_t type) {
        switch (type) {
            case 0: case 7: return read<uint8_t>();
            case 1: return read<int8_t>();
            case 2: return read<uint16_t>();
            case 3: return read<int16_t>();
            case 4: return read<uint32_t>();
            case 5: return read<int32_t>();
            case 10: return static_cast<int64_t>(read<uint64_t>());
            case 11: return read<int64_t>();
            default: throw std::runtime_error("invalid GGUF integer type");
        }
    }
    void entry(ModelConfig& cfg) {
        auto key = string();
        const auto type = read<uint32_t>();
        if (key == "general.architecture" && type == 8) {
            arch = string();
            return;
        }
        constexpr std::string_view prefix = "qwen4exp.";
        const bool model = key.starts_with(prefix);
        if (model) key.erase(0, prefix.size());
        const bool array = type == 9;
        const auto element = array ? read<uint32_t>() : type;
        const auto count = array ? read<uint64_t>() : 1;
        // GGUF v2/v3 scalar widths. Strings have at least an eight-byte length.
        static constexpr uint8_t widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 8, 0, 8, 8, 8};
        if (element >= std::size(widths) || !widths[element] || count > remaining / widths[element])
            throw std::runtime_error("invalid GGUF metadata type or count for " + key);
        if (element == 8) {
            skip_strings(count);
        } else if (model && !array && (element == 6 || element == 12)) {
            const float value = element == 6 ? read<float>() : static_cast<float>(read<double>());
            if (key == "attention.layer_norm_rms_epsilon") cfg.rms_eps = value;
            if (key == "rope.freq_base") cfg.rope_theta = value;
            if (key == "expert_weights_scale") cfg.expert_weights_scale = value;
        } else if (!model || element == 6 || element == 12) {
            skip(count * widths[element]);
        } else if (!array) {
            ints[key] = integer(element);
        } else if (count <= 512 && (key == "attention.head_count_kv" || key == "expert_feed_forward_length" ||
                                    key == "attention.recurrent_layers" || key == "attention.compress_ratios")) {
            auto& values = arrays[key];
            values.resize(static_cast<size_t>(count));
            for (auto& value : values) value = integer(element);
        } else {
            skip(count * widths[element]);
        }
    }

public:
    explicit GgufMetadata(const std::string& path) : file(path, std::ios::binary | std::ios::ate) {
        const auto end = file.tellg();
        if (end < 24) throw std::runtime_error("cannot read GGUF target header: " + path);
        remaining = static_cast<uint64_t>(end);
        file.seekg(0);
    }

    ModelConfig config() {
        if (read<uint32_t>() != 0x46554747) throw std::runtime_error("invalid GGUF target magic");
        const auto version = read<uint32_t>();
        if (version != 2 && version != 3) throw std::runtime_error("unsupported GGUF target version");
        (void)read<uint64_t>(); // tensor count
        const auto count = read<uint64_t>();
        ModelConfig cfg;
        for (uint64_t i = 0; i < count; ++i) entry(cfg);
        check_qwen4_mtp_arch(arch);
        cfg.arch = arch;
        auto get = [&](const char* key, int fallback = 0) {
            const auto it = ints.find(key);
            return it == ints.end() ? fallback : config_int(it->second, key);
        };
        cfg.n_layers = get("block_count");
        cfg.nextn_predict_layers = get("nextn_predict_layers");
        check_qwen4_mtp_trunk(cfg);
        cfg.n_embd = get("embedding_length");
        cfg.n_heads = get("attention.head_count");
        cfg.n_kv_heads = get("attention.head_count_kv", cfg.n_heads);
        cfg.head_dim = get("attention.key_length", cfg.n_heads > 0 ? cfg.n_embd / cfg.n_heads : 0);
        cfg.expert_count = get("expert_count");
        cfg.expert_used_count = get("expert_used_count");
        cfg.n_ff = get("feed_forward_length");
        cfg.expert_ff_len = get("expert_feed_forward_length", cfg.n_ff);
        const auto& ff = arrays["expert_feed_forward_length"];
        if (!cfg.expert_ff_len && !ff.empty()) cfg.expert_ff_len = config_int(ff.front(), "expert_feed_forward_length");
        cfg.expert_shared_ff_len = get("expert_shared_feed_forward_length", cfg.expert_ff_len);
        cfg.hc_mult = get("hyper_connection.count");
        cfg.hc_low_rank = get("hyper_connection.low_rank");
        cfg.indexer_n_head = get("attention.indexer.head_count");
        cfg.indexer_head_dim = get("attention.indexer.key_length");
        cfg.indexer_top_k = get("attention.indexer.top_k");
        cfg.set_full_attn_interval(get("full_attention_interval", 4));
        const auto& kv = arrays["attention.head_count_kv"];
        const auto& recurrent = arrays["attention.recurrent_layers"];
        const auto& ratios = arrays["attention.compress_ratios"];
        const int ratio = ratios.empty() ? std::max(0, get("attention.compress_ratios")) : 0;
        for (size_t l = 0; l < size_t(cfg.n_layers); ++l) {
            cfg.layer_kv_heads.push_back(l < kv.size() ? config_int(kv[l], "attention.head_count_kv") : cfg.n_kv_heads);
            cfg.layer_is_recurrent.push_back(l < recurrent.size() ? recurrent[l] != 0 :
                recurrent.empty() && l < 40 && (l + 1) % cfg.full_attn_interval != 0);
            const int r = l < ratios.size() ? config_int(ratios[l], "attention.compress_ratios") : ratio;
            cfg.compress_ratios.push_back(r);
            if (r > 0 && !cfg.indexer_kpool) cfg.indexer_kpool = r;
        }
        cfg.n_kv_heads = cfg.layer_kv_heads.front();
        return cfg;
    }
};

} // namespace qwen4_mtp_detail

// Return the verified architecture so dispatch does not have to reopen the target.
inline std::string preflight_qwen4_mtp_override(const std::string& target_path, const std::string& mtp_path) {
    const auto base = is_safetensors_dir(target_path)
        ? qwen4_mtp_detail::hf_config(target_path)
        : qwen4_mtp_detail::GgufMetadata(target_path).config();
    const auto next_cfg = qwen4_config_with_mtp(base);
    const auto weights = SafetensorsSet::read_mtp_override(mtp_path);
    validate_qwen4_mtp_layer_host(weights, next_cfg);
    return base.arch;
}

} // namespace b70
