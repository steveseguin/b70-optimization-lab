#pragma once
// models/minicpmo_tts.hpp — MiniCPM-o 5.5 O5 semantic Talker.
//
// CPU-only builds expose the exact repetition/sampling helpers and a scalar
// condition reference. The device path single-loads the Talker GGUF, deliberately
// skips token_embd/projector_spk/projector_semantic_norm, uses F16 weights with
// FP32 arithmetic, and keeps a per-layer FP16 K/V cache. No process environment
// is read. Llama LLAMA_ROPE_TYPE_NORM rotates adjacent pairs (2i, 2i+1).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::minicpmo_tts {

static constexpr int kHidden = 768;
static constexpr int kLlmHidden = 2048;
static constexpr int kFFN = 3072;
static constexpr int kLayers = 20;
static constexpr int kHeads = 12;
static constexpr int kKvHeads = 12;
static constexpr int kHeadDim = 64;
static constexpr int kCodeVocab = 6562;
static constexpr int kEosCode = 6561;
static constexpr int32_t kTtsBosId = 248100;
static constexpr int32_t kTtsEosId = 248101;
static constexpr int kTextVocab = 248144;
static constexpr float kRopeTheta = 10000.0f;
static constexpr float kRmsEps = 1e-6f;
static constexpr float kProjL2Eps = 1e-8f;

struct TtsConfig { int max_ctx = 4096; };

struct TtsGenParams {
    int max_new = 26;
    int min_new = 26;
    float temperature = 0.0f;  // <= 0 selects deterministic greedy argmax.
    float repetition_penalty = 1.05f;
    int repetition_window = 16;
    uint32_t seed = 42;
};

namespace detail {

inline float fp16_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exponent = (h >> 10) & 0x1fu;
    uint32_t mantissa = h & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --e;
            }
            mantissa &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

}  // namespace detail

// Exact omni.cpp apply_repetition_penalty_tts arithmetic. Invalid history IDs
// are ignored; only the last window entries contribute to the frequency count.
inline void apply_repetition_penalty_tts(float* logits, int vocab,
                                         const std::vector<int32_t>& recent_codes,
                                         int window, float penalty) {
    if (!logits || vocab <= 0 || recent_codes.empty() || window <= 0) return;
    if (!std::isfinite(penalty) || penalty <= 0.0f)
        throw std::invalid_argument("MiniCPM-o TTS: repetition penalty must be finite and positive");
    if (penalty == 1.0f) return;
    const size_t count = std::min(recent_codes.size(), static_cast<size_t>(window));
    const size_t start = recent_codes.size() - count;
    std::vector<int> freq(static_cast<size_t>(vocab), 0);
    for (size_t i = start; i < recent_codes.size(); ++i) {
        const int32_t token = recent_codes[i];
        if (token >= 0 && token < vocab) freq[static_cast<size_t>(token)]++;
    }
    for (int i = 0; i < vocab; ++i) {
        if (freq[static_cast<size_t>(i)] > 0) {
            const float alpha = std::pow(penalty, static_cast<float>(freq[static_cast<size_t>(i)]));
            if (!std::isfinite(alpha) || alpha <= 0.0f)
                throw std::range_error("MiniCPM-o TTS: repetition penalty factor overflow");
            if (logits[i] < 0.0f) logits[i] *= alpha;
            else logits[i] /= alpha;
        }
    }
}

// Mutates logits by applying history penalty, the min-new EOS mask, and (for
// stochastic sampling) temperature. Greedy ties retain the lowest token ID.
inline int32_t sample_tts_token(float* logits, int vocab, int step_t,
                                const TtsGenParams& params,
                                const std::vector<int32_t>& unit_codes,
                                std::mt19937& rng) {
    if (!logits || vocab <= 0) throw std::invalid_argument("MiniCPM-o TTS: empty logits");
    if (!std::isfinite(params.temperature))
        throw std::invalid_argument("MiniCPM-o TTS: temperature must be finite");
    if (step_t > 0) {
        apply_repetition_penalty_tts(logits, vocab, unit_codes,
                                     params.repetition_window, params.repetition_penalty);
    }
    if (kEosCode < vocab && step_t < params.min_new)
        logits[kEosCode] = -std::numeric_limits<float>::infinity();

    if (params.temperature <= 0.0f) {
        int best = -1;
        for (int i = 0; i < vocab; ++i) {
            if (!std::isfinite(logits[i])) continue;
            if (best < 0 || logits[i] > logits[best]) best = i;
        }
        if (best < 0) throw std::runtime_error("MiniCPM-o TTS: no finite candidate logit");
        return static_cast<int32_t>(best);
    }

    float maximum = -std::numeric_limits<float>::infinity();
    bool has_finite = false;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i]) && logits[i] != -std::numeric_limits<float>::infinity())
            throw std::runtime_error("MiniCPM-o TTS: non-finite candidate logit");
        if (std::isfinite(logits[i])) {
            has_finite = true;
            logits[i] /= params.temperature;
            if (!std::isfinite(logits[i]))
                throw std::runtime_error("MiniCPM-o TTS: temperature-scaled logit overflow");
            if (logits[i] > maximum) maximum = logits[i];
        }
    }
    if (!has_finite) throw std::runtime_error("MiniCPM-o TTS: no finite candidate logit");
    std::vector<float> probabilities(static_cast<size_t>(vocab), 0.0f);
    double total = 0.0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) continue;
        const float p = std::exp(logits[i] - maximum);
        probabilities[static_cast<size_t>(i)] = p;
        total += static_cast<double>(p);
    }
    if (!std::isfinite(total) || total <= 0.0)
        throw std::runtime_error("MiniCPM-o TTS: invalid sampling probability sum");
    const float inv_total = static_cast<float>(1.0 / total);
    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    const float draw = distribution(rng);
    float cumulative = 0.0f;
    int last_nonzero = -1;
    for (int i = 0; i < vocab; ++i) {
        const float p = probabilities[static_cast<size_t>(i)] * inv_total;
        if (p > 0.0f) last_nonzero = i;
        cumulative += p;
        if (p > 0.0f && draw < cumulative) return static_cast<int32_t>(i);
    }
    if (last_nonzero < 0) throw std::runtime_error("MiniCPM-o TTS: empty sampling distribution");
    return static_cast<int32_t>(last_nonzero);
}

// Scalar reference for condition construction from raw GGUF F16/F32 arrays.
// Matrices use GGUF file layout [out][in], row-major. end_of_turn=false omits
// only <|tts_eos|>; <|tts_bos|> is always the final condition row.
inline void build_condition_cpu_ref(
        const int32_t* text_ids, const float* thinker_hidden_f32, int n_text,
        bool end_of_turn, const uint16_t* emb_text_f16, size_t emb_text_vocab,
        const uint16_t* linear1_weight_f16, const float* linear1_bias_f32,
        const uint16_t* linear2_weight_f16, const float* linear2_bias_f32,
        std::vector<float>& out_cond_f32) {
    if (n_text < 0) throw std::invalid_argument("MiniCPM-o TTS: negative condition length");
    if (n_text > 0 && (!text_ids || !thinker_hidden_f32))
        throw std::invalid_argument("MiniCPM-o TTS: null condition input");
    if (!emb_text_f16 || !linear1_weight_f16 || !linear1_bias_f32 ||
        !linear2_weight_f16 || !linear2_bias_f32)
        throw std::invalid_argument("MiniCPM-o TTS: null condition weights");
    const int64_t rows64 = static_cast<int64_t>(n_text) + (end_of_turn ? 2 : 1);
    const uint64_t elements = static_cast<uint64_t>(rows64) * kHidden;
    if (elements > out_cond_f32.max_size()) throw std::length_error("MiniCPM-o TTS: condition too large");
    std::vector<float> result(static_cast<size_t>(elements));

    std::vector<float> temporary(kHidden);
    for (int token = 0; token < n_text; ++token) {
        const int32_t id = text_ids[token];
        if (id < 0 || static_cast<uint64_t>(id) >= emb_text_vocab)
            throw std::out_of_range("MiniCPM-o TTS: text token outside emb_text");
        const float* hidden = thinker_hidden_f32 + static_cast<size_t>(token) * kLlmHidden;
        float* projected = result.data() + static_cast<size_t>(token) * kHidden;
        for (int j = 0; j < kHidden; ++j) {
            float sum = linear1_bias_f32[j];
            const uint16_t* weight = linear1_weight_f16 + static_cast<size_t>(j) * kLlmHidden;
            for (int i = 0; i < kLlmHidden; ++i) {
                sum += hidden[i] * detail::fp16_to_float(weight[i]);
            }
            temporary[static_cast<size_t>(j)] = sum > 0.0f ? sum : 0.0f;
        }
        for (int j = 0; j < kHidden; ++j) {
            float sum = linear2_bias_f32[j];
            const uint16_t* weight = linear2_weight_f16 + static_cast<size_t>(j) * kHidden;
            for (int i = 0; i < kHidden; ++i) {
                sum += temporary[static_cast<size_t>(i)] * detail::fp16_to_float(weight[i]);
            }
            projected[j] = sum;
        }
        float norm_sq = 0.0f;
        for (int j = 0; j < kHidden; ++j) norm_sq += projected[j] * projected[j];
        const float norm = std::sqrt(norm_sq + kProjL2Eps);
        const uint16_t* embedding = emb_text_f16 + static_cast<size_t>(id) * kHidden;
        if (norm > 0.0f) {
            const float inverse = 1.0f / norm;
            for (int j = 0; j < kHidden; ++j)
                projected[j] = projected[j] * inverse + detail::fp16_to_float(embedding[j]);
        } else {
            const float uniform = 1.0f / std::sqrt(static_cast<float>(kHidden));
            for (int j = 0; j < kHidden; ++j)
                projected[j] = uniform + detail::fp16_to_float(embedding[j]);
        }
    }

    size_t row = static_cast<size_t>(n_text);
    auto append_special = [&](int32_t id) {
        if (id < 0 || static_cast<uint64_t>(id) >= emb_text_vocab)
            throw std::out_of_range("MiniCPM-o TTS: special token outside emb_text");
        const uint16_t* source = emb_text_f16 + static_cast<size_t>(id) * kHidden;
        float* destination = result.data() + row * kHidden;
        for (int j = 0; j < kHidden; ++j) destination[j] = detail::fp16_to_float(source[j]);
        ++row;
    };
    if (end_of_turn) append_special(kTtsEosId);
    append_special(kTtsBosId);
    out_cond_f32.swap(result);
}

}  // namespace b70::minicpmo_tts

#ifndef B70_MINICPMO_CPU_ONLY

#include <sycl/sycl.hpp>
#include "loaders/gguf.hpp"

namespace b70::minicpmo_tts {
namespace detail {

struct GemmF16Kernel {
    const sycl::half* weight;
    const float* x;
    float* y;
    const float* bias;
    const float* residual;
    int k, n;
    void operator()(sycl::id<2> index) const {
        const int row = static_cast<int>(index[0]);
        const int column = static_cast<int>(index[1]);
        const sycl::half* w = weight + static_cast<size_t>(column) * k;
        const float* input = x + static_cast<size_t>(row) * k;
        float sum = bias ? bias[column] : 0.0f;
        for (int i = 0; i < k; ++i) sum += input[i] * static_cast<float>(w[i]);
        if (residual) sum += residual[static_cast<size_t>(row) * n + column];
        y[static_cast<size_t>(row) * n + column] = sum;
    }
};

struct RmsNormKernel {
    const float* x;
    const float* weight;
    float* y;
    int columns;
    float epsilon;
    void operator()(sycl::id<1> index) const {
        const size_t row = index[0];
        const float* input = x + row * columns;
        float sum = 0.0f;
        for (int i = 0; i < columns; ++i) sum += input[i] * input[i];
        const float mean = sum / columns;
        const float scale = 1.0f / sycl::sqrt(mean + epsilon);
        float* output = y + row * columns;
        for (int i = 0; i < columns; ++i) output[i] = input[i] * scale * weight[i];
    }
};

struct RopeNormKernel {
    float* q;
    float* k;
    int base_position;
    float theta_scale;
    void operator()(sycl::id<1> index) const {
        const int linear = static_cast<int>(index[0]);
        const int pair = linear % (kHeadDim / 2);
        const int token_head = linear / (kHeadDim / 2);
        const int head = token_head % kHeads;
        const int token = token_head / kHeads;
        const int offset = token * kHidden + head * kHeadDim + 2 * pair;
        const float theta = static_cast<float>(base_position + token) *
                            sycl::pow(theta_scale, static_cast<float>(pair));
        const float cosine = sycl::cos(theta);
        const float sine = sycl::sin(theta);
        const float q0 = q[offset], q1 = q[offset + 1];
        const float k0 = k[offset], k1 = k[offset + 1];
        q[offset] = q0 * cosine - q1 * sine;
        q[offset + 1] = q0 * sine + q1 * cosine;
        k[offset] = k0 * cosine - k1 * sine;
        k[offset + 1] = k0 * sine + k1 * cosine;
    }
};

struct StoreKvKernel {
    const float* k;
    const float* v;
    sycl::half* k_cache;
    sycl::half* v_cache;
    int base_position;
    void operator()(sycl::id<1> index) const {
        const int linear = static_cast<int>(index[0]);
        const int column = linear % kHidden;
        const int token = linear / kHidden;
        const size_t source = static_cast<size_t>(token) * kHidden + column;
        const size_t destination = static_cast<size_t>(base_position + token) * kHidden + column;
        k_cache[destination] = static_cast<sycl::half>(k[source]);
        v_cache[destination] = static_cast<sycl::half>(v[source]);
    }
};

struct CausalAttentionKernel {
    const float* q;
    const sycl::half* k_cache;
    const sycl::half* v_cache;
    float* output;
    float* scores;
    int base_position;
    int max_context;
    void operator()(sycl::id<1> index) const {
        const int token_head = static_cast<int>(index[0]);
        const int head = token_head % kHeads;
        const int token = token_head / kHeads;
        const int position = base_position + token;
        const int query_offset = token * kHidden + head * kHeadDim;
        float* token_scores = scores + static_cast<size_t>(token_head) * max_context;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int j = 0; j <= position; ++j) {
            const size_t key_offset = static_cast<size_t>(j) * kHidden + head * kHeadDim;
            float dot = 0.0f;
            for (int d = 0; d < kHeadDim; ++d)
                dot += q[query_offset + d] * static_cast<float>(k_cache[key_offset + d]);
            const float score = dot * 0.125f;
            token_scores[j] = score;
            maximum = sycl::fmax(maximum, score);
        }
        float denominator = 0.0f;
        for (int j = 0; j <= position; ++j) {
            const float probability = sycl::exp(token_scores[j] - maximum);
            token_scores[j] = probability;
            denominator += probability;
        }
        for (int j = 0; j <= position; ++j) token_scores[j] /= denominator;
        for (int d = 0; d < kHeadDim; ++d) {
            float sum = 0.0f;
            for (int j = 0; j <= position; ++j) {
                const size_t value_offset = static_cast<size_t>(j) * kHidden + head * kHeadDim + d;
                sum += token_scores[j] * static_cast<float>(v_cache[value_offset]);
            }
            output[query_offset + d] = sum;
        }
    }
};

struct SwigluKernel {
    float* gate;
    const float* up;
    void operator()(sycl::id<1> index) const {
        const size_t i = index[0];
        const float g = gate[i];
        const float activated = g / (1.0f + sycl::exp(-g));
        gate[i] = activated * up[i];
    }
};

struct EmbeddingKernel {
    const sycl::half* table;
    float* output;
    int id;
    int width;
    void operator()(sycl::id<1> index) const {
        const int column = static_cast<int>(index[0]);
        output[column] = static_cast<float>(table[static_cast<size_t>(id) * width + column]);
    }
};

struct ReluKernel {
    float* values;
    void operator()(sycl::id<1> index) const {
        float& value = values[index[0]];
        value = value > 0.0f ? value : 0.0f;
    }
};

struct L2NormKernel {
    float* values;
    void operator()(sycl::id<1> index) const {
        float* row = values + index[0] * kHidden;
        float sum = 0.0f;
        for (int i = 0; i < kHidden; ++i) sum += row[i] * row[i];
        const float norm = sycl::sqrt(sum + kProjL2Eps);
        if (norm > 0.0f) {
            const float inverse = 1.0f / norm;
            for (int i = 0; i < kHidden; ++i) row[i] *= inverse;
        } else {
            const float uniform = 1.0f / sycl::sqrt(static_cast<float>(kHidden));
            for (int i = 0; i < kHidden; ++i) row[i] = uniform;
        }
    }
};

struct ConditionMergeKernel {
    const int32_t* ids;
    const sycl::half* emb_text;
    const float* projected;
    float* output;
    void operator()(sycl::id<1> index) const {
        const int linear = static_cast<int>(index[0]);
        const int column = linear % kHidden;
        const int token = linear / kHidden;
        const int32_t id = ids[token];
        const float embedding = static_cast<float>(
            emb_text[static_cast<size_t>(id) * kHidden + column]);
        output[linear] = projected[linear] + embedding;
    }
};

}  // namespace detail

class TtsTalker {
public:
    TtsTalker() = default;
    TtsTalker(const TtsTalker&) = delete;
    TtsTalker& operator=(const TtsTalker&) = delete;
    ~TtsTalker() { free_all(); }

    void load(sycl::queue& q, const std::string& tts_gguf_path, const TtsConfig& cfg = {}) {
        if (!q.is_in_order()) throw std::invalid_argument("MiniCPM-o TTS: queue must be in-order");
        if (cfg.max_ctx <= 0 || cfg.max_ctx > 4096)
            throw std::invalid_argument("MiniCPM-o TTS: max_ctx must be in 1..4096");
        free_all();
        q_.emplace(q);
        max_ctx_ = cfg.max_ctx;
        try {
            GGUFFile gguf(tts_gguf_path, GGUFFile::SingleFileOnly{});
            const auto architecture = gguf.meta_s.find("general.architecture");
            if (architecture == gguf.meta_s.end() || architecture->second != "llama")
                throw std::runtime_error("MiniCPM-o TTS: GGUF architecture is not llama");
            auto metadata_int = [&](const char* key, int64_t expected) {
                const auto it = gguf.meta_i.find(key);
                if (it == gguf.meta_i.end() || it->second != expected)
                    throw std::runtime_error(std::string("MiniCPM-o TTS: invalid or missing ") + key);
            };
            metadata_int("llama.block_count", kLayers);
            metadata_int("llama.context_length", 4096);
            metadata_int("llama.embedding_length", kHidden);
            metadata_int("llama.feed_forward_length", kFFN);
            metadata_int("llama.attention.head_count", kHeads);
            metadata_int("llama.attention.head_count_kv", kKvHeads);
            metadata_int("llama.attention.key_length", kHeadDim);
            metadata_int("llama.attention.value_length", kHeadDim);
            metadata_int("llama.rope.dimension_count", kHeadDim);
            metadata_int("llama.vocab_size", 32000);
            auto metadata_float = [&](const char* key, float expected) {
                const auto it = gguf.meta_f.find(key);
                if (it == gguf.meta_f.end() || static_cast<float>(it->second) != expected)
                    throw std::runtime_error(std::string("MiniCPM-o TTS: invalid or missing ") + key);
            };
            metadata_float("llama.rope.freq_base", kRopeTheta);
            metadata_float("llama.attention.layer_norm_rms_epsilon", kRmsEps);

            struct Upload { size_t offset; const uint8_t* source; size_t bytes; };
            std::vector<Upload> uploads;
            std::vector<std::pair<uint64_t, uint64_t>> spans;
            size_t cursor = 0;
            auto reserve = [&](size_t bytes) {
                if (cursor > std::numeric_limits<size_t>::max() - 63)
                    throw std::overflow_error("MiniCPM-o TTS: arena extent overflow");
                const size_t offset = (cursor + 63) & ~size_t(63);
                if (bytes > std::numeric_limits<size_t>::max() - offset)
                    throw std::overflow_error("MiniCPM-o TTS: arena extent overflow");
                cursor = offset + bytes;
                return offset;
            };
            auto plan = [&](const std::string& name, uint32_t type,
                            std::initializer_list<uint64_t> shape) {
                const TensorInfo* tensor = gguf.find(name);
                if (!tensor) throw std::runtime_error("MiniCPM-o TTS: missing " + name);
                if (tensor->type != type || tensor->n_dims != shape.size())
                    throw std::runtime_error("MiniCPM-o TTS: wrong type/rank for " + name);
                size_t count = 1, dimension = 0;
                for (uint64_t expected : shape) {
                    if (tensor->ne[dimension++] != expected)
                        throw std::runtime_error("MiniCPM-o TTS: wrong shape for " + name);
                    if (expected > std::numeric_limits<size_t>::max() / count)
                        throw std::overflow_error("MiniCPM-o TTS: tensor extent overflow for " + name);
                    count *= static_cast<size_t>(expected);
                }
                if (!tensor->host_ptr || tensor->nbytes != count * ggml_block_bytes(type))
                    throw std::runtime_error("MiniCPM-o TTS: wrong byte extent for " + name);
                if (tensor->offset > std::numeric_limits<uint64_t>::max() - tensor->nbytes)
                    throw std::overflow_error("MiniCPM-o TTS: tensor span overflow for " + name);
                spans.emplace_back(tensor->offset, tensor->offset + tensor->nbytes);
                const size_t offset = reserve(tensor->nbytes);
                uploads.push_back(Upload{offset, tensor->host_ptr, tensor->nbytes});
                return offset;
            };
            auto matrix = [&](const std::string& name, int k, int n) {
                return plan(name, GGML_F16, {static_cast<uint64_t>(k), static_cast<uint64_t>(n)});
            };
            auto vector = [&](const std::string& name, int n) {
                return plan(name, GGML_F32, {static_cast<uint64_t>(n)});
            };

            emb_text_offset_ = matrix("emb_text.weight", kHidden, kTextVocab);
            emb_code_offset_ = matrix("emb_code.0.weight", kHidden, kCodeVocab);
            head_code_offset_ = matrix("head_code.0.weight", kHidden, kCodeVocab);
            semantic1_offset_ = matrix("projector_semantic.linear1.weight", kLlmHidden, kHidden);
            semantic1_bias_offset_ = vector("projector_semantic.linear1.bias", kHidden);
            semantic2_offset_ = matrix("projector_semantic.linear2.weight", kHidden, kHidden);
            semantic2_bias_offset_ = vector("projector_semantic.linear2.bias", kHidden);
            output_norm_offset_ = vector("output_norm.weight", kHidden);
            blocks_.resize(kLayers);
            for (int layer = 0; layer < kLayers; ++layer) {
                const std::string prefix = "blk." + std::to_string(layer) + ".";
                Block& block = blocks_[static_cast<size_t>(layer)];
                block.attn_norm = vector(prefix + "attn_norm.weight", kHidden);
                block.ffn_norm = vector(prefix + "ffn_norm.weight", kHidden);
                block.q = matrix(prefix + "attn_q.weight", kHidden, kHidden);
                block.k = matrix(prefix + "attn_k.weight", kHidden, kHidden);
                block.v = matrix(prefix + "attn_v.weight", kHidden, kHidden);
                block.o = matrix(prefix + "attn_output.weight", kHidden, kHidden);
                block.gate = matrix(prefix + "ffn_gate.weight", kHidden, kFFN);
                block.up = matrix(prefix + "ffn_up.weight", kHidden, kFFN);
                block.down = matrix(prefix + "ffn_down.weight", kFFN, kHidden);
            }

            const size_t kv_elements = static_cast<size_t>(kLayers) * 2 * max_ctx_ * kHidden;
            if (kv_elements > std::numeric_limits<size_t>::max() / sizeof(sycl::half))
                throw std::overflow_error("MiniCPM-o TTS: KV extent overflow");
            kv_offset_ = reserve(kv_elements * sizeof(sycl::half));
            auto floats = [&](size_t count) {
                if (count > std::numeric_limits<size_t>::max() / sizeof(float))
                    throw std::overflow_error("MiniCPM-o TTS: scratch extent overflow");
                return reserve(count * sizeof(float));
            };
            constexpr size_t hidden = static_cast<size_t>(kPrefillChunk) * kHidden;
            constexpr size_t ffn = static_cast<size_t>(kPrefillChunk) * kFFN;
            x_offset_ = floats(hidden);
            norm_offset_ = floats(hidden);
            q_offset_ = floats(hidden);
            k_offset_ = floats(hidden);
            v_offset_ = floats(hidden);
            attention_offset_ = floats(hidden);
            gate_offset_ = floats(ffn);
            up_offset_ = floats(ffn);
            condition_hidden_offset_ = floats(static_cast<size_t>(kPrefillChunk) * kLlmHidden);
            condition_ids_offset_ = reserve(static_cast<size_t>(kPrefillChunk) * sizeof(int32_t));
            scores_offset_ = floats(static_cast<size_t>(kPrefillChunk) * kHeads * max_ctx_);
            logits_offset_ = floats(kCodeVocab);

            std::sort(spans.begin(), spans.end());
            for (size_t i = 1; i < spans.size(); ++i) {
                if (spans[i].first < spans[i - 1].second)
                    throw std::runtime_error("MiniCPM-o TTS: overlapping tensor spans in GGUF");
            }
            const sycl::device dev = q.get_device();
            if (cursor > dev.get_info<sycl::info::device::global_mem_size>())
                throw std::runtime_error("MiniCPM-o TTS: allocation exceeds device memory");
            if (dev.has(sycl::aspect::ext_intel_free_memory)) {
                constexpr size_t reserve_bytes = size_t(512) << 20;
                const size_t avail = dev.get_info<sycl::ext::intel::info::device::free_memory>();
                if (avail < reserve_bytes || cursor > avail - reserve_bytes)
                    throw std::runtime_error("MiniCPM-o TTS: not enough free device memory");
            }
            arena_ = static_cast<uint8_t*>(sycl::aligned_alloc_device(
                64, cursor, dev, q.get_context()));
            if (!arena_) throw std::runtime_error("MiniCPM-o TTS: device allocation failed");
            arena_bytes_ = cursor;

            std::vector<uint8_t> staging(static_cast<size_t>(8) << 20);
            for (const Upload& upload : uploads) {
                uint8_t* destination = arena_ + upload.offset;
                for (size_t offset = 0; offset < upload.bytes;) {
                    const size_t count = std::min(staging.size(), upload.bytes - offset);
                    std::memcpy(staging.data(), upload.source + offset, count);
                    q_->memcpy(destination + offset, staging.data(), count);
                    q_->wait_and_throw();
                    offset += count;
                }
            }
            q_->wait_and_throw();
            loaded_ = true;
            n_past_ = 0;
        } catch (...) {
            free_all();
            throw;
        }
    }

    void build_condition(const int32_t* text_ids, const float* thinker_hidden_f32,
                         int n_text, bool end_of_turn, std::vector<float>& out_cond_f32) {
        require_loaded();
        if (n_text < 0 || (n_text > 0 && (!text_ids || !thinker_hidden_f32)))
            throw std::invalid_argument("MiniCPM-o TTS: invalid condition input");
        const int64_t rows64 = static_cast<int64_t>(n_text) + (end_of_turn ? 2 : 1);
        const uint64_t elements = static_cast<uint64_t>(rows64) * kHidden;
        if (elements > out_cond_f32.max_size()) throw std::length_error("MiniCPM-o TTS: condition too large");
        for (int32_t i = 0; i < n_text; ++i) {
            if (text_ids[i] < 0 || text_ids[i] >= kTextVocab)
                throw std::out_of_range("MiniCPM-o TTS: text token outside emb_text");
        }
        std::vector<float> result(static_cast<size_t>(elements));

        for (int done = 0; done < n_text;) {
            const int count = std::min(kPrefillChunk, n_text - done);
            q_->memcpy(device<float>(condition_hidden_offset_),
                       thinker_hidden_f32 + static_cast<size_t>(done) * kLlmHidden,
                       static_cast<size_t>(count) * kLlmHidden * sizeof(float));
            q_->wait_and_throw();
            q_->memcpy(device<int32_t>(condition_ids_offset_), text_ids + done,
                       static_cast<size_t>(count) * sizeof(int32_t));
            q_->wait_and_throw();
            gemm(semantic1_offset_, device<float>(condition_hidden_offset_), device<float>(norm_offset_),
                 device<float>(semantic1_bias_offset_), nullptr, count, kLlmHidden, kHidden);
            q_->parallel_for(sycl::range<1>(static_cast<size_t>(count) * kHidden),
                             detail::ReluKernel{device<float>(norm_offset_)});
            gemm(semantic2_offset_, device<float>(norm_offset_), device<float>(q_offset_),
                 device<float>(semantic2_bias_offset_), nullptr, count, kHidden, kHidden);
            q_->parallel_for(sycl::range<1>(count), detail::L2NormKernel{device<float>(q_offset_)});
            q_->parallel_for(sycl::range<1>(static_cast<size_t>(count) * kHidden),
                             detail::ConditionMergeKernel{device<int32_t>(condition_ids_offset_),
                                                          halves(emb_text_offset_), device<float>(q_offset_),
                                                          device<float>(x_offset_)});
            q_->memcpy(result.data() + static_cast<size_t>(done) * kHidden,
                       device<float>(x_offset_), static_cast<size_t>(count) * kHidden * sizeof(float));
            q_->wait_and_throw();
            done += count;
        }

        size_t row = static_cast<size_t>(n_text);
        auto append_special = [&](int32_t id) {
            q_->parallel_for(sycl::range<1>(kHidden),
                             detail::EmbeddingKernel{halves(emb_text_offset_), device<float>(x_offset_), id, kHidden});
            q_->memcpy(result.data() + row * kHidden, device<float>(x_offset_),
                       static_cast<size_t>(kHidden) * sizeof(float));
            q_->wait_and_throw();
            ++row;
        };
        if (end_of_turn) append_special(kTtsEosId);
        append_special(kTtsBosId);
        out_cond_f32.swap(result);
    }

    void reset_kv() noexcept { n_past_ = 0; }

    void prefill_embeddings(const float* cond_f32, int n_tokens, std::vector<float>& out_logits) {
        require_loaded();
        if (!cond_f32 || n_tokens <= 0)
            throw std::invalid_argument("MiniCPM-o TTS: prefill needs at least one embedding row");
        if (n_tokens > max_ctx_ - n_past_)
            throw std::length_error("MiniCPM-o TTS: Talker KV capacity exceeded");
        const int entry_past = n_past_;
        std::vector<float> logits(kCodeVocab);
        try {
            for (int done = 0; done < n_tokens;) {
                const int count = std::min(kPrefillChunk, n_tokens - done);
                q_->memcpy(device<float>(x_offset_), cond_f32 + static_cast<size_t>(done) * kHidden,
                           static_cast<size_t>(count) * kHidden * sizeof(float));
                q_->wait_and_throw();
                forward_chunk(count, n_past_);
                const bool last = done + count == n_tokens;
                if (last) {
                    launch_head(count);
                    q_->memcpy(logits.data(), device<float>(logits_offset_),
                               static_cast<size_t>(kCodeVocab) * sizeof(float));
                }
                q_->wait_and_throw();
                n_past_ += count;
                done += count;
            }
        } catch (...) {
            try { q_->wait(); } catch (...) {}
            n_past_ = entry_past;
            throw;
        }
        out_logits.swap(logits);
    }

    void step_code(int32_t code_id, std::vector<float>& out_logits) {
        require_loaded();
        if (code_id < 0 || code_id >= kCodeVocab)
            throw std::out_of_range("MiniCPM-o TTS: speech code outside emb_code");
        if (n_past_ >= max_ctx_) throw std::length_error("MiniCPM-o TTS: Talker KV capacity exceeded");
        std::vector<float> logits(kCodeVocab);
        try {
            q_->parallel_for(sycl::range<1>(kHidden),
                             detail::EmbeddingKernel{halves(emb_code_offset_), device<float>(x_offset_),
                                                     code_id, kHidden});
            forward_chunk(1, n_past_);
            launch_head(1);
            q_->memcpy(logits.data(), device<float>(logits_offset_),
                       static_cast<size_t>(kCodeVocab) * sizeof(float));
            q_->wait_and_throw();
        } catch (...) {
            try { q_->wait(); } catch (...) {}
            throw;
        }
        ++n_past_;
        out_logits.swap(logits);
    }

    void generate_unit(const float* cond_f32, int n_cond, const TtsGenParams& params,
                       std::vector<int32_t>& out_codes,
                       std::vector<std::vector<float>>* debug_logits_out = nullptr) {
        require_loaded();
        if (!cond_f32 || n_cond <= 0)
            throw std::invalid_argument("MiniCPM-o TTS: generate_unit needs at least one embedding row");
        if (params.max_new < 0) throw std::invalid_argument("MiniCPM-o TTS: negative max_new");
        if (!std::isfinite(params.temperature))
            throw std::invalid_argument("MiniCPM-o TTS: temperature must be finite");
        if (!std::isfinite(params.repetition_penalty) || params.repetition_penalty <= 0.0f)
            throw std::invalid_argument("MiniCPM-o TTS: repetition penalty must be finite and positive");
        out_codes.clear();
        if (debug_logits_out) debug_logits_out->clear();
        if (params.max_new == 0) return;
        const int max_codes = params.max_new > 1 ? params.max_new - 1 : 0;
        if (n_cond > max_ctx_ - n_past_ || max_codes > max_ctx_ - n_past_ - n_cond)
            throw std::length_error("MiniCPM-o TTS: Talker KV capacity exceeded for unit");
        const int entry_past = n_past_;
        std::vector<int32_t> codes;
        if (max_codes > 0) codes.reserve(static_cast<size_t>(max_codes));
        std::vector<std::vector<float>> debug_logits;
        try {
            std::vector<float> logits;
            prefill_embeddings(cond_f32, n_cond, logits);
            std::mt19937 rng(params.seed);
            for (int t = 0; t < params.max_new; ++t) {
                if (debug_logits_out) debug_logits.push_back(logits);  // raw, before every mutation
                const int32_t selected = sample_tts_token(logits.data(), kCodeVocab, t, params, codes, rng);
                if (selected == kEosCode || t == params.max_new - 1) break;
                codes.push_back(selected);
                step_code(selected, logits);
            }
        } catch (...) {
            n_past_ = entry_past;
            throw;
        }
        out_codes.swap(codes);
        if (debug_logits_out) debug_logits_out->swap(debug_logits);
    }

    void free_all() noexcept {
        if (arena_ && q_) {
            try { q_->wait(); } catch (...) {}
            try { sycl::free(arena_, *q_); } catch (...) {}
        }
        arena_ = nullptr;
        arena_bytes_ = 0;
        q_.reset();
        loaded_ = false;
        n_past_ = 0;
        max_ctx_ = 0;
        blocks_.clear();
    }

    size_t vram_bytes() const noexcept { return arena_bytes_; }
    int n_past() const noexcept { return n_past_; }
    bool loaded() const noexcept { return loaded_; }

private:
    static constexpr int kPrefillChunk = 16;
    struct Block {
        size_t attn_norm = 0, ffn_norm = 0;
        size_t q = 0, k = 0, v = 0, o = 0;
        size_t gate = 0, up = 0, down = 0;
    };

    std::optional<sycl::queue> q_;
    uint8_t* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    bool loaded_ = false;
    int n_past_ = 0;
    int max_ctx_ = 0;
    std::vector<Block> blocks_;
    size_t emb_text_offset_ = 0, emb_code_offset_ = 0, head_code_offset_ = 0;
    size_t semantic1_offset_ = 0, semantic1_bias_offset_ = 0;
    size_t semantic2_offset_ = 0, semantic2_bias_offset_ = 0;
    size_t output_norm_offset_ = 0, kv_offset_ = 0;
    size_t x_offset_ = 0, norm_offset_ = 0, q_offset_ = 0, k_offset_ = 0, v_offset_ = 0;
    size_t attention_offset_ = 0, gate_offset_ = 0, up_offset_ = 0;
    size_t condition_hidden_offset_ = 0, condition_ids_offset_ = 0;
    size_t scores_offset_ = 0, logits_offset_ = 0;

    template<class T>
    T* device(size_t offset) { return reinterpret_cast<T*>(arena_ + offset); }
    template<class T>
    const T* device(size_t offset) const { return reinterpret_cast<const T*>(arena_ + offset); }
    const sycl::half* halves(size_t offset) const { return device<sycl::half>(offset); }

    void require_loaded() const {
        if (!loaded_ || !q_ || !arena_) throw std::logic_error("MiniCPM-o TTS: Talker is not loaded");
    }

    void gemm(size_t weight_offset, const float* x, float* y, const float* bias,
              const float* residual, int rows, int k, int n) {
        q_->parallel_for(sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(n)),
                         detail::GemmF16Kernel{halves(weight_offset), x, y, bias, residual, k, n});
    }

    void rms_norm(const float* x, size_t weight_offset, float* y, int rows, int columns) {
        q_->parallel_for(sycl::range<1>(static_cast<size_t>(rows)),
                         detail::RmsNormKernel{x, device<float>(weight_offset), y, columns, kRmsEps});
    }

    void forward_chunk(int tokens, int base_position) {
        float* x = device<float>(x_offset_);
        float* norm = device<float>(norm_offset_);
        float* q = device<float>(q_offset_);
        float* k = device<float>(k_offset_);
        float* v = device<float>(v_offset_);
        float* attention = device<float>(attention_offset_);
        float* gate = device<float>(gate_offset_);
        float* up = device<float>(up_offset_);
        const float theta_scale = std::pow(kRopeTheta, -2.0f / static_cast<float>(kHeadDim));
        for (int layer = 0; layer < kLayers; ++layer) {
            const Block& block = blocks_[static_cast<size_t>(layer)];
            rms_norm(x, block.attn_norm, norm, tokens, kHidden);
            gemm(block.q, norm, q, nullptr, nullptr, tokens, kHidden, kHidden);
            gemm(block.k, norm, k, nullptr, nullptr, tokens, kHidden, kHidden);
            gemm(block.v, norm, v, nullptr, nullptr, tokens, kHidden, kHidden);
            q_->parallel_for(sycl::range<1>(static_cast<size_t>(tokens) * kHeads * (kHeadDim / 2)),
                             detail::RopeNormKernel{q, k, base_position, theta_scale});
            const size_t layer_cache = static_cast<size_t>(layer) * 2 * max_ctx_ * kHidden;
            sycl::half* k_cache = device<sycl::half>(kv_offset_) + layer_cache;
            sycl::half* v_cache = k_cache + static_cast<size_t>(max_ctx_) * kHidden;
            q_->parallel_for(sycl::range<1>(static_cast<size_t>(tokens) * kHidden),
                             detail::StoreKvKernel{k, v, k_cache, v_cache, base_position});
            q_->parallel_for(sycl::range<1>(static_cast<size_t>(tokens) * kHeads),
                             detail::CausalAttentionKernel{q, k_cache, v_cache, attention,
                                                          device<float>(scores_offset_), base_position, max_ctx_});
            gemm(block.o, attention, x, nullptr, x, tokens, kHidden, kHidden);
            rms_norm(x, block.ffn_norm, norm, tokens, kHidden);
            gemm(block.gate, norm, gate, nullptr, nullptr, tokens, kHidden, kFFN);
            gemm(block.up, norm, up, nullptr, nullptr, tokens, kHidden, kFFN);
            q_->parallel_for(sycl::range<1>(static_cast<size_t>(tokens) * kFFN),
                             detail::SwigluKernel{gate, up});
            gemm(block.down, gate, x, nullptr, x, tokens, kFFN, kHidden);
        }
    }

    void launch_head(int tokens) {
        const float* last = device<float>(x_offset_) + static_cast<size_t>(tokens - 1) * kHidden;
        rms_norm(last, output_norm_offset_, device<float>(norm_offset_), 1, kHidden);
        gemm(head_code_offset_, device<float>(norm_offset_), device<float>(logits_offset_),
             nullptr, nullptr, 1, kHidden, kCodeVocab);
    }
};

}  // namespace b70::minicpmo_tts

#endif  // B70_MINICPMO_CPU_ONLY
