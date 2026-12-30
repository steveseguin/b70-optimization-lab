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
#include <type_traits>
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
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "loaders/gguf.hpp"

namespace b70::minicpmo_tts {
namespace detail {

// Every ND-range kernel below requires sub-group 16 and 128 GRF. icpx does not accept the
// [[sycl::reqd_sub_group_size(16)]] attribute next to a properties list, so both are properties.
inline auto simd16_grf128() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
}

static constexpr int kSimd = 16;
static constexpr int kGroupColumns = 8;                      // sub-groups (= output columns) per work-group
static constexpr int kColumnGroup = kGroupColumns * kSimd;   // 128 work-items
static constexpr int kLaneStride = kSimd * 8;                // inputs one sub-group reads per loop step
static constexpr int kRowTile = 4;                           // prefill rows sharing one weight load
static constexpr int kNormGroup = kHidden / 4;               // one float4 per work-item, 12 sub-groups

static_assert(kHidden % kLaneStride == 0 && kLlmHidden % kLaneStride == 0 && kFFN % kLaneStride == 0);
static_assert(kHidden % kGroupColumns == 0 && kFFN % kGroupColumns == 0 && kHeadDim % kGroupColumns == 0);
static_assert(kNormGroup == kHeads * kSimd && kHeadDim == kSimd * 4);

using Half8 = sycl::vec<sycl::half, 8>;
using Half4 = sycl::vec<sycl::half, 4>;
using Float4 = sycl::vec<float, 4>;

// Arena offsets are 64-byte aligned and row strides are multiples of 8 elements,
// so these addresses always satisfy the vector types' natural alignment.
inline Half8 load_half8(const sycl::half* p) {
    Half8 v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                       sycl::access::decorated::no>(p));
    return v;
}
inline Half4 load_half4(const sycl::half* p) {
    Half4 v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                       sycl::access::decorated::no>(p));
    return v;
}
inline Float4 load_float4(const float* p) {
    Float4 v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                       sycl::access::decorated::no>(p));
    return v;
}
inline void store_float4(float* p, const Float4& v) {
    v.store(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                        sycl::access::decorated::no>(p));
}

inline float dot_half8_float8(const Half8& w, const Float4& lo, const Float4& hi) {
    float sum = lo[0] * static_cast<float>(w[0]);
    sum += lo[1] * static_cast<float>(w[1]);
    sum += lo[2] * static_cast<float>(w[2]);
    sum += lo[3] * static_cast<float>(w[3]);
    sum += hi[0] * static_cast<float>(w[4]);
    sum += hi[1] * static_cast<float>(w[5]);
    sum += hi[2] * static_cast<float>(w[6]);
    sum += hi[3] * static_cast<float>(w[7]);
    return sum;
}

// Calls f(integral_constant<int, 0..N-1>). Accumulator indices are compile-time
// constants, so the small arrays stay in registers instead of private memory.
template<int... I, class F>
inline void unroll_sequence(std::integer_sequence<int, I...>, const F& f) {
    (f(std::integral_constant<int, I>{}), ...);
}
template<int N, class F>
inline void unroll(const F& f) { unroll_sequence(std::make_integer_sequence<int, N>{}, f); }

// y = x * W^T + bias + residual. One output column per sub-group.
template<bool SingleRow>
struct GemvF16Kernel {
    static constexpr int kRows = SingleRow ? 1 : kRowTile;
    const sycl::half* weight;
    const float* x;
    float* y;
    const float* bias;
    const float* residual;
    int rows, k, n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }
    void operator()(sycl::nd_item<2> item) const {
        const sycl::sub_group sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int column = static_cast<int>(item.get_group(1)) * kGroupColumns +
                           static_cast<int>(sg.get_group_linear_id());
        // Uniform across the sub-group and before any collective; there is no work-group barrier.
        if (column >= n) return;
        const int r0 = SingleRow ? 0 : static_cast<int>(item.get_group(0)) * kRowTile;
        const int r_count = SingleRow ? 1 : sycl::min(kRowTile, rows - r0);
        const sycl::half* w = weight + static_cast<size_t>(column) * k;
        const float* input = x + static_cast<size_t>(r0) * k;

        float acc[kRows] = {};
        // A row length that is not a multiple of 8 would misalign Half8: use the scalar loop for all of it.
        const int vector_end = (k & 7) == 0 ? (k & ~(kLaneStride - 1)) : 0;
        for (int i = lane * 8; i < vector_end; i += kLaneStride) {
            const Half8 wv = load_half8(w + i);
            unroll<kRows>([&](auto t) {
                if (t < r_count) {
                    const float* row = input + static_cast<size_t>(t) * k + i;
                    acc[t] += dot_half8_float8(wv, load_float4(row), load_float4(row + 4));
                }
            });
        }
        for (int i = vector_end + lane; i < k; i += kSimd) {
            const float wv = static_cast<float>(w[i]);
            unroll<kRows>([&](auto t) {
                if (t < r_count) acc[t] += input[static_cast<size_t>(t) * k + i] * wv;
            });
        }
        unroll<kRows>([&](auto t) {
            if (t < r_count) {
                float sum = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                if (lane == 0) {
                    const size_t out = static_cast<size_t>(r0 + t) * n + column;
                    if (bias) sum += bias[column];
                    if (residual) sum += residual[out];
                    y[out] = sum;
                }
            }
        });
    }
};

// Q, K and V projections, adjacent-pair RoPE on Q/K, and the FP16 K/V store.
// Group dimension 1 covers 3 * (kHidden / 8) column groups (Q, then K, then V);
// a group holds four whole RoPE pairs of a single head.
template<bool SingleRow>
struct FusedQkvRopeStoreKvKernel {
    static constexpr int kRows = SingleRow ? 1 : kRowTile;
    static constexpr int kSlmFloats = kRows * kGroupColumns;
    static constexpr int kColumnGroups = kHidden / kGroupColumns;
    const sycl::half* q_weight;
    const sycl::half* k_weight;
    const sycl::half* v_weight;
    const float* x;
    float* q;
    sycl::half* k_cache;
    sycl::half* v_cache;
    int tokens;
    int base_position;
    float theta_scale;
    sycl::local_accessor<float, 1> smem;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }
    void operator()(sycl::nd_item<2> item) const {
        const sycl::sub_group sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int group = static_cast<int>(item.get_group(1));
        const int which = group / kColumnGroups;  // 0 = Q, 1 = K, 2 = V; uniform in the work-group
        const int column = (group % kColumnGroups) * kGroupColumns + sg_id;
        const int r0 = SingleRow ? 0 : static_cast<int>(item.get_group(0)) * kRowTile;
        const int r_count = SingleRow ? 1 : sycl::min(kRowTile, tokens - r0);
        const sycl::half* weight = which == 0 ? q_weight : (which == 1 ? k_weight : v_weight);
        const sycl::half* w = weight + static_cast<size_t>(column) * kHidden;
        const float* input = x + static_cast<size_t>(r0) * kHidden;

        float acc[kRows] = {};
        for (int i = lane * 8; i < kHidden; i += kLaneStride) {
            const Half8 wv = load_half8(w + i);
            unroll<kRows>([&](auto t) {
                if (t < r_count) {
                    const float* row = input + static_cast<size_t>(t) * kHidden + i;
                    acc[t] += dot_half8_float8(wv, load_float4(row), load_float4(row + 4));
                }
            });
        }
        unroll<kRows>([&](auto t) {
            if (t < r_count) acc[t] = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        });

        const size_t cache_row = static_cast<size_t>(base_position + r0);
        if (which == 2) {
            if (lane == 0) {
                unroll<kRows>([&](auto t) {
                    if (t < r_count)
                        v_cache[(cache_row + t) * kHidden + column] = static_cast<sycl::half>(acc[t]);
                });
            }
            return;
        }

        if (lane == 0) {
            unroll<kRows>([&](auto t) {
                if (t < r_count) smem[t * kGroupColumns + sg_id] = acc[t];
            });
        }
        // Reached by all 128 work-items of every Q/K group. group_barrier fences local and global memory.
        sycl::group_barrier(item.get_group());
        if (lane != 0 || (sg_id & 1) != 0) return;

        const int pair = (column % kHeadDim) / 2;
        const float frequency = sycl::pow(theta_scale, static_cast<float>(pair));
        for (int t = 0; t < r_count; ++t) {
            const float v0 = smem[t * kGroupColumns + sg_id];
            const float v1 = smem[t * kGroupColumns + sg_id + 1];
            const float theta = static_cast<float>(base_position + r0 + t) * frequency;
            const float cosine = sycl::cos(theta);
            const float sine = sycl::sin(theta);
            const float rotated0 = v0 * cosine - v1 * sine;
            const float rotated1 = v0 * sine + v1 * cosine;
            if (which == 0) {
                float* out = q + static_cast<size_t>(r0 + t) * kHidden + column;
                out[0] = rotated0;
                out[1] = rotated1;
            } else {
                sycl::half* out = k_cache + (cache_row + t) * kHidden + column;
                out[0] = static_cast<sycl::half>(rotated0);
                out[1] = static_cast<sycl::half>(rotated1);
            }
        }
    }
};

// silu(x * gate^T) * (x * up^T). Both weights of one column share each x load.
template<bool SingleRow>
struct FusedGateUpSwigluKernel {
    static constexpr int kRows = SingleRow ? 1 : kRowTile;
    const sycl::half* gate_weight;
    const sycl::half* up_weight;
    const float* x;
    float* output;
    int tokens;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }
    void operator()(sycl::nd_item<2> item) const {
        const sycl::sub_group sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int column = static_cast<int>(item.get_group(1)) * kGroupColumns +
                           static_cast<int>(sg.get_group_linear_id());
        const int r0 = SingleRow ? 0 : static_cast<int>(item.get_group(0)) * kRowTile;
        const int r_count = SingleRow ? 1 : sycl::min(kRowTile, tokens - r0);
        const sycl::half* wg = gate_weight + static_cast<size_t>(column) * kHidden;
        const sycl::half* wu = up_weight + static_cast<size_t>(column) * kHidden;
        const float* input = x + static_cast<size_t>(r0) * kHidden;

        float acc_g[kRows] = {};
        float acc_u[kRows] = {};
        for (int i = lane * 8; i < kHidden; i += kLaneStride) {
            const Half8 gv = load_half8(wg + i);
            const Half8 uv = load_half8(wu + i);
            // x is loaded one row at a time: only eight x floats are live next to the weights.
            unroll<kRows>([&](auto t) {
                if (t < r_count) {
                    const float* row = input + static_cast<size_t>(t) * kHidden + i;
                    const Float4 lo = load_float4(row), hi = load_float4(row + 4);
                    acc_g[t] += dot_half8_float8(gv, lo, hi);
                    acc_u[t] += dot_half8_float8(uv, lo, hi);
                }
            });
        }
        unroll<kRows>([&](auto t) {
            if (t < r_count) {
                const float g = sycl::reduce_over_group(sg, acc_g[t], sycl::plus<float>());
                const float u = sycl::reduce_over_group(sg, acc_u[t], sycl::plus<float>());
                if (lane == 0)
                    output[static_cast<size_t>(r0 + t) * kFFN + column] = g / (1.0f + sycl::exp(-g)) * u;
            }
        });
    }
};

// One work-group per row, one float4 per work-item.
struct RmsNormKernel {
    const float* x;
    const float* weight;
    float* y;
    float epsilon;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }
    void operator()(sycl::nd_item<1> item) const {
        const size_t column = item.get_local_linear_id() * 4;
        const size_t offset = item.get_group_linear_id() * kHidden + column;
        const Float4 v = load_float4(x + offset);
        const float square = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        const float sum = sycl::reduce_over_group(item.get_group(), square, sycl::plus<float>());
        const float scale = 1.0f / sycl::sqrt(sum / static_cast<float>(kHidden) + epsilon);
        store_float4(y + offset, v * scale * load_float4(weight + column));
    }
};

// One sub-group per (token, head), all 12 heads of a token per work-group. The
// online softmax keeps the running maximum m and rescales the partial sums when
// it grows, so K and V are each read once and no score buffer is needed.
struct CausalAttentionKernel {
    const float* q;
    const sycl::half* k_cache;
    const sycl::half* v_cache;
    float* output;
    int base_position;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }
    void operator()(sycl::nd_item<1> item) const {
        const sycl::sub_group sg = item.get_sub_group();
        const int token = static_cast<int>(item.get_group_linear_id());
        const int head = static_cast<int>(sg.get_group_linear_id());
        const int position = base_position + token;
        const size_t lane_offset = static_cast<size_t>(head) * kHeadDim + sg.get_local_linear_id() * 4;
        const size_t query_offset = static_cast<size_t>(token) * kHidden + lane_offset;
        const Float4 query = load_float4(q + query_offset) * 0.125f;  // 1 / sqrt(kHeadDim), exact
        const float q0 = query[0], q1 = query[1], q2 = query[2], q3 = query[3];

        float m = -std::numeric_limits<float>::infinity();
        float l_sum = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int j = 0; j <= position; ++j) {
            const size_t kv_offset = static_cast<size_t>(j) * kHidden + lane_offset;
            const Half4 key = load_half4(k_cache + kv_offset);
            const float partial = q0 * static_cast<float>(key[0]) + q1 * static_cast<float>(key[1]) +
                                  q2 * static_cast<float>(key[2]) + q3 * static_cast<float>(key[3]);
            const float score = sycl::reduce_over_group(sg, partial, sycl::plus<float>());
            const float m_new = sycl::fmax(m, score);
            constexpr float neg_inf = -std::numeric_limits<float>::infinity();
            const float alpha = m == neg_inf ? 0.0f : sycl::exp(m - m_new);
            const float beta = score == neg_inf ? 0.0f : sycl::exp(score - m_new);
            const Half4 value = load_half4(v_cache + kv_offset);
            l_sum = l_sum * alpha + beta;
            acc0 = acc0 * alpha + beta * static_cast<float>(value[0]);
            acc1 = acc1 * alpha + beta * static_cast<float>(value[1]);
            acc2 = acc2 * alpha + beta * static_cast<float>(value[2]);
            acc3 = acc3 * alpha + beta * static_cast<float>(value[3]);
            m = m_new;
        }
        const float inverse = 1.0f / l_sum;
        store_float4(output + query_offset,
                     Float4(acc0 * inverse, acc1 * inverse, acc2 * inverse, acc3 * inverse));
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
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }
    void operator()(sycl::nd_item<1> item) const {
        float* const cell = values + item.get_group_linear_id() * kHidden + item.get_local_linear_id() * 4;
        const Float4 v = load_float4(cell);
        const float square = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        const float sum = sycl::reduce_over_group(item.get_group(), square, sycl::plus<float>());
        const float norm = sycl::sqrt(sum + kProjL2Eps);
        if (norm > 0.0f) store_float4(cell, v * (1.0f / norm));
        else store_float4(cell, Float4(1.0f / sycl::sqrt(static_cast<float>(kHidden))));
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
            attention_offset_ = floats(hidden);
            gate_offset_ = floats(ffn);
            condition_hidden_offset_ = floats(static_cast<size_t>(kPrefillChunk) * kLlmHidden);
            condition_ids_offset_ = reserve(static_cast<size_t>(kPrefillChunk) * sizeof(int32_t));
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

        // The queue is in-order and the caller's inputs outlive the wait that ends every
        // chunk, so uploads need no wait of their own. On an error, drain the queue before
        // unwinding: queued copies still reference the caller's inputs and `result`.
        try {
            for (int done = 0; done < n_text;) {
                const int count = std::min(kPrefillChunk, n_text - done);
                q_->memcpy(device<float>(condition_hidden_offset_),
                           thinker_hidden_f32 + static_cast<size_t>(done) * kLlmHidden,
                           static_cast<size_t>(count) * kLlmHidden * sizeof(float));
                q_->memcpy(device<int32_t>(condition_ids_offset_), text_ids + done,
                           static_cast<size_t>(count) * sizeof(int32_t));
                gemv(semantic1_offset_, device<float>(condition_hidden_offset_), device<float>(norm_offset_),
                     device<float>(semantic1_bias_offset_), nullptr, count, kLlmHidden, kHidden);
                q_->parallel_for(sycl::range<1>(static_cast<size_t>(count) * kHidden),
                                 detail::ReluKernel{device<float>(norm_offset_)});
                gemv(semantic2_offset_, device<float>(norm_offset_), device<float>(q_offset_),
                     device<float>(semantic2_bias_offset_), nullptr, count, kHidden, kHidden);
                q_->parallel_for(norm_range(count), detail::L2NormKernel{device<float>(q_offset_)});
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
                                 detail::EmbeddingKernel{halves(emb_text_offset_), device<float>(x_offset_),
                                                         id, kHidden});
                q_->memcpy(result.data() + row * kHidden, device<float>(x_offset_),
                           static_cast<size_t>(kHidden) * sizeof(float));
                q_->wait_and_throw();
                ++row;
            };
            if (end_of_turn) append_special(kTtsEosId);
            append_special(kTtsBosId);
        } catch (...) {
            try { q_->wait(); } catch (...) {}
            throw;
        }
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
                // In-order queue: cond_f32 stays valid until the wait that ends this chunk.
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
    size_t x_offset_ = 0, norm_offset_ = 0, q_offset_ = 0;
    size_t attention_offset_ = 0, gate_offset_ = 0;
    size_t condition_hidden_offset_ = 0, condition_ids_offset_ = 0;
    size_t logits_offset_ = 0;

    template<class T>
    T* device(size_t offset) { return reinterpret_cast<T*>(arena_ + offset); }
    template<class T>
    const T* device(size_t offset) const { return reinterpret_cast<const T*>(arena_ + offset); }
    const sycl::half* halves(size_t offset) const { return device<sycl::half>(offset); }

    void require_loaded() const {
        if (!loaded_ || !q_ || !arena_) throw std::logic_error("MiniCPM-o TTS: Talker is not loaded");
    }

    // Work-groups of 8 sub-groups (one output column each) by tiles of 4 rows.
    static sycl::nd_range<2> column_range(int rows, int columns) {
        const size_t tiles = static_cast<size_t>((rows + detail::kRowTile - 1) / detail::kRowTile);
        const size_t groups = static_cast<size_t>((columns + detail::kGroupColumns - 1) / detail::kGroupColumns);
        return {sycl::range<2>(tiles, groups * detail::kColumnGroup), sycl::range<2>(1, detail::kColumnGroup)};
    }

    static sycl::nd_range<1> norm_range(int rows) {
        return {sycl::range<1>(static_cast<size_t>(rows) * detail::kNormGroup),
                sycl::range<1>(detail::kNormGroup)};
    }

    template<bool SingleRow>
    void launch_gemv(size_t weight_offset, const float* x, float* y, const float* bias,
                     const float* residual, int rows, int k, int n) {
        q_->parallel_for(column_range(rows, n),
                         detail::GemvF16Kernel<SingleRow>{halves(weight_offset), x, y, bias, residual, rows, k, n});
    }

    void gemv(size_t weight_offset, const float* x, float* y, const float* bias,
              const float* residual, int rows, int k, int n) {
        if (rows == 1) launch_gemv<true>(weight_offset, x, y, bias, residual, rows, k, n);
        else launch_gemv<false>(weight_offset, x, y, bias, residual, rows, k, n);
    }

    void rms_norm(const float* x, size_t weight_offset, float* y, int rows) {
        q_->parallel_for(norm_range(rows), detail::RmsNormKernel{x, device<float>(weight_offset), y, kRmsEps});
    }

    template<bool SingleRow>
    void forward_layers(int tokens, int base_position) {
        using QkvKernel = detail::FusedQkvRopeStoreKvKernel<SingleRow>;
        using GateUpKernel = detail::FusedGateUpSwigluKernel<SingleRow>;
        float* x = device<float>(x_offset_);
        float* norm = device<float>(norm_offset_);
        float* q = device<float>(q_offset_);
        float* attention = device<float>(attention_offset_);
        float* gate = device<float>(gate_offset_);
        const float theta_scale = std::pow(kRopeTheta, -2.0f / static_cast<float>(kHeadDim));
        for (int layer = 0; layer < kLayers; ++layer) {
            const Block& block = blocks_[static_cast<size_t>(layer)];
            const size_t layer_cache = static_cast<size_t>(layer) * 2 * max_ctx_ * kHidden;
            sycl::half* k_cache = device<sycl::half>(kv_offset_) + layer_cache;
            sycl::half* v_cache = k_cache + static_cast<size_t>(max_ctx_) * kHidden;
            rms_norm(x, block.attn_norm, norm, tokens);
            q_->submit([&](sycl::handler& handler) {
                sycl::local_accessor<float, 1> smem(sycl::range<1>(QkvKernel::kSlmFloats), handler);
                handler.parallel_for(column_range(tokens, 3 * kHidden),
                                     QkvKernel{halves(block.q), halves(block.k), halves(block.v), norm, q,
                                               k_cache, v_cache, tokens, base_position, theta_scale, smem});
            });
            q_->parallel_for(norm_range(tokens),
                             detail::CausalAttentionKernel{q, k_cache, v_cache, attention, base_position});
            launch_gemv<SingleRow>(block.o, attention, x, nullptr, x, tokens, kHidden, kHidden);
            rms_norm(x, block.ffn_norm, norm, tokens);
            q_->parallel_for(column_range(tokens, kFFN),
                             GateUpKernel{halves(block.gate), halves(block.up), norm, gate, tokens});
            launch_gemv<SingleRow>(block.down, gate, x, nullptr, x, tokens, kFFN, kHidden);
        }
    }

    void forward_chunk(int tokens, int base_position) {
        if (tokens == 1) forward_layers<true>(tokens, base_position);
        else forward_layers<false>(tokens, base_position);
    }

    void launch_head(int tokens) {
        const float* last = device<float>(x_offset_) + static_cast<size_t>(tokens - 1) * kHidden;
        rms_norm(last, output_norm_offset_, device<float>(norm_offset_), 1);
        gemv(head_code_offset_, device<float>(norm_offset_), device<float>(logits_offset_),
             nullptr, nullptr, 1, kHidden, kCodeVocab);
    }
};

}  // namespace b70::minicpmo_tts

#endif  // B70_MINICPMO_CPU_ONLY
