#pragma once
// arcane/voice/stt_whisper.hpp
// Clean-room Whisper speech-to-text on CPU (English-only and multilingual checkpoints, 80 or 128
// mel bins, F32 or F16 weights), plus a VAD-gated streaming front end.
// Zero third-party dependencies: C++20 STL + POSIX + local arcane/voice headers.
//
//   16 kHz mono PCM -> 30 s window -> Slaney log-mel [n_mels][3000]
//     -> 2 convs + pre-LN encoder layers [d_model][1500]
//     -> KV-cached greedy decoder (tied output embedding) -> GPT-2 byte decoding -> text
//
// The encoder keeps activations channel-major [C][T] and runs every dense product through the
// packed 4x24 microkernel of tts_kokoro.hpp (runtime AVX2+FMA dispatch, scalar fallback). All
// arithmetic and the KV cache are F32. Work is split so that results do not depend on the
// number of threads. The encoder always sees the full 30 s window the model was trained on.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "simd_avx2.hpp"
#include "tts_kokoro.hpp"
#include "vad_silero.hpp"
#include "weights.hpp"

namespace arcane::voice::stt {

namespace detail {

using tts::detail::Conv;
using tts::detail::kMR;
using tts::detail::kNR;
using tts::detail::Mat;
using tts::detail::ms_since;
using tts::detail::StridedConv;
using tts::detail::ThreadPool;
using weights::json_detail::JsonValue;

inline constexpr float kNegInf = -std::numeric_limits<float>::infinity();

inline JsonValue read_json(const std::string& path) {
    try {
        return tts::detail::read_json_file(path);
    } catch (const std::exception& e) {
        throw std::runtime_error("whisper: " + path + ": " + e.what());
    }
}

// Optional typed config key: absent returns nullptr. An explicit JSON null is a
// config error, never a silent request for the default or a fallback list.
inline const JsonValue* find(const JsonValue& obj, const std::string& key) {
    const auto it = obj.obj.find(key);
    if (it == obj.obj.end()) return nullptr;
    if (it->second.kind == JsonValue::Kind::Null) {
        throw std::invalid_argument("whisper: config key " + key + " must not be null");
    }
    return &it->second;
}

// Exact GELU, 0.5 x (1 + erf(x / sqrt 2)). Whisper does not use the tanh approximation.
inline void gelu(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] = 0.5f * x[i] * (1.0f + std::erff(x[i] * 0.7071067811865475244f));
}

inline void gelu(ThreadPool& pool, Mat& x) {
    pool.parallel_for(x.channels(), [&](size_t c) { gelu(x.row(c), x.length()); });
}

// Softmax down each of the first `cols` columns of a row-major [rows][stride] matrix.
inline void softmax_columns_scalar(float* a, size_t stride, size_t rows, size_t begin, size_t cols) {
    for (size_t t = begin; t < cols; ++t) {
        float peak = a[t], sum = 0.0f;
        for (size_t i = 1; i < rows; ++i) peak = std::max(peak, a[i * stride + t]);
        for (size_t i = 0; i < rows; ++i) sum += a[i * stride + t] = std::exp(a[i * stride + t] - peak);
        for (size_t i = 0; i < rows; ++i) a[i * stride + t] /= sum;
    }
}

#if ARCANE_VOICE_SIMD_X86
ARCANE_VOICE_TARGET_AVX2 inline void softmax_columns_avx2(float* a, size_t stride, size_t rows, size_t cols) {
    size_t t = 0;
    for (; t + 8 <= cols; t += 8) {
        __m256 peak = _mm256_loadu_ps(a + t), sum = _mm256_setzero_ps();
        for (size_t i = 1; i < rows; ++i) peak = _mm256_max_ps(peak, _mm256_loadu_ps(a + i * stride + t));
        for (size_t i = 0; i < rows; ++i) {
            float* p = a + i * stride + t;
            const __m256 e = simd::simd_detail::exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(p), peak));
            _mm256_storeu_ps(p, e);
            sum = _mm256_add_ps(sum, e);
        }
        const __m256 inv = _mm256_div_ps(_mm256_set1_ps(1.0f), sum);
        for (size_t i = 0; i < rows; ++i) {
            float* p = a + i * stride + t;
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), inv));
        }
    }
    softmax_columns_scalar(a, stride, rows, t, cols);
}
#endif

inline void softmax_columns(float* a, size_t stride, size_t rows, size_t cols) {
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) { softmax_columns_avx2(a, stride, rows, cols); return; }
#endif
    softmax_columns_scalar(a, stride, rows, 0, cols);
}

inline void softmax(float* x, size_t n) {
    float peak = x[0];
    for (size_t i = 1; i < n; ++i) peak = std::max(peak, x[i]);
    for (size_t i = 0; i < n; ++i) x[i] -= peak;
    tts::detail::vexp(x, x, n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]);
    const float inv = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < n; ++i) x[i] *= inv;
}

// Softmax probability of `id` among all of `logits` (-inf entries count as masked). `scratch` is
// overwritten. Returns -1 if the scores are not usable numbers.
inline double softmax_prob(const std::vector<float>& logits, size_t id, std::vector<float>& scratch) {
    if (id >= logits.size()) return -1.0;
    const float peak = *std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(peak)) return -1.0;
    scratch.resize(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) scratch[i] = logits[i] - peak;
    const double want = std::exp(static_cast<double>(scratch[id]));
    tts::detail::vexp(scratch.data(), scratch.data(), scratch.size());
    double sum = 0.0;
    for (float v : scratch) sum += static_cast<double>(v);
    const double p = want / sum;
    return std::isfinite(p) ? std::min(p, 1.0) : -1.0;
}

// IEEE 754 binary16 -> binary32. Every binary16 value is exactly representable, so this is
// lossless; only integer operations are used, independent of rounding mode and F16C support.
inline float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    if (exp == 0x1Fu) return std::bit_cast<float>(sign | 0x7F800000u | (man << 13)); // Inf / NaN
    if (exp != 0) return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (man << 13));
    if (man == 0) return std::bit_cast<float>(sign); // +-0
    uint32_t e = 113;                                // subnormal: normalize the mantissa
    while ((man & 0x400u) == 0) {
        man <<= 1;
        --e;
    }
    return std::bit_cast<float>(sign | (e << 23) | ((man & 0x3FFu) << 13));
}

// Row-major dense layer for one vector at a time (the decoder's shape).
struct Dense {
    std::vector<float> w, b;
    size_t in = 0, out = 0;

    void operator()(ThreadPool& pool, const float* x, float* y) const {
        constexpr size_t kRows = 128;
        pool.parallel_for((out + kRows - 1) / kRows, [&](size_t job) {
            const size_t r0 = job * kRows, n = std::min(kRows, out - r0);
            simd::gemv_f32(w.data() + r0 * in, x, y + r0, n, in);
            if (!b.empty()) for (size_t r = r0; r < r0 + n; ++r) y[r] += b[r];
        });
    }
};

struct Norm {
    std::vector<float> w, b;
};

} // namespace detail

// ---------------------------------------------------------------------------
// Log-mel front end (n_fft 400, hop 160, Slaney filters), as used to train Whisper.
// ---------------------------------------------------------------------------
class LogMel {
public:
    static constexpr size_t kSampleRate = 16000;
    static constexpr size_t kFft = 400;
    static constexpr size_t kHop = 160;
    static constexpr size_t kBins = kFft / 2 + 1;

    static double hz_to_mel(double f) {
        return f >= 1000.0 ? 15.0 + std::log(f / 1000.0) * (27.0 / std::log(6.4)) : 3.0 * f / 200.0;
    }
    static double mel_to_hz(double m) {
        return m >= 15.0 ? 1000.0 * std::exp((std::log(6.4) / 27.0) * (m - 15.0)) : 200.0 * m / 3.0;
    }

    // Area-normalized triangles on the Slaney mel scale, row-major [n_mels][201].
    static std::vector<float> slaney_filters(size_t n_mels) {
        if (n_mels == 0 || n_mels > std::numeric_limits<size_t>::max() / kBins) {
            throw std::invalid_argument("whisper: n_mels out of range");
        }
        constexpr double kNyquist = kSampleRate / 2.0;
        std::vector<double> hz(n_mels + 2);
        for (size_t i = 0; i < hz.size(); ++i) {
            hz[i] = mel_to_hz(hz_to_mel(kNyquist) * static_cast<double>(i) / static_cast<double>(n_mels + 1));
        }
        std::vector<float> fb(n_mels * kBins);
        for (size_t m = 0; m < n_mels; ++m) {
            const double enorm = 2.0 / (hz[m + 2] - hz[m]);
            for (size_t k = 0; k < kBins; ++k) {
                const double f = static_cast<double>(k) * kNyquist / static_cast<double>(kBins - 1);
                const double up = (f - hz[m]) / (hz[m + 1] - hz[m]);
                const double down = (hz[m + 2] - f) / (hz[m + 2] - hz[m + 1]);
                fb[m * kBins + k] = static_cast<float>(std::max(0.0, std::min(up, down)) * enorm);
            }
        }
        return fb;
    }

    explicit LogMel(size_t n_mels = 80)
        : n_mels_(n_mels), filters_(slaney_filters(n_mels)), support_(n_mels), dft_(2 * kBins * kFft) {
        for (size_t m = 0; m < n_mels_; ++m) {
            size_t lo = 0, hi = kBins;
            while (lo < kBins && filters_[m * kBins + lo] == 0.0f) ++lo;
            while (hi > lo && filters_[m * kBins + hi - 1] == 0.0f) --hi;
            support_[m] = {lo, hi};
        }
        // Real-input DFT rows with the periodic Hann window folded in.
        constexpr double kTau = 2.0 * tts::detail::kPi;
        for (size_t n = 0; n < kFft; ++n) {
            const double win = 0.5 - 0.5 * std::cos(kTau * static_cast<double>(n) / kFft);
            for (size_t k = 0; k < kBins; ++k) {
                const double a = kTau * static_cast<double>(k * n % kFft) / kFft;
                dft_[k * kFft + n] = static_cast<float>(win * std::cos(a));
                dft_[(kBins + k) * kFft + n] = static_cast<float>(win * std::sin(a));
            }
        }
    }

    size_t n_mels() const noexcept { return n_mels_; }
    const std::vector<float>& filters() const noexcept { return filters_; }

    // Normalized log-mel [n_mels][frames] of `n` samples, right-padded with zeros or truncated
    // to frames * 160. Reflect-pads 200 samples per side; the extra final frame is dropped.
    detail::Mat operator()(detail::ThreadPool& pool, const float* pcm, size_t n, size_t frames) const {
        constexpr size_t kPad = kFft / 2;
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        if (pcm == nullptr && n > 0) throw std::invalid_argument("whisper: null pcm with n > 0");
        if (frames > kMax / kHop) throw std::invalid_argument("whisper: log-mel frame count overflow");
        const size_t len = frames * kHop;
        if (len <= kPad || len > kMax - 2 * kPad) {
            throw std::invalid_argument("whisper: log-mel window size out of range");
        }
        const size_t used = std::min(n, len);
        for (size_t i = 0; i < used; ++i) {
            if (!std::isfinite(pcm[i])) throw std::invalid_argument("whisper: non-finite PCM sample");
        }
        std::vector<float> x(len + 2 * kPad, 0.0f);
        if (used > 0) std::copy_n(pcm, used, x.data() + kPad);
        for (size_t i = 0; i < kPad; ++i) {
            x[i] = x[2 * kPad - i];
            x[kPad + len + i] = x[kPad + len - 2 - i];
        }
        detail::Mat out(n_mels_, frames);
        constexpr size_t kChunk = 48;
        const size_t jobs = (frames + kChunk - 1) / kChunk;
        std::vector<float> peak(jobs, -10.0f); // log10(1e-10), the floor
        pool.parallel_for(jobs, [&](size_t job) {
            float spec[2 * kBins], power[kBins];
            for (size_t t = job * kChunk; t < std::min(frames, (job + 1) * kChunk); ++t) {
                const float* frame = x.data() + t * kHop;
                if (std::all_of(frame, frame + kFft, [](float v) { return v == 0.0f; })) {
                    for (size_t m = 0; m < n_mels_; ++m) out.row(m)[t] = -10.0f;
                    continue;
                }
                simd::gemv_f32(dft_.data(), frame, spec, 2 * kBins, kFft);
                for (size_t k = 0; k < kBins; ++k) {
                    power[k] = spec[k] * spec[k] + spec[kBins + k] * spec[kBins + k];
                    if (!std::isfinite(power[k])) throw std::runtime_error("whisper: non-finite log-mel power");
                }
                for (size_t m = 0; m < n_mels_; ++m) {
                    const auto [lo, hi] = support_[m];
                    const float e = simd::dot_f32(filters_.data() + m * kBins + lo, power + lo, hi - lo);
                    const float v = std::log10(std::max(e, 1e-10f));
                    if (!std::isfinite(e) || !std::isfinite(v)) {
                        throw std::runtime_error("whisper: non-finite log-mel value");
                    }
                    out.row(m)[t] = v;
                    peak[job] = std::max(peak[job], v);
                }
            }
        });
        const float floor = *std::max_element(peak.begin(), peak.end()) - 8.0f;
        pool.parallel_for(n_mels_, [&](size_t m) {
            float* r = out.row(m);
            for (size_t t = 0; t < frames; ++t) r[t] = (std::max(r[t], floor) + 4.0f) / 4.0f;
        });
        return out;
    }

private:
    size_t n_mels_;
    std::vector<float> filters_;
    std::vector<std::pair<size_t, size_t>> support_; // non-zero bin range of each filter
    std::vector<float> dft_;                         // [cos rows | sin rows][400]
};

// ---------------------------------------------------------------------------
// Languages, in the order of Whisper's own language tokens.
// ---------------------------------------------------------------------------
struct WhisperLanguage {
    std::string_view code, name;
};

inline constexpr std::array<WhisperLanguage, 100> kWhisperLanguages = {{
    {"en", "english"}, {"zh", "chinese"}, {"de", "german"}, {"es", "spanish"}, {"ru", "russian"},
    {"ko", "korean"}, {"fr", "french"}, {"ja", "japanese"}, {"pt", "portuguese"}, {"tr", "turkish"},
    {"pl", "polish"}, {"ca", "catalan"}, {"nl", "dutch"}, {"ar", "arabic"}, {"sv", "swedish"},
    {"it", "italian"}, {"id", "indonesian"}, {"hi", "hindi"}, {"fi", "finnish"}, {"vi", "vietnamese"},
    {"he", "hebrew"}, {"uk", "ukrainian"}, {"el", "greek"}, {"ms", "malay"}, {"cs", "czech"},
    {"ro", "romanian"}, {"da", "danish"}, {"hu", "hungarian"}, {"ta", "tamil"}, {"no", "norwegian"},
    {"th", "thai"}, {"ur", "urdu"}, {"hr", "croatian"}, {"bg", "bulgarian"}, {"lt", "lithuanian"},
    {"la", "latin"}, {"mi", "maori"}, {"ml", "malayalam"}, {"cy", "welsh"}, {"sk", "slovak"},
    {"te", "telugu"}, {"fa", "persian"}, {"lv", "latvian"}, {"bn", "bengali"}, {"sr", "serbian"},
    {"az", "azerbaijani"}, {"sl", "slovenian"}, {"kn", "kannada"}, {"et", "estonian"}, {"mk", "macedonian"},
    {"br", "breton"}, {"eu", "basque"}, {"is", "icelandic"}, {"hy", "armenian"}, {"ne", "nepali"},
    {"mn", "mongolian"}, {"bs", "bosnian"}, {"kk", "kazakh"}, {"sq", "albanian"}, {"sw", "swahili"},
    {"gl", "galician"}, {"mr", "marathi"}, {"pa", "punjabi"}, {"si", "sinhala"}, {"km", "khmer"},
    {"sn", "shona"}, {"yo", "yoruba"}, {"so", "somali"}, {"af", "afrikaans"}, {"oc", "occitan"},
    {"ka", "georgian"}, {"be", "belarusian"}, {"tg", "tajik"}, {"sd", "sindhi"}, {"gu", "gujarati"},
    {"am", "amharic"}, {"yi", "yiddish"}, {"lo", "lao"}, {"uz", "uzbek"}, {"fo", "faroese"},
    {"ht", "haitian creole"}, {"ps", "pashto"}, {"tk", "turkmen"}, {"nn", "nynorsk"}, {"mt", "maltese"},
    {"sa", "sanskrit"}, {"lb", "luxembourgish"}, {"my", "myanmar"}, {"bo", "tibetan"}, {"tl", "tagalog"},
    {"mg", "malagasy"}, {"as", "assamese"}, {"tt", "tatar"}, {"haw", "hawaiian"}, {"ln", "lingala"},
    {"ha", "hausa"}, {"ba", "bashkir"}, {"jw", "javanese"}, {"su", "sundanese"}, {"yue", "cantonese"},
}};

// Other accepted English names, and codes that checkpoints spell in two ways.
inline constexpr std::array<WhisperLanguage, 20> kWhisperLanguageAliases = {{
    {"zh", "mandarin"}, {"my", "burmese"}, {"ca", "valencian"}, {"nl", "flemish"}, {"ht", "haitian"},
    {"lb", "letzeburgesch"}, {"ps", "pushto"}, {"pa", "panjabi"}, {"ro", "moldavian"}, {"ro", "moldovan"},
    {"si", "sinhalese"}, {"es", "castilian"}, {"fa", "farsi"}, {"tl", "filipino"},
    {"he", "iw"}, {"iw", "he"}, {"iw", "hebrew"}, {"jw", "jv"}, {"jv", "jw"}, {"jv", "javanese"},
}};

// ---------------------------------------------------------------------------
// GPT-2 byte-level detokenizer.
// ---------------------------------------------------------------------------
class WhisperTokenizer {
public:
    // Token ids of the English-only checkpoints. Multilingual ones shift them; see WhisperConfig.
    static constexpr int kEot = 50256;
    static constexpr int kTimestampBegin = 50363; // <|0.00|>
    static constexpr int kTimestampEnd = 51863;   // <|30.00|>

    WhisperTokenizer() = default;

    // vocab: the parsed vocab.json object. Ids below `eot` must be present exactly once.
    // allow_empty: accept a last text token (id eot - 1) without bytes. Multilingual checkpoints
    // have one at id 50256; anywhere else an empty token is an error.
    explicit WhisperTokenizer(const weights::json_detail::JsonValue& vocab, int eot = kEot, bool allow_empty = false) {
        if (vocab.kind != weights::json_detail::JsonValue::Kind::Object || eot <= 0) {
            throw std::invalid_argument("whisper: vocab.json must be an object");
        }
        const auto u2b = unicode_to_byte();
        bytes_.resize(static_cast<size_t>(eot));
        std::vector<bool> seen(bytes_.size(), false);
        size_t bound = 0;
        for (const auto& [key, value] : vocab.obj) {
            const uint64_t id = value.as_u64();
            if (id >= bytes_.size()) continue; // special tokens carry no text
            std::string piece;
            for (size_t i = 0; i < key.size();) {
                uint32_t cp = 0;
                const size_t len = next_codepoint(key, i, cp);
                const auto it = len ? u2b.find(cp) : u2b.end();
                if (it == u2b.end()) throw std::invalid_argument("whisper: vocab entry is not byte-encoded: " + key);
                piece.push_back(static_cast<char>(it->second));
                i += len;
            }
            if ((piece.empty() && !(allow_empty && id + 1 == bytes_.size())) || seen[id]) {
                throw std::invalid_argument("whisper: empty or duplicate vocab id " + std::to_string(id));
            }
            seen[id] = true;
            bytes_[id] = std::move(piece);
            ++bound;
        }
        if (bound != bytes_.size()) throw std::invalid_argument("whisper: vocab.json does not cover every text token");
    }

    static WhisperTokenizer from_file(const std::string& path, int eot = kEot, bool allow_empty = false) {
        return WhisperTokenizer(detail::read_json(path), eot, allow_empty);
    }

    size_t text_tokens() const noexcept { return bytes_.size(); }

    // Concatenated bytes of the text tokens; specials (id >= eot) are skipped.
    std::string decode_bytes(const std::vector<int>& ids) const {
        std::string out;
        for (int id : ids) {
            if (id < 0) throw std::invalid_argument("whisper: negative token id");
            if (static_cast<size_t>(id) < bytes_.size()) out += bytes_[static_cast<size_t>(id)];
        }
        return out;
    }

    std::string decode(const std::vector<int>& ids) const { return trim(sanitize_utf8(decode_bytes(ids))); }

    static bool is_timestamp(int id) noexcept { return id >= kTimestampBegin && id <= kTimestampEnd; }
    static int timestamp_ms(int id) {
        if (!is_timestamp(id)) throw std::invalid_argument("whisper: not a timestamp token");
        return (id - kTimestampBegin) * 20;
    }

    // Each maximal ill-formed subsequence becomes one U+FFFD (the usual "replace" policy).
    static std::string sanitize_utf8(std::string_view s) {
        std::string out;
        for (size_t i = 0; i < s.size();) {
            uint32_t cp = 0;
            const size_t len = next_codepoint(s, i, cp);
            if (len) {
                out.append(s.substr(i, len));
                i += len;
                continue;
            }
            out += "\xEF\xBF\xBD";
            i += ill_formed_length(s, i);
        }
        return out;
    }

    static std::string trim(std::string_view s) {
        constexpr std::string_view kSpace = " \t\n\r\f\v";
        const size_t b = s.find_first_not_of(kSpace);
        if (b == std::string_view::npos) return {};
        return std::string(s.substr(b, s.find_last_not_of(kSpace) - b + 1));
    }

    // Inverse of GPT-2's bytes_to_unicode(): printable Latin-1 maps to itself, the other
    // bytes were assigned U+0100, U+0101, ... in ascending order.
    static std::unordered_map<uint32_t, uint8_t> unicode_to_byte() {
        std::unordered_map<uint32_t, uint8_t> m;
        uint32_t next = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
            m.emplace(direct ? b : next++, static_cast<uint8_t>(b));
        }
        return m;
    }

private:
    // Sequence length promised by lead byte s[i] and the allowed range of the second byte.
    static size_t lead_info(uint8_t b, uint8_t& lo, uint8_t& hi) {
        lo = 0x80;
        hi = 0xBF;
        if (b < 0x80) return 1;
        if (b >= 0xC2 && b <= 0xDF) return 2;
        if (b >= 0xE0 && b <= 0xEF) {
            if (b == 0xE0) lo = 0xA0;
            if (b == 0xED) hi = 0x9F; // no surrogates
            return 3;
        }
        if (b >= 0xF0 && b <= 0xF4) {
            if (b == 0xF0) lo = 0x90;
            if (b == 0xF4) hi = 0x8F;
            return 4;
        }
        return 0;
    }

    // Number of valid bytes at s[i], up to the promised length.
    static size_t valid_prefix(std::string_view s, size_t i, size_t& want) {
        uint8_t lo = 0, hi = 0;
        want = lead_info(static_cast<uint8_t>(s[i]), lo, hi);
        size_t n = 1;
        for (; n < want && i + n < s.size(); ++n) {
            const uint8_t c = static_cast<uint8_t>(s[i + n]);
            if (c < lo || c > hi) break;
            lo = 0x80;
            hi = 0xBF;
        }
        return n;
    }

    // Decodes one code point; returns its byte length, or 0 if ill-formed.
    static size_t next_codepoint(std::string_view s, size_t i, uint32_t& cp) {
        size_t want = 0;
        const size_t n = valid_prefix(s, i, want);
        if (want == 0 || n != want) return 0;
        const uint8_t lead = static_cast<uint8_t>(s[i]);
        cp = n == 1 ? lead : lead & (0x7Fu >> n);
        for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3Fu);
        return n;
    }

    static size_t ill_formed_length(std::string_view s, size_t i) {
        size_t want = 0;
        return valid_prefix(s, i, want);
    }

    std::vector<std::string> bytes_;
};

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
struct WhisperConfig {
    size_t d_model = 384, heads = 6, ffn = 1536;
    size_t encoder_layers = 4, decoder_layers = 4;
    size_t n_mels = 80, source_positions = 1500, target_positions = 448, vocab = 51864;
    int sot = 50257, eot = 50256, no_timestamps = 50362;
    size_t max_initial_timestamp_index = 50;
    std::vector<int> suppress, begin_suppress;

    bool multilingual = false;
    int transcribe = -1, translate = -1; // task tokens, multilingual only; translate may be absent (-1)
    int no_speech = -1;                  // <|nospeech|> / <|nocaptions|>; -1 = unknown, no-speech gate off
    std::map<std::string, int> languages; // code -> token id, multilingual only

    // Canonical code for a language given as "", "auto", a code ("fr") or an English name
    // ("French"), in any case. Returns "" for automatic detection, "en" for an English-only
    // checkpoint. The message never repeats the input, which may be arbitrary bytes.
    std::string resolve_language(std::string_view language) const {
        std::string l(language);
        for (char& ch : l) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        const bool automatic = l.empty() || l == "auto";
        if (!multilingual) {
            if (automatic || l == "en" || l == "english") return "en";
            throw std::invalid_argument("language must be '', 'auto', 'en' or 'english' for an English-only model");
        }
        if (automatic) return {};
        if (languages.count(l)) return l;
        const auto by_name = [&](const auto& table) {
            for (const auto& [code, name] : table) {
                if (name == l && languages.count(std::string(code))) return std::string(code);
            }
            return std::string();
        };
        std::string code = by_name(kWhisperLanguages);
        if (code.empty()) code = by_name(kWhisperLanguageAliases);
        if (code.empty()) {
            throw std::invalid_argument("unknown language: use 'auto', a supported ISO 639 code or an English language name");
        }
        return code;
    }

    // True for "translate". Throws on unknown tasks and on tasks the checkpoint cannot do.
    bool resolve_task(std::string_view task) const {
        if (task == "transcribe") return false;
        if (task != "translate") throw std::invalid_argument("task must be 'transcribe' or 'translate'");
        if (!multilingual || translate < 0) throw std::invalid_argument("task 'translate' needs a multilingual model");
        return true;
    }

    // Decoder prompt. language and task are ignored by English-only checkpoints.
    std::vector<int> prompt(std::string_view language_code, bool to_english, bool timestamps) const {
        std::vector<int> ids = {sot};
        if (multilingual) {
            const auto it = languages.find(std::string(language_code));
            if (it == languages.end()) throw std::invalid_argument("whisper: prompt needs a known language code");
            ids.push_back(it->second);
            ids.push_back(to_english ? translate : transcribe);
        }
        if (!timestamps) ids.push_back(no_timestamps);
        return ids;
    }

    // Most likely language given the scores after <|startoftranscript|>, and its probability
    // among the language tokens.
    std::pair<std::string, float> detect_language(const std::vector<float>& logits) const {
        const std::string* best = nullptr;
        float peak = detail::kNegInf;
        for (const auto& [code, id] : languages) {
            if (static_cast<size_t>(id) >= logits.size()) throw std::invalid_argument("whisper: too few scores to detect the language");
            const float v = logits[static_cast<size_t>(id)];
            if (!best || v > peak) {
                best = &code;
                peak = v;
            }
        }
        if (!best || !std::isfinite(peak)) throw std::runtime_error("whisper: no finite language score");
        double sum = 0.0;
        for (const auto& [code, id] : languages) sum += std::exp(static_cast<double>(logits[static_cast<size_t>(id)] - peak));
        if (!std::isfinite(sum)) throw std::runtime_error("whisper: non-finite language score");
        return {*best, static_cast<float>(1.0 / sum)};
    }

    size_t head_dim() const noexcept { return d_model / heads; }
    size_t mel_frames() const noexcept { return 2 * source_positions; }

    // config.json holds the geometry; generation_config.json (if present) takes precedence
    // for the token suppression lists. An existing generation_config.json must be readable.
    // Each special token comes from the first source that has it: generation_config.json,
    // added_tokens.json, tokenizer.json, then (standard vocabulary sizes only) Whisper's fixed
    // layout.
    static WhisperConfig load(const std::string& dir) {
        const auto cfg = detail::read_json(dir + "/config.json");
        weights::json_detail::JsonValue gen;
        const bool has_gen = read_optional(dir, "generation_config.json", gen);

        const auto size = [&](const char* key) {
            const uint64_t v = cfg.at(key).as_u64();
            if (v == 0 || v > (1u << 20)) throw std::invalid_argument(std::string("whisper: config value out of range: ") + key);
            return static_cast<size_t>(v);
        };
        WhisperConfig c;
        c.d_model = size("d_model");
        c.heads = size("encoder_attention_heads");
        c.ffn = size("encoder_ffn_dim");
        c.encoder_layers = size("encoder_layers");
        c.decoder_layers = size("decoder_layers");
        c.n_mels = size("num_mel_bins");
        c.source_positions = size("max_source_positions");
        c.target_positions = size("max_target_positions");
        c.vocab = size("vocab_size");
        if (size("decoder_attention_heads") != c.heads || size("decoder_ffn_dim") != c.ffn || c.d_model % c.heads != 0) {
            throw std::invalid_argument("whisper: unsupported attention or ffn geometry");
        }
        if (cfg.at("activation_function").as_string() != "gelu") {
            throw std::invalid_argument("whisper: only the exact gelu activation is supported");
        }
        if (const auto* v = detail::find(cfg, "scale_embedding"); v) {
            if (v->kind != weights::json_detail::JsonValue::Kind::Bool) {
                throw std::invalid_argument("whisper: scale_embedding must be a boolean");
            }
            if (v->b) throw std::invalid_argument("whisper: scale_embedding is not supported");
        }
        std::optional<bool> declared; // generation_config.json wins over config.json
        const weights::json_detail::JsonValue* const bool_objs[] = {&gen, &cfg};
        for (const auto* obj : bool_objs) {
            if (const auto* v = detail::find(*obj, "is_multilingual"); v) {
                if (v->kind != weights::json_detail::JsonValue::Kind::Bool) {
                    throw std::invalid_argument("whisper: is_multilingual must be a boolean");
                }
                if (!declared) declared = v->b;
            }
        }
        const bool standard = c.vocab == kVocabV2 || c.vocab == kVocabV3;
        c.multilingual = declared.value_or(standard || (has_gen && gen.obj.count("lang_to_id") != 0));
        const auto token = [&](const weights::json_detail::JsonValue& v) {
            const uint64_t id = v.as_u64();
            if (id >= c.vocab) throw std::invalid_argument("whisper: token id outside the vocabulary");
            return static_cast<int>(id);
        };
        const auto required = [&](const char* key) {
            const auto* v = detail::find(cfg, key);
            if (!v) v = detail::find(gen, key);
            return token(v ? *v : cfg.at(key)); // at() reports the missing key
        };
        c.sot = required("decoder_start_token_id");
        c.eot = required("eos_token_id");
        c.load_special_tokens(dir, gen, standard, token);
        if (static_cast<size_t>(c.no_timestamps) >= c.vocab) throw std::invalid_argument("whisper: bad no-timestamps id");
        if (const auto* v = detail::find(gen, "max_initial_timestamp_index"); v) {
            const uint64_t idx = v->as_u64();
            if (idx > (1u << 20)) throw std::invalid_argument("whisper: max_initial_timestamp_index out of range");
            c.max_initial_timestamp_index = static_cast<size_t>(idx);
        }
        const auto list = [&](const char* key) {
            const auto* v = detail::find(gen, key);
            if (!v) v = detail::find(cfg, key);
            std::vector<int> ids;
            if (v) {
                if (v->kind != weights::json_detail::JsonValue::Kind::Array) {
                    throw std::invalid_argument(std::string("whisper: expected array for ") + key);
                }
                for (const auto& e : v->arr) ids.push_back(token(e));
            }
            return ids;
        };
        c.suppress = list("suppress_tokens");
        c.begin_suppress = list("begin_suppress_tokens");
        return c;
    }

private:
    static constexpr size_t kVocabV2 = 51865; // multilingual tiny ... large-v2: 99 languages
    static constexpr size_t kVocabV3 = 51866; // large-v3 and large-v3-turbo: 100 languages

    // Parses dir/name if it exists. Anything but a readable JSON object is an error, including a
    // dangling symlink: a broken file must not look like an absent one.
    static bool read_optional(const std::string& dir, const std::string& name, weights::json_detail::JsonValue& out) {
        const std::string path = dir + "/" + name;
        std::error_code ec;
        const auto status = std::filesystem::symlink_status(path, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) throw std::runtime_error("whisper: cannot stat " + path);
        if (!std::filesystem::exists(status)) return false;
        ec.clear();
        if (!std::filesystem::is_regular_file(path, ec) || ec) {
            throw std::runtime_error("whisper: " + name + " is not a regular file");
        }
        out = detail::read_json(path);
        if (out.kind != weights::json_detail::JsonValue::Kind::Object) {
            throw std::invalid_argument("whisper: " + name + " must be a JSON object");
        }
        return true;
    }

    // "<|fr|>" -> "fr" for two- and three-letter codes, otherwise "".
    static std::string language_of(const std::string& t) {
        if (t.size() < 6 || t.size() > 7 || !t.starts_with("<|") || !t.ends_with("|>")) return {};
        std::string code = t.substr(2, t.size() - 4);
        for (char ch : code) if (ch < 'a' || ch > 'z') return {};
        return code;
    }

    // The same for codes Whisper defines, in either spelling. Without lang_to_id the name is the only
    // evidence, and <|sot|>, <|eot|>, <|pad|> or <|unk|> are shaped like language tokens too.
    static std::string known_language_of(const std::string& t) {
        std::string code = language_of(t);
        const auto has = [&](const auto& table) {
            return std::any_of(table.begin(), table.end(), [&](const WhisperLanguage& l) { return l.code == code; });
        };
        if (!has(kWhisperLanguages) && !has(kWhisperLanguageAliases)) code.clear();
        return code;
    }

    template <class TokenFn>
    void load_special_tokens(const std::string& dir, const weights::json_detail::JsonValue& gen, bool standard,
                             const TokenFn& token) {
        using Json = weights::json_detail::JsonValue;
        // Every <|...|> token by name, from added_tokens.json and then tokenizer.json. A file
        // listing them must agree with the vocabulary size.
        std::array<std::unordered_map<std::string, int>, 2> named;
        const auto add_named = [&](size_t source, const std::string& name, const Json& id) {
            if (name.starts_with("<|") && name.ends_with("|>")) named[source].emplace(name, token(id));
        };
        const auto lookup = [&](std::initializer_list<const char*> names, int fallback) {
            for (const auto& source : named) {
                for (const char* n : names) if (const auto it = source.find(n); it != source.end()) return it->second;
            }
            return fallback;
        };
        const Json* const gen_no_timestamps = detail::find(gen, "no_timestamps_token_id");
        const Json* const gen_languages = detail::find(gen, "lang_to_id");
        const Json* const gen_tasks = multilingual ? detail::find(gen, "task_to_id") : nullptr;
        if (gen_tasks && gen_tasks->kind != Json::Kind::Object) throw std::invalid_argument("whisper: task_to_id must be an object");
        const auto gen_task = [&](const char* task) { return gen_tasks ? detail::find(*gen_tasks, task) : nullptr; };

        Json file;
        if (read_optional(dir, "added_tokens.json", file)) {
            for (const auto& [name, id] : file.obj) add_named(0, name, id);
        }
        const size_t language_count = vocab == kVocabV2 ? 99 : 100;
        const auto languages_missing = [&] {
            return static_cast<size_t>(std::count_if(named[0].begin(), named[0].end(), [](const auto& kv) {
                       return !known_language_of(kv.first).empty();
                   })) < language_count;
        };
        // tokenizer.json is megabytes of BPE merges; only open it if any token is still missing.
        const bool incomplete =
            lookup({"<|nospeech|>", "<|nocaptions|>"}, -1) < 0 ||
            (multilingual && ((!gen_no_timestamps && lookup({"<|notimestamps|>"}, -1) < 0) ||
                              (!gen_task("transcribe") && lookup({"<|transcribe|>"}, -1) < 0) ||
                              (!gen_task("translate") && lookup({"<|translate|>"}, -1) < 0) ||
                              (!gen_languages && languages_missing())));
        if (incomplete && read_optional(dir, "tokenizer.json", file)) {
            if (const auto* list = detail::find(file, "added_tokens")) {
                if (list->kind != Json::Kind::Array) throw std::invalid_argument("whisper: tokenizer.json added_tokens must be an array");
                for (const Json& t : list->arr) {
                    if (t.kind != Json::Kind::Object) throw std::invalid_argument("whisper: tokenizer.json added token must be an object");
                    add_named(1, t.at("content").as_string(), t.at("id"));
                }
            }
        }
        // The fixed layout ends ... <|translate|> <|transcribe|> <|startoflm|> <|startofprev|>
        // <|nospeech|> <|notimestamps|> and then 1501 timestamps.
        const int fixed = multilingual && standard ? static_cast<int>(vocab) - 1502 : -1;
        if (gen_no_timestamps) no_timestamps = token(*gen_no_timestamps);
        else if (multilingual) no_timestamps = lookup({"<|notimestamps|>"}, fixed);
        no_speech = lookup({"<|nospeech|>", "<|nocaptions|>"}, fixed < 0 ? -1 : fixed - 1);
        if (!multilingual) return;
        if (no_timestamps < 0) throw std::invalid_argument("whisper: multilingual checkpoint without a no-timestamps token");

        transcribe = lookup({"<|transcribe|>"}, fixed < 0 ? -1 : fixed - 4);
        translate = lookup({"<|translate|>"}, fixed < 0 ? -1 : fixed - 5);
        if (const Json* t = gen_task("transcribe")) transcribe = token(*t);
        if (const Json* t = gen_task("translate")) translate = token(*t);
        if (transcribe < 0) throw std::invalid_argument("whisper: multilingual checkpoint without a transcribe token");

        if (gen_languages) {
            if (gen_languages->kind != Json::Kind::Object) throw std::invalid_argument("whisper: lang_to_id must be an object");
            for (const auto& [name, id] : gen_languages->obj) {
                const std::string code = language_of(name);
                if (code.empty()) throw std::invalid_argument("whisper: bad lang_to_id key");
                languages[code] = token(id);
            }
        } else {
            for (const auto& source : named) {
                for (const auto& [name, id] : source) {
                    if (const std::string code = known_language_of(name); !code.empty()) languages.emplace(code, id);
                }
            }
            if (languages.empty() && standard) {
                for (size_t i = 0; i < language_count; ++i) {
                    languages[std::string(kWhisperLanguages[i].code)] = sot + 1 + static_cast<int>(i);
                }
            }
        }
        if (languages.empty()) throw std::invalid_argument("whisper: multilingual checkpoint without language tokens");

        // All special tokens are distinct and lie between the text and the timestamps.
        std::unordered_set<int> used;
        const auto check = [&](int id, const char* what) {
            if (id <= eot || id > no_timestamps || !used.insert(id).second) {
                throw std::invalid_argument(std::string("whisper: conflicting or misplaced special token: ") + what);
            }
        };
        check(sot, "start of transcript");
        check(no_timestamps, "no-timestamps");
        check(transcribe, "transcribe");
        if (translate >= 0) check(translate, "translate");
        if (no_speech >= 0) check(no_speech, "no-speech");
        for (const auto& [code, id] : languages) check(id, code.c_str());
    }
};

// Encoder and decoder networks. All-or-nothing: the constructor binds every tensor of
// model.safetensors (F32 or F16, finite, exact shape, nothing left over) or throws. F16 weights
// are widened to F32 exactly.
class WhisperModel {
public:
    using Mat = detail::Mat;
    using ThreadPool = detail::ThreadPool;

    // Per-window decoder state: cross-attention keys/values and the growing self-attention cache.
    // Keys are [head][time][head_dim]; values are channel-major so both products are dot rows.
    // Bound to the WhisperModel that created it.
    struct DecoderState {
        struct Layer {
            std::vector<float> cross_k, self_k, self_v;
            Mat cross_v;
        };
        uint64_t owner_id = 0;
        std::vector<Layer> layers;
        size_t length = 0; // tokens consumed so far
    };

    WhisperModel(const std::string& dir, ThreadPool& pool) : cfg_(WhisperConfig::load(dir)), pool_(pool) {
        static std::atomic<uint64_t> next_id{1};
        owner_id_ = next_id.fetch_add(1, std::memory_order_relaxed);
        Loader b(dir + "/model.safetensors");
        const size_t d = cfg_.d_model;
        const std::string e = "model.encoder.", q = "model.decoder.";
        conv1_ = detail::Conv(b.get(e + "conv1.weight", {d, cfg_.n_mels, 3}).data(), b.get(e + "conv1.bias", {d}).data(),
                              d, cfg_.n_mels, 3, 1, 1);
        conv2_ = detail::StridedConv(b.get(e + "conv2.weight", {d, d, 3}).data(), b.get(e + "conv2.bias", {d}).data(),
                                     d, d, 3, 2, 1);
        enc_pos_ = b.get(e + "embed_positions.weight", {cfg_.source_positions, d});
        for (size_t i = 0; i < cfg_.encoder_layers; ++i) {
            const std::string p = e + "layers." + std::to_string(i) + ".";
            EncoderLayer l;
            l.attn_norm = norm(b, p + "self_attn_layer_norm", d);
            l.q = conv(b, p + "self_attn.q_proj", d, d);
            l.k = conv(b, p + "self_attn.k_proj", d, d, false);
            l.v = conv(b, p + "self_attn.v_proj", d, d);
            l.o = conv(b, p + "self_attn.out_proj", d, d);
            l.ffn_norm = norm(b, p + "final_layer_norm", d);
            l.fc1 = conv(b, p + "fc1", d, cfg_.ffn);
            l.fc2 = conv(b, p + "fc2", cfg_.ffn, d);
            enc_.push_back(std::move(l));
        }
        enc_norm_ = norm(b, e + "layer_norm", d);
        embed_ = b.get(q + "embed_tokens.weight", {cfg_.vocab, d}); // also the output projection
        dec_pos_ = b.get(q + "embed_positions.weight", {cfg_.target_positions, d});
        for (size_t i = 0; i < cfg_.decoder_layers; ++i) {
            const std::string p = q + "layers." + std::to_string(i) + ".";
            DecoderLayer l;
            l.self_norm = norm(b, p + "self_attn_layer_norm", d);
            l.q = dense(b, p + "self_attn.q_proj", d, d);
            l.k = dense(b, p + "self_attn.k_proj", d, d, false);
            l.v = dense(b, p + "self_attn.v_proj", d, d);
            l.o = dense(b, p + "self_attn.out_proj", d, d);
            l.cross_norm = norm(b, p + "encoder_attn_layer_norm", d);
            l.cq = dense(b, p + "encoder_attn.q_proj", d, d);
            l.ck = conv(b, p + "encoder_attn.k_proj", d, d, false);
            l.cv = conv(b, p + "encoder_attn.v_proj", d, d);
            l.co = dense(b, p + "encoder_attn.out_proj", d, d);
            l.ffn_norm = norm(b, p + "final_layer_norm", d);
            l.fc1 = dense(b, p + "fc1", d, cfg_.ffn);
            l.fc2 = dense(b, p + "fc2", cfg_.ffn, d);
            dec_.push_back(std::move(l));
        }
        dec_norm_ = norm(b, q + "layer_norm", d);
        b.require_all_used();
        tensors_ = b.used.size();
        parameters_ = b.parameters;
    }

    WhisperModel(const WhisperModel&) = delete;
    WhisperModel& operator=(const WhisperModel&) = delete;

    const WhisperConfig& config() const noexcept { return cfg_; }
    size_t tensors() const noexcept { return tensors_; }
    size_t parameters() const noexcept { return parameters_; }

    // mel [n_mels][2 * source_positions] -> hidden states [d_model][source_positions].
    Mat encode(const Mat& mel) const {
        if (mel.channels() != cfg_.n_mels || mel.length() != cfg_.mel_frames()) {
            throw std::invalid_argument("whisper: log-mel shape mismatch");
        }
        const size_t d = cfg_.d_model, len = cfg_.source_positions;
        Mat c1 = conv1_(pool_, mel);
        detail::gelu(pool_, c1);
        Mat x = conv2_(pool_, c1);
        detail::gelu(pool_, x);
        pool_.parallel_for(d, [&](size_t c) {
            float* r = x.row(c);
            for (size_t t = 0; t < len; ++t) r[t] += enc_pos_[t * d + c];
        });
        Mat h(d, len), q(d, len), k(d, len), v(d, len), ctx(d, len), f(cfg_.ffn, len);
        for (const EncoderLayer& l : enc_) {
            normalize(x, h, l.attn_norm);
            l.q.apply(pool_, h, q);
            l.k.apply(pool_, h, k);
            l.v.apply(pool_, h, v);
            attention(q, k, v, ctx);
            l.o.apply(pool_, ctx, h);
            tts::detail::add_in_place(pool_, x, h);
            normalize(x, h, l.ffn_norm);
            l.fc1.apply(pool_, h, f);
            detail::gelu(pool_, f);
            l.fc2.apply(pool_, f, h);
            tts::detail::add_in_place(pool_, x, h);
        }
        normalize(x, h, enc_norm_);
        return h;
    }

    // Projects the encoder output to per-layer cross-attention keys and values.
    DecoderState start(const Mat& enc) const {
        const size_t d = cfg_.d_model, len = cfg_.source_positions, dh = cfg_.head_dim();
        if (enc.channels() != d || enc.length() != len) throw std::invalid_argument("whisper: encoder output shape mismatch");
        DecoderState st;
        st.owner_id = owner_id_;
        st.layers.resize(dec_.size());
        for (size_t i = 0; i < dec_.size(); ++i) {
            auto& s = st.layers[i];
            const Mat k = dec_[i].ck(pool_, enc);
            s.cross_v = dec_[i].cv(pool_, enc);
            s.cross_k.resize(d * len);
            pool_.parallel_for(cfg_.heads, [&](size_t h) {
                for (size_t c = 0; c < dh; ++c) {
                    const float* src = k.row(h * dh + c);
                    float* dst = s.cross_k.data() + h * len * dh + c;
                    for (size_t t = 0; t < len; ++t) dst[t * dh] = src[t];
                }
            });
            s.self_k.resize(d * cfg_.target_positions);
            s.self_v.resize(d * cfg_.target_positions);
        }
        validate_state(st);
        return st;
    }

    // Feeds one token. If `logits` is non-null it receives the scores of ids [0, rows).
    void step(DecoderState& st, int token, float* logits, size_t rows) const {
        validate_state(st);
        const size_t d = cfg_.d_model, cap = cfg_.target_positions, dh = cfg_.head_dim(), pos = st.length;
        if (token < 0 || static_cast<size_t>(token) >= cfg_.vocab) throw std::invalid_argument("whisper: token id out of range");
        if (pos >= cap) throw std::length_error("whisper: decoder context is full");
        if (rows > cfg_.vocab) throw std::invalid_argument("whisper: bad decoder call");
        std::vector<float> x(d), h(d), q(d), ctx(d), f(cfg_.ffn);
        for (size_t c = 0; c < d; ++c) x[c] = embed_[static_cast<size_t>(token) * d + c] + dec_pos_[pos * d + c];
        const auto add = [&] { for (size_t c = 0; c < d; ++c) x[c] += h[c]; };
        for (size_t i = 0; i < dec_.size(); ++i) {
            const DecoderLayer& l = dec_[i];
            auto& s = st.layers[i];
            normalize(x, h, l.self_norm);
            l.q(pool_, h.data(), q.data());
            l.k(pool_, h.data(), ctx.data());
            for (size_t c = 0; c < d; ++c) s.self_k[(c / dh) * cap * dh + pos * dh + c % dh] = ctx[c];
            l.v(pool_, h.data(), ctx.data());
            for (size_t c = 0; c < d; ++c) s.self_v[c * cap + pos] = ctx[c];
            attend(q.data(), s.self_k.data(), cap, s.self_v.data(), cap, pos + 1, ctx.data());
            l.o(pool_, ctx.data(), h.data());
            add();
            normalize(x, h, l.cross_norm);
            l.cq(pool_, h.data(), q.data());
            attend(q.data(), s.cross_k.data(), cfg_.source_positions, s.cross_v.row(0), s.cross_v.stride(),
                   cfg_.source_positions, ctx.data());
            l.co(pool_, ctx.data(), h.data());
            add();
            normalize(x, h, l.ffn_norm);
            l.fc1(pool_, h.data(), f.data());
            detail::gelu(f.data(), f.size());
            l.fc2(pool_, f.data(), h.data());
            add();
        }
        ++st.length;
        if (!logits) return;
        normalize(x, h, dec_norm_);
        constexpr size_t kRows = 512;
        pool_.parallel_for((rows + kRows - 1) / kRows, [&](size_t job) {
            const size_t r0 = job * kRows;
            simd::gemv_f32(embed_.data() + r0 * d, h.data(), logits + r0, std::min(kRows, rows - r0), d);
        });
    }

private:
    struct EncoderLayer {
        detail::Norm attn_norm, ffn_norm;
        detail::Conv q, k, v, o, fc1, fc2;
    };
    struct DecoderLayer {
        detail::Norm self_norm, cross_norm, ffn_norm;
        detail::Dense q, k, v, o, cq, co, fc1, fc2;
        detail::Conv ck, cv; // applied to the whole encoder output
    };

    struct Loader {
        explicit Loader(const std::string& path) : file(path) {}
        std::vector<float> get(const std::string& name, const std::vector<size_t>& shape) {
            const weights::TensorView v = file.tensor(name, std::vector<int64_t>(shape.begin(), shape.end()));
            std::vector<float> out;
            if (v.dtype() == weights::DType::F16) {
                const std::vector<uint16_t> half = v.read_f16();
                out.resize(half.size());
                std::transform(half.begin(), half.end(), out.begin(), detail::half_to_float);
            } else if (v.dtype() == weights::DType::F32) {
                out = v.read_f32();
            } else {
                throw std::invalid_argument("whisper: expected F32 or F16 tensor: " + name);
            }
            if (!std::all_of(out.begin(), out.end(), [](float f) { return std::isfinite(f); })) {
                throw std::invalid_argument("whisper: non-finite value in tensor: " + name);
            }
            used.insert(name);
            parameters += out.size();
            return out;
        }
        void require_all_used() const {
            for (const auto& n : file.names()) {
                if (!used.count(n)) throw std::invalid_argument("whisper: unexpected tensor: " + n);
            }
        }
        weights::SafeTensorsFile file;
        std::unordered_set<std::string> used;
        size_t parameters = 0;
    };

    static detail::Norm norm(Loader& b, const std::string& p, size_t d) {
        return {b.get(p + ".weight", {d}), b.get(p + ".bias", {d})};
    }

    void validate_state(const DecoderState& st) const {
        const size_t d = cfg_.d_model, src = cfg_.source_positions, cap = cfg_.target_positions;
        if (st.owner_id == 0 || st.owner_id != owner_id_) throw std::invalid_argument("whisper: decoder state belongs to a different model");
        if (st.layers.size() != dec_.size()) throw std::invalid_argument("whisper: bad decoder state layer count");
        for (const auto& s : st.layers) {
            if (s.cross_k.size() != d * src || s.self_k.size() != d * cap || s.self_v.size() != d * cap ||
                s.cross_v.channels() != d || s.cross_v.length() != src || s.cross_v.data() == nullptr) {
                throw std::invalid_argument("whisper: decoder cache buffer size mismatch");
            }
        }
    }
    static detail::Conv conv(Loader& b, const std::string& p, size_t in, size_t out, bool bias = true) {
        const auto w = b.get(p + ".weight", {out, in});
        const auto c = bias ? b.get(p + ".bias", {out}) : std::vector<float>(out, 0.0f);
        return detail::Conv(w.data(), c.data(), out, in);
    }
    static detail::Dense dense(Loader& b, const std::string& p, size_t in, size_t out, bool bias = true) {
        return {b.get(p + ".weight", {out, in}), bias ? b.get(p + ".bias", {out}) : std::vector<float>{}, in, out};
    }

    void normalize(const Mat& x, Mat& y, const detail::Norm& n) const {
        pool_.parallel_for(x.channels(), [&](size_t c) { std::copy_n(x.row(c), x.length(), y.row(c)); });
        tts::detail::layer_norm(pool_, y, n.w.data(), n.b.data(), 1e-5);
    }
    void normalize(const std::vector<float>& x, std::vector<float>& y, const detail::Norm& n) const {
        simd::layernorm_f32(x.data(), y.data(), 1, x.size(), n.w.data(), n.b.data(), 1e-5f);
    }

    // Multi-head self-attention over the full window. Queries go in blocks of 48, so the
    // score matrix never leaves the L2 cache instead of taking 54 MB per layer.
    void attention(const Mat& q, const Mat& k, const Mat& v, Mat& ctx) const {
        using namespace detail;
        constexpr size_t kBlock = 2 * kNR;
        const size_t len = q.length(), dh = cfg_.head_dim(), heads = cfg_.heads;
        const size_t kg = (len + kMR - 1) / kMR, vg = (dh + kMR - 1) / kMR;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        std::vector<float> pk(heads * kg * kMR * dh, 0.0f), pv(heads * vg * kMR * len, 0.0f);
        pool_.parallel_for(cfg_.d_model, [&](size_t ch) {
            const size_t h = ch / dh, c = ch % dh;
            float* kd = pk.data() + h * kg * kMR * dh + c * kMR;
            float* vd = pv.data() + h * vg * kMR * len + (c / kMR) * kMR * len + c % kMR;
            const float *kr = k.row(ch), *vr = v.row(ch);
            for (size_t t = 0; t < len; ++t) {
                kd[(t / kMR) * kMR * dh + t % kMR] = kr[t] * scale;
                vd[t * kMR] = vr[t];
            }
        });
        const size_t blocks = (len + kBlock - 1) / kBlock;
        pool_.parallel_for(heads * blocks, [&](size_t job) {
            const size_t h = job / blocks, t0 = (job % blocks) * kBlock, n = std::min(kBlock, len - t0);
            thread_local std::vector<float> scores;
            if (scores.size() < len * kBlock) scores.assign(len * kBlock, 0.0f);
            float* a = scores.data();
            tts::detail::conv_region(q.row(h * dh) + t0, q.stride(), dh, 1, 1, pk.data() + h * kg * kMR * dh, nullptr,
                                     len, a, kBlock, 0, kg, 0, n);
            softmax_columns(a, kBlock, len, n);
            tts::detail::conv_region(a, kBlock, len, 1, 1, pv.data() + h * vg * kMR * len, nullptr, dh,
                                     ctx.row(h * dh) + t0, ctx.stride(), 0, vg, 0, n);
        });
    }

    // One query against n cached keys. k: [head][k_cap][head_dim]; v: [d_model][v_stride].
    void attend(const float* q, const float* k, size_t k_cap, const float* v, size_t v_stride, size_t n,
                float* ctx) const {
        const size_t dh = cfg_.head_dim();
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));
        const auto run = [&](size_t h) {
            thread_local std::vector<float> p;
            p.resize(n);
            simd::gemv_f32(k + h * k_cap * dh, q + h * dh, p.data(), n, dh);
            for (size_t t = 0; t < n; ++t) p[t] *= scale;
            detail::softmax(p.data(), n);
            for (size_t c = h * dh; c < (h + 1) * dh; ++c) ctx[c] = simd::dot_f32(v + c * v_stride, p.data(), n);
        };
        if (n < 64) {
            for (size_t h = 0; h < cfg_.heads; ++h) run(h);
        } else {
            pool_.parallel_for(cfg_.heads, run);
        }
    }

    WhisperConfig cfg_;
    ThreadPool& pool_;
    uint64_t owner_id_ = 0;
    detail::Conv conv1_;
    detail::StridedConv conv2_;
    std::vector<float> enc_pos_, embed_, dec_pos_;
    std::vector<EncoderLayer> enc_;
    std::vector<DecoderLayer> dec_;
    detail::Norm enc_norm_, dec_norm_;
    size_t tensors_ = 0, parameters_ = 0;
};

// ---------------------------------------------------------------------------
// Batch transcription
// ---------------------------------------------------------------------------
struct WhisperOptions {
    size_t threads = 0; // 0 = one per physical core, up to 16
};

struct TranscribeOptions {
    bool return_timestamps = false; // split windows into the model's own timestamped segments
    std::string language;            // "" or "auto" = detect; else a code ("fr") or English name ("french")
    std::string task = "transcribe"; // or "translate" (to English; multilingual checkpoints only)

    // Windows quieter than this RMS are skipped before the encoder runs; 0 = off. Any checkpoint.
    float min_rms = 0.0f;

    // Hallucination gates. They can drop text, so English-only checkpoints, whose output predates
    // them, ignore them unless english_only_gates is set.
    float no_speech_threshold = 0.60f; // drop a window at P(no speech) >= this ...
    float logprob_threshold = -1.0f;   // ... if its mean token log-probability is also below this.
                                       // no_speech_threshold outside (0, 1] turns the gate off
    int max_repeat_ngram = 4;          // stop when 1 to 8 tokens repeat this often in a row and keep
                                       // one copy; below 2 = off
    float max_compression_ratio = 2.4f; // drop the window if such a loop dominates it; <= 0 = off
    bool english_only_gates = false;
};

struct Segment {
    size_t id = 0;
    double start_s = 0.0, end_s = 0.0;
    std::string text;
};

struct SttTimings {
    double mel_ms = 0, encoder_ms = 0, decoder_ms = 0, total_ms = 0;
};

struct Transcript {
    std::string text;
    std::vector<Segment> segments;
    std::vector<int> tokens; // generated ids of all windows, without prompt and end token
    double audio_s = 0.0;
    SttTimings timings;
    std::string language;        // code; "" if detection was requested but every window was skipped
    float language_prob = 0.0f;  // 1 if forced or English-only
    float no_speech_prob = 0.0f; // lowest over the decoded windows; 0 if unknown
    float avg_logprob = 0.0f;    // mean over the text tokens of all kept windows; 0 without any
    bool suppressed = false;     // no text: all audio was silent, gated, or without words
};
using TranscribeResult = Transcript;

class WhisperSTT {
public:
    static constexpr uint32_t kSampleRate = 16000;
    static constexpr size_t kWindowSamples = 480000; // 30 s
    static constexpr size_t kTimestamps = 1501;      // <|0.00|> ... <|30.00|>

    explicit WhisperSTT(const std::string& model_dir, WhisperOptions opt = {})
        : pool_(opt.threads ? std::clamp<size_t>(opt.threads, 1, 256) : tts::detail::default_threads()),
          model_(model_dir, pool_),
          tokenizer_(WhisperTokenizer::from_file(
              model_dir + "/vocab.json", model_.config().multilingual ? model_.config().eot : WhisperTokenizer::kEot,
              model_.config().multilingual)),
          mel_(model_.config().n_mels), name_(base_name(model_dir)) {
        const auto& c = model_.config();
        if (c.multilingual) {
            // The order eot < special tokens <= no-timestamps was checked with the configuration.
            if (c.mel_frames() * LogMel::kHop != kWindowSamples || c.target_positions < 5 ||
                c.vocab != static_cast<size_t>(c.no_timestamps) + 1 + kTimestamps) {
                throw std::invalid_argument("whisper: not a multilingual 30 s Whisper checkpoint");
            }
        } else if (c.sot != 50257 || c.mel_frames() * LogMel::kHop != kWindowSamples || c.eot != WhisperTokenizer::kEot ||
            c.no_timestamps + 1 != WhisperTokenizer::kTimestampBegin ||
            c.vocab != static_cast<size_t>(WhisperTokenizer::kTimestampEnd) + 1 || c.target_positions < 3) {
            throw std::invalid_argument("whisper: not an English-only 30 s Whisper checkpoint");
        }
    }

    // Read-only metadata and pure helpers (safe without locking).
    const WhisperConfig& config() const noexcept { return model_.config(); }
    const WhisperTokenizer& tokenizer() const noexcept { return tokenizer_; }
    const LogMel& frontend() const noexcept { return mel_; }
    size_t threads() const noexcept { return pool_.size(); }
    // model_ and its tensor/parameter counts are immutable after construction: lock-free,
    // and safe to call from inside run_locked() without re-acquiring mu_.
    size_t tensors() const noexcept { return model_.tensors(); }
    size_t parameters() const noexcept { return model_.parameters(); }
    // Last component of the model directory. Always valid UTF-8: other bytes become U+FFFD.
    const std::string& name() const noexcept { return name_; }
    bool multilingual() const noexcept { return model_.config().multilingual; }

    // Runs fn(model) with the shared thread pool under this instance's mutex, serialized
    // against transcribe() and every other run_locked() call. fn must not escape model.
    template <class F>
    decltype(auto) run_locked(F&& fn) {
        const std::lock_guard<std::mutex> lock(mu_);
        return std::invoke(std::forward<F>(fn), model_);
    }

    // Whisper's timestamp grammar: start with a timestamp of at most max_initial_timestamp_index
    // steps (1 s for index 50), emit them in pairs, never go back in time, and prefer a timestamp
    // whenever their total probability beats every text token. Pure and thread-safe.
    static void apply_timestamp_rules(std::vector<float>& logits, const std::vector<int>& out, size_t ts, size_t eot,
                                      size_t max_initial_timestamp_index = 50) {
        if (ts == 0 || ts >= logits.size() || eot >= ts) {
            throw std::invalid_argument("whisper: bad timestamp grammar bounds");
        }
        const auto mask = [&](size_t a, size_t b) {
            std::fill(logits.begin() + static_cast<std::ptrdiff_t>(a), logits.begin() + static_cast<std::ptrdiff_t>(b), detail::kNegInf);
        };
        const auto is_ts = [&](size_t back) { return static_cast<size_t>(out[out.size() - back]) >= ts; };
        logits[ts - 1] = detail::kNegInf; // <|notimestamps|>
        if (out.empty()) {
            mask(0, ts);
            const size_t last_init = max_initial_timestamp_index < logits.size() - ts
                                         ? ts + 1 + max_initial_timestamp_index
                                         : logits.size();
            mask(last_init, logits.size());
            return;
        }
        const bool last = is_ts(1), penult = out.size() < 2 || is_ts(2);
        if (last && penult) mask(ts, logits.size());
        if (last && !penult) mask(0, eot);
        const auto prev = std::find_if(out.rbegin(), out.rend(), [&](int id) { return static_cast<size_t>(id) >= ts; });
        if (prev != out.rend()) mask(ts, std::min(static_cast<size_t>(*prev) + (last && !penult ? 0 : 1), logits.size()));
        const float text = *std::max_element(logits.begin(), logits.begin() + static_cast<std::ptrdiff_t>(ts));
        const float peak = *std::max_element(logits.begin() + static_cast<std::ptrdiff_t>(ts), logits.end());
        if (!std::isfinite(peak)) return;
        double mass = 0.0;
        for (size_t i = ts; i < logits.size(); ++i) mass += std::exp(static_cast<double>(logits[i] - peak));
        if (static_cast<double>(peak) + std::log(mass) > static_cast<double>(text)) mask(0, ts);
    }

    // Smallest period of at most 8 tokens that `ids` ends with `repeats` times in a row; 0 if none.
    static size_t loop_period(const std::vector<int>& ids, size_t repeats) {
        if (repeats < 2) return 0;
        for (size_t p = 1; p <= 8 && ids.size() / p >= repeats; ++p) {
            if (std::equal(ids.end() - static_cast<std::ptrdiff_t>(p * (repeats - 1)), ids.end(),
                           ids.end() - static_cast<std::ptrdiff_t>(p * repeats))) return p;
        }
        return 0;
    }

    // Input bytes per output byte of a small greedy LZ coder (1 byte per literal, 3 per match of
    // at least 4 bytes). Without entropy coding it stays below zlib on ordinary text, so a high
    // value means repetition. 0 for empty input.
    static double compression_ratio(std::string_view s) {
        std::unordered_map<uint32_t, size_t> last; // 4-byte key -> most recent position
        size_t cost = 0;
        const auto key = [&](size_t i) {
            uint32_t k = 0;
            for (size_t j = 0; j < 4; ++j) k = (k << 8) | static_cast<uint8_t>(s[i + j]);
            return k;
        };
        for (size_t i = 0; i < s.size();) {
            size_t len = 0;
            if (i + 4 <= s.size()) {
                if (const auto it = last.find(key(i)); it != last.end()) {
                    while (i + len < s.size() && s[it->second + len] == s[i + len]) ++len;
                }
            }
            const size_t used = std::max<size_t>(len, 1);
            for (size_t j = i; j < i + used && j + 4 <= s.size(); ++j) last[key(j)] = j;
            cost += len ? 3 : 1;
            i += used;
        }
        return cost ? static_cast<double>(s.size()) / static_cast<double>(cost) : 0.0;
    }

    static double rms(const float* pcm, size_t n) {
        double e = 0.0;
        for (size_t i = 0; i < n; ++i) e += static_cast<double>(pcm[i]) * static_cast<double>(pcm[i]);
        return n ? std::sqrt(e / static_cast<double>(n)) : 0.0;
    }

    // Transcribes 16 kHz mono PCM of positive length. Calls from several threads are serialized.
    // A detected language is kept for the rest of the recording once a window has produced text.
    Transcript transcribe(const std::vector<float>& pcm, const TranscribeOptions& opt = {}) {
        if (pcm.empty()) throw std::invalid_argument("whisper: empty audio input");
        for (float v : pcm) if (!std::isfinite(v)) throw std::invalid_argument("whisper: non-finite input sample");
        const WhisperConfig& c = model_.config();
        const std::string forced = c.resolve_language(opt.language);
        const bool to_english = c.resolve_task(opt.task);
        const std::lock_guard<std::mutex> lock(mu_);
        tts::detail::ScopedMatCache mat_cache_guard(mat_cache_);
        const auto t0 = std::chrono::steady_clock::now();
        Transcript r;
        r.audio_s = seconds(pcm.size());
        r.language = forced;
        r.language_prob = forced.empty() ? 0.0f : 1.0f;
        std::string language = forced; // "" = detect in the next window
        double logprob = 0.0, no_speech = std::numeric_limits<double>::infinity();
        size_t scored = 0;
        for (const auto& [begin, end] : split_windows(pcm)) {
            const auto first = pcm.begin() + static_cast<std::ptrdiff_t>(begin);
            const auto last = pcm.begin() + static_cast<std::ptrdiff_t>(end);
            if (std::all_of(first, last, [](float v) { return v == 0.0f; })) continue; // digital silence
            if (opt.min_rms > 0.0f && rms(pcm.data() + begin, end - begin) < static_cast<double>(opt.min_rms)) continue;
            const Window w = decode_window(pcm.data() + begin, end - begin, opt, language, to_english, r.timings);
            const size_t segments = r.segments.size();
            append_segments(r, w.ids, begin, end);
            r.tokens.insert(r.tokens.end(), w.ids.begin(), w.ids.end());
            const bool has_text = r.segments.size() > segments;
            if (language.empty()) {
                r.language = w.language;
                r.language_prob = w.language_prob;
                if (has_text) language = w.language;
            }
            if (w.no_speech_prob >= 0.0) no_speech = std::min(no_speech, w.no_speech_prob);
            for (double lp : w.logprobs) logprob += lp;
            scored += w.logprobs.size();
        }
        const char* gap = to_english || spaced(r.language) ? " " : "";
        for (const Segment& s : r.segments) r.text += (r.text.empty() ? "" : gap) + s.text;
        if (std::isfinite(no_speech)) r.no_speech_prob = static_cast<float>(no_speech);
        if (scored) r.avg_logprob = static_cast<float>(logprob / static_cast<double>(scored));
        r.suppressed = r.text.empty();
        r.timings.total_ms = detail::ms_since(t0);
        return r;
    }

    // [begin, end) sample ranges of at most 30 s. Each nominal cut, 28.5 s after the previous
    // one, moves to the middle of the quietest 20 ms frame within +-1.5 s.
    static std::vector<std::pair<size_t, size_t>> split_windows(const std::vector<float>& pcm) {
        constexpr size_t kFrame = 320, kSlack = 24000, kNominal = kWindowSamples - kSlack;
        std::vector<std::pair<size_t, size_t>> out;
        size_t begin = 0;
        while (pcm.size() - begin > kWindowSamples) {
            double best = std::numeric_limits<double>::infinity();
            size_t best_dist = 0, cut = begin + kNominal;
            for (size_t f = begin + kNominal - kSlack; f + kFrame <= begin + kWindowSamples; f += kFrame) {
                double e = 0.0;
                for (size_t i = f; i < f + kFrame; ++i) e += static_cast<double>(pcm[i]) * static_cast<double>(pcm[i]);
                const size_t mid = f + kFrame / 2, nominal = begin + kNominal;
                const size_t dist = mid > nominal ? mid - nominal : nominal - mid;
                if (e < best || (e == best && dist < best_dist)) {
                    best = e;
                    best_dist = dist;
                    cut = mid;
                }
            }
            out.emplace_back(begin, cut);
            begin = cut;
        }
        if (begin < pcm.size()) out.emplace_back(begin, pcm.size());
        return out;
    }

private:
    static double seconds(size_t samples) { return static_cast<double>(samples) / kSampleRate; }

    static std::string base_name(const std::string& dir) {
        const std::filesystem::path p = std::filesystem::path(dir).lexically_normal();
        return WhisperTokenizer::sanitize_utf8((p.has_filename() ? p : p.parent_path()).filename().string());
    }

    // Scripts written without spaces between words: their segments are joined directly.
    static bool spaced(const std::string& code) {
        for (const char* c : {"zh", "yue", "ja", "th", "lo", "my", "km", "bo"}) if (code == c) return false;
        return true;
    }

    struct Window {
        std::vector<int> ids;         // kept tokens; empty if the window was suppressed
        std::vector<double> logprobs; // one per text token in ids
        std::string language;
        float language_prob = 1.0f;
        double no_speech_prob = -1.0; // -1 = unknown
    };

    // Greedy decoding of one window. An empty `language` is detected from the first decoder step.
    Window decode_window(const float* pcm, size_t n, const TranscribeOptions& opt, const std::string& language,
                         bool to_english, SttTimings& tm) {
        const WhisperConfig& c = model_.config();
        auto t = std::chrono::steady_clock::now();
        const auto lap = [&](double& acc) {
            acc += detail::ms_since(t);
            t = std::chrono::steady_clock::now();
        };
        const detail::Mat mel = mel_(pool_, pcm, n, c.mel_frames());
        lap(tm.mel_ms);
        const detail::Mat enc = model_.encode(mel);
        lap(tm.encoder_ms);

        Window w;
        std::vector<float> scratch;
        WhisperModel::DecoderState st = model_.start(enc);
        // The scores after <|startoftranscript|> give the no-speech probability and the language.
        std::vector<float> logits(c.vocab);
        model_.step(st, c.sot, logits.data(), logits.size());
        if (c.no_speech >= 0) w.no_speech_prob = detail::softmax_prob(logits, static_cast<size_t>(c.no_speech), scratch);
        w.language = language;
        if (language.empty()) std::tie(w.language, w.language_prob) = c.detect_language(logits);

        const std::vector<int> prompt = c.prompt(w.language, to_english, opt.return_timestamps);
        // Timestamp ids are always masked in plain-text mode, so their scores are never computed.
        const size_t ts = static_cast<size_t>(c.no_timestamps) + 1;
        if (!opt.return_timestamps) logits.resize(ts);
        for (size_t i = 1; i < prompt.size(); ++i) {
            model_.step(st, prompt[i], i + 1 == prompt.size() ? logits.data() : nullptr, logits.size());
        }
        const bool gates = c.multilingual || opt.english_only_gates;
        const size_t repeats = gates && opt.max_repeat_ngram >= 2 ? static_cast<size_t>(opt.max_repeat_ngram) : 0;
        const size_t max_new = c.target_positions - prompt.size();
        std::vector<int>& out = w.ids;
        std::vector<int> text;      // out without timestamps and other special tokens
        std::vector<size_t> origin; // index in out of each text token
        size_t loop = 0;
        for (;;) {
            const auto mask = [&](const std::vector<int>& ids) {
                for (int id : ids) if (static_cast<size_t>(id) < logits.size()) logits[static_cast<size_t>(id)] = detail::kNegInf;
            };
            mask(c.suppress);
            if (out.empty()) mask(c.begin_suppress);
            if (opt.return_timestamps) {
                apply_timestamp_rules(logits, out, ts, static_cast<size_t>(c.eot), c.max_initial_timestamp_index);
            }
            const auto best = std::max_element(logits.begin(), logits.end());
            if (!std::isfinite(*best)) throw std::runtime_error("whisper: decoder produced no finite score");
            const int id = static_cast<int>(best - logits.begin());
            if (id == c.eot) break;
            if (id < c.eot) {
                const double p = detail::softmax_prob(logits, static_cast<size_t>(id), scratch);
                if (!(p > 0.0)) throw std::runtime_error("whisper: decoder produced no finite score");
                text.push_back(id);
                origin.push_back(out.size());
                w.logprobs.push_back(std::log(p));
            }
            out.push_back(id);
            if (id < c.eot && (loop = loop_period(text, repeats)) != 0) break;
            if (out.size() == max_new) break;
            model_.step(st, id, logits.data(), logits.size());
        }
        if (gates) suppress_hallucination(w, text, origin, loop, repeats, out.size() == max_new, opt);
        lap(tm.decoder_ms);
        return w;
    }

    // Shortens a loop to one copy of its pattern. Empties the window if the loop was nearly all of
    // it, or if the model saw no speech and was unsure of the words.
    void suppress_hallucination(Window& w, const std::vector<int>& text, const std::vector<size_t>& origin, size_t loop,
                                size_t repeats, bool ran_out, const TranscribeOptions& opt) const {
        bool drop = false;
        // Long repeated sentences can be real speech, so repetition alone only counts together
        // with a detected loop or a decoder that never reached the end token.
        if ((loop || ran_out) && opt.max_compression_ratio > 0.0f) {
            drop = compression_ratio(tokenizer_.decode(text)) > static_cast<double>(opt.max_compression_ratio);
        }
        if (loop) {
            const size_t keep = text.size() - loop * (repeats - 1);
            w.ids.resize(origin[keep]);
            w.logprobs.resize(keep);
        }
        const float limit = opt.no_speech_threshold;
        if (limit > 0.0f && limit <= 1.0f && w.no_speech_prob >= static_cast<double>(limit)) {
            double sum = 0.0;
            for (double lp : w.logprobs) sum += lp;
            drop = drop || w.logprobs.empty() ||
                   sum / static_cast<double>(w.logprobs.size()) < static_cast<double>(opt.logprob_threshold);
        }
        if (drop) {
            w.ids.clear();
            w.logprobs.clear();
        }
    }

    // Splits a window's tokens at timestamp pairs; without timestamps the window is one segment.
    void append_segments(Transcript& r, const std::vector<int>& ids, size_t begin, size_t end) const {
        const double t0 = seconds(begin), t1 = seconds(end);
        double start = t0;
        std::vector<int> text;
        const auto close = [&](double stop) {
            std::string s = tokenizer_.decode(text);
            text.clear();
            if (!s.empty()) r.segments.push_back({r.segments.size(), start, std::max(start, stop), std::move(s)});
        };
        for (int id : ids) {
            if (id <= model_.config().no_timestamps) {
                text.push_back(id);
                continue;
            }
            const double at = std::min(t1, t0 + (id - model_.config().no_timestamps - 1) * 20 / 1000.0);
            close(at);
            start = at;
        }
        close(t1);
    }

    detail::ThreadPool pool_;
    WhisperModel model_;
    WhisperTokenizer tokenizer_;
    LogMel mel_;
    std::string name_;
    mutable tts::detail::MatCache mat_cache_;
    mutable std::mutex mu_;
};

// ---------------------------------------------------------------------------
// Streaming: Silero VAD endpointing around repeated Whisper decodes.
// ---------------------------------------------------------------------------
struct StreamingConfig {
    size_t pre_roll_frames = 7;  // 224 ms kept from before the first speech frame
    float onset_prob = 0.50f;
    float offset_prob = 0.35f;
    size_t onset_frames = 2;     // consecutive frames at onset_prob that open an utterance
    size_t overhang_frames = 15; // consecutive frames below offset_prob that close it (480 ms)
    size_t max_utterance_samples = 28 * 16000; // forced rollover
    size_t partial_interval_frames = 20;       // re-decode an open utterance every 640 ms; 0 = finals only
    // If > 0 and < overhang_frames: decode once per pause, after this many quiet frames. The final
    // always covers the complete utterance; it skips its own decode only for the built-in recognizer
    // and only if every later sample was exactly +0.
    size_t speculative_silence_frames = 0;
    bool emit_empty_final = false;             // acknowledge speech with no recognized words
};

namespace detail {
// One utterance, one append-only PCM buffer. LogMel pads it to 30 seconds
// with +0 before reflect-padding. Only identical padding can preserve the
// encoder input. Never substitute a VAD decision or an amplitude threshold.
class WhisperHypothesis {
    size_t decoded_samples_ = 0;
    std::string text_;

public:
    void clear() {
        decoded_samples_ = 0;
        text_.clear();
    }

    template<class Transcribe>
    std::string recognize(const std::vector<float>& audio, const Transcribe& transcribe) {
        if (decoded_samples_ && decoded_samples_ <= audio.size() &&
            std::all_of(audio.data() + decoded_samples_, audio.data() + audio.size(),
                        [](float v) { return std::bit_cast<uint32_t>(v) == 0; })) {
            decoded_samples_ = audio.size();
            return text_;
        }
        clear(); // a failed decode cannot fall back to an older partial
        text_ = transcribe(audio);
        decoded_samples_ = audio.size();
        return text_;
    }
};
} // namespace detail

struct SttEvent {
    std::string type; // "partial": current hypothesis, may change; "stable": agreed prefix, only grows
                      // within an utterance; "final": the closed utterance
    std::string text;
    uint64_t rev = 0; // strictly increasing until reset()
    uint64_t t0_ms = 0, t1_ms = 0; // stream time covered by the decoded audio
    std::string language;          // code of the decode behind `text`; "" with a custom recognizer
};

// Thrown by StreamingVadStt::push() when unread input cannot be queued: over kMaxBacklog, or out of
// memory. The stream owns the first `accepted` samples of that call; resubmit only the rest.
// If a failure caused it, that failure is attached (std::rethrow_if_nested). Nothing is attached
// when push() refused the input because kMaxReadyEvents events are waiting to be collected.
struct StreamBackpressure : std::runtime_error {
    explicit StreamBackpressure(size_t n)
        : std::runtime_error("StreamingVadStt: input backlog is full; only the first " + std::to_string(n) +
                             " samples of this push were accepted"),
          accepted(n) {}
    size_t accepted;
};

// One instance per audio stream; several may share one WhisperSTT.
class StreamingVadStt {
public:
    static constexpr size_t kFrame = vad::SileroV5Runner::kWindow; // 512 samples = 32 ms
    static constexpr size_t kMaxBacklog = WhisperSTT::kWindowSamples; // unread samples kept after a failure (30 s)
    static constexpr size_t kMaxReadyEvents = 1024; // undelivered events that make push() deliver before scoring more

    using TranscribeFn = std::function<std::string(const std::vector<float>&)>;
    using ScoreFn = std::function<float(const float*, size_t)>;

    // opt.min_rms is not used: the VAD decides what is speech, and a level measured over a growing
    // tail of silence would change the text of an utterance whose audio has not changed.
    StreamingVadStt(WhisperSTT& stt, const vad::SileroV5Runner& vad_template, StreamingConfig cfg = {},
                    TranscribeOptions opt = {})
        : StreamingVadStt(stt, vad_template, cfg, std::move(opt), std::make_shared<std::string>()) {}

    // Custom recognizer and speech scorer (one probability per 512-sample frame).
    StreamingVadStt(TranscribeFn transcribe, ScoreFn score, StreamingConfig cfg = {})
        : cfg_(cfg), transcribe_(std::move(transcribe)), score_(std::move(score)) {
        if (!transcribe_ || cfg_.onset_frames == 0 || cfg_.overhang_frames == 0 ||
            !(cfg_.offset_prob >= 0.0f && cfg_.offset_prob <= cfg_.onset_prob && cfg_.onset_prob <= 1.0f) ||
            cfg_.max_utterance_samples > WhisperSTT::kWindowSamples ||
            cfg_.max_utterance_samples / kFrame <= cfg_.pre_roll_frames ||
            cfg_.max_utterance_samples / kFrame - cfg_.pre_roll_frames <= cfg_.onset_frames) {
            throw std::invalid_argument("StreamingVadStt: invalid configuration");
        }
    }

    // Feeds any number of 16 kHz mono samples; returns the events they produced.
    //
    // If the speech scorer throws, the stream keeps the failed frame, the unread rest of the input
    // and the events of the frames before it. Do not resubmit that input: the next push() or
    // flush() scores it first, in order, and returns the kept events. Only StreamBackpressure
    // hands input back.
    //
    // A recognizer or transition-callback error is not retried: its frame counts as consumed.
    // What happens to the rest depends on where that frame came from:
    //  - queued by an earlier failure: the remaining queue is kept, and this call's input is
    //    queued behind it, in order. Do not resubmit it.
    //  - supplied by this call (the queue was already empty): the unread rest of this call is dropped.
    //
    // Once kMaxReadyEvents events are undelivered, push() scores nothing: it queues the input and
    // returns the events. If the input does not fit in the queue, it throws StreamBackpressure(0)
    // and changes nothing. Resubmitting the same input then fails again; first collect the events
    // with push(nullptr, 0), which scores nothing here, or with flush(), which also ends the utterance.
    // std::bad_alloc while queueing at this limit means the input was not queued.
    std::vector<SttEvent> push(const float* pcm, size_t n) {
        if (pcm == nullptr && n > 0) throw std::invalid_argument("StreamingVadStt: null input");
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(pcm[i])) throw std::invalid_argument("StreamingVadStt: non-finite input sample");
        }
        if (ready_.size() >= kMaxReadyEvents) {
            // Repeated failures kept these from being returned; hand them over before making more.
            if (n > kMaxBacklog - backlog_.size()) {
                throw StreamBackpressure(0);
            }
            backlog_.insert(backlog_.end(), pcm, pcm + n);
            return std::exchange(ready_, {});
        }
        const size_t total = n;
        bool recovering = true; // until everything queued before this call is consumed
        try {
            drain_backlog(/*allow_partials=*/true);
            recovering = false;
            while (n > 0) {
                const size_t take = std::min(n, kFrame - pending_.size());
                pending_.insert(pending_.end(), pcm, pcm + take);
                pcm += take;
                n -= take;
                if (pending_.size() == kFrame) process_pending(ready_);
            }
        } catch (...) {
            // process_pending() leaves a full frame in pending_ only if it was not scored.
            if (recovering || pending_.size() == kFrame) {
                if (n > kMaxBacklog - backlog_.size()) std::throw_with_nested(StreamBackpressure(total - n));
                const size_t prev_backlog = backlog_.size();
                bool alloc_failed = false;
                try {
                    backlog_.insert(backlog_.end(), pcm, pcm + n);
                } catch (const std::bad_alloc&) {
                    backlog_.resize(prev_backlog);
                    alloc_failed = true;
                }
                // Thrown outside the inner handler, so the nested cause is the original failure.
                if (alloc_failed) std::throw_with_nested(StreamBackpressure(total - n));
            }
            throw;
        }
        return std::exchange(ready_, {});
    }
    std::vector<SttEvent> push(const std::vector<float>& pcm) { return push(pcm.data(), pcm.size()); }

    // End of input: closes an open utterance. Stream time and rev carry on afterwards.
    std::vector<SttEvent> flush() {
        // Score backlog_ and pending_ before arming ResetGuard: a scorer error must leave the open
        // utterance and unread tail intact so a later flush() retries them together.
        // Skip intermediate partial decode during flush() because finalize() runs immediately below.
        drain_backlog(/*allow_partials=*/false);
        if (!pending_.empty()) process_pending(ready_, /*allow_partials=*/false);
        struct ResetGuard {
            StreamingVadStt& self;
            ~ResetGuard() {
                self.end_utterance();
                self.vad_.reset_state();
            }
        } guard{*this};
        if (in_speech_) {
            // ResetGuard above is already armed: callback or recognizer failure still closes
            // the utterance and resets VAD state.
            notify_vad(false, last_prob_);
            finalize(ready_);
        }
        return std::exchange(ready_, {});
    }

    // Back to a new stream: time and rev restart at zero, buffered audio and events are dropped.
    void reset() {
        end_utterance();
        pending_.clear();
        backlog_.clear();
        ready_.clear();
        samples_seen_ = 0;
        rev_ = 0;
        vad_.reset_state();
    }

    bool in_speech() const noexcept { return in_speech_; }

    // Optional lifecycle hook fired synchronously on speech_start/speech_end transitions,
    // before any blocking transcribe_() decode runs for the transition. Defaults to empty.
    using VadTransitionFn = std::function<void(bool in_speech, uint64_t t_ms, float prob)>;
    void set_on_vad_transition(VadTransitionFn cb) { on_vad_transition_ = std::move(cb); }

private:
    StreamingVadStt(WhisperSTT& stt, const vad::SileroV5Runner& vad_template, StreamingConfig cfg,
                    TranscribeOptions opt, std::shared_ptr<std::string> language)
        : StreamingVadStt(whisper_recognizer(stt, std::move(opt), language), ScoreFn{}, cfg) {
        language_ = std::move(language);
        // Custom recognizers may depend on length or invocation count. Only
        // the built-in, single-window Whisper path has the padding guarantee.
        if (cfg_.partial_interval_frames != 0 || cfg_.speculative_silence_frames != 0) whisper_hypothesis_.emplace();
        vad_ = vad_template;
        if (!vad_.ready()) throw std::invalid_argument("StreamingVadStt: VAD weights are not loaded");
        vad_.reset_state();
    }

    static TranscribeFn whisper_recognizer(WhisperSTT& stt, TranscribeOptions opt, std::shared_ptr<std::string> language) {
        (void)stt.config().resolve_language(opt.language); // reject bad options before any audio arrives
        (void)stt.config().resolve_task(opt.task);
        opt.min_rms = 0.0f;
        return [&stt, opt = std::move(opt), language = std::move(language)](const std::vector<float>& pcm) {
            Transcript r = stt.transcribe(pcm, opt);
            *language = std::move(r.language);
            return std::move(r.text);
        };
    }

    void notify_vad(bool in_speech, float prob) {
        if (on_vad_transition_) {
            on_vad_transition_(in_speech, samples_seen_ * 1000 / WhisperSTT::kSampleRate, prob);
        }
    }

    float score(const std::vector<float>& frame) {
        float p = 0.0f;
        if (score_) {
            p = score_(frame.data(), frame.size());
        } else {
            std::string err;
            p = vad_.infer_frame(frame.data(), frame.size(), &err);
            if (!err.empty()) throw std::runtime_error(err);
        }
        if (!std::isfinite(p) || p < 0.0f || p > 1.0f) {
            throw std::runtime_error("StreamingVadStt: VAD score is non-finite or outside [0, 1]");
        }
        return p;
    }

    // Consumes every full frame held in pending_ + backlog_; a shorter tail ends up in pending_.
    void drain_backlog(bool allow_partials) {
        for (;;) {
            const auto end = backlog_.begin() + static_cast<std::ptrdiff_t>(std::min(backlog_.size(), kFrame - pending_.size()));
            pending_.insert(pending_.end(), backlog_.begin(), end);
            backlog_.erase(backlog_.begin(), end);
            if (pending_.size() < kFrame) return;
            process_pending(ready_, allow_partials);
        }
    }

    // Consumes pending_ (a full frame, or the zero-padded tail on flush).
    // pending_ is kept intact until score() succeeds so a scorer error can be retried.
    void process_pending(std::vector<SttEvent>& events, bool allow_partials = true) {
        const size_t n = pending_.size();
        std::vector<float> frame = pending_;
        frame.resize(kFrame, 0.0f);
        const float p = score(frame);
        last_prob_ = p;
        pending_.clear();
        frame.resize(n);
        samples_seen_ += n;

        if (!in_speech_) {
            ring_.push_back(std::move(frame));
            if (ring_.size() > cfg_.pre_roll_frames + cfg_.onset_frames) ring_.pop_front();
            onset_run_ = p >= cfg_.onset_prob ? onset_run_ + 1 : 0;
            if (onset_run_ < cfg_.onset_frames) return;
            // Commit the ring_ drain and onset state BEFORE notifying so a throwing callback
            // never leaves in_speech_ == true with an un-drained pre-roll ring or stale counters.
            const size_t prev_audio_size = audio_.size();
            try {
                for (const auto& f : ring_) audio_.insert(audio_.end(), f.begin(), f.end());
            } catch (...) {
                audio_.resize(prev_audio_size);
                throw;
            }
            frames_since_decode_ = ring_.size();
            ring_.clear();
            has_speech_ = true;
            in_speech_ = true;
            notify_vad(true, p);
        } else {
            audio_.insert(audio_.end(), frame.begin(), frame.end());
            ++frames_since_decode_;
            const bool quiet = p < cfg_.offset_prob;
            quiet_run_ = quiet ? quiet_run_ + 1 : 0;
            if (!quiet) speculative_ready_ = false;
            has_speech_ = has_speech_ || !quiet;
            if (quiet_run_ >= cfg_.overhang_frames) {
                // Arm EndGuard BEFORE notify_vad so a throwing transition callback cannot
                // leave a half-closed utterance open.
                struct EndGuard {
                    StreamingVadStt& self;
                    ~EndGuard() { self.end_utterance(); }
                } guard{*this};
                notify_vad(false, p);
                finalize(events);
                return;
            }
            if (audio_.size() + kFrame > cfg_.max_utterance_samples) {
                struct RolloverGuard {
                    StreamingVadStt& self;
                    ~RolloverGuard() { self.clear_audio(); }
                } guard{*this};
                finalize(events); // rollover: speech goes on in a new utterance at the next sample
                return;
            }
        }
        if (allow_partials && has_speech_) {
            const bool periodic =
                cfg_.partial_interval_frames != 0 && frames_since_decode_ >= cfg_.partial_interval_frames;
            const bool speculative = cfg_.speculative_silence_frames != 0 &&
                                     quiet_run_ == cfg_.speculative_silence_frames && !speculative_ready_;
            if (periodic || speculative) {
                decode_partial(events);
                if (cfg_.speculative_silence_frames != 0 && quiet_run_ >= cfg_.speculative_silence_frames) {
                    speculative_ready_ = true;
                }
            }
        }
    }

    std::string recognize() {
        return whisper_hypothesis_ ? whisper_hypothesis_->recognize(audio_, transcribe_) : transcribe_(audio_);
    }

    // LocalAgreement-2: a word becomes stable once two consecutive hypotheses agree on it and
    // on everything before it.
    void decode_partial(std::vector<SttEvent>& events) {
        frames_since_decode_ = 0;
        const std::string text = recognize();
        if (!text.empty() || emitted_) emit(events, "partial", text);
        std::vector<std::string> words = split_words(text);
        const size_t agreed = common_prefix(words, last_words_);
        if (agreed > stable_.size() && common_prefix(words, stable_) == stable_.size()) {
            stable_.assign(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(agreed));
            std::string s;
            for (const auto& w : stable_) s += (s.empty() ? "" : " ") + w;
            emit(events, "stable", s);
        }
        last_words_ = std::move(words);
    }

    void finalize(std::vector<SttEvent>& events) {
        if (!has_speech_) return; // nothing but trailing silence after a rollover
        // Never reuse a speculative decode here: quiet samples after it can still carry speech.
        // recognize() alone decides whether the input is unchanged.
        const std::string text = recognize();
        if (!text.empty() || emitted_ || cfg_.emit_empty_final) emit(events, "final", text);
    }

    void emit(std::vector<SttEvent>& events, const char* type, const std::string& text) {
        const uint64_t t1 = samples_seen_ * 1000 / WhisperSTT::kSampleRate;
        const uint64_t t0 = (samples_seen_ - audio_.size()) * 1000 / WhisperSTT::kSampleRate;
        events.push_back({type, text, ++rev_, t0, t1, language_ ? *language_ : std::string()});
        emitted_ = true;
    }

    void clear_audio() {
        if (whisper_hypothesis_) whisper_hypothesis_->clear();
        audio_.clear();
        last_words_.clear();
        stable_.clear();
        frames_since_decode_ = 0;
        has_speech_ = emitted_ = speculative_ready_ = false;
    }

    void end_utterance() {
        clear_audio();
        ring_.clear();
        in_speech_ = false;
        onset_run_ = quiet_run_ = 0;
    }

    static std::vector<std::string> split_words(const std::string& s) { return g2p::detail::split_ws(s); }

    static size_t common_prefix(const std::vector<std::string>& a, const std::vector<std::string>& b) {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
        return n;
    }

    StreamingConfig cfg_;
    TranscribeFn transcribe_;
    std::shared_ptr<std::string> language_; // of the latest built-in decode, written by transcribe_
    std::optional<detail::WhisperHypothesis> whisper_hypothesis_;
    ScoreFn score_;
    vad::SileroV5Runner vad_;
    std::vector<float> pending_;           // samples short of a full frame, or a full frame whose score failed
    std::deque<float> backlog_;            // unread input after pending_, kept by a failed push()
    std::vector<SttEvent> ready_;          // events not yet returned; survives a throwing call
    std::deque<std::vector<float>> ring_;  // pre-roll and onset frames while idle
    std::vector<float> audio_;             // current utterance; always ends at samples_seen_
    uint64_t samples_seen_ = 0, rev_ = 0;
    bool in_speech_ = false, has_speech_ = false, emitted_ = false;
    bool speculative_ready_ = false;       // the current pause already had its speculative decode
    size_t onset_run_ = 0, quiet_run_ = 0, frames_since_decode_ = 0;
    std::vector<std::string> last_words_, stable_;
    VadTransitionFn on_vad_transition_;
    float last_prob_ = 0.0f;
};

enum class Compounds { strict, joined_or_split };

// Word error rate after lowercasing and dropping punctuation (apostrophes are kept).
// With Compounds::joined_or_split, writing two adjacent words as one or the reverse ("river bank" /
// "riverbank") is a spelling variant and costs nothing; every other edit counts as usual.
inline double word_error_rate(const std::string& reference, const std::string& hypothesis,
                              Compounds compounds = Compounds::strict) {
    const auto words = [](const std::string& s) {
        std::string t;
        for (unsigned char c : s) t.push_back(std::isalnum(c) || c == '\'' || c >= 0x80 ? static_cast<char>(std::tolower(c)) : ' ');
        return g2p::detail::split_ws(t);
    };
    const auto r = words(reference), h = words(hypothesis);
    if (r.empty()) return h.empty() ? 0.0 : 1.0;
    const bool variants = compounds == Compounds::joined_or_split;
    // Three rolling rows: prev2 = d[i-2], prev = d[i-1], cur = d[i]. Indices j refer to h[j - 1].
    const size_t m = h.size();
    std::vector<size_t> prev2(m + 1), prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = j;
    for (size_t i = 1; i <= r.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            size_t best = std::min({prev[j - 1] + (r[i - 1] != h[j - 1]), prev[j] + 1, cur[j - 1] + 1});
            if (variants && i >= 2 && r[i - 2] + r[i - 1] == h[j - 1]) best = std::min(best, prev2[j - 1]);
            if (variants && j >= 2 && h[j - 2] + h[j - 1] == r[i - 1]) best = std::min(best, prev[j - 2]);
            cur[j] = best;
        }
        prev2.swap(prev);
        prev.swap(cur);
    }
    return static_cast<double>(prev[m]) / static_cast<double>(r.size());
}

} // namespace arcane::voice::stt
