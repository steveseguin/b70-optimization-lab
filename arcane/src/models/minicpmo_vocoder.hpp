#pragma once
// Wave-75M4B1. MiniCPM-o 5.5 O5 causal HiFT, mono 24 kHz.
// Streaming and DSP contract: llama.cpp-omni 0f7114f0, tools/omni/token2wav/
// causal-vocoder.cpp and token2wav-impl.cpp (including the session prefix).
// Define B70_MINICPMO_CPU_ONLY for the sizing and RIFF helpers alone.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace b70::minicpmo_vocoder {

static constexpr int kSampleRate = 24000;
static constexpr int kHop = 480;
static constexpr int kMelChannels = 80;
static constexpr int kBlockFrames = 16;
static constexpr int kF0Left = 8;
static constexpr int kF0Right = 3;
static constexpr int kDecoderHistory = 31;
static constexpr int kDecoderRight = 5;
static constexpr int kDelay = 8;
static constexpr int kZeroPrefixSamples = kDelay * kHop;
static constexpr float kAudioLimit = 0.99f;
static_assert(kDelay == kF0Right + kDecoderRight && kSampleRate == 50 * kHop);

struct VocoderConfig {
    uint32_t default_seed = 42;
};

// O5 window sizing (50, 50, 50 -> 24000, 24000, 27840). The first
// streaming window replaces the withheld frames with silence. The final
// window drains them. A final-only turn or a stream still filling the delay
// depends on prior input, which process_mel accounts for separately.
inline int expected_pcm_samples(int mel_frames, bool is_final) {
    if (mel_frames < 0) throw std::invalid_argument("MiniCPM-o vocoder: negative frame count");
    const int flush = is_final ? kDelay : 0;
    if (mel_frames > std::numeric_limits<int>::max() / kHop - flush)
        throw std::overflow_error("MiniCPM-o vocoder: PCM length overflow");
    return (mel_frames + flush) * kHop;
}

inline std::vector<uint8_t> encode_wav_24k_pcm16(const float* pcm, size_t n_samples) {
    if (!pcm && n_samples) throw std::invalid_argument("MiniCPM-o vocoder: null PCM");
    if (n_samples > (std::numeric_limits<uint32_t>::max() - 36u) / 2u ||
        n_samples > (std::numeric_limits<size_t>::max() - 44u) / 2u)
        throw std::length_error("MiniCPM-o vocoder: WAV size overflow");
    const uint32_t data_bytes = uint32_t(2 * n_samples);
    std::vector<uint8_t> wav(44 + 2 * n_samples);
    auto put16 = [&](size_t pos, uint16_t v) {
        wav[pos] = uint8_t(v);
        wav[pos + 1] = uint8_t(v >> 8);
    };
    auto put32 = [&](size_t pos, uint32_t v) {
        put16(pos, uint16_t(v));
        put16(pos + 2, uint16_t(v >> 16));
    };
    std::memcpy(wav.data(), "RIFF", 4);
    put32(4, 36u + data_bytes);
    std::memcpy(wav.data() + 8, "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);
    put16(22, 1);
    put32(24, kSampleRate);
    put32(28, 2 * kSampleRate);
    put16(32, 2);
    put16(34, 16);
    std::memcpy(wav.data() + 36, "data", 4);
    put32(40, data_bytes);
    for (size_t i = 0; i < n_samples; ++i) {
        // gen_tts_oracle.cpp::write_wav_mono_i16 truncates toward zero.
        const float x = std::isfinite(pcm[i]) ? std::clamp(pcm[i], -1.0f, 1.0f) : 0.0f;
        put16(44 + i * 2, uint16_t(int16_t(x * 32767.0f)));
    }
    return wav;
}

inline bool write_wav_24k_pcm16(const std::string& path, const float* pcm, size_t n_samples) {
    if (path.empty() || path.find('\0') != std::string::npos) return false;
    std::vector<uint8_t> bytes;
    try {
        bytes = encode_wav_24k_pcm16(pcm, n_samples);
    } catch (const std::exception&) {
        return false;
    }
#if !defined(_WIN32)
    struct stat st{};
    if (::lstat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) return false;
    const std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> tmp(tmpl.begin(), tmpl.end());
    tmp.push_back('\0');
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) return false;
    const uint8_t* ptr = bytes.data();
    size_t rem = bytes.size();
    bool ok = true;
    while (rem > 0) {
        const ssize_t wrote = ::write(fd, ptr, rem);
        if (wrote < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (wrote == 0) {
            ok = false;
            break;
        }
        ptr += size_t(wrote);
        rem -= size_t(wrote);
    }
    if (ok && ::fsync(fd) != 0) ok = false;
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(tmp.data());
        return false;
    }
    if (::lstat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) {
        ::unlink(tmp.data());
        return false;
    }
    if (::rename(tmp.data(), path.c_str()) != 0) {
        ::unlink(tmp.data());
        return false;
    }
    return true;
#else
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) return false;
    const bool written = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size() &&
                         std::ferror(file) == 0;
    const bool closed = std::fclose(file) == 0;
    if (!(written && closed)) {
        std::remove(path.c_str());
        return false;
    }
    return true;
#endif
}

}  // namespace b70::minicpmo_vocoder

#ifndef B70_MINICPMO_CPU_ONLY

#include <array>
#include <initializer_list>
#include <optional>
#include <random>
#include <utility>
#include <sycl/sycl.hpp>

#include "loaders/gguf.hpp"

namespace b70::minicpmo_vocoder {
namespace detail {

constexpr int kHarmonics = 9;
constexpr float kSineAmp = 0.1f;
constexpr float kNoiseStd = 0.003f;
constexpr float kVoicedThreshold = 10.0f;
constexpr float kSlope = 0.1f;
constexpr float kPi = 3.14159265358979323846f;
constexpr int kFft = 16, kStride = 4, kPad = 8, kBins = 9;
constexpr int kPerMel = kHop / kStride;
constexpr int kSourceCapacity = kDecoderHistory + kDecoderRight + kBlockFrames;
constexpr int kMelCapacity = kSourceCapacity + kF0Right;
constexpr int kMaxSteps = kSourceCapacity * kPerMel + 1;
constexpr int kMaxFeatures = kMaxSteps * 64;
constexpr int kMaxColumns = kSourceCapacity * 40 * 256 * 11;  // ups.1
constexpr int kInputSize = kBlockFrames * (kMelChannels + kHop * kHarmonics);
static_assert(kPerMel == 8 * 5 * 3 && kMelCapacity == 55 && kSourceCapacity == 52);

// All weight offsets are in floats. GGUF ne[0] (tap) varies fastest.
struct Conv {
    size_t weight = 0, bias = 0;
    int taps = 0, inputs = 0, outputs = 0;
};
struct Residual {
    std::array<Conv, 6> conv{};
    std::array<size_t, 6> alpha{};
    int history = 0;
};
struct Stage {
    int rate = 0, stride = 0;
    Conv up, down;
    Residual source;
    std::array<Residual, 3> branches{};
};

struct Weights {
    std::array<Conv, 5> cond{};
    size_t classifier = 0, classifier_bias = 0, linear = 0, linear_bias = 0;
    Conv pre, post;
    std::array<Stage, 3> stages{};
    size_t window = 0, nyquist = 0, cosine = 0, sine = 0;

    // Stage into ordinary host RAM so the device never reads the file mapping.
    std::vector<float> pack(const std::string& path) {
        GGUFFile file(path, GGUFFile::SingleFileOnly{});
        const auto arch = file.meta_s.find("general.architecture");
        if (arch == file.meta_s.end() || arch->second != "causal_hift" || file.tensors.size() != 246)
            throw std::runtime_error("MiniCPM-o vocoder: expected 246 causal_hift tensors");
        auto metadata = [&](const std::string& key, float value) {
            const auto it = file.meta_f.find("causal_hift." + key);
            if (it == file.meta_f.end() || static_cast<float>(it->second) != value)
                throw std::runtime_error("MiniCPM-o vocoder: invalid or missing " + key);
        };
        metadata("nsf_alpha", kSineAmp);
        metadata("nsf_sigma", kNoiseStd);
        metadata("nsf_voiced_threshold", kVoicedThreshold);
        metadata("lrelu_slope", kSlope);
        metadata("audio_limit", kAudioLimit);

        std::vector<float> data;
        data.reserve(83062388 / sizeof(float) + 246 * 16 + 512);
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        auto tensor = [&](const std::string& name, std::initializer_list<int> shape) {
            const TensorInfo& t = file.require(name);
            if (t.type != GGML_F32 || t.n_dims != shape.size() || !t.host_ptr)
                throw std::runtime_error("MiniCPM-o vocoder: wrong type or rank for " + name);
            size_t n = 1, axis = 0;
            for (int dim : shape) {
                if (dim <= 0 || t.ne[axis++] != uint64_t(dim) ||
                    n > std::numeric_limits<size_t>::max() / sizeof(float) / size_t(dim))
                    throw std::runtime_error("MiniCPM-o vocoder: wrong shape for " + name);
                n *= size_t(dim);
            }
            if (t.nbytes != n * sizeof(float) || t.offset % file.alignment != 0)
                throw std::runtime_error("MiniCPM-o vocoder: bad tensor extent for " + name);
            // SingleFileOnly has already checked offset + nbytes against the mapping.
            spans.emplace_back(t.offset, t.offset + t.nbytes);
            const size_t start = (data.size() + 15) & ~size_t(15);
            data.resize(start + n);
            std::memcpy(data.data() + start, t.host_ptr, t.nbytes);
            return start;
        };
        auto conv = [&](const std::string& name, int taps, int in, int out) {
            return Conv{tensor(name + ".weight", {taps, in, out}), tensor(name + ".bias", {out}),
                        taps, in, out};
        };
        auto residual = [&](const std::string& name, int taps, int channels) {
            Residual r;
            for (int j = 0; j < 6; ++j) {
                const std::string suffix = std::to_string(j % 2 + 1) + "." + std::to_string(j / 2);
                r.conv[j] = conv(name + ".convs" + suffix, taps, channels, channels);
                r.alpha[j] = tensor(name + ".activations" + suffix + ".alpha", {channels});
                r.history += (taps - 1) * (j % 2 ? 1 : j + 1);
            }
            return r;
        };
        for (int i = 0; i < 5; ++i)
            cond[i] = conv("f0_predictor.condnet." + std::to_string(2 * i),
                           i ? 3 : 4, i ? 512 : kMelChannels, 512);
        classifier = tensor("f0_predictor.classifier.weight", {512, 1});
        classifier_bias = tensor("f0_predictor.classifier.bias", {1});
        linear = tensor("m_source.l_linear.weight", {kHarmonics, 1});
        linear_bias = tensor("m_source.l_linear.bias", {1});
        pre = conv("conv_pre", 5, kMelChannels, 512);
        post = conv("conv_post", 7, 64, 2 * kBins);
        constexpr int rates[] = {8, 5, 3}, strides[] = {15, 3, 1};
        constexpr int up_taps[] = {16, 11, 7}, down_taps[] = {30, 6, 1};
        constexpr int source_taps[] = {7, 7, 11}, branch_taps[] = {3, 7, 11};
        for (int i = 0; i < 3; ++i) {
            Stage& s = stages[i];
            const int channels = 256 >> i;
            const auto index = std::to_string(i);
            s.rate = rates[i];
            s.stride = strides[i];
            s.up = conv("ups." + index, up_taps[i], 2 * channels, channels);
            s.down = conv("source_downs." + index, down_taps[i], 2 * kBins, channels);
            s.source = residual("source_resblocks." + index, source_taps[i], channels);
            for (int j = 0; j < 3; ++j)
                s.branches[j] = residual("resblocks." + std::to_string(3 * i + j), branch_taps[j], channels);
        }
        if (spans.size() != file.tensors.size())
            throw std::runtime_error("MiniCPM-o vocoder: incomplete tensor directory");
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second)
                throw std::runtime_error("MiniCPM-o vocoder: overlapping tensors");

        // The reference constructs both the periodic Hann and DFT tables in FP32.
        window = data.size();
        nyquist = window + kFft;
        cosine = nyquist + kFft;
        sine = cosine + kBins * kFft;
        data.resize(sine + kBins * kFft);
        for (int n = 0; n < kFft; ++n) {
            data[window + n] = 0.5f - 0.5f * std::cos(2.0f * kPi * float(n) / float(kFft));
            data[nyquist + n] = std::cos(kPi * float(n));
            for (int k = 0; k < kBins; ++k) {
                const float angle = (2.0f * kPi / float(kFft)) * float(k) * float(n);
                data[cosine + k * kFft + n] = std::cos(angle);
                data[sine + k * kFft + n] = std::sin(angle);
            }
        }
        return data;
    }
};

// A time suffix keeps the parent's channel pitch. All kernel operands are
// device pointers, integer geometry and scalars.
struct View {
    const float* data = nullptr;
    int frames = 0, pitch = 0;

    View suffix(int skip) const {
        if (skip < 0 || skip >= frames)
            throw std::logic_error("MiniCPM-o vocoder: invalid time slice");
        return {data + skip, frames - skip, pitch};
    }
};

// The oracle's sum_rows sums rounded FP32 products with a wider accumulator.
// Carry the addition residual in a second float for the pitch and NSF heads.
struct RowSum {
    float sum = 0.0f, residual = 0.0f;
    void add(float x) {
        const float next = sum + x;
        const float part = next - sum;
        residual += (sum - (next - part)) + (x - part);
        sum = next;
    }
    float value() const { return sum + residual; }
};

// Match the oracle build's AVX2 SGEMM reduction for four-time-step tiles.
// im2col is transposed so neighboring work-items read consecutive times.
inline float dot8(const float* x, int pitch, const float* w, int k) {
    float a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0;
    for (int i = 0; i < k; i += 8) {
        const float* row = x + i * pitch;
        a = sycl::fma(row[0], w[i], a);
        b = sycl::fma(row[pitch], w[i + 1], b);
        c = sycl::fma(row[2 * pitch], w[i + 2], c);
        d = sycl::fma(row[3 * pitch], w[i + 3], d);
        e = sycl::fma(row[4 * pitch], w[i + 4], e);
        f = sycl::fma(row[5 * pitch], w[i + 5], f);
        g = sycl::fma(row[6 * pitch], w[i + 6], g);
        h = sycl::fma(row[7 * pitch], w[i + 7], h);
    }
    return ((a + e) + (c + g)) + ((b + f) + (d + h));
}

// The remaining shapes use four eight-wide accumulators and a scalar
// tail in ggml_vec_dot_f32. Fold one lane at a time to bound live registers.
inline float dot_tail(const float* x, int pitch, const float* w, int k) {
    const int end = k / 32 * 32;
    float sum = 0.0f, even = 0.0f;
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        float pair = 0.0f;
        #pragma unroll 1
        for (int lane = j; lane < 8; lane += 4) {
            float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
            for (int i = lane; i < end; i += 32) {
                a = sycl::fma(x[i * pitch], w[i], a);
                b = sycl::fma(x[(i + 8) * pitch], w[i + 8], b);
                c = sycl::fma(x[(i + 16) * pitch], w[i + 16], c);
                d = sycl::fma(x[(i + 24) * pitch], w[i + 24], d);
            }
            pair += (a + c) + (b + d);
        }
        if (j & 1) sum += even + pair;
        else even = pair;
    }
    for (int i = end; i < k; ++i) sum = sycl::fma(x[i * pitch], w[i], sum);
    return sum;
}

}  // namespace detail

class CausalVocoder {
public:
    CausalVocoder() = default;
    CausalVocoder(const CausalVocoder&) = delete;
    CausalVocoder& operator=(const CausalVocoder&) = delete;
    ~CausalVocoder() { free_all(); }

    void load(sycl::queue& q, const std::string& causal_hift_gguf_path, const VocoderConfig& cfg = {}) {
        using namespace detail;
        free_all();
        try {
            const auto packed = weights_.pack(causal_hift_gguf_path);
            staging_.resize(kInputSize);
            q_.emplace(q);
            in_order_ = q.is_in_order();
            // The persistent state, both sides of the history copy, and all
            // block workspaces have fixed maxima independent of turn length.
            constexpr size_t state_count = 2 * (kMelCapacity * kMelChannels + kSourceCapacity * kHop)
                                         + kHarmonics;
            constexpr size_t workspace = state_count + kInputSize + kBlockFrames * (1 + kHarmonics)
                                       + 2 * kBins * kMaxSteps + 4 * kMaxFeatures
                                       + 128 * kMaxSteps + kMaxColumns + kBlockFrames * kHop;
            if (packed.size() > std::numeric_limits<size_t>::max() / sizeof(float) - workspace)
                throw std::overflow_error("MiniCPM-o vocoder: arena size overflow");
            const size_t count = packed.size() + workspace;
            const size_t need_bytes = count * sizeof(float);
            const sycl::device dev = q.get_device();
            if (need_bytes > dev.get_info<sycl::info::device::global_mem_size>())
                throw std::runtime_error("MiniCPM-o vocoder: allocation exceeds device memory");
            if (dev.has(sycl::aspect::ext_intel_free_memory)) {
                constexpr size_t reserve = size_t(512) << 20;
                const size_t avail = dev.get_info<sycl::ext::intel::info::device::free_memory>();
                if (avail < reserve || need_bytes > avail - reserve)
                    throw std::runtime_error("MiniCPM-o vocoder: not enough free device memory");
            }
            arena_ = sycl::malloc_device<float>(count, q);
            if (!arena_) throw std::runtime_error("MiniCPM-o vocoder: device allocation failed");
            bytes_ = need_bytes;
            size_t cursor = packed.size();
            auto take = [&](size_t n) {
                if (n > count - cursor) throw std::logic_error("MiniCPM-o vocoder: scratch overflow");
                cursor += n;
                return arena_ + (cursor - n);
            };
            state_ = take(state_count);
            mel_ = state_;
            mel_next_ = mel_ + kMelChannels * kMelCapacity;
            source_ = mel_next_ + kMelChannels * kMelCapacity;
            source_next_ = source_ + kSourceCapacity * kHop;
            phase_ = source_next_ + kSourceCapacity * kHop;
            input_ = take(kInputSize);
            pitch_ = take(kBlockFrames);
            tones_ = take(kBlockFrames * kHarmonics);
            spectrum_ = take(2 * kBins * kMaxSteps);
            stream_ = take(kMaxFeatures);
            combined_ = take(kMaxFeatures);
            a_ = take(kMaxFeatures);
            b_ = take(kMaxFeatures);
            activation_ = take(128 * kMaxSteps);
            columns_ = take(kMaxColumns);
            pcm_ = take(kBlockFrames * kHop);
            if (cursor != count) throw std::logic_error("MiniCPM-o vocoder: scratch size mismatch");
            copy(arena_, packed.data(), packed.size());
            begin_turn(cfg.default_seed);
        } catch (...) {
            free_all();
            throw;
        }
    }

    void begin_turn(uint32_t seed = 42) {
        if (!loaded()) throw std::logic_error("MiniCPM-o vocoder: load before begin_turn");
        ready_ = false;
        q_->memset(state_, 0, size_t(input_ - state_) * sizeof(float));
        q_->wait_and_throw();
        mel_frames_ = source_frames_ = emitted_ = 0;
        first_chunk_ = true;
        finalized_ = false;
        rng_.seed(seed);
        ready_ = true;
    }

    // Input is channel-major [80,T]. Each call replaces out_pcm. Even the
    // final window first supplies its frames as ordinary non-final blocks.
    void process_mel(const float* mel_bct, int T, bool is_final, std::vector<float>& out_pcm) {
        if (!loaded() || !ready_) throw std::logic_error("MiniCPM-o vocoder: turn is not ready");
        if (T < 0 || (!mel_bct && T != 0))
            throw std::invalid_argument("MiniCPM-o vocoder: invalid mel input");
        if (finalized_) {
            if (T || !is_final) throw std::logic_error("MiniCPM-o vocoder: turn already finalized");
            out_pcm.clear();
            return;
        }
        const int64_t available = int64_t(mel_frames_ - emitted_) + T;
        const int64_t frames = std::max<int64_t>(0, available - (is_final ? 0 : kDelay));
        const int prefix = first_chunk_ && frames && !is_final ? kZeroPrefixSamples : 0;
        const int64_t samples = frames * kHop + prefix;
        if (samples > std::numeric_limits<int>::max() ||
            uint64_t(samples) > out_pcm.max_size() ||
            size_t(T) > std::numeric_limits<size_t>::max() / sizeof(float) / kMelChannels)
            throw std::overflow_error("MiniCPM-o vocoder: window too large");
        for (size_t i = 0; i < size_t(T) * kMelChannels; ++i)
            if (!std::isfinite(mel_bct[i]))
                throw std::invalid_argument("MiniCPM-o vocoder: non-finite mel");

        std::vector<float> output;
        output.reserve(size_t(samples));
        output.resize(size_t(prefix), 0.0f);
        // If device work fails midway, begin_turn must reset phase, RNG and
        // both histories together before this instance can be used again.
        ready_ = false;
        try {
            for (int pos = 0; pos < T; pos += kBlockFrames)
                block(mel_bct + pos, T, std::min(kBlockFrames, T - pos), false, output);
            if (is_final) block(nullptr, 0, 0, true, output);
            q_->wait_and_throw();
            if (output.size() != size_t(samples))
                throw std::logic_error("MiniCPM-o vocoder: incorrect PCM length");
            for (float value : output)
                if (!std::isfinite(value))
                    throw std::runtime_error("MiniCPM-o vocoder: non-finite PCM");
        } catch (...) {
            try { q_->wait(); } catch (...) {}
            throw;
        }
        if (!output.empty()) first_chunk_ = false;
        finalized_ = is_final;
        ready_ = true;
        out_pcm.swap(output);
    }

    void free_all() noexcept {
        if (arena_) {
            try { q_->wait(); } catch (...) {}
            try { sycl::free(arena_, *q_); } catch (...) {}
        }
        arena_ = nullptr;
        bytes_ = 0;
        ready_ = false;
        q_.reset();
        std::vector<float>().swap(staging_);
    }

    size_t vram_bytes() const noexcept { return bytes_; }
    bool loaded() const noexcept { return arena_ != nullptr; }

private:
    using View = detail::View;
    using Conv = detail::Conv;

    std::optional<sycl::queue> q_;
    bool in_order_ = false, ready_ = false, first_chunk_ = true, finalized_ = false;
    detail::Weights weights_;
    std::vector<float> staging_;
    std::mt19937 rng_{42};
    int mel_frames_ = 0, source_frames_ = 0, emitted_ = 0;
    size_t bytes_ = 0;
    float *arena_ = nullptr, *state_ = nullptr;
    float *mel_ = nullptr, *mel_next_ = nullptr, *source_ = nullptr, *source_next_ = nullptr, *phase_ = nullptr;
    float *input_ = nullptr, *pitch_ = nullptr, *tones_ = nullptr, *spectrum_ = nullptr;
    float *stream_ = nullptr, *combined_ = nullptr, *a_ = nullptr, *b_ = nullptr;
    float *activation_ = nullptr, *columns_ = nullptr, *pcm_ = nullptr;

    // Queue-level synchronization also works on queues that discard events.
    void copy(float* dst, const float* src, size_t count) {
        if (!count) return;
        sycl::queue& q = *q_;
        try {
            q.memcpy(dst, src, count * sizeof(float));
            q.wait_and_throw();
        } catch (...) {
            try { q.wait(); } catch (...) {}
            throw;
        }
    }

    template<class Kernel>
    void launch(int count, Kernel kernel) {
        if (count <= 0) throw std::logic_error("MiniCPM-o vocoder: empty kernel range");
        q_->parallel_for(sycl::range<1>(size_t(count)), kernel);
        if (!in_order_) q_->wait_and_throw();
    }

    // im2col consumes the full input before the projection writes to dst,
    // allowing the activation workspace to be reused as its own destination.
    template<bool Pitch = false>
    View convolution(View x, const Conv& layer, float* dst, int stride = 1, int dilation = 1,
                     int left = -1, int right = 0, View skip = {}) {
        using namespace detail;
        const int taps = layer.taps, k = layer.inputs * taps;
        const int reach = dilation * (taps - 1);
        if (left == -1) left = reach;
        const int span = x.frames + left + right - reach - 1;
        if (span < 0 || left < 0 || stride < 1)
            throw std::logic_error("MiniCPM-o vocoder: invalid convolution span");
        const int n = span / stride + 1;
        if (n > kMaxColumns / k || n > kMaxFeatures / layer.outputs ||
            (skip.data && skip.frames != n))
            throw std::logic_error("MiniCPM-o vocoder: invalid convolution shape");
        float* cols = columns_;
        launch(n * k, [=](sycl::id<1> id) {
            const int i = int(id[0]), row = i / n, t = i % n;
            const int at = t * stride + (row % taps) * dilation - left;
            cols[i] = at >= 0 && at < x.frames ? x.data[(row / taps) * x.pitch + at] : 0.0f;
        });
        const float* w = arena_ + layer.weight;
        const float* bias = arena_ + layer.bias;
        launch(n * layer.outputs, [=](sycl::id<1> id) {
            const int i = int(id[0]), oc = i / n, t = i % n;
            const float* row = w + oc * k;
            const float* col = cols + t;
            if constexpr (Pitch) {
                RowSum sum;
                for (int j = 0; j < k; ++j) sum.add(col[j * n] * row[j]);
                const float v = sum.value() + bias[oc];
                dst[i] = v > 0.0f ? v : sycl::expm1(v);
            } else {
                const float sum = (n % 4 == 0 && k % 8 == 0)
                                ? dot8(col, n, row, k) : dot_tail(col, n, row, k);
                const float v = sum + bias[oc];
                dst[i] = skip.data ? skip.data[oc * skip.pitch + t] + v : v;
            }
        });
        return {dst, n, n};
    }

    void predict_f0(int mel_frames, int fresh, bool final) {
        using namespace detail;
        const int skip = std::min(source_frames_, kF0Left);
        const int start = source_frames_ - skip;
        View x{mel_ + start, mel_frames - start, kMelCapacity};
        // k=4 looks ahead three frames. Each of the four k=3 layers
        // consumes up to two past frames, with zero padding only at turn start.
        for (int i = 0; i < 5; ++i) {
            const int history = i == 0 ? 0 : 2;
            const int discard = std::clamp(skip - (4 - i) * history, 0, history);
            x = convolution<true>(x, weights_.cond[i], (i & 1) ? b_ : a_, 1, 1,
                                  history - discard, i == 0 && final ? kF0Right : 0);
        }
        if (x.frames != fresh) throw std::logic_error("MiniCPM-o vocoder: pitch frame mismatch");
        const float* w = arena_ + weights_.classifier;
        const float* bias = arena_ + weights_.classifier_bias;
        float* f0 = pitch_;
        launch(fresh, [=](sycl::id<1> id) {
            const int t = int(id[0]);
            RowSum sum;
            for (int c = 0; c < 512; ++c) sum.add(x.data[c * x.pitch + t] * w[c]);
            f0[t] = sycl::fabs(sum.value() + bias[0]);
        });
    }

    void excite(int frames, const float* noise) {
        using namespace detail;
        const float* f0 = pitch_;
        float* phase = phase_;
        float* tones = tones_;
        // One inclusive cumsum per harmonic per block. The incoming phase
        // is added AFTER scaling the prefix sum, and only the last fraction
        // crosses a block boundary. Each tone is held for the entire hop.
        launch(kHarmonics, [=](sycl::id<1> id) {
            const int h = int(id[0]);
            const float initial = phase[h];
            float sum = 0.0f, fraction = 0.0f;
            for (int t = 0; t < frames; ++t) {
                const float inc = (f0[t] * float(h + 1)) * (1.0f / float(kSampleRate));
                sum += inc - sycl::floor(inc);
                const float cycles = sum * float(kHop) + initial;
                fraction = cycles - sycl::floor(cycles);
                tones[t * kHarmonics + h] = kSineAmp * sycl::sin(2.0f * kPi * fraction);
            }
            phase[h] = fraction;
        });
        const float* linear = arena_ + weights_.linear;
        const float* bias = arena_ + weights_.linear_bias;
        float* dst = source_ + source_frames_ * kHop;
        launch(frames * kHop, [=](sycl::id<1> id) {
            const int s = int(id[0]), t = s / kHop;
            const float voiced = f0[t] > kVoicedThreshold ? 1.0f : 0.0f;
            const float amplitude = voiced * kNoiseStd + (1.0f - voiced) * (kSineAmp / 3.0f);
            RowSum sum;
            for (int h = 0; h < kHarmonics; ++h) {
                const float value = tones[t * kHarmonics + h] * voiced + noise[s * kHarmonics + h] * amplitude;
                sum.add(value * linear[h]);
            }
            dst[s] = sycl::tanh(sum.value() + bias[0]);
        });
    }

    View stft(int frames, bool final) {
        using namespace detail;
        const int samples = frames * kHop;
        // The non-final crop is 480 spectral steps (four mel frames).
        // Reflect about the original signal endpoints before cropping.
        const int steps = samples / kStride + 1 - (final ? 0 : kHop);
        if (steps <= 0 || steps > kMaxSteps)
            throw std::logic_error("MiniCPM-o vocoder: invalid STFT extent");
        const float* src = source_;
        const float* window = arena_ + weights_.window;
        const float* cosine = arena_ + weights_.cosine;
        const float* sine = arena_ + weights_.sine;
        float* spec = spectrum_;
        launch(steps * kBins, [=](sycl::id<1> id) {
            const int i = int(id[0]), t = i % steps, k = i / steps;
            float real = 0.0f, imag = 0.0f;
            for (int n = 0; n < kFft; ++n) {
                int at = t * kStride + n - kPad;
                if (at < 0) at = -at;
                if (at >= samples) at = 2 * (samples - 1) - at;
                const float v = src[at] * window[n];
                real = sycl::fma(v, cosine[k * kFft + n], real);
                imag = sycl::fma(v, sine[k * kFft + n], imag);
            }
            spec[i] = real;
            spec[i + kBins * steps] = -imag;
        });
        return {spec, steps, steps};
    }

    void istft(View x, int skip, int count, bool final) {
        using namespace detail;
        const int steps = x.frames;
        // The inverse crop is a further 480 PCM samples on non-final blocks.
        if (skip < 0 || count <= 0 || count > kBlockFrames * kHop ||
            count + skip != (steps - 1) * kStride - (final ? 0 : kHop))
            throw std::logic_error("MiniCPM-o vocoder: invalid ISTFT extent");
        const float* window = arena_ + weights_.window;
        const float* nyquist = arena_ + weights_.nyquist;
        const float* cosine = arena_ + weights_.cosine;
        const float* sine = arena_ + weights_.sine;
        float* spec = spectrum_;
        launch(steps * kBins, [=](sycl::id<1> id) {
            const int i = int(id[0]);
            const float magnitude = sycl::clamp(sycl::exp(x.data[i]), 0.0f, 100.0f);
            const float angle = sycl::sin(x.data[i + steps * kBins]);
            spec[i] = magnitude * sycl::cos(angle);
            spec[i + steps * kBins] = magnitude * sycl::sin(angle);
        });
        float* time = a_;
        launch(steps * kFft, [=](sycl::id<1> id) {
            const int i = int(id[0]), t = i % steps, n = i / steps;
            float real = 0.0f, imag = 0.0f;
            for (int k = 1; k < kBins - 1; ++k) {
                real = sycl::fma(spec[k * steps + t], cosine[k * kFft + n], real);
                imag = sycl::fma(spec[(k + kBins) * steps + t], sine[k * kFft + n], imag);
            }
            const float dc_nyq = spec[t] + spec[(kBins - 1) * steps + t] * nyquist[n];
            const float sample = (dc_nyq + 2.0f * (real - imag)) * (1.0f / float(kFft));
            time[i] = sample * window[n];
        });
        // The identity transposed convolution is an ordered overlap-add.
        // History regenerates all contributing frames, including the left
        // overlap. Trim eight samples per side and emit only the new suffix.
        float* pcm = pcm_;
        launch(count, [=](sycl::id<1> id) {
            const int i = int(id[0]), pos = i + skip + kPad;
            const int first = sycl::max(0, pos / kStride - (kFft / kStride - 1));
            const int last = sycl::min(steps - 1, pos / kStride);
            float sum = 0.0f, norm = 0.0f;
            for (int t = first; t <= last; ++t) {
                const int n = pos - t * kStride;
                sum += time[n * steps + t];
                norm += window[n] * window[n];
            }
            const float v = sum / sycl::clamp(norm, 1.0e-8f, 1.0e30f);
            pcm[i] = sycl::clamp(v, -kAudioLimit, kAudioLimit);
        });
    }

    View leaky_repeat(View x, int channels, int rate, float slope) {
        const int n = x.frames * rate;
        if (n > 128 * detail::kMaxSteps / channels)
            throw std::logic_error("MiniCPM-o vocoder: upsample overflow");
        float* dst = activation_;
        launch(channels * n, [=](sycl::id<1> id) {
            const int i = int(id[0]);
            const float v = x.data[(i / n) * x.pitch + (i % n) / rate];
            dst[i] = (v > 0.0f ? v : 0.0f) + slope * (v < 0.0f ? v : 0.0f);
        });
        return {dst, n, n};
    }

    View snake(View x, int channels, size_t alpha_offset) {
        const float* alpha = arena_ + alpha_offset;
        float* dst = activation_;
        const int n = x.frames;
        launch(channels * n, [=](sycl::id<1> id) {
            const int i = int(id[0]), c = i / n;
            const float v = x.data[c * x.pitch + i % n], a = alpha[c];
            const float s = sycl::sin(v * a);
            dst[i] = v + (s * s) / (a + 1.0e-9f);
        });
        return {dst, n, n};
    }

    // Work backward to retain exactly the input suffix each convolution
    // needs. Both sides of each residual add start at the same time.
    View residual(View x, const detail::Residual& r, int skip) {
        const int channels = r.conv[0].inputs;
        int remaining = r.history;
        int start = std::max(0, skip - remaining);
        x = x.suffix(start);
        for (int j = 0; j < 6; j += 2) {
            const int dilation = j + 1;
            const int first = (r.conv[j].taps - 1) * dilation, second = r.conv[j + 1].taps - 1;
            remaining -= first;
            const int mid = std::max(0, skip - remaining);
            remaining -= second;
            const int next = std::max(0, skip - remaining);
            View h = snake(x, channels, r.alpha[j]);
            h = convolution(h, r.conv[j], activation_, 1, dilation, first - (mid - start));
            h = snake(h, channels, r.alpha[j + 1]);
            // Inputs to the first pair are in combined_ or b_. Subsequent
            // pairs alternate buffers so the skip view is always immutable.
            x = convolution(h, r.conv[j + 1], j == 2 ? b_ : a_, 1, 1, second - (next - mid),
                            0, x.suffix(next - start));
            start = next;
        }
        return x;
    }

    void decode(int frames, int count, bool final) {
        using namespace detail;
        const View spec = stft(frames, final);
        // Times are relative to the common history origin, in each scale's
        // own units. Include the post-conv taps and four overlapping windows.
        struct Start { int input, source, output; };
        std::array<Start, 3> starts{};
        const int post_history = kFft / kStride + weights_.post.taps - 1;
        int needed = std::max(0, emitted_ * kPerMel - post_history);
        for (int i = 2; i >= 0; --i) {
            const Stage& s = weights_.stages[i];
            Start& start = starts[i];
            start.output = needed;
            start.input = std::max(0, needed - s.branches[2].history);  // longest, k=11
            start.source = std::max(0, start.input - s.source.history - int(s.stride > 1));
            const int up_left = s.up.taps - 1 + int(i == 2);
            needed = std::max(0, start.input - up_left) / s.rate;
        }
        const int skip = emitted_ * kHop - starts[2].output * kStride;
        const View mel{mel_, frames, kMelCapacity};
        View x = convolution(mel.suffix(needed), weights_.pre, stream_, 1, 1, 0, final ? 4 : 0);
        int previous = needed;
        for (int i = 0; i < 3; ++i) {
            const Stage& s = weights_.stages[i];
            const Start start = starts[i];
            const int channels = s.up.outputs;
            // O5 uses nearest repeats followed by an ordinary causal
            // convolution with weights [out][in][tap].
            const View repeated = leaky_repeat(x, s.up.inputs, s.rate, kSlope);
            const View up = convolution(repeated, s.up, stream_);
            View src = convolution(spec.suffix(start.source * s.stride), s.down, b_,
                                   s.stride, 1, s.stride - 1);
            src = residual(src, s.source, start.input - start.source);
            const int offset = start.input - previous * s.rate;
            const bool reflect = i == 2;
            const int n = src.frames;
            if (offset < 0 || up.frames + int(reflect) - offset != n || (reflect && up.frames < 2))
                throw std::logic_error("MiniCPM-o vocoder: source alignment mismatch");
            float* combined = combined_;
            launch(channels * n, [=](sycl::id<1> id) {
                const int j = int(id[0]), c = j / n, t = j % n;
                const int at = t + offset - int(reflect);
                // One left reflection at the last scale, before the suffix.
                combined[j] = up.data[c * up.pitch + (at < 0 ? 1 : at)] + src.data[j];
            });
            const View input{combined, n, n};
            float* sum = stream_;
            for (int j = 0; j < 3; ++j) {
                const View h = residual(input, s.branches[j], start.output - start.input);
                launch(channels * h.frames, [=](sycl::id<1> id) {
                    const int k = int(id[0]);
                    const float v = j == 0 ? h.data[k] : sum[k] + h.data[k];
                    sum[k] = j == 2 ? v * (1.0f / 3.0f) : v;
                });
                x = {sum, h.frames, h.frames};
            }
            previous = start.output;
        }
        x = leaky_repeat(x, weights_.post.inputs, 1, 0.01f);
        x = convolution(x, weights_.post, b_);
        istft(x, skip, count, final);
    }

    void retain(int mel, int source, int emitted) {
        using namespace detail;
        // Both histories have the same origin: emitted-31 is always
        // earlier than source-8. Keep at most 39 mel and 36 source frames.
        const int drop = std::max(0, emitted - kDecoderHistory);
        mel_frames_ = mel - drop;
        source_frames_ = source - drop;
        emitted_ = emitted - drop;
        if (mel_frames_ > kMelCapacity - kBlockFrames || source_frames_ > kSourceCapacity - kBlockFrames)
            throw std::logic_error("MiniCPM-o vocoder: history overflow");
        if (!drop) return;
        const int m = mel_frames_, samples = source_frames_ * kHop;
        const float *old_mel = mel_, *old_src = source_;
        float *new_mel = mel_next_, *new_src = source_next_;
        launch(m * kMelChannels + samples, [=](sycl::id<1> id) {
            const int i = int(id[0]);
            if (i < samples) {
                new_src[i] = old_src[i + drop * kHop];
            } else {
                const int j = i - samples;
                const int at = (j / m) * kMelCapacity + j % m;
                new_mel[at] = old_mel[at + drop];
            }
        });
        std::swap(mel_, mel_next_);
        std::swap(source_, source_next_);
    }

    void block(const float* mel, int pitch, int fresh, bool final, std::vector<float>& out) {
        using namespace detail;
        const int received = mel_frames_ + fresh;
        const int source = std::max(source_frames_, received - (final ? 0 : kF0Right));
        const int added = source - source_frames_;
        const int emitted = std::max(emitted_, source - (final ? 0 : kDecoderRight));
        const int samples = (emitted - emitted_) * kHop;
        if (fresh < 0 || fresh > kBlockFrames || received > kMelCapacity ||
            source > kSourceCapacity || added > kBlockFrames || samples > kBlockFrames * kHop)
            throw std::logic_error("MiniCPM-o vocoder: invalid block size");

        // One host upload per block. Only newly generated source frames
        // consume draws, ordered [frame][sample within hop][harmonic].
        const int mel_size = fresh * kMelChannels;
        const int noise_size = added * kHop * kHarmonics;
        if (fresh) {
            for (int c = 0; c < kMelChannels; ++c)
                std::copy_n(mel + size_t(c) * pitch, fresh, staging_.data() + c * fresh);
        }
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        for (int j = 0; j < noise_size; ++j) staging_[mel_size + j] = uniform(rng_);
        copy(input_, staging_.data(), size_t(mel_size + noise_size));
        if (fresh) {
            float* dst = mel_ + mel_frames_;
            const float* src = input_;
            launch(mel_size, [=](sycl::id<1> id) {
                const int i = int(id[0]);
                dst[(i / fresh) * kMelCapacity + i % fresh] = src[i];
            });
        }
        if (added) {
            predict_f0(received, added, final);
            excite(added, input_ + mel_size);
        }
        if (samples) {
            decode(source, samples, final);
            const size_t pos = out.size();
            if (size_t(samples) > out.max_size() - pos)
                throw std::overflow_error("MiniCPM-o vocoder: PCM allocation overflow");
            out.resize(pos + size_t(samples));
            copy(out.data() + pos, pcm_, size_t(samples));
        }
        retain(received, source, emitted);
    }
};

}  // namespace b70::minicpmo_vocoder

#endif  // B70_MINICPMO_CPU_ONLY
