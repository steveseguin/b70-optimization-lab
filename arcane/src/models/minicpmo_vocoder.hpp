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
static constexpr int kBlockFrames = 50;  // one whole O5 window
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
#include <type_traits>
#include <utility>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>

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
// A final block also drains what earlier blocks withheld: up to three source
// frames and eight PCM frames on top of its own kBlockFrames.
constexpr int kBlockSource = kBlockFrames + kF0Right;
constexpr int kBlockPcm = kBlockFrames + kDelay;
constexpr int kMelCapacity = kDecoderHistory + kBlockPcm;
constexpr int kSourceCapacity = kDecoderHistory + kDecoderRight + kBlockSource;
constexpr int kMaxSteps = kSourceCapacity * kPerMel + 1;
// Rows that a 2D block message touches. BMG-G31 needs a 64-byte aligned base and
// a pitch in whole 16-byte units; with any other pitch it silently returns wrong
// rows. A surface is also never narrower than 64 bytes, so short windows get 16
// columns. Columns from n up to the pitch are padding that no result depends on.
constexpr int aligned_pitch(int n) { return n < 16 ? 16 : (n + 3) & ~3; }
constexpr size_t cache_line(size_t floats) { return (floats + 15) & ~size_t(15); }
constexpr int kMaxPitch = aligned_pitch(kMaxSteps);
constexpr int kMaxFeatures = kMaxPitch * 64;
constexpr int kMaxActivation = kMaxPitch * 128;
constexpr int kInputSize = kBlockFrames * kMelChannels + kBlockSource * kHop * kHarmonics;
static_assert(kPerMel == 8 * 5 * 3 && kMelCapacity == 89 && kSourceCapacity == 89 &&
              kBlockSource == 53 && kBlockPcm == 58 && kMaxSteps == 10681 && kMaxPitch == 10684);
// The NSF phase sum restarts every 16 mel frames, as in the qualified 16-frame
// schedule. A window longer than one block is cut on this cadence as well.
constexpr int kPhaseFrames = 16;
constexpr int kLongBlock = kBlockFrames / kPhaseFrames * kPhaseFrames;
constexpr int kSimd = 16;
constexpr int kConvGroups = 4;                  // sub-groups per work-group
constexpr int kGroup = kConvGroups * kSimd;     // 64 work-items

// icpx does not accept [[sycl::reqd_sub_group_size(16)]] next to a properties
// list, so the sub-group size and the GRF mode are both properties.
inline auto simd16_grf128() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
}

// Output channels per sub-group of an FP32 convolution. A BMG-G31 runs 2048
// sub-groups at once, and the 256-channel first stage has at most 712 steps, so
// it uses four. The later stages have 5 to 15 times as many steps, and eight
// channels halve their loads per multiply-add.
constexpr int kSmallTile = 4, kLargeTile = 8;
constexpr int kStageTile[] = {kSmallTile, kLargeTile, kLargeTile};

// XMX convolutions: a thread owns 16 output channels by 16 times.
constexpr int kXmxOutputs = 16;
constexpr int kXmxStep = 256;            // halfs per 8 outputs, 16 inputs, one tap
constexpr float kXmxLoScale = 2048.0f;   // FP16 has 11 significant bits
static_assert(sizeof(sycl::half) == 2 && sizeof(float) == 4);

// All weight offsets are in floats. FP32 weights are stored as
// [output / tile][input][tap][output % tile] with zero rows up to a whole tile,
// so the weights of one tap for a whole sub-group are contiguous. XMX weights
// are two halfs per parameter, in the space of the one float they replace:
// [output / 16][input / 16][tap][output / 8 % 2][hi, lo][output % 8][input % 16].
struct Conv {
    size_t weight = 0, bias = 0;
    int taps = 0, inputs = 0, outputs = 0, tile = 0;
    bool xmx = false;
    bool padded = false;  // the result has aligned_pitch rows, for a later 2D block load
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
        data.reserve(83062388 / sizeof(float) + 246 * 16 + 8192);
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        auto locate = [&](const std::string& name, std::initializer_list<int> shape) {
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
            return std::pair<const uint8_t*, size_t>(t.host_ptr, n);
        };
        // Every tensor starts on a 64-byte line. The padding is zero.
        auto reserve = [&](size_t n) {
            const size_t start = (data.size() + 15) & ~size_t(15);
            data.resize(start + n);
            return start;
        };
        auto tensor = [&](const std::string& name, std::initializer_list<int> shape) {
            const auto [src, n] = locate(name, shape);
            const size_t start = reserve(n);
            std::memcpy(data.data() + start, src, n * sizeof(float));
            return start;
        };
        auto conv = [&](const std::string& name, int taps, int in, int out, int tile) {
            const size_t rows = size_t(out + tile - 1) / tile * tile, k = size_t(in) * taps;
            const uint8_t* src = locate(name + ".weight", {taps, in, out}).first;
            const size_t weight = reserve(rows * k);
            for (size_t oc = 0; oc < size_t(out); ++oc) {
                float* dst = data.data() + weight + oc / tile * tile * k + oc % tile;
                for (size_t j = 0; j < k; ++j)
                    std::memcpy(dst + j * tile, src + (oc * k + j) * sizeof(float), sizeof(float));
            }
            const uint8_t* bias_src = locate(name + ".bias", {out}).first;
            const size_t bias = reserve(rows);
            std::memcpy(data.data() + bias, bias_src, size_t(out) * sizeof(float));
            return Conv{weight, bias, taps, in, out, tile};
        };
        // w = hi + lo / 2048 with both parts in FP16. The halfs are copied as bytes;
        // nothing ever reads these slots as floats.
        auto conv_xmx = [&](const std::string& name, int taps, int in, int out) {
            if (in % 16 || out % kXmxOutputs)
                throw std::runtime_error("MiniCPM-o vocoder: channels do not fit the XMX tiles for " + name);
            const uint8_t* src = locate(name + ".weight", {taps, in, out}).first;
            const size_t weight = reserve(size_t(out) * in * taps);
            float* const packed = data.data() + weight;
            for (int oc = 0; oc < out; ++oc) {
                for (int ic = 0; ic < in; ++ic) {
                    for (int tap = 0; tap < taps; ++tap) {
                        float value;
                        std::memcpy(&value, src + ((size_t(oc) * in + ic) * taps + tap) * sizeof(float), sizeof(float));
                        if (!(std::fabs(value) <= 65504.0f))
                            throw std::runtime_error("MiniCPM-o vocoder: weight outside the FP16 range in " + name);
                        const sycl::half hi(value);
                        const sycl::half lo((value - static_cast<float>(hi)) * kXmxLoScale);
                        const size_t step = (size_t(oc / 16) * (in / 16) + ic / 16) * taps + tap;
                        const size_t at = (step * 2 + oc / 8 % 2) * kXmxStep + size_t(oc % 8) * 16 + ic % 16;
                        // Two halfs per float slot; hi and lo are 128 halfs apart.
                        const auto put = [&](size_t index, sycl::half h) {
                            uint8_t pair[sizeof(float)];
                            std::memcpy(pair, packed + index / 2, sizeof(pair));
                            std::memcpy(pair + index % 2 * sizeof(h), &h, sizeof(h));
                            std::memcpy(packed + index / 2, pair, sizeof(pair));
                        };
                        put(at, hi);
                        put(at + 128, lo);
                    }
                }
            }
            const size_t bias = tensor(name + ".bias", {out});
            return Conv{weight, bias, taps, in, out, kXmxOutputs, true, true};
        };
        auto residual = [&](const std::string& name, int taps, int channels) {
            Residual r;
            for (int j = 0; j < 6; ++j) {
                const std::string suffix = std::to_string(j % 2 + 1) + "." + std::to_string(j / 2);
                r.conv[j] = conv_xmx(name + ".convs" + suffix, taps, channels, channels);
                r.alpha[j] = tensor(name + ".activations" + suffix + ".alpha", {channels});
                r.history += (taps - 1) * (j % 2 ? 1 : j + 1);
            }
            return r;
        };
        for (int i = 0; i < 5; ++i)
            cond[i] = conv("f0_predictor.condnet." + std::to_string(2 * i),
                           i ? 3 : 4, i ? 512 : kMelChannels, 512, kSmallTile);
        classifier = tensor("f0_predictor.classifier.weight", {512, 1});
        classifier_bias = tensor("f0_predictor.classifier.bias", {1});
        linear = tensor("m_source.l_linear.weight", {kHarmonics, 1});
        linear_bias = tensor("m_source.l_linear.bias", {1});
        pre = conv("conv_pre", 5, kMelChannels, 512, kSmallTile);
        post = conv("conv_post", 7, 64, 2 * kBins, kLargeTile);
        constexpr int rates[] = {8, 5, 3}, strides[] = {15, 3, 1};
        constexpr int up_taps[] = {16, 11, 7}, down_taps[] = {30, 6, 1};
        constexpr int source_taps[] = {7, 7, 11}, branch_taps[] = {3, 7, 11};
        for (int i = 0; i < 3; ++i) {
            Stage& s = stages[i];
            const int channels = 256 >> i;
            const auto index = std::to_string(i);
            s.rate = rates[i];
            s.stride = strides[i];
            s.up = conv_xmx("ups." + index, up_taps[i], 2 * channels, channels);
            s.down = conv("source_downs." + index, down_taps[i], 2 * kBins, channels, kStageTile[i]);
            s.down.padded = true;  // the residual skip of the first source pair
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

// A time suffix keeps the parent's channel pitch and remembers how many columns
// it dropped: a 2D block load needs the aligned start of the parent, not data.
// All kernel operands are device pointers, integer geometry and scalars.
struct View {
    const float* data = nullptr;
    int frames = 0, pitch = 0, column = 0;

    const float* base() const { return data - column; }
    View suffix(int skip) const {
        if (skip < 0 || skip >= frames)
            throw std::logic_error("MiniCPM-o vocoder: invalid time slice");
        return {data + skip, frames - skip, pitch, column + skip};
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

inline void accumulate(float& sum, float x, float w) { sum = sycl::fma(x, w, sum); }
inline void accumulate(RowSum& sum, float x, float w) { sum.add(x * w); }
inline float total(float sum) { return sum; }
inline float total(const RowSum& sum) { return sum.value(); }

// Calls f(integral_constant<int, 0..N-1>). Accumulator indices are compile-time
// constants, so the small arrays stay in registers instead of private memory.
template<int... I, class F>
inline void unroll_sequence(std::integer_sequence<int, I...>, const F& f) {
    (f(std::integral_constant<int, I>{}), ...);
}
template<int N, class F>
inline void unroll(const F& f) { unroll_sequence(std::make_integer_sequence<int, N>{}, f); }

// Elementwise kernels: k(i) for i in [0, count), padded to whole work-groups.
template<class Kernel>
struct ElementKernel {
    Kernel kernel;
    int count;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }
    void operator()(sycl::nd_item<1> item) const {
        const int i = static_cast<int>(item.get_global_linear_id());
        if (i >= count) return;
        kernel(i);
    }
};

// N floats at an address that every lane shares.
template<int N>
inline sycl::vec<float, N> load_uniform(const float* p) {
    sycl::vec<float, N> v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                       sycl::access::decorated::no>(p));
    return v;
}
// One float per lane, p[lane], from an address that every lane shares.
inline float load_lanes(const sycl::sub_group& sg, const float* p) {
    namespace sx = sycl::ext::oneapi::experimental;
    constexpr sx::properties striped{sx::data_placement_striped, sx::contiguous_memory, sx::full_group};
    float v = 0.0f;
    sx::group_load(sg, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                sycl::access::decorated::yes>(p), v, striped);
    return v;
}

inline float snake_value(float v, float a) {
    const float s = sycl::sin(v * a);
    return v + (s * s) / (a + 1.0e-9f);
}

// Direct FP32 Conv1d for the pitch predictor, conv_pre, source_downs and
// conv_post. A sub-group owns Tile output channels by 16 consecutive times: x is
// read per lane, the weights are uniform loads shared by all lanes. Pitch keeps
// the compensated sum and ELU of the F0 condnet.
//
// Both input paths add the products in the same order, so they give the same
// bits. The interior path has no bounds test: every tap of all 16 lanes is
// inside x. The last tile starts at n - 16 instead of running past the end;
// the lanes it shares with its neighbour compute but do not store.
template<bool Pitch, int Taps, int Tile, int Stride = 1>
struct ConvKernel {
    static_assert(!Pitch || Stride == 1);
    // The interior path reads two taps of weights at once. With an odd tap count
    // it takes input channels in pairs, which keeps those loads aligned to their size.
    static constexpr int kInputs = Taps % 2 ? 2 : 1;
    using Sum = std::conditional_t<Pitch, RowSum, float>;
    const float* x;
    const float* weight;
    const float* bias;
    float* dst;
    int x_frames, x_pitch, dst_pitch, n;
    int inputs, outputs, dilation, left;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return simd16_grf128(); }

    // first: input time of tap 0 in lane 0, the same for the whole sub-group.
    void interior(const sycl::sub_group& sg, int lane, int first, const float* w, Sum (&acc)[Tile]) const {
        for (int cin = 0; cin < inputs; cin += kInputs) {
            const float* channel = x + static_cast<size_t>(cin) * x_pitch + first;
            const float* rows = w + static_cast<size_t>(cin) * (Taps * Tile);
            unroll<kInputs * Taps / 2>([&](auto pair) {
                const auto wv = load_uniform<2 * Tile>(rows + int(pair) * 2 * Tile);
                unroll<2>([&](auto half) {
                    constexpr int j = 2 * decltype(pair)::value + decltype(half)::value;
                    const float* at = channel + (j / Taps) * x_pitch + (j % Taps) * dilation;
                    float xv;
                    if constexpr (Stride == 1) xv = load_lanes(sg, at);
                    else xv = at[lane * Stride];
                    unroll<Tile>([&](auto m) { accumulate(acc[m], xv, wv[int(half) * Tile + int(m)]); });
                });
            });
        }
    }

    // Reads outside x count as zero. The index is clamped, so the load itself
    // is always valid and needs no branch. Only a few tiles come here; leaving
    // the tap loop rolled keeps the per-tap indices out of the register file.
    void edge(int first, const float* w, Sum (&acc)[Tile]) const {
        for (int cin = 0; cin < inputs; ++cin) {
            const float* channel = x + static_cast<size_t>(cin) * x_pitch;
            const float* rows = w + static_cast<size_t>(cin) * (Taps * Tile);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (int tap = 0; tap < Taps; ++tap) {
                const int at = first + tap * dilation;
                const float raw = channel[sycl::clamp(at, 0, x_frames - 1)];
                const float xv = at >= 0 && at < x_frames ? raw : 0.0f;
                const auto wv = load_uniform<Tile>(rows + tap * Tile);
                unroll<Tile>([&](auto m) { accumulate(acc[m], xv, wv[int(m)]); });
            }
        }
    }

    void operator()(sycl::nd_item<2> item) const {
        const sycl::sub_group sg = item.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int block = static_cast<int>(item.get_group(0)) * kConvGroups + sg_id;
        const int oc0 = block * Tile;
        // Uniform across the sub-group; there is no barrier or collective.
        if (oc0 >= outputs) return;
        const int owned = static_cast<int>(item.get_group(1)) * kSimd;
        const int t0 = sycl::max(0, sycl::min(owned, n - kSimd));
        const int t = t0 + lane;
        const int first = t0 * Stride - left;
        const float* w = weight + static_cast<size_t>(oc0) * inputs * Taps;

        Sum acc[Tile] = {};
        if constexpr (Pitch) {
            edge(first + lane, w, acc);
        } else {
            const int last = first + (kSimd - 1) * Stride + (Taps - 1) * dilation;
            if (n >= kSimd && first >= 0 && last < x_frames) interior(sg, lane, first, w, acc);
            else edge(first + lane * Stride, w, acc);
        }
        if (t < owned || t >= n) return;
        const auto offset = load_uniform<Tile>(bias + oc0);
        unroll<Tile>([&](auto m) {
            const int oc = oc0 + int(m);
            if (oc < outputs) {
                float* out = dst + static_cast<size_t>(oc) * dst_pitch + t;
                const float v = total(acc[m]) + offset[int(m)];
                if constexpr (Pitch) *out = v > 0.0f ? v : sycl::expm1(v);
                else *out = v;
            }
        });
    }
};

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// What an XMX convolution does with sum + bias + skip. Add and Average collect
// the three residual branches in dst.
enum Epilogue : int { Store = 0, Snake = 1, Add = 2, Average = 3 };

// sin(z)^2 with FP32 quality. The hardware sine only promises 8e-4 absolute. The
// square has period pi, so the reduction to [-pi/2, pi/2] needs no quadrants.
ESIMD_INLINE es::simd<float, 16> sin_squared(es::simd<float, 16> z) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 16> k = es::rnde<float>(es::simd<float, 16>(z * 0.318309886183790672f));
    es::simd<float, 16> r = z - k * 3.140625f;
    r = r - k * 9.67502593994140625e-4f;
    r = r - k * 1.509957990978376432e-7f;
    const es::simd<float, 16> q = r * r;
    es::simd<float, 16> p = q * -2.50521083854417188e-8f + 2.75573192239858907e-6f;
    p = p * q - 1.98412698412698413e-4f;
    p = p * q + 8.33333333333333333e-3f;
    p = p * q - 1.66666666666666667e-1f;
    const es::simd<float, 16> s = r + r * q * p;
    return s * s;
}

// Conv1d on XMX, 16 output channels by 16 times per thread. Weights and
// activations are split into v = hi + lo / 2048 with FP16 parts, and three DPAS
// passes accumulate in FP32:
//   acc_hi += w_hi x_hi;  acc_lo += w_lo x_hi + w_hi x_lo;  v = acc_hi + acc_lo / 2048
// This is closer to the FP64 result than the FP32 kernel (Wave-75M5F probe) and
// holds for |x|, |w| <= 65504. The split needs -fp-model=precise.
//
// 2D block loads return zero left of column 0, which is the causal padding. The
// epilogue and the tap count are runtime values, so one kernel serves every layer.
struct XmxConv2x1Dual {
    using Tile = es::simd<float, 128>;  // [8 outputs][16 times]
    using Half = sycl::half;
    // One 2D block surface. Extents are encoded as the message wants them, minus one.
    struct Surface {
        unsigned width, height, pitch;
        static Surface of(int columns, int rows, int row_pitch) {
            return {unsigned(std::max(columns, 16)) * 4u - 1u, unsigned(rows) - 1u, unsigned(row_pitch) * 4u - 1u};
        }
    };
    const float* x;
    const Half* weight;
    const float *bias, *skip, *alpha;  // skip is optional, alpha is for Snake only
    float* dst;
    Surface x_surface, skip_surface, dst_surface;
    int skip_column, inputs, taps, dilation, left, epilogue;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }

    template<int Rows>
    static ESIMD_INLINE es::simd<float, Rows * 16> load(const float* p, Surface s, int column,
                                                        int row) SYCL_ESIMD_FUNCTION {
        return esx::lsc_load_2d<float, 16, Rows>(p, s.width, s.height, s.pitch, column, row);
    }

    // [16 inputs][16 times] to the VNNI order of DPAS, in two halfs.
    static ESIMD_INLINE void split(es::simd<float, 256> f, es::simd<Half, 256>& hi,
                                   es::simd<Half, 256>& lo) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int at = (r / 2) * 32 + r % 2;
            const es::simd<float, 16> v = f.template select<16, 1>(r * 16).read();
            const es::simd<Half, 16> h = es::convert<Half>(v);
            es::simd<float, 16> rest = v - es::convert<float>(h);
            rest *= kXmxLoScale;
            const es::simd<Half, 16> l = es::convert<Half>(rest);
            hi.template select<16, 2>(at) = h;
            lo.template select<16, 2>(at) = l;
        }
    }

    ESIMD_INLINE void finish(Tile v, int oc, int t) const SYCL_ESIMD_FUNCTION {
        constexpr es::properties align4{es::alignment<4>};
        const es::simd<float, 8> b = es::block_load<float, 8>(bias + oc, align4);
#pragma unroll
        for (int r = 0; r < 8; ++r) v.template select<16, 1>(r * 16) += float(b[r]);
        if (skip) v += load<8>(skip, skip_surface, skip_column + t, oc);
        if (epilogue == Snake) {
            const es::simd<float, 8> a = es::block_load<float, 8>(alpha + oc, align4);
            const es::simd<float, 8> inverse = 1.0f / es::simd<float, 8>(a + 1.0e-9f);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const es::simd<float, 16> u = v.template select<16, 1>(r * 16).read();
                v.template select<16, 1>(r * 16) = u + sin_squared(u * float(a[r])) * float(inverse[r]);
            }
        } else if (epilogue >= Add) {
            v += load<8>(dst, dst_surface, t, oc);
            if (epilogue == Average) v *= 1.0f / 3.0f;
        }
        // The message drops columns past the surface, so the last tile needs no special
        // case. With n < 16 the surface is 16 wide and the extra lanes land in row padding.
        esx::lsc_store_2d<float, 16, 8>(dst, dst_surface.width, dst_surface.height, dst_surface.pitch, t, oc, v);
    }

    void operator()(sycl::nd_item<2> item) const SYCL_ESIMD_KERNEL {
        constexpr es::properties align64{es::alignment<64>};
        const int block = static_cast<int>(item.get_group(0));
        const int oc0 = block * kXmxOutputs, t0 = static_cast<int>(item.get_group(1)) * 16;
        const Half* w = weight + size_t(block) * size_t(inputs / 16) * size_t(taps) * size_t(2 * kXmxStep);

        Tile hi_sum[2], lo_sum[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            hi_sum[m] = 0.0f;
            lo_sum[m] = 0.0f;
        }
        // Taps are innermost: all taps of 16 input channels read the same few lines of x.
        for (int ic = 0; ic < inputs; ic += 16) {
            for (int tap = 0; tap < taps; ++tap, w += 2 * kXmxStep) {
                es::simd<Half, 256> x_hi, x_lo;
                split(load<16>(x, x_surface, t0 - left + tap * dilation, ic), x_hi, x_lo);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    es::simd<Half, 256> both = es::block_load<Half, 256>(w + m * kXmxStep, align64);
                    const es::simd<Half, 128> w_hi = both.template select<128, 1>(0).read();
                    const es::simd<Half, 128> w_lo = both.template select<128, 1>(128).read();
                    hi_sum[m] = xmx::dpas<8, 8, float>(hi_sum[m], x_hi, w_hi);
                    lo_sum[m] = xmx::dpas<8, 8, float>(lo_sum[m], x_hi, w_lo);
                    lo_sum[m] = xmx::dpas<8, 8, float>(lo_sum[m], x_lo, w_hi);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const Tile v = hi_sum[m] + lo_sum[m] * (1.0f / kXmxLoScale);
            finish(v, oc0 + m * 8, t0);
        }
    }
};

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
            // Each one starts on a 64-byte line, as the 2D block messages need.
            constexpr size_t workspace = cache_line(state_count) + cache_line(kInputSize)
                                       + cache_line(kBlockSource) + cache_line(kBlockSource * kHarmonics)
                                       + cache_line(2 * kBins * kMaxSteps) + 5 * cache_line(kMaxFeatures)
                                       + cache_line(kMaxActivation) + cache_line(kBlockPcm * kHop);
            if (packed.size() > std::numeric_limits<size_t>::max() / sizeof(float) - workspace - 16)
                throw std::overflow_error("MiniCPM-o vocoder: arena size overflow");
            const size_t count = cache_line(packed.size()) + workspace;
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
            arena_ = sycl::aligned_alloc_device<float>(64, count, q);
            if (!arena_) throw std::runtime_error("MiniCPM-o vocoder: device allocation failed");
            bytes_ = need_bytes;
            size_t cursor = cache_line(packed.size());
            auto take = [&](size_t n) {
                n = cache_line(n);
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
            pitch_ = take(kBlockSource);
            tones_ = take(kBlockSource * kHarmonics);
            spectrum_ = take(2 * kBins * kMaxSteps);
            stream_ = take(kMaxFeatures);
            combined_ = take(kMaxFeatures);
            a_ = take(kMaxFeatures);
            b_ = take(kMaxFeatures);
            conv_scratch_ = take(kMaxFeatures);
            activation_ = take(kMaxActivation);
            pcm_ = take(kBlockPcm * kHop);
            if (cursor != count) throw std::logic_error("MiniCPM-o vocoder: scratch size mismatch");
            q_->memset(stream_, 0, size_t(pcm_ - stream_) * sizeof(float));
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
        drain();
        mel_frames_ = source_frames_ = emitted_ = 0;
        first_chunk_ = true;
        finalized_ = false;
        rng_.seed(seed);
        ready_ = true;
    }

    // Input is channel-major [80,T]. Each call replaces out_pcm. The last block
    // of the final window also drains the frames withheld until then.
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
            for (int pos = 0; pos < T;) {
                const int fresh = T - pos > kBlockFrames ? detail::kLongBlock : T - pos;
                block(mel_bct + pos, T, fresh, is_final && pos + fresh == T, output);
                pos += fresh;
            }
            if (is_final && T == 0) block(nullptr, 0, 0, true, output);
            drain();
            if (output.size() != size_t(samples))
                throw std::logic_error("MiniCPM-o vocoder: incorrect PCM length");
            for (float value : output)
                if (!std::isfinite(value))
                    throw std::runtime_error("MiniCPM-o vocoder: non-finite PCM");
        } catch (...) {
            try { q_->wait(); staging_busy_ = false; } catch (...) {}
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
        staging_busy_ = false;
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
    bool staging_busy_ = false;  // an upload from staging_ may still be running
    detail::Weights weights_;
    std::vector<float> staging_;
    std::mt19937 rng_{42};
    int mel_frames_ = 0, source_frames_ = 0, emitted_ = 0;
    size_t bytes_ = 0;
    float *arena_ = nullptr, *state_ = nullptr;
    float *mel_ = nullptr, *mel_next_ = nullptr, *source_ = nullptr, *source_next_ = nullptr, *phase_ = nullptr;
    float *input_ = nullptr, *pitch_ = nullptr, *tones_ = nullptr, *spectrum_ = nullptr;
    float *stream_ = nullptr, *combined_ = nullptr, *a_ = nullptr, *b_ = nullptr;
    float *activation_ = nullptr, *conv_scratch_ = nullptr, *pcm_ = nullptr;

    void drain() {
        q_->wait_and_throw();
        staging_busy_ = false;
    }

    // An in-order queue runs the kernels after the upload, so the host does not
    // wait here. staging_ must not change until drain().
    void upload_staging(size_t count) {
        if (!count) return;
        if (!in_order_) {
            copy(input_, staging_.data(), count);
            return;
        }
        staging_busy_ = true;
        q_->memcpy(input_, staging_.data(), count * sizeof(float));
    }

    // Queue-level synchronization also works on queues that discard events.
    void copy(float* dst, const float* src, size_t count) {
        if (!count) return;
        sycl::queue& q = *q_;
        try {
            q.memcpy(dst, src, count * sizeof(float));
            drain();
        } catch (...) {
            try { q.wait(); } catch (...) {}
            throw;
        }
    }

    template<class Kernel>
    void launch_nd(int count, Kernel kernel) {
        using namespace detail;
        if (count <= 0) throw std::logic_error("MiniCPM-o vocoder: empty kernel range");
        const size_t global = (size_t(count) + kGroup - 1) / kGroup * kGroup;
        q_->parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(size_t(kGroup))),
                         ElementKernel<Kernel>{kernel, count});
        if (!in_order_) q_->wait_and_throw();
    }

    // Every kernel reads its input while it writes dst, so the two must never
    // share memory. All buffers lie in arena_, so the pointers are comparable.
    static void require_disjoint(View x, int channels, const float* dst, int count) {
        if (!x.data) return;
        const float* end = x.data + size_t(channels - 1) * x.pitch + x.frames;
        if (x.data < dst + count && dst < end)
            throw std::logic_error("MiniCPM-o vocoder: kernel output overlaps its input");
    }

    struct ConvCall {
        View x, skip;
        const Conv& layer;
        float* dst;
        const float* alpha;
        int n, dst_pitch, stride, dilation, left, epilogue;
    };

    template<bool Pitch, int Taps, int Tile, int Stride = 1>
    void launch_conv(const ConvCall& c) {
        using namespace detail;
        using Kernel = ConvKernel<Pitch, Taps, Tile, Stride>;
        if (c.layer.taps != Taps || c.layer.tile != Tile || c.stride != Stride || c.layer.inputs % Kernel::kInputs)
            throw std::logic_error("MiniCPM-o vocoder: convolution specialization mismatch");
        constexpr int group_outputs = Tile * kConvGroups;
        // Local (1, 64) keeps each sub-group on 16 consecutive work-items.
        const sycl::nd_range<2> range(
            sycl::range<2>(size_t((c.layer.outputs + group_outputs - 1) / group_outputs),
                           size_t((c.n + kSimd - 1) / kSimd) * kGroup),
            sycl::range<2>(1, size_t(kGroup)));
        q_->parallel_for(range, Kernel{c.x.data, arena_ + c.layer.weight, arena_ + c.layer.bias, c.dst,
                                       c.x.frames, c.x.pitch, c.dst_pitch, c.n,
                                       c.layer.inputs, c.layer.outputs, c.dilation, c.left});
        if (!in_order_) q_->wait_and_throw();
    }

    // One kernel per FP32 layer shape the checkpoint has outside the pitch predictor.
    void launch_plain(const ConvCall& c) {
        using namespace detail;
        switch (c.layer.taps) {
            case 1: return launch_conv<false, 1, kLargeTile>(c);       // source_downs.2
            case 5: return launch_conv<false, 5, kSmallTile>(c);       // conv_pre
            case 6: return launch_conv<false, 6, kLargeTile, 3>(c);    // source_downs.1
            case 7: return launch_conv<false, 7, kLargeTile>(c);       // conv_post
            case 30: return launch_conv<false, 30, kSmallTile, 15>(c); // source_downs.0
            default: throw std::logic_error("MiniCPM-o vocoder: no kernel for this convolution");
        }
    }

    // A view that 2D block messages can read. arena_ itself is 64-byte aligned.
    bool block_readable(const View& v) const {
        return v.data && v.base() >= arena_ && v.column >= 0 && v.frames > 0 &&
               (v.base() - arena_) % 16 == 0 && v.pitch % 4 == 0 && v.pitch >= 16 && v.column + v.frames <= v.pitch;
    }

    void launch_xmx(const ConvCall& c) {
        using namespace detail;
        using Surface = XmxConv2x1Dual::Surface;
        const Conv& layer = c.layer;
        // Columns left of the surface read as zero, so x must start at column 0. A bad
        // base or pitch gives wrong samples without any fault, hence a hard error.
        if (c.stride != 1 || c.x.column != 0 || layer.inputs % 16 || layer.outputs % kXmxOutputs ||
            !block_readable(c.x) || !block_readable({c.dst, c.n, c.dst_pitch}) ||
            (c.skip.data && !block_readable(c.skip)))
            throw std::logic_error("MiniCPM-o vocoder: operands do not fit 2D block messages");
        const Surface none{0, 0, 0};
        const sycl::nd_range<2> range(sycl::range<2>(size_t(layer.outputs / kXmxOutputs), size_t((c.n + 15) / 16)),
                                      sycl::range<2>(1, 1));
        const void* weight = arena_ + layer.weight;
        q_->parallel_for(range, XmxConv2x1Dual{
            c.x.data, static_cast<const sycl::half*>(weight), arena_ + layer.bias,
            c.skip.data ? c.skip.base() : nullptr, c.alpha, c.dst,
            Surface::of(c.x.frames, layer.inputs, c.x.pitch),
            c.skip.data ? Surface::of(c.skip.column + c.skip.frames, layer.outputs, c.skip.pitch) : none,
            Surface::of(c.n, layer.outputs, c.dst_pitch),
            c.skip.column, layer.inputs, layer.taps, c.dilation, c.left, c.epilogue});
        if (!in_order_) q_->wait_and_throw();
    }

    // dst must not overlap x or skip. With branch_mode 1..3 dst is the running
    // sum of the three residual branches (start, add, add and average). alpha is
    // the weight offset of a Snake to apply to the result before it is stored.
    // Only XMX layers take a skip, a branch_mode or an alpha.
    template<bool Pitch = false>
    View convolution(View x, const Conv& layer, float* dst, int stride = 1, int dilation = 1,
                     int left = -1, int right = 0, View skip = {}, int branch_mode = 0,
                     std::optional<size_t> alpha = std::nullopt) {
        using namespace detail;
        const int reach = dilation * (layer.taps - 1);
        if (left == -1) left = reach;
        const int span = x.frames + left + right - reach - 1;
        if (span < 0 || left < 0 || stride < 1)
            throw std::logic_error("MiniCPM-o vocoder: invalid convolution span");
        const int n = span / stride + 1;
        const int dst_pitch = layer.padded ? aligned_pitch(n) : n;
        if (dst_pitch > kMaxFeatures / layer.outputs || (skip.data && skip.frames != n))
            throw std::logic_error("MiniCPM-o vocoder: invalid convolution shape");
        require_disjoint(x, layer.inputs, dst, dst_pitch * layer.outputs);
        require_disjoint(skip, layer.outputs, dst, dst_pitch * layer.outputs);
        if (branch_mode < 0 || branch_mode > 3 || (alpha && branch_mode))
            throw std::logic_error("MiniCPM-o vocoder: invalid branch mode");
        const int epilogue = alpha ? Snake : branch_mode == 2 ? Add : branch_mode == 3 ? Average : Store;
        const ConvCall call{x, skip, layer, dst, alpha ? arena_ + *alpha : nullptr,
                            n, dst_pitch, stride, dilation, left, epilogue};
        if (layer.xmx) {
            // Right padding would read past a surface that is widened to 16 columns.
            if (Pitch || right) throw std::logic_error("MiniCPM-o vocoder: invalid XMX convolution");
            launch_xmx(call);
        } else {
            if (skip.data || epilogue != Store)
                throw std::logic_error("MiniCPM-o vocoder: FP32 convolutions only store");
            if constexpr (Pitch) {
                if (layer.taps == 4) launch_conv<true, 4, kSmallTile>(call);
                else launch_conv<true, 3, kSmallTile>(call);
            } else {
                launch_plain(call);
            }
        }
        return {dst, n, dst_pitch};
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
        launch_nd(fresh, [=](int t) {
            RowSum sum;
            for (int c = 0; c < 512; ++c) sum.add(x.data[c * x.pitch + t] * w[c]);
            f0[t] = sycl::fabs(sum.value() + bias[0]);
        });
    }

    // lead: frames before the first phase restart (13 at the start of a turn, when
    // the F0 lookahead withholds three frames, and 16 afterwards).
    // tail: where the frames that only a final block can produce begin, or -1.
    // They open a phase segment of their own, whatever the 16-frame count is.
    void excite(int frames, int lead, int tail, const float* noise) {
        using namespace detail;
        const float* f0 = pitch_;
        float* phase = phase_;
        float* tones = tones_;
        // One inclusive cumsum per harmonic per 16-frame segment. The incoming
        // phase is added AFTER scaling the prefix sum, and only the last fraction
        // crosses a segment boundary. Each tone is held for the entire hop.
        launch_nd(kHarmonics, [=](int h) {
            float initial = phase[h];
            float sum = 0.0f, fraction = 0.0f;
            int restart = lead;
            for (int t = 0; t < frames; ++t) {
                if (t == restart || t == tail) {
                    initial = fraction;
                    sum = 0.0f;
                    restart = t + kPhaseFrames;
                }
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
        launch_nd(frames * kHop, [=](int s) {
            const int t = s / kHop;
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
        launch_nd(steps * kBins, [=](int i) {
            const int t = i % steps, k = i / steps;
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
        if (skip < 0 || count <= 0 || count > kBlockPcm * kHop ||
            count + skip != (steps - 1) * kStride - (final ? 0 : kHop))
            throw std::logic_error("MiniCPM-o vocoder: invalid ISTFT extent");
        if (x.pitch != steps) throw std::logic_error("MiniCPM-o vocoder: ISTFT input is not dense");
        const float* window = arena_ + weights_.window;
        const float* nyquist = arena_ + weights_.nyquist;
        const float* cosine = arena_ + weights_.cosine;
        const float* sine = arena_ + weights_.sine;
        float* spec = spectrum_;
        launch_nd(steps * kBins, [=](int i) {
            const float magnitude = sycl::clamp(sycl::exp(x.data[i]), 0.0f, 100.0f);
            const float angle = sycl::sin(x.data[i + steps * kBins]);
            spec[i] = magnitude * sycl::cos(angle);
            spec[i + steps * kBins] = magnitude * sycl::sin(angle);
        });
        float* time = a_;
        launch_nd(steps * kFft, [=](int i) {
            const int t = i % steps, n = i / steps;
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
        launch_nd(count, [=](int i) {
            const int pos = i + skip + kPad;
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
        const int pitch = detail::aligned_pitch(n);
        if (pitch > detail::kMaxActivation / channels)
            throw std::logic_error("MiniCPM-o vocoder: upsample overflow");
        float* dst = activation_;
        require_disjoint(x, channels, dst, channels * pitch);
        launch_nd(channels * n, [=](int i) {
            const int c = i / n, t = i % n;
            const float v = x.data[c * x.pitch + t / rate];
            dst[c * pitch + t] = (v > 0.0f ? v : 0.0f) + slope * (v < 0.0f ? v : 0.0f);
        });
        return {dst, n, pitch};
    }

    View snake(View x, int channels, size_t alpha_offset) {
        const float* alpha = arena_ + alpha_offset;
        float* dst = activation_;
        const int n = x.frames, pitch = detail::aligned_pitch(n);
        if (pitch > detail::kMaxActivation / channels)
            throw std::logic_error("MiniCPM-o vocoder: activation overflow");
        require_disjoint(x, channels, dst, channels * pitch);
        launch_nd(channels * n, [=](int i) {
            const int c = i / n, t = i % n;
            dst[c * pitch + t] = detail::snake_value(x.data[c * x.pitch + t], alpha[c]);
        });
        return {dst, n, pitch};
    }

    // Work backward to retain exactly the input suffix each convolution
    // needs. Both sides of each residual add start at the same time.
    // x is in b_ or combined_. The pairs write a_, b_ and then a_, or with a
    // branch_mode the last pair goes straight into the branch sum in stream_.
    // activation_ and conv_scratch_ only hold values inside a pair.
    View residual(View x, const detail::Residual& r, int skip, int branch_mode = 0) {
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
            // x is also the residual skip, so its Snake needs a copy. Only the second
            // Snake reads the first convolution, so that one runs inside the kernel.
            View h = snake(x, channels, r.alpha[j]);
            h = convolution(h, r.conv[j], conv_scratch_, 1, dilation, first - (mid - start),
                            0, {}, 0, r.alpha[j + 1]);
            const int mode = j == 4 ? branch_mode : 0;
            float* dst = mode ? stream_ : (j == 2 ? b_ : a_);
            x = convolution(h, r.conv[j + 1], dst, 1, 1, second - (next - mid),
                            0, x.suffix(next - start), mode);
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
            const int n = src.frames, pitch = aligned_pitch(n);
            if (offset < 0 || up.frames + int(reflect) - offset != n || (reflect && up.frames < 2) ||
                pitch > kMaxFeatures / channels)
                throw std::logic_error("MiniCPM-o vocoder: source alignment mismatch");
            float* combined = combined_;
            launch_nd(channels * n, [=](int j) {
                const int c = j / n, t = j % n;
                const int at = t + offset - int(reflect);
                // One left reflection at the last scale, before the suffix.
                combined[c * pitch + t] = up.data[c * up.pitch + (at < 0 ? 1 : at)] + src.data[c * src.pitch + t];
            });
            const View input{combined, n, pitch};
            // up is consumed, so stream_ is free to collect the branch average.
            for (int j = 0; j < 3; ++j)
                x = residual(input, s.branches[j], start.output - start.input, j + 1);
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
        if (mel_frames_ > kMelCapacity - kBlockFrames || source_frames_ > kSourceCapacity - kBlockSource)
            throw std::logic_error("MiniCPM-o vocoder: history overflow");
        if (!drop) return;
        const int m = mel_frames_, samples = source_frames_ * kHop;
        const float *old_mel = mel_, *old_src = source_;
        float *new_mel = mel_next_, *new_src = source_next_;
        launch_nd(m * kMelChannels + samples, [=](int i) {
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
            source > kSourceCapacity || added > kBlockSource || samples > kBlockPcm * kHop)
            throw std::logic_error("MiniCPM-o vocoder: invalid block size");

        // One host upload per block. Only newly generated source frames
        // consume draws, ordered [frame][sample within hop][harmonic].
        if (staging_busy_) drain();
        const int mel_size = fresh * kMelChannels;
        const int noise_size = added * kHop * kHarmonics;
        if (fresh) {
            for (int c = 0; c < kMelChannels; ++c)
                std::copy_n(mel + size_t(c) * pitch, fresh, staging_.data() + c * fresh);
        }
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        for (int j = 0; j < noise_size; ++j) staging_[mel_size + j] = uniform(rng_);
        upload_staging(size_t(mel_size + noise_size));
        if (fresh) {
            float* dst = mel_ + mel_frames_;
            const float* src = input_;
            launch_nd(mel_size, [=](int i) {
                dst[(i / fresh) * kMelCapacity + i % fresh] = src[i];
            });
        }
        if (added) {
            predict_f0(received, added, final);
            // Without this block's end of input, source would stop at received - 3.
            const int tail = received - kF0Right - source_frames_;
            excite(added, mel_frames_ + kPhaseFrames - kF0Right - source_frames_,
                   final && tail > 0 ? tail : -1, input_ + mel_size);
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
