#pragma once
// models/minicpmo_audio.hpp — Wave-75M4A1 MiniCPM-o 5.5 Whisper audio tower.
//
// The host frontend is deliberately independent of Arcane and SYCL. Define
// B70_MINICPMO_CPU_ONLY to use the WAV loader, 100 ms padding and Whisper mel
// frontend with an ordinary C++ compiler. The device path accepts the precision
// mode explicitly and uses the shared ViT XMX GEMM and bidirectional attention.
// Mel layout is [mel_bin][frame]; encoder/projector activations are token-major.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::minicpmo_audio {

struct MelData {
    int n_mel = 0, n_frames = 0, n_frames_org = 0;
    std::vector<float> data;  // [n_mel][n_frames]
};

struct EncodedAudio {
    int n_frames_mel = 0, n_tokens = 0, proj_dim = 0;
    std::vector<float> mel;
    std::vector<float> embd;  // [n_tokens][proj_dim]
};

namespace detail {

inline uint16_t wav_u16(const uint8_t* p) {
    return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8);
}
inline uint32_t wav_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline float wav_sample(const uint8_t* p, uint16_t format, uint16_t bits) {
    if (format == 1) {
        switch (bits) {
            case 8: return (int(p[0]) - 128) / 128.0f;
            case 16: {
                const uint32_t u = wav_u16(p);
                const int v = u >= 0x8000u ? int(u) - 0x10000 : int(u);
                return v / 32768.0f;
            }
            case 24: {
                const uint32_t u = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
                const int64_t v = (u & 0x800000u) ? int64_t(u) - 0x1000000 : int64_t(u);
                return float(v / 8388608.0);
            }
            case 32: {
                const uint32_t u = wav_u32(p);
                const int64_t v = u >= 0x80000000u ? int64_t(u) - 0x100000000ll : int64_t(u);
                return float(v / 2147483648.0);
            }
            default: break;
        }
    } else if (format == 3) {
        if (bits == 32) {
            float v;
            std::memcpy(&v, p, sizeof(v));
            if (!std::isfinite(v)) throw std::invalid_argument("MiniCPM-o audio: non-finite WAV float32 sample");
            return v;
        }
        if (bits == 64) {
            double v;
            std::memcpy(&v, p, sizeof(v));
            const float f = float(v);
            if (!std::isfinite(v) || !std::isfinite(f))
                throw std::invalid_argument("MiniCPM-o audio: non-finite WAV float64 sample");
            return f;
        }
    }
    throw std::invalid_argument("MiniCPM-o audio: unsupported WAV sample format");
}

struct WhisperFftTables {
    std::array<float, 400> sin{}, cos{}, hann{};
    WhisperFftTables() {
        constexpr double pi = 3.141592653589793238462643383279502884;
        for (int i = 0; i < 400; ++i) {
            const double theta = 2.0 * pi * i / 400.0;
            sin[size_t(i)] = ::sinf(theta);
            cos[size_t(i)] = ::cosf(theta);
            hann[size_t(i)] = 0.5 * (1.0 - ::cosf(2.0 * pi * i / 400.0));
        }
    }
};

inline void whisper_dft(const float* in, int n, float* out, const WhisperFftTables& tables) {
    const int step = 400 / n;
    for (int k = 0; k < n; ++k) {
        float re = 0.0f, im = 0.0f;
        for (int j = 0; j < n; ++j) {
            const int index = (k * j * step) % 400;
            re += in[j] * tables.cos[size_t(index)];
            im -= in[j] * tables.sin[size_t(index)];
        }
        out[2 * k] = re;
        out[2 * k + 1] = im;
    }
}

// This is the reference's in-place Cooley-Tukey recursion, including its odd-N
// DFT fallback and operation order (400 -> 200 -> 100 -> 50 -> 25).
inline void whisper_fft(float* in, int n, float* out, const WhisperFftTables& tables) {
    if (n == 1) {
        out[0] = in[0];
        out[1] = 0.0f;
        return;
    }
    const int half = n / 2;
    if (n - half * 2 == 1) {
        whisper_dft(in, n, out, tables);
        return;
    }
    float* even = in + n;
    for (int i = 0; i < half; ++i) even[i] = in[2 * i];
    float* even_fft = out + 2 * n;
    whisper_fft(even, half, even_fft, tables);
    float* odd = even;
    for (int i = 0; i < half; ++i) odd[i] = in[2 * i + 1];
    float* odd_fft = even_fft + n;
    whisper_fft(odd, half, odd_fft, tables);
    const int step = 400 / n;
    for (int k = 0; k < half; ++k) {
        const int index = k * step;
        const float re = tables.cos[size_t(index)];
        const float im = -tables.sin[size_t(index)];
        const float odd_re = odd_fft[2 * k];
        const float odd_im = odd_fft[2 * k + 1];
        out[2 * k] = even_fft[2 * k] + re * odd_re - im * odd_im;
        out[2 * k + 1] = even_fft[2 * k + 1] + re * odd_im + im * odd_re;
        out[2 * (k + half)] = even_fft[2 * k] - re * odd_re + im * odd_im;
        out[2 * (k + half) + 1] = even_fft[2 * k + 1] - re * odd_im - im * odd_re;
    }
}

}  // namespace detail

// Decode 16 kHz RIFF/WAVE from an immutable in-memory byte buffer and mix channels
// by their arithmetic mean. Rejects non-16 kHz inputs (no silent unfiltered
// aliasing) and enforces sample caps before allocating PCM buffers.
inline std::vector<float> decode_wav_16k_mono_f32(const uint8_t* data, size_t size,
                                                  size_t max_samples = 480000) {
    if (size < 12 || !data || std::memcmp(data, "RIFF", 4) != 0 ||
        std::memcmp(data + 8, "WAVE", 4) != 0)
        throw std::invalid_argument("MiniCPM-o audio: not a RIFF/WAVE file");
    const uint64_t riff_end64 = uint64_t(detail::wav_u32(data + 4)) + 8;
    if (riff_end64 < 12 || riff_end64 > size)
        throw std::invalid_argument("MiniCPM-o audio: invalid RIFF extent");
    const size_t riff_end = static_cast<size_t>(riff_end64);
    const uint8_t *fmt = nullptr, *wave = nullptr;
    size_t fmt_bytes = 0, wave_bytes = 0;
    for (size_t pos = 12; pos + 8 <= riff_end;) {
        const uint32_t chunk_bytes = detail::wav_u32(data + pos + 4);
        const size_t payload = pos + 8;
        if (chunk_bytes > riff_end - payload)
            throw std::invalid_argument("MiniCPM-o audio: truncated RIFF chunk");
        if (std::memcmp(data + pos, "fmt ", 4) == 0) {
            if (fmt) throw std::invalid_argument("MiniCPM-o audio: duplicate fmt chunk");
            fmt = data + payload;
            fmt_bytes = chunk_bytes;
        } else if (std::memcmp(data + pos, "data", 4) == 0) {
            if (wave) throw std::invalid_argument("MiniCPM-o audio: multiple data chunks are unsupported");
            wave = data + payload;
            wave_bytes = chunk_bytes;
        }
        const size_t advance = size_t(chunk_bytes) + (chunk_bytes & 1u);
        if (advance > riff_end - payload)
            throw std::invalid_argument("MiniCPM-o audio: missing RIFF padding byte");
        pos = payload + advance;
    }
    if (!fmt || !wave || fmt_bytes < 16)
        throw std::invalid_argument("MiniCPM-o audio: WAV lacks fmt or data");
    uint16_t format = detail::wav_u16(fmt);
    const uint16_t channels = detail::wav_u16(fmt + 2);
    const uint32_t sample_rate = detail::wav_u32(fmt + 4);
    const uint16_t block_align = detail::wav_u16(fmt + 12);
    const uint16_t bits = detail::wav_u16(fmt + 14);
    if (format == 0xfffeu) {
        if (fmt_bytes < 40) throw std::invalid_argument("MiniCPM-o audio: short extensible WAV fmt");
        const uint16_t cb_size = detail::wav_u16(fmt + 16);
        if (cb_size < 22 || fmt_bytes < size_t(18) + cb_size)
            throw std::invalid_argument("MiniCPM-o audio: invalid extensible WAV cbSize");
        static constexpr uint8_t kPcmGuid[16] = {
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
            0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71};
        static constexpr uint8_t kFloatGuid[16] = {
            0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
            0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71};
        if (std::memcmp(fmt + 24, kPcmGuid, 16) == 0) format = 1;
        else if (std::memcmp(fmt + 24, kFloatGuid, 16) == 0) format = 3;
        else throw std::invalid_argument("MiniCPM-o audio: unsupported extensible WAV SubFormat GUID");
    }
    if (!((format == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
          (format == 3 && (bits == 32 || bits == 64))))
        throw std::invalid_argument("MiniCPM-o audio: unsupported WAV sample format");
    if (!channels || !sample_rate || (bits & 7u) != 0)
        throw std::invalid_argument("MiniCPM-o audio: invalid WAV geometry");
    if (sample_rate != 16000)
        throw std::invalid_argument("MiniCPM-o audio: unsupported WAV sample rate " + std::to_string(sample_rate) +
                                    " Hz (expected 16000 Hz)");
    const size_t sample_bytes = bits / 8;
    if (!sample_bytes || sample_bytes > std::numeric_limits<size_t>::max() / channels ||
        block_align != sample_bytes * channels || !block_align || wave_bytes % block_align)
        throw std::invalid_argument("MiniCPM-o audio: invalid WAV block alignment");
    const size_t frames = wave_bytes / block_align;
    if (max_samples && frames > max_samples)
        throw std::invalid_argument("MiniCPM-o audio: WAV exceeds max sample limit (" +
                                    std::to_string(frames) + " > " + std::to_string(max_samples) + ")");
    std::vector<float> mono(frames);
    for (size_t frame = 0; frame < frames; ++frame) {
        const uint8_t* row = wave + frame * block_align;
        double sum = 0.0;
        for (uint16_t c = 0; c < channels; ++c)
            sum += detail::wav_sample(row + size_t(c) * sample_bytes, format, bits);
        mono[frame] = float(sum / channels);
        if (!std::isfinite(mono[frame]))
            throw std::invalid_argument("MiniCPM-o audio: non-finite mixed WAV sample");
    }
    return mono;
}

inline std::vector<float> load_wav_16k_mono_f32(const std::string& wav_path,
                                                size_t max_samples = 480000,
                                                size_t max_file_bytes = size_t(64) << 20) {
    std::ifstream in(wav_path, std::ios::binary | std::ios::ate);
    if (!in) throw std::invalid_argument("MiniCPM-o audio: cannot open WAV " + wav_path);
    const std::streamoff end = in.tellg();
    if (end < 0 || uint64_t(end) > std::numeric_limits<size_t>::max())
        throw std::invalid_argument("MiniCPM-o audio: invalid WAV size");
    if (max_file_bytes && uint64_t(end) > max_file_bytes)
        throw std::invalid_argument("MiniCPM-o audio: WAV file exceeds size limit");
    std::vector<uint8_t> bytes(static_cast<size_t>(end));
    in.seekg(0, std::ios::beg);
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
        if (!in) throw std::invalid_argument("MiniCPM-o audio: truncated WAV " + wav_path);
    }
    return decode_wav_16k_mono_f32(bytes.data(), bytes.size(), max_samples);
}

inline std::vector<float> pad_pcm_100ms(const float* pcm, size_t n_samples) {
    if (!pcm && n_samples) throw std::invalid_argument("MiniCPM-o audio: null PCM with nonzero length");
    constexpr size_t chunk = 1600;  // 100 ms at 16 kHz
    const size_t remainder = n_samples % chunk;
    const size_t padding = remainder ? chunk - remainder : (n_samples ? 0 : chunk);
    if (padding > std::numeric_limits<size_t>::max() - n_samples)
        throw std::invalid_argument("MiniCPM-o audio: PCM padding overflow");
    std::vector<float> out(n_samples + padding, 0.0f);
    if (n_samples) std::copy_n(pcm, n_samples, out.data());
    return out;
}

// Exact scalar counterpart of audition.cpp's whisper_preprocessor. In
// particular, n_frames is n_samples / 160, n_frames_org retains the distinct
// legacy expression, and the un-prefixed dynamic peak includes every frame.
inline MelData compute_log_mel_spectrogram(const float* pcm, size_t n_samples,
                                           const float* filters_80x201, int n_mel = 80,
                                           int n_fft = 201, bool fixed_floor = false) {
    if (!pcm || n_samples == 0) throw std::invalid_argument("MiniCPM-o audio: mel input is empty");
    if (n_samples > size_t(std::numeric_limits<int>::max() - 200))
        throw std::invalid_argument("MiniCPM-o audio: PCM is too long for the Whisper frontend");
    if (!filters_80x201 || n_mel <= 0 || n_fft != 201)
        throw std::invalid_argument("MiniCPM-o audio: expected an [n_mel][201] filter table");
    const int n = static_cast<int>(n_samples);
    MelData mel;
    mel.n_mel = n_mel;
    mel.n_frames = n / 160;
    mel.n_frames_org = mel.n_frames > 0 ? 1 + (n - 200) / 160 : 0;
    if (size_t(n_mel) > std::numeric_limits<size_t>::max() / size_t(std::max(mel.n_frames, 1)))
        throw std::invalid_argument("MiniCPM-o audio: mel extent overflow");
    mel.data.resize(size_t(n_mel) * size_t(mel.n_frames));

    static const detail::WhisperFftTables tables;
    std::vector<float> reflected;
    const int available = n + 200;
    reflected.resize(size_t(available), 0.0f);
    const int reflect_count = std::min(200, n - 1);
    std::reverse_copy(pcm + 1, pcm + 1 + reflect_count, reflected.begin() + 200 - reflect_count);
    std::copy_n(pcm, n_samples, reflected.begin() + 200);

    std::vector<float> fft_in(800, 0.0f), fft_out(3200, 0.0f);
    const int fft_frames = std::min(available / 160 + 1, mel.n_frames);
    for (int frame = 0; frame < fft_frames; ++frame) {
        const int offset = frame * 160;
        const int valid = std::min(400, available - offset);
        for (int j = 0; j < valid; ++j) fft_in[size_t(j)] = tables.hann[size_t(j)] * reflected[size_t(offset + j)];
        if (valid < 400) std::fill(fft_in.begin() + valid, fft_in.end(), 0.0f);
        detail::whisper_fft(fft_in.data(), 400, fft_out.data(), tables);
        for (int bin = 0; bin < n_fft; ++bin) {
            const float re = fft_out[size_t(2 * bin)], im = fft_out[size_t(2 * bin + 1)];
            fft_out[size_t(bin)] = re * re + im * im;
        }
        for (int band = 0; band < n_mel; ++band) {
            double sum = 0.0;
            int k = 0;
            for (; k < n_fft - 3; k += 4) {
                sum += fft_out[size_t(k)] * filters_80x201[size_t(band) * size_t(n_fft) + size_t(k)] +
                       fft_out[size_t(k + 1)] * filters_80x201[size_t(band) * size_t(n_fft) + size_t(k + 1)] +
                       fft_out[size_t(k + 2)] * filters_80x201[size_t(band) * size_t(n_fft) + size_t(k + 2)] +
                       fft_out[size_t(k + 3)] * filters_80x201[size_t(band) * size_t(n_fft) + size_t(k + 3)];
            }
            for (; k < n_fft; ++k)
                sum += fft_out[size_t(k)] * filters_80x201[size_t(band) * size_t(n_fft) + size_t(k)];
            mel.data[size_t(band) * size_t(mel.n_frames) + size_t(frame)] =
                float(std::log10(std::max(sum, 1e-10)));
        }
    }
    const double silence = std::log10(1e-10);
    for (int frame = fft_frames; frame < mel.n_frames; ++frame)
        for (int band = 0; band < n_mel; ++band)
            mel.data[size_t(band) * size_t(mel.n_frames) + size_t(frame)] = float(silence);

    double peak = -1e20;
    for (float v : mel.data) peak = std::max(peak, double(v));
    const double floor = fixed_floor ? -10.0 : peak - 8.0;
    for (float& v : mel.data) {
        if (double(v) < floor) v = float(floor);
        v = float((double(v) + 4.0) / 4.0);
    }
    return mel;
}

}  // namespace b70::minicpmo_audio

#ifndef B70_MINICPMO_CPU_ONLY

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "device.hpp"
#include "gguf.hpp"
#include "kernels/dpas/xe2_vit_ops.hpp"

namespace b70::minicpmo_audio {
namespace detail {

struct AudioProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

inline sycl::nd_range<1> audio_flat_range(size_t count) {
    return sycl::nd_range<1>((count + 255) / 256 * 256, 256);
}

inline float audio_sg_sum(sycl::sub_group sg, float value) {
    for (int offset = 8; offset; offset >>= 1)
        value += sycl::permute_group_by_xor(sg, value, offset);
    return value;
}

struct AudioLayerNorm : AudioProps {
    const float *x, *weight, *bias;
    float* y;
    int columns;
    void operator()(sycl::nd_item<1> item) const {
        const size_t row = item.get_group(0);
        const int lane = int(item.get_local_id(0));
        const float* input = x + row * size_t(columns);
        float sum = 0.0f;
        for (int c = lane; c < columns; c += 16) sum += input[c];
        const float mean = audio_sg_sum(item.get_sub_group(), sum) / float(columns);
        float squares = 0.0f;
        for (int c = lane; c < columns; c += 16) {
            const float centered = input[c] - mean;
            squares = sycl::fma(centered, centered, squares);
        }
        const float variance = audio_sg_sum(item.get_sub_group(), squares) / float(columns);
        const float scale = 1.0f / sycl::sqrt(variance + 1.0e-5f);
        float* output = y + row * size_t(columns);
        for (int c = lane; c < columns; c += 16)
            output[c] = (input[c] - mean) * scale * weight[c] + bias[c];
    }
};

// Destination rows are [token][input_channel * 3 + tap]. GGUF convolution
// weights have exactly the matching [output_channel][input_channel][tap] order.
template<bool MelInput>
struct AudioIm2col : AudioProps {
    const float* source;
    float* destination;
    int source_frames, output_frames, channels, stride;
    void operator()(sycl::nd_item<1> item) const {
        const size_t index = item.get_global_linear_id();
        const int columns = channels * 3;
        if (index >= size_t(output_frames) * size_t(columns)) return;
        const int token = int(index / size_t(columns));
        const int remainder = int(index % size_t(columns));
        const int channel = remainder / 3, tap = remainder % 3;
        const int source_token = token * stride + tap - 1;
        float value = 0.0f;
        if (source_token >= 0 && source_token < source_frames) {
            if constexpr (MelInput) value = source[size_t(channel * source_frames + source_token)];
            else value = source[size_t(source_token * channels + channel)];
        }
        destination[index] = value;
    }
};

struct AudioAddPosition : AudioProps {
    float* x;
    const float* position;
    size_t count;
    void operator()(sycl::nd_item<1> item) const {
        const size_t i = item.get_global_linear_id();
        if (i < count) x[i] += position[i];
    }
};

struct AudioRelu : AudioProps {
    float* x;
    size_t count;
    void operator()(sycl::nd_item<1> item) const {
        const size_t i = item.get_global_linear_id();
        if (i < count) x[i] = sycl::max(x[i], 0.0f);
    }
};

struct AudioAveragePool : AudioProps {
    const float* x;
    float* y;
    int tokens, dimension, pool;
    void operator()(sycl::nd_item<1> item) const {
        const size_t i = item.get_global_linear_id();
        if (i >= size_t(tokens) * size_t(dimension)) return;
        const int token = int(i / size_t(dimension));
        const int channel = int(i % size_t(dimension));
        float sum = 0.0f;
        for (int j = 0; j < pool; ++j)
            sum += x[size_t(token * pool + j) * size_t(dimension) + size_t(channel)];
        y[i] = sum / float(pool);
    }
};

class GgufArrayReader {
public:
    GgufArrayReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    std::vector<float> filters(size_t expected) {
        if (size_ < 24 || std::memcmp(data_, "GGUF", 4) != 0) fail("invalid GGUF header");
        pos_ = 4;
        const uint32_t version = pod<uint32_t>();
        if (version < 2 || version > 3) fail("unsupported GGUF version");
        (void)pod<uint64_t>();  // tensor count
        const uint64_t key_values = pod<uint64_t>();
        bool found = false;
        std::vector<float> result;
        for (uint64_t i = 0; i < key_values; ++i) {
            const std::string key = string();
            const uint32_t type = pod<uint32_t>();
            if (key != "filters") {
                skip_value(type);
                continue;
            }
            if (found) fail("duplicate filters array");
            if (type != 9) fail("filters is not a GGUF array");
            const uint32_t element_type = pod<uint32_t>();
            const uint64_t count = pod<uint64_t>();
            if (element_type != 6 || count != expected) fail("filters is not the expected float32 array");
            if (count > (size_ - pos_) / sizeof(float)) fail("truncated filters array");
            result.resize(expected);
            for (size_t j = 0; j < expected; ++j) {
                const float v = pod<float>();
                if (!std::isfinite(v)) fail("non-finite value in filters array");
                result[j] = v;
            }
            found = true;
        }
        if (!found) fail("missing filters array");
        return result;
    }

private:
    const uint8_t* data_;
    size_t size_, pos_ = 0;

    [[noreturn]] static void fail(const char* message) {
        throw std::runtime_error(std::string("MiniCPM-o audio: ") + message);
    }
    template<class T>
    T pod() {
        if (sizeof(T) > size_ - pos_) fail("truncated GGUF metadata");
        T value;
        std::memcpy(&value, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return value;
    }
    std::string string() {
        const uint64_t count = pod<uint64_t>();
        if (count > size_ - pos_) fail("truncated GGUF string");
        std::string value(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(count));
        pos_ += static_cast<size_t>(count);
        return value;
    }
    static size_t scalar_bytes(uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: fail("unknown GGUF scalar type");
        }
    }
    void skip(size_t count) {
        if (count > size_ - pos_) fail("truncated GGUF value");
        pos_ += count;
    }
    void skip_value(uint32_t type) {
        if (type == 8) {
            (void)string();
            return;
        }
        if (type != 9) {
            skip(scalar_bytes(type));
            return;
        }
        const uint32_t element_type = pod<uint32_t>();
        const uint64_t count = pod<uint64_t>();
        if (element_type == 8) {
            for (uint64_t i = 0; i < count; ++i) (void)string();
            return;
        }
        const size_t width = scalar_bytes(element_type);
        if (count > (size_ - pos_) / width) fail("truncated GGUF array");
        skip(static_cast<size_t>(count) * width);
    }
};

// A single allocation covers weights and all maximum-size scratch. The owner
// remains the caller's DeviceContext, just as with the other Arcane encoders.
class AudioArena {
public:
    AudioArena() = default;
    AudioArena(const AudioArena&) = delete;
    AudioArena& operator=(const AudioArena&) = delete;
    ~AudioArena() {
        if (!pointer_) return;
        try { owner_->q.wait(); } catch (...) {}
        try { sycl::free(pointer_, owner_->ctx); } catch (...) {}
        owner_->total_vram_bytes -= bytes_;
    }
    void allocate(DeviceContext& owner, size_t bytes) {
        if (pointer_ || !bytes) throw std::invalid_argument("MiniCPM-o audio: invalid arena allocation");
        if (!vram_alloc_fits(owner.vram_limit(), owner.total_vram_bytes, bytes))
            throw std::runtime_error("MiniCPM-o audio: VRAM reserve limit exceeded");
        pointer_ = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, bytes, owner.dev, owner.ctx));
        if (!pointer_) throw std::runtime_error("MiniCPM-o audio: device allocation failed");
        owner_ = &owner;
        bytes_ = bytes;
        owner.total_vram_bytes += bytes;
    }
    uint8_t* data() { return pointer_; }
    const uint8_t* data() const { return pointer_; }
    size_t size() const { return bytes_; }

private:
    DeviceContext* owner_ = nullptr;
    uint8_t* pointer_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace detail

class MiniCpmOAudioEncoder {
public:
    MiniCpmOAudioEncoder(DeviceContext& dc, const std::string& gguf_path) : device_(dc), q_(dc.q) {
        if (!q_.is_in_order()) throw std::invalid_argument("MiniCPM-o audio: queue must be in-order");
        GGUFFile gguf(gguf_path, GGUFFile::SingleFileOnly{});
        const auto architecture = gguf.meta_s.find("general.architecture");
        if (architecture == gguf.meta_s.end() || architecture->second != "whisper")
            throw std::runtime_error("MiniCPM-o audio: GGUF architecture is not whisper");
        auto require_metadata = [&](const char* key, int64_t expected) {
            const auto it = gguf.meta_i.find(key);
            if (it == gguf.meta_i.end() || it->second != expected)
                throw std::runtime_error(std::string("MiniCPM-o audio: invalid or missing ") + key);
        };
        require_metadata("d_model", model_dim);
        require_metadata("encoder_attention_heads", heads);
        require_metadata("encoder_ffn_dim", ffn_dim);
        require_metadata("encoder_layers", layers);
        require_metadata("num_hidden_layers", layers);
        require_metadata("audio_pool_step", pool_step_);
        require_metadata("use_f16", 1);
        require_metadata("n_mel", mel_bins);
        require_metadata("n_fft", fft_bins);
        filters_ = detail::GgufArrayReader(gguf.file.data, gguf.file.size).filters(size_t(mel_bins) * fft_bins);

        struct Upload { size_t offset; const uint8_t* source; size_t bytes; };
        std::vector<Upload> uploads;
        size_t cursor = 0;
        auto reserve = [&](size_t bytes) {
            if (cursor > std::numeric_limits<size_t>::max() - 63)
                throw std::runtime_error("MiniCPM-o audio: arena extent overflow");
            const size_t offset = (cursor + 63) & ~size_t(63);
            if (bytes > std::numeric_limits<size_t>::max() - offset)
                throw std::runtime_error("MiniCPM-o audio: arena extent overflow");
            cursor = offset + bytes;
            return offset;
        };
        auto plan = [&](const std::string& name, uint32_t type,
                        std::initializer_list<uint64_t> shape) -> size_t {
            const TensorInfo* tensor = gguf.find(name);
            if (!tensor) throw std::runtime_error("MiniCPM-o audio: missing " + name);
            if (tensor->type != type || tensor->n_dims != shape.size())
                throw std::runtime_error("MiniCPM-o audio: wrong type or rank for " + name);
            size_t count = 1, dimension = 0;
            for (uint64_t expected : shape) {
                if (tensor->ne[dimension++] != expected)
                    throw std::runtime_error("MiniCPM-o audio: wrong shape for " + name);
                if (expected > std::numeric_limits<size_t>::max() / count)
                    throw std::runtime_error("MiniCPM-o audio: tensor extent overflow for " + name);
                count *= static_cast<size_t>(expected);
            }
            if (!tensor->host_ptr || tensor->nbytes != count * ggml_block_bytes(type))
                throw std::runtime_error("MiniCPM-o audio: wrong byte extent for " + name);
            const size_t offset = reserve(tensor->nbytes);
            uploads.push_back(Upload{offset, tensor->host_ptr, tensor->nbytes});
            return offset;
        };
        auto matrix = [&](const std::string& name, int columns, int rows) {
            return Matrix{plan(name, GGML_F16, {uint64_t(columns), uint64_t(rows)}), columns, rows};
        };
        auto vector = [&](const std::string& name, uint64_t count) {
            return plan(name, GGML_F32, {count});
        };

        conv1_ = Matrix{plan("encoder.conv1.weight", GGML_F16, {3, 80, 1024}), 240, 1024};
        conv1_bias_ = plan("encoder.conv1.bias", GGML_F32, {1, 1024});
        conv2_ = Matrix{plan("encoder.conv2.weight", GGML_F16, {3, 1024, 1024}), 3072, 1024};
        conv2_bias_ = plan("encoder.conv2.bias", GGML_F32, {1, 1024});
        position_ = plan("encoder.positional_embedding", GGML_F32, {1024, 1500});
        blocks_.resize(layers);
        for (int layer = 0; layer < layers; ++layer) {
            const std::string prefix = "encoder.blocks." + std::to_string(layer) + ".";
            Block& block = blocks_[size_t(layer)];
            block.attn_norm_weight = vector(prefix + "attn_ln.weight", model_dim);
            block.attn_norm_bias = vector(prefix + "attn_ln.bias", model_dim);
            block.query = matrix(prefix + "attn.query.weight", model_dim, model_dim);
            block.query_bias = vector(prefix + "attn.query.bias", model_dim);
            block.key = matrix(prefix + "attn.key.weight", model_dim, model_dim);  // deliberately no key bias
            block.value = matrix(prefix + "attn.value.weight", model_dim, model_dim);
            block.value_bias = vector(prefix + "attn.value.bias", model_dim);
            block.output = matrix(prefix + "attn.out.weight", model_dim, model_dim);
            block.output_bias = vector(prefix + "attn.out.bias", model_dim);
            block.mlp_norm_weight = vector(prefix + "mlp_ln.weight", model_dim);
            block.mlp_norm_bias = vector(prefix + "mlp_ln.bias", model_dim);
            block.up = matrix(prefix + "mlp.0.weight", model_dim, ffn_dim);
            block.up_bias = vector(prefix + "mlp.0.bias", ffn_dim);
            block.down = matrix(prefix + "mlp.2.weight", ffn_dim, model_dim);
            block.down_bias = vector(prefix + "mlp.2.bias", model_dim);
        }
        post_norm_weight_ = vector("encoder.ln_post.weight", model_dim);
        post_norm_bias_ = vector("encoder.ln_post.bias", model_dim);
        projector1_ = matrix("audio_projector.linear1.weight", model_dim, projection_dim);
        projector1_bias_ = vector("audio_projector.linear1.bias", projection_dim);
        projector2_ = matrix("audio_projector.linear2.weight", projection_dim, projection_dim);
        projector2_bias_ = vector("audio_projector.linear2.bias", projection_dim);

        auto floats = [&](size_t count) {
            if (count > std::numeric_limits<size_t>::max() / sizeof(float))
                throw std::runtime_error("MiniCPM-o audio: scratch extent overflow");
            return reserve(count * sizeof(float));
        };
        constexpr size_t hidden = size_t(max_encoder_tokens) * model_dim;
        constexpr size_t ff = size_t(max_encoder_tokens) * ffn_dim;
        mel_offset_ = floats(size_t(mel_bins) * max_mel_frames);
        im2col_offset_ = floats(size_t(max_encoder_tokens) * 3072);
        x_offset_ = floats(hidden);
        y_offset_ = floats(hidden);
        qkv_offset_ = floats(3 * hidden);
        attention_offset_ = floats(hidden);
        ff_offset_ = floats(ff);
        attention_scratch_offset_ = reserve(attention_scratch_bytes);
        arena_.allocate(device_, cursor);

        std::vector<uint8_t> staging(size_t(8) << 20);
        for (const Upload& upload : uploads) {
            uint8_t* destination = arena_.data() + upload.offset;
            for (size_t offset = 0; offset < upload.bytes;) {
                const size_t count = std::min(staging.size(), upload.bytes - offset);
                std::memcpy(staging.data(), upload.source + offset, count);
                q_.memcpy(destination + offset, staging.data(), count);
                q_.wait_and_throw();
                offset += count;
            }
        }
        q_.wait_and_throw();
    }

    MiniCpmOAudioEncoder(const MiniCpmOAudioEncoder&) = delete;
    MiniCpmOAudioEncoder& operator=(const MiniCpmOAudioEncoder&) = delete;
    ~MiniCpmOAudioEncoder() = default;

    size_t vram_bytes() const { return arena_.size(); }
    int proj_dim() const { return projection_dim; }
    int n_mel() const { return mel_bins; }
    int pool_step() const { return pool_step_; }
    const std::vector<float>& filters() const { return filters_; }

    EncodedAudio encode_pcm(const float* pcm, size_t n_samples, bool fast_fp16 = false, bool keep_mel = false) {
        if (n_samples > size_t(max_mel_frames) * 160)
            throw std::invalid_argument("MiniCPM-o audio: PCM exceeds 3000 mel frames (30 seconds)");
        std::vector<float> padded = pad_pcm_100ms(pcm, n_samples);
        MelData mel = compute_log_mel_spectrogram(padded.data(), padded.size(), filters_.data(), mel_bins, fft_bins, false);
        EncodedAudio result;
        result.n_frames_mel = mel.n_frames;
        result.proj_dim = projection_dim;
        result.embd = encode_mel(mel.data.data(), mel.n_frames, fast_fp16);
        result.n_tokens = int(result.embd.size() / size_t(projection_dim));
        if (keep_mel) result.mel = std::move(mel.data);
        return result;
    }

    EncodedAudio encode_wav_bytes(const uint8_t* data, size_t size, bool fast_fp16 = false, bool keep_mel = false) {
        const std::vector<float> pcm = decode_wav_16k_mono_f32(data, size, size_t(max_mel_frames) * 160);
        return encode_pcm(pcm.data(), pcm.size(), fast_fp16, keep_mel);
    }

    EncodedAudio encode_wav(const std::string& wav_path, bool fast_fp16 = false, bool keep_mel = false) {
        const std::vector<float> pcm = load_wav_16k_mono_f32(wav_path, size_t(max_mel_frames) * 160);
        return encode_pcm(pcm.data(), pcm.size(), fast_fp16, keep_mel);
    }

    std::vector<float> encode_mel(const float* mel_80xT, int n_frames, bool fast_fp16 = false) {
        if (!mel_80xT) throw std::invalid_argument("MiniCPM-o audio: null mel input");
        if (n_frames < 9) throw std::invalid_argument("MiniCPM-o audio: at least 9 mel frames are required");
        if (n_frames > max_mel_frames)
            throw std::invalid_argument("MiniCPM-o audio: mel exceeds 3000 frames (30 seconds)");
        const int encoder_tokens = (n_frames - 1) / 2 + 1;
        if (encoder_tokens > max_encoder_tokens) throw std::invalid_argument("MiniCPM-o audio: position table exceeded");
        const int output_tokens = (encoder_tokens - pool_step_) / pool_step_ + 1;
        if (output_tokens < 1) throw std::invalid_argument("MiniCPM-o audio: no pooled output tokens");
        try {
            q_.memcpy(device_at<float>(mel_offset_), mel_80xT,
                      size_t(mel_bins) * size_t(n_frames) * sizeof(float));
            launch_im2col<true>(device_at<float>(mel_offset_), n_frames,
                                device_at<float>(im2col_offset_), n_frames, mel_bins, 1);
            gemm(conv1_, device_at<float>(im2col_offset_), device_at<float>(x_offset_),
                 floats_at(conv1_bias_), n_frames, false, vit_xe2::Activation::gelu_tanh, fast_fp16);
            launch_im2col<false>(device_at<float>(x_offset_), n_frames,
                                 device_at<float>(im2col_offset_), encoder_tokens, model_dim, 2);
            gemm(conv2_, device_at<float>(im2col_offset_), device_at<float>(x_offset_),
                 floats_at(conv2_bias_), encoder_tokens, false, vit_xe2::Activation::gelu_tanh, fast_fp16);
            const size_t hidden_count = size_t(encoder_tokens) * model_dim;
            q_.parallel_for(detail::audio_flat_range(hidden_count),
                            detail::AudioAddPosition{{}, device_at<float>(x_offset_), floats_at(position_), hidden_count});

            for (const Block& block : blocks_) {
                layer_norm(device_at<float>(x_offset_), floats_at(block.attn_norm_weight),
                           floats_at(block.attn_norm_bias), device_at<float>(y_offset_), encoder_tokens, model_dim);
                float* qkv = device_at<float>(qkv_offset_);
                float* query = qkv;
                float* key = query + hidden_count;
                float* value = key + hidden_count;
                gemm(block.query, device_at<float>(y_offset_), query, floats_at(block.query_bias),
                     encoder_tokens, false, vit_xe2::Activation::none, fast_fp16);
                gemm(block.key, device_at<float>(y_offset_), key, nullptr,
                     encoder_tokens, false, vit_xe2::Activation::none, fast_fp16);
                gemm(block.value, device_at<float>(y_offset_), value, floats_at(block.value_bias),
                     encoder_tokens, false, vit_xe2::Activation::none, fast_fp16);
                vit_xe2::attention(q_, query, key, value, device_at<float>(attention_offset_), encoder_tokens,
                                   heads, head_dim, model_dim, 0.125f,
                                   arena_.data() + attention_scratch_offset_, attention_scratch_bytes);
                gemm(block.output, device_at<float>(attention_offset_), device_at<float>(x_offset_),
                     floats_at(block.output_bias), encoder_tokens, true, vit_xe2::Activation::none, fast_fp16);
                layer_norm(device_at<float>(x_offset_), floats_at(block.mlp_norm_weight),
                           floats_at(block.mlp_norm_bias), device_at<float>(y_offset_), encoder_tokens, model_dim);
                gemm(block.up, device_at<float>(y_offset_), device_at<float>(ff_offset_), floats_at(block.up_bias),
                     encoder_tokens, false, vit_xe2::Activation::gelu_tanh, fast_fp16);
                gemm(block.down, device_at<float>(ff_offset_), device_at<float>(x_offset_), floats_at(block.down_bias),
                     encoder_tokens, true, vit_xe2::Activation::none, fast_fp16);
            }
            layer_norm(device_at<float>(x_offset_), floats_at(post_norm_weight_), floats_at(post_norm_bias_),
                       device_at<float>(y_offset_), encoder_tokens, model_dim);
            gemm(projector1_, device_at<float>(y_offset_), device_at<float>(ff_offset_), floats_at(projector1_bias_),
                 encoder_tokens, false, vit_xe2::Activation::none, fast_fp16);
            const size_t projected_count = size_t(encoder_tokens) * projection_dim;
            q_.parallel_for(detail::audio_flat_range(projected_count),
                            detail::AudioRelu{{}, device_at<float>(ff_offset_), projected_count});
            // QKV storage is dead after the last encoder layer and is large enough for 2048-wide projector rows.
            gemm(projector2_, device_at<float>(ff_offset_), device_at<float>(qkv_offset_), floats_at(projector2_bias_),
                 encoder_tokens, false, vit_xe2::Activation::none, fast_fp16);
            q_.parallel_for(detail::audio_flat_range(size_t(output_tokens) * projection_dim),
                            detail::AudioAveragePool{{}, device_at<float>(qkv_offset_), device_at<float>(x_offset_),
                                                     output_tokens, projection_dim, pool_step_});
            std::vector<float> output(size_t(output_tokens) * projection_dim);
            q_.memcpy(output.data(), device_at<float>(x_offset_), output.size() * sizeof(float));
            q_.wait_and_throw();
            return output;
        } catch (...) {
            try { q_.wait(); } catch (...) {}
            throw;
        }
    }

private:
    static constexpr int mel_bins = 80, fft_bins = 201;
    static constexpr int model_dim = 1024, ffn_dim = 4096, projection_dim = 2048;
    static constexpr int heads = 16, head_dim = 64, layers = 24;
    static constexpr int max_mel_frames = 3000, max_encoder_tokens = 1500;
    static constexpr size_t attention_scratch_bytes = [] {
        constexpr int query_blocks = (max_encoder_tokens + 7) / 8;
        constexpr int key_blocks = (max_encoder_tokens + 15) / 16;
        constexpr size_t tiles = head_dim / 16;
        constexpr size_t query_per_head = size_t(query_blocks) * tiles * 128;
        constexpr size_t key_value_per_head = size_t(key_blocks) * tiles * 256;
        return (query_per_head + 2 * key_value_per_head) * sizeof(sycl::half) * heads;
    }();

    struct Matrix { size_t offset = 0; int columns = 0, rows = 0; };
    struct Block {
        size_t attn_norm_weight = 0, attn_norm_bias = 0;
        Matrix query, key, value, output;
        size_t query_bias = 0, value_bias = 0, output_bias = 0;
        size_t mlp_norm_weight = 0, mlp_norm_bias = 0;
        Matrix up, down;
        size_t up_bias = 0, down_bias = 0;
    };

    DeviceContext& device_;
    sycl::queue& q_;
    detail::AudioArena arena_;
    std::vector<float> filters_;
    std::vector<Block> blocks_;
    int pool_step_ = 5;
    Matrix conv1_, conv2_, projector1_, projector2_;
    size_t conv1_bias_ = 0, conv2_bias_ = 0, position_ = 0;
    size_t post_norm_weight_ = 0, post_norm_bias_ = 0;
    size_t projector1_bias_ = 0, projector2_bias_ = 0;
    size_t mel_offset_ = 0, im2col_offset_ = 0, x_offset_ = 0, y_offset_ = 0;
    size_t qkv_offset_ = 0, attention_offset_ = 0, ff_offset_ = 0, attention_scratch_offset_ = 0;

    template<class T>
    T* device_at(size_t offset) { return reinterpret_cast<T*>(arena_.data() + offset); }
    template<class T>
    const T* device_at(size_t offset) const { return reinterpret_cast<const T*>(arena_.data() + offset); }
    const float* floats_at(size_t offset) const { return device_at<float>(offset); }
    const sycl::half* halves_at(const Matrix& matrix) const { return device_at<sycl::half>(matrix.offset); }

    template<bool MelInput>
    void launch_im2col(const float* source, int source_frames, float* destination,
                       int output_frames, int channels, int stride) {
        const size_t count = size_t(output_frames) * size_t(channels) * 3;
        q_.parallel_for(detail::audio_flat_range(count),
                        detail::AudioIm2col<MelInput>{{}, source, destination,
                                                      source_frames, output_frames, channels, stride});
    }
    void layer_norm(const float* x, const float* weight, const float* bias, float* y, int rows, int columns) {
        q_.parallel_for(sycl::nd_range<1>(size_t(rows) * 16, 16),
                        detail::AudioLayerNorm{{}, x, weight, bias, y, columns});
    }
    void gemm(const Matrix& matrix, const float* x, float* y, const float* bias, int tokens,
              bool residual, vit_xe2::Activation activation, bool fast_fp16) {
        vit_xe2::matmul(q_, halves_at(matrix), x, y, bias, nullptr, matrix.rows, matrix.columns,
                        tokens, residual, activation, fast_fp16);
    }
};

}  // namespace b70::minicpmo_audio

#endif  // B70_MINICPMO_CPU_ONLY
