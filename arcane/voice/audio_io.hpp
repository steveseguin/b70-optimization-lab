#pragma once
// arcane/voice/audio_io.hpp
// Clean-room RIFF/WAVE reader/writer (PCM16, PCM24, IEEE F32; mono downmix),
// lock-free SPSC float RingBuffer, linear and Kaiser-windowed sinc resamplers.
// Zero third-party dependencies (C++20 + STL + POSIX/streams only).

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

namespace arcane::voice {

struct WavData {
    uint32_t sample_rate = 0;
    uint16_t channels = 1;        // always 1: read_wav returns downmixed mono samples
    uint16_t source_channels = 1; // original file channel count before downmix
    std::vector<float> samples;   // mono float32 samples
};

namespace audio_detail {

inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void wr_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void wr_u32(std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline bool read_exact(std::istream& is, uint8_t* dst, size_t n) {
    if (n == 0) return true;
    is.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    return is.gcount() == static_cast<std::streamsize>(n) && !is.bad();
}

inline void write_bytes(std::ostream& os, const uint8_t* p, size_t n) {
    os.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
    if (!os) throw std::runtime_error("WAV write failed (I/O error)");
}

// Seekable read-only stream buffer over caller-owned bytes (no copy).
class MemoryStreamBuf : public std::streambuf {
public:
    MemoryStreamBuf(const uint8_t* data, size_t n) {
        if (data == nullptr && n > 0) throw std::invalid_argument("MemoryStreamBuf: null data with n > 0");
        if (n > static_cast<size_t>(std::numeric_limits<std::streamoff>::max())) {
            throw std::invalid_argument("MemoryStreamBuf: size exceeds streamoff range");
        }
        static char empty_char = 0;
        char* p = data ? const_cast<char*>(reinterpret_cast<const char*>(data)) : &empty_char;
        setg(p, p, p + n);
    }

protected:
    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
        if (!(which & std::ios_base::in)) return pos_type(off_type(-1));
        const off_type size = egptr() - eback();
        const off_type base = dir == std::ios_base::beg ? 0 : dir == std::ios_base::end ? size : gptr() - eback();
        if (off < -base || off > size - base) return pos_type(off_type(-1));
        setg(eback(), eback() + base + off, egptr());
        return pos_type(base + off);
    }
    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
        return seekoff(off_type(pos), std::ios_base::beg, which);
    }
};

// Parses a RIFF/WAVE stream positioned at its first byte (shared by read_wav and read_wav_bytes).
inline WavData parse_wav(std::istream& f, uint64_t file_size, double max_duration_sec) {
    if (!(max_duration_sec > 0.0)) {
        throw std::invalid_argument("read_wav: max_duration_sec must be > 0");
    }
    if (file_size < 12) throw std::runtime_error("WAV too small for RIFF header");

    uint8_t hdr[12];
    if (!audio_detail::read_exact(f, hdr, 12)) throw std::runtime_error("WAV truncated RIFF header");
    if (std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("WAV invalid RIFF/WAVE magic");
    }
    const uint32_t riff_size = audio_detail::rd_u32(hdr + 4);
    if (riff_size < 4) throw std::runtime_error("WAV invalid RIFF size");
    if (8ull + static_cast<uint64_t>(riff_size) > file_size) {
        throw std::runtime_error("WAV truncated RIFF: declared RIFF size exceeds available bytes");
    }
    const uint64_t limit = std::min<uint64_t>(file_size, 8ull + static_cast<uint64_t>(riff_size));

    bool have_fmt = false;
    bool have_data = false;
    uint16_t format_tag = 0, channels = 0, bits_per_sample = 0, block_align = 0;
    uint32_t sample_rate = 0;
    uint64_t data_offset = 0, data_bytes = 0;
    uint64_t pos = 12;

    while (pos + 8 <= limit) {
        f.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
        uint8_t chdr[8];
        if (!audio_detail::read_exact(f, chdr, 8)) {
            throw std::runtime_error("WAV truncated chunk header");
        }
        const uint32_t sz = audio_detail::rd_u32(chdr + 4);
        const uint64_t body_pos = pos + 8;
        if (body_pos + static_cast<uint64_t>(sz) > limit) {
            throw std::runtime_error("WAV chunk payload exceeds RIFF bounds");
        }
        if (std::memcmp(chdr, "fmt ", 4) == 0) {
            if (have_fmt) throw std::runtime_error("WAV duplicate fmt chunk");
            if (sz < 16) throw std::runtime_error("WAV fmt chunk too small");
            std::vector<uint8_t> fmt(sz < 64 ? sz : 64);
            if (!audio_detail::read_exact(f, fmt.data(), fmt.size())) {
                throw std::runtime_error("WAV truncated fmt chunk");
            }
            format_tag = audio_detail::rd_u16(fmt.data());
            channels = audio_detail::rd_u16(fmt.data() + 2);
            sample_rate = audio_detail::rd_u32(fmt.data() + 4);
            const uint32_t byte_rate = audio_detail::rd_u32(fmt.data() + 8);
            block_align = audio_detail::rd_u16(fmt.data() + 12);
            bits_per_sample = audio_detail::rd_u16(fmt.data() + 14);
            if (format_tag == 0xFFFEu) {
                if (sz < 40 || fmt.size() < 40) {
                    throw std::runtime_error("WAV WAVE_FORMAT_EXTENSIBLE fmt chunk missing SubFormat");
                }
                const uint16_t cb_size = audio_detail::rd_u16(fmt.data() + 16);
                if (cb_size < 22 || static_cast<size_t>(18u) + cb_size > sz) {
                    throw std::runtime_error("WAV WAVE_FORMAT_EXTENSIBLE invalid cbSize");
                }
                const uint16_t valid_bits = audio_detail::rd_u16(fmt.data() + 18);
                if (valid_bits == 0 || valid_bits > bits_per_sample) {
                    throw std::runtime_error("WAV WAVE_FORMAT_EXTENSIBLE invalid wValidBitsPerSample");
                }
                // KSDATAFORMAT_SUBTYPE_{PCM,IEEE_FLOAT} share the 12-byte GUID tail
                // 0000-0010-8000-00aa00389b71 (GUID fields serialized little-endian).
                static constexpr uint8_t kGuidTail[12] = {
                    0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71
                };
                if (std::memcmp(fmt.data() + 28, kGuidTail, 12) != 0) {
                    throw std::runtime_error("WAV WAVE_FORMAT_EXTENSIBLE SubFormat GUID tail mismatch");
                }
                const uint32_t sub_tag = audio_detail::rd_u32(fmt.data() + 24);
                if (sub_tag != 1u && sub_tag != 3u) {
                    throw std::runtime_error("WAV WAVE_FORMAT_EXTENSIBLE unsupported SubFormat Data1");
                }
                format_tag = static_cast<uint16_t>(sub_tag);
            }
            if (format_tag != 1 && format_tag != 3) {
                throw std::runtime_error("WAV unsupported audio format tag (need PCM or IEEE float)");
            }
            if (format_tag == 1 && bits_per_sample != 16 && bits_per_sample != 24) {
                throw std::runtime_error("WAV PCM bit depth must be 16 or 24");
            }
            if (format_tag == 3 && bits_per_sample != 32) {
                throw std::runtime_error("WAV IEEE float bit depth must be 32");
            }
            if (channels == 0 || channels > 64 || sample_rate == 0 || sample_rate > 768000) {
                throw std::runtime_error("WAV invalid channel count or sample rate");
            }
            const uint16_t expected_align = static_cast<uint16_t>(channels * (bits_per_sample / 8));
            if (block_align != expected_align) {
                throw std::runtime_error("WAV block_align mismatch");
            }
            const uint64_t expected_byte_rate = static_cast<uint64_t>(sample_rate) * static_cast<uint32_t>(block_align);
            if (byte_rate == 0 || expected_byte_rate > 0xFFFFFFFFull ||
                byte_rate != static_cast<uint32_t>(expected_byte_rate)) {
                throw std::runtime_error("WAV byte_rate mismatch or zero");
            }
            have_fmt = true;
        } else if (std::memcmp(chdr, "data", 4) == 0) {
            if (have_data) throw std::runtime_error("WAV duplicate data chunk");
            data_offset = body_pos;
            data_bytes = sz;
            have_data = true;
        }
        // Word-align RIFF chunks (odd-sized chunks are followed by a pad byte).
        const uint64_t next_pos = body_pos + static_cast<uint64_t>(sz) + (sz & 1u);
        if (next_pos > limit) {
            if (body_pos + static_cast<uint64_t>(sz) == limit) {
                pos = limit; // tolerate missing final pad byte at RIFF end
                break;
            }
            throw std::runtime_error("WAV truncated chunk padding");
        }
        pos = next_pos;
    }

    if (!have_fmt) throw std::runtime_error("WAV missing fmt chunk");
    if (!have_data) throw std::runtime_error("WAV missing data chunk");
    if (data_bytes % block_align != 0) {
        throw std::runtime_error("WAV data chunk size not a multiple of block_align");
    }
    if (data_offset + data_bytes > limit) {
        throw std::runtime_error("WAV data chunk truncated");
    }
    const uint64_t frames = data_bytes / block_align;
    if (static_cast<double>(frames) > max_duration_sec * static_cast<double>(sample_rate) + 1e-6) {
        throw std::runtime_error("WAV duration exceeds configured maximum");
    }

    WavData out;
    out.sample_rate = sample_rate;
    out.channels = 1; // downmixed mono
    out.source_channels = channels;
    out.samples.clear();
    out.samples.reserve(static_cast<size_t>(frames));

    f.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);
    const size_t bytes_per_frame = block_align;
    const size_t chunk_frames = 65536;
    std::vector<uint8_t> raw(chunk_frames * bytes_per_frame);
    uint64_t frames_done = 0;
    const int bytes_per_sample = bits_per_sample / 8;
    while (frames_done < frames) {
        const size_t nfr = static_cast<size_t>(std::min<uint64_t>(chunk_frames, frames - frames_done));
        if (!audio_detail::read_exact(f, raw.data(), nfr * bytes_per_frame)) {
            throw std::runtime_error("WAV truncated data payload during read");
        }
        for (size_t i = 0; i < nfr; ++i) {
            const uint8_t* fr = raw.data() + i * bytes_per_frame;
            double acc = 0.0;
            for (uint16_t c = 0; c < channels; ++c) {
                const uint8_t* sp = fr + c * bytes_per_sample;
                if (format_tag == 1 && bits_per_sample == 16) {
                    int16_t v = static_cast<int16_t>(audio_detail::rd_u16(sp));
                    acc += static_cast<double>(v) / 32768.0;
                } else if (format_tag == 1 && bits_per_sample == 24) {
                    int32_t v = static_cast<int32_t>(sp[0] | (static_cast<uint32_t>(sp[1]) << 8) |
                                                     (static_cast<uint32_t>(sp[2]) << 16));
                    if (v & 0x800000) v |= ~0xFFFFFF;
                    acc += static_cast<double>(v) / 8388608.0;
                } else {
                    uint32_t u = audio_detail::rd_u32(sp);
                    float fv;
                    std::memcpy(&fv, &u, sizeof(fv));
                    acc += static_cast<double>(fv);
                }
            }
            out.samples.push_back(static_cast<float>(acc / static_cast<double>(channels)));
        }
        frames_done += nfr;
    }
    return out;
}

} // namespace audio_detail

// Reads a RIFF/WAVE file and downmixes to mono F32.
// Throws std::runtime_error on malformed headers, inconsistent chunk sizes,
// unsupported formats, truncation, or duration exceeding max_duration_sec.
inline WavData read_wav(const std::string& path, double max_duration_sec = 7200.0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("WAV open failed: " + path);
    const std::streamsize end_pos = f.tellg();
    if (end_pos < 0) throw std::runtime_error("WAV size query failed: " + path);
    f.seekg(0, std::ios::beg);
    return audio_detail::parse_wav(f, static_cast<uint64_t>(end_pos), max_duration_sec);
}

// Same as read_wav for a complete WAV image in memory (e.g. an HTTP upload).
inline WavData read_wav_bytes(const uint8_t* data, size_t n, double max_duration_sec = 7200.0) {
    if (data == nullptr && n > 0) throw std::invalid_argument("read_wav_bytes: null data with n > 0");
    if (n > static_cast<size_t>(std::numeric_limits<std::streamoff>::max()) ||
        n > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::invalid_argument("read_wav_bytes: size exceeds stream range");
    }
    audio_detail::MemoryStreamBuf buf(data, n);
    std::istream is(&buf);
    return audio_detail::parse_wav(is, n, max_duration_sec);
}

inline WavData read_wav_bytes(const std::vector<uint8_t>& bytes, double max_duration_sec = 7200.0) {
    return read_wav_bytes(bytes.data(), bytes.size(), max_duration_sec);
}

inline bool try_read_wav(const std::string& path, WavData& out, std::string* err = nullptr,
                         double max_duration_sec = 7200.0) {
    try {
        out = read_wav(path, max_duration_sec);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

namespace audio_detail {

inline std::vector<uint8_t> wav_header(uint16_t format_tag, uint16_t channels, uint32_t sample_rate,
                                       uint16_t bits_per_sample, uint32_t data_bytes) {
    std::vector<uint8_t> h;
    h.reserve(44);
    const uint16_t block_align = static_cast<uint16_t>(channels * (bits_per_sample / 8));
    const uint32_t byte_rate = sample_rate * static_cast<uint32_t>(block_align);
    h.insert(h.end(), {'R', 'I', 'F', 'F'});
    wr_u32(h, 36u + data_bytes);
    h.insert(h.end(), {'W', 'A', 'V', 'E'});
    h.insert(h.end(), {'f', 'm', 't', ' '});
    wr_u32(h, 16u);
    wr_u16(h, format_tag);
    wr_u16(h, channels);
    wr_u32(h, sample_rate);
    wr_u32(h, byte_rate);
    wr_u16(h, block_align);
    wr_u16(h, bits_per_sample);
    h.insert(h.end(), {'d', 'a', 't', 'a'});
    wr_u32(h, data_bytes);
    return h;
}

inline void write_wav_header(std::ostream& os, uint16_t format_tag, uint16_t channels,
                             uint32_t sample_rate, uint16_t bits_per_sample, uint32_t data_bytes) {
    const std::vector<uint8_t> h = wav_header(format_tag, channels, sample_rate, bits_per_sample, data_bytes);
    write_bytes(os, h.data(), h.size());
}

inline void check_wav_write_args(const std::vector<float>& samples, uint32_t sample_rate,
                                 uint16_t channels, uint16_t bits_per_sample = 16) {
    if (sample_rate == 0 || sample_rate > 768000 || channels == 0 || channels > 64) {
        throw std::invalid_argument("WAV write: invalid sample_rate (1..768000) or channels (1..64)");
    }
    if (bits_per_sample == 0 || bits_per_sample % 8 != 0) {
        throw std::invalid_argument("WAV write: invalid bits_per_sample");
    }
    const uint64_t block_align = static_cast<uint64_t>(channels) * (bits_per_sample / 8u);
    if (block_align > std::numeric_limits<uint16_t>::max() ||
        static_cast<uint64_t>(sample_rate) * block_align > std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("WAV write: block_align or byte_rate exceeds 32-bit WAV limits");
    }
    if (samples.size() % channels != 0) {
        throw std::invalid_argument("WAV write: samples.size() must be divisible by channels");
    }
    if (samples.size() > (std::numeric_limits<uint32_t>::max() - 36u) / block_align * channels) {
        throw std::invalid_argument("WAV write: file too large for RIFF/WAVE 32-bit sizes");
    }
}

inline float sanitize_for_pcm_write(float s) noexcept {
    if (std::isnan(s)) return 0.0f;
    if (std::isinf(s)) return s > 0.0f ? 1.0f : -1.0f;
    return s;
}

inline void append_pcm16_le(std::vector<uint8_t>& out, const float* samples, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        const float c = std::clamp(sanitize_for_pcm_write(samples[j]), -1.0f, 1.0f);
        const int32_t q = static_cast<int32_t>(std::lrint(static_cast<double>(c) * 32767.0));
        wr_u16(out, static_cast<uint16_t>(static_cast<int16_t>(q)));
    }
}

} // namespace audio_detail

// Headerless little-endian PCM16 (clamped to [-1, 1]; NaN becomes 0).
inline std::vector<uint8_t> encode_pcm16_le(const float* samples, size_t n) {
    if (samples == nullptr && n > 0) throw std::invalid_argument("encode_pcm16_le: null samples with n > 0");
    if (n > std::numeric_limits<size_t>::max() / 2) {
        throw std::invalid_argument("encode_pcm16_le: sample count too large");
    }
    std::vector<uint8_t> out;
    out.reserve(n * 2);
    audio_detail::append_pcm16_le(out, samples, n);
    return out;
}

inline std::vector<uint8_t> encode_pcm16_le(const std::vector<float>& samples) {
    return encode_pcm16_le(samples.data(), samples.size());
}

// Complete PCM16 WAV image in memory; byte-identical to the file write_wav_pcm16 produces.
inline std::vector<uint8_t> encode_wav_pcm16(const std::vector<float>& samples, uint32_t sample_rate,
                                             uint16_t channels = 1) {
    audio_detail::check_wav_write_args(samples, sample_rate, channels, 16);
    std::vector<uint8_t> out =
        audio_detail::wav_header(1, channels, sample_rate, 16, static_cast<uint32_t>(samples.size() * 2u));
    out.reserve(out.size() + samples.size() * 2);
    audio_detail::append_pcm16_le(out, samples.data(), samples.size());
    return out;
}

inline void write_wav_pcm16(const std::string& path, const std::vector<float>& samples,
                            uint32_t sample_rate, uint16_t channels = 1) {
    audio_detail::check_wav_write_args(samples, sample_rate, channels, 16);
    const uint64_t data_bytes64 = samples.size() * 2u;
    if (data_bytes64 > std::numeric_limits<uint32_t>::max() - 36u) {
        throw std::invalid_argument("WAV write: data too large");
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("WAV create failed: " + path);
    audio_detail::write_wav_header(f, 1, channels, sample_rate, 16, static_cast<uint32_t>(data_bytes64));
    std::vector<uint8_t> packed;
    packed.reserve(65536 * 2);
    size_t i = 0;
    while (i < samples.size()) {
        const size_t n = std::min<size_t>(samples.size() - i, 65536);
        packed.clear();
        audio_detail::append_pcm16_le(packed, samples.data() + i, n);
        audio_detail::write_bytes(f, packed.data(), packed.size());
        i += n;
    }
    if (!f) throw std::runtime_error("WAV write failed: " + path);
}

inline void write_wav_pcm24(const std::string& path, const std::vector<float>& samples,
                            uint32_t sample_rate, uint16_t channels = 1) {
    audio_detail::check_wav_write_args(samples, sample_rate, channels, 24);
    const uint64_t data_bytes64 = samples.size() * 3u;
    if (data_bytes64 > std::numeric_limits<uint32_t>::max() - 36u) {
        throw std::invalid_argument("WAV write: data too large");
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("WAV create failed: " + path);
    audio_detail::write_wav_header(f, 1, channels, sample_rate, 24, static_cast<uint32_t>(data_bytes64));
    const size_t batch = 21845;
    std::vector<uint8_t> packed;
    packed.reserve(batch * 3);
    size_t i = 0;
    while (i < samples.size()) {
        const size_t n = std::min<size_t>(samples.size() - i, batch);
        packed.clear();
        for (size_t j = 0; j < n; ++j) {
            const float c = std::clamp(audio_detail::sanitize_for_pcm_write(samples[i + j]), -1.0f, 1.0f);
            const int32_t q = static_cast<int32_t>(std::lrint(static_cast<double>(c) * 8388607.0));
            const uint32_t u = static_cast<uint32_t>(q) & 0xFFFFFFu;
            packed.push_back(static_cast<uint8_t>(u & 0xFFu));
            packed.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
            packed.push_back(static_cast<uint8_t>((u >> 16) & 0xFFu));
        }
        audio_detail::write_bytes(f, packed.data(), packed.size());
        i += n;
    }
    if (!f) throw std::runtime_error("WAV write failed: " + path);
}

inline void write_wav_f32(const std::string& path, const std::vector<float>& samples,
                          uint32_t sample_rate, uint16_t channels = 1) {
    audio_detail::check_wav_write_args(samples, sample_rate, channels, 32);
    const uint64_t data_bytes64 = samples.size() * 4u;
    if (data_bytes64 > std::numeric_limits<uint32_t>::max() - 36u) {
        throw std::invalid_argument("WAV write: data too large");
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("WAV create failed: " + path);
    audio_detail::write_wav_header(f, 3, channels, sample_rate, 32, static_cast<uint32_t>(data_bytes64));
    const size_t batch = 16384;
    std::vector<uint8_t> packed;
    packed.reserve(batch * 4);
    size_t i = 0;
    while (i < samples.size()) {
        const size_t n = std::min<size_t>(samples.size() - i, batch);
        packed.clear();
        for (size_t j = 0; j < n; ++j) {
            uint32_t u = 0;
            std::memcpy(&u, &samples[i + j], sizeof(u));
            audio_detail::wr_u32(packed, u);
        }
        audio_detail::write_bytes(f, packed.data(), packed.size());
        i += n;
    }
    if (!f) throw std::runtime_error("WAV write failed: " + path);
}

// ---------------------------------------------------------------------------
// Lock-friendly single-producer single-consumer float ring buffer.
// Only producer writes write_pos_, only consumer writes read_pos_.
// ---------------------------------------------------------------------------
class RingBuffer {
public:
    explicit RingBuffer(size_t capacity) : cap_(capacity), buf_(capacity) {
        if (capacity == 0) throw std::invalid_argument("RingBuffer capacity must be > 0");
    }
    RingBuffer(const RingBuffer&) = delete;
    RingBuffer& operator=(const RingBuffer&) = delete;

    size_t capacity() const noexcept { return cap_; }

    // SPSC usage: call from producer or consumer thread only (approximate cross-thread snapshot).
    size_t size() const noexcept {
        const size_t w = write_pos_.load(std::memory_order_acquire);
        const size_t r = read_pos_.load(std::memory_order_acquire);
        return w - r;
    }

    size_t free_space() const noexcept { return cap_ - size(); }
    bool empty() const noexcept { return size() == 0; }
    bool full() const noexcept { return size() >= cap_; }

    size_t push(const float* data, size_t n) {
        if (n == 0) return 0;
        const size_t w = write_pos_.load(std::memory_order_relaxed);
        const size_t r = read_pos_.load(std::memory_order_acquire);
        const size_t avail = cap_ - (w - r);
        const size_t count = std::min(n, avail);
        for (size_t i = 0; i < count; ++i) buf_[(w + i) % cap_] = data[i];
        write_pos_.store(w + count, std::memory_order_release);
        return count;
    }

    bool push(float v) { return push(&v, 1) == 1; }

    size_t pop(float* out, size_t n) {
        if (n == 0) return 0;
        const size_t r = read_pos_.load(std::memory_order_relaxed);
        const size_t w = write_pos_.load(std::memory_order_acquire);
        const size_t avail = w - r;
        const size_t count = std::min(n, avail);
        for (size_t i = 0; i < count; ++i) out[i] = buf_[(r + i) % cap_];
        read_pos_.store(r + count, std::memory_order_release);
        return count;
    }

    std::vector<float> pop(size_t n) {
        std::vector<float> tmp(n);
        const size_t got = pop(tmp.data(), n);
        tmp.resize(got);
        return tmp;
    }

    // Consumer-thread-only reset: discards all currently queued items by advancing read_pos_.
    void clear() {
        const size_t w = write_pos_.load(std::memory_order_acquire);
        read_pos_.store(w, std::memory_order_release);
    }

private:
    size_t cap_;
    std::vector<float> buf_;
    alignas(64) std::atomic<size_t> write_pos_{0};
    alignas(64) std::atomic<size_t> read_pos_{0};
};

// ---------------------------------------------------------------------------
// Resampling: linear + Kaiser-windowed sinc (batch and streaming).
// ---------------------------------------------------------------------------
inline std::vector<float> resample_linear(const std::vector<float>& in, uint32_t in_sr, uint32_t out_sr) {
    if (in_sr == 0 || out_sr == 0) throw std::invalid_argument("resample_linear: sample rates must be > 0");
    if (in.empty()) return {};
    if (in_sr == out_sr) return in;
    const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(in.size()) *
                                                         static_cast<double>(out_sr) / static_cast<double>(in_sr)));
    std::vector<float> out(out_n, 0.0f);
    const double step = static_cast<double>(in_sr) / static_cast<double>(out_sr);
    for (size_t i = 0; i < out_n; ++i) {
        const double pos = static_cast<double>(i) * step;
        const size_t i0 = static_cast<size_t>(pos);
        const size_t i1 = std::min<size_t>(i0 + 1, in.size() - 1);
        const float frac = static_cast<float>(pos - static_cast<double>(i0));
        const float s0 = i0 < in.size() ? in[i0] : in.back();
        const float s1 = i1 < in.size() ? in[i1] : in.back();
        out[i] = s0 + frac * (s1 - s0);
    }
    return out;
}

namespace audio_detail {

inline double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    const double y = (x * x) / 4.0;
    for (int k = 1; k < 60; ++k) {
        term *= y / static_cast<double>(k * k);
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

inline double sinc_pi(double x) {
    if (std::abs(x) < 1e-12) return 1.0;
    constexpr double kPi = 3.14159265358979323846;
    return std::sin(kPi * x) / (kPi * x);
}

} // namespace audio_detail

// Kaiser-windowed sinc streaming resampler.
// Preserves fractional phase across arbitrary chunk sizes; flush() drains the tail
// so concatenated streaming output equals batch resample_kaiser output.
class KaiserResampler {
public:
    KaiserResampler(uint32_t in_sr, uint32_t out_sr, size_t radius = 32, double beta = 8.6,
                    double cutoff_scale = 0.90)
        : in_sr_(in_sr), out_sr_(out_sr), radius_(radius), beta_(beta) {
        if (in_sr == 0 || out_sr == 0) throw std::invalid_argument("KaiserResampler: rates must be > 0");
        if (!std::isfinite(beta) || beta < 0.0 || beta > 50.0) {
            throw std::invalid_argument("KaiserResampler: beta must be finite in [0, 50]");
        }
        if (!std::isfinite(cutoff_scale) || cutoff_scale <= 0.0 || cutoff_scale > 1.0) {
            throw std::invalid_argument("KaiserResampler: cutoff_scale must be finite in (0, 1]");
        }
        if (radius < 1 || radius > 4096) {
            throw std::invalid_argument("KaiserResampler: radius must be in [1, 4096]");
        }
        step_ = static_cast<double>(in_sr_) / static_cast<double>(out_sr_);
        cutoff_ = cutoff_scale * std::min(1.0, static_cast<double>(out_sr_) / static_cast<double>(in_sr_));
        win_table_.resize(4097);
        const double i0_beta = audio_detail::bessel_i0(beta_);
        for (size_t i = 0; i < win_table_.size(); ++i) {
            const double x = static_cast<double>(i) / 4096.0;
            win_table_[i] = audio_detail::bessel_i0(beta_ * std::sqrt(std::max(0.0, 1.0 - x * x))) / i0_beta;
        }
        // Integer and half-integer steps have only one or two exact phases
        // (48/24 kHz to 16 kHz, for example). Cache the original double taps
        // and their ordered sums for the lifetime of this resampler.
        if ((uint64_t{in_sr_} * 2) % out_sr_ == 0) {
            const size_t phases = in_sr_ % out_sr_ == 0 ? 1 : 2;
            phase_taps_.reserve(phases * (2 * radius_ + 1));
            const auto r = static_cast<long long>(radius_);
            for (size_t phase = 0; phase < phases; ++phase) {
                for (long long j = -r; j <= r; ++j) {
                    const double x = static_cast<double>(j) - 0.5 * static_cast<double>(phase);
                    const double kx = x * cutoff_;
                    const double h = audio_detail::sinc_pi(kx) * cutoff_ * window_at(std::abs(x) / static_cast<double>(radius_));
                    phase_taps_.push_back(h);
                    phase_sums_[phase] += h;
                }
            }
        }
        // buf_ holds stream samples starting at absolute index origin_ (initially 0).
    }

    uint32_t in_sr() const noexcept { return in_sr_; }
    uint32_t out_sr() const noexcept { return out_sr_; }

    void reset() {
        buf_.clear();
        origin_ = 0;
        total_in_fed_ = 0;
        next_out_idx_ = 0;
        finished_ = false;
    }

    std::vector<float> push(const float* in, size_t n) {
        if (n > 0 && in == nullptr) {
            throw std::invalid_argument("KaiserResampler: null input pointer with n > 0");
        }
        if (finished_) throw std::logic_error("KaiserResampler: push after flush (call reset first)");
        if (n > 0) {
            buf_.insert(buf_.end(), in, in + n);
            total_in_fed_ += n;
        }
        return drain(false);
    }

    std::vector<float> push(const std::vector<float>& in) {
        return push(in.data(), in.size());
    }

    std::vector<float> flush() {
        finished_ = true;
        auto out = drain(true);
        // Compact internal buffer for memory hygiene.
        std::vector<float>().swap(buf_);
        return out;
    }

    size_t expected_total_output() const noexcept {
        return static_cast<size_t>(std::llround(static_cast<double>(total_in_fed_) *
                                               static_cast<double>(out_sr_) / static_cast<double>(in_sr_)));
    }

private:
    double window_at(double x_abs) const {
        if (!(x_abs >= 0.0 && x_abs < 1.0)) return 0.0;
        const double f = x_abs * 4096.0;
        const size_t i = static_cast<size_t>(f);
        const double frac = f - static_cast<double>(i);
        const double w0 = win_table_[i];
        const double w1 = win_table_[i + 1];
        return w0 + frac * (w1 - w0);
    }

    // Sample at absolute stream position (can be < 0 or >= total_in_fed_ -> zero pad).
    float sample_at(long long idx) const {
        if (idx < 0 || static_cast<unsigned long long>(idx) >= total_in_fed_) return 0.0f;
        const long long rel = idx - static_cast<long long>(origin_);
        if (rel < 0 || static_cast<size_t>(rel) >= buf_.size()) return 0.0f;
        return buf_[static_cast<size_t>(rel)];
    }

    std::vector<float> drain(bool flushing) {
        const size_t target_total = expected_total_output();
        std::vector<float> out;
        if (flushing) {
            const size_t needed = target_total > next_out_idx_ ? target_total - next_out_idx_ : 0;
            out.reserve(needed);
        }
        while (true) {
            if (flushing && next_out_idx_ >= target_total) break;
            const double t = static_cast<double>(next_out_idx_) * step_;
            const long long center = static_cast<long long>(std::floor(t));
            if (!flushing) {
                // Need right support sample (center + radius) inside buffered input:
                // available real input indices are 0 .. total_in_fed_-1
                if (center + static_cast<long long>(radius_) >= static_cast<long long>(total_in_fed_)) break;
            }
            double acc = 0.0;
            double wsum = 0.0;
            // Below 2^52 both the half steps and all center+j integers are
            // exactly representable. Retain the original formula beyond it.
            if (!phase_taps_.empty() && t < 0x1p52) {
                const size_t phase = t == static_cast<double>(center) ? 0 : 1;
                const size_t width = 2 * radius_ + 1;
                const double* taps = phase_taps_.data() + phase * width;
                const long long first = center - static_cast<long long>(radius_);
                const long long rel = first - static_cast<long long>(origin_);
                if (rel >= 0 && static_cast<size_t>(rel) + width <= buf_.size()) {
                    const float* samples = buf_.data() + rel;
                    for (size_t k = 0; k < width; ++k) acc += taps[k] * static_cast<double>(samples[k]);
                } else {
                    for (size_t k = 0; k < width; ++k)
                        acc += taps[k] * static_cast<double>(sample_at(first + static_cast<long long>(k)));
                }
                wsum = phase_sums_[phase];
            } else {
                for (long long j = -static_cast<long long>(radius_); j <= static_cast<long long>(radius_); ++j) {
                    const double x = static_cast<double>(center + j) - t;
                    const double kx = x * cutoff_;
                    const double h = audio_detail::sinc_pi(kx) * cutoff_ * window_at(std::abs(x) / static_cast<double>(radius_));
                    const double s = static_cast<double>(sample_at(center + j));
                    acc += h * s;
                    wsum += h;
                }
            }
            const double val = (std::abs(wsum) > 1e-12) ? (acc / wsum) : 0.0;
            out.push_back(static_cast<float>(val));
            ++next_out_idx_;
        }
        // Compact consumed left history (keep radius_ samples before next center).
        const long long next_center = static_cast<long long>(std::floor(static_cast<double>(next_out_idx_) * step_));
        const long long keep_from_abs = std::max<long long>(0, next_center - static_cast<long long>(radius_));
        if (keep_from_abs > static_cast<long long>(origin_)) {
            const size_t erase_count = std::min(buf_.size(), static_cast<size_t>(keep_from_abs) - origin_);
            buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(erase_count));
            origin_ += erase_count;
        }
        return out;
    }

    uint32_t in_sr_, out_sr_;
    size_t radius_;
    double beta_, step_, cutoff_;
    std::vector<double> win_table_;
    std::vector<double> phase_taps_;
    std::array<double, 2> phase_sums_{};
    std::vector<float> buf_;
    size_t origin_ = 0; // absolute stream index of buf_[0]
    uint64_t total_in_fed_ = 0;
    uint64_t next_out_idx_ = 0;
    bool finished_ = false;
};

inline std::vector<float> resample_kaiser(const std::vector<float>& in, uint32_t in_sr, uint32_t out_sr,
                                          size_t radius = 32, double beta = 8.6) {
    if (in_sr == 0 || out_sr == 0) throw std::invalid_argument("resample_kaiser: sample rates must be > 0");
    if (in.empty()) return {};
    if (in_sr == out_sr) return in;
    KaiserResampler rs(in_sr, out_sr, radius, beta);
    auto a = rs.push(in);
    auto b = rs.flush();
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

inline std::vector<float> resample_sinc(const std::vector<float>& in, uint32_t in_sr, uint32_t out_sr,
                                        size_t radius = 32, double beta = 8.6) {
    return resample_kaiser(in, in_sr, out_sr, radius, beta);
}

} // namespace arcane::voice
