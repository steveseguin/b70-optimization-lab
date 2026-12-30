// arcane/voice/tests/test_voice_foundation_cpu.cpp
// Standalone gtest-free C++20 CPU test suite for the Arcane Voice foundation.
// Build (AVX2): g++ -std=c++20 -O2 -Wall -Wextra -Werror -mavx2 -mfma -mf16c
//   -DB70_SHARED_HOST_ONLY -Iarcane/include/loaders arcane/voice/tests/test_voice_foundation_cpu.cpp -o /tmp/test_voice_avx2 -lm -lpthread
// Build (scalar): same with -DARCANE_VOICE_NO_AVX2=1 (no -mavx2).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <utility>
#include <vector>

#include "../audio_io.hpp"
#include "../simd_avx2.hpp"
#include "../tensor_ops.hpp"
#include "../weights.hpp"
#include "../vad_silero.hpp"
#include "../g2p_en.hpp"

namespace {

namespace fs = std::filesystem;
using namespace arcane::voice;

struct TestFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

size_t g_checks = 0;

struct Registrar {
    Registrar(const std::string& name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

#define TEST_CASE(name) \
    static void test_fn_##name(); \
    static ::Registrar test_reg_##name(#name, test_fn_##name); \
    static void test_fn_##name()

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::ostringstream oss_; \
        oss_ << __FILE__ << ":" << __LINE__ << " CHECK failed: " #cond; \
        throw TestFailure(oss_.str()); \
    } \
} while (0)

#define CHECK_MSG(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::ostringstream oss_; \
        oss_ << __FILE__ << ":" << __LINE__ << " CHECK failed: " #cond " — " << msg; \
        throw TestFailure(oss_.str()); \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol) do { \
    ++g_checks; \
    const double va_ = static_cast<double>(a); \
    const double vb_ = static_cast<double>(b); \
    const double vt_ = static_cast<double>(tol); \
    if (!(std::abs(va_ - vb_) <= vt_)) { \
        std::ostringstream oss_; \
        oss_ << __FILE__ << ":" << __LINE__ << " CHECK_NEAR failed: " #a " vs " #b \
             << " (" << va_ << " vs " << vb_ << ", diff=" << std::abs(va_ - vb_) \
             << " > tol=" << vt_ << ")"; \
        throw TestFailure(oss_.str()); \
    } \
} while (0)

#define CHECK_THROWS(expr) do { \
    ++g_checks; \
    bool threw_ = false; \
    try { (void)(expr); } catch (const std::exception&) { threw_ = true; } \
    if (!threw_) { \
        std::ostringstream oss_; \
        oss_ << __FILE__ << ":" << __LINE__ << " expected exception from: " #expr; \
        throw TestFailure(oss_.str()); \
    } \
} while (0)

std::string temp_dir() {
    static std::string dir = []() {
#ifdef _WIN32
        const auto pid = ::_getpid();
#else
        const auto pid = ::getpid();
#endif
        const auto p = fs::temp_directory_path() / ("arcane_voice_test_" + std::to_string(pid));
        fs::create_directories(p);
        return p.string();
    }();
    return dir;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

std::vector<float> make_sine(double freq_hz, uint32_t sample_rate, double seconds, double amp = 0.8) {
    const size_t n = static_cast<size_t>(std::llround(seconds * sample_rate));
    std::vector<float> out(n);
    const double w = 2.0 * 3.14159265358979323846 * freq_hz / sample_rate;
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(amp * std::sin(w * static_cast<double>(i)));
    return out;
}

// Least-squares fit of A*sin(wt) + B*cos(wt) on interior segment; returns residual-to-signal ratio.
double tone_residual_ratio(const std::vector<float>& x, double freq_hz, uint32_t sr, size_t skip, size_t count) {
    count = std::min(count, x.size() - skip);
    double ss = 0, cc = 0, cs = 0, xs = 0, xc = 0, xx = 0;
    const double w = 2.0 * 3.14159265358979323846 * freq_hz / sr;
    for (size_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i + skip) / sr;
        const double s = std::sin(w * t * sr), c = std::cos(w * t * sr);
        const double v = x[skip + i];
        ss += s * s; cc += c * c; cs += s * c;
        xs += v * s; xc += v * c; xx += v * v;
    }
    const double det = ss * cc - cs * cs;
    const double a = det > 1e-12 ? (cc * xs - cs * xc) / det : 0.0;
    const double b = det > 1e-12 ? (ss * xc - cs * xs) / det : 0.0;
    double res = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double t = static_cast<double>(i + skip) / sr;
        const double d = static_cast<double>(x[skip + i]) - (a * std::sin(w * t * sr) + b * std::cos(w * t * sr));
        res += d * d;
    }
    return std::sqrt(res / std::max(xx, 1e-30));
}

double dominant_freq_est(const std::vector<float>& x, uint32_t sr, size_t skip, size_t count) {
    // Zero-crossing based frequency estimate for clean single tones.
    count = std::min(count, x.size() - skip);
    size_t crossings = 0;
    for (size_t i = 1; i < count; ++i) {
        if ((x[skip + i - 1] < 0.0f) != (x[skip + i] < 0.0f)) ++crossings;
    }
    if (count < 2 || crossings == 0) return 0.0;
    const double dur = static_cast<double>(count - 1) / sr;
    return static_cast<double>(crossings) / (2.0 * dur);
}

void write_u32_le_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// ---------------------------------------------------------------------------
// audio_io tests
// ---------------------------------------------------------------------------

TEST_CASE(wav_pcm16_mono_roundtrip) {
    const auto sig = make_sine(440.0, 16000, 1.0, 0.7);
    const std::string p = temp_dir() + "/pcm16_mono.wav";
    write_wav_pcm16(p, sig, 16000, 1);
    const auto rd = read_wav(p);
    CHECK(rd.sample_rate == 16000);
    CHECK(rd.channels == 1 && rd.source_channels == 1);
    CHECK(rd.samples.size() == sig.size());
    CHECK(max_abs_diff(rd.samples, sig) < 1e-3f);
}

TEST_CASE(wav_pcm24_mono_roundtrip) {
    const auto sig = make_sine(997.0, 24000, 0.25, 0.95);
    const std::string p = temp_dir() + "/pcm24_mono.wav";
    write_wav_pcm24(p, sig, 24000, 1);
    const auto rd = read_wav(p);
    CHECK(rd.sample_rate == 24000);
    CHECK(rd.samples.size() == sig.size());
    CHECK(max_abs_diff(rd.samples, sig) < 1e-6f);
}

TEST_CASE(wav_f32_roundtrip_and_stereo_downmix) {
    const size_t n = 4000;
    std::vector<float> stereo(2 * n), expected_mono(n);
    for (size_t i = 0; i < n; ++i) {
        stereo[2 * i] = 0.25f * std::sin(0.01f * static_cast<float>(i)) + 0.1f;
        stereo[2 * i + 1] = -0.15f * std::cos(0.02f * static_cast<float>(i));
        expected_mono[i] = 0.5f * (stereo[2 * i] + stereo[2 * i + 1]);
    }
    const std::string pf = temp_dir() + "/f32_stereo.wav";
    write_wav_f32(pf, stereo, 48000, 2);
    const auto rf = read_wav(pf);
    CHECK(rf.sample_rate == 48000 && rf.channels == 1 && rf.source_channels == 2);
    CHECK(rf.samples.size() == n);
    CHECK(max_abs_diff(rf.samples, expected_mono) == 0.0f); // exact IEEE F32 downmix

    const std::string pm = temp_dir() + "/f32_mono.wav";
    const auto mono = make_sine(300.0, 22050, 0.1, 0.5);
    write_wav_f32(pm, mono, 22050, 1);
    const auto rm = read_wav(pm);
    CHECK(max_abs_diff(rm.samples, mono) == 0.0f);
}

TEST_CASE(wav_odd_chunk_padding_and_list_metadata) {
    // Manually build WAV with odd-sized LIST chunk (5 bytes + 1 pad byte) before data.
    std::vector<uint8_t> b;
    auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF)); };
    auto w16 = [&](uint16_t v) { b.push_back(static_cast<uint8_t>(v & 0xFF)); b.push_back(static_cast<uint8_t>(v >> 8)); };
    auto tag = [&](const char* s) { for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(s[i])); };
    const uint32_t data_bytes = 4 * 2; // 4 PCM16 mono samples
    tag("RIFF"); w32(36 + 8 + 6 + data_bytes); tag("WAVE");
    tag("fmt "); w32(16); w16(1); w16(1); w32(16000); w32(32000); w16(2); w16(16);
    tag("LIST"); w32(5); tag("INFO"); b.push_back('x'); b.push_back(0); // 5 bytes + pad byte
    tag("data"); w32(data_bytes);
    w16(1000); w16(2000); w16(3000); w16(4000);
    const std::string p = temp_dir() + "/odd_chunk.wav";
    write_u32_le_file(p, b);
    const auto rd = read_wav(p);
    CHECK(rd.samples.size() == 4);
    CHECK_NEAR(rd.samples[0], 1000.0 / 32768.0, 1e-7);
    CHECK_NEAR(rd.samples[3], 4000.0 / 32768.0, 1e-7);
}

TEST_CASE(wav_rejects_truncation_bad_headers_and_duration_cap) {
    const auto sig = make_sine(500.0, 16000, 2.0, 0.5); // 2 seconds
    const std::string p = temp_dir() + "/valid_2s.wav";
    write_wav_pcm16(p, sig, 16000, 1);
    WavData out;
    std::string err;
    CHECK(try_read_wav(p, out, &err, 5.0));
    CHECK(!try_read_wav(p, out, &err, 1.0)); // duration cap 1.0 s rejects 2.0 s file
    CHECK(!err.empty());
    CHECK_THROWS(read_wav(p, 0.5));

    const auto full = read_file_bytes(p);
    // 1. Truncated mid-data
    std::string t1 = temp_dir() + "/trunc.wav";
    write_u32_le_file(t1, std::vector<uint8_t>(full.begin(), full.begin() + full.size() / 2));
    CHECK(!try_read_wav(t1, out, &err));
    // 2. Truncated inside data (chop 100 bytes off payload while header claims full)
    std::string t2 = temp_dir() + "/trunc100.wav";
    write_u32_le_file(t2, std::vector<uint8_t>(full.begin(), full.end() - 100));
    CHECK(!try_read_wav(t2, out, &err));
    // 3. Bad magic
    std::string t3 = temp_dir() + "/badmagic.wav";
    auto bad = full; bad[0] = 'X';
    write_u32_le_file(t3, bad);
    CHECK(!try_read_wav(t3, out, &err));
    // 4. Bad fmt size (8 bytes)
    std::string t4 = temp_dir() + "/badfmt.wav";
    bad = full; bad[16] = 8;
    write_u32_le_file(t4, bad);
    CHECK(!try_read_wav(t4, out, &err));
    // 5. Data size not multiple of block_align
    std::string t5 = temp_dir() + "/baddataalign.wav";
    bad = full; bad[40] = 3; // data size low byte -> non-even
    write_u32_le_file(t5, bad);
    CHECK(!try_read_wav(t5, out, &err));
}

TEST_CASE(ringbuffer_wraparound_overflow_and_spsc_stress) {
    RingBuffer rb(64);
    std::vector<float> in(50), out(40);
    for (size_t i = 0; i < 50; ++i) in[i] = static_cast<float>(i);
    CHECK(rb.push(in.data(), in.size()) == 50);
    CHECK(rb.size() == 50);
    CHECK(rb.pop(out.data(), 40) == 40);
    for (size_t i = 0; i < 40; ++i) CHECK(out[i] == static_cast<float>(i));
    std::vector<float> in2(54), out2(64);
    for (size_t i = 0; i < 54; ++i) in2[i] = static_cast<float>(50 + i);
    CHECK(rb.push(in2.data(), 54) == 54); // 10 remaining + 54 = 64 (full capacity)
    CHECK(rb.full());
    CHECK(!rb.push(123.0f)); // overflow refused
    CHECK(rb.pop(out2.data(), 64) == 64);
    for (size_t i = 0; i < 64; ++i) CHECK(out2[i] == static_cast<float>(40 + i));
    CHECK(rb.empty());
    CHECK_THROWS(RingBuffer(0));

    // Multithreaded SPSC stress
    RingBuffer q(257);
    const size_t total = 200000;
    std::atomic<bool> producer_ok{true};
    std::thread prod([&]() {
        size_t sent = 0;
        std::vector<float> batch(31);
        while (sent < total) {
            const size_t n = std::min<size_t>(batch.size(), total - sent);
            for (size_t i = 0; i < n; ++i) batch[i] = static_cast<float>(sent + i);
            const size_t wrote = q.push(batch.data(), n);
            sent += wrote;
            if (wrote == 0) std::this_thread::yield();
        }
        producer_ok.store(true);
    });
    std::vector<float> received;
    received.reserve(total);
    std::vector<float> scratch(29);
    while (received.size() < total) {
        const size_t got = q.pop(scratch.data(), scratch.size());
        for (size_t i = 0; i < got; ++i) received.push_back(scratch[i]);
        if (got == 0) std::this_thread::yield();
    }
    prod.join();
    CHECK(producer_ok.load());
    CHECK(received.size() == total);
    bool exact_order = true;
    for (size_t i = 0; i < total; ++i) {
        if (received[i] != static_cast<float>(i)) { exact_order = false; break; }
    }
    CHECK(exact_order);
}

TEST_CASE(resample_linear_dc_and_length) {
    const std::vector<float> dc(1600, 0.5f);
    const auto up = resample_linear(dc, 16000, 48000);
    CHECK(up.size() == 4800);
    CHECK(max_abs_diff(up, std::vector<float>(up.size(), 0.5f)) < 1e-6f);
    CHECK(resample_linear(dc, 16000, 16000) == dc);
}

// Independent pre-cache formula. Keep both sums in the original left-to-right
// order and include every zero-padded tap in the normalization.
std::vector<float> reference_kaiser(const std::vector<float>& input, uint32_t src, uint32_t dst,
                                    size_t radius, double beta, double scale) {
    const double step = static_cast<double>(src) / dst;
    const double cutoff = scale * std::min(1.0, static_cast<double>(dst) / src);
    std::vector<double> window(4097);
    for (size_t i = 0; i < window.size(); ++i) {
        const double x = static_cast<double>(i) / 4096.0;
        window[i] = audio_detail::bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - x * x))) /
                    audio_detail::bessel_i0(beta);
    }
    const auto at = [&](double x) {
        if (!(x >= 0.0 && x < 1.0)) return 0.0;
        const double f = x * 4096.0;
        const size_t i = static_cast<size_t>(f);
        return window[i] + (f - static_cast<double>(i)) * (window[i + 1] - window[i]);
    };
    std::vector<float> out(static_cast<size_t>(std::llround(static_cast<double>(input.size()) * dst / src)));
    for (size_t i = 0; i < out.size(); ++i) {
        const double t = static_cast<double>(i) * step;
        const auto center = static_cast<long long>(std::floor(t));
        double acc = 0.0, wsum = 0.0;
        for (long long j = -static_cast<long long>(radius); j <= static_cast<long long>(radius); ++j) {
            const long long index = center + j;
            const double x = static_cast<double>(index) - t;
            const double h = audio_detail::sinc_pi(x * cutoff) * cutoff * at(std::abs(x) / static_cast<double>(radius));
            const double s = index >= 0 && static_cast<size_t>(index) < input.size() ? input[static_cast<size_t>(index)] : 0.0f;
            acc += h * s;
            wsum += h;
        }
        out[i] = static_cast<float>(std::abs(wsum) > 1e-12 ? acc / wsum : 0.0);
    }
    return out;
}

TEST_CASE(kaiser_exact_taps_match_uncached_stream_and_flush) {
    struct Case { uint32_t src, dst; size_t radius; double beta, scale; };
    const Case cases[] = {
        {24000, 16000, 32, 8.6, 0.9}, {48000, 16000, 32, 8.6, 0.9},
        {24000, 16000, 13, 0.0, 1.0}, {48000, 16000, 37, 12.5, 0.83},
        {8000, 16000, 1, 8.6, 0.9}, {16000, 16000, 8, 50.0, 0.75},
        {44100, 16000, 32, 8.6, 0.9}, {16000, 24000, 19, 8.6, 0.9},
    };
    std::mt19937 rng(7357);
    std::vector<float> input(4099);
    for (float& v : input) v = static_cast<float>(static_cast<int>(rng() & 65535) - 32768) / 32768.0f;
    input.front() = -1.0f;
    input.back() = 1.0f;
    for (const auto& c : cases) {
        const auto expected = reference_kaiser(input, c.src, c.dst, c.radius, c.beta, c.scale);
        KaiserResampler rs(c.src, c.dst, c.radius, c.beta, c.scale);
        const double step = static_cast<double>(c.src) / c.dst;
        for (bool chunked : {false, true}) {
            rs.reset();
            size_t consumed = 0, produced = 0;
            auto check = [&](const std::vector<float>& part) {
                CHECK(produced + part.size() <= expected.size());
                CHECK_MSG(part.empty() || std::memcmp(part.data(), expected.data() + produced,
                                                      part.size() * sizeof(float)) == 0,
                          "Kaiser bit mismatch at output block " << produced << " for " << c.src << " -> " << c.dst);
                produced += part.size();
            };
            while (consumed < input.size()) {
                const auto n = chunked ? std::min<size_t>(1 + rng() % 117, input.size() - consumed) : input.size();
                check(rs.push(input.data() + consumed, n));
                consumed += n;
                CHECK(std::floor(static_cast<double>(produced) * step) + c.radius >= consumed);
                if (produced) CHECK(std::floor(static_cast<double>(produced - 1) * step) + c.radius < consumed);
            }
            check(rs.flush());
            CHECK(produced == expected.size() && rs.flush().empty());
        }
        // Reset mid-stream discards both history and the fractional position.
        rs.reset();
        (void)rs.push(input.data(), 97);
        rs.reset();
        CHECK(rs.push(input.data(), 1).empty());
        const auto tiny = rs.flush();
        const auto ref = reference_kaiser({input[0]}, c.src, c.dst, c.radius, c.beta, c.scale);
        CHECK(tiny.size() == ref.size() && (tiny.empty() || std::memcmp(tiny.data(), ref.data(), tiny.size() * sizeof(float)) == 0));
    }
}

TEST_CASE(resample_kaiser_sinc_tone_preservation_and_streaming) {
    struct Case { uint32_t in_sr, out_sr; double freq; };
    const Case cases[] = {
        {16000, 24000, 1000.0}, {24000, 16000, 1000.0}, {16000, 48000, 2000.0},
        {48000, 16000, 1500.0}, {16000, 48000, 440.0}, {24000, 48000, 3000.0},
        {48000, 24000, 2500.0}
    };
    for (const auto& c : cases) {
        const auto in = make_sine(c.freq, c.in_sr, 0.4, 0.8);
        const auto out = resample_kaiser(in, c.in_sr, c.out_sr);
        const size_t expected_n = static_cast<size_t>(std::llround(static_cast<double>(in.size()) * c.out_sr / c.in_sr));
        CHECK_MSG(out.size() == expected_n, "size mismatch " << out.size() << " vs " << expected_n);
        const size_t skip = std::min<size_t>(out.size() / 8, 2048);
        const size_t count = out.size() - 2 * skip;
        const double f_est = dominant_freq_est(out, c.out_sr, skip, count);
        CHECK_NEAR(f_est, c.freq, std::max(5.0, c.freq * 0.01));
        const double res = tone_residual_ratio(out, c.freq, c.out_sr, skip, count);
        CHECK_MSG(res < 0.05, "sinc residual ratio too high (" << res << ") for " << c.in_sr << "->" << c.out_sr);
    }

    // Streaming with irregular chunk sizes must match batch output.
    const auto in = make_sine(1200.0, 16000, 0.25, 0.7);
    const auto batch = resample_sinc(in, 16000, 22050);
    KaiserResampler rs(16000, 22050);
    std::vector<float> streamed;
    size_t pos = 0;
    const size_t chunk_sizes[] = {37, 511, 1024, 13, 250, 77, 1900};
    size_t ci = 0;
    while (pos < in.size()) {
        const size_t n = std::min(chunk_sizes[ci++ % 7], in.size() - pos);
        auto part = rs.push(in.data() + pos, n);
        streamed.insert(streamed.end(), part.begin(), part.end());
        pos += n;
    }
    auto tail = rs.flush();
    streamed.insert(streamed.end(), tail.begin(), tail.end());
    CHECK(streamed.size() == batch.size());
    CHECK(max_abs_diff(streamed, batch) < 1e-6f);
}

// ---------------------------------------------------------------------------
// simd_avx2 tests (dispatched vs scalar_ref + double reference)
// ---------------------------------------------------------------------------

TEST_CASE(simd_runtime_dispatch_capability) {
#ifdef ARCANE_VOICE_NO_AVX2
    CHECK(!simd::has_avx2_fma_f16c());
#else
    std::cout << "  [info] AVX2+FMA+F16C runtime dispatch active: " << simd::has_avx2_fma_f16c() << "\n";
#endif
}

TEST_CASE(simd_f16_f32_exhaustive_and_random_parity) {
    // Every possible binary16 bit pattern (65536 values)
    std::vector<uint16_t> all_h(65536);
    for (uint32_t i = 0; i < 65536; ++i) all_h[i] = static_cast<uint16_t>(i);
    std::vector<float> ref_f(65536), simd_f(65536);
    simd::scalar_ref::f16_to_f32(all_h.data(), ref_f.data(), all_h.size());
    simd::f16_to_f32(all_h.data(), simd_f.data(), all_h.size());
    for (size_t i = 0; i < all_h.size(); ++i) {
        if (std::isnan(ref_f[i])) { if (std::isnan(simd_f[i])) { ++g_checks; continue; } ++g_checks; CHECK(std::isnan(simd_f[i])); }
        uint32_t ra = 0, rb = 0;
        std::memcpy(&ra, &ref_f[i], 4);
        std::memcpy(&rb, &simd_f[i], 4);
        if (ra != rb) CHECK_MSG(false, "f16_to_f32 bit mismatch at half 0x" << std::hex << all_h[i]);
        ++g_checks;
    }

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-65504.0f, 65504.0f);
    std::vector<float> src(1003);
    for (auto& v : src) v = dist(rng);
    src[0] = 0.0f; src[1] = -0.0f; src[2] = 1e-7f; src[3] = -1e-4f; src[4] = 65504.0f; src[5] = -65504.0f;
    src[6] = 6.103515625e-5f; src[7] = 5.9604645e-8f; // half normal min / subnormal min
    std::vector<uint16_t> href(src.size()), hgot(src.size());
    simd::scalar_ref::f32_to_f16(src.data(), href.data(), src.size());
    simd::f32_to_f16(src.data(), hgot.data(), src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        if (href[i] != hgot[i]) CHECK_MSG(false, "f32_to_f16 bit mismatch at i=" << i << " src=" << src[i]);
        ++g_checks;
    }
    std::vector<float> back(src.size());
    simd::f16_to_f32(hgot.data(), back.data(), back.size());
    for (size_t i = 8; i < src.size(); ++i) {
        CHECK(std::abs(back[i] - src[i]) <= std::max(1e-6f, std::abs(src[i]) * 1e-3f));
    }
}

TEST_CASE(simd_dot_and_gemv_parity) {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t n : {size_t(7), size_t(257), size_t(512), size_t(1024)}) {
        std::vector<float> a(n), b(n);
        for (size_t i = 0; i < n; ++i) { a[i] = dist(rng); b[i] = dist(rng); }
        std::vector<uint16_t> bh(n);
        simd::f32_to_f16(b.data(), bh.data(), n);
        const float d_ref = simd::scalar_ref::dot_f32(a.data(), b.data(), n);
        const float d_got = simd::dot_f32(a.data(), b.data(), n);
        CHECK_NEAR(d_ref, d_got, 1e-5);
        double d64 = 0.0;
        for (size_t i = 0; i < n; ++i) d64 += static_cast<double>(a[i]) * b[i];
        CHECK_NEAR(d_got, d64, 1e-4);
        CHECK_NEAR(simd::dot_f32_f16(a.data(), bh.data(), n),
                   simd::scalar_ref::dot_f32_f16(a.data(), bh.data(), n), 1e-5);
    }

    const size_t rows = 37, cols = 129;
    std::vector<float> w(rows * cols), x(cols);
    for (auto& v : w) v = dist(rng);
    for (auto& v : x) v = dist(rng);
    std::vector<uint16_t> wh(w.size());
    simd::f32_to_f16(w.data(), wh.data(), w.size());
    std::vector<float> y1(rows, 0.0f), y2(rows, 0.0f);
    simd::gemv_f32(w.data(), x.data(), y1.data(), rows, cols);
    simd::scalar_ref::gemv_f32(w.data(), x.data(), y2.data(), rows, cols);
    CHECK(max_abs_diff(y1, y2) <= 1e-5f);
    // accumulate F16 GEMV onto y1 (currently F32 gemv result)
    simd::gemv_f32_f16(wh.data(), x.data(), y1.data(), rows, cols, true);
    std::vector<float> y2_init(rows, 0.0f);
    simd::scalar_ref::gemv_f32(w.data(), x.data(), y2_init.data(), rows, cols);
    for (size_t r = 0; r < rows; ++r) {
        y2_init[r] += simd::scalar_ref::dot_f32_f16(x.data(), wh.data() + r * cols, cols);
    }
    CHECK(max_abs_diff(y1, y2_init) <= 1e-5f);
    CHECK(max_abs_diff(y1, std::vector<float>(rows, 0.0f)) > 1.0f); // non-trivial values
}

TEST_CASE(simd_conv1d_parity_various_params) {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    struct Cfg { size_t ic, il, oc, ks, stride, dil, pad, groups; bool bias; };
    const Cfg cfgs[] = {
        {3, 101, 7, 5, 1, 1, 0, 1, true},
        {4, 128, 8, 3, 2, 2, 3, 1, true},
        {8, 64, 8, 5, 1, 1, 2, 8, false},   // depthwise
        {6, 97, 10, 4, 1, 1, 2, 2, true},   // groups=2
        {2, 33, 5, 9, 3, 1, 4, 1, false}
    };
    for (const auto& c : cfgs) {
        std::vector<float> in(c.ic * c.il), w(c.oc * (c.ic / c.groups) * c.ks), bias(c.oc);
        for (auto& v : in) v = dist(rng);
        for (auto& v : w) v = dist(rng);
        for (auto& v : bias) v = dist(rng);
        const size_t ol = simd::conv1d_out_len(c.il, c.ks, c.stride, c.dil, c.pad);
        std::vector<float> y1(c.oc * ol), y2(c.oc * ol, -99.0f);
        simd::conv1d_f32(in.data(), c.ic, c.il, w.data(), c.oc, c.ks, y1.data(),
                         c.stride, c.dil, c.pad, c.groups, c.bias ? bias.data() : nullptr);
        simd::scalar_ref::conv1d_f32(in.data(), c.ic, c.il, w.data(), c.oc, c.ks, y2.data(),
                                     c.stride, c.dil, c.pad, c.groups, c.bias ? bias.data() : nullptr);
        CHECK_MSG(max_abs_diff(y1, y2) <= 1e-5f, "conv1d parity mismatch cfg ic=" << c.ic);
    }
    CHECK_THROWS(simd::conv1d_out_len(10, 5, 0, 1, 0));
    CHECK_THROWS(simd::conv1d_out_len(3, 5, 1, 1, 0)); // kernel > padded input
}

TEST_CASE(simd_layernorm_groupnorm_parity) {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t cols : {size_t(64), size_t(77)}) {
        const size_t rows = 5;
        std::vector<float> x(rows * cols), w(cols), b(cols), y1(rows * cols), y2(rows * cols);
        for (auto& v : x) v = dist(rng);
        for (auto& v : w) v = 1.0f + 0.1f * dist(rng);
        for (auto& v : b) v = 0.1f * dist(rng);
        simd::layernorm_f32(x.data(), y1.data(), rows, cols, w.data(), b.data(), 1e-5f);
        simd::scalar_ref::layernorm_f32(x.data(), y2.data(), rows, cols, w.data(), b.data(), 1e-5f);
        CHECK(max_abs_diff(y1, y2) <= 1e-5f);
        // Mean ~ 0 when weight=1,bias=0
        simd::layernorm_f32(x.data(), y1.data(), rows, cols, nullptr, nullptr, 1e-5f);
        double mean = 0.0;
        for (size_t c = 0; c < cols; ++c) mean += y1[c];
        CHECK(std::abs(mean / cols) < 1e-5);
    }

    const size_t N = 2, C = 12, L = 13, G = 3;
    std::vector<float> x(N * C * L), w(C), b(C), y1(N * C * L), y2(N * C * L);
    for (auto& v : x) v = dist(rng);
    for (size_t i = 0; i < C; ++i) { w[i] = 1.2f; b[i] = 0.05f * static_cast<float>(i); }
    simd::groupnorm_f32(x.data(), y1.data(), N, C, L, G, w.data(), b.data(), 1e-5f);
    simd::scalar_ref::groupnorm_f32(x.data(), y2.data(), N, C, L, G, w.data(), b.data(), 1e-5f);
    CHECK(max_abs_diff(y1, y2) <= 1e-5f);
    CHECK_THROWS(simd::groupnorm_f32(x.data(), y1.data(), N, C, L, 5, nullptr, nullptr, 1e-5f));
}

TEST_CASE(simd_gelu_silu_snake_parity) {
    std::vector<float> x(1021), y1(1021), y2(1021);
    for (size_t i = 0; i < x.size(); ++i) x[i] = -8.0f + 16.0f * static_cast<float>(i) / 1020.0f;
    simd::gelu_f32(x.data(), y1.data(), x.size());
    simd::scalar_ref::gelu_f32(x.data(), y2.data(), x.size());
    CHECK(max_abs_diff(y1, y2) <= 1e-5f);
    simd::silu_f32(x.data(), y1.data(), x.size());
    simd::scalar_ref::silu_f32(x.data(), y2.data(), x.size());
    CHECK(max_abs_diff(y1, y2) <= 1e-5f);
    for (float alpha : {1.0f, 2.5f, 0.5f}) {
        simd::snake_f32(x.data(), y1.data(), x.size(), alpha);
        simd::scalar_ref::snake_f32(x.data(), y2.data(), x.size(), alpha);
        CHECK(max_abs_diff(y1, y2) <= 1e-5f);
    }
    float z = 0.0f, out = -1.0f;
    simd::snake_f32(&z, &out, 1, 1.0f);
    CHECK_NEAR(out, 0.0f, 1e-7);
    simd::gelu_f32(&z, &out, 1);
    CHECK_NEAR(out, 0.0f, 1e-7);
    simd::silu_f32(&z, &out, 1);
    CHECK_NEAR(out, 0.0f, 1e-7);
}

TEST_CASE(simd_fft_ifft_and_stft_istft_reconstruction) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<simd::complex_f> a(1024);
    for (auto& v : a) v = simd::complex_f(dist(rng), dist(rng));
    const auto orig = a;
    simd::fft_inplace(a, false);
    // Parseval / DC check: DC bin equals sum of original
    simd::complex_f dcsum(0.0f, 0.0f);
    for (const auto& v : orig) dcsum += v;
    CHECK(std::abs(a[0] - dcsum) < 1e-3f);
    simd::fft_inplace(a, true);
    float max_e = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) max_e = std::max(max_e, std::abs(a[i] - orig[i]));
    CHECK(max_e <= 1e-5f);
    std::vector<simd::complex_f> bad_fft(100);
    CHECK_THROWS(simd::fft_inplace(bad_fft, false));

    // STFT / overlap-add iSTFT reconstruction
    std::vector<float> sig(4096);
    for (size_t i = 0; i < sig.size(); ++i) {
        sig[i] = 0.5f * std::sin(2.0 * 3.14159265 * 440.0 * static_cast<double>(i) / 16000.0) +
                 0.3f * std::cos(2.0 * 3.14159265 * 1730.0 * static_cast<double>(i) / 16000.0) +
                 0.1f * dist(rng);
    }
    for (size_t hop : {size_t(128), size_t(64)}) {
        const size_t n_fft = 512;
        const auto spec = simd::stft(sig, n_fft, hop, n_fft, true);
        CHECK(spec.size() == sig.size() / hop + 1);
        CHECK(spec[0].size() == n_fft / 2 + 1);
        const auto rec = simd::istft(spec, n_fft, hop, n_fft, sig.size(), true);
        CHECK(rec.size() == sig.size());
        CHECK(max_abs_diff(rec, sig) < 1e-4f);
    }
}

TEST_CASE(simd_log_mel_and_filterbank) {
    const uint32_t sr = 16000;
    const size_t n_fft = 512, n_mels = 80;
    const auto fb = simd::mel_filterbank(n_mels, n_fft, sr);
    CHECK(fb.size() == n_mels && fb[0].size() == n_fft / 2 + 1);
    for (size_t m = 0; m < n_mels; ++m) {
        double sum = 0.0;
        for (float v : fb[m]) { CHECK(v >= 0.0f); sum += v; }
        CHECK(sum > 0.0);
    }
    const auto tone1k = make_sine(1000.0, sr, 1.0, 0.8);
    const auto lmel = simd::log_mel_spectrogram(tone1k, sr, n_mels, n_fft, 256);
    CHECK(lmel.size() == n_mels);
    CHECK(lmel[0].size() == 1 + tone1k.size() / 256);
    // Compare average energy in bands near 1000 Hz vs near 7000 Hz.
    auto bin_for_freq = [&](double f) { return static_cast<size_t>(f * n_fft / sr); };
    size_t low_band = 0, high_band = 0;
    double low_e = -1e30, high_e = -1e30;
    for (size_t m = 0; m < n_mels; ++m) {
        // Find peak mel channel center roughly by argmax weight
        double best = -1.0; size_t bestk = 0;
        for (size_t k = 0; k <= n_fft / 2; ++k) if (fb[m][k] > best) { best = fb[m][k]; bestk = k; }
        if (std::abs(static_cast<double>(bestk) - static_cast<double>(bin_for_freq(1000))) < 3) {
            if (low_e < -1e20 || lmel[m][10] > low_e) { low_e = lmel[m][10]; low_band = m; }
        }
        if (std::abs(static_cast<double>(bestk) - static_cast<double>(bin_for_freq(7000))) < 8) {
            if (high_e < -1e20 || lmel[m][10] > high_e) { high_e = lmel[m][10]; high_band = m; }
        }
    }
    (void)low_band; (void)high_band;
    CHECK(low_e > high_e + 10.0); // 1000 Hz tone has far more energy at 1 kHz mel bins than 7 kHz
}

// ---------------------------------------------------------------------------
// tensor_ops backend dispatch test
// ---------------------------------------------------------------------------

TEST_CASE(tensor_ops_cpu_backend_dispatch_and_custom_vtable) {
    const auto& b = tensor_ops::cpu_backend();
    CHECK(b.valid());
    std::string n(b.name);
    CHECK(!n.empty());

    const size_t rows = 4, cols = 16;
    std::vector<float> w(rows * cols, 0.25f), x(cols, 1.0f), y(rows, 0.0f), y_ref(rows, 0.0f);
    std::vector<uint16_t> wh(w.size(), 0x3400); // half 0.25
    b.gemv_f32(b.ctx, w.data(), x.data(), y.data(), rows, cols, false);
    simd::gemv_f32(w.data(), x.data(), y_ref.data(), rows, cols);
    CHECK(max_abs_diff(y, y_ref) == 0.0f);
    b.gemv_f32_f16(b.ctx, wh.data(), x.data(), y.data(), rows, cols, false);
    simd::gemv_f32_f16(wh.data(), x.data(), y_ref.data(), rows, cols);
    CHECK(max_abs_diff(y, y_ref) == 0.0f);

    const size_t co_len = simd::conv1d_out_len(32, 3, 1, 1, 1);
    std::vector<float> cin(2 * 32, 0.5f), cw(3 * 2 * 3, 0.25f), co(3 * co_len), co_ref(3 * co_len);
    b.conv1d(b.ctx, cin.data(), 2, 32, cw.data(), 3, 3, co.data(), 1, 1, 1, 1, nullptr);
    simd::conv1d_f32(cin.data(), 2, 32, cw.data(), 3, 3, co_ref.data(), 1, 1, 1, 1, nullptr);
    CHECK(max_abs_diff(co, co_ref) == 0.0f);

    std::vector<float> lx(2 * 8, 0.3f), ly(16), ly_ref(16), lw(8, 1.0f), lb(8, 0.0f);
    b.layernorm(b.ctx, lx.data(), ly.data(), 2, 8, lw.data(), lb.data(), 1e-5f);
    simd::layernorm_f32(lx.data(), ly_ref.data(), 2, 8, lw.data(), lb.data(), 1e-5f);
    CHECK(max_abs_diff(ly, ly_ref) == 0.0f);

    std::vector<float> u(16, -0.5f), uo(16), uo_ref(16);
    b.silu(b.ctx, u.data(), uo.data(), 16);
    simd::silu_f32(u.data(), uo_ref.data(), 16);
    CHECK(max_abs_diff(uo, uo_ref) == 0.0f);
    b.gelu(b.ctx, u.data(), uo.data(), 16);
    simd::gelu_f32(u.data(), uo_ref.data(), 16);
    CHECK(max_abs_diff(uo, uo_ref) == 0.0f);
    b.snake(b.ctx, u.data(), uo.data(), 16, 1.5f);
    simd::snake_f32(u.data(), uo_ref.data(), 16, 1.5f);
    CHECK(max_abs_diff(uo, uo_ref) == 0.0f);

    // Drop-in custom backend override smoke (simulates future SYCL vtable swap).
    tensor_ops::Backend custom = b;
    custom.name = "mock-accelerator";
    custom.silu = [](void*, const float* in, float* out, size_t n) { for (size_t i = 0; i < n; ++i) out[i] = in[i] * 2.0f; };
    custom.silu(custom.ctx, u.data(), uo.data(), 16);
    CHECK(uo[0] == -1.0f);
}

// ---------------------------------------------------------------------------
// weights.hpp synthetic safetensors roundtrip & rejection
// ---------------------------------------------------------------------------

std::string make_synthetic_safetensors(const std::string& path) {
    // Build tensor payloads
    std::vector<float> f32vals(12);
    for (int i = 0; i < 12; ++i) f32vals[i] = -3.5f + 0.75f * i;
    std::vector<float> f16src = {0.0f, 1.0f, -2.5f, 0.33325f, 65504.0f};
    std::vector<uint16_t> f16bits(5);
    simd::f32_to_f16(f16src.data(), f16bits.data(), 5);
    std::vector<uint16_t> bf16bits = {0x3F80, 0xBF80, 0x4040, 0x4000}; // 1.0, -1.0, 3.0, 2.0
    std::vector<int8_t> i8vals = {-128, -1, 0, 127};
    std::vector<uint8_t> u8vals = {0, 128, 255};

    std::vector<uint8_t> data;
    auto append_u8s = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        data.insert(data.end(), b, b + n);
    };
    uint64_t off = 0;
    auto range = [&](size_t bytes) {
        const uint64_t b0 = off;
        off += bytes;
        return std::to_string(b0) + "," + std::to_string(off);
    };
    const std::string o_f32 = range(f32vals.size() * 4);
    append_u8s(f32vals.data(), f32vals.size() * 4);
    const std::string o_f16 = range(f16bits.size() * 2);
    append_u8s(f16bits.data(), f16bits.size() * 2);
    const std::string o_bf16 = range(bf16bits.size() * 2);
    append_u8s(bf16bits.data(), bf16bits.size() * 2);
    const std::string o_i8 = range(i8vals.size());
    append_u8s(i8vals.data(), i8vals.size());
    const std::string o_u8 = range(u8vals.size());
    append_u8s(u8vals.data(), u8vals.size());

    std::string json = "{";
    json += "\"__metadata__\":{\"format\":\"pt\",\"note\":\"synthetic \\\"quote\\\"\"},";
    json += "\"w_f32\":{\"dtype\":\"F32\",\"shape\":[3,4],\"data_offsets\":[" + o_f32 + "]},";
    json += "\"w_f16\":{\"dtype\":\"F16\",\"shape\":[5],\"data_offsets\":[" + o_f16 + "]},";
    json += "\"w_bf16\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[" + o_bf16 + "]},";
    json += "\"w_i8\":{\"dtype\":\"I8\",\"shape\":[4],\"data_offsets\":[" + o_i8 + "]},";
    json += "\"w_u8\":{\"dtype\":\"U8\",\"shape\":[3,1],\"data_offsets\":[" + o_u8 + "]},";
    json += "\"uni_\\u00e9\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off) + "]}";
    json += "}";
    while (json.size() % 8 != 0) json.push_back(' '); // 8-byte aligned header like HF writer

    uint64_t hlen = json.size();
    std::vector<uint8_t> file;
    for (int i = 0; i < 8; ++i) file.push_back(static_cast<uint8_t>((hlen >> (8 * i)) & 0xFF));
    for (char c : json) file.push_back(static_cast<uint8_t>(c));
    file.insert(file.end(), data.begin(), data.end());
    write_u32_le_file(path, file);
    return path;
}

TEST_CASE(weights_safetensors_typed_views_roundtrip) {
    const std::string p = make_synthetic_safetensors(temp_dir() + "/synthetic.safetensors");
    weights::TensorView saved_view;
    {
        weights::SafeTensorsFile st(p);
        CHECK(st.size() == 6);
        CHECK(st.has("w_f32") && st.has("w_f16") && st.has("w_bf16") && st.has("w_i8") && st.has("w_u8"));
        CHECK(st.has("uni_é")); // decoded \u00e9 escape in JSON header
        CHECK(!st.has("__metadata__"));

        auto f32 = st.tensor("w_f32", {3, 4});
        CHECK(f32.dtype() == weights::DType::F32 && f32.numel() == 12 && f32.byte_size() == 48);
        const auto vals = f32.read_f32();
        CHECK_NEAR(vals[0], -3.5f, 1e-6);
        CHECK_NEAR(vals[11], -3.5f + 11 * 0.75, 1e-6);

        auto f16 = st.tensor("w_f16", {5});
        const auto bits = f16.read_f16();
        const auto widened = f16.read_f32();
        CHECK_NEAR(widened[1], 1.0f, 1e-6);
        CHECK_NEAR(widened[2], -2.5f, 1e-6);
        CHECK_NEAR(widened[3], simd::f16_bits_to_f32_scalar(bits[3]), 1e-7);
        CHECK_THROWS(f16.read_i8()); // wrong typed accessor rejected

        auto bf16 = st.tensor("w_bf16", {2, 2});
        CHECK(bf16.read_bf16() == std::vector<uint16_t>({0x3F80, 0xBF80, 0x4040, 0x4000}));
        const auto bf32 = bf16.read_f32();
        CHECK(bf32[0] == 1.0f && bf32[1] == -1.0f && bf32[2] == 3.0f && bf32[3] == 2.0f);

        CHECK(st.tensor("w_i8").read_i8() == std::vector<int8_t>({-128, -1, 0, 127}));
        CHECK(st.tensor("w_u8").read_u8() == std::vector<uint8_t>({0, 128, 255}));
        CHECK(st.tensor("uni_é").numel() == 0);

        CHECK_THROWS(st.tensor("w_f32", {4, 3})); // wrong expected shape
        CHECK_THROWS(st.tensor("missing_tensor"));

        saved_view = st.tensor("w_f32");
    } // st destroyed here — TensorView keeps fd alive via shared_ptr
    CHECK(saved_view.read_f32().size() == 12);
    CHECK_NEAR(saved_view.read_f32()[5], -3.5f + 5 * 0.75, 1e-6);
}

TEST_CASE(weights_shared_file_concurrent_positional_reads) {
    const auto p = make_synthetic_safetensors(temp_dir() + "/mixed shapes \xe9\x9f\xb3.safetensors");
    std::vector<weights::TensorView> views;
    {
        weights::SafeTensorsFile st(p);
        for (const auto* name : {"w_i8", "w_f16", "w_u8", "w_f32"}) views.push_back(st.tensor(name));
    }
    std::vector<std::vector<uint8_t>> expected;
    for (const auto& view : views) expected.push_back(view.read_raw());
    std::vector<std::future<bool>> workers;
    for (size_t i = 0; i < views.size(); ++i) {
        workers.push_back(std::async(std::launch::async, [&, i] {
            for (size_t n = 0; n < 128; ++n) {
                const auto idx = (i + n) % views.size();
                if (views[idx].read_raw() != expected[idx]) return false;
            }
            return true;
        }));
    }
    for (auto& worker : workers) CHECK(worker.get());
}

TEST_CASE(weights_rejects_truncated_and_corrupt_files) {
    const std::string p = make_synthetic_safetensors(temp_dir() + "/synthetic_ok.safetensors");
    const auto full = read_file_bytes(p);
    auto expect_open_throws = [&](const std::vector<uint8_t>& bytes, const std::string& tag) {
        const std::string path = temp_dir() + "/corrupt_" + tag + ".safetensors";
        write_u32_le_file(path, bytes);
        CHECK_THROWS(weights::SafeTensorsFile{path});
    };
    // Truncated last byte of data section
    expect_open_throws(std::vector<uint8_t>(full.begin(), full.end() - 1), "trunc1");
    // Truncated inside header
    expect_open_throws(std::vector<uint8_t>(full.begin(), full.begin() + 100), "trunchdr");
    // Header length bigger than remaining file
    auto badlen = full; badlen[0] = 0xFF; badlen[1] = 0xFF; badlen[2] = 0xFF; badlen[3] = 0x7F;
    expect_open_throws(badlen, "huge_hlen");

    // Offsets out of bounds: rewrite header manually
    auto write_custom_header = [&](const std::string& hdr, size_t data_bytes) {
        const uint64_t hlen = hdr.size();
        std::vector<uint8_t> b;
        for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((hlen >> (8 * i)) & 0xFF));
        for (char c : hdr) b.push_back(static_cast<uint8_t>(c));
        b.resize(b.size() + data_bytes, 0);
        return b;
    };
    expect_open_throws(write_custom_header("{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,12]}}", 8), "oob_end");
    expect_open_throws(write_custom_header("{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}", 8), "size_mismatch");
    expect_open_throws(write_custom_header("{\"x\":{\"dtype\":\"FP8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 8), "bad_dtype");
    expect_open_throws(write_custom_header("{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,0]}}", 8), "neg_span");
    expect_open_throws(write_custom_header("{broken json", 8), "bad_json");
    CHECK_THROWS(weights::SafeTensorsFile{temp_dir() + "/does_not_exist_12345.safetensors"});
}

// ---------------------------------------------------------------------------
// vad_silero tests
// ---------------------------------------------------------------------------

TEST_CASE(vad_silence_burst_silence_full_event_cycle_and_preroll) {
    vad::VadConfig cfg; // 16kHz, 20ms=320 samples, pre_roll=10 (200ms), onset=3, hangover=15
    vad::EnergyVad v(cfg);
    CHECK(v.frame_samples() == 320);
    CHECK(v.pre_roll_samples() == 3200);

    const size_t pre_sil_n = 600 * 16;     // 600 ms silence
    const size_t burst_n = 800 * 16;       // 800 ms harmonic speech-like burst
    const size_t post_sil_n = 800 * 16;    // 800 ms trailing silence
    std::vector<float> stream(pre_sil_n + burst_n + post_sil_n, 0.0f);
    for (size_t i = 0; i < burst_n; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        stream[pre_sil_n + i] = static_cast<float>(
            0.22 * std::sin(2.0 * 3.14159265 * 300.0 * t) +
            0.14 * std::sin(2.0 * 3.14159265 * 600.0 * t + 0.4) +
            0.09 * std::sin(2.0 * 3.14159265 * 900.0 * t + 1.1));
    }

    std::vector<vad::VadEvent> all;
    size_t pos = 0;
    const size_t chunk_sizes[] = {100, 1370, 53, 999, 2048, 7, 641};
    size_t ci = 0;
    while (pos < stream.size()) {
        const size_t n = std::min(chunk_sizes[ci++ % 7], stream.size() - pos);
        auto evs = v.push(stream.data() + pos, n);
        for (auto& e : evs) all.push_back(std::move(e));
        pos += n;
    }
    auto end_evs = v.flush();
    all.insert(all.end(), std::make_move_iterator(end_evs.begin()), std::make_move_iterator(end_evs.end()));

    size_t n_sil = 0, n_start = 0, n_speech = 0, n_end = 0;
    const vad::VadEvent* start_ev = nullptr;
    const vad::VadEvent* end_ev = nullptr;
    size_t start_idx = 0, end_idx = 0;
    std::vector<float> incremental_utterance;
    for (size_t i = 0; i < all.size(); ++i) {
        const auto& e = all[i];
        ++g_checks;
        CHECK(e.audio.size() == (e.end_sample - e.start_sample) || e.type == vad::VadEventType::speech_end);
        if (e.type == vad::VadEventType::silence) ++n_sil;
        else if (e.type == vad::VadEventType::speech_start) {
            ++n_start; start_ev = &e; start_idx = i;
            incremental_utterance = e.audio;
        } else if (e.type == vad::VadEventType::speech) {
            ++n_speech;
            incremental_utterance.insert(incremental_utterance.end(), e.audio.begin(), e.audio.end());
        } else if (e.type == vad::VadEventType::speech_end) {
            ++n_end; end_ev = &e; end_idx = i;
        }
    }
    CHECK(n_sil > 0);
    CHECK(n_start == 1);
    CHECK(n_speech >= 20); // hundreds of frames expected
    CHECK(n_end == 1);
    CHECK(start_idx < end_idx);
    CHECK(start_ev != nullptr && end_ev != nullptr);

    // Pre-roll ring = 10 frames = 200 ms = 3200 samples delivered in speech_start
    CHECK(start_ev->audio.size() == 3200);
    // 7 silent frames precede the 3 onset speech frames inside pre-roll window
    double lead_energy = 0.0;
    for (size_t i = 0; i < 7 * 320; ++i) lead_energy += start_ev->audio[i] * start_ev->audio[i];
    CHECK(lead_energy < 1e-6);
    double onset_energy = 0.0;
    for (size_t i = 7 * 320; i < 10 * 320; ++i) onset_energy += start_ev->audio[i] * start_ev->audio[i];
    CHECK(onset_energy > 10.0);

    // Drained segment matches incremental concatenation exactly and includes pre-roll + burst + hangover
    CHECK(end_ev->segment.size() == incremental_utterance.size());
    CHECK(max_abs_diff(end_ev->segment, incremental_utterance) == 0.0f);
    const size_t min_expected = burst_n - 2 * 320; // onset=3 frames, minus tolerance
    const size_t max_expected = burst_n + 3200 + 15 * 320 + 5 * 320;
    CHECK(end_ev->segment.size() >= min_expected);
    CHECK(end_ev->segment.size() <= max_expected);
}

TEST_CASE(vad_configurable_onset_hangover_and_stationary_noise) {
    vad::VadConfig cfg;
    cfg.onset_frames = 1;
    cfg.hangover_frames = 5;
    cfg.pre_roll_frames = 10;
    vad::EnergyVad v(cfg);

    // 400 ms low-level stationary noise (~-55 dBFS) then 200 ms 440 Hz tone burst then 200 ms noise
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 0.0018f); // RMS ~0.0018 -> -54.9 dBFS
    std::vector<float> noise1(6400), noise2(3200), tone(3200);
    for (auto& x : noise1) x = nd(rng);
    for (auto& x : noise2) x = nd(rng);
    for (size_t i = 0; i < tone.size(); ++i) tone[i] = static_cast<float>(0.2 * std::sin(2.0 * 3.14159265 * 440.0 * i / 16000.0));

    std::vector<vad::VadEvent> evs;
    for (const auto* chunk : {&noise1, &tone, &noise2}) {
        auto e = v.push(*chunk);
        for (auto& x : e) evs.push_back(std::move(x));
    }
    auto fe = v.flush();
    for (auto& x : fe) evs.push_back(std::move(x));

    size_t n_start = 0, n_end = 0;
    const vad::VadEvent* s = nullptr;
    const vad::VadEvent* se = nullptr;
    for (const auto& e : evs) {
        if (e.type == vad::VadEventType::speech_start) { ++n_start; s = &e; }
        if (e.type == vad::VadEventType::speech_end) { ++n_end; se = &e; }
    }
    CHECK(n_start == 1); // stationary noise did NOT trigger false speech
    CHECK(n_end == 1);
    CHECK(s->audio.size() == 3200); // 200 ms pre-roll preserved
    // Segment = pre-roll 3200 (9 noise + 1 tone) + remaining 9 tone frames + 5 hangover noise frames
    CHECK(se->segment.size() == (10 + 9 + 5) * 320);

    // Stage 2 hook sanity
    vad::SileroV5Runner runner;
    CHECK(!runner.ready());
    CHECK(runner.config().lstm_hidden == 128);
    runner.set_weight("conv1.weight", {0.1f, 0.2f, 0.3f}, {1, 1, 3});
    CHECK(runner.has_weights());
    CHECK(!runner.ready()); // Stage-2 graph not implemented yet
    CHECK(runner.weight("conv1.weight") != nullptr && (*runner.weight("conv1.weight"))[2] == 0.3f);
    std::string err;
    const float score = runner.infer_frame(tone.data(), 512, &err);
    CHECK(std::isnan(score) && !err.empty());
}

// ---------------------------------------------------------------------------
// g2p_en tests
// ---------------------------------------------------------------------------

TEST_CASE(g2p_think_and_markdown_stripping) {
    g2p::G2P g;
    const std::string input = "<think>Secret reasoning 998877</think>Hello **world**, read [Kokoro](https://example.com) `code`.";
    const std::string norm = g.normalize_text(input);
    CHECK(norm.find("secret") == std::string::npos);
    CHECK(norm.find("nine") == std::string::npos);
    CHECK(norm.find("998877") == std::string::npos);
    CHECK(norm.find('*') == std::string::npos && norm.find('`') == std::string::npos);
    CHECK(norm.find("https") == std::string::npos);
    CHECK(norm.find("hello") != std::string::npos && norm.find("world") != std::string::npos);
    CHECK(norm.find("kokoro") != std::string::npos);

    // Zero-width-space tag form and unclosed think block
    const std::string zw = "<\xE2\x80\x8Bthink>hidden stuff</\xE2\x80\x8Bthink> Visible";
    CHECK(g.normalize_text(zw) == "visible");
    CHECK(g.normalize_text("Hello <think>unclosed thoughts forever") == "hello");
    const std::string ipa = g.text_to_ipa(input);
    CHECK(!ipa.empty());
}

TEST_CASE(g2p_currency_integer_abbreviation_acronym_normalization) {
    g2p::G2P g;
    CHECK(g.normalize_text("$42") == "forty two dollars");
    CHECK(g.normalize_text("$1") == "one dollar");
    CHECK(g.normalize_text("123") == "one hundred twenty three");
    CHECK(g.normalize_text("0") == "zero");
    CHECK(g.normalize_text("1,234") == "one thousand two hundred thirty four");
    CHECK(g.normalize_text("The CPU and USA") == "the c p u and u s a");
    const std::string ab = g.normalize_text("Dr. Smith paid $5.25, vs $0.05 etc.");
    CHECK(ab.find("doctor smith") != std::string::npos);
    CHECK(ab.find("five dollars and twenty five cents") != std::string::npos);
    CHECK(ab.find("versus") != std::string::npos);
    CHECK(ab.find("etcetera") != std::string::npos);
    CHECK(ab.find("five cents") != std::string::npos);
}

TEST_CASE(g2p_custom_tsv_streamer_override_and_file_loader) {
    const std::string dir = temp_dir();
    const std::string tsv_path = dir + "/streamer_names.tsv";
    {
        std::ofstream f(tsv_path);
        f << "# Streamer username & emote pronunciations (editable TSV)\n"
          << "PogChamp\tP AA1 G CH AE1 M P\n"
          << "@CoolStreamer\tK UW1 L S T R IY1 M ER0\n";
    }
    g2p::G2P g;
    CHECK(g.load_custom_tsv(tsv_path) == 2);
    CHECK(g.custom_size() == 2);

    // CMUdict contains a conflicting pronunciation — custom TSV must override.
    CHECK(g.load_cmudict_text("POGCHAMP  P OW1 G CH AE1 M P\nHELLO  HH AH0 L OW1\n") >= 2);
    const std::string expected = g2p::arpabet_to_ipa("P AA1 G CH AE1 M P");
    CHECK(g.text_to_ipa("PogChamp") == expected);
    CHECK(g.word_to_ipa("pogchamp") == expected);
    CHECK(g.text_to_ipa("coolstreamer") == g2p::arpabet_to_ipa("K UW1 L S T R IY1 M ER0"));
    CHECK(g.word_to_ipa("@coolstreamer") == g.word_to_ipa("coolstreamer")); // '@' optional
    CHECK(g.text_to_ipa("PogChamp hello") == expected + " " + g.word_to_ipa("hello"));

    CHECK_THROWS(g.load_custom_tsv(temp_dir() + "/nonexistent_dict.tsv"));
}

TEST_CASE(g2p_cmudict_arpabet_to_ipa_and_stress) {
    g2p::G2P g;
    const size_t n = g.load_cmudict_text(
        ";;; CMU Pronouncing Dictionary style header comment\n"
        "HELLO  HH AH0 L OW1\n"
        "WORLD  W ER1 L D\n"
        "TEST  T EH1 S T\n"
        "# hash comment line\n"
        "MULTI(1)  M AH1 L T IY0\n");
    CHECK(n == 4);
    CHECK(g.lexicon_word_count() == 4);
    CHECK(g.text_to_ipa("hello") == "həlˈoʊ");
    CHECK(g.text_to_ipa("world") == "wˈɝld");
    CHECK(g.text_to_ipa("test") == "tˈɛst");
    CHECK(g.text_to_ipa("multi") == g2p::arpabet_to_ipa("M AH1 L T IY0"));
    CHECK(g2p::arpabet_phone_to_ipa("AA2") == "ˌɑ");
    CHECK(g2p::arpabet_phone_to_ipa("AH0") == "ə");
    CHECK(g2p::arpabet_phone_to_ipa("AH1") == "ˈʌ");
    CHECK(g2p::arpabet_phone_to_ipa("NG1") == "ŋ");
}

TEST_CASE(g2p_homograph_cues_with_and_without_lexicon) {
    const std::string cmu =
        "READ  R IY1 D\nREAD(1)  R EH1 D\n"
        "LIVE  L AY1 V\nLIVE(1)  L IH1 V\n"
        "BOOK  B UH1 K\n";
    g2p::G2P g_with;
    g_with.load_cmudict_text(cmu);
    g2p::G2P g_lts_only; // no CMUdict loaded -> homograph ARPAbet fallback

    for (const auto* g : {&g_with, &g_lts_only}) {
        const std::string present = g->text_to_ipa("please read the book");
        const std::string past = g->text_to_ipa("i have read the book");
        CHECK(present.find(g2p::arpabet_to_ipa("R IY1 D")) != std::string::npos);
        CHECK(past.find(g2p::arpabet_to_ipa("R EH1 D")) != std::string::npos);
        CHECK(present != past);

        const std::string verb = g->text_to_ipa("i want to live in peace");
        const std::string adj = g->text_to_ipa("this is live music");
        CHECK(verb.find(g2p::arpabet_to_ipa("L IH1 V")) != std::string::npos);
        CHECK(adj.find(g2p::arpabet_to_ipa("L AY1 V")) != std::string::npos);
        CHECK(verb != adj);
    }
}

TEST_CASE(g2p_oov_lts_fallback_never_drops_or_crashes) {
    g2p::G2P g; // empty lexicon -> pure OOV for every word
    const std::vector<std::string> oov = {
        "blorptastic", "zephyrion", "quixolander", "knightbringer", "splendiferousity", "xanther"
    };
    for (const auto& w : oov) {
        const std::string ipa = g.word_to_ipa(w);
        CHECK_MSG(!ipa.empty(), "OOV word produced empty IPA: " << w);
        CHECK_MSG(ipa == g.word_to_ipa(w), "OOV IPA must be deterministic: " << w);
        const std::string sent = g.text_to_ipa("the " + w + " runs.");
        CHECK(!sent.empty() && sent.size() > ipa.size());
    }
    CHECK(g.word_to_ipa("blorp")[0] == 'b'); // initial B
    CHECK(g.word_to_ipa("cat")[0] == 'k');   // c before a -> K
    CHECK(g.word_to_ipa("knightbringer").find("n") != std::string::npos); // kn -> N

    // Letter spelling for acronyms -> non-empty IPA per letter
    const std::string acr = g.text_to_ipa("CPU");
    CHECK(!acr.empty());
}

// ---------------------------------------------------------------------------
// Wave-P2B Carbon Pro blind-spot coverage
// ---------------------------------------------------------------------------

namespace {

// Build a minimal RIFF/WAVE byte buffer from raw chunks: (fourcc, payload).
std::vector<uint8_t> make_wav_from_chunks(const std::vector<std::pair<std::string, std::vector<uint8_t>>>& chunks,
                                          uint32_t riff_size_override = 0) {
    std::vector<uint8_t> body;
    for (const auto& ch : chunks) {
        for (int i = 0; i < 4; ++i) body.push_back(static_cast<uint8_t>(ch.first[i]));
        const uint32_t sz = static_cast<uint32_t>(ch.second.size());
        for (int i = 0; i < 4; ++i) body.push_back(static_cast<uint8_t>((sz >> (8 * i)) & 0xFFu));
        body.insert(body.end(), ch.second.begin(), ch.second.end());
        if (sz & 1u) body.push_back(0);
    }
    std::vector<uint8_t> out = {'R', 'I', 'F', 'F'};
    const uint32_t rsize = riff_size_override ? riff_size_override : (4u + static_cast<uint32_t>(body.size()));
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((rsize >> (8 * i)) & 0xFFu));
    out.push_back('W'); out.push_back('A'); out.push_back('V'); out.push_back('E');
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

std::vector<uint8_t> make_fmt16(uint16_t tag, uint16_t ch, uint32_t sr, uint16_t bits,
                                uint16_t align_override = 0, uint32_t byte_rate_override = 0) {
    std::vector<uint8_t> f;
    auto w16 = [&](uint16_t v) { f.push_back(v & 0xFFu); f.push_back((v >> 8) & 0xFFu); };
    auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) f.push_back((v >> (8 * i)) & 0xFFu); };
    w16(tag); w16(ch); w32(sr);
    w32(byte_rate_override ? byte_rate_override : sr * ch * (bits / 8));
    w16(align_override ? align_override : ch * (bits / 8));
    w16(bits);
    return f;
}

std::vector<uint8_t> make_extensible_fmt(uint16_t sub_data1, uint16_t ch, uint32_t sr, uint16_t bits,
                                         uint16_t cb_size = 22, uint16_t valid_bits = 0xFFFFu,
                                         uint8_t guid_tail_corrupt = 0) {
    std::vector<uint8_t> f = make_fmt16(0xFFFEu, ch, sr, bits);
    // fmt16 already wrote 16 bytes; append cbSize, wValidBitsPerSample, dwChannelMask, SubFormat GUID.
    auto w16 = [&](uint16_t v) { f.push_back(v & 0xFFu); f.push_back((v >> 8) & 0xFFu); };
    auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) f.push_back((v >> (8 * i)) & 0xFFu); };
    w16(cb_size);
    w16(valid_bits == 0xFFFFu ? bits : valid_bits);
    w32(0u); // dwChannelMask
    w32(sub_data1); // SubFormat GUID Data1
    w16(0x0000u); w16(0x0010u);
    const uint8_t rest8[8] = {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71};
    for (int i = 0; i < 8; ++i) {
        uint8_t b = rest8[i];
        if (i == 0) b ^= guid_tail_corrupt;
        f.push_back(b);
    }
    return f;
}

// Write a synthetic safetensors file from a raw JSON header string + data payload.
void write_st_raw(const std::string& path, const std::string& hdr_raw, size_t data_bytes) {
    std::string hdr = hdr_raw;
    while (hdr.size() % 8 != 0) hdr.push_back(' ');
    std::vector<uint8_t> file;
    const uint64_t hlen = hdr.size();
    for (int i = 0; i < 8; ++i) file.push_back(static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu));
    for (char c : hdr) file.push_back(static_cast<uint8_t>(c));
    file.resize(file.size() + data_bytes, 0);
    write_u32_le_file(path, file);
}

#if ARCANE_VOICE_SIMD_X86
ARCANE_VOICE_TARGET_AVX2 void call_exp256_8(const float* in, float* out) {
    _mm256_storeu_ps(out, simd::simd_detail::exp256_ps(_mm256_loadu_ps(in)));
}

ARCANE_VOICE_TARGET_AVX2 void call_sin256_8(const float* in, float* out) {
    _mm256_storeu_ps(out, simd::simd_detail::sin256_ps(_mm256_loadu_ps(in)));
}
#endif

} // namespace

TEST_CASE(vad_preroll_config_and_feature_bounds) {
    vad::VadConfig cfg;
    cfg.pre_roll_frames = 0;
    CHECK_THROWS(vad::EnergyVad(cfg));

    vad::VadConfig cfg2;
    cfg2.pre_roll_frames = 2;
    cfg2.onset_frames = 3;
    CHECK_THROWS(vad::EnergyVad(cfg2));

    vad::VadConfig cfg3;
    cfg3.sample_rate = 950; // < 1000
    CHECK_THROWS(vad::EnergyVad(cfg3));
    cfg3.sample_rate = 384100; // > 384000 (and not multiple of 50)
    CHECK_THROWS(vad::EnergyVad(cfg3));
    cfg3.sample_rate = 400000;
    CHECK_THROWS(vad::EnergyVad(cfg3));
    cfg3.sample_rate = 384050; // > 384000 even though multiple of 50
    CHECK_THROWS(vad::EnergyVad(cfg3));

    vad::EnergyVad v; // default 320 samples/frame
    std::vector<float> buf(v.frame_samples() + 4, 0.0f);
    const auto f1 = v.compute_features(buf.data(), 1);
    CHECK(f1.zcr == 0.0f);
    CHECK(std::isfinite(f1.dbfs));
    const auto f0 = v.compute_features(buf.data(), 0);
    CHECK(f0.zcr == 0.0f);
    CHECK_THROWS(v.compute_features(buf.data(), v.frame_samples() + 1));
    CHECK_THROWS(v.compute_features(nullptr, 10));
}

TEST_CASE(vad_flush_reset_nonfinite_and_back_to_back) {
    vad::VadConfig cfg;
    cfg.pre_roll_frames = 4;
    cfg.onset_frames = 2;
    cfg.hangover_frames = 5;
    vad::EnergyVad v(cfg);
    const size_t fs = v.frame_samples();
    auto tone_frame = [&](size_t frame_idx) {
        std::vector<float> f(fs);
        for (size_t i = 0; i < fs; ++i) {
            const double t = static_cast<double>(frame_idx * fs + i) / 16000.0;
            f[i] = static_cast<float>(0.25 * std::sin(2.0 * 3.14159265 * 350.0 * t));
        }
        return f;
    };
    auto sil_frame = [&]() { return std::vector<float>(fs, 0.0f); };

    // Flush mid-speech
    for (size_t i = 0; i < 6; ++i) v.push_frame(tone_frame(i).data(), fs);
    CHECK(v.in_speech());
    auto f_ev = v.flush();
    CHECK(!v.in_speech());
    CHECK(f_ev.size() == 1);
    CHECK(f_ev[0].type == vad::VadEventType::speech_end);
    CHECK(!f_ev[0].segment.empty());
    CHECK(v.flush().empty()); // second flush idempotent

    // reset() restores clean state
    v.reset();
    CHECK(!v.in_speech());
    CHECK_NEAR(v.noise_floor_dbfs(), cfg.initial_noise_dbfs, 1e-6);
    CHECK(v.pre_roll_samples() == 4 * fs);

    // NaN / +Inf / -Inf frames must not poison noise floor or trigger speech
    const float nf_before = v.noise_floor_dbfs();
    const float specials[3] = {std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity()};
    for (float s : specials) {
        std::vector<float> bad(fs, s);
        auto ff = v.compute_features(bad.data(), fs);
        CHECK(!ff.speech);
        auto evs = v.push_frame(bad.data(), fs);
        CHECK(!v.in_speech());
        CHECK(std::isfinite(v.noise_floor_dbfs()));
        CHECK_NEAR(v.noise_floor_dbfs(), nf_before, 1e-6);
        CHECK(!evs.empty());
    }

    // Back-to-back utterances separated by enough silence to trigger hangover close
    v.reset();
    std::vector<vad::VadEvent> all;
    size_t frame_idx = 0;
    auto feed_frames = [&](size_t count, bool speech) {
        for (size_t k = 0; k < count; ++k) {
            auto fr = speech ? tone_frame(frame_idx) : sil_frame();
            ++frame_idx;
            auto evs = v.push_frame(fr.data(), fs);
            for (auto& e : evs) all.push_back(std::move(e));
        }
    };
    feed_frames(10, true);
    feed_frames(8, false); // > hangover=5 -> closes utterance 1
    feed_frames(10, true); // opens utterance 2
    feed_frames(8, false); // closes utterance 2 via hangover
    auto tail = v.flush();
    for (auto& e : tail) all.push_back(std::move(e));

    size_t starts = 0, ends = 0;
    size_t last_end_sample = 0;
    for (const auto& e : all) {
        if (e.type == vad::VadEventType::speech_start) {
            CHECK(starts == 0 || e.start_sample >= last_end_sample);
            ++starts;
        } else if (e.type == vad::VadEventType::speech_end) {
            last_end_sample = e.end_sample;
            CHECK(!e.segment.empty());
            ++ends;
        }
    }
    CHECK(starts == 2);
    CHECK(ends == 2);
}

TEST_CASE(vad_silero_bind_tensor_ready_honest_and_errors) {
    const std::string path = temp_dir() + "/silero_stub.safetensors";
    write_st_raw(path, "{\"conv1.weight\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,12]}}", 12);
    // Overwrite payload with 1.0, 2.0, 3.0
    {
        std::vector<uint8_t> bytes = read_file_bytes(path);
        const uint64_t hlen = bytes[0] | (uint64_t(bytes[1]) << 8) | (uint64_t(bytes[2]) << 16) |
                              (uint64_t(bytes[3]) << 24);
        const float vals[3] = {1.0f, 2.0f, 3.0f};
        std::memcpy(bytes.data() + 8 + hlen, vals, 12);
        write_u32_le_file(path, bytes);
    }
    weights::SafeTensorsFile st(path);
    vad::SileroV5Runner runner;
    CHECK(!runner.ready());
    CHECK(!runner.has_weights());
    runner.bind_tensor(st, "conv1.weight", {3});
    CHECK(runner.has_weights());
    CHECK(!runner.ready()); // honest readiness even with bound weights
    CHECK(runner.weight("conv1.weight") != nullptr);
    CHECK_NEAR((*runner.weight("conv1.weight"))[2], 3.0f, 1e-6);
    CHECK_THROWS(runner.bind_tensor(st, "conv1.weight", {4}));
    CHECK_THROWS(runner.bind_tensor(st, "missing.weight"));
    std::string err;
    CHECK(std::isnan(runner.infer_frame(nullptr, 0, &err)) && !err.empty());
}

TEST_CASE(weights_zero_element_reads_and_shapes) {
    // All dtypes with zero elements, plus multi-dim [0, 1000] and [2, 0, 5]
    const std::string hdr =
        "{\"uni_\\u00e9\":{\"dtype\":\"F16\",\"shape\":[0],\"data_offsets\":[0,0]},"
        "\"e_f32\":{\"dtype\":\"F32\",\"shape\":[0,1000],\"data_offsets\":[0,0]},"
        "\"e_bf16\":{\"dtype\":\"BF16\",\"shape\":[3,0],\"data_offsets\":[0,0]},"
        "\"e_i8\":{\"dtype\":\"I8\",\"shape\":[2,0,5],\"data_offsets\":[0,0]},"
        "\"e_u8\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]}}";
    const std::string path = temp_dir() + "/zero_elem.safetensors";
    write_st_raw(path, hdr, 0);
    weights::SafeTensorsFile st(path);
    CHECK(st.tensor("uni_é").read_f16().empty());
    CHECK(st.tensor("uni_é").read_f32().empty());
    CHECK(st.tensor("uni_é").read_raw().empty());
    CHECK(st.tensor("e_f32").shape() == std::vector<int64_t>({0, 1000}));
    CHECK(st.tensor("e_f32").read_f32().empty());
    CHECK(st.tensor("e_bf16").read_bf16().empty());
    CHECK(st.tensor("e_bf16").read_f32().empty());
    CHECK(st.tensor("e_i8").read_i8().empty());
    CHECK(st.tensor("e_i8").read_f32().empty());
    CHECK(st.tensor("e_u8").read_u8().empty());

    // Also check read_f32 / typed reads on empty view of matching dtype only
    CHECK_THROWS(st.tensor("e_bf16").read_f16()); // dtype mismatch still enforced
    const std::string p2 = make_synthetic_safetensors(temp_dir() + "/synth_zero.safetensors");
    weights::SafeTensorsFile st2(p2);
    CHECK(st2.tensor("uni_é").read_u8().empty());
    CHECK(st2.tensor("uni_é").read_f32().empty());
}

TEST_CASE(weights_rejects_overlaps_surrogates_dupkeys_numbers) {
    auto rejects_hdr = [&](const std::string& hdr, size_t data_bytes, const std::string& tag) {
        const std::string path = temp_dir() + "/bad_st_" + tag + ".safetensors";
        write_st_raw(path, hdr, data_bytes);
        CHECK_THROWS(weights::SafeTensorsFile(path));
    };

    // Overlapping / aliased non-empty byte ranges rejected; adjacent & touching-empty accepted.
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
                "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}", 16, "overlap");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
                "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", 8, "alias");
    {
        const std::string ok_path = temp_dir() + "/adjacent_st.safetensors";
        write_st_raw(ok_path,
                     "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},"
                     "\"z\":{\"dtype\":\"F16\",\"shape\":[0],\"data_offsets\":[4,4]},"
                     "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,16]}}", 16);
        weights::SafeTensorsFile ok(ok_path);
        CHECK(ok.size() == 3);
    }

    // JSON nesting depth > 64 rejected
    {
        std::string deep = "{\"__metadata__\":";
        for (int i = 0; i < 70; ++i) deep += '[';
        for (int i = 0; i < 70; ++i) deep += ']';
        deep += "}";
        rejects_hdr(deep, 0, "deep_json");
    }

    // Valid surrogate pair accepted; lone high/low rejected
    {
        const std::string ok_path = temp_dir() + "/emoji_key.safetensors";
        write_st_raw(ok_path, "{\"\\uD83D\\uDE00\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1);
        weights::SafeTensorsFile ok(ok_path);
        CHECK(ok.has("\xF0\x9F\x98\x80")); // U+1F600 UTF-8
    }
    rejects_hdr("{\"\\uD83D\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1, "lone_hi");
    rejects_hdr("{\"\\uDE00\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1, "lone_lo");
    rejects_hdr("{\"\\uD83D\\u0041\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1, "bad_pair");

    // Duplicate keys (top-level and inner object) rejected
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},"
                "\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}", 8, "dup_top");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,4]}}", 4, "dup_inner");

    // Trailing garbage inside header length rejected
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}XYZ", 4, "trailing");

    // Leading zeros, plus signs, negative shape, fractional offsets rejected
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[01],\"data_offsets\":[0,4]}}", 4, "leadzero");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[00,4]}}", 4, "leadzero2");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[+0,4]}}", 4, "plussign");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}", 4, "negshape");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[1.5],\"data_offsets\":[0,4]}}", 4, "floatshape");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0.,4]}}", 4, "badfrac");

    // Shape element-count overflow rejected
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[4611686018427387904,4],\"data_offsets\":[0,4]}}", 4, "sh_overflow");
    rejects_hdr("{\"a\":{\"dtype\":\"F32\",\"shape\":[18446744073709551615,2],\"data_offsets\":[0,4]}}", 4, "sh_max64");

    // Non-regular file (directory) rejected cleanly
    CHECK_THROWS(weights::SafeTensorsFile(temp_dir()));
}

TEST_CASE(simd_stft_istft_short_window_zero_shift_both_modes) {
    const size_t n_fft = 512, hop = 128, win_length = n_fft / 2;
    std::vector<float> sig(4096);
    for (size_t i = 0; i < sig.size(); ++i) {
        sig[i] = 0.6f * std::sin(2.0f * 3.14159265f * 300.0f * static_cast<float>(i) / 16000.0f) +
                 0.3f * std::sin(2.0f * 3.14159265f * 1900.0f * static_cast<float>(i) / 16000.0f);
    }
    // Add a sharp impulse for unambiguous peak-location alignment check.
    sig[2000] += 1.5f;

    for (bool center : {true, false}) {
        const auto spec = simd::stft(sig, n_fft, hop, win_length, center);
        CHECK(!spec.empty());
        const auto rec = simd::istft(spec, n_fft, hop, win_length, sig.size(), center);
        CHECK(rec.size() == sig.size());
        const float err = max_abs_diff(rec, sig);
        CHECK_MSG(err < 1e-4f, "win_length < n_fft reconstruction error " << err << " center=" << center);

        // Cross-correlation lag scan: best lag must be 0 (zero sample shift).
        int best_lag = 999, second_best = -1;
        double best_err = 1e30, second_err = 1e30;
        for (int lag = -32; lag <= 32; ++lag) {
            double e = 0.0;
            for (size_t i = 300; i < sig.size() - 300; ++i) {
                const long j = static_cast<long>(i) + lag;
                const double r = (j >= 0 && j < static_cast<long>(rec.size())) ? rec[static_cast<size_t>(j)] : 0.0;
                const double d = r - static_cast<double>(sig[i]);
                e += d * d;
            }
            if (e < best_err) { second_best = best_lag; second_err = best_err; best_err = e; best_lag = lag; }
            else if (second_best == -1 || e < second_err) { second_best = lag; second_err = e; }
        }
        (void)second_best; (void)second_err;
        CHECK_MSG(best_lag == 0, "lag mismatch lag=" << best_lag << " center=" << center);

        // Pure impulse peak position also unchanged
        std::vector<float> imp(2048, 0.0f);
        imp[1000] = 1.0f;
        const auto ispec = simd::stft(imp, n_fft, hop, win_length, center);
        const auto irec = simd::istft(ispec, n_fft, hop, win_length, imp.size(), center);
        size_t peak_idx = 0;
        for (size_t i = 1; i < irec.size(); ++i) if (std::abs(irec[i]) > std::abs(irec[peak_idx])) peak_idx = i;
        CHECK(peak_idx == 1000);
        CHECK(max_abs_diff(irec, imp) < 1e-4f);
    }
}

TEST_CASE(simd_zero_size_special_values_and_numeric_guards) {
    // Zero-size entry points must be safe no-ops / clean results
    simd::f32_to_f16(nullptr, nullptr, 0);
    simd::f16_to_f32(nullptr, nullptr, 0);
    CHECK(simd::dot_f32(nullptr, nullptr, 0) == 0.0f);
    CHECK(simd::dot_f32_f16(nullptr, nullptr, 0) == 0.0f);
    simd::gemv_f32(nullptr, nullptr, nullptr, 0, 0);
    simd::gelu_f32(nullptr, nullptr, 0);
    simd::silu_f32(nullptr, nullptr, 0);
    simd::snake_f32(nullptr, nullptr, 0);
    CHECK(simd::stft({}, 512, 128).empty());
    CHECK(simd::istft({}, 512, 128).empty());

    std::vector<float> x(16, 1.0f), y(16, 0.0f);
    CHECK_THROWS(simd::layernorm_f32(x.data(), y.data(), 2, 0, nullptr, nullptr, 1e-5f));
    CHECK_THROWS(simd::layernorm_f32(x.data(), y.data(), 2, 8, nullptr, nullptr, 0.0f));
    CHECK_THROWS(simd::layernorm_f32(x.data(), y.data(), 2, 8, nullptr, nullptr, -1e-5f));
    CHECK_THROWS(simd::groupnorm_f32(x.data(), y.data(), 1, 8, 0, 2, nullptr, nullptr, 1e-5f)); // group_elems == 0
    CHECK_THROWS(simd::groupnorm_f32(x.data(), y.data(), 1, 8, 2, 2, nullptr, nullptr, 0.0f));  // eps <= 0
    CHECK_THROWS(simd::conv1d_out_len(std::numeric_limits<size_t>::max(), 4, 1, 1, 1));
    CHECK_THROWS(simd::conv1d_out_len(16, std::numeric_limits<size_t>::max() / 2, 1, 4, 0));
    CHECK_THROWS(simd::conv1d_out_len(16, 4, 1, 1, std::numeric_limits<size_t>::max()));
    CHECK_THROWS(simd::mel_filterbank(8, 512, 16000, -10.0f, 8000.0f));
    CHECK_THROWS(simd::mel_filterbank(8, 512, 16000, std::numeric_limits<float>::quiet_NaN(), 8000.0f));
    CHECK_THROWS(simd::mel_filterbank(8, 512, 16000, 0.0f, std::numeric_limits<float>::infinity()));
    CHECK_THROWS(simd::mel_filterbank(8, 512, 16000, 5000.0f, 4000.0f));
    CHECK_THROWS(simd::mel_filterbank(8, 512, 16000, 1000.0f, 1000.0f));

    // f32_to_f16 special values & halfway subnormal ties (16 elements -> AVX2 vector path)
    const uint32_t nan_bits = 0x7FC12345u;
    float payload_nan;
    std::memcpy(&payload_nan, &nan_bits, 4);
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> specials = {
        inf, -inf, 70000.0f, -70000.0f, payload_nan, -payload_nan,
        2.98023223876953125e-8f,        // 0.5 * min subnormal (2^-25) -> tie to even 0
        8.94069671630859375e-8f,        // 1.5 * min subnormal (3*2^-25) -> tie to even 2*2^-24
        5.9604644775390625e-8f,         // min subnormal -> 1
        -2.98023223876953125e-8f,       // negative tie to zero
        65504.0f, -65504.0f, 0.0f, -0.0f, 1.0f, 2.0f
    };
    std::vector<uint16_t> h(16), href(16);
    simd::f32_to_f16(specials.data(), h.data(), 16);
    simd::scalar_ref::f32_to_f16(specials.data(), href.data(), 16);
    for (size_t i = 0; i < 16; ++i) {
        if (std::isnan(specials[i])) {
            CHECK(std::isnan(simd::f16_bits_to_f32_scalar(h[i])));
        } else {
            CHECK(h[i] == href[i]);
        }
    }
    CHECK(h[0] == 0x7C00u && h[1] == 0xFC00u && h[2] == 0x7C00u && h[3] == 0xFC00u);
    CHECK(h[6] == 0x0000u && h[7] == 0x0002u && h[8] == 0x0001u);

    // exp256_ps NaN / +Inf / -Inf / |x| > 88.4 parity (direct intrinsic check on AVX2 x86)
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) {
        float in[8] = {std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity(),
                       100.0f, -200.0f, 88.0f, -88.0f, 0.0f};
        float out[8];
        call_exp256_8(in, out);
        CHECK(std::isnan(out[0]));
        CHECK(std::isinf(out[1]) && out[1] > 0.0f);
        CHECK(out[2] == 0.0f); // exp(-Inf) == 0
        CHECK(std::isinf(out[3]) && out[3] > 0.0f); // x > 88.376 -> +Inf
        CHECK_NEAR(out[4], std::exp(-200.0f), 1e-30); // underflows cleanly to 0
        CHECK(std::abs(out[5] - std::exp(88.0f)) <= std::exp(88.0f) * 1e-5f);
        CHECK_NEAR(out[6], std::exp(-88.0f), 1e-37);
        CHECK_NEAR(out[7], 1.0f, 1e-6);
        float over_in[8] = {88.4f, 88.5f, 90.0f, -88.4f, -88.5f, -90.0f, -120.0f, -1e30f};
        float over_out[8];
        call_exp256_8(over_in, over_out);
        CHECK(std::isinf(over_out[0]) && over_out[0] > 0.0f);
        CHECK(std::isinf(over_out[2]) && over_out[2] > 0.0f);
        CHECK(over_out[3] < 1e-37f && over_out[5] < 1e-37f && over_out[7] == 0.0f);
    }
#endif

    // gelu / silu for |x| > 88.4 and NaN / Inf (16 lanes to exercise vector loop + tail)
    std::vector<float> gx = {90.0f, -90.0f, 100.0f, -100.0f, 500.0f, -500.0f, 1e4f, -1e4f,
                             std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(),
                             88.5f, -88.5f, 0.0f, 1.0f, -1.0f};
    std::vector<float> gy(16), gref(16), sy(16), sref(16);
    simd::gelu_f32(gx.data(), gy.data(), 16);
    simd::scalar_ref::gelu_f32(gx.data(), gref.data(), 16);
    simd::silu_f32(gx.data(), sy.data(), 16);
    simd::scalar_ref::silu_f32(gx.data(), sref.data(), 16);
    for (size_t i = 0; i < 16; ++i) {
        if (std::isnan(gref[i])) CHECK(std::isnan(gy[i]));
        else if (std::isinf(gref[i])) CHECK(gy[i] == gref[i]);
        else CHECK_NEAR(gy[i], gref[i], 1e-5);
        if (std::isnan(sref[i])) CHECK(std::isnan(sy[i]));
        else if (std::isinf(sref[i])) CHECK(sy[i] == sref[i]);
        else CHECK_NEAR(sy[i], sref[i], 1e-4);
    }
    CHECK(std::isnan(sy[8]) && std::isnan(gy[8]));
    CHECK(sy[9] > 1e30f && gy[9] > 1e30f);

    // snake_f32 alpha == 0 stays finite and close to identity
    std::vector<float> sx(16), sn1(16), sn2(16);
    for (size_t i = 0; i < 16; ++i) sx[i] = -2.0f + 0.25f * static_cast<float>(i);
    simd::snake_f32(sx.data(), sn1.data(), 16, 0.0f);
    simd::scalar_ref::snake_f32(sx.data(), sn2.data(), 16, 0.0f);
    CHECK(max_abs_diff(sn1, sn2) <= 1e-5f);
    for (size_t i = 0; i < 16; ++i) {
        CHECK(std::isfinite(sn1[i]));
        CHECK(std::abs(sn1[i] - sx[i]) < 1e-3f);
    }

    // layernorm / groupnorm constant rows & large-DC-offset AVX2 vs scalar parity
    std::vector<float> cx(64, 3.5f), cy(64, -1.0f), cyref(64, -2.0f);
    simd::layernorm_f32(cx.data(), cy.data(), 2, 32, nullptr, nullptr, 1e-5f);
    simd::scalar_ref::layernorm_f32(cx.data(), cyref.data(), 2, 32, nullptr, nullptr, 1e-5f);
    CHECK(max_abs_diff(cy, cyref) <= 1e-6f);
    CHECK(max_abs_diff(cy, std::vector<float>(64, 0.0f)) < 1e-4f);

    std::vector<float> dcx(64), dcy(64), dcref(64);
    for (size_t i = 0; i < 64; ++i) dcx[i] = 1e8f + static_cast<float>((static_cast<int>(i % 7) - 3) * 8);
    simd::layernorm_f32(dcx.data(), dcy.data(), 2, 32, nullptr, nullptr, 1e-5f);
    simd::scalar_ref::layernorm_f32(dcx.data(), dcref.data(), 2, 32, nullptr, nullptr, 1e-5f);
    CHECK(max_abs_diff(dcy, dcref) < 1e-4f);
    simd::groupnorm_f32(dcx.data(), dcy.data(), 1, 8, 8, 4, nullptr, nullptr, 1e-5f);
    simd::scalar_ref::groupnorm_f32(dcx.data(), dcref.data(), 1, 8, 8, 4, nullptr, nullptr, 1e-5f);
    CHECK(max_abs_diff(dcy, dcref) < 1e-4f);

#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) {
        float sin_in[8] = {1e7f, -1e7f, 1e8f, -1e8f, 3.14e12f, -2.7e15f,
                           std::numeric_limits<float>::infinity(),
                           -std::numeric_limits<float>::infinity()};
        float sin_out[8];
        call_sin256_8(sin_in, sin_out);
        for (int i = 0; i < 6; ++i) CHECK_NEAR(sin_out[i], std::sin(sin_in[i]), 1e-6);
        CHECK(std::isnan(sin_out[6]) && std::isnan(sin_out[7]));
    }
#endif
}

TEST_CASE(tensor_ops_abi_hooks_and_null_checks) {
    const auto& b = tensor_ops::cpu_backend();
    CHECK(b.valid());
    CHECK(b.abi_version == tensor_ops::kBackendAbiVersion);
    CHECK(b.struct_size == sizeof(tensor_ops::Backend));
    CHECK(b.groupnorm != nullptr);

    std::vector<float> x(16, 0.25f), y(16, 0.0f), yref(16, 0.0f);
    b.groupnorm(b.ctx, x.data(), y.data(), 1, 4, 4, 2, nullptr, nullptr, 1e-5f);
    simd::groupnorm_f32(x.data(), yref.data(), 1, 4, 4, 2, nullptr, nullptr, 1e-5f);
    CHECK(max_abs_diff(y, yref) == 0.0f);

    CHECK_THROWS(b.silu(b.ctx, nullptr, y.data(), 4));
    CHECK_THROWS(b.gelu(b.ctx, x.data(), nullptr, 4));
    CHECK_THROWS(b.snake(b.ctx, nullptr, nullptr, 4, 1.0f));
    CHECK_THROWS(b.gemv_f32(b.ctx, nullptr, x.data(), y.data(), 2, 4, false));
    CHECK_THROWS(b.layernorm(b.ctx, nullptr, y.data(), 1, 4, nullptr, nullptr, 1e-5f));
    CHECK_THROWS(b.groupnorm(b.ctx, x.data(), nullptr, 1, 4, 4, 2, nullptr, nullptr, 1e-5f));
    // Zero-count calls with null pointers are clean no-ops.
    b.silu(b.ctx, nullptr, nullptr, 0);
    b.gelu(b.ctx, nullptr, nullptr, 0);
    b.gemv_f32(b.ctx, nullptr, nullptr, nullptr, 0, 4, false);
    b.layernorm(b.ctx, nullptr, nullptr, 0, 4, nullptr, nullptr, 1e-5f);
}

TEST_CASE(wav_extensible_pcm_float_and_guid_validation) {
    auto write_and_read = [&](const std::vector<uint8_t>& bytes, WavData& out) -> bool {
        const std::string p = temp_dir() + "/ext_test.wav";
        write_u32_le_file(p, bytes);
        return try_read_wav(p, out);
    };

    // 1. Valid WAVE_FORMAT_EXTENSIBLE PCM16
    {
        auto fmt = make_extensible_fmt(1, 1, 16000, 16);
        std::vector<uint8_t> data;
        for (int16_t v : {int16_t(1000), int16_t(-1000), int16_t(32767)}) {
            data.push_back(v & 0xFFu); data.push_back((v >> 8) & 0xFFu);
        }
        const auto bytes = make_wav_from_chunks({{"fmt ", fmt}, {"data", data}});
        WavData out;
        CHECK(write_and_read(bytes, out));
        CHECK(out.sample_rate == 16000 && out.samples.size() == 3);
        CHECK_NEAR(out.samples[1], -1000.0 / 32768.0, 1e-7);
    }
    // 2. Valid WAVE_FORMAT_EXTENSIBLE IEEE F32 + valid reduced valid_bits
    {
        auto fmt = make_extensible_fmt(3, 1, 24000, 32, 22, 32);
        std::vector<uint8_t> data(8);
        const float vals[2] = {0.25f, -0.5f};
        std::memcpy(data.data(), vals, 8);
        const auto bytes = make_wav_from_chunks({{"fmt ", fmt}, {"data", data}});
        WavData out;
        CHECK(write_and_read(bytes, out));
        CHECK(max_abs_diff(out.samples, std::vector<float>({0.25f, -0.5f})) == 0.0f);
    }
    // 3. PCM16 with wValidBitsPerSample=12 (< container 16) accepted; 0 or >16 rejected
    {
        auto fmt_ok = make_extensible_fmt(1, 1, 16000, 16, 22, 12);
        std::vector<uint8_t> data = {0, 0, 1, 0};
        WavData out;
        CHECK(write_and_read(make_wav_from_chunks({{"fmt ", fmt_ok}, {"data", data}}), out));
    }

    WavData out;
    std::string path;
    auto expect_reject = [&](const std::vector<uint8_t>& b) {
        path = temp_dir() + "/ext_reject.wav";
        write_u32_le_file(path, b);
        CHECK(!try_read_wav(path, out));
    };
    const std::vector<uint8_t> d16 = {0, 0, 1, 0};
    expect_reject(make_wav_from_chunks({{"fmt ", make_extensible_fmt(1, 1, 16000, 16, 22, 0)}, {"data", d16}}));
    expect_reject(make_wav_from_chunks({{"fmt ", make_extensible_fmt(1, 1, 16000, 16, 22, 24)}, {"data", d16}}));
    // Bogus SubFormat GUID tail and bogus Data1
    expect_reject(make_wav_from_chunks({{"fmt ", make_extensible_fmt(1, 1, 16000, 16, 22, 16, 0x40)}, {"data", d16}}));
    expect_reject(make_wav_from_chunks({{"fmt ", make_extensible_fmt(2, 1, 16000, 16)}, {"data", d16}}));
    expect_reject(make_wav_from_chunks({{"fmt ", make_extensible_fmt(0xFFFFu, 1, 16000, 16)}, {"data", d16}}));
    // cbSize < 22 rejected
    expect_reject(make_wav_from_chunks({{"fmt ", make_extensible_fmt(1, 1, 16000, 16, 21)}, {"data", d16}}));
    // fmt chunk size < 40 for 0xFFFE rejected
    {
        auto fmt40 = make_extensible_fmt(1, 1, 16000, 16);
        std::vector<uint8_t> fmt36(fmt40.begin(), fmt40.begin() + 36);
        expect_reject(make_wav_from_chunks({{"fmt ", fmt36}, {"data", d16}}));
    }
}

TEST_CASE(wav_nonfinite_writes_and_chunk_header_validation) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> in = {nan, inf, -inf, 2.0f, -2.0f, 0.0f};
    const std::string p16 = temp_dir() + "/nonfinite16.wav";
    const std::string p24 = temp_dir() + "/nonfinite24.wav";
    write_wav_pcm16(p16, in, 16000);
    write_wav_pcm24(p24, in, 16000);
    const auto r16 = read_wav(p16).samples;
    const auto r24 = read_wav(p24).samples;
    CHECK(r16.size() == in.size() && r24.size() == in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        CHECK(std::isfinite(r16[i]) && std::isfinite(r24[i]));
    }
    CHECK_NEAR(r16[0], 0.0f, 1e-3f);
    CHECK(r16[1] > 0.99f && r16[2] < -0.99f);
    CHECK(r24[1] > 0.99f && r24[2] < -0.99f);
    CHECK_NEAR(r24[0], 0.0f, 1e-5f);

    // Invalid write args
    CHECK_THROWS(write_wav_pcm16(p16, {0.1f}, 0));
    CHECK_THROWS(write_wav_pcm16(p16, {0.1f}, 768001));
    CHECK_THROWS(write_wav_pcm24(p24, {0.1f}, 4000000000u));
    CHECK_THROWS(write_wav_f32(p24, {0.1f}, 384001 * 10)); // 3,840,010 > 768000
    CHECK_THROWS(write_wav_pcm16(p16, {0.1f, 0.2f}, 16000, 0));
    CHECK_THROWS(write_wav_pcm16(p16, {0.1f}, 16000, 65));
    CHECK_THROWS(write_wav_pcm16(p16, {0.1f, 0.2f, 0.3f}, 16000, 2)); // not divisible by channels

    // Duplicate fmt / data, byte_rate == 0, bad block_align, RIFF-limit bounds
    const auto fmt_ok = make_fmt16(1, 1, 16000, 16);
    const std::vector<uint8_t> dpcm = {1, 0, 2, 0};
    WavData out;
    auto expect_wav_reject = [&](const std::vector<uint8_t>& b) {
        const std::string p = temp_dir() + "/bad_chunk.wav";
        write_u32_le_file(p, b);
        CHECK(!try_read_wav(p, out));
    };
    expect_wav_reject(make_wav_from_chunks({{"fmt ", fmt_ok}, {"fmt ", fmt_ok}, {"data", dpcm}}));
    expect_wav_reject(make_wav_from_chunks({{"fmt ", fmt_ok}, {"data", dpcm}, {"data", dpcm}}));
    expect_wav_reject(make_wav_from_chunks({{"data", dpcm}, {"fmt ", fmt_ok}, {"data", dpcm}}));

    auto fmt_zero_br = fmt_ok;
    fmt_zero_br[8] = fmt_zero_br[9] = fmt_zero_br[10] = fmt_zero_br[11] = 0;
    expect_wav_reject(make_wav_from_chunks({{"fmt ", fmt_zero_br}, {"data", dpcm}}));
    expect_wav_reject(make_wav_from_chunks({{"fmt ", make_fmt16(1, 1, 16000, 16, 4)}, {"data", dpcm}}));

    // Chunk payload exceeds RIFF size limit (limit < file_size due to trailing non-RIFF bytes)
    {
        auto b = make_wav_from_chunks({{"fmt ", fmt_ok}, {"data", dpcm}});
        // Append trailing garbage outside RIFF and shrink riff_size so data chunk exceeds limit.
        b.push_back(0xAA); b.push_back(0xBB);
        const uint32_t small_riff = 4 + 8 + 16; // ends right after fmt chunk
        b[4] = small_riff & 0xFFu; b[5] = (small_riff >> 8) & 0xFFu; b[6] = 0; b[7] = 0;
        expect_wav_reject(b);
    }
}

TEST_CASE(kaiser_resampler_param_and_lifecycle_validation) {
    CHECK_THROWS(KaiserResampler(0, 16000));
    CHECK_THROWS(KaiserResampler(16000, 0));
    CHECK_THROWS(KaiserResampler(16000, 8000, 32, -0.1));
    CHECK_THROWS(KaiserResampler(16000, 8000, 32, std::numeric_limits<double>::quiet_NaN()));
    CHECK_THROWS(KaiserResampler(16000, 8000, 32, std::numeric_limits<double>::infinity()));
    CHECK_THROWS(KaiserResampler(16000, 8000, 32, 50.1));
    KaiserResampler ok_beta0(16000, 8000, 8, 0.0);
    KaiserResampler ok_beta50(16000, 8000, 8, 50.0);

    CHECK_THROWS(KaiserResampler(16000, 8000, 32, 8.6, 0.0));
    CHECK_THROWS(KaiserResampler(16000, 8000, 32, 8.6, -0.5));
    CHECK_THROWS(KaiserResampler(16000, 8000, 32, 8.6, 1.01));
    CHECK_THROWS(KaiserResampler(16000, 8000, 32, 8.6, std::numeric_limits<double>::quiet_NaN()));
    KaiserResampler ok_c1(16000, 8000, 8, 8.6, 1.0);

    CHECK_THROWS(KaiserResampler(16000, 8000, 0, 8.6));
    CHECK_THROWS(KaiserResampler(16000, 8000, 4097, 8.6));
    KaiserResampler ok_rmax(16000, 8000, 4096, 8.6);

    KaiserResampler rs(16000, 8000, 8, 8.6);
    CHECK_THROWS(rs.push(nullptr, 1)); // throws std::invalid_argument (subclass of std::exception)
    auto zero_push = rs.push(nullptr, 0);
    CHECK(zero_push.empty());

    const auto in = make_sine(400.0, 16000, 0.1, 0.5);
    auto p1 = rs.push(in.data(), in.size());
    auto fl = rs.flush();
    CHECK(p1.size() + fl.size() == static_cast<size_t>(std::llround(in.size() * 8000.0 / 16000.0)));
    CHECK_THROWS(rs.push(in.data(), in.size())); // push after flush throws
    CHECK_THROWS(rs.push(in));                    // vector overload also throws
    rs.reset();
    auto after_reset = rs.push(in.data(), in.size());
    CHECK(!after_reset.empty());

    // Rate validation happens even for empty batch input
    CHECK_THROWS(resample_kaiser({}, 0, 16000));
    CHECK_THROWS(resample_kaiser({}, 16000, 0));
    CHECK(resample_kaiser({}, 16000, 16000).empty());
}

TEST_CASE(g2p_think_nesting_orphans_and_zero_width_chars) {
    g2p::G2P g;
    CHECK(g.normalize_text("<think>outer secret <think>inner secret</think> still secret</think>Hello world") == "hello world");
    CHECK(g.normalize_text("<THINK>alpha <ThInK>beta</tHiNk> gamma</THINK> Visible tail") == "visible tail");
    CHECK(g.normalize_text("Visible <THINK>unclosed forever") == "visible");
    CHECK(g.normalize_text("<think>only hidden") == "");
    CHECK(g.normalize_text("before </think> after") == "before after");
    CHECK(g.normalize_text("<think>one</think> middle <think>two</think> end") == "middle end");

    // Zero-width chars inside tags and words
    const std::string zw_tag = "<\xE2\x80\x8Cthink>hidden</\xE2\x80\x8Dthink>Shown";
    CHECK(g.normalize_text(zw_tag) == "shown");
    const std::string zw_word = "hel\xC2\xADlo \xE2\x81\xA0world";
    CHECK(g.normalize_text(zw_word) == "hello world");
}

TEST_CASE(g2p_currency_negatives_big_ints_and_commas) {
    g2p::G2P g;
    CHECK(g.normalize_text("$0") == "zero dollars");
    CHECK(g.normalize_text("$0.00") == "zero dollars");
    CHECK(g.normalize_text("$1") == "one dollar");
    CHECK(g.normalize_text("$0.01") == "one cent");
    CHECK(g.normalize_text("$42.5") == "forty two dollars and fifty cents");
    CHECK(g.normalize_text("$42.500") == "forty two dollars and fifty cents");
    CHECK(g.normalize_text("$42.0050") == "forty two point zero zero five dollars");
    CHECK(g.normalize_text("-42") == "negative forty two");
    CHECK(g.normalize_text("-$5") == "negative five dollars");
    CHECK(g.normalize_text("$-5") == "negative five dollars");
    CHECK(g.normalize_text("-3.14") == "negative three point one four");

    // Large integers >= 10^15 (quadrillion/quintillion scales)
    CHECK(g.normalize_text("1000000000000000") == "one quadrillion");
    const std::string quint = g.normalize_text("1000000000000000000");
    CHECK(quint == "one quintillion");
    const std::string u64max = g.normalize_text("18446744073709551615");
    CHECK(u64max.find("quintillion") != std::string::npos);

    // Integers > UINT64_MAX must NOT throw and fall back to reading digits
    const std::string over = g.normalize_text("18446744073709551616");
    CHECK(over == "one eight four four six seven four four zero seven three seven zero nine five five one six one six");
    const std::string cur_over = g.normalize_text("$100000000000000000000");
    CHECK(!cur_over.empty());
    CHECK(cur_over.find("dollars") != std::string::npos);

    // Malformed currency comma $1,2 must NOT become twelve dollars
    const std::string bad_comma = g.normalize_text("$1,2");
    CHECK(bad_comma.find("twelve") == std::string::npos);
    CHECK(bad_comma.find("one dollar") != std::string::npos);
}

TEST_CASE(g2p_cmudict_bad_phones_lts_cv_tsv_overrides) {
    g2p::G2P g;
    const size_t loaded = g.load_cmudict_text(
        "GOOD  G UH1 D\n"
        "BADENTRY  B AE1 D ZZZ\n"
        "ALSOBAD  F OO1 QQQ1\n");
    CHECK(loaded == 1);
    CHECK(g.lexicon_word_count() == 1);
    // Malformed entries must fall back to pure LTS rather than partial CMUdict IPA.
    g2p::G2P empty_g;
    CHECK(g.word_to_ipa("badentry") == empty_g.word_to_ipa("badentry"));
    CHECK(g.word_to_ipa("alsobad") == empty_g.word_to_ipa("alsobad"));

    // 2-letter CV words keep their final vowel in LTS
    for (const std::string w : {"me", "be", "he", "we"}) {
        const auto ph = g2p::G2P::lts_arpabet(w);
        CHECK(ph.size() >= 2);
        bool has_vowel = false;
        for (const auto& t : ph) {
            std::string b = t;
            if (!b.empty() && b.back() >= '0' && b.back() <= '9') b.pop_back();
            if (g2p::detail::is_vowel_base(b)) has_vowel = true;
        }
        CHECK_MSG(has_vowel, "no vowel left for " << w);
    }

    // TSV inline '#' comment, basic escapes and case-insensitive lookup after normalization
    g2p::G2P t;
    CHECK(t.load_custom_tsv_text("# header comment\n"
                                 "MyStreamer\tM AY1 S T R IY1 M ER0 # inline comment\n"
                                 "@PogCustom\tP OW1 G K AH1 S T AH0 M\n") == 2);
    const std::string expected_m = g2p::arpabet_to_ipa("M AY1 S T R IY1 M ER0");
    CHECK(t.word_to_ipa("mystreamer") == expected_m);
    CHECK(t.word_to_ipa("MYSTREAMER") == expected_m);
    CHECK(t.word_to_ipa("@POGCUSTOM") == g2p::arpabet_to_ipa("P OW1 G K AH1 S T AH0 M"));
    CHECK(t.word_to_ipa("MyStreamer") == expected_m);
    // Inline comment tokens must not leak into literal IPA override
    const std::string ipa = t.word_to_ipa("mystreamer");
    CHECK(ipa.find("comment") == std::string::npos && ipa.find('#') == std::string::npos);
}

TEST_CASE(safetensors_zero_element_any_axis_and_validation) {
    // #750: Valid zero-element tensor metadata must be accepted regardless of where the 0 axis sits,
    // while still validating every dimension (even after a 0 axis) and rejecting undersized/overflow shapes.
    auto make_st = [&](const std::string& name, const std::string& header_json, size_t payload_bytes) {
        const std::string p = temp_dir() + "/" + name;
        std::vector<uint8_t> bytes(8 + header_json.size() + payload_bytes, 0);
        const uint64_t hlen = header_json.size();
        for (int i = 0; i < 8; ++i) bytes[static_cast<size_t>(i)] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xFFu);
        std::memcpy(bytes.data() + 8, header_json.data(), header_json.size());
        write_u32_le_file(p, bytes);
        return p;
    };

    // 1. [0,2,3], [2,0,3], [2,3,0] with 0-byte data section and empty [0,0] interval
    for (const auto& entry : std::vector<std::pair<std::string, std::vector<int64_t>>>{
             {"[0,2,3]", {0, 2, 3}}, {"[2,0,3]", {2, 0, 3}}, {"[2,3,0]", {2, 3, 0}}, {"[2,3,4,0]", {2, 3, 4, 0}}}) {
        const std::string p = make_st("z_empty.safetensors",
            "{\"z\":{\"dtype\":\"F32\",\"shape\":" + entry.first + ",\"data_offsets\":[0,0]}}", 0);
        weights::SafeTensorsFile sf(p);
        const auto tv = sf.tensor("z", entry.second);
        CHECK(tv.numel() == 0 && tv.byte_size() == 0 && tv.read_f32().empty());
    }

    // 2. [2,3,0] F32 with 1-byte payload elsewhere (e.g. U8 scalar) and empty [0,0] interval
    {
        const std::string p = make_st("z_mixed_1b.safetensors",
            "{\"z\":{\"dtype\":\"F32\",\"shape\":[2,3,0],\"data_offsets\":[0,0]},"
            "\"u\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}", 1);
        weights::SafeTensorsFile sf(p);
        CHECK(sf.tensor("z", {2, 3, 0}).numel() == 0);
        CHECK(sf.tensor("u", {1}).numel() == 1);
    }

    // 3. Mixed empty + nonempty [2,3] F32 + [] scalar F32
    {
        const std::string p = make_st("z_mixed_full.safetensors",
            "{\"z\":{\"dtype\":\"F32\",\"shape\":[2,3,0],\"data_offsets\":[0,0]},"
            "\"m\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]},"
            "\"s\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[24,28]}}", 28);
        weights::SafeTensorsFile sf(p);
        CHECK(sf.tensor("z", {2, 3, 0}).numel() == 0);
        CHECK(sf.tensor("m", {2, 3}).numel() == 6);
        CHECK(sf.tensor("s", {}).numel() == 1);
    }

    // 4. Reject invalid dimensions AFTER a zero axis (negative, float, > INT64_MAX)
    for (const char* bad_shape : {"[0,-1]", "[0,2,-3]", "[0,1.5]", "[0,9223372036854775808]"}) {
        const std::string p = make_st("z_bad_after.safetensors",
            std::string("{\"z\":{\"dtype\":\"F32\",\"shape\":") + bad_shape + ",\"data_offsets\":[0,0]}}", 0);
        CHECK_THROWS(weights::SafeTensorsFile(p));
    }

    // 5. Reject nonzero byte interval for zero-element tensor, and undersized normal tensor
    {
        const std::string p1 = make_st("z_bad_off.safetensors",
            "{\"z\":{\"dtype\":\"F32\",\"shape\":[2,3,0],\"data_offsets\":[0,4]}}", 4);
        CHECK_THROWS(weights::SafeTensorsFile(p1));
        const std::string p2 = make_st("z_undersize.safetensors",
            "{\"m\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,4]}}", 4);
        CHECK_THROWS(weights::SafeTensorsFile(p2));
        const std::string p3 = make_st("z_scalar_empty.safetensors",
            "{\"s\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,0]}}", 0);
        CHECK_THROWS(weights::SafeTensorsFile(p3));
    }
}

} // namespace

int main() {
    const auto& tests = registry();
    std::cout << "Running " << tests.size() << " Arcane Voice CPU foundation tests (AVX2 runtime="
              << (simd::has_avx2_fma_f16c() ? "yes" : "no") << ")...\n";
    size_t passed = 0, failed = 0;
    for (const auto& t : tests) {
        try {
            t.fn();
            ++passed;
            std::cout << "[PASS] " << t.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << t.name << ": " << e.what() << "\n";
        }
    }
    // Clean up temp directory contents
    std::error_code ec;
    fs::remove_all(temp_dir(), ec);
    std::cout << "Summary: " << passed << " passed, " << failed << " failed, " << tests.size()
              << " total tests; " << g_checks << " assertions executed.\n";
    return failed == 0 ? 0 : 1;
}
