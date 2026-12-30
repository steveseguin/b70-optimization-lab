// arcane/voice/tests/test_voice_p2e_cpu.cpp
// gtest-free CPU tests for Whisper speech-to-text, the VAD-gated streaming front end
// and the in-memory WAV helpers. The networks are compared against a double-precision reference
// written here from the definitions, on a small random checkpoint with awkward dimensions.
// Tests that need the staged weights print SKIPPED when the weights are absent, or fail if
// ARCANE_VOICE_REQUIRE_WEIGHTS=1. Weights root: $ARCANE_VOICE_WEIGHTS_DIR.
//
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror
//          arcane/voice/tests/test_voice_p2e_cpu.cpp -o /tmp/test_voice_p2e -pthread
// Scalar: add -DARCANE_VOICE_NO_AVX2=1.
// -DARCANE_VOICE_POISON_BUFFERS=1 fills new matrices with NaN to expose uninitialized reads.

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include "test_temp.hpp"
#include <utility>
#include <vector>

#include "../audio_io.hpp"
#include "../g2p_en.hpp"
#include "../stt_whisper.hpp"
#include "../tts_kokoro.hpp"
#include "../vad_silero.hpp"

namespace {

namespace fs = std::filesystem;
using namespace arcane::voice;
using namespace arcane::voice::stt;
using detail::Mat;
using detail::ThreadPool;

constexpr const char* kDefaultText = "Hello world, this is Arcane Voice running completely bare metal.";
constexpr const char* kPangram = "The quick brown fox jumps over the lazy dog near the river bank.";

struct Skip : std::runtime_error {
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
struct Registrar {
    Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};
size_t g_checks = 0;

#define TEST_CASE(name) \
    static void test_##name(); \
    static ::Registrar reg_##name(#name, test_##name); \
    static void test_##name()

#define CHECK_MSG(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::ostringstream o_; \
        o_ << "line " << __LINE__ << ": " #cond " | " << msg; \
        throw std::runtime_error(o_.str()); \
    } \
} while (0)
#define CHECK(cond) CHECK_MSG(cond, "")
#define CHECK_THROWS_WITH(expr, needle) do { \
    ++g_checks; \
    std::string got_ = "no exception"; \
    try { (void)(expr); } catch (const std::exception& e_) { got_ = e_.what(); } \
    if (got_.find(needle) == std::string::npos) { \
        throw std::runtime_error("line " + std::to_string(__LINE__) + ": expected throw containing '" + \
                                 std::string(needle) + "', got: " + got_); \
    } \
} while (0)

std::string weights_dir() {
    const char* e = std::getenv("ARCANE_VOICE_WEIGHTS_DIR");
    return e ? e : "/mnt/raid-models/models/voice";
}
std::string need_file(const std::string& rel) {
    const std::string p = weights_dir() + "/" + rel;
    if (!fs::exists(p)) {
        const char* req = std::getenv("ARCANE_VOICE_REQUIRE_WEIGHTS");
        if (req && std::string(req) == "1") throw std::runtime_error("required weights missing: " + p);
        throw Skip("weights not found: " + p);
    }
    return p;
}

struct TempDir {
    std::string path;
    TempDir() {
        path = voice_test_temp("arcane_p2e_");
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

void write_text(const std::string& path, const std::string& s) {
    std::ofstream f(path, std::ios::binary);
    f << s;
    if (!f) throw std::runtime_error("cannot write " + path);
}

weights::json_detail::JsonValue parse_json(const std::string& s) {
    return weights::json_detail::Parser(s.data(), s.data() + s.size()).parse_root();
}

std::vector<float> randn(size_t n, float s, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

bool same_bits(const Mat& a, const Mat& b) {
    if (a.channels() != b.channels() || a.length() != b.length()) return false;
    for (size_t c = 0; c < a.channels(); ++c) {
        for (size_t t = 0; t < a.length(); ++t) {
            if (!std::isfinite(a.row(c)[t]) || !std::isfinite(b.row(c)[t])) return false;
        }
        if (std::memcmp(a.row(c), b.row(c), a.length() * sizeof(float)) != 0) return false;
    }
    return true;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// audio_io in-memory helpers
// ---------------------------------------------------------------------------
TEST_CASE(wav_bytes_match_files) {
    TempDir tmp;
    std::vector<float> x = randn(70001 * 2, 0.4f, 1); // crosses the 65536-sample write batch
    x[5] = std::numeric_limits<float>::quiet_NaN();
    x[6] = 7.0f;
    write_wav_pcm16(tmp.path + "/a.wav", x, 24000, 2);
    std::ifstream f(tmp.path + "/a.wav", std::ios::binary);
    const std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::vector<uint8_t> mem = encode_wav_pcm16(x, 24000, 2);
    CHECK(mem == file && mem.size() == 44 + x.size() * 2);
    const std::vector<uint8_t> pcm = encode_pcm16_le(x);
    CHECK(std::equal(pcm.begin(), pcm.end(), mem.begin() + 44, mem.end()));
    CHECK(encode_pcm16_le({1.0f, -1.0f, 0.0f}) == (std::vector<uint8_t>{0xFF, 0x7F, 0x01, 0x80, 0, 0}));
    CHECK(encode_pcm16_le({}).empty());

    const WavData a = read_wav(tmp.path + "/a.wav"), b = read_wav_bytes(mem);
    CHECK(a.samples == b.samples && b.samples.size() == 70001);
    CHECK(b.sample_rate == 24000 && b.channels == 1 && b.source_channels == 2);
}

TEST_CASE(wav_bytes_extensible_and_malformed) {
    // WAVE_FORMAT_EXTENSIBLE, 16-bit PCM, preceded by an odd-sized chunk that needs a pad byte.
    std::vector<uint8_t> w = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'j', 'u', 'n', 'k', 1, 0, 0, 0, 9, 0,
                              'f', 'm', 't', ' ', 40, 0, 0, 0, 0xFE, 0xFF, 1, 0, 0x80, 0x3E, 0, 0, 0, 0x7D, 0, 0,
                              2, 0, 16, 0, 22, 0, 16, 0, 4, 0, 0, 0, 1, 0, 0, 0,
                              0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71,
                              'd', 'a', 't', 'a', 4, 0, 0, 0, 0, 0x40, 0, 0xC0};
    w[4] = static_cast<uint8_t>(w.size() - 8);
    const WavData d = read_wav_bytes(w);
    CHECK(d.sample_rate == 16000 && d.samples == (std::vector<float>{0.5f, -0.5f}));

    const std::vector<uint8_t> good = encode_wav_pcm16(std::vector<float>(100, 0.25f), 16000);
    for (size_t n = 0; n < good.size(); ++n) { // truncation at every byte is an error, never a crash
        const std::vector<uint8_t> cut(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(n));
        CHECK_THROWS_WITH(read_wav_bytes(cut), "WAV");
    }
    CHECK_THROWS_WITH(read_wav_bytes(nullptr, 4), "null");
    CHECK_THROWS_WITH(read_wav_bytes(good, 0.001), "duration");
    CHECK_THROWS_WITH(read_wav_bytes(good, 0.0), "max_duration_sec");
    CHECK_THROWS_WITH(encode_wav_pcm16({0.0f}, 0), "sample_rate");

    // Inflated declared RIFF size: complete data payload, but trailing RIFF bytes missing.
    TempDir tmp;
    std::vector<uint8_t> inflated = good;
    const uint32_t rsize = static_cast<uint32_t>(inflated.size() - 8 + 64);
    inflated[4] = static_cast<uint8_t>(rsize & 0xFF);
    inflated[5] = static_cast<uint8_t>((rsize >> 8) & 0xFF);
    inflated[6] = static_cast<uint8_t>((rsize >> 16) & 0xFF);
    inflated[7] = static_cast<uint8_t>((rsize >> 24) & 0xFF);
    CHECK_THROWS_WITH(read_wav_bytes(inflated), "RIFF");
    write_text(tmp.path + "/inflated.wav", std::string(inflated.begin(), inflated.end()));
    CHECK_THROWS_WITH(read_wav(tmp.path + "/inflated.wav"), "RIFF");
    CHECK_THROWS_WITH(read_wav_bytes(good.data(), static_cast<size_t>(std::numeric_limits<std::streamoff>::max()) + 1),
                      "stream range");
    CHECK_THROWS_WITH(audio_detail::MemoryStreamBuf(good.data(), std::numeric_limits<size_t>::max()), "streamoff");

    CHECK_THROWS_WITH(encode_pcm16_le(nullptr, 4), "null");
    float dummy = 0.0f;
    CHECK_THROWS_WITH(encode_pcm16_le(&dummy, std::numeric_limits<size_t>::max() / 2 + 1), "too large");
}

// ---------------------------------------------------------------------------
// Log-mel front end
// ---------------------------------------------------------------------------
TEST_CASE(slaney_filters_match_preprocessor_config) {
    const auto cfg = detail::read_json(need_file("whisper-tiny-en/preprocessor_config.json"));
    const auto& want = cfg.at("mel_filters").arr;
    CHECK(want.size() == 80);
    const std::vector<float> fb = LogMel::slaney_filters(80);
    double worst = 0.0, peak = 0.0;
    for (size_t m = 0; m < 80; ++m) {
        CHECK(want[m].arr.size() == 201);
        for (size_t k = 0; k < 201; ++k) {
            const double w = std::strtod(want[m].arr[k].text.c_str(), nullptr);
            const double err = std::fabs(w - static_cast<double>(fb[m * 201 + k]));
            CHECK(std::isfinite(w) && std::isfinite(err));
            worst = std::max(worst, err);
            peak = std::max(peak, w);
        }
    }
    std::cout << "  max_abs_err " << worst << " (largest weight " << peak << ")\n";
    CHECK_MSG(worst < 1e-6 && peak > 0.02, "max_abs_err " << worst);
    // The HTK-scale filterbank in simd_avx2.hpp is a different function and must not be used here.
    const auto htk = simd::mel_filterbank(80, 400, 16000);
    double diff = 0.0;
    for (size_t k = 0; k < 201; ++k) {
        const double d = std::fabs(static_cast<double>(htk[40][k] - fb[40 * 201 + k]));
        CHECK(std::isfinite(d));
        diff = std::max(diff, d);
    }
    CHECK(diff > 1e-3);
}

// Log-mel straight from the definition, in double precision.
std::vector<double> naive_log_mel(std::vector<float> pcm, size_t frames, size_t n_mels) {
    const size_t len = frames * 160;
    pcm.resize(len, 0.0f);
    const auto at = [&](long i) { // reflection without repeating the edge sample
        const long n = static_cast<long>(len);
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
        return static_cast<double>(pcm[static_cast<size_t>(i)]);
    };
    const std::vector<float> fb = LogMel::slaney_filters(n_mels);
    std::vector<double> out(n_mels * frames);
    double top = -1e9;
    for (size_t t = 0; t < frames; ++t) {
        double power[201];
        for (size_t k = 0; k < 201; ++k) {
            double re = 0.0, im = 0.0;
            for (size_t n = 0; n < 400; ++n) {
                const double w = 0.5 - 0.5 * std::cos(2.0 * tts::detail::kPi * static_cast<double>(n) / 400.0);
                const double v = w * at(static_cast<long>(t * 160 + n) - 200);
                const double a = 2.0 * tts::detail::kPi * static_cast<double>((k * n) % 400) / 400.0;
                re += v * std::cos(a);
                im -= v * std::sin(a);
            }
            power[k] = re * re + im * im;
        }
        for (size_t m = 0; m < n_mels; ++m) {
            double e = 0.0;
            for (size_t k = 0; k < 201; ++k) e += static_cast<double>(fb[m * 201 + k]) * power[k];
            out[m * frames + t] = std::log10(std::max(e, 1e-10));
            top = std::max(top, out[m * frames + t]);
        }
    }
    for (double& v : out) v = (std::max(v, top - 8.0) + 4.0) / 4.0;
    return out;
}

TEST_CASE(log_mel_matches_naive_reference) {
    ThreadPool pool(4), one(1);
    constexpr size_t kFrames = 60;
    std::vector<float> noisy = randn(kFrames * 160, 0.05f, 2);
    for (size_t i = 0; i < noisy.size(); ++i) noisy[i] += 0.5f * std::sin(0.17f * static_cast<float>(i));
    std::vector<float> brief(noisy.begin(), noisy.begin() + 3333); // needs zero padding
    std::vector<float> longer = noisy;                             // must be truncated
    longer.resize(noisy.size() + 777, 0.9f);
    CHECK(LogMel().n_mels() == 80);
    for (size_t n_mels : {size_t{80}, size_t{128}}) for (const auto& pcm : {noisy, brief, longer}) {
        const LogMel mel(n_mels);
        const Mat got = mel(pool, pcm.data(), pcm.size(), kFrames);
        const std::vector<double> want = naive_log_mel(pcm, kFrames, n_mels);
        CHECK(got.channels() == n_mels && got.length() == kFrames);
        double worst = 0.0;
        for (size_t m = 0; m < n_mels; ++m) {
            for (size_t t = 0; t < kFrames; ++t) {
                const double err = std::fabs(static_cast<double>(got.row(m)[t]) - want[m * kFrames + t]);
                CHECK(std::isfinite(got.row(m)[t]) && std::isfinite(err));
                worst = std::max(worst, err);
            }
        }
        CHECK_MSG(worst < 2e-4, "log-mel max error " << worst);
        CHECK(same_bits(got, mel(one, pcm.data(), pcm.size(), kFrames)));
    }
    // Silence sits on the 1e-10 floor: (-10 + 4) / 4.
    const LogMel mel;
    const std::vector<float> zero(1600, 0.0f);
    const Mat s = mel(pool, zero.data(), zero.size(), 3000);
    for (size_t t = 0; t < 3000; t += 7) CHECK(s.row(t % 80)[t] == -1.5f);
}

TEST_CASE(log_mel_rejects_invalid_sizes_and_samples) {
    const size_t max_sz = std::numeric_limits<size_t>::max();
    CHECK_THROWS_WITH(LogMel(0), "n_mels");
    CHECK_THROWS_WITH(LogMel(max_sz), "n_mels");
    CHECK_THROWS_WITH(LogMel(max_sz / LogMel::kBins + 1), "n_mels");
    const LogMel mel;
    ThreadPool pool(2);
    std::vector<float> pcm(1600, 0.1f);
    CHECK_THROWS_WITH(mel(pool, pcm.data(), pcm.size(), max_sz), "overflow");
    CHECK_THROWS_WITH(mel(pool, pcm.data(), pcm.size(), max_sz / LogMel::kHop + 1), "overflow");
    CHECK_THROWS_WITH(mel(pool, nullptr, 160, 10), "null");
    const Mat empty_pcm_ok = mel(pool, nullptr, 0, 10);
    CHECK(empty_pcm_ok.channels() == 80 && empty_pcm_ok.length() == 10);
    pcm[17] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_WITH(mel(pool, pcm.data(), pcm.size(), 10), "non-finite");
    pcm[17] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_WITH(mel(pool, pcm.data(), pcm.size(), 10), "non-finite");

    // A 1e20 impulse squares to 1e40 in F32, overflowing the power spectrum to +Inf.
    std::vector<float> impulse(1600, 0.0f);
    impulse[0] = 1e20f;
    bool overflow_threw = false;
    try {
        (void)mel(pool, impulse.data(), impulse.size(), 10);
    } catch (const std::runtime_error& e) {
        overflow_threw = std::string(e.what()).find("non-finite") != std::string::npos;
    }
    CHECK(overflow_threw);
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------
TEST_CASE(tokenizer_byte_map_and_utf8_repair) {
    const auto u2b = WhisperTokenizer::unicode_to_byte();
    CHECK(u2b.size() == 256);
    std::vector<bool> seen(256, false);
    for (const auto& [cp, b] : u2b) { CHECK(!seen[b]); seen[b] = true; CHECK(cp < 256 + 68); }
    CHECK(u2b.at(0x120) == ' ' && u2b.at(0x10A) == '\n' && u2b.at('A') == 'A' && u2b.at(0x143) == 0xAD);

    const std::string R = "\xEF\xBF\xBD";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"plain", "plain"},
        {"caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80", "caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80"},
        {"a\x80z", "a" + R + "z"},            // stray continuation
        {"\xE2\x82", R},                      // truncated sequence: one replacement
        {"\xE2\x82z", R + "z"},
        {"\xF0\x9F\x98", R},
        {"\xC0\xAF", R + R},                  // overlong
        {"\xE0\x80\x80", R + R + R},
        {"\xED\xA0\x80", R + R + R},          // surrogate
        {"\xF4\x90\x80\x80", R + R + R + R},  // above U+10FFFF
        {"\xFF\xFE", R + R},
        {"\xC3\xC3\xA9", R + "\xC3\xA9"},
    };
    for (const auto& [in, want] : cases) CHECK_MSG(WhisperTokenizer::sanitize_utf8(in) == want, "input " << in);
    CHECK(WhisperTokenizer::trim(" \n a b\t ") == "a b" && WhisperTokenizer::trim("  ").empty());

    // "\u0120" is a space, "\u00c3" + "\u00a9" are the two bytes of e-acute.
    const auto vocab = parse_json(R"({"\u0120Hi":0,"\u00c3":1,"\u00a9":2,"!":3,"<|endoftext|>":4})");
    const WhisperTokenizer tok(vocab, 4);
    CHECK(tok.text_tokens() == 4);
    CHECK(tok.decode({0, 1, 2, 3}) == "Hi\xC3\xA9!");
    CHECK(tok.decode_bytes({0, 1, 2}) == " Hi\xC3\xA9");
    CHECK(tok.decode({0, 1}) == "Hi" + R && tok.decode({2, 3}) == R + "!");
    CHECK(tok.decode({4, 0, 50257, 50363}) == "Hi" && tok.decode({}).empty());
    CHECK_THROWS_WITH(tok.decode({-1}), "negative");
    CHECK_THROWS_WITH(WhisperTokenizer(vocab, 6), "cover");
    CHECK_THROWS_WITH(WhisperTokenizer(parse_json(R"({"a":0,"b":0})"), 1), "duplicate");
    CHECK_THROWS_WITH(WhisperTokenizer(parse_json(R"({"a b":0})"), 1), "byte-encoded");
    // Only the last text token may be empty, and only if the caller allows it.
    CHECK(WhisperTokenizer(parse_json(R"({"a":0,"":1})"), 2, true).decode({0, 1}) == "a");
    CHECK_THROWS_WITH(WhisperTokenizer(parse_json(R"({"a":0,"":1})"), 2), "empty");
    CHECK_THROWS_WITH(WhisperTokenizer(parse_json(R"({"":0,"a":1})"), 2, true), "empty");
}

TEST_CASE(tokenizer_real_vocab) {
    const WhisperTokenizer tok = WhisperTokenizer::from_file(need_file("whisper-tiny-en/vocab.json"));
    CHECK(tok.text_tokens() == 50256);
    CHECK(tok.decode({15496, 995}) == "Hello world");
    CHECK(tok.decode({50257, 50362, 15496, 995, 50256}) == "Hello world");
    // Every timestamp token in added_tokens.json agrees with timestamp_ms.
    size_t n = 0;
    for (const auto& [name, id] : detail::read_json(need_file("whisper-tiny-en/added_tokens.json")).obj) {
        const int v = static_cast<int>(id.as_u64());
        const bool ts = name.size() > 2 && std::isdigit(static_cast<unsigned char>(name[2]));
        CHECK_MSG(ts == WhisperTokenizer::is_timestamp(v), name);
        if (!ts) continue;
        CHECK_MSG(WhisperTokenizer::timestamp_ms(v) == std::lround(std::strtod(name.c_str() + 2, nullptr) * 1000.0), name);
        ++n;
    }
    CHECK(n == 1501);
    CHECK_THROWS_WITH(WhisperTokenizer::timestamp_ms(50362), "timestamp");
    CHECK_THROWS_WITH(WhisperTokenizer::timestamp_ms(51864), "timestamp");
}

// ---------------------------------------------------------------------------
// Networks: small random checkpoint against a double-precision reference
// ---------------------------------------------------------------------------
struct Tensor {
    std::vector<size_t> shape;
    std::vector<float> data;
    std::string dtype = "F32";
    std::vector<uint16_t> half = {}; // with dtype F16: stored instead of data
};
using Checkpoint = std::map<std::string, Tensor>;

void write_checkpoint(const std::string& path, const Checkpoint& ts) {
    std::string h = "{";
    size_t off = 0;
    for (const auto& [name, t] : ts) {
        std::string sh;
        for (size_t d : t.shape) sh += (sh.empty() ? "" : ",") + std::to_string(d);
        const size_t bytes = t.data.size() * (t.dtype == "F32" ? 4 : 2);
        h += (h.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh +
             "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
    }
    h += "}";
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = h.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(h.data(), static_cast<std::streamsize>(h.size()));
    for (const auto& [name, t] : ts) {
        const char* bytes = t.half.empty() ? reinterpret_cast<const char*>(t.data.data()) : reinterpret_cast<const char*>(t.half.data());
        f.write(bytes, static_cast<std::streamsize>(t.data.size() * (t.dtype == "F32" ? 4 : 2)));
    }
    if (!f) throw std::runtime_error("cannot write " + path);
}

// Head dim 6, 37 positions: neither a multiple of the 4x24 microkernel.
constexpr size_t kD = 18, kH = 3, kFfn = 26, kEncL = 2, kDecL = 2, kMels = 7, kSrc = 37, kTgt = 70, kVocab = 601;

std::string tiny_config(const std::string& extra = "") {
    return R"({"d_model":18,"encoder_attention_heads":3,"decoder_attention_heads":3,"encoder_ffn_dim":26,)"
           R"("decoder_ffn_dim":26,"encoder_layers":2,"decoder_layers":2,"num_mel_bins":7,"max_source_positions":37,)"
           R"("max_target_positions":70,"vocab_size":601,"activation_function":"gelu","decoder_start_token_id":590,)"
           R"("eos_token_id":589,"suppress_tokens":[1,2],"begin_suppress_tokens":[3])" + extra + "}";
}

Checkpoint tiny_checkpoint() {
    Checkpoint c;
    uint32_t seed = 100;
    const auto add = [&](const std::string& n, std::vector<size_t> shape, float s) {
        size_t numel = 1;
        for (size_t d : shape) numel *= d;
        c[n] = {std::move(shape), randn(numel, s, ++seed)};
    };
    const auto norm = [&](const std::string& p) {
        add(p + ".weight", {kD}, 0.3f);
        for (float& v : c[p + ".weight"].data) v += 1.0f;
        add(p + ".bias", {kD}, 0.2f);
    };
    const auto linear = [&](const std::string& p, size_t in, size_t out, bool bias) {
        add(p + ".weight", {out, in}, 1.3f / std::sqrt(static_cast<float>(in)));
        if (bias) add(p + ".bias", {out}, 0.2f);
    };
    const auto attn = [&](const std::string& p) {
        linear(p + ".q_proj", kD, kD, true);
        linear(p + ".k_proj", kD, kD, false);
        linear(p + ".v_proj", kD, kD, true);
        linear(p + ".out_proj", kD, kD, true);
    };
    add("model.encoder.conv1.weight", {kD, kMels, 3}, 0.4f);
    add("model.encoder.conv1.bias", {kD}, 0.2f);
    add("model.encoder.conv2.weight", {kD, kD, 3}, 0.3f);
    add("model.encoder.conv2.bias", {kD}, 0.2f);
    add("model.encoder.embed_positions.weight", {kSrc, kD}, 0.5f);
    add("model.decoder.embed_tokens.weight", {kVocab, kD}, 0.7f);
    add("model.decoder.embed_positions.weight", {kTgt, kD}, 0.5f);
    norm("model.encoder.layer_norm");
    norm("model.decoder.layer_norm");
    for (size_t i = 0; i < kEncL + kDecL; ++i) {
        const bool dec = i >= kEncL;
        const std::string p = std::string(dec ? "model.decoder" : "model.encoder") + ".layers." + std::to_string(dec ? i - kEncL : i);
        attn(p + ".self_attn");
        norm(p + ".self_attn_layer_norm");
        if (dec) {
            attn(p + ".encoder_attn");
            norm(p + ".encoder_attn_layer_norm");
        }
        linear(p + ".fc1", kD, kFfn, true);
        linear(p + ".fc2", kFfn, kD, true);
        norm(p + ".final_layer_norm");
    }
    return c;
}

// Textbook Whisper in double precision: time-major [T][C], full-sequence attention, no cache.
struct NaiveWhisper {
    const Checkpoint& c;
    using V = std::vector<double>;

    const std::vector<float>& w(const std::string& n) const { return c.at(n).data; }
    V linear(const V& x, const std::string& p, size_t in, size_t out) const {
        const size_t len = x.size() / in;
        const auto& m = w(p + ".weight");
        const auto b = c.find(p + ".bias");
        V y(len * out);
        for (size_t t = 0; t < len; ++t) for (size_t o = 0; o < out; ++o) {
            double a = b == c.end() ? 0.0 : static_cast<double>(b->second.data[o]);
            for (size_t i = 0; i < in; ++i) a += static_cast<double>(m[o * in + i]) * x[t * in + i];
            y[t * out + o] = a;
        }
        return y;
    }
    V norm(V x, const std::string& p) const {
        for (size_t t = 0; t < x.size() / kD; ++t) {
            double* r = x.data() + t * kD;
            double mean = 0.0, var = 0.0;
            for (size_t i = 0; i < kD; ++i) mean += r[i] / kD;
            for (size_t i = 0; i < kD; ++i) var += (r[i] - mean) * (r[i] - mean) / kD;
            for (size_t i = 0; i < kD; ++i) {
                r[i] = (r[i] - mean) / std::sqrt(var + 1e-5) * static_cast<double>(w(p + ".weight")[i]) + static_cast<double>(w(p + ".bias")[i]);
            }
        }
        return x;
    }
    static void gelu(V& x) { for (double& v : x) v = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0))); }
    static void add(V& x, const V& y) { for (size_t i = 0; i < x.size(); ++i) x[i] += y[i]; }

    V attention(const V& q_in, const V& kv_in, const std::string& p, bool causal) const {
        constexpr size_t dh = kD / kH;
        const V q = linear(q_in, p + ".q_proj", kD, kD), k = linear(kv_in, p + ".k_proj", kD, kD), v = linear(kv_in, p + ".v_proj", kD, kD);
        const size_t nq = q.size() / kD, nk = k.size() / kD;
        V ctx(q.size(), 0.0);
        for (size_t h = 0; h < kH; ++h) for (size_t t = 0; t < nq; ++t) {
            const size_t lim = causal ? t + 1 : nk;
            V s(lim, 0.0);
            double sum = 0.0;
            for (size_t u = 0; u < lim; ++u) {
                for (size_t i = h * dh; i < (h + 1) * dh; ++i) s[u] += q[t * kD + i] * k[u * kD + i];
                sum += s[u] = std::exp(s[u] / std::sqrt(static_cast<double>(dh)));
            }
            for (size_t u = 0; u < lim; ++u) for (size_t i = h * dh; i < (h + 1) * dh; ++i) ctx[t * kD + i] += s[u] / sum * v[u * kD + i];
        }
        return linear(ctx, p + ".out_proj", kD, kD);
    }
    void feed_forward(V& x, const std::string& p) const {
        V f = linear(norm(x, p + ".final_layer_norm"), p + ".fc1", kD, kFfn);
        gelu(f);
        add(x, linear(f, p + ".fc2", kFfn, kD));
    }
    V conv(const V& x, const std::string& p, size_t in, size_t stride) const { // kernel 3, padding 1
        const size_t len = x.size() / in, out_len = (len - 1) / stride + 1;
        V y(out_len * kD);
        for (size_t t = 0; t < out_len; ++t) for (size_t o = 0; o < kD; ++o) {
            double a = static_cast<double>(w(p + ".bias")[o]);
            for (size_t i = 0; i < in; ++i) for (size_t j = 0; j < 3; ++j) {
                const size_t pos = t * stride + j;
                if (pos >= 1 && pos - 1 < len) a += static_cast<double>(w(p + ".weight")[(o * in + i) * 3 + j]) * x[(pos - 1) * in + i];
            }
            y[t * kD + o] = a;
        }
        return y;
    }
    V encode(const Mat& mel) const {
        V x(mel.length() * kMels);
        for (size_t t = 0; t < mel.length(); ++t) for (size_t m = 0; m < kMels; ++m) x[t * kMels + m] = static_cast<double>(mel.row(m)[t]);
        x = conv(x, "model.encoder.conv1", kMels, 1);
        gelu(x);
        x = conv(x, "model.encoder.conv2", kD, 2);
        gelu(x);
        for (size_t i = 0; i < x.size(); ++i) x[i] += static_cast<double>(w("model.encoder.embed_positions.weight")[i]);
        for (size_t l = 0; l < kEncL; ++l) {
            const std::string p = "model.encoder.layers." + std::to_string(l);
            const V h = norm(x, p + ".self_attn_layer_norm");
            add(x, attention(h, h, p + ".self_attn", false));
            feed_forward(x, p);
        }
        return norm(x, "model.encoder.layer_norm");
    }
    V decode(const std::vector<int>& ids, const V& enc) const { // logits [T][vocab]
        const auto& e = w("model.decoder.embed_tokens.weight");
        V x(ids.size() * kD);
        for (size_t t = 0; t < ids.size(); ++t) for (size_t i = 0; i < kD; ++i) {
            x[t * kD + i] = static_cast<double>(e[static_cast<size_t>(ids[t]) * kD + i]) + static_cast<double>(w("model.decoder.embed_positions.weight")[t * kD + i]);
        }
        for (size_t l = 0; l < kDecL; ++l) {
            const std::string p = "model.decoder.layers." + std::to_string(l);
            const V h = norm(x, p + ".self_attn_layer_norm");
            add(x, attention(h, h, p + ".self_attn", true));
            add(x, attention(norm(x, p + ".encoder_attn_layer_norm"), enc, p + ".encoder_attn", false));
            feed_forward(x, p);
        }
        x = norm(x, "model.decoder.layer_norm");
        V y(ids.size() * kVocab, 0.0);
        for (size_t t = 0; t < ids.size(); ++t) for (size_t v = 0; v < kVocab; ++v) for (size_t i = 0; i < kD; ++i) {
            y[t * kVocab + v] += static_cast<double>(e[v * kD + i]) * x[t * kD + i];
        }
        return y;
    }
};

Mat random_mel(size_t channels, size_t frames, uint32_t seed) {
    const std::vector<float> v = randn(channels * frames, 0.8f, seed);
    Mat m(channels, frames);
    for (size_t c = 0; c < channels; ++c) std::copy_n(v.data() + c * frames, frames, m.row(c));
    return m;
}

TEST_CASE(kernels_match_definitions) {
    for (float x : {-3.0f, -0.7f, 0.0f, 0.4f, 2.5f}) {
        float y = x;
        detail::gelu(&y, 1);
        const double want = 0.5 * static_cast<double>(x) * (1.0 + std::erf(static_cast<double>(x) / std::sqrt(2.0)));
        CHECK(std::fabs(static_cast<double>(y) - want) < 3e-7);
    }
    const size_t rows = 41, stride = 48;
    for (size_t cols : {1, 8, 13, 48}) {
        std::vector<float> a = randn(rows * stride, 6.0f, 7);
        const std::vector<float> in = a;
        detail::softmax_columns(a.data(), stride, rows, cols);
        for (size_t t = 0; t < stride; ++t) {
            double sum = 0.0;
            for (size_t i = 0; i < rows; ++i) sum += std::exp(static_cast<double>(in[i * stride + t]));
            for (size_t i = 0; i < rows; ++i) {
                const float got = a[i * stride + t];
                if (t >= cols) CHECK(got == in[i * stride + t]);
                else CHECK(std::fabs(static_cast<double>(got) - std::exp(static_cast<double>(in[i * stride + t])) / sum) < 2e-6);
            }
        }
    }
}

TEST_CASE(synthetic_whisper_matches_fp64_reference) {
    TempDir tmp;
    const Checkpoint ck = tiny_checkpoint();
    write_checkpoint(tmp.path + "/model.safetensors", ck);
    write_text(tmp.path + "/config.json", tiny_config());
    ThreadPool pool(5), one(1);
    // no_timestamps comes from generation_config.json, which also overrides the suppression lists.
    write_text(tmp.path + "/generation_config.json",
               R"({"no_timestamps_token_id":591,"suppress_tokens":[5,6,7],"is_multilingual":false})");
    const WhisperModel model(tmp.path, pool), single(tmp.path, one);
    CHECK(model.tensors() == ck.size() && ck.size() == 7 + 4 + kEncL * 15 + kDecL * 24);
    CHECK(model.config().suppress == (std::vector<int>{5, 6, 7}) && model.config().begin_suppress == std::vector<int>{3});
    CHECK(model.config().sot == 590 && model.config().eot == 589 && model.config().no_timestamps == 591);

    const Mat mel = random_mel(kMels, 2 * kSrc, 9);
    const NaiveWhisper ref{ck};
    const Mat enc = model.encode(mel);
    const std::vector<double> enc_ref = ref.encode(mel);
    double worst = 0.0;
    for (size_t c = 0; c < kD; ++c) for (size_t t = 0; t < kSrc; ++t) {
        const double err = std::fabs(static_cast<double>(enc.row(c)[t]) - enc_ref[t * kD + c]);
        CHECK(std::isfinite(enc.row(c)[t]) && std::isfinite(err));
        worst = std::max(worst, err);
    }
    CHECK_MSG(worst < 2e-5, "encoder max error " << worst);
    CHECK(same_bits(enc, model.encode(mel)) && same_bits(enc, single.encode(mel)));

    // The cached decoder has to match the uncached full-sequence reference at every position,
    // up to the last one the context allows.
    std::vector<int> ids;
    for (size_t i = 0; i < kTgt; ++i) ids.push_back(static_cast<int>((i * 211 + 590) % kVocab));
    const std::vector<double> want = ref.decode(ids, enc_ref);
    WhisperModel::DecoderState st = model.start(enc);
    std::vector<std::vector<float>> steps;
    double worst_dec = 0.0;
    for (size_t t = 0; t < kTgt; ++t) {
        std::vector<float> lg(kVocab);
        model.step(st, ids[t], lg.data(), kVocab);
        for (size_t v = 0; v < kVocab; ++v) {
            const double err = std::fabs(static_cast<double>(lg[v]) - want[t * kVocab + v]);
            CHECK(std::isfinite(lg[v]) && std::isfinite(err));
            worst_dec = std::max(worst_dec, err);
        }
        steps.push_back(std::move(lg));
    }
    std::cout << "  max error vs FP64: encoder " << worst << ", cached decoder logits " << worst_dec << "\n";
    CHECK_MSG(worst_dec < 1e-4, "decoder max error " << worst_dec);
    CHECK_THROWS_WITH(model.step(st, 1, nullptr, 0), "full");

    // Recomputing any prefix from scratch gives the same bits as continuing the cache, also when
    // intermediate logits are skipped, only some rows are requested, or one thread is used.
    for (size_t n : {size_t{1}, size_t{2}, size_t{33}, size_t{64}, kTgt}) {
        WhisperModel::DecoderState fresh = single.start(enc);
        std::vector<float> lg(kVocab - 9);
        for (size_t t = 0; t < n; ++t) single.step(fresh, ids[t], t + 1 == n ? lg.data() : nullptr, lg.size());
        CHECK(all_finite(lg) && all_finite(steps[n - 1]));
        CHECK_MSG(std::memcmp(lg.data(), steps[n - 1].data(), lg.size() * sizeof(float)) == 0, "prefix " << n);
    }
    // Decoder state validation: owner identity, layer count, and every per-layer buffer.
    {
        WhisperModel::DecoderState fresh_default;
        CHECK_THROWS_WITH(model.step(fresh_default, 1, nullptr, 0), "decoder state");
        auto wrong_owner = model.start(enc);
        CHECK_THROWS_WITH(single.step(wrong_owner, 1, nullptr, 0), "decoder state");
        auto bad = model.start(enc);
        bad.layers[0].self_k.clear();
        CHECK_THROWS_WITH(model.step(bad, 1, nullptr, 0), "cache buffer");
        bad = model.start(enc);
        bad.layers[1].self_v.resize(7);
        CHECK_THROWS_WITH(model.step(bad, 1, nullptr, 0), "cache buffer");
        bad = model.start(enc);
        bad.layers[0].cross_k.resize(3);
        CHECK_THROWS_WITH(model.step(bad, 1, nullptr, 0), "cache buffer");
        bad = model.start(enc);
        bad.layers[0].cross_v = Mat();
        CHECK_THROWS_WITH(model.step(bad, 1, nullptr, 0), "cache buffer");
        bad = model.start(enc);
        bad.layers.pop_back();
        CHECK_THROWS_WITH(model.step(bad, 1, nullptr, 0), "decoder state");
        static_assert(!std::is_copy_constructible_v<WhisperModel> && !std::is_copy_assignable_v<WhisperModel>);
    }
    WhisperModel::DecoderState st2 = model.start(enc);
    CHECK_THROWS_WITH(model.step(st2, static_cast<int>(kVocab), nullptr, 0), "range");
    CHECK_THROWS_WITH(model.step(st2, -1, nullptr, 0), "range");
    CHECK_THROWS_WITH(model.encode(random_mel(kMels, 2 * kSrc - 1, 9)), "shape");
}

TEST_CASE(mat_move_and_decoder_state_validation) {
    // Mat moves transfer storage and leave the source empty (no dangling dimensions over null storage).
    Mat src(4, 9);
    for (size_t c = 0; c < 4; ++c) for (size_t t = 0; t < 9; ++t) src.row(c)[t] = static_cast<float>(c * 10 + t);
    Mat moved(std::move(src));
    CHECK(src.channels() == 0 && src.length() == 0 && src.stride() == 0 && src.data() == nullptr);
    CHECK(moved.channels() == 4 && moved.length() == 9 && moved.row(3)[8] == 38.0f);
    Mat assigned;
    assigned = std::move(moved);
    CHECK(moved.channels() == 0 && moved.length() == 0 && moved.stride() == 0 && moved.data() == nullptr);
    CHECK(assigned.channels() == 4 && assigned.length() == 9 && assigned.row(3)[8] == 38.0f);

    TempDir tmp;
    write_checkpoint(tmp.path + "/model.safetensors", tiny_checkpoint());
    write_text(tmp.path + "/config.json", tiny_config());
    write_text(tmp.path + "/generation_config.json", R"({"no_timestamps_token_id":591})");
    ThreadPool pool(2);
    WhisperModel model(tmp.path, pool);
    const Mat enc = model.encode(random_mel(kMels, 2 * kSrc, 11));

    // The exact audit P1 repro: moving cross_v out must fail validation, not pass with null storage.
    auto st = model.start(enc);
    auto saved = std::move(st.layers[0].cross_v);
    CHECK(saved.data() != nullptr);
    CHECK(st.layers[0].cross_v.channels() == 0 && st.layers[0].cross_v.length() == 0);
    bool invalid_arg = false;
    try {
        model.step(st, 1, nullptr, 0);
    } catch (const std::invalid_argument&) {
        invalid_arg = true;
    }
    CHECK(invalid_arg);

    // Per-instance monotonic owner token: a new model constructed at the exact same address
    // (same geometry and weights) must still reject the old model's DecoderState.
    std::optional<WhisperModel> holder;
    holder.emplace(tmp.path, pool);
    const void* first_addr = static_cast<const void*>(&*holder);
    auto stale = holder->start(enc);
    holder.reset();
    holder.emplace(tmp.path, pool);
    CHECK(static_cast<const void*>(&*holder) == first_addr);
    bool stale_threw_invalid_arg = false;
    try {
        holder->step(stale, 1, nullptr, 0);
    } catch (const std::invalid_argument& e) {
        stale_threw_invalid_arg = std::string(e.what()).find("different model") != std::string::npos;
    }
    CHECK(stale_threw_invalid_arg);
    auto fresh_st = holder->start(enc);
    holder->step(fresh_st, 1, nullptr, 0); // current owner's state still runs normally
}

TEST_CASE(loader_rejects_bad_checkpoints) {
    TempDir tmp;
    ThreadPool pool(1);
    const Checkpoint good = tiny_checkpoint();
    const std::string gen = R"({"no_timestamps_token_id":591})";
    const auto load = [&](const Checkpoint& c, const std::string& cfg, const std::string& g) {
        write_checkpoint(tmp.path + "/model.safetensors", c);
        write_text(tmp.path + "/config.json", cfg);
        write_text(tmp.path + "/generation_config.json", g);
        return WhisperModel(tmp.path, pool).tensors();
    };
    CHECK(load(good, tiny_config(), gen) == good.size());
    const std::string kq = "model.encoder.layers.0.self_attn.k_proj";
    Checkpoint c = good;
    c.erase("model.decoder.layers.1.encoder_attn.v_proj.bias");
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "not found");
    c = good;
    c[kq + ".bias"] = {{kD}, std::vector<float>(kD, 0.0f)}; // Whisper has no key bias
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "unexpected tensor: " + kq + ".bias");
    c = good;
    c["proj_out.weight"] = c["model.decoder.embed_tokens.weight"]; // the output projection is tied
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "unexpected tensor: proj_out.weight");
    c = good;
    c[kq + ".weight"].dtype = "BF16";
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "expected F32 or F16 tensor: " + kq);
    c = good;
    c[kq + ".weight"].data[5] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "non-finite value in tensor: " + kq);
    c = good;
    c[kq + ".weight"].shape = {kD * kD};
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "shape mismatch");
    // Both weight and bias [1] used to pass when width was derived from weight.numel().
    c = good;
    c["model.encoder.layer_norm.weight"] = {{1}, {1.0f}};
    c["model.encoder.layer_norm.bias"] = {{1}, {0.0f}};
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "shape mismatch");
    c = good;
    c["model.decoder.layers.0.final_layer_norm.bias"] = {{1}, {0.0f}};
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "shape mismatch");
    c = good;
    c["model.decoder.layer_norm.weight"].shape = {kD, 1};
    CHECK_THROWS_WITH(load(c, tiny_config(), gen), "shape mismatch");

    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"no_timestamps_token_id":591,"is_multilingual":true})"), "without a transcribe token");
    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"is_multilingual":0})"), "is_multilingual");
    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"is_multilingual":"false"})"), "is_multilingual");
    CHECK_THROWS_WITH(load(good, tiny_config(R"(,"is_multilingual":1)"), gen), "is_multilingual");
    CHECK_THROWS_WITH(load(good, tiny_config(R"(,"scale_embedding":"false")"), gen), "scale_embedding");
    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"no_timestamps_token_id":591,"suppress_tokens":7})"), "suppress_tokens");
    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"no_timestamps_token_id":591,"begin_suppress_tokens":{"a":1}})"),
                      "begin_suppress_tokens");
    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"no_timestamps_token_id":591,"suppress_tokens":["x"]})"), "integer");
    CHECK_THROWS_WITH(load(good, tiny_config(), "{"), "generation_config.json");
    CHECK_THROWS_WITH(load(good, tiny_config(), "[1,2]"), "generation_config.json");
    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"no_timestamps_token_id":591,"max_initial_timestamp_index":"50"})"),
                      "integer");
    {
        // Default max_initial_timestamp_index is 50 when absent, and loaded when present.
        write_checkpoint(tmp.path + "/model.safetensors", good);
        write_text(tmp.path + "/config.json", tiny_config());
        write_text(tmp.path + "/generation_config.json", gen);
        CHECK(WhisperConfig::load(tmp.path).max_initial_timestamp_index == 50);
        write_text(tmp.path + "/generation_config.json",
                   R"({"no_timestamps_token_id":591,"max_initial_timestamp_index":12})");
        CHECK(WhisperConfig::load(tmp.path).max_initial_timestamp_index == 12);
        // Existing generation_config.json that is a directory (unreadable as a file) fails closed.
        fs::remove(tmp.path + "/generation_config.json");
        fs::create_directory(tmp.path + "/generation_config.json");
        bool dir_threw = false;
        try { (void)WhisperModel(tmp.path, pool); } catch (const std::exception& e) {
            dir_threw = std::string(e.what()).find("generation_config.json") != std::string::npos;
        }
        CHECK(dir_threw);
        fs::remove(tmp.path + "/generation_config.json");
    }
    CHECK_THROWS_WITH(load(good, tiny_config(), R"({"no_timestamps_token_id":601})"), "outside the vocabulary");
    CHECK_THROWS_WITH(load(good, tiny_config(), "{}"), "no-timestamps");
    CHECK_THROWS_WITH(load(good, tiny_config(R"(,"scale_embedding":true)"), gen), "scale_embedding");
    std::string bad = tiny_config();
    bad.replace(bad.find("gelu"), 4, "relu");
    CHECK_THROWS_WITH(load(good, bad, gen), "gelu");
    CHECK_THROWS_WITH(load(good, "{", gen), "config.json");
}

TEST_CASE(config_null_and_symlink_guards) {
    TempDir tmp;
    const Checkpoint good = tiny_checkpoint();
    write_checkpoint(tmp.path + "/model.safetensors", good);

    // Explicit JSON null on any typed optional field is rejected (never defaults or cfg fallback).
    const std::vector<std::pair<std::string, std::string>> null_gens = {
        {R"({"is_multilingual":null,"no_timestamps_token_id":591})", "is_multilingual"},
        {R"({"suppress_tokens":null,"no_timestamps_token_id":591})", "suppress_tokens"}, // config.json carries suppress_tokens [1,2]; must NOT fall back
        {R"({"begin_suppress_tokens":null,"no_timestamps_token_id":591})", "begin_suppress_tokens"},
        {R"({"max_initial_timestamp_index":null,"no_timestamps_token_id":591})", "max_initial_timestamp_index"},
        {R"({"no_timestamps_token_id":null})", "no_timestamps_token_id"},
    };
    for (const auto& [g, key] : null_gens) {
        write_text(tmp.path + "/config.json", tiny_config());
        write_text(tmp.path + "/generation_config.json", g);
        bool threw = false;
        std::string msg;
        try { (void)WhisperConfig::load(tmp.path); } catch (const std::invalid_argument& e) { threw = true; msg = e.what(); }
        CHECK_MSG(threw && msg.find(key) != std::string::npos, "expected key '" << key << "' in error for " << g << ", got: " << msg);
    }
    const std::vector<std::pair<std::string, std::string>> null_cfg_texts = {
        {tiny_config(R"(,"is_multilingual":null)"), "is_multilingual"},
        {tiny_config(R"(,"scale_embedding":null)"), "scale_embedding"},
    };
    for (const auto& [cfg_text, key] : null_cfg_texts) {
        write_text(tmp.path + "/config.json", cfg_text);
        write_text(tmp.path + "/generation_config.json", R"({"no_timestamps_token_id":591})");
        bool threw = false;
        try { (void)WhisperConfig::load(tmp.path); } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find(key) != std::string::npos;
        }
        CHECK_MSG(threw, "expected null rejection naming " << key);
    }
    for (const auto& [needle, key] : std::vector<std::pair<std::string, std::string>>{
             {R"("suppress_tokens":[1,2])", "suppress_tokens"},
             {R"("begin_suppress_tokens":[3])", "begin_suppress_tokens"}}) {
        std::string cfg_text = tiny_config();
        cfg_text.replace(cfg_text.find(needle), needle.size(), "\"" + key + "\":null");
        write_text(tmp.path + "/config.json", cfg_text);
        write_text(tmp.path + "/generation_config.json", R"({"no_timestamps_token_id":591})");
        bool threw = false;
        try { (void)WhisperConfig::load(tmp.path); } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find(key) != std::string::npos;
        }
        CHECK_MSG(threw, "expected null rejection naming " << key);
    }
    // Absent optional fields still use their defaults.
    write_text(tmp.path + "/config.json", tiny_config());
    write_text(tmp.path + "/generation_config.json", R"({"no_timestamps_token_id":591})");
    CHECK(WhisperConfig::load(tmp.path).max_initial_timestamp_index == 50);
    fs::remove(tmp.path + "/generation_config.json");
    // Dangling symlink check below expects generation_config.json absent apart from the link.

    // A dangling generation_config.json symlink (and a symlink loop) fail closed, not as "absent".
    const std::string gen_link = tmp.path + "/generation_config.json";
    fs::create_symlink(tmp.path + "/nonexistent_gen_target.json", gen_link);
    CHECK(fs::is_symlink(fs::symlink_status(gen_link)));
    bool dangling_threw = false;
    try { (void)WhisperConfig::load(tmp.path); } catch (const std::runtime_error& e) {
        dangling_threw = std::string(e.what()).find("generation_config.json") != std::string::npos;
    }
    CHECK(dangling_threw);
    fs::remove(gen_link);
    fs::create_symlink(gen_link, gen_link); // self-referencing symlink loop
    bool loop_threw = false;
    try { (void)WhisperConfig::load(tmp.path); } catch (const std::runtime_error&) { loop_threw = true; }
    CHECK(loop_threw);
    fs::remove(gen_link);
    // A symlink to a real, valid generation_config.json still loads normally.
    write_text(tmp.path + "/real_gen.json", R"({"no_timestamps_token_id":591,"suppress_tokens":[5]})");
    fs::create_symlink(tmp.path + "/real_gen.json", gen_link);
    const WhisperConfig linked = WhisperConfig::load(tmp.path);
    CHECK(linked.no_timestamps == 591 && linked.suppress == std::vector<int>{5});
}

// ---------------------------------------------------------------------------
// Batch windows and WER
// ---------------------------------------------------------------------------
TEST_CASE(long_audio_is_cut_at_the_quietest_point) {
    using S = WhisperSTT;
    CHECK(S::split_windows({}).empty());
    CHECK(S::split_windows(std::vector<float>(480000, 0.1f)) == (std::vector<std::pair<size_t, size_t>>{{0, 480000}}));

    std::vector<float> x(1300000, 0.3f);
    std::fill(x.begin() + 440000, x.begin() + 441000, 0.001f); // the pause in reach of the first cut
    std::fill(x.begin() + 100000, x.begin() + 101000, 0.0f);   // quieter, but out of reach
    const auto w = S::split_windows(x);
    CHECK(w.size() >= 3 && w.front().first == 0 && w.back().second == x.size());
    CHECK_MSG(w[0].second >= 440160 && w[0].second <= 440840, "first cut " << w[0].second);
    for (size_t i = 0; i < w.size(); ++i) {
        CHECK(w[i].second > w[i].first && w[i].second - w[i].first <= S::kWindowSamples);
        if (i) CHECK(w[i].first == w[i - 1].second);
        if (i + 1 < w.size()) CHECK(w[i].second - w[i].first >= 432000);
    }
    // Nothing quieter anywhere: the cut stays within one frame of the nominal 28.5 s.
    CHECK(std::llabs(static_cast<long long>(S::split_windows(std::vector<float>(480001, 0.0f))[0].second) - 456000) <= 320);
}

TEST_CASE(word_error_rate_definition) {
    CHECK(word_error_rate("Hello, world!", "hello world") == 0.0);
    CHECK(word_error_rate("a b c d", "a x c") == 0.5);
    CHECK(word_error_rate("a b", "a b c d e") == 1.5);
    CHECK(word_error_rate("don't stop", "dont stop") == 0.5);
    constexpr auto kLoose = Compounds::joined_or_split;
    CHECK(word_error_rate("near the river bank", "near the riverbank") == 0.5);
    CHECK(word_error_rate("near the river bank", "near the riverbank", kLoose) == 0.0);
    CHECK(word_error_rate("a riverbank here", "a river bank here", kLoose) == 0.0);
    CHECK(word_error_rate("the river bank", "the riverboat", kLoose) == 2.0 / 3.0); // real errors still count
    CHECK(word_error_rate("a b c d", "a x c", kLoose) == 0.5 && word_error_rate("ab", "a b c", kLoose) == 1.0);
    CHECK(word_error_rate("", "") == 0.0 && word_error_rate("", "a") == 1.0 && word_error_rate("a", "") == 1.0);
}

namespace {
double matrix_wer_ref(const std::string& reference, const std::string& hypothesis, Compounds compounds) {
    const auto words = [](const std::string& s) {
        std::string t;
        for (unsigned char c : s) {
            t.push_back(std::isalnum(c) || c == '\'' || c >= 0x80 ? static_cast<char>(std::tolower(c)) : ' ');
        }
        return g2p::detail::split_ws(t);
    };
    const auto r = words(reference), h = words(hypothesis);
    if (r.empty()) return h.empty() ? 0.0 : 1.0;
    const bool variants = compounds == Compounds::joined_or_split;
    std::vector<std::vector<size_t>> d(r.size() + 1, std::vector<size_t>(h.size() + 1));
    for (size_t i = 0; i <= r.size(); ++i) d[i][0] = i;
    for (size_t j = 0; j <= h.size(); ++j) d[0][j] = j;
    for (size_t i = 1; i <= r.size(); ++i) {
        for (size_t j = 1; j <= h.size(); ++j) {
            size_t best = std::min({d[i - 1][j - 1] + (r[i - 1] != h[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1});
            if (variants && i >= 2 && r[i - 2] + r[i - 1] == h[j - 1]) best = std::min(best, d[i - 2][j - 1]);
            if (variants && j >= 2 && h[j - 2] + h[j - 1] == r[i - 1]) best = std::min(best, d[i - 1][j - 2]);
            d[i][j] = best;
        }
    }
    return static_cast<double>(d[r.size()][h.size()]) / static_cast<double>(r.size());
}
} // namespace

TEST_CASE(word_error_rate_three_row_parity) {
    const std::vector<std::string> vocab = {"a", "b", "ab", "aa", "ba", "c", "abc", "Don't"};
    std::mt19937 rng(12345);
    const auto make_seq = [&](size_t len) {
        std::string s;
        for (size_t i = 0; i < len; ++i) {
            if (i) s += (i % 5 == 0 ? "," : " ");
            s += vocab[rng() % vocab.size()];
        }
        return s;
    };
    for (size_t trial = 0; trial < 400; ++trial) {
        const std::string r = make_seq(rng() % 16), h = make_seq(rng() % 16);
        for (Compounds mode : {Compounds::strict, Compounds::joined_or_split}) {
            CHECK_MSG(word_error_rate(r, h, mode) == matrix_wer_ref(r, h, mode), "r=" << r << " h=" << h);
        }
    }
    for (const auto& [r, h] : std::vector<std::pair<std::string, std::string>>{
             {"", ""}, {"", "a b"}, {"a b", ""}, {"a a", "aa"}, {"ab a", "a ba"}}) {
        for (Compounds mode : {Compounds::strict, Compounds::joined_or_split}) {
            CHECK(word_error_rate(r, h, mode) == matrix_wer_ref(r, h, mode));
        }
    }
}

TEST_CASE(timestamp_rules_basic_grammar) {
    constexpr size_t kTs = 10, kEot = 5, kN = 210;
    const float ninf = detail::kNegInf;

    // Initial position: text masked, timestamps above max_initial_timestamp_index masked.
    std::vector<float> l(kN, 0.0f);
    l[kTs + 80] = 50.0f;
    l[kTs + 50] = 1.0f;
    WhisperSTT::apply_timestamp_rules(l, {}, kTs, kEot, 50);
    for (size_t i = 0; i < kTs; ++i) CHECK(l[i] == ninf);
    CHECK(l[kTs + 80] == ninf && l[kTs + 50] == 1.0f);
    std::fill(l.begin(), l.end(), 0.0f);
    l[kTs + 80] = 50.0f;
    WhisperSTT::apply_timestamp_rules(l, {}, kTs, kEot, 100);
    CHECK(l[kTs + 80] == 50.0f);

    // Single timestamp after text: must emit a second timestamp, text (< eot) masked, eot allowed,
    // and timestamps strictly earlier than the last one masked (equal one still allowed).
    // Low timestamp scores keep the logsumexp step from masking the text/eot region.
    l.assign(kN, -100.0f);
    for (size_t i = 0; i < kTs; ++i) l[i] = 0.0f;
    WhisperSTT::apply_timestamp_rules(l, {3, static_cast<int>(kTs + 20)}, kTs, kEot, 50);
    for (size_t i = 0; i < kEot; ++i) CHECK(l[i] == ninf);
    CHECK(l[kEot] == 0.0f && l[kTs - 1] == ninf);
    CHECK(l[kTs + 19] == ninf && l[kTs + 20] == -100.0f && l[kTs + 21] == -100.0f);

    // Two consecutive timestamps: timestamps masked next, text allowed.
    l.assign(kN, 0.0f);
    WhisperSTT::apply_timestamp_rules(l, {static_cast<int>(kTs + 20), static_cast<int>(kTs + 20)}, kTs, kEot, 50);
    for (size_t i = kTs; i < kN; ++i) CHECK(l[i] == ninf);
    CHECK(l[0] == 0.0f && l[kEot] == 0.0f && l[kTs - 1] == ninf);

    // Text follows a timestamp: timestamps strictly after (prev + 1) still allowed, prev itself masked.
    l.assign(kN, -100.0f);
    for (size_t i = 0; i < kTs; ++i) l[i] = 0.0f;
    WhisperSTT::apply_timestamp_rules(l, {static_cast<int>(kTs + 20), 3}, kTs, kEot, 50);
    CHECK(l[kTs + 20] == ninf && l[kTs + 21] == -100.0f);

    // Logsumexp probability preference: timestamps win over low text scores, lose to high text scores.
    l.assign(kN, 0.0f);
    WhisperSTT::apply_timestamp_rules(l, {2}, kTs, kEot, 50);
    CHECK(l[2] == ninf && l[kTs] == 0.0f);
    l.assign(kN, 0.0f);
    l[2] = 100.0f;
    WhisperSTT::apply_timestamp_rules(l, {2}, kTs, kEot, 50);
    CHECK(l[2] == 100.0f && l[kTs - 1] == ninf);
}

// ---------------------------------------------------------------------------
// Streaming logic with a scripted scorer and recognizer
// ---------------------------------------------------------------------------
// Every sample of frame i carries the frame's speech probability plus i * 1e-4, so the
// recognizer can tell exactly which frames it was handed.
struct Script {
    static constexpr size_t F = StreamingVadStt::kFrame;
    std::vector<float> pcm;
    void frames(size_t n, float prob) {
        for (size_t i = 0; i < n; ++i) {
            const float v = prob + 1e-4f * static_cast<float>(pcm.size() / F);
            pcm.insert(pcm.end(), F, v);
        }
    }
    static float score(const float* x, size_t) { return x[0] >= 0.89f ? 0.9f : x[0] >= 0.39f ? 0.4f : 0.0f; }
};

struct Decode {
    size_t first, frames;
};

TEST_CASE(streaming_pre_roll_onset_and_overhang) {
    Script s;
    s.frames(20, 0.0f); // 0-19
    s.frames(1, 0.9f);  // 20: a single loud frame must not open an utterance
    s.frames(9, 0.0f);  // 21-29
    s.frames(10, 0.9f); // 30-39
    s.frames(14, 0.0f); // 40-53: one frame short of the overhang
    s.frames(1, 0.4f);  // 54: above the offset threshold, so the silence count restarts
    s.frames(40, 0.0f); // 55-94: closes on 69
    const auto run = [&](size_t chunk, std::vector<Decode>& calls) {
        StreamingConfig cfg;
        cfg.partial_interval_frames = 0;
        StreamingVadStt v([&](const std::vector<float>& a) {
            const float base = a[0] >= 0.89f ? 0.9f : 0.0f;
            calls.push_back({static_cast<size_t>(std::lround((a[0] - base) * 1e4f)), a.size() / Script::F});
            return std::string("text");
        }, Script::score, cfg);
        std::vector<SttEvent> ev;
        for (size_t i = 0; i < s.pcm.size(); i += chunk) {
            const auto e = v.push(s.pcm.data() + i, std::min(chunk, s.pcm.size() - i));
            ev.insert(ev.end(), e.begin(), e.end());
        }
        CHECK(!v.in_speech() && v.flush().empty());
        return ev;
    };
    for (size_t chunk : {size_t{1}, size_t{160}, size_t{512}, size_t{1000}, s.pcm.size()}) { // chunking must not matter
        std::vector<Decode> calls;
        const auto ev = run(chunk, calls);
        CHECK(ev.size() == 1 && calls.size() == 1);
        CHECK_MSG(calls[0].first == 23, "7 pre-roll frames before frame 30, got start " << calls[0].first);
        CHECK_MSG(calls[0].frames == 69 - 23 + 1, "15 quiet frames after frame 54, got " << calls[0].frames);
        CHECK(ev[0].type == "final" && ev[0].text == "text" && ev[0].rev == 1);
        CHECK(ev[0].t0_ms == 23 * 32 && ev[0].t1_ms == 70 * 32);
    }
}

TEST_CASE(streaming_rollover_flush_and_reset) {
    Script s;
    s.frames(3, 0.0f);
    s.frames(1000, 0.9f); // 32 s of speech
    std::vector<size_t> sizes;
    StreamingConfig cfg;
    cfg.partial_interval_frames = 0;
    StreamingVadStt v([&](const std::vector<float>& a) { sizes.push_back(a.size()); return std::string("x"); }, Script::score, cfg);
    auto ev = v.push(s.pcm);
    CHECK(ev.size() == 1 && sizes[0] == 28 * 16000 && ev[0].type == "final");
    CHECK(ev[0].t0_ms == 0 && ev[0].t1_ms == 28000 && v.in_speech());
    v.push(std::vector<float>(100, 0.9f)); // a partial frame must survive the flush
    const auto tail = v.flush();
    CHECK(tail.size() == 1 && sizes[1] == s.pcm.size() - 448000 + 100); // nothing lost, nothing repeated
    CHECK(tail[0].t0_ms == 28000 && tail[0].t1_ms == (s.pcm.size() + 100) / 16 && tail[0].rev == 2);
    CHECK(!v.in_speech() && v.flush().empty());

    // Speech that ends exactly at the rollover leaves only silence: no extra utterance.
    v.reset();
    sizes.clear();
    Script e;
    e.frames(875, 0.9f);
    e.frames(40, 0.0f);
    ev = v.push(e.pcm);
    CHECK(ev.size() == 1 && ev[0].rev == 1 && ev[0].t1_ms == 28000 && sizes.size() == 1 && !v.in_speech());

    // reset() drops buffered audio and restarts time.
    v.push(s.pcm.data(), 40 * Script::F + 7);
    CHECK(v.in_speech());
    v.reset();
    CHECK(!v.in_speech() && v.flush().empty());

    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_WITH(v.push(&nan, 1), "non-finite");
    CHECK_THROWS_WITH(v.push(nullptr, 3), "null");
    cfg.offset_prob = 0.9f;
    CHECK_THROWS_WITH(StreamingVadStt([](const std::vector<float>&) { return std::string(); }, Script::score, cfg), "configuration");
    CHECK_THROWS_WITH(StreamingVadStt([](const std::vector<float>&) { return std::string(); }, StreamingVadStt::ScoreFn{},
                                      StreamingConfig{}).push(std::vector<float>(512, 0.0f)), "not ready");
}

TEST_CASE(whisper_hypothesis_only_reuses_exact_right_padding) {
    detail::WhisperHypothesis hypothesis;
    std::vector<float> audio{0.7f};
    int calls = 0;
    bool fail = false;
    const auto decode = [&](const std::vector<float>&) {
        ++calls;
        if (fail) throw std::runtime_error("decode failed");
        return std::to_string(calls);
    };
    CHECK(hypothesis.recognize(audio, decode) == "1");
    CHECK(hypothesis.recognize(audio, decode) == "1"); // immediate flush
    audio.resize(777, 0.0f);
    CHECK(hypothesis.recognize(audio, decode) == "1");
    audio.push_back(-0.0f); // unlike padding, has the sign bit set
    CHECK(hypothesis.recognize(audio, decode) == "2");
    audio.push_back(std::numeric_limits<float>::denorm_min());
    audio.resize(1801, 0.0f);
    CHECK(hypothesis.recognize(audio, decode) == "3");
    audio.push_back(1.0f / 32768.0f);
    fail = true;
    CHECK_THROWS_WITH(hypothesis.recognize(audio, decode), "decode failed");
    fail = false;
    CHECK(hypothesis.recognize(audio, decode) == "5");
    hypothesis.clear();
    CHECK(hypothesis.recognize(audio, decode) == "6");
    CHECK(calls == 6);
}

TEST_CASE(streaming_empty_final_and_custom_callback_contract) {
    const std::vector<float> speech(2 * Script::F, 0.9f), silence(3 * Script::F, 0.0f);
    for (bool send_empty : {false, true}) {
        StreamingConfig cfg;
        cfg.partial_interval_frames = 0;
        cfg.overhang_frames = 3;
        cfg.emit_empty_final = send_empty;
        StreamingVadStt v([](const std::vector<float>&) { return std::string(); }, Script::score, cfg);
        CHECK(v.flush().empty());
        CHECK(v.push(speech).empty());
        const auto ev = v.push(silence);
        CHECK(ev.size() == (send_empty ? 1u : 0u));
        if (send_empty) {
            CHECK(ev[0].type == "final" && ev[0].text.empty() && ev[0].rev == 1);
            CHECK(ev[0].t0_ms == 0 && ev[0].t1_ms == 160);
        }
        CHECK(v.flush().empty());
        CHECK(v.push(silence).empty() && v.flush().empty());
    }
    StreamingConfig cfg;
    cfg.partial_interval_frames = 2;
    int calls = 0;
    StreamingVadStt custom([&](const std::vector<float>&) { return std::to_string(++calls); }, Script::score, cfg);
    const auto partial = custom.push(speech);
    CHECK(partial.size() == 1 && partial[0].text == "1");
    const auto final = custom.flush();
    CHECK(final.size() == 1 && final[0].text == "2" && calls == 2);
}

TEST_CASE(streaming_local_agreement) {
    const std::vector<std::string> hyps = {
        "the cat",             // nothing to agree with yet
        "the cat sat on",      // "the cat" agreed
        "the cat sat in a",    // "the cat sat"
        "a cat sat in a hat",  // contradicts the stable prefix: it must neither shrink nor change
        "a cat sat in a hat",  // still contradicts it
        "the cat sat in a hat",
        "the cat sat in a hat today", // "the cat sat in a hat"
        "the cat sat in a hat today.", // final of the first utterance
        "the dog", "the dog", // second utterance starts over
        "the dog",
    };
    size_t next = 0;
    StreamingConfig cfg;
    cfg.partial_interval_frames = 10;
    StreamingVadStt v([&](const std::vector<float>&) { return hyps.at(next++); }, Script::score, cfg);
    Script s;
    s.frames(58, 0.9f); // decodes at 10, 20, ... 70 frames, then closes at 73
    s.frames(15, 0.0f);
    s.frames(20, 0.9f);
    std::vector<SttEvent> ev = v.push(s.pcm);
    const auto rest = v.flush();
    ev.insert(ev.end(), rest.begin(), rest.end());
    CHECK_MSG(next == hyps.size(), "decoded " << next << " times");

    std::vector<std::string> stable;
    uint64_t rev = 0, t1 = 0;
    size_t finals = 0;
    std::string prefix;
    for (const auto& e : ev) {
        CHECK(e.rev == rev + 1 && e.t0_ms <= e.t1_ms && e.t1_ms >= t1);
        rev = e.rev;
        t1 = e.t1_ms;
        if (e.type == "stable") {
            CHECK_MSG(e.text.size() > prefix.size() && e.text.compare(0, prefix.size(), prefix) == 0, "stable prefix " << e.text);
            prefix = e.text;
            stable.push_back(e.text);
        } else if (e.type == "final") {
            ++finals;
            prefix.clear();
        } else {
            CHECK(e.type == "partial");
        }
    }
    CHECK(finals == 2);
    CHECK_MSG(stable == (std::vector<std::string>{"the cat", "the cat sat", "the cat sat in a hat", "the dog"}), stable.size());
    CHECK(ev.back().type == "final" && ev.back().text == "the dog");
}

TEST_CASE(streaming_speculative_silence_predecode_and_invalidation) {
    int calls = 0;
    StreamingConfig cfg;
    cfg.partial_interval_frames = 0;
    cfg.overhang_frames = 12;
    cfg.speculative_silence_frames = 4;
    StreamingVadStt v([&](const std::vector<float>&) { return "turn " + std::to_string(++calls); }, Script::score, cfg);

    Script loud, quiet;
    loud.frames(6, 0.9f);
    quiet.frames(4, 0.0f);
    CHECK(v.push(loud.pcm).empty() && calls == 0);
    const auto spec = v.push(quiet.pcm);
    CHECK(calls == 1 && v.in_speech());
    CHECK(spec.size() == 1 && spec[0].type == "partial" && spec[0].text == "turn 1");

    // A custom recognizer has no padding guarantee: the final decodes again (#780), and the rest of
    // the pause causes no further speculative decode.
    Script rest_quiet;
    rest_quiet.frames(8, 0.0f);
    const auto fin1 = v.push(rest_quiet.pcm);
    CHECK(calls == 2 && !v.in_speech());
    CHECK(fin1.size() == 1 && fin1[0].type == "final" && fin1[0].text == "turn 2");
    CHECK(fin1[0].t1_ms == 18 * 32);

    // Speech that resumes after a speculative decode allows one more in the next pause.
    CHECK(v.push(loud.pcm).empty() && calls == 2);
    CHECK(v.push(quiet.pcm).size() == 1 && calls == 3);
    Script one_loud, full_quiet;
    one_loud.frames(1, 0.9f);
    full_quiet.frames(12, 0.0f);
    CHECK(v.push(one_loud.pcm).empty() && calls == 3);
    const auto fin2 = v.push(full_quiet.pcm);
    CHECK(calls == 5 && !v.in_speech());
    CHECK(fin2.size() == 3 && fin2[0].type == "partial" && fin2[0].text == "turn 4" && fin2[1].type == "stable" &&
          fin2[2].type == "final" && fin2[2].text == "turn 5");
}

// #780. Six loud frames, four of exact +0 that trigger the speculative decode, then `tail`.
struct SpeculativeStream {
    static constexpr size_t F = Script::F;
    std::vector<std::vector<float>> decodes;
    size_t fail_on = 0; // 1-based recognizer call that throws
    StreamingVadStt v;

    static StreamingConfig config() {
        StreamingConfig c;
        c.partial_interval_frames = 0;
        c.overhang_frames = 12;
        c.speculative_silence_frames = 4;
        return c;
    }
    explicit SpeculativeStream(StreamingConfig cfg = config())
        : v([this](const std::vector<float>& a) {
                decodes.push_back(a);
                if (decodes.size() == fail_on) throw std::runtime_error("transcribe boom");
                return "n" + std::to_string(a.size());
            }, Script::score, cfg) {}
    SpeculativeStream(const SpeculativeStream&) = delete;

    static std::vector<float> head(size_t loud = 6) {
        std::vector<float> x(loud * F, 0.9f);
        x.resize((loud + 4) * F, 0.0f);
        return x;
    }
    static std::vector<float> join(std::vector<float> a, const std::vector<float>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }
    // The next utterance must be decoded from its own audio only.
    void check_clean() {
        const size_t n = decodes.size();
        fail_on = 0;
        CHECK(!v.in_speech() && v.push({}).empty() && v.flush().empty() && decodes.size() == n);
        const std::vector<float> next(3 * F, 0.95f);
        CHECK(v.push(next).empty());
        const auto ev = v.flush();
        CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].text == "n" + std::to_string(next.size()));
        CHECK(decodes.size() == n + 1 && same_bits(decodes.back(), next));
    }
    static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    }
};

TEST_CASE(streaming_780_custom_final_always_decodes_the_complete_input) {
    using S = SpeculativeStream;
    for (float tail_value : {0.0f, -0.0f, std::numeric_limits<float>::denorm_min(), 0.1f}) {
        S s;
        const auto spec = s.v.push(S::head());
        CHECK(spec.size() == 1 && spec[0].type == "partial" && spec[0].text == "n" + std::to_string(10 * S::F));
        const std::vector<float> tail(8 * S::F, tail_value);
        const auto ev = s.v.push(tail);
        CHECK_MSG(s.decodes.size() == 2 && S::same_bits(s.decodes[1], S::join(S::head(), tail)), "tail " << tail_value);
        CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].text == "n" + std::to_string(18 * S::F) && ev[0].t1_ms == 18 * 32);
        s.check_clean();
    }
}

TEST_CASE(streaming_780_whisper_hypothesis_reuses_only_positive_zero) {
    using S = SpeculativeStream;
    const auto run = [](const std::vector<float>& tail) {
        detail::WhisperHypothesis h;
        std::vector<std::vector<float>> decodes;
        const auto decode = [&](const std::vector<float>& a) {
            decodes.push_back(a);
            return "n" + std::to_string(a.size());
        };
        const std::vector<float> audio = S::join(S::head(), tail);
        CHECK(h.recognize(S::head(), decode) == "n" + std::to_string(S::head().size()));
        const std::string text = h.recognize(audio, decode);
        CHECK(text == "n" + std::to_string(decodes.back().size()));
        CHECK(decodes.size() == 1 || S::same_bits(decodes.back(), audio));
        return decodes.size();
    };
    std::vector<float> tail(8 * S::F, 0.0f);
    CHECK(run(tail) == 1);
    tail.back() = std::bit_cast<float>(0x80000000u);
    CHECK(run(tail) == 2);
    tail.back() = std::numeric_limits<float>::denorm_min();
    CHECK(run(tail) == 2);
    CHECK(run(std::vector<float>(8 * S::F, 0.1f)) == 2);
}

TEST_CASE(streaming_780_resume_flush_reset_and_rollover) {
    using S = SpeculativeStream;
    const std::vector<float> loud(2 * S::F, 0.9f), quiet(12 * S::F, 0.0f), tail(100, 0.05f);
    {   // resumed speech: one speculative decode per pause, and the final has all of it
        S s;
        CHECK(s.v.push(S::head()).size() == 1 && s.v.push(loud).empty() && s.decodes.size() == 1);
        const auto ev = s.v.push(quiet);
        CHECK(s.decodes.size() == 3 && !ev.empty() && ev.back().type == "final");
        CHECK(S::same_bits(s.decodes.back(), S::join(S::join(S::head(), loud), quiet)));
        s.check_clean();
    }
    {   // flush with a tail short of a frame
        S s;
        CHECK(s.v.push(S::head()).size() == 1 && s.v.push(tail).empty());
        const auto ev = s.v.flush();
        CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].text == "n" + std::to_string(10 * S::F + 100));
        CHECK(s.decodes.size() == 2 && S::same_bits(s.decodes.back(), S::join(S::head(), tail)));
        s.check_clean();
    }
    {   // reset drops the speculative decode with its audio
        S s;
        CHECK(s.v.push(S::head()).size() == 1);
        s.v.reset();
        CHECK(s.v.flush().empty() && s.decodes.size() == 1);
        s.check_clean();
    }
    {   // rollover between the speculative decode and the end of the pause
        StreamingConfig cfg = S::config();
        cfg.max_utterance_samples = 14 * S::F;
        S s(cfg);
        CHECK(s.v.push(S::head()).size() == 1);
        const std::vector<float> rest(4 * S::F, 0.05f);
        const auto ev = s.v.push(rest);
        CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].text == "n" + std::to_string(14 * S::F));
        CHECK(s.decodes.size() == 2 && S::same_bits(s.decodes.back(), S::join(S::head(), rest)) && s.v.in_speech());
        CHECK(s.v.push(quiet).empty() && s.decodes.size() == 2);
        s.check_clean();
    }
}

TEST_CASE(streaming_780_recognizer_errors_never_deliver_a_stale_final) {
    using S = SpeculativeStream;
    const std::vector<float> quiet(8 * S::F, 0.0f);
    {   // the speculative decode fails: the utterance stays open and its final is decoded afresh
        S s;
        s.fail_on = 1;
        CHECK_THROWS_WITH(s.v.push(S::head()), "transcribe boom");
        CHECK(s.v.in_speech());
        const auto ev = s.v.push(quiet);
        CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].text == "n" + std::to_string(18 * S::F));
        CHECK(s.decodes.size() == 2 && S::same_bits(s.decodes.back(), S::join(S::head(), quiet)));
        s.check_clean();
    }
    for (int how = 0; how < 3; ++how) { // the final decode fails at the overhang, in flush() or at a rollover
        StreamingConfig cfg = S::config();
        if (how == 2) cfg.max_utterance_samples = 14 * S::F;
        S s(cfg);
        CHECK(s.v.push(S::head()).size() == 1);
        s.fail_on = 2;
        if (how == 0) CHECK_THROWS_WITH(s.v.push(quiet), "transcribe boom");
        if (how == 1) CHECK_THROWS_WITH(s.v.flush(), "transcribe boom");
        if (how == 2) {
            CHECK_THROWS_WITH(s.v.push(quiet.data(), 4 * S::F), "transcribe boom");
            CHECK(s.v.in_speech() && s.v.flush().empty()); // the failed audio is gone
        }
        CHECK(s.decodes.size() == 2);
        s.check_clean();
    }
}

TEST_CASE(streaming_rollover_silence_and_config_guards) {
    // Audit P1-5 repro: partial_interval_frames=5, rollover at 28 s, then 15 quiet frames.
    // The recognizer always returns non-empty text, so any silence-only partial decode emits an event.
    StreamingConfig cfg;
    cfg.partial_interval_frames = 5;
    StreamingVadStt v([](const std::vector<float>&) { return std::string("alpha beta"); }, Script::score, cfg);
    Script loud;
    loud.frames(900, 0.9f);
    std::vector<SttEvent> ev;
    bool saw_rollover = false;
    for (size_t f = 0; f < 900; ++f) {
        auto e = v.push(loud.pcm.data() + f * Script::F, Script::F);
        const bool has_final = std::any_of(e.begin(), e.end(), [](const SttEvent& x) { return x.type == "final"; });
        ev.insert(ev.end(), e.begin(), e.end());
        if (has_final) {
            saw_rollover = true;
            break;
        }
    }
    CHECK(saw_rollover && !ev.empty() && v.in_speech());
    Script quiet;
    quiet.frames(15, 0.0f);
    const auto tail = v.push(quiet.pcm);
    CHECK_MSG(tail.empty(), "orphaned events after rollover: " << tail.size());
    CHECK(v.flush().empty() && !v.in_speech());

    // Subtraction-based config validation cannot be bypassed by size_t wrap.
    StreamingConfig bad;
    bad.pre_roll_frames = std::numeric_limits<size_t>::max();
    CHECK_THROWS_WITH(StreamingVadStt([](const std::vector<float>&) { return std::string(); }, Script::score, bad),
                      "configuration");
    bad.pre_roll_frames = std::numeric_limits<size_t>::max() - 1;
    bad.onset_frames = 4;
    CHECK_THROWS_WITH(StreamingVadStt([](const std::vector<float>&) { return std::string(); }, Script::score, bad),
                      "configuration");
}

TEST_CASE(streaming_scorer_and_transcribe_exception_safety) {
    StreamingConfig cfg;
    cfg.partial_interval_frames = 0;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (float bad : {nan, inf, -inf, 1.25f, -0.25f}) {
        StreamingVadStt v_bad([](const std::vector<float>&) { return std::string("x"); },
                              [bad](const float*, size_t) { return bad; }, cfg);
        bool got_runtime_error = false;
        try {
            (void)v_bad.push(std::vector<float>(512, 0.1f));
        } catch (const std::runtime_error&) {
            got_runtime_error = true;
        }
        CHECK_MSG(got_runtime_error, "expected std::runtime_error for VAD score " << bad);
    }

    // A scorer error must not lose the pending frame: flush() retries the same frame.
    int score_calls = 0;
    StreamingVadStt flaky([](const std::vector<float>&) { return std::string("retried"); },
                          [&](const float*, size_t) -> float {
                              if (++score_calls == 1) throw std::runtime_error("scorer boom");
                              return 0.9f;
                          }, cfg);
    bool push_threw = false;
    try {
        (void)flaky.push(std::vector<float>(512, 0.5f));
    } catch (const std::runtime_error&) {
        push_threw = true;
    }
    CHECK(push_threw && score_calls == 1);
    (void)flaky.flush();
    CHECK(score_calls == 2);

    // A recognizer error in flush() still resets utterance and VAD state.
    bool fail_transcribe = true;
    StreamingVadStt ft([&](const std::vector<float>&) -> std::string {
        if (fail_transcribe) throw std::runtime_error("transcribe boom");
        return std::string("clean");
    }, Script::score, cfg);
    Script s;
    s.frames(5, 0.9f);
    (void)ft.push(s.pcm);
    CHECK(ft.in_speech());
    bool flush_threw = false;
    try {
        (void)ft.flush();
    } catch (const std::runtime_error&) {
        flush_threw = true;
    }
    CHECK(flush_threw && !ft.in_speech());
    fail_transcribe = false;
    CHECK(ft.flush().empty()); // no leftover audio re-decoded

    Script s2;
    s2.frames(6, 0.9f);
    (void)ft.push(s2.pcm);
    const auto ev = ft.flush();
    CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].text == "clean");
    CHECK(ev[0].t1_ms > ev[0].t0_ms);
}

TEST_CASE(streaming_flush_and_rollover_exception_safety) {
    // 1. Scorer exception in flush() with an open utterance and a partial tail must keep both
    // intact; a retry produces the exact same decode and event times as a clean control stream.
    StreamingConfig cfg;
    cfg.partial_interval_frames = 0;
    bool fail_score = false;
    std::vector<size_t> flaky_sizes, ctrl_sizes;
    StreamingVadStt flaky(
        [&](const std::vector<float>& a) { flaky_sizes.push_back(a.size()); return std::string("ok"); },
        [&](const float* p, size_t n) -> float {
            if (fail_score) throw std::runtime_error("scorer boom");
            return Script::score(p, n);
        }, cfg);
    StreamingVadStt ctrl(
        [&](const std::vector<float>& a) { ctrl_sizes.push_back(a.size()); return std::string("ok"); },
        Script::score, cfg);
    Script s;
    s.frames(20, 0.9f);
    const std::vector<float> tail(200, 0.5f);
    (void)flaky.push(s.pcm);
    (void)flaky.push(tail);
    (void)ctrl.push(s.pcm);
    (void)ctrl.push(tail);
    CHECK(flaky.in_speech());
    fail_score = true;
    bool flush_score_threw = false;
    try { (void)flaky.flush(); } catch (const std::runtime_error&) { flush_score_threw = true; }
    CHECK(flush_score_threw && flaky.in_speech()); // utterance was NOT discarded
    fail_score = false;
    const auto ev_retry = flaky.flush();
    const auto ev_ctrl = ctrl.flush();
    CHECK(!flaky.in_speech() && ev_retry.size() == 1 && ev_ctrl.size() == 1);
    CHECK_MSG(flaky_sizes == ctrl_sizes && ev_retry[0].t0_ms == ev_ctrl[0].t0_ms &&
                  ev_retry[0].t1_ms == ev_ctrl[0].t1_ms && ev_retry[0].text == ev_ctrl[0].text,
              "retried flush lost speech: " << flaky_sizes.size() << " vs " << ctrl_sizes.size());

    // 2. Overhang finalize() recognizer exception: end_utterance() still runs via RAII guard.
    StreamingConfig ocfg = cfg;
    ocfg.overhang_frames = 3;
    bool fail_transcribe = true;
    std::vector<size_t> osizes;
    StreamingVadStt ov([&](const std::vector<float>& a) -> std::string {
        if (fail_transcribe) throw std::runtime_error("transcribe boom");
        osizes.push_back(a.size());
        return std::string("ok");
    }, Script::score, ocfg);
    Script os;
    os.frames(12, 0.9f);
    (void)ov.push(os.pcm);
    CHECK(ov.in_speech());
    Script quiet;
    quiet.frames(3, 0.0f);
    bool overhang_threw = false;
    try { (void)ov.push(quiet.pcm); } catch (const std::runtime_error&) { overhang_threw = true; }
    CHECK(overhang_threw && !ov.in_speech()); // closed by guard despite the throw
    fail_transcribe = false;
    osizes.clear();
    Script next;
    next.frames(10, 0.9f);
    (void)ov.push(next.pcm);
    const auto oev = ov.flush();
    CHECK_MSG(osizes == (std::vector<size_t>{10 * Script::F}) && oev.size() == 1 && oev[0].type == "final",
              "overhang throw merged utterances: decoded " << osizes.size() << " utterances");

    // 3. Rollover finalize() recognizer exception: clear_audio() still runs via RAII guard,
    // so later frames cannot exceed max_utterance_samples or merge with the failed utterance.
    StreamingConfig rcfg = cfg;
    rcfg.max_utterance_samples = 16 * Script::F;
    fail_transcribe = true;
    std::vector<size_t> rsizes;
    StreamingVadStt rv([&](const std::vector<float>& a) -> std::string {
        if (fail_transcribe) throw std::runtime_error("transcribe boom");
        rsizes.push_back(a.size());
        return std::string("ok");
    }, Script::score, rcfg);
    Script rl;
    rl.frames(60, 0.9f);
    bool rollover_threw = false;
    size_t consumed_frames = 0;
    for (; consumed_frames < 60; ++consumed_frames) {
        try {
            (void)rv.push(rl.pcm.data() + consumed_frames * Script::F, Script::F);
        } catch (const std::runtime_error&) {
            rollover_threw = true;
            ++consumed_frames; // this frame was already appended to audio_ and counted
            break;
        }
    }
    CHECK(rollover_threw && rv.in_speech());
    fail_transcribe = false;
    rsizes.clear();
    Script post;
    post.frames(10, 0.9f);
    (void)rv.push(post.pcm);
    const auto rev_ev = rv.flush();
    for (size_t sz : rsizes) CHECK(sz > 0 && sz <= rcfg.max_utterance_samples);
    CHECK_MSG(rsizes == (std::vector<size_t>{10 * Script::F}) && rev_ev.size() == 1,
              "rollover throw left stale audio: sizes " << rsizes.size() << " count " << rev_ev.size());
    CHECK(consumed_frames > 0 && rev_ev[0].t1_ms > rev_ev[0].t0_ms);
}

// A stream whose scorer fails on chosen calls. It logs every accepted frame and every decode.
struct FlakyStream {
    static constexpr size_t F = StreamingVadStt::kFrame;
    std::vector<size_t> fail_on;  // 1-based scorer calls that throw
    std::vector<float> accepted;  // first sample of each frame scored successfully
    std::vector<std::vector<float>> decodes;
    std::vector<SttEvent> events; // everything delivered
    size_t score_calls = 0;
    bool fail_transcribe = false;
    StreamingVadStt v;

    static StreamingConfig config() {
        StreamingConfig c;
        c.onset_frames = 1;
        c.partial_interval_frames = 1; // every accepted speech frame yields events
        return c;
    }
    explicit FlakyStream(std::vector<size_t> fail, StreamingConfig cfg = config())
        : fail_on(std::move(fail)),
          v([this](const std::vector<float>& a) {
                decodes.push_back(a);
                if (fail_transcribe) throw std::runtime_error("transcribe boom");
                return "n" + std::to_string(a.size());
            },
            [this](const float* p, size_t n) -> float {
                ++score_calls;
                if (std::find(fail_on.begin(), fail_on.end(), score_calls) != fail_on.end()) throw std::runtime_error("scorer boom");
                accepted.push_back(p[0]);
                return Script::score(p, n);
            }, cfg) {}
    FlakyStream(const FlakyStream&) = delete;

    // Runs one call; returns its error text, or "" after collecting its events.
    std::string call(const std::function<std::vector<SttEvent>()>& f) {
        try {
            const auto e = f();
            events.insert(events.end(), e.begin(), e.end());
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    }
    std::string push(const std::vector<float>& pcm) { return call([&] { return v.push(pcm); }); }
    std::string flush() { return call([&] { return v.flush(); }); }
};

bool same_events(const std::vector<SttEvent>& a, const std::vector<SttEvent>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const SttEvent& x, const SttEvent& y) {
        return x.type == y.type && x.text == y.text && x.rev == y.rev && x.t0_ms == y.t0_ms && x.t1_ms == y.t1_ms;
    });
}
std::vector<float> slice(const std::vector<float>& v, size_t begin, size_t end) {
    return {v.begin() + static_cast<std::ptrdiff_t>(begin), v.begin() + static_cast<std::ptrdiff_t>(end)};
}

TEST_CASE(streaming_multi_frame_push_survives_scorer_failure) {
    constexpr size_t F = Script::F;
    Script s;
    s.frames(4, 0.9f);
    const std::vector<float> three = slice(s.pcm, 0, 3 * F), fourth = slice(s.pcm, 3 * F, 4 * F);
    const std::vector<float> marks = {s.pcm[0], s.pcm[F], s.pcm[2 * F], s.pcm[3 * F]};

    // Control: no failure.
    FlakyStream ctrl({});
    CHECK(three.size() == 1536 && ctrl.push(three).empty());
    CHECK(ctrl.score_calls == 3 && ctrl.events.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
        const SttEvent& e = ctrl.events[i];
        CHECK(e.type == "partial" && e.rev == i + 1 && e.t0_ms == 0 && e.t1_ms == 32 * (i + 1));
    }
    CHECK(ctrl.push(fourth).empty() && ctrl.flush().empty());
    CHECK(ctrl.events.size() == 5 && ctrl.events.back().type == "final" && ctrl.events.back().rev == 5);
    CHECK(ctrl.events.back().t1_ms == 128 && ctrl.decodes.back() == s.pcm && ctrl.accepted == marks);

    // Failure on frame 1, 2 or 3, once or twice in a row; recovery by a push with or without new
    // input. The delivered events and decoded audio must equal the control exactly.
    for (size_t k = 1; k <= 3; ++k) {
        for (size_t failures : {size_t{1}, size_t{2}}) {
            for (bool empty_retry : {false, true}) {
                std::vector<size_t> fail;
                for (size_t i = 0; i < failures; ++i) fail.push_back(k + i);
                FlakyStream f(fail);
                CHECK(f.push(three) == "scorer boom" && f.events.empty() && f.accepted.size() == k - 1);
                if (failures == 2) CHECK(f.push({}) == "scorer boom" && f.accepted.size() == k - 1);
                if (empty_retry) CHECK(f.push({}).empty() && f.events.size() == 3);
                CHECK(f.push(fourth).empty() && f.events.size() == 4);
                CHECK(f.flush().empty());
                CHECK_MSG(same_events(f.events, ctrl.events) && f.decodes == ctrl.decodes && f.accepted == marks,
                          "fail on frame " << k << " x" << failures << ": " << f.events.size() << " events");
                CHECK(f.score_calls == 4 + failures && !f.v.in_speech() && f.v.flush().empty());
            }
        }
    }

    // Input that arrives while the scorer still fails joins the queue in order.
    FlakyStream q({2, 3});
    CHECK(q.push(three) == "scorer boom" && q.push(fourth) == "scorer boom" && q.push({}).empty() && q.flush().empty());
    CHECK(same_events(q.events, ctrl.events) && q.decodes == ctrl.decodes && q.accepted == marks);

    // Unaligned input: 100 samples already pending, and a tail short of a frame.
    FlakyStream u({2});
    CHECK(u.push(slice(s.pcm, 0, 100)).empty() && u.push(slice(s.pcm, 100, 3 * F + 7)) == "scorer boom");
    CHECK(u.push(slice(s.pcm, 3 * F + 7, 4 * F)).empty() && u.flush().empty());
    CHECK(same_events(u.events, ctrl.events) && u.decodes == ctrl.decodes);
}

TEST_CASE(streaming_multi_frame_recovery_by_flush) {
    constexpr size_t F = Script::F;
    Script s;
    s.frames(3, 0.9f);
    for (size_t k = 1; k <= 3; ++k) {
        for (size_t tail : {size_t{0}, size_t{200}}) {
            FlakyStream f({k, k + 1});
            std::vector<float> in = s.pcm;
            in.insert(in.end(), tail, 0.9f);
            CHECK(f.push(in) == "scorer boom" && f.flush() == "scorer boom" && f.accepted.size() == k - 1);
            CHECK(f.v.in_speech() == (k > 1) && f.flush().empty());
            // Partials of the frames before the failure, then the final: flush() decodes only once.
            CHECK_MSG(f.events.size() == k && f.decodes.size() == k, f.events.size() << " events, fail on frame " << k);
            for (size_t i = 0; i < k; ++i) CHECK(f.events[i].rev == i + 1 && f.events[i].type == (i + 1 == k ? "final" : "partial"));
            CHECK(f.events.back().t0_ms == 0 && f.events.back().t1_ms == in.size() / 16 && f.decodes.back() == in);
            CHECK(!f.v.in_speech() && f.v.flush().empty());
        }
    }

    // reset() drops queued input and undelivered events, and restarts time and rev.
    FlakyStream r({2});
    CHECK(r.push(s.pcm) == "scorer boom");
    r.v.reset();
    CHECK(r.v.flush().empty() && r.score_calls == 2);
    CHECK(r.push(slice(s.pcm, 0, F)).empty() && r.events.size() == 1 && r.events[0].rev == 1 && r.events[0].t1_ms == 32);
}

TEST_CASE(streaming_recovery_crosses_overhang_and_rollover) {
    constexpr size_t F = Script::F;
    StreamingConfig cfg = FlakyStream::config();
    cfg.pre_roll_frames = 1;
    cfg.overhang_frames = 2;
    cfg.max_utterance_samples = 6 * F;
    cfg.partial_interval_frames = 2;
    Script s;
    s.frames(2, 0.0f);
    s.frames(9, 0.9f); // rolls over
    s.frames(3, 0.0f); // closes
    s.frames(3, 0.9f);
    FlakyStream ctrl({}, cfg);
    CHECK(ctrl.push(s.pcm).empty() && ctrl.flush().empty());
    CHECK(std::count_if(ctrl.events.begin(), ctrl.events.end(), [](const SttEvent& e) { return e.type == "final"; }) == 3);
    for (size_t k = 1; k <= s.pcm.size() / F; ++k) {
        FlakyStream f({k}, cfg);
        CHECK(f.push(s.pcm) == "scorer boom" && f.push({}).empty() && f.flush().empty());
        CHECK_MSG(same_events(f.events, ctrl.events) && f.decodes == ctrl.decodes && f.accepted == ctrl.accepted,
                  "fail on frame " << k);
    }
}

TEST_CASE(streaming_recognizer_errors_are_not_retried) {
    constexpr size_t F = Script::F;
    Script s;
    s.frames(4, 0.9f);

    // Without a scorer failure the failed decode is not repeated and nothing is queued.
    FlakyStream plain({});
    plain.fail_transcribe = true;
    CHECK(plain.push(slice(s.pcm, 0, 3 * F)) == "transcribe boom" && plain.decodes.size() == 1);
    plain.fail_transcribe = false;
    CHECK(plain.push({}).empty() && plain.decodes.size() == 1 && plain.score_calls == 1 && plain.events.empty());

    // While queued input is being recovered, a recognizer error consumes only its own frame.
    // Later queued frames, the new input and the undelivered event all survive.
    FlakyStream f({2});
    CHECK(f.push(slice(s.pcm, 0, 3 * F)) == "scorer boom");
    f.fail_transcribe = true;
    CHECK(f.push(slice(s.pcm, 3 * F, 4 * F)) == "transcribe boom" && f.accepted.size() == 2); // frame 2
    CHECK(f.push({}) == "transcribe boom" && f.accepted.size() == 3);                         // frame 3
    f.fail_transcribe = false;
    CHECK(f.push({}).empty() && f.accepted.size() == 4 && f.decodes.size() == 4);
    CHECK(f.events.size() == 2 && f.events[0].rev == 1 && f.events[0].t1_ms == 32);
    CHECK(f.events[1].rev == 2 && f.events[1].t1_ms == 128 && f.decodes.back() == s.pcm);

    // The same holds when the error hits the last queued frame.
    FlakyStream last({1});
    CHECK(last.push(slice(s.pcm, 0, F)) == "scorer boom");
    last.fail_transcribe = true;
    CHECK(last.push(slice(s.pcm, F, 3 * F)) == "transcribe boom" && last.accepted.size() == 1);
    last.fail_transcribe = false;
    CHECK(last.push({}).empty() && last.accepted.size() == 3 && last.decodes.back() == slice(s.pcm, 0, 3 * F));
}

TEST_CASE(streaming_backlog_is_bounded) {
    constexpr size_t F = Script::F, kCap = StreamingVadStt::kMaxBacklog;
    StreamingConfig cfg = FlakyStream::config();
    cfg.partial_interval_frames = 0;
    const auto accepted_by = [](FlakyStream& f, const std::vector<float>& in) {
        try {
            (void)f.v.push(in);
        } catch (const StreamBackpressure& e) {
            bool nested = false;
            try { std::rethrow_if_nested(e); } catch (const std::runtime_error& c) { nested = std::string(c.what()) == "scorer boom"; }
            CHECK(nested && std::string(e.what()).find("backlog is full") != std::string::npos);
            return e.accepted;
        }
        throw std::runtime_error("expected StreamBackpressure");
    };
    Script s;
    s.frames(kCap / F + 4, 0.9f);

    // A longer push is fine as long as nothing fails.
    FlakyStream ctrl({}, cfg);
    CHECK(s.pcm.size() > kCap + 2 * F && ctrl.push(s.pcm).empty() && ctrl.flush().empty());

    // One sample over the cap: the rest is handed back and resubmitting it loses nothing.
    FlakyStream over({2}, cfg);
    const std::vector<float> in = slice(s.pcm, 0, 2 * F + kCap + 1);
    CHECK(accepted_by(over, in) == 2 * F);
    CHECK(over.push(slice(s.pcm, 2 * F, s.pcm.size())).empty() && over.flush().empty());
    CHECK(same_events(over.events, ctrl.events) && over.decodes == ctrl.decodes && over.accepted == ctrl.accepted);

    // Exactly the cap is queued. Further input is refused while the scorer fails, but every
    // refused push still retries, so the stream recovers by itself.
    FlakyStream full({2, 3}, cfg);
    CHECK(full.push(slice(s.pcm, 0, 2 * F + kCap)) == "scorer boom");
    const std::vector<float> rest = slice(s.pcm, 2 * F + kCap, s.pcm.size());
    CHECK(accepted_by(full, rest) == 0);
    CHECK(full.push(rest).empty() && full.flush().empty());
    CHECK(same_events(full.events, ctrl.events) && full.decodes == ctrl.decodes && full.accepted == ctrl.accepted);

    // A scorer that fails every other call never lets a push succeed. Undelivered events are then
    // handed over at the limit instead of growing without end, and none is lost or repeated.
    std::vector<size_t> odd;
    for (size_t i = 1; i < 6000; i += 2) odd.push_back(i);
    FlakyStream alt(odd);
    size_t throws = 0, frames = 0;
    for (; alt.events.empty() && frames < 2000; ++frames) throws += !alt.push(std::vector<float>(F, 0.9f)).empty();
    CHECK_MSG(throws + 1 == frames && alt.events.size() >= StreamingVadStt::kMaxReadyEvents &&
                  alt.events.size() < StreamingVadStt::kMaxReadyEvents + 4, alt.events.size() << " events, " << frames << " frames");
    alt.fail_on.clear();
    CHECK(alt.flush().empty() && alt.accepted.size() == frames && alt.events.back().t1_ms == 32 * frames);
    for (size_t i = 0; i < alt.events.size(); ++i) CHECK(alt.events[i].rev == i + 1);
}

// Input that does not fit in the queue must not get past the kMaxReadyEvents limit.
TEST_CASE(streaming_ready_events_are_bounded_when_input_does_not_fit) {
    constexpr size_t F = Script::F, kCap = StreamingVadStt::kMaxBacklog, kMaxReady = StreamingVadStt::kMaxReadyEvents;
    StreamingConfig cfg = FlakyStream::config(); // one event per speech frame
    cfg.pre_roll_frames = 1;
    cfg.max_utterance_samples = 8 * F; // short utterances keep the logged decodes small
    const auto refused = [](FlakyStream& f, const std::vector<float>& in) {
        const size_t calls = f.score_calls, decodes = f.decodes.size();
        try {
            (void)f.v.push(in);
        } catch (const StreamBackpressure& e) {
            bool nested = false;
            try { std::rethrow_if_nested(e); } catch (...) { nested = true; }
            // Nothing was scored or decoded, so no event was added.
            return e.accepted == 0 && !nested && f.score_calls == calls && f.decodes.size() == decodes;
        }
        return false;
    };
    const auto in_order = [](const std::vector<SttEvent>& ev) {
        for (size_t i = 0; i < ev.size(); ++i) if (ev[i].rev != i + 1) return false;
        return true;
    };

    // (a) Every push is longer than the queue and fails on its last frame.
    const size_t per_push = kCap / F + 1;
    const std::vector<float> longer(per_push * F, 0.9f);
    CHECK(longer.size() > kCap);
    FlakyStream a({per_push, 2 * per_push}, cfg); // the second push retries the first one's last frame
    size_t failed = 0;
    while (failed < 10 && a.push(longer) == "scorer boom") {
        ++failed;
        a.fail_on = {a.score_calls + per_push + 1};
    }
    CHECK_MSG(failed == 2, failed << " pushes were scored");
    for (int i = 0; i < 3; ++i) CHECK(refused(a, longer));
    const size_t a_calls = a.score_calls;
    CHECK(a.events.empty() && a.v.push(nullptr, 0).size() >= kMaxReady && a.score_calls == a_calls);
    // The limit is lifted and the kept frame is still there.
    a.fail_on.clear();
    CHECK(a.push({}).empty() && a.score_calls == a_calls + 1 && a.accepted.size() == 2 * per_push);
    CHECK(a.push(longer).empty() && a.flush().empty() && a.accepted.size() == 3 * per_push);

    // (b) The queue is full and every push scores one frame, then fails on the next.
    std::vector<size_t> odd;
    for (size_t i = 1; i < 6000; i += 2) odd.push_back(i);
    FlakyStream b(odd, cfg);
    CHECK(b.push(std::vector<float>(F + kCap, 0.9f)) == "scorer boom" && b.accepted.empty());
    const std::vector<float> frame(F, 0.9f);
    size_t pushed = 0;
    while (pushed < 2 * kMaxReady && b.push(frame) == "scorer boom") ++pushed;
    CHECK_MSG(pushed >= kMaxReady / 2 && pushed <= kMaxReady && b.accepted.size() == pushed, pushed << " pushes were scored");
    for (int i = 0; i < 3; ++i) CHECK(refused(b, frame));
    const size_t b_calls = b.score_calls;
    CHECK(b.push({}).empty() && b.score_calls == b_calls);
    CHECK_MSG(b.events.size() >= kMaxReady && b.events.size() < kMaxReady + 4 && in_order(b.events), b.events.size() << " events");
    // Refused input was not queued; everything else is delivered once, in order.
    b.fail_on.clear();
    CHECK(b.push({}).empty() && b.flush().empty() && in_order(b.events));
    CHECK_MSG(b.events.back().t1_ms == (F + kCap + pushed * F) / 16, b.events.back().t1_ms << " ms");
}

// A full-size-window multilingual checkpoint small enough to run in milliseconds, with weights set by
// hand. Embeddings are one-hot, the encoder is zero, and self-attention averages what was fed so far.
// Language and task tokens also carry one text token each, so the output spells out the prompt:
// "langfr transcribed". A script instead forces the given tokens through the position embeddings.
struct ScriptedWhisper {
    static constexpr int kEot = 24, kSot = 25, kEn = 26, kFr = 27, kDe = 28, kHaw = 29, kTranslate = 30,
                         kTranscribe = 31, kNoSpeech = 32, kNoTimestamps = 33;
    static constexpr size_t kDim = 36, kPositions = 60, kVocabSize = 34 + 1501;

    int detected = kFr;        // most likely token after <|startoftranscript|>
    float no_speech = 0.0f;    // strength of <|nospeech|> there; `detected` has 10
    bool confident = true;     // false: the scripted tokens barely beat every other text token
    std::vector<int> script;   // tokens to emit; empty = echo the prompt
    size_t n_mels = 80;

    void write(const std::string& dir) const {
        std::map<std::string, std::pair<std::vector<size_t>, std::vector<float>>> t;
        const auto zeros = [&](const std::string& name, std::vector<size_t> shape) -> std::vector<float>& {
            size_t n = 1;
            for (size_t d : shape) n *= d;
            auto& e = t[name];
            e = {std::move(shape), std::vector<float>(n, 0.0f)};
            return e.second;
        };
        const auto norm = [&](const std::string& p, float scale) {
            for (float& v : zeros(p + ".weight", {kDim})) v = scale;
            zeros(p + ".bias", {kDim});
        };
        const auto identity = [&](const std::string& name) {
            for (size_t i = 0; i < kDim; ++i) t.at(name).second[i * kDim + i] = 1.0f;
        };
        zeros("model.encoder.conv1.weight", {kDim, n_mels, 3});
        zeros("model.encoder.conv1.bias", {kDim});
        zeros("model.encoder.conv2.weight", {kDim, kDim, 3});
        zeros("model.encoder.conv2.bias", {kDim});
        zeros("model.encoder.embed_positions.weight", {1500, kDim});
        norm("model.encoder.layer_norm", 1.0f);
        norm("model.decoder.layer_norm", 12.0f);
        for (const std::string side : {"encoder", "decoder"}) {
            const std::string p = "model." + side + ".layers.0.";
            for (const std::string attn : {"self_attn", "encoder_attn"}) {
                if (side == "encoder" && attn == "encoder_attn") continue;
                for (const std::string proj : {"q_proj", "k_proj", "v_proj", "out_proj"}) {
                    zeros(p + attn + "." + proj + ".weight", {kDim, kDim});
                    if (proj != "k_proj") zeros(p + attn + "." + proj + ".bias", {kDim});
                }
                norm(p + attn + "_layer_norm", 1.0f);
            }
            zeros(p + "fc1.weight", {8, kDim});
            zeros(p + "fc1.bias", {8});
            zeros(p + "fc2.weight", {kDim, 8});
            zeros(p + "fc2.bias", {kDim});
            norm(p + "final_layer_norm", 1.0f);
        }
        identity("model.decoder.layers.0.self_attn.v_proj.weight");
        identity("model.decoder.layers.0.self_attn.out_proj.weight");

        auto& embed = zeros("model.decoder.embed_tokens.weight", {kVocabSize, kDim});
        for (size_t i = 0; i < 34; ++i) embed[i * kDim + i] = 1.0f;
        for (int l = 0; l < 4; ++l) embed[static_cast<size_t>(kEn + l) * kDim + static_cast<size_t>(l)] = 1.5f;
        embed[static_cast<size_t>(kTranslate) * kDim + 4] = embed[static_cast<size_t>(kTranscribe) * kDim + 5] = 1.0f;

        auto& pos = zeros("model.decoder.embed_positions.weight", {kPositions, kDim});
        const auto at = [&](size_t p, int c) -> float& { return pos[p * kDim + static_cast<size_t>(c)]; };
        at(0, detected) = 10.0f;
        at(0, kNoSpeech) = no_speech;
        // The first generated token is scored at position 3, after the four prompt tokens.
        if (script.empty()) {
            for (int l = 0; l < 4; ++l) at(4, l) = -40.0f; // the language was said, now the task
            at(5, kEot) = 40.0f;
        }
        for (size_t i = 0; i < script.size(); ++i) {
            if (!confident) for (int c = 0; c < kEot; ++c) at(3 + i, c) = 37.0f;
            at(3 + i, script[i]) = 40.0f;
        }
        if (!script.empty()) at(3 + script.size(), kEot) = 40.0f;

        std::string head = "{";
        size_t off = 0;
        for (const auto& [name, e] : t) {
            std::string shape;
            for (size_t d : e.first) shape += (shape.empty() ? "" : ",") + std::to_string(d);
            const size_t bytes = e.second.size() * 4;
            head += (off ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + shape + "],\"data_offsets\":[" +
                    std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
        }
        head += "}";
        std::ofstream f(dir + "/model.safetensors", std::ios::binary);
        const uint64_t n = head.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(head.data(), static_cast<std::streamsize>(head.size()));
        for (const auto& [name, e] : t) {
            f.write(reinterpret_cast<const char*>(e.second.data()), static_cast<std::streamsize>(e.second.size() * 4));
        }
        if (!f) throw std::runtime_error("cannot write " + dir);

        const auto text = [&](const std::string& name, const std::string& body) {
            std::ofstream o(dir + "/" + name, std::ios::binary);
            o << body;
            if (!o) throw std::runtime_error("cannot write " + name);
        };
        text("config.json",
             R"({"d_model":36,"encoder_attention_heads":2,"decoder_attention_heads":2,"encoder_ffn_dim":8,"decoder_ffn_dim":8,)"
             R"("encoder_layers":1,"decoder_layers":1,"num_mel_bins":)" + std::to_string(n_mels) +
             R"(,"max_source_positions":1500,"max_target_positions":60,"vocab_size":1535,"activation_function":"gelu",)"
             R"("decoder_start_token_id":25,"eos_token_id":24,"suppress_tokens":[25,26,27,28,29,30,31,32,33]})");
        text("generation_config.json",
             R"({"is_multilingual":true,"no_timestamps_token_id":33,"task_to_id":{"transcribe":31,"translate":30},)"
             R"("lang_to_id":{"<|en|>":26,"<|fr|>":27,"<|de|>":28,"<|haw|>":29}})");
        text("added_tokens.json", R"({"<|nospeech|>":32,"<|0.00|>":34})");
        std::string vocab = R"({"":23,"<|endoftext|>":24)";
        const std::vector<std::string> words = {"langen", "langfr", "langde", "langhaw", "translated", "transcribed",
                                                "thank", "you", "good", "night"};
        for (size_t i = 0; i < 23; ++i) {
            vocab += ",\"\\u0120" + (i < words.size() ? words[i] : "w" + std::to_string(i)) + "\":" + std::to_string(i);
        }
        text("vocab.json", vocab + "}");
    }
};

// ---------------------------------------------------------------------------
// Multilingual checkpoints, F16 weights and hallucination gates
// ---------------------------------------------------------------------------
std::string message_of(const std::function<void()>& fn) {
    try { fn(); } catch (const std::exception& e) { return e.what(); }
    return "no exception";
}

TEST_CASE(half_to_float_is_exact_for_every_bit_pattern) {
    for (uint32_t h = 0; h < 65536; ++h) {
        const float got = detail::half_to_float(static_cast<uint16_t>(h));
        const int exp = static_cast<int>((h >> 10) & 31u), man = static_cast<int>(h & 1023u);
        CHECK(std::signbit(got) == ((h & 0x8000u) != 0)); // includes -0
        if (exp == 31) {
            CHECK(man ? std::isnan(got) : std::isinf(got));
            continue;
        }
        const double want = exp ? std::ldexp(1024 + man, exp - 25) : std::ldexp(man, -24);
        CHECK(std::fabs(static_cast<double>(got)) == want);
    }
}

TEST_CASE(f16_checkpoint_loads_exactly_and_rejects_non_finite) {
    TempDir tmp;
    ThreadPool pool(2);
    write_text(tmp.path + "/config.json", tiny_config());
    write_text(tmp.path + "/generation_config.json", R"({"no_timestamps_token_id":591})");
    // The same values stored as F16 (every second tensor) and, widened, as F32.
    Checkpoint mixed = tiny_checkpoint(), wide = mixed;
    std::mt19937 g(5);
    size_t k = 0;
    for (auto& [name, t] : mixed) {
        if (k++ % 2) continue;
        t.dtype = "F16";
        for (size_t i = 0; i < t.data.size(); ++i) {
            // Normal numbers of magnitude 2^-5 to 1, plus some subnormals and both zeros.
            uint16_t h = static_cast<uint16_t>((g() & 0x83FFu) | ((10u + g() % 5u) << 10));
            if (i % 11 == 3) h = static_cast<uint16_t>(g() & 0x83FFu);
            if (i % 11 == 5) h = 0x8000u;
            t.half.push_back(h);
            wide[name].data[i] = detail::half_to_float(h);
        }
    }
    write_checkpoint(tmp.path + "/model.safetensors", wide);
    const WhisperModel f32(tmp.path, pool);
    write_checkpoint(tmp.path + "/model.safetensors", mixed);
    const WhisperModel f16(tmp.path, pool);
    CHECK(f16.tensors() == f32.tensors() && f16.parameters() == f32.parameters());
    const Mat mel = random_mel(kMels, 2 * kSrc, 21);
    const Mat enc = f32.encode(mel);
    CHECK(same_bits(enc, f16.encode(mel)));
    auto a = f32.start(enc), b = f16.start(enc);
    for (int id : {590, 17, 300}) {
        std::vector<float> la(kVocab), lb(kVocab);
        f32.step(a, id, la.data(), kVocab);
        f16.step(b, id, lb.data(), kVocab);
        CHECK(all_finite(la) && la == lb);
    }
    const std::string name = "model.decoder.embed_positions.weight";
    for (uint16_t bad : {uint16_t{0x7C00}, uint16_t{0xFC00}, uint16_t{0x7E00}, uint16_t{0x7C01}}) {
        Checkpoint c = mixed;
        c[name].dtype = "F16";
        c[name].half.assign(c[name].data.size(), 0x3C00);
        c[name].half[7] = bad;
        write_checkpoint(tmp.path + "/model.safetensors", c);
        CHECK_THROWS_WITH(WhisperModel(tmp.path, pool), "non-finite value in tensor: " + name);
    }
}

std::string standard_config(size_t vocab, size_t mels) {
    return R"({"d_model":384,"encoder_attention_heads":6,"decoder_attention_heads":6,"encoder_ffn_dim":1536,"decoder_ffn_dim":1536,)"
           R"("encoder_layers":4,"decoder_layers":4,"max_source_positions":1500,"max_target_positions":448,"activation_function":"gelu",)"
           R"("bos_token_id":50257,"decoder_start_token_id":50258,"eos_token_id":50257,"num_mel_bins":)" + std::to_string(mels) +
           ",\"vocab_size\":" + std::to_string(vocab) + "}";
}

TEST_CASE(multilingual_config_reads_every_token_source) {
    TempDir tmp;
    const auto file = [&](const char* name) { return tmp.path + "/" + name; };
    const auto load = [&] { return WhisperConfig::load(tmp.path); };

    // Standard vocabulary sizes need no token files: 99 languages with 80 mel bins, 100 with 128.
    write_text(file("config.json"), standard_config(51865, 80));
    write_text(file("generation_config.json"), R"({"is_multilingual":true})");
    WhisperConfig c = load();
    CHECK(c.multilingual && c.n_mels == 80 && c.sot == 50258 && c.eot == 50257 && c.languages.size() == 99);
    CHECK(c.languages.at("en") == 50259 && c.languages.at("fr") == 50265 && c.languages.at("su") == 50357);
    CHECK(c.translate == 50358 && c.transcribe == 50359 && c.no_speech == 50362 && c.no_timestamps == 50363);
    write_text(file("config.json"), standard_config(51866, 128));
    c = load();
    CHECK(c.n_mels == 128 && c.languages.size() == 100 && c.languages.at("yue") == 50358);
    CHECK(c.translate == 50359 && c.transcribe == 50360 && c.no_speech == 50363 && c.no_timestamps == 50364);

    // Languages by code, English name or alias, in any case. The errors never echo the input.
    for (const auto& [in, want] : std::vector<std::pair<std::string, std::string>>{
             {"", ""}, {"auto", ""}, {"AUTO", ""}, {"fr", "fr"}, {"FR", "fr"}, {"French", "fr"}, {"english", "en"},
             {"spanish", "es"}, {"german", "de"}, {"japanese", "ja"}, {"korean", "ko"}, {"portuguese", "pt"},
             {"italian", "it"}, {"dutch", "nl"}, {"flemish", "nl"}, {"mandarin", "zh"}, {"iw", "he"}, {"jv", "jw"},
             {"haitian creole", "ht"}, {"cantonese", "yue"}}) {
        CHECK_MSG(c.resolve_language(in) == want, in);
    }
    for (const std::string& bad : std::vector<std::string>{"xx", "fr-FR", " fr", "klingon", "\xFF\"", "<|fr|>"}) {
        const std::string msg = message_of([&] { (void)c.resolve_language(bad); });
        CHECK_MSG(msg.find("unknown language") != std::string::npos && msg.find(bad) == std::string::npos, msg);
    }
    CHECK(!c.resolve_task("transcribe") && c.resolve_task("translate"));
    for (const char* bad : {"", "Translate", "summarize"}) CHECK_THROWS_WITH(c.resolve_task(bad), "task must be");

    CHECK(c.prompt("fr", false, false) == (std::vector<int>{50258, 50265, 50360, 50364}));
    CHECK(c.prompt("de", true, false) == (std::vector<int>{50258, 50261, 50359, 50364}));
    CHECK(c.prompt("fr", true, true) == (std::vector<int>{50258, 50265, 50359}));
    CHECK_THROWS_WITH(c.prompt("", false, false), "language code");

    // Detection only looks at language tokens.
    std::vector<float> scores(c.vocab, 0.0f);
    scores[50364] = 90.0f;
    scores[static_cast<size_t>(c.languages.at("nl"))] = 5.0f;
    const auto [code, prob] = c.detect_language(scores);
    CHECK(code == "nl" && std::fabs(static_cast<double>(prob) - std::exp(5.0) / (std::exp(5.0) + 99.0)) < 1e-6);
    CHECK_THROWS_WITH(c.detect_language(std::vector<float>(100)), "too few scores");
    CHECK_THROWS_WITH(c.detect_language(std::vector<float>(c.vocab, std::numeric_limits<float>::quiet_NaN())), "language score");

    // Other vocabularies take the tokens from added_tokens.json or tokenizer.json.
    const std::string named = R"("<|startoftranscript|>":590,"<|fr|>":592,"<|haw|>":593,"<|transcribe|>":594,"<|nocaptions|>":595,"<|notimestamps|>":596,"<|0.00|>":597)";
    write_text(file("config.json"), tiny_config(R"(,"is_multilingual":true)"));
    write_text(file("added_tokens.json"), "{" + named + "}");
    fs::remove(file("generation_config.json"));
    const auto check_named = [&] {
        const WhisperConfig n = load();
        CHECK(n.multilingual && n.languages == (std::map<std::string, int>{{"fr", 592}, {"haw", 593}}));
        CHECK(n.transcribe == 594 && n.translate == -1 && n.no_speech == 595 && n.no_timestamps == 596);
        CHECK_THROWS_WITH(n.resolve_task("translate"), "multilingual model");
        CHECK_THROWS_WITH(n.resolve_language("de"), "unknown language");
    };
    check_named();
    fs::remove(file("added_tokens.json"));
    write_text(file("tokenizer.json"),
               R"({"added_tokens":[{"id":592,"content":"<|fr|>"},{"id":593,"content":"<|haw|>"},{"id":594,"content":"<|transcribe|>"},)"
               R"({"id":595,"content":"<|nospeech|>"},{"id":596,"content":"<|notimestamps|>"},{"id":3,"content":"other"}]})");
    check_named();
    fs::remove(file("tokenizer.json"));

    // Each token missing from added_tokens.json is taken from tokenizer.json on its own, including
    // single languages; where both name a token, added_tokens.json wins.
    const std::vector<std::pair<std::string, int>> tokens = {{"<|en|>", 591}, {"<|fr|>", 592}, {"<|haw|>", 593}, {"<|transcribe|>", 594},
                                                            {"<|translate|>", 595}, {"<|nospeech|>", 596}, {"<|notimestamps|>", 597}};
    for (size_t missing = 0; missing <= tokens.size(); ++missing) {
        std::string added, all;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto& [name, id] = tokens[i];
            if (i != missing) added += (added.empty() ? "\"" : ",\"") + name + "\":" + std::to_string(id);
            // Wrong ids for what added_tokens.json already has: they must not be used.
            all += (i ? ",{\"id\":" : "{\"id\":") + std::to_string(i == missing ? id : 5) + ",\"content\":\"" + name + "\"}";
        }
        write_text(file("added_tokens.json"), "{" + added + "}");
        write_text(file("tokenizer.json"), "{\"added_tokens\":[" + all + "]}");
        // With lang_to_id the languages are complete, so only the missing token can open tokenizer.json.
        for (bool lang_to_id : {false, true}) {
            if (lang_to_id) write_text(file("generation_config.json"), R"({"lang_to_id":{"<|en|>":591,"<|fr|>":592,"<|haw|>":593}})");
            const WhisperConfig n = load();
            CHECK_MSG(n.languages == (std::map<std::string, int>{{"en", 591}, {"fr", 592}, {"haw", 593}}), "without token " << missing);
            CHECK_MSG(n.transcribe == 594 && n.translate == 595 && n.no_speech == 596 && n.no_timestamps == 597, "without token " << missing);
        }
        fs::remove(file("generation_config.json"));
    }
    fs::remove(file("tokenizer.json"));

    // Without lang_to_id only Whisper's own codes, in either spelling, are languages.
    const std::string rest = R"("<|transcribe|>":594,"<|nospeech|>":596,"<|notimestamps|>":597)";
    write_text(file("added_tokens.json"), R"({"<|sot|>":590,"<|eot|>":589,"<|pad|>":588,"<|bos|>":590,"<|eos|>":589,"<|unk|>":587,"<|xx|>":586,)"
                                          R"("<|iw|>":591,"<|jv|>":592,)" + rest + "}");
    c = load();
    CHECK(c.languages == (std::map<std::string, int>{{"iw", 591}, {"jv", 592}}));
    for (const char* in : {"he", "iw", "Hebrew"}) CHECK_MSG(c.resolve_language(in) == "iw", in);
    for (const char* in : {"jw", "jv", "Javanese"}) CHECK_MSG(c.resolve_language(in) == "jv", in);
    write_text(file("added_tokens.json"), R"({"<|he|>":591,"<|jw|>":592,)" + rest + "}");
    c = load();
    for (const char* in : {"he", "iw", "Hebrew"}) CHECK_MSG(c.resolve_language(in) == "he", in);
    for (const char* in : {"jw", "jv", "Javanese"}) CHECK_MSG(c.resolve_language(in) == "jw", in);
    write_text(file("added_tokens.json"), R"({"<|sot|>":590,"<|pad|>":588,)" + rest + "}");
    CHECK_THROWS_WITH(load(), "without language tokens");
    fs::remove(file("added_tokens.json"));

    // generation_config.json wins; <|nospeech|> may be missing.
    const auto gen = [&](const std::string& langs, const std::string& tasks = R"({"transcribe":594,"translate":595})") {
        write_text(file("generation_config.json"),
                   R"({"is_multilingual":true,"no_timestamps_token_id":599,"lang_to_id":)" + langs + ",\"task_to_id\":" + tasks + "}");
    };
    gen(R"({"<|en|>":591,"<|de|>":592})");
    c = load();
    CHECK(c.no_speech == -1 && c.translate == 595 && c.languages.size() == 2 && c.languages.at("de") == 592);
    for (const auto& [langs, needle] : std::vector<std::pair<std::string, std::string>>{
             {R"({"<|en|>":601})", "outside the vocabulary"},
             {R"({"<|en|>":-1})", "integer"},
             {R"({"<|en|>":1.5})", "integer"},
             {R"({"<|en|>":591,"<|de|>":591})", "special token"},
             {R"({"<|en|>":590})", "special token"},  // <|startoftranscript|>
             {R"({"<|en|>":12})", "special token"},   // a text token
             {R"({"<|en|>":600})", "special token"},  // a timestamp
             {R"({"<|en|>":594})", "special token"},  // <|transcribe|>
             {R"({"en":591})", "lang_to_id"},
             {R"({"<|EN|>":591})", "lang_to_id"},
             {R"([591])", "lang_to_id"},
             {"null", "lang_to_id"},
             {"{}", "without language tokens"}}) {
        gen(langs);
        CHECK_THROWS_WITH(load(), needle);
    }
    gen(R"({"<|en|>":591})", R"({"translate":595})");
    CHECK_THROWS_WITH(load(), "transcribe token");
    gen(R"({"<|en|>":591})", R"({"transcribe":700})");
    CHECK_THROWS_WITH(load(), "outside the vocabulary");
    gen(R"({"<|en|>":591})");
    write_text(file("added_tokens.json"), R"({"<|nospeech|>":601})");
    CHECK_THROWS_WITH(load(), "outside the vocabulary");
    write_text(file("added_tokens.json"), "[]");
    CHECK_THROWS_WITH(load(), "added_tokens.json");

    // English-only checkpoints keep their two-token prompt and accept no other language or task.
    fs::remove(file("added_tokens.json"));
    write_text(file("config.json"), tiny_config());
    write_text(file("generation_config.json"), R"({"no_timestamps_token_id":591,"is_multilingual":false,"task_to_id":[]})");
    c = load();
    CHECK(!c.multilingual && c.languages.empty() && c.no_speech == -1 && c.transcribe == -1);
    CHECK(c.prompt("en", false, false) == (std::vector<int>{590, 591}) && c.prompt("en", false, true) == std::vector<int>{590});
    for (const char* ok : {"", "auto", "en", "EN", "English"}) CHECK(c.resolve_language(ok) == "en");
    CHECK_THROWS_WITH(c.resolve_language("fr"), "English-only");
    CHECK_THROWS_WITH(c.resolve_task("translate"), "multilingual model");
}

TEST_CASE(loop_and_compression_measures) {
    const auto period = [](std::vector<int> ids, size_t n) { return WhisperSTT::loop_period(ids, n); };
    CHECK(period({}, 4) == 0 && period({1, 1, 1}, 4) == 0 && period({1, 1, 1, 1}, 4) == 1);
    CHECK(period({9, 9, 1, 2, 1, 2, 1, 2}, 4) == 0 && period({9, 1, 2, 1, 2, 1, 2, 1, 2}, 4) == 2);
    CHECK(period({1, 2, 1, 2, 1, 2, 1, 2, 3}, 4) == 0); // the loop has ended
    CHECK(period({1, 1, 1, 1}, 0) == 0 && period({1, 1, 1, 1}, 1) == 0 && period({5, 5}, 2) == 1);
    for (int p = 1; p <= 9; ++p) {
        std::vector<int> ids = {77};
        for (int i = 0; i < 4 * p; ++i) ids.push_back(i % p);
        CHECK(period(ids, 4) == (p <= 8 ? static_cast<size_t>(p) : 0));
    }
    const auto ratio = [](std::string_view s) { return WhisperSTT::compression_ratio(s); };
    CHECK(ratio("") == 0.0 && ratio("a") == 1.0 && ratio("abc") == 1.0);
    CHECK(ratio(std::string(1000, 'a')) > 100.0);
    CHECK(ratio("Thank you. Thank you. Thank you. Thank you.") > 2.4);
    CHECK(ratio("We walked along the quiet beach and watched the sun go down.") < 1.5);
    CHECK(ratio("no no no no") < 2.4);
}

ScriptedWhisper scripted(std::vector<int> tokens) {
    ScriptedWhisper w;
    w.script = std::move(tokens);
    return w;
}

TEST_CASE(multilingual_language_detection_and_prompt) {
    for (size_t mels : {size_t{80}, size_t{128}}) {
        TempDir tmp;
        ScriptedWhisper w;
        w.n_mels = mels;
        w.write(tmp.path);
        WhisperSTT m(tmp.path + "/", WhisperOptions{4});
        CHECK(m.config().multilingual && m.frontend().n_mels() == mels);
        CHECK(m.name() == fs::path(tmp.path).filename().string());
        const std::vector<float> pcm = randn(8000, 0.05f, 3);
        const auto run = [&](const std::string& language, const std::string& task = "transcribe") {
            TranscribeOptions o;
            o.language = language;
            o.task = task;
            return m.transcribe(pcm, o);
        };
        const Transcript found = m.transcribe(pcm);
        CHECK_MSG(found.text == "langfr transcribed" && found.language == "fr", found.text);
        CHECK(found.language_prob > 0.99f && found.language_prob <= 1.0f && !found.suppressed);
        CHECK(found.no_speech_prob < 0.01f && found.avg_logprob <= 0.0f && std::isfinite(found.avg_logprob));
        CHECK(run("auto").tokens == found.tokens);
        CHECK(run("fr").tokens == found.tokens);
        CHECK(run("de").text == "langde transcribed" && run("de").language == "de" && run("de").language_prob == 1.0f);
        CHECK(run("Hawaiian").text == "langhaw transcribed" && run("haw").language == "haw");
        CHECK(run("", "translate").text == "langfr translated" && run("en", "translate").text == "langen translated");
        CHECK_THROWS_WITH(run("es"), "unknown language");
        CHECK_THROWS_WITH(run("en", "sing"), "task must be");

        TranscribeOptions ts;
        ts.return_timestamps = true;
        const Transcript stamped = m.transcribe(pcm, ts);
        CHECK(stamped.language == "fr" && !stamped.tokens.empty() && stamped.tokens[0] == ScriptedWhisper::kNoTimestamps + 1);
        CHECK(!stamped.segments.empty() && stamped.segments[0].start_s == 0.0 && stamped.segments[0].end_s <= 0.5);
        CHECK(stamped.segments[0].text.starts_with("langfr")); // the first word survives without <|notimestamps|>

        // Two windows, one language, segments joined with a space.
        const Transcript two = m.transcribe(randn(35 * 16000, 0.05f, 4));
        CHECK(two.segments.size() == 2 && two.text == "langfr transcribed langfr transcribed" && two.language == "fr");
    }
}

TEST_CASE(no_speech_gate_needs_both_signals) {
    const std::vector<float> pcm = randn(8000, 0.05f, 3);
    const auto run = [&](float no_speech, bool confident, const TranscribeOptions& o = {}) {
        TempDir tmp;
        ScriptedWhisper w = scripted({6, 7});
        w.no_speech = no_speech;
        w.confident = confident;
        w.write(tmp.path);
        return WhisperSTT(tmp.path, WhisperOptions{2}).transcribe(pcm, o);
    };
    const Transcript drop = run(14.0f, false);
    CHECK(drop.no_speech_prob > 0.6f && drop.suppressed && drop.text.empty() && drop.tokens.empty() && drop.segments.empty());
    const Transcript sure = run(14.0f, true); // the model is sure of the words
    CHECK(sure.text == "thank you" && !sure.suppressed && sure.no_speech_prob > 0.6f && sure.avg_logprob > -1.0f);
    const Transcript heard = run(0.0f, false); // unsure of the words, but there is speech
    CHECK(heard.text == "thank you" && heard.no_speech_prob < 0.1f && heard.avg_logprob < -1.0f);
    for (float off : {0.0f, -1.0f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
        TranscribeOptions o;
        o.no_speech_threshold = off;
        CHECK(run(14.0f, false, o).text == "thank you");
    }
    TranscribeOptions o;
    o.logprob_threshold = -50.0f;
    CHECK(run(14.0f, false, o).text == "thank you");

    // Without a <|nospeech|> token the gate is off and the probability is reported as 0.
    TempDir tmp;
    ScriptedWhisper w = scripted({6, 7});
    w.no_speech = 14.0f;
    w.confident = false;
    w.write(tmp.path);
    fs::remove(tmp.path + "/added_tokens.json");
    const Transcript unknown = WhisperSTT(tmp.path, WhisperOptions{2}).transcribe(pcm);
    CHECK(unknown.text == "thank you" && unknown.no_speech_prob == 0.0f);
}

TEST_CASE(repetition_loops_are_cut_or_suppressed) {
    const std::vector<float> pcm = randn(8000, 0.05f, 3);
    const auto run = [&](std::vector<int> script, const TranscribeOptions& o = {}) {
        TempDir tmp;
        scripted(std::move(script)).write(tmp.path);
        return WhisperSTT(tmp.path, WhisperOptions{2}).transcribe(pcm, o);
    };
    using Ids = std::vector<int>;
    TranscribeOptions keep;
    keep.max_compression_ratio = 0.0f; // cut loops, never drop the window
    CHECK(run({8, 9, 7, 7, 7, 7, 7, 7, 10}, keep).tokens == (Ids{8, 9, 7}));
    CHECK(run({10, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7}, keep).tokens == (Ids{10, 6, 7}));
    CHECK(run({6, 7, 8, 6, 7, 8, 6, 7, 8, 6, 7, 8}, keep).tokens == (Ids{6, 7, 8}));
    CHECK(run({7, 7, 7, 8}, keep).tokens == (Ids{7, 7, 7, 8})); // three times is speech
    TranscribeOptions stamped = keep; // timestamps must not hide a loop
    stamped.return_timestamps = true;
    CHECK(run({8, 7, 7, 7, 7, 7}, stamped).tokens == (Ids{ScriptedWhisper::kNoTimestamps + 1, 8, 7}));
    const Transcript timed = run({6, 7, ScriptedWhisper::kNoTimestamps}, stamped); // ends in a run of timestamps
    CHECK(!timed.segments.empty() && timed.segments[0].text == "thank you" && timed.segments[0].end_s <= timed.audio_s);

    // Nothing but the loop: dropped. A loop behind enough real text: only the loop goes.
    const Transcript all = run({6, 7, 6, 7, 6, 7, 6, 7, 6, 7});
    CHECK(all.suppressed && all.text.empty() && all.tokens.empty());
    CHECK(run({10, 11, 12, 13, 14, 15, 16, 17, 7, 7, 7, 7}).text == "w10 w11 w12 w13 w14 w15 w16 w17 you");

    for (int off : {0, 1, -3}) {
        TranscribeOptions o;
        o.max_repeat_ngram = off;
        CHECK(run({7, 7, 7, 7, 7, 8}, o).tokens == (Ids{7, 7, 7, 7, 7, 8}));
    }
    TranscribeOptions two;
    two.max_repeat_ngram = 2;
    two.max_compression_ratio = 0.0f;
    CHECK(run({8, 7, 7, 9}, two).tokens == (Ids{8, 7}));
    // An ending that is only whitespace or empty tokens counts as no text.
    CHECK(run({23}).suppressed && run({ScriptedWhisper::kEot}).suppressed);
}

TEST_CASE(quiet_windows_skip_the_encoder) {
    TempDir tmp;
    scripted({6, 7}).write(tmp.path);
    WhisperSTT m(tmp.path, WhisperOptions{2});
    CHECK(WhisperSTT::rms(nullptr, 0) == 0.0);
    const std::vector<float> hiss = randn(16000, 2e-4f, 8), speech = randn(16000, 0.05f, 8);
    CHECK(std::fabs(WhisperSTT::rms(hiss.data(), hiss.size()) - 2e-4) < 1e-5);
    CHECK(m.transcribe(hiss).text == "thank you"); // off by default
    TranscribeOptions o;
    o.min_rms = 1e-3f;
    const Transcript r = m.transcribe(hiss, o);
    CHECK(r.suppressed && r.text.empty() && r.timings.encoder_ms == 0.0 && r.timings.mel_ms == 0.0);
    CHECK(r.language.empty() && r.language_prob == 0.0f && r.audio_s == 1.0); // nothing was detected
    o.language = "de";
    CHECK(m.transcribe(hiss, o).language == "de");
    CHECK(m.transcribe(speech, o).text == "thank you");
    CHECK_THROWS_WITH(m.transcribe({}, o), "empty");
}

TEST_CASE(streaming_reports_the_language) {
    vad::SileroV5Runner silero;
    silero.load(need_file("silero-vad-v5/silero_vad_16k.safetensors"));
    TempDir tmp;
    ScriptedWhisper().write(tmp.path);
    WhisperSTT m(tmp.path, WhisperOptions{2});
    StreamingConfig cfg;
    cfg.onset_prob = cfg.offset_prob = 0.0f;
    const std::vector<float> pcm = randn(8 * Script::F, 1e-4f, 3);
    TranscribeOptions o;
    o.min_rms = 0.5f; // must not apply: the VAD opened the utterance
    for (const auto& [language, want] : {std::pair<std::string, std::string>{"", "fr"}, {"german", "de"}}) {
        o.language = language;
        StreamingVadStt v(m, silero, cfg, o);
        CHECK(v.push(pcm).empty());
        const auto ev = v.flush();
        CHECK(ev.size() == 1 && ev[0].type == "final" && ev[0].language == want && ev[0].text == "lang" + want + " transcribed");
    }
    o.language = "xx";
    CHECK_THROWS_WITH(StreamingVadStt(m, silero, cfg, o), "unknown language");
    StreamingVadStt custom([](const std::vector<float>&) { return std::string("x"); }, [](const float*, size_t) { return 1.0f; });
    (void)custom.push(pcm);
    const auto ev = custom.flush();
    CHECK(ev.size() == 1 && ev[0].language.empty());
}

// ---------------------------------------------------------------------------
// Real weights
// ---------------------------------------------------------------------------
WhisperSTT& whisper() {
    static std::unique_ptr<WhisperSTT> m;
    if (!m) {
        need_file("whisper-tiny-en/model.safetensors");
        m = std::make_unique<WhisperSTT>(weights_dir() + "/whisper-tiny-en");
    }
    return *m;
}

// 16 kHz speech from Kokoro, synthesized once per sentence.
std::vector<float> spoken(const std::string& text) {
    static std::map<std::string, std::vector<float>> cache;
    static std::unique_ptr<tts::KokoroTTS> model;
    static g2p::G2P g;
    if (!model) {
        need_file("kokoro-82m/kokoro-v1_0.safetensors");
        g.load_cmudict(need_file("cmudict/cmudict.dict"));
        model = std::make_unique<tts::KokoroTTS>(weights_dir() + "/kokoro-82m");
    }
    auto& pcm = cache[text];
    if (pcm.empty()) {
        const tts::SynthResult r = model->synthesize_text(g, text, "af_heart");
        pcm = resample_kaiser(r.samples, r.sample_rate, 16000);
    }
    return pcm;
}

// WER for the acceptance limits. Whisper scores "river bank" and "riverbank" almost equally, so the
// limits ignore compound spelling; the strict figure is always printed next to it.
double heard_wer(const std::string& reference, const std::string& text) {
    const double wer = word_error_rate(reference, text, Compounds::joined_or_split);
    std::cout << "  WER " << wer << " (strict " << word_error_rate(reference, text) << ")\n";
    return wer;
}

void report(const char* tag, const Transcript& r) {
    std::cout << "  " << tag << ": \"" << r.text << "\" " << r.timings.total_ms << " ms, RTF "
              << r.timings.total_ms / 1000.0 / r.audio_s << "\n";
}

TEST_CASE(whisper_real_weights_load) {
    WhisperSTT& stt = whisper();
    const WhisperConfig& c = stt.config();
    CHECK(stt.tensors() == 167 && stt.parameters() == 37760256);
    CHECK(c.d_model == 384 && c.heads == 6 && c.head_dim() == 64 && c.ffn == 1536 && c.vocab == 51864);
    CHECK(c.encoder_layers == 4 && c.decoder_layers == 4 && c.mel_frames() == 3000 && c.target_positions == 448);
    CHECK(c.sot == 50257 && c.eot == 50256 && c.no_timestamps == 50362);
    CHECK(c.max_initial_timestamp_index == 50);
    CHECK(c.suppress.size() == 90 && c.begin_suppress == (std::vector<int>{220, 50256}));
}

TEST_CASE(kokoro_to_whisper_round_trip) {
    const Transcript p = whisper().transcribe(spoken(kPangram));
    report("pangram", p);
    const double wp = heard_wer(kPangram, p.text);
    const double strict_p = word_error_rate(kPangram, p.text);
    CHECK_MSG(wp == 0.0 && strict_p <= 0.20, p.text << " strict " << strict_p);
    const Transcript d = whisper().transcribe(spoken(kDefaultText));
    report("default", d);
    const double wd = heard_wer(kDefaultText, d.text);
    const double strict_d = word_error_rate(kDefaultText, d.text);
    CHECK_MSG(wd == 0.0 && strict_d == 0.0, d.text << " strict " << strict_d);
    CHECK(d.segments.size() == 1 && d.segments[0].id == 0 && d.segments[0].text == d.text);
    CHECK(d.segments[0].start_s == 0.0 && std::fabs(d.segments[0].end_s - d.audio_s) < 1e-9);
}

TEST_CASE(whisper_is_deterministic_and_thread_count_invariant) {
    const std::vector<float> pcm = spoken(kPangram);
    WhisperSTT& m = whisper();
    WhisperSTT three(weights_dir() + "/whisper-tiny-en", WhisperOptions{3});
    ThreadPool a(16), b(3);
    const Mat mel = m.frontend()(a, pcm.data(), pcm.size(), 3000);
    CHECK(same_bits(mel, three.frontend()(b, pcm.data(), pcm.size(), 3000)));
    const Mat enc = m.run_locked([&](WhisperModel& w) { return w.encode(mel); });
    CHECK(same_bits(enc, m.run_locked([&](WhisperModel& w) { return w.encode(mel); })) &&
          same_bits(enc, three.run_locked([&](WhisperModel& w) { return w.encode(mel); })));
    const auto logits = [&](WhisperSTT& s) {
        return s.run_locked([&](WhisperModel& w) {
            auto st = w.start(enc);
            std::vector<float> all, lg(w.config().vocab);
            for (int id : {50257, 50362, 383}) {
                w.step(st, id, lg.data(), lg.size());
                all.insert(all.end(), lg.begin(), lg.end());
            }
            return all;
        });
    };
    const auto first = logits(m);
    CHECK(all_finite(first));
    CHECK(first == logits(m) && first == logits(three));
    CHECK(m.transcribe(pcm).tokens == three.transcribe(pcm).tokens);
}

TEST_CASE(whisper_concurrent_transcribe_and_locked_model) {
    WhisperSTT& m = whisper();
    // Lock-free metadata access must not re-acquire mu_ inside run_locked() (nonrecursive mutex).
    m.run_locked([&](WhisperModel& w) {
        CHECK(m.tensors() == w.tensors() && m.parameters() == w.parameters());
    });
    std::vector<float> pcm = spoken(kPangram);
    pcm.resize(32000); // 2 s slice keeps the concurrent test fast
    ThreadPool mel_pool(2);
    const Mat mel = m.frontend()(mel_pool, pcm.data(), pcm.size(), 3000);
    std::atomic<bool> start{false}, ok{true};
    std::atomic<int> transcribes_done{0}, model_calls_done{0};

    std::thread t1([&] {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        try {
            for (int i = 0; i < 3; ++i) {
                const Transcript r = m.transcribe(pcm);
                if (r.text.empty() || !std::isfinite(r.audio_s)) ok.store(false, std::memory_order_relaxed);
                ++transcribes_done;
            }
        } catch (...) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    std::thread t2([&] {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        try {
            for (int i = 0; i < 4; ++i) {
                m.run_locked([&](WhisperModel& w) {
                    const Mat enc = w.encode(mel);
                    auto st = w.start(enc);
                    std::vector<float> lg(w.config().vocab);
                    w.step(st, w.config().sot, lg.data(), lg.size());
                    w.step(st, w.config().no_timestamps, lg.data(), lg.size());
                    if (!all_finite(lg)) ok.store(false, std::memory_order_relaxed);
                });
                ++model_calls_done;
            }
        } catch (...) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    start.store(true, std::memory_order_release);
    t1.join();
    t2.join();
    CHECK(ok.load() && transcribes_done == 3 && model_calls_done == 4);
}

TEST_CASE(whisper_edge_inputs) {
    WhisperSTT& m = whisper();
    CHECK_THROWS_WITH(m.transcribe(std::vector<float>{}), "empty");
    CHECK_THROWS_WITH(m.transcribe({}), "empty");
    const Transcript quiet = m.transcribe(std::vector<float>(32000, 0.0f));
    CHECK(quiet.text.empty() && quiet.segments.empty() && quiet.audio_s == 2.0);
    CHECK_THROWS_WITH(m.transcribe({0.0f, std::numeric_limits<float>::infinity()}), "non-finite");
    CHECK_THROWS_WITH(m.transcribe({0.0f, std::numeric_limits<float>::quiet_NaN()}), "non-finite");
    CHECK(std::isfinite(m.transcribe(std::vector<float>(1, 0.5f)).timings.total_ms));
}

TEST_CASE(whisper_english_only_ignores_gates_by_default) {
    WhisperSTT& m = whisper();
    CHECK(!m.config().multilingual && m.config().no_speech == 50361 && m.name() == "whisper-tiny-en");
    const std::vector<float> noise = randn(64000, 0.02f, 1);
    const Transcript plain = m.transcribe(noise);
    std::cout << "  noise: \"" << plain.text << "\" no-speech " << plain.no_speech_prob << ", mean log-probability "
              << plain.avg_logprob << "\n";
    CHECK(plain.language == "en" && plain.language_prob == 1.0f && !plain.tokens.empty() && !plain.text.empty());
    CHECK(plain.no_speech_prob > 0.0f && plain.no_speech_prob <= 1.0f);
    TranscribeOptions o; // limits every window meets
    o.no_speech_threshold = 1e-30f;
    o.logprob_threshold = 1.0f;
    CHECK(m.transcribe(noise, o).tokens == plain.tokens);
    o.english_only_gates = true;
    CHECK(m.transcribe(noise, o).suppressed);
    o = {};
    o.language = "fr";
    CHECK_THROWS_WITH(m.transcribe(noise, o), "English-only");
    o = {};
    o.task = "translate";
    CHECK_THROWS_WITH(m.transcribe(noise, o), "multilingual");
}

// Optional: whisper-base is not part of the required weights.
TEST_CASE(whisper_base_multilingual_real_weights) {
    const std::string dir = weights_dir() + "/whisper-base";
    if (!fs::exists(dir + "/model.safetensors")) throw Skip("optional weights not found: " + dir);
    WhisperSTT m(dir);
    const WhisperConfig& c = m.config();
    CHECK(c.multilingual && m.tensors() == 245 && c.languages.size() == 99 && c.no_speech == 50362);
    // generation_config.json agrees with the built-in table that serves checkpoints without it.
    for (size_t i = 0; i < 99; ++i) CHECK(c.languages.at(std::string(kWhisperLanguages[i].code)) == 50259 + static_cast<int>(i));
    const Transcript r = m.transcribe(spoken(kPangram));
    report("base", r);
    CHECK(r.language == "en" && r.language_prob > 0.9f && r.no_speech_prob < 0.5f && heard_wer(kPangram, r.text) == 0.0);
    const Transcript noise = m.transcribe(randn(64000, 0.02f, 1));
    CHECK_MSG(noise.suppressed && noise.text.empty(), noise.text);
}

TEST_CASE(whisper_long_audio_and_timestamps) {
    // Sentences with half-second pauses, a little over 50 s in total: two windows.
    std::vector<float> pcm;
    std::string reference;
    for (size_t i = 0; pcm.size() < 50 * 16000; ++i) {
        const char* text = i % 2 ? kPangram : "We walked along the quiet beach and watched the sun go down.";
        const std::vector<float> s = spoken(text);
        pcm.insert(pcm.end(), s.begin(), s.end());
        pcm.insert(pcm.end(), 8000, 0.0f);
        reference += std::string(text) + " ";
    }
    const Transcript r = whisper().transcribe(pcm);
    const double wer = heard_wer(reference, r.text);
    std::cout << "  " << r.audio_s << " s in " << r.segments.size() << " windows, "
              << r.timings.total_ms << " ms\n";
    CHECK(r.segments.size() == 2 && r.segments[0].end_s == r.segments[1].start_s && r.segments[1].id == 1);
    CHECK(r.segments[0].end_s <= 30.0 && r.segments[0].end_s >= 27.0);
    CHECK_MSG(wer <= 0.15 && word_error_rate(reference, r.text) <= 0.15, r.text);

    TranscribeOptions opt;
    opt.return_timestamps = true;
    const Transcript t = whisper().transcribe(pcm, opt);
    const double wer_ts = heard_wer(reference, t.text);
    std::cout << "  with timestamps: " << t.segments.size() << " segments\n";
    CHECK(t.segments.size() > 2);
    double prev = 0.0;
    for (size_t i = 0; i < t.segments.size(); ++i) {
        const Segment& s = t.segments[i];
        CHECK(s.id == i && s.start_s >= prev && s.end_s >= s.start_s && s.end_s <= t.audio_s && !s.text.empty());
        prev = s.end_s;
    }
    CHECK_MSG(wer_ts <= 0.15 && word_error_rate(reference, t.text) <= 0.20, t.text);
}

TEST_CASE(streaming_whisper_equal_padded_window_keeps_endpoint_and_resets) {
    vad::SileroV5Runner silero;
    silero.load(need_file("silero-vad-v5/silero_vad_16k.safetensors"));
    auto speech = spoken(kDefaultText);
    StreamingConfig cfg;
    cfg.pre_roll_frames = 0;
    cfg.onset_frames = 1;
    cfg.onset_prob = cfg.offset_prob = 0.0f; // deterministic onset, explicit flush
    cfg.emit_empty_final = true;
    cfg.partial_interval_frames = (speech.size() + Script::F - 1) / Script::F;
    speech.resize(cfg.partial_interval_frames * Script::F, 0.0f);
    StreamingVadStt stream(whisper(), silero, cfg);
    const auto partial = stream.push(speech);
    CHECK(partial.size() == 1 && partial[0].type == "partial" && !partial[0].text.empty());
    const std::vector<float> tail(2 * Script::F + 160, 0.0f);
    CHECK(stream.push(tail).empty());
    const auto final = stream.flush();
    CHECK(final.size() == 1 && final[0].type == "final" && final[0].text == partial[0].text);
    CHECK(final[0].t1_ms == partial[0].t1_ms + 74 && final[0].rev == partial[0].rev + 1);
    auto reference = speech;
    reference.insert(reference.end(), tail.begin(), tail.end());
    CHECK(final[0].text == whisper().transcribe(reference).text);

    // Drop an open utterance, then feed an equal-length but unrelated silent one.
    CHECK(stream.push(speech).size() == 1);
    stream.reset();
    CHECK(stream.push(std::vector<float>(speech.size(), 0.0f)).empty());
    const auto empty = stream.flush();
    CHECK(empty.size() == 1 && empty[0].text.empty() && empty[0].rev == 1);

    // Full windows roll over without a new onset. Neither the text nor its
    // sample count can carry over to the next window of the same length.
    cfg.max_utterance_samples = speech.size();
    StreamingVadStt rollover(whisper(), silero, cfg);
    const auto first = rollover.push(speech);
    CHECK(first.size() == 1 && first[0].type == "final" && first[0].text == partial[0].text);
    const auto second = rollover.push(std::vector<float>(speech.size(), 0.0f));
    CHECK(second.size() == 1 && second[0].type == "final" && second[0].text.empty());
    CHECK(second[0].t0_ms == first[0].t1_ms && rollover.flush().empty());
}

// #780 through the built-in recognizer. Whether a push decodes shows in whether it finishes while
// another thread holds the model's lock.
TEST_CASE(streaming_780_built_in_final_decodes_unless_suffix_is_positive_zero) {
    vad::SileroV5Runner silero;
    silero.load(need_file("silero-vad-v5/silero_vad_16k.safetensors"));
    TempDir tmp;
    ScriptedWhisper().write(tmp.path);
    WhisperSTT m(tmp.path, WhisperOptions{4});
    // Speech cut at its loudest frame of the first second, so all later silence is ours.
    std::vector<float> speech = spoken(kDefaultText);
    size_t loudest = 0;
    double peak = 0.0;
    for (size_t f = 8; f < std::min<size_t>(31, speech.size() / Script::F); ++f) {
        const double r = WhisperSTT::rms(speech.data() + f * Script::F, Script::F);
        if (r > peak) {
            peak = r;
            loudest = f;
        }
    }
    speech.resize((loudest + 1) * Script::F);

    StreamingConfig cfg;
    cfg.partial_interval_frames = 0;
    cfg.speculative_silence_frames = 4;
    cfg.overhang_frames = 12;
    // Returns whether the final needed a decode of its own.
    const auto final_decodes = [&](float suffix) {
        StreamingVadStt v(m, silero, cfg);
        CHECK(v.push(speech).empty() && v.in_speech());
        std::vector<SttEvent> ev;
        for (int i = 0; i < 40 && ev.empty(); ++i) ev = v.push(std::vector<float>(Script::F, 0.0f));
        CHECK(ev.size() == 1 && ev[0].type == "partial" && ev[0].text == "langfr transcribed" && v.in_speech());

        std::vector<SttEvent> fin;
        std::future<void> closing;
        bool blocked = false;
        m.run_locked([&](WhisperModel&) {
            closing = std::async(std::launch::async, [&] { fin = v.push(std::vector<float>(cfg.overhang_frames * Script::F, suffix)); });
            blocked = closing.wait_for(std::chrono::seconds(1)) != std::future_status::ready;
        });
        closing.get();
        CHECK(fin.size() == 1 && fin[0].type == "final" && fin[0].text == "langfr transcribed" && !v.in_speech());
        return blocked;
    };
    CHECK(!final_decodes(0.0f));
    CHECK(final_decodes(-0.0f));
    CHECK(final_decodes(1.0f / 32768.0f));
}

TEST_CASE(streaming_real_weights_round_trip) {
    vad::SileroV5Runner silero;
    silero.load(need_file("silero-vad-v5/silero_vad_16k.safetensors"));
    std::vector<float> pcm(12800, 0.0f); // 0.8 s of silence, two sentences 1 s apart, 1 s of silence
    for (const char* text : {kDefaultText, kPangram}) {
        const std::vector<float> s = spoken(text);
        pcm.insert(pcm.end(), s.begin(), s.end());
        pcm.insert(pcm.end(), 16000, 0.0f);
    }
    StreamingVadStt v(whisper(), silero);
    std::vector<SttEvent> ev;
    for (size_t i = 0; i < pcm.size(); i += 1600) {
        const auto e = v.push(pcm.data() + i, std::min<size_t>(1600, pcm.size() - i));
        ev.insert(ev.end(), e.begin(), e.end());
    }
    const auto rest = v.flush();
    ev.insert(ev.end(), rest.begin(), rest.end());
    std::string text, stable;
    size_t finals = 0, partials = 0, stables = 0;
    uint64_t rev = 0;
    for (const auto& e : ev) {
        CHECK(e.rev > rev && e.t0_ms <= e.t1_ms && e.t1_ms <= pcm.size() / 16);
        rev = e.rev;
        if (e.type == "partial") ++partials;
        if (e.type == "stable") {
            ++stables;
            CHECK(e.text.size() > stable.size());
            CHECK(e.text.compare(0, stable.size(), stable) == 0);
            stable = e.text;
        }
        if (e.type == "final") {
            ++finals;
            stable.clear();
            text += e.text + " ";
            std::cout << "  final [" << e.t0_ms << ", " << e.t1_ms << "] ms: " << e.text << "\n";
        }
    }
    const double wer = heard_wer(std::string(kDefaultText) + " " + kPangram, text);
    std::cout << "  " << partials << " partial, " << stables << " stable, " << finals << " final\n";
    CHECK(finals == 2 && partials >= 4 && stables >= 2);
    const double strict_wer = word_error_rate(std::string(kDefaultText) + " " + kPangram, text);
    CHECK_MSG(wer == 0.0 && strict_wer == 0.0, text << " strict " << strict_wer);
}

} // namespace

int main() {
    std::cout << "Running " << registry().size() << " Arcane Voice P2E tests (AVX2 runtime="
              << (simd::has_avx2_fma_f16c() ? "yes" : "no") << ")\n";
    size_t passed = 0, failed = 0, skipped = 0;
    for (const auto& t : registry()) {
        try {
            t.fn();
            ++passed;
            std::cout << "[PASS] " << t.name << "\n";
        } catch (const Skip& e) {
            ++skipped;
            std::cout << "[SKIPPED] " << t.name << ": " << e.what() << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << t.name << ": " << e.what() << "\n";
        }
        std::cout.flush();
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed, " << skipped << " skipped, "
              << registry().size() << " total; " << g_checks << " checks\n";
    return failed == 0 ? 0 : 1;
}
