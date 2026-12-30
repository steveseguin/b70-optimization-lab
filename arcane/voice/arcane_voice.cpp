// arcane/voice/arcane_voice.cpp
// Standalone Arcane Voice CLI: G2P, Silero VAD v6.3, Kokoro-82M TTS and Whisper STT on the CPU.
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror arcane/voice/arcane_voice.cpp -o arcane_voice -pthread
// (AVX2 kernels use per-function target attributes + runtime CPUID dispatch; or use CMakeLists.txt).

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <csignal>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#endif

#include "audio_io.hpp"
#include "g2p_en.hpp"
#include "stt_whisper.hpp"
#include "tts_kokoro.hpp"
#include "vad_silero.hpp"
#include "voice_server.hpp"

namespace {

using namespace arcane::voice;

#ifdef _WIN32
// The console callback runs on a separate Windows thread. Signal the serving
// thread, which owns the models and joins the HTTP workers before returning.
struct ConsoleStop {
    static const win::Handle requested, stopped;
    static BOOL WINAPI control(DWORD reason) {
        if (reason != CTRL_C_EVENT && reason != CTRL_BREAK_EVENT && reason != CTRL_CLOSE_EVENT) return FALSE;
        ::SetEvent(requested.fd);
        // Windows terminates a closing console process when its handler returns.
        if (reason == CTRL_CLOSE_EVENT) ::WaitForSingleObject(stopped.fd, 4000);
        return TRUE;
    }
    ConsoleStop() {
        if (!requested.fd || !stopped.fd || !::SetConsoleCtrlHandler(control, TRUE))
            throw std::runtime_error("cannot install console shutdown handler");
    }
    void wait() const {
        if (::WaitForSingleObject(requested.fd, INFINITE) != WAIT_OBJECT_0)
            throw std::runtime_error("console shutdown wait failed");
    }
    ~ConsoleStop() {
        ::SetEvent(stopped.fd);
        ::SetConsoleCtrlHandler(control, FALSE);
    }
};
const win::Handle ConsoleStop::requested(::CreateEventW(nullptr, TRUE, FALSE, nullptr));
const win::Handle ConsoleStop::stopped(::CreateEventW(nullptr, TRUE, FALSE, nullptr));

std::string windows_weights_dir() {
    std::wstring exe(32768, L'\0');
    const DWORD count = ::GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
    if (!count || count >= exe.size()) throw std::runtime_error("could not locate voice executable");
    exe.resize(count);
    return (std::filesystem::path(exe).parent_path() / "voice-data").string();
}
#endif
using Clock = std::chrono::steady_clock;

constexpr const char* kDefaultText = "Hello world, this is Arcane Voice running completely bare metal.";
constexpr const char* kPangram = "The quick brown fox jumps over the lazy dog near the river bank.";

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Args {
    bool vad = false, g2p = false, tts = false, stt = false, verify = false;
    bool serve = false, allow_private_network = false;
    std::string text, in, out, dict;
    std::string voice = "af_heart";
#ifdef _WIN32
    std::string weights_dir = windows_weights_dir();
#else
    std::string weights_dir = "/mnt/raid-models/models/voice";
#endif
    std::string stt_model = "whisper-tiny-en", language;
    double stt_min_rms = 0.0;
    std::string host = "127.0.0.1", cors_origins, auth_token_file;
    int port = 0;
    size_t max_ws_sessions = 4, max_tts_queue = 8;
    size_t stt_threads = std::clamp<size_t>(tts::detail::physical_core_count(), 4, 16);
    size_t tts_threads = std::clamp<size_t>(tts::detail::physical_core_count(), 4, 16);
    double speed = 1.0;
    uint64_t seed = 0;
    size_t threads = 0;
    size_t repeat = 1;
};

void print_usage(std::FILE* f) {
    std::fputs(
        "arcane-voice: CPU voice activity detection, text-to-speech and speech-to-text\n\n"
        "Modes (one or more):\n"
        "  --vad                 Silero VAD v6.3 over --in FILE.wav (without --in: built-in test signal)\n"
        "  --g2p                 print normalized text, IPA and Kokoro token ids for --text\n"
        "  --tts                 synthesize --text to --out as 24 kHz PCM16 WAV\n"
        "  --stt                 transcribe --in FILE.wav; with --text, also report the word error rate\n"
        "  --verify              check the staged weights end to end; exit status 1 on failure\n"
#ifdef _WIN32
        "  --serve               run HTTP/1.1 + WebSocket server until Ctrl+C or Ctrl+Break\n\n"
#else
        "  --serve               run HTTP/1.1 + WebSocket server until SIGINT/SIGTERM\n\n"
#endif
        "Server options (--serve):\n"
        "  --host HOST           bind host, default 127.0.0.1\n"
        "  --port N              bind port (0 = ephemeral), default 0\n"
        "  --cors-origins LIST   comma-separated exact origins or '*'\n"
        "  --allow-private-network  allow Private Network Access (needs explicit --cors-origins)\n"
#ifdef _WIN32
        "  --auth-token-file F   private file for this user, SYSTEM and Administrators only\n"
        "                        (or ARCANE_STUDIO_TOKEN env)\n"
#else
        "  --auth-token-file F   0600 token file (or ARCANE_STUDIO_TOKEN env)\n"
#endif
        "  --max-ws-sessions N   max concurrent WebSocket sessions, default 4\n"
        "  --max-tts-queue N     max queued TTS requests, default 8\n"
        "  --stt-threads N       Whisper worker threads in --serve, default: physical cores (4..16)\n"
        "  --tts-threads N       Kokoro worker threads in --serve, default: physical cores (4..16)\n"
        "  --stt-min-rms X       return no text for manual (vad off) commits quieter than this RMS,\n"
        "                        in [0, 1), default 0 = off; 0.001 (-60 dBFS) skips an idle microphone\n\n"
        "Options:\n"
        "  --text STRING         input text\n"
        "  --in FILE.wav         input audio for --vad and --stt (any rate; resampled to 16 kHz)\n"
        "  --out FILE.wav        output audio for --tts\n"
        "  --voice NAME          af_heart (default), af_bella, am_adam\n"
        "  --speed X             0.25 to 4.0, default 1.0\n"
#ifdef _WIN32
        "  --weights-dir DIR     default voice-data beside arcane-voice.exe\n"
#else
        "  --weights-dir DIR     default /mnt/raid-models/models/voice\n"
#endif
        "  --stt-model NAME      Whisper directory: a name under --weights-dir, or a path with a separator;\n"
        "                        default whisper-tiny-en\n"
        "  --language CODE       spoken language for --stt and the --serve default: a code (fr), an English\n"
        "                        name (french) or auto; default auto, or en with an English-only model\n"
        "  --dict FILE.tsv       custom pronunciations (word<TAB>ARPAbet or IPA)\n"
        "  --threads N           default: half the logical CPUs, up to 16\n"
        "  --seed N              excitation noise seed, default 0\n"
        "  --repeat N            run --tts / --stt N times and report every run\n",
        f);
}

template <class T>
T parse_number(std::string_view opt, const std::string& s) {
    T v{};
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size()) {
        throw UsageError(std::string(opt) + ": invalid number '" + s + "'");
    }
    return v;
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string_view raw = argv[i];
        const size_t eq = raw.find('=');
        const std::string_view name = raw.substr(0, eq);
        const bool has_inline = eq != std::string_view::npos;
        const bool is_flag = name == "--vad" || name == "--g2p" || name == "--tts" || name == "--stt" ||
                             name == "--verify" || name == "--serve" || name == "--allow-private-network";
        if (is_flag) {
            if (has_inline) throw UsageError(std::string(name) + " does not take a value");
            if (name == "--vad") a.vad = true;
            else if (name == "--g2p") a.g2p = true;
            else if (name == "--tts") a.tts = true;
            else if (name == "--stt") a.stt = true;
            else if (name == "--serve") a.serve = true;
            else if (name == "--allow-private-network") a.allow_private_network = true;
            else a.verify = true;
            continue;
        }
        auto value = [&]() -> std::string {
            if (has_inline) return std::string(raw.substr(eq + 1));
            if (i + 1 >= argc) throw UsageError(std::string(name) + ": missing value");
            const std::string_view next = argv[i + 1];
            // A bare flag-looking token ("--verify", "-h") after a space is a missing value,
            // not a string argument. Explicit "--text=--verify" remains unambiguous.
            const bool looks_flag = next.size() >= 2 && next[0] == '-' &&
                                    (next[1] == '-' || (next[1] >= 'A' && next[1] <= 'Z') ||
                                     (next[1] >= 'a' && next[1] <= 'z'));
            if (looks_flag) throw UsageError(std::string(name) + ": missing value before '" + std::string(next) + "'");
            ++i;
            return std::string(next);
        };
        if (name == "--text") a.text = value();
        else if (name == "--in") {
            a.in = value();
            if (a.in.empty()) throw UsageError("--in: empty path");
        }
        else if (name == "--out") a.out = value();
        else if (name == "--voice") a.voice = value();
        else if (name == "--weights-dir") a.weights_dir = value();
        else if (name == "--stt-model") {
            a.stt_model = value();
            if (a.stt_model.empty()) throw UsageError("--stt-model must not be empty");
        }
        else if (name == "--language") a.language = value();
        else if (name == "--stt-min-rms") {
            a.stt_min_rms = parse_number<double>(name, value());
            if (!(a.stt_min_rms >= 0.0 && a.stt_min_rms < 1.0)) throw UsageError("--stt-min-rms must be in [0, 1)");
        }
        else if (name == "--dict") a.dict = value();
        else if (name == "--speed") a.speed = parse_number<double>(name, value());
        else if (name == "--seed") a.seed = parse_number<uint64_t>(name, value());
        else if (name == "--threads") a.threads = parse_number<size_t>(name, value());
        else if (name == "--repeat") a.repeat = parse_number<size_t>(name, value());
        else if (name == "--host") {
            a.host = value();
            if (a.host.empty()) throw UsageError("--host must not be empty");
        }
        else if (name == "--port") {
            const long long p = parse_number<long long>(name, value());
            if (p < 0 || p > 65535) throw UsageError("--port must be between 0 and 65535");
            a.port = static_cast<int>(p);
        }
        else if (name == "--cors-origins") a.cors_origins = value();
        else if (name == "--auth-token-file") {
            a.auth_token_file = value();
            if (a.auth_token_file.empty()) throw UsageError("--auth-token-file must not be empty");
        }
        else if (name == "--max-ws-sessions") a.max_ws_sessions = parse_number<size_t>(name, value());
        else if (name == "--max-tts-queue") a.max_tts_queue = parse_number<size_t>(name, value());
        else if (name == "--stt-threads") a.stt_threads = parse_number<size_t>(name, value());
        else if (name == "--tts-threads") a.tts_threads = parse_number<size_t>(name, value());
        else throw UsageError("unknown option '" + std::string(name) + "'");
    }
    if (!(a.vad || a.g2p || a.tts || a.stt || a.verify || a.serve)) {
        throw UsageError("choose --vad, --g2p, --tts, --stt, --verify or --serve");
    }
    if (a.serve) {
        if (a.vad || a.g2p || a.tts || a.stt || a.verify) throw UsageError("--serve cannot be combined with other modes");
        if (a.max_ws_sessions == 0) throw UsageError("--max-ws-sessions must be at least 1");
        if (a.stt_threads == 0 || a.stt_threads > 256 || a.tts_threads == 0 || a.tts_threads > 256) {
            throw UsageError("--stt-threads and --tts-threads must be in [1, 256]");
        }
        server::ServerConfig scfg;
        scfg.cors_origins = a.cors_origins;
        scfg.allow_private_network = a.allow_private_network;
        scfg.max_ws_sessions = a.max_ws_sessions;
        try {
            server::validate_config(scfg);
        } catch (const std::exception& e) {
            throw UsageError(e.what());
        }
        return a;
    }
    if (a.tts && a.out.empty()) throw UsageError("--tts needs --out FILE.wav");
    if (a.tts && a.text.empty()) throw UsageError("--tts needs --text");
    if (a.stt && a.in.empty()) throw UsageError("--stt needs --in FILE.wav");
    if (a.repeat == 0) throw UsageError("--repeat must be at least 1");
    if (a.threads > 256) throw UsageError("--threads must be at most 256");
    if (!(a.speed >= 0.25 && a.speed <= 4.0)) throw UsageError("--speed must be between 0.25 and 4.0");
    // Combined --tts and --vad/--stt must never truncate the input recording via --out,
    // and must fail on a missing --in before synthesizing or writing --out.
    if (a.tts && !a.in.empty() && !a.out.empty()) {
        std::error_code ec_in, ec_out;
        const bool in_exists = std::filesystem::exists(a.in, ec_in);
        if (ec_in && ec_in != std::errc::no_such_file_or_directory) {
            throw UsageError("cannot check --in path: " + ec_in.message());
        }
        if (!in_exists) throw UsageError("--in file does not exist: " + a.in);
        const bool out_exists = std::filesystem::exists(a.out, ec_out);
        if (ec_out && ec_out != std::errc::no_such_file_or_directory) {
            throw UsageError("cannot check --out path: " + ec_out.message());
        }
        if (out_exists) {
            std::error_code ec;
            const bool same = std::filesystem::equivalent(a.in, a.out, ec);
            if (ec && ec != std::errc::no_such_file_or_directory) {
                throw UsageError("cannot compare --in and --out paths: " + ec.message());
            }
            if (same) throw UsageError("--out must not be the same file as --in (refusing to overwrite input)");
        }
        std::error_code ec_canon_in, ec_canon_out;
        const std::filesystem::path canon_in = std::filesystem::weakly_canonical(a.in, ec_canon_in);
        const std::filesystem::path canon_out = std::filesystem::weakly_canonical(a.out, ec_canon_out);
        if (ec_canon_in || ec_canon_out) throw UsageError("cannot resolve --in and --out paths");
        if (canon_in == canon_out) {
            throw UsageError("--out must not be the same file as --in (refusing to overwrite input)");
        }
    }
    return a;
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Levels {
    double peak = 0.0, rms = 0.0;
    size_t bad = 0; // NaN / Inf
};

Levels measure(const std::vector<float>& x) {
    Levels l;
    double e = 0.0;
    for (float v : x) {
        if (!std::isfinite(v)) { ++l.bad; continue; }
        l.peak = std::max(l.peak, std::fabs(static_cast<double>(v)));
        e += static_cast<double>(v) * static_cast<double>(v);
    }
    if (!x.empty()) l.rms = std::sqrt(e / static_cast<double>(x.size()));
    return l;
}

// Staged directory retains its historical name; the checkpoint inside is official Silero VAD v6.3.
std::string silero_path(const Args& a) { return a.weights_dir + "/silero-vad-v5/silero_vad_16k.safetensors"; }

g2p::G2P load_g2p(const Args& a) {
    const auto t0 = Clock::now();
    g2p::G2P g;
    const size_t n = g.load_cmudict(a.weights_dir + "/cmudict/cmudict.dict");
    if (!a.dict.empty()) g.load_custom_tsv(a.dict);
    std::printf("g2p: %zu CMUdict pronunciations, %zu custom, loaded in %.0f ms\n", n, g.custom_size(), ms_since(t0));
    return g;
}

std::unique_ptr<tts::KokoroTTS> load_kokoro(const Args& a) {
    const auto t0 = Clock::now();
    tts::KokoroOptions opt;
    opt.threads = a.threads;
    auto m = std::make_unique<tts::KokoroTTS>(a.weights_dir + "/kokoro-82m", opt);
    m->load_voice(a.voice);
    std::printf("kokoro: %zu/%zu tensors bound, %zu weight-norm pairs fused, %zu threads, loaded in %.0f ms\n",
                m->tensors_used(), m->tensors_total(), m->weight_norm_pairs(), m->threads(), ms_since(t0));
    for (const auto& n : m->unused_tensors()) std::printf("kokoro: not used for synthesis: %s\n", n.c_str());
    return m;
}

// A bare name is looked up in the weights directory; anything with a separator is a path.
std::string whisper_dir(const Args& a) {
    const std::filesystem::path p(a.stt_model);
    if (p.has_parent_path() || a.stt_model == "." || a.stt_model == "..") return a.stt_model;
    return a.weights_dir + "/" + a.stt_model;
}

// Rejects a language the checkpoint does not know. Reads only its configuration files, so this
// runs before any weights are loaded.
void check_language(const Args& a) {
    if (a.language.empty()) return;
    const stt::WhisperConfig c = stt::WhisperConfig::load(whisper_dir(a));
    try {
        (void)c.resolve_language(a.language);
    } catch (const std::invalid_argument& e) {
        throw UsageError(std::string("--language: ") + e.what());
    }
}

std::unique_ptr<stt::WhisperSTT> load_whisper(const Args& a) {
    const auto t0 = Clock::now();
    auto m = std::make_unique<stt::WhisperSTT>(whisper_dir(a), stt::WhisperOptions{a.threads});
    std::printf("whisper: %s (%s), %zu languages, %zu mel bins\n", m->name().c_str(),
                m->config().multilingual ? "multilingual" : "English-only",
                m->config().multilingual ? m->config().languages.size() : size_t{1}, m->config().n_mels);
    std::printf("whisper: %zu tensors bound, %zu parameters, %zu threads, loaded in %.0f ms\n", m->tensors(),
                m->parameters(), m->threads(), ms_since(t0));
    return m;
}

// Scores consecutive 512-sample windows (the tail is zero-padded).
std::vector<float> score_audio(vad::SileroV5Runner& runner, const std::vector<float>& pcm) {
    constexpr size_t kW = vad::SileroV5Runner::kWindow;
    std::vector<float> scores;
    runner.reset_state();
    for (size_t pos = 0; pos < pcm.size(); pos += kW) {
        float frame[kW] = {};
        std::copy_n(pcm.data() + pos, std::min(kW, pcm.size() - pos), frame);
        std::string err;
        const float p = runner.infer_frame(frame, kW, &err);
        if (!err.empty()) throw std::runtime_error(err);
        scores.push_back(p);
    }
    return scores;
}

struct ScoreStats {
    float mean = 0.0f, max = 0.0f;
};

ScoreStats stats(const std::vector<float>& s) {
    ScoreStats r;
    for (float v : s) {
        r.mean += v;
        r.max = std::max(r.max, v);
    }
    if (!s.empty()) r.mean /= static_cast<float>(s.size());
    return r;
}

std::vector<float> make_tone(double hz, double seconds, float amp) {
    std::vector<float> x(static_cast<size_t>(seconds * 16000.0));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = amp * static_cast<float>(std::sin(2.0 * 3.14159265358979323846 * hz * static_cast<double>(i) / 16000.0));
    }
    return x;
}

void run_vad(const Args& a) {
    vad::SileroV5Runner runner;
    runner.load(silero_path(a));
    if (a.in.empty()) {
        for (const auto& [name, pcm] : {std::pair{"silence", std::vector<float>(32000, 0.0f)},
                                        std::pair{"300 Hz tone", make_tone(300.0, 2.0, 0.5f)}}) {
            const ScoreStats s = stats(score_audio(runner, pcm));
            std::printf("vad: %-12s mean %.4f  max %.4f\n", name, static_cast<double>(s.mean), static_cast<double>(s.max));
        }
        std::printf("vad: pass --in FILE.wav to score a recording\n");
        return;
    }
    const WavData wav = read_wav(a.in);
    std::vector<float> pcm = wav.samples;
    if (wav.sample_rate != 16000) pcm = resample_kaiser(pcm, wav.sample_rate, 16000);
    const auto t0 = Clock::now();
    const std::vector<float> scores = score_audio(runner, pcm);
    const double ms = ms_since(t0);

    constexpr float kOn = 0.5f, kOff = 0.35f; // hysteresis
    constexpr size_t kMinSilence = 4;         // windows, ~128 ms
    constexpr double kStep = 0.032;
    bool open = false;
    size_t start = 0, quiet = 0, segments = 0;
    const double duration_s = static_cast<double>(pcm.size()) / 16000.0; // actual resampled duration
    auto close = [&](size_t end) {
        // The final 512-sample window is zero-padded: never report past actual EOF.
        const double t0 = std::min(static_cast<double>(start) * kStep, duration_s);
        const double t1 = std::max(t0, std::min(static_cast<double>(end) * kStep, duration_s));
        std::printf("vad: speech %7.2f s - %7.2f s\n", t0, t1);
        open = false;
        ++segments;
    };
    for (size_t i = 0; i < scores.size(); ++i) {
        if (!open && scores[i] >= kOn) { open = true; start = i; quiet = 0; }
        if (!open) continue;
        quiet = scores[i] < kOff ? quiet + 1 : 0;
        if (quiet == kMinSilence) close(i + 1 - quiet);
    }
    if (open) close(scores.size() - quiet);
    const ScoreStats s = stats(scores);
    std::printf("vad: %zu segment(s), %zu windows, mean %.4f, max %.4f, %.1f us per 32 ms window\n", segments,
                scores.size(), static_cast<double>(s.mean), static_cast<double>(s.max),
                scores.empty() ? 0.0 : ms * 1000.0 / static_cast<double>(scores.size()));
}

void run_g2p(const Args& a, const g2p::G2P& g) {
    const std::string text = a.text.empty() ? kDefaultText : a.text;
    const auto vocab = tts::detail::read_json_file(a.weights_dir + "/kokoro-82m/config.json");
    const tts::KokoroTokenizer tok(vocab.at("vocab"));
    const std::string ipa = g.text_to_ipa(text);
    const auto enc = tok.encode(ipa);
    std::printf("text:       %s\nnormalized: %s\nipa:        %s\nphonemes:   %s\ntokens:     [", text.c_str(),
                g.normalize_text(text).c_str(), ipa.c_str(), tts::KokoroTokenizer::to_kokoro_phonemes(ipa).c_str());
    for (size_t i = 0; i < enc.ids.size(); ++i) std::printf("%s%d", i ? ", " : "", enc.ids[i]);
    std::printf("] (%zu)\n", enc.ids.size());
    for (const auto& d : enc.dropped) std::printf("warning: '%s' is not in the Kokoro vocab, dropped\n", d.c_str());
}

void run_tts(const Args& a, const g2p::G2P& g, tts::KokoroTTS& model) {
    tts::SynthOptions opt;
    opt.speed = static_cast<float>(a.speed);
    opt.seed = a.seed;
    tts::SynthResult r;
    for (size_t i = 0; i < a.repeat; ++i) {
        r = model.synthesize_text(g, a.text, a.voice, opt);
        const auto& t = r.timings;
        std::printf("tts: run %zu: %.1f ms for %.3f s of audio, RTF %.4f "
                    "(bert %.1f, prosody %.1f, decoder %.1f, generator %.1f)\n",
                    i + 1, t.total_ms, r.seconds(), t.total_ms / 1000.0 / r.seconds(), t.bert_ms, t.prosody_ms,
                    t.decoder_ms, t.generator_ms);
    }
    for (const auto& d : r.dropped) std::printf("warning: '%s' is not in the Kokoro vocab, dropped\n", d.c_str());
    const Levels l = measure(r.samples);
    write_wav_pcm16(a.out, r.samples, r.sample_rate, 1);
    std::printf("tts: %s\n", r.phonemes.c_str());
    std::printf("tts: wrote %s: %zu samples @ %u Hz, %zu tokens, peak %.4f, rms %.4f, non-finite %zu\n", a.out.c_str(),
                r.samples.size(), r.sample_rate, r.tokens, l.peak, l.rms, l.bad);
}

void print_stt_timing(const char* label, const stt::Transcript& r) {
    const auto& t = r.timings;
    std::printf("%s: %.1f ms for %.3f s of audio, RTF %.4f (mel %.1f, encoder %.1f, decoder %.1f, %zu tokens)\n", label,
                t.total_ms, r.audio_s, t.total_ms / 1000.0 / r.audio_s, t.mel_ms, t.encoder_ms, t.decoder_ms,
                r.tokens.size());
}

void run_stt(const Args& a, stt::WhisperSTT& model) {
    const WavData wav = read_wav(a.in);
    if (wav.samples.empty()) throw std::runtime_error("no audio samples in " + a.in);
    const auto t0 = Clock::now();
    const std::vector<float> pcm = resample_kaiser(wav.samples, wav.sample_rate, 16000);
    if (pcm.empty() || !(static_cast<double>(pcm.size()) / 16000.0 > 0.0)) {
        throw std::runtime_error("resampled audio is empty (input recording too short): " + a.in);
    }
    std::printf("stt: %s: %zu samples @ %u Hz, resampled to 16 kHz in %.1f ms\n", a.in.c_str(), wav.samples.size(),
                wav.sample_rate, ms_since(t0));
    stt::Transcript r;
    stt::TranscribeOptions opt;
    opt.language = a.language;
    for (size_t i = 0; i < a.repeat; ++i) {
        r = model.transcribe(pcm, opt);
        if (!(r.audio_s > 0.0) || !std::isfinite(r.audio_s)) {
            throw std::runtime_error("non-positive STT audio duration");
        }
        print_stt_timing(("stt: run " + std::to_string(i + 1)).c_str(), r);
    }
    for (const auto& s : r.segments) std::printf("stt: [%7.2f s - %7.2f s] %s\n", s.start_s, s.end_s, s.text.c_str());
    if (model.config().multilingual) {
        std::printf("stt: language %s (%.3f), no-speech %.3f, mean log-probability %.3f%s\n",
                    r.language.empty() ? "unknown" : r.language.c_str(), static_cast<double>(r.language_prob),
                    static_cast<double>(r.no_speech_prob), static_cast<double>(r.avg_logprob),
                    r.suppressed ? ", no words" : "");
    }
    if (!a.text.empty()) {
        std::printf("stt: word error rate %.4f strict, %.4f ignoring compound spelling\n",
                    stt::word_error_rate(a.text, r.text),
                    stt::word_error_rate(a.text, r.text, stt::Compounds::joined_or_split));
    }
    std::printf("text: %s\n", r.text.c_str());
}

// End-to-end check of the staged weights. Synthesized speech doubles as the positive sample
// for the VAD and as the reference for Whisper, so the networks are checked against each other.
bool run_verify(const Args& a, const g2p::G2P& g, tts::KokoroTTS& model, stt::WhisperSTT& whisper) {
    bool all_ok = true;
    auto check = [&](bool ok, const char* what, double value) {
        std::printf("[%s] %s (%.4f)\n", ok ? "PASS" : "FAIL", what, value);
        all_ok = all_ok && ok;
    };
    vad::SileroV5Runner runner;
    runner.load(silero_path(a));
    check(runner.ready(), "silero: all 15 tensors bound", static_cast<double>(runner.required_tensors().size()));
    const ScoreStats quiet = stats(score_audio(runner, std::vector<float>(32000, 0.0f)));
    check(quiet.max < 0.1f, "silero: silence scores below 0.1, max", static_cast<double>(quiet.max));

    check(model.tensors_total() == 548 && model.tensors_used() == 546 &&
              model.unused_tensors() ==
                  (std::vector<std::string>{"bert.module.pooler.bias", "bert.module.pooler.weight"}),
          "kokoro: exact tensor allowlist (548 total, 546 bound, only BERT pooler unused)",
          static_cast<double>(model.tensors_used()));
    const tts::SynthResult r = model.synthesize_text(g, kDefaultText, a.voice);
    const Levels l = measure(r.samples);
    check(r.dropped.empty(), "kokoro: phonemes missing from vocab", static_cast<double>(r.dropped.size()));
    check(l.bad == 0, "kokoro: non-finite samples", static_cast<double>(l.bad));
    check(r.seconds() > 2.5 && r.seconds() < 6.0, "kokoro: duration between 2.5 and 6 s", r.seconds());
    check(l.rms > 0.01 && l.rms < 0.5, "kokoro: rms between 0.01 and 0.5", l.rms);
    check(l.peak > 0.05 && l.peak <= 1.5, "kokoro: peak between 0.05 and 1.5", l.peak);
    const tts::SynthResult again = model.synthesize_text(g, kDefaultText, a.voice);
    check(again.samples == r.samples, "kokoro: repeat run is bit-identical, samples", static_cast<double>(again.samples.size()));
    const ScoreStats speech = stats(score_audio(runner, resample_kaiser(r.samples, r.sample_rate, 16000)));
    check(speech.max > 0.9f && speech.mean > 0.5f, "silero: synthesized speech detected, mean", static_cast<double>(speech.mean));
    std::printf("kokoro: %.1f ms, RTF %.4f\n", again.timings.total_ms, again.timings.total_ms / 1000.0 / again.seconds());

    if (whisper.name() == "whisper-tiny-en") {
        check(whisper.tensors() == 167 && whisper.parameters() == 37760256,
              "whisper: all 167 tensors bound, 37760256 parameters", static_cast<double>(whisper.tensors()));
    } else {
        const auto& c = whisper.config();
        check(whisper.tensors() == 11 + 15 * c.encoder_layers + 24 * c.decoder_layers, "whisper: all tensors bound",
              static_cast<double>(whisper.tensors()));
    }
    stt::TranscribeOptions english; // the reference sentences are English
    english.language = "en";
    for (const auto& [text, limit] : {std::pair{kDefaultText, 0.25}, std::pair{kPangram, 0.15}}) {
        const bool reuse_default = std::string_view(text) == kDefaultText;
        const tts::SynthResult extra = reuse_default ? tts::SynthResult{} : model.synthesize_text(g, text, a.voice);
        const auto& spoken = reuse_default ? r : extra;
        const std::vector<float> pcm = resample_kaiser(spoken.samples, spoken.sample_rate, 16000);
        const stt::Transcript heard = whisper.transcribe(pcm, english);
        // Whisper writes "riverbank" where the pangram has "river bank"; that is not a hearing error.
        const double wer = stt::word_error_rate(text, heard.text, stt::Compounds::joined_or_split);
        std::printf("round trip: said  \"%s\"\nround trip: heard \"%s\"\n", text, heard.text.c_str());
        std::printf("round trip: word error rate %.4f strict, %.4f ignoring compound spelling\n",
                    stt::word_error_rate(text, heard.text), wer);
        print_stt_timing("whisper", heard);
        check(wer <= limit, limit > 0.2 ? "round trip: WER ignoring compound spelling at most 0.25"
                                        : "round trip: WER ignoring compound spelling at most 0.15", wer);
        check(whisper.transcribe(pcm, english).tokens == heard.tokens, "whisper: repeat run gives identical tokens, count",
              static_cast<double>(heard.tokens.size()));
    }
    std::printf("verify: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
            print_usage(stdout);
            return 0;
        }
        const Args a = parse_args(argc, argv);
        if (a.serve) {
            server::ServerConfig scfg;
            scfg.host = a.host;
            scfg.port = static_cast<uint16_t>(a.port);
            scfg.weights_dir = a.weights_dir;
            scfg.cors_origins = a.cors_origins;
            scfg.allow_private_network = a.allow_private_network;
            scfg.auth_token_file = a.auth_token_file;
            scfg.max_ws_sessions = a.max_ws_sessions;
            scfg.max_tts_queue = a.max_tts_queue;
            scfg.stt_threads = a.stt_threads;
            scfg.tts_threads = a.tts_threads;
            scfg.stt_language = a.language;
            scfg.stt_min_rms = static_cast<float>(a.stt_min_rms);

            // Validate token file and server config before loading model weights.
            try {
                if (!a.auth_token_file.empty()) server::VoiceServer::validate_token_file(a.auth_token_file);
                server::validate_config(scfg);
            } catch (const std::exception& e) {
                throw UsageError(e.what());
            }
            check_language(a);

#ifdef _WIN32
            ConsoleStop stop;
#else
            // Block SIGINT/SIGTERM in the main thread BEFORE loading any models or spawning
            // worker/accept threads so every thread inherits a blocked mask and signals are
            // consumed synchronously via sigwait() (no async signal handler races).
            sigset_t sig_set;
            ::sigemptyset(&sig_set);
            ::sigaddset(&sig_set, SIGINT);
            ::sigaddset(&sig_set, SIGTERM);
            if (::pthread_sigmask(SIG_BLOCK, &sig_set, nullptr) != 0) {
                throw std::runtime_error("pthread_sigmask(SIG_BLOCK) failed");
            }
            struct sigaction sa_pipe{};
            sa_pipe.sa_handler = SIG_IGN;
            ::sigemptyset(&sa_pipe.sa_mask);
            if (::sigaction(SIGPIPE, &sa_pipe, nullptr) != 0) {
                throw std::runtime_error("sigaction(SIGPIPE) failed");
            }

#endif
            g2p::G2P g = load_g2p(a);
            Args ka = a;
            ka.threads = a.tts_threads;
            std::unique_ptr<tts::KokoroTTS> model = load_kokoro(ka);
            Args sa = a;
            sa.threads = a.stt_threads;
            std::unique_ptr<stt::WhisperSTT> whisper = load_whisper(sa);
            vad::SileroV5Runner silero;
            silero.load(silero_path(a));
            if (!silero.ready()) throw std::runtime_error("silero VAD failed to load all tensors");

            server::VoiceServer srv(scfg, &g, model.get(), whisper.get(), &silero);
            try {
                // Validates server config and auth token file, then binds/listens.
                srv.start();
            } catch (...) {
                srv.stop();
                throw;
            }
            std::printf("listening: %s\n", srv.url().c_str());
            std::fflush(stdout);

#ifdef _WIN32
            stop.wait();
            srv.stop();
#else
            int sig = 0;
            int sr;
            do { sr = ::sigwait(&sig_set, &sig); } while (sr == EINTR);
            srv.stop();
            if (sr != 0) throw std::runtime_error("sigwait failed: " + std::string(std::strerror(sr)));
#endif
            return 0;
        }
        if (a.stt) check_language(a);
        g2p::G2P g;
        std::unique_ptr<tts::KokoroTTS> model;
        if (a.g2p || a.tts || a.verify) g = load_g2p(a);
        if (a.tts || a.verify) model = load_kokoro(a);
        if (a.g2p) run_g2p(a, g);
        if (a.vad) run_vad(a);
        if (a.tts) run_tts(a, g, *model);
        std::unique_ptr<stt::WhisperSTT> whisper;
        if (a.stt || a.verify) whisper = load_whisper(a);
        if (a.stt) run_stt(a, *whisper);
        if (a.verify && !run_verify(a, g, *model, *whisper)) return 1;
        return 0;
    } catch (const UsageError& e) {
        std::fprintf(stderr, "arcane-voice: %s\n\n", e.what());
        print_usage(stderr);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arcane-voice: error: %s\n", e.what());
        return 1;
    }
}
