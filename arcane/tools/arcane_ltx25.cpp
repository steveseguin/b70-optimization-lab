// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// arcane/tools/arcane_ltx25.cpp — LTX 2.5 text to video and audio on 4 or 6 cards, from a file of prompt tokens.
//
// Links only the four LTX 2.5 translation units: src/models/ltx25_tu.cpp, ltx25_dit_tu.cpp, ltx25_upscaler_audio_tu.cpp and
// ltx25_video_vae_tu.cpp. This file compiles no kernel and reads only the cached B70_PROF diagnostic flag. The factories refuse a card that does
// not report its free memory, so the caller must set ZES_ENABLE_SYSMAN=1 where the driver needs it.
//
//   arcane_ltx25 --model-dir DIR --tokens-file FILE --out PREFIX [--json FILE]
//
// Exit codes: 0 done, 1 failed, 2 bad command line, 128 + N stopped by signal N.
#include "ltx25_e2e.hpp"
#include <sycl/sycl.hpp>

// Admission uses the real model planners, but this tool still compiles no device kernels.
#define B70_SHARED_HOST_ONLY
#include "ltx25_audio_vae.hpp"
#include "ltx25_model.hpp"
#include "ltx25_text_enc.hpp"
#include "ltx25_video_vae.hpp"
#undef B70_SHARED_HOST_ONLY

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
namespace lx = b70::ltx25;
using Clock = std::chrono::steady_clock;

bool ltx25_cli_prof_on() noexcept {
    return lx::ltx25_dev_prof_enabled();
}

constexpr const char* kVersion = "0.1.0";
constexpr uint64_t kVramReserveBytes = uint64_t{1} << 30;
constexpr int kMaxPromptTokens = 1024;
constexpr int kGemmaVocab = 262144;
// The decoder keeps two FP32 copies of the video in host memory, so this bounds them at 4 GiB together.
constexpr size_t kMaxRgbElems = size_t{1} << 29;

struct CliError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Cancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------------------------------------------------------------
// Cancellation: the handler only sets a flag. The work stops at the next step boundary, waits for the cards and frees them.
// ---------------------------------------------------------------------------------------------------------------------
std::atomic<int> g_signal{0};
static_assert(std::atomic<int>::is_always_lock_free, "signal flag must be lock-free");

extern "C" void on_signal(int sig) { g_signal.store(sig, std::memory_order_relaxed); }

void install_signal_handlers() {
    struct sigaction action {};
    action.sa_handler = on_signal;
    ::sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;
    for (const int sig : {SIGTERM, SIGINT}) (void)::sigaction(sig, &action, nullptr);
}

void check_cancel() {
    const int sig = g_signal.load(std::memory_order_relaxed);
    if (sig != 0) throw Cancelled("stopped by signal " + std::to_string(sig));
}

// ---------------------------------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------------------------------------------------
class Sha256 {
public:
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        bytes_ += n;
        if (fill_ != 0) {
            const size_t take = std::min(n, block_.size() - fill_);
            std::memcpy(block_.data() + fill_, p, take);
            fill_ += take;
            p += take;
            n -= take;
            if (fill_ < block_.size()) return;
            compress(block_.data());
            fill_ = 0;
        }
        for (; n >= block_.size(); p += block_.size(), n -= block_.size()) compress(p);
        if (n != 0) std::memcpy(block_.data(), p, n);
        fill_ = n;
    }

    std::string hex() {
        const uint64_t bits = bytes_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (fill_ != 56) update(&zero, 1);
        std::array<uint8_t, 8> length{};
        for (size_t i = 0; i < 8; ++i) length[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(length.data(), length.size());
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        for (const uint32_t word : h_)
            for (int shift = 28; shift >= 0; shift -= 4) out += kHex[(word >> shift) & 15u];
        return out;
    }

private:
    void compress(const uint8_t* p) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        const auto rotr = [](uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); };
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i)
            w[i] = uint32_t{p[4 * i]} << 24 | uint32_t{p[4 * i + 1]} << 16 | uint32_t{p[4 * i + 2]} << 8 | uint32_t{p[4 * i + 3]};
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::array<uint32_t, 8> s = h_;
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t e = s[4], a = s[0];
            const uint32_t t1 = s[7] + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & s[5]) ^ (~e & s[6])) + kK[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & s[1]) ^ (a & s[2]) ^ (s[1] & s[2]));
            s = {t1 + t2, s[0], s[1], s[2], s[3] + t1, s[4], s[5], s[6]};
        }
        for (size_t i = 0; i < 8; ++i) h_[i] += s[i];
    }

    std::array<uint32_t, 8> h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::array<uint8_t, 64> block_{};
    size_t fill_ = 0;
    uint64_t bytes_ = 0;
};

std::string sha256_of(const std::vector<float>& v) {
    Sha256 h;
    h.update(v.data(), v.size() * sizeof(float));
    return h.hex();
}

struct OutputFile {
    std::string path, sha256;
    uint64_t bytes = 0;
};

OutputFile describe_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot be read back");
    OutputFile f;
    f.path = path;
    Sha256 h;
    std::vector<char> chunk(size_t{1} << 20);
    while (in) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const size_t n = static_cast<size_t>(in.gcount());
        h.update(chunk.data(), n);
        f.bytes += n;
    }
    if (in.bad()) throw std::runtime_error(path + ": read error");
    f.sha256 = h.hex();
    return f;
}

// ---------------------------------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------------------------------
constexpr const char* kUsage =
    "Usage: arcane_ltx25 --model-dir DIR --tokens-file FILE --out PREFIX [options]\n"
    "\n"
    "Makes a video with sound from prompt tokens with LTX 2.5 (distilled, 8 + 3 steps) on 4 or 6 Intel Arc Pro B70 cards.\n"
    "\n"
    "Model files\n"
    "  --model-dir DIR        directory with text_encoders/, diffusion_models/, latent_upscale_models/ and vae/\n"
    "  --text-encoder FILE    use this file instead of the one in --model-dir; so do\n"
    "  --transformer FILE, --upscaler FILE, --video-vae FILE, --audio-vae FILE\n"
    "\n"
    "Input\n"
    "  --tokens-file FILE     Gemma token ids separated by commas, starting with 2 (BOS); at most 1024\n"
    "  --width N --height N   of the video, multiples of 64 (default 256 x 256)\n"
    "  --frames N             8n + 1 (default 145)\n"
    "  --fps X                1 to 120 (default 24)\n"
    "  --seed N               default 42\n"
    "\n"
    "Output\n"
    "  --out PREFIX           writes PREFIX.rgb24, PREFIX.wav, PREFIX.mp4 and the first, middle and last frame as\n"
    "                         PREFIX_f<N>.ppm (0, 72 and 144 of 145)\n"
    "  --no-mp4               no PREFIX.mp4; without this flag ffmpeg must be installed\n"
    "  --json FILE            a receipt with timings and hashes, also after a failure\n"
    "\n"
    "Cards\n"
    "  --devices LIST         4 or 6 indices, such as 0,1,2,3 (default: the first 6 B-series cards, or the first 4)\n"
    "  --256grf               opt in to the 256-GRF OpenCL C matrix kernels (default off: 128-GRF ESIMD is faster E2E on LTX 2.5)\n"
    "  --no-256grf            run every matrix product of the transformer on the 128-GRF kernels (default)\n"
    "  --no-audio-overlap     decode the audio after the video, not beside it on another card\n"
    "\n"
    "  --help, --version\n"
    "\n"
    "Set ZES_ENABLE_SYSMAN=1 if the cards do not report their free memory.\n";

struct Cli {
    bool help = false, version = false;
    std::string model_dir, tokens_file, out, json;
    lx::Ltx25E2ePaths paths;
    std::vector<int> devices;
    lx::Ltx25E2eConfig cfg;
    bool audio_overlap = true, mp4 = true;

    std::vector<std::string> inputs() const {
        return {tokens_file, paths.text_encoder, paths.transformer, paths.upscaler, paths.video_vae, paths.audio_vae};
    }
    // The frames written as PPM.
    std::vector<int> stills() const {
        std::vector<int> f = {0, cfg.frames / 2, cfg.frames - 1};
        f.erase(std::unique(f.begin(), f.end()), f.end());
        return f;
    }
    std::string still_path(int frame) const { return out + "_f" + std::to_string(frame) + ".ppm"; }
    std::vector<std::string> outputs() const {
        std::vector<std::string> v = {out + ".rgb24", out + ".wav"};
        for (const int f : stills()) v.push_back(still_path(f));
        if (mp4) v.push_back(out + ".mp4");
        return v;
    }
};

std::string_view trim(std::string_view s) {
    constexpr std::string_view kSpace = " \t\r\n\f\v";
    const size_t first = s.find_first_not_of(kSpace);
    return first == std::string_view::npos ? std::string_view{} : s.substr(first, s.find_last_not_of(kSpace) - first + 1);
}

template <class T>
bool parse_number(std::string_view s, T& out) {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return !s.empty() && r.ec == std::errc() && r.ptr == s.data() + s.size();
}

// Comma separated integers. Returns false for an empty or malformed entry.
bool parse_int_list(std::string_view s, std::vector<int>& out) {
    for (;;) {
        const size_t comma = s.find(',');
        int v = 0;
        if (!parse_number(trim(s.substr(0, comma)), v)) return false;
        out.push_back(v);
        if (comma == std::string_view::npos) return true;
        s.remove_prefix(comma + 1);
    }
}

bool same_path(const std::string& a, const std::string& b) {
    std::error_code ec;
    if (fs::equivalent(a, b, ec) && !ec) return true;
    std::error_code ea, eb;
    const fs::path pa = fs::weakly_canonical(a, ea), pb = fs::weakly_canonical(b, eb);
    return ea || eb ? a == b : pa == pb;
}

bool is_safetensors(const std::string& path) { return path.ends_with(".safetensors"); }

void check_output_path(const std::string& path, const char* flag) {
    const fs::path parent = fs::path(path).parent_path();
    std::error_code ec;
    if (!parent.empty() && !fs::is_directory(parent, ec)) throw CliError(std::string(flag) + ": no such directory: " + parent.string());
    struct stat st {};
    if (::lstat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) throw CliError(path + ": exists and is not a regular file");
}

Cli parse_cli(int argc, char** argv) {
    Cli c;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (!seen.insert(flag).second) throw CliError(flag + " is given twice");
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw CliError(flag + " needs a value");
            const std::string v = argv[++i];
            if (v.empty()) throw CliError(flag + " has an empty value");
            return v;
        };
        const auto number = [&](auto& out) {
            const std::string v = value();
            if (!parse_number(v, out)) throw CliError(flag + ": not a valid number: " + v);
        };
        if (flag == "--help" || flag == "-h") c.help = true;
        else if (flag == "--version") c.version = true;
        else if (flag == "--model-dir") c.model_dir = value();
        else if (flag == "--text-encoder") c.paths.text_encoder = value();
        else if (flag == "--transformer") c.paths.transformer = value();
        else if (flag == "--upscaler") c.paths.upscaler = value();
        else if (flag == "--video-vae") c.paths.video_vae = value();
        else if (flag == "--audio-vae") c.paths.audio_vae = value();
        else if (flag == "--tokens-file") c.tokens_file = value();
        else if (flag == "--out") c.out = value();
        else if (flag == "--json") c.json = value();
        else if (flag == "--width") number(c.cfg.width);
        else if (flag == "--height") number(c.cfg.height);
        else if (flag == "--frames") number(c.cfg.frames);
        else if (flag == "--seed") number(c.cfg.seed);
        else if (flag == "--fps") {
            double fps = 0.0;
            number(fps);
            if (!(fps >= 1.0 && fps <= 120.0)) throw CliError("--fps must be from 1 to 120");
            c.cfg.fps = static_cast<float>(fps);
        } else if (flag == "--devices") {
            if (!parse_int_list(value(), c.devices)) throw CliError("--devices must be a list of indices such as 0,1,2,3");
            const std::set<int> unique(c.devices.begin(), c.devices.end());
            if (unique.size() != c.devices.size()) throw CliError("--devices lists a card twice");
            if (*unique.begin() < 0) throw CliError("--devices has a negative index");
            if (c.devices.size() != 4 && c.devices.size() != 6) throw CliError("--devices needs exactly 4 or 6 cards");
        } else if (flag == "--256grf") c.cfg.use_l0_256grf_gemm = true;
        else if (flag == "--no-256grf") c.cfg.use_l0_256grf_gemm = false;
        else if (flag == "--no-audio-overlap") c.audio_overlap = false;
        else if (flag == "--no-mp4") c.mp4 = false;
        else throw CliError("unknown argument " + flag);
    }
    if (c.help || c.version) return c;

    if (c.tokens_file.empty()) throw CliError("--tokens-file is required");
    if (c.out.empty()) throw CliError("--out is required");
    if (c.out.back() == '/') throw CliError("--out must be a file name prefix, not a directory");

    struct ModelFile {
        std::string& path;
        const char *flag, *in_dir;
    };
    const ModelFile files[] = {
        {c.paths.text_encoder, "--text-encoder", "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"},
        {c.paths.transformer, "--transformer", "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"},
        {c.paths.upscaler, "--upscaler", "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"},
        {c.paths.video_vae, "--video-vae", "vae/ltx-2.5-video-vae-bf16.safetensors"},
        {c.paths.audio_vae, "--audio-vae", "vae/ltx-2.5-audio-vae-bf16.safetensors"},
    };
    for (const ModelFile& f : files) {
        if (f.path.empty()) {
            if (c.model_dir.empty()) throw CliError(std::string("give --model-dir or ") + f.flag);
            f.path = (fs::path(c.model_dir) / f.in_dir).string();
        }
        std::error_code ec;
        if (!fs::is_regular_file(f.path, ec)) throw CliError(std::string(f.flag) + ": no such file: " + f.path);
    }

    try {
        c.cfg.derive();
        c.cfg.validate();
    } catch (const std::exception& e) {
        throw CliError(e.what());
    }
    if (c.cfg.rgb_elems() > kMaxRgbElems) throw CliError("the video is too large: width x height x frames must be at most " + std::to_string(kMaxRgbElems / 3));

    const std::vector<std::string> inputs = c.inputs(), outputs = c.outputs();
    const auto check_alias = [&](const std::string& path) {
        for (const std::string& in : inputs)
            if (same_path(path, in)) throw CliError("the output " + path + " is also an input");
    };
    for (const std::string& path : outputs) {
        check_output_path(path, "--out");
        check_alias(path);
    }
    if (!c.json.empty()) {
        if (c.json.back() == '/' || is_safetensors(c.json)) throw CliError("--json must name a JSON file");
        check_output_path(c.json, "--json");
        check_alias(c.json);
        for (const std::string& path : outputs)
            if (same_path(c.json, path)) throw CliError("--json is also a media file: " + path);
    }
    return c;
}

// Refuses symlinks, special files and more than 64 KiB.
std::vector<int> read_tokens_file(const std::string& path) {
    constexpr size_t kMaxBytes = 65536;
    struct Fd {
        int fd;
        ~Fd() {
            if (fd >= 0) ::close(fd);
        }
    } file{::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)};
    if (file.fd < 0) throw CliError(path + ": cannot be opened as a regular file: " + std::strerror(errno));
    struct stat st {};
    if (::fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode)) throw CliError(path + ": is not a regular file");

    std::string text;
    std::array<char, 8192> chunk{};
    for (;;) {
        const ssize_t n = ::read(file.fd, chunk.data(), chunk.size());
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) throw CliError(path + ": read error: " + std::strerror(errno));
        if (n == 0) break;
        text.append(chunk.data(), static_cast<size_t>(n));
        if (text.size() > kMaxBytes) throw CliError(path + ": larger than 64 KiB");
    }
    std::vector<int> tokens;
    if (!parse_int_list(trim(text), tokens)) throw CliError(path + ": must be token ids separated by commas");
    if (tokens.size() > static_cast<size_t>(kMaxPromptTokens)) throw CliError(path + ": has more than " + std::to_string(kMaxPromptTokens) + " tokens");
    if (tokens.front() != 2) throw CliError(path + ": must start with token 2 (BOS)");
    for (const int id : tokens)
        if (id < 1 || id >= kGemmaVocab) throw CliError(path + ": token " + std::to_string(id) + " is not in the vocabulary");
    return tokens;
}

// ---------------------------------------------------------------------------------------------------------------------
// Cards
// ---------------------------------------------------------------------------------------------------------------------
struct Cards {
    std::vector<int> indices;               // into the Intel Level Zero GPUs, in SYCL order
    std::vector<sycl::device> devices;
    std::vector<std::string> pci;
};

Cards select_cards(const std::vector<int>& wanted) {
    std::vector<sycl::device> gpus;
    for (const sycl::device& d : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero && d.get_info<sycl::info::device::vendor_id>() == 0x8086u) gpus.push_back(d);

    Cards c;
    c.indices = wanted;
    if (wanted.empty()) {
        // Only B-series cards (device ids 0xE2xx), so that an integrated GPU is never picked.
        for (size_t i = 0; i < gpus.size(); ++i)
            if (gpus[i].has(sycl::aspect::ext_intel_device_id) &&
                (static_cast<uint32_t>(gpus[i].get_info<sycl::ext::intel::info::device::device_id>()) & 0xFF00u) == 0xE200u)
                c.indices.push_back(static_cast<int>(i));
        const size_t found = c.indices.size();
        if (found < 4) throw std::runtime_error("LTX 2.5 needs 4 or 6 Arc Pro B70 cards; found " + std::to_string(found) + " B-series card(s) on Level Zero");
        c.indices.resize(found >= 6 ? 6 : 4);
    }
    for (const int i : c.indices) {
        if (i < 0 || static_cast<size_t>(i) >= gpus.size())
            throw std::runtime_error("--devices: there is no card " + std::to_string(i) + "; found " + std::to_string(gpus.size()) + " Intel GPU(s) on Level Zero");
        const sycl::device& d = gpus[static_cast<size_t>(i)];
        if (!d.has(sycl::aspect::ext_intel_device_id) ||
            (static_cast<uint32_t>(d.get_info<sycl::ext::intel::info::device::device_id>()) & 0xFF00u) != 0xE200u)
            throw std::runtime_error("--devices: card " + std::to_string(i) + " is not a supported Intel Arc B-series (0xE2xx) GPU");
        if (!d.has(sycl::aspect::ext_intel_pci_address))
            throw std::runtime_error("--devices: card " + std::to_string(i) + " does not report a PCI address; set ZES_ENABLE_SYSMAN=1");
        const std::string bdf = d.get_info<sycl::ext::intel::info::device::pci_address>();
        if (bdf.empty() || std::find(c.pci.begin(), c.pci.end(), bdf) != c.pci.end())
            throw std::runtime_error("--devices: duplicate or empty PCI address for card " + std::to_string(i));
        c.devices.push_back(d);
        c.pci.push_back(bdf);
    }
    return c;
}

uint64_t free_vram(const sycl::device& d) {
    const uint64_t n = d.has(sycl::aspect::ext_intel_free_memory) ? d.get_info<sycl::ext::intel::info::device::free_memory>() : uint64_t{0};
    if (n == 0) throw std::runtime_error("a card does not report its free memory; set ZES_ENABLE_SYSMAN=1");
    return n;
}

// ---------------------------------------------------------------------------------------------------------------------
// ffmpeg
// ---------------------------------------------------------------------------------------------------------------------
// Runs a program found on the PATH, without a shell. Returns its exit status, 127 when it cannot be started. A cancellation
// stops the program first and then throws.
int run_program(const std::vector<std::string>& args, bool quiet) {
    std::vector<char*> argv;
    for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    posix_spawn_file_actions_t files;
    if (::posix_spawn_file_actions_init(&files) != 0) throw std::runtime_error("cannot prepare to run " + args.front());
    int rc = ::posix_spawn_file_actions_addopen(&files, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (quiet)
        for (const int fd : {STDOUT_FILENO, STDERR_FILENO})
            if (rc == 0) rc = ::posix_spawn_file_actions_addopen(&files, fd, "/dev/null", O_WRONLY, 0);
    pid_t pid = -1;
    if (rc == 0) rc = ::posix_spawnp(&pid, args.front().c_str(), &files, nullptr, argv.data(), ::environ);
    (void)::posix_spawn_file_actions_destroy(&files);
    if (rc != 0) return 127;

    int status = 0, polls_after_cancel = 0;
    for (;;) {
        const pid_t done = ::waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        if (done < 0 && errno != EINTR) throw std::runtime_error("lost track of " + args.front() + ": " + std::strerror(errno));
        if (g_signal != 0) {
            if (polls_after_cancel == 0) (void)::kill(pid, SIGTERM);
            if (++polls_after_cancel == 500) (void)::kill(pid, SIGKILL);        // after 5 s
        }
        ::usleep(10'000);
    }
    check_cancel();
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

std::string number_text(double v) {
    std::ostringstream os;
    os << std::setprecision(9) << v;
    return os.str();
}

// PREFIX.mp4 from PREFIX.rgb24 and PREFIX.wav, written next to its destination and renamed once complete. The encoder settings
// are those of the lab's earlier clips, so equal frames give an equal file.
void write_mp4(const Cli& cli) {
    const std::string path = cli.out + ".mp4";
    std::string temp = path + ".XXXXXX.mp4";
    const int fd = ::mkstemps(temp.data(), 4);
    if (fd < 0) throw std::runtime_error(path + ": cannot create a temporary file: " + std::strerror(errno));
    struct Remove {
        const std::string& path;
        bool active = true;
        ~Remove() {
            if (active) ::unlink(path.c_str());
        }
    } remove{temp};
    const bool mode_ok = ::fchmod(fd, 0644) == 0;
    if (::close(fd) != 0 || !mode_ok) throw std::runtime_error(path + ": cannot prepare the temporary file");
    const std::string size = std::to_string(cli.cfg.width) + "x" + std::to_string(cli.cfg.height);
    const int status = run_program({"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-xerror", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size,
                                    "-r", number_text(double{cli.cfg.fps}), "-i", "file:" + cli.out + ".rgb24", "-i", "file:" + cli.out + ".wav", "-c:v", "libx264",
                                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-f", "mp4", "file:" + temp},
                                   false);
    if (status != 0) throw std::runtime_error("ffmpeg failed with status " + std::to_string(status));
    if (::rename(temp.c_str(), path.c_str()) != 0) throw std::runtime_error(path + ": cannot rename the temporary file: " + std::strerror(errno));
    remove.active = false;
}

// ---------------------------------------------------------------------------------------------------------------------
// Receipt
// ---------------------------------------------------------------------------------------------------------------------
std::string quote(std::string_view s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            char text[8];
            std::snprintf(text, sizeof(text), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += text;
        } else {
            out += c;
        }
    }
    return out + '"';
}

// The members of one JSON object, in the order they were added.
class JsonObject {
public:
    JsonObject& raw(const char* key, const std::string& value) {
        text_ += (text_.empty() ? "" : ",") + quote(key) + ":" + value;
        return *this;
    }
    JsonObject& str(const char* key, std::string_view value) { return raw(key, quote(value)); }
    JsonObject& flag(const char* key, bool value) { return raw(key, value ? "true" : "false"); }
    JsonObject& integer(const char* key, uint64_t value) { return raw(key, std::to_string(value)); }
    JsonObject& number(const char* key, double value) { return raw(key, std::isfinite(value) ? number_text(value) : "null"); }
    std::string text() const { return "{" + text_ + "}"; }

private:
    std::string text_;
};

template <class T, class Fn>
std::string json_array(const std::vector<T>& v, Fn&& element) {
    std::string out = "[";
    for (const T& x : v) out += (out.size() > 1 ? "," : "") + element(x);
    return out + "]";
}

// The process's peak resident memory, or 0 when the kernel does not tell.
uint64_t peak_host_bytes() {
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);) {
        unsigned long long kib = 0;
        if (std::sscanf(line.c_str(), "VmHWM: %llu", &kib) == 1) return uint64_t{kib} * 1024;
    }
    return 0;
}

void write_json(const std::string& path, const JsonObject& receipt) {
    lx::detail::AtomicFile file(path);
    file.put(receipt.text());
    file.put("\n");
    file.commit();
}

// ---------------------------------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------------------------------
struct Backends {
    std::unique_ptr<lx::Ltx25TextBackend> text;
    std::unique_ptr<lx::Ltx25DitBackend> dit;
    std::unique_ptr<lx::Ltx25AuxBackend> aux;

    // Throws when a card did not become idle or did not take its memory back. On other paths the destructors do the same work.
    void unload() {
        if (aux) aux->unload();
        if (dit) dit->unload();
        if (text) text->unload();
    }
};

double ms_between(Clock::time_point from, Clock::time_point to) { return std::chrono::duration<double, std::milli>(to - from).count(); }

lx::Ltx25E2eFootprint shape_footprint(const lx::Ltx25E2eConfig& cfg) {
    using lx::detail::checked_add;
    using lx::detail::checked_mul;
    using lx::detail::checked_sum;
    lx::Ltx25E2eFootprint f;
    const lx::Ltx25ModelConfig model;
    const lx::Ltx25E2eDitLimits dit_limits = cfg.dit_limits();
    const lx::Ltx25ModelLimits model_limits{dit_limits.frames, dit_limits.v_tokens, dit_limits.a_tokens, kMaxPromptTokens, dit_limits.ff_rows};
    const lx::Ltx25ModelWorkspace workspace = lx::plan_ltx25_model_workspace(model_limits, model);
    f.dit_block = checked_mul(2, lx::ltx25_av_block_elems(model.block, b70::kernels::video::WeightLayout::Vnni16));
    f.dit_non_block = checked_mul(2, lx::ltx25_non_block_elems(model, b70::kernels::video::WeightLayout::Vnni16));
    f.dit_workspace = checked_add(checked_mul(2, workspace.card), lx::kLtx25UploadChunk);
    f.dit_head_workspace = checked_mul(2, workspace.head_extra);

    // text_card_bytes includes the temporary states, projection input and output allocated by encode().
    const lx::Ltx25GemmaConfig text;
    f.text_single = lx::ltx25_text_card_bytes(text, 0, text.n_layers, true, kMaxPromptTokens).total();
    f.text_first = lx::ltx25_text_card_bytes(text, 0, lx::kLtx25E2eTextSplit, true, kMaxPromptTokens).total();
    f.text_second = lx::ltx25_text_card_bytes(text, lx::kLtx25E2eTextSplit, text.n_layers, false, kMaxPromptTokens).total();

    const lx::Ltx25UpscalerConfig up_cfg;
    const lx::Ltx25LatentGrid up_grid{cfg.stage_a_frames, cfg.stage_a_h, cfg.stage_a_w};
    lx::check_ltx25_upscaler_grid(up_cfg, up_grid);
    lx::Ltx25UpscalerNet up_net(up_cfg);
    const uint64_t cells = lx::detail::to_u64(up_grid.cells());
    const uint64_t output_cells = checked_mul(4, cells);
    const uint64_t rounded_rows = checked_mul(checked_add(output_cells, 31) / 32, 32);
    const uint64_t conv_rows = std::min<uint64_t>(2048, rounded_rows);       // Ltx25UpscalerOptions defaults
    uint64_t patch_elems = 0;
    up_net.visit([&](const lx::Ltx25Conv& c) { patch_elems = std::max(patch_elems, checked_mul(conv_rows, lx::detail::to_u64(c.gemm_k()))); },
                 [](const lx::Ltx25GroupNorm&) {});
    const auto align_bf16 = [](uint64_t elems) { return lx::ltx25_align64(checked_mul(elems, 2)) / 2; };
    const uint64_t scratch = align_bf16(lx::ltx25_upscaler_scratch_elems(up_cfg, up_grid));
    const uint64_t channels = lx::detail::to_u64(up_cfg.in_channels), groups = lx::detail::to_u64(up_cfg.groups);
    const uint64_t part_floats = checked_mul(checked_add(checked_add(output_cells, 127) / 128, 1), checked_mul(groups, 2));
    const uint64_t bf16_elems = checked_sum(checked_mul(3, scratch), align_bf16(patch_elems),
                                            checked_add(align_bf16(checked_mul(checked_mul(5, cells), channels)), 32));
    f.upscaler = checked_sum(lx::ltx25_upscaler_weight_bytes(up_cfg, lx::Ltx25ConvLayout::Packed), checked_mul(2, bf16_elems),
                             checked_mul(4, part_floats));

    const lx::Ltx25LatentGrid video_grid{cfg.stage_b_frames, cfg.stage_b_h, cfg.stage_b_w};
    f.video_vae = lx::plan_ltx25_video_vae({}, lx::ltx25_video_vae_capacity({}, video_grid)).total();
    f.audio_vae = lx::plan_ltx25_audio_vae_memory({}, cfg.audio_frames).device_bytes;
    return f;
}

JsonObject run(const Cli& cli) {
    lx::Ltx25E2eConfig cfg = cli.cfg;
    const std::vector<int> tokens = read_tokens_file(cli.tokens_file);
    // Known before minutes of loading and rendering, not after.
    if (cli.mp4 && run_program({"ffmpeg", "-version"}, true) != 0) throw CliError("ffmpeg does not run; install it or pass --no-mp4");

    const Cards cards = select_cards(cli.devices);
    const size_t n = cards.devices.size();
    cfg.topology = n == 6 ? lx::Ltx25E2eTopology::SixCard : lx::Ltx25E2eTopology::FourCard;
    cfg.validate();
    std::vector<uint64_t> free_before;
    for (const sycl::device& d : cards.devices) free_before.push_back(free_vram(d));
    lx::Ltx25E2ePlacement placement = lx::plan_ltx25_e2e_placement(cfg.topology);
    const lx::Ltx25E2eFootprint footprint = shape_footprint(cfg);
    lx::Ltx25E2eFootprint without_audio = footprint;
    without_audio.audio_vae = 0;
    const std::vector<uint64_t> resident = lx::verify_ltx25_e2e_vram_plan(placement, free_before, kVramReserveBytes, without_audio);
    const auto pick = [&](const std::vector<int>& local) {
        std::vector<sycl::device> out;
        for (const int i : local) out.push_back(cards.devices.at(static_cast<size_t>(i)));
        return out;
    };

    // The audio decoder runs beside the video decoder on a card that has room for it.
    const size_t aux_card = static_cast<size_t>(placement.aux_device);
    size_t audio_card = aux_card;
    if (cli.audio_overlap) {
        const size_t candidate = n == 6 ? 3 : 2;
        const uint64_t need = lx::detail::checked_add(resident[candidate], footprint.audio_vae);
        if (candidate != aux_card && free_before[candidate] >= kVramReserveBytes && free_before[candidate] - kVramReserveBytes >= need)
            audio_card = candidate;
    }
    placement.audio_device = static_cast<int>(audio_card);
    const std::vector<uint64_t> planned = lx::verify_ltx25_e2e_vram_plan(placement, free_before, kVramReserveBytes, footprint);

    Backends b;
    std::cerr << "arcane_ltx25: loading the models on " << n << " cards\n";
    check_cancel();
    const auto t0 = Clock::now();
    b.text = lx::make_ltx25_text_backend(cli.paths.text_encoder, pick(placement.text_devices), kMaxPromptTokens, kVramReserveBytes, false);
    check_cancel();
    const auto t1 = Clock::now();
    b.dit = lx::make_ltx25_dit_backend(cli.paths.transformer, pick(placement.dit_devices), placement.dit_split, cfg.dit_limits(), kMaxPromptTokens, kVramReserveBytes);
    check_cancel();
    const auto t2 = Clock::now();
    b.aux = lx::make_ltx25_aux_backend(cli.paths.upscaler, cli.paths.video_vae, cli.paths.audio_vae, cards.devices[aux_card], cfg.grid_a(), cfg.grid_b(),
                                       cfg.audio_frames, kVramReserveBytes, false, audio_card != aux_card ? &cards.devices[audio_card] : nullptr);
    const auto t3 = Clock::now();
    const bool overlapped = b.aux->can_overlap_video_audio();
    if (!overlapped) audio_card = aux_card;

    std::cerr << "arcane_ltx25: rendering " << cfg.width << "x" << cfg.height << ", " << cfg.frames << " frames\n";
    lx::Ltx25E2eResult r = lx::run_ltx25_e2e(*b.text, *b.dit, *b.aux, tokens, cfg, nullptr, check_cancel);
    lx::Ltx25E2eTimings& t = r.timings;
    t.text_load_s = ms_between(t0, t1) / 1000.0;
    t.dit_load_s = ms_between(t1, t2) / 1000.0;
    t.aux_load_s = ms_between(t2, t3) / 1000.0;
    const lx::Ltx25E2eL0GemmStats l0 = b.dit->l0_gemm_stats();
    check_cancel();

    const auto t4 = Clock::now();
    lx::write_rgb24_frames(cli.out + ".rgb24", r.rgb_frames, r.frames, r.height, r.width);
    lx::write_wav_pcm16(cli.out + ".wav", r.audio_48k, r.audio_samples, r.audio_sample_rate);
    for (const int f : cli.stills()) lx::write_ppm_frame(cli.still_path(f), r.rgb_frames, r.frames, r.height, r.width, f);
    t.export_ms = ms_between(t4, Clock::now());

    // The cards are free before ffmpeg starts.
    b.unload();
    double mp4_ms = 0.0;
    if (cli.mp4) {
        const auto start = Clock::now();
        write_mp4(cli);
        mp4_ms = ms_between(start, Clock::now());
    }

    JsonObject hashes;
    hashes.str("rgb_frames", sha256_of(r.rgb_frames)).str("audio_48k", sha256_of(r.audio_48k));
    hashes.str("video_latent_a", sha256_of(r.video_latent_a)).str("audio_latent_a", sha256_of(r.audio_latent_a));
    hashes.str("video_latent_b", sha256_of(r.video_latent_b)).str("audio_latent_b", sha256_of(r.audio_latent_b));
    std::vector<OutputFile> files;
    for (const std::string& path : cli.outputs()) files.push_back(describe_file(path));

    JsonObject timings;
    timings.number("text_load_s", t.text_load_s).number("dit_load_s", t.dit_load_s).number("aux_load_s", t.aux_load_s);
    timings.number("text_encode_ms", t.text_encode_ms).number("dit_context_ms", t.dit_context_ms);
    timings.number("stage_a_ms", t.stage_a_ms).number("upscale_handoff_ms", t.upscale_handoff_ms).number("stage_b_ms", t.stage_b_ms);
    timings.number("video_vae_ms", t.video_vae_ms).number("audio_vae_ms", t.audio_vae_ms).number("total_generate_ms", t.total_generate_ms);
    timings.number("export_ms", t.export_ms).number("mp4_ms", mp4_ms);
    const lx::Ltx25E2eVideoTimings& v = t.video_detail;
    const lx::Ltx25E2eAudioTimings& a = t.audio_detail;
    timings.raw("video_detail", JsonObject().number("upload_ms", v.upload_ms).number("context_ms", v.context_ms).number("diffusion_ms", v.diffusion_ms).number("download_ms", v.download_ms).text());
    timings.raw("audio_detail", JsonObject().number("decoder_ms", a.decoder_ms).number("vocoder_ms", a.vocoder_ms).number("bwe_ms", a.bwe_ms).text());

    // Optional device-timestamp block: emitted ONLY when B70_PROF is enabled; B70_PROF=0 JSON stays byte-identical.
    JsonObject dev_prof;
    if (ltx25_cli_prof_on()) {
        const lx::Ltx25E2eDevProf& p = t.dev_prof;
        dev_prof.raw("ltx25_dit", JsonObject()
                                     .integer("steps", p.dit_steps)
                                     .integer("incomplete_steps", p.dit_incomplete_steps)
                                     .number("dev_ms_total", p.dit_dev_ms_total).number("dev_ms_step", p.dit_dev_ms_step)
                                     .number("stage_a_dev_ms_total", p.dit_stage_a_ms).number("stage_b_dev_ms_total", p.dit_stage_b_ms)
                                     .number("prepare_ms", p.prepare_ms).number("self_attn_ms", p.self_attn_ms)
                                     .number("text_attn_ms", p.text_attn_ms).number("cross_attn_ms", p.cross_attn_ms)
                                     .number("ffn_ms", p.ffn_ms).number("hop_ms", p.hop_ms).number("output_ms", p.output_ms).text())
                .raw("ltx25_video_vae", JsonObject()
                                           .number("dev_ms_total", p.video_vae_ms).number("upload_ms", p.video_upload_ms)
                                           .number("context_ms", p.video_context_ms).number("diffusion_ms", p.video_diffusion_ms)
                                           .number("download_ms", p.video_download_ms).text())
                .raw("ltx25_audio_vae", JsonObject().number("dev_ms_total", p.audio_vae_ms).text())
                .raw("ltx25_te", JsonObject().number("dev_ms_total", p.te_dev_ms).text());
    }

    const auto as_text = [](auto x) { return std::to_string(x); };
    JsonObject receipt;
    receipt.flag("ok", true).str("tool", "arcane_ltx25").str("version", kVersion);
    receipt.raw("devices", json_array(cards.indices, as_text)).raw("pci", json_array(cards.pci, [](const std::string& s) { return quote(s); }));
    receipt.integer("width", static_cast<uint64_t>(r.width)).integer("height", static_cast<uint64_t>(r.height)).integer("frames", static_cast<uint64_t>(r.frames));
    receipt.number("fps", double{cfg.fps}).integer("seed", cfg.seed).integer("prompt_tokens", tokens.size());
    receipt.integer("audio_samples", static_cast<uint64_t>(r.audio_samples)).integer("audio_sample_rate", static_cast<uint64_t>(r.audio_sample_rate));
    receipt.flag("audio_overlapped", r.audio_overlapped).integer("audio_device", static_cast<uint64_t>(cards.indices[audio_card]));
    // The flag is the request; the two counts are what happened.
    receipt.flag("use_l0_256grf_gemm", cfg.use_l0_256grf_gemm).integer("l0_256grf_cards", static_cast<uint64_t>(l0.cards)).integer("l0_256grf_launches", l0.launches);
    receipt.raw("timings", timings.text()).raw("outputs_sha256", hashes.text());
    receipt.raw("files", json_array(files, [](const OutputFile& f) { return JsonObject().str("path", f.path).integer("bytes", f.bytes).str("sha256", f.sha256).text(); }));
    receipt.raw("planned_vram_bytes", json_array(planned, as_text)).integer("vmhwm_bytes", peak_host_bytes());
    if (ltx25_cli_prof_on()) receipt.raw("dev_prof", dev_prof.text());

    check_cancel();
    std::cout << "ok total_generate_ms=" << number_text(t.total_generate_ms) << " stage_a_ms=" << number_text(t.stage_a_ms) << " stage_b_ms=" << number_text(t.stage_b_ms)
              << " video_vae_ms=" << number_text(t.video_vae_ms) << " l0_256grf_cards=" << l0.cards << " out=" << cli.out << std::endl;
    return receipt;
}

// Reports a failure on stderr and, when the command line was good enough to know the file, in the receipt.
int fail(const Cli& cli, const char* what, int code) {
    std::cerr << "arcane_ltx25: " << what << '\n';
    if (cli.json.empty()) return code;
    try {
        write_json(cli.json, JsonObject()
                                 .flag("ok", false)
                                 .str("tool", "arcane_ltx25")
                                 .str("version", kVersion)
                                 .str("error", what)
                                 .integer("exit_code", static_cast<uint64_t>(code))
                                 .flag("use_l0_256grf_gemm", cli.cfg.use_l0_256grf_gemm)
                                 .integer("vmhwm_bytes", peak_host_bytes()));
    } catch (const std::exception& e) {
        std::cerr << "arcane_ltx25: cannot write the receipt: " << e.what() << '\n';
    }
    return code;
}

} // namespace

int main(int argc, char** argv) {
    install_signal_handlers();
    Cli cli;        // stays empty, without a receipt path, until the whole command line is valid
    try {
        cli = parse_cli(argc, argv);
        if (cli.help) {
            std::cout << kUsage;
            return 0;
        }
        if (cli.version) {
            std::cout << "arcane_ltx25 " << kVersion << '\n';
            return 0;
        }
        const JsonObject receipt = run(cli);
        if (!cli.json.empty()) write_json(cli.json, receipt);
        return 0;
    } catch (const CliError& e) {
        const int code = fail(cli, e.what(), 2);
        std::cerr << "Try arcane_ltx25 --help\n";
        return code;
    } catch (const Cancelled& e) {
        return fail(cli, e.what(), 128 + static_cast<int>(g_signal));
    } catch (const std::exception& e) {
        return fail(cli, e.what(), 1);
    } catch (...) {
        return fail(cli, "unknown error", 1);
    }
}
