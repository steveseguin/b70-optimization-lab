// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// arcane/tools/arcane_minimax_h3.cpp — MiniMax-H3 text to video and stereo audio on Intel Arc Pro B70 cards.
//
// Links only the five disjoint MiniMax-H3 translation units:
//   src/models/minimax_h3_dit_tu.cpp, minimax_h3_pipeline_tu.cpp, minimax_h3_te_tu.cpp,
//   minimax_h3_video_vae_tu.cpp, minimax_h3_audio_vae_tu.cpp
// plus this file. Never links b70_engine or the LLM TUs, compiles zero kernels here, and reads only the cached B70_PROF flag.
//
//   arcane_minimax_h3 --model-dir DIR --tokens-file FILE --out PREFIX [--json FILE]
//   arcane_minimax_h3 --model-dir DIR --jobs-file jobs.jsonl --out PREFIX --duet [--cards BDF,...]
//
// Lifecycle: the text encoder runs on card 0 and is unloaded before DiT; DiT is destroyed before the VAEs load.
// Card-to-card DiT transfers are host-staged through buffers of at most 64 MiB per pipeline (zero P2P). `--duet` partitions the
// selected cards into N/2 concurrent 2-card pairs (up to 3 pairs on 6 cards). A pair with two or more jobs denoises them two at a
// time in a staggered ping-pong: while one card runs its blocks for one clip, the other card runs its blocks for the other clip.
// Every clip keeps the bits of a run on its own. An odd last job runs alone.
//
// Exit codes: 0 done, 1 failed, 2 bad command line, 128 + N stopped by signal N.

#include "minimax_h3_pipeline.hpp"
#include "minimax_h3_te.hpp"
#include "minimax_h3_video_vae.hpp"
#include "minimax_h3_audio_vae.hpp"
#include "kernels/video/xe2_video_l0_gemm.hpp"
#include "kernels/video/xe2_video_l0_fa2.hpp"

#include <sycl/sycl.hpp>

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
#include <optional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
namespace h3 = b70::minimax_h3;
namespace ltx = b70::ltx25;
namespace vid = b70::kernels::video;
using Clock = std::chrono::steady_clock;
using MiniMaxH3TeRunner = h3::MiniMaxH3TextEncoder;

bool h3_cli_prof_on() noexcept {
    return h3::minimax_h3_dit_dev_prof_enabled();
}

constexpr const char* kVersion = "0.1.0";
constexpr uint64_t kVramReserveBytes = uint64_t{1} << 30;
constexpr int kTeVocab = 151936;
constexpr int kFps = 24;
constexpr size_t kMaxTokensPerJob = 65536;
constexpr int64_t kMaxPackedTokens = int64_t{1} << 20; // text + audio + video rows; the block runner's limit
constexpr size_t kMaxTokenBytes = size_t{1} << 20;
constexpr size_t kMaxJobsBytes = size_t{4} << 20;
constexpr size_t kMaxJobs = 64;
constexpr size_t kMaxCards = 64;
constexpr size_t kTransferChunk = size_t{16} << 20; // host staging per card; the pipeline caps the sum over its cards at 64 MiB

struct CliError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Cancelled : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------------------------------------------------------------
// Cancellation: the handler only sets a lock-free flag; workers stop at step/chunk boundaries and unload cleanly.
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

// Threads that work on one result. The first failure stops the others at their next check(), and is the one rethrown after the
// join: it is recorded before the stop flag is set, so a peer's "stopped" exception can never come first.
class FailureGroup {
public:
    void record(std::exception_ptr e) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!first_) first_ = std::move(e);
        stop_.store(true, std::memory_order_release);
    }
    // At step and chunk boundaries.
    void check() const {
        check_cancel();
        if (stop_.load(std::memory_order_acquire)) throw std::runtime_error("stopped: a peer thread failed");
    }
    // After every thread has been joined.
    void rethrow_if_failed() const {
        if (first_) std::rethrow_exception(first_);
    }

private:
    std::mutex mu_;
    std::exception_ptr first_;
    std::atomic<bool> stop_{false};
};

using Latches = std::vector<std::shared_ptr<ltx::AsyncErrorLatch>>;

// Destructors cannot throw: the backends count failed drains and frees, and the queues' handlers keep async errors in latches.
// check() reports both once a phase has destroyed its runners and queues, so no later phase and no receipt builds on them.
class TeardownCheck {
public:
    void check(const char* phase, const Latches& latches) const {
        for (const auto& latch : latches) latch->throw_if_failed(phase);
        const uint64_t failures = ltx::g_ltx25_drain_or_free_failures.load(std::memory_order_acquire) - base_;
        if (failures != 0)
            throw std::runtime_error(std::string(phase) + ": " + std::to_string(failures) + " queue drain(s) or device free(s) failed");
    }

private:
    const uint64_t base_ = ltx::g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
};

// ---------------------------------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------------------------------------------------
class Sha256 {
public:
    void update(const void* data, size_t n) {
        if (n == 0) return;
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

std::string sha256_bytes(const void* p, size_t n) {
    Sha256 h;
    h.update(p, n);
    return h.hex();
}

template <class T>
std::string sha256_vec(const std::vector<T>& v) {
    return sha256_bytes(v.data(), v.size() * sizeof(T));
}

std::string sha256_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path + ": cannot be read back for hashing");
    Sha256 h;
    std::vector<char> chunk(size_t{1} << 20);
    while (in) {
        in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const size_t n = static_cast<size_t>(in.gcount());
        h.update(chunk.data(), n);
    }
    if (in.bad()) throw std::runtime_error(path + ": read error while hashing");
    return h.hex();
}

// Atomic regular-file writer: writes a sibling temporary and renames it once complete.
class AtomicWriteFile {
public:
    explicit AtomicWriteFile(const std::string& path) : path_(path), temp_(path + ".XXXXXX") {
        if (path.empty() || path.back() == '/') throw std::invalid_argument("bad output path");
        struct stat st {};
        if (::lstat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode))
            throw std::runtime_error(path + ": exists and is not a regular file");
        fd_ = ::mkstemp(temp_.data());
        if (fd_ < 0) throw std::runtime_error("cannot create temporary file for " + path + ": " + std::strerror(errno));
    }
    ~AtomicWriteFile() {
        if (fd_ >= 0) ::close(fd_);
        if (!done_) ::unlink(temp_.c_str());
    }
    AtomicWriteFile(const AtomicWriteFile&) = delete;
    AtomicWriteFile& operator=(const AtomicWriteFile&) = delete;

    void write(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        while (n > 0) {
            const ssize_t k = ::write(fd_, p, n);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw std::runtime_error(path_ + ": write failed: " + std::strerror(errno));
            p += k;
            n -= static_cast<size_t>(k);
        }
    }

    void commit() {
        if (::fchmod(fd_, 0644) != 0) throw std::runtime_error(path_ + ": fchmod failed");
        if (::fsync(fd_) != 0) throw std::runtime_error(path_ + ": fsync failed");
        if (::close(fd_) != 0) {
            fd_ = -1;
            throw std::runtime_error(path_ + ": close failed");
        }
        fd_ = -1;
        if (::rename(temp_.c_str(), path_.c_str()) != 0)
            throw std::runtime_error(path_ + ": rename failed: " + std::strerror(errno));
        done_ = true;
    }

private:
    std::string path_, temp_;
    int fd_ = -1;
    bool done_ = false;
};

// ---------------------------------------------------------------------------------------------------------------------
// Small JSON writer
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

std::string number_text(double v) {
    std::ostringstream os;
    os << std::setprecision(12) << v;
    return os.str();
}

class JsonObject {
public:
    JsonObject& raw(const std::string& key, const std::string& value) {
        text_ += (text_.empty() ? "" : ",") + quote(key) + ":" + value;
        return *this;
    }
    JsonObject& str(const std::string& key, std::string_view value) { return raw(key, quote(value)); }
    JsonObject& flag(const std::string& key, bool value) { return raw(key, value ? "true" : "false"); }
    JsonObject& integer(const std::string& key, uint64_t value) { return raw(key, std::to_string(value)); }
    JsonObject& number(const std::string& key, double value) { return raw(key, std::isfinite(value) ? number_text(value) : "null"); }
    std::string text() const { return "{" + text_ + "}"; }

private:
    std::string text_;
};

template <class T, class Fn>
std::string json_array(const std::vector<T>& v, Fn&& element) {
    std::string out = "[";
    bool first = true;
    for (const T& x : v) {
        if (!first) out += ',';
        first = false;
        out += element(x);
    }
    return out + "]";
}

double peak_host_mib() {
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);) {
        unsigned long long kib = 0;
        if (std::sscanf(line.c_str(), "VmHWM: %llu", &kib) == 1) return static_cast<double>(kib) / 1024.0;
    }
    return 0.0;
}

void write_receipt_file(const std::string& path, const std::string& text) {
    AtomicWriteFile f(path);
    f.write(text.data(), text.size());
    f.write("\n", 1);
    f.commit();
}

// ---------------------------------------------------------------------------------------------------------------------
// Command line, bounded O_NOFOLLOW readers, jobs files
// ---------------------------------------------------------------------------------------------------------------------
std::string_view trim(std::string_view s) {
    constexpr std::string_view kSpace = " \t\r\n\f\v";
    const size_t first = s.find_first_not_of(kSpace);
    return first == std::string_view::npos ? std::string_view{} : s.substr(first, s.find_last_not_of(kSpace) - first + 1);
}

template <class T>
bool parse_number(std::string_view s, T& out) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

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

bool is_hex(std::string_view s) {
    if (s.empty()) return false;
    for (const char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
    return true;
}

// Canonical form "domain:bus:dev.func" with hex leading zeros stripped, or empty string when malformed.
std::string canonical_bdf(std::string_view raw) {
    std::string s(raw);
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    std::vector<std::string> parts;
    size_t pos = 0;
    for (;;) {
        const size_t colon = s.find(':', pos);
        parts.push_back(s.substr(pos, colon == std::string::npos ? std::string::npos : colon - pos));
        if (colon == std::string::npos) break;
        pos = colon + 1;
    }
    if (parts.size() != 2 && parts.size() != 3) return {};
    const size_t rest_idx = parts.size() - 2;
    const std::string domain = parts.size() == 3 ? parts[0] : "0";
    const std::string bus = parts[rest_idx];
    const std::string& tail = parts[rest_idx + 1];
    const size_t dot = tail.find('.');
    if (dot == std::string::npos || tail.find('.', dot + 1) != std::string::npos) return {};
    const std::string dev = tail.substr(0, dot), fn = tail.substr(dot + 1);
    if (domain.empty() || domain.size() > 4 || !is_hex(domain) || bus.empty() || bus.size() > 2 || !is_hex(bus) ||
        dev.empty() || dev.size() > 2 || !is_hex(dev) || fn.size() != 1 || !is_hex(fn))
        return {};
    if (fn >= "8") return {}; // hex digit 8 or higher is not a PCI function 0..7
    const auto strip0 = [](const std::string& h) {
        const size_t p = h.find_first_not_of('0');
        return p == std::string::npos ? std::string("0") : h.substr(p);
    };
    return strip0(domain) + ":" + strip0(bus) + ":" + strip0(dev) + "." + fn;
}

std::vector<std::string> parse_bdf_list(const std::string& value) {
    std::vector<std::string> out;
    std::string_view s(value);
    for (;;) {
        const size_t comma = s.find(',');
        const std::string_view part = trim(s.substr(0, comma));
        const std::string canon = canonical_bdf(part);
        if (canon.empty()) throw CliError("--cards: malformed PCI BDF: " + std::string(part));
        if (std::find(out.begin(), out.end(), canon) != out.end())
            throw CliError("--cards: duplicate PCI BDF: " + std::string(part));
        out.push_back(canon);
        if (comma == std::string_view::npos) break;
        s.remove_prefix(comma + 1);
    }
    if (out.empty() || out.size() > kMaxCards) throw CliError("--cards must list 1 to 64 unique PCI BDFs");
    return out;
}

std::string read_bounded_regular(const std::string& path, size_t max_bytes) {
    struct Fd {
        int fd;
        ~Fd() {
            if (fd >= 0) ::close(fd);
        }
    } file{::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)};
    if (file.fd < 0) throw CliError(path + ": cannot be opened as a regular file: " + std::strerror(errno));
    struct stat st {};
    if (::fstat(file.fd, &st) != 0 || !S_ISREG(st.st_mode)) throw CliError(path + ": is not a regular file");
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > max_bytes)
        throw CliError(path + ": exceeds the size limit of " + std::to_string(max_bytes) + " bytes");

    std::string text;
    text.reserve(std::min<size_t>(static_cast<size_t>(st.st_size), max_bytes));
    std::array<char, 16384> chunk{};
    for (;;) {
        const ssize_t n = ::read(file.fd, chunk.data(), chunk.size());
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) throw CliError(path + ": read error: " + std::strerror(errno));
        if (n == 0) break;
        text.append(chunk.data(), static_cast<size_t>(n));
        if (text.size() > max_bytes) throw CliError(path + ": exceeds the size limit of " + std::to_string(max_bytes) + " bytes");
    }
    return text;
}

// Comma and/or whitespace separated integer token IDs in [0, kTeVocab).
std::vector<int64_t> read_tokens_file(const std::string& path) {
    const std::string text = read_bounded_regular(path, kMaxTokenBytes);
    std::vector<int64_t> tokens;
    size_t i = 0;
    const auto is_sep = [](char c) {
        return c == ',' || c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
    };
    while (i < text.size()) {
        while (i < text.size() && is_sep(text[i])) ++i;
        if (i == text.size()) break;
        size_t end = i;
        while (end < text.size() && !is_sep(text[end])) ++end;
        int64_t v = 0;
        if (!parse_number(std::string_view(text).substr(i, end - i), v))
            throw CliError(path + ": invalid integer token ID near byte " + std::to_string(i));
        if (v < 0 || v >= kTeVocab)
            throw CliError(path + ": token ID " + std::to_string(v) + " is outside [0, " + std::to_string(kTeVocab) + ")");
        tokens.push_back(v);
        if (tokens.size() > kMaxTokensPerJob)
            throw CliError(path + ": more than " + std::to_string(kMaxTokensPerJob) + " tokens");
        i = end;
    }
    if (tokens.empty()) throw CliError(path + ": contains no token IDs");
    return tokens;
}

bool same_path(const std::string& a, const std::string& b) {
    std::error_code ec;
    if (fs::equivalent(a, b, ec) && !ec) return true;
    std::error_code ea, eb;
    const fs::path pa = fs::weakly_canonical(a, ea), pb = fs::weakly_canonical(b, eb);
    return ea || eb ? a == b : pa == pb;
}

void check_output_path(const std::string& path, const char* flag) {
    if (path.empty() || path.back() == '/') throw CliError(std::string(flag) + ": invalid output path");
    const fs::path parent = fs::path(path).parent_path();
    std::error_code ec;
    if (!parent.empty() && !fs::is_directory(parent, ec))
        throw CliError(std::string(flag) + ": no such directory: " + parent.string());
    struct stat st {};
    if (::lstat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode))
        throw CliError(path + ": exists and is not a regular file");
}

struct JobSpec {
    std::string tokens_file;
    std::vector<int64_t> tokens;
    uint64_t seed = 42;
    std::string out;
};

std::vector<JobSpec> read_jobs(const std::string& jobs_file, uint64_t default_seed, const std::string& default_out) {
    const std::string text = read_bounded_regular(jobs_file, kMaxJobsBytes);
    const fs::path base_dir = fs::path(jobs_file).parent_path();
    std::vector<JobSpec> out;
    size_t pos = 0, line_no = 0;
    while (pos < text.size()) {
        const size_t nl = text.find('\n', pos);
        std::string_view line = std::string_view(text).substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        pos = nl == std::string::npos ? text.size() : nl + 1;
        ++line_no;
        const std::string_view t = trim(line);
        if (t.empty() || t.starts_with('#')) continue;

        std::string tokens_path, out_path;
        uint64_t seed = default_seed;
        try {
            if (t.starts_with('{')) {
                const ltx::JsonVal v = ltx::parse_json(t);
                if (v.kind != ltx::JsonVal::Kind::Object) throw CliError("job JSON line must be an object");
                for (const auto& [k, val] : v.obj) {
                    (void)val;
                    if (k != "tokens_file" && k != "seed" && k != "out") throw CliError("unknown job field " + k);
                }
                const ltx::JsonVal* tf = v.find("tokens_file");
                if (!tf || tf->kind != ltx::JsonVal::Kind::String || trim(tf->s).empty())
                    throw CliError("job needs a non-empty string tokens_file");
                tokens_path = tf->s;
                if (const ltx::JsonVal* sv = v.find("seed")) {
                    if (sv->kind != ltx::JsonVal::Kind::Int || sv->i < 0) throw CliError("job seed must be a non-negative integer");
                    seed = static_cast<uint64_t>(sv->i);
                }
                if (const ltx::JsonVal* ov = v.find("out")) {
                    if (ov->kind != ltx::JsonVal::Kind::String) throw CliError("job out must be a string");
                    out_path = ov->s;
                }
            } else {
                std::vector<std::string> fields;
                std::string_view rest(line);
                for (;;) {
                    const size_t tab = rest.find('\t');
                    fields.emplace_back(trim(rest.substr(0, tab)));
                    if (tab == std::string_view::npos) break;
                    rest.remove_prefix(tab + 1);
                }
                if (fields.size() > 3) throw CliError("tab-separated job has more than 3 fields");
                if (line_no == 1 && fields[0] == "tokens_file") continue; // optional header row
                tokens_path = fields[0];
                if (fields.size() >= 2 && !fields[1].empty() && !parse_number(fields[1], seed))
                    throw CliError("job seed is not a uint64");
                if (fields.size() == 3) out_path = fields[2];
            }
        } catch (const CliError& e) {
            throw CliError(jobs_file + ": line " + std::to_string(line_no) + ": " + e.what());
        } catch (const std::exception& e) {
            throw CliError(jobs_file + ": line " + std::to_string(line_no) + ": " + e.what());
        }
        if (tokens_path.empty()) throw CliError(jobs_file + ": line " + std::to_string(line_no) + ": empty tokens_file");
        fs::path tp(tokens_path);
        if (tp.is_relative()) tp = base_dir / tp;
        JobSpec job;
        job.tokens_file = tp.lexically_normal().string();
        job.tokens = read_tokens_file(job.tokens_file);
        job.seed = seed;
        if (!out_path.empty()) job.out = out_path;
        else if (!default_out.empty()) job.out = default_out + "_job" + std::to_string(out.size());
        else job.out = "minimax_h3_job" + std::to_string(out.size());
        if (out.size() >= kMaxJobs) throw CliError(jobs_file + ": more than " + std::to_string(kMaxJobs) + " jobs");
        out.push_back(std::move(job));
    }
    if (out.empty()) throw CliError(jobs_file + ": contains no jobs");
    return out;
}

constexpr const char* kUsage =
    "Usage: arcane_minimax_h3 --model-dir DIR (--tokens-file FILE | --jobs-file FILE) [options]\n"
    "\n"
    "MiniMax-H3 text-to-video with stereo 32 kHz sound on Intel Arc Pro B70 (0xE2xx) cards.\n"
    "\n"
    "Model files\n"
    "  --model-dir DIR        Comfy dir with diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors and\n"
    "                         text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors\n"
    "  --vae-dir DIR          Official dir with vae/diffusion_pytorch_model.safetensors.index.json and\n"
    "                         audio_vae/diffusion_pytorch_model.safetensors (default: --model-dir)\n"
    "\n"
    "Input\n"
    "  --tokens-file FILE     comma/whitespace separated token IDs (O_NOFOLLOW regular file, <= 1 MiB)\n"
    "  --jobs-file FILE       JSONL or tab-separated jobs {tokens_file, seed, out} (mutually exclusive with --tokens-file)\n"
    "  --out PREFIX           output prefix (<out>.rgb24, <out>.wav, <out>.mp4, or latents with --skip-vae)\n"
    "  --json FILE            JSON receipt path (also written with ok:false on failure)\n"
    "\n"
    "Generation\n"
    "  --steps N              Euler NFE steps, 1..200 (default 50; dual shifts video=12, audio=3)\n"
    "  --seed U64             seed (default 42)\n"
    "  --width N --height N   multiples of 32 (default 960 x 544)\n"
    "  --frames N             5..15 seconds at 24 fps before 17n+5 alignment (default 124)\n"
    "  --256grf               use L0 BF16 256-GRF GEMM and L0 FA2 HD=128 where shapes fit (default ON)\n"
    "  --no-256grf            use the ESIMD kernels instead of both L0 runners\n"
    "  --duet                 run N/2 concurrent 2-card pairs (up to 3 pairs on 6 cards); a pair with 2 or more jobs overlaps\n"
    "                         them two at a time (staggered ping-pong between its cards, same output bits)\n"
    "  --vae-bf16             opt-in fast Video VAE: BF16 XMX for the ViT block linears, less card memory. Lossy: pixels differ\n"
    "                         slightly from the default, which stays strict FP32\n"
    "  --skip-te              diagnostic synthetic text states instead of loading the text encoder\n"
    "  --skip-vae             save denoised latents only; skip VAE decode, RGB/WAV and MP4\n"
    "  --no-mp4               do not run ffmpeg mux\n"
    "\n"
    "Cards\n"
    "  --cards BDF,...        explicit unique PCI BDFs of 0xE2xx cards (default: first 2 B-series cards)\n"
    "  --splits N,...         N-1 ascending block split boundaries (default: 25 for 2 cards, balanced otherwise)\n"
    "\n"
    "  --version, --help\n"
    "\n"
    "Set ZES_ENABLE_SYSMAN=1 where cards need it to report free memory.\n";

struct Cli {
    bool help = false, version = false;
    std::string model_dir, vae_dir, tokens_file, jobs_file, out, json;
    std::vector<JobSpec> jobs;
    std::vector<std::string> cards_bdf;
    std::vector<int> splits;
    int steps = 50;
    uint64_t seed = 42;
    int width = 960, height = 544, frames = 124;
    bool use_256grf = true, duet = false, vae_bf16 = false, skip_te = false, skip_vae = false, mp4 = true;

    std::string dit_path() const { return (fs::path(model_dir) / "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors").string(); }
    std::string te_path() const {
        return (fs::path(model_dir) / "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors").string();
    }
    std::string vvae_index_path() const {
        return (fs::path(vae_dir) / "vae/diffusion_pytorch_model.safetensors.index.json").string();
    }
    std::string avae_path() const {
        return (fs::path(vae_dir) / "audio_vae/diffusion_pytorch_model.safetensors").string();
    }
};

// The shard files of a safetensors index, under the name rules of MiniMaxH3VideoShardSet::open().
std::set<std::string> read_index_shards(const std::string& index_path) {
    try {
        const ltx::JsonVal root = ltx::parse_json(h3::video_vae_read_small_file(index_path));
        const ltx::JsonVal* map = root.find("weight_map");
        if (!map || map->kind != ltx::JsonVal::Kind::Object || map->obj.empty()) throw CliError("no non-empty weight_map");
        std::set<std::string> shards;
        for (const auto& [tensor, file] : map->obj) {
            if (file.kind != ltx::JsonVal::Kind::String) throw CliError("the weight_map entry of " + tensor + " is not a string");
            if (file.s.empty() || file.s.find_first_of("/\\") != std::string::npos || file.s.find("..") != std::string::npos)
                throw CliError("unsafe shard file name " + quote(file.s));
            shards.insert(file.s);
        }
        return shards;
    } catch (const std::exception& e) {
        throw CliError(index_path + ": " + e.what());
    }
}

Cli parse_cli(int argc, char** argv) {
    Cli c;
    bool saw_256grf = false;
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
        else if (flag == "--vae-dir") c.vae_dir = value();
        else if (flag == "--tokens-file") c.tokens_file = value();
        else if (flag == "--jobs-file") c.jobs_file = value();
        else if (flag == "--out") c.out = value();
        else if (flag == "--json") c.json = value();
        else if (flag == "--cards") c.cards_bdf = parse_bdf_list(value());
        else if (flag == "--splits") {
            if (!parse_int_list(value(), c.splits)) throw CliError("--splits must be comma-separated integers");
        } else if (flag == "--steps") number(c.steps);
        else if (flag == "--seed") number(c.seed);
        else if (flag == "--width") number(c.width);
        else if (flag == "--height") number(c.height);
        else if (flag == "--frames") number(c.frames);
        else if (flag == "--256grf") {
            if (saw_256grf && !c.use_256grf) throw CliError("cannot pass both --256grf and --no-256grf");
            saw_256grf = true;
            c.use_256grf = true;
        } else if (flag == "--no-256grf") {
            if (saw_256grf && c.use_256grf) throw CliError("cannot pass both --256grf and --no-256grf");
            saw_256grf = true;
            c.use_256grf = false;
        }
        else if (flag == "--duet") c.duet = true;
        else if (flag == "--vae-bf16") c.vae_bf16 = true;
        else if (flag == "--skip-te") c.skip_te = true;
        else if (flag == "--skip-vae") c.skip_vae = true;
        else if (flag == "--no-mp4") c.mp4 = false;
        else throw CliError("unknown argument " + flag);
    }
    if (c.help || c.version) return c;

    if (c.model_dir.empty()) throw CliError("--model-dir is required");
    if (c.tokens_file.empty() == c.jobs_file.empty()) throw CliError("give exactly one of --tokens-file or --jobs-file");
    if (c.out.empty() && c.jobs_file.empty()) throw CliError("--out is required with --tokens-file");
    if (!c.out.empty() && c.out.back() == '/') throw CliError("--out must be a file name prefix, not a directory");
    if (c.vae_dir.empty()) c.vae_dir = c.model_dir;

    if (c.steps < 1 || c.steps > 200) throw CliError("--steps must be in [1, 200]");
    try {
        const h3::MiniMaxH3Geometry g = h3::minimax_h3_geometry(c.frames, c.height, c.width);
        (void)g;
        h3::MiniMaxH3Scheduler sched;
        sched.nfe = c.steps;
        if (sched.video_sigmas().size() != sched.audio_sigmas().size())
            throw CliError("--steps produces unequal video and audio sigma grids");
    } catch (const CliError&) {
        throw;
    } catch (const std::exception& e) {
        throw CliError(e.what());
    }
    if (!c.splits.empty()) {
        if (c.splits.size() > kMaxCards - 1) throw CliError("--splits has too many entries");
        const int max_blocks = h3::MiniMaxH3DitConfig{}.blocks;
        for (size_t i = 0; i < c.splits.size(); ++i)
            if (c.splits[i] <= 0 || c.splits[i] >= max_blocks || (i > 0 && c.splits[i] <= c.splits[i - 1]))
                throw CliError("--splits must be strictly increasing integers in [1, " + std::to_string(max_blocks - 1) + "]");
    }

    const auto require_file = [](const std::string& p, const char* what) {
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) throw CliError(std::string(what) + ": no such regular file: " + p);
    };
    require_file(c.dit_path(), "DiT checkpoint");
    if (!c.skip_te) require_file(c.te_path(), "TE checkpoint");
    if (!c.skip_vae) {
        require_file(c.vvae_index_path(), "video VAE index");
        for (const std::string& shard : read_index_shards(c.vvae_index_path()))
            require_file((fs::path(c.vvae_index_path()).parent_path() / shard).string(), "video VAE shard");
        require_file(c.avae_path(), "audio VAE checkpoint");
    }

    std::vector<JobSpec> jobs;
    if (!c.tokens_file.empty()) {
        require_file(c.tokens_file, "--tokens-file");
        jobs.push_back(JobSpec{c.tokens_file, read_tokens_file(c.tokens_file), c.seed, c.out});
    } else {
        jobs = read_jobs(c.jobs_file, c.seed, c.out);
    }
    std::vector<std::string> input_paths = {c.dit_path(), c.vvae_index_path(), c.avae_path(), c.te_path(), c.jobs_file};
    for (const JobSpec& j : jobs) input_paths.push_back(j.tokens_file);
    std::vector<std::string> used_outs;
    const auto check_out_unique = [&](const std::string& path, const char* what) {
        check_output_path(path, what);
        for (const std::string& in : input_paths)
            if (!in.empty() && same_path(path, in)) throw CliError(std::string(what) + " is also an input file: " + path);
        for (const std::string& prev : used_outs)
            if (same_path(path, prev)) throw CliError("two outputs share the same path: " + path);
        used_outs.push_back(path);
    };
    for (const JobSpec& j : jobs) {
        if (!c.skip_vae) {
            check_out_unique(j.out + ".rgb24", "--out");
            check_out_unique(j.out + ".wav", "--out");
            if (c.mp4) check_out_unique(j.out + ".mp4", "--out");
        } else {
            check_out_unique(j.out + ".video_latents.f32", "--out");
            check_out_unique(j.out + ".audio_latents.f32", "--out");
        }
    }
    if (!c.json.empty()) {
        if (c.json.back() == '/' || c.json.ends_with(".safetensors")) throw CliError("--json must name a JSON file");
        check_out_unique(c.json, "--json");
    }
    c.jobs = std::move(jobs);
    return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// Cards: strict 0xE2xx B-series + unique PCI BDF matching
// ---------------------------------------------------------------------------------------------------------------------
struct Cards {
    std::vector<int> indices; // indices into the Intel Level Zero GPU list
    std::vector<sycl::device> devices;
    std::vector<std::string> pci; // BDF reported by each selected card
};

Cards select_cards(const std::vector<std::string>& wanted_canonical_bdf) {
    std::vector<sycl::device> gpus;
    for (const sycl::device& d : sycl::device::get_devices(sycl::info::device_type::gpu))
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero && d.get_info<sycl::info::device::vendor_id>() == 0x8086u)
            gpus.push_back(d);

    const auto is_b_series = [](const sycl::device& d) {
        return d.has(sycl::aspect::ext_intel_device_id) &&
               (static_cast<uint32_t>(d.get_info<sycl::ext::intel::info::device::device_id>()) & 0xFF00u) == 0xE200u;
    };

    Cards c;
    if (wanted_canonical_bdf.empty()) {
        std::vector<int> b_indices;
        for (size_t i = 0; i < gpus.size(); ++i)
            if (is_b_series(gpus[i])) b_indices.push_back(static_cast<int>(i));
        if (b_indices.size() < 2)
            throw std::runtime_error("MiniMax-H3 defaults to 2 B70 cards; found " + std::to_string(b_indices.size()) +
                                     " 0xE2xx card(s) on Level Zero (pass --cards BDF,...)");
        c.indices = {b_indices[0], b_indices[1]};
    } else {
        std::set<int> used_indices;
        for (const std::string& want : wanted_canonical_bdf) {
            int match = -1;
            for (size_t i = 0; i < gpus.size(); ++i) {
                if (!gpus[i].has(sycl::aspect::ext_intel_pci_address)) continue;
                const std::string reported = gpus[i].get_info<sycl::ext::intel::info::device::pci_address>();
                if (canonical_bdf(reported) == want) {
                    match = static_cast<int>(i);
                    break;
                }
            }
            if (match < 0) throw std::runtime_error("--cards: PCI BDF does not match a card on Level Zero");
            if (!is_b_series(gpus[static_cast<size_t>(match)]))
                throw std::runtime_error("--cards: card is not a supported Intel Arc B-series (0xE2xx) GPU");
            if (used_indices.count(match)) throw std::runtime_error("--cards: same physical GPU listed twice");
            used_indices.insert(match);
            c.indices.push_back(match);
        }
    }

    std::set<std::string> unique_pci;
    for (const int idx : c.indices) {
        const sycl::device& d = gpus[static_cast<size_t>(idx)];
        if (!is_b_series(d)) throw std::runtime_error("selected card is not a 0xE2xx Intel Arc B-series GPU");
        if (!d.has(sycl::aspect::ext_intel_pci_address))
            throw std::runtime_error("card does not report a PCI address; set ZES_ENABLE_SYSMAN=1");
        const std::string bdf = d.get_info<sycl::ext::intel::info::device::pci_address>();
        const std::string canon = canonical_bdf(bdf);
        if (bdf.empty() || canon.empty() || !unique_pci.insert(canon).second)
            throw std::runtime_error("duplicate or invalid PCI address among selected cards");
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

std::vector<uint64_t> free_vram_all(const std::vector<sycl::device>& devices) {
    std::vector<uint64_t> out;
    out.reserve(devices.size());
    for (const sycl::device& d : devices) out.push_back(free_vram(d));
    return out;
}

double recovered_pct(const std::vector<uint64_t>& before, const std::vector<uint64_t>& low, const std::vector<uint64_t>& after) {
    double worst = 100.0;
    for (size_t i = 0; i < before.size() && i < low.size() && i < after.size(); ++i) {
        if (before[i] <= low[i]) continue;
        const double pct = 100.0 * static_cast<double>(static_cast<int64_t>(after[i]) - static_cast<int64_t>(low[i])) /
                           static_cast<double>(before[i] - low[i]);
        worst = std::min(worst, std::clamp(pct, 0.0, 100.0));
    }
    return worst;
}

// ---------------------------------------------------------------------------------------------------------------------
// Threads and subprocesses (no shell)
// ---------------------------------------------------------------------------------------------------------------------
// Runs fn(0) .. fn(n - 1) in threads, joins them all and rethrows the first failure. fn polls group.check().
template <class F>
void run_threads(FailureGroup& group, size_t n, F&& fn) {
    std::vector<std::thread> ts;
    ts.reserve(n);
    try {
        for (size_t i = 0; i < n; ++i)
            ts.emplace_back([&, i] {
                try {
                    fn(i);
                } catch (...) {
                    group.record(std::current_exception());
                }
            });
    } catch (...) {
        group.record(std::current_exception()); // a thread did not start
    }
    for (std::thread& t : ts) t.join();
    group.rethrow_if_failed();
}

// Returns raw waitpid status; callers check WIFEXITED && WEXITSTATUS == 0 via exited_zero().
int run_program_status(const std::vector<std::string>& args, bool quiet) {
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
    if (rc != 0) return -1;

    int status = 0, polls_after_cancel = 0;
    for (;;) {
        const pid_t done = ::waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        if (done < 0 && errno != EINTR) throw std::runtime_error("lost track of " + args.front() + ": " + std::strerror(errno));
        if (g_signal != 0) {
            if (polls_after_cancel == 0) (void)::kill(pid, SIGTERM);
            if (++polls_after_cancel == 500) (void)::kill(pid, SIGKILL);
        }
        ::usleep(10'000);
    }
    check_cancel();
    return status;
}

bool exited_zero(int status) { return status >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0; }

void write_mp4(const std::string& out_prefix, int width, int height, int fps) {
    const std::string path = out_prefix + ".mp4";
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

    const std::string size = std::to_string(width) + "x" + std::to_string(height);
    const int status = run_program_status(
        {"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-xerror", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", size, "-r", std::to_string(fps), "-i", "file:" + out_prefix + ".rgb24", "-i", "file:" + out_prefix + ".wav",
         "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-c:v", "libx264", "-pix_fmt",
         "yuv420p", "-x264-params", "threads=1:rc-lookahead=0:keyint=24:mbtree=0", "-c:a", "aac", "-b:a", "128k", "-f", "mp4",
         "file:" + temp},
        false);
    if (!exited_zero(status)) {
        const int desc = (status >= 0 && WIFEXITED(status))
                             ? WEXITSTATUS(status)
                             : (status >= 0 && WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -1);
        throw std::runtime_error("ffmpeg failed with status " + std::to_string(desc));
    }
    const int sfd = ::open(temp.c_str(), O_RDONLY | O_CLOEXEC);
    if (sfd >= 0) {
        (void)::fsync(sfd);
        (void)::close(sfd);
    }
    if (::rename(temp.c_str(), path.c_str()) != 0)
        throw std::runtime_error(path + ": cannot rename the temporary file: " + std::strerror(errno));
    remove.active = false;
}

// ---------------------------------------------------------------------------------------------------------------------
// Media conversion and SHA-256 bundle
// ---------------------------------------------------------------------------------------------------------------------
struct JobHashes {
    std::string video_latents, audio_latents, rgb24, wav, mp4;

    JsonObject json() const {
        return JsonObject().str("video_latents", video_latents).str("audio_latents", audio_latents).str("rgb24", rgb24).str("wav", wav).str("mp4", mp4);
    }
};

std::vector<uint8_t> to_rgb24_bytes(const h3::VideoVaeVolume& v) {
    if (v.b() != 1 || v.c() != 3) throw std::runtime_error("video VAE output must be [1, 3, T, H, W]");
    const size_t T = static_cast<size_t>(v.t()), H = static_cast<size_t>(v.h()), W = static_cast<size_t>(v.w());
    std::vector<uint8_t> rgb(T * H * W * 3);
    size_t at = 0;
    for (int t = 0; t < v.t(); ++t)
        for (int h = 0; h < v.h(); ++h)
            for (int w = 0; w < v.w(); ++w)
                for (int c = 0; c < 3; ++c) {
                    const float x = v.at(0, c, t, h, w);
                    if (!std::isfinite(x)) throw std::runtime_error("decoded video frame contains a non-finite value");
                    rgb[at++] = static_cast<uint8_t>(std::clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f);
                }
    return rgb;
}

void put_le(std::vector<uint8_t>& out, uint32_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}

std::vector<uint8_t> to_wav_bytes(const h3::AudioTensor& stereo, int sample_rate) {
    // stereo is audio_vae_permute_1_0_2 output: [1, 2, N] planar L then R.
    if (stereo.b != 1 || stereo.c != 2 || stereo.l < 1) throw std::runtime_error("permuted audio must be [1, 2, N] with N >= 1");
    if (sample_rate < 1 || sample_rate > (1 << 28)) throw std::runtime_error("bad audio sampling rate");
    const size_t n = static_cast<size_t>(stereo.l);
    const uint64_t data_bytes = uint64_t{n} * 4;
    if (data_bytes > std::numeric_limits<uint32_t>::max() - 36) throw std::runtime_error("audio is too long for WAV");
    const uint32_t rate = static_cast<uint32_t>(sample_rate);
    std::vector<uint8_t> wav;
    wav.reserve(44 + static_cast<size_t>(data_bytes));
    const auto tag = [&](const char* s) { wav.insert(wav.end(), s, s + 4); };
    tag("RIFF");
    put_le(wav, static_cast<uint32_t>(36 + data_bytes), 4);
    tag("WAVE");
    tag("fmt ");
    put_le(wav, 16, 4);
    put_le(wav, 1, 2);
    put_le(wav, 2, 2);
    put_le(wav, rate, 4);
    put_le(wav, rate * 4, 4);
    put_le(wav, 4, 2);
    put_le(wav, 16, 2);
    tag("data");
    put_le(wav, static_cast<uint32_t>(data_bytes), 4);
    for (size_t i = 0; i < n; ++i)
        for (int ch = 0; ch < 2; ++ch) {
            const float x = stereo.at(0, ch, static_cast<int>(i));
            if (!std::isfinite(x)) throw std::runtime_error("decoded audio contains a non-finite sample");
            const int32_t s = static_cast<int32_t>(std::lround(std::clamp(x, -1.0f, 1.0f) * 32767.0f));
            const uint16_t u = static_cast<uint16_t>(s);
            wav.push_back(static_cast<uint8_t>(u & 0xFFu));
            wav.push_back(static_cast<uint8_t>(u >> 8));
        }
    return wav;
}

void write_bytes_file(const std::string& path, const void* data, size_t n) {
    AtomicWriteFile f(path);
    f.write(data, n);
    f.commit();
}

// ---------------------------------------------------------------------------------------------------------------------
// Multi-card video VAE decode: exact reference _decode order, spatial tiles split by split_tile_ranges().
// ---------------------------------------------------------------------------------------------------------------------
h3::VideoVaeVolume decode_video_on_cards(const std::vector<h3::MiniMaxH3VideoVaeRunner*>& runners,
                                        const h3::MiniMaxH3VideoVaeConfig& vcfg, const float* latents, int t_lat, int h_lat, int w_lat,
                                        const FailureGroup& stop) {
    const int n = static_cast<int>(runners.size());
    if (!vcfg.use_tiling) {
        stop.check();
        return runners[0]->decode(latents, 1, t_lat, h_lat, w_lat, true);
    }

    h3::VideoVaeVolume z(1, vcfg.latent_channels, t_lat, h_lat, w_lat);
    const size_t t_stride = static_cast<size_t>(h_lat) * static_cast<size_t>(w_lat);
    for (int c = 0; c < vcfg.latent_channels; ++c)
        for (int t = 0; t < t_lat; ++t)
            for (int h = 0; h < h_lat; ++h)
                for (int w = 0; w < w_lat; ++w) {
                    const size_t idx = (static_cast<size_t>(c) * static_cast<size_t>(t_lat) + static_cast<size_t>(t)) * t_stride +
                                       static_cast<size_t>(h) * static_cast<size_t>(w_lat) + static_cast<size_t>(w);
                    z.at(0, c, t, h, w) =
                        latents[idx] * vcfg.latents_std[static_cast<size_t>(c)] + vcfg.latents_mean[static_cast<size_t>(c)];
                }

    h3::VideoTemporalStitcher stitcher(vcfg, t_lat);
    const h3::VideoTemporalPlan plan = stitcher.plan();
    const h3::VideoVaeTileSplit ys = h3::video_vae_split_tiles(h_lat * vcfg.patch_size, vcfg.tile_sample_min_height,
                                                             vcfg.tile_sample_min_overlap_height, vcfg.patch_size);
    const h3::VideoVaeTileSplit xs = h3::video_vae_split_tiles(w_lat * vcfg.patch_size, vcfg.tile_sample_min_width,
                                                             vcfg.tile_sample_min_overlap_width, vcfg.patch_size);
    const int rows = static_cast<int>(ys.starts.size()), cols = static_cast<int>(xs.starts.size());
    const int total_tiles = rows * cols;
    const std::vector<std::pair<int, int>> ranges = h3::split_tile_ranges(total_tiles, n);

    for (int ci = 0; ci < plan.num_chunks; ++ci) {
        stop.check();
        const int l_clip = h3::video_vae_chunk_latent_frames(plan, ci);
        const int start = ci * plan.tokens_chunk_size;
        h3::VideoVaeVolume chunk_z(1, vcfg.latent_channels, l_clip, h_lat, w_lat);
        for (int c = 0; c < vcfg.latent_channels; ++c)
            for (int t = 0; t < l_clip; ++t)
                for (int h = 0; h < h_lat; ++h)
                    for (int w = 0; w < w_lat; ++w)
                        chunk_z.at(0, c, t, h, w) = z.at(0, c, std::min(start + t, t_lat - 1), h, w);

        std::vector<std::vector<h3::VideoVaeVolume>> per_card(static_cast<size_t>(n));
        FailureGroup chunk_group;
        run_threads(chunk_group, static_cast<size_t>(n), [&](size_t card) {
            chunk_group.check();
            const auto [lo, hi] = ranges[card];
            if (lo < hi) per_card[card] = runners[card]->decode_chunk_tiles(chunk_z, lo, hi, true);
        });
        stop.check();

        std::vector<h3::VideoVaeVolume> tiles(static_cast<size_t>(total_tiles));
        for (int card = 0; card < n; ++card) {
            const auto [lo, hi] = ranges[static_cast<size_t>(card)];
            if (static_cast<int>(per_card[static_cast<size_t>(card)].size()) != hi - lo)
                throw std::runtime_error("video VAE card returned unexpected tile count");
            for (size_t k = 0; k < per_card[static_cast<size_t>(card)].size(); ++k)
                tiles[static_cast<size_t>(lo) + k] = std::move(per_card[static_cast<size_t>(card)][k]);
        }
        h3::VideoVaeVolume chunk_dec = h3::video_vae_stitch_tiles(tiles, rows, cols, ys.overlaps, xs.overlaps);
        stitcher.push(chunk_dec);
    }
    return stitcher.finish(true);
}

// Synthetic deterministic BF16 text states [T, text_dim] for --skip-te parity runs.
std::vector<uint16_t> synthetic_text_states(size_t text_rows, int text_dim, uint64_t seed) {
    std::mt19937 gen(static_cast<uint32_t>(seed ^ (text_rows * uint64_t{0x9e3779b9})));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> out(text_rows * static_cast<size_t>(text_dim));
    for (uint16_t& u : out) u = vid::f32_to_bf16(dist(gen));
    return out;
}

struct JobOutcome {
    std::vector<float> video_latents; // [24, t_lat, h_lat, w_lat] FP32
    std::vector<float> audio_latents; // [2, 32, t_a] FP32
    int decoded_frames = 0, decoded_width = 0, decoded_height = 0;
    double dit_ms = 0.0;
    JobHashes hashes;
    std::vector<std::string> files;
};

double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// ---------------------------------------------------------------------------------------------------------------------
// DiT worker: owns one pipeline over a set of cards, its queues, L0 runners and <= 64 MiB host staging.
// ---------------------------------------------------------------------------------------------------------------------
struct DitWorkerSpec {
    std::vector<sycl::device> devices;
    std::vector<int> device_pos; // index into the run's selected cards
    std::vector<int> splits;
    std::vector<int> job_indices;
};

void run_dit_worker(const Cli& cli, const DitWorkerSpec& wspec, const std::vector<JobSpec>& jobs,
                    const h3::MiniMaxH3PipelineConfig& pcfg, const h3::MiniMaxH3Geometry& geom,
                    const h3::MiniMaxH3PipelineLimits& limits, const std::vector<h3::MiniMaxH3PackedLayout>& layouts,
                    const std::vector<std::vector<uint16_t>>& texts, std::vector<JobOutcome>& outcomes,
                    double& load_ms_out, double& dit_wall_ms_out, std::vector<uint64_t>& free_during_dit,
                    uint64_t& l0_launches_out, uint64_t& ping_pong_pairs_out, Latches& latches, const FailureGroup& stop) {
    std::vector<sycl::queue> queues; // `latches` is the caller's: it outlives them
    queues.reserve(wspec.devices.size());
    latches.reserve(wspec.devices.size());
    for (const sycl::device& d : wspec.devices) {
        auto latch = std::make_shared<ltx::AsyncErrorLatch>();
        sycl::queue q = h3::make_minimax_h3_queue(d, latch);
        latches.push_back(latch);
        queues.push_back(std::move(q));
    }

    // Declared before pipe so pipe destructs before the L0 runners and queues.
    std::vector<b70::video::L0Bf16Xmx256Runner> l0_gemms;
    std::vector<b70::video::L0Bf16Fa2Hd128Runner> l0_fa2s;
    l0_gemms.reserve(wspec.devices.size());
    l0_fa2s.reserve(wspec.devices.size());
    std::vector<h3::MiniMaxH3PipelineStage> stages(wspec.devices.size());
    for (size_t i = 0; i < wspec.devices.size(); ++i) {
        stages[i].queue = queues[i];
        stages[i].async_latch = latches[i];
        if (cli.use_256grf) {
            l0_gemms.emplace_back();
            l0_fa2s.emplace_back();
            if (l0_gemms.back().init(queues[i])) stages[i].l0_gemm = &l0_gemms.back();
            if (l0_fa2s.back().init(queues[i])) {
                const b70::video::L0Fa2Hooks h = b70::video::as_minimax_h3_fa2_hooks(l0_fa2s.back());
                h3::MiniMaxH3Fa2Hooks fh;
                fh.ctx = h.ctx;
                fh.try_attn = h.try_attn;
                fh.drain = h.drain;
                fh.failed = h.failed;
                stages[i].l0_fa2 = fh;
            }
        }
    }

    h3::MiniMaxH3PipelineOptions options;
    options.splits = wspec.splits;
    options.transfer_chunk = kTransferChunk; // 2 cards: 2 x 16 MiB <= 64 MiB cap, strictly host-staged (no P2P)
    options.vram_reserve_bytes = kVramReserveBytes;

    stop.check();
    const auto t_load0 = Clock::now();
    {
        h3::SingleSafetensorsFile file(cli.dit_path());
        auto pipe = std::make_unique<h3::MiniMaxH3DitPipeline>(stages, file, limits, pcfg, options);
        for (size_t i = 0; i < wspec.devices.size(); ++i)
            free_during_dit[static_cast<size_t>(wspec.device_pos[i])] = free_vram(wspec.devices[i]);
        load_ms_out = ms_between(t_load0, Clock::now());

        const auto t_run0 = Clock::now();
        h3::MiniMaxH3Scheduler scheduler;
        scheduler.nfe = cli.steps;
        scheduler.shift_video = 12.0f;
        scheduler.shift_audio = 3.0f;

        const auto store = [&](size_t j, const h3::MiniMaxH3Latents& lat, double ms) {
            JobOutcome& o = outcomes[j];
            o.dit_ms += ms;
            o.video_latents.resize(lat.video.size());
            o.audio_latents.resize(lat.audio.size());
            h3::minimax_h3_unpatchify_video(pcfg, geom, lat.video, o.video_latents);
            h3::minimax_h3_unpatchify_audio(pcfg, geom, lat.audio, o.audio_latents);
            o.hashes.video_latents = sha256_vec(o.video_latents);
            o.hashes.audio_latents = sha256_vec(o.audio_latents);
        };
        size_t idx = 0;
        // Two clips at a time, each on one of the two cards in turn; both are charged half of the pair's time.
        if (cli.duet && wspec.devices.size() == 2 && wspec.job_indices.size() >= 2) {
            for (; idx + 1 < wspec.job_indices.size(); idx += 2) {
                stop.check();
                const size_t j0 = static_cast<size_t>(wspec.job_indices[idx]), j1 = static_cast<size_t>(wspec.job_indices[idx + 1]);
                const auto pt0 = Clock::now();
                h3::MiniMaxH3Latents lat0 = h3::minimax_h3_noise(pcfg, geom, jobs[j0].seed);
                h3::MiniMaxH3Latents lat1 = h3::minimax_h3_noise(pcfg, geom, jobs[j1].seed);
                pipe->denoise_pair({&layouts[j0], texts[j0], &lat0}, {&layouts[j1], texts[j1], &lat1}, scheduler,
                                   [&stop](int, int) { stop.check(); });
                const double pair_ms = ms_between(pt0, Clock::now());
                ++ping_pong_pairs_out;
                store(j0, lat0, pair_ms / 2.0);
                store(j1, lat1, pair_ms / 2.0);
            }
        }
        for (; idx < wspec.job_indices.size(); ++idx) {
            stop.check();
            const size_t j = static_cast<size_t>(wspec.job_indices[idx]);
            const auto jt0 = Clock::now();
            h3::MiniMaxH3Latents lat = h3::minimax_h3_noise(pcfg, geom, jobs[j].seed);
            pipe->set_clip(layouts[j], texts[j]);
            pipe->denoise(lat, scheduler, [&stop](int, int, const h3::MiniMaxH3ForwardTiming&) { stop.check(); });
            store(j, lat, ms_between(jt0, Clock::now()));
        }
        dit_wall_ms_out = ms_between(t_run0, Clock::now());
        for (const auto& g : l0_gemms) l0_launches_out += g.launches();
        for (const auto& f : l0_fa2s) l0_launches_out += f.launches();
        pipe.reset(); // destroy DiT weights/queues' work cleanly before VAEs load
        // A failed Level Zero drain makes the pipeline leak its buffers, which the teardown counter does not see.
        bool l0_ok = true;
        for (auto& g : l0_gemms) l0_ok = g.drain() && !g.failed() && l0_ok;
        for (auto& f : l0_fa2s) l0_ok = f.drain() && !f.failed() && l0_ok;
        if (!l0_ok) throw std::runtime_error("DiT teardown: a Level Zero launch or drain failed");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------------------------------
JsonObject run(const Cli& cli, const std::vector<JobSpec>& jobs) {
    const auto total_t0 = Clock::now();
    const TeardownCheck teardown; // before the first backend
    if (cli.mp4 && !cli.skip_vae)
        if (!exited_zero(run_program_status({"ffmpeg", "-version"}, true)))
            throw CliError("ffmpeg does not run; install it or pass --no-mp4");

    const Cards cards = select_cards(cli.cards_bdf);
    const size_t n = cards.devices.size();
    if (cli.splits.size() + 1 != n && !cli.splits.empty())
        throw CliError("--splits needs N - 1 entries for N selected cards (got " + std::to_string(cards.devices.size()) + ")");
    if (cli.duet && n % 2 != 0) throw CliError("--duet pairs cards in twos and needs an even number of cards");
    if (cli.duet && n > 2 && !cli.splits.empty())
        throw CliError("--splits is not supported with --duet across more than 2 cards (each pair uses split 25)");

    h3::MiniMaxH3PipelineConfig pcfg;
    pcfg.validate();
    const h3::MiniMaxH3Geometry geom = h3::minimax_h3_geometry(cli.frames, cli.height, cli.width);
    geom.validate(pcfg);

    const auto text_rows = [&](size_t j) {
        const size_t tokens = jobs[j].tokens.size();
        return cli.skip_te ? std::clamp<size_t>(tokens, 1, 512) : tokens;
    };
    for (size_t j = 0; j < jobs.size(); ++j) {
        const int64_t packed = static_cast<int64_t>(text_rows(j)) + geom.audio_rows(pcfg) + geom.video_rows(pcfg);
        if (packed > kMaxPackedTokens)
            throw CliError("job " + std::to_string(j) + " packs " + std::to_string(packed) + " text, audio and video tokens; the limit is " +
                           std::to_string(kMaxPackedTokens) + " (use a smaller size, fewer frames or a shorter prompt)");
    }

    std::vector<h3::MiniMaxH3PackedLayout> layouts;
    std::vector<std::vector<uint16_t>> texts(jobs.size());
    size_t max_tokens = 1, max_text_rows = 1;
    for (size_t j = 0; j < jobs.size(); ++j) {
        max_tokens = std::max(max_tokens, jobs[j].tokens.size());
        if (cli.skip_te) texts[j] = synthetic_text_states(text_rows(j), pcfg.dit.text_dim, jobs[j].seed);
        max_text_rows = std::max(max_text_rows, text_rows(j));
    }
    // TE pass on card 0, fully unloaded before DiT loads.
    const std::vector<uint64_t> free_before = free_vram_all(cards.devices);
    double te_load_ms = 0.0, te_ms = 0.0, vram_freed_pct = 100.0;
    std::vector<uint64_t> free_after_te = free_before;

    if (!cli.skip_te) {
        std::cerr << "arcane_minimax_h3: running TE on card 0 (" << cards.pci[0] << ")\n";
        std::vector<uint64_t> free_low_te = free_before;
        const auto latch = std::make_shared<ltx::AsyncErrorLatch>(); // outlives the queue
        {
            sycl::queue q = h3::make_minimax_h3_te_queue(cards.devices[0], latch);
            {
                ltx::SingleSafetensorsFile te_file(cli.te_path());
                h3::minimax_h3_te_config te_cfg;
                te_cfg.hidden = pcfg.dit.text_dim; // both 5120
                te_cfg.vocab = kTeVocab;
                h3::validate_minimax_h3_te_config(te_cfg);
                const auto t0 = Clock::now();
                MiniMaxH3TeRunner te(q, te_file, te_cfg, static_cast<int>(max_tokens), kVramReserveBytes, latch);
                te_load_ms = ms_between(t0, Clock::now());
                for (size_t j = 0; j < jobs.size(); ++j) {
                    check_cancel();
                    const auto j0 = Clock::now();
                    std::vector<uint16_t> states = te.forward(jobs[j].tokens);
                    te_ms += ms_between(j0, Clock::now());
                    if (states.size() != jobs[j].tokens.size() * static_cast<size_t>(pcfg.dit.text_dim))
                        throw std::runtime_error("TE output size does not match token count * text_dim");
                    texts[j] = std::move(states);
                }
                latch->throw_if_failed("MiniMax-H3 TE forward");
                free_low_te = free_vram_all(cards.devices);
                te.unload();
            }
            // q is destroyed on scope exit; TE context is gone before DiT loads.
        }
        teardown.check("TE teardown", {latch});
        free_after_te = free_vram_all(cards.devices);
        vram_freed_pct = recovered_pct(free_before, free_low_te, free_after_te);
        check_cancel();
    }

    for (size_t j = 0; j < jobs.size(); ++j) {
        layouts.push_back(h3::build_minimax_h3_layout(pcfg, geom, static_cast<int>(text_rows(j))));
    }

    // DiT phase (all pipelines live inside worker threads and are destroyed before it returns).
    h3::MiniMaxH3PipelineLimits limits;
    limits.text_rows = static_cast<int>(max_text_rows);
    limits.video_rows = geom.video_rows(pcfg);
    limits.audio_rows = geom.audio_rows(pcfg);
    limits.gemm_rows = 0;
    limits.validate();

    std::vector<DitWorkerSpec> worker_specs;
    if (!cli.duet) {
        DitWorkerSpec w;
        w.devices = cards.devices;
        for (size_t i = 0; i < n; ++i) w.device_pos.push_back(static_cast<int>(i));
        if (!cli.splits.empty()) w.splits = cli.splits;
        else if (n == 2) w.splits = {25};
        for (size_t j = 0; j < jobs.size(); ++j) w.job_indices.push_back(static_cast<int>(j));
        worker_specs.push_back(std::move(w));
    } else {
        const size_t num_pairs = n / 2; // 2 cards -> 1 pair; 6 cards -> 3 concurrent 2-card pairs
        for (size_t p = 0; p < num_pairs; ++p) {
            DitWorkerSpec w;
            w.devices = {cards.devices[2 * p], cards.devices[2 * p + 1]};
            w.device_pos = {static_cast<int>(2 * p), static_cast<int>(2 * p + 1)};
            w.splits = (num_pairs == 1 && !cli.splits.empty()) ? cli.splits : std::vector<int>{25};
            for (size_t j = p; j < jobs.size(); j += num_pairs) w.job_indices.push_back(static_cast<int>(j));
            if (!w.job_indices.empty()) worker_specs.push_back(std::move(w));
        }
    }

    std::cerr << "arcane_minimax_h3: denoising " << jobs.size() << " job(s), " << geom.latent_width * 16 << "x"
              << geom.latent_height * 16 << ", steps=" << cli.steps << (cli.duet ? " (duet)" : "") << "\n";
    std::vector<JobOutcome> outcomes(jobs.size());
    std::vector<double> worker_load_ms(worker_specs.size(), 0.0), worker_dit_ms(worker_specs.size(), 0.0);
    std::vector<uint64_t> worker_l0(worker_specs.size(), 0), worker_pairs(worker_specs.size(), 0);
    std::vector<uint64_t> free_during_dit = free_after_te;

    FailureGroup dit_group;
    std::vector<Latches> worker_latches(worker_specs.size());
    run_threads(dit_group, worker_specs.size(), [&](size_t wi) {
        run_dit_worker(cli, worker_specs[wi], jobs, pcfg, geom, limits, layouts, texts, outcomes, worker_load_ms[wi],
                       worker_dit_ms[wi], free_during_dit, worker_l0[wi], worker_pairs[wi], worker_latches[wi], dit_group);
    });
    for (const Latches& latches : worker_latches) teardown.check("DiT teardown", latches);
    check_cancel();
    // Workers only wrote disjoint free_during_dit slots for their own cards; run_threads joined them all.
    const std::vector<uint64_t> free_after_dit = free_vram_all(cards.devices);
    const double dit_freed_pct = recovered_pct(free_after_te, free_during_dit, free_after_dit);
    vram_freed_pct = cli.skip_te ? dit_freed_pct : std::min(vram_freed_pct, dit_freed_pct);

    double dit_load_ms = 0.0, dit_ms = 0.0;
    uint64_t l0_launches = 0, ping_pong_pairs = 0;
    for (size_t wi = 0; wi < worker_specs.size(); ++wi) {
        dit_load_ms = std::max(dit_load_ms, worker_load_ms[wi]);
        dit_ms = std::max(dit_ms, worker_dit_ms[wi]);
        l0_launches += worker_l0[wi];
        ping_pong_pairs += worker_pairs[wi];
    }

    if (cli.skip_vae) {
        for (size_t j = 0; j < jobs.size(); ++j) {
            check_cancel();
            JobOutcome& o = outcomes[j];
            const std::string vpath = jobs[j].out + ".video_latents.f32";
            const std::string apath = jobs[j].out + ".audio_latents.f32";
            write_bytes_file(vpath, o.video_latents.data(), o.video_latents.size() * sizeof(float));
            write_bytes_file(apath, o.audio_latents.data(), o.audio_latents.size() * sizeof(float));
            o.files = {vpath, apath};
        }
        check_cancel();
    }

    // VAE phase: VAE runners are loaded once after DiT teardown, reused for every job, and unloaded before ffmpeg.
    double vae_load_ms = 0.0, vvae_ms = 0.0, avae_ms = 0.0, mux_ms = 0.0;
    int audio_sr = 32000;
    if (!cli.skip_vae) {
        h3::MiniMaxH3VideoVaeConfig vcfg;
        vcfg.validate();
        h3::MiniMaxH3AudioVaeConfig acfg;
        acfg.validate();
        audio_sr = acfg.sampling_rate;
        const size_t audio_card = n - 1; // audio VAE overlaps video VAE on the last card

        Latches vl; // one per card, then the audio VAE's; they outlive the queues
        {
            std::vector<sycl::queue> vq;
            vq.reserve(n);
            vl.reserve(n + 1);
            for (size_t i = 0; i < n; ++i) {
                auto latch = std::make_shared<ltx::AsyncErrorLatch>();
                sycl::queue q = h3::make_minimax_h3_video_vae_queue(cards.devices[i], latch);
                vl.push_back(latch);
                vq.push_back(std::move(q));
            }
            const auto alatch = vl.emplace_back(std::make_shared<ltx::AsyncErrorLatch>());
            sycl::queue aq = h3::make_minimax_h3_audio_vae_queue(cards.devices[audio_card], alatch);

            const auto t_vload0 = Clock::now();
            std::vector<std::unique_ptr<h3::MiniMaxH3VideoVaeRunner>> vrun;
            vrun.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                h3::MiniMaxH3VideoVaeOptions vo;
                vo.vram_reserve_bytes = kVramReserveBytes;
                vo.async_latch = vl[i];
                vo.bf16_gemm = cli.vae_bf16;
                vrun.push_back(h3::make_minimax_h3_video_vae_runner(vq[i], cli.vvae_index_path(), vcfg, vo));
            }
            h3::MiniMaxH3AudioVaeOptions ao;
            ao.vram_reserve_bytes = kVramReserveBytes;
            ao.async_latch = alatch;
            std::unique_ptr<h3::MiniMaxH3AudioVaeRunner> arun =
                h3::make_minimax_h3_audio_vae_runner(aq, cli.avae_path(), acfg, geom.audio_latents, 2, ao);
            vae_load_ms = ms_between(t_vload0, Clock::now());

            std::vector<h3::MiniMaxH3VideoVaeRunner*> vptrs;
            for (const auto& r : vrun) vptrs.push_back(r.get());

            for (size_t j = 0; j < jobs.size(); ++j) {
                check_cancel();
                h3::AudioTensor stereo;
                h3::VideoVaeVolume video;
                double avae_job_ms = 0.0, vvae_job_ms = 0.0;
                FailureGroup vae_group;
                std::thread audio_t([&] {
                    try {
                        vae_group.check();
                        const auto a0 = Clock::now();
                        h3::AudioTensor mono = arun->decode(outcomes[j].audio_latents.data(), 2, geom.audio_latents, false);
                        stereo = h3::audio_vae_permute_1_0_2(mono);
                        avae_job_ms = ms_between(a0, Clock::now());
                    } catch (...) {
                        vae_group.record(std::current_exception());
                    }
                });
                try {
                    const auto v0 = Clock::now();
                    // Card-0 queue device span over the whole VAE decode: never double-counts concurrent cards and
                    // never mixes the overlapping audio VAE (which records its own queue span separately).
                    const bool vv_prof = h3_cli_prof_on() && !vq.empty() && vq[0].has_property<sycl::property::queue::enable_profiling>();
                    std::optional<sycl::event> vv_b0, vv_b1;
                    if (vv_prof) vv_b0 = vq[0].ext_oneapi_submit_barrier();
                    video = decode_video_on_cards(vptrs, vcfg, outcomes[j].video_latents.data(), geom.latent_frames,
                                                  geom.latent_height, geom.latent_width, vae_group);
                    if (vv_prof) {
                        vv_b1 = vq[0].ext_oneapi_submit_barrier();
                        vv_b1->wait_and_throw();
                        try {
                            const uint64_t ta = vv_b0->get_profiling_info<sycl::info::event_profiling::command_start>();
                            const uint64_t tb = vv_b1->get_profiling_info<sycl::info::event_profiling::command_end>();
                            if (tb >= ta) h3::minimax_h3_video_vae_dev_prof_add_total(static_cast<double>(tb - ta) * 1e-6);
                        } catch (...) {}
                    }
                    vvae_job_ms = ms_between(v0, Clock::now());
                } catch (...) {
                    vae_group.record(std::current_exception());
                }
                audio_t.join();
                vae_group.rethrow_if_failed();

                vvae_ms += vvae_job_ms;
                avae_ms += avae_job_ms;
                check_cancel();

                JobOutcome& o = outcomes[j];
                o.decoded_frames = video.t();
                o.decoded_width = video.w();
                o.decoded_height = video.h();
                std::vector<uint8_t> rgb = to_rgb24_bytes(video);
                std::vector<uint8_t> wav = to_wav_bytes(stereo, audio_sr);
                o.hashes.rgb24 = sha256_vec(rgb);
                o.hashes.wav = sha256_vec(wav);
                const std::string rgb_path = jobs[j].out + ".rgb24", wav_path = jobs[j].out + ".wav";
                write_bytes_file(rgb_path, rgb.data(), rgb.size());
                write_bytes_file(wav_path, wav.data(), wav.size());
                o.files.push_back(rgb_path);
                o.files.push_back(wav_path);
            }
            // VAE runners, queues and contexts go out of scope (and free VRAM) before ffmpeg starts.
        }
        teardown.check("VAE teardown", vl);

        if (cli.mp4) {
            for (size_t j = 0; j < jobs.size(); ++j) {
                check_cancel();
                const auto m0 = Clock::now();
                write_mp4(jobs[j].out, outcomes[j].decoded_width, outcomes[j].decoded_height, kFps);
                mux_ms += ms_between(m0, Clock::now());
                outcomes[j].hashes.mp4 = sha256_file(jobs[j].out + ".mp4");
                outcomes[j].files.push_back(jobs[j].out + ".mp4");
            }
        }
    }

    const double total_ms = ms_between(total_t0, Clock::now());
    JsonObject hashes = outcomes[0].hashes.json();
    std::vector<std::string> job_json;
    for (size_t j = 0; j < jobs.size(); ++j) {
        const JobOutcome& o = outcomes[j];
        const std::string files_json = json_array(o.files, [](const std::string& s) { return quote(s); });
        job_json.push_back(JsonObject()
                               .str("out", jobs[j].out)
                               .integer("seed", jobs[j].seed)
                               .integer("tokens", static_cast<uint64_t>(jobs[j].tokens.size()))
                               .integer("frames", static_cast<uint64_t>(o.decoded_frames))
                               .number("dit_ms", o.dit_ms)
                               .raw("sha256", o.hashes.json().text())
                               .raw("files", files_json)
                               .text());
    }

    JsonObject receipt;
    receipt.flag("ok", true)
        .str("tool", "arcane_minimax_h3")
        .str("version", kVersion)
        .raw("cards", json_array(cards.pci, [](const std::string& s) { return quote(s); }))
        .raw("card_indices", json_array(cards.indices, [](const int& x) { return std::to_string(x); }))
        .integer("num_cards", static_cast<uint64_t>(n))
        .integer("steps", static_cast<uint64_t>(cli.steps))
        .integer("seed", cli.seed)
        .flag("duet", cli.duet)
        .integer("ping_pong_pairs", ping_pong_pairs)
        .number("load_ms", te_load_ms + dit_load_ms + vae_load_ms)
        .number("te_ms", te_ms)
        .number("dit_ms", dit_ms)
        .number("vvae_ms", vvae_ms)
        .number("avae_ms", avae_ms)
        .number("mux_ms", mux_ms)
        .number("total_ms", total_ms)
        .number("vmhwm_mib", peak_host_mib())
        .number("vram_freed_pct", vram_freed_pct)
        .raw("sha256", hashes.text());
    receipt.number("te_load_ms", te_load_ms)
        .number("dit_load_ms", dit_load_ms)
        .number("vae_load_ms", vae_load_ms)
        .integer("width", static_cast<uint64_t>(cli.width))
        .integer("height", static_cast<uint64_t>(cli.height))
        .integer("frames_requested", static_cast<uint64_t>(cli.frames))
        .integer("audio_sample_rate", static_cast<uint64_t>(audio_sr))
        .flag("use_256grf", cli.use_256grf)
        .integer("l0_launches", l0_launches)
        .flag("vae_bf16", cli.vae_bf16)
        .flag("skip_te", cli.skip_te)
        .flag("skip_vae", cli.skip_vae)
        .raw("jobs", json_array(job_json, [](const std::string& s) { return s; }));

    // Device-timestamp report: B70_PROF=1 only (B70_PROF=0 JSON and stderr are unchanged).
    if (h3_cli_prof_on()) {
        const h3::MinimaxH3DitDevProf dit = h3::minimax_h3_dit_dev_prof_snapshot();
        const h3::MinimaxH3VideoVaeDevProf vv = h3::minimax_h3_video_vae_dev_prof_snapshot();
        const h3::MinimaxH3AudioVaeDevProf av = h3::minimax_h3_audio_vae_dev_prof_snapshot();
        const double te_dev = h3::minimax_h3_te_dev_prof_snapshot_ms();
        const double nsteps = static_cast<double>(dit.steps ? dit.steps : 1);
        if (dit.steps > 0 || dit.incomplete_steps > 0) {
            std::fprintf(stderr,
                         "[B70_PROF:minimax_h3_dit] steps=%llu incomplete_steps=%llu dev_ms_total=%.3f dev_ms_step=%.3f embed_ms=%.3f hop_ms=%.3f blocks_ms=%.3f final_layer_ms=%.3f\n",
                         static_cast<unsigned long long>(dit.steps), static_cast<unsigned long long>(dit.incomplete_steps),
                         dit.dev_ms_total, dit.dev_ms_total / nsteps,
                         dit.embed_ms / nsteps, dit.hop_ms / nsteps, dit.blocks_ms / nsteps, dit.final_layer_ms / nsteps);
        }
        std::fprintf(stderr, "[B70_PROF:minimax_h3_video_vae] dev_ms_total=%.3f upload_pack_ms=%.3f blocks_ms=%.3f norm_out_proj_download_ms=%.3f decodes=%llu\n",
                     vv.dev_ms_total, vv.upload_pack_ms, vv.blocks_ms, vv.norm_out_proj_download_ms,
                     static_cast<unsigned long long>(vv.decodes));
        std::fprintf(stderr, "[B70_PROF:minimax_h3_audio_vae] dev_ms_total=%.3f decodes=%llu\n",
                     av.dev_ms_total, static_cast<unsigned long long>(av.decodes));
        if (te_dev > 0.0) std::fprintf(stderr, "[B70_PROF:minimax_h3_te] dev_ms_total=%.3f\n", te_dev);

        receipt.raw("dev_prof", JsonObject()
                                    .raw("minimax_h3_dit", JsonObject()
                                                             .integer("steps", dit.steps)
                                                             .integer("incomplete_steps", dit.incomplete_steps)
                                                             .number("dev_ms_total", dit.dev_ms_total).number("dev_ms_step", dit.dev_ms_total / nsteps)
                                                             .number("embed_ms", dit.embed_ms / nsteps).number("hop_ms", dit.hop_ms / nsteps)
                                                             .number("blocks_ms", dit.blocks_ms / nsteps).number("final_layer_ms", dit.final_layer_ms / nsteps)
                                                             .number("embed_total_ms", dit.embed_ms).number("hop_total_ms", dit.hop_ms)
                                                             .number("blocks_total_ms", dit.blocks_ms).number("final_layer_total_ms", dit.final_layer_ms).text())
                                    .raw("minimax_h3_video_vae", JsonObject()
                                                                    .number("dev_ms_total", vv.dev_ms_total)
                                                                    .number("upload_pack_ms", vv.upload_pack_ms).number("blocks_ms", vv.blocks_ms)
                                                                    .number("norm_out_proj_download_ms", vv.norm_out_proj_download_ms)
                                                                    .integer("decodes", vv.decodes).integer("tile_calls", vv.tile_calls).text())
                                    .raw("minimax_h3_audio_vae", JsonObject().number("dev_ms_total", av.dev_ms_total)
                                                                             .integer("decodes", av.decodes).text())
                                    .raw("minimax_h3_te", JsonObject().number("dev_ms_total", te_dev).text()).text());
    }

    std::cout << "ok total_ms=" << number_text(total_ms) << " dit_ms=" << number_text(dit_ms)
              << " vvae_ms=" << number_text(vvae_ms) << " avae_ms=" << number_text(avae_ms)
              << " vram_freed_pct=" << number_text(vram_freed_pct) << " out=" << jobs[0].out << std::endl;
    return receipt;
}

int fail(const Cli& cli, const char* what, int code) {
    std::cerr << "arcane_minimax_h3: " << what << '\n';
    if (cli.json.empty()) return code;
    try {
        write_receipt_file(cli.json, JsonObject()
                                         .flag("ok", false)
                                         .str("tool", "arcane_minimax_h3")
                                         .str("version", kVersion)
                                         .str("error", what)
                                         .integer("exit_code", static_cast<uint64_t>(code))
                                         .flag("duet", cli.duet)
                                         .flag("use_256grf", cli.use_256grf)
                                         .number("vmhwm_mib", peak_host_mib())
                                         .text());
    } catch (const std::exception& e) {
        std::cerr << "arcane_minimax_h3: cannot write the receipt: " << e.what() << '\n';
    }
    return code;
}

} // namespace

int main(int argc, char** argv) {
    install_signal_handlers();
    Cli cli; // stays empty, without a receipt path, until the whole command line is valid
    try {
        cli = parse_cli(argc, argv);
        if (cli.help) {
            std::cout << kUsage;
            return 0;
        }
        if (cli.version) {
            std::cout << "arcane_minimax_h3 " << kVersion << '\n';
            return 0;
        }
        const JsonObject receipt = run(cli, cli.jobs);
        if (!cli.json.empty()) write_receipt_file(cli.json, receipt.text());
        return 0;
    } catch (const CliError& e) {
        const int code = fail(cli, e.what(), 2);
        std::cerr << "Try arcane_minimax_h3 --help\n";
        return code;
    } catch (const Cancelled& e) {
        const int sig = g_signal.load(std::memory_order_relaxed);
        return fail(cli, e.what(), 128 + (sig != 0 ? sig : SIGTERM));
    } catch (const std::exception& e) {
        return fail(cli, e.what(), 1);
    } catch (...) {
        return fail(cli, "unknown error", 1);
    }
}
