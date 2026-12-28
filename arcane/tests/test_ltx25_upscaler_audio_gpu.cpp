// test_ltx25_upscaler_audio_gpu.cpp — Wave-56A Track B decoupled single-card GPU harness for LTX 2.5 Milestone 2A
// (latent x2 spatial upscaler + audio VAE decoder + 16 kHz AMP1 vocoder + 48 kHz BWE).
//
// Decoupled by design: includes ONLY Track A's public headers (ltx25_audio_vae.hpp pulls ltx25_upscaler.hpp,
// ltx25_loader.hpp and xe2_video_ops.hpp) plus SYCL/Level-Zero headers. Zero environment-variable reads, zero
// network, zero server launches. This file adds zero parallel_for kernels of its own; the two runners instantiate
// about 17 kernel types in total (PatchKernel shared), budgeted at kPlannedKernelBudget = 20 (< 30).
//
// Build (orchestrator compiles and links, never this test script):
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//     -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel \
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models \
//     arcane/tests/test_ltx25_upscaler_audio_gpu.cpp -o /tmp/w56/test_ltx25_upscaler_audio_gpu -ldl
// (-fsycl-device-code-split=per_kernel is required for mixed ESIMD + SPMD translation units on this toolchain and
// gives each kernel its own device binary.)
//
// CLI (all flags parsed and validated before any context/queue/USM; strict lowercase canonical 12-char PCI BDF gate
// BEFORE context creation; exit 2 on CLI error, exit 3 on BDF mismatch/failure, exit 1 on runtime/gate failure):
//   Mode 1: test_ltx25_upscaler_audio_gpu --device 4 --expect-bdf 0000:a3:00.0 --json /tmp/w56/w56a_mode1.json
//   Mode 2: test_ltx25_upscaler_audio_gpu --device 4 --expect-bdf 0000:a3:00.0 \
//             --upscaler up.safetensors --audio-vae audio_vae.safetensors --json /tmp/w56/w56a_mode2.json
// --json never overwrites a .safetensors file and never aliases --upscaler or --audio-vae; failure JSON is enabled
// only after full CLI validation passes and is written via mkstemp + fsync + close + atomic rename.

#include "ltx25_audio_vae.hpp"
#include "ltx25_upscaler.hpp"

#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define LTX25_UPAUDIO_TEST_HAS_L0 1
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {

namespace lx = b70::ltx25;
namespace vid = b70::kernels::video;

constexpr uint64_t kHwmCapBytes = 2684354560ULL;            // 2.5 GiB exact host VmHWM cap
constexpr size_t kExpectedUpscalerTensors = 72;             // published upscaler tensor count (and our synthetic's)
constexpr size_t kExpectedAudioDecoderTensors = 1285;       // 1329 total minus 44 skipped encoder tensors
constexpr size_t kExpectedEncoderTensors = 44;
constexpr size_t kPlannedKernelBudget = 20;                 // ~17 model kernels; this TU launches none of its own
static_assert(kPlannedKernelBudget < 30, "kernel budget must stay strictly below 30");

constexpr const char* kMode1Name = "synthetic_upscaler_audio_vae_vocoder_bwe";
constexpr const char* kMode2Name = "live_upscaler_audio_vae_vocoder_bwe";
constexpr int kLiveAudioLatentFrames = 151;                 // Stage A audio: [1, 8, 151, 16]
const lx::Ltx25LatentGrid kLiveUpscalerGrid{19, 4, 4};       // Stage A upscaler: [1, 128, 19, 4, 4] -> [1, 128, 19, 8, 8]

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

class CliError : public std::runtime_error {
public:
    explicit CliError(const std::string& m) : std::runtime_error(m) {}
};

class BdfFail : public std::runtime_error {
public:
    explicit BdfFail(const std::string& m) : std::runtime_error(m) {}
};

// ---------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (lowercase 64-hex output)
// ---------------------------------------------------------------------------
std::string sha256_hex(const void* data, size_t len) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                     0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    auto compress = [&](const uint8_t* block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    while (len - off >= 64) {
        compress(p + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t tail_len = (rem < 56) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) tail[tail_len - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
    compress(tail);
    if (tail_len == 128) compress(tail + 64);
    char hex[65];
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = static_cast<uint8_t>(h[i] >> (24 - 8 * b));
            hex[i * 8 + b * 2] = kHex[byte >> 4];
            hex[i * 8 + b * 2 + 1] = kHex[byte & 0xf];
        }
    }
    hex[64] = '\0';
    return std::string(hex, 64);
}

std::string sha256_f32(const std::vector<float>& v) {
    return sha256_hex(v.data(), v.size() * sizeof(float));
}

bool bitwise_equal_f32(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

uint64_t count_nonfinite_f32(const std::vector<float>& xs) {
    uint64_t n = 0;
    for (float v : xs)
        if (!std::isfinite(v)) ++n;
    return n;
}

double rms_f32(const std::vector<float>& xs) {
    if (xs.empty()) return 0.0;
    double s = 0.0;
    for (float v : xs) s += double(v) * double(v);
    return std::sqrt(s / static_cast<double>(xs.size()));
}

// ---------------------------------------------------------------------------
// Host VmRSS / VmHWM monitor (/proc/self/status, fail closed on unreadable fields)
// ---------------------------------------------------------------------------
struct RssSample {
    uint64_t rss_bytes = 0;
    uint64_t hwm_bytes = 0;
};

RssSample read_proc_status() {
    RssSample s;
    std::ifstream in("/proc/self/status");
    if (!in.is_open()) throw std::runtime_error("cannot open /proc/self/status for fail-closed VmHWM gate");
    std::string line;
    bool have_rss = false, have_hwm = false;
    while (std::getline(in, line)) {
        unsigned long long kb = 0;
        if (line.rfind("VmRSS:", 0) == 0) {
            if (std::sscanf(line.c_str() + 6, "%llu", &kb) == 1 && kb > 0) {
                s.rss_bytes = kb * 1024ULL;
                have_rss = true;
            }
        } else if (line.rfind("VmHWM:", 0) == 0) {
            if (std::sscanf(line.c_str() + 6, "%llu", &kb) == 1 && kb > 0) {
                s.hwm_bytes = kb * 1024ULL;
                have_hwm = true;
            }
        }
    }
    if (in.bad() || !have_rss || !have_hwm || s.rss_bytes == 0 || s.hwm_bytes == 0)
        throw std::runtime_error("failed to read nonzero VmRSS and VmHWM from /proc/self/status (fail closed)");
    return s;
}

class RssMonitor {
public:
    RssMonitor() : start_(read_proc_status()) {
        peak_hwm_.store(start_.hwm_bytes, std::memory_order_relaxed);
        peak_rss_.store(start_.rss_bytes, std::memory_order_relaxed);
        th_ = std::thread([this] {
            while (!stop_.load(std::memory_order_relaxed)) {
                try {
                    const auto s = read_proc_status();
                    uint64_t prev = peak_hwm_.load(std::memory_order_relaxed);
                    while (s.hwm_bytes > prev &&
                           !peak_hwm_.compare_exchange_weak(prev, s.hwm_bytes, std::memory_order_relaxed)) {}
                    prev = peak_rss_.load(std::memory_order_relaxed);
                    while (s.rss_bytes > prev &&
                           !peak_rss_.compare_exchange_weak(prev, s.rss_bytes, std::memory_order_relaxed)) {}
                } catch (...) {
                    failed_.store(true, std::memory_order_relaxed);
                    stop_.store(true, std::memory_order_relaxed);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
    }
    ~RssMonitor() { stop_and_join(); }

    RssSample finish() {
        stop_and_join();
        require(!failed_.load(std::memory_order_relaxed), "RSS monitor failed reading /proc/self/status (fail closed)");
        const auto end = read_proc_status();
        RssSample out;
        out.hwm_bytes = std::max({start_.hwm_bytes, peak_hwm_.load(), end.hwm_bytes});
        out.rss_bytes = std::max({start_.rss_bytes, peak_rss_.load(), end.rss_bytes});
        return out;
    }

private:
    void stop_and_join() noexcept {
        stop_.store(true, std::memory_order_relaxed);
        if (th_.joinable()) th_.join();
    }
    RssSample start_{};
    std::thread th_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> failed_{false};
    std::atomic<uint64_t> peak_hwm_{0};
    std::atomic<uint64_t> peak_rss_{0};
};

// ---------------------------------------------------------------------------
// Level-Zero PCI BDF query + strict lowercase canonical check (before ANY context/alloc)
// ---------------------------------------------------------------------------
class ScopedDlHandle {
public:
    ScopedDlHandle() noexcept {
        h_ = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h_) h_ = dlopen("libze_loader.so", RTLD_NOW | RTLD_LOCAL);
    }
    ~ScopedDlHandle() { if (h_) { try { dlclose(h_); } catch (...) {} } }
    ScopedDlHandle(const ScopedDlHandle&) = delete;
    ScopedDlHandle& operator=(const ScopedDlHandle&) = delete;
    void* get() const noexcept { return h_; }

private:
    void* h_ = nullptr;
};

std::string pci_bdf_of(const sycl::device& dev) {
#if LTX25_UPAUDIO_TEST_HAS_L0
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return {};
        ScopedDlHandle ze_lib;
        if (!ze_lib.get()) return {};
        using Fn = ze_result_t(ZE_APICALL*)(ze_device_handle_t, ze_pci_ext_properties_t*);
        Fn fn = reinterpret_cast<Fn>(dlsym(ze_lib.get(), "zeDevicePciGetPropertiesExt"));
        if (!fn) return {};
        ze_pci_ext_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        props.pNext = nullptr;
        const auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        if (fn(ze_dev, &props) != ZE_RESULT_SUCCESS) return {};
        const auto& a = props.address;
        if (a.domain > 0xffff || a.bus > 0xff || a.device > 0x1f || a.function > 7) return {};
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", unsigned(a.domain), unsigned(a.bus),
                      unsigned(a.device), unsigned(a.function));
        return std::string(buf);
    } catch (...) {
        return {};
    }
#else
    (void)dev;
    return {};
#endif
}

bool is_strict_canonical_bdf(const std::string& s) {
    if (s.size() != 12) return false;
    if (s[4] != ':' || s[7] != ':' || s[10] != '.') return false;
    auto hex_lc = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    };
    for (size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{6}, size_t{8}, size_t{9}})
        if (!hex_lc(s[i])) return false;
    if (s[11] < '0' || s[11] > '7') return false;
    const unsigned dev = unsigned(s[8] <= '9' ? s[8] - '0' : s[8] - 'a' + 10) * 16u +
                         unsigned(s[9] <= '9' ? s[9] - '0' : s[9] - 'a' + 10);
    return dev <= 0x1fu;
}

std::vector<sycl::device> enum_gpus() {
    auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> l0;
    for (const auto& d : all)
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) l0.push_back(d);
    return l0.empty() ? all : l0;
}

std::optional<uint64_t> free_vram_bytes(const sycl::device& d) {
    try {
        if (!d.has(sycl::aspect::ext_intel_free_memory)) return std::nullopt;
        return static_cast<uint64_t>(d.get_info<sycl::ext::intel::info::device::free_memory>());
    } catch (...) {
        return std::nullopt;
    }
}

uint64_t positive_delta(uint64_t before, uint64_t after) {
    return before >= after ? before - after : 0;
}

// ---------------------------------------------------------------------------
// JSON escaping/formatting, atomic write, alias and .safetensors guards
// ---------------------------------------------------------------------------
std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: {
                const unsigned char uc = static_cast<unsigned char>(c);
                if (uc < 0x20u) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(uc));
                    out += buf;
                } else {
                    out += c;
                }
                break;
            }
        }
    }
    out += '"';
    return out;
}

void remove_path_noexcept(const std::filesystem::path& p) noexcept {
    try {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    } catch (...) {
    }
}

bool paths_alias(const std::string& a, const std::string& b) {
    try {
        std::error_code ec_eq;
        const bool same_file = std::filesystem::equivalent(a, b, ec_eq);
        if (!ec_eq && same_file) return true;
        std::error_code ec_a, ec_b;
        auto ca = std::filesystem::weakly_canonical(std::filesystem::path(a), ec_a);
        auto cb = std::filesystem::weakly_canonical(std::filesystem::path(b), ec_b);
        if (ec_a) { ec_a.clear(); ca = std::filesystem::absolute(a, ec_a).lexically_normal(); }
        if (ec_b) { ec_b.clear(); cb = std::filesystem::absolute(b, ec_b).lexically_normal(); }
        return !ec_a && !ec_b && ca == cb;
    } catch (...) {
        return a == b;
    }
}

bool is_safetensors_path(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.size() >= 12 && lower.compare(lower.size() - 12, 12, ".safetensors") == 0;
}

void write_json_atomic(const std::string& path, const std::string& text,
                       const std::vector<std::string>& forbid_inputs = {}) {
    require(!path.empty(), "output JSON path must not be empty");
    require(!is_safetensors_path(path), "output JSON path must not target a .safetensors file");
    for (const auto& f : forbid_inputs)
        if (!f.empty()) require(!paths_alias(path, f), "output JSON must not alias input file: " + path);
    std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int raw_fd = ::mkstemp(buf.data());
    require(raw_fd >= 0, "mkstemp failed for temporary output JSON: " + path);
    struct TmpGuard {
        int fd;
        const char* p;
        bool committed = false;
        ~TmpGuard() {
            if (fd >= 0) (void)::close(fd);
            if (!committed) (void)::unlink(p);
        }
    } g{raw_fd, buf.data(), false};
    size_t off = 0;
    while (off < text.size()) {
        const ssize_t n = ::write(g.fd, text.data() + off, text.size() - off);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, std::string("write failed for temporary output JSON: ") + g.p);
        off += static_cast<size_t>(n);
    }
    require(::fsync(g.fd) == 0, std::string("fsync failed for temporary output JSON: ") + g.p);
    const int crc = ::close(g.fd);
    g.fd = -1;
    require(crc == 0, std::string("close failed for temporary output JSON: ") + g.p);
    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(g.p), std::filesystem::path(path), ec);
    require(!ec, "atomic rename of output JSON failed: " + ec.message());
    g.committed = true;
}

struct TempSafetensorsFile {
    std::string path;
    int fd = -1;

    explicit TempSafetensorsFile(const std::string& tag) {
        const std::string suffix = ".safetensors";
        std::string tmpl = "/tmp/" + tag + "_XXXXXX" + suffix;
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        fd = ::mkstemps(buf.data(), static_cast<int>(suffix.size()));
        require(fd >= 0, "mkstemps failed for synthetic safetensors");
        // Establish path + unlink ownership immediately via try/catch so exceptions cannot leak file or fd.
        try {
            path.assign(buf.data());
        } catch (...) {
            (void)::close(fd);
            fd = -1;
            (void)::unlink(buf.data());
            throw;
        }
    }
    void write_all(const void* data, size_t n) {
        require(fd >= 0, "synthetic safetensors fd already closed");
        const auto* bytes = static_cast<const char*>(data);
        size_t off = 0;
        while (off < n) {
            const ssize_t w = ::write(fd, bytes + off, n - off);
            if (w < 0 && errno == EINTR) continue;
            require(w > 0, "short write of synthetic safetensors");
            off += static_cast<size_t>(w);
        }
    }
    void finish() {
        require(fd >= 0, "synthetic safetensors fd already closed");
        const int crc = ::close(fd);
        fd = -1;
        require(crc == 0, "close failed for synthetic safetensors");
    }
    TempSafetensorsFile(const TempSafetensorsFile&) = delete;
    TempSafetensorsFile& operator=(const TempSafetensorsFile&) = delete;
    ~TempSafetensorsFile() {
        if (fd >= 0) (void)::close(fd);
        if (!path.empty()) remove_path_noexcept(path);
    }
};

std::string int_array_json(const std::vector<int>& xs) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < xs.size(); ++i) {
        if (i) os << ',';
        os << xs[i];
    }
    os << ']';
    return os.str();
}

std::string str_array_json(const std::vector<std::string>& xs) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < xs.size(); ++i) {
        if (i) os << ',';
        os << json_escape(xs[i]);
    }
    os << ']';
    return os.str();
}

// ---------------------------------------------------------------------------
// Deterministic PRNG, diff stats, CheckLog
// ---------------------------------------------------------------------------
uint64_t sm64_next(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double uniform_pm1(uint64_t& st) {
    return static_cast<double>((sm64_next(st) >> 11) & ((uint64_t{1} << 53) - 1)) * 0x1p-52 - 1.0;
}

float uniform_signed(uint64_t& st) {
    return static_cast<float>(uniform_pm1(st));
}

std::vector<float> random_f32(size_t n, float scale, uint64_t seed) {
    uint64_t st = seed;
    std::vector<float> v(n);
    for (float& x : v) x = uniform_signed(st) * scale;
    return v;
}

struct DiffStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    uint64_t count = 0;
    uint64_t nan_inf_count = 0;
    bool bitwise_equal = false;
};

DiffStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    require(got.size() == ref.size() && !got.empty(), "compare_f32 size mismatch or empty");
    DiffStats d;
    d.count = static_cast<uint64_t>(got.size());
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = got[i], r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++d.nan_inf_count;
            continue;
        }
        const double diff = double(g) - double(r);
        err2 += diff * diff;
        ref2 += double(r) * double(r);
        d.max_abs = std::max(d.max_abs, std::abs(diff));
    }
    d.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    d.bitwise_equal = bitwise_equal_f32(got, ref);
    return d;
}

std::string finite_or_null(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::setprecision(10) << v;
    return os.str();
}

std::string diff_json(const DiffStats& d) {
    std::ostringstream os;
    os << "{\"rel_l2\":" << finite_or_null(d.rel_l2) << ",\"max_abs\":" << finite_or_null(d.max_abs)
       << ",\"count\":" << d.count << ",\"nan_inf_count\":" << d.nan_inf_count
       << ",\"bitwise_equal\":" << (d.bitwise_equal ? "true" : "false") << '}';
    return os.str();
}

struct CheckRecord {
    std::string name;
    bool pass = false;
    std::string json_fields;
};

struct CheckLog {
    std::vector<CheckRecord> items;
    uint64_t pass_count = 0;
    uint64_t fail_count = 0;

    void add(const std::string& name, bool pass, const std::string& extra_json_fields = "") {
        items.push_back({name, pass, extra_json_fields});
        if (pass) ++pass_count; else ++fail_count;
    }

    void add_diff(const std::string& name, const DiffStats& d, double rel_l2_bound, double max_abs_bound) {
        const bool ok = (d.nan_inf_count == 0 && d.count > 0 &&
                         std::isfinite(d.rel_l2) && std::isfinite(d.max_abs) &&
                         d.rel_l2 <= rel_l2_bound && d.max_abs <= max_abs_bound);
        std::ostringstream os;
        os << "\"metrics\":" << diff_json(d)
           << ",\"rel_l2_bound\":" << finite_or_null(rel_l2_bound)
           << ",\"max_abs_bound\":" << finite_or_null(max_abs_bound);
        add(name, ok, os.str());
    }

    bool all_ok() const { return fail_count == 0; }

    std::string to_json_array() const {
        std::ostringstream os;
        os << '[';
        for (size_t i = 0; i < items.size(); ++i) {
            if (i) os << ',';
            os << "{\"name\":" << json_escape(items[i].name)
               << ",\"pass\":" << (items[i].pass ? "true" : "false");
            if (!items[i].json_fields.empty()) os << ',' << items[i].json_fields;
            os << '}';
        }
        os << ']';
        return os.str();
    }
};

template <class Fn>
bool throws_invalid(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Synthetic checkpoint construction (real BF16 payload + JSON config metadata)
// ---------------------------------------------------------------------------
struct SyntheticStBuilder {
    std::string header_entries;
    std::vector<uint16_t> payload;
    uint64_t rng = 11;

    void metadata_config(const std::string& config_json) {
        std::string escaped;
        for (char c : config_json) {
            if (c == '"' || c == '\\') escaped += '\\';
            escaped += c;
        }
        header_entries = "\"__metadata__\":{\"config\":\"" + escaped + "\"}";
    }

    void add_bf16(const std::string& name, const std::vector<int64_t>& shape, double center, double spread) {
        require(shape.size() <= 8, "synthetic tensor rank too large");
        size_t numel = 1;
        std::string dims;
        for (int64_t d : shape) {
            require(d > 0, "synthetic tensor dim must be positive");
            numel *= static_cast<size_t>(d);
            dims += (dims.empty() ? "" : ",") + std::to_string(d);
        }
        const uint64_t offset = payload.size() * 2ULL, bytes = numel * 2ULL;
        header_entries += ",\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + dims +
                          "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
        for (size_t i = 0; i < numel; ++i)
            payload.push_back(lx::f32_to_bf16(static_cast<float>(center + spread * uniform_pm1(rng))));
    }

    void write(TempSafetensorsFile& out) const {
        std::string hdr = "{" + header_entries + "}";
        while (hdr.size() % 8 != 0) hdr.push_back(' ');
        require(hdr.size() <= lx::SingleSafetensorsFile::kMaxHeaderBytes, "synthetic safetensors header too large");
        const uint64_t hlen = hdr.size();
        char lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = static_cast<char>((hlen >> (8 * i)) & 0xffu);
        out.write_all(lenb, 8);
        out.write_all(hdr.data(), hdr.size());
        if (!payload.empty()) out.write_all(payload.data(), payload.size() * sizeof(uint16_t));
        out.finish();
    }
};

std::string replace_once(std::string s, const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    require(at != std::string::npos, "metadata template edit target missing: " + from);
    s.replace(at, from.size(), to);
    return s;
}

const std::string kUpscalerMetadataTemplate =
    R"({"_class_name": "LatentUpsampler", "in_channels": 128, "mid_channels": 1024, "num_blocks_per_stage": 4, "dims": 3, )"
    R"("spatial_upsample": true, "temporal_upsample": false, "spatial_scale": 2.0, "rational_resampler": false})";

const std::string kAudioMetadataTemplate =
    R"({"audio_vae": {"model": {"params": {"ddconfig": {"double_z": true, "mel_bins": 64, "z_channels": 8, "resolution": 256, )"
    R"("downsample_time": false, "in_channels": 2, "out_ch": 2, "ch": 128, "ch_mult": [1, 2, 4], "num_res_blocks": 2, )"
    R"("attn_resolutions": [], "dropout": 0.0, "mid_block_add_attention": false, "norm_type": "pixel", "causality_axis": "height"}, )"
    R"("sampling_rate": 16000}}, "preprocessing": {"audio": {"sampling_rate": 16000, "max_wav_value": 32768.0, "duration": 5.12, )"
    R"("stereo": true, "causal_padding": 3}, "stft": {"filter_length": 1024, "hop_length": 160, "win_length": 1024, "causal": true}, )"
    R"("mel": {"n_mel_channels": 64, "mel_fmin": 0, "mel_fmax": 8000}}}, "vocoder": {"vocoder": {"upsample_initial_channel": 1536, )"
    R"("resblock": "AMP1", "upsample_rates": [5, 2, 2, 2, 2, 2], "resblock_kernel_sizes": [3, 7, 11], )"
    R"("upsample_kernel_sizes": [11, 4, 4, 4, 4, 4], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "stereo": true, )"
    R"("use_tanh_at_final": false, "activation": "snakebeta", "use_bias_at_final": false}, "bwe": {"upsample_initial_channel": 512, )"
    R"("resblock": "AMP1", "upsample_rates": [6, 5, 2, 2, 2], "resblock_kernel_sizes": [3, 7, 11], )"
    R"("upsample_kernel_sizes": [12, 11, 4, 4, 4], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]], "stereo": true, )"
    R"("use_tanh_at_final": false, "activation": "snakebeta", "use_bias_at_final": false, "apply_final_activation": false, )"
    R"("input_sampling_rate": 16000, "output_sampling_rate": 48000, "hop_length": 80, "n_fft": 512, "win_size": 512, "num_mels": 64}}})";

// Synthetic upscaler: in_channels=32 (multiple of 32) and mid_channels=64 so EVERY convolution's GEMM takes the XMX
// route (K>=32, K%8==0, N%32==0); blocks_per_stage=4 keeps the published 72-tensor schema.
lx::Ltx25UpscalerConfig synthetic_upscaler_config() {
    lx::Ltx25UpscalerConfig c;
    c.in_channels = 32;
    c.mid_channels = 64;
    c.blocks_per_stage = 4;
    c.validate();
    return c;
}

std::string synthetic_upscaler_metadata() {
    std::string s = replace_once(kUpscalerMetadataTemplate, "\"in_channels\": 128", "\"in_channels\": 32");
    s = replace_once(s, "\"mid_channels\": 1024", "\"mid_channels\": 64");
    return s;
}

// Synthetic audio: published topology (1285 decoder tensors + 44 ignored encoder tensors, res_blocks=2, 6 vocoder and
// 5 BWE stages, hop 80, mel_bins 64) with narrow channels so CPU reference and GPU runs are both fast.
// Vocoder initial 64 halves cleanly over 6 stages; BWE initial 32 over 5 stages; BWE upsample 6*5*2*2*2 = 240 = hop*ratio.
lx::Ltx25AudioVaeConfig synthetic_audio_config() {
    lx::Ltx25AudioVaeConfig c;
    c.ch = 16;                          // decoder widths 16, 32, 64
    c.vocoder = {64, {5, 2, 2, 2, 2, 2}, {11, 4, 4, 4, 4, 4}};
    c.bwe = {32, {6, 5, 2, 2, 2}, {12, 11, 4, 4, 4}};
    c.validate();
    return c;
}

std::string synthetic_audio_metadata() {
    std::string s = replace_once(kAudioMetadataTemplate, "\"ch\": 128", "\"ch\": 16");
    s = replace_once(s, "1536", "64");
    s = replace_once(s, "\"upsample_initial_channel\": 512", "\"upsample_initial_channel\": 32");
    return s;
}

double fan_in_spread(const std::vector<int64_t>& shape, bool transposed) {
    double fan = 1.0;
    for (size_t i = transposed ? 0 : 1; i < shape.size(); ++i)
        if (!transposed || i != 1) fan *= static_cast<double>(shape[i]);
    return std::sqrt(3.0 / fan);
}

void write_synthetic_upscaler(TempSafetensorsFile& out, const lx::Ltx25UpscalerConfig& c) {
    SyntheticStBuilder b;
    b.rng = 11;
    b.metadata_config(synthetic_upscaler_metadata());
    for (const auto& t : lx::ltx25_upscaler_tensors(c)) {
        double center = 0.0, spread = 0.3;
        if (t.shape.size() > 1) spread = fan_in_spread(t.shape, false);
        else if (t.name.find("norm") != std::string::npos && t.name.ends_with("weight")) { center = 1.0; spread = 0.5; }
        b.add_bf16(t.name, t.shape, center, spread);
    }
    b.write(out);
}

void write_synthetic_audio(TempSafetensorsFile& out, const lx::Ltx25AudioVaeConfig& c) {
    SyntheticStBuilder b;
    b.rng = 12;
    b.metadata_config(synthetic_audio_metadata());
    for (const auto& t : lx::ltx25_audio_vae_tensors(c)) {
        double center = 0.0, spread = 0.2;
        if (t.name.ends_with("filter")) { center = 0.08; spread = 0.12; }
        else if (t.name.ends_with("mel_basis")) { center = 0.05; spread = 0.05; }
        else if (t.name.ends_with("_basis")) spread = 0.5;
        else if (t.name.ends_with("std-of-means")) { center = 1.0; spread = 0.5; }
        else if (t.name.ends_with("conv_post.weight")) spread = 0.12;
        else if (t.name.ends_with(".alpha") || t.name.ends_with(".beta")) spread = 1.0;
        else if (t.shape.size() > 1) spread = fan_in_spread(t.shape, t.name.find(".ups.") != std::string::npos);
        b.add_bf16(t.name, t.shape, center, spread);
    }
    for (int i = 0; i < static_cast<int>(kExpectedEncoderTensors); ++i)
        b.add_bf16("audio_vae.encoder.synthetic_" + std::to_string(i), {4, 4}, 0.0, 0.1);
    b.write(out);
}

// ---------------------------------------------------------------------------
// Repeat-pass bookkeeping for timed_0..2 + pass1..2 (exact contract key set)
// ---------------------------------------------------------------------------
struct PassHashes {
    static constexpr std::array<const char*, 5> keys = {"timed_0", "timed_1", "timed_2", "pass1", "pass2"};
    std::array<std::map<std::string, std::string>, 5> maps;

    bool all_identical() const {
        for (size_t i = 1; i < maps.size(); ++i)
            if (maps[i] != maps[0]) return false;
        for (const auto& [k, v] : maps[0]) {
            (void)k;
            if (v.size() != 64 || v.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
        }
        return !maps[0].empty();
    }

    std::string to_json() const {
        std::ostringstream os;
        os << '{';
        for (size_t i = 0; i < maps.size(); ++i) {
            if (i) os << ',';
            os << json_escape(keys[i]) << ":{";
            bool first = true;
            for (const auto& [k, v] : maps[i]) {
                if (!first) os << ',';
                first = false;
                os << json_escape(k) << ':' << json_escape(v);
            }
            os << '}';
        }
        os << '}';
        return os.str();
    }
};

std::string pass_common_prefix_json(int device_index, const std::string& bdf, const std::string& mode_name,
                                    size_t up_tensors, size_t au_tensors) {
    std::ostringstream os;
    os << "{\"mode\":" << json_escape(mode_name)
       << ",\"devices\":" << int_array_json({device_index})
       << ",\"bdfs\":" << str_array_json({bdf})
       << ",\"device_index\":" << device_index
       << ",\"pci_bdf\":" << json_escape(bdf)
       << ",\"upscaler_tensor_count\":" << up_tensors
       << ",\"audio_vae_decoder_tensor_count\":" << au_tensors
       << ",\"audio_sample_rate\":48000"
       << ",\"audio_channels\":2";
    return os.str();
}

std::string tail_common_json(bool exact_repeat_bitwise, bool exact_repeat_sha_equal, const PassHashes& hashes,
                             uint64_t nan_inf_count, const RssSample& rss, const CheckLog& logs) {
    const bool hwm_ok = rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    const bool ok = logs.all_ok() && exact_repeat_bitwise && exact_repeat_sha_equal && hwm_ok && nan_inf_count == 0;
    std::ostringstream os;
    os << ",\"ok\":" << (ok ? "true" : "false")
       << ",\"nan_inf_count\":" << nan_inf_count
       << ",\"exact_repeat_bitwise\":" << (exact_repeat_bitwise ? "true" : "false")
       << ",\"exact_repeat_sha256_equal\":" << (exact_repeat_sha_equal ? "true" : "false")
       << ",\"repeat_sha256_passes\":" << hashes.to_json()
       << ",\"vmhwm_cap_ok\":" << (hwm_ok ? "true" : "false")
       << ",\"vmhwm_bytes\":" << rss.hwm_bytes
       << ",\"host_memory\":{\"vmhwm_cap_ok\":" << (hwm_ok ? "true" : "false")
       << ",\"vmhwm_peak_bytes\":" << rss.hwm_bytes
       << ",\"rss_peak_bytes\":" << rss.rss_bytes
       << ",\"vmhwm_cap_bytes\":" << kHwmCapBytes << '}'
       << ",\"checks_fail\":" << logs.fail_count
       << ",\"checks_pass\":" << logs.pass_count
       << ",\"checks\":" << logs.to_json_array() << '}';
    return os.str();
}

// CLI ------------------------------------------------------------------------------------------------------------------
struct CliConfig {
    bool help = false;
    int device = 4;
    std::string expect_bdf = "0000:a3:00.0";
    std::string upscaler, audio_vae, json_out;
    uint64_t seed = 20261228ULL;
};

long long parse_i64_strict(const std::string& s) {
    if (s.empty()) throw CliError("empty integer argument");
    long long v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v, 10);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size())
        throw CliError("invalid integer argument: " + s);
    return v;
}

uint64_t parse_u64_strict(const std::string& s) {
    if (s.empty() || s.front() == '-') throw CliError("invalid unsigned integer argument: " + s);
    uint64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v, 10);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size())
        throw CliError("invalid unsigned integer argument: " + s);
    return v;
}

std::string usage_text() {
    return
        "Usage\n"
        "  test_ltx25_upscaler_audio_gpu --device 4 --expect-bdf 0000:a3:00.0 [--json out.json]\n"
        "  test_ltx25_upscaler_audio_gpu --device 4 --expect-bdf 0000:a3:00.0 --upscaler FILE --audio-vae FILE [--json out.json]\n";
}

CliConfig parse_and_validate_cli(int argc, char** argv) {
    CliConfig cfg;
    bool seen_device = false, seen_bdf = false, seen_up = false, seen_av = false, seen_json = false, seen_seed = false, seen_help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw CliError(std::string("missing value after ") + flag);
            return std::string(argv[++i]);
        };
        if (a == "--help" || a == "-h") {
            if (seen_help) throw CliError("duplicate --help flag");
            seen_help = true;
            cfg.help = true;
        } else if (a == "--device") {
            if (seen_device) throw CliError("duplicate --device flag");
            seen_device = true;
            const long long v = parse_i64_strict(next("--device"));
            if (v < 0 || v > std::numeric_limits<int>::max()) throw CliError("--device out of range");
            cfg.device = static_cast<int>(v);
        } else if (a == "--expect-bdf") {
            if (seen_bdf) throw CliError("duplicate --expect-bdf flag");
            seen_bdf = true;
            cfg.expect_bdf = next("--expect-bdf");
        } else if (a == "--upscaler") {
            if (seen_up) throw CliError("duplicate --upscaler flag");
            seen_up = true;
            cfg.upscaler = next("--upscaler");
        } else if (a == "--audio-vae") {
            if (seen_av) throw CliError("duplicate --audio-vae flag");
            seen_av = true;
            cfg.audio_vae = next("--audio-vae");
        } else if (a == "--json") {
            if (seen_json) throw CliError("duplicate --json flag");
            seen_json = true;
            cfg.json_out = next("--json");
        } else if (a == "--seed") {
            if (seen_seed) throw CliError("duplicate --seed flag");
            seen_seed = true;
            cfg.seed = parse_u64_strict(next("--seed"));
        } else {
            throw CliError("unknown argument: " + a);
        }
    }
    if (cfg.help) return cfg;

    if (cfg.upscaler.empty() != cfg.audio_vae.empty())
        throw CliError("--upscaler and --audio-vae must be passed together (both empty selects Mode 1)");
    if (seen_json && cfg.json_out.empty()) throw CliError("--json path must not be empty");
    if (!cfg.expect_bdf.empty() && !is_strict_canonical_bdf(cfg.expect_bdf))
        throw BdfFail("--expect-bdf is not strict lowercase canonical dddd:bb:dd.f form: " + cfg.expect_bdf);
    if (cfg.expect_bdf.empty()) throw CliError("--expect-bdf must not be empty");

    if (!cfg.json_out.empty()) {
        if (is_safetensors_path(cfg.json_out))
            throw CliError("--json must not target a .safetensors file");
        if (!cfg.upscaler.empty() && paths_alias(cfg.json_out, cfg.upscaler))
            throw CliError("--json must not alias --upscaler input");
        if (!cfg.audio_vae.empty() && paths_alias(cfg.json_out, cfg.audio_vae))
            throw CliError("--json must not alias --audio-vae input");
    }
    if (!cfg.upscaler.empty() && paths_alias(cfg.upscaler, cfg.audio_vae))
        throw CliError("--upscaler and --audio-vae must not alias each other");
    return cfg;
}

struct HarnessContext {
    sycl::device dev;
    int device_index = 4;
    std::string bdf;
    std::string upscaler, audio_vae, json_out;
    uint64_t seed = 20261228ULL;
};

void write_failure_json_noexcept(const std::string& path, const std::vector<std::string>& forbid,
                                 const std::string& mode_name, const std::string& msg) noexcept {
    try {
        if (path.empty() || is_safetensors_path(path)) return;
        for (const auto& f : forbid)
            if (!f.empty() && paths_alias(path, f)) return;
        const std::string text = std::string("{\"ok\":false,\"mode\":") + json_escape(mode_name) +
                                 ",\"error\":" + json_escape(msg) + "}\n";
        write_json_atomic(path, text, forbid);
    } catch (...) {
    }
}

int run_mode1(const HarnessContext& h);
int run_mode2(const HarnessContext& h);

}  // namespace

int main(int argc, char** argv) {
    std::string json_out, mode_name = kMode1Name;
    std::vector<std::string> forbid_inputs;
    bool safe_to_write_failure = false;
    try {
        CliConfig cfg = parse_and_validate_cli(argc, argv);
        if (cfg.help) {
            std::cout << usage_text();
            return 0;
        }
        const bool live = !cfg.upscaler.empty();
        json_out = cfg.json_out;
        mode_name = live ? kMode2Name : kMode1Name;
        if (!cfg.upscaler.empty()) forbid_inputs.push_back(cfg.upscaler);
        if (!cfg.audio_vae.empty()) forbid_inputs.push_back(cfg.audio_vae);
        // Failure JSON is enabled ONLY after full CLI structural and alias/suffix validation passed.
        safe_to_write_failure = !json_out.empty();

        // Strict canonical PCI BDF gate BEFORE any sycl::context / queue / USM allocation.
        if (!is_strict_canonical_bdf(cfg.expect_bdf))
            throw BdfFail("expected PCI BDF is not strict lowercase canonical: " + cfg.expect_bdf);
        const auto gpus = enum_gpus();
        if (gpus.empty()) throw BdfFail("no SYCL GPU devices found");
        if (cfg.device < 0 || cfg.device >= static_cast<int>(gpus.size()))
            throw BdfFail("device index out of range before allocation: " + std::to_string(cfg.device));
        const sycl::device dev = gpus[static_cast<size_t>(cfg.device)];
        const std::string actual_bdf = pci_bdf_of(dev);
        if (actual_bdf.size() != 12 || actual_bdf != cfg.expect_bdf || !is_strict_canonical_bdf(actual_bdf)) {
            throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: device_index=" +
                          std::to_string(cfg.device) + " actual=" + actual_bdf + " expected=" + cfg.expect_bdf);
        }

        HarnessContext h{dev, cfg.device, actual_bdf, cfg.upscaler, cfg.audio_vae, json_out, cfg.seed};
        return live ? run_mode2(h) : run_mode1(h);
    } catch (const CliError& e) {
        std::cerr << "test_ltx25_upscaler_audio_gpu CLI FAIL (exit 2): " << e.what() << '\n';
        return 2;
    } catch (const BdfFail& e) {
        std::cerr << "test_ltx25_upscaler_audio_gpu BDF FAIL (exit 3): " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_inputs, mode_name, e.what());
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "test_ltx25_upscaler_audio_gpu FAIL: " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_inputs, mode_name, e.what());
        return 1;
    }
}

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// Mode 1: small synthetic upscaler (all XMX convs) + audio VAE / 16 kHz vocoder / 48 kHz BWE vs CPU refs.
// ---------------------------------------------------------------------------------------------------------------------
int run_mode1(const HarnessContext& h) {
    RssMonitor rss_mon;
    CheckLog logs;
    uint64_t nan_inf_total = 0;
    bool exact_repeat_bitwise = true, exact_repeat_sha_equal = true;
    size_t up_tensor_count = 0, au_decoder_tensor_count = 0;
    PassHashes hashes;
    std::map<std::string, std::string> warmup_sha;
    std::string up_ref_json, au_ref_json, guard_json;
    double up_cpu_rel_l2 = 0.0, au16_cpu_rel_l2 = 0.0, au48_cpu_rel_l2 = 0.0, au_mel_cpu_rel_l2 = 0.0;
    double up_ms_mean = 0.0, au_ms_mean = 0.0;

    const lx::Ltx25UpscalerConfig ucfg = synthetic_upscaler_config();
    const lx::Ltx25AudioVaeConfig acfg = synthetic_audio_config();
    const lx::Ltx25LatentGrid grid{2, 3, 5};
    constexpr int kSmallLatents = 3;

    TempSafetensorsFile up_guard("w56a_synth_up");
    write_synthetic_upscaler(up_guard, ucfg);
    const std::string& up_path = up_guard.path;
    TempSafetensorsFile au_guard("w56a_synth_au");
    write_synthetic_audio(au_guard, acfg);
    const std::string& au_path = au_guard.path;

    // CPU references computed first inside their own scope so Reference-layout host weights are freed before GPU work.
    std::vector<float> ref_up, ref_up_mc, ref_w16, ref_w48, ref_mel;
    const lx::Ltx25LatentGrid mc_grid{6, 5, 9};      // 270 input cells (>128), 1080 output cells (69,120B > 64 KiB staging)
    const std::vector<float> up_latent = random_f32(static_cast<size_t>(grid.cells()) * ucfg.in_channels, 1.0f, h.seed ^ 0x11ULL);
    const std::vector<float> up_latent_mc = random_f32(static_cast<size_t>(mc_grid.cells()) * ucfg.in_channels, 1.0f, h.seed ^ 0x33ULL);
    const std::vector<float> au_latent = random_f32(static_cast<size_t>(kSmallLatents) * acfg.z_channels * acfg.latent_bins(),
                                                    1.2f, h.seed ^ 0x22ULL);
    {
        lx::SingleSafetensorsFile uf(up_path), af(au_path);
        const lx::Ltx25FileReport urep = lx::check_ltx25_upscaler_schema(uf, ucfg);
        const lx::Ltx25FileReport arep = lx::check_ltx25_audio_vae_schema(af, acfg);
        up_tensor_count = urep.tensors;
        au_decoder_tensor_count = arep.tensors;
        logs.add("synthetic_upscaler_schema_72_tensors", urep.tensors == kExpectedUpscalerTensors && urep.ignored == 0);
        logs.add("synthetic_audio_decoder_schema_1285_plus_44_skipped_encoder",
                 arep.tensors == kExpectedAudioDecoderTensors && arep.ignored == kExpectedEncoderTensors &&
                 af.tensors().size() == kExpectedAudioDecoderTensors + kExpectedEncoderTensors);

        const lx::Ltx25UpscalerConfig uread = lx::ltx25_upscaler_config_from_metadata(uf);
        const lx::Ltx25AudioVaeConfig aread = lx::ltx25_audio_vae_config_from_metadata(af);
        logs.add("synthetic_metadata_configs_roundtrip",
                 uread.in_channels == ucfg.in_channels && uread.mid_channels == ucfg.mid_channels &&
                 uread.blocks_per_stage == ucfg.blocks_per_stage && aread.ch == acfg.ch &&
                 aread.vocoder.initial_channels == acfg.vocoder.initial_channels &&
                 aread.bwe.initial_channels == acfg.bwe.initial_channels &&
                 aread.hop == acfg.hop && aread.n_fft == acfg.n_fft && aread.high_rate == 48000);

        lx::Ltx25UpscalerHost uhost = lx::load_ltx25_upscaler_host(uf, ucfg);
        ref_up = lx::run_ltx25_upscaler_cpu_ref(uhost, up_latent, grid);
        ref_up_mc = lx::run_ltx25_upscaler_cpu_ref(uhost, up_latent_mc, mc_grid);
        lx::Ltx25AudioVaeHost ahost = lx::load_ltx25_audio_vae_host(af, acfg);
        const lx::Ltx25AudioResult ares = lx::run_ltx25_audio_vae_cpu_ref(ahost, au_latent, kSmallLatents);
        ref_w16 = ares.waveform_16k;
        ref_w48 = ares.waveform_48k;
        ref_mel = ares.mel;
        logs.add("cpu_reference_outputs_nonfinite_free",
                 count_nonfinite_f32(ref_up) == 0 && count_nonfinite_f32(ref_w16) == 0 &&
                 count_nonfinite_f32(ref_w48) == 0 && count_nonfinite_f32(ref_mel) == 0 &&
                 rms_f32(ref_w16) > 1e-4 && rms_f32(ref_w48) > 1e-4,
                 "\"rms_16k\":" + finite_or_null(rms_f32(ref_w16)) + ",\"rms_48k\":" + finite_or_null(rms_f32(ref_w48)));
    }

    {
        sycl::context ctx(h.dev);
        sycl::queue q(ctx, h.dev, sycl::property::queue::in_order{});
        require(pci_bdf_of(q.get_device()) == h.bdf, "Mode 1 post-context queue BDF mismatch");
        require(q.is_in_order(), "Mode 1 queue must be in-order");
        lx::PostFreeDrain post_free;
        post_free.armed = true;

        // Confirm every synthetic upscaler convolution's GEMM shape selects the XMX route (aligned synthetic addresses).
        {
            lx::Ltx25UpscalerNet net(ucfg);
            bool all_xmx = true;
            net.visit([&](lx::Ltx25Conv& c) {
                const auto route = vid::choose_gemm_route(0x10000ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL,
                                                          vid::WeightLayout::Vnni16, 32, c.gemm_n(), c.gemm_k());
                if (route != vid::GemmRoute::Xmx) all_xmx = false;
            }, [](lx::Ltx25GroupNorm&) {});
            logs.add("synthetic_upscaler_all_convs_select_xmx_gemm", all_xmx);
        }

        // --- Upscaler runner: 1 warmup + 3 timed + 2 exact repeat passes ---
        std::vector<std::vector<float>> up_passes;
        std::vector<double> up_timed_ms;
        double up_warmup_ms = 0.0;
        {
            lx::SingleSafetensorsFile uf(up_path);
            lx::Ltx25UpscalerOptions opts;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            lx::Ltx25UpscalerRunner up(q, uf, grid, ucfg, opts);
            logs.add("gpu_upscaler_schema_72_tensors", up.report().tensors == kExpectedUpscalerTensors &&
                     up.device_bytes() > 0, "\"device_bytes\":" + std::to_string(up.device_bytes()));
            const size_t out_n = static_cast<size_t>(4 * grid.cells() * ucfg.in_channels);
            using Clock = std::chrono::steady_clock;
            const auto run_once = [&](std::vector<float>& dst, double* ms_out) {
                dst.assign(out_n, 0.0f);
                const auto t0 = Clock::now();
                up.forward(up_latent, dst, grid);
                const auto t1 = Clock::now();
                if (ms_out) *ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            std::vector<float> warm;
            run_once(warm, &up_warmup_ms);
            warmup_sha["upscaled_latents"] = sha256_f32(warm);
            nan_inf_total += count_nonfinite_f32(warm);
            for (int i = 0; i < 3; ++i) {
                up_passes.emplace_back();
                double ms = 0.0;
                run_once(up_passes.back(), &ms);
                up_timed_ms.push_back(ms);
                hashes.maps[static_cast<size_t>(i)]["upscaled_latents"] = sha256_f32(up_passes.back());
            }
            for (int p = 3; p < 5; ++p) {
                up_passes.emplace_back();
                run_once(up_passes.back(), nullptr);
                hashes.maps[static_cast<size_t>(p)]["upscaled_latents"] = sha256_f32(up_passes.back());
            }
            for (const auto& v : up_passes) nan_inf_total += count_nonfinite_f32(v);

            // Fail-closed guards on runner: bad shapes, null pointers, overlap, alignment, limits (no kernels queued).
            lx::require_free_vram(q, 2 * 65536 * sizeof(uint16_t), uint64_t{1} << 30);
            lx::DevAlloc<uint16_t> g_in(q, 65536), g_out(q, 65536);
            uint16_t* in_p = g_in.get();
            uint16_t* out_p = g_out.get();
            std::vector<float> out_h(out_n, 0.0f);
            const bool g_null_in = throws_invalid([&] { up.forward_device(nullptr, out_p, grid); });
            const bool g_null_out = throws_invalid([&] { up.forward_device(in_p, nullptr, grid); });
            const bool g_same = throws_invalid([&] { up.forward_device(in_p, in_p, grid); });
            const bool g_overlap = throws_invalid([&] { up.forward_device(in_p, in_p + 64, grid); });
            const bool g_misaligned = throws_invalid([&] { up.forward_device(in_p + 1, out_p, grid); });
            const bool g_bad_grid = throws_invalid([&] { up.forward_device(in_p, out_p, {0, 3, 5}); });
            const bool g_neg_grid = throws_invalid([&] { up.forward_device(in_p, out_p, {2, -3, 5}); });
            const bool g_over_limits = throws_invalid([&] { up.forward_device(in_p, out_p, {grid.frames * 4, grid.height, grid.width}); });
            const bool g_host_lat_size = throws_invalid([&] {
                up.forward(std::span<const float>(up_latent).first(up_latent.size() - 1), out_h, grid);
            });
            const bool g_host_out_size = throws_invalid([&] {
                up.forward(up_latent, std::span<float>(out_h).first(out_h.size() - 1), grid);
            });
            q.wait_and_throw();
            // in_p+64 is 128 bytes into g_in while the input spans cells*channels*2 = 1920 bytes: genuine overlap.
            const bool up_guards_ok = g_null_in && g_null_out && g_same && g_overlap && g_misaligned &&
                                      g_bad_grid && g_neg_grid && g_over_limits && g_host_lat_size && g_host_out_size;
            logs.add("upscaler_fail_closed_guards_null_overlap_shape_limits", up_guards_ok);
            std::ostringstream go;
            go << "{\"null_in\":" << (g_null_in ? "true" : "false")
               << ",\"null_out\":" << (g_null_out ? "true" : "false")
               << ",\"overlap_same_ptr\":" << (g_same ? "true" : "false")
               << ",\"partial_overlap_aligned\":" << (g_overlap ? "true" : "false")
               << ",\"misaligned\":" << (g_misaligned ? "true" : "false")
               << ",\"zero_grid\":" << (g_bad_grid ? "true" : "false")
               << ",\"negative_grid\":" << (g_neg_grid ? "true" : "false")
               << ",\"exceeds_limits\":" << (g_over_limits ? "true" : "false") << '}';
            guard_json = go.str();
        }

        // Multichunk GroupNorm (>128 rows, uneven final chunk) + split-conv + chunked host staging parity check.
        {
            lx::SingleSafetensorsFile uf(up_path);
            lx::Ltx25UpscalerOptions opts;
            opts.conv_rows = 32;
            opts.upload_chunk = 65536;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            lx::Ltx25UpscalerRunner up_mc(q, uf, mc_grid, ucfg, opts);
            std::vector<float> got_mc(static_cast<size_t>(4 * mc_grid.cells() * ucfg.in_channels), 0.0f);
            up_mc.forward(up_latent_mc, got_mc, mc_grid);
            nan_inf_total += count_nonfinite_f32(got_mc);
            logs.add_diff("upscaler_multichunk_split_conv_vs_cpu_ref", compare_f32(got_mc, ref_up_mc), 0.02, 0.25);
        }

        // --- Audio VAE runner: 1 warmup + 3 timed + 2 exact repeat passes ---
        std::vector<std::vector<float>> au_w16_passes, au_w48_passes, au_mel_passes;
        std::vector<double> au_total_ms;
        std::vector<lx::Ltx25AudioTimings> au_stage_t;
        lx::Ltx25AudioShape shape(acfg, kSmallLatents);
        {
            lx::SingleSafetensorsFile af(au_path);
            lx::Ltx25AudioVaeOptions opts;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            lx::Ltx25AudioVaeRunner au(q, af, kSmallLatents, acfg, opts);
            logs.add("gpu_audio_schema_1285_decoder_tensors_and_44_ignored",
                     au.report().tensors == kExpectedAudioDecoderTensors && au.report().ignored == kExpectedEncoderTensors,
                     "\"device_bytes\":" + std::to_string(au.device_bytes()));
            const size_t w16_n = static_cast<size_t>(2 * shape.low), w48_n = static_cast<size_t>(2 * shape.high);
            const size_t mel_n = static_cast<size_t>(2 * shape.mel_frames * acfg.mel_bins);
            using Clock = std::chrono::steady_clock;
            const auto run_once = [&](std::vector<float>& w48, std::vector<float>& w16, std::vector<float>& mel,
                                      lx::Ltx25AudioTimings* t, double* wall_ms) {
                w48.assign(w48_n, 0.0f);
                w16.assign(w16_n, 0.0f);
                mel.assign(mel_n, 0.0f);
                const lx::Ltx25AudioOutputs out{std::span<float>(w48), std::span<float>(w16), std::span<float>(mel)};
                const auto t0 = Clock::now();
                au.forward(au_latent, kSmallLatents, out, t);
                const auto t1 = Clock::now();
                if (wall_ms) *wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            std::vector<float> ww48, ww16, wm;
            run_once(ww48, ww16, wm, nullptr, nullptr);
            warmup_sha["audio_16k"] = sha256_f32(ww16);
            warmup_sha["audio_48k"] = sha256_f32(ww48);
            warmup_sha["audio_mel"] = sha256_f32(wm);
            nan_inf_total += count_nonfinite_f32(ww48) + count_nonfinite_f32(ww16) + count_nonfinite_f32(wm);
            for (int i = 0; i < 3; ++i) {
                au_w48_passes.emplace_back();
                au_w16_passes.emplace_back();
                au_mel_passes.emplace_back();
                au_stage_t.emplace_back();
                double wall = 0.0;
                run_once(au_w48_passes.back(), au_w16_passes.back(), au_mel_passes.back(), &au_stage_t.back(), &wall);
                au_total_ms.push_back(wall);
                hashes.maps[static_cast<size_t>(i)]["audio_16k"] = sha256_f32(au_w16_passes.back());
                hashes.maps[static_cast<size_t>(i)]["audio_48k"] = sha256_f32(au_w48_passes.back());
                hashes.maps[static_cast<size_t>(i)]["audio_mel"] = sha256_f32(au_mel_passes.back());
            }
            for (int p = 3; p < 5; ++p) {
                au_w48_passes.emplace_back();
                au_w16_passes.emplace_back();
                au_mel_passes.emplace_back();
                run_once(au_w48_passes.back(), au_w16_passes.back(), au_mel_passes.back(), nullptr, nullptr);
                hashes.maps[static_cast<size_t>(p)]["audio_16k"] = sha256_f32(au_w16_passes.back());
                hashes.maps[static_cast<size_t>(p)]["audio_48k"] = sha256_f32(au_w48_passes.back());
                hashes.maps[static_cast<size_t>(p)]["audio_mel"] = sha256_f32(au_mel_passes.back());
            }
            for (size_t i = 0; i < au_w48_passes.size(); ++i) {
                nan_inf_total += count_nonfinite_f32(au_w48_passes[i]) + count_nonfinite_f32(au_w16_passes[i]) +
                                 count_nonfinite_f32(au_mel_passes[i]);
                exact_repeat_bitwise = exact_repeat_bitwise && bitwise_equal_f32(au_w48_passes[i], au_w48_passes[0]) &&
                                       bitwise_equal_f32(au_w16_passes[i], au_w16_passes[0]) &&
                                       bitwise_equal_f32(au_mel_passes[i], au_mel_passes[0]);
            }

            // Audio fail-closed guards: bad shapes, wrong output sizes, over-limit latent count.
            std::vector<float> w48(w48_n), w16(w16_n), mel(mel_n), bad48(w48_n - 1), badmel(mel_n - 16);
            const lx::Ltx25AudioOutputs good_out{w48, w16, mel};
            const bool a_lat_size = throws_invalid([&] {
                au.forward(std::span<const float>(au_latent).first(au_latent.size() - 16), kSmallLatents, good_out);
            });
            const bool a_zero_lat = throws_invalid([&] { au.forward(au_latent, 0, good_out); });
            const bool a_neg_lat = throws_invalid([&] { au.forward(au_latent, -1, good_out); });
            const bool a_over_max = throws_invalid([&] { au.forward(au_latent, kSmallLatents + 1, good_out); });
            const bool a_bad_w48 = throws_invalid([&] {
                au.forward(au_latent, kSmallLatents, lx::Ltx25AudioOutputs{bad48, w16, mel});
            });
            const bool a_bad_mel = throws_invalid([&] {
                au.forward(au_latent, kSmallLatents, lx::Ltx25AudioOutputs{w48, w16, badmel});
            });
            q.wait_and_throw();
            logs.add("audio_vae_fail_closed_guards_shape_and_output_sizes",
                     a_lat_size && a_zero_lat && a_neg_lat && a_over_max && a_bad_w48 && a_bad_mel);
        }
        q.wait_and_throw();

        // Split-conv + chunked upload/download audio parity check against CPU ref.
        {
            lx::SingleSafetensorsFile af(au_path);
            lx::Ltx25AudioVaeOptions opts;
            opts.patch_bytes = 256 * 1024;
            opts.upload_chunk = 256 * 1024;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            lx::Ltx25AudioVaeRunner au_sp(q, af, kSmallLatents, acfg, opts);
            std::vector<float> w48(static_cast<size_t>(2 * shape.high), 0.0f);
            std::vector<float> w16(static_cast<size_t>(2 * shape.low), 0.0f);
            std::vector<float> mel(static_cast<size_t>(2 * shape.mel_frames * acfg.mel_bins), 0.0f);
            au_sp.forward(au_latent, kSmallLatents, lx::Ltx25AudioOutputs{w48, w16, mel});
            nan_inf_total += count_nonfinite_f32(w48) + count_nonfinite_f32(w16) + count_nonfinite_f32(mel);
            const DiffStats dw48s = compare_f32(w48, ref_w48);
            const DiffStats dw16s = compare_f32(w16, ref_w16);
            const DiffStats dmels = compare_f32(mel, ref_mel);
            logs.add("audio_split_conv_chunked_vs_cpu_ref",
                     dw48s.rel_l2 <= 0.05 && dw48s.max_abs <= 0.05 &&
                     dw16s.rel_l2 <= 0.05 && dw16s.max_abs <= 0.05 &&
                     dmels.rel_l2 <= 0.05 && dmels.max_abs <= 0.5,
                     "\"w48_rel_l2\":" + finite_or_null(dw48s.rel_l2) +
                     ",\"w16_rel_l2\":" + finite_or_null(dw16s.rel_l2) +
                     ",\"mel_rel_l2\":" + finite_or_null(dmels.rel_l2));
        }

        // Config validation guards (host-only, fail closed before file loads).
        const bool c_up_odd = throws_invalid([&] { lx::Ltx25UpscalerConfig e = ucfg; e.in_channels = 31; e.validate(); });
        const bool c_up_groups = throws_invalid([&] { lx::Ltx25UpscalerConfig e = ucfg; e.mid_channels = 48; e.validate(); });
        const bool c_au_mel = throws_invalid([&] { lx::Ltx25AudioVaeConfig e = acfg; e.mel_bins = 60; e.validate(); });
        const bool c_au_bwe_hop = throws_invalid([&] { lx::Ltx25AudioVaeConfig e = acfg; e.hop = 64; e.validate(); });
        logs.add("config_validation_fail_closed_guards", c_up_odd && c_up_groups && c_au_mel && c_au_bwe_hop);

        // Repeat bitwise & SHA-256 checks over the 5 contract passes.
        bool up_bitwise = true;
        for (const auto& v : up_passes)
            up_bitwise = up_bitwise && bitwise_equal_f32(v, up_passes[0]);
        exact_repeat_bitwise = exact_repeat_bitwise && up_bitwise;
        exact_repeat_sha_equal = hashes.all_identical();
        logs.add("upscaler_exact_repeat_bitwise_across_5_passes", up_bitwise);
        logs.add("audio_exact_repeat_bitwise_across_5_passes", exact_repeat_bitwise);
        logs.add("all_five_contract_passes_sha256_identical", exact_repeat_sha_equal,
                 "\"repeat_sha256_passes\":" + hashes.to_json());

        // CPU reference comparisons.
        const DiffStats du = compare_f32(up_passes[0], ref_up);
        const DiffStats dw16 = compare_f32(au_w16_passes[0], ref_w16);
        const DiffStats dw48 = compare_f32(au_w48_passes[0], ref_w48);
        const DiffStats dmel = compare_f32(au_mel_passes[0], ref_mel);
        up_cpu_rel_l2 = du.rel_l2;
        au16_cpu_rel_l2 = dw16.rel_l2;
        au48_cpu_rel_l2 = dw48.rel_l2;
        au_mel_cpu_rel_l2 = dmel.rel_l2;
        logs.add_diff("upscaler_vs_cpu_ref", du, 0.02, 0.25);
        logs.add_diff("audio_vocoder_16k_vs_cpu_ref", dw16, 0.05, 0.05);
        logs.add_diff("audio_bwe_48k_vs_cpu_ref", dw48, 0.05, 0.05);
        logs.add_diff("audio_decoder_mel_vs_cpu_ref", dmel, 0.05, 0.5);

        double sum_up_ms = 0.0, sum_au_ms = 0.0;
        for (double x : up_timed_ms) sum_up_ms += x;
        for (double x : au_total_ms) sum_au_ms += x;
        up_ms_mean = sum_up_ms / static_cast<double>(up_timed_ms.size());
        au_ms_mean = sum_au_ms / static_cast<double>(au_total_ms.size());
        logs.add("upscaler_and_audio_timed_runs_positive", up_ms_mean > 0.0 && au_ms_mean > 0.0);
        std::ostringstream ur, ar;
        ur << "{\"rel_l2\":" << finite_or_null(up_cpu_rel_l2) << ",\"mean_timed_ms\":" << finite_or_null(up_ms_mean)
           << ",\"output_count\":" << up_passes[0].size() << '}';
        ar << "{\"vocoder_16k_rel_l2\":" << finite_or_null(au16_cpu_rel_l2)
           << ",\"bwe_48k_rel_l2\":" << finite_or_null(au48_cpu_rel_l2)
           << ",\"mel_rel_l2\":" << finite_or_null(au_mel_cpu_rel_l2)
           << ",\"mean_timed_total_ms\":" << finite_or_null(au_ms_mean) << '}';
        up_ref_json = ur.str();
        au_ref_json = ar.str();
    }

    const RssSample rss = rss_mon.finish();
    logs.add("vmhwm_within_2_5gib_cap", rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes);
    std::ostringstream wsha;
    wsha << '{';
    for (auto it = warmup_sha.begin(); it != warmup_sha.end(); ++it) {
        if (it != warmup_sha.begin()) wsha << ',';
        wsha << json_escape(it->first) << ':' << json_escape(it->second);
    }
    wsha << '}';

    std::ostringstream os;
    os << pass_common_prefix_json(h.device_index, h.bdf, kMode1Name, up_tensor_count, au_decoder_tensor_count)
       << ",\"upscaler_ref\":" << up_ref_json
       << ",\"audio_ref\":" << au_ref_json
       << ",\"fail_closed_guard_results\":" << guard_json
       << ",\"warmup_sha256\":" << wsha.str()
       << ",\"upscaler_ms\":" << finite_or_null(up_ms_mean)
       << ",\"audio_total_ms\":" << finite_or_null(au_ms_mean)
       << tail_common_json(exact_repeat_bitwise, exact_repeat_sha_equal, hashes, nan_inf_total, rss, logs);
    const std::string text = os.str();
    if (!h.json_out.empty()) write_json_atomic(h.json_out, text);
    std::cout << "MODE1_RESULT ok=" << (logs.all_ok() && exact_repeat_bitwise && exact_repeat_sha_equal && nan_inf_total == 0 ? 1 : 0)
              << " vmhwm_bytes=" << rss.hwm_bytes << " upscaler_ms=" << up_ms_mean << " audio_ms=" << au_ms_mean << std::endl;
    const bool pass = logs.all_ok() && exact_repeat_bitwise && exact_repeat_sha_equal && nan_inf_total == 0 &&
                      rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// Mode 2: live 950 MB upscaler on Stage A [1,128,19,4,4] then live 348 MB audio VAE on [1,8,151,16] (single card).
// The upscaler runner and file are destroyed and drained BEFORE audio loads, keeping VRAM and VmHWM minimal.
// ---------------------------------------------------------------------------------------------------------------------
int run_mode2(const HarnessContext& h) {
    require(is_strict_canonical_bdf(h.bdf) && pci_bdf_of(h.dev) == h.bdf, "Mode 2 device BDF changed before run");
    RssMonitor rss_mon;
    CheckLog logs;
    uint64_t nan_inf_total = 0;
    bool exact_repeat_bitwise = true, exact_repeat_sha_equal = true;
    size_t up_tensor_count = 0, au_decoder_tensor_count = 0;
    PassHashes hashes;

    double up_load_s = 0.0, up_ms_mean = 0.0, up_warmup_ms = 0.0;
    std::vector<double> up_timed_ms;
    std::string up_warmup_sha;
    uint64_t up_vram_delta_bytes = 0, up_device_bytes = 0, up_free_before = 0, up_free_after_load = 0, up_free_after_destroy = 0;

    double au_load_s = 0.0, au_decoder_ms = 0.0, au_vocoder_ms = 0.0, au_bwe_ms = 0.0, au_total_ms = 0.0, au_wall_ms = 0.0;
    std::vector<double> au_stage_total_ms, au_decoder_all, au_vocoder_all, au_bwe_all;
    uint64_t au_vram_delta_bytes = 0, au_device_bytes = 0, au_free_before = 0, au_free_after_load = 0, au_free_after_destroy = 0;
    int audio_sample_rate = 48000;
    std::string au_warmup_sha48;
    double au_w16_rms = 0.0, au_w48_rms = 0.0, up_rms = 0.0;

    const auto require_free_vram_bytes = [&](const char* label) -> uint64_t {
        const auto v = free_vram_bytes(h.dev);
        require(v.has_value(), std::string("free VRAM telemetry unavailable at ") + label);
        return *v;
    };
    const uint64_t free_vram_at_start = require_free_vram_bytes("mode2_start");
    {
        sycl::context ctx(h.dev);
        sycl::queue q(ctx, h.dev, sycl::property::queue::in_order{});
        require(pci_bdf_of(q.get_device()) == h.bdf, "Mode 2 post-context queue BDF mismatch");
        require(q.is_in_order(), "Mode 2 queue must be in-order");
        lx::PostFreeDrain post_free;
        post_free.armed = true;

        // --- Phase A: live upscaler ---
        {
            lx::SingleSafetensorsFile uf(h.upscaler);
            const lx::Ltx25UpscalerConfig ucfg = lx::ltx25_upscaler_config_from_metadata(uf);
            require(ucfg.in_channels == 128 && ucfg.mid_channels == 1024 && ucfg.blocks_per_stage == 4 && ucfg.groups == 32,
                    "live upscaler metadata must match published 128/1024/4/32 config");
            const lx::Ltx25LatentGrid g = kLiveUpscalerGrid;      // frames 19, height 4, width 4 -> 19x8x8 output
            const size_t in_n = static_cast<size_t>(g.cells()) * static_cast<size_t>(ucfg.in_channels);
            const size_t out_n = static_cast<size_t>(4 * g.cells() * ucfg.in_channels);
            const std::vector<float> latent = random_f32(in_n, 1.5f, h.seed ^ 0x5151ULL);

            up_free_before = require_free_vram_bytes("upscaler_before_load");
            lx::Ltx25UpscalerOptions opts;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            using Clock = std::chrono::steady_clock;
            const auto t_load0 = Clock::now();
            lx::Ltx25UpscalerRunner up(q, uf, g, ucfg, opts);
            const auto t_load1 = Clock::now();
            up_load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
            up_free_after_load = require_free_vram_bytes("upscaler_after_load");
            up_vram_delta_bytes = positive_delta(up_free_before, up_free_after_load);
            up_device_bytes = up.device_bytes();
            up_tensor_count = up.report().tensors;
            logs.add("live_upscaler_schema_72_tensors_and_config_128_mid1024",
                     up_tensor_count == kExpectedUpscalerTensors && ucfg.in_channels == 128 && ucfg.mid_channels == 1024 &&
                     ucfg.blocks_per_stage == 4 && up_load_s > 0.0 && up_device_bytes > 0);

            const auto run_once = [&](std::vector<float>& dst, double* ms) {
                dst.assign(out_n, 0.0f);
                const auto t0 = Clock::now();
                up.forward(latent, dst, g);
                const auto t1 = Clock::now();
                if (ms) *ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            std::vector<float> warm;
            run_once(warm, &up_warmup_ms);
            up_warmup_sha = sha256_f32(warm);
            nan_inf_total += count_nonfinite_f32(warm);

            std::array<std::vector<float>, 5> passes;
            up_timed_ms.reserve(3);
            for (int i = 0; i < 5; ++i) {
                double ms = 0.0;
                run_once(passes[static_cast<size_t>(i)], i < 3 ? &ms : nullptr);
                if (i < 3) up_timed_ms.push_back(ms);
                hashes.maps[static_cast<size_t>(i)]["upscaled_latents"] = sha256_f32(passes[static_cast<size_t>(i)]);
                nan_inf_total += count_nonfinite_f32(passes[static_cast<size_t>(i)]);
            }
            q.wait_and_throw();
            const std::vector<float>& ref_pass = passes[0];
            for (size_t i = 0; i < passes.size(); ++i)
                exact_repeat_bitwise = exact_repeat_bitwise && bitwise_equal_f32(passes[i], ref_pass);
            up_rms = rms_f32(ref_pass);
        }
    }
    // Upscaler runner and context objects drained; enforce >=85% release and <=128 MiB driver/module slab retention
    // BEFORE launching audio phase.
    up_free_after_destroy = require_free_vram_bytes("upscaler_after_destroy");
    const uint64_t up_freed = positive_delta(up_free_after_destroy, up_free_after_load);
    const bool up_released = up_rms > 0.0 && up_vram_delta_bytes > 0 &&
                             up_free_after_destroy > up_free_after_load &&
                             static_cast<unsigned __int128>(up_freed) * 100u >=
                                 static_cast<unsigned __int128>(up_vram_delta_bytes) * 85u &&
                             up_free_after_destroy + (uint64_t{128} << 20) >= up_free_before;
    logs.add("live_upscaler_output_finite_nonzero_and_vram_released_before_audio", up_released,
             "\"up_rms\":" + finite_or_null(up_rms) +
             ",\"delta\":" + std::to_string(up_vram_delta_bytes) +
             ",\"freed\":" + std::to_string(up_freed) +
             ",\"free_before\":" + std::to_string(up_free_before) +
             ",\"free_after_load\":" + std::to_string(up_free_after_load) +
             ",\"free_after_destroy\":" + std::to_string(up_free_after_destroy));
    require(up_released,
            "upscaler VRAM was not released before launching audio phase (fail closed): up_rms=" +
                std::to_string(up_rms) + " delta=" + std::to_string(up_vram_delta_bytes) +
                " freed=" + std::to_string(up_freed) +
                " before=" + std::to_string(up_free_before) + " after_load=" + std::to_string(up_free_after_load) +
                " after_destroy=" + std::to_string(up_free_after_destroy) +
                " device_bytes=" + std::to_string(up_device_bytes));

    {
        sycl::context ctx(h.dev);
        sycl::queue q(ctx, h.dev, sycl::property::queue::in_order{});
        require(pci_bdf_of(q.get_device()) == h.bdf, "Mode 2 audio context queue BDF mismatch");
        lx::PostFreeDrain post_free;
        post_free.armed = true;
        {
            lx::SingleSafetensorsFile af(h.audio_vae);
            const lx::Ltx25AudioVaeConfig acfg = lx::ltx25_audio_vae_config_from_metadata(af);
            const lx::Ltx25AudioVaeConfig pub;
            require(acfg.z_channels == pub.z_channels && acfg.ch == pub.ch && acfg.ch_mult == pub.ch_mult &&
                        acfg.res_blocks == pub.res_blocks && acfg.mel_bins == pub.mel_bins &&
                        acfg.vocoder.initial_channels == pub.vocoder.initial_channels &&
                        acfg.vocoder.rates == pub.vocoder.rates && acfg.vocoder.kernels == pub.vocoder.kernels &&
                        acfg.bwe.initial_channels == pub.bwe.initial_channels &&
                        acfg.bwe.rates == pub.bwe.rates && acfg.bwe.kernels == pub.bwe.kernels &&
                        acfg.amp_kernels == pub.amp_kernels && acfg.amp_dilations == pub.amp_dilations &&
                        acfg.n_fft == pub.n_fft && acfg.hop == pub.hop &&
                        acfg.low_rate == pub.low_rate && acfg.high_rate == pub.high_rate,
                    "live audio VAE metadata does not match published LTX 2.5 config");
            audio_sample_rate = acfg.high_rate;
            const int T = kLiveAudioLatentFrames;
            const lx::Ltx25AudioShape s = lx::Ltx25AudioShape(acfg, T);
            require(s.mel_frames == 601 && s.low == 96160 && s.high == 288480,
                    "live audio VAE output lengths must be 601 mel frames, 96160 @16k, 288480 @48k for T=151");
            const size_t lat_n = static_cast<size_t>(acfg.z_channels) * static_cast<size_t>(T) * static_cast<size_t>(acfg.latent_bins());
            const std::vector<float> latents = random_f32(lat_n, 1.2f, h.seed ^ 0x7171ULL);

            au_free_before = require_free_vram_bytes("audio_before_load");
            lx::Ltx25AudioVaeOptions opts;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            using Clock = std::chrono::steady_clock;
            const auto t_load0 = Clock::now();
            lx::Ltx25AudioVaeRunner au(q, af, T, acfg, opts);
            const auto t_load1 = Clock::now();
            au_load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
            au_free_after_load = require_free_vram_bytes("audio_after_load");
            au_vram_delta_bytes = positive_delta(au_free_before, au_free_after_load);
            au_device_bytes = au.device_bytes();
            au_decoder_tensor_count = au.report().tensors;
            logs.add("live_audio_vae_schema_1285_decoder_44_encoder_skipped",
                     au_decoder_tensor_count == kExpectedAudioDecoderTensors && au.report().ignored == kExpectedEncoderTensors &&
                     au_load_s > 0.0 && au_device_bytes > 0);

            const size_t w48_n = static_cast<size_t>(2 * s.high), w16_n = static_cast<size_t>(2 * s.low);
            const size_t mel_n = static_cast<size_t>(2 * s.mel_frames * acfg.mel_bins);
            const auto run_once = [&](std::vector<float>& w48, std::vector<float>& w16, std::vector<float>& mel,
                                      lx::Ltx25AudioTimings* t, double* wall_ms) {
                w48.assign(w48_n, 0.0f);
                w16.assign(w16_n, 0.0f);
                mel.assign(mel_n, 0.0f);
                const lx::Ltx25AudioOutputs out{std::span<float>(w48), std::span<float>(w16), std::span<float>(mel)};
                const auto t0 = Clock::now();
                au.forward(latents, T, out, t);
                const auto t1 = Clock::now();
                if (wall_ms) *wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            std::vector<float> ww48, ww16, wm;
            run_once(ww48, ww16, wm, nullptr, nullptr);
            au_warmup_sha48 = sha256_f32(ww48);
            nan_inf_total += count_nonfinite_f32(ww48) + count_nonfinite_f32(ww16) + count_nonfinite_f32(wm);

            std::array<std::vector<float>, 5> w48p, w16p, melp;
            std::vector<lx::Ltx25AudioTimings> ts(3);
            for (int i = 0; i < 5; ++i) {
                run_once(w48p[static_cast<size_t>(i)], w16p[static_cast<size_t>(i)], melp[static_cast<size_t>(i)],
                         i < 3 ? &ts[static_cast<size_t>(i)] : nullptr, nullptr);
                if (i < 3) {
                    au_stage_total_ms.push_back(ts[static_cast<size_t>(i)].total_ms);
                    au_decoder_all.push_back(ts[static_cast<size_t>(i)].decoder_ms);
                    au_vocoder_all.push_back(ts[static_cast<size_t>(i)].vocoder_ms);
                    au_bwe_all.push_back(ts[static_cast<size_t>(i)].bwe_ms);
                }
                hashes.maps[static_cast<size_t>(i)]["audio_16k"] = sha256_f32(w16p[static_cast<size_t>(i)]);
                hashes.maps[static_cast<size_t>(i)]["audio_48k"] = sha256_f32(w48p[static_cast<size_t>(i)]);
                hashes.maps[static_cast<size_t>(i)]["audio_mel"] = sha256_f32(melp[static_cast<size_t>(i)]);
                nan_inf_total += count_nonfinite_f32(w48p[static_cast<size_t>(i)]) +
                                 count_nonfinite_f32(w16p[static_cast<size_t>(i)]) + count_nonfinite_f32(melp[static_cast<size_t>(i)]);
                exact_repeat_bitwise = exact_repeat_bitwise && bitwise_equal_f32(w48p[static_cast<size_t>(i)], w48p[0]) &&
                                       bitwise_equal_f32(w16p[static_cast<size_t>(i)], w16p[0]) &&
                                       bitwise_equal_f32(melp[static_cast<size_t>(i)], melp[0]);
            }
            q.wait_and_throw();
            au_w16_rms = rms_f32(w16p[0]);
            au_w48_rms = rms_f32(w48p[0]);
        }
        q.wait_and_throw();
    }
    au_free_after_destroy = require_free_vram_bytes("audio_after_destroy");
    const uint64_t au_freed = positive_delta(au_free_after_destroy, au_free_after_load);
    const bool au_released = au_vram_delta_bytes > 0 &&
                             au_free_after_destroy > au_free_after_load &&
                             static_cast<unsigned __int128>(au_freed) * 100u >=
                                 static_cast<unsigned __int128>(au_vram_delta_bytes) * 85u &&
                             au_free_after_destroy + (uint64_t{128} << 20) >= au_free_before;
    logs.add("live_audio_vram_released", au_released,
             "\"delta\":" + std::to_string(au_vram_delta_bytes) +
             ",\"freed\":" + std::to_string(au_freed) +
             ",\"free_before\":" + std::to_string(au_free_before) +
             ",\"free_after_load\":" + std::to_string(au_free_after_load) +
             ",\"free_after_destroy\":" + std::to_string(au_free_after_destroy));

    // Upscaler and audio entries share one map per pass, so keys are exactly pass1, pass2, timed_0..2.
    exact_repeat_sha_equal = hashes.all_identical();

    const auto mean_of = [](const std::vector<double>& v) {
        if (v.empty()) return 0.0;
        double s = 0.0;
        for (double x : v) s += x;
        return s / static_cast<double>(v.size());
    };
    au_decoder_ms = mean_of(au_decoder_all);
    au_vocoder_ms = mean_of(au_vocoder_all);
    au_bwe_ms = mean_of(au_bwe_all);
    au_total_ms = mean_of(au_stage_total_ms);
    au_wall_ms = au_total_ms;
    up_ms_mean = mean_of(up_timed_ms);

    logs.add("live_upscaler_timings_positive", up_ms_mean > 0.0 && up_load_s > 0.0 && up_warmup_ms > 0.0);
    logs.add("live_audio_timings_positive",
             au_decoder_ms > 0.0 && au_vocoder_ms > 0.0 && au_bwe_ms > 0.0 && au_total_ms > 0.0);
    logs.add("live_outputs_nonfinite_free_and_nonzero",
             nan_inf_total == 0 && up_rms > 0.0 && au_w16_rms > 0.0 && au_w48_rms > 0.0);
    logs.add("live_exact_repeat_bitwise_across_5_passes_each_model", exact_repeat_bitwise);
    logs.add("live_all_five_contract_passes_sha256_identical", exact_repeat_sha_equal);

    const RssSample rss = rss_mon.finish();
    logs.add("vmhwm_within_2_5gib_cap", rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes);

    std::ostringstream extra;
    extra << ",\"upscaler_load_s\":" << finite_or_null(up_load_s)
          << ",\"upscaler_ms\":" << finite_or_null(up_ms_mean)
          << ",\"upscaler_wall_ms\":" << finite_or_null(up_ms_mean)
          << ",\"audio_load_s\":" << finite_or_null(au_load_s)
          << ",\"audio_decoder_ms\":" << finite_or_null(au_decoder_ms)
          << ",\"audio_vocoder_ms\":" << finite_or_null(au_vocoder_ms)
          << ",\"audio_bwe_ms\":" << finite_or_null(au_bwe_ms)
          << ",\"audio_total_ms\":" << finite_or_null(au_total_ms)
          << ",\"audio_wall_ms\":" << finite_or_null(au_wall_ms)
          << ",\"audio_vae_ms\":" << finite_or_null(au_decoder_ms)
          << ",\"vocoder_16k_ms\":" << finite_or_null(au_vocoder_ms)
          << ",\"bwe_ms\":" << finite_or_null(au_bwe_ms)
          << ",\"upscaler_vram_delta_bytes\":" << up_vram_delta_bytes
          << ",\"audio_vram_delta_bytes\":" << au_vram_delta_bytes
          << ",\"vram\":{\"upscaler_delta_bytes\":" << up_vram_delta_bytes
          << ",\"audio_delta_bytes\":" << au_vram_delta_bytes
          << ",\"upscaler_device_bytes\":" << up_device_bytes
          << ",\"audio_device_bytes\":" << au_device_bytes
          << ",\"upscaler_free_before_bytes\":" << up_free_before
          << ",\"upscaler_free_after_load_bytes\":" << up_free_after_load
          << ",\"upscaler_free_after_destroy_bytes\":" << up_free_after_destroy
          << ",\"audio_free_before_bytes\":" << au_free_before
          << ",\"audio_free_after_load_bytes\":" << au_free_after_load
          << ",\"audio_free_after_destroy_bytes\":" << au_free_after_destroy
          << ",\"free_vram_at_start_bytes\":" << free_vram_at_start << '}'
          << ",\"upscaler_timed_ms\":[" << finite_or_null(up_timed_ms.size() > 0 ? up_timed_ms[0] : 0.0)
          << ',' << finite_or_null(up_timed_ms.size() > 1 ? up_timed_ms[1] : 0.0)
          << ',' << finite_or_null(up_timed_ms.size() > 2 ? up_timed_ms[2] : 0.0) << ']'
          << ",\"audio_stage_timed_ms\":{"
          << "\"decoder\":[" << finite_or_null(au_decoder_all.size() > 0 ? au_decoder_all[0] : 0.0) << ','
          << finite_or_null(au_decoder_all.size() > 1 ? au_decoder_all[1] : 0.0) << ','
          << finite_or_null(au_decoder_all.size() > 2 ? au_decoder_all[2] : 0.0) << ']'
          << ",\"vocoder\":[" << finite_or_null(au_vocoder_all.size() > 0 ? au_vocoder_all[0] : 0.0) << ','
          << finite_or_null(au_vocoder_all.size() > 1 ? au_vocoder_all[1] : 0.0) << ','
          << finite_or_null(au_vocoder_all.size() > 2 ? au_vocoder_all[2] : 0.0) << ']'
          << ",\"bwe\":[" << finite_or_null(au_bwe_all.size() > 0 ? au_bwe_all[0] : 0.0) << ','
          << finite_or_null(au_bwe_all.size() > 1 ? au_bwe_all[1] : 0.0) << ','
          << finite_or_null(au_bwe_all.size() > 2 ? au_bwe_all[2] : 0.0) << "]}"
          << ",\"upscaler_output\":{\"shape\":[1,128,19,8,8],\"rms\":" << finite_or_null(up_rms)
          << ",\"warmup_sha256\":" << json_escape(up_warmup_sha) << '}'
          << ",\"audio_output\":{\"sample_rate\":" << audio_sample_rate << ",\"channels\":2"
          << ",\"latent_shape\":[1,8," << kLiveAudioLatentFrames << ",16]"
          << ",\"rms_16k\":" << finite_or_null(au_w16_rms) << ",\"rms_48k\":" << finite_or_null(au_w48_rms)
          << ",\"warmup_sha256_48k\":" << json_escape(au_warmup_sha48) << '}';

    std::ostringstream os;
    os << pass_common_prefix_json(h.device_index, h.bdf, kMode2Name, up_tensor_count, au_decoder_tensor_count);
    std::string body = os.str();
    // Remove the closing brace of pass_common_prefix_json before appending more fields? It has none; it ends on the last value.
    body += extra.str();
    body += tail_common_json(exact_repeat_bitwise, exact_repeat_sha_equal, hashes, nan_inf_total, rss, logs);
    if (!h.json_out.empty()) write_json_atomic(h.json_out, body);
    std::cout << "MODE2_RESULT ok=" << (logs.all_ok() && exact_repeat_bitwise && exact_repeat_sha_equal && nan_inf_total == 0 ? 1 : 0)
              << " upscaler_ms=" << up_ms_mean << " audio_total_ms=" << au_total_ms
              << " vmhwm_bytes=" << rss.hwm_bytes << std::endl;
    const bool pass = logs.all_ok() && exact_repeat_bitwise && exact_repeat_sha_equal && nan_inf_total == 0 &&
                      rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    return pass ? 0 : 1;
}

}  // namespace
