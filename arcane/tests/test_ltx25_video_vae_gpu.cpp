// test_ltx25_video_vae_gpu.cpp — Wave-56B decoupled single-card GPU harness for LTX 2.5 Video NADiffusionDecoder VAE
// (312 BF16 decoder + latent-statistic tensors, 84 encoder.* tensors skipped). Mode 1: small synthetic 312+84 topology
// vs Ltx25VideoVaeCpuRef. Mode 2: live published weights on [1,128,19,8,8] -> [1,3,145,256,256].
// --hd64-oracle: the head_dim-64 XMX attention (Na3dXmx64Kernel) and its SPMD fallback (Na3dKernel<2>) against an independent CPU
// reference and each other, then a compact head_dim-64 decoder. Mode 1 uses head_dim 32, which never reaches the XMX kernel.
//
// Decoupled by design: includes ONLY ltx25_video_vae.hpp (which pulls ltx25_upscaler.hpp, ltx25_loader.hpp and
// xe2_video_ops.hpp) plus SYCL/Level-Zero headers. Zero environment-variable reads, zero network, zero server launches.
// This translation unit defines ZERO SYCL kernels of its own; the model runner instantiates the header's own kernels plus the
// shared BF16 XMX GEMM kernels, budgeted at kPlannedKernelBudget = 24 (< 30). --hd64-oracle submits two of the header's kernel
// types directly, which the runner already instantiates, so it adds none.
//
// Build (orchestrator compiles and links, never this test script; line breaks below are for readability only):
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option
//     -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models
//     arcane/tests/test_ltx25_video_vae_gpu.cpp -o /tmp/w56b/test_ltx25_video_vae_gpu -ldl
// (-fsycl-device-code-split=per_kernel is required for mixed ESIMD + SPMD translation units on this toolchain and
// gives each kernel its own device binary.)
//
// CLI (all flags parsed and validated before any context/queue/USM; strict lowercase canonical 12-char PCI BDF gate
// BEFORE context creation; exit 2 on CLI error, exit 3 on BDF mismatch/failure, exit 1 on runtime/gate failure):
//   Mode 1: test_ltx25_video_vae_gpu --device 4 --expect-bdf 0000:a3:00.0 [--json out.json]
//   Mode 2: test_ltx25_video_vae_gpu --device 4 --expect-bdf 0000:a3:00.0 --video-vae FILE [--json out.json]
//   hd64:   test_ltx25_video_vae_gpu --hd64-oracle [--card 0000:a3:00.0] [--seed N] [--out-json out.json]
//           (--card picks the card by PCI address, whatever its index; exit 3 when no card or more than one has it)
// --json is never written when omitted, never overwrites a .safetensors file and never aliases --video-vae; failure JSON
// is enabled only after full CLI validation passes and is written via mkstemp + fsync + close + atomic rename.

#include "ltx25_video_vae.hpp"
#include "ltx25_upscaler.hpp"

#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define LTX25_VIDEO_VAE_TEST_HAS_L0 1
#endif

#include <algorithm>
#include <array>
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
#include <memory>
#include <optional>
#include <set>
#include <span>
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
constexpr size_t kExpectedDecoderTensors = 312;             // published decoder + latent-statistic tensors (and synthetic's)
constexpr size_t kExpectedIgnoredEncoder = 84;              // published encoder.* tensors skipped (and synthetic's)
constexpr size_t kPlannedKernelBudget = 24;                 // header's model + GEMM kernels; this TU launches none of its own
static_assert(kPlannedKernelBudget < 30, "kernel budget must stay strictly below 30");

constexpr const char* kMode1Name = "synthetic_video_vae_nadiffusion_decoder";
constexpr const char* kMode2Name = "live_video_vae_nadiffusion_decoder";
constexpr const char* kHd64Name = "hd64_oracle";
constexpr const char* kCanonicalBuildFlags =
    "-std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt";
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "build with -fp-model=precise: the NaN and Inf checks need IEEE-754 semantics"
#endif
const lx::Ltx25LatentGrid kLiveLatentGrid{19, 8, 8};        // live [1,128,19,8,8] -> [1,3,145,256,256]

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
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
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
#if LTX25_VIDEO_VAE_TEST_HAS_L0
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

void remove_path_noexcept(const std::string& p) noexcept {
    if (!p.empty()) (void)::unlink(p.c_str());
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
        const int raw = ::mkstemps(buf.data(), static_cast<int>(suffix.size()));
        if (raw < 0) throw std::runtime_error("mkstemps failed for synthetic safetensors");
        fd = raw;
        // Immediate RAII fd+unlink ownership: even string allocation failure closes and unlinks the file.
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
        const int crc = ::close(std::exchange(fd, -1));
        require(crc == 0, "close failed for synthetic safetensors");
    }
    TempSafetensorsFile(const TempSafetensorsFile&) = delete;
    TempSafetensorsFile& operator=(const TempSafetensorsFile&) = delete;
    ~TempSafetensorsFile() {
        if (fd >= 0) (void)::close(fd);
        remove_path_noexcept(path);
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
// Deterministic PRNG, diff stats, CheckLog (unique non-empty names)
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

// Against an all-zero reference there is no relative error: 0 when the arrays agree exactly, otherwise infinite, which fails every
// bound and is written as null. An absolute error is never passed off as a relative one.
double relative_l2(double err2, double ref2, double max_abs) {
    if (ref2 > 0.0) return std::sqrt(err2 / ref2);
    return max_abs == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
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
    d.rel_l2 = relative_l2(err2, ref2, d.max_abs);
    d.bitwise_equal = bitwise_equal_f32(got, ref);
    return d;
}

bool diff_within(const DiffStats& d, double rel_l2_bound, double max_abs_bound) {
    return d.nan_inf_count == 0 && d.count > 0 && std::isfinite(d.rel_l2) && std::isfinite(d.max_abs) &&
           d.rel_l2 <= rel_l2_bound && d.max_abs <= max_abs_bound;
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
    std::set<std::string> seen;

    void add(const std::string& name, bool pass, const std::string& extra_json_fields = "") {
        require(!name.empty(), "check name must be non-empty");
        require(seen.insert(name).second, "duplicate check name: " + name);
        items.push_back({name, pass, extra_json_fields});
        if (pass) ++pass_count; else ++fail_count;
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
        for (unsigned char c : config_json) {
            if (c < 0x20u) throw std::logic_error("control character in synthetic metadata");
            if (c == '"' || c == '\\') escaped.push_back('\\');
            escaped.push_back(static_cast<char>(c));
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

std::string int_vec_json(const std::vector<int>& v) { return int_array_json(v); }

std::string k3_json(const std::array<int, 3>& k) {
    return "[" + std::to_string(k[0]) + "," + std::to_string(k[1]) + "," + std::to_string(k[2]) + "]";
}

std::string config_metadata_json(const lx::Ltx25VideoVaeConfig& c) {
    std::ostringstream os;
    os << "{\"vae\":{\"_class_name\":\"CausalDiffusionVAE\",\"dims\":3,\"spatial_padding_mode\":\"zeros\""
       << ",\"model_output_type\":\"" << (c.output == lx::Ltx25VaeOutput::X0 ? "x0" : "v") << "\""
       << ",\"decoder\":{\"_class_name\":\"NADiffusionDecoder\",\"resampler_kind\":\"linear\",\"spatial_padding_mode\":\"zeros\""
       << ",\"in_channels\":" << c.in_channels
       << ",\"out_channels\":" << c.out_channels
       << ",\"patch_size\":" << c.patch_size
       << ",\"head_dim\":" << c.head_dim
       << ",\"stage_channels\":" << int_vec_json(c.stage_channels)
       << ",\"stage_depths\":" << int_vec_json(c.stage_depths)
       << ",\"stage_kernels\":[";
    for (size_t i = 0; i < c.stage_kernels.size(); ++i) {
        if (i) os << ',';
        os << k3_json(c.stage_kernels[i]);
    }
    os << "],\"stage5_kernel\":" << k3_json(c.stage5_kernel)
       << ",\"upsamples\":[";
    for (size_t i = 0; i < c.upsamples.size(); ++i) {
        if (i) os << ',';
        os << '[' << k3_json(c.upsamples[i].stride) << ',' << c.upsamples[i].reduction << ']';
    }
    os << "],\"t_emb_dim\":" << c.t_emb_dim
       << ",\"default_num_inference_steps\":" << c.inference_steps
       << ",\"timestep_scale_multiplier\":" << std::setprecision(17) << c.timestep_scale
       << "}}}";
    return os.str();
}

bool configs_equal(const lx::Ltx25VideoVaeConfig& a, const lx::Ltx25VideoVaeConfig& b) {
    return a.in_channels == b.in_channels && a.out_channels == b.out_channels && a.patch_size == b.patch_size &&
           a.head_dim == b.head_dim && a.stage_channels == b.stage_channels && a.stage_depths == b.stage_depths &&
           a.stage_kernels == b.stage_kernels && a.upsamples == b.upsamples && a.stage5_kernel == b.stage5_kernel &&
           a.t_emb_dim == b.t_emb_dim && a.inference_steps == b.inference_steps &&
           a.timestep_scale == b.timestep_scale && a.output == b.output && a.norm_eps == b.norm_eps &&
           a.rope_base == b.rope_base;
}

// Synthetic video VAE config: published 4-upsampler topology, published stage depths {4,6,4,2,8} and default
// upsample strides/reductions -> exact 312 decoder tensor names plus 84 ignored encoder.* tensors. Narrowed channels
// {256,128,64,64,32} with in_channels=32 and head_dim=32 give every decoder GEMM K>=32, K%8==0 and N%32==0 (XMX route),
// and small attention windows keep the CPU reference fast.
lx::Ltx25VideoVaeConfig synthetic_video_vae_config() {
    lx::Ltx25VideoVaeConfig c;
    c.in_channels = 32;
    c.out_channels = 3;
    c.patch_size = 4;
    c.head_dim = 32;
    c.stage_channels = {256, 128, 64, 64, 32};
    c.stage_depths = {4, 6, 4, 2, 8};
    c.stage_kernels = {{{3, 5, 5}, {3, 5, 5}, {3, 5, 5}, {3, 5, 5}, {11, 5, 5}}};
    c.stage5_kernel = {11, 5, 5};
    c.upsamples = {{{1, 2, 2}, 2}, {{2, 1, 1}, 2}, {{2, 2, 2}, 1}, {{2, 2, 2}, 2}};
    c.t_emb_dim = 384;
    c.inference_steps = 1;
    c.timestep_scale = 1000.0;
    c.output = lx::Ltx25VaeOutput::X0;
    c.norm_eps = 1e-6f;
    c.rope_base = 10000.0;
    c.validate();
    return c;
}

double fan_in_spread(const std::vector<int64_t>& shape) {
    double fan = 1.0;
    for (size_t i = 1; i < shape.size(); ++i) fan *= static_cast<double>(shape[i]);
    return std::sqrt(3.0 / fan);
}

void write_synthetic_video_vae(TempSafetensorsFile& out, const lx::Ltx25VideoVaeConfig& c) {
    SyntheticStBuilder b;
    b.rng = 0x56bULL;
    b.metadata_config(config_metadata_json(c));
    for (const auto& t : lx::ltx25_video_vae_tensors(c)) {
        double center = 0.0, spread = 0.2;
        if (t.name.ends_with(".bias")) {
            center = 0.0; spread = 0.05;
        } else if (t.shape.size() > 1 && !t.name.ends_with("scale_shift_table")) {
            spread = fan_in_spread(t.shape);
        } else if (t.name.find("norm") != std::string::npos && t.name.ends_with("weight")) {
            center = 1.0; spread = 0.1;
        } else if (t.name.ends_with("std-of-means")) {
            center = 1.0; spread = 0.1;
        } else if (t.name.ends_with("scale_shift_table")) {
            center = 0.0; spread = 0.2;
        } else {
            center = 0.0; spread = 0.2;
        }
        b.add_bf16(t.name, t.shape, center, spread);
    }
    for (int i = 0; i < static_cast<int>(kExpectedIgnoredEncoder); ++i)
        b.add_bf16("encoder.synthetic_" + std::to_string(i), {4, 4}, 0.0, 0.1);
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
            if (k != "rgb_frames") return false;
            if (v.size() != 64 || v.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
        }
        return maps[0].size() == 1;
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
                                    size_t decoder_tensors, size_t ignored_encoder) {
    std::ostringstream os;
    os << "{\"mode\":" << json_escape(mode_name)
       << ",\"devices\":" << int_array_json({device_index})
       << ",\"bdfs\":" << str_array_json({bdf})
       << ",\"device_index\":" << device_index
       << ",\"pci_bdf\":" << json_escape(bdf)
       << ",\"video_vae_decoder_tensor_count\":" << decoder_tensors
       << ",\"video_vae_encoder_ignored_count\":" << ignored_encoder;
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
    bool hd64_oracle = false;
    int device = 4;
    std::string expect_bdf = "0000:a3:00.0";
    std::string video_vae, json_out;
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
        "  test_ltx25_video_vae_gpu --device 4 --expect-bdf 0000:a3:00.0 [--json out.json]\n"
        "  test_ltx25_video_vae_gpu --device 4 --expect-bdf 0000:a3:00.0 --video-vae FILE [--json out.json]\n"
        "  test_ltx25_video_vae_gpu --hd64-oracle [--card 0000:a3:00.0] [--seed N] [--out-json out.json]\n";
}

CliConfig parse_and_validate_cli(int argc, char** argv) {
    CliConfig cfg;
    bool seen_device = false, seen_bdf = false, seen_vae = false, seen_json = false, seen_seed = false, seen_help = false;
    bool seen_card = false, seen_out_json = false;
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
        } else if (a == "--video-vae") {
            if (seen_vae) throw CliError("duplicate --video-vae flag");
            seen_vae = true;
            cfg.video_vae = next("--video-vae");
        } else if (a == "--json") {
            if (seen_json) throw CliError("duplicate --json flag");
            seen_json = true;
            cfg.json_out = next("--json");
        } else if (a == "--seed") {
            if (seen_seed) throw CliError("duplicate --seed flag");
            seen_seed = true;
            cfg.seed = parse_u64_strict(next("--seed"));
        } else if (a == "--hd64-oracle") {
            if (cfg.hd64_oracle) throw CliError("duplicate --hd64-oracle flag");
            cfg.hd64_oracle = true;
        } else if (a == "--card") {
            if (seen_card) throw CliError("duplicate --card flag");
            seen_card = true;
            cfg.expect_bdf = next("--card");
        } else if (a == "--out-json") {
            if (seen_out_json) throw CliError("duplicate --out-json flag");
            seen_out_json = true;
            cfg.json_out = next("--out-json");
        } else {
            throw CliError("unknown argument: " + a);
        }
    }
    if (cfg.help) return cfg;

    if (cfg.hd64_oracle && (seen_device || seen_bdf || seen_vae || seen_json))
        throw CliError("--hd64-oracle takes only --card, --seed and --out-json");
    if (!cfg.hd64_oracle && (seen_card || seen_out_json)) throw CliError("--card and --out-json need --hd64-oracle");
    if (seen_out_json && cfg.json_out.empty()) throw CliError("--out-json path must not be empty");
    if (seen_json && cfg.json_out.empty()) throw CliError("--json path must not be empty");
    if (cfg.expect_bdf.empty()) throw CliError("--expect-bdf must not be empty");
    if (!is_strict_canonical_bdf(cfg.expect_bdf))
        throw BdfFail("--expect-bdf is not strict lowercase canonical dddd:bb:dd.f form: " + cfg.expect_bdf);

    if (!cfg.json_out.empty()) {
        if (is_safetensors_path(cfg.json_out))
            throw CliError("--json must not target a .safetensors file");
        if (!cfg.video_vae.empty() && paths_alias(cfg.json_out, cfg.video_vae))
            throw CliError("--json must not alias --video-vae input");
    }
    return cfg;
}

struct HarnessContext {
    sycl::device dev;
    int device_index = 4;
    std::string bdf;
    std::string video_vae, json_out;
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
int run_hd64_oracle(const HarnessContext& h);

// The index of the only GPU at this PCI address.
int card_index(const std::vector<sycl::device>& gpus, const std::string& bdf) {
    int found = -1, matches = 0;
    for (size_t i = 0; i < gpus.size(); ++i)
        if (pci_bdf_of(gpus[i]) == bdf) {
            found = static_cast<int>(i);
            ++matches;
        }
    if (matches != 1) throw BdfFail(std::to_string(matches) + " SYCL GPUs have PCI address " + bdf + ", expected exactly one");
    return found;
}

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
        const bool live = !cfg.video_vae.empty();
        json_out = cfg.json_out;
        mode_name = cfg.hd64_oracle ? kHd64Name : live ? kMode2Name : kMode1Name;
        if (!cfg.video_vae.empty()) forbid_inputs.push_back(cfg.video_vae);
        // Failure JSON is enabled ONLY after full CLI structural and alias/suffix validation passed.
        safe_to_write_failure = !json_out.empty();

        // Strict canonical PCI BDF gate BEFORE any sycl::context / queue / USM allocation.
        if (!is_strict_canonical_bdf(cfg.expect_bdf))
            throw BdfFail("expected PCI BDF is not strict lowercase canonical: " + cfg.expect_bdf);
        const auto gpus = enum_gpus();
        if (gpus.empty()) throw BdfFail("no SYCL GPU devices found");
        if (cfg.hd64_oracle) cfg.device = card_index(gpus, cfg.expect_bdf);
        if (cfg.device < 0 || cfg.device >= static_cast<int>(gpus.size()))
            throw BdfFail("device index out of range before allocation: " + std::to_string(cfg.device));
        const sycl::device dev = gpus[static_cast<size_t>(cfg.device)];
        const std::string actual_bdf = pci_bdf_of(dev);
        if (actual_bdf.size() != 12 || actual_bdf != cfg.expect_bdf || !is_strict_canonical_bdf(actual_bdf)) {
            throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: device_index=" +
                          std::to_string(cfg.device) + " actual=" + actual_bdf + " expected=" + cfg.expect_bdf);
        }

        HarnessContext h{dev, cfg.device, actual_bdf, cfg.video_vae, json_out, cfg.seed};
        if (cfg.hd64_oracle) return run_hd64_oracle(h);
        return live ? run_mode2(h) : run_mode1(h);
    } catch (const CliError& e) {
        std::cerr << "test_ltx25_video_vae_gpu CLI FAIL (exit 2): " << e.what() << '\n';
        return 2;
    } catch (const BdfFail& e) {
        std::cerr << "test_ltx25_video_vae_gpu BDF FAIL (exit 3): " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_inputs, mode_name, e.what());
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "test_ltx25_video_vae_gpu FAIL: " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_inputs, mode_name, e.what());
        return 1;
    }
}

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// Mode 1: synthetic 312-decoder + 84-ignored-encoder topology vs Ltx25VideoVaeCpuRef.
// ---------------------------------------------------------------------------------------------------------------------
int run_mode1(const HarnessContext& h) {
    RssMonitor rss_mon;
    CheckLog logs;
    uint64_t nan_inf_total = 0;
    bool exact_repeat_bitwise = true, exact_repeat_sha_equal = true;
    PassHashes hashes;
    size_t decoder_tensors = 0, ignored_encoder = 0;

    const lx::Ltx25VideoVaeConfig cfg = synthetic_video_vae_config();
    const lx::Ltx25LatentGrid limits{2, 2, 2};           // bounds the runner's preallocated capacity
    const lx::Ltx25LatentGrid main_grid{2, 1, 2};        // drop=true,pad=true -> 9x32x64 RGB, diffusion grid (9,8,16)
    const lx::Ltx25LatentGrid na_long_grid{2, 1, 1};     // drop=false,pad=false -> L>K diffusion (16,8,8) vs K5 (11,5,5)
    const lx::Ltx25LatentGrid na_short_grid{1, 1, 1};    // drop=true,pad=false -> L=1 frames, L<K everywhere at s0
    const lx::Ltx25LatentGrid tile_grid{2, 1, 1};

    TempSafetensorsFile st_guard("w56b_synth_video_vae");
    write_synthetic_video_vae(st_guard, cfg);
    const std::string st_path = st_guard.path;

    const lx::Ltx25VideoVaeShape main_shape(cfg, main_grid, true, true);
    const size_t main_latent_n = static_cast<size_t>(main_grid.cells()) * static_cast<size_t>(cfg.in_channels);
    const size_t main_rgb_n = main_shape.rgb_elems(cfg);
    const std::vector<float> main_latent = random_f32(main_latent_n, 1.0f, h.seed ^ 0x1101ULL);
    const std::vector<float> main_noise = random_f32(main_rgb_n, 1.0f, h.seed ^ 0x2202ULL);

    const lx::Ltx25VideoVaeShape na1_shape(cfg, na_long_grid, false, false);
    const lx::Ltx25VideoVaeShape na2_shape(cfg, na_short_grid, true, false);
    const std::vector<float> na1_latent = random_f32(static_cast<size_t>(na_long_grid.cells()) * cfg.in_channels, 1.0f, h.seed ^ 0x3303ULL);
    const std::vector<float> na1_noise = random_f32(na1_shape.rgb_elems(cfg), 1.0f, h.seed ^ 0x4404ULL);
    const std::vector<float> na2_latent = random_f32(static_cast<size_t>(na_short_grid.cells()) * cfg.in_channels, 1.0f, h.seed ^ 0x5505ULL);
    const std::vector<float> na2_noise = random_f32(na2_shape.rgb_elems(cfg), 1.0f, h.seed ^ 0x6606ULL);

    const auto t_rgb_n = [&cfg](const lx::Ltx25LatentGrid& g, bool drop, bool pad) {
        return lx::Ltx25VideoVaeShape(cfg, g, drop, pad).rgb_elems(cfg);
    };
    const std::vector<float> t_latent = random_f32(static_cast<size_t>(tile_grid.cells()) * cfg.in_channels, 1.0f, h.seed ^ 0x7707ULL);
    const std::vector<float> t_noise_ff(t_rgb_n(tile_grid, false, false), 0.75f);
    const std::vector<float> t_noise_ft(t_rgb_n(tile_grid, false, true), 0.75f);
    const std::vector<float> t_noise_tf(t_rgb_n(tile_grid, true, false), 0.75f);

    std::vector<float> ref_main, ref_na1, ref_na2, ref_tff, ref_tft, ref_ttf;
    double video_vae_ms = 0.0;
    std::string main_gpu_summary;

    // CPU references first inside their own scope so host Reference-layout weights are freed before GPU work.
    {
        lx::SingleSafetensorsFile file(st_path);
        const lx::Ltx25FileReport rep = lx::check_ltx25_video_vae_schema(file, cfg);
        decoder_tensors = rep.tensors;
        ignored_encoder = rep.ignored;
        const auto parsed_cfg = lx::ltx25_video_vae_config_from_metadata(file);
        logs.add("video_vae_schema_312_decoder_84_ignored",
                 rep.tensors == kExpectedDecoderTensors && rep.ignored == kExpectedIgnoredEncoder &&
                 file.tensors().size() == kExpectedDecoderTensors + kExpectedIgnoredEncoder &&
                 lx::ltx25_video_vae_tensors(cfg).size() == kExpectedDecoderTensors &&
                 configs_equal(parsed_cfg, cfg),
                 "\"decoder_tensors\":" + std::to_string(rep.tensors) +
                 ",\"ignored_encoder\":" + std::to_string(rep.ignored));

        lx::Ltx25VideoVaeCpuRef cpu_ref(file, cfg);
        ref_main.assign(main_rgb_n, 0.0f);
        cpu_ref.forward_with_noise(main_latent, main_noise, ref_main, main_grid, true, true);

        ref_na1.assign(na1_shape.rgb_elems(cfg), 0.0f);
        cpu_ref.forward_with_noise(na1_latent, na1_noise, ref_na1, na_long_grid, false, false);
        ref_na2.assign(na2_shape.rgb_elems(cfg), 0.0f);
        cpu_ref.forward_with_noise(na2_latent, na2_noise, ref_na2, na_short_grid, true, false);

        ref_tff.assign(t_noise_ff.size(), 0.0f);
        cpu_ref.forward_with_noise(t_latent, t_noise_ff, ref_tff, tile_grid, false, false);
        ref_tft.assign(t_noise_ft.size(), 0.0f);
        cpu_ref.forward_with_noise(t_latent, t_noise_ft, ref_tft, tile_grid, false, true);
        ref_ttf.assign(t_noise_tf.size(), 0.0f);
        cpu_ref.forward_with_noise(t_latent, t_noise_tf, ref_ttf, tile_grid, true, false);
    }

    {
        sycl::context ctx(h.dev);
        sycl::queue q(ctx, h.dev, sycl::property::queue::in_order{});
        require(pci_bdf_of(q.get_device()) == h.bdf, "Mode 1 post-context queue BDF mismatch");
        require(q.is_in_order(), "Mode 1 queue must be in-order");
        lx::PostFreeDrain post_free;
        post_free.armed = true;

        // Every decoder linear GEMM selects the XMX route at aligned addresses (host-only route query, no kernels).
        {
            lx::Ltx25VideoVaeNet net(cfg);
            bool all_xmx = true;
            net.visit([&](lx::Ltx25Conv& c) {
                const auto route = vid::choose_gemm_route(0x10000ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL,
                                                          vid::WeightLayout::Vnni16, 32, c.gemm_n(), c.gemm_k());
                if (route != vid::GemmRoute::Xmx) all_xmx = false;
            }, [](lx::Ltx25VaeVector&) {});
            logs.add("synthetic_video_vae_all_gemms_select_xmx", all_xmx);
        }

        std::vector<float> main_gpu_ref_pass;
        {
            lx::SingleSafetensorsFile file(st_path);
            lx::Ltx25VideoVaeOptions opts;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            lx::Ltx25VideoVaeRunner runner(q, file, limits, cfg, opts);
            require(runner.report().tensors == kExpectedDecoderTensors &&
                    runner.report().ignored == kExpectedIgnoredEncoder, "Mode 1 GPU runner report mismatch");

            using Clock = std::chrono::steady_clock;
            const auto run_once = [&](std::vector<float>& dst, lx::Ltx25VideoVaeTimings* t, double* wall_ms) {
                dst.assign(main_rgb_n, 0.0f);
                const auto t0 = Clock::now();
                runner.forward_with_noise(main_latent, main_noise, dst, main_grid, true, true, t);
                const auto t1 = Clock::now();
                if (wall_ms) *wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            };

            std::vector<float> warm;
            run_once(warm, nullptr, nullptr);
            nan_inf_total += count_nonfinite_f32(warm);

            std::vector<double> timed_wall_ms, ctx_ms, diff_ms, up_ms, down_ms;
            main_gpu_ref_pass.assign(main_rgb_n, 0.0f);
            exact_repeat_bitwise = true;
            for (int i = 0; i < 5; ++i) {
                std::vector<float> cur;
                lx::Ltx25VideoVaeTimings t;
                double wall = 0.0;
                run_once(cur, i < 3 ? &t : nullptr, &wall);
                if (i < 3) {
                    timed_wall_ms.push_back(wall);
                    ctx_ms.push_back(t.context_ms);
                    diff_ms.push_back(t.diffusion_ms);
                    up_ms.push_back(t.upload_ms);
                    down_ms.push_back(t.download_ms);
                }
                hashes.maps[static_cast<size_t>(i)]["rgb_frames"] = sha256_f32(cur);
                nan_inf_total += count_nonfinite_f32(cur);
                if (i == 0) {
                    main_gpu_ref_pass = cur;
                } else {
                    exact_repeat_bitwise = exact_repeat_bitwise && bitwise_equal_f32(cur, main_gpu_ref_pass);
                }
            }
            exact_repeat_sha_equal = hashes.all_identical();

            const auto mean_of = [](const std::vector<double>& v) {
                double s = 0.0;
                for (double x : v) s += x;
                return v.empty() ? 0.0 : s / static_cast<double>(v.size());
            };
            video_vae_ms = mean_of(timed_wall_ms);
            logs.add("video_vae_ms_positive_finite_mean_of_3_timed",
                     std::isfinite(video_vae_ms) && video_vae_ms > 0.0 &&
                     mean_of(ctx_ms) > 0.0 && mean_of(diff_ms) > 0.0 && mean_of(up_ms) > 0.0 && mean_of(down_ms) > 0.0,
                     "\"context_ms\":" + finite_or_null(mean_of(ctx_ms)) +
                     ",\"diffusion_ms\":" + finite_or_null(mean_of(diff_ms)) +
                     ",\"upload_ms\":" + finite_or_null(mean_of(up_ms)) +
                     ",\"download_ms\":" + finite_or_null(mean_of(down_ms)));

            const DiffStats dmain = compare_f32(main_gpu_ref_pass, ref_main);
            nan_inf_total += dmain.nan_inf_count;
            const bool full_ok = diff_within(dmain, 0.05, 0.25);
            std::ostringstream fo;
            fo << "\"metrics\":" << diff_json(dmain)
               << ",\"rel_l2_bound\":0.05,\"max_abs_bound\":0.25"
               << ",\"passes\":6,\"exact_repeat_bitwise\":" << (exact_repeat_bitwise ? "true" : "false");
            logs.add("synthetic_full_decoder_vs_cpu_ref", full_ok && exact_repeat_bitwise, fo.str());
            main_gpu_summary = std::string("{\"rel_l2\":") + finite_or_null(dmain.rel_l2) +
                               ",\"max_abs\":" + finite_or_null(dmain.max_abs) + '}';

            // NA3D neighborhood attention: explicit window-shift index checks plus GPU vs CPU ref on L>K and L<K grids.
            const bool window_math_ok =
                lx::ltx25_na_window_start(0, 11, 16) == 0 &&
                lx::ltx25_na_window_start(8, 11, 16) == 3 &&
                lx::ltx25_na_window_start(15, 11, 16) == 5 &&
                lx::ltx25_na_window_start(0, 5, 8) == 0 &&
                lx::ltx25_na_window_start(4, 5, 8) == 2 &&
                lx::ltx25_na_window_start(7, 5, 8) == 3 &&
                lx::ltx25_na_window_start(0, 1, 1) == 0 &&
                lx::ltx25_na_window_start(1, 2, 2) == 0;
            // Confirm the two NA3D grids really exercise L > K and L < K windows on their stage grids.
            const auto dg1 = na1_shape.diffusion_grid();
            const bool na_lk_verified = (na1_shape.grid[0][1] < cfg.stage_kernels[0][1] && dg1[0] > cfg.stage5_kernel[0]) &&
                                        (na2_shape.grid[0][0] < cfg.stage_kernels[0][0]);
            std::vector<float> got_na1(na1_shape.rgb_elems(cfg), 0.0f), got_na2(na2_shape.rgb_elems(cfg), 0.0f);
            runner.forward_with_noise(na1_latent, na1_noise, got_na1, na_long_grid, false, false);
            runner.forward_with_noise(na2_latent, na2_noise, got_na2, na_short_grid, true, false);
            const DiffStats dna1 = compare_f32(got_na1, ref_na1), dna2 = compare_f32(got_na2, ref_na2);
            nan_inf_total += dna1.nan_inf_count + dna2.nan_inf_count;
            const bool na_ok = window_math_ok && na_lk_verified && diff_within(dna1, 0.05, 0.25) && diff_within(dna2, 0.05, 0.25);
            std::ostringstream no;
            no << "\"window_math_ok\":" << (window_math_ok ? "true" : "false")
               << ",\"l_lt_k_and_l_gt_k_covered\":" << (na_lk_verified ? "true" : "false")
               << ",\"na_l_gt_k\":{\"metrics\":" << diff_json(dna1) << "}"
               << ",\"na_l_lt_k\":{\"metrics\":" << diff_json(dna2) << "}";
            logs.add("synthetic_na3d_vs_cpu_ref", na_ok, no.str());

            // Tiling frame flags: drop_leading_frame=false and/or pad_trailing=false vs CPU reference.
            std::vector<float> got_tff(t_noise_ff.size(), 0.0f), got_tft(t_noise_ft.size(), 0.0f), got_ttf(t_noise_tf.size(), 0.0f);
            runner.forward_with_noise(t_latent, t_noise_ff, got_tff, tile_grid, false, false);
            runner.forward_with_noise(t_latent, t_noise_ft, got_tft, tile_grid, false, true);
            runner.forward_with_noise(t_latent, t_noise_tf, got_ttf, tile_grid, true, false);
            const DiffStats dtff = compare_f32(got_tff, ref_tff), dtft = compare_f32(got_tft, ref_tft), dttf = compare_f32(got_ttf, ref_ttf);
            nan_inf_total += dtff.nan_inf_count + dtft.nan_inf_count + dttf.nan_inf_count;
            const bool tile_ok = diff_within(dtff, 0.05, 0.25) && diff_within(dtft, 0.05, 0.25) && diff_within(dttf, 0.05, 0.25);
            std::ostringstream to;
            to << "\"ff_metrics\":" << diff_json(dtff) << ",\"ft_metrics\":" << diff_json(dtft)
               << ",\"tf_metrics\":" << diff_json(dttf);
            logs.add("synthetic_tiling_flags_vs_cpu_ref", tile_ok, to.str());

            // Fail-closed guards on host spans, shapes, limits and constructor options (none queues a kernel).
            std::vector<float> good_rgb(main_rgb_n, 0.0f);
            const bool g_noise_mismatch = throws_invalid([&] {
                runner.forward_with_noise(main_latent, std::span<const float>(main_noise.data(), main_noise.size() - 16), good_rgb, main_grid, true, true);
            });
            const bool g_rgb_size = throws_invalid([&] {
                runner.forward_with_noise(main_latent, std::span<const float>(main_noise.data(), main_rgb_n - 1),
                                          std::span<float>(good_rgb.data(), main_rgb_n - 1), main_grid, true, true);
            });
            const bool g_lat_size = throws_invalid([&] {
                runner.forward_with_noise(std::span<const float>(main_latent.data(), main_latent.size() - 1), main_noise, good_rgb, main_grid, true, true);
            });
            const bool g_null_spans = throws_invalid([&] {
                runner.forward_with_noise(std::span<const float>{}, std::span<const float>{}, std::span<float>{}, main_grid, true, true);
            });
            const lx::Ltx25LatentGrid over_h{2, 4, 2}, over_f{4, 2, 2};
            const size_t over_h_lat_n = static_cast<size_t>(over_h.cells()) * cfg.in_channels;
            const size_t over_f_lat_n = static_cast<size_t>(over_f.cells()) * cfg.in_channels;
            std::vector<float> over_h_lat(over_h_lat_n, 0.5f), over_f_lat(over_f_lat_n, 0.5f);
            std::vector<float> over_h_rgb(lx::Ltx25VideoVaeShape(cfg, over_h, true, true).rgb_elems(cfg), 0.0f);
            std::vector<float> over_f_rgb(lx::Ltx25VideoVaeShape(cfg, over_f, true, true).rgb_elems(cfg), 0.0f);
            const bool g_over_limit_h = throws_invalid([&] {
                runner.forward(over_h_lat, 42ULL, over_h_rgb, over_h, true, true);
            });
            const bool g_over_limit_f = throws_invalid([&] {
                runner.forward(over_f_lat, 42ULL, over_f_rgb, over_f, true, true);
            });
            const bool g_zero_grid = throws_invalid([&] {
                lx::Ltx25VideoVaeShape s(cfg, {0, 2, 2}, true, true);
                (void)s;
            }) && throws_invalid([&] { runner.forward(main_latent, 1ULL, good_rgb, {0, 2, 2}); });
            const bool g_neg_grid = throws_invalid([&] {
                lx::Ltx25VideoVaeShape s(cfg, {-1, 2, 2}, true, true);
                (void)s;
            }) && throws_invalid([&] { runner.forward(main_latent, 1ULL, good_rgb, {2, -3, 2}); });
            const bool g_bad_chunk_size_ctor = throws_invalid([&] {
                lx::Ltx25VideoVaeOptions o; o.upload_chunk = 0;
                lx::Ltx25VideoVaeRunner bad(q, file, limits, cfg, o);
            }) && throws_invalid([&] {
                lx::Ltx25VideoVaeOptions o; o.upload_chunk = 100;       // not a multiple of 64
                lx::Ltx25VideoVaeRunner bad(q, file, limits, cfg, o);
            }) && throws_invalid([&] {
                lx::Ltx25VideoVaeOptions o; o.upload_chunk = (size_t{16} << 20) + 64;   // above 16 MiB
                lx::Ltx25VideoVaeRunner bad(q, file, limits, cfg, o);
            }) && throws_invalid([&] {
                lx::Ltx25VideoVaeOptions o; o.upload_chunk = 64;        // below one row of pixel patches
                lx::Ltx25VideoVaeRunner bad(q, file, limits, cfg, o);
            });
            const bool g_bad_chunk_tokens = throws_invalid([&] {
                lx::Ltx25VideoVaeOptions o; o.chunk_tokens = 0;
                lx::Ltx25VideoVaeRunner bad(q, file, limits, cfg, o);
            });
            q.wait_and_throw();
            const bool guards_ok = g_noise_mismatch && g_rgb_size && g_lat_size && g_null_spans &&
                                   g_over_limit_h && g_over_limit_f && g_zero_grid && g_neg_grid &&
                                   g_bad_chunk_size_ctor && g_bad_chunk_tokens;
            std::ostringstream go;
            go << "{\"noise_size\":" << (g_noise_mismatch ? "true" : "false")
               << ",\"rgb_size\":" << (g_rgb_size ? "true" : "false")
               << ",\"latent_size\":" << (g_lat_size ? "true" : "false")
               << ",\"null_spans\":" << (g_null_spans ? "true" : "false")
               << ",\"over_limit_h\":" << (g_over_limit_h ? "true" : "false")
               << ",\"over_limit_f\":" << (g_over_limit_f ? "true" : "false")
               << ",\"zero_grid\":" << (g_zero_grid ? "true" : "false")
               << ",\"negative_grid\":" << (g_neg_grid ? "true" : "false")
               << ",\"bad_upload_chunk\":" << (g_bad_chunk_size_ctor ? "true" : "false")
               << ",\"bad_chunk_tokens\":" << (g_bad_chunk_tokens ? "true" : "false") << '}';
            logs.add("video_vae_fail_closed_guards", guards_ok, "\"guard_results\":" + go.str());
        }
        // Standard runner destroyed and drained above; now chunked staging runner with small legal upload_chunk.
        {
            lx::SingleSafetensorsFile file(st_path);
            lx::Ltx25VideoVaeOptions copts;
            copts.upload_chunk = 32768;                 // 32 KiB: multi-chunk weight upload and small H2D/D2H staging
            copts.chunk_tokens = 1024;                  // multi-slice launches as well
            copts.vram_reserve_bytes = uint64_t{1} << 30;
            lx::Ltx25VideoVaeRunner crun(q, file, limits, cfg, copts);
            std::vector<float> got_chunk(main_rgb_n, 0.0f);
            crun.forward_with_noise(main_latent, main_noise, got_chunk, main_grid, true, true);
            const DiffStats dc = compare_f32(got_chunk, ref_main);
            const DiffStats ds = compare_f32(got_chunk, main_gpu_ref_pass);
            nan_inf_total += dc.nan_inf_count + ds.nan_inf_count;
            const bool vs_std_tight = ds.bitwise_equal || diff_within(ds, 0.01, 0.05);
            logs.add("synthetic_chunked_staging_vs_cpu_ref", diff_within(dc, 0.05, 0.25) && vs_std_tight,
                     std::string("\"cpu_ref_metrics\":") + diff_json(dc) + ",\"vs_standard_metrics\":" + diff_json(ds));
            q.wait_and_throw();
        }
        q.wait_and_throw();
    }

    const RssSample rss = rss_mon.finish();
    logs.add("vmhwm_within_2_5gib_cap", rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes);

    std::ostringstream os;
    os << pass_common_prefix_json(h.device_index, h.bdf, kMode1Name, decoder_tensors, ignored_encoder)
       << ",\"video_vae_ms\":" << finite_or_null(video_vae_ms)
       << ",\"synthetic_config\":{\"in_channels\":" << cfg.in_channels
       << ",\"stage_channels\":" << int_vec_json(cfg.stage_channels)
       << ",\"head_dim\":" << cfg.head_dim << '}'
       << ",\"synthetic_full_decoder_summary\":" << main_gpu_summary;
    std::string body = os.str();
    body += tail_common_json(exact_repeat_bitwise, exact_repeat_sha_equal, hashes, nan_inf_total, rss, logs);
    if (!h.json_out.empty()) write_json_atomic(h.json_out, body);

    const bool hwm_ok = rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    const bool pass = logs.all_ok() && exact_repeat_bitwise && exact_repeat_sha_equal &&
                      hwm_ok && nan_inf_total == 0 && std::isfinite(video_vae_ms) && video_vae_ms > 0.0;
    std::cout << "MODE1_RESULT ok=" << (pass ? 1 : 0) << " video_vae_ms=" << video_vae_ms
              << " vmhwm_bytes=" << rss.hwm_bytes << " checks_pass=" << logs.pass_count
              << " checks_fail=" << logs.fail_count << std::endl;
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// Mode 2: live published LTX 2.5 video VAE weights on [1,128,19,8,8] -> [1,3,145,256,256], dedicated context.
// ---------------------------------------------------------------------------------------------------------------------
int run_mode2(const HarnessContext& h) {
    require(is_strict_canonical_bdf(h.bdf) && pci_bdf_of(h.dev) == h.bdf, "Mode 2 device BDF changed before run");

    // Pin ALL published Ltx25VideoVaeConfig fields against default Ltx25VideoVaeConfig{} BEFORE allocating anything on GPU.
    const lx::Ltx25VideoVaeConfig pub;
    size_t decoder_tensors = 0, ignored_encoder = 0;
    uint64_t schema_bytes = 0;
    {
        lx::SingleSafetensorsFile file(h.video_vae);
        const lx::Ltx25VideoVaeConfig parsed = lx::ltx25_video_vae_config_from_metadata(file);
        parsed.validate();
        require(configs_equal(parsed, pub), "live video VAE metadata config differs from published defaults");
        // Also pin explicit published field values directly (independent of the header's defaults drifting).
        require(pub.in_channels == 128 && pub.out_channels == 3 && pub.patch_size == 4 && pub.head_dim == 64 &&
                pub.stage_channels == std::vector<int>({2048, 1024, 512, 512, 256}) &&
                pub.stage_depths == std::vector<int>({4, 6, 4, 2, 8}) &&
                pub.stage_kernels == std::vector<std::array<int, 3>>({{3, 7, 7}, {3, 7, 7}, {3, 5, 5}, {3, 5, 5}, {11, 11, 11}}) &&
                pub.upsamples == std::vector<lx::Ltx25VaeUpsample>({{{1, 2, 2}, 2}, {{2, 1, 1}, 2}, {{2, 2, 2}, 1}, {{2, 2, 2}, 2}}) &&
                pub.stage5_kernel == (std::array<int, 3>{11, 11, 11}) && pub.t_emb_dim == 384 &&
                pub.inference_steps == 1 && pub.timestep_scale == 1000.0 && pub.output == lx::Ltx25VaeOutput::X0 &&
                pub.norm_eps == 1e-6f && pub.rope_base == 10000.0,
                "header default Ltx25VideoVaeConfig does not equal the published LTX 2.5 video VAE config");
        const lx::Ltx25FileReport rep = lx::check_ltx25_video_vae_schema(file, pub);
        require(rep.tensors == kExpectedDecoderTensors && rep.ignored == kExpectedIgnoredEncoder &&
                lx::ltx25_video_vae_tensors(pub).size() == kExpectedDecoderTensors,
                "live video VAE schema is not 312 decoder tensors + 84 ignored encoder tensors");
        decoder_tensors = rep.tensors;
        ignored_encoder = rep.ignored;
        schema_bytes = rep.bytes;
    }

    // Verify output shape [1,3,145,256,256] via Ltx25VideoVaeShape BEFORE allocating.
    const lx::Ltx25VideoVaeShape live_shape(pub, kLiveLatentGrid, true, true);
    require(live_shape.frames == 145 && live_shape.height == 256 && live_shape.width == 256 &&
            pub.out_channels == 3 && live_shape.rgb_elems(pub) == size_t{1} * 3 * 145 * 256 * 256,
            "live Ltx25VideoVaeShape does not yield [1,3,145,256,256]");
    const size_t out_n = live_shape.rgb_elems(pub);
    const size_t lat_n = static_cast<size_t>(kLiveLatentGrid.cells()) * static_cast<size_t>(pub.in_channels);
    const std::vector<float> latent = random_f32(lat_n, 1.2f, h.seed ^ 0x5151ULL);
    const std::vector<float> noise = random_f32(out_n, 1.0f, h.seed ^ 0x7171ULL);

    RssMonitor rss_mon;
    CheckLog logs;
    uint64_t nan_inf_total = 0;
    bool exact_repeat_bitwise = true, exact_repeat_sha_equal = false;
    PassHashes hashes;

    double load_s = 0.0, pre_diff_ms = 0.0, diff_ms = 0.0, total_wall_ms = 0.0, upload_ms = 0.0, download_ms = 0.0;
    double out_rms = 0.0;
    std::string warm_sha;
    uint64_t device_bytes = 0, free_at_start = 0, free_before = 0, free_after_load = 0, free_after_destroy = 0, vram_delta = 0;

    const auto require_free_vram_bytes = [&](const char* label) -> uint64_t {
        const auto v = free_vram_bytes(h.dev);
        require(v.has_value(), std::string("free VRAM telemetry unavailable at ") + label);
        return *v;
    };
    free_at_start = require_free_vram_bytes("mode2_start");
    free_before = require_free_vram_bytes("before_load");

    {
        // Single-card dedicated context with in-order queue and PostFreeDrain; everything inside is destroyed before exit.
        sycl::context ctx(h.dev);
        sycl::queue q(ctx, h.dev, sycl::property::queue::in_order{});
        require(pci_bdf_of(q.get_device()) == h.bdf, "Mode 2 post-context queue BDF mismatch");
        require(q.is_in_order(), "Mode 2 queue must be in-order");
        lx::PostFreeDrain post_free;
        post_free.armed = true;

        {
            lx::SingleSafetensorsFile file(h.video_vae);
            lx::Ltx25VideoVaeOptions opts;
            opts.vram_reserve_bytes = uint64_t{1} << 30;
            using Clock = std::chrono::steady_clock;
            const auto t_load0 = Clock::now();
            lx::Ltx25VideoVaeRunner runner(q, file, kLiveLatentGrid, pub, opts);
            q.wait_and_throw();
            const auto t_load1 = Clock::now();
            load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
            free_after_load = require_free_vram_bytes("after_load");
            vram_delta = positive_delta(free_before, free_after_load);
            device_bytes = runner.device_bytes();
            require(runner.report().tensors == decoder_tensors && runner.report().ignored == ignored_encoder,
                    "live GPU runner schema report mismatch");

            std::vector<float> warm(out_n, 0.0f);
            runner.forward_with_noise(latent, noise, warm, kLiveLatentGrid, true, true, nullptr);
            warm_sha = sha256_f32(warm);
            nan_inf_total += count_nonfinite_f32(warm);
            warm.clear();
            warm.shrink_to_fit();

            std::vector<float> cur(out_n, 0.0f), ref_pass;
            std::vector<double> t_ctx, t_diff, t_wall, t_up, t_down;
            for (int i = 0; i < 5; ++i) {
                lx::Ltx25VideoVaeTimings t;
                const auto t0 = Clock::now();
                runner.forward_with_noise(latent, noise, cur, kLiveLatentGrid, true, true, i < 3 ? &t : nullptr);
                const auto t1 = Clock::now();
                const double wall = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (i < 3) {
                    t_ctx.push_back(t.context_ms);
                    t_diff.push_back(t.diffusion_ms);
                    t_wall.push_back(wall);
                    t_up.push_back(t.upload_ms);
                    t_down.push_back(t.download_ms);
                }
                hashes.maps[static_cast<size_t>(i)]["rgb_frames"] = sha256_f32(cur);
                nan_inf_total += count_nonfinite_f32(cur);
                if (i == 0) {
                    ref_pass = cur;
                    out_rms = rms_f32(cur);
                } else {
                    exact_repeat_bitwise = exact_repeat_bitwise && bitwise_equal_f32(cur, ref_pass);
                }
            }
            q.wait_and_throw();
            exact_repeat_sha_equal = hashes.all_identical();
            const auto mean_of = [](const std::vector<double>& v) {
                double s = 0.0;
                for (double x : v) s += x;
                return v.empty() ? 0.0 : s / static_cast<double>(v.size());
            };
            pre_diff_ms = mean_of(t_ctx);
            diff_ms = mean_of(t_diff);
            total_wall_ms = mean_of(t_wall);
            upload_ms = mean_of(t_up);
            download_ms = mean_of(t_down);
            ref_pass.clear();
            ref_pass.shrink_to_fit();
        }
        q.wait_and_throw();
    }
    // Context, queue, runner and file are all destroyed and PostFreeDrain has paused after frees.
    free_after_destroy = require_free_vram_bytes("after_destroy");
    const uint64_t freed = positive_delta(free_after_destroy, free_after_load);
    const bool vram_released =
        vram_delta > 0 && freed > 0 && free_after_destroy > free_after_load &&
        static_cast<unsigned __int128>(freed) * 100u >= static_cast<unsigned __int128>(vram_delta) * 85u &&
        free_after_destroy + (uint64_t{128} << 20) >= free_before;

    logs.add("live_video_vae_schema_312_decoder_84_ignored",
             decoder_tensors == kExpectedDecoderTensors && ignored_encoder == kExpectedIgnoredEncoder &&
             schema_bytes > 0 && device_bytes > 0,
             "\"schema_bytes\":" + std::to_string(schema_bytes) +
             ",\"device_bytes\":" + std::to_string(device_bytes));
    logs.add("live_video_vae_output_finite_nonzero",
             nan_inf_total == 0 && std::isfinite(out_rms) && out_rms > 0.0 &&
             std::isfinite(load_s) && load_s > 0.0 &&
             std::isfinite(pre_diff_ms) && pre_diff_ms > 0.0 &&
             std::isfinite(diff_ms) && diff_ms > 0.0 &&
             std::isfinite(total_wall_ms) && total_wall_ms > 0.0 &&
             std::isfinite(upload_ms) && upload_ms > 0.0 && std::isfinite(download_ms) && download_ms > 0.0,
             "\"rms\":" + finite_or_null(out_rms));
    logs.add("live_video_vae_vram_released", vram_released,
             "\"delta\":" + std::to_string(vram_delta) +
             ",\"freed\":" + std::to_string(freed) +
             ",\"free_at_start\":" + std::to_string(free_at_start) +
             ",\"free_before\":" + std::to_string(free_before) +
             ",\"free_after_load\":" + std::to_string(free_after_load) +
             ",\"free_after_destroy\":" + std::to_string(free_after_destroy));
    logs.add("live_exact_repeat_bitwise_across_5_passes", exact_repeat_bitwise);
    logs.add("live_all_five_contract_passes_sha256_identical", exact_repeat_sha_equal);

    const RssSample rss = rss_mon.finish();
    logs.add("vmhwm_within_2_5gib_cap", rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes);

    std::ostringstream os;
    os << pass_common_prefix_json(h.device_index, h.bdf, kMode2Name, decoder_tensors, ignored_encoder)
       << ",\"video_vae_load_s\":" << finite_or_null(load_s)
       << ",\"pre_diffusion_ms\":" << finite_or_null(pre_diff_ms)
       << ",\"diffusion_ms\":" << finite_or_null(diff_ms)
       << ",\"video_vae_total_ms\":" << finite_or_null(total_wall_ms)
       << ",\"upload_ms\":" << finite_or_null(upload_ms)
       << ",\"download_ms\":" << finite_or_null(download_ms)
       << ",\"video_output\":{\"shape\":[1,3," << live_shape.frames << ',' << live_shape.height << ',' << live_shape.width
       << "],\"rms\":" << finite_or_null(out_rms)
       << ",\"warmup_sha256\":" << json_escape(warm_sha) << '}'
       << ",\"vram\":{\"delta_bytes\":" << vram_delta
       << ",\"freed_bytes\":" << freed
       << ",\"free_vram_at_start_bytes\":" << free_at_start
       << ",\"free_before_bytes\":" << free_before
       << ",\"free_after_load_bytes\":" << free_after_load
       << ",\"free_after_destroy_bytes\":" << free_after_destroy << '}';
    std::string body = os.str();
    body += tail_common_json(exact_repeat_bitwise, exact_repeat_sha_equal, hashes, nan_inf_total, rss, logs);
    if (!h.json_out.empty()) write_json_atomic(h.json_out, body);

    const bool hwm_ok = rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    const bool pass = logs.all_ok() && exact_repeat_bitwise && exact_repeat_sha_equal && vram_released &&
                      hwm_ok && nan_inf_total == 0 && std::isfinite(out_rms) && out_rms > 0.0;
    std::cout << "MODE2_RESULT ok=" << (pass ? 1 : 0) << " load_s=" << load_s
              << " pre_diffusion_ms=" << pre_diff_ms << " diffusion_ms=" << diff_ms
              << " total_ms=" << total_wall_ms << " vmhwm_bytes=" << rss.hwm_bytes
              << " checks_pass=" << logs.pass_count << " checks_fail=" << logs.fail_count << std::endl;
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// --hd64-oracle, part 1: both head_dim-64 attention kernels on the same inputs, against an independent CPU reference.
// ---------------------------------------------------------------------------------------------------------------------
constexpr int kHd64 = 64;
constexpr double kNa3dRelL2 = 0.01, kNa3dMaxAbs = 0.05;             // each kernel against the CPU, and against each other
constexpr double kDecoderRelL2 = 0.05, kDecoderMaxAbs = 0.25;       // the bounds Mode 1 holds the whole decoder to
constexpr const char* kDecoderToleranceNote =
    "Full 24-block BF16 decoder uses Mode-1 0.05/0.25 bound; direct Na3dXmx64Kernel cases enforce strict 0.01/0.05";

struct Na3dCase {
    const char* name;
    std::array<int, 3> grid;        // frames, height, width
    int heads;
    std::array<int, 3> kernel;

    size_t tokens() const { return static_cast<size_t>(grid[0]) * static_cast<size_t>(grid[1]) * static_cast<size_t>(grid[2]); }
    size_t elems() const { return tokens() * static_cast<size_t>(heads) * kHd64; }
    std::array<int, 3> window() const { return {std::min(kernel[0], grid[0]), std::min(kernel[1], grid[1]), std::min(kernel[2], grid[2])}; }
};

// Odd heights and widths, so that the 2 x 4 query tiles of the XMX kernel have a tail on both axes. The third case also clips a
// window to the grid (5 frames to 3).
constexpr std::array<Na3dCase, 3> kNa3dCases = {{{"t3_h5_w7_k3x5x5", {3, 5, 7}, 2, {3, 5, 5}},
                                                 {"t4_h9_w11_k3x5x5", {4, 9, 11}, 2, {3, 5, 5}},
                                                 {"t3_h7_w9_k5x5x5", {3, 7, 9}, 2, {5, 5, 5}}}};

struct Na3dInputs {
    std::vector<uint16_t> q, k, v;      // BF16 [tokens][heads][64]
};

// The amplitudes change with the token and the channel, so that a query or a key read from the wrong place shows. Scores have a
// standard deviation near 2.5: neither uniform weights nor a single winner.
Na3dInputs na3d_inputs(const Na3dCase& c, uint64_t seed) {
    Na3dInputs in;
    uint64_t rng = seed;
    const size_t per_token = static_cast<size_t>(c.heads) * kHd64;
    for (size_t i = 0; i < c.elems(); ++i) {
        const float token = static_cast<float>(i / per_token) / static_cast<float>(c.tokens()), channel = static_cast<float>(i % kHd64) / kHd64;
        in.q.push_back(lx::f32_to_bf16(uniform_signed(rng) * (0.7f + 0.5f * token)));
        in.k.push_back(lx::f32_to_bf16(uniform_signed(rng) * (1.2f - 0.4f * token)));
        in.v.push_back(lx::f32_to_bf16(uniform_signed(rng) * (0.5f + 0.4f * channel) + 0.4f * (token - 0.5f)));
    }
    return in;
}

// softmax(q k^T) v over the window, written from the definition: no code shared with the kernels or with Ltx25VideoVaeCpuOps.
// Reads the exact BF16 inputs, sums in FP64 and returns FP32 that was never rounded to BF16. Q already carries the 1 / sqrt(64).
std::vector<float> na3d_cpu_reference(const Na3dCase& c, const Na3dInputs& in) {
    const auto widen = [](const std::vector<uint16_t>& x) {
        std::vector<float> out;
        for (const uint16_t e : x) out.push_back(lx::bf16_to_f32(e));
        return out;
    };
    const std::vector<float> q = widen(in.q), k = widen(in.k), v = widen(in.v);
    const auto [T, H, W] = c.grid;
    const std::array<int, 3> n = c.window();
    // Exactly n consecutive keys, centered on the query where the grid allows it.
    const auto first_key = [](int at, int keys, int length) { return std::clamp(at - keys / 2, 0, length - keys); };
    const auto row = [&](int t, int h, int w, int head) {
        return (static_cast<size_t>((t * H + h) * W + w) * static_cast<size_t>(c.heads) + static_cast<size_t>(head)) * kHd64;
    };
    std::vector<float> out(c.elems());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w)
                for (int head = 0; head < c.heads; ++head) {
                    const float* query = q.data() + row(t, h, w, head);
                    std::vector<size_t> keys;
                    for (int a = 0; a < n[0]; ++a)
                        for (int b = 0; b < n[1]; ++b)
                            for (int d = 0; d < n[2]; ++d)
                                keys.push_back(row(first_key(t, n[0], T) + a, first_key(h, n[1], H) + b, first_key(w, n[2], W) + d, head));
                    std::vector<double> weight;
                    for (const size_t key : keys) {
                        double s = 0.0;
                        for (size_t i = 0; i < kHd64; ++i) s += double{query[i]} * k[key + i];
                        weight.push_back(s);
                    }
                    const double top = *std::max_element(weight.begin(), weight.end());
                    double sum = 0.0;
                    for (double& e : weight) sum += e = std::exp(e - top);
                    for (size_t i = 0; i < kHd64; ++i) {
                        double acc = 0.0;
                        for (size_t j = 0; j < keys.size(); ++j) acc += weight[j] * v[keys[j] + i];
                        out[row(t, h, w, head) + i] = static_cast<float>(acc / sum);
                    }
                }
    return out;
}

// NaN and Inf are counted over both arrays; rel_l2 and max_abs cover the elements that are finite in both.
struct OracleDiff {
    double rel_l2 = 0.0, max_abs = 0.0;
    uint64_t count = 0, nan_count = 0, inf_count = 0, differing = 0;
    bool zero_reference = false;        // then rel_l2 is 0 for an exact match and null otherwise

    bool within(double rel, double abs) const {
        return count > 0 && nan_count == 0 && inf_count == 0 && std::isfinite(rel_l2) && std::isfinite(max_abs) && rel_l2 <= rel && max_abs <= abs;
    }
    std::string json() const {
        return "{\"rel_l2\":" + finite_or_null(rel_l2) + ",\"max_abs\":" + finite_or_null(max_abs) + ",\"nan_count\":" + std::to_string(nan_count) +
               ",\"inf_count\":" + std::to_string(inf_count) + ",\"differing_elements\":" + std::to_string(differing) +
               ",\"count\":" + std::to_string(count) + ",\"zero_reference\":" + (zero_reference ? "true" : "false") + '}';
    }
};

OracleDiff oracle_diff(const std::vector<float>& got, const std::vector<float>& want) {
    require(got.size() == want.size() && !got.empty(), "oracle_diff: sizes differ or are zero");
    OracleDiff d;
    d.count = got.size();
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const bool nan = std::isnan(got[i]) || std::isnan(want[i]), inf = std::isinf(got[i]) || std::isinf(want[i]);
        d.nan_count += nan;
        d.inf_count += inf;
        d.differing += nan || got[i] != want[i];
        if (nan || inf) continue;
        const double e = double{got[i]} - double{want[i]};
        err += e * e;
        ref += double{want[i]} * double{want[i]};
        d.max_abs = std::max(d.max_abs, std::abs(e));
    }
    d.rel_l2 = relative_l2(err, ref, d.max_abs);
    d.zero_reference = ref == 0.0;
    return d;
}

std::string bool_json(bool b) { return b ? "true" : "false"; }

class Na3dBench {
public:
    using Xmx = lx::vae_gpu::Na3dXmx64Kernel;
    using Spmd = lx::vae_gpu::Na3dKernel<2>;

    Na3dBench(sycl::queue& queue, const Na3dCase& c, const Na3dInputs& in)
        : q_(queue), c_(c), query_(queue, c.elems()), key_(queue, c.elems()), value_(queue, c.elems()), out_(queue, c.elems() + 2 * kGuard) {
        for (const auto& [dst, src] : {std::pair{&query_, &in.q}, std::pair{&key_, &in.k}, std::pair{&value_, &in.v}}) {
            require(src->size() == c.elems(), "NA3D input has the wrong size");
            lx::ScopedHostStage<uint16_t> host(src->size(), {&q_});     // outlives a copy whose wait throws
            std::copy(src->begin(), src->end(), host.vec().begin());
            q_.memcpy(dst->get(), host.data(), host.size() * 2);
            q_.wait_and_throw();
        }
        require(qkv_bits() % 64 == 0, "Q, K and V must be 64-byte aligned");
        // The least alignment the XMX kernel accepts, not the 64 bytes the decoder happens to give it.
        require(out_bits() % 16 == 0 && out_bits() % 64 != 0, "the output must be 16-byte but not 64-byte aligned");
    }

    // Runs one kernel in launches of `frames` frames. The whole output is poisoned again before every launch and read back after it, so
    // that a write outside the slice shows wherever it lands: in a guard, or in an earlier or a later slice, whatever value it has.
    std::vector<uint16_t> run(bool xmx, int frames) {
        std::vector<uint16_t> result(c_.elems(), kUnwritten);
        lx::ScopedHostStage<uint16_t> host(out_.size(), {&q_});
        const size_t per_token = static_cast<size_t>(c_.heads) * kHd64;
        lx::detail::each_vae_slice(c_.grid, frames, [&](const lx::Ltx25VaeSlice& s) {
            std::fill(host.vec().begin(), host.vec().end(), kUnwritten);
            q_.memcpy(out_.get(), host.data(), host.size() * 2);
            q_.wait_and_throw();
            uint16_t* const out = out_.get() + kGuard + s.first * per_token;
            if (xmx) launch_xmx(s, out);
            else launch_spmd(s, out);
            q_.wait_and_throw();
            q_.memcpy(host.data(), out_.get(), host.size() * 2);
            q_.wait_and_throw();
            const auto untouched = [](uint16_t e) { return e == kUnwritten; };
            const auto begin = host.vec().cbegin() + static_cast<std::ptrdiff_t>(kGuard + s.first * per_token);
            const auto end = begin + static_cast<std::ptrdiff_t>(s.rows * per_token);
            outside_ok_ = outside_ok_ && std::all_of(host.vec().cbegin(), begin, untouched) && std::all_of(end, host.vec().cend(), untouched);
            std::copy(begin, end, result.begin() + static_cast<std::ptrdiff_t>(s.first * per_token));
        });
        return result;
    }

    bool outside_ok() const { return outside_ok_; }     // no launch wrote outside its slice
    int admitted() const { return admitted_; }
    uintptr_t qkv_bits() const {
        return reinterpret_cast<uintptr_t>(query_.get()) | reinterpret_cast<uintptr_t>(key_.get()) | reinterpret_cast<uintptr_t>(value_.get());
    }
    uintptr_t out_bits() const { return reinterpret_cast<uintptr_t>(out_.get() + kGuard); }

private:
    static constexpr int kGuard = 72;                   // 144 bytes: 16-byte aligned, not 64
    static constexpr uint16_t kUnwritten = 0x7FC1;      // a NaN that no kernel writes: a skipped element counts as NaN

    void launch_xmx(const lx::Ltx25VaeSlice& s, uint16_t* out) {
        const std::array<int, 3> n = c_.window();
        require(lx::ltx25_na3d_use_xmx(kHd64, n[2], s, qkv_bits(), reinterpret_cast<uintptr_t>(out)) == true,
                "ltx25_na3d_use_xmx() refuses a launch this oracle needs");
        ++admitted_;
        const size_t per_frame = static_cast<size_t>(c_.grid[1]) * static_cast<size_t>(c_.grid[2]);
        const lx::Ltx25Na3dGrid g = lx::ltx25_na3d_grid(c_.heads, s);
        const auto bits = [](const lx::DevAlloc<uint16_t>& a) { return reinterpret_cast<const Xmx::bf*>(a.get()); };
        q_.parallel_for(sycl::nd_range<3>({g.global[0], g.global[1], g.global[2]}, {g.local[0], g.local[1], g.local[2]}),
                        Xmx{{}, bits(query_), bits(key_), bits(value_), out, static_cast<int>(s.first / per_frame), static_cast<int>(s.rows / per_frame),
                            c_.heads, c_.grid[0], c_.grid[1], c_.grid[2], n[0], n[1], n[2]});
    }
    void launch_spmd(const lx::Ltx25VaeSlice& s, uint16_t* out) {
        const std::array<int, 3> n = c_.window();
        const uint32_t heads = static_cast<uint32_t>(c_.heads);
        const auto pairs = [](const lx::DevAlloc<uint16_t>& a) { return reinterpret_cast<const uint32_t*>(a.get()); };
        q_.parallel_for(sycl::nd_range<1>(s.rows * heads * lx::vae_gpu::kHeadWg, lx::vae_gpu::kHeadWg),
                        Spmd{{}, pairs(query_), pairs(key_), pairs(value_), out, static_cast<uint32_t>(s.first), static_cast<uint32_t>(s.rows), heads,
                             kHd64 / 2, c_.grid[0], c_.grid[1], c_.grid[2], n[0], n[1], n[2]});
    }

    sycl::queue& q_;
    const Na3dCase& c_;
    lx::DevAlloc<uint16_t> query_, key_, value_, out_;
    bool outside_ok_ = true;
    int admitted_ = 0;
};

// Returns the JSON of one case and adds its verdict to `logs`.
std::string run_na3d_case(sycl::queue& q, const Na3dCase& c, uint64_t seed, CheckLog& logs) {
    const Na3dInputs in = na3d_inputs(c, seed);
    const std::vector<float> cpu = na3d_cpu_reference(c, in);
    Na3dBench bench(q, c, in);
    const std::vector<uint16_t> xmx_bits = bench.run(true, c.grid[0]), spmd_bits = bench.run(false, c.grid[0]);
    // Again in launches of one frame, which must not change a bit: every query is computed on its own tile.
    const bool xmx_repeat = bench.run(true, 1) == xmx_bits, spmd_repeat = bench.run(false, 1) == spmd_bits;

    const auto widen = [](const std::vector<uint16_t>& x) {
        std::vector<float> out;
        for (const uint16_t e : x) out.push_back(lx::bf16_to_f32(e));
        return out;
    };
    const auto sha = [](const std::vector<uint16_t>& x) { return json_escape(sha256_hex(x.data(), x.size() * 2)); };
    const std::vector<float> xmx = widen(xmx_bits), spmd = widen(spmd_bits);
    const OracleDiff xmx_cpu = oracle_diff(xmx, cpu), spmd_cpu = oracle_diff(spmd, cpu), xmx_spmd = oracle_diff(xmx, spmd);
    const int launches = 1 + c.grid[0];
    const bool ok = xmx_cpu.within(kNa3dRelL2, kNa3dMaxAbs) && spmd_cpu.within(kNa3dRelL2, kNa3dMaxAbs) && xmx_spmd.within(kNa3dRelL2, kNa3dMaxAbs) &&
                    xmx_repeat && spmd_repeat && bench.outside_ok() && bench.admitted() == launches;
    const std::array<int, 3> n = c.window();
    std::ostringstream os;
    os << "\"grid\":" << k3_json(c.grid) << ",\"heads\":" << c.heads << ",\"head_dim\":" << kHd64 << ",\"kernel\":" << k3_json(c.kernel)
       << ",\"window\":" << k3_json(n) << ",\"tokens\":" << c.tokens() << ",\"qkv_shape\":[" << c.tokens() << ',' << c.heads << ',' << kHd64 << ']'
       << ",\"seed\":" << seed
       << ",\"q_sha256\":" << sha(in.q) << ",\"k_sha256\":" << sha(in.k) << ",\"v_sha256\":" << sha(in.v)
       << ",\"xmx_admission\":{\"kw_eff\":" << n[2] << ",\"qkv_or_mod_64\":" << bench.qkv_bits() % 64 << ",\"out_mod_64\":" << bench.out_bits() % 64
       << ",\"xmx_launches\":" << launches << ",\"admitted\":" << bench.admitted() << '}'
       << ",\"xmx_sha256\":" << sha(xmx_bits) << ",\"spmd_sha256\":" << sha(spmd_bits) << ",\"cpu_sha256\":" << json_escape(sha256_f32(cpu))
       << ",\"xmx_vs_cpu\":" << xmx_cpu.json() << ",\"spmd_vs_cpu\":" << spmd_cpu.json() << ",\"xmx_vs_spmd\":" << xmx_spmd.json()
       << ",\"xmx_one_frame_launches_identical\":" << bool_json(xmx_repeat) << ",\"spmd_one_frame_launches_identical\":" << bool_json(spmd_repeat)
       << ",\"no_write_outside_slice\":" << bool_json(bench.outside_ok());
    logs.add(std::string("na3d_hd64_") + c.name, ok);
    std::cout << "HD64_NA3D " << c.name << " ok=" << ok << " xmx_vs_cpu=" << xmx_cpu.json() << " spmd_vs_cpu=" << spmd_cpu.json()
              << " xmx_vs_spmd=" << xmx_spmd.json() << std::endl;
    return std::string("{\"name\":") + json_escape(c.name) + ",\"ok\":" + bool_json(ok) + ',' + os.str() + '}';
}

// ---------------------------------------------------------------------------------------------------------------------
// --hd64-oracle, part 2: a compact decoder whose every attention takes the XMX kernel.
// ---------------------------------------------------------------------------------------------------------------------
// The published stage depths and strides, hence 312 tensors. 64 channels in the last stage are one head. The last upsample keeps
// 64 channels only with reduction 1; the published 2 would give 32, less than a head.
lx::Ltx25VideoVaeConfig hd64_video_vae_config() {
    lx::Ltx25VideoVaeConfig c = synthetic_video_vae_config();
    c.in_channels = 64;
    c.head_dim = kHd64;
    c.stage_channels = {256, 128, 64, 64, 64};
    c.upsamples.back().reduction = 1;
    c.validate();
    return c;
}

// Stand-in for the runner's operations: walks the decoder graph without launching anything and asks for every attention what the
// runner asks.
struct AdmissionProbe {
    struct Stage {
        std::string name;
        std::array<int, 3> grid, window;
        int heads = 0, launches = 0, admitted = 0, aligned = 0;     // aligned: Q, K, V to 64 bytes and the output to 16
    };
    int head_dim;
    std::vector<Stage> stages;

    using Buffers = lx::Ltx25VaeBuffers<uint16_t, uint32_t>;
    void attention(const lx::Ltx25VaeBlock& b, const lx::Ltx25VaeSlice& s, const Buffers& buf, uint16_t* out) {
        // "decoder.det_stages.2.0.attn.qkv" -> "det_stages.2", "decoder.diff_blocks.3.attn.qkv" -> "diff_blocks"
        const size_t from = b.qkv.name.find('.') + 1, dot = b.qkv.name.find('.', from);
        const std::string name = b.qkv.name.substr(from, (b.qkv.name[from + 1] == 'e' ? b.qkv.name.find('.', dot + 1) : dot) - from);
        std::array<int, 3> window{};
        for (size_t a = 0; a < 3; ++a) window[a] = std::min(b.kernel[a], s.grid[a]);
        if (stages.empty() || stages.back().name != name) stages.push_back({name, s.grid, window, b.dim / head_dim});
        const uintptr_t qkv = reinterpret_cast<uintptr_t>(buf.q) | reinterpret_cast<uintptr_t>(buf.k) | reinterpret_cast<uintptr_t>(buf.v);
        ++stages.back().launches;
        stages.back().admitted += lx::ltx25_na3d_use_xmx(head_dim, window[2], s, qkv, reinterpret_cast<uintptr_t>(out));
        stages.back().aligned += qkv % 64 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0;
    }
    void linear(const lx::Ltx25Conv&, const uint16_t*, uint16_t*, size_t) {}
    void pre_norm(const lx::Ltx25VaeVector&, const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, size_t) {}
    void split_qkv(const lx::Ltx25VaeBlock&, const lx::Ltx25VaeSlice&, const uint16_t*, const Buffers&) {}
    void swiglu(uint16_t*, const uint16_t*, size_t) {}
    void add(uint16_t*, const uint16_t*, size_t) {}
    void shuffle(const lx::Ltx25VaeShuffle&, const uint16_t*, uint16_t*, size_t) {}
    void euler(uint16_t*, const uint16_t*, size_t, float, float) {}
};

struct Admission {
    std::vector<AdmissionProbe::Stage> stages;
    lx::Ltx25VideoVaeMemory memory;     // of the probe's buffers, to be compared with the real runner's
    bool offsets_aligned = false;       // every buffer starts on a 64-byte boundary of its allocation
};

// Card buffers of the runner's sizes, divided as Ltx25VideoVaeRunner's constructor divides them.
Admission probe_admission(sycl::queue& q, const lx::Ltx25VideoVaeConfig& cfg, const lx::Ltx25LatentGrid& grid) {
    const lx::Ltx25VideoVaeNet net(cfg);
    const lx::Ltx25VideoVaeShape cap = lx::ltx25_video_vae_capacity(cfg, grid), shape(cfg, grid, true, true);
    const lx::Ltx25VideoVaeMemory memory = lx::plan_ltx25_video_vae(cfg, cap);
    const lx::DevAlloc<uint16_t> activations(q, static_cast<size_t>(memory.activations / 2));
    const lx::DevAlloc<uint32_t> qkv(q, static_cast<size_t>(memory.qkv / 4));
    AdmissionProbe::Buffers buf;
    buf.latent = activations.get();
    buf.x[0] = activations.get() + cap.latent;
    buf.x[1] = buf.x[0] + cap.x[0];
    buf.work = buf.x[1] + cap.x[1];
    buf.pixels = buf.work + cap.work;
    buf.output = buf.pixels + cap.pixels;
    buf.modulation = activations.get();         // never read
    buf.q = qkv.get();
    buf.k = buf.q + cap.pairs;
    buf.v = buf.k + cap.pairs;
    AdmissionProbe probe{cfg.head_dim, {}};
    const uint16_t* context = lx::run_ltx25_vae_context(probe, net, shape, buf);
    lx::run_ltx25_vae_diffusion(probe, net, shape, context, buf);
    // The runner's allocations are 64-byte aligned too (DevAlloc), so aligned offsets make its addresses aligned as well.
    bool offsets_aligned = true;
    for (const uint16_t* p : {buf.x[0], buf.x[1], buf.work, buf.pixels, buf.output}) offsets_aligned = offsets_aligned && (p - activations.get()) * 2 % 64 == 0;
    for (const uint32_t* p : {buf.k, buf.v}) offsets_aligned = offsets_aligned && (p - qkv.get()) * 4 % 64 == 0;
    return {std::move(probe.stages), memory, offsets_aligned};
}

std::string run_hd64_decoder(sycl::queue& q, uint64_t seed, CheckLog& logs) {
    const lx::Ltx25VideoVaeConfig cfg = hd64_video_vae_config();
    // Stage 1 is 1 x 3 tokens a frame and stage 2 is 2 x 6, so clipped windows and partial query tiles occur in the decoder too.
    const lx::Ltx25LatentGrid grid{2, 1, 3};
    const lx::Ltx25VideoVaeShape shape(cfg, grid, true, true);
    const size_t rgb_n = shape.rgb_elems(cfg);
    const std::vector<float> latent = random_f32(grid.cells() * static_cast<size_t>(cfg.in_channels), 1.0f, seed ^ 0x6401ULL);
    const std::vector<float> noise = random_f32(rgb_n, 1.0f, seed ^ 0x6402ULL);

    const Admission admission = probe_admission(q, cfg, grid);
    const std::vector<AdmissionProbe::Stage>& stages = admission.stages;
    int blocks = 0, launches = 0;
    bool admitted = stages.size() == cfg.stage_channels.size(), aligned = admission.offsets_aligned && !stages.empty();
    std::string stages_json;
    for (const int d : cfg.stage_depths) blocks += d;
    for (const AdmissionProbe::Stage& s : stages) {
        launches += s.launches;
        admitted = admitted && s.launches > 0 && s.admitted == s.launches;
        aligned = aligned && s.aligned == s.launches;
        stages_json += (stages_json.empty() ? "{\"stage\":" : ",{\"stage\":") + json_escape(s.name) + ",\"grid\":" + k3_json(s.grid) + ",\"window\":" +
                       k3_json(s.window) + ",\"heads\":" + std::to_string(s.heads) + ",\"attention_launches\":" + std::to_string(s.launches) +
                       ",\"xmx_admitted\":" + std::to_string(s.admitted) + ",\"buffers_aligned\":" + std::to_string(s.aligned) + '}';
    }
    admitted = admitted && launches >= blocks;
    logs.add("hd64_decoder_every_stage_admits_xmx", admitted);
    require(admitted, "ltx25_na3d_use_xmx() refuses an attention of the head_dim-64 decoder");

    TempSafetensorsFile st("w64a_hd64_video_vae");
    write_synthetic_video_vae(st, cfg);
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    std::vector<float> cpu(rgb_n);
    double cpu_ms = 0.0;
    {
        const lx::SingleSafetensorsFile file(st.path);
        const lx::Ltx25VideoVaeCpuRef ref(file, cfg);
        const auto t0 = Clock::now();
        ref.forward_with_noise(latent, noise, cpu, grid, true, true);
        cpu_ms = ms_since(t0);
    }

    constexpr int kPasses = 3;
    std::vector<float> first;
    std::string hashes, passes_ms;
    std::set<std::string> distinct;
    uint64_t device_bytes = 0;
    bool same_plan = false;
    {
        const lx::SingleSafetensorsFile file(st.path);
        lx::Ltx25VideoVaeRunner runner(q, file, grid, cfg);
        device_bytes = runner.device_bytes();
        const lx::Ltx25VideoVaeMemory &real = runner.memory(), &probed = admission.memory;
        same_plan = real.weights == probed.weights && real.activations == probed.activations && real.qkv == probed.qkv && real.rope == probed.rope;
        for (int i = 0; i < kPasses; ++i) {
            std::vector<float> out(rgb_n);
            const auto t0 = Clock::now();
            runner.forward_with_noise(latent, noise, out, grid, true, true);
            passes_ms += (i ? "," : "") + finite_or_null(ms_since(t0));
            const std::string sha = sha256_f32(out);
            distinct.insert(sha);
            hashes += (i ? "," : "") + json_escape(sha);
            if (i == 0) first = std::move(out);
        }
        q.wait_and_throw();
    }

    aligned = aligned && same_plan;
    const OracleDiff d = oracle_diff(first, cpu);
    const bool strict = d.within(kNa3dRelL2, kNa3dMaxAbs);      // recorded, not enforced: see decoder_tolerance_note
    const bool repeat = distinct.size() == 1, ok = d.within(kDecoderRelL2, kDecoderMaxAbs) && rms_f32(first) > 0.0;
    std::ostringstream os;
    os << "\"config\":{\"in_channels\":" << cfg.in_channels << ",\"head_dim\":" << cfg.head_dim << ",\"stage_channels\":" << int_vec_json(cfg.stage_channels)
       << ",\"stage_depths\":" << int_vec_json(cfg.stage_depths) << ",\"last_upsample_reduction\":" << cfg.upsamples.back().reduction << '}'
       << ",\"latent_shape\":[1," << cfg.in_channels << ',' << grid.frames << ',' << grid.height << ',' << grid.width << ']'
       << ",\"rgb_shape\":[1," << cfg.out_channels << ',' << shape.frames << ',' << shape.height << ',' << shape.width << ']'
       << ",\"seed\":" << seed << ",\"latent_sha256\":" << json_escape(sha256_f32(latent)) << ",\"noise_sha256\":" << json_escape(sha256_f32(noise))
       << ",\"stages\":[" << stages_json << ']'
       << ",\"decoder_xmx_dispatch_proof\":\"admission_inferred\""
       << ",\"admission_scope\":\"the runner's own predicate, over its graph and buffer layout; the runner does not count its launches\""
       << ",\"buffer_alignment\":{\"ok\":" << bool_json(aligned) << ",\"qkv_mod\":64,\"out_mod\":16,\"offsets_64_byte_aligned\":" << bool_json(admission.offsets_aligned)
       << ",\"runner_memory_plan_matches_probe\":" << bool_json(same_plan)
       << ",\"scope\":\"addresses of the probe's buffers; the runner exposes its memory plan but not its addresses\"}"
       << ",\"rel_l2\":" << finite_or_null(d.rel_l2) << ",\"max_abs\":" << finite_or_null(d.max_abs) << ",\"nan_count\":" << d.nan_count
       << ",\"inf_count\":" << d.inf_count << ",\"rel_l2_bound\":" << kDecoderRelL2 << ",\"max_abs_bound\":" << kDecoderMaxAbs
       << ",\"zero_reference\":" << bool_json(d.zero_reference) << ",\"passes_strict_001_005\":" << bool_json(strict)
       << ",\"decoder_tolerance_note\":" << json_escape(kDecoderToleranceNote)
       << ",\"gpu_sha256\":" << json_escape(sha256_f32(first)) << ",\"cpu_sha256\":" << json_escape(sha256_f32(cpu)) << ",\"pass_sha256\":[" << hashes << ']'
       << ",\"repeat_sha256_equal\":" << bool_json(repeat) << ",\"pass_ms\":[" << passes_ms << "],\"cpu_reference_ms\":" << finite_or_null(cpu_ms)
       << ",\"device_bytes\":" << device_bytes;
    logs.add("hd64_decoder_vs_cpu_ref", ok);
    logs.add("hd64_decoder_repeat_sha256_equal", repeat);
    logs.add("hd64_decoder_buffers_aligned", aligned);
    std::cout << "HD64_DECODER ok=" << ok << " passes_strict_001_005=" << strict << " aligned=" << aligned << " repeat=" << repeat << " cpu_ref_ms=" << cpu_ms << " diff=" << d.json() << std::endl;
    return "{\"ok\":" + bool_json(ok && repeat && admitted && aligned) + ',' + os.str() + '}';
}

int run_hd64_oracle(const HarnessContext& h) {
    RssMonitor rss_mon;
    CheckLog logs;
    std::string cases, decoder;
    // Outside the scope below: the frees, the drains and the end of the queue and the context can fail too.
    const auto latch = std::make_shared<lx::AsyncErrorLatch>();
    {
        const sycl::async_handler handler = lx::make_ltx25_async_handler(latch);
        lx::PostFreeDrain post_free;
        post_free.armed = true;
        const sycl::context ctx(h.dev, handler);
        sycl::queue q(ctx, h.dev, handler, sycl::property::queue::in_order{});
        require(pci_bdf_of(q.get_device()) == h.bdf, "hd64 oracle: the queue is on another card");
        for (size_t i = 0; i < kNa3dCases.size(); ++i)
            cases += (i ? "," : "") + run_na3d_case(q, kNa3dCases[i], h.seed ^ (0xA3D0ULL + i), logs);
        decoder = run_hd64_decoder(q, h.seed, logs);
        q.wait_and_throw();
        latch->throw_if_failed("hd64 oracle");
    }
    // Everything on the card is gone. The counter is the process's own, and nothing else has used the card, so it must be zero.
    const uint64_t drain_or_free_failures = lx::g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
    const bool async_ok = !latch->has_error(), teardown_ok = async_ok && drain_or_free_failures == 0;
    logs.add("hd64_teardown_clean", teardown_ok, "\"async_error\":" + (async_ok ? std::string("null") : json_escape(latch->error_message())) +
                                                     ",\"drain_or_free_failures\":" + std::to_string(drain_or_free_failures));
    if (!teardown_ok) std::cerr << "hd64 oracle: teardown failed: drain_or_free_failures=" << drain_or_free_failures << " async_error=" << latch->error_message() << '\n';
    const RssSample rss = rss_mon.finish();
    logs.add("vmhwm_within_2_5gib_cap", rss.hwm_bytes <= kHwmCapBytes);

    const bool pass = logs.all_ok();
    std::ostringstream os;
    os << "{\"mode\":" << json_escape(kHd64Name) << ",\"ok\":" << bool_json(pass) << ",\"bdf\":" << json_escape(h.bdf)
       << ",\"device_index\":" << h.device_index << ",\"device_name\":" << json_escape(h.dev.get_info<sycl::info::device::name>())
       << ",\"driver_version\":" << json_escape(h.dev.get_info<sycl::info::device::driver_version>())
       << ",\"seed\":" << h.seed << ",\"canonical_build_flags\":" << json_escape(kCanonicalBuildFlags)
       << ",\"cpu_reference\":\"exact BF16 inputs, FP64 sums, FP32 result\""
       << ",\"na3d_rel_l2_bound\":" << kNa3dRelL2 << ",\"na3d_max_abs_bound\":" << kNa3dMaxAbs
       << ",\"na3d_cases\":[" << cases << "],\"decoder\":" << decoder << ",\"vmhwm_bytes\":" << rss.hwm_bytes
       << ",\"checks_pass\":" << logs.pass_count << ",\"checks_fail\":" << logs.fail_count << ",\"checks\":" << logs.to_json_array() << "}\n";
    if (!h.json_out.empty()) write_json_atomic(h.json_out, os.str());
    std::cout << "HD64_ORACLE_RESULT ok=" << (pass ? 1 : 0) << " bdf=" << h.bdf << " vmhwm_bytes=" << rss.hwm_bytes << " checks_pass=" << logs.pass_count
              << " checks_fail=" << logs.fail_count << std::endl;
    return pass ? 0 : 1;
}

}  // namespace
