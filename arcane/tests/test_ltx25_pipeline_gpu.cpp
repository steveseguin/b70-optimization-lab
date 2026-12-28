// test_ltx25_pipeline_gpu.cpp — Wave-55 Track B decoupled multi-card pipeline GPU harness (LTX 2.5 Milestone 1C).
//
// Decoupled by design: includes Track A's ltx25_model.hpp (which pulls ltx25_dit.hpp, ltx25_loader.hpp and
// xe2_video_ops.hpp) plus SYCL/Level-Zero headers only. Zero environment-variable reads. Kernel budget < 30.
// Build (orchestrator runs the compiler, never this test script):
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//     -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel \
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models \
//     arcane/tests/test_ltx25_pipeline_gpu.cpp -o /tmp/w55/test_ltx25_pipeline_gpu -ldl
// (-fsycl-device-code-split=per_kernel is required for mixed ESIMD + SPMD translation units on this toolchain.)
//
// CLI (all flags parsed and validated before any context/queue/USM; strict canonical PCI BDF gate on every selected
// card before context creation, exit 3 on BDF mismatch):
//   Mode 1: test_ltx25_pipeline_gpu --device 4 --expect-bdf 0000:a3:00.0 [--json out.json]
//      or:  test_ltx25_pipeline_gpu --devices 4 --expect-bdfs 0000:a3:00.0 [--json out.json]
//   Mode 2: test_ltx25_pipeline_gpu --transformer FILE --devices 0,1,2,3 \
//             --expect-bdfs 0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0 \
//             [--split 10,13,13,12] [--json out.json]
// --json never overwrites a .safetensors path and never aliases --transformer; failure JSON is enabled only after
// CLI validation passes and is written via mkstemp + fsync + rename.

#include "ltx25_model.hpp"
#include "ltx25_dit.hpp"
#include "xe2_video_ops.hpp"

#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define LTX25_PIPE_TEST_HAS_L0 1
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

constexpr uint64_t kHwmCapBytes = 2684354560ULL;          // 2.5 GiB exact host VmHWM cap
constexpr uint64_t kVramReserveBytes = uint64_t{2} << 30; // 2 GiB free-VRAM reserve per card
constexpr double kComfyUi4xB70BaselineS = 5.2415;
constexpr size_t kExpectedTensorCount = 4349;
constexpr size_t kPlannedKernelBudget = 28;
static_assert(kPlannedKernelBudget < 30, "kernel budget must stay strictly below 30");

constexpr const char* kMode1Name = "synthetic_pipeline_2block_dit_and_xmx";
constexpr const char* kMode2Name = "live_4card_full_48block_8plus3_euler";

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
// Self-contained FIPS 180-4 SHA-256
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

    uint64_t current_peak_hwm() const {
        require(!failed_.load(std::memory_order_relaxed), "RSS monitor failed (fail closed)");
        return peak_hwm_.load(std::memory_order_relaxed);
    }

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
// Level-Zero PCI BDF query + strict canonical check (before ANY context/alloc)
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
#if LTX25_PIPE_TEST_HAS_L0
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

// Strict 12-char lowercase canonical PCI BDF dddd:bb:dd.f (fn 0..7, dev 00..1f).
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

// ---------------------------------------------------------------------------
// JSON escaping, atomic write, alias and .safetensors guards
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

void write_json_atomic(const std::string& path, const std::string& text, const std::string& forbid_input = "") {
    require(!path.empty(), "output JSON path must not be empty");
    require(!is_safetensors_path(path), "output JSON path must not target a .safetensors file");
    if (!forbid_input.empty())
        require(!paths_alias(path, forbid_input), "output JSON must not alias input file: " + path);
    std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = ::mkstemp(buf.data());
    require(fd >= 0, "mkstemp failed for temporary output JSON: " + path);
    const std::string tmp(buf.data());
    bool fd_open = true;
    try {
        size_t off = 0;
        while (off < text.size()) {
            const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "write failed for temporary output JSON: " + tmp);
            off += static_cast<size_t>(n);
        }
        require(::fsync(fd) == 0, "fsync failed for temporary output JSON: " + tmp);
        const int crc = ::close(fd);
        fd_open = false;
        require(crc == 0, "close failed for temporary output JSON: " + tmp);
        std::error_code ec;
        std::filesystem::rename(std::filesystem::path(tmp), std::filesystem::path(path), ec);
        require(!ec, "atomic rename of output JSON failed: " + ec.message());
    } catch (...) {
        if (fd_open) (void)::close(fd);
        remove_path_noexcept(tmp);
        throw;
    }
}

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
// Deterministic PRNG, BF16 helpers, diff stats, check log and timing summary
// ---------------------------------------------------------------------------
uint64_t sm64_next(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float uniform_signed(uint64_t& st) {
    const uint32_t u = static_cast<uint32_t>(sm64_next(st) >> 40);
    return (static_cast<float>(u) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

std::vector<uint16_t> make_bf16_bits(uint64_t& rng, size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = vid::f32_to_bf16(uniform_signed(rng) * scale);
    return v;
}

std::vector<float> bf16_bits_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = vid::bf16_to_f32(v[i]);
    return out;
}

uint64_t count_nonfinite_bf16(const std::vector<uint16_t>& bits) {
    uint64_t n = 0;
    for (uint16_t u : bits)
        if ((u & 0x7f80u) == 0x7f80u) ++n;  // exponent all ones: Inf or NaN
    return n;
}

struct DiffStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double cosine = 0.0;
    uint64_t count = 0;
    uint64_t nan_inf_count = 0;
    bool bitwise_equal = false;
};

DiffStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    require(got.size() == ref.size(), "compare_f32 size mismatch");
    DiffStats d;
    d.count = static_cast<uint64_t>(got.size());
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, got2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = got[i], r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++d.nan_inf_count;
            continue;
        }
        const double diff = double(g) - double(r);
        err2 += diff * diff;
        ref2 += double(r) * double(r);
        got2 += double(g) * double(g);
        dot += double(g) * double(r);
        d.max_abs = std::max(d.max_abs, std::abs(diff));
    }
    d.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    d.cosine = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    d.bitwise_equal = (got.size() == ref.size() &&
                       (got.empty() || std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0));
    return d;
}

std::string finite_or_null(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::setprecision(10) << v;
    return os.str();
}

void append_diff_json(std::ostringstream& os, const DiffStats& d) {
    os << "{\"rel_l2\":" << finite_or_null(d.rel_l2) << ",\"max_abs\":" << finite_or_null(d.max_abs)
       << ",\"cosine\":" << finite_or_null(d.cosine) << ",\"count\":" << d.count
       << ",\"nan_inf_count\":" << d.nan_inf_count
       << ",\"bitwise_equal\":" << (d.bitwise_equal ? "true" : "false") << '}';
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
                         d.rel_l2 <= rel_l2_bound && d.max_abs <= max_abs_bound);
        std::ostringstream os;
        os << "\"metrics\":";
        append_diff_json(os, d);
        os << ",\"rel_l2_bound\":" << rel_l2_bound << ",\"max_abs_bound\":" << max_abs_bound;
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

struct MsSummary {
    double mean_ms = 0.0, median_ms = 0.0, min_ms = 0.0, max_ms = 0.0, stdev_ms = 0.0;
};

MsSummary summarize_ms(const std::vector<double>& xs) {
    require(!xs.empty(), "summarize_ms empty");
    MsSummary s;
    double sum = 0.0;
    for (double x : xs) sum += x;
    s.mean_ms = sum / static_cast<double>(xs.size());
    std::vector<double> sorted = xs;
    std::sort(sorted.begin(), sorted.end());
    s.min_ms = sorted.front();
    s.max_ms = sorted.back();
    s.median_ms = (sorted.size() % 2) ? sorted[sorted.size() / 2]
                                      : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]);
    double v = 0.0;
    for (double x : xs) v += (x - s.mean_ms) * (x - s.mean_ms);
    s.stdev_ms = xs.size() > 1 ? std::sqrt(v / static_cast<double>(xs.size() - 1)) : 0.0;
    return s;
}

std::string ms_summary_json(const MsSummary& s) {
    std::ostringstream os;
    os << std::setprecision(10) << "{\"mean_ms\":" << s.mean_ms << ",\"median_ms\":" << s.median_ms
       << ",\"min_ms\":" << s.min_ms << ",\"max_ms\":" << s.max_ms << ",\"stdev_ms\":" << s.stdev_ms << '}';
    return os.str();
}

std::string double_array_json(const std::vector<double>& xs) {
    std::ostringstream os;
    os << std::setprecision(10) << '[';
    for (size_t i = 0; i < xs.size(); ++i) {
        if (i) os << ',';
        os << xs[i];
    }
    os << ']';
    return os.str();
}

lx::DevAlloc<uint16_t> upload_u16(sycl::queue& q, const std::vector<uint16_t>& h) {
    require(!h.empty(), "upload_u16 empty host vector");
    lx::DevAlloc<uint16_t> d(q, h.size());
    const lx::QueueDrain drain(q);
    q.memcpy(d.get(), h.data(), h.size() * sizeof(uint16_t)).wait_and_throw();
    return d;
}

std::vector<uint16_t> download_bits(sycl::queue& q, const uint16_t* d, size_t n) {
    require(d != nullptr && n > 0, "download_bits null or empty");
    std::vector<uint16_t> h(n);
    const lx::QueueDrain drain(q);
    q.memcpy(h.data(), d, n * sizeof(uint16_t)).wait_and_throw();
    return h;
}

// ---------------------------------------------------------------------------
// CLI parsing (all flags parsed and structurally validated before any GPU context)
// ---------------------------------------------------------------------------
struct CliConfig {
    bool help = false;
    bool transformer_set = false;
    std::string transformer;
    std::vector<int> devices;
    std::vector<std::string> expect_bdfs;
    std::vector<int> split;
    std::string json_out;
    uint64_t seed = 20261228ULL;
    bool split_explicit = false;
    bool expect_bdfs_explicit = false;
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

std::vector<std::string> split_csv_strict(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t pos = s.find(',', start);
        const std::string part = (pos == std::string::npos) ? s.substr(start) : s.substr(start, pos - start);
        if (part.empty()) throw CliError("empty CSV element in: " + s);
        out.push_back(part);
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return out;
}

std::vector<int> parse_int_csv_strict(const std::string& s) {
    std::vector<int> out;
    for (const auto& p : split_csv_strict(s)) {
        const long long v = parse_i64_strict(p);
        if (v < 0 || v > std::numeric_limits<int>::max())
            throw CliError("integer out of range in CSV: " + p);
        out.push_back(static_cast<int>(v));
    }
    return out;
}

std::string usage_text() {
    return
        "Usage:\n"
        "  test_ltx25_pipeline_gpu [--device 4 | --devices 4] [--expect-bdf 0000:a3:00.0 | --expect-bdfs 0000:a3:00.0] [--json out.json]\n"
        "  test_ltx25_pipeline_gpu --transformer FILE --devices 0,1,2,3 "
        "--expect-bdfs 0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0 [--split 10,13,13,12] [--json out.json]\n";
}

CliConfig parse_and_validate_cli(int argc, char** argv) {
    CliConfig cfg;
    bool seen_help = false, seen_transformer = false, seen_device = false, seen_devices = false;
    bool seen_expect_bdf = false, seen_expect_bdfs = false, seen_split = false, seen_json = false, seen_seed = false;
    int single_device = 4;
    std::string single_bdf = "0000:a3:00.0";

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
        } else if (a == "--transformer") {
            if (seen_transformer) throw CliError("duplicate --transformer flag");
            seen_transformer = true;
            cfg.transformer = next("--transformer");
            cfg.transformer_set = true;
            if (cfg.transformer.empty()) throw CliError("--transformer must not be empty");
        } else if (a == "--device") {
            if (seen_device) throw CliError("duplicate --device flag");
            seen_device = true;
            const long long v = parse_i64_strict(next("--device"));
            if (v < 0 || v > std::numeric_limits<int>::max()) throw CliError("--device out of range");
            single_device = static_cast<int>(v);
        } else if (a == "--devices") {
            if (seen_devices) throw CliError("duplicate --devices flag");
            seen_devices = true;
            cfg.devices = parse_int_csv_strict(next("--devices"));
        } else if (a == "--expect-bdf") {
            if (seen_expect_bdf) throw CliError("duplicate --expect-bdf flag");
            seen_expect_bdf = true;
            single_bdf = next("--expect-bdf");
        } else if (a == "--expect-bdfs") {
            if (seen_expect_bdfs) throw CliError("duplicate --expect-bdfs flag");
            seen_expect_bdfs = true;
            cfg.expect_bdfs_explicit = true;
            cfg.expect_bdfs = split_csv_strict(next("--expect-bdfs"));
        } else if (a == "--split") {
            if (seen_split) throw CliError("duplicate --split flag");
            seen_split = true;
            cfg.split_explicit = true;
            cfg.split = parse_int_csv_strict(next("--split"));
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

    if (seen_device && seen_devices) throw CliError("refusing both --device and --devices");
    if (seen_expect_bdf && seen_expect_bdfs) throw CliError("refusing both --expect-bdf and --expect-bdfs");
    if (seen_expect_bdf) cfg.expect_bdfs_explicit = true;
    if (!seen_devices) cfg.devices = {single_device};
    if (!seen_expect_bdfs) cfg.expect_bdfs = {single_bdf};

    if (cfg.devices.empty()) throw CliError("--devices must not be empty");
    {
        std::set<int> uniq(cfg.devices.begin(), cfg.devices.end());
        if (uniq.size() != cfg.devices.size()) throw CliError("--devices contains duplicate device index");
    }

    if (seen_json && cfg.json_out.empty()) throw CliError("--json path must not be empty");
    if (!cfg.json_out.empty()) {
        if (is_safetensors_path(cfg.json_out))
            throw CliError("--json must not target a .safetensors file");
        if (!cfg.transformer.empty() && paths_alias(cfg.json_out, cfg.transformer))
            throw CliError("--json output must not alias --transformer input");
    }

    const bool mode2 = !cfg.transformer.empty();
    if (!mode2) {
        if (seen_transformer) throw CliError("internal mode selection inconsistency");
        if (cfg.devices.size() != 1)
            throw CliError("Mode 1 (synthetic) runs on a single card: pass --device 4 or --devices 4");
        if (cfg.split_explicit)
            throw CliError("--split is only valid with --transformer (Mode 2)");
    } else {
        const size_t n = cfg.devices.size();
        if (n < 1 || n > 6) throw CliError("Mode 2 supports 1..6 cards");
        if (!cfg.split_explicit) {
            if (n == 4) cfg.split = {10, 13, 13, 12};
            else if (48 % static_cast<int>(n) == 0) cfg.split.assign(n, 48 / static_cast<int>(n));
            else throw CliError("non-divisible card count requires explicit --split summing to 48");
        }
        if (cfg.split.size() != n)
            throw CliError("--split entry count must equal --devices count");
        int64_t total = 0;
        for (int s : cfg.split) {
            if (s <= 0) throw CliError("--split entries must be positive");
            total += s;
        }
        if (total != 48) throw CliError("--split entries must sum to 48 blocks");
    }
    return cfg;
}

struct HarnessContext {
    std::vector<sycl::device> devices;
    std::vector<int> device_indices;
    std::vector<std::string> actual_bdfs;
    std::vector<std::string> expected_bdfs;
    std::vector<int> split;
    std::string transformer_path;
    std::string json_out;
    uint64_t seed = 20261228ULL;
};

int run_mode1(const HarnessContext& h);
int run_mode2(const HarnessContext& h);

void write_failure_json_noexcept(const std::string& path, const std::string& forbid_input,
                                 const std::string& mode_name, const std::string& msg) noexcept {
    try {
        if (path.empty() || is_safetensors_path(path)) return;
        if (!forbid_input.empty() && paths_alias(path, forbid_input)) return;
        const std::string text = std::string("{\"ok\":false,\"mode\":") + json_escape(mode_name) +
                                 ",\"nan_inf_count\":null,\"exact_repeat_bitwise\":false,\"error\":" +
                                 json_escape(msg) + "}\n";
        write_json_atomic(path, text, forbid_input);
    } catch (...) {
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_out, forbid_input, mode_name = kMode1Name;
    bool safe_to_write_failure = false;
    try {
        CliConfig cfg = parse_and_validate_cli(argc, argv);
        if (cfg.help) {
            std::cout << usage_text();
            return 0;
        }
        json_out = cfg.json_out;
        forbid_input = cfg.transformer;
        mode_name = cfg.transformer.empty() ? kMode1Name : kMode2Name;
        // Failure JSON is enabled ONLY after full CLI structural and alias/suffix validation passed.
        safe_to_write_failure = !json_out.empty();

        if (cfg.expect_bdfs.size() != cfg.devices.size()) {
            throw BdfFail("--expect-bdfs count must equal --devices count (fail closed)");
        }
        if (cfg.transformer.empty()) {
            if (cfg.expect_bdfs.size() != 1) throw BdfFail("Mode 1 requires exactly one expected BDF");
        } else if (!cfg.expect_bdfs_explicit) {
            throw BdfFail("Mode 2 requires explicit --expect-bdfs (fail-closed BDF gate)");
        }

        const auto gpus = enum_gpus();
        require(!gpus.empty(), "no SYCL GPU devices found");
        std::vector<sycl::device> sel_devs;
        std::vector<std::string> actual_bdfs;
        sel_devs.reserve(cfg.devices.size());
        actual_bdfs.reserve(cfg.devices.size());
        for (int idx : cfg.devices) {
            if (idx < 0 || idx >= static_cast<int>(gpus.size())) {
                throw BdfFail("device index out of range before allocation: " + std::to_string(idx));
            }
            const sycl::device d = gpus[static_cast<size_t>(idx)];
            sel_devs.push_back(d);
            actual_bdfs.push_back(pci_bdf_of(d));
        }

        // Strict canonical PCI BDF gate on EVERY selected card BEFORE any sycl::context / queue / USM allocation.
        for (size_t i = 0; i < cfg.devices.size(); ++i) {
            const std::string& exp = cfg.expect_bdfs[i];
            const std::string& act = actual_bdfs[i];
            if (!is_strict_canonical_bdf(exp))
                throw BdfFail("expected PCI BDF is not strict lowercase canonical dddd:bb:dd.f form: " + exp);
            if (act.size() != 12 || act != exp || !is_strict_canonical_bdf(act)) {
                throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: slot=" + std::to_string(i) +
                              " device_index=" + std::to_string(cfg.devices[i]) +
                              " actual=" + act + " expected=" + exp);
            }
        }

        HarnessContext h{sel_devs, cfg.devices, actual_bdfs, cfg.expect_bdfs, cfg.split,
                         cfg.transformer, json_out, cfg.seed};
        if (cfg.transformer.empty()) return run_mode1(h);
        return run_mode2(h);
    } catch (const CliError& e) {
        std::cerr << "test_ltx25_pipeline_gpu CLI FAIL (exit 2): " << e.what() << '\n';
        return 2;
    } catch (const BdfFail& e) {
        std::cerr << "test_ltx25_pipeline_gpu BDF FAIL (exit 3): " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_input, mode_name, e.what());
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "test_ltx25_pipeline_gpu FAIL: " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_input, mode_name, e.what());
        return 1;
    }
}

namespace {

template <class T>
bool memcmp_eq(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

uint64_t count_nonfinite_f32(const std::vector<float>& xs) {
    uint64_t n = 0;
    for (float v : xs)
        if (!std::isfinite(v)) ++n;
    return n;
}

double l2_norm_f32(const std::vector<float>& xs) {
    double s = 0.0;
    for (float v : xs) s += double(v) * double(v);
    return std::sqrt(s);
}

struct TempPathGuard {
    explicit TempPathGuard(std::string p) : path(std::move(p)) {}
    TempPathGuard(const TempPathGuard&) = delete;
    TempPathGuard& operator=(const TempPathGuard&) = delete;
    ~TempPathGuard() { remove_path_noexcept(path); }
    std::string path;
};

struct SyntheticStBuilder {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };
    std::vector<Entry> entries;
    std::vector<uint8_t> payload;

    void add(const std::string& key, const std::vector<int64_t>& shape, bool f32, const void* data, size_t count) {
        uint64_t numel = 1;
        for (int64_t d : shape) {
            require(d >= 0, "negative synthetic tensor dim");
            numel *= static_cast<uint64_t>(d);
        }
        require(numel == count, "synthetic tensor numel mismatch for " + key);
        const uint64_t bytes = static_cast<uint64_t>(count) * (f32 ? 4ULL : 2ULL);
        entries.push_back({key, f32 ? "F32" : "BF16", shape, payload.size(), bytes});
        const auto* raw = static_cast<const uint8_t*>(data);
        payload.insert(payload.end(), raw, raw + bytes);
    }

    void write(const std::string& path) const {
        std::ostringstream os;
        os << '{';
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i) os << ',';
            const auto& e = entries[i];
            os << json_escape(e.name) << ":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t j = 0; j < e.shape.size(); ++j) {
                if (j) os << ',';
                os << e.shape[j];
            }
            os << "],\"data_offsets\":[" << e.offset << ',' << (e.offset + e.bytes) << "]}";
        }
        os << '}';
        std::string hdr = os.str();
        while (hdr.size() % 8 != 0) hdr.push_back(' ');
        require(!hdr.empty() && hdr.size() <= lx::SingleSafetensorsFile::kMaxHeaderBytes, "bad synthetic header len");
        const uint64_t hlen = hdr.size();
        uint8_t lenb[8];
        for (int i = 0; i < 8; ++i) lenb[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffu);
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        require(bool(f), "cannot write synthetic safetensors: " + path);
        f.write(reinterpret_cast<const char*>(lenb), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        if (!payload.empty())
            f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        f.close();
        require(bool(f), "short write of synthetic safetensors: " + path);
    }
};

void fill_synthetic_tensor(uint64_t& rng, const lx::Ltx25BlockTensor& e, bool f32,
                           std::vector<uint16_t>& bf, std::vector<float>& fl) {
    const size_t n = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
    bf.clear();
    fl.clear();
    const auto scale_rand = [&](float s) { return uniform_signed(rng) * s; };
    if (f32) {
        fl.resize(n);
        for (float& v : fl) v = 0.03f * uniform_signed(rng);
        return;
    }
    bf.resize(n);
    if (e.kind == lx::Ltx25TensorKind::Matrix) {
        const float s = 0.7f / std::sqrt(static_cast<float>(e.cols));
        for (uint16_t& v : bf) v = vid::f32_to_bf16(scale_rand(s));
    } else if (e.name.find("_norm.weight") != std::string::npos) {
        for (uint16_t& v : bf) v = vid::f32_to_bf16(1.0f + 0.05f * uniform_signed(rng));
    } else if (e.kind == lx::Ltx25TensorKind::Table) {
        const float s = e.name.find("learnable_registers") != std::string::npos ? 0.2f : 0.05f;
        for (uint16_t& v : bf) v = vid::f32_to_bf16(scale_rand(s));
    } else {
        for (uint16_t& v : bf) v = vid::f32_to_bf16(scale_rand(0.05f));
    }
}

// Small 2-block full model config: 128-wide streams (2 heads x 64), authentic 256-dim time embedding, 8 connector layers,
// 128 registers and connector_min_tokens=128 so 64 text tokens + 64 registers -> 128 context tokens.
lx::Ltx25ModelConfig small_synthetic_model_config() {
    lx::Ltx25ModelConfig c;
    c.block.n_blocks = 2;
    c.block.v_heads = 2;
    c.block.v_head_dim = 64;
    c.block.v_context_dim = 128;
    c.block.a_heads = 2;
    c.block.a_head_dim = 64;
    c.block.a_context_dim = 128;
    c.connector_min_tokens = 128;
    c.validate();
    return c;
}

std::string create_unique_temp_safetensors() {
    char tmpl[] = "/tmp/w55_synth_ltx25_pipe_XXXXXX.safetensors";
    const int fd = ::mkstemps(tmpl, static_cast<int>(sizeof(".safetensors") - 1));
    require(fd >= 0, "mkstemps failed for synthetic safetensors");
    ::close(fd);
    return std::string(tmpl);
}

void write_synthetic_model_file(const std::string& path, const lx::Ltx25ModelConfig& cfg, uint64_t seed) {
    SyntheticStBuilder b;
    uint64_t rng = seed ^ 0x6c747825315cULL;
    std::vector<uint16_t> bf;
    std::vector<float> fl;

    lx::Ltx25NonBlockWeights nw;
    const std::string root = "model.diffusion_model.";
    for (const auto& e : lx::ltx25_non_block_tensors(cfg, nw)) {
        const bool f32 = e.name.ends_with("scale_shift_table");
        fill_synthetic_tensor(rng, e, f32, bf, fl);
        b.add(root + e.name, e.shape(), f32, f32 ? static_cast<const void*>(fl.data()) : static_cast<const void*>(bf.data()),
              static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols));
    }
    for (int blk = 0; blk < cfg.block.n_blocks; ++blk) {
        lx::Ltx25AvBlockWeights bw;
        const std::string p = root + "transformer_blocks." + std::to_string(blk) + ".";
        for (const auto& e : lx::ltx25_av_block_tensors(cfg.block, bw)) {
            const bool f32 = e.kind == lx::Ltx25TensorKind::Table;
            fill_synthetic_tensor(rng, e, f32, bf, fl);
            b.add(p + e.name, e.shape(), f32,
                  f32 ? static_cast<const void*>(fl.data()) : static_cast<const void*>(bf.data()),
                  static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols));
        }
    }
    b.write(path);
}

void test_silu(sycl::queue& q, CheckLog& logs, uint64_t& total_nan_inf, bool& repeat_ok, std::string& json_out) {
    std::ostringstream js;
    js << std::setprecision(10) << '[';
    const std::vector<std::array<int, 2>> shapes{{130, 257}, {64, 1024}};
    uint64_t rng = 0x5111u;
    bool first = true;
    for (const auto& rc : shapes) {
        const int rows = rc[0], dim = rc[1];
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(dim);
        const std::vector<uint16_t> x_h = make_bf16_bits(rng, n, 2.0f);
        std::vector<uint16_t> ref(n), ref_in = x_h;
        vid::cpu_silu(x_h.data(), ref.data(), rows, dim);
        vid::cpu_silu(ref_in.data(), ref_in.data(), rows, dim);

        auto d_x = upload_u16(q, x_h);
        auto d_out = lx::DevAlloc<uint16_t>(q, n);
        vid::launch_silu<uint16_t>(q, d_x.get(), d_out.get(), rows, dim).wait_and_throw();
        const auto g1 = download_bits(q, d_out.get(), n);
        vid::launch_silu<uint16_t>(q, d_x.get(), d_out.get(), rows, dim).wait_and_throw();
        const auto g2 = download_bits(q, d_out.get(), n);

        auto d_inp = upload_u16(q, x_h);
        vid::launch_silu<uint16_t>(q, d_inp.get(), d_inp.get(), rows, dim).wait_and_throw();
        const auto g_inp = download_bits(q, d_inp.get(), n);

        // Fail-closed host guards reject before submitting any kernel.
        bool caught_null = false, caught_overlap = false, caught_zero = false;
        try { (void)vid::launch_silu<uint16_t>(q, nullptr, d_out.get(), rows, dim); }
        catch (const std::invalid_argument&) { caught_null = true; }
        try { (void)vid::launch_silu<uint16_t>(q, d_x.get(), d_x.get() + 8, rows, dim); }
        catch (const std::invalid_argument&) { caught_overlap = true; }
        try { (void)vid::launch_silu<uint16_t>(q, d_x.get(), d_out.get(), 0, dim); }
        catch (const std::invalid_argument&) { caught_zero = true; }

        const DiffStats d_silu = compare_f32(bf16_bits_to_f32(g1), bf16_bits_to_f32(ref));
        const DiffStats d_in = compare_f32(bf16_bits_to_f32(g_inp), bf16_bits_to_f32(ref_in));
        total_nan_inf += d_silu.nan_inf_count + d_in.nan_inf_count;
        logs.add_diff("silu_out_of_place_r" + std::to_string(rows) + "_d" + std::to_string(dim), d_silu, 0.002, 0.01);
        logs.add_diff("silu_in_place_r" + std::to_string(rows) + "_d" + std::to_string(dim), d_in, 0.002, 0.01);
        const bool rep = (g1 == g2) && (g1 == g_inp);
        repeat_ok = repeat_ok && rep;
        logs.add("silu_exact_repeat_and_inplace_bitwise_r" + std::to_string(rows), rep,
                 "\"sha256\":" + json_escape(sha256_hex(g1.data(), g1.size() * 2)));
        logs.add("silu_fail_closed_guards_r" + std::to_string(rows),
                 caught_null && caught_overlap && caught_zero,
                 "\"null_refused\":" + std::string(caught_null ? "true" : "false") +
                 ",\"overlap_refused\":" + std::string(caught_overlap ? "true" : "false") +
                 ",\"zero_refused\":" + std::string(caught_zero ? "true" : "false"));
        if (!first) js << ',';
        first = false;
        js << "{\"rows\":" << rows << ",\"dim\":" << dim << ",\"out_of_place\":";
        append_diff_json(js, d_silu);
        js << ",\"in_place\":";
        append_diff_json(js, d_in);
        js << ",\"sha256\":" << json_escape(sha256_hex(g1.data(), g1.size() * 2)) << '}';
    }
    js << ']';
    json_out = js.str();
}

void test_layer_norm(sycl::queue& q, CheckLog& logs, uint64_t& total_nan_inf, bool& repeat_ok, std::string& json_out) {
    std::ostringstream js;
    js << std::setprecision(10) << '[';
    const std::vector<std::array<int, 2>> shapes{{130, 257}, {64, 1024}};
    uint64_t rng = 0x5112u;
    bool first = true;
    constexpr float kEps = 1e-6f;
    for (const auto& rc : shapes) {
        const int tokens = rc[0], dim = rc[1];
        const size_t n = static_cast<size_t>(tokens) * static_cast<size_t>(dim);
        const std::vector<uint16_t> x_h = make_bf16_bits(rng, n, 2.0f);
        std::vector<uint16_t> ref(n), ref_in = x_h;
        vid::cpu_layer_norm(x_h.data(), ref.data(), tokens, dim, kEps);
        vid::cpu_layer_norm(ref_in.data(), ref_in.data(), tokens, dim, kEps);

        auto d_x = upload_u16(q, x_h);
        auto d_out = lx::DevAlloc<uint16_t>(q, n);
        vid::launch_layer_norm<uint16_t>(q, d_x.get(), d_out.get(), tokens, dim, kEps).wait_and_throw();
        const auto g1 = download_bits(q, d_out.get(), n);
        vid::launch_layer_norm<uint16_t>(q, d_x.get(), d_out.get(), tokens, dim, kEps).wait_and_throw();
        const auto g2 = download_bits(q, d_out.get(), n);

        auto d_inp = upload_u16(q, x_h);
        vid::launch_layer_norm<uint16_t>(q, d_inp.get(), d_inp.get(), tokens, dim, kEps).wait_and_throw();
        const auto g_inp = download_bits(q, d_inp.get(), n);

        bool caught_null = false, caught_overlap = false, caught_eps_zero = false, caught_eps_neg = false;
        try { (void)vid::launch_layer_norm<uint16_t>(q, nullptr, d_out.get(), tokens, dim, kEps); }
        catch (const std::invalid_argument&) { caught_null = true; }
        try { (void)vid::launch_layer_norm<uint16_t>(q, d_x.get(), d_x.get() + 8, tokens, dim, kEps); }
        catch (const std::invalid_argument&) { caught_overlap = true; }
        try { (void)vid::launch_layer_norm<uint16_t>(q, d_x.get(), d_out.get(), tokens, dim, 0.0f); }
        catch (const std::invalid_argument&) { caught_eps_zero = true; }
        try { (void)vid::launch_layer_norm<uint16_t>(q, d_x.get(), d_out.get(), tokens, dim, -1.0f); }
        catch (const std::invalid_argument&) { caught_eps_neg = true; }

        const DiffStats d_ln = compare_f32(bf16_bits_to_f32(g1), bf16_bits_to_f32(ref));
        const DiffStats d_in = compare_f32(bf16_bits_to_f32(g_inp), bf16_bits_to_f32(ref_in));
        total_nan_inf += d_ln.nan_inf_count + d_in.nan_inf_count;
        logs.add_diff("layer_norm_out_of_place_t" + std::to_string(tokens) + "_d" + std::to_string(dim), d_ln, 0.01, 0.05);
        logs.add_diff("layer_norm_in_place_t" + std::to_string(tokens) + "_d" + std::to_string(dim), d_in, 0.01, 0.05);
        const bool rep = (g1 == g2) && (g1 == g_inp);
        repeat_ok = repeat_ok && rep;
        logs.add("layer_norm_exact_repeat_and_inplace_bitwise_t" + std::to_string(tokens), rep,
                 "\"sha256\":" + json_escape(sha256_hex(g1.data(), g1.size() * 2)));
        logs.add("layer_norm_fail_closed_guards_t" + std::to_string(tokens),
                 caught_null && caught_overlap && caught_eps_zero && caught_eps_neg);
        if (!first) js << ',';
        first = false;
        js << "{\"tokens\":" << tokens << ",\"dim\":" << dim << ",\"out_of_place\":";
        append_diff_json(js, d_ln);
        js << ",\"in_place\":";
        append_diff_json(js, d_in);
        js << ",\"sha256\":" << json_escape(sha256_hex(g1.data(), g1.size() * 2)) << '}';
    }
    js << ']';
    json_out = js.str();
}

std::string run_xmx_swizzle_microbench(sycl::queue& q, CheckLog& logs, uint64_t& total_nan_inf,
                                      bool& n16384_checked, bool& repeat_ok) {
    uint64_t rng = 0x8844aa55ULL;
    // 1. Small numerical + guard-band checks on Vnni16 XMX (odd M tail, K%16!=0/K%8==0, and multi-WG padded rows+cols).
    const std::vector<std::array<int, 3>> small_cases{{37, 256, 128}, {19, 64, 40}, {600, 1120, 40}, {289, 4128, 40}};
    for (const auto& sc : small_cases) {
        const int M = sc[0], N = sc[1], K = sc[2];
        const size_t out_n = static_cast<size_t>(M) * N;
        const auto a_h = make_bf16_bits(rng, static_cast<size_t>(M) * K, 0.8f);
        const auto w_rm = make_bf16_bits(rng, static_cast<size_t>(N) * K, 0.5f / std::sqrt(static_cast<float>(K)));
        const auto bias_h = make_bf16_bits(rng, static_cast<size_t>(N), 0.1f);
        std::vector<uint16_t> ref(out_n);
        vid::cpu_bf16_gemm<uint16_t>(a_h.data(), vid::Bf16Weights{w_rm.data(), vid::WeightLayout::RowMajor}, bias_h.data(),
                                     ref.data(), M, N, K, vid::Activation::None);

        auto d_a = upload_u16(q, a_h);
        auto d_w_rm = upload_u16(q, w_rm);
        auto d_w_pk = lx::DevAlloc<uint16_t>(q, vid::weight_elements(vid::WeightLayout::Vnni16, N, K));
        vid::launch_pack_bf16_vnni(q, d_w_rm.get(), d_w_pk.get(), 0, N, N, K).wait_and_throw();
        auto d_bias = upload_u16(q, bias_h);
        lx::DevAlloc<uint16_t> d_guard(q, out_n + 128);
        q.memset(d_guard.get(), 0xa5, (out_n + 128) * sizeof(uint16_t)).wait_and_throw();
        uint16_t* out_ptr = d_guard.get() + 64;  // 128-byte offset: 16-byte aligned
        const auto route = vid::choose_gemm_route(reinterpret_cast<uintptr_t>(d_a.get()),
                                                  reinterpret_cast<uintptr_t>(d_w_pk.get()),
                                                  reinterpret_cast<uintptr_t>(d_bias.get()),
                                                  reinterpret_cast<uintptr_t>(out_ptr), vid::WeightLayout::Vnni16, M, N, K);
        require(route == vid::GemmRoute::Xmx, "small Vnni16 XMX parity case refused XMX route");
        vid::launch_bf16_xmx_gemm<uint16_t>(q, d_a.get(), vid::Bf16Weights{d_w_pk.get(), vid::WeightLayout::Vnni16},
                                           d_bias.get(), out_ptr, M, N, K, vid::Activation::None).wait_and_throw();
        const auto raw = download_bits(q, d_guard.get(), out_n + 128);
        bool guard_ok = true;
        for (size_t i = 0; i < 64; ++i)
            if (raw[i] != 0xa5a5u || raw[out_n + 64 + i] != 0xa5a5u) guard_ok = false;
        std::vector<uint16_t> got(raw.begin() + 64, raw.begin() + 64 + static_cast<ptrdiff_t>(out_n));
        const DiffStats d = compare_f32(bf16_bits_to_f32(got), bf16_bits_to_f32(ref));
        total_nan_inf += d.nan_inf_count;
        logs.add_diff("xmx_swizzle_small_vnni_m" + std::to_string(M) + "_n" + std::to_string(N) + "_k" + std::to_string(K),
                      d, 0.01, 0.05);
        logs.add("xmx_guard_band_untouched_m" + std::to_string(M) + "_k" + std::to_string(K), guard_ok);
    }

    // 2. Full Vnni16 XMX swizzle microbenchmark over all M=304/1216, N=4096/16384, K=4096/16384 combinations.
    std::vector<int> Ms{304, 1216}, Ns{4096, 16384}, Ks{4096, 16384};
    std::ostringstream out;
    out << std::setprecision(10) << '[';
    bool first_row = true;
    int n16384_ok = 0;
    bool repeat_large_checked = false;
    for (int M : Ms) for (int N : Ns) for (int K : Ks) {
        const auto a_h = make_bf16_bits(rng, static_cast<size_t>(M) * K, 0.5f);
        const auto b_h = make_bf16_bits(rng, static_cast<size_t>(N) * K, 1.0f / std::sqrt(static_cast<float>(K)));
        const auto bias_h = make_bf16_bits(rng, static_cast<size_t>(N), 0.05f);
        auto d_a = upload_u16(q, a_h);
        auto d_w_vnni = lx::DevAlloc<uint16_t>(q, vid::weight_elements(vid::WeightLayout::Vnni16, N, K));
        {
            auto d_w_rm = upload_u16(q, b_h);
            vid::launch_pack_bf16_vnni(q, d_w_rm.get(), d_w_vnni.get(), 0, N, N, K).wait_and_throw();
        }
        auto d_bias = upload_u16(q, bias_h);
        auto d_out = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(M) * N);
        const auto route = vid::choose_gemm_route(reinterpret_cast<uintptr_t>(d_a.get()),
                                                  reinterpret_cast<uintptr_t>(d_w_vnni.get()),
                                                  reinterpret_cast<uintptr_t>(d_bias.get()),
                                                  reinterpret_cast<uintptr_t>(d_out.get()), vid::WeightLayout::Vnni16, M, N, K);
        require(route == vid::GemmRoute::Xmx, "microbenchmark refused non-XMX dispatch route");
        const auto launch_once = [&]() {
            vid::launch_bf16_xmx_gemm<uint16_t>(q, d_a.get(), vid::Bf16Weights{d_w_vnni.get(), vid::WeightLayout::Vnni16},
                                               d_bias.get(), d_out.get(), M, N, K, vid::Activation::None);
        };
        for (int w = 0; w < 5; ++w) launch_once();
        q.wait_and_throw();
        std::vector<double> ms;
        ms.reserve(15);
        for (int r = 0; r < 15; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            launch_once();
            q.wait_and_throw();
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const MsSummary m = summarize_ms(ms);
        const auto out_bits = download_bits(q, d_out.get(), static_cast<size_t>(M) * N);
        uint64_t nonfinite = 0;
        double l2sq = 0.0;
        for (uint16_t u : out_bits) {
            const float v = vid::bf16_to_f32(u);
            if (!std::isfinite(v)) ++nonfinite; else l2sq += double(v) * double(v);
        }
        const double tflops = (2.0 * double(M) * double(N) * double(K)) / (m.mean_ms * 1.0e9);
        total_nan_inf += nonfinite;
        // Independent CPU FP32 dot-product samples across the full output matrix (catches tile permutation bugs).
        std::vector<float> samp_got(16), samp_ref(16);
        uint64_t srng = 0x5a3b0000ULL ^ (static_cast<uint64_t>(M) * 131u) ^ (static_cast<uint64_t>(N) * 17u) ^ static_cast<uint64_t>(K);
        for (int s = 0; s < 16; ++s) {
            const int rm = static_cast<int>(sm64_next(srng) % static_cast<uint64_t>(M));
            const int rn = static_cast<int>(sm64_next(srng) % static_cast<uint64_t>(N));
            float acc = vid::bf16_to_f32(bias_h[static_cast<size_t>(rn)]);
            const size_t a_off = static_cast<size_t>(rm) * static_cast<size_t>(K);
            const size_t b_off = static_cast<size_t>(rn) * static_cast<size_t>(K);
            for (int kk = 0; kk < K; ++kk)
                acc += vid::bf16_to_f32(a_h[a_off + static_cast<size_t>(kk)]) * vid::bf16_to_f32(b_h[b_off + static_cast<size_t>(kk)]);
            samp_ref[static_cast<size_t>(s)] = acc;
            samp_got[static_cast<size_t>(s)] = vid::bf16_to_f32(out_bits[static_cast<size_t>(rm) * static_cast<size_t>(N) + static_cast<size_t>(rn)]);
        }
        const DiffStats d_samp = compare_f32(samp_got, samp_ref);
        const bool samp_ok = (d_samp.nan_inf_count == 0 && d_samp.rel_l2 <= 0.01 && d_samp.max_abs <= 0.05);
        const bool shape_ok = (nonfinite == 0 && m.mean_ms > 0.0 && std::isfinite(tflops) && tflops > 0.0 && l2sq > 0.0 && samp_ok);
        logs.add("xmx_vnni_m" + std::to_string(M) + "_n" + std::to_string(N) + "_k" + std::to_string(K) + "_finite_and_ref16", shape_ok,
                 "\"tflops\":" + finite_or_null(tflops) + ",\"mean_ms\":" + finite_or_null(m.mean_ms) +
                 ",\"sample16_rel_l2\":" + finite_or_null(d_samp.rel_l2) + ",\"sample16_max_abs\":" + finite_or_null(d_samp.max_abs));
        if (N == 16384 && shape_ok) ++n16384_ok;

        if (N == 16384 && !repeat_large_checked) {
            repeat_large_checked = true;
            const std::string sha1 = sha256_hex(out_bits.data(), out_bits.size() * 2);
            launch_once();
            q.wait_and_throw();
            launch_once();
            q.wait_and_throw();
            const auto rep_bits = download_bits(q, d_out.get(), static_cast<size_t>(M) * N);
            const std::string sha2 = sha256_hex(rep_bits.data(), rep_bits.size() * 2);
            const bool sha_eq = (sha1 == sha2 && out_bits == rep_bits);
            repeat_ok = repeat_ok && sha_eq;
            logs.add("xmx_n16384_output_exact_repeat_sha256", sha_eq,
                     "\"sha256_1\":" + json_escape(sha1) + ",\"sha256_2\":" + json_escape(sha2));
        }

        if (!first_row) out << ',';
        first_row = false;
        out << "{\"M\":" << M << ",\"N\":" << N << ",\"K\":" << K
            << ",\"weight_layout\":\"Vnni16\",\"gemm_route\":\"Xmx\",\"act\":\"None\",\"bias_included\":true"
            << ",\"warmup_reps\":5,\"timed_reps\":15"
            << ",\"timing_basis\":\"per_rep_host_wall_kernel_plus_queue_wait_ms\""
            << ",\"latency_ms\":" << ms_summary_json(m)
            << ",\"tflops\":" << finite_or_null(tflops)
            << ",\"output_l2\":" << finite_or_null(std::sqrt(l2sq)) << ",\"nan_inf_count\":" << nonfinite
            << ",\"output_bf16_sha256\":" << json_escape(sha256_hex(out_bits.data(), out_bits.size() * 2)) << '}';
    }
    out << ']';
    n16384_checked = (n16384_ok == 4);
    logs.add("xmx_n16384_all_four_shapes_checked", n16384_checked);
    return out.str();
}

int run_mode1(const HarnessContext& h) {
    require(h.devices.size() == 1, "Mode 1 requires exactly one selected device");
    const sycl::device& dev = h.devices[0];
    const uint64_t free_before = free_vram_bytes(dev).value_or(0);
    RssMonitor rss_mon;
    lx::PostFreeDrain post_free;
    post_free.armed = true;

    CheckLog logs;
    uint64_t total_nan_inf = 0;
    bool repeat_ok = true, n16384_checked = false;
    std::string silu_json, ln_json, micro_json, synth_json;
    uint64_t free_after = 0;

    {
        sycl::context ctx(dev);
        sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
        require(pci_bdf_of(q.get_device()) == h.expected_bdfs[0], "Mode 1 post-context queue BDF mismatch");
        {
            const lx::QueueDrain block_drain(q);
            test_silu(q, logs, total_nan_inf, repeat_ok, silu_json);
            test_layer_norm(q, logs, total_nan_inf, repeat_ok, ln_json);
            micro_json = run_xmx_swizzle_microbench(q, logs, total_nan_inf, n16384_checked, repeat_ok);
        }

        // Synthetic 2-block full DiT (connectors + 8 AdaLN embedders + patchify + 2 blocks + final mod/proj) vs CPU ref.
        const lx::Ltx25ModelConfig scfg = small_synthetic_model_config();
        const std::string syn_path = create_unique_temp_safetensors();
        TempPathGuard syn_guard(syn_path);
        write_synthetic_model_file(syn_path, scfg, h.seed);
        uint64_t free_model_before = free_vram_bytes(dev).value_or(0), free_model_after = free_model_before;
        uint64_t model_nan = 0;
        bool model_exact_repeat = false;
        double connector_gpu_ms = 0.0;
        std::string ctx_v_json, ctx_a_json, vel_v_json, vel_a_json, loop_sha_v, loop_sha_a;

        {
            lx::SingleSafetensorsFile sfile(syn_path);
            const lx::Ltx25SchemaReport rep = lx::check_ltx25_schema(sfile, scfg);
            logs.add("synthetic_schema_317_nonblock_and_2x84_blocks",
                     rep.non_block_tensors == 317 && rep.block_tensors == 168 &&
                     sfile.tensors().size() == 317 + 168);
            lx::Ltx25ModelHost host = lx::load_ltx25_model_host(sfile, scfg, vid::WeightLayout::RowMajor);

            const int Vd = scfg.block.v_dim(), Ad = scfg.block.a_dim();
            const int text_tokens = 64;  // padded by connectors with learned registers up to 128 context tokens
            const size_t t_v_elems = static_cast<size_t>(text_tokens) * static_cast<size_t>(Vd);
            const size_t t_a_elems = static_cast<size_t>(text_tokens) * static_cast<size_t>(Ad);
            uint64_t rng = h.seed ^ 0x22223333ULL;
            std::vector<float> tv(t_v_elems), ta(t_a_elems);
            for (float& v : tv) v = uniform_signed(rng) * 0.5f;
            for (float& v : ta) v = uniform_signed(rng) * 0.5f;
            const lx::Ltx25TextStates text{std::span<const float>(tv.data(), tv.size()),
                                           std::span<const float>(ta.data(), ta.size()), text_tokens};
            const lx::Ltx25ContextHost cpu_ctx = lx::run_ltx25_connectors_cpu_ref(host, text);
            logs.add("synthetic_connector_context_tokens_128_with_registers",
                     cpu_ctx.tokens == 128 && scfg.registers == 128);

            lx::Ltx25ModelLimits limits;
            limits.frames = 2;
            limits.v_tokens = 32;
            limits.a_tokens = 16;
            limits.text_tokens = 128;
            limits.ff_rows = 64;
            lx::Ltx25PipelineOptions popts;
            popts.split = {2};
            popts.hop = lx::Ltx25Hop::HostStaged;
            popts.prepack = true;
            popts.upload_chunk = lx::kLtx25UploadChunk;
            popts.vram_reserve_bytes = uint64_t{1} << 30;

            {
                lx::Ltx25PipelineModel gpu(std::vector<sycl::queue>{q}, sfile, limits, scfg, popts);
                const auto tc0 = std::chrono::steady_clock::now();
                gpu.set_text(text);
                const auto tc1 = std::chrono::steady_clock::now();
                connector_gpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

                const lx::Ltx25ContextHost gctx = gpu.read_context(0);
                logs.add("gpu_connector_output_context_tokens_match", gctx.tokens == cpu_ctx.tokens);
                const auto gv_b = gctx.video, ga_b = gctx.audio;
                model_nan += count_nonfinite_bf16(gv_b) + count_nonfinite_bf16(ga_b);
                const DiffStats dcv = compare_f32(bf16_bits_to_f32(gv_b), bf16_bits_to_f32(cpu_ctx.video));
                const DiffStats dca = compare_f32(bf16_bits_to_f32(ga_b), bf16_bits_to_f32(cpu_ctx.audio));
                logs.add_diff("connector_video_vs_cpu_ref", dcv, 0.02, 0.05);
                logs.add_diff("connector_audio_vs_cpu_ref", dca, 0.02, 0.05);
                {
                    std::ostringstream os; append_diff_json(os, dcv); ctx_v_json = os.str();
                    std::ostringstream os2; append_diff_json(os2, dca); ctx_a_json = os2.str();
                }

                const lx::Ltx25ClipShape clip{2, 4, 4, 16, 24.0};  // 32 video tokens, 16 audio tokens
                std::vector<float> v_latent(clip.video_elems(scfg)), a_latent(clip.audio_elems(scfg));
                for (float& v : v_latent) v = uniform_signed(rng) * 0.5f;
                for (float& v : a_latent) v = uniform_signed(rng) * 0.5f;
                const float sv = 0.75f, sa = 0.75f;
                const lx::Ltx25Sigmas sigs{std::span<const float>(&sv, 1), std::span<const float>(&sa, 1)};

                const lx::Ltx25Velocity ref = lx::run_ltx25_full_cpu_ref(
                    host, clip, text, std::span<const float>(v_latent.data(), v_latent.size()),
                    std::span<const float>(a_latent.data(), a_latent.size()), sigs);

                std::vector<float> vv(v_latent.size()), va(a_latent.size());
                gpu.set_clip(clip);
                gpu.forward(v_latent, a_latent, sigs, vv, va);
                const std::vector<float> v1 = vv, a1 = va;
                gpu.forward(v_latent, a_latent, sigs, vv, va);
                const std::vector<float> v2 = vv, a2 = va;
                gpu.forward(v_latent, a_latent, sigs, vv, va);
                const std::vector<float> v3 = vv, a3 = va;

                const DiffStats dv = compare_f32(v1, ref.video);
                const DiffStats da = compare_f32(a1, ref.audio);
                model_nan += dv.nan_inf_count + da.nan_inf_count;
                logs.add_diff("synthetic_2block_full_dit_video_velocity_vs_cpu_ref", dv, 0.02, 0.05);
                logs.add_diff("synthetic_2block_full_dit_audio_velocity_vs_cpu_ref", da, 0.02, 0.05);

                const bool fwd_sha_eq =
                    sha256_hex(v1.data(), v1.size() * sizeof(float)) == sha256_hex(v2.data(), v2.size() * sizeof(float)) &&
                    sha256_hex(v2.data(), v2.size() * sizeof(float)) == sha256_hex(v3.data(), v3.size() * sizeof(float)) &&
                    sha256_hex(a1.data(), a1.size() * sizeof(float)) == sha256_hex(a2.data(), a2.size() * sizeof(float)) &&
                    sha256_hex(a2.data(), a2.size() * sizeof(float)) == sha256_hex(a3.data(), a3.size() * sizeof(float));
                const bool fwd_rep = fwd_sha_eq && memcmp_eq(v1, v2) && memcmp_eq(v2, v3) && memcmp_eq(a1, a2) && memcmp_eq(a2, a3);
                repeat_ok = repeat_ok && fwd_rep;

                // 2-block distilled 8+3 Euler loop exact repeat on two runs from identical initial latents.
                const lx::Ltx25ClipShape clip_a{2, 2, 2, 16, 24.0};  // 8 video tokens
                const lx::Ltx25ClipShape clip_b{2, 4, 4, 16, 24.0};  // 32 video tokens
                std::vector<float> va0(clip_a.video_elems(scfg)), aa0(clip_a.audio_elems(scfg));
                std::vector<float> nb_v(clip_b.video_elems(scfg)), nb_a(clip_a.audio_elems(scfg));
                for (float& x : va0) x = uniform_signed(rng) * 0.5f;
                for (float& x : aa0) x = uniform_signed(rng) * 0.5f;
                for (float& x : nb_v) x = uniform_signed(rng);
                for (float& x : nb_a) x = uniform_signed(rng);
                lx::Ltx25DenoiseOptions eul_a, eul_b;
                eul_a.sampler = lx::Ltx25Sampler::Euler;
                eul_b.sampler = lx::Ltx25Sampler::Euler;
                const auto run_loop = [&](std::vector<float>& ov, std::vector<float>& oa) {
                    std::vector<float> va_l = va0, aa_l = aa0;
                    std::vector<float> vb_l(clip_b.video_elems(scfg)), ab_l(clip_a.audio_elems(scfg));
                    const auto next_stage = [&]() {
                        const int C = scfg.video_channels;
                        // Deterministic 2x nearest-neighbour spatial upsample of Stage-A latent into Stage B.
                        for (int c = 0; c < C; ++c)
                            for (int f = 0; f < clip_b.frames; ++f)
                                for (int y = 0; y < clip_b.height; ++y)
                                    for (int x = 0; x < clip_b.width; ++x) {
                                        const int sy = y * clip_a.height / clip_b.height;
                                        const int sx = x * clip_a.width / clip_b.width;
                                        vb_l[((c * clip_b.frames + f) * clip_b.height + y) * clip_b.width + x] =
                                            va_l[((c * clip_a.frames + f) * clip_a.height + sy) * clip_a.width + sx];
                                    }
                        lx::flow_add_noise(vb_l, nb_v, lx::SIGMAS_B[0]);
                        ab_l = aa_l;
                        lx::flow_add_noise(ab_l, nb_a, lx::SIGMAS_B[0]);
                    };
                    const auto ts = gpu.denoise_8plus3(clip_a, va_l, aa_l, clip_b, vb_l, ab_l, next_stage, eul_a, eul_b);
                    require(ts.size() == 11, "synthetic denoise_8plus3 must produce 8 + 3 = 11 timings");
                    model_nan += count_nonfinite_f32(vb_l) + count_nonfinite_f32(ab_l);
                    ov = std::move(vb_l);
                    oa = std::move(ab_l);
                };
                std::vector<float> lv1, la1, lv2, la2;
                run_loop(lv1, la1);
                run_loop(lv2, la2);
                loop_sha_v = sha256_hex(lv1.data(), lv1.size() * sizeof(float));
                loop_sha_a = sha256_hex(la1.data(), la1.size() * sizeof(float));
                const std::string lv2_sha = sha256_hex(lv2.data(), lv2.size() * sizeof(float));
                const std::string la2_sha = sha256_hex(la2.data(), la2.size() * sizeof(float));
                const bool loop_rep = (loop_sha_v == lv2_sha && loop_sha_a == la2_sha &&
                                       memcmp_eq(lv1, lv2) && memcmp_eq(la1, la2));
                repeat_ok = repeat_ok && loop_rep;
                model_exact_repeat = fwd_rep && loop_rep && (count_nonfinite_f32(v1) + count_nonfinite_f32(a1) == 0);
                logs.add("synthetic_2block_dit_forward_and_8plus3_exact_repeat", model_exact_repeat,
                         "\"forward_sha256\":" + json_escape(sha256_hex(v1.data(), v1.size() * sizeof(float))) +
                         ",\"loop_video_sha256\":" + json_escape(loop_sha_v) +
                         ",\"loop_audio_sha256\":" + json_escape(loop_sha_a));
                {
                    std::ostringstream os; append_diff_json(os, dv); vel_v_json = os.str();
                    std::ostringstream os2; append_diff_json(os2, da); vel_a_json = os2.str();
                }
            }
        }
        (void)lx::QueueDrain::drain(q);
        free_model_after = free_vram_bytes(dev).value_or(free_model_before);
        total_nan_inf += model_nan;
        std::ostringstream sj;
        sj << std::setprecision(10) << "{\"n_blocks\":2,\"connector_layers\":" << scfg.connector_layers
           << ",\"registers\":" << scfg.registers << ",\"connector_text_tokens\":64,\"connector_context_tokens\":128"
           << ",\"time_embedders\":8,\"time_embedding_dim\":" << scfg.time_dim
           << ",\"gpu_connector_pair_ms_mean\":" << connector_gpu_ms
           << ",\"free_vram_before_load_bytes\":" << free_model_before
           << ",\"free_vram_after_teardown_bytes\":" << free_model_after
           << ",\"connector_video_vs_cpu\":" << ctx_v_json
           << ",\"connector_audio_vs_cpu\":" << ctx_a_json
           << ",\"velocity_video_vs_cpu\":" << vel_v_json
           << ",\"velocity_audio_vs_cpu\":" << vel_a_json
           << ",\"exact_repeat_bitwise\":" << (model_exact_repeat ? "true" : "false")
           << ",\"loop_video_sha256\":" << json_escape(loop_sha_v)
           << ",\"loop_audio_sha256\":" << json_escape(loop_sha_a) << '}';
        synth_json = sj.str();

        (void)lx::QueueDrain::drain(q);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        (void)lx::QueueDrain::drain(q);
        free_after = free_vram_bytes(dev).value_or(0);
    }

    const RssSample rss = rss_mon.finish();
    const bool vmhwm_ok = (rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes);
    const bool ok = logs.all_ok() && total_nan_inf == 0 && repeat_ok && n16384_checked && vmhwm_ok;

    std::ostringstream js;
    js << std::setprecision(10)
       << "{\n  \"mode\": " << json_escape(kMode1Name) << ",\n"
       << "  \"ok\": " << (ok ? "true" : "false") << ",\n"
       << "  \"device\": " << json_escape(dev.get_info<sycl::info::device::name>()) << ",\n"
       << "  \"device_index\": " << h.device_indices[0] << ",\n"
       << "  \"pci_bdf\": " << json_escape(h.actual_bdfs[0]) << ",\n"
       << "  \"expected_pci_bdf\": " << json_escape(h.expected_bdfs[0]) << ",\n"
       << "  \"devices\": " << int_array_json(h.device_indices) << ",\n"
       << "  \"bdfs\": " << str_array_json(h.actual_bdfs) << ",\n"
       << "  \"seed\": " << h.seed << ",\n"
       << "  \"numerics_mode\": \"BF16_XMX_VNNI16_VS_CPU_BF16_REF_BOUNDED\",\n"
       << "  \"kernel_budget\": {\"limit_exclusive\":30,\"planned_kernel_classes\":" << kPlannedKernelBudget << "},\n"
       << "  \"checks_pass\": " << logs.pass_count << ",\n  \"checks_fail\": " << logs.fail_count << ",\n"
       << "  \"nan_inf_count\": " << total_nan_inf << ",\n"
       << "  \"exact_repeat_bitwise\": " << (repeat_ok ? "true" : "false") << ",\n"
       << "  \"xmx_n16384_checked\": " << (n16384_checked ? "true" : "false") << ",\n"
       << "  \"vmhwm_cap_ok\": " << (vmhwm_ok ? "true" : "false") << ",\n"
       << "  \"vmhwm_bytes\": " << rss.hwm_bytes << ",\n"
       << "  \"host_memory\": {\"vmrss_bytes\":" << rss.rss_bytes << ",\"vmhwm_peak_bytes\":" << rss.hwm_bytes
       << ",\"vmhwm_cap_bytes\":" << kHwmCapBytes << ",\"vmhwm_cap_ok\":" << (vmhwm_ok ? "true" : "false") << "},\n"
       << "  \"free_vram_before_bytes\": " << free_before << ",\n"
       << "  \"free_vram_after_bytes\": " << free_after << ",\n"
       << "  \"silu\": " << silu_json << ",\n"
       << "  \"layer_norm\": " << ln_json << ",\n"
       << "  \"synthetic_2block_full_model\": " << synth_json << ",\n"
       << "  \"xmx_gemm_microbenchmark\": " << micro_json << ",\n"
       << "  \"checks\": " << logs.to_json_array() << "\n}\n";
    if (!h.json_out.empty()) write_json_atomic(h.json_out, js.str(), "");
    std::cout << js.str();
    return ok ? 0 : 1;
}

int run_mode2(const HarnessContext& h) {
    require(!h.transformer_path.empty(), "Mode 2 requires --transformer");
    const size_t ncards = h.devices.size();
    require(ncards >= 1 && ncards <= 6 && ncards == h.split.size(), "Mode 2 card/split count mismatch");
    RssMonitor rss_mon;
    lx::PostFreeDrain post_free;
    post_free.armed = true;

    CheckLog logs;
    uint64_t total_nan_inf = 0;
    uint64_t tensor_count = 0, non_block_count = 0, block_count = 0, stored_file_bytes = 0;
    double load_s = 0.0, connector_encode_ms = 0.0, warmup_wall_ms = 0.0;
    double stage_a_step_mean_ms = 0.0, stage_b_step_mean_ms = 0.0, dit_8_plus_3_wall_ms = 0.0;
    std::vector<double> stage_a_step_ms(8, 0.0), stage_b_step_ms(3, 0.0), raw_step_ms;
    std::vector<double> per_hop_mean_ms(ncards, 0.0);
    double mean_broadcast_ms = 0.0, mean_prepare_ms = 0.0, mean_output_ms = 0.0;
    std::string per_card_vram_json, repeat_shas_json;
    bool exact_bitwise = false, exact_sha_equal = false, vmhwm_ok = false;
    uint64_t vmhwm_peak = 0, vmrss_final = 0;
    uint64_t context_tokens_out = 0;
    std::string final_v_sha, final_a_sha;
    double final_v_l2 = 0.0, final_a_l2 = 0.0;

    {
        // One dedicated SYCL context per card for HostStaged (avoids xe 1:1 host RAM cost of shared multi-card contexts).
        std::vector<sycl::context> contexts;
        contexts.reserve(ncards);
        std::vector<sycl::queue> queues;
        queues.reserve(ncards);
        for (size_t i = 0; i < ncards; ++i) {
            contexts.emplace_back(h.devices[i]);
            queues.emplace_back(contexts.back(), h.devices[i], sycl::property::queue::in_order{});
            const std::string q_bdf = pci_bdf_of(queues.back().get_device());
            require(q_bdf == h.expected_bdfs[i], "post-context queue device BDF mismatch (fail closed)");
        }

        lx::SingleSafetensorsFile file(h.transformer_path);
        lx::Ltx25ModelConfig cfg = lx::ltx25_model_config_from_metadata(file);
        require(cfg.block.n_blocks == 48, "Mode 2 requires the 48-block LTX 2.5 checkpoint");
        const lx::Ltx25SchemaReport rep = lx::check_ltx25_schema(file, cfg);
        non_block_count = rep.non_block_tensors;
        block_count = rep.block_tensors;
        tensor_count = non_block_count + block_count;
        stored_file_bytes = rep.bytes;
        require(tensor_count == kExpectedTensorCount && file.tensors().size() == kExpectedTensorCount,
                "checkpoint tensor_count must be 4349");

        std::vector<uint64_t> free_before(ncards), free_after_load(ncards, 0);
        for (size_t i = 0; i < ncards; ++i) free_before[i] = free_vram_bytes(h.devices[i]).value_or(0);

        lx::Ltx25ModelLimits limits{19, 1216, 151, 1024, 1024};
        lx::Ltx25PipelineOptions popts;
        popts.split = h.split;
        popts.hop = lx::Ltx25Hop::HostStaged;  // explicit PCIe host-staged hops; works with any peer topology
        popts.prepack = true;
        popts.upload_chunk = lx::kLtx25UploadChunk;
        popts.vram_reserve_bytes = kVramReserveBytes;

        {
            const auto tl0 = std::chrono::steady_clock::now();
            lx::Ltx25PipelineModel model(queues, file, limits, cfg, popts);
            const auto tl1 = std::chrono::steady_clock::now();
            load_s = std::chrono::duration<double>(tl1 - tl0).count();
            std::cerr << "Mode 2 streamed 4349 tensors across " << ncards << " cards in " << load_s << " s\n";
            logs.add("mode2_vmhwm_after_load_within_cap", rss_mon.current_peak_hwm() <= kHwmCapBytes,
                     "\"vmhwm_bytes\":" + std::to_string(rss_mon.current_peak_hwm()));

            const uint64_t block_bytes = lx::ltx25_av_block_elems(cfg.block, vid::WeightLayout::Vnni16) * sizeof(uint16_t);
            const uint64_t nonblock_bytes = lx::ltx25_non_block_elems(cfg, vid::WeightLayout::Vnni16) * sizeof(uint16_t);
            std::ostringstream pv;
            pv << '[';
            bool per_card_load_ok = true;
            for (size_t i = 0; i < ncards; ++i) {
                free_after_load[i] = free_vram_bytes(h.devices[i]).value_or(0);
                const auto blk_range = model.card_blocks(static_cast<int>(i));
                const uint64_t wbytes = static_cast<uint64_t>(blk_range.second - blk_range.first) * block_bytes +
                                        (i == 0 ? nonblock_bytes : 0);
                const uint64_t vram_delta = free_before[i] > free_after_load[i] ? (free_before[i] - free_after_load[i]) : 0;
                if (wbytes == 0 || vram_delta == 0) per_card_load_ok = false;
                if (i) pv << ',';
                pv << "{\"device\":" << h.device_indices[i]
                   << ",\"bdf\":" << json_escape(h.actual_bdfs[i])
                   << ",\"block_first\":" << blk_range.first << ",\"block_end\":" << blk_range.second
                   << ",\"block_count\":" << (blk_range.second - blk_range.first)
                   << ",\"weight_bytes\":" << wbytes
                   << ",\"free_vram_before_bytes\":" << free_before[i]
                   << ",\"free_vram_after_load_bytes\":" << free_after_load[i]
                   << ",\"vram_used_delta_bytes\":" << vram_delta << '}';
            }
            pv << ']';
            per_card_vram_json = pv.str();
            logs.add("mode2_every_card_loaded_weights_into_vram", per_card_load_ok);

            // Real video + audio connectors on card 0 with 896 text tokens + 128 learned registers -> 1024 context tokens.
            const int text_tokens_raw = 896;
            const int V = cfg.block.v_dim(), A = cfg.block.a_dim();
            uint64_t rng = h.seed ^ 0x77aa5511ULL;
            std::vector<float> tv(static_cast<size_t>(text_tokens_raw) * static_cast<size_t>(V));
            std::vector<float> ta(static_cast<size_t>(text_tokens_raw) * static_cast<size_t>(A));
            for (float& v : tv) v = uniform_signed(rng) * 0.5f;
            for (float& v : ta) v = uniform_signed(rng) * 0.5f;
            const lx::Ltx25TextStates text{std::span<const float>(tv.data(), tv.size()),
                                           std::span<const float>(ta.data(), ta.size()), text_tokens_raw};
            connector_encode_ms = model.set_text(text);
            const lx::Ltx25ContextHost ctx_head = model.read_context(0);
            context_tokens_out = static_cast<uint64_t>(ctx_head.tokens);
            bool all_ctx_ok = (ctx_head.tokens == 1024);
            total_nan_inf += count_nonfinite_bf16(ctx_head.video) + count_nonfinite_bf16(ctx_head.audio);
            for (size_t ci = 1; ci < ncards; ++ci) {
                const lx::Ltx25ContextHost ctx_i = model.read_context(static_cast<int>(ci));
                total_nan_inf += count_nonfinite_bf16(ctx_i.video) + count_nonfinite_bf16(ctx_i.audio);
                if (ctx_i.tokens != 1024 || !memcmp_eq(ctx_i.video, ctx_head.video) || !memcmp_eq(ctx_i.audio, ctx_head.audio))
                    all_ctx_ok = false;
            }
            logs.add("mode2_connector_context_1024_tokens_on_all_cards", all_ctx_ok);

            const lx::Ltx25ClipShape clip_a{19, 4, 4, 151, 24.0};  // v = 19*4*4 = 304 tokens
            const lx::Ltx25ClipShape clip_b{19, 8, 8, 151, 24.0};  // v = 19*8*8 = 1216 tokens
            require(clip_a.video_tokens() == 304 && clip_b.video_tokens() == 1216 &&
                    clip_a.audio_tokens == 151 && clip_b.audio_tokens == 151, "Stage A/B token geometry mismatch");

            std::vector<float> init_v_a(clip_a.video_elems(cfg)), init_a_a(clip_a.audio_elems(cfg));
            std::vector<float> nb_v(clip_b.video_elems(cfg)), nb_a(clip_a.audio_elems(cfg));
            for (float& v : init_v_a) v = uniform_signed(rng) * 0.5f;
            for (float& v : init_a_a) v = uniform_signed(rng) * 0.5f;
            for (float& v : nb_v) v = uniform_signed(rng);
            for (float& v : nb_a) v = uniform_signed(rng);

            lx::Ltx25DenoiseOptions opt_a, opt_b;
            opt_a.sampler = lx::Ltx25Sampler::Euler;
            opt_b.sampler = lx::Ltx25Sampler::Euler;

            struct LoopOut {
                double wall_ms = 0.0;
                double steps_total_ms = 0.0;
                std::vector<lx::Ltx25StepTiming> timings;
                std::vector<float> final_v, final_a;
                uint64_t nan_inf = 0;
            };
            const auto run_loop = [&]() -> LoopOut {
                LoopOut r;
                std::vector<float> va = init_v_a, aa = init_a_a;
                std::vector<float> vb(clip_b.video_elems(cfg)), ab(clip_b.audio_elems(cfg));
                const auto next_stage = [&]() {
                    r.nan_inf += count_nonfinite_f32(va) + count_nonfinite_f32(aa);
                    const int C = cfg.video_channels;
                    for (int c = 0; c < C; ++c)
                        for (int f = 0; f < clip_b.frames; ++f)
                            for (int y = 0; y < clip_b.height; ++y)
                                for (int x = 0; x < clip_b.width; ++x) {
                                    const int sy = y * clip_a.height / clip_b.height;
                                    const int sx = x * clip_a.width / clip_b.width;
                                    vb[((c * clip_b.frames + f) * clip_b.height + y) * clip_b.width + x] =
                                        va[((c * clip_a.frames + f) * clip_a.height + sy) * clip_a.width + sx];
                                }
                    lx::flow_add_noise(vb, nb_v, lx::SIGMAS_B[0]);
                    ab = aa;
                    lx::flow_add_noise(ab, nb_a, lx::SIGMAS_B[0]);
                };
                const auto t0 = std::chrono::steady_clock::now();
                r.timings = model.denoise_8plus3(clip_a, va, aa, clip_b, vb, ab, next_stage, opt_a, opt_b);
                const auto t1 = std::chrono::steady_clock::now();
                r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                require(r.timings.size() == 11, "denoise_8plus3 must return 8 + 3 = 11 step timings");
                r.nan_inf += count_nonfinite_f32(vb) + count_nonfinite_f32(ab);
                for (const auto& t : r.timings) r.steps_total_ms += t.total_ms;
                r.final_v = std::move(vb);
                r.final_a = std::move(ab);
                return r;
            };

            const LoopOut warm = run_loop();
            warmup_wall_ms = warm.wall_ms;
            total_nan_inf += warm.nan_inf;
            std::cerr << "Mode 2 warmup 8+3 wall_ms=" << warm.wall_ms << '\n';

            constexpr int kTimedRuns = 3;
            std::vector<double> timed_walls, bcast_ms, prep_ms, out_ms;
            std::array<std::vector<double>, 11> step_acc;
            std::vector<std::vector<double>> hop_samples(ncards);
            std::vector<std::string> timed_v_sha(kTimedRuns), timed_a_sha(kTimedRuns);
            std::vector<float> timed0_v, timed0_a;
            bool timed_bw_ok = true;
            for (int r = 0; r < kTimedRuns; ++r) {
                LoopOut cur = run_loop();
                total_nan_inf += cur.nan_inf;
                timed_walls.push_back(cur.wall_ms);
                double b_sum = 0.0, p_sum = 0.0, o_sum = 0.0;
                for (size_t s = 0; s < 11; ++s) {
                    step_acc[s].push_back(cur.timings[s].total_ms);
                    b_sum += cur.timings[s].broadcast_ms;
                    p_sum += cur.timings[s].prepare_ms;
                    o_sum += cur.timings[s].output_ms;
                    for (size_t i = 0; i < ncards; ++i) hop_samples[i].push_back(cur.timings[s].hop_ms[i]);
                }
                bcast_ms.push_back(b_sum / 11.0);
                prep_ms.push_back(p_sum / 11.0);
                out_ms.push_back(o_sum / 11.0);
                timed_v_sha[static_cast<size_t>(r)] = sha256_hex(cur.final_v.data(), cur.final_v.size() * sizeof(float));
                timed_a_sha[static_cast<size_t>(r)] = sha256_hex(cur.final_a.data(), cur.final_a.size() * sizeof(float));
                if (r == 0) {
                    timed0_v = std::move(cur.final_v);
                    timed0_a = std::move(cur.final_a);
                } else {
                    if (!memcmp_eq(cur.final_v, timed0_v) || !memcmp_eq(cur.final_a, timed0_a)) timed_bw_ok = false;
                }
            }

            double stage_a_mean_acc = 0.0, stage_b_mean_acc = 0.0;
            for (int s = 0; s < 8; ++s) {
                double m = 0.0;
                for (double v : step_acc[s]) m += v;
                m /= static_cast<double>(step_acc[s].size());
                stage_a_step_ms[s] = m;
                stage_a_mean_acc += m;
                raw_step_ms.push_back(m);
            }
            for (int s = 8; s < 11; ++s) {
                double m = 0.0;
                for (double v : step_acc[s]) m += v;
                m /= static_cast<double>(step_acc[s].size());
                stage_b_step_ms[s - 8] = m;
                stage_b_mean_acc += m;
                raw_step_ms.push_back(m);
            }
            stage_a_step_mean_ms = stage_a_mean_acc / 8.0;
            stage_b_step_mean_ms = stage_b_mean_acc / 3.0;
            dit_8_plus_3_wall_ms = 0.0;
            for (double w : timed_walls) dit_8_plus_3_wall_ms += w;
            dit_8_plus_3_wall_ms /= static_cast<double>(timed_walls.size());

            bool hops_positive = true;
            for (size_t i = 0; i < ncards; ++i) {
                double sum = 0.0;
                for (double v : hop_samples[i]) sum += v;
                per_hop_mean_ms[i] = sum / static_cast<double>(hop_samples[i].size());
                if (!(per_hop_mean_ms[i] > 0.0)) hops_positive = false;
            }
            logs.add("mode2_per_hop_transfer_times_positive", hops_positive || ncards == 1);
            mean_broadcast_ms = summarize_ms(bcast_ms).mean_ms;
            mean_prepare_ms = summarize_ms(prep_ms).mean_ms;
            mean_output_ms = summarize_ms(out_ms).mean_ms;

            const LoopOut p1 = run_loop(), p2 = run_loop();
            total_nan_inf += p1.nan_inf + p2.nan_inf;
            final_v_sha = sha256_hex(p1.final_v.data(), p1.final_v.size() * sizeof(float));
            final_a_sha = sha256_hex(p1.final_a.data(), p1.final_a.size() * sizeof(float));
            const std::string v2_sha = sha256_hex(p2.final_v.data(), p2.final_v.size() * sizeof(float));
            const std::string a2_sha = sha256_hex(p2.final_a.data(), p2.final_a.size() * sizeof(float));

            const bool bw_p12 = memcmp_eq(p1.final_v, p2.final_v) && memcmp_eq(p1.final_a, p2.final_a);
            const bool bw_tp1 = memcmp_eq(timed0_v, p1.final_v) && memcmp_eq(timed0_a, p1.final_a);
            exact_bitwise = timed_bw_ok && bw_p12 && bw_tp1;
            bool all_sha_eq = (final_v_sha == v2_sha && final_a_sha == a2_sha);
            for (int r = 0; r < kTimedRuns; ++r)
                if (timed_v_sha[static_cast<size_t>(r)] != final_v_sha ||
                    timed_a_sha[static_cast<size_t>(r)] != final_a_sha) all_sha_eq = false;
            exact_sha_equal = all_sha_eq;
            final_v_l2 = l2_norm_f32(p1.final_v);
            final_a_l2 = l2_norm_f32(p1.final_a);
            logs.add("mode2_exact_repeat_bitwise_and_sha256", exact_bitwise && exact_sha_equal);
            logs.add("mode2_final_latents_nonzero_finite_l2", std::isfinite(final_v_l2) && std::isfinite(final_a_l2) &&
                     final_v_l2 > 0.0 && final_a_l2 > 0.0 && p1.nan_inf == 0 && p2.nan_inf == 0,
                     "\"video_l2\":" + finite_or_null(final_v_l2) + ",\"audio_l2\":" + finite_or_null(final_a_l2));
            {
                std::ostringstream rs;
                rs << "{\"pass1\":{\"video\":" << json_escape(final_v_sha) << ",\"audio\":" << json_escape(final_a_sha) << '}'
                   << ",\"pass2\":{\"video\":" << json_escape(v2_sha) << ",\"audio\":" << json_escape(a2_sha) << '}';
                for (int r = 0; r < kTimedRuns; ++r)
                    rs << ",\"timed_" << r << "\":{\"video\":" << json_escape(timed_v_sha[static_cast<size_t>(r)])
                       << ",\"audio\":" << json_escape(timed_a_sha[static_cast<size_t>(r)]) << '}';
                rs << '}';
                repeat_shas_json = rs.str();
            }

        }
        for (auto& q : queues) require(lx::QueueDrain::drain(q), "Mode 2 post-model queue drain failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        for (auto& q : queues) (void)lx::QueueDrain::drain(q);
    }

    const RssSample rss = rss_mon.finish();
    vmhwm_peak = rss.hwm_bytes;
    vmrss_final = rss.rss_bytes;
    vmhwm_ok = (vmhwm_peak > 0 && vmhwm_peak <= kHwmCapBytes);
    if (!vmhwm_ok) std::cerr << "Mode 2 VmHWM cap exceeded: " << vmhwm_peak << " > " << kHwmCapBytes << '\n';

    const double dit_wall_s = dit_8_plus_3_wall_ms / 1000.0;
    const bool ok = logs.all_ok() && total_nan_inf == 0 && exact_bitwise && exact_sha_equal && vmhwm_ok &&
                    tensor_count == kExpectedTensorCount && context_tokens_out == 1024;

    std::ostringstream hop_json;
    hop_json << std::setprecision(10) << '{';
    for (size_t i = 0; i < ncards && ncards > 1; ++i) {
        if (i) hop_json << ',';
        hop_json << json_escape(std::to_string(i) + "_to_" + std::to_string((i + 1) % ncards))
                 << ':' << per_hop_mean_ms[i];
    }
    hop_json << '}';

    std::ostringstream js;
    js << std::setprecision(10)
       << "{\n  \"mode\": " << json_escape(kMode2Name) << ",\n"
       << "  \"ok\": " << (ok ? "true" : "false") << ",\n"
       << "  \"verification_kind\": \"live_4card_48block_pipeline_euler_8plus3_exact_repeat_sha256_no_full_cpu_ref\",\n"
       << "  \"transformer\": " << json_escape(h.transformer_path) << ",\n"
       << "  \"devices\": " << int_array_json(h.device_indices) << ",\n"
       << "  \"bdfs\": " << str_array_json(h.actual_bdfs) << ",\n"
       << "  \"block_split\": " << int_array_json(h.split) << ",\n"
       << "  \"tensor_count\": " << tensor_count << ",\n"
       << "  \"non_block_tensors\": " << non_block_count << ",\n"
       << "  \"block_tensors\": " << block_count << ",\n"
       << "  \"schema_stored_weight_bytes\": " << stored_file_bytes << ",\n"
       << "  \"weight_load_wall_s\": " << load_s << ",\n"
       << "  \"weight_layout\": \"Vnni16_prepacked_on_device_streamed_le_16MiB_MADV_DONTNEED\",\n"
       << "  \"hop_mode\": \"HostStaged_PCIe\",\n"
       << "  \"sampler\": \"Euler (plain flow_euler_step)\",\n"
       << "  \"exact_repeat_bitwise\": " << (exact_bitwise ? "true" : "false") << ",\n"
       << "  \"exact_repeat_sha256_equal\": " << (exact_sha_equal ? "true" : "false") << ",\n"
       << "  \"nan_inf_count\": " << total_nan_inf << ",\n"
       << "  \"vmhwm_cap_ok\": " << (vmhwm_ok ? "true" : "false") << ",\n"
       << "  \"vmhwm_bytes\": " << vmhwm_peak << ",\n"
       << "  \"host_memory\": {\"vmrss_bytes\":" << vmrss_final << ",\"vmhwm_peak_bytes\":" << vmhwm_peak
       << ",\"vmhwm_cap_bytes\":" << kHwmCapBytes << ",\"vmhwm_cap_ok\":" << (vmhwm_ok ? "true" : "false") << "},\n"
       << "  \"per_card_vram\": " << per_card_vram_json << ",\n"
       << "  \"per_hop_transfer_ms\": " << hop_json.str() << ",\n"
       << "  \"per_hop_transfer_ms_basis\": \"mean of Ltx25StepTiming.hop_ms[i] over 11 steps x 3 timed runs (i -> (i+1)%4; hop 3 is last card returning to card 0)\",\n"
       << "  \"per_hop_payload_bytes_stage_a\": " << (2ULL * (304ULL * 4096ULL + 151ULL * 2048ULL)) << ",\n"
       << "  \"per_hop_payload_bytes_stage_b\": " << (2ULL * (1216ULL * 4096ULL + 151ULL * 2048ULL)) << ",\n"
       << "  \"tokens\": {\"video_stage_a\":304,\"video_stage_b\":1216,\"audio\":151,\"txt\":1024},"
       << "\n  \"context_tokens\": " << context_tokens_out << ",\n"
       << "  \"text_conditioning\": {\"raw_text_tokens\":896,\"learnable_registers_used\":128,\"context_tokens\":1024,"
          "\"states_source\":\"deterministic_prng_projected_text_states_into_real_connectors\"},\n"
       << "  \"connector_encode_ms\": " << connector_encode_ms << ",\n"
       << "  \"stage_a_step_ms\": " << double_array_json(stage_a_step_ms) << ",\n"
       << "  \"stage_b_step_ms\": " << double_array_json(stage_b_step_ms) << ",\n"
       << "  \"stage_a_step_mean_ms\": " << stage_a_step_mean_ms << ",\n"
       << "  \"stage_b_step_mean_ms\": " << stage_b_step_mean_ms << ",\n"
       << "  \"all_11_steps_mean_ms\": " << double_array_json(raw_step_ms) << ",\n"
       << "  \"warmup_runs\": 1,\n  \"timed_runs\": 3,\n  \"exact_repeat_passes\": 2,\n"
       << "  \"warmup_wall_ms\": " << warmup_wall_ms << ",\n"
       << "  \"dit_8_plus_3_wall_ms\": " << dit_8_plus_3_wall_ms << ",\n"
       << "  \"dit_8_plus_3_wall_s\": " << dit_wall_s << ",\n"
       << "  \"mean_prepare_ms_per_step\": " << mean_prepare_ms << ",\n"
       << "  \"mean_broadcast_ms_per_step\": " << mean_broadcast_ms << ",\n"
       << "  \"mean_output_ms_per_step\": " << mean_output_ms << ",\n"
       << "  \"comfyui_4xb70_baseline_s\": " << kComfyUi4xB70BaselineS << ",\n"
       << "  \"diagnostic_comparison_scope\": \"diagnostic 8+3 DiT wall time only (excludes text encoder, VAE decode and weight load); uses synthetic conditioning, plain Euler (not euler_ancestral), and deterministic 2x nearest-neighbour upsample instead of the upscaler VAE — no matched speedup claim\",\n"
       << "  \"final_latents_fp32_sha256\": {\"video\":" << json_escape(final_v_sha)
       << ",\"audio\":" << json_escape(final_a_sha) << "},\n"
       << "  \"repeat_sha256_passes\": " << (repeat_shas_json.empty() ? "{}" : repeat_shas_json) << ",\n"
       << "  \"final_latents_l2\": {\"video\":" << finite_or_null(final_v_l2) << ",\"audio\":" << finite_or_null(final_a_l2) << "},\n"
       << "  \"checks_pass\": " << logs.pass_count << ",\n  \"checks_fail\": " << logs.fail_count << ",\n"
       << "  \"checks\": " << logs.to_json_array() << "\n}\n";
    if (!h.json_out.empty()) write_json_atomic(h.json_out, js.str(), h.transformer_path);
    std::cout << js.str();
    return ok ? 0 : 1;
}

}  // namespace
