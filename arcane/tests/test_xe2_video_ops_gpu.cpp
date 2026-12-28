// test_xe2_video_ops_gpu.cpp — Decoupled Card-4 GPU harness for Wave-54 xe2_video_ops + LTX 2.5 AV block.
//
// Decoupled by design: includes Track A's ltx25_dit.hpp + xe2_video_ops.hpp (which pull
// ltx25_loader.hpp / ltx25_types.hpp) and SYCL — NO xe2_gemv.hpp / xe2_ops.hpp / device.hpp.
// Target: < 25 instantiated kernels, -Wall -Wextra -Werror, BDF gate BEFORE any allocation,
// LIFO QueueDrain + 20 ms post-free drain, atomic JSON receipts, VmHWM <= 2.5 GiB in Mode 2.
//
// Build (by orchestrator AFTER Track A header is present; Track B never runs icpx/ocloc/GPU):
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//     -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel \
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models \
//     arcane/tests/test_xe2_video_ops_gpu.cpp -o /tmp/w54/test_xe2_video_ops_gpu -ldl
//
// Mode 1 (synthetic, no weights):
//   /tmp/w54/test_xe2_video_ops_gpu [--device 4] [--expect-bdf 0000:a3:00.0] [--json out.json]
// Mode 2 (real Block 0, 84 tensors, 737.7 MiB):
//   /tmp/w54/test_xe2_video_ops_gpu --transformer <safetensors> --device 4 \
//     --expect-bdf 0000:a3:00.0 [--json out.json]

#include "ltx25_dit.hpp"
#include "xe2_video_ops.hpp"

#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define XE2_VIDEO_TEST_HAS_L0 1
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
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
#include <memory>
#include <numeric>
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

constexpr uint64_t kHwmCapBytes = 2684354560ULL;  // 2.5 GiB exact host VmHWM cap for Mode 2
constexpr uint64_t kVramReserveBytes = uint64_t{2} << 30;  // 2 GiB free-VRAM safety reserve

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

// ---------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (64-byte streaming, no heap allocation)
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
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        });
    }
    ~RssMonitor() { stop_and_join(); }

    RssSample finish() {
        stop_and_join();
        if (failed_.load(std::memory_order_relaxed))
            throw std::runtime_error("RSS monitor failed reading /proc/self/status (fail closed)");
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
#if XE2_VIDEO_TEST_HAS_L0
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

struct BdfAddress {
    uint32_t domain = 0, bus = 0, device = 0, function = 0;
};

bool parse_bdf(const std::string& s, BdfAddress& out) {
    auto hex_val = [](char c) -> int {
        const char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lc >= '0' && lc <= '9') return lc - '0';
        if (lc >= 'a' && lc <= 'f') return lc - 'a' + 10;
        return -1;
    };
    auto parse_hex = [&](size_t pos, size_t len, uint32_t& dst) {
        uint32_t v = 0;
        for (size_t i = 0; i < len; ++i) {
            const int h = hex_val(s[pos + i]);
            if (h < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        dst = v;
        return true;
    };
    BdfAddress parsed{};
    size_t dev_pos = 0;
    if (s.size() == 12) {
        if (s[4] != ':' || s[7] != ':' || s[10] != '.') return false;
        if (!parse_hex(0, 4, parsed.domain) || !parse_hex(5, 2, parsed.bus)) return false;
        dev_pos = 8;
    } else if (s.size() == 7) {
        if (s[2] != ':' || s[5] != '.') return false;
        parsed.domain = 0;
        if (!parse_hex(0, 2, parsed.bus)) return false;
        dev_pos = 3;
    } else {
        return false;
    }
    if (!parse_hex(dev_pos, 2, parsed.device) || !parse_hex(dev_pos + 3, 1, parsed.function)) return false;
    if (parsed.bus > 0xff || parsed.device > 0x1f || parsed.function > 7) return false;
    out = parsed;
    return true;
}

std::string canonical_bdf(const BdfAddress& a) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", unsigned(a.domain), unsigned(a.bus),
                  unsigned(a.device), unsigned(a.function));
    return std::string(buf);
}

bool bdf_matches(const std::string& actual, const std::string& expected) {
    BdfAddress a{}, e{};
    if (!parse_bdf(actual, a) || !parse_bdf(expected, e)) return false;
    return canonical_bdf(a) == canonical_bdf(e);
}

// Strict canonical expected BDF: lowercase 0000:dd:dd.d 12-char form after lowercasing hex digits.
bool normalize_expected_bdf(const std::string& raw, std::string& canonical) {
    BdfAddress b{};
    if (!parse_bdf(raw, b)) return false;
    canonical = canonical_bdf(b);
    return raw.size() == 12 || raw.size() == 7;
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
// JSON escaping + atomic write + non-aliasing guard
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

void write_json_atomic(const std::string& path, const std::string& text, const std::string& forbid_input = "") {
    require(!path.empty(), "output JSON path must not be empty");
    if (!forbid_input.empty())
        require(!paths_alias(path, forbid_input), "output JSON must not alias input file: " + path);
    std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = ::mkstemp(buf.data());
    require(fd >= 0, "mkstemp failed for temporary output JSON: " + path);
    const std::string tmp(buf.data());
    try {
        size_t off = 0;
        while (off < text.size()) {
            const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
            require(n > 0, "write failed for temporary output JSON: " + tmp);
            off += static_cast<size_t>(n);
        }
        require(::fsync(fd) == 0, "fsync failed for temporary output JSON: " + tmp);
        require(::close(fd) == 0, "close failed for temporary output JSON: " + tmp);
        std::error_code ec;
        std::filesystem::rename(std::filesystem::path(tmp), std::filesystem::path(path), ec);
        require(!ec, "atomic rename of output JSON failed: " + ec.message());
    } catch (...) {
        (void)::close(fd);
        remove_path_noexcept(tmp);
        throw;
    }
}

// ---------------------------------------------------------------------------
// Deterministic PRNG, BF16 helpers and comparison stats
// ---------------------------------------------------------------------------
uint64_t sm64_next(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float uniform_signed(uint64_t& st) {
    const uint32_t u = static_cast<uint32_t>(sm64_next(st) >> 40);  // 24-bit entropy
    return (static_cast<float>(u) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

std::vector<uint16_t> make_bf16_bits(uint64_t& rng, size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = lx::f32_to_bf16(uniform_signed(rng) * scale);
    return v;
}

std::vector<float> bf16_bits_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = lx::bf16_to_f32(v[i]);
    return out;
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

void append_diff_json(std::ostringstream& os, const DiffStats& d) {
    os << std::setprecision(10) << "{\"rel_l2\":" << d.rel_l2 << ",\"max_abs\":" << d.max_abs
       << ",\"cosine\":" << d.cosine << ",\"count\":" << d.count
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

    void add(const std::string& name, bool pass, const std::string& extra_json_fields) {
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

struct TempPathGuard {
    explicit TempPathGuard(std::string p) : path(std::move(p)) {}
    TempPathGuard(const TempPathGuard&) = delete;
    TempPathGuard& operator=(const TempPathGuard&) = delete;
    ~TempPathGuard() { remove_path_noexcept(path); }
    std::string path;
};

}  // namespace

struct SyntheticStBuilder {
    struct Entry {
        std::string name;
        std::string dtype;  // "BF16" or "F32"
        std::vector<int64_t> shape;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };
    std::vector<Entry> entries;
    std::vector<uint8_t> payload;

    void add_bf16(const std::string& key, std::vector<int64_t> shape, const std::vector<uint16_t>& vals) {
        uint64_t numel = 1;
        for (int64_t d : shape) {
            require(d >= 0, "negative synthetic dim");
            numel *= static_cast<uint64_t>(d);
        }
        require(numel == vals.size(), "synthetic BF16 tensor numel mismatch for " + key);
        const uint64_t bytes = vals.size() * 2ULL;
        entries.push_back({key, "BF16", std::move(shape), payload.size(), bytes});
        const auto* raw = reinterpret_cast<const uint8_t*>(vals.data());
        payload.insert(payload.end(), raw, raw + bytes);
    }

    void add_f32(const std::string& key, std::vector<int64_t> shape, const std::vector<float>& vals) {
        uint64_t numel = 1;
        for (int64_t d : shape) {
            require(d >= 0, "negative synthetic dim");
            numel *= static_cast<uint64_t>(d);
        }
        require(numel == vals.size(), "synthetic F32 tensor numel mismatch for " + key);
        const uint64_t bytes = vals.size() * 4ULL;
        entries.push_back({key, "F32", std::move(shape), payload.size(), bytes});
        const auto* raw = reinterpret_cast<const uint8_t*>(vals.data());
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


namespace vid = b70::kernels::video;

namespace {

// Kernel-count note (<25 target):
// Track A's vid::launch_bf16_xmx_gemm() instantiates XmxGemmKernel<uint16_t, Act, Layout> (4 kernels:
// Act={None,GeluTanh} x Layout={RowMajor,Vnni16}, internal RB=4, CB=2) and SpmdGemmKernel<uint16_t, Layout>
// (2 kernels) plus one FP32-output check in Mode 1. Total remains strictly under the 25-kernel budget.
constexpr size_t kPlannedKernelBudget = 24;
static_assert(kPlannedKernelBudget < 25, "kernel budget must stay below 25");

struct BoundedGpuOps {
    sycl::queue& q_;

    void gemm(const uint16_t* a, vid::Bf16Weights w, const uint16_t* bias, uint16_t* out, int m, int n, int k,
              vid::Activation act) {
        vid::launch_bf16_xmx_gemm<uint16_t>(q_, a, w, bias, out, m, n, k, act);
    }
    void rms_norm(uint16_t* x, const uint16_t* weight, int tokens, int dim, float eps) {
        vid::launch_rms_norm<uint16_t>(q_, x, weight, x, tokens, dim, eps);
    }
    void rope(uint16_t* x, const lx::Ltx25RopeView& t, int tokens, int heads, int head_dim) {
        vid::launch_rope_split_half(q_, x, t.cos, t.sin, tokens, heads, head_dim);
    }
    void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* gate, uint16_t* out, int m,
                   int n, int heads, int head_dim, float gate_scale) {
        vid::launch_bidir_attn(q_, q, k, v, gate, out, m, n, heads, head_dim, gate_scale);
    }
    void adaln(const uint16_t* x, uint16_t* out, const vid::FrameParam& scale, const vid::FrameParam& shift, int tokens,
               int dim, float eps, bool normalize) {
        vid::launch_adaln_rms_modulate<uint16_t>(q_, x, out, scale, shift, tokens, dim, eps, normalize);
    }
    void residual(uint16_t* x, const uint16_t* y, const vid::FrameParam& gate, int tokens, int dim, bool round_product) {
        vid::launch_gated_residual_add<uint16_t>(q_, x, y, gate, tokens, dim, round_product);
    }
};

lx::DevAlloc<uint16_t> upload_u16(sycl::queue& q, const std::vector<uint16_t>& h) {
    require(!h.empty(), "upload_u16 empty host vector");
    lx::DevAlloc<uint16_t> d(q, h.size());
    const lx::QueueDrain drain(q);
    q.memcpy(d.get(), h.data(), h.size() * sizeof(uint16_t)).wait_and_throw();
    return d;
}

lx::DevAlloc<uint16_t> alloc_u16(sycl::queue& q, size_t n) {
    return lx::DevAlloc<uint16_t>(q, n);
}

std::vector<uint16_t> download_bits(sycl::queue& q, const uint16_t* d, size_t n) {
    std::vector<uint16_t> h(n);
    const lx::QueueDrain drain(q);
    q.memcpy(h.data(), d, n * sizeof(uint16_t)).wait_and_throw();
    return h;
}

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
    os << std::setprecision(10) << "{\"mean_ms\":" << s.mean_ms << ",\"median_ms\":" << s.median_ms << ",\"min_ms\":" << s.min_ms
       << ",\"max_ms\":" << s.max_ms << ",\"stdev_ms\":" << s.stdev_ms << '}';
    return os.str();
}

// Streams one block's 84 tensors through <=16 MiB staging into a single device allocation (VNNI prepack for matrices).
struct DeviceBlockWeights {
    lx::Ltx25AvBlockWeights weights;
    lx::DevAlloc<uint16_t> storage;
    lx::DevAlloc<uint16_t> staging;
    size_t tensor_count = 0;
    uint64_t file_stored_bytes = 0;
    size_t rounded_f32_to_bf16 = 0;
    uint64_t device_weight_bytes = 0;
};

void upload_block_weights(const lx::SingleSafetensorsFile& file, const lx::Ltx25AvBlockConfig& cfg, int block,
                          vid::WeightLayout layout, sycl::queue& q, DeviceBlockWeights& out,
                          size_t chunk_bytes = lx::kLtx25UploadChunk) {
    out.weights.layout = layout;
    const std::vector<lx::Ltx25BlockTensor> want = lx::ltx25_av_block_tensors(cfg, out.weights);
    require(want.size() == 84, "BasicAVTransformerBlock tensor plan must have 84 entries, got " + std::to_string(want.size()));
    const std::string prefix = lx::ltx25_dit_prefix(file);
    const std::vector<const lx::StTensor*> have = lx::bind_ltx25_av_block(file, prefix, block, want);
    require(have.size() == 84, "bound Block tensor list must have 84 tensors");

    const uint64_t total_elems = lx::ltx25_av_block_elems(cfg, layout);
    lx::require_free_vram(q, total_elems * sizeof(uint16_t) + chunk_bytes, kVramReserveBytes);

    out.storage = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(total_elems));
    out.staging = lx::DevAlloc<uint16_t>(q, chunk_bytes / sizeof(uint16_t));
    const lx::QueueDrain drain(q);  // declared after storage+staging: drains before they are freed

    uint64_t elem_offset = 0;
    out.tensor_count = want.size();
    out.file_stored_bytes = 0;
    out.rounded_f32_to_bf16 = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const lx::Ltx25BlockTensor& e = want[i];
        const lx::StTensor& t = *have[i];
        out.file_stored_bytes += t.bytes;
        const bool pack = (e.kind == lx::Ltx25TensorKind::Matrix && layout == vid::WeightLayout::Vnni16);
        uint16_t* const dst_base = out.storage.get() + elem_offset;
        const size_t cols = static_cast<size_t>(e.cols);
        out.rounded_f32_to_bf16 += lx::detail::stream_bf16_rows(
            file, t, e, pack ? 16 : 1, chunk_bytes,
            [&](int first, int count, const std::byte* src) {
                const size_t bytes = static_cast<size_t>(count) * cols * sizeof(uint16_t);
                if (!pack) {
                    q.memcpy(dst_base + static_cast<size_t>(first) * cols, src, bytes).wait_and_throw();
                    return;
                }
                q.memcpy(out.staging.get(), src, bytes).wait_and_throw();
                vid::launch_pack_bf16_vnni(q, out.staging.get(), dst_base, first, count, e.rows, e.cols).wait_and_throw();
            }, [&]() { (void)lx::QueueDrain::drain(q); });
        *e.slot = dst_base;
        elem_offset += static_cast<size_t>(lx::ltx25_stored_elems(e, layout));
    }
    q.wait_and_throw();
    out.device_weight_bytes = elem_offset * sizeof(uint16_t);
    // Release staging device buffer promptly after load (outside timed region); keep storage resident.
    out.staging = lx::DevAlloc<uint16_t>();
    require(lx::QueueDrain::drain(q), "queue drain after staging release failed");
}

// Device storage for a clip's inputs + persistent block scratch + RoPE tables (0 per-step allocations).
struct BlockDeviceEnv {
    lx::Ltx25AvLimits limits{};
    lx::Ltx25AvScratch scratch;
    lx::DevAlloc<uint16_t> scratch_mem, rope_mem;
    lx::Ltx25RopeViews rope;

    // Persistent input arrays on device (vx_init/ax_init are pristine; vx/ax updated in place by graph).
    lx::DevAlloc<uint16_t> vx_init, ax_init, vx, ax, v_context, a_context;
    lx::DevAlloc<uint16_t> v_time, a_time, v_prompt, a_prompt, v_cross, a_cross, v_cross_gate, a_cross_gate;

    lx::Ltx25Timestep v_time_h{}, a_time_h{}, v_prompt_h{}, a_prompt_h{}, v_cross_h{}, a_cross_h{}, v_cross_gate_h{}, a_cross_gate_h{};

    uint64_t rope_v_self_cap_ = 0, rope_v_cross_cap_ = 0, rope_a_self_cap_ = 0, rope_a_cross_cap_ = 0;
    int rope_v_dim_ = 0, rope_a_dim_ = 0;

    void allocate_all(sycl::queue& q, const lx::Ltx25AvBlockConfig& cfg, const lx::Ltx25AvLimits& lim) {
        limits = lim;
        lx::check_ltx25_limits(limits);
        rope_v_dim_ = cfg.v_dim();
        rope_a_dim_ = cfg.a_dim();
        const uint64_t scratch_elems = lx::plan_ltx25_scratch(cfg, limits, nullptr, scratch);
        lx::require_free_vram(q, scratch_elems * 2 + uint64_t{256} * 1024 * 1024, kVramReserveBytes);
        scratch_mem = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(scratch_elems));
        lx::plan_ltx25_scratch(cfg, limits, scratch_mem.get(), scratch);

        const uint64_t vt = static_cast<uint64_t>(limits.v_tokens);
        const uint64_t at = static_cast<uint64_t>(limits.a_tokens);
        const uint64_t v_half = static_cast<uint64_t>(cfg.v_dim() / 2);
        const uint64_t a_half = static_cast<uint64_t>(cfg.a_dim() / 2);
        rope_v_self_cap_ = vt * v_half;
        rope_v_cross_cap_ = at ? vt * a_half : 0;
        rope_a_self_cap_ = at * a_half;
        rope_a_cross_cap_ = at * a_half;
        uint64_t rope_total = 0;
        const auto reserve_pair = [&](uint64_t elems) {
            rope_total += lx::ltx25_align32(elems) * 2;
        };
        reserve_pair(rope_v_self_cap_);
        if (at > 0) {
            reserve_pair(rope_v_cross_cap_);
            reserve_pair(rope_a_self_cap_);
            reserve_pair(rope_a_cross_cap_);
        }
        rope_mem = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(rope_total));
        uint64_t off = 0;
        const auto place_pair = [&](lx::Ltx25RopeView& view, uint64_t elems) {
            view.cos = rope_mem.get() + off;
            off += lx::ltx25_align32(elems);
            view.sin = rope_mem.get() + off;
            off += lx::ltx25_align32(elems);
        };
        place_pair(rope.v_self, rope_v_self_cap_);
        if (at > 0) {
            place_pair(rope.v_cross, rope_v_cross_cap_);
            place_pair(rope.a_self, rope_a_self_cap_);
            place_pair(rope.a_cross, rope_a_cross_cap_);
        }
    }

    void upload_rope(sycl::queue& q, const lx::Ltx25RopeHost& r) {
        const lx::QueueDrain drain(q);
        const auto put = [&](const vid::RopeTable<uint16_t>& t, const lx::Ltx25RopeView& v, uint64_t cap, int dim) {
            require(t.tokens > 0 && t.half == dim / 2, "RoPE host table shape mismatch");
            const size_t expected = static_cast<size_t>(t.tokens) * static_cast<size_t>(t.half);
            require(t.cos.size() == expected && t.sin.size() == expected && expected <= cap,
                    "RoPE host table empty/mismatched or exceeds device slot capacity");
            q.memcpy(const_cast<uint16_t*>(v.cos), t.cos.data(), expected * sizeof(uint16_t)).wait_and_throw();
            q.memcpy(const_cast<uint16_t*>(v.sin), t.sin.data(), expected * sizeof(uint16_t)).wait_and_throw();
        };
        put(r.v_self, rope.v_self, rope_v_self_cap_, rope_v_dim_);
        if (limits.a_tokens > 0) {
            put(r.v_cross, rope.v_cross, rope_v_cross_cap_, rope_a_dim_);
            put(r.a_self, rope.a_self, rope_a_self_cap_, rope_a_dim_);
            put(r.a_cross, rope.a_cross, rope_a_cross_cap_, rope_a_dim_);
        }
        q.wait_and_throw();
    }

    void upload_inputs(sycl::queue& q, const lx::Ltx25AvBlockInputs& h, int V, int A, int VC, int AC) {
        const size_t v_tokens = static_cast<size_t>(h.v_tokens), a_tokens = static_cast<size_t>(h.a_tokens);
        const size_t vc_tokens = static_cast<size_t>(h.v_context_tokens), ac_tokens = static_cast<size_t>(h.a_context_tokens);
        auto vec_of = [](const uint16_t* p, size_t n) { return std::vector<uint16_t>(p, p + n); };
        vx_init = upload_u16(q, vec_of(h.vx, v_tokens * static_cast<size_t>(V)));
        vx = upload_u16(q, vec_of(h.vx, v_tokens * static_cast<size_t>(V)));
        v_context = upload_u16(q, vec_of(h.v_context, vc_tokens * static_cast<size_t>(VC)));
        v_time_h = h.v_time;
        v_time = upload_u16(q, vec_of(h.v_time.data, static_cast<size_t>(h.v_time.rows) * 9 * static_cast<size_t>(V)));
        v_prompt_h = h.v_prompt;
        v_prompt = upload_u16(q, vec_of(h.v_prompt.data, static_cast<size_t>(h.v_prompt.rows) * 2 * static_cast<size_t>(VC)));

        if (a_tokens > 0) {
            ax_init = upload_u16(q, vec_of(h.ax, a_tokens * static_cast<size_t>(A)));
            ax = upload_u16(q, vec_of(h.ax, a_tokens * static_cast<size_t>(A)));
            a_context = upload_u16(q, vec_of(h.a_context, ac_tokens * static_cast<size_t>(AC)));
            a_time_h = h.a_time;
            a_time = upload_u16(q, vec_of(h.a_time.data, static_cast<size_t>(h.a_time.rows) * 9 * static_cast<size_t>(A)));
            a_prompt_h = h.a_prompt;
            a_prompt = upload_u16(q, vec_of(h.a_prompt.data, static_cast<size_t>(h.a_prompt.rows) * 2 * static_cast<size_t>(AC)));
            v_cross_h = h.v_cross;
            v_cross = upload_u16(q, vec_of(h.v_cross.data, static_cast<size_t>(h.v_cross.rows) * 4 * static_cast<size_t>(V)));
            a_cross_h = h.a_cross;
            a_cross = upload_u16(q, vec_of(h.a_cross.data, static_cast<size_t>(h.a_cross.rows) * 4 * static_cast<size_t>(A)));
            v_cross_gate_h = h.v_cross_gate;
            v_cross_gate = upload_u16(q, vec_of(h.v_cross_gate.data, static_cast<size_t>(h.v_cross_gate.rows) * static_cast<size_t>(V)));
            a_cross_gate_h = h.a_cross_gate;
            a_cross_gate = upload_u16(q, vec_of(h.a_cross_gate.data, static_cast<size_t>(h.a_cross_gate.rows) * static_cast<size_t>(A)));
        }
    }

    lx::Ltx25AvBlockInputs make_dev_inputs(int v_tokens, int a_tokens, int vc_tokens, int ac_tokens) const {
        lx::Ltx25AvBlockInputs in{};
        in.v_tokens = v_tokens;
        in.a_tokens = a_tokens;
        in.v_context_tokens = vc_tokens;
        in.a_context_tokens = ac_tokens;
        in.vx = vx.get();
        in.ax = ax.get();
        in.v_context = v_context.get();
        in.a_context = a_context.get();
        in.v_time = {v_time.get(), v_time_h.rows, v_time_h.tokens_per_row};
        in.a_time = {a_time.get(), a_time_h.rows, a_time_h.tokens_per_row};
        in.v_prompt = {v_prompt.get(), v_prompt_h.rows, v_prompt_h.tokens_per_row};
        in.a_prompt = {a_prompt.get(), a_prompt_h.rows, a_prompt_h.tokens_per_row};
        in.v_cross = {v_cross.get(), v_cross_h.rows, v_cross_h.tokens_per_row};
        in.a_cross = {a_cross.get(), a_cross_h.rows, a_cross_h.tokens_per_row};
        in.v_cross_gate = {v_cross_gate.get(), v_cross_gate_h.rows, v_cross_gate_h.tokens_per_row};
        in.a_cross_gate = {a_cross_gate.get(), a_cross_gate_h.rows, a_cross_gate_h.tokens_per_row};
        in.audio_to_video = true;
        in.video_to_audio = true;
        return in;
    }

    void reset_streams(sycl::queue& q, size_t v_elems, size_t a_elems) {
        q.memcpy(vx.get(), vx_init.get(), v_elems * sizeof(uint16_t));
        if (a_elems > 0) q.memcpy(ax.get(), ax_init.get(), a_elems * sizeof(uint16_t));
        q.wait_and_throw();
    }
};

struct HostInputStorage {
    std::vector<uint16_t> vx, ax, v_context, a_context;
    std::vector<uint16_t> v_time, a_time, v_prompt, a_prompt, v_cross, a_cross, v_cross_gate, a_cross_gate;
};

void fill_host_inputs(const lx::Ltx25AvBlockConfig& cfg, int frames, int height, int width, int a_tokens,
                      int vc_tokens, int ac_tokens, uint64_t seed, HostInputStorage& s, lx::Ltx25AvBlockInputs& in) {
    cfg.validate();
    require(a_tokens > 0 && frames > 0 && height > 0 && width > 0 && vc_tokens > 0 && ac_tokens > 0,
            "fill_host_inputs requires positive token counts");
    const int ppf = height * width;
    const int v_tokens = frames * ppf;
    const int V = cfg.v_dim(), A = cfg.a_dim(), VC = cfg.v_context_dim, AC = cfg.a_context_dim;
    uint64_t rng = seed;
    const auto fill = [&](std::vector<uint16_t>& v, size_t n, float scale) {
        v = make_bf16_bits(rng, n, scale);
    };
    fill(s.vx, static_cast<size_t>(v_tokens) * V, 0.15f);
    fill(s.ax, static_cast<size_t>(a_tokens) * A, 0.15f);
    fill(s.v_context, static_cast<size_t>(vc_tokens) * VC, 0.15f);
    fill(s.a_context, static_cast<size_t>(ac_tokens) * AC, 0.15f);
    fill(s.v_time, static_cast<size_t>(frames) * 9 * V, 0.05f);
    fill(s.a_time, static_cast<size_t>(a_tokens) * 9 * A, 0.05f);
    fill(s.v_prompt, static_cast<size_t>(2) * VC, 0.05f);
    fill(s.a_prompt, static_cast<size_t>(2) * AC, 0.05f);
    fill(s.v_cross, static_cast<size_t>(frames) * 4 * V, 0.05f);
    fill(s.a_cross, static_cast<size_t>(a_tokens) * 4 * A, 0.05f);
    fill(s.v_cross_gate, static_cast<size_t>(frames) * V, 0.05f);
    fill(s.a_cross_gate, static_cast<size_t>(a_tokens) * A, 0.05f);

    in = {};
    in.v_tokens = v_tokens;
    in.a_tokens = a_tokens;
    in.v_context_tokens = vc_tokens;
    in.a_context_tokens = ac_tokens;
    in.vx = s.vx.data();
    in.ax = s.ax.data();
    in.v_context = s.v_context.data();
    in.a_context = s.a_context.data();
    in.v_time = {s.v_time.data(), frames, ppf};
    in.a_time = {s.a_time.data(), a_tokens, 1};
    in.v_prompt = {s.v_prompt.data(), 1, vc_tokens};
    in.a_prompt = {s.a_prompt.data(), 1, ac_tokens};
    in.v_cross = {s.v_cross.data(), frames, ppf};
    in.a_cross = {s.a_cross.data(), a_tokens, 1};
    in.v_cross_gate = {s.v_cross_gate.data(), frames, ppf};
    in.a_cross_gate = {s.a_cross_gate.data(), a_tokens, 1};
    in.audio_to_video = true;
    in.video_to_audio = true;
    lx::check_ltx25_inputs(in);
}

// Builds a real-keyed 84-tensor synthetic safetensors file (model.diffusion_model.transformer_blocks.0.<name>).
std::string write_synthetic_block_file(const lx::Ltx25AvBlockConfig& cfg, uint64_t seed) {
    const std::string path = "/tmp/w54_synth_block0_" + std::to_string(static_cast<long long>(::getpid())) + ".safetensors";
    remove_path_noexcept(path);
    SyntheticStBuilder builder;
    lx::Ltx25AvBlockWeights dummy{};
    const std::vector<lx::Ltx25BlockTensor> want = lx::ltx25_av_block_tensors(cfg, dummy);
    require(want.size() == 84, "synthetic tensor plan != 84");
    uint64_t rng = seed;
    const std::string prefix = "model.diffusion_model.transformer_blocks.0.";
    for (const auto& e : want) {
        const size_t n = static_cast<size_t>(e.rows) * static_cast<size_t>(e.cols);
        if (e.kind == lx::Ltx25TensorKind::Table) {
            std::vector<float> vals(n);
            for (float& v : vals) v = 0.02f * uniform_signed(rng);
            builder.add_f32(prefix + e.name, e.shape(), vals);
        } else {
            std::vector<uint16_t> bits(n);
            if (e.kind == lx::Ltx25TensorKind::Vector && e.name.find("norm.weight") != std::string::npos) {
                for (uint16_t& b : bits) b = lx::f32_to_bf16(1.0f + 0.1f * uniform_signed(rng));
            } else if (e.kind == lx::Ltx25TensorKind::Vector) {
                for (uint16_t& b : bits) b = lx::f32_to_bf16(0.05f * uniform_signed(rng));
            } else {
                const float scale = 0.7f / std::sqrt(static_cast<float>(e.cols));
                for (uint16_t& b : bits) b = lx::f32_to_bf16(uniform_signed(rng) * scale);
            }
            builder.add_bf16(prefix + e.name, e.shape(), bits);
        }
    }
    builder.write(path);
    return path;
}

void run_primitive_tests(sycl::queue& q, uint64_t seed, CheckLog& logs, uint64_t& total_nan_inf) {
    uint64_t rng = seed;
    const auto f32_of_bits = [](const std::vector<uint16_t>& b) { return bf16_bits_to_f32(b); };

    // 1. pack_bf16_vnni: exact byte equality vs cpu_pack_bf16_vnni (aligned + padded odd tails).
    for (const auto& [N, K, first, count] : std::vector<std::array<int, 4>>{{80, 96, 0, 80}, {35, 21, 16, 19}}) {
        const std::vector<uint16_t> w_rm = make_bf16_bits(rng, static_cast<size_t>(N) * K, 0.5f);
        std::vector<uint16_t> w_cpu(vid::weight_elements(vid::WeightLayout::Vnni16, N, K), 0);
        vid::cpu_pack_bf16_vnni(w_rm.data(), w_cpu.data(), N, K);
        auto d_src = upload_u16(q, w_rm);
        auto d_dst = alloc_u16(q, w_cpu.size());
        q.memset(d_dst.get(), 0, w_cpu.size() * sizeof(uint16_t)).wait_and_throw();
        if (first > 0)
            vid::launch_pack_bf16_vnni(q, d_src.get(), d_dst.get(), 0, first, N, K).wait_and_throw();
        vid::launch_pack_bf16_vnni(q, d_src.get() + static_cast<size_t>(first) * K, d_dst.get(), first, count, N, K).wait_and_throw();
        const auto got = download_bits(q, d_dst.get(), w_cpu.size());
        size_t diff_elems = 0;
        for (size_t idx = 0; idx < w_cpu.size(); ++idx)
            diff_elems += (got[idx] != w_cpu[idx]);
        const bool exact = (diff_elems == 0);
        logs.add("pack_bf16_vnni_exact_vs_cpu_n" + std::to_string(N) + "_k" + std::to_string(K), exact,
                 "\"diff_elements\":" + std::to_string(diff_elems) + ",\"sha256\":" + json_escape(sha256_hex(got.data(), got.size() * 2)));
    }

    // 2. bf16_xmx_gemm w/ & w/o bias / gelu_tanh across Vnni16 XMX, RowMajor XMX, partial K=36, M=1, and Spmd fallback tails.
    struct GemmCase {
        std::string name;
        vid::WeightLayout layout;
        int M, N, K;
        bool bias;
        vid::Activation act;
        bool expect_xmx;
        bool misaligned_out = false;
    };
    const std::vector<GemmCase> gemm_cases = {
        {"gemm_vnni_plain_no_bias_xmx", vid::WeightLayout::Vnni16, 64, 256, 128, false, vid::Activation::None, true},
        {"gemm_vnni_m1_xmx", vid::WeightLayout::Vnni16, 1, 128, 64, true, vid::Activation::None, true},
        {"gemm_vnni_partial_k40_xmx", vid::WeightLayout::Vnni16, 17, 64, 40, false, vid::Activation::None, true},
        {"gemm_vnni_bias_xmx", vid::WeightLayout::Vnni16, 48, 256, 256, true, vid::Activation::None, true},
        {"gemm_vnni_gelu_tanh_no_bias_xmx", vid::WeightLayout::Vnni16, 33, 128, 128, false, vid::Activation::GeluTanh, true},
        {"gemm_vnni_bias_gelu_tanh_xmx", vid::WeightLayout::Vnni16, 32, 256, 256, true, vid::Activation::GeluTanh, true},
        {"gemm_rowmajor_plain_xmx", vid::WeightLayout::RowMajor, 32, 128, 128, false, vid::Activation::None, true},
        {"gemm_rowmajor_partial_k40_xmx", vid::WeightLayout::RowMajor, 19, 64, 40, true, vid::Activation::None, true},
        {"gemm_vnni_pitch8_k36_fallback", vid::WeightLayout::Vnni16, 17, 64, 36, false, vid::Activation::None, false},
        {"gemm_rowmajor_bias_gelu_tanh_xmx", vid::WeightLayout::RowMajor, 40, 256, 128, true, vid::Activation::GeluTanh, true},
        {"gemm_vnni_misaligned_out_fallback", vid::WeightLayout::Vnni16, 8, 64, 64, false, vid::Activation::None, false, true},
        {"gemm_vnni_spmd_tail_n24_k48", vid::WeightLayout::Vnni16, 13, 24, 48, true, vid::Activation::GeluTanh, false},
        {"gemm_rowmajor_spmd_tail_n20_k60", vid::WeightLayout::RowMajor, 9, 20, 60, false, vid::Activation::GeluTanh, false},
        {"gemm_rowmajor_spmd_odd_k45", vid::WeightLayout::RowMajor, 7, 48, 45, true, vid::Activation::None, false},
    };
    for (const auto& c : gemm_cases) {
        std::vector<uint16_t> w_rm = make_bf16_bits(rng, static_cast<size_t>(c.N) * c.K, 1.0f / std::sqrt(static_cast<float>(c.K)));
        std::vector<uint16_t> w_stored(static_cast<size_t>(vid::weight_elements(c.layout, c.N, c.K)), 0);
        if (c.layout == vid::WeightLayout::Vnni16)
            vid::cpu_pack_bf16_vnni(w_rm.data(), w_stored.data(), c.N, c.K);
        else
            w_stored = w_rm;
        std::vector<uint16_t> bias_h;
        uint16_t* bias_ptr = nullptr;
        if (c.bias) {
            bias_h = make_bf16_bits(rng, static_cast<size_t>(c.N), 0.1f);
            bias_ptr = bias_h.data();
        }
        const auto a_h = make_bf16_bits(rng, static_cast<size_t>(c.M) * c.K, 0.8f);
        std::vector<uint16_t> ref_bits(static_cast<size_t>(c.M) * c.N);
        vid::cpu_bf16_gemm(a_h.data(), vid::Bf16Weights{w_stored.data(), c.layout}, bias_ptr, ref_bits.data(), c.M, c.N, c.K, c.act);

        auto d_a = upload_u16(q, a_h);
        auto d_w_rm = upload_u16(q, w_rm);
        lx::DevAlloc<uint16_t> d_w_packed;
        if (c.layout == vid::WeightLayout::Vnni16) {
            d_w_packed = alloc_u16(q, w_stored.size());
            vid::launch_pack_bf16_vnni(q, d_w_rm.get(), d_w_packed.get(), 0, c.N, c.N, c.K).wait_and_throw();
        }
        const uint16_t* w_dev = (c.layout == vid::WeightLayout::Vnni16) ? d_w_packed.get() : d_w_rm.get();
        auto d_bias = bias_ptr ? upload_u16(q, bias_h) : lx::DevAlloc<uint16_t>();
        const size_t out_off = c.misaligned_out ? 2 : 0;  // 4B offset (non-16B aligned) must route to SpmdFallback
        auto d_out = alloc_u16(q, ref_bits.size() + out_off);
        uint16_t* out_ptr = d_out.get() + out_off;
        vid::launch_bf16_xmx_gemm<uint16_t>(q, d_a.get(), vid::Bf16Weights{w_dev, c.layout}, d_bias.get(), out_ptr, c.M, c.N, c.K, c.act);
        q.wait_and_throw();
        const auto got_bits = download_bits(q, out_ptr, ref_bits.size());
        const DiffStats d = compare_f32(f32_of_bits(got_bits), f32_of_bits(ref_bits));
        total_nan_inf += d.nan_inf_count;
        const auto route = vid::choose_gemm_route(reinterpret_cast<uintptr_t>(d_a.get()), reinterpret_cast<uintptr_t>(w_dev),
                                                  reinterpret_cast<uintptr_t>(d_bias.get()), reinterpret_cast<uintptr_t>(out_ptr),
                                                  c.layout, c.M, c.N, c.K);
        const bool xmx_selected = (route == vid::GemmRoute::Xmx);
        logs.add_diff(c.name, d, 0.005, 0.05);
        logs.add(c.name + "_route_ok", xmx_selected == c.expect_xmx,
                 "\"xmx_selected\":" + std::string(xmx_selected ? "true" : "false"));
    }

    // 2b. FP32-output GEMM check (exercises Element Out = float path).
    {
        const int M = 16, N = 64, K = 64;
        const auto a_h = make_bf16_bits(rng, static_cast<size_t>(M) * K, 0.6f);
        const auto w_rm = make_bf16_bits(rng, static_cast<size_t>(N) * K, 1.0f / std::sqrt(static_cast<float>(K)));
        std::vector<uint16_t> w_pk(vid::weight_elements(vid::WeightLayout::Vnni16, N, K), 0);
        vid::cpu_pack_bf16_vnni(w_rm.data(), w_pk.data(), N, K);
        std::vector<float> ref_f(static_cast<size_t>(M) * N);
        vid::cpu_bf16_gemm<float>(a_h.data(), vid::Bf16Weights{w_pk.data(), vid::WeightLayout::Vnni16}, nullptr, ref_f.data(), M, N, K, vid::Activation::None);
        auto d_a = upload_u16(q, a_h), d_w = upload_u16(q, w_pk);
        lx::DevAlloc<float> d_out(q, ref_f.size());
        vid::launch_bf16_xmx_gemm<float>(q, d_a.get(), vid::Bf16Weights{d_w.get(), vid::WeightLayout::Vnni16}, nullptr, d_out.get(), M, N, K, vid::Activation::None).wait_and_throw();
        std::vector<float> got_f(ref_f.size());
        {
            const lx::QueueDrain drain(q);
            q.memcpy(got_f.data(), d_out.get(), got_f.size() * sizeof(float)).wait_and_throw();
        }
        const DiffStats d = compare_f32(got_f, ref_f);
        total_nan_inf += d.nan_inf_count;
        logs.add_diff("gemm_vnni_fp32_out_xmx", d, 0.002, 0.01);
    }

    // 3. bidir_attn HD=64 and HD=128, self/cross, gated/ungated, plus non-multiple tails and extreme logits.
    struct AttnCase {
        std::string name;
        int mq, mk, heads, hd;
        bool gated;
        bool extreme = false;
    };
    const std::vector<AttnCase> attn_cases = {
        {"attn_hd64_self_ungated", 32, 32, 2, 64, false},
        {"attn_hd64_self_gated", 32, 32, 2, 64, true},
        {"attn_hd64_cross_ungated", 24, 40, 2, 64, false},
        {"attn_hd64_cross_gated", 24, 40, 4, 64, true},
        {"attn_hd64_tail_1x1", 1, 1, 2, 64, true},
        {"attn_hd64_tail_9x17", 9, 17, 2, 64, false},
        {"attn_hd128_self_ungated", 16, 16, 2, 128, false},
        {"attn_hd128_self_gated", 16, 16, 2, 128, true},
        {"attn_hd128_cross_ungated", 20, 36, 2, 128, false},
        {"attn_hd128_cross_gated", 20, 36, 4, 128, true},
        {"attn_hd128_tail_9x17", 9, 17, 2, 128, true},
        {"attn_hd64_extreme_logits", 8, 16, 2, 64, false, true},
    };
    for (const auto& c : attn_cases) {
        const size_t inner = static_cast<size_t>(c.heads) * c.hd;
        std::vector<uint16_t> qh, kh;
        if (c.extreme) {
            qh.assign(static_cast<size_t>(c.mq) * inner, lx::f32_to_bf16(40.0f));
            kh.assign(static_cast<size_t>(c.mk) * inner, lx::f32_to_bf16(-40.0f));
            for (int m = 0; m < c.mk; ++m)
                if (m == 3)
                    for (size_t d = 0; d < inner; ++d) kh[static_cast<size_t>(m) * inner + d] = lx::f32_to_bf16(40.0f);
        } else {
            qh = make_bf16_bits(rng, static_cast<size_t>(c.mq) * inner, 0.5f);
            kh = make_bf16_bits(rng, static_cast<size_t>(c.mk) * inner, 0.5f);
        }
        const auto vh = make_bf16_bits(rng, static_cast<size_t>(c.mk) * inner, 0.5f);
        std::vector<uint16_t> gate_h;
        if (c.gated) gate_h = make_bf16_bits(rng, static_cast<size_t>(c.mq) * c.heads, 1.5f);
        std::vector<uint16_t> ref_bits(static_cast<size_t>(c.mq) * inner);
        vid::cpu_bidir_attn(qh.data(), kh.data(), vh.data(), c.gated ? gate_h.data() : nullptr, ref_bits.data(),
                            c.mq, c.mk, c.heads, c.hd, 2.0f);
        auto dq = upload_u16(q, qh), dk = upload_u16(q, kh), dv = upload_u16(q, vh);
        auto dg = c.gated ? upload_u16(q, gate_h) : lx::DevAlloc<uint16_t>();
        auto dout = alloc_u16(q, ref_bits.size());
        vid::launch_bidir_attn(q, dq.get(), dk.get(), dv.get(), dg.get(), dout.get(), c.mq, c.mk, c.heads, c.hd, 2.0f).wait_and_throw();
        const auto g1 = download_bits(q, dout.get(), ref_bits.size());
        vid::launch_bidir_attn(q, dq.get(), dk.get(), dv.get(), dg.get(), dout.get(), c.mq, c.mk, c.heads, c.hd, 2.0f).wait_and_throw();
        const auto g2 = download_bits(q, dout.get(), ref_bits.size());
        const DiffStats d = compare_f32(f32_of_bits(g1), f32_of_bits(ref_bits));
        total_nan_inf += d.nan_inf_count;
        logs.add_diff(c.name, d, 0.005, 0.05);
        logs.add(c.name + "_exact_repeat", g1 == g2 && d.nan_inf_count == 0,
                 "\"bitwise_equal\":" + std::string(g1 == g2 ? "true" : "false"));
    }

    // 4. rope_split_half vs cpu_apply_rope_split_half (BF16 tables as in block).
    {
        const int tokens = 20, heads = 4, hd = 64;
        std::vector<float> pos(tokens);
        for (int i = 0; i < tokens; ++i) pos[static_cast<size_t>(i)] = static_cast<float>(i) * 0.75f;
        const vid::RopeSpec spec{heads, hd, 10000.0, vid::RopeGridPrecision::Fp32};
        const auto tab = vid::cpu_build_rope_1d<uint16_t>(pos, 20.0, spec);
        const auto x0 = make_bf16_bits(rng, static_cast<size_t>(tokens) * heads * hd, 0.7f);
        std::vector<uint16_t> x_ref = x0;
        vid::cpu_apply_rope_split_half(x_ref.data(), tab.cos.data(), tab.sin.data(), tokens, heads, hd);
        auto dx = upload_u16(q, x0);
        auto dc = upload_u16(q, tab.cos), ds = upload_u16(q, tab.sin);
        vid::launch_rope_split_half(q, dx.get(), dc.get(), ds.get(), tokens, heads, hd).wait_and_throw();
        const auto got = download_bits(q, dx.get(), x_ref.size());
        const DiffStats d = compare_f32(f32_of_bits(got), f32_of_bits(x_ref));
        total_nan_inf += d.nan_inf_count;
        logs.add_diff("rope_split_half_1d", d, 0.002, 0.01);
    }

    // 5. adaln_rms_modulate with CompressedTimestep (tokens_per_row = patches_per_frame = 4), normalize true & false.
    for (const bool normalize : {true, false}) {
        const int tokens = 32, dim = 128, rows = 8, tpr = 4;  // rows * tpr == tokens
        const auto x = make_bf16_bits(rng, static_cast<size_t>(tokens) * dim, 0.7f);
        const auto scale_v = make_bf16_bits(rng, static_cast<size_t>(rows) * dim, 0.1f);
        const auto shift_v = make_bf16_bits(rng, static_cast<size_t>(rows) * dim, 0.1f);
        const auto table_s = make_bf16_bits(rng, static_cast<size_t>(dim), 0.05f);
        const auto table_b = make_bf16_bits(rng, static_cast<size_t>(dim), 0.05f);
        vid::FrameParam sc_h{scale_v.data(), table_s.data(), static_cast<size_t>(dim), rows, tpr};
        vid::FrameParam sh_h{shift_v.data(), table_b.data(), static_cast<size_t>(dim), rows, tpr};
        std::vector<uint16_t> ref(tokens * dim);
        vid::cpu_adaln_rms_modulate(x.data(), ref.data(), sc_h, sh_h, tokens, dim, 1e-6f, normalize);
        auto dx = upload_u16(q, x), dout = alloc_u16(q, ref.size());
        auto dsc = upload_u16(q, scale_v), dsh = upload_u16(q, shift_v);
        auto dts = upload_u16(q, table_s), dtb = upload_u16(q, table_b);
        vid::FrameParam sc_d{dsc.get(), dts.get(), static_cast<size_t>(dim), rows, tpr};
        vid::FrameParam sh_d{dsh.get(), dtb.get(), static_cast<size_t>(dim), rows, tpr};
        vid::launch_adaln_rms_modulate<uint16_t>(q, dx.get(), dout.get(), sc_d, sh_d, tokens, dim, 1e-6f, normalize).wait_and_throw();
        const auto got = download_bits(q, dout.get(), ref.size());
        const DiffStats d = compare_f32(f32_of_bits(got), f32_of_bits(ref));
        total_nan_inf += d.nan_inf_count;
        logs.add_diff(normalize ? "adaln_rms_modulate_compressed_normalize_true"
                               : "adaln_rms_modulate_compressed_normalize_false", d, 0.003, 0.02);
    }

    // 6. gated_residual_add with CompressedTimestep, round_product false and true.
    for (const bool round_product : {false, true}) {
        const int tokens = 32, dim = 64, rows = 8, tpr = 4;
        const auto x0 = make_bf16_bits(rng, static_cast<size_t>(tokens) * dim, 0.4f);
        const auto y = make_bf16_bits(rng, static_cast<size_t>(tokens) * dim, 0.5f);
        const auto gate_v = make_bf16_bits(rng, static_cast<size_t>(rows) * dim, 0.5f);
        std::vector<uint16_t> x_ref = x0;
        vid::FrameParam g_h{gate_v.data(), nullptr, static_cast<size_t>(dim), rows, tpr};
        vid::cpu_gated_residual_add(x_ref.data(), y.data(), g_h, tokens, dim, round_product);
        auto dx = upload_u16(q, x0), dy = upload_u16(q, y), dg = upload_u16(q, gate_v);
        vid::FrameParam g_d{dg.get(), nullptr, static_cast<size_t>(dim), rows, tpr};
        vid::launch_gated_residual_add<uint16_t>(q, dx.get(), dy.get(), g_d, tokens, dim, round_product).wait_and_throw();
        const auto got = download_bits(q, dx.get(), x_ref.size());
        const DiffStats d = compare_f32(f32_of_bits(got), f32_of_bits(x_ref));
        total_nan_inf += d.nan_inf_count;
        logs.add_diff(round_product ? "gated_residual_add_compressed_round_product_true"
                                   : "gated_residual_add_compressed_round_product_false", d, 0.002, 0.01);
    }

    // 7. gelu_tanh standalone (+ optional bias).
    for (const bool with_bias : {true, false}) {
        const int rows = 24, dim = 256;
        const auto x = make_bf16_bits(rng, static_cast<size_t>(rows) * dim, 2.0f);
        const auto bias_h = make_bf16_bits(rng, static_cast<size_t>(dim), 0.3f);
        std::vector<uint16_t> ref(x.size());
        vid::cpu_gelu_tanh(x.data(), ref.data(), with_bias ? bias_h.data() : nullptr, rows, dim);
        auto dx = upload_u16(q, x), dout = alloc_u16(q, ref.size());
        auto db = with_bias ? upload_u16(q, bias_h) : lx::DevAlloc<uint16_t>();
        vid::launch_gelu_tanh<uint16_t>(q, dx.get(), dout.get(), db.get(), rows, dim).wait_and_throw();
        const auto got = download_bits(q, dout.get(), ref.size());
        const DiffStats d = compare_f32(f32_of_bits(got), f32_of_bits(ref));
        total_nan_inf += d.nan_inf_count;
        logs.add_diff(with_bias ? "gelu_tanh_with_bias" : "gelu_tanh_without_bias", d, 0.002, 0.01);
    }
}

void run_synthetic_block_test(sycl::queue& q, uint64_t seed, CheckLog& logs, uint64_t& total_nan_inf,
                              std::string& block_json_out) {
    lx::Ltx25AvBlockConfig cfg;
    cfg.n_blocks = 1;
    cfg.v_heads = 2;
    cfg.v_head_dim = 64;   // v_dim = 128, video self-attn HD = 64
    cfg.a_heads = 1;
    cfg.a_head_dim = 64;   // a_dim = 64, audio/cross-attn HD = 64
    cfg.v_context_dim = cfg.v_dim();
    cfg.a_context_dim = cfg.a_dim();
    cfg.ff_bias = false;
    cfg.audio_ff_bias = true;
    cfg.validate();

    const std::string path = write_synthetic_block_file(cfg, seed ^ 0x5a5aa5a5ULL);
    TempPathGuard guard(path);

    // Open file + BDF-safe host handles; upload Block 0 through bounded streaming uploader.
    lx::SingleSafetensorsFile file(path);
    lx::Ltx25AvBlockHost host_w = lx::load_ltx25_av_block_host(file, cfg, 0, vid::WeightLayout::RowMajor, lx::kLtx25UploadChunk);

    HostInputStorage st;
    lx::Ltx25AvBlockInputs h_in{};
    const int frames = 4, height = 4, width = 4;  // ppf = 16, v_tokens = 64
    const int a_tokens = 12, vc_tokens = 16, ac_tokens = 16;
    fill_host_inputs(cfg, frames, height, width, a_tokens, vc_tokens, ac_tokens, seed + 77, st, h_in);

    const auto rope_host = lx::build_ltx25_rope(cfg, frames, height, width, a_tokens, 24.0);
    // CPU reference on copies of initial vx/ax (graph updates vx and ax in place).
    std::vector<uint16_t> cpu_vx = st.vx, cpu_ax = st.ax;
    lx::Ltx25AvBlockInputs cpu_in = h_in;
    cpu_in.vx = cpu_vx.data();
    cpu_in.ax = cpu_ax.data();
    lx::run_av_block_cpu_ref(cfg, host_w.weights, cpu_in, rope_host, 64);

    std::string inner_json;
    uint64_t local_nan = 0;
    {
        DeviceBlockWeights dev_w;
        upload_block_weights(file, cfg, 0, vid::WeightLayout::Vnni16, q, dev_w, lx::kLtx25UploadChunk);
        require(dev_w.tensor_count == 84, "synthetic block uploaded tensor count != 84");
        const lx::Ltx25AvLimits limits{h_in.v_tokens, a_tokens, vc_tokens, ac_tokens, 32};
        BlockDeviceEnv env;
        env.allocate_all(q, cfg, limits);
        env.upload_rope(q, rope_host);
        env.upload_inputs(q, h_in, cfg.v_dim(), cfg.a_dim(), cfg.v_context_dim, cfg.a_context_dim);

        const lx::Ltx25RopeViews& rviews = env.rope;
        lx::Ltx25AvBlockInputs d_in = env.make_dev_inputs(h_in.v_tokens, a_tokens, vc_tokens, ac_tokens);

        // Pass 1 GPU vs CPU reference.
        env.reset_streams(q, st.vx.size(), st.ax.size());
        BoundedGpuOps ops{q};
        lx::run_ltx25_av_block(ops, cfg, dev_w.weights, d_in, rviews, env.scratch);
        q.wait_and_throw();
        const auto gpu_v1 = download_bits(q, d_in.vx, st.vx.size());
        const auto gpu_a1 = download_bits(q, d_in.ax, st.ax.size());

        // Pass 2 exact-repeat bitwise parity on identical initial inputs.
        env.reset_streams(q, st.vx.size(), st.ax.size());
        lx::run_ltx25_av_block(ops, cfg, dev_w.weights, d_in, rviews, env.scratch);
        q.wait_and_throw();
        const auto gpu_v2 = download_bits(q, d_in.vx, st.vx.size());
        const auto gpu_a2 = download_bits(q, d_in.ax, st.ax.size());

        const DiffStats dv = compare_f32(bf16_bits_to_f32(gpu_v1), bf16_bits_to_f32(cpu_vx));
        const DiffStats da = compare_f32(bf16_bits_to_f32(gpu_a1), bf16_bits_to_f32(cpu_ax));
        local_nan += dv.nan_inf_count + da.nan_inf_count;
        logs.add_diff("synthetic_av_block_84t_video_vs_cpu_ref", dv, 0.01, 0.05);
        logs.add_diff("synthetic_av_block_84t_audio_vs_cpu_ref", da, 0.01, 0.05);
        const bool repeat_exact = (gpu_v1 == gpu_v2 && gpu_a1 == gpu_a2);
        logs.add("synthetic_av_block_exact_repeat_bitwise", repeat_exact,
                 "\"sha256_video_1\":" + json_escape(sha256_hex(gpu_v1.data(), gpu_v1.size() * 2)) +
                 ",\"sha256_video_2\":" + json_escape(sha256_hex(gpu_v2.data(), gpu_v2.size() * 2)) +
                 ",\"sha256_audio_1\":" + json_escape(sha256_hex(gpu_a1.data(), gpu_a1.size() * 2)) +
                 ",\"sha256_audio_2\":" + json_escape(sha256_hex(gpu_a2.data(), gpu_a2.size() * 2)));

        std::ostringstream js;
        js << std::setprecision(10)
           << "\"config\":{\"v_dim\":" << cfg.v_dim() << ",\"a_dim\":" << cfg.a_dim()
           << ",\"v_heads\":" << cfg.v_heads << ",\"v_head_dim\":" << cfg.v_head_dim
           << ",\"a_heads\":" << cfg.a_heads << ",\"a_head_dim\":" << cfg.a_head_dim << '}'
           << ",\"tokens\":{\"v\":" << h_in.v_tokens << ",\"a\":" << a_tokens
           << ",\"v_context\":" << vc_tokens << ",\"a_context\":" << ac_tokens << ",\"patches_per_frame\":" << height * width << '}'
           << ",\"tensors\":" << dev_w.tensor_count
           << ",\"stored_file_bytes\":" << dev_w.file_stored_bytes
           << ",\"f32_table_values_rounded\":" << dev_w.rounded_f32_to_bf16;
        inner_json = js.str();
    }
    total_nan_inf += local_nan;
    block_json_out = "{" + inner_json + "}";
}

std::string run_xmx_microbench(sycl::queue& q, uint64_t seed) {
    struct Shape {
        int M, N, K;
    };
    const std::vector<Shape> shapes = {
        {304, 4096, 4096},
        {304, 16384, 4096},
        {304, 4096, 16384},
        {1216, 4096, 4096},
        {1216, 16384, 4096},
        {151, 2048, 2048},
    };
    std::ostringstream out;
    out << std::setprecision(10) << '[';
    uint64_t rng = seed ^ 0x123456789abcdef0ULL;
    bool first_row = true;
    for (const auto& s : shapes) {
        require(s.N % 32 == 0 && s.K % 32 == 0, "microbenchmark XMX shapes must be multiples of 32");
        const auto a_h = make_bf16_bits(rng, static_cast<size_t>(s.M) * s.K, 0.5f);
        const auto b_h = make_bf16_bits(rng, static_cast<size_t>(s.N) * s.K, 1.0f / std::sqrt(static_cast<float>(s.K)));
        const auto bias_h = make_bf16_bits(rng, static_cast<size_t>(s.N), 0.05f);
        auto d_a = upload_u16(q, a_h);
        auto d_w_rm = upload_u16(q, b_h);
        auto d_bias = upload_u16(q, bias_h);
        auto d_out = alloc_u16(q, static_cast<size_t>(s.M) * s.N);
        auto d_w_vnni = alloc_u16(q, vid::weight_elements(vid::WeightLayout::Vnni16, s.N, s.K));
        vid::launch_pack_bf16_vnni(q, d_w_rm.get(), d_w_vnni.get(), 0, s.N, s.N, s.K).wait_and_throw();

        for (const vid::WeightLayout layout : {vid::WeightLayout::Vnni16, vid::WeightLayout::RowMajor}) {
            const uint16_t* w_ptr = (layout == vid::WeightLayout::Vnni16) ? d_w_vnni.get() : d_w_rm.get();
            const auto route = vid::choose_gemm_route(reinterpret_cast<uintptr_t>(d_a.get()), reinterpret_cast<uintptr_t>(w_ptr),
                                                      reinterpret_cast<uintptr_t>(d_bias.get()), reinterpret_cast<uintptr_t>(d_out.get()),
                                                      layout, s.M, s.N, s.K);
            require(route == vid::GemmRoute::Xmx, "microbenchmark refused non-XMX dispatch route (no silent fallback)");
            const auto launch_once = [&]() {
                vid::launch_bf16_xmx_gemm<uint16_t>(q, d_a.get(), vid::Bf16Weights{w_ptr, layout}, d_bias.get(), d_out.get(), s.M, s.N, s.K, vid::Activation::None);
            };
            for (int w = 0; w < 10; ++w) launch_once();
            q.wait_and_throw();
            std::vector<double> ms;
            ms.reserve(20);
            for (int r = 0; r < 20; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                launch_once();
                q.wait_and_throw();
                const auto t1 = std::chrono::steady_clock::now();
                ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            const MsSummary m = summarize_ms(ms);
            const auto out_bits = download_bits(q, d_out.get(), static_cast<size_t>(s.M) * s.N);
            const auto out_f = bf16_bits_to_f32(out_bits);
            uint64_t nonfinite = 0;
            double l2 = 0.0;
            for (float v : out_f) {
                if (!std::isfinite(v)) ++nonfinite;
                else l2 += double(v) * double(v);
            }
            const double tflops = (2.0 * double(s.M) * double(s.N) * double(s.K)) / (m.mean_ms * 1.0e9);
            require(nonfinite == 0, "microbenchmark output contains NaN/Inf");
            if (!first_row) out << ',';
            first_row = false;
            out << "{\"M\":" << s.M << ",\"N\":" << s.N << ",\"K\":" << s.K
                << ",\"weight_layout\":" << json_escape(layout == vid::WeightLayout::Vnni16 ? "Vnni16" : "RowMajor")
                << ",\"gemm_route\":\"Xmx\",\"gemm_template\":\"XmxGemmKernel<uint16_t,None,Layout>\""
                << ",\"act\":\"None\",\"bias_included\":true,\"warmup_reps\":10,\"timed_reps\":20"
                << ",\"timing_basis\":\"per_rep_host_wall_kernel_plus_queue_wait_ms\""
                << ",\"latency_ms\":" << ms_summary_json(m)
                << ",\"tflops\":" << tflops
                << ",\"output_l2\":" << std::sqrt(l2) << ",\"nan_inf_count\":" << nonfinite
                << ",\"output_bf16_sha256\":" << json_escape(sha256_hex(out_bits.data(), out_bits.size() * 2)) << '}';
        }
    }
    out << ']';
    return out.str();
}

int run_mode1(const sycl::device& dev, int device_idx, const std::string& bdf, const std::string& expect_bdf,
              const std::string& json_out, uint64_t seed) {
    BdfAddress ea{};
    std::string expected_str;
    if (!expect_bdf.empty() && parse_bdf(expect_bdf, ea)) expected_str = canonical_bdf(ea);

    std::string microbench_json, block_json;
    CheckLog logs;
    uint64_t total_nan_inf = 0;
    uint64_t free_before = 0, free_after = 0;
    {
        const auto fb = free_vram_bytes(dev);
        if (fb) free_before = *fb;
        sycl::context ctx(dev);
        sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
        lx::PostFreeDrain post_free;
        post_free.armed = true;
        {
            const lx::QueueDrain block_drain(q);
            run_primitive_tests(q, seed, logs, total_nan_inf);
            run_synthetic_block_test(q, seed + 99991ULL, logs, total_nan_inf, block_json);
            microbench_json = run_xmx_microbench(q, seed + 555U);
            q.wait_and_throw();
        }
        require(lx::QueueDrain::drain(q), "Mode 1 post-scope queue drain failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        require(lx::QueueDrain::drain(q), "Mode 1 post-20ms queue drain failed");
        const auto fa = free_vram_bytes(dev);
        if (fa) free_after = *fa;
    }

    const bool ok = logs.all_ok() && total_nan_inf == 0;
    std::ostringstream js;
    js << std::setprecision(10)
       << "{\n  \"mode\": \"synthetic_primitives_and_84t_block_plus_xmx_bench\",\n"
       << "  \"ok\": " << (ok ? "true" : "false") << ",\n"
       << "  \"device\": " << json_escape(dev.get_info<sycl::info::device::name>()) << ",\n"
       << "  \"device_index\": " << device_idx << ",\n"
       << "  \"pci_bdf\": " << json_escape(bdf) << ",\n"
       << "  \"expected_pci_bdf\": " << json_escape(expected_str) << ",\n"
       << "  \"seed\": " << seed << ",\n"
       << "  \"numerics_mode\": \"BOUNDED\",\n"
       << "  \"called_lossless\": false,\n"
       << "  \"kernel_budget\": {\"limit_exclusive\": 25, \"planned_kernel_classes\": " << kPlannedKernelBudget
       << ", \"strictly_under_25_by_design\": true,\n"
       << "    \"gemm_dispatch\": \"vid::launch_bf16_xmx_gemm (3-arg XmxGemmKernel<Out,Act,Layout>, internal RB=4, CB=2) + SpmdGemmKernel\",\n"
       << "    \"block_runner\": \"run_ltx25_av_block with BoundedGpuOps over preallocated plan_ltx25_scratch (0 per-step allocations)\"},\n"
       << "  \"checks_pass\": " << logs.pass_count << ",\n  \"checks_fail\": " << logs.fail_count << ",\n"
       << "  \"nan_inf_count\": " << total_nan_inf << ",\n"
       << "  \"free_vram_before_bytes\": " << free_before << ",\n  \"free_vram_after_bytes\": " << free_after << ",\n"
       << "  \"synthetic_block\": " << block_json << ",\n"
       << "  \"xmx_gemm_microbenchmark\": " << microbench_json << ",\n"
       << "  \"checks\": " << logs.to_json_array() << "\n}\n";
    if (!json_out.empty()) write_json_atomic(json_out, js.str(), "");
    std::cout << js.str();
    return ok ? 0 : 1;
}

std::string run_mode2_stage(sycl::queue& q, const lx::Ltx25AvBlockConfig& cfg, const lx::Ltx25AvBlockWeights& w,
                            BlockDeviceEnv& env, int frames, int height, int width, double fps,
                            uint64_t seed, const std::string& label, MsSummary& ms_out, uint64_t& nan_inf_out,
                            bool& repeat_ok_out) {
    const int a_tokens = 151, vc_tokens = 1024, ac_tokens = 1024;
    const int v_tokens = frames * height * width;
    const int ppf = height * width;
    require((label == "stage_a" && v_tokens == 304) || (label == "stage_b" && v_tokens == 1216),
            "stage label/token-count mismatch");

    const auto rope_host = lx::build_ltx25_rope(cfg, frames, height, width, a_tokens, fps);
    HostInputStorage st;
    lx::Ltx25AvBlockInputs h_in{};
    fill_host_inputs(cfg, frames, height, width, a_tokens, vc_tokens, ac_tokens, seed, st, h_in);
    env.upload_rope(q, rope_host);
    env.upload_inputs(q, h_in, cfg.v_dim(), cfg.a_dim(), cfg.v_context_dim, cfg.a_context_dim);

    lx::Ltx25AvBlockInputs d_in = env.make_dev_inputs(v_tokens, a_tokens, vc_tokens, ac_tokens);
    lx::check_ltx25_inputs(d_in);
    BoundedGpuOps ops{q};
    const size_t v_elems = st.vx.size(), a_elems = st.ax.size();

    const auto one_forward = [&]() {
        lx::run_ltx25_av_block(ops, cfg, w, d_in, env.rope, env.scratch);
        q.wait_and_throw();
    };

    for (int i = 0; i < 10; ++i) {
        env.reset_streams(q, v_elems, a_elems);
        one_forward();
    }
    q.wait_and_throw();

    std::vector<double> ms;
    ms.reserve(20);
    for (int i = 0; i < 20; ++i) {
        env.reset_streams(q, v_elems, a_elems);
        const auto t0 = std::chrono::steady_clock::now();
        lx::run_ltx25_av_block(ops, cfg, w, d_in, env.rope, env.scratch);
        q.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    // Outputs of timed rep 20 (same initial streams as every timed rep) remain in d_in.vx / d_in.ax.
    const auto timed_v = download_bits(q, d_in.vx, v_elems);
    const auto timed_a = download_bits(q, d_in.ax, a_elems);

    env.reset_streams(q, v_elems, a_elems);
    one_forward();
    const auto rep1_v = download_bits(q, d_in.vx, v_elems);
    const auto rep1_a = download_bits(q, d_in.ax, a_elems);

    env.reset_streams(q, v_elems, a_elems);
    one_forward();
    const auto rep2_v = download_bits(q, d_in.vx, v_elems);
    const auto rep2_a = download_bits(q, d_in.ax, a_elems);

    const bool bitwise_equal = (timed_v == rep1_v && rep1_v == rep2_v && timed_a == rep1_a && rep1_a == rep2_a);
    const std::string sha_tv = sha256_hex(timed_v.data(), timed_v.size() * 2);
    const std::string sha_rv1 = sha256_hex(rep1_v.data(), rep1_v.size() * 2);
    const std::string sha_rv2 = sha256_hex(rep2_v.data(), rep2_v.size() * 2);
    const std::string sha_ta = sha256_hex(timed_a.data(), timed_a.size() * 2);
    const std::string sha_ra1 = sha256_hex(rep1_a.data(), rep1_a.size() * 2);
    const std::string sha_ra2 = sha256_hex(rep2_a.data(), rep2_a.size() * 2);
    const bool sha_equal = (sha_tv == sha_rv1 && sha_rv1 == sha_rv2 && sha_ta == sha_ra1 && sha_ra1 == sha_ra2);

    const auto vf = bf16_bits_to_f32(rep1_v), af = bf16_bits_to_f32(rep1_a);
    uint64_t nonfinite = 0;
    double v_l2 = 0.0, a_l2 = 0.0;
    for (float v : vf) {
        if (!std::isfinite(v)) ++nonfinite; else v_l2 += double(v) * double(v);
    }
    for (float v : af) {
        if (!std::isfinite(v)) ++nonfinite; else a_l2 += double(v) * double(v);
    }
    v_l2 = std::sqrt(v_l2);
    a_l2 = std::sqrt(a_l2);
    ms_out = summarize_ms(ms);
    nan_inf_out = nonfinite;
    repeat_ok_out = bitwise_equal && sha_equal && v_l2 > 0.0 && a_l2 > 0.0;
    if (nonfinite != 0)
        std::cerr << label << ": detected nan_inf_count=" << nonfinite << '\n';
    require(nonfinite == 0, label + ": NaN/Inf in real Block 0 outputs (nan_inf_count=" + std::to_string(nonfinite) + ")");

    std::ostringstream js;
    js << std::setprecision(10)
       << "{\"label\":" << json_escape(label)
       << ",\"v_tokens\":" << v_tokens << ",\"audio_tokens\":" << a_tokens
       << ",\"text_context_tokens\":" << vc_tokens
       << ",\"frames\":" << frames << ",\"height\":" << height << ",\"width\":" << width
       << ",\"patches_per_frame\":" << ppf << ",\"fps\":" << fps
       << ",\"warmup_reps\":10,\"timed_reps\":20"
       << ",\"timing_basis\":\"per_rep_host_wall_forward_plus_queue_wait_ms_input_reset_outside_timer\""
       << ",\"latency_ms\":" << ms_summary_json(ms_out)
       << ",\"outputs_bf16_sha256\":{\"video\":" << json_escape(sha_rv1)
       << ",\"audio\":" << json_escape(sha_ra1) << '}'
       << ",\"repeat_sha256_equal\":" << (sha_equal ? "true" : "false")
       << ",\"exact_repeat_bitwise\":" << (bitwise_equal ? "true" : "false")
       << ",\"repeat_runs_compared\":3"
       << ",\"sha256_timed_rep20_video\":" << json_escape(sha_tv)
       << ",\"sha256_timed_rep20_audio\":" << json_escape(sha_ta)
       << ",\"video_l2\":" << v_l2 << ",\"audio_l2\":" << a_l2
       << ",\"nan_inf_count\":" << nonfinite << '}';
    return js.str();
}

int run_mode2(const std::string& transformer_path, const sycl::device& dev, int device_idx,
              const std::string& actual_bdf, const std::string& expect_bdf, const std::string& json_out) {
    require(!expect_bdf.empty(), "Mode 2 requires --expect-bdf (fail-closed BDF gate)");
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero, "Mode 2 requires Level Zero backend");
    require(!actual_bdf.empty() && bdf_matches(actual_bdf, expect_bdf), "Mode 2 BDF mismatch before allocation");
    if (!json_out.empty())
        require(!paths_alias(json_out, transformer_path), "Mode 2 --json output must not alias --transformer input");

    RssMonitor rss_mon;
    const uint64_t free_before = free_vram_bytes(dev).value_or(0);
    lx::PostFreeDrain post_free;
    post_free.armed = true;

    MsSummary ms_a{}, ms_b{};
    uint64_t nan_a = 0, nan_b = 0;
    bool rep_a = false, rep_b = false;
    std::string stage_a_json, stage_b_json;
    lx::Ltx25AvBlockConfig cfg;
    size_t tensor_count = 0;
    uint64_t file_stored_bytes = 0, device_weight_bytes = 0, rounded_f32 = 0;
    uint64_t free_after_load = 0;
    double load_s = 0.0;

    {
        sycl::context ctx(dev);
        sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
        {
            const lx::QueueDrain block_drain(q);
            const auto t0 = std::chrono::steady_clock::now();
            lx::SingleSafetensorsFile file(transformer_path);
            std::string config_source = "metadata";
            if (file.metadata().find("config") == file.metadata().end()) {
                cfg = lx::Ltx25AvBlockConfig{};
                config_source = "default_no_metadata";
            } else {
                cfg = lx::ltx25_av_config_from_metadata(file);
            }
            std::cerr << "Mode 2 config_source=" << config_source << '\n';
            DeviceBlockWeights dev_w;
            upload_block_weights(file, cfg, 0, vid::WeightLayout::Vnni16, q, dev_w, lx::kLtx25UploadChunk);
            const auto t1 = std::chrono::steady_clock::now();
            load_s = std::chrono::duration<double>(t1 - t0).count();
            tensor_count = dev_w.tensor_count;
            file_stored_bytes = dev_w.file_stored_bytes;
            device_weight_bytes = dev_w.device_weight_bytes;
            rounded_f32 = dev_w.rounded_f32_to_bf16;
            require(tensor_count == 84, "real Block 0 tensor count != 84");
            require(file_stored_bytes == 773546368ULL,
                    "real Block 0 stored bytes != 773546368 (737.7 MiB): " + std::to_string(file_stored_bytes));
            free_after_load = free_vram_bytes(dev).value_or(0);

            const lx::Ltx25AvLimits limits{1216, 151, 1024, 1024, 256};
            BlockDeviceEnv env;
            env.allocate_all(q, cfg, limits);

            stage_a_json = run_mode2_stage(q, cfg, dev_w.weights, env, 19, 4, 4, 24.0, 0x540001ULL, "stage_a", ms_a, nan_a, rep_a);
            stage_b_json = run_mode2_stage(q, cfg, dev_w.weights, env, 19, 8, 8, 24.0, 0x540002ULL, "stage_b", ms_b, nan_b, rep_b);
        }
        require(lx::QueueDrain::drain(q), "Mode 2 post-scope queue drain failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        require(lx::QueueDrain::drain(q), "Mode 2 post-20ms queue drain failed");
    }

    const RssSample rss = rss_mon.finish();
    const uint64_t hwm_peak = rss.hwm_bytes;
    const bool hwm_ok = (hwm_peak > 0 && hwm_peak <= kHwmCapBytes);
    require(hwm_ok, "Mode 2 fail-closed VmHWM cap exceeded: peak=" + std::to_string(hwm_peak) +
                    " cap=" + std::to_string(kHwmCapBytes));

    const double total_nan = double(nan_a + nan_b);
    const bool ok = (nan_a == 0 && nan_b == 0 && rep_a && rep_b && tensor_count == 84 && hwm_ok);
    // 48 blocks per step; original distilled 8+3 schedule = 8 Stage-A steps + 3 Stage-B steps.
    const double stage_a_48_block_step_ms = 48.0 * ms_a.mean_ms;
    const double stage_b_48_block_step_ms = 48.0 * ms_b.mean_ms;
    const double dit_8_plus_3_ms = 8.0 * stage_a_48_block_step_ms + 3.0 * stage_b_48_block_step_ms;

    std::ostringstream js;
    js << std::setprecision(10)
       << "{\n  \"mode\": \"live_av_block_0_stages_a_b\",\n"
       << "  \"ok\": " << (ok ? "true" : "false") << ",\n"
       << "  \"verification_kind\": \"single_block_stage_a_b_exact_repeat_sha256_and_nan_inf_no_full_cpu_ref\",\n"
       << "  \"unchanged_model_full_clip_exactness_checked\": false,\n"
       << "  \"device\": " << json_escape(dev.get_info<sycl::info::device::name>()) << ",\n"
       << "  \"device_index\": " << device_idx << ",\n"
       << "  \"pci_bdf\": " << json_escape(actual_bdf) << ",\n"
       << "  \"expected_pci_bdf\": " << json_escape(expect_bdf) << ",\n"
       << "  \"transformer\": " << json_escape(transformer_path) << ",\n"
       << "  \"block_index\": 0,\n  \"block_tensors\": " << tensor_count << ",\n"
       << "  \"block_file_stored_bytes\": " << file_stored_bytes << ",\n"
       << "  \"block_file_stored_mib\": " << (double(file_stored_bytes) / (1024.0 * 1024.0)) << ",\n"
       << "  \"device_weight_allocation_bytes_vnni\": " << device_weight_bytes << ",\n"
       << "  \"f32_table_values_rounded_to_bf16\": " << rounded_f32 << ",\n"
       << "  \"block_weight_load_s\": " << load_s << ",\n"
       << "  \"weight_layout\": \"Vnni16_prepacked_on_device\",\n"
       << "  \"per_step_allocations\": 0,\n"
       << "  \"vram_gib_free_before\": " << (double(free_before) / (1024.0 * 1024.0 * 1024.0)) << ",\n"
       << "  \"vram_gib_free_after_weight_load\": " << (double(free_after_load) / (1024.0 * 1024.0 * 1024.0)) << ",\n"
       << "  \"host_memory\": {\"vmrss_bytes\":" << rss.rss_bytes << ",\"vmhwm_peak_bytes\":" << hwm_peak
       << ",\"vmhwm_cap_bytes\":" << kHwmCapBytes << ",\"vmhwm_cap_gib\":2.5,\"vmhwm_cap_ok\":" << (hwm_ok ? "true" : "false") << "},\n"
       << "  \"config\": {\"v_dim\":" << cfg.v_dim() << ",\"a_dim\":" << cfg.a_dim()
       << ",\"v_heads\":" << cfg.v_heads << ",\"v_head_dim\":" << cfg.v_head_dim
       << ",\"a_heads\":" << cfg.a_heads << ",\"a_head_dim\":" << cfg.a_head_dim
       << ",\"v_context_dim\":" << cfg.v_context_dim << ",\"a_context_dim\":" << cfg.a_context_dim << "},\n"
       << "  \"stage_a\": " << stage_a_json << ",\n"
       << "  \"stage_b\": " << stage_b_json << ",\n"
       << "  \"extrapolated_48_block_8_plus_3_dit_ms\": " << dit_8_plus_3_ms << ",\n"
       << "  \"extrapolated_48_block_8_plus_3_dit\": {\n"
       << "    \"basis\": \"linear_single_block_extrapolation_excludes_vae_text_encoder_and_sampler_overheads\",\n"
       << "    \"blocks_per_step\": 48,\n"
       << "    \"stage_a_steps\": 8,\n    \"stage_b_steps\": 3,\n"
       << "    \"stage_a_single_block_mean_ms\": " << ms_a.mean_ms << ",\n"
       << "    \"stage_b_single_block_mean_ms\": " << ms_b.mean_ms << ",\n"
       << "    \"stage_a_48_block_step_ms\": " << stage_a_48_block_step_ms << ",\n"
       << "    \"stage_b_48_block_step_ms\": " << stage_b_48_block_step_ms << ",\n"
       << "    \"stage_a_8_steps_ms\": " << (8.0 * stage_a_48_block_step_ms) << ",\n"
       << "    \"stage_b_3_steps_ms\": " << (3.0 * stage_b_48_block_step_ms) << ",\n"
       << "    \"total_ms\": " << dit_8_plus_3_ms << ",\n"
       << "    \"total_s\": " << (dit_8_plus_3_ms / 1000.0) << "\n  },\n"
       << "  \"nan_inf_count\": " << static_cast<uint64_t>(total_nan) << "\n}\n";
    if (!json_out.empty()) write_json_atomic(json_out, js.str(), transformer_path);
    std::cout << js.str();
    return ok ? 0 : 1;
}

class BdfFail : public std::runtime_error {
public:
    explicit BdfFail(const std::string& m) : std::runtime_error(m) {}
};

void write_failure_json_noexcept(const std::string& path, const std::string& forbid_input, const std::string& msg) noexcept {
    try {
        if (path.empty()) return;
        if (!forbid_input.empty() && paths_alias(path, forbid_input)) return;
        const std::string text = std::string("{\"ok\":false,\"nan_inf_count\":null,\"error\":") +
                                 json_escape(msg) + "}\n";
        write_json_atomic(path, text, forbid_input);
    } catch (...) {
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_out, forbid_input;
    bool safe_to_write_failure = false;
    try {
        std::string transformer_path, expect_bdf = "0000:a3:00.0";
        bool seen_transformer = false, seen_json = false, seen_expect_bdf = false, seen_device = false, seen_seed = false;
        int device_idx = 4;
        uint64_t seed = 20261228ULL;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&](const char* flag) -> std::string {
                require(i + 1 < argc, std::string("missing value after ") + flag);
                return std::string(argv[++i]);
            };
            if (a == "--transformer") {
                require(!seen_transformer, "duplicate --transformer flag");
                seen_transformer = true;
                transformer_path = next("--transformer");
            } else if (a == "--device") {
                require(!seen_device, "duplicate --device flag");
                seen_device = true;
                const std::string raw = next("--device");
                size_t used = 0;
                const long long v = std::stoll(raw, &used);
                require(used == raw.size() && v >= 0 && v <= std::numeric_limits<int>::max(), "bad --device value: " + raw);
                device_idx = static_cast<int>(v);
            } else if (a == "--expect-bdf") {
                require(!seen_expect_bdf, "duplicate --expect-bdf flag");
                seen_expect_bdf = true;
                expect_bdf = next("--expect-bdf");
            } else if (a == "--json") {
                require(!seen_json, "duplicate --json flag");
                seen_json = true;
                json_out = next("--json");
            } else if (a == "--seed") {
                require(!seen_seed, "duplicate --seed flag");
                seen_seed = true;
                const std::string raw = next("--seed");
                size_t used = 0;
                seed = std::stoull(raw, &used);
                require(used == raw.size(), "bad --seed value: " + raw);
            } else if (a == "--help" || a == "-h") {
                std::cout << "Usage:\n"
                             "  test_xe2_video_ops_gpu [--device 4] [--expect-bdf 0000:a3:00.0] [--json out.json]\n"
                             "  test_xe2_video_ops_gpu --transformer FILE --device 4 --expect-bdf 0000:a3:00.0 [--json out.json]\n";
                return 0;
            } else {
                std::cerr << "Unknown argument: " << a << '\n';
                return 2;
            }
        }

        const bool mode2 = !transformer_path.empty();
        forbid_input = transformer_path;
        if (!json_out.empty()) {
            require(!json_out.ends_with(".safetensors"), "--json must not target a .safetensors file");
            if (!forbid_input.empty())
                require(!paths_alias(json_out, forbid_input), "--json output must not alias --transformer input");
            safe_to_write_failure = true;
        }
        require(!expect_bdf.empty(), "--expect-bdf must not be empty (fail-closed BDF gate)");
        std::string expected_canon;
        require(normalize_expected_bdf(expect_bdf, expected_canon), "malformed --expect-bdf: " + expect_bdf);

        const auto gpus = enum_gpus();
        require(!gpus.empty(), "no SYCL GPU devices found");
        require(device_idx >= 0 && device_idx < static_cast<int>(gpus.size()),
                "device index out of range [0, " + std::to_string(gpus.size()) + ")");
        const sycl::device dev = gpus[static_cast<size_t>(device_idx)];
        const std::string actual_bdf = pci_bdf_of(dev);

        // Strict canonical PCI BDF gate BEFORE context/queue creation or ANY device USM allocation (both modes).
        if (actual_bdf.size() != 12 || actual_bdf != expected_canon || !bdf_matches(actual_bdf, expected_canon)) {
            throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: actual=" + actual_bdf +
                          " expected=" + expected_canon + " device_index=" + std::to_string(device_idx));
        }

        if (!mode2) return run_mode1(dev, device_idx, actual_bdf, expected_canon, json_out, seed);
        return run_mode2(transformer_path, dev, device_idx, actual_bdf, expected_canon, json_out);
    } catch (const BdfFail& e) {
        std::cerr << "test_xe2_video_ops_gpu BDF FAIL: " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_input, e.what());
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "test_xe2_video_ops_gpu FAIL: " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_input, e.what());
        return 1;
    }
}
