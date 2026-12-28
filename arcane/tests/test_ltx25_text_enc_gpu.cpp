// test_ltx25_text_enc_gpu.cpp — Decoupled LTX 2.5 Gemma-4 text encoder GPU test harness.
//
// Decoupled by design: includes ONLY ltx25_text_enc.hpp (which pulls ltx25_loader.hpp +
// ltx25_types.hpp) and SYCL — NO xe2_gemv.hpp / xe2_ops.hpp. Uses Track A's compact
// gpu::* launchers directly (~14 kernels instantiated in Mode 1; <25 kernel budget).
// Mode 1 note: Track A's Ltx25TextEncoder class restricts head dims to 256/512; Mode 1's
// synthetic HD_swa=32 / HD_glob=64 run drives the exact same gpu::* kernel sequence with
// gpu::launch_attention<32> / <64> (both satisfy HD % kSg == 0) so the requested synthetic
// geometry is tested on GPU against run_gemma4_ltx_cpu_ref() bit-for-bit on weights.
//
// Build (from repo root; NOT run by Track B per Wave-53 rules):
//   icpx -fsycl -std=c++20 -O2 -fp-model=precise -ffp-contract=off -I arcane/src/models arcane/tests/test_ltx25_text_enc_gpu.cpp -o arcane/build/test_ltx25_text_enc_gpu -ldl
//
// Mode 1 (default, no model files):
//   ./arcane/build/test_ltx25_text_enc_gpu --device 4 [--expect-bdf 0000:a3:00.0]
// Mode 2 (24.46 GiB stream, BDF gate, peak VmHWM/RSS cap 2.5 GiB, 2-pass repeatability parity):
//   ./arcane/build/test_ltx25_text_enc_gpu --model <gemma4-12b.safetensors> --device 4 --expect-bdf 0000:a3:00.0 --tokens 2,101,102,103 [--json out.json]

#include "ltx25_text_enc.hpp"

#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define LTX25_GPU_TEST_HAS_L0 1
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
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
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

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

// ---------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (no heap allocation; 64-byte block streaming)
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

std::string sha256_floats(const std::vector<float>& v) {
    return sha256_hex(v.data(), v.size() * sizeof(float));
}

// ---------------------------------------------------------------------------
// Host RSS monitor (/proc/self/status VmRSS and VmHWM), peak tracked across load+encode
// ---------------------------------------------------------------------------
struct RssSample {
    uint64_t rss_bytes = 0;
    uint64_t hwm_bytes = 0;
};

RssSample read_proc_status() {
    RssSample s;
    std::ifstream in("/proc/self/status");
    if (!in.is_open()) throw std::runtime_error("cannot open /proc/self/status for host RSS verification");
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
    RssMonitor() : start_(read_proc_status()), peak_rss_(start_.rss_bytes), peak_hwm_(start_.hwm_bytes) {
        th_ = std::thread([this] {
            while (!stop_.load(std::memory_order_relaxed)) {
                try {
                    const auto s = read_proc_status();
                    uint64_t prev = peak_rss_.load(std::memory_order_relaxed);
                    while (s.rss_bytes > prev &&
                           !peak_rss_.compare_exchange_weak(prev, s.rss_bytes, std::memory_order_relaxed)) {}
                    prev = peak_hwm_.load(std::memory_order_relaxed);
                    while (s.hwm_bytes > prev &&
                           !peak_hwm_.compare_exchange_weak(prev, s.hwm_bytes, std::memory_order_relaxed)) {}
                } catch (...) {
                    failed_.store(true, std::memory_order_relaxed);
                    stop_.store(true, std::memory_order_relaxed);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        });
    }
    ~RssMonitor() { stop_and_join_noexcept(); }

    RssSample finish() {
        stop_and_join_noexcept();
        if (failed_.load(std::memory_order_relaxed))
            throw std::runtime_error("RSS monitor failed to read /proc/self/status during run (fail closed)");
        const auto end = read_proc_status();
        RssSample out;
        out.rss_bytes = std::max({start_.rss_bytes, peak_rss_.load(), end.rss_bytes});
        out.hwm_bytes = std::max({start_.hwm_bytes, peak_hwm_.load(), end.hwm_bytes});
        return out;
    }

    uint64_t start_rss() const { return start_.rss_bytes; }

private:
    void stop_and_join_noexcept() noexcept {
        try {
            if (!done_.exchange(true)) {
                stop_.store(true, std::memory_order_relaxed);
                if (th_.joinable()) th_.join();
            }
        } catch (...) {
            failed_.store(true, std::memory_order_relaxed);
        }
    }
    RssSample start_{};
    std::thread th_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> done_{false};
    std::atomic<bool> failed_{false};
    std::atomic<uint64_t> peak_rss_{0};
    std::atomic<uint64_t> peak_hwm_{0};
};

// ---------------------------------------------------------------------------
// Device helpers: L0 PCI BDF query (no device.hpp / gguf.hpp dependency)
// ---------------------------------------------------------------------------
class ScopedDlHandle {
public:
    ScopedDlHandle() noexcept {
        h_ = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h_) h_ = dlopen("libze_loader.so", RTLD_NOW | RTLD_LOCAL);
    }
    ~ScopedDlHandle() { reset(); }
    ScopedDlHandle(const ScopedDlHandle&) = delete;
    ScopedDlHandle& operator=(const ScopedDlHandle&) = delete;
    void* get() const noexcept { return h_; }
    void reset() noexcept {
        if (h_) {
            try {
                dlclose(h_);
            } catch (...) {
            }
            h_ = nullptr;
        }
    }

private:
    void* h_ = nullptr;
};

std::string pci_bdf_of(const sycl::device& dev) {
#if LTX25_GPU_TEST_HAS_L0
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
    bool operator==(const BdfAddress&) const = default;
};

bool parse_bdf(const std::string& s, BdfAddress& out) {
    auto hex_nibble = [](char c) -> int {
        const char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lc >= '0' && lc <= '9') return lc - '0';
        if (lc >= 'a' && lc <= 'f') return lc - 'a' + 10;
        return -1;
    };
    auto parse_hex = [&](size_t pos, size_t len, uint32_t& dst) {
        uint32_t v = 0;
        for (size_t i = 0; i < len; ++i) {
            const int h = hex_nibble(s[pos + i]);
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
    if (!parse_hex(dev_pos, 2, parsed.device) || !parse_hex(dev_pos + 3, 1, parsed.function))
        return false;
    if (parsed.bus > 0xff || parsed.device > 0x1f || parsed.function > 7) return false;
    out = parsed;
    return true;
}

bool bdf_matches(const std::string& actual, const std::string& expected) {
    BdfAddress a{}, e{};
    if (!parse_bdf(actual, a) || !parse_bdf(expected, e)) return false;
    return a == e;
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

void write_text_file(const std::string& path, const std::string& text, const std::string& forbid_input = "") {
    require(!path.empty(), "output JSON path must not be empty");
    if (!forbid_input.empty())
        require(!paths_alias(path, forbid_input), "output JSON must not alias input file: " + path);
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
    try {
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            require(bool(out), "cannot open temporary output JSON: " + tmp);
            out.write(text.data(), static_cast<std::streamsize>(text.size()));
            out.flush();
            out.close();
            require(bool(out), "failed writing temporary output JSON: " + tmp);
        }
        std::error_code ec;
        std::filesystem::rename(std::filesystem::path(tmp), std::filesystem::path(path), ec);
        require(!ec, "atomic rename of output JSON failed: " + ec.message());
    } catch (...) {
        remove_path_noexcept(tmp);
        throw;
    }
}

std::vector<int32_t> parse_tokens_csv(const std::string& csv) {
    require(!csv.empty(), "--tokens CSV must not be empty");
    require(csv.front() != ',' && csv.back() != ',', "--tokens CSV has an empty segment at an end");
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        require(!item.empty(), "--tokens CSV contains an empty segment");
        size_t consumed = 0;
        long long v = std::stoll(item, &consumed);
        require(consumed == item.size() && v >= 0 && v <= std::numeric_limits<int32_t>::max(),
                "bad token id in --tokens CSV: " + item);
        out.push_back(static_cast<int32_t>(v));
    }
    require(!out.empty(), "--tokens CSV produced an empty token list");
    return out;
}

// ---------------------------------------------------------------------------
// Synthetic safetensors writer for Mode 1 (contiguous, hole-free, BF16 payloads)
// ---------------------------------------------------------------------------
struct SyntheticStBuilder {
    std::vector<std::string> entries;  // JSON fragments
    std::vector<uint8_t> payload;
    uint64_t offset = 0;

    void add_bf16(const std::string& key, std::initializer_list<int64_t> shape_init,
                  const std::vector<float>& vals) {
        std::vector<int64_t> shape(shape_init);
        int64_t numel = 1;
        std::string dims;
        for (size_t i = 0; i < shape.size(); ++i) {
            require(shape[i] >= 0, "negative synthetic dim");
            numel *= shape[i];
            if (i) dims += ',';
            dims += std::to_string(shape[i]);
        }
        require(static_cast<uint64_t>(numel) == vals.size(),
                "synthetic tensor size mismatch for " + key);
        const uint64_t bytes = vals.size() * 2;
        std::ostringstream js;
        js << "{" << json_escape(key) << ":{\"dtype\":\"BF16\",\"shape\":[" << dims
           << "],\"data_offsets\":[" << offset << ',' << (offset + bytes) << "]}}";
        // Strip outer braces so fragments join cleanly.
        std::string frag = js.str();
        frag = frag.substr(1, frag.size() - 2);
        entries.push_back(frag);
        payload.reserve(payload.size() + bytes);
        for (float v : vals) {
            const uint16_t b = lx::f32_to_bf16(v);
            payload.push_back(static_cast<uint8_t>(b & 0xffu));
            payload.push_back(static_cast<uint8_t>(b >> 8));
        }
        offset += bytes;
    }

    void write(const std::string& path) const {
        std::ostringstream hdr;
        hdr << '{';
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i) hdr << ',';
            hdr << entries[i];
        }
        hdr << '}';
        std::string h = hdr.str();
        while (h.size() % 8 != 0) h.push_back(' ');
        require(!h.empty() && h.size() <= lx::SingleSafetensorsFile::kMaxHeaderBytes, "bad synth header len");
        const uint64_t hlen = h.size();
        uint8_t len_bytes[8];
        for (int i = 0; i < 8; ++i) len_bytes[i] = static_cast<uint8_t>(hlen >> (8 * i));
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        require(bool(f), "cannot write synthetic safetensors: " + path);
        f.write(reinterpret_cast<const char*>(len_bytes), 8);
        f.write(h.data(), static_cast<std::streamsize>(h.size()));
        if (!payload.empty())
            f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        f.close();
        require(bool(f), "short write of synthetic safetensors: " + path);
    }
};

struct TempPathGuard {
    explicit TempPathGuard(std::string p) : path(std::move(p)) {}
    TempPathGuard(const TempPathGuard&) = delete;
    TempPathGuard& operator=(const TempPathGuard&) = delete;
    ~TempPathGuard() { remove_path_noexcept(path); }
    std::string path;
};

uint64_t sm64_next(uint64_t& st) {
    uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

float uniform_signed(uint64_t& st) {
    const uint32_t u = static_cast<uint32_t>(sm64_next(st) >> 40);  // 24-bit
    return (static_cast<float>(u) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

std::vector<float> make_linear_w(uint64_t& rng, size_t out_f, size_t in_f) {
    const float s = 1.5f / std::sqrt(static_cast<float>(in_f));
    std::vector<float> v(out_f * in_f);
    for (float& x : v) x = lx::round_bf16(uniform_signed(rng) * s);
    return v;
}

std::vector<float> make_norm_w(uint64_t& rng, size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = lx::round_bf16(1.0f + 0.25f * uniform_signed(rng));
    return v;
}

// Uploads every tensor of the tiny synthetic file to device BF16 and keeps raw pointers by name.
struct Mode1DevWeights {
    sycl::queue& q;
    std::vector<lx::DevAlloc<uint16_t>> bufs;
    std::map<std::string, const uint16_t*> ptr;

    Mode1DevWeights(const lx::SingleSafetensorsFile& file, sycl::queue& queue) : q(queue) {
        bufs.reserve(file.tensors().size());
        for (const auto& t : file.tensors()) {
            bufs.emplace_back(q, static_cast<size_t>(t.elems));
            lx::upload_bf16(q, file, t, bufs.back().get(), false);
            ptr.emplace(t.name, bufs.back().get());
        }
        q.wait_and_throw();
    }
    const uint16_t* get(const std::string& name) const {
        const auto it = ptr.find(name);
        require(it != ptr.end(), "missing uploaded weight " + name);
        return it->second;
    }
};

// Mirrors Ltx25TextEncoder's exact gpu::* kernel sequence with HD=32/64 attention.
lx::Ltx25TextOutput run_small_gpu(const lx::Ltx25GemmaConfig& cfg, const lx::Ltx25TextBinding& bind,
                                  const lx::GemmaCpuWeights& hw,
                                  const Mode1DevWeights& dw, sycl::queue& q,
                                  std::span<const int32_t> tokens, lx::TextWindow window,
                                  int suffix_rows, lx::ProjectionMath math) {
    using namespace lx;
    require(!tokens.empty(), "run_small_gpu: empty token list");
    require(tokens.size() <= 1024, "run_small_gpu: synthetic token count exceeds 1024 layout cap");
    lx::Ltx25TextOutput out;
    const TokenLayout s = make_token_layout(cfg, tokens, window, suffix_rows);
    out.layout = s;
    const int D = cfg.hidden_size, H = cfg.n_heads, M = s.rows, N = s.n_real, S = cfg.n_states();
    const size_t rows = static_cast<size_t>(M), sn = static_cast<size_t>(N) * static_cast<size_t>(D);
    const float eps = cfg.rms_eps;
    const std::string model_prefix = bind.prefix.empty() ? "model." : bind.prefix + "model.";

    DevAlloc<float> x(q, rows * static_cast<size_t>(D));
    {
        std::vector<float> hx(x.size());
        for (int r = 0; r < M; ++r) {
            const int32_t tok = s.tokens[static_cast<size_t>(r)];
            for (int d = 0; d < D; ++d)
                hx[static_cast<size_t>(r) * D + d] =
                    hw.embed[static_cast<size_t>(tok) * D + d] * cfg.embed_scale();
        }
        q.memcpy(x.get(), hx.data(), hx.size() * sizeof(float)).wait_and_throw();
    }

    DevAlloc<float> states_dev(q, static_cast<size_t>(S) * sn);
    DevAlloc<float> norm(q, rows * D);
    size_t max_qd = 0, max_kvd = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        max_qd = std::max(max_qd, static_cast<size_t>(cfg.q_dim(l)));
        max_kvd = std::max(max_kvd, static_cast<size_t>(cfg.kv_dim(l)));
    }
    const size_t wide = std::max(static_cast<size_t>(cfg.ff_size), max_qd);
    DevAlloc<float> query(q, rows * max_qd), key(q, rows * max_kvd), value(q, rows * max_kvd);
    DevAlloc<float> gate(q, rows * wide), up(q, rows * wide);

    // RoPE tables per layer (small synthetic layer count).
    std::vector<std::vector<float>> host_tables(static_cast<size_t>(cfg.n_layers));
    std::vector<DevAlloc<float>> dev_tables;
    dev_tables.reserve(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        host_tables[static_cast<size_t>(l)] = make_rope_table(cfg, l, s.first_position, M);
        dev_tables.emplace_back(q, host_tables[static_cast<size_t>(l)].size());
        q.memcpy(dev_tables.back().get(), host_tables[static_cast<size_t>(l)].data(),
                 host_tables[static_cast<size_t>(l)].size() * sizeof(float));
    }
    q.wait_and_throw();

    constexpr auto Plain = gpu::MatmulInput::Plain;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = model_prefix + "layers." + std::to_string(l) + ".";
        const bool global = cfg.is_global(l);
        const int hd = cfg.head_dim(l), kvh = cfg.kv_heads(l), qd = H * hd, kvd = kvh * hd;
        const int pairs = cfg.rope_pairs(l);
        const float* tab = dev_tables[static_cast<size_t>(l)].get();

        q.memcpy(states_dev.get() + static_cast<size_t>(l) * sn,
                 x.get() + static_cast<size_t>(s.first_real_row) * D, sn * sizeof(float));
        gpu::launch_rms_norm<false>(q, x.get(), dw.get(p + "input_layernorm.weight"), norm.get(), rows, D, eps);
        gpu::launch_matmul<Plain>(q, norm.get(), dw.get(p + "self_attn.q_proj.weight"), nullptr, query.get(), M, qd, D);
        gpu::launch_matmul<Plain>(q, norm.get(), dw.get(p + "self_attn.k_proj.weight"), nullptr, key.get(), M, kvd, D);
        if (!global)
            gpu::launch_matmul<Plain>(q, norm.get(), dw.get(p + "self_attn.v_proj.weight"), nullptr, value.get(), M, kvd, D);
        gpu::launch_rms_norm<false>(q, global ? key.get() : value.get(), nullptr, value.get(), rows * kvh, hd, eps);
        gpu::launch_rms_norm<false>(q, query.get(), dw.get(p + "self_attn.q_norm.weight"), query.get(), rows * H, hd, eps);
        gpu::launch_rms_norm<false>(q, key.get(), dw.get(p + "self_attn.k_norm.weight"), key.get(), rows * kvh, hd, eps);
        gpu::launch_rope(q, query.get(), tab, M, H, hd, pairs);
        gpu::launch_rope(q, key.get(), tab, M, kvh, hd, pairs);
        if (hd == 32) {
            gpu::launch_attention<32>(q, query.get(), key.get(), value.get(), gate.get(), M, H, kvh,
                                      s.first_real_row, global ? 0 : cfg.sliding_window);
        } else if (hd == 64) {
            gpu::launch_attention<64>(q, query.get(), key.get(), value.get(), gate.get(), M, H, kvh,
                                      s.first_real_row, global ? 0 : cfg.sliding_window);
        } else {
            throw std::runtime_error("unexpected synthetic head_dim: " + std::to_string(hd));
        }
        gpu::launch_matmul<Plain>(q, gate.get(), dw.get(p + "self_attn.o_proj.weight"), nullptr, norm.get(), M, D, qd);
        gpu::launch_rms_norm<true>(q, norm.get(), dw.get(p + "post_attention_layernorm.weight"), x.get(), rows, D, eps);

        gpu::launch_rms_norm<false>(q, x.get(), dw.get(p + "pre_feedforward_layernorm.weight"), norm.get(), rows, D, eps);
        gpu::launch_matmul<Plain>(q, norm.get(), dw.get(p + "mlp.gate_proj.weight"), nullptr, gate.get(), M, cfg.ff_size, D);
        gpu::launch_matmul<Plain>(q, norm.get(), dw.get(p + "mlp.up_proj.weight"), nullptr, up.get(), M, cfg.ff_size, D);
        gpu::launch_geglu(q, gate.get(), up.get(), rows * static_cast<size_t>(cfg.ff_size));
        gpu::launch_matmul<Plain>(q, gate.get(), dw.get(p + "mlp.down_proj.weight"), nullptr, norm.get(), M, D, cfg.ff_size);
        gpu::launch_rms_norm<true>(q, norm.get(), dw.get(p + "post_feedforward_layernorm.weight"), x.get(), rows, D, eps,
                                  hw.layers[static_cast<size_t>(l)].scalar);
    }
    // Final norm into last state slot, matching Ltx25TextEncoder::encode.
    gpu::launch_rms_norm<false>(q, x.get() + static_cast<size_t>(s.first_real_row) * D,
                                dw.get(model_prefix + "norm.weight"),
                                states_dev.get() + static_cast<size_t>(S - 1) * sn, static_cast<size_t>(N), D,
                                cfg.rms_eps);

    const int in_dim = cfg.proj_in_dim();
    const size_t proj_rows = static_cast<size_t>(N);
    const size_t vn = proj_rows * static_cast<size_t>(cfg.video_dim);
    const size_t an = proj_rows * static_cast<size_t>(cfg.audio_dim);
    DevAlloc<float> concat(q, proj_rows * static_cast<size_t>(in_dim)), y(q, vn + an);
    gpu::launch_state_norm_concat(q, states_dev.get(), concat.get(), S, N, D, cfg.proj_eps, math);
    const float vscale = projection_scale(cfg.video_dim, D), ascale = projection_scale(cfg.audio_dim, D);
    if (math == ProjectionMath::Bf16) {
        gpu::launch_matmul<gpu::MatmulInput::ScaledBf16>(q, concat.get(), dw.get("text_embedding_projection.video_aggregate_embed.weight"),
            dw.get("text_embedding_projection.video_aggregate_embed.bias"), y.get(), N, cfg.video_dim, in_dim, vscale);
        gpu::launch_matmul<gpu::MatmulInput::ScaledBf16>(q, concat.get(), dw.get("text_embedding_projection.audio_aggregate_embed.weight"),
            dw.get("text_embedding_projection.audio_aggregate_embed.bias"), y.get() + vn, N, cfg.audio_dim, in_dim, ascale);
    } else {
        gpu::launch_matmul<gpu::MatmulInput::Scaled>(q, concat.get(), dw.get("text_embedding_projection.video_aggregate_embed.weight"),
            dw.get("text_embedding_projection.video_aggregate_embed.bias"), y.get(), N, cfg.video_dim, in_dim, vscale);
        gpu::launch_matmul<gpu::MatmulInput::Scaled>(q, concat.get(), dw.get("text_embedding_projection.audio_aggregate_embed.weight"),
            dw.get("text_embedding_projection.audio_aggregate_embed.bias"), y.get() + vn, N, cfg.audio_dim, in_dim, ascale);
    }
    out.video.resize(vn);
    out.audio.resize(an);
    q.memcpy(out.video.data(), y.get(), vn * sizeof(float));
    q.memcpy(out.audio.data(), y.get() + vn, an * sizeof(float));
    out.states.resize(static_cast<size_t>(S) * sn);
    q.memcpy(out.states.data(), states_dev.get(), out.states.size() * sizeof(float));
    q.wait_and_throw();
    // Declared after all host staging buffers and device allocations so LIFO destroys it first.
    const QueueDrain queue_drain(q);
    return out;
}

struct ParityStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double ref_l2 = 0.0;
    bool all_finite = true;
};

ParityStats compare_vecs(const std::vector<float>& got, const std::vector<float>& ref) {
    require(got.size() == ref.size(), "vector size mismatch in parity check");
    ParityStats st;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) st.all_finite = false;
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        st.max_abs = std::max(st.max_abs, d);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    st.ref_l2 = std::sqrt(den);
    st.rel_l2 = std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
    return st;
}

bool bitwise_equal_vec(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void require_expected_output_sizes(const lx::Ltx25TextOutput& o, const lx::Ltx25GemmaConfig& cfg,
                                   bool expect_states, const std::string& label) {
    require(o.layout.n_real > 0, label + ": non-positive n_real in output layout");
    const size_t n = static_cast<size_t>(o.layout.n_real);
    require(o.video.size() == n * static_cast<size_t>(cfg.video_dim), label + ": wrong video output size");
    require(o.audio.size() == n * static_cast<size_t>(cfg.audio_dim), label + ": wrong audio output size");
    if (expect_states) {
        require(o.states.size() == n * static_cast<size_t>(cfg.n_states()) * static_cast<size_t>(cfg.hidden_size),
                label + ": wrong states output size");
    } else {
        require(o.states.empty(), label + ": unexpected states output when states not requested");
    }
}

int run_mode1(const sycl::device& dev, int device_idx, const std::string& expect_bdf,
              std::optional<std::vector<int32_t>> custom_tokens, const std::optional<std::string>& json_out) {
    const std::string bdf = pci_bdf_of(dev);
    if (!expect_bdf.empty()) require(bdf_matches(bdf, expect_bdf), "Mode 1 BDF mismatch: actual=" + bdf + " expected=" + expect_bdf);

    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order{});

    lx::Ltx25GemmaConfig cfg;
    cfg.vocab_size = 128;
    cfg.hidden_size = 128;
    cfg.ff_size = 256;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads_swa = 2;
    cfg.n_kv_heads_global = 1;
    cfg.head_dim_swa = 32;
    cfg.head_dim_global = 64;
    cfg.sliding_window = 4;      // < prompt length: exercises true SWA windowing
    cfg.global_every = 2;        // layer 0 SWA, layer 1 global K=V
    cfg.partial_rotary_global = 0.5f;
    cfg.min_seq_len = 24;        // left-pad 12 real tokens -> 24 rows (12 pads + 12 real)
    cfg.video_dim = 64;
    cfg.audio_dim = 32;
    cfg.pad_token = 0;
    cfg.bos_token = 2;
    cfg.validate();

    std::vector<int32_t> tokens = custom_tokens.value_or(
        std::vector<int32_t>{2, 5, 17, 40, 9, 33, 12, 55, 71, 23, 61, 88});
    require(!tokens.empty(), "Mode 1 token list must not be empty");
    if (tokens.front() != cfg.bos_token) tokens.insert(tokens.begin(), cfg.bos_token);
    require(tokens.size() <= 1024, "Mode 1 synthetic token count exceeds 1024 layout cap");
    for (const int32_t t : tokens)
        require(t >= 0 && t < cfg.vocab_size && t != cfg.pad_token,
                "Mode 1 token id out of synthetic vocab or equals pad token");
    if (tokens.size() > static_cast<size_t>(cfg.min_seq_len))
        cfg.min_seq_len = static_cast<int>(tokens.size()) * 2;
    cfg.validate();

    uint64_t rng = 0x123456789abcdef0ULL;
    SyntheticStBuilder sb;
    const std::string mp = "model.";
    sb.add_bf16(mp + "embed_tokens.weight", {cfg.vocab_size, cfg.hidden_size},
                make_linear_w(rng, static_cast<size_t>(cfg.vocab_size), static_cast<size_t>(cfg.hidden_size)));
    sb.add_bf16(mp + "norm.weight", {cfg.hidden_size}, make_norm_w(rng, cfg.hidden_size));
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = mp + "layers." + std::to_string(l) + ".";
        const size_t D = static_cast<size_t>(cfg.hidden_size), FF = static_cast<size_t>(cfg.ff_size);
        const size_t qd = static_cast<size_t>(cfg.q_dim(l)), kvd = static_cast<size_t>(cfg.kv_dim(l));
        const size_t hd = static_cast<size_t>(cfg.head_dim(l));
        sb.add_bf16(p + "self_attn.q_proj.weight", {cfg.q_dim(l), cfg.hidden_size}, make_linear_w(rng, qd, D));
        sb.add_bf16(p + "self_attn.k_proj.weight", {cfg.kv_dim(l), cfg.hidden_size}, make_linear_w(rng, kvd, D));
        if (!cfg.is_global(l))
            sb.add_bf16(p + "self_attn.v_proj.weight", {cfg.kv_dim(l), cfg.hidden_size}, make_linear_w(rng, kvd, D));
        sb.add_bf16(p + "self_attn.o_proj.weight", {cfg.hidden_size, cfg.q_dim(l)}, make_linear_w(rng, D, qd));
        sb.add_bf16(p + "mlp.gate_proj.weight", {cfg.ff_size, cfg.hidden_size}, make_linear_w(rng, FF, D));
        sb.add_bf16(p + "mlp.up_proj.weight", {cfg.ff_size, cfg.hidden_size}, make_linear_w(rng, FF, D));
        sb.add_bf16(p + "mlp.down_proj.weight", {cfg.hidden_size, cfg.ff_size}, make_linear_w(rng, D, FF));
        sb.add_bf16(p + "self_attn.q_norm.weight", {cfg.head_dim(l)}, make_norm_w(rng, hd));
        sb.add_bf16(p + "self_attn.k_norm.weight", {cfg.head_dim(l)}, make_norm_w(rng, hd));
        sb.add_bf16(p + "input_layernorm.weight", {cfg.hidden_size}, make_norm_w(rng, D));
        sb.add_bf16(p + "post_attention_layernorm.weight", {cfg.hidden_size}, make_norm_w(rng, D));
        sb.add_bf16(p + "pre_feedforward_layernorm.weight", {cfg.hidden_size}, make_norm_w(rng, D));
        sb.add_bf16(p + "post_feedforward_layernorm.weight", {cfg.hidden_size}, make_norm_w(rng, D));
        sb.add_bf16(p + "layer_scalar", {1}, {l == 0 ? 0.75f : 1.25f});
    }
    const size_t in_dim = static_cast<size_t>(cfg.proj_in_dim());
    sb.add_bf16("text_embedding_projection.video_aggregate_embed.weight",
                {cfg.video_dim, cfg.proj_in_dim()}, make_linear_w(rng, cfg.video_dim, in_dim));
    sb.add_bf16("text_embedding_projection.video_aggregate_embed.bias", {cfg.video_dim},
                make_linear_w(rng, 1, static_cast<size_t>(cfg.video_dim)));
    sb.add_bf16("text_embedding_projection.audio_aggregate_embed.weight",
                {cfg.audio_dim, cfg.proj_in_dim()}, make_linear_w(rng, cfg.audio_dim, in_dim));
    sb.add_bf16("text_embedding_projection.audio_aggregate_embed.bias", {cfg.audio_dim},
                make_linear_w(rng, 1, static_cast<size_t>(cfg.audio_dim)));

    const std::string tmp_path = (std::filesystem::temp_directory_path() /
        ("ltx25-synth-te-" + std::to_string(static_cast<long long>(::getpid())) + ".safetensors")).string();

    struct CheckResult {
        ParityStats video, audio, states;
        bool ok = false;
    };
    CheckResult full_chk, sfx_chk;
    ParityStats cross_video, cross_audio, cross_states;
    int full_seq_len = 0, full_n_real = 0;
    double elapsed_ms = 0.0;

    {
        TempPathGuard cleanup{tmp_path};
        sb.write(tmp_path);

        const auto t0 = std::chrono::steady_clock::now();
        auto file = std::make_shared<lx::SingleSafetensorsFile>(tmp_path);
        const lx::Ltx25TextBinding bind = lx::bind_ltx25_text_encoder(*file, cfg);
        lx::GemmaCpuWeights cpu_w = lx::load_gemma_cpu_weights(*file, bind);
        Mode1DevWeights dw(*file, q);

        const lx::ProjectionMath math = lx::ProjectionMath::Bf16;
        const lx::Ltx25TextOutput cpu_full = lx::run_gemma4_ltx_cpu_ref(cfg, cpu_w, tokens, lx::TextWindow::FullLeftPadded, 0, math);
        const lx::Ltx25TextOutput cpu_sfx = lx::run_gemma4_ltx_cpu_ref(cfg, cpu_w, tokens, lx::TextWindow::Suffix, 0, math);
        const lx::Ltx25TextOutput gpu_full = run_small_gpu(cfg, bind, cpu_w, dw, q, tokens,
                                                           lx::TextWindow::FullLeftPadded, 0, math);
        const lx::Ltx25TextOutput gpu_sfx = run_small_gpu(cfg, bind, cpu_w, dw, q, tokens,
                                                         lx::TextWindow::Suffix, 0, math);
        q.wait_and_throw();
        elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        require_expected_output_sizes(cpu_full, cfg, true, "cpu_full");
        require_expected_output_sizes(cpu_sfx, cfg, true, "cpu_sfx");
        require_expected_output_sizes(gpu_full, cfg, true, "gpu_full");
        require_expected_output_sizes(gpu_sfx, cfg, true, "gpu_sfx");

        auto check_one = [](const lx::Ltx25TextOutput& g, const lx::Ltx25TextOutput& c) {
            CheckResult r;
            r.video = compare_vecs(g.video, c.video);
            r.audio = compare_vecs(g.audio, c.audio);
            r.states = compare_vecs(g.states, c.states);
            const bool finite = r.video.all_finite && r.audio.all_finite && r.states.all_finite;
            // Tight BF16 tolerance: FMA vs non-FMA + subgroup tree reduction over K.
            r.ok = finite && r.video.rel_l2 < 5e-3 && r.audio.rel_l2 < 5e-3 && r.states.rel_l2 < 5e-3 &&
                   r.video.max_abs < 0.05 && r.audio.max_abs < 0.05 && r.states.max_abs < 0.05;
            return r;
        };
        full_chk = check_one(gpu_full, cpu_full);
        sfx_chk = check_one(gpu_sfx, cpu_sfx);
        cross_video = compare_vecs(gpu_sfx.video, gpu_full.video);
        cross_audio = compare_vecs(gpu_sfx.audio, gpu_full.audio);
        cross_states = compare_vecs(gpu_sfx.states, gpu_full.states);
        // Kernels are row-count independent: suffix real rows must be bitwise identical to full real rows.
        const bool cross_ok = bitwise_equal_vec(gpu_sfx.video, gpu_full.video) &&
                              bitwise_equal_vec(gpu_sfx.audio, gpu_full.audio) &&
                              bitwise_equal_vec(gpu_sfx.states, gpu_full.states);
        full_seq_len = gpu_full.layout.seq_len;
        full_n_real = gpu_full.layout.n_real;

        require(full_chk.ok, "Mode 1 full left-padded GPU vs CPU ref parity FAILED (max_abs=" +
            std::to_string(full_chk.video.max_abs) + ")");
        require(sfx_chk.ok, "Mode 1 suffix GPU vs CPU ref parity FAILED");
        require(cross_ok, "Mode 1 GPU full vs suffix real-row bitwise parity FAILED");
        const lx::QueueDrain block_drain(q);
    }

    // All weights, device buffers, file mappings and the synthetic file are freed before PASS is emitted.
    require(lx::QueueDrain::drain(q), "Mode 1 post-free queue drain failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(lx::QueueDrain::drain(q), "Mode 1 post-20ms queue drain failed");

    std::ostringstream js;
    js << std::fixed << std::setprecision(6)
       << "{\n  \"mode\": \"synthetic_2layer_swa_global_kv\",\n  \"ok\": true,\n"
       << "  \"device\": " << json_escape(dev.get_info<sycl::info::device::name>()) << ",\n"
       << "  \"device_index\": " << device_idx << ",\n  \"pci_bdf\": " << json_escape(bdf) << ",\n"
       << "  \"config\": {\"layers\": 2, \"hidden\": 128, \"mlp\": 256, \"hd_swa\": 32, \"hd_glob\": 64, \"global_kv_eq_k\": true, \"seq_len\": " << full_seq_len << ", \"n_real\": " << full_n_real << "},\n"
       << "  \"elapsed_ms\": " << elapsed_ms << ",\n"
       << "  \"full_gpu_vs_cpu\": {\"video_max_abs\": " << full_chk.video.max_abs << ", \"video_rel_l2\": " << full_chk.video.rel_l2
       << ", \"audio_max_abs\": " << full_chk.audio.max_abs << ", \"audio_rel_l2\": " << full_chk.audio.rel_l2
       << ", \"states_max_abs\": " << full_chk.states.max_abs << "},\n"
       << "  \"suffix_gpu_vs_cpu\": {\"video_max_abs\": " << sfx_chk.video.max_abs << ", \"video_rel_l2\": " << sfx_chk.video.rel_l2
       << ", \"audio_max_abs\": " << sfx_chk.audio.max_abs << ", \"audio_rel_l2\": " << sfx_chk.audio.rel_l2
       << ", \"states_max_abs\": " << sfx_chk.states.max_abs << "},\n"
       << "  \"gpu_full_vs_suffix\": {\"bitwise_exact\": true, \"video_max_abs\": " << cross_video.max_abs << ", \"audio_max_abs\": " << cross_audio.max_abs
       << ", \"states_max_abs\": " << cross_states.max_abs << "}\n}\n";
    const std::string out_str = js.str();
    if (json_out) write_text_file(*json_out, out_str);
    std::cout << out_str;
    return 0;
}

int run_mode2(const std::string& model_path, const sycl::device& dev, int device_idx,
              const std::string& expect_bdf, std::optional<std::vector<int32_t>> custom_tokens,
              const std::optional<std::string>& json_out) {
    using namespace lx;
    if (json_out) require(!paths_alias(*json_out, model_path), "--json output must not alias --model input");
    // 1. Fail-closed PCI BDF verification BEFORE context/queue creation or any weight allocation.
    const std::string bdf = pci_bdf_of(dev);
    require(!expect_bdf.empty(), "Mode 2 requires --expect-bdf (fail-closed safety gate)");
    require(!bdf.empty(), "PCI BDF could not be read from target device; refusing Mode 2 load");
    require(bdf_matches(bdf, expect_bdf),
            "Mode 2 BDF mismatch BEFORE allocation: actual=" + bdf + " expected=" + expect_bdf);
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero,
            "Mode 2 requires Level Zero backend device for BDF and VRAM accounting");

    Ltx25GemmaConfig cfg;
    cfg.validate();
    std::vector<int32_t> tokens = custom_tokens.value_or(
        std::vector<int32_t>{cfg.bos_token, 101, 102, 103, 104, 105, 106, 107});
    require(!tokens.empty(), "Mode 2 token list must not be empty");
    if (tokens.front() != cfg.bos_token) tokens.insert(tokens.begin(), cfg.bos_token);
    require(tokens.size() <= 8192, "prompt token count exceeds 8192 max_rows gate");
    (void)make_token_layout(cfg, tokens, TextWindow::Suffix, 0);  // validate ids before any model alloc

    RssMonitor rss_mon;
    const auto t_load0 = std::chrono::steady_clock::now();
    auto file = std::make_shared<SingleSafetensorsFile>(model_path);
    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
    const auto free_before = free_vram_bytes(dev);

    Ltx25TextEncoderOptions opt;
    opt.split = cfg.n_layers;  // single-card full model (48 layers on Card 4)
    opt.max_rows = std::min(8192, std::max(64, static_cast<int>(tokens.size())));
    opt.vram_reserve_bytes = uint64_t{1} << 30;

    std::vector<double> pass_ms;
    Ltx25TextOutput pass_out[2];
    double load_s = 0.0;
    std::optional<double> vram_gib;
    {
        auto enc = std::make_unique<Ltx25TextEncoder>(file, std::vector<sycl::queue>{q}, opt, cfg);
        q.wait_and_throw();
        load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        const auto free_after = free_vram_bytes(dev);

        Ltx25EncodeRequest req;
        req.tokens = std::span<const int32_t>(tokens.data(), tokens.size());
        req.window = TextWindow::Suffix;
        req.suffix_rows = 0;
        req.math = ProjectionMath::Bf16;
        req.return_states = false;

        for (int pass = 0; pass < 2; ++pass) {
            const auto t0 = std::chrono::steady_clock::now();
            pass_out[pass] = enc->encode(req);
            q.wait_and_throw();
            pass_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        if (free_before && free_after && *free_before >= *free_after)
            vram_gib = double(*free_before - *free_after) / double(uint64_t{1} << 30);
        // Declared after host staging buffers (pass_out) and encoder allocations so LIFO destroys it first.
        const QueueDrain block_drain(q);
        q.wait_and_throw();
        enc.reset();
    }
    file.reset();
    require(QueueDrain::drain(q), "Mode 2 post-free queue drain failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(QueueDrain::drain(q), "Mode 2 post-20ms queue drain failed");
    const RssSample rss = rss_mon.finish();

    static constexpr uint64_t kMaxRssBytes = 2684354560ULL;  // 2.5 GiB hard host RSS cap
    const uint64_t peak = std::max(rss.rss_bytes, rss.hwm_bytes);
    require(peak > 0 && peak <= kMaxRssBytes, "host peak RSS/VmHWM exceeded 2.5 GiB cap: " +
            std::to_string(double(peak) / (1024.0 * 1024.0)) + " MiB");

    for (int pass = 0; pass < 2; ++pass) {
        require_expected_output_sizes(pass_out[pass], cfg, false, "mode2 pass " + std::to_string(pass));
        require(pass_out[pass].layout.n_real == static_cast<int>(tokens.size()), "Mode 2 n_real mismatch with tokens");
        for (const float v : pass_out[pass].video) require(std::isfinite(v), "NaN/Inf in video conditioning");
        for (const float v : pass_out[pass].audio) require(std::isfinite(v), "NaN/Inf in audio conditioning");
    }
    const std::string vh0 = sha256_floats(pass_out[0].video), vh1 = sha256_floats(pass_out[1].video);
    const std::string ah0 = sha256_floats(pass_out[0].audio), ah1 = sha256_floats(pass_out[1].audio);
    const bool repeat_ok = (vh0 == vh1) && (ah0 == ah1) &&
                           bitwise_equal_vec(pass_out[0].video, pass_out[1].video) &&
                           bitwise_equal_vec(pass_out[0].audio, pass_out[1].audio);
    require(repeat_ok, "Mode 2 repeat-pass repeatability check FAILED");

    double vsq = 0.0, asq = 0.0;
    for (const float v : pass_out[0].video) vsq += double(v) * double(v);
    for (const float v : pass_out[0].audio) asq += double(v) * double(v);
    const double vn = std::sqrt(vsq), an = std::sqrt(asq);
    require(vn > 0.0 && an > 0.0, "degenerate all-zero conditioning output");

    std::ostringstream vram_js;
    if (vram_gib) vram_js << std::fixed << std::setprecision(6) << *vram_gib;
    else vram_js << "null";

    std::ostringstream js;
    js << std::fixed << std::setprecision(6)
       << "{\n  \"mode\": \"model_12b_two_pass_repeatability\",\n  \"verification_kind\": \"two_pass_repeatability_only\", \"unchanged_model_exactness_checked\": false,\n  \"ok\": true,\n"
       << "  \"device\": " << json_escape(dev.get_info<sycl::info::device::name>()) << ",\n"
       << "  \"device_index\": " << device_idx << ",\n  \"pci_bdf\": " << json_escape(bdf) << ",\n"
       << "  \"expected_pci_bdf\": " << json_escape(expect_bdf) << ",\n"
       << "  \"token_count\": " << tokens.size() << ",\n  \"real_rows_out\": " << pass_out[0].layout.n_real << ",\n"
       << "  \"load_s\": " << load_s << ",\n  \"vram_gib\": " << vram_js.str() << ",\n"
       << "  \"peak_rss_mib\": " << (double(rss.rss_bytes) / (1024.0 * 1024.0)) << ",\n"
       << "  \"hwm_rss_mib\": " << (double(rss.hwm_bytes) / (1024.0 * 1024.0)) << ",\n"
       << "  \"checked_peak_mib\": " << (double(peak) / (1024.0 * 1024.0)) << ",\n"
       << "  \"rss_cap_mib\": 2560.0,\n  \"encode_ms\": " << (0.5 * (pass_ms[0] + pass_ms[1])) << ",\n"
       << "  \"encode_ms_pass1\": " << pass_ms[0] << ",\n  \"encode_ms_pass2\": " << pass_ms[1] << ",\n"
       << "  \"video_shape\": [" << pass_out[0].layout.n_real << ", " << cfg.video_dim << "],\n"
       << "  \"audio_shape\": [" << pass_out[0].layout.n_real << ", " << cfg.audio_dim << "],\n"
       << "  \"video_norm\": " << vn << ",\n  \"audio_norm\": " << an << ",\n"
       << "  \"video_sha256\": " << json_escape(vh0) << ",\n  \"audio_sha256\": " << json_escape(ah0) << ",\n"
       << "  \"pass2_video_sha256\": " << json_escape(vh1) << ",\n  \"pass2_audio_sha256\": " << json_escape(ah1) << ",\n"
       << "  \"repeat_sha256_equal\": true,\n  \"nan_inf_count\": 0\n}\n";
    const std::string out_str = js.str();
    if (json_out) write_text_file(*json_out, out_str, model_path);
    std::cout << out_str;
    return 0;
}

}  // namespace

int main(int argc, char** argv) try {
    require(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "internal SHA-256 self-test failed");

    std::string model_path, expect_bdf, tokens_csv;
    bool tokens_given = false;
    std::optional<std::string> json_out;
    int device_idx = 4;  // default Card 4
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            require(i + 1 < argc, std::string("missing value after ") + flag);
            return std::string(argv[++i]);
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--device") {
            const std::string raw = next("--device");
            size_t consumed = 0;
            long long parsed = 0;
            try {
                parsed = std::stoll(raw, &consumed);
            } catch (const std::exception&) {
                throw std::runtime_error("invalid integer for --device: " + raw);
            }
            require(consumed == raw.size() && parsed >= 0 && parsed <= std::numeric_limits<int>::max(),
                    "invalid --device value (trailing junk or out of range): " + raw);
            device_idx = static_cast<int>(parsed);
        }
        else if (a == "--expect-bdf") expect_bdf = next("--expect-bdf");
        else if (a == "--tokens") { tokens_csv = next("--tokens"); tokens_given = true; }
        else if (a == "--json") json_out = next("--json");
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: test_ltx25_text_enc_gpu [--device 4] [--expect-bdf BDF] [--json out.json]\n"
                         "       test_ltx25_text_enc_gpu --model FILE --device 4 --expect-bdf BDF --tokens CSV [--json out.json]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << '\n';
            return 2;
        }
    }

    const auto gpus = enum_gpus();
    require(!gpus.empty(), "no SYCL GPU devices found");
    require(device_idx >= 0 && device_idx < static_cast<int>(gpus.size()),
            "device index " + std::to_string(device_idx) + " out of range [0, " + std::to_string(gpus.size()) + ")");
    const sycl::device dev = gpus[static_cast<size_t>(device_idx)];

    std::optional<std::vector<int32_t>> custom;
    if (tokens_given) custom = parse_tokens_csv(tokens_csv);
    if (json_out) {
        require(!json_out->empty(), "--json path must not be empty");
        if (!model_path.empty())
            require(!paths_alias(*json_out, model_path), "--json output must not alias --model input");
    }

    if (model_path.empty())
        return run_mode1(dev, device_idx, expect_bdf, custom, json_out);
    return run_mode2(model_path, dev, device_idx, expect_bdf, custom, json_out);
} catch (const std::exception& e) {
    std::cerr << "test_ltx25_text_enc_gpu: FAIL: " << e.what() << '\n';
    return 1;
}
