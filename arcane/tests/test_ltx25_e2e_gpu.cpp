// arcane/tests/test_ltx25_e2e_gpu.cpp — Wave-57 decoupled GPU test & live runner harness for LTX 2.5 full E2E audio-video.
//
// Decoupled by design: includes ONLY ltx25_e2e.hpp, <sycl/sycl.hpp>, Level-Zero headers and standard C++/POSIX headers.
// Links separately against ltx25_tu.o, ltx25_dit_tu.o, ltx25_upscaler_audio_tu.o and ltx25_video_vae_tu.o. This TU compiles ZERO kernels of its own and
// performs ZERO environment reads. Card identity is gated by strict lowercase canonical PCI BDF BEFORE any context,
// factory or USM allocation. Host VmHWM is monitored fail-closed against a 2.5 GiB cap and VRAM release is checked from
// free-memory telemetry after explicit unload + destruction of every backend.
//
// CLI (all flags parsed and validated before any context/factory call; exit 2 on CLI error, exit 3 on BDF failure,
// exit 1 on runtime/gate failure):
//   Mode 1 (synthetic, card 4):
//     test_ltx25_e2e_gpu --mode synthetic --device 4 --expect-bdf 0000:a3:00.0 [--json out.json]
//   Mode 2A (live 6x B70):
//     test_ltx25_e2e_gpu --mode live6 --devices 0,1,2,3,4,5
//       --expect-bdfs 0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0
//       --tokens-file FILE --text-encoder FILE --transformer FILE --upscaler FILE --video-vae FILE --audio-vae FILE
//       --media-prefix PREFIX [--json out.json]
//   Mode 2B (live 4x B70):
//     test_ltx25_e2e_gpu --mode live4 --devices 0,1,2,3
//       --expect-bdfs 0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0
//       --tokens-file FILE --text-encoder FILE --transformer FILE --upscaler FILE --video-vae FILE --audio-vae FILE
//       --media-prefix PREFIX [--json out.json]
//   Optional: --seed N (default 42), --no-media (skip live media export).
// --json is never written when omitted, never ends in .safetensors and never aliases an input file.

#include "ltx25_e2e.hpp"
#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define LTX25_E2E_TEST_HAS_L0 1
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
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
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace {

namespace lx = b70::ltx25;

constexpr uint64_t kHwmCapBytes = 2684354560ULL;                    // 2.5 GiB exact
constexpr uint64_t kVramReserveBytes = uint64_t{1} << 30;           // 1 GiB factory/plan reserve
constexpr uint64_t kBaseSlabAllowance = uint64_t{128} << 20;        // 128 MiB retained driver slab baseline
constexpr uint64_t kPerContextAllowance = uint64_t{100} << 20;      // +100 MiB per context that lived on the card

constexpr const char* kMode1Name = "synthetic_ltx25_e2e_5comp";
constexpr const char* kMode2AName = "live_ltx25_e2e_6x";
constexpr const char* kMode2BName = "live_ltx25_e2e_4x";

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
    for (float v : xs) {
        if ((std::bit_cast<uint32_t>(v) & 0x7F800000u) == 0x7F800000u) ++n;
    }
    return n;
}

double rms_f32(const std::vector<float>& xs) {
    if (xs.empty()) return 0.0;
    double s = 0.0;
    for (float v : xs) s += static_cast<double>(v) * static_cast<double>(v);
    return std::sqrt(s / static_cast<double>(xs.size()));
}

double std_f32(const std::vector<float>& xs) {
    if (xs.empty()) return 0.0;
    double m = 0.0;
    for (float v : xs) m += static_cast<double>(v);
    m /= static_cast<double>(xs.size());
    double s = 0.0;
    for (float v : xs) {
        const double d = static_cast<double>(v) - m;
        s += d * d;
    }
    return std::sqrt(s / static_cast<double>(xs.size()));
}

bool positive_finite(double v) { return std::isfinite(v) && v > 0.0; }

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
    RssMonitor(const RssMonitor&) = delete;
    RssMonitor& operator=(const RssMonitor&) = delete;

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
// Level-Zero PCI BDF query + strict lowercase canonical check (before ANY context)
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
#if LTX25_E2E_TEST_HAS_L0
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

uint64_t require_free_vram(const sycl::device& d, const std::string& where) {
    const auto v = free_vram_bytes(d);
    require(v.has_value() && *v > 0, "free VRAM telemetry unavailable or zero at " + where);
    return *v;
}

// ---------------------------------------------------------------------------
// JSON helpers, atomic JSON writer, alias and .safetensors guards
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
    struct stat st {};
    if (::lstat(path.c_str(), &st) == 0)
        require(S_ISREG(st.st_mode), "output JSON destination exists and is not a regular file: " + path);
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

std::string finite_json(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::setprecision(10) << v;
    return os.str();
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

std::string u64_array_json(const std::vector<uint64_t>& xs) {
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
bool throws_std(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    } catch (...) {
    }
    return false;
}

// ---------------------------------------------------------------------------
// Strict integer, token-file and list parsers (no env, no locale surprises)
// ---------------------------------------------------------------------------
std::string_view trim_sv(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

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

std::vector<int> parse_tokens_text(const std::string& raw) {
    const std::string_view body = trim_sv(raw);
    if (body.empty()) throw std::runtime_error("tokens file is empty");
    std::vector<int> out;
    size_t pos = 0;
    while (true) {
        const size_t comma = body.find(',', pos);
        const std::string_view part = comma == std::string_view::npos
                                          ? body.substr(pos)
                                          : body.substr(pos, comma - pos);
        const std::string_view t = trim_sv(part);
        if (t.empty()) throw std::runtime_error("tokens file has an empty token entry");
        long long v = 0;
        const auto res = std::from_chars(t.data(), t.data() + t.size(), v, 10);
        if (res.ec != std::errc() || res.ptr != t.data() + t.size() || v <= 0 ||
            v > std::numeric_limits<int>::max())
            throw std::runtime_error("tokens file entry is not a positive int: " + std::string(t));
        out.push_back(static_cast<int>(v));
        if (out.size() > 1024) throw std::runtime_error("tokens file exceeds 1024 tokens");
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) throw std::runtime_error("tokens file parsed to zero tokens");
    if (out[0] != 2) throw std::runtime_error("tokens file must start with BOS=2");
    return out;
}

volatile std::sig_atomic_t g_cancel_requested = 0;

void handle_cancel_signal(int /*sig*/) noexcept {
    g_cancel_requested = 1;
}

void install_cancel_handlers() noexcept {
    std::signal(SIGTERM, handle_cancel_signal);
    std::signal(SIGINT, handle_cancel_signal);
}

void check_cancel() {
    if (g_cancel_requested != 0) throw std::runtime_error("cancelled by signal; unwinding for cleanup");
}

std::vector<int> read_tokens_file(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    require(fd >= 0, "cannot open tokens file as regular non-symlink file: " + path + " (" + std::strerror(errno) + ")");
    struct CloseFd {
        int fd;
        ~CloseFd() { if (fd >= 0) ::close(fd); }
    } guard{fd};

    struct stat st {};
    require(::fstat(fd, &st) == 0 && S_ISREG(st.st_mode), "tokens file is not a regular file: " + path);
    constexpr size_t kMaxTokenBytes = 65536;
    if (st.st_size > static_cast<off_t>(kMaxTokenBytes))
        throw std::runtime_error("tokens file exceeds 64 KiB cap: " + path);

    std::string buf;
    buf.reserve(std::min<size_t>(static_cast<size_t>(std::max<off_t>(st.st_size, 0)) + 1, kMaxTokenBytes + 1));
    std::array<char, 8192> chunk{};
    while (true) {
        const ssize_t n = ::read(fd, chunk.data(), chunk.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("error reading tokens file: " + path + " (" + std::strerror(errno) + ")");
        }
        if (n == 0) break;
        if (buf.size() + static_cast<size_t>(n) > kMaxTokenBytes)
            throw std::runtime_error("tokens file exceeds 64 KiB cap while reading: " + path);
        buf.append(chunk.data(), static_cast<size_t>(n));
    }
    std::vector<int> out = parse_tokens_text(buf);
    constexpr int kGemma4VocabSize = 262144;
    for (const int id : out)
        require(id > 0 && id < kGemma4VocabSize,
                "token id out of Gemma-4 vocab range [1, " + std::to_string(kGemma4VocabSize - 1) + "]: " + std::to_string(id));
    return out;
}

std::vector<int> parse_int_list_cli(const std::string& s, const char* flag_name) {
    if (s.empty()) throw CliError(std::string(flag_name) + " must not be empty");
    std::vector<int> out;
    std::set<int> seen;
    size_t pos = 0;
    while (true) {
        const size_t comma = s.find(',', pos);
        const std::string part = comma == std::string::npos ? s.substr(pos) : s.substr(pos, comma - pos);
        const std::string_view t = trim_sv(part);
        if (t.empty()) throw CliError(std::string(flag_name) + " has an empty element");
        long long v = 0;
        const auto res = std::from_chars(t.data(), t.data() + t.size(), v, 10);
        if (res.ec != std::errc() || res.ptr != t.data() + t.size() || v < 0 ||
            v > std::numeric_limits<int>::max())
            throw CliError(std::string(flag_name) + " element must be a non-negative int: " + std::string(t));
        const int iv = static_cast<int>(v);
        if (!seen.insert(iv).second) throw CliError(std::string(flag_name) + " lists a device twice");
        out.push_back(iv);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

std::vector<std::string> parse_bdf_list_cli(const std::string& s) {
    if (s.empty()) throw BdfFail("--expect-bdfs must not be empty");
    std::vector<std::string> out;
    std::set<std::string> seen;
    size_t pos = 0;
    while (true) {
        const size_t comma = s.find(',', pos);
        const std::string item = comma == std::string::npos ? s.substr(pos) : s.substr(pos, comma - pos);
        if (!is_strict_canonical_bdf(item))
            throw BdfFail("expected PCI BDF is not strict untrimmed lowercase canonical dddd:bb:dd.f form: " + item);
        if (!seen.insert(item).second)
            throw BdfFail("duplicate PCI BDF in --expect-bdfs: " + item);
        out.push_back(item);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Synthetic host-only mock backends and independent step-by-step reference
// (used by Mode 1 to verify run_ltx25_e2e orchestration, noise and handoff parity)
// ---------------------------------------------------------------------------
constexpr float kSynthMean = 0.35f;
constexpr float kSynthScale = 2.25f;

void synth_unnorm(std::span<const float> in, std::span<float> out) {
    require(in.size() == out.size(), "synth_unnorm size mismatch");
    for (size_t i = 0; i < in.size(); ++i) out[i] = in[i] * kSynthScale + kSynthMean;
}

void synth_norm(std::span<const float> in, std::span<float> out) {
    require(in.size() == out.size(), "synth_norm size mismatch");
    for (size_t i = 0; i < in.size(); ++i) out[i] = (in[i] - kSynthMean) / kSynthScale;
}

void synth_upscale(std::span<const float> in, std::span<float> out, const lx::Ltx25E2eGrid& grid) {
    require(grid.width > 0 && grid.height > 0 && grid.frames > 0, "synth_upscale bad grid");
    const size_t w = static_cast<size_t>(grid.width), h = static_cast<size_t>(grid.height);
    require(in.size() % (w * h) == 0 && out.size() == 4 * in.size(), "synth_upscale size mismatch");
    const size_t planes = in.size() / (w * h);
    for (size_t p = 0; p < planes; ++p)
        for (size_t y = 0; y < 2 * h; ++y)
            for (size_t x = 0; x < 2 * w; ++x)
                out[(p * 2 * h + y) * 2 * w + x] =
                    in[(p * h + (y / 2)) * w + (x / 2)] +
                    0.01f * static_cast<float>(x % 2) - 0.0075f * static_cast<float>(y % 2);
}

void synth_prompt_bias(const lx::Ltx25EncodedPrompt& p, float& bv, float& ba) {
    double sv = 0.0, sa = 0.0;
    for (float x : p.video) sv += static_cast<double>(x);
    for (float x : p.audio) sa += static_cast<double>(x);
    bv = static_cast<float>(sv / static_cast<double>(p.video.empty() ? 1 : p.video.size()));
    ba = static_cast<float>(sa / static_cast<double>(p.audio.empty() ? 1 : p.audio.size()));
}

void synth_velocity(std::span<const float> v, std::span<const float> a, float sigma,
                    float bv, float ba, std::span<float> dv, std::span<float> da) {
    require(!a.empty() && !v.empty() && dv.size() == v.size() && da.size() == a.size(), "synth_velocity bad sizes");
    for (size_t i = 0; i < v.size(); ++i)
        dv[i] = 0.7f * v[i] - 0.2f * a[i % a.size()] + 0.1f * sigma + 0.05f * bv;
    for (size_t i = 0; i < a.size(); ++i)
        da[i] = 0.4f * a[i] + 0.3f * v[i % v.size()] - 0.2f * sigma + 0.05f * ba;
}

void synth_decode_video_math(std::span<const float> latent_unnorm, std::span<const float> x_t, std::span<float> out_rgb) {
    require(!latent_unnorm.empty() && latent_unnorm.size() <= out_rgb.size() &&
                out_rgb.size() == x_t.size(), "synth decode_video bad sizes");
    for (size_t i = 0; i < out_rgb.size(); ++i) {
        const float spatial = 0.02f * static_cast<float>(i % 257) - 2.56f;
        out_rgb[i] = std::clamp(0.25f * latent_unnorm[i % latent_unnorm.size()] + 0.15f * x_t[i] + spatial,
                                -1.0f, 1.0f);
    }
}

void synth_decode_audio_math(std::span<const float> latent, std::span<float> out_stereo) {
    require(!latent.empty() && !out_stereo.empty(), "synth decode_audio empty");
    for (size_t i = 0; i < out_stereo.size(); ++i) {
        const float tone = 0.05f * std::sin(0.03125f * static_cast<float>(i));
        out_stereo[i] = std::clamp(0.2f * latent[i % latent.size()] + tone, -1.0f, 1.0f);
    }
}

struct HandoffProbe {
    int unnorm_calls = 0;
    int upscale_calls = 0;
    int norm_calls = 0;
    int decode_video_calls = 0;
    int decode_audio_calls = 0;
    std::vector<float> last_upscale_in;
    std::vector<float> last_upscale_out;
    std::vector<float> first_stage_b_v;
    std::vector<float> first_stage_b_a;
    std::vector<float> last_decode_latent;
    std::vector<float> last_decode_x_t;
    bool stage_b_captured = false;
    int clip_calls = 0;
    std::vector<float> forward_sigmas;
};

class SynthText : public lx::Ltx25TextBackend {
public:
    lx::Ltx25EncodedPrompt encode(const std::vector<int>& tokens) override {
        if (tokens.empty()) throw std::invalid_argument("SynthText: empty tokens");
        lx::Ltx25EncodedPrompt p;
        p.rows = static_cast<int>(tokens.size());
        p.video_dim = 16;
        p.audio_dim = 8;
        p.video.resize(static_cast<size_t>(p.rows) * static_cast<size_t>(p.video_dim));
        p.audio.resize(static_cast<size_t>(p.rows) * static_cast<size_t>(p.audio_dim));
        for (int r = 0; r < p.rows; ++r) {
            for (int c = 0; c < p.video_dim; ++c)
                p.video[static_cast<size_t>(r) * 16 + c] =
                    std::sin(0.013f * static_cast<float>(tokens[static_cast<size_t>(r)]) + 0.37f * static_cast<float>(c) +
                             0.11f * static_cast<float>(r));
            for (int c = 0; c < p.audio_dim; ++c)
                p.audio[static_cast<size_t>(r) * 8 + c] =
                    std::cos(0.017f * static_cast<float>(tokens[static_cast<size_t>(r)]) + 0.53f * static_cast<float>(c) -
                             0.07f * static_cast<float>(r));
        }
        return p;
    }
};

class SynthDit : public lx::Ltx25DitBackend {
public:
    explicit SynthDit(HandoffProbe& probe) : probe_(probe) {}

    void set_context(const lx::Ltx25EncodedPrompt& prompt) override {
        synth_prompt_bias(prompt, bv_, ba_);
        has_ctx_ = true;
    }

    void set_clip(const lx::Ltx25E2eClip& clip) override {
        clip_ = clip.grid;
        ++probe_.clip_calls;
        clip_phase_ = probe_.clip_calls;
    }

    void forward(std::span<const float> v_lat, std::span<const float> a_lat, float sigma,
                 std::span<float> v_vel, std::span<float> a_vel) override {
        require(has_ctx_ && clip_phase_ >= 1, "SynthDit: forward before context and clip");
        require(v_lat.size() == static_cast<size_t>(128) * clip_.cells(), "SynthDit: video span mismatches active clip");
        probe_.forward_sigmas.push_back(sigma);
        if (clip_phase_ == 2 && !probe_.stage_b_captured) {
            probe_.first_stage_b_v.assign(v_lat.begin(), v_lat.end());
            probe_.first_stage_b_a.assign(a_lat.begin(), a_lat.end());
            probe_.stage_b_captured = true;
        }
        synth_velocity(v_lat, a_lat, sigma, bv_, ba_, v_vel, a_vel);
    }

private:
    HandoffProbe& probe_;
    lx::Ltx25E2eGrid clip_{};
    float bv_ = 0.0f, ba_ = 0.0f;
    bool has_ctx_ = false;
    int clip_phase_ = 0;
};

class SynthAux : public lx::Ltx25AuxBackend {
public:
    explicit SynthAux(HandoffProbe& probe, int vae_channels = 128) : probe_(probe), vae_channels_(vae_channels) {}

    int video_in_channels() const override { return vae_channels_; }

    void un_normalize_video_latent(std::span<const float> in, std::span<float> out) const override {
        synth_unnorm(in, out);
        ++probe_.unnorm_calls;
    }

    void normalize_video_latent(std::span<const float> in, std::span<float> out) const override {
        synth_norm(in, out);
        ++probe_.norm_calls;
    }

    void upscale_video_latent(std::span<const float> in_unnorm, std::span<float> out_unnorm,
                              const lx::Ltx25E2eGrid& grid) override {
        probe_.last_upscale_in.assign(in_unnorm.begin(), in_unnorm.end());
        synth_upscale(in_unnorm, out_unnorm, grid);
        probe_.last_upscale_out.assign(out_unnorm.begin(), out_unnorm.end());
        ++probe_.upscale_calls;
    }

    void decode_video(std::span<const float> latent_unnorm, std::span<const float> x_t_noise,
                      std::span<float> out_rgb, const lx::Ltx25E2eGrid& grid,
                      lx::Ltx25E2eVideoTimings* timings = nullptr) override {
        require(latent_unnorm.size() == static_cast<size_t>(128) * grid.cells(), "SynthAux: decode latent size mismatch");
        probe_.last_decode_latent.assign(latent_unnorm.begin(), latent_unnorm.end());
        probe_.last_decode_x_t.assign(x_t_noise.begin(), x_t_noise.end());
        synth_decode_video_math(latent_unnorm, x_t_noise, out_rgb);
        ++probe_.decode_video_calls;
        if (timings) {
            timings->upload_ms = 0.5;
            timings->diffusion_ms = 1.5;
            timings->download_ms = 0.5;
        }
    }

    int decode_audio(std::span<const float> audio_latent_norm, int latent_frames,
                     std::span<float> out_stereo_48k, lx::Ltx25E2eAudioTimings* timings = nullptr) override {
        require(latent_frames > 0 && audio_latent_norm.size() == static_cast<size_t>(8) * static_cast<size_t>(latent_frames) * 16,
                "SynthAux: decode audio latent size mismatch");
        synth_decode_audio_math(audio_latent_norm, out_stereo_48k);
        ++probe_.decode_audio_calls;
        if (timings) {
            timings->decoder_ms = 1.0;
            timings->vocoder_ms = 2.0;
            timings->bwe_ms = 0.5;
        }
        return static_cast<int>(out_stereo_48k.size() / 2);
    }

private:
    HandoffProbe& probe_;
    int vae_channels_ = 128;
};

// Distinct seed so override-produced noise differs from the default Ltx25E2eNoise(cfg.seed) streams.
uint64_t override_seed_for(uint64_t cfg_seed) { return cfg_seed ^ 0xD1B54A32D192ED03ULL; }

void fill_override_noise(uint64_t oseed, lx::Ltx25NoiseStream stream, uint64_t step,
                         std::span<float> v, std::span<float> a) {
    lx::Ltx25E2eNoise gen(oseed);
    gen.fill(stream, step, v, a);
}

struct OvStats {
    int init_a = 0, init_b = 0, step_a = 0, step_b = 0, vae_init = 0;
};

lx::Ltx25E2eNoiseOverrides make_overrides(uint64_t oseed, OvStats& st) {
    using S = lx::Ltx25NoiseStream;
    lx::Ltx25E2eNoiseOverrides o;
    o.stage_a_init = [oseed, &st](std::span<float> v, std::span<float> a) {
        ++st.init_a;
        fill_override_noise(oseed, S::StageAInit, 0, v, a);
    };
    o.stage_b_init = [oseed, &st](std::span<float> v, std::span<float> a) {
        ++st.init_b;
        fill_override_noise(oseed, S::StageBInit, 0, v, a);
    };
    o.stage_a_step = [oseed, &st](int step, std::span<float> v, std::span<float> a) {
        ++st.step_a;
        fill_override_noise(oseed, S::StageAStep, static_cast<uint64_t>(step), v, a);
    };
    o.stage_b_step = [oseed, &st](int step, std::span<float> v, std::span<float> a) {
        ++st.step_b;
        fill_override_noise(oseed, S::StageBStep, static_cast<uint64_t>(step), v, a);
    };
    o.video_vae_init = [oseed, &st](std::span<float> x) {
        ++st.vae_init;
        lx::Ltx25E2eNoise(oseed).fill(S::VideoVaeInit, 0, x);
    };
    return o;
}

struct RefOutput {
    std::vector<float> video_latent_a, audio_latent_a;
    std::vector<float> video_latent_b, audio_latent_b;
    std::vector<float> rgb_frames, audio_48k;
};

// Independent step-by-step CPU reference: explicit EulerAncestral loop over SIGMAS_A (8 steps) and SIGMAS_B (3 steps),
// explicit un_normalize -> upscale -> normalize -> flow_add_noise handoff, without calling run_ltx25_e2e or detail helpers.
RefOutput run_independent_ref(const lx::Ltx25E2eConfig& cfg, const std::vector<int>& tokens, bool use_overrides,
                             uint64_t oseed) {
    using S = lx::Ltx25NoiseStream;
    RefOutput ref;
    cfg.validate();
    const lx::Ltx25E2eNoise default_noise(cfg.seed);
    SynthText text;
    const lx::Ltx25EncodedPrompt prompt = text.encode(tokens);
    float bv = 0.0f, ba = 0.0f;
    synth_prompt_bias(prompt, bv, ba);

    const size_t va_n = static_cast<size_t>(cfg.video_channels) * cfg.grid_a().cells();
    const size_t vb_n = static_cast<size_t>(cfg.video_channels) * cfg.grid_b().cells();
    const size_t al_n = cfg.audio_latent_elems();

    auto init_fill = [&](S stream, std::span<float> v, std::span<float> a) {
        if (use_overrides) fill_override_noise(oseed, stream, 0, v, a);
        else default_noise.fill(stream, 0, v, a);
    };
    auto step_fill = [&](S stream, uint64_t step, std::span<float> v, std::span<float> a) {
        if (use_overrides) fill_override_noise(oseed, stream, step, v, a);
        else default_noise.fill(stream, step, v, a);
    };

    auto run_stage = [&](std::span<float> v, std::span<float> a, std::span<const float> sigmas, S step_stream) {
        std::vector<float> v_vel(v.size()), a_vel(a.size()), v_n(v.size()), a_n(a.size()), v_den(v.size()), a_den(a.size());
        for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
            const float sigma = sigmas[i], next = sigmas[i + 1];
            synth_velocity(v, a, sigma, bv, ba, v_vel, a_vel);
            if (next != 0.0f) step_fill(step_stream, static_cast<uint64_t>(i), v_n, a_n);
            for (size_t j = 0; j < v.size(); ++j) v_den[j] = v[j] - v_vel[j] * sigma;
            lx::euler_ancestral_step(v, v_den, v_n, sigma, next, cfg.eta, cfg.s_noise);
            for (size_t j = 0; j < a.size(); ++j) a_den[j] = a[j] - a_vel[j] * sigma;
            lx::euler_ancestral_step(a, a_den, a_n, sigma, next, cfg.eta, cfg.s_noise);
        }
    };
    auto flow_add_noise_ref = [](std::vector<float>& x, std::span<const float> noise, float sigma) {
        require(x.size() == noise.size(), "reference flow_add_noise size mismatch");
        const float keep = 1.0f - sigma;
        for (size_t i = 0; i < x.size(); ++i) x[i] = sigma * noise[i] + keep * x[i];
    };

    ref.video_latent_a.resize(va_n);
    ref.audio_latent_a.resize(al_n);
    init_fill(S::StageAInit, ref.video_latent_a, ref.audio_latent_a);
    run_stage(ref.video_latent_a, ref.audio_latent_a, lx::SIGMAS_A, S::StageAStep);

    std::vector<float> small(ref.video_latent_a.size()), big(vb_n);
    synth_unnorm(ref.video_latent_a, small);
    synth_upscale(small, big, cfg.grid_a());
    ref.video_latent_b.resize(vb_n);
    synth_norm(big, ref.video_latent_b);
    ref.audio_latent_b = ref.audio_latent_a;
    std::vector<float> nv(vb_n), na(al_n);
    init_fill(S::StageBInit, nv, na);
    flow_add_noise_ref(ref.video_latent_b, nv, lx::SIGMAS_B[0]);
    flow_add_noise_ref(ref.audio_latent_b, na, lx::SIGMAS_B[0]);

    run_stage(ref.video_latent_b, ref.audio_latent_b, lx::SIGMAS_B, S::StageBStep);

    std::vector<float> latent_un(vb_n);
    synth_unnorm(ref.video_latent_b, latent_un);
    ref.rgb_frames.resize(cfg.rgb_elems());
    std::vector<float> x_t(ref.rgb_frames.size());
    if (use_overrides) lx::Ltx25E2eNoise(oseed).fill(S::VideoVaeInit, 0, x_t);
    else default_noise.fill(S::VideoVaeInit, 0, x_t);
    synth_decode_video_math(latent_un, x_t, ref.rgb_frames);

    ref.audio_48k.resize(static_cast<size_t>(2) * static_cast<size_t>(cfg.audio_samples()));
    synth_decode_audio_math(ref.audio_latent_b, ref.audio_48k);
    return ref;
}

bool ref_matches_result(const RefOutput& ref, const lx::Ltx25E2eResult& r) {
    return bitwise_equal_f32(ref.video_latent_a, r.video_latent_a) &&
           bitwise_equal_f32(ref.audio_latent_a, r.audio_latent_a) &&
           bitwise_equal_f32(ref.video_latent_b, r.video_latent_b) &&
           bitwise_equal_f32(ref.audio_latent_b, r.audio_latent_b) &&
           bitwise_equal_f32(ref.rgb_frames, r.rgb_frames) &&
           bitwise_equal_f32(ref.audio_48k, r.audio_48k);
}

uint64_t result_nan_inf(const lx::Ltx25E2eResult& r) {
    return count_nonfinite_f32(r.video_latent_a) + count_nonfinite_f32(r.audio_latent_a) +
           count_nonfinite_f32(r.video_latent_b) + count_nonfinite_f32(r.audio_latent_b) +
           count_nonfinite_f32(r.rgb_frames) + count_nonfinite_f32(r.audio_48k);
}

void release_result_buffers(lx::Ltx25E2eResult& r) {
    std::vector<float>().swap(r.video_latent_a);
    std::vector<float>().swap(r.audio_latent_a);
    std::vector<float>().swap(r.video_latent_b);
    std::vector<float>().swap(r.audio_latent_b);
    std::vector<float>().swap(r.rgb_frames);
    std::vector<float>().swap(r.audio_48k);
}

// Temporary directory RAII guard for Mode 1 media writer roundtrip + guard tests.
struct TempDirGuard {
    std::string path;

    TempDirGuard() {
        std::string tmpl = "/tmp/ltx25_e2e_m1_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        const char* made = ::mkdtemp(buf.data());
        require(made != nullptr, "mkdtemp failed for Mode 1 media tests");
        path = made;
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
};

std::vector<uint8_t> read_file_bytes(const std::string& p) {
    std::ifstream in(p, std::ios::binary);
    require(in.is_open(), "cannot reopen written media file: " + p);
    std::vector<uint8_t> out((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return out;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
struct CliConfig {
    bool help = false;
    std::string mode;
    int device = -1;
    std::string expect_bdf;
    std::vector<int> devices;
    std::vector<std::string> expect_bdifs;
    std::string tokens_file, text_encoder, transformer, upscaler, video_vae, audio_vae, media_prefix;
    std::string json_out;
    uint64_t seed = 42;
    bool no_media = false;
};

long long parse_device_flag_value(const std::string& s) {
    const long long v = parse_i64_strict(s);
    if (v < 0 || v > std::numeric_limits<int>::max()) throw CliError("--device out of range");
    return v;
}

std::string usage_text() {
    return
        "Usage\n"
        "  test_ltx25_e2e_gpu --mode synthetic --device 4 --expect-bdf 0000:a3:00.0 [--json out.json]\n"
        "  test_ltx25_e2e_gpu --mode live6 --devices 0,1,2,3,4,5 --expect-bdfs B0,...,B5 --tokens-file FILE "
        "--text-encoder FILE --transformer FILE --upscaler FILE --video-vae FILE --audio-vae FILE --media-prefix PREFIX [--json out.json]\n"
        "  test_ltx25_e2e_gpu --mode live4 --devices 0,1,2,3 --expect-bdfs B0,...,B3 --tokens-file FILE "
        "--text-encoder FILE --transformer FILE --upscaler FILE --video-vae FILE --audio-vae FILE --media-prefix PREFIX [--json out.json]\n"
        "Options: --seed N (default 42), --no-media, --help\n";
}

std::string mode_name_for(const std::string& m) {
    if (m == "synthetic") return kMode1Name;
    if (m == "live6") return kMode2AName;
    if (m == "live4") return kMode2BName;
    return "unknown";
}

CliConfig parse_and_validate_cli(int argc, char** argv) {
    CliConfig cfg;
    std::set<std::string> seen;
    auto once = [&](const std::string& flag) {
        if (!seen.insert(flag).second) throw CliError("duplicate flag: " + flag);
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw CliError(std::string("missing value after ") + flag);
            return std::string(argv[++i]);
        };
        if (a == "--help" || a == "-h") {
            once("--help");
            cfg.help = true;
        } else if (a == "--mode") {
            once(a);
            cfg.mode = next("--mode");
        } else if (a == "--device") {
            once(a);
            cfg.device = static_cast<int>(parse_device_flag_value(next("--device")));
        } else if (a == "--expect-bdf") {
            once(a);
            cfg.expect_bdf = next("--expect-bdf");
        } else if (a == "--devices") {
            once(a);
            cfg.devices = parse_int_list_cli(next("--devices"), "--devices");
        } else if (a == "--expect-bdfs") {
            once(a);
            cfg.expect_bdifs = parse_bdf_list_cli(next("--expect-bdfs"));
        } else if (a == "--tokens-file") {
            once(a);
            cfg.tokens_file = next("--tokens-file");
        } else if (a == "--text-encoder") {
            once(a);
            cfg.text_encoder = next("--text-encoder");
        } else if (a == "--transformer") {
            once(a);
            cfg.transformer = next("--transformer");
        } else if (a == "--upscaler") {
            once(a);
            cfg.upscaler = next("--upscaler");
        } else if (a == "--video-vae") {
            once(a);
            cfg.video_vae = next("--video-vae");
        } else if (a == "--audio-vae") {
            once(a);
            cfg.audio_vae = next("--audio-vae");
        } else if (a == "--media-prefix") {
            once(a);
            cfg.media_prefix = next("--media-prefix");
        } else if (a == "--json") {
            once(a);
            cfg.json_out = next("--json");
        } else if (a == "--seed") {
            once(a);
            cfg.seed = parse_u64_strict(next("--seed"));
        } else if (a == "--no-media") {
            once(a);
            cfg.no_media = true;
        } else {
            throw CliError("unknown argument: " + a);
        }
    }
    if (cfg.help) return cfg;

    if (cfg.mode != "synthetic" && cfg.mode != "live6" && cfg.mode != "live4")
        throw CliError("--mode must be one of synthetic, live6, live4");
    const bool synthetic = (cfg.mode == "synthetic");

    if (synthetic) {
        if (!seen.count("--device")) throw CliError("synthetic mode requires --device");
        if (!seen.count("--expect-bdf")) throw CliError("synthetic mode requires --expect-bdf");
        if (seen.count("--devices") || seen.count("--expect-bdfs"))
            throw CliError("synthetic mode uses --device/--expect-bdf, not --devices/--expect-bdfs");
        if (!cfg.expect_bdf.empty() && !is_strict_canonical_bdf(cfg.expect_bdf))
            throw BdfFail("--expect-bdf is not strict lowercase canonical dddd:bb:dd.f form: " + cfg.expect_bdf);
    } else {
        if (!seen.count("--devices")) throw CliError("live mode requires --devices");
        if (!seen.count("--expect-bdfs")) throw CliError("live mode requires --expect-bdfs");
        if (seen.count("--device") || seen.count("--expect-bdf"))
            throw CliError("live mode uses --devices/--expect-bdfs, not --device/--expect-bdf");
        const size_t want_n = (cfg.mode == "live6") ? 6u : 4u;
        if (cfg.devices.size() != want_n)
            throw CliError(std::string("mode ") + cfg.mode + " requires exactly " + std::to_string(want_n) + " devices");
        if (cfg.expect_bdifs.size() != cfg.devices.size())
            throw CliError("--expect-bdfs count must equal --devices count");
        for (const char* name : {"tokens-file", "text-encoder", "transformer", "upscaler", "video-vae", "audio-vae", "media-prefix"}) {
            const std::string* val = nullptr;
            if (std::string_view(name) == "tokens-file") val = &cfg.tokens_file;
            else if (std::string_view(name) == "text-encoder") val = &cfg.text_encoder;
            else if (std::string_view(name) == "transformer") val = &cfg.transformer;
            else if (std::string_view(name) == "upscaler") val = &cfg.upscaler;
            else if (std::string_view(name) == "video-vae") val = &cfg.video_vae;
            else if (std::string_view(name) == "audio-vae") val = &cfg.audio_vae;
            else val = &cfg.media_prefix;
            if (!seen.count(std::string("--") + name) || val->empty())
                throw CliError(std::string("live mode requires non-empty --") + name);
        }
        if (cfg.media_prefix.back() == '/') throw CliError("--media-prefix must not end with '/'");
        if (cfg.no_media) {
            // Even with --no-media the media prefix must not be a .safetensors path.
            if (is_safetensors_path(cfg.media_prefix)) throw CliError("--media-prefix must not end in .safetensors");
        }
    }

    if (seen.count("--json")) {
        if (cfg.json_out.empty()) throw CliError("--json path must not be empty");
        if (cfg.json_out.back() == '/' || is_safetensors_path(cfg.json_out))
            throw CliError("--json must not be a directory path or target a .safetensors file");
        std::vector<std::string> inputs = {cfg.tokens_file, cfg.text_encoder, cfg.transformer,
                                           cfg.upscaler, cfg.video_vae, cfg.audio_vae};
        if (!synthetic && !cfg.media_prefix.empty()) {
            inputs.push_back(cfg.media_prefix + ".rgb24");
            inputs.push_back(cfg.media_prefix + ".wav");
            inputs.push_back(cfg.media_prefix + "_f0.ppm");
            inputs.push_back(cfg.media_prefix + "_f72.ppm");
            inputs.push_back(cfg.media_prefix + "_f144.ppm");
        }
        for (const auto& in : inputs)
            if (!in.empty() && paths_alias(cfg.json_out, in))
                throw CliError("--json must not alias an input or media file: " + in);
    }
    return cfg;
}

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

std::string common_receipt_fields(bool ok, const std::string& mode_name, const std::vector<int>& device_indices,
                                  const std::vector<std::string>& bdfs, uint64_t nan_inf_count,
                                  bool exact_repeat_bitwise, bool exact_repeat_sha_equal,
                                  const std::string& repeat_sha_json, const RssSample& rss,
                                  const CheckLog& logs) {
    const bool hwm_ok = rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    std::ostringstream os;
    os << "{\"mode\":" << json_escape(mode_name)
       << ",\"devices\":" << int_array_json(device_indices)
       << ",\"bdfs\":" << str_array_json(bdfs)
       << ",\"ok\":" << (ok ? "true" : "false")
       << ",\"nan_inf_count\":" << nan_inf_count
       << ",\"exact_repeat_bitwise\":" << (exact_repeat_bitwise ? "true" : "false")
       << ",\"exact_repeat_sha256_equal\":" << (exact_repeat_sha_equal ? "true" : "false")
       << ",\"repeat_sha256_passes\":" << repeat_sha_json
       << ",\"vmhwm_cap_ok\":" << (hwm_ok ? "true" : "false")
       << ",\"vmhwm_bytes\":" << rss.hwm_bytes
       << ",\"host_memory\":{\"vmhwm_cap_ok\":" << (hwm_ok ? "true" : "false")
       << ",\"vmhwm_peak_bytes\":" << rss.hwm_bytes
       << ",\"rss_peak_bytes\":" << rss.rss_bytes
       << ",\"vmhwm_cap_bytes\":" << kHwmCapBytes << '}'
       << ",\"checks_fail\":" << logs.fail_count
       << ",\"checks_pass\":" << logs.pass_count
       << ",\"checks\":" << logs.to_json_array();
    return os.str();
}

// ---------------------------------------------------------------------------
// Mode 1: synthetic 5-component orchestration parity + Card-4 context & VRAM sanity
// ---------------------------------------------------------------------------
struct RunContext {
    std::vector<sycl::device> devices;
    std::vector<int> device_indices;
    std::vector<std::string> bdfs;
    CliConfig cli;
    std::vector<std::string> forbid_inputs;
};

bool all_tensors_bitwise_equal(const lx::Ltx25E2eResult& a, const lx::Ltx25E2eResult& b) {
    return bitwise_equal_f32(a.video_latent_a, b.video_latent_a) &&
           bitwise_equal_f32(a.audio_latent_a, b.audio_latent_a) &&
           bitwise_equal_f32(a.video_latent_b, b.video_latent_b) &&
           bitwise_equal_f32(a.audio_latent_b, b.audio_latent_b) &&
           bitwise_equal_f32(a.rgb_frames, b.rgb_frames) &&
           bitwise_equal_f32(a.audio_48k, b.audio_48k);
}

template <class Fn>
bool throws_invalid(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
    }
    return false;
}

int run_mode1(const RunContext& h) {
    RssMonitor rss_mon;
    CheckLog logs;
    require(h.devices.size() == 1 && h.bdfs.size() == 1, "Mode 1 expects exactly one device");
    const sycl::device dev = h.devices.front();
    require(pci_bdf_of(dev) == h.bdfs.front(), "Mode 1 device BDF changed before run");

    // Small non-square clip (128x64, 17 frames -> 3x1x2 stage A grid, 3x2x4 stage B grid, 18 audio latents).
    lx::Ltx25E2eConfig cfg;
    cfg.width = 128;
    cfg.height = 64;
    cfg.frames = 17;
    cfg.derive();
    cfg.seed = h.cli.seed;
    cfg.validate();

    const std::vector<int> tokens = {2, 17, 31, 4096, 90210, 236761};
    const uint64_t oseed = override_seed_for(cfg.seed);
    using S = lx::Ltx25NoiseStream;

    // (1) Mock 5-component E2E twice with exact noise overrides, plus once on the default Ltx25E2eNoise generator.
    OvStats ov_stats;
    lx::Ltx25E2eNoiseOverrides ov = make_overrides(oseed, ov_stats);
    HandoffProbe probe1, probe2, probe_gen;
    SynthText text1, text2, text_gen;
    SynthDit dit1(probe1), dit2(probe2), dit_gen(probe_gen);
    SynthAux aux1(probe1), aux2(probe2), aux_gen(probe_gen);

    lx::Ltx25E2eResult pass1 = lx::run_ltx25_e2e(text1, dit1, aux1, tokens, cfg, &ov);
    lx::Ltx25E2eResult pass2 = lx::run_ltx25_e2e(text2, dit2, aux2, tokens, cfg, &ov);
    lx::Ltx25E2eResult pass_gen = lx::run_ltx25_e2e(text_gen, dit_gen, aux_gen, tokens, cfg, nullptr);

    const RefOutput ref_ov = run_independent_ref(cfg, tokens, true, oseed);
    const RefOutput ref_gen = run_independent_ref(cfg, tokens, false, 0);
    const bool p1_ref = ref_matches_result(ref_ov, pass1);
    const bool p2_ref = ref_matches_result(ref_ov, pass2);
    const bool gen_ref_ok = ref_matches_result(ref_gen, pass_gen);
    const bool pass1_pass2_bitwise = all_tensors_bitwise_equal(pass1, pass2);

    const uint64_t nan_inf_count = result_nan_inf(pass1) + result_nan_inf(pass2) + result_nan_inf(pass_gen);
    const bool counts_ok = ov_stats.init_a == 2 && ov_stats.init_b == 2 &&
                           ov_stats.step_a == 14 && ov_stats.step_b == 4 && ov_stats.vae_init == 2;
    std::vector<float> want_sigmas(lx::SIGMAS_A.begin(), lx::SIGMAS_A.end() - 1);
    want_sigmas.insert(want_sigmas.end(), lx::SIGMAS_B.begin(), lx::SIGMAS_B.end() - 1);
    const bool schedule_ok = probe1.forward_sigmas == want_sigmas &&
                             probe1.clip_calls == 2 && probe1.unnorm_calls == 2 &&
                             probe1.upscale_calls == 1 && probe1.norm_calls == 1 &&
                             probe1.decode_video_calls == 1 && probe1.decode_audio_calls == 1;
    logs.add("e2e_5comp_parity_vs_cpu_ref",
             p1_ref && p2_ref && gen_ref_ok && pass1_pass2_bitwise && schedule_ok && counts_ok && nan_inf_count == 0,
             std::string("\"pass1_vs_ref\":") + (p1_ref ? "true" : "false") +
             ",\"pass2_vs_ref\":" + (p2_ref ? "true" : "false") +
             ",\"default_generator_vs_ref\":" + (gen_ref_ok ? "true" : "false") +
             ",\"schedule_8_plus_3_ok\":" + (schedule_ok ? "true" : "false") +
             ",\"override_callback_counts_ok\":" + (counts_ok ? "true" : "false"));

    // (2) Explicit upscale handoff parity: un_normalize -> upscale -> normalize -> flow_add_noise(SIGMAS_B[0]).
    std::vector<float> unn_a(pass1.video_latent_a.size());
    synth_unnorm(pass1.video_latent_a, unn_a);
    std::vector<float> up_ref(probe1.last_upscale_out.size());
    synth_upscale(unn_a, up_ref, cfg.grid_a());
    std::vector<float> norm_ref(up_ref.size());
    synth_norm(up_ref, norm_ref);

    std::vector<float> nb_v(norm_ref.size()), nb_a(pass1.audio_latent_a.size());
    fill_override_noise(oseed, S::StageBInit, 0, nb_v, nb_a);
    std::vector<float> exp_b_v = norm_ref, exp_b_a = pass1.audio_latent_a;
    const float sigma_b0 = lx::SIGMAS_B[0];
    const float one_minus_b0 = 1.0f - sigma_b0;
    for (size_t i = 0; i < exp_b_v.size(); ++i)
        exp_b_v[i] = sigma_b0 * nb_v[i] + one_minus_b0 * exp_b_v[i];
    for (size_t i = 0; i < exp_b_a.size(); ++i)
        exp_b_a[i] = sigma_b0 * nb_a[i] + one_minus_b0 * exp_b_a[i];

    std::vector<float> exp_dec_lat(pass1.video_latent_b.size());
    synth_unnorm(pass1.video_latent_b, exp_dec_lat);
    std::vector<float> exp_x_t(pass1.rgb_frames.size());
    lx::Ltx25E2eNoise(oseed).fill(S::VideoVaeInit, 0, exp_x_t);

    const bool handoff_ok =
        probe1.upscale_calls == 1 &&
        bitwise_equal_f32(probe1.last_upscale_in, unn_a) &&
        bitwise_equal_f32(probe1.last_upscale_out, up_ref) &&
        probe1.stage_b_captured &&
        bitwise_equal_f32(probe1.first_stage_b_v, exp_b_v) &&
        bitwise_equal_f32(probe1.first_stage_b_a, exp_b_a) &&
        bitwise_equal_f32(probe1.last_decode_latent, exp_dec_lat) &&
        bitwise_equal_f32(probe1.last_decode_x_t, exp_x_t);
    logs.add("e2e_upscale_handoff_parity", handoff_ok,
             std::string("\"unnorm_to_upscale_in\":" ) + (bitwise_equal_f32(probe1.last_upscale_in, unn_a) ? "true" : "false") +
             ",\"stage_b_init_flow_add_noise\":" + ((bitwise_equal_f32(probe1.first_stage_b_v, exp_b_v) &&
                                                     bitwise_equal_f32(probe1.first_stage_b_a, exp_b_a)) ? "true" : "false") +
             ",\"decode_unnorm_and_xt\":" + ((bitwise_equal_f32(probe1.last_decode_latent, exp_dec_lat) &&
                                             bitwise_equal_f32(probe1.last_decode_x_t, exp_x_t)) ? "true" : "false"));

    // (3) Fail-closed guards: tokens, config, VAE channel mismatch, VRAM placement/plan refusals, media paths/sizes.
    HandoffProbe gp;
    SynthText gt;
    SynthDit gd(gp);
    SynthAux ga(gp);
    const bool bad_tokens_graph = throws_invalid([&] {
        const lx::Ltx25E2eResult r = lx::run_ltx25_e2e(gt, gd, ga, std::vector<int>{}, cfg, nullptr);
        (void)r;
    }) && gp.forward_sigmas.empty();

    const auto bad_cfg_throws = [&](auto mut) {
        lx::Ltx25E2eConfig c = cfg;
        mut(c);
        return throws_invalid([&] { c.validate(); });
    };
    const bool bad_cfg =
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.frames = 18; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.width = 288; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.height = 0; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.fps = 0.0f; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.eta = 0.0f; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.eta = 1.5f; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.stage_b_h = 1; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.audio_frames = 17; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.audio_sample_rate = 44100; }) &&
        bad_cfg_throws([](lx::Ltx25E2eConfig& c) { c.sampler = static_cast<lx::Ltx25Sampler>(77); }) &&
        throws_invalid([&] {
            SynthAux wrong_aux(gp, cfg.video_channels / 2);
            const lx::Ltx25E2eResult r = lx::run_ltx25_e2e(gt, gd, wrong_aux, tokens, cfg, nullptr);
            (void)r;
        });

    const lx::Ltx25E2eTopology six_topo = lx::Ltx25E2eTopology::SixCard;
    const lx::Ltx25E2eTopology four_topo = lx::Ltx25E2eTopology::FourCard;
    const lx::Ltx25E2ePlacement six_plan = lx::plan_ltx25_e2e_placement(six_topo);
    const lx::Ltx25E2ePlacement four_plan = lx::plan_ltx25_e2e_placement(four_topo);
    const uint64_t plenty = 34ULL * 1024ULL * 1024ULL * 1024ULL;
    std::vector<uint64_t> free6_ok(6, plenty), free4_ok(4, plenty);
    const std::vector<uint64_t> b6 = lx::verify_ltx25_e2e_vram_plan(six_plan, free6_ok, kVramReserveBytes);
    const std::vector<uint64_t> b4 = lx::verify_ltx25_e2e_vram_plan(four_plan, free4_ok, kVramReserveBytes);
    std::vector<uint64_t> tight6 = b6;
    for (uint64_t& v : tight6) v += kVramReserveBytes;
    bool tight6_exact_passed = true;
    try {
        (void)lx::verify_ltx25_e2e_vram_plan(six_plan, tight6, kVramReserveBytes);
    } catch (...) {
        tight6_exact_passed = false;
    }
    std::vector<uint64_t> one_byte_short = tight6;
    one_byte_short[0] -= 1;

    const bool placement_refusal =
        throws_std([&] { (void)lx::verify_ltx25_e2e_vram_plan(six_plan, std::vector<uint64_t>(6, 0), kVramReserveBytes); }) &&
        throws_std([&] { (void)lx::verify_ltx25_e2e_vram_plan(six_plan, one_byte_short, kVramReserveBytes); }) &&
        throws_invalid([&] { (void)lx::verify_ltx25_e2e_vram_plan(six_plan, free4_ok, kVramReserveBytes); }) &&
        throws_invalid([&] { (void)lx::verify_ltx25_e2e_vram_plan(six_plan, std::vector<uint64_t>{}, kVramReserveBytes); }) &&
        throws_invalid([&] {
            lx::Ltx25E2ePlacement bad = six_plan;
            bad.dit_split[0] = 11;      // 49 blocks
            (void)lx::verify_ltx25_e2e_vram_plan(bad, free6_ok, kVramReserveBytes);
        }) &&
        throws_invalid([&] {
            lx::Ltx25E2ePlacement bad = six_plan;
            bad.dit_devices[1] = 0;     // duplicate device
            (void)lx::verify_ltx25_e2e_vram_plan(bad, free6_ok, kVramReserveBytes);
        }) &&
        throws_invalid([&] {
            lx::Ltx25E2ePlacement bad = six_plan;
            bad.aux_device = -1;
            (void)lx::verify_ltx25_e2e_vram_plan(bad, free6_ok, kVramReserveBytes);
        }) &&
        throws_invalid([&] { (void)lx::plan_ltx25_e2e_placement(static_cast<lx::Ltx25E2eTopology>(9)); }) &&
        tight6_exact_passed &&
        six_plan.text_devices == std::vector<int>{4} && six_plan.aux_device == 5 &&
        four_plan.text_devices == std::vector<int>({2, 3}) && four_plan.aux_device == 1 &&
        b6.size() == 6 && b4.size() == 4 && b6[4] > 0 && b4[2] > 0 && b4[3] > 0;

    bool bad_tokens_parser = true;
    for (const std::string& bad : {std::string(""), std::string("  \n "), std::string("5,6"), std::string("2,0"),
                                   std::string("2,-3"), std::string("2,abc"), std::string("2,5,"),
                                   std::string("2,5,6x")}) {
        if (!throws_std([&] { (void)parse_tokens_text(bad); })) bad_tokens_parser = false;
    }
    {
        std::string many = "2";
        for (int i = 0; i < 1024; ++i) many += ",7";
        bad_tokens_parser = bad_tokens_parser && throws_std([&] { (void)parse_tokens_text(many); });
    }
    const bool tokens_parser_ok = bad_tokens_parser && parse_tokens_text("  2, 5 , 9 \n") == std::vector<int>({2, 5, 9});
    const bool bdf_parser_ok = !is_strict_canonical_bdf("0000:A3:00.0") &&
                               !is_strict_canonical_bdf("0000:a3:00.8") &&
                               !is_strict_canonical_bdf("0000:a3:00.0 ") &&
                               !is_strict_canonical_bdf("0000:a3:20.0") &&
                               !is_strict_canonical_bdf("a3:00.0") &&
                               is_strict_canonical_bdf("0000:a3:00.0");

    bool media_guards_ok = false, media_roundtrip_ok = false;
    {
        TempDirGuard td;
        const std::string wav_path = td.path + "/good.wav";
        const std::string rgb_path = td.path + "/good.rgb24";
        const std::string ppm_path = td.path + "/good_f0.ppm";
        const lx::Ltx25E2eResult& r = pass2;

        lx::write_wav_pcm16(wav_path, r.audio_48k, r.audio_samples, r.audio_sample_rate);
        lx::write_rgb24_frames(rgb_path, r.rgb_frames, r.frames, r.height, r.width);
        lx::write_ppm_frame(ppm_path, r.rgb_frames, r.frames, r.height, r.width, 0);
        const std::vector<uint8_t> wb = read_file_bytes(wav_path);
        const std::vector<uint8_t> rb = read_file_bytes(rgb_path);
        const std::vector<uint8_t> pb = read_file_bytes(ppm_path);
        const std::string ppm_head(pb.begin(), pb.begin() + std::min<size_t>(pb.size(), 16));
        media_roundtrip_ok =
            wb.size() == 44 + static_cast<size_t>(4) * static_cast<size_t>(r.audio_samples) &&
            std::memcmp(wb.data(), "RIFF", 4) == 0 && std::memcmp(wb.data() + 8, "WAVEfmt ", 8) == 0 &&
            rb.size() == r.rgb_frames.size() &&
            ppm_head.rfind("P6\n128 64\n255\n", 0) == 0;

        const std::string blocker = td.path + "/blocker_file";
        {
            std::ofstream of(blocker, std::ios::binary);
            of << "x";
        }
        const std::string dir_dest = td.path + "/existing_dir.wav";
        std::filesystem::create_directory(dir_dest);

        std::vector<float> small_audio(64, 0.25f);
        std::vector<float> nan_audio = small_audio;
        nan_audio[3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> nan_rgb(3 * 4 * 4 * 4, 0.1f);
        nan_rgb[26] = std::numeric_limits<float>::infinity(); // frame 1 in [3][4][4][4] (frame 0 is [0..15])

        const bool wav_bad =
            throws_std([&] { lx::write_wav_pcm16(td.path + "/w1.wav", small_audio, 33); }) &&
            throws_std([&] { lx::write_wav_pcm16(td.path + "/w2.wav", small_audio, 0); }) &&
            throws_std([&] { lx::write_wav_pcm16(td.path + "/w3.wav", small_audio, 32, 0); }) &&
            throws_std([&] { lx::write_wav_pcm16(td.path + "/w4.wav", nan_audio, 32); }) &&
            throws_std([&] { lx::write_wav_pcm16(dir_dest, small_audio, 32); }) &&
            throws_std([&] { lx::write_wav_pcm16(blocker + "/sub.wav", small_audio, 32); }) &&
            throws_std([&] { lx::write_wav_pcm16(td.path + "/missing_dir/x.wav", small_audio, 32); });
        const bool rgb_bad =
            throws_std([&] { lx::write_rgb24_frames(td.path + "/r1.rgb24", r.rgb_frames, r.frames - 1, r.height, r.width); }) &&
            throws_std([&] { lx::write_rgb24_frames(td.path + "/r2.rgb24", r.rgb_frames, 0, r.height, r.width); }) &&
            throws_std([&] { lx::write_rgb24_frames(td.path + "/r3.rgb24", nan_rgb, 4, 4, 4); }) &&
            throws_std([&] { lx::write_rgb24_frames(dir_dest, r.rgb_frames, r.frames, r.height, r.width); });
        const bool ppm_bad =
            throws_std([&] { lx::write_ppm_frame(td.path + "/p1.ppm", r.rgb_frames, r.frames, r.height, r.width, -1); }) &&
            throws_std([&] { lx::write_ppm_frame(td.path + "/p2.ppm", r.rgb_frames, r.frames, r.height, r.width, r.frames); }) &&
            throws_std([&] { lx::write_ppm_frame(td.path + "/p3.ppm", r.rgb_frames, r.frames - 2, r.height, r.width, 0); }) &&
            throws_std([&] { lx::write_ppm_frame(td.path + "/p4.ppm", nan_rgb, 4, 4, 4, 1); });

        // Ensure the refused calls left no partial destination files behind.
        const bool no_partial_files =
            !std::filesystem::exists(td.path + "/w1.wav") &&
            !std::filesystem::exists(td.path + "/r1.rgb24") &&
            !std::filesystem::exists(td.path + "/p1.ppm");
        media_guards_ok = wav_bad && rgb_bad && ppm_bad && no_partial_files;
    }
    logs.add("e2e_fail_closed_guards",
             bad_tokens_graph && bad_cfg && placement_refusal && tokens_parser_ok && bdf_parser_ok && media_guards_ok,
             std::string("\"bad_tokens\":") + (bad_tokens_graph ? "true" : "false") +
             ",\"bad_config\":" + (bad_cfg ? "true" : "false") +
             ",\"vram_plan_refusal\":" + (placement_refusal ? "true" : "false") +
             ",\"tokens_parser\":" + (tokens_parser_ok ? "true" : "false") +
             ",\"bdf_parser\":" + (bdf_parser_ok ? "true" : "false") +
             ",\"media_paths_sizes\":" + (media_guards_ok ? "true" : "false"));
    logs.add("media_writers_roundtrip_ok", media_roundtrip_ok);

    // (4) Dedicated Card-4 sycl::context(dev, handler) sanity + free_vram_bytes() telemetry.
    bool ctx_vram_ok = false;
    auto ctx_async_err = std::make_shared<std::atomic<bool>>(false);
    uint64_t free_before_ctx = 0, free_in_ctx = 0, free_after_ctx = 0;
    try {
        free_before_ctx = require_free_vram(dev, "mode1_before_context");
        {
            const sycl::async_handler handler = [ctx_async_err](sycl::exception_list exs) noexcept {
                ctx_async_err->store(true, std::memory_order_release);
                for (const std::exception_ptr& ep : exs) {
                    try {
                        if (ep) std::rethrow_exception(ep);
                    } catch (const std::exception& e) {
                        std::cerr << "mode1 async SYCL exception: " << e.what() << '\n';
                    } catch (...) {
                        std::cerr << "mode1 async SYCL exception: unknown\n";
                    }
                }
            };
            sycl::context ctx(dev, handler);
            const std::vector<sycl::device> ctx_devs = ctx.get_devices();
            bool bdf_in_ctx = false;
            for (const auto& d : ctx_devs)
                if (pci_bdf_of(d) == h.bdfs.front()) bdf_in_ctx = true;
            free_in_ctx = require_free_vram(dev, "mode1_inside_context");
            ctx_vram_ok = bdf_in_ctx && ctx_devs.size() == 1;
        }
        free_after_ctx = require_free_vram(dev, "mode1_after_context");
    } catch (const std::exception& e) {
        std::cerr << "card4 context/vram probe exception: " << e.what() << '\n';
        ctx_vram_ok = false;
    }
    ctx_vram_ok = ctx_vram_ok && !ctx_async_err->load(std::memory_order_acquire) &&
                  free_before_ctx > 0 && free_in_ctx > 0 && free_after_ctx > 0;
    logs.add("card4_context_and_vram_telemetry_ok", ctx_vram_ok,
             "\"free_before_context_bytes\":" + std::to_string(free_before_ctx) +
             ",\"free_inside_context_bytes\":" + std::to_string(free_in_ctx) +
             ",\"free_after_context_bytes\":" + std::to_string(free_after_ctx));

    const double total_generate_ms = pass2.timings.total_generate_ms;
    logs.add("total_generate_ms_positive_finite", positive_finite(total_generate_ms),
             "\"total_generate_ms\":" + finite_json(total_generate_ms));

    const RssSample rss = rss_mon.finish();
    logs.add("vmhwm_within_2_5gib_cap", rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes);

    const std::string h1_rgb = sha256_f32(pass1.rgb_frames), h2_rgb = sha256_f32(pass2.rgb_frames);
    const std::string h1_aud = sha256_f32(pass1.audio_48k), h2_aud = sha256_f32(pass2.audio_48k);
    const bool exact_repeat_sha_equal = (h1_rgb == h2_rgb) && (h1_aud == h2_aud);
    std::ostringstream hashes_os;
    hashes_os << "{\"pass1\":{\"rgb_frames\":\"" << h1_rgb << "\",\"audio_48k\":\"" << h1_aud
              << "\"},\"pass2\":{\"rgb_frames\":\"" << h2_rgb << "\",\"audio_48k\":\"" << h2_aud << "\"}}";

    const bool hwm_ok = rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    const bool overall = logs.all_ok() && pass1_pass2_bitwise && exact_repeat_sha_equal && hwm_ok &&
                         nan_inf_count == 0 && positive_finite(total_generate_ms);

    // common_receipt_fields leaves the root object open after the checks array.
    std::string base = common_receipt_fields(overall, kMode1Name, h.device_indices, h.bdfs, nan_inf_count,
                                             pass1_pass2_bitwise, exact_repeat_sha_equal, hashes_os.str(), rss, logs);
    base += ",\"device_index\":" + std::to_string(h.device_indices.front()) +
            ",\"pci_bdf\":" + json_escape(h.bdfs.front()) +
            ",\"total_generate_ms\":" + finite_json(total_generate_ms) +
            ",\"video_latent_shape\":[" + std::to_string(cfg.stage_b_frames) + "," + std::to_string(cfg.stage_b_h) + "," +
                std::to_string(cfg.stage_b_w) + "]}\n";
    if (!h.cli.json_out.empty())
        write_json_atomic(h.cli.json_out, base, h.forbid_inputs);

    std::cout << "MODE1_RESULT ok=" << (overall ? 1 : 0)
              << " total_generate_ms=" << total_generate_ms
              << " vmhwm_bytes=" << rss.hwm_bytes
              << " checks_pass=" << logs.pass_count
              << " checks_fail=" << logs.fail_count << std::endl;
    return overall ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Mode 2 (live6 / live4): real factories, two-pass bitwise/SHA repeat, media export,
// fail-closed VRAM release telemetry across every requested card.
// ---------------------------------------------------------------------------
struct BackendSet {
    std::unique_ptr<lx::Ltx25TextBackend> text;
    std::unique_ptr<lx::Ltx25DitBackend> dit;
    std::unique_ptr<lx::Ltx25AuxBackend> aux;

    void unload_all_noexcept() noexcept {
        if (aux) { try { aux->unload(); } catch (...) {} }
        if (dit) { try { dit->unload(); } catch (...) {} }
        if (text) { try { text->unload(); } catch (...) {} }
        aux.reset();
        dit.reset();
        text.reset();
    }
    ~BackendSet() { unload_all_noexcept(); }
    BackendSet() = default;
    BackendSet(const BackendSet&) = delete;
    BackendSet& operator=(const BackendSet&) = delete;
};

int run_mode2(const RunContext& h) {
    RssMonitor rss_mon;
    CheckLog logs;
    const bool is_6x = (h.cli.mode == "live6");
    const std::string mode_name = is_6x ? kMode2AName : kMode2BName;
    const size_t n_cards = h.device_indices.size();
    require(n_cards == (is_6x ? 6u : 4u) && h.devices.size() == n_cards && h.bdfs.size() == n_cards,
            "Mode 2 device count mismatch");
    for (size_t i = 0; i < n_cards; ++i)
        require(pci_bdf_of(h.devices[i]) == h.bdfs[i], "Mode 2 device BDF changed before factory load");

    lx::Ltx25E2eConfig cfg;
    cfg.topology = is_6x ? lx::Ltx25E2eTopology::SixCard : lx::Ltx25E2eTopology::FourCard;
    cfg.seed = h.cli.seed;
    cfg.validate();
    require(cfg.width == 256 && cfg.height == 256 && cfg.frames == 145 &&
            cfg.audio_samples() == 288480 && cfg.audio_sample_rate == 48000,
            "live Ltx25E2eConfig does not match [1,3,145,256,256] and 288480 48 kHz samples");

    // Tokens and media parent directory validated on host before any model factory runs.
    const std::vector<int> tokens = read_tokens_file(h.cli.tokens_file);
    if (!h.cli.no_media) {
        const std::filesystem::path parent = std::filesystem::path(h.cli.media_prefix).parent_path();
        if (!parent.empty()) {
            std::error_code ec;
            const bool is_dir = std::filesystem::is_directory(parent, ec);
            require(!ec && is_dir, "media prefix parent directory does not exist: " + parent.string());
        }
    }

    // Fail-closed free VRAM on all requested cards before planning/loading.
    std::vector<uint64_t> before_load(n_cards, 0), after_load(n_cards, 0), after_destroy(n_cards, 0);
    for (size_t i = 0; i < n_cards; ++i)
        before_load[i] = require_free_vram(h.devices[i], "before_load");

    const lx::Ltx25E2ePlacement placement = lx::plan_ltx25_e2e_placement(cfg.topology);
    const std::vector<uint64_t> planned_bytes =
        lx::verify_ltx25_e2e_vram_plan(placement, before_load, kVramReserveBytes);

    const auto local_dev = [&](int local_idx) -> const sycl::device& {
        require(local_idx >= 0 && static_cast<size_t>(local_idx) < n_cards, "placement local device index out of range");
        return h.devices[static_cast<size_t>(local_idx)];
    };
    std::vector<sycl::device> text_devs, dit_devs;
    for (const int d : placement.text_devices) text_devs.push_back(local_dev(d));
    for (const int d : placement.dit_devices) dit_devs.push_back(local_dev(d));
    const sycl::device aux_dev = local_dev(placement.aux_device);

    using Clock = std::chrono::steady_clock;
    BackendSet bs;
    double text_load_s = 0.0, dit_load_s = 0.0, aux_load_s = 0.0;
    bool audio_overlapped = false;
    size_t audio_idx = static_cast<size_t>(placement.aux_device);
    {
        const auto t0 = Clock::now();
        check_cancel();
        bs.text = lx::make_ltx25_text_backend(h.cli.text_encoder, text_devs, 1024, kVramReserveBytes, false);
        const auto t1 = Clock::now();
        text_load_s = std::chrono::duration<double>(t1 - t0).count();

        const auto t2 = Clock::now();
        check_cancel();
        bs.dit = lx::make_ltx25_dit_backend(h.cli.transformer, dit_devs, placement.dit_split, cfg.dit_limits(),
                                            1024, kVramReserveBytes);
        const auto t3 = Clock::now();
        dit_load_s = std::chrono::duration<double>(t3 - t2).count();

        const auto t4 = Clock::now();
        check_cancel();
        const sycl::device* audio_dev = nullptr;
        const size_t cand_audio_idx = is_6x ? 3u : 2u;
        const uint64_t audio_need = lx::Ltx25E2eFootprint{}.audio_vae;
        if (n_cards >= 4 && cand_audio_idx != static_cast<size_t>(placement.aux_device) &&
            before_load[cand_audio_idx] >= planned_bytes[cand_audio_idx] + kVramReserveBytes + audio_need) {
            audio_dev = &h.devices[cand_audio_idx];
            audio_idx = cand_audio_idx;
        }
        bs.aux = lx::make_ltx25_aux_backend(h.cli.upscaler, h.cli.video_vae, h.cli.audio_vae, aux_dev,
                                            cfg.grid_a(), cfg.grid_b(), cfg.audio_frames, kVramReserveBytes, false, audio_dev);
        audio_overlapped = bs.aux->can_overlap_video_audio();
        const auto t5 = Clock::now();
        aux_load_s = std::chrono::duration<double>(t5 - t4).count();
    }
    for (size_t i = 0; i < n_cards; ++i)
        after_load[i] = require_free_vram(h.devices[i], "after_load");

    // Two full E2E generation passes.
    check_cancel();
    lx::Ltx25E2eResult p1 = lx::run_ltx25_e2e(*bs.text, *bs.dit, *bs.aux, tokens, cfg, nullptr, check_cancel);
    const std::string p1_h_rgb = sha256_f32(p1.rgb_frames), p1_h_aud = sha256_f32(p1.audio_48k);
    const std::string p1_h_vla = sha256_f32(p1.video_latent_a), p1_h_ala = sha256_f32(p1.audio_latent_a);
    const std::string p1_h_vl = sha256_f32(p1.video_latent_b), p1_h_al = sha256_f32(p1.audio_latent_b);

    check_cancel();
    lx::Ltx25E2eResult p2 = lx::run_ltx25_e2e(*bs.text, *bs.dit, *bs.aux, tokens, cfg, nullptr, check_cancel);
    const std::string p2_h_rgb = sha256_f32(p2.rgb_frames), p2_h_aud = sha256_f32(p2.audio_48k);
    const std::string p2_h_vla = sha256_f32(p2.video_latent_a), p2_h_ala = sha256_f32(p2.audio_latent_a);
    const std::string p2_h_vl = sha256_f32(p2.video_latent_b), p2_h_al = sha256_f32(p2.audio_latent_b);

    const bool exact_bitwise =
        bitwise_equal_f32(p1.rgb_frames, p2.rgb_frames) &&
        bitwise_equal_f32(p1.audio_48k, p2.audio_48k) &&
        bitwise_equal_f32(p1.video_latent_a, p2.video_latent_a) &&
        bitwise_equal_f32(p1.audio_latent_a, p2.audio_latent_a) &&
        bitwise_equal_f32(p1.video_latent_b, p2.video_latent_b) &&
        bitwise_equal_f32(p1.audio_latent_b, p2.audio_latent_b);
    const bool exact_sha_equal =
        p1_h_rgb == p2_h_rgb && p1_h_aud == p2_h_aud &&
        p1_h_vla == p2_h_vla && p1_h_ala == p2_h_ala &&
        p1_h_vl == p2_h_vl && p1_h_al == p2_h_al;
    const uint64_t nan_inf_count = result_nan_inf(p1) + result_nan_inf(p2);

    const int out_frames = p2.frames, out_h = p2.height, out_w = p2.width;
    const int audio_samples = p2.audio_samples, audio_sr = p2.audio_sample_rate;
    const size_t rgb_n = p2.rgb_frames.size(), audio_n = p2.audio_48k.size();
    const double rgb_rms = rms_f32(p2.rgb_frames), rgb_std = std_f32(p2.rgb_frames), audio_rms = rms_f32(p2.audio_48k);
    lx::Ltx25E2eTimings timings = p2.timings;
    timings.text_load_s = text_load_s;
    timings.dit_load_s = dit_load_s;
    timings.aux_load_s = aux_load_s;

    // Free pass1 host buffers right away; export from pass2 next.
    release_result_buffers(p1);

    timings.export_ms = 0.0;
    if (!h.cli.no_media) {
        check_cancel();
        const auto e0 = Clock::now();
        lx::write_rgb24_frames(h.cli.media_prefix + ".rgb24", p2.rgb_frames, out_frames, out_h, out_w);
        lx::write_wav_pcm16(h.cli.media_prefix + ".wav", p2.audio_48k, audio_samples, audio_sr);
        lx::write_ppm_frame(h.cli.media_prefix + "_f0.ppm", p2.rgb_frames, out_frames, out_h, out_w, 0);
        lx::write_ppm_frame(h.cli.media_prefix + "_f72.ppm", p2.rgb_frames, out_frames, out_h, out_w, 72);
        lx::write_ppm_frame(h.cli.media_prefix + "_f144.ppm", p2.rgb_frames, out_frames, out_h, out_w, 144);
        const auto e1 = Clock::now();
        timings.export_ms = std::chrono::duration<double, std::milli>(e1 - e0).count();
    }
    release_result_buffers(p2);

    // Explicit unload and destruction of all three backends, then free VRAM on every card.
    bs.aux->unload();
    bs.dit->unload();
    bs.text->unload();
    bs.aux.reset();
    bs.dit.reset();
    bs.text.reset();
    ::usleep(50'000);

    for (size_t i = 0; i < n_cards; ++i)
        after_destroy[i] = require_free_vram(h.devices[i], "after_destroy");

    // Contexts that lived on local card i: dit + text + aux (+ separate audio card when overlapped).
    std::vector<uint64_t> nctx(n_cards, 0);
    for (const int d : placement.dit_devices) ++nctx[static_cast<size_t>(d)];
    for (const int d : placement.text_devices) ++nctx[static_cast<size_t>(d)];
    ++nctx[static_cast<size_t>(placement.aux_device)];
    if (audio_overlapped) ++nctx[audio_idx];

    bool all_vram_ok = true;
    std::ostringstream vram_os;
    vram_os << '[';
    for (size_t i = 0; i < n_cards; ++i) {
        const uint64_t delta = before_load[i] > after_load[i] ? before_load[i] - after_load[i] : 0;
        const uint64_t freed = after_destroy[i] > after_load[i] ? after_destroy[i] - after_load[i] : 0;
        const uint64_t retained = before_load[i] > after_destroy[i] ? before_load[i] - after_destroy[i] : 0;
        const uint64_t allow = std::max(kBaseSlabAllowance, nctx[i] * kPerContextAllowance);
        const bool pct_ok = freed > 0 &&
            static_cast<unsigned __int128>(freed) * 100u >= static_cast<unsigned __int128>(delta) * 85u;
        const bool retained_ok = before_load[i] <= after_destroy[i] || retained <= allow;
        const bool released_ok = delta > 0 && freed > 0 && pct_ok && retained_ok;
        if (!released_ok) all_vram_ok = false;
        if (i) vram_os << ',';
        vram_os << "{\"device\":" << h.device_indices[i]
                << ",\"bdf\":" << json_escape(h.bdfs[i])
                << ",\"before_load_bytes\":" << before_load[i]
                << ",\"after_load_bytes\":" << after_load[i]
                << ",\"after_destroy_bytes\":" << after_destroy[i]
                << ",\"delta_bytes\":" << delta
                << ",\"freed_bytes\":" << freed
                << ",\"retained_bytes\":" << retained
                << ",\"retained_allowance_bytes\":" << allow
                << ",\"contexts_on_card\":" << nctx[i]
                << ",\"released_ok\":" << (released_ok ? "true" : "false") << '}';
    }
    vram_os << ']';

    const bool output_ok =
        nan_inf_count == 0 && positive_finite(rgb_rms) && positive_finite(rgb_std) && positive_finite(audio_rms) &&
        out_frames == 145 && out_h == 256 && out_w == 256 &&
        rgb_n == size_t{3} * 145 * 256 * 256 &&
        audio_sr == 48000 && audio_samples == 288480 && audio_n == static_cast<size_t>(2) * 288480;
    logs.add("live_e2e_output_finite_nonzero", output_ok,
             "\"rgb_rms\":" + finite_json(rgb_rms) + ",\"rgb_std\":" + finite_json(rgb_std) +
             ",\"audio_rms\":" + finite_json(audio_rms));
    logs.add("live_e2e_vram_released", all_vram_ok);
    logs.add("live_e2e_repeat_bitwise_equal", exact_bitwise && exact_sha_equal,
             "\"exact_bitwise\":" + std::string(exact_bitwise ? "true" : "false") +
             ",\"exact_sha256_equal\":" + (exact_sha_equal ? "true" : "false"));

    const bool compute_timings_ok =
        positive_finite(timings.text_encode_ms) && positive_finite(timings.dit_context_ms) &&
        positive_finite(timings.stage_a_ms) && positive_finite(timings.upscale_handoff_ms) &&
        positive_finite(timings.stage_b_ms) && positive_finite(timings.video_vae_ms) &&
        positive_finite(timings.audio_vae_ms) && positive_finite(timings.total_generate_ms);
    const bool load_timings_ok = positive_finite(text_load_s) && positive_finite(dit_load_s) && positive_finite(aux_load_s);
    const bool export_timing_ok = h.cli.no_media || positive_finite(timings.export_ms);
    logs.add("live_e2e_timings_positive_finite", compute_timings_ok && load_timings_ok && export_timing_ok);
    logs.add("live_e2e_plan_and_devices_ok",
             planned_bytes.size() == n_cards &&
             std::all_of(planned_bytes.begin(), planned_bytes.end(), [](uint64_t b) { return b > 0; }),
             "\"planned_vram_bytes\":" + u64_array_json(planned_bytes));

    const RssSample rss = rss_mon.finish();
    logs.add("vmhwm_within_2_5gib_cap", rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes);

    std::ostringstream hashes_os;
    hashes_os << "{\"pass1\":{\"rgb_frames\":\"" << p1_h_rgb << "\",\"audio_48k\":\"" << p1_h_aud
              << "\",\"video_latent_a\":\"" << p1_h_vla << "\",\"audio_latent_a\":\"" << p1_h_ala
              << "\",\"video_latent_b\":\"" << p1_h_vl << "\",\"audio_latent_b\":\"" << p1_h_al
              << "\"},\"pass2\":{\"rgb_frames\":\"" << p2_h_rgb << "\",\"audio_48k\":\"" << p2_h_aud
              << "\",\"video_latent_a\":\"" << p2_h_vla << "\",\"audio_latent_a\":\"" << p2_h_ala
              << "\",\"video_latent_b\":\"" << p2_h_vl << "\",\"audio_latent_b\":\"" << p2_h_al << "\"}}";

    const bool hwm_ok = rss.hwm_bytes > 0 && rss.hwm_bytes <= kHwmCapBytes;
    const bool overall = logs.all_ok() && exact_bitwise && exact_sha_equal && hwm_ok && nan_inf_count == 0 && all_vram_ok;

    std::string body = common_receipt_fields(overall, mode_name, h.device_indices, h.bdfs, nan_inf_count,
                                             exact_bitwise, exact_sha_equal, hashes_os.str(), rss, logs);
    body += ",\"device_index\":" + std::to_string(h.device_indices.front()) +
            ",\"pci_bdf\":" + json_escape(h.bdfs.front()) +
            ",\"text_load_s\":" + finite_json(timings.text_load_s) +
            ",\"dit_load_s\":" + finite_json(timings.dit_load_s) +
            ",\"aux_load_s\":" + finite_json(timings.aux_load_s) +
            ",\"text_encode_ms\":" + finite_json(timings.text_encode_ms) +
            ",\"dit_context_ms\":" + finite_json(timings.dit_context_ms) +
            ",\"stage_a_ms\":" + finite_json(timings.stage_a_ms) +
            ",\"upscale_handoff_ms\":" + finite_json(timings.upscale_handoff_ms) +
            ",\"stage_b_ms\":" + finite_json(timings.stage_b_ms) +
            ",\"video_vae_ms\":" + finite_json(timings.video_vae_ms) +
            ",\"audio_vae_ms\":" + finite_json(timings.audio_vae_ms) +
            ",\"audio_overlapped\":" + std::string(audio_overlapped ? "true" : "false") +
            ",\"audio_device_index\":" + std::to_string(h.device_indices[audio_idx]) +
            ",\"video_detail\":{\"upload_ms\":" + finite_json(timings.video_detail.upload_ms) +
                ",\"context_ms\":" + finite_json(timings.video_detail.context_ms) +
                ",\"diffusion_ms\":" + finite_json(timings.video_detail.diffusion_ms) +
                ",\"download_ms\":" + finite_json(timings.video_detail.download_ms) + '}' +
            ",\"audio_detail\":{\"decoder_ms\":" + finite_json(timings.audio_detail.decoder_ms) +
                ",\"vocoder_ms\":" + finite_json(timings.audio_detail.vocoder_ms) +
                ",\"bwe_ms\":" + finite_json(timings.audio_detail.bwe_ms) + '}' +
            ",\"total_generate_ms\":" + finite_json(timings.total_generate_ms) +
            ",\"export_ms\":" + finite_json(timings.export_ms) +
            ",\"video_output\":{\"shape\":[1,3," + std::to_string(out_frames) + ',' + std::to_string(out_h) + ',' +
                std::to_string(out_w) + "],\"rms\":" + finite_json(rgb_rms) + ",\"std\":" + finite_json(rgb_std) + '}' +
            ",\"audio_output\":{\"sample_rate\":" + std::to_string(audio_sr) + ",\"channels\":2,\"samples\":" +
                std::to_string(audio_samples) + ",\"rms\":" + finite_json(audio_rms) + '}' +
            ",\"per_card_vram\":" + vram_os.str() +
            ",\"planned_vram_bytes\":" + u64_array_json(planned_bytes) +
            ",\"placement_planned_bytes\":" + u64_array_json(planned_bytes) +
            ",\"context_counts\":" + u64_array_json(nctx) +
            ",\"media_exported\":" + std::string(h.cli.no_media ? "false" : "true") + "}\n";

    if (!h.cli.json_out.empty())
        write_json_atomic(h.cli.json_out, body, h.forbid_inputs);

    std::cout << "MODE2_RESULT ok=" << (overall ? 1 : 0)
              << " mode=" << mode_name
              << " text_load_s=" << text_load_s
              << " dit_load_s=" << dit_load_s
              << " aux_load_s=" << aux_load_s
              << " total_generate_ms=" << timings.total_generate_ms
              << " export_ms=" << timings.export_ms
              << " vmhwm_bytes=" << rss.hwm_bytes
              << " vram_released=" << (all_vram_ok ? 1 : 0)
              << " repeat_bitwise=" << (exact_bitwise ? 1 : 0)
              << " checks_pass=" << logs.pass_count
              << " checks_fail=" << logs.fail_count << std::endl;
    return overall ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    install_cancel_handlers();
    std::string json_out, mode_name = "unknown";
    std::vector<std::string> forbid_inputs;
    bool safe_to_write_failure = false;
    try {
        CliConfig cfg = parse_and_validate_cli(argc, argv);
        if (cfg.help) {
            std::cout << usage_text();
            return 0;
        }
        mode_name = mode_name_for(cfg.mode);
        json_out = cfg.json_out;
        forbid_inputs = {cfg.tokens_file, cfg.text_encoder, cfg.transformer, cfg.upscaler, cfg.video_vae, cfg.audio_vae};
        if (argc > 0 && argv[0] && argv[0][0] != '\0') forbid_inputs.emplace_back(argv[0]);
        if (!json_out.empty()) {
            for (const auto& f : forbid_inputs)
                if (!f.empty() && paths_alias(json_out, f))
                    throw CliError("--json must not alias an input or binary file: " + f);
        }
        if (cfg.mode != "synthetic" && !cfg.media_prefix.empty()) {
            const std::array<std::string, 5> media_outs = {
                cfg.media_prefix + ".rgb24", cfg.media_prefix + ".wav",
                cfg.media_prefix + "_f0.ppm", cfg.media_prefix + "_f72.ppm",
                cfg.media_prefix + "_f144.ppm",
            };
            for (const auto& m : media_outs) {
                for (const auto& f : forbid_inputs)
                    if (!f.empty() && paths_alias(m, f))
                        throw CliError("media output must not alias an input or binary file: " + f);
            }
            for (const auto& m : media_outs) forbid_inputs.push_back(m);
        }
        safe_to_write_failure = !json_out.empty();

        // Strict canonical lowercase PCI BDF gate on ALL requested devices BEFORE any context or factory.
        std::vector<sycl::device> gpus;
        try {
            gpus = enum_gpus();
        } catch (const std::exception& e) {
            throw BdfFail(std::string("SYCL GPU enumeration failed before context creation: ") + e.what());
        }
        if (gpus.empty()) throw BdfFail("no SYCL GPU devices found for PCI BDF gate");

        std::vector<sycl::device> selected;
        std::vector<int> device_indices;
        std::vector<std::string> actual_bdfs;
        if (cfg.mode == "synthetic") {
            if (cfg.device < 0 || cfg.device >= static_cast<int>(gpus.size()))
                throw BdfFail("device index out of range before allocation: " + std::to_string(cfg.device));
            const std::string actual = pci_bdf_of(gpus[static_cast<size_t>(cfg.device)]);
            if (actual.size() != 12 || actual != cfg.expect_bdf || !is_strict_canonical_bdf(actual))
                throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: device_index=" +
                              std::to_string(cfg.device) + " actual=" + actual + " expected=" + cfg.expect_bdf);
            selected.push_back(gpus[static_cast<size_t>(cfg.device)]);
            device_indices.push_back(cfg.device);
            actual_bdfs.push_back(actual);
        } else {
            for (size_t k = 0; k < cfg.devices.size(); ++k) {
                const int idx = cfg.devices[k];
                if (idx < 0 || idx >= static_cast<int>(gpus.size()))
                    throw BdfFail("device index out of range before allocation: " + std::to_string(idx));
                const std::string actual = pci_bdf_of(gpus[static_cast<size_t>(idx)]);
                if (actual.size() != 12 || actual != cfg.expect_bdifs[k] || !is_strict_canonical_bdf(actual))
                    throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: device_index=" +
                                  std::to_string(idx) + " actual=" + actual + " expected=" + cfg.expect_bdifs[k]);
                selected.push_back(gpus[static_cast<size_t>(idx)]);
                device_indices.push_back(idx);
                actual_bdfs.push_back(actual);
            }
        }

        RunContext h{std::move(selected), std::move(device_indices), std::move(actual_bdfs), cfg, forbid_inputs};
        return cfg.mode == "synthetic" ? run_mode1(h) : run_mode2(h);
    } catch (const CliError& e) {
        std::cerr << "test_ltx25_e2e_gpu CLI FAIL (exit 2): " << e.what() << '\n';
        return 2;
    } catch (const BdfFail& e) {
        std::cerr << "test_ltx25_e2e_gpu BDF FAIL (exit 3): " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_inputs, mode_name, e.what());
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "test_ltx25_e2e_gpu FAIL: " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, forbid_inputs, mode_name, e.what());
        return 1;
    } catch (...) {
        std::cerr << "test_ltx25_e2e_gpu FAIL: unknown non-std exception\n";
        if (safe_to_write_failure)
            write_failure_json_noexcept(json_out, forbid_inputs, mode_name, "unknown non-std exception");
        return 1;
    }
}
