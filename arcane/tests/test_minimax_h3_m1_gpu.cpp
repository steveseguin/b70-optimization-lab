// arcane/tests/test_minimax_h3_m1_gpu.cpp — Wave-59B decoupled Card-4 GPU gate for the MiniMax-H3 INT8 ConvRot TE.
//
// Links against libminimax_h3_te_tu.so for the TE runner and its launchers; compiles ZERO local SPMD kernels of its own
// (only BidirAttnKernel instantiations via vid::launch_bidir_attn, strictly < 30 kernels total). Zero environment reads
// and zero hardcoded host home-directory paths. PCI BDF is gated BEFORE any SYCL context or USM allocation.
//
// Build/link (with libminimax_h3_te_tu.so already built into build_dir):
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//     -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel \
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models \
//     arcane/tests/test_minimax_h3_m1_gpu.cpp -Lbuild_dir -lminimax_h3_te_tu -Wl,-rpath,build_dir -ldl \
//     -o build_dir/test_minimax_h3_m1_gpu
//
// Usage:
//   test_minimax_h3_m1_gpu --mode synthetic [--device 4 --expect-bdf 0000:a3:00.0] [--json out.json]
//   test_minimax_h3_m1_gpu --mode live-te --te model.safetensors [--device 4 --expect-bdf 0000:a3:00.0] [--json out.json]
// Exit codes (matching test_ltx25_e2e_gpu.cpp): 0 pass, 1 runtime/gate failure, 2 CLI error, 3 BDF gate failure.

#include "minimax_h3_te.hpp"
#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define H3_M1_TEST_HAS_L0 1
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

namespace te = b70::minimax_h3;
namespace ltx = b70::ltx25;
namespace vid = b70::kernels::video;

constexpr uint64_t kHwmCapBytes = uint64_t{2684354560};    // 2.5 GiB exact
constexpr uint64_t kVramReserveBytes = uint64_t{1} << 30;  // 1 GiB reserve for VRAM preflight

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
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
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

std::string sha256_bf16(const std::vector<uint16_t>& v) {
    return sha256_hex(v.data(), v.size() * sizeof(uint16_t));
}

uint64_t count_nan_inf_bf16(const std::vector<uint16_t>& v) {
    uint64_t n = 0;
    for (uint16_t u : v)
        if ((u & 0x7F80u) == 0x7F80u) ++n;
    return n;
}

double rel_l2_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(vid::bf16_to_f32(a[i]));
        const double y = static_cast<double>(vid::bf16_to_f32(b[i]));
        num += (x - y) * (x - y);
        den += x * x;
    }
    if (!std::isfinite(num) || !std::isfinite(den)) return std::numeric_limits<double>::infinity();
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// ---------------------------------------------------------------------------
// Host VmHWM monitor (fail closed on unreadable /proc/self/status)
// ---------------------------------------------------------------------------
uint64_t read_vmhwm_bytes() {
    std::ifstream in("/proc/self/status");
    if (!in.is_open()) throw std::runtime_error("cannot open /proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line.c_str() + 6, "%llu", &kb) == 1 && kb > 0) return static_cast<uint64_t>(kb) * 1024ULL;
        }
    }
    throw std::runtime_error("VmHWM missing from /proc/self/status");
}

class RssMonitor {
public:
    RssMonitor() : start_(read_vmhwm_bytes()) {
        peak_.store(start_, std::memory_order_relaxed);
        th_ = std::thread([this] {
            while (!stop_.load(std::memory_order_relaxed)) {
                try {
                    const uint64_t v = read_vmhwm_bytes();
                    uint64_t prev = peak_.load(std::memory_order_relaxed);
                    while (v > prev && !peak_.compare_exchange_weak(prev, v, std::memory_order_relaxed)) {}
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

    uint64_t finish() {
        stop_and_join();
        require(!failed_.load(std::memory_order_relaxed), "VmHWM monitor failed");
        return std::max(peak_.load(), read_vmhwm_bytes());
    }

private:
    void stop_and_join() noexcept {
        stop_.store(true, std::memory_order_relaxed);
        if (th_.joinable()) th_.join();
    }
    uint64_t start_;
    std::thread th_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> failed_{false};
    std::atomic<uint64_t> peak_{0};
};

// ---------------------------------------------------------------------------
// Level-Zero PCI BDF query + strict lowercase canonical check (before ANY context)
// ---------------------------------------------------------------------------
std::string pci_bdf_of(const sycl::device& dev) {
#if H3_M1_TEST_HAS_L0
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return {};
        void* h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen("libze_loader.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) return {};
        using Fn = ze_result_t(ZE_APICALL*)(ze_device_handle_t, ze_pci_ext_properties_t*);
        Fn fn = reinterpret_cast<Fn>(dlsym(h, "zeDevicePciGetPropertiesExt"));
        std::string out;
        if (fn) {
            ze_pci_ext_properties_t props{};
            props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
            props.pNext = nullptr;
            const auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
            if (fn(ze_dev, &props) == ZE_RESULT_SUCCESS) {
                const auto& a = props.address;
                if (a.domain <= 0xffff && a.bus <= 0xff && a.device <= 0x1f && a.function <= 7) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", unsigned(a.domain), unsigned(a.bus),
                                  unsigned(a.device), unsigned(a.function));
                    out = buf;
                }
            }
        }
        dlclose(h);
        return out;
    } catch (...) {
        return {};
    }
#else
    (void)dev;
    return {};
#endif
}

bool is_strict_canonical_bdf(const std::string& s) {
    if (s.size() != 12 || s[4] != ':' || s[7] != ':' || s[10] != '.') return false;
    auto hex_lc = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); };
    for (size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{6}, size_t{8}, size_t{9}})
        if (!hex_lc(s[i])) return false;
    if (s[11] < '0' || s[11] > '7') return false;
    const unsigned dev = unsigned(s[8] <= '9' ? s[8] - '0' : s[8] - 'a' + 10) * 16u +
                         unsigned(s[9] <= '9' ? s[9] - '0' : s[9] - 'a' + 10);
    return dev <= 0x1fu;
}

std::vector<sycl::device> enum_gpus() {
    const auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> l0;
    for (const auto& d : all)
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) l0.push_back(d);
    return l0.empty() ? all : l0;
}

uint64_t free_vram_or_throw(const sycl::device& d, const char* where) {
    try {
        if (d.has(sycl::aspect::ext_intel_free_memory))
            return static_cast<uint64_t>(d.get_info<sycl::ext::intel::info::device::free_memory>());
    } catch (...) {
    }
    throw std::runtime_error(std::string("free VRAM telemetry unavailable at ") + where);
}

// ---------------------------------------------------------------------------
// JSON helpers and atomic writer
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
            }
        }
    }
    out += '"';
    return out;
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os.precision(12);
    os << v;
    return os.str();
}

bool is_safetensors_path(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.size() >= 12 && lower.compare(lower.size() - 12, 12, ".safetensors") == 0;
}

bool paths_alias(const std::string& a, const std::string& b) {
    try {
        std::error_code ec_eq;
        if (std::filesystem::equivalent(a, b, ec_eq) && !ec_eq) return true;
        std::error_code ea, eb;
        auto ca = std::filesystem::weakly_canonical(std::filesystem::path(a), ea);
        auto cb = std::filesystem::weakly_canonical(std::filesystem::path(b), eb);
        if (ea) { ea.clear(); ca = std::filesystem::absolute(a, ea).lexically_normal(); }
        if (eb) { eb.clear(); cb = std::filesystem::absolute(b, eb).lexically_normal(); }
        return !ea && !eb && ca == cb;
    } catch (...) {
        return a == b;
    }
}

void write_json_atomic(const std::string& path, const std::string& text,
                       const std::vector<std::string>& forbid = {}) {
    require(!path.empty() && !is_safetensors_path(path), "invalid output JSON path");
    struct stat st {};
    if (::lstat(path.c_str(), &st) == 0) require(S_ISREG(st.st_mode), "output JSON exists and is not regular");
    for (const auto& f : forbid)
        if (!f.empty()) require(!paths_alias(path, f), "output JSON aliases an input file");
    const std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = ::mkstemp(buf.data());
    require(fd >= 0, "mkstemp failed for output JSON");
    size_t off = 0;
    while (off < text.size()) {
        const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
    const bool wrote_all = off == text.size();
    const int close_rc = ::close(fd);
    fd = -1;
    if (wrote_all && close_rc == 0 && ::rename(buf.data(), path.c_str()) == 0) return;
    ::unlink(buf.data());
    throw std::runtime_error("failed to write output JSON atomically");
}

struct CheckItem {
    std::string name;
    bool ok;
    std::string extra;
};

struct CheckLog {
    std::vector<CheckItem> items;
    void add(const std::string& name, bool ok, const std::string& extra = "") {
        items.push_back({name, ok, extra});
        std::cout << (ok ? "  PASS  " : "  FAIL  ") << name;
        if (!extra.empty()) std::cout << "  (" << extra << ")";
        std::cout << '\n';
    }
    bool all_ok() const {
        for (const auto& it : items)
            if (!it.ok) return false;
        return true;
    }
    size_t pass_count() const {
        size_t n = 0;
        for (const auto& it : items) n += it.ok ? 1 : 0;
        return n;
    }
    std::string to_json() const {
        std::string out = "[";
        for (size_t i = 0; i < items.size(); ++i) {
            if (i) out += ',';
            out += "{\"name\":" + json_escape(items[i].name) + ",\"ok\":" + (items[i].ok ? "true" : "false") +
                   (items[i].extra.empty() ? "" : "," + items[i].extra) + "}";
        }
        return out + "]";
    }
};

struct RunMetrics {
    double te_rel_l2 = 0.0;
    double vram_freed_pct = 0.0;
    uint64_t nan_inf = 0;
    uint64_t vmhwm_bytes = 0;
    uint64_t vram_before_enc = 0, vram_min_loaded = 0, vram_after_unload = 0;
    bool repeat_sha_ok = false;
    std::string sha1, sha2;
};

// ---------------------------------------------------------------------------
// Deterministic PRNG + synthetic TE safetensors writer (pread-only loader input)
// ---------------------------------------------------------------------------
struct Prng {
    uint64_t s;
    explicit Prng(uint64_t seed) : s(seed ? seed : 1) {}
    uint32_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return static_cast<uint32_t>((s * 2685821657736338717ULL) >> 32);
    }
    float unit() { return (static_cast<float>(next() >> 8) * (1.0f / 16777216.0f)) * 2.0f - 1.0f; }
    uint16_t bf16(float scale = 0.5f) { return vid::f32_to_bf16(unit() * scale); }
};

std::string write_synthetic_te_safetensors(const te::minimax_h3_te_config& cfg,
                                          const te::minimax_h3_te_weights& w) {
    char dir_tmpl[] = "/tmp/minimax-h3-m1-XXXXXX";
    char* dir = ::mkdtemp(dir_tmpl);
    require(dir != nullptr, "mkdtemp failed for synthetic TE checkpoint");
    const std::string path = std::string(dir) + "/te.safetensors";

    struct Rec {
        std::string name, dtype;
        std::vector<int64_t> shape;
        const void* data;
        size_t bytes;
    };
    std::vector<Rec> recs;
    auto put = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape, const void* data,
                   size_t bytes) {
        recs.push_back({name, dtype, std::move(shape), data, bytes});
    };
    put("model.embed_tokens.weight", "BF16", {cfg.vocab, cfg.hidden}, w.embed_tokens.data(),
        w.embed_tokens.size() * sizeof(uint16_t));
    const auto shapes = te::detail::te_linear_shapes(cfg);
    const char* lin_names[7] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    const std::string quant_meta = "{\"format\":\"int8_tensorwise\",\"convrot\":true,\"convrot_groupsize\":256}";
    for (int li = 0; li < cfg.layers; ++li) {
        const te::TeLayerWeights& lw = w.layers[static_cast<size_t>(li)];
        const std::string p = "model.layers." + std::to_string(li) + ".";
        put(p + "input_layernorm.weight", "BF16", {cfg.hidden}, lw.input_layernorm.data(),
            lw.input_layernorm.size() * sizeof(uint16_t));
        put(p + "post_attention_layernorm.weight", "BF16", {cfg.hidden}, lw.post_attention_layernorm.data(),
            lw.post_attention_layernorm.size() * sizeof(uint16_t));
        put(p + "self_attn.q_norm.weight", "BF16", {cfg.head_dim}, lw.q_norm.data(), lw.q_norm.size() * sizeof(uint16_t));
        put(p + "self_attn.k_norm.weight", "BF16", {cfg.head_dim}, lw.k_norm.data(), lw.k_norm.size() * sizeof(uint16_t));
        const te::TeInt8Linear* lins[7] = {&lw.q_proj, &lw.k_proj, &lw.v_proj, &lw.o_proj,
                                           &lw.gate_proj, &lw.up_proj, &lw.down_proj};
        for (int k = 0; k < 7; ++k) {
            const std::string base = p + lin_names[k];
            const int n = shapes[static_cast<size_t>(k)].n, kk = shapes[static_cast<size_t>(k)].k;
            put(base + ".weight", "I8", {n, kk}, lins[k]->weight.data(), lins[k]->weight.size());
            put(base + ".weight_scale", "F32", {n, 1}, lins[k]->scale.data(), lins[k]->scale.size() * sizeof(float));
            put(base + ".comfy_quant", "U8", {static_cast<int64_t>(quant_meta.size())}, quant_meta.data(),
                quant_meta.size());
        }
    }

    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
        if (i) hdr += ',';
        const uint64_t end = off + recs[i].bytes;
        std::ostringstream ent;
        ent << json_escape(recs[i].name) << ":{\"dtype\":\"" << recs[i].dtype << "\",\"shape\":[";
        for (size_t d = 0; d < recs[i].shape.size(); ++d) {
            if (d) ent << ',';
            ent << recs[i].shape[d];
        }
        ent << "],\"data_offsets\":[" << off << ',' << end << "]}";
        hdr += ent.str();
        off = end;
    }
    hdr += '}';
    while (hdr.size() % 8 != 0) hdr.push_back(' ');

    std::string hlen_le(8, '\0');
    for (int i = 0; i < 8; ++i) hlen_le[static_cast<size_t>(i)] = static_cast<char>((hdr.size() >> (8 * i)) & 0xFFu);

    FILE* f = std::fopen(path.c_str(), "wb");
    require(f != nullptr, "cannot create synthetic TE checkpoint");
    bool ok = std::fwrite(hlen_le.data(), 1, hlen_le.size(), f) == hlen_le.size();
    ok = ok && std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    for (const auto& r : recs)
        ok = ok && std::fwrite(r.data, 1, r.bytes, f) == r.bytes;
    const bool closed = std::fclose(f) == 0;
    require(ok && closed, "writing synthetic TE checkpoint failed");
    return path;
}

void remove_synthetic_checkpoint(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(path).parent_path(), ec);
}

template <class T>
using DevAlloc = ltx::DevAlloc<T>;

void copy_to_dev(sycl::queue& q, const void* src, size_t bytes, void* dst) {
    q.memcpy(dst, src, bytes).wait_and_throw();
}

void copy_from_dev(sycl::queue& q, std::vector<uint16_t>& dst, const void* src) {
    q.memcpy(dst.data(), src, dst.size() * sizeof(uint16_t)).wait_and_throw();
}

std::vector<uint16_t> cpu_causal_gqa_ref(const std::vector<uint16_t>& qv, const std::vector<uint16_t>& k,
                                         const std::vector<uint16_t>& v, int tokens, int heads, int kv_heads) {
    const int hd = 128, group = heads / kv_heads;
    const float scale = 1.0f / std::sqrt(128.0f);
    std::vector<uint16_t> out(static_cast<size_t>(tokens) * heads * hd);
    std::vector<float> sc(static_cast<size_t>(tokens));
    for (int m = 0; m < tokens; ++m)
        for (int h = 0; h < heads; ++h) {
            const uint16_t* qh = qv.data() + (static_cast<size_t>(m) * heads + h) * hd;
            const int kvh = h / group;
            float top = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= m; ++j) {
                const uint16_t* kh = k.data() + (static_cast<size_t>(j) * kv_heads + kvh) * hd;
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += vid::bf16_to_f32(qh[d]) * vid::bf16_to_f32(kh[d]);
                sc[static_cast<size_t>(j)] = dot * scale;
                top = std::max(top, sc[static_cast<size_t>(j)]);
            }
            float sum = 0.0f;
            for (int j = 0; j <= m; ++j) {
                sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - top);
                sum += sc[static_cast<size_t>(j)];
            }
            for (int d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int j = 0; j <= m; ++j) {
                    const uint16_t* vh = v.data() + (static_cast<size_t>(j) * kv_heads + kvh) * hd;
                    acc += (sc[static_cast<size_t>(j)] / sum) * vid::bf16_to_f32(vh[d]);
                }
                out[(static_cast<size_t>(m) * heads + h) * hd + static_cast<size_t>(d)] = vid::f32_to_bf16(acc);
            }
        }
    return out;
}

void run_synthetic(const sycl::device& dev, const std::string& actual_bdf, uint64_t seed, RunMetrics& m,
                   CheckLog& logs) {
    RssMonitor rss_mon;
    const uint64_t drain_fail_base = ltx::g_ltx25_drain_or_free_failures.load();

    {
        auto latch = std::make_shared<ltx::AsyncErrorLatch>();
        sycl::queue q = te::make_minimax_h3_te_queue(dev, latch);
        require(q.is_in_order(), "TE queue must be in-order");
        require(q.get_device() == dev && q.get_context().get_devices().size() == 1,
                "queue context must contain only the selected Card");
        require(pci_bdf_of(q.get_device()) == actual_bdf, "device BDF changed inside context");

        // 1. FWHT-4 (odd row count, 2 blocks of 256 per row)
        {
            constexpr int rows = 17, cols = 512;
            Prng rng(seed + 1);
            std::vector<uint16_t> in(static_cast<size_t>(rows) * cols), hcpu(in.size());
            for (auto& u : in) u = rng.bf16(1.0f);
            te::fwht4_256_bf16_cpu(in.data(), hcpu.data(), in.size());
            DevAlloc<uint16_t> dx(q, in.size()), dy(q, in.size());
            copy_to_dev(q, in.data(), in.size() * 2, dx.get());
            te::launch_minimax_h3_fwht4(q, dx.get(), dy.get(), rows, cols);
            std::vector<uint16_t> hg(in.size());
            copy_from_dev(q, hg, dy.get());
            const double rl2 = rel_l2_bf16(hg, hcpu);
            logs.add("fwht4_gpu_vs_cpu", rl2 < 1e-4 && count_nan_inf_bf16(hg) == 0, "\"rel_l2\":" + json_num(rl2));
        }

        // 2. DequantI8 (non-multiple-of-64 rows*cols tail)
        {
            constexpr int rows = 33, cols = 384;
            Prng rng(seed + 2);
            std::vector<int8_t> qw(static_cast<size_t>(rows) * cols);
            std::vector<float> scale(rows);
            for (auto& w : qw) w = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
            for (float& s : scale) s = 0.001f + 0.01f * std::fabs(rng.unit());
            const auto hcpu = te::te_dequant_i8_cpu(qw.data(), scale.data(), rows, cols);
            DevAlloc<int8_t> dw(q, qw.size());
            DevAlloc<float> ds(q, scale.size());
            DevAlloc<uint16_t> dy(q, hcpu.size());
            copy_to_dev(q, qw.data(), qw.size(), dw.get());
            copy_to_dev(q, scale.data(), scale.size() * sizeof(float), ds.get());
            te::launch_minimax_h3_dequant_i8(q, dw.get(), ds.get(), dy.get(), rows, cols);
            std::vector<uint16_t> hg(hcpu.size());
            copy_from_dev(q, hg, dy.get());
            const double rl2 = rel_l2_bf16(hg, hcpu);
            logs.add("dequant_i8_gpu_vs_cpu", rl2 < 1e-6 && count_nan_inf_bf16(hg) == 0, "\"rel_l2\":" + json_num(rl2));
        }

        // 3. CausalGqaAttn128 (odd M, GQA 8/2)
        {
            constexpr int tokens = 19, heads = 8, kv_heads = 2, hd = 128;
            Prng rng(seed + 3);
            std::vector<uint16_t> qh(static_cast<size_t>(tokens) * heads * hd),
                kh(static_cast<size_t>(tokens) * kv_heads * hd),
                vh(static_cast<size_t>(tokens) * kv_heads * hd);
            for (auto& u : qh) u = rng.bf16(0.8f);
            for (auto& u : kh) u = rng.bf16(0.8f);
            for (auto& u : vh) u = rng.bf16(0.8f);
            const auto hcpu = cpu_causal_gqa_ref(qh, kh, vh, tokens, heads, kv_heads);
            DevAlloc<uint16_t> dq(q, qh.size()), dk(q, kh.size()), dv(q, vh.size()), dout(q, qh.size());
            copy_to_dev(q, qh.data(), qh.size() * 2, dq.get());
            copy_to_dev(q, kh.data(), kh.size() * 2, dk.get());
            copy_to_dev(q, vh.data(), vh.size() * 2, dv.get());
            te::launch_minimax_h3_causal_gqa_attn(q, dq.get(), dk.get(), dv.get(), dout.get(), tokens, heads, kv_heads);
            std::vector<uint16_t> hg(qh.size());
            copy_from_dev(q, hg, dout.get());
            const double rl2 = rel_l2_bf16(hg, hcpu);
            logs.add("causal_gqa_attn128_gpu_vs_cpu", rl2 < 0.005 && count_nan_inf_bf16(hg) == 0,
                     "\"rel_l2\":" + json_num(rl2));
        }

        // 4. TeSwiGluMul (non-multiple-of-64 tail)
        {
            const size_t total = static_cast<size_t>(37) * 512 + 13;
            Prng rng(seed + 4);
            std::vector<uint16_t> gh(total), uh(total), hcpu(total);
            for (size_t i = 0; i < total; ++i) {
                gh[i] = rng.bf16(2.0f);
                uh[i] = rng.bf16(2.0f);
                const float g = vid::bf16_to_f32(gh[i]), u = vid::bf16_to_f32(uh[i]);
                hcpu[i] = vid::f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
            }
            DevAlloc<uint16_t> dg(q, total), du(q, total), dout(q, total);
            copy_to_dev(q, gh.data(), total * 2, dg.get());
            copy_to_dev(q, uh.data(), total * 2, du.get());
            te::launch_minimax_h3_swiglu(q, dg.get(), du.get(), dout.get(), total);
            std::vector<uint16_t> hg(total);
            copy_from_dev(q, hg, dout.get());
            const double rl2 = rel_l2_bf16(hg, hcpu);
            logs.add("te_swiglu_mul_gpu_vs_cpu", rl2 < 0.001 && count_nan_inf_bf16(hg) == 0,
                     "\"rel_l2\":" + json_num(rl2));
        }

        // 5. Odd-M BidirAttn exposed by xe2_video_ops.hpp: M_q = 51 and M_q = 131 (with non-multiple M_k too).
        for (const auto& pair : std::array<std::pair<int, int>, 3>{{{51, 131}, {131, 131}, {131, 51}}}) {
            const int mq = pair.first, mk = pair.second;
            constexpr int heads = 4, hd = 128;
            Prng rng(seed + static_cast<uint64_t>(mq * 1000 + mk));
            std::vector<uint16_t> qh(static_cast<size_t>(mq) * heads * hd),
                kh(static_cast<size_t>(mk) * heads * hd),
                vh(static_cast<size_t>(mk) * heads * hd), hcpu(static_cast<size_t>(mq) * heads * hd);
            for (auto& u : qh) u = rng.bf16(0.6f);
            for (auto& u : kh) u = rng.bf16(0.6f);
            for (auto& u : vh) u = rng.bf16(0.6f);
            vid::cpu_bidir_attn(qh.data(), kh.data(), vh.data(), nullptr, hcpu.data(), mq, mk, heads, hd);
            DevAlloc<uint16_t> dq(q, qh.size()), dk(q, kh.size()), dv(q, vh.size()), dout(q, hcpu.size());
            copy_to_dev(q, qh.data(), qh.size() * 2, dq.get());
            copy_to_dev(q, kh.data(), kh.size() * 2, dk.get());
            copy_to_dev(q, vh.data(), vh.size() * 2, dv.get());
            vid::launch_bidir_attn(q, dq.get(), dk.get(), dv.get(), nullptr, dout.get(), mq, mk, heads, hd)
                .wait_and_throw();
            std::vector<uint16_t> hg(hcpu.size());
            copy_from_dev(q, hg, dout.get());
            const double rl2 = rel_l2_bf16(hg, hcpu);
            logs.add("bidir_attn_odd_m_q_" + std::to_string(mq) + "_k_" + std::to_string(mk),
                     rl2 < 0.005 && count_nan_inf_bf16(hg) == 0,
                     "\"M_q\":" + std::to_string(mq) + ",\"M_k\":" + std::to_string(mk) +
                         ",\"rel_l2\":" + json_num(rl2));
        }

        // 6. Full 2-layer INT8 ConvRot TE via MiniMaxH3TextEncoder on a synthetic pread checkpoint.
        te::minimax_h3_te_config cfg;
        cfg.layers = 2;
        cfg.hidden = 512;
        cfg.heads = 4;
        cfg.kv_heads = 2;
        cfg.head_dim = 128;
        cfg.ffn = 1024;
        cfg.vocab = 1024;
        te::validate_minimax_h3_te_config(cfg);
        const auto w = te::make_synthetic_minimax_h3_te_weights(cfg, seed);
        const std::string ckpt = write_synthetic_te_safetensors(cfg, w);
        struct CkptGuard {
            std::string p;
            ~CkptGuard() { remove_synthetic_checkpoint(p); }
        } ckpt_guard{ckpt};

        std::vector<uint16_t> pass1, pass2, hcpu;
        {
            ltx::SingleSafetensorsFile st(ckpt);
            const auto w_pread = te::load_minimax_h3_te_cpu_weights(st, cfg);
            const bool same_w = w_pread.embed_tokens == w.embed_tokens && w_pread.layers.size() == w.layers.size() &&
                                w_pread.layers[0].q_proj.weight == w.layers[0].q_proj.weight &&
                                w_pread.layers[1].down_proj.scale == w.layers[1].down_proj.scale;
            logs.add("te_pread_cpu_weight_loader_exact", same_w);

            constexpr int tokens = 37;    // odd token count
            std::vector<int64_t> ids(tokens);
            for (int t = 0; t < tokens; ++t) ids[static_cast<size_t>(t)] = (t * 137 + 29) % cfg.vocab;
            hcpu = te::run_minimax_h3_te_cpu_ref(cfg, w, ids.data(), tokens);

            m.vram_before_enc = free_vram_or_throw(dev, "before MiniMaxH3TextEncoder");
            {
                te::MiniMaxH3TextEncoder enc(q, st, cfg, 64, kVramReserveBytes, latch);
                require(enc.loaded(), "synthetic TE encoder failed to load");
                pass1 = enc.forward(ids);
                pass2 = enc.forward(ids);
                m.vram_min_loaded = free_vram_or_throw(dev, "synthetic TE loaded/running");
                enc.unload();
                q.wait_and_throw();
            }
            latch->throw_if_failed("synthetic TE complete");
        }

        const uint64_t nan1 = count_nan_inf_bf16(pass1), nan2 = count_nan_inf_bf16(pass2);
        m.nan_inf = nan1 + nan2;
        m.sha1 = sha256_bf16(pass1);
        m.sha2 = sha256_bf16(pass2);
        m.repeat_sha_ok = !pass1.empty() && pass1 == pass2 && m.sha1 == m.sha2;
        m.te_rel_l2 = rel_l2_bf16(hcpu, pass2);
        // 2-layer BF16 XMX DPAS (14 GEMMs) vs FP32-accum CPU ref uses the manifest's multi-layer 0.01 BOUNDED tolerance.
        logs.add("te_2layer_gpu_vs_cpu_rel_l2_lt_0_01", m.te_rel_l2 < 0.01 && pass2.size() == hcpu.size(),
                 "\"rel_l2\":" + json_num(m.te_rel_l2));
        logs.add("te_2pass_exact_repeat_sha256", m.repeat_sha_ok);
        logs.add("synthetic_te_nan_inf_zero", m.nan_inf == 0 && count_nan_inf_bf16(hcpu) == 0);
        require(pci_bdf_of(dev) == actual_bdf, "device BDF changed after synthetic run");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // Sample after SYCL context teardown so L0's cached ~180 MiB pool does not mask freeing ~8 MiB synthetic weights.
    m.vram_after_unload = free_vram_or_throw(dev, "synthetic after context teardown");
    m.vmhwm_bytes = rss_mon.finish();
    const uint64_t spent = (m.vram_before_enc > m.vram_min_loaded && m.vram_min_loaded > 0)
                               ? m.vram_before_enc - m.vram_min_loaded
                               : 0;
    m.vram_freed_pct = spent > 0 && m.vram_after_unload >= m.vram_min_loaded
                           ? 100.0 * static_cast<double>(m.vram_after_unload - m.vram_min_loaded) /
                                 static_cast<double>(spent)
                           : 0.0;
    logs.add("synthetic_vram_freed_gt_95pct", m.vram_freed_pct > 95.0,
             "\"vram_freed_pct\":" + json_num(m.vram_freed_pct));
    logs.add("synthetic_vmhwm_le_2_5gib", m.vmhwm_bytes > 0 && m.vmhwm_bytes <= kHwmCapBytes,
             "\"vmhwm_bytes\":" + std::to_string(m.vmhwm_bytes));
    logs.add("synthetic_no_drain_or_free_failures",
             ltx::g_ltx25_drain_or_free_failures.load() == drain_fail_base);
}

void run_live_te(const sycl::device& dev, const std::string& actual_bdf, const std::string& te_path, int tokens,
                 RunMetrics& m, CheckLog& logs) {
    require(tokens >= 1 && tokens <= 4096, "live-te token count out of range");
    RssMonitor rss_mon;
    const uint64_t drain_fail_base = ltx::g_ltx25_drain_or_free_failures.load();
    uint64_t planned_bytes = 0;
    std::vector<uint16_t> pass1, pass2;

    {
        auto latch = std::make_shared<ltx::AsyncErrorLatch>();
        sycl::queue q = te::make_minimax_h3_te_queue(dev, latch);
        require(q.is_in_order() && q.get_context().get_devices().size() == 1, "live-te context must be single-card");
        {
            ltx::SingleSafetensorsFile st(te_path);
            te::minimax_h3_te_config cfg{};    // 50 layers, 5120 hidden, 64/8 heads, HD=128, FFN 25600
            m.vram_before_enc = free_vram_or_throw(dev, "live-te before load");
            {
                te::MiniMaxH3TextEncoder enc(q, st, cfg, std::max(tokens, 64), kVramReserveBytes, latch);
                require(enc.loaded(), "live-te encoder failed to load");
                planned_bytes = enc.planned_vram_bytes();
                std::vector<int64_t> ids(static_cast<size_t>(tokens));
                for (int t = 0; t < tokens; ++t) ids[static_cast<size_t>(t)] = (t * 131 + 17) % cfg.vocab;
                pass1 = enc.forward(ids);
                pass2 = enc.forward(ids);
                m.vram_min_loaded = free_vram_or_throw(dev, "live-te loaded/running");
                enc.unload();
                q.wait_and_throw();
            }
            m.vram_after_unload = free_vram_or_throw(dev, "live-te after unload");
            latch->throw_if_failed("live-te complete");
        }
        require(pci_bdf_of(q.get_device()) == actual_bdf, "device BDF changed during live-te run");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    m.vram_freed_pct = (m.vram_before_enc > m.vram_min_loaded && m.vram_min_loaded > 0 &&
                        m.vram_after_unload >= m.vram_min_loaded)
                           ? 100.0 * static_cast<double>(m.vram_after_unload - m.vram_min_loaded) /
                                 static_cast<double>(m.vram_before_enc - m.vram_min_loaded)
                           : 0.0;
    m.vmhwm_bytes = rss_mon.finish();
    m.nan_inf = count_nan_inf_bf16(pass1) + count_nan_inf_bf16(pass2);
    m.sha1 = sha256_bf16(pass1);
    m.sha2 = sha256_bf16(pass2);
    m.repeat_sha_ok = !pass1.empty() && pass1 == pass2 && m.sha1 == m.sha2;
    const size_t expected_elems = static_cast<size_t>(tokens) * 5120;

    logs.add("live_te_50layer_output_shape",
             pass1.size() == expected_elems && pass2.size() == expected_elems && planned_bytes > (uint64_t{24} << 30),
             "\"planned_vram_bytes\":" + std::to_string(planned_bytes) + ",\"elements\":" +
                 std::to_string(pass2.size()));
    logs.add("live_te_2pass_exact_repeat_sha256", m.repeat_sha_ok);
    logs.add("live_te_nan_inf_zero", m.nan_inf == 0, "\"nan_inf_count\":" + std::to_string(m.nan_inf));
    logs.add("live_te_vmhwm_le_2_5gib", m.vmhwm_bytes > 0 && m.vmhwm_bytes <= kHwmCapBytes,
             "\"vmhwm_bytes\":" + std::to_string(m.vmhwm_bytes));
    logs.add("live_te_vram_freed_gt_98pct", m.vram_freed_pct > 98.0,
             "\"vram_freed_pct\":" + json_num(m.vram_freed_pct));
    logs.add("live_te_no_drain_or_free_failures",
             ltx::g_ltx25_drain_or_free_failures.load() == drain_fail_base);
}

// ---------------------------------------------------------------------------
// CLI and fail-closed BDF gate (matching test_ltx25_e2e_gpu.cpp conventions)
// ---------------------------------------------------------------------------
struct CliConfig {
    bool help = false;
    std::string mode;
    int device = 4;
    std::string expect_bdf;
    std::string te_path, json_out;
    int tokens = 128;
    uint64_t seed = 42;
    bool has_expect_bdf = false;
};

long long parse_i64_strict(const std::string& s, const char* flag) {
    if (s.empty()) throw CliError(std::string("empty value for ") + flag);
    long long v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v, 10);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size())
        throw CliError(std::string("invalid integer for ") + flag + ": " + s);
    return v;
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
            const long long v = parse_i64_strict(next("--device"), "--device");
            if (v < 0 || v > std::numeric_limits<int>::max()) throw CliError("--device out of range");
            cfg.device = static_cast<int>(v);
        } else if (a == "--expect-bdf") {
            once(a);
            cfg.expect_bdf = next("--expect-bdf");
            cfg.has_expect_bdf = true;
        } else if (a == "--te") {
            once(a);
            cfg.te_path = next("--te");
        } else if (a == "--json") {
            once(a);
            cfg.json_out = next("--json");
        } else if (a == "--tokens") {
            once(a);
            const long long v = parse_i64_strict(next("--tokens"), "--tokens");
            if (v < 1 || v > 4096) throw CliError("--tokens out of range [1, 4096]");
            cfg.tokens = static_cast<int>(v);
        } else if (a == "--seed") {
            once(a);
            const long long v = parse_i64_strict(next("--seed"), "--seed");
            if (v < 0) throw CliError("--seed must be non-negative");
            cfg.seed = static_cast<uint64_t>(v);
        } else {
            throw CliError("unknown argument: " + a);
        }
    }
    if (cfg.help) return cfg;

    if (cfg.mode != "synthetic" && cfg.mode != "live-te")
        throw CliError("--mode must be one of synthetic, live-te");
    if (cfg.mode == "live-te" && cfg.te_path.empty())
        throw CliError("live-te mode requires non-empty --te");
    if (cfg.mode == "synthetic" && !cfg.te_path.empty())
        throw CliError("--te is only accepted with --mode live-te");

    if (cfg.has_expect_bdf && !is_strict_canonical_bdf(cfg.expect_bdf))
        throw BdfFail("--expect-bdf is not strict lowercase canonical dddd:bb:dd.f form: " + cfg.expect_bdf);

    if (seen.count("--json")) {
        if (cfg.json_out.empty() || cfg.json_out.back() == '/' || is_safetensors_path(cfg.json_out))
            throw CliError("--json must be a non-empty non-.safetensors file path");
        for (const auto& in : {cfg.te_path, std::string(argv[0])})
            if (!in.empty() && paths_alias(cfg.json_out, in))
                throw CliError("--json must not alias an input or binary file: " + in);
    }
    return cfg;
}

std::string usage_text() {
    return "Usage\n"
           "  test_minimax_h3_m1_gpu --mode synthetic [--device 4 --expect-bdf 0000:a3:00.0] [--json out.json] [--seed N]\n"
           "  test_minimax_h3_m1_gpu --mode live-te --te FILE [--device 4 --expect-bdf 0000:a3:00.0] [--tokens N] "
           "[--json out.json]\n";
}

std::string build_receipt_json(bool ok, const CliConfig& cfg, const std::string& actual_bdf,
                               const RunMetrics& m, const CheckLog& logs) {
    std::ostringstream os;
    const size_t fails = logs.items.size() - logs.pass_count();
    os << "{\"mode\":" << json_escape(cfg.mode)
       << ",\"device\":" << cfg.device
       << ",\"devices\":[" << cfg.device << "]"
       << ",\"bdf\":" << json_escape(actual_bdf)
       << ",\"bdfs\":[" << json_escape(actual_bdf) << "]"
       << ",\"ok\":" << (ok ? "true" : "false")
       << ",\"pass\":" << (ok ? "true" : "false")
       << ",\"nan_inf\":" << m.nan_inf
       << ",\"nan_inf_count\":" << m.nan_inf
       << ",\"rel_l2\":" << (cfg.mode == "synthetic" ? json_num(m.te_rel_l2) : "null")
       << ",\"exact_repeat_sha256_equal\":" << (m.repeat_sha_ok ? "true" : "false")
       << ",\"repeat_sha256_equal\":" << (m.repeat_sha_ok ? "true" : "false")
       << ",\"repeat_sha256_passes\":{\"pass1\":" << json_escape(m.sha1) << ",\"pass2\":"
       << json_escape(m.sha2) << "}"
       << ",\"repeat_sha256\":\"" << m.sha2 << "\""
       << ",\"vram_freed_pct\":" << json_num(m.vram_freed_pct)
       << ",\"vram_before_encoder_bytes\":" << m.vram_before_enc
       << ",\"vram_min_loaded_bytes\":" << m.vram_min_loaded
       << ",\"vram_after_unload_bytes\":" << m.vram_after_unload
       << ",\"vmhwm_bytes\":" << m.vmhwm_bytes
       << ",\"vmhwm_cap_bytes\":" << kHwmCapBytes
       << ",\"vmhwm_cap_ok\":" << (m.vmhwm_bytes > 0 && m.vmhwm_bytes <= kHwmCapBytes ? "true" : "false")
       << ",\"local_spmd_kernels\":0"
       << ",\"checks_pass\":" << logs.pass_count()
       << ",\"checks_fail\":" << fails
       << ",\"checks\":" << logs.to_json() << '}';
    return os.str();
}

void write_failure_json_noexcept(const std::string& path, const std::vector<std::string>& forbid,
                                 const std::string& mode, const std::string& msg) noexcept {
    try {
        if (path.empty() || is_safetensors_path(path)) return;
        write_json_atomic(path, "{\"mode\":" + json_escape(mode) +
                                    ",\"ok\":false,\"pass\":false,\"error\":" + json_escape(msg) + "}\n",
                          forbid);
    } catch (...) {
    }
}

} // namespace

int main(int argc, char** argv) {
    CliConfig cfg;
    std::string mode_name = "unknown";
    bool safe_to_write_failure = false;
    std::vector<std::string> forbid_inputs;
    try {
        cfg = parse_and_validate_cli(argc, argv);
        if (cfg.help) {
            std::cout << usage_text();
            return 0;
        }
        mode_name = cfg.mode;
        forbid_inputs = {cfg.te_path, argv[0] ? argv[0] : ""};
        safe_to_write_failure = !cfg.json_out.empty();

        // Strict canonical lowercase PCI BDF gate BEFORE any context, factory or USM allocation.
        std::vector<sycl::device> gpus;
        try {
            gpus = enum_gpus();
        } catch (const std::exception& e) {
            throw BdfFail(std::string("SYCL GPU enumeration failed before context creation: ") + e.what());
        }
        if (gpus.empty()) throw BdfFail("no SYCL GPU devices found for PCI BDF gate");
        if (cfg.device < 0 || cfg.device >= static_cast<int>(gpus.size()))
            throw BdfFail("device index out of range before allocation: " + std::to_string(cfg.device));
        const sycl::device dev = gpus[static_cast<size_t>(cfg.device)];
        const std::string actual = pci_bdf_of(dev);
        if (!is_strict_canonical_bdf(actual))
            throw BdfFail("selected device has no strict canonical lowercase PCI BDF before allocation");
        if (cfg.has_expect_bdf && actual != cfg.expect_bdf)
            throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: device_index=" +
                          std::to_string(cfg.device) + " actual=" + actual + " expected=" + cfg.expect_bdf);

        RunMetrics m;
        CheckLog logs;
        if (cfg.mode == "synthetic")
            run_synthetic(dev, actual, cfg.seed, m, logs);
        else
            run_live_te(dev, actual, cfg.te_path, cfg.tokens, m, logs);

        const bool overall = logs.all_ok();
        const std::string receipt = build_receipt_json(overall, cfg, actual, m, logs) + "\n";
        if (!cfg.json_out.empty()) write_json_atomic(cfg.json_out, receipt, forbid_inputs);
        std::cout << "MINIMAX_H3_M1_GPU " << (overall ? "PASS" : "FAIL") << " mode=" << cfg.mode
                  << " checks=" << logs.pass_count() << "/" << logs.items.size()
                  << " repeat_sha256_equal=" << (m.repeat_sha_ok ? 1 : 0)
                  << " vram_freed_pct=" << json_num(m.vram_freed_pct)
                  << " vmhwm_bytes=" << m.vmhwm_bytes << std::endl;
        return overall ? 0 : 1;
    } catch (const CliError& e) {
        std::cerr << "test_minimax_h3_m1_gpu CLI FAIL (exit 2): " << e.what() << '\n';
        return 2;
    } catch (const BdfFail& e) {
        std::cerr << "test_minimax_h3_m1_gpu BDF FAIL (exit 3): " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(cfg.json_out, forbid_inputs, mode_name, e.what());
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "test_minimax_h3_m1_gpu FAIL: " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(cfg.json_out, forbid_inputs, mode_name, e.what());
        return 1;
    } catch (...) {
        std::cerr << "test_minimax_h3_m1_gpu FAIL: unknown non-std exception\n";
        if (safe_to_write_failure)
            write_failure_json_noexcept(cfg.json_out, forbid_inputs, mode_name, "unknown non-std exception");
        return 1;
    }
}
