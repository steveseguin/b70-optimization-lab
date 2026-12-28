// Pilot #2 G2 GPU gate + ABBA microbenchmark for xetile16_v0 MXFP4 on NemoChonk-Nano-95B-A7B (Wave-NC3 Track B).
// Compiled with B70_NEMOCHONK_XETILE16_ONLY (17 kernels: 15 explicit + 2 sycl::handler::fill<uint32_t>, < 30 cap): raw ExpertUp/Down + xetile16 kernels + 3 test-local
// nd_range<1> kernels (flush, L2 touch, naive row pack). All 7 abba-ci buckets are GPU-vs-GPU device-event_ms with A/A
// calibration run BEFORE candidate ABBA and --aa-samples sidecars; CPU pack_cpu vs GPU kept in cross_domain_cpu_vs_gpu.
// Includes ONLY standard headers + <sycl/sycl.hpp> + xetile16_v0.hpp + nemochonk_ops.hpp (no xe2_gemv.hpp / device.hpp).
// Layout registry stays "experimental" until live G2 and >=2 consumers (Pilot #2 G3) pass.
//
// Build & run (from repo root; decoupled single-TU build, NEVER via build.sh):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra -Wno-overriding-option \
//     -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
//     -Iarcane/include -Iarcane/src \
//     arcane/tests/test_nemochonk_mxfp4_xetile16_gpu.cpp -o /tmp/test_nemochonk_mxfp4_xetile16_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 55 /tmp/test_nemochonk_mxfp4_xetile16_gpu \
//     --card 0 --json-out /tmp/pilot2_g2_abba.json
//
// Flags: --card N (default 0), --skip-bench (correctness/G2 only), --json-out PATH, --bench-iters N (default 16).
// Track A contract (arcane/src/models/nemochonk_ops.hpp, namespace b70::nemochonk):
//   launch_pack_xetile16_mxfp4(q, raw_src, dst_tiles, N, K) -> sycl::event
//   launch_expert_up_xetile16(q, packed_base, jobs, groups, n_groups, x, h, hidden, ff, M) -> sycl::event
//   launch_expert_down_xetile16(q, packed_base, jobs, groups, n_groups, h, y, ff, hidden, M) -> sycl::event
//   launch_experts(q, stage, jobs, n_jobs, x, h, y) -> void (current 7-arg Wave-NC1 raw baseline launcher)
//   launch_pack_experts_xetile16(q, stage, packed_base, slots, n) -> sycl::event (stage expert i -> cache slot slots[i])
// Packed expert layout for slot s in packed_base: [Up tiles: kUpDwords][Down tiles: kDownDwords] at offset
// s * kExpertDwords (mirrors raw stage layout [Up kUpBytes][Down kDownBytes] at offset s * kExpertBytes).

#include "kernels/registry/xetile16_v0.hpp"
#define B70_NEMOCHONK_XETILE16_ONLY 1
#include "models/nemochonk_ops.hpp"
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xt = b70::kernels::registry::xetile16_v0;
namespace nc = b70::nemochonk;

static_assert(xt::kGgmlMxfp4 == 39, "MXFP4 ggml id must be 39");
static_assert(xt::tile_dw(xt::kGgmlMxfp4) == 544, "MXFP4 16x256 tile must be 544 dwords");

namespace {

constexpr int kPoolSlots = 16;                       // expert slots in the resident pool
constexpr size_t kFlushBytes = 64u * 1024u * 1024u;  // 64 MiB cold-DRAM flush
constexpr float kSentinel = 3.38953139e38f;          // 0x7f7f0000: finite sentinel for untouched-extent checks

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// High-entropy xoshiro256** PRNG (splitmix64-seeded).
struct Xoshiro {
    uint64_t s[4];
    explicit Xoshiro(uint64_t seed) {
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(seed);
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        const uint64_t r = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }
    float uni11() { return (static_cast<float>(next() >> 40) / 8388608.0f) - 1.0f; }  // [-1, 1)
};

void fill_det(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(splitmix64(st) & 0xffu);
}

// Compact FIPS 180-4 SHA-256 (same construction as test_xetile16_v0_registry_cpu.cpp).
std::string sha256_hex(const uint8_t* data, size_t len) {
    static constexpr uint32_t k[64] = {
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
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    const size_t pad_len = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> msg(pad_len, 0);
    if (len) std::memcpy(msg.data(), data, len);
    msg[len] = 0x80u;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) msg[pad_len - 1 - i] = static_cast<uint8_t>(bits >> (i * 8));
    for (size_t off = 0; off < pad_len; off += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(msg[off + i * 4]) << 24) | (uint32_t(msg[off + i * 4 + 1]) << 16) |
                   (uint32_t(msg[off + i * 4 + 2]) << 8) | uint32_t(msg[off + i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    std::string out;
    out.reserve(64);
    char tmp[9];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(tmp, sizeof(tmp), "%08x", h[i]);
        out.append(tmp, 8);
    }
    return out;
}

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            o.push_back('\\');
            o.push_back(static_cast<char>(c));
        } else if (c < 0x20u) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", unsigned(c));
            o += b;
        } else {
            o.push_back(static_cast<char>(c));
        }
    }
    return o;
}

// Nonthrowing queue-drain RAII guard. Declared in scopes that also hold raw USM pointers or lambdas;
// DevBuf additionally drains nonthrowingly in its own destructor before sycl::free so a submission
// exception unwinding a scope can never free in-flight USM.
struct QueueDrainGuard {
    sycl::queue q;
    explicit QueueDrainGuard(sycl::queue& q_) : q(q_) {}
    QueueDrainGuard(const QueueDrainGuard&) = delete;
    QueueDrainGuard& operator=(const QueueDrainGuard&) = delete;
    ~QueueDrainGuard() noexcept {
        try { q.wait_and_throw(); } catch (...) {}
    }
};

template <typename T>
struct DevBuf {
    sycl::queue q;
    T* ptr = nullptr;
    size_t n = 0;
    DevBuf(sycl::queue& q_, size_t n_) : q(q_), n(n_) {
        ptr = sycl::malloc_device<T>(n, q);
        if (!ptr) throw std::runtime_error("sycl::malloc_device failed");
    }
    ~DevBuf() noexcept {
        if (ptr) {
            try { q.wait_and_throw(); } catch (...) {}
            sycl::free(ptr, q);
        }
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    T* get() { return ptr; }
    size_t size() const { return n; }
    void upload(const T* src, size_t count) {
        if (count > n) throw std::runtime_error("DevBuf::upload overflow");
        q.memcpy(ptr, src, count * sizeof(T)).wait_and_throw();
    }
    void upload(const std::vector<T>& v) { upload(v.data(), v.size()); }
    std::vector<T> download(size_t count) {
        if (count > n) throw std::runtime_error("DevBuf::download overflow");
        std::vector<T> out(count);
        q.memcpy(out.data(), ptr, count * sizeof(T)).wait_and_throw();
        return out;
    }
    void fill_value(T value) {
        std::vector<T> tmp(n, value);
        upload(tmp.data(), n);
    }
};

// Cached CPU reference per (slot, x_row): x[row] is identical across all M because x rows come from x_master.
struct RefCache {
    const uint8_t* raw_pool;
    struct Entry {
        std::vector<float> h;  // clamped_relu2(mxfp4_row_dot(up_row, x, kLatent/32))
        std::vector<float> y;  // mxfp4_row_dot(down_row, h, kExpertFF/32)
    };
    std::map<std::pair<int, int>, Entry> map;
    explicit RefCache(const uint8_t* raw_pool_) : raw_pool(raw_pool_) {}

    const Entry& get(int slot, int x_row, const float* x_row_ptr) {
        const auto key = std::make_pair(slot, x_row);
        const auto it = map.find(key);
        if (it != map.end()) return it->second;
        Entry e;
        e.h.resize(static_cast<size_t>(nc::kExpertFF));
        e.y.resize(static_cast<size_t>(nc::kLatent));
        const uint8_t* up = raw_pool + static_cast<size_t>(slot) * nc::kExpertBytes;
        const uint8_t* down = up + nc::kUpBytes;
        for (int i = 0; i < nc::kExpertFF; ++i) {
            const uint8_t* row = up + static_cast<size_t>(i) * nc::kUpRowBytes;
            e.h[static_cast<size_t>(i)] =
                nc::clamped_relu2(nc::mxfp4_row_dot(row, x_row_ptr, nc::kLatent / 32));
        }
        for (int i = 0; i < nc::kLatent; ++i) {
            const uint8_t* row = down + static_cast<size_t>(i) * nc::kDownRowBytes;
            e.y[static_cast<size_t>(i)] =
                nc::mxfp4_row_dot(row, e.h.data(), nc::kExpertFF / 32);
        }
        auto res = map.emplace(key, std::move(e));
        return res.first->second;
    }
};

// Edge E8M0 scales on fixed block columns:
//   edge_scales=true : b%16==0 -> 0xFF (2^127, isolated tests only with 2^-20-scaled activations),
//                     b%16==1 -> e=0 (subnormal 2^-128), b%16==2 -> e=1 (subnormal 2^-127), else e in [122, 134].
//   edge_scales=false: chained-safe scales (no e=0xFF; b%16==1 -> e=0, b%16==2 -> e=1, else e in [124, 132]).
// Chained-safe scales keep every Up dot, clamped_relu2 intermediate h and chained Down output y strictly finite:
// with e=0xFF in Down weights, h from clamped_relu2 (O(1..256), not 2^-20-scaled) overflowed to Inf (5120 * 2^127).
void fill_mxfp4_matrix(std::vector<uint8_t>& raw, size_t byte_off, int rows, int cols, uint64_t seed,
                       bool edge_scales = true) {
    Xoshiro rng(seed);
    const int nblocks = cols / 32;
    uint8_t* p = raw.data() + byte_off;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            uint8_t e;
            if (edge_scales) {
                if (b % 16 == 0) e = 0xFFu;
                else if (b % 16 == 1) e = 0u;
                else if (b % 16 == 2) e = 1u;
                else e = static_cast<uint8_t>(122 + (rng.next() % 13));
            } else {
                if (b % 16 == 1) e = 0u;
                else if (b % 16 == 2) e = 1u;
                else e = static_cast<uint8_t>(124 + (rng.next() % 9));
            }
            uint8_t* blk = p + (static_cast<size_t>(r) * nblocks + b) * nc::kMxfp4Block;
            blk[0] = e;
            for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>(rng.next() & 0xFFu);
        }
    }
}

// High-entropy activations with -0.0f, +0.0f, FP32 subnormals, and 2^-20 scaling on b%16==0 (e=0xFF) blocks so
// (lo + hi) * 2^127 stays finite on every output row (e=0xFF lives at b%16==0 for every row).
void fill_activations(std::vector<float>& v, int rows, int cols, uint64_t seed) {
    Xoshiro rng(seed);
    v.resize(static_cast<size_t>(rows) * cols);
    const int nblocks = cols / 32;
    const float tiny = std::ldexp(1.0f, -20);
    for (int r = 0; r < rows; ++r) {
        float* row = v.data() + static_cast<size_t>(r) * cols;
        for (int b = 0; b < nblocks; ++b) {
            const float s = (b % 16 == 0) ? tiny : 1.0f;
            for (int j = 0; j < 32; ++j) row[b * 32 + j] = rng.uni11() * 2.0f * s;
        }
        for (int b = 0; b < nblocks; ++b) {
            if (b % 16 == 0) {
                row[b * 32 + 3] = -0.0f;
                continue;
            }
            row[b * 32 + 0] = -0.0f;
            row[b * 32 + 1] = 0.0f;
            row[b * 32 + 2] = std::numeric_limits<float>::denorm_min();
            row[b * 32 + 3] = -std::numeric_limits<float>::denorm_min();
        }
    }
}

std::vector<int32_t> unique_out_perm(int n_jobs) {
    size_t step = 3;  // start at coprime >= 3 so step is never 1
    while (std::gcd(step, static_cast<size_t>(n_jobs)) != 1) ++step;
    const size_t shift = n_jobs > 1 ? static_cast<size_t>(n_jobs / 2) : 0;
    std::vector<int32_t> perm(static_cast<size_t>(n_jobs));
    bool identity = true;
    for (int j = 0; j < n_jobs; ++j) {
        const int32_t v = static_cast<int32_t>(
            (static_cast<size_t>(j) * step + shift) % static_cast<size_t>(n_jobs));
        perm[static_cast<size_t>(j)] = v;
        if (v != j) identity = false;
    }
    if (n_jobs > 1) {
        check(!identity, "out permutation != identity (rows actually move)");
        if (identity) throw std::runtime_error("unique_out_perm produced identity permutation");
    }
    return perm;
}

bool bitwise_eq_float(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool all_finite_floats(const std::vector<float>& v) {
    for (float f : v) {
        if (!std::isfinite(f)) return false;
    }
    return true;
}

// Device kernel execution time from SYCL profiling event (ns -> ms); queue must have enable_profiling.
double event_ms(sycl::event ev) {
    ev.wait_and_throw();
    const uint64_t t0 = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t t1 = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (t1 > t0 ? static_cast<double>(t1 - t0) : 1.0) * 1e-6;
}

void fill_u32_gpu(sycl::queue& q, uint32_t* p, size_t n, uint32_t value) {
    q.fill<uint32_t>(p, value, n).wait_and_throw();
}

double now_ms() {
    const auto t = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(t).count();
}

struct BucketSamples {
    std::vector<double> native_ms;
    std::vector<double> candidate_ms;
};

// Paired fresh-order ABBA (native -> candidate -> candidate -> native) per block.
BucketSamples run_abba_pairs(int iters, bool warm_l2_x, const std::function<double()>& run_native,
                             const std::function<double()>& run_cand, const std::function<void()>& flush,
                             const std::function<void()>& touch_x) {
    BucketSamples s;
    s.native_ms.reserve(static_cast<size_t>(iters));
    s.candidate_ms.reserve(static_cast<size_t>(iters));
    auto measure = [&](const std::function<double()>& fn) {
        flush();
        if (warm_l2_x) touch_x();
        const double ms = fn();
        return ms > 0.0 ? ms : 1e-4;
    };
    for (int i = 0; i < iters; ++i) {
        const double a1 = measure(run_native);
        const double b1 = measure(run_cand);
        const double b2 = measure(run_cand);
        const double a2 = measure(run_native);
        s.native_ms.push_back(0.5 * (a1 + a2));
        s.candidate_ms.push_back(0.5 * (b1 + b2));
    }
    return s;
}

std::string doubles_json(const std::vector<double>& v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6) << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ", ";
        os << v[i];
    }
    os << "]";
    return os.str();
}

std::string doubles_csv(const std::vector<double>& v) {
    std::ostringstream os;
    os << std::setprecision(9);
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << v[i];
    }
    return os.str();
}

double mean_of(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double geom_ratio(const BucketSamples& s) {
    if (s.native_ms.empty() || s.native_ms.size() != s.candidate_ms.size()) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < s.native_ms.size(); ++i) {
        if (s.candidate_ms[i] > 0.0 && s.native_ms[i] > 0.0)
            sum += std::log(s.native_ms[i] / s.candidate_ms[i]);
    }
    return std::exp(sum / static_cast<double>(s.native_ms.size()));
}

struct ModeSamples {
    BucketSamples cold_dram;
    BucketSamples warm_l2_x;
};

std::string samples_json(const BucketSamples& s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6)
       << "{\"n\": " << s.native_ms.size()
       << ", \"native_ms\": " << doubles_json(s.native_ms)
       << ", \"candidate_ms\": " << doubles_json(s.candidate_ms)
       << ", \"native_mean_ms\": " << mean_of(s.native_ms)
       << ", \"candidate_mean_ms\": " << mean_of(s.candidate_ms)
       << ", \"geom_mean_speedup\": " << geom_ratio(s)
       << "}";
    return os.str();
}

struct BucketResult {
    std::string name;
    std::string native_label;
    std::string candidate_label;
    std::string timing_basis = "gpu_device_event_ms";
    bool cpu_vs_gpu = false;
    ModeSamples samples;
    bool has_cross_domain = false;      // mxfp4_pack_gpu CPU pack_cpu vs GPU diagnostic only
    ModeSamples cross_domain;
};

struct AaResult {
    std::string name;
    BucketSamples cold_dram;
    BucketSamples warm_l2_x;
};

// Single named nd_range<1> kernel used both for d_flush init warmup and every L2/DRAM flush (1 kernel total).
struct FlushL2DramKernel {
    uint32_t* flush;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) flush[i] = flush[i] * 1664525u + 1013904223u;
    }
};

void flush_l2_dram(sycl::queue& q, uint32_t* flush_ptr, size_t flush_dw) {
    const size_t items = ((flush_dw + 255u) / 256u) * 256u;
    q.parallel_for(sycl::nd_range<1>(items, 256u), FlushL2DramKernel{flush_ptr, flush_dw}).wait_and_throw();
}

// Named nd_range<1> L2 touch kernel (1 kernel total).
struct TouchXL2Kernel {
    const float* src;
    float* dst;
    size_t n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < n) dst[i] = src[i] * 1.0001f + 0.25f;
    }
};

void touch_x_l2(sycl::queue& q, const float* x_src, float* x_dst, size_t x_elems) {
    const size_t items = ((x_elems + 255u) / 256u) * 256u;
    q.parallel_for(sycl::nd_range<1>(items, 256u), TouchXL2Kernel{x_src, x_dst, x_elems}).wait_and_throw();
}

// Naive row-wise MXFP4 pack baseline: 1 work-item per output row, exact byte-level mirror of xt::pack_cpu for
// MXFP4 (16x256 tile: dst tile dword (d*16 + lane) = src row dword d, d in 0..33, 136 B per row per 256 cols).
struct NaiveRowPackMxfp4GpuKernel {
    const uint8_t* raw;
    uint32_t* dst;
    int N;
    size_t tiles_per_band;
    void operator()(sycl::nd_item<1> it) const {
        const size_t r = it.get_global_id(0);
        if (r >= static_cast<size_t>(N)) return;
        const size_t band = r / 16u, lane = r % 16u;
        const uint8_t* srow = raw + r * tiles_per_band * nc::kTileRowBytes;
        uint32_t* dbase = dst + band * tiles_per_band * nc::kTileDwords + lane;
        for (size_t col = 0; col < tiles_per_band; ++col) {
            const uint8_t* s = srow + col * nc::kTileRowBytes;
            uint32_t* out = dbase + col * nc::kTileDwords;
            for (size_t d = 0; d < nc::kTileRowBytes / 4; ++d) {
                uint32_t w;
                std::memcpy(&w, s + d * 4u, sizeof(w));
                out[d * 16u] = w;
            }
        }
    }
};

sycl::event launch_naive_row_pack_mxfp4(sycl::queue& q, const uint8_t* raw, uint32_t* dst, int N, int K) {
    const size_t items = ((static_cast<size_t>(N) + 63u) / 64u) * 64u;
    return q.parallel_for(sycl::nd_range<1>(items, 64u),
                          NaiveRowPackMxfp4GpuKernel{raw, dst, N, static_cast<size_t>(K / xt::kTileCols)});
}

struct ExpertPool {
    std::vector<uint8_t> raw;            // [slot][Up kUpBytes | Down kDownBytes]
    std::vector<uint32_t> cpu_packed;    // [slot][Up kUpDwords | Down kDownDwords]
    DevBuf<uint8_t> d_raw;
    DevBuf<uint32_t> d_packed;
    DevBuf<uint32_t> d_pack_dst;

    ExpertPool(sycl::queue& q, const uint8_t* host_raw, const uint32_t* host_packed)
        : raw(host_raw, host_raw + size_t(kPoolSlots) * nc::kExpertBytes),
          cpu_packed(host_packed, host_packed + size_t(kPoolSlots) * nc::kExpertDwords),
          d_raw(q, raw.size()),
          d_packed(q, cpu_packed.size()),
          d_pack_dst(q, nc::kUpDwords) {
        d_raw.upload(raw);
        d_packed.upload(cpu_packed);
    }
};

void run_golden_pack_tests(sycl::queue& q) {
    QueueDrainGuard drain(q);
    struct GoldenVec {
        int N, K;
        size_t bytes;
        const char* sha;
    };
    // Exact entries from arcane/include/kernels/registry/packed_bytes_v0_sha256.json:
    // keys "nemochonk_MXFP4_16x256" and "nemochonk_MXFP4_32x512" (fill_det seed matches registry CPU test).
    static constexpr GoldenVec kGoldenMxfp4[2] = {
        {16, 256, 2176, "08a6e441f1b5289442b028adfa656484b1d24c84ab4b14efdb84572cecd6b669"},
        {32, 512, 8704, "0e266c0cadf7e957d6d0b446ea62006bd3e33e2672a2e90ae6f5d36b88b44f8c"},
    };
    for (const auto& g : kGoldenMxfp4) {
        std::vector<uint8_t> raw(g.bytes);
        fill_det(raw, 0x20261227ULL ^ (static_cast<uint64_t>(xt::kGgmlMxfp4) << 16) ^
                          static_cast<uint64_t>(g.N * 1000 + g.K));
        std::vector<uint8_t> cpu_packed = raw;
        check(xt::pack_cpu(xt::kGgmlMxfp4, cpu_packed.data(), g.N, g.K), "golden pack_cpu ok");
        const std::string cpu_sha = sha256_hex(cpu_packed.data(), cpu_packed.size());
        check(cpu_sha == g.sha, "pack_cpu SHA-256 matches committed MXFP4 golden");

        DevBuf<uint8_t> d_src(q, raw.size());
        DevBuf<uint32_t> d_dst(q, g.bytes / 4);
        d_src.upload(raw);
        d_dst.fill_value(0xDEADBEEFu);
        sycl::event ev = nc::launch_pack_xetile16_mxfp4(q, d_src.get(), d_dst.get(), g.N, g.K);
        ev.wait_and_throw();
        std::vector<uint32_t> got_dw = d_dst.download(g.bytes / 4);
        std::vector<uint8_t> got_bytes(g.bytes);
        std::memcpy(got_bytes.data(), got_dw.data(), g.bytes);
        check(std::memcmp(got_bytes.data(), cpu_packed.data(), g.bytes) == 0,
              "launch_pack_xetile16_mxfp4 memcmp == pack_cpu");
        const std::string gpu_sha = sha256_hex(got_bytes.data(), got_bytes.size());
        check(gpu_sha == g.sha, "launch_pack_xetile16_mxfp4 SHA-256 matches committed MXFP4 golden");

        DevBuf<uint32_t> d_naive(q, g.bytes / 4);
        d_naive.fill_value(0xDEADBEEFu);
        launch_naive_row_pack_mxfp4(q, d_src.get(), d_naive.get(), g.N, g.K).wait_and_throw();
        const std::vector<uint32_t> naive_dw = d_naive.download(g.bytes / 4);
        check(std::memcmp(naive_dw.data(), cpu_packed.data(), g.bytes) == 0,
              "NaiveRowPackMxfp4GpuKernel memcmp == pack_cpu");
    }
}

void run_correctness(sycl::queue& q, ExpertPool& pool, const std::vector<uint8_t>& host_raw) {
    QueueDrainGuard drain(q);
    const int hidden = nc::kLatent;     // 768
    const int ff = nc::kExpertFF;       // 4096

    // Master activation matrix so x[row] is identical for every M (makes RefCache key (slot, row) exact).
    std::vector<float> x_master;
    fill_activations(x_master, 64, hidden, 0x20261228ABCDEF01ULL);

    RefCache cache(host_raw.data());
    const int m_values[] = {1, 2, 3, 4, 8, 9, 64};

    for (int M : m_values) {
        std::vector<float> x(static_cast<size_t>(M) * hidden);
        std::memcpy(x.data(), x_master.data(), x.size() * sizeof(float));
        DevBuf<float> d_x(q, x.size());
        d_x.upload(x);

        struct Cfg {
            std::vector<int> counts;
            std::vector<int> slots;
        };
        const Cfg cfgs[3] = {
            {{1}, {3}},
            {{1, 2, 3, 4, 5, 6, 7, 8}, {0, 5, 9, 12, 2, 15, 6, 9}},
            {{8, 3, 7, 2, 5, 4}, {11, 3, 7, 0, 14, 3}},
        };

        for (int ci = 0; ci < 3; ++ci) {
            const Cfg& cfg = cfgs[ci];
            const int n_groups = static_cast<int>(cfg.counts.size());
            std::vector<nc::ExpertGroup> groups;
            std::vector<nc::ExpertJob> jobs;
            int job_start = 0;
            for (int g = 0; g < n_groups; ++g) {
                nc::ExpertGroup eg{};
                eg.slot = cfg.slots[static_cast<size_t>(g)];
                eg.job_start = job_start;
                eg.count = cfg.counts[static_cast<size_t>(g)];
                groups.push_back(eg);
                job_start += eg.count;
            }
            const int n_jobs = job_start;
            const auto out_perm = unique_out_perm(n_jobs);
            jobs.resize(static_cast<size_t>(n_jobs));
            for (size_t g = 0; g < groups.size(); ++g) {
                const int start = groups[g].job_start;
                for (int k = 0; k < groups[g].count; ++k) {
                    const int j = start + k;
                    nc::ExpertJob& ej = jobs[static_cast<size_t>(j)];
                    ej.row = (j + 2 * static_cast<int>(g)) % M;
                    ej.slot = groups[g].slot;
                    ej.out = out_perm[static_cast<size_t>(j)];
                }
            }

            DevBuf<nc::ExpertJob> d_jobs(q, jobs.size());
            DevBuf<nc::ExpertGroup> d_groups(q, groups.size());
            d_jobs.upload(jobs);
            d_groups.upload(groups);

            const size_t h_elems = static_cast<size_t>(n_jobs + 16) * static_cast<size_t>(ff);
            const size_t y_elems = static_cast<size_t>(n_jobs + 16) * static_cast<size_t>(hidden);
            std::vector<float> h_expect(h_elems, kSentinel), y_chain_expect(y_elems, kSentinel);
            std::vector<uint32_t> out_seen(static_cast<size_t>(n_jobs), 0);
            bool out_unique = true;
            for (int j = 0; j < n_jobs; ++j) {
                const nc::ExpertJob& ej = jobs[static_cast<size_t>(j)];
                if (ej.out < 0 || ej.out >= n_jobs || out_seen[static_cast<size_t>(ej.out)]++) out_unique = false;
                const RefCache::Entry& e = cache.get(ej.slot, ej.row, x.data() + static_cast<size_t>(ej.row) * hidden);
                std::memcpy(h_expect.data() + static_cast<size_t>(j) * ff, e.h.data(),
                            static_cast<size_t>(ff) * sizeof(float));
                std::memcpy(y_chain_expect.data() + static_cast<size_t>(ej.out) * hidden, e.y.data(),
                            static_cast<size_t>(hidden) * sizeof(float));
            }
            check(out_unique, "out permutation unique");

            const std::string tag = " M=" + std::to_string(M) + " cfg=" + std::to_string(ci) +
                                    " n_jobs=" + std::to_string(n_jobs) + " n_groups=" + std::to_string(n_groups);

            // 1) ExpertUp xetile16 vs clamped_relu2(mxfp4_row_dot(...)) (bitwise memcmp).
            DevBuf<float> d_h(q, h_elems);
            d_h.fill_value(kSentinel);
            sycl::event ev_up = nc::launch_expert_up_xetile16(
                q, pool.d_packed.get(), d_jobs.get(), d_groups.get(), n_groups, d_x.get(), d_h.get(), hidden, ff, M);
            ev_up.wait_and_throw();
            const std::vector<float> got_h = d_h.download(h_elems);
            check(all_finite_floats(h_expect) && all_finite_floats(got_h) &&
                      bitwise_eq_float(got_h, h_expect),
                  "xetile16 ExpertUp finite h + bitwise ref" + tag);

            // 2) Chained ExpertDown xetile16 on GPU h vs reference chain (bitwise memcmp, strictly finite).
            DevBuf<float> d_y(q, y_elems);
            d_y.fill_value(kSentinel);
            sycl::event ev_dn = nc::launch_expert_down_xetile16(
                q, pool.d_packed.get(), d_jobs.get(), d_groups.get(), n_groups, d_h.get(), d_y.get(), ff, hidden, M);
            ev_dn.wait_and_throw();
            const std::vector<float> got_y = d_y.download(y_elems);
            check(all_finite_floats(got_h) && all_finite_floats(h_expect) &&
                      all_finite_floats(y_chain_expect) && all_finite_floats(got_y) &&
                      bitwise_eq_float(got_y, y_chain_expect),
                  "xetile16 ExpertDown chained finite h/y + bitwise ref" + tag);

            // 3) Standalone ExpertDown xetile16 on explicit edge h (with -0.0f in every job's first element).
            std::vector<float> h_edge;
            fill_activations(h_edge, n_jobs + 16, ff, 0x5EED0000ULL ^ static_cast<uint64_t>(M * 131 + ci));
            std::vector<float> y_edge_expect(y_elems, kSentinel);
            for (int j = 0; j < n_jobs; ++j) {
                float* hj = h_edge.data() + static_cast<size_t>(j) * ff;
                hj[0] = -0.0f;
                hj[1] = -0.0f;
                hj[32] = std::numeric_limits<float>::denorm_min();
                const uint8_t* down_base = host_raw.data() +
                    static_cast<size_t>(jobs[static_cast<size_t>(j)].slot) * nc::kExpertBytes + nc::kUpBytes;
                float* ydst = y_edge_expect.data() +
                    static_cast<size_t>(jobs[static_cast<size_t>(j)].out) * hidden;
                for (int i = 0; i < hidden; ++i) {
                    const uint8_t* drow = down_base + static_cast<size_t>(i) * nc::kDownRowBytes;
                    ydst[i] = nc::mxfp4_row_dot(drow, hj, ff / 32);
                }
            }
            DevBuf<float> d_h_edge(q, h_edge.size()), d_y_edge(q, y_elems);
            d_h_edge.upload(h_edge);
            d_y_edge.fill_value(kSentinel);
            sycl::event ev_dn2 = nc::launch_expert_down_xetile16(
                q, pool.d_packed.get(), d_jobs.get(), d_groups.get(), n_groups, d_h_edge.get(), d_y_edge.get(),
                ff, hidden, M);
            ev_dn2.wait_and_throw();
            const std::vector<float> got_y_edge = d_y_edge.download(y_elems);
            check(all_finite_floats(y_edge_expect) && all_finite_floats(got_y_edge) &&
                      bitwise_eq_float(got_y_edge, y_edge_expect),
                  "xetile16 ExpertDown standalone edge-h finite y + bitwise ref" + tag);

            // 4) Wave-NC1 raw baseline launch_experts sanity (7-arg current signature) on cfg 1 only (ci == 1).
            if (ci == 1) {
                DevBuf<float> d_h_raw(q, h_elems), d_y_raw(q, y_elems);
                d_h_raw.fill_value(kSentinel);
                d_y_raw.fill_value(kSentinel);
                nc::launch_experts(q, pool.d_raw.get(), d_jobs.get(), n_jobs, d_x.get(), d_h_raw.get(), d_y_raw.get());
                q.wait_and_throw();
                const std::vector<float> got_h_raw = d_h_raw.download(h_elems);
                const std::vector<float> got_y_raw = d_y_raw.download(y_elems);
                check(all_finite_floats(got_h_raw) && bitwise_eq_float(got_h_raw, h_expect),
                      "NC1 launch_experts Up matches ref (index sanity)" + tag);
                check(all_finite_floats(got_y_raw) && bitwise_eq_float(got_y_raw, y_chain_expect),
                      "NC1 launch_experts Down matches ref (index sanity)" + tag);
            }
        }
    }
}

// Isolated E8M0 edge-scale test (e=0, 1, 0xFF in Up and Down matrices) using 2^-20-scaled activations on
// b%16==0 blocks so (lo+hi)*2^127 never overflows; every reference and GPU output is asserted std::isfinite.
void run_edge_scale_tests(sycl::queue& q) {
    QueueDrainGuard drain(q);
    const int hidden = nc::kLatent;
    const int ff = nc::kExpertFF;

    std::vector<uint8_t> edge_raw(nc::kExpertBytes);
    fill_mxfp4_matrix(edge_raw, 0, ff, hidden, 0xE8E00001ULL, true);
    fill_mxfp4_matrix(edge_raw, nc::kUpBytes, hidden, ff, 0xE8E00002ULL, true);
    check(edge_raw[0] == 0xFFu && edge_raw[17] == 0u && edge_raw[34] == 1u,
          "isolated edge-scale fixture contains e=0xFF, e=0 and e=1");

    DevBuf<uint8_t> d_edge_raw(q, edge_raw.size());
    DevBuf<uint32_t> d_edge_packed(q, nc::kExpertDwords);
    d_edge_raw.upload(edge_raw);
    fill_u32_gpu(q, d_edge_packed.get(), nc::kExpertDwords, 0xDEADBEEFu);
    sycl::event ep_up = nc::launch_pack_xetile16_mxfp4(q, d_edge_raw.get(), d_edge_packed.get(), ff, hidden);
    ep_up.wait_and_throw();
    sycl::event ep_dn = nc::launch_pack_xetile16_mxfp4(q, d_edge_raw.get() + nc::kUpBytes,
                                                       d_edge_packed.get() + nc::kUpDwords, hidden, ff);
    ep_dn.wait_and_throw();

    const int M = 4;
    const int n_jobs = 4;
    std::vector<nc::ExpertGroup> groups(1);
    groups[0].slot = 0;
    groups[0].job_start = 0;
    groups[0].count = n_jobs;
    const auto perm = unique_out_perm(n_jobs);
    std::vector<nc::ExpertJob> jobs(static_cast<size_t>(n_jobs));
    for (int j = 0; j < n_jobs; ++j) {
        jobs[static_cast<size_t>(j)].row = j % M;
        jobs[static_cast<size_t>(j)].slot = 0;
        jobs[static_cast<size_t>(j)].out = perm[static_cast<size_t>(j)];
    }
    DevBuf<nc::ExpertJob> d_jobs(q, jobs.size());
    DevBuf<nc::ExpertGroup> d_groups(q, groups.size());
    d_jobs.upload(jobs);
    d_groups.upload(groups);

    std::vector<float> x_edge;
    fill_activations(x_edge, M, hidden, 0xE8E00003ULL);
    std::vector<float> h_ref(static_cast<size_t>(n_jobs) * ff, kSentinel);
    for (int j = 0; j < n_jobs; ++j) {
        const float* xj = x_edge.data() + static_cast<size_t>(jobs[static_cast<size_t>(j)].row) * hidden;
        for (int i = 0; i < ff; ++i) {
            const uint8_t* urow = edge_raw.data() + static_cast<size_t>(i) * nc::kUpRowBytes;
            h_ref[static_cast<size_t>(j) * ff + i] =
                nc::clamped_relu2(nc::mxfp4_row_dot(urow, xj, hidden / 32));
        }
    }
    DevBuf<float> d_x(q, x_edge.size()), d_h(q, h_ref.size());
    d_x.upload(x_edge);
    d_h.fill_value(kSentinel);
    sycl::event eu = nc::launch_expert_up_xetile16(
        q, d_edge_packed.get(), d_jobs.get(), d_groups.get(), 1, d_x.get(), d_h.get(), hidden, ff, M);
    eu.wait_and_throw();
    const std::vector<float> got_h = d_h.download(h_ref.size());
    check(all_finite_floats(h_ref) && all_finite_floats(got_h) && bitwise_eq_float(got_h, h_ref),
          "isolated edge-scale Up (e=0,1,0xFF, 2^-20-scaled x) finite + bitwise memcmp==0");

    std::vector<float> h_in;
    fill_activations(h_in, n_jobs, ff, 0xE8E00004ULL);
    std::vector<float> y_ref(static_cast<size_t>(n_jobs) * hidden, kSentinel);
    for (int j = 0; j < n_jobs; ++j) {
        const float* hj = h_in.data() + static_cast<size_t>(j) * ff;
        float* ydst = y_ref.data() + static_cast<size_t>(jobs[static_cast<size_t>(j)].out) * hidden;
        for (int i = 0; i < hidden; ++i) {
            const uint8_t* drow = edge_raw.data() + nc::kUpBytes + static_cast<size_t>(i) * nc::kDownRowBytes;
            ydst[i] = nc::mxfp4_row_dot(drow, hj, ff / 32);
        }
    }
    DevBuf<float> d_h_in(q, h_in.size()), d_y(q, y_ref.size());
    d_h_in.upload(h_in);
    d_y.fill_value(kSentinel);
    sycl::event ed = nc::launch_expert_down_xetile16(
        q, d_edge_packed.get(), d_jobs.get(), d_groups.get(), 1, d_h_in.get(), d_y.get(), ff, hidden, M);
    ed.wait_and_throw();
    const std::vector<float> got_y = d_y.download(y_ref.size());
    check(all_finite_floats(h_in) && all_finite_floats(y_ref) && all_finite_floats(got_y) &&
              bitwise_eq_float(got_y, y_ref),
          "isolated edge-scale Down (e=0,1,0xFF, 2^-20-scaled h) finite + bitwise memcmp==0");
}

std::vector<uint32_t> pack_one_expert_cpu(const uint8_t* raw_expert) {
    std::vector<uint8_t> tmp(nc::kUpBytes > nc::kDownBytes ? nc::kUpBytes : nc::kDownBytes);
    std::vector<uint32_t> out(nc::kExpertDwords);
    std::memcpy(tmp.data(), raw_expert, nc::kUpBytes);
    if (!xt::pack_cpu(xt::kGgmlMxfp4, tmp.data(), nc::kExpertFF, nc::kLatent))
        throw std::runtime_error("pack_cpu Up failed in pack_one_expert_cpu");
    std::memcpy(out.data(), tmp.data(), nc::kUpBytes);

    std::memcpy(tmp.data(), raw_expert + nc::kUpBytes, nc::kDownBytes);
    if (!xt::pack_cpu(xt::kGgmlMxfp4, tmp.data(), nc::kLatent, nc::kExpertFF))
        throw std::runtime_error("pack_cpu Down failed in pack_one_expert_cpu");
    std::memcpy(out.data() + nc::kUpDwords, tmp.data(), nc::kDownBytes);
    return out;
}

// Production scatter packer test for launch_pack_experts_xetile16(q, stage, packed_base, slots, n):
// stage input expert i is packed into cache slot slots[i]; untouched slots stay sentinel-filled.
void run_scatter_pack_tests(sycl::queue& q, const uint8_t* host_raw) {
    QueueDrainGuard drain(q);
    constexpr uint32_t kSentinelU32 = 0xDEADBEEFu;
    check(nc::kUpBytes == nc::kUpDwords * sizeof(uint32_t) &&
              nc::kExpertDwords * sizeof(uint32_t) == nc::kExpertBytes &&
              (nc::kUpDwords + nc::kDownDwords) == nc::kExpertDwords,
          "scatter packer slot byte/dword offset math consistent");

    // Part 1: out-of-order non-contiguous cache slots {15, 0, 7, 3} fed from distinct stage entries.
    {
        const std::vector<int32_t> slots_vec = {15, 0, 7, 3};
        const int src_experts[4] = {4, 9, 1, 14};
        const int n = static_cast<int>(slots_vec.size());
        std::vector<uint8_t> stage_raw(static_cast<size_t>(n) * nc::kExpertBytes);
        for (int i = 0; i < n; ++i) {
            std::memcpy(stage_raw.data() + static_cast<size_t>(i) * nc::kExpertBytes,
                        host_raw + static_cast<size_t>(src_experts[i]) * nc::kExpertBytes, nc::kExpertBytes);
        }
        DevBuf<uint8_t> d_stage(q, stage_raw.size());
        DevBuf<uint32_t> d_dst(q, static_cast<size_t>(kPoolSlots) * nc::kExpertDwords);
        DevBuf<int32_t> d_slots(q, slots_vec.size());
        d_stage.upload(stage_raw);
        d_slots.upload(slots_vec);
        fill_u32_gpu(q, d_dst.get(), static_cast<size_t>(kPoolSlots) * nc::kExpertDwords, kSentinelU32);

        sycl::event ev = nc::launch_pack_experts_xetile16(q, d_stage.get(), d_dst.get(), d_slots.get(), n);
        ev.wait_and_throw();

        std::vector<uint32_t> got(static_cast<size_t>(kPoolSlots) * nc::kExpertDwords);
        q.memcpy(got.data(), d_dst.get(), got.size() * sizeof(uint32_t)).wait_and_throw();

        std::vector<bool> touched(static_cast<size_t>(kPoolSlots), false);
        for (int i = 0; i < n; ++i) touched[static_cast<size_t>(slots_vec[static_cast<size_t>(i)])] = true;
        for (int s = 0; s < kPoolSlots; ++s) {
            const size_t base = static_cast<size_t>(s) * nc::kExpertDwords;
            if (!touched[static_cast<size_t>(s)]) {
                bool all_sentinel = true;
                for (size_t d = 0; d < nc::kExpertDwords; ++d) {
                    if (got[base + d] != kSentinelU32) { all_sentinel = false; break; }
                }
                check(all_sentinel, "scatter packer untouched slot stays sentinel s=" + std::to_string(s));
            }
        }
        for (int i = 0; i < n; ++i) {
            const int dst = slots_vec[static_cast<size_t>(i)];
            const std::vector<uint32_t> exp = pack_one_expert_cpu(
                host_raw + static_cast<size_t>(src_experts[i]) * nc::kExpertBytes);
            const uint32_t* gslot = got.data() + static_cast<size_t>(dst) * nc::kExpertDwords;
            check(std::memcmp(gslot, exp.data(), nc::kUpBytes) == 0,
                  "scatter packer slot " + std::to_string(dst) + " Up slice memcmp == pack_cpu");
            check(std::memcmp(gslot + nc::kUpDwords, exp.data() + nc::kUpDwords, nc::kDownBytes) == 0,
                  "scatter packer slot " + std::to_string(dst) + " Down slice memcmp == pack_cpu");
        }
    }

    // Part 2: high-slot offsets (slot * kExpertDwords far beyond the 16-slot pool). Downloads only the
    // touched/neighbor slots so host memory stays bounded; falls back to offset-math check if VRAM is tight.
    const size_t global_mem = q.get_device().get_info<sycl::info::device::global_mem_size>();
    const int high_cap = global_mem >= (16ull << 30) ? 2048 : 256;
    const size_t hi_dwords = static_cast<size_t>(high_cap) * nc::kExpertDwords;
    std::unique_ptr<DevBuf<uint32_t>> d_hi;
    try {
        d_hi = std::make_unique<DevBuf<uint32_t>>(q, hi_dwords);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "NOTE high-slot device allocation skipped (%s); verifying offset math only\n", e.what());
        const size_t s = static_cast<size_t>(high_cap - 1);
        check(s * nc::kExpertDwords * sizeof(uint32_t) == s * nc::kExpertBytes &&
                  (s * nc::kExpertDwords + nc::kUpDwords) * sizeof(uint32_t) == s * nc::kExpertBytes + nc::kUpBytes,
              "high-slot offset math holds even if VRAM allocation unavailable");
    }
    if (d_hi) {
        fill_u32_gpu(q, d_hi->get(), hi_dwords, kSentinelU32);
        const std::vector<int32_t> slots_hi = {
            static_cast<int32_t>(high_cap - 1),
            static_cast<int32_t>(high_cap / 2 + 17),
            static_cast<int32_t>(high_cap - 37),
        };
        const int src_hi[3] = {7, 3, 12};
        std::vector<uint8_t> stage_hi(3 * nc::kExpertBytes);
        for (int i = 0; i < 3; ++i) {
            std::memcpy(stage_hi.data() + static_cast<size_t>(i) * nc::kExpertBytes,
                        host_raw + static_cast<size_t>(src_hi[i]) * nc::kExpertBytes, nc::kExpertBytes);
        }
        DevBuf<uint8_t> d_stage_hi(q, stage_hi.size());
        DevBuf<int32_t> d_slots_hi(q, slots_hi.size());
        d_stage_hi.upload(stage_hi);
        d_slots_hi.upload(slots_hi);
        sycl::event ev_hi = nc::launch_pack_experts_xetile16(q, d_stage_hi.get(), d_hi->get(),
                                                             d_slots_hi.get(), 3);
        ev_hi.wait_and_throw();

        auto read_slot = [&](int slot) -> std::vector<uint32_t> {
            std::vector<uint32_t> buf(nc::kExpertDwords);
            q.memcpy(buf.data(), d_hi->get() + static_cast<size_t>(slot) * nc::kExpertDwords, nc::kExpertBytes)
                .wait_and_throw();
            return buf;
        };
        for (int i = 0; i < 3; ++i) {
            const int slot = slots_hi[static_cast<size_t>(i)];
            const std::vector<uint32_t> got = read_slot(slot);
            const std::vector<uint32_t> exp = pack_one_expert_cpu(
                host_raw + static_cast<size_t>(src_hi[i]) * nc::kExpertBytes);
            check(std::memcmp(got.data(), exp.data(), nc::kUpBytes) == 0,
                  "high-slot scatter Up memcmp == pack_cpu slot=" + std::to_string(slot));
            check(std::memcmp(got.data() + nc::kUpDwords, exp.data() + nc::kUpDwords, nc::kDownBytes) == 0,
                  "high-slot scatter Down memcmp == pack_cpu slot=" + std::to_string(slot));
            const std::vector<uint32_t> neighbor = read_slot(slot - 1);
            bool sentinel_ok = true;
            for (uint32_t v : neighbor) if (v != kSentinelU32) { sentinel_ok = false; break; }
            check(sentinel_ok, "high-slot neighbor untouched slot sentinel slot=" + std::to_string(slot - 1));
        }
    }

    // Part 3: evolving cache batches with slot overwrites and a post-end guard region (moved from test_nemochonk_ops_gpu).
    {
        constexpr int kSlots = 16;
        constexpr size_t kGuard = 4096;
        std::vector<uint32_t> cache(static_cast<size_t>(kSlots) * nc::kExpertDwords + kGuard);
        for (size_t i = 0; i < cache.size(); ++i) cache[i] = uint32_t(i) * 2654435761u ^ 0xA5A5A5A5u;
        DevBuf<uint32_t> d_cache(q, cache.size());
        d_cache.upload(cache);
        int batch_idx = 0;
        for (const std::vector<int32_t>& slots : {std::vector<int32_t>{15, 0, 7, 3}, {7}, {4, 15, 2}}) {
            const int n = static_cast<int>(slots.size());
            std::vector<uint8_t> stage(static_cast<size_t>(n) * nc::kExpertBytes);
            for (int i = 0; i < n; ++i)
                for (size_t b = 0; b < nc::kExpertBytes; ++b)
                    stage[static_cast<size_t>(i) * nc::kExpertBytes + b] =
                        static_cast<uint8_t>((i * 131 + b * 17 + batch_idx * 53) & 0xFF);
            DevBuf<uint8_t> d_stage(q, stage.size());
            DevBuf<int32_t> d_slots(q, slots.size());
            d_stage.upload(stage);
            d_slots.upload(slots);
            nc::launch_pack_experts_xetile16(q, d_stage.get(), d_cache.get(), d_slots.get(), n).wait_and_throw();
            const std::vector<uint32_t> got = d_cache.download(cache.size());
            // Compare against pack_cpu mirror (stage holds raw MXFP4 rows, so pack_cpu reference applies).
            for (int i = 0; i < n; ++i) {
                const std::vector<uint32_t> exp = pack_one_expert_cpu(&stage[static_cast<size_t>(i) * nc::kExpertBytes]);
                const uint32_t* g = &got[static_cast<size_t>(slots[static_cast<size_t>(i)]) * nc::kExpertDwords];
                check(std::memcmp(g, exp.data(), nc::kExpertBytes) == 0,
                      "evolving scatter batch overwrite up+down memcmp == pack_cpu batch=" + std::to_string(batch_idx));
            }
            for (int s = 0; s <= kSlots; ++s) {
                if (std::find(slots.begin(), slots.end(), s) != slots.end()) continue;
                const size_t from = static_cast<size_t>(s) * nc::kExpertDwords;
                const size_t cnt = s < kSlots ? nc::kExpertDwords : kGuard;
                check(std::memcmp(&got[from], &cache[from], cnt * 4) == 0,
                      "evolving scatter untouched slot/post-end guard s=" + std::to_string(s) +
                      " batch=" + std::to_string(batch_idx));
            }
            cache = got;
            ++batch_idx;
        }
    }
}

template <class F> void rejects_launch(F&& launch, const std::string& what) {
    bool threw = false;
    try {
        launch();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "rejected: " + what);
}

// Argument validation and adjacent non-overlap checks moved from test_nemochonk_ops_gpu.cpp (xetile16-only TU).
void run_xetile16_argument_tests(sycl::queue& q) {
    QueueDrainGuard drain(q);
    auto rng_byte = [](size_t i) -> uint8_t { return static_cast<uint8_t>((i * 73u + 19u) & 0xFFu); };

    // Matrices side by side are not an overlap. 16 rows take the small work-group, 64 the large one.
    for (int N : {16, 64}) {
        const size_t bytes = size_t(N) * nc::kTileRowBytes;
        std::vector<uint8_t> raw(3 * bytes);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = rng_byte(i + static_cast<size_t>(N));
        DevBuf<uint8_t> d_src(q, raw.size());
        d_src.upload(raw);
        nc::launch_pack_xetile16_mxfp4(q, d_src.get() + bytes, reinterpret_cast<uint32_t*>(d_src.get()), N, 256);
        nc::launch_pack_xetile16_mxfp4(q, d_src.get() + bytes,
                                      reinterpret_cast<uint32_t*>(d_src.get() + 2 * bytes), N, 256).wait_and_throw();
        const std::vector<uint8_t> got = d_src.download(raw.size());
        std::vector<uint8_t> want(raw.begin() + static_cast<ptrdiff_t>(bytes),
                                  raw.begin() + static_cast<ptrdiff_t>(2 * bytes));
        check(xt::pack_cpu(xt::kGgmlMxfp4, want.data(), N, 256), "adjacent pack pack_cpu ref");
        check(std::memcmp(got.data(), want.data(), bytes) == 0, "pack just below source matches pack_cpu N=" + std::to_string(N));
        check(std::memcmp(got.data() + 2 * bytes, want.data(), bytes) == 0,
              "pack just above source matches pack_cpu N=" + std::to_string(N));
        check(std::memcmp(got.data() + bytes, raw.data() + bytes, bytes) == 0,
              "pack keeps its source bytes N=" + std::to_string(N));
    }

    // Rejected launches must throw std::invalid_argument before touching device memory.
    constexpr int N = 16, K = 256;
    constexpr size_t bytes = N * nc::kTileRowBytes;
    std::vector<uint8_t> raw(4 * bytes);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = rng_byte(i + 999u);
    DevBuf<uint8_t> d(q, raw.size());
    d.upload(raw);
    auto pack = [&](const uint8_t* src, uint8_t* dst, int n, int k) {
        return [&q, src, dst, n, k] { nc::launch_pack_xetile16_mxfp4(q, src, reinterpret_cast<uint32_t*>(dst), n, k); };
    };
    rejects_launch(pack(nullptr, d.get(), N, K), "pack from null");
    rejects_launch(pack(d.get(), nullptr, N, K), "pack to null");
    for (size_t off : {1u, 2u, 3u}) {
        rejects_launch(pack(d.get() + off, d.get() + 2 * bytes, N, K),
                       "pack from unaligned source +" + std::to_string(off));
        rejects_launch(pack(d.get(), d.get() + 2 * bytes + off, N, K),
                       "pack to unaligned destination +" + std::to_string(off));
    }
    for (size_t off : {size_t(0), size_t(4), bytes / 2, bytes - 4}) {
        rejects_launch(pack(d.get(), d.get() + off, N, K), "pack overlap dst +" + std::to_string(off));
        rejects_launch(pack(d.get() + off, d.get(), N, K), "pack overlap src +" + std::to_string(off));
    }
    for (int n : {-16, 0, 1, 15, 17}) rejects_launch(pack(d.get(), d.get() + 2 * bytes, n, K), "pack N=" + std::to_string(n));
    for (int k : {-256, 0, 32, 255, 257, (1 << 20) + 256})
        rejects_launch(pack(d.get(), d.get() + 2 * bytes, N, k), "pack K=" + std::to_string(k));
    q.wait_and_throw();
    const std::vector<uint8_t> after_rejects = d.download(raw.size());
    check(std::memcmp(after_rejects.data(), raw.data(), raw.size()) == 0, "rejected packs write nothing");

    // Experts: n_groups == 0 is a finished no-op, wrong shape or negative groups throws std::invalid_argument.
    const std::vector<float> canary(nc::kExpertFF, 7.0f);
    DevBuf<float> dh(q, canary.size()), dy(q, canary.size()), dx(q, canary.size());
    dh.upload(canary);
    dy.upload(canary);
    dx.upload(canary);
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(d.get());
    DevBuf<nc::ExpertJob> jobs(q, 1);
    DevBuf<nc::ExpertGroup> groups(q, 1);
    const nc::ExpertJob hj{};   // slot 0 row 0 out 0
    const nc::ExpertGroup hg{0, 0, 1};
    jobs.upload(std::vector<nc::ExpertJob>{hj});
    groups.upload(std::vector<nc::ExpertGroup>{hg});
    auto up = [&](int n, int hidden, int ff, int M) {
        return nc::launch_expert_up_xetile16(q, tiles, jobs.get(), groups.get(), n, dx.get(), dh.get(), hidden, ff, M);
    };
    auto down = [&](int n, int hidden, int ff, int M) {
        return nc::launch_expert_down_xetile16(q, tiles, jobs.get(), groups.get(), n, dx.get(), dy.get(), ff, hidden, M);
    };
    constexpr int H = nc::kLatent, F = nc::kExpertFF;
    for (int M : {1, 2, 3, 8, 64}) {
        up(0, H, F, M).wait_and_throw();
        down(0, H, F, M).wait_and_throw();
    }
    struct Bad { int n, hidden, ff, M; };
    for (const Bad& b : {Bad{1, H - 1, F, 1}, {1, 0, F, 1}, {1, F, H, 1}, {1, H, F + 1, 1}, {1, H, 0, 1}, {-1, H, F, 1},
                         {1, H, F, 0}, {1, H, F, -1}, {0, H - 1, F, 1}, {0, H, F, 0}}) {
        const std::string at = " groups=" + std::to_string(b.n) + " hidden=" + std::to_string(b.hidden) + " ff=" +
                               std::to_string(b.ff) + " M=" + std::to_string(b.M);
        rejects_launch([&] { up(b.n, b.hidden, b.ff, b.M); }, "expert up" + at);
        rejects_launch([&] { down(b.n, b.hidden, b.ff, b.M); }, "expert down" + at);
    }
    q.wait_and_throw();
    const std::vector<float> got_h = dh.download(canary.size());
    const std::vector<float> got_y = dy.download(canary.size());
    check(std::memcmp(got_h.data(), canary.data(), canary.size() * sizeof(float)) == 0 &&
              std::memcmp(got_y.data(), canary.data(), canary.size() * sizeof(float)) == 0,
          "expert up/down with n_groups==0 or rejected shape leave canary untouched");
}

struct BenchWorkload {
    int M = 0;
    std::vector<nc::ExpertJob> jobs;
    std::vector<nc::ExpertGroup> groups;
};

BenchWorkload make_bench_workload(int M) {
    BenchWorkload w;
    w.M = M;
    std::vector<int> counts, slots;
    if (M == 1) {
        counts.assign(10, 1);
        for (int s = 0; s < 10; ++s) slots.push_back(s);
    } else if (M == 8) {
        counts.assign(8, 4);
        for (int s = 0; s < 8; ++s) slots.push_back(s);
    } else {
        counts.assign(8, 8);
        for (int s = 0; s < 8; ++s) slots.push_back(s);
    }
    int start = 0;
    for (size_t g = 0; g < counts.size(); ++g) {
        nc::ExpertGroup eg{};
        eg.slot = slots[g];
        eg.job_start = start;
        eg.count = counts[g];
        w.groups.push_back(eg);
        start += counts[g];
    }
    const int n_jobs = start;
    const auto perm = unique_out_perm(n_jobs);
    w.jobs.resize(static_cast<size_t>(n_jobs));
    for (size_t g = 0; g < w.groups.size(); ++g) {
        for (int k = 0; k < w.groups[g].count; ++k) {
            const int j = w.groups[g].job_start + k;
            nc::ExpertJob& ej = w.jobs[static_cast<size_t>(j)];
            ej.row = j % M;
            ej.slot = w.groups[g].slot;
            ej.out = perm[static_cast<size_t>(j)];
        }
    }
    return w;
}

std::string ratios_precise_json(const BucketSamples& s) {
    std::ostringstream os;
    os << std::setprecision(12) << "[";
    for (size_t i = 0; i < s.native_ms.size() && i < s.candidate_ms.size(); ++i) {
        if (i) os << ", ";
        os << (s.candidate_ms[i] > 0.0 ? s.native_ms[i] / s.candidate_ms[i] : 0.0);
    }
    os << "]";
    return os.str();
}

// All GPU kernel timings in run_bench use SYCL profiling events (command_end - command_start) on queue q,
// which MUST be constructed with sycl::property::queue::enable_profiling.
// Every bucket is GPU-vs-GPU on gpu_device_event_ms; A/A runs BEFORE each bucket's candidate ABBA loop.
std::vector<BucketResult> run_bench(sycl::queue& q, ExpertPool& pool, int bench_iters, int card,
                                    const std::string& dev_name, const std::string& json_out) {
    QueueDrainGuard drain(q);
    std::vector<BucketResult> results;
    std::vector<AaResult> aa_results;
    const size_t flush_dw = kFlushBytes / sizeof(uint32_t);
    DevBuf<uint32_t> d_flush(q, flush_dw);
    d_flush.fill_value(0x9E3779B9u);   // host upload init (0 kernels); same FlushL2DramKernel does all flushes
    flush_l2_dram(q, d_flush.get(), flush_dw);
    auto flush = [&]() { flush_l2_dram(q, d_flush.get(), flush_dw); };

    const int hidden = nc::kLatent;
    const int ff = nc::kExpertFF;

    // Bucket 1: mxfp4_pack_gpu. Matched GPU-vs-GPU device-event ABBA: naive 1-work-item-per-row GPU packer
    // (NaiveRowPackMxfp4GpuKernel) vs launch_pack_xetile16_mxfp4. Cross-domain pack_cpu vs GPU timing is kept
    // separately in "cross_domain_cpu_vs_gpu" and excluded from abba_ci_inputs.
    {
        BucketResult br;
        br.name = "mxfp4_pack_gpu";
        br.native_label = "naive_row_pack_mxfp4_gpu (NaiveRowPackMxfp4GpuKernel, GPU device event ms)";
        br.candidate_label = "launch_pack_xetile16_mxfp4 (GPU device event command ms)";
        br.timing_basis = "gpu_device_event_ms";
        br.cpu_vs_gpu = false;
        DevBuf<uint32_t> d_pack_naive(q, nc::kUpDwords), d_pack_cand(q, nc::kUpDwords);
        {
            std::vector<uint8_t> cpu_ref(pool.raw.data(), pool.raw.data() + nc::kUpBytes);
            check(xt::pack_cpu(xt::kGgmlMxfp4, cpu_ref.data(), ff, hidden), "bench pack_cpu reference ok");
            launch_naive_row_pack_mxfp4(q, pool.d_raw.get(), d_pack_naive.get(), ff, hidden).wait_and_throw();
            nc::launch_pack_xetile16_mxfp4(q, pool.d_raw.get(), d_pack_cand.get(), ff, hidden).wait_and_throw();
            const std::vector<uint32_t> got_naive = d_pack_naive.download(nc::kUpDwords);
            const std::vector<uint32_t> got_cand = d_pack_cand.download(nc::kUpDwords);
            check(std::memcmp(got_naive.data(), cpu_ref.data(), nc::kUpBytes) == 0 &&
                      std::memcmp(got_cand.data(), cpu_ref.data(), nc::kUpBytes) == 0,
                  "mxfp4_pack_gpu pre-timing memcmp == pack_cpu (naive GPU and xetile16 GPU)");
        }

        const size_t pack_warm_floats = nc::kUpBytes / sizeof(float);
        DevBuf<float> d_touch_dst(q, pack_warm_floats);
        auto touch_pack_input = [&]() {
            touch_x_l2(q, reinterpret_cast<const float*>(pool.d_raw.get()), d_touch_dst.get(), pack_warm_floats);
        };
        auto run_native = [&]() -> double {
            sycl::event ev = launch_naive_row_pack_mxfp4(q, pool.d_raw.get(), d_pack_naive.get(), ff, hidden);
            return event_ms(ev);
        };
        auto run_cand = [&]() -> double {
            sycl::event ev = nc::launch_pack_xetile16_mxfp4(q, pool.d_raw.get(), d_pack_cand.get(), ff, hidden);
            return event_ms(ev);  // GPU device-event time (command_end - command_start)
        };

        // A/A calibration FIRST (native vs native), before any candidate ABBA sample.
        AaResult ae;
        ae.name = br.name;
        ae.cold_dram = run_abba_pairs(bench_iters, false, run_native, run_native, flush, touch_pack_input);
        ae.warm_l2_x = run_abba_pairs(bench_iters, true, run_native, run_native, flush, touch_pack_input);
        aa_results.push_back(std::move(ae));

        br.samples.cold_dram = run_abba_pairs(bench_iters, false, run_native, run_cand, flush, touch_pack_input);
        br.samples.warm_l2_x = run_abba_pairs(bench_iters, true, run_native, run_cand, flush, touch_pack_input);

        std::vector<uint8_t> pack_orig(pool.raw.data(), pool.raw.data() + nc::kUpBytes);
        std::vector<uint8_t> cpu_buf(nc::kUpBytes);
        auto run_pack_cpu = [&]() -> double {
            std::memcpy(cpu_buf.data(), pack_orig.data(), nc::kUpBytes);
            const double t0 = now_ms();  // CPU wall timer for CPU pack_cpu only
            const bool ok = xt::pack_cpu(xt::kGgmlMxfp4, cpu_buf.data(), ff, hidden);
            const double dt = now_ms() - t0;
            if (!ok) check(false, "pack_cpu cross-domain bench call failed");
            return dt;
        };
        br.has_cross_domain = true;
        br.cross_domain.cold_dram = run_abba_pairs(bench_iters, false, run_pack_cpu, run_cand, flush, touch_pack_input);
        br.cross_domain.warm_l2_x = run_abba_pairs(bench_iters, true, run_pack_cpu, run_cand, flush, touch_pack_input);
        results.push_back(std::move(br));
    }

    struct ExpertBenchSpec {
        const char* name;
        bool is_up;
        int M;
    };
    static constexpr ExpertBenchSpec kSpecs[6] = {
        {"mxfp4_expert_up_M1", true, 1},
        {"mxfp4_expert_down_M1", false, 1},
        {"mxfp4_expert_up_M8", true, 8},
        {"mxfp4_expert_down_M8", false, 8},
        {"mxfp4_expert_up_M64", true, 64},
        {"mxfp4_expert_down_M64", false, 64},
    };

    for (const auto& spec : kSpecs) {
        const BenchWorkload w = make_bench_workload(spec.M);
        const int n_jobs = static_cast<int>(w.jobs.size());
        const int n_groups = static_cast<int>(w.groups.size());
        DevBuf<nc::ExpertJob> d_jobs(q, w.jobs.size());
        DevBuf<nc::ExpertGroup> d_groups(q, w.groups.size());
        d_jobs.upload(w.jobs);
        d_groups.upload(w.groups);

        Xoshiro xr(0xBEE0F00DULL ^ (static_cast<uint64_t>(spec.M) << 8) ^ (spec.is_up ? 1u : 2u));
        std::vector<float> x_host(static_cast<size_t>(spec.M) * hidden);
        for (auto& v : x_host) v = xr.uni11() * 2.0f;
        std::vector<float> h_in_host(static_cast<size_t>(n_jobs + 16) * ff);
        for (auto& v : h_in_host) v = xr.uni11() * 2.0f;

        DevBuf<float> d_x(q, x_host.size()), d_h_in(q, h_in_host.size());
        d_x.upload(x_host);
        d_h_in.upload(h_in_host);

        // Warm the REAL timed activation buffer: x for ExpertUp, h_in for ExpertDown. Written into a
        // separate scratch buffer so the timed input values themselves are left unmodified.
        const size_t in_elems = spec.is_up ? x_host.size() : h_in_host.size();
        DevBuf<float> d_touch_dst(q, in_elems);
        const float* real_in = spec.is_up ? d_x.get() : d_h_in.get();
        auto touch_real_in = [&]() {
            touch_x_l2(q, real_in, d_touch_dst.get(), in_elems);
        };

        const size_t h_elems = static_cast<size_t>(n_jobs) * static_cast<size_t>(ff);
        const size_t y_elems = static_cast<size_t>(n_jobs) * static_cast<size_t>(hidden);
        DevBuf<float> d_h_nc1(q, h_elems), d_h_xt(q, h_elems);
        DevBuf<float> d_y_nc1(q, y_elems), d_y_xt(q, y_elems);

        std::function<double()> run_native, run_cand;
        if (spec.is_up) {
            run_native = [&]() -> double {
                sycl::event ev = nc::launch_expert_up(q, pool.d_raw.get(), d_jobs.get(), n_jobs, d_x.get(), d_h_nc1.get());
                return event_ms(ev);
            };
            run_cand = [&]() -> double {
                sycl::event ev = nc::launch_expert_up_xetile16(
                    q, pool.d_packed.get(), d_jobs.get(), d_groups.get(), n_groups, d_x.get(), d_h_xt.get(),
                    hidden, ff, spec.M);
                return event_ms(ev);
            };
            run_native();
            run_cand();
            const std::vector<float> a = d_h_nc1.download(h_elems);
            const std::vector<float> b = d_h_xt.download(h_elems);
            check(all_finite_floats(a) && all_finite_floats(b) && bitwise_eq_float(a, b),
                  std::string("bench Up finite + native==xetile16 ") + spec.name);
        } else {
            run_native = [&]() -> double {
                sycl::event ev = nc::launch_expert_down(q, pool.d_raw.get(), d_jobs.get(), n_jobs, d_h_in.get(), d_y_nc1.get());
                return event_ms(ev);
            };
            run_cand = [&]() -> double {
                sycl::event ev = nc::launch_expert_down_xetile16(
                    q, pool.d_packed.get(), d_jobs.get(), d_groups.get(), n_groups, d_h_in.get(), d_y_xt.get(),
                    ff, hidden, spec.M);
                return event_ms(ev);
            };
            run_native();
            run_cand();
            const std::vector<float> a = d_y_nc1.download(y_elems);
            const std::vector<float> b = d_y_xt.download(y_elems);
            check(all_finite_floats(a) && all_finite_floats(b) && bitwise_eq_float(a, b),
                  std::string("bench Down finite + native==xetile16 ") + spec.name);
        }

        BucketResult br;
        br.name = spec.name;
        br.native_label = std::string("nc1_raw_") + (spec.is_up ? "ExpertUpKernel" : "ExpertDownKernel");
        br.candidate_label = std::string("xetile16_") + (spec.is_up ? "launch_expert_up" : "launch_expert_down");
        br.timing_basis = "gpu_device_event_ms";

        // A/A calibration: native vs native FIRST, using the exact same device-event timer and ABBA schedule.
        AaResult ae;
        ae.name = spec.name;
        ae.cold_dram = run_abba_pairs(bench_iters, false, run_native, run_native, flush, touch_real_in);
        ae.warm_l2_x = run_abba_pairs(bench_iters, true, run_native, run_native, flush, touch_real_in);
        aa_results.push_back(std::move(ae));

        br.samples.cold_dram = run_abba_pairs(bench_iters, false, run_native, run_cand, flush, touch_real_in);
        br.samples.warm_l2_x = run_abba_pairs(bench_iters, true, run_native, run_cand, flush, touch_real_in);
        results.push_back(std::move(br));
    }

    std::vector<const BucketResult*> ci_results;
    for (const BucketResult& r : results) {
        if (!r.cpu_vs_gpu && r.timing_basis == "gpu_device_event_ms") ci_results.push_back(&r);
    }

    // Cross-domain CPU-vs-GPU summary string (mxfp4_pack_gpu only; never part of GPU-vs-GPU means/abba_ci_inputs).
    std::string cross_json = "null";
    for (const BucketResult& r : results) {
        if (r.has_cross_domain) {
            std::ostringstream cx;
            cx << std::fixed << std::setprecision(6)
               << "{\"timing_basis\": \"cpu_wall_ms_vs_gpu_device_event_ms\", "
               << "\"native_label\": \"pack_cpu (CPU steady_clock wall ms)\", "
               << "\"candidate_label\": \"launch_pack_xetile16_mxfp4 (GPU device event command ms)\", "
               << "\"included_in_abba_ci\": false, "
               << "\"cold_dram\": " << samples_json(r.cross_domain.cold_dram) << ", "
               << "\"warm_l2_x\": " << samples_json(r.cross_domain.warm_l2_x) << "}";
            cross_json = cx.str();
            break;
        }
    }

    // Emit JSON receipt + plain float-list sidecar files directly consumable by arcane_kernel_gate.py abba-ci.
    std::ostringstream js;
    js << std::fixed << std::setprecision(6);
    js << "{\n"
       << "  \"schema\": \"xetile16-v0-pilot2-g2-abba\",\n"
       << "  \"card\": " << card << ",\n"
       << "  \"device\": \"" << json_escape(dev_name) << "\",\n"
       << "  \"layout_id\": \"xetile16_v0\",\n"
       << "  \"status\": \"experimental\",\n"
       << "  \"oracle_id\": \"nemochonk_mxfp4_exact_fp32\",\n"
       << "  \"numerics_mode\": \"EXACT\",\n"
       << "  \"pack_oracle_id\": \"xetile16_v0_gguf_bytes_identity\",\n"
       << "  \"bench_skipped\": false,\n"
       << "  \"bench_iters\": " << bench_iters << ",\n"
       << "  \"flush_bytes\": " << kFlushBytes << ",\n"
       << "  \"gpu_timing_method\": \"sycl_event_profiling_command_end_minus_command_start_ms\",\n"
       << "  \"cpu_vs_gpu_note\": \"all 7 abba_ci_inputs buckets are matched GPU-vs-GPU device-event_ms; CPU pack_cpu vs GPU diagnostic is in cross_domain_cpu_vs_gpu only\",\n"
       << "  \"cross_domain_cpu_vs_gpu\": " << cross_json << ",\n"
       << "  \"modes\": [\"cold_dram\", \"warm_l2_x\"],\n"
       << "  \"checks\": " << g_checks << ",\n"
       << "  \"failures\": " << g_fails << ",\n"
       << "  \"buckets\": {\n";

    for (size_t i = 0; i < results.size(); ++i) {
        const BucketResult& r = results[i];
        js << "    \"" << r.name << "\": {"
           << "\"native_label\": \"" << json_escape(r.native_label) << "\", "
           << "\"candidate_label\": \"" << json_escape(r.candidate_label) << "\", "
           << "\"timing_basis\": \"" << r.timing_basis << "\", "
           << "\"cpu_vs_gpu\": " << (r.cpu_vs_gpu ? "true" : "false") << ", "
           << "\"cold_dram\": " << samples_json(r.samples.cold_dram) << ", "
           << "\"warm_l2_x\": " << samples_json(r.samples.warm_l2_x);
        if (r.has_cross_domain) js << ", \"cross_domain_cpu_vs_gpu\": " << cross_json;
        js << "}" << (i + 1 < results.size() ? ",\n" : "\n");
    }
    js << "  },\n  \"abba_ci_inputs\": {\n";
    for (size_t i = 0; i < ci_results.size(); ++i) {
        const BucketResult& r = *ci_results[i];
        js << "    \"" << r.name << "\": {"
           << "\"native_ms\": " << doubles_json(r.samples.cold_dram.native_ms) << ", "
           << "\"candidate_ms\": " << doubles_json(r.samples.cold_dram.candidate_ms) << ", "
           << "\"timing_basis\": \"" << r.timing_basis << "\", "
           << "\"aa_samples\": \"" << json_escape(json_out + "." + r.name + ".aa.json") << "\"}"
           << (i + 1 < ci_results.size() ? ",\n" : "\n");
    }
    js << "  },\n  \"aa_calibration\": {\n"
       << "    \"timer\": \"sycl_event_profiling_command_end_minus_command_start_ms\",\n"
       << "    \"computed_before_candidate_abba\": true,\n"
       << "    \"buckets\": {\n";
    for (size_t i = 0; i < aa_results.size(); ++i) {
        const AaResult& a = aa_results[i];
        js << "      \"" << a.name << "\": {"
           << "\"cold_dram\": " << samples_json(a.cold_dram) << ", "
           << "\"warm_l2_x\": " << samples_json(a.warm_l2_x) << "}"
           << (i + 1 < aa_results.size() ? ",\n" : "\n");
    }
    js << "    }\n  }\n}\n";

    if (!json_out.empty()) {
        std::ofstream f(json_out, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot open --json-out: " + json_out);
        f << js.str();
        f.close();
        if (!f) throw std::runtime_error("failed writing --json-out: " + json_out);

        for (const BucketResult* rp : ci_results) {
            const BucketResult& r = *rp;
            const AaResult* ap = nullptr;
            for (const AaResult& a : aa_results)
                if (a.name == r.name) { ap = &a; break; }
            if (!ap) throw std::runtime_error("missing A/A calibration for bucket " + r.name);
            const std::string n_path = json_out + "." + r.name + ".native.json";
            const std::string c_path = json_out + "." + r.name + ".candidate.json";
            const std::string aa_path = json_out + "." + r.name + ".aa.json";
            {
                std::ofstream nf(n_path, std::ios::binary | std::ios::trunc);
                std::ofstream cf(c_path, std::ios::binary | std::ios::trunc);
                std::ofstream af(aa_path, std::ios::binary | std::ios::trunc);
                if (!nf || !cf || !af) throw std::runtime_error("cannot write abba-ci sidecar for " + r.name);
                nf << doubles_json(r.samples.cold_dram.native_ms) << "\n";
                cf << doubles_json(r.samples.cold_dram.candidate_ms) << "\n";
                af << ratios_precise_json(ap->cold_dram) << "\n";
            }
            const std::string wn_path = json_out + "." + r.name + ".warm_l2_x.native.json";
            const std::string wc_path = json_out + "." + r.name + ".warm_l2_x.candidate.json";
            const std::string waa_path = json_out + "." + r.name + ".warm_l2_x.aa.json";
            {
                std::ofstream nf(wn_path, std::ios::binary | std::ios::trunc);
                std::ofstream cf(wc_path, std::ios::binary | std::ios::trunc);
                std::ofstream af(waa_path, std::ios::binary | std::ios::trunc);
                if (!nf || !cf || !af) throw std::runtime_error("cannot write warm abba-ci sidecar for " + r.name);
                nf << doubles_json(r.samples.warm_l2_x.native_ms) << "\n";
                cf << doubles_json(r.samples.warm_l2_x.candidate_ms) << "\n";
                af << ratios_precise_json(ap->warm_l2_x) << "\n";
            }
            std::printf("ABBA_CI_CMD %s python3 -B arcane/tests/arcane_kernel_gate.py abba-ci --native %s --candidate %s --threshold 0.99 --aa-samples %s\n",
                        r.name.c_str(), n_path.c_str(), c_path.c_str(), aa_path.c_str());
            std::printf("ABBA_WARM_CI_CMD %s python3 -B arcane/tests/arcane_kernel_gate.py abba-ci --native %s --candidate %s --threshold 0.99 --aa-samples %s\n",
                        r.name.c_str(), wn_path.c_str(), wc_path.c_str(), waa_path.c_str());
        }
        std::printf("ABBA_JSON_OUT %s\n", json_out.c_str());
    } else {
        std::printf("---BEGIN_XETILE16_ABBA_JSON---\n%s---END_XETILE16_ABBA_JSON---\n", js.str().c_str());
    }

    for (const BucketResult& r : results) {
        std::printf("ABBA_NATIVE_CSV %s %s\n", r.name.c_str(), doubles_csv(r.samples.cold_dram.native_ms).c_str());
        std::printf("ABBA_CANDIDATE_CSV %s %s\n", r.name.c_str(), doubles_csv(r.samples.cold_dram.candidate_ms).c_str());
        std::printf("ABBA_WARM_L2_X_NATIVE_CSV %s %s\n", r.name.c_str(), doubles_csv(r.samples.warm_l2_x.native_ms).c_str());
        std::printf("ABBA_WARM_L2_X_CANDIDATE_CSV %s %s\n", r.name.c_str(), doubles_csv(r.samples.warm_l2_x.candidate_ms).c_str());
        std::printf("ABBA_SUMMARY %s native_mean_ms=%.4f candidate_mean_ms=%.4f geom_speedup=%.4f\n",
                    r.name.c_str(), mean_of(r.samples.cold_dram.native_ms),
                    mean_of(r.samples.cold_dram.candidate_ms), geom_ratio(r.samples.cold_dram));
    }
    for (const AaResult& a : aa_results) {
        std::printf("AA_CALIBRATION_SUMMARY %s cold_native_mean_ms=%.6f cold_cand_mean_ms=%.6f cold_geom_ratio=%.6f\n",
                    a.name.c_str(), mean_of(a.cold_dram.native_ms), mean_of(a.cold_dram.candidate_ms),
                    geom_ratio(a.cold_dram));
    }
    return results;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int card = 0;
        int bench_iters = 16;
        bool skip_bench = false;
        std::string json_out;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--card" && i + 1 < argc) {
                card = std::stoi(argv[++i]);
            } else if (a == "--bench-iters" && i + 1 < argc) {
                bench_iters = std::stoi(argv[++i]);
            } else if (a == "--json-out" && i + 1 < argc) {
                json_out = argv[++i];
            } else if (a == "--skip-bench") {
                skip_bench = true;
            } else {
                std::fprintf(stderr, "Unknown or incomplete argument: %s\n", a.c_str());
                return 2;
            }
        }
        if (card < 0 || bench_iters < 4) {
            std::fprintf(stderr, "Require card >= 0 and bench-iters >= 4\n");
            return 2;
        }

        std::vector<sycl::device> gpus;
        for (const auto& p : sycl::platform::get_platforms()) {
            if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
            const auto ds = p.get_devices(sycl::info::device_type::gpu);
            gpus.insert(gpus.end(), ds.begin(), ds.end());
        }
        if (gpus.empty()) {
            for (const auto& p : sycl::platform::get_platforms()) {
                const auto ds = p.get_devices(sycl::info::device_type::gpu);
                gpus.insert(gpus.end(), ds.begin(), ds.end());
            }
        }
        if (static_cast<size_t>(card) >= gpus.size()) {
            std::fprintf(stderr, "Card %d out of range (%zu GPUs)\n", card, gpus.size());
            return 2;
        }
        const sycl::device dev = gpus[static_cast<size_t>(card)];
        sycl::context ctx(dev);
        sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
        sycl::queue bench_q(ctx, dev, sycl::property_list{
            sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
        QueueDrainGuard main_drain(bench_q);
        const std::string dev_name = dev.get_info<sycl::info::device::name>();
        std::fprintf(stderr, "xetile16_v0 Pilot #2 GPU test on card %d: %s\n", card, dev_name.c_str());

        run_golden_pack_tests(q);

        // Build 16-slot raw + CPU-packed reference pools with chained-safe scales (no e=0xFF overflow in Down).
        const int hidden = nc::kLatent;
        const int ff = nc::kExpertFF;
        std::vector<uint8_t> host_raw(static_cast<size_t>(kPoolSlots) * nc::kExpertBytes);
        for (int s = 0; s < kPoolSlots; ++s) {
            const size_t base = static_cast<size_t>(s) * nc::kExpertBytes;
            fill_mxfp4_matrix(host_raw, base, ff, hidden, 0x11110000ULL + static_cast<uint64_t>(s) * 977u, false);
            fill_mxfp4_matrix(host_raw, base + nc::kUpBytes, hidden, ff,
                              0x22220000ULL + static_cast<uint64_t>(s) * 977u, false);
        }
        std::vector<uint32_t> host_packed(static_cast<size_t>(kPoolSlots) * nc::kExpertDwords, 0);
        std::vector<uint8_t> tmp(nc::kUpBytes > nc::kDownBytes ? nc::kUpBytes : nc::kDownBytes);
        for (int s = 0; s < kPoolSlots; ++s) {
            const size_t base = static_cast<size_t>(s) * nc::kExpertBytes;
            const size_t dbase = static_cast<size_t>(s) * nc::kExpertDwords;
            std::memcpy(tmp.data(), host_raw.data() + base, nc::kUpBytes);
            check(xt::pack_cpu(xt::kGgmlMxfp4, tmp.data(), ff, hidden), "pool Up pack_cpu");
            std::memcpy(host_packed.data() + dbase, tmp.data(), nc::kUpBytes);

            std::memcpy(tmp.data(), host_raw.data() + base + nc::kUpBytes, nc::kDownBytes);
            check(xt::pack_cpu(xt::kGgmlMxfp4, tmp.data(), hidden, ff), "pool Down pack_cpu");
            std::memcpy(host_packed.data() + dbase + nc::kUpDwords, tmp.data(), nc::kDownBytes);
        }

        ExpertPool pool(q, host_raw.data(), host_packed.data());
        pool.d_packed.fill_value(0xDEADBEEFu);
        for (int s = 0; s < kPoolSlots; ++s) {
            const size_t base = static_cast<size_t>(s) * nc::kExpertBytes;
            const size_t dbase = static_cast<size_t>(s) * nc::kExpertDwords;
            nc::launch_pack_xetile16_mxfp4(q, pool.d_raw.get() + base, pool.d_packed.get() + dbase, ff, hidden);
            nc::launch_pack_xetile16_mxfp4(q, pool.d_raw.get() + base + nc::kUpBytes,
                                           pool.d_packed.get() + dbase + nc::kUpDwords, hidden, ff);
        }
        q.wait_and_throw();
        {
            const std::vector<uint32_t> got_packed = pool.d_packed.download(host_packed.size());
            check(std::memcmp(got_packed.data(), host_packed.data(), host_packed.size() * sizeof(uint32_t)) == 0,
                  "all 16 pool slots GPU-packed (Up+Down) memcmp == pack_cpu");
        }
        run_edge_scale_tests(q);
        run_scatter_pack_tests(q, host_raw.data());
        run_xetile16_argument_tests(q);
        run_correctness(q, pool, pool.raw);
        if (skip_bench) {
            if (!json_out.empty()) {
                std::ofstream f(json_out, std::ios::binary | std::ios::trunc);
                if (f) f << "{\n  \"schema\": \"xetile16-v0-pilot2-g2-abba\",\n  \"bench_skipped\": true,\n  \"status\": \"experimental\",\n  \"checks\": "
                         << g_checks << ",\n  \"failures\": " << g_fails << "\n}\n";
            }
        } else {
            (void)run_bench(bench_q, pool, bench_iters, card, dev_name, json_out);
        }

        q.wait_and_throw();
        std::printf("NEMOCHONK_MXFP4_XETILE16_GPU_%s checks=%d fails=%d\n",
                    g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
        return g_fails == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
}
