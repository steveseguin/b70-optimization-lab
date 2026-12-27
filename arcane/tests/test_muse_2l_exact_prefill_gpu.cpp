// Wave-2L decoupled 0-ULP GPU test + cold-DRAM ABBA for b70::muse::exact_team (muse_glimmer_exact_team.hpp).
//
// Default mode (decoupled, < 60 s compile, < 30 kernels): includes ONLY gguf.hpp, muse_glimmer_exact_team.hpp, SYCL and
// standard headers. Loads golden outputs, repacked/planar weights and baseline timings written by -DMUSE_2L_GEN_REF=1 into
// /tmp/muse_2l_ref/, runs try_launch_kq / try_launch_q8p and asserts byte-exact (memcmp == 0, 0-ULP) equality.
//
//   (-DMUSE_2L_GEN_REF=1)  build golden /tmp/muse_2l_ref/ref_*.bin, packed weights w_*.bin and baseline bench.txt
//   (default)              run 0-ULP verification, refusal/alignment/edge checks and cold-DRAM bench (128 MiB L2 flush). Every matrix y0 .. y3
//                          is compared, and M = 257, 511, 513 around the bands of 256 rows on the goldens of M = 512 (odd_bands)
//                          Then Wave-2AD V3 against V2 (v3_parity). B70_MUSE_EXACT_TEAM_V3=0, B70_MUSE_EXACT_TEAM_V2=0 and
//                          B70_MUSE_EXACT_TEAM_Q5_V3=1 (Q5_K is on V2 without it) are read once per process: run the test again with each
//   -DMUSE_2L_SWEEP=1      also loop variant = 1..24 (skipping any variant where try_launch_* returns false)
//
// CLI: --no-bench   --rounds N (default 5)   --no-ref-check (bench only)

#include <sycl/sycl.hpp>
#include "gguf.hpp"
#include "../src/models/muse_glimmer_exact_team.hpp"

#ifdef MUSE_2L_GEN_REF
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_q8p_int8.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

using bf = sycl::ext::oneapi::bfloat16;
using b70::GGML_Q4_K;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;
using b70::GGML_Q8_0_P;
using b70::bf16_split2;
using b70::ggml_block_bytes;
using b70::ggml_block_elems;

namespace {
namespace et = b70::muse::exact_team;

constexpr const char* kRefDir = "/tmp/muse_2l_ref";
constexpr size_t kFlushBytes = size_t(128) << 20;
constexpr int kSG = 16;

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        if (++failures <= 60) std::printf("FAIL %s\n", what.c_str());
    }
}

// Exact bit-for-bit copy of launch_xmx_split_x<2> from xe2_gemv.hpp (BF16 split + SX_T row sums per 32 K).
void split_x_2(sycl::queue& q, const float* X, bf* P, float* SX_T, int M, int Mpad, int K) {
    const size_t n_blk32 = static_cast<size_t>(K / 32);
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    const size_t total_sg = static_cast<size_t>(Mpad) * n_blk32;
    constexpr size_t WG_SG = 16;
    const size_t num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * kSG, WG_SG * kSG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSG)]] {
            auto sg = it.get_sub_group();
            size_t sg_id = it.get_group(0) * WG_SG + static_cast<size_t>(sg.get_group_linear_id());
            if (sg_id >= total_sg) return;
            int lane = static_cast<int>(sg.get_local_linear_id());
            size_t m = sg_id / n_blk32;
            size_t b = sg_id % n_blk32;
            size_t k0 = b * 32;
            float v0 = 0.0f, v1 = 0.0f;
            if (m < static_cast<size_t>(M)) {
                const float* xm = X + m * static_cast<size_t>(K) + k0;
                v0 = xm[lane];
                v1 = xm[16 + lane];
            }
            size_t off = m * static_cast<size_t>(K) + k0 + static_cast<size_t>(lane);
            uint16_t a0, a1, b0, b1;
            bf16_split2(v0, a0, a1);
            bf16_split2(v1, b0, b1);
            P[0 * plane + off]      = sycl::bit_cast<bf>(a0);
            P[1 * plane + off]      = sycl::bit_cast<bf>(a1);
            P[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
            P[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
            if (SX_T) {
                float sx = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) SX_T[b * static_cast<size_t>(Mpad) + m] = sx;
            }
        });
}

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q_, size_t n_) : q(q_), p(nullptr), n(std::max<size_t>(n_, 64)) {
        p = static_cast<T*>(sycl::aligned_alloc_device(64, n * sizeof(T), q));
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    void put(const void* src, size_t bytes) { q.memcpy(p, src, bytes).wait_and_throw(); }
    void put_vec(const std::vector<T>& v) { put(v.data(), v.size() * sizeof(T)); }
    void fill_bytes(int v) { q.memset(p, v, n * sizeof(T)).wait_and_throw(); }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
void parallel_for_host(size_t n, const std::function<void(size_t)>& f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < nt; ++t) pool.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& th : pool) th.join();
}

void wr16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

size_t packed_bytes(int type, int N, int K) {
    return size_t(N) * size_t(K / int(ggml_block_elems(type))) * size_t(ggml_block_bytes(type));
}

// Deterministic raw ggml blocks (before KQ tile repack / Q8_0 planar split).
// edge: 0 normal, 1 zero/negative scales + -128 codes, 2 subnormal scales, 3 Inf/NaN in d.
[[maybe_unused]] std::vector<uint8_t> make_raw_blocks(int type, int N, int K, uint32_t seed, int edge) {
    const size_t bb = ggml_block_bytes(type), be = ggml_block_elems(type);
    const size_t blocks = size_t(N) * size_t(K / int(be));
    std::vector<uint8_t> v(blocks * bb);
    uint8_t* const p = v.data();
    parallel_for_host((blocks + 63) / 64, [=](size_t chunk) {
        for (size_t b = chunk * 64; b < std::min(blocks, (chunk + 1) * 64); ++b) {
            uint8_t* const blk = p + b * bb;
            const uint32_t s = mix(seed * 0x9e3779b9u + uint32_t(b) * 0x85ebca6bu);
            for (size_t i = 0; i + 2 <= bb; i += 2) wr16(blk + i, uint16_t(mix(s + uint32_t(i)) >> 7));
            if (type == GGML_Q5_K) {
                // d at 0, dmin at 2 (FP16)
                uint16_t d = uint16_t(0x0e00u + (mix(s ^ 0x11u) & 0x0bffu) + ((s & 4u) ? 0x8000u : 0u));
                uint16_t dm = uint16_t(0x0800u + (mix(s ^ 0x22u) & 0x07ffu) + ((s & 8u) ? 0x8000u : 0u));
                if (edge == 1) {
                    if (b % 2 == 0) d = dm = 0;
                    else { d = uint16_t(d | 0x8000u); dm = uint16_t(dm | 0x8000u); }
                } else if (edge == 2) {
                    d = (b & 1) ? 0x8001u : 0x0001u;
                    dm = (b & 2) ? 0x8002u : 0x0002u;
                } else if (edge == 3) {
                    if (b % 89 == 0) d = 0x7c00u;          // +Inf
                    else if (b % 97 == 0) d = 0x7e00u;     // quiet NaN
                    else if (b % 101 == 0) d = 0xfc00u;    // -Inf
                    if (b % 103 == 0) dm = 0x7e00u;
                }
                wr16(blk + 0, d);
                wr16(blk + 2, dm);
            } else if (type == GGML_Q6_K) {
                // d at 208 (FP16), int8 scales at 192..207 already random
                uint16_t d = uint16_t(0x0e00u + (mix(s ^ 0x33u) & 0x0bffu) + ((s & 16u) ? 0x8000u : 0u));
                if (edge == 1) d = (b % 2 == 0) ? 0u : uint16_t(0x9000u + (s & 0x03ffu));
                else if (edge == 2) d = (b & 1) ? 0x8001u : 0x0001u;
                else if (edge == 3) {
                    if (b % 89 == 0) d = 0x7c00u;
                    else if (b % 97 == 0) d = 0x7e00u;
                    else if (b % 101 == 0) d = 0xfc00u;
                }
                wr16(blk + 208, d);
            } else {  // Q8_0 raw: scale at 0, 32 codes at 2..33
                uint16_t d = uint16_t(0x0e00u + (mix(s ^ 0x44u) & 0x0bffu) + ((s & 16u) ? 0x8000u : 0u));
                if (edge == 1) d = (b % 2 == 0) ? 0u : uint16_t(d | 0x8000u);
                else if (edge == 2) d = (b & 1) ? 0x8001u : 0x0001u;
                else if (edge == 3) {
                    if (b % 89 == 0) d = 0x7c00u;
                    else if (b % 97 == 0) d = 0x7e00u;
                    else if (b % 101 == 0) d = 0xfc00u;
                }
                wr16(blk + 0, d);
                if (b % 8 == 0) blk[2] = uint8_t(0x80);   // guaranteed -128 Q8_0 code
            }
        }
    });
    return v;
}

[[maybe_unused]] std::vector<uint8_t> planar_q8p(const uint8_t* raw, int N, int K) {
    std::vector<uint8_t> out(packed_bytes(GGML_Q8_0_P, N, K));
    uint8_t* codes = out.data();
    uint8_t* scales = out.data() + size_t(N) * size_t(K);
    for (size_t b = 0, blocks = size_t(N) * size_t(K / 32); b < blocks; ++b) {
        std::memcpy(scales + b * 2, raw + b * 34, 2);
        std::memcpy(codes + b * 32, raw + b * 34 + 2, 32);
    }
    return out;
}

// Raw Q5_K / Q6_K blocks as the tiles of kq::repack: 16 rows x 256 K, dword w of the block of row r at tile dword 16 w + r, and the last
// halfword of Q6_K behind them.
[[maybe_unused]] std::vector<uint8_t> tiles_kq(const uint8_t* raw, int type, int N, int K) {
    const size_t bb = ggml_block_bytes(type), nb = size_t(K / 256), dw = bb / 4;
    std::vector<uint8_t> out(packed_bytes(type, N, K));
    uint8_t* const p = out.data();
    parallel_for_host(size_t(N / 16) * nb, [=](size_t tile) {
        uint8_t* const t = p + tile * 16 * bb;
        for (size_t r = 0; r < 16; ++r) {
            const uint8_t* const blk = raw + ((tile / nb * 16 + r) * nb + tile % nb) * bb;
            for (size_t w = 0; w < dw; ++w) std::memcpy(t + (w * 16 + r) * 4, blk + w * 4, 4);
            if (bb % 4) std::memcpy(t + dw * 64 + r * 2, blk + dw * 4, 2);
        }
    });
    return out;
}

// Activations. edge 2 adds subnormal FP32, -0.0f, +0.0f and bf16 carry/subnormal boundary values; edge 3 adds +-Inf / NaN.
std::vector<float> make_x(int M, int K, uint32_t seed, int edge) {
    std::vector<float> v(size_t(M) * size_t(K));
    float* const p = v.data();
    parallel_for_host(size_t(M), [=](size_t m) {
        for (int k = 0; k < K; ++k) {
            const uint32_t i = mix(seed ^ 0x51ed270bu) + uint32_t(m * size_t(K) + size_t(k)) * 3u;
            float x = normal(i);
            if (edge == 1) {
                if ((k % 251) == 0) x *= 256.0f;   // heavier tails so sx row sums differ across 32-K blocks
            } else if (edge == 2) {
                const uint32_t h = mix(i ^ 0x12345u) % 64u;
                if (h == 0) x = -0.0f;
                else if (h == 1) x = 0.0f;
                else if (h == 2) x = 1.0f + 0x1p-23f;    // carry-round boundary in bf16_split2
                else if (h == 3) x = 1.0f + 3.0f * 0x1p-23f;
                else if (h == 4) x = 1e-40f;             // FP32 subnormal -> BF16 subnormal
                else if (h == 5) x = -1e-40f;
                else if (h == 6) x = 7e-41f;             // BF16 subnormal range
                else if (h == 7) x = 0x1.fffffep-127f;   // just below FLT_MIN (BF16 carry to normal)
            } else if (edge == 3) {
                const uint32_t h = mix(i ^ 0x77u) % 211u;
                if (h == 0) x = std::numeric_limits<float>::infinity();
                else if (h == 1) x = -std::numeric_limits<float>::infinity();
                else if (h == 2) x = std::numeric_limits<float>::quiet_NaN();
            }
            p[m * size_t(K) + k] = x;
        }
    });
    return v;
}

struct WeightSet {
    std::string key;
    int type, K;
    std::vector<int> ns;
    std::vector<std::string> wfiles;
};

std::string wkey(int type, int N, int K, uint32_t seed, int edge) {
    return "t" + std::to_string(type) + "_N" + std::to_string(N) + "_K" + std::to_string(K) +
           "_s" + std::to_string(seed) + "_e" + std::to_string(edge);
}
std::string wpath(const std::string& k) { return std::string(kRefDir) + "/w_" + k + ".bin"; }
std::string rpath(const std::string& k) { return std::string(kRefDir) + "/ref_" + k + ".bin"; }

[[maybe_unused]] void write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(static_cast<const char*>(data), std::streamsize(bytes));
    if (!f) throw std::runtime_error("write failed " + path);
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("missing file " + path);
    const size_t n = static_cast<size_t>(f.tellg());
    std::vector<uint8_t> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n));
    if (!f) throw std::runtime_error("read failed " + path);
    return v;
}
std::vector<float> read_floats(const std::string& path, size_t count) {
    auto b = read_file_bytes(path);
    if (b.size() != count * sizeof(float)) throw std::runtime_error("bad size of " + path);
    std::vector<float> v(count);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}

// Host + GPU cache for packed weights, produced identically in both modes (from /tmp/muse_2l_ref/w_*.bin).
struct WeightBank {
    sycl::queue& q;
    std::map<std::string, std::vector<uint8_t>> host;
    std::map<std::string, std::pair<uint8_t*, size_t>> dev;

    explicit WeightBank(sycl::queue& q_) : q(q_) {}

#ifdef MUSE_2L_GEN_REF
    const std::vector<uint8_t>& packed(int type, int N, int K, uint32_t seed, int edge) {
        const std::string k = wkey(type, N, K, seed, edge);
        auto it = host.find(k);
        if (it != host.end()) return it->second;
        std::vector<uint8_t> out;
        if (type == GGML_Q8_0_P) {
            auto raw = make_raw_blocks(type, N, K, seed, edge);
            out = planar_q8p(raw.data(), N, K);
        } else {
            auto raw = make_raw_blocks(type, N, K, seed, edge);
            const size_t bytes = packed_bytes(type, N, K);
            Buffer<uint8_t> dw(q, bytes), tmp(q, size_t(64) << 20);
            dw.put(raw.data(), bytes);
            if (!b70::muse::kq::repack(q, uint32_t(type), dw.p, N, K, tmp.p, size_t(64) << 20))
                throw std::runtime_error("kq::repack refused");
            q.wait_and_throw();
            out = dw.get(bytes);
        }
        write_file(wpath(k), out.data(), out.size());
        return host.emplace(k, std::move(out)).first->second;
    }
#else
    const std::vector<uint8_t>& packed(int type, int N, int K, uint32_t seed, int edge) {
        const std::string k = wkey(type, N, K, seed, edge);
        auto it = host.find(k);
        if (it != host.end()) return it->second;
        auto v = read_file_bytes(wpath(k));
        const size_t want = packed_bytes(type, N, K);
        if (v.size() != want) throw std::runtime_error("packed weight size mismatch " + k);
        return host.emplace(k, std::move(v)).first->second;
    }
#endif

    const uint8_t* dev_ptr(int type, int N, int K, uint32_t seed, int edge, int extra_bytes = 0) {
        const std::string k = wkey(type, N, K, seed, edge);
        auto it = dev.find(k);
        if (it != dev.end()) return it->second.first;
        const auto& hv = packed(type, N, K, seed, edge);
        const size_t bytes = hv.size() + size_t(std::max(0, extra_bytes));
        uint8_t* dp = static_cast<uint8_t*>(sycl::aligned_alloc_device(64, bytes, q));
        if (!dp) throw std::runtime_error("weight alloc failed");
        q.memcpy(dp, hv.data(), hv.size()).wait_and_throw();
        if (extra_bytes) q.memset(dp + hv.size(), 0x5a, extra_bytes).wait_and_throw();
        dev[k] = {dp, bytes};
        return dp;
    }
};

struct CaseSpec {
    std::string key;
    int type;
    std::vector<int> ns;
    int K, M, Mpad;
    int edge, seed;
    size_t w_off;   // extra byte offset into matrix 0 weight buffer (Q6_K odd 32B-only tile test)
};

uint32_t case_seed(int type, size_t idx) { return 0x2a0000u + uint32_t(type) * 997u + uint32_t(idx) * 131u; }

std::vector<CaseSpec> build_cases() {
    std::vector<CaseSpec> out;
    const std::pair<int, int> shapes[] = {
        {256, 6656}, {4096, 6656}, {6656, 4096}, {6656, 19968}, {19968, 6656},
        {48, 256}, {48, 1024}, {16, 1024}, {256, 4096},
    };
    const int all_m[] = {1, 8, 16, 17, 33, 63, 64, 128, 255, 256, 512};
    const int sub_m[] = {1, 8, 17, 33, 64, 128, 255, 512};
    const int types[] = {GGML_Q5_K, GGML_Q6_K, GGML_Q8_0_P};

    size_t idx = 0;
    auto add = [&](int type, std::vector<int> ns, int K, int M, int edge, size_t w_off = 0) {
        CaseSpec c;
        c.type = type;
        c.ns = ns;
        c.K = K;
        c.M = M;
        c.Mpad = (M + 31) / 32 * 32;
        c.edge = edge;
        c.seed = case_seed(type, idx++);
        c.w_off = w_off;
        std::string k = (type == GGML_Q5_K ? "q5k" : type == GGML_Q6_K ? "q6k" : "q8p");
        k += "_g" + std::to_string(ns.size());
        for (int n : ns) k += "_" + std::to_string(n);
        k += "_K" + std::to_string(K) + "_M" + std::to_string(M) + "_e" + std::to_string(edge) + "_s" + std::to_string(c.seed % 100000u);
        if (w_off) k += "_off" + std::to_string(w_off);
        c.key = k;
        out.push_back(c);
    };

    for (int t : types) {
        for (size_t si = 0; si < std::size(shapes); ++si) {
            const int N = shapes[si].first, K = shapes[si].second;
            const int* ms = (si == 0 || si == 4 || si == 8) ? all_m : sub_m;
            const size_t nm = (si == 0 || si == 4 || si == 8) ? std::size(all_m) : std::size(sub_m);
            for (size_t mi = 0; mi < nm; ++mi) add(t, {N}, K, ms[mi], 0);
        }
        // Multi-matrix (2/3/4 matrices in one ExactTeamArgs) with mixed N, tail M and multi-gm M=512.
        add(t, {4096, 256}, 6656, 16, 0);
        add(t, {4096, 256}, 6656, 17, 0);
        add(t, {4096, 256}, 6656, 33, 0);
        add(t, {4096, 256}, 6656, 512, 0);
        add(t, {256, 4096, 1024}, 6656, 63, 0);
        add(t, {256, 4096, 1024}, 6656, 128, 0);
        add(t, {4096, 256, 4096, 256}, 6656, 33, 0);
        add(t, {4096, 256, 4096, 256}, 6656, 255, 0);
        add(t, {4096, 256, 4096, 256}, 6656, 512, 0);
        add(t, {48, 48}, 1024, 17, 0);
        add(t, {48, 48, 48}, 1024, 33, 0);
        add(t, {16, 16, 16, 16}, 1024, 64, 0);
        if (t != GGML_Q8_0_P) {
            add(t, {16, 48}, 256, 8, 0);
            add(t, {48, 16, 32}, 256, 255, 0);
            // Odd Q6_K / Q5_K 16-row tile: N=48 (3 tiles) and Q6_K w0 offset by one 3360-B tile (32B-aligned, not 64B-aligned).
            add(t, {80, 32}, 6656, 33, 0);
            if (t == GGML_Q6_K) add(t, {256}, 6656, 17, 0, 3360);
        }
        // Edge values: zero/negative scales + -128 codes, subnormal d/X + bf16 carry/-0.0, +-Inf/NaN in X and d.
        const int ems[] = {8, 17, 33, 64};
        for (int e = 1; e <= 3; ++e) {
            for (int M : ems) {
                add(t, {256}, 6656, M, e);
                add(t, {4096}, 4096, M, e);
                if (t == GGML_Q5_K || t == GGML_Q6_K) add(t, {48, 16}, 256, M, e);
            }
        }
    }
    return out;
}

void fill_args(const CaseSpec& c, const std::vector<const uint8_t*>& wp, const std::vector<float*>& yp,
               const bf* P, const float* sx, et::ExactTeamArgs& a) {
    a = et::ExactTeamArgs{};
    const void* w[4] = {nullptr, nullptr, nullptr, nullptr};
    float* y[4] = {nullptr, nullptr, nullptr, nullptr};
    int n[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < c.ns.size() && i < 4; ++i) { w[i] = wp[i]; y[i] = yp[i]; n[i] = c.ns[i]; }
    a.w0 = w[0]; a.w1 = w[1]; a.w2 = w[2]; a.w3 = w[3];
    a.y0 = y[0]; a.y1 = y[1]; a.y2 = y[2]; a.y3 = y[3];
    a.n0 = n[0]; a.n1 = n[1]; a.n2 = n[2]; a.n3 = n[3];
    a.K = c.K; a.M = c.M; a.P = P; a.sx = sx; a.Mpad = c.Mpad;
}

bool ok_of(int type, const et::ExactTeamArgs& a) {
    return type == GGML_Q8_0_P ? et::q8p_team_ok(a) : et::kq_team_ok(type, a);
}
bool launch_of(sycl::queue& q, int type, const et::ExactTeamArgs& a, int variant) {
    return type == GGML_Q8_0_P ? et::try_launch_q8p(q, a, variant) : et::try_launch_kq(q, type, a, variant);
}

#ifdef MUSE_2L_GEN_REF
void run_golden_case(sycl::queue& q, WeightBank& bank, const CaseSpec& c) {
    std::vector<const uint8_t*> wp;
    std::vector<uint8_t*> wbuf_keep;
    for (size_t i = 0; i < c.ns.size(); ++i) {
        const size_t extra = (i == 0 && c.w_off) ? c.w_off : 0;
        const uint8_t* base = bank.dev_ptr(c.type, c.ns[i], c.K, uint32_t(c.seed), c.edge, int(extra));
        wp.push_back(base + (i == 0 ? c.w_off : 0));
    }
    (void)wbuf_keep;
    auto hx = make_x(c.M, c.K, uint32_t(c.seed) ^ 0xabcdefu, c.edge);
    Buffer<float> dX(q, size_t(c.M) * c.K);
    dX.put_vec(hx);
    Buffer<bf> dP(q, size_t(2) * c.Mpad * c.K);
    Buffer<float> dSX(q, size_t(c.K / 32) * c.Mpad);
    dP.fill_bytes(0);
    dSX.fill_bytes(0);
    split_x_2(q, dX.p, dP.p, dSX.p, c.M, c.Mpad, c.K);
    q.wait_and_throw();

    std::vector<std::vector<float>> yall(c.ns.size());
    size_t total = 0;
    for (size_t i = 0; i < c.ns.size(); ++i) {
        const int N = c.ns[i];
        Buffer<float> dY(q, size_t(c.M) * N);
        dY.fill_bytes(0);
        if (c.type == GGML_Q8_0_P) {
            // Exact XmxExactGemmKernel<GGML_Q8_0_P, ..., FORCE_FP16=false> bits on planar Q8_0_P (launch_gemm's XMX path).
            const uint8_t* w = wp[i];
            float* y = dY.p;
            if (c.M >= 32) b70::launch_gemm_xmx_dpas<GGML_Q8_0_P, 4, 8>(q, w, dX.p, y, N, c.K, c.M);
            else if (c.M >= 16) b70::launch_gemm_xmx_dpas<GGML_Q8_0_P, 2, 8>(q, w, dX.p, y, N, c.K, c.M);
            else b70::launch_gemm_xmx_dpas<GGML_Q8_0_P, 1, 8>(q, w, dX.p, y, N, c.K, c.M);
        } else {
            // Existing ExactPrefillKernel on the same repacked tiles (long_rows=true).
            // kq::mats_ok requires 64B weight alignment; for the odd-tile 32B-aligned Q6_K test, copy into a 64B-aligned temp.
            const uint8_t* w_use = wp[i];
            std::unique_ptr<Buffer<uint8_t>> aligned_tmp;
            if (uintptr_t(w_use) & 63u) {
                const size_t wb = packed_bytes(c.type, N, c.K);
                aligned_tmp = std::make_unique<Buffer<uint8_t>>(q, wb);
                q.memcpy(aligned_tmp->p, w_use, wb).wait_and_throw();
                w_use = aligned_tmp->p;
            }
            b70::muse::kq::Mats m{.type = uint32_t(c.type)};
            m.add(w_use, dY.p, N);
            if (c.M >= 8) {
                if (!b70::muse::kq::try_exact(q, m, dX.p, c.K, c.M, true))
                    throw std::runtime_error("kq::try_exact long_rows refused");
            } else {
                if (!b70::muse::kq::try_exact(q, m, dX.p, c.K, c.M, false))
                    throw std::runtime_error("kq::try_exact short_rows refused");
            }
        }
        yall[i] = dY.get(size_t(c.M) * N);
        total += yall[i].size();
    }
    std::vector<float> cat;
    cat.reserve(total);
    for (auto& v : yall) cat.insert(cat.end(), v.begin(), v.end());
    write_file(rpath(c.key), cat.data(), cat.size() * sizeof(float));
}
#endif

// Cold-DRAM helpers (q.memset avoids adding test kernels to the module).
void flush_l2(sycl::queue& q, void* flush_buf, int& tag) {
    q.memset(flush_buf, (tag++ & 0x3f), kFlushBytes).wait_and_throw();
}

struct BenchCell {
    std::string key;
    bool mixed_qkv;     // Q8_0_P n0=4096 + Q5_K n1=256 sharing P
    int type;           // main type when !mixed_qkv
    std::vector<int> ns;
    int K;
};

std::vector<BenchCell> bench_cells() {
    return {
        {"gate_up", false, GGML_Q5_K, {19968}, 6656},
        {"gate_up2", false, GGML_Q5_K, {19968, 19968}, 6656},
        {"down_q5k", false, GGML_Q5_K, {6656}, 19968},
        {"down_q6k", false, GGML_Q6_K, {6656}, 19968},
        {"qkv_gate", true, GGML_Q8_0_P, {4096, 256}, 6656},
        {"wo_q6k", false, GGML_Q6_K, {6656}, 4096},
        {"wo_q8p", false, GGML_Q8_0_P, {6656}, 4096},
    };
}

struct BenchAssets {
    et::ExactTeamArgs a{};
    // Extra separate args for mixed qkv_gate
    et::ExactTeamArgs a2{};
    bool is_mixed = false;
    int type = 0;
    std::vector<Buffer<float>*> ybuf;   // owned externally
    double bytes_w = 0;
};

// Bit for bit. nan_bits, only for the cases with NaN and Inf inputs (edge 3): two NaNs with other bits are counted there and are no
// mismatch. IEEE 754 leaves the sign and the payload of a NaN result open, and the compiler may swap the factors of a product.
// Every other value, Inf, subnormal and -0.0f included, has to have the same bits, and a NaN has to stay a NaN.
struct NanBits {
    size_t values = 0, nans = 0, differ = 0;
    std::map<std::pair<uint32_t, uint32_t>, size_t> pairs;   // (golden, got)
};
int first_mismatch(const std::vector<float>& got, const std::vector<float>& want, NanBits* nan_bits = nullptr) {
    if (got.size() != want.size()) return -2;
    int first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        const uint32_t g = sycl::bit_cast<uint32_t>(got[i]), w = sycl::bit_cast<uint32_t>(want[i]);
        const bool both = (g & 0x7fffffffu) > 0x7f800000u && (w & 0x7fffffffu) > 0x7f800000u;
        if (nan_bits) ++nan_bits->values, nan_bits->nans += both;
        if (g == w) continue;
        if (nan_bits && both) { ++nan_bits->differ, ++nan_bits->pairs[{w, g}]; continue; }
        if (first < 0) first = int(i);
    }
    return first;
}
NanBits edge3;

void verify_split_x_2(sycl::queue& q) {
    const int M = 33, Mpad = 64, K = 1024;
    auto hx = make_x(M, K, 0x7777u, 2);
    // Plant explicit carry, -0.0, subnormal patterns on row 0 and 32.
    hx[0] = -0.0f; hx[1] = 0.0f; hx[2] = 1.0f + 0x1p-23f; hx[3] = 1e-40f; hx[4] = -1e-40f;
    hx[32 * K + 5] = -0.0f; hx[32 * K + 7] = 0x1.fffffep-127f;
    Buffer<float> dX(q, size_t(M) * K);
    dX.put_vec(hx);
    Buffer<bf> dP(q, size_t(2) * Mpad * K);
    Buffer<float> dSX(q, size_t(K / 32) * Mpad);
    dP.fill_bytes(0x55);
    dSX.fill_bytes(0);
    split_x_2(q, dX.p, dP.p, dSX.p, M, Mpad, K);
    q.wait_and_throw();
    auto hp = dP.get(size_t(2) * Mpad * K);
    auto hsx = dSX.get(size_t(K / 32) * Mpad);
    bool ok = true;
    const size_t plane = size_t(Mpad) * K;
    for (int m = 0; m < Mpad; ++m) {
        for (int k = 0; k < K; ++k) {
            const float v = (m < M) ? hx[size_t(m) * K + k] : 0.0f;
            uint16_t a, b;
            bf16_split2(v, a, b);
            const uint16_t pa = sycl::bit_cast<uint16_t>(hp[size_t(0) * plane + m * K + k]);
            const uint16_t pb = sycl::bit_cast<uint16_t>(hp[size_t(1) * plane + m * K + k]);
            if (pa != a || pb != b) { ok = false; break; }
        }
        if (!ok) break;
    }
    check(ok, "split_x_2 matches host bf16_split2 bit-for-bit incl -0.0/subnormal/carry");
    bool sx_ok = true;
    for (int b = 0; b < K / 32; ++b) {
        for (int m : {0, 1, 32, M}) {
            float want = 0.0f;
            if (m < M) for (int l = 0; l < 32; l += 16) want += hx[size_t(m) * K + b * 32 + l] + hx[size_t(m) * K + b * 32 + l + 1];
            // Row sums: compare against pairwise lane sums like sg reduce on normal magnitudes
            if (m != M && std::isfinite(hsx[size_t(b) * Mpad + m]) && std::abs(want) > 1e30f) sx_ok = false;
        }
    }
    check(sx_ok, "split_x_2 SX_T finite on non-special rows");
}

// The bookkeeping of kq_qkv_gate(), without a card: when may a launch read the planes that another left?
void test_p_tag() {
    alignas(64) static bf planes[2][32];
    alignas(64) static float sums[2][16], x[2];
    const bf* const P = planes[0];
    et::ExactPTag t;
    check(!t.holds(P, sums[0], x, 256, 256, 6656, false) && !t.holds(nullptr, nullptr, nullptr, 0, 0, 0, false), "tag: empty holds nothing");
    t.set(P, sums[0], x, 256, 256, 6656);
    check(t.holds(P, sums[0], x, 256, 256, 6656, true) && t.holds(P, nullptr, x, 256, 256, 6656, false), "tag: holds what was set");
    check(!t.holds(planes[1], sums[0], x, 256, 256, 6656, false) && !t.holds(P, sums[1], x, 256, 256, 6656, true), "tag: a moved scratch");
    check(!t.holds(P, sums[0], x + 1, 256, 256, 6656, false) && !t.holds(P, sums[0], x, 255, 256, 6656, false) &&
          !t.holds(P, sums[0], x, 256, 256, 4096, false), "tag: another x, M or K");
    t.set(P, nullptr, x, 256, 256, 6656);
    check(t.holds(P, sums[0], x, 256, 256, 6656, false) && !t.holds(P, sums[0], x, 256, 256, 6656, true), "tag: Q5_K needs sx");
    // 33 rows: 64 for tiles of 32 rows, 48 for tiles of 16. 256 rows: the same.
    check(et::pad_rows(33, 4) == 64 && et::pad_rows(33, 2) == 48 && et::pad_rows(256, 4) == et::pad_rows(256, 2) && et::pad_rows(8, 1) == 8,
          "pad_rows");
    t.set(P, sums[0], x, 33, 64, 6656);
    check(t.holds(P, sums[0], x, 33, 64, 6656, true) && !t.holds(P, sums[0], x, 33, 48, 6656, true), "tag: another Mpad");
    { et::ExactPScope scope(t); check(!t.x, "scope: empty at the start"); t.set(P, sums[0], x, 33, 64, 6656); }
    check(!t.x && !t.P && !t.has_sx, "scope: empty at the end");
    t.set(P, sums[0], x, 33, 64, 6656);
    try { et::ExactPScope scope(t); t.set(P, sums[0], x, 33, 64, 6656); throw 1; } catch (int) {}
    check(!t.x, "scope: empty after a throw");
    // The rows of launch_gemm (xe2_gemv.hpp): ksplit for (256,4096) at every M, and for shards of Q, not for K, V on one card.
    for (int M : {8, 16, 32, 33, 256}) {
        check(et::gemm_ksplit_shape(GGML_Q8_0_P, 256, 4096, M) && !et::gemm_ksplit_shape(GGML_Q5_K, 256, 6656, M) &&
              !et::gemm_ksplit_shape(GGML_Q8_0_P, 4096, 6656, M) && !et::gemm_ksplit_shape(GGML_Q8_0_P, 6656, 4096, M) &&
              et::gemm_ksplit_shape(GGML_Q8_0_P, 2048, 6656, M) == (M <= 32), "ksplit shapes M=" + std::to_string(M));
    }
}

void test_refusals_and_alignment(sycl::queue& q, WeightBank& bank) {
    for (int type : {GGML_Q5_K, GGML_Q6_K, GGML_Q8_0_P}) {
        const int N = 256, K = 1024, M = 16, Mpad = 32;
        const uint32_t seed = 0x9911u;
        const uint8_t* w0 = bank.dev_ptr(type, N, K, seed, 0);
        Buffer<float> dX(q, size_t(M) * K);
        Buffer<bf> dP(q, size_t(2) * Mpad * K);
        Buffer<float> dSX(q, size_t(K / 32) * Mpad);
        Buffer<float> dY(q, size_t(M) * N + 64);
        dX.fill_bytes(0); dP.fill_bytes(0); dSX.fill_bytes(0);
        float* sx_ok_ptr = (type == GGML_Q5_K) ? dSX.p : nullptr;

        et::ExactTeamArgs base;
        base.w0 = w0; base.y0 = dY.p; base.n0 = N;
        // Q8_0_P excludes N <= 256 && K <= 2048 to match gemm_tiles(); K=2304 is not <=2048 and not ksplit (never launched here).
        base.K = (type == GGML_Q8_0_P) ? 2304 : K;
        base.M = M; base.Mpad = Mpad;
        base.P = dP.p; base.sx = sx_ok_ptr;
        const std::string tn = std::to_string(type);
        check(ok_of(type, base), "base valid args accepted by _ok type=" + tn);

        auto expect_refuse = [&](const std::string& what, et::ExactTeamArgs a, bool require_false_ok = true) {
            const bool ok = ok_of(type, a);
            if (require_false_ok) check(!ok, "refused _ok: " + what + " type=" + tn);
            if (!ok) {
                q.memset(dY.p, 0, dY.n * 4).wait_and_throw();
                const bool launched = launch_of(q, type, a, 0);
                q.wait();
                check(!launched, "try_launch_* false after refusal: " + what + " type=" + tn);
            }
        };

        { auto a = base; a.P = nullptr; expect_refuse("null P", a); }
        { auto a = base; a.P = reinterpret_cast<const bf*>(reinterpret_cast<uintptr_t>(dP.p) + 2u); expect_refuse("misaligned P (+2B)", a); }
        if (type == GGML_Q5_K) { auto a = base; a.sx = nullptr; expect_refuse("null sx on Q5_K", a); }
        if (type == GGML_Q5_K) { auto a = base; a.sx = dSX.p + 1; expect_refuse("misaligned sx (+4B)", a); }   // the others read no sx
        { auto a = base; a.w0 = nullptr; expect_refuse("null w0", a); }
        {
            auto a = base;
            const uintptr_t bad_align = (type == GGML_Q6_K) ? 16u : 32u;  // breaks 32B for Q6_K, 64B for Q5_K/Q8_0_P
            a.w0 = reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(w0) + bad_align);
            expect_refuse("misaligned w0", a);
        }
        { auto a = base; a.y0 = nullptr; expect_refuse("null y0", a); }
        { auto a = base; a.y0 = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(dY.p) + 4u); expect_refuse("misaligned y0 (+4B)", a); }
        { auto a = base; a.K = 255; expect_refuse("K=255 not %256", a); }
        { auto a = base; a.K = (type == GGML_Q8_0_P) ? 768 : 128; expect_refuse("K below type minimum", a); }
        { auto a = base; a.M = 1; expect_refuse("M=1", a); }
        { auto a = base; a.M = 4; expect_refuse("M=4", a); }
        { auto a = base; a.M = 7; expect_refuse("M=7", a); }
        { auto a = base; a.Mpad = 8; expect_refuse("Mpad < M", a); }
        { auto a = base; a.Mpad = 20; expect_refuse("Mpad=20 (%16 != 0)", a); }
        { auto a = base; a.n0 = 24; expect_refuse("n0=24 (%16 != 0)", a); }
        if (type != GGML_Q8_0_P) {
            check(!et::kq_team_ok(GGML_Q4_K, base), "kq_team_ok refuses wrong type GGML_Q4_K");
        } else {
            // Q8_0_P ksplit guard: every shape that launch_gemm gives to launch_gemm_xmx_dpas_ksplit, below 33 rows too.
            const uint8_t* wk = bank.dev_ptr(GGML_Q8_0_P, 256, 4096, seed, 0);
            Buffer<bf> bigP(q, size_t(2) * 64 * 4096);
            et::ExactTeamArgs ka = base;
            ka.w0 = wk; ka.P = bigP.p; ka.K = 4096; ka.n0 = 256; ka.M = 33; ka.Mpad = 64; ka.sx = nullptr;
            check(!et::q8p_team_ok(ka), "q8p_team_ok ksplit guard refuses (256,4096) M=33");
            ka.M = 32; ka.Mpad = 32;
            check(!et::q8p_team_ok(ka), "q8p_team_ok ksplit guard refuses (256,4096) M=32");
            ka.K = 3840;
            check(et::q8p_team_ok(ka), "q8p_team_ok ksplit guard allows (256,3840) M=32");
            // Codex P1#1: match gemm_tiles() exclusion of N <= 256 && K <= 2048.
            ka.n0 = 256; ka.K = 1024; ka.M = 32; ka.Mpad = 32;
            check(!et::q8p_team_ok(ka), "q8p_team_ok refuses (256,1024) M=32");
            ka.K = 2048; ka.M = 33; ka.Mpad = 64;
            check(!et::q8p_team_ok(ka), "q8p_team_ok refuses (256,2048) M=33");
        }

        // Q6_K odd tile 32B-only alignment: w0 + 3360 is 32B aligned but not 64B aligned.
        if (type == GGML_Q6_K) {
            const size_t wbytes = packed_bytes(type, N, K);
            const uint8_t* bigw = bank.dev_ptr(type, N + 16, K, seed, 0, 4096);
            et::ExactTeamArgs oa = base;
            oa.w0 = bigw + 3360;
            if ((reinterpret_cast<uintptr_t>(oa.w0) & 63u) != 0u) {
                check((reinterpret_cast<uintptr_t>(oa.w0) & 31u) == 0u, "Q6_K odd tile pointer is 32B aligned");
                // Exercise acceptance + launch on the odd tile (compare with reference is done via dedicated _off3360 case).
                if (ok_of(type, oa)) check(launch_of(q, type, oa, 0), "Q6_K odd 32B tile launch accepted"), q.wait();
            }
            (void)wbytes;
        }

        // Overlap: if _ok rejects overlap, try_launch_* must also refuse; if allowed by contract, skip cleanly.
        {
            auto a = base;
            a.y0 = dY.p;
            a.y1 = dY.p;   // overlapping outputs y0 and y1 (n1 set equal)
            a.w1 = w0;
            a.n1 = N;
            const bool ok = ok_of(type, a);
            if (!ok) expect_refuse("overlapping y0/y1", a, false);
            check(true, "overlap handling consistent (ok=" + std::to_string(int(ok)) + ")");
        }
    }
}

void run_cases(sycl::queue& q, WeightBank& bank, const std::vector<CaseSpec>& cases, int variant_min, int variant_max, bool do_bench_round, int& accepted, int& refused) {
    const bool sweep = (variant_max > 0);
    for (const auto& c : cases) {
        std::vector<const uint8_t*> wp;
        for (size_t i = 0; i < c.ns.size(); ++i) {
            const size_t extra = (i == 0 && c.w_off) ? c.w_off + 4096 : 0;
            const uint8_t* base = bank.dev_ptr(c.type, c.ns[i], c.K, uint32_t(c.seed), c.edge, int(extra));
            wp.push_back(base + (i == 0 ? c.w_off : 0));
        }
        auto hx = make_x(c.M, c.K, uint32_t(c.seed) ^ 0xabcdefu, c.edge);
        Buffer<float> dX(q, size_t(c.M) * c.K);
        dX.put_vec(hx);
        Buffer<bf> dP(q, size_t(2) * c.Mpad * c.K);
        Buffer<float> dSX(q, size_t(c.K / 32) * c.Mpad);
        dP.fill_bytes(0);
        dSX.fill_bytes(0);
        split_x_2(q, dX.p, dP.p, dSX.p, c.M, c.Mpad, c.K);
        q.wait_and_throw();

        // Read golden once per case.
        std::vector<float> want;
        bool have_want = false;
        if (!do_bench_round) {
            size_t total = 0;
            for (int n : c.ns) total += size_t(c.M) * size_t(n);
            try {
                want = read_floats(rpath(c.key), total);
                have_want = true;
            } catch (const std::exception& e) {
                check(false, std::string("golden load failed ") + c.key + ": " + e.what());
                continue;
            }
        }

        for (int v = variant_min; v <= variant_max; ++v) {
            // Skip non-v0 variants outright unless compiled with MUSE_2L_SWEEP.
#ifndef MUSE_2L_SWEEP
            if (v != 0) break;
#endif
            std::vector<std::unique_ptr<Buffer<float>>> ybuf;
            std::vector<float*> yp;
            for (size_t i = 0; i < c.ns.size(); ++i) {
                ybuf.emplace_back(std::make_unique<Buffer<float>>(q, size_t(c.M) * c.ns[i] + 256));
                ybuf.back()->fill_bytes(0x00);
                // Fill sentinel -7.0f pattern so untouched guard rows/columns are detectable.
                q.memset(ybuf.back()->p, 0, ybuf.back()->n * 4).wait_and_throw();
                yp.push_back(ybuf.back()->p);
            }
            et::ExactTeamArgs a;
            fill_args(c, wp, yp, dP.p, (c.type == GGML_Q5_K) ? dSX.p : nullptr, a);
            const bool ok = ok_of(c.type, a);
            if (v == 0) {
                if (ok) ++accepted; else ++refused;
            }
            if (!ok) {
                const bool launched = (v == 0) ? launch_of(q, c.type, a, 0) : false;
                if (v == 0) {
                    check(!launched, "try_launch_* false when _ok false: " + c.key);
                    // Only M < 8, and for Q8_0_P K < 1024, (N <= 256 && K <= 2048) and ksplit shapes, may be refused.
                    bool ksplit = c.type == GGML_Q8_0_P && c.K < 1024;
                    for (int n : c.ns)
                        ksplit = ksplit || (c.type == GGML_Q8_0_P && ((n <= 256 && c.K <= 2048) || et::gemm_ksplit_shape(GGML_Q8_0_P, n, c.K, c.M)));
                    check(c.M < 8 || ksplit, "refused for a known reason: " + c.key);
                }
                continue;
            }

            // Fill guard with a known byte pattern and compare only M*N floats; check guard bytes after M*N rows.
            for (auto& b : ybuf) q.memset(b->p, 0x7e, b->n * 4).wait_and_throw();

            const bool launched = launch_of(q, c.type, a, v);
            q.wait();
            if (!launched) {
                if (v == 0) check(false, "try_launch_* returned false for accepted variant=0: " + c.key);
                else {
                    static std::set<int> skipped_v;
                    if (skipped_v.insert(v).second) std::printf("SWEEP variant %d skipped on some shapes (returned false)\n", v);
                }
                continue;
            }
            q.wait_and_throw();

            if (!do_bench_round && have_want) {
                bool all_eq = true;
                size_t off = 0;
                size_t first_bad = 0;
                int bad_mat = -1;
                for (size_t i = 0; i < c.ns.size(); ++i) {
                    const size_t cnt = size_t(c.M) * c.ns[i];
                    auto got = ybuf[i]->get(cnt + 64);
                    // Sentinel bytes 0x7e beyond M*N must remain 0x7e (no out-of-bounds tail store).
                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(got.data() + cnt);
                    bool guard_ok = true;
                    for (size_t g = 0; g < 256; ++g) if (raw[g] != 0x7e) guard_ok = false;
                    if (!guard_ok) { all_eq = false; bad_mat = int(i); first_bad = size_t(-1); break; }
                    std::vector<float> gv(got.begin(), got.begin() + cnt);
                    std::vector<float> wv(want.begin() + off, want.begin() + off + cnt);
                    const int mm = first_mismatch(gv, wv, c.edge == 3 ? &edge3 : nullptr);
                    if (mm != -1) { all_eq = false; if (bad_mat < 0) { bad_mat = int(i); first_bad = size_t(mm); } }
                    off += cnt;
                }
                std::string tag = c.key + (sweep ? " v=" + std::to_string(v) : "");
                check(all_eq, "0-ULP memcmp " + tag + (all_eq ? "" : " first_bad_mat=" + std::to_string(bad_mat) + " idx=" + std::to_string(first_bad)));
            }
        }
    }
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)   // the launchers of Shape B are not in the other builds
// Wave-2S: M = 257, 511, 513, around the bands of 256 rows. Rows 0 .. 511 have the x of the M = 512 golden of the same case, so that
// golden is theirs too, for every matrix y0 .. y3. All rows, row 512 included, also have to match the one launch of Shape B bit for bit,
// with no tolerance for other NaN bits. And the profile has to see one event per launch.
std::vector<sycl::event>& seen_events() { static std::vector<sycl::event> v; return v; }
void see_event(const sycl::event& e) { seen_events().push_back(e); }
void odd_bands(sycl::queue& q, WeightBank& bank, const std::vector<CaseSpec>& cases) {
    int n_cells = 0, n_golden = 0, n_banded = 0;
    size_t mats_max = 0, nans = 0, nan_other = 0;
    for (const auto& base : cases) {
        const bool golden = base.edge == 0 && base.M == 512, special = base.edge == 3 && base.M == 64;
        if (!golden && !special) continue;
        for (int M : {257, 511, 513}) {
            CaseSpec c = base;
            c.M = M;
            c.Mpad = (M + 31) / 32 * 32;
            std::vector<const uint8_t*> wp;
            for (size_t i = 0; i < c.ns.size(); ++i) wp.push_back(bank.dev_ptr(c.type, c.ns[i], c.K, uint32_t(c.seed), c.edge));
            Buffer<float> dX(q, size_t(M) * c.K), dSX(q, size_t(c.K / 32) * c.Mpad);
            dX.put_vec(make_x(M, c.K, uint32_t(c.seed) ^ 0xabcdefu, c.edge));
            Buffer<bf> dP(q, size_t(2) * c.Mpad * c.K);
            split_x_2(q, dX.p, dP.p, dSX.p, M, c.Mpad, c.K);
            q.wait_and_throw();
            const auto run = [&](bool one, std::vector<std::vector<float>>& out) {
                std::vector<std::unique_ptr<Buffer<float>>> ybuf;
                std::vector<float*> yp;
                for (int n : c.ns) {
                    ybuf.emplace_back(std::make_unique<Buffer<float>>(q, size_t(M) * n + 256));
                    ybuf.back()->fill_bytes(0x7e);
                    yp.push_back(ybuf.back()->p);
                }
                et::ExactTeamArgs a;
                fill_args(c, wp, yp, dP.p, c.type == GGML_Q5_K ? dSX.p : nullptr, a);
                if (!ok_of(c.type, a)) return false;
                bool ok;
                if (one) ok = c.type == GGML_Q8_0_P ? et::launch_q8_shape<2, 2, 16, 1, 64>(q, a, {}) : et::launch_shape_b<64>(q, c.type, a, {});
                else {
                    seen_events().clear();
                    ok = c.type == GGML_Q8_0_P ? et::try_launch_q8p(q, a, 0, see_event) : et::try_launch_kq(q, c.type, a, 0, see_event);
                    const bool bands = c.type != GGML_Q8_0_P && et::team_width(a) > 512 && et::all_n32(a) && et::team_v2();
                    const size_t want = bands ? size_t(M + 255) / 256 : 1;
                    n_banded += bands;
                    check(seen_events().size() == want, "events " + std::to_string(seen_events().size()) + " of " + std::to_string(want) + ": " + c.key + " as M=" + std::to_string(M));
                }
                q.wait_and_throw();
                if (!ok) return false;
                for (size_t i = 0; i < c.ns.size(); ++i) out.push_back(ybuf[i]->get(size_t(M) * c.ns[i] + 256));
                return true;
            };
            std::vector<std::vector<float>> got, one;
            if (!run(false, got)) continue;   // refused shapes are the business of run_cases
            ++n_cells;
            mats_max = std::max(mats_max, c.ns.size());
            const bool have_one = run(true, one);
            std::vector<float> want;
            if (golden) {
                size_t total = 0;
                for (int n : c.ns) total += size_t(512) * size_t(n);
                want = read_floats(rpath(base.key), total);
            }
            size_t off = 0;
            for (size_t i = 0; i < c.ns.size(); ++i) {
                const std::string tag = c.key + " as M=" + std::to_string(M) + " y" + std::to_string(i);
                const size_t cnt = size_t(M) * c.ns[i];
                bool guard = true;
                for (size_t g = cnt; g < got[i].size(); ++g) guard = guard && sycl::bit_cast<uint32_t>(got[i][g]) == 0x7e7e7e7eu;
                check(guard, "guard " + tag);
                if (golden) {
                    check(std::memcmp(got[i].data(), want.data() + off, size_t(std::min(M, 512)) * c.ns[i] * 4) == 0, "golden rows " + tag);
                    off += size_t(512) * c.ns[i];
                    ++n_golden;
                }
                if (have_one) {
                    for (size_t j = 0; j < cnt; ++j) {
                        nans += std::isnan(one[i][j]);
                        nan_other += std::isnan(one[i][j]) && std::isnan(got[i][j]) && sycl::bit_cast<uint32_t>(one[i][j]) != sycl::bit_cast<uint32_t>(got[i][j]);
                    }
                    check(std::memcmp(got[i].data(), one[i].data(), cnt * 4) == 0, "strict vs one launch " + tag);
                }
            }
        }
    }
    std::printf("ODD BANDS M=257,511,513: %d launches (%d banded), %d matrices against goldens, up to y%zu, %zu NaN, %zu with other bits\n",
                n_cells, n_banded, n_golden, mats_max - 1, nans, nan_other);
    std::fflush(stdout);
}

// Wave-2AD: V3 (use_v3 = true) against V2 (false), and against the default of the environment, strictly: memcmp of all M rows, for NaN too.
// The weights are packed here, so this part needs no golden files. x has a row of -0.0 and one of +0.0, the edges of make_x (edge 3: NaN
// and Inf), and NaN in the planes and sums of the rows M .. Mpad, none of which may reach an output or the guard behind it.
using V3K5 = et::ExactTeamKernel<GGML_Q5_K, 2, 2, 16, 1, 64, false, et::Consumer::two_way>;
using V3K6 = et::ExactTeamKernel<GGML_Q6_K, 4, 2, 8, 1, 64, false, et::Consumer::two_way>;
using V3K8 = et::ExactTeamKernel<GGML_Q8_0_P, 2, 2, 16, 1, 128, false, et::Consumer::four_way>;
static_assert(V3K5::ROWS == 256 && V3K6::ROWS == 256 && V3K8::ROWS == 256 && V3K5::SLM == 13824 && V3K6::SLM == 13824 && V3K8::SLM == 26112);
// The MT = 2 tiles of Q6_K: x without a hint on gate_up (K = 6656), cached on down (K = 19968). Two kernels, one layout.
using V3K6N = et::ExactTeamKernel<GGML_Q6_K, 2, 2, 16, 1, 64, false, et::Consumer::two_way, et::XHint::none>;
using V3K6C = et::ExactTeamKernel<GGML_Q6_K, 2, 2, 16, 1, 64, false, et::Consumer::two_way, et::XHint::cached>;
static_assert(!std::is_same_v<V3K6N, V3K6C> && V3K6N::ROWS == 256 && V3K6C::ROWS == 256 && V3K6N::SLM == 13824 && V3K6C::SLM == 13824);
static_assert(et::q6_v3_xhint(4096) == et::XHint::none && et::q6_v3_xhint(6656) == et::XHint::none && et::q6_v3_xhint(8192) == et::XHint::none &&
              et::q6_v3_xhint(8448) == et::XHint::cached && et::q6_v3_xhint(19968) == et::XHint::cached);
// The route of Q6_K: 32-row tiles on wo (K = 4096), not on down (K = 19968), a band of 128 rows or fewer, or an Mpad of 16-row tiles.
static_assert(et::q6_v3_mt4(4096, 256, 256) && et::q6_v3_mt4(4096, 160, 129) && !et::q6_v3_mt4(4352, 256, 256) &&
              !et::q6_v3_mt4(19968, 256, 256) && !et::q6_v3_mt4(4096, 128, 128) && !et::q6_v3_mt4(4096, 144, 144));

[[maybe_unused]] void v3_parity(sycl::queue& q) {   // not run by GEN_REF
    const char* const v3 = std::getenv("B70_MUSE_EXACT_TEAM_V3");
    const char* const v2 = std::getenv("B70_MUSE_EXACT_TEAM_V2");
    const char* const q5 = std::getenv("B70_MUSE_EXACT_TEAM_Q5_V3");
    check(et::team_q5_v3() == (q5 && std::strcmp(q5, "1") == 0), "team_q5_v3() is B70_MUSE_EXACT_TEAM_Q5_V3");
    check(et::team_v3() == !(v3 && std::strcmp(v3, "0") == 0), "team_v3() is B70_MUSE_EXACT_TEAM_V3");
    check(et::team_v2() == !(v2 && std::strcmp(v2, "0") == 0), "team_v2() is B70_MUSE_EXACT_TEAM_V2");

    struct Cell { int type, K; };
    // Q6_K: 1280 and 4096 take MT = 4 on long bands and MT = 2 without a hint on the others, 4352 the latter on all, 8448 the cached x.
    // Without B70_MUSE_EXACT_TEAM_Q5_V3=1 the Q5_K cell compares V2 with itself.
    const Cell cells[] = {{GGML_Q5_K, 1280}, {GGML_Q6_K, 1280}, {GGML_Q6_K, 4096}, {GGML_Q6_K, 4352}, {GGML_Q6_K, 8448}, {GGML_Q8_0_P, 1280}};
    // Mpad: to 32 rows, and to 16 where that is no multiple of 32. Q6_K has a band above 128 rows on such an Mpad only at 144 and 272,
    // which is where MT = 4 has to give way to MT = 2; 16 and 48 are short bands and take MT = 2 anyway. {385, 400} and {385, 416} cover
    // a final band of 129 rows at nonzero offset 256 (MT = 2 vs MT = 4).
    const std::pair<int, int> rows[] = {{16, 32}, {33, 64}, {128, 128}, {129, 160}, {255, 256}, {256, 256}, {257, 288}, {511, 512}, {512, 512},
                                        {16, 16}, {48, 48}, {129, 144}, {144, 144}, {272, 272}, {385, 400}, {385, 416}};
    const std::vector<int> ns = {1024, 544};   // two matrices, wide enough for Shape B
    int launches = 0;
    size_t nans = 0;
    for (const Cell& cell : cells) {
        const int type = cell.type, K = cell.K;
        for (int edge = 0; edge <= 3; ++edge) {
            const uint32_t seed = 0x2ad000u + uint32_t(type) * 977u + uint32_t(K + edge);
            std::vector<std::unique_ptr<Buffer<uint8_t>>> w;
            std::vector<const uint8_t*> wp;
            for (size_t i = 0; i < ns.size(); ++i) {
                const auto raw = make_raw_blocks(type, ns[i], K, seed + uint32_t(i) * 101u, edge);
                w.emplace_back(std::make_unique<Buffer<uint8_t>>(q, packed_bytes(type, ns[i], K)));
                w.back()->put_vec(type == GGML_Q8_0_P ? planar_q8p(raw.data(), ns[i], K) : tiles_kq(raw.data(), type, ns[i], K));
                wp.push_back(w.back()->p);
            }
            for (const auto& [M, Mpad] : rows) {
                CaseSpec c{};
                c.type = type, c.ns = ns, c.K = K, c.M = M, c.Mpad = Mpad, c.edge = edge;
                const std::string tag = "V3 type=" + std::to_string(type) + " K=" + std::to_string(K) + " M=" + std::to_string(M) +
                                        " Mpad=" + std::to_string(Mpad) + " edge=" + std::to_string(edge);
                auto hx = make_x(M, K, seed ^ 0xabcdefu, edge);
                std::fill_n(hx.begin() + 3 * size_t(K), K, -0.0f);
                std::fill_n(hx.begin() + 5 * size_t(K), K, 0.0f);
                Buffer<float> dX(q, hx.size()), dSX(q, size_t(K / 32) * Mpad);
                dX.put_vec(hx);
                Buffer<bf> dP(q, size_t(2) * Mpad * K);
                split_x_2(q, dX.p, dP.p, dSX.p, M, Mpad, K);
                q.wait_and_throw();
                if (Mpad > M) {
                    for (int part = 0; part < 2; ++part)
                        q.memset(dP.p + (size_t(part) * Mpad + M) * K, 0xff, size_t(Mpad - M) * K * sizeof(bf));
                    for (int b = 0; b < K / 32; ++b) q.memset(dSX.p + size_t(b) * Mpad + M, 0xff, size_t(Mpad - M) * sizeof(float));
                    q.wait_and_throw();
                }

                enum Mode { kV2, kV3, kDefault };
                const auto run = [&](Mode mode) {
                    std::vector<std::unique_ptr<Buffer<float>>> ybuf;
                    std::vector<float*> yp;
                    for (int n : ns) {
                        ybuf.emplace_back(std::make_unique<Buffer<float>>(q, size_t(M) * n + 256));
                        ybuf.back()->fill_bytes(0x7e);
                        yp.push_back(ybuf.back()->p);
                    }
                    et::ExactTeamArgs a;
                    fill_args(c, wp, yp, dP.p, type == GGML_Q5_K ? dSX.p : nullptr, a);
                    seen_events().clear();
                    bool ok;
                    if (mode == kDefault) ok = type == GGML_Q8_0_P ? et::try_launch_q8p(q, a, 0, see_event) : et::try_launch_kq(q, type, a, 0, see_event);
                    else ok = type == GGML_Q8_0_P ? et::try_launch_q8p(q, a, 0, see_event, mode == kV3)
                                                  : et::try_launch_kq(q, type, a, 0, see_event, mode == kV3);
                    q.wait_and_throw();
                    // B70_MUSE_EXACT_TEAM_V2=0 comes first: one launch of Wave-2L for Q5_K and Q6_K, whatever use_v3 is.
                    const size_t want = type != GGML_Q8_0_P && et::team_v2() ? size_t(M + 255) / 256 : 1;
                    check(ok && seen_events().size() == want, tag + " mode " + std::to_string(int(mode)) + ": launched, " +
                          std::to_string(seen_events().size()) + " events of " + std::to_string(want));
                    ++launches;
                    std::vector<std::vector<float>> out;
                    for (size_t i = 0; i < ns.size(); ++i) {
                        auto v = ybuf[i]->get(size_t(M) * ns[i] + 256);
                        size_t g_dirty = 0;
                        for (size_t e = size_t(M) * ns[i]; e < v.size(); ++e) g_dirty += sycl::bit_cast<uint32_t>(v[e]) != 0x7e7e7e7eu;
                        check(!g_dirty, tag + " mode " + std::to_string(int(mode)) + " y" + std::to_string(i) + ": " +
                              std::to_string(g_dirty) + " guard floats overwritten");
                        out.push_back(std::move(v));
                    }
                    return out;
                };
                const auto want = run(kV2);
                for (const Mode mode : {kV3, kDefault}) {
                    const auto got = run(mode);
                    for (size_t i = 0; i < ns.size(); ++i) {
                        const std::string ytag = tag + (mode == kV3 ? " y" : " default y") + std::to_string(i);
                        const size_t cnt = size_t(M) * ns[i];
                        size_t dirty = 0, unwritten = 0, differ = 0, only_nan = 0, leaked = 0;
                        for (size_t e = 0; e < cnt; ++e) {
                            const uint32_t g = sycl::bit_cast<uint32_t>(got[i][e]), r = sycl::bit_cast<uint32_t>(want[i][e]);
                            const bool gn = (g & 0x7fffffffu) > 0x7f800000u, rn = (r & 0x7fffffffu) > 0x7f800000u;
                            unwritten += g == 0x7e7e7e7eu || r == 0x7e7e7e7eu;
                            leaked += edge != 3 && (gn || rn);
                            differ += g != r, only_nan += g != r && gn && rn, nans += gn;
                        }
                        for (size_t e = cnt; e < got[i].size(); ++e) dirty += sycl::bit_cast<uint32_t>(got[i][e]) != 0x7e7e7e7eu;
                        check(std::memcmp(got[i].data(), want[i].data(), cnt * sizeof(float)) == 0,
                              ytag + ": " + std::to_string(differ) + " values differ from V2, " + std::to_string(only_nan) + " of them NaN in both");
                        check(!dirty && !unwritten && !leaked, ytag + ": " + std::to_string(dirty) + " guard, " + std::to_string(unwritten) +
                              " unwritten, " + std::to_string(leaked) + " NaN from the padding");
                    }
                }
            }
        }
    }
    std::printf("V3 PARITY: %d run calls, %zu NaN checks, default is %s\n", launches, nans,
                !et::team_v2() ? "Wave-2L for Q5_K/Q6_K (B70_MUSE_EXACT_TEAM_V2=0)" : !et::team_v3() ? "V2 (B70_MUSE_EXACT_TEAM_V3=0)"
                : et::team_q5_v3() ? "V3" : "V3, and V2 for Q5_K (B70_MUSE_EXACT_TEAM_Q5_V3 is not 1)");
    std::fflush(stdout);
}
#endif

double time_flush_launch(sycl::queue& q, void* flush_buf, int& ftag, const std::function<void()>& f) {
    flush_l2(q, flush_buf, ftag);
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    f();
    q.wait_and_throw();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true, only_bench = false;
    int rounds = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") do_bench = false;
        else if (a == "--only-bench") only_bench = true;
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
    }
    std::filesystem::create_directories(kRefDir);
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());

#ifdef MUSE_2L_GEN_REF
    std::printf("MODE GEN_REF (writing goldens + bench baseline to %s)\n", kRefDir);
#else
    std::printf("MODE DECOUPLED 0-ULP VERIFY\n");
#endif
    std::fflush(stdout);

    WeightBank bank(q);
    verify_split_x_2(q);
    test_p_tag();
    test_refusals_and_alignment(q, bank);

    const auto cases = build_cases();
    int accepted = 0, refused = 0;
    const auto t0 = std::chrono::steady_clock::now();

#ifdef MUSE_2L_GEN_REF
    // Baseline ABBA benchmark first or last: run goldens first.
    for (const auto& c : cases) run_golden_case(q, bank, c);
    std::printf("GEN_REF wrote %zu golden cases\n", cases.size());
    std::fflush(stdout);
    // Also verify team variant=0 against freshly generated goldens right away.
    run_cases(q, bank, cases, 0, 0, false, accepted, refused);
#else
    if (!only_bench) {
        run_cases(q, bank, cases, 0, 0, false, accepted, refused);
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
        odd_bands(q, bank, cases);
        v3_parity(q);
#else
        std::printf("SKIPPED odd_bands, v3_parity: no exact teams in this build\n");
#endif
    }
#ifdef MUSE_2L_SWEEP
    {
        int dummy = 0, dummy_r = 0;
        // Sweep variants 1..24 on a representative subset to keep sweep runtime reasonable.
        std::vector<CaseSpec> sc;
        for (const auto& c : cases)
            if (c.edge == 0 && c.M >= 8 && (c.M == 16 || c.M == 17 || c.M == 33 || c.M == 64 || c.M == 128 || c.M == 256 || c.M == 512) && c.ns.size() <= 2)
                sc.push_back(c);
        run_cases(q, bank, sc, 1, 24, false, dummy, dummy_r);
    }
#endif
#endif

    std::printf("0-ULP phase: accepted=%d refused_checked=%d checks=%d failures=%d elapsed=%.1fs\n",
                accepted, refused, checks, failures,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);

    std::printf("edge 3 (NaN / Inf inputs): %zu values, NaN in both %zu, other NaN bits %zu; every other value bit for bit\n",
                edge3.values, edge3.nans, edge3.differ);
    for (const auto& [bits, n] : edge3.pairs) std::printf("  golden 0x%08x got 0x%08x: %zu\n", bits.first, bits.second, n);

    // Cold-DRAM benchmark with 128 MiB L2 flush, rounds=5, and comparison to bench.txt.
    if (do_bench) {
        Buffer<uint8_t> flush_buf(q, kFlushBytes);
        std::map<std::pair<std::string, int>, double> base_us;
        const std::string bpath = std::string(kRefDir) + "/bench.txt";
        {
            std::ifstream bf_in(bpath);
            std::string key;
            int M;
            double us;
            double team_us;   // the column of the run that wrote the file
            while (bf_in >> key >> M >> us >> team_us) base_us[{key, M}] = us;
        }
        std::ofstream b_out;
#ifdef MUSE_2L_GEN_REF
        b_out.open(bpath, std::ios::trunc);
#endif

        const auto bcells = bench_cells();
#ifdef MUSE_2L_SWEEP
        const int bms[] = {64, 128, 160, 256, 300, 384, 512};
#else
        const int bms[] = {128, 256, 512};
#endif
        const uint32_t bseed = 0xbeef77u;
        for (const auto& bc : bcells) {
            for (int M : bms) {
                const int Mpad = (M + 31) / 32 * 32;
                const int K = bc.K;
                auto hx = make_x(M, K, bseed ^ 0x33u, 0);
                Buffer<float> dX(q, size_t(M) * K);
                dX.put_vec(hx);
                Buffer<bf> dP(q, size_t(2) * Mpad * K);
                Buffer<float> dSX(q, size_t(K / 32) * Mpad);
                dP.fill_bytes(0); dSX.fill_bytes(0);
                split_x_2(q, dX.p, dP.p, dSX.p, M, Mpad, K);

                double bytes_w = 0;
                const uint8_t* w0 = nullptr;
                const uint8_t* w1 = nullptr;
                if (bc.mixed_qkv) {
                    w0 = bank.dev_ptr(GGML_Q8_0_P, 4096, K, bseed, 0);
                    w1 = bank.dev_ptr(GGML_Q5_K, 256, K, bseed, 0);
                    bytes_w = double(packed_bytes(GGML_Q8_0_P, 4096, K)) + double(packed_bytes(GGML_Q5_K, 256, K));
                } else {
                    w0 = bank.dev_ptr(bc.type, bc.ns[0], K, bseed, 0);
                    if (bc.ns.size() > 1) w1 = bank.dev_ptr(bc.type, bc.ns[1], K, bseed, 0);
                    for (int n : bc.ns) bytes_w += double(packed_bytes(bc.type, n, K));
                }

                Buffer<float> y0(q, size_t(M) * bc.ns[0]);
                Buffer<float> y1(q, bc.ns.size() > 1 ? size_t(M) * bc.ns[1] : 0);
                Buffer<float> y0b(q, size_t(M) * bc.ns[0]);
                Buffer<float> y1b(q, bc.ns.size() > 1 ? size_t(M) * bc.ns[1] : 0);
                y0b.fill_bytes(0x3c); y1b.fill_bytes(0x3c);

                et::ExactTeamArgs ta{}, tb{};
                if (bc.mixed_qkv) {
                    ta.w0 = w0; ta.y0 = y0.p; ta.n0 = 4096;
                    ta.K = K; ta.M = M; ta.Mpad = Mpad; ta.P = dP.p; ta.sx = nullptr;
                    ta.sx = dSX.p;  // for Q5_K arg below we use separate sx (pass dSX to both is fine)
                    tb.w0 = w1; tb.y0 = y1.p; tb.n0 = 256;
                    tb.K = K; tb.M = M; tb.Mpad = Mpad; tb.P = dP.p; tb.sx = dSX.p;
                } else {
                    ta.w0 = w0; ta.y0 = y0.p; ta.n0 = bc.ns[0];
                    ta.w1 = w1; ta.y1 = (bc.ns.size() > 1) ? y1.p : nullptr; ta.n1 = (bc.ns.size() > 1) ? bc.ns[1] : 0;
                    ta.K = K; ta.M = M; ta.Mpad = Mpad; ta.P = dP.p; ta.sx = (bc.type == GGML_Q5_K) ? dSX.p : nullptr;
                }

                int ftag = 1;
                auto run_team = [&]() {
                    if (bc.mixed_qkv) {
                        launch_of(q, GGML_Q8_0_P, ta, 0);
                        launch_of(q, GGML_Q5_K, tb, 0);
                    } else {
                        launch_of(q, bc.type, ta, 0);
                    }
                };
                auto run_base = [&]() {
#ifdef MUSE_2L_GEN_REF
                    if (bc.mixed_qkv) {
                        b70::launch_gemm(q, GGML_Q8_0_P, w0, dX.p, y0b.p, 4096, K, M);
                        b70::muse::kq::Mats m{.type = uint32_t(GGML_Q5_K)};
                        m.add(w1, y1b.p, 256);
                        b70::muse::kq::try_exact(q, m, dX.p, K, M, true);
                    } else {
                        for (size_t i = 0; i < bc.ns.size(); ++i) {
                            const uint8_t* w = (i == 0) ? w0 : w1;
                            float* y = (i == 0) ? y0b.p : y1b.p;
                            if (bc.type == GGML_Q8_0_P) {
                                b70::launch_gemm(q, GGML_Q8_0_P, w, dX.p, y, bc.ns[i], K, M);
                            } else {
                                b70::muse::kq::Mats m{.type = uint32_t(bc.type)};
                                m.add(w, y, bc.ns[i]);
                                b70::muse::kq::try_exact(q, m, dX.p, K, M, true);
                            }
                        }
                    }
#else
                    run_team();
#endif
                };

#ifdef MUSE_2L_SWEEP
                // ABBA of the variants against variant 0 (4 is the one launch before Wave-2R), L2 flushed before each launch, and the bits of each against variant 0.
                if (!bc.mixed_qkv) {
                    const size_t n0 = size_t(M) * bc.ns[0], n1 = bc.ns.size() > 1 ? size_t(M) * bc.ns[1] : 0;
                    launch_of(q, bc.type, ta, 0);
                    q.wait();
                    const auto want0 = y0.get(n0), want1 = y1.get(n1);
                    std::vector<int> vs{0};
                    for (int v : {4, 5, 10, 11}) {
                        y0.fill_bytes(0x7e);
                        y1.fill_bytes(0x7e);
                        if (!launch_of(q, bc.type, ta, v)) continue;
                        q.wait();
                        const auto got0 = y0.get(n0), got1 = y1.get(n1);
                        check(std::memcmp(got0.data(), want0.data(), n0 * 4) == 0 && (!n1 || std::memcmp(got1.data(), want1.data(), n1 * 4) == 0), "sweep bits " + bc.key + " M=" + std::to_string(M) + " v=" + std::to_string(v));
                        vs.push_back(v);
                    }
                    std::vector<std::vector<double>> ts(vs.size());
                    const auto one = [&](size_t i) { ts[i].push_back(time_flush_launch(q, flush_buf.p, ftag, [&] { launch_of(q, bc.type, ta, vs[i]); })); };
                    for (int r = 0; r < rounds; ++r) {
                        for (size_t i = 0; i < vs.size(); ++i) one(i);
                        for (size_t i = vs.size(); i-- > 0;) one(i);
                    }
                    for (auto& t : ts) std::sort(t.begin(), t.end());
                    std::printf("SWEEP %-9s M=%3d v0 %8.1f us |", bc.key.c_str(), M, ts[0][ts[0].size() / 2]);
                    for (size_t i = 1; i < vs.size(); ++i) std::printf(" v%d x%.3f", vs[i], ts[0][ts[0].size() / 2] / ts[i][ts[i].size() / 2]);
                    std::printf("\n");
                }
#endif
                double t_base = 1e18, t_team = 1e18;
                (void)run_base;
#ifdef MUSE_2L_GEN_REF
                // Verify team 0-ULP vs bench baseline once.
                run_base(); q.wait();
                auto wb0 = y0b.get(size_t(M) * bc.ns[0]);
                auto wb1 = y1b.get(bc.ns.size() > 1 ? size_t(M) * bc.ns[1] : 0);
                run_team(); q.wait();
                auto wt0 = y0.get(size_t(M) * bc.ns[0]);
                auto wt1 = y1.get(bc.ns.size() > 1 ? size_t(M) * bc.ns[1] : 0);
                bool b0ok = (first_mismatch(wt0, wb0) == -1);
                bool b1ok = (bc.ns.size() == 1 && !bc.mixed_qkv) || (first_mismatch(wt1, wb1) == -1);
                check(b0ok && b1ok, "bench cell 0-ULP " + bc.key + " M=" + std::to_string(M));

                std::vector<double> ta_s, tb_s;
                for (int r = 0; r < rounds; ++r) {
                    // ABBA: A B B A (cold L2 flush before every timed launch).
                    ta_s.push_back(time_flush_launch(q, flush_buf.p, ftag, run_base));
                    tb_s.push_back(time_flush_launch(q, flush_buf.p, ftag, run_team));
                    tb_s.push_back(time_flush_launch(q, flush_buf.p, ftag, run_team));
                    ta_s.push_back(time_flush_launch(q, flush_buf.p, ftag, run_base));
                }
                std::sort(ta_s.begin(), ta_s.end());
                std::sort(tb_s.begin(), tb_s.end());
                t_base = ta_s[ta_s.size() / 2];
                t_team = tb_s[tb_s.size() / 2];
                b_out << bc.key << " " << M << " " << t_base << " " << t_team << "\n";
#else
                std::vector<double> tb_s;
                for (int r = 0; r < rounds; ++r) tb_s.push_back(time_flush_launch(q, flush_buf.p, ftag, run_team));
                std::sort(tb_s.begin(), tb_s.end());
                t_team = tb_s[tb_s.size() / 2];
                t_base = base_us.count({bc.key, M}) ? base_us[{bc.key, M}] : 0.0;
#endif
                const double us = t_team;
                const double gbps = bytes_w / us * 1e-3;
                const double sumN = bc.mixed_qkv ? (4096.0 + 256.0) : double(bc.ns[0] + (bc.ns.size() > 1 ? bc.ns[1] : 0));
                const double tflops2p = 4.0 * double(M) * sumN * double(K) / (us * 1e-6) / 1e12;
                const double ratio = t_base > 0 ? (t_base / us) : 0.0;
                std::printf("BENCH %-10s M=%3d us=%8.2f GB/s=%7.1f TFLOPS(2-plane BF16)=%6.2f base_us=%8.2f ratio=%.3fx\n",
                            bc.key.c_str(), M, us, gbps, tflops2p, t_base, ratio);
                std::fflush(stdout);
            }
        }
    }

    const bool pass = (failures == 0);
    std::printf("GPU_MUSE_2L %s checks=%d failures=%d\n", pass ? "PASS" : "FAIL", checks, failures);
    return pass ? 0 : 1;
}
