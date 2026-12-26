// Muse Glimmer 1.5 on one B70, wave 2I: cache hints of the weight loads, the head with its greedy pick in one launch, the norm of the head
// fused into the last layer, and token_embd in host memory (B70_MUSE_HOST_EMBED).
//   host     sizes, refusals and the gathered rows of the host table
//   embed    host rows through the staging buffer against launch_embed_lookup on the full table, bit for bit
//   norm     PostNormKernel<ToScratch> against post norm + residual, RMSNorm and rounding as three launches, bit for bit
//   tanh     every float: the bounds behind kq::kNear and kq::kTanhOne
//   argmax   kq::try_head_argmax against the head and launch_gemma4_softcap_argmax: ties, saturation, Inf, NaN
//   hints    every cache hint gives the same bits
//   sweep_*  hints and splits of K. Each arm walks through at least 96 MiB of weights that differ, behind a flushed L2, and a rate of
//            580 GB/s or more fails: then the weights did not come from the DRAM, or the bytes are counted wrongly
//   (no flag)    everything. The last line is GPU_MUSE_2I PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
// -DW2I_PARTS=<sum> builds some of it: 1 host, embed and norm, 2 tanh and argmax, 4 kq hints, 8 q8p hints. All data is synthetic.
#ifndef W2I_PARTS
#define W2I_PARTS 15
#endif
#if W2I_PARTS & 1
#include "../src/models/muse_glimmer_graph.hpp"
#endif
#include "../src/models/muse_glimmer_kq_int8.hpp"
#include "../src/models/muse_glimmer_q8p_int8.hpp"
#include "../src/models/gemma4_softcap_argmax.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mu = b70::muse;
namespace kq = b70::muse::kq;
namespace q8p = b70::muse::q8p;
using namespace b70;

namespace {
int checks = 0, failures = 0, stages = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
std::vector<float> normals(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    float* const p = v.data();
    parallel(256, [=](size_t t) { for (size_t i = t * n / 256; i < (t + 1) * n / 256; ++i) p[i] = normal(mix(seed) + uint32_t(i)); });
    return v;
}

[[maybe_unused]] constexpr int kE = 6656, kWo = 4096, kQkv = 4608, kFf = 19968, kHead = 202048;
constexpr size_t kFlush = size_t(128) << 20;
struct Options {
    bool bench = true;
    int rounds = 5;
    std::string only;
};
template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("Buffer::put");
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};
template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)); }
const char* type_name(uint32_t type) { return type == GGML_Q5_K ? "Q5_K" : type == GGML_Q6_K ? "Q6_K" : "Q8_0_P"; }
size_t weight_bytes(uint32_t type, int N, int K) { return type == GGML_Q8_0_P ? q8p::weight_bytes(N, K) : kq::weight_bytes(type, N, K); }
kq::Args int8_args(const kq::Mats& m, const void* scratch, int K, int M) {
    kq::Args a = kq::args(m, K, M);
    a.x = static_cast<const int8_t*>(scratch), a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K), a.pad = kq::pad32(M);
    return a;
}
[[maybe_unused]] kq::Mats one(uint32_t type, const uint8_t* w, float* y, int N) {
    kq::Mats m{.type = type};
    m.add(w, y, N);
    return m;
}

// ---- weights --------------------------------------------------------------------------------------------------------------
// Random bits with finite scales, in the layout that the kernels read: no two tiles alike, and nothing that the memory could compress.
// Written on the host, so a matrix is what these bytes mean at its place. A 16-row band is K / 256 tiles.
void fill(uint32_t type, uint8_t* p, size_t bytes, uint32_t seed) {
    parallel(bytes / 4096 + 1, [=](size_t c) {
        for (size_t i = c * 4096; i + 4 <= std::min(bytes, (c + 1) * 4096); i += 4) {
            uint32_t v = mix(seed * 0x9e3779b9u + uint32_t(i / 4)) ^ uint32_t(i >> 34);
            if (type == GGML_Q8_0_P) v &= 0xbfffbfffu;   // the scales lie anywhere, by the shape: FP16 without the top exponent bit
            std::memcpy(p + i, &v, 4);
        }
    });
    if (type == GGML_Q8_0_P) return;
    const size_t words = type == GGML_Q5_K ? kq::Q5::WORDS : kq::Q6::WORDS, tiles = bytes / (words * 4);
    parallel(tiles, [=](size_t t) {
        uint8_t* const tile = p + t * words * 4;
        for (int r = 0; r < 16; ++r) {
            const uint32_t s = mix(seed + uint32_t(t * 16) + uint32_t(r));
            const auto half = [&](uint32_t salt, bool sign) {   // 3.8e-4 .. 4e-3
                return uint16_t(0x0e00u + (mix(s ^ salt) & 0x0bffu) + (sign && (mix(s ^ salt) & 0x4000u) ? 0x8000u : 0u));
            };
            const uint16_t d[2] = {half(0x5555u, true), half(0x7777u, false)};
            if (type == GGML_Q5_K) std::memcpy(tile + r * 4, d, 4);           // dword 0 of the blocks: scale and minimum
            else std::memcpy(tile + 832 * 4 + r * 2, d, 2);                   // behind the 52 whole dwords
        }
    });
}
struct Pool {   // any run of bands is a matrix with this K
    uint32_t type;
    Buffer<uint8_t> w;
    Pool(sycl::queue& q, uint32_t type, size_t bytes, uint32_t seed) : type(type), w(q, (bytes + 63) / 64 * 64) {
        std::vector<uint8_t> h(w.n);
        fill(type, h.data(), h.size(), seed);
        w.put(h);
    }
};

// ---- timing ---------------------------------------------------------------------------------------------------------------
constexpr double kMostRate = 580.0;   // GB/s. The memory has 608
constexpr size_t kColdSet = size_t(96) << 20;
struct Arm {
    std::string name;
    std::function<void(int copy)> run;
};
[[maybe_unused]] void bench(sycl::queue& q, uint8_t* flush, const std::string& cell, const std::vector<Arm>& arms, int copies, size_t bytes, int rounds) {
    check(size_t(copies) * bytes >= kColdSet, cell + ": the working set is too small");
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int c = 0; c < copies; ++c) arms[a].run(c);
            q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / copies);
        }
    double first = 0;
    for (int a = 0; a < n; ++a) {
        auto& v = t[a];
        std::sort(v.begin(), v.end());
        const double us = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2, rate = double(bytes) / us * 1e-3;
        if (!a) first = us;
        std::printf("BENCH %-26s %-12s %9.1f us %7.1f GB/s  x%.3f  (min %.1f)\n", cell.c_str(), arms[a].name.c_str(), us, rate, first / us, v.front());
        check(rate < kMostRate, cell + " " + arms[a].name + " reads faster than the memory: " + std::to_string(rate) + " GB/s");
    }
    std::fflush(stdout);
}
[[maybe_unused]] int copies_for(size_t bytes) { return int(std::max<size_t>(3, (kColdSet + bytes - 1) / bytes)); }


namespace es = sycl::ext::intel::esimd;
constexpr float kCap = 20.0f;

#if W2I_PARTS & 1
// ---- host, embed, norm ------------------------------------------------------------------------------------------------------
void host_tests() {
    ModelConfig cfg{};
    cfg.arch = "muse-glimmer", cfg.n_layers = 52, cfg.n_embd = kE, cfg.n_ff = kFf, cfg.n_heads = 32, cfg.n_kv_heads = 2, cfg.vocab_size = kHead;
    cfg.head_dim = cfg.head_dim_swa = 128, cfg.swa_window = 2048;
    const mu::Layout shard = mu::layout(cfg, 1, 0);
    const size_t row = ggml_row_bytes(GGML_Q8_0, kE);
    check(row == 7072 && row * size_t(kHead) == 1428883456u, "the Q8_0 table has 1,428,883,456 bytes");
    check(mu::shard_bytes(cfg, shard, 1, 0) - mu::shard_bytes(cfg, shard, 1, 0, false, true) == ggml_row_bytes(GGML_Q4_K, kE) * size_t(kHead), "shard_bytes(cfg) without the table");
    check(mu::host_embed_bytes(row) == size_t(mu::kPrefill) * (7072 + 4), "what the card holds instead");
    if (const char* path = std::getenv("W2I_GGUF")) {   // header only
        const GGUFFile file(path);
        const mu::Layout s = mu::layout(file.cfg, 1, 0);
        const size_t delta = mu::shard_bytes(file, s, 1, 0, true) - mu::shard_bytes(file, s, 1, 0, true, true);
        std::printf("NUM  shard_bytes of the model: %zu bytes less, logit_scale %.6g\n", delta, double(file.cfg.logit_scale));
        check(delta == 1428883456u, "shard_bytes(file) without the table");
    } else std::printf("SKIPPED shard_bytes on a real header: W2I_GGUF is not set\n");
    check(mu::host_embed_ok(true, 1, GGML_Q8_0, kE, row), "the model's table is taken");
    check(!mu::host_embed_ok(false, 1, GGML_Q8_0, kE, row), "off by default");
    for (int tp : {2, 4}) check(!mu::host_embed_ok(true, tp, GGML_Q8_0, kE, row), "one card only");
    for (uint32_t t : {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_F32}) check(!mu::host_embed_ok(true, 1, t, kE, row), "Q8_0 only");
    check(!mu::host_embed_ok(true, 1, GGML_Q8_0, kE, row + 2) && !mu::host_embed_ok(true, 1, GGML_Q8_0, kE + 16, row), "whole rows");
    const char* name = "B70_MUSE_HOST_EMBED";
    unsetenv(name), check(!env_flag(name, false), "unset is off");
    setenv(name, "1", 1), check(env_flag(name, false), "1 is on");
    setenv(name, "0", 1), check(!env_flag(name, false), "0 is off");
    unsetenv(name);
}
void embed_tests(sycl::queue& q) {
    const int vocab = 4096;
    const size_t row = ggml_row_bytes(GGML_Q8_0, kE);
    std::vector<uint8_t> table(row * vocab);
    uint8_t* const t = table.data();
    parallel(table.size() / 34, [=](size_t b) {
        const uint16_t d = uint16_t(mix(uint32_t(b)) & 0xbbffu);   // finite, subnormals among them
        std::memcpy(t + b * 34, &d, 2);
        for (int i = 0; i < 32; ++i) t[b * 34 + 2 + size_t(i)] = uint8_t(mix(uint32_t(b * 32 + size_t(i)) ^ 0x5a5a5a5au));
    });
    Buffer<uint8_t> full(q, table.size()), stage(q, size_t(mu::kPrefill) * row);
    Buffer<int32_t> ids(q, mu::kPrefill), iota(q, mu::kPrefill);
    Buffer<float> x(q, size_t(mu::kPrefill) * kE);
    full.put(table);
    std::vector<int32_t> n(mu::kPrefill);
    for (int i = 0; i < mu::kPrefill; ++i) n[size_t(i)] = i;
    iota.put(n);
    std::vector<uint8_t> tmp(stage.n);
    for (int M : {1, 2, 8, 9, 16, 32, 257, int(mu::kPrefill)}) {
        std::vector<int32_t> tok(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) tok[size_t(i)] = i % 7 == 3 ? 0 : i % 11 == 5 ? -1 : int32_t(mix(uint32_t(i + M)) % uint32_t(vocab));
        ids.put(tok);
        q.memset(x.p, 0xff, x.n * 4);
        launch_embed_lookup(q, GGML_Q8_0, full.p, ids.p, x.p, M, kE, 1.0f, InlineTokens8{});
        const auto want = x.get(x.n);
        q.memset(x.p, 0xff, x.n * 4);
        mu::gather_embed_rows(table.data(), row, vocab, tok.data(), M, tmp.data());
        q.memcpy(stage.p, tmp.data(), size_t(M) * row).wait_and_throw();
        launch_embed_lookup(q, GGML_Q8_0, stage.p, iota.p, x.p, M, kE, 1.0f, InlineTokens8{});
        check(same_bytes(x.get(x.n), want), "host rows against the full table, M=" + std::to_string(M));
    }
    const int32_t out[3] = {vocab, -5, 2147483647};
    mu::gather_embed_rows(table.data(), row, vocab, out, 3, tmp.data());
    check(std::all_of(tmp.begin(), tmp.begin() + long(3 * row), [](uint8_t v) { return v == 0; }), "tokens outside the table give zeros");
}
void norm_tests(sycl::queue& q) {
    Buffer<float> x(q, size_t(32) * kE), pm(q, size_t(32) * kE), post(q, kE), out(q, kE);
    Buffer<uint8_t> act(q, kq::scratch_bytes(32, kE));
    const auto x0 = normals(x.n, 51), p0 = normals(pm.n, 52);
    post.put(normals(kE, 53)), out.put(normals(kE, 54));
    for (int M : {2, 5, 8, 15, 16, 17, 32}) {
        q.memset(act.p, 0x33, act.n), x.put(x0), pm.put(p0);
        launch_gemma4_ple_post_norm_add_scale(q, x.p, pm.p, post.p, nullptr, M, kE, mu::kPostNormEps);
        launch_rmsnorm(q, x.p, out.p, pm.p, M, kE, 1e-5f);
        kq::launch_quant(q, pm.p, act.p, M, kE);
        const auto wx = x.get(x.n);
        const auto wa = act.get(act.n);
        q.memset(act.p, 0x33, act.n), x.put(x0), pm.put(p0);
        const mu::normfast::PostNorm a{x.p, pm.p, post.p, mu::kPostNormEps, out.p, M, kE, 1e-5f};
        check(mu::normfast::try_post_norm_kq_quant(q, a, act.p, act.n), "fused head norm taken");
        check(same_bytes(x.get(x.n), wx) && same_bytes(act.get(act.n), wa), "fused head norm against three launches, M=" + std::to_string(M));
    }
}
#endif

#if W2I_PARTS & 2
// ---- tanh -----------------------------------------------------------------------------------------------------------------
struct NearKernel : kq::Props {
    uint32_t first;
    float* out;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const uint32_t i = uint32_t(it.get_global_id(0)) * 64u;
        es::simd<uint32_t, 64> bits(first + i, 1u);
        es::simd<float, 64> t = bits.template bit_cast_view<float>();
        es::block_store<float, 64>(out + i, kq::near_tanh<64>(t), es::properties{es::alignment<64>});
    }
};
void tanh_tests(sycl::queue& q) {
    constexpr size_t kChunk = size_t(1) << 25;
    Buffer<float> d(q, kChunk);
    double near = 0, dev = 0;
    size_t seen = 0;
    const uint32_t lo = sycl::bit_cast<uint32_t>(0x1p-30f), hi = sycl::bit_cast<uint32_t>(kq::kTanhOne);
    std::vector<float> v(kChunk);
    const float* const pv = v.data();
    for (uint32_t sign : {0u, 0x80000000u})
        for (uint32_t at = lo; at <= hi; at += uint32_t(kChunk)) {
            const uint32_t first = at | sign;
            const size_t n = std::min<size_t>(kChunk, size_t(hi) - at + 1);
            for (int which : {0, 1}) {
                float* const o = d.p;
                if (which) q.parallel_for(sycl::nd_range<1>(kChunk / 64, 64), NearKernel{{}, first, o});
                else q.parallel_for(sycl::range<1>(kChunk), [=](sycl::id<1> i) { o[i] = kCap * sycl::tanh(sycl::bit_cast<float>(first + uint32_t(i[0]))); });
                q.memcpy(v.data(), o, n * 4).wait_and_throw();
                std::vector<double> worst(256, 0.0);
                double* const w = worst.data();
                parallel(256, [=](size_t t) {
                    for (size_t i = t * n / 256; i < (t + 1) * n / 256; ++i)
                        w[t] = std::max(w[t], std::fabs(double(pv[i]) / (which ? 1.0 : double(kCap)) - std::tanh(double(sycl::bit_cast<float>(first + uint32_t(i))))));
                });
                double& most = which ? near : dev;
                for (double e : worst) most = std::max(most, e);
            }
            seen += n;
        }
    std::printf("NUM  tanh over %zu floats: near_tanh within %.3g, the softcap within %.3g of the cap; kNear %.3g\n", seen, near, dev, double(kq::kNear));
    check(near > 0 && dev > 0 && 2 * near + 2 * dev < 0.9 * double(kq::kNear), "kNear covers both errors, twice");
    // From kTanhOne to Inf: exactly the cap.
    const uint32_t top = sycl::bit_cast<uint32_t>(std::numeric_limits<float>::infinity());
    const size_t blocks = (size_t(top) - hi) / 4096 + 1;
    Buffer<float> bad(q, blocks);
    float* const o = bad.p;
    q.parallel_for(sycl::range<1>(blocks), [=](sycl::id<1> b) {
        float wrong = 0.0f;
        for (uint32_t i = 0; i < 4096; ++i) {
            const float t = sycl::bit_cast<float>(sycl::min(hi + uint32_t(b[0]) * 4096u + i, top));
            if (kCap * sycl::tanh(t) != kCap || kCap * sycl::tanh(-t) != -kCap) wrong += 1.0f;
        }
        o[b] = wrong;
    });
    const auto w = bad.get(blocks);
    check(std::all_of(w.begin(), w.end(), [](float v) { return v == 0.0f; }), "tanh is 1 from kTanhOne on");
}

// ---- argmax ---------------------------------------------------------------------------------------------------------------
struct ArgmaxData {
    Pool w;
    Buffer<float> x, y, part_v;
    Buffer<int32_t> part_i, picks;
    Buffer<uint8_t> act;
    explicit ArgmaxData(sycl::queue& q)
        : w(q, GGML_Q5_K, kq::weight_bytes(GGML_Q5_K, kHead, kE), 61), x(q, size_t(32) * kE), y(q, size_t(32) * kHead), part_v(q, 32 * kGemma4ArgmaxParts),
          part_i(q, 32 * kGemma4ArgmaxParts), picks(q, 32), act(q, kq::scratch_bytes(32, kE)) {}
};
template <int L1C = 0>
void separate(sycl::queue& q, ArgmaxData& s, int M, float scale) {
    const kq::Args a = int8_args(one(GGML_Q5_K, s.w.w.p, s.y.p, kHead), s.act.p, kE, M);
    if (M <= 16) kq::submit<kq::SplitKernel<kq::Q5, 1, 1, 4, false, L1C>>(q, a, kHead);
    else kq::submit<kq::SplitKernel<kq::Q5, 1, 2, 4, false, L1C>>(q, a, kHead);
    launch_gemma4_softcap_argmax(q, s.y.p, M, kHead, kCap, s.part_v.p, s.part_i.p, s.picks.p, nullptr, scale);
}
void argmax_tests(sycl::queue& q, ArgmaxData& s) {
    const size_t band = kq::weight_bytes(GGML_Q5_K, 16, kE);
    std::vector<uint8_t> plain = s.w.w.get(s.w.w.n);
    const auto copy_band = [&](std::vector<uint8_t>& h, size_t to, size_t from) { std::memcpy(&h[to * band], &h[from * band], band); };
    const auto poison = [&](std::vector<uint8_t>& h, size_t col, uint16_t bits) {   // the scale of four tiles of this column
        for (int tb = 3; tb < 7; ++tb)
            std::memcpy(&h[col / 16 * band + size_t(tb) * kq::Q5::WORDS * 4 + col % 16 * 4], &bits, 2);
    };
    size_t rows = 0, open = 0, open_plain = 0, saturated = 0, inf = 0, nan = 0, tied = 0, inf_logits = 0;
    for (int set = 0; set < 3; ++set) {
        auto h = plain;
        if (set >= 1)   // the first bands again and again: exact ties, within one thread's work-group and across the matrix
            for (size_t b = 64; b < size_t(kHead / 16); ++b) copy_band(h, b, b % 64);
        if (set == 2) for (size_t c = 5; c < size_t(kHead); c += 40009) poison(h, c, 0x7bff), poison(h, c + 100, 0xfbff), poison(h, c + 200, 0x7e00);   // Inf in row 1; NaN
        s.w.w.put(h);
        for (int M : {2, 8, 11, 16, 17, 32}) {
            auto x = normals(s.x.n, 62 + uint32_t(set * 100 + M));
            if (M >= 8 && set != 2) {
                std::fill_n(x.begin() + 3 * kE, kE, 0.0f);                                            // all logits 0
                x[size_t(5 * kE + 77)] = std::numeric_limits<float>::quiet_NaN();                    // all NaN
            }
            if (set == 2) for (int k = 0; k < kE; ++k) x[size_t(kE + k)] = 8e29f;   // <= 1e30f so make_scales stays finite, overflowing FP32 only on poisoned tiles
            s.x.put(x);
            kq::launch_quant(q, s.x.p, s.act.p, M, kE);
            separate(q, s, M, 0.5f);
            const auto logits = s.y.get(size_t(M) * kHead);
            float most = 0.0f;
            for (size_t i = 0; i < logits.size(); ++i) {
                if (std::isfinite(logits[i]) && (set != 2 || (i / kHead != 1 && std::fabs(logits[i]) < 1e3f))) most = std::max(most, std::fabs(logits[i]));
                inf_logits += std::isinf(logits[i]);
            }
            // t of the largest logit: small, usual, in the flat part of tanh, and far beyond it
            for (float peak : {0.01f, 1.0f, 3.0f, 6.0f, 8.0f, 9.0f, 9.02f, 12.0f, 1000.0f, 1e30f, -1.0f}) {
                if (peak < 0 && set != 2) continue;
                const float scale = peak < 0 ? 1e-35f : peak * kCap / most;   // so small that in row 1 only Inf reaches the cap
                if (!(scale < 1e6f)) continue;
                q.memset(s.picks.p, 0x55, 128);
                separate(q, s, M, scale);
                const auto want = s.picks.get(size_t(M));
                q.memset(s.picks.p, 0x55, 128);
                q.memset(s.y.p, 0xff, s.y.n * 4);
                const bool took = kq::try_head_argmax(q, one(GGML_Q5_K, s.w.w.p, s.y.p, kHead), s.x.p, s.act.p, s.act.n, kE, M, peak != 3.0f, kCap, scale, s.picks.p);
                const auto got = s.picks.get(32);
                check(took && std::all_of(got.begin() + M, got.end(), [](int32_t v) { return v == 0x55555555; }), "picks of M rows only");
                for (int m = 0; m < M; ++m) {
                    const float* const l = &logits[size_t(m) * kHead];
                    const int32_t p = got[size_t(m)], r = want[size_t(m)];
                    ++rows;
                    if (p == kq::kHeadUnresolved) { ++open; if (peak <= 6.0f && set == 0) ++open_plain; continue; }   // the graph takes the logits
                    check(p == r, "pick set=" + std::to_string(set) + " M=" + std::to_string(M) + " row " + std::to_string(m) + " peak=" + std::to_string(peak) +
                                      ": " + std::to_string(p) + " for " + std::to_string(r));
                    const float raw = l[r];
                    saturated += raw * scale >= 180.2f, inf += std::isinf(raw), nan += std::isnan(raw);
                    tied += set >= 1 && r < 64 * 16;
                }
            }
        }
    }
    s.w.w.put(plain);
    std::printf("NUM  argmax: %zu rows, %zu left to the logits (%zu of them on plain weights with t <= 6); picks on saturated %zu, Inf %zu (of %zu such logits), NaN %zu, tied %zu\n",
                rows, open, open_plain, saturated, inf, inf_logits, nan, tied);
    check(open < rows / 2 && saturated > 0 && inf > 0 && nan > 0 && tied > 0, "the cases above occurred");
    for (int M : {2, 16, 17, 32}) check(kq::past_l2(GGML_Q5_K, M, true) == (M <= 16) && !kq::past_l2(GGML_Q5_K, M, false) && !kq::past_l2(GGML_Q6_K, M, true), "what goes past L2");
    const kq::Mats m = one(GGML_Q5_K, s.w.w.p, s.y.p, kHead);
    const auto ok = [&](const kq::Mats& a, int M, float cap, float scale, const int32_t* p) { return kq::head_argmax_ok(a, s.x.p, s.act.p, s.act.n, kE, M, false, cap, scale, p); };
    check(ok(m, 2, kCap, 0.5f, s.picks.p) && ok(m, 32, kCap, 0.5f, s.picks.p), "2 .. 32 rows");
    for (int M : {0, 1, 33, 512}) check(!ok(m, M, kCap, 0.5f, s.picks.p), "refused M");
    check(!ok(m, 16, 0.0f, 0.5f, s.picks.p) && !ok(m, 16, kCap, 1.0f, s.picks.p) && !ok(m, 16, kCap, 0.0f, s.picks.p) && !ok(m, 16, kCap, 0.5f, nullptr), "refused softcap");
    kq::Mats odd = m;
    odd.n[0] -= 16, check(!ok(odd, 16, kCap, 0.5f, s.picks.p), "whole work-groups");
    odd = m, odd.n[0] = 4096, check(!ok(odd, 16, kCap, 0.5f, s.picks.p), "wide matrices only");
}
void argmax_sweep(sycl::queue& q, const Options& o, uint8_t* flush, ArgmaxData& s) {
    s.x.put(normals(s.x.n, 63));
    for (int M : {16, 8}) {
        kq::launch_quant(q, s.x.p, s.act.p, M, kE);
        const auto fused = [&, M]<int L>() {
            const kq::Args a = int8_args(one(GGML_Q5_K, s.w.w.p, s.y.p, kHead), s.act.p, kE, M);
            kq::submit_head_argmax<kq::HeadArgmaxSplitKernel<kq::Q5, 1, 4, L>>(q, a, kHead, kCap, 0.5f);
            kq::launch_head_argmax_fold(q, s.y.p, kHead, M, kCap, s.picks.p);
        };
        bench(q, flush, "Q5_K head+pick M=" + std::to_string(M),
              {{"separate", [&, M](int) { separate(q, s, M, 0.5f); }}, {"fused", [&](int) { fused.template operator()<0>(); }},
               {"fused pastL2", [&](int) { fused.template operator()<2>(); }}}, 1, s.w.w.n, o.rounds);
    }
}
#endif

// One cell: the same matrices with every kernel. Arms of one WK must agree in every bit.
struct Cell {
    sycl::queue& q;
    std::string name;
    uint32_t type;
    int N, K, M, mats;   // mats = 2: gate / up
    bool p32;
    size_t bytes;
    int copies;
    Pool w;
    Buffer<float> x, y;
    Buffer<uint8_t> act;
    std::vector<Arm> arms;
    std::vector<std::pair<int, std::vector<float>>> bits;
    Cell(sycl::queue& q, std::string name, uint32_t type, int N, int K, bool p32, int mats = 1)
        : q(q), name(std::move(name)), type(type), N(N), K(K), M(16), mats(mats), p32(p32), bytes(weight_bytes(type, N, K) * size_t(mats)), copies(copies_for(bytes)),
          w(q, type, size_t(copies) * bytes, 71), x(q, size_t(16) * K), y(q, size_t(16) * N), act(q, p32 ? kq::p32_scratch_bytes(16, K) : kq::scratch_bytes(16, K)) {
        x.put(normals(x.n, 72));
        if (p32) kq::launch_quant_p32(q, x.p, act.p, M, K);
        else kq::launch_quant(q, x.p, act.p, M, K);
    }
    template <class Kr>
    void add(const std::string& arm, int wk) {
        const auto run = [this](int c) {
            kq::Mats m = one(type, w.w.p + size_t(c) * bytes, y.p, N);
            if (mats == 2) m.add(m.w[0] + bytes / 2, y.p, N);
            kq::submit<Kr>(q, int8_args(m, act.p, K, M), N);
        };
        for (int m : {16, 9}) {   // also a ragged number of rows
            M = m;
            if (p32) kq::launch_quant_p32(q, x.p, act.p, M, K);
            else kq::launch_quant(q, x.p, act.p, M, K);
            q.memset(y.p, 0xff, y.n * 4);
            run(0);
            auto got = y.get(y.n);
            const int key = wk * 100 + m;
            const auto old = std::find_if(bits.begin(), bits.end(), [&](auto& b) { return b.first == key; });
            if (old == bits.end()) bits.push_back({key, std::move(got)});
            else check(same_bytes(got, old->second), name + " " + arm + " M=" + std::to_string(m) + ": other bits");
        }
        M = 16;
        if (p32) kq::launch_quant_p32(q, x.p, act.p, M, K);
        else kq::launch_quant(q, x.p, act.p, M, K);
        arms.push_back({arm, run});
    }
    void time(const Options& o, uint8_t* flush) { if (o.bench) bench(q, flush, name, arms, copies, bytes, o.rounds); }
};

#if W2I_PARTS & 4
void kq_hints(sycl::queue& q, const Options& o, uint8_t* flush) {
    using kq::Q5, kq::Q6;
    {
        Cell c(q, "Q5_K head", GGML_Q5_K, kHead, kE, false);
        c.add<kq::SplitKernel<Q5, 1, 1, 4, false, 0>>("L2=cached", 1), c.add<kq::SplitKernel<Q5, 1, 1, 4, false, 2>>("past L2", 1);
        c.time(o, flush);
    }
    {
        Cell c(q, "Q5_K gate_up", GGML_Q5_K, kFf, kE, false, 2);
        c.add<kq::SplitKernel<Q5, 1, 1, 2, true, 0, false, true>>("L2=cached", 1), c.add<kq::SplitKernel<Q5, 1, 1, 2, true, 2, false, true>>("past L2", 1);
        c.time(o, flush);
    }
    {
        Cell c(q, "Q6_K down p32", GGML_Q6_K, kE, kFf, true);
        c.add<kq::SplitKernel<Q6, 3, 1, 1, false, 0, true>>("L2=cached", 3), c.add<kq::SplitKernel<Q6, 3, 1, 1, false, 2, true>>("past L2", 3);
        c.time(o, flush);
    }
    {
        Cell c(q, "Q6_K wo", GGML_Q6_K, kE, kWo, false);
        c.add<kq::SplitKernel<Q6, 4, 1, 1, false, 0>>("WK=4", 4), c.add<kq::SplitKernel<Q6, 4, 1, 1, false, 2>>("WK=4 pastL2", 4);
        c.add<kq::SplitKernel<Q6, 3, 1, 1, false, 0>>("WK=3", 3), c.add<kq::SplitKernel<Q6, 3, 1, 1, false, 2>>("WK=3 pastL2", 3);
        c.time(o, flush);
    }
}
#endif
#if W2I_PARTS & 8
void q8p_hints(sycl::queue& q, const Options& o, uint8_t* flush) {
    using q8p::Hint;
    const auto add = [](Cell& c, auto wk) {
        constexpr int WK = decltype(wk)::value;
        const std::string n = "WK=" + std::to_string(WK);
        c.add<q8p::Q8SplitKernel<WK, 1, Hint::none>>(n + " none", WK), c.add<q8p::Q8SplitKernel<WK, 1, Hint::stream>>(n + " stream", WK);
        c.add<q8p::Q8SplitKernel<WK, 1, Hint::stream_l2>>(n + " pastL2", WK);
    };
    {
        Cell c(q, "Q8_0_P qkv", GGML_Q8_0_P, kQkv, kE, false);
        add(c, std::integral_constant<int, 4>{}), add(c, std::integral_constant<int, 3>{});
        c.time(o, flush);
    }
    {
        Cell c(q, "Q8_0_P qkv+gate", GGML_Q8_0_P, 8704, kE, false);
        add(c, std::integral_constant<int, 2>{});
        c.time(o, flush);
    }
    {
        Cell c(q, "Q8_0_P wo", GGML_Q8_0_P, kE, kWo, false);
        add(c, std::integral_constant<int, 1>{});
        c.time(o, flush);
    }
}
#endif

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    [[maybe_unused]] Buffer<uint8_t> flush(q, kFlush);
    const auto stage = [&](const char* what, bool timed, const std::function<void()>& run) {
        if ((!o.only.empty() && o.only != what) || (timed && !o.bench)) return;
        ++stages;
        const auto start = std::chrono::steady_clock::now();
        run();
        q.wait_and_throw();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
#if W2I_PARTS & 1
    stage("host", false, [&] { host_tests(); });
    stage("embed", false, [&] { embed_tests(q); });
    stage("norm", false, [&] { norm_tests(q); });
#endif
#if W2I_PARTS & 2
    stage("tanh", false, [&] { tanh_tests(q); });
    {
        ArgmaxData s(q);
        stage("argmax", false, [&] { argmax_tests(q, s); });
        stage("sweep_argmax", true, [&] { argmax_sweep(q, o, flush.p, s); });
    }
#endif
#if W2I_PARTS & 4
    stage("hints", false, [&] { kq_hints(q, o, flush.p); });
#endif
#if W2I_PARTS & 8
    stage("hints_q8p", false, [&] { q8p_hints(q, o, flush.p); });
#endif
}
} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) o.rounds = std::clamp(std::atoi(argv[++i]), 1, 1000);
        else {
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        device_tests(o);
        check(stages > 0, "at least one stage ran");
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("GPU_MUSE_2I%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench || W2I_PARTS != 15 ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
