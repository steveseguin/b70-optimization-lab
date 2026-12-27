// Wave-2AF: the drafter's top 16 through a 2-bit / 1-bit shadow of the Q5_K head (try_df2_shadow_head_topk in muse_glimmer_kq_int8.hpp).
// Decoupled: only that header, and of it only the drafter's head (B70_MUSE_KQ_DF2_ONLY), < 30 kernels. Compile with build.sh's flags:
//   -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
// Sections, all by default, or one of them with --only:
//   host     env parsers, sizes, refusals
//   build    ShadowBuildKernel against a scalar reference, bit for bit, both formats
//   scan     ShadowSumsKernel and ShadowScanKernel against a scalar reference, bit for bit. The reference takes the stored codes and x back
//            to their real signs (launch_quant() negates every odd 32 K), so a shadow of the wrong sign fails here
//   select   ShadowSelectKernel and ShadowCompactKernel against sorting, on made-up scores: ties, NaN, -0.0, Inf, few bands, more than cap
//   head     the whole launch: candidates and counts are those of the full Q5_K launch (SplitKernel) on the selected bands, memcmp, and with
//            planted rows also those of the whole vocabulary
//   bench    N = 202048: build, stages, and the whole launch against the full head. --gguf FILE: recall and times on its output.weight
#define B70_MUSE_KQ_NO_EXACT 1
#define B70_MUSE_KQ_DF2_ONLY 1
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"
// The headers below bring hundreds of kernels of other launchers, which would all be compiled. Nothing here calls these launchers, so they
// submit a memset of nothing instead. Everything in muse_glimmer_kq_int8.hpp is as in the engine.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static char w2af_dummy_byte = 0;
#define parallel_for(...) memset(&w2af_dummy_byte, 0, 0)
#include "../src/models/muse_glimmer_int8_fast.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_sampler.hpp"
#undef parallel_for
#pragma clang diagnostic pop
#include "../src/models/muse_glimmer_kq_int8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
namespace sm = b70::sampler;
using b70::GGML_Q5_K;
using kq::Shadow;

namespace {
constexpr int kK = 6656, kVocab = 202048;
constexpr size_t kLogitsCap = size_t(15) * kVocab * 4;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
constexpr size_t kTile = size_t(kq::Q5::WORDS) * 4;

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
const char* name(Shadow m) { return m == Shadow::q2 ? "Q2_SYM128" : "Q1_SYM256"; }

template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& t : ts) t.join();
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
bool same_or_nan(float a, float b) { return (std::isnan(a) && std::isnan(b)) || std::memcmp(&a, &b, 4) == 0; }

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(256, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const void* src, size_t bytes) {
        if (bytes > n * sizeof(T)) throw std::logic_error("put overflow");
        q.memcpy(p, src, bytes).wait_and_throw();
    }
    template <class U = T>
    std::vector<U> get(size_t count, size_t byte_offset = 0) const {
        std::vector<U> v(count);
        q.memcpy(v.data(), reinterpret_cast<const uint8_t*>(p) + byte_offset, count * sizeof(U)).wait_and_throw();
        return v;
    }
};

// Tiles of Q5_K. Random codes; the scales give weights around zero, as in a real head. Rows 3 and 21 are all zero (d = 0), row 5 has one
// constant value per block.
std::vector<uint8_t> make_tiles(int N, int K, uint32_t seed) {
    std::vector<uint8_t> out(kq::weight_bytes(GGML_Q5_K, N, K));
    uint8_t* const p = out.data();
    const size_t nb = size_t(K / 256);
    parallel(out.size() / kTile, [=](size_t t) {
        auto* const w = reinterpret_cast<uint32_t*>(p + t * kTile);
        for (size_t i = 0; i < kTile / 4; ++i) w[i] = mix(seed * 0x9e3779b9u + uint32_t(t * 704 + i));
        for (size_t r = 0; r < 16; ++r) {
            const size_t row = t / nb * 16 + r;
            const uint32_t s = mix(seed ^ uint32_t(t * 16 + r));
            const sycl::half d(0.00002f * (1.0f + float(s & 255u) / 256.0f)), dm(0.0003f * (1.0f + float(s >> 8 & 255u) / 256.0f));
            w[r] = uint32_t(sycl::bit_cast<uint16_t>(d)) | uint32_t(sycl::bit_cast<uint16_t>(dm)) << 16;
            if (row == 3 || row == 21) w[r] = 0;
            if (row == 5) w[r] &= 0xFFFF0000u;
        }
    });
    return out;
}
// Weight k of row n: fma(q, d * scale, -(dmin * min)), straight from the format.
float weight(const uint8_t* tiles, int K, int n, int k) {
    const auto* const w = reinterpret_cast<const uint32_t*>(tiles + (size_t(n / 16) * size_t(K / 256) + size_t(k / 256)) * kTile);
    const int r = n % 16, j = k % 256 / 32, i = k % 32;
    const auto dw = [&](int d) { return w[d * 16 + r]; };
    const auto byte = [&](int first, int at) { return (dw(first + at / 4) >> (at % 4 * 8)) & 255u; };
    const float d = sycl::bit_cast<sycl::half>(uint16_t(dw(0))), dm = sycl::bit_cast<sycl::half>(uint16_t(dw(0) >> 16));
    const uint32_t s = j < 4 ? byte(1, j) & 63u : (byte(1, j + 4) & 15u) | (byte(1, j - 4) >> 6) << 4;
    const uint32_t m = j < 4 ? byte(1, j + 4) & 63u : (byte(1, j + 4) >> 4) | (byte(1, j) >> 6) << 4;
    const uint32_t q = ((byte(12 + j / 2 * 8, i) >> (j % 2 * 4)) & 15u) | ((byte(4, i) >> j) & 1u) << 4;
    return std::fma(float(q), d * float(s), -(dm * float(m)));
}

struct Reference {   // the shadow, built by the text of its format
    std::vector<uint32_t> raw, hdr;
};
Reference reference(Shadow mode, const uint8_t* tiles, int N, int K) {
    const size_t nb = size_t(K / 256), bands = size_t(N / 16), RAW = kq::shadow_raw_dwords(mode), HDR = kq::shadow_hdr_dwords(mode);
    Reference out;
    out.raw.assign(nb * bands * RAW, 0), out.hdr.assign(nb * bands * HDR, 0);
    uint32_t *const raw = out.raw.data(), *const hdr = out.hdr.data();
    parallel(nb * bands, [=](size_t tile) {
        const size_t b = tile / bands, band = tile % bands;
        for (int r = 0; r < 16; ++r) {
            float w[256];
            for (int k = 0; k < 256; ++k) w[k] = weight(tiles, K, int(band * 16) + r, int(b * 256) + k);
            const int len = mode == Shadow::q2 ? 128 : 256;
            for (int at = 0; at < 256; at += len) {
                float s = 0.0f;
                if (mode == Shadow::q2) {
                    for (int k = at; k < at + len; ++k) s = std::fma(w[k], w[k], s);
                    s = std::sqrt(s * (1.0f / 128.0f)) * 0.4528f;
                    for (int round = 0; round < 2; ++round) {
                        float num = 0.0f, den = 0.0f;
                        for (int k = at; k < at + len; ++k) {
                            const float a = std::fabs(w[k]), q = a > s * 2.0f ? 3.0f : 1.0f;
                            num = std::fma(a, q, num), den += q * q;
                        }
                        s = num / den;
                    }
                } else {
                    for (int k = at; k < at + len; ++k) s += std::fabs(w[k]);
                    s *= 1.0f / 256.0f;
                }
                const sycl::half d(std::isfinite(s) ? std::clamp(s, 0.0f, 65504.0f) : 0.0f);
                const uint32_t bits = sycl::bit_cast<uint16_t>(d);
                if (mode == Shadow::q2) hdr[tile * HDR + size_t(r)] |= bits << (at / 128 * 16);
                else hdr[tile * HDR + size_t(r / 2)] |= bits << (r % 2 * 16);
                for (int k = at; k < at + len; ++k) {
                    const int block = k / 32, k4 = k % 32 / 4;
                    const float cut = float(d) * 2.0f;
                    if (mode == Shadow::q2) {
                        uint32_t q = w[k] < -cut ? 0u : w[k] < 0.0f ? 1u : w[k] < cut ? 2u : 3u;
                        if (block % 2) q = 3u - q;
                        raw[tile * RAW + size_t(block * 32 + k4 / 4 * 16 + r)] |= q << (k % 4 * 8 + k4 % 4 * 2);
                    } else {
                        uint32_t q = w[k] >= 0.0f ? 1u : 0u;
                        if (block % 2) q = 1u - q;
                        raw[tile * RAW + size_t(block * 16 + r)] |= q << (k % 4 * 8 + k4);
                    }
                }
            }
        }
    });
    return out;
}
// Level of weight k of row n in the shadow, with its real sign.
int level(Shadow mode, const Reference& s, int bands, int n, int k) {
    const size_t tile = size_t(k / 256) * size_t(bands) + size_t(n / 16);
    const int block = k % 256 / 32, k4 = k % 32 / 4, r = n % 16;
    int v;
    if (mode == Shadow::q2) v = int(s.raw[tile * 256 + size_t(block * 32 + k4 / 4 * 16 + r)] >> (k % 4 * 8 + k4 % 4 * 2) & 3u) * 2 - 3;
    else v = int(s.raw[tile * 128 + size_t(block * 16 + r)] >> (k % 4 * 8 + k4) & 1u) * 2 - 1;
    return block % 2 ? -v : v;
}
float shadow_d(Shadow mode, const Reference& s, int bands, int n, int k) {
    const size_t tile = size_t(k / 256) * size_t(bands) + size_t(n / 16);
    const int r = n % 16;
    const uint32_t v = mode == Shadow::q2 ? s.hdr[tile * 16 + size_t(r)] >> (k % 256 / 128 * 16) : s.hdr[tile * 8 + size_t(r / 2)] >> (r % 2 * 16);
    return sycl::bit_cast<sycl::half>(uint16_t(v));
}

std::vector<float> normal_x(int M, int K, uint32_t seed) {
    std::vector<float> v(size_t(M) * size_t(K));
    parallel(v.size() / 256, [&](size_t c) { for (size_t i = c * 256; i < c * 256 + 256; ++i) v[i] = 0.05f * normal(mix(seed) + uint32_t(i)); });
    return v;
}
// Row 0 zero, and in the others single NaN and Inf.
std::vector<float> edge_x(int M, int K, uint32_t seed) {
    auto v = normal_x(M, K, seed);
    std::fill_n(v.begin(), K, 0.0f);
    for (int m = 1; m < M; m += 3) v[size_t(m) * K + (m * 37 + 5) % K] = m % 2 ? kNan : kInf;
    return v;
}
// Rows of the head plus noise of `alpha` times their size: `row` should win.
std::vector<float> planted_x(const std::function<float(int, int)>& w, const std::vector<int>& row, int K, float alpha, uint32_t seed) {
    std::vector<float> v(row.size() * size_t(K));
    parallel(row.size(), [&](size_t m) {
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            const float f = w(row[m], k);
            v[m * K + k] = f, sum += double(f) * f;
        }
        const float rms = float(std::sqrt(sum / K));
        for (int k = 0; k < K; ++k) v[m * K + k] = (v[m * K + k] + alpha * rms * normal(mix(seed + uint32_t(m)) + uint32_t(k))) / std::max(rms, 1e-12f);
    });
    return v;
}

struct Rig {
    sycl::queue& q;
    Buffer<uint8_t> act, logits;
    Buffer<float> x;
    Buffer<sm::Cand> cand;
    Buffer<uint32_t> counts;
    explicit Rig(sycl::queue& q_) : q(q_), act(q_, kq::scratch_bytes(16, kK)), logits(q_, kLogitsCap), x(q_, 16 * size_t(kK)), cand(q_, 16 * 16), counts(q_, 64) {}
    kq::Df2ShadowArgs args(Shadow mode, const uint8_t* w, const uint8_t* shadow, int N, int K, int M) {
        kq::Df2ShadowArgs a;
        a.mode = mode, a.shadow = shadow, a.w = w, a.x = x.p, a.act_scratch = act.p, a.act_cap = act.n;
        a.logits_buf = reinterpret_cast<float*>(logits.p), a.logits_cap = logits.n, a.cand_out = cand.p, a.counts_out = counts.p;
        a.vocab = N, a.K = K, a.M = M, a.keep = mode == Shadow::q2 ? 32 : 64;
        return a;
    }
    // The logits of the full launch.
    void full(const uint8_t* w, float* y, int N, int K, int M, bool quant = true) {
        if (quant) kq::launch_quant(q, x.p, act.p, M, K);
        kq::Mats m{};
        m.type = GGML_Q5_K;
        m.add(w, y, N);
        kq::Args a = kq::args(m, K, M);
        a.x = reinterpret_cast<const int8_t*>(act.p);
        a.scale = reinterpret_cast<const float*>(a.x + size_t(M) * K);
        a.pad = kq::pad32(M);
        kq::submit<kq::SplitKernel<kq::Q5, 1, 1, 4, false, kq::kPastL2>>(q, a, N);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
void host_tests(Rig& r) {
    check(kq::parse_shadow_mode(nullptr) == Shadow::off && kq::parse_shadow_mode("") == Shadow::off && kq::parse_shadow_mode("0") == Shadow::off &&
          kq::parse_shadow_mode("3") == Shadow::off && kq::parse_shadow_mode("on") == Shadow::off, "mode: off by default and for unknown words");
    check(kq::parse_shadow_mode("1") == Shadow::q2 && kq::parse_shadow_mode("Q2") == Shadow::q2 && kq::parse_shadow_mode("2") == Shadow::q1 &&
          kq::parse_shadow_mode("q1") == Shadow::q1, "mode: 1, q2, 2, q1");
    check(kq::parse_shadow_bm(nullptr, Shadow::q2) == 32 && kq::parse_shadow_bm("", Shadow::q1) == 64 && kq::parse_shadow_bm("x", Shadow::q1) == 64 &&
          kq::parse_shadow_bm("48", Shadow::q1) == 48 && kq::parse_shadow_bm("1", Shadow::q2) == 16 && kq::parse_shadow_bm("-5", Shadow::q2) == 16 &&
          kq::parse_shadow_bm("99999999999999999999", Shadow::q2) == 128, "bm: defaults and clamps");
    check(kq::parse_shadow_cap(nullptr) == 512 && kq::parse_shadow_cap("0") == 64 && kq::parse_shadow_cap("300") == 300 &&
          kq::parse_shadow_cap("4096") == 512 && kq::parse_shadow_cap("9q") == 512, "cap: default and clamps");
    check(kq::shadow_shape_ok(Shadow::q2, 16, 256) && kq::shadow_shape_ok(Shadow::q1, 65535 * 16, 16384) && !kq::shadow_shape_ok(Shadow::q2, 65536 * 16, 256) &&
          !kq::shadow_shape_ok(Shadow::q2, 24, 256) && !kq::shadow_shape_ok(Shadow::q2, 16, 384) && !kq::shadow_shape_ok(Shadow::q2, 0, 256) &&
          !kq::shadow_shape_ok(Shadow::off, 16, 256) && !kq::shadow_shape_ok(Shadow::q1, 16, 16640), "shapes");
    for (int M : {2, 15, 16})
        for (int bands : {1, 256, 12628, 65535}) {
            const auto l = kq::shadow_layout(bands, kK, M, std::min(512, bands));
            const size_t at[] = {kq::df2_head_topk_partials_bytes(std::min(512, bands), M), l.band_best, l.sums, l.seen, l.ranked, l.selected, l.count, l.order, l.bytes};
            bool ok = true;
            for (size_t i = 1; i < std::size(at); ++i) ok = ok && at[i] >= at[i - 1] && at[i] % 64 == 0;
            check(ok && l.selected - l.ranked >= size_t(M) * 256 && l.count - l.selected >= size_t(l.slots) * 2, "layout in order, on lines");
        }
    // Refusals. Nothing is launched, so the pointers only have to be aligned and apart.
    Buffer<uint8_t> w(r.q, kq::weight_bytes(GGML_Q5_K, 1024, 256)), s(r.q, kq::shadow_bytes(Shadow::q2, 1024, 256));
    const auto good = r.args(Shadow::q2, w.p, s.p, 1024, 256, 15);
    check(kq::df2_shadow_ok(good), "good arguments");
    const auto refused = [&](const char* what, auto&& change) {
        auto a = good;
        change(a);
        check(!kq::try_df2_shadow_head_topk(r.q, a), std::string("refuses ") + what);
    };
    refused("M = 1", [](auto& a) { a.M = 1; });
    refused("M = 17", [](auto& a) { a.M = 17; });
    refused("off", [](auto& a) { a.mode = Shadow::off; });
    refused("no shadow", [](auto& a) { a.shadow = nullptr; });
    refused("a shadow off its line", [](auto& a) { a.shadow += 64; });
    refused("cap < M", [](auto& a) { a.cap = 14; });
    refused("cap > 512", [](auto& a) { a.cap = 513; });
    refused("keep = 0", [](auto& a) { a.keep = 0; });
    refused("keep > 128", [](auto& a) { a.keep = 129; });
    refused("K % 256", [](auto& a) { a.K = 128; });
    refused("too little room in logits", [](auto& a) { a.logits_cap = kq::shadow_layout(64, 256, 15, 64).bytes - 1; });
    refused("too little room in act", [](auto& a) { a.act_cap = kq::scratch_bytes(15, 256) - 1; });
    refused("candidates inside logits", [](auto& a) { a.cand_out = reinterpret_cast<sm::Cand*>(a.logits_buf); });
    check(!kq::build_shadow_from_q5k(r.q, Shadow::q2, w.p, 1024, 256, s.p + 64) && !kq::build_shadow_from_q5k(r.q, Shadow::off, w.p, 1024, 256, s.p) &&
          !kq::build_shadow_from_q5k(r.q, Shadow::q2, w.p, 1000, 256, s.p) && !kq::build_shadow_from_q5k(r.q, Shadow::q2, s.p, 1024, 256, s.p), "build refuses");
}

void build_tests(Rig& r) {
    for (const auto& [N, K] : {std::pair{16, 256}, {48, 768}, {2048, kK}}) {
        const auto tiles = make_tiles(N, K, 77u + uint32_t(K));
        Buffer<uint8_t> w(r.q, tiles.size());
        w.put(tiles.data(), tiles.size());
        for (Shadow mode : {Shadow::q2, Shadow::q1}) {
            const std::string tag = std::string("build ") + name(mode) + " N=" + std::to_string(N) + " K=" + std::to_string(K);
            const size_t bytes = kq::shadow_bytes(mode, N, K);
            Buffer<uint8_t> s(r.q, bytes + 256);
            r.q.memset(s.p, 0xA5, bytes + 256);
            check(kq::build_shadow_from_q5k(r.q, mode, w.p, N, K, s.p), tag + " accepted");
            const auto want = reference(mode, tiles.data(), N, K);
            const auto raw = s.get<uint32_t>(want.raw.size()), hdr = s.get<uint32_t>(want.hdr.size(), kq::shadow_hdr_offset(mode, N, K));
            size_t dr = 0, dh = 0, bad = 0;
            for (size_t i = 0; i < raw.size(); ++i) dr += raw[i] != want.raw[i];
            for (size_t i = 0; i < hdr.size(); ++i) {
                dh += hdr[i] != want.hdr[i];
                for (int h = 0; h < 2; ++h) {
                    const float d = sycl::bit_cast<sycl::half>(uint16_t(hdr[i] >> (h * 16)));
                    bad += !(std::isfinite(d) && d >= 0.0f);
                }
            }
            check(dr == 0 && dh == 0, tag + ": " + std::to_string(dr) + " code and " + std::to_string(dh) + " scale dwords differ");
            check(bad == 0, tag + ": scales are finite");
            const auto behind = s.get<uint8_t>(256, bytes);
            check(std::all_of(behind.begin(), behind.end(), [](uint8_t v) { return v == 0xA5; }), tag + ": nothing behind it is written");
            if (N < 32) continue;
            const Reference got{raw, hdr};
            check(shadow_d(mode, got, N / 16, 3, 0) == 0.0f && shadow_d(mode, got, N / 16, 21, K - 1) == 0.0f && shadow_d(mode, got, N / 16, 4, 0) > 0.0f,
                  tag + ": d = 0 for the rows of zeros alone");
            // The shadow has the direction of the row.
            double ww = 0, ss = 0, ws = 0;
            for (int n = 32; n < 48; ++n)
                for (int k = 0; k < K; ++k) {
                    const double a = weight(tiles.data(), K, n, k), b = double(level(mode, got, N / 16, n, k)) * shadow_d(mode, got, N / 16, n, k);
                    ww += a * a, ss += b * b, ws += a * b;
                }
            const double cosine = ws / std::sqrt(ww * ss);
            check(cosine > (mode == Shadow::q2 ? 0.9 : 0.75), tag + ": cosine " + std::to_string(cosine));
        }
    }
}

void scan_tests(Rig& r) {
    for (const auto& [N, K] : {std::pair{80, 768}, {1008, kK}}) {   // 5 and 63 bands: the last group of 4 is not full
        const int bands = N / 16;
        const auto tiles = make_tiles(N, K, 5u + uint32_t(N));
        Buffer<uint8_t> w(r.q, tiles.size());
        w.put(tiles.data(), tiles.size());
        for (Shadow mode : {Shadow::q2, Shadow::q1}) {
            Buffer<uint8_t> s(r.q, kq::shadow_bytes(mode, N, K));
            check(kq::build_shadow_from_q5k(r.q, mode, w.p, N, K, s.p), "scan: build");
            const auto ref = reference(mode, tiles.data(), N, K);
            for (int M : {2, 7, 8, 9, 15, 16}) {
                const std::string tag = std::string("scan ") + name(mode) + " K=" + std::to_string(K) + " M=" + std::to_string(M);
                const auto xv = M == 15 || M == 2 ? edge_x(M, K, 9u) : normal_x(M, K, 100u + uint32_t(M));
                r.x.put(xv.data(), xv.size() * 4);
                r.q.memset(r.logits.p, 0x5a, r.logits.n);
                const auto a = r.args(mode, w.p, s.p, N, K, M);
                const auto l = kq::shadow_layout(bands, K, M, a.most());
                const auto k = kq::shadow_work(a.logits_buf, bands, K, M, a.most());
                kq::launch_quant(r.q, r.x.p, r.act.p, M, K);
                kq::launch_shadow_scan(r.q, a, k);
                const auto xq = r.act.get<int8_t>(size_t(M) * K);
                const auto scale = r.act.get<float>(size_t(K / 256) * kq::pad32(M), size_t(M) * K);
                const auto best = r.logits.get<float>(size_t(M) * bands, l.band_best);
                const auto sums = r.logits.get<int32_t>(size_t(K / 128) * 16, l.sums);
                const auto seen = r.logits.get<uint32_t>(size_t(bands + 31) / 32, l.seen);
                check(std::all_of(seen.begin(), seen.end(), [](uint32_t v) { return v == 0; }), tag + ": the marks are cleared");
                size_t ds = 0;
                for (int h = 0; h < K / 128; ++h)
                    for (int m = 0; m < 16; ++m) {
                        int32_t want = 0;
                        for (int i = 0; i < 128 && m < M; ++i) want += xq[size_t(m) * K + size_t(h) * 128 + i];
                        ds += want != sums[size_t(h) * 16 + m];
                    }
                check(ds == 0, tag + ": " + std::to_string(ds) + " sums differ");
                std::vector<float> want(best.size());
                parallel(want.size(), [&](size_t i) {
                    const int m = int(i) / bands, band = int(i) % bands, len = mode == Shadow::q2 ? 128 : 256;
                    float top = -kInf;
                    bool nan = false;
                    for (int n = band * 16; n < band * 16 + 16; ++n) {
                        float acc = 0.0f;
                        for (int at = 0; at < K; at += len) {
                            int32_t dot = 0;
                            for (int j = at; j < at + len; ++j) {
                                const int v = xq[size_t(m) * K + j];
                                dot += level(mode, ref, bands, n, j) * (j / 32 % 2 ? -v : v);
                            }
                            acc = std::fma(float(dot), shadow_d(mode, ref, bands, n, at) * scale[size_t(at / 256) * kq::pad32(M) + m], acc);
                        }
                        nan = nan || std::isnan(acc);
                        top = std::max(top, acc);
                    }
                    want[i] = nan ? kNan : top + 0.0f;
                });
                size_t diff = 0;
                for (size_t i = 0; i < want.size(); ++i) diff += !same_or_nan(want[i], best[i]);
                check(diff == 0, tag + ": " + std::to_string(diff) + " of " + std::to_string(want.size()) + " band scores differ");
                if (M == 15) {   // edge_x
                    check(std::none_of(best.begin(), best.begin() + bands, [](float v) { return std::memcmp(&v, "\0\0\0\0", 4) != 0; }), tag + ": x = 0 gives +0.0");
                    check(std::isnan(best[size_t(bands)]), tag + ": NaN in x gives NaN");
                }
            }
        }
    }
}

// The selection by sorting. rows of scores [M][bands].
struct Picked { std::vector<uint16_t> bands, ranked; size_t marked; };
Picked sorted_pick(const std::vector<float>& v, int M, int bands, int keep, int cap) {
    const auto canon = [](float f) { return f == 0.0f ? 0.0f : f; };
    std::set<uint16_t> marked;
    std::vector<uint16_t> ranked(size_t(M) * 128, kq::kNoBand);
    for (int m = 0; m < M; ++m) {
        const float* const row = &v[size_t(m) * bands];
        std::vector<int> at;
        for (int b = 0; b < bands; ++b) if (!std::isnan(row[b])) at.push_back(b);
        std::stable_sort(at.begin(), at.end(), [&](int a, int b) { return canon(row[a]) > canon(row[b]); });
        if (at.empty()) at.push_back(0);
        at.resize(std::min(at.size(), size_t(keep)));
        std::copy(at.begin(), at.end(), ranked.begin() + m * 128);
        marked.insert(at.begin(), at.end());
    }
    std::set<uint16_t> out = marked;
    if (int(marked.size()) > cap) {   // rank by rank, and in a rank by band
        out.clear();
        for (int rank = 0; rank < keep && int(out.size()) < cap; ++rank) {
            std::set<uint16_t> round;
            for (int m = 0; m < M; ++m)
                if (const uint16_t b = ranked[size_t(m) * 128 + rank]; b != kq::kNoBand && !out.count(b)) round.insert(b);
            for (uint16_t b : round) if (int(out.size()) < cap) out.insert(b);
        }
    }
    return {{out.begin(), out.end()}, ranked, marked.size()};
}

void select_tests(Rig& r) {
    int capped = 0, ran = 0;
    const auto run = [&](const std::string& what, std::vector<float> v, int M, int bands, int keep, int cap) {
        const std::string tag = "select " + what + " M=" + std::to_string(M) + " bands=" + std::to_string(bands) + " keep=" + std::to_string(keep) + " cap=" + std::to_string(cap);
        const int most = std::min(cap, bands);
        const auto want = sorted_pick(v, M, bands, keep, most);
        const auto l = kq::shadow_layout(bands, 256, M, most);
        const auto k = kq::shadow_work(r.logits.p, bands, 256, M, most);
        std::vector<uint16_t> before;
        for (int rep = 0; rep < 2; ++rep) {
            r.q.memset(r.logits.p, 0x5a, l.bytes);
            r.q.memset(k.seen, 0, size_t(bands + 31) / 32 * 4);
            r.q.memcpy(k.band_best, v.data(), v.size() * 4);
            kq::launch_shadow_select(r.q, k, keep);
            const uint32_t n = r.logits.get<uint32_t>(1, l.count)[0];
            auto got = r.logits.get<uint16_t>(size_t(l.slots), l.selected);
            check(r.logits.get<uint16_t>(size_t(M) * 128, l.ranked) == want.ranked, tag + ": the bands of every row by rank");
            check(n >= 1 && int(n) <= most && n == want.bands.size(), tag + ": " + std::to_string(n) + " bands, not " + std::to_string(want.bands.size()));
            bool tail = true, pins = true;
            for (size_t i = std::min<size_t>(n, got.size()); i < got.size(); ++i) tail = tail && got[i] == kq::kNoBand;
            check(tail, tag + ": the slots behind them are empty");
            got.resize(std::min<size_t>(n, got.size()));
            check(got == want.bands, tag + ": the bands of the reference, ascending");
            for (int m = 0; m < M; ++m)
                pins = pins && std::binary_search(got.begin(), got.end(), want.ranked[size_t(m) * 128]);
            check(pins, tag + ": the best band of every row is there");
            if (rep) check(got == before, tag + ": twice the same");
            before = got;
        }
        capped += int(want.marked) > most, ++ran;
    };
    const auto scores = [](int M, int bands, uint32_t seed, float step) {
        std::vector<float> v(size_t(M) * bands);
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = 3.0f + 2.0f * normal(seed * 7919u + uint32_t(i));
            if (step > 0.0f) v[i] = std::floor(v[i] / step) * step;   // many equal ones
        }
        return v;
    };
    for (int M : {2, 7, 8, 9, 15, 16}) {
        run("random", scores(M, 12628, uint32_t(M), 0.0f), M, 12628, 32, 512);
        run("random, small cap", scores(M, 12628, 50u + uint32_t(M), 0.0f), M, 12628, 64, 64);
        run("ties", scores(M, 12628, 90u + uint32_t(M), 0.5f), M, 12628, 128, 512);
        run("ties, small cap", scores(M, 12628, 91u + uint32_t(M), 1.0f), M, 12628, 128, 67);
        run("one value", std::vector<float>(size_t(M) * 12628, -1.5f), M, 12628, 32, 512);
        auto v = scores(M, 1000, 7u, 0.0f);
        for (size_t i = 0; i < v.size(); ++i) {
            const uint32_t h = mix(uint32_t(i) + 3u) % 16;
            if (h < 5) v[i] = sycl::bit_cast<float>(h % 2 ? 0x7fc00000u : 0xffc00001u);
            else if (h < 9) v[i] = h % 2 ? -0.0f : 0.0f;
            else v[i] = -std::fabs(v[i]);   // so the zeros are the best, and the lower band wins whatever its sign
        }
        run("NaN and zeros of both signs", v, M, 1000, 32, 512);
        std::fill_n(v.begin(), 1000, kNan);                        // row 0 has no band
        std::fill_n(v.begin() + 1000, 1000, -kInf);                // row 1 only -Inf
        v[1000 + 777] = 1.0f;
        if (M > 2) v[2000 + 500] = kInf, v[2000 + 501] = 3.4e38f, v[2000 + 502] = -3.4e38f;
        run("rows of NaN and Inf", v, M, 1000, 128, 64);
        run("NaN alone", std::vector<float>(size_t(M) * 300, kNan), M, 300, 32, 64);
        run("fewer bands than keep", scores(M, 17, 5u, 0.0f), M, 17, 32, 512);
        run("one band", scores(M, 1, 5u, 0.0f), M, 1, 32, 512);
        // Rows of very different size: with a small cap each still gets its share.
        auto g = scores(M, 12628, 17u, 0.0f);
        for (int m = 0; m < M; ++m) for (int b = 0; b < 12628; ++b) g[size_t(m) * 12628 + b] *= std::exp2(float(m) - 8.0f);
        run("rows of different size", g, M, 12628, 64, 64);
        // Every row has a tie of 128 bands of its own.
        auto p = std::vector<float>(size_t(M) * 12628, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int j = 0; j < 128; ++j) p[size_t(m) * 12628 + 12000 - m * 700 + j] = 5.0f;
        run("ties with every best", p, M, 12628, 128, 64);
    }
    run("most bands", scores(4, 65535, 3u, 0.0f), 4, 65535, 128, 300);
    check(capped >= 18 && capped < ran, "select: " + std::to_string(capped) + " of " + std::to_string(ran) + " cases have more bands than cap");
}

std::vector<uint64_t> best16(const float* row, int N, const std::vector<uint16_t>* only) {
    std::vector<uint64_t> keys;
    const auto band = [&](int b) {
        for (int n = b * 16; n < b * 16 + 16; ++n)
            if (const float v = sm::canon_logit(row[n]); sm::live_logit(v)) keys.push_back(sm::order_key(v, uint32_t(n)));
    };
    if (only) for (uint16_t b : *only) band(b);
    else for (int b = 0; b < N / 16; ++b) band(b);
    const size_t take = std::min<size_t>(16, keys.size());
    std::partial_sort(keys.begin(), keys.begin() + ptrdiff_t(take), keys.end());
    keys.resize(take);
    return keys;
}
struct Recall { int top1 = 0, top16 = 0, of1 = 0, of16 = 0; uint32_t bands = 0; };
// One launch against the full one on the same x.
Recall whole(Rig& r, const kq::Df2ShadowArgs& a, float* y, const std::string& tag) {
    r.full(a.w, y, a.vocab, a.K, a.M);
    std::vector<float> full(size_t(a.M) * a.vocab);
    r.q.memcpy(full.data(), y, full.size() * 4).wait_and_throw();
    const auto l = kq::shadow_layout(a.bands(), a.K, a.M, a.most());
    r.q.memset(a.cand_out, 0x5a, size_t(a.M) * 16 * sizeof(sm::Cand));
    r.q.memset(a.counts_out, 0x5a, size_t(a.M) * 4 + 4);
    r.q.memset(a.logits_buf, 0x5a, l.bytes + 256);
    check(kq::try_df2_shadow_head_topk(r.q, a), tag + " accepted");
    const uint32_t n = r.logits.get<uint32_t>(1, l.count)[0];
    auto bands = r.logits.get<uint16_t>(size_t(l.slots), l.selected);
    const auto behind = r.logits.get<uint8_t>(256, l.bytes);
    check(std::all_of(behind.begin(), behind.end(), [](uint8_t v) { return v == 0x5a; }), tag + ": logits behind the workspace untouched");
    check(n >= 1 && n <= uint32_t(a.cap) && n <= uint32_t(a.bands()), tag + ": band count in [1, cap]");
    bands.resize(std::min<size_t>(n, bands.size()));
    bool bands_ok = true;
    for (size_t i = 0; i < bands.size(); ++i) {
        if (bands[i] >= uint32_t(a.bands()) || (i > 0 && bands[i] <= bands[i - 1])) bands_ok = false;
    }
    check(bands_ok, tag + ": selected bands strictly ascending and in range");
    const auto cand = r.cand.get(size_t(a.M) * 16);
    const auto counts = r.counts.get(size_t(a.M) + 1);
    if (a.M <= 15 && n >= 1 && n <= uint32_t(a.cap) && bands_ok) {   // Wave-2O with these bands as its shortlist
        const std::vector<uint32_t> num(counts.begin(), counts.end() - 1);
        kq::Df2HeadTopKArgs e;
        e.type = GGML_Q5_K, e.w = a.w, e.x = a.x, e.act_scratch = a.act_scratch, e.act_cap = a.act_cap, e.logits_buf = a.logits_buf, e.logits_cap = a.logits_cap;
        e.cand_out = a.cand_out, e.counts_out = a.counts_out, e.vocab = a.vocab, e.K = a.K, e.M = a.M, e.extra_bands_host = bands.data(), e.num_extra = int(n);
        r.q.memset(a.cand_out, 0x5a, size_t(a.M) * 16 * sizeof(sm::Cand));
        check(kq::try_df2_head_topk(r.q, e), tag + ": baseline accepted");
        r.q.wait_and_throw();
        const auto base = r.cand.get(size_t(a.M) * 16);
        check(std::memcmp(base.data(), cand.data(), cand.size() * sizeof(sm::Cand)) == 0 && r.counts.get(size_t(a.M)) == num, tag + ": the bits of try_df2_head_topk() on these bands");
    }
    check(counts[size_t(a.M)] == 0x5a5a5a5au, tag + ": no count behind M");
    Recall out;
    out.bands = n;
    std::vector<sm::Cand> want(cand.size());
    std::vector<uint32_t> want_n(static_cast<size_t>(a.M));
    std::memset(static_cast<void*>(want.data()), 0x5a, want.size() * sizeof(sm::Cand));
    if (!bands_ok) return out;
    for (int m = 0; m < a.M; ++m) {
        const auto keys = best16(&full[size_t(m) * a.vocab], a.vocab, &bands), all = best16(&full[size_t(m) * a.vocab], a.vocab, nullptr);
        for (size_t i = 0; i < keys.size(); ++i) want[size_t(m) * 16 + i] = {sm::key_logit(keys[i]), uint32_t(keys[i])};
        want_n[size_t(m)] = uint32_t(keys.size());
        if (all.empty()) continue;
        out.of1++, out.top1 += !keys.empty() && keys[0] == all[0];
        for (uint64_t k : all) out.of16++, out.top16 += std::find(keys.begin(), keys.end(), k) != keys.end();
    }
    check(std::memcmp(cand.data(), want.data(), cand.size() * sizeof(sm::Cand)) == 0, tag + ": candidates are those of the full launch on " + std::to_string(n) + " bands");
    check(std::memcmp(counts.data(), want_n.data(), want_n.size() * 4) == 0, tag + ": counts");
    return out;
}

void head_tests(Rig& r) {
    constexpr int N = 32768;
    const auto tiles = make_tiles(N, kK, 4242u);
    Buffer<uint8_t> w(r.q, tiles.size());
    w.put(tiles.data(), tiles.size());
    Buffer<float> y(r.q, size_t(16) * N);
    for (Shadow mode : {Shadow::q2, Shadow::q1}) {
        Buffer<uint8_t> s(r.q, kq::shadow_bytes(mode, N, kK));
        check(kq::build_shadow_from_q5k(r.q, mode, w.p, N, kK, s.p), "head: build");
        for (int M : {2, 7, 8, 9, 15, 16}) {
            const std::string tag = std::string("head ") + name(mode) + " M=" + std::to_string(M);
            auto a = r.args(mode, w.p, s.p, N, kK, M);
            std::vector<int> rows;
            for (int m = 0; m < M; ++m) rows.push_back(64 + int(mix(uint32_t(m * 31 + M)) % (N - 64)));
            const auto weights = [&](int n, int k) { return weight(tiles.data(), kK, n, k); };
            r.x.put(planted_x(weights, rows, kK, 1.0f, 3u).data(), size_t(M) * kK * 4);
            const Recall p = whole(r, a, y.p, tag + " planted");
            check(p.top1 == M, tag + " planted: the best token of " + std::to_string(p.top1) + " rows of " + std::to_string(M));
            r.x.put(normal_x(M, kK, 40u + uint32_t(M)).data(), size_t(M) * kK * 4);
            whole(r, a, y.p, tag + " noise");
            a.cap = 66;   // 17 groups of 4 threads, two slots of the last without a band
            whole(r, a, y.p, tag + " noise, cap 66");
            a.cap = 512;
            r.x.put(edge_x(M, kK, 41u).data(), size_t(M) * kK * 4);
            whole(r, a, y.p, tag + " zero, NaN, Inf");
            r.x.put(std::vector<float>(size_t(M) * kK, kNan).data(), size_t(M) * kK * 4);
            whole(r, a, y.p, tag + " NaN alone");
        }
    }
}

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + ptrdiff_t(v.size() / 2), v.end());
    return v[v.size() / 2];
}
void bench(Rig& r, const char* gguf) {
    std::vector<uint8_t> tiles;
    Buffer<uint8_t> w(r.q, kq::weight_bytes(GGML_Q5_K, kVocab, kK));
    std::unique_ptr<b70::GGUFFile> file;
    if (gguf) {
        file = std::make_unique<b70::GGUFFile>(gguf);
        const b70::TensorInfo* const t = file->find("output.weight");
        if (!t || t->type != GGML_Q5_K || t->ne[0] != kK || t->ne[1] != kVocab || t->nbytes != w.n) throw std::runtime_error("no Q5_K output.weight of 202048 x 6656");
        for (size_t at = 0; at < w.n; at += size_t(64) << 20)
            r.q.memcpy(w.p + at, t->host_ptr + at, std::min(w.n - at, size_t(64) << 20)).wait_and_throw();
        Buffer<uint8_t> tmp(r.q, size_t(64) << 20);
        check(kq::repack(r.q, GGML_Q5_K, w.p, kVocab, kK, tmp.p, tmp.n), "bench: repack");
        r.q.wait_and_throw();
        tiles = w.get(w.n);
    } else {
        tiles = make_tiles(kVocab, kK, 99u);
        w.put(tiles.data(), tiles.size());
    }
    const auto weights = [&](int n, int k) { return weight(tiles.data(), kK, n, k); };
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    Buffer<uint8_t> flush(r.q, size_t(128) << 20);
    Buffer<float> y(r.q, size_t(16) * kVocab);
    uint32_t turn = 0;
    const auto cold = [&] {   // random words: a constant would be compressed
        const uint32_t s = ++turn * 2654435761u;
        auto* const p = reinterpret_cast<uint32_t*>(flush.p);
        r.q.parallel_for(sycl::nd_range<1>(flush.n / 4, 256), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            p[i] = (uint32_t(i) ^ s) * 2246822519u;
        }).wait_and_throw();
    };
    for (Shadow mode : {Shadow::q2, Shadow::q1}) {
        const size_t bytes = kq::shadow_bytes(mode, kVocab, kK);
        Buffer<uint8_t> s(r.q, bytes);
        std::vector<double> t;
        for (int i = 0; i < 4; ++i) {
            const auto t0 = now();
            check(kq::build_shadow_from_q5k(r.q, mode, w.p, kVocab, kK, s.p), "bench: build");
            r.q.wait_and_throw();
            t.push_back(us(t0, now()) / 1000.0);
        }
        std::printf("BENCH %s: %.2f MB, built in %.2f ms (first %.2f)\n", name(mode), double(bytes) / 1e6, median(t), t[0]);
        for (int M : {15, 8}) {
            const auto a = r.args(mode, w.p, s.p, kVocab, kK, M);
            const auto k = kq::shadow_work(a.logits_buf, a.bands(), kK, M, a.most());
            for (float alpha : {0.5f, 1.0f, 2.0f, 4.0f}) {
                if (M == 8 && alpha != 2.0f) continue;
                Recall sum;
                uint32_t most = 0;
                for (uint32_t rep = 0; rep < 4; ++rep) {
                    std::vector<int> rows;   // every other one a rare token
                    for (int m = 0; m < M; ++m) rows.push_back(m % 2 ? 49152 + int(mix(rep * 100u + uint32_t(m)) % (kVocab - 49152)) : int(mix(rep * 100u + uint32_t(m)) % 49152));
                    r.x.put(planted_x(weights, rows, kK, alpha, rep * 17u + 1u).data(), size_t(M) * kK * 4);
                    const Recall p = whole(r, a, y.p, std::string("bench ") + name(mode));
                    sum.top1 += p.top1, sum.of1 += p.of1, sum.top16 += p.top16, sum.of16 += p.of16, most = std::max(most, p.bands);
                }
                std::printf("RECALL %s M=%d %s alpha=%.1f: top 1 %d/%d, top 16 %d/%d (%.2f%%), at most %u bands\n", name(mode), M, gguf ? "output.weight" : "synthetic",
                            double(alpha), sum.top1, sum.of1, sum.top16, sum.of16, 100.0 * sum.top16 / sum.of16, most);
                if (alpha <= 1.0f) check(sum.top1 == sum.of1, std::string("bench ") + name(mode) + ": top 1 of every planted row");
            }
            const std::function<void()> steps[] = {[&] { kq::launch_quant(r.q, r.x.p, r.act.p, M, kK); }, [&] { kq::launch_shadow_scan(r.q, a, k); },
                                                   [&] { kq::launch_shadow_select(r.q, k, a.keep); }, [&] { kq::launch_shadow_rescore(r.q, a, k); }};
            kq::Df2HeadTopKArgs e;   // the full head and its top 16 in one launch, B70_MUSE_DF2_HEAD_TOPK=1 with all bands
            e.type = GGML_Q5_K, e.w = w.p, e.x = a.x, e.act_scratch = a.act_scratch, e.act_cap = a.act_cap, e.logits_buf = a.logits_buf, e.logits_cap = a.logits_cap;
            e.cand_out = a.cand_out, e.counts_out = a.counts_out, e.vocab = kVocab, e.K = kK, e.M = M, e.base_bands = kVocab / 16;
            std::vector<double> step[4], full, fused, shadow;
            for (int i = 0; i < 22; ++i) {
                cold();
                for (int j = 0; j < 4; ++j) {
                    const auto t0 = now();
                    steps[j]();
                    r.q.wait_and_throw();
                    if (i > 1) step[j].push_back(us(t0, now()));
                }
                for (int j = 0; j < 6; ++j) {   // A B C C B A
                    const int arm = std::min(j, 5 - j);
                    cold();
                    const auto t0 = now();
                    if (arm == 0) r.full(w.p, y.p, kVocab, kK, M);
                    else if (!(arm == 1 ? kq::try_df2_head_topk(r.q, e) : kq::try_df2_shadow_head_topk(r.q, a))) throw std::runtime_error("bench: refused");
                    r.q.wait_and_throw();
                    if (i > 1) (arm == 0 ? full : arm == 1 ? fused : shadow).push_back(us(t0, now()));
                }
            }
            std::printf("BENCH %s M=%d, us with waits: quant %.1f, sums + scan %.1f, select + compact %.1f, rescore + merge %.1f\n", name(mode), M, median(step[0]),
                        median(step[1]), median(step[2]), median(step[3]));
            std::printf("BENCH %s M=%d, us: full Q5_K logits without a top 16 %.1f, with it in one launch %.1f, shadow %.1f | %.3fx, %.3fx\n", name(mode), M, median(full),
                        median(fused), median(shadow), median(full) / median(shadow), median(fused) / median(shadow));
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string only;
        const char* gguf = nullptr;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--only" && i + 1 < argc) only = argv[++i];
            else if (arg == "--gguf" && i + 1 < argc) gguf = argv[++i];
            else throw std::runtime_error("usage: [--only host|build|scan|select|head|bench] [--gguf FILE]");
        }
        sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
        Rig r(q);
        int ran = 0;
        const auto part = [&](const char* what, auto&& f) {
            if (!only.empty() && only != what) return;
            const int c = checks, bad = failures;
            const auto t0 = std::chrono::steady_clock::now();
            f();
            q.wait_and_throw();
            ++ran;
            std::printf("%-6s %s checks=%d failures=%d %.1f s\n", what, failures == bad ? "ok" : "FAIL", checks - c, failures - bad,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
        };
        part("host", [&] { host_tests(r); });
        part("build", [&] { build_tests(r); });
        part("scan", [&] { scan_tests(r); });
        part("select", [&] { select_tests(r); });
        part("head", [&] { head_tests(r); });
        part("bench", [&] { bench(r, gguf); });
        if (!ran) throw std::runtime_error("no section " + only);
        std::printf("GPU_MUSE_2AF_SHADOW %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2AF_SHADOW FAIL exception: %s checks=%d failures=%d\n", e.what(), checks, ++failures);
        return 1;
    }
}
