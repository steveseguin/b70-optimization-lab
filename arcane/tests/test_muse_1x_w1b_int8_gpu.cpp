// Muse Glimmer 1.5 on one B70, wave 1B: s8 x s8 DPAS on the uniform Q4_K tiles (src/models/muse_glimmer_int8_fast.hpp).
//
//   (no flag)    host checks only: sizes, refusals and a scalar model of the kernel arithmetic. Opens no device.
//   --gpu        numerics on the first GPU against FP64, then the cold-DRAM ABBA times (128 MiB flush before every run).
//   --no-bench   numerics only          --rounds N   ABBA rounds per cell (default 5)
//   --only NAME  one shape: project4, wo, gate_up, down, df2_fc or extra
//   --ks N       threads per 16 columns of the split kernels (1, 2, 3, 4 or 8) instead of select_ks
//
// Weights are Q4_K blocks with one scale and one minimum, packed by the production packer. Activations are synthetic (a
// spread of column scales, a few massive columns, a heavy tail for ffn_down), so the errors compare the arms of this test;
// they are not the errors on model activations.
#include "muse_glimmer_int8_fast.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace i8 = b70::muse::i8fast;
namespace vn = b70::q4k_muse_vnni;
using i8::Mode;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

template <class F>
void parallel(int n, F f) {
    const int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (int i = t; i < n; i += threads) f(i); });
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
uint16_t half_bits(float v) {   // truncates; normal range only
    const uint32_t u = std::bit_cast<uint32_t>(v);
    return uint16_t(((u >> 16) & 0x8000u) | ((((u >> 23) & 255u) - 112u) << 10) | ((u >> 13) & 1023u));
}

// ---- weights --------------------------------------------------------------------------------------------------------
// Rows repeat every 64 up to a factor of +-{1/2, 1, 2}, so FP64 has to do 64 rows and swapped columns still show.
constexpr int kPeriod = 64;
int row_exp(int row) { return row / kPeriod % 3 - 1; }
bool row_neg(int row) { return row / kPeriod / 3 % 2; }
double row_factor(int row) { return std::ldexp(row_neg(row) ? -1.0 : 1.0, row_exp(row)); }

struct Weights {
    int n, k;
    std::vector<uint8_t> raw;
    std::vector<vn::PackedUniformQ4KTile16x256> tiles;
    Weights(int n, int k, uint32_t seed)
        : n(n), k(k), raw(size_t(n) * (k / 256) * 144), tiles(vn::packed_bytes(n, k) / vn::kTileBytes) {
        parallel(n, [this, seed](int row) {
            for (int b = 0; b < this->k / 256; ++b) {
                uint8_t* p = raw.data() + (size_t(row) * (this->k / 256) + b) * 144;
                const uint32_t id = mix(seed * 7919u + uint32_t(row % kPeriod) * 1024u + uint32_t(b));
                const uint32_t m = 24u + (id >> 10) % 16u;
                const uint16_t d = uint16_t(0x1400u | (id & 1023u));
                const uint16_t dm = half_bits(7.5f * b70::f16_bits_to_f32(d) / float(m));   // codes centred on zero
                const int shift = row_exp(row) * 1024 + (row_neg(row) ? 0x8000 : 0);
                const uint16_t dr = uint16_t(d + shift), dmr = uint16_t(dm + shift);
                std::memcpy(p, &dr, 2);
                std::memcpy(p + 2, &dmr, 2);
                const uint32_t h[3] = {0x01010101u, (m | ((m & 48u) << 2)) * 0x01010101u, (1u | ((m & 15u) << 4)) * 0x01010101u};
                std::memcpy(p + 4, h, 12);
                for (uint32_t i = 0; i < 128; ++i) {
                    const uint32_t r = mix(id + i * 0x9e3779b9u);
                    const uint32_t lo = (r & 7u) + ((r >> 3) & 7u) + ((r >> 6) & 1u);
                    const uint32_t hi = ((r >> 7) & 7u) + ((r >> 10) & 7u) + ((r >> 13) & 1u);
                    p[16 + i] = uint8_t(lo | (hi << 4));
                }
            }
        });
        if (!vn::uniform_rows(raw.data(), n, k) || !vn::pack_uniform_q4k_rows_to_vnni(raw.data(), n, k, data()))
            throw std::runtime_error("the production packer refused the weights");
    }
    uint8_t* data() { return reinterpret_cast<uint8_t*>(tiles.data()); }
    size_t bytes() const { return tiles.size() * sizeof(tiles[0]); }
};

// ---- activations ----------------------------------------------------------------------------------------------------
std::vector<float> activations(int M, int K, bool heavy, uint32_t seed) {
    std::vector<float> x(size_t(M) * K);
    parallel(M, [&](int m) {
        for (int k = 0; k < K; ++k) {
            const uint32_t id = mix(seed + uint32_t(m) * 65537u) + uint32_t(k);
            float v = normal(id) * std::exp(0.5f * normal(uint32_t(k) ^ 0x5bd1e995u));
            if (heavy) v *= normal(id ^ 0x35a1u);         // SwiGLU rows: a product
            else if (k % 2411 == 77) v *= 30.0f;          // massive columns of a normalized hidden state
            x[size_t(m) * K + k] = v;
        }
    });
    return x;
}
// The values the quantizer stands for, s * q, in FP64.
std::vector<double> rounded(const std::vector<float>& x, Mode mode) {
    const int span = mode == Mode::p32 ? 32 : 256;
    std::vector<double> y(x.size());
    parallel(int(x.size() / 256), [&](int block) {
        for (size_t o = size_t(block) * 256; o < size_t(block + 1) * 256; o += span) {
            float top = 0.0f;
            for (int i = 0; i < span; ++i) top = std::max(top, std::abs(x[o + i]));
            if (top < 1e-30f) continue;
            const float s = std::bit_cast<float>(std::bit_cast<uint32_t>(top * (1.0f / 127.0f)) & ~3u), inv = 1.0f / s;
            for (int i = 0; i < span; ++i) y[o + i] = double(s) * double(std::fma(x[o + i], inv, i8::kBiasF) - i8::kBiasF);
        }
    });
    return y;
}

// ---- FP64 reference ---------------------------------------------------------------------------------------------------
// [M, min(n, 64)] from the Q4_K blocks.
struct Ref {
    int rows;
    std::vector<double> v;
    double at(int m, int row) const { return v[size_t(m) * rows + row % kPeriod] * row_factor(row) / row_factor(row % kPeriod); }
};
template <class T>
Ref reference(const Weights& w, const std::vector<T>& x, int M) {
    Ref ref{std::min(w.n, kPeriod), {}};
    ref.v.resize(size_t(M) * ref.rows);
    parallel(ref.rows, [&](int row) {
        std::vector<double> c(w.k);
        for (int b = 0; b < w.k / 256; ++b) {
            const uint8_t* p = w.raw.data() + (size_t(row) * (w.k / 256) + b) * 144;
            uint32_t h[4];
            std::memcpy(h, p, 16);
            const double d = b70::f16_bits_to_f32(uint16_t(h[0])), lo = b70::f16_bits_to_f32(uint16_t(h[0] >> 16));
            for (int k = 0; k < 256; ++k) c[size_t(b) * 256 + k] = d * vn::raw_nibble(p, k) - lo * double(h[2] & 63u);
        }
        for (int m = 0; m < M; ++m) {
            const T* xm = x.data() + size_t(m) * w.k;
            double s[8] = {};
            for (int k = 0; k < w.k; k += 8)
                for (int i = 0; i < 8; ++i) s[i] += c[k + i] * double(xm[k + i]);
            ref.v[size_t(m) * ref.rows + row] = s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
        }
    });
    return ref;
}
double swiglu(double g, double u) { return g / (1.0 + std::exp(-g)) * u; }

struct Err {
    double num = 0, den = 0, max = 0;
    bool finite = true;
    void add(double got, double want) {
        finite &= bool(std::isfinite(got));
        const double e = std::abs(got - want);
        num += e * e;
        den += want * want;
        max = std::max(max, e);
    }
    double rel() const { return finite ? std::sqrt(num / std::max(den, 1e-300)) : INFINITY; }
};

// Largest relL2 against FP64 that the rounding of the activations may cause. p256 over a single 256-K block has nothing to
// average: one large value sets the only scale, and gate * up carries that error twice (up to 5.8e-2 at K = 256 in the scalar
// model, 3.3e-2 on the card for the Muse shapes). This cap is only a sanity limit. A wrong kernel fails against the scalar model, at 5e-4.
double error_cap(Mode mode, int K) { return mode == Mode::p256 && K == 256 ? 0.08 : 0.05; }

// ---- host checks --------------------------------------------------------------------------------------------------------
// The kernel arithmetic in scalar FP32: nibbles of the packed tile, s32 dots, the bias trick with the alternating signs and
// sum(x) from the rounded values. [M, min(n, 64)]; the sums over K run in one part, as in the team kernels.
struct Block {
    int8_t q[256];
    float s[8], sx, off;
};
Ref model(const Weights& w, const std::vector<float>& x, int M, Mode mode, bool split) {
    const bool p32 = mode == Mode::p32;
    const int span = p32 ? 32 : 256, blocks = w.k / 256;
    std::vector<Block> xb(size_t(M) * blocks);
    parallel(M * blocks, [&](int i) {
        const float* v = x.data() + size_t(i) * 256;
        Block& o = xb[i];
        o.sx = 0.0f;
        float ssum = 0.0f, qsum = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int first = j * 32 / span * span;
            float top = 0.0f, sum = 0.0f;
            for (int e = 0; e < span; ++e) top = std::max(top, std::abs(v[first + e]));
            float s = top < 1e-30f ? 0.0f : std::bit_cast<float>(std::bit_cast<uint32_t>(top * (1.0f / 127.0f)) & ~3u);
            if (p32 && (j & 1)) s = -s;
            const float inv = s == 0.0f ? 0.0f : 1.0f / s;
            for (int e = 0; e < 32; ++e) {
                o.q[j * 32 + e] = int8_t(uint8_t(std::bit_cast<uint32_t>(std::fma(v[j * 32 + e], inv, i8::kBiasF))));
                sum += float(o.q[j * 32 + e]);
            }
            o.s[j] = s;
            o.sx += s * sum;
            ssum += s;
            qsum += sum;
        }
        o.off = ssum * -i8::kBiasF;
        if (!p32) o.sx = o.s[0] * qsum;
    });
    Ref ref{std::min(w.n, kPeriod), {}};
    ref.v.resize(size_t(M) * ref.rows);
    parallel(ref.rows, [&](int row) {
        for (int m = 0; m < M; ++m) {
            float tot = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                const auto& tile = w.tiles[size_t(row / 16) * blocks + b];
                const auto* bytes = reinterpret_cast<const uint8_t*>(tile.q[row % 16]);
                const Block& xo = xb[size_t(m) * blocks + b];
                int32_t dot[8] = {};
                for (int j = 0; j < 8; ++j)
                    for (int e = 0; e < 32; ++e) dot[j] += int(xo.q[j * 32 + e]) * int((bytes[j / 2 * 32 + e] >> (4 * (j & 1))) & 15);
                const float d = tile.d[row % 16], sum = tile.neg_min[row % 16] * xo.sx;
                float blk = xo.off;
                if (p32 && split) {   // the bias leaves with every 32 K
                    for (int j = 0; j < 8; ++j)
                        tot = std::fma(std::fma(std::bit_cast<float>(i8::kBias + dot[j]), xo.s[j], xo.s[j] * -i8::kBiasF), d, tot);
                    tot += sum;
                    continue;
                }
                if (p32) {
                    for (int j = 0; j < 8; ++j) blk = std::fma(std::bit_cast<float>(i8::kBias + dot[j]), xo.s[j], blk);
                } else {
                    int32_t all = 0;
                    for (int d : dot) all += d;
                    blk = float(all) * xo.s[0];
                }
                tot = std::fma(d, blk, tot + sum);
            }
            ref.v[size_t(m) * ref.rows + row] = tot;
        }
    });
    return ref;
}

// Buffers of a small valid call; every refusal changes one argument. try_ is empty in host mode.
struct Refusals {
    static constexpr int N = 32, K = 512, M = 8;
    alignas(64) uint8_t w[4][5 * 2176] = {};
    alignas(64) float x[M * K + 16] = {}, y[4][M * N + 16] = {};
    alignas(64) uint8_t s[8192] = {};

    template <class P, class P4, class G, class Q>
    void run(P project, P4 project4, G gate_up, Q quant) {
        constexpr int big = std::numeric_limits<int>::max();
        for (Mode mode : {Mode::p32, Mode::p256}) {
            const size_t cap = i8::scratch_bytes(M, K, mode);
            const auto no = [&](bool r, const char* what) { check(!r, std::string("refusal: ") + what); };
            const auto p = [&](const uint8_t* w_, const float* x_, void* s_, size_t c, float* y_, int n, int k, int m,
                               bool same = false, int ks = 0) { return project(w_, x_, s_, c, y_, n, k, m, mode, same, ks); };
            no(p(nullptr, x, s, cap, y[0], N, K, M), "project null weights");
            no(p(w[0], nullptr, s, cap, y[0], N, K, M), "project null x");
            no(p(w[0], x, nullptr, cap, y[0], N, K, M), "project null scratch");
            no(p(w[0], x, nullptr, cap, y[0], N, K, M, true), "project null scratch, same input");
            no(p(w[0], x, s, cap, nullptr, N, K, M), "project null y");
            no(p(w[0] + 4, x, s, cap, y[0], N, K, M), "project unaligned weights");
            no(p(w[0], x + 1, s, cap, y[0], N, K, M), "project unaligned x");
            no(p(w[0], x, s + 32, cap, y[0], N, K, M), "project unaligned scratch");
            no(p(w[0], x, s, cap, y[0] + 1, N, K, M), "project unaligned y");
            for (int n : {0, -16, 8, 24, big, big - 15}) no(p(w[0], x, s, cap, y[0], n, K, M), "project N");
            for (int k : {0, -256, 128, 300, big, big - 255}) no(p(w[0], x, s, cap, y[0], N, k, M), "project K");
            for (int m : {0, 1, -8, 513, big}) no(p(w[0], x, s, cap, y[0], N, K, m), "project M");
            for (int ks : {-1, 3, 4, 5, 16}) no(p(w[0], x, s, cap, y[0], N, K, M, false, ks), "project ks");
            no(p(w[0], x, s, cap - 1, y[0], N, K, M), "project scratch too small");
            no(p(w[0], x, s, cap, reinterpret_cast<float*>(s), N, K, M), "project y on scratch");
            no(p(w[0], x, s, cap, x, N, K, M), "project y on x");
            no(p(w[0], x, x, cap, y[0], N, K, M), "project scratch on x");
            no(p(w[0], x, s, cap, reinterpret_cast<float*>(w[0]), N, K, M), "project y on weights");
            no(p(w[0], x, s, cap, reinterpret_cast<float*>(UINTPTR_MAX - 63), N, K, M), "project y wraps");

            const auto p4 = [&](int bad, const uint8_t* wb, float* yb, int nb, int k = K, int m = M) {
                const uint8_t* ws[4] = {w[0], w[1], w[2], w[3]};
                float* ys[4] = {y[0], y[1], y[2], y[3]};
                int ns[4] = {N, 16, 16, N};
                ws[bad] = wb;
                ys[bad] = yb;
                ns[bad] = nb;
                return project4(ws, x, s, cap, ys, ns, k, m, mode, false, 0);
            };
            for (int j = 0; j < 4; ++j) {
                no(p4(j, nullptr, y[j], N), "project4 null weights");
                no(p4(j, w[j] + 8, y[j], N), "project4 unaligned weights");
                no(p4(j, w[j], nullptr, N), "project4 null y");
                no(p4(j, w[j], y[(j + 1) % 4], N), "project4 two equal outputs");
                for (int n : {0, 20, -16, big - 15, i8::kMaxDim}) no(p4(j, w[j], y[j], n), "project4 width");
            }
            no(p4(0, w[0], y[0], N, K + 1), "project4 K");
            no(p4(0, w[0], y[0], N, K, 1), "project4 M");

            const auto g = [&](const uint8_t* g_, const uint8_t* u_, float* y_, int n, int k, int m) {
                return gate_up(g_, u_, x, s, cap, y_, n, k, m, mode, false, 0);
            };
            no(g(nullptr, w[1], y[0], N, K, M), "gate_up null gate");
            no(g(w[0], nullptr, y[0], N, K, M), "gate_up null up");
            no(g(w[0], w[1] + 16, y[0], N, K, M), "gate_up unaligned up");
            no(g(w[0], w[1], reinterpret_cast<float*>(w[1]), N, K, M), "gate_up y on up");
            no(g(w[0], w[1], y[0], 40, K, M), "gate_up N");
            no(g(w[0], w[1], y[0], N, 100, M), "gate_up K");
            no(g(w[0], w[1], y[0], N, K, 513), "gate_up M");

            no(quant(nullptr, s, cap, M, K, mode, false), "quant null x");
            no(quant(x, nullptr, cap, M, K, mode, false), "quant null scratch");
            no(quant(x, s, cap - 1, M, K, mode, false), "quant scratch too small");
            no(quant(x, s, cap - 1, M, K, mode, true), "quant scratch too small, same input");
            no(quant(x, s, cap, M, big - 255, mode, false), "quant K");
        }
    }
    bool clean() const {   // nothing was submitted
        const auto zero = [](const auto& a) {
            const auto* p = reinterpret_cast<const uint8_t*>(&a);
            return std::all_of(p, p + sizeof(a), [](uint8_t v) { return v == 0; });
        };
        return zero(w) && zero(x) && zero(y) && zero(s);
    }
};

void config_tests() {
    using b70::QualityMode;
    const auto parse = [](const char* on, const char* mode, const char* m, bool complains = false) {
        std::string problems;
        const i8::Config c = i8::parse_config(on, mode, m, &problems);
        check(problems.empty() != complains, "config: complaint about " + std::string(on ? on : "-") + " " + (mode ? mode : "-") + " " + (m ? m : "-"));
        return c;
    };
    const auto same = [](const i8::Config& a, const i8::Config& b) { return a.on == b.on && a.forced == b.forced && a.min_m == b.min_m; };
    const i8::Config def = parse(nullptr, nullptr, nullptr);
    check(def.on && !def.forced && def.min_m == 2, "config: defaults");
    for (const char* on : {"", "auto", "1", "on", "true"}) check(same(parse(on, "", ""), def), "config: on");
    for (const char* off : {"0", "off", "false"}) check(!parse(off, nullptr, nullptr).on, "config: off");
    check(same(parse("yes?", "p64", "4x", true), def), "config: unknown values keep the defaults");
    for (const auto& [text, want] : {std::pair{"-3", 2}, {"0", 2}, {"2", 2}, {"5", 5}, {"16", 16}, {"99", 16}, {"99999999999999999999", 16}})
        check(parse(nullptr, nullptr, text).min_m == want, "config: min_m");
    check(!i8::Config{}.enabled(QualityMode::Speed), "config: a caller that passes none gets none");
    // Lossless is off whatever is set, also between other modes: the answer depends on the mode asked for alone.
    for (const char* on : {"auto", "1", "0"})
        for (const char* mode : {"auto", "p32", "p256"}) {
            const i8::Config c = parse(on, mode, nullptr);
            for (QualityMode q : {QualityMode::Balanced, QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed, QualityMode::Lossless}) {
                check(c.enabled(q) == (*on != '0' && q != QualityMode::Lossless), "config: enabled");
                const Mode want = !std::strcmp(mode, "p32") ? Mode::p32 : !std::strcmp(mode, "p256") || q == QualityMode::Speed ? Mode::p256 : Mode::p32;
                check(c.mode(q) == want, "config: mode");
            }
        }

    // The scratch shared with the BF16 kernels.
    i8::ScratchUse use;
    const float x[2] = {};
    const i8::ScratchUse::Input in{x, 8, 6656, Mode::p32};
    const auto reused = [&](i8::ScratchUse::Input i, bool same_input) {
        bool r = false;
        check(use.run_int8(i, same_input, [&](bool s) { r = s; return true; }), "scratch: launched");
        return r;
    };
    check(use.reuse_bf16(true) && !use.reuse_bf16(false), "scratch: BF16 alone keeps the caller's same_input");
    check(!reused(in, true), "scratch: nothing to reuse behind BF16");
    check(reused(in, true) && !reused(in, false), "scratch: reuse needs the caller's word");
    for (const auto& other : {i8::ScratchUse::Input{x + 1, 8, 6656, Mode::p32}, {x, 7, 6656, Mode::p32}, {x, 8, 4096, Mode::p32}, {x, 8, 6656, Mode::p256}}) {
        check(!reused(other, true) && !reused(in, true), "scratch: another x, M, K or mode");
    }
    check(!use.run_int8(in, true, [](bool) { return false; }) && !use.reuse_bf16(true), "scratch: BF16 behind int8 packs again, also after a refusal");
    check(use.reuse_bf16(true) && !reused(in, true), "scratch: int8 behind BF16 rounds again");
}

void host_tests() {
    config_tests();
    // Sizes against a direct count, monotonic in M, and inside the graph's scratch.
    for (int K : {256, 4096, 6656, 19968, 33280}) {
        size_t last = 0;
        for (int M = 2; M <= 512; ++M) {
            const size_t rows = i8::pad_rows(M), blocks = K / 256;
            const size_t p32 = rows * K + rows * blocks * 8 * 4 + rows * blocks * 8;   // int8, scales, sum and offset
            const size_t p256 = rows * K + rows * blocks * 8;
            check(rows >= size_t(M) && rows % 8 == 0 && i8::scratch_bytes(M, K, Mode::p32) == p32 &&
                  i8::scratch_bytes(M, K, Mode::p256) == p256, "scratch_bytes M=" + std::to_string(M));
            check(p32 >= last && p32 <= i8::prefill_packed_bytes(K), "scratch_bytes fits prefill_packed");
            last = p32;
        }
    }
    check(i8::prefill_packed_bytes(33280) == size_t(65) << 19, "prefill_packed is 32.5 MiB");
    for (int M : {-1, 0, 1, 513}) check(i8::scratch_bytes(M, 6656) == 0, "scratch_bytes M out of range");
    for (int K : {-256, 0, 255, 6657, std::numeric_limits<int>::max()}) check(i8::scratch_bytes(8, K) == 0, "scratch_bytes K out of range");
    for (int width : {16, 1024, 6656, 8704, 19968, 1 << 20})
        for (int K : {256, 512, 768, 6656, 33280}) {
            const int ks = i8::select_ks(width, K);
            check(i8::ks_ok(ks, K) && (ks == 1 || width / 16 * ks <= 2048), "select_ks");
        }
    check(i8::select_ks(8704, 6656) == 3 && i8::select_ks(6656, 4096) == 4 && i8::select_ks(19968, 6656) == 1, "select_ks of the Muse shapes");

    auto r = std::make_unique<Refusals>();
    const auto quant = [](const float* x, void* s, size_t c, int M, int K, Mode mode, bool same) { return i8::quant_ok(x, s, c, M, K, mode, same); };
    const auto proj = [](const uint8_t* w, const float* x, void* s, size_t c, float* y, int N, int K, int M, Mode mode, bool same, int ks) {
        return i8::project_ok(w, x, s, c, y, N, K, M, mode, same, ks); };
    const auto proj4 = [](const uint8_t* const (&w)[4], const float* x, void* s, size_t c, float* const (&y)[4], const int (&n)[4], int K, int M,
                          Mode mode, bool same, int ks) { return i8::project4_ok(w, x, s, c, y, n, K, M, mode, same, ks); };
    const auto gu = [](const uint8_t* g, const uint8_t* u, const float* x, void* s, size_t c, float* y, int N, int K, int M, Mode mode, bool same, int ks) {
        return i8::gate_up_ok(g, u, x, s, c, y, N, K, M, mode, same, ks); };
    r->run(proj, proj4, gu, quant);
    const size_t cap = i8::scratch_bytes(8, 512);
    check(proj(r->w[0], r->x, r->s, cap, r->y[0], 32, 512, 8, Mode::p32, false, 0), "a valid project is accepted");
    check(proj(r->w[0], nullptr, r->s, cap, r->y[0], 32, 512, 8, Mode::p32, true, 0), "same input needs no x");
    check(proj4({r->w[0], r->w[1], r->w[2], r->w[3]}, r->x, r->s, cap, {r->y[0], r->y[1], r->y[2], r->y[3]}, {32, 16, 16, 32}, 512, 8,
                Mode::p32, false, 0), "a valid project4 is accepted");
    check(gu(r->w[0], r->w[1], r->x, r->s, cap, r->y[0], 32, 512, 8, Mode::p32, false, 0), "a valid gate_up is accepted");

    for (const auto& [K, heavy] : {std::pair{4096, false}, {6656, false}, {19968, true}, {33280, false}}) {
        constexpr int M = 8;
        const Weights w(kPeriod, K, 5);
        const auto x = activations(M, K, heavy, 9);
        const Ref exact = reference(w, x, M);
        for (const auto& [name, mode, split] : {std::tuple{"p32 split", Mode::p32, true}, {"p32 team", Mode::p32, false}, {"p256", Mode::p256, false}}) {
            const Ref want = reference(w, rounded(x, mode), M), got = model(w, x, M, mode, split);
            Err kernel, total;
            for (int m = 0; m < M; ++m)
                for (int row = 0; row < kPeriod; ++row) {
                    kernel.add(got.at(m, row), want.at(m, row));
                    total.add(got.at(m, row), exact.at(m, row));
                }
            std::printf("HOST_MODEL K=%-5d %-9s relL2 vs FP64 %.3e, of which FP32 arithmetic %.3e\n", K, name, total.rel(), kernel.rel());
            // The p32 team kernels round next to 1.5 * 2^23 * scale, the others only exact values.
            check(kernel.rel() < (mode == Mode::p32 && !split ? 0.25 * total.rel() : 1e-5), "the FP32 arithmetic is below the rounding of the activations");
            check(total.rel() < 0.05, "model error");
        }
    }
    {   // The gate / up shape with a single 256-K block, as "extra" below: its caps hold for the scalar model.
        constexpr int M = 511;
        const Weights g(48, 256, 11), u(48, 256, 24);
        const auto x = activations(M, 256, false, 21);
        const Ref eg = reference(g, x, M), eu = reference(u, x, M);
        for (Mode mode : {Mode::p32, Mode::p256}) {
            const Ref mg = model(g, x, M, mode, true), mu = model(u, x, M, mode, true);
            Err e;
            double worst = 0;
            for (int m = 0; m < M; ++m) {
                for (int row = 0; row < 48; ++row) e.add(swiglu(mg.at(m, row), mu.at(m, row)), swiglu(eg.at(m, row), eu.at(m, row)));
                if (m) worst = std::max(worst, e.rel());   // rows 0 .. m, at least two
            }
            std::printf("HOST_MODEL K=256 gate_up %-4s relL2 vs FP64 at most %.3e over M=2..%d\n", i8::mode_name(mode), worst, M);
            check(worst < error_cap(mode, 256), "model error of one 256-K block");
        }
    }
    std::printf("HOST_MUSE_W1B %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
// ---- device -------------------------------------------------------------------------------------------------------------
constexpr size_t kFlush = size_t(128) << 20, kGuard = 4096;
constexpr const char* kArm[4] = {"int8-p32", "int8-p256", "bf16-2p", "bf16-1p"};

struct Buffer {
    sycl::queue& q;
    void* p;
    Buffer(sycl::queue& q, size_t bytes) : q(q), p(sycl::aligned_alloc_device(64, bytes, q)) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    template <class T> T* as() { return static_cast<T*>(p); }
};

struct Options {
    bool bench = true;
    int rounds = 5, ks = 0;
    std::string only;
};

// SwiGLU of two projections, as launch_swiglu does it after the separate BF16 prefill projections.
void swiglu_kernel(sycl::queue& q, const float* g, const float* u, float* y, size_t count) {
    q.parallel_for(sycl::nd_range<1>((count + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < count) y[i] = b70::q4k_uniform::swiglu_value(g[i], u[i]);
    });
}

enum class Kind { project, project4, gate_up };
struct Case {
    const char* name;
    Kind kind;
    std::vector<int> n;   // one width, four, or gate = up
    int K;
    bool heavy;
    std::vector<int> ms;
    bool bench;
};

struct Runner {
    sycl::queue& q;
    const Case& c;
    const Options& o;
    int max_m, width = 0;
    std::vector<Weights> host;
    std::vector<std::unique_ptr<Buffer>> w;
    std::vector<float> xh;
    size_t scratch_cap;
    Buffer x, scratch, sums, partials, y, up;

    static int out_width(const Case& c) {
        int s = 0;
        for (int n : c.n) s += n;
        return s;
    }
    Runner(sycl::queue& q, const Case& c, const Options& o)
        : q(q), c(c), o(o), max_m(*std::max_element(c.ms.begin(), c.ms.end())), width(out_width(c)),
          xh(activations(max_m, c.K, c.heavy, 21)), scratch_cap(i8::prefill_packed_bytes(c.K)),
          x(q, xh.size() * 4), scratch(q, scratch_cap + kGuard), sums(q, size_t(256) * (c.K / 256) * 4),
          partials(q, vn::kMaxPartialsFloats2M * 4), y(q, size_t(max_m) * width * 4 + kGuard),
          up(q, size_t(max_m) * width * 4) {
        const int matrices = c.kind == Kind::project ? 1 : c.kind == Kind::gate_up ? 2 : 4;
        for (int j = 0; j < matrices; ++j) {
            host.emplace_back(c.n[c.kind == Kind::gate_up ? 0 : j], c.K, 11u + 13u * j);
            w.push_back(std::make_unique<Buffer>(q, host.back().bytes()));
            q.memcpy(w.back()->p, host.back().data(), host.back().bytes()).wait_and_throw();
        }
        q.memcpy(x.p, xh.data(), xh.size() * 4).wait_and_throw();
    }
    size_t weight_bytes() const {
        size_t s = 0;
        for (const auto& h : host) s += h.bytes();
        return s;
    }
    uint8_t* weights(int j) { return w[j]->as<uint8_t>(); }
    // The outputs of project4 lie behind each other, [M, n0], [M, n1] ...
    size_t out_at(int j, int M) const {
        size_t s = 0;
        for (int i = 0; i < j; ++i) s += size_t(M) * c.n[i];
        return s;
    }

    void int8(Mode mode, int M, bool same = false, int ks = -1) {
        if (ks < 0) ks = i8::ks_ok(o.ks, c.K) ? o.ks : 0;
        float* const out = y.as<float>();
        const float* in = x.as<float>();
        bool ok = false;
        if (c.kind == Kind::project) ok = i8::try_project(q, weights(0), in, scratch.p, scratch_cap, out, width, c.K, M, mode, same, ks);
        else if (c.kind == Kind::gate_up)
            ok = i8::try_gate_up_swiglu(q, weights(0), weights(1), in, scratch.p, scratch_cap, out, width, c.K, M, mode, same, ks);
        else
            ok = i8::try_project4(q, {weights(0), weights(1), weights(2), weights(3)}, in, scratch.p, scratch_cap,
                                  {out, out + out_at(1, M), out + out_at(2, M), out + out_at(3, M)},
                                  {c.n[0], c.n[1], c.n[2], c.n[3]}, c.K, M, mode, same, ks);
        if (!ok) throw std::runtime_error(std::string(c.name) + ": a valid call was refused");
    }
    // The production kernels: K split up to 16 rows, then the prefill kernels, at most 256 rows at a time.
    void bf16(int planes, int M) {
        auto* pack = scratch.as<vn::bf16>();
        auto *sx = sums.as<float>(), *part = partials.as<float>();
        for (int m0 = 0; m0 < M; m0 += 256) {
            const int m = std::min(256, M - m0);
            const float* in = x.as<float>() + size_t(m0) * c.K;
            const auto out = [&](int j) { return y.as<float>() + out_at(j, M) + size_t(m0) * c.n[j]; };
            if (c.kind == Kind::project4) {
                const uint8_t* const ws[4] = {weights(0), weights(1), weights(2), weights(3)};
                float* const ys[4] = {out(0), out(1), out(2), out(3)};
                const int ns[4] = {c.n[0], c.n[1], c.n[2], c.n[3]};
                if (m <= 16) vn::dpas_project4(q, ws, in, pack, sx, part, ys, ns, c.K, m, planes, vn::select_project4_ks(m, ns, c.K), false,
                                               vn::vnni_streaming_for(width, c.K));
                else vn::dpas_prefill4(q, ws, in, ys, ns, c.K, m, pack, sx, planes);
            } else if (c.kind == Kind::project) {
                if (m <= 16) vn::dpas_project(q, weights(0), in, pack, sx, part, out(0), width, c.K, m, planes,
                                              vn::select_project_ks(m, width, c.K), false, vn::vnni_streaming_for(width, c.K));
                else vn::dpas_prefill(q, weights(0), in, out(0), width, c.K, m, pack, sx, planes);
            } else if (M <= 16) {
                vn::dpas_gate_up_swiglu(q, weights(0), weights(1), in, pack, sx, part, out(0), width, c.K, m, planes,
                                        vn::select_gate_up_ks(m, width, c.K), false, vn::vnni_streaming_for(2 * width, c.K));
            } else {
                float* const u = up.as<float>() + size_t(m0) * width;
                if (m >= 9) {
                    vn::dpas_prefill(q, weights(0), in, out(0), width, c.K, m, pack, sx, planes);
                    vn::dpas_prefill(q, weights(1), in, u, width, c.K, m, pack, sx, planes, true);
                } else {   // the last rows behind a block of 256
                    const int ks = vn::select_project_ks(m, width, c.K);
                    vn::dpas_project(q, weights(0), in, pack, sx, part, out(0), width, c.K, m, planes, ks);
                    vn::dpas_project(q, weights(1), in, pack, sx, part, u, width, c.K, m, planes, ks, true);
                }
            }
        }
        if (c.kind == Kind::gate_up && M > 16) swiglu_kernel(q, y.as<float>(), up.as<float>(), y.as<float>(), size_t(M) * width);
    }
    void run(int arm, int M) {
        if (arm < 2) int8(arm ? Mode::p256 : Mode::p32, M);
        else bf16(arm == 2 ? 2 : 1, M);
    }

    std::vector<float> read(int M) {
        std::vector<float> v(size_t(M) * width);
        q.memcpy(v.data(), y.p, v.size() * 4).wait_and_throw();
        return v;
    }
    Err compare(const std::vector<float>& got, const std::vector<Ref>& ref, int M) const {
        Err e;
        for (size_t j = 0; j < c.n.size(); ++j) {
            const float* p = got.data() + out_at(int(j), M);
            for (int m = 0; m < M; ++m)
                for (int row = 0; row < c.n[j]; ++row)
                    e.add(p[size_t(m) * c.n[j] + row], c.kind == Kind::gate_up ? swiglu(ref[0].at(m, row), ref[1].at(m, row))
                                                                               : ref[j].at(m, row));
        }
        return e;
    }
    bool guard_ok(uint8_t* p) {
        std::vector<uint8_t> v(kGuard);
        q.memcpy(v.data(), p, kGuard).wait_and_throw();
        return std::all_of(v.begin(), v.end(), [](uint8_t b) { return b == 0x5a; });
    }

    void numerics() {
        std::vector<Ref> exact, m32, m32_split, m256;
        for (const auto& h : host) {
            exact.push_back(reference(h, xh, max_m));
            m32.push_back(model(h, xh, max_m, Mode::p32, false));
            m32_split.push_back(model(h, xh, std::min(max_m, i8::kSplitRows), Mode::p32, true));
            m256.push_back(model(h, xh, max_m, Mode::p256, false));
        }
        for (int M : c.ms) {
            const std::string at = std::string(c.name) + " M=" + std::to_string(M);
            Err e[4], dev[2];
            for (int arm = 0; arm < 4; ++arm) {
                const Mode mode = arm ? Mode::p256 : Mode::p32;
                uint8_t* const y_end = y.as<uint8_t>() + size_t(M) * width * 4;
                uint8_t* const s_end = scratch.as<uint8_t>() + (arm < 2 ? i8::scratch_bytes(M, c.K, mode) : scratch_cap);
                q.memset(y_end, 0x5a, kGuard);
                q.memset(s_end, 0x5a, kGuard);
                run(arm, M);
                q.wait_and_throw();
                const auto got = read(M);
                e[arm] = compare(got, exact, M);
                check(e[arm].finite, at + " " + kArm[arm] + " finite");
                if (arm >= 2) continue;
                check(guard_ok(y_end) && guard_ok(s_end), at + " " + kArm[arm] + " writes past its output or scratch");
                dev[arm] = compare(got, arm ? m256 : i8::split_rows(M, c.kind == Kind::gate_up) ? m32_split : m32, M);
                // The model differs only in the order of the sums over K, and where a last bit of 1 / scale moves a rounding.
                check(dev[arm].rel() < 5e-4, at + " " + kArm[arm] + " differs from the scalar model: " + std::to_string(dev[arm].rel()));
                q.memset(y.p, 0x5a, size_t(M) * width * 4);
                int8(mode, M, true);
                const auto again = read(M);
                check(std::memcmp(got.data(), again.data(), got.size() * 4) == 0, at + " " + kArm[arm] + " same_input changes bits");
            }
            check(e[0].rel() < error_cap(Mode::p32, c.K) && e[1].rel() < error_cap(Mode::p256, c.K), at + " int8 error");
            check(e[2].rel() < 1e-4, at + " bf16-2p baseline");
            std::printf("NUM %-9s M=%-3d relL2 p32 %.2e p256 %.2e bf16-2p %.2e bf16-1p %.2e | max_abs %.2e %.2e %.2e %.2e | vs scalar model %.1e %.1e\n",
                        c.name, M, e[0].rel(), e[1].rel(), e[2].rel(), e[3].rel(), e[0].max, e[1].max, e[2].max, e[3].max,
                        dev[0].rel(), dev[1].rel());
            std::fflush(stdout);
        }
    }

    void bench(uint8_t* flush) {
        const double bytes = double(weight_bytes());
        for (int M : c.ms) {
            std::vector<double> t[4];
            for (int round = -1; round < o.rounds; ++round)   // the first one warms up
                for (int i = 0; i < 8; ++i) {
                    const int arm = i < 4 ? i : 7 - i;
                    q.memset(flush, 0x5a ^ i, kFlush).wait_and_throw();   // evict L2: cold-DRAM weights
                    const auto start = std::chrono::steady_clock::now();
                    run(arm, M);
                    q.wait_and_throw();
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    if (round >= 0) t[arm].push_back(us);
                }
            double med[4];
            for (int a = 0; a < 4; ++a) {
                std::sort(t[a].begin(), t[a].end());
                med[a] = (t[a][(t[a].size() - 1) / 2] + t[a][t[a].size() / 2]) / 2;
            }
            std::printf("ABBA %-9s M=%-3d us", c.name, M);
            for (double v : med) std::printf(" %9.1f", v);
            std::printf(" | GB/s");
            for (double v : med) std::printf(" %6.1f", bytes / v * 1e-3);
            std::printf(" | p32 x%.3f of 2p x%.3f of 1p | p256 x%.3f of 2p x%.3f of 1p\n", med[2] / med[0], med[3] / med[0],
                        med[2] / med[1], med[3] / med[1]);
            std::fflush(stdout);
        }
    }
};

// Every split width gives the same values up to FP32 sums, NaN stays in its row, and refused calls submit nothing.
void special_tests(sycl::queue& q, const Options& o) {
    const Case c{"special", Kind::project, {160}, 2048, false, {16}, false};
    Runner r(q, c, o);
    const int M = 16;
    for (Mode mode : {Mode::p32, Mode::p256}) {
        const std::vector<Ref> want{model(r.host[0], r.xh, M, mode, true)};
        for (int ks : {1, 2, 3, 4, 8}) {
            r.int8(mode, M, false, ks);
            check(r.compare(r.read(M), want, M).rel() < 5e-4, "split ks=" + std::to_string(ks));
        }
        for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            auto xs = r.xh;
            xs[size_t(5) * c.K + 777] = bad;
            q.memcpy(r.x.p, xs.data(), xs.size() * 4).wait_and_throw();
            r.int8(mode, M);
            const auto got = r.read(M);
            bool ok = true;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < r.width; ++n) ok &= std::isfinite(got[size_t(m) * r.width + n]) == (m != 5);
            check(ok, "a non-finite activation reaches its row and no other");
        }
        q.memcpy(r.x.p, r.xh.data(), r.xh.size() * 4).wait_and_throw();
    }
    auto bad = std::make_unique<Refusals>();
    bad->run([&](auto&&... a) { return i8::try_project(q, a...); },
             [&](auto&&... a) { return i8::try_project4(q, a...); },
             [&](auto&&... a) { return i8::try_gate_up_swiglu(q, a...); },
             [&](auto&&... a) { return i8::try_quant_act(q, a...); });
    q.wait_and_throw();
    check(bad->clean(), "a refused call wrote something");
    sycl::queue loose(q.get_context(), q.get_device());
    check(!i8::try_quant_act(loose, r.x.as<float>(), r.scratch.p, r.scratch_cap, M, c.K, Mode::p32), "an out-of-order queue is refused");
}

void gpu_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                  sycl::property::queue::in_order{});
    std::printf("DEV %s driver %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    const std::vector<int> ms{2, 4, 6, 8, 12, 16, 32, 64, 128, 256, 512};
    const std::vector<int> tails{2, 3, 5, 7, 9, 15, 17, 20, 25, 31, 33, 47, 100, 127, 129, 200, 257, 300, 511};
    const Case cases[] = {
        {"project4", Kind::project4, {4096, 256, 256, 4096}, 6656, false, ms, true},
        {"wo", Kind::project, {6656}, 4096, false, ms, true},
        {"gate_up", Kind::gate_up, {19968}, 6656, false, ms, true},
        {"down", Kind::project, {6656}, 19968, true, ms, true},
        {"df2_fc", Kind::project, {6656}, 33280, false, ms, true},
        // Row tails, odd numbers of column tiles and K below eight blocks.
        {"extra", Kind::project, {336}, 768, false, tails, false},
        {"extra", Kind::project4, {48, 16, 80, 32}, 1280, false, tails, false},
        {"extra", Kind::gate_up, {48}, 256, false, tails, false},
    };
    if (o.only.empty() || o.only == "extra") special_tests(q, o);
    std::unique_ptr<Buffer> flush;
    if (o.bench) flush = std::make_unique<Buffer>(q, kFlush);
    bool matched = false;
    for (const Case& c : cases) {
        if (!o.only.empty() && o.only != c.name) continue;
        matched = true;
        Runner r(q, c, o);
        std::printf("CASE %s width=%d K=%d weights=%.1f MB scratch(M=%d) p32=%zu p256=%zu of %zu bytes, ks=%d\n", c.name, r.width, c.K,
                    double(r.weight_bytes()) * 1e-6, r.max_m, i8::scratch_bytes(r.max_m, c.K, Mode::p32),
                    i8::scratch_bytes(r.max_m, c.K, Mode::p256), r.scratch_cap,
                    o.ks && i8::ks_ok(o.ks, c.K) ? o.ks : i8::select_ks(r.width, c.K));
        r.numerics();
        if (o.bench && c.bench) {
            std::printf("ABBA %-9s       us %9s %9s %9s %9s\n", c.name, kArm[0], kArm[1], kArm[2], kArm[3]);
            r.bench(flush->as<uint8_t>());
        }
    }
    check(matched, "--only names no shape");
    std::printf("GPU_MUSE_W1B %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
}
#endif
} // namespace

int main(int argc, char** argv) {
    bool gpu = false;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    Options o;
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu") { gpu = true; continue; }
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
        if (a == "--no-bench") { o.bench = false; continue; }
        if (i + 1 < argc && (a == "--rounds" || a == "--ks")) {
            const char* s = argv[++i];
            int val = 0;
            const char* end = s + std::strlen(s);
            const auto [ptr, ec] = std::from_chars(s, end, val);
            if (ec != std::errc{} || ptr != end || (a == "--rounds" && val < 1) ||
                (a == "--ks" && val != 0 && val != 1 && val != 2 && val != 3 && val != 4 && val != 8)) {
                std::fprintf(stderr, "invalid value for %s: %s\n", a.c_str(), s);
                return 2;
            }
            if (a == "--rounds") o.rounds = val;
            else o.ks = val;
            continue;
        }
        if (i + 1 < argc && a == "--only") { o.only = argv[++i]; continue; }
#endif
        std::fprintf(stderr, "unknown argument %s\n", a.c_str());
        return 2;
    }
    try {
        host_tests();
        if (gpu) {
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
            gpu_tests(o);
#else
            throw std::runtime_error("--gpu needs the BMG build");
#endif
        }
    } catch (const std::exception& e) {
        std::printf("ERROR %s\n", e.what());
        return 1;
    }
    return failures ? 1 : 0;
}
