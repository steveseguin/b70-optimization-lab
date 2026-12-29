// Wave-2AR: chain_all of muse_glimmer_iq_strip_q8p.hpp (I-quants and Q2_0 with one scale per 256 K and WEIGHTS rounded to int8) and its strips in VNNI
// order, against FP64 sums of the exact FP32 weights, against DpasKernel and against Hybrid-B of Wave-2AQ (chain_all = false).
// test_muse_2aq_iq_strip_v2_gpu.cpp stays the test of Hybrid-B with other budgets of L2.
// Decoupled: no umbrella header. Compile with build.sh's flags:
//   -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31
// Sections, all by default, or one of them with --only:
//   guards  on the CPU, every value of every grid times every scale under every largest scale: the code is in -127 .. 127 and near what it stands for.
//           Which type has which arithmetic and may share rounded x. plan() and try_launch() refuse what they must and write nothing then. The strip of the
//           device, read back: every code at its place, times its unit, is the weight. Scales of zero, NaN, Inf, -0.0 and next to nothing, and x of the kind,
//           stay in their rows
//   exact   x of integers up to 127, which int8 holds as they are. relL2 <= 1e-6 wherever weights are exact: p32 of all I-quants and Q2_0, Q3_K, Q2_K, and
//           chain_all of matrices whose scales are small enough. Else the error of the rounded weights alone, <= 1e-2
//   parity  gaussian x with outliers: relL2 of chain_all <= 2e-2, and that of Hybrid-B and DpasKernel. Groups of matrices that share x: one rounding for
//           all with chain_all, the same bits as with x rounded for each
//   bench   A B C C B A of DpasKernel, Hybrid-B and chain_all, L2 flushed (cold) and x just written (warm). Behind them the device times from a queue with
//           profiling. Q3_K and Q2_K have the same arithmetic in both strips: what they differ by is the noise
// --type takes one type, by name or by its place in kTypes. bench has the first seven, and is refused for the others.
// --quick: two shapes, fewer repetitions.
// Exit code: 0 only if every section asked for has checked something and nothing failed, 1 for failures, 2 for a bad command line.
// Kernels: 11 UnpackKernel, 2 QuantKernel, 4 StripQ8pTeamKernel, 11 DpasKernel, 1 CopyKernel: 29.
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"

// The launches of these two headers are not templates and would bring a hundred kernels. They submit through prof_emit(): inside sizeof the
// submission is checked but not instantiated, and no kernel comes of it. So their launch functions do NOTHING in this file. The kernels
// themselves are the shipped ones, and baseline() submits those that it needs.
template <size_t>
inline sycl::event muted_launch() { return {}; }
#define prof_emit(...) ::muted_launch<sizeof(__VA_ARGS__)>()
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"
#undef prof_emit
#include "../src/models/muse_glimmer_iq_strip_q8p.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::printf("test_muse_2ar_iq_strip_v3_gpu: skipped (B70_XE_LPG/host-only)\n");
    return 0;
}
#else
namespace iq = b70::muse::iqfast;
namespace k23 = b70::muse::k23fast;
namespace st = b70::muse::iqstrip;
namespace id = b70::iquant_detail;


namespace {
constexpr uint32_t kTypes[] = {b70::GGML_IQ3_S, b70::GGML_IQ3_XXS, b70::GGML_IQ2_S, b70::GGML_Q2_K,   b70::GGML_Q3_K,  b70::GGML_IQ4_XS,
                               b70::GGML_Q2_0,  b70::GGML_IQ1_S,    b70::GGML_IQ1_M, b70::GGML_IQ2_XS, b70::GGML_IQ2_XXS};
// Those that bench takes.
constexpr bool benched(uint32_t t) {
    for (int i = 0; i < 7; ++i)
        if (kTypes[i] == t) return true;
    return false;
}
// The switches of a request. kAll is what the graph has, kHybrid is B70_MUSE_IQ_STRIP_CHAIN_ALL=0 and kP32 B70_MUSE_IQ_STRIP_P32=1.
struct Mode { const char* what; bool use_p32, chain_all; };
constexpr Mode kAll{"chain_all", false, true}, kHybrid{"hybrid", false, false}, kP32{"p32", true, false};
// Those with different arithmetic for a type. The first one is that of the graph.
std::vector<Mode> modes(uint32_t t) {
    if (t == b70::GGML_Q2_K) return {kAll};
    if (t == b70::GGML_Q3_K) return {kAll, kP32};
    return {kAll, kHybrid};
}
bool is_p32(uint32_t t, Mode m) { return st::math_of(t, m.use_p32, m.chain_all) == st::Math::p32; }
// Whether the weights are rounded.
bool rounds_w(uint32_t t, Mode m) { return !st::is_k23(t) && !is_p32(t, m); }
struct Shape { int N, K; const char* what; };
constexpr Shape kShapes[] = {{19968, 6656, "gate_up"}, {6656, 19968, "down"}, {4096, 6656, "qkv_gate"}, {6656, 4096, "wo"}};
constexpr int kMaxM = 512;
constexpr size_t kHeadBytes = size_t(512) * 4096 * 4, kFfBytes = size_t(512) * 19968 * 4;   // the buffers attn and gate, and up, of the graph
constexpr size_t kMiB = size_t(1) << 20;
static_assert(st::kL2Set == size_t(14) * kMiB);
constexpr size_t kOtherL2 = 8 * kMiB;   // smaller strips, which must give the same bits
// The largest of 256 x sets the step of p256, and make_x() has one x in a thousand ten times as large: 1.2e-2 is what the rounding of x should give, 7e-3
// that of the weights, and 1.4e-2 both.
constexpr double kExactRelL2 = 1e-6, kWeightRelL2 = 1e-2, kParityP32 = 1e-2, kParityP256 = 2e-2, kParityDpas = 1e-3;

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
const char* name(uint32_t t) { return b70::ggml_type_name(t); }
std::string label(uint32_t t, Shape s, int M) {
    return std::string(name(t)) + " " + s.what + " " + std::to_string(s.N) + "x" + std::to_string(s.K) + " M=" + std::to_string(M);
}
uint64_t mix(uint64_t v) {   // splitmix64: nothing for the memory compression to find
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
float gauss(uint64_t s) {
    const double u = (double(mix(s) >> 11) + 1) * 0x1p-53, v = double(mix(s ^ 0xabcdef) >> 11) * 0x1p-53;
    return float(std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v));
}
template <class F>
void parallel(size_t n, F f) {
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> ts;
    for (size_t t = 0; t < nt; ++t) ts.emplace_back([=] { for (size_t i = t; i < n; i += nt) f(i); });
    for (auto& t : ts) t.join();
}

template <class T>
struct Dev {
    sycl::queue& q;
    T* p;
    size_t n;
    Dev(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Dev(sycl::queue& q_, const std::vector<T>& v) : Dev(q_, v.size()) { q.memcpy(p, v.data(), n * sizeof(T)).wait_and_throw(); }
    Dev(const Dev&) = delete;
    ~Dev() {
        try { q.wait(); } catch (...) {}
        try { sycl::free(p, q); } catch (...) {}
    }
    std::vector<T> host(size_t from, size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p + from, count * sizeof(T)).wait_and_throw();
        return v;
    }
};
struct Luts {
    sycl::queue& q;
    iq::MuseIquantLuts l;
    explicit Luts(sycl::queue& q_) : q(q_) {
        if (!iq::init_luts(q, l)) throw std::runtime_error("no grids");
    }
    ~Luts() { iq::free_luts(q, l); }
};

size_t block_bytes(uint32_t t) { return iq::xt16::block_bytes_per_256(t); }
// d of a GGUF block. IQ1_M: the top 4 bits of four halfwords, the low ones first. Q2_0: four blocks of 64, `part` tells which. Q2_K: d, and dmin for part 1.
void set_d(uint32_t t, uint8_t* b, uint16_t d, int part = 0) {
    if (t == b70::GGML_IQ1_M) {
        for (int h = 0; h < 4; ++h) {
            uint16_t v;
            std::memcpy(&v, b + 48 + 2 * h, 2);
            v = uint16_t((v & 0x0fffu) | ((d >> (4 * h)) & 15u) << 12);
            std::memcpy(b + 48 + 2 * h, &v, 2);
        }
        return;
    }
    std::memcpy(b + (t == b70::GGML_Q2_0 ? 18 * part : t == b70::GGML_Q2_K ? 80 + 2 * part : t == b70::GGML_Q3_K ? 108 : 0), &d, 2);
}
int parts(uint32_t t) { return t == b70::GGML_Q2_0 ? 4 : t == b70::GGML_Q2_K ? 2 : 1; }
// Whether chain_all has blocks of the type whose weights it does not round: the largest scale times the largest value is 127 or less.
bool has_small_scales(uint32_t t) { return !st::is_k23(t) && t != b70::GGML_Q2_0; }
// Makes such a block of any.
void small_scales(uint32_t t, uint8_t* b) {
    const auto cut = [&](int at, int shift) {   // 3 bits: 7 becomes 6, so 2 * 6 + 1 = 13 and 9 * 13 = 117
        uint16_t v;
        std::memcpy(&v, b + at, 2);
        if (((v >> shift) & 7) == 7) v = uint16_t(v & ~(1u << shift));
        std::memcpy(b + at, &v, 2);
    };
    if (t == b70::GGML_IQ1_S) {
        for (int ib = 0; ib < 8; ++ib) cut(34 + 2 * ib, 12);
    } else if (t == b70::GGML_IQ1_M) {
        for (int i = 0; i < 16; ++i) cut(48 + i / 4 * 2, i % 4 * 3);
    } else if (t == b70::GGML_IQ3_S) {   // 2 * 3 + 1 = 7 at most, 15 * 7 = 105
        for (int i = 106; i < 110; ++i) b[i] &= 0x33;
    } else if (t == b70::GGML_IQ4_XS) {   // 31 - 32 = -1
        b[2] = b[3] = 0x55;
        std::memset(b + 4, 0xff, 4);
    } else {   // 2 * (0 + 0.5) = 1 in all of them, so 62 or 43 at most
        for (int ib = 0; ib < 8; ++ib) {
            if (t == b70::GGML_IQ3_XXS) b[69 + 4 * ib] &= 0x0f;
            if (t == b70::GGML_IQ2_XXS) b[9 + 8 * ib] &= 0x0f;
            if (t == b70::GGML_IQ2_S) b[74 + ib] = 0;
            if (t == b70::GGML_IQ2_XS) b[66 + ib] = 0;
        }
    }
}
// Random GGUF blocks with d of either sign, 2^-14 .. 2^-7.
std::vector<uint8_t> random_weights(uint32_t t, Shape s, bool small = false) {
    const size_t bb = block_bytes(t), bytes = st::weight_bytes(t, s.N, s.K);
    std::vector<uint8_t> raw(bytes);
    uint8_t* const p = raw.data();
    parallel(bytes / bb, [=](size_t i) {
        uint8_t* b = p + i * bb;
        for (size_t j = 0; j < bb; j += 8) {
            const uint64_t v = mix(1234567 + t * 1000003ull + i * 256 + j);
            std::memcpy(b + j, &v, std::min<size_t>(8, bb - j));
        }
        const uint32_t r = uint32_t(mix(i * 977 + t));
        for (int part = 0; part < parts(t); ++part) {
            const uint32_t v = uint32_t(mix(r + uint32_t(part)));
            set_d(t, b, uint16_t((v & 0x83ffu) | ((1 + (v >> 16) % 8) << 10)), part);
        }
        if (small) small_scales(t, b);
    });
    return raw;
}
// The K weights of one GGUF row.
void decode_row(uint32_t t, const uint8_t* row, int K, float* w) {
    const size_t bb = block_bytes(t);
    if (t == b70::GGML_Q3_K) {
        for (int k = 0; k < K; ++k) w[k] = b70::dequant_k23_value<b70::GGML_Q3_K>(row + size_t(k / 256) * bb, k % 256);
    } else if (t == b70::GGML_Q2_K) {
        for (int k = 0; k < K; ++k) w[k] = b70::dequant_k23_value<b70::GGML_Q2_K>(row + size_t(k / 256) * bb, k % 256);
    } else if (t == b70::GGML_Q2_0) {
        for (int k = 0; k < K; ++k) {
            const uint8_t* const b = row + size_t(k / 64) * 18;
            w[k] = float(((b[2 + k % 64 / 4] >> (2 * (k % 4))) & 3) - 1) * id::half_float(id::load_u16(b));
        }
    } else {
        iq::with_type(t, [&]<uint32_t T>() {
            if constexpr (T != b70::GGML_Q2_0)
                for (int b = 0; b < K / 256; ++b)
                    for (int lane = 0; lane < 16; ++lane)
                        id::visit_block<T>(row + size_t(b) * bb, &id::host_lut(), b * 256, lane, [&](int k, float v) { w[k] = v; });
        });
    }
}
// Integers, with 127 or -127 in every 32 K: their scale is 1 and nothing is rounded. Or gaussian with a few outliers.
std::vector<float> make_x(int M, int K, bool integers) {
    std::vector<float> x(size_t(M) * K);
    float* const p = x.data();
    parallel(size_t(M), [=](size_t m) {
        for (int k = 0; k < K; ++k) {
            const uint64_t s = 99 + m * 1000003 + k, r = mix(s);
            float v = integers ? float(int(r % 255) - 127) : gauss(s) * (mix(s ^ 0x55) % 1000 == 0 ? 10.0f : 1.0f);
            if (integers && k % 32 == int(mix(m * 7919 + k / 32) % 32)) v = r & 1 ? 127.0f : -127.0f;
            p[m * size_t(K) + k] = v;
        }
    });
    return x;
}

struct Case {
    uint32_t t;
    Shape s;
    std::vector<uint8_t> raw;
    Dev<uint8_t> w;
    Case(sycl::queue& q, uint32_t t_, Shape s_, bool small = false) : Case(q, t_, s_, random_weights(t_, s_, small)) {}
    Case(sycl::queue& q, uint32_t t_, Shape s_, std::vector<uint8_t> raw_) : t(t_), s(s_), raw(std::move(raw_)), w(q, permuted(t_, s_, raw)) {}
    static std::vector<uint8_t> permuted(uint32_t t, Shape s, const std::vector<uint8_t>& raw) {
        auto v = raw;
        const bool ok = st::is_k23(t) ? k23::permute_matrix_cpu(t, v.data(), s.N, s.K) : iq::permute_matrix_cpu(t, v.data(), s.N, s.K);
        if (!ok) throw std::runtime_error("permute");
        return v;
    }
};
// Columns of y that are compared: about 330, at every place of a tile and of a strip, and the first and last ones.
std::vector<int> sample(int N) {
    std::vector<int> n;
    const int step = std::max(1, N / 300) | 1;
    for (int i = 0; i < N; i += step) n.push_back(i);
    for (int i = 0; i < 16; ++i) n.push_back(i), n.push_back(N - 1 - i);
    return n;
}
// [column][M], in FP64.
std::vector<double> reference(const Case& c, const std::vector<int>& cols, const std::vector<float>& x, int M) {
    std::vector<double> y(cols.size() * size_t(M));
    const int K = c.s.K;
    const size_t rb = size_t(K / 256) * block_bytes(c.t);
    double* const out = y.data();
    parallel(cols.size(), [&, out](size_t i) {
        std::vector<float> w(static_cast<size_t>(K));
        decode_row(c.t, c.raw.data() + size_t(cols[i]) * rb, K, w.data());
        for (int m = 0; m < M; ++m) {
            const float* const v = x.data() + size_t(m) * K;
            double a[8] = {};
            for (int k = 0; k < K; k += 8)
                for (int j = 0; j < 8; ++j) a[j] += double(w[size_t(k + j)]) * v[k + j];
            for (int j = 0; j < 8; ++j) out[i * size_t(M) + m] += a[j];
        }
    });
    return y;
}
struct Error { double rel = 0, most = 0, rms = 0; };
Error compare(const std::vector<float>& y, int N, const std::vector<int>& cols, const std::vector<double>& ref, int M, int ref_m = kMaxM) {
    double d2 = 0, r2 = 0, most = 0;
    for (size_t i = 0; i < cols.size(); ++i)
        for (int m = 0; m < M; ++m) {
            const double r = ref[i * size_t(ref_m) + m], d = double(y[size_t(m) * N + cols[i]]) - r;
            d2 += d * d, r2 += r * r, most = std::isfinite(d) ? std::max(most, std::fabs(d)) : INFINITY;
        }
    return {std::sqrt(d2 / r2), most, std::sqrt(r2 / double(cols.size() * size_t(M)))};
}

// The launch of launch_fast_dpas() from 25 rows on, as wide_dpas() has it without B70_MUSE_IQ_DPAS_MT16: two teams and tiles of wide_rows() rows,
// 32 for IQ4_XS and Q3_K and 16 for the others. false: an unknown type, or fewer rows, for which it takes other kernels.
bool baseline(sycl::queue& q, const iq::MuseIquantLuts& l, uint32_t t, const uint8_t* w, const float* x, float* y, int M, Shape s, sycl::event* event = nullptr) {
    if (M < 25) return false;
    const auto go = [&]<int MT, class Kernel>(const Kernel& k) {   // submit() of the two headers
        const size_t bands = (size_t(s.N / 16) + Kernel::BANDS - 1) / Kernel::BANDS, tiles = (size_t(M) + MT - 1) / MT;
        const sycl::event e = q.parallel_for(sycl::nd_range<2>({bands, tiles * Kernel::WG}, {1, size_t(Kernel::WG)}), k);
        if (event) *event = e;
    };
    const auto* const tiles = reinterpret_cast<const uint32_t*>(w);
    bool ok = false;
    if (st::is_k23(t))
        k23::with_type(t, [&]<uint32_t T>() {
            constexpr int MT = k23::wide_rows(T);
            static_assert(MT == (T == b70::GGML_Q3_K ? 32 : 16));
            go.template operator()<MT>(k23::dev::DpasKernel<T, MT, 2>{{tiles, x, y, M, s.N, s.K, false}});
            ok = true;
        });
    else
        iq::with_type(t, [&]<uint32_t T>() {
            constexpr int MT = iq::wide_rows(T);
            static_assert(MT == (T == b70::GGML_IQ4_XS ? 32 : 16));
            go.template operator()<MT>(iq::dev::DpasKernel<T, MT, 2>{{tiles, l.grid(t), x, y, M, s.N, s.K}});
            ok = true;
        });
    return ok;
}

// The dead buffers of the graph, with a guard behind each.
constexpr uint8_t kMark = 0xff;   // NaN as FP32: scratch that is read before it is written does not go unseen
constexpr size_t kGuard = 4096;
// y before a launch. By memset(): fill() would bring kernels of its own.
constexpr int kFillByte = 0x7e;
const float kFill = sycl::bit_cast<float>(0x7e7e7e7eu);   // ~8.46e37f: finite, far above any valid test output
struct Rooms {
    sycl::queue& q;
    Dev<uint8_t> attn, gate, up;
    explicit Rooms(sycl::queue& q_) : q(q_), attn(q_, kHeadBytes + kGuard), gate(q_, kHeadBytes + kGuard), up(q_, kFfBytes + kGuard) {
        for (auto* d : {&attn, &gate, &up}) q.memset(d->p, kMark, d->n);
        q.wait_and_throw();
    }
    void mark() {
        for (auto* d : {&attn, &gate, &up}) q.memset(d->p, kMark, d->n - kGuard);
        q.wait_and_throw();
    }
    // What iq_strip_project() lends.
    // What iq_strip_project() lends.
    st::Request request(uint32_t t, const void* w, const float* x, float* y, int M, Shape s, Mode mode, size_t l2 = st::kL2Set) const {
        st::Request r{.type = t, .w = w, .x = x, .y = y, .M = M, .N = s.N, .K = s.K, .strip = {}, .act = {}, .min_m = 1, .use_p32 = mode.use_p32,
                      .l2_set = l2, .chain_all = mode.chain_all};
        if (s.K != 6656) r.strip = {up.p, kFfBytes};
        else if (s.N <= 4096) r.strip = {attn.p, kHeadBytes}, r.act = {up.p, kFfBytes};
        else r.strip = {attn.p, kHeadBytes}, r.act = {gate.p, kHeadBytes};
        return r;
    }
    bool clean() const {
        bool ok = true;
        for (const auto* d : {&attn, &gate, &up})
            for (const uint8_t v : d->host(d->n - kGuard, kGuard)) ok &= v == kMark;
        return ok;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// The rounding of Codes::requant(), sub_scale() and biased() on the CPU: every value a grid has, every scale, every largest scale. By hand, the numbers of
// the header are checked against it.
void test_codes() {
    using namespace b70;
    const auto unique = [](std::vector<int> v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    };
    const auto of_grid = [&](const auto& g) {   // with a sign
        std::vector<int> v;
        for (const auto e : g)
            for (size_t j = 0; j < sizeof(e); ++j) v.push_back(int(e >> (8 * j) & 255u)), v.push_back(-v.back());
        return unique(v);
    };
    // FP16 factor times value, plus 1.5 * 2^10, to the nearest integer. The compiler may or may not round the product before the sum.
    const auto codes = [](float factor, float value) {
        const double p = double(float(sycl::half(factor))) * double(value);   // exact
        return std::pair<int, int>(int(std::nearbyint(1536.0 + p)) - 1536, int(std::nearbyint(1536.0 + double(float(sycl::half(float(p)))))) - 1536);
    };
    const auto byte_of = [](int code) { return int(sycl::bit_cast<int8_t>(uint8_t(sycl::bit_cast<uint16_t>(sycl::half(1536.0f + float(code))) & 0xffu))); };
    for (int c = -128; c <= 127; ++c) check(byte_of(c) == c, "the low byte of 1536 + " + std::to_string(c));

    for (const uint32_t t : kTypes) {
        if (st::is_k23(t) || t == GGML_Q2_0) continue;
        const std::string who = std::string(name(t)) + ": ";
        const bool eighths = t == GGML_IQ1_S || t == GGML_IQ1_M;
        std::vector<int> values, scales;   // values times 8 for IQ1
        switch (t) {
            case GGML_IQ3_S:   values = of_grid(id::iq3s_grid); break;
            case GGML_IQ3_XXS: values = of_grid(id::iq3xxs_grid); break;
            case GGML_IQ2_S:   values = of_grid(id::iq2s_grid); break;
            case GGML_IQ2_XS:  values = of_grid(id::iq2xs_grid); break;
            case GGML_IQ2_XXS: values = of_grid(id::iq2xxs_grid); break;
            case GGML_IQ4_XS:  values.assign(std::begin(id::kvalues_iq4nl), std::end(id::kvalues_iq4nl)); break;
            default:           values = {-9, -7, -1, 1, 7, 9}; break;
        }
        if (t == GGML_IQ4_XS)
            for (int s = -32; s < 32; ++s) scales.push_back(s);
        else
            for (int s = 0; s < (eighths ? 8 : 16); ++s) scales.push_back(2 * s + 1);
        int top = 0;
        for (const int v : values) top = std::max(top, std::abs(v));
        check(st::max_value(t) == top, who + "the largest value of the grid is " + std::to_string(top));
        int most = 0, exact = 0;
        double off = 0;
        bool same = true;
        for (const int s_max : scales) {
            if (s_max == 0) continue;
            const int span = std::abs(s_max) * top;
            const float inv = span <= 127 ? 1.0f : st::kTopCode / float(span);
            exact += span <= 127;
            for (const int s : scales) {
                if (std::abs(s) > std::abs(s_max)) continue;
                for (const int v : values) {
                    const auto [a, b] = eighths ? codes(float(s) * inv * 8.0f, float(v) * 0.125f) : codes(float(s) * inv, float(v));
                    most = std::max({most, std::abs(a), std::abs(b)});
                    const double want = double(s) * v * double(inv);
                    off = std::max({off, std::fabs(a - want), std::fabs(b - want)});
                    if (span <= 127) same &= a == s * v && b == s * v;
                }
            }
        }
        check(most <= 127, who + "a code of " + std::to_string(most));
        check(off <= 0.6, who + "a code is off by " + std::to_string(off));
        check(same && (exact > 0) == has_small_scales(t), who + "products up to 127 are exact");
        std::printf("codes  %-8s %3zu values %2zu scales  largest code %d, off by %.3f at most, %d largest scales exact\n", name(t), values.size(), scales.size(), most, off, exact);
    }
    // Q2_0: every finite d as the largest of four, with the others anywhere below it.
    check(st::max_value(GGML_Q2_0) == 2, "Q2_0: the largest value is 2");
    int most = 0;
    double off = 0;
    for (uint32_t bits = 1; bits < 0x7c00u; ++bits) {
        const float d_max = id::half_float(uint16_t(bits)), inv = st::kTopCode / (2.0f * d_max);
        for (int i = 0; i < 24; ++i) {
            const uint32_t below = i < 4 ? bits - std::min<uint32_t>(bits, uint32_t(i)) : i == 4 ? 1u : uint32_t(mix(bits * 64ull + uint32_t(i)) % (bits + 1));
            const float d = id::half_float(uint16_t(below | (i & 1 ? 0x8000u : 0u)));
            for (int v = -1; v <= 2; ++v) {
                const auto [a, b] = codes(d * inv, float(v));
                most = std::max({most, std::abs(a), std::abs(b)});
                off = std::max({off, std::fabs(a - double(d) * v * inv), std::fabs(b - double(d) * v * inv)});
            }
        }
    }
    check(most <= 127 && off <= 0.6, "Q2_0: a code of " + std::to_string(most) + ", off by " + std::to_string(off));
    std::printf("codes  %-8s every finite d as the largest: largest code %d, off by %.3f at most\n", name(GGML_Q2_0), most, off);
}

// The strip that UnpackKernel leaves, against the GGUF blocks: every code is at its place and in range, and code * scale is the weight, exactly or to 0.6 of
// a unit. N = 80 leaves 48 rows of the last 64 empty: their planes are zero, and their codes are not written.
void test_strips(sycl::queue& q, const iq::MuseIquantLuts& l, const std::vector<uint32_t>& types) {
    constexpr int M = 32, N = 80, K = 768;
    constexpr Shape s{N, K, "strip"};
    const Dev<float> x(q, make_x(M, K, true)), y(q, size_t(M) * N);
    for (const uint32_t t : types)
        for (const Mode mode : modes(t))
            for (const bool small : {false, true}) {
                if (small && (!rounds_w(t, mode) || !has_small_scales(t))) continue;
                const Case c(q, t, s, small);
                const std::string who = label(t, s, M) + " " + mode.what + (small ? " small scales: " : ": ");
                const size_t bytes = st::strip_bytes(t, N, K, mode.use_p32, mode.chain_all);
                Dev<uint8_t> room(q, bytes), act(q, st::act_bytes(M, K, is_p32(t, mode), t == b70::GGML_Q2_K));
                q.memset(room.p, kMark, room.n).wait_and_throw();
                const st::Request r{.type = t, .w = c.w.p, .x = x.p, .y = y.p, .M = M, .N = N, .K = K, .strip = {room.p, bytes}, .act = {act.p, act.n},
                                    .min_m = 1, .use_p32 = mode.use_p32, .chain_all = mode.chain_all};
                const st::Plan p = st::plan(r);
                check(p.chunk >= N && p.part == K && p.strip_bytes <= bytes, who + "one strip");
                if (p.chunk < N || p.part != K) continue;
                check(st::try_launch(q, l, r), who + "was refused");
                q.wait_and_throw();
                const auto strip = room.host(0, bytes);
                const st::StripLayout at = st::strip_layout(t, N, K, mode.use_p32, mode.chain_all);
                const int pad = st::pad64(N), per = is_p32(t, mode) ? (st::two_scales(t) ? 16 : 32) : 256;
                const auto plane = [&](size_t from, int block, int n) {
                    float v;
                    std::memcpy(&v, strip.data() + from + (size_t(block) * size_t(pad) + size_t(n)) * 4, 4);
                    return v;
                };
                const size_t scales = is_p32(t, mode) ? at.factors : at.units;
                std::vector<float> w(static_cast<size_t>(K));
                size_t wrong = 0, wraps = 0, wide = 0;
                double off = 0;
                for (int n = 0; n < N; ++n) {
                    decode_row(t, c.raw.data() + size_t(n) * size_t(K / 256) * block_bytes(t), K, w.data());
                    for (int k = 0; k < K; ++k) {
                        // [band of 16 rows][32 K] blocks of [8][16 rows][4 K]
                        const size_t place = (size_t(n / 16) * size_t(K / 32) + size_t(k / 32)) * 512 + size_t(k % 32 / 4 * 64 + n % 16 * 4 + k % 4);
                        const int code = int(int8_t(strip[place]));
                        const float unit = plane(scales, k / per, n);
                        double got = double(code) * unit;
                        if (t == b70::GGML_Q2_K) got += double(plane(at.neg_mins, k / 256, n)) * strip[at.mins + size_t(n) * size_t(st::side_pitch(K)) + size_t(k / 256 * 32 + 16 + k % 256 / 16)];
                        const double d = std::fabs(got - w[size_t(k)]);
                        if (rounds_w(t, mode) && !small) wrong += !(d <= 0.6 * std::fabs(double(unit)));
                        else wrong += !(d <= 1e-7 * std::fabs(double(w[size_t(k)])) + (t == b70::GGML_Q2_K ? 1e-6 * std::fabs(double(unit)) * 45 : 0));
                        wraps += code == -128 && rounds_w(t, mode);
                        off = std::max(off, unit != 0 ? d / std::fabs(double(unit)) : 0.0);
                        if (!is_p32(t, mode)) wide += (sycl::bit_cast<uint32_t>(unit) & 3u) != 0;   // more than 22 bits
                    }
                }
                check(wrong == 0, who + std::to_string(wrong) + " codes are not the weights");
                check(wraps == 0 && wide == 0, who + "codes of -128, or units with too many bits");
                bool tail = true;
                for (int n = N; n < pad; ++n)
                    for (int b = 0; b < K / per; ++b) tail &= plane(scales, b, n) == 0.0f;
                for (size_t i = st::code_at(K, N / 16, 0); i < at.factors; ++i) tail &= strip[i] == kMark;
                check(tail, who + "the rows behind the last");
                std::printf("strip  %-34s %-9s %s code * scale is off by %.3f of a scale at most\n", label(t, s, M).c_str(), mode.what, small ? "small" : "     ", off);
            }
}

void test_refusals(sycl::queue& q, const iq::MuseIquantLuts& l, uint32_t t, Mode mode) {
    constexpr int M = st::kMinRows, N = 256, K = 1280;   // an odd number of 256 K: the rows of the sums are padded
    const std::string who = std::string(name(t)) + " " + mode.what + ": ";
    const bool mins = t == b70::GGML_Q2_K, p32 = is_p32(t, mode);
    const Case c(q, t, {N, K, "guards"});
    const size_t strip = st::strip_bytes(t, N, K, mode.use_p32, mode.chain_all), least = st::min_strip_bytes(t, N, K, mode.use_p32, mode.chain_all), act = st::act_bytes(M, K, p32, mins);
    check(act == size_t(M) * (K + K / (p32 ? 32 : 256) * 4 + (mins ? 192 : 0)), who + "bytes of the rounded x");
    Dev<float> x(q, size_t(M) * K + 64), y(q, size_t(M) * N + 64);
    Dev<uint8_t> room(q, 2 * (strip + act) + 64), side(q, 2 * act + 64);   // for the p32 of the same type too
    q.memset(x.p, 0, x.n * 4), q.memset(y.p, kFillByte, y.n * 4), q.memset(room.p, kMark, room.n), q.memset(side.p, kMark, side.n);
    q.wait_and_throw();
    const st::Request good{.type = t, .w = c.w.p, .x = x.p, .y = y.p, .M = M, .N = N, .K = K, .strip = {room.p, strip}, .act = {side.p, act}, .use_p32 = mode.use_p32,
                           .chain_all = mode.chain_all};
    const auto refused = [&](const std::string& what, auto change) {
        st::Request r = good;
        change(r);
        // A key that says yes to everything must not help, and must survive.
        st::ActKey kept{r.x, r.act.p, r.M, r.K, p32, mins};
        const st::ActKey before = kept;
        r.same_input = true, r.kept = &kept;
        const bool taken = bool(st::plan(r));
        check(!taken, who + "plan accepts " + what);
        check(!st::act_kept(r, st::plan(r)), who + "rounded x is taken over with " + what);
        if (!taken) check(!st::try_launch(q, l, r) && kept == before, who + "launched, or the key has changed: " + what);   // else it might write there
    };
    check(bool(st::plan(good)), who + "the request that the others are made of is fine");
    refused("one byte too few for x", [&](auto& r) { r.act.bytes = act - 1; });
    if (mins) refused("no room for the sums", [&](auto& r) { r.act.bytes = st::act_bytes(M, K, false, false); });
    else if (!p32) refused("no room for the sums that are asked for", [&](auto& r) { r.sums = true; });
    refused("one byte too few for the strip", [&](auto& r) { r.strip.bytes = least - 1; });
    refused("one byte too few for both in one room", [&](auto& r) { r.act = {}, r.strip.bytes = least + act - 1; });
    refused("x off a cache line", [](auto& r) { r.x += 1; });
    refused("y off a cache line", [](auto& r) { r.y += 4; });
    refused("w off 4 bytes", [&](auto& r) { r.w = c.w.p + 2; });
    refused("a strip off a cache line", [&](auto& r) { r.strip.p = room.p + 16; });
    refused("rounded x off a cache line", [&](auto& r) { r.act.p = side.p + 32; });
    refused("M = 255", [](auto& r) { r.M = st::kMinRows - 1; });
    refused("K % 256", [](auto& r) { r.K = K - 128; });
    refused("N % 16", [](auto& r) { r.N = N - 8; });
    refused("x in the strip", [&](auto& r) { r.x = reinterpret_cast<const float*>(room.p); });
    refused("y in the strip", [&](auto& r) { r.y = reinterpret_cast<float*>(room.p); });
    refused("y in the last line of the rounded x", [&](auto& r) { r.y = reinterpret_cast<float*>(side.p + act - 64); });
    refused("x in y", [&](auto& r) { r.x = y.p; });
    refused("w in the strip", [&](auto& r) { r.w = room.p; });
    refused("rounded x in the strip", [&](auto& r) { r.act.p = room.p + 64; });
    refused("rounded x in x", [&](auto& r) { r.act.p = x.p; });
    if (mins) refused("p32", [](auto& r) { r.use_p32 = true; });
    constexpr uintptr_t kLastLine = ~uintptr_t(0) - 63;   // all that starts here wraps around
    refused("x that wraps around", [](auto& r) { r.x = reinterpret_cast<const float*>(kLastLine); });
    refused("y that wraps around", [](auto& r) { r.y = reinterpret_cast<float*>(kLastLine); });
    refused("w that wraps around", [](auto& r) { r.w = reinterpret_cast<const void*>(kLastLine); });
    refused("a strip that wraps around", [](auto& r) { r.strip.p = reinterpret_cast<void*>(kLastLine); });
    refused("rounded x that wraps around", [](auto& r) { r.act.p = reinterpret_cast<void*>(kLastLine); });
    refused("strip and x in one room that wraps around", [&](auto& r) { r.strip = {reinterpret_cast<void*>(kLastLine), strip + act}, r.act = {}; });
    check(!st::plan(good, {reinterpret_cast<void*>(kLastLine), 4096}), who + "plan accepts grids that wrap around");
    // Rooms inside the grids. Everything fits there, so that a launch by mistake would write into them and nowhere else.
    {
        const auto grids = [&] {
            std::vector<uint32_t> v(iq::MuseIquantLuts::kBytes / 4);
            q.memcpy(v.data(), l.base, iq::MuseIquantLuts::kBytes).wait_and_throw();
            return v;
        };
        const auto before = grids();
        const st::Room luts{l.base, iq::MuseIquantLuts::kBytes};
        const size_t skip = (64 - reinterpret_cast<uintptr_t>(l.base) % 64) % 64;
        auto* const in = reinterpret_cast<uint8_t*>(l.base) + skip;
        const st::Room inside{in, luts.bytes - skip};
        st::Request small = good;
        small.M = 64, small.N = 16, small.K = 256, small.min_m = 1;
        check(st::plan(small) && st::plan(small, luts), who + "beside the grids is fine");
        const auto in_grids = [&](const std::string& what, auto change) {
            st::Request r = small;
            change(r);
            check(bool(st::plan(r)), who + what + " in the grids: nothing else is wrong with it");
            check(!st::plan(r, luts), who + "plan accepts " + what + " in the grids");
            check(!st::try_launch(q, l, r), who + "launched: " + what + " in the grids");
        };
        in_grids("the strip", [&](auto& r) { r.strip = inside; });
        in_grids("rounded x", [&](auto& r) { r.act = inside; });
        in_grids("y", [&](auto& r) { r.y = reinterpret_cast<float*>(in); });
        q.wait_and_throw();
        check(grids() == before, who + "the grids have changed");
    }
    sycl::queue ooo(q.get_context(), q.get_device());
    check(!st::try_launch(ooo, l, good), who + "an out-of-order queue is refused");
    if (!st::is_k23(t) && t != b70::GGML_Q2_0) check(!st::try_launch(q, iq::MuseIquantLuts{}, good), who + "missing grids are refused");
    q.wait_and_throw();
    bool same = true;
    for (const float v : y.host(0, y.n)) same &= v == kFill;
    for (const uint8_t v : room.host(0, room.n)) same &= v == kMark;
    for (const uint8_t v : side.host(0, side.n)) same &= v == kMark;
    check(same, who + "a refused launch has written something");
    check(st::try_launch(q, l, good), who + "the good request is launched");
    q.wait_and_throw();
    bool zero = true;
    const auto out = y.host(0, y.n);
    for (size_t i = 0; i < size_t(M) * N; ++i) zero &= out[i] == 0.0f;
    check(zero && out[size_t(M) * N] == kFill, who + "x = 0 gives y = 0");

    // When rounded x may be taken over. Only the key decides, so nothing is launched.
    const st::Plan p = st::plan(good);
    const auto kept_if = [&](const std::string& what, bool want, auto change) {
        st::Request r = good;
        st::ActKey key = st::act_key(good, p);
        r.same_input = true, r.kept = &key;
        change(r, key);
        const st::Plan now = st::plan(r);
        check(bool(now), who + what + ": the plan is refused");
        check(st::act_kept(r, now) == want, who + "rounded x " + (want ? "is not" : "is") + " taken over with " + what);
    };
    kept_if("its own key", true, [](auto&, auto&) {});
    kept_if("another matrix and y", true, [&](auto& r, auto&) { r.N = N / 2, r.y = y.p + 64; });
    kept_if("another budget of L2", true, [](auto& r, auto&) { r.l2_set = 18 * kMiB; });
    kept_if("same_input = false", false, [](auto& r, auto&) { r.same_input = false; });
    kept_if("no key", false, [](auto& r, auto&) { r.kept = nullptr; });
    kept_if("an empty key", false, [](auto&, auto& k) { k = {}; });
    kept_if("another x", false, [&](auto& r, auto&) { r.x = x.p + 16; r.M = M; });
    kept_if("another buffer", false, [&](auto&, auto& k) { k.act = side.p + 64; });
    kept_if("another M", false, [](auto& r, auto&) { r.M = M - 1, r.min_m = 1; });   // the same pad32(M)
    kept_if("another K", false, [](auto& r, auto&) { r.K = K - 256; });
    kept_if("the other arithmetic", false, [](auto&, auto& k) { k.p32 = !k.p32; });
    if (rounds_w(t, mode)) kept_if("chain_all on one side only", false, [&](auto& r, auto&) { r.chain_all = false, r.act.bytes = side.n, r.strip = {room.p, room.n}; });
    kept_if("sums on one side only", false, [](auto&, auto& k) { k.sums = !k.sums; });
    kept_if("x in the room of the strip", false, [&](auto& r, auto& k) { r.strip = {room.p, strip + act}, r.act = {}, k.act = room.p; });
}

// Which arithmetic a type has, and which types may take over the rounded x of another. By hand, not by the rules of the header.
void test_types() {
    using namespace b70;
    for (const uint32_t t : kTypes) {
        const std::string who = std::string(name(t)) + ": ";
        const bool q2 = t == GGML_Q2_K;
        const st::Math v2 = q2 ? st::Math::mins : t == GGML_Q3_K ? st::Math::chain : st::Math::p32;
        check(st::math_of(t, false) == v2 && st::math_of(t, false, false) == v2, who + "arithmetic of Hybrid-B");
        check(st::math_of(t, false, true) == (q2 ? st::Math::mins : st::Math::chain), who + "arithmetic with chain_all");
        for (const bool all : {false, true}) check(st::math_of(t, true, all) == (q2 ? st::Math::mins : st::Math::p32), who + "arithmetic with use_p32");
        check(st::supported_type(t, false), who + "is not supported");
        check(st::supported_type(t, true) == !q2, who + "supported with use_p32");
        check(st::strip_bytes(t, 2048, 3328, false) == st::strip_bytes(t, 2048, 3328, false, false), who + "strips without chain_all");
        if (!q2) check(st::strip_bytes(t, 2048, 3328, false, true) == size_t(2048) * (3328 + 13 * 4), who + "a strip of chain_all is codes and units");
    }
    check(!st::Request{}.chain_all, "chain_all is off unless it is asked for");

    // One x and one buffer for it, as in a group of the graph. plan() reads nothing.
    const auto at = [](unsigned place) { return (uintptr_t(1) << 40) + (uintptr_t(place) << 32); };
    struct Arm { uint32_t t; Mode mode; bool sums; int kind; };   // kind: what `act` holds then. 0 p32, 1 p256, 2 p256 with the sums
    std::vector<Arm> arms;
    for (const uint32_t t : kTypes)
        for (const Mode m : {kAll, kHybrid, kP32})
            for (const bool sums : {false, true}) {
                if (t == GGML_Q2_K && m.use_p32) continue;
                arms.push_back({t, m, sums, t == GGML_Q2_K ? 2 : !m.use_p32 && (m.chain_all || t == GGML_Q3_K) ? 1 + sums : 0});
            }
    const auto request = [&](const Arm& a) {
        return st::Request{.type = a.t, .w = reinterpret_cast<const void*>(at(0)), .x = reinterpret_cast<const float*>(at(1)), .y = reinterpret_cast<float*>(at(2)),
                           .M = 512, .N = 4096, .K = 6656, .strip = {reinterpret_cast<void*>(at(3)), kHeadBytes}, .act = {reinterpret_cast<void*>(at(4)), kFfBytes},
                           .use_p32 = a.mode.use_p32, .sums = a.sums, .chain_all = a.mode.chain_all};
    };
    const auto what = [](const Arm& a) { return std::string(name(a.t)) + " " + a.mode.what + (a.sums ? " sums" : ""); };
    for (const Arm& from : arms) {
        const st::Request r = request(from);
        const st::Plan p = st::plan(r);
        check(bool(p), what(from) + ": plan");
        const st::ActKey left = st::act_key(r, p);
        check(left.p32 == (from.kind == 0) && left.sums == (from.kind == 2), what(from) + ": key");
        for (const Arm& to : arms) {
            st::ActKey kept = left;
            st::Request next = request(to);
            next.same_input = true, next.kept = &kept;
            const bool want = from.kind == to.kind;
            check(st::act_kept(next, st::plan(next)) == want, what(to) + (want ? " does not take" : " takes") + " the rounded x of " + what(from));
        }
    }
}

bool same_plan(const st::Plan& a, const st::Plan& b) {
    return a.chunk == b.chunk && a.part == b.part && a.act == b.act && a.strip == b.strip && a.act_bytes == b.act_bytes && a.strip_bytes == b.strip_bytes &&
           a.math == b.math && a.sums == b.sums;
}
// plan() for the matrices of Muse, with the rooms of the graph and with the least room.
void test_plans(const Rooms& rooms, const std::vector<uint32_t>& types) {
    std::printf("%-34s %-9s  %5s %5s %6s %9s\n", "plan", "", "rows", "K", "strips", "MiB in L2");
    const auto at = [](unsigned place) { return (uintptr_t(1) << 40) + (uintptr_t(place) << 32); };
    for (const uint32_t t : types)
        for (const Shape s : kShapes)
            for (const int M : {256, 492, 512}) {
                const auto request = [&](Mode m) {
                    return rooms.request(t, reinterpret_cast<const void*>(at(0)), reinterpret_cast<const float*>(at(1)), reinterpret_cast<float*>(at(2)), M, s, m);
                };
                const std::string shape = label(t, s, M);
                for (const Mode mode : {kAll, kHybrid, kP32}) {
                    st::Request r = request(mode);
                    const std::string who = shape + " " + mode.what + ": ";
                    const st::Plan p = st::plan(r);
                    if (t == b70::GGML_Q2_K && mode.use_p32) {
                        check(!p, who + "p32 takes Q2_K");
                        continue;
                    }
                    const bool mins = t == b70::GGML_Q2_K, wide = is_p32(t, mode);
                    const size_t set = p.strip_bytes + st::act_bytes(M, p.part, wide, mins) + size_t(M) * size_t(p.chunk) * 4;
                    check(p && p.chunk % 64 == 0 && p.part % 256 == 0 && p.part <= s.K && set <= st::kL2Set, who + "plan");
                    check(p.strip_bytes + (r.act.p ? 0 : p.act_bytes) <= r.strip.bytes && (!r.act.p || p.act_bytes <= r.act.bytes), who + "room");
                    check((p.math == st::Math::p32) == wide && p.sums == mins, who + "arithmetic");
                    if (M == 512) std::printf("%-34s %-9s  %5d %5d %6d %9.1f\n", shape.c_str(), mode.what, p.chunk, p.part,
                                              (s.N + p.chunk - 1) / p.chunk * ((s.K + p.part - 1) / p.part), double(set) / double(kMiB));
                    r.sums = true;   // for another matrix in the group. p32 has none
                    const st::Plan sums = st::plan(r);
                    check(sums && sums.sums == !wide, who + "plan with sums");
                    r.sums = false;
                    if (!r.act.p) r.act = {reinterpret_cast<void*>(at(4)), kFfBytes};
                    r.strip.bytes = st::min_strip_bytes(t, s.N, s.K, mode.use_p32, mode.chain_all);
                    check(bool(st::plan(r)), who + "plan with the least room");
                    --r.strip.bytes;
                    check(!st::plan(r), who + "plan with a byte less");
                }
                // chain_all is nothing to Q3_K and Q2_K, and nothing to any type with use_p32.
                if (st::is_k23(t)) check(same_plan(st::plan(request(kAll)), st::plan(request(kHybrid))), shape + ": another plan with chain_all");
                check(same_plan(st::plan(request({"both", true, true})), st::plan(request(kP32))), shape + ": use_p32 does not go before chain_all");
            }
}

// x that int8 cannot hold: NaN, Inf and values past 1e30 make their row of y NaN, zeros of either sign and values below 1e-30 count as zero, 1e-30
// does not, and all other rows keep their bits. N = 48 leaves a quarter of the last 64 rows of the strip empty, M = 61 three rows of x.
void test_special_values(sycl::queue& q, const iq::MuseIquantLuts& l, const std::vector<uint32_t>& types) {
    constexpr int M = 61, K = 768;
    constexpr Shape s{48, K, "special x"};
    enum class Want { nan, zero, value };
    struct Row { int m; const char* what; float v; bool all; Want want; };   // all: every x of the row, with v of either sign. Or one of them
    const Row rows[] = {{0, "NaN", NAN, false, Want::nan},         {7, "Inf", INFINITY, false, Want::nan},
                        {8, "-Inf", -INFINITY, false, Want::nan},  {15, "1e31", 1e31f, false, Want::nan},
                        {16, "-0.0", -0.0f, true, Want::zero},     {31, "1e-31", 1e-31f, true, Want::zero},
                        {32, "1e-30", 1e-30f, true, Want::value},  {60, "NaN in the last row", NAN, false, Want::nan}};
    auto plain = make_x(M, K, true);
    for (const Row& r : rows) std::fill_n(plain.begin() + r.m * K, K, 0.0f);
    auto odd = plain;
    for (const Row& r : rows)
        for (int k = 0; k < K; ++k) {
            const uint64_t h = mix(uint64_t(r.m) * 4099 + uint64_t(k));
            if (r.all) odd[size_t(r.m * K + k)] = r.v == 0.0f || h & 1 ? r.v : -r.v;
            else if (k == 37 + r.m * 11) odd[size_t(r.m * K + k)] = r.v;
        }
    const Dev<float> x0(q, plain), x1(q, odd);
    constexpr size_t kPad = 1024, kValues = size_t(M) * s.N;
    Dev<float> y(q, kValues + 2 * kPad);
    std::vector<int> cols(static_cast<size_t>(s.N));
    for (int n = 0; n < s.N; ++n) cols[size_t(n)] = n;
    for (const uint32_t t : types) for (const Mode mode : modes(t)) {
        const bool mins = t == b70::GGML_Q2_K;
        const Case c(q, t, s);
        const std::string at = label(t, s, M) + " " + mode.what + ": ";
        const size_t strip = st::strip_bytes(t, s.N, K, mode.use_p32, mode.chain_all), act = st::act_bytes(M, K, is_p32(t, mode), mins);
        const auto run = [&](const float* x) {
            // Rooms of just the bytes that are asked for, full of NaN, with a guard on both sides.
            Dev<uint8_t> a(q, act + 2 * kGuard), b(q, strip + 2 * kGuard);
            q.memset(a.p, kMark, a.n), q.memset(b.p, kMark, b.n), q.memset(y.p, kFillByte, y.n * 4);
            q.wait_and_throw();
            const st::Request r{.type = t, .w = c.w.p, .x = x, .y = y.p + kPad, .M = M, .N = s.N, .K = K,
                                .strip = {b.p + kGuard, strip}, .act = {a.p + kGuard, act}, .min_m = 1, .use_p32 = mode.use_p32,
                                .chain_all = mode.chain_all};
            check(st::try_launch(q, l, r), at + "was refused");
            q.wait_and_throw();
            bool clean = true;
            for (const auto* d : {&a, &b})
                for (const size_t from : {size_t(0), d->n - kGuard})
                    for (const uint8_t v : d->host(from, kGuard)) clean &= v == kMark;
            for (const size_t from : {size_t(0), kPad + kValues})
                for (const float v : y.host(from, kPad)) clean &= v == kFill;
            check(clean, at + "wrote outside its buffers");
            return y.host(kPad, kValues);
        };
        const auto want = run(x0.p), got = run(x1.p);
        const auto ref = reference(c, cols, odd, M);
        for (int m = 0; m < M; ++m) {
            const auto it = std::find_if(std::begin(rows), std::end(rows), [&](const Row& r) { return r.m == m; });
            const float* const v = got.data() + size_t(m) * s.N;
            if (it == std::end(rows)) {
                check(std::memcmp(v, want.data() + size_t(m) * s.N, size_t(s.N) * 4) == 0, at + "row " + std::to_string(m) + " has changed");
                check(std::all_of(v, v + s.N, [](float f) { return std::isfinite(f); }), at + "row " + std::to_string(m) + " is not finite");
                continue;
            }
            bool ok = true;
            double d2 = 0, r2 = 0;
            for (int n = 0; n < s.N; ++n) {
                const double r = ref[size_t(n) * M + size_t(m)], d = double(v[n]) - r;
                if (it->want == Want::nan) ok &= std::isnan(v[n]);
                else if (it->want == Want::zero) ok &= v[n] == 0.0f;
                else d2 += d * d, r2 += r * r;
            }
            if (it->want == Want::value) ok = r2 > 0 && std::sqrt(d2 / r2) <= (rounds_w(t, mode) ? 2 * kWeightRelL2 : kExactRelL2);   // one row of x alone: twice what many may be off by
            check(ok, at + it->what);
        }
    }
}
// ---------------------------------------------------------------------------------------------------------------------
// y of one launch, behind a fill that must be gone, between two guards that must stay.
constexpr size_t kPadY = 4096;
template <class F>
std::vector<float> run(sycl::queue& q, const Dev<float>& y, size_t values, const std::string& what, F launch) {
    q.memset(y.p, kFillByte, y.n * 4);
    check(launch(y.p + kPadY), what + " was refused");
    q.wait_and_throw();
    bool clean = true;
    for (const float v : y.host(0, kPadY)) clean &= v == kFill;
    for (const float v : y.host(kPadY + values, kPadY)) clean &= v == kFill;
    check(clean, what + " wrote outside y");
    auto got = y.host(kPadY, values);
    size_t left = 0, left_fill = 0, left_nonfin = 0;   // every value, not the sampled ones only
    for (size_t i = 0; i < got.size(); ++i) {
        const float v = got[i];
        if (v == kFill) {
            if (left_fill < 4) std::printf("  [diag] %s fill at idx=%zu val=%g\n", what.c_str(), i, double(v));
            ++left_fill, ++left;
        } else if (!std::isfinite(v)) {
            if (left_nonfin < 4) std::printf("  [diag] %s nonfin at idx=%zu val=%g\n", what.c_str(), i, double(v));
            ++left_nonfin, ++left;
        }
    }
    check(left == 0, what + " left " + std::to_string(left) + " values out (fill=" + std::to_string(left_fill) + ", nonfin=" + std::to_string(left_nonfin) + ")");
    return got;
}

// Scales that chain_all cannot divide by: rows of W with d = 0, -0.0, NaN or Inf in one of three blocks or in all, IQ4_XS with all its scales zero, and
// Q2_0 with one d of four that is odd or far below the others. NaN and Inf reach their own columns of y, zeros give +0.0, and all other columns keep their bits.
void test_special_scales(sycl::queue& q, const iq::MuseIquantLuts& l, const std::vector<uint32_t>& types) {
    constexpr int M = 64, K = 768, N = 64;
    constexpr Shape s{N, K, "special d"};
    enum class Want { bad, zero, value };
    struct Row { int n; const char* what; uint16_t d; bool all; Want want; };   // all: every d of the row. Or the last one of the second block
    const Row rows[] = {{1, "d = NaN", 0x7e00, false, Want::bad},    {2, "d = Inf", 0x7c00, false, Want::bad}, {17, "d = -Inf", 0xfc00, true, Want::bad},
                        {18, "d = 0 in one", 0, false, Want::value}, {31, "d = 0", 0, true, Want::zero},       {33, "d = -0.0", 0x8000, true, Want::zero},
                        {40, "d = 2^-14", 0x0400, false, Want::value}, {63, "d = 65504", 0x7bff, false, Want::value}};
    constexpr int kNoScale = 50;   // IQ4_XS: 32 in all fields, which stands for 0
    Rooms rooms(q);
    const auto hx = make_x(M, K, true);
    const Dev<float> x(q, hx), y(q, size_t(M) * N + 2 * kPadY);
    std::vector<int> cols(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) cols[size_t(n)] = n;
    for (const uint32_t t : types)
        for (const Mode mode : modes(t)) {
            const std::string who = label(t, s, M) + " " + mode.what + ": ";
            const size_t bb = block_bytes(t);
            const Case plain(q, t, s);
            auto raw = plain.raw;
            for (const Row& r : rows)
                for (int b = 0; b < K / 256; ++b)
                    for (int part = 0; part < parts(t); ++part)
                        if (r.all || (b == 1 && part == (t == b70::GGML_Q2_K ? 0 : parts(t) - 1))) set_d(t, raw.data() + (size_t(r.n) * (K / 256) + size_t(b)) * bb, r.d, part);
            if (t == b70::GGML_IQ4_XS)
                for (int b = 0; b < K / 256; ++b) {
                    uint8_t* const p = raw.data() + (size_t(kNoScale) * (K / 256) + size_t(b)) * bb;
                    p[2] = p[3] = 0xaa, std::memset(p + 4, 0, 4);
                }
            const Case odd(q, t, s, raw);
            const auto go = [&](const Case& c, bool finite) {
                check(rooms.clean(), who + "wrote behind a scratch buffer before mark");
                rooms.mark();
                q.memset(y.p, kFillByte, y.n * 4);
                check(st::try_launch(q, l, rooms.request(t, c.w.p, x.p, y.p + kPadY, M, s, mode)), who + "was refused");
                q.wait_and_throw();
                const auto v = y.host(kPadY, size_t(M) * N);
                if (finite) check(std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f); }), who + "not finite");
                return v;
            };
            const auto want = go(plain, true), got = go(odd, false);
            const auto ref = reference(odd, cols, hx, M);
            for (int n = 0; n < N; ++n) {
                const auto it = std::find_if(std::begin(rows), std::end(rows), [&](const Row& r) { return r.n == n; });
                const bool none = n == kNoScale && t == b70::GGML_IQ4_XS;
                bool ok = true;
                double d2 = 0, r2 = 0;
                for (int m = 0; m < M; ++m) {
                    const float v = got[size_t(m) * N + size_t(n)];
                    const double r = ref[size_t(n) * M + size_t(m)];
                    if (none || (it != std::end(rows) && it->want == Want::zero)) ok &= sycl::bit_cast<uint32_t>(v) == 0u;   // +0.0
                    else if (it == std::end(rows)) ok &= sycl::bit_cast<uint32_t>(v) == sycl::bit_cast<uint32_t>(want[size_t(m) * N + size_t(n)]);
                    else if (it->want == Want::bad) ok &= !std::isfinite(v);
                    else d2 += (v - r) * (v - r), r2 += r * r;
                }
                if (r2 > 0 || (it != std::end(rows) && it->want == Want::value))   // one row alone: twice what many may be off by
                    ok = r2 > 0 && std::sqrt(d2 / r2) <= (rounds_w(t, mode) ? 2 * kWeightRelL2 : kExactRelL2);
                check(ok, who + "column " + std::to_string(n) + ", " + (none ? "no scale" : it == std::end(rows) ? "which has nothing odd" : it->what) +
                              (r2 > 0 ? " relL2 " + std::to_string(std::sqrt(d2 / r2)) : ""));
            }
        }
    check(rooms.clean(), "special d: wrote behind a scratch buffer");
}


void test_values(sycl::queue& q, const iq::MuseIquantLuts& l, const std::vector<uint32_t>& types, bool integers, bool quick) {
    Rooms rooms(q);
    std::vector<Shape> shapes(std::begin(kShapes), std::end(kShapes));
    if (quick) shapes = {kShapes[1], kShapes[2]};
    if (integers) shapes.push_back({4096 + 16, 6656, "tail"}), shapes.push_back({48, 256, "least"});   // half a work-group at the end, the narrowest K
    const auto launch = [&](const Dev<float>& y, const Case& c, const Dev<float>& x, int M, Mode mode, size_t l2, const std::string& who) {
        check(rooms.clean(), who + ": wrote behind a scratch buffer before mark");
        rooms.mark();
        return run(q, y, size_t(M) * c.s.N, who, [&](float* to) { return st::try_launch(q, l, rooms.request(c.t, c.w.p, x.p, to, M, c.s, mode, l2)); });
    };
    for (const Shape s : shapes) {
        const auto cols = sample(s.N);
        const auto hx = make_x(kMaxM, s.K, integers);
        const Dev<float> x(q, hx);
        const Dev<float> y(q, size_t(kMaxM) * s.N + 2 * kPadY);
        for (const uint32_t t : types) {
            const Case c(q, t, s);
            const auto ref = reference(c, cols, hx, kMaxM);
            for (const int M : {61, 256, 492, 512}) {
                if ((quick || !integers) && M != 256 && M != 512) continue;
                const std::string who = label(t, s, M);
                std::printf("%-6s %-34s relL2", integers ? "exact" : "parity", who.c_str());
                for (const Mode mode : modes(t)) {
                    const std::string arm = who + " " + mode.what;
                    const auto got = launch(y, c, x, M, mode, st::kL2Set, arm);
                    const auto plan_with = [&](size_t l2) { return st::plan(rooms.request(t, c.w.p, x.p, y.p, M, s, mode, l2)); };
                    if (M == 512 && !same_plan(plan_with(st::kL2Set), plan_with(kOtherL2)))
                        check(std::memcmp(got.data(), launch(y, c, x, M, mode, kOtherL2, arm + ", other strips").data(), got.size() * 4) == 0, arm + ": the bits depend on the strips");
                    const Error e = compare(got, s.N, cols, ref, M);
                    const double most = integers ? (rounds_w(t, mode) ? kWeightRelL2 : kExactRelL2) : is_p32(t, mode) ? kParityP32 : kParityP256;
                    check(e.rel <= most && std::isfinite(e.most), arm + " relL2 " + std::to_string(e.rel));
                    std::printf(" %s %.3e (max_abs %.2e)", mode.what, e.rel, e.most);
                }
                if (!integers) {
                    const auto got = run(q, y, size_t(M) * s.N, who + " DpasKernel", [&](float* to) { return baseline(q, l, t, c.w.p, x.p, to, M, s); });
                    const Error e = compare(got, s.N, cols, ref, M);
                    check(e.rel <= kParityDpas, who + " DpasKernel relL2 " + std::to_string(e.rel));
                    std::printf("  DpasKernel %.3e", e.rel);
                }
                std::printf("\n");
            }
            // chain_all of weights that it need not round.
            if (integers && has_small_scales(t)) {
                constexpr int M = 256;
                const Case small(q, t, s, true);
                const std::string who = label(t, s, M) + " chain_all, small scales";
                const auto got = launch(y, small, x, M, kAll, st::kL2Set, who);
                const Error e = compare(got, s.N, cols, reference(small, cols, hx, M), M, M);
                check(e.rel <= kExactRelL2 && std::isfinite(e.most), who + " relL2 " + std::to_string(e.rel));
                std::printf("exact  %s relL2 %.3e (max_abs %.2e)\n", who.c_str(), e.rel, e.most);
            }
            std::fflush(stdout);
        }
    }
    check(rooms.clean(), "wrote behind a scratch buffer");
}

// Matrices of a layer that share x, with x rounded once for them, against x rounded for each. How often x has to be rounded: `all` with chain_all, `hybrid`
// without.
void test_shared_x(sycl::queue& q, const iq::MuseIquantLuts& l) {
    using namespace b70;
    struct Group { const char* what; std::vector<uint32_t> types; int N; bool sums; int all, hybrid; };
    const Group groups[] = {{"Q K V gate, one of each kind", {GGML_IQ3_S, GGML_IQ2_S, GGML_Q3_K, GGML_Q2_K}, 1024, true, 1, 2},
                            {"Q K V gate, in turn", {GGML_Q2_K, GGML_IQ2_S, GGML_Q3_K, GGML_IQ4_XS}, 1024, true, 1, 4},
                            {"Q K V gate, Q2_0", {GGML_Q2_0, GGML_Q2_K, GGML_Q2_0, GGML_IQ3_S}, 1024, true, 1, 3},
                            {"Q K V gate, IQ1 and IQ2", {GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XS, GGML_IQ2_XXS}, 1024, true, 1, 1},
                            {"Q K V gate, no Q2_K, no sums", {GGML_IQ3_S, GGML_Q3_K, GGML_Q2_0, GGML_IQ3_XXS}, 1024, false, 1, 3},
                            {"Q K V gate, Q2_K alone wants sums", {GGML_IQ3_S, GGML_Q2_K, GGML_Q2_K, GGML_IQ2_S}, 1024, false, 3, 3},
                            {"ff_gate up, IQ3_XXS Q2_K", {GGML_IQ3_XXS, GGML_Q2_K}, 19968, true, 1, 2},
                            {"ff_gate up, IQ2_S Q3_K", {GGML_IQ2_S, GGML_Q3_K}, 19968, true, 1, 2}};
    constexpr int K = 6656;
    Rooms rooms(q);
    for (const int M : {492, 512}) {
        const auto hx = make_x(M, K, false);
        for (const Group& g : groups) {
            const Shape s{g.N, K, "shared x"};
            const Dev<float> y(q, size_t(M) * g.N + 2 * kPadY);
            std::vector<std::unique_ptr<Case>> mats;
            for (const uint32_t t : g.types) mats.push_back(std::make_unique<Case>(q, t, s));
            const size_t values = size_t(M) * g.N;
            for (const Mode mode : {kAll, kHybrid}) {
                Dev<float> x(q, hx);
                const int want_quants = mode.chain_all ? g.all : g.hybrid;
                const std::string group = std::string(g.what) + " " + mode.what;
                std::vector<std::vector<float>> want;
                for (const auto& c : mats) {
                    check(rooms.clean(), group + " alone: wrote behind a scratch buffer before mark");
                    rooms.mark();
                    want.push_back(run(q, y, values, group + " alone", [&](float* to) { return st::try_launch(q, l, rooms.request(c->t, c->w.p, x.p, to, M, s, mode)); }));
                }
                check(rooms.clean(), group + ": wrote behind a scratch buffer before mark");
                rooms.mark();
                st::ActKey kept;
                int quants = 0;
                for (size_t i = 0; i < mats.size(); ++i) {
                    const std::string who = group + " M=" + std::to_string(M) + ", matrix " + std::to_string(i) + " " + name(mats[i]->t);
                    const auto got = run(q, y, values, who, [&](float* to) {
                        st::Request r = rooms.request(mats[i]->t, mats[i]->w.p, x.p, to, M, s, mode);
                        r.same_input = true, r.kept = &kept, r.sums = g.sums;
                        return st::try_launch(q, l, r, [&](st::Stage at, const sycl::event&) { quants += at == st::Stage::quant; });
                    });
                    check(std::memcmp(got.data(), want[i].data(), values * 4) == 0, who + ": not the bits of x rounded for it alone");
                    if (want_quants == 1 && i == 0) q.memset(x.p, kMark, x.n * 4).wait_and_throw();   // NaN: nobody reads x again
                }
                check(quants == want_quants, group + ": x was rounded " + std::to_string(quants) + " times, not " + std::to_string(want_quants));
                std::printf("shared %-46s M=%d  x rounded %d time(s) for %zu matrices\n", group.c_str(), M, quants, mats.size());
                std::fflush(stdout);
            }
        }
    }
    check(rooms.clean(), "wrote behind a scratch buffer");
}

// Directed Q2_K severe-cancellation fixture (d = dmin = 1025/1048576, s = m = 15, 255x(1,127) + 1x(2,1)).
void test_q2k_cancel(sycl::queue& q, const iq::MuseIquantLuts& l) {
    constexpr int M = 256, N = 64, K = 256;
    const Shape s{N, K, "q2k_cancel"};
    std::vector<uint8_t> raw(st::weight_bytes(b70::GGML_Q2_K, N, K), 0);
    const uint16_t d_bits = sycl::bit_cast<uint16_t>(sycl::half(1025.0f / 1048576.0f));
    for (int n = 0; n < N; ++n) {
        uint8_t* blk = raw.data() + size_t(n) * block_bytes(b70::GGML_Q2_K);
        std::memset(blk, 0xff, 16);        // s = 15, m = 15 for all 16 sub-blocks
        std::memset(blk + 16, 0x55, 64);   // q = 1 for all 256 weights
        blk[79] = 0x95;                    // last weight has q = 2
        std::memcpy(blk + 80, &d_bits, 2); // d
        std::memcpy(blk + 82, &d_bits, 2); // dmin
    }
    std::vector<float> wrow(K, 0.0f);
    decode_row(b70::GGML_Q2_K, raw.data(), K, wrow.data());
    std::vector<float> hx(size_t(M) * K, 127.0f);
    int k2 = -1;
    for (int k = 0; k < K; ++k)
        if (wrow[k] > 0.0f) { k2 = k; break; }
    check(k2 >= 0, "q2k_cancel: could not locate q=2 element");
    for (int m = 0; m < M; ++m) hx[size_t(m) * K + k2] = 1.0f;
    double want = 0.0;
    for (int k = 0; k < K; ++k) want += double(wrow[k]) * double(hx[k]);
    check(std::abs(want - 0.014662742614746094) < 1e-12, "q2k_cancel: unexpected reference " + std::to_string(want));

    const auto tiles = Case::permuted(b70::GGML_Q2_K, s, raw);
    const Dev<uint8_t> dw(q, tiles);
    const Dev<float> dx(q, hx), dy(q, size_t(M) * N + 2 * kPadY);
    Rooms rooms(q);
    rooms.mark();
    const auto got = run(q, dy, size_t(M) * N, "q2k_cancel",
                         [&](float* to) { return st::try_launch(q, l, rooms.request(b70::GGML_Q2_K, dw.p, dx.p, to, M, s, kAll)); });
    check(rooms.clean(), "q2k_cancel: wrote behind a scratch buffer");
    double num = 0.0, den = 0.0, worst = 0.0;
    for (float v : got) {
        const double err = double(v) - want;
        num += err * err;
        den += want * want;
        worst = std::max(worst, std::abs(err));
    }
    const double rel = std::sqrt(num / den);
    check(std::isfinite(rel) && rel <= kExactRelL2, "q2k_cancel relL2 " + std::to_string(rel));
    std::printf("exact  Q2_K severe cancellation %dx%dx%d  want %.9f got %.9f relL2 %.3e (max_abs %.2e)\n", N, K, M, want, got[0], rel, worst);
    std::fflush(stdout);
}
// ---------------------------------------------------------------------------------------------------------------------
struct CopyKernel {   // also what flushes L2
    const uint32_t* from;
    uint32_t* to;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        to[i] = from[i];
    }
};
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2;
}
void bench(sycl::queue& q, const iq::MuseIquantLuts& l, const std::vector<uint32_t>& types, bool quick) {
    const Rooms rooms(q);
    constexpr size_t kFlush = size_t(96) << 20;   // bytes read and as many written, four times L2 each
    std::vector<uint32_t> noise(kFlush / 4);
    uint32_t* const np = noise.data();
    parallel(noise.size() / 4096, [=](size_t i) { for (size_t j = 0; j < 4096; ++j) np[i * 4096 + j] = uint32_t(mix(i * 4096 + j)); });
    const Dev<uint32_t> junk(q, noise), sink(q, kFlush / 4);
    const int reps = quick ? 2 : 4;
    sycl::queue timed(q.get_context(), q.get_device(), {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    struct Arm { const char* what; bool dpas; Mode mode; };
    const Arm arms[] = {{"DpasKernel", true, kAll}, {"Hybrid-B", false, kHybrid}, {"chain_all", false, kAll}};
    constexpr size_t kArms = std::size(arms);
    std::vector<Shape> shapes(std::begin(kShapes), std::end(kShapes));
    if (quick) shapes = {kShapes[0], kShapes[1]};
    double total[2][kArms] = {};   // [cold, warm] at 512 rows
    for (const Shape s : shapes) {
        const auto hx = make_x(kMaxM, s.K, false);
        const Dev<float> x(q, hx), x0(q, hx);
        const Dev<float> y(q, size_t(kMaxM) * s.N);
        for (const uint32_t t : types) {
            if (!benched(t)) {
                if (s.N == shapes[0].N) std::printf("SKIPPED bench of %s: not among the types of bench\n", name(t));
                continue;
            }
            const Case c(q, t, s);
            for (const int M : {512, 256}) {
                const double ops = 2.0 * M * s.N * s.K * 1e-6;
                for (const bool warm : {false, true}) {
                    const auto prepare = [&](sycl::queue& on) {
                        on.parallel_for(sycl::nd_range<1>(kFlush / 4, 64), CopyKernel{junk.p, sink.p});
                        if (warm)   // x as the layer finds it: written by the launch before
                            on.parallel_for(sycl::nd_range<1>(size_t(M) * s.K, 64), CopyKernel{reinterpret_cast<const uint32_t*>(x0.p), reinterpret_cast<uint32_t*>(x.p)});
                        on.wait_and_throw();
                    };
                    const auto launch = [&](sycl::queue& on, const Arm& a, auto watch) {
                        if (!a.dpas) return st::try_launch(on, l, rooms.request(t, c.w.p, x.p, y.p, M, s, a.mode), watch);
                        sycl::event e;
                        const bool ok = baseline(on, l, t, c.w.p, x.p, y.p, M, s, &e);
                        if (ok) watch(st::Stage::gemm, e);
                        return ok;
                    };
                    // Wall time of a launch and its wait. All arms carry the same 20 to 30 us of it.
                    std::vector<std::vector<double>> wall(kArms);
                    for (int r = 0; r <= reps; ++r)
                        for (size_t i = 0; i < 2 * kArms; ++i) {   // A B C C B A. The first round warms up
                            const size_t a = i < kArms ? i : 2 * kArms - 1 - i;
                            prepare(q);
                            const auto t0 = std::chrono::steady_clock::now();
                            const bool ok = launch(q, arms[a], st::NoWatch{});
                            q.wait_and_throw();
                            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                            check(ok, label(t, s, M) + " " + arms[a].what + " was refused");
                            if (r) wall[a].push_back(us);
                        }
                    const double base = median(wall[0]);
                    for (size_t a = 0; a < kArms; ++a) {
                        std::vector<double> part[3], gaps;
                        size_t launches = 0;
                        for (int r = 0; r <= reps; ++r) {
                            prepare(timed);
                            std::vector<std::pair<st::Stage, sycl::event>> events;
                            const bool ok = launch(timed, arms[a], [&](st::Stage at, const sycl::event& e) { events.emplace_back(at, e); });
                            timed.wait_and_throw();
                            check(ok && !events.empty(), label(t, s, M) + " " + arms[a].what + " was refused");
                            if (!ok || events.empty()) return;
                            if (r == 0) continue;
                            double us[3] = {}, first = INFINITY, last = 0;
                            for (const auto& [at, e] : events) {
                                const double from = double(e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
                                const double to = double(e.get_profiling_info<sycl::info::event_profiling::command_end>()) * 1e-3;
                                us[int(at)] += to - from, first = std::min(first, from), last = std::max(last, to);
                            }
                            for (int i = 0; i < 3; ++i) part[i].push_back(us[i]);
                            gaps.push_back(last - first - us[0] - us[1] - us[2]);
                            launches = events.size();
                        }
                        const double us = median(wall[a]), gemm = median(part[2]);
                        std::printf("bench %-34s %-4s %-12s wall_us %8.1f %5.2fx  quant_us %6.1f  unpack_us %6.1f  gemm_us %7.1f  gaps_us %6.1f  launches %2zu  gemm %5.1f TOPS  all %5.1f\n",
                                    label(t, s, M).c_str(), warm ? "warm" : "cold", arms[a].what, us, base / us, median(part[0]), median(part[1]), gemm,
                                    median(gaps), launches, ops / gemm, ops / us);
                    }
                    if (M == 512)
                        for (size_t a = 0; a < kArms; ++a) total[warm][a] += median(wall[a]);
                    std::fflush(stdout);
                }
            }
        }
    }
    for (const bool warm : {false, true})
        if (total[warm][2] > 0)
            std::printf("bench: M=512 %s, all rows above, each once: Hybrid-B %.2fx, chain_all %.2fx of DpasKernel, chain_all %.2fx of Hybrid-B\n", warm ? "warm" : "cold",
                        total[warm][0] / total[warm][1], total[warm][0] / total[warm][2], total[warm][1] / total[warm][2]);
}
int usage() {
    std::fprintf(stderr, "usage: [--only guards|exact|parity|bench] [--type NAME|0..%d] [--quick]\n", int(std::size(kTypes)) - 1);
    return 2;
}
} // namespace

int main(int argc, char** argv) {
    constexpr const char* kSections[] = {"guards", "exact", "parity", "bench"};
    std::vector<std::string> sections(std::begin(kSections), std::end(kSections));
    std::vector<uint32_t> types(std::begin(kTypes), std::end(kTypes));
    bool quick = false;
    const auto number = [](std::string_view s, int& v) {   // digits and nothing else
        const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), v);
        return error == std::errc{} && end == s.data() + s.size();
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") {
            quick = true;
            continue;
        }
        if ((a != "--only" && a != "--type") || i + 1 >= argc) return usage();
        const std::string v = argv[++i];
        int n = -1;
        if (a == "--only") {
            if (std::find(std::begin(kSections), std::end(kSections), v) == std::end(kSections)) return usage();
            sections = {v};
        } else {
            const auto it = std::find_if(std::begin(kTypes), std::end(kTypes), [&](uint32_t t) { return v == name(t); });
            if (it != std::end(kTypes)) types = {*it};
            else if (number(v, n) && n >= 0 && n < int(std::size(kTypes))) types = {kTypes[n]};
            else return usage();
        }
    }
    const auto on = [&](const char* s) { return std::find(sections.begin(), sections.end(), s) != sections.end(); };
    if (on("bench") && std::none_of(types.begin(), types.end(), benched))
        return std::fprintf(stderr, "bench has nothing to run for %s: it has the first seven types only. Take --only exact or --only parity\n", name(types[0])), 2;
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        const Luts luts(q);
        const auto section = [&](const char* s, auto body) {
            if (!on(s)) return;
            const int before = checks, failed = failures;
            body();
            if (checks == before) ++failures, std::printf("FAIL %s has checked nothing\n", s);
            std::printf("%s: %d checks, %d failures\n", s, checks - before, failures - failed);
            std::fflush(stdout);
        };
        section("guards", [&] {
            test_codes();
            test_types();
            for (const uint32_t t : {b70::GGML_IQ3_S, b70::GGML_IQ2_S, b70::GGML_Q2_0})   // chain with rounded weights, p32
                for (const Mode mode : {kAll, kHybrid}) test_refusals(q, luts.l, t, mode);
            for (const uint32_t t : {b70::GGML_Q2_K, b70::GGML_Q3_K}) test_refusals(q, luts.l, t, kAll);   // mins, chain
            test_plans(Rooms(q), types);
            test_strips(q, luts.l, types);
            test_special_values(q, luts.l, types);
            test_special_scales(q, luts.l, types);
        });
        section("exact", [&] {
            test_q2k_cancel(q, luts.l);
            test_values(q, luts.l, types, true, quick);
        });
        section("parity", [&] {
            test_shared_x(q, luts.l);
            test_values(q, luts.l, types, false, quick);
        });
        section("bench", [&] { bench(q, luts.l, types, quick); });
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    const bool pass = failures == 0 && checks > 0;
    std::printf("checks=%d failures=%d %s\n", checks, failures, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
#endif
