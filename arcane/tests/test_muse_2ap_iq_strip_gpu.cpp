// Wave-2AP: muse_glimmer_iq_strip_q8p.hpp against FP64 sums of the exact FP32 weights, and its speed against DpasKernel.
// Decoupled: no umbrella header. Compile with build.sh's flags:
//   -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31
// Sections, all by default, or one of them with --only:
//   guards  plan() and try_launch() refuse what they must, and write nothing then. Strips, launches and swizzle for the shapes of Muse.
//           NaN, Inf, -0.0 and tiny x stay in their rows
//   exact   x of integers up to 127, which int8 holds as they are: every weight must be exact, relL2 <= 1e-6
//   parity  gaussian x: relL2 and the largest error, for M = 64, 188, 256, 492, 512 on the four shapes. FP16 DpasKernel beside it at M = 512
//   bench   ABBA with DpasKernel (as launch_fast_dpas() has it: two teams, tiles of wide_rows() rows of x), cold (L2 flushed) and warm (x just written, W from DRAM), M = 512, 256, 188.
//           Behind each pair two "split" lines from a queue with profiling, cold: the device time of the quantization, the unpacking and the
//           GEMM, what is left between the launches, and the TOPS of the GEMM alone. "wide" is what try_launch() takes, "tall" the tile of v1
// Below Request::min_m = 256 rows the graph stays on DpasKernel. exact, parity and bench ask for fewer rows with min_m = 1.
// --type 0 .. 9 takes one type, the order of kTypes, so that exact and parity can run side by side. Those from 6 on have no DpasKernel here: with
// them bench, and so a run of all sections, is refused. --quick: two shapes, M = 188 and 512.
// Exit code: 0 only if every section asked for has checked something and nothing failed, 1 for failures, 2 for a bad command line.
// Kernels: 10 UnpackKernel, 1 QuantKernel, 4 StripQ8pTeamKernel (wide, tall), 6 DpasKernel, 1 CopyKernel: 22.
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
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::printf("test_muse_2ap_iq_strip_gpu: skipped (B70_XE_LPG/host-only)\n");
    return 0;
}
#else
namespace iq = b70::muse::iqfast;
namespace k23 = b70::muse::k23fast;
namespace st = b70::muse::iqstrip;
namespace id = b70::iquant_detail;

namespace {
constexpr uint32_t kTypes[] = {b70::GGML_IQ3_S, b70::GGML_IQ3_XXS, b70::GGML_IQ2_S,   b70::GGML_IQ4_XS, b70::GGML_Q3_K,
                               b70::GGML_IQ1_S, b70::GGML_Q2_0,    b70::GGML_IQ1_M,   b70::GGML_IQ2_XS, b70::GGML_IQ2_XXS};
// Those with a DpasKernel here.
constexpr bool has_baseline(uint32_t t) {
    return t == b70::GGML_IQ3_S || t == b70::GGML_IQ3_XXS || t == b70::GGML_IQ2_S || t == b70::GGML_IQ4_XS || t == b70::GGML_Q3_K || t == b70::GGML_IQ1_S;
}
struct Shape { int N, K; };
constexpr Shape kShapes[] = {{19968, 6656}, {6656, 19968}, {4096, 6656}, {6656, 4096}};   // gate and up, down, Q and the attention gate, wo
constexpr int kMaxM = 512, kRowsOfX[] = {64, 188, 256, 492, 512};
constexpr size_t kHeadBytes = size_t(512) * 4096 * 4, kFfBytes = size_t(512) * 19968 * 4;   // the buffers attn and gate, and up, of the graph
constexpr double kExactRelL2 = 1e-6, kParityRelL2 = 1e-2;   // the second is the rounding of x to 8 bits

int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL %s\n", what.c_str());
}
const char* name(uint32_t t) { return b70::ggml_type_name(t); }
std::string label(uint32_t t, Shape s, int M) {
    return std::string(name(t)) + " N=" + std::to_string(s.N) + " K=" + std::to_string(s.K) + " M=" + std::to_string(M);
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

// Random GGUF blocks with scales d of either sign, 2^-14 .. 2^-7.
size_t block_bytes(uint32_t t) { return iq::xt16::block_bytes_per_256(t); }
std::vector<uint8_t> random_weights(uint32_t t, Shape s) {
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
        const auto scale = [&](uint32_t v) { return uint16_t((v & 0x83ffu) | ((1 + (v >> 16) % 8) << 10)); };
        if (t == b70::GGML_IQ1_M) {   // d: the top 4 bits of four halfwords, the low ones first
            const uint16_t d = scale(r);
            for (int h = 0; h < 4; ++h) {
                uint16_t v;
                std::memcpy(&v, b + 48 + 2 * h, 2);
                v = uint16_t((v & 0x0fffu) | ((d >> (4 * h)) & 15u) << 12);
                std::memcpy(b + 48 + 2 * h, &v, 2);
            }
        } else if (t == b70::GGML_Q2_0) {   // four blocks of 64
            for (int h = 0; h < 4; ++h) {
                const uint16_t d = scale(uint32_t(mix(r + h)));
                std::memcpy(b + 18 * h, &d, 2);
            }
        } else {
            const uint16_t d = scale(r);
            std::memcpy(b + (t == b70::GGML_Q3_K ? 108 : 0), &d, 2);
        }
    });
    return raw;
}
// The K weights of one GGUF row.
void decode_row(uint32_t t, const uint8_t* row, int K, float* w) {
    const size_t bb = block_bytes(t);
    if (t == b70::GGML_Q3_K) {
        for (int k = 0; k < K; ++k) w[k] = b70::dequant_k23_value<b70::GGML_Q3_K>(row + size_t(k / 256) * bb, k % 256);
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
    Case(sycl::queue& q, uint32_t t_, Shape s_) : t(t_), s(s_), raw(random_weights(t_, s_)), w(q, permuted(t_, s_, raw)) {}
    static std::vector<uint8_t> permuted(uint32_t t, Shape s, const std::vector<uint8_t>& raw) {
        auto v = raw;
        const bool ok = t == b70::GGML_Q3_K ? k23::permute_matrix_cpu(t, v.data(), s.N, s.K) : iq::permute_matrix_cpu(t, v.data(), s.N, s.K);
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
Error compare(const std::vector<float>& y, int N, const std::vector<int>& cols, const std::vector<double>& ref, int M) {
    double d2 = 0, r2 = 0, most = 0;
    for (size_t i = 0; i < cols.size(); ++i)
        for (int m = 0; m < M; ++m) {
            const double r = ref[i * size_t(kMaxM) + m], d = double(y[size_t(m) * N + cols[i]]) - r;
            d2 += d * d, r2 += r * r, most = std::isfinite(d) ? std::max(most, std::fabs(d)) : INFINITY;
        }
    return {std::sqrt(d2 / r2), most, std::sqrt(r2 / double(cols.size() * size_t(M)))};
}

// The launch of launch_fast_dpas() from 25 rows on, as wide_dpas() has it without B70_MUSE_IQ_DPAS_MT16: two teams and tiles of wide_rows() rows,
// 32 for IQ4_XS and Q3_K and 16 for the others. false: a type without a kernel here, or fewer rows, for which it takes other kernels.
bool baseline(sycl::queue& q, const iq::MuseIquantLuts& l, uint32_t t, const uint8_t* w, const float* x, float* y, int M, int N, int K) {
    if (M < 25) return false;
    const auto go = [&]<int MT, class Kernel>(const Kernel& k) {   // submit() of the two headers
        const size_t bands = (size_t(N / 16) + Kernel::BANDS - 1) / Kernel::BANDS, tiles = (size_t(M) + MT - 1) / MT;
        q.parallel_for(sycl::nd_range<2>({bands, tiles * Kernel::WG}, {1, size_t(Kernel::WG)}), k);
    };
    const auto* const tiles = reinterpret_cast<const uint32_t*>(w);
    if (t == b70::GGML_Q3_K) {
        constexpr int MT = k23::wide_rows(b70::GGML_Q3_K);
        static_assert(MT == 32);
        go.template operator()<MT>(k23::dev::DpasKernel<b70::GGML_Q3_K, MT, 2>{{tiles, x, y, M, N, K, false}});
        return true;
    }
    bool ok = false;
    iq::with_type(t, [&]<uint32_t T>() {
        if constexpr (has_baseline(T)) {
            constexpr int MT = iq::wide_rows(T);
            static_assert(MT == (T == b70::GGML_IQ4_XS ? 32 : 16));
            go.template operator()<MT>(iq::dev::DpasKernel<T, MT, 2>{{tiles, l.grid(t), x, y, M, N, K}});
            ok = true;
        }
    });
    return ok;
}

// The dead buffers of the graph, with a guard behind each.
constexpr uint8_t kMark = 0xff;   // NaN as FP32: scratch that is read before it is written does not go unseen
constexpr size_t kGuard = 4096;
// y before a launch. By memset(): fill() would bring kernels of its own.
constexpr int kFillByte = 0x47;
const float kFill = sycl::bit_cast<float>(0x47474747u);
struct Rooms {
    Dev<uint8_t> attn, gate, up;
    explicit Rooms(sycl::queue& q) : attn(q, kHeadBytes + kGuard), gate(q, kHeadBytes + kGuard), up(q, kFfBytes + kGuard) {
        for (auto* d : {&attn, &gate, &up}) q.memset(d->p, kMark, d->n);
        q.wait_and_throw();
    }
    // What iq_strip_project() lends.
    st::Request request(uint32_t t, const void* w, const float* x, float* y, int M, Shape s) const {
        st::Request r{.type = t, .w = w, .x = x, .y = y, .M = M, .N = s.N, .K = s.K, .strip = {}, .act = {}, .min_m = 1};
        if (s.K != 6656) r.strip = {up.p, kFfBytes};
        else if (s.N == 4096) r.strip = {attn.p, kHeadBytes}, r.act = {up.p, kFfBytes};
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
void test_guards(sycl::queue& q, const iq::MuseIquantLuts& l) {
    constexpr int M = st::kMinRows, N = 256, K = 1024;
    const uint32_t t = b70::GGML_IQ3_S;
    Case c(q, t, {N, K});
    // Room for all rows at once, and the least that plan() takes: strips of kMinChunk rows. Between the two the strips are smaller.
    const size_t strip = st::strip_bytes(t, N, K), least = st::min_strip_bytes(t, N, K), act = st::act_bytes(M, K);
    Dev<float> x(q, size_t(M) * K + 64), y(q, size_t(M) * N + 64);
    Dev<uint8_t> room(q, strip + act + 64), side(q, act + 64);
    q.memset(x.p, 0, x.n * 4), q.memset(y.p, kFillByte, y.n * 4), q.memset(room.p, kMark, room.n), q.memset(side.p, kMark, side.n);
    q.wait_and_throw();
    const st::Request good{.type = t, .w = c.w.p, .x = x.p, .y = y.p, .M = M, .N = N, .K = K, .strip = {room.p, strip + act}, .act = {}};
    const auto refused = [&](const std::string& what, auto change) {
        st::Request r = good;
        change(r);
        const bool taken = bool(st::plan(r));
        check(!taken, "plan accepts " + what);
        if (!taken) check(!st::try_launch(q, l, r), "launched: " + what);   // else it might write there
    };
    check(bool(st::plan(good)), "the request that the others are made of is fine");
    refused("y off a cache line", [](auto& r) { r.y += 1; });
    refused("y off a cache line by 16 bytes", [](auto& r) { r.y += 4; });
    refused("x off a cache line", [](auto& r) { r.x += 1; });
    refused("a strip off a cache line", [&](auto& r) { r.strip.p = room.p + 16; });
    refused("rounded x off a cache line", [&](auto& r) { r.act = {side.p + 16, act}; });
    refused("w off 4 bytes", [&](auto& r) { r.w = c.w.p + 2; });
    refused("no w", [](auto& r) { r.w = nullptr; });
    refused("no x", [](auto& r) { r.x = nullptr; });
    refused("no y", [](auto& r) { r.y = nullptr; });
    refused("no strip", [](auto& r) { r.strip = {}; });
    refused("one byte too few for strip and x", [&](auto& r) { r.strip.bytes = least + act - 1; });
    refused("no bytes", [](auto& r) { r.strip.bytes = 0; });
    refused("one byte too few for x", [&](auto& r) { r.act = {side.p, act - 1}; });
    refused("one byte too few for the strip beside x", [&](auto& r) { r.act = {side.p, act}, r.strip.bytes = least - 1; });
    refused("M = 255", [](auto& r) { r.M = st::kMinRows - 1; });
    refused("M = 0", [](auto& r) { r.M = 0, r.min_m = 0; });
    refused("M past the limit", [](auto& r) { r.M = st::kMaxRows + 1; });
    refused("M below a larger min_m", [](auto& r) { r.min_m = M + 1; });
    refused("K % 256", [](auto& r) { r.K = K - 128; });
    refused("K past the limit", [](auto& r) { r.K = 1 << 20; });
    refused("N % 16", [](auto& r) { r.N = N - 8; });
    refused("negative sizes", [](auto& r) { r.N = -N, r.K = -K; });
    refused("Q2_K", [](auto& r) { r.type = b70::GGML_Q2_K; });
    refused("Q4_K", [](auto& r) { r.type = b70::GGML_Q4_K; });
    refused("x in the strip", [&](auto& r) { r.x = reinterpret_cast<const float*>(room.p); });
    refused("y in the strip", [&](auto& r) { r.y = reinterpret_cast<float*>(room.p); });
    refused("x in y", [&](auto& r) { r.x = y.p; });
    refused("w in the strip", [&](auto& r) { r.w = room.p; });
    refused("w in y", [&](auto& r) { r.w = y.p; });
    refused("rounded x in the strip", [&](auto& r) { r.act = {room.p + 64, act}; });
    refused("rounded x in x", [&](auto& r) { r.act = {x.p, act}; });
    constexpr uintptr_t kLastLine = ~uintptr_t(0) - 63;   // all that starts here wraps around
    refused("a strip past the end of the address space", [&](auto& r) { r.strip = {reinterpret_cast<void*>(kLastLine), strip + act}; });
    refused("a strip there beside rounded x", [&](auto& r) { r.strip = {reinterpret_cast<void*>(kLastLine), strip}, r.act = {side.p, act}; });
    refused("rounded x past the end of the address space", [&](auto& r) { r.act = {reinterpret_cast<void*>(kLastLine), act}; });
    refused("x past the end of the address space", [](auto& r) { r.x = reinterpret_cast<const float*>(kLastLine); });
    refused("y past the end of the address space", [](auto& r) { r.y = reinterpret_cast<float*>(kLastLine); });
    refused("w past the end of the address space", [](auto& r) { r.w = reinterpret_cast<const void*>(kLastLine); });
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
        for (const uint32_t type : {b70::GGML_IQ3_S, b70::GGML_Q2_0, b70::GGML_Q3_K}) {   // the last two do not read the grids
            st::Request small = good;
            small.type = type, small.M = 64, small.N = 16, small.K = 256, small.min_m = 1, small.act = {side.p, act};
            check(st::plan(small) && st::plan(small, luts), std::string(name(type)) + " beside the grids is fine");
            const auto in_grids = [&](const char* what, auto change) {
                st::Request r = small;
                change(r);
                const std::string text = std::string(name(type)) + " " + what + " in the grids";
                check(bool(st::plan(r)), text + ": nothing else is wrong with it");
                check(!st::plan(r, luts), "plan accepts " + text);
                check(!st::try_launch(q, l, r), "launched: " + text);
            };
            in_grids("strip", [&](auto& r) { r.strip = inside; });
            in_grids("rounded x", [&](auto& r) { r.act = inside; });
            in_grids("y", [&](auto& r) { r.y = reinterpret_cast<float*>(in); });
        }
        q.wait_and_throw();
        check(grids() == before, "the grids have changed");
    }
    const auto split = [&](const std::string& what, size_t bytes, int chunk) {
        for (const bool beside : {false, true}) {
            st::Request r = good;
            r.strip.bytes = bytes + (beside ? 0 : act);
            if (beside) r.act = {side.p, act};
            const st::Plan p = st::plan(r);
            check(p.chunk == chunk && p.part == K && p.strip_bytes == st::strip_bytes(t, chunk, K) && p.strip_bytes <= bytes, "strips with " + what);
        }
    };
    check(least == st::strip_bytes(t, st::kMinChunk, K) && least < strip, "the least room is a strip of kMinChunk rows");
    split("room for all rows", strip, N);
    split("one byte less than that", strip - 1, N / 2);   // 192 + 64 rows would be as many launches
    split("the least room", least, st::kMinChunk);
    {
        st::Request r = good;
        r.M = st::kMinRows - 1, r.min_m = 1;
        check(bool(st::plan(r)), "fewer rows are fine if the caller asks for them");
    }
    sycl::queue ooo(q.get_context(), q.get_device());
    check(!st::try_launch(ooo, l, good), "an out-of-order queue is refused");
    check(!st::try_launch(q, iq::MuseIquantLuts{}, good), "missing grids are refused");
    q.wait_and_throw();
    bool same = true;
    for (const float v : y.host(0, y.n)) same &= v == kFill;
    for (const uint8_t v : room.host(0, room.n)) same &= v == kMark;
    for (const uint8_t v : side.host(0, side.n)) same &= v == kMark;
    check(same, "a refused launch has written something");
    check(st::try_launch(q, l, good), "the good request is launched");
    q.wait_and_throw();
    bool zero = true;
    const auto out = y.host(0, y.n);
    for (size_t i = 0; i < size_t(M) * N; ++i) zero &= out[i] == 0.0f;
    check(zero && out[size_t(M) * N] == kFill, "x = 0 gives y = 0");

    std::printf("%-8s %6s %6s %4s  %5s %5s %6s %8s %9s\n", "type", "N", "K", "M", "rows", "K", "strips", "threads", "MiB in L2");
    // plan() reads nothing, so five made-up addresses 4 GiB apart will do. They are integers until they are complete.
    static_assert(sizeof(uintptr_t) == 8 && kFfBytes < (size_t(1) << 32) && st::weight_bytes(b70::GGML_IQ4_XS, 19968, 6656) < (size_t(1) << 32));
    const auto at = []<class T>(std::type_identity<T>, unsigned place) { return reinterpret_cast<T*>((uintptr_t(1) << 40) + (uintptr_t(place) << 32)); };
    constexpr std::type_identity<void> kBytesAt{};
    constexpr std::type_identity<float> kFloatsAt{};
    for (const uint32_t type : kTypes)
        for (const Shape s : kShapes)
            for (const int m : kRowsOfX) {
                st::Request r{.type = type, .w = at(kBytesAt, 0), .x = at(kFloatsAt, 1), .y = at(kFloatsAt, 2), .M = m, .N = s.N, .K = s.K, .strip = {}, .act = {}, .min_m = 1};
                if (s.K == 6656) r.strip = {at(kBytesAt, 3), kHeadBytes}, r.act = {at(kBytesAt, 4), kHeadBytes};
                else r.strip = {at(kBytesAt, 3), kFfBytes};
                const st::Plan p = st::plan(r);
                const size_t set = p.strip_bytes + st::act_bytes(m, p.part) + size_t(m) * size_t(p.chunk) * 4;
                check(p && p.chunk % 64 == 0 && p.part % 256 == 0 && p.part <= s.K && p.strip_bytes <= r.strip.bytes && set <= st::kL2Set, label(type, s, m) + " plan");
                // Refused at exactly one byte below the least room.
                r.act = {at(kBytesAt, 4), kFfBytes};
                r.strip.bytes = st::min_strip_bytes(type, s.N, s.K);
                const st::Plan small = st::plan(r);
                check(small && small.strip_bytes <= r.strip.bytes, label(type, s, m) + " plan with the least room");
                --r.strip.bytes;
                check(!st::plan(r), label(type, s, m) + " plan with a byte less");
                if (!p || (type != b70::GGML_IQ3_S && type != b70::GGML_IQ2_S)) continue;
                const int strips = (s.N + p.chunk - 1) / p.chunk * ((s.K + p.part - 1) / p.part);
                std::printf("%-8s %6d %6d %4d  %5d %5d %6d %8d %9.1f\n", name(type), s.N, s.K, m, p.chunk, p.part, strips,
                            (p.chunk + 63) / 64 * ((m + 255) / 256) * 32, double(set) / (1 << 20));
            }
    for (const int gx : {1, 3, 4, 7, 18, 31, 32})
        for (const int gy : {1, 2, 4, 16}) check(st::swizzle_ok(gx, gy), "swizzle " + std::to_string(gx) + " x " + std::to_string(gy));
    std::printf("guards: done\n");
}

// QuantKernel on x that int8 cannot hold: NaN, Inf and values past 1e30 make their row of y NaN, zeros of either sign and values below 1e-30 count
// as zero, 1e-30 does not, and all other rows keep their bits. N = 48 leaves a quarter of the last 64 rows of the strip empty, M = 61 three rows of x.
void test_special_values(sycl::queue& q, const iq::MuseIquantLuts& l) {
    constexpr int M = 61, K = 512;
    constexpr Shape s{48, K};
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
            else if (k == 37 + r.m * 7) odd[size_t(r.m * K + k)] = r.v;
        }
    const Dev<float> x0(q, plain), x1(q, odd);
    constexpr size_t kPad = 1024, kValues = size_t(M) * s.N;
    static_assert(kPad % 16 == 0);
    Dev<float> y(q, kValues + 2 * kPad);
    std::vector<int> cols(static_cast<size_t>(s.N));
    for (int n = 0; n < s.N; ++n) cols[size_t(n)] = n;
    for (const uint32_t t : {b70::GGML_IQ3_S, b70::GGML_IQ2_S, b70::GGML_Q3_K}) {   // a grid, two scales per 32 K, and none of both
        const Case c(q, t, s);
        const std::string at = label(t, s, M) + " special x: ";
        const size_t strip = st::strip_bytes(t, s.N, K), act = st::act_bytes(M, K);
        const auto run = [&](const float* x) {
            // Rooms of just the bytes that are asked for, full of NaN, with a guard on both sides.
            Dev<uint8_t> a(q, act + 2 * kGuard), b(q, strip + 2 * kGuard);
            q.memset(a.p, kMark, a.n), q.memset(b.p, kMark, b.n), q.memset(y.p, kFillByte, y.n * 4);
            q.wait_and_throw();
            const st::Request r{.type = t, .w = c.w.p, .x = x, .y = y.p + kPad, .M = M, .N = s.N, .K = K,
                                .strip = {b.p + kGuard, strip}, .act = {a.p + kGuard, act}, .min_m = 1};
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
            if (it->want == Want::value) ok = r2 > 0 && std::sqrt(d2 / r2) <= kExactRelL2;
            check(ok, at + it->what);
        }
    }
    std::printf("special values: done\n");
}

// ---------------------------------------------------------------------------------------------------------------------
void test_values(sycl::queue& q, const iq::MuseIquantLuts& l, const std::vector<uint32_t>& types, bool integers, bool quick) {
    constexpr size_t kPad = 4096;
    const Rooms rooms(q);
    std::vector<Shape> shapes(std::begin(kShapes), std::end(kShapes));
    if (quick) shapes = {{6656, 19968}, {4096, 6656}};
    if (integers) shapes.push_back({4096 + 16, 6656}), shapes.push_back({48, 256});   // half a work-group at the end, the narrowest K
    for (const Shape s : shapes) {
        const auto cols = sample(s.N);
        const auto hx = make_x(kMaxM, s.K, integers);
        const Dev<float> x(q, hx);
        Dev<float> y(q, size_t(kMaxM) * s.N + 2 * kPad);
        for (const uint32_t t : types) {
            const Case c(q, t, s);
            const auto ref = reference(c, cols, hx, kMaxM);
            const auto run = [&](int M, auto launch) {
                q.memset(y.p, kFillByte, y.n * 4);
                check(launch(y.p + kPad), label(t, s, M) + " was refused");
                q.wait_and_throw();
                const size_t values = size_t(M) * s.N;
                bool clean = true;
                for (const float v : y.host(0, kPad)) clean &= v == kFill;
                for (const float v : y.host(kPad + values, kPad)) clean &= v == kFill;
                check(clean, label(t, s, M) + " wrote outside y");
                return y.host(kPad, values);
            };
            for (const int M : kRowsOfX) {
                if (quick && M != 188 && M != 512) continue;
                const auto got = run(M, [&](float* to) { return st::try_launch(q, l, rooms.request(t, c.w.p, x.p, to, M, s)); });
                const Error e = compare(got, s.N, cols, ref, M);
                check(e.rel <= (integers ? kExactRelL2 : kParityRelL2) && std::isfinite(e.most), label(t, s, M) + " relL2 " + std::to_string(e.rel));
                std::printf("%-6s %-34s relL2 %.3e  max_abs %.3e  (rms of y %.3e)", integers ? "exact" : "parity", label(t, s, M).c_str(), e.rel, e.most, e.rms);
                // Every value of y, not the sampled ones only: a tile that was left out keeps the fill.
                size_t left = 0;
                for (const float v : got) left += v == kFill || !std::isfinite(v);
                check(left == 0, label(t, s, M) + " left " + std::to_string(left) + " values out");
                if (M == 512 && !integers && has_baseline(t)) {
                    const Error b = compare(run(M, [&](float* to) { return baseline(q, l, t, c.w.p, x.p, to, M, s.N, s.K); }), s.N, cols, ref, M);
                    check(b.rel <= 1e-3, label(t, s, M) + " DpasKernel relL2 " + std::to_string(b.rel));
                    std::printf("  DpasKernel %.3e", b.rel);
                }
                std::printf("\n");
            }
            // Rounded x and strip in one buffer of 8 MiB: smaller strips, the same bits.
            if (s.K == 6656 && s.N >= 4096) {
                auto one = rooms.request(t, c.w.p, x.p, nullptr, 512, s);
                one.act = {};
                const auto a = run(512, [&](float* to) { return one.y = to, st::try_launch(q, l, one); });
                const auto b = run(512, [&](float* to) { return st::try_launch(q, l, rooms.request(t, c.w.p, x.p, to, 512, s)); });
                check(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, label(t, s, 512) + " the bits depend on the strip");
            }
            // The other tile adds in the same order.
            for (const int M : {492, 512}) {
                const auto a = run(M, [&](float* to) { return st::try_launch<st::dev::Tall>(q, l, rooms.request(t, c.w.p, x.p, to, M, s)); });
                const auto b = run(M, [&](float* to) { return st::try_launch(q, l, rooms.request(t, c.w.p, x.p, to, M, s)); });
                check(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, label(t, s, M) + " the bits depend on the tile");
            }
            std::fflush(stdout);
        }
    }
    check(rooms.clean(), "wrote behind a scratch buffer");
    std::printf("%s: done\n", integers ? "exact" : "parity");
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
    const int reps = quick ? 3 : 6;
    sycl::queue timed(q.get_context(), q.get_device(), {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    std::printf("%-36s %-5s %10s %10s %7s %8s %8s\n", "bench", "", "Dpas us", "strip us", "ratio", "Dpas", "TOPS");
    double sum_a = 0, sum_b = 0;
    for (const Shape s : kShapes) {
        const auto hx = make_x(kMaxM, s.K, false);
        const Dev<float> x(q, hx), x0(q, hx);
        const Dev<float> y(q, size_t(kMaxM) * s.N);
        for (const uint32_t t : types) {
            if (!has_baseline(t)) {
                if (s.N == kShapes[0].N) std::printf("SKIPPED bench of %s: no DpasKernel in this test\n", name(t));
                continue;
            }
            const Case c(q, t, s);
            for (const int M : {512, 256, 188}) {
                for (const bool warm : {false, true}) {
                    // Wall time of a launch and its wait. Both arms carry the same 20 to 30 us of it.
                    const auto time = [&](bool strip) {
                        q.parallel_for(sycl::nd_range<1>(kFlush / 4, 64), CopyKernel{junk.p, sink.p});
                        if (warm)   // x as the layer finds it: written by the launch before
                            q.parallel_for(sycl::nd_range<1>(size_t(M) * s.K, 64), CopyKernel{reinterpret_cast<const uint32_t*>(x0.p), reinterpret_cast<uint32_t*>(x.p)});
                        q.wait_and_throw();
                        const auto t0 = std::chrono::steady_clock::now();
                        const bool ok = strip ? st::try_launch(q, l, rooms.request(t, c.w.p, x.p, y.p, M, s)) : baseline(q, l, t, c.w.p, x.p, y.p, M, s.N, s.K);
                        q.wait_and_throw();
                        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                        check(ok, label(t, s, M) + " was refused");
                        return us;
                    };
                    (void)time(false), (void)time(true);
                    std::vector<double> a, b;
                    for (int r = 0; r < reps; ++r) {
                        a.push_back(time(false)), b.push_back(time(true));
                        b.push_back(time(true)), a.push_back(time(false));
                    }
                    const double ua = median(a), ub = median(b), ops = 2.0 * M * s.N * s.K * 1e-6;
                    if (warm && M == 512) sum_a += ua, sum_b += ub;
                    std::printf("%-36s %-5s %10.1f %10.1f %6.2fx %8.1f %8.1f%s\n", label(t, s, M).c_str(), warm ? "warm" : "cold", ua, ub, ua / ub, ops / ua, ops / ub,
                                M < st::kMinRows ? "  (the graph takes DpasKernel)" : "");
                }
                // Where the time of the strips goes: device clocks, L2 flushed before.
                const auto split = [&]<class Tile>(const char* tile) {
                    std::vector<double> part[3], gaps, spans;
                    int launches = 0;
                    for (int r = 0; r <= reps; ++r) {
                        timed.parallel_for(sycl::nd_range<1>(kFlush / 4, 64), CopyKernel{junk.p, sink.p});
                        timed.wait_and_throw();
                        std::vector<std::pair<st::Stage, sycl::event>> events;
                        const bool ok = st::try_launch<Tile>(timed, l, rooms.request(t, c.w.p, x.p, y.p, M, s), [&](st::Stage at, const sycl::event& e) { events.emplace_back(at, e); });
                        timed.wait_and_throw();
                        check(ok, label(t, s, M) + " was refused");
                        if (!ok) return;
                        if (r == 0) continue;   // the first one warms up
                        double us[3] = {}, first = INFINITY, last = 0;
                        for (const auto& [at, e] : events) {
                            const double from = double(e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
                            const double to = double(e.get_profiling_info<sycl::info::event_profiling::command_end>()) * 1e-3;
                            us[int(at)] += to - from, first = std::min(first, from), last = std::max(last, to);
                        }
                        for (int i = 0; i < 3; ++i) part[i].push_back(us[i]);
                        gaps.push_back(last - first - us[0] - us[1] - us[2]), spans.push_back(last - first);
                        launches = int(events.size());
                    }
                    const double gemm = median(part[2]);
                    std::printf("  split %s  quant_us %.1f  unpack_us %.1f  gemm_us %.1f  gaps_us %.1f  span_us %.1f  launches %d  gemm %.1f TOPS\n", tile, median(part[0]),
                                median(part[1]), gemm, median(gaps), median(spans), launches, 2.0 * M * s.N * s.K * 1e-6 / gemm);
                };
                split.template operator()<st::dev::Wide>("wide");
                split.template operator()<st::dev::Tall>("tall");
                std::fflush(stdout);
            }
        }
    }
    if (sum_b > 0) std::printf("bench: M=512 warm, all rows above together: %.2fx\n", sum_a / sum_b);
}
} // namespace

int main(int argc, char** argv) {
    constexpr const char* kSections[] = {"guards", "exact", "parity", "bench"};
    constexpr int kTypeCount = int(std::size(kTypes));
    std::vector<std::string> sections(std::begin(kSections), std::end(kSections));
    bool quick = false;
    std::vector<uint32_t> types(std::begin(kTypes), std::end(kTypes));
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") quick = true;
        else if (a == "--only" && i + 1 < argc) {
            const std::string s = argv[++i];
            if (std::find(std::begin(kSections), std::end(kSections), s) == std::end(kSections))
                return std::fprintf(stderr, "no section '%s'\n", s.c_str()), 2;
            sections = {s};
        } else if (a == "--type" && i + 1 < argc) {
            const std::string s = argv[++i];
            int t = -1;
            const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), t);   // digits and nothing else
            if (error != std::errc{} || end != s.data() + s.size() || t < 0 || t >= kTypeCount)
                return std::fprintf(stderr, "--type '%s' is not one of 0 .. %d\n", s.c_str(), kTypeCount - 1), 2;
            types = {kTypes[t]};
        } else return std::fprintf(stderr, "usage: [--only guards|exact|parity|bench] [--type 0..9] [--quick]\n"), 2;
    }
    const auto on = [&](const char* s) { return std::find(sections.begin(), sections.end(), s) != sections.end(); };
    if (on("bench") && std::none_of(types.begin(), types.end(), has_baseline))
        return std::fprintf(stderr, "bench has nothing to run for %s: it has no DpasKernel here. Take --only exact or --only parity\n", name(types[0])), 2;
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        const Luts luts(q);
        const auto section = [&](const char* s, auto run) {
            if (!on(s)) return;
            const int before = checks;
            run();
            if (checks == before) ++failures, std::printf("FAIL %s has checked nothing\n", s);
        };
        section("guards", [&] { test_guards(q, luts.l), test_special_values(q, luts.l); });
        section("exact", [&] { test_values(q, luts.l, types, true, quick); });
        section("parity", [&] { test_values(q, luts.l, types, false, quick); });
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
