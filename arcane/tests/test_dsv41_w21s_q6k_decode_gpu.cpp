// Wave-21S Track B. Local RawGemv oracle; xe2_gemv.hpp is deliberately absent.
#include "deepseek41_q6k_decode_fast.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace raw = b70::dsv41_lossless_q6k;
namespace fast = b70::dsv41_q6k_decode;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;
using Halfs = std::vector<uint16_t>;

void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

Bytes weights(int rows, int K, std::mt19937& rng) {
    Bytes w(raw::detail::weight_bytes(rows, K));
    for (size_t b = 0; b < w.size(); b += 210) {
        for (int i = 0; i < 208; i += 4) {
            const uint32_t v = rng();
            std::memcpy(w.data() + b + i, &v, sizeof(v));
        }
        const uint16_t d = uint16_t(rng());
        std::memcpy(w.data() + b + 208, &d, sizeof(d));
        w[b + 209] = 0x04 + (w[b + 209] & 7);
    }
    return w;
}

enum Pattern { Random, Negative, Subnormal, NegativeZero, Cancellation, Clamped };
constexpr std::array lossless_patterns{Random, Negative, Subnormal, NegativeZero, Cancellation, Clamped};
constexpr std::array balanced_patterns{Random, Clamped};
Floats inputs(Pattern pattern, size_t count, std::mt19937& rng) {
    Floats x(count);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        switch (pattern) {
            case Random: x[i] = dist(rng); break;
            case Negative: x[i] = -std::abs(dist(rng)); break;
            case Subnormal: x[i] = std::bit_cast<float>(uint32_t(rng() & 0x807fffffu)); break;
            case NegativeZero: x[i] = -0.0f; break;
            case Cancellation: x[i] = std::array{0x1p24f, 1.0f, -0x1p24f, -1.0f}[i % 4]; break;
            case Clamped: x[i] = 1024.0f * dist(rng); break;
        }
    }
    return x;
}

#ifdef B70_SHARED_HOST_ONLY
uint16_t half_bits(float f) {
    const float c = std::clamp(f, -65504.0f, 65504.0f);
    const _Float16 h = static_cast<_Float16>(c);
    return std::bit_cast<uint16_t>(h);
}
Halfs half_inputs(const Floats& x) {
    Halfs h(x.size());
    for (size_t i = 0; i < x.size(); ++i) h[i] = half_bits(x[i]);
    return h;
}

template<int M, int R>
size_t check_rows(const Bytes& w, const Halfs& xh, const Floats& xf, int K) {
    const size_t rb = raw::detail::row_bytes(K);
    for (int lane = 0; lane < 16; ++lane) {
        const uint8_t* rows[R];
        for (int r = 0; r < R; ++r) rows[r] = w.data() + r * rb;
        float ref[R][M]{}, got[R][M]{};
        raw::detail::accumulate_rows(rows, xf.data(), K, lane, ref);
        fast::detail::accumulate_half_rows(rows, xh.data(), K, lane, got);
        for (int r = 0; r < R; ++r)
            for (int m = 0; m < M; ++m)
                require(std::memcmp(&ref[r][m], &got[r][m], sizeof(float)) == 0, "FP16 lane mismatch");
    }
    return 16 * R * M;
}
template<int R, int M = 1>
size_t check_m(const Bytes& w, const Halfs& xh, const Floats& xf, int K) {
    size_t count = check_rows<M, R>(w, xh, xf, K);
    if constexpr (M < 8) count += check_m<R, M + 1>(w, xh, xf, K);
    return count;
}

void validation() {
    require(raw::detail::supported_shape(raw::detail::no_head, raw::detail::ko_head), "output shape missing");
    require(raw::detail::weight_bytes(raw::detail::no_head, raw::detail::ko_head) == 542976000u,
            "output.weight byte identity");
    constexpr uintptr_t w = 0x100000000ull, w1 = 0x300000000ull, x = 0x500000000ull;
    constexpr uintptr_t y = 0x700000000ull, y1 = 0x800000000ull;
    auto dense = [&](bool ordered, int M, int N, int K, int G, int R) {
        return fast::detail::valid_dense_io(ordered, reinterpret_cast<void*>(w), reinterpret_cast<void*>(x),
            reinterpret_cast<void*>(y), M, N, K, G, R, G * K, G * N);
    };
    require(dense(true, 8, fast::detail::n_out, fast::detail::k_out, 1, 4), "valid output");
    require(dense(true, 8, fast::detail::n_woa, fast::detail::k_woa, 8, 2), "valid grouped wo_a");
    require(!dense(false, 1, fast::detail::n_out, fast::detail::k_out, 1, 2), "unordered dense");
    require(!dense(true, 0, fast::detail::n_out, fast::detail::k_out, 1, 2), "M=0 accepted");
    require(!dense(true, 9, fast::detail::n_out, fast::detail::k_out, 1, 2), "M=9 accepted");
    require(!dense(true, 1, 256, 5120, 1, 2), "unknown dense shape");
    require(!dense(true, 1, fast::detail::n_out, fast::detail::k_out, 1, 1), "R=1 fast accepted");
    require(!fast::detail::valid_dense_io(true, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w),
        reinterpret_cast<void*>(y), 1, fast::detail::n_out, fast::detail::k_out, 1, 2, 5120, 129280),
        "aliased dense input");
    auto pair = [&](bool ordered, int M, int n0, int n1, int K, int R) {
        return fast::detail::valid_pair_io(ordered, reinterpret_cast<void*>(w), reinterpret_cast<void*>(w1),
            reinterpret_cast<void*>(x), reinterpret_cast<void*>(y), reinterpret_cast<void*>(y1), M, n0, n1, K, R);
    };
    require(pair(true, 8, 1280, 512, 5120, 4), "valid dual QKV");
    require(pair(true, 8, 2304, 2304, 5120, 2), "valid shared expert pair");
    require(!pair(false, 1, 1280, 512, 5120, 2) && !pair(true, 1, 512, 512, 5120, 2), "invalid pair accepted");
    require(!fast::detail::valid_pack_io(true, reinterpret_cast<void*>(x), reinterpret_cast<void*>(x), 16),
            "aliased pack accepted");
    for (int m = 1; m <= 8; ++m) {
        const int lr = raw::detail::q6k_mr_cfg(raw::detail::no_head, raw::detail::ko_head, m);
        require(lr == 0 || lr == 2 || lr == 4, "bad lossless output config");
        for (auto shape : {std::array{fast::detail::n_out, fast::detail::k_out, 1},
                           std::array{fast::detail::n_wob, fast::detail::k_wob, 1},
                           std::array{fast::detail::n_wqb, fast::detail::k_wqb, 1},
                           std::array{fast::detail::n_woa, fast::detail::k_woa, 8}}) {
            const int r = fast::detail::q6k_decode_cfg(shape[0], shape[1], shape[2], m);
            require(r == 0 || r == 2 || r == 4, "bad balanced config");
        }
    }
}

void cpu_tests() {
    validation();
    std::mt19937 rng(0x21c16b);
    constexpr std::array<int, 4> ks{5120, 8192, 1280, 4096};
    size_t checked = 0;
    for (int K : ks) {
        const auto w = weights(4, K, rng);
        for (Pattern p : lossless_patterns) {
            const auto xf = inputs(p, size_t(8) * K, rng);
            const auto xh = half_inputs(xf);
            Floats rounded(xh.size());
            for (size_t i = 0; i < xh.size(); ++i) rounded[i] = b70::f16_bits_to_f32(xh[i]);
            checked += check_m<2>(w, xh, rounded, K);
            checked += check_m<4>(w, xh, rounded, K);
        }
    }
    require(checked == 82944, "CPU check count");
    std::printf("CPU validation=PASS lane_floats=%zu memcmp=0 failures=0\n", checked);
}
#else
using namespace b70;
constexpr int layers = 40, passes = 2;
size_t parity_cases = 0, exact_cases = 0, deterministic_cases = 0, invariant_rows = 0;
double min_cos = 1.0;

// Independent transcription of shipped GemvMRKernel<GGML_Q6_K,M,R>.
template<int M, int R>
struct RawGemvQ6K {
    static constexpr int WG_SG = 16 / R;
    const uint8_t* W;
    const float* X;
    float* Y;
    int N, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace oneapi = sycl::ext::oneapi::experimental;
        return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * WG_SG + sg.get_group_linear_id()) * R;
        const size_t rb = raw::detail::row_bytes(K);
        const uint8_t* wr[R];
        for (int r = 0; r < R; ++r) wr[r] = W + size_t(row0 + r) * rb;
        float acc[R][M]{};
        const int q_sel = lane >> 3, l4 = (lane & 7) * 4, is = (lane >> 2) & 1;
        const int qh_sh_lo = q_sel * 2, qh_sh_hi = 4 + q_sel * 2;
        const int sc_idx_lo = q_sel * 2 + is, sc_idx_hi = 4 + q_sel * 2 + is;
        for (int b = 0; b < K / 256; ++b) {
            const size_t boff = size_t(b) * 210u;
            const int k_base = b * 256;
            float d_r[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int r = 0; r < R; ++r) d_r[r] = f16_bits_to_f32(raw::detail::rd_u16_a2(wr[r] + boff + 208));
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int x_off = k_base + half_i * 128 + q_sel * 32 + l4;
                sycl::float4 xl[M], xh[M];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                for (int m = 0; m < M; ++m) {
                    const float* xm = X + size_t(m) * K + x_off;
                    xl[m] = *reinterpret_cast<const sycl::float4*>(xm);
                    xh[m] = *reinterpret_cast<const sycl::float4*>(xm + 64);
                }
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                for (int r = 0; r < R; ++r) {
                    const uint8_t* blk = wr[r] + boff;
                    const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                    const float sc_lo = d_r[r] * float(sc_h[sc_idx_lo]);
                    const float sc_hi = d_r[r] * float(sc_h[sc_idx_hi]);
                    const uint32_t qlv = raw::detail::rd_u32_a2(blk + half_i * 64 + lane * 4);
                    const uint32_t qhv = raw::detail::rd_u32_a2(blk + 128 + half_i * 32 + l4);
                    const float wl0 = float(int(((qlv >> 0) & 15u) | (((qhv >> (qh_sh_lo + 0)) & 3u) << 4)) - 32);
                    const float wh0 = float(int(((qlv >> 4) & 15u) | (((qhv >> (qh_sh_hi + 0)) & 3u) << 4)) - 32);
                    const float wl1 = float(int(((qlv >> 8) & 15u) | (((qhv >> (qh_sh_lo + 8)) & 3u) << 4)) - 32);
                    const float wh1 = float(int(((qlv >> 12) & 15u) | (((qhv >> (qh_sh_hi + 8)) & 3u) << 4)) - 32);
                    const float wl2 = float(int(((qlv >> 16) & 15u) | (((qhv >> (qh_sh_lo + 16)) & 3u) << 4)) - 32);
                    const float wh2 = float(int(((qlv >> 20) & 15u) | (((qhv >> (qh_sh_hi + 16)) & 3u) << 4)) - 32);
                    const float wl3 = float(int(((qlv >> 24) & 15u) | (((qhv >> (qh_sh_lo + 24)) & 3u) << 4)) - 32);
                    const float wh3 = float(int(((qlv >> 28) & 15u) | (((qhv >> (qh_sh_hi + 24)) & 3u) << 4)) - 32);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                    for (int m = 0; m < M; ++m) {
                        const float dl = mac(mac(mac(wl0 * xl[m].x(), wl1, xl[m].y()), wl2, xl[m].z()), wl3, xl[m].w());
                        const float dh = mac(mac(mac(wh0 * xh[m].x(), wh1, xh[m].y()), wh2, xh[m].z()), wh3, xh[m].w());
                        acc[r][m] = mac(mac(acc[r][m], sc_lo, dl), sc_hi, dh);
                    }
                }
            }
        }
        for (int r = 0; r < R; ++r)
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) Y[size_t(m) * N + row0 + r] = total;
            }
    }
};

template<int M, int R>
void baseline_r(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K) {
    q.parallel_for(sycl::nd_range<1>(size_t(N / R) * 16, size_t(RawGemvQ6K<M, R>::WG_SG) * 16),
                   RawGemvQ6K<M, R>{w, x, y, N, K});
}
void baseline(sycl::queue& q, const uint8_t* w, const float* x, float* y, int N, int K, int M) {
    raw::detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        if constexpr (m >= 5) baseline_r<m, 1>(q, w, x, y, N, K);
        else if (N >= 16384 && (m == 2 || m == 3)) baseline_r<m, 4>(q, w, x, y, N, K);
        else if (N >= 4096) baseline_r<m, 2>(q, w, x, y, N, K);
        else baseline_r<m, 1>(q, w, x, y, N, K);
    });
}

template<class T>
T* alloc(sycl::queue& q, size_t count) {
    auto* p = static_cast<T*>(sycl::aligned_alloc_device(64, count * sizeof(T), q));
    require(p, "device allocation");
    return p;
}
void free_if(sycl::queue& q, void* p) { if (p) sycl::free(p, q); }

struct Shape {
    const char* name;
    int n0, n1, K, G;
    bool pair, lossless;
};
constexpr std::array shapes{
    Shape{"output", fast::detail::n_out, 0, fast::detail::k_out, 1, false, true},
    Shape{"wo_a", fast::detail::n_woa, 0, fast::detail::k_woa, 8, false, false},
    Shape{"wo_b", fast::detail::n_wob, 0, fast::detail::k_wob, 1, false, false},
    Shape{"wq_b", fast::detail::n_wqb, 0, fast::detail::k_wqb, 1, false, false},
    Shape{"wq_a", fast::detail::n_wqa, 0, fast::detail::k_qkv, 1, false, false},
    Shape{"wkv", fast::detail::n_wkv, 0, fast::detail::k_qkv, 1, false, false},
    Shape{"dual_qkv", fast::detail::n_wqa, fast::detail::n_wkv, fast::detail::k_qkv, 1, true, false},
    Shape{"shexp_gate_up", fast::detail::n_shexp, fast::detail::n_shexp, fast::detail::k_shexp, 1, true, false},
};

double cosine(const float* a, const float* b, size_t n) {
    double aa = 0.0, bb = 0.0, ab = 0.0;
    for (size_t i = 0; i < n; ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite output");
        aa += double(a[i]) * a[i]; bb += double(b[i]) * b[i]; ab += double(a[i]) * b[i];
    }
    require(aa > 0.0 && bb > 0.0, "zero output norm");
    return ab / std::sqrt(aa * bb);
}
void compare(const Floats& ref, const Floats& got, bool exact, int M, int width, const char* what) {
    require(ref.size() == got.size() && ref.size() == size_t(M) * width, "compare size");
    if (exact) {
        if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
            size_t bad = 0;
            for (size_t i = 0; i < ref.size(); ++i)
                if (std::bit_cast<uint32_t>(ref[i]) != std::bit_cast<uint32_t>(got[i])) ++bad;
            std::fprintf(stderr, "%s exact failing_floats=%zu\n", what, bad);
            throw std::runtime_error("0-ULP mismatch");
        }
        for (float v : ref) require(std::isfinite(v), "nonfinite exact output");
    } else {
        for (int m = 0; m < M; ++m) {
            const double c = cosine(ref.data() + size_t(m) * width, got.data() + size_t(m) * width, width);
            min_cos = std::min(min_cos, c);
            require(c >= 0.99995, "balanced cosine gate");
        }
    }
}

struct Outputs { Floats a, b; };
struct Slot { uint8_t *w = nullptr, *w1 = nullptr; float* x = nullptr; sycl::half* xh = nullptr; };

struct Family {
    sycl::queue q;
    Shape s;
    int x_pitch, y_pitch, n1;
    size_t cap0, cap1;
    Slot probe;
    float *a0 = nullptr, *a1 = nullptr, *b0 = nullptr, *b1 = nullptr, *tx = nullptr, *ty = nullptr;
    std::array<Slot, layers> slots{};

    Family(sycl::queue queue, Shape shape, std::mt19937& rng) : q(queue), s(shape),
        x_pitch(shape.G * shape.K), y_pitch(shape.G * shape.n0), n1(shape.n1),
        cap0(size_t(8) * y_pitch + 16), cap1(shape.pair ? size_t(8) * n1 + 16 : 0) {
        init_slot(probe, rng);
        a0 = alloc<float>(q, cap0); b0 = alloc<float>(q, cap0);
        if (s.pair) { a1 = alloc<float>(q, cap1); b1 = alloc<float>(q, cap1); }
        if (s.G == 8) { tx = alloc<float>(q, size_t(8) * s.K); ty = alloc<float>(q, size_t(8) * s.n0); }
    }
    ~Family() {
        free_slot(probe);
        for (auto& slot : slots) free_slot(slot);
        for (void* p : {static_cast<void*>(a0), static_cast<void*>(a1), static_cast<void*>(b0),
                        static_cast<void*>(b1), static_cast<void*>(tx), static_cast<void*>(ty)}) free_if(q, p);
    }
    void free_slot(Slot& slot) {
        for (void* p : {static_cast<void*>(slot.w), static_cast<void*>(slot.w1),
                        static_cast<void*>(slot.x), static_cast<void*>(slot.xh)}) free_if(q, p);
        slot = {};
    }
    void init_slot(Slot& slot, std::mt19937& rng) {
        const auto host = weights(s.G * s.n0, s.K, rng);
        slot.w = alloc<uint8_t>(q, host.size());
        q.memcpy(slot.w, host.data(), host.size()).wait_and_throw();
        if (s.pair) {
            const auto host1 = weights(n1, s.K, rng);
            slot.w1 = alloc<uint8_t>(q, host1.size());
            q.memcpy(slot.w1, host1.data(), host1.size()).wait_and_throw();
        }
        slot.x = alloc<float>(q, size_t(8) * x_pitch);
        slot.xh = alloc<sycl::half>(q, size_t(8) * x_pitch);
        const auto x = inputs(Random, size_t(8) * x_pitch, rng);
        q.memcpy(slot.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
    }
    void original(const Slot& slot, float* out0, float* out1, int M) {
        if (s.pair) {
            baseline(q, slot.w, slot.x, out0, s.n0, s.K, M);
            baseline(q, slot.w1, slot.x, out1, n1, s.K, M);
            return;
        }
        if (s.G == 1) {
            baseline(q, slot.w, slot.x, out0, s.n0, s.K, M);
            return;
        }
        for (int g = 0; g < s.G; ++g) {
            const uint8_t* wg = slot.w + size_t(g) * s.n0 * raw::detail::row_bytes(s.K);
            if (M == 1) {
                baseline(q, wg, slot.x + size_t(g) * s.K, out0 + size_t(g) * s.n0, s.n0, s.K, 1);
                continue;
            }
            float* const tx_p = tx;
            float* const ty_p = ty;
            const float* const sx = slot.x;
            q.parallel_for(sycl::range<1>(size_t(M) * s.K), [=](sycl::id<1> id) {
                const int i = int(id[0]), m = i / 4096, k = i % 4096;
                tx_p[i] = sx[size_t(m) * (8 * 4096) + g * 4096 + k];
            });
            baseline(q, wg, tx, ty, s.n0, s.K, M);
            q.parallel_for(sycl::range<1>(size_t(M) * s.n0), [=](sycl::id<1> id) {
                const int i = int(id[0]), m = i / 1024, n = i % 1024;
                out0[size_t(m) * (8 * 1024) + g * 1024 + n] = ty_p[i];
            });
        }
    }
    void candidate(const Slot& slot, float* out0, float* out1, int M, int R, bool lossless) {
        if (lossless) {
            require(raw::try_launch_dsv41_lossless_multirow_q6k(q, slot.w, slot.x, out0, M, s.n0, s.K, R),
                    "lossless launch declined");
            return;
        }
        fast::launch_dsv41_q6k_pack_f32_to_f16(q, slot.x, slot.xh, size_t(M) * x_pitch);
        if (s.pair)
            require(fast::try_launch_dsv41_q6k_pair(q, slot.w, slot.w1, slot.xh, out0, out1,
                                                    M, s.n0, n1, s.K, R), "pair launch declined");
        else
            require(fast::try_launch_dsv41_q6k_decode(q, slot.w, slot.xh, out0, M, s.n0, s.K,
                                                      s.G, x_pitch, y_pitch, R), "dense launch declined");
    }
    Outputs capture(const Slot& slot, float* out0, float* out1, int M, int R, bool lossless, bool use_candidate) {
        q.memset(out0, 0xff, cap0 * sizeof(float));
        if (s.pair) q.memset(out1, 0xff, cap1 * sizeof(float));
        if (use_candidate) candidate(slot, out0, out1, M, R, lossless);
        else original(slot, out0, out1, M);
        Outputs out{Floats(cap0), s.pair ? Floats(cap1) : Floats{}};
        q.memcpy(out.a.data(), out0, cap0 * sizeof(float));
        if (s.pair) q.memcpy(out.b.data(), out1, cap1 * sizeof(float));
        q.wait_and_throw();
        for (size_t i = size_t(M) * y_pitch; i < cap0; ++i)
            require(std::bit_cast<uint32_t>(out.a[i]) == UINT32_MAX, "output tail overwritten");
        if (s.pair)
            for (size_t i = size_t(M) * n1; i < cap1; ++i)
                require(std::bit_cast<uint32_t>(out.b[i]) == UINT32_MAX, "pair tail overwritten");
        out.a.resize(size_t(M) * y_pitch);
        if (s.pair) out.b.resize(size_t(M) * n1);
        return out;
    }
    void check(const Outputs& expected, const Outputs& actual, bool exact, int M) {
        compare(expected.a, actual.a, exact, M, y_pitch, s.name);
        if (s.pair) compare(expected.b, actual.b, exact, M, n1, s.name);
    }
    void parity_mode(std::mt19937& rng, bool lossless) {
        const char* mode = lossless ? "lossless" : "balanced";
        const std::span<const Pattern> patterns = lossless ? std::span<const Pattern>{lossless_patterns}
                                                           : std::span<const Pattern>{balanced_patterns};
        for (Pattern p : patterns) {
            const auto x = inputs(p, size_t(8) * x_pitch, rng);
            q.memcpy(probe.x, x.data(), x.size() * sizeof(float)).wait_and_throw();
            for (int M = 1; M <= 8; ++M) {
                const auto expected = capture(probe, a0, a1, M, 0, lossless, false);
                for (int R : {2, 4}) {
                    auto actual = capture(probe, b0, b1, M, R, lossless, true);
                    check(expected, actual, lossless, M);
                    auto repeated = capture(probe, b0, b1, M, R, lossless, true);
                    require(std::memcmp(actual.a.data(), repeated.a.data(), actual.a.size() * sizeof(float)) == 0 &&
                            (!s.pair || std::memcmp(actual.b.data(), repeated.b.data(), repeated.b.size() * sizeof(float)) == 0),
                            "candidate determinism");
                    ++deterministic_cases;
                    if (lossless) {
                        for (int m = 0; m < M; ++m) {
                            Slot one = probe;
                            one.x = probe.x + size_t(m) * x_pitch;
                            one.xh = probe.xh + size_t(m) * x_pitch;
                            const auto row = capture(one, a0, a1, 1, R, true, true);
                            require(std::memcmp(row.a.data(), actual.a.data() + size_t(m) * y_pitch,
                                                y_pitch * sizeof(float)) == 0, "M=1 row invariance");
                            ++invariant_rows;
                        }
                        ++exact_cases;
                    }
                    ++parity_cases;
                    std::printf("PARITY family=%s mode=%s M=%d pattern=%d R=%d floats=%zu failures=0\n",
                                s.name, mode, M, int(p), R, actual.a.size() + actual.b.size());
                }
            }
        }
    }
    void parity(std::mt19937& rng) {
        if (s.lossless) parity_mode(rng, true);
        parity_mode(rng, false);
    }
    template<class Launch>
    long long sample(Launch launch) {
        q.wait_and_throw();
        const auto start = std::chrono::steady_clock::now();
        for (int pass = 0; pass < passes; ++pass)
            for (int i = 0; i < layers; ++i) launch(i);
        q.wait_and_throw();
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    }
    void abba_mode(bool lossless) {
        for (int M = 1; M <= 8; ++M) {
            const size_t z0 = size_t(M) * y_pitch, z1 = s.pair ? size_t(M) * n1 : 0;
            float* aa0 = alloc<float>(q, layers * z0); float* bb0 = alloc<float>(q, layers * z0);
            float* aa1 = s.pair ? alloc<float>(q, layers * z1) : nullptr;
            float* bb1 = s.pair ? alloc<float>(q, layers * z1) : nullptr;
            auto base = [&](int i) { original(slots[i], aa0 + i * z0, s.pair ? aa1 + i * z1 : nullptr, M); };
            for (int R : {2, 4}) {
                auto cand = [&](int i) {
                    candidate(slots[i], bb0 + i * z0, s.pair ? bb1 + i * z1 : nullptr, M, R, lossless);
                };
                const auto a1t = sample(base), b1t = sample(cand), b2t = sample(cand), a2t = sample(base);
                Outputs expected{Floats(layers * z0), s.pair ? Floats(layers * z1) : Floats{}};
                Outputs actual{Floats(layers * z0), s.pair ? Floats(layers * z1) : Floats{}};
                q.memcpy(expected.a.data(), aa0, expected.a.size() * sizeof(float));
                q.memcpy(actual.a.data(), bb0, actual.a.size() * sizeof(float));
                if (s.pair) {
                    q.memcpy(expected.b.data(), aa1, expected.b.size() * sizeof(float));
                    q.memcpy(actual.b.data(), bb1, actual.b.size() * sizeof(float));
                }
                q.wait_and_throw();
                for (int i = 0; i < layers; ++i) {
                    compare(Floats(expected.a.begin() + i * z0, expected.a.begin() + (i + 1) * z0),
                            Floats(actual.a.begin() + i * z0, actual.a.begin() + (i + 1) * z0), lossless, M, y_pitch, s.name);
                    if (s.pair)
                        compare(Floats(expected.b.begin() + i * z1, expected.b.begin() + (i + 1) * z1),
                                Floats(actual.b.begin() + i * z1, actual.b.begin() + (i + 1) * z1), lossless, M, n1, s.name);
                }
                std::printf("ABBA family=%s%s R=%d M=%d slots=%d passes=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld A2_ns=%lld failures=0\n",
                            s.name, lossless ? "_lossless" : "", R, M, layers, passes, a1t, b1t, b2t, a2t);
            }
            free_if(q, aa0); free_if(q, aa1); free_if(q, bb0); free_if(q, bb1);
        }
    }
    void abba(std::mt19937& rng) {
        for (auto& slot : slots) init_slot(slot, rng);
        if (s.lossless) abba_mode(true);
        abba_mode(false);
    }
};

void gpu_tests(bool do_parity) {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
            device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
            device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (25ull << 30), "low Card 5 free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0");
    sycl::queue q(device, sycl::property::queue::in_order{});
    std::mt19937 rng(0x21c16b);
    for (const auto& s : shapes)
        for (int M = 1; M <= 8; ++M) {
            if (s.lossless)
                std::printf("CONFIG family=%s_lossless M=%d R=%d\n", s.name, M,
                            raw::detail::q6k_mr_cfg(s.n0, s.K, M));
            const int r = s.pair ? fast::detail::q6k_pair_cfg(s.n0, s.n1, s.K, M)
                                 : fast::detail::q6k_decode_cfg(s.n0, s.K, s.G, M);
            std::printf("CONFIG family=%s M=%d R=%d\n", s.name, M, r);
        }
    for (const auto& s : shapes) {
        Family family(q, s, rng);
        if (do_parity) family.parity(rng);
        family.abba(rng);
    }
    q.wait_and_throw();
    std::printf("GPU parity_cases=%zu exact_cases=%zu deterministic_cases=%zu invariant_rows=%zu failures=0 min_cos=%.12f\n",
                parity_cases, exact_cases, deterministic_cases, invariant_rows, min_cos);
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "CPU build takes no arguments");
    cpu_tests();
#else
    require(argc == 2 && (!std::strcmp(argv[1], "--gpu") || !std::strcmp(argv[1], "--gpu-abba")),
            "device execution requires --gpu or --gpu-abba");
    gpu_tests(!std::strcmp(argv[1], "--gpu"));
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
