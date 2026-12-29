// Wave-2AS Track B: narrow Q8_0_P wk / wk+wv WK=13 and WK=26 (AHEAD=true) Q8SplitKernel correctness and microbenchmark.
// Decoupled from the Muse graph and exact kernels: B70_MUSE_KQ_NO_EXACT leaves out the exact kernels and heavy exact headers,
// and we call q8p::narrow_wk_shape + kq::submit<Q8SplitKernel<...>> directly (6 SYCL kernels: 4 split instantiations + 2 quant BLs).
//
//   (no flag)      verify + microbench (default)
//   --verify-only  correctness only
//   --bench-only   microbenchmark only
//   --rounds N     ABBA rounds per cold cell, default 8
//
// Compile with the FP/AOT flags of arcane/scripts/build.sh (-fsycl -O2 -std=c++20 -Wall -Wextra -fp-model=precise
// -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31).
// Run on Card 0 with ZE_AFFINITY_MASK=0.

#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_q8p_int8.hpp"

#include <cstdio>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
int main() {
    std::printf("GPU_MUSE_2AS_Q8P_NARROW SKIPPED (B70_XE_LPG or B70_SHARED_HOST_ONLY)\n");
    return 0;
}
#else

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace kq = b70::muse::kq;
namespace q8 = b70::muse::q8p;
using q8::Hint;

namespace {

constexpr uint8_t kFillByte = 0x7e;
constexpr size_t kGuard = 64;                       // floats (256 B, 64-byte aligned) of 0x7e guard after every output slice
constexpr size_t kFlushBytes = size_t(128) << 20;   // L2 flush buffer (128 MiB > 24 MiB L2)

using NarrowWk13K = q8::Q8SplitKernel<13, 1, Hint::none, false, 2, 1, true>;
using NarrowWk26K = q8::Q8SplitKernel<26, 1, Hint::none, false, 2, 1, true>;
static_assert(NarrowWk13K::SLM == 13u * 1024u && NarrowWk13K::SLM <= 32u * 1024u && NarrowWk13K::kLocal == 13 && NarrowWk13K::WG <= 64);
static_assert(NarrowWk26K::SLM == 26u * 1024u && NarrowWk26K::SLM <= 32u * 1024u && NarrowWk26K::kLocal == 26 && NarrowWk26K::WG <= 64);
static_assert(q8::narrow_wk_shape(512, 6656, 16, 13) && q8::narrow_wk_shape(512, 6656, 1, 26) && q8::narrow_wk_shape(256, 6656, 16, 26));
static_assert(!q8::narrow_wk_shape(512, 6656, 16, 0) && !q8::narrow_wk_shape(4608, 6656, 16, 13));
static_assert(!q8::narrow_wk_shape(512, 4096, 16, 13) && !q8::narrow_wk_shape(512, 5120, 16, 13) && !q8::narrow_wk_shape(512, 6656, 17, 13));

uint64_t checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        if (++failures <= 80) std::printf("FAIL %s\n", what.c_str());
    }
}

uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return (v ^ (v >> 16)) * 0x7feb352du;
}

double half_to_double(uint16_t h) {
    const bool neg = (h & 0x8000u) != 0;
    const unsigned exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    double v = 0.0;
    if (exp == 0) v = std::ldexp(double(man), -24);
    else if (exp == 31u) v = man ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    else v = std::ldexp(double(1024u + man), int(exp) - 25);
    return neg ? -v : v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

template <class T>
struct Buf {
    sycl::queue& q;
    T* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, std::max<size_t>(n_, 64), q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buf(const Buf&) = delete;
    ~Buf() {
        try { q.wait(); } catch (...) {}
        sycl::free(p, q);
    }
};

// High-entropy planar Q8_0_P weights (codes plane [N, K] then FP16 scale plane [N, K/32]) so FlatCCS cannot compress reads.
struct PlanarMat {
    int N, K;
    std::vector<uint8_t> host;
    std::vector<double> deq;   // precomputed [col * K + k] dequantized weights (host reference only)
    std::unique_ptr<Buf<uint8_t>> dev;
    PlanarMat(sycl::queue& q, int n, int k, uint32_t seed, bool build_deq) : N(n), K(k), host(q8::weight_bytes(n, k)) {
        for (size_t i = 0; i < size_t(N) * K; i += 4) {
            const uint32_t h = mix(seed * 0x9e3779b9u + uint32_t(i));
            std::memcpy(host.data() + i, &h, 4);
        }
        for (size_t b = 0; b < size_t(N) * (K / 32); ++b) {
            const uint16_t d = uint16_t(0x2c00u + (mix(seed ^ uint32_t(b) * 0x85ebca6bu) % 0x0c00u));  // normal positive FP16
            std::memcpy(host.data() + size_t(N) * K + b * 2, &d, 2);
        }
        if (build_deq) {
            deq.resize(size_t(N) * K);
            for (int col = 0; col < N; ++col) {
                for (int blk = 0; blk < K / 32; ++blk) {
                    uint16_t hb;
                    std::memcpy(&hb, host.data() + size_t(N) * K + (size_t(col) * (K / 32) + size_t(blk)) * 2, 2);
                    const double d = half_to_double(hb);
                    const int8_t* codes = reinterpret_cast<const int8_t*>(host.data() + size_t(col) * K + size_t(blk) * 32);
                    for (int j = 0; j < 32; ++j) deq[size_t(col) * K + size_t(blk) * 32 + j] = double(codes[j]) * d;
                }
            }
        }
        dev = std::make_unique<Buf<uint8_t>>(q, host.size());
        q.memcpy(dev->p, host.data(), host.size()).wait_and_throw();
    }
};

struct MatSet {
    std::vector<PlanarMat> mats;
    MatSet(sycl::queue& q, const std::vector<int>& ns, int K, uint32_t seed, bool build_deq) {
        for (size_t i = 0; i < ns.size(); ++i) mats.emplace_back(q, ns[i], K, seed + uint32_t(i) * 977u, build_deq);
    }
    int width() const {
        int w = 0;
        for (const auto& m : mats) w += m.N;
        return w;
    }
    size_t weight_bytes() const {
        size_t s = 0;
        for (const auto& m : mats) s += m.host.size();
        return s;
    }
};

struct YLayout {
    size_t off[4] = {};
    size_t total = 0;
};
YLayout layout_of(const MatSet& ms, int M) {
    YLayout l;
    for (size_t i = 0; i < ms.mats.size(); ++i) {
        l.off[i] = l.total;
        l.total += size_t(M) * ms.mats[i].N + kGuard;
    }
    return l;
}

struct OutBuf {
    std::vector<float> y;          // interleaved with guards (size l.total)
    std::vector<float> rows;       // packed [M, width]
};
using KernelFn = void (*)(sycl::queue&, const kq::Args&, int);

void launch_wk1_a0(sycl::queue& q, const kq::Args& a, int width) { kq::submit<q8::Q8SplitKernel<1, 1, Hint::none, false, 2, 1, false>>(q, a, width); }
void launch_wk4_a0(sycl::queue& q, const kq::Args& a, int width) { kq::submit<q8::Q8SplitKernel<4, 1, Hint::none, false, 2, 1, false>>(q, a, width); }
void launch_wk13_a1(sycl::queue& q, const kq::Args& a, int width) { kq::submit<NarrowWk13K>(q, a, width); }
void launch_wk26_a1(sycl::queue& q, const kq::Args& a, int width) { kq::submit<NarrowWk26K>(q, a, width); }

// Exercise production q8::int8_rows() directly (Astra P1-6).
void sel0(sycl::queue& q, const kq::Args& a, int width) { q8::int8_rows(q, a, width, 0, 0); }
void sel13(sycl::queue& q, const kq::Args& a, int width) { q8::int8_rows(q, a, width, 0, 13); }
void sel26(sycl::queue& q, const kq::Args& a, int width) { q8::int8_rows(q, a, width, 0, 26); }
void sel13_fks(sycl::queue& q, const kq::Args& a, int width) { q8::int8_rows(q, a, width, 1, 13); }

// Runs one split kernel on already-quantized rows in dscratch (pad32(M) layout; valid for any M' <= M with pad32(M') == pad32(M)).
OutBuf run_kernel(sycl::queue& q, const MatSet& ms, const void* dscratch, int K, int M, KernelFn fn) {
    const YLayout l = layout_of(ms, M);
    Buf<float> y(q, l.total);
    q.memset(y.p, kFillByte, l.total * sizeof(float)).wait_and_throw();
    kq::Mats m{.type = b70::GGML_Q8_0_P};
    for (size_t i = 0; i < ms.mats.size(); ++i) m.add(ms.mats[i].dev->p, y.p + l.off[i], ms.mats[i].N);
    kq::Args a = kq::args(m, K, M);
    const auto sc = kq::to_scratch(const_cast<void*>(dscratch), M, K);
    a.x = sc.x;
    a.scale = sc.scale;
    a.pad = sc.pad;
    fn(q, a, ms.width());
    q.wait_and_throw();

    OutBuf out;
    out.y.resize(l.total);
    out.rows.resize(size_t(M) * ms.width());
    q.memcpy(out.y.data(), y.p, l.total * sizeof(float)).wait_and_throw();
    size_t col_base = 0;
    for (size_t i = 0; i < ms.mats.size(); ++i) {
        for (int r = 0; r < M; ++r)
            std::memcpy(out.rows.data() + size_t(r) * ms.width() + col_base, out.y.data() + l.off[i] + size_t(r) * ms.mats[i].N,
                        size_t(ms.mats[i].N) * sizeof(float));
        col_base += size_t(ms.mats[i].N);
        const auto* gb = reinterpret_cast<const uint8_t*>(out.y.data() + l.off[i] + size_t(M) * ms.mats[i].N);
        bool guard_ok = true;
        for (size_t b = 0; b < kGuard * sizeof(float); ++b) guard_ok = guard_ok && gb[b] == kFillByte;
        check(guard_ok, "0x7e output guard untouched (matrix " + std::to_string(i) + ")");
    }
    return out;
}

std::vector<double> cpu_ref(sycl::queue& q, const MatSet& ms, const void* dscratch, int M, bool use_rounded_x,
                            const std::vector<float>& hx16, int Mq) {
    const int K = ms.mats[0].K, W = ms.width(), pad = kq::pad32(Mq);
    std::vector<uint8_t> hscratch(kq::scratch_bytes(Mq, K));
    q.memcpy(hscratch.data(), dscratch, hscratch.size()).wait_and_throw();
    const auto* xq = reinterpret_cast<const int8_t*>(hscratch.data());
    const auto* sc = reinterpret_cast<const float*>(hscratch.data() + size_t(Mq) * K);
    std::vector<double> ref(size_t(M) * W, 0.0);
    size_t cbase = 0;
    for (const auto& mat : ms.mats) {
        for (int m = 0; m < M; ++m) {
            std::vector<double> xeff(K);
            for (int k = 0; k < K; ++k) {
                if (use_rounded_x) {
                    const double sgn = ((k / 32) & 1) ? -1.0 : 1.0;   // odd 32-K codes negated on store and d negated in kernel
                    xeff[k] = sgn * double(xq[size_t(m) * K + k]) * double(sc[size_t(k / 256) * pad + m]);
                } else {
                    xeff[k] = double(hx16[size_t(m) * K + k]);
                }
            }
            for (int c = 0; c < mat.N; ++c) {
                const double* wcol = mat.deq.data() + size_t(c) * K;
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += wcol[k] * xeff[k];
                ref[size_t(m) * W + cbase + c] = s;
            }
        }
        cbase += size_t(mat.N);
    }
    return ref;
}

struct ErrStat {
    double max_abs = 0.0, rel_l2 = 0.0, exact_frac = 0.0;
};
ErrStat compare_packed(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStat e;
    long double num = 0.0, den = 0.0;
    size_t exact = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &got[i], 4);
        check(bits != 0x7e7e7e7eu, "active output slot still holds 0x7e byte fill");
        const double d = std::abs(double(got[i]) - ref[i]);
        e.max_abs = std::max(e.max_abs, d);
        num += d * d;
        den += ref[i] * ref[i];
        float rf = float(ref[i]);
        uint32_t rb;
        std::memcpy(&rb, &rf, 4);
        if (bits == rb) ++exact;
    }
    e.exact_frac = double(exact) / double(got.empty() ? 1 : got.size());
    e.rel_l2 = std::sqrt(double(num) / std::max(1e-30, double(den)));
    return e;
}
ErrStat compare_gpu(const std::vector<float>& got, const std::vector<float>& ref) {
    return compare_packed(got, std::vector<double>(ref.begin(), ref.end()));
}

void verify(sycl::queue& q) {
    struct Case {
        const char* name;
        std::vector<int> ns;
        int K;
        bool need_cpu;
    };
    const std::vector<Case> cases = {
        {"wk_N256_K6656", {256}, 6656, true},
        {"wv_N256_K6656", {256}, 6656, true},
        {"single_N512_K6656", {512}, 6656, true},
        {"wk_wv_256p256_K6656", {256, 256}, 6656, true},
        {"guard_K4096_w512", {512}, 4096, false},
        {"guard_K5120_w512", {512}, 5120, false},
        {"guard_w4608_K6656", {4608}, 6656, false},
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& c = cases[ci];
        MatSet ms(q, c.ns, c.K, 1009u + uint32_t(ci) * 7919u, c.need_cpu);
        std::mt19937 rng(42u + uint32_t(ci));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx(size_t(16) * c.K);
        for (float& f : hx) f = nd(rng);

        // Quantize per M so sc.scale offset (`M * K`) matches the exact layout consumed by Q8SplitKernel.
        Buf<float> dx(q, hx.size());
        q.memcpy(dx.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        const size_t sbytes16 = kq::scratch_bytes(16, c.K);
        Buf<uint8_t> scratch16(q, sbytes16 + 256);
        q.memset(scratch16.p, kFillByte, scratch16.n).wait_and_throw();
        kq::launch_quant(q, dx.p, scratch16.p, 16, c.K);
        q.wait_and_throw();
        std::vector<uint8_t> hguard(256);
        q.memcpy(hguard.data(), scratch16.p + sbytes16, 256).wait_and_throw();
        bool sguard_ok = true;
        for (size_t b = 0; b < 256; ++b) sguard_ok = sguard_ok && hguard[b] == kFillByte;
        check(sguard_ok, std::string(c.name) + " 0x7e quant scratch guard untouched");

        std::vector<double> ref_r, ref_x;
        if (c.need_cpu) {
            ref_r = cpu_ref(q, ms, scratch16.p, 16, true, hx, 16);
            ref_x = cpu_ref(q, ms, scratch16.p, 16, false, hx, 16);
        }

        const OutBuf ref13_16 = run_kernel(q, ms, scratch16.p, c.K, 16, launch_wk13_a1);
        const OutBuf ref26_16 = run_kernel(q, ms, scratch16.p, c.K, 16, launch_wk26_a1);

        const int Ms[] = {1, 4, 8, 16};
        for (int mi = 0; mi < 4; ++mi) {
            const int M = Ms[mi];
            const size_t sbytes = kq::scratch_bytes(M, c.K);
            Buf<uint8_t> scratch(q, sbytes + 256);
            q.memset(scratch.p, kFillByte, scratch.n).wait_and_throw();
            kq::launch_quant(q, dx.p, scratch.p, M, c.K);
            q.wait_and_throw();
            const size_t pack_m = size_t(M) * ms.width();
            const OutBuf r1 = run_kernel(q, ms, scratch.p, c.K, M, launch_wk1_a0);
            const OutBuf r4 = run_kernel(q, ms, scratch.p, c.K, M, launch_wk4_a0);
            const OutBuf r13 = run_kernel(q, ms, scratch.p, c.K, M, launch_wk13_a1);
            const OutBuf r26 = run_kernel(q, ms, scratch.p, c.K, M, launch_wk26_a1);

            const ErrStat e13_1 = compare_gpu(r13.rows, r1.rows), e26_1 = compare_gpu(r26.rows, r1.rows);
            const ErrStat e13_4 = compare_gpu(r13.rows, r4.rows), e26_4 = compare_gpu(r26.rows, r4.rows);
            const std::string tag = std::string(c.name) + " M=" + std::to_string(M);
            check(e13_1.rel_l2 < 1e-4 && e26_1.rel_l2 < 1e-4,
                  tag + " narrow vs WK1 relL2=" + std::to_string(e13_1.rel_l2) + "/" + std::to_string(e26_1.rel_l2));
            check(e13_4.rel_l2 < 1e-4 && e26_4.rel_l2 < 1e-4,
                  tag + " narrow vs WK4 relL2=" + std::to_string(e13_4.rel_l2) + "/" + std::to_string(e26_4.rel_l2));

            if (c.need_cpu) {
                const std::vector<double> rr(ref_r.data(), ref_r.data() + pack_m);
                const std::vector<double> rx(ref_x.data(), ref_x.data() + pack_m);
                const ErrStat c13 = compare_packed(r13.rows, rr), c26 = compare_packed(r26.rows, rr);
                const ErrStat x1 = compare_packed(r1.rows, rx), x13 = compare_packed(r13.rows, rx), x26 = compare_packed(r26.rows, rx);
                check(c13.rel_l2 < 1e-4 && c26.rel_l2 < 1e-4,
                      tag + " CPU(rounded x) relL2 13=" + std::to_string(c13.rel_l2) + " 26=" + std::to_string(c26.rel_l2));
                check(x13.rel_l2 < 0.03 && x26.rel_l2 < 0.03 && x1.rel_l2 < 0.03,
                      tag + " CPU(unrounded x) relL2=" + std::to_string(x13.rel_l2) + "/" + std::to_string(x26.rel_l2));
                std::printf("VERIFY %-22s M=%2d cpuRef_relL2(13/26)=%.3e/%.3e vsWK1=%.3e/%.3e cpuRefX(1/13/26)=%.4f/%.4f/%.4f exact_eq_WK1=%.4f\n",
                            c.name, M, c13.rel_l2, c26.rel_l2, e13_1.rel_l2, e26_1.rel_l2, x1.rel_l2, x13.rel_l2, x26.rel_l2, e13_1.exact_frac);
            } else {
                // Guard / non-regression shapes: narrow_wk_shape must be false and narrow selection falls back 0-ULP to legacy WK=1.
                check(!q8::narrow_wk_shape(ms.width(), c.K, M, 13) && !q8::narrow_wk_shape(ms.width(), c.K, M, 26),
                      tag + " narrow_wk_shape rejects guard shape");
                const OutBuf s0 = run_kernel(q, ms, scratch.p, c.K, M, sel0);
                const OutBuf s13 = run_kernel(q, ms, scratch.p, c.K, M, sel13);
                const OutBuf s26 = run_kernel(q, ms, scratch.p, c.K, M, sel26);
                check(same_bits(s0.rows, r1.rows) && same_bits(s13.rows, r1.rows) && same_bits(s26.rows, r1.rows),
                      tag + " guard fallback 0-ULP memcmp vs legacy WK=1");
            }

            if (q8::narrow_wk_shape(ms.width(), c.K, M, 13) && q8::narrow_wk_shape(ms.width(), c.K, M, 26)) {
                const OutBuf s13 = run_kernel(q, ms, scratch.p, c.K, M, sel13);
                const OutBuf s26 = run_kernel(q, ms, scratch.p, c.K, M, sel26);
                const OutBuf s0 = run_kernel(q, ms, scratch.p, c.K, M, sel0);
                const OutBuf sfks = run_kernel(q, ms, scratch.p, c.K, M, sel13_fks);
                check(same_bits(s13.rows, r13.rows) && same_bits(s26.rows, r26.rows) && same_bits(s0.rows, r1.rows) && same_bits(sfks.rows, r1.rows),
                      tag + " production int8_rows() exact match (WK=0/13/26 + force_ks=1 refusal)");
            }

            // M-invariance: every row m in [0, M) must match row m of the M=16 run for the same WK.
            if (M != 16) {
                const size_t W = size_t(ms.width());
                bool minv13 = true, minv26 = true;
                for (int m = 0; m < M; ++m) {
                    if (std::memcmp(r13.rows.data() + size_t(m) * W, ref13_16.rows.data() + size_t(m) * W, W * sizeof(float)) != 0) minv13 = false;
                    if (std::memcmp(r26.rows.data() + size_t(m) * W, ref26_16.rows.data() + size_t(m) * W, W * sizeof(float)) != 0) minv26 = false;
                }
                check(minv13 && minv26, tag + " row bits M-invariant (WK13 && WK26)");
            }
        }
        std::printf("VERIFY %s done\n", c.name);
        std::fflush(stdout);
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2.0;
}

struct BenchArm {
    const char* name;
    int wk;
    KernelFn fn;
};

void bench(sycl::queue& q, uint8_t* flush, int rounds) {
    for (int width_mode = 0; width_mode < 2; ++width_mode) {
        const std::vector<int> ns = width_mode == 0 ? std::vector<int>{256, 256} : std::vector<int>{512};
        const int K = 6656, M = 16;
        const char* label = width_mode == 0 ? "wk+wv(256+256)" : "single_N512";
        MatSet ms(q, ns, K, 5150u + uint32_t(width_mode) * 131u, false);
        std::mt19937 rng(777u + uint32_t(width_mode));
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx(size_t(M) * K);
        for (float& f : hx) f = nd(rng);
        Buf<float> x(q, hx.size());
        q.memcpy(x.p, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        Buf<uint8_t> scratch(q, kq::scratch_bytes(M, K));
        kq::launch_quant(q, x.p, scratch.p, M, K);
        q.wait_and_throw();

        const YLayout l = layout_of(ms, M);
        Buf<float> y(q, l.total);
        kq::Mats m{.type = b70::GGML_Q8_0_P};
        for (size_t i = 0; i < ms.mats.size(); ++i) m.add(ms.mats[i].dev->p, y.p + l.off[i], ms.mats[i].N);
        kq::Args a = kq::args(m, K, M);
        const auto sc = kq::to_scratch(scratch.p, M, K);
        a.x = sc.x;
        a.scale = sc.scale;
        a.pad = sc.pad;
        const int W = ms.width();
        const double gbytes = double(ms.weight_bytes()) / 1.0e9;

        const std::vector<BenchArm> arms = {
            {"WK=1_A0", 1, launch_wk1_a0},
            {"WK=4", 4, launch_wk4_a0},
            {"WK=13_A1", 13, launch_wk13_a1},
            {"WK=26_A1", 26, launch_wk26_a1},
        };
        std::vector<std::vector<double>> cold(arms.size());
        std::vector<double> warm_one(arms.size(), 0.0), warm_burst(arms.size(), 0.0);
        const int order[] = {0, 1, 2, 3, 3, 2, 1, 0};

        for (const auto& ar : arms) ar.fn(q, a, W);
        q.wait_and_throw();

        for (int r = 0; r < rounds; ++r) {
            for (int idx : order) {
                q.memset(flush, idx + 1, kFlushBytes).wait_and_throw();
                const auto t0 = std::chrono::steady_clock::now();
                arms[idx].fn(q, a, W);
                q.wait_and_throw();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                check(us > 0.0 && std::isfinite(us), "positive cold microbench sample");
                cold[idx].push_back(us);
            }
        }
        for (size_t i = 0; i < arms.size(); ++i) {
            std::vector<double> s;
            for (int k = 0; k < 30; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                arms[i].fn(q, a, W);
                q.wait_and_throw();
                s.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
            warm_one[i] = median(s);
            constexpr int ITERS = 60;
            arms[i].fn(q, a, W);
            q.wait_and_throw();
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < ITERS; ++k) arms[i].fn(q, a, W);
            q.wait_and_throw();
            warm_burst[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITERS;
        }
        double best_us = 1e30;
        int best_wk = 0;
        for (size_t i = 0; i < arms.size(); ++i) {
            const double cm = median(cold[i]);
            if (i >= 2 && cm < best_us) { best_us = cm; best_wk = arms[i].wk; }
            std::printf("BENCH_NARROW %s M=%d width=%d K=%d %s cold_us=%.2f cold_GBps=%.2f warm_us=%.2f warm_GBps=%.2f warm_burst_us=%.2f warm_burst_GBps=%.2f speedup_vs_WK1_cold=%.3f\n",
                        label, M, W, K, arms[i].name, cm, gbytes / (cm * 1e-6),
                        warm_one[i], gbytes / (warm_one[i] * 1e-6), warm_burst[i], gbytes / (warm_burst[i] * 1e-6),
                        median(cold[0]) / cm);
        }
        std::printf("BENCH_BEST %s best_narrow_wk=%d cold_us=%.2f speedup_vs_WK1=%.3f\n",
                    label, best_wk, best_us, median(cold[0]) / best_us);
        std::fflush(stdout);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_verify = true, do_bench = true;
    int rounds = 8;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--verify-only") do_bench = false;
            else if (a == "--bench-only") do_verify = false;
            else if (a == "--rounds" && i + 1 < argc) {
                char* end = nullptr;
                const char* val = argv[i + 1];
                errno = 0;
                const long v = std::strtol(val, &end, 10);
                if (end == val || *end || errno == ERANGE || v < 1 || v > 1000) throw std::runtime_error("invalid --rounds");
                rounds = int(v);
                ++i;
            } else {
                throw std::runtime_error("unknown argument: " + a);
            }
        }
        if (!do_verify && !do_bench) throw std::runtime_error("conflicting flags: --verify-only and --bench-only");
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("DEVICE %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::fflush(stdout);
        if (do_verify) verify(q);
        if (do_bench) {
            Buf<uint8_t> flush(q, kFlushBytes);
            bench(q, flush.p, rounds);
        }
        q.wait_and_throw();
        const bool ok = failures == 0 && (!do_verify || checks > 0);
        std::printf("GPU_MUSE_2AS_Q8P_NARROW %s checks=%llu failures=%llu\n", ok ? "PASS" : "FAIL",
                    (unsigned long long)checks, (unsigned long long)failures);
        return ok ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::printf("GPU_MUSE_2AS_Q8P_NARROW SYCL_EXCEPTION %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2AS_Q8P_NARROW EXCEPTION %s\n", e.what());
        return 2;
    }
}
#endif
