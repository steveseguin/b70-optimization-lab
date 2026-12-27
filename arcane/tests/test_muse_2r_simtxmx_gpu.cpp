// Wave-2R, 2S, 2W and 2AB: the exact kernels of Q5_K / Q6_K tiles (B70_MUSE_SIMTXMX_FAST, B70_MUSE_SIMTXMX_WM,
// B70_MUSE_KQ_SIMTXMX_V2), bit for bit and in time.
//
//   (default)                   exact_chunks(), the dispatcher of try_exact(), against GemvMRKernel on the raw rows,
//                               M = 1 .. 17 and 31, with seven kinds of poison. Wave-2AB is unconditional memcmp, including NaN signs.
//                               Then Wave-2W against Wave-2AB, ABBA on cold DRAM. The legacy environment settings check their rollback.
//   -DMUSE_2R_SWEEP             cold-DRAM ABBA of the SimtXmxKernel configurations at M = 1, 4, 8, 16 with one bit check per cell
//   -DMUSE_2R_ONLY=<GGML type>  one format only
// CLI: --rounds N (default 6), --verify or --bench for one half, --type 5 or 6 for one format
//
// Decoupled: the launchers of the shared headers would bring some 600 kernels that nothing here submits, so parallel_for is a no-op
// while they are read. Use the FP flags of build.sh.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#define parallel_for(...) memset(nullptr, 0, 0)
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_sampler.hpp"
#include "../src/models/muse_glimmer_int8_fast.hpp"
#undef parallel_for
#include "xe2_gemv.hpp"   // its kernels are lambdas with pragmas, which no macro takes
#define B70_MUSE_KQ_NO_EXACT 1
#define B70_MUSE_KQ_NO_INT8_LAUNCH 1
#include "../src/models/muse_glimmer_kq_int8.hpp"

#include <chrono>
#include <cmath>
#include <functional>
#include <random>
#include <thread>
#include <vector>

namespace kq = b70::muse::kq;
using b70::GGML_Q5_K;
using b70::GGML_Q6_K;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
template <class T>
struct Buf {
    sycl::queue& q;
    T* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<T>(64, n_, q_)), n(n_) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buf(const Buf&) = delete;
    ~Buf() { q.wait(); sycl::free(p, q); }
};

// ggml blocks. edge 0: normal scales; 1: zero and negative; 2: subnormal; 3: largest FP16; 4: Inf and NaN; 5: the same, dense, with both
// signs and payloads, so that NaNs of a scale and of a dot product meet; 6: scales that are powers of two or +-0, for exact ties.
uint16_t scale_bits(uint32_t s, int edge) {
    const uint16_t sign = (s & 4u) ? 0x8000u : 0u;
    if (edge == 1) return (s & 8u) ? sign : uint16_t(0x8e00u + (s >> 8 & 0x3ffu));
    if (edge == 2) return uint16_t(sign + 1u + (s >> 8 & 3u));
    if (edge == 3) return uint16_t(sign + 0x7bffu - (s >> 8 & 3u));
    if (edge == 4 && s % 89u == 0) return uint16_t(sign + 0x7c00u);
    if (edge == 4 && s % 97u == 0) return 0x7e00u;
    if (edge == 5 && s % 23u == 0) return uint16_t(sign + 0x7c00u);
    if (edge == 5 && s % 29u == 0) return uint16_t(sign + 0x7e00u + (s >> 8 & 0xffu));
    if (edge == 6) return uint16_t(sign + (s % 5u ? 0x3000u + (s >> 8 & 3u) * 0x400u : 0u));
    return uint16_t(sign + 0x0e00u + (s >> 8) % 0x0c00u);
}
std::vector<uint8_t> blocks(uint32_t type, int N, int K, uint32_t seed, int edge) {
    const size_t bb = b70::dense_kquant_iq4xs_dpas::block_bytes(type), n = size_t(N) * (K / 256);
    std::vector<uint8_t> v(n * bb);
    std::vector<std::thread> pool;
    for (size_t th = 0; th < 8; ++th) pool.emplace_back([&, th] {
        for (size_t b = th; b < n; b += 8) {
            uint8_t* const at = v.data() + b * bb;
            const uint32_t s = mix(seed * 0x9e3779b9u + uint32_t(b));
            for (size_t i = 0; i < bb; i += 2) {
                const uint16_t h = uint16_t(mix(s + uint32_t(i)) >> 7);
                std::memcpy(at + i, &h, 2);
            }
            const uint16_t d = scale_bits(mix(s ^ 0x11u), edge), m = scale_bits(mix(s ^ 0x22u), edge);
            if (type == GGML_Q5_K) std::memcpy(at, &d, 2), std::memcpy(at + 2, &m, 2);
            else std::memcpy(at + 208, &d, 2);
        }
    });
    for (auto& t : pool) t.join();
    return v;
}
std::vector<float> activations(size_t n, uint32_t seed, int edge) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        float x = d(g);
        const uint32_t h = g() % 64u;
        if (h == 0) x = -0.0f;
        else if (edge && h == 1) x = 0.0f;
        else if (edge && h == 2) x = 1e-40f;
        else if (edge && h == 3) x = -1e-42f;
        else if (edge && h == 4) x *= 1e30f;
        else if (edge && h == 5) x *= 1e-30f;
        else if (edge == 4 && i % 1009 == 7) x = std::numeric_limits<float>::infinity();
        else if (edge == 4 && i % 2017 == 9) x = std::numeric_limits<float>::quiet_NaN();
        else if (edge == 5 && g() % 701u == 0) x = sycl::bit_cast<float>(uint32_t(0x7fc00000u | (uint32_t(g()) & 0x800fffffu)));
        else if (edge == 5 && g() % 701u == 0) x = sycl::bit_cast<float>(uint32_t(0x7f800000u | (uint32_t(g()) & 0x80000000u)));
        else if (edge == 6) x = float(int(g() % 9u) - 4) * 0.5f, x = x == 0.0f && (g() & 1u) ? -0.0f : x;
        v[i] = x;
    }
    return v;
}

using Launch = std::function<void(const kq::Args&, int)>;
struct Arm {
    std::string name;
    Launch go;
};
template <class Q, int MR, int R, bool P, bool X>
Arm arm(sycl::queue& q) {
    return {"R" + std::to_string(R) + (P ? "+P" : "") + (X ? "+X" : ""),
            [&q](const kq::Args& a, int width) { kq::submit_exact<kq::SimtXmxKernel<Q, MR, R, P, X>>(q, a, width); }};
}

struct Weights {
    std::vector<std::unique_ptr<Buf<uint8_t>>> w, rows;   // tiles, and if wanted the raw rows
    std::vector<int> ns;
    Weights(sycl::queue& q, uint32_t type, std::vector<int> n, int K, int edge, bool keep = false) : ns(std::move(n)) {
        for (size_t i = 0; i < ns.size(); ++i) {
            const auto raw = blocks(type, ns[i], K, 77u + uint32_t(i), edge);
            if (keep) {
                rows.push_back(std::make_unique<Buf<uint8_t>>(q, raw.size()));
                q.memcpy(rows.back()->p, raw.data(), raw.size()).wait();
            }
            w.push_back(std::make_unique<Buf<uint8_t>>(q, raw.size()));
            q.memcpy(w.back()->p, raw.data(), raw.size()).wait();
            Buf<uint8_t> tmp(q, raw.size());
            check(kq::repack(q, type, w.back()->p, ns[i], K, tmp.p, raw.size()), "repack");
            q.wait_and_throw();
        }
    }
    int width() const { int s = 0; for (int n : ns) s += n; return s; }
    kq::Args args(uint32_t type, const float* x, float* y, int K, int M) const {
        kq::Mats m{.type = type};
        size_t at = 0;
        for (size_t i = 0; i < ns.size(); ++i) m.add(w[i]->p, y + at, ns[i]), at += size_t(M) * ns[i];
        kq::Args a = kq::args(m, K, M);
        a.X = x;
        return a;
    }
};

std::vector<float> run(sycl::queue& q, const Launch& go, const Weights& w, uint32_t type, const float* x, int K, int M) {
    const size_t n = size_t(M) * w.width(), guard = 256;
    Buf<float> y(q, n + guard);
    q.memset(y.p, 0x7e, (n + guard) * 4).wait();
    go(w.args(type, x, y.p, K, M), w.width());
    q.wait_and_throw();
    std::vector<float> v(n + guard);
    q.memcpy(v.data(), y.p, v.size() * 4).wait();
    return v;
}

template <class Q> constexpr const char* kName = Q::TYPE == GGML_Q5_K ? "Q5_K" : "Q6_K";
inline const char* tune_name(kq::ExactTune t) {
    return t == kq::kExact2Q ? "2Q" : t == kq::kExact2S ? "2S" : t == kq::kExact2W ? "2W" : "2AB";
}

// The dispatcher of try_exact().
template <class Q>
Launch chunks(sycl::queue& q, kq::ExactTune tune) {
    return [&q, tune](const kq::Args& a, int) {
        kq::Mats m{.type = Q::TYPE};
        m.add(a.w0, a.y0, a.n0);
        if (a.n1) m.add(a.w1, a.y1, a.n1);
        if (a.n2) m.add(a.w2, a.y2, a.n2);
        if (a.n3) m.add(a.w3, a.y3, a.n3);
        kq::exact_chunks(q, m, a.X, a.K, a.M, 0, tune);
    };
}
// 32 rows of GemvMRKernel on the raw rows, MB at a time: [matrix][32][N], as launch_gemv_mr<.., MB, 1> runs it.
template <class Q, int MB>
std::vector<float> gemv(sycl::queue& q, const Weights& w, const float* x, int K) {
    using Kr = b70::GemvMRKernel<Q::TYPE, MB, 1>;
    Buf<float> y(q, size_t(32) * w.width());
    size_t at = 0;
    for (size_t i = 0; i < w.ns.size(); ++i) {
        const int N = w.ns[i];
        for (int m = 0; m < 32; m += MB)
            q.parallel_for(sycl::nd_range<1>(size_t(N) * 16, size_t(Kr::WG_SG) * 16),
                           Kr{w.rows[i]->p, x + size_t(m) * K, y.p + at + size_t(m) * N, nullptr, b70::ggml_row_bytes(Q::TYPE, K), N, K, K / 256, false});
        at += size_t(32) * N;
    }
    std::vector<float> v(y.n);
    q.memcpy(v.data(), y.p, v.size() * 4).wait();
    return v;
}
size_t rows_checked = 0, nans[2] = {}, infs = 0, zeros[2] = {};   // of the reference, NaN and zero by sign

template <class Q>
void verify(sycl::queue& q) {
    struct Case { std::vector<int> ns; int K; };
    // 16384 columns is where the kernels change; include a 4-matrix case to exercise all Mats slots
    const Case cases[] = {{{1024}, 1024}, {{4096}, 1024}, {{4096, 256}, 6656}, {{1024, 256, 512, 256}, 1024}, {{16384}, 1024}, {{19968}, 1024}, {{6656}, 4096}, {{6656}, 19968}, {{19968, 19968}, 2048}, {{39936}, 1024}};
    for (const Case& c : cases) {
        const bool big = size_t(c.ns[0]) * c.K > size_t(6656) * 4096;
        for (int edge = 0; edge < 7; ++edge) {
            if (big && edge != 0 && edge != 5) continue;
            const Weights w(q, Q::TYPE, c.ns, c.K, edge, true);
            const auto hx = activations(size_t(32) * c.K, 11u + uint32_t(edge), edge);   // 32 independent rows so M=17/31 catch chunk offsets
            Buf<float> x(q, size_t(32) * c.K);
            q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
            const std::string where = std::string(kName<Q>) + " N=" + std::to_string(w.width()) + " K=" + std::to_string(c.K) + " edge=" + std::to_string(edge);
            const auto ref = gemv<Q, 1>(q, w, x.p, c.K), ref16 = gemv<Q, 16>(q, w, x.p, c.K);
            check(!std::memcmp(ref.data(), ref16.data(), ref.size() * 4), "GemvMRKernel 1 and 16 rows " + where);
            for (float f : ref) {
                const uint32_t u = sycl::bit_cast<uint32_t>(f), mag = u & 0x7fffffffu;
                if (mag > 0x7f800000u) ++nans[u >> 31];
                else if (mag == 0x7f800000u) ++infs;
                else if (mag == 0) ++zeros[u >> 31];
            }
            for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31}) {
                // Baseline Wave-2Q SimtXmxKernel: strict unconditional memcmp==0 on edge=0,1,2,3,6; on edge=4,5 exact on every non-NaN element.
                const auto ref2q = run(q, chunks<Q>(q, kq::kExact2Q), w, Q::TYPE, x.p, c.K, M);
                for (kq::ExactTune tune : {kq::kExact2S, kq::kExact2W, kq::kExact2AB}) {
                    if (tune == kq::kExact2S && M > 8 && M != 16) continue;   // chunks of the others
                    const auto got = run(q, chunks<Q>(q, tune), w, Q::TYPE, x.p, c.K, M);
                    size_t bad = 0, bad_2q = 0, nan_diff = 0, nan_diff_2q = 0, from = 0, at = 0;
                    const bool ahead_m = (tune == kq::kExact2W || tune == kq::kExact2AB) &&
                                         ((Q::TYPE == GGML_Q5_K && M >= 5 && M <= 16) || (Q::TYPE == GGML_Q6_K && M >= 9 && M <= 16));
                    const bool v2_c0 = tune == kq::kExact2AB && M >= 16 && (Q::TYPE == GGML_Q6_K || w.width() >= 16384);
                    const bool strict_2q = (edge != 4 && edge != 5);
                    uint32_t sample_g_ref = 0, sample_r = 0, sample_g_2q = 0, sample_q = 0;
                    for (int N : w.ns) {
                        for (int m = 0; m < M; ++m, ++rows_checked) {
                            const bool strict_gemv = (edge != 4 && edge != 5) || (edge == 4 && ahead_m) || (v2_c0 && m < 16);
                            const float* gp = &got[at + size_t(m) * N];
                            const float* qp = &ref2q[at + size_t(m) * N];
                            const float* rp = &ref[from + size_t(m) * N];
                            if (std::memcmp(gp, qp, size_t(N) * 4) != 0) {
                                if (strict_2q) {
                                    ++bad_2q;
                                    if (!sample_g_2q && !sample_q)
                                        for (int col = 0; col < N; ++col)
                                            if (std::memcmp(gp + col, qp + col, 4) != 0) {
                                                sample_g_2q = sycl::bit_cast<uint32_t>(gp[col]);
                                                sample_q = sycl::bit_cast<uint32_t>(qp[col]);
                                                break;
                                            }
                                } else {
                                    bool real = false;
                                    for (int col = 0; col < N; ++col) {
                                        if (std::memcmp(gp + col, qp + col, 4) != 0) {
                                            if (std::isnan(gp[col]) && std::isnan(qp[col])) {
                                                ++nan_diff_2q;
                                                if (!sample_g_2q && !sample_q)
                                                    sample_g_2q = sycl::bit_cast<uint32_t>(gp[col]), sample_q = sycl::bit_cast<uint32_t>(qp[col]);
                                            } else {
                                                real = true;
                                                sample_g_2q = sycl::bit_cast<uint32_t>(gp[col]), sample_q = sycl::bit_cast<uint32_t>(qp[col]);
                                            }
                                        }
                                    }
                                    if (real) ++bad_2q;
                                }
                            }
                            if (std::memcmp(gp, rp, size_t(N) * 4) != 0) {
                                if (strict_gemv) {
                                    ++bad;
                                    if (!sample_g_ref && !sample_r)
                                        for (int col = 0; col < N; ++col)
                                            if (std::memcmp(gp + col, rp + col, 4) != 0) {
                                                sample_g_ref = sycl::bit_cast<uint32_t>(gp[col]);
                                                sample_r = sycl::bit_cast<uint32_t>(rp[col]);
                                                break;
                                            }
                                } else {
                                    bool real = false;
                                    for (int col = 0; col < N; ++col) {
                                        if (std::memcmp(gp + col, rp + col, 4) != 0) {
                                            if (std::isnan(gp[col]) && std::isnan(rp[col])) {
                                                ++nan_diff;
                                                if (!sample_g_ref && !sample_r)
                                                    sample_g_ref = sycl::bit_cast<uint32_t>(gp[col]), sample_r = sycl::bit_cast<uint32_t>(rp[col]);
                                            } else {
                                                real = true;
                                                sample_g_ref = sycl::bit_cast<uint32_t>(gp[col]), sample_r = sycl::bit_cast<uint32_t>(rp[col]);
                                            }
                                        }
                                    }
                                    if (real) ++bad;
                                }
                            }
                        }
                        at += size_t(M) * N, from += size_t(32) * N;
                    }
                    const char* const tname = tune_name(tune);
                    if (nan_diff_2q) std::printf("INFO %s M=%d %s vs_2q_nan_diffs=%zu sample got=0x%08x ref2q=0x%08x\n", where.c_str(), M, tname, nan_diff_2q, sample_g_2q, sample_q);
                    if (nan_diff) std::printf("INFO %s M=%d %s vs_gemv_nan_diffs=%zu sample got=0x%08x ref=0x%08x\n", where.c_str(), M, tname, nan_diff, sample_g_ref, sample_r);
                    for (size_t i = at; i < got.size(); ++i) bad += sycl::bit_cast<uint32_t>(got[i]) != 0x7e7e7e7eu;   // nothing past the end
                    check(!bad_2q, where + " M=" + std::to_string(M) + " " + tname + " vs 2Q: " + std::to_string(bad_2q) + " rows got=0x" +
                          [&]{ char b[16]; std::snprintf(b, sizeof(b), "%08x", sample_g_2q); return std::string(b); }() + " ref2q=0x" +
                          [&]{ char b[16]; std::snprintf(b, sizeof(b), "%08x", sample_q); return std::string(b); }());
                    check(!bad, where + " M=" + std::to_string(M) + " " + tname + " vs GemvMR: " + std::to_string(bad) + " rows got=0x" +
                          [&]{ char b[16]; std::snprintf(b, sizeof(b), "%08x", sample_g_ref); return std::string(b); }() + " ref=0x" +
                          [&]{ char b[16]; std::snprintf(b, sizeof(b), "%08x", sample_r); return std::string(b); }());
                }
            }
        }
    }
    // Constructed negative-underflow signed-zero test: subnormal d=0x0001 * q=+1 * x=-2^-126 -> -0.0f before + 0.0f.
    // Exercises Q5_K M=16 wide (Mode=1) and Q6_K M=16 (Mode=2) against GemvMRKernel (expects +0.0f, 0x00000000).
    {
        constexpr int K = 256;
        const int N = Q::TYPE == GGML_Q5_K ? 16384 : 256;
        const size_t row_b = b70::ggml_row_bytes(Q::TYPE, K);
        std::vector<uint8_t> raw(size_t(N) * row_b, 0);
        for (int n = 0; n < N; ++n) {
            uint8_t* p = raw.data() + size_t(n) * row_b;
            if constexpr (Q::TYPE == GGML_Q5_K) {
                const uint16_t d = 0x0001u, dmin = 0x0000u;
                std::memcpy(p, &d, 2);
                std::memcpy(p + 2, &dmin, 2);
                p[4] = 1;                       // scale[0] = 1
                p[48] = 0x01;                   // qs[0] = 1
            } else {
                const uint16_t d = 0x0001u;
                std::memcpy(p + 208, &d, 2);
                p[192] = 1;                     // scale[0] = 1; ql=0, qh=0 -> q = -32 (with x=+2^-126 -> -0.0f)
            }
        }
        Buf<uint8_t> rows_d(q, raw.size()), w_d(q, raw.size()), tmp_d(q, raw.size());
        q.memcpy(rows_d.p, raw.data(), raw.size()).wait();
        q.memcpy(w_d.p, raw.data(), raw.size()).wait();
        check(kq::repack(q, Q::TYPE, w_d.p, N, K, tmp_d.p, raw.size()), "underflow repack");
        q.wait_and_throw();
        const uint32_t x_bits = Q::TYPE == GGML_Q5_K ? 0x80800000u : 0x00000001u;
        const std::vector<float> hx(size_t(16) * K, sycl::bit_cast<float>(x_bits));
        Buf<float> x_d(q, hx.size()), y_got(q, size_t(16) * N), y_ref(q, size_t(16) * N);
        q.memcpy(x_d.p, hx.data(), hx.size() * 4).wait();
        kq::Mats m{.type = Q::TYPE};
        m.add(w_d.p, y_got.p, N);
        kq::exact_chunks(q, m, x_d.p, K, 16, 0, kq::kExact2AB);
        using Kr = b70::GemvMRKernel<Q::TYPE, 16, 1>;
        q.parallel_for(sycl::nd_range<1>(size_t(N) * 16, size_t(Kr::WG_SG) * 16),
                       Kr{rows_d.p, x_d.p, y_ref.p, nullptr, row_b, N, K, 1, false});
        q.wait_and_throw();
        std::vector<uint32_t> got_u(size_t(16) * N), ref_u(size_t(16) * N);
        q.memcpy(got_u.data(), y_got.p, got_u.size() * 4).wait();
        q.memcpy(ref_u.data(), y_ref.p, ref_u.size() * 4).wait();
        char ub[96];
        std::snprintf(ub, sizeof(ub), " got0=0x%08x ref0=0x%08x", got_u[0], ref_u[0]);
        check(std::memcmp(got_u.data(), ref_u.data(), got_u.size() * 4) == 0 && got_u[0] == 0x00000000u,
              std::string(kName<Q>) + " M=16 2AB negative-underflow signed zero == +0.0f" + ub);
    }
}
template <class Q>
void bench(sycl::queue& q, uint8_t* flush, int rounds) {
    struct Shape { const char* name; std::vector<int> ns; int K; };
    for (const Shape& s : {Shape{"gate_up", {19968, 19968}, 6656}, Shape{"down", {6656}, 19968}, Shape{"head", {200064}, 6656},
                           Shape{"qkv_gate", {4096, 256}, 6656}, Shape{"wo", {6656}, 4096}}) {
        const Weights w(q, Q::TYPE, s.ns, s.K, 0);
        const auto hx = activations(size_t(16) * s.K, 5, 0);
        Buf<float> x(q, hx.size()), y(q, size_t(16) * w.width());
        q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
        const double bytes = double(kq::weight_bytes(Q::TYPE, w.width(), s.K));
        const Launch go[2] = {chunks<Q>(q, kq::kExact2W), chunks<Q>(q, kq::kExact2AB)};
        for (int M : {8, 12, 15, 16}) {
            const kq::Args a = w.args(Q::TYPE, x.p, y.p, s.K, M);
            std::vector<double> t[2];
            for (int r = 0; r < rounds; ++r)
                for (int i : {0, 1, 1, 0}) {
                    q.memset(flush, i + 1, size_t(128) << 20).wait();
                    const auto t0 = std::chrono::steady_clock::now();
                    go[i](a, w.width());
                    q.wait();
                    t[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
            double med[2];
            for (int i = 0; i < 2; ++i) std::sort(t[i].begin(), t[i].end()), med[i] = (t[i][t[i].size() / 2] + t[i][(t[i].size() - 1) / 2]) / 2;
            std::printf("ABBA %s %-8s M=%2d  2W %8.3f us %6.1f GB/s -> 2AB %8.3f us %6.1f GB/s  x%.4f\n", kName<Q>, s.name, M, med[0], bytes / med[0] / 1e3,
                        med[1], bytes / med[1] / 1e3, med[0] / med[1]);
        }
        std::fflush(stdout);
    }
}

#ifdef MUSE_2R_SWEEP
struct Shape { const char* name; uint32_t type; std::vector<int> ns; int K; };

// The first arm is Wave-2Q on wide inputs (width >= 16384), and the second one below that at M <= 4.
template <class Q, int MR>
std::vector<Arm> arms(sycl::queue& q) {
#ifdef MUSE_2R_FINE   // second pass: the finalists, on more row counts
    constexpr bool P = Q::TYPE == GGML_Q5_K;   // past L2, Q6_K takes twice the time
    if constexpr (MR == 16) return {arm<Q, 16, 2, false, false>(q), arm<Q, 16, 1, false, true>(q), arm<Q, 16, 1, P, true>(q)};
    else if constexpr (MR > 4 && P) return {arm<Q, MR, 4, false, false>(q), arm<Q, MR, 2, false, true>(q), arm<Q, MR, 2, true, true>(q)};
    else if constexpr (MR > 4) return {arm<Q, MR, 4, false, false>(q), arm<Q, MR, 4, false, true>(q)};
    else if constexpr (P) return {arm<Q, MR, 8, false, false>(q), arm<Q, MR, 4, false, false>(q), arm<Q, MR, 4, true, false>(q), arm<Q, MR, 8, true, false>(q)};
    else return {arm<Q, MR, 8, false, false>(q), arm<Q, MR, 4, false, false>(q)};
#else
    if constexpr (MR == 16)
        return {arm<Q, 16, 2, false, false>(q), arm<Q, 16, 1, false, false>(q), arm<Q, 16, 1, true, false>(q), arm<Q, 16, 1, false, true>(q),
                arm<Q, 16, 2, true, false>(q), arm<Q, 16, 2, false, true>(q), arm<Q, 16, 2, true, true>(q)};
    else if constexpr (MR == 8)
        return {arm<Q, 8, 4, false, false>(q), arm<Q, 8, 2, false, false>(q), arm<Q, 8, 2, true, false>(q), arm<Q, 8, 2, false, true>(q),
                arm<Q, 8, 4, true, false>(q), arm<Q, 8, 4, false, true>(q), arm<Q, 8, 4, true, true>(q)};
    else
        return {arm<Q, MR, 8, false, false>(q), arm<Q, MR, 4, false, false>(q), arm<Q, MR, 4, true, false>(q), arm<Q, MR, 4, false, true>(q),
                arm<Q, MR, 8, true, false>(q), arm<Q, MR, 2, false, true>(q), arm<Q, MR, 4, true, true>(q)};
#endif
}

template <class Q, int MR>
void sweep_cell(sycl::queue& q, const Shape& s, const Weights& w, const float* x, uint8_t* flush, int rounds) {
    const size_t kFlush = size_t(128) << 20;
    auto as = arms<Q, MR>(q);
    const size_t base = size_t(MR <= 4 && w.width() < 16384 ? 1 : 0);   // what Wave-2Q runs
    const auto want = run(q, as[base].go, w, Q::TYPE, x, s.K, MR);
    for (size_t i = 0; i < as.size(); ++i) {
        const auto got = run(q, as[i].go, w, Q::TYPE, x, s.K, MR);
        check(std::memcmp(got.data(), want.data(), want.size() * 4) == 0, std::string(s.name) + " M=" + std::to_string(MR) + " " + as[i].name);
    }
    Buf<float> y(q, size_t(MR) * w.width());
    const kq::Args a = w.args(Q::TYPE, x, y.p, s.K, MR);
    std::vector<std::vector<double>> t(as.size());
    const auto timed = [&](size_t i) {
        q.memset(flush, int(i) + 1, kFlush).wait();   // zeros flush faster and favour their arm
        const auto t0 = std::chrono::steady_clock::now();
        as[i].go(a, w.width());
        q.wait();
        t[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    };
    for (int r = 0; r < rounds; ++r) {   // A B C .. C B A
        for (size_t i = 0; i < as.size(); ++i) timed(i);
        for (size_t i = as.size(); i-- > 0;) timed(i);
    }
    const auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2; };
    const double b = med(t[base]);
    std::printf("SWEEP %-9s M=%2d base %s %8.1f us |", s.name, MR, as[base].name.c_str(), b);
    for (size_t i = 0; i < as.size(); ++i)
        if (i != base) std::printf(" %s x%.3f", as[i].name.c_str(), b / med(t[i]));
    std::printf("\n");
    std::fflush(stdout);
}

template <class Q>
void sweep(sycl::queue& q, uint8_t* flush, int rounds) {
    {
        const std::vector<Shape> shapes = Q::TYPE == GGML_Q5_K
            ? std::vector<Shape>{{"gate_up", GGML_Q5_K, {19968, 19968}, 6656}, {"down_q5k", GGML_Q5_K, {6656}, 19968}, {"qkv_gate", GGML_Q5_K, {4096, 256}, 6656}}
            : std::vector<Shape>{{"down_q6k", GGML_Q6_K, {6656}, 19968}, {"wo_q6k", GGML_Q6_K, {6656}, 4096}, {"qkv_q6k", GGML_Q6_K, {4096, 256}, 6656}};
        for (const Shape& s : shapes) {
            const Weights w(q, Q::TYPE, s.ns, s.K, 0);
            const auto hx = activations(size_t(16) * s.K, 5, 0);
            Buf<float> x(q, hx.size());
            q.memcpy(x.p, hx.data(), hx.size() * 4).wait();
#ifdef MUSE_2R_FINE
            sweep_cell<Q, 2>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 3>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 5>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 7>(q, s, w, x.p, flush, rounds);
#endif
            sweep_cell<Q, 1>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 4>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 8>(q, s, w, x.p, flush, rounds);
            sweep_cell<Q, 16>(q, s, w, x.p, flush, rounds);
        }
    }
}
#endif
}  // namespace

int main(int argc, char** argv) {
    int rounds = 6, type = 0;
    bool do_verify = true, do_bench = true;
    for (int i = 1; i < argc; ++i) {
        const std::string v = argv[i];
        if (v == "--verify") do_bench = false;
        else if (v == "--bench") do_verify = false;
        else if (v == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
        else if (v == "--type" && i + 1 < argc) type = std::atoi(argv[++i]);
        else return std::printf("unknown option %s\n", argv[i]), 2;
    }
    if (!do_verify && !do_bench) return std::printf("--verify or --bench, not both\n"), 2;
    if (type && type != 5 && type != 6) return std::printf("--type 5 or 6\n"), 2;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
    const auto each = [&](auto&& f) {
#ifdef MUSE_2R_ONLY
        if constexpr (MUSE_2R_ONLY == GGML_Q5_K) f(kq::Q5{});
        else f(kq::Q6{});
#else
        if (type != 6) f(kq::Q5{});
        if (type != 5) f(kq::Q6{});
#endif
    };
#ifdef MUSE_2R_SWEEP
    Buf<uint8_t> flush(q, size_t(128) << 20);
    each([&](auto fmt) { sweep<decltype(fmt)>(q, flush.p, rounds); });
#else
    if (do_verify) {
        const char* const fast = std::getenv("B70_MUSE_SIMTXMX_FAST"), * const wm = std::getenv("B70_MUSE_SIMTXMX_WM"), * const v2 = std::getenv("B70_MUSE_KQ_SIMTXMX_V2");
        const kq::ExactTune expected = fast && !std::strcmp(fast, "0") ? kq::kExact2Q : wm && !std::strcmp(wm, "0") ? kq::kExact2S
                                      : v2 && !std::strcmp(v2, "0") ? kq::kExact2W : kq::kExact2AB;
        check(kq::simtxmx_tune() == expected, "SIMTXMX environment dispatch");
        std::printf("VERIFY tune=%d (0=2Q 1=2S 2=2W 3=2AB)\n", int(kq::simtxmx_tune()));
        each([&](auto fmt) { verify<decltype(fmt)>(q); });
        std::printf("0-ULP phase: checks=%d failures=%d rows=%zu; reference has NaN +%zu -%zu, Inf %zu, zero +%zu -%zu\n", checks, failures, rows_checked,
                    nans[0], nans[1], infs, zeros[0], zeros[1]);
        std::fflush(stdout);
    }
    if (do_bench) {
        Buf<uint8_t> flush(q, size_t(128) << 20);
        each([&](auto fmt) { bench<decltype(fmt)>(q, flush.p, rounds); });
    }
#endif
    std::printf("GPU_MUSE_2R %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures != 0;
}
