// Muse Glimmer 1.5 on one B70, wave 1H:
//   merge   EsimdGqa16MergeGateQuantKernel (muse_glimmer_gqa16_decode.hpp) against GqaSplitKMergeKernel<128> + AttnGateQuantKernel, bit for bit
//   df2     EsimdDf2Attn (muse_glimmer_df2_fast.hpp) against FP64 and df2_attn::launch
//   wide    int8 kernels at 32 rows against 16. Measured only, nothing in the graph uses it yet
//
//   (no flag)    everything. The last line is GPU_MUSE_W1H PASS or FAIL.
//   --only NAME  merge, df2 or wide     --no-bench, --no-num     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --sweep      df2: every split count
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. Times are never a check. All data is
// synthetic, so the errors compare the kernels and are not the errors on model activations.
#include "muse_glimmer_df2_fast.hpp"
#include "muse_glimmer_gqa16_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mu = b70::muse;
namespace df = b70::muse::df2;
namespace da = b70::df2_attn;
namespace i8 = b70::muse::i8fast;
namespace vn = b70::q4k_muse_vnni;
using half = sycl::half;
using i8::Mode;

namespace {
int checks = 0, failures = 0;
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
constexpr size_t kFlush = size_t(128) << 20, kGuard = 4096;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
const float kScale = 1.0f / std::sqrt(128.0f);

struct Options {
    bool bench = true, num = true, sweep = false;
    int rounds = 5;
    std::string only;
    bool runs(const char* n) const { return only.empty() || only == n; }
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
std::vector<float> normals(size_t n, uint32_t seed, T f) {
    std::vector<float> v(n);
    float* const p = v.data();
    parallel(256, [=](size_t t) { for (size_t i = t * n / 256; i < (t + 1) * n / 256; ++i) p[i] = f(uint32_t(i), normal(mix(seed) + uint32_t(i))); });
    return v;
}
struct Arm {
    std::string name;
    std::function<void(int layer)> run;
};
// Median microseconds per arm for all layers together, in the order 1 2 .. n n .. 2 1, L2 flushed before each. The first round warms up.
std::vector<double> abba(sycl::queue& q, uint8_t* flush, const std::vector<Arm>& arms, int layers, int rounds) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < layers; ++l) arms[a].run(l);
            q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
        }
    std::vector<double> med;
    for (auto& v : t) {
        std::sort(v.begin(), v.end());
        med.push_back((v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2);
    }
    return med;
}
std::vector<double> bench(sycl::queue& q, uint8_t* flush, const std::string& cell, const std::vector<Arm>& arms, int layers, int rounds) {
    const auto us = abba(q, flush, arms, layers, rounds);
    size_t best = 0;
    for (size_t a = 0; a < arms.size(); ++a) {
        if (us[a] < us[best]) best = a;
        std::printf("ABBA %-26s %-22s %8.1f us/layer %8.3f ms/%dL  x%.3f\n", cell.c_str(), arms[a].name.c_str(), us[a] / layers, us[a] * 1e-3, layers, us[0] / us[a]);
    }
    std::printf("PICK %-26s %s\n", cell.c_str(), arms[best].name.c_str());
    std::fflush(stdout);
    return us;
}
void must(bool ok) { if (!ok) throw std::runtime_error("a launcher refused"); }

// ---- 1. merge + gate + quantizer ------------------------------------------------------------------------------------------
constexpr int kE = 4096, kMaxM = 16, kMaxSplits = 31;
void old_merge(sycl::queue& q, const float* po, const float* ms, float* attn, int M, int splits, const mu::GqaGateQuant& g) {
    constexpr int W = b70::detail::kGqaSplitkNsg * 16;
    q.parallel_for(sycl::nd_range<1>(size_t(M) * 32 * 16, W), b70::detail::GqaSplitKMergeKernel<128>{po, ms, attn, 32, splits});
    must(i8::try_attn_gate_quant(q, attn, g.gate, g.rec, g.cap, M, kE, g.mode));
}
void merge_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    constexpr size_t kParts = size_t(kMaxM) * 32 * kMaxSplits;
    constexpr int kCopies = 6;
    Buffer<float> po(q, kParts * 128), ms(q, kParts * 2), gate(q, size_t(kMaxM) * kE), attn(q, size_t(kMaxM) * kE);
    const size_t cap = i8::scratch_bytes(kMaxM, kE, Mode::p32);
    Buffer<uint8_t> rec(q, cap + kGuard);
    size_t bytes = 0, cases = 0, nans = 0;
    const char* const kinds[] = {"normal", "outliers", "special", "subnormal"};
    for (int kind = 0; o.num && kind < 4; ++kind) {
        const auto rare = [](uint32_t i, uint32_t salt, uint32_t one_in) { return mix(i * 7u + salt) % one_in == 0; };
        const auto odd = [](uint32_t i) {
            const float v[] = {kNan, kInf, -kInf, -0.0f, 1e-41f, -3e-39f, 3e38f, -1e30f};
            return v[mix(i + 991u) % 8];
        };
        po.put(normals(po.n, 3u + kind, [=](uint32_t i, float v) {
            if (kind == 1 && rare(i, 1, 300)) v *= 1e4f;
            if (kind == 2 && rare(i, 2, 20000)) return odd(i);
            if (kind == 3) return rare(i, 3, 4) ? -0.0f : v * (rare(i / 4096, 4, 2) ? 1e-39f : 1e-30f);
            return v;
        }));
        ms.put(normals(ms.n, 13u + kind, [=](uint32_t i, float v) {
            const bool empty = rare(i / 2, 5, 9);
            if (kind == 2 && rare(i, 6, 1500)) return odd(i);
            if (i & 1) return empty ? 0.0f : kind == 3 && rare(i, 7, 5) ? 1e-40f * std::abs(v) : std::abs(v) * 3.0f + 0.5f;
            return empty ? -1.0e38f * mu::kLn2 : v * (kind ? 40.0f : 4.0f);
        }));
        gate.put(normals(gate.n, 23u + kind, [=](uint32_t i, float v) {
            if (kind == 1 && rare(i, 8, 50)) return v * 60.0f;
            if (kind == 2 && rare(i, 9, 3000)) return odd(i);
            return kind == 3 && rare(i, 10, 3) ? v * 1e-39f : v * 2.0f;
        }));
        for (Mode mode : {Mode::p32, Mode::p256})
            for (int M = 2; M <= kMaxM; ++M)
                for (int splits : {2, 5, 8, 15, 31}) {
                    if (!i8::full_tiles(M)) continue;
                    const mu::GqaGateQuant g{gate.p, rec.p, cap, mode};
                    const size_t n = i8::scratch_bytes(M, kE, mode);
                    q.memset(rec.p, 0x11, rec.n);
                    q.memset(attn.p, 0x5a, attn.n * 4);
                    old_merge(q, po.p, ms.p, attn.p, M, splits, g);
                    const auto want = rec.get(rec.n);
                    const auto mid = attn.get(size_t(M) * kE);
                    q.memset(rec.p, 0xa5, rec.n);
                    q.memset(attn.p, 0x5a, attn.n * 4);
                    must(mu::try_gqa16_merge_gate_quant(q, po.p, ms.p, M, splits, g));
                    const auto got = rec.get(rec.n);
                    const std::string at = std::string("merge ") + kinds[kind] + " " + i8::mode_name(mode) + " M=" + std::to_string(M) + " splits=" + std::to_string(splits);
                    size_t diff = 0, first = n;
                    for (size_t i = 0; i < n; ++i)
                        if (got[i] != want[i]) ++diff, first = std::min(first, i);
                    uint32_t word[2]{};
                    if (diff) std::memcpy(&word[0], &want[first & ~size_t(3)], 4), std::memcpy(&word[1], &got[first & ~size_t(3)], 4);
                    char hex[96];
                    std::snprintf(hex, sizeof hex, " records: %zu bytes differ, at %zu of its record %08x not %08x", diff, first % (mode == Mode::p32 ? i8::kRec<Mode::p32> : i8::kRec<Mode::p256>), word[1], word[0]);
                    check(!diff, at + hex);
                    check(std::all_of(got.begin() + n, got.end(), [](uint8_t b) { return b == 0xa5; }), at + " writes past its records");
                    const size_t zero = size_t(std::count(want.begin(), want.begin() + n, uint8_t(0)));
                    check(kind == 3 || zero < n - n / 16, at + " wrote something");
                    for (float v : mid) nans += v != v;
                    bytes += n, ++cases;
                }
    }
    if (o.num) {
        std::printf("NUM  merge: %zu cases, %zu record bytes compared, %zu NaN in the attention outputs\n", cases, bytes, nans);
        // refusals
        const mu::GqaGateQuant g{gate.p, rec.p, cap, Mode::p32};
        const auto ok = [&](int M, int s, mu::GqaGateQuant x, const float* p = nullptr) { return mu::gqa16_merge_gate_quant_ok(p ? p : po.p, ms.p, M, s, x); };
        check(ok(16, 31, g) && ok(2, 2, g), "accepts");
        auto x = g;
        x.cap = cap - 1;
        check(!ok(16, 8, x), "refuses a small scratch");
        x = g, x.gate = gate.p + 1;
        check(!ok(8, 8, x) && !ok(8, 8, g, po.p + 8), "refuses odd pointers");
        x = g, x.rec = po.p;
        check(!ok(8, 8, x), "refuses overlap");
        check(!ok(1, 8, g) && !ok(17, 8, g) && !ok(8, 1, g) && !ok(8, 33, g) && !ok(8, 8, {}), "refuses shapes");
    }
    // Behind the attention itself, as the graph calls it.
    constexpr int kPos = 2048, kRows = kPos + kMaxM;
    std::vector<std::unique_ptr<Buffer<half>>> k, v;
    Buffer<float> x(q, size_t(kMaxM) * kE);
    x.put(normals(x.n, 41, [](uint32_t, float f) { return f; }));
    for (int l = 0; l < kCopies; ++l)
        for (auto* c : {&k, &v}) {
            const auto f = normals(size_t(kRows) * 256, 50u + uint32_t(l) * 2 + (c == &v), [](uint32_t, float f) { return f; });
            c->push_back(std::make_unique<Buffer<half>>(q, f.size()));
            c->back()->put(std::vector<half>(f.begin(), f.end()));
        }
    gate.put(normals(gate.n, 23u, [](uint32_t, float f) { return 2.0f * f; }));
    const auto attend = [&](int l, int M, int pos, Mode mode, bool fuse) {
        const mu::GqaGateQuant g{gate.p, rec.p, cap, mode};
        bool merged = false;
        must(mu::try_launch_muse_gqa16_xmx(q, splitk_ws, x.p, k[l]->p, v[l]->p, attn.p, M, pos, 32, 2, 128, kScale, 2048, nullptr, fuse ? g : mu::GqaGateQuant{}, &merged));
        must(merged == fuse);
        if (!fuse) must(i8::try_attn_gate_quant(q, attn.p, gate.p, rec.p, cap, M, kE, mode));
    };
    if (o.num)
        for (Mode mode : {Mode::p32, Mode::p256})
            for (int M : {2, 3, 7, 8, 9, 16})
                for (int pos : {40, 316, 2048}) {
                    const size_t n = i8::scratch_bytes(M, kE, mode);
                    q.memset(rec.p, 0x11, rec.n);
                    attend(0, M, pos, mode, false);
                    const auto want = rec.get(n);
                    q.memset(rec.p, 0xa5, rec.n);
                    q.memset(attn.p, 0x5a, attn.n * 4);
                    attend(0, M, pos, mode, true);
                    check(rec.get(n) == want, "attention + merge " + std::string(i8::mode_name(mode)) + " M=" + std::to_string(M) + " pos=" + std::to_string(pos));
                    const auto a = attn.get(size_t(M) * kE);
                    check(std::all_of(a.begin(), a.end(), [](float f) { return sycl::bit_cast<uint32_t>(f) == 0x5a5a5a5au; }), "the fused launch leaves attn alone");
                }
    if (!o.bench) return;
    po.put(normals(po.n, 3u, [](uint32_t, float v) { return v; }));
    gate.put(normals(gate.n, 23u, [](uint32_t, float v) { return v; }));
    std::vector<std::unique_ptr<Buffer<float>>> cold;
    for (int l = 0; l < kCopies; ++l) {
        cold.push_back(std::make_unique<Buffer<float>>(q, size_t(16) * 32 * 16 * 130));
        q.memcpy(cold.back()->p, po.p, cold.back()->n * 4);
    }
    ms.put(normals(ms.n, 13u, [](uint32_t i, float f) { return i & 1 ? std::abs(f) * 3.0f + 0.5f : f * 4.0f; }));
    for (int l = 0; l < kCopies; ++l) q.memcpy(cold[l]->p + size_t(16) * 32 * 16 * 128, ms.p, size_t(16) * 32 * 16 * 8);
    q.wait_and_throw();
    for (Mode mode : {Mode::p32, Mode::p256})
        for (int M : {3, 16}) {
            const mu::GqaGateQuant g{gate.p, rec.p, cap, mode};
            const std::string at = std::string(i8::mode_name(mode)) + " M=" + std::to_string(M);
            for (int splits : {6, 16}) {
                const auto part = [&](int l) { return cold[l]->p + size_t(16) * 32 * 16 * 128; };
                bench(q, flush, "merge " + at + " splits=" + std::to_string(splits),
                      {{"merge, gate+quant", [&](int l) { old_merge(q, cold[l]->p, part(l), attn.p, M, splits, g); }},
                       {"fused", [&](int l) { must(mu::try_gqa16_merge_gate_quant(q, cold[l]->p, part(l), M, splits, g)); }}}, kCopies, o.rounds);
            }
            for (int pos : {316, 2048})
                bench(q, flush, "attn+merge " + at + " @" + std::to_string(pos),
                      {{"3 launches", [&](int l) { attend(l, M, pos, mode, false); }}, {"2 launches", [&](int l) { attend(l, M, pos, mode, true); }}}, kCopies, o.rounds);
        }
}

// ---- 2. attention of DFlash-2 -----------------------------------------------------------------------------------------------
constexpr size_t kPartials = size_t(df::heads) * df::max_rows * df::chunks;
struct Df2Rig {
    sycl::queue& q;
    Buffer<float> x, kb, vb, out, pO, pM, pL;
    std::vector<std::unique_ptr<Buffer<half>>> k, v;
    explicit Df2Rig(sycl::queue& q)
        : q(q), x(q, 16 * df::q_dim), kb(q, 16 * df::kv_dim), vb(q, 16 * df::kv_dim), out(q, 16 * df::q_dim + 1024), pO(q, kPartials * 128), pM(q, kPartials), pL(q, kPartials) {
        for (int l = 0; l < df::layers; ++l) {
            k.push_back(std::make_unique<Buffer<half>>(q, size_t(df::ring) * df::kv_dim));
            v.push_back(std::make_unique<Buffer<half>>(q, size_t(df::ring) * df::kv_dim));
        }
    }
    da::Geom geom(int l, int pos, int lo, int n) {
        da::Geom g{};
        g.q = x.p, g.q_ld = df::q_dim, g.kb = kb.p, g.vb = vb.p, g.kv_ld = df::kv_dim, g.K = k[l]->p, g.V = v[l]->p, g.kd = df::kv_dim, g.km = df::ring - 1;
        g.P0 = pos, g.win = df::window, g.lo = lo, g.nctx = pos - lo, g.nk = g.nctx + n, g.nr = 64, g.nch_ld = df::chunks, g.scale = kScale;
        g.pO = pO.p, g.pM = pM.p, g.pL = pL.p, g.out = out.p, g.out_ld = df::q_dim;
        return g;
    }
    void old_way(const da::Geom& g, int n) { da::launch<4, false>(q, g, da::plan_for(g.nk, df::chunks), 8, n * 4); }
};
double rel(const std::vector<float>& got, const std::vector<double>& want, size_t from = 0) {
    double num = 0, den = 0;
    for (size_t i = from; i < want.size(); ++i) {
        if (!std::isfinite(got[i])) return INFINITY;
        num += (got[i] - want[i]) * (got[i] - want[i]), den += want[i] * want[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}
void df2_numerics(Df2Rig& r) {
    auto& q = r.q;
    // kind 0 flat, 1 outliers, 2 tail beyond FP16, 3 an Inf that only slot 0 sees
    for (int kind = 0; kind < 4; ++kind) {
        const auto data = [&](uint32_t seed, size_t n, bool value) {
            return normals(n, seed, [=](uint32_t i, float f) {
                if (kind != 1) return f;
                if (!value) return (i % 128 == 17 || i % 128 == 90) ? f * 12.0f : f;
                if (mix(i + 77u) % 200 == 0) f *= 400.0f;
                return mix(i / 128 + 5u) % 64 == 0 ? f * 50.0f : f;
            });
        };
        const auto kr = data(61, size_t(df::ring) * df::kv_dim, false), vr = data(62, size_t(df::ring) * df::kv_dim, true);
        const auto kb = data(63, 16 * df::kv_dim, false);
        auto vb = data(64, 16 * df::kv_dim, true);
        if (kind == 2) for (size_t i = 0; i < vb.size(); ++i) if (mix(uint32_t(i)) % 500 == 0) vb[i] *= 1e6f;
        r.kb.put(kb), r.vb.put(vb);
        double worst = 0, worst_old = 0;
        std::string where;
        size_t cases = 0;
        const std::vector<int> positions = kind == 3 ? std::vector<int>{2048, 4095, 4100, 8191} : std::vector<int>{0, 1, 15, 16, 316, 2048, 4080, 4095, 4096, 8191};
        for (int pos : positions)
            for (int fresh = 0; fresh < (kind == 3 ? 1 : 3); ++fresh) {   // a history that began later: valid_from
                const int full = std::max(0, pos - df::window + 1);
                const int lo = fresh == 0 ? full : fresh == 1 ? std::max(full, pos - 37) : pos;
                if (fresh && lo == full) continue;
                std::vector<half> k(kr.begin(), kr.end()), v(vr.begin(), vr.end());
                if (kind == 3) v[size_t(lo & (df::ring - 1)) * df::kv_dim + 5] = half(kInf);
                std::vector<char> live(df::ring);
                for (int p = lo; p < pos; ++p) live[p & (df::ring - 1)] = 1;
                auto kp = k, vp = v;   // no key outside [lo, pos) may matter
                for (size_t i = 0; i < k.size(); ++i)
                    if (!live[i / df::kv_dim]) kp[i] = half(kNan), vp[i] = half(i & 1 ? kInf : kNan);
                r.k[0]->put(kp), r.v[0]->put(vp);
                for (int n = 2; n <= 16; ++n) {
                    if (fresh && n != 2 && n != 9 && n != 16) continue;
                    const int nctx = pos - lo, nk = nctx + n;
                    const auto key = [&](int j, int kvh, int d, bool val) -> double {
                        if (j >= nctx) return (val ? vb : kb)[size_t(j - nctx) * df::kv_dim + kvh * 128 + d];
                        return double(float((val ? v : k)[size_t((lo + j) & (df::ring - 1)) * df::kv_dim + kvh * 128 + d]));
                    };
                    std::vector<float> x(size_t(n) * df::q_dim);
                    std::vector<double> want(x.size());
                    parallel(size_t(n) * 32, [&](size_t i) {
                        const int s = int(i / 32), kvh = int(i % 32) / 4;
                        const uint32_t id = mix(uint32_t(i) * 977u + uint32_t(pos) * 31u + 5u);
                        const float pull = (id % 4 == 0 ? 0.4f : id % 4 == 1 ? 1.5f : 0.0f) * (kind == 1 ? 0.1f : 1.0f);
                        const int first = std::max(0, pos + s - df::window + 1 - lo), t = first + int(mix(id) % uint32_t(nk - first));
                        for (int d = 0; d < 128; ++d) {
                            x[i * 128 + d] = normal(id + uint32_t(d) * 0x9e3779b9u) + pull * float(key(t, kvh, d, false));
                            if (kind == 1 && d == 17) x[i * 128 + d] *= 4.0f;
                        }
                        std::vector<double> dot(nk, -INFINITY);
                        double top = -INFINITY, sum = 0;
                        for (int j = first; j < nk; ++j) {
                            double a = 0;
                            for (int d = 0; d < 128; ++d) a += double(x[i * 128 + d]) * key(j, kvh, d, false);
                            top = std::max(top, dot[j] = a * double(kScale));
                        }
                        for (int j = first; j < nk; ++j) {
                            const double p = std::exp(dot[j] - top);
                            sum += p;
                            for (int d = 0; d < 128; ++d) want[i * 128 + d] += p * key(j, kvh, d, true);
                        }
                        for (int d = 0; d < 128; ++d) want[i * 128 + d] /= sum;
                    });
                    r.x.put(x);
                    const auto g = r.geom(0, pos, lo, n);
                    const std::string at = "df2 kind=" + std::to_string(kind) + " pos=" + std::to_string(pos) + " lo=" + std::to_string(lo) + " n=" + std::to_string(n);
                    const size_t from = kind == 3 ? size_t(df::q_dim) : 0;   // slot 0 is Inf there
                    const auto run = [&](const auto& launch) {
                        q.memset(r.out.p, 0x5a, r.out.n * 4);
                        launch();
                        auto got = r.out.get(x.size() + 1024);
                        check(std::all_of(got.begin() + x.size(), got.end(), [](float f) { return sycl::bit_cast<uint32_t>(f) == 0x5a5a5a5au; }), at + " writes past its output");
                        got.resize(x.size());
                        return got;
                    };
                    for (int splits : {0, 2, 5, 32}) {
                        if (splits && (!nctx || n % 7 != 2 || splits > (nctx ? (pos - (lo & ~15) + 15) / 16 : 0) + 1)) continue;
                        const double e = rel(run([&] { must(df::try_df2_attn_xmx(q, g, kPartials, 8, n, splits)); }), want, from);
                        check(e <= (kind == 1 || kind == 2 ? 2e-3 : 3e-4), at + " splits=" + std::to_string(splits) + " relL2 " + std::to_string(e));
                        if (e > worst) worst = e, where = at;
                        ++cases;
                    }
                    if (kind != 3) worst_old = std::max(worst_old, rel(run([&] { r.old_way(g, n); }), want));
                }
            }
        std::printf("NUM  df2 kind %d (%s): %zu cases, worst relL2 against FP64 %.2e (%s); df2_attn::launch %.2e\n", kind,
                    kind == 0 ? "normal" : kind == 1 ? "outliers" : kind == 2 ? "tail V beyond FP16" : "Inf seen by slot 0 only", cases, worst, where.c_str(), worst_old);
        std::fflush(stdout);
    }
    // Exceptional tail values: (1) finite V > 65504 + unrelated 1.0f + Inf lane must not flush 1.0f or overflow;
    // (2) finite Q/K > 131008 (200k vs 300k) must preserve ordering; (3) EsimdDf2Merge propagates NaN partition mass.
    {
        const int n = 4;
        std::vector<float> kb(size_t(n) * df::kv_dim, 0.0f), vb(size_t(n) * df::kv_dim, 0.0f), x(size_t(n) * df::q_dim, 0.0f);
        // Key 0 has Q·K = 0.001*200000, key 1 has Q·K = 0.001*300000 (would tie at 65504+65504 in 2-half saturation)
        x[0] = 0.001f;
        kb[0] = 200000.0f;
        kb[size_t(df::kv_dim)] = 300000.0f;
        // Tail V: key 0 dim 0 = 1e12f, key 1 dim 1 = 1.0f, key 2 dim 2 = Inf (key 2 gets ~0 weight on slot 0)
        vb[0] = 1e12f;
        vb[size_t(df::kv_dim) + 1] = 1.0f;
        vb[size_t(2) * df::kv_dim + 2] = kInf;
        // Keep keys 0 & 1 finite and key 2 huge negative dot
        kb[size_t(2) * df::kv_dim] = -1e7f;
        r.kb.put(kb), r.vb.put(vb), r.x.put(x);
        const auto g = r.geom(0, 0, 0, n);
        q.memset(r.out.p, 0, r.out.n * 4);
        must(df::try_df2_attn_xmx(q, g, kPartials, 8, n, 1));
        const auto got = r.out.get(size_t(n) * df::q_dim);
        // Key 1 (300k) strictly dominates key 0 (200k): dim 1 must stay ~1.0f (not flushed to 0 by 1e12f or Inf!)
        check(std::isfinite(got[1]) && got[1] > 0.99f && got[1] <= 1.01f, "df2 tail large Q/K ordering and V>65504+Inf preservation");
        check(std::isfinite(got[0]) && got[0] > 0.0f, "df2 tail V=1e12f stays finite");

        // NaN mass propagation in EsimdDf2Merge
        const int splits = 2;
        const size_t parts = size_t(n) * df::heads * splits;
        std::vector<float> po(parts * 128, 1.0f), pm(parts, 0.0f), pl(parts, 1.0f);
        pl[1] = kNan;  // split 1 of slot 0 head 0 has NaN mass
        r.pO.put(po), r.pM.put(pm), r.pL.put(pl);
        q.memset(r.out.p, 0, r.out.n * 4);
        df::Df2AttnArgs ma{};
        ma.out = r.pO.p, ma.top = r.pM.p, ma.sum = r.pL.p, ma.n = n, ma.splits = splits;
        q.parallel_for(sycl::nd_range<2>({size_t(df::heads / mu::kMergeHeads), size_t(n)}, {1, 1}),
                       df::EsimdDf2Merge{{}, {ma.out, ma.top, ma.sum, splits, 1}, r.out.p, n}).wait_and_throw();
        const auto mg = r.out.get(size_t(n) * df::q_dim);
        check(std::isnan(mg[0]) && !std::isnan(mg[128]), "df2 merge propagates NaN partition mass without tainting neighbor head");
    }
    // refusals
    const auto g = r.geom(0, 2048, 1, 16);
    df::Df2AttnArgs a;
    const auto ok = [&](da::Geom g, int hkv = 8, int n = 16, size_t partials = kPartials) { return df::df2_xmx_prepare(a, g, partials, hkv, n); };
    check(ok(g), "df2 accepts the drafter's shape");
    check(!ok(g, 4) && !ok(g, 8, 17) && !ok(g, 8, 1) && !ok(g, 8, 0) && !ok(g, 8, 16, 100), "df2 refuses shapes");
    auto b = g; b.q = g.q + 4; check(!ok(b), "df2 refuses odd pointers");
    b = g; b.lo = 0; b.nctx = 2048; b.nk = 2064; check(!ok(b), "df2 refuses a history longer than the window");
    b = g; b.km = 2047; check(!ok(b), "df2 refuses another ring");
    b = g; b.out = g.pO; check(!ok(b), "df2 refuses overlap");
}
void df2_bench(Df2Rig& r, uint8_t* flush, const Options& o) {
    for (int l = 0; l < df::layers; ++l)
        for (int j = 0; j < 2; ++j) {
            const auto f = normals(size_t(df::ring) * df::kv_dim, 70u + uint32_t(2 * l + j), [](uint32_t, float f) { return f; });
            (j ? r.v : r.k)[l]->put(std::vector<half>(f.begin(), f.end()));
        }
    const auto id = [](uint32_t, float f) { return f; };
    r.x.put(normals(r.x.n, 81, id)), r.kb.put(normals(r.kb.n, 82, id)), r.vb.put(normals(r.vb.n, 83, id));
    for (int pos : {316, 2048})
        for (int n : {3, 16}) {
            const int lo = std::max(0, pos - df::window + 1), tiles = (pos + 15) / 16 + 1;
            std::vector<Arm> arms{{"df2_attn::launch", [&](int l) { r.old_way(r.geom(l, pos, lo, n), n); }},
                                  {"graph splits=" + std::to_string(df::df2_xmx_splits(tiles - 1)), [&](int l) { must(df::try_df2_attn_xmx(r.q, r.geom(l, pos, lo, n), kPartials, 8, n)); }}};
            if (o.sweep)
                for (int s : {4, 6, 9, 12, 16, 21, 24, 32})
                    if (s <= tiles) arms.push_back({"splits=" + std::to_string(s), [&, s](int l) { must(df::try_df2_attn_xmx(r.q, r.geom(l, pos, lo, n), kPartials, 8, n, s)); }});
            bench(r.q, flush, "df2 pos=" + std::to_string(pos) + " n=" + std::to_string(n), arms, df::layers, o.rounds);
        }
}

// ---- 3. 32 rows against 16 ----------------------------------------------------------------------------------------------------
struct Wide {
    const char* name;
    int N, K, layers;
    bool gate_up;
};
template <Mode MO>
void wide_tests(sycl::queue& q, const Options& o, uint8_t* flush, const uint8_t* pool, size_t pool_bytes) {
    const Wide cases[] = {{"qkv_gate", 4608, 6656, 8, false}, {"wo", 6656, 4096, 8, false}, {"down", 6656, 19968, 6, false}, {"head", 202048, 6656, 1, false}, {"gate_up", 19968, 6656, 3, true}};
    for (const Wide& c : cases) {
        Buffer<float> x(q, size_t(32) * c.K), y(q, size_t(32) * c.N);
        Buffer<uint8_t> rec16(q, i8::scratch_bytes(16, c.K, MO)), rec32(q, i8::scratch_bytes(32, c.K, MO));
        x.put(normals(x.n, 91, [](uint32_t i, float f) { return i % 2411 == 77 ? f * 40.0f : f; }));
        must(i8::try_quant_act(q, x.p, rec16.p, rec16.n, 16, c.K, MO) && i8::try_quant_act(q, x.p, rec32.p, rec32.n, 32, c.K, MO));
        const size_t w = vn::packed_bytes(c.N, c.K);
        must(w * size_t(c.layers) * (c.gate_up ? 2 : 1) <= pool_bytes);
        const auto args = [&](int M, int l) {
            i8::Args a{};
            a.w0 = pool + size_t(l) * w, a.y0 = y.p, a.n0 = c.N;
            if (c.gate_up) a.w1 = pool + size_t(c.layers + l) * w;
            a.rec = M == 16 ? rec16.p : rec32.p, a.K = c.K, a.M = M, a.mtiles = M / 8;
            return a;
        };
        // The split of the graph at 16 rows.
        const int ks = c.gate_up ? 6 : std::string(c.name) == "down" ? 3 : i8::select_ks(c.N, c.K);
        const auto narrow = [&](int l) {
            if (c.gate_up) return i8::submit<i8::SplitKernel<MO, 2, 6, true>>(q, args(16, l));
            if (ks == 4) return i8::submit<i8::SplitKernel<MO, 2, 4, false>>(q, args(16, l));
            if (ks == 3) return i8::submit<i8::SplitKernel<MO, 2, 3, false>>(q, args(16, l));
            must(ks == 1);
            i8::submit<i8::SplitKernel<MO, 2, 1, false>>(q, args(16, l));
        };
        std::vector<Arm> arms{{"M=16 split ks" + std::to_string(ks), narrow}};
        if (c.gate_up) {
            arms.push_back({MO == Mode::p256 ? "M=32 team 128" : "M=32 team 64",
                            [&](int l) { i8::submit<i8::TeamKernel<MO, MO == Mode::p256 ? 128 : 64, true>>(q, args(32, l)); }});
        } else {
            for (int s : {1, 2, 3, 4, 6, 8}) {
                if (c.N > 100000 && s > 2) continue;
                arms.push_back({"M=32 split ks" + std::to_string(s) + (s == ks ? " (same)" : ""), [&, s](int l) { i8::submit_split<MO, 4, false>(q, args(32, l), s); }});
            }
        }
        const std::string at = std::string("wide ") + c.name + " " + i8::mode_name(MO);
        if (o.num) {
            narrow(0);
            const auto want = y.get(size_t(16) * c.N);
            const std::vector<double> ref(want.begin(), want.end());
            for (size_t i = 1; i < arms.size(); ++i) {
                q.memset(y.p, 0x5a, y.n * 4);
                arms[i].run(0);
                const auto got = y.get(size_t(16) * c.N);
                const bool same = std::memcmp(got.data(), want.data(), want.size() * 4) == 0, twin = arms[i].name.ends_with("(same)");
                const double e = rel(got, ref);
                const bool team_vs_split_p32 = c.gate_up && MO == Mode::p32;
                // TeamKernel<p32> uses EXACT=false deferred-bias cancellation while SplitKernel<p32> uses EXACT=true;
                // both Carbon Pro and Codex Astra 6.3 independently reproduced relL2 ~1.93e-3-2.10e-3 under 40x outliers.
                const double tol = team_vs_split_p32 ? 5e-3 : 5e-4;
                check(twin ? same : e < tol, at + " " + arms[i].name + " rows 0 .. 15, relL2 " + std::to_string(e));
                if (twin || c.gate_up) std::printf("NUM  %s %s: rows 0 .. 15 %s, relL2 %.1e\n", at.c_str(), arms[i].name.c_str(), same ? "0-ULP" : "other bits", e);
            }
        }
        if (!o.bench) continue;
        const auto us = bench(q, flush, at, arms, c.layers, o.rounds);
        size_t best = 1, twin = 1;
        for (size_t i = 1; i < us.size(); ++i) {
            if (us[i] < us[best]) best = i;
            if (arms[i].name.ends_with("(same)")) twin = i;
        }
        std::printf("WIDE %-9s %-5s M=16 %8.1f us | M=32 %8.1f us ratio %.3f | best %s %8.1f us ratio %.3f\n", c.name, i8::mode_name(MO), us[0] / c.layers,
                    us[twin] / c.layers, us[twin] / us[0], arms[best].name.c_str(), us[best] / c.layers, us[best] / us[0]);
        std::fflush(stdout);
    }
}
void wide_tests(sycl::queue& q, const Options& o, uint8_t* flush) {
    // One pool of random tiles, every matrix a range of it.
    const size_t bytes = vn::packed_bytes(202048, 6656);
    std::vector<uint8_t> tiles(bytes);
    uint8_t* const t0 = tiles.data();
    parallel(bytes / vn::kTileBytes, [=](size_t t) {   // d, neg_min, then codes
        float h[32];
        const uint32_t s = mix(0x9e3779b9u + uint32_t(t));
        for (uint32_t i = 0; i < 16; ++i) h[i] = 1e-3f * (1.0f + uniform01(s + i)), h[16 + i] = -7.5f * h[i];
        std::memcpy(t0 + t * vn::kTileBytes, h, sizeof h);
        for (size_t i = 128; i < size_t(vn::kTileBytes); i += 4) {
            const uint32_t v = mix(s + uint32_t(i));
            std::memcpy(t0 + t * vn::kTileBytes + i, &v, 4);
        }
    });
    Buffer<uint8_t> pool(q, bytes);
    pool.put(tiles);
    wide_tests<Mode::p256>(q, o, flush, pool.p, bytes);
    wide_tests<Mode::p32>(q, o, flush, pool.p, bytes);
}

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    Buffer<uint8_t> flush(q, kFlush);
    int stages = 0;
    const auto stage = [&](const char* what, const auto& run) {
        if (!o.runs(what)) return;
        ++stages;
        const auto start = std::chrono::steady_clock::now();
        run();
        std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
        std::fflush(stdout);
    };
    stage("merge", [&] { merge_tests(q, o, flush.p); });
    stage("df2", [&] {
        Df2Rig r(q);
        if (o.num) df2_numerics(r);
        if (o.bench) df2_bench(r, flush.p, o);
    });
    stage("wide", [&] { wide_tests(q, o, flush.p); });
    check(stages > 0, "at least one stage executed");
}
} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--no-num") o.num = false;
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) o.rounds = std::clamp(std::atoi(argv[++i]), 1, 1000);
        else {
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        device_tests(o);
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    const bool partial = !o.only.empty() || !o.bench || !o.num;
    std::printf("GPU_MUSE_W1H%s %s checks=%d failures=%d\n", partial ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
