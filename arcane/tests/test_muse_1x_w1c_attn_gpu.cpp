// Muse Glimmer 1.5 on one B70, wave 1C: prompt attention (src/models/muse_glimmer_fa2_128.hpp) and decode / verification
// attention (src/models/muse_glimmer_gqa16_decode.hpp).
//
//   (no flag)    host checks, numerics on the first GPU, then the ABBA times. The last line is GPU_MUSE_W1C PASS or FAIL.
//   --host       host checks only: refusals, split counts and a scalar model of FA2. Opens no device.
//   --cpu        host checks, then the bit comparison of the decode kernels on an OpenCL CPU device. It checks their logic,
//                not the code IGC makes of them. The ESIMD and XMX kernels cannot run there.
//   --no-bench   numerics only          --rounds N   ABBA rounds per cell (default 3: six times per arm)
//   --only NAME  fa2 or gqa16           --sweep      decode times for fixed split counts too
//
// Compile with the flags of scripts/build.sh. The bit comparison means nothing with others:
//   icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//
// K and V are random with NaN in every row that no query may see, so a read outside the window reaches the output.
#include "muse_glimmer_fa2_128.hpp"
#include "muse_glimmer_gqa16_decode.hpp"
#include "kernel_plan_config.hpp"
#include "xe2_gqa_fa_xmx_ext.hpp"

#include <algorithm>
#include <charconv>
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
using half = sycl::half;
using mu::Schedule;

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
    const int threads = std::clamp(int(std::thread::hardware_concurrency()), 1, 32);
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

constexpr int kHd = 128, kRows = 4480, kMaxKv = 2, kLayers = 52;
const float kScale = 1.0f / std::sqrt(float(kHd));

// [row, K/V head, 128]. One K/V head reads the same values as [2 * kRows, 1, 128].
struct Cache {
    std::vector<half> k, v, ksc, vsc;   // FP16, and the scales of Q8_0 per 32 values
    std::vector<int8_t> kq, vq;
    std::vector<double> kd, vd, kqd, vqd;   // what the kernels should read, in FP64
    Cache() {
        const size_t n = size_t(kRows) * kMaxKv * kHd;
        for (auto* p : {&k, &v}) p->resize(n);
        for (auto* p : {&kq, &vq}) p->resize(n);
        for (auto* p : {&ksc, &vsc}) p->resize(n / 32);
        for (auto* p : {&kd, &vd, &kqd, &vqd}) p->resize(n);
        parallel(kRows * kMaxKv, [this](int row) {
            for (int b = 0; b < 4; ++b) {
                ksc[size_t(row) * 4 + b] = half(0.015f + 0.02f * uniform01(uint32_t(row * 8 + b)));
                vsc[size_t(row) * 4 + b] = half(0.015f + 0.02f * uniform01(uint32_t(row * 8 + b + 4)));
            }
            for (int d = 0; d < kHd; ++d) {
                const size_t i = size_t(row) * kHd + d;
                k[i] = half(normal(uint32_t(i) * 4u));
                v[i] = half(normal(uint32_t(i) * 4u + 1u));
                kq[i] = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 4u + 2u), -127.0f, 127.0f));
                vq[i] = int8_t(std::clamp(40.0f * normal(uint32_t(i) * 4u + 3u), -127.0f, 127.0f));
                kd[i] = float(k[i]);
                vd[i] = float(v[i]);
                kqd[i] = double(float(ksc[i / 32])) * kq[i];
                vqd[i] = double(float(vsc[i / 32])) * vq[i];
            }
        });
    }
};

struct Shape {
    int H, KV;
    int ratio() const { return H / KV; }
};
struct Case {
    Shape s;
    int M, pos, swa;
    const mu::TreeDeviceMeta* meta = nullptr;
    int end(int m) const { return pos + (meta ? meta->node_depth(m) : m) + 1; }
    int start(int m) const { return swa > 0 && end(m) > swa ? end(m) - swa : 0; }
    size_t key(int m, int t) const { return meta ? mu::TreeDeviceMeta::physical(meta->ancestors(m), pos, t) : size_t(t); }
    size_t size() const { return size_t(M) * s.H * kHd; }
    std::string name() const {
        return "H=" + std::to_string(s.H) + "/" + std::to_string(s.KV) + " M=" + std::to_string(M) + " pos=" + std::to_string(pos) +
               " swa=" + std::to_string(swa) + (meta ? " tree" : "");
    }
};

// Flat rows, and rows with one key that stands out a little or a lot.
std::vector<float> queries(const Case& c, const std::vector<double>& kd) {
    std::vector<float> q(c.size());
    parallel(c.M * c.s.H, [&](int i) {
        const int m = i / c.s.H, h = i % c.s.H;
        const uint32_t id = mix(uint32_t(i) * 977u + uint32_t(c.pos) * 31u + 5u);
        const float pull = id % 4 == 0 ? 0.4f : id % 4 == 1 ? 1.5f : 0.0f;
        const int t = c.start(m) + int(mix(id) % uint32_t(c.end(m) - c.start(m)));
        const double* key = kd.data() + (c.key(m, t) * c.s.KV + h / c.s.ratio()) * kHd;
        for (int d = 0; d < kHd; ++d) q[size_t(i) * kHd + d] = normal(id + uint32_t(d) * 0x9e3779b9u) + pull * float(key[d]);
    });
    return q;
}

std::vector<double> reference(const Case& c, const std::vector<float>& q, const std::vector<double>& kd, const std::vector<double>& vd) {
    std::vector<double> out(c.size());
    const double scale = kScale;
    parallel(c.M * c.s.H, [&](int i) {
        const int m = i / c.s.H, kvh = i % c.s.H / c.s.ratio(), lo = c.start(m), n = c.end(m) - lo;
        std::vector<double> s(n);
        double top = -INFINITY, sum = 0;
        for (int t = 0; t < n; ++t) {
            const double* k = kd.data() + (c.key(m, lo + t) * c.s.KV + kvh) * kHd;
            const float* x = q.data() + size_t(i) * kHd;
            double part[8] = {};
            for (int d = 0; d < kHd; d += 8)
                for (int j = 0; j < 8; ++j) part[j] += double(x[d + j]) * k[d + j];
            for (int j = 1; j < 8; ++j) part[0] += part[j];
            top = std::max(top, s[t] = part[0] * scale);
        }
        double* o = out.data() + size_t(i) * kHd;
        for (int t = 0; t < n; ++t) {
            const double w = std::exp(s[t] - top);
            const double* v = vd.data() + (c.key(m, lo + t) * c.s.KV + kvh) * kHd;
            sum += w;
            for (int d = 0; d < kHd; ++d) o[d] += w * v[d];
        }
        for (int d = 0; d < kHd; ++d) o[d] /= sum;
    });
    return out;
}

struct Err {
    double rel = INFINITY, max = INFINITY, max_row_rel = INFINITY;
};
Err compare(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0, den = 0, top = 0, worst_row = 0;
    for (size_t i = 0; i < want.size(); i += kHd) {
        double rnum = 0, rden = 0;
        const size_t lim = std::min(i + kHd, want.size());
        for (size_t j = i; j < lim; ++j) {
            if (!std::isfinite(got[j])) return {};
            const double e = std::abs(double(got[j]) - want[j]);
            num += e * e;
            den += want[j] * want[j];
            rnum += e * e;
            rden += want[j] * want[j];
            top = std::max(top, e);
        }
        if (rden > 0.0) worst_row = std::max(worst_row, std::sqrt(rnum / rden));
    }
    if (!(den > 0.0)) return {};
    return {std::sqrt(num / den), top, worst_row};
}

// ---- host checks --------------------------------------------------------------------------------------------------------
// The steps of EsimdFa2Attn128Kernel in scalar FP32: tiles from the first key of the block, Q and P rounded to FP16.
std::vector<float> fa2_model(const Case& c, const std::vector<float>& q, const Cache& kv, int bk) {
    std::vector<float> out(c.size());
    parallel(c.M * c.s.H, [&](int i) {
        const int m = i / c.s.H, kvh = i % c.s.H / c.s.ratio();
        const int min_k = c.start(m / 8 * 8), max_k = c.end(std::min(m / 8 * 8 + 8, c.M) - 1) - 1;
        float top = -1.0e38f, sum = 0.0f, acc[kHd] = {};
        for (int k0 = min_k; k0 <= max_k; k0 += bk) {
            float x[32], e[32], t = top, mass = 0.0f;
            for (int j = 0; j < bk; ++j) {
                const int key = k0 + j;
                x[j] = -1.0e38f;
                if (key < c.start(m) || key >= c.end(m)) continue;
                float s = 0.0f;
                for (int d = 0; d < kHd; ++d)
                    s += float(half(q[size_t(i) * kHd + d])) * float(kv.k[(size_t(key) * c.s.KV + kvh) * kHd + d]);
                t = std::max(t, x[j] = s * kScale);
            }
            for (int j = 0; j < bk; ++j) mass += e[j] = k0 + j < c.start(m) || k0 + j >= c.end(m) ? 0.0f : std::exp(x[j] - t);
            const float a = std::exp(top - t);
            sum = sum * a + mass;
            top = t;
            for (float& v : acc) v *= a;
            for (int j = 0; j < bk; ++j) {
                if (k0 + j > max_k) break;
                const float p = float(half(e[j]));
                for (int d = 0; d < kHd; ++d) acc[d] += p * float(kv.v[(size_t(k0 + j) * c.s.KV + kvh) * kHd + d]);
            }
        }
        for (int d = 0; d < kHd; ++d) out[size_t(i) * kHd + d] = acc[d] * (sum > 0.0f ? 1.0f / sum : 0.0f);
    });
    return out;
}

// Largest relL2 against FP64. Require finite, independently acceptable baseline and per-row/head + max_abs bounds.
constexpr double kFa2Cap = 3e-4, kFa2RowCap = 2e-3, kFa2AbsCap = 2e-3, kFp32Cap = 2e-5;
bool fa2_close(const Err& e, const Err& base) {
    return std::isfinite(base.rel) && std::isfinite(e.rel) &&
           e.rel < kFa2Cap && e.max_row_rel < kFa2RowCap && e.max < kFa2AbsCap &&
           e.rel < 1.5 * base.rel + 1e-5 && e.max_row_rel < 1.5 * base.max_row_rel + 1e-4;
}

void host_tests(const Cache& kv) {
    for (const char* on : {"", "auto", "AUTO", "1", "on", "true", "TRUE"}) {
        bool unknown = true;
        check(mu::parse_auto_switch(on, &unknown) && !unknown, std::string("switch ") + on);
    }
    for (const char* off : {"0", "off", "OFF", "false", "FALSE"}) {
        bool unknown = true;
        check(!mu::parse_auto_switch(off, &unknown) && !unknown, std::string("switch ") + off);
    }
    bool unknown = false;
    check(mu::parse_auto_switch(nullptr) && mu::parse_auto_switch("yes?", &unknown) && unknown, "an unknown value keeps the default");
    // Dispatch policy matrix: mode x KV x switch x verifying / linear / tree.
    for (int sw = 0; sw <= 1; ++sw)
        for (int ll = 0; ll <= 1; ++ll)
            for (int q8 = 0; q8 <= 1; ++q8)
                for (int ver = 0; ver <= 1; ++ver) {
                    const bool fa2 = mu::fa2_128_policy_enabled(sw, ll, q8, ver);
                    check(fa2 == (sw && !ll && !q8 && !ver), "fa2_128_policy_enabled");
                    for (int tree = 0; tree <= 1; ++tree)
                        for (int fused = 0; fused <= 1; ++fused)
                            for (int single = 0; single <= 1; ++single) {
                                const bool g16 = mu::gqa16_decode_policy_enabled(sw, tree, fused, ver, single);
                                check(g16 == (sw && (tree || (fused && ver && single))), "gqa16_decode_policy_enabled");
                            }
                }

    alignas(64) static float f[32];
    alignas(64) static half h[32];
    const mu::Fa2Args good{f, h, h, f, 256, 1792, 32, 2, 2048, kScale};
    check(mu::fa2_128_ok(good, 128), "FA2 takes the Muse shape");
    const auto refuse = [&](const char* what, int hd, auto change) {
        mu::Fa2Args a = good;
        change(a);
        check(!mu::fa2_128_ok(a, hd), std::string("FA2 refuses ") + what);
    };
    const auto same = [](mu::Fa2Args&) {};
    refuse("256-wide heads", 256, same);
    refuse("15 rows", 128, [](auto& a) { a.M = 15; });
    refuse("a negative position", 128, [](auto& a) { a.pos0 = -1; });
    refuse("a negative window", 128, [](auto& a) { a.swa_window = -1; });
    refuse("a surface above 2^24 rows", 128, [](auto& a) { a.pos0 = (1 << 24) - 256; });
    refuse("INT_MAX", 128, [](auto& a) { a.pos0 = std::numeric_limits<int>::max(); });
    refuse("a ratio of 4", 128, [](auto& a) { a.n_kv_heads = 8; });
    refuse("no K/V heads", 128, [](auto& a) { a.n_kv_heads = 0; });
    refuse("null", 128, [](auto& a) { a.K = nullptr; });
    refuse("unaligned Q", 128, [](auto& a) { a.Q += 4; });
    refuse("unaligned K", 128, [](auto& a) { a.K += 8; });
    refuse("unaligned V", 128, [](auto& a) { a.V += 8; });
    refuse("unaligned out", 128, [](auto& a) { a.out += 1; });

    // Wide: one launch for every shape, never beyond the scratch, and the partitions cover each row.
    check(mu::gqa16_max_splits(16, 32) == 31 && mu::gqa16_max_splits(15, 32) == 32 && mu::gqa16_max_splits(16, 8) == 32, "gqa16_max_splits");
    for (int heads : {32, 16, 8})
        for (int M = 1; M <= 16; ++M)
            for (int len = 128; len <= 8192; len += len < 600 ? 1 : 97) {
                const int s = mu::gqa16_wide_splits(M, heads, len);
                const bool ok_s = s >= 1 && s <= 32;
                const int block = ok_s ? (len + s - 1) / s : 0;
                check(ok_s && size_t(M) * heads * s * mu::kGqa16RowSplitFloats <= b70::detail::kGqaSplitkRowCapFloats &&
                      int64_t(s) * block >= len && len / s >= mu::kGqa16MinKeys, "gqa16_wide_splits");
            }
    for (const auto& [M, len] : {std::pair{1, 2048}, {3, 2048}, {4, 224}, {16, 236}, {16, 2048}})
        std::printf("SPLITS M=%-2d keys=%-4d serial %d wide %d (scratch allows %d)\n", M, len, b70::detail::gqa_splitk_row_splits(len, 32, 128),
                    mu::gqa16_wide_splits(M, 32, len), mu::gqa16_max_splits(M, 32));

    for (const Case& c : {Case{{8, 1}, 17, 0, 0}, {{32, 2}, 24, 2040, 2048}, {{32, 2}, 64, 3840, 2048}, {{16, 1}, 31, 1024, 0}}) {
        const auto q = queries(c, kv.kd);
        const auto want = reference(c, q, kv.kd, kv.vd);
        for (int bk : {16, 32}) {
            const Err e = compare(fa2_model(c, q, kv, bk), want);
            std::printf("HOST_MODEL fa2 bk=%d %-32s relL2 %.2e max_abs %.2e\n", bk, c.name().c_str(), e.rel, e.max);
            check(e.rel < kFa2Cap / 2, "FA2 model " + c.name());
        }
    }
    // Negative controls: the FA2 check catches both a 1-key window error and a single corrupted tail row.
    const Case c{{32, 2}, 24, 2047, 2048};
    Case cut = c;
    cut.swa = 2047;
    const auto q = queries(c, kv.kd);
    const auto want = reference(c, q, kv.kd, kv.vd);
    const auto model_ok = fa2_model(c, q, kv, 32);
    const Err ok = compare(model_ok, want), bad = compare(fa2_model(cut, q, kv, 32), want);
    std::printf("HOST_MODEL fa2 window short by one key: relL2 %.2e instead of %.2e\n", bad.rel, ok.rel);
    check(!fa2_close(bad, ok), "FA2 limit must reject a 1-key window error");
    auto tail_bad = model_ok;
    tail_bad.back() += 0.01f;
    check(!fa2_close(compare(tail_bad, want), ok), "FA2 limit must reject a single corrupted tail row");
}

// ---- device -------------------------------------------------------------------------------------------------------------
struct Options {
    bool host = false, cpu = false, bench = true, sweep = false;
    int rounds = 3;
    std::string only;
    bool runs(const char* name) const { return only.empty() || only == name; }
};
constexpr size_t kGuard = 4096, kFlush = size_t(128) << 20;

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        q.wait();
        sycl::free(p, q);
    }
    void put(const std::vector<T>& v) { q.memcpy(p, v.data(), v.size() * sizeof(T)); }
};

struct Rig {
    sycl::queue& q;
    const Cache& kv;
    Buffer<half> k, v, ksc, vsc;
    Buffer<int8_t> kq, vq;
    Buffer<float> x, out;
    b70::GqaSplitKWorkspace splitk_ws;
    Rig(sycl::queue& q, const Cache& kv)
        : q(q), kv(kv), k(q, kv.k.size()), v(q, kv.v.size()), ksc(q, kv.ksc.size()), vsc(q, kv.vsc.size()), kq(q, kv.kq.size()),
          vq(q, kv.vq.size()), x(q, size_t(512) * 32 * kHd), out(q, size_t(512) * 32 * kHd + kGuard / 4) {
        splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
        kq.put(kv.kq);
        vq.put(kv.vq);
        q.wait_and_throw();
    }
    // NaN outside the rows that some query of the call sees. For Q8_0 in the scales.
    void load(const Case& c, const std::vector<float>& qs, bool q8) {
        int lo = c.start(0);
        for (int m = 1; m < c.M; ++m) lo = std::min(lo, c.start(m));
        const auto fill = [&](Buffer<half>& b, const std::vector<half>& from, size_t row) {
            b.put(from);
            const size_t end = size_t(c.pos + c.M) * row;
            if (lo) q.memset(b.p, 0xff, size_t(lo) * row * 2);
            q.memset(b.p + end, 0xff, (b.n - end) * 2);
        };
        if (q8) {
            fill(ksc, kv.ksc, size_t(c.s.KV) * 4);
            fill(vsc, kv.vsc, size_t(c.s.KV) * 4);
        } else {
            fill(k, kv.k, size_t(c.s.KV) * kHd);
            fill(v, kv.v, size_t(c.s.KV) * kHd);
        }
        x.put(qs);
        q.wait_and_throw();
    }
    // The output of one launch. It starts as NaN, and nothing behind it may change.
    template <class Launch>
    std::vector<float> run(const Case& c, const std::string& what, Launch launch) {
        q.memset(out.p, 0xff, c.size() * 4);
        q.memset(out.p + c.size(), 0x5a, kGuard);
        const bool taken = launch();
        q.wait_and_throw();
        check(taken, what + " was refused");
        std::vector<float> got(c.size() + kGuard / 4);
        q.memcpy(got.data(), out.p, got.size() * 4).wait_and_throw();
        const auto* tail = reinterpret_cast<const uint8_t*>(got.data() + c.size());
        check(std::all_of(tail, tail + kGuard, [](uint8_t b) { return b == 0x5a; }), what + " writes past its output");
        got.resize(c.size());
        return got;
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}
struct Arm {
    std::string name;
    std::function<void(int layer)> launch;   // one layer
};
// Median microseconds per arm. Forward and backward in every round, the first round only warms up, L2 flushed every time.
std::vector<double> abba(sycl::queue& q, Buffer<uint8_t>& flush, const std::vector<Arm>& arms, int rounds) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush.p, 0x5a ^ (i & 1), flush.n).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < kLayers; ++l) arms[a].launch(l);
            q.wait_and_throw();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            if (round >= 0) t[a].push_back(us);
        }
    std::vector<double> med;
    for (auto& v : t) med.push_back(median(v));
    return med;
}

// K and V of 52 layers, as in the model: with 2048 rows a pass reads 109 MB, more than the L2.
struct Layers {
    std::vector<std::unique_ptr<Buffer<half>>> k, v;
    Layers(Rig& r, int rows) {
        const size_t n = size_t(rows) * kMaxKv * kHd;
        for (int l = 0; l < kLayers; ++l) {
            k.push_back(std::make_unique<Buffer<half>>(r.q, n));
            v.push_back(std::make_unique<Buffer<half>>(r.q, n));
            r.q.memcpy(k.back()->p, r.kv.k.data(), n * 2);
            r.q.memcpy(v.back()->p, r.kv.v.data(), n * 2);
        }
        r.q.wait_and_throw();
    }
};

// ---- prompt attention ---------------------------------------------------------------------------------------------------
struct Variant {
    const char* name;
    int h_wg;
    void (*submit)(sycl::queue&, const mu::Fa2Args&);
};
constexpr Variant kVariants[] = {
    {"hwg16-bk32-grf256", 16, mu::submit_fa2_128<16, 32, 256>}, {"hwg16-bk16-grf256", 16, mu::submit_fa2_128<16, 16, 256>},
    {"hwg16-bk16-grf128", 16, mu::submit_fa2_128<16, 16, 128>}, {"hwg8-bk32-grf256", 8, mu::submit_fa2_128<8, 32, 256>},
    {"hwg8-bk16-grf256", 8, mu::submit_fa2_128<8, 16, 256>},   {"hwg8-bk16-grf128", 8, mu::submit_fa2_128<8, 16, 128>},
};
bool fa2_baseline(sycl::queue& q, const mu::Fa2Args& a) {
    return b70::launch_gqa_fa_xmx_ext_if_applicable<false>(q, a.Q, a.K, a.V, nullptr, nullptr, nullptr, nullptr, a.out, a.M, a.pos0,
                                                           a.n_heads, a.n_kv_heads, kHd, a.scale, a.swa_window,
                                                           ::b70::kernel_plan::gqa_fa_xmx_plan<false>(), ::b70::prof_emit);
}

void fa2_numerics(Rig& r) {
    std::vector<Case> cases;
    for (Shape s : {Shape{32, 2}, {16, 1}, {8, 1}}) {
        for (int M : {16, 64, 128, 256, 512})
            for (int pos : {0, 128, 1024, 2048, 3840})
                for (int swa : {0, 2048}) cases.push_back({s, M, pos, swa});
        // Partial query blocks, and rows on both sides of a full window.
        for (const auto& [M, pos] : {std::pair{17, 0}, {255, 0}, {24, 2040}, {255, 1900}, {33, 4000}, {19, 2047}})
            for (int swa : {0, 2048}) cases.push_back({s, M, pos, swa});
        cases.push_back({s, 41, 7, 16});   // a window shorter than a tile
    }
    for (const Case& c : cases) {
        const auto qs = queries(c, r.kv.kd);
        const auto want = reference(c, qs, r.kv.kd, r.kv.vd);
        r.load(c, qs, false);
        const mu::Fa2Args a{r.x.p, r.k.p, r.v.p, r.out.p, c.M, c.pos, c.s.H, c.s.KV, c.swa, kScale};
        const bool old = c.M >= 32;
        const Err base = compare(old ? r.run(c, "baseline " + c.name(), [&] { return fa2_baseline(r.q, a); })
                                     : fa2_model(c, qs, r.kv, mu::kFa2Bk), want);
        check(std::isfinite(base.rel) && base.rel < kFa2Cap && base.max_row_rel < kFa2RowCap && base.max < kFa2AbsCap,
              "fa2 baseline " + c.name() + " relL2 " + std::to_string(base.rel));
        std::printf("NUM fa2 %-36s relL2/row/max %s %.2e/%.2e/%.2e |", c.name().c_str(), old ? "old kernel" : "model", base.rel, base.max_row_rel, base.max);
        const auto judge = [&](const std::string& name, const std::vector<float>& got) {
            const Err e = compare(got, want);
            std::printf(" %.2e/%.2e", e.rel, e.max);
            check(fa2_close(e, base), "fa2 " + name + " " + c.name() + " relL2 " + std::to_string(e.rel) +
                                          " row " + std::to_string(e.max_row_rel));
        };
        judge("dispatch", r.run(c, "fa2 dispatch " + c.name(), [&] { return mu::try_launch_fa2_128(r.q, a, kHd); }));
        for (const Variant& v : kVariants) {
            if (c.s.ratio() % v.h_wg) continue;
            judge(v.name, r.run(c, std::string("fa2 ") + v.name, [&] { v.submit(r.q, a); return true; }));
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    sycl::queue loose(r.q.get_context(), r.q.get_device());
    check(!mu::try_launch_fa2_128(loose, {r.x.p, r.k.p, r.v.p, r.out.p, 64, 0, 32, 2, 0, kScale}, kHd), "fa2 refuses an out-of-order queue");
}

void fa2_bench(Rig& r, const Options& o) {
    Buffer<uint8_t> flush(r.q, kFlush);
    Layers ring(r, 4096);
    constexpr int M = 256, H = 32;
    std::vector<double> total(std::size(kVariants));
    for (const auto& [P, swa] : {std::pair{2048, 2048}, {4096, 2048}, {4096, 0}}) {
        const int chunks = P / M;
        double keys = 0;
        for (int t = 1; t <= P; ++t) keys += swa ? std::min(t, swa) : t;
        const double flops = 4.0 * kHd * H * keys * kLayers;
        const auto args = [&, swa = swa](int l, int pos) {
            return mu::Fa2Args{r.x.p, ring.k[l]->p, ring.v[l]->p, r.out.p, M, pos, H, 2, swa, kScale};
        };
        // Time one chunk after the other over all layers, as the prompt runs.
        std::vector<double> sum(1 + std::size(kVariants));
        for (int c = 0; c < chunks; ++c) {
            std::vector<Arm> arms{{"baseline", [&](int l) { if (!fa2_baseline(r.q, args(l, c * M))) throw std::runtime_error("baseline refused"); }}};
            for (const Variant& v : kVariants) arms.push_back({v.name, [&](int l) { v.submit(r.q, args(l, c * M)); }});
            const auto t = abba(r.q, flush, arms, o.rounds);
            for (size_t i = 0; i < t.size(); ++i) sum[i] += t[i];
        }
        for (size_t i = 0; i < sum.size(); ++i) {
            std::printf("ABBA fa2 P%d swa=%-4d %-18s %8.3f ms/52L/chunk %7.1f us/L %6.2f TFLOP/s x%.2f\n", P, swa,
                        i ? kVariants[i - 1].name : "baseline-xmx-ext", sum[i] * 1e-3 / chunks, sum[i] / chunks / kLayers,
                        flops / sum[i] * 1e-6, sum[0] / sum[i]);
            if (i) total[i - 1] += sum[i] / sum[0];
        }
        std::fflush(stdout);
    }
    const auto best = std::min_element(total.begin(), total.end()) - total.begin();
    std::printf("BEST fa2 %s (the graph runs hwg8-bk%d-grf%d)\n", kVariants[best].name, mu::kFa2Bk, mu::kFa2Grf);
}

// ---- decode and verification attention ------------------------------------------------------------------------------------
struct Tree {
    std::string name;
    mu::TreeDeviceMeta meta;
};
mu::TreeDeviceMeta tree(const std::vector<int>& parents) {
    mu::df2::DdTreePlan plan;
    plan.n = int(parents.size());
    for (int i = 0; i < plan.n; ++i) plan.parent[i] = int8_t(parents[i]);
    mu::df2::finalize_tree_plan(plan);
    return mu::tree_device_meta(plan);
}
std::vector<Tree> trees(int M) {
    std::vector<int> star(M), comb(M), deep(M);
    star[0] = comb[0] = deep[0] = -1;
    for (int i = 1; i < M; ++i) {
        star[i] = 0;                                         // every leaf at depth 1
        comb[i] = i == 1 ? 0 : i % 2 ? i - 2 : i - 1;        // a leaf at every second node of the spine
        deep[i] = i <= M / 2 ? i - 1 : i == M / 2 + 1 ? 0 : i - 1;   // two long branches from the root
    }
    std::vector<Tree> out{{"star", tree(star)}, {"comb", tree(comb)}, {"deep", tree(deep)}};
    for (uint32_t seed : {1u, 2u}) {
        std::vector<int> p(M, -1), depth(M);
        for (int i = 1; i < M; ++i) {   // DFS: extend the previous row or go back to one of its ancestors
            int at = i - 1;
            for (uint32_t back = mix(seed * 100u + uint32_t(i)) % 4u; back && at; --back) at = p[at];
            p[i] = at;
        }
        out.push_back({"random" + std::to_string(seed), tree(p)});
    }
    // No tree at all: any depth, with ancestor rows in any order. The kernels only follow the table.
    mu::TreeDeviceMeta any{};
    for (int m = 0; m < M; ++m) {
        any.depth_nibbles |= uint64_t(mix(uint32_t(m) + 7u) % uint32_t(M)) << (4 * m);
        for (int d = 0; d < 16; ++d) any.anc_nibbles[m] |= uint64_t(mix(uint32_t(m * 16 + d)) % uint32_t(M)) << (4 * d);
    }
    out.push_back({"table", any});
    return out;
}

struct DecodeArgs {
    const half *k, *v;
    const int8_t* kq;
    const half* ksc;
    const int8_t* vq;
    const half* vsc;
};
// What the graph launched before: the tree kernels, or linear rows eight at a time.
template <bool Q8>
bool decode_baseline(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const DecodeArgs& a, const float* x, float* out) {
    if (c.meta) {
        mu::launch_muse_gqa_tree<Q8>(q, splitk_ws, x, a.k, a.v, a.kq, a.ksc, a.vq, a.vsc, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa, *c.meta);
        return true;
    }
    for (int m = 0; m < c.M; m += 8) {
        const size_t off = size_t(m) * c.s.H * kHd;
        if (!b70::launch_gqa_splitk_if_applicable<Q8>(q, x + off, a.k, a.v, a.kq, a.ksc, a.vq, a.vsc, out + off, std::min(8, c.M - m),
                                                      c.pos + m, c.s.H, c.s.KV, kHd, kScale, c.swa, splitk_ws.data(), splitk_ws.capacity_floats(),
                                                      ::b70::detail::gqa_splitk_enabled(), ::b70::prof_emit)) return false;
    }
    return true;
}
template <bool Q8>
bool decode_new(sycl::queue& q, b70::GqaSplitKWorkspace& splitk_ws, const Case& c, const DecodeArgs& a, const float* x, float* out, Schedule s, int splits = 0) {
    return mu::try_launch_muse_gqa16<Q8>(q, splitk_ws, x, a.k, a.v, a.kq, a.ksc, a.vq, a.vsc, out, c.M, c.pos, c.s.H, c.s.KV, kHd, kScale, c.swa,
                                         c.meta, s, splits);
}

template <bool Q8>
void decode_numerics(Rig& r) {
    const auto& kd = Q8 ? r.kv.kqd : r.kv.kd;
    const auto& vd = Q8 ? r.kv.vqd : r.kv.vd;
    const DecodeArgs a = Q8 ? DecodeArgs{nullptr, nullptr, r.kq.p, r.ksc.p, r.vq.p, r.vsc.p}
                            : DecodeArgs{r.k.p, r.v.p, nullptr, nullptr, nullptr, nullptr};
    for (Shape s : {Shape{32, 2}, {16, 1}, {8, 1}}) {
        double worst[2] = {}, worst_abs[2] = {};
        int cases = 0, equal = 0, refused = 0;
        const auto one = [&](const Case& c, const std::string& kind) {
            const std::string at = std::string(Q8 ? "q8 " : "f16 ") + kind + " " + c.name();
            int split_rows = 0;
            for (int m = 0; m < c.M; ++m) split_rows += c.end(m) - c.start(m) >= 128;
            const auto qs = queries(c, kd);
            r.load(c, qs, Q8);
            if (!split_rows || (!c.meta && split_rows < c.M)) {
                check(!decode_new<Q8>(r.q, r.splitk_ws, c, a, r.x.p, r.out.p, Schedule::Serial) &&
                      !decode_new<Q8>(r.q, r.splitk_ws, c, a, r.x.p, r.out.p, Schedule::Wide), at + " must be left to the old path");
                ++refused;
                return;
            }
            const auto want = reference(c, qs, kd, vd);
            const auto base = r.run(c, at + " baseline", [&] { return decode_baseline<Q8>(r.q, r.splitk_ws, c, a, r.x.p, r.out.p); });
            const auto serial = r.run(c, at + " serial", [&] { return decode_new<Q8>(r.q, r.splitk_ws, c, a, r.x.p, r.out.p, Schedule::Serial); });
            const bool same = std::memcmp(base.data(), serial.data(), base.size() * 4) == 0;
            check(same, at + " serial differs from the baseline bits");
            const auto wide = r.run(c, at + " wide", [&] { return decode_new<Q8>(r.q, r.splitk_ws, c, a, r.x.p, r.out.p, Schedule::Wide); });
            const Err e[2] = {compare(base, want), compare(wide, want)};
            for (int i = 0; i < 2; ++i) {
                check(e[i].rel < kFp32Cap, at + (i ? " wide" : " baseline") + " relL2 " + std::to_string(e[i].rel));
                worst[i] = std::max(worst[i], e[i].rel);
                worst_abs[i] = std::max(worst_abs[i], e[i].max);
            }
            if (c.M == 16 && c.pos == 251)
                for (int splits : {1, 3, 15, 99}) {
                    const auto got = r.run(c, at + " forced", [&] { return decode_new<Q8>(r.q, r.splitk_ws, c, a, r.x.p, r.out.p, Schedule::Wide, splits); });
                    check(compare(got, want).rel < kFp32Cap, at + " with splits=" + std::to_string(splits));
                }
            ++cases;
            equal += same;
        };
        for (int swa : {0, 2048})
            for (int M : {1, 3, 4, 8, 15, 16}) {
                const auto shapes = M >= 3 ? trees(M) : std::vector<Tree>{};
                for (int pos : {100, 120, 126, 127, 128, 188, 251, 512, 2040, 2048, 4096}) {
                    one({s, M, pos, swa}, "linear");
                    for (const Tree& t : shapes) one({s, M, pos, swa, &t.meta}, t.name);
                }
            }
        std::printf("NUM gqa16 %-3s H=%d/%d serial == baseline bits in %d of %d cases, %d left to the old path | worst relL2/max_abs baseline "
                    "%.2e/%.2e wide %.2e/%.2e\n", Q8 ? "q8" : "f16", s.H, s.KV, equal, cases, refused, worst[0], worst_abs[0], worst[1], worst_abs[1]);
        std::fflush(stdout);
    }
}

void decode_bench(Rig& r, const Options& o) {
    Buffer<uint8_t> flush(r.q, kFlush);
    Layers ring(r, 2048 + 16);
    for (const auto& [M, pos] : {std::pair{4, 220}, {16, 220}, {16, 2048}, {3, 2048}, {1, 2048}})
        for (int is_tree = 0; is_tree <= (M >= 3); ++is_tree) {
            const mu::TreeDeviceMeta meta = is_tree ? trees(M)[3].meta : mu::TreeDeviceMeta{};
            const Case c{{32, 2}, M, pos, 2048, is_tree ? &meta : nullptr};
            const auto args = [&](int l) { return DecodeArgs{ring.k[l]->p, ring.v[l]->p, nullptr, nullptr, nullptr, nullptr}; };
            const auto must = [](bool ok) { if (!ok) throw std::runtime_error("a decode kernel refused the benchmark shape"); };
            std::vector<Arm> arms{
                {"baseline", [&](int l) { must(decode_baseline<false>(r.q, r.splitk_ws, c, args(l), r.x.p, r.out.p)); }},
                {"serial", [&](int l) { must(decode_new<false>(r.q, r.splitk_ws, c, args(l), r.x.p, r.out.p, Schedule::Serial)); }},
                {"wide", [&](int l) { must(decode_new<false>(r.q, r.splitk_ws, c, args(l), r.x.p, r.out.p, Schedule::Wide)); }}};
            if (o.sweep)
                for (int s : {1, 2, 4, 6, 8, 12, 16, 21, 31})
                    arms.push_back({"splits=" + std::to_string(s),
                                    [&, s](int l) { must(decode_new<false>(r.q, r.splitk_ws, c, args(l), r.x.p, r.out.p, Schedule::Wide, s)); }});
            const auto t = abba(r.q, flush, arms, o.rounds);
            for (size_t i = 0; i < arms.size(); ++i)
                std::printf("ABBA gqa16 M=%-2d pos=%-4d %-6s %-10s %8.3f ms/52L %7.1f us/L x%.2f\n", M, pos, is_tree ? "tree" : "linear",
                            arms[i].name.c_str(), t[i] * 1e-3, t[i] / kLayers, t[0] / t[i]);
            std::fflush(stdout);
        }
}

void device_tests(const Options& o, const Cache& kv) {
    if (o.cpu && o.only == "fa2") throw std::invalid_argument("--cpu --only fa2 selects no device suite");
    const auto rethrow = [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); };
    sycl::queue q = o.cpu ? sycl::queue(sycl::cpu_selector_v, rethrow, sycl::property::queue::in_order{})
                          : sycl::queue(sycl::gpu_selector_v, rethrow, sycl::property::queue::in_order{});
    const std::string dev_name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", dev_name.c_str(),
                q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    if (!o.cpu) check(dev_name.find("B70") != std::string::npos, "expected Intel Arc Pro B70 GPU, got " + dev_name);
    Rig r(q, kv);
    int suites = 0;
    if (!o.cpu && o.runs("fa2")) {
        fa2_numerics(r);
        if (o.bench) fa2_bench(r, o);
        ++suites;
    }
    if (o.runs("gqa16")) {
        decode_numerics<false>(r);
        decode_numerics<true>(r);
        if (!o.cpu && o.bench) decode_bench(r, o);
        ++suites;
    }
    check(suites > 0, "at least one device suite executed");
}
} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--host") o.host = true;
        else if (a == "--cpu") o.cpu = true;
        else if (a == "--no-bench") o.bench = false;
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--only" && i + 1 < argc && (!std::strcmp(argv[i + 1], "fa2") || !std::strcmp(argv[i + 1], "gqa16"))) o.only = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) {
            const char *s = argv[++i], *end = s + std::strlen(s);
            const auto [ptr, ec] = std::from_chars(s, end, o.rounds);
            if (ec != std::errc{} || ptr != end || o.rounds < 1) {
                std::fprintf(stderr, "invalid value for --rounds: %s\n", s);
                return 2;
            }
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        const Cache kv;
        host_tests(kv);
        if (!o.host) device_tests(o, kv);
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("%s_MUSE_W1C %s checks=%d failures=%d\n", o.host ? "HOST" : o.cpu ? "CPU" : "GPU", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
