// CPU tests of the NemoChonk operator definitions (src/models/nemochonk_ops.hpp, namespace ref). No SYCL, no model file.
//   g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude -Iinclude/runtime -Iinclude/loaders
//       tests/test_nemochonk_ops_cpu.cpp -o /tmp/test_nemochonk_ops_cpu && /tmp/test_nemochonk_ops_cpu
// Expected values come from direct double-precision or integer formulas written here, not from the code under test.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "gguf.hpp"
#include "../src/models/nemochonk_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace nc = b70::nemochonk;

// Friend of ExpertSlru: walks both lists in both directions, and moves the chunk counter next to its wrap.
namespace b70::nemochonk {
struct ExpertSlruProbe {
    static void set_epoch(ExpertSlru& c, uint32_t e) { c.epoch_ = e; }
    static uint32_t epoch(const ExpertSlru& c) { return c.epoch_; }
    static bool pinned(const ExpertSlru& c, int slot) { return c.node_[size_t(slot)].pin == c.epoch_; }
    static int slot_of(const ExpertSlru& c, int key) {   // find() without its side effects
        return c.slot_of_[size_t(key)] == ExpertSlru::kNone ? -1 : c.slot_of_[size_t(key)];
    }
    // The keys of one list, most recent first.
    static std::vector<int> keys(const ExpertSlru& c, int seg) {
        std::vector<int> v;
        for (uint16_t s = c.list_[seg].head; s != ExpertSlru::kNone && v.size() <= c.node_.size(); s = c.node_[s].next)
            v.push_back(c.node_[s].key);
        return v;
    }
    static bool consistent(const ExpertSlru& c) {
        constexpr uint16_t none = ExpertSlru::kNone;
        std::vector<uint8_t> seen(c.node_.size(), 0);
        size_t linked = 0;
        for (int seg = 0; seg < 2; ++seg) {
            const auto& l = c.list_[seg];
            std::vector<uint16_t> forward, backward;
            for (uint16_t s = l.head, prev = none; s != none; prev = s, s = c.node_[s].next) {
                if (s >= c.used_ || seen[s]++ || c.node_[s].seg != seg || c.node_[s].prev != prev) return false;
                if (c.slot_of_[c.node_[s].key] != s) return false;
                forward.push_back(s);
            }
            for (uint16_t s = l.tail; s != none; s = c.node_[s].prev) {
                if (backward.size() >= forward.size()) return false;
                backward.push_back(s);
            }
            std::reverse(backward.begin(), backward.end());
            if (forward != backward || int(forward.size()) != l.size) return false;
            linked += forward.size();
        }
        const auto mapped = c.slot_of_.size() - size_t(std::count(c.slot_of_.begin(), c.slot_of_.end(), none));
        return int(linked) == c.used_ && mapped == linked && c.used_ <= c.n_ && c.list_[1].size <= c.protected_max_;
    }
};
} // namespace b70::nemochonk
namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::fprintf(stderr, "FAIL %s\n", what);
}
bool same(float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }
bool near(double a, double b, double rel, double abs = 1e-30) { return std::fabs(a - b) <= rel * std::fabs(b) + abs; }
int64_t ulps(float a, float b) {
    auto key = [](float v) { const int32_t i = std::bit_cast<int32_t>(v); return i < 0 ? int64_t(INT32_MIN) - i : int64_t(i); };
    return std::llabs(key(a) - key(b));
}
std::mt19937 rng(20261227);
std::vector<float> noise(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

void test_scalars() {
    int64_t e = 0, t = 0, l = 0;
    for (int i = -80000; i <= 80000; ++i) {
        const float x = float(i) * 1.09e-3f;
        e = std::max(e, ulps(nc::nc_exp(x), float(std::exp(double(x)))));
        t = std::max(t, ulps(nc::nc_tanh(x), float(std::tanh(double(x)))));
        if (x >= 0 && x <= 1) l = std::max(l, ulps(nc::nc_log1p01(x), float(std::log1p(double(x)))));
        check(near(nc::nc_sigmoid(x), 1.0 / (1.0 + std::exp(-double(x))), 5e-7), "sigmoid");
        check(near(nc::nc_softplus(x), std::log1p(std::exp(double(x))), 1e-6), "softplus");
    }
    std::printf("max ulp vs libm: exp=%lld tanh=%lld log1p=%lld\n", (long long)e, (long long)t, (long long)l);
    check(e <= 2, "exp accuracy");
    check(t <= 3, "tanh accuracy");
    check(l <= 3, "log1p accuracy");
    check(nc::nc_exp(0.0f) == 1.0f && nc::nc_exp(-200.0f) == 0.0f && std::isinf(nc::nc_exp(100.0f)), "exp limits");
    check(nc::nc_exp(-100.0f) > 0.0f, "exp keeps subnormals");
    check(std::isnan(nc::nc_exp(NAN)), "exp NaN");
    check(near(nc::kDsaScale, 1.0 / std::sqrt(512.0), 1e-7) && near(nc::kGdpQScale, 1.0 / std::sqrt(128.0), 1e-7), "scales");
}

void test_clamped_relu2() {
    check(same(nc::clamped_relu2(0.0f), 0.0f) && same(nc::clamped_relu2(-0.0f), 0.0f), "relu2 zero");
    for (float x : {-1e-3f, -1.0f, -16.0f, -1e30f}) check(same(nc::clamped_relu2(x), 0.0f), "relu2 negative");
    check(nc::clamped_relu2(1e3f) == 256.0f && nc::clamped_relu2(1e30f) == 256.0f, "relu2 saturates at 16^2");
    for (float x : {0.01f, 0.5f, 1.0f, 4.0f, 9.9f, 10.1f, 16.0f, 17.0f, 40.0f, 100.0f}) {
        const double y = 16.0 * std::tanh(double(x) / 16.0);
        check(near(nc::clamped_relu2(x), y * y, 1e-6), "relu2 value");
        check(nc::clamped_relu2(x) <= 256.0f, "relu2 bound");
    }
    check(nc::clamped_relu2(17.0f) < 17.0f * 17.0f * 0.7f, "relu2 is not plain relu squared above 16");
}

void test_hc() {
    constexpr int M = 2, D = 128;
    const auto embd = noise(M * D);
    std::vector<float> s(size_t(M) * 3 * D);
    nc::ref::hc_init(embd.data(), s.data(), M, D);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < 3; ++k)
            check(!std::memcmp(&s[size_t(m * 3 + k) * D], &embd[size_t(m) * D], D * 4), "hc init");
    s = noise(size_t(M) * 3 * D);
    const auto s0 = s, u = noise(M * D);
    const float mix[9] = {1, 2, 4, 8, 16, 32, 64, 128, 256}, w[3] = {3, 5, 7};   // asymmetric: a transposed mix fails
    nc::ref::hc_write(s.data(), mix, w, u.data(), M, D);
    for (int m = 0; m < M; ++m)
        for (int so = 0; so < 3; ++so)
            for (int d = 0; d < D; ++d) {
                double y = double(w[so]) * u[size_t(m) * D + d];
                for (int si = 0; si < 3; ++si) y += double(mix[so * 3 + si]) * s0[size_t(m * 3 + si) * D + d];
                check(near(s[size_t(m * 3 + so) * D + d], y, 1e-5, 1e-3), "hc write row-major mix");
            }
    const float r[3] = {0.5f, -1.25f, 2.0f};
    const auto norm = noise(D);
    std::vector<float> out(size_t(M) * D);
    nc::ref::hc_read_norm(s0.data(), r, norm.data(), out.data(), M, D, nc::kRmsEps);
    for (int m = 0; m < M; ++m) {
        std::vector<double> v(D);
        double sq = 0;
        for (int d = 0; d < D; ++d) {
            for (int k = 0; k < 3; ++k) v[d] += double(r[k]) * s0[size_t(m * 3 + k) * D + d];
            sq += v[d] * v[d];
        }
        for (int d = 0; d < D; ++d)
            check(near(out[size_t(m) * D + d], v[d] / std::sqrt(sq / D + 1e-5) * norm[d], 1e-5, 1e-6), "hc read + rmsnorm");
    }
    // The MoE shortcut is read before the mixer's write: the same read afterwards gives something else.
    std::vector<float> after(size_t(M) * D);
    nc::ref::hc_read_norm(s.data(), r, norm.data(), after.data(), M, D, nc::kRmsEps);
    check(std::memcmp(out.data(), after.data(), out.size() * 4) != 0, "shortcut order matters");
}

void test_norms() {
    for (int n : {128, 768, 3072}) {
        const auto x = noise(n, 2.0f), w = noise(n), b = noise(n);
        std::vector<float> y(n);
        double mean = 0, var = 0, sq = 0;
        for (float v : x) { mean += v; sq += double(v) * v; }
        mean /= n;
        for (float v : x) var += (v - mean) * (v - mean);
        nc::ref::layer_norm(x.data(), w.data(), b.data(), y.data(), n, nc::kLnEps);
        for (int i = 0; i < n; ++i)
            check(near(y[i], (x[i] - mean) / std::sqrt(var / n + 1e-6) * w[i] + b[i], 1e-5, 1e-5), "layernorm");
        nc::ref::rms_norm(x.data(), w.data(), y.data(), n, nc::kRmsEps);
        for (int i = 0; i < n; ++i) check(near(y[i], x[i] / std::sqrt(sq / n + 1e-5) * w[i], 1e-5, 1e-6), "rmsnorm");
    }
    // eps is inside the root: tiny inputs tell 1e-5 from 1e-6.
    std::vector<float> tiny(64, 1e-4f), one(64, 1.0f), y(64);
    nc::ref::rms_norm(tiny.data(), one.data(), y.data(), 64, nc::kRmsEps);
    check(near(y[0], 1e-4 / std::sqrt(1e-8 + 1e-5), 1e-5), "rmsnorm eps");
}

struct GdpInput {
    std::vector<float> raw, beta, alpha, gate;
    explicit GdpInput(int M)
        : raw(noise(size_t(M) * nc::kGdpChannels)), beta(noise(size_t(M) * 72)), alpha(noise(size_t(M) * 24)),
          gate(noise(size_t(M) * nc::kGdpInner)) {}
};
struct GdpWeights {
    std::vector<float> conv = noise(size_t(nc::kGdpChannels) * 4), dt = noise(24), a = noise(24), norm = noise(nc::kGdpInner);
    GdpWeights() { for (auto& v : a) v = -std::fabs(v); }
};
struct GdpState {
    std::vector<float> conv = std::vector<float>(size_t(3) * nc::kGdpChannels), S = std::vector<float>(nc::kGdpStateElems);
};
std::vector<float> run_gdp(const GdpInput& in, const GdpWeights& w, GdpState& st, int m0, int M) {
    std::vector<float> mixed(size_t(M) * nc::kGdpChannels), out(size_t(M) * nc::kGdpInner);
    nc::ref::gdp_conv(&in.raw[size_t(m0) * nc::kGdpChannels], st.conv.data(), w.conv.data(), mixed.data(), M, nc::kGdpChannels);
    nc::ref::gdp_l2_norm(mixed.data(), M);
    nc::ref::gdp_recurrence(mixed.data(), &in.beta[size_t(m0) * 72], &in.alpha[size_t(m0) * 24], w.dt.data(), w.a.data(),
                            st.S.data(), out.data(), M);
    nc::ref::gdp_gate_norm(out.data(), &in.gate[size_t(m0) * nc::kGdpInner], w.norm.data(), M);
    return out;
}

void test_gdp() {
    constexpr int M = 7, C = nc::kGdpChannels;
    const GdpInput in(M);
    const GdpWeights w;
    // Conv: oldest tap first over zero history.
    {
        std::vector<float> state(size_t(3) * C), mixed(size_t(M) * C);
        nc::ref::gdp_conv(in.raw.data(), state.data(), w.conv.data(), mixed.data(), M, C);
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < C; c += 97) {
                double y = 0;
                for (int j = 0; j < 4; ++j)
                    if (m - 3 + j >= 0) y += double(in.raw[size_t(m - 3 + j) * C + c]) * w.conv[size_t(c) * 4 + j];
                check(near(mixed[size_t(m) * C + c], y / (1 + std::exp(-y)), 1e-5, 1e-6), "conv1d + silu");
            }
        check(!std::memcmp(state.data(), &in.raw[size_t(M - 3) * C], size_t(3) * C * 4), "conv state = last 3 rows");
    }
    // Recurrence against a double-precision loop in the textbook order.
    {
        std::vector<float> mixed = noise(size_t(M) * C), S = noise(nc::kGdpStateElems, 0.1f), out(size_t(M) * nc::kGdpInner);
        nc::ref::gdp_l2_norm(mixed.data(), M);
        for (int v : {0, 23, 24, 95}) {
            double sq = 0;
            for (int i = 0; i < 128; ++i) sq += std::pow(double(mixed[size_t(v) * 128 + i]), 2);
            check(near(sq, 1.0, 1e-5), "q/k unit length");
        }
        std::vector<double> D(S.begin(), S.end());
        nc::ref::gdp_recurrence(mixed.data(), in.beta.data(), in.alpha.data(), w.dt.data(), w.a.data(), S.data(), out.data(), M);
        for (int m = 0; m < M; ++m)
            for (int h = 0; h < 24; ++h) {
                double* s = &D[size_t(h) * 128 * 64];
                const float* row = &mixed[size_t(m) * C];
                const double g = std::log1p(std::exp(double(in.alpha[size_t(m) * 24 + h]) + w.dt[h])) * w.a[h];
                for (int i = 0; i < 128 * 64; ++i) s[i] *= std::exp(g);   // once per token, before step 0
                for (int st = 0; st < 3; ++st) {
                    const float* k = row + 3072 + (st * 24 + h) * 128;
                    const float* v = row + 12288 + (st * 24 + h) * 64;
                    const double beta = 1 / (1 + std::exp(-double(in.beta[size_t(m) * 72 + st * 24 + h])));
                    for (int j = 0; j < 64; ++j) {
                        double kv = 0;
                        for (int i = 0; i < 128; ++i) kv += s[i * 64 + j] * k[i];
                        for (int i = 0; i < 128; ++i) s[i * 64 + j] += k[i] * (v[j] - kv) * beta;
                    }
                }
                for (int j = 0; j < 64; ++j) {   // read once, after step 2
                    double o = 0;
                    for (int i = 0; i < 128; ++i) o += s[i * 64 + j] * row[h * 128 + i] / std::sqrt(128.0);
                    check(near(out[size_t(m) * 1536 + h * 64 + j], o, 1e-4, 1e-5), "gdp read");
                }
            }
    }
    // Gate first, then the norm: the gate's scale must cancel per head.
    {
        std::vector<float> out = noise(nc::kGdpInner), base = out, gate(nc::kGdpInner, 3.0f);
        nc::ref::gdp_gate_norm(out.data(), gate.data(), w.norm.data(), 1);
        const double g = 3.0 / (1 + std::exp(-3.0));
        for (int h = 0; h < 24; ++h) {
            double sq = 0;
            for (int j = 0; j < 64; ++j) sq += std::pow(base[h * 64 + j] * g, 2);
            for (int j = 0; j < 64; ++j)
                check(near(out[h * 64 + j], base[h * 64 + j] * g / std::sqrt(sq / 64 + 1e-5) * w.norm[h * 64 + j], 1e-5, 1e-6),
                      "gate before rmsnorm");
        }
    }
    // Any chunking gives the same bits, including chunks shorter than the conv history.
    GdpState whole;
    const auto y = run_gdp(in, w, whole, 0, M);
    for (const std::vector<int>& cuts : {std::vector<int>{1, 1, 1, 1, 1, 1, 1}, {2, 1, 4}, {3, 3, 1}, {1, 6}}) {
        GdpState st;
        std::vector<float> z;
        int m = 0;
        for (int n : cuts) {
            const auto part = run_gdp(in, w, st, m, n);
            z.insert(z.end(), part.begin(), part.end());
            m += n;
        }
        check(!std::memcmp(y.data(), z.data(), y.size() * 4), "gdp chunk invariance: output");
        check(st.S == whole.S && st.conv == whole.conv, "gdp chunk invariance: state");
    }
}

void test_f16() {
    for (uint32_t h = 0; h < 65536; ++h) {
        const float f = nc::f16_to_f32(uint16_t(h));
        check(same(f, b70::f16_bits_to_f32(uint16_t(h))) || std::isnan(f), "f16 decode");
        if (!std::isnan(f)) check(nc::f32_to_f16(f) == h, "f16 round trip");
    }
    check(nc::f32_to_f16(1.0f + 1.0f / 2048) == 0x3C00 && nc::f32_to_f16(1.0f + 3.0f / 2048) == 0x3C02, "f16 ties to even");
    check(nc::f32_to_f16(65519.0f) == 0x7BFF && nc::f32_to_f16(65520.0f) == 0x7C00, "f16 overflow");
    check(nc::f32_to_f16(0x1p-25f) == 0 && nc::f32_to_f16(0x1.8p-25f) == 1 && nc::f32_to_f16(0x1.8p-24f) == 2, "f16 subnormal");
}

void test_attention() {
    constexpr int T = nc::kDsaTopK + 40;
    std::vector<uint16_t> K(size_t(T) * 256), V(size_t(T) * 256);
    const auto kf = noise(K.size()), vf = noise(V.size());
    nc::ref::append_f16(kf.data(), K.data(), 0, T, 256);
    nc::ref::append_f16(vf.data(), V.data(), 0, T, 256);
    auto expect = [&](const float* q, const std::vector<int>& keys, const float* got, const char* what) {
        for (int h = 0; h < 16; h += 5) {
            std::vector<double> s;
            double mx = -1e300, sum = 0;
            for (int t : keys) {
                double d = 0;
                for (int i = 0; i < 256; ++i) d += double(q[h * 256 + i]) * nc::f16_to_f32(K[size_t(t) * 256 + i]);
                s.push_back(d / 16);
                mx = std::max(mx, d / 16);
            }
            for (auto& v : s) sum += (v = std::exp(v - mx));
            for (int i = 0; i < 256; i += 17) {
                double o = 0;
                for (size_t t = 0; t < keys.size(); ++t) o += s[t] / sum * nc::f16_to_f32(V[size_t(keys[t]) * 256 + i]);
                check(near(got[h * 256 + i], o, 1e-4, 1e-5), what);
            }
        }
    };
    const auto Q = noise(size_t(3) * 4096);
    std::vector<float> out(Q.size());
    nc::ref::mqa(Q.data(), K.data(), V.data(), nullptr, out.data(), 0, 3);   // idx unused at <= 2048 positions
    for (int m = 0; m < 3; ++m) {
        std::vector<int> keys;
        for (int t = 0; t <= m; ++t) keys.push_back(t);
        expect(&Q[size_t(m) * 4096], keys, &out[size_t(m) * 4096], "causal dense mqa");
    }
    // Rows on both sides of the threshold in one chunk: 2047, 2048 (dense) and 2049 (sparse) positions.
    const int pos = nc::kDsaTopK - 2;
    std::vector<int32_t> idx(size_t(3) * nc::kDsaTopK, -1);
    for (int t = 0; t < nc::kDsaTopK; ++t) idx[size_t(2) * nc::kDsaTopK + t] = t < 100 ? t : t + 1;   // drops 100
    nc::ref::mqa(Q.data(), K.data(), V.data(), idx.data(), out.data(), pos, 3);
    for (int m = 0; m < 3; ++m) {
        std::vector<int> keys;
        for (int t = 0; t <= pos + m; ++t)
            if (m < 2 || t != 100) keys.push_back(t);
        expect(&Q[size_t(m) * 4096], keys, &out[size_t(m) * 4096], "dsa bypass / active boundary");
    }
}

void test_dsa() {
    constexpr int T = 2500;
    const auto iq = noise(512), iw = noise(4), kf = noise(size_t(T) * 128);
    std::vector<uint16_t> ik(kf.size());
    nc::ref::append_f16(kf.data(), ik.data(), 0, T, 128);
    std::vector<float> score(T);
    nc::ref::dsa_scores(iq.data(), iw.data(), ik.data(), score.data(), T);
    for (int t = 0; t < T; t += 13) {
        double s = 0;
        for (int h = 0; h < 4; ++h) {
            double d = 0;
            for (int i = 0; i < 128; ++i) d += double(iq[h * 128 + i]) * nc::f16_to_f32(ik[size_t(t) * 128 + i]);
            s += iw[h] / std::sqrt(512.0) * std::max(0.0, d);
        }
        check(near(score[t], s, 1e-4, 1e-5), "dsa score");
    }
    auto brute = [](const std::vector<float>& s, int k) {   // position t is in iff fewer than k positions beat it
        std::vector<int32_t> r;
        for (int t = 0; t < int(s.size()); ++t) {
            int better = 0;
            for (int o = 0; o < int(s.size()); ++o) better += s[o] > s[t] || (s[o] == s[t] && o < t);
            if (better < k) r.push_back(t);
        }
        return r;
    };
    std::vector<int32_t> idx(nc::kDsaTopK);
    nc::ref::dsa_topk(score.data(), T, nc::kDsaTopK, idx.data());
    check(idx == brute(score, nc::kDsaTopK), "dsa top-2048");
    for (auto& v : score) v = std::round(v * 2) / 2 * ((rng() & 1) ? 1.0f : -1.0f);   // many ties, mixed-sign zeros
    nc::ref::dsa_topk(score.data(), T, nc::kDsaTopK, idx.data());
    check(idx == brute(score, nc::kDsaTopK), "dsa ties go to the lower position");
    std::fill(score.begin(), score.end(), -0.0f);
    score[7] = 0.0f;
    nc::ref::dsa_topk(score.data(), T, nc::kDsaTopK, idx.data());
    check(idx.front() == 0 && idx.back() == nc::kDsaTopK - 1, "dsa zeros of either sign tie");
}

void test_indexer_proj() {
    constexpr int M = 3, K = nc::kEmbd, N = nc::kDsaHeads;
    auto w = noise(size_t(N) * K), x = noise(size_t(M) * K);
    std::vector<float> y(size_t(M) * N);
    nc::ref::indexer_proj(w.data(), x.data(), y.data(), M);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0, mag = 0;
            for (int k = 0; k < K; ++k) {
                const double v = double(w[size_t(n) * K + k]) * x[size_t(m) * K + k];
                s += v;
                mag += std::fabs(v);
            }
            check(std::fabs(y[size_t(m) * N + n] - s) <= 1e-6 * mag, "indexer projection");
        }
    // Whole multiples of the smallest subnormal: every partial sum is exact, so any flush to zero shows.
    std::vector<int64_t> want(y.size(), 0);
    std::vector<int> wi(w.size()), xi(x.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(wi[i] = int(rng() % 7) - 3);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::ldexp(float(xi[i] = int(rng() % 401) - 200), -149);
    nc::ref::indexer_proj(w.data(), x.data(), y.data(), M);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            int64_t s = 0;
            for (int k = 0; k < K; ++k) s += int64_t(wi[size_t(n) * K + k]) * xi[size_t(m) * K + k];
            check(s != 0 && y[size_t(m) * N + n] == std::ldexp(float(s), -149), "indexer projection keeps subnormals");
        }
}

void test_router_non_finite() {
    const auto logits = noise(512 * 3), bias = noise(512, 0.3f);
    std::vector<int32_t> ids0(30), ids(30);
    std::vector<float> w0(30), w(30);
    nc::ref::route(logits.data(), bias.data(), ids0.data(), w0.data(), 3);
    auto rejected = [&](int m) {
        for (int r = m * 10; r < m * 10 + 10; ++r)
            if (ids[r] != -1 || !same(w[r], 0.0f)) return false;
        return true;
    };
    for (int e : {0, 63, 64, 511}) {   // a NaN logit rejects its own row only
        auto l = logits;
        l[size_t(512 + e)] = NAN;
        nc::ref::route(l.data(), bias.data(), ids.data(), w.data(), 3);
        check(rejected(1), "route rejects a NaN logit");
        for (int r = 0; r < 30; ++r)
            if (r / 10 != 1) check(ids[r] == ids0[r] && same(w[r], w0[r]), "route keeps the other rows");
        for (float v : {NAN, INFINITY, -INFINITY}) {
            auto b = bias;
            b[size_t(e)] = v;
            nc::ref::route(logits.data(), b.data(), ids.data(), w.data(), 3);
            check(rejected(0) && rejected(1) && rejected(2), "route rejects a non-finite bias");
        }
    }
    std::vector<float> all(512 * 3, NAN);
    nc::ref::route(all.data(), bias.data(), ids.data(), w.data(), 3);
    check(rejected(0) && rejected(1) && rejected(2), "route rejects all-NaN logits");
    auto l = logits;   // an infinite logit has a finite sigmoid (0 or 1) and stays a valid ranking
    l[3] = INFINITY;
    l[4] = -INFINITY;
    nc::ref::route(l.data(), std::vector<float>(512, 0.0f).data(), ids.data(), w.data(), 1);
    check(ids[0] == 3 && std::count(ids.begin(), ids.begin() + 10, 4) == 0 && std::isfinite(w[0]), "route saturates infinite logits");
}

void test_router() {
    auto logits = noise(512 * 2), bias = noise(512, 0.3f);
    std::vector<int32_t> ids(20);
    std::vector<float> w(20);
    nc::ref::route(logits.data(), bias.data(), ids.data(), w.data(), 2);
    for (int m = 0; m < 2; ++m) {
        double sum = 0, total = 0;
        auto p = [&](int e) { return 1 / (1 + std::exp(-double(logits[size_t(m) * 512 + e]))); };
        for (int r = 0; r < 10; ++r) sum += p(ids[m * 10 + r]);
        double floor = 1e9;
        for (int r = 0; r < 10; ++r) {
            const int e = ids[m * 10 + r];
            check(near(w[m * 10 + r], p(e) / sum * 3.16, 1e-5), "weight = unbiased p / sum * 3.16");
            total += w[m * 10 + r];
            floor = std::min(floor, p(e) + bias[e]);
        }
        check(near(total, 3.16, 1e-5), "weights sum to 3.16");
        int above = 0;
        for (int e = 0; e < 512; ++e) above += p(e) + bias[e] > floor + 1e-6;
        check(above == 9, "selection uses p + bias");
    }
    // The bias is added after the sigmoid ('score' space): in logit space expert 1 would win here.
    std::fill(logits.begin(), logits.end(), -50.0f);
    std::fill(bias.begin(), bias.end(), 0.0f);
    logits[0] = 0.0f;                    // p = 0.5
    logits[1] = -1.0f; bias[1] = 0.2f;   // p + bias = 0.469, logit + bias = -0.8
    logits[2] = -3.0f; bias[2] = 0.5f;   // p + bias = 0.547, logit + bias = -2.5
    nc::ref::route(logits.data(), bias.data(), ids.data(), w.data(), 1);
    check(ids[0] == 2 && ids[1] == 0 && ids[2] == 1, "bias in score space");
    std::fill(logits.begin(), logits.end(), 0.25f);
    std::fill(bias.begin(), bias.end(), 0.0f);
    nc::ref::route(logits.data(), bias.data(), ids.data(), w.data(), 1);
    for (int r = 0; r < 10; ++r) check(ids[r] == r && near(w[r], 0.316, 1e-6), "ties go to the lower expert id");
}

void test_mxfp4() {
    uint8_t blk[17];
    for (int e = 0; e < 256; ++e) {
        blk[0] = uint8_t(e);
        for (int c = 0; c < 256; ++c) {
            for (int j = 0; j < 16; ++j) blk[1 + j] = uint8_t(c + j * 17);
            for (int i = 0; i < 32; i += (c % 16 ? 31 : 1))
                check(same(nc::mxfp4_value(blk, i), b70::ggml_elem::mxfp4(blk, i)), "mxfp4 value == ggml");
        }
    }
    check(same(nc::e8m0_half(0), 0x1p-128f) && same(nc::e8m0_half(1), 0x1p-127f) && same(nc::e8m0_half(2), 0x1p-126f),
          "E8M0 subnormal scales");
    check(same(nc::e8m0_half(128), 1.0f) && same(nc::e8m0_half(255), 0x1p127f), "E8M0 scale range");
    check(same(nc::mxfp4_code(8), 0.0f), "code 8 is +0");
    const float table[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (uint32_t c = 0; c < 16; ++c) check(same(nc::mxfp4_code(c), table[c]), "mxfp4 code table");
    // The kernels' decoder: the same values, but -0 for code 8. The bits below the nibble are other codes.
    for (uint32_t c = 0; c < 16; ++c)
        for (uint32_t below : {0u, 1u, 0x00400000u, 0x01C00000u, 0x05555555u, 0x0AAAAAAAu, 0x0FFFFFFFu})
            check(same(nc::mxfp4_code_top(c << 28 | below), c == 8 ? -0.0f : table[c]), "mxfp4 top-nibble decoder");
    for (float x : {1.0f, -1.0f, 0.0f, -0.0f, 0x1p-149f, -0x1p-149f}) {   // so a sum that starts at +0 stays +0
        const volatile float zero = 0.0f, code = nc::mxfp4_code_top(8u << 28), v = x;
        const float product = code * v, sum = zero + product;
        check(product == 0.0f && std::signbit(product) == !std::signbit(x), "code 8 times x is a signed zero");
        check(same(sum, 0.0f), "+0 + (-0 * x) is +0");
    }
}

template <int MT> void group_steps(int count, const std::vector<std::pair<int, int>>& want) {   // {step width, jobs used}
    const nc::ExpertGroup g{3, 100, count};
    std::vector<std::pair<int, int>> got;
    int at = g.job_start;
    nc::for_group<MT>(g, [&](auto n, int j0, int used) {
        static_assert(int(n) <= MT);
        check(j0 == at && used >= 1 && used <= int(n), "group step continues where the last one ended");
        at += used;
        got.emplace_back(int(n), used);
    });
    check(at == g.job_start + count, "group steps cover every job once");
    check(got == want, "group step widths");
}
void test_for_group() {
    using V = std::vector<std::pair<int, int>>;
    for (int n = 0; n <= 9; ++n) group_steps<1>(n, V(size_t(n), {1, 1}));
    const V two[] = {{}, {{1, 1}}, {{2, 2}}, {{2, 2}, {1, 1}}, {{2, 2}, {2, 2}}, {{2, 2}, {2, 2}, {1, 1}}, {{2, 2}, {2, 2}, {2, 2}},
                     {{2, 2}, {2, 2}, {2, 2}, {1, 1}}, {{2, 2}, {2, 2}, {2, 2}, {2, 2}}, {{2, 2}, {2, 2}, {2, 2}, {2, 2}, {1, 1}}};
    const V four[] = {{}, {{1, 1}}, {{2, 2}}, {{4, 3}}, {{4, 4}}, {{4, 4}, {1, 1}}, {{4, 4}, {2, 2}}, {{4, 4}, {4, 3}},
                      {{4, 4}, {4, 4}}, {{4, 4}, {4, 4}, {1, 1}}};
    const V eight[] = {{}, {{1, 1}}, {{2, 2}}, {{4, 3}}, {{4, 4}}, {{8, 5}}, {{8, 6}}, {{8, 7}}, {{8, 8}}, {{8, 8}, {1, 1}}};
    for (int n = 0; n <= 9; ++n) {
        group_steps<2>(n, two[n]);
        group_steps<4>(n, four[n]);
        group_steps<8>(n, eight[n]);
    }
}

// The policy of ExpertSlru written with containers: [probation, protected], most recent first.
struct SlowSlru {
    size_t n, protected_max;
    std::deque<int> list[2];
    std::map<int, int> slot;
    std::vector<int> pinned;
    uint64_t hits = 0, misses = 0, evictions = 0, overflow = 0;
    explicit SlowSlru(int slots) : n(size_t(slots)), protected_max(n / 2) {}
    void begin_chunk() { pinned.clear(); }
    int find(int key) {
        const auto it = slot.find(key);
        if (it == slot.end()) { ++misses; return -1; }
        ++hits;
        for (auto& l : list) std::erase(l, key);
        list[1].push_front(key);
        pinned.push_back(key);
        for (; list[1].size() > protected_max; list[1].pop_back()) list[0].push_front(list[1].back());
        return it->second;
    }
    int insert(int key) {
        int s = -1;
        if (slot.size() < n) {
            s = int(slot.size());
        } else {
            for (auto& l : list) {
                const auto cold = std::find_if(l.rbegin(), l.rend(), [&](int k) { return !std::count(pinned.begin(), pinned.end(), k); });
                if (cold == l.rend()) continue;
                s = slot.at(*cold);
                slot.erase(*cold);
                l.erase(std::next(cold).base());
                ++evictions;
                break;
            }
            if (s < 0) { ++overflow; return -1; }
        }
        slot[key] = s;
        list[0].push_front(key);
        pinned.push_back(key);
        return s;
    }
};

using Probe = nc::ExpertSlruProbe;
constexpr int slru_key(int layer, int expert) { return layer * nc::kExperts + expert; }

// One MoE step as the graph runs it: every hit first, then the misses. Returns the slot of each expert, -1 without one.
std::vector<int> slru_step(nc::ExpertSlru& c, int layer, const std::vector<int>& experts) {
    std::vector<int> slot(experts.size(), -1);
    c.begin_chunk();
    for (size_t i = 0; i < experts.size(); ++i) slot[i] = c.find(layer, experts[i]);
    bool full = false;
    for (size_t i = 0; i < experts.size(); ++i) {
        if (slot[i] >= 0) continue;
        slot[i] = c.insert(layer, experts[i]);
        check(!full || slot[i] < 0, "slru: once insert fails it fails for the rest of the chunk");
        full = slot[i] < 0;
    }
    // Nothing the chunk touched was evicted by it: every expert still has its slot, and no two share one.
    std::vector<int> used;
    for (size_t i = 0; i < experts.size(); ++i) {
        check(Probe::slot_of(c, slru_key(layer, experts[i])) == slot[i], "slru: pinned until the next chunk");
        if (slot[i] < 0) continue;
        check(slot[i] < c.slots() && Probe::pinned(c, slot[i]), "slru: valid pinned slot");
        used.push_back(slot[i]);
    }
    std::sort(used.begin(), used.end());
    check(std::adjacent_find(used.begin(), used.end()) == used.end(), "slru: one slot per expert");
    check(int(used.size()) == std::min(int(experts.size()), c.slots()), "slru: overflow only when every slot is pinned");
    check(Probe::consistent(c), "slru: list invariants");
    return slot;
}
std::vector<int> first_experts(int n) {
    std::vector<int> v(static_cast<size_t>(n));
    std::iota(v.begin(), v.end(), 0);
    return v;
}

void test_slru_against_slow(int slots) {
    nc::ExpertSlru c(slots);
    SlowSlru slow(slots);
    check(c.slots() == slots && c.resident() == 0 && Probe::consistent(c), "slru: starts empty");
    const int chunks = slots >= 511 ? 120 : 400;
    std::vector<int> all = first_experts(nc::kExperts);
    for (int step = 0; step < chunks; ++step) {
        // A small cache sees few experts and stays on a layer for a while, so that it hits. Every eighth chunk uses all 512.
        const int layer = slots < 8 ? step / 16 % 3 : step % (slots > 512 ? nc::kMoeLayers : 3);
        const int range = slots < 8 ? slots + 1 : nc::kExperts;
        const int count = step % 8 == 7 ? nc::kExperts : 1 + int(rng() % unsigned(range));
        std::shuffle(all.begin(), all.begin() + (count > range ? nc::kExperts : range), rng);
        c.begin_chunk();
        slow.begin_chunk();
        std::vector<int> missing;
        for (int i = 0; i < count; ++i) {
            const int got = c.find(layer, all[size_t(i)]);
            check(got == slow.find(slru_key(layer, all[size_t(i)])), "slru == slow model: find");
            if (got < 0) missing.push_back(all[size_t(i)]);
        }
        check(Probe::consistent(c), "slru: invariants after find");
        for (int e : missing) check(c.insert(layer, e) == slow.insert(slru_key(layer, e)), "slru == slow model: insert");
        check(Probe::consistent(c), "slru: invariants after insert");
        for (int seg = 0; seg < 2; ++seg)
            check(Probe::keys(c, seg) == std::vector<int>(slow.list[seg].begin(), slow.list[seg].end()), "slru == slow model: order");
    }
    const auto& s = c.stats();
    check(s.hits == slow.hits && s.misses == slow.misses && s.evictions == slow.evictions && s.overflow == slow.overflow,
          "slru == slow model: stats");
    check(slots == 0 || (s.hits > 0 && c.resident() == slots), "slru: the walk hits and fills the cache");
    check((s.overflow > 0) == (slots < nc::kExperts), "slru: overflow needs fewer slots than experts in a chunk");
}

void test_slru(int slots) {
    test_slru_against_slow(slots);
    const std::vector<int> all = first_experts(nc::kExperts);   // M = 64 uses 640 (row, expert) pairs: up to 512 experts
    nc::ExpertSlru c(slots);
    const int resident = std::min(slots, nc::kExperts);
    slru_step(c, 0, all);
    check(c.resident() == resident && c.stats().overflow == uint64_t(nc::kExperts - resident), "slru: 512 experts in one chunk");
    const auto again = slru_step(c, 0, all);
    check(std::count_if(again.begin(), again.end(), [](int s) { return s >= 0; }) == resident, "slru: still resident");
    // Half of layer 0 hit, then as many other experts as fit: the hits survive although they are the oldest.
    if (slots >= 512) {
        c = nc::ExpertSlru(512);
        slru_step(c, 0, all);
        c.begin_chunk();
        std::array<int, 256> kept;
        for (int e = 0; e < 256; ++e) kept[size_t(e)] = c.find(0, e);
        for (int e = 0; e < 256; ++e) check(c.insert(1, e) >= 0, "slru: unpinned slots are free to take");
        check(c.insert(1, 256) == -1, "slru: every slot is pinned now");
        for (int e = 0; e < 256; ++e) check(Probe::slot_of(c, slru_key(0, e)) == kept[size_t(e)], "slru: hits survive the inserts");
        check(Probe::consistent(c), "slru: invariants after pinned eviction");
    }
    // Overflow changes nothing but its counter, and the next chunk can evict again.
    c = nc::ExpertSlru(slots);
    c.begin_chunk();
    for (int k = 0; k < slots; ++k) check(c.insert(k / nc::kExperts, k % nc::kExperts) == k, "slru: slots fill in order");
    const auto before = Probe::keys(c, 0);
    for (int i = 0; i < 3; ++i) check(c.insert(27, i) == -1, "slru: overflow");
    check(c.stats().overflow == 3 && c.stats().evictions == 0 && Probe::keys(c, 0) == before && Probe::consistent(c),
          "slru: overflow is a no-op");
    c.begin_chunk();
    check(c.insert(27, 0) == (slots ? 0 : -1), "slru: the coldest slot goes first in the next chunk");
    // The chunk counter wraps: a slot pinned in chunk 1 is not pinned in the chunk that is numbered 1 again.
    c = nc::ExpertSlru(slots);
    check(Probe::epoch(c) == 1, "slru: first epoch");
    for (int k = 0; k < slots; ++k) c.insert(k / nc::kExperts, k % nc::kExperts);
    Probe::set_epoch(c, UINT32_MAX - 1);
    c.begin_chunk();
    check(Probe::epoch(c) == UINT32_MAX, "slru: last epoch");
    if (slots) check(c.find(0, 0) == 0 && Probe::pinned(c, 0), "slru: pinned in the last epoch");
    c.begin_chunk();
    check(Probe::epoch(c) == 1, "slru: 0 is skipped");
    for (int s = 0; s < slots; ++s) check(!Probe::pinned(c, s), "slru: nothing stays pinned across the wrap");
    slru_step(c, 5, all);
    // A step that failed after its slots were assigned: clear() forgets them all, and the cache works as a new one.
    slru_step(c, 6, all);
    const auto stats = c.stats();
    c.clear();
    check(c.slots() == slots && c.resident() == 0 && c.protected_count() == 0 && Probe::consistent(c), "slru: clear() empties");
    check(c.stats().hits == stats.hits && c.stats().misses == stats.misses, "slru: clear() keeps the statistics");
    for (int k = 0; k < nc::ExpertSlru::kMaxSlots; ++k) check(Probe::slot_of(c, k) == -1, "slru: no expert survives clear()");
    nc::ExpertSlru fresh(slots);
    for (int layer : {6, 5, 6}) check(slru_step(c, layer, all) == slru_step(fresh, layer, all), "slru: a cleared cache is a new cache");
}
void test_slru_all() {
    for (int slots : {0, 1, 2, 3, 4, 5, 511, 512, 7500}) test_slru(slots);
    check(nc::ExpertSlru(-1).slots() == 0 && nc::ExpertSlru(1 << 20).slots() == nc::ExpertSlru::kMaxSlots, "slru: size is clamped");
    // Explicit 1/2 protected / 1/2 probation cap (Wave #821): hitting all slots caps protected at slots / 2.
    for (int slots : {512, 7116}) {
        nc::ExpertSlru c(slots);
        c.begin_chunk();
        for (int k = 0; k < slots; ++k) check(c.insert(k / nc::kExperts, k % nc::kExperts) == k, "slru half: fill");
        for (int k = 0; k < slots; ++k) {
            if (k % 256 == 0) c.begin_chunk();
            check(c.find(k / nc::kExperts, k % nc::kExperts) >= 0, "slru half: hit all");
        }
        check(c.protected_count() == slots / 2 && Probe::consistent(c), "slru half: protected capped at slots / 2");
    }
}

void test_expert() {
    check(nc::kUpRowBytes == b70::ggml_row_bytes(b70::GGML_MXFP4, 768) && nc::kDownRowBytes == b70::ggml_row_bytes(b70::GGML_MXFP4, 4096),
          "expert row bytes");
    check(nc::kExpertBytes * 512 * 28 == 47915728896ull, "28 expert banks = 44.625 GiB");
    std::vector<uint8_t> up(nc::kUpBytes), down(nc::kDownBytes);
    for (auto* v : {&up, &down})
        for (size_t i = 0; i < v->size(); ++i) (*v)[i] = i % 17 ? uint8_t(rng()) : uint8_t(119 + rng() % 4);
    const auto x = noise(768, 0.2f);
    std::vector<float> y(768);
    nc::ref::expert(up.data(), down.data(), x.data(), y.data());
    std::vector<double> h(4096);
    for (int i = 0; i < 4096; ++i) {
        double s = 0;
        for (int k = 0; k < 768; ++k) s += double(b70::ggml_elem::mxfp4(&up[size_t(i) * nc::kUpRowBytes + k / 32 * 17], k % 32)) * x[k];
        const double t = s > 0 ? 16 * std::tanh(s / 16) : 0;
        h[i] = t * t;
    }
    for (int i = 0; i < 768; i += 7) {
        double s = 0, mag = 0;
        for (int k = 0; k < 4096; ++k) {
            const double v = double(b70::ggml_elem::mxfp4(&down[size_t(i) * nc::kDownRowBytes + k / 32 * 17], k % 32)) * h[k];
            s += v;
            mag += std::fabs(v);
        }
        check(std::fabs(y[i] - s) <= 1e-5 * mag, "expert up -> relu2 -> down");
    }
    // Scale byte 0xFF is 2^127, not NaN: one code-1 weight in each matrix, all other codes zero.
    check(same(nc::e8m0_half(0xFF), 0x1p127f), "E8M0 0xFF is 2^127");
    std::fill(up.begin(), up.end(), uint8_t(0));
    std::fill(down.begin(), down.end(), uint8_t(0));
    for (auto* v : {&up, &down})
        for (size_t i = 0; i < v->size(); i += nc::kMxfp4Block) (*v)[i] = 0xFF;
    up[1] = down[1] = 0x01;
    std::vector<float> x1(768, 1.0f);
    x1[0] = 0x1p-127f;   // subnormal: 2^-127 * 2^127 = 1
    nc::ref::expert(up.data(), down.data(), x1.data(), y.data());
    check(same(y[0], nc::clamped_relu2(1.0f) * 0x1p127f) && std::isfinite(y[0]), "expert with scale 0xFF");
    check(std::all_of(y.begin() + 1, y.end(), [](float v) { return v == 0.0f; }), "scale 0xFF times code 0 is 0");
    const auto ys = noise(20 * 768), w = noise(20);
    std::vector<float> out(2 * 768);
    nc::ref::expert_sum(ys.data(), w.data(), out.data(), 2);
    for (int m = 0; m < 2; ++m)
        for (int i = 0; i < 768; i += 31) {
            double s = 0;
            for (int r = 0; r < 10; ++r) s += double(w[m * 10 + r]) * ys[size_t(m * 10 + r) * 768 + i];
            check(near(out[size_t(m) * 768 + i], s, 1e-5, 1e-5), "weighted expert sum");
        }
}

struct TempFile {   // removed on every way out
    std::string path;
    explicit TempFile(std::string p) : path(std::move(p)) {}
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile() { std::remove(path.c_str()); }
};

// finalize_config(): block 0 has no KV heads and no experts, so the scalars must come from the first non-zero entry.
void test_config() {
    std::string f;
    auto pod = [&](auto v) { f.append(reinterpret_cast<const char*>(&v), sizeof v); };
    auto str = [&](const std::string& s) { pod(uint64_t(s.size())); f += s; };
    auto ints = [&](const std::string& k, std::initializer_list<uint32_t> v) {
        str(k); pod(uint32_t(9)); pod(uint32_t(4)); pod(uint64_t(v.size()));
        for (uint32_t x : v) pod(x);
    };
    auto u32 = [&](const std::string& k, uint32_t v) { str(k); pod(uint32_t(4)); pod(v); };
    f = "GGUF";
    pod(uint32_t(3)); pod(uint64_t(1)); pod(uint64_t(7));
    str("general.architecture"); pod(uint32_t(8)); str("nemochonk");
    u32("nemochonk.block_count", 5);
    u32("nemochonk.embedding_length", 3072);
    u32("nemochonk.attention.head_count", 16);
    ints("nemochonk.feed_forward_length", {0, 0, 0, 0, 12288});
    ints("nemochonk.expert_feed_forward_length", {0, 0, 4096, 4096, 0});
    ints("nemochonk.attention.head_count_kv", {0, 0, 0, 1, 0});
    str("output_norm.weight"); pod(uint32_t(1)); pod(uint64_t(1)); pod(uint32_t(0)); pod(uint64_t(0));
    f.resize((f.size() + 31) / 32 * 32 + 32);
    const TempFile file("/tmp/test_nemochonk_cfg_" + std::to_string(::getpid()) + ".gguf");
    std::ofstream(file.path, std::ios::binary) << f;
    {
        const b70::GGUFFile g(file.path);
        check(g.cfg.n_ff == 12288 && g.cfg.expert_ff_len == 4096 && g.cfg.n_kv_heads == 1, "first non-zero array entries");
        check(g.cfg.layer_kv_heads == std::vector<int>{0, 0, 0, 1, 0}, "per-block KV heads kept");
    }
}
} // namespace

int main() {
    try {   // caught here so that every destructor runs
        test_scalars();
        test_clamped_relu2();
        test_hc();
        test_norms();
        test_gdp();
        test_f16();
        test_attention();
        test_dsa();
        test_indexer_proj();
        test_router();
        test_router_non_finite();
        test_mxfp4();
        test_for_group();
        test_slru_all();
        test_expert();
        test_config();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        ++failures;
    }
    std::printf("NEMOCHONK_OPS_CPU_%s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
