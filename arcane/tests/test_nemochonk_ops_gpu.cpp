// GPU tests of the NemoChonk core + raw MoE kernels (B70_NEMOCHONK_CORE_ONLY): every kernel against its plain C++
// reference, compared bit for bit. Includes ONLY nemochonk_ops.hpp, so the ahead-of-time build stays small (22 kernels).
// The xetile16 pack/scatter/argument checks live in test_nemochonk_mxfp4_xetile16_gpu.cpp (B70_NEMOCHONK_XETILE16_ONLY).
//
// From arcane/, card 0:
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -Wall -Wextra -Werror -Wno-overriding-option
//        -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//        tests/test_nemochonk_ops_gpu.cpp -o /tmp/test_nemochonk_ops_gpu
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 timeout 120 /tmp/test_nemochonk_ops_gpu
// Spill check of the built images (expect spills=0 priv=0 tb=0):
//   python3 -B tests/arcane_zeinfo.py /tmp/test_nemochonk_ops_gpu
#define B70_NEMOCHONK_CORE_ONLY 1
#include "../src/models/nemochonk_ops.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc = b70::nemochonk;
namespace {
int checks = 0, failures = 0;
std::mt19937 rng(20261228);

std::vector<float> noise(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

template <class T> void expect(const std::vector<T>& got, const std::vector<T>& want, const std::string& what) {
    ++checks;
    size_t bad = got.size() == want.size() ? 0 : 1, first = 0;
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i)
        if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0 && bad++ == 0) first = i;
    if (!bad) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s: %zu of %zu words differ, first at %zu\n", what.c_str(), bad, want.size(), first);
}

void require(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

// Device arrays that live as long as one test.
struct Card {
    sycl::queue& q;
    std::vector<void*> owned;
    explicit Card(sycl::queue& q_) : q(q_) {}
    Card(const Card&) = delete;
    ~Card() {
        q.wait();
        for (void* p : owned) sycl::free(p, q);
    }
    template <class T> T* put(const std::vector<T>& v) {
        T* p = sycl::malloc_device<T>(v.size(), q);
        if (!p) throw std::runtime_error("device allocation failed");
        owned.push_back(p);
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
        return p;
    }
    template <class T> T* room(size_t n) { return put(std::vector<T>(n)); }
    template <class T> std::vector<T> get(const T* p, size_t n) {
        std::vector<T> v(n);
        q.memcpy(v.data(), p, n * sizeof(T)).wait_and_throw();
        return v;
    }
};

void test_streams(sycl::queue& q, int M) {
    constexpr int D = nc::kEmbd;
    Card c(q);
    const std::string at = " M=" + std::to_string(M);
    const auto embd = noise(size_t(M) * D), u = noise(size_t(M) * D), mix = noise(9), w = noise(3), norm = noise(D);
    std::vector<float> s(size_t(M) * 3 * D), out(size_t(M) * D);
    float* ds = c.room<float>(s.size());
    nc::launch_hc_init(q, c.put(embd), ds, M, D);
    nc::ref::hc_init(embd.data(), s.data(), M, D);
    expect(c.get(ds, s.size()), s, "hc init" + at);
    s = noise(s.size());
    ds = c.put(s);
    float* d_out = c.room<float>(out.size());
    nc::launch_hc_read_norm(q, ds, c.put(w), c.put(norm), d_out, M, D, nc::kRmsEps);
    nc::ref::hc_read_norm(s.data(), w.data(), norm.data(), out.data(), M, D, nc::kRmsEps);
    expect(c.get(d_out, out.size()), out, "hc read norm" + at);
    nc::launch_hc_write(q, ds, c.put(mix), c.put(w), c.put(u), M, D);
    nc::ref::hc_write(s.data(), mix.data(), w.data(), u.data(), M, D);
    expect(c.get(ds, s.size()), s, "hc write" + at);
}

void test_simple(sycl::queue& q, int M) {
    Card c(q);
    const std::string at = " M=" + std::to_string(M);
    for (int n : {nc::kDsaDim, nc::kLatent, nc::kEmbd}) {
        const auto x = noise(size_t(M) * n, 3.0f), w = noise(n), b = noise(n);
        std::vector<float> y(x.size());
        float *dx = c.put(x), *dw = c.put(w), *dy = c.room<float>(y.size());
        nc::launch_layer_norm(q, dx, dw, c.put(b), dy, M, n, nc::kLnEps);
        for (int m = 0; m < M; ++m)
            nc::ref::layer_norm(&x[size_t(m) * n], w.data(), b.data(), &y[size_t(m) * n], n, nc::kLnEps);
        expect(c.get(dy, y.size()), y, "layer norm " + std::to_string(n) + at);
        nc::launch_rms_norm(q, dx, dw, dx, M, n, nc::kRmsEps);   // in place, as the routed norm runs
        for (int m = 0; m < M; ++m) nc::ref::rms_norm(&x[size_t(m) * n], w.data(), &y[size_t(m) * n], n, nc::kRmsEps);
        expect(c.get(dx, y.size()), y, "rms norm " + std::to_string(n) + at);
    }
    auto x = noise(size_t(M) * 1000 + 3, 12.0f);   // not a multiple of the work-group; reaches the saturated range
    const auto b = noise(x.size());
    x[0] = 0.0f; x[1] = -0.0f; x[2] = 1e30f; x[3] = -1e30f; x[4] = 1e-40f;
    float *dx = c.put(x), *dsum = c.room<float>(x.size());
    nc::launch_add(q, dx, c.put(b), dsum, x.size());
    auto sum = x;
    for (size_t i = 0; i < x.size(); ++i) sum[i] = x[i] + b[i];
    expect(c.get(dsum, x.size()), sum, "add" + at);
    nc::launch_relu2(q, dx, x.size());
    for (auto& v : x) v = nc::clamped_relu2(v);
    expect(c.get(dx, x.size()), x, "clamped relu2" + at);
    const int n = 100, pitch = 333;
    const auto part = noise(size_t(M) * n);
    std::vector<float> wide(size_t(M) * pitch, 7.0f);
    float* dwide = c.put(wide);
    nc::launch_place_columns(q, c.put(part), dwide + 50, M, n, pitch);
    for (int m = 0; m < M; ++m) std::copy_n(&part[size_t(m) * n], n, &wide[size_t(m) * pitch + 50]);
    expect(c.get(dwide, wide.size()), wide, "place columns" + at);
    std::vector<float> all(65536);
    for (uint32_t h = 0; h < 65536; ++h) all[h] = nc::f16_to_f32(uint16_t(h)) * 1.00037f;   // rounds, NaN excluded below
    for (auto& v : all) if (v != v) v = 0.0f;
    std::vector<uint16_t> cache(all.size() + 256, 9);
    uint16_t* dcache = c.put(cache);
    nc::launch_append_f16(q, c.put(all), dcache, 1, 256, 256);
    nc::ref::append_f16(all.data(), cache.data(), 1, 256, 256);
    expect(c.get(dcache, cache.size()), cache, "f16 append");
}

void test_gdp(sycl::queue& q, int M) {
    Card c(q);
    const std::string at = " M=" + std::to_string(M);
    const size_t C = nc::kGdpChannels, I = nc::kGdpInner;
    const auto conv = noise(C * 4), dt = noise(24), norm = noise(I);
    auto a = noise(24), state = noise(3 * C), S = noise(nc::kGdpStateElems, 0.1f);
    for (auto& v : a) v = -std::fabs(v);
    float *dstate = c.put(state), *dS = c.put(S), *dconv = c.put(conv), *ddt = c.put(dt), *da = c.put(a), *dn = c.put(norm);
    std::vector<float> mixed(size_t(M) * C), out(size_t(M) * I);
    float *dmixed = c.room<float>(mixed.size()), *dout = c.room<float>(out.size());
    for (int step = 0; step < 2; ++step) {   // the second step runs on the rolled-over state
        const auto raw = noise(size_t(M) * C), beta = noise(size_t(M) * 72), alpha = noise(size_t(M) * 24), gate = noise(size_t(M) * I);
        nc::launch_gdp_prepare(q, c.put(raw), dstate, dconv, dmixed, M);
        nc::ref::gdp_conv(raw.data(), state.data(), conv.data(), mixed.data(), M, nc::kGdpChannels);
        nc::ref::gdp_l2_norm(mixed.data(), M);
        expect(c.get(dmixed, mixed.size()), mixed, "gdp conv + l2 norm" + at);
        expect(c.get(dstate, state.size()), state, "gdp conv state" + at);
        nc::launch_gdp_recurrence(q, dmixed, c.put(beta), c.put(alpha), ddt, da, dS, dout, M);
        nc::ref::gdp_recurrence(mixed.data(), beta.data(), alpha.data(), dt.data(), a.data(), S.data(), out.data(), M);
        expect(c.get(dout, out.size()), out, "gdp recurrence" + at);
        expect(c.get(dS, S.size()), S, "gdp state" + at);
        nc::launch_gdp_gate_norm(q, dout, c.put(gate), dn, M);
        nc::ref::gdp_gate_norm(out.data(), gate.data(), norm.data(), M);
        expect(c.get(dout, out.size()), out, "gdp gate + norm" + at);
    }
}

void test_attention(sycl::queue& q, int pos, int M, bool ties) {
    Card c(q);
    const std::string at = " pos=" + std::to_string(pos) + " M=" + std::to_string(M) + (ties ? " ties" : "");
    const int n = pos + M;
    const size_t stride = size_t(n) + 5, topk = nc::kDsaTopK;
    std::vector<uint16_t> K(size_t(n) * 256), V(K.size()), ik(size_t(n) * 128);
    nc::ref::append_f16(noise(K.size()).data(), K.data(), 0, n, 256);
    nc::ref::append_f16(noise(V.size()).data(), V.data(), 0, n, 256);
    nc::ref::append_f16(noise(ik.size()).data(), ik.data(), 0, n, 128);
    if (ties)   // few distinct keys
        for (size_t t = 0; t < size_t(n); ++t) std::copy_n(&ik[(t % 5) * 128], 128, &ik[t * 128]);
    const auto Q = noise(size_t(M) * 4096), iq = noise(size_t(M) * 512), iw = noise(size_t(M) * 4);
    std::vector<int32_t> idx(size_t(M) * topk, -1);
    int32_t* didx = c.put(idx);
    if (n > nc::kDsaTopK) {
        std::vector<float> score(size_t(M) * stride, 0.0f);
        float* dscore = c.put(score);
        nc::launch_dsa_select(q, c.put(iq), c.put(iw), c.put(ik), dscore, didx, stride, pos, M);
        for (int m = 0; m < M; ++m) {
            float* s = &score[size_t(m) * stride];
            nc::ref::dsa_scores(&iq[size_t(m) * 512], &iw[size_t(m) * 4], ik.data(), s, pos + m + 1);
            if (pos + m + 1 > nc::kDsaTopK) nc::ref::dsa_topk(s, pos + m + 1, nc::kDsaTopK, &idx[size_t(m) * topk]);
        }
        expect(c.get(dscore, score.size()), score, "dsa scores" + at);
        expect(c.get(didx, idx.size()), idx, "dsa top-2048" + at);
    }
    std::vector<float> out(Q.size());
    float* dout = c.room<float>(out.size());
    nc::launch_mqa(q, c.put(Q), c.put(K), c.put(V), didx, dout, pos, M);
    nc::ref::mqa(Q.data(), K.data(), V.data(), idx.data(), out.data(), pos, M);
    expect(c.get(dout, out.size()), out, "mqa" + at);
}

void test_indexer_proj(sycl::queue& q, int M) {
    const size_t K = nc::kEmbd, N = nc::kDsaHeads;
    auto w = noise(N * K), x = noise(size_t(M) * K, 2.0f);
    for (int round = 0; round < 3; ++round) {   // normal; subnormal inputs; normal inputs with subnormal products
        Card c(q);
        if (round == 1) {
            for (auto& v : w) v = float(int(rng() % 7) - 3);
            for (auto& v : x) v = std::ldexp(float(int(rng() % 401) - 200), -149);
        } else if (round == 2) {
            w = noise(w.size(), 1e-20f);
            x = noise(x.size(), 1e-20f);
        }
        std::vector<float> y(size_t(M) * N);
        float* dy = c.room<float>(y.size());
        nc::launch_indexer_proj(q, c.put(w), c.put(x), dy, M);
        nc::ref::indexer_proj(w.data(), x.data(), y.data(), M);
        const std::string at = " round=" + std::to_string(round) + " M=" + std::to_string(M);
        expect(c.get(dy, y.size()), y, "indexer projection" + at);
        if (round) require(std::any_of(y.begin(), y.end(), [](float v) { return v != 0.0f && std::fabs(v) < FLT_MIN; }),
                           "indexer projection reaches subnormals" + at);
    }
}

void test_route_non_finite(sycl::queue& q, int M) {
    const auto logits = noise(size_t(M) * 512), bias = noise(512, 0.2f);
    const size_t J = size_t(M) * 10;
    auto run = [&](const std::vector<float>& l, const std::vector<float>& b, int bad_from, const std::string& what) {
        Card c(q);
        std::vector<int32_t> ids(J);
        std::vector<float> w(J);
        int32_t* di = c.put(std::vector<int32_t>(J, 77));
        float* dw = c.put(std::vector<float>(J, 77.0f));
        nc::launch_route(q, c.put(l), c.put(b), di, dw, M);
        nc::ref::route(l.data(), b.data(), ids.data(), w.data(), M);
        const auto gi = c.get(di, J);
        const auto gw = c.get(dw, J);
        expect(gi, ids, "route ids, " + what);
        expect(gw, w, "route weights, " + what);
        bool ok = true;
        for (size_t j = 0; j < J; ++j)
            ok = ok && (int(j / 10) >= bad_from ? gi[j] == -1 && gw[j] == 0.0f : gi[j] >= 0 && gi[j] < 512);
        require(ok, "route rejects exactly the bad rows, " + what);
    };
    const std::string at = " M=" + std::to_string(M);
    for (int e : {0, 63, 64, 511}) {
        auto l = logits;
        l[size_t(M - 1) * 512 + e] = NAN;
        run(l, bias, M - 1, "NaN logit" + at);
        for (float v : {NAN, INFINITY, -INFINITY}) {
            auto b = bias;
            b[size_t(e)] = v;
            run(logits, b, 0, "non-finite bias" + at);
        }
    }
    run(std::vector<float>(logits.size(), NAN), bias, 0, "all NaN" + at);
    auto l = logits;   // finite sigmoids: still a valid ranking
    l[3] = INFINITY;
    l[4] = -INFINITY;
    run(l, bias, M, "infinite logits" + at);
}

// Scale byte 0xFF is 2^127, not NaN: one code-1 weight in each matrix, all other codes zero.
void test_expert_scale_ff(sycl::queue& q) {
    Card c(q);
    std::vector<uint8_t> stage(nc::kExpertBytes, 0);
    for (size_t i = 0; i < stage.size(); i += nc::kMxfp4Block) stage[i] = 0xFF;
    stage[1] = stage[nc::kUpBytes + 1] = 0x01;
    std::vector<float> x(nc::kLatent, 1.0f), y(nc::kLatent);
    x[0] = 0x1p-127f;
    float *dh = c.room<float>(nc::kExpertFF), *dy = c.room<float>(y.size());
    nc::launch_experts(q, c.put(stage), c.put(std::vector<nc::ExpertJob>{{0, 0, 0}}), 1, c.put(x), dh, dy);
    nc::ref::expert(stage.data(), stage.data() + nc::kUpBytes, x.data(), y.data());
    expect(c.get(dy, y.size()), y, "expert with scale 0xFF");
    require(y[0] == nc::clamped_relu2(1.0f) * nc::e8m0_half(0xFF) && std::isfinite(y[0]) && y[1] == 0.0f, "scale 0xFF value");
}

void test_moe(sycl::queue& q, int M) {
    Card c(q);
    const std::string at = " M=" + std::to_string(M);
    const size_t J = size_t(M) * 10;
    auto logits = noise(size_t(M) * 512);
    const auto bias = noise(512, 0.2f);
    std::fill_n(logits.begin(), 512, 0.5f);
    for (int round = 0; round < 2; ++round) {   // round 1: no bias, so row 0 is one 512-way tie
        const auto b = round ? std::vector<float>(512, 0.0f) : bias;
        std::vector<int32_t> ids(J);
        std::vector<float> w(J);
        int32_t* di = c.room<int32_t>(J);
        float* dw = c.room<float>(J);
        nc::launch_route(q, c.put(logits), c.put(b), di, dw, M);
        nc::ref::route(logits.data(), b.data(), ids.data(), w.data(), M);
        expect(c.get(di, J), ids, "route ids" + at);
        expect(c.get(dw, J), w, "route weights" + at);
    }
    // Two experts, the second with subnormal (0, 1) and very large scales; odd blocks are unaligned by layout.
    std::vector<uint8_t> stage(2 * nc::kExpertBytes);
    for (size_t i = 0; i < stage.size(); ++i) {
        const uint8_t r = uint8_t(rng());
        stage[i] = i % nc::kMxfp4Block ? r : i < nc::kExpertBytes ? uint8_t(118 + r % 6) : (r % 8 ? uint8_t(116 + r % 8) : uint8_t(r / 8 % 2));
    }
    const auto x = noise(size_t(M) * nc::kLatent, 0.3f), w = noise(J);
    std::vector<nc::ExpertJob> jobs;
    for (int m = 0; m < M; ++m)
        for (int e = 0; e < 2; ++e) jobs.push_back({m, e, m * 10 + (e ? 7 : 2)});
    std::vector<float> y(J * nc::kLatent, 0.0f), sum(size_t(M) * nc::kLatent);
    float *dy = c.put(y), *dh = c.room<float>(jobs.size() * nc::kExpertFF), *dsum = c.room<float>(sum.size());
    nc::launch_experts(q, c.put(stage), c.put(jobs), int(jobs.size()), c.put(x), dh, dy);
    for (const auto& j : jobs) {
        const uint8_t* e = stage.data() + size_t(j.slot) * nc::kExpertBytes;
        nc::ref::expert(e, e + nc::kUpBytes, &x[size_t(j.row) * nc::kLatent], &y[size_t(j.out) * nc::kLatent]);
    }
    expect(c.get(dy, y.size()), y, "mxfp4 experts" + at);
    nc::launch_expert_sum(q, dy, c.put(w), dsum, M);
    nc::ref::expert_sum(y.data(), w.data(), sum.data(), M);
    expect(c.get(dsum, sum.size()), sum, "expert sum" + at);
}

} // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}});
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        for (int M : {1, 2, 3, 9, 64}) {   // 64 = the largest chunk of the graph
            test_streams(q, M);
            test_simple(q, M);
            test_gdp(q, M);
            test_indexer_proj(q, M);
            test_route_non_finite(q, M);
            test_moe(q, M);
        }
        test_expert_scale_ff(q);
        test_attention(q, 0, 1, false);
        test_attention(q, 0, 70, false);
        test_attention(q, nc::kDsaTopK - 2, 4, false);   // dense and sparse rows in one chunk
        test_attention(q, nc::kDsaTopK - 32, 64, false);
        test_attention(q, 5000, 2, false);
        test_attention(q, 3000, 2, true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        ++failures;
    }
    std::printf("NEMOCHONK_OPS_GPU_%s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
