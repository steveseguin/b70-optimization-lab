// arcane/tests/test_minimax_h3_m1_cpu.cpp — Wave-59B host-only gate for the MiniMax-H3 INT8 ConvRot text encoder math.
//
// Compile/run (pure host, ASan + UBSan, no SYCL, no GPU, no environment reads):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models
//     arcane/tests/test_minimax_h3_m1_cpu.cpp -o /tmp/test_minimax_h3_m1_cpu && /tmp/test_minimax_h3_m1_cpu

#include "minimax_h3_te.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace te = b70::minimax_h3;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& label, const std::string& detail = "") {
    ++g_checks;
    if (ok) {
        std::cout << "  PASS  " << label;
        if (!detail.empty()) std::cout << "  (" << detail << ")";
        std::cout << '\n';
    } else {
        ++g_failures;
        std::cout << "  FAIL  " << label;
        if (!detail.empty()) std::cout << "  (" << detail << ")";
        std::cout << '\n';
    }
}

template <class Fn>
bool throws_std(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

// Explicit Kronecker construction of A4^(x4) / 16 with A4[i][j] = (i + j == 3) ? -1 : +1 (independent of butterfly code).
std::vector<double> explicit_r256() {
    std::vector<double> a4(16, 1.0);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            a4[static_cast<size_t>(i * 4 + j)] = (i + j == 3) ? -1.0 : 1.0;

    std::vector<double> cur{1.0};
    size_t dim = 1;
    for (int k = 0; k < 4; ++k) {
        std::vector<double> next(dim * 4 * dim * 4, 0.0);
        for (size_t i = 0; i < dim; ++i)
            for (size_t j = 0; j < dim; ++j)
                for (size_t a = 0; a < 4; ++a)
                    for (size_t b = 0; b < 4; ++b)
                        next[(i * 4 + a) * (dim * 4) + (j * 4 + b)] = cur[i * dim + j] * a4[a * 4 + b];
        cur = std::move(next);
        dim *= 4;
    }
    for (double& v : cur) v /= 16.0;
    return cur;
}

std::vector<float> explicit_fwht_ref(const std::vector<double>& r, const float* in, size_t blocks) {
    std::vector<float> out(blocks * 256, 0.0f);
    for (size_t b = 0; b < blocks; ++b)
        for (int i = 0; i < 256; ++i) {
            double s = 0.0;
            for (int j = 0; j < 256; ++j) s += static_cast<double>(in[b * 256 + j]) * r[static_cast<size_t>(i) * 256 + j];
            out[b * 256 + i] = static_cast<float>(s);
        }
    return out;
}

uint64_t bf16_bits(const std::vector<uint16_t>& v) {
    uint64_t h = 1469598103934665603ULL;
    for (uint16_t u : v) {
        h ^= u & 0xFFu;
        h *= 1099511628211ULL;
        h ^= u >> 8;
        h *= 1099511628211ULL;
    }
    return h;
}

bool all_bf16_finite(const std::vector<uint16_t>& v, size_t* nan_inf_out = nullptr) {
    size_t bad = 0;
    for (uint16_t u : v)
        if ((u & 0x7F80u) == 0x7F80u) ++bad;
    if (nan_inf_out) *nan_inf_out = bad;
    return bad == 0;
}

double rel_l2_f32_vs_bf16(const std::vector<float>& a, const std::vector<uint16_t>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]), y = static_cast<double>(b70::kernels::video::bf16_to_f32(b[i]));
        num += (x - y) * (x - y);
        den += x * x;
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Independent FP32 oracle built directly from the checkpoint math equations and the explicit 256x256 R_256 matrix.
// Uses BF16 rounding only on Q/K/V/O/MLP linear outputs as BF16 GEMMs do, but applies rotation by explicit matrix multiply
// and attention in plain FP32 softmax (no online softmax), catching wiring/direction errors.
std::vector<float> independent_oracle(const te::minimax_h3_te_config& c, const te::minimax_h3_te_weights& w,
                                     const std::vector<int64_t>& ids, const std::vector<double>& r) {
    namespace vid = b70::kernels::video;
    const int t_count = static_cast<int>(ids.size());
    const int d = c.hidden, hd = c.head_dim, qd = c.heads * hd;
    auto to_f = [](const uint16_t* p, size_t n) {
        std::vector<float> o(n);
        for (size_t i = 0; i < n; ++i) o[i] = vid::bf16_to_f32(p[i]);
        return o;
    };
    auto rms = [&](const std::vector<float>& in, int rows, int dim, const std::vector<float>& g) {
        std::vector<float> out(static_cast<size_t>(rows) * dim);
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int j = 0; j < dim; ++j) ss += double(in[r * dim + j]) * in[r * dim + j];
            const double inv = 1.0 / std::sqrt(ss / dim + c.rms_eps);
            for (int j = 0; j < dim; ++j)
                out[r * dim + j] = vid::bf16_to_f32(vid::f32_to_bf16(static_cast<float>(in[r * dim + j] * inv) * g[j]));
        }
        return out;
    };
    auto rot = [&](const std::vector<float>& x, int cols) {
        std::vector<float> out(x.size(), 0.0f);
        for (int t = 0; t < t_count; ++t)
            for (int g = 0; g < cols / 256; ++g)
                for (int i = 0; i < 256; ++i) {
                    double s = 0.0;
                    for (int k = 0; k < 256; ++k)
                        s += double(x[static_cast<size_t>(t) * cols + g * 256 + k]) * r[i * 256 + k];
                    out[static_cast<size_t>(t) * cols + g * 256 + i] = static_cast<float>(s);
                }
        // Round rotated activations to BF16 just as the BF16 graph does before the GEMM.
        for (float& v : out) v = vid::bf16_to_f32(vid::f32_to_bf16(v));
        return out;
    };
    auto linear = [&](const std::vector<float>& xr, const te::TeInt8Linear& l) {
        const int n = l.out_features, kdim = l.in_features;
        std::vector<float> y(static_cast<size_t>(t_count) * n, 0.0f);
        for (int t = 0; t < t_count; ++t)
            for (int o = 0; o < n; ++o) {
                double s = 0.0;
                for (int k = 0; k < kdim; ++k) {
                    const float w_deq = vid::bf16_to_f32(vid::f32_to_bf16(static_cast<float>(l.weight[o * kdim + k]) * l.scale[o]));
                    s += double(xr[static_cast<size_t>(t) * kdim + k]) * w_deq;
                }
                y[static_cast<size_t>(t) * n + o] = vid::bf16_to_f32(vid::f32_to_bf16(static_cast<float>(s)));
            }
        return y;
    };
    auto rope = [&](std::vector<float>& v, int heads) {
        const int half = hd / 2;
        for (int t = 0; t < t_count; ++t)
            for (int h = 0; h < heads; ++h)
                for (int i = 0; i < half; ++i) {
                    const double inv_f = std::pow(double(c.rope_theta), -2.0 * double(i) / double(hd));
                    const float cs = static_cast<float>(std::cos(double(t) * inv_f));
                    const float sn = static_cast<float>(std::sin(double(t) * inv_f));
                    const size_t base = (static_cast<size_t>(t) * heads + h) * hd;
                    const float a = v[base + i], b = v[base + half + i];
                    v[base + i] = cs * a - sn * b;
                    v[base + half + i] = sn * a + cs * b;
                }
    };

    std::vector<float> x(static_cast<size_t>(t_count) * d);
    for (int t = 0; t < t_count; ++t) {
        const auto row = to_f(w.embed_tokens.data() + static_cast<size_t>(ids[t]) * d, static_cast<size_t>(d));
        std::copy(row.begin(), row.end(), x.begin() + static_cast<size_t>(t) * d);
    }

    for (int li = 0; li < c.layers; ++li) {
        const auto& lw = w.layers[static_cast<size_t>(li)];
        const auto h1 = rms(x, t_count, d, to_f(lw.input_layernorm.data(), static_cast<size_t>(d)));
        const auto hr = rot(h1, d);
        auto q = linear(hr, lw.q_proj), k = linear(hr, lw.k_proj), v = linear(hr, lw.v_proj);
        q = rms(q, t_count * c.heads, hd, to_f(lw.q_norm.data(), hd));
        k = rms(k, t_count * c.kv_heads, hd, to_f(lw.k_norm.data(), hd));
        rope(q, c.heads);
        rope(k, c.kv_heads);

        std::vector<float> attn(static_cast<size_t>(t_count) * qd, 0.0f);
        for (int t = 0; t < t_count; ++t)
            for (int h = 0; h < c.heads; ++h) {
                const int kvh = h / (c.heads / c.kv_heads);
                std::vector<double> p(static_cast<size_t>(t + 1), 0.0);
                double mx = -std::numeric_limits<double>::infinity(), sum = 0.0;
                for (int j = 0; j <= t; ++j) {
                    double dot = 0.0;
                    for (int e = 0; e < hd; ++e)
                        dot += double(q[(t * c.heads + h) * hd + e]) * k[(j * c.kv_heads + kvh) * hd + e];
                    p[j] = dot / std::sqrt(double(hd));
                    mx = std::max(mx, p[j]);
                }
                for (int j = 0; j <= t; ++j) {
                    p[j] = std::exp(p[j] - mx);
                    sum += p[j];
                }
                for (int e = 0; e < hd; ++e) {
                    double acc = 0.0;
                    for (int j = 0; j <= t; ++j) acc += (p[j] / sum) * v[(j * c.kv_heads + kvh) * hd + e];
                    attn[(t * c.heads + h) * hd + e] = vid::bf16_to_f32(vid::f32_to_bf16(static_cast<float>(acc)));
                }
            }
        const auto proj = linear(rot(attn, qd), lw.o_proj);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = vid::bf16_to_f32(vid::f32_to_bf16(x[i] + proj[i]));

        const auto h2 = rms(x, t_count, d, to_f(lw.post_attention_layernorm.data(), static_cast<size_t>(d)));
        const auto h2r = rot(h2, d);
        const auto g = linear(h2r, lw.gate_proj), u = linear(h2r, lw.up_proj);
        std::vector<float> mlp(static_cast<size_t>(t_count) * c.ffn);
        for (size_t i = 0; i < mlp.size(); ++i) {
            const double gv = g[i];
            const float s = static_cast<float>(gv / (1.0 + std::exp(-gv)));
            mlp[i] = vid::bf16_to_f32(vid::f32_to_bf16(s * u[i]));
        }
        const auto down = linear(rot(mlp, c.ffn), lw.down_proj);
        for (size_t i = 0; i < x.size(); ++i) x[i] = vid::bf16_to_f32(vid::f32_to_bf16(x[i] + down[i]));
    }
    return x;
}

} // namespace

int main() {
    std::cout << "MiniMax-H3 M1 text encoder CPU gate (Wave-59B, host-only)\n";
    try {
        const std::vector<double> r = explicit_r256();

        // 1. R_256 orthogonality: R R^T == I and R^T R == I.
        double orth_max = 0.0;
        for (int i = 0; i < 256; ++i)
            for (int j = 0; j < 256; ++j) {
                double s1 = 0.0, s2 = 0.0;
                for (int k = 0; k < 256; ++k) {
                    s1 += r[i * 256 + k] * r[j * 256 + k];
                    s2 += r[k * 256 + i] * r[k * 256 + j];
                }
                const double target = i == j ? 1.0 : 0.0;
                orth_max = std::max({orth_max, std::fabs(s1 - target), std::fabs(s2 - target)});
            }
        check(orth_max < 1e-6, "R_256 = A4^(x4)/16 satisfies R R^T = I and R^T R = I", "orth_err=" + std::to_string(orth_max));

        // 1b. fwht4_256_cpu vs explicit 256x256 matrix multiply over several random blocks + basis impulses.
        constexpr size_t kBlocks = 6;
        std::vector<float> in(kBlocks * 256), out(kBlocks * 256), inplace;
        uint64_t st = 0x123456789abcdef1ULL;
        auto rnd = [&]() {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            return static_cast<float>(static_cast<double>(st >> 11) / 9007199254740992.0) * 6.0f - 3.0f;
        };
        for (float& v : in) v = rnd();
        for (int e = 0; e < 256; e += 37) in[static_cast<size_t>(e)] = 1.0f;    // exact basis impulses across blocks
        te::fwht4_256_cpu(in.data(), out.data(), kBlocks);
        const std::vector<float> ref = explicit_fwht_ref(r, in.data(), kBlocks);
        float max_abs = 0.0f;
        for (size_t i = 0; i < in.size(); ++i) max_abs = std::max(max_abs, std::fabs(out[i] - ref[i]));
        inplace = in;
        te::fwht4_256_cpu(inplace.data(), inplace.data(), kBlocks);
        bool inplace_ok = inplace == out;
        check(max_abs < 1e-6f, "fwht4_256_cpu matches explicit 256x256 R_256 matmul (max_abs < 1e-6)",
              "max_abs=" + std::to_string(max_abs));
        check(inplace_ok, "fwht4_256_cpu in-place equals out-of-place");

        // Double application of symmetric orthogonal R returns the input (R^2 = R R^T = I).
        std::vector<float> twice(in.size());
        te::fwht4_256_cpu(out.data(), twice.data(), kBlocks);
        float twice_err = 0.0f;
        for (size_t i = 0; i < in.size(); ++i) twice_err = std::max(twice_err, std::fabs(twice[i] - in[i]));
        check(twice_err < 1e-6f, "fwht4_256_cpu twice is identity (R symmetric orthogonal)", "max_abs=" + std::to_string(twice_err));

        // 2. te_dequant_i8_cpu exact BF16(q * scale) and fail-closed guards.
        {
            const int8_t qvals[12] = {-128, -64, -1, 0, 1, 2, 63, 126, -3, 17, -99, 127};
            const float svals[2] = {0.0137f, 0.0023f};
            const auto dq = te::te_dequant_i8_cpu(qvals, svals, 2, 6);
            bool exact = dq.size() == 12;
            for (int i = 0; i < 12 && exact; ++i) {
                const uint16_t want = b70::kernels::video::f32_to_bf16(static_cast<float>(qvals[i]) * svals[i / 6]);
                exact = dq[static_cast<size_t>(i)] == want;
            }
            check(exact, "te_dequant_i8_cpu produces exact BF16(int8 * row_scale)");
            const int8_t one[1] = {1};
            const float bad_nan[1] = {std::numeric_limits<float>::quiet_NaN()};
            const float bad_inf[1] = {std::numeric_limits<float>::infinity()};
            const float bad_neg[1] = {-0.5f};
            check(throws_std([&] { (void)te::te_dequant_i8_cpu(nullptr, svals, 1, 1); }) &&
                      throws_std([&] { (void)te::te_dequant_i8_cpu(one, bad_nan, 1, 1); }) &&
                      throws_std([&] { (void)te::te_dequant_i8_cpu(one, bad_inf, 1, 1); }) &&
                      throws_std([&] { (void)te::te_dequant_i8_cpu(one, bad_neg, 1, 1); }) &&
                      throws_std([&] { (void)te::te_dequant_i8_cpu(one, svals, 0, 1); }) &&
                      throws_std([&] { (void)te::te_dequant_i8_cpu(one, svals, 1, 0); }),
                  "te_dequant_i8_cpu fails closed on null, NaN/Inf/negative scale and zero dims");
        }

        // 3. Synthetic 2-layer INT8 ConvRot TE CPU reference: finite, deterministic, matches independent oracle.
        te::minimax_h3_te_config scfg;
        scfg.layers = 2;
        scfg.hidden = 512;
        scfg.heads = 8;
        scfg.kv_heads = 2;
        scfg.head_dim = 128;
        scfg.ffn = 1024;
        scfg.vocab = 1024;

        const auto sw1 = te::make_synthetic_minimax_h3_te_weights(scfg, 20261228ULL);
        const auto sw2 = te::make_synthetic_minimax_h3_te_weights(scfg, 20261228ULL);
        check(sw1.embed_tokens == sw2.embed_tokens &&
                  sw1.layers[0].q_proj.weight == sw2.layers[0].q_proj.weight &&
                  sw1.layers[1].gate_proj.weight == sw2.layers[1].gate_proj.weight &&
                  sw1.layers[1].down_proj.scale == sw2.layers[1].down_proj.scale,
              "synthetic ConvRot weight generator is deterministic for a fixed seed");

        constexpr int kTokens = 12;
        std::vector<int64_t> ids(kTokens);
        for (int t = 0; t < kTokens; ++t) ids[static_cast<size_t>(t)] = (t * 137 + 29) % scfg.vocab;

        const std::vector<uint16_t> y1 = te::run_minimax_h3_te_cpu_ref(scfg, sw1, ids.data(), kTokens);
        const std::vector<uint16_t> y2 = te::run_minimax_h3_te_cpu_ref(scfg, sw1, ids.data(), kTokens);
        size_t nan_inf = 0;
        const bool finite = all_bf16_finite(y1, &nan_inf) && all_bf16_finite(y2);
        double mn = 1e30, mx = -1e30;
        for (uint16_t u : y1) {
            const double v = b70::kernels::video::bf16_to_f32(u);
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
        check(y1.size() == static_cast<size_t>(kTokens) * scfg.hidden && finite && mx > mn,
              "synthetic 2-layer INT8 ConvRot CPU reference output shape and finiteness (nan_inf == 0)",
              "elements=" + std::to_string(y1.size()) + ", nan_inf=" + std::to_string(nan_inf));
        check(y1 == y2, "synthetic 2-layer INT8 ConvRot CPU reference is bitwise deterministic",
              "fnv_hash=" + std::to_string(bf16_bits(y1)));

        const std::vector<float> oracle = independent_oracle(scfg, sw1, ids, r);
        const double rel_oracle = rel_l2_f32_vs_bf16(oracle, y1);
        check(rel_oracle < 0.03, "2-layer CPU reference agrees with independent explicit-R_256 oracle (rel_l2 < 0.03)",
              "rel_l2=" + std::to_string(rel_oracle));

        // Fail-closed guards on reference inputs and weights.
        std::vector<int64_t> bad_ids = ids;
        bad_ids.back() = -1;
        std::vector<int64_t> bad_ids_hi = ids;
        bad_ids_hi.front() = scfg.vocab;
        auto bad_w_embed = sw1;
        bad_w_embed.embed_tokens.pop_back();
        auto bad_w_scale = sw1;
        bad_w_scale.layers[0].q_proj.scale[0] = std::numeric_limits<float>::quiet_NaN();
        auto bad_w_layers = sw1;
        bad_w_layers.layers.pop_back();
        check(throws_std([&] { (void)te::run_minimax_h3_te_cpu_ref(scfg, sw1, bad_ids.data(), kTokens); }) &&
                  throws_std([&] { (void)te::run_minimax_h3_te_cpu_ref(scfg, sw1, bad_ids_hi.data(), kTokens); }) &&
                  throws_std([&] { (void)te::run_minimax_h3_te_cpu_ref(scfg, sw1, nullptr, kTokens); }) &&
                  throws_std([&] { (void)te::run_minimax_h3_te_cpu_ref(scfg, sw1, ids.data(), 0); }) &&
                  throws_std([&] { (void)te::run_minimax_h3_te_cpu_ref(scfg, bad_w_embed, ids.data(), kTokens); }) &&
                  throws_std([&] { (void)te::run_minimax_h3_te_cpu_ref(scfg, bad_w_scale, ids.data(), kTokens); }) &&
                  throws_std([&] { (void)te::run_minimax_h3_te_cpu_ref(scfg, bad_w_layers, ids.data(), kTokens); }),
              "CPU reference fails closed on bad token ids, null ids, bad token count and malformed weights");

        // 4. minimax_h3_te_config validation and VRAM plan caps.
        const te::minimax_h3_te_config real_cfg{};
        check(te::check_minimax_h3_te_config(real_cfg), "default real config (50 layers, 5120 hidden, 64/8 heads) is valid");
        bool real_throws = false;
        try {
            te::validate_minimax_h3_te_config(real_cfg);
        } catch (...) {
            real_throws = true;
        }
        check(!real_throws && te::check_minimax_h3_te_config(scfg), "synthetic and real configs pass validate without throwing");

        const auto real_plan = te::minimax_h3_te_plan_vram(real_cfg, 64);
        check(real_plan.dequant_bytes == size_t{25600} * 5120 * sizeof(uint16_t) &&
                  real_plan.dequant_bytes <= (uint64_t{262} << 20) && real_plan.weights_bytes() > 24ULL * 1000 * 1000 * 1000 &&
                  real_plan.total_bytes() > real_plan.weights_bytes(),
              "VRAM plan keeps transient BF16 dequant buffer at 25600*5120*2 B and accounts weights + reserve",
              "dequant_bytes=" + std::to_string(real_plan.dequant_bytes) +
                  ", planned_total_bytes=" + std::to_string(real_plan.total_bytes()));

        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float qinf = std::numeric_limits<float>::infinity();
        const auto mut = [](auto fn) {
            te::minimax_h3_te_config c{};
            fn(c);
            return c;
        };
        std::vector<std::pair<std::string, te::minimax_h3_te_config>> bad_cfgs = {
            {"layers=0", mut([](auto& c) { c.layers = 0; })},
            {"layers=257", mut([](auto& c) { c.layers = 257; })},
            {"hidden=0", mut([](auto& c) { c.hidden = 0; })},
            {"hidden=100 (not %256)", mut([](auto& c) { c.hidden = 100; })},
            {"head_dim=64", mut([](auto& c) { c.head_dim = 64; })},
            {"head_dim=256", mut([](auto& c) { c.head_dim = 256; })},
            {"heads=0", mut([](auto& c) { c.heads = 0; })},
            {"kv_heads=0", mut([](auto& c) { c.kv_heads = 0; })},
            {"kv_heads>heads", mut([](auto& c) { c.kv_heads = c.heads + 1; })},
            {"heads%kv_heads!=0 (6/4)", mut([](auto& c) { c.heads = 6; c.kv_heads = 4; })},
            {"q_dim not %256 (heads=3)", mut([](auto& c) { c.heads = 3; c.kv_heads = 1; })},
            {"ffn=0", mut([](auto& c) { c.ffn = 0; })},
            {"ffn=100", mut([](auto& c) { c.ffn = 100; })},
            {"vocab=0", mut([](auto& c) { c.vocab = 0; })},
            {"convrot_group=64", mut([](auto& c) { c.convrot_group = 64; })},
            {"convrot_group=0", mut([](auto& c) { c.convrot_group = 0; })},
            {"rms_eps=0", mut([](auto& c) { c.rms_eps = 0.0f; })},
            {"rms_eps<0", mut([](auto& c) { c.rms_eps = -1e-6f; })},
            {"rms_eps=NaN", mut([&](auto& c) { c.rms_eps = qnan; })},
            {"rms_eps=Inf", mut([&](auto& c) { c.rms_eps = qinf; })},
            {"rope_theta=1", mut([](auto& c) { c.rope_theta = 1.0f; })},
            {"rope_theta<1", mut([](auto& c) { c.rope_theta = 0.5f; })},
            {"rope_theta=NaN", mut([&](auto& c) { c.rope_theta = qnan; })},
            {"rope_theta=Inf", mut([&](auto& c) { c.rope_theta = qinf; })},
            {"Linear exceeds dequant cap (ffn=51200)",
             mut([](auto& c) { c.hidden = 5120; c.heads = 8; c.kv_heads = 2; c.ffn = 51200; })},
        };
        size_t accepted_bad = 0;
        for (const auto& entry : bad_cfgs) {
            const te::minimax_h3_te_config& c = entry.second;
            if (te::check_minimax_h3_te_config(c)) ++accepted_bad;
            if (!throws_std([&] { te::validate_minimax_h3_te_config(c); })) ++accepted_bad;
        }
        check(accepted_bad == 0, "all invalid configs are rejected fail-closed (check + throwing validate)",
              "rejected=" + std::to_string(bad_cfgs.size() - accepted_bad) + "/" + std::to_string(bad_cfgs.size()));
        check(throws_std([&] { (void)te::minimax_h3_te_plan_vram(real_cfg, 0); }) &&
                  throws_std([&] { (void)te::minimax_h3_te_plan_vram(scfg, -5); }) &&
                  throws_std([&] { (void)te::minimax_h3_te_plan_vram(scfg, 100000); }),
              "VRAM planner fails closed on invalid max_tokens");

        std::cout << "\nSUMMARY: checks=" << g_checks << " pass=" << (g_checks - g_failures)
                  << " fail=" << g_failures << (g_failures == 0 ? " -> PASS" : " -> FAIL") << '\n';
        return g_failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "CPU gate exception: " << e.what() << '\n';
        return 1;
    }
}
