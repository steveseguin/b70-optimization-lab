// Standalone Muse Glimmer 1.5 numerical oracle. Never linked into the runtime.
// Read IDs from muse_glimmer_reference_input.py. Compute attention on the CPU
// and multiply fully dequantized weights by FP32 activations, including the LM
// head. By default the only ggml operation is decoding Q4_K into FP32, from
// libggml-base. The optional diagnostic rounds projection inputs through Q8_K
// as the llama.cpp CPU Q4_K matmul does. It never changes the Arcane runtime.
#include "gguf.hpp"
#include <mkl_cblas.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void dequantize_row_q4_K(const void*, float*, int64_t);
extern "C" void quantize_row_q8_K_ref(const float*, void*, int64_t);
extern "C" void dequantize_row_q8_K(const void*, float*, int64_t);

namespace {
using Buffer = std::vector<float>;
constexpr int E = 6656, Q = 4096, D = 128, KV = 256, FF = 19968, V = 202048, L = 52;
constexpr int tile = 1024;
constexpr int probes[] = {0, 69, 122, 123, 129, 162, 166, 218, 255};
constexpr float eps = 1e-5f, post_eps = 1e-8f;
bool round_activations = false;

void rms(const float* x, const float* weight, float* y, int n, int width, float epsilon) {
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        const float* src = x + i * width;
        float* dst = y + i * width;
        double ss = 0;
        for (int j = 0; j < width; ++j) ss += double(src[j]) * src[j];
        const float r = 1.0f / std::sqrt(float(ss / width) + epsilon);
        for (int j = 0; j < width; ++j) dst[j] = src[j] * r * (weight ? weight[j] : 1.f);
    }
}

void project(const b70::TensorInfo& t, const float* x, float* y, int m, int n, int k, Buffer& deq) {
    if (t.type != b70::GGML_Q4_K || t.ne[0] != uint64_t(k) || t.ne[1] != uint64_t(n) ||
        t.n_dims != 2 || k % 256 || t.nbytes != size_t(n) * (k / 256) * 144)
        throw std::runtime_error("Invalid matrix " + t.name);
    const int row = k / 256 * 144;
    Buffer rounded;
    if (round_activations) {
        rounded.resize(size_t(m) * k);
        #pragma omp parallel
        {
            // block_q8_K has an F32 scale, 256 int8 codes and 16 int16 sums.
            std::vector<uint32_t> packed((k / 256) * (292 / sizeof(uint32_t)));
            #pragma omp for
            for (int i = 0; i < m; ++i) {
                quantize_row_q8_K_ref(x + i * k, packed.data(), k);
                dequantize_row_q8_K(packed.data(), rounded.data() + i * k, k);
            }
        }
        x = rounded.data();
    }
    for (int start = 0; start < n; start += tile) {
        const int len = std::min(tile, n - start);
        #pragma omp parallel for
        for (int j = 0; j < len; ++j)
            dequantize_row_q4_K(t.host_ptr + size_t(start + j) * row, deq.data() + j * k, k);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, len, k, 1, x, k, deq.data(), k, 0, y + start, n);
    }
}

void attention(Buffer& q, Buffer& k, Buffer& v, int n, bool local) {
    #pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        if (local) {
            for (int d = 0; d < D; d += 2) {
                const double angle = double(i) * std::pow(500000., -double(d) / D);
                const float c = float(std::cos(angle)), s = float(std::sin(angle));
                auto rotate = [=](float* a) {
                    const float x = a[d], y = a[d + 1];
                    a[d] = x * c - y * s;
                    a[d + 1] = x * s + y * c;
                };
                for (int h = 0; h < Q / D; ++h) rotate(q.data() + i * Q + h * D);
                for (int h = 0; h < KV / D; ++h) rotate(k.data() + i * KV + h * D);
            }
        }
        for (int j = i * KV; j < (i + 1) * KV; ++j) {
            k[j] = float(_Float16(k[j]));
            v[j] = float(_Float16(v[j]));
        }
    }
    // Input lengths are capped to 1024 below, shorter than the 2048-token local window.
    #pragma omp parallel for schedule(dynamic, 8)
    for (int idx = 0; idx < n * (Q / D); ++idx) {
        const int i = idx / (Q / D), offset = (idx % (Q / D)) / (Q / KV) * D;
        float* query = q.data() + idx * D;
        double high = -INFINITY, scores[1024];
        for (int j = 0; j <= i; ++j) {
            double dot = 0;
            #pragma omp simd reduction(+:dot)
            for (int d = 0; d < D; ++d) dot += double(k[j * KV + offset + d]) * query[d];
            scores[j] = dot / std::sqrt(double(D));
            high = std::max(high, scores[j]);
        }
        double total = 0, result[D]{};
        for (int j = 0; j <= i; ++j) {
            const double p = std::exp(scores[j] - high);
            total += p;
            for (int d = 0; d < D; ++d) result[d] += p * v[j * KV + offset + d];
        }
        for (int d = 0; d < D; ++d) query[d] = float(result[d] / total);
    }
}

const float* norm_weight(const b70::GGUFFile& g, const std::string& key, int width = E) {
    const auto& t = g.require(key + ".weight");
    if (t.type != b70::GGML_F32 || t.n_dims != 1 || t.ne[0] != uint64_t(width))
        throw std::runtime_error("Invalid norm " + key);
    return reinterpret_cast<const float*>(t.host_ptr);
}
} // namespace

int main(int argc, char** argv) try {
    round_activations = argc == 4 && std::string(argv[3]) == "--round-q8-k";
    if (argc != 3 && !round_activations)
        throw std::runtime_error("Usage: muse-fp32 MODEL.gguf SNAPSHOT [--round-q8-k] < reference-input");
    int n, m;
    if (!(std::cin >> n >> m) || n < 1 || n > 1024 || m < 1 || m > 1024 - n)
        throw std::invalid_argument("Invalid token counts");
    const int rows = n + m - 1;
    std::vector<int> ids(n + m);
    for (auto& x : ids)
        if (!(std::cin >> x) || x < 0 || x >= V) throw std::invalid_argument("Invalid token");
    b70::GGUFFile g(argv[1]);
    if (g.cfg.arch != "muse-glimmer" || g.cfg.n_layers != L || g.cfg.vocab_size != V ||
        g.cfg.n_embd != E || g.cfg.n_ff != FF || g.cfg.swa_window != 2048 ||
        g.cfg.n_heads != Q / D || g.cfg.n_kv_heads != KV / D || g.cfg.head_dim != D ||
        g.cfg.rope_theta_swa != 500000.f || g.cfg.rms_eps != eps || g.cfg.final_logit_softcap != 20.f ||
        g.cfg.logit_scale != 0.1961161345243454f || g.cfg.layer_is_swa.size() != L)
        throw std::runtime_error("Expected Muse Glimmer 1.5 30B");
    for (int l = 0; l < L; ++l)
        if (bool(g.cfg.layer_is_swa[l]) != (l % 4 != 3)) throw std::runtime_error("Unexpected SWA pattern");
    std::ofstream dump;
    dump.exceptions(std::ios::badbit | std::ios::failbit);
    dump.open(argv[2], std::ios::binary);
    Buffer x(rows * E), norm(rows * E), tmp(rows * E), q(rows * Q), gate(rows * Q), k(rows * KV), v(rows * KV),
           a(rows * FF), b(rows * FF), deq(tile * FF);
    auto snapshot = [&] {
        for (int i : probes)
            if (i < m) dump.write(reinterpret_cast<char*>(x.data() + (n - 1 + i) * E), E * sizeof(float));
    };
    const auto& emb = g.require("token_embd.weight");
    if (emb.type != b70::GGML_Q4_K || emb.ne[0] != E || emb.ne[1] != V || emb.n_dims != 2)
        throw std::invalid_argument("Unexpected embedding");
    for (int i = 0; i < rows; ++i)
        dequantize_row_q4_K(emb.host_ptr + size_t(ids[i]) * (E / 256) * 144, x.data() + i * E, E);
    rms(x.data(), nullptr, x.data(), rows, E, eps);
    snapshot();
    for (int l = 0; l < L; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        auto linear = [&](const char* name, const Buffer& src, Buffer& dst, int in, int out) {
            project(g.require(prefix + name + ".weight"), src.data(), dst.data(), rows, out, in, deq);
        };
        auto residual = [&](const char* name) {
            rms(tmp.data(), norm_weight(g, prefix + name), tmp.data(), rows, E, post_eps);
            for (int i = 0; i < rows * E; ++i) x[i] += tmp[i];
        };
        rms(x.data(), norm_weight(g, prefix + "attn_norm"), norm.data(), rows, E, eps);
        linear("attn_q", norm, q, E, Q);
        linear("attn_k", norm, k, E, KV);
        linear("attn_v", norm, v, E, KV);
        linear("attn_gate", norm, gate, E, Q);
        rms(q.data(), norm_weight(g, prefix + "attn_q_norm", D), q.data(), rows * (Q / D), D, eps);
        rms(k.data(), norm_weight(g, prefix + "attn_k_norm", D), k.data(), rows * (KV / D), D, eps);
        attention(q, k, v, rows, l % 4 != 3);
        #pragma omp parallel for
        for (int i = 0; i < rows * Q; ++i) q[i] /= 1.f + std::exp(-gate[i]);
        linear("attn_output", q, tmp, Q, E);
        residual("post_attention_norm");
        rms(x.data(), norm_weight(g, prefix + "ffn_norm"), norm.data(), rows, E, eps);
        linear("ffn_gate", norm, a, E, FF);
        linear("ffn_up", norm, b, E, FF);
        #pragma omp parallel for
        for (int i = 0; i < rows * FF; ++i) a[i] = a[i] / (1.f + std::exp(-a[i])) * b[i];
        linear("ffn_down", a, tmp, FF, E);
        residual("post_ffw_norm");
        snapshot();
        std::fprintf(stderr, "Layer %d/%d\n", l + 1, L);
    }
    rms(x.data() + (n - 1) * E, norm_weight(g, "output_norm"), norm.data(), m, E, eps);
    Buffer logits(m * V);
    project(g.require("output.weight"), norm.data(), logits.data(), m, V, E, deq);
    int same = 0, top2 = 0;
    for (int i = 0; i < m; ++i) {
        float* row = logits.data() + i * V;
        for (int j = 0; j < V; ++j) {
            if (!std::isfinite(row[j])) throw std::runtime_error("Nonfinite logit");
            row[j] = 20.f * std::tanh((row[j] * g.cfg.logit_scale) / 20.f);
        }
        const int best = int(std::max_element(row, row + V) - row), actual = ids[n + i];
        const int rank = 1 + std::count_if(row, row + V, [&](float y) { return y > row[actual]; });
        float runner_up = -INFINITY;
        for (int j = 0; j < V; ++j)
            if (j != best) runner_up = std::max(runner_up, row[j]);
        same += best == actual;
        top2 += rank <= 2;
        std::printf("REFERENCE %d %d %d %d %.7f %.7f\n", i, best, actual, rank,
                    row[best] - row[actual], row[best] - runner_up);
    }
    dump.close();
    std::printf("%s n=%d top1=%d top2=%d\n", round_activations ? "Q8_K" : "FP32", m, same, top2);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
