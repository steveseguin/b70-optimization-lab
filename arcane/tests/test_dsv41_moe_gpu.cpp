// Standalone Wave-17G gate. Choose the GPU externally (ONEAPI_DEVICE_SELECTOR=level_zero:5).
// Use the include directories and precise FP flags from arcane/scripts/build.sh.
#include "../include/kernels/moe/xe2_dsv41_moe.hpp"
#include "../include/kernels/norm_hc/xe2_dsv41_hc.hpp"
#include "../include/runtime/dsv41_ep.hpp"
#include "../include/loaders/gguf.hpp"
#include "../include/kernels/dpas/xe2_gemv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41;
constexpr int width = 5120;
constexpr float inf = std::numeric_limits<float>::infinity();

template<class T = float>
struct Buffer {
    sycl::queue& q;
    std::vector<T> host;
    T* dev;
    Buffer(sycl::queue& queue, size_t n) : q(queue), host(n), dev(sycl::malloc_device<T>(n, q)) {
        if (!dev) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        try { q.wait(); } catch (...) {}
        try { sycl::free(dev, q); } catch (...) {}
    }
    void upload() {
        q.memcpy(dev, host.data(), host.size() * sizeof(T));
        q.wait_and_throw();
    }
    void poison() { q.memset(dev, 0xff, host.size() * sizeof(T)); }
    void download() {
        q.wait_and_throw();
        q.memcpy(host.data(), dev, host.size() * sizeof(T));
        q.wait_and_throw();
    }
};

struct Random {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float sample() { return float(next() >> 8) * 0x1p-23f - 1.0f; }
};

void compare(const char* label, const std::vector<float>& got, const std::vector<float>& ref,
             float limit, bool exact = false) {
    if (got.size() != ref.size()) throw std::logic_error("comparison extent");
    float worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float err = std::fabs(got[i] - ref[i]);
        if (!(err <= limit) || (exact && std::memcmp(&got[i], &ref[i], sizeof(float)))) {
            std::fprintf(stderr, "%s [%zu] got %.9g expected %.9g\n", label, i, got[i], ref[i]);
            throw std::runtime_error(label);
        }
        worst = std::max(worst, err);
    }
    std::printf("  %-24s max_abs=%.9g%s\n", label, worst, exact ? " bit-exact" : "");
}

template<int N, int K>
void route(sycl::queue& q, int M) {
    Buffer<> logits(q, M * N), bias(q, N);
    const size_t slots = size_t(M) * K;
    for (int test = 0; test < 7; ++test) {
        const bool biased = test == 4 || test == 5;
        for (int i = 0; i < N; ++i) {
            bias.host[i] = !biased ? 0.0f : test == 5 ? -inf : (i % 53 == 12 ? 2.0f : -9.0f);
            for (int m = 0; m < M; ++m) {
                const float x = float((i * 37 + m * 17) % 127 - 96);
                logits.host[m * N + i] = test == 0 ? -inf : test == 1 ? -3.0f :
                    test == 2 ? x - 36.0f : test == 3 && i == N - 1 ? 120.0f :
                    test == 6 ? -88.0f + float((i + m) % 5) * 0.5f : x;
            }
        }
        logits.upload();
        bias.upload();
        std::vector<int32_t> expected(slots);
        std::vector<float> ref(slots);
        for (int m = 0; m < M; ++m) {
            std::array<int, N> order;
            std::array<float, N> score, sel;
            std::iota(order.begin(), order.end(), 0);
            for (int i = 0; i < N; ++i) {
                const float x = logits.host[m * N + i];
                score[i] = std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x)));
                sel[i] = score[i] + (biased ? bias.host[i] : 0.0f);
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sel[a] > sel[b]; });
            float sum = score[order[0]];
            for (int k = 1; k < K; ++k) sum += score[order[k]];
            for (int k = 0; k < K; ++k) {
                expected[m * K + k] = order[k];
                ref[m * K + k] = (score[order[k]] / (sum + 1e-20f)) * 1.5f;
            }
        }
        if constexpr (N == 384) {
            Buffer<int32_t> ids(q, slots);
            Buffer<> weights(q, slots);
            ids.poison();
            weights.poison();
            launch_dsv41_route_top6(q, logits.dev, bias.dev, ids.dev, weights.dev, M);
            ids.download();
            weights.download();
            if (ids.host != expected) throw std::runtime_error("router IDs differ");
            compare(biased ? "route VL bias" : "route", weights.host, ref, 1e-6f);
            using namespace b70::dsv41_ep;
            Buffer<std::byte> packet(q, ep6_router_packet_bytes(slots));
            packet.poison();
            auto* ids_dev = reinterpret_cast<int32_t*>(packet.dev);
            auto* weights_dev = reinterpret_cast<float*>(packet.dev + ep6_router_id_bytes(slots));
            launch_dsv41_route_top6(q, logits.dev, bias.dev, ids_dev, weights_dev, M);
            std::vector<int32_t> packed_ids(slots);
            std::vector<float> packed_weights(slots);
            read_ep6_router_packet(q, packet.dev, packet.host.data(), packed_ids.data(), packed_weights.data(), slots);
            if (packed_ids != ids.host ||
                std::memcmp(packed_weights.data(), weights.host.data(), slots * sizeof(float)))
                throw std::runtime_error("packed target router IDs or FP32 weights differ");
        } else {
            using namespace b70::dsv41_ep;
            Buffer<std::byte> packet(q, ep6_router_packet_bytes(slots));
            packet.poison();
            auto* ids_dev = reinterpret_cast<int32_t*>(packet.dev);
            auto* weights_dev = reinterpret_cast<float*>(packet.dev + ep6_router_id_bytes(slots));
            launch_dsv41_route_topk(q, logits.dev, bias.dev, ids_dev, weights_dev, M, N, K);
            std::vector<int32_t> ids(slots);
            std::vector<float> weights(slots);
            read_ep6_router_packet(q, packet.dev, packet.host.data(), ids.data(), weights.data(), slots);
            if (ids != expected) throw std::runtime_error("DSpark router IDs differ");
            compare("DSpark packed route", weights, ref, 1e-6f);
        }
    }
}

void dspark_hc(sycl::queue& q, int M) {
    using namespace b70::dsv41_hc;
    const size_t n = size_t(M) * D;
    Buffer<> x(q, n * S), p(q, M * S), w(q, D), mean(q, n), raw(q, n), norm(q, n), target(q, n);
    Random rng{0x1a2b3cu};
    for (auto* buf : {&x, &p, &w}) {
        for (float& v : buf->host) v = rng.sample();
        buf->upload();
    }
    for (auto* buf : {&mean, &raw, &norm, &target}) buf->poison();
    launch_dsv41_hc_mean(q, x.dev, mean.dev, M);
    launch_dsv41_hc_collapse_and_rmsnorm(q, x.dev, p.dev, w.dev, raw.dev, norm.dev, M);
    launch_dsv41_hc_collapse_rmsnorm(q, x.dev, p.dev, w.dev, target.dev, M);
    std::vector<float> expected_mean(n), expected_raw(n);
    for (size_t i = 0; i < n; ++i) {
        const float* v = x.host.data() + (i / D) * D_FLAT + i % D;
        const float* a = p.host.data() + (i / D) * S;
        expected_mean[i] = (((v[0] + v[D]) + v[2 * D]) + v[3 * D]) * 0.25f;
        expected_raw[i] = a[0] * v[0] + a[1] * v[D] + a[2] * v[2 * D] + a[3] * v[3 * D];
    }
    for (auto* buf : {&mean, &raw, &norm, &target}) buf->download();
    compare("DSpark HC mean", mean.host, expected_mean, 0, true);
    compare("DSpark HC collapse", raw.host, expected_raw, 0, true);
    compare("DSpark HC RMS parity", norm.host, target.host, 0, true);
}

void swiglu(sycl::queue& q, int M) {
    const size_t n = size_t(M) * 6 * 2304 + 1; // exercise the partial final workgroup
    Buffer<> gate(q, n), up(q, n), out(q, n);
    std::vector<float> ref(n);
    for (size_t i = 0; i < n; ++i) {
        gate.host[i] = float(i % 121) * 0.5f - 30.0f;
        up.host[i] = float((i / 121) % 61) - 30.0f;
        const float g = std::min(gate.host[i], 10.0f);
        ref[i] = (g / (1.0f + std::exp(-g))) * std::clamp(up.host[i], -10.0f, 10.0f);
    }
    for (float* dst : {out.dev, gate.dev, up.dev}) {
        gate.upload();
        up.upload();
        out.poison();
        launch_dsv41_swiglu_clamp(q, gate.dev, up.dev, dst, n);
        q.wait_and_throw();
        q.memcpy(out.host.data(), dst, n * sizeof(float));
        q.wait_and_throw();
        compare("SwiGLU clamp", out.host, ref, 1e-6f);
    }
}

void combine(sycl::queue& q, int M) {
    const size_t n = size_t(M) * width;
    Buffer<> down(q, n * 6), weights(q, M * 6), shared(q, n), out(q, n);
    Random rng{0x941ab3u};
    for (auto* b : {&down, &weights, &shared}) {
        for (float& x : b->host) x = rng.sample();
        b->upload();
    }
    for (bool weighted : {false, true}) {
        for (bool add_shared : {false, true}) {
            out.poison();
            launch_dsv41_ordered_combine6(q, down.dev, weighted ? weights.dev : nullptr,
                                           add_shared ? shared.dev : nullptr, out.dev, M);
            std::vector<float> ref(n);
            for (size_t i = 0; i < n; ++i) {
                float acc = 0;
                for (int k = 0; k < 6; ++k) {
                    const size_t slot = i / width * 6 + k;
                    const float v = down.host[slot * width + i % width];
                    const float term = weighted ? v * weights.host[slot] : v;
                    acc = k == 0 ? term : acc + term;
                }
                ref[i] = acc + (add_shared ? shared.host[i] : 0.0f);
            }
            out.download();
            compare(weighted ? "combine weighted" : "combine pre-weighted", out.host, ref, 0, true);
        }
    }
}

void engram(sycl::queue& q, int M) {
    const size_t n = size_t(M) * 4 * width;
    Buffer<> x(q, n), kv(q, M * 5 * width), gate(q, 4 * width), keep(q, M), out(q, n);
    Random rng{0x52ca31u};
    for (int m = 0; m < M; ++m) {
        keep.host[m] = m % 3 == 0 ? 0.0f : m % 3 == 1 ? 0.375f : 1.0f;
        for (int d = 0; d < width; ++d) {
            kv.host[(5 * m + 4) * width + d] = rng.sample();
            for (int s = 0; s < 4; ++s) {
                const float v = rng.sample() * (s == 2 ? 1e-10f : 1.0f);
                x.host[(4 * m + s) * width + d] = v;
                kv.host[(5 * m + s) * width + d] = s == 1 ? -v : s == 2 ? v : rng.sample();
                if (m == 0) gate.host[s * width + d] = s == 0 ? 0.0f :
                    s == 3 ? 0.5f + rng.sample() : 0.02f + 0.01f * rng.sample();
            }
        }
    }
    const auto original = x.host;
    kv.upload();
    gate.upload();
    keep.upload();
    for (bool use_keep : {false, true}) {
        const float* mask = use_keep ? keep.dev : nullptr;
        x.host = original;
        x.upload();
        out.poison();
        launch_dsv41_engram_inject(q, x.dev, kv.dev, gate.dev, mask, out.dev, M);
        launch_dsv41_engram_inject(q, x.dev, kv.dev, gate.dev, mask, x.dev, M);
        std::vector<float> ref(n);
        for (int row = 0; row < M * 4; ++row) {
            const int m = row / 4, s = row % 4;
            const float* a = original.data() + row * width;
            const float* b = kv.host.data() + (5 * m + s) * width;
            double xx = 0, kk = 0, sum = 0;
            for (int d = 0; d < width; ++d) {
                xx += double(a[d]) * a[d];
                kk += double(b[d]) * b[d];
            }
            const double rx = 1 / std::sqrt(xx / width + 1e-20);
            const double rk = 1 / std::sqrt(kk / width + 1e-20);
            for (int d = 0; d < width; ++d)
                sum += (a[d] * rx) * (b[d] * rk) * gate.host[s * width + d];
            const double dot = sum / std::sqrt(double(width));
            const double mag = std::sqrt(std::max(std::abs(dot), 1e-6));
            const double g = (use_keep ? keep.host[m] : 1.0) / (1.0 + std::exp(dot < 0 ? mag : -mag));
            for (int d = 0; d < width; ++d)
                ref[row * width + d] = float(a[d] + kv.host[(5 * m + 4) * width + d] * g);
        }
        out.download();
        x.download();
        compare("Engram", out.host, ref, 1e-5f);
        compare("Engram in-place", x.host, ref, 1e-5f);
        compare("Engram alias parity", x.host, out.host, 0, true);
    }
}

// Match the packed GGUF layouts. The remaining bytes are unrestricted integer
// codes, scales and signs. Set every floating field after filling those bytes.
void make_blocks(Buffer<uint8_t>& raw, uint32_t type) {
    using namespace b70;
    const size_t bytes = ggml_block_bytes(type);
    if (ggml_block_elems(type) != 256 || raw.host.size() % bytes)
        throw std::logic_error("incomplete GGUF blocks");
    Random rng{0xb701234u + type};
    for (size_t off = 0; off < raw.host.size(); off += bytes) {
        uint8_t* b = raw.host.data() + off;
        for (size_t j = 0; j < bytes; ++j) b[j] = uint8_t(rng.next());
        const auto scale = [&](size_t at, unsigned base) {
            const uint16_t h = uint16_t(base + (rng.next() & 1023));
            b[at] = uint8_t(h);
            b[at + 1] = uint8_t(h >> 8);
        };
        switch (type) {
            case GGML_Q2_K: scale(80, 0x1400); scale(82, 0x1800); break;
            case GGML_Q5_K: scale(0, 0x0c00); scale(2, 0x1c00); break;
            case GGML_Q6_K: scale(208, 0x0400); break;
            case GGML_IQ1_S: scale(0, 0x1c00); break;
            case GGML_IQ2_S: case GGML_IQ2_XS: case GGML_IQ2_XXS:
            case GGML_IQ3_XXS: scale(0, 0x0c00); break;
            default: throw std::logic_error("unknown fixture type");
        }
    }
    raw.upload();
}

void q5k(sycl::queue& q, int rows) {
    std::printf("Q5_K rows=%d\n", rows);
    Buffer<uint8_t> raw(q, rows * 176);
    Buffer<> out(q, rows * 256);
    make_blocks(raw, b70::GGML_Q5_K);
    out.poison();
    launch_dsv41_dequant_q5k_rows(q, raw.dev, out.dev, rows);
    std::vector<float> ref(out.host.size());
    for (int i = 0; i < rows; ++i)
        b70::dequant_row(b70::GGML_Q5_K, raw.host.data() + 176 * i, ref.data() + 256 * i, 256);
    out.download();
    compare("Q5_K dequant", out.host, ref, 0, true);
}

// gguf.hpp dequant_row lacks IQ2_S, IQ2_XS, IQ2_XXS and IQ3_XXS.
// Decode these four on the CPU using the canonical tables and GGML's packed
// field definitions (llama.cpp 7d7f0287530b, ggml-quants.c:2504-2620).
void reference_row(uint32_t type, const uint8_t* src, float* dst, int K) {
    using namespace b70;
    namespace iq = b70::iquant_detail;
    if (type != GGML_IQ2_S && type != GGML_IQ2_XS && type != GGML_IQ2_XXS && type != GGML_IQ3_XXS) {
        dequant_row(type, src, dst, K);
        return;
    }
    const size_t bytes = ggml_block_bytes(type);
    for (int k = 0; k < K; k += 256, src += bytes) {
        const float d = f16_bits_to_f32(rd_u16(src));
        for (int g = 0; g < 32; ++g) {
            const int block = g / 4, lane = g % 4;
            uint64_t grid;
            uint8_t signs;
            float scale;
            if (type == GGML_IQ2_S || type == GGML_IQ2_XS) {
                const bool small = type == GGML_IQ2_S;
                const int packed = src[(small ? 74 : 66) + block];
                scale = d * (0.5f + ((packed >> (4 * (lane / 2))) & 15)) * 0.25f;
                if (small) {
                    const int hi = (src[66 + block] >> (2 * lane)) & 3;
                    grid = iq::iq2s_grid[src[2 + g] + 256 * hi];
                    signs = src[34 + g];
                } else {
                    const uint16_t code = rd_u16(src + 2 + 2 * g);
                    grid = iq::iq2xs_grid[code & 511];
                    signs = iq::ksigns_iq2xs[code >> 9];
                }
            } else {
                const bool iq3 = type == GGML_IQ3_XXS;
                const uint8_t* p = src + (iq3 ? 66 + block * 4 : 6 + block * 8);
                const uint32_t packed = rd_u16(p) | (uint32_t(rd_u16(p + 2)) << 16);
                scale = d * (0.5f + (packed >> 28)) * (iq3 ? 0.5f : 0.25f);
                signs = iq::ksigns_iq2xs[(packed >> (7 * lane)) & 127];
                if (iq3) {
                    grid = iq::iq3xxs_grid[src[2 + 2 * g]] |
                           (uint64_t(iq::iq3xxs_grid[src[3 + 2 * g]]) << 32);
                } else {
                    grid = iq::iq2xxs_grid[src[2 + 8 * block + lane]];
                }
            }
            for (int j = 0; j < 8; ++j) {
                const float v = scale * float((grid >> (8 * j)) & 255);
                dst[k + 8 * g + j] = signs & (1 << j) ? -v : v;
            }
        }
    }
}

void screen_gemm(sycl::queue& q, uint32_t type, int N, int K) {
    const size_t stride = b70::ggml_row_bytes(type, K);
    Buffer<uint8_t> w(q, stride * N);
    make_blocks(w, type);
    Buffer<> x(q, 6 * K), y1(q, N), y6(q, 6 * N);
    Random rng{0x7391u + type};
    for (float& v : x.host) v = 0.125f * rng.sample();
    x.upload();
    y1.poison();
    y6.poison();
    std::printf("GEMM %s N=%d K=%d\n", b70::ggml_type_name(type), N, K);
    b70::launch_gemm(q, type, w.dev, x.dev, y1.dev, N, K, 1);
    b70::launch_gemm(q, type, w.dev, x.dev, y6.dev, N, K, 6);
    std::vector<float> row(K), ref(6 * N);
    for (int r = 0; r < N; ++r) {
        reference_row(type, w.host.data() + stride * r, row.data(), K);
        for (int m = 0; m < 6; ++m) {
            double dot = 0.0;
            for (int k = 0; k < K; ++k) dot += double(row[k]) * x.host[m * K + k];
            ref[m * N + r] = float(dot);
        }
    }
    y1.download();
    y6.download();
    // Different FP32 dot reduction trees are screened against the FP64 sum.
    compare("GEMM M=6", y6.host, ref, 1e-5f);
    ref.resize(N);
    compare("GEMM M=1", y1.host, ref, 1e-5f);
}

void negative_tests(sycl::queue& q) {
    using namespace b70::dsv41_hc;
    sycl::queue unordered(q.get_context(), q.get_device());
    Buffer<> a(q, D_FLAT), b(q, D), c(q, D), out(q, D), raw_hc(q, D);
    Buffer<int32_t> ids(q, 6);
    Buffer<uint8_t> raw(q, 176);
    float* x = a.dev;
    float* y = b.dev;
    float* z = c.dev;
    float* dst = out.dev;
    const auto reject = [&](const char* label, auto launch) {
        try { launch(); }
        catch (const std::invalid_argument&) { return; }
        unordered.wait_and_throw();
        q.wait_and_throw();
        throw std::runtime_error(std::string("accepted invalid input for ") + label);
    };
    reject("route queue", [&] { launch_dsv41_route_top6(unordered, x, y, ids.dev, dst, 1); });
    reject("route null", [&] { launch_dsv41_route_top6(q, nullptr, y, ids.dev, dst, 1); });
    reject("route M", [&] { launch_dsv41_route_top6(q, x, y, ids.dev, dst, 0); });
    reject("route experts", [&] { launch_dsv41_route_top6(q, x, y, ids.dev, dst, 1, 383); });
    reject("route top_k", [&] { launch_dsv41_route_top6(q, x, y, ids.dev, dst, 1, 384, 5); });
    reject("route outputs", [&] { launch_dsv41_route_top6(q, x, y, reinterpret_cast<int32_t*>(dst), dst + 1, 1); });
    reject("route bias", [&] { launch_dsv41_route_top6(q, x, y, ids.dev, y + 2, 1); });
    reject("route null bias", [&] { launch_dsv41_route_topk(q, x, nullptr, ids.dev, dst, 1, 128, 3); });
    reject("route mismatched k", [&] { launch_dsv41_route_topk(q, x, y, ids.dev, dst, 1, 128, 6); });
    reject("route logits alias", [&] { launch_dsv41_route_topk(q, x, y, ids.dev, x + 127, 1, 128, 3); });
    reject("HC mean queue", [&] { launch_dsv41_hc_mean(unordered, x, dst, 1); });
    reject("HC mean width", [&] { launch_dsv41_hc_mean(q, x, dst, 1, D - 1); });
    reject("HC mean overlap", [&] { launch_dsv41_hc_mean(q, x, x + 3 * D, 1); });
    reject("HC mean null", [&] { launch_dsv41_hc_mean(q, x, nullptr, 1); });
    for (float* alias : {x + 3 * D, y + 1, z, dst + 1})
        reject("HC collapse overlap", [&] { launch_dsv41_hc_collapse_and_rmsnorm(q, x, y, z, alias, dst, 1); });
    reject("HC collapse null", [&] { launch_dsv41_hc_collapse_and_rmsnorm(q, x, y, z, nullptr, dst, 1); });
    reject("SwiGLU queue", [&] { launch_dsv41_swiglu_clamp(unordered, x, y, dst, 16); });
    reject("SwiGLU null", [&] { launch_dsv41_swiglu_clamp(q, nullptr, y, dst, 16); });
    reject("SwiGLU length", [&] { launch_dsv41_swiglu_clamp(q, x, y, dst, 0); });
    reject("SwiGLU overlap", [&] { launch_dsv41_swiglu_clamp(q, x, y, y + 1, 16); });
    reject("combine queue", [&] { launch_dsv41_ordered_combine6(unordered, x, y, z, dst, 1, 16); });
    reject("combine null", [&] { launch_dsv41_ordered_combine6(q, x, y, z, nullptr, 1, 16); });
    reject("combine width", [&] { launch_dsv41_ordered_combine6(q, x, y, z, dst, 1, 0); });
    for (float* alias : {x + 95, y, z + 1})
        reject("combine overlap", [&] { launch_dsv41_ordered_combine6(q, x, y, z, alias, 1, 16); });
    reject("Q5_K queue", [&] { launch_dsv41_dequant_q5k_rows(unordered, raw.dev, dst, 1); });
    reject("Q5_K null", [&] { launch_dsv41_dequant_q5k_rows(q, nullptr, dst, 1); });
    reject("Q5_K rows", [&] { launch_dsv41_dequant_q5k_rows(q, raw.dev, dst, -1); });
    reject("Q5_K overlap", [&] { launch_dsv41_dequant_q5k_rows(q, reinterpret_cast<uint8_t*>(x), x + 1, 1); });
    reject("Engram queue", [&] { launch_dsv41_engram_inject(unordered, x, y, z, nullptr, dst, 1, 16); });
    reject("Engram null", [&] { launch_dsv41_engram_inject(q, x, y, nullptr, nullptr, dst, 1, 16); });
    reject("Engram width", [&] { launch_dsv41_engram_inject(q, x, y, z, nullptr, dst, 1, -1); });
    for (float* alias : {x + 1, y + 79, z, dst})
        reject("Engram overlap", [&] { launch_dsv41_engram_inject(q, x, y, z, dst, alias, 1, 16); });
    for (float bad : {0.0f, -1.0f, inf, std::numeric_limits<float>::quiet_NaN()}) {
        reject("route scale", [&] { launch_dsv41_route_top6(q, x, y, ids.dev, dst, 1, 384, 6, bad); });
        reject("route eps", [&] { launch_dsv41_route_top6(q, x, y, ids.dev, dst, 1, 384, 6, 1.5f, bad); });
        reject("HC eps", [&] { launch_dsv41_hc_collapse_and_rmsnorm(q, x, y, z, raw_hc.dev, dst, 1, D, bad); });
        reject("SwiGLU limit", [&] { launch_dsv41_swiglu_clamp(q, x, y, dst, 16, bad); });
        reject("Engram eps", [&] { launch_dsv41_engram_inject(q, x, y, z, nullptr, dst, 1, 16, bad); });
    }
    std::puts("  PASS invalid arguments");
}
} // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("DeepSeek-V4.1 MoE on %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        negative_tests(q);
        for (int m : {1, 2, 5, 6, 32}) {
            std::printf("M=%d\n", m);
            route<384, 6>(q, m);
            route<128, 3>(q, m);
            dspark_hc(q, m);
            swiglu(q, m);
            combine(q, m);
            engram(q, m);
        }
        for (int rows : {24, 48, 768}) q5k(q, rows);
        for (auto type : {b70::GGML_IQ2_S, b70::GGML_IQ2_XXS, b70::GGML_IQ1_S,
                          b70::GGML_IQ3_XXS, b70::GGML_IQ2_XS, b70::GGML_Q2_K}) {
            screen_gemm(q, type, 2304, 5120);
            screen_gemm(q, type, 5120, 2304);
        }
        screen_gemm(q, b70::GGML_Q6_K, 25600, 6144);
        q.wait_and_throw();
        std::puts("ALL PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
