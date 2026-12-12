// Standalone Wave-17F HC gate. Compile with -fsycl -std=c++20 -fp-model=precise -ffp-contract=off.
// Select the card externally. All host transfers use ordinary pageable vectors.
#include "../include/runtime/platform.hpp"
#include "../include/kernels/norm_hc/xe2_dsv41_hc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_hc;
static_assert(D == 5120 && S == 4 && D_FLAT == 20480 && MIX_OUT == 24);
static_assert(kSinkhornIters == 20 && kHcEps == 1e-6f && kMixRmsEps == 1e-20f);

struct SplitMix64 {
    uint64_t state;
    float sample(float lo, float hi) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        return lo + (hi - lo) * (float(z >> 40) * 0x1p-24f);
    }
};

struct Buffer {
    sycl::queue& q;
    std::vector<float> host;
    float* device;

    Buffer(sycl::queue& queue, size_t n)
        : q(queue), host(n), device(sycl::malloc_device<float>(n, q)) {
        if (!device) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        try {
            q.wait();
        } catch (...) {}
        if (device) {
            try { sycl::free(device, q); } catch (...) {}
        }
    }
    void randomize(SplitMix64& rng, float lo, float hi) {
        for (auto& v : host) v = rng.sample(lo, hi);
    }
    void upload() { q.memcpy(device, host.data(), host.size() * sizeof(float)); }
    void download() { q.memcpy(host.data(), device, host.size() * sizeof(float)).wait_and_throw(); }
    void poison() { q.memset(device, 0xff, host.size() * sizeof(float)); }
};

// Fixed reduction order. Each of 256 partials sums a stride-256 slice. Fold
// groups of 16 in steps of 8,4,2,1 and then fold the 16 group results.
template<class T, class Term>
T reduce(size_t n, Term term) {
    std::array<T, 256> sums{};
    for (size_t i = 0; i < n; ++i) sums[i % 256] += term(i);
    const auto fold = [](T* a) {
        for (size_t step = 8; step; step /= 2)
            for (size_t i = 0; i < step; ++i) a[i] += a[i + step];
        return a[0];
    };
    std::array<T, 16> groups{};
    for (size_t i = 0; i < groups.size(); ++i) groups[i] = fold(sums.data() + i * 16);
    return fold(groups.data());
}

template<class T>
void sinkhorn(T* c) {
    const T eps = T(kHcEps);
    for (int s = 0; s < 4; ++s) {
        T* row = c + s * 4;
        const T mx = *std::max_element(row, row + 4);
        T sum = 0;
        for (int d = 0; d < 4; ++d) {
            row[d] = std::exp(row[d] - mx);
            sum += row[d];
        }
        for (int d = 0; d < 4; ++d) row[d] = row[d] / sum + eps;
    }
    const auto normalize = [&](int stride, int spacing) {
        for (int i = 0; i < 4; ++i) {
            T* line = c + i * spacing;
            T sum = 0;
            for (int j = 0; j < 4; ++j) sum += line[j * stride];
            for (int j = 0; j < 4; ++j) line[j * stride] /= sum + eps;
        }
    };
    for (int it = 0; it < kSinkhornIters; ++it) {
        if (it) normalize(1, 4);
        normalize(4, 1);
    }
}

struct Inputs {
    Buffer embedding, streams, fn, scale, base, previous, norm_w, f;

    Inputs(sycl::queue& q, uint32_t m)
        : embedding(q, m * D), streams(q, m * D_FLAT), fn(q, MIX_OUT * D_FLAT),
          scale(q, 3), base(q, MIX_OUT), previous(q, m * S), norm_w(q, D), f(q, m * D) {
        SplitMix64 rng{0xd541c000ULL + m};
        embedding.randomize(rng, -1, 1);
        streams.randomize(rng, -1.5f, 1.5f);
        // Moderate logits allow Sinkhorn to converge in the model's 20 steps.
        fn.randomize(rng, -0.007f, 0.007f);
        scale.randomize(rng, 0.4f, 0.8f);
        base.randomize(rng, -0.3f, 0.3f);
        previous.randomize(rng, 0.1f, 0.9f);
        norm_w.randomize(rng, 0.5f, 1.5f);
        f.randomize(rng, -1, 1);
        if (m == 6) std::fill_n(streams.host.begin(), D_FLAT, 0.0f);
        for (auto* b : {&embedding, &streams, &fn, &scale, &base, &previous, &norm_w, &f}) b->upload();
    }
};

template<class T>
struct Reference {
    std::vector<T> pre, post, c, normed, combined;

    Reference(const Inputs& in, uint32_t m)
        : pre(m * S), post(m * S), c(m * 16), normed(m * D), combined(m * D_FLAT) {
        std::vector<T> scaled(D_FLAT), h(D);
        for (size_t t = 0; t < m; ++t) {
            const float* x = in.streams.host.data() + t * D_FLAT;
            const T ss = reduce<T>(D_FLAT, [&](size_t i) { return T(x[i]) * T(x[i]); });
            const T r = T(1) / std::sqrt(ss / T(D_FLAT) + T(kMixRmsEps));
            for (size_t j = 0; j < scaled.size(); ++j) scaled[j] = T(x[j]) * r;
            T* matrix = c.data() + t * 16;
            for (size_t k = 0; k < MIX_OUT; ++k) {
                const float* w = in.fn.host.data() + k * D_FLAT;
                const T dot = reduce<T>(D_FLAT, [&](size_t j) { return T(w[j]) * scaled[j]; });
                const T v = dot * T(in.scale.host[k < 4 ? 0 : k < 8 ? 1 : 2]) + T(in.base.host[k]);
                if (k < 4) pre[t * 4 + k] = T(1) / (T(1) + std::exp(-v)) + T(kHcEps);
                else if (k < 8) post[t * 4 + k - 4] = T(2) * (T(1) / (T(1) + std::exp(-v)));
                else matrix[k - 8] = v;
            }
            sinkhorn(matrix);

            // Collapse uses the previous sublayer's pre, independently of this mix.
            for (size_t j = 0; j < D; ++j) {
                T sum = 0;
                for (int s = 0; s < 4; ++s) sum += T(in.previous.host[t * 4 + s]) * T(x[s * D + j]);
                h[j] = sum;
            }
            const T hh = reduce<T>(D, [&](size_t j) { return h[j] * h[j]; });
            const T inv = T(1) / std::sqrt(hh / T(D) + T(kRmsEps));
            for (size_t j = 0; j < D; ++j) {
                normed[t * D + j] = (h[j] * inv) * T(in.norm_w.host[j]);
                for (int dst = 0; dst < 4; ++dst) {
                    T res = 0;
                    for (int src = 0; src < 4; ++src) res += matrix[src * 4 + dst] * T(x[src * D + j]);
                    combined[t * D_FLAT + dst * D + j] = post[t * 4 + dst] * T(in.f.host[t * D + j]) + res;
                }
            }
        }
    }
};

int64_t ordered(float f) {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    return bits >> 31 ? -int64_t(bits & 0x7fffffffU) : int64_t(bits);
}

void compare(const char* label, const std::vector<float>& got, const std::vector<float>& fp32,
             const std::vector<double>& fp64, float limit = 2e-5f) {
    if (got.size() != fp32.size() || got.size() != fp64.size()) throw std::logic_error("reference extent");
    double err32 = 0, err64 = 0;
    uint32_t ulp = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(fp32[i]) || !std::isfinite(fp64[i]))
            throw std::runtime_error(std::string(label) + " nonfinite value at " + std::to_string(i));
        err32 = std::max(err32, std::abs(double(got[i]) - fp32[i]));
        err64 = std::max(err64, std::abs(double(got[i]) - fp64[i]));
        ulp = std::max(ulp, uint32_t(std::abs(ordered(got[i]) - ordered(fp32[i]))));
    }
    std::printf("  %-20s FP32 max_ulp=%u max_abs=%.17g  FP64 max_abs=%.17g\n", label, ulp, err32, err64);
    if (err32 > limit || err64 > limit) throw std::runtime_error(std::string(label) + " exceeds tolerance");
}

void check_sums(const std::vector<float>& c) {
    double max_row = 0, max_col = 0;
    for (size_t t = 0; t < c.size(); t += 16) {
        for (int i = 0; i < 4; ++i) {
            double row = 0, col = 0;
            for (int j = 0; j < 4; ++j) {
                row += c[t + i * 4 + j];
                col += c[t + j * 4 + i];
            }
            max_row = std::max(max_row, std::abs(row - 1));
            max_col = std::max(max_col, std::abs(col - 1));
        }
    }
    std::printf("  Sinkhorn max row error=%.17g max column error=%.17g\n", max_row, max_col);
    if (std::max(max_row, max_col) > 1e-5) throw std::runtime_error("Sinkhorn sum error");
}

void negative_tests(sycl::queue& q, Inputs& in, float* streams, float* pre, float* post, float* c, float* normed) {
    sycl::queue unordered(q.get_context(), q.get_device());
    const auto check = [&](const char* label, auto launch) {
        const auto reject = [&](sycl::queue& queue, float* x, uint32_t m, uint32_t width) {
            try {
                launch(queue, x, m, width);
            } catch (const std::invalid_argument&) {
                return;
            }
            queue.wait_and_throw();
            throw std::runtime_error(std::string(label) + " accepted invalid arguments");
        };
        reject(q, nullptr, 1, D);
        reject(q, in.streams.device, 0, D);
        reject(q, in.streams.device, 1, D - 1);
        reject(unordered, in.streams.device, 1, D);
    };
    check("replicate", [&](sycl::queue& queue, float* x, uint32_t m, uint32_t width) {
        launch_dsv41_hc_init_replicate(queue, x, streams, pre, m, width);
    });
    check("mix", [&](sycl::queue& queue, float* x, uint32_t m, uint32_t width) {
        launch_dsv41_hc_mix_sinkhorn(queue, x, in.fn.device, in.scale.device, in.base.device, pre, post, c, m, width);
    });
    check("collapse", [&](sycl::queue& queue, float* x, uint32_t m, uint32_t width) {
        launch_dsv41_hc_collapse_rmsnorm(queue, x, in.previous.device, in.norm_w.device, normed, m, width);
    });
    check("combine", [&](sycl::queue& queue, float* x, uint32_t m, uint32_t width) {
        launch_dsv41_hc_post_combine(queue, in.f.device, x, post, c, streams, m, width);
    });
    auto reject_throw = [&](const char* what, auto fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            return;
        }
        q.wait_and_throw();
        throw std::runtime_error(std::string("failed to reject: ") + what);
    };
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    for (float bad : {0.0f, -1e-6f, nan_f, inf_f}) {
        reject_throw("bad hc_eps", [&]() {
            launch_dsv41_hc_mix_sinkhorn(q, in.streams.device, in.fn.device, in.scale.device, in.base.device,
                                         pre, post, c, 1, D, bad);
        });
        reject_throw("bad rms_eps", [&]() {
            launch_dsv41_hc_collapse_rmsnorm(q, in.streams.device, in.previous.device, in.norm_w.device,
                                             normed, 1, D, bad);
        });
    }
    reject_throw("sinkhorn_iters <= 0", [&]() {
        launch_dsv41_hc_mix_sinkhorn(q, in.streams.device, in.fn.device, in.scale.device, in.base.device,
                                     pre, post, c, 1, D, kHcEps, 0);
    });
    reject_throw("replicate alias", [&]() {
        launch_dsv41_hc_init_replicate(q, in.embedding.device, in.embedding.device, pre, 1);
    });
    reject_throw("mix alias", [&]() {
        launch_dsv41_hc_mix_sinkhorn(q, in.streams.device, in.fn.device, in.scale.device, in.base.device,
                                     in.streams.device, post, c, 1);
    });
    reject_throw("collapse alias", [&]() {
        launch_dsv41_hc_collapse_rmsnorm(q, in.streams.device, in.previous.device, in.norm_w.device,
                                         in.norm_w.device, 1);
    });
    reject_throw("post alias", [&]() {
        launch_dsv41_hc_post_combine(q, in.f.device, in.streams.device, post, c, c, 1);
    });
    std::puts("  PASS invalid pointers, extents, epsilons, aliasing and queue ordering");
}

void run(sycl::queue& q, uint32_t m) {
    std::printf("M=%u\n", m);
    Inputs in(q, m);
    Buffer streams(q, m * D_FLAT), pre(q, m * S), post(q, m * S), c(q, m * 16), normed(q, m * D);
    if (m == 1) negative_tests(q, in, streams.device, pre.device, post.device, c.device, normed.device);
    std::vector<float> copies(m * D_FLAT), identity(m * S, 0.0f);
    for (size_t t = 0; t < m; ++t) {
        identity[t * S] = 1;
        for (size_t s = 0; s < S; ++s)
            std::copy_n(in.embedding.host.data() + t * D, D, copies.data() + (t * S + s) * D);
    }
    for (bool write_identity : {true, false}) {
        streams.poison();
        pre.poison();
        launch_dsv41_hc_init_replicate(q, in.embedding.device, streams.device, write_identity ? pre.device : nullptr, m);
        streams.download();
        compare(write_identity ? "replicate" : "replicate (null pre)", streams.host, copies,
                std::vector<double>(copies.begin(), copies.end()), 0);
        if (write_identity) {
            pre.download();
            compare("identity", pre.host, identity, std::vector<double>(identity.begin(), identity.end()), 0);
        }
    }

    const std::vector<float> orig_streams = in.streams.host;
    for (auto* out : {&streams, &pre, &post, &c, &normed}) out->poison();
    launch_dsv41_hc_mix_sinkhorn(q, in.streams.device, in.fn.device, in.scale.device, in.base.device,
                                pre.device, post.device, c.device, m);
    launch_dsv41_hc_collapse_rmsnorm(q, in.streams.device, in.previous.device, in.norm_w.device, normed.device, m);
    launch_dsv41_hc_post_combine(q, in.f.device, in.streams.device, post.device, c.device, streams.device, m);
    launch_dsv41_hc_post_combine(q, in.f.device, in.streams.device, post.device, c.device, in.streams.device, m);
    const Reference<float> fp32(in, m);
    const Reference<double> fp64(in, m);
    for (auto* out : {&pre, &post, &c, &normed, &streams, &in.streams}) out->download();
    compare("pre", pre.host, fp32.pre, fp64.pre);
    compare("post", post.host, fp32.post, fp64.post);
    compare("Sinkhorn C", c.host, fp32.c, fp64.c);
    check_sums(c.host);
    compare("collapse + RMSNorm", normed.host, fp32.normed, fp64.normed);
    compare("combine", streams.host, fp32.combined, fp64.combined);
    compare("combine in-place", in.streams.host, fp32.combined, fp64.combined);
    // Exact 0-ULP FP32 control on PostCombine given exact device post & c inputs.
    std::vector<float> exact_combine(m * D_FLAT);
    for (size_t t = 0; t < m; ++t) {
        for (size_t j = 0; j < D; ++j) {
            const float x0 = orig_streams[t * D_FLAT + j];
            const float x1 = orig_streams[t * D_FLAT + D + j];
            const float x2 = orig_streams[t * D_FLAT + 2 * D + j];
            const float x3 = orig_streams[t * D_FLAT + 3 * D + j];
            const float y = in.f.host[t * D + j];
            for (size_t dst = 0; dst < S; ++dst) {
                const float r = c.host[t * 16 + dst] * x0 + c.host[t * 16 + S + dst] * x1 +
                                c.host[t * 16 + 2 * S + dst] * x2 + c.host[t * 16 + 3 * S + dst] * x3;
                exact_combine[t * D_FLAT + dst * D + j] = post.host[t * S + dst] * y + r;
            }
        }
    }
    if (std::memcmp(streams.host.data(), exact_combine.data(), streams.host.size() * sizeof(float)) != 0)
        throw std::runtime_error("PostCombine failed exact 0-ULP FP32 control");
    if (std::memcmp(streams.host.data(), in.streams.host.data(), streams.host.size() * sizeof(float)) != 0)
        throw std::runtime_error("in-place result differs from out-of-place");
    if (m == 1) {
        // Verify default kRmsEps=1e-20f on 1e-5f-scaled inputs (where legacy 1e-6f would diverge >10%).
        Buffer tiny_streams(q, D_FLAT), tiny_normed(q, D);
        for (size_t i = 0; i < D_FLAT; ++i) tiny_streams.host[i] = orig_streams[i] * 1e-5f;
        tiny_streams.upload();
        tiny_normed.poison();
        launch_dsv41_hc_collapse_rmsnorm(q, tiny_streams.device, in.previous.device, in.norm_w.device, tiny_normed.device, 1);
        tiny_normed.download();
        std::vector<float> tiny_ref32(D);
        std::vector<double> tiny_ref64(D);
        auto tiny_eval = [&]<class T>(std::vector<T>& dst) {
            std::vector<T> h(D);
            for (size_t j = 0; j < D; ++j) {
                T sum = 0;
                for (int s = 0; s < 4; ++s) sum += T(in.previous.host[s]) * T(tiny_streams.host[s * D + j]);
                h[j] = sum;
            }
            const T hh = reduce<T>(D, [&](size_t j) { return h[j] * h[j]; });
            const T inv = T(1) / std::sqrt(hh / T(D) + T(kRmsEps));
            for (size_t j = 0; j < D; ++j) dst[j] = (h[j] * inv) * T(in.norm_w.host[j]);
        };
        tiny_eval(tiny_ref32);
        tiny_eval(tiny_ref64);
        std::vector<float> tiny_fp32(tiny_ref32.begin(), tiny_ref32.end());
        compare("collapse tiny 1e-20", tiny_normed.host, tiny_fp32, tiny_ref64);
    }
}
} // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("DeepSeek-V4.1 HC on %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        for (uint32_t m : {1u, 2u, 5u, 6u, 32u, 128u}) run(q, m);
        q.wait_and_throw();
        std::puts("ALL PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
