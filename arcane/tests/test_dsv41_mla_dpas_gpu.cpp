// Standalone B70 regression. Compile with Arcane's C++20 SYCL and precise FP flags.
// Run with ONEAPI_DEVICE_SELECTOR=level_zero:5.
#include "../include/kernels/attention/xe2_dsv41_mla_dpas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using Variant = MlaDpasVariant;
using Half = sycl::half;
constexpr int kRow = kHeads * kHeadDim;

template<class T>
struct Buffer {
    sycl::queue& q;
    size_t n;
    T* p;

    Buffer(sycl::queue& queue, size_t count)
        : q(queue), n(count), p(n ? sycl::malloc_device<T>(n, q) : nullptr) {
        if (n && !p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& queue, const std::vector<T>& data) : Buffer(queue, data.size()) {
        if (n) q.memcpy(p, data.data(), n * sizeof(T)).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (p) {
            q.wait();
            sycl::free(p, q);
        }
    }
    std::vector<T> read() const {
        std::vector<T> result(n);
        q.memcpy(result.data(), p, n * sizeof(T)).wait_and_throw();
        return result;
    }
};

template<class T>
bool identical(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

uint32_t next_random(uint32_t& seed) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

template<class T>
std::vector<T> values(size_t n, uint32_t seed, float scale = 1.0f) {
    std::vector<T> v(n);
    for (T& x : v)
        x = T(float(int32_t(next_random(seed) >> 8) - 8388608) * (scale / 8388608.0f));
    return v;
}

enum class Mask { None, Holes, All };
struct Case {
    int pos0, M, ratio, k_sel;
    Mask mask;

    int selected() const { return ratio ? k_sel : 0; }
    int comp_rows() const { return selected() ? (pos0 + M) / ratio : 0; }
};

constexpr Case cases[] = {
    {0,    1,   1, 0,   Mask::None},
    {0,    1,   1, 17,  Mask::Holes},
    {0,    6,   1, 17,  Mask::Holes},
    {127,  1,   1, 0,   Mask::None},
    {127,  6,   2, 512, Mask::Holes},
    {127,  130, 1, 512, Mask::Holes}, // more writes than slots
    {513,  1,   2, 17,  Mask::Holes},
    {513,  6,   1, 512, Mask::None},
    {513,  64,  2, 512, Mask::Holes},
    {2048, 1,   1, 512, Mask::None},
    {2048, 6,   1, 512, Mask::Holes},
    {2048, 64,  1, 512, Mask::None},
    {2048, 6,   0, 512, Mask::None},  // SWA only, both optional pointers null
    {0,    1,   2, 17,  Mask::All},   // no compressed rows visible or allocated
    {125,  6,   1, 17,  Mask::All},   // rollback spans both ends of the ring
    {513,  6,   2, 512, Mask::All},
    {0,    64,  1, 0,   Mask::None},
    {127,  64,  1, 17,  Mask::Holes},
    {2048, 64,  1, 512, Mask::Holes},
    {0,    128, 1, 512, Mask::Holes},
    {0,    128, 2, 512, Mask::Holes},
    {127,  128, 1, 512, Mask::Holes},
    {127,  128, 2, 512, Mask::Holes},
    {0,    256, 1, 512, Mask::Holes},
    {0,    256, 2, 512, Mask::Holes},
    {127,  256, 1, 512, Mask::Holes},
    {127,  256, 2, 512, Mask::Holes},
    {127,  257, 1, 512, Mask::Holes},
    {127,  257, 2, 512, Mask::Holes},
};

std::vector<int32_t> make_ids(const Case& c, uint32_t seed) {
    std::vector<int32_t> ids(size_t(c.M) * c.selected(), -1);
    if (ids.empty() || c.mask == Mask::All) return ids;
    for (int m = 0; m < c.M; ++m) {
        const int visible = (c.pos0 + m + 1) / c.ratio;
        for (int j = 0; j < c.selected(); ++j) {
            auto& id = ids[size_t(m) * c.selected() + j];
            const uint32_t r = next_random(seed);
            if (c.mask == Mask::Holes) {
                if (j >= 32 && j < 48) continue; // an entire -1 tile between valid tiles
                if (j % 7 == 3) {
                    id = j % 3 == 0 ? -1 : (j % 3 == 1 ? visible : visible + 100);
                    continue;
                }
            }
            if (visible) id = int32_t(r % visible);
        }
    }
    return ids;
}

struct Metrics {
    double min_cos = 1.0, max_rel_rmse = 0.0;

    void check(const std::vector<float>& got, const std::vector<float>& ref, double limit) {
        double dot = 0, ng = 0, nr = 0, error = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double g = got[i], r = ref[i];
            if (!std::isfinite(g) || !std::isfinite(r)) throw std::runtime_error("nonfinite output");
            dot += g * r;
            ng += g * g;
            nr += r * r;
            error += (g - r) * (g - r);
        }
        const double cosine = dot / (std::sqrt(ng) * std::sqrt(nr));
        const double rel_rmse = std::sqrt(error / nr);
        if (!(cosine >= 0.9999999 && rel_rmse < limit)) {
            std::fprintf(stderr, "cos=%.10f rel_rmse=%.4e\n", cosine, rel_rmse);
            throw std::runtime_error("accuracy threshold");
        }
        min_cos = std::min(min_cos, cosine);
        max_rel_rmse = std::max(max_rel_rmse, rel_rmse);
    }
};

void run_case(sycl::queue& q, const Case& c, uint32_t seed, Variant variant, Metrics& metrics) {
    auto initial = values<Half>(kSwa * kHeadDim, 100 + seed);
    auto sinks = values<float>(kHeads, 400 + seed, 3.0f);
    sinks[0] = 0.0f;
    sinks[1] = 20.0f;
    sinks[2] = -std::numeric_limits<float>::infinity();
    Buffer<float> query(q, values<float>(size_t(c.M) * kRow, 200 + seed, 1.5f));
    Buffer<float> kv(q, values<float>(size_t(c.M) * kHeadDim, 300 + seed));
    Buffer<float> sink(q, sinks);
    Buffer<Half> comp(q, values<Half>(size_t(c.comp_rows()) * kCompRowHalfs, 500 + seed));
    Buffer<int32_t> ids(q, make_ids(c, 600 + seed));
    Buffer<Half> ring(q, initial), scratch(q, size_t(c.M + kSwa) * kHeadDim);
    Buffer<float> out(q, query.n);
    RawWindowCache cache{ring.p, ring.n * sizeof(Half)};
    auto reset = [&] {
        q.memcpy(ring.p, initial.data(), cache.vram_bytes);
        q.memset(scratch.p, 0xa5, scratch.n * sizeof(Half)); // include untouched padding in comparison
        q.memset(out.p, 0xff, out.n * sizeof(float));
    };
    auto run = [&](int offset, int rows, Variant v) {
        attend_and_update_window_dpas(q, cache, query.p + offset * kRow, kv.p + offset * kHeadDim,
                                      sink.p, comp.p, ids.p ? ids.p + offset * c.selected() : nullptr,
                                      c.k_sel, c.pos0 + offset, rows, c.ratio, scratch.p, out.p + offset * kRow, v);
    };
    if (c.pos0 == 0 && c.M == 1 && c.comp_rows() == 1) {
        // A one-half offset is valid for Half but not for the 4-byte ESIMD transfers.
        Buffer<Half> shifted(q, scratch.n + 1);
        auto reject = [&](Half* r, Half* s, Half* compressed, Variant v, const char* message) {
            RawWindowCache candidate{r, cache.vram_bytes};
            try {
                attend_and_update_window_dpas(q, candidate, query.p, kv.p, sink.p, compressed, ids.p,
                                              c.k_sel, c.pos0, c.M, c.ratio, s, out.p, v);
            } catch (const std::invalid_argument&) {
                return;
            }
            throw std::runtime_error(message);
        };
        for (int bad : {0, 3})
            reject(ring.p, scratch.p, comp.p, Variant(bad), "invalid variant accepted");
        reject(shifted.p + 1, scratch.p, comp.p, variant, "misaligned ring accepted");
        reject(ring.p, shifted.p + 1, comp.p, variant, "misaligned scratch accepted");
        reject(ring.p, scratch.p, shifted.p + 1, variant, "misaligned compressed rows accepted");
    }

    reset();
    attend_and_update_window(q, cache, query.p, kv.p, sink.p, comp.p, ids.p, c.k_sel, c.pos0, c.M,
                             c.ratio, scratch.p, out.p);
    const auto ref = out.read();
    const auto ref_ring = ring.read(), ref_scratch = scratch.read();
    reset();
    run(0, c.M, variant);
    const auto got = out.read();
    const auto got_ring = ring.read();
    if (!identical(ref_ring, got_ring)) throw std::runtime_error("ring mismatch");
    if (!identical(ref_scratch, scratch.read())) throw std::runtime_error("scratch mismatch");
    metrics.check(got, ref, variant == Variant::H16_SHARED_SLM ? 5e-6 : 5e-4);

    if (c.M == 6) {
        // Simulate commit_verified restoring rejected slots, then compare with a prefix-only run.
        auto restored = got_ring;
        for (int keep = c.M - 1; keep >= 1; --keep) {
            const int start = ((c.pos0 + keep) % kSwa) * kHeadDim;
            std::copy_n(initial.data() + start, kHeadDim, restored.data() + start);
            reset();
            run(0, keep, variant);
            if (!identical(restored, ring.read())) throw std::runtime_error("rollback mismatch");
        }
    }
    auto check_split = [&](int chunk) {
        reset();
        for (int offset = 0; offset < c.M; offset += chunk)
            run(offset, std::min(chunk, c.M - offset), variant);
        if (!identical(got, out.read())) throw std::runtime_error("M-invariance mismatch");
        if (!identical(got_ring, ring.read())) throw std::runtime_error("split ring mismatch");
    };
    if (c.M == 64) {
        check_split(1);
        check_split(6);
    } else if (c.M == 128 || c.M == 256 || c.M == 257) {
        // For 257 logical rows, both 256+1 and 4*64+1 must equal the same full result.
        if (c.M == 257) check_split(256);
        check_split(64);
    }
}
} // namespace

int main() try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    for (Variant v : {Variant::H16_SHARED_SLM, Variant::H16_Q2P1_OPT}) {
        const char* name = v == Variant::H16_SHARED_SLM ? "H16_SHARED_SLM" : "H16_Q2P1_OPT";
        Metrics metrics;
        uint32_t seed = 0;
        for (const Case& c : cases) {
            try {
                run_case(q, c, seed++, v, metrics);
            } catch (...) {
                std::fprintf(stderr, "%s pos0=%d M=%d ratio=%d k_sel=%d mask=%d\n",
                             name, c.pos0, c.M, c.ratio, c.k_sel, int(c.mask));
                throw;
            }
        }
        q.wait_and_throw();
        std::printf("PASS %s: %u cases, min_cos=%.10f max_rel_rmse=%.4e, "
                    "FP16 ring/scratch/rollback exact, M=1/6/64/128/256 and 256+1 vs 4*64+1 0-ULP\n",
                    name, seed, metrics.min_cos, metrics.max_rel_rmse);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
