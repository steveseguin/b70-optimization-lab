// Wave-20O Track B. The Python driver runs both BMG AOT and spir64 JIT on Card 5.
#include "../include/kernels/attention/xe2_dsv41_mla_dpas.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using V = MlaDpasVariant;
constexpr int batches[] = {1, 6, 16, 64, 256, 512};
constexpr V exact[] = {V::H32_SHARED_SLM, V::H32_SPLIT_SLM, V::H64_SHARED_SLM, V::AUTO_FAST};
constexpr V lossy[] = {V::H32_Q2P1, V::H64_Q2P1};

void require_ok(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

#ifdef B70_SHARED_HOST_ONLY
void test_cpu() {
    using dpas_detail::resolve_variant;
    static_assert(int(V::H16_SHARED_SLM) == 1 && int(V::H16_Q2P1_OPT) == 2);
    for (int i : {-1, 0, 3, 10, 255}) {
        try {
            (void)resolve_variant(V(i), 1);
            throw std::runtime_error("invalid variant accepted");
        } catch (const std::invalid_argument&) {}
    }
    for (int m = 1; m <= 1024; ++m) {
        for (V v : {V::H16_SHARED_SLM, V::H16_Q2P1_OPT})
            require_ok(resolve_variant(v, m) == v, "explicit variant remapped");
        for (V v : lossy) require_ok(resolve_variant(v, m) == v, "Q2P1 remapped");
        for (V v : exact) {
            if (v != V::AUTO_FAST) require_ok(resolve_variant(v, m) == v, "exact variant remapped");
        }
        const bool measured = std::find(std::begin(batches), std::end(batches), m) != std::end(batches);
        require_ok(resolve_variant(V::AUTO_FAST, m) == (measured ? V::H32_SPLIT_SLM : V::H16_SHARED_SLM),
                   "wrong AUTO_FAST dispatch");
    }
    std::puts("CPU PASS dispatch");
}
#else
using Half = sycl::half;
using Clock = std::chrono::steady_clock;
constexpr int ring_size = kSwa * kHeadDim;
static_assert(kSwa == 128 && kTopK == 512);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, true, true, true>::SLM_TOTAL_BYTES == 35008);
static_assert(dpas_detail::GroupedMlaDpasKernel<4, false, true, true>::SLM_TOTAL_BYTES == 51392);
static_assert(dpas_detail::GroupedMlaDpasKernel<8, true, true, true>::SLM_TOTAL_BYTES == 53568);

const char* name(V v) {
    switch (v) {
    case V::H16_SHARED_SLM: return "H16_SHARED_SLM";
    case V::H16_Q2P1_OPT: return "H16_Q2P1_OPT";
    case V::H32_SHARED_SLM: return "H32_SHARED_SLM";
    case V::H32_SPLIT_SLM: return "H32_SPLIT_SLM";
    case V::H64_SHARED_SLM: return "H64_SHARED_SLM";
    case V::H32_Q2P1: return "H32_Q2P1";
    case V::H64_Q2P1: return "H64_Q2P1";
    case V::AUTO_FAST: return "AUTO_FAST";
    }
    throw std::runtime_error("unknown variant");
}

template<class T> struct Buffer {
    sycl::queue& q;
    size_t n;
    T* p;
    Buffer(sycl::queue& q, size_t n) : q(q), n(n), p(n ? sycl::malloc_device<T>(n, q) : nullptr) {
        if (n && !p) throw std::bad_alloc();
    }
    Buffer(sycl::queue& q, const std::vector<T>& data) : Buffer(q, data.size()) {
        if (n) q.memcpy(p, data.data(), bytes()).wait_and_throw();
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (p) {
            q.wait();
            sycl::free(p, q);
        }
    }
    size_t bytes() const { return n * sizeof(T); }
    std::vector<T> read() const {
        std::vector<T> data(n);
        q.memcpy(data.data(), p, bytes()).wait_and_throw();
        return data;
    }
};

uint32_t random_u32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

template<class T> std::vector<T> values(size_t n, uint32_t seed, float scale = 1.f) {
    std::vector<T> data(n);
    for (auto& x : data)
        x = T(float(int32_t(random_u32(seed) >> 8) - 8388608) * (scale / 8388608.f));
    return data;
}

enum class Mask { Dense, Holes, All, Tiny };
struct Case {
    int pos, m, ratio, k;
    Mask mask;
    int selected() const { return ratio ? k : 0; }
    int rows() const { return selected() ? (pos + m) / ratio : 0; }

    std::vector<int32_t> ids(uint32_t seed) const {
        std::vector<int32_t> data(size_t(m) * selected(), -1);
        if (data.empty() || mask == Mask::All || mask == Mask::Tiny) return data;
        for (int i = 0; i < m; ++i) {
            const int visible = (pos + i + 1) / ratio;
            auto first = data.begin() + i * k;
            if (mask == Mask::Dense) {
                // A sorted sample without replacement, varied per query.
                int left = std::min(visible, k);
                for (int j = 0; j < visible && left; ++j) {
                    if (int(random_u32(seed) % (visible - j)) < left) {
                        first[k - left] = j;
                        --left;
                    }
                }
            } else {
                for (int j = 0; j < k; ++j) {
                    if ((j >= 32 && j < 48) || j % 7 == 3) continue;
                    if (j % 11 == 5) first[j] = visible + 1;
                    else if (visible) first[j] = random_u32(seed) % visible;
                }
            }
        }
        return data;
    }
};

struct Metrics {
    double max_abs = 0, min_cos = 1;
    void add(const std::vector<float>& ref, const std::vector<float>& got) {
        double dot = 0, a = 0, b = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double x = ref[i], y = got[i];
            require_ok(std::isfinite(y), "nonfinite Q2P1");
            max_abs = std::max(max_abs, std::abs(x - y));
            dot += x * y;
            a += x * x;
            b += y * y;
        }
        const double cos = a && b ? dot / std::sqrt(a * b) : double(a == b);
        require_ok(cos >= 0.9999999, "Q2P1 cosine regression");
        min_cos = std::min(min_cos, cos);
    }
};

struct Totals {
    int cases = 0, matches = 0;
    size_t floats = 0;
    Metrics accuracy[2];
};

// Time the complete stage + attention + update call. Each repetition starts
// with an independent copy of the same ring. Reset and copies are untimed.
template<class Run>
void abba(sycl::queue& q, int m, Run run, V v, Buffer<Half>& rings, Buffer<Half>& initial) {
    constexpr int rounds = 7;
    const int reps = int(rings.n / ring_size);
    auto time_block = [&](V arm) {
        for (int i = 0; i < reps; ++i)
            q.memcpy(rings.p + i * ring_size, initial.p, initial.bytes());
        q.wait_and_throw();
        const auto start = Clock::now();
        for (int i = 0; i < reps; ++i) run(arm, rings.p + i * ring_size);
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / reps;
    };
    std::array<double, rounds> a{}, b{};
    for (int i = 0; i < rounds; ++i) {
        const double a1 = time_block(V::H16_SHARED_SLM);
        const double b1 = time_block(v);
        const double b2 = time_block(v);
        const double a2 = time_block(V::H16_SHARED_SLM);
        a[i] = (a1 + a2) / 2;
        b[i] = (b1 + b2) / 2;
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    const double us = a[rounds / 2], vs = b[rounds / 2];
    std::printf("ABBA M=%d %s impl=%s A_us=%.3f B_us=%.3f speedup=%.5fx\n",
                m, name(v), name(dpas_detail::resolve_variant(v, m)), us, vs, us / vs);
    std::fflush(stdout);
}

void check(sycl::queue& q, Case c, Totals& totals, bool bench = false) {
    const uint32_t seed = 1000 + totals.cases++;
    const float amplitude = c.mask == Mask::Tiny ? 0x1p-23f : 1.f;
    auto sinks = values<float>(kHeads, seed + 100, 3.f);
    sinks[0] = 0.f;
    sinks[1] = 20.f;
    sinks[2] = -std::numeric_limits<float>::infinity();
    Buffer<float> query(q, values<float>(size_t(c.m) * kHeads * kHeadDim, seed, 1.5f));
    Buffer<float> kv(q, values<float>(size_t(c.m) * kHeadDim, seed + 200, amplitude));
    Buffer<float> sink(q, sinks), out(q, query.n);
    Buffer<Half> comp(q, values<Half>(size_t(c.rows()) * kCompRowHalfs, seed + 300));
    Buffer<int32_t> ids(q, c.ids(seed + 400));
    Buffer<Half> initial(q, values<Half>(ring_size, seed + 500, amplitude));
    Buffer<Half> ring(q, ring_size), scratch(q, size_t(c.m + kSwa) * kHeadDim);
    auto run = [&](V v, Half* ptr) {
        RawWindowCache cache{ptr, ring.bytes()};
        attend_and_update_window_dpas(q, cache, query.p, kv.p, sink.p, comp.p, ids.p, c.k, c.pos,
                                      c.m, c.ratio, scratch.p, out.p, v);
    };
    auto evaluate = [&](V v) {
        q.memcpy(ring.p, initial.p, ring.bytes());
        q.memset(scratch.p, 0xa5, scratch.bytes());
        q.memset(out.p, 0xff, out.bytes());
        run(v, ring.p);
        return out.read();
    };
    const auto ref = evaluate(V::H16_SHARED_SLM);
    for (float f : ref) require_ok(std::isfinite(f), "nonfinite H16");
    const auto ref_ring = ring.read(), ref_scratch = scratch.read();
    auto candidate = [&](V v) {
        auto got = evaluate(v);
        require_ok(!std::memcmp(ref_ring.data(), ring.read().data(), ring.bytes()), "ring mismatch");
        require_ok(!std::memcmp(ref_scratch.data(), scratch.read().data(), scratch.bytes()), "scratch mismatch");
        return got;
    };
    for (V v : exact) {
        const auto got = candidate(v);
        if (std::memcmp(ref.data(), got.data(), out.bytes())) {
            size_t i = 0;
            while (std::bit_cast<uint32_t>(ref[i]) == std::bit_cast<uint32_t>(got[i])) ++i;
            std::fprintf(stderr, "%s pos=%d M=%d ratio=%d k=%d mask=%d i=%zu ref=%a got=%a\n",
                         name(v), c.pos, c.m, c.ratio, c.k, int(c.mask), i, ref[i], got[i]);
            throw std::runtime_error("0-ULP mismatch");
        }
        ++totals.matches;
        totals.floats += ref.size();
    }
    for (int i = 0; i < 2; ++i) totals.accuracy[i].add(ref, candidate(lossy[i]));
    if (bench) {
        Buffer<Half> rings(q, (c.m <= 16 ? 16 : 4) * ring_size);
        for (V v : exact) abba(q, c.m, run, v, rings, initial);
        for (V v : lossy) abba(q, c.m, run, v, rings, initial);
    }
}

void test_gpu() {
    const char* device = std::getenv("ONEAPI_DEVICE_SELECTOR");
    require_ok(device && !std::strcmp(device, "level_zero:5"), "requires level_zero:5");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("%s %s\n", device, q.get_device().get_info<sycl::info::device::name>().c_str());
    Totals totals;
    using enum Mask;
    // Original regression shapes, including SWA only, wrap, partial and empty tiles.
    for (Case c : {Case{0,1,1,0,Dense}, {0,1,1,17,Holes}, {0,6,1,17,Holes}, {127,1,1,0,Dense},
                   {127,6,2,512,Holes}, {127,130,1,512,Holes}, {513,1,2,17,Holes}, {513,6,1,512,Dense},
                   {513,64,2,512,Holes}, {2048,6,1,512,Holes}, {2048,6,0,512,Dense}, {0,1,2,17,All},
                   {125,6,1,17,All}, {513,6,2,512,All}, {0,64,1,0,Dense}, {127,64,1,17,Holes},
                   {2048,64,1,512,Holes}, {127,6,1,33,Tiny}, {2048,16,2,511,Holes}})
        check(q, c, totals);
    for (int m : {128, 256, 257})
        for (int pos : {0, 127})
            for (int ratio : {1, 2})
                check(q, {pos, m, ratio, 512, Holes}, totals);
    std::puts("pos0=2048 len=128 k_sel=512 ratio=1 dense ABBA rounds=7");
    for (int m : batches) check(q, {2048, m, 1, 512, Dense}, totals, true);
    for (int i = 0; i < 2; ++i)
        std::printf("LOSSY %s max_abs=%.9g min_cos=%.12f\n", name(lossy[i]),
                    totals.accuracy[i].max_abs, totals.accuracy[i].min_cos);
    std::printf("GPU PASS cases=%d exact=%d floats=%zu ring_scratch=%d\n",
                totals.cases, totals.matches, totals.floats, totals.cases * 6);
}
#endif
} // namespace

int main() try {
#ifdef B70_SHARED_HOST_ONLY
    test_cpu();
#else
    test_gpu();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
