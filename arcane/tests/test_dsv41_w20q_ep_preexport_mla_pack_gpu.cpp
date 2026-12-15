// Wave-20Q Track B. (1) EP6 FP16 pre-export before the router D2H
// (B70_DSV41_EP_PREEXPORT_HALF) and (2) the fused H32_SPLIT_SLM MLA epilogue
// that writes the Q5_K wo_a prepack (FP16 X, FP32 per-32 sums) directly.
// Oracle for (2): the unchanged FP32 epilogue followed by PackF16SumKernel<false>.
// The GPU half runs only on Card 5 (level_zero:5) with six in-order queues
// sharing one context for the EP6 communicator.
#include "deepseek41_prefill_fast.hpp"
#include "xe2_dsv41_mla_dpas.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
namespace at = b70::dsv41_attn;
namespace ep = b70::dsv41_ep;
namespace pf = b70::dsv41_prefill_fast;
using V = at::MlaDpasVariant;
constexpr int kRow = at::kHeads * at::kHeadDim;  // 32768
constexpr int kSums = kRow / 32;                 // 1024
int checks = 0;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

bool same_bits(float a, float b) {
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b) || (std::isnan(a) && std::isnan(b));
}

// Host mirror of pack_hf_sum64's vector tree, written exactly as the kernel
// writes it: both 32-blocks share the select<16, 2> pair steps.
std::array<float, 2> mirror_sum64(const float* v) {
    float t[32], t16[16], t8[8], t4[4];
    for (int i = 0; i < 16; ++i) {
        t[i] = v[i] + v[i + 16];
        t[16 + i] = v[32 + i] + v[48 + i];
    }
    for (int i = 0; i < 16; ++i) t16[i] = t[2 * i] + t[2 * i + 1];
    for (int i = 0; i < 8; ++i) t8[i] = t16[2 * i] + t16[2 * i + 1];
    for (int i = 0; i < 4; ++i) t4[i] = t8[2 * i] + t8[2 * i + 1];
    return {t4[0] + t4[1], t4[2] + t4[3]};
}

std::vector<float> special_values(size_t n, uint32_t seed) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    const float s = 0x1p-24f;  // smallest FP16 subnormal
    std::vector<float> v = {
        0.f, -0.f, 1.f + 0x1p-11f, 1.f + 3 * 0x1p-11f, -(1.f + 0x1p-11f), 2049.f, 2051.f, -2049.f,
        s, 0.5f * s, 1.5f * s, 2.5f * s, -112.75f * s, 112.5f * s, 0x1p-14f - 0.5f * s, -(0x1p-14f - 0.5f * s),
        1e-40f, -1e-45f, 65504.f, 65519.f, 65520.f, -65520.f, 1e9f, -1e9f,
        inf, -inf, std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
        0x1.ffep15f, 0x1.ffdp15f, 3e-5f, -6.1e-5f};
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    while (v.size() < n) v.push_back(std::ldexp(dist(rng), int(rng() % 60) - 40));
    v.resize(n);
    return v;
}

void cpu_test() {
    // 1. The fused epilogue's tree equals host_block_sum32 (PackF16SumKernel order).
    for (int t = 0; t < 4096; ++t) {
        const auto x = special_values(64, 0x20Au + t);
        std::vector<float> y(x);
        std::shuffle(y.begin(), y.end(), std::mt19937(t));
        for (const float* v : {static_cast<const float*>(x.data()), static_cast<const float*>(y.data())}) {
            const auto s = mirror_sum64(v);
            check(same_bits(s[0], pf::host_block_sum32(v)) && same_bits(s[1], pf::host_block_sum32(v + 32)),
                  "vector tree differs from host_block_sum32");
        }
    }
    // 2. Head h, slice ds, block j of the fused kernel is PackF16SumKernel block (h * 512 + ds * 64) / 32 + j.
    for (int h = 0; h < at::kHeads; ++h)
        for (int ds = 0; ds < 8; ++ds)
            for (int j = 0; j < 2; ++j)
                check(h * 16 + ds * 2 + j == (h * at::kHeadDim + ds * 64 + j * 32) / 32, "sum index");
    check(kSums == 1024 && kRow % 64 == 0, "pack shape");
    // 3. The fused path is H32_SPLIT_SLM only: explicit H32_SPLIT_SLM never remaps,
    //    and AUTO_FAST reaches it only at the measured batches.
    for (int m = 1; m <= 4096; ++m) {
        check(at::dpas_detail::resolve_variant(V::H32_SPLIT_SLM, m) == V::H32_SPLIT_SLM, "H32 split remapped");
        const bool measured = m == 1 || m == 6 || m == 16 || m == 64 || m == 256 || m == 512;
        check((at::dpas_detail::resolve_variant(V::AUTO_FAST, m) == V::H32_SPLIT_SLM) == measured, "AUTO_FAST");
    }
    // 4. Flag parsing: default on, "0" off.
    unsetenv("B70_DSV41_EP_PREEXPORT_HALF");
    check(ep::env_flag_on_default_true("B70_DSV41_EP_PREEXPORT_HALF"), "default on");
    setenv("B70_DSV41_EP_PREEXPORT_HALF", "0", 1);
    check(!ep::env_flag_on_default_true("B70_DSV41_EP_PREEXPORT_HALF"), "0 is off");
    unsetenv("B70_DSV41_EP_PREEXPORT_HALF");
    std::printf("CPU checks=%d failures=0\n", checks);
}

#ifdef TEST_GPU_MODE
using hf = sycl::half;
using Clock = std::chrono::steady_clock;
namespace es = sycl::ext::intel::esimd;
using FusedKernel = at::dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>;
static_assert(FusedKernel::SLM_TOTAL_BYTES == 51392 &&
              FusedKernel::SLM_TOTAL_BYTES == at::dpas_detail::GroupedMlaDpasKernel<4, false, true, true>::SLM_TOTAL_BYTES,
              "fused pack keeps the H32_SPLIT_SLM SLM budget");

template <class T> struct Buf {
    sycl::queue& q;
    size_t n;
    T* p;
    Buf(sycl::queue& q, size_t n) : q(q), n(n), p(sycl::aligned_alloc_device<T>(64, n ? n : 1, q)) {
        if (!p) throw std::bad_alloc();
    }
    Buf(sycl::queue& q, const std::vector<T>& v) : Buf(q, v.size()) { upload(v); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { q.wait(); sycl::free(p, q); }
    size_t bytes() const { return n * sizeof(T); }
    void upload(const std::vector<T>& v) { q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw(); }
    std::vector<T> read(size_t count = 0) const {
        std::vector<T> v(count ? count : n);
        q.memcpy(v.data(), p, v.size() * sizeof(T)).wait_and_throw();
        return v;
    }
};

template <class T> void exact(const std::vector<T>& got, const std::vector<T>& ref, const char* what) {
    if (got.size() != ref.size()) throw std::runtime_error(what);
    if (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(T))) {
        size_t i = 0;
        while (!std::memcmp(&got[i], &ref[i], sizeof(T))) ++i;
        std::fprintf(stderr, "%s first mismatch at %zu\n", what, i);
        throw std::runtime_error(what);
    }
    ++checks;
}

template <class Fn> void rejects(Fn f, const char* what) {
    try { f(); } catch (const std::invalid_argument&) { ++checks; return; }
    throw std::runtime_error(what);
}

// ESIMD probe of the exact helper the fused epilogue inlines.
struct W20qPackProbeKernel {
    const float* x;
    hf* y;
    float* sx;
    size_t chunks;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t c = it.get_global_linear_id();
        if (c >= chunks) return;
        es::simd<float, 64> v = es::block_load<float, 64>(x + c * 64, es::properties{es::alignment<16>});
        es::simd<float, 2> s = at::dpas_detail::pack_hf_sum64(y + c * 64, v);
        es::scatter<float, 2>(sx + c * 2, es::simd<uint32_t, 2>(0u, 4u), s);
    }
};

void test_pack_probe(sycl::queue& q) {
    constexpr size_t chunks = 4096, n = chunks * 64;
    auto values = special_values(n, 0x5150u);
    // Every 64-chunk starts at a different offset into the special list and one
    // chunk carries a NaN, so ties, subnormals and overflows land in all lanes.
    for (size_t c = 1; c < 64; ++c)
        std::rotate_copy(values.begin(), values.begin() + c, values.begin() + 64, values.begin() + c * 64);
    values[64 * 70 + 5] = std::numeric_limits<float>::quiet_NaN();
    values[64 * 71 + 40] = -std::numeric_limits<float>::quiet_NaN();
    Buf<float> x(q, values), sx_ref(q, n / 32), sx(q, n / 32);
    Buf<hf> y_ref(q, n), y(q, n);
    q.memset(y.p, 0xff, y.bytes());
    q.memset(sx.p, 0xff, sx.bytes());
    pf::launch_pack_f32_to_fp16_sum(q, x.p, y_ref.p, sx_ref.p, 1, int(n));
    q.parallel_for(sycl::nd_range<1>{chunks, 64}, W20qPackProbeKernel{x.p, y.p, sx.p, chunks});
    q.wait_and_throw();
    const auto a = y.read(), b = y_ref.read();
    exact(a, b, "ESIMD vs PackF16SumKernel FP16 bits");
    const auto s = sx.read(), r = sx_ref.read();
    for (size_t i = 0; i < s.size(); ++i) {
        if (!same_bits(s[i], r[i])) {
            std::fprintf(stderr, "sum %zu got=%a ref=%a\n", i, s[i], r[i]);
            throw std::runtime_error("ESIMD vs PackF16SumKernel sum bits");
        }
        if (i < 2 * 64) check(same_bits(s[i], mirror_sum64(values.data() + i / 2 * 64)[i % 2]), "host mirror");
    }
    ++checks;
    size_t sub = 0, sat = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t h = std::bit_cast<uint16_t>(a[i]);
        sub += (h & 0x7c00u) == 0 && (h & 0x3ffu) != 0;
        sat += (h & 0x7fffu) == 0x7bffu;
    }
    check(sub > 0 && sat > 0, "probe covers subnormals and saturation");
    std::printf("PACK probe chunks=%zu fp16+sum 0-ULP subnormal=%zu saturated=%zu (incl. inf/NaN inputs)\n",
                chunks, sub, sat);
}

// ---------------------------------------------------------------- MLA fused pack
uint32_t xorshift(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

template <class T> std::vector<T> randoms(size_t n, uint32_t seed, float scale = 1.f) {
    std::vector<T> v(n);
    for (auto& x : v) x = T(float(int32_t(xorshift(seed) >> 8) - 8388608) * (scale / 8388608.f));
    return v;
}

struct Case {
    int pos, m, ratio, k;
    bool dense;
    V variant = V::H32_SPLIT_SLM;
    int selected() const { return ratio ? k : 0; }
    int rows() const { return selected() ? (pos + m) / ratio : 0; }
    std::vector<int32_t> ids(uint32_t seed) const {
        std::vector<int32_t> data(size_t(m) * selected(), -1);
        for (int i = 0; i < m && !data.empty(); ++i) {
            const int visible = (pos + i + 1) / ratio;
            auto first = data.begin() + size_t(i) * k;
            if (dense) {
                int left = std::min(visible, k);
                for (int j = 0; j < visible && left; ++j)
                    if (int(xorshift(seed) % (visible - j)) < left) first[k - left--] = j;
            } else {
                for (int j = 0; j < k; ++j) {
                    if ((j >= 32 && j < 48) || j % 7 == 3) continue;
                    if (j % 11 == 5) first[j] = visible + 1;
                    else if (visible) first[j] = int(xorshift(seed) % visible);
                }
            }
        }
        return data;
    }
};

struct Mla {
    sycl::queue& q;
    Case c;
    Buf<float> query, kv, sinks, out;
    Buf<hf> comp;
    Buf<int32_t> ids;
    Buf<hf> initial, ring, scratch, out_hf, ref_hf;
    Buf<float> out_sx, ref_sx;

    Mla(sycl::queue& q, Case c, uint32_t seed)
        : q(q), c(c), query(q, randoms<float>(size_t(c.m) * kRow, seed, 1.5f)),
          kv(q, randoms<float>(size_t(c.m) * at::kHeadDim, seed + 200)), sinks(q, sink_values(seed)),
          out(q, size_t(c.m) * kRow), comp(q, randoms<hf>(std::max<size_t>(1, size_t(c.rows()) * at::kCompRowHalfs), seed + 300)),
          ids(q, std::max<size_t>(1, size_t(c.m) * c.selected())), initial(q, randoms<hf>(at::kSwa * at::kHeadDim, seed + 500)),
          ring(q, at::kSwa * at::kHeadDim), scratch(q, size_t(c.m + at::kSwa) * at::kHeadDim),
          out_hf(q, size_t(c.m) * kRow), ref_hf(q, size_t(c.m) * kRow), out_sx(q, size_t(c.m) * kSums),
          ref_sx(q, size_t(c.m) * kSums) {
        const auto host_ids = c.ids(seed + 400);
        if (!host_ids.empty()) ids.upload(host_ids);
    }
    static std::vector<float> sink_values(uint32_t seed) {
        auto s = randoms<float>(at::kHeads, seed + 100, 3.f);
        s[0] = 0.f;
        s[1] = 20.f;
        s[2] = -std::numeric_limits<float>::infinity();
        return s;
    }
    void attend(hf* ring_p, float* f32, hf* h, float* sx, V v) {
        at::RawWindowCache cache{ring_p, ring.bytes()};
        at::attend_and_update_window_dpas(q, cache, query.p, kv.p, sinks.p, c.rows() ? comp.p : nullptr,
                                          c.selected() ? ids.p : nullptr, c.k, c.pos, c.m, c.ratio, scratch.p,
                                          f32, v, h, sx);
    }
    void reference(hf* ring_p) {
        attend(ring_p, out.p, nullptr, nullptr, V::H32_SPLIT_SLM);
        pf::launch_pack_f32_to_fp16_sum(q, out.p, ref_hf.p, ref_sx.p, c.m, kRow);
    }
    void fused(hf* ring_p) { attend(ring_p, nullptr, out_hf.p, out_sx.p, c.variant); }
    void reset() {
        q.memcpy(ring.p, initial.p, ring.bytes());
        q.memset(scratch.p, 0xa5, scratch.bytes());
    }

    void verify() {
        reset();
        q.memset(out.p, 0xff, out.bytes());
        reference(ring.p);
        const auto ref_ring = ring.read(), ref_scratch = scratch.read();
        const auto f32 = out.read();
        check(std::all_of(f32.begin(), f32.end(), [](float f) { return std::isfinite(f); }), "finite reference");
        reset();
        q.memset(out_hf.p, 0xff, out_hf.bytes());
        q.memset(out_sx.p, 0xff, out_sx.bytes());
        fused(ring.p);
        exact(out_hf.read(), ref_hf.read(), "fused FP16 output");
        exact(out_sx.read(), ref_sx.read(), "fused per-32 sums");
        exact(ring.read(), ref_ring, "ring");
        exact(scratch.read(), ref_scratch, "scratch");
    }

    void negatives() {
        auto call = [&](float* f32, hf* h, float* sx, V v = V::H32_SPLIT_SLM) {
            at::RawWindowCache cache{ring.p, ring.bytes()};
            at::attend_and_update_window_dpas(q, cache, query.p, kv.p, sinks.p, c.rows() ? comp.p : nullptr,
                                              c.selected() ? ids.p : nullptr, c.k, c.pos, c.m, c.ratio,
                                              scratch.p, f32, v, h, sx);
        };
        auto* H = out_hf.p;
        auto* S = out_sx.p;
        rejects([&] { call(nullptr, H, nullptr); }, "FP16 without sums");
        rejects([&] { call(nullptr, nullptr, S); }, "sums without FP16");
        rejects([&] { call(out.p, H, S); }, "both outputs");
        rejects([&] { call(out.p, H, nullptr); }, "FP32 + FP16 only");
        rejects([&] { call(nullptr, nullptr, nullptr); }, "no output");
        for (V v : {V::H16_SHARED_SLM, V::H16_Q2P1_OPT, V::H32_SHARED_SLM, V::H64_SHARED_SLM, V::H32_Q2P1,
                    V::H64_Q2P1})
            rejects([&] { call(nullptr, H, S, v); }, "fused pack on another variant");
        rejects([&] { call(nullptr, H + 1, S); }, "unaligned FP16");
        rejects([&] { call(nullptr, H + 16, S); }, "32-byte aligned FP16");
        rejects([&] { call(nullptr, H, S + 1); }, "unaligned sums");
        // 64-byte aligned aliases of every other buffer and of each other.
        rejects([&] { call(nullptr, H, reinterpret_cast<float*>(H + 64)); }, "sums inside FP16");
        rejects([&] { call(nullptr, reinterpret_cast<hf*>(S), S); }, "FP16 on sums");
        rejects([&] { call(nullptr, reinterpret_cast<hf*>(query.p), S); }, "FP16 on q_rot");
        rejects([&] { call(nullptr, H, query.p + 32); }, "sums on q_rot");
        rejects([&] { call(nullptr, ring.p, S); }, "FP16 on ring");
        rejects([&] { call(nullptr, scratch.p, S); }, "FP16 on scratch");
        rejects([&] { call(nullptr, H, reinterpret_cast<float*>(scratch.p)); }, "sums on scratch");
        rejects([&] { call(nullptr, H, kv.p); }, "sums on kv_rot");
        rejects([&] { call(nullptr, H, sinks.p); }, "sums on sinks");
        if (c.rows()) rejects([&] { call(nullptr, comp.p, S); }, "FP16 on comp rows");
        if (c.selected()) rejects([&] { call(nullptr, H, reinterpret_cast<float*>(ids.p)); }, "sums on top-k");
        q.wait_and_throw();
    }
};

void abba(Mla& t) {
    constexpr int rounds = 7;
    const int reps = t.c.m <= 64 ? 8 : 4;
    Buf<hf> rings(t.q, size_t(reps) * at::kSwa * at::kHeadDim);
    auto block = [&](bool fused) {
        for (int i = 0; i < reps; ++i)
            t.q.memcpy(rings.p + size_t(i) * at::kSwa * at::kHeadDim, t.initial.p, t.initial.bytes());
        t.q.wait_and_throw();
        const auto start = Clock::now();
        for (int i = 0; i < reps; ++i) {
            hf* r = rings.p + size_t(i) * at::kSwa * at::kHeadDim;
            if (fused) t.fused(r);
            else t.reference(r);
        }
        t.q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / reps;
    };
    block(false);
    block(true);
    std::array<double, rounds> a{}, b{};
    for (int i = 0; i < rounds; ++i) {
        const double a1 = block(false), b1 = block(true), b2 = block(true), a2 = block(false);
        a[i] = (a1 + a2) / 2;
        b[i] = (b1 + b2) / 2;
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::printf("ABBA MLA M=%d pos=%d ratio=%d k=%d rounds=%d reps=%d f32+pack_us=%.3f fused_us=%.3f speedup=%.4fx\n",
                t.c.m, t.c.pos, t.c.ratio, t.c.k, rounds, reps, a[rounds / 2], b[rounds / 2],
                a[rounds / 2] / b[rounds / 2]);
    std::fflush(stdout);
}

void test_mla(sycl::queue& q) {
    int cases = 0;
    size_t bytes = 0;
    std::vector<Case> list;
    for (int m : {16, 64, 256, 512}) {
        list.push_back({2048, m, 0, 512, true});
        list.push_back({2048, m, 2, 512, true});
    }
    list.push_back({2048, 64, 2, 512, false});
    list.push_back({127, 256, 2, 512, false});
    list.push_back({513, 64, 1, 512, false});
    list.push_back({0, 1, 2, 17, false, V::AUTO_FAST});
    list.push_back({127, 6, 2, 512, false, V::AUTO_FAST});
    list.push_back({513, 512, 2, 511, false, V::AUTO_FAST});
    for (const Case& c : list) {
        Mla t(q, c, 7000u + uint32_t(cases));
        t.verify();
        t.negatives();
        bytes += size_t(c.m) * (kRow * sizeof(hf) + kSums * sizeof(float));
        std::printf("MLA pos=%d M=%d ratio=%d k=%d dense=%d variant=%d fused hf+sx 0-ULP\n", c.pos, c.m, c.ratio,
                    c.k, int(c.dense), int(c.variant));
        ++cases;
    }
    std::printf("MLA cases=%d bytes_compared=%zu\n", cases, bytes);
    for (int m : {64, 256, 512}) {
        Mla t(q, {2048, m, 2, 512, true}, 9000u + uint32_t(m));
        abba(t);
    }
}

// ---------------------------------------------------------------- EP6 pre-export
constexpr int R = ep::kEpRanks, K = ep::kTopK, E = ep::kEmbd, MaxM = 64;

struct EpFixture {
    sycl::queue& q0;
    std::vector<sycl::queue> queues;
    std::array<sycl::queue*, R> qs{};
    std::array<int32_t*, R> tok{};
    std::array<float*, R> wt{};
    std::vector<int32_t> ids;
    std::vector<float> weights, shared;
    static constexpr int owner = 5;

    explicit EpFixture(sycl::queue& q) : q0(q), ids(MaxM * K), weights(MaxM * K), shared(size_t(MaxM) * E) {
        for (int r = 0; r < R; ++r) queues.emplace_back(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
        for (int r = 0; r < R; ++r) {
            qs[r] = &queues[r];
            tok[r] = sycl::malloc_host<int32_t>(MaxM * K, q);
            wt[r] = sycl::malloc_host<float>(MaxM * K, q);
        }
        std::mt19937 rng(0x20C05A5Au);
        for (int i = 0; i < MaxM * K; ++i) {
            const int m = i / K, k = i % K;
            ids[i] = ((k + m) % R) * ep::kExpertsPerRank + (m * 7 + k) % ep::kExpertsPerRank;
            weights[i] = float(11 + rng() % 30) / 128.f;
        }
        std::uniform_real_distribution<float> d(-.03f, .03f);
        for (auto& s : shared) s = d(rng);
    }
    ~EpFixture() {
        for (auto& qq : queues) qq.wait();
        for (int r = 0; r < R; ++r) {
            sycl::free(tok[r], q0);
            sycl::free(wt[r], q0);
        }
    }
    static std::vector<float> activations(uint32_t seed) {
        auto v = randoms<float>(size_t(MaxM) * E, seed, 2.f);
        v[0] = 1e6f;          // clamps to 65504 on the FP16 wire
        v[1] = -70000.f;
        v[2] = 112.5f * 0x1p-24f;
        v[3] = 1.f + 0x1p-11f;
        return v;
    }
    static float wire(float x) { return float(static_cast<_Float16>(std::clamp(x, -65504.0f, 65504.0f))); }

    // Pre-weighted hit rows: out[j] = x_wire[token_j] * w_j.
    struct Run {
        EpFixture* f;
        void operator()(int r, const ep::EpRankHit* hits, int n, const float* x, float* out, const hf* x_hf) const {
            for (int j = 0; j < n; ++j) {
                f->tok[r][j] = hits[j].token_idx;
                f->wt[r][j] = hits[j].weight;
            }
            const int32_t* t = f->tok[r];
            const float* w = f->wt[r];
            f->qs[r]->parallel_for(sycl::range<1>(size_t(n) * E), [=](sycl::id<1> i) {
                const size_t j = i[0] / E, d = i[0] % E, src = size_t(t[j]) * E + d;
                const float v = x_hf ? float(x_hf[src]) : x[src];
                out[i[0]] = v * w[j];
            });
        }
    };

    struct Result { std::vector<float> out, gather; };

    Result exchange(ep::Dsv41Ep6Comm& comm, int own, int m, const float* x, const float* shexp, float* out, bool half,
                    bool read = true) {
        comm.exchange_moe_ep6_prepared(own, m, x, ids.data(), weights.data(), Run{this}, shexp, out, [] {},
                                       [](int, const ep::EpRankHit*, int) {}, nullptr, half, false);
        if (!read) return {};
        // Async combine: owner_out_dev is only final after the pending combine.
        comm.wait_pending_combines();
        Result res;
        res.out.resize(size_t(m) * E);
        res.gather.resize(size_t(m) * K * E);
        q0.memcpy(res.out.data(), out, res.out.size() * sizeof(float)).wait_and_throw();
        const float* g = comm.last_gather_dev(own);
        q0.memcpy(res.gather.data(), g, res.gather.size() * sizeof(float)).wait_and_throw();
        return res;
    }

    // Closed-form oracle: gather slot (m, k) = wire(x[m]) * w[m, k], combined by the CPU fold.
    void oracle(const Result& got, const std::vector<float>& x, int m, bool half) {
        std::vector<float> slots(size_t(m) * K * E), sum(size_t(m) * E);
        for (int t = 0; t < m; ++t)
            for (int k = 0; k < K; ++k)
                for (int d = 0; d < E; ++d) {
                    const float v = x[size_t(t) * E + d];
                    slots[(size_t(t) * K + k) * E + d] = (half ? wire(v) : v) * weights[size_t(t) * K + k];
                }
        exact(got.gather, slots, "EP6 gather oracle");
        ep::combine_ep6_slots_cpu(slots.data(), shared.data(), sum.data(), m);
        exact(got.out, sum, "EP6 combine oracle");
    }

    void test() {
        unsetenv("B70_DSV41_EP_PREEXPORT_HALF");
        unsetenv("B70_DSV41_EP_PREEXPORT_X");
        unsetenv("B70_DSV41_EP_OVERLAP");
        setenv("B70_DSV41_EP_P2P", "1", 1);
        setenv("B70_DSV41_EP_ASYNC_COMBINE", "1", 1);
        const auto host_x = activations(0x20C11234u), host_x2 = activations(0x20C24321u);
        Buf<float> x(q0, host_x), x2(q0, host_x2), shexp(q0, shared), out(q0, size_t(MaxM) * E);
        Buf<float> outs(q0, size_t(R) * MaxM * E);
        std::vector<std::unique_ptr<Buf<float>>> xs;
        std::vector<std::vector<float>> host_xs;
        for (int s = 0; s < R; ++s) {
            host_xs.push_back(activations(0x7000u + s));
            xs.push_back(std::make_unique<Buf<float>>(q0, host_xs.back()));
        }

        ep::Dsv41Ep6Comm comm(qs, MaxM, 0, 1, ep::ep_p2p_mode_from_env(), false);
        check(comm.same_device() && comm.p2p_edge_count() == 30 && comm.overlap_enabled() &&
              comm.preexport_x_enabled() && comm.preexport_half_enabled() && comm.async_combine_enabled(),
              "EP6 fixture flags");
        int consumed = 0;
        auto consumed_is = [&](int n, const char* what) { check(comm.preexport_half_consumed() == uint64_t(n), what); };

        // Rejections leave nothing pending.
        check(!comm.try_enqueue_preexport_x_half(owner, nullptr, 8), "null source");
        check(!comm.try_enqueue_preexport_x_half(-1, x.p, 8) && !comm.try_enqueue_preexport_x_half(R, x.p, 8),
              "rank range");
        check(!comm.try_enqueue_preexport_x_half(owner, x.p, 0) &&
              !comm.try_enqueue_preexport_x_half(owner, x.p, MaxM + 1), "M range");
        check(!comm.try_enqueue_preexport_x_half(owner, x.p + 1, 8) &&
              !comm.try_enqueue_preexport_x_half(owner, x.p + 2, 8), "16-byte source alignment");
        // A rejected half pre-export also drops an earlier FP32 one.
        check(comm.try_enqueue_preexport_x(owner, x.p, 8), "FP32 pre-export");
        check(!comm.try_enqueue_preexport_x_half(owner, x.p + 1, 8), "unaligned after FP32");

        for (int m : {1, 6, 8, 64}) {
            const auto base_h = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
            oracle(base_h, host_x, m, true);
            const auto base_f = exchange(comm, owner, m, x.p, shexp.p, out.p, false);
            oracle(base_f, host_x, m, false);
            consumed_is(consumed, "no pre-export consumed yet");

            // Matching FP16 pre-export: consumed, identical bits.
            check(comm.try_enqueue_preexport_x_half(owner, x.p, m), "half pre-export accepted");
            auto r = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
            consumed_is(++consumed, "half pre-export consumed");
            exact(r.out, base_h.out, "pre-export FP16 combine");
            exact(r.gather, base_h.gather, "pre-export FP16 gather");

            // The exchange really skips its pack: overwrite x after the pre-export
            // on the owner queue; the exchange still sees the pre-exported bits.
            check(comm.try_enqueue_preexport_x_half(owner, x.p, m), "half pre-export accepted (skip proof)");
            qs[owner]->fill(x.p, 7.0f, size_t(m) * E);
            r = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
            consumed_is(++consumed, "skip proof consumed");
            exact(r.out, base_h.out, "pack skipped, pre-exported bits used");
            x.upload(host_x);

            // Wire mismatches are ignored and give their own baseline bits.
            check(comm.try_enqueue_preexport_x_half(owner, x.p, m), "half then FP32 wire");
            r = exchange(comm, owner, m, x.p, shexp.p, out.p, false);
            exact(r.out, base_f.out, "half pre-export, FP32 exchange");
            exact(r.gather, base_f.gather, "half pre-export, FP32 gather");
            check(comm.try_enqueue_preexport_x(owner, x.p, m), "FP32 then FP16 wire");
            r = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
            exact(r.out, base_h.out, "FP32 pre-export, FP16 exchange");
            check(comm.try_enqueue_preexport_x(owner, x.p, m), "FP32 matching");
            r = exchange(comm, owner, m, x.p, shexp.p, out.p, false);
            exact(r.out, base_f.out, "FP32 pre-export unchanged");
            // Source, M and owner mismatches.
            check(comm.try_enqueue_preexport_x_half(owner, x2.p, m), "other source");
            r = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
            exact(r.out, base_h.out, "source mismatch");
            if (m > 1) {
                check(comm.try_enqueue_preexport_x_half(owner, x.p, m - 1), "other M");
                r = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
                exact(r.out, base_h.out, "M mismatch");
            }
            check(comm.try_enqueue_preexport_x_half(0, x.p, m), "other owner");
            r = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
            exact(r.out, base_h.out, "owner mismatch");
            // Phase flip: an intervening exchange invalidates the pre-export.
            check(comm.try_enqueue_preexport_x_half(owner, x.p, m), "phase flip");
            (void)exchange(comm, owner, m, x2.p, shexp.p, out.p, true, false);
            r = exchange(comm, owner, m, x.p, shexp.p, out.p, true);
            exact(r.out, base_h.out, "phase flip");
            consumed_is(consumed, "mismatches never consumed");
            std::printf("EP6 M=%d half pre-export 0-ULP; skip proof; 6 mismatch kinds ignored\n", m);
        }

        // Rotating owners, both phases, no host waits between exchanges.
        constexpr int m = MaxM;
        std::vector<float> ref(size_t(R) * m * E);
        for (int pass = 0; pass < 2; ++pass) {
            for (int s = 0; s < R; ++s) {
                const int o = (owner + s) % R;
                if (pass) check(comm.try_enqueue_preexport_x_half(o, xs[s]->p, m), "rotating pre-export");
                (void)exchange(comm, o, m, xs[s]->p, shexp.p, outs.p + size_t(s) * m * E, true, false);
            }
            comm.wait_pending_combines();
            for (auto& qq : queues) qq.wait_and_throw();
            const auto got = outs.read();
            if (!pass) ref = got;
            else exact(got, ref, "rotating owner pre-export");
        }
        consumed += R;
        consumed_is(consumed, "rotating consumed");
        for (int s = 0; s < R; ++s) {
            const std::vector<float> one(ref.begin() + size_t(s) * m * E, ref.begin() + size_t(s + 1) * m * E);
            std::vector<float> sum(size_t(m) * E), slots(size_t(m) * K * E);
            for (int t = 0; t < m; ++t)
                for (int k = 0; k < K; ++k)
                    for (int d = 0; d < E; ++d)
                        slots[(size_t(t) * K + k) * E + d] = wire(host_xs[s][size_t(t) * E + d]) * weights[size_t(t) * K + k];
            ep::combine_ep6_slots_cpu(slots.data(), shared.data(), sum.data(), m);
            exact(one, sum, "rotating oracle");
        }
        std::puts("EP6 rotating owners x6, both phases, async combine: pre-export 0-ULP");
        const auto base_h = exchange(comm, owner, 6, x.p, shexp.p, out.p, true);

        // Flags off and P2P off reject the pre-export; the exchange still matches.
        for (const char* flag : {"B70_DSV41_EP_PREEXPORT_HALF", "B70_DSV41_EP_PREEXPORT_X", "B70_DSV41_EP_OVERLAP"}) {
            setenv(flag, "0", 1);
            ep::Dsv41Ep6Comm off(qs, MaxM, 0, 1, ep::ep_p2p_mode_from_env(), false);
            unsetenv(flag);
            check(!off.try_enqueue_preexport_x_half(owner, x.p, 6), "flag off rejects");
            const auto r = exchange(off, owner, 6, x.p, shexp.p, out.p, true);
            exact(r.out, base_h.out, "flag off exchange");
            check(off.preexport_half_consumed() == 0, "flag off consumed");
        }
        setenv("B70_DSV41_EP_P2P", "off", 1);
        {
            ep::Dsv41Ep6Comm staged(qs, MaxM, 0, 1, ep::ep_p2p_mode_from_env(), false);
            check(staged.p2p_edge_count() == 0, "P2P off fixture");
            check(!staged.try_enqueue_preexport_x_half(owner, x.p, 6), "no-p2p rejects");
            const auto r = exchange(staged, owner, 6, x.p, shexp.p, out.p, true);
            exact(r.out, base_h.out, "no-p2p FP16 staged exchange");
            oracle(r, host_x, 6, true);
        }
        setenv("B70_DSV41_EP_P2P", "1", 1);
        std::puts("EP6 PREEXPORT_HALF=0 / PREEXPORT_X=0 / OVERLAP=0 / P2P=off reject cleanly, exchange exact");
    }
};

void gpu_test() {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    check(selector && !std::strcmp(selector, "level_zero:5"), "requires ONEAPI_DEVICE_SELECTOR=level_zero:5");
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    std::string pci = "?";
    if (dev.has(sycl::aspect::ext_intel_pci_address))
        pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("%s %s pci=%s\n", selector, dev.get_info<sycl::info::device::name>().c_str(), pci.c_str());
    check(pci == "0000:e3:00.0", "expected Card 5 PCI address");
    test_pack_probe(q);
    test_mla(q);
    EpFixture(q).test();
}
#endif
}  // namespace

int main() {
    try {
        cpu_test();
#ifdef TEST_GPU_MODE
        checks = 0;
        gpu_test();
        std::printf("GPU checks=%d failures=0\n", checks);
#endif
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
