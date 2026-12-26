// Wave-29M (Card 4): INT8 wq_b + RoPE that stores FP16 rows, and the H64 MLA kernels that read them (B70_DSV41_MLA_Q_HF), against
// FP32 rows and the single-Q kernels. 0 ULP for Q8_0_P and Q6_K, with |q| > 65504, +-Inf and NaN, with and without out_sx, and the
// rejections of the launchers. Modes: gate | abba (cold DRAM, wq_b + MLA).   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include <sycl/sycl.hpp>
#include "deepseek41_mla_int8_fast.hpp"
#include "deepseek41_q6k5k_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace b70::dsv41_attn;
namespace mf = b70::dsv41_mla_fast;
namespace i8 = b70::dsv41_q8p_int8;
namespace q6 = b70::dsv41_q6k5k_int8;
using hf = sycl::half;
namespace {
constexpr int MM = 512, NC = 8200, W = kMaxWideSlots;
constexpr size_t Rw = size_t(kHeads) * kHeadDim, RING = size_t(kSwa) * kHeadDim, GUARD = 1024;
constexpr size_t kQ8 = size_t(i8::kQDim) * i8::kQLora / 32 * 34, kQ6W = size_t(i8::kQDim / 16) * (i8::kQLora / 256) * 840;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) { ++cases; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } }
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

// The conversion of the MLA query load.
struct ToHalf {
    const float* x;
    hf* y;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const size_t o = it.get_global_linear_id() * 16;
        const es::simd<float, 16> v = es::block_load<float, 16>(x + o, es::properties{es::alignment<4>});
        es::block_store<hf, 16>(y + o, es::simd<hf, 16>(v), es::properties{es::alignment<4>});
    }
};

struct Rig {
    sycl::queue& q;
    std::vector<void*> v;
    uint8_t* w[2];
    hf *x, *yh, *ref, *comp, *ring0, *ring, *win, *hfo;
    float *cs, *yf, *kv, *sinks, *sx, *attn;
    int32_t* top;
    void* scratch;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    template <class T> void fill(T* p, size_t n, uint32_t seed, float scale) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed), t = mix(r + 77);
            p[i] = T(((float(r & 0xffff) + float(r >> 16) + float(t & 0xffff) + float(t >> 16)) / 65536.f - 2.f) * 1.732f * scale);
        });
    }
    template <class T> std::vector<T> rd(const T* p, size_t n) {
        q.wait_and_throw();
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait();
        return h;
    }
    explicit Rig(sycl::queue& queue) : q(queue) {
        w[0] = get<uint8_t>(kQ8);
        w[1] = get<uint8_t>(kQ6W * 4);
        uint8_t* a = w[0];
        q.parallel_for(sycl::range<1>(kQ8 / 4), [=](sycl::id<1> i) { reinterpret_cast<uint32_t*>(a)[i] = mix(uint32_t(i) + 5u); });
        fill(reinterpret_cast<hf*>(a + size_t(i8::kQDim) * i8::kQLora), size_t(i8::kQDim) * i8::kQLora / 32, 3, 6e-4f);
        auto* t = reinterpret_cast<uint32_t*>(w[1]);
        q.parallel_for(sycl::range<1>(kQ6W), [=](sycl::id<1> i) {
            const uint32_t r = mix(uint32_t(i) + 99u);
            const size_t d = i[0] % 840;
            if (d < 832) { t[i] = r; return; }
            const hf z[2] = {hf(1e-5f + float(r & 0xffff) * 3e-10f), hf(1e-5f + float(r >> 16) * 3e-10f)};
            t[i] = sycl::bit_cast<uint32_t>(sycl::vec<hf, 2>(z[0], z[1]));
        });
        x = get<hf>(size_t(MM) * i8::kQLora);
        cs = get<float>(size_t(MM) * 64);
        yf = get<float>(MM * Rw + GUARD);
        yh = get<hf>(MM * Rw + GUARD);
        ref = get<hf>(MM * Rw);
        scratch = get<uint8_t>(i8::rows_bytes(MM, i8::kQLora));
        kv = get<float>(size_t(MM) * kHeadDim);
        sinks = get<float>(kHeads);
        comp = get<hf>(size_t(NC) * kCompRowHalfs);
        ring0 = get<hf>(W * RING);
        ring = get<hf>(W * RING);
        win = get<hf>(std::max(size_t(MM + kSwa) * kHeadDim, W * (RING + kHeadDim)));
        top = get<int32_t>(size_t(MM) * kTopK);
        hfo = get<hf>(MM * Rw + GUARD);
        sx = get<float>(MM * Rw / 32 + GUARD);
        attn = get<float>(W * Rw + GUARD);
        fill(kv, size_t(MM) * kHeadDim, 12, 1.0f);
        fill(sinks, kHeads, 13, 2.0f);
        fill(comp, size_t(NC) * kCompRowHalfs, 14, 1.0f);
        fill(ring0, W * RING, 15, 1.0f);
        q.memcpy(ring, ring0, W * RING * 2);
        std::vector<int32_t> ids(size_t(MM) * kTopK);
        std::mt19937 g(7);
        for (int m = 0; m < MM; ++m)
            for (int k = 0; k < kTopK; ++k) ids[size_t(m) * kTopK + k] = k * 7 + int(g() % 7u);   // ascending, below 3584
        q.memcpy(top, ids.data(), ids.size() * 4).wait();
        inputs(false);
    }
    ~Rig() { q.wait(); for (void* p : v) sycl::free(p, q); }
    // Special rows: 1 large (|q| > 65504), 3 NaN activations, 5 a RoPE table that overflows to +-Inf and NaN, 7 a zero row, 9 tiny.
    void inputs(bool special) {
        fill(x, size_t(MM) * i8::kQLora, 21, 1.0f);
        float* c = cs;
        q.parallel_for(sycl::range<1>(size_t(MM) * 64), [=](sycl::id<1> i) {
            const float a = float(i[0] / 64 + 1) * 0.37f * float(i[0] % 32 + 1);
            c[i] = i[0] % 64 < 32 ? sycl::cos(a) : sycl::sin(a);
        });
        if (special) {
            hf* xx = x;
            q.parallel_for(sycl::range<1>(size_t(MM) * i8::kQLora), [=](sycl::id<1> i) {
                const size_t r = (i[0] / i8::kQLora) % 16, k = i[0] % i8::kQLora;
                if (r == 1) xx[i] = hf(float(xx[i]) * 2e4f);
                if (r == 3 && k == 11) xx[i] = std::numeric_limits<hf>::quiet_NaN();
                if (r == 7) xx[i] = hf(0.f);
                if (r == 9) xx[i] = hf(float(xx[i]) * 1e-5f);
            });
            q.parallel_for(sycl::range<1>(size_t(MM) * 64), [=](sycl::id<1> i) { if ((i[0] / 64) % 16 == 5) c[i] *= 3e38f; });
        }
        q.wait();
    }
    template <class T> bool wqb(int f, T* y, int M) {
        return f ? q6::try_wqb_rope(q, w[1], x, scratch, y, cs, M) : i8::try_wqb_rope(q, w[0], x, scratch, y, cs, M);
    }
    bool ragged(const float* qf, const hf* qh, float* s, int M, int pos, int ratio, bool h64 = true, bool sp = true, bool sq = true) {
        RawWindowCache c{ring, RING * 2};
        struct Drop { RawWindowCache& c; ~Drop() { c.ring_f16 = nullptr; } } drop{c};
        return mf::try_attend_and_update_window(q, c, qf, kv, sinks, comp, top, ratio ? kTopK : 0, pos, M, ratio, win, hfo, s, 0,
                                                h64, sp, sq, qh);
    }
    WideAttnSlots slots(int M, int pos, int ratio) const {
        WideAttnSlots s{};
        for (int m = 0; m < M; ++m) {
            const int p = pos + m % 7, nc = ratio ? (p + 1) / ratio : 0;
            s.ring_f16[m] = ring + size_t(m) * RING;
            s.comp_rows_f16[m] = ratio ? comp : nullptr;
            s.pos[m] = p; s.prev[m] = std::min(p, kSwa - 1); s.n_comp[m] = nc; s.k_sel[m] = std::min(nc, kTopK);
        }
        return s;
    }
    bool wide(const WideAttnSlots& s, const float* qf, const hf* qh, int M, int ratio, bool direct = true, bool h64 = true, bool fuse = true,
              bool sp = true, bool sq = true) {
        return mf::try_attend_wide_woa_int8(q, s, qf, kv, sinks, top, M, ratio, win, attn, direct, h64, fuse, sp, sq, qh);
    }
};
template <class T> bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}
template <class T> bool all5a(const std::vector<T>& a, size_t from) {
    const auto* p = reinterpret_cast<const uint8_t*>(a.data());
    return std::all_of(p + from * sizeof(T), p + a.size() * sizeof(T), [](uint8_t c) { return c == 0x5a; });
}

void gate(Rig& r) {
    auto& q = r.q;
    for (int special = 0; special < 2; ++special) {
        r.inputs(special);
        for (int f = 0; f < 2; ++f)
            for (int M : {17, 24, 32, 256, 300, 511, 512}) {
                const std::string at = std::string(f ? "Q6_K" : "Q8_0_P") + (special ? " special" : "") + " M=" + std::to_string(M);
                const size_t n = size_t(M) * Rw;
                q.memset(r.yh, 0x5a, (MM * Rw + GUARD) * 2);
                if (!r.wqb(f, r.yf, M) || !r.wqb(f, r.yh, M)) throw std::runtime_error("wq_b declined " + at);
                q.parallel_for(sycl::nd_range<1>(n / 16, 1), ToHalf{r.yf, r.ref});
                const auto a = r.rd(r.ref, n), b = r.rd(r.yh, n + GUARD);
                const auto fl = r.rd(r.yf, n);
                size_t bad = 0, big = 0, inf = 0, nan = 0;
                for (size_t i = 0; i < n; ++i) {
                    bad += std::memcmp(&a[i], &b[i], 2) != 0;
                    big += std::isfinite(fl[i]) && std::abs(fl[i]) > 65504.f;
                    inf += std::isinf(fl[i]);
                    nan += std::isnan(fl[i]);
                }
                check(!bad && all5a(b, n), at + " wq_b bits or guard");
                if (special) check(big && inf && nan, at + " covers large, Inf and NaN");
                int mla = 0;
                for (const auto& [pos, ratio] : {std::pair{4096, 1}, std::pair{4097, 2}, std::pair{0, 0}}) {
                    const std::string p = at + " pos=" + std::to_string(pos);
                    if (M <= 32) {
                        const auto s = r.slots(M, pos, ratio);
                        const auto run = [&](bool h) {
                            q.memcpy(r.ring, r.ring0, W * RING * 2);
                            q.memset(r.attn, 0x5a, (W * Rw + GUARD) * 4);
                            if (!r.wide(s, h ? nullptr : r.yf, h ? r.yh : nullptr, M, ratio)) throw std::runtime_error("wide declined " + p);
                            return std::pair{r.rd(reinterpret_cast<uint8_t*>(r.attn), (W * Rw + GUARD) * 4), r.rd(r.ring, W * RING)};
                        };
                        const auto x = run(false), y = run(true);
                        const bool ok = same(x.first, y.first) && same(x.second, y.second);
                        check(ok, p + " wide MLA bits");
                        check(!same(x.second, r.rd(r.ring0, W * RING)), p + " ring written");
                        mla += ok;
                        continue;
                    }
                    const auto run = [&](bool h, bool s) {
                        q.memcpy(r.ring, r.ring0, RING * 2);
                        q.memset(r.hfo, 0x5a, (MM * Rw + GUARD) * 2);
                        q.memset(r.sx, 0x5a, (MM * Rw / 32 + GUARD) * 4);
                        if (!r.ragged(h ? nullptr : r.yf, h ? r.yh : nullptr, s ? r.sx : nullptr, M, pos, ratio))
                            throw std::runtime_error("ragged declined " + p);
                        return std::tuple{r.rd(r.hfo, n + GUARD), r.rd(r.ring, RING), r.rd(r.sx, MM * Rw / 32 + GUARD)};
                    };
                    const auto x = run(false, true);
                    check(all5a(std::get<0>(x), n), p + " guard");
                    for (int c = 1; c < 4; ++c) {   // 1: FP16 q, 2: FP16 q without sums, 3: FP32 q without sums
                        const auto y = run(c < 3, c == 1);
                        const bool ok = same(std::get<0>(x), std::get<0>(y)) && same(std::get<1>(x), std::get<1>(y)) &&
                                        (c == 1 ? same(std::get<2>(x), std::get<2>(y)) : all5a(std::get<2>(y), 0));
                        check(ok, p + " ragged MLA bits, arm " + std::to_string(c));
                        mla += ok;
                    }
                }
                printf("%-26s | wq_b diff %zu of %zu | |q|>65504 %zu, Inf %zu, NaN %zu | MLA equal %d\n", at.c_str(), bad, n, big, inf, nan, mla);
            }
    }
    // The prequant entry of the wide step (and Q6_K v2=false at M<=32, incl. special values).
    for (int special = 0; special < 2; ++special) {
        r.inputs(special);
        const int M = 32;
        const auto rows = i8::rows_at(r.scratch, M, i8::kQLora);
        i8::launch_quant(q, i8::FromRows<hf>{r.x}, rows, M, i8::kQLora);
        const bool ok_q8 = i8::try_wqb_rope_prequant(q, r.w[0], rows, r.yh, r.cs, M) && r.wqb(0, r.yf, M);
        q.parallel_for(sycl::nd_range<1>(M * Rw / 16, 1), ToHalf{r.yf, r.ref});
        check(ok_q8 && same(r.rd(r.ref, M * Rw), r.rd(r.yh, M * Rw)), "prequant Q8_0_P");
        for (int v2 = 0; v2 < 2; ++v2) {
            i8::launch_quant(q, i8::FromRows<hf>{r.x}, rows, M, i8::kQLora);
            const bool ok_q6 = q6::try_wqb_rope_prequant(q, r.w[1], rows, r.yh, r.cs, M, bool(v2)) &&
                               q6::try_wqb_rope(q, r.w[1], r.x, r.scratch, r.yf, r.cs, M, bool(v2));
            q.parallel_for(sycl::nd_range<1>(M * Rw / 16, 1), ToHalf{r.yf, r.ref});
            check(ok_q6 && same(r.rd(r.ref, M * Rw), r.rd(r.yh, M * Rw)), v2 ? "prequant Q6_K v2=1" : "prequant Q6_K v2=0");
            if (!v2) {
                const bool ok_raw = q6::try_wqb_rope(q, r.w[1], r.x, r.scratch, r.yh, r.cs, M, false);
                check(ok_raw && same(r.rd(r.ref, M * Rw), r.rd(r.yh, M * Rw)), "raw Q6_K v2=0");
            }
        }
    }
    check(!i8::try_wqb_rope(q, r.w[0], r.x, r.yh, r.yh, r.cs, 32), "Q8_0_P rejects overlapping scratch/y");
    // Rejections: each must throw (never return, never submit).
    const auto throws = [&](const char* what, auto&& f) {
        q.memset(r.hfo, 0x5a, 4096).wait();
        q.memset(r.attn, 0x5a, 4096).wait();
        bool t = false;
        try { (void)f(); } catch (const std::invalid_argument&) { t = true; }
        check(t && all5a(r.rd(r.hfo, 2048), 0) && all5a(r.rd(r.attn, 1024), 0), std::string("fail closed: ") + what);
    };
    using WS = WideAttnSlots;
    const WS s = r.slots(32, 4096, 1);
    throws("ragged M=128", [&] { return r.ragged(nullptr, r.yh, r.sx, 128, 4096, 1); });
    throws("ragged M=8", [&] { return r.ragged(nullptr, r.yh, r.sx, 8, 4096, 1); });
    throws("ragged no h64", [&] { return r.ragged(nullptr, r.yh, r.sx, 256, 4096, 1, false); });
    throws("ragged no single P", [&] { return r.ragged(nullptr, r.yh, r.sx, 256, 4096, 1, true, false); });
    throws("ragged no single Q", [&] { return r.ragged(nullptr, r.yh, r.sx, 256, 4096, 1, true, true, false); });
    throws("ragged both queries", [&] { return r.ragged(r.yf, r.yh, r.sx, 256, 4096, 1); });
    throws("ragged misaligned", [&] { return r.ragged(nullptr, r.yh + 16, r.sx, 256, 4096, 1); });
    throws("ragged null queries", [&] { return r.ragged(nullptr, nullptr, r.sx, 256, 4096, 1); });
    throws("ragged FP32 no sums, M=128", [&] { return r.ragged(r.yf, nullptr, nullptr, 128, 4096, 1); });
    throws("ragged FP32 no sums, pair of Q", [&] { return r.ragged(r.yf, nullptr, nullptr, 256, 4096, 1, true, true, false); });
    throws("wide M=16", [&] { return r.wide(s, nullptr, r.yh, 16, 1); });
    throws("wide not direct", [&] { return r.wide(s, nullptr, r.yh, 32, 1, false); });
    throws("wide no h64", [&] { return r.wide(s, nullptr, r.yh, 32, 1, true, false); });
    throws("wide no fused ring", [&] { return r.wide(s, nullptr, r.yh, 32, 1, true, true, false); });
    throws("wide no single P", [&] { return r.wide(s, nullptr, r.yh, 32, 1, true, true, true, false); });
    throws("wide no single Q", [&] { return r.wide(s, nullptr, r.yh, 32, 1, true, true, true, true, false); });
    throws("wide both queries", [&] { return r.wide(s, r.yf, r.yh, 32, 1); });
    throws("wide misaligned", [&] { return r.wide(s, nullptr, r.yh + 16, 32, 1); });
    const auto broken = [&](const char* what, auto&& edit) {
        WS b = s;
        edit(b);
        throws(what, [&] { return r.wide(b, nullptr, r.yh, 32, 1); });
    };
    broken("wide misaligned ring", [&](WS& b) { b.ring_f16[3] += 2; });
    broken("wide shared ring", [&](WS& b) { b.ring_f16[3] = b.ring_f16[4]; });
    broken("wide misaligned comp", [&](WS& b) { b.comp_rows_f16[3] += 2; });
    broken("wide negative k_sel", [&](WS& b) { b.k_sel[3] = -1; });
    broken("wide position", [&](WS& b) { b.pos[3] = 1 << 21; });
    throws("wide queries over the output", [&] { return r.wide(s, nullptr, reinterpret_cast<hf*>(r.attn), 32, 1); });
    check(!r.wqb(0, r.yh, 128) && !r.wqb(1, r.yh, 128), "wq_b declines FP16 rows at M=128");
}

double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
void abba(Rig& r) {
    auto& q = r.q;
    constexpr size_t N = (96u << 20) / 4;
    auto* ev = r.get<uint32_t>(N);
    auto* sink = r.get<uint32_t>(16);
    q.memset(ev, 0, N * 4).wait();
    const auto cold = [&] {
        q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { uint32_t s = 0; for (size_t j = i[0]; j < N / 16; j += 4096) s += ev[j * 16]; if (s == 0x12345678u) *sink = s; }).wait();
    };
    for (int f = 0; f < 2; ++f)
        for (int M : {17, 24, 32, 256, 384, 512}) {
            const auto s = r.slots(std::min(M, W), 4096, 1);
            // part 0: wq_b + RoPE, then the MLA; 1: wq_b only; 2: MLA only.
            const auto timed = [&](bool h, int part) {
                cold();
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                if (part != 2) ok = h ? r.wqb(f, r.yh, M) : r.wqb(f, r.yf, M);
                const float* qf = h ? nullptr : r.yf;
                const hf* qh = h ? r.yh : nullptr;
                if (part != 1) ok = ok && (M <= 32 ? r.wide(s, qf, qh, M, 1) : r.ragged(qf, qh, h ? nullptr : r.sx, M, 4096, 1));
                q.wait_and_throw();
                if (!ok) throw std::runtime_error("abba declined");
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            };
            printf("%-6s M=%-3d", f ? "Q6_K" : "Q8_0_P", M);
            for (int part = 0; part < 3; ++part) {
                std::vector<double> a, b;
                for (int i = 0; i < 4; ++i) { timed(false, part); timed(true, part); }
                for (int i = 0; i < 15; ++i) { a.push_back(timed(false, part)); b.push_back(timed(true, part)); b.push_back(timed(true, part)); a.push_back(timed(false, part)); }
                printf(" | %s %7.1f -> %7.1f us %.3fx", part == 0 ? "wq_b+MLA" : part == 1 ? "wq_b" : "MLA", med(a), med(b), med(a) / med(b));
            }
            printf("\n");
            fflush(stdout);
        }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    if (mode != "gate" && mode != "abba") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    Rig r(q);
    if (mode == "abba") { abba(r); return 0; }
    gate(r);
    printf("%s mla_q_hf: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
