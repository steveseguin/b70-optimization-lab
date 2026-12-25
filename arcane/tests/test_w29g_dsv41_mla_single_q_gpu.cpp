// Wave-29G (Card 4): RaggedH64Kernel<false, false> and WideDirectH64Kernel<.., false, false> (single FP16 Q on top of the single
// FP16 P, B70_DSV41_MLA_SINGLE_Q) against the shipped <false, true>, and both against FP64. relL2 <= 1e-3 for normal Q and for Q
// with four dims x 40; |Q| = 1e3 is reported and only has to stay below 1e-2. Ring bits, guards, padding, NaN / Inf / sinks.
// Modes: gate | abba (cold DRAM).   ONEAPI_DEVICE_SELECTOR=level_zero:4 ./a.out gate
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() { std::puts("SKIPPED: needs an Xe2 SYCL GPU build"); return 0; }
#else
#include <sycl/sycl.hpp>
#include "deepseek41_mla_int8_fast.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace b70::dsv41_attn;
namespace mf = b70::dsv41_mla_fast;
using hf = sycl::half;
namespace {
constexpr int W = kMaxWideSlots, NC = 8200;
constexpr size_t Rw = size_t(kHeads) * kHeadDim, RING = size_t(kSwa) * kHeadDim, GUARD = 64;
int fails = 0, cases = 0;
void check(bool ok, const std::string& what) { ++cases; if (!ok) { ++fails; printf("FAIL %s\n", what.c_str()); } }
uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }

struct Pool {
    sycl::queue& q;
    std::vector<void*> v;
    template <class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        v.push_back(p);
        return p;
    }
    // row: dims 37, 290, 450 and 509 of every row of that length x 40.
    template <class T> void fill(T* p, size_t n, uint32_t seed, float scale, size_t row = 0) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const uint32_t r = mix(uint32_t(i) * 0x9E3779B9u ^ seed), t = mix(r + 77);
            float v = ((float(r & 0xffff) + float(r >> 16) + float(t & 0xffff) + float(t >> 16)) / 65536.f - 2.f) * 1.732f * scale;
            if (row) {
                const size_t d = i[0] % row;
                if (d == 37 || d == 290 || d == 450 || d == 509) v *= 40.f;
            }
            p[i] = T(v);
        });
    }
    template <class T> std::vector<T> rd(const T* p, size_t n) {
        q.wait();
        std::vector<T> h(n);
        q.memcpy(h.data(), p, n * sizeof(T)).wait();
        return h;
    }
    ~Pool() { q.wait(); for (void* p : v) sycl::free(p, q); }
};

double rel_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0.0, n = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(b[i]) - double(a[i]);
        e += d * d;
        n += double(a[i]) * double(a[i]);
    }
    return n > 0.0 ? std::sqrt(e / n) : std::sqrt(e);
}

double rel_hf(const std::vector<hf>& a, const std::vector<hf>& b) {
    double e = 0.0, n = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = double(float(a[i])), y = double(float(b[i]));
        const double d = y - x;
        e += d * d;
        n += x * x;
    }
    return n > 0.0 ? std::sqrt(e / n) : std::sqrt(e);
}

std::vector<int32_t> make_ids(int M, int pos0, int ratio, int k, uint32_t seed, bool step) {
    std::mt19937 g(seed);
    std::vector<int32_t> o(size_t(M) * k, -1);
    for (int m = 0; m < M; ++m) {
        const int vis = (pos0 + (step ? m : 0) + 1) / ratio;
        int left = std::min(vis, k), at = 0;
        for (int j = 0; j < vis && left; ++j)
            if (int(g() % uint32_t(vis - j)) < left) { o[size_t(m) * k + at++] = j; --left; }
    }
    return o;
}

void test_ragged(sycl::queue& q) {
    Pool p{q, {}};
    constexpr int MAXM = 256;
    auto* Q = p.get<float>(size_t(MAXM) * Rw);
    auto* kv = p.get<float>(size_t(MAXM) * kHeadDim);
    auto* sinks = p.get<float>(kHeads);
    auto* comp = p.get<hf>(size_t(NC) * kCompRowHalfs);
    auto* ring0 = p.get<hf>(RING + GUARD);
    auto* ring = p.get<hf>(RING + GUARD);
    auto* win = p.get<hf>((size_t(MAXM) + kSwa) * kHeadDim);
    auto* top = p.get<int32_t>(size_t(MAXM) * kTopK);
    auto* hfo = p.get<hf>(size_t(MAXM) * Rw + GUARD);
    auto* sx = p.get<float>(size_t(MAXM) * Rw / 32 + GUARD);
    p.fill(Q, size_t(MAXM) * Rw, 11, 1.5f);
    p.fill(kv, size_t(MAXM) * kHeadDim, 12, 1.0f);
    p.fill(sinks, kHeads, 13, 2.0f);
    p.fill(comp, size_t(NC) * kCompRowHalfs, 14, 1.0f);
    p.fill(ring0, RING + GUARD, 15, 1.0f);
    q.memset(ring0 + RING, 0x5a, GUARD * sizeof(hf));
    q.wait();
    const float s3[3] = {0.f, 20.f, -INFINITY};
    q.memcpy(sinks, s3, sizeof(s3)).wait();

    for (int M : {32, 33, 47, 64, 128, 256}) {
        for (int pos : {512, 2048, 4096}) {
            const int ratio = (pos == 2048) ? 2 : 1;
            const int ks = 512;
            const auto ids = make_ids(M, pos, ratio, ks, uint32_t(M * 17 + pos), true);
            q.memcpy(top, ids.data(), ids.size() * 4).wait();
            auto run_one = [&](bool sp) {
                RawWindowCache c{ring, size_t(RING) * 2};
                q.memcpy(ring, ring0, (RING + GUARD) * 2);
                q.memset(hfo, 0x5a, (size_t(MAXM) * Rw + GUARD) * 2);
                q.memset(sx, 0x5a, (size_t(MAXM) * Rw / 32 + GUARD) * 4);
                const bool ok = mf::try_attend_and_update_window(q, c, Q, kv, sinks, comp, top, ks, pos, M, ratio, win, hfo, sx, 0, true, true, sp);
                c.ring_f16 = nullptr;
                if (!ok) throw std::runtime_error("ragged declined");
                return std::tuple{
                    p.rd(hfo, size_t(M) * Rw + GUARD),
                    p.rd(sx, size_t(MAXM) * Rw / 32 + GUARD),
                    p.rd(ring, RING + GUARD),
                };
            };
            const auto [ha, sa, ra] = run_one(false);
            const auto [hb, sb, rb] = run_one(true);
            const size_t hn = size_t(M) * Rw, sn = size_t(M) * Rw / 32;
            const std::vector<hf> ha_act(ha.begin(), ha.begin() + ptrdiff_t(hn));
            const std::vector<hf> hb_act(hb.begin(), hb.begin() + ptrdiff_t(hn));
            const std::vector<float> sa_act(sa.begin(), sa.begin() + ptrdiff_t(sn));
            const std::vector<float> sb_act(sb.begin(), sb.begin() + ptrdiff_t(sn));
            const double eh = rel_hf(ha_act, hb_act), es = rel_f32(sa_act, sb_act);
            const bool req = !std::memcmp(ra.data(), rb.data(), ra.size() * 2);
            bool gok = true;
            for (size_t i = hn; i < ha.size(); ++i) {
                uint16_t u0, u1;
                std::memcpy(&u0, &ha[i], 2);
                std::memcpy(&u1, &hb[i], 2);
                gok &= (u0 == 0x5a5au && u1 == 0x5a5au);
            }
            for (size_t i = sn; i < sa.size(); ++i) {
                uint32_t u0, u1;
                std::memcpy(&u0, &sa[i], 4);
                std::memcpy(&u1, &sb[i], 4);
                gok &= (u0 == 0x5a5a5a5au && u1 == 0x5a5a5a5au);
            }
            for (size_t i = RING; i < ra.size(); ++i) {
                uint16_t u0, u1;
                std::memcpy(&u0, &ra[i], 2);
                std::memcpy(&u1, &rb[i], 2);
                gok &= (u0 == 0x5a5au && u1 == 0x5a5au);
            }
            printf("ragged M=%-3d pos=%-4d r=%d | hf relL2 %.2e | sx relL2 %.2e | ring_eq=%d | guard=%d\n",
                   M, pos, ratio, eh, es, int(req), int(gok));
            check(eh <= 1e-3 && es <= 1e-3 && req && gok, "ragged M=" + std::to_string(M) + " pos=" + std::to_string(pos));
        }
    }
    // Special values: separate Q-only NaN/Inf (row 7) and kv-only NaN/Inf (row 31, so rows 0..30 stay unpoisoned).
    const std::vector<int32_t> empty(size_t(32) * kTopK, -1);
    const float bad[3] = {NAN, INFINITY, -INFINITY};
    q.memcpy(top, empty.data(), empty.size() * 4).wait();
    // Q-only case
    p.fill(Q, size_t(32) * Rw, 11, 1.5f);
    p.fill(kv, size_t(32) * kHeadDim, 12, 1.0f);
    q.wait();
    q.memcpy(Q + 7 * Rw + 3, bad, sizeof(bad)).wait();
    {
        RawWindowCache c{ring, size_t(RING) * 2};
        q.memcpy(ring, ring0, (RING + GUARD) * 2);
        const bool ok = mf::try_attend_and_update_window(q, c, Q, kv, sinks, comp, top, kTopK, 512, 32, 1, win, hfo, sx, 0, true, true, true);
        c.ring_f16 = nullptr;
        check(ok, "ragged special Q-only runs");
        const auto h_sx = p.rd(sx, size_t(32) * Rw / 32);
        bool ok_rows = true;
        for (int m = 0; m < 32; ++m)
            if (m != 7)
                for (size_t g = 0; g < Rw / 32; ++g)
                    ok_rows &= std::isfinite(h_sx[size_t(m) * (Rw / 32) + g]);
        check(ok_rows, "ragged special Q-only keeps m!=7 finite");
    }
    // kv-only case (row 31 poisons only row 31; rows 0..30 read window rows <= 30)
    p.fill(Q, size_t(32) * Rw, 11, 1.5f);
    p.fill(kv, size_t(32) * kHeadDim, 12, 1.0f);
    q.wait();
    q.memcpy(kv + 31 * kHeadDim + 5, bad, sizeof(bad)).wait();
    {
        RawWindowCache c{ring, size_t(RING) * 2};
        q.memcpy(ring, ring0, (RING + GUARD) * 2);
        const bool ok = mf::try_attend_and_update_window(q, c, Q, kv, sinks, comp, top, kTopK, 512, 32, 1, win, hfo, sx, 0, true, true, true);
        c.ring_f16 = nullptr;
        check(ok, "ragged special kv-only runs");
        const auto h_sx = p.rd(sx, size_t(32) * Rw / 32);
        bool ok_rows = true;
        for (int m = 0; m < 31; ++m)
            for (size_t g = 0; g < Rw / 32; ++g)
                ok_rows &= std::isfinite(h_sx[size_t(m) * (Rw / 32) + g]);
        check(ok_rows, "ragged special kv-only keeps m<31 finite");
    }
}

// Every fourth row of a ragged M = 34 prefill at pos 4096 against FP64: 128 window rows and 512 compressed rows.
void test_fp64(sycl::queue& q) {
    Pool p{q, {}};
    constexpr int M = 34, pos = 4096, KS = 512, D = kHeadDim;
    auto* Q = p.get<float>(M * Rw);
    auto* kv = p.get<float>(M * D);
    auto* sinks = p.get<float>(kHeads);
    auto* comp = p.get<hf>(size_t(NC) * kCompRowHalfs);
    auto* ring0 = p.get<hf>(RING);
    auto* ring = p.get<hf>(RING);
    auto* win = p.get<hf>(size_t(M + kSwa) * D);
    auto* top = p.get<int32_t>(M * KS);
    auto* out = p.get<hf>(M * Rw);
    auto* sx = p.get<float>(M * Rw / 32);
    const auto ids = make_ids(M, pos, 1, KS, 5, true);
    q.memcpy(top, ids.data(), ids.size() * 4).wait();
    struct Case { const char* name; float qs; bool outlier; double limit; };
    for (const Case& c : {Case{"normal", 1.5f, false, 1e-3}, Case{"outlier x40", 1.5f, true, 1e-3}, Case{"|Q| = 1e3", 1e3f, false, 1e-2}}) {
        p.fill(Q, M * Rw, 11, c.qs, c.outlier ? D : 0);
        p.fill(kv, M * D, 12, 1.f);
        p.fill(sinks, kHeads, 13, 2.f);
        p.fill(comp, size_t(NC) * kCompRowHalfs, 14, 1.f);
        p.fill(ring0, RING, 15, 1.f);
        const auto hq = p.rd(Q, M * Rw), hkv = p.rd(kv, M * D), hs = p.rd(sinks, kHeads);
        const auto hc = p.rd(comp, size_t(NC) * kCompRowHalfs), hr = p.rd(ring0, RING);
        const auto rope = detail::resolve_rope(1);
        std::vector<double> ref;
        std::vector<float> k(size_t(kSwa + KS) * D);
        for (int m = 0; m < M; m += 4) {
            const int P = pos + m;
            for (int j = 0; j < kSwa; ++j) {
                const int at = P - kSwa + 1 + j;
                for (int d = 0; d < D; ++d)
                    k[size_t(j) * D + d] = at >= pos ? float(hf(hkv[size_t(at - pos) * D + d])) : float(hr[size_t(at % kSwa) * D + d]);
            }
            for (int j = 0; j < KS; ++j)
                for (int d = 0; d < D; ++d)
                    k[size_t(kSwa + j) * D + d] = float(hc[size_t(ids[size_t(m) * KS + j]) * kCompRowHalfs + d]);
            for (int h = 0; h < kHeads; ++h) {
                const float* qq = &hq[(size_t(m) * kHeads + h) * D];
                std::vector<double> s(kSwa + KS), o(D, 0.0);
                double mx = hs[h], l = 0.0;
                for (size_t j = 0; j < s.size(); ++j) {
                    double a = 0.0;
                    for (int d = 0; d < D; ++d) a += double(qq[d]) * double(k[j * D + d]);
                    s[j] = a / std::sqrt(double(D));
                    mx = std::max(mx, s[j]);
                }
                l = std::exp(double(hs[h]) - mx);
                for (size_t j = 0; j < s.size(); ++j) {
                    const double w = std::exp(s[j] - mx);
                    l += w;
                    for (int d = 0; d < D; ++d) o[d] += w * double(k[j * D + d]);
                }
                for (auto& x : o) x /= l;
                for (int t = 0; t < 32; ++t) {   // inverse RoPE of dims 448 .. 511
                    double a = double(P) * std::pow(double(rope.theta_step), t);
                    if (rope.yarn) {
                        const double y = std::clamp((t - double(rope.low)) / (double(rope.high) - double(rope.low)), 0.0, 1.0);
                        a = a / 16.0 * y + a * (1.0 - y);
                    }
                    const double cs = std::cos(a) * rope.magnitude, sn = -std::sin(a) * rope.magnitude;
                    const double x = o[448 + 2 * t], y = o[449 + 2 * t];
                    o[448 + 2 * t] = x * cs - y * sn;
                    o[449 + 2 * t] = x * sn + y * cs;
                }
                ref.insert(ref.end(), o.begin(), o.end());
            }
        }
        for (int sq = 0; sq < 2; ++sq) {
            q.memcpy(ring, ring0, RING * 2).wait();
            RawWindowCache rc{ring, RING * 2};
            const bool ok = mf::try_attend_and_update_window(q, rc, Q, kv, sinks, comp, top, KS, pos, M, 1, win, out, sx, 0, true, true, sq != 0);
            rc.ring_f16 = nullptr;
            if (!ok) throw std::runtime_error("fp64 case declined");
            const auto o = p.rd(out, M * Rw);
            double e = 0.0, n = 0.0, mx = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = double(float(o[i / Rw * 4 * Rw + i % Rw])) - ref[i];
                e += d * d;
                n += ref[i] * ref[i];
                mx = std::max(mx, std::abs(d));
            }
            const double rel = std::sqrt(e / n);
            printf("fp64 %-11s single_q=%d | relL2 %.2e maxAbs %.2e\n", c.name, sq, rel, mx);
            check(rel <= c.limit, std::string("fp64 ") + c.name + " single_q=" + std::to_string(sq));
        }
    }
}

void test_wide(sycl::queue& q) {
    Pool p{q, {}};
    WideAttnSlots s{};
    auto* Q = p.get<float>(W * Rw);
    auto* kv = p.get<float>(W * kHeadDim);
    auto* sinks = p.get<float>(kHeads);
    auto* comp = p.get<hf>(size_t(NC) * kCompRowHalfs);
    auto* ring0 = p.get<hf>(W * RING + GUARD);
    auto* ring = p.get<hf>(W * RING + GUARD);
    auto* win = p.get<hf>(W * (RING + kHeadDim));
    auto* top = p.get<int32_t>(W * kTopK);
    auto* attn = p.get<float>(W * Rw + GUARD);
    p.fill(Q, W * Rw, 101, 1.5f);
    p.fill(kv, W * kHeadDim, 102, 1.0f);
    p.fill(sinks, kHeads, 103, 2.0f);
    p.fill(comp, size_t(NC) * kCompRowHalfs, 104, 1.0f);
    p.fill(ring0, W * RING + GUARD, 105, 1.0f);
    q.memset(ring0 + W * RING, 0x5a, GUARD * sizeof(hf));
    q.wait();

    for (int M : {17, 24, 32}) {
        for (int pos : {512, 2048, 4096}) {
            for (bool fuse : {false, true}) {
                const int ratio = (pos == 2048) ? 2 : 1;
                std::vector<int32_t> t(W * kTopK, -1);
                for (int m = 0; m < M; ++m) {
                    const int p0 = pos + (m % 7);
                    const int nc = (p0 + 1) / ratio;
                    const int k = (pos == 512 && m == 0) ? 0 : std::min(nc, 512);
                    s.ring_f16[m] = ring + size_t(m) * RING;
                    s.comp_rows_f16[m] = comp;
                    s.pos[m] = p0; s.prev[m] = std::min(p0, kSwa - 1); s.k_sel[m] = k; s.n_comp[m] = nc;
                    std::mt19937 g(uint32_t(m + pos));
                    for (int j = 0, at = 0; j < nc && at < k; ++j)
                        if (int(g() % uint32_t(nc - j)) < k - at) t[size_t(m) * kTopK + at++] = j;
                }
                q.memcpy(top, t.data(), t.size() * 4).wait();
                const size_t x_bytes = size_t(M) * b70::dsv41_q8p_int8::kOIn * b70::dsv41_q8p_int8::kOGroups;
                const size_t mp = size_t(b70::dsv41_q8p_int8::pad32(M));
                const size_t sc_bytes = mp * b70::dsv41_q8p_int8::kOGroups * sizeof(float);
                const size_t payload = x_bytes + sc_bytes;
                const size_t total_floats = size_t(W) * Rw + GUARD;
                auto run_one = [&](bool sp) {
                    q.memcpy(ring, ring0, (W * RING + GUARD) * 2);
                    q.memset(attn, 0x5a, total_floats * 4);
                    if (!mf::try_attend_wide_woa_int8(q, s, Q, kv, sinks, top, M, ratio, win, attn, true, true, fuse, true, sp))
                        throw std::runtime_error("wide declined");
                    return std::pair{p.rd(reinterpret_cast<const uint8_t*>(attn), total_floats * 4), p.rd(ring, W * RING + GUARD)};
                };
                const auto [aa, ra] = run_one(false);
                const auto [ab, rb] = run_one(true);
                const auto* x0 = reinterpret_cast<const int8_t*>(aa.data());
                const auto* x1 = reinterpret_cast<const int8_t*>(ab.data());
                size_t diff_i8 = 0; int max_d = 0;
                for (size_t i = 0; i < x_bytes; ++i) {
                    const int d = std::abs(int(x1[i]) - int(x0[i]));
                    if (d) { ++diff_i8; max_d = std::max(max_d, d); }
                }
                std::vector<float> s0_act, s1_act;
                s0_act.reserve(size_t(M) * b70::dsv41_q8p_int8::kOGroups);
                s1_act.reserve(size_t(M) * b70::dsv41_q8p_int8::kOGroups);
                bool pad_eq = true;
                const auto* f0 = reinterpret_cast<const float*>(aa.data() + x_bytes);
                const auto* f1 = reinterpret_cast<const float*>(ab.data() + x_bytes);
                for (size_t g = 0; g < size_t(b70::dsv41_q8p_int8::kOGroups); ++g) {
                    for (int m = 0; m < M; ++m) {
                        s0_act.push_back(f0[g * mp + size_t(m)]);
                        s1_act.push_back(f1[g * mp + size_t(m)]);
                    }
                    for (size_t m = size_t(M); m < mp; ++m) {
                        uint32_t u0, u1;
                        std::memcpy(&u0, &f0[g * mp + m], 4);
                        std::memcpy(&u1, &f1[g * mp + m], 4);
                        pad_eq &= (u0 == u1);
                    }
                }
                const double sc_rel = rel_f32(s0_act, s1_act);
                bool gok = true;
                for (size_t i = payload; i < total_floats * 4; ++i)
                    gok &= (aa[i] == 0x5au && ab[i] == 0x5au);
                for (size_t i = W * RING; i < ra.size(); ++i) {
                    uint16_t u0, u1;
                    std::memcpy(&u0, &ra[i], 2);
                    std::memcpy(&u1, &rb[i], 2);
                    gok &= (u0 == 0x5a5au && u1 == 0x5a5au);
                }
                const bool req = !std::memcmp(ra.data(), rb.data(), ra.size() * 2);
                const double frac = double(diff_i8) / double(x_bytes);
                printf("wide M=%-2d pos=%-4d r=%d fuse=%d | i8_diff=%.4f%% max_d=%d | sc_rel=%.2e | pad_eq=%d | ring_eq=%d | guard=%d\n",
                       M, pos, ratio, int(fuse), frac * 100.0, max_d, sc_rel, int(pad_eq), int(req), int(gok));
                check(req && gok && pad_eq && sc_rel <= 1e-3 && max_d <= 2 && frac < 0.02,
                      "wide M=" + std::to_string(M) + " pos=" + std::to_string(pos) + " fuse=" + std::to_string(int(fuse)));
            }
        }
    }
}

double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

void abba(sycl::queue& q) {
    Pool p{q, {}};
    constexpr int MAXM = 256;
    constexpr size_t N = (96u << 20) / 4;
    auto* ev = p.get<uint32_t>(N);
    auto* sink = p.get<uint32_t>(16);
    q.memset(ev, 0, N * 4).wait();
    auto* Q = p.get<float>(size_t(MAXM) * Rw);
    auto* kv = p.get<float>(size_t(MAXM) * kHeadDim);
    auto* sinks = p.get<float>(kHeads);
    auto* comp = p.get<hf>(size_t(NC) * kCompRowHalfs);
    auto* ring = p.get<hf>(RING + GUARD);
    auto* win = p.get<hf>((size_t(MAXM) + kSwa) * kHeadDim);
    auto* top = p.get<int32_t>(size_t(MAXM) * kTopK);
    auto* hfo = p.get<hf>(size_t(MAXM) * Rw);
    auto* sx = p.get<float>(size_t(MAXM) * Rw / 32);
    p.fill(Q, size_t(MAXM) * Rw, 21, 1.5f); p.fill(kv, size_t(MAXM) * kHeadDim, 22, 1.0f);
    p.fill(sinks, kHeads, 23, 2.0f); p.fill(comp, size_t(NC) * kCompRowHalfs, 24, 1.0f); p.fill(ring, RING + GUARD, 25, 1.0f);
    q.wait();
    for (int M : {32, 64, 128, 194, 256}) {
        const auto ids = make_ids(M, 4096, 1, 512, uint32_t(M), true);
        q.memcpy(top, ids.data(), ids.size() * 4).wait();
        auto timed = [&](bool sp) {
            q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> i) { uint32_t s = 0; for (size_t j = i[0]; j < N / 16; j += 4096) s += ev[j * 16]; if (s == 0x12345678u) *sink = s; }).wait();
            RawWindowCache c{ring, size_t(RING) * 2};
            const auto t0 = std::chrono::steady_clock::now();
            if (!mf::try_attend_and_update_window(q, c, Q, kv, sinks, comp, top, 512, 4096, M, 1, win, hfo, sx, 0, true, true, sp))
                throw std::runtime_error("ragged declined");
            q.wait_and_throw();
            c.ring_f16 = nullptr;
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        };
        std::vector<double> a, b;
        timed(false); timed(true);
        for (int r = 0; r < 7; ++r) { a.push_back(timed(false)); b.push_back(timed(true)); b.push_back(timed(true)); a.push_back(timed(false)); }
        printf("ragged M=%-3d pos=4096 %6.1f -> %6.1f us %.3fx\n", M, med(a), med(b), med(a) / med(b));
    }
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    if (mode != "gate" && mode != "abba") { printf("unknown mode %s\n", mode.c_str()); return 2; }
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    if (mode == "abba") { abba(q); return 0; }
    test_fp64(q);
    test_ragged(q);
    test_wide(q);
    printf("%s mla single_q: %d cases, %d failed\n", fails ? "FAILED" : "OK", cases, fails);
    return fails != 0;
} catch (const std::exception& e) {
    printf("FAILED: %s\n", e.what());
    return 1;
}
#endif
