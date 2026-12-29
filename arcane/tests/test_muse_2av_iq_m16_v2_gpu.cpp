// Wave-2AV Track A: iq_m16_v2 of muse_glimmer_iq_m16_int8.hpp, 2 to 16 rows of x on permuted I-quant, Q3_K and Q2_K tiles.
//   packs    PackBothKernel against the two PackKernel, all bytes of the room, on gaussian x and on x with Inf, NaN, huge, tiny and zero rows
//   shared   try_launch() on gate + up and on Q + gate: y of v2 has the bits of v1, packs_saved counts what v1 packs again; time of the group
//            from its first start to its last end
//   split    `down` and `wo`: what v1 runs (DpasKernel, or SplitKernel WK = 4 where worth_it()) against WK = 8, SR = 2, which is slower and not wired.
//            Times are of events and with the pack that each side needs, cold after 128 MiB and then x went through L2 and warm, in mirrored order A B B A
// Build once per group of types: -DB70_2AV_GROUP=0 (IQ3_S IQ3_XXS), 1 (IQ2_S Q3_K), 2 (Q2_K IQ4_XS). -DB70_2AV_SR=8 tries another SR.
//   --rounds N (9)  --m LIST (16,8,2)  --exact 1: checks only. Each option at most once
// -DB70_2AV_NO_SHARED leaves `shared` out, and the last lines say so.
// Two sides that are compared start from different bytes, so a store that both miss does not pass for equal.
// Exit code: 0 if all checks passed, 1 for failures, 2 for a bad command line.
#include <sycl/sycl.hpp>
#include <vector>
#include "device.hpp"
#include "gguf.hpp"
template <size_t>
inline sycl::event muted_launch() { return {}; }
#define prof_emit(...) ::muted_launch<sizeof(__VA_ARGS__)>()   // the launches of these headers bring no kernels, and do nothing here
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"
#undef prof_emit
std::vector<sycl::event>& launched() { static std::vector<sycl::event> v; return v; }
#define prof_emit(...) ::launched().push_back(__VA_ARGS__)   // those of try_launch() are timed
#include "../src/models/muse_glimmer_iq_m16_int8.hpp"
#undef prof_emit

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef B70_2AV_GROUP
#define B70_2AV_GROUP 0
#endif
using namespace b70;
namespace iq = b70::muse::iqfast;
namespace k23 = b70::muse::k23fast;
namespace mm = b70::muse::iqm16;
namespace {
int checks = 0, proj_checks = 0, shared_checks = 0, failures = 0;
constexpr size_t kGuard = 4096;
constexpr uint8_t kPoison[2] = {0x7e, 0x81};   // of the reference, of what is tested
constexpr uint8_t kNanPoison = 0xff;           // of the FP32 reference of `split`: a float that it does not store is a NaN
uint64_t mix(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
struct Buf {
    sycl::queue& q;
    uint8_t* p;
    size_t n;
    Buf(sycl::queue& q_, size_t n_) : q(q_), p(sycl::aligned_alloc_device<uint8_t>(64, n_, q_)), n(n_) { if (!p) throw std::runtime_error("device allocation"); }
    Buf(const Buf&) = delete;
    ~Buf() { try { q.wait(); } catch (...) {} sycl::free(p, q); }
};
// Reads only: dirty lines would be written back while the kernel behind it is timed, 30 us of DRAM.
struct Flush {
    uint32_t* p;
    void operator()(sycl::id<1> i) const { if (p[i[0] * 16] == 0x12345678u && p[i[0] * 16 + 1] == 0x9abcdef0u) p[i[0] * 16] = 0u; }
};
// Random blocks with sane FP16 scales.
std::vector<uint8_t> weights(uint32_t t, int N, int K) {
    const size_t bb = iq::xt16::block_bytes_per_256(t);
    std::vector<uint8_t> v(size_t(N) * size_t(K / 256) * bb);
    for (size_t j = 0; j < v.size(); j += 8) { const uint64_t r = mix(j + t * 1000003ull); std::memcpy(v.data() + j, &r, std::min<size_t>(8, v.size() - j)); }
    for (size_t i = 0; i < v.size() / bb; ++i) {
        uint8_t* const b = v.data() + i * bb;
        for (int part = 0; part < (t == GGML_Q2_0 ? 4 : t == GGML_Q2_K ? 2 : 1); ++part) {
            const uint64_t r = mix(i * 977 + size_t(part) * 13 + t);
            const uint16_t d = uint16_t((r & (t == GGML_Q2_K ? 0x03ffu : 0x83ffu)) | ((4 + (r >> 16) % 3) << 10));
            if (t == GGML_IQ1_M)
                for (int h = 0; h < 4; ++h) b[49 + 2 * h] = uint8_t((b[49 + 2 * h] & 15u) | ((d >> (4 * h)) & 15u) << 4);
            else std::memcpy(b + (t == GGML_Q2_0 ? 18 * part : t == GGML_Q2_K ? 80 + 2 * part : t == GGML_Q3_K ? 108 : 0), &d, 2);
        }
    }
    return v;
}
double us(const sycl::event& e) {
    return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template <class Kernel, int MT, class Geo>
sycl::event old_launch(sycl::queue& q, const Geo& a) {
    const size_t bands = (size_t(a.N / 16) + Kernel::BANDS - 1) / Kernel::BANDS, tiles = (size_t(a.M) + MT - 1) / MT;
    return q.parallel_for(sycl::nd_range<2>({bands, tiles * Kernel::WG}, {1, size_t(Kernel::WG)}), Kernel{a});
}

#ifndef B70_2AV_SR
#define B70_2AV_SR 2
#endif
#if B70_2AV_GROUP == 0
constexpr uint32_t kA = GGML_IQ3_S, kB = GGML_IQ3_XXS;
#elif B70_2AV_GROUP == 1
constexpr uint32_t kA = GGML_IQ2_S, kB = GGML_Q3_K;
#else
constexpr uint32_t kA = GGML_IQ4_XS, kB = GGML_Q2_K;
#endif
void check(bool ok, const char* what) {
    ++checks, failures += !ok;
    if (!ok) std::printf("FAIL %s\n", what);
}
bool all_are(const std::vector<uint8_t>& v, size_t from, size_t to, uint8_t poison) {
    return from <= to && to <= v.size() && std::all_of(v.begin() + ptrdiff_t(from), v.begin() + ptrdiff_t(to), [=](uint8_t b) { return b == poison; });
}
bool same(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t from, size_t to) {
    return from < to && to <= a.size() && to <= b.size() && std::memcmp(a.data() + from, b.data() + from, to - from) == 0;
}
std::vector<float> gaussian(int K) {   // a scale per row, some outliers
    std::vector<float> hx(size_t(16) * K);
    for (size_t i = 0; i < hx.size(); ++i) {
        const uint64_t r = mix(i + 99);
        const double u = (double(r >> 32) + 1.0) / 4294967297.0, v = double(uint32_t(r)) / 4294967296.0;
        hx[i] = float(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v) * (1.0 + double(i / K) * 0.3) * (r % 997 == 0 ? 6.0 : 1.0));
    }
    return hx;
}
struct Weights {
    Buf w;
    size_t n;
    Weights(sycl::queue& q, uint32_t t, int N, int K) : w(q, size_t(N) * size_t(K / 256) * iq::xt16::block_bytes_per_256(t)), n(w.n) {
        auto host = weights(t, N, K);
        if (!(mm::is_k23(t) ? k23::permute_matrix_cpu(t, host.data(), N, K) : iq::permute_matrix_cpu(t, host.data(), N, K))) throw std::runtime_error("permute");
        q.memcpy(w.p, host.data(), n).wait_and_throw();
    }
};
void flush_l2(sycl::queue& q, Buf& f) { q.parallel_for(sycl::range<1>(f.n / 64), Flush{reinterpret_cast<uint32_t*>(f.p)}); }

void packs(sycl::queue& q, const std::vector<int>& ms, int rounds) {
    for (const int K : {6656, 4096}) {
        auto hx = gaussian(K);
        for (const bool odd : {false, true}) {
            if (odd) {
                const float inf = std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < hx.size(); i += 41) {
                    const float v[] = {inf, -inf, std::nanf(""), 3e30f, -1e-31f, 70000.0f, 1e-8f, 0.0f};
                    if (mix(i) % 5 == 0) hx[i] = v[mix(i + 7) % 8];
                }
                std::fill(hx.begin() + K, hx.begin() + 2 * K, 0.0f);
            }
            Buf x(q, hx.size() * 4), one(q, mm::both_bytes(16, K) + kGuard), two(q, one.n);
            q.memcpy(x.p, hx.data(), x.n);
            const auto* X = reinterpret_cast<const float*>(x.p);
            for (const int M : ms) {
                q.memset(one.p, kPoison[0], one.n), q.memset(two.p, kPoison[1], two.n);
                mm::launch_pack<mm::Arith::int8>(q, X, one.p, M, K);
                mm::launch_pack<mm::Arith::fp16>(q, X, one.p + mm::both_fp16_at(M, K), M, K);
                mm::launch_pack_both(q, X, two.p, M, K);
                std::vector<uint8_t> a(one.n), b(two.n);
                q.memcpy(a.data(), one.p, a.size()), q.memcpy(b.data(), two.p, b.size()).wait_and_throw();
                // The FP16 half has no scales: nobody may write where they would be.
                const mm::PackLayout h = mm::pack_layout(M, K, mm::Arith::fp16);
                const size_t at = mm::both_fp16_at(M, K), end = mm::both_bytes(M, K);
                check(same(a, b, 0, at) && same(a, b, at, at + h.scales) && same(a, b, at + h.sums, end), "PackBothKernel: bytes");
                check(all_are(a, at + h.scales, at + h.sums, kPoison[0]) && all_are(a, end, a.size(), kPoison[0]), "PackKernel: guard");
                check(all_are(b, at + h.scales, at + h.sums, kPoison[1]) && all_are(b, end, b.size(), kPoison[1]), "PackBothKernel: guard");
                if (odd || !rounds) continue;
                std::vector<double> ti, tf, tb;
                for (int r = 0; r <= rounds * 3; ++r) {
                    auto e = mm::launch_pack<mm::Arith::int8>(q, X, one.p, M, K);
                    auto f = mm::launch_pack<mm::Arith::fp16>(q, X, one.p, M, K);
                    auto g = mm::launch_pack_both(q, X, two.p, M, K);
                    q.wait_and_throw();
                    if (r) ti.push_back(us(e)), tf.push_back(us(f)), tb.push_back(us(g));
                }
                std::printf("pack    K=%d M=%-2d int8 %.2f us  fp16 %.2f us  both %.2f us\n", K, M, median(ti), median(tf), median(tb));
            }
        }
    }
}

// A group of two matrices on one x, as gate + up or Q + gate, through try_launch().
void shared(sycl::queue& q, const iq::MuseIquantLuts& l, const char* what, uint32_t ta, uint32_t tb, int N, const std::vector<int>& ms, int rounds, Buf& flush) {
    const int K = 6656;
    const bool mixed = mm::arith_of(ta) != mm::arith_of(tb);
    Weights wa(q, ta, N, K), wb(q, tb, N, K);
    const auto hx = gaussian(K);
    const size_t yn = size_t(16) * N * 4 + kGuard;
    Buf x(q, hx.size() * 4), ya(q, yn), yb(q, yn), room(q, mm::both_bytes(16, K) + kGuard);
    q.memcpy(x.p, hx.data(), x.n).wait_and_throw();
    for (const int M : ms) {
        const auto go = [&](bool v2, mm::V2Stats* st) {   // events of the group
            launched().clear();
            mm::PackKey kept;
            for (int i = 0; i < 2; ++i) {
                mm::Request r{i ? tb : ta, i ? wb.w.p : wa.w.p, reinterpret_cast<const float*>(x.p), reinterpret_cast<float*>(i ? yb.p : ya.p), M, N, K, room.p, room.n - kGuard};
                r.both = v2 && mixed;
                if (!mm::try_launch<kA, kB>(q, l, r, kept, st)) throw std::runtime_error("try_launch refused a group");
            }
            return launched();
        };
        std::vector<uint8_t> out[2][3];
        size_t n[2];
        mm::V2Stats st[2];
        for (int v = 0; v < 2; ++v) {
            q.memset(ya.p, kPoison[v], yn), q.memset(yb.p, kPoison[v], yn), q.memset(room.p, kPoison[v], room.n);
            n[v] = go(v != 0, &st[v]).size();
            out[v][0].resize(yn), out[v][1].resize(yn), out[v][2].resize(room.n);
            q.memcpy(out[v][0].data(), ya.p, yn), q.memcpy(out[v][1].data(), yb.p, yn), q.memcpy(out[v][2].data(), room.p, room.n).wait_and_throw();
        }
        const int before = checks;
        const size_t used = size_t(M) * N * 4, one = std::max(mm::pack_bytes(M, K, mm::arith_of(ta)), mm::pack_bytes(M, K, mm::arith_of(tb)));
        for (int v = 0; v < 2; ++v) {
            const size_t pack = v && mixed ? mm::both_bytes(M, K) : one;
            check(all_are(out[v][0], used, yn, kPoison[v]) && all_are(out[v][1], used, yn, kPoison[v]) && all_are(out[v][2], pack, room.n, kPoison[v]),
                  v ? "shared: guard of v2" : "shared: guard of v1");
        }
        check(same(out[0][0], out[1][0], 0, used) && same(out[0][1], out[1][1], 0, used), "shared: y of v2 is not that of v1");
        check(n[0] == (mixed ? 4u : 3u) && n[1] == 3u, "shared: launches");
        check(st[0].dispatches == 0 && st[0].packs_saved == 0 && st[1].dispatches == (mixed ? 2u : 0u) && st[1].packs_saved == (mixed ? 1u : 0u), "shared: stats");
        shared_checks += checks - before;
        if (!rounds) continue;
        std::vector<double> t[2][2];
        const auto total = [](const std::vector<sycl::event>& e) {   // from the first start to the last end: a launch also costs the gap behind it
            return double(e.back().get_profiling_info<sycl::info::event_profiling::command_end>() - e.front().get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
        };
        for (int r = 0; r <= rounds; ++r)
            for (const int v : {r & 1, 1 - (r & 1), 1 - (r & 1), r & 1}) {
                flush_l2(q, flush);
                const auto c = go(v, nullptr), h = go(v, nullptr);
                q.wait_and_throw();
                if (r) t[v][0].push_back(total(c)), t[v][1].push_back(total(h));
            }
        std::printf("shared  %-8s %-8s + %-8s M=%-2d saved %zu  cold %7.2f -> %7.2f us %+.2f  warm %7.2f -> %7.2f us %+.2f\n", what, ggml_type_name(ta), ggml_type_name(tb), M,
                    st[1].packs_saved, median(t[0][0]), median(t[1][0]), median(t[1][0]) - median(t[0][0]), median(t[0][1]), median(t[1][1]), median(t[1][1]) - median(t[0][1]));
        std::fflush(stdout);
    }
}

template <uint32_t T>
void split(sycl::queue& q, const iq::MuseIquantLuts& l, const char* what, int N, int K, const std::vector<int>& ms, int rounds, Buf& flush) {
    constexpr bool K23 = mm::is_k23(T);
    constexpr mm::Arith A = mm::arith_of(T);
    const bool was = mm::worth_it(T, N, K);
    Weights w(q, T, N, K);
    const auto hx = gaussian(K);
    Buf x(q, hx.size() * 4), y(q, size_t(16) * N * 4 + kGuard), room(q, mm::pack_bytes(16, K, A) + kGuard);
    q.memcpy(x.p, hx.data(), x.n).wait_and_throw();
    const auto* W = reinterpret_cast<const uint32_t*>(w.w.p);
    const auto* X = reinterpret_cast<const float*>(x.p);
    auto* Y = reinterpret_cast<float*>(y.p);
    for (const int M : ms) {
        const auto geo = [&] {
            if constexpr (K23) return k23::dev::Geometry{W, X, Y, M, N, K, false};
            else return iq::dev::Geometry{W, l.grid(T), X, Y, M, N, K};
        }();
        using V = std::vector<sycl::event>;
        const auto eight = [&]() -> V {
            auto p = mm::launch_pack<A>(q, X, room.p, M, K);
            return {p, M <= 8 ? mm::launch_split<T, 8, 8, A, mm::dev::SplitKernel<T, 8, 8, A, B70_2AV_SR>>(q, l.grid(T), w.w.p, room.p, Y, M, N, K)
                              : mm::launch_split<T, 16, 8, A, mm::dev::SplitKernel<T, 16, 8, A, B70_2AV_SR>>(q, l.grid(T), w.w.p, room.p, Y, M, N, K)};
        };
        const auto v1 = [&]() -> V {
            if constexpr (K23 || T == GGML_IQ1_S)
                if (was) {
                    auto p = mm::launch_pack<A>(q, X, room.p, M, K);
                    return {p, mm::launch_auto<T, A>(q, l.grid(T), w.w.p, room.p, Y, M, N, K)};
                }
            if constexpr (K23) return {M <= 8 ? old_launch<k23::dev::DpasKernel<T, 8, 1>, 8>(q, geo) : old_launch<k23::dev::DpasKernel<T, 16, 1>, 16>(q, geo)};
            else return {M <= 8 ? old_launch<iq::dev::DpasKernel<T, 8, 1>, 8>(q, geo) : old_launch<iq::dev::DpasKernel<T, 16, 1>, 16>(q, geo)};
        };
        std::vector<float> want(size_t(M) * N);
        q.memset(y.p, kNanPoison, y.n);   // or the rows of the last M would stand in for a missing store
        if constexpr (K23) old_launch<k23::dev::K23ExactKernel<T, 16>, 16>(q, geo);
        else old_launch<iq::dev::ExactKernel<T, 16>, 16>(q, geo);
        std::vector<uint8_t> hw(y.n);
        q.memcpy(hw.data(), y.p, y.n).wait_and_throw();
        std::memcpy(want.data(), hw.data(), want.size() * 4);
        check(all_are(hw, want.size() * 4, hw.size(), kNanPoison), "split: guard of the reference");
        const size_t odd = size_t(std::count_if(want.begin(), want.end(), [](float f) { return !std::isfinite(f); }));
        check(!odd, "split: the reference has values that are missing or not finite");
        if (odd) {   // nothing to compare with
            std::printf("SKIPPED split %s %s M=%d: %zu of %zu values of the reference\n", ggml_type_name(T), what, M, odd, want.size());
            continue;
        }
        double rel[2];
        bool fine = true;
        for (int v = 0; v < 2; ++v) {
            q.memset(y.p, kPoison[0], y.n), q.memset(room.p, kPoison[0], room.n);
            v ? eight() : v1();
            std::vector<uint8_t> hy(y.n), hr(room.n);
            q.memcpy(hy.data(), y.p, y.n), q.memcpy(hr.data(), room.p, room.n).wait_and_throw();
            const bool guard = all_are(hy, want.size() * 4, hy.size(), kPoison[0]) && all_are(hr, mm::pack_bytes(M, K, A), hr.size(), kPoison[0]);
            double e = 0, n = 0;
            for (size_t i = 0; i < want.size(); ++i) { float g; std::memcpy(&g, hy.data() + i * 4, 4); const double d = double(g) - want[i]; e += d * d, n += double(want[i]) * want[i]; }
            rel[v] = std::sqrt(e / n);
            const bool ok = rel[v] <= (A == mm::Arith::int8 ? 6.7e-3 : 1e-3) && guard;
            check(ok, "split: relL2 or guard"), ++proj_checks, fine &= ok;
        }
        if (!rounds) { std::printf("split   %s %-8s %-4s M=%-2d relL2 %.2e -> %.2e\n", fine ? "ok  " : "FAIL", ggml_type_name(T), what, M, rel[0], rel[1]); continue; }
        std::vector<double> t[2][2];   // [v2][warm]
        const auto total = [](const V& e) { double s = 0; for (const auto& i : e) s += us(i); return s; };
        for (int r = 0; r <= rounds; ++r)
            for (const int v : {r & 1, 1 - (r & 1), 1 - (r & 1), r & 1}) {
                flush_l2(q, flush);
                // x is fresh in L2 on both sides, as behind the kernel that made it. The same reads for both, and no pack: it would leave the room there too.
                q.parallel_for(sycl::range<1>(x.n / 64), Flush{reinterpret_cast<uint32_t*>(x.p)});
                const V c = v ? eight() : v1(), h = v ? eight() : v1();
                q.wait_and_throw();
                if (r) t[v][0].push_back(total(c)), t[v][1].push_back(total(h));
            }
        const double c0 = median(t[0][0]), c1 = median(t[1][0]), h0 = median(t[0][1]), h1 = median(t[1][1]);
        std::printf("split   %s %-8s %-4s M=%-2d v1 %-5s cold %7.2f -> %7.2f us %5.3fx  warm %7.2f -> %7.2f us %5.3fx  relL2 %.2e -> %.2e%s\n", fine ? "ok  " : "FAIL", ggml_type_name(T), what, M,
                    was ? "WK=4" : "Dpas", c0, c1, c0 / c1, h0, h1, h0 / h1, rel[0], rel[1], c1 < c0 && h1 < h0 ? "  WIN" : "");
        std::fflush(stdout);
    }
}

// can_launch() launches and reads nothing, so the addresses are made up via uintptr_t.
void refusals() {
    const auto at = [](uintptr_t v) { return reinterpret_cast<void*>(v); };
    const uintptr_t kW = 0x10000000u, kX = 0x20000000u, kY = 0x30000000u, kR = 0x40000000u;
    const size_t both = mm::both_bytes(16, 6656), one = mm::pack_bytes(16, 6656, mm::Arith::int8);
    mm::Request good{GGML_IQ3_XXS, at(kW), static_cast<float*>(at(kX)), static_cast<float*>(at(kY)), 16, 19968, 6656, at(kR), both};
    good.both = true;
    const auto expect = [&](const char* what, bool want, auto change) {
        mm::Request r = good;
        change(r);
        check(mm::can_launch(r) == want, what);
    };
    expect("good", true, [](mm::Request&) {});
    expect("room of one, both", false, [&](mm::Request& r) { r.room_bytes = one; });
    expect("room one byte short", false, [&](mm::Request& r) { r.room_bytes = both - 1; });
    expect("room of one, not both", true, [&](mm::Request& r) { r.room_bytes = one, r.both = false; });
    expect("FP16 half on y", false, [&](mm::Request& r) { r.room = at(kY - both + 64); });
    expect("the same without it", true, [&](mm::Request& r) { r.room = at(kY - both + 64), r.both = false; });
    expect("room before y", true, [&](mm::Request& r) { r.room = at(kY - both); });
    expect("FP16 half on x", false, [&](mm::Request& r) { r.room = at(kX - both + 64); });
    expect("FP16 half on w", false, [&](mm::Request& r) { r.room = at(kW - both + 64); });
    expect("room wraps", false, [&](mm::Request& r) { r.room = at(UINTPTR_MAX - 63); });
    expect("FP16 half wraps", false, [&](mm::Request& r) { r.room = at((UINTPTR_MAX & ~uintptr_t(63)) - one - 63); });
    expect("M = 1", false, [](mm::Request& r) { r.M = 1; });
    expect("M = 17", false, [](mm::Request& r) { r.M = 17; });
    expect("Q4_K", false, [](mm::Request& r) { r.type = GGML_Q4_K; });
    expect("room + 1 byte", false, [&](mm::Request& r) { r.room = at(kR + 1); });
    // Shapes stay those of Wave-2AT, and a group wants both exactly if its arithmetics differ.
    check(!mm::worth_it(GGML_IQ3_XXS, 6656, 19968) && !mm::worth_it(GGML_IQ3_S, 6656, 4096) && mm::worth_it(GGML_Q3_K, 6656, 19968), "worth_it");
    check(mm::two_ariths(GGML_IQ3_XXS, GGML_IQ2_S) && mm::two_ariths(GGML_IQ2_S, GGML_Q3_K) && !mm::two_ariths(GGML_IQ3_XXS, GGML_Q2_K) &&
          !mm::two_ariths(GGML_IQ2_S, GGML_IQ3_S) && !mm::two_ariths(GGML_Q4_K, GGML_IQ3_XXS) && !mm::two_ariths(GGML_IQ2_S, GGML_Q8_0_P), "two_ariths");
}
// The grids are in the way of the FP16 half only: try_launch() has to see it, for Q3_K (no grid) too, and launch nothing. All addresses are of live
// allocations with room for the whole launch, and the grids are a copy inside the arena, so a guard that fails here fails the test and not the card.
void lut_overlap(sycl::queue& q, const iq::MuseIquantLuts& l) {
    constexpr int M = 16, N = 512, K = 6656;
    constexpr size_t kLut = iq::MuseIquantLuts::kBytes, both = mm::both_bytes(M, K), yn = size_t(M) * N * 4;
    static_assert(mm::both_fp16_at(M, K) <= both - 64);
    Buf arena(q, both + std::max(kLut, yn) + kGuard), room(q, both + kGuard), x(q, size_t(M) * K * 4), y(q, yn + kGuard);
    q.memset(x.p, 0, x.n).wait_and_throw();
    struct View {   // does not own its base
        iq::MuseIquantLuts l;
        ~View() { l.base = nullptr, l.bound = false; }
    };
    const auto grids_at = [&](View& v, size_t at) {
        q.memcpy(arena.p + at, l.base, kLut).wait_and_throw();
        v.l.base = reinterpret_cast<uint32_t*>(arena.p + at), v.l.ctx = l.ctx, v.l.dev = l.dev, v.l.bound = l.bound;
    };
    for (const uint32_t t : {kA, kB}) {
        Weights w(q, t, N, K);
        mm::Request r{t, w.w.p, reinterpret_cast<const float*>(x.p), reinterpret_cast<float*>(y.p), M, N, K, arena.p, both};
        r.both = true;
        const auto run = [&](const View& v, const mm::Request& a, bool want, const char* what) {
            mm::PackKey kept;
            launched().clear();
            if (!mm::can_launch(a)) { check(false, "lut_overlap: the request itself"); return; }
            const bool got = mm::try_launch<kA, kB>(q, v.l, a, kept);
            q.wait_and_throw();
            check(got == want && launched().size() == (want ? 2u : 0u) && (kept == mm::PackKey{}) == !want, what);
        };
        View near, behind;
        grids_at(near, both - 64);
        run(near, r, false, "the last line of the room on the grids");
        r.room = room.p, r.y = reinterpret_cast<float*>(arena.p + both - 64);
        run(near, r, false, "y on the grids");
        r.room = arena.p, r.y = reinterpret_cast<float*>(y.p);
        grids_at(behind, both);
        run(behind, r, true, "the grids right behind the room");
    }
    launched().clear();
}
} // namespace

int main(int argc, char** argv) try {
    int rounds = 9;
    bool rounds_set = false, exact_only = false;
    std::vector<int> ms = {16, 8, 2};
    auto parse_int_strict = [](const char* s, int lo, int hi, int& out) -> bool {
        if (!s || !*s) return false;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (!end || *end != '\0' || v < lo || v > hi) return false;
        out = int(v);
        return true;
    };
    if (argc % 2 == 0) return 2;
    std::vector<std::string> given;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (std::find(given.begin(), given.end(), a) != given.end()) return 2;   // each option once
        given.push_back(a);
        if (a == "--rounds") {
            if (!parse_int_strict(argv[i + 1], 1, 100000, rounds)) return 2;
            rounds_set = true;
        } else if (a == "--exact") {
            int ex = 0;
            if (!parse_int_strict(argv[i + 1], 0, 1, ex)) return 2;
            exact_only = ex != 0;
        } else if (a == "--m") {
            if (!argv[i + 1][0]) return 2;
            ms.clear();
            for (const char* p = argv[i + 1]; *p;) {
                char* end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (!end || end == p || v < 2 || v > 16) return 2;
                ms.push_back(int(v));
                if (*end == ',') { p = end + 1; if (!*p) return 2; }
                else if (*end == '\0') break;
                else return 2;
            }
        } else return 2;
    }
    if (exact_only && rounds_set) return 2;
    if (exact_only) rounds = 0;
    if (ms.empty()) return 2;
    refusals();
    sycl::queue q(sycl::gpu_selector_v, {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    iq::MuseIquantLuts l;
    if (!iq::init_luts(q, l)) throw std::runtime_error("grids");
    {
        Buf flush(q, size_t(128) << 20);
        std::vector<uint64_t> h(flush.n / 8);
        for (size_t i = 0; i < h.size(); ++i) h[i] = mix(i);
        q.memcpy(flush.p, h.data(), flush.n).wait_and_throw();
        lut_overlap(q, l);
        packs(q, ms, rounds);
#ifndef B70_2AV_NO_SHARED
        shared(q, l, "gate_up", kB, kA, 19968, ms, rounds, flush);
        shared(q, l, "gate_up", kA, kA, 19968, ms, 0, flush);
        shared(q, l, "qkv_gate", kA, kB, 4096, ms, rounds, flush);
        shared(q, l, "qkv_gate", kB, kA, 4096, ms, rounds, flush);
#endif
        split<kA>(q, l, "down", 6656, 19968, ms, rounds, flush);
        split<kB>(q, l, "down", 6656, 19968, ms, rounds, flush);
        split<kA>(q, l, "wo", 6656, 4096, ms, rounds, flush);
        split<kB>(q, l, "wo", 6656, 4096, ms, rounds, flush);
    }
    iq::free_luts(q, l);
#ifdef B70_2AV_NO_SHARED
    constexpr bool kShared = false;
    std::printf("SKIPPED shared: built with B70_2AV_NO_SHARED, so y of v2 was not compared with v1\n");
#else
    constexpr bool kShared = true;
#endif
    const bool pass = !failures && proj_checks && (shared_checks > 0) == kShared;
    std::printf("checks=%d proj_checks=%d shared_checks=%d%s failures=%d %s\n", checks, proj_checks, shared_checks, kShared ? "" : " (SKIPPED)", failures, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
}
