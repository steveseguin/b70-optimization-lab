// Wave-2AT Track A: 2 to 16 rows of x on permuted I-quant, Q2_0, Q3_K and Q2_K tiles.
//   base   DpasKernel<T, 16 | 8, 1> of muse_glimmer_iquant_fast.hpp / muse_glimmer_k23_fast.hpp
//   1A     iqm16::SplitKernel, FP16: x packed once, work-groups that keep their grid, K split over 2 or 4 teams
//   1B     the same on int8 x (a scale per 32 K) and integer codes of W
// Reference of relL2: the exact FP32 kernels. Times are of events, cold after 128 MiB of PRNG data went through L2, and warm. `pack` is not in them.
// Build once per group of types, for less than 30 kernels each: -DB70_2AT_GROUP=0 (IQ3_S IQ3_XXS), 1 (IQ2_S Q3_K), 2 (Q2_K IQ4_XS),
// 3 (IQ2_XS IQ2_XXS), 4 (IQ1_S IQ1_M), 5 (Q2_0).
//   --rounds N (7)  --m LIST (16,8,4)  --exact 1: relL2 and guards only
// Exit code: 0 if all checks passed, 1 for failures, 2 for a bad command line.
#include <sycl/sycl.hpp>
#include "device.hpp"
#include "gguf.hpp"
template <size_t>
inline sycl::event muted_launch() { return {}; }
#define prof_emit(...) ::muted_launch<sizeof(__VA_ARGS__)>()   // the launches of these headers bring no kernels, and do nothing here
#include "xe2_iquant_gguf.hpp"
#include "../src/models/muse_glimmer_iquant_fast.hpp"
#include "../src/models/muse_glimmer_k23_fast.hpp"
#undef prof_emit
#include "../src/models/muse_glimmer_iq_m16_int8.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef B70_2AT_GROUP
#define B70_2AT_GROUP 0
#endif
using namespace b70;
namespace iq = b70::muse::iqfast;
namespace k23 = b70::muse::k23fast;
namespace mm = b70::muse::iqm16;
namespace {
int checks = 0, proj_checks = 0, failures = 0;
constexpr size_t kGuard = 4096;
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
struct Shape { const char* what; int N, K; };
constexpr Shape kShapes[] = {{"gate_up", 19968, 6656}, {"down", 6656, 19968}, {"wq", 4096, 6656}, {"wk", 512, 6656}, {"wo", 6656, 4096}};

template <uint32_t T>
void run(sycl::queue& q, const iq::MuseIquantLuts& l, Shape s, const std::vector<int>& ms, int rounds, Buf& flush) {
    constexpr bool K23 = mm::is_k23(T);
    auto host = weights(T, s.N, s.K);
    const double bytes = double(host.size());
    if (!(K23 ? k23::permute_matrix_cpu(T, host.data(), s.N, s.K) : iq::permute_matrix_cpu(T, host.data(), s.N, s.K))) throw std::runtime_error("permute");
    Buf w(q, host.size()), x(q, size_t(16) * s.K * 4), y(q, size_t(16) * s.N * 4 + kGuard), room(q, mm::pack_bytes(16, s.K, mm::Arith::fp16) + kGuard);
    std::vector<float> hx(size_t(16) * s.K);   // gaussian, a scale per row, some outliers
    for (size_t i = 0; i < hx.size(); ++i) {
        const uint64_t r = mix(i + 99);
        const double u = (double(r >> 32) + 1.0) / 4294967297.0, v = double(uint32_t(r)) / 4294967296.0;
        hx[i] = float(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v) * (1.0 + double(i / s.K) * 0.3) * (r % 997 == 0 ? 6.0 : 1.0));
    }
    q.memcpy(w.p, host.data(), host.size());
    q.memcpy(x.p, hx.data(), hx.size() * 4).wait_and_throw();
    const auto* W = reinterpret_cast<const uint32_t*>(w.p);
    const auto* X = reinterpret_cast<const float*>(x.p);
    auto* Y = reinterpret_cast<float*>(y.p);
    for (const int M : ms) {
        const auto geo = [&] {
            if constexpr (K23) return k23::dev::Geometry{W, X, Y, M, s.N, s.K, false};
            else return iq::dev::Geometry{W, l.grid(T), X, Y, M, s.N, s.K};
        }();
        const auto exact = [&] {
            if constexpr (K23) return old_launch<k23::dev::K23ExactKernel<T, 16>, 16>(q, geo);
            else return old_launch<iq::dev::ExactKernel<T, 16>, 16>(q, geo);
        };
        const auto base = [&] {
            if constexpr (K23) return M <= 8 ? old_launch<k23::dev::DpasKernel<T, 8, 1>, 8>(q, geo) : old_launch<k23::dev::DpasKernel<T, 16, 1>, 16>(q, geo);
            else return M <= 8 ? old_launch<iq::dev::DpasKernel<T, 8, 1>, 8>(q, geo) : old_launch<iq::dev::DpasKernel<T, 16, 1>, 16>(q, geo);
        };
        const auto split = [&]<mm::Arith A>() {
            return mm::launch_auto<T, A>(q, l.grid(T), w.p, room.p, Y, M, s.N, s.K);
        };
        std::vector<float> want(size_t(M) * s.N), got(want.size());
        exact();
        q.memcpy(want.data(), Y, want.size() * 4).wait_and_throw();
        double cold0 = 0, warm0 = 0;
        const auto one = [&](const char* name, double limit, auto pack, auto go) {
            // Guards: y from row M on, and the room from the end of the packed x on.
            q.memset(y.p, 0x7e, y.n), q.memset(room.p, 0x7e, room.n);
            const size_t used = pack(true);
            go();
            std::vector<uint8_t> hy(y.n), hr(room.n);
            q.memcpy(hy.data(), y.p, y.n), q.memcpy(hr.data(), room.p, room.n).wait_and_throw();
            size_t bad = 0;
            for (size_t i = want.size() * 4; i < hy.size(); ++i) bad += hy[i] != 0x7e;
            for (size_t i = used; i < hr.size(); ++i) bad += hr[i] != 0x7e;
            std::memcpy(got.data(), hy.data(), got.size() * 4);
            double e = 0, n = 0;
            for (size_t i = 0; i < got.size(); ++i) { const double d = double(got[i]) - want[i]; e += d * d, n += double(want[i]) * want[i]; }
            const double rel = std::sqrt(e / n);
            const bool ok = rel <= limit && bad == 0;
            ++checks, ++proj_checks, failures += !ok;
            std::vector<double> cold, warm, packs;
            for (int r = 0; r <= rounds && rounds; ++r) {
                q.parallel_for(sycl::range<1>(flush.n / 64), Flush{reinterpret_cast<uint32_t*>(flush.p)});
                sycl::event p;
                pack(false, &p);   // in cold rounds too the rounded x is fresh in L2, as it is behind the kernel that made x
                auto c = go(), h = go();
                q.wait_and_throw();
                if (!r) continue;
                cold.push_back(us(c)), warm.push_back(us(h));
                if (used) packs.push_back(us(p));
            }
            if (rounds > 0) {
                const double c = median(cold), h = median(warm);
                if (!cold0) cold0 = c, warm0 = h;
                std::printf("%s %-8s %-7s M=%-2d %-4s cold %7.1f us %5.1f GB/s %4.2fx floor  warm %7.1f us %5.1f GB/s  gain %5.3f %5.3f  pack %4.1f us  relL2 %.2e\n", ok ? "ok  " : "FAIL",
                            ggml_type_name(T), s.what, M, name, c, bytes / c * 1e-3, c / (bytes / 596.9e3), h, bytes / h * 1e-3, cold0 / c, warm0 / h, packs.empty() ? 0.0 : median(packs), rel);
            } else {
                std::printf("%s %-8s %-7s M=%-2d %-4s exact-only  relL2 %.2e\n", ok ? "ok  " : "FAIL", ggml_type_name(T), s.what, M, name, rel);
            }
        };
        const auto pack = [&]<mm::Arith A>(bool, sycl::event* e = nullptr) {
            auto ev = mm::launch_pack<A>(q, X, room.p, M, s.K);
            if (e) *e = ev;
            return mm::pack_bytes(M, s.K, A);
        };
        one("base", 1e-3, [&](bool, sycl::event* = nullptr) { return size_t(0); }, base);
        one("1A", 1e-3, [&](bool b, sycl::event* e = nullptr) { return pack.template operator()<mm::Arith::fp16>(b, e); }, [&] { return split.template operator()<mm::Arith::fp16>(); });
        one("1B", 8e-3, [&](bool b, sycl::event* e = nullptr) { return pack.template operator()<mm::Arith::int8>(b, e); }, [&] { return split.template operator()<mm::Arith::int8>(); });
        std::fflush(stdout);
    }
}

// can_launch() launches and reads nothing, so the addresses are made up via uintptr_t (no UB pointer arithmetic).
void refusals() {
    const auto at = [](uintptr_t v) { return reinterpret_cast<void*>(v); };
    const uintptr_t kW = 0x10000000u, kX = 0x20000000u, kY = 0x30000000u, kR = 0x40000000u;
    const mm::Request good{GGML_IQ3_XXS, at(kW), static_cast<float*>(at(kX)), static_cast<float*>(at(kY)), 16, 19968, 6656, at(kR), size_t(1) << 20};
    const auto expect = [&](const char* what, bool want, auto change) {
        mm::Request r = good;
        change(r);
        const bool ok = mm::can_launch(r) == want;
        ++checks, failures += !ok;
        if (!ok) std::printf("FAIL can_launch: %s\n", what);
    };
    expect("good", true, [](mm::Request&) {});
    expect("M = 1", false, [](mm::Request& r) { r.M = 1; });
    expect("M = 2", true, [](mm::Request& r) { r.M = 2; });
    expect("M = 17", false, [](mm::Request& r) { r.M = 17; });
    expect("N % 16", false, [](mm::Request& r) { r.N -= 8; });
    expect("K % 256", false, [](mm::Request& r) { r.K -= 32; });
    expect("Q4_K", false, [](mm::Request& r) { r.type = GGML_Q4_K; });
    expect("I-quant down", false, [](mm::Request& r) { r.N = 6656, r.K = 19968; });
    expect("Q3_K down", true, [](mm::Request& r) { r.type = GGML_Q3_K, r.N = 6656, r.K = 19968; });
    expect("no room", false, [](mm::Request& r) { r.room = nullptr; });
    expect("room one byte short", false, [](mm::Request& r) { r.room_bytes = mm::pack_bytes(16, 6656, mm::Arith::int8) - 1; });
    expect("room just enough", true, [](mm::Request& r) { r.room_bytes = mm::pack_bytes(16, 6656, mm::Arith::int8); });
    expect("x + 4 bytes", false, [&](mm::Request& r) { r.x = static_cast<float*>(at(kX + 4)); });
    expect("y + 4 bytes", false, [&](mm::Request& r) { r.y = static_cast<float*>(at(kY + 4)); });
    expect("room + 1 byte", false, [&](mm::Request& r) { r.room = at(kR + 1); });
    expect("w + 1 byte", false, [&](mm::Request& r) { r.w = at(kW + 1); });
    expect("room on x", false, [&](mm::Request& r) { r.room = at(kX + 64); });
    expect("room on y", false, [&](mm::Request& r) { r.room = at(kY + 64); });
    expect("room on w", false, [&](mm::Request& r) { r.room = at(kW + 64); });
    expect("y on x", false, [&](mm::Request& r) { r.y = static_cast<float*>(at(kX + 64)); });
    expect("y on w", false, [&](mm::Request& r) { r.y = static_cast<float*>(at(kW + 64)); });
    expect("room UINTPTR_MAX wrap", false, [&](mm::Request& r) { r.room = at(UINTPTR_MAX - 63); });
    // Explicit overlap check for LUT region (same helper try_launch() uses).
    const bool lut_ov = mm::overlap(at(0x50000000u), mm::pack_bytes(16, 6656, mm::Arith::int8), at(0x50000000u), iq::MuseIquantLuts::kBytes);
    ++checks, failures += !lut_ov;
    if (!lut_ov) std::printf("FAIL overlap: LUT collision not detected\n");
}
} // namespace

int main(int argc, char** argv) try {
    int rounds = 7;
    bool rounds_set = false, exact_only = false;
    std::vector<int> ms = {16, 8, 4};
    auto parse_int_strict = [](const char* s, int lo, int hi, int& out) -> bool {
        if (!s || !*s) return false;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (!end || *end != '\0' || v < lo || v > hi) return false;
        out = int(v);
        return true;
    };
    if (argc % 2 == 0) return 2;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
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
        for (const Shape s : kShapes) {
#if B70_2AT_GROUP == 0
            run<GGML_IQ3_S>(q, l, s, ms, rounds, flush);
            run<GGML_IQ3_XXS>(q, l, s, ms, rounds, flush);
#elif B70_2AT_GROUP == 1
            run<GGML_IQ2_S>(q, l, s, ms, rounds, flush);
            run<GGML_Q3_K>(q, l, s, ms, rounds, flush);
#elif B70_2AT_GROUP == 2
            run<GGML_Q2_K>(q, l, s, ms, rounds, flush);
            run<GGML_IQ4_XS>(q, l, s, ms, rounds, flush);
#elif B70_2AT_GROUP == 3
            run<GGML_IQ2_XS>(q, l, s, ms, rounds, flush);
            run<GGML_IQ2_XXS>(q, l, s, ms, rounds, flush);
#elif B70_2AT_GROUP == 4
            run<GGML_IQ1_S>(q, l, s, ms, rounds, flush);
            run<GGML_IQ1_M>(q, l, s, ms, rounds, flush);
#else
            run<GGML_Q2_0>(q, l, s, ms, rounds, flush);
#endif
        }
    }
    iq::free_luts(q, l);
    std::printf("checks=%d proj_checks=%d failures=%d %s\n", checks, proj_checks, failures, failures || !proj_checks ? "FAIL" : "PASS");
    return failures || !checks || !proj_checks ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
}
