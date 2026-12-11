// test_xdgej_m28.cpp: Host ASan+UBSan bit-exactness & safety suite for src/xmx_esimd_m28.hpp (Win #39).
// Compiles the ACTUAL production headers (src/bfsplit.hpp, src/xmx_esimd.hpp, src/xmx_q6e_compact.hpp,
// and src/xmx_esimd_m28.hpp) on a strict multi-threaded mock ESIMD runtime with:
//   - bounds-checked & alignment-checked block_load, block_store, prefetch, gather, scatter
//   - bounds-checked, 16B-aligned, init-tracked SLM + real std::barrier parity checking
//   - exact IEEE half/bf16 conversions + deterministic DPAS & esx::fma models
//   - full bit-exact comparison of XDGroupEJFast & XWoQ8Fast against incumbent XDGroupEJ & XQ6C & fz::attn_tail
//   - cross-build FMA vs -DINK_NO_FMA digest check on all non-tail kernels
//
// Build (from inkling2, repeat with -DINK_NO_FMA):
//   T=$(mktemp -d); trap "rm -rf $T" EXIT; grep -qx 'constexpr int TG = 4352;' src/xmx_dense.hpp &&
//   for f in bfsplit xmx_esimd xmx_q6e_compact; do sed -E '/^#include ("xmx_dense.hpp"|"xmx_esimd.hpp"|<sycl\/)/d' src/$f.hpp > $T/$f.mock.hpp; done &&
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       [-DINK_NO_FMA] -I$T -Isrc tools/test_xdgej_m28.cpp -o $T/test_xdgej_m28 -pthread && $T/test_xdgej_m28

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#pragma GCC diagnostic ignored "-Wunknown-pragmas"

// ==== Strict Mock SYCL / ESIMD Runtime ====
namespace mock {
struct Error : std::logic_error { using std::logic_error::logic_error; };
inline void need(bool c, const char *what) { if (!c) throw Error(std::string("mock: ") + what); }

inline float h2f(std::uint16_t h) {
    const std::uint32_t s = (std::uint32_t)(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) { const float v = std::ldexp((float)m, -24); return s ? -v : v; }
    if (e == 31) return std::bit_cast<float>(s | 0x7f800000u | (m ? (0x00400000u | (m << 13)) : 0u));
    return std::bit_cast<float>(s | (e + 112u) << 23 | m << 13);
}
inline std::uint16_t f2bf(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct Stats {
    std::atomic<long> dpas{0}, gloads{0}, gstores{0}, prefetches{0}, slm_ld{0}, slm_st{0};
    void reset() { dpas = 0; gloads = 0; gstores = 0; prefetches = 0; slm_ld = 0; slm_st = 0; }
};
inline Stats stats;

struct Group {
    std::vector<unsigned char> slm = std::vector<unsigned char>(65536, 0xa5);
    std::vector<char> written = std::vector<char>(65536, 0);
    std::barrier<> bar;
    std::vector<int> nbar, decl;
    explicit Group(int L) : bar(L), nbar(L, 0), decl(L, -1) {}
};
struct Item { Group *g; int lid; };
inline thread_local Item *cur = nullptr;
} // namespace mock

namespace sycl {
template <class To, class From> To bit_cast(const From &f) { return std::bit_cast<To>(f); }
inline float fabs(float x) { return std::fabs(x); }
struct half { std::uint16_t u; operator float() const { return mock::h2f(u); } };
namespace ext::oneapi {
struct bfloat16 { std::uint16_t u; operator float() const { return std::bit_cast<float>((std::uint32_t)u << 16); } };
namespace experimental {
struct properties_tag {};
template <class... P> struct properties { constexpr properties(P...) {} };
template <class... P> properties(P...) -> properties<P...>;
} // namespace experimental
} // namespace ext::oneapi
namespace ext::intel::experimental {
template <int G> struct grf_size_t {};
template <int G> inline constexpr grf_size_t<G> grf_size{};
} // namespace ext::intel::experimental
template <int D> struct range {
    std::size_t v[D];
    range(std::size_t a) requires(D == 1) : v{a} {}
    range(std::size_t a, std::size_t b) requires(D == 2) : v{a, b} {}
    std::size_t operator[](int i) const { return v[i]; }
};
template <int D> struct id { std::size_t v[D]; std::size_t operator[](int i) const { return v[i]; } };
template <int D> struct item { std::size_t v[D]; std::size_t operator[](int i) const { return v[i]; } };
template <int D> struct nd_range { range<D> g, l; nd_range(range<D> a, range<D> b) : g(a), l(b) {} };
template <int D> struct nd_item {
    std::size_t lid, grp;
    std::size_t get_local_id(int) const { return lid; }
    std::size_t get_group(int) const { return grp; }
    std::size_t get_global_id(int) const { return grp * 1 + lid; }
};
struct event { void wait() {} void wait_and_throw() {} };
struct queue {
    long launches = 0;
    template <int D, class F> event parallel_for(range<D> r, F f) {
        if constexpr (D == 1) {
            for (std::size_t i = 0; i < r[0]; ++i) {
                if constexpr (std::is_invocable_v<F &, item<1>>) f(item<1>{{i}});
                else f(id<1>{{i}});
            }
        } else {
            for (std::size_t i = 0; i < r[0]; ++i)
                for (std::size_t k = 0; k < r[1]; ++k) {
                    if constexpr (std::is_invocable_v<F &, item<2>>) f(item<2>{{i, k}});
                    else f(id<2>{{i, k}});
                }
        }
        return {};
    }
    template <class F> event parallel_for(nd_range<1> r, F f) {
        const std::size_t G = r.g[0], L = r.l[0];
        mock::need(L >= 1 && L <= 64 && G % L == 0 && G > 0, "nd_range invalid");
        ++launches;
        const std::size_t nwg = G / L;
        std::mutex em;
        std::exception_ptr err;
        for (std::size_t w = 0; w < nwg; ++w) {
            auto g = std::make_unique<mock::Group>((int)L);
            std::vector<std::thread> th;
            th.reserve(L);
            for (std::size_t l = 0; l < L; ++l)
                th.emplace_back([&, l] {
                    mock::Item it{g.get(), (int)l};
                    mock::cur = &it;
                    try {
                        f(nd_item<1>{l, w});
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(em);
                        if (!err) err = std::current_exception();
                    }
                    mock::cur = nullptr;
                    g->bar.arrive_and_drop();
                });
            for (auto &t : th) t.join();
            if (!err) {
                for (std::size_t l = 1; l < L; ++l) {
                    if (g->nbar[l] != g->nbar[0] || g->decl[l] != g->decl[0]) {
                        err = std::make_exception_ptr(mock::Error("mock: barrier/slm_init divergence"));
                        break;
                    }
                }
            }
            if (err) break;
        }
        if (err) std::rethrow_exception(err);
        return {};
    }
};
} // namespace sycl

namespace sycl::ext::intel::esimd {
enum class cache_hint { none, uncached, cached, write_back, write_through, streaming, read_invalidate };
template <cache_hint H> struct cache_hint_L1_t {};
template <cache_hint H> struct cache_hint_L2_t {};
template <cache_hint H> inline constexpr cache_hint_L1_t<H> cache_hint_L1{};
template <cache_hint H> inline constexpr cache_hint_L2_t<H> cache_hint_L2{};
template <int A> struct alignment_t {};
template <int A> inline constexpr alignment_t<A> alignment{};
template <class P> struct align_of { static constexpr int value = 0; };
template <int A> struct align_of<alignment_t<A>> { static constexpr int value = A; };
template <class... P> struct properties {
    constexpr properties(P...) {}
    static constexpr int align = std::max({0, align_of<P>::value...});
};
template <class... P> properties(P...) -> properties<P...>;
template <class X> struct is_props : std::false_type {};
template <class... P> struct is_props<properties<P...>> : std::true_type {};

template <class T, int N> class simd;
template <class T, int W> class simd_view;
template <int N> struct simd_mask {
    uint16_t v[N];
    simd_mask() { for (int i = 0; i < N; ++i) v[i] = 0; }
};
template <class X> struct is_simdish : std::false_type {};
template <class T, int N> struct is_simdish<simd<T, N>> : std::true_type {};
template <class T, int N> struct is_simdish<simd_view<T, N>> : std::true_type {};
} // namespace sycl::ext::intel::esimd

namespace mock {
template <class To, class From> To conv(From x) {
    namespace so = sycl::ext::oneapi;
    if constexpr (std::is_same_v<To, From>) return x;
    else if constexpr (std::is_same_v<To, so::bfloat16>) {
        static_assert(std::is_same_v<From, float>, "mock: bf16 from float only");
        return so::bfloat16{f2bf(x)};
    } else if constexpr (std::is_same_v<From, sycl::half> || std::is_same_v<From, so::bfloat16>) {
        static_assert(std::is_same_v<To, float>, "mock: half/bf16 to float only");
        return (float)x;
    } else {
        static_assert(std::is_arithmetic_v<To> && std::is_arithmetic_v<From>, "mock: arithmetic conversion");
        return static_cast<To>(x);
    }
}
} // namespace mock

namespace sycl::ext::intel::esimd {
template <class T, int N> class simd {
    static_assert(N > 0, "simd: N > 0");
public:
    using element_type = T;
    static constexpr int length = N;
    unsigned char raw[(std::size_t)N * sizeof(T)];
    simd() { std::memset(raw, 0xcd, sizeof raw); }
    simd(const simd &) = default;
    simd &operator=(const simd &) = default;
    template <class U> requires std::is_arithmetic_v<U> simd(U x) {
        for (int i = 0; i < N; ++i) set(i, mock::conv<T>(x));
    }
    simd(T base, T step) requires std::is_arithmetic_v<T> {
        for (int i = 0; i < N; ++i) set(i, (T)(base + step * (T)i));
    }
    template <class U> requires(!std::is_same_v<U, T>) simd(const simd<U, N> &o) {
        for (int i = 0; i < N; ++i) set(i, mock::conv<T>(o.get(i)));
    }
    template <class U> simd(const simd_view<U, N> &o) {
        for (int i = 0; i < N; ++i) set(i, mock::conv<T>(o.get(i)));
    }
    template <class U> requires std::is_arithmetic_v<U> simd &operator=(U x) { return *this = simd(x); }
    template <class U> requires(!std::is_same_v<U, T>) simd &operator=(const simd<U, N> &o) { return *this = simd(o); }
    template <class U> simd &operator=(const simd_view<U, N> &o) { return *this = simd(o); }
    T get(int i) const {
        mock::need(i >= 0 && i < N, "simd: element index");
        T x;
        std::memcpy(&x, raw + (std::size_t)i * sizeof(T), sizeof(T));
        return x;
    }
    void set(int i, T x) {
        mock::need(i >= 0 && i < N, "simd: element index");
        std::memcpy(raw + (std::size_t)i * sizeof(T), &x, sizeof(T));
    }
    template <int W, int S> simd_view<T, W> select(int off) { return simd_view<T, W>(raw, N, off, S); }
    template <class U> simd_view<U, (int)((std::size_t)N * sizeof(T) / sizeof(U))> bit_cast_view() {
        static_assert(((std::size_t)N * sizeof(T)) % sizeof(U) == 0, "bit_cast_view: sizes");
        constexpr int M = (int)((std::size_t)N * sizeof(T) / sizeof(U));
        return simd_view<U, M>(raw, M, 0, 1);
    }
};

template <class T, int W> class simd_view {
    unsigned char *base;
    int cap, off, str;
public:
    using element_type = T;
    static constexpr int length = W;
    simd_view(unsigned char *b, int cap_, int o, int s) : base(b), cap(cap_), off(o), str(s) {
        mock::need(o >= 0 && s >= 1 && o + (W - 1) * s < cap_, "select out of region");
    }
    simd_view(const simd_view &) = default;
    T get(int i) const {
        mock::need(i >= 0 && i < W, "view: element index");
        T x;
        std::memcpy(&x, base + (std::size_t)(off + i * str) * sizeof(T), sizeof(T));
        return x;
    }
    void set(int i, T x) const {
        mock::need(i >= 0 && i < W, "view: element index");
        std::memcpy(base + (std::size_t)(off + i * str) * sizeof(T), &x, sizeof(T));
    }
    template <int W2, int S2> simd_view<T, W2> select(int o) {
        mock::need(o >= 0 && o + (W2 - 1) * S2 < W, "select of view OOB");
        return simd_view<T, W2>(base, cap, off + o * str, str * S2);
    }
    simd_view &operator=(const simd_view &v) { return *this = simd<T, W>(v); }
    template <class U> simd_view &operator=(const simd<U, W> &v) {
        for (int i = 0; i < W; ++i) set(i, mock::conv<T>(v.get(i)));
        return *this;
    }
    template <class U> simd_view &operator=(const simd_view<U, W> &v) { return *this = simd<U, W>(v); }
    template <class U> requires std::is_arithmetic_v<U> simd_view &operator=(U x) { return *this = simd<T, W>(x); }
};

template <class X> struct elem { using type = X; static constexpr int n = 0; };
template <class T, int N> struct elem<simd<T, N>> { using type = T; static constexpr int n = N; };
template <class T, int N> struct elem<simd_view<T, N>> { using type = T; static constexpr int n = N; };
template <class X> auto elem_at(const X &x, int i) {
    if constexpr (is_simdish<X>::value) return x.get(i);
    else return x;
}

#define MOCK_BINOP(OP)                                                                                                 \
    template <class A, class B> requires(is_simdish<A>::value || is_simdish<B>::value)                                 \
    auto operator OP(const A &a, const B &b) {                                                                         \
        constexpr int N = elem<A>::n ? elem<A>::n : elem<B>::n;                                                        \
        static_assert(!elem<A>::n || !elem<B>::n || elem<A>::n == elem<B>::n, "simd length mismatch");                 \
        using R = decltype(std::declval<typename elem<A>::type>() OP std::declval<typename elem<B>::type>());          \
        simd<R, N> r;                                                                                                  \
        for (int i = 0; i < N; ++i) r.set(i, elem_at(a, i) OP elem_at(b, i));                                          \
        return r;                                                                                                      \
    }
MOCK_BINOP(+) MOCK_BINOP(-) MOCK_BINOP(*) MOCK_BINOP(&) MOCK_BINOP(|) MOCK_BINOP(^) MOCK_BINOP(<<) MOCK_BINOP(>>)
#undef MOCK_BINOP

template <class A, class B> requires(is_simdish<A>::value || is_simdish<B>::value)
auto operator==(const A &a, const B &b) {
    constexpr int N = elem<A>::n ? elem<A>::n : elem<B>::n;
    simd_mask<N> m;
    for (int i = 0; i < N; ++i) m.v[i] = (elem_at(a, i) == elem_at(b, i)) ? 1u : 0u;
    return m;
}
template <class T, int N>
simd<T, N> merge(const simd<T, N> &a, const simd<T, N> &b, const simd_mask<N> &m) {
    simd<T, N> r;
    for (int i = 0; i < N; ++i) r.set(i, m.v[i] ? a.get(i) : b.get(i));
    return r;
}

template <class T, int N, class P> requires is_props<P>::value simd<T, N> block_load(const T *p, P) {
    constexpr int A = P::align ? P::align : 4;
    mock::need(p != nullptr, "block_load: null");
    mock::need(reinterpret_cast<std::uintptr_t>(p) % A == 0, "block_load: alignment");
    mock::stats.gloads.fetch_add(1);
    simd<T, N> r;
    std::memcpy(r.raw, p, sizeof r.raw);
    return r;
}
template <class T, int N> void block_store(T *p, simd<T, N> v) {
    mock::need(p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 16 == 0, "block_store: 16B alignment");
    mock::stats.gstores.fetch_add(1);
    std::memcpy(p, v.raw, sizeof v.raw);
}
template <class T, int N, class P> void prefetch(const T *p, P) {
    static_assert((std::size_t)N * sizeof(T) <= 256, "prefetch: keep <= 256B for IGC LSC safety");
    mock::need(p != nullptr, "prefetch: null");
    mock::need(reinterpret_cast<std::uintptr_t>(p) % 4 == 0, "prefetch: alignment");
    // Touch first and last byte under ASan to prove prefetch is strictly in-bounds!
    volatile unsigned char lo = *reinterpret_cast<const unsigned char *>(p);
    volatile unsigned char hi = *(reinterpret_cast<const unsigned char *>(p) + (std::size_t)N * sizeof(T) - 1u);
    (void)lo; (void)hi;
    mock::stats.prefetches.fetch_add(1);
}
template <class T, int N, class O> simd<T, N> gather(const T *p, simd<O, N> off) {
    simd<T, N> r;
    for (int i = 0; i < N; ++i) {
        mock::need(off.get(i) % sizeof(T) == 0, "gather: offset alignment");
        T x;
        std::memcpy(&x, reinterpret_cast<const unsigned char *>(p) + off.get(i), sizeof(T));
        r.set(i, x);
    }
    return r;
}
template <class T, int N, class O> void scatter(T *p, simd<O, N> off, simd<T, N> v) {
    for (int i = 0; i < N; ++i) {
        mock::need(off.get(i) % sizeof(T) == 0, "scatter: offset alignment");
        const T x = v.get(i);
        std::memcpy(reinterpret_cast<unsigned char *>(p) + off.get(i), &x, sizeof(T));
    }
}
template <std::uint32_t S> void slm_init() {
    mock::need(mock::cur && S <= 65536, "slm_init: invalid");
    mock::need(mock::cur->g->decl[mock::cur->lid] < 0, "slm_init twice");
    mock::cur->g->decl[mock::cur->lid] = (int)S;
}
inline void slm_check(std::uint32_t off, std::size_t n) {
    mock::need(mock::cur != nullptr, "SLM outside work-item");
    const int decl = mock::cur->g->decl[mock::cur->lid];
    mock::need(decl >= 0, "SLM before slm_init");
    mock::need(off % 16 == 0, "SLM offset not 16B aligned");
    mock::need((std::size_t)off + n <= (std::size_t)decl, "SLM OOB");
}
template <class T, int N> void slm_block_store(std::uint32_t off, simd<T, N> v) {
    slm_check(off, sizeof v.raw);
    mock::stats.slm_st.fetch_add(1);
    std::memcpy(mock::cur->g->slm.data() + off, v.raw, sizeof v.raw);
    std::memset(mock::cur->g->written.data() + off, 1, sizeof v.raw);
}
template <class T, int N> simd<T, N> slm_block_load(std::uint32_t off) {
    simd<T, N> r;
    slm_check(off, sizeof r.raw);
    for (std::size_t i = 0; i < sizeof r.raw; ++i)
        mock::need(mock::cur->g->written[off + i] != 0, "SLM load of uninitialized byte");
    mock::stats.slm_ld.fetch_add(1);
    std::memcpy(r.raw, mock::cur->g->slm.data() + off, sizeof r.raw);
    return r;
}
inline void barrier() {
    mock::need(mock::cur != nullptr, "barrier outside work-item");
    ++mock::cur->g->nbar[mock::cur->lid];
    mock::cur->g->bar.arrive_and_wait();
}
} // namespace sycl::ext::intel::esimd

namespace sycl::ext::intel::experimental::esimd {
template <class T, int N>
::sycl::ext::intel::esimd::simd<T, N> fma(::sycl::ext::intel::esimd::simd<T, N> a,
                                          ::sycl::ext::intel::esimd::simd<T, N> b,
                                          ::sycl::ext::intel::esimd::simd<T, N> c) {
    static_assert(std::is_same_v<T, float>, "fma: float");
    ::sycl::ext::intel::esimd::simd<T, N> r;
    for (int i = 0; i < N; ++i) r.set(i, std::fma(a.get(i), b.get(i), c.get(i)));
    return r;
}
} // namespace sycl::ext::intel::experimental::esimd

namespace sycl::ext::intel::esimd::xmx {
template <int SD, int RCt, class T, class CT, class BT, class AT, int N, int BN, int AN>
::sycl::ext::intel::esimd::simd<T, N> dpas(::sycl::ext::intel::esimd::simd<CT, N> C,
                                           ::sycl::ext::intel::esimd::simd<BT, BN> B,
                                           ::sycl::ext::intel::esimd::simd<AT, AN> A) {
    using bf = ::sycl::ext::oneapi::bfloat16;
    static_assert(SD == 8 && RCt >= 1 && RCt <= 8, "dpas: SD=8, RC=1..8");
    static_assert(std::is_same_v<T, float> && std::is_same_v<CT, float> && std::is_same_v<BT, bf> && std::is_same_v<AT, bf>);
    static_assert(BN == 256 && AN == RCt * 16 && N == RCt * 16);
    float b[16][16], a[RCt][16];
    for (int k = 0; k < 16; ++k)
        for (int n = 0; n < 16; ++n) b[k][n] = (float)B.get((k / 2) * 32 + 2 * n + k % 2);
    for (int t = 0; t < RCt; ++t)
        for (int k = 0; k < 16; ++k) a[t][k] = (float)A.get(t * 16 + k);
    ::sycl::ext::intel::esimd::simd<T, N> r;
    for (int t = 0; t < RCt; ++t)
        for (int n = 0; n < 16; ++n) {
            float acc = C.get(t * 16 + n);
            for (int k = 0; k < 16; ++k) acc = std::fma(a[t][k], b[k][n], acc);
            r.set(t * 16 + n, acc);
        }
    mock::stats.dpas.fetch_add(1);
    return r;
}
} // namespace sycl::ext::intel::esimd::xmx

#define SYCL_ESIMD_KERNEL
#define SYCL_ESIMD_FUNCTION

// ==== Include actual production headers (SYCL includes stripped by build script) + staged prototype ====
#include "bfsplit.mock.hpp"
namespace ink::xd { constexpr int TG = 4352; }
#include "xmx_esimd.mock.hpp"
#include "xmx_q6e_compact.mock.hpp"
#define INK_XDM28_MOCK_ESIMD 1
#include "xmx_esimd_m28.hpp"
#undef INK_XDM28_MOCK_ESIMD

using namespace ink;
namespace m28 = ink::xdm28;

namespace {
#ifdef INK_NO_FMA
const char *const BUILD_MODE = "INK_NO_FMA";
#else
const char *const BUILD_MODE = "fma";
#endif

int fails = 0;
long long checked_words = 0, checked_configs = 0;
uint64_t digest = 0xcbf29ce484222325ull;

#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            ++fails;                                                                                                   \
            if (fails <= 50) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } \
        }                                                                                                              \
    } while (0)

template <class F> bool throws_invalid(F &&f) {
    try { f(); } catch (const std::invalid_argument &) { return true; }
    return false;
}

uint32_t fb(float f) { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) { return std::bit_cast<float>(u); }
void dig_u32(uint32_t w) {
    for (int i = 0; i < 4; ++i) { digest ^= (w >> (8 * i)) & 0xffu; digest *= 0x100000001b3ull; }
}

template <class T> struct ABuf {
    T *p = nullptr;
    size_t n = 0;
    explicit ABuf(size_t count = 0) { alloc(count); }
    ~ABuf() { if (p) ::operator delete[](p, std::align_val_t{64}); }
    ABuf(const ABuf &) = delete;
    ABuf &operator=(const ABuf &) = delete;
    void alloc(size_t count) {
        if (p) ::operator delete[](p, std::align_val_t{64});
        n = count;
        p = count ? static_cast<T *>(::operator new[](count * sizeof(T), std::align_val_t{64})) : nullptr;
    }
};

sycl::queue Q;
int mp_of(int m) { return m <= 2 ? 2 : m <= 4 ? 4 : 8; }

#ifndef INK_NO_FMA
// Reference fz::attn_tail (matching src/fused.hpp & test_wo_mr.cpp)
float ref_mac(float acc, float a, float b) {
    return std::fma(a, b, acc);
}
void ref_attn_tail(const float *ob, const float *si, float *so, const float *cv, float sc, float *y,
                   const float *res, float *fo, int rows, int ldy, int mst, float *stok, size_t sst) {
    for (int t = 0; t < mst; ++t) {
        for (int c = 0; c < rows; ++c) {
            float win[4];
            for (int i = 0; i < 4; ++i) {
                const int tt = t - 3 + i;
                win[i] = tt >= 0 ? ob[(size_t)tt * ldy + c] : si[(size_t)c * 3 + (3 + tt)];
            }
            float s = 0.0f;
            for (int i = 0; i < 4; ++i) s = ref_mac(s, win[i], cv[(size_t)c * 4 + i]);
            const float o = (win[3] + s) * sc;
            y[(size_t)t * ldy + c] = o;
            if (res) fo[(size_t)t * ldy + c] = res[(size_t)t * ldy + c] + o;
            float *sv = (t == mst - 1) ? so : (stok ? stok + (size_t)t * sst : nullptr);
            if (sv) {
                for (int k = 0; k < 3; ++k) sv[(size_t)c * 3 + k] = win[1 + k];
            }
        }
    }
}
#endif

// Synthetic Q8E / BFE / Q6E+Q6C generators
struct Mat {
    int kind, rows, cols;
    ABuf<uint8_t> w_e, w_c;
};
void gen_q8(Mat &m, int rows, int cols, std::mt19937 &rng) {
    m.kind = xd::EK_Q8; m.rows = rows; m.cols = cols;
    const size_t rb = (size_t)cols * 34 / 32;
    ABuf<uint8_t> src(rb * rows);
    m.w_e.alloc(rb * rows);
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = src.p + (size_t)r * rb;
        for (int c = 0; c < cols; ++c) row[c] = (uint8_t)(int8_t)((int)(rng() % 255) - 127);
        for (int b = 0; b < cols / 32; ++b) {
            uint16_t sc = (uint16_t)((rng() & 0x8000u) | (0x1400u + rng() % 0x1800u));
            if ((rng() & 31u) == 0) sc = (uint16_t)(rng() & 0x83ffu); // subnormal / signed zero
            row[cols + 2 * b] = (uint8_t)sc;
            row[cols + 2 * b + 1] = (uint8_t)(sc >> 8);
        }
    }
    xd::repack_q8e(Q, src.p, rb, rows, cols, m.w_e.p);
}
void gen_bf(Mat &m, int rows, int cols, std::mt19937 &rng) {
    m.kind = xd::EK_BF; m.rows = rows; m.cols = cols;
    const int rpad = (rows + 15) / 16 * 16;
    ABuf<uint16_t> src((size_t)rows * cols);
    m.w_e.alloc((size_t)rpad * cols * 2);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    for (size_t i = 0; i < src.n; ++i) {
        float v = nd(rng);
        if ((rng() & 63u) == 0) v = -0.0f;
        src.p[i] = mock::f2bf(v);
    }
    xd::repack_bfe(Q, src.p, rows, cols, rpad, reinterpret_cast<uint16_t *>(m.w_e.p));
}
void gen_q6(Mat &m, int rows, int cols, std::mt19937 &rng) {
    m.kind = xd::EK_Q6; m.rows = rows; m.cols = cols;
    const int ng = cols / 256;
    const size_t raw_rb = (size_t)ng * q6c::Q6K_BLOCK;
    std::vector<uint8_t> raw(raw_rb * rows);
    for (auto &b : raw) b = (uint8_t)rng();
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < ng; ++g) {
            uint8_t *blk = raw.data() + (size_t)r * raw_rb + (size_t)g * q6c::Q6K_BLOCK;
            uint16_t d = (rng() % 4 == 0)
                             ? (uint16_t)((rng() & 0x8000u) | (0x0400u + rng() % 0x3000u))
                             : (uint16_t)(rng() & 0x83ffu); // mostly fp16 subnormals like real model!
            blk[208] = (uint8_t)d;
            blk[209] = (uint8_t)(d >> 8);
        }
    }
    const q6c::Geo g6 = q6c::Geo::make(rows, cols);
    m.w_c.alloc(g6.bytes(q6c::V_Q6C));
    q6c::pack_matrix(raw.data(), raw_rb, q6c::SRC_RAW, rows, cols, m.w_c.p, m.w_c.n);
    m.w_e.alloc(g6.bytes(q6c::V_Q6E));
    q6c::unpack_matrix(m.w_c.p, rows, cols, m.w_e.p, m.w_e.n);
}

// 1. Fail-closed validation checks
void test_plan_validation() {
    ABuf<uint8_t> w8((size_t)2 * 9 * xd::TG), w6c(q6c::Geo::make(32, 2304).bytes(q6c::V_Q6C));
    ABuf<uint16_t> pe((size_t)3 * 2304 * 8);
    ABuf<float> y((size_t)8 * 32), cv(32 * 4), si(32 * 3), so(32 * 3), stok((size_t)7 * 32 * 3), res((size_t)8 * 32), fo((size_t)8 * 32);

    m28::JobSpec good{};
    good.w = w8.p; good.w_bytes = w8.n; good.kind = xd::EK_Q8; good.rows = 32;
    good.p = pe.p; good.p_bytes = pe.n * 2; good.y = y.p; good.y_bytes = y.n * 4; good.ldy = 32;

    // Valid plan
    {
        auto p = m28::EjPlan::make(8, false, 2304, 5, &good, 1);
        CHECK(p.mr() == 8 && p.mst() == 5 && p.ng() == 9 && !p.has_q6c() && !p.has_tail(), "valid EjPlan");
    }
    // Zero-init rejected
    {
        m28::JobSpec z{};
        CHECK(throws_invalid([&] { (void)m28::EjPlan::make(4, false, 2304, 4, &z, 1); }), "zero JobSpec");
    }
    // Bad MR, cols, mst, nj
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(1, false, 2304, 1, &good, 1); }), "MR=1");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(3, false, 2304, 3, &good, 1); }), "MR=3");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(5, false, 2304, 5, &good, 1); }), "MR=5");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 128, 4, &good, 1); }), "cols=128");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 3328, 4, &good, 1); }), "cols=3328");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 0, &good, 1); }), "mst=0");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(4, false, 2304, 5, &good, 1); }), "mst>mr");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(4, false, 2304, 4, nullptr, 1); }), "null js");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(4, false, 2304, 4, &good, 0); }), "nj=0");
    CHECK(throws_invalid([&] { (void)m28::EjPlan::make(4, false, 2304, 4, &good, 9); }), "nj=9");

    // Alignment, capacity, rows, ldy, overlap
    { auto j = good; j.w = w8.p + 4; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "w align 16"); }
    { auto j = good; j.p = pe.p + 1; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "p align 16"); }
    { auto j = good; j.y = y.p + 1; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "y align 16"); }
    { auto j = good; j.w_bytes -= 1; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "w_bytes small"); }
    { auto j = good; j.p_bytes -= 2; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "p_bytes small"); }
    { auto j = good; j.y_bytes = 32 * 4 * 4; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "y_bytes small"); }
    { auto j = good; j.rows = 24; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "Q8 rows mod 16"); }
    { auto j = good; j.ldy = 28; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "ldy < rows"); }
    { auto j = good; j.ldy = 34; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &j, 1); }), "ldy mod 4"); }
    { // Q6C 64-byte alignment required
        m28::JobSpec jq = good; jq.kind = xd::EK_Q6; jq.w = w6c.p + 16; jq.w_bytes = w6c.n - 16;
        CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, true, 2304, 5, &jq, 1); }), "Q6C 64B align");
    }
    { // Overlapping outputs rejected
        m28::JobSpec js[2] = {good, good};
        CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, js, 2); }), "overlapping outputs");
    }
    { // Tail validation
        m28::TailSpec ts{cv.p, cv.n, si.p, si.n, so.p, so.n, stok.p, stok.n, res.p, res.n, fo.p, fo.n, 32 * 3, 0.4472f};
#ifdef INK_NO_FMA
        CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &ts); }), "tail refused in NO_FMA");
#else
        auto pt = m28::EjPlan::make(8, false, 2304, 5, &good, 1, &ts);
        CHECK(pt.has_tail(), "valid MR=8 EjTail plan");
        { auto t = ts; t.sc = -1e31f; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail sc < -1e30f"); }
        { auto t = ts; t.sc = NAN; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail sc NaN"); }
        { auto t = ts; t.fo = y.p; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail fo overlaps y"); }
        { auto t = ts; t.so = y.p; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail so overlaps y"); }
        { auto t = ts; t.so = res.p; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail so overlaps res"); }
        { auto t = ts; t.so = fo.p; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail so overlaps fo"); }
        { auto t = ts; t.so = stok.p; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail so overlaps stok"); }
        { auto t = ts; t.so = cv.p; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail so overlaps cv"); }
        { // Partial overlap between so and si must be rejected; exact in-place so == si is allowed!
            ABuf<float> st_big(32 * 3 + 16);
            auto t = ts;
            t.si = st_big.p; t.si_floats = 32 * 3;
            t.so = st_big.p + 3; t.so_floats = 32 * 3;
            CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail so partially overlaps si");
            t.so = st_big.p; t.so_floats = 32 * 3;
            auto p_inplace = m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t);
            CHECK(p_inplace.has_tail(), "tail exact in-place so == si allowed");
        }
        { // Huge sst where stok_need fits size_t but stok_need * sizeof(float) overflows!
            auto t = ts;
            t.sst = (SIZE_MAX / 4u) / 3u + 100u;
            t.stok_floats = SIZE_MAX;
            CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail stok byte-size overflow");
        }
        { auto t = ts; t.sst = 16; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail sst < 3*rows"); }
        { auto t = ts; t.so_floats = 10; CHECK(throws_invalid([&] { (void)m28::EjPlan::make(8, false, 2304, 5, &good, 1, &t); }), "tail so small"); }
        CHECK(throws_invalid([&] { m28::launch_ej<8, m28::STRM_2, true, m28::PA_STEP, false, false>(Q, pt); }), "launch_ej HAS_TAIL mismatch");
#endif
    }
    ++checked_configs;
}

// 2. Compare XDGroupEJFast across all (MR, STRM, PAR_RED, PA_MODE, HAS_Q6C) vs incumbent XDGroupEJ / XQ6C
template <int MR, int STRM, bool PAR_RED, int PA_MODE, bool HAS_Q6C>
void check_ej_arm(int cols, int M, int mst, const std::vector<const Mat *> &mats, const std::vector<int> &slots,
                  const std::vector<int> &ldys, const std::vector<ABuf<uint16_t>> &pes,
                  const std::vector<std::vector<uint32_t>> &ref_words, const char *tag) {
    constexpr size_t GUARD = 32;
    const size_t nj = mats.size();
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t poison = pass ? 0x7fc0cafeu : 0x7fc0beefu;
        std::vector<ABuf<float>> ybufs(nj);
        std::vector<m28::JobSpec> js(nj);
        for (size_t k = 0; k < nj; ++k) {
            const size_t yn = (size_t)(mst - 1) * ldys[k] + mats[k]->rows;
            ybufs[k].alloc(yn + 2 * GUARD);
            for (size_t i = 0; i < ybufs[k].n; ++i) ybufs[k].p[i] = bf(poison);
            const ABuf<uint8_t> &wb = (HAS_Q6C && mats[k]->kind == xd::EK_Q6) ? mats[k]->w_c : mats[k]->w_e;
            js[k] = m28::JobSpec{wb.p, wb.n, mats[k]->kind, mats[k]->rows,
                                 pes[slots[k]].p, pes[slots[k]].n * 2,
                                 ybufs[k].p + GUARD, yn * 4, ldys[k]};
        }
        auto plan = m28::EjPlan::make(MR, HAS_Q6C, cols, mst, js.data(), (int)nj);
        if constexpr (STRM == m28::STRM_1 && PAR_RED && PA_MODE == m28::PA_STEP)
            m28::launch_ej_fast<MR, HAS_Q6C, false>(Q, plan);
        else
            m28::launch_ej<MR, STRM, PAR_RED, PA_MODE, HAS_Q6C, false>(Q, plan);

        long bad = 0;
        for (size_t k = 0; k < nj; ++k) {
            const size_t yn = (size_t)(mst - 1) * ldys[k] + mats[k]->rows;
            for (size_t i = 0; i < ybufs[k].n; ++i) {
                const uint32_t got = fb(ybufs[k].p[i]);
                const bool inside = (i >= GUARD && i < GUARD + yn);
                const size_t o = i - GUARD;
                const bool written = inside && (o % (size_t)ldys[k]) < (size_t)mats[k]->rows && (o / (size_t)ldys[k]) < (size_t)mst;
                if (written) {
                    if (got != ref_words[k][o]) ++bad;
                    ++checked_words;
                    if (pass == 0) dig_u32(got);
                } else {
                    if (got != poison) ++bad;
                }
            }
        }
        CHECK(bad == 0, "%s (cols=%d M=%d MR=%d mst=%d STRM=%d PAR=%d PA=%d Q6C=%d pass=%d): %ld diffs",
              tag, cols, M, MR, mst, STRM, (int)PAR_RED, PA_MODE, (int)HAS_Q6C, pass, bad);
        ++checked_configs;
    }
}

void test_ej_matrix(int cols, int M, int mst, std::mt19937 &rng, bool witness) {
    const int MR = mp_of(M);
    // Mixed 5-job launch: Q8E (32 rows), BFE (24 rows -> half block!), Q6 (32 rows), BFE (8 rows -> single half block!), Q8E (16 rows)
    Mat m0, m1, m2, m3, m4;
    gen_q8(m0, 32, cols, rng);
    gen_bf(m1, 24, cols, rng);
    gen_q6(m2, 32, cols, rng);
    gen_bf(m3, 8, cols, rng);
    gen_q8(m4, 16, cols, rng);
    std::vector<const Mat *> mats = {&m0, &m1, &m2, &m3, &m4};
    std::vector<int> slots = {0, 1, 2, 0, 1};
    std::vector<int> ldys = {32, 28, 48, 12, 16}; // include padded strides (% 4)

    // Generate 3 distinct input slots + poison padded PE rows t >= M!
    std::vector<ABuf<uint16_t>> pes(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int s = 0; s < 3; ++s) {
        ABuf<float> x((size_t)M * cols);
        for (size_t i = 0; i < x.n; ++i) x.p[i] = nd(rng) * ((rng() % 32 == 0) ? 16.0f : 1.0f);
        if (witness) {
            x.p[0] = -0.0f;
            x.p[1] = std::ldexp(1.0f, -140);
            if (M > 1) x.p[(size_t)(M - 1) * cols + 7] = -std::ldexp(1.0f, -135);
        }
        pes[s].alloc((size_t)3 * cols * MR);
        auto run_sp = [&]<int MP>() { xd::splite<MP>(Q, x.p, cols, M, cols, pes[s].p); };
        if (MR == 2) run_sp.template operator()<2>();
        else if (MR == 4) run_sp.template operator()<4>();
        else run_sp.template operator()<8>();

        // Poison padded rows t in [M, MR) with NaN/Inf/garbage to prove zero leakage!
        const size_t ps = (size_t)cols * MR;
        for (int p = 0; p < 3; ++p)
            for (int t = M; t < MR; ++t)
                for (int k = 0; k < cols; ++k) {
                    const int g = k / 256, j = (k % 256) / 32, st = (k % 32) / 16, e = k % 16;
                    const size_t o = ((((size_t)g * 8 + j) * 2 + st) * MR + t) * 16 + e;
                    pes[s].p[p * ps + o] = (uint16_t)((k & 1) ? 0x7fc1u : 0xff80u);
                }
    }

    // Incumbent reference via xd::dgroupej<MR>
    std::vector<ABuf<float>> ref_y(mats.size());
    std::vector<std::vector<uint32_t>> ref_words(mats.size());
    xd::EJobs jb{};
    for (size_t k = 0; k < mats.size(); ++k) {
        const size_t yn = (size_t)(mst - 1) * ldys[k] + mats[k]->rows;
        ref_y[k].alloc(yn);
        for (size_t i = 0; i < yn; ++i) ref_y[k].p[i] = bf(0x7fbadbadu);
        xd::ejob_add(jb, mats[k]->w_e.p, mats[k]->rows, pes[slots[k]].p, ref_y[k].p, ldys[k], mats[k]->kind);
    }
    auto run_ref = [&]<int MP>() { xd::dgroupej<MP>(Q, jb, cols, mst); };
    if (MR == 2) run_ref.template operator()<2>();
    else if (MR == 4) run_ref.template operator()<4>();
    else run_ref.template operator()<8>();

    for (size_t k = 0; k < mats.size(); ++k) {
        ref_words[k].resize(ref_y[k].n);
        for (size_t i = 0; i < ref_y[k].n; ++i) ref_words[k][i] = fb(ref_y[k].p[i]);
    }

    // Also cross-check incumbent q6c::dgroupej_c against xd::dgroupej
    {
        std::vector<ABuf<float>> q6c_y(mats.size());
        std::vector<q6c::JobSpec> qjs(mats.size());
        for (size_t k = 0; k < mats.size(); ++k) {
            const size_t yn = (size_t)(mst - 1) * ldys[k] + mats[k]->rows;
            q6c_y[k].alloc(yn);
            const ABuf<uint8_t> &wb = (mats[k]->kind == xd::EK_Q6) ? mats[k]->w_c : mats[k]->w_e;
            qjs[k] = q6c::JobSpec{wb.p, wb.n, mats[k]->kind, mats[k]->rows, pes[slots[k]].p, pes[slots[k]].n * 2, q6c_y[k].p, yn * 4, ldys[k]};
        }
        auto qp = q6c::Plan::make(q6c::V_Q6C, MR, false, cols, mst, qjs.data(), (int)qjs.size());
        auto run_q = [&]<int MP>() { q6c::dgroupej_c<MP, 128, false, false, q6c::V_Q6C>(Q, qp); };
        if (MR == 2) run_q.template operator()<2>();
        else if (MR == 4) run_q.template operator()<4>();
        else run_q.template operator()<8>();
        long qdiff = 0;
        for (size_t k = 0; k < mats.size(); ++k)
            for (int t = 0; t < mst; ++t)
                for (int r = 0; r < mats[k]->rows; ++r)
                    qdiff += fb(q6c_y[k].p[(size_t)t * ldys[k] + r]) != ref_words[k][(size_t)t * ldys[k] + r];
        CHECK(qdiff == 0, "incumbent q6c vs dgroupej mismatch: %ld", qdiff);
    }

    // Sweep all prototype configurations!
    auto sweep_mr = [&]<int MP>() {
        // Non-Q6C (Q8E + BFE + Q6E)
        check_ej_arm<MP, m28::STRM_1,   true,  m28::PA_STEP, false>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ");
        check_ej_arm<MP, m28::STRM_2,   true,  m28::PA_STEP, false>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ");
        check_ej_arm<MP, m28::STRM_1PF, true,  m28::PA_STEP, false>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ");
        check_ej_arm<MP, m28::STRM_2,   true,  m28::PA_BLK,  false>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ");
        check_ej_arm<MP, m28::STRM_2,   false, m28::PA_STEP, false>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ");
        // Q6C (Q8E + BFE + Q6C)
        check_ej_arm<MP, m28::STRM_1,   true,  m28::PA_STEP, true>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ_Q6C");
        check_ej_arm<MP, m28::STRM_2,   true,  m28::PA_STEP, true>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ_Q6C");
        check_ej_arm<MP, m28::STRM_1PF, true,  m28::PA_STEP, true>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ_Q6C");
        check_ej_arm<MP, m28::STRM_2,   true,  m28::PA_BLK,  true>(cols, M, mst, mats, slots, ldys, pes, ref_words, "EJ_Q6C");
    };
    if (MR == 2) sweep_mr.template operator()<2>();
    else if (MR == 4) sweep_mr.template operator()<4>();
    else sweep_mr.template operator()<8>();
}

// 3. Test XWoQ8Fast (with & without EjTail) + XDGroupEJFast(HAS_TAIL) for ALL M=2..8 (including MR=8 with EjTail!)
void test_wo_tail(int M, int mst, bool with_res, bool with_stok, std::mt19937 &rng) {
    constexpr int cols = xd::WO_COLS, rows = 48, ldy = 64;
    constexpr size_t GUARD = 32;
    const int MR = mp_of(M);

    Mat w;
    gen_q8(w, rows, cols, rng);
    ABuf<float> x((size_t)M * cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.n; ++i) x.p[i] = nd(rng);
    ABuf<uint16_t> pe((size_t)3 * cols * MR);
    auto run_sp = [&]<int MP>() { xd::splite<MP>(Q, x.p, cols, M, cols, pe.p); };
    if (MR == 2) run_sp.template operator()<2>();
    else if (MR == 4) run_sp.template operator()<4>();
    else run_sp.template operator()<8>();

    // Reference matmul via incumbent xd::dgroupej<MR> (no tail)
    const size_t yn = (size_t)(mst - 1) * ldy + rows;
    ABuf<float> ob_ref(yn);
    {
        xd::EJobs jb{};
        xd::ejob_add(jb, w.w_e.p, rows, pe.p, ob_ref.p, ldy, xd::EK_Q8);
        auto go = [&]<int MP>() { xd::dgroupej<MP>(Q, jb, cols, mst); };
        if (MR == 2) go.template operator()<2>();
        else if (MR == 4) go.template operator()<4>();
        else go.template operator()<8>();
    }

    // Check XWoQ8Fast (no tail) across all STRM / PAR_RED / PA_MODE
    auto check_wo_notail = [&]<int MP, int STRM, bool PAR_RED, int PA_MODE>() {
        const uint32_t poison = 0x7fc0a5a5u;
        ABuf<float> y(yn + 2 * GUARD);
        for (size_t i = 0; i < y.n; ++i) y.p[i] = bf(poison);
        auto wp = m28::WoPlan::make(MP, rows, mst, ldy, w.w_e.p, w.w_e.n, pe.p, pe.n * 2, y.p + GUARD, yn * 4);
        if constexpr (STRM == m28::STRM_1 && PAR_RED && PA_MODE == m28::PA_STEP)
            m28::launch_wo_fast<MP, false>(Q, wp);
        else
            m28::launch_wo<MP, STRM, PAR_RED, PA_MODE, false>(Q, wp);
        long bad = 0;
        for (size_t i = 0; i < y.n; ++i) {
            const uint32_t got = fb(y.p[i]);
            const bool inside = (i >= GUARD && i < GUARD + yn);
            const size_t o = i - GUARD;
            const bool wr = inside && (o % ldy) < (size_t)rows && (o / ldy) < (size_t)mst;
            if (wr) { bad += (got != fb(ob_ref.p[o])); ++checked_words; dig_u32(got); }
            else bad += (got != poison);
        }
        CHECK(bad == 0, "XWoQ8Fast no-tail M=%d MR=%d mst=%d STRM=%d PAR=%d PA=%d: %ld diffs", M, MP, mst, STRM, (int)PAR_RED, PA_MODE, bad);
        ++checked_configs;
    };
    auto sweep_wo = [&]<int MP>() {
        check_wo_notail.template operator()<MP, m28::STRM_1,   true,  m28::PA_STEP>();
        check_wo_notail.template operator()<MP, m28::STRM_2,   true,  m28::PA_STEP>();
        check_wo_notail.template operator()<MP, m28::STRM_1PF, true,  m28::PA_STEP>();
        check_wo_notail.template operator()<MP, m28::STRM_2,   true,  m28::PA_BLK>();
        check_wo_notail.template operator()<MP, m28::STRM_2,   false, m28::PA_STEP>();
    };
    if (MR == 2) sweep_wo.template operator()<2>();
    else if (MR == 4) sweep_wo.template operator()<4>();
    else sweep_wo.template operator()<8>();

#ifndef INK_NO_FMA
    // Check XWoQ8Fast<TAIL=true> & XDGroupEJFast<HAS_TAIL=true> for MR=2, 4, AND 8!
    // Use an independent RNG so non-tail RNG stream & cross-build FMA==INK_NO_FMA digest stay identical!
    std::mt19937 trng(202611300u + (uint32_t)M * 17u + (uint32_t)with_res * 3u + (uint32_t)with_stok);
    ABuf<float> cv(rows * 4), si(rows * 3), res(yn);
    for (size_t i = 0; i < cv.n; ++i) cv.p[i] = nd(trng) * 0.5f;
    for (size_t i = 0; i < si.n; ++i) si.p[i] = nd(trng);
    for (size_t i = 0; i < res.n; ++i) res.p[i] = nd(trng);
    // Witness channels (subnormal taps, signed zero, cancelling states)
    cv.p[0] = std::ldexp(1.0f, -140); si.p[0] = std::ldexp(1.0f, 120);
    cv.p[4] = -0.0f; si.p[3] = -0.0f; res.p[1] = -0.0f;

    const float sc = 1.0f / std::sqrt(5.0f);
    const size_t sst = (size_t)rows * 3 + 7;
    const size_t stok_n = (mst > 1) ? ((size_t)(mst - 2) * sst + (size_t)rows * 3) : (size_t)rows * 3;
    ABuf<float> y_ref(yn), fo_ref(yn), so_ref(rows * 3), stok_ref(stok_n);
    std::memset(y_ref.p, 0, yn * 4); std::memset(fo_ref.p, 0, yn * 4);
    std::memset(so_ref.p, 0, so_ref.n * 4); std::memset(stok_ref.p, 0, stok_ref.n * 4);

    // Compute reference via ref_attn_tail (and for MR=2,4 also verify against incumbent XDGroupEJ::tail!)
    ref_attn_tail(ob_ref.p, si.p, so_ref.p, cv.p, sc, y_ref.p, with_res ? res.p : nullptr,
                  with_res ? fo_ref.p : nullptr, rows, ldy, mst, with_stok ? stok_ref.p : nullptr, sst);
    if (MR == 2 || MR == 4) {
        ABuf<float> y_inc(yn), fo_inc(yn), so_inc(rows * 3), stok_inc(stok_n);
        std::memset(stok_inc.p, 0, stok_inc.n * 4);
        xd::EJobs jb{};
        xd::ejob_add(jb, w.w_e.p, rows, pe.p, y_inc.p, ldy, xd::EK_Q8);
        xd::EjTail itl{cv.p, si.p, so_inc.p, with_stok ? stok_inc.p : nullptr,
                       with_res ? res.p : nullptr, with_res ? fo_inc.p : nullptr, sst, sc};
        if (MR == 2) xd::dgroupej<2>(Q, jb, cols, mst, itl);
        else xd::dgroupej<4>(Q, jb, cols, mst, itl);
        long idiff = 0;
        for (int t = 0; t < mst; ++t)
            for (int r = 0; r < rows; ++r) {
                idiff += fb(y_inc.p[(size_t)t * ldy + r]) != fb(y_ref.p[(size_t)t * ldy + r]);
                if (with_res) idiff += fb(fo_inc.p[(size_t)t * ldy + r]) != fb(fo_ref.p[(size_t)t * ldy + r]);
            }
        for (size_t i = 0; i < so_ref.n; ++i) idiff += fb(so_inc.p[i]) != fb(so_ref.p[i]);
        CHECK(idiff == 0, "incumbent XDGroupEJ::tail vs ref_attn_tail mismatch: %ld", idiff);
    }

    auto check_tail = [&]<int MP, int STRM, bool PAR_RED, bool USE_WO>() {
        const uint32_t poison = 0x7fc05a5au;
        ABuf<float> y(yn + 2 * GUARD), fo(yn + 2 * GUARD), so(rows * 3 + 2 * GUARD), stok(stok_n + 2 * GUARD);
        for (size_t i = 0; i < y.n; ++i) y.p[i] = bf(poison);
        for (size_t i = 0; i < fo.n; ++i) fo.p[i] = bf(poison);
        for (size_t i = 0; i < so.n; ++i) so.p[i] = bf(poison);
        for (size_t i = 0; i < stok.n; ++i) stok.p[i] = bf(poison);

        m28::TailSpec ts{};
        ts.cv = cv.p; ts.cv_floats = cv.n;
        ts.si = si.p; ts.si_floats = si.n;
        ts.so = so.p + GUARD; ts.so_floats = (size_t)rows * 3;
        if (with_stok) { ts.stok = stok.p + GUARD; ts.stok_floats = stok_n; ts.sst = sst; }
        if (with_res) { ts.res = res.p; ts.res_floats = yn; ts.fo = fo.p + GUARD; ts.fo_floats = yn; }
        ts.sc = sc;

        if constexpr (USE_WO) {
            auto wp = m28::WoPlan::make(MP, rows, mst, ldy, w.w_e.p, w.w_e.n, pe.p, pe.n * 2, y.p + GUARD, yn * 4, &ts);
            if constexpr (STRM == m28::STRM_1 && PAR_RED)
                m28::launch_wo_fast<MP, true>(Q, wp);
            else
                m28::launch_wo<MP, STRM, PAR_RED, m28::PA_STEP, true>(Q, wp);
        } else {
            m28::JobSpec js{w.w_e.p, w.w_e.n, xd::EK_Q8, rows, pe.p, pe.n * 2, y.p + GUARD, yn * 4, ldy};
            auto ep = m28::EjPlan::make(MP, false, cols, mst, &js, 1, &ts);
            m28::launch_ej<MP, STRM, PAR_RED, m28::PA_STEP, false, true>(Q, ep);
        }

        long bad = 0;
        for (size_t i = 0; i < y.n; ++i) {
            const bool inside = (i >= GUARD && i < GUARD + yn);
            const size_t o = i - GUARD;
            const bool wr = inside && (o % ldy) < (size_t)rows && (o / ldy) < (size_t)mst;
            bad += wr ? (fb(y.p[i]) != fb(y_ref.p[o])) : (fb(y.p[i]) != poison);
            if (wr) ++checked_words;
        }
        if (with_res) {
            for (size_t i = 0; i < fo.n; ++i) {
                const bool inside = (i >= GUARD && i < GUARD + yn);
                const size_t o = i - GUARD;
                const bool wr = inside && (o % ldy) < (size_t)rows && (o / ldy) < (size_t)mst;
                bad += wr ? (fb(fo.p[i]) != fb(fo_ref.p[o])) : (fb(fo.p[i]) != poison);
                if (wr) ++checked_words;
            }
        }
        for (size_t i = 0; i < so.n; ++i) {
            const bool wr = (i >= GUARD && i < GUARD + (size_t)rows * 3);
            bad += wr ? (fb(so.p[i]) != fb(so_ref.p[i - GUARD])) : (fb(so.p[i]) != poison);
            if (wr) ++checked_words;
        }
        if (with_stok) {
            for (int t = 0; t < mst - 1; ++t)
                for (int i = 0; i < rows * 3; ++i) {
                    const size_t o = (size_t)t * sst + (size_t)i;
                    bad += (fb(stok.p[GUARD + o]) != fb(stok_ref.p[o]));
                    ++checked_words;
                }
            for (size_t i = 0; i < GUARD; ++i) {
                bad += (fb(stok.p[i]) != poison) + (fb(stok.p[GUARD + stok_n + i]) != poison);
            }
        }
        CHECK(bad == 0, "%s tail M=%d MR=%d mst=%d res=%d stok=%d STRM=%d PAR=%d: %ld diffs",
              USE_WO ? "XWoQ8Fast" : "XDGroupEJFast", M, MP, mst, (int)with_res, (int)with_stok, STRM, (int)PAR_RED, bad);
        ++checked_configs;
    };

    auto sweep_tail = [&]<int MP>() {
        check_tail.template operator()<MP, m28::STRM_1,   true,  true>();
        check_tail.template operator()<MP, m28::STRM_2,   true,  true>();
        check_tail.template operator()<MP, m28::STRM_1PF, true,  true>();
        check_tail.template operator()<MP, m28::STRM_2,   false, true>();
        check_tail.template operator()<MP, m28::STRM_2,   true,  false>();
    };
    if (MR == 2) sweep_tail.template operator()<2>();
    else if (MR == 4) sweep_tail.template operator()<4>();
    else sweep_tail.template operator()<8>();
#else
    (void)with_res; (void)with_stok;
#endif
}

} // namespace

int main() {
    std::mt19937 rng(20261130);
    test_plan_validation();

    // Multi-job EJ + Q6C tests across edge ng (ng=1, ng=2 < mst!) and real ng (ng=9 E=2304, ng=12 WO_COLS=3072)
    for (int cols : {256, 512, 2304, 3072}) {
        for (int M : {2, 3, 4, 5, 6, 7, 8}) {
            test_ej_matrix(cols, M, M, rng, (cols == 2304));
        }
        // Partial mst = 1 on MR=8 & MR=4
        test_ej_matrix(cols, 5, 1, rng, false);
        test_ej_matrix(cols, 3, 2, rng, false);
    }

    // XWoQ8Fast + EjTail tests across all M=2..8 (including MR=8 with EjTail!)
    for (int M : {2, 3, 4, 5, 6, 7, 8}) {
        test_wo_tail(M, M, true, true, rng);
        test_wo_tail(M, M, false, false, rng);
        if (M == 5 || M == 8) test_wo_tail(M, M, true, false, rng);
    }

    std::printf("[test_xdgej_m28] mode=%s configs=%lld words=%lld digest=0x%016llx fails=%d\n",
                BUILD_MODE, checked_configs, checked_words, (unsigned long long)digest, fails);
    return fails ? 1 : 0;
}
