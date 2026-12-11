// tp2_combine_all8.hpp: Mega-Win #57A — Barrier-free, SLM-free All-8-Slot TP Local Combine kernels
// (Flat + Segmented NS in {1, 2, 3, 5}) for n_ff-split TP=2 / TP=4 MoE decode.
//
// Problem solved:
//   Incumbent TP2LocalCombineFlatK / TP2LocalCombineSegK<NS> (src/tp2_moe.hpp:2448-2594) serially scans and
//   compacts the 8 slots on lane 0 into 100 B SLM + work-group barrier before any thread can start combining.
//   On n_ff-split TP=2/4 (e_lo == 0 && e_hi == 128), every rank owns all 128 experts, so serial SLM compaction
//   and the work-group barrier are pure overhead.
//
// Design (0 B private memory, 0 B spill, 128 GRFs, 0 B SLM, 0 barriers):
//   - Three micro-variants selectable via tp2c8::Arm for Card-0 ABBA evaluation:
//       * SG_BCAST      : scalar 1 ch/WI; lanes 0..7 load all 8 slots' metadata in parallel (1 coalesced wave),
//                         broadcast via sycl::select_from_group across compile-time unrolled K=0..7.
//       * UNIFORM       : scalar 1 ch/WI; direct uniform loads per compile-time unrolled K=0..7 (zero shuffles).
//       * SG_BCAST_VEC4 : 4 ch/WI via 16B sycl::vec<float, 4> loads/stores (requires E % 4 == 0 and 16B-aligned
//                         y_src/y_out), subgroup-parallel slot load + select_from_group.
//   - ZERO C-arrays inside kernels: named scalar/vec4 register packs (SegPack<NS> / SegPack4<NS>) + compile-time
//     std::integer_sequence unrolling guarantee 0 B private memory and 0 B spill.
//   - 100% 0-ULP bit-exact to TP2LocalCombineFlatK and TP2LocalCombineSegK<NS> in BOTH FMA and -DINK_NO_FMA:
//       * Exact ascending segment sum starting from +0.0f: `v = 0.0f; for g=0..NS-1: v = v + seg[g];`
//       * Optional escale multiply (`if (has_es) v = v * es_k;`), then slot weight (`v = v * wt_k;`)
//       * Exact ascending slot sum k=0..7 with first-valid init `acc = any ? (acc + v) : v;` (preserves -0.0f!)
//       * Full defensive validation of sloc (loc < 0, tl >= tiles, r >= mmax) and ids (e < 0 || e >= 128),
//         handling invalid entries and duplicate/repeated experts identically to incumbent kernels.
//
// Define INK_TP2C8_HOST_ONLY before including to use Plan validation and the pure-host reference without SYCL.
#pragma once

#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifndef INK_TP2C8_HOST_ONLY
#include "gemv.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

namespace ink::tp2c8 {

inline constexpr int SG_SIZE = 16;
inline constexpr int NU_SLOTS = 8;
inline constexpr int NE_EXPERTS = 128;
inline constexpr int M_MIN = 1;
inline constexpr int M_MAX = 8;
inline constexpr int E_MIN = 16;
inline constexpr int E_MAX = 16384;
inline constexpr int WG_COMB_1 = 32;
inline constexpr int WG_COMB_M = 64;
inline constexpr int NUM_ARMS = 3;

enum class Arm : int {
    SG_BCAST = 0,      // scalar 1 ch/WI, parallel subgroup load (lanes 0..7) + select_from_group
    UNIFORM = 1,       // scalar 1 ch/WI, direct uniform loads per compile-time K=0..7
    SG_BCAST_VEC4 = 2, // 4 ch/WI (vec<float, 4>), parallel subgroup load + select_from_group
};

inline constexpr bool arm_valid(Arm a) noexcept {
    const int v = static_cast<int>(a);
    return v >= 0 && v < NUM_ARMS;
}

inline constexpr const char *arm_name(Arm a) noexcept {
    switch (a) {
    case Arm::SG_BCAST: return "SG_BCAST";
    case Arm::UNIFORM: return "UNIFORM";
    case Arm::SG_BCAST_VEC4: return "SG_BCAST_VEC4";
    }
    return "UNKNOWN";
}

inline constexpr bool nseg_supported(int ns) noexcept {
    return ns == 1 || ns == 2 || ns == 3 || ns == 5;
}

inline constexpr bool wg_c_valid(int wg) noexcept {
    return wg == 16 || wg == 32 || wg == 64 || wg == 128;
}

namespace detail {

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(msg);
}

inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

inline bool no_addr_wrap(const void *p, size_t bytes) noexcept {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    return bytes <= std::numeric_limits<uintptr_t>::max() - lo;
}

inline bool spans_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) noexcept {
    if (a_bytes == 0u || b_bytes == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return (a0 < b1) && (b0 < a1);
}

template <int N, class F, int... Is>
inline void unroll_impl(F &&f, std::integer_sequence<int, Is...>) {
    (f.template operator()<Is>(), ...);
}

template <int N, class F>
inline void unroll(F &&f) {
    unroll_impl<N>(std::forward<F>(f), std::make_integer_sequence<int, N>{});
}

// Named scalar segment pack (NS <= 5) — zero C-arrays so LLVM/IGC never allocates private stack.
template <int NS>
struct SegPack {
    static_assert(NS >= 1 && NS <= 5, "SegPack: NS must be in [1, 5]");
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;

    template <int G>
    float &at() noexcept {
        static_assert(G >= 0 && G < NS);
        if constexpr (G == 0) return s0;
        else if constexpr (G == 1) return s1;
        else if constexpr (G == 2) return s2;
        else if constexpr (G == 3) return s3;
        else return s4;
    }

    template <int G>
    float get() const noexcept {
        static_assert(G >= 0 && G < NS);
        if constexpr (G == 0) return s0;
        else if constexpr (G == 1) return s1;
        else if constexpr (G == 2) return s2;
        else if constexpr (G == 3) return s3;
        else return s4;
    }
};

#ifndef INK_TP2C8_HOST_ONLY
template <int NS>
struct SegPack4 {
    static_assert(NS >= 1 && NS <= 5, "SegPack4: NS must be in [1, 5]");
    sycl::vec<float, 4> s0{0.0f}, s1{0.0f}, s2{0.0f}, s3{0.0f}, s4{0.0f};

    template <int G>
    sycl::vec<float, 4> &at() noexcept {
        static_assert(G >= 0 && G < NS);
        if constexpr (G == 0) return s0;
        else if constexpr (G == 1) return s1;
        else if constexpr (G == 2) return s2;
        else if constexpr (G == 3) return s3;
        else return s4;
    }

    template <int G>
    const sycl::vec<float, 4> &get() const noexcept {
        static_assert(G >= 0 && G < NS);
        if constexpr (G == 0) return s0;
        else if constexpr (G == 1) return s1;
        else if constexpr (G == 2) return s2;
        else if constexpr (G == 3) return s3;
        else return s4;
    }
};
#endif

} // namespace detail

// ---- Immutable Fail-Closed Plan --------------------------------------------------------------------------------

struct Spec {
    bool segmented = false;
    const float *y_src = nullptr;   // flat: [ntok * 8][E]; seg: [tiles * nseg][mmax][E]
    size_t y_src_cap = 0;           // capacity in floats
    const int32_t *sloc = nullptr;  // flat: optional [ntok * 8] (nullptr => all 8 active); seg: required [ntok * 8]
    size_t sloc_cap = 0;            // capacity in int32_t
    const int32_t *ids = nullptr;   // [ntok * 8] global expert IDs
    size_t ids_cap = 0;
    const float *wts = nullptr;     // [ntok * 8] routing weights
    size_t wts_cap = 0;
    const float *escale = nullptr;  // optional [128] expert down_s scales (nullptr if none)
    size_t escale_cap = 0;
    float *y_out = nullptr;         // [ntok][E] combined output
    size_t y_out_cap = 0;
    int ntok = 0;                   // tokens in [1, 8]
    int E = 0;                      // channels in [16, 16384]
    int tiles = 0;                  // segmented only: > 0
    int nseg = 0;                   // segmented only: in {1, 2, 3, 5}
    int mmax = 0;                   // segmented only: in [1, 16]
    int wg_c = 0;                   // work-group size along E (0 = default: 32 if ntok==1 else 64; else 16/32/64/128)
};

class Plan {
  public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan(Plan &&) = default;
    Plan &operator=(const Plan &) = delete;
    Plan &operator=(Plan &&) = delete;

    static Plan make(const Spec &s, Arm arm = Arm::SG_BCAST) {
        using namespace detail;
        require(arm_valid(arm), "tp2c8::Plan: invalid Arm");
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "tp2c8::Plan: ntok must be in [1, 8]");
        require(s.E >= E_MIN && s.E <= E_MAX, "tp2c8::Plan: E must be in [16, 16384]");

        const bool vec4 = (arm == Arm::SG_BCAST_VEC4);
        if (vec4) require((s.E % 4) == 0, "tp2c8::Plan: SG_BCAST_VEC4 requires E % 4 == 0");

        const int wg_c = (s.wg_c == 0) ? ((s.ntok == 1) ? WG_COMB_1 : WG_COMB_M) : s.wg_c;
        require(wg_c_valid(wg_c), "tp2c8::Plan: wg_c must be 0 or in {16, 32, 64, 128}");

        const size_t y_align = vec4 ? 16u : alignof(float);
        require(s.y_src != nullptr && aligned_ok(s.y_src, y_align), "tp2c8::Plan: y_src null or misaligned");
        require(s.ids != nullptr && aligned_ok(s.ids, alignof(int32_t)), "tp2c8::Plan: ids null or misaligned");
        require(s.wts != nullptr && aligned_ok(s.wts, alignof(float)), "tp2c8::Plan: wts null or misaligned");
        require(s.y_out != nullptr && aligned_ok(s.y_out, y_align), "tp2c8::Plan: y_out null or misaligned");

        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU_SLOTS);
        require(s.ids_cap >= K, "tp2c8::Plan: ids_cap < ntok * 8");
        require(s.wts_cap >= K, "tp2c8::Plan: wts_cap < ntok * 8");

        if (s.segmented) {
            require(nseg_supported(s.nseg), "tp2c8::Plan: segmented nseg must be in {1, 2, 3, 5}");
            require(s.tiles > 0 && s.tiles <= INT_MAX / s.nseg, "tp2c8::Plan: invalid tiles");
            require(s.mmax >= 1 && s.mmax <= 16, "tp2c8::Plan: mmax must be in [1, 16]");
            require(s.sloc != nullptr && aligned_ok(s.sloc, alignof(int32_t)), "tp2c8::Plan: segmented sloc null or misaligned");
            require(s.sloc_cap >= K, "tp2c8::Plan: sloc_cap < ntok * 8");
        } else if (s.sloc != nullptr) {
            require(aligned_ok(s.sloc, alignof(int32_t)), "tp2c8::Plan: flat sloc misaligned");
            require(s.sloc_cap >= K, "tp2c8::Plan: sloc_cap < ntok * 8");
        }

        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, alignof(float)), "tp2c8::Plan: escale misaligned");
            require(s.escale_cap >= static_cast<size_t>(NE_EXPERTS), "tp2c8::Plan: escale_cap < 128");
        }

        size_t y_src_need = 0u;
        if (s.segmented) {
            size_t t1 = 0u, t2 = 0u;
            require(mul_ok(static_cast<size_t>(s.tiles), static_cast<size_t>(s.nseg), t1) &&
                        mul_ok(t1, static_cast<size_t>(s.mmax), t2) &&
                        mul_ok(t2, static_cast<size_t>(s.E), y_src_need),
                    "tp2c8::Plan: segmented y_src size overflow");
        } else {
            require(mul_ok(K, static_cast<size_t>(s.E), y_src_need), "tp2c8::Plan: flat y_src size overflow");
        }
        require(s.y_src_cap >= y_src_need, "tp2c8::Plan: y_src_cap too small");

        size_t y_out_need = 0u;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), y_out_need), "tp2c8::Plan: y_out size overflow");
        require(s.y_out_cap >= y_out_need, "tp2c8::Plan: y_out_cap too small");

        size_t y_src_cap_b = 0u, y_src_need_b = 0u, y_out_cap_b = 0u, y_out_need_b = 0u;
        size_t ids_cap_b = 0u, wts_cap_b = 0u, sloc_cap_b = 0u, es_cap_b = 0u;
        require(mul_ok(s.y_src_cap, sizeof(float), y_src_cap_b) &&
                    mul_ok(y_src_need, sizeof(float), y_src_need_b) &&
                    mul_ok(s.y_out_cap, sizeof(float), y_out_cap_b) &&
                    mul_ok(y_out_need, sizeof(float), y_out_need_b) &&
                    mul_ok(s.ids_cap, sizeof(int32_t), ids_cap_b) &&
                    mul_ok(s.wts_cap, sizeof(float), wts_cap_b) &&
                    mul_ok(s.sloc ? s.sloc_cap : 0u, sizeof(int32_t), sloc_cap_b) &&
                    mul_ok(s.escale ? s.escale_cap : 0u, sizeof(float), es_cap_b),
                "tp2c8::Plan: byte capacity overflow");

        require(no_addr_wrap(s.y_src, y_src_cap_b), "tp2c8::Plan: y_src address wrap");
        require(no_addr_wrap(s.y_out, y_out_cap_b), "tp2c8::Plan: y_out address wrap");
        require(no_addr_wrap(s.ids, ids_cap_b), "tp2c8::Plan: ids address wrap");
        require(no_addr_wrap(s.wts, wts_cap_b), "tp2c8::Plan: wts address wrap");
        if (s.sloc) require(no_addr_wrap(s.sloc, sloc_cap_b), "tp2c8::Plan: sloc address wrap");
        if (s.escale) require(no_addr_wrap(s.escale, es_cap_b), "tp2c8::Plan: escale address wrap");

        // Strict non-overlap between output y_out and all input spans
        require(!spans_overlap(s.y_out, y_out_need_b, s.y_src, y_src_need_b), "tp2c8::Plan: y_out overlaps y_src");
        require(!spans_overlap(s.y_out, y_out_need_b, s.ids, K * sizeof(int32_t)), "tp2c8::Plan: y_out overlaps ids");
        require(!spans_overlap(s.y_out, y_out_need_b, s.wts, K * sizeof(float)), "tp2c8::Plan: y_out overlaps wts");
        if (s.sloc) require(!spans_overlap(s.y_out, y_out_need_b, s.sloc, K * sizeof(int32_t)), "tp2c8::Plan: y_out overlaps sloc");
        if (s.escale) require(!spans_overlap(s.y_out, y_out_need_b, s.escale, static_cast<size_t>(NE_EXPERTS) * sizeof(float)),
                              "tp2c8::Plan: y_out overlaps escale");

        const size_t work_c = vec4 ? static_cast<size_t>(s.E / 4) : static_cast<size_t>(s.E);
        const size_t nwg_c = (work_c + static_cast<size_t>(wg_c) - 1u) / static_cast<size_t>(wg_c);
        size_t global_c = 0u;
        require(mul_ok(nwg_c, static_cast<size_t>(wg_c), global_c) && global_c <= static_cast<size_t>(INT_MAX),
                "tp2c8::Plan: launch grid overflow");

        Spec norm = s;
        norm.wg_c = wg_c;
        return Plan(norm, arm, global_c);
    }

    const Spec &spec() const noexcept { return s_; }
    Arm arm() const noexcept { return arm_; }
    int wg_c() const noexcept { return s_.wg_c; }
    size_t global_c() const noexcept { return global_c_; }

  private:
    Plan(const Spec &s, Arm arm, size_t global_c) noexcept : s_(s), arm_(arm), global_c_(global_c) {}
    Spec s_;
    Arm arm_;
    size_t global_c_;
};

static_assert(!std::is_default_constructible_v<Plan>, "Plan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<Plan>, "Plan must be immutable");
static_assert(!std::is_move_assignable_v<Plan>, "Plan must be immutable");

// ---- Pure-Host 0-ULP Reference (exact mirror of TP2LocalCombineFlatK & TP2LocalCombineSegK<NS>) ----------------

namespace host_ref {

inline void eval(const Plan &p) noexcept {
    const Spec &s = p.spec();
    const bool has_es = (s.escale != nullptr);
    const size_t E = static_cast<size_t>(s.E);

    for (int t = 0; t < s.ntok; ++t) {
        if (!s.segmented) {
            for (size_t c = 0; c < E; ++c) {
                float acc = 0.0f;
                bool any = false;
                for (int k = 0; k < NU_SLOTS; ++k) {
                    const int slot = t * NU_SLOTS + k;
                    if (s.sloc && s.sloc[slot] < 0) continue;
                    const int e = s.ids[slot];
                    if (e < 0 || e >= NE_EXPERTS) continue;
                    float v = s.y_src[static_cast<size_t>(slot) * E + c];
                    if (has_es) v = v * s.escale[e];
                    v = v * s.wts[slot];
                    acc = any ? (acc + v) : v;
                    any = true;
                }
                s.y_out[static_cast<size_t>(t) * E + c] = acc;
            }
        } else {
            const size_t mmax = static_cast<size_t>(s.mmax);
            const size_t nseg = static_cast<size_t>(s.nseg);
            for (size_t c = 0; c < E; ++c) {
                float acc = 0.0f;
                bool any = false;
                for (int k = 0; k < NU_SLOTS; ++k) {
                    const int slot = t * NU_SLOTS + k;
                    const int loc = s.sloc[slot];
                    if (loc < 0) continue;
                    const int tl = loc >> 4;
                    const int r = loc & 15;
                    if (tl < 0 || tl >= s.tiles || r >= s.mmax) continue;
                    const int e = s.ids[slot];
                    if (e < 0 || e >= NE_EXPERTS) continue;
                    float v = 0.0f;
                    for (size_t g = 0; g < nseg; ++g) {
                        v = v + s.y_src[((static_cast<size_t>(tl) * nseg + g) * mmax + static_cast<size_t>(r)) * E + c];
                    }
                    if (has_es) v = v * s.escale[e];
                    v = v * s.wts[slot];
                    acc = any ? (acc + v) : v;
                    any = true;
                }
                s.y_out[static_cast<size_t>(t) * E + c] = acc;
            }
        }
    }
}

} // namespace host_ref

// ---- Device Kernels (0 B private, 0 B spill, 128 GRFs, 0 B SLM, 0 barriers) ------------------------------------

#ifndef INK_TP2C8_HOST_ONLY

// Flat All-8-Slot Local Combine Kernel (0 SLM, 0 barriers, 0 B private, 0 B spill)
template <Arm A>
struct TP2CombineAll8FlatK {
    const float *y_src;
    const int32_t *sloc; // optional (nullptr => all 8 slots active as long as 0 <= ids[s] < 128)
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    int ntok;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_global_id(0));
        if (t >= ntok) return;
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t E_sz = static_cast<size_t>(E);
        const bool has_es = (escale != nullptr);

        const float *ys = ink::gptr(y_src);
        const int32_t *sl = sloc ? ink::gptr(sloc) : nullptr;
        const int32_t *id = ink::gptr(ids);
        const float *wt = ink::gptr(wts);
        const float *es = has_es ? ink::gptr(escale) : nullptr;
        float *yo = ink::gptr(y_out);

        if constexpr (A == Arm::UNIFORM) {
            const int c = static_cast<int>(it.get_global_id(1));
            if (c >= E) return;
            const size_t c_sz = static_cast<size_t>(c);
            float acc = 0.0f;
            bool any = false;
            detail::unroll<NU_SLOTS>([&]<int K>() {
                const int slot = t * NU_SLOTS + K;
                const bool sl_ok = (!sl) || (sl[slot] >= 0);
                const int e = sl_ok ? id[slot] : -1;
                if (e >= 0 && e < NE_EXPERTS) {
                    float v = ys[static_cast<size_t>(slot) * E_sz + c_sz];
                    if (has_es) v = v * es[e];
                    v = v * wt[slot];
                    acc = any ? (acc + v) : v;
                    any = true;
                }
            });
            yo[static_cast<size_t>(t) * E_sz + c_sz] = acc;
        } else {
            // Parallel subgroup metadata load on lanes 0..7 (1 coalesced wave) + select_from_group across all 16 lanes.
            int32_t valid_l = 0;
            float es_l = 1.0f;
            float wt_l = 0.0f;
            if (lane < NU_SLOTS) {
                const int slot = t * NU_SLOTS + lane;
                const bool sl_ok = (!sl) || (sl[slot] >= 0);
                const int e = sl_ok ? id[slot] : -1;
                if (e >= 0 && e < NE_EXPERTS) {
                    valid_l = 1;
                    es_l = has_es ? es[e] : 1.0f;
                    wt_l = wt[slot];
                }
            }

            if constexpr (A == Arm::SG_BCAST) {
                const int c = static_cast<int>(it.get_global_id(1));
                const bool in_b = (c < E);
                const size_t c_sz = static_cast<size_t>(c);
                float acc = 0.0f;
                bool any = false;
                detail::unroll<NU_SLOTS>([&]<int K>() {
                    const int32_t vk = sycl::select_from_group(sg, valid_l, static_cast<uint32_t>(K));
                    const float esk = has_es ? sycl::select_from_group(sg, es_l, static_cast<uint32_t>(K)) : 1.0f;
                    const float wtk = sycl::select_from_group(sg, wt_l, static_cast<uint32_t>(K));
                    if (in_b && vk != 0) {
                        const int slot = t * NU_SLOTS + K;
                        float v = ys[static_cast<size_t>(slot) * E_sz + c_sz];
                        if (has_es) v = v * esk;
                        v = v * wtk;
                        acc = any ? (acc + v) : v;
                        any = true;
                    }
                });
                if (in_b) yo[static_cast<size_t>(t) * E_sz + c_sz] = acc;
            } else {
                // Arm::SG_BCAST_VEC4 (4 channels per WI via 16B aligned vec<float, 4>)
                const int c0 = static_cast<int>(it.get_global_id(1)) * 4;
                const bool in_b = (c0 < E);
                const size_t c0_sz = static_cast<size_t>(c0);
                sycl::vec<float, 4> acc{0.0f, 0.0f, 0.0f, 0.0f};
                bool any = false;
                detail::unroll<NU_SLOTS>([&]<int K>() {
                    const int32_t vk = sycl::select_from_group(sg, valid_l, static_cast<uint32_t>(K));
                    const float esk = has_es ? sycl::select_from_group(sg, es_l, static_cast<uint32_t>(K)) : 1.0f;
                    const float wtk = sycl::select_from_group(sg, wt_l, static_cast<uint32_t>(K));
                    if (in_b && vk != 0) {
                        const int slot = t * NU_SLOTS + K;
                        sycl::vec<float, 4> v = *reinterpret_cast<const sycl::vec<float, 4> *>(
                            ys + static_cast<size_t>(slot) * E_sz + c0_sz);
                        if (has_es) {
                            v[0] = v[0] * esk; v[1] = v[1] * esk; v[2] = v[2] * esk; v[3] = v[3] * esk;
                        }
                        v[0] = v[0] * wtk; v[1] = v[1] * wtk; v[2] = v[2] * wtk; v[3] = v[3] * wtk;
                        if (any) {
                            acc[0] = acc[0] + v[0]; acc[1] = acc[1] + v[1];
                            acc[2] = acc[2] + v[2]; acc[3] = acc[3] + v[3];
                        } else {
                            acc = v;
                            any = true;
                        }
                    }
                });
                if (in_b) {
                    *reinterpret_cast<sycl::vec<float, 4> *>(yo + static_cast<size_t>(t) * E_sz + c0_sz) = acc;
                }
            }
        }
    }
};

// Segmented All-8-Slot Local Combine Kernel for NS in {1, 2, 3, 5} (0 SLM, 0 barriers, 0 B private, 0 B spill)
template <int NS, Arm A>
struct TP2CombineAll8SegK {
    static_assert(nseg_supported(NS), "TP2CombineAll8SegK: NS must be in {1, 2, 3, 5}");
    const float *y_src;
    const int32_t *sloc;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    int ntok;
    int E;
    int tiles;
    int mmax;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG_SIZE)]] void operator()(sycl::nd_item<2> it) const {
        const int t = static_cast<int>(it.get_global_id(0));
        if (t >= ntok) return;
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t E_sz = static_cast<size_t>(E);
        const size_t mmax_sz = static_cast<size_t>(mmax);
        const bool has_es = (escale != nullptr);

        const float *ys = ink::gptr(y_src);
        const int32_t *sl = ink::gptr(sloc);
        const int32_t *id = ink::gptr(ids);
        const float *wt = ink::gptr(wts);
        const float *es = has_es ? ink::gptr(escale) : nullptr;
        float *yo = ink::gptr(y_out);

        if constexpr (A == Arm::UNIFORM) {
            const int c = static_cast<int>(it.get_global_id(1));
            if (c >= E) return;
            const size_t c_sz = static_cast<size_t>(c);
            float acc = 0.0f;
            bool any = false;
            detail::unroll<NU_SLOTS>([&]<int K>() {
                const int slot = t * NU_SLOTS + K;
                const int loc = sl[slot];
                const int tl = loc >> 4;
                const int r = loc & 15;
                const bool loc_ok = (loc >= 0) && (tl >= 0) && (tl < tiles) && (r < mmax);
                const int e = loc_ok ? id[slot] : -1;
                if (e >= 0 && e < NE_EXPERTS) {
                    detail::SegPack<NS> sp{};
                    const size_t base = (static_cast<size_t>(tl) * static_cast<size_t>(NS) * mmax_sz +
                                         static_cast<size_t>(r)) * E_sz + c_sz;
                    const size_t seg_stride = mmax_sz * E_sz;
                    detail::unroll<NS>([&]<int G>() {
                        sp.template at<G>() = ys[base + static_cast<size_t>(G) * seg_stride];
                    });
                    float v = 0.0f;
                    detail::unroll<NS>([&]<int G>() { v = v + sp.template get<G>(); });
                    if (has_es) v = v * es[e];
                    v = v * wt[slot];
                    acc = any ? (acc + v) : v;
                    any = true;
                }
            });
            yo[static_cast<size_t>(t) * E_sz + c_sz] = acc;
        } else {
            // Parallel subgroup metadata load on lanes 0..7; invalid entries encode loc_l = -1.
            int32_t loc_l = -1;
            float es_l = 1.0f;
            float wt_l = 0.0f;
            if (lane < NU_SLOTS) {
                const int slot = t * NU_SLOTS + lane;
                const int loc = sl[slot];
                const int tl = loc >> 4;
                const int r = loc & 15;
                if (loc >= 0 && tl >= 0 && tl < tiles && r < mmax) {
                    const int e = id[slot];
                    if (e >= 0 && e < NE_EXPERTS) {
                        loc_l = loc;
                        es_l = has_es ? es[e] : 1.0f;
                        wt_l = wt[slot];
                    }
                }
            }

            if constexpr (A == Arm::SG_BCAST) {
                const int c = static_cast<int>(it.get_global_id(1));
                const bool in_b = (c < E);
                const size_t c_sz = static_cast<size_t>(c);
                const size_t seg_stride = mmax_sz * E_sz;
                float acc = 0.0f;
                bool any = false;
                detail::unroll<NU_SLOTS>([&]<int K>() {
                    const int32_t lock = sycl::select_from_group(sg, loc_l, static_cast<uint32_t>(K));
                    const float esk = has_es ? sycl::select_from_group(sg, es_l, static_cast<uint32_t>(K)) : 1.0f;
                    const float wtk = sycl::select_from_group(sg, wt_l, static_cast<uint32_t>(K));
                    if (in_b && lock >= 0) {
                        const int tl = lock >> 4;
                        const int r = lock & 15;
                        const size_t base = (static_cast<size_t>(tl) * static_cast<size_t>(NS) * mmax_sz +
                                             static_cast<size_t>(r)) * E_sz + c_sz;
                        detail::SegPack<NS> sp{};
                        detail::unroll<NS>([&]<int G>() {
                            sp.template at<G>() = ys[base + static_cast<size_t>(G) * seg_stride];
                        });
                        float v = 0.0f;
                        detail::unroll<NS>([&]<int G>() { v = v + sp.template get<G>(); });
                        if (has_es) v = v * esk;
                        v = v * wtk;
                        acc = any ? (acc + v) : v;
                        any = true;
                    }
                });
                if (in_b) yo[static_cast<size_t>(t) * E_sz + c_sz] = acc;
            } else {
                // Arm::SG_BCAST_VEC4 (4 channels per WI via 16B aligned vec<float, 4>)
                const int c0 = static_cast<int>(it.get_global_id(1)) * 4;
                const bool in_b = (c0 < E);
                const size_t c0_sz = static_cast<size_t>(c0);
                const size_t seg_stride = mmax_sz * E_sz;
                sycl::vec<float, 4> acc{0.0f, 0.0f, 0.0f, 0.0f};
                bool any = false;
                detail::unroll<NU_SLOTS>([&]<int K>() {
                    const int32_t lock = sycl::select_from_group(sg, loc_l, static_cast<uint32_t>(K));
                    const float esk = has_es ? sycl::select_from_group(sg, es_l, static_cast<uint32_t>(K)) : 1.0f;
                    const float wtk = sycl::select_from_group(sg, wt_l, static_cast<uint32_t>(K));
                    if (in_b && lock >= 0) {
                        const int tl = lock >> 4;
                        const int r = lock & 15;
                        const size_t base = (static_cast<size_t>(tl) * static_cast<size_t>(NS) * mmax_sz +
                                             static_cast<size_t>(r)) * E_sz + c0_sz;
                        detail::SegPack4<NS> sp{};
                        detail::unroll<NS>([&]<int G>() {
                            sp.template at<G>() = *reinterpret_cast<const sycl::vec<float, 4> *>(
                                ys + base + static_cast<size_t>(G) * seg_stride);
                        });
                        sycl::vec<float, 4> v{0.0f, 0.0f, 0.0f, 0.0f};
                        detail::unroll<NS>([&]<int G>() {
                            const auto &sgv = sp.template get<G>();
                            v[0] = v[0] + sgv[0]; v[1] = v[1] + sgv[1];
                            v[2] = v[2] + sgv[2]; v[3] = v[3] + sgv[3];
                        });
                        if (has_es) {
                            v[0] = v[0] * esk; v[1] = v[1] * esk; v[2] = v[2] * esk; v[3] = v[3] * esk;
                        }
                        v[0] = v[0] * wtk; v[1] = v[1] * wtk; v[2] = v[2] * wtk; v[3] = v[3] * wtk;
                        if (any) {
                            acc[0] = acc[0] + v[0]; acc[1] = acc[1] + v[1];
                            acc[2] = acc[2] + v[2]; acc[3] = acc[3] + v[3];
                        } else {
                            acc = v;
                            any = true;
                        }
                    }
                });
                if (in_b) {
                    *reinterpret_cast<sycl::vec<float, 4> *>(yo + static_cast<size_t>(t) * E_sz + c0_sz) = acc;
                }
            }
        }
    }
};

namespace detail {

template <Arm A>
inline sycl::event launch_arm(sycl::queue &q, const Plan &p, const sycl::event *dep) {
    const Spec &s = p.spec();
    const sycl::nd_range<2> nr(sycl::range<2>(static_cast<size_t>(s.ntok), p.global_c()),
                               sycl::range<2>(1u, static_cast<size_t>(p.wg_c())));
    auto go_seg = [&]<int NS>() {
        return q.submit([&](sycl::handler &h) {
            if (dep) h.depends_on(*dep);
            h.parallel_for(nr, TP2CombineAll8SegK<NS, A>{s.y_src, s.sloc, s.ids, s.wts, s.escale,
                                                        s.y_out, s.ntok, s.E, s.tiles, s.mmax});
        });
    };
    if (s.segmented) {
        switch (s.nseg) {
        case 1: return go_seg.template operator()<1>();
        case 2: return go_seg.template operator()<2>();
        case 3: return go_seg.template operator()<3>();
        case 5: return go_seg.template operator()<5>();
        default: throw std::invalid_argument("tp2c8::launch: unsupported nseg");
        }
    }
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2CombineAll8FlatK<A>{s.y_src, s.sloc, s.ids, s.wts, s.escale,
                                                 s.y_out, s.ntok, s.E});
    });
}

} // namespace detail

template <class = void>
inline sycl::event launch(sycl::queue &q, const Plan &p, const sycl::event *dep = nullptr) {
    switch (p.arm()) {
    case Arm::SG_BCAST: return detail::launch_arm<Arm::SG_BCAST>(q, p, dep);
    case Arm::UNIFORM: return detail::launch_arm<Arm::UNIFORM>(q, p, dep);
    case Arm::SG_BCAST_VEC4: return detail::launch_arm<Arm::SG_BCAST_VEC4>(q, p, dep);
    }
    throw std::invalid_argument("tp2c8::launch: invalid Arm");
}

#endif // INK_TP2C8_HOST_ONLY

} // namespace ink::tp2c8
