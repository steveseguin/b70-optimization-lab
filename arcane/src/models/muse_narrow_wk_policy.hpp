#pragma once
// Host-only policy helpers for Muse narrow Q8_0_P WK13/26 dispatch (Wave-2AS / Issue #733).
// Zero SYCL headers, zero environment reads, zero mutable state.

namespace muse::q8p {

// Narrow Q8_0_P matrices (wk / wk+wv, width <= 512) with K > 4096: 26 superblocks split over
// 13 (2 per thread, SLM 13 KiB) or 26 (1 per thread, SLM 26 KiB) threads per 16-column tile
// with AHEAD=true prefetch. Balanced/Speed only (Lossless never runs q8p int8).
inline constexpr bool narrow_wk_shape(int width, int K, int M, int narrow_wk) noexcept {
    return (narrow_wk == 13 || narrow_wk == 26) && M >= 1 && M <= 16 && width > 0 && width <= 512 && (width % 16) == 0 &&
           K > 4096 && (K % 256) == 0 && ((K / 256) % narrow_wk) == 0;
}

// Issue #733: gate narrow Q8 WK13/26 strictly to single-rank (tp == 1) until TP safety and
// multi-rank WG<=8 constraints are separately qualified. Multi-rank (tp > 1) and invalid
// values fail closed to 0 (legacy int8_rows path).
inline constexpr int effective_narrow_wk(int tp, int configured_wk) noexcept {
    return (tp == 1 && (configured_wk == 13 || configured_wk == 26)) ? configured_wk : 0;
}

// Full graph-level admission predicate mirroring MuseGlimmerGraph::kq_int8 + try_int8.
inline constexpr bool narrow_wk_admitted(int tp, int configured_wk, bool is_lossless, bool kq_int8_on,
                                         bool is_q8p, bool gate_up, bool p32, int force_ks,
                                         int width, int K, int M, int q8p_min_m, int max_k) noexcept {
    if (is_lossless || !kq_int8_on || !is_q8p || gate_up || p32 || force_ks != 0) return false;
    if (M < q8p_min_m || K > max_k) return false;
    const int eff = effective_narrow_wk(tp, configured_wk);
    return narrow_wk_shape(width, K, M, eff);
}

} // namespace muse::q8p
