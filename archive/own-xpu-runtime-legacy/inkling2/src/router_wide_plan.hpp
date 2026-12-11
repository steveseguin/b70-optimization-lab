#pragma once
// router_wide_plan.hpp: SYCL-free dispatch predicates and tuning helpers for single-pass certified K_F32H router GEMV
// at widths M = 5..8 (Inkling-2-Mini on Intel Arc Pro B70).
//
// In src/engine.hpp, mm(l.gate_inp, fx, rlog, an, ntok) defaults to tune_m(K_F32H) = Tune{1, 4, false, 4, true},
// which splits M = 5, 6, 7 into two launches (4 + 1, 4 + 2, 4 + 3) and launches M = 8 as nb = 2 blocks of 4, reading
// the 589,824 B certified K_F32H router matrix ([2304, 128]) twice instead of once. src/gemv2.hpp gemv_v() already
// instantiates GemvMR<pl::F32H, 1, MB, true/false> for MB = 1..8, so dispatching a single pass at mr = an (M = 5..8)
// adds zero new SYCL kernels, zero extra VRAM, and preserves exact per-(row, vector) IEEE accumulation order.
//
// Zero macros (#define) and zero SYCL dependencies: safe to include from pure host tests and device translation units.

#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ink::rwp {

constexpr int KIND_F32H = 15;       // matches ink::K_F32H in src/gemv2.hpp
constexpr int ROUTER_ROWS = 128;    // Inkling-2-Mini expert count
constexpr int ROUTER_COLS = 2304;   // Inkling-2-Mini embedding dimension
constexpr int CHUNK_COLS = 32;      // elements per GemvMR chunk
constexpr int SG_SIZE = 16;         // sub-group lanes (ink::SG)
constexpr int MIN_WIDE_M = 5;       // smallest width where mr = 4 splits or doubles weight reads
constexpr int MAX_WIDE_M = 8;       // largest MB instantiated by GemvMR in src/gemv2.hpp
constexpr int DEFAULT_SGW = 4;      // default sub-groups per work-group
constexpr int MAX_SGW = 8;          // largest validated sgw in {1, 2, 4, 8}
constexpr int MAX_SAFE_ROWS = INT_MAX - 16; // guards nsg + sgw - 1 against signed int overflow in gemv2.hpp
constexpr int INCUMBENT_MR = 4;     // incumbent tune_m(K_F32H).mr

struct Tune {
    int R = 1;
    int sgw = DEFAULT_SGW;
    bool pre = false;
    int mr = 0;
    bool il = true;

    constexpr bool operator==(const Tune &) const = default;

    template <class GemvTune>
    constexpr GemvTune to() const noexcept {
        return GemvTune{R, sgw, pre, mr, il};
    }

    template <class GemvTune>
        requires(!std::is_same_v<GemvTune, Tune> && requires(GemvTune t) {
            { t.R } -> std::convertible_to<int>;
            { t.sgw } -> std::convertible_to<int>;
            { t.pre } -> std::convertible_to<bool>;
            { t.mr } -> std::convertible_to<int>;
            { t.il } -> std::convertible_to<bool>;
        })
    constexpr operator GemvTune() const noexcept {
        return GemvTune{R, sgw, pre, mr, il};
    }
};

constexpr bool sgw_valid(int sgw) noexcept {
    return sgw == 1 || sgw == 2 || sgw == 4 || sgw == 8;
}

// Generic single-pass certified K_F32H GEMV predicate over GemvMR<pl::F32H, 1, an, il>.
constexpr bool can_single_pass(int kind, int rows, int cols, int an, int min_m = MIN_WIDE_M,
                               int max_m = MAX_WIDE_M) noexcept {
    return kind == KIND_F32H && rows > 0 && rows <= MAX_SAFE_ROWS && cols > 0 && (cols % CHUNK_COLS) == 0 &&
           min_m >= 1 && an >= min_m && an <= max_m && an <= MAX_WIDE_M;
}

// Inkling-2-Mini router specialization: K_F32H [2304, 128] at widths M = 5..max_m (clamped to <= 8).
constexpr bool router_wide_ok(int kind, int rows, int cols, int an, int max_m = MAX_WIDE_M) noexcept {
    return rows == ROUTER_ROWS && cols == ROUTER_COLS &&
           can_single_pass(kind, rows, cols, an, MIN_WIDE_M, max_m);
}

// Validated single-pass Tune{1, sgw, false, an, il} for GemvMR<pl::F32H, 1, an, il>.
inline Tune router_wide_tune(int an, int sgw = DEFAULT_SGW, bool il = true) {
    if (an < 1 || an > MAX_WIDE_M) {
        throw std::invalid_argument("router_wide_tune: an must be in 1..8");
    }
    if (!sgw_valid(sgw)) {
        throw std::invalid_argument("router_wide_tune: sgw must be in {1, 2, 4, 8}");
    }
    return Tune{1, sgw, false, an, il};
}

// Incumbent mm() launch count and full-matrix weight-pass count for an in 1..8 with mr = 4.
constexpr int launch_count_incumbent(int an) noexcept {
    if (an <= 0) return 0;
    const int nfull = (an / INCUMBENT_MR) * INCUMBENT_MR;
    const int rem = an - nfull;
    return (nfull > 0 ? 1 : 0) + (rem > 0 ? 1 : 0);
}

constexpr int weight_passes_incumbent(int an) noexcept {
    if (an <= 0) return 0;
    return (an + INCUMBENT_MR - 1) / INCUMBENT_MR;
}

constexpr int launch_count_wide(int an) noexcept {
    return (an >= 1 && an <= MAX_WIDE_M) ? 1 : 0;
}

constexpr size_t router_f32h_bytes(int rows = ROUTER_ROWS, int cols = ROUTER_COLS) noexcept {
    return (rows > 0 && cols > 0) ? static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2u : 0u;
}

} // namespace ink::rwp
