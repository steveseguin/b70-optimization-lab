#pragma once
// Wave-8B/8C verify-mode batch-invariance guard.
//
// A speculative verify pass runs M_ver = 1 + n_draft rows (M <= 8) through the
// target trunk. Its greedy output must be bit-identical to M_ver serial M=1
// decode steps, so every M-threshold that only *selects* a kernel family
// (XMX vs SIMD GEMV, fused vs unfused, row-chunk width) must pick what M=1
// would have picked. Kernels still launch with the real M rows.
//
//   b70::VerifyScope vs;                       // inside the verify section of one rank
//   const int Md = b70::dispatch_m(M);           // 1 while the scope is live, else M
//   chunk = b70::verify_chunk_cap(chunk, vmax);  // <= min(B70_VERIFY_CHUNK, vmax) rows
//
// The flag is thread-local on purpose: at TP>1 every rank runs on its own
// thread, drafting and DC-GDN replay must never see it, and ranks enter and
// leave their verify sections at different times. Capability limits (inline
// token arrays, SLM sizes) keep using the real M.
//
// verify_chunk_cap(chunk, vmax): launchers that split M rows into internal
// chunks use a chunk of at most min(B70_VERIFY_CHUNK, vmax) rows in verify
// mode. `vmax` is the widest chunk for which the kernel family the launcher
// runs for this shape is per-row identical to the family its M=1 path runs
// (same K-split, same per-row reduction order, same lane-to-K mapping, so the
// same bits). Launchers pass vmax = 1 for every family where that has not
// been shown from the kernel source; those chunks run the very M=1 template
// serial decode runs, exact by construction.
//
// Wave-8C: B70_VERIFY_CHUNK=1..8, default 8 (one weight pass for the whole
// DFlash-2 verify block wherever the launcher proves vmax >= M_ver). Setting
// B70_VERIFY_CHUNK=1 restores the Wave-8B one-row behaviour everywhere; it is
// the A/B control for `b70_engine --verify-census` (spec test V4).
//
// verify_wide_grf(): the M_CONST = 5..8 instantiations that only verify mode
// reaches carry 8 rows of accumulators/activations. They compile in the large
// register file (B70_VERIFY_WIDE_GRF, default 256) so they keep 0 B spill;
// the M <= 4 instantiations keep their existing 128-GRF codegen byte-for-byte.
// A 256-GRF kernel may use at most 32 threads per work-group on Xe2, so every
// launcher that reaches a wide instantiation keeps WG_TH <= 32.

#include <atomic>
#include <cstdlib>

#ifndef B70_VERIFY_WIDE_GRF
#define B70_VERIFY_WIDE_GRF 256
#endif
static_assert(B70_VERIFY_WIDE_GRF == 128 || B70_VERIFY_WIDE_GRF == 256,
              "B70_VERIFY_WIDE_GRF must be 128 or 256");

namespace b70 {
namespace detail {
inline bool& verify_mode_flag() noexcept {
    static thread_local bool flag = false;
    return flag;
}
} // namespace detail

// Widest verify block (1 anchor + up to 7 DFlash-2 drafts).
inline constexpr int kVerifyChunkMax = 8;

inline bool verify_mode_on() noexcept { return detail::verify_mode_flag(); }

// Row count used for kernel-family selection only.
inline int dispatch_m(int M) noexcept {
    return (detail::verify_mode_flag() && M > 1) ? 1 : M;
}

// Verify-mode row-chunk width: B70_VERIFY_CHUNK=1..8 (default 8). The
// launcher-specific `vmax` in verify_chunk_cap() further limits it.
inline std::atomic<int>& verify_chunk_width_storage() noexcept {
    static std::atomic<int> w{[] {
        const char* s = std::getenv("B70_VERIFY_CHUNK");
        const int v = (s && *s) ? std::atoi(s) : kVerifyChunkMax;
        return (v < 1) ? 1 : ((v > kVerifyChunkMax) ? kVerifyChunkMax : v);
    }()};
    return w;
}

inline int verify_chunk_width() noexcept {
    return verify_chunk_width_storage().load(std::memory_order_relaxed);
}

inline void set_verify_chunk_width(int v) noexcept {
    const int c = (v < 1) ? 1 : ((v > kVerifyChunkMax) ? kVerifyChunkMax : v);
    verify_chunk_width_storage().store(c, std::memory_order_relaxed);
}

// Internal row-chunk width cap for launchers that loop over row chunks.
// Outside verify mode `chunk` is returned unchanged.
inline int verify_chunk_cap(int chunk, int vmax) noexcept {
    if (!detail::verify_mode_flag()) return chunk;
    int w = verify_chunk_width();
    if (vmax < w) w = vmax;
    if (w < 1) w = 1;
    return (chunk > w) ? w : chunk;
}

// Legacy form: no launcher-specific limit beyond B70_VERIFY_CHUNK.
inline int verify_chunk_cap(int chunk) noexcept {
    return verify_chunk_cap(chunk, kVerifyChunkMax);
}

// GRF mode for an M_CONST instantiation: wide only above `narrow_max` rows.
constexpr int verify_wide_grf(int m_const, int narrow_max) noexcept {
    return (m_const > narrow_max) ? B70_VERIFY_WIDE_GRF : 128;
}

// RAII guard. Nests: the previous state is restored on destruction.
class VerifyScope {
public:
    explicit VerifyScope(bool enable = true) noexcept : prev_(detail::verify_mode_flag()) {
        detail::verify_mode_flag() = prev_ || enable;
    }
    ~VerifyScope() { detail::verify_mode_flag() = prev_; }
    VerifyScope(const VerifyScope&) = delete;
    VerifyScope& operator=(const VerifyScope&) = delete;
    VerifyScope(VerifyScope&&) = delete;
    VerifyScope& operator=(VerifyScope&&) = delete;

private:
    bool prev_;
};
} // namespace b70
