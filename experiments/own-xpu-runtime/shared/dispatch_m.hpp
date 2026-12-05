#pragma once
// Wave-8B verify-mode batch-invariance guard.
//
// A speculative verify pass runs M_ver = 1 + n_draft rows (M <= 8) through the
// target trunk. Its greedy output must be bit-identical to M_ver serial M=1
// decode steps, so every M-threshold that only *selects* a kernel family
// (XMX vs SIMD GEMV, fused vs unfused, row-chunk width) must pick what M=1
// would have picked. Kernels still launch with the real M rows.
//
//   b70::VerifyScope vs;              // inside the verify section of one rank
//   const int Md = b70::dispatch_m(M);  // 1 while the scope is live, else M
//   chunk = b70::verify_chunk_cap(chunk);  // <= 4 rows while the scope is live
//
// The flag is thread-local on purpose: at TP>1 every rank runs on its own
// thread, drafting and DC-GDN replay must never see it, and ranks enter and
// leave their verify sections at different times. Capability limits (inline
// token arrays, SLM sizes) keep using the real M.
//
// verify_chunk_cap(): launchers that split M rows into internal chunks use a
// chunk of at most B70_VERIFY_CHUNK rows in verify mode (default 1).
// Default 1 is exact by construction: each chunk runs the very M=1 template
// serial decode runs. Wider chunks are NOT assumed row-invariant: reading the
// kernels shows M_CONST==1 specialisations with a different accumulation order
// (GemvBf16EsimdKernel / QkvBf16EsimdKernel pair-accumulate per 128 K for one
// row only; the Q4_K/Q5_K gemv_mr M_BATCH==1 branch pre-sums X). Setting
// B70_VERIFY_CHUNK=2..4 is a speed experiment that must pass
// `b70_engine --verify-census` (spec test V4) on that backend first.

#include <cstdlib>

namespace b70 {
namespace detail {
inline bool& verify_mode_flag() noexcept {
    static thread_local bool flag = false;
    return flag;
}
} // namespace detail

inline bool verify_mode_on() noexcept { return detail::verify_mode_flag(); }

// Row count used for kernel-family selection only.
inline int dispatch_m(int M) noexcept {
    return (detail::verify_mode_flag() && M > 1) ? 1 : M;
}

// Verify-mode row-chunk width: B70_VERIFY_CHUNK=1..4 (default 1 = the exact
// M=1 kernel for every chunked launcher, serial-identical by construction).
inline int verify_chunk_width() noexcept {
    static const int w = [] {
        const char* s = std::getenv("B70_VERIFY_CHUNK");
        int v = (s && *s) ? std::atoi(s) : 1;
        return (v < 1) ? 1 : ((v > 4) ? 4 : v);
    }();
    return w;
}

// Internal row-chunk width cap for launchers that loop over row chunks.
inline int verify_chunk_cap(int chunk) noexcept {
    if (!detail::verify_mode_flag()) return chunk;
    const int w = verify_chunk_width();
    return (chunk > w) ? w : chunk;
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
