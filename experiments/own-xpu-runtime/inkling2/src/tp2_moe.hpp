#pragma once
// tp2_moe.hpp: Win #45 — Symmetric Lockstep 2xB70 TP=2 MoE + Column-Split Output Runtime (INK_TP2=<c0>,<c1>).
// Namespace: ink::tp2m
//
// STRICT HARDWARE SAFETY:
//   - ZERO GPU P2P / peer_access.
//   - ZERO pinned / USM-host memory (no sycl::malloc_host / usm::alloc::host).
//   - Ordinary pageable host buffers (std::vector<float>) + q.memcpy + q.wait_and_throw ONLY.
//   - 2-thread coordinator (Card1Worker) with abort-on-error TwoThreadBarrier so neither thread can ever deadlock.
//   - shared_ptr-backed latching sycl::async_handler on both TP=2 queues (wired into Device::check_async() inside #ifndef INK_WIDE_MULTI).
//
// OPT-IN NUMERICAL CONTRACT (INK_TP2=<c0>,<c1>):
//   - Default 1xB70 remains 100% bit-exact (0 ULP).
//   - Opt-in INK_TP2 splits experts [0,64) vs [64,128) with local weighted partial reduction + identical (card0 + card1)
//     add-reduce on both cards. This guarantees:
//       * 0-ULP batch invariance across M=1..8 (lossless speculative verification: check(M=2..8) == plain M=1 bits),
//       * 0-ULP lockstep identity between Card 0 and Card 1 across every layer and step,
//       * expected ~1e-7 associative FP32 rounding vs 1-card sequential 0..7 slot order (same class as baseline-v2/v6).
//
// Kernels (all sub_group_size<16>, targets 0 spills under grf_size<128>):
//   - TP2FilterGroupK      : 1-WG (128 threads) fused [e_lo, e_hi) expert filter + MoeGroups builder (sloc=-1 off-card)
//   - TP2LocalCombineFlatK : M=1..8 flat Y[K, E] local weighted combine (NVFP4 M=1 and XQ layers 20-23 M=1..8)
//   - TP2LocalCombineSegK  : M=2..8 segmented S local weighted combine (NVFP4 YSeg, exact combine_seg order)
//   - TP2AddReduceK        : elementwise y_out[i] = y_a[i] + y_b[i] (identical operand order on both cards!)
//   - TP2ConvTailK         : 4-tap depthwise post-FFN conv + residual + state save from pre-combined moe_sum
//                            (0 ULP bit-identical to fz::ffn_tail in BOTH FMA and -DINK_NO_FMA!)
//
// Host-only mode: define INK_TP2M_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are leaked by this header.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#ifndef INK_TP2M_HOST_ONLY
#include "device.hpp"
#include "xmx_moe.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::tp2m {

inline constexpr int SG_SIZE = 16;
inline constexpr int NE_EXPERTS = 128;
inline constexpr int NU_SLOTS = 8;
inline constexpr int CUT_DEFAULT = 64; // Card 0: [0, 64), Card 1: [64, 128)
inline constexpr int M_MIN = 1;
inline constexpr int M_MAX = 8;
inline constexpr int K_MAX = M_MAX * NU_SLOTS; // 64
inline constexpr int E_MIN = 16;
inline constexpr int E_MAX = 16384;
inline constexpr int NSEG_MAX = 16;
inline constexpr int CONV_W = 4;
inline constexpr int CONV_ST = 3;
inline constexpr int WG_COMBINE = 128;

// ---- shared scalar arithmetic helpers --------------------------------------------------------------------------

#ifdef INK_TP2M_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
#endif

// Exact tie-breaking greedy argmax merge between Card 0 [0, r1_off) and Card 1 [r1_off, vocab):
// Card 0's lower index wins ties (matches 1-card ops::argmax_rows2 bit-for-bit).
inline int32_t merge_argmax_pair(float v0, int32_t i0, float v1, int32_t i1, int32_t r1_off) noexcept {
    return (v1 > v0) ? (i1 + r1_off) : i0;
}

// Alternates double-buffered host staging slot per actual TP2 exchange (race-free even under mixed TP/replicated layers).
inline constexpr int next_exchange_slot(int &exch_idx) noexcept {
    return (exch_idx++) & 1;
}

// Strict parser for INK_TP2=<card0>,<card1> (no silent atoi -> 0).
// Returns false if env is nullptr or empty or "0"; throws std::invalid_argument on any malformed/invalid value.
inline bool parse_tp2_cards(const char *env, int n_gpus, int &c0, int &c1) {
    c0 = -1;
    c1 = -1;
    if (!env || env[0] == '\0') return false;
    if (std::strcmp(env, "0") == 0) return false;
    const char *comma = std::strchr(env, ',');
    if (!comma || comma == env || comma[1] == '\0' || std::strchr(comma + 1, ',') != nullptr) {
        throw std::invalid_argument(std::string("INK_TP2: expected '<card0>,<card1>', got '") + env + "'");
    }
    auto parse_one = [&](const char *beg, const char *end_exp) -> int {
        if (beg == end_exp) throw std::invalid_argument(std::string("INK_TP2: empty card id in '") + env + "'");
        for (const char *p = beg; p < end_exp; ++p) {
            if (*p < '0' || *p > '9')
                throw std::invalid_argument(std::string("INK_TP2: non-digit card id in '") + env + "'");
        }
        errno = 0;
        char *ep = nullptr;
        const long v = std::strtol(beg, &ep, 10);
        if (errno != 0 || ep != end_exp || v < 0 || v >= n_gpus) {
            throw std::invalid_argument(std::string("INK_TP2: card id out of range [0, ") +
                                        std::to_string(n_gpus - 1) + "] in '" + env + "'");
        }
        return static_cast<int>(v);
    };
    const int a = parse_one(env, comma);
    const int b = parse_one(comma + 1, env + std::strlen(env));
    if (a == b) {
        throw std::invalid_argument(std::string("INK_TP2: card0 and card1 must be distinct in '") + env + "'");
    }
    c0 = a;
    c1 = b;
    return true;
}

// ---- host-side 2-thread coordinator & abort-safe spin barrier (ordinary host memory ONLY) ----------------------

inline void spin_pause(uint32_t &spins) noexcept {
    if (spins < 1024u) {
        ++spins;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    } else {
        std::this_thread::yield();
    }
}

// Dedicated secondary abort exception thrown by TwoThreadBarrier::arrive() so Card1Worker::run_pair() always
// rethrows the originating root-cause exception rather than masking rank 1's failure with rank 0's PeerAbortedError.
struct PeerAbortedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Reusable 2-thread acquire/release spin-barrier with immediate abort-on-error (deadlock-impossible).
struct TwoThreadBarrier {
    std::atomic<uint64_t> phase{0};
    std::atomic<int> arrived{0};
    std::atomic<bool> aborted{false};

    void reset() noexcept {
        aborted.store(false, std::memory_order_relaxed);
        arrived.store(0, std::memory_order_relaxed);
        phase.store(0, std::memory_order_relaxed);
    }

    void abort() noexcept {
        aborted.store(true, std::memory_order_release);
    }

    bool wait() noexcept {
        const uint64_t cur = phase.load(std::memory_order_acquire);
        if (aborted.load(std::memory_order_acquire)) return false;
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == 1) {
            arrived.store(0, std::memory_order_relaxed);
            phase.store(cur + 1ull, std::memory_order_release);
            return !aborted.load(std::memory_order_acquire);
        }
        uint32_t spins = 0;
        while (phase.load(std::memory_order_acquire) == cur) {
            if (aborted.load(std::memory_order_acquire)) return false;
            spin_pause(spins);
        }
        return !aborted.load(std::memory_order_acquire);
    }

    void arrive(const char *msg = "tp2: peer aborted at barrier") {
        if (!wait()) throw PeerAbortedError(msg);
    }
};

// Persistent worker thread driving Card 1 concurrently with main thread (Card 0).
// Zero per-call heap allocations, RAII join on destruction, originating exception propagation from both threads.
struct Card1Worker {
    std::atomic<uint64_t> req_seq{0};
    std::atomic<uint64_t> done_seq{0};
    std::atomic<bool> stop{false};
    void (*thunk)(void *) = nullptr;
    void *ctx = nullptr;
    std::exception_ptr err;
    std::thread thr;

    static bool is_peer_abort(const std::exception_ptr &ep) noexcept {
        if (!ep) return false;
        try {
            std::rethrow_exception(ep);
        } catch (const PeerAbortedError &) {
            return true;
        } catch (...) {
            return false;
        }
    }

    Card1Worker() {
        thr = std::thread([this]() {
            uint64_t seen = 0;
            while (true) {
                uint32_t spins = 0;
                uint64_t cur = req_seq.load(std::memory_order_acquire);
                while (cur == seen) {
                    if (stop.load(std::memory_order_acquire)) return;
                    spin_pause(spins);
                    cur = req_seq.load(std::memory_order_acquire);
                }
                seen = cur;
                err = nullptr;
                try {
                    thunk(ctx);
                } catch (...) {
                    err = std::current_exception();
                }
                done_seq.store(seen, std::memory_order_release);
            }
        });
    }

    ~Card1Worker() {
        stop.store(true, std::memory_order_release);
        if (thr.joinable()) thr.join();
    }
    Card1Worker(const Card1Worker &) = delete;
    Card1Worker &operator=(const Card1Worker &) = delete;

    template <class F0, class F1>
    void run_pair(F0 &&f0, F1 &&f1) {
        using F1T = std::remove_reference_t<F1>;
        F1T &ref1 = f1;
        ctx = &ref1;
        thunk = [](void *p) { (*static_cast<F1T *>(p))(); };
        const uint64_t next = req_seq.load(std::memory_order_relaxed) + 1ull;
        req_seq.store(next, std::memory_order_release);

        std::exception_ptr e0;
        try {
            f0();
        } catch (...) {
            e0 = std::current_exception();
        }

        uint32_t spins = 0;
        while (done_seq.load(std::memory_order_acquire) != next) {
            spin_pause(spins);
        }
        std::exception_ptr e1 = err;
        err = nullptr;
        if (e0 && !is_peer_abort(e0)) std::rethrow_exception(e0);
        if (e1 && !is_peer_abort(e1)) std::rethrow_exception(e1);
        if (e0) std::rethrow_exception(e0);
        if (e1) std::rethrow_exception(e1);
    }
};

// Shared ordinary-pageable-host staging bridge owned by the driver (declared AFTER both Engines so ~Bridge joins
// Card1Worker BEFORE either Engine or Device destructs!).
struct Bridge {
    TwoThreadBarrier bar;
    std::vector<float> h_y[2][2];   // [rank][buf = (tp2_exch_idx++) & 1], pre-allocated to M_MAX * E (ordinary pageable RAM)
    std::vector<float> h_lg_peer;   // pre-allocated to M_MAX * half_vocab for sampled/host_logits stitch
    float h_amx_v[2][M_MAX]{};      // 64 B greedy argmax values
    int32_t h_amx_i[2][M_MAX]{};    // 64 B greedy argmax indices
    int32_t merged_ids[M_MAX]{};    // merged greedy tokens [0..nl-1]
    int cut = CUT_DEFAULT;
    int half_vocab = 0;
    Card1Worker worker;             // declared LAST so worker joins FIRST during destruction!

    Bridge() = default;
    void init(int E, int half_v, int expert_cut = CUT_DEFAULT) {
        if (E < E_MIN || E > E_MAX || (E % 16) != 0) throw std::invalid_argument("tp2m::Bridge: invalid E");
        if (half_v < 1) throw std::invalid_argument("tp2m::Bridge: invalid half_vocab");
        if (expert_cut < 1 || expert_cut >= NE_EXPERTS) throw std::invalid_argument("tp2m::Bridge: invalid expert_cut");
        cut = expert_cut;
        half_vocab = half_v;
        const size_t y_cap = static_cast<size_t>(M_MAX) * static_cast<size_t>(E);
        for (int r = 0; r < 2; ++r)
            for (int b = 0; b < 2; ++b)
                h_y[r][b].assign(y_cap, 0.0f);
        h_lg_peer.assign(static_cast<size_t>(M_MAX) * static_cast<size_t>(half_v), 0.0f);
        bar.reset();
    }

    void merge_greedy(int nl) noexcept {
        for (int t = 0; t < nl; ++t) {
            merged_ids[t] = merge_argmax_pair(h_amx_v[0][t], h_amx_i[0][t], h_amx_v[1][t], h_amx_i[1][t], half_vocab);
        }
    }
};

// ---- host validation & immutable Plans -------------------------------------------------------------------------

namespace detail {

inline bool aligned_ok(const void *p, size_t align) noexcept {
    return p && align != 0 && (reinterpret_cast<std::uintptr_t>(p) % align) == 0;
}
inline bool range_ok(const void *p, size_t nbytes) noexcept {
    if (!p) return false;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(p);
    return nbytes <= std::numeric_limits<std::uintptr_t>::max() - lo;
}
inline bool overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0 || nb == 0) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) {
        return true;
    }
    return xa < xb + nb && xb < xa + na;
}
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::tp2m::Plan: ") + msg);
}
inline bool mul_ok(size_t a, size_t b, size_t &out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

} // namespace detail

struct FilterSpec {
    const int32_t *ids = nullptr;
    size_t ids_cap = 0;
    int32_t *ntiles = nullptr;
    size_t ntiles_cap = 0;
    int32_t *tile_exp = nullptr;
    size_t tile_exp_cap = 0;
    int32_t *tile_s0 = nullptr;
    size_t tile_s0_cap = 0;
    int32_t *tile_n = nullptr;
    size_t tile_n_cap = 0;
    int32_t *slots = nullptr;
    size_t slots_cap = 0;
    int32_t *sloc = nullptr;
    size_t sloc_cap = 0;
    int ntok = 0;
    int e_lo = 0;
    int e_hi = 0;
};

class FilterPlan {
public:
    FilterPlan() = delete;
    FilterPlan(const FilterPlan &) = default;
    FilterPlan &operator=(const FilterPlan &) = delete;

    static FilterPlan make(const FilterSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ntok must be in [1, 8]");
        require(s.e_lo >= 0 && s.e_lo < s.e_hi && s.e_hi <= NE_EXPERTS, "invalid [e_lo, e_hi) expert range");
        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU_SLOTS);

        auto check_i32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr, name);
            require(aligned_ok(p, alignof(int32_t)), "int32 buffer misaligned");
            require(cap >= need && mul_ok(cap, sizeof(int32_t), bytes) && range_ok(p, bytes),
                    "int32 capacity too small or span overflow");
        };
        size_t b_ids = 0, b_nt = 0, b_te = 0, b_ts0 = 0, b_tn = 0, b_sl = 0, b_sloc = 0;
        check_i32(s.ids, s.ids_cap, K, b_ids, "null ids");
        check_i32(s.ntiles, s.ntiles_cap, 1u, b_nt, "null ntiles");
        check_i32(s.tile_exp, s.tile_exp_cap, K, b_te, "null tile_exp");
        check_i32(s.tile_s0, s.tile_s0_cap, K, b_ts0, "null tile_s0");
        check_i32(s.tile_n, s.tile_n_cap, K, b_tn, "null tile_n");
        check_i32(s.slots, s.slots_cap, K, b_sl, "null slots");
        check_i32(s.sloc, s.sloc_cap, K, b_sloc, "null sloc");

        const void *ptrs[7] = {s.ids, s.ntiles, s.tile_exp, s.tile_s0, s.tile_n, s.slots, s.sloc};
        const size_t bs[7] = {b_ids, b_nt, b_te, b_ts0, b_tn, b_sl, b_sloc};
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                require(!overlap(ptrs[i], bs[i], ptrs[j], bs[j]), "FilterSpec buffers overlap");

        return FilterPlan(s);
    }

    const FilterSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    FilterSpec s_{};
    bool valid_ = false;
    explicit FilterPlan(const FilterSpec &s) noexcept : s_(s), valid_(true) {}
};

struct CombineSpec {
    const float *y_src = nullptr;
    size_t y_src_cap = 0;
    const int32_t *sloc = nullptr;
    size_t sloc_cap = 0;
    const int32_t *ids = nullptr;
    size_t ids_cap = 0;
    const float *wts = nullptr;
    size_t wts_cap = 0;
    const float *escale = nullptr;
    size_t escale_cap = 0;
    float *y_out = nullptr;
    size_t y_out_cap = 0;
    int ntok = 0;
    int E = 0;
    int tiles = 0;
    int nseg = 0;
    int mmax = 0;
    bool segmented = false;
};

class CombinePlan {
public:
    CombinePlan() = delete;
    CombinePlan(const CombinePlan &) = default;
    CombinePlan &operator=(const CombinePlan &) = delete;

    static CombinePlan make(const CombineSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ntok must be in [1, 8]");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 16) == 0, "E must be a multiple of 16 in [16, 16384]");
        const size_t K = static_cast<size_t>(s.ntok) * static_cast<size_t>(NU_SLOTS);

        size_t y_src_need = 0;
        if (s.segmented) {
            require(s.tiles >= 1 && s.tiles <= K_MAX, "segmented tiles out of range");
            require(s.nseg >= 1 && s.nseg <= NSEG_MAX, "segmented nseg out of range");
            require(s.mmax == M_MAX, "segmented mmax must be 8");
            size_t t1 = 0, t2 = 0;
            require(mul_ok(static_cast<size_t>(s.tiles), static_cast<size_t>(s.nseg), t1) &&
                    mul_ok(t1, static_cast<size_t>(s.mmax), t2) &&
                    mul_ok(t2, static_cast<size_t>(s.E), y_src_need),
                    "y_src segmented span overflow");
        } else {
            require(s.tiles == 0 && s.nseg == 0 && s.mmax == 0, "flat mode requires tiles=nseg=mmax=0");
            require(mul_ok(K, static_cast<size_t>(s.E), y_src_need), "y_src flat span overflow");
        }

        size_t b_ys = 0, b_sloc = 0, b_ids = 0, b_wts = 0, b_es = 0, b_yo = 0;
        require(s.y_src != nullptr && aligned_ok(s.y_src, alignof(float)), "null or misaligned y_src");
        require(s.y_src_cap >= y_src_need && mul_ok(s.y_src_cap, sizeof(float), b_ys) && range_ok(s.y_src, b_ys),
                "y_src capacity too small or span overflow");
        require(s.sloc != nullptr && aligned_ok(s.sloc, alignof(int32_t)), "null or misaligned sloc");
        require(s.sloc_cap >= K && mul_ok(s.sloc_cap, sizeof(int32_t), b_sloc) && range_ok(s.sloc, b_sloc),
                "sloc capacity too small or span overflow");
        require(s.ids != nullptr && aligned_ok(s.ids, alignof(int32_t)), "null or misaligned ids");
        require(s.ids_cap >= K && mul_ok(s.ids_cap, sizeof(int32_t), b_ids) && range_ok(s.ids, b_ids),
                "ids capacity too small or span overflow");
        require(s.wts != nullptr && aligned_ok(s.wts, alignof(float)), "null or misaligned wts");
        require(s.wts_cap >= K && mul_ok(s.wts_cap, sizeof(float), b_wts) && range_ok(s.wts, b_wts),
                "wts capacity too small or span overflow");
        if (s.escale != nullptr) {
            require(aligned_ok(s.escale, alignof(float)), "misaligned escale");
            require(s.escale_cap >= static_cast<size_t>(NE_EXPERTS) &&
                    mul_ok(s.escale_cap, sizeof(float), b_es) && range_ok(s.escale, b_es),
                    "escale capacity too small or span overflow");
        } else {
            require(s.escale_cap == 0, "null escale must have zero escale_cap");
        }

        size_t yo_need = 0;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), yo_need), "y_out span overflow");
        require(s.y_out != nullptr && aligned_ok(s.y_out, alignof(float)), "null or misaligned y_out");
        require(s.y_out_cap >= yo_need && mul_ok(s.y_out_cap, sizeof(float), b_yo) && range_ok(s.y_out, b_yo),
                "y_out capacity too small or span overflow");

        require(!overlap(s.y_out, b_yo, s.y_src, b_ys), "y_out overlaps y_src");
        require(!overlap(s.y_out, b_yo, s.sloc, b_sloc), "y_out overlaps sloc");
        require(!overlap(s.y_out, b_yo, s.ids, b_ids), "y_out overlaps ids");
        require(!overlap(s.y_out, b_yo, s.wts, b_wts), "y_out overlaps wts");
        if (b_es > 0) require(!overlap(s.y_out, b_yo, s.escale, b_es), "y_out overlaps escale");

        return CombinePlan(s);
    }

    const CombineSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    CombineSpec s_{};
    bool valid_ = false;
    explicit CombinePlan(const CombineSpec &s) noexcept : s_(s), valid_(true) {}
};

struct AddSpec {
    const float *a = nullptr;
    size_t a_cap = 0;
    const float *b = nullptr;
    size_t b_cap = 0;
    float *out = nullptr;
    size_t out_cap = 0;
    size_t count = 0;
};

class AddPlan {
public:
    AddPlan() = delete;
    AddPlan(const AddPlan &) = default;
    AddPlan &operator=(const AddPlan &) = delete;

    static AddPlan make(const AddSpec &s) {
        using namespace detail;
        require(s.count >= 1 && s.count <= static_cast<size_t>(M_MAX) * static_cast<size_t>(E_MAX), "AddSpec count out of range");
        size_t ba = 0, bb = 0, bo = 0;
        require(s.a != nullptr && aligned_ok(s.a, alignof(float)), "null or misaligned a");
        require(s.b != nullptr && aligned_ok(s.b, alignof(float)), "null or misaligned b");
        require(s.out != nullptr && aligned_ok(s.out, alignof(float)), "null or misaligned out");
        require(s.a_cap >= s.count && mul_ok(s.a_cap, sizeof(float), ba) && range_ok(s.a, ba), "a capacity/span invalid");
        require(s.b_cap >= s.count && mul_ok(s.b_cap, sizeof(float), bb) && range_ok(s.b, bb), "b capacity/span invalid");
        require(s.out_cap >= s.count && mul_ok(s.out_cap, sizeof(float), bo) && range_ok(s.out, bo), "out capacity/span invalid");
        require(!overlap(s.out, bo, s.a, ba), "out overlaps a");
        require(!overlap(s.out, bo, s.b, bb), "out overlaps b");
        return AddPlan(s);
    }

    const AddSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    AddSpec s_{};
    bool valid_ = false;
    explicit AddPlan(const AddSpec &s) noexcept : s_(s), valid_(true) {}
};

struct ConvTailSpec {
    const float *moe_sum = nullptr;
    size_t moe_sum_cap = 0;
    const float *st_in = nullptr;
    size_t st_in_cap = 0;
    float *st_out = nullptr;
    size_t st_out_cap = 0;
    const float *cw = nullptr;
    size_t cw_cap = 0;
    const float *fi = nullptr;
    size_t fi_cap = 0;
    float *ffn_out = nullptr;
    size_t ffn_out_cap = 0;
    float *out = nullptr;
    size_t out_cap = 0;
    float *st_tok = nullptr;
    size_t st_tok_cap = 0;
    size_t sst = 0;
    int off = 0;
    int E = 0;
    int ntok = 0;
    float scale = 0.0f;
};

class ConvTailPlan {
public:
    ConvTailPlan() = delete;
    ConvTailPlan(const ConvTailPlan &) = default;
    ConvTailPlan &operator=(const ConvTailPlan &) = delete;

    static ConvTailPlan make(const ConvTailSpec &s) {
        using namespace detail;
        require(s.ntok >= M_MIN && s.ntok <= M_MAX, "ConvTail ntok must be in [1, 8]");
        require(s.E >= E_MIN && s.E <= E_MAX && (s.E % 16) == 0, "ConvTail E must be a multiple of 16 in [16, 16384]");
        require(s.off >= 0, "ConvTail off must be >= 0");
        require(std::isfinite(s.scale), "ConvTail scale must be finite");

        size_t act_need = 0, st_need = 0, cw_need = 0;
        require(mul_ok(static_cast<size_t>(s.ntok), static_cast<size_t>(s.E), act_need), "ConvTail act overflow");
        require(mul_ok(static_cast<size_t>(s.off) + static_cast<size_t>(s.E), static_cast<size_t>(CONV_ST), st_need),
                "ConvTail state overflow");
        require(mul_ok(static_cast<size_t>(s.E), static_cast<size_t>(CONV_W), cw_need), "ConvTail cw overflow");

        auto check_f32 = [&](const void *p, size_t cap, size_t need, size_t &bytes, const char *name) {
            require(p != nullptr && aligned_ok(p, alignof(float)), name);
            require(cap >= need && mul_ok(cap, sizeof(float), bytes) && range_ok(p, bytes),
                    "ConvTail capacity too small or span overflow");
        };
        size_t b_ms = 0, b_si = 0, b_so = 0, b_cw = 0, b_fi = 0, b_fo = 0, b_o = 0, b_stk = 0;
        check_f32(s.moe_sum, s.moe_sum_cap, act_need, b_ms, "null/misaligned moe_sum");
        check_f32(s.st_in, s.st_in_cap, st_need, b_si, "null/misaligned st_in");
        check_f32(s.st_out, s.st_out_cap, st_need, b_so, "null/misaligned st_out");
        check_f32(s.cw, s.cw_cap, cw_need, b_cw, "null/misaligned cw");
        check_f32(s.fi, s.fi_cap, act_need, b_fi, "null/misaligned fi");
        check_f32(s.ffn_out, s.ffn_out_cap, act_need, b_fo, "null/misaligned ffn_out");
        check_f32(s.out, s.out_cap, act_need, b_o, "null/misaligned out");

        if (s.st_tok != nullptr) {
            size_t stk_need = 0;
            if (s.ntok > 1) {
                require(s.sst >= st_need, "ConvTail sst < st_need");
                size_t pref = 0;
                require(mul_ok(static_cast<size_t>(s.ntok - 2), s.sst, pref) &&
                        pref <= std::numeric_limits<size_t>::max() - st_need,
                        "ConvTail st_tok span overflow");
                stk_need = pref + st_need;
            }
            require(aligned_ok(s.st_tok, alignof(float)), "misaligned st_tok");
            require(s.st_tok_cap >= stk_need && mul_ok(s.st_tok_cap, sizeof(float), b_stk) && range_ok(s.st_tok, b_stk),
                    "ConvTail st_tok capacity too small or span overflow");
        } else {
            require(s.st_tok_cap == 0 && s.sst == 0, "null st_tok must have zero cap and sst");
        }

        // Outputs must not overlap inputs or each other (note st_in & st_out are double-buffered, never identical!)
        const void *ins[4] = {s.moe_sum, s.st_in, s.cw, s.fi};
        const size_t bin[4] = {b_ms, b_si, b_cw, b_fi};
        const void *outs[4] = {s.st_out, s.ffn_out, s.out, s.st_tok};
        const size_t bout[4] = {b_so, b_fo, b_o, b_stk};
        for (int oi = 0; oi < 4; ++oi) {
            if (!outs[oi] || bout[oi] == 0) continue;
            for (int ii = 0; ii < 4; ++ii)
                require(!overlap(outs[oi], bout[oi], ins[ii], bin[ii]), "ConvTail output overlaps input");
            for (int oj = oi + 1; oj < 4; ++oj)
                if (outs[oj] && bout[oj] > 0)
                    require(!overlap(outs[oi], bout[oi], outs[oj], bout[oj]), "ConvTail outputs overlap");
        }

        return ConvTailPlan(s);
    }

    const ConvTailSpec &spec() const noexcept { return s_; }
    bool valid() const noexcept { return valid_; }

private:
    ConvTailSpec s_{};
    bool valid_ = false;
    explicit ConvTailPlan(const ConvTailSpec &s) noexcept : s_(s), valid_(true) {}
};

static_assert(!std::is_default_constructible_v<FilterPlan> && !std::is_copy_assignable_v<FilterPlan>, "FilterPlan immutable");
static_assert(!std::is_default_constructible_v<CombinePlan> && !std::is_copy_assignable_v<CombinePlan>, "CombinePlan immutable");
static_assert(!std::is_default_constructible_v<AddPlan> && !std::is_copy_assignable_v<AddPlan>, "AddPlan immutable");
static_assert(!std::is_default_constructible_v<ConvTailPlan> && !std::is_copy_assignable_v<ConvTailPlan>, "ConvTailPlan immutable");

// ---- host-executable reference models (matching GPU kernels bit-for-bit, with MUT mutation hooks) --------------
// MUT (host test only, always 0 on GPU):
//   1 = skip last slot k==7 in combine
//   2 = drop escale multiplication in combine
//   3 = drop b in add_reduce
//   4 = include off-range expert e == e_hi in filter_group
//   5 = drop tap i==3 in conv_tail

template <int MUT = 0>
inline void eval_filter_host(const FilterPlan &p) {
    detail::require(p.valid(), "eval_filter_host: invalid plan");
    const auto &s = p.spec();
    const int K = s.ntok * NU_SLOTS;
    for (int i = 0; i < K; ++i) {
        s.sloc[i] = -1;
        s.slots[i] = 0;
    }
    int ntt = 0, s0 = 0;
    const int hi = (MUT == 4 && s.e_hi < NE_EXPERTS) ? (s.e_hi + 1) : s.e_hi;
    for (int e = 0; e < NE_EXPERTS; ++e) {
        if (e < s.e_lo || e >= hi) continue;
        int cnt = 0;
        for (int i = 0; i < K; ++i) cnt += (s.ids[i] == e) ? 1 : 0;
        if (cnt == 0) continue;
        detail::require(cnt <= M_MAX, "eval_filter_host: expert count exceeds M_MAX");
        const int tl = ntt++;
        s.tile_exp[tl] = e;
        s.tile_s0[tl] = s0;
        s.tile_n[tl] = cnt;
        int r = 0;
        for (int i = 0; i < K; ++i) {
            if (s.ids[i] == e) {
                s.slots[s0 + r] = i;
                s.sloc[i] = (tl << 4) | r;
                ++r;
            }
        }
        s0 += cnt;
    }
    s.ntiles[0] = ntt;
}

template <int MUT = 0>
inline void eval_combine_host(const CombinePlan &p) {
    detail::require(p.valid(), "eval_combine_host: invalid plan");
    const auto &s = p.spec();
    const int k_end = (MUT == 1) ? (NU_SLOTS - 1) : NU_SLOTS;
    for (int t = 0; t < s.ntok; ++t) {
        for (int c = 0; c < s.E; ++c) {
            float acc = 0.0f;
            bool has = false;
            for (int k = 0; k < k_end; ++k) {
                const int slot = t * NU_SLOTS + k;
                const int loc = s.sloc[slot];
                if (loc < 0) continue;
                float v = 0.0f;
                if (s.segmented) {
                    const int tl = loc >> 4;
                    const int r = loc & 15;
                    for (int g = 0; g < s.nseg; ++g) {
                        const size_t idx = (static_cast<size_t>(tl * s.nseg + g) * static_cast<size_t>(s.mmax) +
                                            static_cast<size_t>(r)) * static_cast<size_t>(s.E) + static_cast<size_t>(c);
                        v = add_f32(v, s.y_src[idx]);
                    }
                } else {
                    v = s.y_src[static_cast<size_t>(slot) * static_cast<size_t>(s.E) + static_cast<size_t>(c)];
                }
                if (s.escale && MUT != 2) v = mul_f32(v, s.escale[s.ids[slot]]);
                v = mul_f32(v, s.wts[slot]);
                acc = has ? add_f32(acc, v) : v;
                has = true;
            }
            s.y_out[static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(c)] = acc;
        }
    }
}

template <int MUT = 0>
inline void eval_add_host(const AddPlan &p) {
    detail::require(p.valid(), "eval_add_host: invalid plan");
    const auto &s = p.spec();
    for (size_t i = 0; i < s.count; ++i) s.out[i] = (MUT == 3) ? s.a[i] : add_f32(s.a[i], s.b[i]);
}

template <int MUT = 0>
inline void eval_conv_tail_host(const ConvTailPlan &p) {
    detail::require(p.valid(), "eval_conv_tail_host: invalid plan");
    const auto &s = p.spec();
    const int taps = (MUT == 5) ? (CONV_W - 1) : CONV_W;
    for (int t = 0; t < s.ntok; ++t) {
        for (int c = 0; c < s.E; ++c) {
            float win[CONV_W];
            for (int i = 0; i < CONV_W; ++i) {
                const int tt = t - 3 + i;
                win[i] = (tt >= 0)
                    ? s.moe_sum[static_cast<size_t>(tt) * static_cast<size_t>(s.E) + static_cast<size_t>(c)]
                    : s.st_in[static_cast<size_t>(s.off + c) * 3u + static_cast<size_t>(3 + tt)];
            }
            float acc = 0.0f;
            for (int i = 0; i < taps; ++i) acc = mac_f32(acc, win[i], s.cw[static_cast<size_t>(c) * 4u + static_cast<size_t>(i)]);
            const float o = mul_f32(add_f32(win[3], acc), s.scale);
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(s.E) + static_cast<size_t>(c);
            s.ffn_out[idx] = o;
            s.out[idx] = add_f32(s.fi[idx], o);
            if (t == s.ntok - 1) {
                for (int k = 0; k < CONV_ST; ++k) s.st_out[static_cast<size_t>(s.off + c) * 3u + static_cast<size_t>(k)] = win[1 + k];
            } else if (s.st_tok) {
                float *dst = s.st_tok + static_cast<size_t>(t) * s.sst;
                for (int k = 0; k < CONV_ST; ++k) dst[static_cast<size_t>(s.off + c) * 3u + static_cast<size_t>(k)] = win[1 + k];
            }
        }
    }
}

// ---- SYCL device kernels & async-error helpers (sub_group_size<16>, targets 0 spills under grf_size<128>) ------
#ifndef INK_TP2M_HOST_ONLY

static_assert(SG_SIZE == SG, "tp2m SG_SIZE mismatch");

struct AsyncErrState {
    std::mutex mu;
    std::exception_ptr err;
};

// Replaces dev.q with an in-order queue backed by a shared_ptr latching sycl::async_handler and wires dev.async_check.
inline std::shared_ptr<AsyncErrState> attach_latching_queue(Device &dev) {
    dev.q.wait();
    auto st = std::make_shared<AsyncErrState>();
    const bool profile = std::getenv("INK_PROF") && std::atoi(std::getenv("INK_PROF"));
    auto handler = [st](sycl::exception_list el) {
        std::lock_guard<std::mutex> lk(st->mu);
        for (const auto &e : el) {
            if (!st->err) st->err = e;
        }
    };
    if (profile) {
        dev.q = sycl::queue(dev.ctx, dev.dev, handler,
                            sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    } else {
        dev.q = sycl::queue(dev.ctx, dev.dev, handler, sycl::property_list{sycl::property::queue::in_order{}});
    }
    dev.async_check = [st]() {
        std::exception_ptr e;
        {
            std::lock_guard<std::mutex> lk(st->mu);
            e = st->err;
            st->err = nullptr;
        }
        if (e) std::rethrow_exception(e);
    };
    return st;
}

inline void rethrow_async(AsyncErrState &st) {
    std::exception_ptr e;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        e = st.err;
        st.err = nullptr;
    }
    if (e) std::rethrow_exception(e);
}

inline void sync_queue(Device &dev, AsyncErrState *st) {
    dev.q.wait_and_throw();
    if (st) rethrow_async(*st);
}

struct TP2FilterGroupK {
    const int32_t *ids;
    int32_t *ntiles;
    int32_t *tile_exp;
    int32_t *tile_s0;
    int32_t *tile_n;
    int32_t *slots;
    int32_t *sloc;
    int K;
    int e_lo;
    int e_hi;
    sycl::local_accessor<int32_t, 1> sm_ids;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int e = static_cast<int>(it.get_local_id(0));
        auto grp = it.get_group();
        if (e < K) {
            sm_ids[e] = ids[e];
            sloc[e] = -1;
            slots[e] = 0;
        }
        sycl::group_barrier(grp);

        int cnt = 0;
        if (e >= e_lo && e < e_hi) {
            for (int s = 0; s < K; ++s) cnt += (sm_ids[s] == e) ? 1 : 0;
        }
        const int act = (cnt > 0) ? 1 : 0;
        const int s0 = sycl::exclusive_scan_over_group(grp, cnt, sycl::plus<int>());
        const int tl = sycl::exclusive_scan_over_group(grp, act, sycl::plus<int>());
        const int ntt = sycl::reduce_over_group(grp, act, sycl::plus<int>());
        if (e == 0) ntiles[0] = ntt;
        if (cnt > 0) {
            tile_exp[tl] = e;
            tile_s0[tl] = s0;
            tile_n[tl] = cnt;
            int r = 0;
            for (int s = 0; s < K; ++s) {
                if (sm_ids[s] == e) {
                    slots[s0 + r] = s;
                    sloc[s] = (tl << 4) | r;
                    ++r;
                }
            }
        }
    }
};

struct TP2LocalCombineFlatK {
    const float *y_src;
    const int32_t *sloc;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    int ntok;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_id(0));
        const int total = ntok * E;
        if (idx >= total) return;
        const int t = idx / E;
        const int c = idx - t * E;
        const float *ys = gptr(y_src);
        const int32_t *sl = gptr(sloc);
        const int32_t *id = gptr(ids);
        const float *wt = gptr(wts);
        const float *es = escale ? gptr(escale) : nullptr;
        float acc = 0.0f;
        bool has = false;
#pragma unroll
        for (int k = 0; k < NU_SLOTS; ++k) {
            const int s = t * NU_SLOTS + k;
            if (sl[s] < 0) continue;
            float v = ys[static_cast<size_t>(s) * static_cast<size_t>(E) + static_cast<size_t>(c)];
            if (es) v = v * es[id[s]];
            v = v * wt[s];
            acc = has ? (acc + v) : v;
            has = true;
        }
        gptr(y_out)[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] = acc;
    }
};

template <int NS_FIXED = 5>
struct TP2LocalCombineSegK {
    const float *y_src;
    const int32_t *sloc;
    const int32_t *ids;
    const float *wts;
    const float *escale;
    float *y_out;
    int ntok;
    int E;
    int nseg;
    int mmax;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_id(0));
        const int total = ntok * E;
        if (idx >= total) return;
        const int t = idx / E;
        const int c = idx - t * E;
        const float *ys = gptr(y_src);
        const int32_t *sl = gptr(sloc);
        const int32_t *id = gptr(ids);
        const float *wt = gptr(wts);
        const float *es = escale ? gptr(escale) : nullptr;

        float acc = 0.0f;
        bool has = false;
#pragma unroll
        for (int k = 0; k < NU_SLOTS; ++k) {
            const int s = t * NU_SLOTS + k;
            const int loc = sl[s];
            if (loc < 0) continue;
            const int tl = loc >> 4;
            const int r = loc & 15;
            float v = 0.0f;
            if (nseg == NS_FIXED) {
                float seg[NS_FIXED];
#pragma unroll
                for (int g = 0; g < NS_FIXED; ++g) {
                    seg[g] = ys[(static_cast<size_t>(tl * NS_FIXED + g) * static_cast<size_t>(mmax) +
                                 static_cast<size_t>(r)) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                }
#pragma unroll
                for (int g = 0; g < NS_FIXED; ++g) v = v + seg[g];
            } else {
                for (int g = 0; g < nseg; ++g) {
                    v = v + ys[(static_cast<size_t>(tl * nseg + g) * static_cast<size_t>(mmax) +
                                static_cast<size_t>(r)) * static_cast<size_t>(E) + static_cast<size_t>(c)];
                }
            }
            if (es) v = v * es[id[s]];
            v = v * wt[s];
            acc = has ? (acc + v) : v;
            has = true;
        }
        gptr(y_out)[static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c)] = acc;
    }
};

struct TP2AddReduceK {
    const float *a;
    const float *b;
    float *out;
    size_t count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i < count) gptr(out)[i] = gptr(a)[i] + gptr(b)[i];
    }
};

// Bit-exact match to fz::ffn_tail's post-combine short conv + residual + state save (0 ULP diff in FMA & INK_NO_FMA).
struct TP2ConvTailK {
    const float *moe_sum;
    const float *st_in;
    float *st_out;
    const float *cw;
    const float *fi;
    float *ffn_out;
    float *out;
    float *st_tok;
    size_t sst;
    int off;
    int E;
    int ntok;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int idx = static_cast<int>(it.get_global_id(0));
        const int total = ntok * E;
        if (idx >= total) return;
        const int t = idx / E;
        const int c = idx - t * E;

        const float *ms = gptr(moe_sum);
        const float *si = gptr(st_in);
        const float *w = gptr(cw);
        float win[CONV_W];
#pragma unroll
        for (int i = 0; i < CONV_W; ++i) {
            const int tt = t - 3 + i;
            win[i] = (tt >= 0)
                ? ms[static_cast<size_t>(tt) * static_cast<size_t>(E) + static_cast<size_t>(c)]
                : si[static_cast<size_t>(off + c) * 3u + static_cast<size_t>(3 + tt)];
        }
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < CONV_W; ++i) s = mac_f32(s, win[i], w[static_cast<size_t>(c) * 4u + static_cast<size_t>(i)]);
        const float o = (win[3] + s) * scale;

        const size_t flat = static_cast<size_t>(t) * static_cast<size_t>(E) + static_cast<size_t>(c);
        gptr(ffn_out)[flat] = o;
        gptr(out)[flat] = gptr(fi)[flat] + o;

        if (t == ntok - 1) {
            float *so = gptr(st_out);
#pragma unroll
            for (int k = 0; k < CONV_ST; ++k) so[static_cast<size_t>(off + c) * 3u + static_cast<size_t>(k)] = win[1 + k];
        } else if (st_tok) {
            float *dst = gptr(st_tok) + static_cast<size_t>(t) * sst;
#pragma unroll
            for (int k = 0; k < CONV_ST; ++k) dst[static_cast<size_t>(off + c) * 3u + static_cast<size_t>(k)] = win[1 + k];
        }
    }
};

// ---- Launchers -------------------------------------------------------------------------------------------------

inline sycl::event launch_filter_group(sycl::queue &q, const FilterPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_filter_group: invalid plan");
    const auto &s = p.spec();
    const int K = s.ntok * NU_SLOTS;
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        sycl::local_accessor<int32_t, 1> sm_ids(K_MAX, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(NE_EXPERTS), sycl::range<1>(NE_EXPERTS)),
                       TP2FilterGroupK{s.ids, s.ntiles, s.tile_exp, s.tile_s0, s.tile_n, s.slots, s.sloc,
                                       K, s.e_lo, s.e_hi, sm_ids});
    });
}

inline sycl::event launch_local_combine(sycl::queue &q, const CombinePlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_local_combine: invalid plan");
    const auto &s = p.spec();
    const size_t total = static_cast<size_t>(s.ntok) * static_cast<size_t>(s.E);
    const size_t nwg = (total + WG_COMBINE - 1u) / WG_COMBINE;
    const sycl::nd_range<1> nr(nwg * WG_COMBINE, WG_COMBINE);
    if (s.segmented) {
        return q.submit([&](sycl::handler &h) {
            if (dep) h.depends_on(*dep);
            h.parallel_for(nr, TP2LocalCombineSegK<5>{s.y_src, s.sloc, s.ids, s.wts, s.escale, s.y_out,
                                                      s.ntok, s.E, s.nseg, s.mmax});
        });
    }
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2LocalCombineFlatK{s.y_src, s.sloc, s.ids, s.wts, s.escale, s.y_out, s.ntok, s.E});
    });
}

inline sycl::event launch_add_reduce(sycl::queue &q, const AddPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_add_reduce: invalid plan");
    const auto &s = p.spec();
    const size_t nwg = (s.count + WG_COMBINE - 1u) / WG_COMBINE;
    const sycl::nd_range<1> nr(nwg * WG_COMBINE, WG_COMBINE);
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2AddReduceK{s.a, s.b, s.out, s.count});
    });
}

inline sycl::event launch_conv_tail(sycl::queue &q, const ConvTailPlan &p, const sycl::event *dep = nullptr) {
    detail::require(p.valid(), "launch_conv_tail: invalid plan");
    const auto &s = p.spec();
    const size_t total = static_cast<size_t>(s.ntok) * static_cast<size_t>(s.E);
    const size_t nwg = (total + WG_COMBINE - 1u) / WG_COMBINE;
    const sycl::nd_range<1> nr(nwg * WG_COMBINE, WG_COMBINE);
    return q.submit([&](sycl::handler &h) {
        if (dep) h.depends_on(*dep);
        h.parallel_for(nr, TP2ConvTailK{s.moe_sum, s.st_in, s.st_out, s.cw, s.fi, s.ffn_out, s.out,
                                        s.st_tok, s.sst, s.off, s.E, s.ntok, s.scale});
    });
}

#endif // INK_TP2M_HOST_ONLY

} // namespace ink::tp2m
