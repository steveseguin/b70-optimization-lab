#pragma once
// Wave-29A: the compressed-row commit of a wide step (one token for each of M <= 32 slots) in three launches instead of M
// calls of dsv41_attn::commit_compressed_source (7 launches for a completed row, 2 copies for a pending one):
//   1  PoolNorm     state rows (ratio 2: with the slot's pending row) -> RMSNorm -> latents [n_act, 512]
//   2  idx_k        the caller's matmul, once over all completed rows
//   3  FinishRows   RMSNorm of the index keys, RoPE of both, FP16 row of the slot; or the slot's new pending row
// Every value takes the operations of the M = 1 kernels in the same order, so the bits are equal as long as idx_k gives a
// row the same bits in any batch. matmul_f32_f32acc does for N = 128, K = 512, M <= 32: the DPAS path starts at M = 64.
//
// Launch 3 replaces the pending rows that launch 1 read, which is only right when no two rows share a slot. A shared
// slot shows up as overlapping buffers, and try_commit_wide then declines before it submits anything.
//
// SPMD without XMX: also for Xe-LPG. B70_DSV41_COMMIT_WIDE_FAST=0 restores the loop.
//
// Wave-29B: the copy of the new source-20 rows to the mirror ranks. The loop made three synchronous copies per slot; here
// the owner packs the rows [n, 640], one exchange moves them, and every mirror scatters them (plan_source20_wide below).
// B70_DSV41_MIRROR_WIDE_FAST=0 restores that loop.
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_dsv41_wide_attn.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace b70::dsv41_commit_fast {

namespace at = ::b70::dsv41_attn;
inline constexpr int kSlots = at::kMaxWideSlots, kDim = at::kHeadDim, kIdx = at::kIdxDim, kRow = at::kCompRowHalfs;
inline constexpr int kWG = 256;
static_assert(kDim == 2 * kWG && kIdx == kWG / 2 && kRow == kDim + kIdx && kSlots == 32);

// Constant argument offsets: an indexed array member would go to per-thread memory.
template <class T>
[[gnu::always_inline]] inline T pick(const T (&a)[kSlots], int m) {
    return [&]<size_t... I>(std::index_sequence<I...>) {
        T v = a[0];
        ((v = m == int(I) + 1 ? a[I + 1] : v), ...);
        return v;
    }(std::make_index_sequence<kSlots - 1>{});
}

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

// Bit m of active: row m completes a compressed row. The completed rows are packed in row order.
inline int packed_row(uint32_t active, int m) { return sycl::popcount(active & ((1u << m) - 1u)); }

template <bool Pair>
struct PoolNorm : Props {
    const float* pending[kSlots];   // Pair: [2, 512], the KV and gate rows of the even position before
    const float *kv, *gate, *norm;
    float* comp;
    uint32_t active;
    float eps;
    at::detail::LocalFloats partial;

    void operator()(sycl::nd_item<1> it) const {
        const int m = int(it.get_group(0)), l = int(it.get_local_linear_id());
        if (!(active >> m & 1u)) return;
        const size_t row = size_t(m) * kDim;
        const float* p = nullptr;
        if constexpr (Pair) p = pick(pending, m);
        float v[2], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = l + i * kWG;
            if constexpr (Pair) v[i] = at::detail::pool_pair(p[d], kv[row + d], p[kDim + d], gate[row + d]);
            else v[i] = kv[row + d];
            ss += v[i] * v[i];
        }
        const float r = 1.0f / sycl::sqrt(at::detail::sum256(it, partial, ss) / kDim + eps);
        float* out = comp + size_t(packed_row(active, m)) * kDim;
#pragma unroll
        for (int i = 0; i < 2; ++i) out[l + i * kWG] = (v[i] * r) * norm[l + i * kWG];
    }
};

template <bool Pair>
struct FinishRows : Props {
    void* out[kSlots];              // the FP16 row [640], or the FP32 pending rows [2, 512] of an inactive row
    int32_t pos[kSlots];            // RoPE position of an active row: that of the first token it pools
    const float *comp, *ik, *norm, *kv, *gate;
    uint32_t active;
    float eps;
    at::detail::Rope rope;
    at::detail::LocalFloats partial;

    // Column `pair * 2 + odd` of the last 64, from the two columns of the pair.
    float rotated(sycl::sub_group sg, float v, int p, int col) const {
        const float other = sycl::permute_group_by_xor(sg, v, 1u);
        const bool odd = col & 1;
        const float x = odd ? other : v, y = odd ? v : other;
        const float theta = rope.angle(p, col / 2);
        const float c = sycl::cos(theta) * rope.magnitude, s = sycl::sin(theta) * rope.magnitude;
        return odd ? x * s + y * c : x * c - y * s;
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int m = int(it.get_group(0)), l = int(it.get_local_linear_id());
        void* const dst = pick(out, m);
        if constexpr (Pair) {
            if (!(active >> m & 1u)) {
                auto* p = static_cast<float*>(dst);
                const size_t row = size_t(m) * kDim;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    p[l + i * kWG] = kv[row + l + i * kWG];
                    p[kDim + l + i * kWG] = gate[row + l + i * kWG];
                }
                return;
            }
        }
        const int j = packed_row(active, m), p = pick(pos, m);
        auto* half = static_cast<sycl::half*>(dst);
        const float* c = comp + size_t(j) * kDim;
        const float* x = ik + size_t(j) * kIdx;
        const float k = l < kIdx ? x[l] : 0.0f;
        const float r = 1.0f / sycl::sqrt(at::detail::sum256(it, partial, k * k) / kIdx + eps);
        half[l] = sycl::half(c[l]);
        float hi = c[l + kWG];
        constexpr int kHi = kDim - at::kRopeDim - kWG, kLo = kIdx - at::kRopeDim;   // sub-group boundaries
        if (l >= kHi) hi = rotated(sg, hi, p, l - kHi);
        half[l + kWG] = sycl::half(hi);
        if (l < kIdx) {
            float v = (k * r) * norm[l];
            if (l >= kLo) v = rotated(sg, v, p, l - kLo);
            half[kDim + l] = sycl::half(v);
        }
    }
};

// Buffers of one call. Sorted by address: every write must be disjoint from everything else.
struct Ranges {
    struct Entry { uintptr_t begin, end; bool write; };
    std::array<Entry, 3 * kSlots + 8> e;
    size_t n = 0;
    bool ok = true;
    void add(const void* p, size_t count, size_t size, bool write) {
        const auto b = reinterpret_cast<uintptr_t>(p);
        if (!p || !size || b % size || count > (UINTPTR_MAX - b) / size) { ok = false; return; }
        e[n++] = {b, b + count * size, write};
    }
    bool disjoint() {
        if (!ok) return false;
        std::sort(e.begin(), e.begin() + std::ptrdiff_t(n), [](const Entry& a, const Entry& b) { return a.begin < b.begin; });
        uintptr_t all = 0, written = 0;
        for (size_t i = 0; i < n; ++i) {
            if (e[i].begin < (e[i].write ? all : written)) return false;
            all = std::max(all, e[i].end);
            if (e[i].write) written = std::max(written, e[i].end);
        }
        return true;
    }
};

// Row m of state_kv / state_gate [M, 512] is the token at pos[m] of the sequence whose cache is *caches[m]. scratch_comp:
// [M, 512], scratch_ik: [M, 128]; only the first n_act rows are written. idx_k(latent, out, rows) as in
// commit_compressed_source. False: nothing was submitted, and the caller runs its loop.
template <class IdxK>
[[nodiscard]] inline bool try_commit_wide(sycl::queue& q, const std::array<const at::CompressedSourceCache*, kSlots>& caches,
                                          const std::array<int32_t, kSlots>& pos, int M, const float* state_kv,
                                          const float* state_gate, const float* comp_norm, const float* idx_k_norm, float eps,
                                          float* scratch_comp, float* scratch_ik, IdxK&& idx_k) {
    if (M < 2 || M > kSlots || !q.is_in_order() || !at::detail::valid_eps(eps) || !caches[0]) return false;
    const int ratio = caches[0]->ratio;
    if (ratio != 1 && ratio != 2) return false;
    const bool pair = ratio == 2;

    uint32_t active = 0;
    Ranges io;
    void* out[kSlots]{};
    const float* pending[kSlots]{};
    int32_t rope_pos[kSlots]{};
    for (int m = 0; m < M; ++m) {
        const auto* c = caches[size_t(m)];
        const int p = pos[size_t(m)];
        if (!c || c->ratio != ratio || p < 0 || p == INT32_MAX || p / ratio >= c->max_rows) return false;
        io.add(c->rows_f16, size_t(c->max_rows) * kRow, sizeof(sycl::half), true);
        if (pair) {
            if (!c->pending_kv || !c->pending_gate) return false;
            const auto pkv = reinterpret_cast<uintptr_t>(c->pending_kv);
            const auto pgt = reinterpret_cast<uintptr_t>(c->pending_gate);
            if (pkv % sizeof(float) || 2 * size_t(kDim) > (UINTPTR_MAX - pkv) / sizeof(float) ||
                pgt != pkv + size_t(kDim) * sizeof(float))
                return false;
            io.add(c->pending_kv, 2 * size_t(kDim), sizeof(float), true);
            pending[m] = c->pending_kv;
        }
        if (!io.ok) return false;
        if (!pair || p % 2) {
            active |= 1u << m;
            out[m] = c->rows_f16 + size_t(p / ratio) * kRow;
            rope_pos[m] = p / ratio * ratio;
        } else {
            out[m] = c->pending_kv;
        }
    }
    const int n_act = std::popcount(active);
    const size_t rows = size_t(M);
    io.add(scratch_comp, rows * kDim, sizeof(float), true);
    io.add(scratch_ik, rows * kIdx, sizeof(float), true);
    io.add(state_kv, rows * kDim, sizeof(float), false);
    if (pair) io.add(state_gate, rows * kDim, sizeof(float), false);
    io.add(comp_norm, kDim, sizeof(float), false);
    io.add(idx_k_norm, kIdx, sizeof(float), false);
    if (!io.disjoint()) return false;

    const sycl::nd_range<1> range{rows * kWG, size_t(kWG)};
    const auto launch = [&]<bool Pair>() {
        if (n_act) {
            q.submit([&](sycl::handler& h) {
                PoolNorm<Pair> k{{}, {}, state_kv, state_gate, comp_norm, scratch_comp, active, eps,
                                 at::detail::LocalFloats(16, h)};
                std::copy_n(pending, kSlots, k.pending);
                h.parallel_for(range, k);
            });
            idx_k(static_cast<const float*>(scratch_comp), scratch_ik, n_act);
        }
        q.submit([&](sycl::handler& h) {
            FinishRows<Pair> k{{}, {}, {}, scratch_comp, scratch_ik, idx_k_norm, state_kv, state_gate, active, eps,
                               at::detail::resolve_rope(ratio), at::detail::LocalFloats(16, h)};
            std::copy_n(out, kSlots, k.out);
            std::copy_n(rope_pos, kSlots, k.pos);
            h.parallel_for(range, k);
        });
    };
    if (pair) launch.template operator()<true>();
    else launch.template operator()<false>();
    return true;
}

// Wave-29B: the n rows that one step adds to the source-20 caches of its slots on one rank, in the order of the slots.
struct Source20Plan {
    sycl::half* rows[kSlots]{};
    int n = 0;
};

// base[m]: the rows [max_rows, 640] of slot m on this rank; new_rows[m]: none or one row of it. False if the caches of two
// active slots or a cache and packed [M, 640] overlap, or a row lies outside its cache: the caller then runs its loop.
[[nodiscard]] inline bool plan_source20_wide(const sycl::queue& q, const std::array<sycl::half*, kSlots>& base, int max_rows,
                                             const std::array<at::CommitRange, kSlots>& new_rows, int M,
                                             const sycl::half* packed, size_t packed_bytes, Source20Plan& plan) {
    constexpr size_t kBytes = size_t(kRow) * sizeof(sycl::half);
    plan = {};
    if (M < 2 || M > kSlots || !q.is_in_order() || max_rows < 1 || size_t(M) * kBytes > packed_bytes ||
        reinterpret_cast<uintptr_t>(packed) % 64)
        return false;
    Ranges io;
    io.add(packed, size_t(M) * kRow, sizeof(sycl::half), true);
    for (int m = 0; m < M; ++m) {
        const auto r = new_rows[size_t(m)];
        if (r.num_rows == 0) continue;
        sycl::half* const b = base[size_t(m)];
        if (r.num_rows != 1 || r.first_row < 0 || r.first_row >= max_rows || reinterpret_cast<uintptr_t>(b) % 16) return false;
        io.add(b, size_t(max_rows) * kRow, sizeof(sycl::half), true);
        if (!io.ok) return false;
        plan.rows[plan.n++] = b + size_t(r.first_row) * kRow;
    }
    return io.disjoint();
}

// Work-group j copies row j between its cache and packed + j * 640.
template <bool Pack>
struct Source20RowsKernel : Props {
    using V = sycl::vec<uint32_t, 4>;
    static constexpr int kItems = kRow * int(sizeof(sycl::half)) / int(sizeof(V));
    static_assert(kItems * int(sizeof(V)) == kRow * int(sizeof(sycl::half)) && kItems % 16 == 0);
    sycl::half* rows[kSlots];
    sycl::half* packed;
    void operator()(sycl::nd_item<1> it) const {
        const int j = int(it.get_group(0)), l = int(it.get_local_linear_id());
        constexpr size_t kBytes = sizeof(V), kElems = kBytes / sizeof(sycl::half);
        const size_t off = size_t(l) * kElems;
        sycl::half* const row = pick(rows, j) + off;
        sycl::half* const p = packed + size_t(j) * kRow + off;
        alignas(16) unsigned char buf[kBytes];
        if constexpr (Pack) {
            std::memcpy(buf, row, kBytes);
            std::memcpy(p, buf, kBytes);
        } else {
            std::memcpy(buf, p, kBytes);
            std::memcpy(row, buf, kBytes);
        }
    }
};
using PackSource20WideKernel = Source20RowsKernel<true>;
using ScatterSource20WideKernel = Source20RowsKernel<false>;

template <class Kernel>
inline void launch_source20_rows(sycl::queue& q, const Source20Plan& plan, sycl::half* packed) {
    if (!plan.n) return;
    Kernel k{{}, {}, packed};
    std::copy_n(plan.rows, kSlots, k.rows);
    q.parallel_for(sycl::nd_range<1>{size_t(plan.n) * Kernel::kItems, size_t(Kernel::kItems)}, k);
}

} // namespace b70::dsv41_commit_fast
#endif
