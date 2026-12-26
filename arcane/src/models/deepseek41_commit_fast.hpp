#pragma once
// Wave-29A: the compressed-row commit of a wide step (one token for each of M <= 64 slots) in three launches instead of M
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
//
// Wave-29C: the compressor matmuls themselves (comp_kv, and comp_gate with it at ratio 2) in one launch that reads the
// FP32 weights once (CommitKvKernel at the end). Balanced only, BMG only; not the same bits (relL2 2.2e-6
// against FP64 with the BF16-valued weights of the model, as the shipped DPAS kernel). B70_DSV41_COMMIT_KV_DPAS_FAST=0 restores matmul_f32_f32acc.
//
// Wave-31 (--kv fp4): the caches hold FP4 slabs. Launch 3 then leaves the finished FP32 rows in the scratch buffers, and a
// fourth launch (QuantSlotsFp4Kernel) writes the four planes of every slot with the quantizer of commit_compressed_source, so
// the codes are equal too. The mirror copy packs the 356 bytes of a row (Source20RowsFp4Kernel).
//
// Wave-32: up to 64 slots. The kernels keep kKernelSlots = 32 slots and their argument blocks; 33..64 slots run as the
// slices [0, 32), [32, M), each on its own scratch rows and its own active mask. The checks still see the whole batch,
// and idx_k still gets at most 32 rows, below the DPAS path.
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_dsv41_wide_attn.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#if !defined(B70_XE_LPG)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::dsv41_commit_fast {

namespace at = ::b70::dsv41_attn;
inline constexpr int kKernelSlots = 32;   // of a kernel argument block
inline constexpr int kSlots = at::kMaxWideSlots, kDim = at::kHeadDim, kIdx = at::kIdxDim, kRow = at::kCompRowHalfs;
inline constexpr int kWG = 256;
static_assert(kDim == 2 * kWG && kIdx == kWG / 2 && kRow == kDim + kIdx && kKernelSlots == at::kWide32Slots &&
              kSlots % kKernelSlots == 0);

// Constant argument offsets: an indexed array member would go to per-thread memory.
template <class T>
[[gnu::always_inline]] inline T pick(const T (&a)[kKernelSlots], int m) {
    return [&]<size_t... I>(std::index_sequence<I...>) {
        T v = a[0];
        ((v = m == int(I) + 1 ? a[I + 1] : v), ...);
        return v;
    }(std::make_index_sequence<kKernelSlots - 1>{});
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
    const float* pending[kKernelSlots];   // Pair: [2, 512], the KV and gate rows of the even position before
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

// FP4: an active row goes back to comp / ik, FP32 and finished, in place of `out`. Every lane reads its columns before it writes them.
template <bool Pair, bool FP4 = false>
struct FinishRows : Props {
    void* out[kKernelSlots];        // the FP16 row [640], or the FP32 pending rows [2, 512] of an inactive row
    int32_t pos[kKernelSlots];      // RoPE position of an active row: that of the first token it pools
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
        if constexpr (!FP4) half[l] = sycl::half(c[l]);   // FP4: c[l] stays as it is
        float hi = c[l + kWG];
        constexpr int kHi = kDim - at::kRopeDim - kWG, kLo = kIdx - at::kRopeDim;   // sub-group boundaries
        if (l >= kHi) hi = rotated(sg, hi, p, l - kHi);
        if constexpr (FP4) const_cast<float*>(c)[l + kWG] = hi;
        else half[l + kWG] = sycl::half(hi);
        if (l < kIdx) {
            float v = (k * r) * norm[l];
            if (l >= kLo) v = rotated(sg, v, p, l - kLo);
            if constexpr (FP4) const_cast<float*>(x)[l] = v;
            else half[kDim + l] = sycl::half(v);
        }
    }
};

#if !defined(B70_XE_LPG)
// Finished row j of comp / ik -> row row[j] of the slab slab[j]. All slabs have the same layout.
struct QuantSlotsFp4Kernel {
    const float *comp, *ik;
    uint8_t* slab[kKernelSlots]{};
    int32_t row[kKernelSlots]{};
    dsv41_kv_fp4::Fp4SlabLayout layout;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace kf = dsv41_kv_fp4;
        const int j = int(it.get_global_id(0));
        uint8_t* const dst = pick(slab, j);
        const size_t r = size_t(pick(row, j));
        kf::quant_comp_row_esimd(comp + size_t(j) * kDim, kf::comp_data(dst, layout, r), kf::comp_scales(dst, layout, r));
        kf::quant_idx_row_esimd(ik + size_t(j) * kIdx, kf::idx_data(dst, layout, r),
                                reinterpret_cast<uint8_t*>(kf::idx_scales(dst, layout, r)));
    }
};
#endif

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
    const bool pair = ratio == 2, fp4 = caches[0]->is_fp4;
    const int slab_rows = caches[0]->max_rows;
#if defined(B70_XE_LPG)
    if (fp4) return false;
#else
    if (fp4 && (reinterpret_cast<uintptr_t>(scratch_comp) % 16 || reinterpret_cast<uintptr_t>(scratch_ik) % 16)) return false;
#endif

    // Per slice of kKernelSlots rows; bit m % 32 of its mask is row m.
    std::array<uint32_t, kSlots / kKernelSlots> masks{};
    Ranges io;
    void* out[kSlots]{};
    const float* pending[kSlots]{};
    int32_t rope_pos[kSlots]{};
    for (int m = 0; m < M; ++m) {
        const auto* c = caches[size_t(m)];
        const int p = pos[size_t(m)];
        if (!c || c->ratio != ratio || p < 0 || p == INT32_MAX || p / ratio >= c->max_rows) return false;
        if (c->is_fp4 != fp4 || (fp4 && (c->max_rows != slab_rows || reinterpret_cast<uintptr_t>(c->fp4_slab) % 64))) return false;
        if (fp4) io.add(c->fp4_slab, c->fp4_layout.total_bytes, 1, true);
        else io.add(c->rows_f16, size_t(c->max_rows) * kRow, sizeof(sycl::half), true);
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
            masks[size_t(m / kKernelSlots)] |= 1u << (m % kKernelSlots);
            if (!fp4) out[m] = c->rows_f16 + size_t(p / ratio) * kRow;
            rope_pos[m] = p / ratio * ratio;
        } else {
            out[m] = c->pending_kv;
        }
    }
    const size_t rows = size_t(M);
    io.add(scratch_comp, rows * kDim, sizeof(float), true);
    io.add(scratch_ik, rows * kIdx, sizeof(float), true);
    io.add(state_kv, rows * kDim, sizeof(float), false);
    if (pair) io.add(state_gate, rows * kDim, sizeof(float), false);
    io.add(comp_norm, kDim, sizeof(float), false);
    io.add(idx_k_norm, kIdx, sizeof(float), false);
    if (!io.disjoint()) return false;

    // Rows [x.first, x.first + x.count) on scratch rows from x.first on. No slot is shared, so no slice reads what another writes.
    const auto run = [&](at::WideSlice x) {
        const uint32_t active = masks[size_t(x.first / kKernelSlots)];
        const int n_act = std::popcount(active);
        const size_t first = size_t(x.first);
        const float* const kv = state_kv + first * kDim;
        const float* const gate = state_gate ? state_gate + first * kDim : nullptr;
        float* const comp = scratch_comp + first * kDim;
        float* const ik = scratch_ik + first * kIdx;
        const sycl::nd_range<1> range{size_t(x.count) * kWG, size_t(kWG)};
        const auto launch = [&]<bool Pair, bool FP4>() {
            if (n_act) {
                q.submit([&](sycl::handler& h) {
                    PoolNorm<Pair> k{{}, {}, kv, gate, comp_norm, comp, active, eps, at::detail::LocalFloats(16, h)};
                    std::copy_n(pending + first, x.count, k.pending);
                    h.parallel_for(range, k);
                });
                idx_k(static_cast<const float*>(comp), ik, n_act);
            }
            q.submit([&](sycl::handler& h) {
                FinishRows<Pair, FP4> k{{}, {}, {}, comp, ik, idx_k_norm, kv, gate, active, eps,
                                   at::detail::resolve_rope(ratio), at::detail::LocalFloats(16, h)};
                std::copy_n(out + first, x.count, k.out);
                std::copy_n(rope_pos + first, x.count, k.pos);
                h.parallel_for(range, k);
            });
        };
#if !defined(B70_XE_LPG)
        if (fp4) {
            if (pair) launch.template operator()<true, true>();
            else launch.template operator()<false, true>();
            if (n_act) {
                QuantSlotsFp4Kernel k{comp, ik, {}, {}, dsv41_kv_fp4::Fp4SlabLayout(size_t(slab_rows))};
                int j = 0;
                for (int i = 0; i < x.count; ++i) {
                    if (!(active >> i & 1u)) continue;
                    k.slab[j] = caches[first + size_t(i)]->fp4_slab;
                    k.row[j++] = pos[first + size_t(i)] / ratio;
                }
                q.parallel_for(sycl::nd_range<1>{size_t(n_act), 1}, k);
            }
            return;
        }
#endif
        if (pair) launch.template operator()<true, false>();
        else launch.template operator()<false, false>();
    };
    for (int i = 0; i < at::wide32_slice_count(M); ++i) run(at::wide32_slice(M, i));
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
    sycl::half* rows[kKernelSlots];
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
    for (int i = 0; i < at::wide32_slice_count(plan.n); ++i) {
        const at::WideSlice x = at::wide32_slice(plan.n, i);
        Kernel k{{}, {}, packed + size_t(x.first) * kRow};
        std::copy_n(plan.rows + x.first, x.count, k.rows);
        q.parallel_for(sycl::nd_range<1>{size_t(x.count) * Kernel::kItems, size_t(Kernel::kItems)}, k);
    }
}

// Wave-31: the same between FP4 slabs and packed rows [n, 356 bytes], words in the order of at::detail::fp4_word.
inline constexpr size_t kFp4Row = dsv41_kv_fp4::kFp4RowBytes;
struct Source20Fp4Plan {
    uint8_t* slab[kSlots]{};
    int32_t row[kSlots]{};
    int n = 0, slab_rows = 0;
};
// As plan_source20_wide; base[m] is the slab of slot m on this rank.
[[nodiscard]] inline bool plan_source20_wide_fp4(const sycl::queue& q, const std::array<uint8_t*, kSlots>& base, int max_rows,
                                                 const std::array<at::CommitRange, kSlots>& new_rows, int M,
                                                 const uint32_t* packed, size_t packed_bytes, Source20Fp4Plan& plan) {
    plan = {};
    if (M < 2 || M > kSlots || !q.is_in_order() || max_rows < 1 || size_t(M) * kFp4Row > packed_bytes ||
        reinterpret_cast<uintptr_t>(packed) % 64)
        return false;
    plan.slab_rows = max_rows;
    Ranges io;
    io.add(packed, size_t(M) * at::detail::kFp4RowWords, sizeof(uint32_t), true);
    for (int m = 0; m < M; ++m) {
        const auto r = new_rows[size_t(m)];
        if (r.num_rows == 0) continue;
        uint8_t* const b = base[size_t(m)];
        if (r.num_rows != 1 || r.first_row < 0 || r.first_row >= max_rows || reinterpret_cast<uintptr_t>(b) % 64) return false;
        io.add(b, dsv41_kv_fp4::Fp4SlabLayout(size_t(max_rows)).total_bytes, 1, true);
        if (!io.ok) return false;
        plan.slab[plan.n] = b;
        plan.row[plan.n++] = r.first_row;
    }
    return io.disjoint();
}

template <bool Pack>
struct Source20RowsFp4Kernel : Props {
    static constexpr size_t kWords = at::detail::kFp4RowWords, kItems = 96;
    static_assert(kItems >= kWords && kItems % 16 == 0);
    uint8_t* slab[kKernelSlots];
    int32_t row[kKernelSlots];
    dsv41_kv_fp4::Fp4SlabLayout layout;
    uint32_t* packed;
    void operator()(sycl::nd_item<1> it) const {
        const int j = int(it.get_group(0));
        const size_t w = it.get_local_linear_id();
        if (w >= kWords) return;
        uint32_t* const x = at::detail::fp4_word(pick(slab, j), layout, size_t(pick(row, j)), w);
        uint32_t* const p = packed + size_t(j) * kWords + w;
        if constexpr (Pack) *p = *x;
        else *x = *p;
    }
};
using PackSource20Fp4Kernel = Source20RowsFp4Kernel<true>;
using ScatterSource20Fp4Kernel = Source20RowsFp4Kernel<false>;

template <class Kernel>
inline void launch_source20_rows_fp4(sycl::queue& q, const Source20Fp4Plan& plan, uint32_t* packed) {
    if (!plan.n) return;
    for (int i = 0; i < at::wide32_slice_count(plan.n); ++i) {
        const at::WideSlice x = at::wide32_slice(plan.n, i);
        Kernel k{{}, {}, {}, dsv41_kv_fp4::Fp4SlabLayout(size_t(plan.slab_rows)),
                 packed + size_t(x.first) * at::detail::kFp4RowWords};
        std::copy_n(plan.slab + x.first, x.count, k.slab);
        std::copy_n(plan.row + x.first, x.count, k.row);
        q.parallel_for(sycl::nd_range<1>{size_t(x.count) * Kernel::kItems, Kernel::kItems}, k);
    }
}

#if !defined(B70_XE_LPG)
// Wave-29C. Y = X * W^T for one or two FP32 matrices W [512, 5120] at once. The shipped kernel gives a thread few output
// columns and all of K, and below 33 rows it reads every weight once per 8 rows. Here a thread owns up to 32 rows, 16 * CB
// columns and 1 / S of K, so a weight is read once per row group and the narrow output still fills the card. Weights
// and activations are split into two BF16 parts in registers (three products, the small ones in their own accumulator, as
// in MatmulF32DpasSlmBalancedKernel); only the S partial sums meet in SLM.
//
// RT x RB * 8 rows and CT x CB * 16 columns per group. Ahead: how many 8-wide K steps the weight prefetch leads.
template <int RT_, int RB_, int CT_, int CB_, int S_, int Ahead_ = 4>
struct KvConfig {
    static constexpr int RT = RT_, RB = RB_, CT = CT_, CB = CB_, S = S_, Ahead = Ahead_;
    static constexpr int threads = RT * CT * S, rows = RT * RB * 8, cols = CT * CB * 16;
    static constexpr int lines = RB * CB * 8;                  // output rows x column tiles of one thread
    static constexpr uint32_t part = uint32_t(lines) * 64;     // bytes of one partial sum
    static constexpr uint32_t slm = uint32_t(threads) * part;
    static_assert(threads <= 64 && slm <= 128 * 1024 && S > 1);
};

inline constexpr int kKvK = 5120;

template <class C>
struct CommitKvKernel {
    using bf = sycl::ext::oneapi::bfloat16;
    const float* W[2];
    const float* X;
    float* Y[2];
    uint32_t M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        constexpr int RB = C::RB, CB = C::CB, S = C::S;
        constexpr auto kL1 = es::cache_hint::cached;
        es::slm_init<C::slm>();
        const uint32_t tid = it.get_local_id(1), s = tid % S, rt = tid / S % C::RT, ct = tid / S / C::RT;
        const uint32_t m = uint32_t(it.get_group(0)) * C::rows + rt * RB * 8;
        const uint32_t col = uint32_t(it.get_group(1)) * C::cols + ct * CB * 16, n = col % kDim;
        const float* const w0 = col < uint32_t(kDim) ? W[0] : W[1];
        float* const y0 = col < uint32_t(kDim) ? Y[0] : Y[1];
        constexpr uint32_t pitch = kKvK * sizeof(float) - 1, seg = kKvK / S;
        const uint32_t k0 = s * seg;
        if (m < M) {
            es::simd<float, 128 * RB * CB> hi = 0.0f, lo = 0.0f;
#pragma unroll 1
            for (uint32_t k = k0; k < k0 + seg; k += 16) {
                if (C::Ahead && k + C::Ahead * 8 < k0 + seg)
#pragma unroll
                    for (int c = 0; c < CB; ++c)
                        esx::lsc_prefetch_2d<float, 16, 16, 1, kL1, kL1>(w0, pitch, kDim - 1, pitch,
                                                                         int(k + C::Ahead * 8), int(n + c * 16));
                // VNNI pairs: dword (k / 2) * 16 + column.
                es::simd<bf, 256 * CB> wh, wl;
#pragma unroll
                for (int c = 0; c < CB; ++c)
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const es::simd<float, 128> w = esx::lsc_load_2d<float, 8, 16, 1, true, false, kL1, kL1>(
                            w0, pitch, kDim - 1, pitch, int(k + t * 8), int(n + c * 16));
                        es::simd<bf, 128> a(w), b(w - es::simd<float, 128>(a));
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            const int p = c * 256 + t * 128 + d / 2 * 32 + d % 2;
                            wh.template select<16, 2>(p) = a.template select<16, 1>(d * 16);
                            wl.template select<16, 2>(p) = b.template select<16, 1>(d * 16);
                        }
                    }
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    // Rows at or beyond M are outside the surface and read as zero.
                    const es::simd<float, 128> x = esx::lsc_load_2d<float, 16, 8, 1, false, false, kL1, kL1>(
                        X, pitch, M - 1, pitch, int(k), int(m + r * 8));
                    const es::simd<bf, 128> xh(x), xl(x - es::simd<float, 128>(xh));
#pragma unroll
                    for (int c = 0; c < CB; ++c) {
                        const int at_ = (r * CB + c) * 128;
                        const es::simd<bf, 256> h = wh.template select<256, 1>(c * 256), l = wl.template select<256, 1>(c * 256);
                        es::simd<float, 128> u = hi.template select<128, 1>(at_), v = lo.template select<128, 1>(at_);
                        u = xmx::dpas<8, 8, float>(u, h, xh);
                        v = xmx::dpas<8, 8, float>(v, h, xl);
                        v = xmx::dpas<8, 8, float>(v, l, xh);
                        hi.template select<128, 1>(at_) = u;
                        lo.template select<128, 1>(at_) = v;
                    }
                }
            }
            hi += lo;
#pragma unroll
            for (int j = 0; j < RB * CB; ++j)
                es::slm_block_store<float, 128>(tid * C::part + j * 512, hi.template select<128, 1>(j * 128));
        }
        es::barrier();
        // The S threads of a tile share its lines of 16 columns.
#pragma unroll 1
        for (uint32_t j = s; j < uint32_t(C::lines); j += S) {
            const uint32_t tile = j / 8, row = m + tile / CB * 8 + j % 8;
            if (row >= M) continue;
            const uint32_t src = (tid - s) * C::part + j * 64;
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(src);
#pragma unroll
            for (int t = 1; t < S; ++t) sum += es::slm_block_load<float, 16>(src + t * C::part);
            es::block_store<float, 16>(y0 + size_t(row) * kDim + n + tile % CB * 16, sum, es::properties{es::alignment<64>});
        }
    }
};

// x [M, 5120], w_* [512, 5120], y_* [M, 512]. w_gate and y_gate: both, or neither for ratio 1.
inline bool commit_kv_ok(const sycl::queue& q, const float* w_kv, const float* w_gate, const float* x, const float* y_kv,
                         const float* y_gate, int M) {
    if (M < 1 || !q.is_in_order() || !w_gate != !y_gate) return false;
    Ranges io;
    const auto add = [&](const float* p, size_t count, bool write) {
        if (reinterpret_cast<uintptr_t>(p) % 64) io.ok = false;
        else io.add(p, count, sizeof(float), write);
    };
    constexpr size_t kW = size_t(kDim) * kKvK;
    add(w_kv, kW, false);
    add(x, size_t(M) * kKvK, false);
    add(y_kv, size_t(M) * kDim, true);
    if (w_gate) {
        add(w_gate, kW, false);
        add(y_gate, size_t(M) * kDim, true);
    }
    return io.disjoint();
}

template <class C>
[[nodiscard]] inline bool launch_commit_kv(sycl::queue& q, const float* w_kv, const float* w_gate, const float* x, float* y_kv,
                                           float* y_gate, int M) {
    static_assert(kKvK % (16 * C::S) == 0 && kDim % C::cols == 0);
    if (!commit_kv_ok(q, w_kv, w_gate, x, y_kv, y_gate, M)) return false;
    const auto dev = q.get_device();
    if (dev.get_info<sycl::info::device::local_mem_size>() < C::slm ||
        dev.get_info<sycl::info::device::max_work_group_size>() < size_t(C::threads))
        return false;
    const size_t mg = (size_t(M) + C::rows - 1) / C::rows, ng = size_t(w_gate ? 2 : 1) * kDim / C::cols;
    q.parallel_for(sycl::nd_range<2>{{mg, ng * C::threads}, {1, size_t(C::threads)}},
                   CommitKvKernel<C>{{w_kv, w_gate}, x, {y_kv, y_gate}, uint32_t(M)});
    return true;
}

// Card 4 sweep, cold DRAM, against matmul_f32_f32acc: kv + gate 2.3x at 16 rows, 3.5-3.8x at 17 .. 32, 2.7x at 64, 2.2x at 128,
// 1.35x at 512; kv alone 1.9x, 3.1-3.4x, 2.2x, 1.8x, 1.3x. Only S moves the bits, so a row has the same ones at 16 .. 64 rows.
inline constexpr int kKvMinM = 16, kKvMaxM = 512;

// y_kv = x * w_kv^T and, with w_gate, y_gate = x * w_gate^T. False: nothing was submitted.
[[nodiscard]] inline bool try_commit_kv(sycl::queue& q, const float* w_kv, const float* w_gate, const float* x, float* y_kv,
                                        float* y_gate, int M) {
    if (M < kKvMinM || M > kKvMaxM) return false;
    const auto go = [&]<class C>(C) { return launch_commit_kv<C>(q, w_kv, w_gate, x, y_kv, y_gate, M); };
    if (M <= 32) return go(KvConfig<2, 2, 1, 1, 16>{});
    if (M <= (w_gate ? 64 : 128)) return go(KvConfig<2, 4, 1, 1, 16>{});
    if (w_gate) return go(KvConfig<4, 4, 1, 1, 8>{});
    return go(KvConfig<2, 4, 4, 1, 8>{});
}
#endif // !B70_XE_LPG

} // namespace b70::dsv41_commit_fast
#endif
