#pragma once
// Host-only head partitioning shared by DenseGraph and MuseGlimmerGraph.
#include <algorithm>
#include <limits>
#include <optional>

namespace b70 {

struct DenseTpLayout {
    int h_local, kv_local, kv_rep;
    int q_dim_loc, kv_dim_loc;
    int q_dim_full, kv_dim_full;

    struct Rows { int q, k, v; };
    constexpr Rows rows(int rank, bool fused) const {
        // With replication, each GQA group spans kv_rep ranks of h_local consecutive Q heads.
        // All those ranks read identical K/V rows. A fused [Q; K; V] uses the original GGUF widths.
        const int kv_row_off = (rank / kv_rep) * kv_dim_loc;
        const int k = (fused ? q_dim_full : 0) + kv_row_off;
        return {rank * q_dim_loc, k, k + (fused ? kv_dim_full : 0)};
    }
};

constexpr std::optional<DenseTpLayout> compute_tp_layout(int heads, int kv_heads, int head_dim, int tp) {
    if (heads <= 0 || kv_heads <= 0 || head_dim <= 0 || tp <= 0 ||
        heads % kv_heads || heads % tp || (kv_heads % tp && tp % kv_heads) ||
        (heads + 2LL * kv_heads) > std::numeric_limits<int>::max() / head_dim)
        return std::nullopt;
    const int h_local = heads / tp;
    const int kv_local = std::max(1, kv_heads / tp);
    const int kv_rep = std::max(1, tp / kv_heads);
    return DenseTpLayout{h_local, kv_local, kv_rep, h_local * head_dim, kv_local * head_dim,
                         heads * head_dim, kv_heads * head_dim};
}

} // namespace b70
