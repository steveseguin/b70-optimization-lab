// Issue #312. Compare each local GQA lookup with its original, unsharded GGUF rows.
#include "dense_graph.hpp"

#include <cassert>
#include <numeric>
#include <span>

using b70::compute_tp_layout;

// MiniCPM5-2B at TP=4: ranks 0/1 read KV head 0, ranks 2/3 read head 1.
constexpr auto mini = compute_tp_layout(16, 2, 128, 4);
static_assert(mini && mini->h_local == 4 && mini->kv_local == 1 && mini->kv_rep == 2);
static_assert(mini->rows(0, false).k == 0 && mini->rows(1, false).k == 0);
static_assert(mini->rows(2, false).k == 128 && mini->rows(3, false).k == 128);
static_assert(mini->rows(3, true).k == 2176 && mini->rows(3, true).v == 2432);

// Give every weight row and bias element a distinct, exactly representable tag.
static std::vector<float> tags(int count, int first) {
    std::vector<float> v(count);
    std::iota(v.begin(), v.end(), first);
    return v;
}

static void check_layout(int heads, int kv_heads, int hd, int tp) {
    const auto layout = compute_tp_layout(heads, kv_heads, hd, tp);
    assert(layout);
    const auto& l = *layout;
    const int Q = heads * hd, K = kv_heads * hd;
    assert(l.h_local * tp == heads && l.q_dim_loc == l.h_local * hd);
    assert(l.kv_local * tp == kv_heads * l.kv_rep && l.kv_dim_loc == l.kv_local * hd);
    assert(l.kv_rep == (kv_heads < tp ? tp / kv_heads : 1));
    assert(l.h_local % l.kv_local == 0);

    const auto fused = tags(Q + 2 * K, 0);
    const auto wq = tags(Q, 0), wk = tags(K, Q), wv = tags(K, Q + K);
    const auto bq = tags(Q, -Q), bk = tags(K, -Q - K), bv = tags(K, -Q - 2 * K);
    for (int rank = 0; rank < tp; ++rank) {
        const auto split = l.rows(rank, false), packed = l.rows(rank, true);
        auto check = [&](const auto& weight, const auto& bias, int start, int packed_start,
                         int length, int local_head, int global_head) {
            assert(start >= 0 && start + length <= int(weight.size()));
            assert(packed_start >= 0 && packed_start + length <= int(fused.size()));
            const auto w = std::span(weight).subspan(start, length);
            const auto b = std::span(bias).subspan(start, length);
            const auto f = std::span(fused).subspan(packed_start, length);
            for (int i = 0; i < hd; ++i) {
                const int src = global_head * hd + i, dst = local_head * hd + i;
                assert(dst < length);
                assert(w[dst] == weight[src] && f[dst] == weight[src] && b[dst] == bias[src]);
            }
        };
        for (int q = 0; q < l.h_local; ++q) {
            const int global_q = rank * l.h_local + q;
            const int global_kv = global_q / (heads / kv_heads);
            const int local_kv = q / (l.h_local / l.kv_local);
            check(wq, bq, split.q, packed.q, l.q_dim_loc, q, global_q);
            check(wk, bk, split.k, packed.k, l.kv_dim_loc, local_kv, global_kv);
            check(wv, bv, split.v, packed.v, l.kv_dim_loc, local_kv, global_kv);
        }
    }
}

int main() {
    int layouts = 0, queries = 0;
    for (int tp : {1, 2, 4}) {
        for (int kv : {1, 2, 4, 8}) {
            for (int heads : {16, 24}) {
                for (int hd : {64, 128}) {
                    check_layout(heads, kv, hd, tp);
                    ++layouts;
                    queries += heads;
                }
            }
        }
    }
    assert(!compute_tp_layout(12, 3, 128, 4));  // integral GQA, uneven KV
    assert(!compute_tp_layout(6, 2, 128, 4));   // uneven Q
    assert(!compute_tp_layout(12, 2, 128, 3));  // uneven replication
    assert(!compute_tp_layout(12, 8, 128, 4));  // nonintegral GQA
    assert(!compute_tp_layout(16, 0, 128, 4));
    assert(!compute_tp_layout(16, 2, 128, 0));
    std::printf("Dense TP: %d layouts, %d query heads, 6 invalid cases PASS\n", layouts, queries);
}
