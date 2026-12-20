// Wave-24M CPU/sanitizer gate for Muse Glimmer 1.5 compact ring HostPrefixCache planning.
#define B70_SHARED_HOST_ONLY 1
#include "muse_glimmer_graph.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace b70;
using namespace b70::muse;

int main() {
    constexpr int kWin = 2048;
    constexpr int kCap = gemma4_ring::ring_cap(kWin);   // 4096
    constexpr int kRing = df2::ring;                    // 4096
    static_assert(kCap == 4096 && kRing == 4096);

    size_t checks = 0;

    // 1. Exhaustive SWA ring-slice checks across [0..10000] + key wrap boundaries.
    for (int pos = 0; pos <= 10000; ++pos) {
        const auto sp = hc_plan::plan_swa_slice(pos, kWin, kCap);
        const int want_rows = std::min(pos, kWin);
        const int want_row0 = pos - want_rows;
        assert(sp.rows == want_rows);
        assert(sp.row0 == want_row0);
        assert(sp.first >= 0 && sp.second >= 0);
        assert(sp.first + sp.second == sp.rows);
        if (sp.rows > 0) {
            assert(sp.s0 == want_row0 % kCap);
            assert(sp.s0 >= 0 && sp.s0 < kCap);
            assert(sp.s0 + sp.first <= kCap);
            assert(kCap + sp.s0 + sp.first <= 2 * kCap);
            if (sp.second > 0) {
                assert(sp.s0 + sp.first == kCap);
                assert(sp.second <= sp.s0);
                assert(kCap + sp.second <= 2 * kCap);
            }
            // Verify logical-to-physical mapping for first and last live rows.
            for (int off : {0, sp.rows - 1}) {
                const int logical = sp.row0 + off;
                const int phys = (off < sp.first) ? (sp.s0 + off) : (off - sp.first);
                assert(phys == logical % kCap);
                assert(phys + kCap == (logical % kCap) + kCap);
                ++checks;
            }
        }
        ++checks;
    }

    // Explicit boundary assertions for SWA wrap-around.
    {
        const auto a = hc_plan::plan_swa_slice(2047, kWin, kCap);
        assert(a.row0 == 0 && a.rows == 2047 && a.s0 == 0 && a.first == 2047 && a.second == 0);
        const auto b = hc_plan::plan_swa_slice(2048, kWin, kCap);
        assert(b.row0 == 0 && b.rows == 2048 && b.s0 == 0 && b.first == 2048 && b.second == 0);
        const auto c = hc_plan::plan_swa_slice(2049, kWin, kCap);
        assert(c.row0 == 1 && c.rows == 2048 && c.s0 == 1 && c.first == 2048 && c.second == 0);
        const auto d = hc_plan::plan_swa_slice(4096, kWin, kCap);
        assert(d.row0 == 2048 && d.rows == 2048 && d.s0 == 2048 && d.first == 2048 && d.second == 0);
        const auto e = hc_plan::plan_swa_slice(4097, kWin, kCap);
        assert(e.row0 == 2049 && e.rows == 2048 && e.s0 == 2049 && e.first == 2047 && e.second == 1);
        const auto f = hc_plan::plan_swa_slice(4352, kWin, kCap);
        assert(f.row0 == 2304 && f.rows == 2048 && f.s0 == 2304 && f.first == 1792 && f.second == 256);
        const auto g = hc_plan::plan_swa_slice(8192, kWin, kCap);
        assert(g.row0 == 6144 && g.rows == 2048 && g.s0 == 2048 && g.first == 2048 && g.second == 0);
        const auto h = hc_plan::plan_swa_slice(8193, kWin, kCap);
        assert(h.row0 == 6145 && h.rows == 2048 && h.s0 == 2049 && h.first == 2047 && h.second == 1);
        checks += 8;
    }

    // 2. DFlash-2 ring-slice checks across valid_from / skip boundaries.
    for (int pos : {0, 1, 2047, 2048, 2049, 4095, 4096, 4097, 4352, 4608, 8192, 8193, 10000}) {
        const std::vector<int> vfs = {0, std::max(0, pos - 2500), std::max(0, pos - 2048),
                                      std::max(0, pos - 128), std::max(0, pos - 1), pos};
        for (int vf : vfs) {
            const auto dp = hc_plan::plan_df2_slice(pos, vf, kWin, kRing);
            const int want_row0 = std::max(vf, pos - kWin);
            const int want_rows = pos - want_row0;
            assert(dp.row0 == want_row0 && dp.rows == want_rows);
            assert(dp.first + dp.second == dp.rows);
            if (dp.rows > 0) {
                assert(dp.s0 == (want_row0 & (kRing - 1)));
                assert(dp.s0 + dp.first <= kRing);
                for (int off : {0, dp.rows - 1}) {
                    const int logical = dp.row0 + off;
                    const int phys = (off < dp.first) ? (dp.s0 + off) : (off - dp.first);
                    assert(phys == (logical & (kRing - 1)));
                    ++checks;
                }
            }
            ++checks;
        }
    }

    // 3. Exact snapshot byte accounting (1x / 2x / 4x, FP16 vs Q8_0, with/without DFlash-2).
    ModelConfig cfg{};
    cfg.arch = "muse-glimmer";
    cfg.n_layers = 52;
    cfg.n_embd = 6656;
    cfg.n_ff = 19968;
    cfg.n_heads = 32;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 128;
    cfg.head_dim_swa = 128;
    cfg.swa_window = 2048;
    cfg.layer_is_swa.assign(52, true);
    for (int l = 3; l < 52; l += 4) cfg.layer_is_swa[l] = false; // 39 SWA + 13 full
    assert(std::count(cfg.layer_is_swa.begin(), cfg.layer_is_swa.end(), true) == 39);
    assert(std::count(cfg.layer_is_swa.begin(), cfg.layer_is_swa.end(), false) == 13);

    const Layout l1 = layout(cfg, 1, 0);
    const size_t tp1_f16_4k = hc_plan::rank_snapshot_bytes(cfg, l1, 4096, false, true, 2048);
    const size_t tp1_q8_4k = hc_plan::rank_snapshot_bytes(cfg, l1, 4096, true, true, 2048);
    // 39*2048*256*2*2 + 13*4096*256*2*2 + 5*2048*1024*2*2 = 81,788,928 + 54,525,952 + 41,943,040 = 178,257,920 (170 MiB)
    assert(tp1_f16_4k == 178257920u);
    assert(tp1_q8_4k < tp1_f16_4k);
    // Q8_0: 39*2048*(256+16)*2 + 13*4096*(256+16)*2 + 41,943,040 = 43,450,368 + 28,966,912 + 41,943,040 = 114,360,320 (~109.1 MiB)
    assert(tp1_q8_4k == 114360320u);
    // TP4 shards kv_dim_loc to 128 on every rank; target bytes halve per rank while total across 4 ranks doubles.
    const Layout l4 = layout(cfg, 4, 0);
    const size_t tp4_r0 = hc_plan::rank_snapshot_bytes(cfg, l4, 4096, false, false, 0);
    assert(tp4_r0 * 2u == hc_plan::rank_snapshot_bytes(cfg, l1, 4096, false, false, 0));
    checks += 4;

    // 4. HostPrefixCache contract checks: key isolation, sampling lookup_n=n-1, LRU eviction, next_tok guard.
    HostPrefixCache cache(true, 1024, 4);
    HostCacheKey k_ll{};
    k_ll.quality_mode = 0; k_ll.moe_top_k = 1; k_ll.has_df2 = true; k_ll.xebit4_int8 = true;
    HostCacheKey k_bal = k_ll; k_bal.quality_mode = 1;
    HostCacheKey k_q8 = k_bal; k_q8.q8_kv = true;
    HostCacheKey k_1p = k_bal; k_1p.bf16_wire = true;
    HostCacheKey k_tp4 = k_ll; k_tp4.moe_top_k = 4;

    auto make_entry = [](HostCacheKey key, std::vector<int32_t> toks, int32_t next, size_t bytes, int vf = 0) {
        HostCacheEntry e;
        e.key = key;
        e.tokens = std::move(toks);
        e.next_tok = next;
        e.df2_valid_from = vf;
        e.rank_blobs.resize(1);
        e.rank_blobs[0].resize(bytes);
        return e;
    };

    const std::vector<int32_t> p8 = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<int32_t> p12 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    assert(cache.prepare_slot(k_ll, p8.data(), p8.size(), 400, 99));
    assert(cache.insert(make_entry(k_ll, p8, 99, 400, 2)));
    // Exact greedy hit returns next_tok=99 and df2_valid_from=2.
    const HostCacheEntry* h1 = cache.find_longest_prefix(k_ll, p8.data(), p8.size(), true, false);
    assert(h1 && h1->tokens.size() == 8 && h1->next_tok == 99 && h1->df2_valid_from == 2);
    // Sampling uses lookup_n = n - 1, so p8 is not returned as exact match.
    assert(!cache.find_longest_prefix(k_ll, p8.data(), p8.size() - 1, true, true));
    // Extension hits p8 prefix.
    const HostCacheEntry* h2 = cache.find_longest_prefix(k_ll, p12.data(), p12.size(), true, false);
    assert(h2 && h2->tokens.size() == 8);
    // Key isolation across mode, Q8 KV, 1-plane, and TP count.
    for (const auto& other : {k_bal, k_q8, k_1p, k_tp4})
        assert(!cache.find_longest_prefix(other, p8.data(), p8.size(), false, true));
    // next_tok = -1 does not overwrite greedy next_tok=99.
    assert(!cache.prepare_slot(k_ll, p8.data(), p8.size(), 400, -1));
    assert(cache.find_longest_prefix(k_ll, p8.data(), p8.size(), false, false)->next_tok == 99);
    // Strict LRU eviction under 1024 B budget.
    assert(cache.insert(make_entry(k_bal, p8, -1, 400)));
    assert(cache.used_bytes() == 800);
    assert(cache.insert(make_entry(k_q8, p12, 77, 400)));
    assert(cache.used_bytes() == 800 && cache.evictions() == 1);
    assert(!cache.find_longest_prefix(k_ll, p8.data(), p8.size(), false, true));
    checks += 12;

    std::printf("HOST_W24M_HC_PASS checks=%zu tp1_f16_4k=%zu tp1_q8_4k=%zu\n", checks, tp1_f16_4k, tp1_q8_4k);
    return 0;
}
