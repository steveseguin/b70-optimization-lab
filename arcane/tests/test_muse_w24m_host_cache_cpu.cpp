// Wave-24M CPU/sanitizer gate for Muse Glimmer 1.5 compact ring HostPrefixCache planning.
#define B70_SHARED_HOST_ONLY 1
#include "muse_glimmer_graph.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace b70;
using namespace b70::muse;

namespace {

struct SimSpan {
    size_t dev_off = 0;    // byte offset in simulated (guard-banded) device arena
    size_t host_off = 0;   // byte offset in host rank blob
    size_t bytes = 0;
};

// Deferred-copy DMA model: q.memcpy only queues work; bytes move on event wait. This makes
// slot reuse without waiting, or reading a staging slot before its DMA completes, fail deterministically.
struct SimDma {
    const std::vector<SimSpan>* pieces = nullptr;
    std::vector<uint8_t>* dev = nullptr;
    uint8_t* stage[2] = {nullptr, nullptr};
    size_t stage_cap = 0;
    bool d2h = true;
    bool busy[2] = {false, false};
    std::vector<hc_plan::HcStageSlice> jobs[2];
    size_t waits = 0;

    void submit(const hc_plan::HcStagePlan& plan, size_t ci, int s) {
        assert(s == 0 || s == 1);
        assert(!busy[s]);
        const auto& ch = plan.chunks[ci];
        jobs[s].assign(plan.slices.begin() + std::ptrdiff_t(ch.first_slice),
                       plan.slices.begin() + std::ptrdiff_t(ch.first_slice + ch.slice_count));
        busy[s] = true;
    }

    void wait(int s) {
        assert(s == 0 || s == 1);
        if (!busy[s]) return;
        for (const auto& sl : jobs[s]) {
            const size_t dev_off = (*pieces)[sl.piece].dev_off + sl.piece_off;
            assert(dev_off <= dev->size() && sl.bytes <= dev->size() - dev_off);
            assert(sl.stage_off <= stage_cap && sl.bytes <= stage_cap - sl.stage_off);
            if (d2h)
                std::memcpy(stage[s] + sl.stage_off, dev->data() + dev_off, sl.bytes);
            else
                std::memcpy(dev->data() + dev_off, stage[s] + sl.stage_off, sl.bytes);
        }
        jobs[s].clear();
        busy[s] = false;
        ++waits;
    }
};

uint64_t test_rng(uint64_t& state) noexcept {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 0x2545f4914f6cdd1dull;
}

std::vector<uint8_t> random_bytes(size_t n, uint64_t seed) {
    std::vector<uint8_t> out(n);
    uint64_t st = seed ? seed : 1;
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(test_rng(st) & 0xffu);
    return out;
}

// Build guard-banded scattered device offsets and contiguous snapshot host offsets.
std::vector<SimSpan> make_scattered_pieces(const std::vector<size_t>& sizes, size_t guard_bytes) {
    std::vector<SimSpan> out;
    out.reserve(sizes.size());
    size_t dev_off = guard_bytes, host_off = 0;
    for (size_t b : sizes) {
        out.push_back(SimSpan{dev_off, host_off, b});
        dev_off += b + guard_bytes;
        host_off += b;
    }
    return out;
}

size_t simulated_dev_arena_bytes(const std::vector<SimSpan>& pieces, size_t guard_bytes) {
    size_t end = guard_bytes;
    for (const auto& p : pieces)
        end = std::max(end, p.dev_off + p.bytes + guard_bytes);
    return end;
}

void check_plan_and_run_save(const std::vector<SimSpan>& pieces, size_t total_host, bool packed,
                             size_t capacity, size_t& checks, size_t& overlap_count) {
    const auto plan = packed ? hc_plan::make_packed_stage_plan(pieces, capacity)
                             : hc_plan::make_bulk_stage_plan(pieces, capacity);
    assert(hc_plan::validate_stage_plan(pieces, plan));
    ++checks;
    for (const auto& ch : plan.chunks) {
        assert(ch.bytes > 0 && ch.bytes <= capacity);
        assert(ch.slice_count > 0);
    }

    std::vector<uint8_t> dev = random_bytes(simulated_dev_arena_bytes(pieces, 4096), 0x9e3779b97f4a7c15ull);
    std::vector<uint8_t> expected_host(total_host, 0xee);
    for (const auto& p : pieces)
        std::memcpy(expected_host.data() + p.host_off, dev.data() + p.dev_off, p.bytes);
    std::vector<uint8_t> host(total_host, 0xee);
    std::vector<uint8_t> st0(capacity, 0x5a), st1(capacity, 0x5a);

    SimDma dma{&pieces, &dev, {st0.data(), st1.data()}, capacity, true, {}, {}, 0};
    size_t next_drain = 0;
    overlap_count = 0;
    auto drain_one = [&](size_t k) {
        const int ps = int(k & 1u);
        dma.wait(ps);
        assert(!dma.busy[ps]);
        const bool other_in_flight = dma.busy[ps ^ 1];
        hc_plan::stage_chunk_to_host(plan, k, dma.stage[ps], capacity, pieces, host.data(), host.size());
        if (other_in_flight) ++overlap_count;
        ++checks;
    };
    for (size_t ci = 0; ci < plan.chunks.size(); ++ci) {
        const int s = int(ci & 1u);
        dma.wait(s);   // slot s must be idle before DMA overwrites it (mirrors production)
        assert(!dma.busy[s]);
        dma.submit(plan, ci, s);
        while (next_drain < ci) { drain_one(next_drain); ++next_drain; }
    }
    while (next_drain < plan.chunks.size()) { drain_one(next_drain); ++next_drain; }
    assert(!dma.busy[0] && !dma.busy[1]);
    assert(host == expected_host);   // 0-ULP byte exact including any untouched bytes
    assert(std::memcmp(host.data(), expected_host.data(), total_host) == 0);
    checks += 3;
    if (plan.chunks.size() >= 2) {
        assert(overlap_count > 0);
        assert(dma.waits >= 2);
        ++checks;
    }
}

void check_plan_and_run_restore(const std::vector<SimSpan>& pieces, size_t total_host, bool packed,
                                size_t capacity, size_t& checks, size_t& overlap_count) {
    const auto plan = packed ? hc_plan::make_packed_stage_plan(pieces, capacity)
                             : hc_plan::make_bulk_stage_plan(pieces, capacity);
    assert(hc_plan::validate_stage_plan(pieces, plan));
    ++checks;

    const std::vector<uint8_t> host_src = random_bytes(total_host, 0x123456789abcdef0ull);
    const std::vector<uint8_t> dev_init(simulated_dev_arena_bytes(pieces, 4096), 0xd3);
    std::vector<uint8_t> expected_dev = dev_init;
    for (const auto& p : pieces)
        std::memcpy(expected_dev.data() + p.dev_off, host_src.data() + p.host_off, p.bytes);
    std::vector<uint8_t> dev = dev_init;
    std::vector<uint8_t> st0(capacity, 0x5a), st1(capacity, 0x5a);

    SimDma dma{&pieces, &dev, {st0.data(), st1.data()}, capacity, false, {}, {}, 0};
    size_t overlap = 0;
    for (size_t ci = 0; ci < plan.chunks.size(); ++ci) {
        const int s = int(ci & 1u);
        dma.wait(s);   // H2D DMA from chunk ci-2 on slot s must finish before CPU overwrites stg[s]
        assert(!dma.busy[s]);
        const bool prior_dma_in_flight = dma.busy[s ^ 1];
        hc_plan::stage_chunk_from_host(plan, ci, dma.stage[s], capacity, pieces, host_src.data(), host_src.size());
        if (prior_dma_in_flight) ++overlap;
        dma.submit(plan, ci, s);   // deferred DMA reads stg[s] later, overlapping next CPU gather
        ++checks;
    }
    dma.wait(0);
    dma.wait(1);
    assert(!dma.busy[0] && !dma.busy[1]);
    assert(dev == expected_dev);
    assert(std::memcmp(dev.data(), expected_dev.data(), dev.size()) == 0);
    overlap_count = overlap;
    checks += 4;
}

template <class F>
bool throws_logic(F&& fn) {
    try { fn(); } catch (const std::logic_error&) { return true; } catch (...) { return false; }
    return false;
}
template <class F>
bool throws_invalid(F&& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
    return false;
}
template <class F>
bool throws_overflow(F&& fn) {
    try { fn(); } catch (const std::overflow_error&) { return true; } catch (...) { return false; }
    return false;
}

} // namespace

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

    // 5. Wave-2AH: 131K / 262K / 512K / 1M rank_snapshot_bytes & kv_bytes overflow-free exactness.
    static_assert(sizeof(size_t) >= 8, "64-bit byte arithmetic required");
    auto pair_bytes_ref = [](size_t rows, size_t kv_dim, bool q8_layer) -> size_t {
        const size_t elems = rows * kv_dim;
        const size_t per_side = q8_layer ? (elems + (elems / 32) * sizeof(uint16_t)) : (elems * sizeof(uint16_t));
        return 2 * per_side;
    };
    auto snapshot_ref = [&](const Layout& sh, int pos, bool q8, bool hyb, int df2_rows) -> size_t {
        size_t total = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool swa = cfg.layer_is_swa.at(size_t(l));
            const size_t rows = swa ? std::min<size_t>(size_t(pos), size_t(cfg.swa_window)) : size_t(pos);
            const bool lq8 = q8 && (hyb ? !swa : true);
            total += pair_bytes_ref(rows, size_t(sh.heads.kv_dim_loc), lq8);
        }
        if (df2_rows > 0)
            total += size_t(df2::layers) * 2u * size_t(df2_rows) * size_t(df2::kv_dim) * sizeof(uint16_t);
        return total;
    };
    auto kv_ref = [&](const Layout& sh, int ctx, bool q8, bool hyb) -> size_t {
        size_t total = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool swa = cfg.layer_is_swa.at(size_t(l));
            const size_t rows = swa ? size_t(2 * gemma4_ring::ring_cap(kWin)) : size_t(ctx);
            const bool lq8 = q8 && (hyb ? !swa : true);
            total += pair_bytes_ref(rows, size_t(sh.heads.kv_dim_loc), lq8);
        }
        return total;
    };
    assert(size_t(2 * gemma4_ring::ring_cap(kWin)) == 8192);
    assert(size_t(df2::layers) * 2u * 2048u * size_t(df2::kv_dim) * sizeof(uint16_t) == 41943040u);

    constexpr int kLongPos[4] = {131072, 262144, 524288, 1048576};
    constexpr size_t kExpSnap[3][4] = {
        {1826619392ull, 3571449856ull, 7061110784ull, 14040432640ull},
        {970391552ull, 1897332736ull, 3751215104ull, 7458979840ull},
        {1008730112ull, 1935671296ull, 3789553664ull, 7497318400ull},
    };
    constexpr size_t kExpKv[3][4] = {
        {2071986176ull, 3816816640ull, 7306477568ull, 14285799424ull},
        {1100742656ull, 2027683840ull, 3881566208ull, 7589330944ull},
        {1254096896ull, 2181038080ull, 4034920448ull, 7742685184ull},
    };
    for (int mi = 0; mi < 3; ++mi) {
        const bool q8 = (mi != 0), hyb = (mi == 2);
        for (int pi = 0; pi < 4; ++pi) {
            const int pos = kLongPos[pi];
            const size_t snap = hc_plan::rank_snapshot_bytes(cfg, l1, pos, q8, false, 0, hyb);
            const size_t kvb = kv_bytes(cfg, l1, pos, q8, hyb);
            assert(snap == kExpSnap[mi][pi]);
            assert(snap == snapshot_ref(l1, pos, q8, hyb, 0));
            assert(kvb == kExpKv[mi][pi]);
            assert(kvb == kv_ref(l1, pos, q8, hyb));
            assert(kvb > snap);
            assert(hc_plan::rank_snapshot_bytes(cfg, l1, pos, q8, true, 2048, hyb) == snap + 41943040u);
            checks += 6;
        }
        for (int tp : {1, 2, 4}) {
            for (int r = 0; r < tp; ++r) {
                const Layout sh = layout(cfg, tp, r);
                for (int pos : {1, 2047, 2048, 2049, 131072, 1048576}) {
                    assert(hc_plan::rank_snapshot_bytes(cfg, sh, pos, q8, false, 0, hyb) ==
                           snapshot_ref(sh, pos, q8, hyb, 0));
                    assert(kv_bytes(cfg, sh, pos, q8, hyb) == kv_ref(sh, pos, q8, hyb));
                    checks += 2;
                }
            }
        }
    }
    // 1M > 512K > 262K > 131K for every KV format; kv_bytes(tp1, 131K Q8 hybrid) is 1196 MiB (1.168 GiB) > 1024 MiB.
    for (int mi = 0; mi < 3; ++mi)
        assert(hc_plan::rank_snapshot_bytes(cfg, l1, kLongPos[0], mi != 0, false, 0, mi == 2) <
               hc_plan::rank_snapshot_bytes(cfg, l1, kLongPos[1], mi != 0, false, 0, mi == 2) &&
               hc_plan::rank_snapshot_bytes(cfg, l1, kLongPos[1], mi != 0, false, 0, mi == 2) <
               hc_plan::rank_snapshot_bytes(cfg, l1, kLongPos[2], mi != 0, false, 0, mi == 2) &&
               hc_plan::rank_snapshot_bytes(cfg, l1, kLongPos[2], mi != 0, false, 0, mi == 2) <
               hc_plan::rank_snapshot_bytes(cfg, l1, kLongPos[3], mi != 0, false, 0, mi == 2));
    assert(kv_bytes(cfg, l1, 131072, true, true) == size_t(1196) << 20);
    assert(throws_invalid([&] { (void)hc_plan::rank_snapshot_bytes(cfg, l1, -1, false); }));
    assert(throws_overflow([&] { (void)kv_pair_bytes(std::numeric_limits<size_t>::max(), false); }));
    assert(throws_overflow([&] { (void)kv_pair_bytes(std::numeric_limits<size_t>::max() / 2u, true); }));
    {
        // Oversize budget skip: test actual rank_snapshot_bytes boundary (962 MiB hybrid Q8 at 131K vs 1024 MiB & 512 MiB).
        const size_t snap_need = hc_plan::rank_snapshot_bytes(cfg, l1, 131072, true, false, 0, true);
        const size_t df2_full = hc_plan::df2_snapshot_bytes(muse::df2::window);
        assert(snap_need < (size_t(1024) << 20));
        HostPrefixCache oc_fit(true, size_t(1024) << 20, 1);
        assert(oc_fit.prepare_slot(k_ll, p12.data(), p12.size(), snap_need, 1));
        HostPrefixCache oc(true, size_t(1024) << 20, 1);
        assert(!oc.prepare_slot(k_ll, p12.data(), p12.size(), snap_need + df2_full + (size_t(64) << 20), 1));
        assert(oc.skips_oversize() == 1 && oc.entry_count() == 0 && oc.used_bytes() == 0);
        checks += 4;
    }
    checks += 9;

    // 6. vision_epoch packing in bits [2..31], wrap skipping 0, text-only survival and stale image miss.
    using hc_plan::key_bits;
    assert(hc_plan::next_vision_epoch(0u) == 1u);
    assert(hc_plan::next_vision_epoch(1u) == 2u);
    assert(hc_plan::next_vision_epoch(hc_plan::kVisionEpochMax - 1u) == hc_plan::kVisionEpochMax);
    assert(hc_plan::next_vision_epoch(hc_plan::kVisionEpochMax) == 1u);
    assert(hc_plan::next_vision_epoch(0xffffffffu) == 1u);
    for (uint32_t base_low = 0; base_low < 4; ++base_low) {
        for (uint32_t ep : {0u, 1u, 2u, 0x12345678u, hc_plan::kVisionEpochMax}) {
            const int32_t w = hc_plan::with_vision_epoch(int32_t(base_low) | int32_t(0xfffffff0u), ep);
            assert((uint32_t(w) & 3u) == base_low);
            assert(hc_plan::vision_epoch_from_wire(w) == ep);
            assert((uint32_t(w) >> 2) == ep);
            const int32_t kb = key_bits((base_low & 1u) != 0, (base_low & 2u) != 0, ep);
            assert((uint32_t(kb) & 3u) == base_low);
            assert(hc_plan::vision_epoch_from_wire(kb) == ep);
            assert((uint32_t(kb) & ~3u) == ((ep << 2) & ~3u));
            checks += 5;
        }
    }
    assert(key_bits(true, false, hc_plan::kVisionEpochMax) < 0);   // bit 31 sits inside epoch field; key equality is exact

    {
        auto k_ep = [](uint32_t ep) {
            HostCacheKey k{};
            k.quality_mode = 0; k.moe_top_k = 1;
            k.decode_wire_req = key_bits(false, false, ep);
            return k;
        };
        HostPrefixCache vc(true, size_t(1) << 20, 1);
        const std::vector<int32_t> t_text = {10, 11, 12, 13, 14, 15};
        const std::vector<int32_t> t_img = {10, 11, 12, hc_plan::kPictureTokenId0, hc_plan::kPictureTokenId0 + 1, 13};
        const uint32_t ep1 = 1u, ep2 = hc_plan::next_vision_epoch(ep1);
        assert(ep2 == 2u && ep2 != 0u);
        assert(vc.insert(make_entry(k_ep(0), t_text, 77, 64)));
        assert(vc.insert(make_entry(k_ep(ep1), t_img, 88, 64)));
        // Projector bump does not clear HC: text-only prefix still hits and both entries remain cached.
        const HostCacheEntry* th = vc.find_longest_prefix(k_ep(0), t_text.data(), t_text.size(), true, false);
        assert(th && th->next_tok == 77 && vc.entry_count() == 2 && vc.evictions() == 0);
        // Stale image-bearing entry (epoch 1) never hits under the new projector epoch (epoch 2).
        assert(!vc.find_longest_prefix(k_ep(ep2), t_img.data(), t_img.size(), true, true));
        assert(vc.find_longest_prefix(k_ep(ep1), t_img.data(), t_img.size(), false, true) != nullptr);

        // Image lookup misses (or best_len <= first_img) -> text-only fallback on tokens[0..first_img).
        assert(hc_plan::first_picture_token(t_img.data(), t_img.size()) == 3u);
        assert(!hc_plan::hc_image_hit_usable(3u, 3u));
        assert(!hc_plan::hc_image_hit_usable(2u, 3u));
        assert(hc_plan::hc_image_hit_usable(4u, 3u));
        HostPrefixCache fc(true, size_t(1) << 20, 1);
        const std::vector<int32_t> t_pre3 = {10, 11, 12};
        assert(fc.insert(make_entry(k_ep(0), t_pre3, -1, 32)));
        assert(!fc.find_longest_prefix(k_ep(ep1), t_img.data(), t_img.size(), true, true));
        assert(!fc.find_longest_prefix(k_ep(0), t_img.data(), 3, true, /*allow_exact=*/false));
        const auto fb = hc_plan::plan_hc_text_fallback(/*lookup_n=*/6, /*first_img=*/3, /*prompt_n=*/6,
                                                       /*sampling=*/false, /*have_image_hit=*/false);
        assert(fb.use_text && fb.text_n == 3 && fb.allow_exact_without_next);
        const HostCacheEntry* fhit = fc.find_longest_prefix(k_ep(0), t_img.data(), fb.text_n, true,
                                                            fb.allow_exact_without_next);
        assert(fhit && fhit->tokens.size() == 3);
        const auto fb_h = hc_plan::plan_hc_text_fallback(6, 6, 10, false, true);
        assert(!fb_h.use_text);
        const auto fb_greedy_text = hc_plan::plan_hc_text_fallback(10, 10, 10, false, false);
        assert(fb_greedy_text.use_text && fb_greedy_text.text_n == 10 && !fb_greedy_text.allow_exact_without_next);
        const auto fb_last_pic_samp = hc_plan::plan_hc_text_fallback(9, 9, 10, true, false);
        assert(fb_last_pic_samp.use_text && fb_last_pic_samp.text_n == 9 && fb_last_pic_samp.allow_exact_without_next);
        checks += 14;
    }

    // 7. sanitize_lookup_token range guard [kPictureId0, 1<<30): evicted picture IDs still sanitize.
    {
        const int32_t p0 = hc_plan::kPictureTokenId0;
        assert(p0 == (1 << 29));
        for (int32_t t : {-1, 0, 1, int32_t(cfg.vocab_size), p0 - 1, (1 << 30), (1 << 30) + 1, INT32_MAX})
            assert(hc_plan::sanitize_lookup_token(t) == t && !hc_plan::is_picture_token_range(t));
        for (int32_t t : {p0, p0 + 1, p0 + 999999, (1 << 30) - 1})
            assert(hc_plan::sanitize_lookup_token(t) == -1 && hc_plan::is_picture_token_range(t));
        size_t range_hits = 0;
        for (int32_t t = p0 - 1000; t < p0 + 1000; ++t) {
            const bool in_range = (t >= p0 && t < (1 << 30));
            assert(hc_plan::is_picture_token_range(t) == in_range);
            assert(hc_plan::sanitize_lookup_token(t) == (in_range ? -1 : t));
            if (in_range) ++range_hits;
        }
        // A history mixing live text and an evicted picture ID (not in any residency map) sanitizes cleanly.
        const std::vector<int32_t> mixed = {11, p0 + 4242, 12, (1 << 30) + 3, 13};
        std::vector<int32_t> clean;
        for (int32_t t : mixed) clean.push_back(hc_plan::sanitize_lookup_token(t));
        const std::vector<int32_t> want_clean = {11, -1, 12, (1 << 30) + 3, 13};
        assert(clean == want_clean);
        assert(hc_plan::first_picture_token(mixed.data(), mixed.size()) == 1u);
        const std::vector<int32_t> all_text = {1, 2, 3};
        assert(hc_plan::first_picture_token(all_text.data(), all_text.size()) == all_text.size());
        assert(hc_plan::first_picture_token(nullptr, 0) == 0);
        checks += range_hits + 16;
    }

    // 8. Staging packer/batcher bounds and byte-exact simulated double-buffer DMA roundtrip.
    {
        // Default 32 MiB capacity: realistic SWA Q8 planes (39 layers x 4 planes incl. 32 KiB scale planes).
        std::vector<size_t> swa_q8_sizes;
        for (int l = 0; l < 39; ++l) {
            swa_q8_sizes.push_back(size_t(2048) * 256u);                  // 512 KiB Q8 codes plane
            swa_q8_sizes.push_back(size_t(2048) * 8u * sizeof(uint16_t)); // 32 KiB Q8 scale plane
            swa_q8_sizes.push_back(size_t(2048) * 256u);
            swa_q8_sizes.push_back(size_t(2048) * 8u * sizeof(uint16_t));
        }
        const auto swa_q8_spans = make_scattered_pieces(swa_q8_sizes, 4096);
        const auto swa_q8_plan = hc_plan::make_packed_stage_plan(swa_q8_spans);
        assert(hc_plan::validate_stage_plan(swa_q8_spans, swa_q8_plan));
        assert(swa_q8_plan.chunks.size() == 2u);   // 41.4 MiB -> 32 MiB full chunk + 9.4 MiB tail chunk
        assert(swa_q8_plan.chunks[0].bytes == hc_plan::kHcStageBytes);
        assert(swa_q8_plan.chunks[0].slice_count > 50u);   // batched many SWA planes per chunk/wait
        assert(swa_q8_plan.chunks[1].bytes < hc_plan::kHcStageBytes);

        // SWA F16 2 planes/layer plan: 78 MiB -> 3 packed chunks, 32 one-MiB slices in each full chunk.
        std::vector<size_t> swa_f16_sizes(39u * 2u, size_t(2048) * 512u);
        const auto swa_f16_spans = make_scattered_pieces(swa_f16_sizes, 4096);
        const auto swa_f16_plan = hc_plan::make_packed_stage_plan(swa_f16_spans);
        assert(hc_plan::validate_stage_plan(swa_f16_spans, swa_f16_plan));
        assert(swa_f16_plan.chunks.size() == 3u && swa_f16_plan.chunks[0].slice_count == 32u);
        checks += 8;

        size_t overlap = 0;
        check_plan_and_run_save(swa_q8_spans, 43450368u, true, hc_plan::kHcStageBytes, checks, overlap);
        assert(overlap > 0);
        check_plan_and_run_restore(swa_q8_spans, 43450368u, true, hc_plan::kHcStageBytes, checks, overlap);
        assert(overlap > 0);
        check_plan_and_run_save(swa_f16_spans, 81788928u, true, hc_plan::kHcStageBytes, checks, overlap);
        assert(overlap > 0);
        check_plan_and_run_restore(swa_f16_spans, 81788928u, true, hc_plan::kHcStageBytes, checks, overlap);
        assert(overlap > 0);

        // Multi-chunk global bulk planes + exact tail remainders at default 32 MiB slot capacity.
        const std::vector<size_t> bulk_sizes = {hc_plan::kHcStageBytes + 17u,
                                                size_t(7) * 1024 * 1024 + 3u,
                                                size_t(33) * 1024 * 1024 + 1u};
        const auto bulk_spans = make_scattered_pieces(bulk_sizes, 8192);
        const auto bulk_plan = hc_plan::make_bulk_stage_plan(bulk_spans);
        assert(hc_plan::validate_stage_plan(bulk_spans, bulk_plan));
        assert(bulk_plan.chunks.size() == 5u);
        assert(bulk_plan.slices[bulk_plan.chunks[1].first_slice].bytes == 17u);
        assert(bulk_plan.slices[bulk_plan.chunks[4].first_slice].bytes == size_t(1024 * 1024) + 1u);
        size_t bulk_host_bytes = 0;
        for (size_t b : bulk_sizes) bulk_host_bytes += b;
        check_plan_and_run_save(bulk_spans, bulk_host_bytes, false, hc_plan::kHcStageBytes, checks, overlap);
        assert(overlap > 0);
        check_plan_and_run_restore(bulk_spans, bulk_host_bytes, false, hc_plan::kHcStageBytes, checks, overlap);
        assert(overlap > 0);
        checks += 5;

        // Planner-only full-context global plane chunking at 131K..1M (no giant allocations).
        for (int pos : kLongPos) {
            std::vector<SimSpan> g_spans;
            size_t hoff = 0;
            size_t want_chunks = 0;
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (cfg.layer_is_swa[size_t(l)]) continue;
                const size_t plane_bytes = size_t(pos) * 256u * sizeof(uint16_t);
                for (int kv = 0; kv < 2; ++kv) {
                    g_spans.push_back(SimSpan{0, hoff, plane_bytes});
                    hoff += plane_bytes;
                    want_chunks += (plane_bytes + hc_plan::kHcStageBytes - 1u) / hc_plan::kHcStageBytes;
                }
            }
            const auto gp = hc_plan::make_bulk_stage_plan(g_spans);
            assert(hc_plan::validate_stage_plan(g_spans, gp));
            assert(gp.chunks.size() == want_chunks);
            assert(gp.slices.size() == want_chunks);
            for (const auto& ch : gp.chunks)
                assert(ch.slice_count == 1 && gp.slices[ch.first_slice].stage_off == 0 && ch.bytes <= hc_plan::kHcStageBytes);
            checks += want_chunks + 2;
        }

        // Small custom capacities: odd sizes, piece splitting across chunks, random tail remainders.
        uint64_t rs = 0xdeadbeef12345678ull;
        std::vector<size_t> odd_sizes;
        for (int i = 0; i < 48; ++i) odd_sizes.push_back(size_t(test_rng(rs) % 700u) + 1u);
        odd_sizes.push_back(1u);
        odd_sizes.push_back(0u);   // zero-byte spans are skipped cleanly
        size_t odd_total = 0;
        for (size_t b : odd_sizes) odd_total += b;
        for (size_t cap : {size_t(7), size_t(64), size_t(4096)}) {
            const auto spans = make_scattered_pieces(odd_sizes, 128);
            check_plan_and_run_save(spans, odd_total, true, cap, checks, overlap);
            check_plan_and_run_restore(spans, odd_total, true, cap, checks, overlap);
            check_plan_and_run_save(spans, odd_total, false, cap, checks, overlap);
            check_plan_and_run_restore(spans, odd_total, false, cap, checks, overlap);
        }

        // Planner & runtime slice bounds guards.
        assert(throws_invalid([&] { (void)hc_plan::make_bulk_stage_plan(swa_q8_spans, 0); }));
        assert(throws_invalid([&] { (void)hc_plan::make_packed_stage_plan(swa_q8_spans, 0); }));
        std::vector<SimSpan> ovf_span = {{0, std::numeric_limits<size_t>::max() - 4u, 10u}};
        assert(throws_overflow([&] { (void)hc_plan::make_bulk_stage_plan(ovf_span, 64); }));
        assert(throws_overflow([&] { (void)hc_plan::make_packed_stage_plan(ovf_span, 64); }));
        {
            const std::vector<SimSpan> sp = {{0, 0, 40}, {0, 40, 50}, {0, 90, 20}};
            const auto base_plan = hc_plan::make_packed_stage_plan(sp, 64);
            assert(hc_plan::validate_stage_plan(sp, base_plan));
            std::vector<uint8_t> host(110, 0x33), dev_dummy(64, 0x44), st(64, 0x55);
            (void)dev_dummy;
            // Cross chunk capacity in stage_off/bytes.
            auto bad = base_plan;
            bad.slices[0].stage_off = 62;
            bad.slices[0].bytes = 4;
            assert(!hc_plan::validate_stage_plan(sp, bad));
            assert(throws_logic([&] { hc_plan::stage_chunk_from_host(bad, 0, st.data(), 64, sp, host.data(), 110); }));
            assert(throws_logic([&] { hc_plan::stage_chunk_to_host(bad, 0, st.data(), 64, sp, host.data(), 110); }));
            // Host blob overrun.
            bad = base_plan;
            bad.slices[bad.chunks[0].first_slice].host_off = 100;
            bad.slices[bad.chunks[0].first_slice].bytes = 20;
            assert(!hc_plan::validate_stage_plan(sp, bad));
            assert(throws_logic([&] { hc_plan::stage_chunk_from_host(bad, 0, st.data(), 64, sp, host.data(), 110); }));
            // Piece index out of range and undersized physical staging buffer.
            bad = base_plan;
            bad.slices[0].piece = sp.size();
            assert(!hc_plan::validate_stage_plan(sp, bad));
            assert(throws_logic([&] { hc_plan::stage_chunk_to_host(bad, 0, st.data(), 64, sp, host.data(), 110); }));
            assert(throws_logic([&] { hc_plan::stage_chunk_from_host(base_plan, base_plan.chunks.size(), st.data(), 64, sp, host.data(), 110); }));
            assert(throws_logic([&] { hc_plan::stage_chunk_from_host(base_plan, 0, st.data(), 32, sp, host.data(), 110); }));
            checks += 10;
        }
        checks += 12;
    }

    std::printf("HOST_W24M_HC_PASS checks=%zu tp1_f16_4k=%zu tp1_q8_4k=%zu\n", checks, tp1_f16_4k, tp1_q8_4k);
    std::printf("W2AH_TRACKB_CPU_PASS checks=%zu stage_chunk_bytes=%zu\n", checks, hc_plan::kHcStageBytes);
    return 0;
}
