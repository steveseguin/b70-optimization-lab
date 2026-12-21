// Wave-25L Track A: host planner check for pack_dsv41_moe_meta split_wide (the <=2-row prefix at M = 9..64
// that the s32_bw GateUp plans consume). No kernels are instantiated or launched.
// Every plan must keep the base tile count, the <=4 bucket and the stride; the prefix must be exactly the
// tiles holding <=2 rows, ordered first; every hit must appear exactly once with its token, slot and weight;
// M <= 8 and M > 64 must be byte-identical to split_wide=false.
// icpx -fsycl -O1 -g -std=c++20 -fsanitize=address,undefined -fno-sanitize-recover=all
//      -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -I<kernel dirs>
//      arcane/tests/test_w25l_dsv41_moe_bw_cpu.cpp -o /mnt/fast-ai/tmp/w25l_a/moe_bw_cpu
#include "kernels/moe/xe2_dsv41_iquant_moe_dpas.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace dp = b70::dsv41_moe_dpas;
namespace d = dp::detail;
using Hit = b70::dsv41_ep::EpRankHit;
int checks = 0;

void check(bool ok, const char* message) {
    ++checks;
    if (!ok) throw std::runtime_error(message);
}

std::vector<Hit> routes(int m, int experts, int draw) {
    std::mt19937 rng(911 + 37 * m + draw);
    std::vector<Hit> hits;
    // Mostly 1-2 hit experts with a long tail (some > 16 to exercise stride 16 / multi-tile experts).
    const int heavy = int(rng() % 3);
    for (int t = 0; t < m; ++t) {
        const int k = 1 + int(rng() % 6);
        for (int i = 0; i < k; ++i) {
            int e = int(rng() % uint32_t(experts));
            if (heavy && (rng() % 4 == 0)) e = int(rng() % 3);
            hits.push_back({t, 0, e, 0.01f * float(1 + rng() % 97)});
        }
    }
    for (size_t j = 0; j < hits.size(); ++j) hits[j].slot_idx = int(j % b70::dsv41_ep::kTopK);
    return hits;
}

struct Tile { int exp, cnt; std::vector<int> tok, slot; std::vector<float> wt; };

std::vector<Tile> decode(const dp::Dsv41MoEDpasPreparedPlan& p, const b70::PageAlignedBuffer<uint8_t>& st) {
    std::vector<Tile> t(size_t(p.n_tiles));
    const int stride = p.stride();
    if (p.use_inline) {
        for (int u = 0; u < p.n_tiles; ++u) {
            const uint32_t ec = p.gu_inl.exp_cnt[u];
            check(ec == p.dn_inl.exp_cnt[u], "inline gu/dn exp_cnt agree");
            t[size_t(u)].exp = int(ec & 0xFFFFu);
            t[size_t(u)].cnt = int(ec >> 16u);
            for (int c = 0; c < t[size_t(u)].cnt; ++c) {
                const uint32_t ts = p.gu_inl.tok_slot[u * 8 + c];
                check(int(ts >> 16u) == int(p.dn_inl.slot[u * 8 + c]), "inline slot agree");
                t[size_t(u)].tok.push_back(int(ts & 0xFFFFu));
                t[size_t(u)].slot.push_back(int(ts >> 16u));
                t[size_t(u)].wt.push_back(p.dn_inl.wt[u * 8 + c]);
            }
        }
        return t;
    }
    const auto mo = d::compute_meta_offsets(p.n_tiles, stride);
    check(p.meta_bytes == mo.total && st.count >= mo.total, "meta extent");
    const auto* b = st.data();
    for (int u = 0; u < p.n_tiles; ++u) {
        auto& x = t[size_t(u)];
        std::memcpy(&x.exp, b + mo.exp + 4 * size_t(u), 4);
        std::memcpy(&x.cnt, b + mo.cnt + 4 * size_t(u), 4);
        check(x.cnt >= 1 && x.cnt <= stride, "tile count range");
        for (int c = 0; c < x.cnt; ++c) {
            int tok, slot; float wt;
            std::memcpy(&tok, b + mo.tok + 4 * (size_t(u) * stride + c), 4);
            std::memcpy(&slot, b + mo.slot + 4 * (size_t(u) * stride + c), 4);
            std::memcpy(&wt, b + mo.wt + 4 * (size_t(u) * stride + c), 4);
            x.tok.push_back(tok); x.slot.push_back(slot); x.wt.push_back(wt);
        }
    }
    return t;
}

void one(const std::vector<Hit>& hits, int m, int experts, bool allow_m16, bool split_small) {
    b70::PageAlignedBuffer<uint8_t> sa, sb;
    const int n = int(hits.size());
    const auto a = dp::pack_dsv41_moe_meta(hits.data(), n, m, experts, sa, allow_m16, split_small, false);
    const auto w = dp::pack_dsv41_moe_meta(hits.data(), n, m, experts, sb, allow_m16, split_small, true);
    check(a.n_tiles == w.n_tiles && a.n_tiles_le4 == w.n_tiles_le4 && a.n_tiles_9to16 == w.n_tiles_9to16 &&
          a.stride() == w.stride() && a.use_inline == w.use_inline && a.meta_bytes == w.meta_bytes &&
          a.min_tok == w.min_tok && a.max_tok == w.max_tok, "split_wide keeps the plan shape");
    const bool wide = m > 8 && m <= dp::kS32BwMaxM;
    if (!wide) {
        check(a.n_tiles_le2 == w.n_tiles_le2, "split_wide is a no-op outside M = 9..64");
        if (!a.use_inline) check(std::memcmp(sa.data(), sb.data(), a.meta_bytes) == 0, "no-op bytes");
        else check(std::memcmp(&a.gu_inl, &w.gu_inl, sizeof(a.gu_inl)) == 0 &&
                   std::memcmp(&a.dn_inl, &w.dn_inl, sizeof(a.dn_inl)) == 0, "no-op inline bytes");
    }
    const auto tiles = decode(w, sb);
    int le2 = 0;
    std::vector<int> seen(size_t(n), 0);
    for (int u = 0; u < w.n_tiles; ++u) {
        const auto& t = tiles[size_t(u)];
        check(t.exp >= 0 && t.exp < experts, "tile expert");
        if (wide || (split_small && m <= 8)) {
            check((t.cnt <= 2) == (u < w.n_tiles_le2), "prefix holds exactly the <=2-row tiles");
        }
        if (t.cnt <= 2) ++le2;
        check((t.cnt <= 4) == (u < w.n_tiles_le4), "<=4 bucket order");
        for (int c = 0; c < t.cnt; ++c) {
            const int j = t.slot[size_t(c)];
            check(j >= 0 && j < n && hits[size_t(j)].local_expert == t.exp &&
                  hits[size_t(j)].token_idx == t.tok[size_t(c)] && hits[size_t(j)].weight == t.wt[size_t(c)],
                  "hit identity");
            ++seen[size_t(j)];
        }
    }
    for (int s : seen) check(s == 1, "every hit exactly once");
    if (wide) check(w.n_tiles_le2 == le2, "prefix count");
}

void cpu() {
    for (int experts : {64, 43})
        for (int m : {1, 4, 8, 9, 16, 24, 32, 48, 64, 65, 96, 128})
            for (int draw = 0; draw < 48; ++draw) {
                const auto hits = routes(m, experts, draw);
                for (bool m16 : {false, true})
                    for (bool small : {false, true}) one(hits, m, experts, m16, small);
            }
    // The Wave-25K s32 histograms: 1-2 hit tiles are the prefix.
    for (int m : {16, 32, 64}) {
        std::vector<Hit> hits;
        auto add = [&](int count, int e0, int v) {
            for (int i = 0; i < count; ++i)
                for (int k = 0; k < v; ++k) hits.push_back({int(hits.size()) % m, 0, e0 + i, 0.25f});
        };
        if (m == 16) { add(12, 0, 1); add(2, 12, 2); }
        else if (m == 32) { add(19, 0, 1); add(3, 19, 2); add(1, 22, 3); add(1, 23, 4); }
        else { add(25, 0, 1); add(8, 25, 2); add(5, 33, 3); add(2, 38, 4); }
        b70::PageAlignedBuffer<uint8_t> st;
        const auto p = dp::pack_dsv41_moe_meta(hits.data(), int(hits.size()), m, 64, st, false, false, true);
        const int want = m == 16 ? 14 : (m == 32 ? 22 : 33);
        check(p.n_tiles_le2 == want, "s32 histogram prefix");
        std::printf("M=%d tiles=%d le2=%d le4=%d\n", m, p.n_tiles, p.n_tiles_le2, p.n_tiles_le4);
        one(hits, m, 64, false, false);
    }
    // Workspace default: s32_bw is caller-set only.
    { dp::Dsv41MoeDpasWorkspace ws; check(ws.s32_bw == 0, "workspace s32_bw default 0"); }
    std::printf("CPU checks=%d failures=0\n", checks);
}
} // namespace

int main() try {
    cpu();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
