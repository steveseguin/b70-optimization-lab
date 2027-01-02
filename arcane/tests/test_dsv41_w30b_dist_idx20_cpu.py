#!/usr/bin/env python3
"""Wave-30B CPU contract gate for distributed source-20 index selection (#637).

Extracts the pure host-C++ pieces of Track A verbatim from
arcane/include/runtime/dsv41_ep.hpp, arcane/src/models/deepseek41_graph.hpp and
arcane/include/kernels/attention/xe2_dsv41_attn.hpp, compiles them once with
g++ -std=c++20 -O2 -fsanitize=address,undefined -Werror, and checks:

1. plan_dist_idx20 partition (M=288/289/511/512 -> 96/96/96, 97/96/96,
   171/170/170, 171/171/170), M=287 inactive, every guard rejection
   (M > max_M, commit_rows < 0 or > mirror_chunk_rows, ratio != 1, verify_tree,
   wide_step, !is_cand20, !p2p_ok, !mirrors_45, !enabled, pos0 < 0, pos0 overflow),
   the kb0 == kb2 cutoff (pos0 + m1 = 16376 inactive vs 16377 active with
   kb=2048, kr=512), and a 0-ULP smallest-ID tie-break simulation at
   pos0=16300, M=512 (shard 0 end=16471, 2059 >= 2048 blocks vs end_2=16812)
   using the verbatim detail::key(neg_inf, id).
2. Mock-IPC routing executing the verbatim can_dist_idx20(), scatter_source20_idx(),
   allgather_source20_idx() and overlap/phase guards over simulated rank 3/4/5
   exchange buffers: exact byte routing for n_new_rows in {0, 512} and
   M in {288, 512}, 100% untouched off_hit_[0]/[1] canaries, overlap rejections,
   all 6 directed P2P edges required (exhaustive 64-mask sweep + scatter/allgather
   rejection on each staged edge), and kMirror byte accounting formula
   scatter_bytes + 2*(c3+c4+c5) + k4 + k5.
3. Python source-contract regex checks on dsv41_ep.hpp and deepseek41_graph.hpp.

models: opus=W30B kimi=W30B astra=W30B carbon=W30B
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "arcane" / "src" / "models"
EP_HEADER = ROOT / "arcane" / "include" / "runtime" / "dsv41_ep.hpp"
EP_TYPES_HEADER = ROOT / "arcane" / "include" / "runtime" / "dsv41_ep_types.hpp"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
ATTN_HEADER = ROOT / "arcane" / "include" / "kernels" / "attention" / "xe2_dsv41_attn.hpp"


def extract_braced(text: str, sig: str) -> str:
    start = text.index(sig)
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError(f"unbalanced braces for {sig}")


def extract_marked(text: str, begin_marker: str, end_marker: str) -> str:
    b = text.index(begin_marker)
    e = text.index(end_marker, b)
    e = text.index("\n", e)
    return text[b:e]


def build_harness() -> str:
    graph = GRAPH_HEADER.read_text()
    ep = EP_HEADER.read_text()
    ep_types = EP_TYPES_HEADER.read_text()
    attn = ATTN_HEADER.read_text()

    consts_m = re.search(r"inline constexpr int kSwa\s*=[^;]+;", graph)
    if not consts_m:
        raise AssertionError("kCandBlock/kTopKRows constants line not found in deepseek41_graph.hpp")
    if "W30B-DIST-IDX20-BEGIN" in graph and "W30B-DIST-IDX20-END" in graph:
        plan_src = extract_marked(graph, "// W30B-DIST-IDX20-BEGIN", "// W30B-DIST-IDX20-END")
    else:
        plan_src = (
            extract_braced(graph, "struct DistIdx20Plan") + ";\n"
            + extract_braced(graph, "plan_dist_idx20(")
        )

    key_src = extract_braced(attn, "inline uint64_t key(float score, int id)")
    key_id_src = extract_braced(attn, "inline int key_id(uint64_t k, int missing)")

    ep_detail = "\n".join([
        extract_braced(ep_types, "inline size_t checked_mul("),
        extract_braced(ep_types, "inline bool ranges_overlap_bytes("),
        extract_braced(ep, "inline bool ranges_overlap("),
        extract_braced(ep, "inline size_t checked_product("),
        extract_braced(ep, "inline void require("),
    ])
    prim_stats = extract_braced(ep, "struct EpPrimitiveStats") + ";"
    idx20_span = extract_braced(ep, "struct Idx20Span") + ";"
    ep_methods = "\n\n".join([
        extract_braced(ep, "bool can_dist_idx20() const noexcept"),
        extract_braced(ep, "int scatter_source20_idx("),
        extract_braced(ep, "void allgather_source20_idx("),
        extract_braced(ep, "void require_idx20_disjoint("),
        extract_braced(ep, "void check_idx20_split("),
        extract_braced(ep, "void drain_idx20() noexcept"),
        extract_braced(ep, "void account(int p, double t0, size_t bytes)"),
        extract_braced(ep, "int flip() noexcept"),
    ])

    return (
        HARNESS_TEMPLATE
        .replace("__EP_DETAIL__", ep_detail)
        .replace("__PRIM_STATS__", prim_stats)
        .replace("__GRAPH_CONSTS__", consts_m.group(0))
        .replace("__PLAN_SRC__", plan_src)
        .replace("__KEY_SRC__", key_src + "\n" + key_id_src)
        .replace("__IDX20_SPAN__", idx20_span)
        .replace("__EP_METHODS__", ep_methods)
    )


HARNESS_TEMPLATE = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sycl {
struct half { uint16_t bits; };
static_assert(sizeof(half) == 2, "sycl::half must be 2 bytes");
struct device {
    int id = 0;
    bool operator==(const device&) const = default;
};
}  // namespace sycl

namespace dsv41_graph_detail {
__GRAPH_CONSTS__
__PLAN_SRC__
}  // namespace dsv41_graph_detail

namespace key_sim { namespace detail {
inline constexpr float neg_inf = -std::numeric_limits<float>::infinity();
__KEY_SRC__
} }

namespace mock_ep {

inline constexpr int kEpRanks = 6;
inline constexpr int kEmbd = 5120;
inline constexpr int kCompRowHalfs = 640;
inline constexpr int kSource20OwnerRank = 3;
inline constexpr std::array<int, 2> kSource20MirrorRanks = {4, 5};
enum Primitive { kEmbdHandoff = 0, kOwnerState = 1, kMirror = 2, kExchange = 3 };

namespace detail {
__EP_DETAIL__
}  // namespace detail

__PRIM_STATS__

inline double wall_now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct MockBus {
    int device_id[kEpRanks]{};
    uint64_t waits = 0;
    uint64_t copy_calls = 0;
    uint64_t copy_bytes = 0;
    uint64_t peer_calls = 0;
};

struct MockQueue {
    MockBus* bus = nullptr;
    int rank = 0;
    sycl::device get_device() const { return sycl::device{bus->device_id[rank]}; }
    template <class D, class S>
    void memcpy(D* dst, const S* src, size_t bytes) {
        if (bytes) std::memcpy(static_cast<void*>(dst), static_cast<const void*>(src), bytes);
        ++bus->copy_calls;
        bus->copy_bytes += bytes;
    }
    void wait_and_throw() { ++bus->waits; }
};

struct MockEp6Comm {
    static constexpr size_t kHitCanaryBytes = 256 * 1024;
    bool peer_ok_[kEpRanks][kEpRanks] = {};
    size_t off_embd_[2]{}, off_rows_[2]{}, off_cand_[2]{}, off_hit_[2]{};
    size_t cap_embd_ = 0, cap_rows_ = 0, cap_cand_ = 0;
    int max_M_ = 512, max_cand_ = 0, mirror_rows_ = 4096;
    int dist_idx20_ph_ = -1;
    int dist_idx20_m1_ = 0, dist_idx20_m2_ = 0, dist_idx20_M_ = 0;
    double dist_idx20_t0_ = 0.0;
    size_t dist_idx20_bytes_ = 0;
    int phase_ = 0;
    std::array<EpPrimitiveStats, 4> stats_{};
    std::vector<uint8_t> exch_[kEpRanks];
    mutable MockBus bus_;

    MockEp6Comm() {
        cap_embd_ = size_t(max_M_) * size_t(kEmbd) * sizeof(float);
        cap_rows_ = size_t(mirror_rows_) * size_t(kCompRowHalfs) * sizeof(sycl::half);
        max_cand_ = max_M_ * 2048;
        cap_cand_ = size_t(max_cand_) * sizeof(int32_t);
        size_t o = 256;
        const auto alloc = [&o](size_t bytes) {
            const size_t at = o;
            o = (o + bytes + 255u) & ~size_t(255u);
            return at;
        };
        for (int ph = 0; ph < 2; ++ph) {
            off_embd_[ph] = alloc(cap_embd_);
            off_rows_[ph] = alloc(cap_rows_);
            off_cand_[ph] = alloc(cap_cand_);
            off_hit_[ph] = alloc(kHitCanaryBytes);   // canary sits inside the exchange buffer, not beside it
        }
        for (int r = 0; r < kEpRanks; ++r) {
            bus_.device_id[r] = r;
            if (r == 3 || r == 4 || r == 5) {
                exch_[r].assign(o + 256, uint8_t(0xA5));
                bus_.device_id[r] = r;
            }
        }
        for (int r = 3; r <= 5; ++r)
            for (int s = 3; s <= 5; ++s)
                peer_ok_[r][s] = (r != s);
    }

    void set_edge(int dst, int src, bool ok) { peer_ok_[dst][src] = ok; }
    void set_all_six_edges(bool ok) {
        for (int d = 3; d <= 5; ++d)
            for (int s = 3; s <= 5; ++s)
                if (d != s) peer_ok_[d][s] = ok;
    }

    uint8_t* own(int r) const { return const_cast<uint8_t*>(exch_[r].data()); }
    const uint8_t* peer(int dst, int src) const {
        if (!peer_ok_[dst][src]) throw std::runtime_error("mock peer() read on a non-P2P edge");
        ++bus_.peer_calls;
        return exch_[src].data();
    }
    MockQueue q(int r) const { return MockQueue{&bus_, r}; }
    double now_s() const { return wall_now_s(); }

    __IDX20_SPAN__
__EP_METHODS__
};
}  // namespace mock_ep

using dsv41_graph_detail::DistIdx20Plan;
using dsv41_graph_detail::kCandBlock;
using dsv41_graph_detail::kCandTopKBlocks;
using dsv41_graph_detail::kTopKRows;
using dsv41_graph_detail::plan_dist_idx20;
using mock_ep::MockEp6Comm;

static_assert(kCandBlock == 8 && kCandTopKBlocks == 2048 && kTopKRows == 512, "source-20 constants changed");

static DistIdx20Plan base_plan(int M = 512, int pos0 = 16384) {
    return plan_dist_idx20(true, false, false, true, 1, pos0, M, 512, 512, 4096, true, true);
}

static void check_partition(const DistIdx20Plan& p, int M, int e0, int e1, int e2) {
    assert(p.active);
    assert(p.m1 == e0 && p.m2 == e1);
    assert(p.m1 == e0 && (p.m2 - p.m1) == (e1 - e0) && (M - p.m2) == (M - e1));
    assert(p.m1 + (p.m2 - p.m1) + (M - p.m2) == M);
    assert(M - p.m2 == e2);
    assert(p.kb == 2048 && p.kr == 512);
}

static void test_plan_partitions_and_guards() {
    assert(!base_plan(287).active);
    check_partition(base_plan(288), 288, 96, 192, 96);
    check_partition(base_plan(289), 289, 97, 193, 96);
    check_partition(base_plan(511), 511, 171, 341, 170);
    check_partition(base_plan(512), 512, 171, 342, 170);

    // Every individual guard flips a valid plan to inactive.
    assert(!plan_dist_idx20(false, false, false, true, 1, 16384, 512, 512, 512, 4096, true, true).active);  // enabled=false
    assert(!plan_dist_idx20(true, true, false, true, 1, 16384, 512, 512, 512, 4096, true, true).active);   // verify_tree
    assert(!plan_dist_idx20(true, false, true, true, 1, 16384, 512, 512, 512, 4096, true, true).active);   // wide_step
    assert(!plan_dist_idx20(true, false, false, false, 1, 16384, 512, 512, 512, 4096, true, true).active); // !is_cand20
    assert(!plan_dist_idx20(true, false, false, true, 2, 16384, 512, 512, 512, 4096, true, true).active);  // ratio=2
    assert(!plan_dist_idx20(true, false, false, true, 0, 16384, 512, 512, 512, 4096, true, true).active);  // ratio=0
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 512, 511, 512, 4096, true, true).active);  // M > max_M
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 513, 512, 512, 4096, true, true).active);  // M=513
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 512, 512, -1, 4096, true, true).active);   // commit_rows < 0
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 512, 512, 4097, 4096, true, true).active); // commit_rows > mirror_chunk_rows
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 512, 512, 101, 100, true, true).active);   // > custom cap
    assert(plan_dist_idx20(true, false, false, true, 1, 16384, 512, 512, 4096, 4096, true, true).active);  // == cap ok
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 512, 512, 512, 4096, false, true).active); // !p2p_ok
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 512, 512, 512, 4096, true, false).active); // !mirrors_45
    assert(!plan_dist_idx20(true, false, false, true, 1, -1, 512, 512, 512, 4096, true, true).active);     // pos0 < 0
    assert(!plan_dist_idx20(true, false, false, true, 1, INT32_MAX - 511, 512, 512, 512, 4096, true, true).active); // overflow
    assert(!plan_dist_idx20(true, false, false, true, 1, INT32_MAX, 512, 512, 512, 4096, true, true).active); // pos0 max overflow
    assert(base_plan(512, INT32_MAX - 512).active);  // exact non-overflow boundary remains valid
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, 0, 512, 0, 4096, true, true).active);      // M=0
    assert(!plan_dist_idx20(true, false, false, true, 1, 16384, -512, 512, 0, 4096, true, true).active);   // M<0

    // kb0 == kb2 cutoff: pos0 + m1 = 16376 -> fallback; pos0 + m1 = 16377 -> active kb=2048 kr=512.
    for (int M : {288, 512}) {
        const int m1 = base_plan(M).m1;
        const auto off = base_plan(M, 16376 - m1);
        const auto on = base_plan(M, 16377 - m1);
        assert(!off.active && off.kb == 0 && off.kr == 0);
        check_partition(on, M, M == 288 ? 96 : 171, M == 288 ? 192 : 342, M == 288 ? 96 : 170);
        assert(16376 - m1 + m1 == 16376 && 16377 - m1 + m1 == 16377);
        // One token above cutoff stays active.
        assert(base_plan(M, 16378 - m1).active);
    }
    // Sweep a wide band around the cutoff and all legal M: active iff pos0+m1 >= 16377 and pos0+M within int32.
    for (int M = 280; M <= 520; ++M) {
        const int m1 = M / 3 + (M % 3 > 0 ? 1 : 0);
        for (int pos0 = 16300 - m1; pos0 <= 16450 - m1; pos0 += 3) {
            const auto p = base_plan(M, pos0);
            const bool expect = (M >= 288 && M <= 512 && pos0 + m1 >= 16377);
            assert(p.active == expect);
            if (p.active) {
                assert(p.m1 + (p.m2 - p.m1) + (M - p.m2) == M);
                assert(p.kb == 2048 && p.kr == 512);
            }
        }
    }
    std::printf("PLAN_DIST_IDX20_CONTRACT_OK\n");
}

// Merge-style top-k candidate selection: keys sorted descending (key(score, id), smaller id wins ties),
// valid entries have id < limit; unfilled output slots take the lowest unfilled block IDs.
static std::vector<int32_t> sim_select_blocks(int end_pos, int kb) {
    const int blocks = (end_pos - 1) / kCandBlock + 1;
    std::vector<uint64_t> keys(static_cast<size_t>(blocks));
    for (int b = 0; b < blocks; ++b) keys[size_t(b)] = key_sim::detail::key(key_sim::detail::neg_inf, b);
    std::sort(keys.begin(), keys.end(), std::greater<uint64_t>());
    std::vector<int32_t> out;
    std::vector<bool> used(size_t(blocks), false);
    for (uint64_t k : keys) {
        const int id = key_sim::detail::key_id(k, blocks);
        if (id >= 0 && id < blocks && int(out.size()) < kb) {
            out.push_back(id);
            used[size_t(id)] = true;
        }
    }
    // Lowest unfilled block IDs fill any unfilled slots up to kb.
    for (int id = 0; int(out.size()) < kb && id < blocks; ++id) {
        if (!used[size_t(id)]) {
            out.push_back(id);
            used[size_t(id)] = true;
        }
    }
    return out;
}

static void test_key_tiebreak_and_cutoff_proof() {
    using key_sim::detail::key;
    using key_sim::detail::neg_inf;
    const float scores[] = {neg_inf, -3.5f, -0.0f, 0.0f, 1.25f, 100.0f};
    for (float s : scores) {
        for (int id = 0; id < 5000; ++id) assert(key(s, id) > key(s, id + 1));
    }
    assert(key(0.0f, 7) == key(-0.0f, 7));
    assert(key(1.0f, 5000) > key(0.0f, 0));
    assert(key(neg_inf, 0) > key(neg_inf, 1) && key(0.0f, 0) > key(neg_inf, 0));

    const int pos0 = 16300, M = 512;
    const DistIdx20Plan dp = base_plan(M, pos0);
    assert(dp.active);
    const int end_0 = pos0 + dp.m1, end_2 = pos0 + M;
    assert(end_0 == 16471 && end_2 == 16812);
    const int blocks_0 = (end_0 - 1) / kCandBlock + 1;
    const int blocks_2 = (end_2 - 1) / kCandBlock + 1;
    assert(blocks_0 == 2059 && blocks_2 == 2102);
    assert(blocks_0 >= 2048 && blocks_2 >= 2048 && dp.kb == 2048);

    // Shard 0 and the full chunk must select the exact same kb block IDs under all-neg_inf ties.
    const auto s0 = sim_select_blocks(end_0, dp.kb);
    const auto s2 = sim_select_blocks(end_2, dp.kb);
    assert(s0.size() == size_t(dp.kb) && s0 == s2);
    for (int i = 0; i < dp.kb; ++i) assert(s0[size_t(i)] == i);  // exact lowest unfilled IDs 0..2047

    // Mixed pool: finite score prefix + neg_inf tie tail -> same prefix AND same lowest unfilled tail IDs.
    for (int prefix_blocks : {0, 1, 63, 64, 1024, 2000}) {
        std::vector<uint64_t> k0(static_cast<size_t>(blocks_0)), k2(static_cast<size_t>(blocks_2));
        for (int b = 0; b < blocks_0; ++b) {
            const float sc = (b < prefix_blocks) ? float(10000 - b) : neg_inf;
            k0[size_t(b)] = key(sc, b);
        }
        for (int b = 0; b < blocks_2; ++b) {
            const float sc = (b < prefix_blocks) ? float(10000 - b) : neg_inf;
            k2[size_t(b)] = key(sc, b);
        }
        std::sort(k0.begin(), k0.end(), std::greater<uint64_t>());
        std::sort(k2.begin(), k2.end(), std::greater<uint64_t>());
        std::vector<int32_t> r0, r2;
        for (uint64_t k : k0) if (int(r0.size()) < dp.kb) r0.push_back(key_sim::detail::key_id(k, blocks_0));
        for (uint64_t k : k2) if (int(r2.size()) < dp.kb) r2.push_back(key_sim::detail::key_id(k, blocks_2));
        assert(r0 == r2);   // 0-ULP candidate block list equality from smallest-ID tie break
    }
    std::printf("W30B_KEY_TIEBREAK_PROOF_OK end0=%d blocks0=%d end2=%d blocks2=%d kb=%d\n",
                end_0, blocks_0, end_2, blocks_2, dp.kb);
}

static constexpr int kIQDim = 4096, kIWDim = 32;

struct Fixture {
    int M, m1, m2, kb = 2048, kr = 512, row_offset = 0, n_new_rows = 0;
    size_t iq4_n = 0, iq5_n = 0, iw4_n = 0, iw5_n = 0, r_elems = 0;
    std::vector<sycl::half> src3_rows, dst4_rows, dst5_rows;
    std::vector<float> src3_iq, dst4_iq, dst5_iq, src3_iw, dst4_iw, dst5_iw;
    std::vector<int32_t> cand3, cand4, cand5, topk3_dst, topk4_src, topk5_src;
    std::vector<int32_t> exp_cand;
    std::vector<int32_t> exp_topk;

    explicit Fixture(int M_, int n_new_rows_, int row_offset_ = 37) {
        const auto dp = base_plan(M_);
        M = M_; m1 = dp.m1; m2 = dp.m2; kb = dp.kb; kr = dp.kr;
        row_offset = row_offset_; n_new_rows = n_new_rows_;
        iq4_n = size_t(m2 - m1) * kIQDim; iq5_n = size_t(M - m2) * kIQDim;
        iw4_n = size_t(m2 - m1) * kIWDim; iw5_n = size_t(M - m2) * kIWDim;
        r_elems = size_t(n_new_rows) * mock_ep::kCompRowHalfs;
        const size_t cache_rows = size_t(row_offset + 4096);
        src3_rows.assign(cache_rows * mock_ep::kCompRowHalfs, sycl::half{0x1111u});
        dst4_rows.assign(cache_rows * mock_ep::kCompRowHalfs, sycl::half{0x5A5Au});
        dst5_rows.assign(cache_rows * mock_ep::kCompRowHalfs, sycl::half{0x5A5Au});
        for (size_t i = 0; i < r_elems; ++i)
            src3_rows[size_t(row_offset) * mock_ep::kCompRowHalfs + i] = sycl::half{uint16_t(0x2000u + (i % 0xD000u))};

        src3_iq.resize(size_t(M) * kIQDim); src3_iw.resize(size_t(M) * kIWDim);
        for (size_t i = 0; i < src3_iq.size(); ++i) src3_iq[i] = float(int(i % 100000)) * 0.25f - 3.0f;
        for (size_t i = 0; i < src3_iw.size(); ++i) src3_iw[i] = float(int(i % 5000)) * 0.5f + 1.0f;
        dst4_iq.assign(iq4_n, -999.0f); dst5_iq.assign(iq5_n, -999.0f);
        dst4_iw.assign(iw4_n, -999.0f); dst5_iw.assign(iw5_n, -999.0f);

        const size_t cm = size_t(M) * size_t(kb);
        const size_t km = size_t(M) * size_t(kr);
        cand3.assign(cm, -111); cand4.assign(cm, -222); cand5.assign(cm, -333);
        const size_t c4_at = size_t(m1) * size_t(kb), c5_at = size_t(m2) * size_t(kb);
        for (size_t i = 0; i < c4_at; ++i) cand3[i] = 100000000 + int(i);
        for (size_t i = 0; i < size_t(m2 - m1) * size_t(kb); ++i) cand4[c4_at + i] = 200000000 + int(i);
        for (size_t i = 0; i < cm - c5_at; ++i) cand5[c5_at + i] = 300000000 + int(i);
        exp_cand = cand3;   // rows [0,m1) from cand3, [m1,m2) from cand4, [m2,M) from cand5
        for (size_t i = c4_at; i < c5_at; ++i) exp_cand[i] = cand4[i];
        for (size_t i = c5_at; i < cm; ++i) exp_cand[i] = cand5[i];

        topk3_dst.assign(km, -444);
        for (size_t m = 0; m < size_t(m1); ++m)
            for (int j = 0; j < kr; ++j) topk3_dst[m * size_t(kr) + size_t(j)] = 40000000 + int(m) * kr + j;
        topk4_src.resize(size_t(m2 - m1) * size_t(kr));
        topk5_src.resize(size_t(M - m2) * size_t(kr));
        for (size_t i = 0; i < topk4_src.size(); ++i) topk4_src[i] = 50000000 + int(i);
        for (size_t i = 0; i < topk5_src.size(); ++i) topk5_src[i] = 60000000 + int(i);
        exp_topk = topk3_dst;
        std::memcpy(exp_topk.data() + m1 * kr, topk4_src.data(), topk4_src.size() * sizeof(int32_t));
        std::memcpy(exp_topk.data() + m2 * kr, topk5_src.data(), topk5_src.size() * sizeof(int32_t));
    }

    bool canaries_ok(const MockEp6Comm& c,
                     const std::array<std::vector<uint8_t>, 6>& snap0,
                     const std::array<std::vector<uint8_t>, 6>& snap1) const {
        for (int r : {3, 4, 5}) {
            if (std::memcmp(c.exch_[r].data() + c.off_hit_[0], snap0[size_t(r)].data(), c.kHitCanaryBytes) != 0) return false;
            if (std::memcmp(c.exch_[r].data() + c.off_hit_[1], snap1[size_t(r)].data(), c.kHitCanaryBytes) != 0) return false;
        }
        return true;
    }

    void snapshot_hit(const MockEp6Comm& c, std::array<std::vector<uint8_t>, 6>& s0,
                      std::array<std::vector<uint8_t>, 6>& s1) const {
        for (int r : {3, 4, 5}) {
            s0[size_t(r)].assign(c.exch_[r].begin() + ptrdiff_t(c.off_hit_[0]),
                                 c.exch_[r].begin() + ptrdiff_t(c.off_hit_[0] + c.kHitCanaryBytes));
            s1[size_t(r)].assign(c.exch_[r].begin() + ptrdiff_t(c.off_hit_[1]),
                                 c.exch_[r].begin() + ptrdiff_t(c.off_hit_[1] + c.kHitCanaryBytes));
        }
    }

    void check_scatter_outputs() const {
        assert(std::equal(dst4_iq.begin(), dst4_iq.end(), src3_iq.begin() + size_t(m1) * kIQDim));
        assert(std::equal(dst5_iq.begin(), dst5_iq.end(), src3_iq.begin() + size_t(m2) * kIQDim));
        assert(std::equal(dst4_iw.begin(), dst4_iw.end(), src3_iw.begin() + size_t(m1) * kIWDim));
        assert(std::equal(dst5_iw.begin(), dst5_iw.end(), src3_iw.begin() + size_t(m2) * kIWDim));
        for (int r : {4, 5}) {
            const auto& dst = (r == 4) ? dst4_rows : dst5_rows;
            const size_t base = size_t(row_offset) * mock_ep::kCompRowHalfs;
            for (size_t i = 0; i < dst.size(); ++i) {
                const uint16_t want = (i >= base && i < base + r_elems) ? src3_rows[i].bits : uint16_t(0x5A5A);
                assert(dst[i].bits == want);
            }
        }
    }

    void check_allgather_outputs() const {
        assert(cand3 == exp_cand && cand4 == exp_cand && cand5 == exp_cand);
        assert(topk3_dst == exp_topk);
    }

    void run_pair(MockEp6Comm& comm) {
        comm.set_all_six_edges(true);
        const double bytes_before = double(comm.stats_[mock_ep::kMirror].bytes);
        const int ph = comm.scatter_source20_idx(src3_rows.data(), dst4_rows.data(), dst5_rows.data(),
                                                row_offset, n_new_rows,
                                                src3_iq.data(), dst4_iq.data(), dst5_iq.data(), kIQDim,
                                                src3_iw.data(), dst4_iw.data(), dst5_iw.data(), kIWDim,
                                                m1, m2, M);
        check_scatter_outputs();
        comm.allgather_source20_idx(ph, cand3.data(), cand4.data(), cand5.data(), kb,
                                    topk3_dst.data(), topk4_src.data(), topk5_src.data(), kr, m1, m2, M);
        check_allgather_outputs();
        const size_t c3 = size_t(m1) * size_t(kb) * 4, c4 = size_t(m2 - m1) * size_t(kb) * 4;
        const size_t c5 = size_t(M - m2) * size_t(kb) * 4;
        const size_t k4 = size_t(m2 - m1) * size_t(kr) * 4, k5 = size_t(M - m2) * size_t(kr) * 4;
        const size_t scatter_b = 2 * r_elems * 2 + size_t(M - m1) * size_t(kIQDim) * 4
                               + size_t(M - m1) * size_t(kIWDim) * 4;
        const double expected_kmirror_delta = double(scatter_b + 2 * (c3 + c4 + c5) + k4 + k5);
        assert(double(comm.stats_[mock_ep::kMirror].bytes) - bytes_before == expected_kmirror_delta);
    }
};

template <class F>
static bool throws_invalid(F&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

static void test_mock_ipc_routing_and_guards() {
    static_assert(sizeof(MockEp6Comm::Idx20Span) > 0, "Idx20Span extracted");

    // Exhaustive 64-subset check of all 6 directed edges among {3,4,5}.
    MockEp6Comm edge_comm;
    const std::array<std::pair<int, int>, 6> edges{{{3, 4}, {4, 3}, {3, 5}, {5, 3}, {4, 5}, {5, 4}}};
    for (int mask = 0; mask < 64; ++mask) {
        for (int b = 0; b < 6; ++b)
            edge_comm.set_edge(edges[size_t(b)].first, edges[size_t(b)].second, (mask & (1 << b)) != 0);
        assert(edge_comm.can_dist_idx20() == (mask == 63));
    }
    // Self-edges never matter.
    edge_comm.set_all_six_edges(true);
    for (int r = 3; r <= 5; ++r) edge_comm.peer_ok_[r][r] = false;
    assert(edge_comm.can_dist_idx20());
    std::printf("CAN_DIST_IDX20_64_MASK_OK\n");

    std::array<std::vector<uint8_t>, 6> hit0_snap{}, hit1_snap{};

    for (int M : {288, 512}) {
        for (int n_new : {0, 512}) {
            MockEp6Comm comm;
            Fixture fx(M, n_new);
            fx.snapshot_hit(comm, hit0_snap, hit1_snap);

            // Staged / non-P2P edge: any one of the 6 edges false -> can_dist_idx20 false and both ops reject.
            for (auto [d, s] : edges) {
                comm.set_all_six_edges(true);
                comm.set_edge(d, s, false);
                assert(!comm.can_dist_idx20());
                assert(throws_invalid([&]() {
                    return comm.scatter_source20_idx(fx.src3_rows.data(), fx.dst4_rows.data(), fx.dst5_rows.data(),
                                                    fx.row_offset, fx.n_new_rows, fx.src3_iq.data(), fx.dst4_iq.data(),
                                                    fx.dst5_iq.data(), kIQDim, fx.src3_iw.data(), fx.dst4_iw.data(),
                                                    fx.dst5_iw.data(), kIWDim, fx.m1, fx.m2, fx.M);
                }));
                // allgather checks can_dist_idx20 before touching buffers.
                assert(throws_invalid([&]() {
                    comm.allgather_source20_idx(0, fx.cand3.data(), fx.cand4.data(), fx.cand5.data(), fx.kb,
                                               fx.topk3_dst.data(), fx.topk4_src.data(), fx.topk5_src.data(),
                                               fx.kr, fx.m1, fx.m2, fx.M);
                }));
                assert(fx.canaries_ok(comm, hit0_snap, hit1_snap));
            }
            comm.set_all_six_edges(true);
            assert(comm.can_dist_idx20());

            // Overlap rejection: dst4_iw aliases dst4_iq on rank 4 (both written) -> invalid_argument before any phase flip.
            assert(comm.dist_idx20_ph_ == -1);
            assert(throws_invalid([&]() {
                comm.scatter_source20_idx(fx.src3_rows.data(), fx.dst4_rows.data(), fx.dst5_rows.data(),
                                          fx.row_offset, fx.n_new_rows, fx.src3_iq.data(), fx.dst4_iq.data(),
                                          fx.dst5_iq.data(), kIQDim, fx.src3_iw.data(), fx.dst4_iq.data(),
                                          fx.dst5_iw.data(), kIWDim, fx.m1, fx.m2, fx.M);
            }));
            assert(comm.dist_idx20_ph_ == -1);
            // Row cache dst4_rows [row_offset, ...) overlaps dst4_iq in a shared arena on rank 4 (nonzero rows).
            if (n_new > 0) {
                const size_t roff_bytes = size_t(fx.row_offset) * mock_ep::kCompRowHalfs * sizeof(sycl::half);
                std::vector<uint8_t> arena(std::max(size_t(fx.M) * kIQDim * 4, size_t(1024) * 1280) + roff_bytes + 64, 0);
                auto* p_bytes = arena.data() + (64 - (reinterpret_cast<uintptr_t>(arena.data()) & 63u));
                auto* rows_alias = reinterpret_cast<sycl::half*>(p_bytes);
                auto* iq_alias = reinterpret_cast<float*>(p_bytes + roff_bytes);
                assert(throws_invalid([&]() {
                    comm.scatter_source20_idx(fx.src3_rows.data(), rows_alias, fx.dst5_rows.data(),
                                              fx.row_offset, fx.n_new_rows, fx.src3_iq.data(), iq_alias,
                                              fx.dst5_iq.data(), kIQDim, fx.src3_iw.data(), fx.dst4_iw.data(),
                                              fx.dst5_iw.data(), kIWDim, fx.m1, fx.m2, fx.M);
                }));
                assert(comm.dist_idx20_ph_ == -1);
            }
            // Direct require_idx20_disjoint semantics: read+read overlap allowed, read+written overlap on same rank throws,
            // and same physical device id on two ranks overlaps.
            {
                int32_t buf[1024] = {};
                assert(!throws_invalid([&]() { comm.require_idx20_disjoint({{3, buf, 256, false}, {3, buf, 256, false}}, "t"); }));
                assert(throws_invalid([&]() { comm.require_idx20_disjoint({{3, buf, 256, false}, {3, buf + 16, 256, true}}, "t"); }));
                assert(!throws_invalid([&]() { comm.require_idx20_disjoint({{3, buf, 256, true}, {4, buf, 256, true}}, "t"); }));
                comm.bus_.device_id[4] = 3;
                assert(throws_invalid([&]() { comm.require_idx20_disjoint({{3, buf, 256, true}, {4, buf, 256, true}}, "t"); }));
                comm.bus_.device_id[4] = 4;
            }
            // Bad query splits rejected.
            assert(throws_invalid([&]() {
                comm.scatter_source20_idx(fx.src3_rows.data(), fx.dst4_rows.data(), fx.dst5_rows.data(),
                                          fx.row_offset, fx.n_new_rows, fx.src3_iq.data(), fx.dst4_iq.data(),
                                          fx.dst5_iq.data(), kIQDim, fx.src3_iw.data(), fx.dst4_iw.data(),
                                          fx.dst5_iw.data(), kIWDim, 0, fx.m2, fx.M);
            }));
            assert(throws_invalid([&]() {
                comm.scatter_source20_idx(fx.src3_rows.data(), fx.dst4_rows.data(), fx.dst5_rows.data(),
                                          fx.row_offset, fx.n_new_rows, fx.src3_iq.data(), fx.dst4_iq.data(),
                                          fx.dst5_iq.data(), kIQDim, fx.src3_iw.data(), fx.dst4_iw.data(),
                                          fx.dst5_iw.data(), kIWDim, fx.m1, fx.m2, fx.m2);
            }));

            // Exact byte routing + kMirror byte accounting over 3 successive phase-flipping rounds.
            for (int round = 0; round < 3; ++round) fx.run_pair(comm);
            assert(comm.dist_idx20_ph_ == -1);

            // Wrong phase on allgather is rejected, then real phase completes cleanly.
            {
                Fixture f2(M, n_new, 11);
                const int ph = comm.scatter_source20_idx(f2.src3_rows.data(), f2.dst4_rows.data(), f2.dst5_rows.data(),
                                                        f2.row_offset, f2.n_new_rows, f2.src3_iq.data(), f2.dst4_iq.data(),
                                                        f2.dst5_iq.data(), kIQDim, f2.src3_iw.data(), f2.dst4_iw.data(),
                                                        f2.dst5_iw.data(), kIWDim, f2.m1, f2.m2, f2.M);
                assert(throws_invalid([&]() {
                    comm.allgather_source20_idx(ph ^ 1, f2.cand3.data(), f2.cand4.data(), f2.cand5.data(), f2.kb,
                                               f2.topk3_dst.data(), f2.topk4_src.data(), f2.topk5_src.data(),
                                               f2.kr, f2.m1, f2.m2, f2.M);
                }));
                // Split mismatch on allgather is rejected, leaving pending scatter intact.
                assert(throws_invalid([&]() {
                    comm.allgather_source20_idx(ph, f2.cand3.data(), f2.cand4.data(), f2.cand5.data(), f2.kb,
                                               f2.topk3_dst.data(), f2.topk4_src.data(), f2.topk5_src.data(),
                                               f2.kr, f2.m1 - 1, f2.m2, f2.M);
                }));
                // Same-base query prefix overlap on same physical device is rejected.
                {
                    comm.bus_.device_id[4] = 3;
                    assert(throws_invalid([&]() {
                        comm.scatter_source20_idx(f2.src3_rows.data(), f2.dst4_rows.data(), f2.dst5_rows.data(),
                                                  f2.row_offset, f2.n_new_rows, f2.src3_iq.data(),
                                                  const_cast<float*>(f2.src3_iq.data()), f2.dst5_iq.data(), kIQDim,
                                                  f2.src3_iw.data(), f2.dst4_iw.data(), f2.dst5_iw.data(), kIWDim,
                                                  f2.m1, f2.m2, f2.M);
                    }));
                    assert(throws_invalid([&]() {
                        comm.scatter_source20_idx(f2.src3_rows.data(), f2.dst4_rows.data(), f2.dst5_rows.data(),
                                                  f2.row_offset, f2.n_new_rows, f2.src3_iq.data(), f2.dst4_iq.data(),
                                                  f2.dst5_iq.data(), kIQDim, f2.src3_iw.data(),
                                                  const_cast<float*>(f2.src3_iw.data()), f2.dst5_iw.data(), kIWDim,
                                                  f2.m1, f2.m2, f2.M);
                    }));
                    comm.bus_.device_id[4] = 4;
                }
                // allgather overlap: topk3_dst aliases cand3 on rank 3 (both written) -> rejected before writes.
                assert(throws_invalid([&]() {
                    comm.allgather_source20_idx(ph, f2.cand3.data(), f2.cand4.data(), f2.cand5.data(), f2.kb,
                                               f2.cand3.data(), f2.topk4_src.data(), f2.topk5_src.data(),
                                               f2.kr, f2.m1, f2.m2, f2.M);
                }));
                comm.allgather_source20_idx(ph, f2.cand3.data(), f2.cand4.data(), f2.cand5.data(), f2.kb,
                                            f2.topk3_dst.data(), f2.topk4_src.data(), f2.topk5_src.data(),
                                            f2.kr, f2.m1, f2.m2, f2.M);
                f2.check_allgather_outputs();
            }
            assert(fx.canaries_ok(comm, hit0_snap, hit1_snap));
        }
    }
    std::printf("MOCK_IPC_ROUTING_AND_GUARDS_OK\n");
}

int main() {
    test_plan_partitions_and_guards();
    test_key_tiebreak_and_cutoff_proof();
    test_mock_ipc_routing_and_guards();
    std::printf("W30B_CPP_HARNESS_OK\n");
    return 0;
}
"""


class DeepSeek41W30BDistIdx20CpuTests(unittest.TestCase):
    def test_cpp_plan_and_mock_ipc(self) -> None:
        harness = build_harness()
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="dsv41-w30b-dist-idx20-") as tmp:
            t = Path(tmp)
            src, exe = t / "test.cpp", t / "test"
            src.write_text(harness)
            cmd = [
                "g++", "-std=c++20", "-O2", "-fsanitize=address,undefined", "-Werror",
                str(src), "-o", str(exe),
            ]
            comp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(comp.returncode, 0, f"compile failed: {' '.join(cmd)}\n{comp.stderr}")
            comp_dt = time.monotonic() - t0
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "detect_leaks=0"
            run = subprocess.run([str(exe)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(run.returncode, 0, f"C++ run failed rc={run.returncode}\n{run.stdout}\n{run.stderr}")
        for marker in (
            "PLAN_DIST_IDX20_CONTRACT_OK",
            "W30B_KEY_TIEBREAK_PROOF_OK",
            "CAN_DIST_IDX20_64_MASK_OK",
            "MOCK_IPC_ROUTING_AND_GUARDS_OK",
            "W30B_CPP_HARNESS_OK",
        ):
            self.assertIn(marker, run.stdout)
        total_dt = time.monotonic() - t0
        print(f"[W30B CPU C++] compile={comp_dt:.2f}s total={total_dt:.2f}s | {run.stdout.strip().splitlines()[-2]}", flush=True)
        self.assertLess(total_dt, 4.8, f"C++ compile+run took {total_dt:.2f}s (budget < 5s)")

    def test_source_contracts(self) -> None:
        ep = EP_HEADER.read_text()
        graph = GRAPH_HEADER.read_text()

        # 1. can_dist_idx20() checks all six directed edges among 3, 4, 5 (and C++ ran all 64 subsets).
        can_body = extract_braced(ep, "bool can_dist_idx20() const noexcept")
        self.assertNotIn("peer_ok_[s][s]", can_body)
        self.assertIn("kSource20OwnerRank", can_body)
        self.assertIn("kSource20MirrorRanks", can_body)
        idx_pairs = re.findall(r"peer_ok_\s*\[\s*([a-zA-Z0-9_]+)\s*\]\s*\[\s*([a-zA-Z0-9_]+)\s*\]", can_body)
        sym = {"s": 3, "a": 4, "b": 5, "3": 3, "4": 4, "5": 5}
        if all(x in sym and y in sym for x, y in idx_pairs):
            resolved = {(sym[y], sym[x]) for x, y in idx_pairs}  # (src, dst)
            self.assertEqual(len(idx_pairs), 6, f"expected 6 peer_ok_ terms in can_dist_idx20: {idx_pairs}")
            self.assertEqual(resolved, {(3, 4), (4, 3), (3, 5), (5, 3), (4, 5), (5, 4)})
            self.assertNotRegex(can_body, r"!\s*peer_ok_")

        # 2. scatter_source20_idx / allgather_source20_idx never reference off_hit_.
        for sig in ("int scatter_source20_idx(", "void allgather_source20_idx("):
            body = extract_braced(ep, sig)
            self.assertNotIn("off_hit_", body, f"{sig} must not touch off_hit_")
            self.assertRegex(body, r"require_idx20_disjoint\(")

        # 3. dist_idx20=%d in startup banner; count matches ll_pf_fast=%d occurrences.
        n_ll = graph.count("ll_pf_fast=%d")
        n_di = graph.count("dist_idx20=%d")
        self.assertGreaterEqual(n_ll, 1)
        self.assertEqual(n_di, n_ll, f"dist_idx20=%d count {n_di} != ll_pf_fast=%d count {n_ll}")
        bpos = graph.index("dist_idx20=%d")
        fprintf_start = graph.rindex("std::fprintf(", 0, bpos)
        banner_call = graph[fprintf_start:bpos + 200]
        self.assertIn("ll_pf_fast=%d", banner_call)
        self.assertIn("ready in ", banner_call)
        # Both #if and #else branches of the banner argument list pass dist_idx20_available().
        self.assertGreaterEqual(len(re.findall(r"int\(dist_idx20_available\(\)\)", graph)), 2)

        # 4. B70_DSV41_DIST_IDX20 uses env_flag_on_default_true.
        self.assertRegex(
            graph + "\n" + ep,
            r'env_flag_on_default_true\s*\(\s*"B70_DSV41_DIST_IDX20"\s*\)',
        )

        # 5. Mirror ranks' .cat (not .q) used for rank-4/rank-5 topk, inside try/catch(...) with queue drain.
        try_body = extract_braced(graph, "bool try_dist_idx20(")
        # Either r4.cat / r5.cat bound to ranks[...] (mirror slots 4 and 5) or direct ranks[4].cat / ranks[5].cat.
        direct_cat = re.search(r"ranks\s*\[\s*4\s*\]\s*\.cat", try_body) and re.search(r"ranks\s*\[\s*5\s*\]\s*\.cat", try_body)
        alias_cat = (
            re.search(r"\br4\s*=\s*ranks\s*\[", try_body)
            and re.search(r"\br5\s*=\s*ranks\s*\[", try_body)
            and re.search(r"topk[^;]*\br4\.cat\b[^;]*\br5\.cat\b", try_body)
            and "mirror_ranks_" in try_body
        )
        self.assertTrue(direct_cat or alias_cat, "rank-4/rank-5 topk buffers must come from ranks 4/5 .cat")
        self.assertIsNone(re.search(r"topk[^;]*\b(?:r4|r5|ranks\s*\[\s*[45]\s*\])\.q\b", try_body),
                          "rank 4/5 topk must never write into .q (attention queue/scratch)")
        # try { ... select_lightning_topk ... allgather ... } catch (...) { ... q.wait() ... throw; }
        try_pos = try_body.index("select_lightning_topk")
        try_kw = list(re.finditer(r"\btry\s*\{", try_body[:try_pos]))
        self.assertTrue(try_kw, "missing try { before select_lightning_topk")
        open_try = try_kw[-1].start()
        # Extract exact try block by brace matching from the try's opening brace.
        brace = try_body.index("{", open_try)
        depth = 0
        end_try = None
        for i in range(brace, len(try_body)):
            if try_body[i] == "{":
                depth += 1
            elif try_body[i] == "}":
                depth -= 1
                if depth == 0:
                    end_try = i + 1
                    break
        self.assertIsNotNone(end_try)
        try_block = try_body[open_try:end_try]
        self.assertIn("select_lightning_topk", try_block)
        self.assertIn("allgather_source20_idx", try_block)
        catch_m = re.search(r"catch\s*\(\s*\.\.\.\s*\)\s*\{", try_body[end_try:])
        self.assertIsNotNone(catch_m, "missing catch (...) around distributed select/allgather")
        cstart = end_try + catch_m.start()
        cbrace = try_body.index("{", cstart)
        depth = 0
        cend = None
        for i in range(cbrace, len(try_body)):
            if try_body[i] == "{":
                depth += 1
            elif try_body[i] == "}":
                depth -= 1
                if depth == 0:
                    cend = i + 1
                    break
        catch_block = try_body[cstart:cend]
        self.assertRegex(catch_block, r"\.q\.wait(?:_and_throw)?\s*\(\s*\)|\.wait(?:_and_throw)?\s*\(\s*\)")
        self.assertIn("throw;", catch_block)


if __name__ == "__main__":
    only_cpp = "--cpp-only" in sys.argv
    if only_cpp:
        sys.argv.remove("--cpp-only")
    names = ["test_cpp_plan_and_mock_ipc"] if only_cpp else None
    if names is not None:
        suite = unittest.TestSuite(
            DeepSeek41W30BDistIdx20CpuTests(n) for n in names
        )
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W30BDistIdx20CpuTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("W30B_DIST_IDX20_CPU_TEST PASS")
        sys.exit(0)
    sys.exit(1)
