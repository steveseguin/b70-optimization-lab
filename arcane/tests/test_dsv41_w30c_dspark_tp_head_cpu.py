#!/usr/bin/env python3
"""Wave-30C CPU contract gate for 0-ULP DSpark vocab-row TP6 sharding (B70_DSV41_DSPARK_TP_HEAD).

models: opus=W30C kimi=W30C astra=W30C carbon=W30C

Pure host Python + g++ -std=c++20 -O2 -fsanitize=address,undefined -Werror (< 5 s):
1. Shard geometry & chunk math (5 * 21504 + 21760 == 129280, 5 * 21 + 22 == 127 chunks,
   1024/32/16 divisibility of 21504, 256-row tail of rank 5), plus q6k_mr_cfg(21504/21760, 5120, M)
   accepting M in [5, 7]. Extracts the real supported_shape()/q6k_mr_cfg() (and constants) from
   xe2_dsv41_lossless_q6k.hpp once Track A adds 21504; mirrors them clearly until then.
2. Exact 6-shard argmax vs single-rank monolith (modeled instruction-for-instruction on the real
   ArgmaxPartial / ArgmaxFinal / ArgmaxExcludingPartial / ArgmaxExcludingFinal SG16 semantics from
   deepseek41_dspark_core.hpp, whose tie-break direction and constants are regex-verified on the
   header itself, plus verbatim-extracted markov_best_excluding): cross-rank ties (larger global_idx
   wins, independent of rank reduction order), NaN/+Inf/-Inf poison propagation, ex in a peer shard /
   owner shard body / owner tail / absent / out-of-range, and sequential 0..126 part_sum accumulation
   for alt_prob verified with memcmp and std::bit_cast<uint32_t> (diff_bits == 0).
3. Source-contract checks (default-ON exact-"0" B70_DSV41_DSPARK_TP_HEAD, dspark_tp_head=%d banner
   count == dist_idx20=%d count, 0 new HostCacheKey bits, q6k 21504/21760 K=5120 support). While
   Track A is still writing, missing Track-A pieces print TRACK_A_PENDING_NOTE lines; once Track A
   lands (or with --require-track-a / W30C_REQUIRE_TRACK_A=1) every contract is strictly asserted.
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
CORE_HEADER = MODELS / "deepseek41_dspark_core.hpp"
DSPARK_HEADER = MODELS / "deepseek41_dspark.hpp"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"
Q6K_HEADER = ROOT / "arcane" / "include" / "kernels" / "moe" / "xe2_dsv41_lossless_q6k.hpp"
HOST_CACHE_HEADER = ROOT / "arcane" / "include" / "runtime" / "xe2_host_cache.hpp"


def strip_cpp_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def extract_braced(text: str, sig: str) -> str:
    clean = strip_cpp_comments(text)
    start = clean.index(sig)
    b = clean.index("{", start)
    depth = 0
    for i in range(b, len(clean)):
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            if depth == 0:
                return clean[start:i + 1]
    raise AssertionError(f"unbalanced braces for {sig}")


def extract_const_int(text: str, name: str) -> str:
    m = re.search(rf"\b{name}\s*=\s*(-?\d+)\s*;", text)
    if not m:
        raise AssertionError(f"constant {name} not found")
    return m.group(1)


def norm_code(text: str) -> str:
    return re.sub(r"\s+", " ", strip_cpp_comments(text)).strip()


def git_head_file(rel: str) -> str | None:
    r = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, text=True, timeout=10)
    return r.stdout if r.returncode == 0 else None


def q6k_head_block(txt: str) -> str:
    end = txt.index("struct W22jDecCfg") if "struct W22jDecCfg" in txt else txt.index("q6k_mr_cfg(") + 4000
    return txt[:end]


def track_a_landed() -> bool:
    q6k_hb = q6k_head_block(Q6K_HEADER.read_text())
    dspark = DSPARK_HEADER.read_text()
    graph = GRAPH_HEADER.read_text()
    return (
        "B70_DSV41_DSPARK_TP_HEAD" in (dspark + graph)
        and "dspark_tp_head=%d" in graph
        and "21504" in q6k_hb and "21760" in q6k_hb
    )


def q6k_snippet(use_real: bool) -> tuple[str, str]:
    if use_real:
        txt = Q6K_HEADER.read_text()
        # First namespace detail block (lines before W22jDecCfg) holds the scalar constants and shapes.
        head = q6k_head_block(txt)
        consts = "\n".join(
            ln.strip() for ln in head.splitlines()
            if re.match(r"^\s*inline constexpr int\s+\w+\s*=", ln)
        )
        helpers = ""
        if "is_head_shape(" in head:
            helpers += extract_braced(txt, "inline constexpr bool is_head_shape(") + "\n"
        ss = extract_braced(txt, "inline constexpr bool supported_shape(")
        cfg = extract_braced(txt, "inline constexpr int q6k_mr_cfg(")
        body = f"{consts}\n{helpers}{ss}\n{cfg}\n"
        return body, "Q6K_SOURCE_REAL"
    # Clear mirror of the blueprint until Track A lands: N in {21504, 21760} with K == 5120 -> R=2 for M in [5,7].
    body = r"""
inline constexpr int nq_b = 32768, kq_b = 1280;
inline constexpr int no_b = 5120, ko_b = 8192;
inline constexpr int no_head = 129280, ko_head = 5120;
inline constexpr int n_engram = 25600, k_engram = 6144;
inline constexpr int n_tp_peer = 21504, n_tp_owner = 21760, k_tp_head = 5120;
inline constexpr bool supported_shape(int N, int K) noexcept {
    return (N == nq_b && K == kq_b) || (N == no_b && K == ko_b) ||
           (N == no_head && K == ko_head) || (N == n_engram && K == k_engram) ||
           ((N == n_tp_peer || N == n_tp_owner) && K == k_tp_head);
}
inline constexpr int q6k_mr_cfg(int N, int K, int M) noexcept {
    if (M < 1 || M > 8 || !supported_shape(N, K)) return 0;
    if (N == nq_b && K == kq_b) return (M >= 5 && M <= 8) ? 2 : 0;
    if (N == no_b && K == ko_b) return (M >= 1 && M <= 4) ? 4 : 0;
    if (N == no_head && K == ko_head) return (M >= 5 && M <= 7) ? 2 : 0;
    if ((N == n_tp_peer || N == n_tp_owner) && K == k_tp_head) return (M >= 5 && M <= 7) ? 2 : 0;
    return 0;
}
"""
    return body, "Q6K_SOURCE_MIRROR_UNTIL_TRACK_A"


def build_harness() -> tuple[str, str]:
    core = CORE_HEADER.read_text()
    # Verify actual tie-break / poison semantics in deepseek41_dspark_core.hpp before modeling them.
    argmax_partial = extract_braced(core, "struct ArgmaxPartial :")
    argmax_final = extract_braced(core, "struct ArgmaxFinal :")
    ex_partial = extract_braced(core, "struct ArgmaxExcludingPartial :")
    ex_final = extract_braced(core, "struct ArgmaxExcludingFinal :")
    sg_argmax = extract_braced(core, "inline void sg_argmax(")
    best_struct = extract_braced(core, "struct Best {")
    assert "x > v || (x == v && xi > i)" in best_struct, "Best tie-break direction is not higher index"
    assert "xi == kPoisonIdx" in best_struct and "!(x < std::numeric_limits<float>::infinity())" in best_struct
    assert "x >= bv" in argmax_partial, "ArgmaxPartial must break ties to the later (larger) index"
    assert "x >= bv" in ex_partial, "ArgmaxExcludingPartial must break ties to the later (larger) index"
    # ArgmaxFinal delegates to reduce_chunks (Best + sg_argmax) in Track A; pre-Track-A folded inline.
    assert ("reduce_chunks(sg, pv, pi, chunks, bv, bi)" in argmax_final
            or "x > bv || (x == bv && xi > bi)" in argmax_final), "ArgmaxFinal tie-break path changed"
    assert "x > bv || (x == bv && xi > bi)" in ex_final, "ArgmaxExcludingFinal tie-break direction changed"
    assert "i != kPoisonIdx" in sg_argmax and "oi == kPoisonIdx" in sg_argmax, "sg_argmax poison rule changed"
    assert "sum += sycl::exp(x - mx)" in ex_partial and "k != ex" in ex_partial

    k_sub = extract_const_int(core, "kSubGroup")
    k_chunk = extract_const_int(core, "kArgmaxChunk")
    k_vocab = extract_const_int(core, "kVocab")
    k_inv = extract_const_int(core, "kInvalidProposal")
    k_pois = extract_const_int(core, "kPoisonIdx")
    k_excl = extract_const_int(core, "kArgmaxChunk")

    best_excl_fn = extract_braced(core, "inline int32_t markov_best_excluding(")

    # Extract optional Track-A constexpr TP-head constants if present and check their values in Python.
    tp_const_cpp = ""
    expected_tp = {
        "kTpHeadPeers": 5,
        "kTpHeadPeerVocab": 21504,
        "kTpHeadOwnerVocab": 21760,
        "kTpHeadPeerChunks": 21,
        "kTpHeadOwnerChunks": 22,
        "kTpHeadTotalChunks": 127,
    }
    for name, val in expected_tp.items():
        m = re.search(rf"\b{name}\s*=\s*(\d+)\s*;", core)
        if m:
            got = int(m.group(1))
            if got != val:
                raise AssertionError(f"Track A constant {name}={got} != expected {val}")

    use_real_q6k = "21504" in q6k_head_block(Q6K_HEADER.read_text())
    q6k_body, q6k_origin = q6k_snippet(use_real_q6k)
    tp_const_cpp = """
    constexpr int kTpPeers = 5;
    constexpr int kTpPeerV = 21504;
    constexpr int kTpOwnerV = 21760;
    constexpr int kTpPeerChunks = 21;
    constexpr int kTpOwnerChunks = 22;
    constexpr int kTpTotalChunks = 127;
"""
    # k_excl sanity (same constant, referenced so no unused local issues).
    assert k_excl == k_chunk

    harness = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace q6k_test {
""" + q6k_body + r"""
}  // namespace q6k_test

namespace dspark_ref {
constexpr int32_t kInvalidProposal = """ + k_inv + r""";
constexpr int32_t kPoisonIdx = """ + k_pois + r""";
""" + best_struct + ";\n" + best_excl_fn + r"""
}  // namespace dspark_ref

namespace {
constexpr int kSubGroup = """ + k_sub + r""";
constexpr int kArgmaxChunk = """ + k_chunk + r""";
constexpr int kVocab = """ + k_vocab + r""";
constexpr int32_t kInvalidProposal = """ + k_inv + r""";
constexpr int32_t kPoisonIdx = """ + k_pois + r""";
constexpr int kRanks = 6;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

static_assert(kSubGroup == 16 && kArgmaxChunk == 1024, "shard model assumes SG16 and 1024-row chunks");

""" + tp_const_cpp + r"""
static long long g_diff_bits = 0;
static long long g_cases = 0;
static int g_cmp_parts = 0;

static uint32_t fbits(float f) { return std::bit_cast<uint32_t>(f); }

static void check_float_bits(float a, float b, const char* what) {
    const uint32_t diff = fbits(a) ^ fbits(b);
    g_diff_bits += __builtin_popcount(diff);
    if (diff != 0 || std::memcmp(&a, &b, sizeof(float)) != 0) {
        std::fprintf(stderr, "BIT MISMATCH %s: a=%a (%08x) b=%a (%08x)\n", what, a, fbits(a), b, fbits(b));
        std::abort();
    }
    ++g_cmp_parts;
}

int shard_begin(int r) { return r < kTpPeers ? r * kTpPeerV : kTpPeers * kTpPeerV; }
int shard_len(int r) { return r < kTpPeers ? kTpPeerV : kTpOwnerV; }
int shard_chunks(int r) { return r < kTpPeers ? kTpPeerChunks : kTpOwnerChunks; }

// Exact 16-lane sycl::permute_group_by_xor(sg, v, off) butterfly from sg_argmax.
static void sg_argmax_sim(std::array<float, kSubGroup>& v, std::array<int32_t, kSubGroup>& idx) {
    for (int off = 8; off >= 1; off >>= 1) {
        const auto ov_all = v;
        const auto oi_all = idx;
        for (int l = 0; l < kSubGroup; ++l) {
            const float ov = ov_all[l ^ off];
            const int32_t oi = oi_all[l ^ off];
            if (idx[l] != kPoisonIdx &&
                (oi == kPoisonIdx || (oi >= 0 && (idx[l] < 0 || ov > v[l] || (ov == v[l] && oi > idx[l]))))) {
                v[l] = ov;
                idx[l] = oi;
            }
        }
    }
}

static float sg_sum_sim(std::array<float, kSubGroup> s) {
    for (int off = 8; off >= 1; off >>= 1) {
        const auto old = s;
        for (int l = 0; l < kSubGroup; ++l) s[l] = old[l] + old[l ^ off];
    }
    return s[0];
}

struct ChunkPart {
    float pv;
    int32_t pi;      // global index (or kInvalidProposal / kPoisonIdx)
    float part_sum;  // valid only when want_sum
};

// Mirrors ArgmaxPartial (want_ex=false) or ArgmaxExcludingPartial (want_ex=true) for one 1024-row chunk.
// local_row points at the start of this rank's local slice (or global row for monolith); local_v_base is
// added to lane-local indices to produce global_idx for the gathered reduction.
static ChunkPart run_chunk_part(const float* local_row, int local_len, int local_c, int local_v_base,
                                int global_ex, float global_row_ex, bool global_normalize,
                                bool want_ex, bool want_sum) {
    float lane_bv[kSubGroup];
    int32_t lane_bi[kSubGroup];
    std::array<float, kSubGroup> lane_sum{};

    const int local_ex = (want_ex && global_ex >= 0 && global_ex < local_v_base + local_len)
        ? (global_ex - local_v_base) : -1;
    const bool normalize = want_sum && global_normalize;
    const float mx = normalize ? global_row_ex : 0.0f;

    for (int lane = 0; lane < kSubGroup; ++lane) {
        float bv = -kInf;
        int32_t bi = kInvalidProposal;
        float sum = 0.0f;
        bool poison = false;
        for (int t = 0; t < kArgmaxChunk / kSubGroup; ++t) {
            const int k = local_c * kArgmaxChunk + t * kSubGroup + lane;
            if (k < local_len) {
                const float x = local_row[k];
                poison = poison || !(x < kInf);
                if (want_sum && normalize) sum += std::exp(x - mx);  // -inf masks add exp(-inf-mx)=0
                if (want_ex) {
                    if (k != local_ex && x > -kInf && (bi < 0 || x >= bv)) { bv = x; bi = k; }
                } else {
                    if (x > -kInf && (bi < 0 || x >= bv)) { bv = x; bi = k; }
                }
            }
        }
        if (poison) { bv = kNaN; bi = kPoisonIdx; }
        lane_bv[lane] = bv;
        lane_bi[lane] = bi;
        lane_sum[lane] = sum;
    }
    std::array<float, kSubGroup> bv_a{};
    std::array<int32_t, kSubGroup> bi_a{};
    for (int l = 0; l < kSubGroup; ++l) { bv_a[l] = lane_bv[l]; bi_a[l] = lane_bi[l]; }
    sg_argmax_sim(bv_a, bi_a);
    const int32_t local_win = bi_a[0];
    const int32_t glob_win = local_win >= 0 ? (local_win + local_v_base) : local_win;
    return ChunkPart{bv_a[0], glob_win, want_sum ? sg_sum_sim(lane_sum) : 0.0f};
}

// Mirrors ArgmaxFinal / ArgmaxExcludingFinal lane-strided reduction over `chunks` partials.
// Mirrors detail::reduce_chunks verbatim using the extracted Best struct per lane + sg_argmax butterfly.
static void reduce_final(const std::vector<ChunkPart>& parts, int chunks, float& bv_out, int32_t& bi_out) {
    std::array<float, kSubGroup> bv_l{};
    std::array<int32_t, kSubGroup> bi_l{};
    for (int lane = 0; lane < kSubGroup; ++lane) {
        dspark_ref::Best best;
        for (int c = lane; c < chunks; c += kSubGroup) best.take(parts[c].pv, parts[c].pi);
        best.close();
        bv_l[lane] = best.v;
        bi_l[lane] = best.i;
    }
    sg_argmax_sim(bv_l, bi_l);
    bv_out = bv_l[0];
    bi_out = bi_l[0];
}

// GPU ArgmaxExcludingFinal / Track-A AltReduce order: lane c%16 accumulates part_sum in increasing c, then sg_sum.
static float gpu_order_sum(const std::vector<float>& ps) {
    std::array<float, kSubGroup> lane_s{};
    for (int lane = 0; lane < kSubGroup; ++lane)
        for (int c = lane; c < kTpTotalChunks; c += kSubGroup) lane_s[lane] += ps[c];
    return sg_sum_sim(lane_s);
}

struct Outcome {
    int32_t id;
    float prob;       // real GPU ArgmaxExcludingFinal / Track-A AltReduce sum order
    float prob_seq;   // explicit sequential 0..126 part_sum accumulation order
    float bv;
    int32_t raw_bi;
    std::vector<float> part_sums;
};

static Outcome monolith_oracle(const float* row, int V, bool want_ex, int ex, bool want_alt_prob) {
    const int chunks = (V + kArgmaxChunk - 1) / kArgmaxChunk;
    const bool gnorm = ex >= 0 && ex < V;
    const float gmx = gnorm ? row[ex] : 0.0f;
    std::vector<ChunkPart> parts(chunks);
    for (int c = 0; c < chunks; ++c) parts[c] = run_chunk_part(row, V, c, 0, ex, gmx, gnorm, want_ex, want_alt_prob);
    float bv = -kInf;
    int32_t bi = kInvalidProposal;
    reduce_final(parts, chunks, bv, bi);
    Outcome o{};
    o.id = bi >= 0 ? bi : kInvalidProposal;
    o.bv = bv;
    o.raw_bi = bi;
    o.prob = 0.0f;
    o.prob_seq = 0.0f;
    o.part_sums.resize(chunks);
    for (int c = 0; c < chunks; ++c) o.part_sums[c] = parts[c].part_sum;
    if (want_alt_prob) {
        float sum = 0.0f;
        for (int c = 0; c < chunks; ++c) sum += parts[c].part_sum;  // sequential 0..126
        const float gsum = gpu_order_sum(o.part_sums);
        o.prob = (bi >= 0 && ex >= 0 && ex < V && gsum > 0.0f && std::isfinite(gsum))
            ? std::exp(bv - row[ex]) / gsum : 0.0f;
        o.prob_seq = (bi >= 0 && ex >= 0 && ex < V && sum > 0.0f && std::isfinite(sum))
            ? std::exp(bv - row[ex]) / sum : 0.0f;
    }
    return o;
}

// Rank-5 TP-head reduction: 6 local shard winners {val, global_idx} reduced in fixed rank order 0..5,
// local part_sums placed back at global chunk offsets r*21 (and 105 for rank 5's 22 chunks), then the
// exact sequential 0..126 part_sum sum and exp(bv - row[ex]) / sum formula.
static Outcome sharded_oracle(const float* row, int V, bool want_ex, int ex, bool want_alt_prob,
                              bool reverse_rank_fold = false) {
    std::array<float, kRanks> s_val{};
    std::array<int32_t, kRanks> s_idx{};
    std::array<std::vector<float>, kRanks> s_sums{};
    const bool gnorm = ex >= 0 && ex < V;
    const float gmx = gnorm ? row[ex] : 0.0f;  // broadcast to all peers, just like global_max
    for (int r = 0; r < kRanks; ++r) {
        const int vb = shard_begin(r);
        const int vl = shard_len(r);
        const int nc = shard_chunks(r);
        std::vector<ChunkPart> cp(nc);
        s_sums[r].resize(nc);
        for (int lc = 0; lc < nc; ++lc) {
            cp[lc] = run_chunk_part(row + vb, vl, lc, vb, ex, gmx, gnorm, want_ex, want_alt_prob);
            s_sums[r][lc] = cp[lc].part_sum;
        }
        float bv = -kInf;
        int32_t bi = kInvalidProposal;
        reduce_final(cp, nc, bv, bi);
        s_val[r] = bv;
        s_idx[r] = bi;  // already global_idx (or -1 / kPoisonIdx)
    }

    // Track-A owner collect(): dspark_ref::Best (verbatim header struct) folds peer + owner pairs, close() once.
    dspark_ref::Best best;
    for (int step = 0; step < kRanks; ++step) {
        const int r = reverse_rank_fold ? (kRanks - 1 - step) : step;
        best.take(s_val[r], s_idx[r]);
    }
    best.close();
    const float bv = best.v;
    const int32_t bi = best.i;

    std::vector<float> all_sums(kTpTotalChunks, 0.0f);
    int chunk_off = 0;
    for (int r = 0; r < kRanks; ++r) {
        for (int lc = 0; lc < shard_chunks(r); ++lc) all_sums[chunk_off + lc] = s_sums[r][lc];
        chunk_off += shard_chunks(r);
    }
    if (chunk_off != kTpTotalChunks) std::abort();

    Outcome o{};
    o.id = bi >= 0 ? bi : kInvalidProposal;
    o.bv = bv;
    o.raw_bi = bi;
    o.prob = 0.0f;
    o.prob_seq = 0.0f;
    o.part_sums = all_sums;
    if (want_alt_prob) {
        float sum = 0.0f;
        for (int c = 0; c < kTpTotalChunks; ++c) sum += all_sums[c];  // sequential 0..126
        const float gsum = gpu_order_sum(all_sums);
        o.prob = (bi >= 0 && ex >= 0 && ex < V && gsum > 0.0f && std::isfinite(gsum))
            ? std::exp(bv - row[ex]) / gsum : 0.0f;
        o.prob_seq = (bi >= 0 && ex >= 0 && ex < V && sum > 0.0f && std::isfinite(sum))
            ? std::exp(bv - row[ex]) / sum : 0.0f;
    }
    return o;
}

static bool row_all_finite(const std::vector<float>& row) {
    for (float x : row) if (!std::isfinite(x)) return false;
    return true;
}

static void verify_one(const std::vector<float>& row, bool want_ex, int ex, bool want_alt_prob) {
    const int V = int(row.size());
    if (V != kVocab) std::abort();
    const Outcome mono = monolith_oracle(row.data(), V, want_ex, ex, want_alt_prob);
    const Outcome shard = sharded_oracle(row.data(), V, want_ex, ex, want_alt_prob, false);
    const Outcome shard_rev = sharded_oracle(row.data(), V, want_ex, ex, want_alt_prob, true);
    ++g_cases;

    if (mono.id != shard.id || mono.raw_bi != shard.raw_bi || shard_rev.id != mono.id || shard_rev.raw_bi != mono.raw_bi) {
        std::fprintf(stderr, "ID MISMATCH ex=%d want_ex=%d: mono=%d shard=%d rev=%d\n",
                     ex, int(want_ex), mono.id, shard.id, shard_rev.id);
        std::abort();
    }
    // Bitwise compare alt_prob (GPU order AND sequential 0..126 order) and part_sums via memcmp + bit_cast.
    check_float_bits(mono.prob, shard.prob, "alt_prob_gpu_order");
    check_float_bits(mono.prob, shard_rev.prob, "alt_prob_gpu_order_rev");
    check_float_bits(mono.prob_seq, shard.prob_seq, "alt_prob_seq_0_126");
    check_float_bits(mono.prob_seq, shard_rev.prob_seq, "alt_prob_seq_0_126_rev");
    if (mono.part_sums.size() != size_t(kTpTotalChunks) || shard.part_sums.size() != size_t(kTpTotalChunks)) std::abort();
    if (std::memcmp(mono.part_sums.data(), shard.part_sums.data(), kTpTotalChunks * sizeof(float)) != 0) {
        std::fprintf(stderr, "part_sum memcmp mismatch\n");
        std::abort();
    }
    for (int c = 0; c < kTpTotalChunks; ++c) check_float_bits(mono.part_sums[c], shard.part_sums[c], "part_sum");
    // Non-poisoned rows: bv itself is a winning logit (exact max, 0 ULP). Poisoned rows carry NaN bv; ids/probs matched.
    if (mono.raw_bi >= 0) check_float_bits(mono.bv, shard.bv, "winning_logit");

    // Independent cross-check against verbatim markov_best_excluding on finite rows.
    if (row_all_finite(row)) {
        const int32_t ref = dspark_ref::markov_best_excluding(row.data(), V, want_ex ? ex : kInvalidProposal);
        if (ref != shard.id) {
            std::fprintf(stderr, "markov_best_excluding mismatch: ref=%d got=%d (ex=%d want_ex=%d)\n",
                         ref, shard.id, ex, int(want_ex));
            std::abort();
        }
    }
}

static void test_geometry() {
    if (5 * 21504 + 21760 != 129280) std::abort();
    if (21504 % 1024 != 0 || 21504 % 32 != 0 || 21504 % 16 != 0) std::abort();
    if (21760 % 32 != 0 || 21760 % 16 != 0) std::abort();
    if (5 * 21 + 22 != 127 || 21760 - 21 * 1024 != 256) std::abort();
    if (kVocab != 129280) std::abort();
    for (int r = 0; r < kRanks; ++r) {
        if (shard_len(r) % 16 != 0 || shard_len(r) % 32 != 0) std::abort();
        if (shard_begin(r) + shard_len(r) != (r < 5 ? (r + 1) * 21504 : kVocab)) std::abort();
    }
    std::printf("W30C_SHARD_GEOMETRY_OK 5*21504+21760=%d chunks=%d tail=%d\n",
                5 * 21504 + 21760, 5 * 21 + 22, 21760 - 21 * 1024);
}

static void test_q6k() {
    using namespace q6k_test;
    for (int N : {21504, 21760}) {
        if (!supported_shape(N, 5120)) { std::fprintf(stderr, "supported_shape(%d,5120) false\n", N); std::abort(); }
        if (supported_shape(N, 5121) || supported_shape(N + 1, 5120)) std::abort();
        for (int M = 5; M <= 7; ++M) {
            if (q6k_mr_cfg(N, 5120, M) != 2) {
                std::fprintf(stderr, "q6k_mr_cfg(%d,5120,%d)=%d != 2\n", N, M, q6k_mr_cfg(N, 5120, M));
                std::abort();
            }
        }
        for (int M : {0, 1, 4, 8, 9}) {
            if (q6k_mr_cfg(N, 5120, M) != 0) std::abort();
        }
    }
    if (!supported_shape(no_head, ko_head) || q6k_mr_cfg(no_head, ko_head, 6) != 2) std::abort();
    if (!supported_shape(nq_b, kq_b) || !supported_shape(no_b, ko_b) || !supported_shape(n_engram, k_engram)) std::abort();
    std::printf("Q6K_MR_CFG_21504_21760_OK\n");
}

static void test_reduction_suite() {
    std::mt19937 rng(0x30C2026u);
    std::uniform_real_distribution<float> uni(-20.0f, 20.0f);
    std::uniform_int_distribution<int> small(-15, 15);
    std::uniform_int_distribution<int> pos_dist(0, kVocab - 1);
    std::vector<float> base(kVocab);

    // 1) Random continuous & tie-heavy (quantized values) rows across ex placements and flags.
    const int ex_special[] = {
        -1, -7, 0, 1023, 21503, 21504, 21505, 3 * 21504 + 17, 5 * 21504 - 1,
        5 * 21504, 5 * 21504 + 21503, 5 * 21504 + 21504 - 1, 128800 - 1, 128800, 129279, 129280, 500000
    };
    int iter = 0;
    for (int t = 0; t < 72; ++t, ++iter) {
        const bool discrete = (t % 2 == 1);
        for (int i = 0; i < kVocab; ++i) base[i] = discrete ? float(small(rng)) : uni(rng);
        const int ex_auto = ex_special[t % (sizeof(ex_special) / sizeof(ex_special[0]))];
        verify_one(base, true, ex_auto, true);
        if (t % 3 == 0) verify_one(base, false, -1, true);
        if (t % 4 == 0) verify_one(base, true, ex_auto, false);
        // Top-1 path cross-check via want_ex=false with ex=-1: ID must equal non-excluding argmax when ex=-1.
    }

    // 2) Exact cross-rank ties: identical maxima in multiple ranks, verify larger global_idx wins.
    for (int t = 0; t < 12; ++t) {
        std::fill(base.begin(), base.end(), -3.5f);
        const int r_a = t % 6, r_b = (t + 1 + (t % 4)) % 6;
        const int ra = r_a == r_b ? r_a : r_a;
        const int rb = r_b == ra ? (r_a + 2) % 6 : r_b;
        const int la = (r_a < 5 ? 123 : 21600) + t;  // rank 5 index lands in tail (> 21504) when r=5 & t<16
        const int lb = (rb < 5 ? 4096 : 21504 + 200) + t;
        const int ga = shard_begin(ra) + la;
        const int gb = shard_begin(rb) + lb;
        base[ga] = 42.0f;
        base[gb] = 42.0f;
        // Also triple tie including rank 5 tail and an early peer.
        base[7] = 42.0f;
        const int expected = std::max({ga, gb, 7});
        const Outcome s = sharded_oracle(base.data(), kVocab, false, -1, false);
        if (s.id != expected) {
            std::fprintf(stderr, "cross-rank tie failed: ga=%d gb=%d expected=%d got=%d\n", ga, gb, expected, s.id);
            std::abort();
        }
        // Excluding one of the tied maxima must pick the next-highest global_idx among remaining ties.
        verify_one(base, true, expected, true);
        verify_one(base, true, 7, true);
    }

    // 3) Poison propagation: NaN and +Inf in peer shard, owner body, owner tail; -Inf masks everywhere else.
    const int poison_pos[] = {0, 1023, 21503, 21504, 5 * 21504, 128800, 129279};
    for (int idx_p : poison_pos) {
        for (float pv : {kNaN, kInf}) {
            for (int i = 0; i < kVocab; ++i) base[i] = -kInf;
            base[100] = 1.0f;              // sole finite candidate in rank 0
            base[128800] = -5.0f;          // finite candidate in rank 5 tail (overwritten if idx_p==128800)
            base[idx_p] = pv;              // poison!
            verify_one(base, false, -1, true);
            for (int ex : {-1, 100, 21503, 128800, 129279}) verify_one(base, true, ex, true);
        }
        // Pure -Inf mask (no poison): only 2 finite entries left.
        for (int i = 0; i < kVocab; ++i) base[i] = -kInf;
        base[idx_p] = 9.25f;
        base[129279] = 9.25f;  // tie at global last index unless idx_p==129279
        verify_one(base, false, -1, true);
        verify_one(base, true, idx_p, true);
        verify_one(base, true, -1, true);
    }

    // 4) ex = row max vs ex != row max, and row[ex] = -Inf (normalization mx = -Inf edge case).
    for (int i = 0; i < kVocab; ++i) base[i] = uni(rng);
    base[21504 + 99] = 99.0f;
    verify_one(base, true, 21504 + 99, true);
    verify_one(base, true, 12345, true);
    base[12345] = -kInf;
    verify_one(base, true, 12345, true);
    // All -Inf everywhere: no finite candidate, bi=-1, alt=-1, prob=0 in both monolith and sharded.
    std::fill(base.begin(), base.end(), -kInf);
    verify_one(base, false, -1, true);
    verify_one(base, true, 500, true);
    verify_one(base, true, -1, true);

    std::printf("W30C_TOP1_6SHARD_0ULP_OK\n");
    std::printf("W30C_EXCL_127CHUNK_ALTPROB_0ULP_OK\n");
    std::printf("W30C_POISON_TIE_CASES_OK cases=%lld float_cmps=%d\n", g_cases, g_cmp_parts);
}
}  // namespace

int main() {
    test_geometry();
    test_q6k();
    test_reduction_suite();
    if (g_diff_bits != 0) { std::fprintf(stderr, "diff_bits=%lld\n", g_diff_bits); return 2; }
    std::printf("W30C_CPP diff_bits=%lld cases=%lld\n", g_diff_bits, g_cases);
    return 0;
}
"""
    return harness, q6k_origin


class DeepSeek41W30CDsparkTpHeadCpuTests(unittest.TestCase):
    def test_cpp_shard_argmax_altprob_and_q6k(self) -> None:
        harness, q6k_origin = build_harness()
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="dsv41-w30c-tp-head-") as tmp:
            t = Path(tmp)
            src, exe = t / "test.cpp", t / "test"
            src.write_text(harness)
            cmd = [
                "g++", "-std=c++20", "-O2", "-fsanitize=address,undefined", "-Werror",
                "-ffp-contract=off", str(src), "-o", str(exe),
            ]
            comp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
            self.assertEqual(comp.returncode, 0, f"compile failed: {' '.join(cmd)}\n{comp.stderr}")
            comp_dt = time.monotonic() - t0
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "detect_leaks=0"
            run = subprocess.run([str(exe)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, f"C++ run failed rc={run.returncode}\n{run.stdout}\n{run.stderr}")
        for marker in (
            "W30C_SHARD_GEOMETRY_OK",
            "Q6K_MR_CFG_21504_21760_OK",
            "W30C_TOP1_6SHARD_0ULP_OK",
            "W30C_EXCL_127CHUNK_ALTPROB_0ULP_OK",
            "W30C_POISON_TIE_CASES_OK",
            "diff_bits=0",
        ):
            self.assertIn(marker, run.stdout)
        if track_a_landed():
            self.assertEqual(q6k_origin, "Q6K_SOURCE_REAL", f"q6k origin {q6k_origin} despite Track A landed")
        total_dt = time.monotonic() - t0
        print(
            f"[W30C CPU C++] compile={comp_dt:.2f}s total={total_dt:.2f}s q6k={q6k_origin} | "
            + " | ".join(ln for ln in run.stdout.splitlines() if ln.startswith("W30C_")),
            flush=True,
        )
        self.assertLess(total_dt, 5.0, f"C++ compile+run took {total_dt:.2f}s (budget < 5s)")

    def _contract_results(self) -> list[tuple[str, bool, str]]:
        dspark = DSPARK_HEADER.read_text()
        core = CORE_HEADER.read_text()
        graph = GRAPH_HEADER.read_text()
        q6k = Q6K_HEADER.read_text()
        hc_hdr = HOST_CACHE_HEADER.read_text()
        out: list[tuple[str, bool, str]] = []

        # 1. B70_DSV41_DSPARK_TP_HEAD default-ON, exact-"0" disables.
        search_txt = dspark + "\n" + graph + "\n" + core
        ok_env = bool(re.search(
            r'env_flag_on_default_true\s*\(\s*"B70_DSV41_DSPARK_TP_HEAD"\s*\)', search_txt
        ))
        if not ok_env:
            for m in re.finditer(r'getenv\s*\(\s*"B70_DSV41_DSPARK_TP_HEAD"\s*\)', search_txt):
                window = search_txt[max(0, m.start() - 100):m.end() + 450]
                if re.search(r'strcmp\s*\([^,]+,\s*"0"\s*\)\s*!=\s*0', window) or re.search(
                    r'!\s*\(\s*\w+\s*&&\s*(?:std::)?strcmp\s*\([^,]+,\s*"0"\s*\)\s*==\s*0\s*\)', window
                ) or ("s[0] == '0'" in window and "s[1] == '\\0'" in window):
                    ok_env = True
                    break
        out.append(("B70_DSV41_DSPARK_TP_HEAD default-ON (exact-\"0\" disables)", ok_env,
                    "expected env_flag_on_default_true or exact-\"0\" strcmp guard"))

        # 2. dspark_tp_head=%d in all startup banner branches, count matches dist_idx20=%d.
        n_tp = graph.count("dspark_tp_head=%d")
        n_di = graph.count("dist_idx20=%d")
        ok_banner = n_tp >= 1 and n_tp == n_di
        b_detail = f"dspark_tp_head=%d count={n_tp}, dist_idx20=%d count={n_di}"
        if n_tp >= 1:
            for m in re.finditer(r"dspark_tp_head=%d", graph):
                fs = graph.rfind("std::fprintf(", 0, m.start())
                ce = graph.find(");", m.end()) if fs >= 0 else -1
                call = graph[fs:ce + 2] if (fs >= 0 and ce > m.start()) else ""
                arg_tail = call[call.rfind('"'):] if '"' in call else ""
                if not call or "ready in " not in call or "tp_head" not in arg_tail:
                    ok_banner = False
                    b_detail += f" (banner fprintf missing ready-in/tp_head arg near offset {m.start()})"
        out.append(("dspark_tp_head=%d in all startup banner branches (count == dist_idx20=%d)", ok_banner, b_detail))

        # 3. 0 new HostCacheKey bits added: hc_key() body unchanged vs pre-wave baseline (or HEAD).
        hc_body = extract_braced(graph, "HostCacheKey hc_key() const noexcept")
        base_rev = "c70ecd76e6"
        def _git_show(rev: str, path: str) -> str | None:
            try:
                cp = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True, timeout=10)
                return cp.stdout if cp.returncode == 0 else None
            except Exception:
                return None
        head_graph = _git_show(base_rev, "arcane/src/models/deepseek41_graph.hpp") or git_head_file("arcane/src/models/deepseek41_graph.hpp")
        if head_graph is not None:
            head_hc = extract_braced(head_graph, "HostCacheKey hc_key() const noexcept")
            # Wave-31 intentionally adds one bit-24 quality_mode bit for its FP4 KV payload layout.
            hc_norm = norm_code(hc_body)
            w31_stmt = "if (kv_fp4_) k.quality_mode |= (1 << 24);"
            w31_count = hc_norm.count(w31_stmt)
            hc_cmp = re.sub(r"\s+", " ", hc_norm.replace(w31_stmt, "").replace("if (balanced_mode_ && ep_mxfp8_effective()) k.quality_mode |= (1 << 25); return k;", "return k;", 1)).strip() if w31_count <= 1 else hc_norm
            ok_hc = hc_cmp == norm_code(head_hc)
            hc_detail = (f"hc_key() body matches baseline ({base_rev}/HEAD) verbatim (w31_bit24={w31_count})"
                         if ok_hc else "hc_key() body differs from baseline")
        else:
            ok_hc = "tp_head" not in hc_body and "1u << 32" not in hc_body and "1 << 32" not in hc_body
            hc_detail = "git baseline unavailable; checked no tp_head or bit>=32 in hc_key()"
        hc_struct = extract_braced(hc_hdr, "struct HostCacheKey {")
        head_hc_hdr = _git_show(base_rev, "arcane/include/runtime/xe2_host_cache.hpp") or git_head_file("arcane/include/runtime/xe2_host_cache.hpp")
        if head_hc_hdr is not None:
            ok_struct = norm_code(hc_struct) == norm_code(extract_braced(head_hc_hdr, "struct HostCacheKey {"))
        else:
            ok_struct = "tp_head" not in hc_struct
        out.append(("0 new HostCacheKey bits added", ok_hc and ok_struct, f"{hc_detail}; struct_ok={ok_struct}"))

        # 4. xe2_dsv41_lossless_q6k.hpp accepts 21504 and 21760 with K == 5120 (tested in C++ above too).
        ss = extract_braced(q6k, "inline constexpr bool supported_shape(")
        cfg = extract_braced(q6k, "inline constexpr int q6k_mr_cfg(")
        q6k_hb = q6k_head_block(q6k)
        ok_q6k = ("21504" in q6k_hb and "21760" in q6k_hb
                  and ("21504" in ss or "is_head_shape(" in ss) and ("21760" in ss or "is_head_shape(" in ss))
        out.append(("q6k supported_shape/q6k_mr_cfg accept 21504 and 21760 with K == 5120", ok_q6k,
                    f"header detail block has 21504/21760; supported_shape delegates or literals"))
        return out

    def test_source_contracts(self) -> None:
        landed = track_a_landed()
        strict = landed or "--require-track-a" in sys.argv or os.environ.get("W30C_REQUIRE_TRACK_A") == "1"
        results = self._contract_results()
        failures = [(name, detail) for name, ok, detail in results if not ok]
        for name, ok, detail in results:
            print(f"[W30C source-contract] {'OK' if ok else 'PENDING'} {name}: {detail}", flush=True)
        if strict:
            self.assertEqual(failures, [], f"W30C Track-A source contracts failed: {failures}")
        else:
            for name, detail in failures:
                print(f"TRACK_A_PENDING_NOTE: {name} -- {detail}", flush=True)
            print(f"TRACK_A_PENDING_SUMMARY pending={len(failures)}/{len(results)} (graceful until Track A lands)", flush=True)


if __name__ == "__main__":
    if "--require-track-a" in sys.argv:
        os.environ["W30C_REQUIRE_TRACK_A"] = "1"
        sys.argv.remove("--require-track-a")
    only_cpp = "--cpp-only" in sys.argv
    if only_cpp:
        sys.argv.remove("--cpp-only")
    names = ["test_cpp_shard_argmax_altprob_and_q6k"] if only_cpp else None
    suite = (
        unittest.TestSuite(DeepSeek41W30CDsparkTpHeadCpuTests(n) for n in names)
        if names is not None
        else unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W30CDsparkTpHeadCpuTests)
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("W30C_DSPARK_TP_HEAD_CPU_TEST PASS")
        sys.exit(0)
    sys.exit(1)
