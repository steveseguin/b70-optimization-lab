#!/usr/bin/env python3
"""Wave-19E Track B offline gate (no GPU, no weights, no oneAPI).

Issue #256: Gemma-4 host prefix snapshots keep only the SWA tail rows [row0, pos).
  - `Gemma4Graph::swa_snapshot_row0`, `hc_visit` and `parse_swa_poison_mode` are compiled verbatim from
    gemma4_graph.hpp (with `hc_glue::emit_kv` verbatim from hc_glue.hpp) against host stand-ins;
  - 62,500 (window, P, suffix, q_pos) checks prove every row a later query reads is kept, a row0 + 1 negative
    control proves the bound is tight, and the MTP drafter (pos0 = P - 1, win = swa_window - 1) reads exactly
    [row0, P);
  - exact E4B byte totals (20 SWA writers, 2 x 256 dims, W = 512, P = 32768) for FP16 and Q8_0;
  - a byte-level save / poison / restore round trip through the real hc_visit offsets.
Issue #277: the sharded MTP drafter's single 8-byte PickRecord.
  - `PickRecord` and `Gemma4MtpShardPickRecordKernel` are compiled verbatim from gemma4_mtp.hpp and executed on
    the host by 256 threads sharing one work-group barrier;
  - CPU reference == legacy (launch_argmax + Gemma4MtpPickGatherKernel) bit for bit over >= 9,556 shard scans and
    4,096 multi-rank merges; a shared "(-inf start, reduction value)" record is shown to diverge.
Every C++ program is built twice: -O2, and -O1 with -fsanitize=address,undefined.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"
GRAPH = MODELS / "gemma4_graph.hpp"
MTP = MODELS / "gemma4_mtp.hpp"
HC_GLUE = ARCANE / "include/runtime/hc_glue.hpp"

# sha256 of each frozen marker block (BEGIN line .. END line inclusive), taken from the pre-Wave-19E sources.
FROZEN_BLOCKS = {
    (GRAPH, "// BEGIN Wave-15I PLE fusion kernels", "// END Wave-15I PLE fusion kernels"): "c5414c5311593f010ae704555f1a3ff712a22e029262a85936e8d1041d0c2da3",
    (GRAPH, "// BEGIN Wave-15J post fusion kernels", "// END Wave-15J post fusion kernels"): "55d955defa7e865e5ebbcfe4c97703d2d81638f2aa8a0130d15f29c71978cad5",
    (MTP, "// BEGIN Wave-15K Gemma4 MTP tail kernel", "// END Wave-15K Gemma4 MTP tail kernel"): "4eb9ae8ff02514e5e14095d93c28d8cc81558059d9414188e5355e5d5c10fb99",
}

SAN_ENV = {
    "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1",
    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
}
BUILDS = (
    ("o2", ["-O2"]),
    ("asan_ubsan", ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all"]),
)


def block(text: str, begin: str, end: str) -> str:
    i = text.index(begin)
    j = text.index(end, i)
    return text[i:text.index("\n", j)]


def member(text: str, head: str, close: str = "\n    }") -> str:
    """Text of a class member starting at `head` (4-space indent) through its closing line."""
    i = text.find(head)
    if i < 0:
        raise AssertionError(f"member not found: {head!r}")
    j = text.index(close + "\n", i) + len(close)
    return text[i:j]


def compiler() -> str | None:
    return shutil.which("g++") or shutil.which("clang++")


def build_and_run(case: unittest.TestCase, name: str, source: str) -> list[str]:
    cxx = compiler()
    if not cxx:
        case.skipTest("no host C++ compiler")
    outputs = []
    with tempfile.TemporaryDirectory(prefix=f"w19e_{name}_") as tmp:
        src = Path(tmp) / f"{name}.cpp"
        src.write_text(source, encoding="utf-8")
        for tag, flags in BUILDS:
            exe = Path(tmp) / f"{name}_{tag}"
            cmd = [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-pthread",
                   *flags, str(src), "-o", str(exe)]
            build = subprocess.run(cmd, capture_output=True, text=True)
            case.assertEqual(build.returncode, 0, f"{tag} build failed:\n{build.stderr[-6000:]}")
            env = dict(os.environ, **SAN_ENV)
            run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=900)
            case.assertEqual(run.returncode, 0, f"{tag} run failed:\n{run.stdout[-3000:]}\n{run.stderr[-6000:]}")
            case.assertNotIn("runtime error", run.stderr, f"{tag} UBSan report:\n{run.stderr[-4000:]}")
            outputs.append(run.stdout)
    case.assertEqual(outputs[0], outputs[1], "O2 and sanitizer builds disagree")
    return outputs[0].splitlines()


def kv(lines: list[str], key: str) -> str:
    for line in lines:
        if line.startswith(key + "="):
            return line[len(key) + 1:]
    raise AssertionError(f"missing output line {key}=")


# ------------------------------------------------------------------------------------------------------------
# Program A: #256 SWA tail (row0 coverage, hc_visit bytes / offsets, save-poison-restore, poison env parse)
# ------------------------------------------------------------------------------------------------------------
SWA_CPP = r"""
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "REQUIRE failed line %d: %s\n", __LINE__, #c); std::abort(); } } while (0)

namespace sycl { struct half { uint16_t bits; }; }
static_assert(sizeof(sycl::half) == 2);

namespace hc_glue {
@emit_kv@
}

struct Gemma4Graph {
    struct Layer {
        bool is_swa = false;
        bool has_kv = true;
        bool attn_skip = false;
        int n_kv_heads = 0;
        int head_dim = 0;
        sycl::half* k_f16 = nullptr;
        sycl::half* v_f16 = nullptr;
        int8_t*     k_q8  = nullptr;
        sycl::half* k_sc  = nullptr;
        int8_t*     v_q8  = nullptr;
        sycl::half* v_sc  = nullptr;
    };
    struct { int swa_window = 0; } cfg;
    bool q8_kv = false;
    bool hc_swa_tail = true;
    std::vector<Layer> layers;
    std::vector<Layer>& rank_layers(int) { return layers; }
@poison_parse@
@row0@
@hc_visit@
};
using G = Gemma4Graph;

struct Seg { uintptr_t p; size_t off, bytes; bool vmm; };

static size_t visit_segs(G& g, int pos, std::vector<Seg>& segs) {
    segs.clear();
    const size_t total = g.hc_visit(0, pos, [&](void* p, size_t off, size_t bytes, bool vmm) {
        segs.push_back({reinterpret_cast<uintptr_t>(p), off, bytes, vmm});
    });
    size_t expect_off = 0;
    for (const Seg& s : segs) { REQUIRE(s.off == expect_off); expect_off += s.bytes; }
    REQUIRE(expect_off == total);
    return total;
}

int main() {
    // ---- 1. row0 coverage: every later query keeps what it reads; row0 + 1 loses a row; MTP drafter window.
    const int windows[10] = {2, 3, 7, 16, 64, 128, 256, 512, 1024, 4096};
    const int suffixes[25] = {1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 100, 127, 128, 255, 256, 511, 512,
                              1000, 1023, 1024, 4095, 4096};
    size_t checks = 0, misses = 0, pairs = 0, neg_detected = 0, mtp_checks = 0, mtp_bad = 0;
    size_t lt = 0, eqm1 = 0, eq = 0, gt = 0;
    for (const int W : windows) {
        const int Ps[10] = {1, std::max(1, W / 2), std::max(1, W - 2), std::max(1, W - 1), W, W + 1,
                            2 * W - 1, 2 * W, 3 * W + 5, 8 * W + 3};
        for (const int P : Ps) {
            const int row0 = G::swa_snapshot_row0(true, true, W, false, P, 512);
            REQUIRE(row0 == std::max(0, P - W + 1));
            REQUIRE(G::swa_snapshot_row0(true, true, W, true, P, 512) == row0);
            lt += P < W - 1; eqm1 += P == W - 1; eq += P == W; gt += P > W;
            bool neg_fail = false;
            for (const int S : suffixes) {
                for (int j = 0; j < 25; ++j) {
                    const int q = P + static_cast<int>((static_cast<long long>(j) * S) / 25);   // in [P, P + S)
                    const int lo = std::max(0, q - W + 1);   // keys [lo, q]; prefix part is [lo, P)
                    ++checks;
                    if (lo < P && lo < row0) ++misses;
                    if (lo < P && lo < row0 + 1) neg_fail = true;
                }
            }
            ++pairs;
            neg_detected += neg_fail;
            // Gemma4Mtp::draft at target cur_pos P' >= P: pos0 = P' - 1, win = swa_window - 1.
            for (const int d : {0, 1, 2, W - 1, W, 3 * W}) {
                const int Pp = P + d;
                const int pos0 = Pp - 1, win = W - 1;
                const int lo = std::max(0, pos0 + 1 - win);
                ++mtp_checks;
                if (lo < row0 || (d == 0 && lo != row0)) ++mtp_bad;
                if (d == 0 && pos0 < lo) ++mtp_bad;
            }
        }
    }
    std::printf("row0_checks=%zu\nrow0_misses=%zu\nneg_pairs=%zu\nneg_detected=%zu\n", checks, misses, pairs, neg_detected);
    std::printf("mtp_checks=%zu\nmtp_bad=%zu\nP_lt_Wm1=%zu\nP_eq_Wm1=%zu\nP_eq_W=%zu\nP_gt_W=%zu\n",
                mtp_checks, mtp_bad, lt, eqm1, eq, gt);

    // ---- 2. fallbacks
    size_t fallbacks = 0;
    auto zero = [&](int v) { REQUIRE(v == 0); ++fallbacks; };
    for (const int w : {-1, 0, 1}) { zero(G::swa_snapshot_row0(true, true, w, false, 9000, 512)); zero(G::swa_snapshot_row0(true, true, w, true, 9000, 512)); }
    for (const int p : {-7, 0}) zero(G::swa_snapshot_row0(true, true, 512, false, p, 512));
    for (const size_t d : {size_t{48}, size_t{16}, size_t{33}, size_t{528}}) zero(G::swa_snapshot_row0(true, true, 512, true, 9000, d));
    zero(G::swa_snapshot_row0(true, true, 512, false, 9000, 0));
    zero(G::swa_snapshot_row0(false, true, 512, false, 9000, 512));
    zero(G::swa_snapshot_row0(true, false, 512, false, 9000, 512));
    REQUIRE(G::swa_snapshot_row0(true, true, 512, false, 9000, 48) == 9000 - 511);   // FP16 has no block constraint
    REQUIRE(G::swa_snapshot_row0(true, true, 2, false, 1, 512) == 0);
    REQUIRE(G::swa_snapshot_row0(true, true, 2, false, 2, 512) == 1);
    std::printf("fallbacks=%zu\n", fallbacks);

    // ---- 3. E4B byte totals through the real hc_visit: 20 SWA writers (2 x 256), 4 full writers (2 x 512),
    // 7 shared-KV readers (has_kv = false) and one TP attn_skip writer that must never be emitted.
    const int P = 32768, W = 512, FULL_KV = 1024;   // SWA writers: 2 x 256 = 512 dims
    std::vector<sycl::half> f16(static_cast<size_t>(P) * FULL_KV);
    std::vector<int8_t> q8(static_cast<size_t>(P) * FULL_KV);
    std::vector<sycl::half> sc(static_cast<size_t>(P) * FULL_KV / 32);
    G g;
    g.cfg.swa_window = W;
    for (int l = 0; l < 32; ++l) {
        G::Layer lw;
        const bool full = (l % 6) == 5;
        lw.is_swa = !full;
        lw.n_kv_heads = 2;
        lw.head_dim = full ? 512 : 256;
        lw.has_kv = l < 24 || l == 31;
        lw.attn_skip = l == 31;
        lw.k_f16 = lw.v_f16 = f16.data();
        lw.k_q8 = lw.v_q8 = q8.data();
        lw.k_sc = lw.v_sc = sc.data();
        g.layers.push_back(lw);
    }
    int n_swa = 0, n_full = 0;
    for (int l = 0; l < 24; ++l) (g.layers[l].is_swa ? n_swa : n_full)++;
    REQUIRE(n_swa == 20 && n_full == 4);
    std::vector<Seg> segs;
    const size_t full_part_f16 = static_cast<size_t>(n_full) * 2 * P * FULL_KV * 2;
    const size_t full_part_q8 = static_cast<size_t>(n_full) * 2 * P * (FULL_KV + FULL_KV / 32 * 2);
    const uintptr_t f16b = reinterpret_cast<uintptr_t>(f16.data()), q8b = reinterpret_cast<uintptr_t>(q8.data()),
                    scb = reinterpret_cast<uintptr_t>(sc.data());
    const int row0 = P - W + 1;
    for (const bool q8kv : {false, true}) {
        for (const bool tail : {false, true}) {
            g.q8_kv = q8kv;
            g.hc_swa_tail = tail;
            const size_t total = visit_segs(g, P, segs);
            REQUIRE(segs.size() == static_cast<size_t>(24 * (q8kv ? 4 : 2)));
            size_t swa_bytes = 0, si = 0;
            for (int l = 0; l < 24; ++l) {
                const G::Layer& lw = g.layers[l];
                const size_t kvd = static_cast<size_t>(lw.n_kv_heads) * lw.head_dim;
                const size_t r0 = (tail && lw.is_swa) ? static_cast<size_t>(row0) : 0u;
                const size_t rows = static_cast<size_t>(P) - r0;
                if (!q8kv) {
                    for (int kvp = 0; kvp < 2; ++kvp) {
                        const Seg& s = segs[si++];
                        REQUIRE(s.p == f16b + r0 * kvd * 2 && s.bytes == rows * kvd * 2 && s.vmm);
                        if (lw.is_swa) swa_bytes += s.bytes;
                    }
                } else {
                    for (int kvp = 0; kvp < 2; ++kvp) {
                        const Seg& d = segs[si++];
                        const Seg& s = segs[si++];
                        REQUIRE(d.p == q8b + r0 * kvd && d.bytes == rows * kvd && d.vmm);
                        REQUIRE(s.p == scb + (r0 * kvd / 32) * 2 && s.bytes == rows * kvd / 32 * 2 && !s.vmm);
                        if (lw.is_swa) swa_bytes += d.bytes + s.bytes;
                    }
                }
            }
            REQUIRE(total == swa_bytes + (q8kv ? full_part_q8 : full_part_f16));
            std::printf("%s_%s_swa_bytes=%zu\n%s_%s_total_bytes=%zu\n", q8kv ? "q8" : "f16", tail ? "tail" : "full",
                        swa_bytes, q8kv ? "q8" : "f16", tail ? "tail" : "full", total);
        }
    }

    // ---- 4. save -> poison everything -> restore through hc_visit offsets; kept rows exact, dropped rows untouched.
    for (const bool q8kv : {false, true}) {
        const int pos = 37, Wn = 8, kvd = 64, ctx = 64;
        G h;
        h.cfg.swa_window = Wn;
        h.q8_kv = q8kv;
        std::vector<std::unique_ptr<uint8_t[]>> planes;
        auto plane = [&](size_t bytes, uint8_t seed) {
            planes.emplace_back(new uint8_t[bytes]);
            for (size_t i = 0; i < bytes; ++i) planes.back()[i] = static_cast<uint8_t>(seed + i * 131u + (i >> 7));
            return planes.back().get();
        };
        const size_t el = static_cast<size_t>(ctx) * kvd;
        for (int l = 0; l < 3; ++l) {
            G::Layer lw;
            lw.is_swa = l != 1;
            lw.n_kv_heads = 2;
            lw.head_dim = kvd / 2;
            lw.has_kv = l != 2;
            if (!q8kv) {
                lw.k_f16 = reinterpret_cast<sycl::half*>(plane(el * 2, uint8_t(10 * l + 1)));
                lw.v_f16 = reinterpret_cast<sycl::half*>(plane(el * 2, uint8_t(10 * l + 2)));
            } else {
                lw.k_q8 = reinterpret_cast<int8_t*>(plane(el, uint8_t(10 * l + 3)));
                lw.k_sc = reinterpret_cast<sycl::half*>(plane(el / 32 * 2, uint8_t(10 * l + 4)));
                lw.v_q8 = reinterpret_cast<int8_t*>(plane(el, uint8_t(10 * l + 5)));
                lw.v_sc = reinterpret_cast<sycl::half*>(plane(el / 32 * 2, uint8_t(10 * l + 6)));
            }
            h.layers.push_back(lw);
        }
        std::vector<std::vector<uint8_t>> orig;
        std::vector<size_t> sizes;
        for (int l = 0; l < 3; ++l)
            for (int k = 0; k < (q8kv ? 4 : 2); ++k) sizes.push_back(q8kv ? ((k & 1) ? el / 32 * 2 : el) : el * 2);
        for (size_t i = 0; i < planes.size(); ++i) orig.emplace_back(planes[i].get(), planes[i].get() + sizes[i]);
        const size_t blob_bytes = h.hc_visit(0, pos, [](void*, size_t, size_t, bool) noexcept {});
        std::vector<uint8_t> blob(blob_bytes);
        REQUIRE(h.hc_visit(0, pos, [&](void* p, size_t off, size_t b, bool) { std::memcpy(blob.data() + off, p, b); }) == blob_bytes);
        for (size_t i = 0; i < planes.size(); ++i) std::memset(planes[i].get(), 0xA5, sizes[i]);
        REQUIRE(h.hc_visit(0, pos, [&](void* p, size_t off, size_t b, bool) { std::memcpy(p, blob.data() + off, b); }) == blob_bytes);
        const int r0 = pos - Wn + 1;
        size_t kept = 0, dropped = 0;
        for (size_t i = 0; i < planes.size(); ++i) {
            const int l = static_cast<int>(i / (q8kv ? 4 : 2));
            const bool scale = q8kv && (i & 1);
            const size_t row_bytes = q8kv ? (scale ? kvd / 32 * 2 : kvd) : kvd * 2;
            const int lo = (h.layers[l].is_swa && h.layers[l].has_kv) ? r0 : 0;
            for (size_t b = 0; b < sizes[i]; ++b) {
                const int row = static_cast<int>(b / row_bytes);
                const bool saved = h.layers[l].has_kv && row >= lo && row < pos;
                if (saved) { REQUIRE(planes[i][b] == orig[i][b]); ++kept; }
                else { REQUIRE(planes[i][b] == 0xA5); ++dropped; }
            }
        }
        std::printf("roundtrip_%s_blob=%zu kept=%zu untouched=%zu\n", q8kv ? "q8" : "f16", blob_bytes, kept, dropped);
    }

    // ---- 5. B70_GEMMA4_HC_POISON_OMITTED_SWA parsing
    using M = G::SwaPoisonMode;
    struct { const char* raw; M want; } cases[] = {
        {nullptr, M::Off}, {"", M::Off}, {"0", M::Off}, {"off", M::Off}, {"OFF", M::Off}, {"false", M::Off},
        {"False", M::Off}, {"1", M::Nan}, {"nan", M::Nan}, {"NaN", M::Nan}, {"NAN", M::Nan}, {"true", M::Nan},
        {"TRUE", M::Nan}, {"finite", M::Finite}, {"Finite", M::Finite}, {"FINITE", M::Finite}, {"2", M::Off},
        {"nan ", M::Off}, {"finit", M::Off}, {"finitex", M::Off}, {"nanfinitefinitefinitefinite", M::Off},
    };
    size_t parsed = 0;
    for (const auto& c : cases) { REQUIRE(G::parse_swa_poison_mode(c.raw) == c.want); ++parsed; }
    std::printf("poison_parse=%zu\n", parsed);
    return 0;
}
"""


# ------------------------------------------------------------------------------------------------------------
# Program B: #277 PickRecord (production kernel on 256 host threads + reference / legacy / buggy oracles)
# ------------------------------------------------------------------------------------------------------------
PICK_CPP = r"""
#include <barrier>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "REQUIRE failed line %d: %s\n", __LINE__, #c); std::abort(); } } while (0)

// Host stand-ins for the SYCL names the production kernel uses.
namespace sycl {
namespace access { enum class fence_space { local_space }; }
template <class T, int D> struct local_accessor {
    T* p = nullptr;
    T& operator[](size_t i) const { return p[i]; }
};
template <int D> struct nd_item {
    int lid;
    std::barrier<>* wg;
    size_t get_local_id(int) const { return static_cast<size_t>(lid); }
    void barrier(access::fence_space) const { wg->arrive_and_wait(); }
};
namespace ext::oneapi::experimental {
struct properties_tag {};
template <class... A> struct properties { constexpr properties(A...) {} };
template <int N> inline constexpr int sub_group_size = N;
}
namespace ext::intel::experimental { template <int N> inline constexpr int grf_size = N; }
}

struct Gemma4Mtp {
@pick_record@
@kernel@
};
using Rec = Gemma4Mtp::PickRecord;
using K = Gemma4Mtp::Gemma4MtpShardPickRecordKernel;
constexpr int WG = 256;
static_assert(K::WG == WG);

// One host "work-group": 256 persistent threads, one shared barrier, the production operator() verbatim.
struct WorkGroup {
    std::barrier<> wg{WG}, start{WG + 1}, done{WG + 1};
    float smax[WG];
    int32_t sidx[WG];
    const float* L = nullptr;
    int V = 0;
    Rec* out = nullptr;
    bool quit = false;
    std::vector<std::thread> threads;
    WorkGroup() {
        for (int t = 0; t < WG; ++t)
            threads.emplace_back([this, t] {
                for (;;) {
                    start.arrive_and_wait();
                    if (quit) return;
                    const K k{L, out, V, {smax}, {sidx}};
                    k(sycl::nd_item<1>{t, &wg});
                    done.arrive_and_wait();
                }
            });
    }
    Rec run(const float* l, int v) {
        Rec r;
        r.id = -12345;
        r.val = 7.0f;
        L = l; V = v; out = &r;
        start.arrive_and_wait();
        done.arrive_and_wait();
        return r;
    }
    ~WorkGroup() {
        quit = true;
        start.arrive_and_wait();
        for (auto& t : threads) t.join();
    }
};

// Legacy step 1: launch_argmax_batched (B = 1) of xe2_gemv.hpp, work-items run in order between barriers.
static int32_t legacy_argmax(const float* L, int V) {
    float smax[WG]; int32_t sidx[WG];
    for (int tid = 0; tid < WG; ++tid) {
        float best_v = -1e38f; int32_t best_i = 0;
        for (int i = tid; i < V; i += WG) { const float v = L[i]; if (v > best_v) { best_v = v; best_i = i; } }
        smax[tid] = best_v; sidx[tid] = best_i;
    }
    for (int stride = WG / 2; stride > 0; stride >>= 1)
        for (int tid = 0; tid < stride; ++tid) {
            const float ov = smax[tid + stride]; const int32_t oi = sidx[tid + stride];
            if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) { smax[tid] = ov; sidx[tid] = oi; }
        }
    return sidx[0];
}
// Legacy step 2: Gemma4MtpPickGatherKernel.
static float legacy_gather(const float* L, int V, int32_t idx) {
    const size_t clamped = (idx >= 0 && static_cast<size_t>(idx) < static_cast<size_t>(V)) ? static_cast<size_t>(idx) : 0u;
    return L[clamped];
}
// The fused record's CPU reference (same scan and tree; val = raw L[clamped idx]).
static Rec ref_record(const float* L, int V, bool buggy) {
    float smax[WG]; int32_t sidx[WG];
    const float init = buggy ? -std::numeric_limits<float>::infinity() : -1e38f;
    for (int tid = 0; tid < WG; ++tid) {
        float best_v = init; int32_t best_i = 0;
        for (int i = tid; i < V; i += WG) { const float v = L[i]; if (v > best_v) { best_v = v; best_i = i; } }
        smax[tid] = best_v; sidx[tid] = best_i;
    }
    for (int stride = WG / 2; stride > 0; stride >>= 1)
        for (int tid = 0; tid < stride; ++tid) {
            const float ov = smax[tid + stride]; const int32_t oi = sidx[tid + stride];
            if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) { smax[tid] = ov; sidx[tid] = oi; }
        }
    Rec r;
    r.id = sidx[0];
    r.val = buggy ? smax[0] : legacy_gather(L, V, sidx[0]);
    return r;
}
// Gemma4Mtp::sharded_pick host merge (lowest rank among equal maxima, NaN never wins over a number).
static int merge(const std::vector<Rec>& recs) {
    int best = 0;
    for (int r = 1; r < static_cast<int>(recs.size()); ++r) {
        const float v = recs[r].val, bv = recs[best].val;
        if (v > bv || (std::isnan(bv) && !std::isnan(v))) best = r;
    }
    return best;
}
static bool same(const Rec& a, int32_t id, float val) {
    return a.id == id && std::bit_cast<uint32_t>(a.val) == std::bit_cast<uint32_t>(val);
}

int main() {
    const float NaN = std::numeric_limits<float>::quiet_NaN(), Inf = std::numeric_limits<float>::infinity();
    const float cut = -1e38f, below = std::nextafter(cut, -Inf), above = std::nextafter(cut, 0.0f);
    const float pool_cut[] = {-FLT_MAX, -3e38f, -2e38f, below, cut, above, -1e37f};
    const float pool_low[] = {-FLT_MAX, -3e38f, -2e38f, below, cut, -Inf};
    const int sizes[] = {1, 2, 15, 16, 17, 255, 256, 257, 511, 1000, 1024, 2048, 4097, 32768};
    std::mt19937 rng(0x19E277u);
    auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
    auto shard = [&](int mode, int V) {
        std::vector<float> L(static_cast<size_t>(V));
        std::normal_distribution<float> nd(0.0f, 4.0f);
        for (int i = 0; i < V; ++i) {
            float v = 0.0f;
            switch (mode) {
                case 0: v = nd(rng); break;
                case 1: v = static_cast<float>(pick(5) - 2); break;                       // finite ties
                case 2: v = NaN; break;                                                    // all NaN
                case 3: v = -Inf; break;                                                   // all -Inf
                case 4: v = pick(3) == 0 ? NaN : static_cast<float>(pick(7) - 3); break;   // NaN + ties
                case 5: { const int c = pick(6); v = c == 0 ? Inf : c == 1 ? -Inf : static_cast<float>(pick(9) - 4); } break;
                case 6: v = pick(2) ? 0.0f : -0.0f; break;                                 // +0 / -0
                case 7: v = pool_cut[pick(7)]; break;                                      // around -1e38
                case 8: v = pool_low[pick(6)]; break;                                      // all <= -1e38
                case 9: v = pick(4) == 0 ? NaN : pool_low[pick(6)]; break;                 // NaN + <= -1e38
                case 10: v = pick(50) == 0 ? 3.0f : nd(rng) - 10.0f; break;                // sparse tied max
                default: v = pick(2) ? -Inf : NaN; break;                                  // NaN + -Inf
            }
            L[static_cast<size_t>(i)] = v;
        }
        return L;
    };
    constexpr int MODES = 12;

    WorkGroup wgp;
    size_t scans = 0, prod_scans = 0, mism_ref = 0, mism_prod = 0, merges = 0, merge_mism = 0, whole_ok = 0;
    size_t buggy_scan_div = 0, buggy_merge_div = 0;
    auto check_scan = [&](const std::vector<float>& L, bool run_prod) {
        const int V = static_cast<int>(L.size());
        const int32_t id = legacy_argmax(L.data(), V);
        const float val = legacy_gather(L.data(), V, id);
        const Rec r = ref_record(L.data(), V, false);
        ++scans;
        if (!same(r, id, val)) ++mism_ref;
        if (run_prod) { ++prod_scans; if (!same(wgp.run(L.data(), V), id, val)) ++mism_prod; }
        const Rec b = ref_record(L.data(), V, true);
        if (!same(b, id, val)) ++buggy_scan_div;
        return r;
    };

    // Named fixtures (each checked on the production kernel too).
    std::vector<std::vector<float>> fixtures;
    for (const int V : sizes) {
        for (int m = 0; m < MODES; ++m) fixtures.push_back(shard(m, V));
        std::vector<float> L(static_cast<size_t>(V), 1.0f);
        fixtures.push_back(L);                                             // all tied
        L.assign(static_cast<size_t>(V), -0.0f); L.back() = 0.0f; fixtures.push_back(L);   // -0 before +0
        L.assign(static_cast<size_t>(V), below); fixtures.push_back(L);    // uniform just below the cutoff
        L.assign(static_cast<size_t>(V), cut); fixtures.push_back(L);      // exactly the cutoff
        L.assign(static_cast<size_t>(V), above); fixtures.push_back(L);    // just above the cutoff
        L.assign(static_cast<size_t>(V), -2e38f); L.back() = -1.5e38f; fixtures.push_back(L);
        L.assign(static_cast<size_t>(V), NaN); L.back() = Inf; fixtures.push_back(L);
    }
    // NaN-vs-(-inf) and sub-cutoff divergence fixtures for the buggy oracle.
    const std::vector<float> all_nan(300, NaN), all_ninf(300, -Inf);
    std::vector<float> sub_cut(300, -3e38f); sub_cut[77] = -2e38f;
    for (const auto& L : fixtures) check_scan(L, true);
    const size_t fixture_scans = scans;

    // 4,096 random multi-rank merges (2..8 ranks, one shard size per merge).
    const int ranks_cycle[] = {2, 3, 4, 8, 2, 3, 6, 4};
    for (int m = 0; m < 4096; ++m) {
        const int nr = ranks_cycle[m % 8];
        const int V = sizes[pick(13)];   // 32768 only in the fixtures (keeps the run short)
        std::vector<Rec> legacy, prod_like;
        std::vector<std::vector<float>> shards;
        bool all_above = true;
        for (int r = 0; r < nr; ++r) {
            shards.push_back(shard(pick(MODES), V));
            const auto& L = shards.back();
            const int32_t id = legacy_argmax(L.data(), V);
            Rec lr; lr.id = id; lr.val = legacy_gather(L.data(), V, id);
            legacy.push_back(lr);
            prod_like.push_back(check_scan(L, true));
            for (const float v : L) if (!(v > cut) || std::isinf(v)) all_above = false;
        }
        const int bl = merge(legacy), bp = merge(prod_like);
        ++merges;
        if (bl != bp || !same(prod_like[bp], legacy[bl].id, legacy[bl].val) ||
            legacy[bl].id + bl * V != prod_like[bp].id + bp * V) ++merge_mism;
        if (all_above) {   // finite, > -1e38: the sharded pick equals one whole-vocab argmax
            std::vector<float> whole;
            for (const auto& L : shards) whole.insert(whole.end(), L.begin(), L.end());
            REQUIRE(legacy_argmax(whole.data(), static_cast<int>(whole.size())) == prod_like[bp].id + bp * V);
            ++whole_ok;
        }
    }

    // Divergence of the buggy shared (-inf start, reduction value) record.
    const Rec bn = ref_record(all_nan.data(), 300, true), gn = ref_record(all_nan.data(), 300, false);
    REQUIRE(gn.id == 0 && std::isnan(gn.val));
    REQUIRE(bn.id == 0 && bn.val == -Inf);                                 // NaN logit replaced by -inf
    const Rec bs = ref_record(sub_cut.data(), 300, true), gs = ref_record(sub_cut.data(), 300, false);
    REQUIRE(gs.id == 0 && gs.val == -3e38f);                               // legacy: nothing beats -1e38 -> id 0
    REQUIRE(bs.id == 77 && bs.val == -2e38f);                              // buggy: real max below the cutoff
    // rank 0 all NaN, rank 1 all -Inf: legacy keeps rank 1 (NaN never wins); buggy sees two -inf and keeps rank 0.
    const std::vector<Rec> good2 = {ref_record(all_nan.data(), 300, false), ref_record(all_ninf.data(), 300, false)};
    const std::vector<Rec> bad2 = {ref_record(all_nan.data(), 300, true), ref_record(all_ninf.data(), 300, true)};
    REQUIRE(merge(good2) == 1);
    REQUIRE(merge(bad2) == 0);
    REQUIRE(same(wgp.run(all_nan.data(), 300), gn.id, gn.val));
    REQUIRE(same(wgp.run(sub_cut.data(), 300), gs.id, gs.val));
    buggy_merge_div += merge(good2) != merge(bad2);

    std::printf("scans=%zu\nfixture_scans=%zu\nprod_kernel_scans=%zu\nmerges=%zu\n", scans, fixture_scans, prod_scans, merges);
    std::printf("ref_mismatch=%zu\nprod_mismatch=%zu\nmerge_mismatch=%zu\nwhole_vocab_checked=%zu\n",
                mism_ref, mism_prod, merge_mism, whole_ok);
    std::printf("buggy_scan_divergences=%zu\nbuggy_nan_vs_ninf_merge=%zu\nbuggy_sub_cutoff=%d\n",
                buggy_scan_div, buggy_merge_div, bs.id != gs.id ? 1 : 0);
    return 0;
}
"""


class SourceContract(unittest.TestCase):
    def test_frozen_blocks_untouched(self):
        for (path, begin, end), digest in FROZEN_BLOCKS.items():
            got = hashlib.sha256(block(path.read_text(encoding="utf-8"), begin, end).encode()).hexdigest()
            self.assertEqual(got, digest, f"{path.name}: {begin} block changed")

    def test_graph_wiring(self):
        src = GRAPH.read_text(encoding="utf-8")
        self.assertIn('const bool hc_swa_tail = env_flag("B70_GEMMA4_HC_SWA_TAIL", true);', src)
        self.assertIn('const bool hc_stats = env_flag("B70_HOST_CACHE_STATS", false);', src)
        self.assertIn('std::getenv("B70_GEMMA4_HC_POISON_OMITTED_SWA")', src)
        self.assertIn("enum class SwaPoisonMode : uint8_t { Off = 0, Nan = 1, Finite = 2 };", src)
        key = member(src, "    HostCacheKey hc_key() const noexcept {")
        self.assertIn("hc_glue::make_key(q8_kv)", key)
        self.assertIn("key.quality_mode = static_cast<int>(quality_mode);", key)
        self.assertIn("key.decode_wire_req = hc_swa_tail ? 1 : 0;", key)
        visit = member(src, "    template <class Fn>\n    size_t hc_visit(")
        self.assertIn("if (!lw.has_kv || lw.attn_skip) continue;", visit)
        self.assertIn("swa_snapshot_row0(hc_swa_tail, lw.is_swa, cfg.swa_window, q8_kv, pos, kv_dim)", visit)
        self.assertIn("lw.k_sc ? lw.k_sc + (elem_off / 32u) : nullptr", visit)
        self.assertIn("lw.v_sc ? lw.v_sc + (elem_off / 32u) : nullptr", visit)
        before = member(src, "    void hc_before_restore(int pos) {")
        self.assertIn("ensure_vmm_kv(0, pos);", before)
        after = member(src, "    void hc_after_restore(int pos) {")
        self.assertIn("if (hc_poison_mode != SwaPoisonMode::Off) hc_poison_omitted_swa(pos);", after)
        poison = member(src, "    void hc_poison_omitted_swa(int pos) {")
        for word in ("0x7e00u", "0x7bffu", "0x6008u", "0x7fu", "512u * 1024u", "with_host_cache_copy_batch(hc_queue(r)",
                     "hc_copy(r, /*to_dev=*/true", "lw.k_sc", "lw.v_sc", "lw.k_q8", "lw.v_q8", "lw.k_f16", "lw.v_f16"):
            self.assertIn(word, poison)
        finish = member(src, "    void finish_request() override {")
        self.assertIn("double finish_keep_ms = 0.0;", finish)
        self.assertIn("[Gemma4-HC] req_done: pos=%d swa_tail=%d restored=%zu eval=%zu restore_ms=%.2f keep_ms=%.2f ", finish)
        self.assertIn("skips_oversize=%zu", finish)
        self.assertIn("Host prefix cache SWA tail mode: %s (B70_GEMMA4_HC_SWA_TAIL)", src)

    def test_mtp_wiring(self):
        src = MTP.read_text(encoding="utf-8")
        kernel = member(src, "    struct Gemma4MtpShardPickRecordKernel {", "\n    };")
        for word in ("grf_size<128>", "sub_group_size<16>", "#pragma clang fp contract(off)", "static constexpr int WG = 256;",
                     "float best_v = -1e38f;", "ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])",
                     "rec.val = L[clamped];", "it.barrier(sycl::access::fence_space::local_space);"):
            self.assertIn(word, kernel)
        self.assertNotIn("smax[0]", kernel, "the record must carry raw L[idx], not the reduction value")
        self.assertIn("struct alignas(8) PickRecord {", src)
        self.assertIn('static_assert(sizeof(PickRecord) == 8, "PickRecord must be 8 bytes");', src)
        self.assertIn('const bool pick_record = env_flag("B70_GEMMA4_MTP_PICK_RECORD", false);', src)
        self.assertIn("sr.d_pick_rec = d.alloc_dev<PickRecord>(1);", src)
        score = member(src, "    void shard_score(ShardRank& sr, int r) {")
        self.assertIn("rq.memcpy(&h_pick_rec[static_cast<size_t>(r)], sr.d_pick_rec, sizeof(PickRecord));", score)
        self.assertIn("prof_emit(rq.submit(", score)
        self.assertIn("sycl::nd_range<1>(WG, WG)", score)
        self.assertIn("launch_argmax(rq, sr.d_logits, shard_v, sr.d_pick_id);", score)   # PICK_RECORD=0 path kept
        pick = member(src, "    void sharded_pick(sycl::queue& q, int s, bool with_post) {")
        self.assertIn("if (v > bv || (std::isnan(bv) && !std::isnan(v))) best = r;", pick)
        self.assertIn("h_draft_ids[static_cast<size_t>(s + 1)] = id_at(best) + best * shard_v;", pick)
        self.assertIn('if (shard_tp > 1) s += pick_record ? " pick_rec=on" : " pick_rec=off";', src)


class SwaTail256(unittest.TestCase):
    def test_swa_tail_host(self):
        graph = GRAPH.read_text(encoding="utf-8")
        glue = HC_GLUE.read_text(encoding="utf-8")
        emit_kv = glue[glue.index("template <class Emit>\ninline void emit_kv("):]
        emit_kv = emit_kv[:emit_kv.index("\n}\n") + 2]
        row0 = member(graph, "    static int swa_snapshot_row0(")
        parse = graph[graph.index("    enum class SwaPoisonMode"):]
        parse = parse[:parse.index("\n    }\n", parse.index("static SwaPoisonMode parse_swa_poison_mode(")) + 6]
        visit = member(graph, "    template <class Fn>\n    size_t hc_visit(")
        src = (SWA_CPP.replace("@emit_kv@", emit_kv).replace("@row0@", row0)
               .replace("@poison_parse@", parse).replace("@hc_visit@", visit))
        out = build_and_run(self, "swa_tail_256", src)
        self.assertEqual(kv(out, "row0_checks"), "62500")
        self.assertEqual(kv(out, "row0_misses"), "0")
        self.assertEqual(kv(out, "neg_pairs"), "100")
        self.assertEqual(kv(out, "neg_detected"), "100")
        self.assertEqual(kv(out, "mtp_checks"), "600")
        self.assertEqual(kv(out, "mtp_bad"), "0")
        for k in ("P_lt_Wm1", "P_eq_Wm1", "P_eq_W", "P_gt_W"):
            self.assertGreater(int(kv(out, k)), 0, k)
        self.assertEqual(kv(out, "fallbacks"), "15")
        # E4B: 20 SWA writers x (K, V) x 2 x 256 dims, W = 512, P = 32768 (tail rows = 511).
        self.assertEqual(int(kv(out, "f16_full_swa_bytes")), 1_342_177_280)
        self.assertEqual(int(kv(out, "f16_tail_swa_bytes")), 20_930_560)
        self.assertEqual(int(kv(out, "q8_full_swa_bytes")), 713_031_680)
        self.assertEqual(int(kv(out, "q8_tail_swa_bytes")), 11_119_360)
        mib = 1 << 20
        self.assertEqual(1_342_177_280 / mib, 1280.0)
        self.assertEqual(20_930_560 / mib, 19.9609375)
        self.assertEqual((1_342_177_280 - 20_930_560) / mib, 1260.0390625)
        self.assertEqual(round((713_031_680 - 11_119_360) / mib, 6), 669.395752)
        for q in ("f16", "q8"):   # full-attention writers are identical in both modes
            self.assertEqual(int(kv(out, f"{q}_full_total_bytes")) - int(kv(out, f"{q}_full_swa_bytes")),
                             int(kv(out, f"{q}_tail_total_bytes")) - int(kv(out, f"{q}_tail_swa_bytes")))
        rt = [line for line in out if line.startswith("roundtrip_")]
        self.assertEqual(len(rt), 2, out)
        self.assertEqual(kv(out, "poison_parse"), "21")


class PickRecord277(unittest.TestCase):
    def test_pick_record_host(self):
        mtp = MTP.read_text(encoding="utf-8")
        rec = mtp[mtp.index("    struct alignas(8) PickRecord {"):]
        rec = rec[:rec.index('"PickRecord must be 8 bytes");') + len('"PickRecord must be 8 bytes");')]
        kernel = member(mtp, "    struct Gemma4MtpShardPickRecordKernel {", "\n    };")
        out = build_and_run(self, "pick_record_277", PICK_CPP.replace("@pick_record@", rec).replace("@kernel@", kernel))
        self.assertGreaterEqual(int(kv(out, "scans")), 9556)
        self.assertEqual(kv(out, "merges"), "4096")
        self.assertGreaterEqual(int(kv(out, "prod_kernel_scans")), int(kv(out, "fixture_scans")))
        self.assertEqual(kv(out, "ref_mismatch"), "0")
        self.assertEqual(kv(out, "prod_mismatch"), "0")
        self.assertEqual(kv(out, "merge_mismatch"), "0")
        self.assertGreater(int(kv(out, "whole_vocab_checked")), 0)
        self.assertGreater(int(kv(out, "buggy_scan_divergences")), 0)
        self.assertEqual(kv(out, "buggy_nan_vs_ninf_merge"), "1")
        self.assertEqual(kv(out, "buggy_sub_cutoff"), "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
