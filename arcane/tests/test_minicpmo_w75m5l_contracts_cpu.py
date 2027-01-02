#!/usr/bin/env python3
"""Pure-CPU regression test for Vision Sprint Wave 6 (b70-w75m5l-picture-slab-and-vram-snap).

Extracts production methods directly from:
  - arcane/src/models/qwen35_graph.hpp
  - arcane/src/models/minicpmo_vision.hpp
  - arcane/tools/b70_engine.cpp
compiles standalone host C++20 probes with `g++ -std=c++20 -O2 -Wall -Wextra` into a
temporary directory, and runs them with env={} (zero GPU / SYCL required).

Covers:
  1. vision_vram_bytes() charging picture_slab_count_ * sizeof(float) on minicpmo_vision_;
     attach_vision() reading B70_VISION_DEV_MB (default 128 MiniCPM-o / 256 Qwen3-VL) with
     zero new env knobs vs Wave 5 and Pic::max_slice_nums = 9 intact; fill_hidden_sink
     filtering (< 248144, tokens=nullptr default, 0-row zero-D2H visual/audio skip, exact
     packed mixed rows); run_trunk skipping embed lookup on visual/audio spans; adaptive
     VRAM snapshot pool 4 -> 2 -> 0 with 512 MiB reserve and monotonic generations.
  2. minicpmo_vision PlannedLayout / plan_rgb_layout / encode_rgb_to_device presence,
     Wave-5-identical encode_rgb, dst_dev/dst_floats validation, and per-batch copy out
     of d_out before the next batch overwrites/reallocates d_out.
  3. HiddenCapture::collect compact vs full chunk bit-identical (tokens, hidden) and
     mismatched-size rejection; prompt_tap_ready guard keeping cmd == "IS"; KP visual
     append restricted to the qwen35 family (qwen35 / qwen35moe / minicpmo5_5 / zyxt) via serve_append_pictures_ok.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = REPO_ROOT / "arcane" / "src" / "models" / "qwen35_graph.hpp"
VISION_PATH = REPO_ROOT / "arcane" / "src" / "models" / "minicpmo_vision.hpp"
ENGINE_PATH = REPO_ROOT / "arcane" / "tools" / "b70_engine.cpp"

# Exact Wave-5 (d34f0a4ff0) encode_rgb method hash and env-knob inventory.
WAVE5_ENCODE_RGB_SHA256 = "99a48154311aa7bde9c181132089f96f988efdd88b9f7e481d4262a81e7c6317"
WAVE5_ENV_NAMES = [
    "B70_PREFILL_WARMUP",   # added in v2.12: load-time prefill warmup
    "B70_PTQ1_PAIR_GU_BUDGET", "B70_PTQ1_PLANAR_RESERVE_MB", "B70_Q8P_DPAS_M8", "B70_QWEN35_DENSE_DPAS",
    "B70_QWEN35_DENSE_PF_1PLANE", "B70_QWEN35_DENSE_PF_Q6KP", "B70_QWEN35_DENSE_PF_TEAM",
    "B70_QWEN35_FUSE_GU", "B70_QWEN35_FUSE_P2P_ADD", "B70_QWEN35_FUSE_P2P_NORM", "B70_QWEN35_FUSE_SHEXP_GU",
    "B70_QWEN35_GDN_FUSED", "B70_QWEN35_GDN_SLM_PREFILL", "B70_QWEN35_GDN_XMX", "B70_QWEN35_GDN_XMX_MIN_M",
    "B70_QWEN35_GDN_ZEROCOPY_VERIFY", "B70_QWEN35_GPU_MTP", "B70_QWEN35_KV_STATS", "B70_QWEN35_LM_SHARD",
    "B70_QWEN35_MOE_DENSE_DPAS", "B70_QWEN35_MOE_DPAS", "B70_QWEN35_MOE_KQUANT_DPAS", "B70_QWEN35_MROPE",
    "B70_QWEN35_MROPE_TABLE", "B70_QWEN35_MTP_ADAPTIVE", "B70_QWEN35_PLANAR", "B70_QWEN35_PLANAR_LM_HEAD",
    "B70_QWEN35_PLANAR_Q4K", "B70_QWEN35_PLANAR_Q5K", "B70_QWEN35_PREFILL_CHUNK", "B70_QWEN35_REUSE_XMX_SPLIT",
    "B70_QWEN35_SHEXP_SHARD", "B70_QWEN35_STACK_GDN_PROJ", "B70_QWEN35_VISION_HOST_MB", "B70_VISION_DEV_MB",
    "B70_VMM_KV",
]


def norm_ws(src: str) -> str:
    return re.sub(r"\s+", " ", src).strip()


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def extract_block(src: str, sig_pattern: str, label: str | None = None) -> str:
    m = re.search(sig_pattern, src)
    name = label or sig_pattern
    if not m:
        raise AssertionError(f"Block {name!r} matching {sig_pattern!r} not found")
    open_idx = src.find("{", m.end() - 1)
    if open_idx < 0:
        raise AssertionError(f"Opening brace not found for {name!r}")
    depth = 0
    for i in range(open_idx, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[m.start():i + 1]
    raise AssertionError(f"Closing brace not found for {name!r}")


def find_cxx() -> str:
    for c in ("g++", "clang++", "c++"):
        p = shutil.which(c)
        if p:
            return p
    raise RuntimeError("No host C++ compiler found")


def compile_and_run(code: str, cxx: str, tmp: Path, tag: str) -> subprocess.CompletedProcess[str]:
    cpp = tmp / f"probe_{tag}.cpp"
    exe = tmp / f"probe_{tag}"
    cpp.write_text(code, encoding="utf-8")
    comp = subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
                          text=True, capture_output=True, timeout=60)
    if comp.returncode != 0:
        raise AssertionError(f"Compile failed ({tag}):\n{comp.stderr}")
    return subprocess.run([str(exe)], text=True, capture_output=True, timeout=30, env={})


GRAPH_PROBE = r"""
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

static std::vector<size_t> g_alloc_requests;
static std::vector<size_t> g_alloc_fail_counts;
static bool g_alloc_throw = false;
static std::vector<void*> g_allocated_blocks;

namespace sycl {
enum class aspect { ext_intel_free_memory };
enum class errc { memory_allocation, runtime };
struct exception : std::exception {
    errc c;
    explicit exception(errc c_) : c(c_) {}
    const char* what() const noexcept override { return "mock sycl exception"; }
    errc code() const noexcept { return c; }
};
struct CopyRec { uintptr_t src; size_t bytes; };
struct queue {
    bool in_order = true;
    int rank = 0;
    int wait_throw_calls = 0;
    int wait_calls = 0;
    int memcpy_calls = 0;
    size_t memcpy_bytes = 0;
    int memset_calls = 0;
    int fail_on_memcpy_idx = 0;
    int fail_on_wait_throw = 0;
    bool track_copies = false;
    std::vector<CopyRec> copies;
    bool is_in_order() const noexcept { return in_order; }
    void wait_and_throw() {
        ++wait_throw_calls;
        if (fail_on_wait_throw > 0 && --fail_on_wait_throw == 0)
            throw std::runtime_error("mock wait_and_throw fail");
    }
    void wait() { ++wait_calls; }
    void memset(void* dst, int val, size_t bytes) { ++memset_calls; std::memset(dst, val, bytes); }
    void memcpy(void* dst, const void* src, size_t bytes) {
        ++memcpy_calls;
        if (fail_on_memcpy_idx > 0 && --fail_on_memcpy_idx == 0)
            throw std::runtime_error("mock memcpy fail");
        memcpy_bytes += bytes;
        std::memcpy(dst, src, bytes);
        if (track_copies) copies.push_back({reinterpret_cast<uintptr_t>(src), bytes});
    }
};
template <class T>
T* malloc_device(size_t count, queue&) {
    g_alloc_requests.push_back(count);
    if (std::find(g_alloc_fail_counts.begin(), g_alloc_fail_counts.end(), count) != g_alloc_fail_counts.end()) {
        if (g_alloc_throw) throw exception(errc::memory_allocation);
        return nullptr;
    }
    T* p = static_cast<T*>(std::malloc(count * sizeof(T)));
    if (!p) throw exception(errc::memory_allocation);
    g_allocated_blocks.push_back(static_cast<void*>(p));
    return p;
}
}  // namespace sycl

struct Cfg { int n_embd = 8; float rms_eps = 1e-5f; int vocab_size = 248144; };
struct TokEmbd { uint32_t type = 0; const void* ptr = nullptr; };
struct FakeLayer { bool is_recurrent = false; float* conv_state = nullptr; float* ssm_state = nullptr; };
struct Rank {
    TokEmbd tok_embd;
    float* d_x = nullptr;
    float* output_norm = nullptr;
    float* d_norm = nullptr;
    int32_t* d_tokens = nullptr;
    uint32_t* qk_arrive = nullptr;
    std::vector<FakeLayer> layers;
};
struct DevInfo {
    bool free_aspect = true;
    bool throw_has_sycl = false;
    bool has(sycl::aspect a) const {
        if (throw_has_sycl) throw sycl::exception(sycl::errc::runtime);
        return a == sycl::aspect::ext_intel_free_memory && free_aspect;
    }
};
struct Dev {
    sycl::queue q;
    DevInfo dev;
    size_t free_vram = 0;
    size_t limit_vram = size_t(1) << 40;
    size_t total_vram_bytes = 0;
    size_t paged_bytes = 0;
    bool throw_reserve_bad_alloc = false;
    bool throw_free_sycl = false;
    std::vector<void*> allocs;
    void reserve_alloc_slots(size_t) {
        if (throw_reserve_bad_alloc) throw std::bad_alloc();
    }
    size_t effective_free_mem(size_t) const {
        if (throw_free_sycl) throw sycl::exception(sycl::errc::runtime);
        return free_vram;
    }
    size_t vram_limit() const { return limit_vram; }
};
struct PictureSpan { int row, count; bool is_audio = false; };
namespace q35_vision { struct MropePlanner { int pos = 0; }; }
struct MiniCpmOCanvasRows { int pos = 0; };
struct FakeVision { size_t v = 0; size_t device_bytes() const { return v; } };
struct FakeMiniVision { size_t v = 0; size_t vram_bytes() const { return v; } };

struct EmbedCall { sycl::queue* q; const int32_t* tok; float* x; int rows; int E; };
static std::vector<EmbedCall> g_embed_calls;
static int g_rmsnorm_calls = 0;

static void launch_embed_lookup(sycl::queue& q, uint32_t, const void*, int32_t* tok, float* x, int rows, int E, float) {
    g_embed_calls.push_back({&q, tok, x, rows, E});
}
static void launch_rmsnorm(sycl::queue&, const float* x, const float*, float* out, int M, int E, float) {
    ++g_rmsnorm_calls;
    std::memcpy(out, x, size_t(M) * size_t(E) * sizeof(float));
}

struct FakeHc { int invalidations = 0; void invalidate() { ++invalidations; } };

struct FakeGraph {
    @SNAPSHOT_STRUCT@;

    Cfg cfg{};
    int tp = 1;
    int H_k = 4;
    int cur_pos = 0;
    bool mtp_ = false;
    bool last_hidden_valid_ = true;
    bool last_logits_valid_ = true;
    bool mtp_h_valid_ = true;
    bool last_prefill_had_picture_ = false;
    bool canvas_mrope_on_ = false;
    uint64_t snap_gen_seq_ = 0;
    FakeHc hc;
    size_t last_cut_len_ = 0;
    std::vector<Dev> devs;
    std::vector<Rank> ranks;
    float* d_vnorm = nullptr;
    std::vector<float>* hidden_sink_ = nullptr;
    std::unique_ptr<FakeVision> vision_;
    std::unique_ptr<FakeMiniVision> minicpmo_vision_;
    float* picture_slab_ = nullptr;
    size_t picture_slab_count_ = 0;

    size_t slot_bytes_cfg = 16ull << 20;
    size_t conv_bytes_cfg = 0;
    size_t ssm_bytes_cfg = 0;
    uint8_t* vram_snap_pool_ = nullptr;
    size_t vram_snap_slot_bytes_ = 0;
    int vram_snap_slots_ = 0;
    bool vram_snap_tried_ = false;
    std::vector<int32_t> sampling_history;
    q35_vision::MropePlanner mrope_;
    MiniCpmOCanvasRows canvas_planner_;
    std::array<RecurrentSnapshot, 4> recurrent_snapshots_;

    size_t gdn_conv_bytes() const { return conv_bytes_cfg; }
    size_t gdn_ssm_bytes() const { return ssm_bytes_cfg; }
    size_t recurrent_snapshot_bytes() const { return slot_bytes_cfg; }
    size_t kv_physical_bytes(int) const { return devs.empty() ? 0 : devs[0].paged_bytes; }
    void wait_unsharded_argmax(sycl::queue&) {}
    void invalidate_rotation(Rank&) {}
    void log_kv(const char*) {}

    @RECURRENT_COPY_METHODS@

    @RESERVE_SLAB_METHOD@

    RecurrentSnapshot& checked_snapshot(int slot_id) {
        if (slot_id < 0 || slot_id >= int(recurrent_snapshots_.size())) throw std::invalid_argument("bad slot");
        return recurrent_snapshots_[size_t(slot_id)];
    }

    @TAP_READ_METHOD@

    @FILL_HIDDEN_SINK_METHOD@

    @VISION_VRAM_METHOD@

    @SNAP_POOL_METHODS@

    void run_embed_block(int M, const std::vector<PictureSpan>& spans, bool prism_inverse_embedding) {
        for (int r = 0; r < tp; ++r) {
            @EMBED_SNIPPET@
        }
    }
};

static void run_fill_case(const std::vector<int32_t>& toks, bool pass_tokens, bool mtp, int tp) {
    FakeGraph g;
    const int M = int(toks.size());
    const size_t E = 5;
    g.cfg.n_embd = int(E);
    g.tp = tp;
    g.mtp_ = mtp;
    g.devs.resize(size_t(tp));
    g.ranks.resize(size_t(tp));
    std::vector<float> dx(size_t(M) * E), dv(size_t(M) * E), dn(size_t(M) * E, -99.0f), w(E, 1.0f), sink{-1.0f};
    std::vector<int32_t> dtoks(size_t(M), 0);
    for (int i = 0; i < M; ++i)
        for (size_t j = 0; j < E; ++j) {
            dx[size_t(i) * E + j] = float(10 + i * 7) + float(j) * 0.125f;
            dv[size_t(i) * E + j] = float(500 + i * 13) + float(j) * 0.5f;
        }
    for (int r = 0; r < tp; ++r) {
        g.devs[r].q.rank = r;
        g.ranks[r].d_x = dx.data();
        g.ranks[r].output_norm = w.data();
        g.ranks[r].d_norm = dn.data();
        g.ranks[r].d_tokens = dtoks.data();
    }
    g.d_vnorm = dv.data();
    g.hidden_sink_ = &sink;

    auto& q0 = g.devs[0].q;
    const float* base = mtp ? dv.data() : dn.data();
    q0.track_copies = true;
    const int rms0 = g_rmsnorm_calls;
    if (pass_tokens) g.fill_hidden_sink(M, toks.data());
    else g.fill_hidden_sink(M);  // exercises default tokens = nullptr at the call site
    q0.track_copies = false;
    const int rms_used = g_rmsnorm_calls - rms0;

    std::vector<int> exp_rows;
    int exp_runs = 0;
    bool prev = false;
    for (int i = 0; i < M; ++i) {
        const bool want = !pass_tokens || (toks[i] >= 0 && toks[i] < 248144);
        if (want) {
            exp_rows.push_back(i);
            if (!prev) ++exp_runs;
        }
        prev = want;
    }

    CHECK(sink.size() == exp_rows.size() * E);
    CHECK(q0.wait_throw_calls >= 1);
    if (exp_rows.empty()) {
        CHECK(q0.memcpy_calls == 0);      // zero D2H for an all-visual/audio chunk
        CHECK(q0.memcpy_bytes == 0);
        CHECK(rms_used == 0);             // no norm launched either
        return;
    }
    CHECK(rms_used == (mtp ? 0 : 1));
    CHECK(size_t(q0.memcpy_calls) == size_t(exp_rows.size() == size_t(M) ? 1 : exp_runs));
    CHECK(q0.memcpy_bytes == exp_rows.size() * E * sizeof(float));

    std::vector<int> got_src_rows;
    for (const auto& c : q0.copies) {
        const uintptr_t b = reinterpret_cast<uintptr_t>(base);
        CHECK(c.src >= b && (c.src - b) % sizeof(float) == 0);
        const size_t start_float = size_t(c.src - b) / sizeof(float);
        const size_t cnt_float = c.bytes / sizeof(float);
        CHECK(start_float % E == 0 && cnt_float % E == 0);
        for (size_t r = start_float / E; r < (start_float + cnt_float) / E; ++r) got_src_rows.push_back(int(r));
    }
    CHECK(got_src_rows == exp_rows);
    for (size_t k = 0; k < exp_rows.size(); ++k) {
        const float* src = base + size_t(exp_rows[k]) * E;
        for (size_t j = 0; j < E; ++j) CHECK(sink[k * E + j] == src[j]);
    }
}

static void check_embed_block(int M, const std::vector<PictureSpan>& spans, bool prism_inv, int tp) {
    FakeGraph g;
    g.cfg.n_embd = 8;
    g.tp = tp;
    g.devs.resize(size_t(tp));
    g.ranks.resize(size_t(tp));
    std::vector<std::vector<int32_t>> dtoks(size_t(tp), std::vector<int32_t>(size_t(M), 0));
    std::vector<std::vector<float>> dx(size_t(tp), std::vector<float>(size_t(M) * 8, 0.0f));
    for (int r = 0; r < tp; ++r) {
        g.devs[r].q.rank = r;
        g.ranks[r].d_tokens = dtoks[size_t(r)].data();
        g.ranks[r].d_x = dx[size_t(r)].data();
    }
    g_embed_calls.clear();
    g.run_embed_block(M, spans, prism_inv);

    for (int r = 0; r < tp; ++r) {
        std::vector<int> cover(size_t(M), 0);
        for (const auto& c : g_embed_calls) {
            if (c.q != &g.devs[r].q) continue;
            CHECK(c.tok >= g.ranks[r].d_tokens && c.tok < g.ranks[r].d_tokens + M);
            const int t0 = int(c.tok - g.ranks[r].d_tokens);
            CHECK(c.rows > 0 && t0 + c.rows <= M);
            CHECK(c.E == g.cfg.n_embd);
            CHECK(c.x == g.ranks[r].d_x + size_t(t0) * size_t(g.cfg.n_embd));
            for (int i = t0; i < t0 + c.rows; ++i) cover[size_t(i)] += 1;
        }
        for (int i = 0; i < M; ++i) {
            bool in_span = false;
            for (const auto& s : spans) if (i >= s.row && i < s.row + s.count) in_span = true;
            const int want = (prism_inv || !in_span) ? 1 : 0;
            CHECK(cover[size_t(i)] == want);
        }
    }
    if (spans.empty() && !prism_inv) CHECK(g_embed_calls.size() == size_t(tp));
}

static FakeGraph make_snap_graph(size_t free_bytes, size_t limit_bytes, size_t used_bytes, size_t slot_bytes,
                                 bool in_order = true, bool free_aspect = true) {
    FakeGraph g;
    g.devs.resize(1);
    g.ranks.resize(1);
    g.devs[0].q.in_order = in_order;
    g.devs[0].dev.free_aspect = free_aspect;
    g.devs[0].free_vram = free_bytes;
    g.devs[0].limit_vram = limit_bytes;
    g.devs[0].total_vram_bytes = used_bytes;
    g.slot_bytes_cfg = slot_bytes;
    return g;
}

static void reset_alloc_hooks() {
    g_alloc_requests.clear();
    g_alloc_fail_counts.clear();
    g_alloc_throw = false;
}

int main() {
    // 1. vision_vram_bytes() includes picture_slab_count_ * sizeof(float) on minicpmo_vision_.
    {
        FakeGraph g;
        CHECK(g.vision_vram_bytes() == 0);
        g.picture_slab_count_ = 4096;
        CHECK(g.vision_vram_bytes() == 0);  // no encoder attached -> no encoder VRAM branch
        g.minicpmo_vision_ = std::make_unique<FakeMiniVision>();
        g.minicpmo_vision_->v = 77777;
        CHECK(g.vision_vram_bytes() == 77777 + 4096 * sizeof(float));
        g.picture_slab_count_ = 0;
        CHECK(g.vision_vram_bytes() == 77777);
        g.vision_ = std::make_unique<FakeVision>();
        g.vision_->v = 55555;
        g.picture_slab_count_ = 10;
        CHECK(g.vision_vram_bytes() == 55555 + 10 * sizeof(float));
    }

    // 2. fill_hidden_sink: nullptr default, all-text (incl. 0 and 248143), all-visual/audio (zero D2H), mixed packed.
    for (bool mtp : {false, true}) {
        for (int tp : {1, 2}) {
            run_fill_case({11, 22, 33, 44}, false, mtp, tp);
            // Astra v2 P1: generic tap contract keeps ALL M rows when tokens==nullptr, incl. [248144, 5].
            run_fill_case({248144, 5}, false, mtp, tp);
            // Explicit opt-in compact TTS filtering drops 248144 and packs token 5 into row 0.
            run_fill_case({248144, 5}, true, mtp, tp);
            run_fill_case({0, 17, 248143}, true, mtp, tp);
            run_fill_case({248144, (int32_t(1) << 30), (int32_t(1) << 30) + 77, 248144}, true, mtp, tp);
            run_fill_case({100, 248144, 248145, 5, (int32_t(1) << 30), 0, 248143, -1, 42}, true, mtp, tp);
        }
    }

    // 3. run_trunk non-Prism embed span skipping (incl. visual+audio, adjacent spans, edges, empty spans).
    check_embed_block(10, {{2, 3, false}}, false, 1);
    check_embed_block(10, {{1, 2, false}, {3, 3, true}}, false, 2);
    check_embed_block(10, {{0, 2, false}, {8, 2, true}}, false, 1);
    check_embed_block(7, {}, false, 1);
    check_embed_block(10, {{2, 3, false}}, true, 1);

    // 4. ensure_vram_snap_pool: 4 -> 2 -> 0 against free VRAM (512 MiB reserve) and card limit, plus alloc fallback.
    const size_t MiB = 1ull << 20;
    const size_t reserve = 512ull << 20;
    const size_t slot = 16ull << 20;
    {
        reset_alloc_hooks();
        auto g = make_snap_graph(reserve + 4 * slot, 32ull << 30, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 4 && g.vram_snap_pool_ != nullptr && g.vram_snap_slot_bytes_ == slot);
        CHECK(g.devs[0].total_vram_bytes == (4ull << 30) + 4 * slot);
        const size_t reqs = g_alloc_requests.size();
        g.devs[0].free_vram = 0;
        g.ensure_vram_snap_pool();  // tried once: never resizes or retries
        CHECK(g.vram_snap_slots_ == 4 && g_alloc_requests.size() == reqs);
    }
    {
        reset_alloc_hooks();
        auto g = make_snap_graph(reserve + 3 * slot, 32ull << 30, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 2 && g.vram_snap_pool_ != nullptr);
        CHECK(g.devs[0].total_vram_bytes == (4ull << 30) + 2 * slot);
    }
    {
        reset_alloc_hooks();
        auto g = make_snap_graph(reserve + slot, 32ull << 30, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 0 && g.vram_snap_pool_ == nullptr && g.vram_snap_tried_);
        CHECK(g.devs[0].allocs.empty());
    }
    {
        reset_alloc_hooks();
        auto g = make_snap_graph(reserve - 1, 32ull << 30, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 0 && g_alloc_requests.empty());
    }
    {
        reset_alloc_hooks();  // limit headroom caps below free-memory headroom
        auto g = make_snap_graph(reserve + 8 * slot, (4ull << 30) + 2 * slot, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 2);
    }
    {
        reset_alloc_hooks();  // used above limit: clamped to zero, no unsigned underflow
        auto g = make_snap_graph(reserve + 8 * slot, (4ull << 30) - MiB, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 0);
    }
    {
        reset_alloc_hooks();  // 4-slot allocation fails with sycl memory_allocation exception -> falls back to 2
        g_alloc_fail_counts = {4 * slot};
        g_alloc_throw = true;
        auto g = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 2);
        CHECK(g.devs[0].total_vram_bytes == (4ull << 30) + 2 * slot);
        CHECK(g.devs[0].allocs.size() == 1);
    }
    {
        reset_alloc_hooks();  // both 4 and 2 fail allocation -> 0 slots
        g_alloc_fail_counts = {4 * slot, 2 * slot};
        auto g = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 0 && g.vram_snap_pool_ == nullptr);
    }
    {
        reset_alloc_hooks();
        auto g1 = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot, false, true);
        g1.ensure_vram_snap_pool();
        CHECK(g1.vram_snap_slots_ == 0);
        auto g2 = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot, true, false);
        g2.ensure_vram_snap_pool();
        CHECK(g2.vram_snap_slots_ == 0);
        auto g3 = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, 0);
        g3.ensure_vram_snap_pool();
        CHECK(g3.vram_snap_slots_ == 0);
        CHECK(g_alloc_requests.empty());
    }

    // 5. RecurrentSnapshot tracks d_state (VRAM slot pointer vs host state) and monotonic generation.
    {
        reset_alloc_hooks();
        auto g = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot);
        g.mrope_.pos = 7;
        g.sampling_history = {4, 5, 6};
        g.cur_pos = 10;
        CHECK(g.snapshot_recurrent(0) == 10);
        CHECK(g.recurrent_snapshots_[0].valid && g.recurrent_snapshots_[0].d_state == g.vram_snap_pool_);
        CHECK(g.recurrent_snapshots_[0].state.empty() && g.recurrent_snapshots_[0].generation == 1);
        CHECK(g.recurrent_snapshots_[0].mrope.pos == 7 && g.recurrent_snapshots_[0].sampling_history == std::vector<int32_t>({4, 5, 6}));
        g.cur_pos = 20;
        g.snapshot_recurrent(1);
        CHECK(g.recurrent_snapshots_[1].d_state == g.vram_snap_pool_ + g.vram_snap_slot_bytes_);
        CHECK(g.recurrent_snapshots_[1].generation == 2);
        g.cur_pos = 15;
        g.snapshot_recurrent(0);  // overwrite slot 0: still monotonically increasing generation
        CHECK(g.recurrent_snapshots_[0].generation == 3 && g.recurrent_snapshots_[0].pos == 15);
        CHECK(g.recurrent_snapshots_[0].d_state == g.vram_snap_pool_);
    }
    {
        reset_alloc_hooks();  // only 2 VRAM slots -> slot 3 stays in host RAM with d_state == nullptr
        auto g = make_snap_graph(reserve + 3 * slot, 32ull << 30, 4ull << 30, slot);
        g.cur_pos = 30;
        g.snapshot_recurrent(1);
        CHECK(g.recurrent_snapshots_[1].d_state != nullptr && g.recurrent_snapshots_[1].generation == 1);
        g.cur_pos = 40;
        g.snapshot_recurrent(3);
        CHECK(g.recurrent_snapshots_[3].d_state == nullptr);
        CHECK(g.recurrent_snapshots_[3].state.size() == slot && g.recurrent_snapshots_[3].generation == 2);
        g.snapshot_recurrent(3);
        CHECK(g.recurrent_snapshots_[3].generation == 3 && g.recurrent_snapshots_[3].d_state == nullptr);
    }

    // 6. Astra P1-1 regression: optional_vram_bytes() must subtract physical VMM KV pages (kv_physical_bytes(0)) from limit.
    {
        reset_alloc_hooks();
        auto g = make_snap_graph(reserve + 16 * slot, 100 * slot, 95 * slot, slot);
        g.devs[0].paged_bytes = 2 * slot;  // total_vram_bytes + paged = 97 * slot -> only 3 * slot left under limit
        CHECK(g.optional_vram_bytes() == 3 * slot);
        g.ensure_vram_snap_pool();
        CHECK(g.vram_snap_slots_ == 2);  // must degrade 4 -> 2 (omitting paged leaves 5 * slot and wrongly allocates 4!)

        reset_alloc_hooks();
        auto g0 = make_snap_graph(reserve + 16 * slot, 100 * slot, 95 * slot, slot);
        g0.devs[0].paged_bytes = 4 * slot;  // 99 * slot used -> only 1 * slot left under limit -> host fallback (0 slots)
        CHECK(g0.optional_vram_bytes() == slot);
        g0.ensure_vram_snap_pool();
        CHECK(g0.vram_snap_slots_ == 0 && g0.vram_snap_pool_ == nullptr);

        // Overflow clamp: total_vram_bytes + paged > SIZE_MAX must clamp to 0 without wraparound.
        auto gov = make_snap_graph(reserve + 16 * slot, std::numeric_limits<size_t>::max(),
                                   std::numeric_limits<size_t>::max() - 10, slot);
        gov.devs[0].paged_bytes = 100;
        CHECK(gov.optional_vram_bytes() == 0);
    }

    // 7. Real production queue_recurrent_copies / copy_recurrent_state / copy_recurrent_state_dev
    //    (mixed 2-VRAM + 2-host, bit-exact conv+ssm state save/restore skipping non-recurrent layer,
    //     single wait_and_throw on VRAM vs 2 on host, qk_arrive zeroing, throw-drain q.wait(),
    //     later-pos invalidation, and failed REWIND preserving cur_pos & snapshot).
    {
        reset_alloc_hooks();
        constexpr size_t kConvF = 4, kSsmF = 8;  // 16B conv + 32B ssm = 48B per recurrent layer
        constexpr size_t kConvB = kConvF * sizeof(float), kSsmB = kSsmF * sizeof(float);
        constexpr size_t kSlotB = 2 * (kConvB + kSsmB);  // 96B across 2 recurrent layers
        auto g = make_snap_graph(reserve + 3 * kSlotB, 32ull << 30, 4ull << 30, kSlotB);
        g.conv_bytes_cfg = kConvB;
        g.ssm_bytes_cfg = kSsmB;
        std::array<float, kConvF> c0{}, c1{}, c_skip{};
        std::array<float, kSsmF> s0{}, s1{}, s_skip{};
        std::fill(c_skip.begin(), c_skip.end(), -999.0f);
        std::fill(s_skip.begin(), s_skip.end(), -888.0f);
        g.ranks[0].layers = {
            FakeLayer{true, c0.data(), s0.data()},
            FakeLayer{false, c_skip.data(), s_skip.data()},  // must be untouched
            FakeLayer{true, c1.data(), s1.data()},
        };
        std::array<uint32_t, 4> qk_arr{9, 8, 7, 6};
        g.ranks[0].qk_arrive = qk_arr.data();
        auto fill_state = [&](float base) {
            for (size_t i = 0; i < kConvF; ++i) { c0[i] = base + float(i); c1[i] = base + 10.0f + float(i); }
            for (size_t i = 0; i < kSsmF; ++i)  { s0[i] = base + 20.0f + float(i); s1[i] = base + 30.0f + float(i); }
        };
        auto check_state = [&](float base) {
            for (size_t i = 0; i < kConvF; ++i) { CHECK(c0[i] == base + float(i)); CHECK(c1[i] == base + 10.0f + float(i)); }
            for (size_t i = 0; i < kSsmF; ++i)  { CHECK(s0[i] == base + 20.0f + float(i)); CHECK(s1[i] == base + 30.0f + float(i)); }
            for (float v : c_skip) CHECK(v == -999.0f);
            for (float v : s_skip) CHECK(v == -888.0f);
        };

        auto& q = g.devs[0].q;
        fill_state(100.0f); g.cur_pos = 10;
        const int wt0 = q.wait_throw_calls;
        g.snapshot_recurrent(0);  // VRAM slot 0 @ pos=10 (exactly 1 wait_and_throw)
        CHECK(q.wait_throw_calls - wt0 == 1);

        fill_state(200.0f); g.cur_pos = 20;
        g.snapshot_recurrent(1);  // VRAM slot 1 @ pos=20

        fill_state(300.0f); g.cur_pos = 30;
        const int wt_h = q.wait_throw_calls;
        g.snapshot_recurrent(2);  // host slot 2 @ pos=30 (2 wait_and_throw: pre + post)
        CHECK(q.wait_throw_calls - wt_h == 2);

        fill_state(400.0f); g.cur_pos = 40;
        g.snapshot_recurrent(3);  // host slot 3 @ pos=40
        CHECK(g.recurrent_snapshots_[0].d_state != nullptr && g.recurrent_snapshots_[1].d_state != nullptr);
        CHECK(g.recurrent_snapshots_[2].d_state == nullptr && g.recurrent_snapshots_[3].d_state == nullptr);

        // Failed host snapshot (mid-copy throw) drains via q.wait() and preserves prior valid snapshot @ pos=30.
        fill_state(999.0f);
        const int wc_h = q.wait_calls;
        q.fail_on_memcpy_idx = 2;
        bool threw_host = false;
        try { g.snapshot_recurrent(2); } catch (const std::runtime_error&) { threw_host = true; }
        CHECK(threw_host && q.wait_calls == wc_h + 1);
        CHECK(g.recurrent_snapshots_[2].valid && g.recurrent_snapshots_[2].pos == 30);

        // Failed VRAM snapshot (mid-copy throw) drains via q.wait() and clears valid == false.
        const int wc_d = q.wait_calls;
        q.fail_on_memcpy_idx = 1;
        bool threw_dev = false;
        try { g.snapshot_recurrent(1); } catch (const std::runtime_error&) { threw_dev = true; }
        CHECK(threw_dev && q.wait_calls == wc_d + 1 && !g.recurrent_snapshots_[1].valid);

        // Failed VRAM snapshot on wait_and_throw() also drains via q.wait() and clears valid == false.
        const int wc_dw = q.wait_calls;
        q.fail_on_wait_throw = 1;
        bool threw_dev_w = false;
        try { g.snapshot_recurrent(1); } catch (const std::runtime_error&) { threw_dev_w = true; }
        CHECK(threw_dev_w && q.wait_calls == wc_dw + 1 && !g.recurrent_snapshots_[1].valid);

        // Re-populate VRAM slot 1 @ pos=20 for invalidation test below.
        fill_state(200.0f); g.cur_pos = 20;
        g.snapshot_recurrent(1);

        // Restore host slot 3 @ pos=40 -> exact state 400.0f and zeroes qk_arrive via memset.
        fill_state(777.0f);
        g.ranks[0].qk_arrive[0] = 42;
        const int wt_rh = q.wait_throw_calls;
        CHECK(g.restore_recurrent_and_rewind(3) == 40);
        CHECK(q.wait_throw_calls - wt_rh == 3);  // 2 in copy_recurrent_state + 1 for qk_arrive memset
        CHECK(g.ranks[0].qk_arrive[0] == 0);
        check_state(400.0f);

        // Restore host slot 2 @ pos=30 -> proves failed host snapshot did not corrupt saved bytes!
        fill_state(777.0f);
        CHECK(g.restore_recurrent_and_rewind(2) == 30);
        check_state(300.0f);

        // Rewind to VRAM slot 0 @ pos=10 -> exact state 100.0f, 1 wait_and_throw, invalidates slots 1..3, zeroes qk_arrive.
        fill_state(555.0f);
        g.ranks[0].qk_arrive[1] = 77;
        const int wt_rd = q.wait_throw_calls;
        CHECK(g.restore_recurrent_and_rewind(0) == 10);
        CHECK(q.wait_throw_calls - wt_rd == 1);
        CHECK(g.ranks[0].qk_arrive[1] == 0);
        check_state(100.0f);
        CHECK(g.recurrent_snapshots_[0].valid);
        CHECK(!g.recurrent_snapshots_[1].valid && !g.recurrent_snapshots_[2].valid && !g.recurrent_snapshots_[3].valid);
        CHECK(g.hc.invalidations == 3);

        // Failed REWIND (mid-copy throw) drains via q.wait() and propagates without altering cur_pos or slot 0.
        g.cur_pos = 55;
        const int wc_rew = q.wait_calls;
        q.fail_on_memcpy_idx = 2;
        bool rew_threw = false;
        try { g.restore_recurrent_and_rewind(0); } catch (const std::runtime_error&) { rew_threw = true; }
        CHECK(rew_threw && q.wait_calls == wc_rew + 1 && g.cur_pos == 55 && g.recurrent_snapshots_[0].valid);
    }

    // 8. Carbon v3 P2-1 & P2-2: outer std::bad_alloc / non-memory_allocation sycl::exception fallback
    //    in BOTH ensure_vram_snap_pool() and reserve_minicpmo_slab(), plus slab 128->64->0 and n*slot overflow guard.
    {
        // ensure_vram_snap_pool multiplication overflow guard (SIZE_MAX / 2).
        reset_alloc_hooks();
        auto g_mul = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, std::numeric_limits<size_t>::max() / 2);
        g_mul.ensure_vram_snap_pool();
        CHECK(g_mul.vram_snap_slots_ == 0 && g_mul.vram_snap_pool_ == nullptr && g_alloc_requests.empty());

        // ensure_vram_snap_pool outer catch: dev.has sycl::exception, free_mem sycl::exception, reserve_alloc_slots bad_alloc.
        reset_alloc_hooks();
        auto g_has = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot);
        g_has.devs[0].dev.throw_has_sycl = true;
        g_has.ensure_vram_snap_pool();
        CHECK(g_has.vram_snap_slots_ == 0 && g_has.vram_snap_tried_);

        reset_alloc_hooks();
        auto g_fm = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot);
        g_fm.devs[0].throw_free_sycl = true;
        g_fm.ensure_vram_snap_pool();
        CHECK(g_fm.vram_snap_slots_ == 0 && g_fm.vram_snap_tried_);

        reset_alloc_hooks();
        auto g_ba = make_snap_graph(reserve + 16 * slot, 32ull << 30, 4ull << 30, slot);
        g_ba.devs[0].throw_reserve_bad_alloc = true;
        g_ba.ensure_vram_snap_pool();
        CHECK(g_ba.vram_snap_slots_ == 0 && g_ba.vram_snap_tried_);

        // reserve_minicpmo_slab normal 128 MiB -> 64 MiB -> 0 fallback (using small scaled sizes: 96 MiB? use 80 MiB vs 64 MiB).
        reset_alloc_hooks();
        const size_t want_80 = 80ull << 20;
        const size_t want_64 = 64ull << 20;
        auto g_slab = make_snap_graph(reserve + want_80, 32ull << 30, 4ull << 30, slot);
        g_slab.reserve_minicpmo_slab(want_80);
        CHECK(g_slab.picture_slab_ != nullptr && g_slab.picture_slab_count_ == want_80 / sizeof(float));

        reset_alloc_hooks();
        g_alloc_fail_counts = {want_80 / sizeof(float)};
        g_alloc_throw = true;
        auto g_slab64 = make_snap_graph(reserve + want_80, 32ull << 30, 4ull << 30, slot);
        g_slab64.reserve_minicpmo_slab(want_80);
        CHECK(g_slab64.picture_slab_ != nullptr && g_slab64.picture_slab_count_ == want_64 / sizeof(float));

        // reserve_minicpmo_slab outer catch: dev.has sycl::exception, free_mem sycl::exception, reserve_alloc_slots bad_alloc.
        reset_alloc_hooks();
        auto gs_has = make_snap_graph(reserve + want_80, 32ull << 30, 4ull << 30, slot);
        gs_has.devs[0].dev.throw_has_sycl = true;
        gs_has.reserve_minicpmo_slab(want_80);
        CHECK(gs_has.picture_slab_ == nullptr && gs_has.picture_slab_count_ == 0);

        reset_alloc_hooks();
        auto gs_fm = make_snap_graph(reserve + want_80, 32ull << 30, 4ull << 30, slot);
        gs_fm.devs[0].throw_free_sycl = true;
        gs_fm.reserve_minicpmo_slab(want_80);
        CHECK(gs_fm.picture_slab_ == nullptr && gs_fm.picture_slab_count_ == 0);

        reset_alloc_hooks();
        auto gs_ba = make_snap_graph(reserve + want_80, 32ull << 30, 4ull << 30, slot);
        gs_ba.devs[0].throw_reserve_bad_alloc = true;
        gs_ba.reserve_minicpmo_slab(want_80);
        CHECK(gs_ba.picture_slab_ == nullptr && gs_ba.picture_slab_count_ == 0);
    }

    for (void* p : g_allocated_blocks) std::free(p);
    std::printf("W75M5L_GRAPH_CPU checks=%d PASS\n", g_checks);
    return 0;
}
"""


COLLECT_PROBE_TEMPLATE = r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

namespace b70 {
constexpr bool is_qwen35_alias_arch(std::string_view arch) noexcept {
    return arch == "minicpmo5_5" || arch == "zyxt";
}
constexpr bool is_qwen35_family_arch(std::string_view arch) noexcept {
    return arch == "qwen35" || arch == "qwen35moe" || is_qwen35_alias_arch(arch);
}
}

constexpr size_t tts_max_rows = 4096;
constexpr int32_t tts_text_vocab = 248144;

struct FakeTap {
    size_t width = 4;
    size_t tap_hidden_size() const { return width; }
};

struct HiddenCapture {
    FakeTap* tap = nullptr;
    std::vector<float> chunk;
    std::vector<int32_t> tokens;
    std::vector<float> hidden;

    HiddenCapture(FakeTap* t, size_t w) : tap(t) { tap->width = w; }

    @COLLECT_METHOD@
};

struct FakeCfg { std::string arch; };
struct FakeEngine { FakeCfg cfg; };

@KP_APPEND_FN@

static uint32_t xorshift(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static std::vector<float> random_float_rows(size_t rows, size_t width, uint32_t& seed) {
    std::vector<float> out(rows * width);
    for (float& f : out) {
        const uint32_t b = xorshift(seed);
        std::memcpy(&f, &b, sizeof(float));  // arbitrary bit patterns incl. -0.0 / subnormals / NaNs
    }
    return out;
}

static bool spoken_ref(int32_t t) { return t >= 0 && t < tts_text_vocab; }

static void reference_collect(const int32_t* fed, size_t n, const std::vector<float>& full_chunk, size_t width,
                              std::vector<int32_t>& tok_out, std::vector<float>& hid_out) {
    for (size_t i = 0; i < n && tok_out.size() <= tts_max_rows; ++i) {
        if (!spoken_ref(fed[i])) continue;
        tok_out.push_back(fed[i]);
        hid_out.insert(hid_out.end(), full_chunk.begin() + static_cast<std::ptrdiff_t>(i * width),
                       full_chunk.begin() + static_cast<std::ptrdiff_t>((i + 1) * width));
    }
}

static std::vector<float> pack_chunk(const int32_t* fed, size_t n, const std::vector<float>& full_chunk, size_t width) {
    std::vector<float> packed;
    for (size_t i = 0; i < n; ++i) {
        if (!spoken_ref(fed[i])) continue;
        packed.insert(packed.end(), full_chunk.begin() + static_cast<std::ptrdiff_t>(i * width),
                      full_chunk.begin() + static_cast<std::ptrdiff_t>((i + 1) * width));
    }
    return packed;
}

static void check_pair(const std::vector<int32_t>& fed, size_t width, uint32_t& seed) {
    const size_t n = fed.size();
    const int32_t dummy = 0;
    const int32_t* fp = n ? fed.data() : &dummy;
    const std::vector<float> full_chunk = random_float_rows(n, width, seed);
    const std::vector<float> compact_chunk = pack_chunk(fp, n, full_chunk, width);

    FakeTap tap;
    HiddenCapture cap_full(&tap, width);
    cap_full.chunk = full_chunk;
    cap_full.collect(fp, n);

    HiddenCapture cap_compact(&tap, width);
    cap_compact.chunk = compact_chunk;
    cap_compact.collect(fp, n);

    std::vector<int32_t> ref_tok;
    std::vector<float> ref_hid;
    reference_collect(fp, n, full_chunk, width, ref_tok, ref_hid);

    // Both compact and full chunks must match the reference AND each other bit-for-bit.
    CHECK(cap_full.tokens == ref_tok && cap_compact.tokens == ref_tok);
    CHECK(cap_full.tokens == cap_compact.tokens);
    CHECK(cap_full.hidden.size() == ref_hid.size() && cap_compact.hidden.size() == ref_hid.size());
    CHECK(cap_full.hidden.size() == cap_compact.hidden.size());
    if (!ref_hid.empty()) {
        CHECK(std::memcmp(cap_full.hidden.data(), ref_hid.data(), ref_hid.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(cap_compact.hidden.data(), ref_hid.data(), ref_hid.size() * sizeof(float)) == 0);
    }
}

static void expect_mismatch_throw(const std::vector<int32_t>& fed, const std::vector<float>& chunk, size_t width) {
    FakeTap tap;
    HiddenCapture cap(&tap, width);
    cap.chunk = chunk;
    const int32_t dummy = 0;
    bool threw = false;
    try {
        cap.collect(fed.empty() ? &dummy : fed.data(), fed.size());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(cap.tokens.empty() && cap.hidden.empty());  // rejected before appending anything
}

int main() {
    uint32_t seed = 0x12345678u;
    for (size_t width : {size_t(1), size_t(4), size_t(16)}) {
        check_pair({}, width, seed);
        check_pair({0, 1, 248143}, width, seed);
        check_pair({248144, (int32_t(1) << 30), 248999}, width, seed);
        check_pair({7, 248144, 8, (int32_t(1) << 30), 9, -1, 248143, 248144, 10}, width, seed);
        check_pair({-1, 0, -5, 248144, 248143}, width, seed);
    }

    // Multi-chunk accumulation into the same capture buffer (compact across chunks, then full).
    for (int mode = 0; mode < 2; ++mode) {
        FakeTap tap;
        HiddenCapture cap(&tap, 4);
        std::vector<int32_t> ref_tok;
        std::vector<float> ref_hid;
        const std::vector<std::vector<int32_t>> chunks = {
            {10, 248144, 11, 248145, 12},
            {248144, 248145},
            {248143, 13, -1, 14},
        };
        for (const auto& fed : chunks) {
            const auto full_chunk = random_float_rows(fed.size(), 4, seed);
            if (mode == 0) cap.chunk = pack_chunk(fed.data(), fed.size(), full_chunk, 4);
            else cap.chunk = full_chunk;
            cap.collect(fed.data(), fed.size());
            reference_collect(fed.data(), fed.size(), full_chunk, 4, ref_tok, ref_hid);
        }
        CHECK(cap.tokens == ref_tok && cap.tokens.size() == 6);
        CHECK(std::memcmp(cap.hidden.data(), ref_hid.data(), ref_hid.size() * sizeof(float)) == 0);
    }

    // Mismatched chunk sizes must throw std::runtime_error.
    const size_t W = 8;
    const std::vector<int32_t> mixed = {1, 248144, 2, 248145, 3, 4, 248144, 5};  // n=8, kept=5
    expect_mismatch_throw(mixed, std::vector<float>(5 * W - 1), W);  // one float short of compact
    expect_mismatch_throw(mixed, std::vector<float>(6 * W), W);      // compact+1 rows (neither 5*W nor 8*W)
    expect_mismatch_throw(mixed, std::vector<float>(9 * W), W);      // more than full
    expect_mismatch_throw(mixed, std::vector<float>(0), W);          // empty while kept=5 > 0
    expect_mismatch_throw({1, 2, 3, 4}, std::vector<float>(3 * W), W);  // all-text wrong row count
    expect_mismatch_throw({248144, 248145, 248146, 248147}, std::vector<float>(W), W);  // 1 row when 0 or 4 expected
    expect_mismatch_throw({}, std::vector<float>(W), W);             // n=0 expects 0 floats only

    // serve_append_pictures_ok: visual KP append scoped to the qwen35 family via b70::is_qwen35_family_arch.
    for (const char* arch : {"qwen35", "qwen35moe", "minicpmo5_5", "zyxt"}) {
        FakeEngine e{{arch}};
        CHECK(serve_append_pictures_ok(e));
    }
    for (const char* arch : {"muse-glimmer", "gemma4", "llama", "qwen2", "lfm2", "minicpm5", "qwen3", "qwen35moe-other"}) {
        FakeEngine e{{arch}};
        CHECK(!serve_append_pictures_ok(e));
    }

    std::printf("W75M5L_COLLECT_CPU checks=%d PASS\n", g_checks);
    return 0;
}
"""


VISION_PROBE_TEMPLATE = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { std::fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

namespace minicpmo_vision {
inline constexpr int PATCH = 14;
inline constexpr int MERGE = 4;
inline constexpr int ALIGN = PATCH * MERGE;
inline constexpr int IMAGE_SIZE = 448;
inline constexpr int MIN_SLICES = 1;
inline constexpr int MAX_SLICES = 9;
inline constexpr int MAX_IMAGE_SIDE = 65536;
inline constexpr int MAX_CHUNK_PATCHES = 4096;
inline constexpr int MAX_BATCH_CHUNKS = 6;
inline constexpr int MAX_BATCH_PATCHES = 6144;

@SLICE_BOX@;
@SLICE_PLAN@;
@ENCODED_CHUNK@;
@ENCODED_IMAGE@;
@PLANNED_LAYOUT@;

namespace detail {
struct DrainOnThrow { template <class... A> explicit DrainOnThrow(A&&...) {} };
@DETAIL_SIZE@;
@PY_ROUND@
@ROUND_TO_MULTIPLE@
@BEST_RESIZE@
@BEST_GRID@
@CHECKED_PATCHES@
@NEXT_BATCH@
}  // namespace detail

@VALIDATE_SLICES@
@PLAN_SLICES@

struct StageTimers {
    double pil_bicubic_resize_slice_norm_ms = 0.0;
    double patchify_hwc_ms = 0.0;
    double index_upload_ms = 0.0;
    double vit_gpu_ms = 0.0;
    double d2h_h2d_handoff_ms = 0.0;
    int chunks = 0;
    int max_slice_nums = MAX_SLICES;
};
}  // namespace minicpmo_vision

namespace b70 {
struct MiniCpmOVisionStageTimers {
    double pil_bicubic_resize_slice_norm_ms = 0.0;
    double patchify_hwc_ms = 0.0;
    double index_upload_ms = 0.0;
    double vit_gpu_ms = 0.0;
    double d2h_h2d_handoff_ms = 0.0;
    int chunks = 0;
    int max_slice_nums = 0;
};
static MiniCpmOVisionStageTimers* g_host_timers = nullptr;
static MiniCpmOVisionStageTimers* minicpmo_vision_active_stage_timers() { return g_host_timers; }
namespace vit_preproc {
struct DrainOnThrow { template <class... A> explicit DrainOnThrow(A&&...) {} };
}
}  // namespace b70

namespace minicpmo_vision {

struct VisionQueue {
    struct Pending { void* dst; const void* src; size_t n; };
    int waits = 0;
    int memcpys = 0;
    std::vector<Pending> pending;
    void wait_and_throw() {
        ++waits;
        for (const auto& p : pending) std::memcpy(p.dst, p.src, p.n);
        pending.clear();
    }
    void memcpy(void* dst, const void* src, size_t n) {
        ++memcpys;
        // Defer execution until wait_and_throw() so missing waits expose d_out overwrite corruption.
        pending.push_back({dst, src, n});
    }
};

struct FakeVisionEncoder {
    int proj = 8;
    VisionQueue q;
    float* d_out = nullptr;
    std::vector<float> d_out_storage;
    int taps_overview = 0, taps_refined = 0;
    std::vector<size_t> current_members;
    int forward_calls = 0;
    int memcpys_after_last_forward = -1;

    @CHUNK_BOX_METHOD@

    void reserve_scratch(size_t elems) {
        // Growing scratch reallocates and frees the previous d_out buffer, as on device.
        if (elems > d_out_storage.size()) d_out_storage.resize(elems);
        d_out = d_out_storage.data();
    }
    static int reserve_batch(int, int count) { return std::min(count, 2); }  // force multi-batch slice runs
    struct RgbPass {};
    RgbPass begin_rgb(const uint8_t*, int, int, const SlicePlan&, StageTimers*) { return RgbPass{}; }
    void prepare_indices(int, int) {}
    void write_patches(RgbPass&, const std::vector<size_t>& members, StageTimers*) { CHECK(members == current_members); }
    void forward_batch(int n_chunk, int batch, bool) {
        // Verify the previous batch copied rows out of d_out before we overwrite d_out now.
        if (memcpys_after_last_forward >= 0) CHECK(q.memcpys > memcpys_after_last_forward);
        ++forward_calls;
        const size_t out_floats = size_t(n_chunk / (MERGE * MERGE)) * size_t(proj);
        CHECK(d_out_storage.size() >= size_t(batch) * out_floats);
        for (int b = 0; b < batch; ++b) {
            const size_t cid = current_members.at(size_t(b));
            for (size_t k = 0; k < out_floats; ++k)
                d_out[size_t(b) * out_floats + k] = 1000.0f + float(cid) * 100000.0f + float(k) * 0.25f;
        }
        memcpys_after_last_forward = q.memcpys;
    }
    template <class T, class F>
    void stage(T*, double T::*, F&& work) { work(); }

    template <class Run>
    void for_each_batch(const std::vector<EncodedChunk>& chunks, Run&& run) {
        std::vector<bool> done(chunks.size(), false);
        for (size_t first = 0; first < chunks.size(); ++first) {
            if (done[first]) continue;
            std::vector<size_t> members = detail::next_batch(chunks, done, first);
            const int nx = chunks[first].nx, ny = chunks[first].ny;
            members.resize(size_t(reserve_batch(detail::checked_patches(nx, ny), int(members.size()))));
            current_members = members;
            run(std::as_const(members), nx, ny);
            for (size_t i : members) done[i] = true;
        }
    }

    @PLAN_LAYOUT_METHOD@

    @ENCODE_TO_DEVICE_METHOD@
};
}  // namespace minicpmo_vision

using minicpmo_vision::FakeVisionEncoder;

template <class F>
static bool throws_invalid(F&& f) {
    try { f(); } catch (const std::invalid_argument&) { return true; } catch (...) { return false; }
    return false;
}

template <class F>
static bool throws_length(F&& f) {
    try { f(); } catch (const std::length_error&) { return true; } catch (...) { return false; }
    return false;
}

static void run_picture_case(int w, int h, bool check_finite, bool host_timer, size_t extra_capacity_floats) {
    FakeVisionEncoder enc;
    b70::g_host_timers = host_timer ? new b70::MiniCpmOVisionStageTimers() : nullptr;
    const auto layout_default = enc.plan_rgb_layout(w, h);  // default max_slice_nums = MAX_SLICES
    const auto layout_explicit = enc.plan_rgb_layout(w, h, 9);
    CHECK(layout_default.chunk_counts == layout_explicit.chunk_counts);
    CHECK(layout_default.total_tokens == layout_explicit.total_tokens);
    CHECK(layout_default.grid_x == layout_explicit.grid_x && layout_default.grid_y == layout_explicit.grid_y);
    CHECK(!layout_default.chunk_counts.empty() && layout_default.total_tokens > 0);
    int sum_tokens = 0;
    for (int c : layout_default.chunk_counts) sum_tokens += c;
    CHECK(sum_tokens == layout_default.total_tokens);

    const size_t total_floats = size_t(layout_default.total_tokens) * size_t(enc.proj);
    const float sentinel = 987654.25f;
    std::vector<float> dst(total_floats + extra_capacity_floats + 32, sentinel);
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3, 128);
    const int forward0 = enc.forward_calls;

    // Undersized destination must throw std::length_error before touching dst_dev or running the tower.
    CHECK(throws_length([&] { enc.encode_rgb_to_device(rgb.data(), w, h, dst.data(), total_floats - 1, false, false); }));
    CHECK(enc.forward_calls == forward0);
    for (float v : dst) CHECK(v == sentinel);

    // Null dst_dev and null rgb must throw std::invalid_argument.
    CHECK(throws_invalid([&] { enc.encode_rgb_to_device(rgb.data(), w, h, nullptr, total_floats, false, false); }));
    CHECK(throws_invalid([&] { enc.encode_rgb_to_device(nullptr, w, h, dst.data(), total_floats, false, false); }));
    CHECK(enc.forward_calls == forward0);

    // Exact fit (extra_capacity_floats == 0) and slightly larger dst_floats capacity both succeed.
    const size_t dst_floats = total_floats + extra_capacity_floats;
    auto enc_out = enc.encode_rgb_to_device(rgb.data(), w, h, dst.data(), dst_floats, false, check_finite);
    CHECK(enc_out.chunks.size() == layout_default.chunk_counts.size());
    CHECK(enc_out.grid_x == layout_default.grid_x && enc_out.grid_y == layout_default.grid_y);
    size_t off = 0;
    for (size_t i = 0; i < enc_out.chunks.size(); ++i) {
        const auto& c = enc_out.chunks[i];
        CHECK(c.n_tokens == layout_default.chunk_counts[i]);
        CHECK(c.embd.empty());  // rows stay on device; host embd is not filled
        CHECK(c.is_slice == (i > 0));
        const size_t n_floats = size_t(c.n_tokens) * size_t(enc.proj);
        for (size_t k = 0; k < n_floats; ++k) {
            const float want = 1000.0f + float(i) * 100000.0f + float(k) * 0.25f;
            CHECK(dst[off + k] == want);
        }
        off += n_floats;
    }
    CHECK(off == total_floats);
    for (size_t i = total_floats; i < dst.size(); ++i) CHECK(dst[i] == sentinel);
    CHECK(enc_out.chunks.size() >= 2 ? enc.forward_calls >= 2 : enc.forward_calls == 1);

    if (b70::g_host_timers) {
        CHECK(b70::g_host_timers->chunks == int(enc_out.chunks.size()));
        CHECK(b70::g_host_timers->max_slice_nums == 9);
        CHECK(b70::g_host_timers->vit_gpu_ms >= 0.0);
        delete b70::g_host_timers;
        b70::g_host_timers = nullptr;
    }
}

int main() {
    run_picture_case(448, 448, false, false, 0);        // single overview chunk
    run_picture_case(1920, 1080, false, true, 0);       // sliced landscape, exact dst_floats
    run_picture_case(720, 1280, true, true, 17);        // sliced portrait, check_finite + spare capacity
    run_picture_case(2560, 1440, false, false, 7);      // many slices -> multiple slice batches reusing d_out
    {
        FakeVisionEncoder enc;
        CHECK(throws_invalid([&] { enc.plan_rgb_layout(448, 448, 0); }));   // 0 not valid here (1..9 only)
        CHECK(throws_invalid([&] { enc.plan_rgb_layout(448, 448, 10); }));
    }
    std::printf("W75M5L_VISION_CPU checks=%d PASS\n", g_checks);
    return 0;
}
"""


class TestW75M5LContractsCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cxx = find_cxx()
        cls.graph_raw = GRAPH_PATH.read_text(encoding="utf-8")
        cls.vision_raw = VISION_PATH.read_text(encoding="utf-8")
        cls.engine_raw = ENGINE_PATH.read_text(encoding="utf-8")
        cls.graph_clean = strip_comments(cls.graph_raw)
        cls.vision_clean = strip_comments(cls.vision_raw)
        cls.engine_clean = strip_comments(cls.engine_raw)

    def _run_probe(self, code: str, tag: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as td:
            return compile_and_run(code, self.cxx, Path(td), tag)

    def test_vision_vram_attach_and_env_contracts(self) -> None:
        clean = self.graph_clean
        vram = extract_block(clean, r"size_t vision_vram_bytes\(\)\s*const\s*\{", "vision_vram_bytes")
        self.assertIn("minicpmo_vision_->vram_bytes() + picture_slab_count_ * sizeof(float)", norm_ws(vram))

        attach = extract_block(clean, r"void attach_vision\(const std::string& mmproj\)", "attach_vision")
        a_norm = norm_ws(attach)
        self.assertIn('const int device_mb = env_int("B70_VISION_DEV_MB", minicpmo ? 128 : 256);', a_norm)
        self.assertIn("device_mb < 0 || device_mb > 65536", a_norm)
        self.assertIn(
            "if (minicpmo) { attach_minicpmo_vision(mmproj); picture_host_cap_ = cap; "
            "reserve_minicpmo_slab(size_t(device_mb) << 20); return; }",
            a_norm,
        )
        # attach_vision uses only its pre-existing Wave-5 env knobs.
        attach_envs = sorted(
            m.group(1) for m in re.finditer(r'\benv_(?:int|flag)\s*\(\s*"([A-Z0-9_]+)"', attach)
        )
        self.assertEqual(attach_envs, ["B70_QWEN35_MROPE", "B70_QWEN35_MROPE_TABLE", "B70_VISION_DEV_MB"])

        # No new getenv()/env_int()/env_flag() anywhere in qwen35_graph.hpp vs Wave 5.
        env_calls = re.findall(r"\b(?:std::getenv|getenv|env_int|env_flag)\s*\([^;\n]*", self.graph_raw)
        all_env_names = [n for call in env_calls for n in re.findall(r'"([A-Z0-9_]+)"', call)]
        self.assertEqual(Counter(all_env_names), Counter(WAVE5_ENV_NAMES))
        for helper_pat in (r"void attach_minicpmo_vision\(const std::string& mmproj\)",
                           r"void reserve_minicpmo_slab\(size_t bytes\)"):
            body = extract_block(clean, helper_pat)
            self.assertIsNone(re.search(r"\b(?:std::getenv|getenv|env_int|env_flag)\s*\(", body))

        # Default 9-slice Pic geometry and MAX_SLICES invariant untouched.
        self.assertIn("int max_slice_nums = 9;", self.graph_raw)
        self.assertIn("static_assert(minicpmo_vision::MAX_SLICES == 9);", clean)

    def test_graph_cpu_probe_fill_sink_snap_pool_and_embed(self) -> None:
        clean = self.graph_clean
        fill = extract_block(clean, r"void fill_hidden_sink\(int M, const int32_t\* tokens = nullptr\)", "fill_hidden_sink")
        self.assertIn("constexpr int32_t kTtsTextVocab = 248144;", fill)
        self.assertIn("const int32_t* tokens = nullptr", norm_ws(fill).split("{")[0])
        fwd_chunk = extract_block(clean, r"int32_t forward_chunk\(const int32_t\* tokens, int M, bool compute_logits\)", "forward_chunk")
        fwd_norm = norm_ws(fwd_chunk)
        self.assertIn("if (hidden_sink_) fill_hidden_sink(M);", fwd_norm)
        self.assertNotIn("fill_hidden_sink(M, tokens)", fwd_norm)
        tap_read = extract_block(clean, r"static void tap_read\(sycl::queue& q, const float\* src, float\* dst, size_t n\)")
        vram = extract_block(clean, r"size_t vision_vram_bytes\(\)\s*const\s*\{")
        snap_struct = extract_block(clean, r"struct RecurrentSnapshot\s*\{", "RecurrentSnapshot")
        self.assertIn("uint8_t* d_state = nullptr;", snap_struct)
        self.assertIn("uint64_t generation = 0;", snap_struct)
        ensure_pool = extract_block(clean, r"void ensure_vram_snap_pool\(\)", "ensure_vram_snap_pool")
        opt_vram = extract_block(clean, r"size_t optional_vram_bytes\(\) const", "optional_vram_bytes")
        self.assertIn("reserve = size_t(512) << 20", norm_ws(opt_vram))
        try_alloc = "template <class T>\n" + extract_block(clean, r"T\* try_alloc_optional\(size_t count\)", "try_alloc_optional")
        snap_recurrent = extract_block(clean, r"int snapshot_recurrent\(int slot_id\)", "snapshot_recurrent")
        snap_recurrent = re.sub(r"\)\s*override\b", ")", snap_recurrent, count=1)
        restore_rew = extract_block(clean, r"int restore_recurrent_and_rewind\(int slot_id\)", "restore_recurrent_and_rewind")
        restore_rew = re.sub(r"\)\s*override\b", ")", restore_rew, count=1)

        run_trunk = extract_block(clean, r"std::vector<int32_t> run_trunk\(const int32_t\* tokens, int M, bool dc_gdn\)",
                                  "run_trunk")
        t_norm = norm_ws(run_trunk)
        self.assertIn("if (ptq10::is_prism_quant(ranks[r].tok_embd.type))", t_norm)
        self.assertIn("if (!spans.empty()) { last_prefill_had_picture_ = true; hc.invalidate();", t_norm)
        self.assertIn("write_registered_picture_rows(r, spans);", t_norm)
        start = run_trunk.find("auto embed_rows =")
        end_marker = "embed_rows(text0, M);"
        end = run_trunk.find(end_marker, start)
        self.assertGreater(start, 0)
        self.assertGreater(end, start)
        embed_snippet = run_trunk[start:end + len(end_marker)]
        e_norm = norm_ws(embed_snippet)
        self.assertIn("if (t1 > t0) launch_embed_lookup(", e_norm)
        self.assertIn("if (!prism_inverse_embedding) for (const auto& span : spans) { embed_rows(text0, span.row); "
                      "text0 = span.row + span.count; } embed_rows(text0, M);", e_norm)

        queue_rec = extract_block(clean, r"void queue_recurrent_copies\(uint8_t\* at, bool to_device\)", "queue_recurrent_copies")
        copy_host = extract_block(clean, r"void copy_recurrent_state\(std::vector<uint8_t>& host, bool to_device\)", "copy_recurrent_state")
        copy_dev = extract_block(clean, r"void copy_recurrent_state_dev\(uint8_t\* dev_slot, bool to_device, bool zero_qk_arrive\)", "copy_recurrent_state_dev")
        reserve_slab = extract_block(clean, r"void reserve_minicpmo_slab\(size_t bytes\)", "reserve_minicpmo_slab")
        rec_copy_methods = "\n\n".join((queue_rec, copy_host, copy_dev))

        snap_methods = "\n\n".join((ensure_pool, opt_vram, try_alloc, snap_recurrent, restore_rew))

        def build(fill_src: str, pool_src: str, vram_src: str, copy_src: str = rec_copy_methods,
                  slab_src: str = reserve_slab) -> str:
            return (GRAPH_PROBE
                    .replace("@SNAPSHOT_STRUCT@", snap_struct)
                    .replace("@RECURRENT_COPY_METHODS@", copy_src)
                    .replace("@RESERVE_SLAB_METHOD@", slab_src)
                    .replace("@TAP_READ_METHOD@", tap_read)
                    .replace("@FILL_HIDDEN_SINK_METHOD@", fill_src)
                    .replace("@VISION_VRAM_METHOD@", vram_src)
                    .replace("@SNAP_POOL_METHODS@", pool_src)
                    .replace("@EMBED_SNIPPET@", embed_snippet))

        real_code = build(fill, snap_methods, vram)
        ok = self._run_probe(real_code, "graph_real")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertIn("W75M5L_GRAPH_CPU", ok.stdout)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def run_mut(code: str, tag: str) -> subprocess.CompletedProcess[str]:
                cpp = tmp / f"mut_{tag}.cpp"
                exe = tmp / f"mut_{tag}"
                cpp.write_text(code, encoding="utf-8")
                comp = subprocess.run([self.cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", str(cpp), "-o", str(exe)],
                                      text=True, capture_output=True, timeout=60)
                self.assertEqual(comp.returncode, 0, comp.stderr)
                return subprocess.run([str(exe)], text=True, capture_output=True, timeout=30, env={})

            # Mutation 1: Talker text vocab off by one -> boundary token 248143 / visual 248144 cases fail.
            mut_fill = fill.replace("kTtsTextVocab = 248144", "kTtsTextVocab = 248145")
            self.assertNotEqual(mut_fill, fill)
            bad1 = run_mut(build(mut_fill, snap_methods, vram), "fill_vocab")
            self.assertNotEqual(bad1.returncode, 0, "Off-by-one text vocab mutation unexpectedly passed")

            # Mutation 2: drop the 2-slot fallback step from ensure_vram_snap_pool -> 4->2 fallback test fails.
            mut_pool = ensure_pool.replace(
                "{static_cast<int>(recurrent_snapshots_.size()), 2}",
                "{static_cast<int>(recurrent_snapshots_.size())}",
            )
            self.assertNotEqual(mut_pool, ensure_pool)
            bad2 = run_mut(build(fill, snap_methods.replace(ensure_pool, mut_pool), vram), "snap_fallback")
            self.assertNotEqual(bad2.returncode, 0, "Removing 2-slot fallback unexpectedly passed")

            # Mutation 3: omit slab bytes on minicpmo branch of vision_vram_bytes -> slab VRAM check fails.
            mut_vram = vram.replace(
                "minicpmo_vision_->vram_bytes() + picture_slab_count_ * sizeof(float)",
                "minicpmo_vision_->vram_bytes()",
            )
            self.assertNotEqual(mut_vram, vram)
            bad3 = run_mut(build(fill, snap_methods, mut_vram), "vram_slab")
            self.assertNotEqual(bad3.returncode, 0, "Omitting slab from vision_vram_bytes unexpectedly passed")

            # Mutation 4: omit kv_physical_bytes(0) from limit subtraction in optional_vram_bytes -> Astra P1-1 test fails.
            mut_opt = opt_vram.replace(
                "limit - std::min(limit, used)",
                "limit - std::min(limit, d.total_vram_bytes)",
            )
            self.assertNotEqual(mut_opt, opt_vram)
            bad4 = run_mut(build(fill, snap_methods.replace(opt_vram, mut_opt), vram), "opt_vram_paged")
            self.assertNotEqual(bad4.returncode, 0, "Omitting paged KV bytes from optional_vram_bytes unexpectedly passed")

            # Mutation 5: strip catch-block q.wait() from copy_recurrent_state_dev -> throw-drain test fails.
            mut_dev = copy_dev.replace("try { q.wait(); } catch (...) {}", "")
            self.assertNotEqual(mut_dev, copy_dev)
            bad5 = run_mut(build(fill, snap_methods, vram, rec_copy_methods.replace(copy_dev, mut_dev)), "dev_drain")
            self.assertNotEqual(bad5.returncode, 0, "Stripping catch-block q.wait() from copy_recurrent_state_dev unexpectedly passed")

            # Mutation 6: flip copy direction in queue_recurrent_copies -> real conv/ssm save/restore fails.
            mut_qrec = queue_rec.replace("if (to_device) q.memcpy(state, at, bytes);",
                                         "if (!to_device) q.memcpy(state, at, bytes);")
            self.assertNotEqual(mut_qrec, queue_rec)
            bad6 = run_mut(build(fill, snap_methods, vram, rec_copy_methods.replace(queue_rec, mut_qrec)), "rec_dir")
            self.assertNotEqual(bad6.returncode, 0, "Flipping queue_recurrent_copies direction unexpectedly passed")

    def test_minicpmo_vision_device_encode_contracts(self) -> None:
        clean = self.vision_clean
        raw_layout = extract_block(self.vision_raw, r"struct PlannedLayout\s*\{", "PlannedLayout")
        self.assertIn("int grid_x = 0, grid_y = 0, total_tokens = 0;", raw_layout)
        self.assertIn("std::vector<int> chunk_counts;", raw_layout)

        # encode_rgb itself must be byte-for-byte identical to Wave 5.
        raw_encode_rgb = extract_block(self.vision_raw, r"EncodedImage encode_rgb\(", "encode_rgb")
        digest = hashlib.sha256(raw_encode_rgb.encode("utf-8")).hexdigest()
        self.assertEqual(digest, WAVE5_ENCODE_RGB_SHA256, "encode_rgb changed from Wave 5!")

        plan_layout = extract_block(clean, r"PlannedLayout plan_rgb_layout\(", "plan_rgb_layout")
        to_dev = extract_block(clean, r"EncodedImage encode_rgb_to_device\(", "encode_rgb_to_device")
        t_norm = norm_ws(to_dev)
        self.assertIn("if (!dst_dev) throw std::invalid_argument(", t_norm)
        self.assertIn("if (total_floats > dst_floats) throw std::length_error(", t_norm)
        copy_idx = t_norm.index("q.memcpy(dst_dev + chunk_off[members[b]]")
        forward_idx = t_norm.index("forward_batch(n_chunk, batch, fast_fp16);")
        self.assertLess(forward_idx, copy_idx, "Each batch must be encoded then copied out of d_out before next batch")

        # Pure host planner pieces used by the extracted methods.
        sb = extract_block(clean, r"struct SliceBox\s*\{")
        sp = extract_block(clean, r"struct SlicePlan\s*\{")
        ec = extract_block(clean, r"struct EncodedChunk\s*\{")
        ei = extract_block(clean, r"struct EncodedImage\s*\{")
        sz = extract_block(clean, r"struct Size\s*\{")
        py_round = extract_block(clean, r"inline int py_round\(")
        round_mult = extract_block(clean, r"inline int round_to_multiple\(")
        best_resize = extract_block(clean, r"inline Size best_resize\(")
        best_grid = extract_block(clean, r"inline Size best_grid\(")
        checked_p = extract_block(clean, r"inline int checked_patches\(")
        next_batch = "template <class Chunk>\n" + extract_block(clean, r"std::vector<size_t> next_batch\(")
        validate = extract_block(clean, r"inline int validate_max_slice_nums\(")
        plan_slices = extract_block(clean, r"inline SlicePlan plan_slices\(")
        chunk_box = extract_block(clean, r"static SliceBox chunk_box\(")

        def build(to_dev_src: str) -> str:
            return (VISION_PROBE_TEMPLATE
                    .replace("@SLICE_BOX@", sb)
                    .replace("@SLICE_PLAN@", sp)
                    .replace("@ENCODED_CHUNK@", ec)
                    .replace("@ENCODED_IMAGE@", ei)
                    .replace("@PLANNED_LAYOUT@", raw_layout)
                    .replace("@DETAIL_SIZE@", sz)
                    .replace("@PY_ROUND@", py_round)
                    .replace("@ROUND_TO_MULTIPLE@", round_mult)
                    .replace("@BEST_RESIZE@", best_resize)
                    .replace("@BEST_GRID@", best_grid)
                    .replace("@CHECKED_PATCHES@", checked_p)
                    .replace("@NEXT_BATCH@", next_batch)
                    .replace("@VALIDATE_SLICES@", validate)
                    .replace("@PLAN_SLICES@", plan_slices)
                    .replace("@CHUNK_BOX_METHOD@", chunk_box)
                    .replace("@PLAN_LAYOUT_METHOD@", plan_layout)
                    .replace("@ENCODE_TO_DEVICE_METHOD@", to_dev_src))

        ok = self._run_probe(build(to_dev), "vision_real")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertIn("W75M5L_VISION_CPU", ok.stdout)

        # Mutation 1: off-by-one dst_floats guard must fail the undersized-dst test.
        mut = to_dev.replace("if (total_floats > dst_floats)", "if (total_floats > dst_floats + 1)")
        self.assertNotEqual(mut, to_dev)
        bad = self._run_probe(build(mut), "vision_mut")
        self.assertNotEqual(bad.returncode, 0, "dst_floats off-by-one mutation unexpectedly passed")

        # Mutation 2: removing q.wait_and_throw() must fail the deferred-copy overwrite test (Astra v2 P2-4).
        mut_wait = to_dev.replace("q.wait_and_throw();", "")
        self.assertNotEqual(mut_wait, to_dev)
        bad_wait = self._run_probe(build(mut_wait), "vision_mut_nowait")
        self.assertNotEqual(bad_wait.returncode, 0, "Removing q.wait_and_throw() unexpectedly passed")

    def test_engine_hidden_capture_prompt_tap_and_kp(self) -> None:
        eclean = self.engine_clean
        # tts_text_vocab in b70_engine (arcane/tools/b70_engine.cpp:625) must equal fill_hidden_sink's 248144.
        m_eng = re.search(r"constexpr int32_t tts_text_vocab = (\d+);", eclean)
        m_graph = re.search(r"constexpr int32_t kTtsTextVocab = (\d+);", self.graph_clean)
        self.assertIsNotNone(m_eng)
        self.assertIsNotNone(m_graph)
        self.assertEqual(int(m_eng.group(1)), 248144)
        self.assertEqual(m_eng.group(1), m_graph.group(1))
        self.assertIn("constexpr size_t tts_max_rows = 4096;", eclean)

        # prompt_tap_ready preservation guard must include cmd != "IS".
        e_norm = norm_ws(eclean)
        guard_m = re.search(
            r'if \((cmd != "[A-Z]+" && )+cmd != "[A-Z]+"\) prompt_tap_ready = false;',
            e_norm,
        )
        self.assertIsNotNone(guard_m, "prompt_tap_ready guard not found in expected form")
        guard = guard_m.group(0)
        self.assertIn('cmd != "IS"', guard)
        preserved = re.findall(r'cmd != "([A-Z]+)"', guard)
        self.assertEqual(preserved, ["DUMP", "I", "IS", "A", "D", "E"])

        # KP visual append must be scoped by serve_append_pictures_ok (qwen35 family) OR text-only tail.
        kp_fn = extract_block(eclean, r"static bool serve_append_pictures_ok\(const Engine& eng\)")
        kp_fn_norm = norm_ws(kp_fn)
        self.assertEqual(
            kp_fn_norm,
            'static bool serve_append_pictures_ok(const Engine& eng) { '
            'return b70::is_qwen35_family_arch(eng.cfg.arch); }',
        )
        kp_start = eclean.index('} else if (cmd == "F" || cmd == "KP") {')
        kp_end = eclean.index("if (!reused)", kp_start)
        kp_block = norm_ws(eclean[kp_start:kp_end])
        self.assertIn("serve_append_pictures_ok(eng) || std::none_of(", kp_block)
        self.assertIn("eng.is_picture(t)", kp_block)

        collect_method = extract_block(eclean, r"void collect\(const int32_t\* fed, size_t n\)", "HiddenCapture::collect")
        kp_template_fn = "template <class Engine>\n" + kp_fn

        def build(collect_src: str) -> str:
            return (COLLECT_PROBE_TEMPLATE
                    .replace("@COLLECT_METHOD@", collect_src)
                    .replace("@KP_APPEND_FN@", kp_template_fn))

        ok = self._run_probe(build(collect_method), "collect_real")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertIn("W75M5L_COLLECT_CPU", ok.stdout)

        # Mutation: ignoring compact packing must fail compact-chunk tests.
        mut = collect_method.replace("const bool packed = chunk.size() == kept * width;", "const bool packed = false;")
        self.assertNotEqual(mut, collect_method)
        bad = self._run_probe(build(mut), "collect_mut")
        self.assertNotEqual(bad.returncode, 0, "Disabling packed HiddenCapture path unexpectedly passed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
