#!/usr/bin/env python3
"""CPU-only executable contracts for Gemma-4 multi-slot batched MTP (slots > 1).

Extracts REAL methods from gemma4_graph.hpp and gemma4_mtp.hpp (plus the real
WideHostDmaGuard, Gemma4WideAllocMark and wide_scratch_bytes) into a mock-host
harness, compiles with g++ C++20 ASan+UBSan (no icpx, no GPU, no SYCL), and checks
EVERY returned token of forward_wide_batch_mtp against an independent serial
greedy replay oracle.

Run: python3 -m unittest arcane/tests/test_gemma4_wide_mtp_cpu.py
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"
RUNTIME = ARCANE / "include/runtime"
KERNELS = ARCANE / "include/kernels"
TESTS = ARCANE / "tests"
G4_PATH = MODELS / "gemma4_graph.hpp"
MTP_PATH = MODELS / "gemma4_mtp.hpp"

GRAPH_METHODS = [
    "static int parse_wide_mtp_max_batch(const char* env)",
    "bool supports_wide_mtp() const override",
    "int supports_host_cache() const override",
    "void init_wide_mtp()",
    "void forward_wide_batch_mtp(",
    "void forward_wide_batch_masked(",
    "int32_t prefill_slot_chunk(",
    "void prefill_slots_batch(",
    "void hc_before_restore(int pos)",
    "int32_t finish_chunk(",
    "void rewind_slot(",
    "void check_slot_floor(int slot, int pos) const",
    "void note_wide_row(",
    "void drop_slot_mtp_h(int slot) noexcept",
    "bool slot_mtp_h_ready(int slot, int pos) const noexcept",
    "void copy_slot_mtp_h(",
    "void publish_slot_mtp_h(",
    "void keep_slot_mtp_h(",
    "void share_serial_mtp_h()",
    "void reset() override",
]


def brace_block(text: str, open_brace_pos: int) -> str:
    depth = 0
    for pos in range(open_brace_pos, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_pos : pos + 1]
    raise AssertionError("unbalanced braces")


def extract_method(text: str, head: str, indent: str = "    ") -> str:
    i = text.index(indent + head)
    open_brace = text.index("{", i)
    line_end = text.index("\n", i)
    if open_brace > line_end:
        assert ";" not in text[i:line_end], f"declaration matched for {head}"
    body = brace_block(text, open_brace)
    sig = text[i : open_brace].replace(" override", "", 1).strip()
    sig_lines = sig.split("\n")
    sig = "\n    ".join(s.strip() for s in sig_lines)
    return indent + sig + " " + body


def extract_class_or_struct(text: str, marker: str) -> str:
    i = text.index(marker)
    open_brace = text.index("{", i)
    return text[i : open_brace] + brace_block(text, open_brace) + ";"


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


CPP_PRE = r'''
#define B70_GEMMA4_RING_HOST_ONLY 1
#define B70_GEMMA4_HAS_WIDE_MTP 1
#include "gemma4_swa_kv_ring.hpp"
#include "dma_quarantine.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef CHUNK_CAP
#define CHUNK_CAP 256
#endif

namespace sycl {
inline void free(void*, void*) noexcept {}
}

namespace b70 {

inline int sampler_plan() { return 0; }
static long g_checks = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

template <class E, class F>
static bool throws_as(F&& fn) {
    try { fn(); } catch (const E&) { return true; } catch (...) { return false; }
    return false;
}

static bool env_flag(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return !(std::string(v) == "0" || std::string(v) == "false" || std::string(v) == "off");
}
static bool g_mock_vram_fits = true;
static bool vram_alloc_fits(size_t, size_t, size_t) { return g_mock_vram_fits; }
static size_t gemma4_mtp_wide_attn_slm_bytes(int h, int hd) { return size_t(h / 16) * (hd == 512 ? 65536u : 33024u); }

constexpr int kVerifyChunkMax = 8;
static int g_verify = 0;
struct VerifyScope {
    int prev;
    explicit VerifyScope(bool on = true) : prev(g_verify) { g_verify = on; }
    ~VerifyScope() { g_verify = prev; }
};

static const int kVocab = 97;
static int32_t nxt(uint64_t h) { return int32_t(((h >> 7) % 5 == 0) ? ((h >> 11) % kVocab) : ((h >> 13) % 7)); }
static uint64_t mix(uint64_t h, int32_t t) {
    h = (h ^ uint64_t(uint32_t(t) + 1u)) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}
static uint64_t load_u64(const float* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static void store_u64(float* p, uint64_t v) { std::memcpy(p, &v, 8); }

namespace sampler {
struct SamplingParams { int tag = 0; };
inline constexpr uint32_t kNoToken = ~uint32_t(0);
template <class... A> void sample_rows_tp(A&&...) {}
template <class... A> void sample_rows_1rank(A&&...) {}
}

struct Queue {
    int waits = 0, wait_and_throw_calls = 0;
    bool fail_next_wait_and_throw = false, fail_wait = false;
    void memcpy(void* d, const void* s, size_t n) { std::memmove(d, s, n); }
    void wait_and_throw() {
        ++wait_and_throw_calls;
        if (fail_next_wait_and_throw) { fail_next_wait_and_throw = false; throw std::runtime_error("injected wait_and_throw failure"); }
    }
    void wait() { ++waits; if (fail_wait) throw std::runtime_error("injected wait failure"); }
};
struct Weight {};
struct Gemma4ProfSpan { template <class... A> Gemma4ProfSpan(A&&...) {} void end() {} };
template <class T> static void validate_token_ids(const T* t, int n, int v) {
    for (int i = 0; i < n; ++i) if (t[i] < 0 || t[i] >= v) throw std::out_of_range("token");
}
static void launch_rmsnorm(Queue&, const float* x, const float*, float* o, int n, int E, float) {
    std::memcpy(o, x, size_t(n) * size_t(E) * sizeof(float));
}
static void launch_logit_softcap(Queue&, float*, int, float) {}
static void launch_argmax_batched(Queue&, const float* L, int n, int, int32_t* o) {
    for (int i = 0; i < n; ++i) o[i] = nxt(load_u64(L + 2 * i));
}
static void launch_gemma4_softcap_argmax(Queue&, const float* L, int n, int, float, float*, int32_t*, int32_t* o) {
    for (int i = 0; i < n; ++i) o[i] = nxt(load_u64(L + 2 * i));
}
static bool g_throw_on_mtp_copy_rows = false;
static void launch_gemma4_mtp_copy_rows(Queue&, const float* s, const int* sr, float* d, const int* dr, int n, int E) {
    if (g_throw_on_mtp_copy_rows) throw std::runtime_error("injected copy_slot_mtp_h throw");
    for (int i = 0; i < n; ++i)
        std::memcpy(d + size_t(dr[i]) * size_t(E), s + size_t(sr[i]) * size_t(E), size_t(E) * sizeof(float));
}

namespace wide_prefix {
template <class G> void begin_chunk(G&, int, int) noexcept {}
template <class G> void end_chunk(G&, int, int, const int32_t*, int, bool, int32_t) {}
}

struct SlotPrefillItem { const int32_t* tokens; int slot; int pos0; int count; bool compute_logits; };

struct Dev {
    Queue q;
    uint64_t quarantine_ctx_id = 4242;
    std::vector<void*> allocs;
    void* ctx = nullptr;
    size_t total_vram_bytes = 0;
    size_t local_mem = 256 * 1024;
    int alloc_calls = 0, fail_alloc_call = -1;
    std::vector<uint8_t> arena = std::vector<uint8_t>(16 * 1024 * 1024);
    size_t arena_off = 0;
    size_t vram_limit() const { return size_t(1) << 40; }
    float* output_norm = nullptr;
    float d_norm[2048]{};
    size_t local_mem_size() const { return local_mem; }
    template <class T> T* alloc_dev(size_t n) {
        ++alloc_calls;
        if (alloc_calls == fail_alloc_call) throw std::bad_alloc();
        const size_t bytes = n * sizeof(T) + 64;
        CHECK(arena_off + bytes <= arena.size());
        void* p = arena.data() + arena_off;
        arena_off += (bytes + 63) & ~size_t(63);
        allocs.push_back(p);
        total_vram_bytes += n * sizeof(T);
        return reinterpret_cast<T*>(p);
    }
};
using DeviceContext = Dev;

__GUARD_CLS__

__ALLOC_MARK__

struct P2p { bool bound() const { return false; } void reset() {} float* cur() { return nullptr; } };
struct Gemma4Graph;
struct SlotView {
    Gemma4Graph& g;
    int saved_view, saved_pos;
    SlotView(Gemma4Graph& gg, int slot, int pos0);
    ~SlotView();
};

struct Mtp {
    static constexpr int MAX_DRAFT = 4, WIDE_LM_CHUNK = 4;
    struct Layer { int head_dim; };
    Layer layers[4] = {{256}, {256}, {512}, {256}};
    int n_heads = 16, n_embd = 128, n_embd_tgt = 64, n_ff = 256, lm_rows = 97;
    float buf[2]{};
    float* d_h = buf;
    Gemma4Graph* g = nullptr;
    bool init_wide_ok = true, throw_in_draft = false, throw_in_init = false;
    int wide_max_b = 0, init_calls = 0, reset_wide_calls = 0, last_init_max_b = -1, last_init_slot_ctx = -1;
    int calls = 0, maxB = 0, last_k_arg = -1, last_B_arg = -1, draft_mode = 0, serial_draft_calls = 0;
    std::vector<int32_t> last_slots, last_P;

__MTP_WS__

    void reset_wide() noexcept { wide_max_b = 0; ++reset_wide_calls; }
    bool init_wide(Dev& dev, int max_b, int slot_ctx, std::string* why) {
        ++init_calls;
        last_init_max_b = max_b;
        last_init_slot_ctx = slot_ctx;
        if (!init_wide_ok) { if (why) *why = "mock init_wide refusal"; return false; }
        for (const Layer& lw : layers) {
            if (lw.head_dim != 256 && lw.head_dim != 512) {
                if (why) *why = "unsupported drafter head_dim for wide split-K parity";
                return false;
            }
        }
        (void)dev.alloc_dev<int32_t>(size_t(std::max(max_b, 1)) * 8u);
        if (throw_in_init) throw std::runtime_error("mock init_wide throw after partial alloc");
        wide_max_b = max_b;
        return true;
    }
    void draft_wide(Queue&, const Weight&, const int32_t* slots, const int32_t* P, const int32_t* tok,
                    const float* hh, int B, int k, int32_t* out, void*);
    void draft(Queue&, const Weight&, int32_t cur_tok, int P, int k, int32_t* out, void*);
};

struct Gemma4Graph {
    static constexpr int MAX_WIDE_BATCH = 64, MAX_PREFILL_CHUNK = CHUNK_CAP, MAX_BATCH = 64, kMaxMtpDraft = 4;
    static constexpr int kDefaultWideMtpMaxBatch = 2;
    using WideRowInts = std::array<int32_t, MAX_PREFILL_CHUNK>;
    int tp = 1, wide_slots = 4, slot_ctx = 4096, cur_pos = 0, mtp_k_ = 4;
    int view_slot = 0, prof_decode_ = 0, prof_prefill_ = 0;
    enum class QualityMode { Balanced, Speed, Lossless };
    QualityMode quality_mode = QualityMode::Balanced;
    bool wide_mtp_enabled_, mtp_h_valid_ = false, has_ple = false, serial_moe_rows_ = false, wide_dma_guarded_ = false;
    int wide_mtp_max_batch_ = parse_wide_mtp_max_batch(std::getenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH"));
    bool mtp_budget_cap_ = true;
    bool fused_softcap_argmax = true, samp = false, json = false, lm_shard = false, skip_kv_shared_suffix = false;
    bool tp_p2p_req = false, vmm_stats_ = false, fail_score = false;
    int64_t ple_n_rows = kVocab;
    int ple_total_dim = 128;
    // 0 = off, 1 = retain shared_ptrs in simulated quarantine and null members inside run_layers,
    // 2 = release immediately (last owner may free unless forward_wide_batch_mtp holds local refs).
    int simulate_wide_host_retain = 0;
    std::vector<std::shared_ptr<WideRowInts>> retained_host_sim;

    gemma4_ring::native::Config swa_ring_;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{}, wide_slot_floor{};
    std::array<std::vector<std::pair<int, int>>, MAX_WIDE_BATCH> slot_pic_spans_{};
    struct Pre {
        std::vector<int32_t> t;
        void write(int pos, const int32_t* s, int n) {
            t.resize(static_cast<size_t>(pos));
            if (n) t.insert(t.end(), s, s + n);
        }
        void reset() { t.clear(); }
        void forget() { t.clear(); }
    };
    std::array<Pre, MAX_WIDE_BATCH> slot_prefix_;

    struct { int vocab_size = kVocab, n_embd = 2, swa_window = 1024; float rms_eps = 0.0f, final_logit_softcap = 30.0f; } cfg;
    struct Layer { int head_dim = 256, n_heads = 16, n_kv_heads = 8; bool is_swa = false; };
    std::vector<Layer> layers{Layer{256, 16, 8, false}};
    struct Hc {
        int n = 0; bool on = false;
        void invalidate() { ++n; } void on_reset() { ++n; } void on_tokens(int, const int32_t*, int) {}
        bool active(int ws) const { return on && ws == 1; }
    } hc;
    struct { float d_norm[16]{}, d_x[2048]{}, output_norm[16]{}; } peer_storage;
    int hc_wide_slots() const { return 1; }
    auto& peer(int) { return peer_storage; }
    std::vector<Dev> devs{1};
    Dev dev;
    struct Peer { P2p p2p_partial; float* d_partial = nullptr; };
    P2p p2p_partial;
    float* d_partial = nullptr;
    std::vector<Peer> peers;
    int mtp_req_steps_ = 0, mtp_req_drafted_ = 0, mtp_req_accepted_ = 0, mtp_req_tokens_ = 0;
    std::unique_ptr<Mtp> mtp_ = std::make_unique<Mtp>();

    float* d_wide_mtp_h = nullptr;
    std::vector<uint8_t> slot_mtp_h_valid_;
    Weight tok_embd, lm_head;
    void* active_prof_ = nullptr;
    float* output_norm = nullptr;
    float d_x[2048]{}, d_norm[2048]{};
    int32_t d_tokens[1024]{}, d_argmax[1024]{};
    float logits[2048]{}, vlogits[2048]{};
    float *d_logits = logits, *d_vlogits = vlogits;
    int32_t d_vids_storage[64]{}; int32_t* d_vids = d_vids_storage;
    int sampler_scratch_ = 0;
    float* d_argmax_part_vals = nullptr;
    int32_t* d_argmax_part_ids = nullptr;
    int32_t* d_wide_mtp_p = nullptr;
    std::shared_ptr<WideRowInts> h_wide_mtp_tok_, h_wide_mtp_slot_, h_wide_mtp_pos_, h_wide_mtp_p_, h_wide_mtp_target_;
    std::shared_ptr<std::vector<float>> h_wide_mtp_ple_;
    sampler::SamplingParams sampling_;
    std::vector<int32_t> sampling_history;

    std::mt19937 rng{1};
    std::vector<std::vector<uint64_t>> kv = std::vector<std::vector<uint64_t>>(MAX_WIDE_BATCH, std::vector<uint64_t>(16384, 0));
    std::vector<std::pair<int, int>> pass_log, vmm_log;
    std::vector<int32_t> pass_tok;

    Gemma4Graph() : wide_mtp_enabled_(env_flag("B70_GEMMA4_WIDE_MTP", true)) { mtp_->g = this; }

    bool sampling_active() const { return samp; }
    bool json_active() const { return json; }
    bool supports_slot_prefill() const noexcept { return tp == 1 && wide_slots > 1; }
    bool supports_prefill_slots_batch() const noexcept { return supports_slot_prefill(); }
    void report_swa_ring_vmm(const char*) const {}
    struct ProfStep { int tokens; ProfStep(Gemma4Graph*, int&, int n) : tokens(n) {} ~ProfStep() {} };
    void ensure_vmm_kv(int s, int e) { CHECK(s >= 0 && s < MAX_WIDE_BATCH && e <= slot_ctx); vmm_log.emplace_back(s, e); }
    void shard_lm_head(int, bool, int, bool) {}
    float* shard_logits(bool) { return d_vlogits; }
    void sharded_argmax(bool, int, int32_t*) {}
    std::vector<int32_t> sampling_row_history(const int32_t*, size_t) const { return {}; }
    int32_t forward_chunk(const int32_t* tok, int n, bool) {
        CHECK(n == 1);
        const int pos = wide_slot_len[0];
        run_layers(tok, nullptr, &pos, 1, false, false);
        launch_rmsnorm(dev.q, d_x, output_norm, d_norm, 1, cfg.n_embd, cfg.rms_eps);
        const int32_t next = nxt(load_u64(d_norm));
        cur_pos = pos + 1;
        wide_slot_len[0] = cur_pos;
        if (mtp_) {
            std::memcpy(mtp_->d_h, d_norm, size_t(cfg.n_embd) * sizeof(float));
            mtp_h_valid_ = true;
            share_serial_mtp_h();
        }
        return next;
    }

    void run_layers(const int32_t* t, const int32_t* slots, const int32_t* p, int R, bool wide, bool kv_only = false) {
        (void)kv_only;
        CHECK(R >= 1 && R <= MAX_PREFILL_CHUNK);
        std::vector<int32_t> sl(static_cast<size_t>(R)), ps(static_cast<size_t>(R));
        for (int m = 0; m < R; ++m) {
            sl[static_cast<size_t>(m)] = slots ? slots[m] : view_slot;
            ps[static_cast<size_t>(m)] = p ? p[m] : (cur_pos + m);
            const int s = sl[static_cast<size_t>(m)], pos = ps[static_cast<size_t>(m)];
            CHECK(s >= 0 && s < wide_slots && pos >= 0 && pos < slot_ctx);
            CHECK(wide_slot_len[s] <= pos);
            if (wide) ensure_vmm_kv(s, pos + 1);
            pass_log.emplace_back(s, pos);
            pass_tok.push_back(t[m]);
        }
        for (int m = 0; m < R;) {
            int n = 1;
            while (m + n < R && sl[m + n] == sl[m] && ps[m + n] == ps[m] + n) ++n;
            if (swa_ring_.active) (void)gemma4_ring::native::translate(swa_ring_, sl[m], ps[m], n);
            m += n;
        }
        for (int m = 0; m < R; ++m) {
            const int s = sl[static_cast<size_t>(m)], pos = ps[static_cast<size_t>(m)];
            const uint64_t prev = pos > 0 ? kv[s][static_cast<size_t>(pos - 1)] : (uint64_t(s) + 99u);
            const uint64_t h = mix(prev, t[m]);
            kv[s][static_cast<size_t>(pos)] = h;
            store_u64(d_x + 2 * m, h);
        }
        if (wide && simulate_wide_host_retain != 0) {
            for (auto* h : {&h_wide_mtp_tok_, &h_wide_mtp_slot_, &h_wide_mtp_pos_}) {
                if (simulate_wide_host_retain == 1) retained_host_sim.push_back(*h);
                h->reset();   // simulated DMA guard / quarantine retain gives up the member owner
            }
        }
    }
    void project(Queue&, const Weight&, const float* x, float* y, int, int E, int n) {
        std::memcpy(y, x, size_t(n) * size_t(E) * sizeof(float));
    }
    int32_t score_and_sample_from_d_norm() {
        if (fail_score) { fail_score = false; throw std::runtime_error("injected score failure"); }
        return nxt(load_u64(d_norm));
    }

__EXTRACTED_METHODS__
};
'''

CPP_POST = r'''
SlotView::SlotView(Gemma4Graph& gg, int slot, int pos0) : g(gg), saved_view(gg.view_slot), saved_pos(gg.cur_pos) {
    g.view_slot = slot; g.cur_pos = pos0;
}
SlotView::~SlotView() { g.view_slot = saved_view; g.cur_pos = saved_pos; }


void Mtp::draft_wide(Queue&, const Weight&, const int32_t* slots, const int32_t* P, const int32_t* tok,
                     const float* hh, int B, int k, int32_t* out, void*) {
    if (B <= 0 || k <= 0) return;
    if (throw_in_draft) throw std::runtime_error("injected draft_wide throw");
    ++calls;
    maxB = std::max(maxB, B);
    last_k_arg = k;
    last_B_arg = B;
    last_slots.assign(slots, slots + B);
    last_P.assign(P, P + B);
    for (int b = 0; b < B; ++b) {
        const int sb = slots[b];
        uint64_t h = load_u64(hh + 2 * sb);
        CHECK(h == g->kv[sb][static_cast<size_t>(P[b] - 1)]);
        CHECK(P[b] == g->wide_slot_len[sb]);
        int32_t t = tok[b];
        for (int s = 0; s < k; ++s) {
            h = mix(h, t);
            t = nxt(h);
            if (draft_mode == 1 && s == 0) t = (t + 1) % kVocab;               // guaranteed first-draft rejection
            else if (draft_mode == 0 && g->rng() % 5 == 0) t = static_cast<int32_t>(g->rng() % uint32_t(kVocab));
            out[b * k + s] = t;
        }
    }
}

void Mtp::draft(Queue&, const Weight&, int32_t cur_tok, int P, int k, int32_t* out, void*) {
    ++serial_draft_calls;
    if (k <= 0) return;
    uint64_t h = load_u64(d_h);
    CHECK(P > 0 && h == g->kv[0][static_cast<size_t>(P - 1)]);
    int32_t t = cur_tok;
    for (int s = 0; s < k; ++s) {
        h = mix(h, t);
        t = nxt(h);
        if (draft_mode == 1 && s == 0) t = (t + 1) % kVocab;
        else if (draft_mode == 0 && g->rng() % 5 == 0) t = static_cast<int32_t>(g->rng() % uint32_t(kVocab));
        out[s] = t;
    }
}

namespace {

static void enable_wide(Gemma4Graph& g) {
    g.d_wide_mtp_h = nullptr;
    g.init_wide_mtp();
    CHECK(g.supports_wide_mtp());
    CHECK(g.d_wide_mtp_h != nullptr && g.d_wide_mtp_p != nullptr);
    CHECK(int(g.slot_mtp_h_valid_.size()) == g.wide_slots);
}

static void seed_slot_scored_w(Gemma4Graph& g, int slot, int count) {
    CHECK(count == 1);
    int32_t tok = int32_t((g.wide_slot_len[slot] * 7 + slot) % (kVocab - 5)), out_next = -1;
    int sl = slot, po = g.wide_slot_len[slot];
    g.forward_wide_batch_masked(&tok, &sl, &po, 1, nullptr, &out_next);
    CHECK(g.wide_slot_len[slot] == po + 1 && out_next >= 0);
}

struct WmSummary { int calls = 0, tokens = 0, zero_acc = 0, full_acc = 0; };

// Independent serial greedy replay oracle: starting from pre-call KV hash at p-1 and pending
// token cur_tokens[i], simulate serial greedy decode steps one by one (feed cur -> emit argmax
// -> feed emitted token at next position). WM only commits accepted drafts, so EVERY token WM
// returns must equal the oracle's token at that position and KV/slot state must match serial.
static WmSummary check_wm_call(Gemma4Graph& g, const std::vector<int32_t>& tok, const std::vector<int32_t>& slots,
                               const std::vector<int32_t>& pos, const std::vector<int32_t>& budget,
                               int* out_acc = nullptr, int* out_draft = nullptr) {
    const int B = int(tok.size());
    CHECK(int(slots.size()) == B && int(pos.size()) == B && int(budget.size()) == B);

    const bool plain_fallback = B > g.wide_mtp_max_batch_;
    int k_cap = std::min({g.mtp_k_, g.kMaxMtpDraft, g.MAX_PREFILL_CHUNK / B - 1});
    if (g.swa_ring_.active) k_cap = std::min(k_cap, std::max(0, g.swa_ring_.cap - g.swa_ring_.window));

    std::vector<int> exp_depth(static_cast<size_t>(B), 0);
    std::vector<uint64_t> pre_h(static_cast<size_t>(B));
    int tot_d = 0, exp_n_draft = 0, exp_kmax = 0;
    for (int i = 0; i < B; ++i) {
        const int s = slots[static_cast<size_t>(i)], p = pos[static_cast<size_t>(i)];
        CHECK(s >= 0 && s < g.wide_slots && p >= 0 && p < g.slot_ctx && p <= g.wide_slot_len[s]);
        if (!plain_fallback && p > 0 && g.slot_mtp_h_ready(s, p))
            exp_depth[static_cast<size_t>(i)] = std::min({k_cap, budget[static_cast<size_t>(i)] - 1, g.slot_ctx - 1 - p});
        const int d = exp_depth[static_cast<size_t>(i)];
        if (d > 0) { ++exp_n_draft; exp_kmax = std::max(exp_kmax, d); }
        tot_d += d;
        pre_h[static_cast<size_t>(i)] = p > 0 ? g.kv[s][static_cast<size_t>(p - 1)] : (uint64_t(s) + 99u);
    }

    const int hc_before = g.hc.n;
    const int draft_calls_before = g.mtp_->calls;
    g.pass_log.clear();
    g.pass_tok.clear();
    g.vmm_log.clear();
    g.mtp_->last_k_arg = -1;
    g.mtp_->last_B_arg = -1;

    std::vector<std::vector<int32_t>> out;
    int drafted = -1, accepted = -1;
    g.forward_wide_batch_mtp(tok.data(), slots.data(), pos.data(), budget.data(), B, out, &drafted, &accepted);

    CHECK(!g.serial_moe_rows_ && g_verify == 0 && g.hc.n > hc_before);
    if (exp_n_draft > 0) {
        CHECK(g.mtp_->calls == draft_calls_before + 1);
        CHECK(g.mtp_->last_k_arg == exp_kmax && g.mtp_->last_B_arg == exp_n_draft);
    } else {
        CHECK(g.mtp_->calls == draft_calls_before);
    }
    if (plain_fallback) {
        CHECK(drafted == 0 && accepted == 0);
        CHECK(g.vmm_log.size() == static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            CHECK(g.vmm_log[static_cast<size_t>(i)].first == slots[static_cast<size_t>(i)]);
            CHECK(g.vmm_log[static_cast<size_t>(i)].second == pos[static_cast<size_t>(i)] + 1);
        }
    }

    std::vector<int> row0(static_cast<size_t>(B), 0);
    size_t cursor = 0;
    for (int i = 0; i < B; ++i) {
        const int s = slots[static_cast<size_t>(i)], p = pos[static_cast<size_t>(i)];
        row0[static_cast<size_t>(i)] = static_cast<int>(cursor);
        for (int j = 0; j <= exp_depth[static_cast<size_t>(i)]; ++j, ++cursor) {
            CHECK(cursor < g.pass_log.size());
            CHECK(g.pass_log[cursor].first == s && g.pass_log[cursor].second == p + j);
        }
    }
    CHECK(cursor == g.pass_log.size() && g.pass_tok.size() == cursor && int(out.size()) == B);

    WmSummary sum;
    sum.calls = 1;
    int sum_out = 0;
    for (int i = 0; i < B; ++i) {
        const int s = slots[static_cast<size_t>(i)], p = pos[static_cast<size_t>(i)], d = exp_depth[static_cast<size_t>(i)];
        const auto& o = out[static_cast<size_t>(i)];
        CHECK(!o.empty());
        const int max_tokens = std::min(budget[static_cast<size_t>(i)], 1 + d);
        CHECK(int(o.size()) <= max_tokens);

        uint64_t h = pre_h[static_cast<size_t>(i)];
        int32_t feed = tok[static_cast<size_t>(i)];
        std::vector<int32_t> sg_tok;
        std::vector<uint64_t> sg_kv;
        for (int j = 0; j < max_tokens; ++j) {
            h = mix(h, feed);
            const int32_t emit = nxt(h);
            sg_kv.push_back(h);
            sg_tok.push_back(emit);
            feed = emit;
        }

        uint64_t replay = pre_h[static_cast<size_t>(i)];
        int32_t serial_feed = tok[static_cast<size_t>(i)];
        for (int j = 0; j < int(o.size()); ++j) {
            replay = mix(replay, serial_feed);
            const int32_t serial_next = nxt(replay);
            CHECK(o[static_cast<size_t>(j)] == serial_next);
            CHECK(o[static_cast<size_t>(j)] == sg_tok[static_cast<size_t>(j)]);
            CHECK(g.kv[s][static_cast<size_t>(p + j)] == replay);
            CHECK(g.kv[s][static_cast<size_t>(p + j)] == sg_kv[static_cast<size_t>(j)]);
            serial_feed = o[static_cast<size_t>(j)];
        }

        uint64_t chain = pre_h[static_cast<size_t>(i)];
        const int r0 = row0[static_cast<size_t>(i)];
        for (int j = 0; j <= d; ++j) {
            chain = mix(chain, g.pass_tok[size_t(r0 + j)]);
            CHECK(g.kv[s][static_cast<size_t>(p + j)] == chain);
        }
        if (int(o.size()) < max_tokens) {
            const int jstop = int(o.size()) - 1;
            CHECK(jstop < d);
            CHECK(g.pass_tok[size_t(r0 + jstop + 1)] != o.back());
        }

        CHECK(g.wide_slot_len[s] == p + int(o.size()));
        CHECK(g.slot_mtp_h_valid_[static_cast<size_t>(s)] == 1 && g.slot_mtp_h_ready(s, g.wide_slot_len[s]));
        const uint64_t hw_h = load_u64(g.d_wide_mtp_h + 2 * s);
        CHECK(hw_h == sg_kv[o.size() - 1]);
        if (s == 0) CHECK(load_u64(g.mtp_->d_h) == hw_h && g.mtp_h_valid_);

        sum.tokens += static_cast<int>(o.size());
        sum_out += static_cast<int>(o.size());
        if (d > 0 && int(o.size()) == 1) ++sum.zero_acc;
        if (d > 0 && int(o.size()) == 1 + d) ++sum.full_acc;
    }
    const bool has_slot0 = std::find(slots.begin(), slots.end(), 0) != slots.end();
    CHECK(g.cur_pos == g.wide_slot_len[0]);
    CHECK(g.mtp_h_valid_ == has_slot0);
    CHECK(accepted == sum_out - B && drafted == tot_d && accepted <= drafted);
    if (out_acc) *out_acc = accepted;
    if (out_draft) *out_draft = drafted;
    return sum;
}

static void test_supports_and_init_gating() {
    Gemma4Graph g;
    g.wide_slots = 4; g.slot_ctx = 2048;
    CHECK(!g.supports_wide_mtp());
    g.init_wide_mtp();
    CHECK(g.mtp_->init_calls == 1 && g.mtp_->last_init_max_b == 4 && g.mtp_->last_init_slot_ctx == 2048);
    CHECK(g.d_wide_mtp_h != nullptr && g.slot_mtp_h_valid_.size() == 4 && g.supports_wide_mtp());
    CHECK(g.mtp_->wide_scratch_bytes(4) > 0 && g.mtp_->wide_scratch_bytes(64) > g.mtp_->wide_scratch_bytes(4));
    for (uint8_t v : g.slot_mtp_h_valid_) CHECK(v == 0);

    g.tp = 2; CHECK(!g.supports_wide_mtp()); g.tp = 1;
    g.wide_slots = 1; CHECK(!g.supports_wide_mtp()); g.wide_slots = 4;
    g.mtp_k_ = 0; CHECK(!g.supports_wide_mtp()); g.mtp_k_ = 4;
    g.wide_mtp_enabled_ = false; CHECK(!g.supports_wide_mtp()); g.wide_mtp_enabled_ = true;
    CHECK(g.wide_mtp_max_batch_ == 2);
    g.wide_mtp_max_batch_ = 0; CHECK(!g.supports_wide_mtp()); g.wide_mtp_max_batch_ = 2;

    setenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH", "0", 1);
    Gemma4Graph gcap0;
    gcap0.wide_slots = 4;
    CHECK(gcap0.wide_mtp_max_batch_ == 0);
    gcap0.init_wide_mtp();
    CHECK(gcap0.mtp_->init_calls == 0 && gcap0.d_wide_mtp_h == nullptr && gcap0.slot_mtp_h_valid_.empty());
    CHECK(!gcap0.supports_wide_mtp());
    unsetenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH");

    // B70_GEMMA4_WIDE_MTP=0 still overrides a positive B70_GEMMA4_WIDE_MTP_MAX_BATCH.
    setenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH", "4", 1);
    setenv("B70_GEMMA4_WIDE_MTP", "0", 1);
    Gemma4Graph gcap4_off;
    gcap4_off.wide_slots = 4;
    CHECK(gcap4_off.wide_mtp_max_batch_ == 4 && !gcap4_off.wide_mtp_enabled_);
    gcap4_off.init_wide_mtp();
    CHECK(gcap4_off.mtp_->init_calls == 0 && !gcap4_off.supports_wide_mtp());
    unsetenv("B70_GEMMA4_WIDE_MTP");
    unsetenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH");

    // supports_host_cache() reflects hc.active() and the ring guard (tri-state int: exact 1/0 here).
    CHECK(g.supports_host_cache() == 0);
    g.hc.on = true;
    CHECK(g.supports_host_cache() == 1);
    g.swa_ring_.active = true;
    CHECK(g.supports_host_cache() == 0);
    g.swa_ring_.active = false;
    g.hc.on = false;
    CHECK(g.supports_host_cache() == 0);

    setenv("B70_GEMMA4_WIDE_MTP", "0", 1);
    Gemma4Graph g0;
    g0.wide_slots = 4;
    g0.init_wide_mtp();
    CHECK(g0.mtp_->init_calls == 0 && g0.d_wide_mtp_h == nullptr && g0.slot_mtp_h_valid_.empty());
    CHECK(!g0.supports_wide_mtp());
    std::vector<std::vector<int32_t>> out;
    int32_t t[2] = {1, 2}, s[2] = {0, 1}, p[2] = {0, 0}, n[2] = {1, 1};
    CHECK(throws_as<std::logic_error>([&] { g0.forward_wide_batch_mtp(t, s, p, n, 2, out); }));
    CHECK(g0.wide_slot_len[0] == 0 && g0.wide_slot_len[1] == 0);
    unsetenv("B70_GEMMA4_WIDE_MTP");

    Gemma4Graph g1;
    g1.wide_slots = 4;
    g1.mtp_->init_wide_ok = false;
    g1.init_wide_mtp();
    CHECK(g1.d_wide_mtp_h == nullptr && !g1.supports_wide_mtp());
    Gemma4Graph g2;
    g2.wide_slots = 4;
    g2.dev.local_mem = 1024;
    g2.init_wide_mtp();
    CHECK(g2.d_wide_mtp_h == nullptr && g2.mtp_->init_calls == 0 && !g2.supports_wide_mtp());
    g_mock_vram_fits = false;
    Gemma4Graph g3;
    g3.wide_slots = 4;
    g3.init_wide_mtp();
    CHECK(g3.d_wide_mtp_h == nullptr && g3.mtp_->init_calls == 0 && !g3.supports_wide_mtp());
    g_mock_vram_fits = true;
}

static void test_transactional_init_oom_and_rollback() {
    // P2-2: d_wide_mtp_h allocation throws AFTER mtp_->init_wide and d_wide_mtp_p succeeded.
    Gemma4Graph g;
    g.wide_slots = 6;
    g.dev.fail_alloc_call = g.dev.alloc_calls + 3;  // #1 mtp_->init_wide, #2 d_wide_mtp_p, #3 d_wide_mtp_h
    g.init_wide_mtp();
    CHECK(g.dev.fail_alloc_call == g.dev.alloc_calls);  // all 3 alloc attempts happened
    CHECK(g.d_wide_mtp_h == nullptr && g.d_wide_mtp_p == nullptr);
    CHECK(!g.h_wide_mtp_p_ && !g.h_wide_mtp_target_ && g.slot_mtp_h_valid_.empty());
    CHECK(g.mtp_->wide_max_b == 0 && g.mtp_->reset_wide_calls == 1);
    CHECK(g.dev.allocs.empty() && g.dev.total_vram_bytes == 0);  // exact rollback of partial allocs
    CHECK(!g.supports_wide_mtp());
    g.dev.fail_alloc_call = -1;
    g.init_wide_mtp();
    CHECK(g.supports_wide_mtp() && g.mtp_->wide_max_b == 6);

    // Throw inside mtp_->init_wide after partial allocation.
    Gemma4Graph g2;
    g2.wide_slots = 4;
    g2.mtp_->throw_in_init = true;
    g2.init_wide_mtp();
    CHECK(g2.d_wide_mtp_h == nullptr && g2.d_wide_mtp_p == nullptr && g2.slot_mtp_h_valid_.empty());
    CHECK(g2.mtp_->wide_max_b == 0 && g2.mtp_->reset_wide_calls == 1 && !g2.supports_wide_mtp());
    CHECK(g2.dev.allocs.empty() && g2.dev.total_vram_bytes == 0);
}

static void test_lifecycle_validity() {
    Gemma4Graph g;
    g.wide_slots = 6; g.slot_ctx = 1024; g.mtp_k_ = 3;
    enable_wide(g);
    for (int s = 0; s < 6; ++s) seed_slot_scored_w(g, s, 1);
    for (int s = 0; s < 6; ++s) CHECK(g.slot_mtp_h_valid_[s] == 1 && g.slot_mtp_h_ready(s, 1));

    // Split copy vs publish contract.
    {
        const int sl[2] = {0, 2}, sr[2] = {1, 0};
        float src[8]{};
        store_u64(src + 0, 1111); store_u64(src + 2, 2222);
        g.mtp_h_valid_ = true;
        g.copy_slot_mtp_h(src, sl, sr, 2);
        CHECK(g.slot_mtp_h_valid_[0] == 0 && g.slot_mtp_h_valid_[2] == 0 && !g.mtp_h_valid_);
        CHECK(load_u64(g.d_wide_mtp_h) == 2222 && load_u64(g.mtp_->d_h) == 2222);
        g.publish_slot_mtp_h(sl, 2);
        CHECK(g.slot_mtp_h_valid_[0] == 1 && g.slot_mtp_h_valid_[2] == 1 && g.mtp_h_valid_);
        store_u64(src, 3333);
        g.keep_slot_mtp_h(src, sl, sr, 2);
        CHECK(load_u64(g.d_wide_mtp_h + 4) == 3333 && g.slot_mtp_h_valid_[0] == 1);
        g.drop_slot_mtp_h(99); g.drop_slot_mtp_h(-1);  // out-of-range safe
    }

    {
        int32_t tok[3] = {5, 6, 7}, out[3] = {-1, -1, -1};
        int sl[3] = {0, 1, 2}, po[3] = {1, 1, 1};
        uint8_t need[3] = {1, 0, 1};
        g.forward_wide_batch_masked(tok, sl, po, 3, need, out);
        CHECK(g.slot_mtp_h_valid_[0] == 1 && g.slot_mtp_h_valid_[1] == 0 && g.slot_mtp_h_valid_[2] == 1);
        CHECK(out[1] == -1 && out[0] >= 0 && out[2] >= 0);
        int sl2[2] = {3, 4}, po2[2] = {1, 1};
        uint8_t need0[2] = {0, 0};
        g.forward_wide_batch_masked(tok, sl2, po2, 2, need0, out);
        CHECK(g.slot_mtp_h_valid_[3] == 0 && g.slot_mtp_h_valid_[4] == 0);
    }
    {
        const int s = 5;
        std::vector<int32_t> t1 = {11, 12}, t2 = {13, 14};
        CHECK(g.prefill_slot_chunk(s, g.wide_slot_len[s], t1.data(), int(t1.size()), true) >= 0);
        CHECK(g.slot_mtp_h_valid_[s] == 1 && g.slot_mtp_h_ready(s, g.wide_slot_len[s]));
        const int p_after = g.wide_slot_len[s];
        CHECK(g.prefill_slot_chunk(s, p_after, t2.data(), int(t2.size()), false) == -1);
        CHECK(g.slot_mtp_h_valid_[s] == 0 && g.wide_slot_len[s] == p_after + int(t2.size()));
        CHECK(g.prefill_slot_chunk(s, g.wide_slot_len[s], t2.data(), int(t2.size()), true) >= 0);
        CHECK(g.slot_mtp_h_valid_[s] == 1);
    }
    {
        for (int s : {1, 2, 3}) seed_slot_scored_w(g, s, 1);
        const int p1 = g.wide_slot_len[1], p2 = g.wide_slot_len[2], p3 = g.wide_slot_len[3];
        std::vector<int32_t> ta = {21}, tb = {22, 23}, tc = {24};
        std::vector<SlotPrefillItem> items = {
            {ta.data(), 1, p1, int(ta.size()), true},
            {tb.data(), 2, p2, int(tb.size()), false},
            {tc.data(), 3, p3, int(tc.size()), true},
        };
        int32_t out[3] = {0, 0, 0};
        g.prefill_slots_batch(items.data(), 3, out);
        CHECK(g.slot_mtp_h_valid_[1] == 1 && g.slot_mtp_h_valid_[2] == 0 && g.slot_mtp_h_valid_[3] == 1);
        CHECK(out[0] >= 0 && out[1] == -1 && out[2] >= 0);
    }

    g.rewind_slot(4, 1);
    CHECK(g.slot_mtp_h_valid_[4] == 0 && g.wide_slot_len[4] == 1);
    seed_slot_scored_w(g, 4, 1);
    g.slot_mtp_h_valid_[0] = 1;
    g.hc_before_restore(40);
    CHECK(g.slot_mtp_h_valid_[0] == 0 && g.cur_pos == 0 && g.wide_slot_len[0] == 0);
    {
        g.cur_pos = 30; g.wide_slot_len[0] = 30; g.slot_mtp_h_valid_[0] = 1; g.mtp_h_valid_ = true;
        int32_t tok[2] = {7, 8};
        store_u64(g.d_x + 2, 0x1122334455667788ull);
        CHECK(g.finish_chunk(tok, 2, 1, false) == -1);
        CHECK(g.slot_mtp_h_valid_[0] == 0 && !g.mtp_h_valid_ && g.cur_pos == 32 && g.wide_slot_len[0] == 32);
        CHECK(g.finish_chunk(tok, 2, 1, true) >= 0);
        CHECK(g.slot_mtp_h_valid_[0] == 1 && g.mtp_h_valid_);
        CHECK(load_u64(g.d_wide_mtp_h) == 0x1122334455667788ull && load_u64(g.mtp_->d_h) == 0x1122334455667788ull);
    }

    // reset() zeroes seeded non-zero validity, lengths, floors, and ring high-water.
    g.swa_ring_.active = true; g.swa_ring_.window = 1024; g.swa_ring_.cap = 1280; g.swa_ring_.slots = 6;
    g.swa_ring_.hw[0] = 555; g.swa_ring_.last_lo[0] = 10;
    g.slot_pic_spans_[2].push_back({1, 3});
    std::fill(g.slot_mtp_h_valid_.begin(), g.slot_mtp_h_valid_.end(), uint8_t{1});
    g.wide_slot_floor[2] = 7;
    g.mtp_h_valid_ = true;
    g.cur_pos = 17;
    g.reset();
    CHECK(g.cur_pos == 0 && !g.mtp_h_valid_);
    CHECK(g.slot_mtp_h_valid_.size() == 6);
    for (uint8_t v : g.slot_mtp_h_valid_) CHECK(v == 0);
    for (int v : g.wide_slot_len) CHECK(v == 0);
    for (int v : g.wide_slot_floor) CHECK(v == 0);
    for (int v : g.swa_ring_.hw) CHECK(v == 0);
    for (int v : g.swa_ring_.last_lo) CHECK(v == 0);
    for (const auto& sp : g.slot_pic_spans_) CHECK(sp.empty());
}

static void test_wm_serial_parity_mixed_and_reject() {
    for (int mode = 0; mode < 3; ++mode) {
        Gemma4Graph g;
        g.wide_slots = 16; g.slot_ctx = 2048; g.mtp_k_ = 4; g.wide_mtp_max_batch_ = 64;
        g.mtp_->draft_mode = mode;
        enable_wide(g);
        const std::vector<int> slot_ids = {11, 0, 5, 3, 15, 7, 2};
        const int B = int(slot_ids.size());
        for (int i = 0; i < B; ++i) {
            const int s = slot_ids[static_cast<size_t>(i)];
            const int pre = (i % 4) * 3 + (i == 2 ? 0 : 1);
            for (int p = 0; p < pre; ++p) seed_slot_scored_w(g, s, 1);
            if (i == 4) g.rewind_slot(s, g.wide_slot_len[s]);  // drop hidden validity -> k_i = 0
        }
        WmSummary agg;
        for (int step = 0; step < 30; ++step) {
            std::vector<int32_t> tok(B), pos(B), budget(B);
            std::vector<int> sl(B);
            for (int i = 0; i < B; ++i) {
                sl[i] = slot_ids[static_cast<size_t>((i + step) % B)];
                const int s = sl[i];
                pos[i] = g.wide_slot_len[s];
                tok[i] = (step * 13 + i * 7 + s) % (kVocab - 3);
                budget[i] = 1 + ((step + i) % 8);  // budgets 1..8 exercise k_i = 0..4
            }
            WmSummary ws = check_wm_call(g, tok, sl, pos, budget);
            agg.calls += ws.calls; agg.tokens += ws.tokens; agg.zero_acc += ws.zero_acc; agg.full_acc += ws.full_acc;
            if (step % 7 == 3) {
                const int rs = sl[0];
                const int rp = std::max(0, g.wide_slot_len[rs] - 2);
                g.rewind_slot(rs, rp);
                CHECK(g.slot_mtp_h_valid_[rs] == 0);
            }
        }
        CHECK(agg.tokens > 100);
        if (mode == 1) CHECK(agg.zero_acc > 50);
        if (mode == 2) CHECK(agg.full_acc > 50);
    }

    // Pre-validation refusals mutate nothing (also when B > max_batch would otherwise fall back).
    {
        Gemma4Graph g;
        g.wide_slots = 8; g.slot_ctx = 512; g.wide_mtp_max_batch_ = 1;
        enable_wide(g);
        seed_slot_scored_w(g, 1, 1);
        seed_slot_scored_w(g, 2, 1);
        const auto len0 = g.wide_slot_len; const auto val0 = g.slot_mtp_h_valid_;
        std::vector<std::vector<int32_t>> out;
        int32_t t2[2] = {1, 2}, sl_dup[2] = {1, 1}, po[2] = {1, 1}, b2[2] = {2, 2}, b1[2] = {0, 2};
        int32_t sl_other[2] = {1, 2};
        CHECK(throws_as<std::invalid_argument>([&] { g.forward_wide_batch_mtp(t2, sl_dup, po, b2, 2, out); }));
        CHECK(throws_as<std::invalid_argument>([&] { g.forward_wide_batch_mtp(t2, sl_other, po, b1, 2, out); }));
        int32_t bad_tok = kVocab + 5;
        CHECK(throws_as<std::out_of_range>([&] { g.forward_wide_batch_mtp(&bad_tok, sl_dup, po, b2, 1, out); }));
        int32_t s0i = 1, pbad = 99, nb = 2;
        CHECK(throws_as<std::out_of_range>([&] { g.forward_wide_batch_mtp(&t2[0], &s0i, &pbad, &nb, 1, out); }));
        CHECK(throws_as<std::invalid_argument>([&] { g.forward_wide_batch_mtp(nullptr, sl_dup, po, b2, 2, out); }));
        CHECK(throws_as<std::invalid_argument>([&] { g.forward_wide_batch_mtp(t2, sl_dup, po, b2, 0, out); }));
        CHECK(g.wide_slot_len == len0 && g.slot_mtp_h_valid_ == val0);
    }
}

static void test_wm_b64_saturation() {
    Gemma4Graph g;
    g.wide_slots = 64; g.slot_ctx = 8192; g.mtp_k_ = 4; g.wide_mtp_max_batch_ = 64;
    enable_wide(g);
    std::vector<int32_t> tok(64), out(64);
    std::vector<int> sl(64), po(64, 0);
    for (int b = 0; b < 64; ++b) {
        sl[static_cast<size_t>(b)] = (b * 37 + 11) % 64;  // permutation of 0..63, non-contiguous
        tok[static_cast<size_t>(b)] = sl[static_cast<size_t>(b)] % 50 + 1;
    }
    std::vector<int> sorted_sl = sl;
    std::sort(sorted_sl.begin(), sorted_sl.end());
    for (int i = 0; i < 64; ++i) CHECK(sorted_sl[i] == i);
    uint8_t need[64]; std::fill_n(need, 64, uint8_t{1});
    g.forward_wide_batch_masked(tok.data(), sl.data(), po.data(), 64, need, out.data());
    for (int s = 0; s < 64; ++s) CHECK(g.slot_mtp_h_ready(s, 1));

    g.mtp_->draft_mode = 2;
    std::vector<int32_t> p64(64, 1), b64(64, 4);
    check_wm_call(g, tok, sl, p64, b64);
    CHECK(g.pass_log.size() == 256);  // k_cap = min(4, 4, 256/64 - 1) = 3 -> R = 64 * 4 = 256
    for (int s = 0; s < 64; ++s) CHECK(g.wide_slot_len[s] == 5);

    g.mtp_->draft_mode = 0;
    for (int step = 0; step < 8; ++step) {
        for (int b = 0; b < 64; ++b) {
            const int s = sl[static_cast<size_t>(b)];
            p64[static_cast<size_t>(b)] = g.wide_slot_len[s];
            b64[static_cast<size_t>(b)] = 1 + ((b + step) % 4);
            tok[static_cast<size_t>(b)] = (tok[static_cast<size_t>(b)] + 3) % kVocab;
        }
        check_wm_call(g, tok, sl, p64, b64);
        CHECK(g.pass_log.size() <= 256);
    }
}

static void test_wm_swa_ring_wrap_highwater() {
    Gemma4Graph g;
    g.wide_slots = 8; g.slot_ctx = 8192; g.mtp_k_ = 4; g.wide_mtp_max_batch_ = 8;
    g.swa_ring_.active = true; g.swa_ring_.window = 1024; g.swa_ring_.cap = 1280; g.swa_ring_.slots = 8;
    enable_wide(g);

    for (int s : {0, 1, 2, 5}) {
        int p = 0;
        while (p < 1400) {
            const int M = std::min(256, 1400 - p);
            std::vector<int32_t> chunk(static_cast<size_t>(M));
            for (int j = 0; j < M; ++j) chunk[static_cast<size_t>(j)] = (p + j + s) % kVocab;
            g.prefill_slot_chunk(s, p, chunk.data(), M, true);
            p += M;
        }
        CHECK(g.wide_slot_len[s] == 1400 && g.slot_mtp_h_ready(s, 1400));
    }
    CHECK(g.swa_ring_.hw[1] >= 1400);

    const std::vector<int32_t> slots = {5, 0, 2, 1};
    std::vector<int32_t> pos = {1400, 1279, 1280, 1023}, budget = {5, 4, 6, 3};
    std::vector<int32_t> tok = {4, 5, 6, 7};
    g.mtp_->draft_mode = 0;
    for (int step = 0; step < 10; ++step) {
        for (size_t i = 0; i < slots.size(); ++i) pos[i] = g.wide_slot_len[slots[i]];
        check_wm_call(g, tok, slots, pos, budget);
        for (size_t i = 0; i < tok.size(); ++i) tok[i] = (tok[i] + 11) % kVocab;
    }
    for (int s : {0, 1, 2, 5}) CHECK(g.swa_ring_.hw[s] >= g.wide_slot_len[s]);

    const auto len0 = g.wide_slot_len; const auto val0 = g.slot_mtp_h_valid_; const auto hw0 = g.swa_ring_.hw;
    std::vector<std::vector<int32_t>> out;
    int32_t bad_pos = 50, bt = 3, bs = 1, bb = 2;
    CHECK(throws_as<std::invalid_argument>([&] { g.forward_wide_batch_mtp(&bt, &bs, &bad_pos, &bb, 1, out); }));
    CHECK(g.wide_slot_len == len0 && g.slot_mtp_h_valid_ == val0 && g.swa_ring_.hw == hw0);

    Gemma4Graph g2;
    g2.wide_slots = 4; g2.slot_ctx = 4096; g2.mtp_k_ = 4;
    g2.swa_ring_.active = true; g2.swa_ring_.window = 1024; g2.swa_ring_.cap = 1026; g2.swa_ring_.slots = 4;
    enable_wide(g2);
    int p = 0;
    while (p < 1100) {
        const int M = std::min(3, 1100 - p);
        std::vector<int32_t> chunk(static_cast<size_t>(M), 9);
        g2.prefill_slot_chunk(1, p, chunk.data(), M, true);
        p += M;
    }
    check_wm_call(g2, {12}, {1}, {g2.wide_slot_len[1]}, {10});
    CHECK(g2.pass_log.size() <= 1 + 2);  // k_cap = cap - window = 2
}

static void test_wm_image_refusal_and_pos0_restart() {
    Gemma4Graph g;
    g.wide_slots = 4; g.slot_ctx = 1024;
    enable_wide(g);
    for (int s = 0; s < 4; ++s) seed_slot_scored_w(g, s, 1);
    for (int j = 0; j < 20; ++j) seed_slot_scored_w(g, 2, 1);
    g.slot_pic_spans_[2].push_back({3, 19});

    const auto len0 = g.wide_slot_len; const auto val0 = g.slot_mtp_h_valid_; const auto spans0 = g.slot_pic_spans_[2];
    const int hc0 = g.hc.n, cur0 = g.cur_pos;
    g.pass_log.clear();
    std::vector<std::vector<int32_t>> out;
    std::vector<int32_t> t = {7, 8}, s = {0, 2}, p = {1, 20}, b = {4, 4};
    int od = -1, oa = -1;
    CHECK(throws_as<std::invalid_argument>([&] { g.forward_wide_batch_mtp(t.data(), s.data(), p.data(), b.data(), 2, out, &od, &oa); }));
    CHECK(od == 0 && oa == 0);
    CHECK(g.wide_slot_len == len0 && g.slot_mtp_h_valid_ == val0 && g.slot_pic_spans_[2] == spans0);
    CHECK(g.hc.n == hc0 && g.cur_pos == cur0 && g.pass_log.empty());

    std::vector<int32_t> p0 = {0, 0};
    check_wm_call(g, t, s, p0, b);
    CHECK(g.slot_pic_spans_[2].empty() && g.wide_slot_len[2] == 1);
}

static void test_exception_validity_non_leak_and_dma_guard() {
    for (bool double_fault : {false, true}) {
        Gemma4Graph g;
        g.wide_slots = 6; g.slot_ctx = 1024; g.mtp_k_ = 4; g.wide_mtp_max_batch_ = 8;
        enable_wide(g);
        for (int s = 0; s < 6; ++s) for (int j = 0; j < 3; ++j) seed_slot_scored_w(g, s, 1);
        g.dev.q.fail_next_wait_and_throw = true;
        g.dev.q.fail_wait = double_fault;
        std::vector<std::vector<int32_t>> out;
        int32_t t[3] = {11, 12, 13}, s[3] = {0, 2, 4}, p[3] = {3, 3, 3}, b[3] = {4, 4, 4};
        CHECK(throws_as<std::runtime_error>([&] { g.forward_wide_batch_mtp(t, s, p, b, 3, out); }));
        for (int sl : {0, 2, 4}) {
            CHECK(g.slot_mtp_h_valid_[static_cast<size_t>(sl)] == 0);
            CHECK(!g.slot_mtp_h_ready(sl, p[0]) && !g.slot_mtp_h_ready(sl, 6));
            CHECK(g.wide_slot_len[sl] == 3);
        }
        CHECK(g.slot_mtp_h_valid_[1] == 1);
        CHECK(!g.mtp_h_valid_ && !g.serial_moe_rows_ && g_verify == 0);
        if (double_fault) CHECK(!g.h_wide_mtp_target_);
        else CHECK(g.h_wide_mtp_target_ != nullptr);

        g.dev.q.fail_wait = false;
        check_wm_call(g, {11, 12, 13}, {0, 2, 4}, {3, 3, 3}, {4, 4, 4});
    }

    {
        Gemma4Graph g;
        g.wide_slots = 4;
        enable_wide(g);
        seed_slot_scored_w(g, 1, 1);
        g.mtp_->throw_in_draft = true;
        std::vector<std::vector<int32_t>> out;
        int32_t t = 5, s = 1, p = 1, b = 3;
        CHECK(throws_as<std::runtime_error>([&] { g.forward_wide_batch_mtp(&t, &s, &p, &b, 1, out); }));
        CHECK(g.wide_slot_len[1] == 1 && g.slot_mtp_h_valid_[1] == 1);
    }
    {
        Gemma4Graph g;
        g.wide_slots = 4;
        enable_wide(g);
        seed_slot_scored_w(g, 1, 1);
        g.dev.q.fail_next_wait_and_throw = true;
        int32_t t = 6, sl = 1, po = 1, out = -1;
        CHECK(throws_as<std::runtime_error>([&] { g.forward_wide_batch_masked(&t, &sl, &po, 1, nullptr, &out); }));
        CHECK(g.slot_mtp_h_valid_[1] == 0 && !g.slot_mtp_h_ready(1, g.wide_slot_len[1]));
    }
    {
        Gemma4Graph g;
        g.wide_slots = 4;
        enable_wide(g);
        int32_t c[2] = {4, 5};
        g.fail_score = true;
        CHECK(throws_as<std::runtime_error>([&] { g.prefill_slot_chunk(1, 0, c, 2, true); }));
        CHECK(g.slot_mtp_h_valid_[1] == 0);

        seed_slot_scored_w(g, 0, 1); seed_slot_scored_w(g, 2, 1);
        int32_t ta = 7, tb = 8;
        std::vector<SlotPrefillItem> items = {{&ta, 0, g.wide_slot_len[0], 1, true}, {&tb, 2, g.wide_slot_len[2], 1, true}};
        g.fail_score = true;
        int32_t o[2];
        CHECK(throws_as<std::runtime_error>([&] { g.prefill_slots_batch(items.data(), 2, o); }));
        CHECK(g.slot_mtp_h_valid_[0] == 0 && g.slot_mtp_h_valid_[2] == 0);
    }
    {
        auto owner = std::make_shared<std::vector<int32_t>>(64, 42);
        std::weak_ptr<std::vector<int32_t>> weak = owner;
        Queue q;
        q.fail_wait = true;
        {
            WideHostDmaGuard<std::vector<int32_t>> guard(q, owner, 999);
            owner.reset();
            CHECK(weak.lock() != nullptr);
        }
        CHECK(!owner && weak.lock() != nullptr);  // quarantined in DmaQuarantine::global(), never freed in flight
    }
}

static void test_p11_hd128_refusal_zero_leaks() {
    // Target HD128 layer refused by init_wide_mtp() before touching mtp_ or allocating anything.
    for (bool mixed : {false, true}) {
        Gemma4Graph g;
        g.wide_slots = 4; g.has_ple = true; g.ple_total_dim = 64;
        if (mixed) g.layers.push_back(Gemma4Graph::Layer{128, 16});
        else g.layers = {Gemma4Graph::Layer{128, 16}};
        g.init_wide_mtp();
        CHECK(!g.supports_wide_mtp() && g.d_wide_mtp_h == nullptr && g.d_wide_mtp_p == nullptr);
        CHECK(g.mtp_->init_calls == 0 && g.mtp_->wide_max_b == 0);
        CHECK(!g.h_wide_mtp_tok_ && !g.h_wide_mtp_slot_ && !g.h_wide_mtp_pos_ &&
              !g.h_wide_mtp_p_ && !g.h_wide_mtp_target_ && !g.h_wide_mtp_ple_);
        CHECK(g.slot_mtp_h_valid_.empty());
        CHECK(g.dev.allocs.empty() && g.dev.total_vram_bytes == 0);
    }

    // Drafter HD128 layer refused directly by Gemma4Mtp::init_wide() with zero allocations.
    {
        Gemma4Graph g;
        g.mtp_->layers[2].head_dim = 128;
        std::string why;
        CHECK(!g.mtp_->init_wide(g.dev, 4, g.slot_ctx, &why));
        CHECK(!why.empty() && g.mtp_->wide_max_b == 0 && g.mtp_->init_calls == 1);
        CHECK(g.dev.allocs.empty() && g.dev.total_vram_bytes == 0);
    }

    // Drafter HD128 layer reached through init_wide_mtp() (target HD ok): mtp_->init_wide returns false,
    // init_wide_mtp allocates no host/device wide state and leaks nothing.
    {
        Gemma4Graph g;
        g.wide_slots = 4; g.has_ple = true; g.ple_total_dim = 64;
        g.mtp_->layers[3].head_dim = 128;
        g.init_wide_mtp();
        CHECK(g.mtp_->init_calls == 1 && g.mtp_->wide_max_b == 0);
        CHECK(!g.supports_wide_mtp() && g.d_wide_mtp_h == nullptr && g.d_wide_mtp_p == nullptr);
        CHECK(!g.h_wide_mtp_tok_ && !g.h_wide_mtp_slot_ && !g.h_wide_mtp_pos_ &&
              !g.h_wide_mtp_p_ && !g.h_wide_mtp_target_ && !g.h_wide_mtp_ple_);
        CHECK(g.slot_mtp_h_valid_.empty());
        CHECK(g.dev.allocs.empty() && g.dev.total_vram_bytes == 0);
    }

    // P1-4: full-attention HD256 with n_heads=128, n_kv_heads=8 (FlashDecode route in serial M=1)
    // is refused by init_wide_mtp() before allocating anything; SWA HD256 with same head counts is ok.
    {
        Gemma4Graph g;
        g.wide_slots = 4; g.has_ple = true; g.ple_total_dim = 64;
        g.layers = {Gemma4Graph::Layer{256, 128, 8, false}};
        g.init_wide_mtp();
        CHECK(!g.supports_wide_mtp() && g.d_wide_mtp_h == nullptr && g.d_wide_mtp_p == nullptr);
        CHECK(g.mtp_->init_calls == 0 && g.mtp_->wide_max_b == 0);
        CHECK(!g.h_wide_mtp_tok_ && !g.h_wide_mtp_slot_ && !g.h_wide_mtp_pos_ &&
              !g.h_wide_mtp_p_ && !g.h_wide_mtp_target_ && !g.h_wide_mtp_ple_);
        CHECK(g.slot_mtp_h_valid_.empty());
        CHECK(g.dev.allocs.empty() && g.dev.total_vram_bytes == 0);
    }
    for (int sw : {0, 1, 2}) {
        Gemma4Graph g;
        g.wide_slots = 4; g.dev.local_mem = 512u << 10;
        g.cfg.swa_window = sw;
        g.layers = {Gemma4Graph::Layer{256, 128, 8, true}};
        if (sw < 2) {
            g.init_wide_mtp();
            CHECK(!g.supports_wide_mtp() && g.d_wide_mtp_h == nullptr && g.d_wide_mtp_p == nullptr);
            CHECK(g.mtp_->init_calls == 0 && g.dev.allocs.empty() && g.dev.total_vram_bytes == 0);
        } else {
            enable_wide(g);
            CHECK(g.supports_wide_mtp());
        }
    }

    // Sanity: has_ple sizes h_wide_mtp_ple_ by ple_total_dim when init succeeds.
    {
        Gemma4Graph g;
        g.wide_slots = 4; g.has_ple = true; g.ple_total_dim = 64;
        enable_wide(g);
        CHECK(g.h_wide_mtp_ple_ && g.h_wide_mtp_ple_->size() == static_cast<size_t>(g.MAX_PREFILL_CHUNK) * 64u);
        CHECK(g.h_wide_mtp_tok_ && g.h_wide_mtp_slot_ && g.h_wide_mtp_pos_);
    }
}

static void test_p12_wide_host_owner_retain_and_recreate() {
    for (int mode : {1, 2}) {   // 1: retained by simulated quarantine; 2: released immediately
        Gemma4Graph g;
        g.wide_slots = 4; g.slot_ctx = 1024; g.mtp_k_ = 4; g.wide_mtp_max_batch_ = 8;
        enable_wide(g);
        for (int s = 0; s < 4; ++s) for (int j = 0; j < 3; ++j) seed_slot_scored_w(g, s, 1);

        // Pre-nulled members at entry are recreated cleanly.
        g.h_wide_mtp_tok_.reset(); g.h_wide_mtp_slot_.reset(); g.h_wide_mtp_pos_.reset();
        g.h_wide_mtp_target_.reset();
        check_wm_call(g, {11, 12, 13}, {0, 1, 2}, {3, 3, 3}, {4, 4, 4});
        CHECK(g.h_wide_mtp_tok_ && g.h_wide_mtp_slot_ && g.h_wide_mtp_pos_ && g.h_wide_mtp_target_);

        // Mid-flight run_layers retain gives up the members; forward_wide_batch_mtp must keep
        // its rows alive via local refs (mode 2 catches UAF under ASan if it did not) and finish.
        g.simulate_wide_host_retain = mode;
        const int p0 = g.wide_slot_len[2], p1 = g.wide_slot_len[0], p2 = g.wide_slot_len[1];
        check_wm_call(g, {21, 22, 23}, {2, 0, 1}, {p0, p1, p2}, {4, 4, 4});
        CHECK(!g.h_wide_mtp_tok_ && !g.h_wide_mtp_slot_ && !g.h_wide_mtp_pos_);
        CHECK(g.h_wide_mtp_target_ != nullptr);
        CHECK(mode == 1 ? (g.retained_host_sim.size() == 3) : g.retained_host_sim.empty());
        g.retained_host_sim.clear();   // simulated quarantine retires the retained owners

        // Next call recreates null members cleanly again and matches the serial oracle.
        g.simulate_wide_host_retain = 0;
        check_wm_call(g, {31, 32}, {1, 3}, {g.wide_slot_len[1], g.wide_slot_len[3]}, {3, 4});
        CHECK(g.h_wide_mtp_tok_ && g.h_wide_mtp_slot_ && g.h_wide_mtp_pos_);
    }
}

static void test_p25_late_copy_throw_atomic_commit() {
    for (bool exact_pos : {true, false}) {
        Gemma4Graph g;
        g.wide_slots = 6; g.slot_ctx = 1024; g.mtp_k_ = 4; g.wide_mtp_max_batch_ = 8;
        enable_wide(g);
        for (int s : {0, 2, 3}) for (int j = 0; j < 3; ++j) seed_slot_scored_w(g, s, 1);

        const std::vector<int32_t> sl = {2, 3, 0};
        std::vector<int32_t> pos(3), budget(3, 4), tok = {7, 8, 9};
        for (int i = 0; i < 3; ++i)
            pos[static_cast<size_t>(i)] = g.wide_slot_len[static_cast<size_t>(sl[i])] - (exact_pos ? 0 : 1);
        // Slot 0 rewind sets cur_pos = pos_of[0]; seed cur_pos to that same value so a pre-commit
        // failure must leave cur_pos bit-for-bit unchanged.
        g.cur_pos = pos[2];
        const auto len0 = g.wide_slot_len;
        const auto val0 = g.slot_mtp_h_valid_;
        const int cur0 = g.cur_pos;
        std::vector<std::vector<int32_t>> out = {{777}, {778, 779}};
        const auto out0 = out;
        int od = -1, oa = -1;

        g_throw_on_mtp_copy_rows = true;
        const bool threw = throws_as<std::runtime_error>([&] {
            g.forward_wide_batch_mtp(tok.data(), sl.data(), pos.data(), budget.data(), 3, out, &od, &oa);
        });
        g_throw_on_mtp_copy_rows = false;
        CHECK(threw);

        // out_tokens was never moved into; note_wide_row / publish never ran.
        CHECK(out == out0);
        CHECK(od == 0 && oa == 0);
        if (exact_pos) {
            CHECK(g.wide_slot_len == len0);
            CHECK(g.cur_pos == cur0);
        } else {
            for (int i = 0; i < 3; ++i) CHECK(g.wide_slot_len[static_cast<size_t>(sl[i])] == pos[static_cast<size_t>(i)]);
            CHECK(g.cur_pos == pos[2]);
        }
        for (int i = 0; i < 3; ++i) {
            const int s = sl[static_cast<size_t>(i)];
            CHECK(g.slot_mtp_h_valid_[static_cast<size_t>(s)] == 0);
            CHECK(!g.slot_mtp_h_ready(s, pos[static_cast<size_t>(i)]));
        }
        (void)val0;
        CHECK(!g.mtp_h_valid_ && g_verify == 0 && !g.serial_moe_rows_);

        // After the injected throw clears, the same call commits normally and matches serial replay.
        check_wm_call(g, tok, sl, pos, budget);
    }
}

static void test_parse_wide_mtp_max_batch_values() {
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch(nullptr) == 2);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("") == 2);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("0") == 0);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("1") == 1);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("2") == 2);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("4") == 4);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("12") == 12);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("64") == 64);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("999") == 64);
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("-1") == 2);    // stderr warning
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("abc") == 2);   // stderr warning
    CHECK(Gemma4Graph::parse_wide_mtp_max_batch("4x") == 2);    // stderr warning
}

static void test_wide_mtp_max_batch_dispatch_boundaries() {
    Gemma4Graph g;
    g.wide_slots = 16; g.slot_ctx = 2048; g.mtp_k_ = 4;
    CHECK(g.wide_mtp_max_batch_ == 2);
    enable_wide(g);
    for (int s = 0; s < 12; ++s) for (int j = 0; j < 3; ++j) seed_slot_scored_w(g, s, 1);

    for (int B : {1, 2}) {
        std::vector<int32_t> tok(B), budget(B, 4), pos(B);
        std::vector<int> sl(B);
        for (int i = 0; i < B; ++i) { sl[i] = (i * 5) % 12; pos[i] = g.wide_slot_len[sl[i]]; tok[i] = 10 + i; }
        const int dc = g.mtp_->calls;
        check_wm_call(g, tok, sl, pos, budget);
        CHECK(g.mtp_->calls == dc + 1);
        CHECK(g.mtp_->last_B_arg == B);
    }
    for (int B : {3, 4, 12}) {
        std::vector<int32_t> tok(B), budget(B, 5), pos(B);
        std::vector<int> sl(B);
        for (int i = 0; i < B; ++i) { sl[i] = (i * 7 + 1) % 12; pos[i] = g.wide_slot_len[sl[i]]; tok[i] = 20 + i; }
        g.mtp_->draft_mode = 2;  // drafts would all be accepted if run; fallback must never draft
        const int dc = g.mtp_->calls;
        check_wm_call(g, tok, sl, pos, budget);
        CHECK(g.mtp_->calls == dc);
        CHECK(!g.serial_moe_rows_);
        CHECK(g.pass_log.size() == static_cast<size_t>(B));
        g.mtp_->draft_mode = 0;
    }

    setenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH", "64", 1);
    {
        Gemma4Graph g64;
        g64.wide_slots = 16; g64.slot_ctx = 2048; g64.mtp_k_ = 4;
        CHECK(g64.wide_mtp_max_batch_ == 64);
        enable_wide(g64);
        for (int s = 0; s < 12; ++s) for (int j = 0; j < 2; ++j) seed_slot_scored_w(g64, s, 1);
        std::vector<int32_t> tok(12), pos(12), budget(12, 5);
        std::vector<int> sl(12);
        for (int i = 0; i < 12; ++i) { sl[i] = i; pos[i] = g64.wide_slot_len[i]; tok[i] = 30 + i; }
        const int dc = g64.mtp_->calls;
        check_wm_call(g64, tok, sl, pos, budget);
        CHECK(g64.mtp_->calls == dc + 1 && g64.mtp_->last_B_arg == 12);
    }
    unsetenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH");
}

static void check_serial_mtp_call(Gemma4Graph& g, int32_t tok, int max_new) {
    const int P = g.cur_pos;
    CHECK(g.wide_slot_len[0] == P);
    const uint64_t pre_h = P > 0 ? g.kv[0][static_cast<size_t>(P - 1)] : 99u;
    std::vector<int32_t> out;
    int od = -1, oa = -1;
    g.decode_step_mtp(tok, max_new, out, &od, &oa);
    CHECK(!out.empty() && int(out.size()) <= max_new);
    CHECK(od >= 0 && oa == int(out.size()) - 1);
    uint64_t replay = pre_h;
    int32_t feed = tok;
    for (size_t j = 0; j < out.size(); ++j) {
        replay = mix(replay, feed);
        CHECK(out[j] == nxt(replay));
        CHECK(g.kv[0][static_cast<size_t>(P) + j] == replay);
        feed = out[j];
    }
    CHECK(g.cur_pos == P + int(out.size()) && g.wide_slot_len[0] == g.cur_pos);
    CHECK(!g.serial_moe_rows_ && g_verify == 0);
    CHECK(g.mtp_h_valid_ && g.slot_mtp_h_valid_[0] == 1 && g.slot_mtp_h_ready(0, g.wide_slot_len[0]));
    const uint64_t last_h = g.kv[0][static_cast<size_t>(g.wide_slot_len[0] - 1)];
    CHECK(load_u64(g.mtp_->d_h) == last_h);
    CHECK(load_u64(g.d_wide_mtp_h) == last_h);
}

static void run_slot_list_wm(Gemma4Graph& g, const std::vector<int>& sl, bool restart0, int seed) {
    const size_t B = sl.size();
    std::vector<int32_t> tok(B), pos(B), budget(B);
    for (size_t i = 0; i < B; ++i) {
        pos[i] = restart0 ? 0 : g.wide_slot_len[sl[i]];
        tok[i] = (seed * 13 + static_cast<int>(i) * 7 + sl[i]) % (kVocab - 3);
        budget[i] = 1 + ((seed + static_cast<int>(i)) % 6);
    }
    check_wm_call(g, tok, sl, pos, budget);
}

static void test_wide_mtp_dynamic_slot_churn_and_serial() {
    Gemma4Graph g;
    g.wide_slots = 16; g.slot_ctx = 4096; g.mtp_k_ = 4;
    CHECK(g.wide_mtp_max_batch_ == 2);
    enable_wide(g);

    run_slot_list_wm(g, {0, 1}, false, 1);                 // B=2 at pos 0
    run_slot_list_wm(g, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, false, 2);  // B=12 join -> plain W
    run_slot_list_wm(g, {0, 1}, false, 3);                 // B=2 leave -> drafts
    run_slot_list_wm(g, {2, 0, 11, 5}, true, 4);           // reuse pos=0 on a B=4 subset
    run_slot_list_wm(g, {0, 2}, false, 5);                 // B=2 after restart
    run_slot_list_wm(g, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, false, 6);  // B=12 again
    {
        const int dc = g.mtp_->calls;
        run_slot_list_wm(g, {0}, false, 7);                // B=1 with valid hidden row drafts
        CHECK(g.mtp_->calls == dc + 1 && g.mtp_->last_B_arg == 1);
    }

    // Wide -> serial decode_step_mtp() on slot 0 across accept/reject draft modes.
    for (int mode = 0; mode < 3; ++mode) {
        g.mtp_->draft_mode = mode;
        for (int step = 0; step < 5; ++step) check_serial_mtp_call(g, 40 + mode * 11 + step, 6);
    }
    g.mtp_->draft_mode = 0;
    run_slot_list_wm(g, {0, 3, 5, 7}, false, 8);           // back to wide B=4 fallback after serial
    run_slot_list_wm(g, {0, 2}, false, 9);                 // and wide B=2 drafting

    // Random join/leave/restart/rewind fuzz across the cutoff boundary vs the greedy oracle.
    std::mt19937 rng(20270102);
    const std::vector<int> Bs = {1, 2, 3, 4, 8, 12, 16};
    for (int step = 0; step < 100; ++step) {
        const int B = Bs[rng() % Bs.size()];
        std::vector<int> perm(16);
        for (int i = 0; i < 16; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int> sl(perm.begin(), perm.begin() + B);
        std::vector<int32_t> tok(B), pos(B), budget(B);
        for (int i = 0; i < B; ++i) {
            pos[i] = (rng() % 8 == 0) ? 0 : g.wide_slot_len[sl[i]];
            tok[i] = static_cast<int32_t>((step * 17 + i * 5) % (kVocab - 1));
            budget[i] = 1 + static_cast<int>(rng() % 7);
        }
        if (step % 9 == 4) {
            const int rs = sl[0];
            const int rp = std::max(0, g.wide_slot_len[rs] - 1);
            g.rewind_slot(rs, rp);
            CHECK(g.slot_mtp_h_valid_[rs] == 0);
            for (int i = 0; i < B; ++i) if (sl[i] == rs) pos[i] = rp;
        }
        g.mtp_->draft_mode = static_cast<int>(step % 3);
        check_wm_call(g, tok, sl, pos, budget);
        if (step % 10 == 7) {
            CHECK(g.cur_pos == g.wide_slot_len[0]);
            g.mtp_->draft_mode = 0;
            check_serial_mtp_call(g, 71 + (step % 13), 5);
        }
    }
    g.mtp_->draft_mode = 0;
}

static void test_wide_mtp_fallback_throws_before_delegation() {
    Gemma4Graph g;
    g.wide_slots = 16; g.slot_ctx = 512;
    CHECK(g.wide_mtp_max_batch_ == 2);
    enable_wide(g);
    for (int s : {0, 1, 2}) for (int j = 0; j < 3; ++j) seed_slot_scored_w(g, s, 1);
    g.slot_pic_spans_[2].push_back({0, 5});

    auto check_no_mutation = [&](auto&& fn, bool invalid_arg) {
        const auto len0 = g.wide_slot_len;
        const auto val0 = g.slot_mtp_h_valid_;
        const auto spans0 = g.slot_pic_spans_[2];
        const int hc0 = g.hc.n, dc = g.mtp_->calls, cur0 = g.cur_pos;
        g.pass_log.clear();
        g.vmm_log.clear();
        std::vector<std::vector<int32_t>> out = {{99, 98}};
        const auto out0 = out;
        int od = -1, oa = -1;
        bool threw = false;
        try { fn(out, od, oa); } catch (const std::invalid_argument&) { threw = invalid_arg; } catch (const std::logic_error&) { threw = !invalid_arg; } catch (...) {}
        CHECK(threw);
        CHECK(od == 0 && oa == 0 && out == out0);
        CHECK(g.wide_slot_len == len0 && g.slot_mtp_h_valid_ == val0 && g.slot_pic_spans_[2] == spans0);
        CHECK(g.hc.n == hc0 && g.mtp_->calls == dc && g.cur_pos == cur0 && !g.serial_moe_rows_);
        CHECK(g.pass_log.empty() && g.vmm_log.empty());
    };

    int32_t t[3] = {7, 8, 9}, s[3] = {0, 1, 2}, p[3] = {3, 3, 3}, b[3] = {4, 4, 4};
    check_no_mutation([&](std::vector<std::vector<int32_t>>& o, int& d, int& a) {
        g.samp = true;
        try { g.forward_wide_batch_mtp(t, s, p, b, 3, o, &d, &a); } catch (...) { g.samp = false; throw; }
        g.samp = false;
    }, true);
    CHECK(!g.samp);

    check_no_mutation([&](std::vector<std::vector<int32_t>>& o, int& d, int& a) {
        g.json = true;
        try { g.forward_wide_batch_mtp(t, s, p, b, 3, o, &d, &a); } catch (...) { g.json = false; throw; }
        g.json = false;
    }, true);
    CHECK(!g.json);

    {
        int32_t b0[3] = {4, 0, 4};
        check_no_mutation([&](std::vector<std::vector<int32_t>>& o, int& d, int& a) {
            g.forward_wide_batch_mtp(t, s, p, b0, 3, o, &d, &a);
        }, true);
        int32_t bn[3] = {4, 4, -2};
        check_no_mutation([&](std::vector<std::vector<int32_t>>& o, int& d, int& a) {
            g.forward_wide_batch_mtp(t, s, p, bn, 3, o, &d, &a);
        }, true);
    }

    // Image slot at pos > 0 throws before fallback even when other rows are valid.
    {
        int32_t si[3] = {0, 2, 1}, pi[3] = {3, 3, 3};
        check_no_mutation([&](std::vector<std::vector<int32_t>>& o, int& d, int& a) {
            g.forward_wide_batch_mtp(t, si, pi, b, 3, o, &d, &a);
        }, true);
    }

    // B > max_batch with cutoff disabled (0) fails supports_wide_mtp() up front.
    {
        const int saved = g.wide_mtp_max_batch_;
        g.wide_mtp_max_batch_ = 0;
        CHECK(!g.supports_wide_mtp());
        check_no_mutation([&](std::vector<std::vector<int32_t>>& o, int& d, int& a) {
            g.forward_wide_batch_mtp(t, s, p, b, 3, o, &d, &a);
        }, false);
        g.wide_mtp_max_batch_ = saved;
    }

    // At pos == 0 an image-holding slot restarts cleanly through the plain-W fallback (B=3 > 2).
    check_wm_call(g, {7, 8, 9}, {0, 2, 1}, {0, 0, 0}, {4, 4, 4});
    CHECK(g.slot_pic_spans_[2].empty() && g.wide_slot_len[2] == 1 && g.slot_mtp_h_ready(2, 1));
}

}  // namespace

int run_all_tests() {
    test_supports_and_init_gating();
    test_transactional_init_oom_and_rollback();
    test_lifecycle_validity();
    test_wm_serial_parity_mixed_and_reject();
    test_wm_b64_saturation();
    test_wm_swa_ring_wrap_highwater();
    test_wm_image_refusal_and_pos0_restart();
    test_exception_validity_non_leak_and_dma_guard();
    test_p11_hd128_refusal_zero_leaks();
    test_p12_wide_host_owner_retain_and_recreate();
    test_p25_late_copy_throw_atomic_commit();
    test_parse_wide_mtp_max_batch_values();
    test_wide_mtp_max_batch_dispatch_boundaries();
    test_wide_mtp_dynamic_slot_churn_and_serial();
    test_wide_mtp_fallback_throws_before_delegation();
    CHECK(g_checks > 20000);
    std::printf("CPU_WIDE_MTP_HARNESS_PASS checks=%ld\n", g_checks);
    return 0;
}

}  // namespace b70

int main() { return b70::run_all_tests(); }
'''


def compose_cpp() -> str:
    g4 = G4_PATH.read_text()
    mtp = MTP_PATH.read_text()
    guard_cls = "template <class T>\n" + extract_class_or_struct(mtp, "class WideHostDmaGuard").replace("sycl::queue&", "Queue&")
    alloc_mark = extract_class_or_struct(mtp, "struct Gemma4WideAllocMark")
    serial_idx = g4.rindex("    void decode_step_mtp(")
    serial_mtp = extract_method(g4[serial_idx:], "void decode_step_mtp(", indent="    ")
    methods = "\n\n".join(extract_method(g4, head) for head in GRAPH_METHODS) + "\n\n" + serial_mtp
    mtp_ws = extract_method(mtp, "size_t wide_scratch_bytes(int max_b) const noexcept")
    return (CPP_PRE.replace("__GUARD_CLS__", guard_cls)
                   .replace("__ALLOC_MARK__", alloc_mark)
                   .replace("__MTP_WS__", mtp_ws)
                   .replace("__EXTRACTED_METHODS__", methods)
            + CPP_POST)


# ---- ARC_WIDE_SPLITK / ARC_WIDE_SPLITK_LOSSLESS dispatch and B70_PREFILL_LAYER_SLICE, run on the real source text ----

def between(text: str, start: str, end: str) -> str:
    """The text from `start` up to (not including) the first `end` after it. `start` must be unique."""
    assert text.count(start) == 1, f"{text.count(start)} matches for {start!r}"
    i = text.index(start)
    return text[i : text.index(end, i)]


def recording_stub(header: str, name: str, kernel: str) -> str:
    """The real signature of a split-K entry point with a body that records the call, so the graphs' calls are type-checked."""
    i = header.index(f"bool {name}(")
    sig = header[i : header.index("{", i)].strip()
    template = "template <bool Q8_KV>\n" if name == "try_launch_wide_splitk_gqa" else ""
    return (f"{template}inline {sig} {{\n    (void)q; (void)emit;\n"
            f"    return note({kernel}, ws, Q, out, M, pos_arr, rows_per_slot, n_heads, n_kv_heads, head_dim, scale, swa_window);\n}}\n")


SPLITK_DISPATCH_CPP = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define B70_HAS_WIDE_SPLITK_GQA 1
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)
namespace sycl { struct half { uint16_t v; }; struct event {}; struct queue {}; }
namespace b70 {
__ENV_FLAG__
sycl::event prof_emit(sycl::event e) { return e; }
enum class QualityMode { Lossless = 0, Balanced = 1, Speed = 2 };
enum Kernel { kNone, kFast16, kFastQ8, kLossless, kOld16, kOldQ8, kRing, kWm };
struct Seen { int launches = 0; Kernel tried = kNone, ran = kNone; const float *Q = nullptr, *out = nullptr; int M = 0, rows = 0, h = 0, kv = 0, hd = 0, swa = 0;
              float scale = 0; const int32_t* pos = nullptr; const size_t* tracked = nullptr; size_t lim = 0; } seen;
bool accept = true;
void ran(Kernel k) { ++seen.launches; seen.ran = k; }
namespace wide_splitk_gqa {
using ProfEmitFn = sycl::event (*)(sycl::event);
struct WideSplitKWorkspace { const size_t* t = nullptr; size_t lim = 0;
    void bind_vram_tracker(size_t* total, size_t l) noexcept { t = total; lim = l; }
    bool reserve_lossless_min(sycl::queue&, int, int) noexcept { return true; } };
inline bool note(Kernel k, WideSplitKWorkspace& ws, const float* Q, float* out, int M, const int32_t* pos, int rows, int h, int kv, int hd,
                 float scale, int swa) {
    seen.tried = k; seen.Q = Q; seen.out = out; seen.M = M; seen.pos = pos; seen.rows = rows; seen.h = h; seen.kv = kv; seen.hd = hd;
    seen.scale = scale; seen.swa = swa; seen.tracked = ws.t; seen.lim = ws.lim;
    if (accept) ran(k);
    return accept;
}
__STUBS__
}
template <bool Q8> void launch_gqa_attn_wide_impl(sycl::queue&, const float*, const sycl::half*, const sycl::half*, const int8_t*, const sycl::half*,
    const int8_t*, const sycl::half*, float*, int, const int32_t*, const int32_t*, int, int, int, int, float, int) { ran(Q8 ? kOldQ8 : kOld16); }
struct Dev { size_t total_vram_bytes = 0; size_t vram_limit() const { return 1000; } };
struct Kv { sycl::half k16[1], v16[1], ks[1], vs[1]; int8_t k8[1], v8[1];
    sycl::half *k_f16 = k16, *v_f16 = v16, *k_sc = ks, *v_sc = vs; int8_t *k_q8 = k8, *v_q8 = v8; };
struct Rank { wide_splitk_gqa::WideSplitKWorkspace wide_splitk_ws; int wide_splitk_lossless_state = 0;
    struct Ly { int n_heads = 16, n_kv_heads = 8, head_dim = 256; }; std::vector<Ly> layers{Ly{}};
    float q_[1], a_[1]; int32_t s_[1], p_[1];
    float *d_q = q_, *d_attn = a_; int32_t *d_slots = s_, *d_pos = p_; };

struct Gemma {
__GEMMA_FLAGS__
    std::vector<Dev> devs{1};
    QualityMode quality_mode = QualityMode::Lossless;
    bool q8_kv = false, serial_moe_rows_ = false;
    int32_t* d_wide_mtp_p = nullptr;
    int slot_ctx = 4096;
    size_t vmm_physical_bytes() const { return 300; }
    void attention(Rank& rk, int r, const Kv& kv_src, bool swa_ring, int M, const int32_t* pos_arr) {
        sycl::queue q;
        struct { int n_kv_heads = 8, head_dim = 256; } lw;
        const int n_heads = 16, swa_win = 1024;
        if (serial_moe_rows_ && d_wide_mtp_p) {
            ran(kWm);
        } else
__GEMMA_BLOCK__
        if (swa_ring) { ran(kRing);
__GEMMA_OLD__
    }
};
struct Dense {
__DENSE_FLAGS__
    std::vector<Dev> devs{1};
    QualityMode quality_mode_ = QualityMode::Lossless;
    bool q8_kv = false;
    int slot_ctx = 4096;
    void attention(Rank& rk, int r, const Kv& lw, int M, const int32_t* pos_arr) {
        sycl::queue q;
        struct { int head_dim = 128; } cfg;
        const int h_local = 32, kv_local = 8;
        const float attn_scale = 0.125f;
        if (!q8_kv) {
__DENSE_F16__
        } else {
__DENSE_Q8__
        }
    }
};
}
int main() {
    using namespace b70;
    const bool on = std::getenv("WANT_ON"), lossless_on = std::getenv("WANT_LOSSLESS");
    const int32_t pos[2] = {700, 90};
    int32_t p1[1] = {};
    for (bool q8 : {false, true}) for (auto mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) for (bool take : {true, false}) {
        accept = take;
        const bool ll = mode == QualityMode::Lossless;
        const Kernel fresh = !on || (ll && (q8 || !lossless_on)) ? kNone : ll ? kLossless : q8 ? kFastQ8 : kFast16;
        const Kernel old = q8 ? kOldQ8 : kOld16;
        for (bool ring : {false, true}) for (bool wm : {false, true}) {
            Gemma g; Rank rk; Kv kv; seen = {};
            g.q8_kv = q8; g.quality_mode = mode; g.serial_moe_rows_ = wm; g.d_wide_mtp_p = p1;
            g.attention(rk, 0, kv, ring, 2, pos);
            const Kernel want = wm || ring ? kNone : fresh;
            CHECK(seen.launches == 1 && seen.tried == want);
            CHECK(seen.ran == (wm ? kWm : ring ? kRing : want != kNone && take ? want : old));
            if (want == kNone) continue;
            CHECK(seen.Q == rk.d_q && seen.out == rk.d_attn && seen.M == 2 && seen.pos == pos && seen.rows == 4096);
            CHECK(seen.h == 16 && seen.kv == 8 && seen.hd == 256 && seen.scale == 1.0f && seen.swa == 1024);
            CHECK(seen.tracked == &g.devs[0].total_vram_bytes && seen.lim == 700);   // limit less the VMM pool's pages
        }
        Dense d; Rank rk; Kv kv; seen = {};
        d.q8_kv = q8; d.quality_mode_ = mode;
        d.attention(rk, 0, kv, 2, pos);
        CHECK(seen.launches == 1 && seen.tried == fresh && seen.ran == (fresh != kNone && take ? fresh : old));
        if (fresh == kNone) continue;
        CHECK(seen.Q == rk.d_q && seen.out == rk.d_attn && seen.M == 2 && seen.pos == pos && seen.rows == 4096);
        CHECK(seen.h == 32 && seen.kv == 8 && seen.hd == 128 && seen.scale == 0.125f && seen.swa == 0);
        CHECK(seen.tracked == &d.devs[0].total_vram_bytes && seen.lim == 1000);
    }
    std::puts("SPLITK_DISPATCH_PASS");
}
"""

LAYER_SLICE_CPP = r"""
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)
static bool g_verify = false, g_free_fails = false;
namespace sycl { void free(void* p, int) { if (g_free_fails) throw std::runtime_error("free"); std::free(p); } }
namespace b70 {
inline bool verify_mode_on() { return g_verify; }
__FITS__
struct Queue { bool in_order = true, fails = false; int copies = 0; bool is_in_order() const { return in_order; }
    void wait() {}
    void wait_and_throw() { if (fails) throw std::runtime_error("queue"); }
    void memcpy(void* d, const void* s, size_t n) { ++copies; std::memcpy(d, s, n); } };
struct Dev { Queue q; int ctx = 0; size_t total_vram_bytes = 1000, lim = size_t(1) << 30; std::vector<void*> allocs; bool oom = false;
    size_t vram_limit() const { return lim; }
    template <class T> T* alloc_dev(size_t n) { if (oom) throw std::runtime_error("oom"); void* p = std::malloc(n * sizeof(T)); allocs.push_back(p);
        total_vram_bytes += n * sizeof(T); return static_cast<T*>(p); }
    ~Dev() { for (void* p : allocs) std::free(p); } };
constexpr int TP_MAX_RANKS = 2;
namespace gemma4_vision {
size_t seen_vram = 0, seen_allocs = 0;
struct Encoder {   // needs `floats` of card memory, as the real one does for its weights
    static inline size_t floats = 64;
    Encoder() = default;
    Encoder(const std::string& path, Dev& d, int) {
        seen_vram = d.total_vram_bytes; seen_allocs = d.allocs.size();
        if (!vram_alloc_fits(d.lim, d.total_vram_bytes, floats * sizeof(float))) throw std::runtime_error("no room");
        d.template alloc_dev<float>(floats);
        if (path == "bad") throw std::runtime_error("bad mmproj");
    }
    int max_picture_rows() const { return 8; }
};
}
struct Graph {
    static constexpr int MAX_PREFILL_CHUNK = 256, picture_id0 = 1 << 20;
    struct { int n_embd = 2816, n_layers = 30, head_dim_swa = 256, swa_window = 1024, vocab_size = 1000; } cfg;
    std::vector<Dev> devs{1};
    Dev& dev = devs[0];
    int tp = 1, wide_slots = 1, slot_ctx = 4096; bool has_ple = false; size_t vmm = 0;
    struct { bool active = false; } swa_ring_;
    std::unique_ptr<gemma4_vision::Encoder> vision_;
    size_t picture_host_cap_ = 0;
    std::array<float*, TP_MAX_RANKS> picture_hidden_{};
    size_t vmm_physical_bytes() const { return vmm; }
    bool all_queues_in_order() const { return dev.q.is_in_order(); }
__ATTACH__
__MEMBERS__
__METHODS__
    // The trunk's slicing code around toy layers: where the boundaries fall, and that the stash gives d_x back bit for bit.
    // It says nothing about the real layers' scratch buffers; only a GPU run of N = 2 against N = 0 covers those.
    template <bool Image = false>
    std::vector<int> trunk(std::vector<float>& x, int M, int layer_limit, bool wide, bool want_throw = false) {
        struct { float* d_x; } rk{x.data()};
        auto& q = dev.q;
        const bool tp1 = tp == 1;
        const size_t tile_elems = static_cast<size_t>(M) * cfg.n_embd;
        bool attn_norm_ready = false;
        std::vector<int> ends;
        auto phase = [&](const char* label) { CHECK(std::string(label) == "layer_slice"); };
__PREDICATE__
        for (int l = 0; l < layer_limit; ++l) {
            std::vector<float> scratch(x);
            for (size_t i = 0; i < tile_elems; ++i) x[i] = x[i] * 1.0009765f + scratch[(i + 7) % tile_elems] * 0.3f + float(l);
            if (slice_ends(l)) { ends.push_back(l); attn_norm_ready = want_throw; }
__BOUNDARY__
        }
        return ends;
    }
};
}
int main() {
    using b70::Graph;
    auto env = [](const char* v) { v ? setenv("B70_PREFILL_LAYER_SLICE", v, 1) : unsetenv("B70_PREFILL_LAYER_SLICE"); };
    for (const char* bad : {"-1", "abc", "2x", "2 ", "2.5", "99999999999999999999", "2147483648", "0x2",
                            " 2", "\t2", "+2", "+", " ", "-0"}) { env(bad); CHECK(Graph{}.prefill_layer_slice_ == 0); }
    for (const char* off : {(const char*)nullptr, "", "0"}) {
        env(off); Graph g; g.init_prefill_layer_slice();
        CHECK(g.prefill_layer_slice_ == 0 && !g.d_slice_x_ && g.dev.allocs.empty() && g.dev.total_vram_bytes == 1000);
    }
    env("2147483647"); CHECK(Graph{}.prefill_layer_slice_ == 2147483647);
    env("007"); CHECK(Graph{}.prefill_layer_slice_ == 7);
    CHECK(Graph::slice_stash_bytes(2816) == size_t(2816) * 1024 && Graph::slice_stash_bytes(12288) == size_t(12) << 20);
    CHECK(!Graph::slice_stash_bytes(12289) && !Graph::slice_stash_bytes(2147483647) && !Graph::slice_stash_bytes(0) && !Graph::slice_stash_bytes(-1));
    env("2");
    const size_t stash = Graph::slice_stash_bytes(2816);
    auto stays_off = [](auto&& change) { Graph g; change(g); g.init_prefill_layer_slice();
        CHECK(!g.d_slice_x_ && g.dev.allocs.empty() && g.dev.total_vram_bytes == 1000); };
    stays_off([](Graph& g) { g.tp = 2; });
    stays_off([](Graph& g) { g.has_ple = true; });
    stays_off([](Graph& g) { g.vision_ = std::make_unique<b70::gemma4_vision::Encoder>(); });
    stays_off([](Graph& g) { g.dev.q.in_order = false; });
    stays_off([](Graph& g) { g.cfg.n_layers = 2; });
    stays_off([](Graph& g) { g.cfg.n_embd = 12289; });
    stays_off([](Graph& g) { g.dev.oom = true; });
    stays_off([&](Graph& g) { g.dev.lim = 1000 + stash - 1; });
    stays_off([&](Graph& g) { g.dev.lim = 1000 + stash; g.vmm = 1; });        // the VMM pool's pages count
    stays_off([&](Graph& g) { g.dev.lim = 10; g.vmm = 20; });
    {
        Graph g; g.dev.lim = 1000 + stash + 5; g.vmm = 5; g.init_prefill_layer_slice();
        CHECK(g.d_slice_x_ && g.dev.total_vram_bytes == 1000 + stash && g.dev.allocs.size() == 1);
        (void)g.dev.alloc_dev<float>(1);
        g.release_prefill_layer_slice("test"); g.release_prefill_layer_slice("test");
        CHECK(!g.d_slice_x_ && g.dev.total_vram_bytes == 1004 && g.dev.allocs.size() == 1);
    }
    {
        Graph g; g.init_prefill_layer_slice(); g_free_fails = true; g.release_prefill_layer_slice("test"); g_free_fails = false;
        CHECK(!g.d_slice_x_ && g.dev.allocs.size() == 1 && g.dev.total_vram_bytes == 1000 + stash);   // still owned by dev
    }
    // attach_vision() gives the stash back before the encoder allocates and before its rollback snapshot.
    for (const char* path : {"good", "bad"}) {
        const size_t rows_bytes = size_t(8) * 2816 * sizeof(float), enc = b70::gemma4_vision::Encoder::floats * sizeof(float);
        Graph g; (void)g.dev.alloc_dev<float>(1); g.init_prefill_layer_slice(); (void)g.dev.alloc_dev<float>(1);
        g.dev.lim = 1008 + stash;   // the encoder and its rows only fit in the stash's room
        CHECK(g.d_slice_x_ && g.dev.total_vram_bytes == 1008 + stash && enc + rows_bytes <= stash);
        bool threw = false;
        try { g.attach_vision(path); } catch (const std::runtime_error&) { threw = true; }
        const bool good = std::string(path) == "good";
        CHECK(b70::gemma4_vision::seen_vram == 1008 && b70::gemma4_vision::seen_allocs == 2);
        CHECK(!g.d_slice_x_ && threw == !good && bool(g.vision_) == good);
        CHECK(g.dev.total_vram_bytes == 1008 + (good ? enc + rows_bytes : 0) && g.dev.allocs.size() == (good ? 4u : 2u));
    }
    {
        Graph g; g.init_prefill_layer_slice(); g.dev.q.fails = true;   // a failed wait frees nothing
        bool threw = false;
        try { g.attach_vision("good"); } catch (const std::runtime_error&) { threw = true; }
        CHECK(threw && g.d_slice_x_ && g.dev.allocs.size() == 1 && !g.vision_);
        g.dev.q.fails = false; g.swa_ring_.active = true; threw = false;   // a refused attach keeps slicing on
        try { g.attach_vision("good"); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw && g.d_slice_x_);
    }
    for (int limit : {30, 29, 5}) for (const char* n : {"1", "2", "4", "7", "29"}) for (int M : {2, 255, 256}) {
        env("0"); Graph a; a.cfg.n_embd = 32; a.init_prefill_layer_slice();
        env(n);   Graph b; b.cfg.n_embd = 32; b.init_prefill_layer_slice();
        CHECK(!a.d_slice_x_ && b.d_slice_x_);
        std::vector<float> xa(size_t(M) * 32), xb;
        for (size_t i = 0; i < xa.size(); ++i) xa[i] = float(i % 97) * 0.37f - 11.0f;
        xb = xa;
        CHECK(a.trunk(xa, M, limit, false).empty() && a.dev.q.copies == 0);
        std::vector<int> want;
        for (int l = std::atoi(n) - 1; l < limit - 1; l += std::atoi(n)) want.push_back(l);
        CHECK(b.trunk(xb, M, limit, false) == want && b.dev.q.copies == 2 * int(want.size()));
        CHECK(std::memcmp(xa.data(), xb.data(), xa.size() * sizeof(float)) == 0);
    }
    {
        env("2"); Graph g; g.cfg.n_embd = 32; g.init_prefill_layer_slice();
        std::vector<float> x(size_t(256) * 32, 1.0f);
        CHECK(g.trunk(x, 1, 30, false).empty() && g.trunk(x, 8, 30, true).empty() && g.trunk<true>(x, 8, 30, false).empty());
        g_verify = true; CHECK(g.trunk(x, 5, 30, false).empty()); g_verify = false;
        CHECK(g.dev.q.copies == 0);
        bool threw = false;
        try { g.trunk(x, 8, 30, false, true); } catch (const std::logic_error&) { threw = true; }
        CHECK(threw && g.dev.q.copies == 0);
    }
    std::puts("LAYER_SLICE_PASS");
}
"""


class WideMtpCpuContracts(unittest.TestCase):
    def compile_and_run(self, cpp: str, env: dict[str, str]) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory(prefix="g4_flags_cpu_") as td:
            src, exe = Path(td) / "t.cpp", Path(td) / "t"
            src.write_text(cpp)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter",
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all", str(src), "-o", str(exe)],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            self.assertEqual(comp.returncode, 0, comp.stderr[-6000:])
            base = {k: v for k, v in os.environ.items() if not k.startswith(("ARC_", "B70_", "WANT_"))}
            return subprocess.run([str(exe)], env=base | env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)

    def test_wide_splitk_flags_pick_the_kernel(self) -> None:
        g4, dense = G4_PATH.read_text(), (MODELS / "dense_graph.hpp").read_text()
        header = (KERNELS / "attention/xe2_wide_splitk_gqa.hpp").read_text()
        # WM keeps its own branch ahead of the split-K block.
        wm = g4.index("if (serial_moe_rows_ && d_wide_mtp_p) {")
        self.assertLess(wm, g4.index("#ifdef B70_HAS_WIDE_SPLITK_GQA", wm))
        flags = lambda text: "\n".join(re.findall(r"^    const bool wide_splitk_\w*enabled_ = env_flag\([^;]*;", text, re.M))
        for text in (g4, dense):
            self.assertEqual(flags(text).count("env_flag("), 2)
            self.assertIn('env_flag("ARC_WIDE_SPLITK", true)', flags(text))
            self.assertIn('env_flag("ARC_WIDE_SPLITK_LOSSLESS", true)', flags(text))   # default-on (Wave 6B)
        g4_block = g4[g4.index("#ifdef B70_HAS_WIDE_SPLITK_GQA", wm) : g4.index("if (swa_ring) {", g4.index("#ifdef B70_HAS_WIDE_SPLITK_GQA", wm))]
        old = g4.index("} else if (!q8_kv) {", g4.index("if (swa_ring) {", wm))
        g4_old = g4[old : g4.index("launch_gqa_attn_wide_impl<true>", old)]
        g4_old += g4[old + len(g4_old) : g4.index("}", old + len(g4_old)) + 1]
        attn = 'prof.next("attention");\n'
        d16 = dense.index(attn, dense.index("launch_kv_write_wide_f16(")) + len(attn)
        d8 = dense.index(attn, dense.index("launch_kv_write_wide_q8(")) + len(attn)
        statement_end = lambda i, call: dense.index(";", dense.index(call, i)) + 1
        env_flag = extract_method((RUNTIME / "platform.hpp").read_text(), "inline bool env_flag(", indent="")
        cpp = SPLITK_DISPATCH_CPP
        for key, value in {
            "__ENV_FLAG__": env_flag.replace(" = false)", ")"),
            "__STUBS__": "template <bool Q8_KV> inline constexpr Kernel kFast = Q8_KV ? kFastQ8 : kFast16;\n"
                         + recording_stub(header, "try_launch_wide_splitk_gqa", "kFast<Q8_KV>")
                         + recording_stub(header, "try_launch_wide_splitk_gqa_lossless", "kLossless"),
            "__GEMMA_FLAGS__": flags(g4), "__GEMMA_BLOCK__": g4_block, "__GEMMA_OLD__": g4_old,
            "__DENSE_FLAGS__": flags(dense),
            "__DENSE_F16__": dense[d16 : statement_end(d16, "launch_gqa_attn_wide_impl<false>(")],
            "__DENSE_Q8__": dense[d8 : statement_end(d8, "launch_gqa_attn_wide_impl<true>(")],
        }.items():
            cpp = cpp.replace(key, value)
        for master in (None, "1", "0"):
            for lossless in (None, "1", "0"):
                env = {k: v for k, v in (("ARC_WIDE_SPLITK", master), ("ARC_WIDE_SPLITK_LOSSLESS", lossless)) if v is not None}
                # Unset: both master switch and Lossless are on (Wave 6B). ARC_WIDE_SPLITK=0 overrides ARC_WIDE_SPLITK_LOSSLESS=1.
                want = {"WANT_ON": "1"} if master != "0" else {}
                if master != "0" and lossless != "0":
                    want["WANT_LOSSLESS"] = "1"
                with self.subTest(**env):
                    run = self.compile_and_run(cpp, env | want)
                    self.assertEqual((run.returncode, run.stdout.strip()), (0, "SPLITK_DISPATCH_PASS"), run.stderr[-3000:])

    def test_prefill_layer_slice(self) -> None:
        g4 = G4_PATH.read_text()
        cpp = LAYER_SLICE_CPP
        boundary = g4.index("                    if (slice_ends(l)) {")
        for key, value in {
            "__FITS__": extract_method((RUNTIME / "device.hpp").read_text(), "inline bool vram_alloc_fits(", indent=""),
            "__MEMBERS__": between(g4, "    const int prefill_layer_slice_ =", "\n\n"),
            "__ATTACH__": extract_method(g4, "void attach_vision(const std::string& mmproj)"),
            "__METHODS__": between(g4, "    static int parse_prefill_layer_slice(", "    bool supports_vision() const override"),
            "__PREDICATE__": between(g4, "            const int slice_layers =", "            auto layer_tile"),
            "__BOUNDARY__": g4[boundary : g4.index("{", boundary)] + brace_block(g4, g4.index("{", boundary)),
        }.items():
            cpp = cpp.replace(key, value)
        run = self.compile_and_run(cpp, {})
        self.assertEqual((run.returncode, run.stdout.strip()), (0, "LAYER_SLICE_PASS"), run.stderr[-3000:])
        self.assertEqual(run.stderr.count("WARN: invalid B70_PREFILL_LAYER_SLICE"), 14, run.stderr)
        # The startup line names the layers per slice, and a shorter last slice.
        self.assertIn("B70_PREFILL_LAYER_SLICE=2: text prefill in 15 slices of 2 layers (stash ", run.stderr)
        self.assertIn("B70_PREFILL_LAYER_SLICE=7: text prefill in 5 slices of 7 layers, the last one of 2 (stash ", run.stderr)
        # Wiring the harness does not run: one call each, and the fused PLE tail stops at a slice boundary.
        self.assertEqual(g4.count("        init_prefill_layer_slice();\n"), 1)
        self.assertEqual(g4.count('release_prefill_layer_slice("an image encoder is being attached");'), 1)
        self.assertIn("!rk.layers[l + 1].attn_skip && !slice_ends(l);", g4)

    def test_source_contracts(self) -> None:
        g4, mtp = G4_PATH.read_text(), MTP_PATH.read_text()
        cpp = compose_cpp()
        for head in GRAPH_METHODS:
            self.assertIn(norm_ws(extract_method(g4, head).split("{")[0].strip()).split("(")[0].split()[-1], cpp)

        wm = extract_method(g4, "void forward_wide_batch_mtp(")
        self.assertIn("WideHostDmaGuard target_guard(q, h_wide_mtp_target_, dev.quarantine_ctx_id);", wm)
        self.assertIn("target_guard.done();", wm)
        self.assertIn("copy_slot_mtp_h(d_norm, slot_of.data(), last_row.data(), B);", wm)
        self.assertIn("publish_slot_mtp_h(slot_of.data(), B);", wm)
        self.assertLess(wm.index("target_guard.done();"), wm.index("publish_slot_mtp_h("))

        # Round-3 P1-2 / P2-5 / P1-1 source contracts.
        self.assertIn("if (!*h) *h = std::make_shared<WideRowInts>();", wm)
        self.assertIn("const std::shared_ptr<WideRowInts> tok_ref = h_wide_mtp_tok_, slot_ref = h_wide_mtp_slot_, pos_ref = h_wide_mtp_pos_;",
                      wm)
        self.assertIn("std::vector<std::vector<int32_t>> staged_out", wm)
        self.assertLess(wm.index("copy_slot_mtp_h(d_norm, slot_of.data(), last_row.data(), B);"),
                        wm.rindex("out_tokens = std::move(staged_out);"))
        self.assertLess(wm.rindex("out_tokens = std::move(staged_out);"),
                        wm.index("publish_slot_mtp_h(slot_of.data(), B);"))
        self.assertLess(wm.rindex("out_tokens = std::move(staged_out);"),
                        wm.index("cur_pos = wide_slot_len[0];"))

        init_w = extract_method(g4, "void init_wide_mtp()")
        self.assertIn("lw.head_dim == 256 || lw.head_dim == 512", init_w)
        self.assertIn("lw.is_swa && cfg.swa_window < 2", init_w)
        self.assertIn("fd_conflict", init_w)
        self.assertIn("h_wide_mtp_tok_ = std::make_shared<WideRowInts>();", init_w)
        self.assertIn("h_wide_mtp_ple_ = std::make_shared<std::vector<float>>", init_w)
        init_dw = extract_method(mtp, "bool init_wide(DeviceContext& dev, int max_b, int slot_ctx, std::string* why = nullptr)")
        self.assertIn("lw.head_dim != 256 && lw.head_dim != 512", init_dw)
        self.assertIn("lw.is_swa && swa_window < 2", init_dw)
        self.assertIn("unsupported drafter FlashDecode geometry for wide split-K parity", init_dw)
        self.assertLess(init_dw.index("lw.head_dim != 256 && lw.head_dim != 512"),
                        init_dw.index("dev.alloc_dev"))
        self.assertLess(init_dw.index("lw.is_swa && swa_window < 2"),
                        init_dw.index("dev.alloc_dev"))
        self.assertLess(init_dw.index("unsupported drafter FlashDecode geometry for wide split-K parity"),
                        init_dw.index("dev.alloc_dev"))
        self.assertIn("detail::gqa_splitk_row_splits(row_len(b), n_heads, HD) <= 0", mtp)
        self.assertIn("if (serial_moe_rows_) r_step = ::b70::kVerifyChunkMax;", g4)
        self.assertIn("if (copy_h) publish_slot_mtp_h(dst_slots, n_dst);", g4)

        self.assertIn("wide_scratch_bytes(wide_slots)", init_w)
        self.assertIn("mark.rollback();", init_w)
        self.assertIn("mtp_->reset_wide();", init_w)

        serial_idx = g4.rindex("    void decode_step_mtp(")
        serial = extract_method(g4[serial_idx:], "void decode_step_mtp(", indent="    ")
        self.assertIn("mtp_h_valid_ = false;", serial)
        self.assertIn("drop_slot_mtp_h(0);", serial)
        self.assertLess(serial.index("drop_slot_mtp_h(0);"), serial.index("mtp_->draft("))

        self.assertIn("splitk_wrapped_ring", mtp)
        self.assertIn("prepare_host_owner", mtp)

        # Reset harness also seeds and asserts slot_mtp_h_valid_ cleared (P1 reset-test gap).
        t242 = (TESTS / "test_gemma4_w23e_e4b_swa_ring_242.cpp").read_text()
        self.assertIn("slot_mtp_h_valid_zero", t242)

        # Adaptive wide-MTP cutoff contracts.
        self.assertIn("std::strtol", extract_method(g4, "static int parse_wide_mtp_max_batch(const char* env)"))
        self.assertNotIn("env_int(", extract_method(g4, "static int parse_wide_mtp_max_batch(const char* env)"))
        self.assertIn('parse_wide_mtp_max_batch(std::getenv("B70_GEMMA4_WIDE_MTP_MAX_BATCH"))', g4)
        self.assertIn("max_batch=%d", init_w)
        self.assertIn("wide_mtp_enabled_ && wide_mtp_max_batch_ > 0", init_w)
        self.assertIn("wide_mtp_max_batch_ > 0", extract_method(g4, "bool supports_wide_mtp() const override"))
        fb = "if (B > wide_mtp_max_batch_ && quality_mode != QualityMode::Lossless) {"
        self.assertIn(fb, wm)
        self.assertIn("if (B > wide_mtp_max_batch_ && quality_mode == QualityMode::Lossless) k_cap = 0;", wm)
        self.assertIn("forward_wide_batch_masked(row_tok.data(), row_slot.data(), row_pos.data(), B, nullptr, plain_next.data());", wm)
        # After full validation, before ensure_vmm_kv / draft_wide.
        self.assertLess(wm.index('if (max_new_arr[i] < 1) throw'), wm.index(fb))
        self.assertLess(wm.index('holds an image"'), wm.index(fb))
        self.assertLess(wm.index(fb), wm.index("ensure_vmm_kv(slot_of[i], pos_of[i] + depth[i] + 1)"))
        self.assertLess(wm.index(fb), wm.index("draft_wide("))
        self.assertLess(wm.index("if (out_drafted) *out_drafted = 0;"), wm.index(fb))
        self.assertLess(wm.index("if (out_accepted) *out_accepted = 0;"), wm.index(fb))

        # R6 (c) and (d): context clamp warnings, ring wording scope, host-cache support override.
        dense_path = MODELS / "dense_graph.hpp"
        dense = dense_path.read_text()
        self.assertEqual(g4.count('"[Gemma4] WARN: --ctx %d clamped to model context_length=%d\\n"'), 1)
        self.assertEqual(dense.count('"[Dense] WARN: --ctx %d clamped to model context_length=%d\\n"'), 2)
        for text in (g4, dense):
            self.assertIn("if (ctx_limit > cfg.max_ctx_train)", text)
        self.assertIn("int supports_host_cache() const override", g4)
        self.assertIn("int supports_host_cache() const override", dense)
        self.assertIn("hc.active(hc_wide_slots())", extract_method(g4, "int supports_host_cache() const override"))
        self.assertIn("hc.active(hc_wide_slots())", extract_method(dense, "int supports_host_cache() const override"))
        ss = extract_method(g4, "void set_serve_mode(bool serve) override")
        self.assertIn("(self.kWideSlotApi && self.tp == 1) || self.wide_slots == 1", ss)
        self.assertIn('" (the default; B70_GEMMA4_SWA_KV_RING=0 brings it back)"', ss)

    def test_warn_stderr_and_ring_wording(self) -> None:
        g4 = G4_PATH.read_text()
        parse_fn = extract_method(g4, "static int parse_wide_mtp_max_batch(const char* env)")
        ss_fn = extract_method(g4, "void set_serve_mode(bool serve) override")
        cpp = r'''
#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
struct HostCacheEnvConfig { std::string raw_flag = "auto"; };
struct Ring { bool active = true; };
struct Hc {
    bool serve_mode = true; int inits = 0;
    void init(const char*, int) { ++inits; }
    bool active(int) const { return false; }
};
struct Gemma4Graph {
    static constexpr int MAX_WIDE_BATCH = 64, kDefaultWideMtpMaxBatch = 2;
    bool kWideSlotApi = true;
    int tp = 1, wide_slots = 8;
    Ring swa_ring_;
    Hc hc;
    std::vector<int> hc_term_h_{1};
    bool hc_swa_logged = false, hc_swa_tail = true, exact_prefix_h_enabled_ = true;
    enum class SwaPoisonMode { Off, Nan, Finite } hc_poison_mode = SwaPoisonMode::Off;
    int hc_wide_slots() const { return 1; }
    static HostCacheEnvConfig parse_host_cache_env(int, bool) { return {}; }
    static void sync_hc_checks(Gemma4Graph&) {}
__METHODS__
};
int main() {
    const char* cases[] = {nullptr, "", "0", "1", "2", "4", "12", "64", "999", "-1", "abc", "4x"};
    for (const char* c : cases) std::printf("%d\n", Gemma4Graph::parse_wide_mtp_max_batch(c));
    for (auto cfg : std::vector<std::array<int, 3>>{{1, 1, 0}, {1, 2, 0}, {0, 2, 0},
                                                   {0, 1, 1}, {0, 2, 1}}) {
        Gemma4Graph g;
        g.kWideSlotApi = cfg[0] != 0; g.tp = cfg[1];
        if (cfg[2]) g.wide_slots = 1;
        g.set_serve_mode(true);
    }
    return 0;
}
'''.replace("__METHODS__", parse_fn + "\n" + ss_fn)
        with tempfile.TemporaryDirectory(prefix="g4_warn_cpu_") as td:
            src, exe = Path(td) / "t.cpp", Path(td) / "t"
            src.write_text(cpp)
            comp = subprocess.run(
                ["g++", "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all", str(src), "-o", str(exe)],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            self.assertEqual(comp.returncode, 0, comp.stderr[-4000:])
            env = dict(os.environ, ASAN_OPTIONS="abort_on_error=1:detect_leaks=1",
                       UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1")
            run = subprocess.run([str(exe)], env=env, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr[-4000:])
            self.assertEqual([int(x) for x in run.stdout.split()], [2, 2, 0, 1, 2, 4, 12, 64, 64, 2, 2, 2])
            lines = [ln for ln in run.stderr.splitlines() if ln.strip()]
            warn_lines = [ln for ln in lines if "B70_GEMMA4_WIDE_MTP_MAX_BATCH" in ln]
            self.assertEqual(len(warn_lines), 3, run.stderr)
            for w in warn_lines:
                self.assertIn("WARN", w)
                self.assertIn("default", w)
            ring_lines = [ln for ln in lines if "Host prefix cache disabled" in ln]
            self.assertEqual(len(ring_lines), 5, run.stderr)
            suffix = "(the default; B70_GEMMA4_SWA_KV_RING=0 brings it back)"
            for ln, has in zip(ring_lines, [True, False, False, True, True]):
                self.assertTrue(ln.endswith(suffix) if has else suffix not in ln, ln)

    def test_extracted_cpp_harness_asan_ubsan(self) -> None:
        self.assertTrue(shutil.which("g++"), "g++ required")
        cpp = compose_cpp()
        self.assertGreater(len(cpp), 30000)
        with tempfile.TemporaryDirectory(prefix="g4_wide_mtp_cpu_") as td:
            src = Path(td) / "harness.cpp"
            exe = Path(td) / "harness"
            src.write_text(cpp)
            cmd = [
                "g++", "-std=c++20", "-O2", "-Wall", "-Wextra",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                f"-I{MODELS}", f"-I{RUNTIME}",
                str(src), "-o", str(exe),
            ]
            comp = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
            self.assertEqual(comp.returncode, 0, f"C++ harness failed to compile:\n{comp.stderr[-6000:]}")
            env = dict(os.environ, ASAN_OPTIONS="abort_on_error=1:detect_leaks=1",
                       UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1")
            # Clean env: any B70_GEMMA4_WIDE_MTP override from outer shell must not skew run.
            env.pop("B70_GEMMA4_WIDE_MTP", None)
            env.pop("B70_GEMMA4_WIDE_MTP_MAX_BATCH", None)
            run = subprocess.run([str(exe)], env=env, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, timeout=120)
            sys.stdout.write(run.stdout)
            sys.stderr.write(run.stderr)
            sys.stdout.flush()
            self.assertEqual(run.returncode, 0, f"ASan/UBSan C++ harness failed:\n{run.stderr[-6000:]}")
            m = re.search(r"CPU_WIDE_MTP_HARNESS_PASS checks=(\d+)", run.stdout)
            self.assertIsNotNone(m, run.stdout)
            self.assertGreater(int(m.group(1)), 20000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
