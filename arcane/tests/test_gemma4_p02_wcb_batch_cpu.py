#!/usr/bin/env python3
"""#242 P0-2, CPU only: the prompt chunks of several wide slots in one pass (serve `WCB`, @@CAP wc_batch=1).
test_graph compiles Gemma4Graph's own prefill_slots_batch() against a model of the ring rows; test_serve runs the real serve loop
over a graph double. No oneAPI compiler, card or model file is needed."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
GEMMA4 = ARCANE / "src/models/gemma4_graph.hpp"
RING = ARCANE / "src/models/gemma4_swa_kv_ring.hpp"
BASE = ARCANE / "src/models/model_graph.hpp"
INCLUDES = [f"-I{ARCANE / p}" for p in ("tools", "src", "src/models", "include", "include/runtime", "include/loaders",
                                        "include/kernels/sampling")]


def method(text, head, indent="    "):
    i = text.index(indent + head)
    line_end = text.index("\n", i)
    if text[i:line_end].rstrip().endswith("}"):
        return text[i:line_end + 1]
    return text[i:re.compile(rf"^{indent}}};?\n", re.M).search(text, i).end()]


def build(src, exe, *flags):
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", "-O1", "-DB70_SHARED_HOST_ONLY", "-UNDEBUG", "-pthread", "-Wall",
                    "-Wextra", "-Werror", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", *flags, *INCLUDES,
                    "-x", "c++", "-", "-o", str(exe)], input=src, text=True, check=True, timeout=300)


GRAPH_HEAD = r"""
#define B70_GEMMA4_RING_HOST_ONLY 1
#include "model_graph.hpp"
#include "gemma4_swa_kv_ring.hpp"
#include "other_models_wide_cache_api.hpp"
#include <cassert>
#include <cstdio>
#include <map>
#include <string_view>
using namespace b70;
namespace R = b70::gemma4_ring;
namespace N = b70::gemma4_ring::native;
static void validate_token_ids(const int32_t* t, int n, int vocab) {
    for (int i = 0; i < n; ++i) if (t[i] < 0 || t[i] >= vocab) throw std::out_of_range("token");
}
struct Queue { int waits = 0; void wait_and_throw() { ++waits; } };
struct Entry { std::vector<int32_t> tokens; };
struct Cache {
    const Entry* find_longest_prefix(int, const int32_t*, size_t, bool, bool) { return nullptr; }
};
struct Base {
    virtual ~Base() = default;
    virtual bool supports_slot_prefill() const noexcept = 0;
    virtual bool supports_prefill_slots_batch() const noexcept = 0;
    virtual void prefill_slots_batch(const SlotPrefillItem*, int, int32_t*) = 0;
};
struct Gemma4Graph : Base {
    static constexpr int MAX_WIDE_BATCH = 64, MAX_PREFILL_CHUNK = 256;
    int tp = 1, wide_slots = 12, slot_ctx = 4096, cur_pos = 0;
    N::Config swa_ring_;
    sampler::SamplingParams sampling_;
    std::vector<int32_t> sampling_history{7};
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{}, wide_slot_floor{};
    std::array<std::vector<std::pair<int, int>>, MAX_WIDE_BATCH> slot_pic_spans_{};
    std::array<wide_prefix::SlotState, MAX_WIDE_BATCH> slot_prefix_;
    struct { int vocab_size = 5000, n_embd = 1; float rms_eps = 0; } cfg;
    struct { int invalidated = 0; bool on = false; Cache cache; void invalidate() { ++invalidated; } bool active(int) const { return on; } } hc;
    struct { Queue q; } dev;
    bool mtp_h_valid_ = true, json = false, has_ple = false;
    int64_t ple_n_rows = 0;
    float d_x[MAX_PREFILL_CHUNK] = {}, d_norm[1] = {};
    const float* output_norm = nullptr;
    int prof_decode_ = 0, prof_prefill_ = 0;
    bool json_active() const { return json; }
    int hc_wide_slots() const { return 1; }
    int hc_key() const { return 0; }
    int slot_rows(int slot) const { return wide_slot_len[size_t(slot)]; }
    struct Saved { int slot; std::vector<int32_t> ids; int32_t next; };
    std::vector<Saved> saved;
    bool save_slot_rows(int slot, const std::vector<int32_t>& ids, int32_t next, size_t) { saved.push_back({slot, ids, next}); return true; }
    struct ProfStep { ProfStep(Gemma4Graph* g, int& which, int n) { which = n; (void)g; } };

    // The passes, and the K/V rows they leave: position and token by physical row. -1: poisoned.
    struct Pass { std::vector<int32_t> tok; std::vector<int> slot, pos; };
    std::vector<Pass> passes;
    std::map<std::pair<int, int>, std::pair<int, int32_t>> swa, full;
    bool fail_pass = false, by_row = false;   // by_row: the old, per-row poison (must be caught)
    int lost = 0;
    void run_layers(const int32_t* tokens, const int32_t* slots, const int32_t* pos_arr, int M, bool wide, bool kv_only) {
        assert(wide && !kv_only && !sampling_needed());
        passes.push_back({{tokens, tokens + M}, {slots, slots + M}, {pos_arr, pos_arr + M}});
        for (int m = 0; m < M; ++m) assert(wide_slot_len[size_t(slots[m])] <= pos_arr[m]);
        if (fail_pass) throw std::invalid_argument("kernel launch");
        if (swa_ring_.active) for_each_wide_run(slots, pos_arr, M, [&](int m, int n) { (void)N::translate(swa_ring_, slots[m], pos_arr[m], n); });
        const int cap = swa_ring_.active ? swa_ring_.cap : slot_ctx, W = 1024;
        for (int m = 0; m < M; ++m) {
            d_x[m] = float(pos_arr[m] * 100 + slots[m]);
            full[{slots[m], pos_arr[m]}] = {pos_arr[m], tokens[m]};
            swa[{slots[m], pos_arr[m] % cap}] = {pos_arr[m], tokens[m]};
        }
        auto poison = [&](int m, int n) {
            const R::StaleSpan s = N::stale_span(pos_arr[m], n, W, cap);
            for (int i = 0; i < s.stale; ++i) swa[{slots[m], N::stale_row(i, s.first, cap)}] = {-1, -1};
        };
        if (swa_ring_.poison != R::PoisonOld::Off) {
            if (by_row) for (int m = 0; m < M; ++m) poison(m, 1);
            else        for_each_wide_run(slots, pos_arr, M, poison);
        }
        for (int m = 0; m < M; ++m) {   // what the attention of row m reads
            for (int p = 0; p <= pos_arr[m]; ++p) if (full[{slots[m], p}].first != p) ++lost;
            for (int p = std::max(0, pos_arr[m] + 1 - W); p <= pos_arr[m]; ++p) if (swa[{slots[m], p % cap}].first != p) ++lost;
        }
    }
    bool sampling_needed() const { return ModelGraphBase::sampling_needed(sampling_); }
    void launch_rmsnorm(Queue&, const float* x, const float*, float* out, int rows, int, float) { assert(rows == 1); *out = *x; }
    int32_t score_and_sample_from_d_norm() { assert(!sampling_needed()); dev.q.wait_and_throw(); return int32_t(d_norm[0]); }
"""

GRAPH_MAIN = r"""
};
template <class E, class F> std::string thrown(F f) {
    try { f(); } catch (const E& e) { return e.what(); }
    std::abort();
}
struct Chunk { int slot, pos0, count; bool want; };
static std::vector<int32_t> call(Gemma4Graph& g, const std::vector<Chunk>& cs) {
    std::vector<std::vector<int32_t>> toks;
    std::vector<SlotPrefillItem> items;
    for (const auto& c : cs) {
        toks.emplace_back();
        for (int j = 0; j < c.count; ++j) toks.back().push_back((c.slot * 31 + c.pos0 + j) % 5000);
    }
    for (size_t i = 0; i < cs.size(); ++i) items.push_back({cs[i].slot, cs[i].pos0, toks[i].data(), cs[i].count, cs[i].want});
    std::vector<int32_t> out(cs.size(), 99);
    g.prefill_slots_batch(items.data(), int(items.size()), out.data());
    return out;
}

int main() {
    for (const auto poison : {R::PoisonOld::Off, R::PoisonOld::Nan}) for (const bool ring : {true, false}) {
        Gemma4Graph g;
        g.swa_ring_ = N::decide(ring, poison, 1024, g.wide_slots, g.tp, g.slot_ctx);
        g.sampling_.temperature = 0.5f;
        g.sampling_.repetition_penalty = 1.5f;
        assert(g.supports_prefill_slots_batch());
        // Three prompts of other lengths, through several wraps of the ring, 86 + 85 + 85 rows at a time.
        int at[3] = {};
        const int len[3] = {3000, 2000, 70}, slot[3] = {5, 0, 11};
        while (at[0] < len[0] || at[1] < len[1] || at[2] < len[2]) {
            std::vector<Chunk> cs;
            for (int i = 0; i < 3; ++i)
                if (const int n = std::min(i ? 85 : 86, len[i] - at[i]); n > 0) cs.push_back({slot[i], at[i], n, at[i] + n == len[i]});
            const auto out = call(g, cs);
            for (size_t i = 0; i < cs.size(); ++i) {
                const int last = cs[i].pos0 + cs[i].count - 1;
                assert(out[i] == (cs[i].want ? last * 100 + cs[i].slot : -1));   // the head saw this item's last row
                assert(g.wide_slot_len[size_t(cs[i].slot)] == last + 1);
                at[i == 0 ? (cs[0].slot == 5 ? 0 : cs[0].slot == 0 ? 1 : 2) : (cs[i].slot == 0 ? 1 : 2)] += cs[i].count;
            }
            assert(g.cur_pos == g.wide_slot_len[0]);
        }
        assert(g.lost == 0 && g.sampling_.temperature == 0.5f && g.sampling_.repetition_penalty == 1.5f);
        assert(g.sampling_history.empty() && !g.mtp_h_valid_ && g.prof_prefill_ > 0);
        assert(g.passes[0].slot[85] == 5 && g.passes[0].slot[86] == 0 && g.passes[0].pos[86] == 0 && g.passes[0].tok.size() == 241);
        assert(g.slot_prefix_[5].holds(3000) && g.slot_prefix_[5].ids.size() == 3000);
        assert(!ring || (g.swa_ring_.hw[5] == 3000 && g.swa_ring_.hw[0] == 2000 && g.swa_ring_.hw[11] == 70));

        // A full pass of one slot, a full one of many, and a single row.
        const int waits_before = g.dev.q.waits;
        call(g, {{5, 3000, 256, false}});
        assert(g.dev.q.waits == waits_before + 1 && g.passes.back().tok.size() == 256);
        std::vector<Chunk> many;
        for (int s = 0; s < 12; ++s) many.push_back({s, 0, s < 4 ? 22 : 21, true});   // 256 rows
        call(g, many);
        assert(g.passes.back().tok.size() == 256 && g.lost == 0);
        call(g, {{3, 22, 1, true}});
        assert(g.prof_decode_ == 1 && g.lost == 0);

        // Refusals change nothing at all, also when only the last item is wrong.
        for (int p = 0; p < 3000; p += 250) call(g, {{7, p, 250, false}});
        const auto before = g.wide_slot_len;
        const auto marks = g.swa_ring_.hw;
        const auto lows = g.swa_ring_.last_lo;
        const size_t passes = g.passes.size();
        const int dropped = g.hc.invalidated;
        const Chunk fine{1, 0, 10, true};
        for (const Chunk bad : {Chunk{-1, 0, 1, false}, Chunk{12, 0, 1, false}, Chunk{2, -1, 1, false}, Chunk{2, 23, 1, false},
                                Chunk{1, 0, 1, false}, Chunk{2, 0, 0, false}, Chunk{2, 0, 247, false},
                                Chunk{2, 0, 257, false}})
            (void)thrown<std::exception>([&] { call(g, {fine, bad}); });
        if (ring) assert(thrown<std::invalid_argument>([&] { call(g, {fine, {7, 2500, 1, false}}); }).starts_with("Gemma4 SWA ring: slot 7 "));
        g.slot_ctx = 3005;
        (void)thrown<std::out_of_range>([&] { call(g, {fine, {7, 2990, 16, false}}); });
        g.slot_ctx = 4096;
        g.wide_slot_floor[7] = 2995;
        (void)thrown<std::out_of_range>([&] { call(g, {fine, {7, 2990, 1, false}}); });
        g.wide_slot_floor[7] = 0;
        g.json = true;
        assert(thrown<std::invalid_argument>([&] { call(g, {fine}); }).starts_with("Gemma4 JSON"));
        g.json = false;
        g.has_ple = true;
        g.ple_n_rows = 3;
        (void)thrown<std::out_of_range>([&] { call(g, {fine}); });
        g.has_ple = false;
        int32_t out[1], bad_tok[1] = {5000};
        const SlotPrefillItem null_tok{1, 0, nullptr, 1, false}, high{1, 0, bad_tok, 1, false};
        (void)thrown<std::invalid_argument>([&] { g.prefill_slots_batch(&null_tok, 1, out); });
        (void)thrown<std::out_of_range>([&] { g.prefill_slots_batch(&high, 1, out); });
        (void)thrown<std::invalid_argument>([&] { g.prefill_slots_batch(&high, 0, out); });
        (void)thrown<std::invalid_argument>([&] { g.prefill_slots_batch(nullptr, 1, out); });
        assert(g.wide_slot_len == before && g.swa_ring_.hw == marks && g.swa_ring_.last_lo == lows);
        assert(g.passes.size() == passes && g.hc.invalidated == dropped);

        // A rewind inside the slack, next to another slot. A pass that fails leaves the rows before pos0 and the sampling.
        call(g, {{7, 2995, 20, true}, {1, 22, 20, true}});
        assert(g.lost == 0 && g.wide_slot_len[7] == 3015);
        g.fail_pass = true;
        assert(thrown<std::invalid_argument>([&] { call(g, {{7, 3015, 5, true}, {1, 0, 5, true}}); }) == "kernel launch");
        assert(g.wide_slot_len[7] == 3015 && g.wide_slot_len[1] == 0 && g.sampling_.temperature == 0.5f);
        g.fail_pass = false;

        // The snapshots of several scored prompts are taken with every length in place.
        g.hc.on = true;
        call(g, {{1, 0, 9, true}, {2, 0, 8, false}, {0, 0, 7, true}});
        assert(g.saved.size() == 2 && g.saved[0].slot == 1 && g.saved[0].ids.size() == 9 && g.saved[0].next == 801);
        assert(g.saved[1].slot == 0 && g.saved[1].ids.size() == 7 && g.saved[1].next == 600 && g.cur_pos == 7);

        if (ring && poison != R::PoisonOld::Off) {   // the model does see a poison by row: it hits the other rows of the chunk
            g.by_row = true;
            call(g, {{4, 0, 100, false}});
            assert(g.lost > 0);
        }
    }
    // for_each_wide_run: a batch of W is one run per row, whatever its slots and positions.
    const int32_t slots[] = {3, 4, 4, 4, 5}, pos[] = {7, 8, 9, 11, 12};
    std::vector<std::pair<int, int>> runs;
    Gemma4Graph::for_each_wide_run(slots, pos, 5, [&](int m, int n) { runs.push_back({m, n}); });
    assert((runs == std::vector<std::pair<int, int>>{{0, 1}, {1, 2}, {3, 1}, {4, 1}}));
    Gemma4Graph two;
    two.tp = 2;
    assert(!two.supports_prefill_slots_batch());
    (void)thrown<std::runtime_error>([&] { call(two, {{0, 0, 1, false}}); });
    std::puts("WCB_GRAPH_OK");
}
"""

SERVE = r"""
#define main unused_device_cli
#include "b70_engine.cpp"
#undef main
#include <cassert>
using namespace b70;
struct Graph : ModelGraphBase {
    bool batch = true;
    int pos = 0;
    bool supports_wide_batch() const override { return true; }
    bool supports_slot_prefill() const noexcept override { return true; }
    bool supports_prefill_slots_batch() const noexcept override { return batch; }
    bool supports_json_schema() const override { return true; }
    int current_pos() const override { return pos; }
    size_t total_vram_bytes() const override { return 0; }
    void reset() override { pos = 0; }
    int32_t forward_chunk(const int32_t*, int, bool) override { return 1; }
    int32_t prefill_slot_chunk(int, int, const int32_t*, int, bool want) override { return want ? 42 : -1; }
    void prefill_slots_batch(const SlotPrefillItem* it, int n, int32_t* out) override {
        for (int i = 0; i < n; ++i) {
            std::fprintf(stderr, "ITEM %d %d %d %d:", it[i].slot, it[i].pos0, it[i].count, int(it[i].compute_logits));
            for (int j = 0; j < it[i].count; ++j) std::fprintf(stderr, " %d", it[i].tokens[j]);
            std::fputc('\n', stderr);
            if (it[i].tokens[0] == 7) throw std::invalid_argument("Gemma4 SWA ring: slot 1 rewind");
            if (it[i].tokens[0] == 8) throw std::invalid_argument("Gemma4 SWA ring: bad row count");
            if (it[i].tokens[0] == 9) throw std::out_of_range("position");
            out[i] = it[i].compute_logits ? 100 + it[i].slot : -1;
        }
    }
};
struct Worker {
    ModelConfig cfg;
    std::unique_ptr<Graph> graph = std::make_unique<Graph>();
    PrefillCacheStats last_prefill;
    int cur_pos = 0, max_ctx = 1000, wide_slots = 4;
    std::vector<int> cards{0};
    std::vector<std::string> pci_bdfs{"0000:34:00.0"};
    void reset() { graph->reset(); }
    const char* spec_kind() const { return "none"; }
    int mtp_draft_count() const { return 0; }
    bool mtp_is_adaptive() const { return false; }
    std::string quality_desc(const char*) const { return "mode=lossless"; }
    std::string wire_desc(const char*) const { return ""; }
    bool set_runtime_option(const std::string&, int) { return false; }
    void add_picture(int, int, int, const std::string&, std::string&) {}
    bool is_picture(int32_t) const { return false; }
    void decode_wide(const auto&, const auto&, const auto&, auto&) {}
    void finish_request() {}
    int prefill(const std::vector<int32_t>&) { return 1; }
    int decode_step(int32_t) { return 1; }
    void decode_step_mtp(int, int, std::vector<int32_t>&, int*, int*, const std::vector<int32_t>*) {}
};
namespace b70 { void other_park_destroy(ParkedDenseHandle*) noexcept {} }
bool serve_host_cache_active(const Worker&) { return false; }
const char* engine_kv_name(const Worker&) { return "f16"; }
std::string engine_actual_kv_layout(const Worker&) { return "f16"; }
std::string engine_actual_kv_scale(const Worker&) { return {}; }
int main(int argc, char**) {
    Worker w;
    w.cfg.arch = "host";
    w.cfg.vocab_size = 300;
    w.cfg.eos_id = 256;
    w.cfg.eot_id = 257;
    w.graph->batch = argc < 2;
    GGUFTokenizer tok;
    for (int i = 0; i < 256; ++i) tok.tokens.emplace_back(1, char(i));
    tok.tokens.insert(tok.tokens.end(), {"<eos>", "<eot>"});
    tok.token_types.assign(tok.tokens.size(), GGUFTokenizer::TOK_TYPE_USER_DEFINED);
    run_serve_loop(w, &tok);
}
"""


class WcbTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exe = Path(tmp.name) / "t"

    def test_source_wiring(self):
        g4, ring, base = GEMMA4.read_text(), RING.read_text(), BASE.read_text()
        self.assertNotIn("getenv", ring)
        # The new virtuals are the last of ModelGraphBase.
        cls = base[base.index("class ModelGraphBase {"):]
        public = cls[:cls.index("\nprotected:\n")]
        self.assertEqual(re.findall(r"^    virtual [^(]*?(\w+)\(", public, re.M)[-5:],
                         ["forward_wide_batch_mtp", "supports_prefill_slots_batch", "prefill_slots_batch",
                          "supports_host_cache", "min_uncommitted_kv_bytes_per_rank"])
        # Tables of a wide pass hold a full chunk of rows, and so do the launch checks of the ring.
        for name in ("d_tokens", "d_slots ", "d_pos   "):
            self.assertIn(f"{name} = dev.alloc_dev<int32_t>(MAX_PREFILL_CHUNK);", g4)
        self.assertEqual(ring.count("check_write(q, K, V, B, kMaxChunk, cap, n_kv_heads, head_dim);"), 2)
        self.assertIn("require(M > 0 && M <= kMaxChunk && d_slot && d_pos", ring)
        run = method(g4, "void run_layers(")
        self.assertEqual(run.count("for_each_wide_run(slots, pos_arr, M, "), 2)   # translate and poison
        body = method(g4, "void prefill_slots_batch(")
        guard = body[:body.index("hc.invalidate()")]
        for change in ("mtp_h_valid_", "begin_chunk(", "rewind_slot(", "run_layers("):
            self.assertNotIn(change, guard)

    def test_graph(self):
        g4 = GEMMA4.read_text()
        members = "\n".join(method(g4, h) for h in (
            "bool supports_slot_prefill() const", "bool supports_prefill_slots_batch() const", "void prefill_slots_batch(",
            "void check_slot_floor(", "void rewind_slot("))
        members += "\n    template <class Fn>\n" + method(g4, "static void for_each_wide_run(")
        build(GRAPH_HEAD + members + GRAPH_MAIN, self.exe)
        res = subprocess.run([self.exe], capture_output=True, text=True, timeout=120)
        self.assertEqual(res.returncode, 0, res.stderr[-3000:])
        self.assertIn("WCB_GRAPH_OK", res.stdout)

    def serve(self, *lines, args=()):
        res = subprocess.run([self.exe, *args], input="\n".join((*lines, "Q", "")), capture_output=True, text=True, timeout=60)
        self.assertEqual(res.returncode, 0, res.stderr[-3000:])
        out = res.stdout.splitlines()
        self.assertEqual(out[-1], "@@BYE")
        return out[0], out[2:-1], [l for l in res.stderr.splitlines() if l.startswith("ITEM")]

    def test_serve(self):
        # No UBSan vptr checks: they need the typeinfo of device factories that section GC drops.
        build(SERVE, self.exe, "-fno-sanitize=vptr", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections")
        cap, out, items = self.serve("WCB 2 2:5:0:1,2,3 0:0:1:4", "WC 1 0 1 5,6", "WCB 1 3:0:1:5")
        self.assertTrue(cap.startswith("@@CAP g2=1 "))
        self.assertTrue(cap.endswith(" shm_ring=0 wc_batch=1 pci_bdfs=0000:34:00.0"), cap)
        self.assertEqual(items, ["ITEM 2 5 3 0: 1 2 3", "ITEM 0 0 1 1: 4", "ITEM 3 0 1 1: 5"])
        self.assertRegex(out[0], r"^@@WCBOK -1,100 \d+\.\d\d$")
        self.assertRegex(out[1], r"^@@WCOK 42 \d+\.\d\d$")
        self.assertRegex(out[2], r"^@@WCBOK 103 \d+\.\d\d$")

        csv = ",".join(["1"] * 129)
        bad = ["WCB", "WCB x 0:0:0:1", "WCB 0", "WCB 5 0:0:0:1", "WCB 2 0:0:0:1", "WCB 1 0:0:0:1 1:0:0:1", "WCB 2 0:0:0:1 0:1:0:1",
               "WCB 1 4:0:0:1", "WCB 1 -1:0:0:1", "WCB 1 0:-1:0:1", "WCB 1 0:0:2:1", "WCB 1 0:0:1", "WCB 1 0:0:1:", "WCB 1 0:0:1:1,",
               "WCB 1 0:0:1:1,x", "WCB 1 0:0:1:1:2", "WCB 1 0:0:1:300", "WCB 1 0x:0:1:1", "WCB 1 0:0:1:-1", "WCB 1 0:999:1:1,2",
               "WCB 1 0:2147483647:1:1", f"WCB 2 0:0:0:{csv} 1:0:0:{csv}"]
        _, out, items = self.serve(*bad, "WCB 1 1:0:0:7", "WCB 1 1:998:1:1,2", f"WCB 2 0:0:0:{csv} 1:0:0:{csv[:-4]}")
        self.assertEqual(len(out), len(bad) + 3)
        for line, reply in zip(bad, out):
            self.assertTrue(reply.startswith("@@ERR bad_wide_args "), f"{line[:40]} -> {reply}")
        self.assertEqual(out[len(bad)], "@@ERR bad_wide_args Gemma4 SWA ring: slot 1 rewind")   # and no reset is needed
        self.assertRegex(out[-2], r"^@@WCBOK 101 ")
        self.assertRegex(out[-1], r"^@@WCBOK -1,-1 ")
        self.assertEqual(len(items), 4)

        for tok in (8, 9):
            _, out, _ = self.serve(f"WCB 1 1:0:0:{tok}", "WCB 1 1:0:0:1", "R", "WCB 1 1:0:0:1")
            self.assertTrue(out[0].startswith("@@ERR failed WCB: "))
            self.assertEqual(out[1:3], ["@@ERR needs_reset", "@@OK"])
            self.assertRegex(out[3], r"^@@WCBOK -1 ")
        _, out, items = self.serve("J json_object", "WCB 1 1:0:0:1")
        self.assertEqual((out[1], items), ("@@ERR bad_sampling structured output requires single-sequence F and G", []))
        cap, out, _ = self.serve("WCB 1 0:0:1:1", args=("off",))
        self.assertTrue("wc_batch" not in cap and cap.endswith(" pci_bdfs=0000:34:00.0"), cap)
        self.assertEqual(out, ["@@ERR no_wcb"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
