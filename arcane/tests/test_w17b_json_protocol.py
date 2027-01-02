#!/usr/bin/env python3
"""Run with python3 -B arcane/tests/test_w17b_json_protocol.py.

Compile the real serve loop and EngineJson request state with a CPU model
double. The compiler reads stdin. No model files or SYCL runtime are needed.
"""

import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


ARCANE = Path(__file__).resolve().parents[1]

# Instantiate the production command loop with a small CPU graph. Linker section
# GC drops the unused model-loading CLI and its external device factories.
DRIVER = r"""
#define main unused_device_cli
#include "b70_engine.cpp"
#undef main
#include "xe2_sampler.hpp"
#include "tp_allreduce.hpp"
#include <array>
#include <bit>
#include <cassert>
#include <source_location>

// The serve loop can free a parked dense model, which this host-only worker never has.
namespace b70 { void other_park_destroy(ParkedDenseHandle* handle) noexcept { assert(handle == nullptr); } }
using namespace b70;
namespace s = b70::sampler;
namespace js = b70::json_schema;

template<class Error = std::invalid_argument>
static void rejects(auto fn, std::source_location loc = std::source_location::current()) {
    try { fn(); }
    catch (const Error&) { return; }
    throw std::logic_error("expected exception at driver line " + std::to_string(loc.line()));
}

static GGUFTokenizer tokenizer() {
    GGUFTokenizer tok;
    for (int i = 0; i < 256; ++i) tok.tokens.emplace_back(1, char(i));
    tok.tokens.insert(tok.tokens.end(), {"<eos>", "<eot>", "true", "<stop>"});
    tok.token_types.assign(tok.tokens.size(), GGUFTokenizer::TOK_TYPE_USER_DEFINED);
    return tok;
}

struct CountingTokenizer {
    GGUFTokenizer tok = tokenizer();
    mutable std::array<int, 260> reads{};
    int vocab_size() const { return tok.vocab_size(); }
    std::string piece_bytes(int id, bool skip) const {
        assert(!skip);
        ++reads.at(id);
        return tok.piece_bytes(id, skip);
    }
    void expect_scans(int count) const {
        for (int reads_for_id : reads) assert(reads_for_id == count);
    }
};

static void test_vocabulary() {
    CountingTokenizer tok;
    tok.tok.tokens[259] = "{";  // a second fallback for the same required byte
    auto base = js::VocabBase::from_arcane(tok);
    tok.expect_scans(1);
    assert(base->size() == 260);
    tok.tok.tokens[259] = "changed";  // derived views must use the immutable copy
    auto defaults = js::Vocabulary::from_base(base, 260, {}, 256, 257);
    auto custom = js::Vocabulary::from_base(base, 289, {'{', 288, '{'}, 256, 257);
    assert(defaults.words() == 9 && custom.words() == 10 && custom.size() == 289);
    rejects([&] { js::Vocabulary::from_base(nullptr, 260, {256}); });
    rejects([&] { js::Vocabulary::from_base(base, 259, {256}); });
    rejects([&] { js::Vocabulary::from_base(base, 260, {}); });
    rejects([&] { js::Vocabulary::from_base(base, 260, {-1}, 256, 257); });
    rejects([&] { js::Vocabulary::from_base(base, 260, {260}); });
    rejects([&] { js::Vocabulary::from_base(base, 260, {'{', 259}); });
    base.reset();

    js::Engine a(defaults, js::Schema::json_object()), b(custom, js::Schema::json_object());
    assert(js::allows(a.allowed_mask(), '{') && js::allows(a.allowed_mask(), 259));
    assert(!js::allows(b.allowed_mask(), '{') && !b.step('{') && !b.step(288));
    assert(b.step(259) && b.step('}') && b.accepting());
    for (unsigned id = 256; id < custom.size(); ++id)
        assert(js::allows(b.allowed_mask(), id) == (id == 288));
    assert(js::allows(b.allowed_mask(), '{') && !b.step(257) && b.step(288) && b.stopped());
    assert(a.step('{') && a.step('}') && !a.step(288) && a.step(257) && a.stopped());
    tok.expect_scans(1);
}

static ModelConfig config() {
    ModelConfig cfg;
    cfg.arch = "host";
    cfg.vocab_size = 261;  // includes a padding slot
    cfg.eos_id = 256;
    cfg.eot_id = 257;
    return cfg;
}

struct Graph : ModelGraphBase {
    bool supported = true;
    int pos = 0;
    bool supports_json_schema() const override { return supported; }
    bool supports_sampling() const override { return true; }
    int current_pos() const override { return pos; }
    size_t total_vram_bytes() const override { return 0; }
    void reset() override { pos = 0; }
    int32_t forward_chunk(const int32_t*, int n, bool compute_logits) override {
        pos += n;
        if (!compute_logits) return -1;
        // The same synthetic head always prefers plain text. Only the
        // production mask and sampler decide which constrained token wins.
        std::array<float, 261> logits{};
        constexpr int order[] = {'A', 259, 260, 257, 256, '}', '{', 258, ']', '[', '"', ':', '1', '2'};
        float score = std::size(order);
        for (int id : order) logits[id] = score--;
        if (!logits_selection_active())
            return std::max_element(logits.begin(), logits.end()) - logits.begin();
        if (json_active()) {
            const auto plan = json_verify_plan(nullptr, 1);
            if (!plan.rows()) throw s::JsonDeadEnd();
            s::apply_allowed_mask_cpu(logits.data(), logits.size(), 0, plan.row(0).data(), 0, plan.mask_bits);
        }
        auto pick = s::sample_cpu_reference(logits.data(), logits.size(), get_sampling(), pos - 1);
        if (json_active()) s::check_masked_token(pick);
        return static_cast<int32_t>(pick);
    }
};

static void test_request_state() {
    CountingTokenizer tok;
    Graph g;
    g.supported = false;
    EngineJson disabled(g, config(), &tok);
    assert(!disabled.supported());
    tok.expect_scans(0);
    g.supported = true;
    EngineJson json(g, config(), &tok);
    assert(json.supported() && !json.active() && json.complete());
    tok.expect_scans(1);
    // Exercise more than the eight retained overlays and revisit defaults.
    for (int id = 0; id < 9; ++id) {
        json.json_schema_text(R"({"const":true})", {260, id, id});
        std::vector<int32_t> ids{260, 260, id};
        assert(json.match_stops(ids) && (ids == std::vector<int32_t>{id, 260}));
        ids.clear();
        assert(!json.match_stops(ids) && (ids == std::vector<int32_t>{256, 257}));
        g.json_commit(258);
        auto plan = g.json_verify_plan(nullptr, 1);
        for (int st : {id, 256, 257, 259, 260})
            assert(js::allows(plan.masks, st) == (st == id || st == 260));
        json.clear();
        assert(!json.active() && json.complete());
    }
    json.json_object();
    g.json_commit('{');
    const auto before = g.json_verify_plan(nullptr, 1).masks;
    rejects([&] { json.json_schema_text(R"({"oneOf":[true,true]})"); });
    rejects([&] { json.json_schema_text(R"({"const":true})", {261}); });
    std::vector<int32_t> ids;
    assert(json.match_stops(ids) && (ids == std::vector<int32_t>{256, 257}));
    assert(g.json_verify_plan(nullptr, 1).masks == before);
    g.json_commit('}');
    assert(json.complete());
    tok.expect_scans(1);
    Graph other;
    EngineJson second(other, config(), &tok);
    assert(second.supported() && !second.active());
    tok.expect_scans(2);
}

static void test_plans() {
    auto tok = tokenizer();
    Graph g;
    EngineJson json(g, config(), &tok);
    json.json_object();
    assert(g.logits_selection_active() && !g.sampling_active() && !json.complete());
    const int32_t chain[] = {99, '{', '}', 257, '{'};
    auto plan = g.json_verify_plan(chain, 5);
    assert(plan.rows() == 3 && plan.mask_words == 9 && plan.mask_bits == 261);
    auto allowed = [&](int m, int id) { return s::mask_allows(plan.row(m).data(), 0, 261, id); };
    assert(allowed(0, '{') && !allowed(0, '}') && !allowed(0, 256));
    assert(allowed(1, '}') && !allowed(1, 257) && allowed(2, 256) && allowed(2, 257));
    rejects<std::out_of_range>([&] { plan.row(-1); });
    rejects<std::out_of_range>([&] { plan.row(plan.rows()); });
    rejects([&] { g.json_verify_plan(chain, 0); });
    const int32_t early_stop[] = {99, 256, '{'};
    assert(g.json_verify_plan(early_stop, 3).rows() == 1);
    const int32_t illegal[] = {99, '{', 'x', '}'};
    assert(g.json_verify_plan(illegal, 4).rows() == 2);
    const int32_t tree[] = {99, '{', '[', '}', 256, 'x', '}', '"'};
    const int parent[] = {-1, 0, 0, 1, 3, 4, 2, 1};
    rejects([&] { g.json_tree_plan(tree, 8, [](int i) { return i; }); });
    rejects([&] { g.json_tree_plan(tree, 8, [](int) { return -1; }); });
    plan = g.json_tree_plan(tree, 8, [&](int i) { return parent[i]; });
    assert((plan.valid == std::vector<uint8_t>{1,1,0,1,0,0,0,1}));
    assert(allowed(3, 257) && !allowed(7, 257));
    for (int m : {2,4,5,6}) assert(std::ranges::equal(plan.row(m), plan.row(0)));
    assert(!json.complete());  // no speculative cursor escaped
    for (int id : {-1, int('['), 256, 260, 261})
        rejects<s::JsonDeadEnd>([&] { g.json_commit(id); });
    assert(std::ranges::equal(g.json_verify_plan(nullptr, 1).row(0), plan.row(0)));
    g.json_commit('{');
    assert(!json.complete() && std::ranges::equal(g.json_verify_plan(nullptr, 1).row(0), plan.row(1)));
    g.json_commit('}');
    assert(json.complete() && std::ranges::equal(g.json_verify_plan(nullptr, 1).row(0), plan.row(3)));
    g.json_commit(257);
    assert(json.complete() && g.json_verify_plan(chain, 5).rows() == 0);
    assert(g.json_tree_plan(tree, 8, [&](int i) { return parent[i]; }).rows() == 0);
    rejects<s::JsonDeadEnd>([&] { g.json_commit(256); });
    g.json_reset();
    assert(!json.complete() && std::ranges::equal(g.json_verify_plan(nullptr, 1).row(0), plan.row(0)));
}

static void test_masks() {
    // ApplyAllowedMaskKernel's per-element operation, split inside a word,
    // checked against an independent full-logit reference including padding.
    constexpr uint32_t V = 69, bits = 66, stride = 3;
    std::vector<uint32_t> masks{1u << 31, 3, 0, 0, 0, ~0u, 0, 0, 0};
    s::AllowedMaskRows{masks, stride, bits}.validate(3);
    rejects([&] { s::AllowedMaskRows{masks, 2, bits}.validate(3); });
    rejects([&] { s::AllowedMaskRows{masks, stride, bits}.validate(4); });
    rejects([&] { s::AllowedMaskRows{masks, stride, 0}.validate(3); });
    rejects([&] { s::AllowedMaskRows{masks, stride, bits}.validate(0); });
    for (unsigned m = 0; m < 3; ++m) {
        std::vector<float> logits(V), expected(V, -std::numeric_limits<float>::infinity());
        for (uint32_t i = 0; i < V; ++i) {
            logits[i] = float(i) / 4;
            if ((m == 0 && i >= 31 && i <= 33) || (m == 1 && i >= 64 && i < 66))
                expected[i] = logits[i];
        }
        for (unsigned tp : {1,2,4}) {
            auto actual = logits;
            auto shards = s::split_shards(actual.data(), V, tp);
            for (const auto& shard : shards)
                s::apply_allowed_mask_cpu(actual.data() + shard.vocab_offset, shard.local_V, shard.vocab_offset,
                                          masks.data() + m * stride, 0, bits);
            assert(actual == expected);
            for (float temp : {0.0f, 0.75f}) {
                s::SamplingParams p;
                p.temperature = temp; p.top_p = .8f; p.top_k = 2; p.min_p = .1f; p.seed = 191;
                auto pick = s::sample_tp_reference(shards, p, 42);
                assert(pick == s::sample_cpu_reference(expected.data(), V, p, 42));
                assert((pick == s::kNoToken) == (m == 2));
                if (m == 2) rejects<s::JsonDeadEnd>([&] { s::check_masked_token(pick); });
                else assert(pick < V && s::live_logit(expected[pick]));
                if (!temp && m < 2) assert(pick == (m ? 65u : 33u));
            }
        }
    }
}

static void test_mask_boundaries() {
    constexpr auto end = s::kNoToken;
    static_assert(end == 0xffffffffu);
    assert(s::mask_words(0) == 0 && s::mask_words(end) == (1u << 27));
    const uint32_t mask = 0b101;
    float row[] = {99, 3, 100, 4};
    // The last legal global ID is end - 1. The mask starts inside this shard.
    s::apply_allowed_mask_cpu(row, 4, end - 4, &mask, end - 3, 3);
    const float dead = -std::numeric_limits<float>::infinity();
    assert(row[0] == dead && row[1] == 3 && row[2] == dead && row[3] == 4);
    assert(s::sample_tp_reference({{row, 4, end - 4}}, {}, 0) == end - 1);
    s::check_masked_token(end - 1);
    s::check_masked_token(0);
    rejects([&] { s::apply_allowed_mask_cpu(row, 1, end, &mask, 0, 1); });
    rejects([&] { s::apply_allowed_mask_cpu(row, 4, end - 3, &mask, 0, 1); });
    rejects([&] { s::sample_tp_reference({{row, 2, end - 1}}, {}, 0); });
    rejects<std::overflow_error>([&] { s::AllowedMaskRows{{}, end, 1}.validate(end); });
}

static void test_greedy_bypass() {
    auto tok = tokenizer();
    Graph g;
    EngineJson json(g, config(), &tok);
    s::SamplingParams p;
    p.temperature = 0; p.top_k = 1; p.top_p = .5f; p.min_p = .2f; p.seed = 987;
    g.set_sampling(p);
    const int32_t prompt[] = {17, 18};
    const std::array<float, 6> original{-0.f, 7, -12, 7, 0, std::bit_cast<float>(0x7fc00001u)};
    auto check = [&] {
        assert(!g.logits_selection_active() && !g.sampling_active() && !g.json_active());
        assert(g.json_verify_plan(prompt, 2).rows() == 0);
        assert(g.json_tree_plan(prompt, 2, [](int) { return -1; }).masks.empty());
        g.sampling_history_append(prompt, 2);
        assert(g.sampling_history.empty());
        auto row = original;
        s::apply_allowed_mask_cpu(row.data(), row.size(), 0, nullptr, 0, 0);
        for (uint32_t tp : {1, 2, 4}) {
            s::SampleTrace trace;
            assert(s::sample_tp_reference(s::split_shards(row.data(), row.size(), tp),
                                          g.get_sampling(), 41, s::kMaxCand, &trace) == 1);
            assert(trace.path == s::SamplePath::Greedy);
        }
        assert(std::memcmp(row.data(), original.data(), sizeof(float) * row.size()) == 0);
    };
    check();
    json.json_object();
    assert(g.logits_selection_active() && !g.sampling_active());
    json.clear();
    check();
    p.repetition_penalty = 1.2f;
    g.set_sampling(p);
    assert(g.logits_selection_active() && g.sampling_active());
    json.json_object();
    json.clear();
    assert(g.logits_selection_active() && g.get_sampling().repetition_penalty == 1.2f);
}

struct Worker {
    ModelConfig cfg = config();
    std::unique_ptr<Graph> graph = std::make_unique<Graph>();
    PrefillCacheStats last_prefill;
    // The first prompt ID selects a fault or a speculative step for the test.
    enum Scenario { EmptyPrefill, PeerFailure, EmptyDecode, Spec, EmptySpec, BadPrefill, EarlyEos };
    int cur_pos = 0, max_ctx = 6, wide_slots = 1, scenario = 9;
    std::vector<int> cards{0,1};
    std::vector<std::string> pci_bdfs{"0000:34:00.0", ""};
    TPWorkerPool pool;
    TPSyncBarrier barrier{2};
    Worker() { pool.init(1, false); }
    void reset() { cur_pos = 0; graph->reset(); }
    const char* kv_name() const { return "f16"; }
    const char* spec_kind() const { return "none"; }
    int mtp_draft_count() const { return scenario == Spec || scenario == EmptySpec ? 2 : 0; }
    bool mtp_is_adaptive() const { return false; }
    std::string quality_desc(const char*) const { return "mode=lossless"; }
    std::string wire_desc(const char*) const { return ""; }
    bool set_runtime_option(const std::string&, int) { return false; }
    void add_picture(int, int, int, const std::string&, std::string&) { assert(false); }
    bool is_picture(int32_t) const { return false; }
    void decode_wide(const auto&, const auto&, const auto&, auto&) { assert(false); }
    void finish_request() {}
    int prefill(const std::vector<int32_t>& toks) {
        scenario = toks.at(0);
        int pending = -1;
        pool.run_all(2, [&](int rank) {
            if (rank == 0) {
                if (scenario == PeerFailure) s::check_masked_token(s::kNoToken);
                if (scenario == BadPrefill) pending = cfg.vocab_size;
                else if (scenario != EmptyPrefill) pending = graph->forward_chunk(toks.data(), toks.size(), true);
            }
            barrier.arrive();
        }, &barrier);
        cur_pos = graph->pos;
        return pending;
    }
    int decode_step(int32_t cur) {
        ++cur_pos;
        if (scenario == EmptyDecode) return -1;
        if (scenario == EarlyEos) return cfg.eos_id;
        return graph->forward_chunk(&cur, 1, true);
    }
    void decode_step_mtp(int, int rem, std::vector<int32_t>& out, int*, int*, const std::vector<int32_t>*) {
        out = {scenario == EmptySpec ? -1 : '}', 259};
        if (rem == 1) out.resize(1);
        cur_pos += out.size();
    }
};
bool serve_host_cache_active(const Worker&) { return false; }
const char* engine_kv_name(const Worker& w) { return w.kv_name(); }
std::string engine_actual_kv_layout(const Worker& w) { return w.kv_name(); }
std::string engine_actual_kv_scale(const Worker&) { return {}; }

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string mode = argv[1];
    if (mode == "vocabulary") return test_vocabulary(), 0;
    if (mode == "state") return test_request_state(), 0;
    if (mode == "plans") return test_plans(), 0;
    if (mode == "masks") return test_masks(), 0;
    if (mode == "boundaries") return test_mask_boundaries(), 0;
    if (mode == "bypass") return test_greedy_bypass(), 0;
    if (mode != "serve" || argc != 3) return 2;
    const std::string profile = argv[2];
    Worker worker;
    auto tok = tokenizer();
    worker.graph->supported = profile != "unsupported";
    if (profile == "missing_byte") tok.tokens['{'].clear();
    if (profile == "no_stops") worker.cfg.eos_id = worker.cfg.eot_id = -1;
    if (profile == "bad_stop") worker.cfg.eot_id = worker.cfg.vocab_size;
    if (profile == "short_head") worker.cfg.vocab_size = 259;
    run_serve_loop(worker, profile == "no_tokenizer" ? nullptr : &tok);
}
"""


def schema_command(schema, *, uppercase=False):
    # Multiline UTF-8 must travel as one ASCII command.
    payload = json.dumps(schema, ensure_ascii=False, indent=2).encode().hex()
    return "J schema_hex " + (payload.upper() if uppercase else payload)


class JsonProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.exe = Path(temp.name) / "host"
        flags = ["-std=c++20", "-DB70_SHARED_HOST_ONLY", "-UNDEBUG", "-ffp-contract=off", "-pthread",
                 "-Wall", "-Wextra", "-Werror",
                 "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections"]
        includes = ["tools", "src", "include", "include/runtime", "include/loaders", "include/kernels/sampling"]
        subprocess.run([*shlex.split(os.environ.get("CXX", "g++")), *flags,
                        *(f"-I{ARCANE / path}" for path in includes), "-x", "c++", "-", "-o", cls.exe],
                       input=DRIVER, text=True, check=True, timeout=180)

    def test_vocabulary_derivation(self):
        subprocess.run([self.exe, "vocabulary"], check=True, timeout=15)

    def test_per_load_cache_and_request_state(self):
        subprocess.run([self.exe, "state"], check=True, timeout=15)

    def test_chain_and_tree_plans(self):
        subprocess.run([self.exe, "plans"], check=True, timeout=15)

    def test_sharded_mask_selection(self):
        subprocess.run([self.exe, "masks"], check=True, timeout=15)

    def test_reserved_token_and_mask_bounds(self):
        subprocess.run([self.exe, "boundaries"], check=True, timeout=15)

    def test_unconstrained_greedy_bypass(self):
        subprocess.run([self.exe, "bypass"], check=True, timeout=15)

    def worker(self, *commands, mode="supported"):
        run = subprocess.run([self.exe, "serve", mode], input="\n".join((*commands, "Q", "")),
                             text=True, capture_output=True, timeout=15)
        self.assertEqual(run.returncode, 0, run.stderr)
        cap, ready, *lines, bye = run.stdout.splitlines()
        self.assertTrue(cap.startswith("@@CAP g2=1 "))
        self.assertEqual(cap.count(" json_schema="), 1)
        fields = dict(field.split("=", 1) for field in cap.split()[1:])
        self.assertEqual(fields["json_schema"], "1" if mode == "supported" else "0")
        self.assertEqual(fields["pci_bdfs"], "0000:34:00.0,?")
        self.assertTrue(ready.startswith("@@READY "))
        self.assertIn("kv=f16", ready.split())
        self.assertEqual(bye, "@@BYE")
        # Check the timing fields, then compare the entire deterministic transcript.
        for i, line in enumerate(lines):
            if line.startswith("@@FED "):
                self.assertRegex(line, r"^@@FED \d+ -?\d+ \d+\.\d+ restored=\d+ eval=\d+ restore_ms=\d+\.\d+$")
                lines[i] = " ".join(line.split()[:3])
            elif line.startswith("@@DONE "):
                self.assertRegex(line, r"^@@DONE \d+ \d+\.\d+( |$)")
                tag, count, elapsed, *metadata = line.split()
                lines[i] = " ".join([tag, count, *metadata])
        return lines

    def test_capabilities(self):
        for mode in ("unsupported", "no_tokenizer", "missing_byte", "no_stops", "bad_stop", "short_head"):
            with self.subTest(mode=mode):
                result = self.worker("J json_object", "J schema_hex 7b7d", "J reset", "F 9", "G 1", mode=mode)
                self.assertEqual(result, ["@@ERR bad_sampling unsupported"] * 2
                                 + ["@@OK", "@@FED 1 65", "@@TOK 65", "@@DONE 1"])

    def test_validation_preserves_previous_mode(self):
        bad = ["J", "J unknown", "J reset extra", "J schema_hex", "J schema_hex 0", "J schema_hex gg",
               "J schema_hex 7b7d junk", "J schema_hex 7b7d stops=256 stops=257",
               "J json_object other=9", "J json_object stops=256 stops=257"]
        bad += ["J json_object stops=" + item for item in
                ("", ",", "1,", ",1", "256,,257", "-1", "-0", "+1", "2147483648",
                 "261", "123", "256x", "256\x00", "256,257,261")]
        bad += ["J schema_hex " + raw.hex() for raw in
                (b"{", b"false", b"null", b"{}\x00", b"{}{}", b'{"title":"\xff"}',
                 b'{"type":"object","type":"object"}', b'{"pattern":"."}', b'{"type":"object","const":1}',
                 b'{"oneOf":[true,true]}', b'{"enum":[]}', b'{"type":"object","required":["x"],'
                 b'"additionalProperties":false}')]
        # A valid *different* schema with an invalid overlay must also roll back.
        bad.append(schema_command({"const": []}) + " stops=261")
        lines = self.worker(schema_command({"const": True}) + " stops=259", *bad, "F 9", "G2 4 259")
        self.assertEqual(lines[0], "@@OK")
        self.assertEqual(len(lines), len(bad) + 5)
        for command, line in zip(bad, lines[1:]):
            self.assertTrue(line.startswith("@@ERR bad_request J:"), (command, line))
        self.assertEqual(lines[-4:], ["@@FED 1 258", "@@TOK 258", "@@EOS 259", "@@DONE 1 json_complete=1"])

    def test_schema_hex_switch_and_reset(self):
        schema = {"title": "état ☃", "type": "array", "items": {"type": "boolean"}, "const": [True]}
        command = schema_command(schema, uppercase=True) + " stops=260"
        lines = self.worker("J json_object", command, "S temp=0.8 top_k=1 seed=42",
                            "F 9", "G2 5 260", "R", "F 9", "G 5 260",
                            "R", "J json_object", "F 9", "G2 5")
        # R must rewind the cursor even after EOS, keeping schema and padded stop.
        array_turn = ["@@FED 1 91", "@@TOK 91", "@@TOK 258", "@@TOK 93", "@@EOS 260",
                      "@@DONE 3 json_complete=1", "@@OK"]
        self.assertEqual(lines, ["@@OK"] * 3 + array_turn * 2 + [
            "@@OK", "@@FED 1 123", "@@TOK 123", "@@TOK 125", "@@EOS 257", "@@DONE 2 json_complete=1",
        ])

    def test_completion_counts_only_emitted_tokens(self):
        # 'true' fits a single piece. Committing it at F would report a
        # complete document for G2 0. A number may be complete before EOS.
        for value, budget, emitted, complete in (
            (True, 0, [], 0), (True, 1, [258], 1),
            (12, 1, [49], 0), (12, 2, [49, 50], 1),
        ):
            with self.subTest(value=value, budget=budget):
                lines = self.worker(schema_command({"const": value}), "F 9", f"G2 {budget}")
                pending = 258 if value is True else 49
                self.assertEqual(lines, ["@@OK", f"@@FED 1 {pending}",
                                         *(f"@@TOK {token}" for token in emitted),
                                         f"@@DONE {len(emitted)} json_complete={complete}"])
        lines = self.worker(schema_command({"const": True}), "F 9 9 9 9 9 9", "G2 4")
        self.assertEqual(lines, ["@@OK", "@@FED 6 258", "@@TOK 258", "@@DONE 1 reason=context json_complete=1"])

    def test_explicit_eos_replaces_eot_and_rejected_g_preserves_prediction(self):
        # EOT (257) has a higher score than EOS (256) in the synthetic head.
        lines = self.worker("J json_object stops=256", "F 9", "G 3", "G2 3 256 257",
                            "G2 3 256x", "G -1 256", "G2 3 256 256")
        self.assertEqual(lines, [
            "@@OK", "@@FED 1 123",
            "@@ERR bad_request G: stop ids do not match J", "@@ERR bad_request G: stop ids do not match J",
            "@@ERR bad_request G: stop ids must be integers", "@@ERR bad_request G: max_gen must be an integer >= 0",
            "@@TOK 123", "@@TOK 125", "@@EOS 256", "@@DONE 2 json_complete=1",
        ])

    def test_greedy_wire_round_trip(self):
        lines = self.worker("S temp=0", "F 9", "G2 3", "R", "J json_object", "F 9", "G2 3",
                            "R", "J reset", "F 9", "G2 3")
        greedy = ["@@FED 1 65", "@@TOK 65", "@@TOK 65", "@@TOK 65", "@@DONE 3"]
        self.assertEqual(lines, ["@@OK", *greedy, "@@OK", "@@OK", "@@FED 1 123", "@@TOK 123",
                                 "@@TOK 125", "@@EOS 257", "@@DONE 2 json_complete=1", "@@OK", "@@OK", *greedy])

    def test_cursor_and_stop_contract(self):
        lines = self.worker("J json_object stops=259,260,259", "S temp=0", "F 9", "F 9", "J reset",
                            "G2 3 257", "G 4 260 259", "R", "F 9", "G2 0 259 260", "R",
                            "J reset", "F 9", "G2 1")
        self.assertEqual(lines, [
            "@@OK", "@@OK", "@@FED 1 123", "@@FED 1 123",
            "@@ERR bad_sampling reset sequence before changing structured output",
            "@@ERR bad_request G: stop ids do not match J",
            "@@TOK 123", "@@TOK 125", "@@EOS 259", "@@DONE 2 json_complete=1",
            "@@OK", "@@FED 1 123", "@@DONE 0 json_complete=0",
            "@@OK", "@@OK", "@@FED 1 65", "@@TOK 65", "@@DONE 1",
        ])

    def test_prefill_validation_and_cancel(self):
        lines = self.worker("J json_object", "F", "F 261", "F 9", "F", "F 261", "G2 2",
                            "R", "F 9", "G2 2")
        self.assertEqual(lines, [
            "@@OK", "@@ERR bad_request empty structured prompt",
            "@@ERR bad_request token 261 is outside the vocabulary", "@@FED 1 123",
            "@@ERR bad_request empty structured prompt",
            "@@ERR bad_request token 261 is outside the vocabulary",
            "@@TOK 123", "@@TOK 125", "@@DONE 2 json_complete=1",
            "@@OK", "@@FED 1 123", "@@TOK 123", "@@TOK 125", "@@DONE 2 json_complete=1",
        ])

    def test_wide_and_completion(self):
        lines = self.worker("J json_object", "W", "WM", "WN", "WC", "F 9 9 9 9 9 9", "G2 5",
                            "R", "F 9", "G2 5", "R", "J json_object stops=259", "F 3", "G 4 259")
        refused = "@@ERR bad_sampling structured output requires single-sequence F and G"
        self.assertEqual(lines, ["@@OK"] + [refused] * 4 + [
            "@@FED 6 123", "@@TOK 123", "@@DONE 1 reason=context json_complete=0",
            "@@OK", "@@FED 1 123", "@@TOK 123", "@@TOK 125", "@@EOS 257", "@@DONE 2 json_complete=1",
            "@@OK", "@@OK", "@@FED 1 123", "@@TOK 123", "@@TOK 125", "@@EOS 259", "@@DONE 2 json_complete=1",
        ])

    def test_dead_end_releases_peers_and_requires_reset(self):
        for scenario in (0, 1, 2, 4, 5, 6):
            with self.subTest(scenario=scenario):
                lines = self.worker("J json_object", f"F {scenario}", "G 4", "J reset", "F 9",
                                    "R", "F 9", "G 2")
                prefill_failed = scenario in (0, 1, 5)
                prefix = [] if prefill_failed else ["@@FED 1 123", "@@TOK 123"]
                blocked = ["@@ERR needs_reset"] * (3 if prefill_failed else 2)
                self.assertEqual(lines, [
                    "@@OK", *prefix, "@@ERR json_dead_end", *blocked,
                    "@@OK", "@@FED 1 123", "@@TOK 123", "@@TOK 125", "@@DONE 2 json_complete=1",
                ])


if __name__ == "__main__":
    unittest.main()
