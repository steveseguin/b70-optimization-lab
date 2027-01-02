// b70_engine.cpp — Single-binary unified Xe2 SYCL/ESIMD GGUF engine CLI & persistent --serve worker.
// Supports ALL models in ONE executable:
//   - Inkling-2-Mini (inkling2 / inkling2_loop): native clean-room graphs for --model runs (Inkling2Graph: 1x/TP2/TP4 with
//     expert-sharded TP and DFlash-2, --vision image encoder, prefix cache files and snapshots; Inkling2WideGraph: up
//     to 32 sequences on one card). M9 retired the embedded Mega-Win #62 backend: its old entry points (ink_run /
//     ink_run_multi names, --inkling2-single / --inkling2-wide / -multi-bench, positional invocation, the legacy flag
//     and INK_SPLIT_PIPE) exit 2 with an explanation
//   - Qwen4-35B-A3B (qwen4exp): HC=4, lazy-mmap PLE, GDN+QSA, 256x8 MoE XMX, MTP 0..7 + adaptive, TP=1/2/4, wide B<=32
//   - Gemma 4 (gemma4), Qwen 3.5/3.6/3.8 (qwen35 / qwen35moe), Llama / Qwen2 / Qwen3 / Qwen3MoE / Phi3
// with native zero-dependency GGUF BPE tokenizer, FP16/Q8_0 KV, 1x/2x/4x TP, Xe2 XMX DPAS prefill, & wide batching.

// The CLI needs graph factories and GGUF metadata only. Leave dequantization
// to the model TUs, even when the build driver enables SYCL for all sources.
#define B70_GGUF_METADATA_ONLY
#include "../src/engine.hpp"
#include "../include/loaders/lora.hpp"   // --lora specs: the host part only, no device code
#undef B70_GGUF_METADATA_ONLY
#include "../include/runtime/deepseek41_speed_cone.hpp"
#include "../include/runtime/dsv41_ep_p2p_policy.hpp"   // SYCL-free (Issue #505)
#include "../src/models/model_factories.hpp"
#include "../src/models/qwen35_tap.hpp"   // SYCL-free (DUMP, A, SNAP, REWIND, CANVAS, TTS_*)
#include "../include/runtime/muse_df2_validate.hpp"   // pure-CPU DFlash-2 GGUF admission (shared host-only header)
#include "../src/models/qwen4_dflash2_host.hpp"
#include "../src/models/qwen4_wide_cache_api.hpp"
#include "../src/models/dsv41_wide_cache_api.hpp"
#include "../src/models/inkling2_wide_cache_api.hpp"
#include "../src/models/muse_wide_cache_api.hpp"
#include "../src/models/other_models_wide_cache_api.hpp"
#include "../include/runtime/muse_spec_policy.hpp"
#include "../include/runtime/muse_kv_layout.hpp"
#include "tp_p2p_ink_host.hpp"
#include "xe2_host_cache.hpp"
#include "b70_cli_args.hpp"
#include "serve_stdin_reader.hpp"
#include "tokenizer_pipe.hpp"
#include "platform.hpp"
#include "dense_prefix_ckpt.hpp"
#include "vision_shm_ring_consumer.hpp"
#include "ple_compat_check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <sys/stat.h>
#include <stdlib.h>   // setenv / unsetenv (POSIX), _putenv_s (Windows CRT)
#if defined(__linux__)
#include <unistd.h>
#endif

// Private CLI-to-factory handoffs (--vision paths, drafter paths) on every platform. Issue #417: the Windows build
// used to skip them, which silently dropped --vision. _putenv_s with an empty value deletes the variable.
static bool set_env_var(const char* key, const char* val) {
#ifdef _WIN32
    return ::_putenv_s(key, val) == 0;
#else
    return ::setenv(key, val, 1) == 0;
#endif
}
static void unset_env_var(const char* key) {
#ifdef _WIN32
    (void)::_putenv_s(key, "");
#else
    (void)::unsetenv(key);
#endif
}

// --draft for deepseek41 and LFM2.5 (DSpark) and muse-glimmer (DFlash-2): an existing, readable, non-empty regular file, checked before any weight loads.
static bool readable_nonempty_file(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path p(path);
    if (path.empty() || !std::filesystem::is_regular_file(p, ec) || ec) return false;
    const auto size = std::filesystem::file_size(p, ec);
    if (ec || size == 0) return false;
    std::ifstream f(p, std::ios::binary);
    return f.good();
}
// The files of a --token2wav directory (MiniCPM-o 5.5 token2wav-gguf).
static std::vector<std::string> token2wav_files(const std::string& dir) {
    std::vector<std::string> out;
    for (const char* name : {"encoder.gguf", "flow_extra.gguf", "flow_matching.gguf", "prompt_cache.gguf", "causal_hift.gguf"})
        out.push_back((std::filesystem::path(dir) / name).string());
    return out;
}

// "1,2,3" (empty items skipped): every item a decimal integer >= 0. Returns "" or the reason.
static std::string parse_csv_tokens(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!b70::cli::parse_int(item, v) || v < 0) return "'" + item + "' is not a token id";
        out.push_back(v);
    }
    return {};
}

// A serve reply never spans lines: newlines in an exception message become spaces.
using b70::tokenizer_pipe::one_line;

// Engine: b70::UniversalEngine or CliInklingEngine (same members and methods).
// Requests are checked completely before anything changes: a malformed or out-of-range request is answered
// "@@ERR bad_request <reason>" (W: "@@ERR bad_wide_args <reason>") and changes nothing. A failure inside the engine
// (an exception from a forward, prefill or reset) is answered "@@ERR failed <command>: <message>" (G after its @@TOK
// lines, instead of @@DONE) and leaves the sequence state unknown, so F, W, WM and G answer "@@ERR needs_reset" until an R
// succeeds. Tokenizer commands (bare V, E, D) never touch the engine.
// Wave-10B sampling: strict full-string number parsing for the S command and the CLI flags.
static bool parse_sampling_float(std::string_view s, float& out) {
    if (s.empty() || s.find('\0') != s.npos) return false;
    const std::string t(s);
    char* end = nullptr;
    errno = 0;
    const float v = std::strtof(t.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}
static bool parse_sampling_u64(std::string_view s, uint64_t& out) {
    if (s.empty() || s.size() > 20) return false;
    uint64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
        v = v * 10 + d;
    }
    out = v;
    return true;
}
// "S reset" or "S k=v ..." (temp, top_p, top_k, min_p, rep, rep_n, seed) on top of SamplingParams{}.
// Updates out only on success and returns the reason for a refusal.
static std::string parse_sampling_command(const std::vector<std::string_view>& fields, b70::sampler::SamplingParams& out) {
    b70::sampler::SamplingParams p{};
    if (fields.size() == 2 && fields[1] == "reset") {
        out = p;
        return {};
    }
    if (fields.size() < 2) return "S needs 'reset' or key=value pairs";
    for (size_t i = 1; i < fields.size(); ++i) {
        const std::string_view kv = fields[i];
        if (kv.find('\0') != kv.npos) return "embedded NUL in sampling parameter";
        const size_t eq = kv.find('=');
        if (eq == std::string_view::npos || eq == 0) return "expected key=value, got '" + std::string(kv) + "'";
        const std::string_view k = kv.substr(0, eq), v = kv.substr(eq + 1);
        bool ok = true;
        if (k == "temp") ok = parse_sampling_float(v, p.temperature);
        else if (k == "top_p") ok = parse_sampling_float(v, p.top_p);
        else if (k == "min_p") ok = parse_sampling_float(v, p.min_p);
        else if (k == "rep") ok = parse_sampling_float(v, p.repetition_penalty);
        else if (k == "top_k" || k == "rep_n") {
            ok = b70::cli::parse_int(v, k == "top_k" ? p.top_k : p.repetition_last_n);
        } else if (k == "seed") ok = parse_sampling_u64(v, p.seed);
        else return "unknown key '" + std::string(k) + "'";
        if (!ok) return "bad value for " + std::string(k) + ": '" + std::string(v) + "'";
    }
    std::string err = b70::sampler::validate_sampling_params(p);
    if (err.empty()) out = p;
    return err;
}

// Unlike the legacy CLI CSV syntax, a present stops= must contain a
// nonempty, exact list. An empty item must never silently select EOS/EOT.
static void set_json_command(const std::vector<std::string_view>& fields, b70::EngineJson& json) {
    if (fields.size() == 2 && fields[1] == "reset") {
        json.clear();
        return;
    }
    if (fields.size() < 2 || (fields[1] != "json_object" && fields[1] != "schema_hex"))
        throw std::invalid_argument("expected reset, json_object or schema_hex <hex>");
    const bool schema = fields[1] == "schema_hex";
    const size_t n = schema ? 3 : 2;
    if (fields.size() < n || fields.size() > n + 1)
        throw std::invalid_argument("wrong number of arguments");
    std::vector<int32_t> stops;
    if (fields.size() > n) {
        auto csv = fields[n];
        if (!csv.starts_with("stops=")) throw std::invalid_argument("expected stops=<csv>");
        csv.remove_prefix(6);
        for (;;) {
            const size_t comma = csv.find(',');
            const auto id = csv.substr(0, comma);
            int value = 0;
            if (!b70::cli::parse_int(id, value) || id.front() == '-')
                throw std::invalid_argument("invalid stop id");
            stops.push_back(value);
            if (comma == csv.npos) break;
            csv.remove_prefix(comma + 1);
        }
    }
    if (schema) {
        std::string text;
        if (!b70::tokenizer_pipe::hex_decode(fields[2], text))
            throw std::invalid_argument("invalid schema hex");
        json.json_schema_text(std::move(text), std::move(stops));
    } else {
        json.json_object(std::move(stops));
    }
}

// --dump-logits / --dump-hidden files: raw float32 in host byte order, no header.
static bool write_f32_file(const char* flag, const std::string& path, const std::vector<float>& values) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    f.close();
    if (!f) {
        std::fprintf(stderr, "ERROR: %s: cannot write %s\n", flag, path.c_str());
        return false;
    }
    std::fprintf(stderr, "[b70_engine] %s: wrote %zu float32 values to %s\n", flag, values.size(), path.c_str());
    return true;
}
static bool paths_refer_to_same_target(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    std::error_code ec;
    const std::filesystem::path pa(a), pb(b);
    if (std::filesystem::exists(pa, ec) && !ec && std::filesystem::exists(pb, ec) && !ec) {
        if (std::filesystem::equivalent(pa, pb, ec) && !ec) return true;
        ec.clear();
    }
    ec.clear();
    auto ca = std::filesystem::weakly_canonical(pa, ec);
    if (ec) { ec.clear(); ca = pa.lexically_normal(); }
    auto cb = std::filesystem::weakly_canonical(pb, ec);
    if (ec) { ec.clear(); cb = pb.lexically_normal(); }
    return ca == cb;
}
// Call between the prompt's last chunk and the first decode step, which replaces the row. False: reported on stderr.
template <class Engine>
static bool dump_prompt_tap(Engine& eng, const std::string& logits_path, const std::string& hidden_path) {
    if (logits_path.empty() && hidden_path.empty()) return true;
    b70::Qwen35TapInterface* tap = nullptr;
    if constexpr (requires { eng.graph; }) tap = dynamic_cast<b70::Qwen35TapInterface*>(eng.graph.get());
    if (!tap) {
        std::fprintf(stderr, "ERROR: --dump-logits / --dump-hidden need a qwen35 / qwen35moe / minicpmo5_5 / zyxt model\n");
        return false;
    }
    std::vector<float> logits, hidden;
    if (!logits_path.empty()) {
        logits.resize(tap->tap_vocab_size());
        if (!tap->copy_last_logits(logits.data(), logits.size())) {
            std::fprintf(stderr, "ERROR: --dump-logits: no raw logits for the last prompt row (sampling flags change "
                                 "them in place; use greedy decoding)\n");
            return false;
        }
    }
    if (!hidden_path.empty()) {
        hidden.resize(tap->tap_hidden_size());
        if (!tap->copy_last_hidden_state(hidden.data(), hidden.size())) {
            std::fprintf(stderr, "ERROR: --dump-hidden: no hidden state for the last prompt row\n");
            return false;
        }
    }
    if (!logits_path.empty() && !write_f32_file("--dump-logits", logits_path, logits)) return false;
    if (!hidden_path.empty() && !write_f32_file("--dump-hidden", hidden_path, hidden)) return false;
    return true;
}

#ifdef ARCANE_DYNAMIC_PACKS
// The DSO owns the concrete engine (including its private snapshots). Borrow
// its live fields so CLI cursor updates and the graph always see the same state.
class CliInklingEngine {
    using Ink = b70::NativeInklingEngine;
    using Rows = std::vector<int32_t>;

public:
    const arcane::PackV1* const active_pack_ = arcane::load_pack(arcane::Family::inkling2);

private:
    const arcane::InkOps* const ops = active_pack_->ink;
    std::unique_ptr<Ink, decltype(arcane::InkOps::destroy)> raw;
    static Ink* require_engine(Ink* engine) {
        if (!engine) throw std::runtime_error("Inkling pack returned a null engine");
        return engine;
    }

public:
    template <class... Args>
    explicit CliInklingEngine(Args&&... args)
        : raw(require_engine(ops->create(std::forward<Args>(args)...)), ops->destroy) {}
    CliInklingEngine(const CliInklingEngine&) = delete;
    CliInklingEngine& operator=(const CliInklingEngine&) = delete;

    b70::ModelConfig& cfg = raw->cfg;
    std::vector<int>& cards = raw->cards;
    std::vector<std::string>& pci_bdfs = raw->pci_bdfs;
    int& max_ctx = raw->max_ctx;
    int& wide_slots = raw->wide_slots;
    bool& q8_kv = raw->q8_kv;
    int& cur_pos = raw->cur_pos;
    b70::QualityMode& mode = raw->mode;
    bool& partial_sums = raw->partial_sums;
    std::unique_ptr<b70::ModelGraphBase>& graph = raw->graph;
    Ink::PrefillStats& last_prefill = raw->last_prefill;

    bool host_cache_active() const { return ops->host_cache_active(*raw); }
    void finish_request() { ops->finish_request(*raw); }
    bool is_picture(int32_t id) const { return ops->is_picture(*raw, id); }
    void add_picture(int key, int w, int h, const std::string& path, std::string& reply) {
        ops->add_picture(*raw, key, w, h, path, reply);
    }
    int image_test(const std::string& spec) { return ops->image_test(*raw, spec); }
    int32_t prefill(const Rows& tokens) { return ops->prefill(*raw, tokens); }
    int32_t feed(const Rows& tokens, size_t from) { return ops->feed(*raw, tokens, from); }
    std::string wide_request_error(const Rows& tokens, const Rows& slots, const Rows& pos) const {
        return ops->wide_request_error(*raw, tokens, slots, pos);
    }
    void decode_wide(const Rows& tokens, const Rows& slots, const Rows& pos, Rows& out) {
        ops->decode_wide(*raw, tokens, slots, pos, out);
    }
    void decode_wide_masked(const Rows& tokens, const Rows& slots, const Rows& pos,
                            const std::vector<uint8_t>& mask, Rows& out) {
        ops->decode_wide_masked(*raw, tokens, slots, pos, mask, out);
    }

    // Inline host methods only. All graph calls use the pack's virtual dispatch.
    const char* kv_name() const { return raw->kv_name(); }
    int mtp_draft_count() const { return raw->mtp_draft_count(); }
    bool mtp_is_adaptive() const { return raw->mtp_is_adaptive(); }
    const char* spec_kind() const { return raw->spec_kind(); }
    void set_spec_stats(bool on) { raw->set_spec_stats(on); }
    bool set_runtime_option(const std::string& key, int val) { return raw->set_runtime_option(key, val); }
    std::string quality_desc(const char* sep) const { return raw->quality_desc(sep); }
    std::string wire_desc(const char* sep) const { return raw->wire_desc(sep); }
    void reset() { raw->reset(); }
    int32_t forward_chunk(const int32_t* ids, int n, bool logits) { return raw->forward_chunk(ids, n, logits); }
    int32_t decode_step(int32_t tok) { return raw->decode_step(tok); }
    void decode_step_mtp(int32_t tok, int n, Rows& out, int* drafted, int* accepted, const Rows* stops) {
        raw->decode_step_mtp(tok, n, out, drafted, accepted, stops);
    }
};
#else
using CliInklingEngine = b70::NativeInklingEngine;
#endif

#ifndef B70_XE_LPG
// Effective KV label shared by the Inkling graph, handshake and benchmark reports. Q4 is opt-in via
// B70_INK_WIDE_KV_Q4=1 on non-LPG wide Q8 KV only (lossless and explicit --kv f16 keep q8_kv == false).
static const char* ink_kv_fmt_name(bool q8_kv, bool q4_kv) noexcept {
    return q4_kv ? "q4" : (q8_kv ? "q8_0" : "f16");
}
static bool ink_wide_q4_kv_env(bool q8_kv) {
    const char* flag = std::getenv("B70_INK_WIDE_KV_Q4");
    return q8_kv && flag && std::string_view(flag) == "1";
}
#endif

static bool serve_host_cache_active(const b70::UniversalEngine& eng) {
    if (!eng.graph) return false;
    if constexpr (requires { eng.graph->supports_host_cache(); }) {
        const int ov = eng.graph->supports_host_cache();
        if (ov >= 0) return ov != 0;
    }
    return eng.graph->supports_host_prefill() && b70::parse_host_cache_env(eng.wide_slots, true).enabled;
}

// Wave-P0: cancel=1 only where every single-sequence prefill path polls cancel_requested() between chunks. Elsewhere an
// X would wait for the whole prompt, so the loop ignores it (cancel=0).
template <class Engine>
static bool serve_cancel_ok(const Engine& eng) {
    if constexpr (!std::is_same_v<Engine, b70::UniversalEngine>) {
        return false;   // native Inkling-2 runs its own prefill
    } else {
        const std::string& arch = eng.cfg.arch;
        auto is = [&](std::initializer_list<const char*> names) {
            return std::any_of(names.begin(), names.end(), [&](const char* a) { return arch == a; });
        };
        if (is({"qwen4exp", "deepseek41", "deepseek2", "glm4moelite"})) return false;
        if (!eng.graph->supports_host_prefill()) return true;   // UniversalEngine::prefill's own loop
        if (is({"lfm2", "lfm2moe", "lfm3"})) return !eng.graph->supports_vision();   // its picture loop does not poll
        return is({"qwen35", "qwen35moe", "minicpmo5_5", "zyxt", "muse-glimmer", "gemma4", "nemochonk",
                   "llama", "qwen2", "qwen3", "phi3", "mistral3", "qwen3moe", "minicpm5"});   // the last seven: DenseGraph
    }
}

// KP may append with forward_chunk() directly only where a prefill chunk needs no graph state of its own. On TP, Dense
// and MLA-MoE send a one-row chunk over the decode wire (BF16) unless their prefill_tokens() marks it as prefill.
template <class Engine>
static bool serve_append_ok(const Engine& eng) {
    const std::string& arch = eng.cfg.arch;
    return eng.cards.size() == 1 || b70::is_qwen35_family_arch(arch) || arch == "muse-glimmer";
}

// Pictures and audio may be part of the appended rows where forward_chunk() alone checks, places and marks them. Only
// Qwen35Graph::run_trunk is known to: it refuses an unloaded or stale row before that chunk changes anything.
template <class Engine>
static bool serve_append_pictures_ok(const Engine& eng) {
    return b70::is_qwen35_family_arch(eng.cfg.arch);
}

static const char* engine_kv_name(const b70::UniversalEngine& eng) { return eng.kv_name(); }
static const char* engine_kv_name(const CliInklingEngine& eng) {
#ifdef B70_XE_LPG
    return eng.kv_name();
#elif defined(ARCANE_DYNAMIC_PACKS)
    return ink_kv_fmt_name(eng.q8_kv, ink_wide_q4_kv_env(eng.q8_kv));
#else
    return b70::inkling2_kv_name(eng.graph.get(), eng.q8_kv);
#endif
}

static std::string engine_actual_kv_layout(const b70::UniversalEngine& eng) { return eng.actual_kv_layout(); }
static std::string engine_actual_kv_layout(const CliInklingEngine& eng) { return engine_kv_name(eng); }
template <class Engine>
static std::string engine_actual_kv_layout(const Engine& eng) {
    if constexpr (requires { eng.actual_kv_layout(); }) return eng.actual_kv_layout();
    else return engine_kv_name(eng);
}
static std::string engine_actual_kv_scale(const b70::UniversalEngine& eng) { return eng.actual_kv_scale(); }
static std::string engine_actual_kv_scale(const CliInklingEngine&) { return {}; }
template <class Engine>
static std::string engine_actual_kv_scale(const Engine& eng) {
    if constexpr (requires { eng.actual_kv_scale(); }) return eng.actual_kv_scale();
    else return {};
}

static bool serve_host_cache_active(const CliInklingEngine& eng) {
    return eng.host_cache_active();
}

#if defined(ARCANE_DYNAMIC_PACKS) && defined(__GNUC__) && !defined(_WIN32)
namespace b70 {
// In dynamic-pack builds other_models_tu.o lives in libarcane_other.so, not in the host executable.
// The weak reference lets the host link on its own; static builds bind the strong definition.
bool check_capped_vram_min_kv(const ModelConfig& cfg, const std::vector<int>& cards, bool q8_kv, bool fp4_kv,
                              const std::vector<size_t>& graph_min_uncommitted_kv_per_rank)
    __attribute__((weak));
}
#endif

// Load-time guard for simulated smaller cards (B70_VRAM_CAP_MIB), implemented in other_models_tu.cpp so this
// TU stays device-API-free. Fail closed before @@READY when any capped card cannot fit ~256 tokens of KV.
static bool check_capped_vram_min_kv_for_engine(const b70::UniversalEngine& eng) {
    const char* raw = std::getenv("B70_VRAM_CAP_MIB");
    if (!raw || !*raw) return true;   // normal non-capped loads are untouched
#if defined(ARCANE_DYNAMIC_PACKS) && defined(__GNUC__) && !defined(_WIN32)
    if (!b70::check_capped_vram_min_kv) {
        std::fprintf(stderr,
                     "[b70_engine] FATAL: B70_VRAM_CAP_MIB load-time check unavailable with dynamic packs; use static "
                     "arcane binary or unset B70_VRAM_CAP_MIB\n");
        return false;
    }
#endif
    std::vector<size_t> min_uncommitted(eng.cards.size(), std::numeric_limits<size_t>::max());
    if (eng.graph) {
        for (size_t r = 0; r < eng.cards.size(); ++r)
            min_uncommitted[r] = eng.graph->min_uncommitted_kv_bytes_per_rank(r);
    }
    return b70::check_capped_vram_min_kv(eng.cfg, eng.cards, eng.q8_kv, eng.fp4_kv, min_uncommitted);
}
#ifndef B70_XE_LPG
static bool check_capped_vram_min_kv_for_engine(const CliInklingEngine& eng) {
    const char* raw = std::getenv("B70_VRAM_CAP_MIB");
    if (!raw || !*raw) return true;
#if defined(ARCANE_DYNAMIC_PACKS) && defined(__GNUC__) && !defined(_WIN32)
    if (!b70::check_capped_vram_min_kv) {
        std::fprintf(stderr,
                     "[b70_engine] FATAL: B70_VRAM_CAP_MIB load-time check unavailable with dynamic packs; use static "
                     "arcane binary or unset B70_VRAM_CAP_MIB\n");
        return false;
    }
#endif
    return b70::check_capped_vram_min_kv(eng.cfg, eng.cards, eng.q8_kv, false, {});
}
#endif

// Wave-18N (Issue #416): the --prefix-cache-dir session of a UniversalEngine worker, or nullptr with the reason on
// stderr (@@CAP prefix_ckpt=0) when this model or launch cannot resume exactly.
static std::unique_ptr<b70::pckpt::Session> open_prefix_ckpt(b70::UniversalEngine& eng, const b70::GGUFTokenizer* tok,
                                                             const std::string& model_path, const std::string& dir,
                                                             uint64_t max_bytes) {
    namespace pc = b70::pckpt;
    auto off = [](const std::string& why) -> std::unique_ptr<pc::Session> {
        std::fprintf(stderr, "[b70_engine] prefix checkpoints off (prefix_ckpt=0): %s\n", why.c_str());
        return nullptr;
    };
    if (!eng.graph) return off("no graph");
    if (eng.cards.size() != 1) return off("they need one card");
    if (eng.wide_slots != 1) return off("they need --slots 1");
    if (eng.q8_kv) return off("they need FP16 KV");
    if (eng.mode != b70::QualityMode::Lossless) return off("they need --mode lossless");
    if (eng.cfg.expert_count != 0) return off("they need a dense model (no experts)");
    if (eng.graph->supports_vision()) return off("they are not available with an image encoder");
    if (eng.mtp_draft_count() != 0) return off("they need drafting and prompt lookup off");
    if (!eng.has_weights_digest)
        return off("cannot digest loaded weights: " +
                   (eng.weights_digest_err.empty() ? std::string("not computed for this launch") : eng.weights_digest_err));
    pc::Identity id;
    id.weights.total_bytes = eng.weights_total_bytes;
    id.weights.shard_count = eng.weights_shard_count;
    id.weights.full_digest = eng.weights_full_digest;
    pc::set_model_fields(id.weights, eng.cfg);
    if (tok) {
        id.tokenizer.has_tokenizer = 1;
        id.tokenizer.tokenizer = pc::tokenizer_digest(*tok);
    }
    id.tokenizer.has_gguf_meta = pc::gguf_metadata_digest(model_path, id.tokenizer.gguf_meta) ? 1 : 0;
    std::string why;
#ifdef ARCANE_DYNAMIC_PACKS
    if (eng.active_pack_->family != arcane::Family::other_models) return off("requires a Dense graph");
    auto ops = eng.active_pack_->make_dense_graph_ops(*eng.graph, why);
#else
    auto ops = pc::make_dense_graph_ops(*eng.graph, why);
#endif
    if (!ops) return off(why);
    auto session = std::make_unique<pc::Session>(pc::StoreConfig{dir, max_bytes}, std::move(id), std::move(ops));
    std::fprintf(stderr, "[b70_engine] prefix checkpoints on: dir=%s max_bytes=%llu (PC save|load|delete <id>, PC purge)\n",
                 dir.c_str(), static_cast<unsigned long long>(max_bytes));
    return session;
}

static std::string parse_wide_tokens(std::string_view rest, int vocab_limit, std::vector<int32_t>& toks,
                                     size_t max_count = 0) {
    if (rest.empty()) return "empty token list";
    for (;;) {
        const size_t comma = rest.find(',');
        const std::string_view item = rest.substr(0, comma);
        int t = -1;
        if (!b70::cli::parse_int(item, t) || t < 0 || t >= vocab_limit)
            return "'" + std::string(item) + "' is not a token id";
        if (max_count > 0 && toks.size() >= max_count)
            return "too many entries (max " + std::to_string(max_count) + ")";
        toks.push_back(t);
        if (comma == std::string_view::npos) return {};
        rest.remove_prefix(comma + 1);
        if (rest.empty()) return "trailing comma in token list";
    }
}

// One chunk of WCB. The tokens are separate from b70::SlotPrefillItem, which only points at them.
struct WcbChunk {
    int slot = -1, pos0 = -1, want = -1;
    std::vector<int32_t> toks;
};
// "WCB <S> <slot>:<pos0>:<want>:<tok,tok,...> x S": distinct slots, at most max_rows tokens in all. "" or the reason.
static std::string parse_wcb_fields(const std::vector<std::string_view>& fields, int slots, int ctx, int vocab_limit, int max_rows,
                                    std::vector<WcbChunk>& out) {
    int S = 0;
    if (fields.size() < 2 || !b70::cli::parse_int(fields[1], S) || S < 1 || S > slots)
        return "WCB batch size must be 1.." + std::to_string(slots);
    if (fields.size() != 2 + static_cast<size_t>(S))
        return "WCB expects " + std::to_string(S) + " <slot>:<pos0>:<0|1>:<tok,tok,...> chunks";
    std::vector<WcbChunk> chunks;
    chunks.reserve(static_cast<size_t>(S));
    std::vector<bool> seen(static_cast<size_t>(slots));
    size_t rows = 0;
    for (size_t i = 2; i < fields.size(); ++i) {
        const std::string_view f = fields[i];
        const size_t c1 = f.find(':');
        const size_t c2 = c1 == std::string_view::npos ? c1 : f.find(':', c1 + 1);
        const size_t c3 = c2 == std::string_view::npos ? c2 : f.find(':', c2 + 1);
        WcbChunk c;
        if (c3 == std::string_view::npos || !b70::cli::parse_int(f.substr(0, c1), c.slot) ||
            !b70::cli::parse_int(f.substr(c1 + 1, c2 - c1 - 1), c.pos0) ||
            !b70::cli::parse_int(f.substr(c2 + 1, c3 - c2 - 1), c.want) || (c.want != 0 && c.want != 1))
            return "WCB expects <slot>:<pos0>:<0|1>:<tok,tok,...>";
        if (c.slot < 0 || c.slot >= slots) return "slot " + std::to_string(c.slot) + " is out of range";
        if (seen[static_cast<size_t>(c.slot)]) return "slot " + std::to_string(c.slot) + " is listed twice";
        seen[static_cast<size_t>(c.slot)] = true;
        const size_t budget = static_cast<size_t>(std::max(0, max_rows));
        if (rows >= budget) return "WCB takes at most " + std::to_string(max_rows) + " tokens in all";
        if (std::string err = parse_wide_tokens(f.substr(c3 + 1), vocab_limit, c.toks, budget - rows); !err.empty()) {
            if (err.starts_with("too many entries"))
                return "WCB takes at most " + std::to_string(max_rows) + " tokens in all";
            return err;
        }
        if (c.pos0 < 0 || static_cast<int64_t>(c.pos0) + static_cast<int64_t>(c.toks.size()) > static_cast<int64_t>(ctx))
            return "rows exceed the context";
        rows += c.toks.size();
        chunks.push_back(std::move(c));
    }
    out = std::move(chunks);
    return {};
}

// prefix_ckpt (Wave-18N): the PC command session, UniversalEngine only; every other engine answers no_prefix_ckpt.
template <class Engine>
static void run_serve_loop(Engine& eng, const b70::GGUFTokenizer* tok,
                           b70::pckpt::Session* prefix_ckpt = nullptr, const char* ep_p2p = nullptr,
                           const std::vector<std::string>& protected_paths = {},
                           bool minicpmo_vision_ok = false) {
    // One worker per loaded model. Finish tokenizer validation before @@CAP,
    // outside any TP work, even when the graph supports constrained heads.
    // Built again for the new graph after UNPARK, and never used while the model is parked.
    std::optional<b70::EngineJson> json_state(std::in_place, *eng.graph, eng.cfg, tok);
    // g2=1 stays first for older parsers. sampling=1 only when this graph honours non-greedy S.
    // Wave-14A (#128): wide_mask=1 -> WN accepted (any wide graph; the default ignores the mask), slot_chunk=1 ->
    // WC accepted. Older parsers ignore unknown k=v tokens.
    // #242 P0-2: wc_batch=1 -> WCB accepted (Gemma 4 on one card). Printed only when it is, so other workers' line is unchanged.
    // Wave-18N (#416): prefix_ckpt=1 -> PC save|load|delete <id> and PC purge (--prefix-cache-dir Dense workers).
    // Wave-P0: cancel=1 -> `X` cancels the commands received before it (@@FED ... cancelled=1, @@DONE ...
    // reason=cancelled for G2), and `KP <tok> ...` is an F of the whole prompt that keeps a live prefix. cancel=0 ->
    // `X` is read and ignored, without a reply.
    const bool cancel_ok = serve_cancel_ok(eng);
    const bool wide_ok = eng.graph->supports_wide_batch() && eng.wide_slots > 1;
    // The Xe-LPG worker excludes these model bridges.
    auto wide_cache_ok = [&]() {
#ifdef ARCANE_DYNAMIC_PACKS
        if (!wide_ok || !eng.graph->supports_slot_prefill()) return false;
        const auto& pack = *eng.active_pack_;
        switch (pack.family) {
            case arcane::Family::qwen4: return pack.qwen4_supports_wide_prefix_cache(eng.graph.get());
            case arcane::Family::mla_moe: return pack.dsv41_supports_wide_prefix_cache(eng.graph.get());
            case arcane::Family::inkling2: return pack.inkling2_supports_wide_prefix_cache(eng.graph.get());
            default: return false;
        }
#elif !defined(B70_XE_LPG)
        if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)
            return wide_ok && eng.graph->supports_slot_prefill() &&
                   (b70::qwen4_supports_wide_prefix_cache(eng.graph.get()) ||
                    b70::dsv41_supports_wide_prefix_cache(eng.graph.get()) ||
                    b70::muse_supports_wide_prefix_cache(eng.graph.get()) ||
                    b70::other_supports_wide_prefix_cache(eng.graph.get()));
        else if constexpr (std::is_same_v<Engine, CliInklingEngine>)
            return wide_ok && eng.graph->supports_slot_prefill() &&
                   b70::inkling2_supports_wide_prefix_cache(eng.graph.get());
#endif
        return false;
    };
    // Wave-P1B: wide_sampling=1 -> `WS <slot> reset|k=v ...` sets the sampling of one slot for WC, W and WN. Muse only, and not through
    // the pack ABI, which has no hook for it.
    auto wide_sampling_ok = [&]() {
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
        if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)
            return wide_ok && b70::muse_supports_wide_sampling(eng.graph.get());
#endif
        return false;
    };
    // Wave-P2A: fork_kv=1 -> `FK <src> <n_pos> <dst,dst,...>` copies the first n_pos K/V rows of one slot to 1..16 others, which then go
    // on at n_pos (one prompt, many translations). Dense and Gemma 4 on one card. B70_OTHER_FORK_KV=0 turns it off.
    auto fork_kv_ok = [&]() {
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
        if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)
            return wide_ok && b70::other_supports_fork_slot_kv(eng.graph.get());
#endif
        return false;
    };
    // Wave-10B (K1 phase 2): prefill_slice=1 -> `WCS <slot> <pos0> <0|1> <tok,tok,...>` runs the next B70_PREFILL_LAYER_SLICE layers of that
    // WC chunk, and `WCA` drops it. W / WN / WM on other slots may come between two WCS. Gemma 4 without per-layer embeddings or an image
    // encoder, and Qwen4 without a drafter, on one card. Printed only when it is on, so other workers' line is unchanged.
    auto prefill_slice_ok = [&]() {
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
        if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)
            return wide_ok && (b70::other_supports_prefill_slice(eng.graph.get()) || b70::qwen4_supports_prefill_slice(eng.graph.get()));
#endif
        return false;
    };
    // Between the first WCS of a chunk and its last one or WCA. F, KP, G, G2, S and J are refused meanwhile, and R drops the chunk.
    auto has_active_prefill_slice = [&]() {
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
        if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)
            return wide_ok && (b70::other_has_active_prefill_slice(eng.graph.get()) || b70::qwen4_has_active_prefill_slice(eng.graph.get()));
#endif
        return false;
    };
    constexpr const char* slice_busy = "a sliced prompt chunk (WCS) is under way: finish it or send WCA first";
    // Wave-H1B: park=1 -> `PARK` copies the weights to anonymous RAM and empties the card, "@@PARKOK <bytes> <ms>"; `UNPARK` brings the
    // model back without reading the disk, "@@UNPARKOK <ms>". In between only UNPARK and Q work, the rest answers "@@ERR parked".
    // DenseGraph on one card. B70_OTHER_PARK=0 turns it off.
    auto park_ok = [&]() {
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
        if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)
            return prefix_ckpt == nullptr && b70::other_supports_park(eng.graph.get());
#endif
        return false;
    };
    // Wave-36 (#641): WC takes <future_tokens>, and DeepSeek-V4.1 skips the blocks a cold prompt does not need yet.
    const auto env_is_zero = [](const char* name) {
        const char* v = std::getenv(name);
        return v && std::strcmp(v, "0") == 0;
    };
    const bool wide_cone_ok = wide_ok && eng.graph->supports_slot_prefill() && eng.cfg.arch == "deepseek41" &&
                              b70::env_flag("B70_DSV41_CAUSAL_CONE_PREFILL", true) &&
                              !env_is_zero("B70_DSV41_WIDE_CONE");
    const bool video_ok = eng.graph->supports_video();
    const auto* audio_cap = dynamic_cast<const b70::Qwen35AudioInterface*>(eng.graph.get());
    const auto* tts_cap = dynamic_cast<const b70::Qwen35TtsInterface*>(eng.graph.get());
    const auto* duplex_cap = dynamic_cast<const b70::Qwen35DuplexInterface*>(eng.graph.get());
    b70::pckpt::Session* ckpt = nullptr;
    if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) ckpt = prefix_ckpt;
    else (void)prefix_ckpt;
    const bool minicpmo_max_slices_cap = minicpmo_vision_ok && eng.graph->supports_vision();
    const bool shm_ring_cap =
        eng.graph->supports_vision() &&
        (b70::is_qwen35_family_arch(eng.cfg.arch) || eng.cfg.arch == "qwen4exp");
    const bool kp_only_cap = !cancel_ok && [&] {
        if constexpr (requires(Engine& e, const std::vector<int32_t>& t, int32_t& o) { e.try_prefill_keep_prefix(t, o); })
            return true;
        else
            return false;
    }();
    std::optional<b70::vision_shm::VisionShmRingConsumer> vision_shm_ring;
    std::printf("@@CAP g2=1 sampling=%d host_cache=%d vision=%d wide_mask=%d slot_chunk=%d wide_cache=%d lookup=%d video=%d json_schema=%d"
                " prefix_ckpt=%d wide_cone=%d cancel=%d wide_sampling=%d fork_kv=%d park=%d audio=%d"
                " tts=%d token2wav=%d duplex=%d kv_layout=1 shm_ring=%d%s%s%s%s%s\n",
                eng.graph->supports_sampling() ? 1 : 0, serve_host_cache_active(eng) && !(tts_cap && tts_cap->supports_tts()) ? 1 : 0,
                eng.graph->supports_vision() ? 1 : 0, wide_ok ? 1 : 0,
                (wide_ok && eng.graph->supports_slot_prefill()) ? 1 : 0, wide_cache_ok() ? 1 : 0,
                (eng.wide_slots == 1 && eng.graph->supports_prompt_lookup()) ? 1 : 0, video_ok ? 1 : 0,
                json_state->supported() ? 1 : 0, ckpt ? 1 : 0, wide_cone_ok ? 1 : 0, cancel_ok ? 1 : 0,
                wide_sampling_ok() ? 1 : 0, fork_kv_ok() ? 1 : 0, park_ok() ? 1 : 0,
                audio_cap && audio_cap->supports_audio() ? 1 : 0,
                tts_cap && tts_cap->supports_tts() ? 1 : 0, tts_cap && tts_cap->supports_token2wav() ? 1 : 0,
                duplex_cap && duplex_cap->supports_duplex() ? 1 : 0,
                shm_ring_cap ? 1 : 0,
                minicpmo_max_slices_cap ? " vision_chunks=1 vision_framing=minicpmo5 max_slice_nums=1 exact_slice_cache=1" : "",
                wide_ok && eng.graph->supports_prefill_slots_batch() ? " wc_batch=1" : "",   // #242 P0-2: WCB accepted
                prefill_slice_ok() ? " prefill_slice=1" : "",
                kp_only_cap ? " keep_prefix=1" : "",
                b70::format_pci_bdfs_cap(eng.pci_bdfs).c_str());
    // mtp= stays the speculative draft depth (blk.40 MTP or DFlash-2 --spec); spec= names which one.
    // Wave-8E: kv=f16|q8_0|q4 plus mode=lossless|balanced|speed (speed adds topk=<k> delta=<d>).
    // Wave-2AO (#714): kv_layout= (and optional kv_scale=) report the loaded graph's actual KV layout
    // separately from legacy requested/engine-level kv=.
    const bool wide_mtp_session = eng.graph->supports_wide_mtp();
    const bool wide_df2 = wide_mtp_session && std::string_view(eng.spec_kind()) == "dflash2";
    const char* kv_str = engine_kv_name(eng);
    const std::string kv_layout_str = engine_actual_kv_layout(eng);
    const std::string kv_scale_str = engine_actual_kv_scale(eng);
    std::printf("@@READY arch=%s ctx=%d kv=%s kv_layout=%s",
                eng.cfg.arch.c_str(), eng.max_ctx, kv_str, kv_layout_str.c_str());
    if (!kv_scale_str.empty()) std::printf(" kv_scale=%s", kv_scale_str.c_str());
    std::printf(" vocab=%d eos=%d tp=%zu slots=%d mtp=%d mtp_adaptive=%d tok=%d spec=%s wide_mtp=%d",
                eng.cfg.vocab_size, eng.cfg.eos_id, eng.cards.size(), eng.wide_slots,
                eng.mtp_draft_count(), eng.mtp_is_adaptive() ? 1 : 0, tok ? 1 : 0, eng.spec_kind(), int(wide_mtp_session));
    if (wide_df2) std::printf(" wide_df2_prefill_window=%d", b70::qdf2::WIN);
    const char* native_chat = tok ? tok->native_text_chat_family() : nullptr;
    if (native_chat) std::printf(" native_text_chat=%s", native_chat);
    if (ep_p2p) std::printf(" ep_p2p=%s", ep_p2p);
    std::printf(" %s%s\n", eng.quality_desc(" ").c_str(), eng.wire_desc(" ").c_str());
    std::fflush(stdout);

    const int vocab_limit = eng.cfg.vocab_size > 0 ? eng.cfg.vocab_size : std::numeric_limits<int>::max();
    int32_t pending_tok = -1;
    bool needs_reset = false;
    bool prompt_tap_ready = false;
    // Token ids behind KV rows [0, cur_pos); empty with cur_pos > 0 after a wide command, which KP answers with a reset.
    std::vector<int32_t> live_tokens;
    // Wave-75M4B2, MiniCPM-o speech. The Talker reads every text token fed since R or REWIND with its Thinker hidden row,
    // collected by F, KP and G while a Talker is loaded. TTS_UNIT does not consume them, and TTS_RESET keeps them.
    // More rows than the Talker's own context can never be spoken: they are dropped, and TTS_UNIT then refuses.
    constexpr size_t tts_max_rows = 4096;
    constexpr int32_t tts_text_vocab = 248144;   // the Talker's text table: no picture or audio row ids, no padding ids
    std::vector<int32_t> tts_turn_tokens;
    std::vector<float> tts_turn_hidden;          // [tts_turn_tokens.size(), tap_hidden_size()]
    bool tts_turn_overflow = false;
    std::vector<float> tts_turn_pcm;             // 24 kHz samples of the current token2wav turn
    bool tts_has_codes = false;
    bool tts_wav_finalized = false;
    bool tts_failed = false;                     // a speech command died half way: only TTS_RESET repairs that
    std::array<std::vector<int32_t>, 4> snap_live_tokens;   // live_tokens at SNAP <slot>
    auto clear_tts_turn = [&] {
        tts_turn_tokens.clear();
        tts_turn_hidden.clear();
        tts_turn_overflow = false;
    };
    auto clear_snaps = [&] { for (auto& tokens : snap_live_tokens) std::vector<int32_t>().swap(tokens); };
    auto tts_of = [&]() { return dynamic_cast<b70::Qwen35TtsInterface*>(eng.graph.get()); };
    auto duplex_of = [&]() { return dynamic_cast<b70::Qwen35DuplexInterface*>(eng.graph.get()); };
    // Attaches the hidden-state sink for one F, KP or G, and detaches it on every way out. Off without a Talker.
    struct HiddenCapture {
        b70::Qwen35TapInterface* tap = nullptr;
        std::vector<float> chunk;       // the graph replaces it with the rows of each forward
        std::vector<int32_t> tokens;    // collected, not yet committed
        std::vector<float> hidden;
        HiddenCapture(b70::Qwen35TtsInterface* tts, b70::Qwen35TapInterface* t) {
            if (tts && tts->supports_tts() && t) (tap = t)->set_hidden_state_sink(&chunk);
        }
        ~HiddenCapture() { if (tap) tap->set_hidden_state_sink(nullptr); }
        HiddenCapture(const HiddenCapture&) = delete;
        HiddenCapture& operator=(const HiddenCapture&) = delete;
        explicit operator bool() const noexcept { return tap != nullptr; }
        void collect(const int32_t* fed, size_t n) {
            const size_t width = tap->tap_hidden_size();
            const auto spoken = [](int32_t t) { return t >= 0 && t < tts_text_vocab; };
            // The graph gives a row for every token fed, or, packed, for the ones the Talker reads.
            const size_t kept = static_cast<size_t>(std::count_if(fed, fed + n, spoken));
            const bool packed = chunk.size() == kept * width;
            if (!packed && chunk.size() != n * width)
                throw std::runtime_error("TTS: the hidden rows do not match the tokens fed");
            size_t next_packed = 0;
            for (size_t i = 0; i < n && tokens.size() <= tts_max_rows; ++i) {
                if (!spoken(fed[i])) continue;
                const size_t row = packed ? next_packed++ : i;
                tokens.push_back(fed[i]);
                hidden.insert(hidden.end(), chunk.begin() + static_cast<std::ptrdiff_t>(row * width),
                              chunk.begin() + static_cast<std::ptrdiff_t>((row + 1) * width));
            }
        }
    };
    auto commit_capture = [&](HiddenCapture& capture) {
        if (tts_turn_overflow || tts_turn_tokens.size() + capture.tokens.size() > tts_max_rows) {
            clear_tts_turn();
            tts_turn_overflow = true;
        } else {
            tts_turn_tokens.reserve(tts_turn_tokens.size() + capture.tokens.size());
            tts_turn_hidden.reserve(tts_turn_hidden.size() + capture.hidden.size());
            tts_turn_tokens.insert(tts_turn_tokens.end(), capture.tokens.begin(), capture.tokens.end());
            tts_turn_hidden.insert(tts_turn_hidden.end(), capture.hidden.begin(), capture.hidden.end());
        }
        capture.tokens.clear();
        capture.hidden.clear();
    };
    // The slice cache session of this worker (`O slice_cache_session <n>`), kept across R. 0 turns the cache off.
    uint64_t vision_slice_cache_session_id = 1;
    // The optional trailing fields of I and IS, each at most once, in any order: max_slices=1..9 and slice_cache=0|1.
    // Returns what is wrong with them, or nullptr.
    auto parse_vision_options = [&](const auto& fields, size_t first, int& max_slices, bool& slice_cache) -> const char* {
        bool has_max_slices = false, has_slice_cache = false;
        for (size_t i = first; i < fields.size(); ++i) {
            if (b70::parse_vision_i_command_max_slices(fields[i], max_slices)) {
                if (has_max_slices) return "duplicate max_slices";
                has_max_slices = true;
            } else if (b70::parse_vision_i_command_slice_cache(fields[i], slice_cache)) {
                if (has_slice_cache) return "duplicate slice_cache";
                has_slice_cache = true;
            } else {
                return "max_slices must be an integer in 1..9 (max_slices=N), slice_cache must be 0 or 1 (slice_cache=0|1)";
            }
        }
        if (max_slices != 9 && !minicpmo_max_slices_cap)
            return "max_slices < 9 requires minicpmo5 vision (max_slice_nums=1)";
        if (slice_cache && !minicpmo_max_slices_cap)
            return "slice_cache=1 requires minicpmo5 vision (exact_slice_cache=1)";
        return nullptr;
    };
    std::atomic<bool> active_cancel{false};
    struct CancelFlagGuard {
        Engine& eng;
        ~CancelFlagGuard() { if (eng.graph) eng.graph->set_cancel_flag(nullptr); }   // no graph while parked
    } cancel_flag_guard{eng};
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
    // The parked weights. Freed by UNPARK, or with this loop: Q, EOF or an exception.
    struct FreeParked {
        void operator()(b70::ParkedDenseHandle* h) const noexcept {
            if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) b70::other_park_destroy(h);
            else (void)h;
        }
    };
    std::unique_ptr<b70::ParkedDenseHandle, FreeParked> parked_handle;
#endif
    if (cancel_ok) eng.graph->set_cancel_flag(&active_cancel);
    b70::serve::ServeStdinReader reader(b70::serve::ServeStdinReader::ProcessStdin{}, &active_cancel);
    auto is_cancelled = [&] { return cancel_ok && active_cancel.load(std::memory_order_acquire); };
    std::string line;
    while (reader.pop(line)) {
        struct ActiveCommand {
            b70::serve::ServeStdinReader& reader;
            ~ActiveCommand() { reader.clear_active(); }
        } active_command{reader};
        auto fields = b70::cli::split_fields(line);
        if (fields.empty()) continue;
        const std::string cmd(fields[0]);
        if (cmd != "DUMP" && cmd != "I" && cmd != "IS" && cmd != "A" && cmd != "D" && cmd != "E")
            prompt_tap_ready = false;
        auto reply = [](const std::string& text) {
            std::printf("%s\n", text.c_str());
            std::fflush(stdout);
        };
        auto failed = [&](const std::exception& e) {
            // As b70::PrefillSliceRefused: a sliced Qwen4 chunk (WCS) is under way in this slot, and nothing has changed.
            if (dynamic_cast<const std::invalid_argument*>(&e) && std::string_view(e.what()).starts_with(b70::kQwen4ActiveSliceText)) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));
                return;
            }
            needs_reset = true;
            pending_tok = -1;
            live_tokens.clear();
            // Graphs propagate sampler failures after aborting/joining TP
            // peers. No worker barrier is live at this command boundary.
            if (dynamic_cast<const b70::sampler::JsonDeadEnd*>(&e))
                reply("@@ERR json_dead_end");
            else
                reply("@@ERR failed " + cmd + ": " + one_line(e.what()));
        };
        if (cmd == "Q") {
            live_tokens.clear();
            if (eng.graph) {
                try { eng.reset(); } catch (...) {}
            }
            reply("@@BYE");
            break;
        } else if (!eng.graph && cmd != "UNPARK") {
            reply("@@ERR parked");   // before anything below looks at the graph
        } else if (cmd == "PARK" || cmd == "UNPARK") {
            if (fields.size() != 1) {
                reply("@@ERR bad_request " + cmd + " takes no arguments");
                continue;
            }
            if (eng.graph) {
                if (cmd == "UNPARK") {
                    reply("@@ERR not_parked");
                    continue;
                }
                if (!park_ok()) {
                    reply("@@ERR no_park");
                    continue;
                }
                if (needs_reset) {   // the card may have failed: do not keep what it holds
                    reply("@@ERR needs_reset");
                    continue;
                }
                if (json_state->active()) {
                    reply("@@ERR bad_sampling structured output is active: J reset before PARK");
                    continue;
                }
            }
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
            if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {
                const auto t0 = std::chrono::steady_clock::now();
                auto ms_since = [&] {
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
                if (cmd == "PARK") {
                    // PARK drops every sequence and the host prefix cache. If the copy fails, the graph is as before.
                    size_t bytes = 0;
                    try {
                        b70::ParkedDenseHandle* raw = nullptr;
                        if (!b70::other_park_dense_weights(eng.graph.get(), &raw, &bytes)) {
                            reply("@@ERR no_park");
                            continue;
                        }
                        parked_handle.reset(raw);
                    } catch (const std::exception& e) {
                        reply("@@ERR failed PARK: " + one_line(e.what()));
                        continue;
                    }
                    eng.graph.reset();
                    json_state.reset();
                    eng.cur_pos = 0;
                    eng.total_vram_bytes = 0;
                    live_tokens.clear();
                    pending_tok = -1;
                    std::printf("@@PARKOK %zu %.2f\n", bytes, ms_since());
                    std::fflush(stdout);
                    continue;
                }
                // The handle outlives a failure: the model stays parked, and UNPARK can be sent again.
                try {
                    auto graph = b70::other_unpark_dense_graph(parked_handle.get(), eng.cards, eng.max_ctx, eng.q8_kv, eng.wide_slots,
                                                               eng.mode);
                    graph->set_serve_mode(true);
                    json_state.emplace(*graph, eng.cfg, tok);
                    if (cancel_ok) graph->set_cancel_flag(&active_cancel);
                    eng.graph = std::move(graph);
                } catch (const std::exception& e) {
                    reply("@@ERR failed UNPARK: " + one_line(e.what()));
                    continue;
                }
                parked_handle.reset();
                eng.total_vram_bytes = eng.graph->total_vram_bytes();
                eng.cur_pos = 0;
                live_tokens.clear();
                pending_tok = -1;
                needs_reset = false;
                std::printf("@@UNPARKOK %.2f\n", ms_since());
                std::fflush(stdout);
            }
#endif
        } else if (cmd == "PC") {
            // Wave-18N (#416): exact-prefix disk checkpoints. PC load stages a file for the next F (cur_pos stays 0);
            // that F restores rows [0, positions) when its prompt extends the saved tokens and evaluates the rest.
            if (!ckpt) {
                reply("@@ERR no_prefix_ckpt");
                continue;
            }
            if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {
                const b70::pckpt::Reply r = ckpt->handle(fields, {needs_reset, pending_tok, json_state->active()});
                if (r.sequence_failed) {
                    needs_reset = true;
                    pending_tok = -1;
                    live_tokens.clear();
                }
                reply(r.line);
            }
        } else if (cmd == "V" && fields.size() > 1) {
            // Bare V is the existing tokenizer vocabulary request.
            if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {
                if (!video_ok) {
                    reply("@@ERR no_vision");
                    continue;
                }
            }
            int key = 0, n_frames = 0, w = 0, h = 0;
            if (fields.size() != 6 || !b70::cli::parse_int(fields[1], key) || key < 0 || key > (1 << 30) - 2 ||
                !b70::cli::parse_int(fields[2], n_frames) || n_frames < 1 || n_frames > 128 ||
                !b70::cli::parse_int(fields[3], w) || w < 1 || !b70::cli::parse_int(fields[4], h) || h < 1) {
                reply("@@ERR bad_request V: V <key> <n_frames> <width> <height> <concat_rgb_file>");
                continue;
            }
            try {
                std::string out;
                if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {
                    eng.add_video(key, n_frames, w, h, std::string(fields[5]), out);
                } else {
                    eng.graph->add_video(key, n_frames, w, h, std::string(fields[5]), out);
                }
                reply(out);
            } catch (const b70::NoVisionError&) {
                reply("@@ERR no_vision");
            } catch (const std::invalid_argument& e) {
                reply("@@ERR bad_request V: " + one_line(e.what()));
            } catch (const std::exception& e) {
                reply("@@ERR failed V: " + one_line(e.what()));
            }
        } else if (b70::tokenizer_pipe::handle(fields, tok, reply)) {
            // V/E/E0/TC/D only touch the tokenizer, never the decode graph (shared with arcane_tokenizer).
        } else if (cmd == "O") {
            if (ckpt) ckpt->disarm();   // an option change drops a staged PC load
            int val = 0;
            if (fields.size() != 3 || !b70::cli::parse_int(fields[2], val)) {
                reply("@@ERR bad_option");
                continue;
            }
            try {
                if (wide_mtp_session && fields[1] == "verify_chunk" && val > 4 && b70::verify_wide_grf(5, 4) > 128) {
                    reply("@@ERR bad_option");
                    continue;
                }
                const std::string key(fields[1] == "lookup" ? "prompt_lookup" : fields[1]);
                const bool ok = eng.set_runtime_option(key, val);
                if (ok && key == "slice_cache_session") vision_slice_cache_session_id = static_cast<uint64_t>(val);
                reply(ok ? "@@OK" : "@@ERR bad_option");
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "S") {
            // Wave-10B: sampling parameters for the following requests; a refusal keeps the previous ones.
            if (eng.cur_pos > 0 || pending_tok >= 0) {
                reply("@@ERR bad_sampling reset sequence before changing sampling");
                continue;
            }
            if (has_active_prefill_slice()) {   // its slot may still count 0 rows
                reply(std::string("@@ERR bad_sampling ") + slice_busy);
                continue;
            }
            b70::sampler::SamplingParams p;
            std::string err = parse_sampling_command(fields, p);
            if (err.empty() && b70::ModelGraphBase::sampling_needed(p) && !eng.graph->supports_sampling())
                err = "graph " + eng.cfg.arch + " supports greedy only";
            if (!err.empty()) {
                reply("@@ERR bad_sampling " + one_line(err));
            } else {
                eng.graph->set_sampling(p);
                if (!eng.graph->sampling_active()) eng.graph->sampling_history.clear();
                reply("@@OK");
            }
        } else if (cmd == "J") {
            if (ckpt) ckpt->disarm();   // as does any J
            if (needs_reset) {
                reply("@@ERR needs_reset");
            } else if (eng.cur_pos > 0 || pending_tok >= 0) {
                reply("@@ERR bad_sampling reset sequence before changing structured output");
            } else if (has_active_prefill_slice()) {   // WCS is refused under J, so the chunk could not be finished
                reply(std::string("@@ERR bad_sampling ") + slice_busy);
            } else if (!json_state->supported() && !(fields.size() == 2 && fields[1] == "reset")) {
                reply("@@ERR bad_sampling unsupported");
            } else {
                // J is host-only and transactional. Invalid schemas leave
                // the previous mode intact and require no worker recovery.
                try {
                    set_json_command(fields, *json_state);
                    reply("@@OK");
                } catch (const std::exception& e) {
                    reply("@@ERR bad_request J: " + one_line(e.what()));
                }
            }
        } else if (cmd == "R") {
            pending_tok = -1;
            live_tokens.clear();
            clear_tts_turn();
            clear_snaps();
            try {
                eng.reset();
                eng.graph->json_reset();  // retain the schema and stop overlay until J reset
                needs_reset = false;
                reply("@@OK");
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "I") {
            // I <key> <width> <height> <rgb file>[ max_slices=1..9][ slice_cache=0|1]:
            // encode a picture (8-bit RGB rows, top first; a regular file of exactly width x height x 3 bytes) with the --vision encoder and register its rows; a later F prompt feeds them as
            // the contiguous ids first .. first + rows - 1 from the reply. Keys are in [0, 2^30 - 2].
            // Inkling also requires key + rows <= 2^30 - 1. Qwen allocates row IDs independently of the key.
            // "@@IMG <key> <rows> <first id> <seconds>[ cached]" ("cached": the same pixels were held under that key;
            // other content under a held key: image-id-collision); nothing in the sequence changes.
            // slice_cache=1 (MiniCPM-o 5.5, @@CAP exact_slice_cache=1) reuses the rows of slices with the same pixels, bit for
            // bit, and adds " slice_hits= slice_misses= slice_total= slice_cache_ms=" to the reply.
            // Model-agnostic: the engine forwards to ModelGraphBase::add_picture; a graph without an encoder throws
            // NoVisionError ("@@ERR no_vision"). A UniversalEngine graph without an encoder answers no_vision before
            // the fields are parsed (as before Wave-10C); the native Inkling engine keeps its bad-request answers.
            if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {
                if (!eng.graph->supports_vision()) {
                    reply("@@ERR no_vision");
                    continue;
                }
            }
            int key = 0, w = 0, h = 0, max_slices = 9;
            bool slice_cache = false;
            if (fields.size() < 5 || fields.size() > 7 || !b70::cli::parse_int(fields[1], key) || key < 0 ||
                key > (1 << 30) - 2 ||
                !b70::cli::parse_int(fields[2], w) || !b70::cli::parse_int(fields[3], h) || w < 1 || h < 1) {
                reply("@@ERR bad_request I: I <key> <width> <height> <rgb file>[ max_slices=1..9][ slice_cache=0|1]");
                continue;
            }
            if (const char* bad = parse_vision_options(fields, 5, max_slices, slice_cache)) {
                reply(std::string("@@ERR bad_request I: ") + bad);
                continue;
            }
            if (is_cancelled()) {
                reply("@@ERR cancelled");
                continue;
            }
            try {
                std::string out;
                const bool vision_prof = b70::env_flag("B70_PROF", false);
                b70::MiniCpmOVisionStageTimers vision_timers{};
                b70::MiniCpmOSliceCacheTelemetry slice_telem{};
                {
                    b70::ScopedMiniCpmOVisionRequest req_scope(
                        max_slices, vision_prof ? &vision_timers : nullptr, slice_cache,
                        slice_cache ? vision_slice_cache_session_id : 0, slice_cache ? &slice_telem : nullptr);
                    eng.add_picture(key, w, h, std::string(fields[4]), out);
                }
                if (vision_prof && vision_timers.chunks > 0) {
                    const std::string prof_line = b70::format_minicpmo_vision_prof_line(vision_timers);
                    std::fprintf(stderr, "%s\n", prof_line.c_str());
                    std::fflush(stderr);
                }
                // An X during the encode: the picture stays registered under its key; cur_pos and live_tokens did not move.
                reply(is_cancelled() ? "@@ERR cancelled" : out);
            } catch (const b70::NoVisionError&) {
                reply("@@ERR no_vision");
            } catch (const std::invalid_argument& e) {
                reply("@@ERR bad_request I: " + one_line(e.what()));
            } catch (const std::exception& e) {
                reply("@@ERR failed I: " + one_line(e.what()));
            }
        } else if (cmd == "SR") {
            // Wave CO (W75M5I-Host): SR <shm_name> <slot_count> <slot_payload_bytes> -> @@SHM_OK ...
            if (!shm_ring_cap) {
                reply("@@ERR no_vision");
                continue;
            }
            auto parse_u64 = [](std::string_view sv, uint64_t& out_v) -> bool {
                if (sv.empty() || sv.size() > 20) return false;
                uint64_t v = 0;
                for (char c : sv) {
                    if (c < '0' || c > '9') return false;
                    const uint64_t d = uint64_t(c - '0');
                    if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
                    v = v * 10ull + d;
                }
                out_v = v;
                return true;
            };
            uint64_t slots_u64 = 0, payload_u64 = 0;
            if (fields.size() != 4 || !b70::vision_shm::validate_shm_name(fields[1]) ||
                !parse_u64(fields[2], slots_u64) || !parse_u64(fields[3], payload_u64) ||
                slots_u64 < b70::vision_shm::kMinSlotCount || slots_u64 > b70::vision_shm::kMaxSlotCount ||
                payload_u64 < b70::vision_shm::kMinSlotPayloadBytes ||
                payload_u64 > b70::vision_shm::kMaxSlotPayloadBytes) {
                reply("@@ERR bad_request SR: SR <shm_name> <slot_count> <slot_payload_bytes>");
                continue;
            }
            try {
                vision_shm_ring.reset();
                vision_shm_ring.emplace(b70::vision_shm::VisionShmRingConsumer::attach(
                    std::string(fields[1]), static_cast<uint32_t>(slots_u64), payload_u64));
                reply("@@SHM_OK " + vision_shm_ring->name() + " " +
                      std::to_string(vision_shm_ring->slot_count()) + " " +
                      std::to_string(vision_shm_ring->slot_payload_bytes()));
            } catch (const std::invalid_argument& e) {
                vision_shm_ring.reset();
                reply("@@ERR bad_request SR: " + one_line(e.what()));
            } catch (const std::exception& e) {
                vision_shm_ring.reset();
                reply("@@ERR failed SR: " + one_line(e.what()));
            }
        } else if (cmd == "SR_CLOSE") {
            // Fire-and-forget detach/unmap matching universal_server._close_worker_shm_ring (no reply).
            vision_shm_ring.reset();
        } else if (cmd == "IS") {
            // Wave CO (W75M5I-Host): IS <key> <slot_idx> <seq> <width> <height> <byte_len>[ max_slices=1..9][ slice_cache=0|1]
            // Zero-tempfile raw-RGB24 ingest from attached shared-memory ring -> SHA-NI hash + vision encoder.
            if (!shm_ring_cap) {
                reply("@@ERR no_vision");
                continue;
            }
            if (!vision_shm_ring || !vision_shm_ring->is_open()) {
                reply("@@ERR bad_request IS: shm_ring not attached (send SR first)");
                continue;
            }
            auto parse_u64 = [](std::string_view sv, uint64_t& out_v) -> bool {
                if (sv.empty() || sv.size() > 20) return false;
                uint64_t v = 0;
                for (char c : sv) {
                    if (c < '0' || c > '9') return false;
                    const uint64_t d = uint64_t(c - '0');
                    if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
                    v = v * 10ull + d;
                }
                out_v = v;
                return true;
            };
            int key = 0, slot_idx = 0, w = 0, h = 0, max_slices = 9;
            uint64_t seq = 0, byte_len = 0;
            bool slice_cache = false;
            if (fields.size() < 7 || fields.size() > 9 ||
                !b70::cli::parse_int(fields[1], key) || key < 0 || key > (1 << 30) - 2 ||
                !b70::cli::parse_int(fields[2], slot_idx) || slot_idx < 0 ||
                !parse_u64(fields[3], seq) || seq == 0 ||
                !b70::cli::parse_int(fields[4], w) || w < 1 ||
                !b70::cli::parse_int(fields[5], h) || h < 1 ||
                !parse_u64(fields[6], byte_len) || byte_len == 0) {
                reply("@@ERR bad_request IS: IS <key> <slot_idx> <seq> <width> <height> <byte_len>[ max_slices=1..9][ slice_cache=0|1]");
                continue;
            }
            if (const char* bad = parse_vision_options(fields, 7, max_slices, slice_cache)) {
                reply(std::string("@@ERR bad_request IS: ") + bad);
                continue;
            }
            if (is_cancelled()) {
                reply("@@ERR cancelled");
                continue;
            }
            try {
                const auto slot = vision_shm_ring->acquire_next(
                    seq, slot_idx, uint64_t(key), /*check_frame_key=*/true,
                    uint32_t(w), uint32_t(h), byte_len);
                if (slot.max_slice_nums != uint32_t(max_slices)) {
                    throw std::invalid_argument("IS max_slices mismatch against SHM slot descriptor");
                }
                const std::string shm_token = "@shm:" + vision_shm_ring->name() + ":" +
                                              std::to_string(slot.slot_index) + ":" + std::to_string(slot.seq);
                std::string out;
                const bool vision_prof = b70::env_flag("B70_PROF", false);
                b70::MiniCpmOVisionStageTimers vision_timers{};
                b70::MiniCpmOSliceCacheTelemetry slice_telem{};
                {
                    b70::vision_shm::ScopedShmRgbSource shm_scope(
                        slot.payload_ptr, static_cast<size_t>(slot.byte_len), shm_token);
                    b70::ScopedMiniCpmOVisionRequest req_scope(
                        max_slices, vision_prof ? &vision_timers : nullptr, slice_cache,
                        slice_cache ? vision_slice_cache_session_id : 0, slice_cache ? &slice_telem : nullptr);
                    eng.add_picture(key, w, h, shm_token, out);
                }
                vision_shm_ring->ack(slot.seq);
                if (vision_prof && vision_timers.chunks > 0) {
                    const std::string prof_line = b70::format_minicpmo_vision_prof_line(vision_timers);
                    std::fprintf(stderr, "%s\n", prof_line.c_str());
                    std::fflush(stderr);
                }
                reply(is_cancelled() ? "@@ERR cancelled" : out);
            } catch (const b70::NoVisionError&) {
                reply("@@ERR no_vision");
            } catch (const std::invalid_argument& e) {
                reply("@@ERR bad_request IS: " + one_line(e.what()));
            } catch (const std::exception& e) {
                reply("@@ERR failed IS: " + one_line(e.what()));
            }
        } else if (cmd == "A") {
            // A <key> <wav file>: encode a 16 kHz WAV with the --audio encoder and register its rows, as I does for a
            // picture; F prompts take the ids first .. first + rows - 1. Audio keys are separate from picture keys.
            // "@@AUD <key> <rows> <first id> <seconds>[ cached]"; nothing in the sequence changes.
            auto* audio_if = dynamic_cast<b70::Qwen35AudioInterface*>(eng.graph.get());
            if (!audio_if || !audio_if->supports_audio()) {
                reply("@@ERR no_audio");
                continue;
            }
            int key = 0;
            if (fields.size() != 3 || !b70::cli::parse_int(fields[1], key) || key < 0) {
                reply("@@ERR bad_request A: A <key> <wav file>");
                continue;
            }
            if (is_cancelled()) {
                reply("@@ERR cancelled");
                continue;
            }
            try {
                std::string out;
                audio_if->add_audio(key, std::string(fields[2]), out);
                reply(is_cancelled() ? "@@ERR cancelled" : out);   // as for I: the rows stay registered
            } catch (const b70::NoAudioError&) {
                reply("@@ERR no_audio");
            } catch (const std::invalid_argument& e) {
                reply("@@ERR bad_request A: " + one_line(e.what()));
            } catch (const std::exception& e) {
                reply("@@ERR failed A: " + one_line(e.what()));
            }
        } else if (cmd == "DUMP") {
            // DUMP <logits file> <hidden file>: --dump-logits / --dump-hidden for the last row of the previous F.
            if (fields.size() != 3) {
                reply("@@ERR bad_request DUMP: DUMP <logits file> <hidden file>");
                continue;
            }
            if (is_cancelled()) {
                reply("@@ERR cancelled");
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
            if (!prompt_tap_ready) {
                reply("@@ERR bad_request DUMP: no fresh prompt tap (run F first)");
                continue;
            }
            const std::string lp(fields[1]), hp(fields[2]);
            if (paths_refer_to_same_target(lp, hp)) {
                reply("@@ERR bad_request DUMP: logits and hidden paths must differ");
                continue;
            }
            bool hits_loaded = false;
            for (const auto& pp : protected_paths) {
                if (!pp.empty() && (paths_refer_to_same_target(lp, pp) || paths_refer_to_same_target(hp, pp))) {
                    hits_loaded = true;
                    break;
                }
            }
            if (hits_loaded) {
                reply("@@ERR bad_request DUMP: output path must not overwrite loaded model/encoder");
                continue;
            }
            try {
                reply(dump_prompt_tap(eng, lp, hp)
                          ? "@@DUMP ok" : "@@ERR failed DUMP: nothing to write or a file error (see stderr)");
            } catch (const std::exception& e) {
                prompt_tap_ready = false;
                failed(e);
            }
        } else if (cmd == "SNAP" || cmd == "REWIND" || cmd == "CANVAS") {
            // SNAP <slot> -> "@@SNAP <slot> <pos> <bytes>": keep the recurrent state at this position (4 slots, on the card
            // where they fit, else in host RAM).
            // REWIND <slot> -> "@@REWIND <slot> <pos>": go back to it. F goes on from there; snapshots of later positions
            // are dropped. R drops them all. CANVAS <0|1> -> "@@CANVAS <0|1> <stream_pos>": 2D rope positions for the
            // MiniCPM-o pictures fed from here on (default 0; R keeps the setting).
            auto* duplex = duplex_of();
            if (!duplex || !duplex->supports_duplex()) {
                reply("@@ERR no_duplex");
                continue;
            }
            const bool canvas = cmd == "CANVAS";
            int arg = -1;
            if (fields.size() != 2 || !b70::cli::parse_int(fields[1], arg) || arg < 0 ||
                arg >= (canvas ? 2 : static_cast<int>(snap_live_tokens.size()))) {
                reply("@@ERR bad_request " + cmd + ": " + cmd + (canvas ? " <0|1>" : " <slot 0..3>"));
                continue;
            }
            if (is_cancelled()) {
                reply("@@ERR cancelled");
                continue;
            }
            if (needs_reset && cmd != "REWIND") {   // a rewind replaces whatever a failed forward left behind
                reply("@@ERR needs_reset");
                continue;
            }
            if (!canvas && json_state->active()) {
                reply("@@ERR bad_request " + cmd + ": structured output has no snapshots (J reset first)");
                continue;
            }
            try {
                if (canvas) {
                    duplex->set_canvas_mrope(arg == 1);
                    reply("@@CANVAS " + std::to_string(arg) + " " + std::to_string(duplex->canvas_stream_pos()));
                } else if (cmd == "SNAP") {
                    std::vector<int32_t> kept = live_tokens;
                    const int pos = duplex->snapshot_recurrent(arg);
                    snap_live_tokens[static_cast<size_t>(arg)] = std::move(kept);   // a refused SNAP keeps the slot
                    reply("@@SNAP " + std::to_string(arg) + " " + std::to_string(pos) + " " +
                          std::to_string(duplex->recurrent_snapshot_bytes()));
                } else {
                    const int pos = duplex->restore_recurrent_and_rewind(arg);
                    eng.cur_pos = pos;
                    live_tokens = snap_live_tokens[static_cast<size_t>(arg)];
                    for (auto& snap : snap_live_tokens)
                        if (snap.size() > static_cast<size_t>(pos)) snap.clear();
                    pending_tok = -1;
                    prompt_tap_ready = false;
                    needs_reset = false;
                    clear_tts_turn();
                    reply("@@REWIND " + std::to_string(arg) + " " + std::to_string(pos));
                }
            } catch (const b70::NoDuplexError&) {
                reply("@@ERR no_duplex");
            } catch (const std::invalid_argument& e) {   // refused before anything changed
                reply("@@ERR bad_request " + cmd + ": " + one_line(e.what()));
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "TTS_RESET" || cmd == "TTS_UNIT" || cmd == "TTS_CODES" || cmd == "TTS_WAV") {
            // MiniCPM-o 5.5 speech (--tts, --token2wav). None of these touches the text sequence.
            //   TTS_RESET [seed] -> "@@TTS_RESET <seed>": a new voice turn. The captured text stays.
            //   TTS_UNIT <end_of_turn 0|1> <min_new> <max_new> <temp> <rep_pen> <seed> -> "@@TTS_UNIT <n_codes> <pcm samples>
            //     <codes|->": speech codes for the captured text. With token2wav they are turned into audio as well.
            //   TTS_CODES <is_final 0|1> <code,code,...|-> -> "@@TTS_CODES <n_codes> <pcm samples> <pcm samples of the turn>".
            //   TTS_WAV <file> -> "@@TTS_WAV <samples> <seconds> <rms> <peak> <file>": closes the turn and writes it.
            auto* tts = tts_of();
            const bool talker = tts && tts->supports_tts(), voice = tts && tts->supports_token2wav();
            if (cmd == "TTS_UNIT" ? !talker : cmd == "TTS_RESET" && !talker && !voice) {
                reply("@@ERR no_tts");
                continue;
            }
            if ((cmd == "TTS_CODES" || cmd == "TTS_WAV") && !voice) {
                reply("@@ERR no_token2wav");
                continue;
            }
            auto parse_flag = [](std::string_view s, bool& out) {
                out = s == "1";
                return out || s == "0";
            };
            auto parse_seed = [](std::string_view s, uint32_t& out) {
                uint64_t v = 0;
                if (!parse_sampling_u64(s, v) || v > std::numeric_limits<uint32_t>::max()) return false;
                out = static_cast<uint32_t>(v);
                return true;
            };
            uint32_t seed = 42;
            bool end_of_turn = false, is_final = false;
            int min_new = 0, max_new = 0;
            float temp = 0.0f, rep_pen = 1.0f;
            std::vector<int32_t> codes;
            std::string wav_path, err;
            if (cmd == "TTS_RESET") {
                if (fields.size() > 2 || (fields.size() == 2 && !parse_seed(fields[1], seed))) err = "TTS_RESET [seed]";
            } else if (cmd == "TTS_UNIT") {
                if (fields.size() != 7 || !parse_flag(fields[1], end_of_turn) || !b70::cli::parse_int(fields[2], min_new) ||
                    !b70::cli::parse_int(fields[3], max_new) || !parse_sampling_float(fields[4], temp) ||
                    !parse_sampling_float(fields[5], rep_pen) || !parse_seed(fields[6], seed))
                    err = "TTS_UNIT <end_of_turn 0|1> <min_new> <max_new> <temp> <rep_pen> <seed>";
                else if (max_new < 1 || min_new < 0 || min_new > max_new || temp < 0.0f || rep_pen <= 0.0f)
                    err = "need 0 <= min_new <= max_new, max_new >= 1, temp >= 0 and rep_pen > 0";
                else if (tts_turn_overflow)
                    err = "the captured text is longer than the talker's context of " + std::to_string(tts_max_rows) + " rows";
                else if (tts_turn_tokens.empty())
                    err = "no text since the last R or REWIND (run F first)";
                else if (voice && tts_wav_finalized)
                    err = "the voice turn is final (TTS_RESET first)";
            } else if (cmd == "TTS_CODES") {
                if (fields.size() != 3 || !parse_flag(fields[1], is_final)) err = "TTS_CODES <is_final 0|1> <code,code,...|->";
                else if (fields[2] != "-") err = parse_wide_tokens(fields[2], 6561, codes);
                if (err.empty() && tts_wav_finalized) err = "the voice turn is final (TTS_RESET first)";
            } else {
                if (fields.size() != 2) err = "TTS_WAV <wav file>";
                else wav_path = std::string(fields[1]);
                for (const auto& pp : protected_paths)
                    if (err.empty() && paths_refer_to_same_target(wav_path, pp))
                        err = "output path must not overwrite loaded model/encoder";
            }
            if (!err.empty()) {
                reply("@@ERR bad_request " + cmd + ": " + err);
                continue;
            }
            if (is_cancelled()) {   // checked once: afterwards the reply always tells what the turn now holds
                reply("@@ERR cancelled");
                continue;
            }
            if (tts_failed && cmd != "TTS_RESET") {
                reply("@@ERR needs_tts_reset");
                continue;
            }
            try {
                std::vector<float> pcm;
                auto feed = [&](const std::vector<int32_t>& c, bool last) {
                    tts->token2wav_feed_codes(c.empty() ? nullptr : c.data(), static_cast<int>(c.size()), last, pcm);
                    if (!c.empty()) tts_has_codes = true;
                    tts_turn_pcm.insert(tts_turn_pcm.end(), pcm.begin(), pcm.end());
                    if (last) tts_wav_finalized = true;
                };
                if (cmd == "TTS_RESET") {
                    tts_failed = true;   // until the reset has succeeded
                    tts->tts_reset(seed);
                    std::vector<float>().swap(tts_turn_pcm);
                    tts_has_codes = tts_wav_finalized = tts_failed = false;
                    reply("@@TTS_RESET " + std::to_string(seed));
                } else if (cmd == "TTS_UNIT") {
                    tts->tts_synthesize_unit(tts_turn_tokens.data(), tts_turn_hidden.data(),
                                             static_cast<int>(tts_turn_tokens.size()), end_of_turn, min_new, max_new, temp,
                                             rep_pen, seed, codes);
                    if (voice) feed(codes, false);
                    std::string csv;
                    for (const int32_t code : codes) csv += (csv.empty() ? "" : ",") + std::to_string(code);
                    reply("@@TTS_UNIT " + std::to_string(codes.size()) + " " + std::to_string(pcm.size()) + " " +
                          (csv.empty() ? "-" : csv));
                } else if (cmd == "TTS_CODES") {
                    feed(codes, is_final);
                    reply("@@TTS_CODES " + std::to_string(codes.size()) + " " + std::to_string(pcm.size()) + " " +
                          std::to_string(tts_turn_pcm.size()));
                } else {
                    if (tts_turn_pcm.empty() && !tts_has_codes) {
                        reply("@@ERR bad_request TTS_WAV: the voice turn has no audio");
                        continue;
                    }
                    if (!tts_wav_finalized) feed({}, true);
                    if (tts_turn_pcm.empty()) {
                        reply("@@ERR bad_request TTS_WAV: the voice turn has no audio");
                        continue;
                    }
                    double sum = 0.0, peak = 0.0;
                    for (const float v : tts_turn_pcm) {
                        const double d = std::isfinite(v) ? static_cast<double>(v) : 0.0;
                        sum += d * d;
                        peak = std::max(peak, std::fabs(d));
                    }
                    const size_t n = tts_turn_pcm.size();
                    if (!tts->tts_write_wav_24k(wav_path, tts_turn_pcm.data(), n)) {   // the turn is intact: another path may do
                        reply("@@ERR failed TTS_WAV: cannot write " + one_line(wav_path));
                        continue;
                    }
                    char stats[128];
                    std::snprintf(stats, sizeof(stats), "@@TTS_WAV %zu %.6f %.9f %.9f ", n, static_cast<double>(n) / 24000.0,
                                  std::sqrt(sum / static_cast<double>(n)), peak);
                    reply(stats + wav_path);
                }
            } catch (const b70::NoTtsError&) {
                reply("@@ERR no_tts");
            } catch (const b70::NoToken2WavError&) {
                reply("@@ERR no_token2wav");
            } catch (const std::exception& e) {
                tts_failed = true;
                reply("@@ERR failed " + cmd + ": " + one_line(e.what()));
            }
        } else if (cmd == "F" || cmd == "KP") {
            // KP <whole prompt>: like R + F, but rows already live stay in place when they are a prefix of the prompt.
            const bool keep_prefix = cmd == "KP";
            // A staged PC load is consumed by the graph's prefill or dropped here, whatever this F's outcome.
            struct DropStaged {
                b70::pckpt::Session* s;
                ~DropStaged() { if (s) s->disarm(); }
            } drop_staged{ckpt};
            std::vector<int32_t> toks;
            // Ids of pictures registered with I (ModelGraphBase::is_picture) are taken in a prompt; any other id >= vocab is
            // refused with parse_token_fields' own message.
            std::string err = b70::cli::parse_token_fields(fields, 1, std::numeric_limits<int>::max(), toks);
            if (err.empty() && toks.empty() && json_state->active()) err = "empty structured prompt";
            if (err.empty() && toks.empty() && keep_prefix) err = "KP needs the whole prompt";
            const int first_pos = keep_prefix ? 0 : eng.cur_pos;
            for (size_t i = 0; err.empty() && i < toks.size(); ++i)
                if (toks[i] >= vocab_limit && !eng.is_picture(toks[i]))
                    err = "token " + std::to_string(toks[i]) + " is outside the vocabulary";
            if (err.empty() && toks.size() > static_cast<size_t>(std::max(0, eng.max_ctx - first_pos)))
                err = "prompt of " + std::to_string(toks.size()) + " tokens does not fit the context (" +
                      std::to_string(eng.max_ctx - first_pos) + " positions left)";
            if (!err.empty()) {
                reply("@@ERR bad_request " + err);
                continue;
            }
            if (needs_reset && !keep_prefix) {
                pending_tok = -1;
                reply("@@ERR needs_reset");
                continue;
            }
            if (has_active_prefill_slice()) {   // also for KP, whose reset would drop the chunk
                reply(std::string("@@ERR bad_wide_args ") + slice_busy);
                continue;
            }
            if (is_cancelled()) {   // cancelled while queued: the sequence is untouched
                pending_tok = -1;
                std::printf("@@FED %zu -1 0.00 restored=0 eval=0 restore_ms=0.00 cancelled=1\n", toks.size());
                std::fflush(stdout);
                continue;
            }
            try {
                auto t0 = std::chrono::steady_clock::now();
                size_t restored = 0, evaluated = 0;
                double restore_ms = 0.0;
                bool reused = false;
                HiddenCapture capture(tts_of(), dynamic_cast<b70::Qwen35TapInterface*>(eng.graph.get()));
                // With a Talker loaded: the graph's own chunks, one forward_chunk call each, because the sink holds one
                // chunk; compute logits only on the final chunk (matching engine.hpp::prefill_append) so intermediate
                // chunks neither waste lm_head nor advance sampling RNG. Skips the host prefix cache.
                auto feed_captured = [&](const int32_t* ids, size_t n) -> int32_t {
                    int32_t next = -1;
                    if constexpr (requires { eng.prefill_append(ids, n); eng.last_prefill; }) {
                        eng.last_prefill = {};
                        eng.graph->set_last_prefill_cancelled(false);
                        if (!ids || n == 0) return -1;
                        const int orig_pos = eng.graph->current_pos();
                        if (n > static_cast<size_t>(std::max(0, eng.max_ctx - orig_pos)))
                            throw std::runtime_error("Context limit exceeded (" + std::to_string(eng.max_ctx) + ")");
                        const int graph_rows = eng.graph->max_prefill_chunk();
                        const size_t rows = static_cast<size_t>(
                            std::max(1, std::min(graph_rows, b70::env_int("B70_PREFILL_CHUNK", graph_rows))));
                        eng.graph->prepare_kv_append(n);   // refuse the whole prompt before its first chunk
                        std::vector<int32_t> prior_history;
                        if (eng.graph->sampling_active()) {
                            prior_history = eng.graph->sampling_history;
                            eng.graph->sampling_history_append(ids, n);
                        }
                        struct ProfPrefillGuard {
                            b70::ModelGraphBase* g;
                            ~ProfPrefillGuard() { if (g) g->set_prof_prefill(false); }
                        } prof_guard{eng.graph.get()};
                        eng.graph->set_prof_prefill(true);
                        size_t fed = 0;
                        bool aborted = false;
                        while (fed < n && !(aborted = eng.graph->cancel_requested())) {
                            const size_t m = std::min(rows, n - fed);
                            next = eng.forward_chunk(ids + fed, static_cast<int>(m), fed + m == n);
                            fed += m;
                            if (m > 0) capture.collect(ids + (fed - m), m);
                        }
                        if (aborted || eng.graph->cancel_requested()) {
                            eng.graph->set_last_prefill_cancelled(true);
                            next = -1;
                            if (!prior_history.empty() || eng.graph->sampling_active()) {
                                eng.graph->sampling_history = std::move(prior_history);
                                eng.graph->sampling_history_append(ids, fed);
                            }
                        }
                        eng.last_prefill = {.restored = static_cast<size_t>(orig_pos), .evaluated = fed, .restore_ms = 0.0, .keep_ms = 0.0};
                    }
                    return next;
                };
                if (keep_prefix) {
                    // Reuse the live rows only when they are a whole prefix of the prompt: recurrent state cannot rewind.
                    const size_t lcp = !needs_reset && b70::serve::live_tracked(live_tokens, eng.cur_pos)
                                           ? b70::serve::lcp_len(live_tokens, toks) : 0;
                    const bool whole = eng.cur_pos > 0 && lcp == static_cast<size_t>(eng.cur_pos) &&
                                       eng.graph->current_pos() == eng.cur_pos && !json_state->active();
                    if (whole && lcp == toks.size() && !eng.graph->sampling_active() && pending_tok >= 0) {
                        restored = lcp;   // the pending greedy prediction already answers this prompt
                        reused = true;
                    } else if constexpr (requires { eng.prefill_append(toks.data(), toks.size()); }) {
                        if (whole && lcp < toks.size() && serve_append_ok(eng) && (!ckpt || !ckpt->armed()) &&
                            (serve_append_pictures_ok(eng) ||
                             std::none_of(toks.begin() + static_cast<std::ptrdiff_t>(lcp), toks.end(),
                                          [&](int32_t t) { return eng.is_picture(t); }))) {
                            // The repetition window is the tail of everything fed, whatever earlier requests recorded.
                            if (eng.graph->sampling_active()) eng.graph->sampling_history = live_tokens;
                            eng.graph->set_last_prefill_cancelled(false);
                            pending_tok = -1;
                            pending_tok = capture ? feed_captured(toks.data() + lcp, toks.size() - lcp)
                                                  : eng.prefill_append(toks.data() + lcp, toks.size() - lcp);
                            if (!b70::serve::sync_after_prefill(live_tokens, {toks.begin() + static_cast<std::ptrdiff_t>(lcp),
                                                                              toks.end()}, static_cast<int>(lcp), eng.cur_pos))
                                throw std::runtime_error("KP: the sequence position does not match the prompt");
                            restored = capture ? lcp : eng.last_prefill.restored;
                            evaluated = eng.last_prefill.evaluated;
                            reused = true;
                        }
                    }
                }
                // #819: a KP that would reset. An engine that kept the previous prompt's state on its live KV continues
                // from it (never for F, and R has dropped it). false: nothing changed, so reset and read it all.
                if constexpr (requires { eng.try_prefill_keep_prefix(toks, pending_tok); }) {
                    if (keep_prefix && !reused && !needs_reset && !capture && (!ckpt || !ckpt->armed()) &&
                        eng.try_prefill_keep_prefix(toks, pending_tok)) {
                        live_tokens.clear();
                        clear_tts_turn();
                        clear_snaps();
                        (void)b70::serve::sync_after_prefill(live_tokens, toks, 0, eng.cur_pos);
                        restored = eng.last_prefill.restored;
                        evaluated = eng.last_prefill.evaluated;
                        restore_ms = eng.last_prefill.restore_ms;
                        reused = true;
                    }
                }
                if (!reused) {
                    if (keep_prefix) {
                        live_tokens.clear();
                        pending_tok = -1;
                        // A reset drops a prefix staged by PC load, which needs an empty sequence anyway: use it.
                        const bool staged = ckpt && ckpt->armed() && !needs_reset && eng.cur_pos == 0 &&
                                            eng.graph->current_pos() == 0;
                        if (!staged) {
                            needs_reset = true;   // until the reset has succeeded
                            clear_tts_turn();
                            clear_snaps();
                            eng.reset();
                        }
                        eng.graph->json_reset();
                        needs_reset = false;
                    }
                    const int prev_pos = eng.cur_pos;
                    eng.graph->set_last_prefill_cancelled(false);   // for engines whose prefill never polls the flag
                    if (capture && !toks.empty()) {
                        if (prev_pos == 0) eng.graph->sampling_history.clear();   // as eng.prefill() does
                        pending_tok = feed_captured(toks.data(), toks.size());
                    } else {
                        pending_tok = eng.prefill(toks);
                    }
                    (void)b70::serve::sync_after_prefill(live_tokens, toks, prev_pos, eng.cur_pos);
                    restored = eng.last_prefill.restored;
                    evaluated = eng.last_prefill.evaluated;
                    restore_ms = eng.last_prefill.restore_ms;
                }
                // Also an X after the graph's last poll. Either way the committed rows stay in live_tokens for the next KP.
                const bool cancelled = eng.graph->last_prefill_cancelled() || is_cancelled();
                eng.graph->set_last_prefill_cancelled(false);
                if (cancelled) pending_tok = -1;
                else if (json_state->active() && (pending_tok < 0 || pending_tok >= vocab_limit))
                    throw b70::sampler::JsonDeadEnd();
                if (capture) commit_capture(capture);   // keep rows of chunks already committed in live_tokens
                prompt_tap_ready = !cancelled && pending_tok >= 0;
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                // The elapsed time covers the whole command, including any reset or prefix restore.
                std::printf("@@FED %zu %d %.2f restored=%zu eval=%zu restore_ms=%.2f%s\n", toks.size(), pending_tok, ms,
                            restored, evaluated, restore_ms, cancelled ? " cancelled=1" : "");
                std::fflush(stdout);
            } catch (const b70::PrefillSliceRefused& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // the graph refuses before it changes anything
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if ((cmd == "W" || cmd == "WM" || cmd == "WN" || cmd == "WC" || cmd == "WCB" || cmd == "WCS" || cmd == "WR" || cmd == "FK" || cmd == "WS") && json_state->active()) {
            reply("@@ERR bad_sampling structured output requires single-sequence F and G");
        } else if (cmd == "WR") {
            // WR <slot> <lcp_hint> <tok,tok,...> leaves at least one row for WC.
            if (!wide_cache_ok()) {
                reply("@@ERR no_wide_cache");
                continue;
            }
            int slot = -1, lcp_hint = -1;
            std::vector<int32_t> toks;
            std::string err;
            if (fields.size() != 4 || !b70::cli::parse_int(fields[1], slot) ||
                !b70::cli::parse_int(fields[2], lcp_hint) || lcp_hint < 0) {
                err = "WR expects <slot> <lcp_hint> <tok,tok,...>";
            } else if (slot < 0 || slot >= eng.wide_slots) {
                err = "slot " + std::to_string(slot) + " is out of range";
            } else {
                err = parse_wide_tokens(fields[3], vocab_limit, toks);
                if (err.empty() && (toks.size() < 2 || toks.size() > static_cast<size_t>(eng.max_ctx)))
                    err = "WR needs 2..ctx tokens";
            }
            if (!err.empty()) {
                reply("@@ERR bad_wide_args " + err);
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
#ifndef B70_XE_LPG
            try {
                const auto t0 = std::chrono::steady_clock::now();
                auto* graph = eng.graph.get();
                const int n = static_cast<int>(toks.size());
                b70::WidePrefixRestoreResult res;
                auto restore = [&](auto fn) {
                    res.supported = fn(graph, slot, toks.data(), n, lcp_hint, res.restored, res.lcp_target);
                };
#ifdef ARCANE_DYNAMIC_PACKS
                const auto& pack = *eng.active_pack_;
                if (pack.family == arcane::Family::qwen4)
                    res = pack.qwen4_restore_wide_slot_prefix(graph, slot, toks.data(), n, lcp_hint);
                else if (pack.family == arcane::Family::mla_moe)
                    restore(pack.dsv41_restore_wide_slot_prefix);
                else if (pack.family == arcane::Family::inkling2)
                    restore(pack.inkling2_restore_wide_slot_prefix);
#else
                if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {
                    res = b70::qwen4_restore_wide_slot_prefix(graph, slot, toks.data(), n, lcp_hint);
                    if (!res.supported) restore(b70::dsv41_restore_wide_slot_prefix);
                    if (!res.supported) restore(b70::muse_restore_wide_slot_prefix);
                    if (!res.supported) restore(b70::other_restore_wide_slot_prefix);
                } else if constexpr (std::is_same_v<Engine, CliInklingEngine>) {
                    restore(b70::inkling2_restore_wide_slot_prefix);
                }
#endif
                if (!res.supported) {
                    reply("@@ERR no_wide_cache");
                    continue;
                }
                if (slot == 0 && res.restored > 0) {
                    eng.cur_pos = eng.graph->current_pos();
                    live_tokens.clear();
                    pending_tok = -1;
                }
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                std::printf("@@WROK %d %d %.2f\n", res.restored, res.lcp_target, ms);
                std::fflush(stdout);
            } catch (const b70::PrefillSliceRefused& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // a sliced chunk (WCS) is under way; nothing has changed
            } catch (const std::exception& e) {
                failed(e);
            }
#endif
        } else if (cmd == "WS") {
            // WS <slot> reset | WS <slot> k=v ... (the keys of S). It holds until the next WS of the slot or R; the other slots go on.
            // A refusal keeps the previous parameters.
            if (!wide_sampling_ok()) {
                reply("@@ERR no_wide_sampling");
                continue;
            }
            // The setters change nothing before all that can throw is done, and no K/V at all. So whatever goes wrong here, also without
            // memory, refuses this WS alone and needs no reset.
            try {
                int slot = -1;
                b70::sampler::SamplingParams p;
                std::string err;
                if (fields.size() < 3 || !b70::cli::parse_int(fields[1], slot)) {
                    err = "WS expects <slot> reset or <slot> key=value ...";
                } else if (slot < 0 || slot >= eng.wide_slots) {
                    err = "slot " + std::to_string(slot) + " is out of range";
                } else {
                    const std::vector<std::string_view> params(fields.begin() + 1, fields.end());   // the slot stands in for the "S"
                    err = parse_sampling_command(params, p);
                }
                if (!err.empty()) {
                    reply("@@ERR bad_sampling " + one_line(err));
                    continue;
                }
                if (needs_reset) {
                    reply("@@ERR needs_reset");
                    continue;
                }
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
                if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {   // the only one that wide_sampling_ok() lets through
                    if (b70::ModelGraphBase::sampling_needed(p)) b70::muse_set_slot_sampling(eng.graph.get(), slot, p);
                    else b70::muse_reset_slot_sampling(eng.graph.get(), slot);
                }
#endif
                reply("@@OK");
            } catch (const std::bad_alloc&) {
                std::fputs("@@ERR bad_sampling out of memory\n", stdout);
                std::fflush(stdout);
            } catch (const std::exception& e) {
                reply("@@ERR bad_sampling " + one_line(e.what()));
            }
        } else if (cmd == "FK") {
            // FK <src_slot> <n_pos> <dst0,dst1,...> -> "@@FKOK <n_dst> <n_pos> <ms>". The source must hold n_pos rows. A refusal
            // changes nothing.
            if (!fork_kv_ok()) {
                reply("@@ERR no_fork_kv");
                continue;
            }
            int src = -1, n_pos = -1;
            std::vector<int32_t> dst;
            std::string err;
            if (fields.size() != 4 || !b70::cli::parse_int(fields[1], src) || !b70::cli::parse_int(fields[2], n_pos)) {
                err = "FK expects <src_slot> <n_pos> <dst,dst,...>";
            } else if (src < 0 || src >= eng.wide_slots) {
                err = "slot " + std::to_string(src) + " is out of range";
            } else if (n_pos < 1 || n_pos > eng.max_ctx) {
                err = "n_pos must be 1..ctx";
            } else if (const std::string perr = parse_wide_tokens(fields[3], eng.wide_slots, dst, b70::fork_kv::kMaxDst);
                       !perr.empty()) {
                err = "FK destinations invalid: " + perr + " (1.." + std::to_string(b70::fork_kv::kMaxDst) +
                      " slots below " + std::to_string(eng.wide_slots) + ")";
            }
            if (!err.empty()) {
                reply("@@ERR bad_wide_args " + err);
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
            try {
                const auto t0 = std::chrono::steady_clock::now();
                bool forked = false;
                if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)   // the only one that fork_kv_ok() lets through
                    forked = b70::other_fork_slot_kv(eng.graph.get(), src, n_pos, dst.data(), static_cast<int>(dst.size()));
                if (!forked) {
                    reply("@@ERR no_fork_kv");
                    continue;
                }
                if (std::find(dst.begin(), dst.end(), 0) != dst.end()) {
                    eng.cur_pos = eng.graph->current_pos();
                    live_tokens.clear();
                    pending_tok = -1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("@@FKOK %zu %d %.2f\n", dst.size(), n_pos, ms);
                std::fflush(stdout);
            } catch (const std::invalid_argument& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // the graph checks the whole request before it changes a slot
            } catch (const std::exception& e) {
                failed(e);
            }
#endif
        } else if (cmd == "WC") {
            // Wave-14A (#128 arm B): WC <slot> <pos0> <compute_logits 0|1> <tok,tok,...> feeds one slot's
            // contiguous prompt rows [pos0, pos0 + n). Reply "@@WCOK <next|-1> <ms>".
            // Wave-36 (#641): an optional <future_tokens> field says how many more prompt rows this slot gets by WC.
            // Until a WC with 0 (or without the field) completes the slot, W / WN on it is an error. Graphs without
            // wide_cone=1 ignore the field.
            if (!eng.graph->supports_wide_batch() || eng.wide_slots <= 1 || !eng.graph->supports_slot_prefill()) {
                reply("@@ERR no_slot_chunk");
                continue;
            }
            int slot = -1, pos0 = -1, want = -1, future = 0;
            std::vector<int32_t> toks;
            std::string err;
            if ((fields.size() != 5 && fields.size() != 6) || !b70::cli::parse_int(fields[1], slot) ||
                !b70::cli::parse_int(fields[2], pos0) || !b70::cli::parse_int(fields[3], want) || (want != 0 && want != 1)) {
                err = "WC expects <slot> <pos0> <0|1> <tok,tok,...> [future_tokens]";
            } else if (fields.size() == 6 && (!b70::cli::parse_int(fields[5], future) || future < 0)) {
                err = "WC future_tokens must be an integer >= 0";
            } else if (slot < 0 || slot >= eng.wide_slots) {
                err = "slot " + std::to_string(slot) + " is out of range";
            } else {
                err = parse_wide_tokens(fields[4], vocab_limit, toks);
                if (err.empty() && (pos0 < 0 || static_cast<int64_t>(pos0) + static_cast<int64_t>(toks.size()) >
                                                    static_cast<int64_t>(eng.max_ctx)))
                    err = "rows exceed the context";
            }
            if (err.empty()) {
                if constexpr (requires { eng.wide_request_error(toks, std::vector<int32_t>{}, std::vector<int32_t>{}); }) {
                    err = eng.wide_request_error({toks[0]}, {slot}, {pos0});
                }
            }
            if (!err.empty()) {
                reply("@@ERR bad_wide_args " + err);
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
            try {
                const auto t0 = std::chrono::steady_clock::now();
                int32_t next = -1;
                if (wide_cone_ok) eng.graph->set_prefill_future_tokens(future);   // prefill_slot_chunk consumes it
                if constexpr (requires { eng.prefill_slot_chunk(slot, pos0, toks, true); }) {
                    next = eng.prefill_slot_chunk(slot, pos0, toks, want == 1);
                } else {
                    next = eng.graph->prefill_slot_chunk(slot, pos0, toks.data(), static_cast<int>(toks.size()),
                                                         want == 1);
                }
                if (slot == 0) {
                    eng.cur_pos = eng.graph->current_pos();
                    live_tokens.clear();
                    // Wide prefill does not populate serial sampling_history, and Dense clears serial state:
                    // disallow G/G2 serial continuation after WC (same contract as W/WN).
                    pending_tok = -1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("@@WCOK %d %.2f\n", next, ms);
                std::fflush(stdout);
            } catch (const b70::PrefillSliceRefused& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // a sliced chunk (WCS) is under way; nothing has changed
            } catch (const std::invalid_argument& e) {
                // Kernel launchers throw this type as well, after rows have changed. Only Gemma 4's check_slot_floor() refuses a
                // request with this text, and it does so before it changes a slot.
                if (std::string_view(e.what()).starts_with("Gemma4 SWA ring: slot ")) reply("@@ERR bad_wide_args " + one_line(e.what()));
                else failed(e);
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "WCS") {
            // WCS <slot> <pos0> <compute_logits 0|1> <tok,tok,...> -> "@@WCSOK <done 0|1> <next|-1> <next_layer> <total_layers> <ms>".
            // The client repeats the line until done is 1; the slot then is as after the WC with the same arguments. A refusal keeps the
            // chunk that is under way.
            if (!prefill_slice_ok()) {
                reply("@@ERR no_prefill_slice");
                continue;
            }
            int slot = -1, pos0 = -1, want = -1;
            std::vector<int32_t> toks;
            std::string err;
            if (fields.size() != 5 || !b70::cli::parse_int(fields[1], slot) || !b70::cli::parse_int(fields[2], pos0) ||
                !b70::cli::parse_int(fields[3], want) || (want != 0 && want != 1)) {
                err = "WCS expects <slot> <pos0> <0|1> <tok,tok,...>";
            } else if (slot < 0 || slot >= eng.wide_slots) {
                err = "slot " + std::to_string(slot) + " is out of range";
            } else {
                err = parse_wide_tokens(fields[4], vocab_limit, toks, static_cast<size_t>(std::max(1, eng.graph->max_prefill_chunk())));
                if (err.empty() && (pos0 < 0 || static_cast<int64_t>(pos0) + static_cast<int64_t>(toks.size()) >
                                                    static_cast<int64_t>(eng.max_ctx)))
                    err = "rows exceed the context";
            }
            if (!err.empty()) {
                reply("@@ERR bad_wide_args " + err);
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
            try {
                const auto t0 = std::chrono::steady_clock::now();
                b70::PrefillSliceStepResult res;
                bool ok = false;
                if constexpr (std::is_same_v<Engine, b70::UniversalEngine>) {   // the only one that prefill_slice_ok() lets through
                    ok = b70::other_prefill_slot_slice_step(eng.graph.get(), slot, pos0, toks.data(), static_cast<int>(toks.size()),
                                                            want == 1, res);
                    if (b70::Qwen4PrefillSliceStepResult q4; !ok &&
                        b70::qwen4_prefill_slot_slice_step(eng.graph.get(), slot, pos0, toks.data(), static_cast<int>(toks.size()),
                                                           want == 1, q4)) {
                        if (q4.refused) {
                            reply("@@ERR bad_wide_args " + one_line(q4.refused_msg));   // nothing has changed
                            continue;
                        }
                        ok = true;
                        res = {q4.done, q4.next_token, q4.next_layer, q4.total_layers};
                    }
                }
                if (!ok) {
                    reply("@@ERR no_prefill_slice");
                    continue;
                }
                if (slot == 0) {   // as after WC, and from the first slice on: it has already cut the slot back to pos0
                    eng.cur_pos = eng.graph->current_pos();
                    live_tokens.clear();
                    pending_tok = -1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("@@WCSOK %d %d %d %d %.2f\n", res.done ? 1 : 0, res.next_token, res.next_layer, res.total_layers, ms);
                std::fflush(stdout);
            } catch (const b70::PrefillSliceRefused& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // nothing has changed
            } catch (const std::exception& e) {
                failed(e);
            }
#endif
        } else if (cmd == "WCA") {
            // WCA -> "@@WCAOK <0|1>": drops the WCS chunk that is under way, if there is one (1). Its slot keeps the rows before pos0.
            if (!prefill_slice_ok()) {
                reply("@@ERR no_prefill_slice");
                continue;
            }
            if (fields.size() != 1) {
                reply("@@ERR bad_wide_args WCA takes no arguments");
                continue;
            }
#if !defined(ARCANE_DYNAMIC_PACKS) && !defined(B70_XE_LPG)
            bool aborted = false;
            bool rollback_failed = false;
            if constexpr (std::is_same_v<Engine, b70::UniversalEngine>)
                aborted = b70::other_abort_prefill_slot_slice(eng.graph.get()) ||
                          b70::qwen4_abort_prefill_slot_slice_checked(eng.graph.get(), &rollback_failed);
            if (aborted) eng.cur_pos = eng.graph->current_pos();
            if (rollback_failed) {
                needs_reset = true;
                pending_tok = -1;
                live_tokens.clear();
                reply("@@ERR failed WCA: recurrent state rollback failed; send R");
                continue;
            }
            std::printf("@@WCAOK %d\n", aborted ? 1 : 0);
            std::fflush(stdout);
#endif
        } else if (cmd == "WCB") {
            // #242 P0-2: WCB <S> <slot>:<pos0>:<want 0|1>:<tok,tok,...> x S: the WC chunks of S distinct slots in one pass, at most
            // max_prefill_chunk() rows in all. Reply "@@WCBOK <next|-1>,... <ms>", in request order. With wc_batch=1 only.
            if (!eng.graph->supports_wide_batch() || eng.wide_slots <= 1 || !eng.graph->supports_prefill_slots_batch()) {
                reply("@@ERR no_wcb");
                continue;
            }
            std::vector<WcbChunk> chunks;
            std::string err = parse_wcb_fields(fields, eng.wide_slots, eng.max_ctx, vocab_limit,
                                               std::min(256, eng.graph->max_prefill_chunk()), chunks);
            if constexpr (requires { eng.wide_request_error(std::vector<int32_t>{}, std::vector<int32_t>{}, std::vector<int32_t>{}); }) {
                for (size_t i = 0; err.empty() && i < chunks.size(); ++i)
                    err = eng.wide_request_error({chunks[i].toks[0]}, {chunks[i].slot}, {chunks[i].pos0});
            }
            if (!err.empty()) {
                reply("@@ERR bad_wide_args " + err);
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
            try {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<b70::SlotPrefillItem> items;
                items.reserve(chunks.size());
                bool slot0 = false;
                for (const WcbChunk& c : chunks) {
                    items.push_back({c.slot, c.pos0, c.toks.data(), static_cast<int>(c.toks.size()), c.want == 1});
                    slot0 |= c.slot == 0;
                }
                std::vector<int32_t> next(items.size(), -1);
                if constexpr (requires { eng.prefill_slots_batch(items, next); }) {
                    eng.prefill_slots_batch(items, next);
                } else {
                    eng.graph->prefill_slots_batch(items.data(), static_cast<int>(items.size()), next.data());
                }
                if (slot0) {   // as after WC: no serial continuation
                    eng.cur_pos = eng.graph->current_pos();
                    live_tokens.clear();
                    pending_tok = -1;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::string csv;
                for (const int32_t t : next) csv += (csv.empty() ? "" : ",") + std::to_string(t);
                std::printf("@@WCBOK %s %.2f\n", csv.c_str(), ms);
                std::fflush(stdout);
            } catch (const b70::PrefillSliceRefused& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // a sliced chunk (WCS) is under way; nothing has changed
            } catch (const std::invalid_argument& e) {
                // As in WC: this text comes only from the checks before the first change of a slot.
                if (std::string_view(e.what()).starts_with("Gemma4 SWA ring: slot ")) reply("@@ERR bad_wide_args " + one_line(e.what()));
                else failed(e);
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "W" || cmd == "WM" || cmd == "WN") {
            // W B slot:pos:tok ... ; WM B slot:pos:tok:max_new ... . Each WM reply field is one
            // slot's comma-separated verified tokens, in request order, followed by elapsed ms.
            // Wave-14A (#128 arm A): WN B slot:pos:tok:need ... (need 0|1) -> "@@WOK t0,t1,... <ms>", where a row
            // with need 0 may come back as -1 (the head is skipped when no row needs logits).
            const bool speculative = cmd == "WM";
            const bool masked = cmd == "WN";
            std::vector<int32_t> max_new;
            std::vector<uint8_t> needs;
            std::string err;
            if (masked) {
                if (!eng.graph->supports_wide_batch() || eng.wide_slots <= 1) {
                    reply("@@ERR no_wide_mask");
                    continue;
                }
                for (size_t i = 2; i < fields.size(); ++i) {
                    const auto sep = fields[i].rfind(':');
                    int need = -1;
                    if (sep == std::string_view::npos || !b70::cli::parse_int(fields[i].substr(sep + 1), need) ||
                        (need != 0 && need != 1)) {
                        err = "WN expects slot:pos:tok:need with need 0|1";
                        break;
                    }
                    needs.push_back(static_cast<uint8_t>(need));
                    fields[i] = fields[i].substr(0, sep);
                }
            }
            if (speculative) {
                if (!eng.graph->supports_wide_mtp()) {
                    reply("@@ERR no_wide_mtp");
                    continue;
                }
                for (size_t i = 2; i < fields.size(); ++i) {
                    const auto sep = fields[i].rfind(':');
                    int cap = 0;
                    if (sep == std::string_view::npos || !b70::cli::parse_int(fields[i].substr(sep + 1), cap) || cap < 1) {
                        err = "WM expects slot:pos:tok:max_new with max_new >= 1";
                        break;
                    }
                    max_new.push_back(cap);
                    fields[i] = fields[i].substr(0, sep);
                }
            }
            std::vector<b70::cli::WideTuple> tuples;
            if (err.empty())
                err = b70::cli::parse_wide_fields(fields, 1, std::max(1, eng.wide_slots), eng.max_ctx,
                                                   vocab_limit, tuples);
            std::vector<int32_t> slots, pos_arr, toks, out_next;
            for (const auto& t : tuples) {
                slots.push_back(t.slot);
                pos_arr.push_back(t.pos);
                toks.push_back(t.tok);
            }
            if constexpr (requires { eng.wide_request_error(toks, slots, pos_arr); }) {
                if (err.empty()) err = eng.wide_request_error(toks, slots, pos_arr);
            }
            if (!err.empty()) {
                reply("@@ERR bad_wide_args " + err);
                continue;
            }
            if (needs_reset) {
                reply("@@ERR needs_reset");
                continue;
            }
            try {
                auto t0 = std::chrono::steady_clock::now();
                std::vector<std::vector<int32_t>> output;
                if (speculative)
                    eng.graph->forward_wide_batch_mtp(toks.data(), slots.data(), pos_arr.data(), max_new.data(),
                                                      static_cast<int>(slots.size()), output);
                else if (masked) {
                    if constexpr (requires { eng.decode_wide_masked(toks, slots, pos_arr, needs, out_next); }) {
                        eng.decode_wide_masked(toks, slots, pos_arr, needs, out_next);
                    } else {
                        eng.decode_wide(toks, slots, pos_arr, out_next);
                    }
                }
                else
                    eng.decode_wide(toks, slots, pos_arr, out_next);
                bool touched_slot0 = false;
                for (size_t i = 0; i < slots.size(); ++i)
                    if (slots[i] == 0) {
                        touched_slot0 = true;
                        pending_tok = wide_mtp_session ? (speculative ? output[i].back() : out_next[i]) : -1;
                    }
                if (wide_mtp_session || touched_slot0) eng.cur_pos = eng.graph->current_pos();
                live_tokens.clear();
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (speculative) {
                    std::printf("@@WMTOK");
                    for (const auto& row : output) {
                        for (size_t i = 0; i < row.size(); ++i) std::printf("%c%d", i ? ',' : ' ', row[i]);
                    }
                } else if (masked) {
                    std::printf("@@WOK ");
                    for (size_t i = 0; i < out_next.size(); ++i) std::printf("%s%d", i ? "," : "", out_next[i]);
                } else {
                    std::printf("@@WTOK");
                    for (int32_t nt : out_next) std::printf(" %d", nt);
                }
                std::printf(" %.2f\n", ms);
                std::fflush(stdout);
            } catch (const b70::PrefillSliceRefused& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // a sliced chunk (WCS) is under way; nothing has changed
            } catch (const std::invalid_argument& e) {
                // Kernel launchers throw this type as well, after rows have changed. Only Gemma 4's check_slot_floor() refuses a
                // request with this text, and it does so before it changes a slot.
                if (std::string_view(e.what()).starts_with("Gemma4 SWA ring: slot ")) reply("@@ERR bad_wide_args " + one_line(e.what()));
                else failed(e);
            } catch (const std::exception& e) {
                failed(e);
            }
        } else if (cmd == "G" || cmd == "G2") {
            // G2 opts into terminal metadata; keep legacy G byte-compatible.
            int max_gen = 64;
            std::vector<int32_t> stops;
            if (fields.size() > 1 && (!b70::cli::parse_int(fields[1], max_gen) || max_gen < 0)) {
                reply("@@ERR bad_request G: max_gen must be an integer >= 0");
                continue;
            }
            bool bad = false;
            for (size_t i = 2; i < fields.size() && !bad; ++i) {
                int st = 0;
                bad = !b70::cli::parse_int(fields[i], st);
                stops.push_back(st);
            }
            if (bad) {
                reply("@@ERR bad_request G: stop ids must be integers");
                continue;
            }
            if (needs_reset) {
                pending_tok = -1;
                reply("@@ERR needs_reset");
                continue;
            }
            if (has_active_prefill_slice()) {   // before the pending token goes out
                reply(std::string("@@ERR bad_wide_args ") + slice_busy);
                continue;
            }
            const bool constrained = json_state->active();
            if (constrained) {
                if (!json_state->match_stops(stops)) {
                    reply("@@ERR bad_request G: stop ids do not match J");
                    continue;  // keep the pending prediction for a corrected request
                }
            } else {
                if (tok && tok->is_muse_arch() && stops.empty()) stops = tok->default_stop_ids();
                if (stops.empty() && eng.cfg.eos_id >= 0) stops.push_back(eng.cfg.eos_id);
                if (eng.cfg.eot_id >= 0) stops.push_back(eng.cfg.eot_id);
            }

            auto is_stop = [&](int32_t id) {
                for (int32_t s : stops) if (s == id) return true;
                return false;
            };

            auto t0 = std::chrono::steady_clock::now();
            int gen_n = 0;
            int32_t cur = pending_tok;
            pending_tok = -1;
            bool ended_early = false;
            bool cancelled = is_cancelled();   // before the pending token goes out
            std::vector<int32_t> step_toks;
            auto track_step = [&](int32_t fed, const int32_t* out, size_t n_out, int prev_pos) {
                // The tokens of this request stay valid either way; only a later KP or F could build on the wrong rows.
                if (!b70::serve::sync_after_step(live_tokens, fed, out, n_out, prev_pos, eng.cur_pos)) needs_reset = true;
            };
            char out_buf[256];
            try {
                HiddenCapture capture(tts_of(), dynamic_cast<b70::Qwen35TapInterface*>(eng.graph.get()));
                if (eng.mtp_draft_count() > 0) step_toks.reserve(size_t(eng.mtp_draft_count()) + 1);
                if (!cancelled && gen_n < max_gen && cur >= 0) {
                    if (constrained) eng.graph->json_commit(cur);
                    if (is_stop(cur)) {
                        std::printf("@@EOS %d\n", cur);
                        std::fflush(stdout);
                        cur = -1;
                    } else {
                        std::printf("@@TOK %d\n", cur);
                        std::fflush(stdout);
                        gen_n++;
                    }
                }
                // Feeding `cur` writes position cur_pos, so a step is legal while cur_pos < max_ctx; a speculative
                // step emits at most as many tokens as positions remain.
                while (!cancelled && gen_n < max_gen && cur >= 0 && eng.cur_pos < eng.max_ctx) {
                    if ((cancelled = is_cancelled())) break;
                    const int prev_pos = eng.cur_pos;
                    if (eng.mtp_draft_count() > 0) {
                        const int rem = std::min(max_gen - gen_n, eng.max_ctx - eng.cur_pos);
                        eng.decode_step_mtp(cur, rem, step_toks, nullptr, nullptr, &stops);
                        track_step(cur, step_toks.data(), step_toks.size(), prev_pos);
                        if ((cancelled = is_cancelled())) break;
                        if (step_toks.empty()) { ended_early = true; break; }
                        int bpos = 0;
                        bool stopped = false;
                        for (size_t si = 0; si < step_toks.size(); ++si) {
                            int32_t t = step_toks[si];
                            if (constrained) eng.graph->json_commit(t);
                            if (is_stop(t)) {
                                bpos += std::snprintf(out_buf + bpos, sizeof(out_buf) - static_cast<size_t>(bpos), "@@EOS %d\n", t);
                                ended_early = true;
                                stopped = true;
                                break;
                            }
                            bpos += std::snprintf(out_buf + bpos, sizeof(out_buf) - static_cast<size_t>(bpos), "@@TOK %d\n", t);
                            gen_n++;
                            cur = t;
                            if (gen_n >= max_gen) { stopped = true; break; }
                        }
                        if (bpos > 0) {
                            std::fwrite(out_buf, 1, static_cast<size_t>(bpos), stdout);
                            std::fflush(stdout);
                        }
                        if (stopped) break;
                    } else {
                        const int32_t fed = cur;
                        cur = eng.decode_step(fed);
                        track_step(fed, &cur, 1, prev_pos);
                        if (capture && eng.cur_pos == prev_pos + 1) {
                            capture.collect(&fed, 1);
                            commit_capture(capture);
                        }
                        if ((cancelled = is_cancelled())) break;
                        if (constrained) eng.graph->json_commit(cur);
                        if (cur < 0) break;
                        if (is_stop(cur)) {
                            std::printf("@@EOS %d\n", cur);
                            std::fflush(stdout);
                            ended_early = true;
                            break;
                        }
                        std::printf("@@TOK %d\n", cur);
                        std::fflush(stdout);
                        gen_n++;
                    }
                }
            } catch (const b70::PrefillSliceRefused& e) {
                reply("@@ERR bad_wide_args " + one_line(e.what()));   // the graph refuses before it changes anything
                continue;
            } catch (const std::exception& e) {
                failed(e);
                continue;
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const bool context_limit = !cancelled && !ended_early && cur >= 0 && gen_n < max_gen && eng.cur_pos >= eng.max_ctx;
            std::printf("@@DONE %d %.2f%s%s\n", gen_n, ms,
                        cmd != "G2" ? "" : cancelled ? " reason=cancelled" : context_limit ? " reason=context" : "",
                        constrained ? (json_state->complete() ? " json_complete=1" : " json_complete=0") : "");
            std::fflush(stdout);
            // A cancelled request clears its counters but saves no snapshot: the client is waiting for the next command,
            // and the rows stay live.
            eng.graph->set_last_req_cancelled(cancelled);
            try {
                eng.finish_request();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[b70_engine] WARN: finish_request failed: %s\n", e.what());
                needs_reset = true;
                pending_tok = -1;
                live_tokens.clear();
            }
            eng.graph->set_last_req_cancelled(false);
        } else {
            reply("@@ERR unknown_cmd");
        }
    }
}

template <class Engine>
static int run_wide_bench(
    Engine& eng, int B, const std::vector<int32_t>& user_prompt, int gen_n
) {
    if (!eng.graph || !eng.graph->supports_wide_batch()) {
        std::fprintf(stderr, "[b70_engine] ERROR: architecture '%s' does not support wide-batch mode\n",
                     eng.cfg.arch.c_str());
        return 1;
    }
    if (B <= 0 || B > eng.wide_slots) {
        std::fprintf(stderr, "[b70_engine] ERROR: --wide-bench %d exceeds allocated slots=%d\n", B, eng.wide_slots);
        return 1;
    }

    auto safe_tok = [&](int64_t raw) -> int32_t {
        int64_t v = std::max<int64_t>(1, eng.cfg.vocab_size);
        int32_t t = static_cast<int32_t>(((raw % v) + v) % v);
        while (t == eng.cfg.eos_id || t == eng.cfg.eot_id) {
            t = static_cast<int32_t>((static_cast<int64_t>(t) + 1) % v);
        }
        return t;
    };

    const int32_t bos = (eng.cfg.bos_id >= 0) ? eng.cfg.bos_id : 1;
    std::vector<std::vector<int32_t>> slot_prompts(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        if (!user_prompt.empty()) {
            slot_prompts[static_cast<size_t>(b)] = user_prompt;
            if (b > 0 && !(user_prompt.size() == 1 && eng.cfg.bos_id >= 0 && user_prompt[0] == eng.cfg.bos_id)) {
                slot_prompts[static_cast<size_t>(b)].back() =
                    safe_tok(static_cast<int64_t>(user_prompt.back()) + static_cast<int64_t>(b) * 7);
            }
        } else {
            slot_prompts[static_cast<size_t>(b)] = {
                bos,
                safe_tok(static_cast<int64_t>(bos) + 11 + static_cast<int64_t>(b) * 3),
                safe_tok(static_cast<int64_t>(bos) + 37 + static_cast<int64_t>(b) * 5),
                safe_tok(static_cast<int64_t>(bos) + 73 + static_cast<int64_t>(b) * 11),
            };
        }
    }

    const int P = static_cast<int>(slot_prompts[0].size());
    if (gen_n > eng.max_ctx - P) {
        std::fprintf(stderr, "[b70_engine] ERROR: prompt(%d) + gen(%d) exceeds max_ctx(%d)\n",
                     P, gen_n, eng.max_ctx);
        return 1;
    }

    eng.reset();
    const bool wide_spec = eng.graph->supports_wide_mtp();
    const int draft_k = wide_spec ? eng.mtp_draft_count() : 0;
    const bool wide_df2 = wide_spec && std::string_view(eng.spec_kind()) == "dflash2";
    std::vector<int32_t> slots(static_cast<size_t>(B));
    std::vector<int32_t> pos_arr(static_cast<size_t>(B));
    std::vector<int32_t> toks(static_cast<size_t>(B));
    std::vector<int32_t> out_next(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) slots[static_cast<size_t>(b)] = b;

    auto t0 = std::chrono::steady_clock::now();
    if (wide_df2 && P > b70::qdf2::WIN) {
        for (int b = 0; b < B; ++b)
            if (!eng.set_runtime_option("wide_prefill_end_" + std::to_string(b), P))
                throw std::runtime_error("cannot set wide DFlash-2 prefill length");
    }
    for (int p = 0; p < P; ++p) {
        for (int b = 0; b < B; ++b) {
            toks[static_cast<size_t>(b)] = slot_prompts[static_cast<size_t>(b)][static_cast<size_t>(p)];
            pos_arr[static_cast<size_t>(b)] = p;
        }
        eng.decode_wide(toks, slots, pos_arr, out_next);
    }
    auto t1 = std::chrono::steady_clock::now();
    double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<std::vector<int32_t>> wide_gen(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        wide_gen[static_cast<size_t>(b)].reserve(static_cast<size_t>(gen_n + 1));
        wide_gen[static_cast<size_t>(b)].push_back(out_next[static_cast<size_t>(b)]);
    }

    int total_drafted = 0, total_accepted = 0, steps = 0;
    std::vector<int32_t> max_new;
    std::vector<std::vector<int32_t>> output;
    auto t2 = std::chrono::steady_clock::now();
    if (wide_spec) {
        for (;;) {
            slots.clear();
            pos_arr.clear();
            toks.clear();
            max_new.clear();
            for (int b = 0; b < B; ++b) {
                const int emitted = static_cast<int>(wide_gen[b].size()) - 1;  // first token came from prefill
                if (emitted == gen_n) continue;
                slots.push_back(b);
                pos_arr.push_back(P + emitted);
                toks.push_back(wide_gen[b].back());
                max_new.push_back(std::min(draft_k + 1, gen_n - emitted));
            }
            if (slots.empty()) break;
            int drafted = 0, accepted = 0;
            eng.graph->forward_wide_batch_mtp(toks.data(), slots.data(), pos_arr.data(), max_new.data(),
                                              static_cast<int>(slots.size()), output, &drafted, &accepted);
            if (output.size() != slots.size()) throw std::runtime_error("wrong wide MTP batch size");
            for (size_t i = 0; i < slots.size(); ++i) {
                if (output[i].empty() || output[i].size() > static_cast<size_t>(max_new[i]))
                    throw std::runtime_error("wrong wide MTP emission count");
                auto& sequence = wide_gen[slots[i]];
                sequence.insert(sequence.end(), output[i].begin(), output[i].end());
            }
            total_drafted += drafted;
            total_accepted += accepted;
            ++steps;
        }
    } else {
        for (; steps < gen_n; ++steps) {
            std::fill(pos_arr.begin(), pos_arr.end(), P + steps);
            toks = out_next;
            eng.decode_wide(toks, slots, pos_arr, out_next);
            for (int b = 0; b < B; ++b) wide_gen[b].push_back(out_next[b]);
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    const int pref_toks = B * P;
    const int dec_toks  = B * gen_n;
    const double pref_agg_tps = pref_toks * 1000.0 / std::max(pref_ms, 1e-3);
    const double dec_agg_tps  = dec_toks  * 1000.0 / std::max(dec_ms,  1e-3);
    const double dec_slot_tps = gen_n     * 1000.0 / std::max(dec_ms,  1e-3);
    const double step_ms      = dec_ms / std::max(steps, 1);

    std::printf("WIDE_PREFILL B=%d P=%d (%d tok) in %.2f ms (%.1f agg tok/s)\n",
                B, P, pref_toks, pref_ms, pref_agg_tps);
    std::printf("WIDE_DECODE  B=%d gen=%d (%d tok) in %.2f ms | %.2f agg tok/s | %.2f tok/s/slot | %.2f ms/step [kv=%s, tp=%zu, slots=%d, ctx=%d, mtp=%d]",
                B, gen_n, dec_toks, dec_ms, dec_agg_tps, dec_slot_tps, step_ms,
                engine_kv_name(eng), eng.cards.size(), eng.wide_slots, eng.max_ctx, draft_k);
    if (wide_spec) {
        std::printf(" | spec_kind=%s accept=%d/%d (%.2f%%)", eng.spec_kind(), total_accepted, total_drafted,
                    100.0 * total_accepted / std::max(1, total_drafted));
    }
    std::printf("\n");

    // Exact parity check of slots 0..B-1 against single-slot forward_chunk
    const int default_parity = (wide_spec || B * gen_n <= 256) ? gen_n : std::min(gen_n, std::max(8, 10 - P));
    const int req_parity = b70::env_int("B70_WIDE_PARITY_STEPS", default_parity);
    const int parity_steps = (req_parity < 0) ? gen_n : std::min(gen_n, req_parity);
    bool parity_failed = false;
    if (parity_steps > 0) {
        int matched_toks = 0;
        int total_toks = 0;
        int exact_slots = 0;
        int first_bad_slot = -1, first_bad_step = -1;
        int32_t first_bad_wide = -1, first_bad_ref = -1;

        for (int b = 0; b < B; ++b) {
            // The reference prompt goes through prefill(), in steps of the graph's largest prompt step (the native
            // wide graph takes at most 512 positions per forward_chunk).
            eng.reset();
            if (wide_spec && !eng.set_runtime_option(wide_df2 ? "dflash" : "mtp", 0))
                throw std::runtime_error("cannot disable speculation for the single-sequence greedy reference");
            int32_t ref_tok = -1;
            if (eng.cfg.arch == "gemma4" && B >= 2 && B <= 8 && !slot_prompts[static_cast<size_t>(b)].empty()) {
                // Match decode_wide's tokenwise M=1 prompt replay so reference prompt KV never drifts via XMX prefill.
                const auto& sp = slot_prompts[static_cast<size_t>(b)];
                for (size_t p = 0; p < sp.size(); ++p) {
                    ref_tok = eng.forward_chunk(&sp[p], 1, p + 1 == sp.size());
                }
            } else {
                ref_tok = eng.prefill(slot_prompts[static_cast<size_t>(b)]);
            }
            bool slot_ok = true;
            ++total_toks;
            if (ref_tok == wide_gen[static_cast<size_t>(b)][0]) {
                ++matched_toks;
            } else {
                slot_ok = false;
                if (first_bad_slot < 0) {
                    first_bad_slot = b; first_bad_step = 0;
                    first_bad_wide = wide_gen[static_cast<size_t>(b)][0];
                    first_bad_ref  = ref_tok;
                }
            }
            for (int step = 0; step < parity_steps; ++step) {
                ref_tok = eng.forward_chunk(&ref_tok, 1, true);
                ++total_toks;
                const int32_t wtok = wide_gen[static_cast<size_t>(b)][static_cast<size_t>(step + 1)];
                if (ref_tok == wtok) {
                    ++matched_toks;
                } else {
                    slot_ok = false;
                    if (first_bad_slot < 0) {
                        first_bad_slot = b; first_bad_step = step + 1;
                        first_bad_wide = wtok;
                        first_bad_ref  = ref_tok;
                    }
                }
            }
            if (slot_ok) ++exact_slots;
        }
        const double match_pct = 100.0 * static_cast<double>(matched_toks) / std::max(total_toks, 1);
        std::printf("WIDE_PARITY  slots=0..%d steps=%d/%d | tokens=%d/%d (%.2f%%) | exact_slots=%d/%d [%s]\n",
                    B - 1, parity_steps, gen_n, matched_toks, total_toks, match_pct,
                    exact_slots, B, (exact_slots == B) ? "EXACT PASS" : "DIFF");
        parity_failed = (first_bad_slot >= 0);
        if (parity_failed) {
            std::printf("WIDE_PARITY_FIRST_DIFF slot=%d step=%d wide=%d ref=%d\n",
                        first_bad_slot, first_bad_step, first_bad_wide, first_bad_ref);
        }
    }

    std::printf("SLOT0_TOKENS ");
    for (size_t i = 0; i < wide_gen[0].size(); ++i) {
        std::printf("%s%d", i ? "," : "", wide_gen[0][i]);
    }
    std::printf("\n");
    return parity_failed ? 1 : 0;
}

// Token ids of a raw --prompt. Gemma-4 needs <bos> first and produces garbage without it. Like llama.cpp, add it even if the
// GGUF says add_bos_token = false, and never twice. mistral3 gets <s> when its GGUF asks for it, also once. Every other
// architecture gets the text as written, as before.
static std::vector<int32_t> encode_raw_prompt(const b70::GGUFTokenizer& tok, std::string_view text) {
    std::vector<int32_t> ids = tok.encode(text, tok.is_muse_arch() || tok.arch == "nemochonk", true);
    if ((tok.arch == "gemma4" || (tok.arch == "mistral3" && tok.add_bos)) && tok.bos_id >= 0 &&
        (ids.empty() || ids.front() != tok.bos_id))
        ids.insert(ids.begin(), tok.bos_id);
    return ids;
}

static std::string path_basename(const char* p) {
    if (!p) return "";
    std::string_view sv(p);
    auto slash = sv.find_last_of("/\\");
    return std::string(slash == std::string_view::npos ? sv : sv.substr(slash + 1));
}

static bool is_inkling2_arch(std::string_view arch) {
    return arch == "inkling2" || arch == "inkling2_loop";
}

// M9: the legacy Mega-Win #62 Inkling-2-Mini backend is no longer compiled in. Every way into it prints this and the
// caller exits 2; the historical sources stay under experiments/own-xpu-runtime/inkling2/ for reference only.
static int inkling2_legacy_retired(const char* what) {
    std::fprintf(stderr,
                 "ERROR: %s asks for the legacy Mega-Win #62 Inkling-2-Mini backend, which was retired in M9 and is no\n"
                 "       longer built into b70_engine. All Inkling-2-Mini modes run on the native graphs: --model <gguf> with\n"
                 "       --card N or --cards 0,1 / 0,1,2,3 (1x / TP2 / TP4), --draft <dflash2.gguf> (DFlash-2), --slots 2..32\n"
                 "       (wide, one card), --vision <mmproj.gguf>, --cache-save / --cache-load <file> (INKN0002 prefix\n"
                 "       state). 2-card Split+Pipe (INK_SPLIT_PIPE) has no native replacement; use TP2 instead.\n",
                 what);
    return 2;
}

static bool env_flag_on(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// Fast, zero-GPU GGUF header metadata peeker for a string KV key (e.g. `general.architecture` or `clip.projector_type`).
// Only reads the leading KV table (never maps tensors or touches any GPU).
static std::string peek_gguf_string_key(const std::string& path, std::string_view want_key) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    auto rd_u32 = [&](uint32_t& v) -> bool {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), 4));
    };
    auto rd_u64 = [&](uint64_t& v) -> bool {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), 8));
    };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd_u64(n) || n > (1ull << 24)) return false;
        s.resize(static_cast<size_t>(n));
        if (n == 0) return true;
        return static_cast<bool>(f.read(s.data(), static_cast<std::streamsize>(n)));
    };
    auto skip_bytes = [&](uint64_t n) -> bool {
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(f);
    };
    auto scalar_size = [](uint32_t t) -> uint64_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_val = [&](uint32_t t) -> bool {
        if (t == 8) {
            uint64_t n = 0;
            return rd_u64(n) && skip_bytes(n);
        }
        if (t == 9) {
            uint32_t at = 0;
            uint64_t cnt = 0;
            if (!rd_u32(at) || !rd_u64(cnt)) return false;
            if (at == 8) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t n = 0;
                    if (!rd_u64(n) || !skip_bytes(n)) return false;
                }
                return true;
            }
            const uint64_t sz = scalar_size(at);
            return sz > 0 && skip_bytes(sz * cnt);
        }
        const uint64_t sz = scalar_size(t);
        return sz > 0 && skip_bytes(sz);
    };

    char magic[4] = {};
    if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return "";
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd_u32(ver) || (ver != 2 && ver != 3) || !rd_u64(n_tensors) || !rd_u64(n_kv)) return "";
    (void)n_tensors;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!rd_str(key) || !rd_u32(vtype)) return "";
        if (key == want_key && vtype == 8) {
            std::string val;
            return rd_str(val) ? val : "";
        }
        if (!skip_val(vtype)) return "";
    }
    return "";
}

static std::string peek_gguf_architecture(const std::string& path) {
    return peek_gguf_string_key(path, "general.architecture");
}

// Native Inkling-2-Mini (Wave-8V): b70::NativeInklingEngine (src/models/model_factories.hpp), implemented in
// src/models/inkling2_tu.cpp so this TU never includes the Inkling graph headers.

#ifndef ARCANE_VERSION
#define ARCANE_VERSION "v2.12-universal"   // as VERSION in scripts/make-release.sh
#endif

int main(int argc, char** argv) {
    if (!b70::set_binary_stdio()) {
        std::fprintf(stderr, "Cannot set binary mode on stdin/stdout\n");
        return 1;
    }
    // These are private CLI-to-factory handoffs. An inherited path must never attach an encoder (any platform).
    unset_env_var("B70_QWEN35_VISION_PATH");
    unset_env_var("B70_QWEN35_AUDIO_PATH");
    unset_env_var("B70_QWEN35_TTS_PATH");
    unset_env_var("B70_QWEN35_TOKEN2WAV_DIR");
    unset_env_var(b70::lora::kSpecsEnv);
    unset_env_var("B70_GEMMA4_VISION_PATH");
    unset_env_var("B70_QWEN4_VISION_PATH");
    unset_env_var("B70_LFM_VISION_PATH");
    unset_env_var("B70_MUSE_VISION_PATH");
    unset_env_var("B70_LFM3_DSPARK_DRAFT");
    unset_env_var("B70_LFM3_DSPARK_K");
    // 1) M9: the retired Mega-Win #62 entry points (ink_run / ink_run_multi names, explicit submodes, positional
    //    `<gguf> <card> <tokens> ...` invocation) exit 2 with an explanation instead of running anything.
    const std::string prog_name = path_basename(argc > 0 ? argv[0] : nullptr);
    if (prog_name == "ink_run" || prog_name == "ink_run_multi") return inkling2_legacy_retired(prog_name.c_str());
    if (argc > 1) {
        std::string_view a1(argv[1]);
        if (a1 == "--inkling2-single" || a1 == "--inkling2-wide" || a1 == "-multi-bench")
            return inkling2_legacy_retired(argv[1]);
        if (argc >= 4 && !a1.empty() && a1[0] != '-' && is_inkling2_arch(peek_gguf_architecture(std::string(a1))))
            return inkling2_legacy_retired("positional <gguf> <card> <tokens> invocation");
    }

    std::string model_path;
    std::string ple_path;
    std::string mtp_weights;
    std::string dump_logits_path, dump_hidden_path;
    if (const char* path = std::getenv("B70_MTP_WEIGHTS")) mtp_weights = path;
    std::string ple_vram_mode;   // R3: --ple-vram[=full|partial] -> B70_PLE_VRAM (default off)
    std::string draft_path;
    std::string vision_path;
    std::string audio_path;   // Wave-75M4A2: MiniCPM-o 5.5 audio encoder GGUF
    std::string tts_path, token2wav_dir;   // Wave-75M4B2: MiniCPM-o 5.5 Talker GGUF and token2wav directory
    std::vector<b70::lora::LoraSpec> lora_specs;   // --lora <adapter.gguf>[:scale], repeatable: the deltas add up
    std::string cache_load, cache_save;   // M7: Inkling-2 prefix state files (--cache-load / --cache-save)
    // Wave-18N (#416): Dense --serve exact-prefix checkpoint directory and byte budget (PC save|load).
    std::string prefix_cache_dir;
    uint64_t prefix_cache_max_bytes = b70::pckpt::kDefaultMaxBytes;
    bool prefix_cache_max_given = false;
    std::string dflash_dir;   // Wave-8B: native Qwen4 DFlash-2 drafter (safetensors dir); --spec = max drafts
    int spec_k = -1;
    bool force_wide = false;
    bool print_dispatch = false;
    int card = b70::env_int("B70_CARD", b70::env_int("INK_CARD", 0));
    bool card_given = false;
    bool cards_given = false;
    bool replica_cards_given = false;
    bool pci_cards_given = false;
    std::string cards_csv;
    std::string pci_cards_csv;
    int max_ctx = 8192;
    int slots = 1;
    int mtp_draft = -1;
    bool lookup_explicit = false;
    int lookup_k = std::clamp(b70::env_int("B70_PROMPT_LOOKUP", 0), 0, 7);
    b70::AdaptiveMtpConfig mtp_adaptive{};
    mtp_adaptive.enabled = b70::env_flag("B70_MTP_ADAPTIVE", false);
    bool mtp_tau_explicit = false;
    bool mtp_tau_cum_explicit = false;
    bool mtp_decay_explicit = false;
    bool mtp_drop_tail_explicit = false;
    int mtp_min_nd_cli = -1;
    if (const char* s = std::getenv("B70_MTP_TAU"))         { mtp_adaptive.tau_step    = std::strtof(s, nullptr); mtp_tau_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_TAU_CUM"))     { mtp_adaptive.tau_cum     = std::strtof(s, nullptr); mtp_tau_cum_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_TAU_SKIP"))    mtp_adaptive.tau_skip    = std::strtof(s, nullptr);
    if (const char* s = std::getenv("B70_MTP_DEPTH_DECAY")) { mtp_adaptive.depth_decay = std::strtof(s, nullptr); mtp_decay_explicit = true; }
    if (const char* s = std::getenv("B70_MTP_DROP_TAIL"); s && s[0] != '\0') {
        mtp_adaptive.drop_tail = b70::env_flag("B70_MTP_DROP_TAIL", mtp_adaptive.drop_tail);
        mtp_drop_tail_explicit = true;
    }
    int wide_bench = 0;
    bool q8_kv = false;
    bool fp4_kv = false;
    bool kv_explicit = false;
    // Wave-8E quality/speed mode: --mode/--quality (default lossless, or B70_MODE), --speed-topk, --speed-delta.
    b70::QualityMode quality = b70::QualityMode::Lossless;
    bool mode_explicit = false;
    if (const char* s = std::getenv("B70_MODE"); s && s[0] != '\0') {
        if (!b70::parse_quality_mode(s, quality)) {
            std::fprintf(stderr, "ERROR: B70_MODE=%s: expected lossless, balanced or speed\n", s);
            return 2;
        }
        mode_explicit = true;
    }
    // Wave-8G TP decode wire: --decode-wire auto|f32|bf16 (or B70_TP_DECODE_WIRE), default auto.
    b70::DecodeWire decode_wire = b70::DecodeWire::Auto;
    if (const char* s = std::getenv("B70_TP_DECODE_WIRE"); s && s[0] != '\0') {
        if (!b70::parse_decode_wire(s, decode_wire)) {
            std::fprintf(stderr, "ERROR: B70_TP_DECODE_WIRE=%s: expected auto, f32 or bf16\n", s);
            return 2;
        }
    }
    bool embed_host_explicit = false, embed_host_cli = false;
    bool moe_host_gb_explicit = false;
    std::string moe_host_gb_cli;
    bool xeh_explicit = false;
    std::string xeh_cli;
    bool prefill_borrow_explicit = false, prefill_borrow_cli = false;
    // Direct GPU P2P toggle: --p2p auto|off or --no-p2p (overrides B70_TP_P2P when given; default honors B70_TP_P2P or auto).
    bool p2p_explicit = false;
    bool spec_explicit = false;
    bool mtp_explicit = false;
    bool p2p_enabled = b70::env_flag("B70_TP_P2P", true);
    auto parse_p2p_val = [&](const char* flag, const char* v) -> bool {
        if (std::strcmp(v, "auto") == 0) {
            p2p_enabled = true;
            p2p_explicit = true;
            return true;
        }
        if (std::strcmp(v, "off") == 0) {
            p2p_enabled = false;
            p2p_explicit = true;
            return true;
        }
        std::fprintf(stderr, "ERROR: %s %s: expected auto or off\n", flag, v);
        return false;
    };
    int speed_topk_cli = -1;       // -1 = unset (speed default 6), 0 = every expert
    bool speed_delta_set = false;
    float speed_delta_cli = 0.0f;
    bool serve = false;
    bool tokenize_only = false;
    // Retain the original value until the architecture is known. For example,
    // DeepSeek uses "1" as a numeric budget and "max" differs from "xhigh".
    std::string requested_effort;
    auto check_effort = [&](std::string_view arch) {
        if (arch == "deepseek41") {
            if (b70::deepseek41_effort_budget(requested_effort) < 0)
                throw std::invalid_argument("DeepSeek 4.1 expects none, minimal, low, medium, high, xhigh, max or 1..100");
        } else if (!requested_effort.empty() && !b70::normalize_reasoning_effort(requested_effort)) {
            throw std::invalid_argument("Numeric reasoning budgets require DeepSeek 4.1");
        }
    };
    auto chat_effort = [&](const b70::GGUFTokenizer& tok) -> std::string_view {
        if (tok.arch == "deepseek41") return requested_effort;
        const char* normalized = b70::normalize_reasoning_effort(requested_effort);
        if (tok.is_nemochonk_arch()) {
            // Omitted effort lets the NemoChonk template default apply ("high"); explicit off/none opts out.
            if (requested_effort.empty()) return "";
            if (requested_effort == "off" || requested_effort == "none" || requested_effort == "low" ||
                requested_effort == "high" || requested_effort == "max" || requested_effort == "xhigh")
                return requested_effort;
            return normalized ? normalized : "off";
        }
        if (tok.is_inkling_arch() || tok.is_muse_arch()) {
            if (b70::inkling_effort_level(requested_effort)) return requested_effort;
            if (normalized && std::string_view(normalized) == "off") return "none";
        }
        return normalized ? normalized : "off";
    };
    bool has_prompt = false;
    bool has_chat = false;
    std::string prompt_text;
    std::string chat_text;
    std::string system_text;
    std::string tokens_csv;
    std::string decode_csv;
    int gen_n = 32;

    // Integer options are parsed here, with the first error reported after the loop.
    std::string bad_number;
    b70::sampler::SamplingParams cli_sampling{};   // Wave-10B --temp/--top-p/--top-k/--min-p/--repeat-*/--seed
    auto int_arg = [&](const std::string& name, const char* v, int& out) {
        if (!b70::cli::parse_int(v, out) && bad_number.empty()) bad_number = name + " " + v;
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--ple-vram" || a == "--ple-vram=full" || a == "--ple-vram=1") ple_vram_mode = "1";
        else if (a == "--ple-vram=partial") ple_vram_mode = "partial";
        else if (a == "--no-ple-vram" || a == "--ple-vram=off" || a == "--ple-vram=0") ple_vram_mode = "0";
        else if (a.rfind("--ple-vram=", 0) == 0) {
            std::fprintf(stderr, "ERROR: invalid %s (use --ple-vram[=full|partial|off] or --no-ple-vram)\n", a.c_str());
            return 2;
        }
        else if (a == "--draft") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "ERROR: --draft needs a file path\n");
                return 2;
            }
            draft_path = argv[++i];
        }
        else if (a == "--vision" || a == "--audio" || a == "--tts" || a == "--token2wav" || a == "--cache-load" ||
                 a == "--cache-save") {
            // A path must follow (not missing, empty, or another option): exit 2 before anything else.
            std::string& out = a == "--vision" ? vision_path : a == "--audio" ? audio_path
                             : a == "--tts" ? tts_path : a == "--token2wav" ? token2wav_dir
                             : a == "--cache-load" ? cache_load : cache_save;
            if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "ERROR: %s needs a %s path\n", a.c_str(), a == "--token2wav" ? "directory" : "file");
                return 2;
            }
            out = argv[++i];
        }
        else if (a == "--lora") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "ERROR: --lora needs <adapter.gguf>[:scale]\n");
                return 2;
            }
            b70::lora::LoraSpec spec;
            if (const std::string err = b70::lora::parse_lora_spec(argv[++i], spec); !err.empty()) {
                std::fprintf(stderr, "ERROR: --lora: %s\n", err.c_str());
                return 2;
            }
            if (spec.path.find('\n') != std::string::npos) {   // the factory handoff holds one adapter per line
                std::fprintf(stderr, "ERROR: --lora: the path must not contain a newline\n");
                return 2;
            }
            lora_specs.push_back(std::move(spec));
        }
        else if (a == "--prefix-cache-dir") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "ERROR: --prefix-cache-dir needs a directory path\n");
                return 2;
            }
            prefix_cache_dir = argv[++i];
        }
        else if (a == "--prefix-cache-max-bytes") {
            uint64_t v = 0;
            if (i + 1 >= argc || !parse_sampling_u64(argv[i + 1], v) || v == 0) {
                std::fprintf(stderr, "ERROR: --prefix-cache-max-bytes needs an unsigned integer > 0 (got '%s')\n",
                             i + 1 < argc ? argv[i + 1] : "");
                return 2;
            }
            ++i;
            prefix_cache_max_bytes = v;
            prefix_cache_max_given = true;
        }
        else if (a == "--mtp-weights" || a == "--dflash") {
            if (i + 1 >= argc || !argv[i + 1][0] || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "ERROR: %s needs a path\n", a.c_str());
                return 2;
            }
            (a == "--mtp-weights" ? mtp_weights : dflash_dir) = argv[++i];
        }
        else if (a == "--dump-logits" || a == "--dump-hidden") {
            if (i + 1 >= argc || !argv[i + 1][0] || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "ERROR: %s needs a path\n", a.c_str());
                return 2;
            }
            (a == "--dump-logits" ? dump_logits_path : dump_hidden_path) = argv[++i];
        }
        else if (a == "--spec") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --spec needs an integer\n"); return 2; }
            int_arg(a, argv[++i], spec_k);
            spec_explicit = true;
        }
        else if (a == "--wide") force_wide = true;
        else if (a == "--print-dispatch") print_dispatch = true;
        else if (a == "--inkling2-legacy") return inkling2_legacy_retired("--inkling2-legacy");
        else if (a == "--mtp") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --mtp needs an integer\n"); return 2; }
            int_arg(a, argv[++i], mtp_draft);
            mtp_explicit = true;
        }
        else if (a == "--lookup" || a == "--prompt-lookup") {
            if (i + 1 >= argc || !b70::cli::parse_int(argv[++i], lookup_k) || lookup_k < 0 || lookup_k > 7) {
                std::fprintf(stderr, "ERROR: %s requires an integer from 0 to 7\n", a.c_str());
                return 2;
            }
            lookup_explicit = true;
        }
        else if (a == "--mtp-adaptive") mtp_adaptive.enabled = true;
        else if (a == "--no-mtp-adaptive") mtp_adaptive.enabled = false;
        else if (a == "--mtp-tau" && i + 1 < argc) { mtp_adaptive.tau_step = std::strtof(argv[++i], nullptr); mtp_tau_explicit = true; }
        else if (a == "--mtp-tau-cum" && i + 1 < argc) { mtp_adaptive.tau_cum = std::strtof(argv[++i], nullptr); mtp_tau_cum_explicit = true; }
        else if (a == "--mtp-tau-skip" && i + 1 < argc) mtp_adaptive.tau_skip = std::strtof(argv[++i], nullptr);
        else if (a == "--mtp-depth-decay" && i + 1 < argc) { mtp_adaptive.depth_decay = std::strtof(argv[++i], nullptr); mtp_decay_explicit = true; }
        else if (a == "--mtp-drop-tail") { mtp_adaptive.drop_tail = true; mtp_drop_tail_explicit = true; }
        else if (a == "--no-mtp-drop-tail") { mtp_adaptive.drop_tail = false; mtp_drop_tail_explicit = true; }
        else if (a == "--mtp-min-nd" && i + 1 < argc) int_arg(a, argv[++i], mtp_min_nd_cli);
        else if (a == "--card") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --card needs a card number\n"); return 2; }
            int_arg(a, argv[++i], card);
            card_given = true;
        }
        else if (a == "--cards") {
            if (i + 1 >= argc) { std::fprintf(stderr, "ERROR: --cards needs a card list\n"); return 2; }
            cards_csv = argv[++i];
            cards_given = true;
        }
        else if (a == "--pci-cards") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --pci-cards needs a comma-separated list of full PCI BDFs (DDDD:BB:DD.F)\n");
                return 2;
            }
            pci_cards_csv = argv[++i];
            pci_cards_given = true;
        }
        else if (a == "--replica-cards") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --replica-cards needs a card list\n");
                return 2;
            }
            replica_cards_given = true;
            // Check all groups together so parse_cards compares decimal IDs (1 == 01) across
            // group boundaries. Only the server starts replicas. Never turn their union into TP.
            std::string groups = argv[++i];
            std::replace(groups.begin(), groups.end(), ';', ',');
            std::vector<int> indices;
            if (const std::string err = b70::cli::parse_cards(groups, indices); !err.empty()) {
                std::fprintf(stderr, "ERROR: --replica-cards: %s\n", err.c_str());
                return 2;
            }
        }
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) int_arg(a, argv[++i], max_ctx);
        else if (a == "--slots" && i + 1 < argc) int_arg(a, argv[++i], slots);
        else if (a == "--wide-bench" && i + 1 < argc) int_arg(a, argv[++i], wide_bench);
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            if (kv == "f16" || kv == "fp16") {
                fp4_kv = false;
                q8_kv = false;
            } else if (kv == "q8" || kv == "q8_0" || kv == "balanced") {
                fp4_kv = false;
                q8_kv = true;
            } else if (kv == "fp4") {
                fp4_kv = true;
                q8_kv = false;
            } else {
                std::fprintf(stderr, "ERROR: unknown --kv value '%s' (expected f16, fp16, q8, q8_0, or fp4)\n",
                             kv.c_str());
                return 2;
            }
            kv_explicit = true;
        }
        else if ((a == "--mode" || a == "--quality") && i + 1 < argc) {
            const char* mv = argv[++i];
            if (!b70::parse_quality_mode(mv, quality)) {
                std::fprintf(stderr, "ERROR: %s %s: expected lossless, balanced or speed\n", a.c_str(), mv);
                return 2;
            }
            mode_explicit = true;
        }
        else if (a == "--decode-wire" && i + 1 < argc) {
            const char* wv = argv[++i];
            if (!b70::parse_decode_wire(wv, decode_wire)) {
                std::fprintf(stderr, "ERROR: --decode-wire %s: expected auto, f32 or bf16\n", wv);
                return 2;
            }
        }
        else if (a == "--embed-host" || a == "--no-embed-host") {
            embed_host_explicit = true;
            embed_host_cli = a == "--embed-host";
        }
        else if (a == "--moe-host-gb") {
            const char* val = i + 1 < argc ? argv[++i] : "";
            if (std::strcmp(val, "auto") != 0) {
                char* end = nullptr;
                const double gib = std::strtod(val, &end);
                // strtod also accepts leading whitespace and hexadecimal floats.
                if (end == val || *end || *val == '-' || val[std::strspn(val, "0123456789.eE+-")] ||
                    !std::isfinite(gib) || gib < 0.0 || gib > 4096.0) {
                    std::fprintf(stderr, "ERROR: --moe-host-gb expects 'auto' or a non-negative number of GiB (0..4096), got '%s'\n", val);
                    return 2;
                }
            }
            moe_host_gb_explicit = true;
            moe_host_gb_cli = val;
        }
        else if (a == "--xeh" || a.starts_with("--xeh=")) {
            std::string_view val;
            if (a != "--xeh") val = std::string_view(a).substr(sizeof("--xeh=") - 1);
            else if (i + 1 < argc && argv[i + 1][0] != '-') val = argv[++i];
            if (val.find_first_not_of(" \t\r\n\f\v") == std::string_view::npos) {
                std::fprintf(stderr, "ERROR: --xeh requires a non-empty value ('auto', 'off', or file path)\n");
                return 2;
            }
            xeh_explicit = true;
            xeh_cli = val;
        }
        else if (a == "--prefill-borrow" || a == "--no-prefill-borrow") {
            prefill_borrow_explicit = true;
            prefill_borrow_cli = (a == "--prefill-borrow");
        }
        else if (a == "--p2p") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --p2p requires a value: auto or off\n");
                return 2;
            }
            if (!parse_p2p_val("--p2p", argv[++i])) return 2;
        }
        else if (a.rfind("--p2p=", 0) == 0) {
            if (!parse_p2p_val("--p2p", a.c_str() + 6)) return 2;
        }
        else if (a == "--no-p2p") {
            p2p_enabled = false;
            p2p_explicit = true;
        }
        else if (a.rfind("--no-p2p=", 0) == 0) {
            std::fprintf(stderr, "ERROR: %s: --no-p2p takes no value (use --p2p auto|off or --no-p2p)\n", a.c_str());
            return 2;
        }
        else if ((a == "--temp" || a == "--top-p" || a == "--min-p" || a == "--repeat-penalty") && i + 1 < argc) {
            float& dst = a == "--temp" ? cli_sampling.temperature : a == "--top-p" ? cli_sampling.top_p
                       : a == "--min-p" ? cli_sampling.min_p : cli_sampling.repetition_penalty;
            if (!parse_sampling_float(argv[++i], dst)) {
                std::fprintf(stderr, "ERROR: %s needs a finite number (got '%s')\n", a.c_str(), argv[i]);
                return 2;
            }
        }
        else if ((a == "--top-k" || a == "--repeat-last-n") && i + 1 < argc) {
            const std::string_view v = argv[++i];
            int n = 0;
            const bool neg = !v.empty() && v[0] == '-';
            if (!b70::cli::parse_int(neg ? v.substr(1) : v, n)) {
                std::fprintf(stderr, "ERROR: %s needs an integer (got '%s')\n", a.c_str(), argv[i]);
                return 2;
            }
            (a == "--top-k" ? cli_sampling.top_k : cli_sampling.repetition_last_n) = neg ? -n : n;
        }
        else if (a == "--seed" && i + 1 < argc) {
            if (!parse_sampling_u64(argv[++i], cli_sampling.seed)) {
                std::fprintf(stderr, "ERROR: --seed needs an unsigned 64-bit integer (got '%s')\n", argv[i]);
                return 2;
            }
        }
        else if (a == "--speed-topk" && i + 1 < argc) {
            int_arg(a, argv[++i], speed_topk_cli);  // clamped to [1, expert_used_count] by the graph; 0 = every expert
            if (speed_topk_cli < 0) {
                std::fprintf(stderr, "ERROR: --speed-topk must be >= 0 (got %d)\n", speed_topk_cli);
                return 2;
            }
        }
        else if (a == "--speed-delta" && i + 1 < argc) {
            speed_delta_cli = std::strtof(argv[++i], nullptr);
            if (!(speed_delta_cli >= 0.0f)) speed_delta_cli = 0.0f;  // clamp >= 0 (NaN -> 0)
            speed_delta_set = true;
        }
        else if (a == "--serve") serve = true;
        else if (a == "--tokenize-only") tokenize_only = true;
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) { prompt_text = argv[++i]; has_prompt = true; }
        else if (a == "--chat" && i + 1 < argc) { chat_text = argv[++i]; has_chat = true; }
        else if (a == "--system" && i + 1 < argc) system_text = argv[++i];
        else if (a == "--think") requested_effort = "high";
        else if (a == "--no-think") requested_effort = "none";
        else if ((a == "--reasoning-effort" || a == "--effort") && i + 1 < argc) {
            requested_effort = argv[++i];
            if (!b70::normalize_reasoning_effort(requested_effort) &&
                b70::deepseek41_effort_budget(requested_effort) < 0) {
                std::fprintf(stderr, "ERROR: %s %s: expected off, low, high or xhigh "
                                     "(aliases none/disabled, minimal, medium, max/ultra) or DeepSeek 1..100\n",
                             a.c_str(), requested_effort.c_str());
                return 2;
            }
        }
        else if ((a == "--tokens" || a == "--prompt-ids") && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--decode" && i + 1 < argc) decode_csv = argv[++i];
        else if (a == "--gen" && i + 1 < argc) int_arg(a, argv[++i], gen_n);
        else if (a == "-V" || a == "--version") {
            std::printf("Arcane " ARCANE_VERSION "\n");
            return 0;
        }
        else if (a == "-h" || a == "--help") {
#ifdef _WIN32
            constexpr auto command = "arcane.exe";
#else
            constexpr auto command = "b70_engine";
#endif
#ifdef B70_XE_LPG
            std::printf("Arcane Xe-LPG SIMD worker (experimental, one GPU, dense GGUF only)\n"
                        "Architectures: llama, qwen2, qwen3, phi3, minicpm5, gemma4 (dense E4B/12B; --slots 1),\n"
                        "               lfm2 (dense LFM2 / LFM2-VL; --slots 1), muse-glimmer (text; --slots 1)\n"
                        "Usage: %s --model <file.gguf> [--card 0] [--ctx 8192] [--gen 64]\n"
                        "       --chat <message> | --prompt <text> | --tokens <ids> | --serve\n"
#ifdef _WIN32
                        "       [--vision <mmproj.gguf>]  (Gemma 4 12B gemma4uv, Muse Glimmer without draft or LFM2-VL)\n"
#else
                        "       [--vision <mmproj.gguf>]  (Gemma 4 12B gemma4uv or LFM2-VL on Xe-LPG)\n"
#endif
                        "       [--prefix-cache-dir <dir> [--prefix-cache-max-bytes <n>]]  (--serve: PC save|load <id>)\n"
#ifdef _WIN32
                        "       [--draft <Muse DFlash-2.gguf> --spec 1..3] (experimental, Muse only, lossless, FP16 KV, one-shot)\n"
                        "No MoE, MTP or --dflash directories on Xe-LPG.\n",
#else
                        "No MoE GGUFs and no speculative drafters (--draft, --dflash, --mtp, --spec) on Xe-LPG.\n",
#endif
                        command);
#else
            std::printf(
                "%s — Single-Binary Unified Xe2 SYCL/ESIMD GGUF Engine\n"
                "  Architectures: inkling2 / inkling2_loop (native Inkling2Graph 1x/TP2/TP4 + DFlash-2, native wide\n"
                "                 Inkling2WideGraph --slots 2..32 on one card, --vision, prefix cache files),\n"
                "                 qwen4exp, deepseek2, glm4moelite, gemma4, qwen35, qwen35moe, lfm3, lfm2, lfm2moe, qwen3, qwen3moe,\n"
                "                 qwen2, llama, phi3, mistral3, muse-glimmer (text and vision, muse-glimmer-tp 1/2/4, --slots 1 or 1-card 2..16 no --draft, FP16 KV default),\n"
                "                 nemochonk (NemoChonk-Nano-95B-A7B: 1/2/4 cards, --slots 1, FP16 KV, MXFP4 experts in host RAM on 1 card or VRAM on 2/4),\n"
                "                 deepseek41 (DeepSeek-V4.1-Flash: 1..8 cards, --slots 1..128,\n"
                "                 lossless, balanced or speed, FP16 KV default; --kv fp4 in balanced/speed)\n"
                "Usage: %s --model <file.gguf> [--ple <shard2.gguf>] [--draft <dflash2.gguf>] [--spec 1..7] [--vision <mmproj.gguf>]\n"
                "                  [--audio <audio.gguf>]   (qwen35: MiniCPM-o 5.5; one sequence, no --draft, --spec, --mtp or --lookup)\n"
                "                  [--lora <adapter.gguf>[:scale]]   (qwen35 / qwen35moe on one card; default scale 1.0; repeatable, adapters\n"
                "                    add up; works with --vision and MTP; an adapter tensor without a matching projection is an error)\n"
                "                  [--tts <tts.gguf>] [--token2wav <directory>]   (MiniCPM-o 5.5 speech output; one card, limits as --audio)\n"
                "                  [--draft <dflash-Muse-Glimmer-1.5-*.gguf> [--spec 1..15]]   (muse-glimmer-dflash2, default k=3)\n"
                "                  [--draft <mtp-Qwen3.8-*.gguf> [--spec 1..4]]   (qwen35 nextn MTP; one sequence, more --slots are clamped to 1; default k=3)\n"
                "                  [--draft <gemma4-assistant MTP gguf> [--spec 1..4]]   (gemma4 MTP; default k=4; with --slots 2..64 on one\n"
                "                    card it drafts for slot 0 only, and the wide commands run the target alone)\n"
                "                  [--draft <mtp-NemoChonk-*.gguf> [--spec 1..3]]   (nemochonk blk.40 MTP; default k=3; B70_NEMOCHONK_MTP=0 turns it off)\n"
                "                  [--dflash <Qwen4-DFlash2 dir> [--spec 1..7]]   (qwen4exp only; --slots 1..8, no --mtp > 0)\n"
                "                  [--embed-host | --no-embed-host] (deepseek41: enable or disable host embeddings)\n"
                "                  [--moe-host-gb auto|N] (deepseek41: host RAM for experts, 0..4096 GiB)\n"
                "                  [--xeh <auto|off|PATH>] (deepseek41: expert usage profile)\n"
                "                  [--prefill-borrow | --no-prefill-borrow] (deepseek41: enable or disable borrowing during prefill)\n"
                "                  [--draft <dspark-DeepSeek-V4.1-*.gguf> [--spec 1..5]]   (deepseek41 DSpark; --slots 1; default k=5;\n"
                "                    lossless: the target verifies every draft; B70_DSV41_DSPARK_PMIN=0..1 confidence cut)\n"
                "                  [--draft <LFM2.5-24B-A2B-DSpark-F16.gguf> [--spec 1..7]]   (lfm2moe DSpark; one card, --slots 1;\n"
                "                    default k=7; lossless: the target verifies every draft; B70_LFM3_DSPARK_PMIN=0..1\n"
                "                    confidence cut, default 0; --spec 0 without --draft runs the target alone)\n"
                "                  [--lookup <0..7> | --prompt-lookup <0..7>]   (--slots 1; 0..5 on deepseek41)\n"
                "                    Supported GGUF architectures: deepseek2, deepseek41, glm4moelite, llama, qwen2, qwen3,\n"
                "                    qwen3moe, phi3, mistral3, minicpm5, muse-glimmer, lfm3, lfm2 and lfm2moe.\n"
                "                    B70_PROMPT_LOOKUP sets the default depth (0 disables). With --serve, use\n"
                "                    O prompt_lookup <k> or O lookup <k> on an empty sequence (0..5 on deepseek41).\n"
                "                  [--mtp 0..7] [--mtp-adaptive] [--mtp-min-nd <n>] [--mtp-tau <f>] [--mtp-tau-cum <f>]\n"
                "                    Qwen4 --slots 2..8: --mtp 1..3 enables batched MTP (default off).\n"
                "                    With --serve: WM B slot:pos:tok:max_new ... returns @@WMTOK <csv per slot> <ms>.\n"
                "                  [--mtp-weights <file|directory>] (qwen4exp blk.40 override, or B70_MTP_WEIGHTS)\n"
                "                  [--card 0 | --cards 0,1 | --cards 0,1,2,3 | --pci-cards DDDD:BB:DD.F,...] [--ctx 8192] [--slots 1..64 (deepseek41: 1..128)] [--wide] [--kv f16|q8_0|fp4]\n"
                "                  [--replica-cards '0,1;2,3'] validates disjoint groups only. --card/--cards selects this worker.\n"
                "                  [--ple-vram[=full|partial]] (qwen4exp, B70_PLE_VRAM; default off) keep the PLE n-gram\n"
                "                    table in VRAM, sharded by head over the --cards ranks: rows are gathered on their card\n"
                "                    instead of read from NVMe (bit-identical). full: every head or NVMe fallback;\n"
                "                    partial: the heads that fit. Budget per card keeps B70_MEM_RESERVE_MB (512) free\n"
                "                    plus B70_PLE_VRAM_MARGIN_MB (512) for runtime pools\n"
                "                  B70_VRAM_CAP_MIB=<MiB>[,<MiB>...] simulates smaller cards: one value, or one per --cards rank\n"
                "                  [--mode|--quality lossless|balanced|speed] [--speed-topk <n>] [--speed-delta <d>]\n"
                "                    lossless (default, B70_MODE): FP16 KV, exact greedy output (MTP=0 == MTP == DFlash-2)\n"
                "                    balanced: Q8_0 KV + ESIMD hc_up prefill (near-lossless)\n"
                "                    muse-glimmer balanced/speed keep FP16 KV unless --kv q8_0 is explicit\n"
                "                    deepseek41 balanced uses XMX dense prefill with FP16 KV (can change tokens)\n"
                "                    deepseek41 --kv fp4 opts into lossy FP4 KV in --mode balanced or speed (refused in lossless)\n"
                "                    speed   : balanced + MoE top-k pruning (--speed-topk; default 6, but every expert\n"
                "                              while DFlash-2 drafts) + relaxed speculative acceptance within\n"
                "                              --speed-delta nats of the target argmax (default 1.50); lossy\n"
                "                    deepseek41 speed keeps FP16 KV, with DSpark p_min=0.30 and routed expert pruning\n"
                "                              (top-k 4..8, capped by router width, default 5 on deepseek41, 6 otherwise, 0 = all; delta is\n"
                "                              a router weight gap, default 0 = off). Can change tokens.\n"
                "                    an explicit --kv wins over the mode's KV; --kv q8_0 without --mode means balanced\n"
                "                    Inkling-2 wide defaults to Q8_0 KV only in balanced/speed (--kv f16 overrides it).\n"
                "                    Single-sequence Inkling-2 keeps FP16 KV. Balanced/speed enable FP16 NVFP4 DPAS\n"
                "                    for eligible rows (INK_NVFP4_DPAS_NONLOSSLESS=0 disables it).\n"
                "                  [--decode-wire auto|f32|bf16] (B70_TP_DECODE_WIRE; TP > 1 decode allreduce wire)\n"
                "                    auto (default): f32 in lossless, bf16 in balanced/speed; bf16 halves the PCIe bytes\n"
                "                    but rounds the partial sums, so it is refused with lossless\n"
                "                  [--p2p auto|off | --no-p2p] (B70_TP_P2P; default auto: direct GPU P2P on TP > 1 with\n"
                "                    automatic host-staging fallback; CLI overrides B70_TP_P2P when specified)\n"
                "                  [--prefix-cache-dir <dir> [--prefix-cache-max-bytes <n>]] (--serve, default 536870912 bytes)\n"
                "                    exact-prefix KV checkpoints on disk for Dense llama/qwen2/qwen3/phi3/minicpm5 on one\n"
                "                    card, --slots 1, lossless, FP16 KV, lookup off (@@CAP prefix_ckpt=1): PC save <id>,\n"
                "                    PC load <id> (then F <prompt>), PC delete <id>, PC purge\n"
                "                  [--serve | --wide-bench 1..64 (deepseek41: 1..128) --gen 64 | --print-dispatch |\n"
                "                   --prompt \"text\" | --chat \"user msg\" [--system \"sys\"] [--think|--no-think]\n"
                "                     [--reasoning-effort off|low|high|xhigh] (qwen4exp: official chat_template.jinja\n"
                "                     effort system turn; --think = high, default off)\n"
                "                     DeepSeek 4.1 accepts none|minimal|low|medium|high|xhigh|max or 1..100 (default 75)\n"
                "                     Muse ATEM accepts low|medium|high|xhigh, defaults to xhigh and maps off to low |\n"
                "                   --tokens/--prompt-ids 1,2,3 --gen 64 |\n"
                "                   --tokenize-only (--prompt \"...\" | --chat \"...\" | --decode 1,2,3)]\n"
                "                  [--dump-logits <path>] [--dump-hidden <path>] (qwen35 / qwen35moe, one prompt)\n"
                "                    write the last prompt row before decoding as raw float32 without a header:\n"
                "                    vocab_size logits (greedy only), or n_embd hidden values after output_norm\n"
                "                  [-V | --version] print the version and exit\n"
                "                  (--inkling2-legacy and INK_SPLIT_PIPE: the Mega-Win #62 backend was retired in M9; exit 2)\n"
                "                  --vision <mmproj.gguf>: Inkling-2, Qwen3.5, Qwen4 (qwen4exp), Gemma-4 12B (gemma4uv),\n"
                "                    Muse Glimmer 1.5 (muse-glimmer, optional --draft DFlash-2 GGUF) or\n"
                "                    LFM2-VL (lfm2 / lfm2moe / lfm3, clip.projector_type lfm2), one sequence.\n"
                "                    Gemma-4 also takes --slots 2..64 on one card (pictures in slot 0 only; needs\n"
                "                    B70_GEMMA4_SWA_KV_RING=0 once the context exceeds the sliding window + 256).\n"
                "                    The image encoder runs on the first card. In serve mode,\n"
                "                    I <key> <w> <h> <rgb file> registers a picture and F prompts take its ids.\n"
                "                  --audio <audio.gguf>: the MiniCPM-o 5.5 audio encoder, on the first card. In serve mode,\n"
                "                    A <key> <wav file> registers a 16 kHz WAV of up to 30 s and F prompts take its ids.\n"
                "                  --tts <tts.gguf>: the MiniCPM-o 5.5 speech talker. --token2wav <directory>: encoder.gguf,\n"
                "                    flow_extra.gguf, flow_matching.gguf, prompt_cache.gguf and causal_hift.gguf. In serve mode,\n"
                "                    TTS_RESET [seed], TTS_UNIT <end_of_turn> <min_new> <max_new> <temp> <rep_pen> <seed>,\n"
                "                    TTS_CODES <is_final> <codes|-> and TTS_WAV <file> speak the text of F and G (24 kHz mono).\n"
                "                    With --tts, F prompts skip the host prefix cache.\n"
                "                  qwen35 / qwen35moe on one card without a drafter, in serve mode: SNAP <slot 0..3> and\n"
                "                    REWIND <slot> go back to an earlier position; CANVAS <0|1> switches 2D picture positions.\n"
                "                  Inkling-2 only: INK_IMAGE_TEST=<rgb>:<w>:<h>:<out> encodes one and stops.\n"
                "                    --cache-save / --cache-load <file> (INK_CACHE_SAVE /\n"
                "                    INK_CACHE_LOAD: the state after the prompt; a prompt that starts with it reads only the rest;\n"
                "                    served: held even if INK_SNAP=0 or the file exceeds INK_SNAP_MAX_MB);\n"
                "                    INK_SNAP=0 disables automatic snapshots only. INK_SNAP_MAX_MB (default 1024 MiB)\n"
                "                    limits admission of automatic snapshots after counting the held file.\n"
                "                    Inkling-2 only\n", command, command
            );
#endif
            return 0;
        }
        else if (a.starts_with("--")) {
            std::fprintf(stderr, "ERROR: unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    if (const std::string reason = b70::sampler::validate_sampling_params(cli_sampling); !reason.empty()) {
        std::fprintf(stderr, "ERROR: invalid sampling flags: %s\n", reason.c_str());
        return 2;
    }
    if (!bad_number.empty()) {
        std::fprintf(stderr, "ERROR: %s: expected a decimal integer\n", bad_number.c_str());
        return 2;
    }
    if (lookup_explicit && lookup_k > 0 && (mtp_draft > 0 || !dflash_dir.empty() || !draft_path.empty())) {
        std::fprintf(stderr, "ERROR: --lookup cannot be combined with --mtp > 0, --dflash, or --draft\n");
        return 2;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model <path.gguf> is required\n");
        return 2;
    }
    auto collect_protected_paths = [&]() {
        std::vector<std::string> out = {model_path};
        // Include sibling split GGUF shards matching "*-NNNNN-of-MMMMM.gguf".
        const std::string suffix = ".gguf";
        if (model_path.size() > 20 &&
            model_path.compare(model_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const size_t pat_pos = model_path.size() - 20;
            if (model_path[pat_pos] == '-' && model_path.compare(pat_pos + 6, 4, "-of-") == 0) {
                const std::string base = model_path.substr(0, pat_pos);
                const std::string total_str = model_path.substr(pat_pos + 10, 5);
                int total_shards = 0;
                if (b70::cli::parse_int(total_str, total_shards) && total_shards >= 1 && total_shards <= 99999) {
                    for (int s = 1; s <= total_shards; ++s) {
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", s, total_shards);
                        const std::string cand = base + buf;
                        std::error_code ec;
                        if (std::filesystem::exists(cand, ec)) out.push_back(cand);
                    }
                }
            }
        }
        if (!ple_path.empty()) out.push_back(ple_path);
        if (!draft_path.empty()) out.push_back(draft_path);
        if (!vision_path.empty()) out.push_back(vision_path);
        if (!audio_path.empty()) out.push_back(audio_path);
        if (!tts_path.empty()) out.push_back(tts_path);
        if (!token2wav_dir.empty())
            for (auto& file : token2wav_files(token2wav_dir)) out.push_back(std::move(file));
        for (const auto& spec : lora_specs) out.push_back(spec.path);
        return out;
    };
    if (!dump_logits_path.empty() || !dump_hidden_path.empty()) {
        if (serve || wide_bench > 0 || tokenize_only) {
            std::fprintf(stderr, "ERROR: --dump-logits / --dump-hidden need a single prompt run "
                                 "(not --serve, --wide-bench or --tokenize-only)\n");
            return 2;
        }
        if (paths_refer_to_same_target(dump_logits_path, dump_hidden_path)) {
            std::fprintf(stderr, "ERROR: --dump-logits and --dump-hidden need different files\n");
            return 2;
        }
        for (const auto& pp : collect_protected_paths()) {
            if (!pp.empty() && (paths_refer_to_same_target(dump_logits_path, pp) ||
                                paths_refer_to_same_target(dump_hidden_path, pp))) {
                std::fprintf(stderr, "ERROR: --dump-logits / --dump-hidden must not overwrite --model or loaded encoder/speech file\n");
                return 2;
            }
        }
    }
    if (prefix_cache_max_given && prefix_cache_dir.empty()) {
        std::fprintf(stderr, "ERROR: --prefix-cache-max-bytes needs --prefix-cache-dir <dir>\n");
        return 2;
    }
    if (!prefix_cache_dir.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(prefix_cache_dir, ec) && !std::filesystem::is_directory(prefix_cache_dir, ec)) {
            std::fprintf(stderr, "ERROR: --prefix-cache-dir %s exists and is not a directory\n", prefix_cache_dir.c_str());
            return 2;
        }
        if (!serve)
            std::fprintf(stderr, "[b70_engine] WARN: --prefix-cache-dir is used by --serve workers only; ignored\n");
    }
    // Cards, slots and sizes are checked before anything is printed or loaded (--print-dispatch included).
    if (const std::string err = b70::check_pci_ordinal_exclusivity(pci_cards_given, card_given, cards_given, replica_cards_given);
        !err.empty()) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    std::vector<int> cards;
    std::vector<std::string> requested_pci_bdfs;
    std::vector<std::string> resolved_pci_bdfs;
    if (pci_cards_given) {
        if (const std::string err = b70::parse_pci_cards(pci_cards_csv, requested_pci_bdfs); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        // Placeholders for pre-resolution count checks; replaced with exact runtime ordinals before dispatch/load.
        cards.assign(requested_pci_bdfs.size(), 0);
    } else if (cards_given) {
        if (const std::string err = b70::cli::parse_cards(cards_csv, cards); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }   // --cards wins over --card, as before
    } else {
        if (card < 0) {
            std::fprintf(stderr, "ERROR: --card %d is negative\n", card);
            return 2;
        }
        cards.push_back(card);
    }
    // More than max_slots is for deepseek41 only (Wave-35), so the upper limit waits until the architecture is known.
    const auto wide_limits_ok = [&](bool upper) {
        if (const std::string err = b70::cli::check_slots(slots); !err.empty() && (upper || slots < 1)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return false;
        }
        if (wide_bench < 0 || (upper && wide_bench > b70::cli::max_slots)) {
            std::fprintf(stderr, "ERROR: --wide-bench must be 1..%d (got %d)\n", b70::cli::max_slots, wide_bench);
            return false;
        }
        return true;
    };
    // DeepSeek-V4.1's own limit. Also checked by --tokenize-only, which learns the architecture from the tokenizer.
    const char* w64_env = std::getenv("B70_DSV41_WIDE64");
    const char* w128_env = std::getenv("B70_DSV41_WIDE128");
    const int max_dsv41_slots = (w64_env && std::strcmp(w64_env, "0") == 0) ? 32
                              : (w128_env && std::strcmp(w128_env, "0") == 0) ? 64 : 128;
    const auto dsv41_slots_ok = [&] {
        const int req = std::max(slots, wide_bench);
        if (slots >= 1 && req <= max_dsv41_slots) return true;
        std::fprintf(stderr, "ERROR: deepseek41 supports --slots%s 1..%d (got %d%s)\n",
                     wide_bench > slots ? "/--wide-bench" : "", max_dsv41_slots,
                     wide_bench > slots ? wide_bench : slots,
                     max_dsv41_slots == 32 ? "; B70_DSV41_WIDE64=0"
                     : max_dsv41_slots == 64 ? "; B70_DSV41_WIDE128=0" : "");
        return false;
    };
    if (!wide_limits_ok(false)) return 2;
    if (max_ctx <= 0) {
        std::fprintf(stderr, "ERROR: --ctx must be > 0 (got %d)\n", max_ctx);
        return 2;
    }
    if (gen_n < 0) {
        std::fprintf(stderr, "ERROR: --gen must be >= 0 (got %d)\n", gen_n);
        return 2;
    }
    std::vector<int32_t> cli_tokens, cli_decode;
    for (auto [csv, out, name] : {std::tuple{&tokens_csv, &cli_tokens, "--tokens"}, std::tuple{&decode_csv, &cli_decode, "--decode"}}) {
        if (const std::string err = parse_csv_tokens(*csv, *out); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s: %s\n", name, err.c_str());
            return 2;
        }
    }
#if defined(__linux__) && !defined(B70_XE_LPG)
    // R3 --ple-vram: read by Qwen4Graph at the end of construction. The budget check needs the card's real free
    // memory (Level Zero sysman), so request it before the first SYCL call for both CLI flags and env-only activation.
    if (!ple_vram_mode.empty()) {
        setenv("B70_PLE_VRAM", ple_vram_mode.c_str(), 1);
    }
    if (b70::qwen4_ple_vram_requested()) {
        setenv("ZES_ENABLE_SYSMAN", "1", 0);
    }
#endif
    // B70_VRAM_CAP_MIB's load-time free-VRAM check needs Level Zero Sysman on ALL platforms (Linux, Windows, Xe-LPG)
    // before the first SYCL call (and before --pci-cards below enumerates runtime device BDFs).
    if (const char* cap_env = std::getenv("B70_VRAM_CAP_MIB"); cap_env && *cap_env) {
#ifdef _WIN32
        if (!std::getenv("ZES_ENABLE_SYSMAN")) (void)::_putenv_s("ZES_ENABLE_SYSMAN", "1");
#else
        (void)::setenv("ZES_ENABLE_SYSMAN", "1", 0);
#endif
    }
    // Wave-8E mode <-> KV resolution. No --kv: lossless -> f16, balanced/speed -> q8_0. An explicit --kv always
    // wins; --kv q8_0 without --mode auto-selects balanced with a stderr NOTICE. Explicit lossless + --kv q8_0
    // cannot be lossless (compressed KV): fail closed after native Inkling-2 checks the original mode.
    // Note: ViT image encoding defaults to Xe2 XMX DPAS (B70_VIT_XMX=1; B70_VIT_XMX=0 or INK_VISION_MM=exact selects
    // scalar SIMT reference arithmetic).
    const b70::QualityMode mode_requested = quality;   // --mode / B70_MODE before the KV rule
    bool kv_auto_balanced_notice = false;
    if (kv_explicit) {
        if ((q8_kv || fp4_kv) && !mode_explicit) {
            // Balanced KV rule still applies to non-Inkling models; the NOTICE itself is emitted only after native
            // Inkling has resolved so Inkling's lossless FP16 fallback never announces Balanced.
            quality = b70::QualityMode::Balanced;
            kv_auto_balanced_notice = true;
        }
    } else {
        q8_kv = (quality != b70::QualityMode::Lossless);
    }
    // Wave-8J: -1 leaves DFlash-2's automatic top-k default in place. DeepSeek resolves its own defaults below.
    if (quality != b70::QualityMode::Speed && (speed_topk_cli >= 0 || speed_delta_set)) {
        std::fprintf(stderr, "[b70_engine] WARN: --speed-topk/--speed-delta take effect only with --mode speed "
                             "(stored for `O mode 2`)\n");
    }
    if (!dflash_dir.empty()) {
        if (mtp_draft > 0) {
            std::fprintf(stderr, "ERROR: --dflash and --mtp %d are mutually exclusive (DFlash-2 replaces blk.40 MTP)\n", mtp_draft);
            return 2;
        }
        if (std::max(slots, wide_bench) > 8) {
            std::fprintf(stderr, "ERROR: --dflash supports 1..8 slots (requested %d)\n", std::max(slots, wide_bench));
            return 2;
        }
        if (spec_k == 0 || spec_k < -1 || spec_k > 7) {
            std::fprintf(stderr, "ERROR: --spec must be 1..7 with --dflash (got %d)\n", spec_k);
            return 2;
        }
        if (spec_k < 0) spec_k = 7;
    }

    std::string detected_arch;
    const bool check_mtp_weights = !tokenize_only && !mtp_weights.empty();
    try {
        if (check_mtp_weights && !dflash_dir.empty())
            throw std::invalid_argument("--mtp-weights and --dflash are mutually exclusive");
        if (check_mtp_weights && mtp_weights.front() == '-')
            throw std::invalid_argument("--mtp-weights needs a path that does not start with '-'");
        if (check_mtp_weights && print_dispatch) {
            // This probe exits before UniversalEngine opens and validates the override.
            try {
                detected_arch = b70::preflight_qwen4_mtp_override(model_path, mtp_weights);
            } catch (const std::exception& e) {
                const bool has_pfx = std::string_view(e.what()).starts_with("--mtp-weights");
                throw std::invalid_argument(has_pfx ? e.what() : ("--mtp-weights " + std::string(e.what())));
            }
        } else if (!tokenize_only && b70::is_safetensors_dir(model_path)) {
            if (!mtp_weights.empty() || !vision_path.empty() || !audio_path.empty() || !tts_path.empty() ||
                !token2wav_dir.empty() || !lora_specs.empty() || print_dispatch || lookup_explicit)
                detected_arch = b70::safetensors_target_arch(model_path);
        } else if (!tokenize_only) {
            detected_arch = peek_gguf_architecture(model_path);
        }
#ifdef B70_XE_LPG
        if (!tokenize_only) {
            b70::UniversalEngine::check_xe_lpg_target(detected_arch, cards.size());
#ifdef _WIN32
            // Only the single-slot target-verified path has been checked on the Windows SIMD worker.
            if (!dflash_dir.empty() || (mtp_explicit && mtp_draft > 0))
                throw std::invalid_argument("Xe-LPG does not support --dflash or MTP");
            if ((!draft_path.empty() || spec_explicit) &&
                (detected_arch != "muse-glimmer" || draft_path.empty() || !spec_explicit ||
                 spec_k < 1 || spec_k > 3 || mode_requested != b70::QualityMode::Lossless ||
                 q8_kv || serve || lookup_k > 0))
                throw std::invalid_argument("Xe-LPG drafting requires Muse --draft <DFlash-2.gguf> --spec 1..3 "
                                            "in lossless one-shot mode with FP16 KV and lookup disabled");
#else
            // Issues #385 / #417: no drafter is built into the Xe-LPG worker. Fail before --print-dispatch or a load.
            if (!draft_path.empty() || !dflash_dir.empty() || (mtp_explicit && mtp_draft > 0) || (spec_explicit && spec_k != 0))
                throw std::invalid_argument(
                    "Xe-LPG worker does not support --draft, --dflash, --mtp, or --spec speculative drafters");
#endif
        }
#endif
        if (!tokenize_only) b70::loopres_guard::check_path_pre_dispatch(model_path);
        if (!tokenize_only) check_effort(detected_arch);
        if (check_mtp_weights && !print_dispatch) b70::check_qwen4_mtp_arch(detected_arch);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    }
    // --tokenize-only leaves detected_arch empty; read it only when the two limits differ.
    const bool dsv41_limits = detected_arch == "deepseek41" ||
        (tokenize_only && std::max(slots, wide_bench) > b70::cli::max_slots &&
         peek_gguf_architecture(model_path) == "deepseek41");
    if (!dsv41_limits && !wide_limits_ok(true)) return 2;

    if ((embed_host_explicit || moe_host_gb_explicit) && detected_arch != "deepseek41") {
        std::fprintf(stderr, "ERROR: --embed-host / --moe-host-gb are currently supported for deepseek41 only\n");
        return 2;
    }
    if ((xeh_explicit || prefill_borrow_explicit) && detected_arch != "deepseek41") {
        std::fprintf(stderr, "ERROR: --xeh / --prefill-borrow are currently supported for deepseek41 only\n");
        return 2;
    }
    b70::set_dsv41_kv_fp4(false);
    if (fp4_kv && (tokenize_only || detected_arch != "deepseek41")) {
        std::fprintf(stderr, "ERROR: --kv fp4 is supported for deepseek41 only (got arch=%s)\n",
                     detected_arch.empty() ? "unknown" : detected_arch.c_str());
        return 2;
    }
    if (fp4_kv && quality == b70::QualityMode::Lossless) {
        std::fprintf(stderr, "ERROR: deepseek41 --kv fp4 is lossy and cannot run --mode lossless; "
                             "use --mode balanced or speed\n");
        return 2;
    }
    if (tokenize_only) {
        try {
            auto tok = b70::GGUFTokenizer::from_gguf(model_path);
            check_effort(tok.arch);
            if (tok.arch == "deepseek41" && !dsv41_slots_ok()) return 2;
            if (!decode_csv.empty()) {
                const auto& ids = cli_decode;
                std::string text = tok.decode(ids, false);
                std::printf("TEXT %s\n", text.c_str());
                return 0;
            }
            std::vector<int32_t> ids;
            if (has_chat) {
                std::vector<b70::ChatMessage> msgs;
                if (!system_text.empty()) msgs.push_back({"system", system_text});
                msgs.push_back({"user", chat_text});
                ids = tok.encode_chat_effort(msgs, chat_effort(tok));
            } else {
                ids = encode_raw_prompt(tok, prompt_text);
            }
            std::printf("TOKENS ");
            for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
            std::printf("\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[b70_engine] FATAL (tokenize-only): %s\n", e.what());
            return 1;
        }
    }

    const int requested_slots = slots;
    if (wide_bench > 0) {
        if (slots < wide_bench) slots = wide_bench;
        if (mtp_draft < 0) mtp_draft = 0;
    }

    // #680: resolve ordered full PCI BDFs from the exact runtime-visible device enumeration used to create queues.
    if (pci_cards_given) {
        std::vector<std::string> visible_bdfs;
#ifdef ARCANE_DYNAMIC_PACKS
        try {
            const auto family = arcane::family_for_arch(detected_arch);
            const auto* pack = arcane::load_pack(family);
            visible_bdfs = pack->engine_card_bdfs({});
        } catch (const std::exception& e) {
            std::fprintf(stderr, "ERROR: --pci-cards: failed to enumerate runtime devices (%s)\n", e.what());
            return 2;
        }
#else
        visible_bdfs = b70::engine_card_bdfs({});
#endif
        b70::ResolvedPciCards resolved;
        if (const std::string err = b70::resolve_pci_cards(requested_pci_bdfs, visible_bdfs, resolved); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        cards = std::move(resolved.ordinals);
        resolved_pci_bdfs = std::move(resolved.bdfs);
        if (!print_dispatch) {
            std::fprintf(stderr, "[b70_engine] Selected PCI cards in rank order: %s\n",
                         b70::format_pci_rank_map(cards, resolved_pci_bdfs).c_str());
        }
    }

    std::string cards_joined;
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i) cards_joined += ",";
        cards_joined += std::to_string(cards[i]);
    }
    std::string pci_cards_joined;
    for (size_t i = 0; i < resolved_pci_bdfs.size(); ++i) {
        if (i) pci_cards_joined += ",";
        pci_cards_joined += resolved_pci_bdfs[i];
    }

    // The native tokenizer for --serve / --prompt / --chat (required for the latter two).
    auto load_tokenizer = [&]() {
        std::unique_ptr<b70::GGUFTokenizer> tok;
        if (serve || has_prompt || has_chat || detected_arch == "muse-glimmer") {
            try {
                tok = std::make_unique<b70::GGUFTokenizer>(b70::GGUFTokenizer::from_gguf(model_path));
            } catch (const std::exception& e) {
                if (has_prompt || has_chat || detected_arch == "muse-glimmer") throw;
                std::fprintf(stderr, "[b70_engine] WARN: native tokenizer unavailable (%s)\n", e.what());
            }
        }
        return tok;
    };
    b70::dsv41_ep::EpP2pMode dsv41_ep_mode = b70::dsv41_ep::EpP2pMode::Auto;
    // --serve, --wide-bench or one prompt with a loaded engine (b70::UniversalEngine or NativeInklingEngine).
    auto run_loaded = [&](auto& eng, const b70::GGUFTokenizer* tok) -> int {
        // The CLI owns one graph per process. Stock verify kernels with 5..8 rows
        // request 256 GRFs; use their 128-GRF tiles on the wide MTP track.
        if (eng.graph->supports_wide_mtp() && b70::verify_wide_grf(5, 4) > 128) {
#ifdef ARCANE_DYNAMIC_PACKS
            eng.active_pack_->set_verify_chunk_width(std::min(4, eng.active_pack_->verify_chunk_width()));
#else
            b70::set_verify_chunk_width(std::min(4, b70::verify_chunk_width()));
#endif
        }
        if (b70::ModelGraphBase::sampling_needed(cli_sampling)) {
            if (wide_bench > 0 && eng.cfg.arch == "gemma4") {
                std::fprintf(stderr, "ERROR: --wide-bench parity on gemma4 requires greedy decoding (no sampling flags)\n");
                return 2;
            }
            if (!eng.graph->supports_sampling()) {
                std::fprintf(stderr, "ERROR: sampling flags given, but the %s graph supports greedy only\n",
                             eng.cfg.arch.c_str());
                return 2;
            }
            eng.graph->set_sampling(cli_sampling);
        }
        if (serve) {
            eng.set_spec_stats(true);  // per-request DFlash-2 AL / acceptance lines on stderr
            std::unique_ptr<b70::pckpt::Session> prefix_ckpt;
            if (!prefix_cache_dir.empty()) {
                if constexpr (std::is_same_v<std::decay_t<decltype(eng)>, b70::UniversalEngine>) {
                    prefix_ckpt = open_prefix_ckpt(eng, tok, model_path, prefix_cache_dir, prefix_cache_max_bytes);
                } else {
                    std::fprintf(stderr, "[b70_engine] prefix checkpoints off (prefix_ckpt=0): %s has its own "
                                         "--cache-save / --cache-load files\n", eng.cfg.arch.c_str());
                }
            }
            const bool minicpmo_vision_ok =
                !vision_path.empty() && peek_gguf_string_key(vision_path, "clip.projector_type") == "minicpmo5";
            run_serve_loop(eng, tok, prefix_ckpt.get(),
                           eng.cfg.arch == "deepseek41" ? b70::dsv41_ep::ep_p2p_mode_name(dsv41_ep_mode) : nullptr,
                           collect_protected_paths(), minicpmo_vision_ok);
            return 0;
        }

        std::vector<int32_t> chat_stops;
        std::vector<int32_t> prompt;
        if (has_chat && tok) {
            std::vector<b70::ChatMessage> msgs;
            if (!system_text.empty()) msgs.push_back({"system", system_text});
            msgs.push_back({"user", chat_text});
            prompt = tok->encode_chat_effort(msgs, chat_effort(*tok), &chat_stops);
        } else if (has_prompt && tok) {
            prompt = encode_raw_prompt(*tok, prompt_text);
            chat_stops = tok->default_stop_ids();
        } else if (!tokens_csv.empty()) {
            prompt = cli_tokens;
            if (tok && tok->is_muse_arch()) chat_stops = tok->default_stop_ids();
        }

        if (wide_bench > 0) {
            return run_wide_bench(eng, wide_bench, prompt, gen_n);
        }

        if (prompt.empty()) {
            prompt = {eng.cfg.bos_id >= 0 ? eng.cfg.bos_id : 1};
        }
        if (prompt.size() > static_cast<size_t>(eng.max_ctx)) {
            std::fprintf(stderr, "[b70_engine] ERROR: the prompt (%zu tokens) does not fit --ctx %d\n", prompt.size(),
                         eng.max_ctx);
            return 2;
        }

        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = eng.prefill(prompt);
        auto t1 = std::chrono::steady_clock::now();
        double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!dump_prompt_tap(eng, dump_logits_path, dump_hidden_path)) return 1;

        std::vector<int32_t> stops = chat_stops;
        auto add_stop = [&](int32_t id) {
            if (id < 0) return;
            for (int32_t s : stops) if (s == id) return;
            stops.push_back(id);
        };
        add_stop(eng.cfg.eos_id);
        add_stop(eng.cfg.eot_id);
        auto is_stop = [&](int32_t id) {
            for (int32_t s : stops) if (s == id) return true;
            return false;
        };

        std::vector<int32_t> gen;
        gen.reserve(gen_n);
        int total_drafted = 0, total_accepted = 0, mtp_steps = 0;
        auto t2 = std::chrono::steady_clock::now();
        int32_t cur = next_tok;
        if (gen_n > 0) {
            gen.push_back(cur);
            std::vector<int32_t> step_toks;
            if (eng.mtp_draft_count() > 0) step_toks.reserve(size_t(eng.mtp_draft_count()) + 1);
            // Feeding `cur` writes position cur_pos: legal while cur_pos < max_ctx; a speculative step emits at most
            // the remaining positions.
            while (static_cast<int>(gen.size()) < gen_n && !is_stop(cur) && eng.cur_pos < eng.max_ctx) {
                if (eng.mtp_draft_count() > 0) {
                    const int rem = std::min(gen_n - static_cast<int>(gen.size()), eng.max_ctx - eng.cur_pos);
                    int dn = 0, an = 0;
                    eng.decode_step_mtp(cur, rem, step_toks, &dn, &an, &stops);
                    total_drafted += dn;
                    total_accepted += an;
                    ++mtp_steps;
                    for (int32_t t : step_toks) {
                        gen.push_back(t);
                        cur = t;
                        if (is_stop(cur) || static_cast<int>(gen.size()) >= gen_n) break;
                    }
                } else {
                    cur = eng.decode_step(cur);
                    gen.push_back(cur);
                }
            }
            if (static_cast<int>(gen.size()) < gen_n && !is_stop(cur) && eng.cur_pos >= eng.max_ctx)
                std::fprintf(stderr, "[b70_engine] WARN: the context (%d positions) is full after %zu generated tokens\n",
                             eng.max_ctx, gen.size());
        }
        auto t3 = std::chrono::steady_clock::now();
        double dec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        // Prefill supplies the first token, which can already be EOS.
        const int dec_steps = std::max(0, static_cast<int>(gen.size()) - 1);
        const double dec_tps = dec_steps * 1000.0 / std::max(dec_ms, 1e-3);

        // Throughput counts evaluated positions only: a prefix restored from a cache file or snapshot (and the time a
        // cache save took) is reported apart, never as prefill speed.
        const auto& pf = eng.last_prefill;
        if (pf.restored == 0 && pf.keep_ms == 0.0) {
            std::printf("PREFILL %zu tok in %.2f ms (%.1f tok/s)\n",
                        prompt.size(), pref_ms, prompt.size() * 1000.0 / std::max(pref_ms, 1e-3));
        } else {
            const double eval_ms = std::max(0.0, pref_ms - pf.restore_ms - pf.keep_ms);
            std::printf("PREFILL %zu tok in %.2f ms (%.1f tok/s)%s restored=%zu eval=%zu restore_ms=%.2f save_ms=%.2f "
                        "prompt=%zu\n", pf.evaluated, pf.evaluated ? eval_ms : 0.0,
                        pf.evaluated ? double(pf.evaluated) * 1000.0 / std::max(eval_ms, 1e-3) : 0.0,
                        pf.evaluated ? "" : " cached", pf.restored, pf.evaluated, pf.restore_ms, pf.keep_ms, prompt.size());
        }
        // Wave-8E: "mode=..." (+ ", topk=.., delta=.." in speed); Wave-8G: + ", wire=f32|bf16" on TP > 1.
        const std::string mode_s = eng.quality_desc(", ") + eng.wire_desc(", ");
        const char* kv_str = engine_kv_name(eng);
        if (eng.mtp_draft_count() > 0 && (total_drafted > 0 || mtp_steps > 0)) {
            if (eng.mtp_is_adaptive()) {
                const double avg_nd = static_cast<double>(total_drafted) / std::max(mtp_steps, 1);
                const double tok_per_step = static_cast<double>(dec_steps) / std::max(mtp_steps, 1);
                std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d(adapt), steps=%d, avg_nd=%.2f, tok/step=%.2f, accept=%d/%d (%.1f%%), %s]\n",
                            gen.size(), dec_ms, dec_tps,
                            kv_str, cards.size(), slots,
                            eng.mtp_draft_count(), mtp_steps, avg_nd, tok_per_step,
                            total_accepted, total_drafted,
                            100.0 * total_accepted / std::max(total_drafted, 1), mode_s.c_str());
            } else {
                const double tok_per_step = static_cast<double>(dec_steps) / std::max(mtp_steps, 1);
                std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, %s=%d, steps=%d, tok/step=%.2f, accept=%d/%d (%.1f%%), %s]\n",
                            gen.size(), dec_ms, dec_tps,
                            kv_str, cards.size(), slots,
                            eng.spec_kind(), eng.mtp_draft_count(), mtp_steps, tok_per_step,
                            total_accepted, total_drafted,
                            100.0 * total_accepted / std::max(total_drafted, 1), mode_s.c_str());
            }
        } else {
            std::printf("DECODE  %zu tok in %.2f ms (%.2f tok/s) [kv=%s, tp=%zu, slots=%d, mtp=%d, %s]\n",
                        gen.size(), dec_ms, dec_tps,
                        kv_str, cards.size(), slots, eng.mtp_draft_count(), mode_s.c_str());
        }
        std::printf("TOKENS ");
        for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? "," : "", gen[i]);
        std::printf("\n");
        if (tok && (has_prompt || has_chat)) {
            std::vector<int32_t> clean_gen = gen;
            if (!clean_gen.empty() && is_stop(clean_gen.back())) clean_gen.pop_back();
            std::string decoded = has_chat && tok->is_muse_arch()
                ? b70::GGUFTokenizer::muse_reply_text(tok->decode(clean_gen, false))
                : tok->decode(clean_gen, true);
            std::printf("TEXT %s\n", decoded.c_str());
        }
        return 0;
    };

    const bool lfm = detected_arch == "lfm3" || detected_arch == "lfm2" || detected_arch == "lfm2moe";
    const bool arch_supports_prompt_lookup = lfm || detected_arch == "deepseek2" || detected_arch == "deepseek41" ||
        detected_arch == "glm4moelite" || detected_arch == "llama" || detected_arch == "qwen2" ||
        detected_arch == "qwen3" || detected_arch == "qwen3moe" || detected_arch == "phi3" || detected_arch == "mistral3" ||
        detected_arch == "minicpm5" || detected_arch == "muse-glimmer";
    const int max_lookup_k = detected_arch == "deepseek41" ? 5 : 7;
    if (lookup_explicit && lookup_k > 0 && arch_supports_prompt_lookup && slots > 1) {
        std::fprintf(stderr, "ERROR: --lookup requires --slots 1 for architecture '%s'\n", detected_arch.c_str());
        return 2;
    }
    if (lookup_explicit && lookup_k > 0 && !arch_supports_prompt_lookup && !detected_arch.empty()) {
        std::fprintf(stderr, "ERROR: --lookup is unsupported for architecture '%s'\n", detected_arch.c_str());
        return 2;
    }
    if (lookup_explicit && lookup_k > max_lookup_k && arch_supports_prompt_lookup) {
        std::fprintf(stderr, "ERROR: --lookup must be 0..%d for architecture '%s' (got %d)\n",
                     max_lookup_k, detected_arch.c_str(), lookup_k);
        return 2;
    }

    // Inherited lookup is a default, not a new request to enable it for every model.
    // Dense wide serving already leaves lookup off; MLA/LFM enforce their own topology.
    const int effective_lookup_k = arch_supports_prompt_lookup && slots == 1 ? std::min(lookup_k, max_lookup_k) : 0;
    if (!lookup_explicit && effective_lookup_k > 0 &&
        (mtp_draft > 0 || !dflash_dir.empty() || !draft_path.empty())) {
        std::fprintf(stderr, "ERROR: --lookup cannot be combined with --mtp > 0, --dflash, or --draft\n");
        return 2;
    }

    // Checked before any architecture branch, so no model silently ignores --lora. The graph reads the files and refuses
    // an adapter that does not fit the model (std::invalid_argument, exit 2).
    std::string lora_disp, lora_handoff;
    if (!lora_specs.empty()) {
#ifdef B70_XE_LPG
        constexpr bool lora_xe_lpg = true;
#else
        constexpr bool lora_xe_lpg = false;
#endif
        std::string err = b70::cli::check_lora_target(detected_arch, cards.size(), lora_xe_lpg);
        if (err.empty() && b70::is_safetensors_dir(model_path)) err = "--lora requires a GGUF model";
        if (!err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        for (const auto& spec : lora_specs) {
            if (!readable_nonempty_file(spec.path)) {
                std::fprintf(stderr, "ERROR: --lora %s must be a readable, non-empty regular file\n", spec.path.c_str());
                return 2;
            }
            const std::string item = b70::lora::format_lora_spec(spec);
            lora_disp += (lora_disp.empty() ? " lora=" : ",") + item;
            lora_handoff += (lora_handoff.empty() ? "" : "\n") + item;
        }
    }

    // Wave-75M4A2: checked before any architecture branch, so no model silently ignores --audio.
    if (!audio_path.empty()) {
        if (!b70::is_qwen35_family_arch(detected_arch)) {
            std::fprintf(stderr, "ERROR: --audio requires a qwen35 / qwen35moe (MiniCPM-o 5.5) model (got %s)\n",
                         detected_arch.empty() ? "unknown" : detected_arch.c_str());
            return 2;
        }
        if (!readable_nonempty_file(audio_path)) {
            std::fprintf(stderr, "ERROR: --audio %s must be a readable, non-empty regular file\n", audio_path.c_str());
            return 2;
        }
        if (slots != 1 || wide_bench > 0) {
            std::fprintf(stderr, "ERROR: qwen35 --audio runs one sequence (--slots 1, no --wide-bench)\n");
            return 2;
        }
        if (!draft_path.empty() || !dflash_dir.empty() || spec_explicit || mtp_draft > 0 ||
            (lookup_explicit && lookup_k > 0)) {
            std::fprintf(stderr, "ERROR: --audio cannot be combined with --draft, --dflash, --spec, --mtp > 0 or --lookup > 0\n");
            return 2;
        }
    }

    // Wave-75M4B2: the same for --tts and --token2wav.
    if (!tts_path.empty() || !token2wav_dir.empty()) {
        const char* flag = tts_path.empty() ? "--token2wav" : "--tts";
        if (!b70::is_qwen35_family_arch(detected_arch)) {
            std::fprintf(stderr, "ERROR: %s requires a qwen35 / qwen35moe (MiniCPM-o 5.5) model (got %s)\n", flag,
                         detected_arch.empty() ? "unknown" : detected_arch.c_str());
            return 2;
        }
        if (!tts_path.empty() && !readable_nonempty_file(tts_path)) {
            std::fprintf(stderr, "ERROR: --tts %s must be a readable, non-empty regular file\n", tts_path.c_str());
            return 2;
        }
        if (!token2wav_dir.empty()) {
            std::error_code ec;
            if (!std::filesystem::is_directory(token2wav_dir, ec) || ec) {
                std::fprintf(stderr, "ERROR: --token2wav %s must be a directory\n", token2wav_dir.c_str());
                return 2;
            }
            for (const auto& file : token2wav_files(token2wav_dir))
                if (!readable_nonempty_file(file)) {
                    std::fprintf(stderr, "ERROR: --token2wav: %s must be a readable, non-empty regular file\n", file.c_str());
                    return 2;
                }
        }
        if (cards.size() > 1 || slots != 1 || wide_bench > 0) {
            std::fprintf(stderr, "ERROR: qwen35 %s runs one sequence on one card (--card N, --slots 1, no --wide-bench)\n", flag);
            return 2;
        }
        if (!draft_path.empty() || !dflash_dir.empty() || spec_explicit || mtp_draft > 0 ||
            (lookup_explicit && lookup_k > 0)) {
            std::fprintf(stderr, "ERROR: %s cannot be combined with --draft, --dflash, --spec, --mtp > 0 or --lookup > 0\n", flag);
            return 2;
        }
    }

    // 3) Inkling-2-Mini GGUFs: the native graphs (Wave-8V; --vision and prefix caches since M7). M9 retired the
    //    Mega-Win #62 backend, so INK_SPLIT_PIPE (its 2-card Split+Pipe) exits 2 instead of switching backends.
#ifndef B70_XE_LPG
    if (is_inkling2_arch(detected_arch)) {
        if (!dflash_dir.empty()) {
            std::fprintf(stderr, "ERROR: --dflash is the native Qwen4 DFlash-2 drafter; for Inkling-2 use --draft <gguf>\n");
            return 2;
        }
        if (env_flag_on("INK_SPLIT_PIPE")) return inkling2_legacy_retired("INK_SPLIT_PIPE");
        // Prefix state files: the CLI flags, else INK_CACHE_LOAD / INK_CACHE_SAVE (or Win #62's INK_LOAD_CACHE /
        // INK_SAVE_CACHE names).
        auto env_path = [](const char* a, const char* b) {
            const char* v = std::getenv(a);
            if (!v || !*v) v = std::getenv(b);
            return std::string(v && *v ? v : "");
        };
        if (cache_load.empty()) cache_load = env_path("INK_CACHE_LOAD", "INK_LOAD_CACHE");
        if (cache_save.empty()) cache_save = env_path("INK_CACHE_SAVE", "INK_SAVE_CACHE");
        const bool use_wide = force_wide || (wide_bench > 0) || (slots > 1);
        const int eff_seqs = std::max(slots, wide_bench);
        // The same checks for --print-dispatch and a launch: topology, drafter, draft depth and sum mode (exit 2).
        const auto backend = use_wide ? b70::cli::Backend::InklingNativeWide : b70::cli::Backend::InklingNative;
        if (const std::string err = b70::cli::check_topology(backend, cards.size(), eff_seqs); !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        // The DFlash-2 drafter checks at most 7 tokens per step.
        if (spec_k < -1 || spec_k > 7 || (spec_k == 0 && !draft_path.empty())) {
            std::fprintf(stderr, "ERROR: --spec must be %s for Inkling-2 (got %d)\n",
                         draft_path.empty() ? "0..7" : "1..7 with --draft", spec_k);
            return 2;
        }
        const int ink_spec = draft_path.empty() ? 0 : (spec_k < 0 ? 7 : spec_k);
        // Partial TP sums are lossy: only under an explicit non-lossless --mode (or B70_MODE), judged on the mode as
        // requested before the KV rule (--kv q8_0 alone never selects them). Wave-15F: with
        // INK_TP_EXACT unset, --mode balanced / speed on 2 or 4 cards selects them by itself (default placement,
        // sharded experts); an explicit INK_TP_EXACT is honoured verbatim (=0 under lossless still exits 2).
        const b70::QualityMode ink_requested = mode_explicit ? mode_requested : b70::QualityMode::Lossless;
        const b70::ink_p2p::SumPlan ink_sums = b70::ink_p2p::resolve_sum_plan(
            int(cards.size()), use_wide, ink_requested == b70::QualityMode::Lossless);
        const bool ink_partial = ink_sums.partial;
        if (const std::string err = b70::ink_p2p::sum_mode_error(ink_partial, ink_requested == b70::QualityMode::Lossless);
            !err.empty()) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        const char* dpas_env = std::getenv("INK_NVFP4_DPAS_NONLOSSLESS");
        const std::string_view dpas_override = dpas_env ? dpas_env : "";
        if (!dpas_override.empty() && dpas_override != "0" && dpas_override != "1") {
            std::fprintf(stderr, "ERROR: INK_NVFP4_DPAS_NONLOSSLESS must be 0 or 1\n");
            return 2;
        }
        if (dpas_override == "1" && ink_requested == b70::QualityMode::Lossless) {
            std::fprintf(stderr, "ERROR: INK_NVFP4_DPAS_NONLOSSLESS=1 changes NVFP4 arithmetic and requires "
                                 "--mode balanced or speed\n");
            return 2;
        }
        if (mode_explicit && ink_requested == b70::QualityMode::Lossless && kv_explicit && q8_kv) {
            std::fprintf(stderr, "ERROR: Inkling-2 --mode lossless requires --kv f16\n");
            return 2;
        }
        const bool ink_q8_kv = use_wide && ink_requested != b70::QualityMode::Lossless && (!kv_explicit || q8_kv);
        const char* ink_kv_fmt = ink_kv_fmt_name(ink_q8_kv, ink_wide_q4_kv_env(ink_q8_kv));
        const bool ink_dpas_requested = ink_requested != b70::QualityMode::Lossless && dpas_override != "0";
        const b70::QualityMode ink_mode = (ink_partial || ink_dpas_requested || ink_q8_kv)
                                              ? ink_requested : b70::QualityMode::Lossless;
        // The graph additionally checks the GGUF weight layout when loading the model.
        const char* compact_env = std::getenv("B70_INKLING_NV_COMPACT");
        const bool ink_dpas = ink_dpas_requested && max_ctx >= (use_wide ? 2 : 4) &&
                              (cards.size() == 1 || (!use_wide && ink_partial)) &&
                              !(compact_env && std::string_view(compact_env) == "0");
        if (use_wide && !draft_path.empty()) {
            std::fprintf(stderr, "ERROR: native Inkling-2 wide decoding has no DFlash-2 drafter; drop --draft or run "
                                 "--slots 1\n");
            return 2;
        }
        const bool ink_files = !vision_path.empty() || !cache_load.empty() || !cache_save.empty();
        if (use_wide && ink_files) {
            std::fprintf(stderr, "ERROR: native Inkling-2 wide decoding has no image encoder or prefix cache; drop "
                                 "--vision / --cache-load / --cache-save or run --slots 1\n");
            return 2;
        }
        // The native one-sequence graph's attention-head mode: checked before a dispatch is printed or anything loads.
        if (!use_wide) {
            if (const std::string err = b70::ink_p2p::tp_heads_error(std::getenv("INK_TP_HEADS")); !err.empty()) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 2;
            }
        }

        const char* p2p_str = p2p_enabled ? "auto" : "off";
        if (print_dispatch) {
            std::printf("DISPATCH backend=%s arch=%s model=%s cards=%s ctx=%d slots=%d draft=%s serve=%d spec=%d "
                        "mode=%s tp_sums=%s nvfp4_dpas=%s "
                        "p2p=%s kv=%s vision=%s cache_load=%s cache_save=%s",
                        b70::cli::backend_name(backend), detected_arch.c_str(), model_path.c_str(), cards_joined.c_str(),
                        max_ctx, eff_seqs, draft_path.empty() ? "none" : draft_path.c_str(), serve ? 1 : 0, ink_spec,
                        b70::quality_mode_name(ink_mode), ink_partial ? "partial" : "exact", ink_dpas ? "on" : "off", p2p_str,
                        ink_kv_fmt, vision_path.empty() ? "none" : vision_path.c_str(),
                        cache_load.empty() ? "none" : cache_load.c_str(),
                        cache_save.empty() ? "none" : cache_save.c_str());
            if (pci_cards_given) {
                std::printf(" pci_cards=%s pci_ranks=%s", pci_cards_joined.c_str(),
                            b70::format_pci_rank_map(cards, resolved_pci_bdfs).c_str());
            }
            std::putchar('\n');
            return 0;
        }
#if defined(__linux__)
        if (p2p_explicit) {
            setenv("B70_TP_P2P", p2p_enabled ? "1" : "0", 1);
        }
#endif
        if (cards.size() > 1 && !p2p_enabled) {
            std::fprintf(stderr, "[b70_engine] TP=%zu P2P disabled (%s); using host-staging AllReduce\n",
                         cards.size(), p2p_explicit ? "--p2p off / --no-p2p" : "B70_TP_P2P=0");
        }
#if defined(__linux__)
        // The graph reads INK_TP_EXACT when it loads; set only for a real launch, so --print-dispatch leaves the
        // process environment untouched. `automatic` means INK_TP_EXACT is unset or empty (empty reads as exact), so
        // overwriting never replaces an explicit value.
        if (ink_sums.automatic) setenv("INK_TP_EXACT", "0", 1);
        if (ink_dpas && dpas_override.empty() && setenv("INK_NVFP4_DPAS_NONLOSSLESS", "1", 1) != 0) {
            std::perror("setting INK_NVFP4_DPAS_NONLOSSLESS");
            return 1;
        }
        if (use_wide && setenv("B70_INK_WIDE_Q8_KV", ink_q8_kv ? "1" : "0", 1) != 0) {
            std::perror("setting B70_INK_WIDE_Q8_KV");
            return 1;
        }
#elif defined(_WIN32)
        if (use_wide && _putenv_s("B70_INK_WIDE_Q8_KV", ink_q8_kv ? "1" : "0") != 0) {
            std::perror("setting B70_INK_WIDE_Q8_KV");
            return 1;
        }
#endif
        if (ink_partial)
            std::fprintf(stderr, "[b70_engine] WARN: %s: partial TP sums (FP32 reassociation, can change "
                                 "tokens), running --mode %s\n",
                         ink_sums.automatic ? "--mode non-lossless on TP 2/4 (INK_TP_EXACT=1 keeps exact sums)"
                                            : "INK_TP_EXACT=0",
                         b70::quality_mode_name(ink_mode));
        else if (ink_mode == b70::QualityMode::Lossless && ink_requested != b70::QualityMode::Lossless)
            std::fprintf(stderr, "[b70_engine] WARN: native Inkling-2 runs lossless with FP16 KV; --mode ignored\n");
        if (kv_explicit && q8_kv && !ink_q8_kv)
            std::fprintf(stderr, "[b70_engine] WARN: --kv q8_0 ignored (FP16 KV); Inkling-2 requires wide decoding "
                                 "and --mode balanced or speed for Q8_0 KV\n");
        if (draft_path.empty() && spec_k >= 0)
            std::fprintf(stderr, "[b70_engine] WARN: --spec %d needs --draft <dflash2.gguf>; ignored\n", spec_k);
        if (mtp_draft > 0)
            std::fprintf(stderr, "[b70_engine] WARN: Inkling-2 has no MTP head; --mtp %d ignored (use --draft)\n", mtp_draft);
#if defined(__linux__)
        setenv("ZES_ENABLE_SYSMAN", "1", 0);   // the graphs size their buffers from the card's free memory
#endif
        try {
            auto tok = load_tokenizer();
            CliInklingEngine eng(model_path, cards, max_ctx, use_wide ? eff_seqs : 1, use_wide, draft_path,
                                 ink_spec, ink_mode, vision_path, cache_load, cache_save, serve);
            if (const std::string err = b70::verify_loaded_pci_bdfs(pci_cards_given, resolved_pci_bdfs, eng.pci_bdfs);
                !err.empty()) {
                throw std::runtime_error(err);
            }
            if (use_wide && eng.q8_kv) {
                if (std::string_view(engine_kv_name(eng)) == "q4")
                    std::fprintf(stderr, "[b70_engine] mode=%s kv=q4; asymmetric Q4 KV overrides q8_0 for wide Inkling-2 (B70_INK_WIDE_KV_Q4=1, can change tokens)\n",
                                 b70::quality_mode_name(eng.mode));
                else
                    std::fprintf(stderr, "[b70_engine] mode=%s kv=q8_0; Q8_0 KV enabled for wide Inkling-2 (can change tokens)\n",
                                 b70::quality_mode_name(eng.mode));
            }
            if (ink_dpas && eng.mode != b70::QualityMode::Lossless)
                std::fprintf(stderr,
                             use_wide ? "[b70_engine] mode=%s kv=%s; FP16 DPAS enabled for wide NVFP4 experts at 2..512 rows "
                                        "(can change tokens)\n"
                                      : "[b70_engine] mode=%s kv=%s; FP16 DPAS enabled for eligible compact NVFP4 "
                                        "experts at 4..8 rows (can change tokens)\n",
                             b70::quality_mode_name(eng.mode), engine_kv_name(eng));
            if (!check_capped_vram_min_kv_for_engine(eng)) {
                std::fprintf(stderr, "[b70_engine] FATAL: load-time B70_VRAM_CAP_MIB minimum-KV guard failed; refusing @@READY.\n");
                return 1;
            }
            if (const char* it = std::getenv("INK_IMAGE_TEST"); it && *it) return eng.image_test(it);
            return run_loaded(eng, tok.get());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[b70_engine] FATAL: %s\n", e.what());
            return 1;
        }
    }

#endif
    if (kv_auto_balanced_notice) {
        std::fprintf(stderr, "[b70_engine] NOTICE: --kv %s compresses the KV cache, so mode=balanced was "
                             "auto-selected (pass --mode balanced explicitly to silence this notice)\n",
                     fp4_kv ? "fp4" : "q8_0");
    }
    if (kv_explicit && q8_kv && mode_explicit && mode_requested == b70::QualityMode::Lossless) {
        std::fprintf(stderr, "ERROR: --mode lossless cannot be combined with --kv q8_0 (q8_0 compresses the KV cache "
                             "and is not lossless); use --kv f16 for lossless or --mode balanced for q8_0 KV\n");
        return 2;
    }
    // The single-sequence graphs encode on rank 0. Validate before reporting a launchable dispatch.
    if (!vision_path.empty()) {
#ifdef B70_XE_LPG
#ifdef _WIN32
        if (detected_arch == "muse-glimmer") {
            if (!draft_path.empty()) {
                std::fprintf(stderr, "ERROR: Xe-LPG Muse --vision cannot be combined with --draft\n");
                return 2;
            }
        } else
#endif
        if (detected_arch != "gemma4" && detected_arch != "lfm2") {
            std::fprintf(stderr, "ERROR: Xe-LPG --vision requires gemma4 (gemma4uv) or lfm2 (LFM2-VL) with a matching "
                                 "mmproj (got %s)\n",
                         detected_arch.empty() ? "unknown" : detected_arch.c_str());
            return 2;
        }
#endif
        if (!b70::is_qwen35_family_arch(detected_arch) && detected_arch != "gemma4" &&
            detected_arch != "qwen4exp" && detected_arch != "lfm3" && detected_arch != "lfm2" &&
            detected_arch != "lfm2moe" && detected_arch != "muse-glimmer") {
            std::fprintf(stderr, "ERROR: --vision requires Inkling-2, qwen35, qwen35moe, qwen4exp, gemma4, lfm3, lfm2, "
                                 "lfm2moe or muse-glimmer (got %s)\n",
                         detected_arch.empty() ? "unknown" : detected_arch.c_str());
            return 2;
        }
#ifdef _WIN32
        struct _stat64 vst {};
        if (::_stat64(vision_path.c_str(), &vst) != 0 || (vst.st_mode & _S_IFMT) != _S_IFREG ||
            vst.st_size <= 0 || ::_access(vision_path.c_str(), 4) != 0) {
#else
        struct stat vst {};
        if (::stat(vision_path.c_str(), &vst) != 0 || !S_ISREG(vst.st_mode) ||
            vst.st_size <= 0 || ::access(vision_path.c_str(), R_OK) != 0) {
#endif
            std::fprintf(stderr, "ERROR: --vision %s must be a readable, non-empty regular file\n", vision_path.c_str());
            return 2;
        }
        // Gemma 4 on one card: pictures go to slot 0, the other slots take text.
        const bool vision_slots_ok = slots == 1 || (detected_arch == "gemma4" && cards.size() == 1);
        if (!vision_slots_ok || wide_bench > 0) {
            std::fprintf(stderr, "ERROR: %s --vision runs one sequence (--slots 1, no --wide-bench)\n",
                         detected_arch.c_str());
            return 2;
        }
    }
    if (!cache_load.empty() || !cache_save.empty()) {
        std::fprintf(stderr, "ERROR: --cache-load / --cache-save are Inkling-2 options (this model's "
                             "architecture is %s)\n", detected_arch.empty() ? "unknown" : detected_arch.c_str());
        return 2;
    }

    // Wave-8G: the BF16 decode wire rounds the TP partial sums; it never runs lossless (fail closed, no relabel).
    // Checked before --print-dispatch too so invalid combinations never report a launchable dispatch plan.
    if (!b70::decode_wire_allowed(decode_wire, quality)) {
        std::fprintf(stderr, "ERROR: --decode-wire bf16 (or B70_TP_DECODE_WIRE=bf16) is lossy and cannot run --mode lossless; "
                             "use --mode balanced or speed, or --decode-wire auto|f32\n");
        return 2;
    }

    // LFM3's graph (also LFM2.5 lfm2 / lfm2moe, Wave-16C) supports only one GPU and one sequence, with no wide
    // benchmark. Reject the known-incompatible topology before reporting dispatch or loading weights.
    if (lfm) {
        if (cards.size() != 1 || slots != 1) {
            std::fprintf(stderr, "ERROR: %s requires exactly one GPU and one sequence slot\n", detected_arch.c_str());
            return 2;
        }
        if (wide_bench > 0 && !serve) {
            std::fprintf(stderr, "ERROR: architecture '%s' does not support wide-batch mode\n", detected_arch.c_str());
            return 2;
        }
    }

#ifdef B70_XE_LPG
    // Issue #385: the Xe-LPG Gemma 4 graph runs one sequence (check_xe_lpg_target already required one card).
    if (detected_arch == "gemma4" && (slots != 1 || wide_bench > 0)) {
        std::fprintf(stderr, "ERROR: Xe-LPG gemma4 runs one sequence (--slots 1, no --wide-bench)\n");
        return 2;
    }
#endif

    if (detected_arch == "muse-glimmer") {
        // Wave-2AN, Wave-P1A: --slots 2..16 on one card, target only. --vision has already required one slot, --lookup too.
#ifdef B70_XE_LPG
        constexpr int most_slots = 1;
#else
        const int most_slots = cards.size() == 1 && draft_path.empty() ? 16 : 1;
#endif
        if ((cards.size() != 1 && cards.size() != 2 && cards.size() != 4) || requested_slots < 1 || requested_slots > most_slots ||
            slots < 1 || slots > most_slots || force_wide ||
            (wide_bench > 0 && (requested_slots == 1 || wide_bench > requested_slots))) {
            std::fprintf(stderr, "ERROR: muse-glimmer needs 1, 2 or 4 cards with --slots 1, or one card with --slots 2..16 and no --draft\n");
            return 2;
        }
        // Issue #712: Phase A wide-batch decoding is greedy-only. Reject non-greedy sampling before
        // --print-dispatch and before any weights load (single-slot Muse sampling stays supported).
        if ((slots > 1 || requested_slots > 1) && b70::ModelGraphBase::sampling_needed(cli_sampling)) {
            std::fprintf(stderr, "ERROR: muse-glimmer --slots %d (Phase A) supports greedy decoding only (remove sampling flags or use --slots 1)\n", slots);
            return 2;
        }
        // Muse keeps FP16 in every mode unless a compressed target cache was requested.
        q8_kv = kv_explicit && q8_kv;
        if (q8_kv && mode_explicit && mode_requested == b70::QualityMode::Lossless) {
            std::fprintf(stderr, "ERROR: muse-glimmer --mode lossless requires --kv f16\n");
            return 2;
        }
        // Wave-2AO (#714): preserve fail-closed FP4 KV guards before --print-dispatch and before weights load.
        try {
            const auto muse_fp4 = b70::muse::fp4kv::env_global_fp4();
            const bool muse_lossless = (quality == b70::QualityMode::Lossless) ||
                                       (mode_explicit && mode_requested == b70::QualityMode::Lossless);
            b70::muse::fp4kv::check_global_fp4(muse_lossless, q8_kv, muse_fp4.has_value(), int(cards.size()));
#ifdef B70_XE_LPG
            if (muse_fp4) {
                throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 is not available on Xe-LPG");
            }
#endif
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 2;
        }
        if (!dflash_dir.empty() || mtp_draft < -1 || mtp_draft > 0 ||
            mtp_adaptive.enabled || mtp_tau_explicit || mtp_tau_cum_explicit) {
            std::fprintf(stderr, "ERROR: muse-glimmer supports --draft <DFlash-2.gguf> or --lookup 0..7\n");
            return 2;
        }
        if (spec_explicit && (draft_path.empty() || spec_k < 1 || spec_k >= b70::muse::df2::kPolicyMaxRows)) {
            std::fprintf(stderr, "ERROR: muse-glimmer --spec requires --draft and depth 1..15\n");
            return 2;
        }
        if (!draft_path.empty()) {
            if (!readable_nonempty_file(draft_path)) {
                std::fprintf(stderr, "ERROR: --draft %s is not a readable, non-empty regular file\n", draft_path.c_str());
                return 2;
            }
            // Static and dynamic --print-dispatch both run the pure-CPU DFlash-2
            // check here; UniversalEngine revalidates on an actual launch. Never
            // load a Muse pack DSO just to inspect dispatch.
#if !defined(B70_XE_LPG) || defined(_WIN32)
            if (print_dispatch) {
                try {
                    b70::GGUFFile draft(draft_path, b70::GGUFFile::SingleFileOnly{});
                    b70::muse::df2::validate(draft);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "ERROR: muse-glimmer --draft: %s\n", e.what());
                    return 2;
                }
            }
#endif
            // Resolve the companion once, before dispatch printing and generic MTP handling.
            dflash_dir = std::move(draft_path);
            draft_path.clear();
        }
    }

    // Wave-NC1: one sequence, FP16 KV in every mode. One card, or two or four with every expert on a card (EP2, EP4).
    // Wave-NC4: --draft <mtp-NemoChonk-*.gguf> (blk.40).
    int nemochonk_mtp_k = 0;
    if (detected_arch == "nemochonk") {
        if ((cards.size() != 1 && cards.size() != 2 && cards.size() != 4) || requested_slots != 1 || slots != 1 ||
            force_wide || wide_bench > 0) {
            std::fprintf(stderr, "ERROR: nemochonk needs 1, 2 or 4 cards and one sequence (--slots 1, no --wide / --wide-bench)\n");
            return 2;
        }
        q8_kv = kv_explicit && q8_kv;
        if (q8_kv) {
            std::fprintf(stderr, "ERROR: nemochonk supports --kv f16 only\n");
            return 2;
        }
        if (mode_requested == b70::QualityMode::Speed) {
            std::fprintf(stderr, "ERROR: nemochonk supports --mode lossless or balanced\n");
            return 2;
        }
        if (!dflash_dir.empty() || mtp_draft > 0 || mtp_adaptive.enabled) {
            std::fprintf(stderr, "ERROR: nemochonk drafts with --draft <mtp-NemoChonk-*.gguf> [--spec 1..3] only (drop --dflash and --mtp)\n");
            return 2;
        }
        if (spec_explicit && draft_path.empty()) {
            std::fprintf(stderr, "ERROR: nemochonk --spec needs --draft <mtp-NemoChonk-*.gguf>\n");
            return 2;
        }
        if (spec_explicit && (spec_k < 1 || spec_k > 3)) {
            std::fprintf(stderr, "ERROR: --spec must be 1..3 with a nemochonk --draft (got %d)\n", spec_k);
            return 2;
        }
        // B70_NEMOCHONK_MTP=0 runs the same command line without the drafter: its file is not looked at and spec / mtp are 0.
        // The values are those NemoChonkGraph accepts.
        int mtp_on = 1;
        if (const char* v = std::getenv("B70_NEMOCHONK_MTP");
            v && *v && (!b70::cli::parse_int(v, mtp_on) || (mtp_on != 0 && mtp_on != 1))) {
            std::fprintf(stderr, "ERROR: B70_NEMOCHONK_MTP must be 0 or 1 (got '%s')\n", v);
            return 2;
        }
        if (!draft_path.empty() && mtp_on == 0) {
            std::fprintf(stderr, "[b70_engine] B70_NEMOCHONK_MTP=0: --draft %s is not used (mtp=0)\n", draft_path.c_str());
            draft_path.clear();
        } else if (!draft_path.empty()) {
            if (!readable_nonempty_file(draft_path)) {
                std::fprintf(stderr, "ERROR: --draft %s is not a readable, non-empty regular file\n", draft_path.c_str());
                return 2;
            }
            nemochonk_mtp_k = spec_explicit ? spec_k : 3;
        }
    }

    // Wave-13B: Gemma-4 tensor parallel (--cards a,b[,c,d]) runs one sequence on 2 or 4 cards. Model dimensions
    // (heads, per-layer K/V heads, FFN, experts divisible by TP; no per-layer embeddings) are checked at load.
    if (detected_arch == "gemma4" && cards.size() > 1) {
        if (cards.size() != 2 && cards.size() != 4) {
            std::fprintf(stderr, "ERROR: Gemma-4 tensor parallel needs 2 or 4 cards (got %zu)\n", cards.size());
            return 2;
        }
        if (slots != 1 || wide_bench > 0) {
            std::fprintf(stderr, "ERROR: Gemma-4 on %zu cards runs one sequence (--slots 1, no --wide-bench)\n",
                         cards.size());
            return 2;
        }
    }

    int speed_topk_cfg = speed_topk_cli;
    float speed_delta_cfg = speed_delta_set ? speed_delta_cli : b70::kSpeedDeltaDefault;
    // DeepSeek-V4.1-Flash runs expert-parallel over 1..8 cards, 1..128 sequences, FP16 KV default (opt-in FP4 KV). Checked before
    // --print-dispatch so a wrong topology exits 2 without touching 154 GiB of weights.
    int dsv41_spec_k = 0;   // deepseek41 DSpark depth (0 = no drafter)
    if (detected_arch == "deepseek41") {
        if (cards.empty() || cards.size() > 8) {
            std::fprintf(stderr, "ERROR: deepseek41 requires 1..8 GPUs (--card N or --cards ...; got %zu)\n",
                         cards.size());
            return 2;
        }
        if (!dsv41_slots_ok()) return 2;
        if (wide_bench > 0 && slots < 2) {
            std::fprintf(stderr, "ERROR: deepseek41 --wide-bench requires --slots 2..%d (got %d)\n", max_dsv41_slots, slots);
            return 2;
        }
        if (slots > 1 && !draft_path.empty()) {
            std::fprintf(stderr, "ERROR: deepseek41 --draft requires --slots 1\n");
            return 2;
        }
        if (kv_explicit && q8_kv) {
            std::fprintf(stderr, "ERROR: deepseek41 requires FP16 KV (no --kv q8_0)\n");
            return 2;
        }
        q8_kv = false;
        // Resolve even at mode 0/1 startup: O mode 2 reuses the graph's stored options.
        speed_topk_cfg = b70::dsv41_speed_cone::speed_topk(speed_topk_cli);
        speed_delta_cfg = std::isfinite(speed_delta_cli) ? speed_delta_cli : 0.0f;
        if (!dflash_dir.empty() || (mtp_explicit && mtp_draft != 0)) {
            std::fprintf(stderr, "ERROR: deepseek41 has no --dflash or --mtp drafter; use --draft <dspark.gguf> "
                                 "[--spec 1..5] or --lookup 1..5\n");
            return 2;
        }
        // Wave-17J: DSpark block drafter (deepseek41_dspark.hpp). Default depth k = 5 (the file's block size).
        if (spec_explicit && draft_path.empty()) {
            std::fprintf(stderr, "ERROR: --spec needs --draft <dspark.gguf> with deepseek41\n");
            return 2;
        }
        if (spec_explicit && (spec_k < 1 || spec_k > 5)) {
            std::fprintf(stderr, "ERROR: --spec must be 1..5 with a deepseek41 DSpark --draft (got %d)\n", spec_k);
            return 2;
        }
        if (!draft_path.empty() && !readable_nonempty_file(draft_path)) {
            std::fprintf(stderr, "ERROR: --draft %s is not a readable, non-empty regular file\n", draft_path.c_str());
            return 2;
        }
        dsv41_spec_k = draft_path.empty() ? 0 : (spec_explicit ? spec_k : 5);
#if defined(__linux__)
        // Live free VRAM on all selected cards for the load preflight: Sysman must be on before the first SYCL call.
        setenv("ZES_ENABLE_SYSMAN", "1", 0);
#endif
    }

    // Wave-12A: validate Gemma-4 + --draft <gemma4-assistant MTP gguf> BEFORE --print-dispatch so invalid
    // invocations always exit 2. Depth: --spec 1..4, else --mtp 0..4, else 4 (Wave-20D #259).
    // Wave-12C: qwen35 + --draft <mtp-Qwen3.8-*.gguf> (official blk.N nextn drafter), one sequence, TP 1/2/4.
    int gemma_mtp_k = 0;
    int qwen35_mtp_k = 0;
    // Issue #716: LFM2.5-24B-A2B + --draft <DSpark gguf>. --spec 0 without --draft is the target alone. The Xe-LPG
    // worker has already refused --draft and --spec above.
    int lfm_dspark_k = 0;
    const bool is_lfm_family = detected_arch == "lfm2moe" || detected_arch == "lfm2" || detected_arch == "lfm3";
    if (is_lfm_family && (!draft_path.empty() || spec_explicit)) {
        if (draft_path.empty() && spec_k != 0) {
            std::fprintf(stderr, "ERROR: %s --spec %d needs --draft <LFM2.5 DSpark gguf> (--spec 0 runs without a drafter)\n",
                         detected_arch.c_str(), spec_k);
            return 2;
        }
        if (!draft_path.empty()) {
            if (spec_explicit && (spec_k < 1 || spec_k > 7)) {
                std::fprintf(stderr, "ERROR: --spec must be 1..7 with an %s DSpark --draft (got %d)\n",
                             detected_arch.c_str(), spec_k);
                return 2;
            }
            if (cards.size() != 1 || slots != 1 || wide_bench > 0) {
                std::fprintf(stderr, "ERROR: %s DSpark drafting runs one sequence on one card (--card N --slots 1, no --wide-bench)\n",
                             detected_arch.c_str());
                return 2;
            }
            if (!vision_path.empty() || !dflash_dir.empty() || mtp_draft > 0 || effective_lookup_k > 0) {
                std::fprintf(stderr, "ERROR: %s --draft cannot be combined with --vision, --dflash, --mtp > 0 or --lookup > 0\n",
                             detected_arch.c_str());
                return 2;
            }
            if (!readable_nonempty_file(draft_path)) {
                std::fprintf(stderr, "ERROR: --draft %s is not a readable, non-empty regular file\n", draft_path.c_str());
                return 2;
            }
            lfm_dspark_k = spec_explicit ? spec_k : 7;
        }
    }
    const bool is_qwen35_family = b70::is_qwen35_family_arch(detected_arch);
    if (is_qwen35_family && (!draft_path.empty() || spec_explicit || (mtp_explicit && mtp_draft != 0))) {
        if (spec_explicit && (spec_k < 1 || spec_k > 4)) {
            std::fprintf(stderr, "ERROR: --spec must be 1..4 with %s MTP (got %d)\n", detected_arch.c_str(), spec_k);
            return 2;
        }
        if (mtp_explicit && (mtp_draft < 0 || mtp_draft > 4)) {
            std::fprintf(stderr, "ERROR: --mtp must be 0..4 with %s MTP (got %d)\n", detected_arch.c_str(), mtp_draft);
            return 2;
        }
        if (wide_bench > 0 || (cards.size() > 1 && slots != 1)) {
            std::fprintf(stderr, "ERROR: %s MTP drafting does not support --wide-bench or multi-card --slots > 1\n",
                         detected_arch.c_str());
            return 2;
        }
        if (slots > 1) {   // the graph has no wide path: clamp CLI value too so DISPATCH/DECODE match @@READY slots=1
            std::fprintf(stderr, "[b70_engine] NOTE: %s MTP runs slot 0 serially; --slots %d is clamped to 1\n",
                         detected_arch.c_str(), slots);
            slots = 1;
        }
        qwen35_mtp_k = spec_explicit ? spec_k : (mtp_explicit ? mtp_draft : 3);
        mtp_draft = 0;   // the depth travels via B70_QWEN35_MTP_K; UniversalEngine's --mtp is the Qwen4 blk.40 knob
    } else if (!draft_path.empty() && detected_arch != "deepseek41" && detected_arch != "nemochonk" && !is_lfm_family) {
        if (detected_arch != "gemma4") {
            std::fprintf(stderr, "ERROR: --draft needs a Gemma-4, Qwen3.5/3.8, Inkling-2, Muse Glimmer, NemoChonk, DeepSeek-V4.1 (DSpark), or "
                                 "LFM2/LFM2.5/LFM3 (DSpark) target (got %s)\n",
                         detected_arch.empty() ? "unknown" : detected_arch.c_str());
            return 2;
        }
        if (spec_explicit && (spec_k < 1 || spec_k > 4)) {
            std::fprintf(stderr, "ERROR: --spec must be 1..4 with a Gemma-4 --draft (got %d)\n", spec_k);
            return 2;
        }
        if (mtp_explicit && (mtp_draft < 0 || mtp_draft > 4)) {
            std::fprintf(stderr, "ERROR: --mtp must be 0..4 with a Gemma-4 --draft (got %d)\n", mtp_draft);
            return 2;
        }
        // On one card MTP drafts for slot 0 (the serial path), and W / WN / WC / WCB run the target alone on every slot.
        if (wide_bench > 0 || (cards.size() > 1 && slots != 1)) {
            std::fprintf(stderr, "ERROR: Gemma-4 MTP drafting does not support --wide-bench, and needs --slots 1 on more than one card\n");
            return 2;
        }
        gemma_mtp_k = spec_explicit ? spec_k : (mtp_explicit ? mtp_draft : 4);
    }
    // The qwen35 graph has no wide path: say so here, not in run_wide_bench() after the weights are on the card. With MTP the
    // block above has already refused --wide-bench in its own words. --serve never runs the benchmark, as for LFM.
    if (is_qwen35_family && ((wide_bench > 0 && !serve) || force_wide)) {
        std::fprintf(stderr, "ERROR: architecture '%s' does not support wide-batch mode\n", detected_arch.c_str());
        return 2;
    }

    // Issue #505: the DeepSeek EP transport uses the graph's resolver (explicit --p2p / --no-p2p, then B70_TP_P2P=0,
    // then B70_DSV41_EP_P2P), so p2p= / ep_p2p= report what the graph will run. A bad value exits 2 before loading.
    if (detected_arch == "deepseek41") {
        try {
            dsv41_ep_mode = b70::dsv41_ep::resolve_dsv41_ep_p2p_mode(p2p_explicit, p2p_enabled,
                                                                     std::getenv("B70_DSV41_EP_P2P"));
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "ERROR: %s\n", e.what());
            return 2;
        }
        p2p_enabled = dsv41_ep_mode != b70::dsv41_ep::EpP2pMode::Off;
    }
    const char* p2p_str = p2p_enabled ? "auto" : "off";
    if (wide_bench > 0 && detected_arch == "gemma4" && b70::ModelGraphBase::sampling_needed(cli_sampling)) {
        std::fprintf(stderr, "ERROR: --wide-bench parity on gemma4 requires greedy decoding (no sampling flags)\n");
        return 2;
    }
    if (print_dispatch) {
        int muse_disp_spec = spec_k;
        if (detected_arch == "muse-glimmer" && !dflash_dir.empty() && !spec_explicit) {
            try {
                muse_disp_spec = b70::default_muse_dflash_spec(quality);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "ERROR: muse-glimmer --draft: %s\n", e.what());
                return 2;
            }
        }
        const int disp_spec = detected_arch == "deepseek41" ? dsv41_spec_k
                            : detected_arch == "nemochonk" ? nemochonk_mtp_k
                            : is_lfm_family ? lfm_dspark_k
                            : !dflash_dir.empty() ? (detected_arch == "muse-glimmer" ? muse_disp_spec : spec_k)
                            : (is_qwen35_family && qwen35_mtp_k > 0 ? qwen35_mtp_k
                            : (!draft_path.empty() ? gemma_mtp_k : 0));
        const std::string prefix_disp = prefix_cache_dir.empty() ? std::string()
            : " prefix_cache_dir=" + prefix_cache_dir + " prefix_cache_max_bytes=" + std::to_string(prefix_cache_max_bytes);
        std::printf("DISPATCH backend=b70-universal arch=%s model=%s cards=%s ctx=%d slots=%d kv=%s serve=%d dflash=%s spec=%d mode=%s decode_wire=%s p2p=%s mtp_weights=%s vision=%s audio=%s tts=%d token2wav=%d lookup=%d%s%s",
                    detected_arch.empty() ? "unknown" : detected_arch.c_str(),
                    model_path.c_str(), cards_joined.c_str(),
                    max_ctx, slots, fp4_kv ? "fp4" : (q8_kv ? "q8_0" : "f16"), serve ? 1 : 0,
                    dflash_dir.empty() ? "none" : dflash_dir.c_str(), disp_spec,
                    b70::quality_mode_name(quality), b70::decode_wire_name(decode_wire), p2p_str,
                    mtp_weights.empty() ? "none" : mtp_weights.c_str(),
                    vision_path.empty() ? "none" : vision_path.c_str(),
                    audio_path.empty() ? "none" : audio_path.c_str(), tts_path.empty() ? 0 : 1, token2wav_dir.empty() ? 0 : 1,
                    effective_lookup_k, prefix_disp.c_str(), lora_disp.c_str());
        if (lfm_dspark_k > 0) std::printf(" draft=%s", draft_path.c_str());
        if (detected_arch == "deepseek41") {
            std::printf(" ep=%zu", cards.size());
            if (embed_host_explicit) std::printf(" embed_host=%d", int(embed_host_cli));
            if (moe_host_gb_explicit) std::printf(" moe_host_gb=%s", moe_host_gb_cli.c_str());
            if (xeh_explicit) std::printf(" xeh=%s", xeh_cli.c_str());
            if (prefill_borrow_explicit) std::printf(" prefill_borrow=%d", int(prefill_borrow_cli));
            // auto | 1 | 0 | require: the mode DeepSeek41Graph resolves (p2p= stays auto|off for callers).
            std::printf(" ep_p2p=%s", b70::dsv41_ep::ep_p2p_mode_name(dsv41_ep_mode));
        }
        if (detected_arch == "deepseek41" && quality == b70::QualityMode::Speed) {
            std::printf(" topk=%d delta=%g", speed_topk_cfg, double(speed_delta_cfg));
            if (dsv41_spec_k > 0)
                std::printf(" dspark_p_min_default=%.2f", double(b70::dsv41_speed_cone::kDsparkPMinSpeed));
        }
        if (pci_cards_given) {
            std::printf(" pci_cards=%s pci_ranks=%s", pci_cards_joined.c_str(),
                        b70::format_pci_rank_map(cards, resolved_pci_bdfs).c_str());
        }
        std::putchar('\n');
        return 0;
    }
#if defined(__linux__)
    if (mtp_min_nd_cli > 0) {
        setenv("B70_MTP_MIN_ND", std::to_string(mtp_min_nd_cli).c_str(), 1);
    }
    // On multi-card TP>1, disable UR L0 v2 cross-engine copy offload by default on primary compute
    // queues (pure CCS -> lowest decode TPAllReduce latency); q_copy binds directly to hardware BCS
    // via Level Zero immediate-command-list interop for 100% hardware BCS||CCS prefill overlap!
    if (cards.size() > 1 && !b70::env_flag("B70_COPY_OFFLOAD", false)) {
        setenv("UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD", "1", 0);
    }
#endif
    if (cards.size() > 1 && !p2p_enabled) {
        const bool ep_arch = detected_arch == "deepseek41" || detected_arch == "nemochonk";
        const std::string tag = (ep_arch ? "EP=" : "TP=") + std::to_string(cards.size());
        std::fprintf(stderr, "[b70_engine] %s P2P disabled (%s); using %s\n",
                     tag.c_str(),
                     p2p_explicit ? "--p2p off / --no-p2p"
                                  : (detected_arch == "deepseek41" ? "B70_TP_P2P=0 / B70_DSV41_EP_P2P=0|off" : "B70_TP_P2P=0"),
                     ep_arch ? "host-staged EP transport" : "host-staging AllReduce");
    }
    // TP-aware lossless adaptive MTP defaults (overridden by any explicit CLI/env setting).
    // On TP=2/4, per-step TP AllReduce is fixed overhead while marginal verify cost per extra draft
    // drops 2x-4x; we keep 100% lossless greedy parity while avoiding early nd=1 stops and ESIMD M>4 cliffs.
    if (mtp_adaptive.enabled && cards.size() > 1) {
        if (cards.size() >= 4) {
            if (!mtp_tau_explicit)       mtp_adaptive.tau_step    = 0.65f;
            if (!mtp_tau_cum_explicit)   mtp_adaptive.tau_cum     = 0.30f;
            if (!mtp_decay_explicit)     mtp_adaptive.depth_decay = 0.75f;
            if (!mtp_drop_tail_explicit) mtp_adaptive.drop_tail   = true;
        } else {
            if (!mtp_tau_explicit)       mtp_adaptive.tau_step    = 0.68f;
            if (!mtp_tau_cum_explicit)   mtp_adaptive.tau_cum     = 0.35f;
            if (!mtp_decay_explicit)     mtp_adaptive.depth_decay = 0.75f;
            if (!mtp_drop_tail_explicit) mtp_adaptive.drop_tail   = true;
        }
    }

    // Wave-12A: pass validated Gemma-4 MTP draft path/depth via env (always clearing stale env when omitted).
// Wave-17J: the deepseek41 DSpark draft path / depth travel the same way and are always cleared otherwise.
    auto set_handoff_env = [&](const char* k, const char* v) -> bool {
        if (set_env_var(k, v)) return true;
        std::fprintf(stderr, "ERROR: failed to set environment variable %s\n", k);
        return false;
    };
    if (embed_host_explicit && !set_handoff_env("B70_DSV41_EMBED_HOST", embed_host_cli ? "1" : "0")) return 2;
    if (moe_host_gb_explicit && !set_handoff_env("B70_DSV41_MOE_HOST_GB", moe_host_gb_cli.c_str())) return 2;
    if (xeh_explicit) {
        if (!set_handoff_env("B70_DSV41_XEH_PATH", xeh_cli.c_str())) return 2;
    }
    if (prefill_borrow_explicit) {
        if (!set_handoff_env("B70_DSV41_PREFILL_BORROW", prefill_borrow_cli ? "1" : "0")) return 2;
    }
    unset_env_var("B70_QWEN35_MTP_DRAFT");
    if (p2p_explicit) {
        if (!set_handoff_env("B70_TP_P2P", p2p_enabled ? "1" : "0")) return 2;
        if (detected_arch == "deepseek41" && !set_handoff_env("B70_DSV41_EP_P2P", p2p_enabled ? "auto" : "0"))
            return 2;
    }
    unset_env_var("B70_QWEN35_MTP_K");
    unset_env_var("B70_DSV41_DSPARK_DRAFT");
    unset_env_var("B70_DSV41_DSPARK_K");
    unset_env_var("B70_LFM3_DSPARK_DRAFT");
    unset_env_var("B70_LFM3_DSPARK_K");
    unset_env_var("B70_NEMOCHONK_MTP_DRAFT");
    unset_env_var("B70_NEMOCHONK_MTP_K");
    if (detected_arch == "deepseek41" && dsv41_spec_k > 0) {
        unset_env_var("B70_GEMMA4_MTP_DRAFT");
        unset_env_var("B70_GEMMA4_MTP_K");
        if (!set_handoff_env("B70_DSV41_DSPARK_DRAFT", draft_path.c_str()) ||
            !set_handoff_env("B70_DSV41_DSPARK_K", std::to_string(dsv41_spec_k).c_str()))
            return 2;
        std::fprintf(stderr, "[b70_engine] spec=dspark(k=%d) draft=%s\n", dsv41_spec_k, draft_path.c_str());
    } else if (lfm_dspark_k > 0) {
        unset_env_var("B70_GEMMA4_MTP_DRAFT");
        unset_env_var("B70_GEMMA4_MTP_K");
        unset_env_var("B70_PROMPT_LOOKUP");   // avoid inheriting lookup into Lfm3Graph after --draft --lookup 0
        if (!set_handoff_env("B70_LFM3_DSPARK_DRAFT", draft_path.c_str()) ||
            !set_handoff_env("B70_LFM3_DSPARK_K", std::to_string(lfm_dspark_k).c_str())) {
            unset_env_var("B70_LFM3_DSPARK_DRAFT");
            unset_env_var("B70_LFM3_DSPARK_K");
            return 2;
        }
        std::fprintf(stderr, "[b70_engine] spec=dspark(k=%d) draft=%s\n", lfm_dspark_k, draft_path.c_str());
    } else if (is_qwen35_family && (!draft_path.empty() || qwen35_mtp_k > 0)) {
        unset_env_var("B70_GEMMA4_MTP_DRAFT");
        unset_env_var("B70_GEMMA4_MTP_K");
        if (!draft_path.empty() && !set_handoff_env("B70_QWEN35_MTP_DRAFT", draft_path.c_str())) return 2;
        if (!set_handoff_env("B70_QWEN35_MTP_K", std::to_string(qwen35_mtp_k).c_str())) return 2;
        std::fprintf(stderr, "[b70_engine] spec=qwen35-mtp(k=%d) draft=%s\n",
                     qwen35_mtp_k, draft_path.empty() ? "embedded-nextn" : draft_path.c_str());
    } else if (detected_arch == "nemochonk" && nemochonk_mtp_k > 0) {
        unset_env_var("B70_GEMMA4_MTP_DRAFT");
        unset_env_var("B70_GEMMA4_MTP_K");
        if (!set_handoff_env("B70_NEMOCHONK_MTP_DRAFT", draft_path.c_str()) ||
            !set_handoff_env("B70_NEMOCHONK_MTP_K", std::to_string(nemochonk_mtp_k).c_str()))
            return 2;
        std::fprintf(stderr, "[b70_engine] spec=nemochonk-mtp(k=%d) draft=%s\n", nemochonk_mtp_k, draft_path.c_str());
    } else if (!draft_path.empty()) {
        if (!set_handoff_env("B70_GEMMA4_MTP_DRAFT", draft_path.c_str()) ||
            !set_handoff_env("B70_GEMMA4_MTP_K", std::to_string(gemma_mtp_k).c_str()))
            return 2;
        std::fprintf(stderr, "[b70_engine] spec=gemma4-mtp(k=%d) draft=%s\n", gemma_mtp_k, draft_path.c_str());
    } else {
        unset_env_var("B70_GEMMA4_MTP_DRAFT");
        unset_env_var("B70_GEMMA4_MTP_K");
    }

    try {
        struct LfmDsparkGuard {
            ~LfmDsparkGuard() {
                unset_env_var("B70_LFM3_DSPARK_DRAFT");
                unset_env_var("B70_LFM3_DSPARK_K");
            }
        } lfm_dspark_guard;
        auto tok = load_tokenizer();
        // The factory consumes the path before loading weights. Also clear it on failures before dispatch.
        // Every platform (Issue #417): Windows used to skip this block and silently dropped --vision.
        static constexpr const char* kVisionKeys[] = {"B70_GEMMA4_VISION_PATH", "B70_QWEN4_VISION_PATH",
                                                      "B70_LFM_VISION_PATH", "B70_QWEN35_VISION_PATH",
                                                      "B70_MUSE_VISION_PATH"};
        struct VisionPath {
            const char* key;
            ~VisionPath() { if (key) unset_env_var(key); }
        } handoff{vision_path.empty() ? nullptr : (detected_arch == "gemma4"     ? "B70_GEMMA4_VISION_PATH"
                                                   : detected_arch == "qwen4exp" ? "B70_QWEN4_VISION_PATH"
                                                   : detected_arch == "muse-glimmer" ? "B70_MUSE_VISION_PATH"
                                                   : (detected_arch == "lfm3" || detected_arch == "lfm2" ||
                                                      detected_arch == "lfm2moe") ? "B70_LFM_VISION_PATH"
                                                                                 : "B70_QWEN35_VISION_PATH")};
        // No stale handoff may reach a factory: clear every key except the one set for this launch.
        for (const char* key : kVisionKeys)
            if (!handoff.key || std::strcmp(key, handoff.key) != 0) unset_env_var(key);
        if (handoff.key && !set_env_var(handoff.key, vision_path.c_str()))
            throw std::runtime_error("failed to pass --vision path to model factory");
        // Wave-28Y: forward initial --mode to DeepSeek41Graph before experts load onto cards.
        struct EnvClearGuard {
            const char* key;
            ~EnvClearGuard() { if (key) unset_env_var(key); }
        } dsv41_mode_guard{"B70_DSV41_INITIAL_MODE"}, audio_path_guard{"B70_QWEN35_AUDIO_PATH"},
          tts_path_guard{"B70_QWEN35_TTS_PATH"}, token2wav_dir_guard{"B70_QWEN35_TOKEN2WAV_DIR"},
          lora_guard{b70::lora::kSpecsEnv};
        unset_env_var("B70_QWEN35_AUDIO_PATH");
        if (!audio_path.empty() && !set_env_var("B70_QWEN35_AUDIO_PATH", audio_path.c_str()))
            throw std::runtime_error("failed to pass --audio path to model factory");
        unset_env_var("B70_QWEN35_TTS_PATH");
        if (!tts_path.empty() && !set_env_var("B70_QWEN35_TTS_PATH", tts_path.c_str()))
            throw std::runtime_error("failed to pass --tts path to model factory");
        unset_env_var("B70_QWEN35_TOKEN2WAV_DIR");
        if (!token2wav_dir.empty() && !set_env_var("B70_QWEN35_TOKEN2WAV_DIR", token2wav_dir.c_str()))
            throw std::runtime_error("failed to pass --token2wav path to model factory");
        unset_env_var(b70::lora::kSpecsEnv);
        if (!lora_handoff.empty() && !set_env_var(b70::lora::kSpecsEnv, lora_handoff.c_str()))
            throw std::runtime_error("failed to pass --lora to model factory");
        unset_env_var("B70_DSV41_INITIAL_MODE");
        if (detected_arch == "deepseek41" && !set_env_var("B70_DSV41_INITIAL_MODE", b70::quality_mode_name(quality)))
            throw std::runtime_error("failed to pass --mode to DeepSeek41Graph factory");
        b70::set_dsv41_kv_fp4(fp4_kv && detected_arch == "deepseek41");
        if (!ple_path.empty()) b70::ple_compat_check(model_path, ple_path);
        b70::UniversalEngine eng(model_path, cards, max_ctx, q8_kv, slots, ple_path, mtp_draft, mtp_adaptive,
                                 dflash_dir, dflash_dir.empty() ? -1 : spec_k,
                                 quality, speed_topk_cfg, speed_delta_cfg, decode_wire, mtp_weights, serve,
                                 serve && !prefix_cache_dir.empty() && !(lookup_explicit && lookup_k > 0));
        // The graph clears the handoff once the adapters are in place. An older dynamic pack never reads it: refuse to run
        // the base model as if it were adapted.
        if (!check_capped_vram_min_kv_for_engine(eng)) {
            std::fprintf(stderr, "[b70_engine] FATAL: load-time B70_VRAM_CAP_MIB minimum-KV guard failed; refusing @@READY.\n");
            b70::set_dsv41_kv_fp4(false);
            return 1;
        }
        if (!lora_handoff.empty() && std::getenv(b70::lora::kSpecsEnv) != nullptr) {
            unset_env_var(b70::lora::kSpecsEnv);
            throw std::runtime_error("loaded model pack did not consume --lora (incompatible dynamic pack)");
        }
        if (const std::string err = b70::verify_loaded_pci_bdfs(pci_cards_given, resolved_pci_bdfs, eng.pci_bdfs);
            !err.empty()) {
            throw std::runtime_error(err);
        }
        if (eng.cfg.arch == "deepseek41" && eng.mode != quality)
            throw std::runtime_error("deepseek41 graph did not activate the requested quality mode");
        if (lookup_explicit && !eng.set_runtime_option("prompt_lookup", lookup_k) && lookup_k > 0) {
            std::fprintf(stderr, "ERROR: --lookup is unsupported for architecture '%s'\n", eng.cfg.arch.c_str());
            return 2;
        }
        if (std::string_view(eng.spec_kind()) == "lookup")
            std::fprintf(stderr, "[b70_engine] PromptLookup enabled: k=%d\n", eng.mtp_draft_count());
        return run_loaded(eng, tok.get());
    } catch (const std::invalid_argument& e) {
        b70::set_dsv41_kv_fp4(false);
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        b70::set_dsv41_kv_fp4(false);
        std::fprintf(stderr, "[b70_engine] FATAL: %s\n", e.what());
        return 1;
    }
}
