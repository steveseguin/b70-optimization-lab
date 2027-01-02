// models/inkling2_tu.cpp — Inkling-2-Mini model-family translation unit (Wave-8Z 4-TU split).
// The native clean-room Inkling graphs (Inkling2Graph: 1x/TP2/TP4 + DFlash-2, --vision, prefix cache files and
// snapshots; Inkling2WideGraph: 1..32 sequences on one card) behind NativeInklingEngine (declared in
// model_factories.hpp). Moved verbatim out of tools/b70_engine.cpp so the CLI TU never includes inkling2_*.hpp.

#include "model_factories.hpp"
#include "inkling2_graph.hpp"
#include "inkling2_wide.hpp"
#include "inkling2_wide_cache_api.hpp"
#include "../../tools/b70_cli_args.hpp"
#include "kernel_plan_config.hpp"
#include "platform.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace b70 {

bool inkling2_supports_wide_prefix_cache(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const Inkling2WideGraph*>(g);
    return graph && graph->supports_wide_prefix_cache();
}

bool inkling2_restore_wide_slot_prefix(ModelGraphBase* g, int slot, const int32_t* tokens, int n,
                                       int lcp_hint, int& out_restored, int& out_lcp_target) {
    auto* graph = dynamic_cast<Inkling2WideGraph*>(g);
    return graph && graph->restore_wide_slot_prefix(slot, tokens, n, lcp_hint, out_restored, out_lcp_target);
}

const char* inkling2_kv_name(const ModelGraphBase* g, bool q8_kv) noexcept {
    if (const auto* w = dynamic_cast<const Inkling2WideGraph*>(g)) return w->kv_fmt();
    return q8_kv ? "q8_0" : "f16";
}

namespace {
// ---- Native Inkling-2-Mini (Wave-8V) -----------------------------------------------------------------------------
// Directory of this executable ("" if unknown).
std::string self_exe_dir() {
    const std::string p = b70::executable_path();
    const auto slash = p.find_last_of("/\\");
    return slash != std::string::npos ? p.substr(0, slash) : std::string();
}

bool readable_file(const std::string& p) {
    std::ifstream f(p);
    return static_cast<bool>(f);
}

// The DFlash-2 draft head's token list (Win #62's 47,912-token dsp-vocab-freq.txt). INK_DF2_VOCAB (or the legacy
// INK_DSP_VOCAB=<file>) wins; INK_DSP_VOCAB=0 asks for the whole vocabulary; otherwise the first dsp-vocab-freq.txt
// beside the drafter GGUF, beside this binary, in this source tree's arcane/share, or in the archived Inkling-2 lane's
// inkling2/data. "" = the whole vocabulary.
// The list only steers which tokens get drafted; the target model checks every draft, so the output is the same.
std::string find_inkling_draft_vocab(const std::string& draft_path, std::string& origin) {
    if (const char* v = std::getenv("INK_DF2_VOCAB"); v && *v) { origin = "INK_DF2_VOCAB"; return v; }
    if (const char* v = std::getenv("INK_DSP_VOCAB"); v && *v) {
        if (std::strcmp(v, "0") == 0) { origin = "INK_DSP_VOCAB=0"; return ""; }
        if (std::strcmp(v, "1") != 0) { origin = "INK_DSP_VOCAB"; return v; }
    }
    std::vector<std::string> dirs;
    const auto slash = draft_path.find_last_of('/');
    dirs.push_back(slash == std::string::npos ? std::string(".") : draft_path.substr(0, slash));
    if (const std::string exe = self_exe_dir(); !exe.empty()) {
        dirs.push_back(exe);
        dirs.push_back(exe + "/../share");
    }
    {
        // <arcane_root>/src/models/inkling2_tu.cpp: <arcane_root>/share first, then the archived Inkling-2 lane's data
        // (reached through experiments/own-xpu-runtime/inkling2 when built via the legacy b70-engine symlink path).
        const std::string src(__FILE__);
        const auto at = src.rfind("/src/models/");
        if (at != std::string::npos) {
            const std::string root = src.substr(0, at);
            dirs.push_back(root + "/share");
            dirs.push_back(root + "/../archive/own-xpu-runtime-legacy/inkling2/data");
            dirs.push_back(root + "/../inkling2/data");
        }
    }
    for (const auto& d : dirs) {
        const std::string p = d + "/dsp-vocab-freq.txt";
        if (readable_file(p)) { origin = "found"; return p; }
    }
    origin = "dsp-vocab-freq.txt not found";
    return "";
}

Inkling2Graph* ink(const std::unique_ptr<ModelGraphBase>& graph) { return dynamic_cast<Inkling2Graph*>(graph.get()); }

// #187 (B70_INK_SKIP_DECODE_TAP_RING, default 1): NativeInklingEngine disables drafter-context ring writes at
// construction time so decode steps skip the ring (their taps still reach the drafter via inject). Only prefix states
// read that ring, and they are prompt states: prefill() and feed() re-enable keep_tap_ring for their scope (and restore
// the previous value on return or throw).
class PrefillTapRingGuard {
public:
    explicit PrefillTapRingGuard(Inkling2Graph* graph) : g_(graph) {
        if (!g_) return;
        prev_ = g_->keeps_tap_ring();
        g_->set_keep_tap_ring(true);
    }
    ~PrefillTapRingGuard() {
        if (g_) g_->set_keep_tap_ring(prev_);
    }
    PrefillTapRingGuard(const PrefillTapRingGuard&) = delete;
    PrefillTapRingGuard& operator=(const PrefillTapRingGuard&) = delete;

private:
    Inkling2Graph* g_ = nullptr;
    bool prev_ = true;
};

} // namespace

struct NativeInklingEngine::Impl {
    std::string cache_load_path, cache_save_path;
    ink_state::State held;   // serving: the --cache-load file, consulted for every fresh prompt
    ink_state::Snapshot<Inkling2Graph> snap;
    bool snapshots = false;   // serving: keep the state after each prompt (INK_SNAP=0: off)
    ink_state::SameSlot same_slot;   // #819 (INK_SAME_SLOT=1): instead of snap where that exceeds INK_SNAP_MAX_MB

    // The body of NativeInklingEngine::try_prefill_keep_prefix (KP, before any reset). True: toks were read on the live
    // KV planes, going back to the kept same-slot prefix and evaluating only what follows it; next_tok, cur_pos and
    // last_prefill are as after prefill(). False: nothing changed, and the caller resets and calls prefill(). An error
    // after the restore began leaves the graph unusable until reset(), as a failed prefill() does.
    static bool try_prefill_keep_prefix(NativeInklingEngine& e, const std::vector<int32_t>& toks, int32_t& next_tok);
};

NativeInklingEngine::NativeInklingEngine(const std::string& path, const std::vector<int>& card_list, int ctx_limit,
                                         int slots, bool wide, const std::string& draft_path, int spec_k,
                                         QualityMode requested, const std::string& vision_path,
                                         const std::string& cache_load, const std::string& cache_save,
                                         bool serve_mode)
    : cards(card_list), impl(std::make_unique<Impl>()) {
    const auto t0 = std::chrono::steady_clock::now();
    {
        GGUFFile gguf(path);   // metadata; the graph maps the file itself
        cfg = gguf.cfg;
        // Rows past the unpadded vocabulary are head padding, never tokens.
        if (auto it = gguf.meta_i.find("inkling2.vocab_size_unpadded"); it != gguf.meta_i.end())
            cfg.vocab_size = static_cast<int>(it->second);
        // The context length is under "inkling2_loop." (matching Inkling2Graph) or "inkling2.".
        // The generic reader looks under the architecture's own prefix only; fall back if missing or <= 0.
        auto it = gguf.meta_i.find("inkling2_loop.context_length");
        if (it == gguf.meta_i.end() || it->second <= 0) it = gguf.meta_i.find("inkling2.context_length");
        if (it != gguf.meta_i.end() && it->second > 0)
            cfg.max_ctx_train = static_cast<int>(std::min<int64_t>(it->second, std::numeric_limits<int>::max()));
    }
    max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
    const auto gpus = enumerate_intel_gpus();
    std::vector<sycl::device> devices;
    for (int c : cards) {
        if (c < 0 || c >= static_cast<int>(gpus.size()))
            throw std::runtime_error("card " + std::to_string(c) + " is not one of the " +
                                     std::to_string(gpus.size()) + " visible Intel GPUs");
        devices.push_back(gpus[static_cast<size_t>(c)]);
    }
    std::string extra;
    if (wide && (!vision_path.empty() || !cache_load.empty() || !cache_save.empty()))
        throw std::runtime_error("native Inkling-2 wide decoding has no image encoder or on-disk prefix cache; use --slots 1");
    if (wide) {
        if (devices.size() != 1)
            throw std::runtime_error("native Inkling-2 wide decoding runs on one card (got " +
                                     std::to_string(devices.size()) + "); use --cards 0,1 / 0,1,2,3 with --slots 1 for TP");
        if (!draft_path.empty())
            throw std::runtime_error("native Inkling-2 wide decoding has no DFlash-2 drafter; drop --draft or use --slots 1");
        const char* q8_env = std::getenv("B70_INK_WIDE_Q8_KV");
        const bool req_q8_kv = q8_env && std::string_view(q8_env) == "1";
        auto w = std::make_unique<Inkling2WideGraph>(path, devices[0], max_ctx, slots, 512,
                                                     requested != QualityMode::Lossless && req_q8_kv);
        q8_kv = w->q8_kv_active();
        const bool dpas_active = w->nvfp4_dpas_active();
        if (dpas_active || q8_kv) mode = requested;
        graph = std::move(w);
        wide_slots = graph->max_wide_slots();
        extra = " wide";
    } else {
        auto g = std::make_unique<Inkling2Graph>(path, devices, max_ctx);
        partial_sums = g->experts_sharded() && !g->sums_exact();
        const bool dpas_active = g->nvfp4_dpas_active();
        if (partial_sums) {
            if (const std::string err = ink_p2p::sum_mode_error(true, requested == QualityMode::Lossless);
                !err.empty())
                throw std::invalid_argument(err);
        }
        if (partial_sums || dpas_active) mode = requested;
        if (g->tp_world() > 1)
            extra = std::string(" experts=") + (g->experts_sharded() ? "sharded" : "replicated") +
                    (g->experts_sharded() ? (g->sums_exact() ? " sums=exact" : " sums=partial") : "") +
                    " exchange=" + g->exchange_mode();
        if (!draft_path.empty()) {
            std::string origin;
            const std::string vocab = find_inkling_draft_vocab(draft_path, origin);
            g->attach_dflash2(draft_path, vocab, spec_k);
            std::fprintf(stderr, "[b70_engine] Inkling-2 DFlash-2 drafter %s, up to %d drafts, draft vocabulary %s (%s)\n",
                         draft_path.c_str(), g->mtp_draft_count(), vocab.empty() ? "whole" : vocab.c_str(),
                         origin.c_str());
        }
        if (!vision_path.empty()) {
            g->attach_vision(vision_path);
            const char* mm = std::getenv("INK_VISION_MM");
            if (::b70::kernel_plan::vit_xmx_enabled() && (!mm || !*mm || std::strcmp(mm, "xmx") == 0)) mode = requested;
            std::fprintf(stderr, "[b70_engine] Inkling-2 image encoder %s on card %d (%.0f MiB, up to %d rows per picture)\n",
                         vision_path.c_str(), cards[0], double(g->vision_vram_bytes()) / double(1u << 20),
                         g->max_picture_rows());
        }
        ::b70::set_vit_fast_fp16(mode != QualityMode::Lossless);
        if (!vision_path.empty() && mode == QualityMode::Lossless && ::b70::vit_fast_fp16_enabled())
            std::fprintf(stderr, "[b70_engine] WARN: B70_VIT_FAST_FP16 forces the 1-pass ViT GEMM under --mode "
                                 "lossless; picture rows are not bit-exact\n");
        impl->cache_save_path = cache_save;
        impl->snapshots = serve_mode && impl->snap.on;
        impl->same_slot.mode = static_cast<int>(mode);
        if (impl->same_slot.on && (!impl->snapshots || g->tp_world() > 1)) {
            impl->same_slot.on = false;
            std::fprintf(stderr, "[b70_engine] INK_SAME_SLOT ignored: it needs --serve on one card with INK_SNAP on\n");
        }
        // A saved or snapshotted state carries the drafter's context (its taps), kept from position 0. (A restore
        // injects a file's taps whether or not this ring is kept.)
        if (g->supports_mtp() && (impl->snapshots || !cache_save.empty())) g->keep_draft_context();
        if (env_flag("B70_INK_SKIP_DECODE_TAP_RING", true)) g->set_keep_tap_ring(false);
        if (!cache_load.empty()) {
            if (serve_mode) {   // held apart from the snapshots (INK_SNAP=0 too): a request that starts with it continues from it
                const auto t = std::chrono::steady_clock::now();
                impl->held = ink_state::load_file(cache_load, g->state_geometry(), uint64_t(max_ctx));
                // The explicit file is retained independently of automatic snapshot admission.
                const size_t held_bytes = impl->held.bytes();
                const size_t auto_cap = size_t(std::max(1, env_int("INK_SNAP_MAX_MB", 1024))) << 20;
                const size_t auto_remaining = impl->snapshots && held_bytes < auto_cap ? auto_cap - held_bytes : 0;
                std::fprintf(stderr, "[b70_engine] cache: %zu positions held from %s (%.1f MiB; %.3f s)"
                             " held_bytes=%zu auto_enabled=%d auto_limit_bytes=%zu auto_remaining_bytes=%zu\n",
                             impl->held.tokens.size(), cache_load.c_str(), double(held_bytes) / double(1u << 20),
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(),
                             held_bytes, int(impl->snapshots), auto_cap, auto_remaining);
            } else {
                impl->cache_load_path = cache_load;
            }
        }
        graph = std::move(g);
    }
    if (graph->slot_ctx_limit() > 0) max_ctx = graph->slot_ctx_limit();
    for (const auto& d : devices) pci_bdfs.push_back(l0_device_pci_bdf(d));
    std::string per_card;
    if (auto* g = dynamic_cast<Inkling2Graph*>(graph.get()); g && g->tp_world() > 1) {
        char b[64];
        for (int r = 0; r < g->tp_world(); ++r) {
            std::snprintf(b, sizeof(b), "%s%.2f", r ? "/" : " per card ", double(g->rank_vram_bytes(r)) / double(1u << 30));
            per_card += b;
        }
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[b70_engine] Loaded %s (arch=%s, native Inkling2%sGraph%s) on card(s) %s (TP=%zu) | ctx=%d slots=%d "
                 "kv=%s %s spec=%s | VRAM=%.2f GiB%s | %.2fs\n",
                 cfg.name.c_str(), cfg.arch.c_str(), wide ? "Wide" : "", extra.c_str(),
                 format_card_load_tag(cards, pci_bdfs).c_str(), cards.size(),
                 max_ctx, wide_slots, inkling2_kv_name(graph.get(), q8_kv), quality_desc(" ").c_str(), graph->spec_kind(),
                 double(graph->total_vram_bytes()) / double(1u << 30), per_card.c_str(), load_s);
}

NativeInklingEngine::~NativeInklingEngine() = default;

#ifndef ARCANE_DYNAMIC_PACKS
std::vector<std::string> engine_card_bdfs(const std::vector<int>& cards) noexcept {
    try {
        if (cards.empty()) return enumerate_intel_gpu_pci_bdfs();
        const auto gpus = enumerate_intel_gpus();
        std::vector<std::string> bdfs;
        for (const int c : cards) {
            bdfs.push_back(c >= 0 && size_t(c) < gpus.size() ? l0_device_pci_bdf(gpus[c]) : std::string{});
        }
        return bdfs;
    } catch (...) { return {}; }
}
#endif

bool NativeInklingEngine::host_cache_active() const {
    return !graph->logits_selection_active() && (impl->snapshots || impl->held.held());
}

void NativeInklingEngine::finish_request() {
    if (auto* g = dynamic_cast<Inkling2Graph*>(graph.get())) g->finish_request_stats(stderr);
}

bool NativeInklingEngine::is_picture(int32_t id) const {
    return graph && graph->is_picture(id);
}

void NativeInklingEngine::add_picture(int key, int w, int h, const std::string& path, std::string& reply) {
    // The wide graph (no encoder) and a one-sequence graph without --vision keep the bad-request answer.
    if (!graph->supports_vision()) throw std::invalid_argument("no image encoder (start with --vision <mmproj.gguf>)");
    graph->add_picture(key, w, h, path, reply);
}

int NativeInklingEngine::image_test(const std::string& spec) {
    auto* g = ink(graph);
    if (!g || !g->has_vision()) throw std::invalid_argument("INK_IMAGE_TEST needs --vision <mmproj.gguf>");
    const size_t c1 = spec.find(':');
    const size_t c2 = c1 == std::string::npos ? std::string::npos : spec.find(':', c1 + 1);
    const size_t c3 = c2 == std::string::npos ? std::string::npos : spec.find(':', c2 + 1);
    int w = 0, h = 0;
    if (c3 == std::string::npos || c1 == 0 || c3 + 1 >= spec.size() ||
        !cli::parse_int(spec.substr(c1 + 1, c2 - c1 - 1), w) ||
        !cli::parse_int(spec.substr(c2 + 1, c3 - c2 - 1), h))
        throw std::invalid_argument("INK_IMAGE_TEST=<rgb file>:<width>:<height>:<out file>");
    const auto geo = ink_vision::check_image_geometry(w, h, g->max_picture_rows());
    const auto rgb = ink_vision::read_rgb_file(spec.substr(0, c1), geo.rgb_bytes);
    PageAlignedBuffer<float> rows;
    const int count = g->encode_picture(rgb.data(), rgb.size(), w, h, rows);
    std::ofstream o(spec.substr(c3 + 1), std::ios::binary);
    o.write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.count * sizeof(float)));
    if (!o) throw std::runtime_error("INK_IMAGE_TEST: cannot write " + spec.substr(c3 + 1));
    std::fprintf(stderr, "[b70_engine] vision: %d x %d -> %d rows in %.3f s\n", w, h, count, g->last_picture_seconds());
    return 0;
}

int32_t NativeInklingEngine::prefill(const std::vector<int32_t>& toks) {
    last_prefill = {};
    if (toks.empty()) return -1;
    auto* g = ink(graph);
    const PrefillTapRingGuard ring(g);
    const bool fresh = g && g->current_pos() == 0;
    if (fresh) ink_state::drop_same_slot(*impl);   // the reset released the planes it was bound to
    using clock = std::chrono::steady_clock;
    const auto ms_since = [](clock::time_point t) {
        return std::chrono::duration<double, std::milli>(clock::now() - t).count();
    };
    size_t done = 0;
    int32_t next_tok = -1;
    // The whole prompt (restored prefix and evaluated suffix) must fit the context.
    if (fresh && toks.size() > static_cast<size_t>(max_ctx))
        throw std::invalid_argument("prompt of " + std::to_string(toks.size()) + " tokens does not fit the context (" +
                                    std::to_string(max_ctx) + ")");
    // Inkling snapshots include the greedy prediction and its logits. Keep them
    // intact and evaluate the whole prompt for sampled or constrained requests.
    const auto needs_selection = [](const auto& model) {
        if constexpr (requires { model.logits_selection_active(); }) return model.logits_selection_active();
        else return model.sampling_active();  // Sampling-only host cache harnesses.
    };
    const bool use_prefix_state = fresh && !needs_selection(*g);
    if (use_prefix_state) {
        if (!impl->cache_load_path.empty()) {   // one-shot runs: the first prompt starts from the file
            const std::string path = std::exchange(impl->cache_load_path, std::string());
            const auto t = clock::now();
            const auto st = ink_state::load_file_checked_prefix(
                path, g->state_geometry(), uint64_t(max_ctx), [&](const ink_state::State& prefix) {
                    if (!g->state_matches(prefix, toks))
                        throw std::invalid_argument("cache file " + path + ": the prompt does not start with its " +
                                                    std::to_string(prefix.tokens.size()) + " tokens (or their picture rows differ)");
                });
            next_tok = g->restore_state(st);
            done = st.tokens.size();
            last_prefill.restore_ms = ms_since(t);
            std::fprintf(stderr, "[b70_engine] cache: %zu of %zu prompt positions loaded from %s in %.3f s\n", done,
                         toks.size(), path.c_str(), last_prefill.restore_ms / 1e3);
        } else {
            // Serving: the longer of the held cache file and the snapshot that this prompt continues.
            const ink_state::State* from = nullptr;
            if (impl->held.held() && g->state_matches(impl->held, toks)) from = &impl->held;
            if (impl->snapshots && impl->snap.fits(*g, toks) && (!from || impl->snap.st.tokens.size() > from->tokens.size())) from = &impl->snap.st;
            if (from) {
                const auto t = clock::now();
                next_tok = g->restore_state(*from);
                done = from->tokens.size();
                last_prefill.restore_ms = ms_since(t);
                std::fprintf(stderr, "[b70_engine] %s: %zu of %zu prompt positions restored in %.3f s\n",
                             from == &impl->held ? "cache" : "snapshot", done, toks.size(), last_prefill.restore_ms / 1e3);
            }
        }
    }
    last_prefill.restored = done;
    last_prefill.evaluated = toks.size() - done;
    if (done < toks.size()) next_tok = feed(toks, done);
    cur_pos = graph->current_pos();
    std::optional<ink_state::State> saved;
    if (use_prefix_state && !impl->cache_save_path.empty()) {
        const auto t = clock::now();
        saved.emplace(g->capture_state(toks));
        const size_t bytes = ink_state::save_file(*saved, impl->cache_save_path);
        const double save_ms = ms_since(t);
        last_prefill.keep_ms += save_ms;
        std::fprintf(stderr, "[b70_engine] cache: %zu positions saved to %s (%.1f MiB, %.3f s)\n", toks.size(),
                     impl->cache_save_path.c_str(), double(bytes) / double(1u << 20), save_ms / 1e3);
        impl->cache_save_path.clear();   // after the first prompt only
    }
    // Serving: the state after a prompt read from position 0, for a later request that starts with it. Prompts of
    // at least INK_SNAP_MIN (16) tokens.
    // The file save above captured the exact same committed prompt state.
    if (use_prefix_state && impl->snapshots && done < toks.size() && toks.size() >= size_t(std::max(1, env_int("INK_SNAP_MIN", 16))))
        ink_state::keep_prompt_state(*impl, *g, toks, saved ? &*saved : nullptr, last_prefill.keep_ms);
    return next_tok;
}

int32_t NativeInklingEngine::feed(const std::vector<int32_t>& toks, size_t from) {
    const PrefillTapRingGuard ring(ink(graph));
    const int g_max = graph->max_prefill_chunk();
    const int max_chunk = std::max(1, std::min(g_max, env_int("B70_PREFILL_CHUNK", g_max)));
    struct FutureGuard {
        ModelGraphBase* g;
        ~FutureGuard() { g->set_prefill_future_tokens(0); }
    } guard{graph.get()};
    int32_t next_tok = -1;
    for (size_t off = from; off < toks.size();) {
        const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), toks.size() - off));
        const size_t rem = toks.size() - off - static_cast<size_t>(chunk);
        graph->set_prefill_future_tokens(static_cast<int>(std::min<size_t>(rem, std::numeric_limits<int>::max())));
        next_tok = forward_chunk(toks.data() + off, chunk, off + static_cast<size_t>(chunk) == toks.size());
        off += static_cast<size_t>(chunk);
    }
    return next_tok;
}

bool NativeInklingEngine::Impl::try_prefill_keep_prefix(NativeInklingEngine& e, const std::vector<int32_t>& toks,
                                                        int32_t& next_tok) {
    auto* g = ink(e.graph);
    auto& k = *e.impl;
    if (!g || toks.empty() || toks.size() > static_cast<size_t>(e.max_ctx) || e.cur_pos != g->current_pos()) return false;
    if (const auto miss = ink_state::same_slot_probe(k, *g, toks); miss != ink_state::SameSlotMiss::none) {
        if (k.same_slot.st.held())
            std::fprintf(stderr, "[b70_engine] same-slot: not used (%s)\n", ink_state::same_slot_miss_name(miss));
        return false;
    }
    e.last_prefill = {};
    const auto t = std::chrono::steady_clock::now();
    const size_t done = k.same_slot.st.prefix_len;
    int32_t next = g->restore_same_slot_on_live_kv(k.same_slot.st, toks, k.same_slot.mode);
    e.graph->sampling_history.clear();   // as reset() does
    e.cur_pos = g->current_pos();
    e.last_prefill.restored = done;
    e.last_prefill.restore_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    ++k.same_slot.hits;
    std::fprintf(stderr, "[b70_engine] same-slot: %zu of %zu prompt positions reused in place, restored in %.3f s\n",
                 done, toks.size(), e.last_prefill.restore_ms / 1e3);
    if (done < toks.size()) {
        next = e.feed(toks, done);
        e.cur_pos = g->current_pos();
        e.last_prefill.evaluated = e.cur_pos >= static_cast<int>(done) ? static_cast<size_t>(e.cur_pos) - done : 0;
        if (!g->last_prefill_cancelled() && static_cast<size_t>(e.cur_pos) == toks.size() &&
            toks.size() >= static_cast<size_t>(std::max(1, env_int("INK_SNAP_MIN", 16))))
            ink_state::keep_prompt_state(k, *g, toks, nullptr, e.last_prefill.keep_ms);
    }
    next_tok = next;
    return true;
}

bool NativeInklingEngine::try_prefill_keep_prefix(const std::vector<int32_t>& toks, int32_t& out_next_tok) {
    return Impl::try_prefill_keep_prefix(*this, toks, out_next_tok);
}

std::string NativeInklingEngine::wide_request_error(const std::vector<int32_t>& tokens,
                                                    const std::vector<int32_t>& slots,
                                                    const std::vector<int32_t>& pos_arr) const {
    if (slots.size() != tokens.size() || pos_arr.size() != tokens.size() || tokens.empty() ||
        tokens.size() > static_cast<size_t>(std::max(1, wide_slots)))
        return "batch size must be 1.." + std::to_string(std::max(1, wide_slots));
    auto* w = dynamic_cast<Inkling2WideGraph*>(graph.get());
    if (!w) return "this engine runs one sequence (no wide graph)";
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int s = slots[i];
        if (s < 0 || s >= w->num_slots()) return "slot " + std::to_string(s) + " is out of range";
        for (size_t j = 0; j < i; ++j)
            if (slots[j] == s) return "slot " + std::to_string(s) + " is listed twice";
        if (tokens[i] < 0 || tokens[i] >= cfg.vocab_size)
            return "token " + std::to_string(tokens[i]) + " is outside the vocabulary";
        if (pos_arr[i] != 0 && pos_arr[i] != w->seq_pos(s))
            return "slot " + std::to_string(s) + " is at position " + std::to_string(w->seq_pos(s)) + ", not " +
                   std::to_string(pos_arr[i]);
        if (pos_arr[i] >= max_ctx) return "position " + std::to_string(pos_arr[i]) + " is outside the context";
    }
    return {};
}

void NativeInklingEngine::decode_wide(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                                      const std::vector<int32_t>& pos_arr, std::vector<int32_t>& out_next) {
    if (const std::string err = wide_request_error(tokens, slots, pos_arr); !err.empty())
        throw std::invalid_argument("decode_wide: " + err);
    auto* w = dynamic_cast<Inkling2WideGraph*>(graph.get());
    for (size_t i = 0; i < tokens.size(); ++i)
        if (pos_arr[i] == 0 && w->seq_pos(slots[i]) != 0) w->reset_seq(slots[i]);
    out_next.resize(tokens.size());
    graph->forward_wide_batch(tokens.data(), slots.data(), pos_arr.data(), static_cast<int>(tokens.size()),
                              out_next.data());
}

void NativeInklingEngine::decode_wide_masked(const std::vector<int32_t>& tokens, const std::vector<int32_t>& slots,
                                             const std::vector<int32_t>& pos_arr,
                                             const std::vector<uint8_t>& needs_logits, std::vector<int32_t>& out_next) {
    if (needs_logits.size() != tokens.size())
        throw std::invalid_argument("decode_wide_masked: " + std::to_string(needs_logits.size()) + " mask rows for " +
                                    std::to_string(tokens.size()) + " tokens");
    if (const std::string err = wide_request_error(tokens, slots, pos_arr); !err.empty())
        throw std::invalid_argument("decode_wide_masked: " + err);
    auto* w = dynamic_cast<Inkling2WideGraph*>(graph.get());
    // Slot reuse: position 0 on a slot holding a sequence starts a new one there (as decode_wide).
    for (size_t i = 0; i < tokens.size(); ++i)
        if (pos_arr[i] == 0 && w->seq_pos(slots[i]) != 0) w->reset_seq(slots[i]);
    out_next.resize(tokens.size());
    w->forward_wide_batch_masked(tokens.data(), slots.data(), pos_arr.data(), static_cast<int>(tokens.size()),
                                 needs_logits.data(), out_next.data());
}

} // namespace b70

#if defined(ARCANE_DYNAMIC_PACKS) && defined(ARCANE_BUILD_PACK)
#include "xe2_xebit4.hpp"
#include "pack_adapter.hpp"

namespace {
using Ink = b70::NativeInklingEngine;
using Rows = std::vector<int32_t>;

static const arcane::InkOps kInkOps = {
    .create = [](const std::string& path, const std::vector<int>& cards, int ctx, int slots, bool wide,
                 const std::string& draft, int spec, b70::QualityMode mode, const std::string& vision,
                 const std::string& load, const std::string& save, bool serve) {
        return new Ink(path, cards, ctx, slots, wide, draft, spec, mode, vision, load, save, serve);
    },
    .destroy = [](Ink* e) noexcept { delete e; },
    .host_cache_active = [](const Ink& e) { return e.host_cache_active(); },
    .finish_request = [](Ink& e) { e.finish_request(); },
    .is_picture = [](const Ink& e, int32_t id) { return e.is_picture(id); },
    .add_picture = [](Ink& e, int key, int w, int h, const std::string& path, std::string& reply) {
        e.add_picture(key, w, h, path, reply);
    },
    .image_test = [](Ink& e, const std::string& spec) { return e.image_test(spec); },
    .prefill = [](Ink& e, const Rows& tokens) { return e.prefill(tokens); },
    .feed = [](Ink& e, const Rows& tokens, size_t from) { return e.feed(tokens, from); },
    .wide_request_error = [](const Ink& e, const Rows& tokens, const Rows& slots, const Rows& pos) {
        return e.wide_request_error(tokens, slots, pos);
    },
    .decode_wide = [](Ink& e, const Rows& tokens, const Rows& slots, const Rows& pos, Rows& out) {
        e.decode_wide(tokens, slots, pos, out);
    },
    .decode_wide_masked = [](Ink& e, const Rows& tokens, const Rows& slots, const Rows& pos,
                             const std::vector<uint8_t>& needs_logits, Rows& out) {
        e.decode_wide_masked(tokens, slots, pos, needs_logits, out);
    },
};
} // namespace

static const arcane::PackV1 kPack = with_common_hooks({
    .family = arcane::Family::inkling2,
    .inkling2_supports_wide_prefix_cache = b70::inkling2_supports_wide_prefix_cache,
    .inkling2_restore_wide_slot_prefix = b70::inkling2_restore_wide_slot_prefix,
    .ink = &kInkOps,
});

extern "C" ARCANE_EXPORT const arcane::PackV1* arcane_get_pack_v1(uint32_t requested_abi) noexcept {
    return requested_abi == ARCANE_PACK_ABI_VERSION ? &kPack : nullptr;
}
#endif
