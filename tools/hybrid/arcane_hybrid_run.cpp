// Hybrid Phase 3A CLI runner: real GGUF weights -> IKRW stage manifests ->
// asymmetric pipeline-parallel execution (Stage 0 -> DoubleBufferedBoundaryRing -> Stage 1),
// host GPT-2 BPE tokenizer + embedding + final RMSNorm + parallel lm_head argmax,
// optional fresh single-stage reference verification, RTLD_NOLOAD unload check, JSON receipt.

#include "arcane_gguf_hybrid_loader.hpp"
#include "arcane_hybrid_runtime.hpp"
#include "arcane_pp_planner.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using arcane::hybrid::DoubleBufferedBoundaryRing;
using arcane::hybrid::GgufHybridLoader;
using arcane::hybrid::ModelProfile;
using arcane::hybrid::PlanResult;
using arcane::hybrid::PlannerConfig;
using arcane::hybrid::PluginRegistry;
using arcane::hybrid::plan_asymmetric_pp;

constexpr uint64_t kTimeoutNs = 120ULL * 1000ULL * 1000ULL * 1000ULL;  // 120 s (covers first OpenCL JIT)
constexpr uint64_t kDrainTimeoutNs = 5ULL * 1000ULL * 1000ULL * 1000ULL;  // 5 s post-failure stream drain
constexpr uint32_t kModelFamilyIKC = 0x494B43u;                          // "IKC"

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2u == 1u) return v[n / 2u];
    return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

const char* status_str(ArcStatus st) {
    switch (st) {
        case ARC_OK: return "ARC_OK";
        case ARC_UNSUPPORTED: return "ARC_UNSUPPORTED";
        case ARC_INVALID: return "ARC_INVALID";
        case ARC_OOM: return "ARC_OOM";
        case ARC_DRIVER: return "ARC_DRIVER";
        case ARC_KERNEL: return "ARC_KERNEL";
        case ARC_IO: return "ARC_IO";
        case ARC_TIMEOUT: return "ARC_TIMEOUT";
        default: return "ARC_UNKNOWN";
    }
}

std::string backend_msg(const ArcBackendV1* vt) {
    const char* m = (vt && vt->last_error) ? vt->last_error() : nullptr;
    return (m && m[0]) ? std::string(m) : std::string("no plugin message");
}

void check_st(ArcStatus st, const ArcBackendV1* vt, const std::string& what) {
    if (st != ARC_OK)
        throw std::runtime_error(what + " failed (" + status_str(st) + "): " + backend_msg(vt));
}

std::string json_escape(const std::string& s) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"') { out += "\\\""; ++i; }
        else if (c == '\\') { out += "\\\\"; ++i; }
        else if (c == '\b') { out += "\\b"; ++i; }
        else if (c == '\f') { out += "\\f"; ++i; }
        else if (c == '\n') { out += "\\n"; ++i; }
        else if (c == '\r') { out += "\\r"; ++i; }
        else if (c == '\t') { out += "\\t"; ++i; }
        else if (c >= 0x20u && c < 0x80u) { out.push_back(static_cast<char>(c)); ++i; }
        else if (c >= 0x80u) {
            // Reuse the loader's strict Unicode scalar UTF-8 validator (rejects overlongs,
            // surrogates and > U+10FFFF; returns sentinel >= 0x110000 on invalid byte).
            size_t next_i = i;
            const uint32_t cp = arcane::hybrid::gguf_detail::utf8_next(s, next_i);
            if (cp < 0x110000u && next_i > i) {
                out.append(s, i, next_i - i);
                i = next_i;
            } else {
                out += "\\u00";
                out.push_back(hex[(c >> 4) & 0xF]);
                out.push_back(hex[c & 0xF]);
                ++i;
            }
        } else {
            out += "\\u00";
            out.push_back(hex[(c >> 4) & 0xF]);
            out.push_back(hex[c & 0xF]);
            ++i;
        }
    }
    out.push_back('"');
    return out;
}

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    if (v == 0.0) v = 0.0;
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(10) << v;
    return os.str();
}

std::string jbool(bool b) { return b ? "true" : "false"; }

std::string jid_array(const std::vector<int32_t>& ids) {
    std::string s = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s.push_back(',');
        s += std::to_string(ids[i]);
    }
    s.push_back(']');
    return s;
}

struct Options {
    std::string model;
    std::string plugin0;
    std::string plugin1;
    std::string prompt = "The capital of France is";
    bool chat = false;
    uint32_t max_tokens = 24;
    uint32_t ctx = 128;
    std::string kv = "bf16";
    bool has_split = false;
    uint32_t split_layers = 0;
    bool force_two_stage = false;
    bool ignore_eos = false;
    bool verify_single_stage = false;
    std::string ref_plugin;
    std::string json_out;
    bool help = false;
};

uint32_t parse_u32_arg(const std::string& s, const std::string& flag) {
    if (s.empty()) throw std::runtime_error("empty value for " + flag);
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') throw std::runtime_error("invalid integer for " + flag + ": " + s);
        v = v * 10u + static_cast<uint64_t>(c - '0');
        if (v > UINT32_MAX) throw std::runtime_error("integer overflow for " + flag);
    }
    return static_cast<uint32_t>(v);
}

void print_usage(const char* prog) {
    std::printf("usage: %s --model <m.gguf> --plugin0 <s0.so> [--plugin1 <s1.so>] [options]\n"
                "  --prompt \"<text>\"       default: \"The capital of France is\"\n"
                "  --chat                   wrap prompt in Qwen2.5 ChatML\n"
                "  --max-tokens N           default 24\n"
                "  --ctx N                  KV context tokens, default 128\n"
                "  --kv bf16|fp16           KV storage dtype, default bf16\n"
                "  --split-layers K         Stage 0 [0,K), Stage 1 [K,n_layers)\n"
                "  --force-two-stage        split n_layers/2 if planner packs all on one device\n"
                "  --ignore-eos             generate all --max-tokens without early EOS stop\n"
                "  --verify-single-stage    compare against fresh single-stage [0,n_layers) reference\n"
                "  --ref-plugin <so>        reference plugin (defaults to --plugin1)\n"
                "  --json-out <path.json>   write strict RFC 8259 JSON receipt\n", prog);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
            return std::string(argv[++i]);
        };
        if (a == "--help" || a == "-h") o.help = true;
        else if (a == "--model") o.model = next_val(a);
        else if (a == "--plugin0") o.plugin0 = next_val(a);
        else if (a == "--plugin1") o.plugin1 = next_val(a);
        else if (a == "--prompt") o.prompt = next_val(a);
        else if (a == "--chat") o.chat = true;
        else if (a == "--max-tokens") o.max_tokens = parse_u32_arg(next_val(a), a);
        else if (a == "--ctx") o.ctx = parse_u32_arg(next_val(a), a);
        else if (a == "--kv") o.kv = next_val(a);
        else if (a == "--split-layers") { o.has_split = true; o.split_layers = parse_u32_arg(next_val(a), a); }
        else if (a == "--force-two-stage") o.force_two_stage = true;
        else if (a == "--ignore-eos") o.ignore_eos = true;
        else if (a == "--verify-single-stage") o.verify_single_stage = true;
        else if (a == "--ref-plugin") o.ref_plugin = next_val(a);
        else if (a == "--json-out") o.json_out = next_val(a);
        else throw std::runtime_error("unknown argument: " + a);
    }
    return o;
}

struct StepTimings {
    double stage0_ms = 0.0;
    double boundary_ms = 0.0;
    double stage1_ms = 0.0;
};

struct StageSpec {
    const ArcBackendV1* vt = nullptr;
    uint32_t device_index = 0;
    uint32_t layer_begin = 0, layer_end = 0;
    std::string backend_label;  // e.g. "plugin0" or "plugin1"
    std::shared_ptr<arcane::hybrid::detail::Library> library;
};

class PipelineSession {
public:
    PipelineSession(const GgufHybridLoader& model, std::vector<StageSpec> specs,
                    uint32_t ctx, ArcDType kv_dtype)
        : model_(model), specs_(std::move(specs)), ctx_(ctx), kv_dtype_(kv_dtype) {
        for (const auto& sp : specs_)
            if (sp.library) libraries_.push_back(sp.library);
    }

    ~PipelineSession() { (void)teardown(); }
    PipelineSession(const PipelineSession&) = delete;
    PipelineSession& operator=(const PipelineSession&) = delete;

    bool quarantined() const noexcept { return quarantined_; }

    void open() {
        if (specs_.empty() || specs_.size() > 8u)
            throw std::runtime_error("PipelineSession: unsupported stage count");
        max_rows_ = ctx_;
        act_bytes_ = uint64_t{max_rows_} * model_.hidden() * sizeof(float);
        try {
            stages_.reserve(specs_.size());
            for (const auto& sp : specs_) {
                if (sp.layer_begin >= sp.layer_end)
                    throw std::runtime_error("empty stage layer range");
                // Own the StageRes BEFORE acquiring any handles so partial init unwinds cleanly.
                auto s = std::make_unique<StageRes>();
                s->vt = sp.vt;
                s->device_index = sp.device_index;
                s->layer_begin = sp.layer_begin;
                s->layer_end = sp.layer_end;
                s->backend_label = sp.backend_label;
                stages_.push_back(std::move(s));
                StageRes& st = *stages_.back();

                // Assign handles only after ARC_OK so failed creations never transfer ownership.
                {
                    ArcDevice tmp = 0;
                    check_st(st.vt->open(sp.device_index, &tmp), st.vt, "open");
                    if (!tmp) throw std::runtime_error("open returned null handle");
                    st.dev = tmp;
                }
                {
                    ArcStream tmp = 0;
                    check_st(st.vt->stream_create(st.dev, &tmp), st.vt, "stream_create");
                    if (!tmp) throw std::runtime_error("stream_create returned null handle");
                    st.stream = tmp;
                }
                {
                    ArcEvent tmp = 0;
                    check_st(st.vt->event_create(st.dev, &tmp), st.vt, "event_create(done)");
                    if (!tmp) throw std::runtime_error("event_create(done) returned null handle");
                    st.event = tmp;
                }
                {
                    ArcEvent tmp = 0;
                    check_st(st.vt->event_create(st.dev, &tmp), st.vt, "event_create(dma)");
                    if (!tmp) throw std::runtime_error("event_create(dma) returned null handle");
                    st.dma_event = tmp;
                }

                st.pool_manifest = model_.build_pool_manifest();
                ArcStageDesc& d = st.desc;
                d.struct_size = sizeof(ArcStageDesc);
                d.model_family = kModelFamilyIKC;
                d.layer_begin = sp.layer_begin;
                d.layer_end = sp.layer_end;
                d.hidden = model_.hidden();
                d.max_rows = max_rows_;
                d.kv_heads = model_.n_kv_heads();
                d.head_dim = model_.head_dim();
                d.slots = 1;
                d.kv_dtype = kv_dtype_;
                d.wire_dtype = ARC_DT_FP32;
                d.weight_manifest = &st.pool_manifest;
                d.weight_manifest_bytes = sizeof(IkcRealWeightManifest);
                d.kv_tokens = ctx_;
                d.scratch_bytes = 0;
                {
                    ArcKvPool tmp = 0;
                    check_st(st.vt->kv_pool_create(st.dev, &d, &tmp), st.vt, "kv_pool_create");
                    if (!tmp) throw std::runtime_error("kv_pool_create returned null handle");
                    st.pool = tmp;
                }

                st.open_manifest = model_.build_stage_manifest(sp.layer_begin, sp.layer_end, st.layer_storage);
                d.weight_manifest = &st.open_manifest;
                d.weight_manifest_bytes = sizeof(IkcRealWeightManifest);

                ArcStageOpen so{};
                so.struct_size = sizeof(ArcStageOpen);
                so.ikc_profile = nullptr;
                so.weight_digest = nullptr;
                so.kv_pool = st.pool;
                so.desc = &st.desc;
                {
                    ArcStage tmp = 0;
                    check_st(st.vt->stage_open(st.dev, &so, &tmp), st.vt, "stage_open");
                    if (!tmp) throw std::runtime_error("stage_open returned null handle");
                    st.stage = tmp;
                }
                {
                    ArcBuffer tmp = 0;
                    check_st(st.vt->alloc(st.dev, act_bytes_, 64, &tmp), st.vt, "alloc(act)");
                    if (!tmp) throw std::runtime_error("alloc(act) returned null handle");
                    st.act_buf = tmp;
                }
                {
                    void* tmp = nullptr;
                    check_st(st.vt->host_pin_alloc(st.dev, act_bytes_, &tmp), st.vt, "host_pin_alloc");
                    if (!tmp) throw std::runtime_error("host_pin_alloc returned null pointer");
                    st.host_buf = tmp;
                }
            }

            for (size_t b = 0; b + 1 < stages_.size(); ++b) {
                rings_.push_back(std::make_unique<DoubleBufferedBoundaryRing>());
                DoubleBufferedBoundaryRing& ring = *rings_.back();
                std::string rerr;
                const StageRes& prod = *stages_[b];
                const StageRes& cons = *stages_[b + 1];
                if (!ring.initialize(prod.vt, prod.dev, act_bytes_, false, &rerr, cons.vt, cons.dev))
                    throw std::runtime_error("DoubleBufferedBoundaryRing init failed: " + rerr);
            }
            next_seq_ = 1;
            opened_ = true;
        } catch (...) {
            (void)teardown();
            throw;
        }
    }

    bool teardown() noexcept {
        if (teardown_done_) return teardown_clean_;
        teardown_done_ = true;
        opened_ = false;

        // Failed async submissions/waits must drain streams BEFORE releasing any DMA buffers.
        bool sync_ok = true;
        if (pending_drain_) {
            if (failed_stage_ >= stages_.size()) {
                sync_ok = false;
            } else {
                StageRes& fs = *stages_[failed_stage_];
                if (!fs.stream || !fs.vt ||
                    fs.vt->synchronize(fs.stream, kDrainTimeoutNs) != ARC_OK)
                    sync_ok = false;
            }
            for (size_t i = 0; i < stages_.size(); ++i) {
                if (i == failed_stage_) continue;
                StageRes& st = *stages_[i];
                if (st.stream && st.vt && st.vt->synchronize(st.stream, kDrainTimeoutNs) != ARC_OK)
                    sync_ok = false;
            }
        }
        pending_drain_ = false;

        if (!sync_ok) {
            quarantine();
            // Abandon ring wrappers without invoking ~DoubleBufferedBoundaryRing (which calls release()).
            for (auto& ring : rings_) (void)ring.release();
            rings_.clear();
            // Plugin handles stay unfreed while their libraries remain loaded (quarantined).
            stages_.clear();
            teardown_clean_ = false;
            return false;
        }

        bool clean = true;
        while (!rings_.empty()) {
            if (!rings_.back()->release()) clean = false;
            rings_.pop_back();
        }
        while (!stages_.empty()) {
            StageRes& s = *stages_.back();
            const ArcBackendV1* vt = s.vt;
            if (vt) {
                // Strict reverse acquisition order; never destroy a borrowed KV pool
                // after stage_close fails, and never close a device with live children.
                bool stage_closed = true;
                if (s.host_buf && vt->host_pin_free(s.dev, s.host_buf) != ARC_OK) clean = false;
                s.host_buf = nullptr;
                if (s.act_buf && vt->free(s.dev, s.act_buf) != ARC_OK) clean = false;
                s.act_buf = 0;
                if (s.stage && vt->stage_close(s.stage) != ARC_OK) {
                    clean = false;
                    stage_closed = false;
                }
                s.stage = 0;
                if (stage_closed && s.pool && vt->kv_pool_destroy(s.pool) != ARC_OK) clean = false;
                s.pool = 0;
                if (s.dma_event && vt->event_destroy(s.dma_event) != ARC_OK) clean = false;
                s.dma_event = 0;
                if (s.event && vt->event_destroy(s.event) != ARC_OK) clean = false;
                s.event = 0;
                if (s.stream && vt->stream_destroy(s.stream) != ARC_OK) clean = false;
                s.stream = 0;
                if (clean && s.dev && vt->close(s.dev) != ARC_OK) clean = false;
                s.dev = 0;
            }
            stages_.pop_back();
        }
        if (!clean) quarantine();
        teardown_clean_ = clean && !quarantined_;
        return teardown_clean_;
    }

    void forward(const float* in, uint32_t rows, uint64_t pos, std::vector<float>& out,
                 StepTimings& t) {
        if (!opened_ || !rows || rows > max_rows_ || pos > ctx_ || rows > ctx_ - pos)
            throw std::runtime_error("forward: rows/position out of context bounds");
        const size_t hidden = model_.hidden();
        const uint64_t xfer_bytes = uint64_t{rows} * hidden * sizeof(float);
        out.resize(static_cast<size_t>(rows) * hidden);
        t = StepTimings{};

        const uint64_t seq = next_seq_++;
        const size_t slot_idx = DoubleBufferedBoundaryRing::slot_for_sequence(seq);
        bool boundary_timer_running = false;
        Clock::time_point boundary_t0;

        for (size_t s = 0; s < stages_.size(); ++s) {
            try {
                StageRes& st = *stages_[s];
                const void* h2d_ptr = nullptr;
                ArcEvent ready_ev = st.dma_event;
                if (s == 0) {
                    std::memcpy(st.host_buf, in, static_cast<size_t>(xfer_bytes));
                    h2d_ptr = st.host_buf;
                } else {
                    DoubleBufferedBoundaryRing& ring = *rings_[s - 1];
                    if (!ring.occupied(slot_idx) || ring.sequence(slot_idx) != seq ||
                        ring.size_bytes(slot_idx) != xfer_bytes)
                        throw std::runtime_error("boundary ring slot metadata mismatch before H2D");
                    h2d_ptr = ring.slot_data(slot_idx);
                    ready_ev = ring.consumer_event(slot_idx);
                }

                check_st(st.vt->h2d_async(st.stream, st.act_buf, h2d_ptr, xfer_bytes, ready_ev),
                         st.vt, "stage input h2d_async");
                check_st(st.vt->event_wait(ready_ev, kTimeoutNs), st.vt, "stage input event_wait");
                if (s > 0) {
                    if (!rings_[s - 1]->consume_slot(slot_idx))
                        throw std::runtime_error("boundary ring consume_slot failed");
                    if (boundary_timer_running) {
                        const Clock::time_point tnow = Clock::now();
                        t.boundary_ms += ms_since(boundary_t0, tnow);
                        boundary_timer_running = false;
                    }
                }

                const Clock::time_point f0 = Clock::now();
                check_st(st.vt->stage_forward(st.stage, st.act_buf, rows, 0u, pos, st.stream, st.event),
                         st.vt, "stage_forward");
                check_st(st.vt->event_wait(st.event, kTimeoutNs), st.vt, "stage_forward event_wait");
                const Clock::time_point f1 = Clock::now();
                const double fms = ms_since(f0, f1);
                if (s == 0) t.stage0_ms += fms;
                if (s == 1) t.stage1_ms += fms;

                if (s + 1 < stages_.size()) {
                    DoubleBufferedBoundaryRing& ring = *rings_[s];
                    if (ring.occupied(slot_idx) || xfer_bytes > ring.capacity())
                        throw std::runtime_error("boundary ring slot busy or too small");
                    boundary_t0 = Clock::now();
                    boundary_timer_running = true;
                    check_st(st.vt->d2h_async(st.stream, ring.slot_data(slot_idx), st.act_buf,
                                              xfer_bytes, ring.producer_event(slot_idx)),
                             st.vt, "boundary d2h_async");
                    check_st(st.vt->event_wait(ring.producer_event(slot_idx), kTimeoutNs),
                             st.vt, "boundary producer event_wait");
                    std::string rerr;
                    if (!ring.commit_slot(slot_idx, seq, xfer_bytes, &rerr))
                        throw std::runtime_error("boundary commit_slot failed: " + rerr);
                } else {
                    check_st(st.vt->d2h_async(st.stream, st.host_buf, st.act_buf, xfer_bytes, st.dma_event),
                             st.vt, "output d2h_async");
                    check_st(st.vt->event_wait(st.dma_event, kTimeoutNs), st.vt, "output event_wait");
                    std::memcpy(out.data(), st.host_buf, static_cast<size_t>(xfer_bytes));
                }
            } catch (...) {
                pending_drain_ = true;
                failed_stage_ = s;
                opened_ = false;
                (void)teardown();
                throw;
            }
        }
    }

private:
    struct StageRes {
        const ArcBackendV1* vt = nullptr;
        uint32_t device_index = 0;
        uint32_t layer_begin = 0, layer_end = 0;
        std::string backend_label;
        ArcDevice dev = 0;
        ArcStream stream = 0;
        ArcEvent event = 0, dma_event = 0;
        ArcKvPool pool = 0;
        ArcStage stage = 0;
        ArcBuffer act_buf = 0;
        void* host_buf = nullptr;
        ArcStageDesc desc{};
        IkcRealWeightManifest pool_manifest{};
        IkcRealWeightManifest open_manifest{};
        std::vector<IkcRealLayerDesc> layer_storage;
    };

    void quarantine() noexcept {
        quarantined_ = true;
        opened_ = false;
        for (auto& lib : libraries_)
            if (lib) lib->quarantined = true;
    }

    const GgufHybridLoader& model_;
    std::vector<StageSpec> specs_;
    uint32_t ctx_;
    ArcDType kv_dtype_;
    uint32_t max_rows_ = 0;
    uint64_t act_bytes_ = 0;
    uint64_t next_seq_ = 1;
    bool opened_ = false;
    bool quarantined_ = false;
    bool pending_drain_ = false;
    size_t failed_stage_ = 0;
    bool teardown_done_ = false;
    bool teardown_clean_ = true;
    std::vector<std::shared_ptr<arcane::hybrid::detail::Library>> libraries_;
    std::vector<std::unique_ptr<StageRes>> stages_;
    std::vector<std::unique_ptr<DoubleBufferedBoundaryRing>> rings_;
};

void require_finite_vec(const std::vector<float>& v, const char* what) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i]))
            throw std::runtime_error(std::string(what) + " has nonfinite value at index " +
                                     std::to_string(i));
    }
}

struct GenResult {
    std::vector<int32_t> tokens;
    std::vector<float> prefill_last_hidden;
    std::vector<std::vector<float>> step_hiddens;
    double prefill_ms = 0.0;
    double prefill_stage0_ms = 0.0, prefill_boundary_ms = 0.0, prefill_stage1_ms = 0.0;
    std::vector<double> decode_tok_ms, s0_ms, ring_ms, s1_ms, lm_head_ms;
};

GenResult run_generation(const GgufHybridLoader& model, PipelineSession& sess,
                         const std::vector<int32_t>& prompt_ids, uint32_t max_tokens,
                         uint32_t ctx, bool ignore_eos) {
    if (prompt_ids.empty()) throw std::runtime_error("prompt encoded to zero tokens");
    const size_t hidden = model.hidden();
    const size_t plen = prompt_ids.size();
    if (plen + max_tokens > ctx)
        throw std::runtime_error("prompt_tokens + max_tokens exceeds ctx");

    GenResult g;
    std::vector<float> emb = model.embed_tokens(prompt_ids);
    std::vector<float> out_all;
    StepTimings pre_t;
    const Clock::time_point pf0 = Clock::now();
    sess.forward(emb.data(), static_cast<uint32_t>(plen), 0u, out_all, pre_t);
    require_finite_vec(out_all, "prefill hidden state");
    g.prefill_stage0_ms = pre_t.stage0_ms;
    g.prefill_boundary_ms = pre_t.boundary_ms;
    g.prefill_stage1_ms = pre_t.stage1_ms;
    std::vector<float> last_hidden(out_all.begin() + static_cast<ptrdiff_t>((plen - 1u) * hidden),
                                   out_all.begin() + static_cast<ptrdiff_t>(plen * hidden));
    model.final_rmsnorm(last_hidden.data());
    require_finite_vec(last_hidden, "prefill final_rmsnorm output");
    uint32_t best_id = 0;
    float best_logit = 0.0f;
    std::string lerr;
    if (!model.lm_head_argmax(last_hidden.data(), best_id, best_logit, nullptr, &lerr))
        throw std::runtime_error(lerr);
    g.prefill_ms = ms_since(pf0, Clock::now());

    g.tokens.push_back(static_cast<int32_t>(best_id));
    g.prefill_last_hidden = last_hidden;
    g.step_hiddens.push_back(last_hidden);

    if (max_tokens <= 1u || (model.has_eos() && best_id == model.eos_id() && !ignore_eos)) return g;

    std::vector<float> row_in(hidden), out_one;
    for (uint32_t step = 0; g.tokens.size() < max_tokens; ++step) {
        const uint64_t pos = static_cast<uint64_t>(plen) + step;
        if (pos + 1u > ctx) break;
        const int32_t tok = g.tokens.back();
        model.embed_tokens(std::vector<int32_t>{tok}, row_in.data());

        StepTimings st;
        const Clock::time_point t0 = Clock::now();
        sess.forward(row_in.data(), 1u, pos, out_one, st);
        require_finite_vec(out_one, "decode hidden state");
        model.final_rmsnorm(out_one.data());
        require_finite_vec(out_one, "decode final_rmsnorm output");
        const Clock::time_point hl0 = Clock::now();
        if (!model.lm_head_argmax(out_one.data(), best_id, best_logit, nullptr, &lerr))
            throw std::runtime_error(lerr);
        const Clock::time_point t1 = Clock::now();
        g.lm_head_ms.push_back(ms_since(hl0, t1));
        g.decode_tok_ms.push_back(ms_since(t0, t1));
        g.s0_ms.push_back(st.stage0_ms);
        g.ring_ms.push_back(st.boundary_ms);
        g.s1_ms.push_back(st.stage1_ms);

        g.tokens.push_back(static_cast<int32_t>(best_id));
        g.step_hiddens.push_back(out_one);
        if (model.has_eos() && best_id == model.eos_id() && !ignore_eos) break;
    }
    return g;
}

// Relative L2 error ||test - ref||_2 / ||ref||_2 using the reference (single-stage) norm.
double rel_l2(const std::vector<float>& test, const std::vector<float>& ref) {
    if (test.size() != ref.size() || test.empty()) return std::numeric_limits<double>::infinity();
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < test.size(); ++i) {
        if (!std::isfinite(test[i]) || !std::isfinite(ref[i]))
            return std::numeric_limits<double>::infinity();
        const double d = static_cast<double>(test[i]) - static_cast<double>(ref[i]);
        num += d * d;
        const double vr = static_cast<double>(ref[i]);
        den += vr * vr;
    }
    num = std::sqrt(num);
    den = std::sqrt(den);
    if (!std::isfinite(num) || !std::isfinite(den)) return std::numeric_limits<double>::infinity();
    if (den == 0.0) return num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return num / den;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            return std::numeric_limits<double>::infinity();
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (!std::isfinite(d)) return std::numeric_limits<double>::infinity();
        if (d > m) m = d;
    }
    return m;
}

struct Report {
    std::string arch, model_name, tokenizer_model, kv_dtype = "bf16";
    uint32_t n_layers = 0, hidden = 0, ffn_dim = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, vocab_size = 0;
    uint32_t ctx = 0, max_tokens = 0, split_layers = 0;
    float rms_eps = 0.0f, rope_theta = 0.0f;
    bool rope_neox = false, two_stage = false, chat = false, ignore_eos = false, has_qk_norm = false;
    std::string prompt, formatted_prompt, generated_text, ref_generated_text;
    std::vector<int32_t> prompt_token_ids, generated_ids, ref_generated_ids;
    std::vector<std::pair<uint32_t, uint32_t>> stage_ranges;
    std::vector<std::string> stage_backends;
    bool planner_ok = false;
    uint64_t planner_stages = 0;
    double planner_est_decode_ms = 0.0, planner_est_transport_ms = 0.0;

    double prefill_ms = 0.0, decode_ms_per_tok_median = 0.0, stage0_gpu_ms_median = 0.0;
    double boundary_ring_ms_median = 0.0, stage1_cpu_ms_median = 0.0, lm_head_ms_median = 0.0;
    double prefill_stage0_ms = 0.0, prefill_boundary_ms = 0.0, prefill_stage1_ms = 0.0;

    bool verify_single_stage = false;
    uint64_t matched_tokens = 0, total_tokens = 0, ref_total_tokens = 0;
    bool exact_token_match = false;
    double rel_L2 = 0.0, max_abs = 0.0, max_rel_L2 = 0.0;
    bool teardown_ok = false, unloaded = false, pass = false, quarantined = false;
    std::string error;

    bool finite_metrics() const {
        const double vals[] = {
            rms_eps, rope_theta, planner_est_decode_ms, planner_est_transport_ms, prefill_ms,
            decode_ms_per_tok_median, stage0_gpu_ms_median, boundary_ring_ms_median,
            stage1_cpu_ms_median, lm_head_ms_median, prefill_stage0_ms, prefill_boundary_ms,
            prefill_stage1_ms, rel_L2, max_abs, max_rel_L2
        };
        for (double v : vals) {
            if (!std::isfinite(v)) return false;
        }
        return true;
    }

    std::string json(int indent = 0) const {
        const std::string pad(static_cast<size_t>(indent), ' ');
        const std::string sub(static_cast<size_t>(indent + 2), ' ');
        std::ostringstream o;
        o.imbue(std::locale::classic());
        o << pad << "{\n";
        o << sub << "\"arch\": " << json_escape(arch) << ",\n";
        o << sub << "\"model_name\": " << json_escape(model_name) << ",\n";
        o << sub << "\"tokenizer_model\": " << json_escape(tokenizer_model) << ",\n";
        o << sub << "\"n_layers\": " << n_layers << ", \"hidden\": " << hidden
          << ", \"ffn_dim\": " << ffn_dim << ", \"n_heads\": " << n_heads
          << ", \"n_kv_heads\": " << n_kv_heads << ", \"head_dim\": " << head_dim
          << ", \"vocab_size\": " << vocab_size << ",\n";
        o << sub << "\"rms_eps\": " << jnum(rms_eps) << ", \"rope_theta\": " << jnum(rope_theta)
          << ", \"rope_neox\": " << jbool(rope_neox) << ", \"has_qk_norm\": " << jbool(has_qk_norm) << ",\n";
        o << sub << "\"ctx\": " << ctx << ", \"max_tokens\": " << max_tokens
          << ", \"kv_dtype\": " << json_escape(kv_dtype) << ",\n";
        o << sub << "\"chat\": " << jbool(chat) << ", \"ignore_eos\": " << jbool(ignore_eos) << ",\n";
        o << sub << "\"prompt\": " << json_escape(prompt) << ",\n";
        o << sub << "\"formatted_prompt\": " << json_escape(formatted_prompt) << ",\n";
        o << sub << "\"prompt_tokens\": " << prompt_token_ids.size() << ",\n";
        o << sub << "\"prompt_token_ids\": " << jid_array(prompt_token_ids) << ",\n";
        o << sub << "\"generated_token_ids\": " << jid_array(generated_ids) << ",\n";
        o << sub << "\"generated_text\": " << json_escape(generated_text) << ",\n";
        o << sub << "\"two_stage\": " << jbool(two_stage) << ", \"split_layers\": " << split_layers << ",\n";
        o << sub << "\"stage_ranges\": [";
        for (size_t i = 0; i < stage_ranges.size(); ++i) {
            if (i) o << ", ";
            o << "[" << stage_ranges[i].first << ", " << stage_ranges[i].second << "]";
        }
        o << "],\n";
        o << sub << "\"stage_backends\": [";
        for (size_t i = 0; i < stage_backends.size(); ++i) {
            if (i) o << ", ";
            o << json_escape(stage_backends[i]);
        }
        o << "],\n";
        o << sub << "\"planner\": {\"ok\": " << jbool(planner_ok) << ", \"stages\": " << planner_stages
          << ", \"estimated_decode_ms_per_tok\": " << jnum(planner_est_decode_ms)
          << ", \"estimated_transport_ms_per_tok\": " << jnum(planner_est_transport_ms) << "},\n";
        o << sub << "\"prefill_ms\": " << jnum(prefill_ms) << ",\n";
        const double decode_tok_s = (std::isfinite(decode_ms_per_tok_median) && decode_ms_per_tok_median > 0.0)
                                        ? (1000.0 / decode_ms_per_tok_median) : 0.0;
        o << sub << "\"decode_ms_per_tok_median\": " << jnum(decode_ms_per_tok_median)
          << ", \"decode_tok_s\": " << jnum(decode_tok_s) << ",\n";
        o << sub << "\"stage0_gpu_ms_median\": " << jnum(stage0_gpu_ms_median) << ",\n";
        o << sub << "\"boundary_ring_ms_median\": " << jnum(boundary_ring_ms_median) << ",\n";
        o << sub << "\"stage1_cpu_ms_median\": " << jnum(stage1_cpu_ms_median) << ",\n";
        o << sub << "\"lm_head_ms_median\": " << jnum(lm_head_ms_median) << ",\n";
        o << sub << "\"prefill_stage0_ms\": " << jnum(prefill_stage0_ms)
          << ", \"prefill_boundary_ms\": " << jnum(prefill_boundary_ms)
          << ", \"prefill_stage1_ms\": " << jnum(prefill_stage1_ms) << ",\n";
        o << sub << "\"verify_single_stage\": " << jbool(verify_single_stage) << ",\n";
        o << sub << "\"matched_tokens\": " << matched_tokens << ", \"total_tokens\": " << total_tokens
          << ", \"ref_total_tokens\": " << ref_total_tokens << ",\n";
        o << sub << "\"ref_generated_token_ids\": " << jid_array(ref_generated_ids) << ",\n";
        o << sub << "\"ref_generated_text\": " << json_escape(ref_generated_text) << ",\n";
        o << sub << "\"exact_token_match\": " << jbool(exact_token_match) << ",\n";
        o << sub << "\"rel_L2\": " << jnum(rel_L2) << ", \"max_abs\": " << jnum(max_abs)
          << ", \"max_rel_L2\": " << jnum(max_rel_L2) << ",\n";
        o << sub << "\"quarantined\": " << jbool(quarantined) << ",\n";
        o << sub << "\"teardown_ok\": " << jbool(teardown_ok && !quarantined) << ",\n";
        o << sub << "\"unloaded\": " << jbool(unloaded && !quarantined) << ",\n";
        o << sub << "\"pass\": " << jbool(pass && !quarantined && finite_metrics()) << ",\n";
        o << sub << "\"error\": " << json_escape(error) << "\n";
        o << pad << "}";
        return o.str();
    }
};

bool check_module_unloaded(const std::vector<std::string>& paths) {
    bool all_unloaded = true;
    std::set<std::string> uniq(paths.begin(), paths.end());
    for (const auto& p : uniq) {
#ifdef RTLD_NOLOAD
        dlerror();
        void* h = ::dlopen(p.c_str(), RTLD_NOLOAD | RTLD_NOW);
        if (h) {
            ::dlclose(h);
            all_unloaded = false;
        }
#else
        (void)p;
        all_unloaded = false;
#endif
    }
    return all_unloaded;
}

} // namespace

int main(int argc, char** argv) {
    Report rep;
    std::vector<std::string> plugin_paths;
    std::string json_out_path;
    bool any_quarantined = false;
    bool main_teardown_ok = false;
    bool ref_teardown_ok = true;
    try {
        Options opts = parse_args(argc, argv);
        if (opts.help) {
            print_usage(argv[0]);
            return 0;
        }
        if (opts.model.empty() || opts.plugin0.empty())
            throw std::runtime_error("--model and --plugin0 are required (use --help)");
        if (opts.max_tokens == 0 || opts.ctx == 0)
            throw std::runtime_error("--max-tokens and --ctx must be >= 1");
        if (opts.kv != "bf16" && opts.kv != "fp16")
            throw std::runtime_error("--kv must be bf16 or fp16");
        if (opts.ref_plugin.empty()) opts.ref_plugin = opts.plugin1;
        json_out_path = opts.json_out;

        ArcDType kv_dtype = (opts.kv == "fp16") ? ARC_DT_FP16 : ARC_DT_BF16;
        rep.kv_dtype = opts.kv;
        rep.ctx = opts.ctx;
        rep.max_tokens = opts.max_tokens;
        rep.chat = opts.chat;
        rep.ignore_eos = opts.ignore_eos;
        rep.prompt = opts.prompt;
        rep.verify_single_stage = opts.verify_single_stage;

        GgufHybridLoader model(opts.model);
        rep.arch = model.arch();
        rep.model_name = model.model_name();
        rep.tokenizer_model = model.tokenizer_model();
        rep.n_layers = model.n_layers();
        rep.hidden = model.hidden();
        rep.ffn_dim = model.ffn_dim();
        rep.n_heads = model.n_heads();
        rep.n_kv_heads = model.n_kv_heads();
        rep.head_dim = model.head_dim();
        rep.vocab_size = model.vocab_size();
        rep.rms_eps = model.rms_eps();
        rep.rope_theta = model.rope_theta();
        rep.rope_neox = model.rope_neox();
        for (const IkcRealLayerDesc& ld : model.layers()) {
            if (ld.attn_q_norm.data || ld.attn_k_norm.data) rep.has_qk_norm = true;
        }

        std::printf("model: %s arch=%s layers=%u hidden=%u ffn=%u heads=%u/%u hd=%u vocab=%u\n",
                    rep.model_name.c_str(), rep.arch.c_str(), rep.n_layers, rep.hidden, rep.ffn_dim,
                    rep.n_heads, rep.n_kv_heads, rep.head_dim, rep.vocab_size);
        std::printf("tokenizer=%s rope_theta=%g rms_eps=%g rope_neox=%d has_qk_norm=%d bos=%u eos=%u add_bos=%d\n",
                    rep.tokenizer_model.c_str(), static_cast<double>(rep.rope_theta),
                    static_cast<double>(rep.rms_eps), rep.rope_neox ? 1 : 0, rep.has_qk_norm ? 1 : 0,
                    model.bos_id(), model.eos_id(), model.add_bos() ? 1 : 0);

        const std::string text_in = opts.chat ? model.format_chatml(opts.prompt) : opts.prompt;
        rep.formatted_prompt = text_in;
        std::vector<int32_t> prompt_ids = model.encode(text_in, false);
        rep.prompt_token_ids = prompt_ids;
        if (prompt_ids.empty()) throw std::runtime_error("prompt encoded to 0 tokens");
        if (uint64_t{prompt_ids.size()} + opts.max_tokens > opts.ctx) {
            throw std::runtime_error("prompt_tokens (" + std::to_string(prompt_ids.size()) +
                                     ") + max_tokens (" + std::to_string(opts.max_tokens) +
                                     ") exceeds ctx (" + std::to_string(opts.ctx) + ")");
        }
        std::printf("prompt tokens: %zu\n", prompt_ids.size());

        ModelProfile profile = model.build_model_profile(opts.ctx);

        GenResult hyb_gen;

        // ---------------- Main hybrid pipeline ----------------
        {
            PluginRegistry reg0, reg1;
            std::string err;
            if (!reg0.load_plugin(opts.plugin0, err))
                throw std::runtime_error("load --plugin0 failed: " + err);
            plugin_paths.push_back(opts.plugin0);
            std::vector<arcane::hybrid::EnumeratedDevice> devs0 = reg0.probe_devices(&err);
            if (devs0.empty() || !err.empty())
                throw std::runtime_error("probe --plugin0 devices failed: " + err);

            std::vector<arcane::hybrid::EnumeratedDevice> devs1;
            if (!opts.plugin1.empty()) {
                if (!reg1.load_plugin(opts.plugin1, err))
                    throw std::runtime_error("load --plugin1 failed: " + err);
                plugin_paths.push_back(opts.plugin1);
                devs1 = reg1.probe_devices(&err);
                if (devs1.empty() || !err.empty())
                    throw std::runtime_error("probe --plugin1 devices failed: " + err);
            }

            std::vector<arcane::hybrid::DeviceProfile> dev_profiles;
            dev_profiles.push_back(devs0[0].to_device_profile());
            if (!devs1.empty()) dev_profiles.push_back(devs1[0].to_device_profile());

            PlannerConfig pcfg;
            pcfg.ctx_tokens = opts.ctx;
            pcfg.slots = 1;
            pcfg.activation_elem_bytes = sizeof(float);
            PlanResult plan = plan_asymmetric_pp(profile, dev_profiles, pcfg);
            rep.planner_ok = plan.ok;
            rep.planner_stages = plan.stages.size();
            rep.planner_est_decode_ms = plan.estimated_decode_ms_per_tok;
            rep.planner_est_transport_ms = plan.estimated_transport_ms_per_tok;

            std::printf("planner: ok=%d stages=%zu est_decode_ms=%.3f transport_ms=%.3f err=%s\n",
                        plan.ok ? 1 : 0, plan.stages.size(), plan.estimated_decode_ms_per_tok,
                        plan.estimated_transport_ms_per_tok, plan.error.c_str());
            for (const auto& sp : plan.stages) {
                std::printf("  plan stage: device_idx=%d layers=[%u,%u) weights=%.2f MiB kv=%.2f MiB est_ms=%.3f\n",
                            sp.device_idx, sp.layer_begin, sp.layer_end, sp.weight_bytes / 1048576.0,
                            sp.kv_bytes / 1048576.0, sp.estimated_step_ms);
            }

            struct Route {
                const ArcBackendV1* vt;
                uint32_t device_index;
                const char* label;
                std::shared_ptr<arcane::hybrid::detail::Library> library;
            };
            std::vector<Route> routes;
            routes.push_back(Route{reg0.table(0), devs0[0].device_index, "plugin0", devs0[0].library});
            if (!devs1.empty())
                routes.push_back(Route{reg1.table(0), devs1[0].device_index, "plugin1", devs1[0].library});

            std::vector<StageSpec> specs;
            auto add_stage = [&](size_t route_idx, uint32_t lb, uint32_t le) {
                StageSpec s;
                s.vt = routes[route_idx].vt;
                s.device_index = routes[route_idx].device_index;
                s.layer_begin = lb;
                s.layer_end = le;
                s.backend_label = routes[route_idx].label;
                s.library = routes[route_idx].library;
                specs.push_back(std::move(s));
            };

            if (opts.has_split) {
                if (opts.split_layers > model.n_layers())
                    throw std::runtime_error("--split-layers exceeds n_layers");
                const uint32_t k = opts.split_layers;
                rep.split_layers = k;
                if (k == model.n_layers()) {
                    add_stage(0, 0, model.n_layers());
                } else if (k == 0) {
                    if (routes.size() < 2) throw std::runtime_error("--split-layers 0 requires --plugin1");
                    add_stage(1, 0, model.n_layers());
                } else {
                    if (routes.size() < 2) throw std::runtime_error("two-stage --split-layers requires --plugin1");
                    add_stage(0, 0, k);
                    add_stage(1, k, model.n_layers());
                }
            } else if (opts.force_two_stage && plan.stages.size() < 2) {
                if (routes.size() < 2)
                    throw std::runtime_error("--force-two-stage requires --plugin1 when planner packs one stage");
                if (model.n_layers() < 2) throw std::runtime_error("--force-two-stage needs n_layers >= 2");
                const uint32_t k = model.n_layers() / 2u;
                rep.split_layers = k;
                add_stage(0, 0, k);
                add_stage(1, k, model.n_layers());
            } else {
                if (!plan.ok || plan.stages.empty())
                    throw std::runtime_error("plan_asymmetric_pp failed: " + plan.error);
                uint32_t expected_begin = 0;
                for (const auto& sp : plan.stages) {
                    if (sp.device_idx < 0 || static_cast<size_t>(sp.device_idx) >= routes.size() ||
                        sp.layer_begin != expected_begin || sp.layer_begin >= sp.layer_end)
                        throw std::runtime_error("planner returned non-contiguous or unroutable stages");
                    add_stage(static_cast<size_t>(sp.device_idx), sp.layer_begin, sp.layer_end);
                    expected_begin = sp.layer_end;
                }
                if (expected_begin != model.n_layers())
                    throw std::runtime_error("planner did not cover all model layers");
                if (plan.stages.size() >= 2) rep.split_layers = plan.stages[0].layer_end;
                else rep.split_layers = model.n_layers();
            }

            rep.two_stage = (specs.size() >= 2);
            for (const auto& s : specs) {
                rep.stage_ranges.emplace_back(s.layer_begin, s.layer_end);
                rep.stage_backends.push_back(s.backend_label);
            }

            try {
                {
                    PipelineSession sess(model, specs, opts.ctx, kv_dtype);
                    try {
                        sess.open();
                        hyb_gen = run_generation(model, sess, prompt_ids, opts.max_tokens,
                                                 opts.ctx, opts.ignore_eos);
                    } catch (...) {
                        main_teardown_ok = sess.teardown() && !sess.quarantined();
                        any_quarantined = any_quarantined || sess.quarantined();
                        throw;
                    }
                    main_teardown_ok = sess.teardown() && !sess.quarantined();
                    any_quarantined = any_quarantined || sess.quarantined();
                }
                rep.prefill_ms = hyb_gen.prefill_ms;
                rep.prefill_stage0_ms = hyb_gen.prefill_stage0_ms;
                rep.prefill_boundary_ms = hyb_gen.prefill_boundary_ms;
                rep.prefill_stage1_ms = hyb_gen.prefill_stage1_ms;
                rep.decode_ms_per_tok_median = median_of(hyb_gen.decode_tok_ms);
                rep.stage0_gpu_ms_median = median_of(hyb_gen.s0_ms);
                rep.boundary_ring_ms_median = median_of(hyb_gen.ring_ms);
                rep.stage1_cpu_ms_median = median_of(hyb_gen.s1_ms);
                rep.lm_head_ms_median = median_of(hyb_gen.lm_head_ms);
                rep.generated_ids = hyb_gen.tokens;
                rep.generated_text = model.decode(rep.generated_ids, true);
            } catch (...) {
                devs1.clear();
                devs0.clear();
                reg1.unload_all();
                reg0.unload_all();
                throw;
            }

            // Explicitly drop device/library references and unload all plugins in this scope.
            devs1.clear();
            devs0.clear();
            reg1.unload_all();
            reg0.unload_all();
        }

        // ---------------- Optional fresh single-stage reference ----------------
        bool verify_ok = true;
        if (opts.verify_single_stage) {
            if (any_quarantined)
                throw std::runtime_error("main session teardown quarantined; refusing to run reference verification");
            if (opts.ref_plugin.empty())
                throw std::runtime_error("--verify-single-stage requires --ref-plugin or --plugin1");
            try {
                PluginRegistry reg_ref;
                std::string rerr;
                if (!reg_ref.load_plugin(opts.ref_plugin, rerr))
                    throw std::runtime_error("load --ref-plugin failed: " + rerr);
                plugin_paths.push_back(opts.ref_plugin);
                std::vector<arcane::hybrid::EnumeratedDevice> rdevs = reg_ref.probe_devices(&rerr);
                if (rdevs.empty() || !rerr.empty())
                    throw std::runtime_error("probe --ref-plugin failed: " + rerr);

                StageSpec rs;
                rs.vt = reg_ref.table(0);
                rs.device_index = rdevs[0].device_index;
                rs.layer_begin = 0;
                rs.layer_end = model.n_layers();
                rs.backend_label = "ref_plugin";
                rs.library = rdevs[0].library;

                GenResult rg;
                {
                    PipelineSession rsess(model, {rs}, opts.ctx, kv_dtype);
                    try {
                        rsess.open();
                        rg = run_generation(model, rsess, prompt_ids, opts.max_tokens,
                                            opts.ctx, opts.ignore_eos);
                    } catch (...) {
                        ref_teardown_ok = rsess.teardown() && !rsess.quarantined();
                        any_quarantined = any_quarantined || rsess.quarantined();
                        throw;
                    }
                    ref_teardown_ok = rsess.teardown() && !rsess.quarantined();
                    any_quarantined = any_quarantined || rsess.quarantined();
                }
                rdevs.clear();
                reg_ref.unload_all();

                rep.ref_generated_ids = rg.tokens;
                rep.ref_generated_text = model.decode(rep.ref_generated_ids, true);
                rep.total_tokens = rep.generated_ids.size();
                rep.ref_total_tokens = rg.tokens.size();
                uint64_t matched = 0;
                const size_t common = std::min(rep.generated_ids.size(), rg.tokens.size());
                for (size_t i = 0; i < common; ++i)
                    if (rep.generated_ids[i] == rg.tokens[i]) ++matched;
                rep.matched_tokens = matched;
                rep.exact_token_match = (rep.generated_ids == rg.tokens);

                rep.rel_L2 = rel_l2(hyb_gen.prefill_last_hidden, rg.prefill_last_hidden);
                rep.max_abs = max_abs_diff(hyb_gen.prefill_last_hidden, rg.prefill_last_hidden);
                double max_rl2 = rep.rel_L2;
                const size_t hc = std::min(hyb_gen.step_hiddens.size(), rg.step_hiddens.size());
                for (size_t k = 0; k < hc; ++k) {
                    const double r = rel_l2(hyb_gen.step_hiddens[k], rg.step_hiddens[k]);
                    if (!std::isfinite(r)) { max_rl2 = r; break; }
                    if (r > max_rl2) max_rl2 = r;
                }
                rep.max_rel_L2 = max_rl2;
                if (!std::isfinite(rep.rel_L2) || !std::isfinite(rep.max_abs) ||
                    !std::isfinite(rep.max_rel_L2))
                    throw std::runtime_error("nonfinite verification metric: rel_L2/max_abs/max_rel_L2");
            } catch (const std::exception& e) {
                verify_ok = false;
                rep.error = std::string("verify_single_stage error: ") + e.what();
            }
        }

        rep.quarantined = any_quarantined;
        rep.unloaded = !rep.quarantined && check_module_unloaded(plugin_paths);
        rep.teardown_ok = !rep.quarantined && main_teardown_ok && ref_teardown_ok;
        if (opts.verify_single_stage) {
            rep.pass = verify_ok && rep.exact_token_match && rep.unloaded && rep.teardown_ok &&
                       rep.finite_metrics();
        } else {
            rep.pass = rep.unloaded && rep.teardown_ok && rep.finite_metrics();
        }
    } catch (const std::exception& e) {
        rep.error = e.what();
        rep.pass = false;
        rep.quarantined = any_quarantined;
        rep.teardown_ok = false;
        rep.unloaded = !rep.quarantined && check_module_unloaded(plugin_paths);
    }

    if (!rep.finite_metrics()) {
        rep.pass = false;
        if (rep.error.empty()) rep.error = "nonfinite metric in report";
    }

    const std::string js = rep.json(0);
    if (!rep.error.empty())
        std::fprintf(stderr, "arcane_hybrid_run error: %s\n", rep.error.c_str());
    std::printf("generated text: %s\n", rep.generated_text.c_str());
    if (rep.verify_single_stage)
        std::printf("verify single-stage: matched=%llu/%llu exact=%d rel_L2=%g max_abs=%g max_rel_L2=%g\n",
                    static_cast<unsigned long long>(rep.matched_tokens),
                    static_cast<unsigned long long>(rep.total_tokens),
                    rep.exact_token_match ? 1 : 0, rep.rel_L2, rep.max_abs, rep.max_rel_L2);
    const double decode_tok_s = (std::isfinite(rep.decode_ms_per_tok_median) && rep.decode_ms_per_tok_median > 0.0)
                                    ? (1000.0 / rep.decode_ms_per_tok_median) : 0.0;
    std::printf("decode_ms_per_tok_median=%.6f decode_tok_s=%.6f has_qk_norm=%d\n",
                rep.decode_ms_per_tok_median, decode_tok_s, rep.has_qk_norm ? 1 : 0);
    std::printf("unloaded=%d teardown_ok=%d pass=%d\n",
                rep.unloaded ? 1 : 0, rep.teardown_ok ? 1 : 0, rep.pass ? 1 : 0);
    std::printf("%s\n", js.c_str());
    std::fflush(stdout);

    if (!json_out_path.empty()) {
        try {
            std::ofstream f(json_out_path, std::ios::out | std::ios::trunc | std::ios::binary);
            if (!f) throw std::runtime_error("cannot open json-out for write");
            f << js << "\n";
            f.close();
            if (!f) throw std::runtime_error("write failed for json-out");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "json-out error: %s\n", e.what());
            return 2;
        }
    }
    return rep.pass ? 0 : 1;
}
