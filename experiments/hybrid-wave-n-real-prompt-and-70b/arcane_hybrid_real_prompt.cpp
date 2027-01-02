// Track J3: Concurrent Micro-Batched Pipelined Prefill (PP_PIPE) harness
// for Hybrid Intel Arc Pro B70 + AMD Radeon RX 9060 XT (Win11).
// Builds directly against arcane/include/hybrid/* without modifying engine/plugin sources.
// Supports:
//   - --mode serial | pipe | solo
//   - --m-micro 256|512|1024 (micro-batch rows per pipeline chunk)
//   - --prompt-tokens N (repeats deterministic prompt tokens to exact length M)
//   - --verify-solo-b70 (fresh solo B70 reference run, 32/32 greedy decode parity + rel_L2)
//   - Per-microbatch timestamp overlap metrics: (T_b70 + T_amd) / T_wall
//   - Two separate plugin DLL paths (--plugin0, --plugin1) avoid g_lock serialization in event_wait.

#ifdef _WIN32
# ifndef _CRT_SECURE_NO_WARNINGS
#  define _CRT_SECURE_NO_WARNINGS
# endif
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#endif

#include "arcane_backend_abi.h"
#include "arcane_gguf_hybrid_loader.hpp"
#include "arcane_hybrid_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using arcane::hybrid::DoubleBufferedBoundaryRing;
using arcane::hybrid::GgufHybridLoader;
using arcane::hybrid::PluginRegistry;
using Clock = std::chrono::steady_clock;

constexpr uint64_t kTimeoutNs = 180ULL * 1000ULL * 1000ULL * 1000ULL;
constexpr uint64_t kDrainTimeoutNs = 10ULL * 1000ULL * 1000ULL * 1000ULL;
constexpr uint32_t kModelFamilyIKC = 0x494B43u;

double ms_between(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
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

bool query_lm_head_cap(const ArcBackendV1* vt, ArcDevice dev, IkcLmHeadV1& ext_out) {
    if (!vt || !vt->query_capabilities) return false;
    IkcLmHeadV1 ext{};
    uint32_t bytes = static_cast<uint32_t>(sizeof(IkcLmHeadV1));
    ArcStatus qst = vt->query_capabilities(dev, IKC_LM_HEAD_CAP_KEY, &ext, &bytes);
    if (qst == ARC_UNSUPPORTED) return false;
    check_st(qst, vt, "query_capabilities(lm_head_v1)");
    if (bytes != sizeof(IkcLmHeadV1) || ext.struct_size != sizeof(IkcLmHeadV1) ||
        ext.abi_version != ARCANE_BACKEND_ABI_V1 || ext.argmax == nullptr)
        throw std::runtime_error("malformed lm_head_v1 capability ABI response");
    ext_out = ext;
    return true;
}

uint32_t parse_u32(const std::string& s, const char* flag) {
    if (s.empty()) throw std::runtime_error(std::string("empty ") + flag);
    uint64_t v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') throw std::runtime_error(std::string("bad uint ") + flag + ": " + s);
        v = v * 10u + static_cast<uint64_t>(c - '0');
        if (v > UINT32_MAX) throw std::runtime_error(std::string("overflow ") + flag);
    }
    return static_cast<uint32_t>(v);
}

struct Options {
    std::string model;
    std::string plugin0;
    std::string plugin1;
    uint32_t device0 = 1;
    uint32_t device1 = 2;
    std::string mode = "pipe"; // solo | serial | pipe
    uint32_t split_layers = 0;
    uint32_t prompt_tokens = 1024;
    uint32_t m_micro = 256;
    uint32_t max_tokens = 32;
    uint32_t ctx = 0; // auto = prompt_tokens + max_tokens + 64
    std::string kv = "bf16";
    std::string prompt_seed = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. ";
    std::string prompt_ids_file;
    bool reverse_order = false; // false: s0=dev0[0,split), s1=dev1[split,L); true: s0=dev1[0,split), s1=dev0[split,L)
    bool verify_solo_b70 = false;
    bool skip_decode = false;
    bool skip_host_lm_check = false;
    bool ctx_explicit = false;
    bool lm_head_on_stage0 = false;
    bool host_lm_head = false;
    std::string ref_json_in;
    std::string json_out;
};

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nv = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + f);
            return argv[++i];
        };
        if (a == "--model") o.model = nv("--model");
        else if (a == "--plugin0") o.plugin0 = nv("--plugin0");
        else if (a == "--plugin1") o.plugin1 = nv("--plugin1");
        else if (a == "--device0") o.device0 = parse_u32(nv("--device0"), "--device0");
        else if (a == "--device1") o.device1 = parse_u32(nv("--device1"), "--device1");
        else if (a == "--mode") o.mode = nv("--mode");
        else if (a == "--split-layers") o.split_layers = parse_u32(nv("--split-layers"), "--split-layers");
        else if (a == "--prompt-tokens") o.prompt_tokens = parse_u32(nv("--prompt-tokens"), "--prompt-tokens");
        else if (a == "--prompt-ids-file") o.prompt_ids_file = nv("--prompt-ids-file");
        else if (a == "--m-micro") o.m_micro = parse_u32(nv("--m-micro"), "--m-micro");
        else if (a == "--max-tokens") o.max_tokens = parse_u32(nv("--max-tokens"), "--max-tokens");
        else if (a == "--ctx") { o.ctx = parse_u32(nv("--ctx"), "--ctx"); o.ctx_explicit = true; }
        else if (a == "--kv") o.kv = nv("--kv");
        else if (a == "--reverse-order") o.reverse_order = true;
        else if (a == "--verify-solo-b70") o.verify_solo_b70 = true;
        else if (a == "--skip-decode") o.skip_decode = true;
        else if (a == "--skip-host-lm-check") o.skip_host_lm_check = true;
        else if (a == "--host-lm-head") o.host_lm_head = true;
        else if (a == "--json-out") o.json_out = nv("--json-out");
        else throw std::runtime_error("unknown arg: " + a);
    }
    if (o.model.empty() || o.plugin0.empty())
        throw std::runtime_error("--model and --plugin0 are required");
    if (o.mode != "solo" && o.mode != "serial" && o.mode != "pipe")
        throw std::runtime_error("--mode must be solo|serial|pipe");
    if (o.m_micro == 0) o.m_micro = o.prompt_tokens;
    return o;
}

struct StageSpec {
    const ArcBackendV1* vt = nullptr;
    uint32_t device_index = 0;
    uint32_t layer_begin = 0, layer_end = 0;
    std::string label;
    std::shared_ptr<arcane::hybrid::detail::Library> library;
};

struct ChunkTiming {
    uint32_t chunk_idx = 0;
    uint32_t pos = 0;
    uint32_t rows = 0;
    double s0_start_ms = 0.0, s0_end_ms = 0.0;
    double s0_h2d_ms = 0.0, s0_fwd_ms = 0.0, s0_d2h_ms = 0.0;
    double s1_start_ms = 0.0, s1_end_ms = 0.0;
    double s1_h2d_ms = 0.0, s1_fwd_ms = 0.0, s1_d2h_ms = 0.0;
};

struct PrefillStats {
    double wall_ms = 0.0;
    double s0_sum_ms = 0.0;
    double s1_sum_ms = 0.0;
    double s0_h2d_sum_ms = 0.0, s0_d2h_sum_ms = 0.0;
    double s1_h2d_sum_ms = 0.0, s1_d2h_sum_ms = 0.0;
    double lm_head_ms = 0.0;
    double overlap_ratio = 1.0; // (s0_fwd_sum + s1_fwd_sum) / wall_ms
    double overlap_ratio_inc_dma = 1.0; // (s0_total + s1_total) / wall_ms
    double s0_total_sum_ms = 0.0, s1_total_sum_ms = 0.0;
    double tok_s = 0.0;
    std::vector<ChunkTiming> chunks;
};

struct GenOut {
    std::vector<int32_t> tokens;
    std::vector<float> prefill_last_hidden;
    std::vector<std::vector<float>> step_hiddens;
    PrefillStats prefill;
    std::vector<double> decode_tok_ms, s0_dec_ms, bnd_dec_ms, s1_dec_ms, lm_dec_ms;
    bool lm_head_on_device = false;
    uint64_t lm_host_matches = 0, lm_host_total = 0;
};

struct StageRes {
    const ArcBackendV1* vt = nullptr;
    uint32_t device_index = 0;
    uint32_t layer_begin = 0, layer_end = 0;
    std::string label;
    std::shared_ptr<arcane::hybrid::detail::Library> library;
    ArcDevice dev = 0;
    ArcStream stream = 0;
    ArcEvent ev_fwd = 0, ev_dma = 0;
    ArcKvPool pool = 0;
    ArcStage stage = 0;
    ArcBuffer act_buf = 0;
    void* host_buf = nullptr;
    ArcStageDesc desc{};
    IkcRealWeightManifest pool_manifest{};
    IkcRealWeightManifest open_manifest{};
    std::vector<IkcRealLayerDesc> layer_storage;
};

class PipeSession {
public:
    PipeSession(const GgufHybridLoader& model, std::vector<StageSpec> specs,
                uint32_t ctx, uint32_t max_chunk_rows, ArcDType kv_dtype, bool host_lm_head)
        : model_(model), specs_(std::move(specs)), ctx_(ctx),
          max_chunk_rows_(max_chunk_rows), kv_dtype_(kv_dtype), host_lm_head_(host_lm_head) {}

    ~PipeSession() { (void)teardown(); }

    bool lm_head_on_device() const { return lm_head_on_device_; }
    bool quarantined() const { return quarantined_; }

    void open() {
        act_bytes_ = uint64_t{max_chunk_rows_} * model_.hidden() * sizeof(float);
        try {
            stages_.reserve(specs_.size());
            for (const auto& sp : specs_) {
                auto s = std::make_unique<StageRes>();
                s->vt = sp.vt;
                s->device_index = sp.device_index;
                s->layer_begin = sp.layer_begin;
                s->layer_end = sp.layer_end;
                s->label = sp.label;
                s->library = sp.library;
                stages_.push_back(std::move(s));
                StageRes& st = *stages_.back();

                ArcDevice tmp_d = 0;
                ArcStatus ost = st.vt->open(sp.device_index, &tmp_d);
                if (ost != ARC_OK) {
                    if (ost == ARC_DRIVER || ost == ARC_TIMEOUT) { quarantined_ = true; if (st.library) st.library->quarantined = true; }
                    check_st(ost, st.vt, "open(" + sp.label + ")");
                }
                st.dev = tmp_d;

                check_st(st.vt->stream_create(st.dev, &st.stream), st.vt, "stream_create");
                check_st(st.vt->event_create(st.dev, &st.ev_fwd), st.vt, "event_create(fwd)");
                check_st(st.vt->event_create(st.dev, &st.ev_dma), st.vt, "event_create(dma)");

                st.pool_manifest = model_.build_pool_manifest();
                ArcStageDesc& d = st.desc;
                d.struct_size = sizeof(ArcStageDesc);
                d.model_family = kModelFamilyIKC;
                d.layer_begin = sp.layer_begin;
                d.layer_end = sp.layer_end;
                d.hidden = model_.hidden();
                d.max_rows = max_chunk_rows_;
                d.kv_heads = model_.n_kv_heads();
                d.head_dim = model_.head_dim();
                d.slots = 1;
                d.kv_dtype = kv_dtype_;
                d.wire_dtype = ARC_DT_FP32;
                d.weight_manifest = &st.pool_manifest;
                d.weight_manifest_bytes = sizeof(IkcRealWeightManifest);
                d.kv_tokens = ctx_;
                d.scratch_bytes = 0;
                check_st(st.vt->kv_pool_create(st.dev, &d, &st.pool), st.vt, "kv_pool_create");

                bool inc_lm = false;
                if (!host_lm_head_ && sp.layer_end == model_.n_layers()) {
                    IkcLmHeadV1 ext{};
                    if (query_lm_head_cap(st.vt, st.dev, ext)) {
                        lm_head_ext_ = ext;
                        inc_lm = true;
                        lm_head_on_device_ = true;
                    }
                }
                st.open_manifest = model_.build_stage_manifest(sp.layer_begin, sp.layer_end,
                                                               st.layer_storage, inc_lm);
                d.weight_manifest = &st.open_manifest;
                d.weight_manifest_bytes = sizeof(IkcRealWeightManifest);

                ArcStageOpen so{};
                so.struct_size = sizeof(ArcStageOpen);
                so.kv_pool = st.pool;
                so.desc = &st.desc;
                check_st(st.vt->stage_open(st.dev, &so, &st.stage), st.vt, "stage_open(" + sp.label + ")");
                check_st(st.vt->alloc(st.dev, act_bytes_, 64, &st.act_buf), st.vt, "alloc(act)");
                check_st(st.vt->host_pin_alloc(st.dev, act_bytes_, &st.host_buf), st.vt, "host_pin_alloc");
            }
            if (stages_.size() == 2u) {
                ring_ = std::make_unique<DoubleBufferedBoundaryRing>();
                std::string rerr;
                if (!ring_->initialize(stages_[0]->vt, stages_[0]->dev, act_bytes_, false, &rerr,
                                       stages_[1]->vt, stages_[1]->dev))
                    throw std::runtime_error("ring init failed: " + rerr);
            }
            opened_ = true;
        } catch (...) {
            (void)teardown();
            throw;
        }
    }

    bool teardown() noexcept {
        if (teardown_done_) return teardown_ok_;
        teardown_done_ = true;
        opened_ = false;
        bool clean = true;
        if (ring_) {
            if (!ring_->release()) clean = false;
            ring_.reset();
        }
        while (!stages_.empty()) {
            StageRes& s = *stages_.back();
            if (s.vt) {
                if (s.host_buf && s.vt->host_pin_free(s.dev, s.host_buf) != ARC_OK) clean = false;
                if (s.act_buf && s.vt->free(s.dev, s.act_buf) != ARC_OK) clean = false;
                if (s.stage && s.vt->stage_close(s.stage) != ARC_OK) clean = false;
                if (s.pool && s.vt->kv_pool_destroy(s.pool) != ARC_OK) clean = false;
                if (s.ev_dma && s.vt->event_destroy(s.ev_dma) != ARC_OK) clean = false;
                if (s.ev_fwd && s.vt->event_destroy(s.ev_fwd) != ARC_OK) clean = false;
                if (s.stream && s.vt->stream_destroy(s.stream) != ARC_OK) clean = false;
                if (s.dev && s.vt->close(s.dev) != ARC_OK) clean = false;
            }
            stages_.pop_back();
        }
        teardown_ok_ = clean && !quarantined_;
        return teardown_ok_;
    }

    // Runs prefill either sequentially ("solo"/"serial") or truly overlapped ("pipe").
    void run_prefill(const float* emb_all, uint32_t total_rows, uint32_t m_micro, bool pipelined,
                     bool want_last_hidden, std::vector<float>& last_hidden_out,
                     uint32_t& best_id_out, float& best_logit_out, PrefillStats& stats) {
        stats = PrefillStats{};
        const size_t hidden = model_.hidden();
        const uint32_t n_chunks = (total_rows + m_micro - 1u) / m_micro;
        stats.chunks.resize(n_chunks);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            uint32_t pos = c * m_micro;
            uint32_t rows = std::min(m_micro, total_rows - pos);
            stats.chunks[c].chunk_idx = c;
            stats.chunks[c].pos = pos;
            stats.chunks[c].rows = rows;
        }
        const bool need_d2h_last = want_last_hidden || !lm_head_on_device_;
        std::vector<float> last_chunk_host;
        const uint32_t last_rows = stats.chunks.back().rows;
        if (need_d2h_last) last_chunk_host.resize(static_cast<size_t>(last_rows) * hidden);

        const Clock::time_point wall0 = Clock::now();

        if (stages_.size() == 1u) {
            StageRes& s0 = *stages_[0];
            for (uint32_t c = 0; c < n_chunks; ++c) {
                auto& ct = stats.chunks[c];
                const uint64_t xfer = uint64_t{ct.rows} * hidden * sizeof(float);
                std::memcpy(s0.host_buf, emb_all + static_cast<size_t>(ct.pos) * hidden, static_cast<size_t>(xfer));
                Clock::time_point t0 = Clock::now();
                ct.s0_start_ms = ms_between(wall0, t0);
                check_st(s0.vt->h2d_async(s0.stream, s0.act_buf, s0.host_buf, xfer, s0.ev_dma), s0.vt, "s0 h2d");
                check_st(s0.vt->event_wait(s0.ev_dma, kTimeoutNs), s0.vt, "s0 h2d wait");
                Clock::time_point t1 = Clock::now();
                check_st(s0.vt->stage_forward(s0.stage, s0.act_buf, ct.rows, 0u, ct.pos, s0.stream, s0.ev_fwd), s0.vt, "s0 fwd");
                check_st(s0.vt->event_wait(s0.ev_fwd, kTimeoutNs), s0.vt, "s0 fwd wait");
                Clock::time_point t2 = Clock::now();
                if (c + 1u == n_chunks && need_d2h_last) {
                    check_st(s0.vt->d2h_async(s0.stream, s0.host_buf, s0.act_buf, xfer, s0.ev_dma), s0.vt, "s0 d2h");
                    check_st(s0.vt->event_wait(s0.ev_dma, kTimeoutNs), s0.vt, "s0 d2h wait");
                    std::memcpy(last_chunk_host.data(), s0.host_buf, static_cast<size_t>(xfer));
                }
                Clock::time_point t3 = Clock::now();
                ct.s0_end_ms = ms_between(wall0, t3);
                ct.s0_h2d_ms = ms_between(t0, t1);
                ct.s0_fwd_ms = ms_between(t1, t2);
                ct.s0_d2h_ms = ms_between(t2, t3);
            }
        } else if (!pipelined) {
            StageRes& s0 = *stages_[0];
            StageRes& s1 = *stages_[1];
            for (uint32_t c = 0; c < n_chunks; ++c) {
                auto& ct = stats.chunks[c];
                const uint64_t xfer = uint64_t{ct.rows} * hidden * sizeof(float);
                const size_t slot = DoubleBufferedBoundaryRing::slot_for_sequence(c + 1u);
                std::memcpy(s0.host_buf, emb_all + static_cast<size_t>(ct.pos) * hidden, static_cast<size_t>(xfer));
                Clock::time_point t0 = Clock::now();
                ct.s0_start_ms = ms_between(wall0, t0);
                check_st(s0.vt->h2d_async(s0.stream, s0.act_buf, s0.host_buf, xfer, s0.ev_dma), s0.vt, "s0 h2d");
                check_st(s0.vt->event_wait(s0.ev_dma, kTimeoutNs), s0.vt, "s0 h2d wait");
                Clock::time_point t1 = Clock::now();
                check_st(s0.vt->stage_forward(s0.stage, s0.act_buf, ct.rows, 0u, ct.pos, s0.stream, s0.ev_fwd), s0.vt, "s0 fwd");
                check_st(s0.vt->event_wait(s0.ev_fwd, kTimeoutNs), s0.vt, "s0 fwd wait");
                Clock::time_point t2 = Clock::now();
                check_st(s0.vt->d2h_async(s0.stream, ring_->slot_data(slot), s0.act_buf, xfer, ring_->producer_event(slot)), s0.vt, "s0 d2h");
                check_st(s0.vt->event_wait(ring_->producer_event(slot), kTimeoutNs), s0.vt, "s0 d2h wait");
                Clock::time_point t3 = Clock::now();
                ct.s0_end_ms = ms_between(wall0, t3);
                ct.s0_h2d_ms = ms_between(t0, t1);
                ct.s0_fwd_ms = ms_between(t1, t2);
                ct.s0_d2h_ms = ms_between(t2, t3);

                Clock::time_point u0 = Clock::now();
                ct.s1_start_ms = ms_between(wall0, u0);
                check_st(s1.vt->h2d_async(s1.stream, s1.act_buf, ring_->slot_data(slot), xfer, ring_->consumer_event(slot)), s1.vt, "s1 h2d");
                check_st(s1.vt->event_wait(ring_->consumer_event(slot), kTimeoutNs), s1.vt, "s1 h2d wait");
                Clock::time_point u1 = Clock::now();
                check_st(s1.vt->stage_forward(s1.stage, s1.act_buf, ct.rows, 0u, ct.pos, s1.stream, s1.ev_fwd), s1.vt, "s1 fwd");
                check_st(s1.vt->event_wait(s1.ev_fwd, kTimeoutNs), s1.vt, "s1 fwd wait");
                Clock::time_point u2 = Clock::now();
                if (c + 1u == n_chunks && need_d2h_last) {
                    check_st(s1.vt->d2h_async(s1.stream, s1.host_buf, s1.act_buf, xfer, s1.ev_dma), s1.vt, "s1 d2h");
                    check_st(s1.vt->event_wait(s1.ev_dma, kTimeoutNs), s1.vt, "s1 d2h wait");
                    std::memcpy(last_chunk_host.data(), s1.host_buf, static_cast<size_t>(xfer));
                }
                Clock::time_point u3 = Clock::now();
                ct.s1_end_ms = ms_between(wall0, u3);
                ct.s1_h2d_ms = ms_between(u0, u1);
                ct.s1_fwd_ms = ms_between(u1, u2);
                ct.s1_d2h_ms = ms_between(u2, u3);
            }
        } else {
            // True concurrent 2-stage pipeline with double-buffered host-pinned boundary ring.
            StageRes& s0 = *stages_[0];
            StageRes& s1 = *stages_[1];
            std::mutex mu;
            std::condition_variable cv_prod, cv_cons;
            bool slot_full[2] = {false, false};
            uint32_t slot_chunk[2] = {0, 0};
            std::atomic<bool> failed{false};
            std::string err0, err1;

            std::thread t0([&]() {
                try {
                    for (uint32_t c = 0; c < n_chunks && !failed.load(); ++c) {
                        auto& ct = stats.chunks[c];
                        const uint64_t xfer = uint64_t{ct.rows} * hidden * sizeof(float);
                        const size_t slot = c & 1u;
                        std::memcpy(s0.host_buf, emb_all + static_cast<size_t>(ct.pos) * hidden, static_cast<size_t>(xfer));
                        Clock::time_point a0 = Clock::now();
                        ct.s0_start_ms = ms_between(wall0, a0);
                        check_st(s0.vt->h2d_async(s0.stream, s0.act_buf, s0.host_buf, xfer, s0.ev_dma), s0.vt, "pipe s0 h2d");
                        check_st(s0.vt->event_wait(s0.ev_dma, kTimeoutNs), s0.vt, "pipe s0 h2d wait");
                        Clock::time_point a1 = Clock::now();
                        check_st(s0.vt->stage_forward(s0.stage, s0.act_buf, ct.rows, 0u, ct.pos, s0.stream, s0.ev_fwd), s0.vt, "pipe s0 fwd");
                        check_st(s0.vt->event_wait(s0.ev_fwd, kTimeoutNs), s0.vt, "pipe s0 fwd wait");
                        Clock::time_point a2 = Clock::now();
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_prod.wait(lk, [&]() { return !slot_full[slot] || failed.load(); });
                            if (failed.load()) return;
                        }
                        check_st(s0.vt->d2h_async(s0.stream, ring_->slot_data(slot), s0.act_buf, xfer, ring_->producer_event(slot)), s0.vt, "pipe s0 d2h");
                        check_st(s0.vt->event_wait(ring_->producer_event(slot), kTimeoutNs), s0.vt, "pipe s0 d2h wait");
                        Clock::time_point a3 = Clock::now();
                        ct.s0_end_ms = ms_between(wall0, a3);
                        ct.s0_h2d_ms = ms_between(a0, a1);
                        ct.s0_fwd_ms = ms_between(a1, a2);
                        ct.s0_d2h_ms = ms_between(a2, a3);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            slot_chunk[slot] = c;
                            slot_full[slot] = true;
                        }
                        cv_cons.notify_one();
                    }
                } catch (const std::exception& e) {
                    err0 = e.what();
                    failed.store(true);
                    cv_cons.notify_all();
                    cv_prod.notify_all();
                }
            });

            std::thread t1([&]() {
                try {
                    for (uint32_t c = 0; c < n_chunks && !failed.load(); ++c) {
                        const size_t slot = c & 1u;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_cons.wait(lk, [&]() { return (slot_full[slot] && slot_chunk[slot] == c) || failed.load(); });
                            if (failed.load()) return;
                        }
                        auto& ct = stats.chunks[c];
                        const uint64_t xfer = uint64_t{ct.rows} * hidden * sizeof(float);
                        Clock::time_point b0 = Clock::now();
                        ct.s1_start_ms = ms_between(wall0, b0);
                        check_st(s1.vt->h2d_async(s1.stream, s1.act_buf, ring_->slot_data(slot), xfer, ring_->consumer_event(slot)), s1.vt, "pipe s1 h2d");
                        check_st(s1.vt->event_wait(ring_->consumer_event(slot), kTimeoutNs), s1.vt, "pipe s1 h2d wait");
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            slot_full[slot] = false;
                        }
                        cv_prod.notify_one();
                        Clock::time_point b1 = Clock::now();
                        check_st(s1.vt->stage_forward(s1.stage, s1.act_buf, ct.rows, 0u, ct.pos, s1.stream, s1.ev_fwd), s1.vt, "pipe s1 fwd");
                        check_st(s1.vt->event_wait(s1.ev_fwd, kTimeoutNs), s1.vt, "pipe s1 fwd wait");
                        Clock::time_point b2 = Clock::now();
                        if (c + 1u == n_chunks && need_d2h_last) {
                            check_st(s1.vt->d2h_async(s1.stream, s1.host_buf, s1.act_buf, xfer, s1.ev_dma), s1.vt, "pipe s1 d2h");
                            check_st(s1.vt->event_wait(s1.ev_dma, kTimeoutNs), s1.vt, "pipe s1 d2h wait");
                            std::memcpy(last_chunk_host.data(), s1.host_buf, static_cast<size_t>(xfer));
                        }
                        Clock::time_point b3 = Clock::now();
                        ct.s1_end_ms = ms_between(wall0, b3);
                        ct.s1_h2d_ms = ms_between(b0, b1);
                        ct.s1_fwd_ms = ms_between(b1, b2);
                        ct.s1_d2h_ms = ms_between(b2, b3);
                    }
                } catch (const std::exception& e) {
                    err1 = e.what();
                    failed.store(true);
                    cv_cons.notify_all();
                    cv_prod.notify_all();
                }
            });

            t0.join();
            t1.join();
            if (failed.load())
                throw std::runtime_error("PP_PIPE error: s0=" + err0 + " s1=" + err1);
        }

        // lm_head on last micro-batch (reads only row last_rows - 1)
        const Clock::time_point lm0 = Clock::now();
        if (lm_head_on_device_) {
            StageRes& sl = *stages_.back();
            check_st(lm_head_ext_.argmax(sl.stage, sl.act_buf, last_rows, sl.stream, sl.ev_fwd,
                                         &best_id_out, &best_logit_out), sl.vt, "lm_head prefill");
            check_st(sl.vt->event_wait(sl.ev_fwd, kTimeoutNs), sl.vt, "lm_head prefill wait");
        }
        if (need_d2h_last) {
            last_hidden_out.assign(
                last_chunk_host.begin() + static_cast<ptrdiff_t>((last_rows - 1u) * hidden),
                last_chunk_host.begin() + static_cast<ptrdiff_t>(last_rows * hidden));
            model_.final_rmsnorm(last_hidden_out.data());
            if (!lm_head_on_device_) {
                std::string lerr;
                if (!model_.lm_head_argmax(last_hidden_out.data(), best_id_out, best_logit_out, nullptr, &lerr))
                    throw std::runtime_error(lerr);
            }
        }
        const Clock::time_point wall1 = Clock::now();
        stats.lm_head_ms = ms_between(lm0, wall1);
        stats.wall_ms = ms_between(wall0, wall1);
        for (const auto& ct : stats.chunks) {
            stats.s0_sum_ms += ct.s0_fwd_ms;
            stats.s1_sum_ms += ct.s1_fwd_ms;
            stats.s0_h2d_sum_ms += ct.s0_h2d_ms;
            stats.s0_d2h_sum_ms += ct.s0_d2h_ms;
            stats.s1_h2d_sum_ms += ct.s1_h2d_ms;
            stats.s1_d2h_sum_ms += ct.s1_d2h_ms;
            stats.s0_total_sum_ms += ct.s0_h2d_ms + ct.s0_fwd_ms + ct.s0_d2h_ms;
            stats.s1_total_sum_ms += ct.s1_h2d_ms + ct.s1_fwd_ms + ct.s1_d2h_ms;
        }
        double wall_no_lm = std::max(1e-9, stats.wall_ms - stats.lm_head_ms);
        stats.overlap_ratio = (stats.s0_sum_ms + stats.s1_sum_ms) / wall_no_lm;
        stats.overlap_ratio_inc_dma = (stats.s0_total_sum_ms + stats.s1_total_sum_ms) / wall_no_lm;
        stats.tok_s = static_cast<double>(total_rows) / (stats.wall_ms / 1000.0);
    }

    void decode_one(const float* row_in, uint64_t pos, bool want_hidden,
                    std::vector<float>& hidden_out, uint32_t& best_id, float& best_logit,
                    double& s0_ms, double& bnd_ms, double& s1_ms, double& lm_ms, double& tok_ms) {
        const size_t hidden = model_.hidden();
        const uint64_t xfer = hidden * sizeof(float);
        const bool need_d2h = want_hidden || !lm_head_on_device_;
        s0_ms = bnd_ms = s1_ms = lm_ms = 0.0;
        const Clock::time_point t0 = Clock::now();
        if (stages_.size() == 1u) {
            StageRes& s0 = *stages_[0];
            std::memcpy(s0.host_buf, row_in, static_cast<size_t>(xfer));
            check_st(s0.vt->h2d_async(s0.stream, s0.act_buf, s0.host_buf, xfer, s0.ev_dma), s0.vt, "dec s0 h2d");
            check_st(s0.vt->event_wait(s0.ev_dma, kTimeoutNs), s0.vt, "dec s0 h2d wait");
            Clock::time_point f0 = Clock::now();
            check_st(s0.vt->stage_forward(s0.stage, s0.act_buf, 1u, 0u, pos, s0.stream, s0.ev_fwd), s0.vt, "dec s0 fwd");
            check_st(s0.vt->event_wait(s0.ev_fwd, kTimeoutNs), s0.vt, "dec s0 fwd wait");
            s0_ms = ms_between(f0, Clock::now());
            if (need_d2h) {
                hidden_out.resize(hidden);
                check_st(s0.vt->d2h_async(s0.stream, s0.host_buf, s0.act_buf, xfer, s0.ev_dma), s0.vt, "dec s0 d2h");
                check_st(s0.vt->event_wait(s0.ev_dma, kTimeoutNs), s0.vt, "dec s0 d2h wait");
                std::memcpy(hidden_out.data(), s0.host_buf, static_cast<size_t>(xfer));
            }
        } else {
            StageRes& s0 = *stages_[0];
            StageRes& s1 = *stages_[1];
            const size_t slot = static_cast<size_t>(pos & 1u);
            std::memcpy(s0.host_buf, row_in, static_cast<size_t>(xfer));
            check_st(s0.vt->h2d_async(s0.stream, s0.act_buf, s0.host_buf, xfer, s0.ev_dma), s0.vt, "dec s0 h2d");
            check_st(s0.vt->event_wait(s0.ev_dma, kTimeoutNs), s0.vt, "dec s0 h2d wait");
            Clock::time_point f0 = Clock::now();
            check_st(s0.vt->stage_forward(s0.stage, s0.act_buf, 1u, 0u, pos, s0.stream, s0.ev_fwd), s0.vt, "dec s0 fwd");
            check_st(s0.vt->event_wait(s0.ev_fwd, kTimeoutNs), s0.vt, "dec s0 fwd wait");
            Clock::time_point f1 = Clock::now();
            s0_ms = ms_between(f0, f1);
            check_st(s0.vt->d2h_async(s0.stream, ring_->slot_data(slot), s0.act_buf, xfer, ring_->producer_event(slot)), s0.vt, "dec bnd d2h");
            check_st(s0.vt->event_wait(ring_->producer_event(slot), kTimeoutNs), s0.vt, "dec bnd d2h wait");
            check_st(s1.vt->h2d_async(s1.stream, s1.act_buf, ring_->slot_data(slot), xfer, ring_->consumer_event(slot)), s1.vt, "dec bnd h2d");
            check_st(s1.vt->event_wait(ring_->consumer_event(slot), kTimeoutNs), s1.vt, "dec bnd h2d wait");
            Clock::time_point f2 = Clock::now();
            bnd_ms = ms_between(f1, f2);
            check_st(s1.vt->stage_forward(s1.stage, s1.act_buf, 1u, 0u, pos, s1.stream, s1.ev_fwd), s1.vt, "dec s1 fwd");
            check_st(s1.vt->event_wait(s1.ev_fwd, kTimeoutNs), s1.vt, "dec s1 fwd wait");
            s1_ms = ms_between(f2, Clock::now());
            if (need_d2h) {
                hidden_out.resize(hidden);
                check_st(s1.vt->d2h_async(s1.stream, s1.host_buf, s1.act_buf, xfer, s1.ev_dma), s1.vt, "dec s1 d2h");
                check_st(s1.vt->event_wait(s1.ev_dma, kTimeoutNs), s1.vt, "dec s1 d2h wait");
                std::memcpy(hidden_out.data(), s1.host_buf, static_cast<size_t>(xfer));
            }
        }
        Clock::time_point l0 = Clock::now();
        if (lm_head_on_device_) {
            StageRes& sl = *stages_.back();
            check_st(lm_head_ext_.argmax(sl.stage, sl.act_buf, 1u, sl.stream, sl.ev_fwd, &best_id, &best_logit),
                     sl.vt, "dec lm_head");
            check_st(sl.vt->event_wait(sl.ev_fwd, kTimeoutNs), sl.vt, "dec lm_head wait");
        }
        Clock::time_point l1 = Clock::now();
        if (need_d2h) {
            model_.final_rmsnorm(hidden_out.data());
            if (!lm_head_on_device_) {
                std::string lerr;
                if (!model_.lm_head_argmax(hidden_out.data(), best_id, best_logit, nullptr, &lerr))
                    throw std::runtime_error(lerr);
                l1 = Clock::now();
            }
        }
        lm_ms = ms_between(l0, l1);
        tok_ms = ms_between(t0, l1);
    }

private:
    const GgufHybridLoader& model_;
    std::vector<StageSpec> specs_;
    uint32_t ctx_, max_chunk_rows_;
    ArcDType kv_dtype_;
    bool host_lm_head_, lm_head_on_device_ = false;
    IkcLmHeadV1 lm_head_ext_{};
    uint64_t act_bytes_ = 0;
    bool opened_ = false, quarantined_ = false, teardown_done_ = false, teardown_ok_ = false;
    std::vector<std::unique_ptr<StageRes>> stages_;
    std::unique_ptr<DoubleBufferedBoundaryRing> ring_;
};

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (den == 0.0) return num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(num) / std::sqrt(den);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

GenOut execute_session(const GgufHybridLoader& model, const Options& opts,
                       const std::vector<StageSpec>& specs,
                       const std::vector<int32_t>& prompt_ids,
                       uint32_t m_micro, bool pipelined, bool collect_hidden,
                       ArcDType kv_dtype) {
    GenOut g;
    const uint32_t max_chunk = std::min(m_micro, static_cast<uint32_t>(prompt_ids.size()));
    PipeSession sess(model, specs, opts.ctx, max_chunk, kv_dtype, opts.host_lm_head);
    sess.open();
    g.lm_head_on_device = sess.lm_head_on_device();

    std::vector<float> emb = model.embed_tokens(prompt_ids);
    uint32_t best_id = 0;
    float best_logit = 0.0f;
    sess.run_prefill(emb.data(), static_cast<uint32_t>(prompt_ids.size()), m_micro, pipelined,
                     collect_hidden, g.prefill_last_hidden, best_id, best_logit, g.prefill);
    g.tokens.push_back(static_cast<int32_t>(best_id));
    if (collect_hidden) g.step_hiddens.push_back(g.prefill_last_hidden);

    if (!opts.skip_decode && opts.max_tokens > 1u) {
        std::vector<float> row_in(model.hidden()), h_out;
        for (uint32_t step = 0; g.tokens.size() < opts.max_tokens; ++step) {
            uint64_t pos = static_cast<uint64_t>(prompt_ids.size()) + step;
            model.embed_tokens(std::vector<int32_t>{g.tokens.back()}, row_in.data());
            double s0m, bm, s1m, lmm, tm;
            sess.decode_one(row_in.data(), pos, collect_hidden, h_out, best_id, best_logit,
                            s0m, bm, s1m, lmm, tm);
            g.tokens.push_back(static_cast<int32_t>(best_id));
            if (collect_hidden) g.step_hiddens.push_back(h_out);
            g.s0_dec_ms.push_back(s0m);
            g.bnd_dec_ms.push_back(bm);
            g.s1_dec_ms.push_back(s1m);
            g.lm_dec_ms.push_back(lmm);
            g.decode_tok_ms.push_back(tm);
        }
    }
    if (collect_hidden && g.lm_head_on_device && !opts.skip_host_lm_check) {
        for (size_t k = 0; k < std::min(g.step_hiddens.size(), g.tokens.size()); ++k) {
            uint32_t hid = 0; float hl = 0.0f; std::string herr;
            if (model.lm_head_argmax(g.step_hiddens[k].data(), hid, hl, nullptr, &herr)) {
                ++g.lm_host_total;
                if (static_cast<int32_t>(hid) == g.tokens[k]) ++g.lm_host_matches;
            }
        }
    }
    if (!sess.teardown()) throw std::runtime_error("session teardown failed");
    return g;
}

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(8) << v;
    return os.str();
}

std::string jids(const std::vector<int32_t>& ids) {
    std::string s = "[";
    for (size_t i = 0; i < ids.size(); ++i) { if (i) s += ","; s += std::to_string(ids[i]); }
    return s + "]";
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options opts = parse_args(argc, argv);
        ArcDType kv_dtype = (opts.kv == "fp16") ? ARC_DT_FP16 : ARC_DT_BF16;

        GgufHybridLoader model;
        model.load(opts.model);

        std::vector<int32_t> prompt_ids;
        if (!opts.prompt_ids_file.empty()) {
            std::ifstream pf(opts.prompt_ids_file);
            if (!pf) throw std::runtime_error("cannot open prompt-ids-file: " + opts.prompt_ids_file);
            std::string tok;
            while (pf >> tok) {
                for (char& ch : tok) if (ch == ',') ch = ' ';
                std::istringstream iss(tok);
                int64_t val = 0;
                while (iss >> val) {
                    if (val < 0 || val > INT32_MAX) throw std::runtime_error("invalid token id in prompt-ids-file");
                    prompt_ids.push_back(static_cast<int32_t>(val));
                }
            }
            if (prompt_ids.empty()) throw std::runtime_error("prompt-ids-file is empty");
            opts.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        } else {
            std::vector<int32_t> seed_ids = model.encode(opts.prompt_seed, false);
            if (seed_ids.empty()) throw std::runtime_error("seed prompt tokenized to 0 tokens");
            prompt_ids.reserve(opts.prompt_tokens);
            while (prompt_ids.size() < opts.prompt_tokens) {
                for (int32_t id : seed_ids) {
                    prompt_ids.push_back(id);
                    if (prompt_ids.size() == opts.prompt_tokens) break;
                }
            }
        }
        if (opts.m_micro == 0) opts.m_micro = opts.prompt_tokens;
        if (!opts.ctx_explicit || opts.ctx == 0) opts.ctx = opts.prompt_tokens + opts.max_tokens + 64u;
        if (opts.prompt_tokens + opts.max_tokens > opts.ctx)
            throw std::runtime_error("prompt_tokens + max_tokens > ctx");

        PluginRegistry reg0, reg1;
        std::string perr;
        if (!reg0.load_plugin(opts.plugin0, perr))
            throw std::runtime_error("load plugin0 failed: " + perr);
        auto devs0 = reg0.probe_devices(&perr);
        if (opts.device0 >= devs0.size()) throw std::runtime_error("device0 out of range");

        std::vector<arcane::hybrid::EnumeratedDevice> devs1;
        if (opts.mode != "solo") {
            if (opts.plugin1.empty()) throw std::runtime_error("--plugin1 required for serial/pipe");
            if (!reg1.load_plugin(opts.plugin1, perr))
                throw std::runtime_error("load plugin1 failed: " + perr);
            devs1 = reg1.probe_devices(&perr);
            if (opts.device1 >= devs1.size()) throw std::runtime_error("device1 out of range");
        }

        std::vector<StageSpec> specs;
        if (opts.mode == "solo") {
            specs.push_back(StageSpec{reg0.table(0), devs0[opts.device0].device_index,
                                      0u, model.n_layers(), "solo_dev0", devs0[opts.device0].library});
        } else {
            if (opts.split_layers == 0 || opts.split_layers >= model.n_layers())
                throw std::runtime_error("--split-layers must be in [1, n_layers-1]");
            if (!opts.reverse_order) {
                specs.push_back(StageSpec{reg0.table(0), devs0[opts.device0].device_index,
                                          0u, opts.split_layers, "s0_dev0", devs0[opts.device0].library});
                specs.push_back(StageSpec{reg1.table(0), devs1[opts.device1].device_index,
                                          opts.split_layers, model.n_layers(), "s1_dev1", devs1[opts.device1].library});
            } else {
                specs.push_back(StageSpec{reg1.table(0), devs1[opts.device1].device_index,
                                          0u, opts.split_layers, "s0_dev1", devs1[opts.device1].library});
                specs.push_back(StageSpec{reg0.table(0), devs0[opts.device0].device_index,
                                          opts.split_layers, model.n_layers(), "s1_dev0", devs0[opts.device0].library});
            }
        }

        std::printf("MODEL=%s layers=%u H=%u mode=%s split=%u rev=%d M=%u m_micro=%u ctx=%u max_tok=%u\n",
                    model.model_name().c_str(), model.n_layers(), model.hidden(),
                    opts.mode.c_str(), opts.split_layers, opts.reverse_order ? 1 : 0,
                    opts.prompt_tokens, opts.m_micro, opts.ctx, opts.max_tokens);
        std::printf("DEV0=%s DEV1=%s\n",
                    devs0[opts.device0].info.name ? devs0[opts.device0].info.name : "",
                    devs1.empty() ? "none" : (devs1[opts.device1].info.name ? devs1[opts.device1].info.name : ""));

        GenOut run = execute_session(model, opts, specs, prompt_ids, opts.m_micro,
                                     opts.mode == "pipe", opts.verify_solo_b70, kv_dtype);

        uint64_t matched = 0, total = 0;
        double rl2 = 0.0, mabs = 0.0, max_rl2 = 0.0;
        bool exact = false;
        GenOut ref;
        if (opts.verify_solo_b70) {
            std::vector<StageSpec> rspec = {
                StageSpec{reg0.table(0), devs0[opts.device0].device_index,
                          0u, model.n_layers(), "ref_b70", devs0[opts.device0].library}
            };
            ref = execute_session(model, opts, rspec, prompt_ids, opts.m_micro, false, true, kv_dtype);
            total = run.tokens.size();
            for (size_t i = 0; i < std::min(run.tokens.size(), ref.tokens.size()); ++i)
                if (run.tokens[i] == ref.tokens[i]) ++matched;
            exact = (run.tokens == ref.tokens);
            rl2 = rel_l2(run.prefill_last_hidden, ref.prefill_last_hidden);
            mabs = max_abs_diff(run.prefill_last_hidden, ref.prefill_last_hidden);
            max_rl2 = rl2;
            for (size_t k = 0; k < std::min(run.step_hiddens.size(), ref.step_hiddens.size()); ++k)
                max_rl2 = std::max(max_rl2, rel_l2(run.step_hiddens[k], ref.step_hiddens[k]));
        }

        double dec_med = median_of(run.decode_tok_ms);
        double dec_tok_s = dec_med > 0.0 ? 1000.0 / dec_med : 0.0;
        double dec_total_ms = 0.0;
        for (double v : run.decode_tok_ms) dec_total_ms += v;
        double dec_mean_ms = run.decode_tok_ms.empty() ? 0.0 : dec_total_ms / static_cast<double>(run.decode_tok_ms.size());
        double dec_tok_s_mean = dec_mean_ms > 0.0 ? 1000.0 / dec_mean_ms : 0.0;
        double e2e_wall_ms = run.prefill.wall_ms + dec_total_ms;
        double ref_dec_med = opts.verify_solo_b70 ? median_of(ref.decode_tok_ms) : 0.0;
        double ref_dec_tok_s = ref_dec_med > 0.0 ? 1000.0 / ref_dec_med : 0.0;
        double ref_dec_total_ms = 0.0;
        if (opts.verify_solo_b70) for (double v : ref.decode_tok_ms) ref_dec_total_ms += v;
        double ref_dec_mean_ms = (opts.verify_solo_b70 && !ref.decode_tok_ms.empty()) ? ref_dec_total_ms / static_cast<double>(ref.decode_tok_ms.size()) : 0.0;
        double ref_dec_tok_s_mean = ref_dec_mean_ms > 0.0 ? 1000.0 / ref_dec_mean_ms : 0.0;
        double ref_e2e_wall_ms = opts.verify_solo_b70 ? (ref.prefill.wall_ms + ref_dec_total_ms) : 0.0;

        std::ostringstream js;
        js << "{\n"
           << "  \"model\": \"" << model.model_name() << "\",\n"
           << "  \"mode\": \"" << opts.mode << "\",\n"
           << "  \"split_layers\": " << opts.split_layers << ",\n"
           << "  \"reverse_order\": " << (opts.reverse_order ? "true" : "false") << ",\n"
           << "  \"prompt_tokens\": " << opts.prompt_tokens << ",\n"
           << "  \"m_micro\": " << opts.m_micro << ",\n"
           << "  \"ctx\": " << opts.ctx << ",\n"
           << "  \"max_tokens\": " << opts.max_tokens << ",\n"
           << "  \"n_chunks\": " << run.prefill.chunks.size() << ",\n"
           << "  \"ttft_ms\": " << jnum(run.prefill.wall_ms) << ",\n"
           << "  \"prefill_wall_ms\": " << jnum(run.prefill.wall_ms) << ",\n"
           << "  \"prefill_tok_s\": " << jnum(run.prefill.tok_s) << ",\n"
           << "  \"decode_total_ms\": " << jnum(dec_total_ms) << ",\n"
           << "  \"decode_mean_ms_per_tok\": " << jnum(dec_mean_ms) << ",\n"
           << "  \"decode_tok_s_mean\": " << jnum(dec_tok_s_mean) << ",\n"
           << "  \"e2e_wall_ms\": " << jnum(e2e_wall_ms) << ",\n"
           << "  \"prefill_s0_fwd_sum_ms\": " << jnum(run.prefill.s0_sum_ms) << ",\n"
           << "  \"prefill_s1_fwd_sum_ms\": " << jnum(run.prefill.s1_sum_ms) << ",\n"
           << "  \"prefill_s0_h2d_sum_ms\": " << jnum(run.prefill.s0_h2d_sum_ms) << ",\n"
           << "  \"prefill_s0_d2h_sum_ms\": " << jnum(run.prefill.s0_d2h_sum_ms) << ",\n"
           << "  \"prefill_s1_h2d_sum_ms\": " << jnum(run.prefill.s1_h2d_sum_ms) << ",\n"
           << "  \"prefill_s1_d2h_sum_ms\": " << jnum(run.prefill.s1_d2h_sum_ms) << ",\n"
           << "  \"prefill_s0_total_sum_ms\": " << jnum(run.prefill.s0_total_sum_ms) << ",\n"
           << "  \"prefill_s1_total_sum_ms\": " << jnum(run.prefill.s1_total_sum_ms) << ",\n"
           << "  \"prefill_lm_head_ms\": " << jnum(run.prefill.lm_head_ms) << ",\n"
           << "  \"overlap_efficiency_fwd\": " << jnum(run.prefill.overlap_ratio) << ",\n"
           << "  \"overlap_efficiency_total\": " << jnum(run.prefill.overlap_ratio_inc_dma) << ",\n"
           << "  \"decode_ms_per_tok_median\": " << jnum(dec_med) << ",\n"
           << "  \"decode_tok_s\": " << jnum(dec_tok_s) << ",\n"
           << "  \"decode_s0_ms_median\": " << jnum(median_of(run.s0_dec_ms)) << ",\n"
           << "  \"decode_bnd_ms_median\": " << jnum(median_of(run.bnd_dec_ms)) << ",\n"
           << "  \"decode_s1_ms_median\": " << jnum(median_of(run.s1_dec_ms)) << ",\n"
           << "  \"decode_lm_ms_median\": " << jnum(median_of(run.lm_dec_ms)) << ",\n"
           << "  \"lm_head_on_device\": " << (run.lm_head_on_device ? "true" : "false") << ",\n"
           << "  \"generated_ids\": " << jids(run.tokens) << ",\n"
           << "  \"verify_solo_b70\": " << (opts.verify_solo_b70 ? "true" : "false") << ",\n"
           << "  \"matched_tokens\": " << matched << ",\n"
           << "  \"total_tokens\": " << total << ",\n"
           << "  \"exact_token_match\": " << (exact ? "true" : "false") << ",\n"
           << "  \"rel_L2\": " << jnum(rl2) << ",\n"
           << "  \"max_abs\": " << jnum(mabs) << ",\n"
           << "  \"max_rel_L2\": " << jnum(max_rl2) << ",\n"
           << "  \"lm_head_host_matches\": " << run.lm_host_matches << ",\n"
           << "  \"lm_head_host_total\": " << run.lm_host_total << ",\n"
           << "  \"ref_ttft_ms\": " << jnum(opts.verify_solo_b70 ? ref.prefill.wall_ms : 0.0) << ",\n"
           << "  \"ref_prefill_wall_ms\": " << jnum(opts.verify_solo_b70 ? ref.prefill.wall_ms : 0.0) << ",\n"
           << "  \"ref_prefill_tok_s\": " << jnum(opts.verify_solo_b70 ? ref.prefill.tok_s : 0.0) << ",\n"
           << "  \"ref_decode_ms_per_tok_median\": " << jnum(ref_dec_med) << ",\n"
           << "  \"ref_decode_tok_s\": " << jnum(ref_dec_tok_s) << ",\n"
           << "  \"ref_decode_total_ms\": " << jnum(ref_dec_total_ms) << ",\n"
           << "  \"ref_decode_mean_ms_per_tok\": " << jnum(ref_dec_mean_ms) << ",\n"
           << "  \"ref_decode_tok_s_mean\": " << jnum(ref_dec_tok_s_mean) << ",\n"
           << "  \"ref_e2e_wall_ms\": " << jnum(ref_e2e_wall_ms) << ",\n"
           << "  \"ref_generated_ids\": " << (opts.verify_solo_b70 ? jids(ref.tokens) : "[]") << ",\n"
           << "  \"chunks\": [\n";
        for (size_t i = 0; i < run.prefill.chunks.size(); ++i) {
            const auto& ct = run.prefill.chunks[i];
            js << "    {\"c\":" << ct.chunk_idx << ",\"pos\":" << ct.pos << ",\"rows\":" << ct.rows
               << ",\"s0\":[" << jnum(ct.s0_start_ms) << "," << jnum(ct.s0_end_ms) << "]"
               << ",\"s0_fwd\":" << jnum(ct.s0_fwd_ms) << ",\"s0_h2d\":" << jnum(ct.s0_h2d_ms) << ",\"s0_d2h\":" << jnum(ct.s0_d2h_ms)
               << ",\"s1\":[" << jnum(ct.s1_start_ms) << "," << jnum(ct.s1_end_ms) << "]"
               << ",\"s1_fwd\":" << jnum(ct.s1_fwd_ms) << ",\"s1_h2d\":" << jnum(ct.s1_h2d_ms) << ",\"s1_d2h\":" << jnum(ct.s1_d2h_ms)
               << "}" << (i + 1 < run.prefill.chunks.size() ? "," : "") << "\n";
        }
        js << "  ]\n}\n";

        std::printf("PREFILL wall=%.2f ms (%.2f tok/s) s0_fwd=%.2f s1_fwd=%.2f s0_dma=%.2f/%.2f s1_dma=%.2f/%.2f lm=%.2f ovlp_fwd=%.3fx ovlp_tot=%.3fx\n",
                    run.prefill.wall_ms, run.prefill.tok_s,
                    run.prefill.s0_sum_ms, run.prefill.s1_sum_ms,
                    run.prefill.s0_h2d_sum_ms, run.prefill.s0_d2h_sum_ms,
                    run.prefill.s1_h2d_sum_ms, run.prefill.s1_d2h_sum_ms,
                    run.prefill.lm_head_ms, run.prefill.overlap_ratio, run.prefill.overlap_ratio_inc_dma);
        if (!opts.skip_decode)
            std::printf("DECODE med=%.3f ms/tok (%.2f tok/s) s0=%.3f bnd=%.3f s1=%.3f lm=%.3f\n",
                        dec_med, dec_tok_s, median_of(run.s0_dec_ms), median_of(run.bnd_dec_ms),
                        median_of(run.s1_dec_ms), median_of(run.lm_dec_ms));
        if (opts.verify_solo_b70)
            std::printf("PARITY matched=%llu/%llu exact=%d rel_L2=%.3e max_abs=%.3e max_rel_L2=%.3e lm_host=%llu/%llu ref_wall=%.2f ms (%.2f tok/s)\n",
                        static_cast<unsigned long long>(matched), static_cast<unsigned long long>(total),
                        exact ? 1 : 0, rl2, mabs, max_rl2,
                        static_cast<unsigned long long>(run.lm_host_matches),
                        static_cast<unsigned long long>(run.lm_host_total),
                        ref.prefill.wall_ms, ref.prefill.tok_s);

        if (!opts.json_out.empty()) {
            std::ofstream f(opts.json_out, std::ios::out | std::ios::trunc | std::ios::binary);
            if (!f) throw std::runtime_error("cannot write " + opts.json_out);
            f << js.str();
        }
        devs1.clear();
        devs0.clear();
        reg1.unload_all();
        reg0.unload_all();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
