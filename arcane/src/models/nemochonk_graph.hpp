#pragma once
// nemochonk_graph.hpp — NemoChonk-Nano-95B-A7B-Preview on one card (Wave-NC1, Wave-NC2).
//
// 40 blocks on three hyper-connection streams. The mixer is a GDP layer (r = 3, 24 heads of 128 x 64 recurrent state) or,
// every 4th-5th block, NoPE multi-query attention whose keys DSA narrows to the best 2048 once the sequence is longer. The
// feed-forward part is absent, dense, or a latent MoE (512 experts, 10 used) whose shortcut input is read from the streams
// BEFORE the mixer writes them.
//
// Memory: every F32 / Q8_0 tensor (5.07 GiB) is on the card. The MXFP4 expert banks (44.6 GiB) stay in this graph's own
// file mapping. The rest of the card is an expert cache in the xetile16 layout (ExpertSlru, about half of the 14,336
// experts); a missing expert is copied into one half of a device staging buffer and repacked into its slot. No pinned or USM
// host memory (include/README.md).
//
// A MoE step routes on the shortcut, so its experts are known before the mixer has run: the host queues mixer and shared
// expert first, reads the ids on the copy queue and copies the missing experts while the card is busy. Every expert kernel
// gives the bits of the scalar definition, whether its weights come from the cache or from staging.
//
// Environment, read once by the constructor (0 is the Wave-NC1 behaviour). Any other value is an error:
//   B70_NEMOCHONK_VRAM_EXPERTS_MIB  auto | 0 | MiB   size of the expert cache (auto leaves 2,560 MiB of the card free)
//   B70_NEMOCHONK_XETILE16          1 | 0            cached experts in the tile layout, or in the file layout
//   B70_NEMOCHONK_PREFETCH          1 | 0            route before the mixer, copy on a second queue
//   B70_NEMOCHONK_DIRECT_DMA        1 | 0            copy straight from the memory of prewarm=ram, or through host staging.
//                                                    Unset: 1 with prewarm=ram, else 0. 1 never falls back to a mapping
//   B70_NEMOCHONK_ADVISE            1 | 0            ask for an expert's pages the first time it is needed, or never
//   B70_NEMOCHONK_PREWARM           0 | mmap | ram   read the banks ahead in the background, or into memory while loading
//   B70_NEMOCHONK_STAGE_MB          192 (8..4096)    device staging, both halves
//
// Lossless runs every projection in VerifyScope, so a row's arithmetic does not depend on the chunk it arrives in.
// No prefix cache yet: supports_host_prefill() stays false, so no recurrent state is ever restored half-way.

#include "model_sampling.hpp"
#include "device.hpp"
#include "xe2_gemv.hpp"
#include "nemochonk_ops.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70 {

class NemoChonkGraph final : public ModelGraph {
public:
    static constexpr int kMaxChunk = 64;
    static constexpr int kMaxCtx = 2097152;

    NemoChonkGraph(const GGUFFile& gguf, int card, int ctx_limit) : cfg(gguf.cfg), opt(Options::from_env()) {
        validate_metadata(gguf);
        load(gguf, /*upload=*/false);   // names, shapes and types of every tensor, before a device is opened
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (max_ctx <= 0 || max_ctx > kMaxCtx)
            throw std::invalid_argument("NemoChonk: context length must be 1.." + std::to_string(kMaxCtx) + " (got " +
                                        std::to_string(max_ctx) + ")");

        const auto gpus = enumerate_intel_gpus();
        if (card < 0 || card >= static_cast<int>(gpus.size()))
            throw std::runtime_error("Invalid NemoChonk GPU card index " + std::to_string(card));
        dev = std::make_unique<DeviceContext>(gpus[card], card);
        apply_vram_cap_from_env(*dev, 0, 1);   // B70_VRAM_CAP_MIB. Before any sizing or allocation.
        if (opt.prefetch) copy_q.emplace(make_bcs_copy_queue(*dev, dev->prof_enabled));
        dev->allocs.reserve(gguf.tensors.size() + 64);
        load(gguf, /*upload=*/true);
        alloc_state();
        alloc_scratch();
        alloc_expert_cache();
        if (!opt.direct_dma) pool.emplace(kCopyWorkers);
        reset();
        prewarm();
        const char* prewarm_name[] = {"0", "mmap", "ram"};
        std::fprintf(stderr,
                     "[nemochonk] card %d: %.2f GiB on the card, %.2f GiB of MXFP4 experts in host RAM, staging 2 x %d "
                     "experts (%.0f MiB), kv=f16 xetile16=%d prefetch=%d direct_dma=%d cache_slots=%d\n",
                     card, double(dev->total_vram_bytes) / double(1u << 30), double(host_expert_bytes) / double(1u << 30),
                     half_slots, 2.0 * half_slots * double(nemochonk::kExpertBytes) / double(1u << 20), int(opt.xetile16),
                     int(opt.prefetch), int(opt.direct_dma), cache.slots());
        std::fprintf(stderr,
                     "[nemochonk] expert cache: %.0f MiB, %.1f%% of the experts, advise=%d prewarm=%s\n",
                     double(cache.slots()) * double(nemochonk::kExpertBytes) / double(1u << 20),
                     100.0 * cache.slots() / double(nemochonk::ExpertSlru::kMaxSlots), int(opt.advise),
                     prewarm_name[int(opt.prewarm)]);
    }

    ~NemoChonkGraph() override {
        prewarm_thread = {};   // stops and joins
        if (!dev) return;
        drain_both();   // an error has nowhere to go from here
        try {
            release_sampler_scratch();
            prof_pf.report(stderr);
            prof_dec.report(stderr);
        } catch (...) {}
        const auto& st = cache.stats();
        const uint64_t lookups = st.hits + st.misses;
        if (lookups > 0 && (cache.slots() > 0 || prof_dec.on))
            std::fprintf(stderr,
                         "[nemochonk] expert cache: slots=%d resident=%d hits=%llu misses=%llu evictions=%llu overflow=%llu "
                         "hit_rate=%.2f%% pcie_h2d_MiB=%.1f\n",
                         cache.slots(), cache.resident(), (unsigned long long)st.hits, (unsigned long long)st.misses,
                         (unsigned long long)st.evictions, (unsigned long long)st.overflow,
                         100.0 * double(st.hits) / double(lookups), double(h2d_bytes) / double(1u << 20));
    }

    bool supports_sampling() const override { return true; }
    bool supports_json_schema() const override { return true; }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override { return dev->total_vram_bytes; }
    int max_prefill_chunk() const override { return kMaxChunk; }
    bool set_quality_mode(int mode, int, float) override {
        if (mode != 0 && mode != 1) return false;
        lossless = mode == 0;
        return true;
    }

    void reset() override {
        broken = true;   // until the state is known to be zero
        drain();         // a failed step may have left copies behind
        half_copied = {};   // and no later copy may depend on its events
        half_read = {};
        ids_ready = sycl::event{};
        next_half = 0;
        if (cache_unsure) {   // slots assigned by a failed step were perhaps never filled. Otherwise the weights stay
            cache.clear();
            cache_unsure = false;
        }
        if (state_elems > 0) dev->q.memset(d_state, 0, state_elems * sizeof(float));
        if (conv_elems > 0) dev->q.memset(d_conv_state, 0, conv_elems * sizeof(float));
        dev->q.wait_and_throw();
        cur_pos = 0;
        broken = false;
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (!tokens || M < 1 || M > kMaxChunk) throw std::invalid_argument("NemoChonk: chunk must hold 1..64 tokens");
        if (M > max_ctx - cur_pos)
            throw std::runtime_error("NemoChonk: context limit " + std::to_string(max_ctx) + " exceeded");
        for (int m = 0; m < M; ++m)
            if (tokens[m] < 0 || tokens[m] >= cfg.vocab_size) throw std::invalid_argument("NemoChonk: token id out of range");
        if (json_engine_ && json_engine_->stopped()) return -1;
        // The recurrent state advances block by block, so a step that failed half-way cannot be repeated.
        if (broken) throw std::runtime_error("NemoChonk: the last step failed; reset the sequence first");
        broken = true;
        int32_t next = -1;   // outlives the guard: a copy into it may be pending when a step fails
        DrainOnError guard(*this);
        VerifyScope scope(lossless);
        sycl::queue& q = dev->q;
        const ProfStep step(*this, M);

        q.memcpy(d_tokens, tokens, sizeof(int32_t) * size_t(M)).wait_and_throw();   // the caller may reuse its buffer
        {
            ScopedProfSink sink(prof, "embed");
            launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tokens, d_cur, M, nemochonk::kEmbd, 1.0f);
        }
        {
            ScopedProfSink sink(prof, "hc");
            prof_emit(nemochonk::launch_hc_init(q, d_cur, d_streams, M, nemochonk::kEmbd));
        }
        for (const Layer& L : layers) run_block(L, M);

        if (compute_logits) {
            const float* last = d_streams + size_t(M - 1) * nemochonk::kStreams * nemochonk::kEmbd;
            ScopedProfSink sink(prof, "head");
            prof_emit(nemochonk::launch_hc_read_norm(q, last, hc_head_read, output_norm, d_cur, 1, nemochonk::kEmbd,
                                                     nemochonk::kRmsEps));
            gemm(output, d_cur, d_logits, 1);
            if (logits_selection_active()) {
                next = sample_last_row_1rank(q, d_logits, cfg.vocab_size, cur_pos + M);
            } else {
                launch_argmax(q, d_logits, cfg.vocab_size, d_argmax);
                q.memcpy(&next, d_argmax, sizeof(next)).wait_and_throw();
            }
        }
        drain();
        guard.armed = false;
        cur_pos += M;
        cache_unsure = false;
        broken = false;
        return next;
    }

private:
    enum class Prewarm { Off, Mmap, Ram };
    struct Options {
        std::optional<size_t> vram_experts_mib;   // unset: auto
        bool xetile16 = true, prefetch = true, advise = true;
        bool direct_dma = false, direct_dma_set = false;   // unset: follows prewarm=ram
        Prewarm prewarm = Prewarm::Off;
        size_t stage_mb = 192;

        static Options from_env() {
            Options o;
            const auto text = [](const char* name) {
                const char* v = std::getenv(name);
                return std::string(v ? v : "");
            };
            const auto bad = [](const char* name, const std::string& v, const char* want) {
                return std::invalid_argument(std::string(name) + " must be " + want + " (got '" + v + "')");
            };
            // The whole text as a decimal number in [lo, hi], or an error.
            const auto number = [&](const char* name, const std::string& v, size_t lo, size_t hi, const char* want) {
                size_t n = 0;
                const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
                if (ec != std::errc{} || end != v.data() + v.size() || n < lo || n > hi) throw bad(name, v, want);
                return n;
            };
            const auto flag = [&](const char* name, bool unset) {
                const std::string v = text(name);
                return v.empty() ? unset : number(name, v, 0, 1, "0 or 1") == 1;
            };
            if (const std::string v = text("B70_NEMOCHONK_VRAM_EXPERTS_MIB"); !v.empty() && v != "auto")
                o.vram_experts_mib = number("B70_NEMOCHONK_VRAM_EXPERTS_MIB", v, 0, size_t(1) << 30, "auto, 0 or a number of MiB");
            if (const std::string v = text("B70_NEMOCHONK_PREWARM"); v == "mmap") o.prewarm = Prewarm::Mmap;
            else if (v == "ram") o.prewarm = Prewarm::Ram;
            else if (!v.empty() && v != "0") throw bad("B70_NEMOCHONK_PREWARM", v, "0, mmap or ram");
            o.xetile16 = flag("B70_NEMOCHONK_XETILE16", o.xetile16);
            o.prefetch = flag("B70_NEMOCHONK_PREFETCH", o.prefetch);
            o.direct_dma_set = !text("B70_NEMOCHONK_DIRECT_DMA").empty();
            o.direct_dma = flag("B70_NEMOCHONK_DIRECT_DMA", o.prewarm == Prewarm::Ram);
            o.advise = flag("B70_NEMOCHONK_ADVISE", o.advise);
            if (const std::string v = text("B70_NEMOCHONK_STAGE_MB"); !v.empty())
                o.stage_mb = number("B70_NEMOCHONK_STAGE_MB", v, 8, 4096, "8 to 4096");
            if (o.direct_dma && o.prewarm != Prewarm::Ram)
                throw std::invalid_argument(
                    "B70_NEMOCHONK_DIRECT_DMA=1 requires B70_NEMOCHONK_PREWARM=ram (file-backed mmap triggers Xe BCS CAT errors)");
            return o;
        }
    };

    // Threads that sleep until run() hands them tasks. Joined by the jthread destructors.
    class WorkerPool {
    public:
        explicit WorkerPool(int n) {
            for (int i = 0; i < n; ++i) threads.emplace_back([this](std::stop_token stop) { work(stop); });
        }
        // task(0) .. task(n - 1), each once, in any order; returns when all are done. If tasks throw, the
        // others still run and the first exception comes out here.
        template <class F> void run(size_t n, F&& task) {
            if (n == 0) return;
            std::unique_lock lock(mu);
            call = [](void* f, size_t i) { (*static_cast<std::remove_reference_t<F>*>(f))(i); };
            arg = &task;
            next = 0;
            count = left = n;
            wake.notify_all();
            done.wait(lock, [&] { return left == 0; });
            if (const std::exception_ptr e = std::exchange(error, nullptr)) std::rethrow_exception(e);
        }

    private:
        void work(std::stop_token stop) {
            std::unique_lock lock(mu);
            while (wake.wait(lock, stop, [&] { return next < count; })) {
                const size_t i = next++;
                lock.unlock();
                std::exception_ptr failed;
                try {
                    call(arg, i);
                } catch (...) {
                    failed = std::current_exception();
                }
                lock.lock();
                if (failed && !error) error = std::move(failed);
                if (--left == 0) done.notify_one();
            }
        }
        std::mutex mu;
        std::condition_variable_any wake;
        std::condition_variable done;
        void (*call)(void*, size_t) = nullptr;
        void* arg = nullptr;
        size_t next = 0, count = 0, left = 0;
        std::exception_ptr error;   // the first one of this run()
        std::vector<std::jthread> threads;   // last: they use everything above
    };

    struct HyperConn { float *read = nullptr, *mix = nullptr, *write = nullptr; };
    struct Layer {
        bool recurrent = false, moe = false, dense = false;
        HyperConn attn, ffn;
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        DevWeight q, k, v, out;
        // GDP
        DevWeight gate, alpha, beta;
        float *conv = nullptr, *dt_b = nullptr, *a = nullptr, *ssm_norm = nullptr;
        float *state = nullptr, *conv_state = nullptr;
        // MQA + DSA
        DevWeight ix_k, ix_q, ix_proj;
        float *ix_k_norm = nullptr, *ix_k_norm_b = nullptr, *ix_q_norm = nullptr, *ix_q_norm_b = nullptr;
        uint16_t *kv_k = nullptr, *kv_v = nullptr, *kv_ix = nullptr;
        // Dense FFN, or the shared expert of a MoE block
        DevWeight up, down;
        // Latent MoE
        float *moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr, *exp_bias = nullptr;
        DevWeight router, latent_down, latent_up;
        const uint8_t *up_exps = nullptr, *down_exps = nullptr;   // [512] slices in the graph's own mapping
        const MappedFile *up_file = nullptr, *down_file = nullptr;   // null once the bank is in memory (prewarm=ram)
        int moe_index = -1;   // 0..27
    };

    ModelConfig cfg;
    Options opt;
    std::vector<std::unique_ptr<MappedFile>> expert_files;   // the caller's GGUFFile dies after load
    size_t host_expert_bytes = 0;
    std::vector<Layer> layers;
    DevWeight tok_embd, output;
    float *hc_head_read = nullptr, *output_norm = nullptr;
    int max_ctx = 0, cur_pos = 0;
    bool lossless = true, broken = false;

    // Declared before the host staging buffers: the destructor waits for the queues before any of them goes.
    std::unique_ptr<DeviceContext> dev;
    std::optional<sycl::queue> copy_q;   // B70_NEMOCHONK_PREFETCH: in order, same context as dev->q
    // Ordinary pageable host memory on page boundaries. A copy from or into it is finished only once its event is.
    static constexpr std::align_val_t kHostAlign{4096};
    struct HostFree {
        void operator()(void* p) const noexcept { ::operator delete(p, kHostAlign); }
    };
    template <class T> using HostPages = std::unique_ptr<T[], HostFree>;
    template <class T> static HostPages<T> alloc_host(size_t n) {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
        const size_t page = static_cast<size_t>(kHostAlign), bytes = (n * sizeof(T) + page - 1) / page * page;
        return HostPages<T>(static_cast<T*>(::operator new(bytes, kHostAlign)));
    }

    size_t state_elems = 0, conv_elems = 0;
    float *d_state = nullptr, *d_conv_state = nullptr;
    int32_t *d_tokens = nullptr, *d_argmax = nullptr, *d_ids = nullptr, *d_topk = nullptr;
    float *d_streams = nullptr, *d_cur = nullptr, *d_out = nullptr, *d_shortcut = nullptr, *d_logits = nullptr;
    float *d_raw = nullptr, *d_mixed = nullptr, *d_part = nullptr, *d_beta = nullptr, *d_alpha = nullptr;
    float *d_inner = nullptr, *d_gate = nullptr;
    float *d_ix = nullptr, *d_ix_w = nullptr, *d_scores = nullptr;
    float *d_ff = nullptr, *d_router = nullptr, *d_wts = nullptr, *d_latent = nullptr, *d_h = nullptr, *d_y = nullptr;
    uint8_t *d_stage = nullptr, *d_tables = nullptr;
    int half_slots = 0, score_rows = 1;
    HostPages<uint8_t> h_stage;    // only with DIRECT_DMA=0
    HostPages<uint8_t> h_tables;   // jobs, groups and cache slots of one MoE step, packed for one copy
    HostPages<int32_t> h_ids;
    static constexpr size_t kMaxJobs = size_t(kMaxChunk) * nemochonk::kExpertsUsed;
    static constexpr size_t kTableBytes = kMaxJobs * (sizeof(nemochonk::ExpertJob) + sizeof(nemochonk::ExpertGroup)) +
                                          nemochonk::kExperts * sizeof(int32_t);

    // Expert cache. d_cache: cache.slots() x kExpertBytes, [up | down] each.
    uint32_t* d_cache = nullptr;
    nemochonk::ExpertSlru cache;
    bool cache_unsure = false;   // a step that assigned slots has not finished yet
    uint64_t h2d_bytes = 0;
    std::array<std::array<bool, nemochonk::kExperts>, nemochonk::kMoeLayers> advised{};
    // The staging halves take turns, across layers too. A half is written again only after its reader has finished.
    size_t next_half = 0;
    std::array<sycl::event, 2> half_copied, half_read;
    sycl::event ids_ready;   // the routing of the current block
    // One MoE step: the experts in use, those in the cache first, and where each one's jobs and groups start.
    struct Use { int expert, slot, job0, group0; };
    std::array<Use, nemochonk::kExperts + 1> uses;
    std::array<int, nemochonk::kExperts> first_job;
    std::array<int, kMaxJobs> next_job;

    static constexpr int kCopyWorkers = 8;
    std::optional<WorkerPool> pool;

    // B70_PROF=1. prof is the running step's accumulator, or null.
    ProfAccum prof_pf{"nemochonk_pf"}, prof_dec{"nemochonk_dec"};
    ProfAccum* prof = nullptr;
    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
    struct ProfStep {
        NemoChonkGraph& g;
        int tokens;
        Clock::time_point t0;
        ProfStep(NemoChonkGraph& graph, int M) : g(graph), tokens(M) {
            ProfAccum& a = M > 1 ? g.prof_pf : g.prof_dec;
            if (!a.on) return;
            a.pending.clear();   // of a step that failed
            g.prof = &a;
            t0 = Clock::now();
        }
        ~ProfStep() {
            if (!g.prof) return;
            try {   // collect() allocates; a lost sample must not end the process
                if (!g.broken) g.prof->collect(ms_since(t0), tokens);
            } catch (...) {}
            g.prof = nullptr;
        }
        ProfStep(const ProfStep&) = delete;
        ProfStep& operator=(const ProfStep&) = delete;
    };
    struct HostTimer {
        ProfAccum* acc;
        const char* label;
        Clock::time_point t0;
        HostTimer(ProfAccum* a, const char* l) : acc(a), label(l) { if (acc) t0 = Clock::now(); }
        ~HostTimer() {
            if (!acc) return;
            try { acc->add_host(label, ms_since(t0)); } catch (...) {}
        }
        HostTimer(const HostTimer&) = delete;
        HostTimer& operator=(const HostTimer&) = delete;
    };

    // Prewarm. The buffer replaces the mappings; the thread is last, so it ends before anything it reads.
    PageAlignedBuffer<uint8_t> ram_experts;
    std::jthread prewarm_thread;

    // ---- Load ------------------------------------------------------------------------------------------------------

    void validate_metadata(const GGUFFile& g) const {
        using namespace nemochonk;
        if (cfg.arch != "nemochonk") throw std::invalid_argument("NemoChonkGraph requires the nemochonk architecture");
        if (cfg.vocab_size <= 0) throw std::runtime_error("NemoChonk: the GGUF has no vocabulary size");
        auto want = [&](const char* key, int64_t expected) {
            const auto it = g.meta_i.find("nemochonk." + std::string(key));
            if (it == g.meta_i.end() || it->second != expected)
                throw std::runtime_error("NemoChonk: nemochonk." + std::string(key) + " must be " + std::to_string(expected) +
                                         " (got " + (it == g.meta_i.end() ? "none" : std::to_string(it->second)) + ")");
        };
        auto want_f = [&](const char* key, float expected) {
            const auto it = g.meta_f.find("nemochonk." + std::string(key));
            if (it == g.meta_f.end() || static_cast<float>(it->second) != expected)
                throw std::runtime_error("NemoChonk: unexpected nemochonk." + std::string(key));
        };
        if (cfg.nextn_predict_layers != 0)
            throw std::runtime_error("NemoChonk: this is an MTP file, not the 40-block target model");
        want("block_count", 40);
        want("embedding_length", kEmbd);
        want("attention.head_count", kHeads);
        want("attention.key_length", kHeadDim);
        want("attention.value_length", kHeadDim);
        want("hyper_connection.count", kStreams);
        want("expert_count", kExperts);
        want("expert_used_count", kExpertsUsed);
        want("expert_shared_count", 1);
        want("expert_weights_norm", 1);
        want("expert_gating_func", 2);
        want("moe_latent_size", kLatent);
        want("attention.indexer.head_count", kDsaHeads);
        want("attention.indexer.key_length", kDsaDim);
        want("attention.indexer.top_k", kDsaTopK);
        want("ssm.conv_kernel", kConvKernel);
        want("ssm.group_count", kGdpHeads);
        want("ssm.state_size", kGdpKey);
        want("ssm.inner_size", kGdpInner);
        want_f("expert_weights_scale", kRoutedScale);
        want_f("attention.layer_norm_rms_epsilon", kRmsEps);
        want_f("attention.layer_norm_epsilon", kLnEps);
        const auto space = g.meta_s.find("nemochonk.router_bias_space");
        if (space == g.meta_s.end() || space->second != "score")
            throw std::runtime_error("NemoChonk: router_bias_space must be 'score'");
        if (cfg.n_ff != 12288 || cfg.expert_ff_len != kExpertFF)
            throw std::runtime_error("NemoChonk: unexpected feed-forward sizes");
        const auto split = g.meta_i.find("split.tensors.count");
        if (split != g.meta_i.end() && split->second != static_cast<int64_t>(g.tensors.size()))
            throw std::runtime_error("NemoChonk: found " + std::to_string(g.tensors.size()) + " of " +
                                     std::to_string(split->second) + " tensors; a GGUF shard is missing");
    }

    static int64_t per_block(const GGUFFile& g, const char* key, int il) {
        const auto it = g.meta_ia.find("nemochonk." + std::string(key));
        if (it == g.meta_ia.end() || it->second.size() != 40)
            throw std::runtime_error("NemoChonk: nemochonk." + std::string(key) + " must list 40 blocks");
        return it->second[static_cast<size_t>(il)];
    }

    // Walks every tensor of the model. upload = false only checks; upload = true also places it.
    void load(const GGUFFile& g, bool upload) {
        using namespace nemochonk;
        size_t seen = 0;
        std::vector<uint8_t> stage(upload ? size_t(16) << 20 : 0);
        auto check = [&](const std::string& name, uint64_t n0, uint64_t n1, uint64_t n2, bool type_ok_f32,
                         bool type_ok_q8, bool type_ok_mx) -> const TensorInfo& {
            const TensorInfo& t = g.require(name);
            const bool type_ok = (type_ok_f32 && t.type == GGML_F32) || (type_ok_q8 && t.type == GGML_Q8_0) ||
                                 (type_ok_mx && t.type == GGML_MXFP4);
            if (!type_ok || !t.host_ptr || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != 1 ||
                t.nbytes != ggml_row_bytes(t.type, n0) * n1 * n2)
                throw std::runtime_error("NemoChonk: tensor " + name + " has type " + ggml_type_name(t.type) + " and shape [" +
                                         std::to_string(t.ne[0]) + "," + std::to_string(t.ne[1]) + "," +
                                         std::to_string(t.ne[2]) + "], expected [" + std::to_string(n0) + "," +
                                         std::to_string(n1) + "," + std::to_string(n2) + "]");
            ++seen;
            return t;
        };
        auto matrix = [&](DevWeight& w, const std::string& name, int K, int N) {
            const TensorInfo& t = check(name, uint64_t(K), uint64_t(N), 1, true, true, false);
            if (upload) w = dev->upload_weight(t, stage, t.file_ptr);
        };
        auto floats = [&](float*& p, const std::string& name, int n0, int n1 = 1) {
            const TensorInfo& t = check(name, uint64_t(n0), uint64_t(n1), 1, true, false, false);
            if (upload) p = dev->upload_f32(t);
        };
        auto bank = [&](const uint8_t*& p, const MappedFile*& file, const std::string& name, int K, int N) {
            const TensorInfo& t = check(name, uint64_t(K), uint64_t(N), uint64_t(kExperts), false, false, true);
            if (upload) p = own_mapping(t, file);
        };

        matrix(tok_embd, "token_embd.weight", kEmbd, cfg.vocab_size);
        matrix(output, "output.weight", kEmbd, cfg.vocab_size);
        require_embed_lookup_supported("token_embd.weight", g.require("token_embd.weight").type);
        floats(output_norm, "output_norm.weight", kEmbd);
        floats(hc_head_read, "hc_head_read.weight", kStreams);
        layers.resize(40);
        int n_moe = 0;
        for (int il = 0; il < 40; ++il) {
            Layer& L = layers[static_cast<size_t>(il)];
            const std::string p = "blk." + std::to_string(il) + ".";
            const int64_t kv = per_block(g, "attention.head_count_kv", il);
            const int64_t ff = per_block(g, "feed_forward_length", il);
            const int64_t ex = per_block(g, "expert_feed_forward_length", il);
            if ((kv != 0 && kv != 1) || (ff != 0 && ff != cfg.n_ff) || (ex != 0 && ex != kExpertFF) || (ff && ex))
                throw std::runtime_error("NemoChonk: unsupported layout of block " + std::to_string(il));
            L.recurrent = kv == 0;
            L.moe = ex > 0;
            L.dense = ff > 0;
            if (L.moe) L.moe_index = n_moe++;
            auto hyper = [&](HyperConn& h, const std::string& part) {
                floats(h.read, p + "hc_" + part + "_read.weight", kStreams);
                floats(h.mix, p + "hc_" + part + "_mix.weight", kStreams, kStreams);
                floats(h.write, p + "hc_" + part + "_write.weight", kStreams);
            };
            hyper(L.attn, "attn");
            floats(L.attn_norm, p + "attn_norm.weight", kEmbd);
            if (L.recurrent) {
                matrix(L.q, p + "attn_q.weight", kEmbd, kGdpQ);
                matrix(L.k, p + "attn_k.weight", kEmbd, kGdpK);
                matrix(L.v, p + "attn_v.weight", kEmbd, kGdpV);
                matrix(L.gate, p + "attn_gate.weight", kEmbd, kGdpInner);
                matrix(L.out, p + "attn_output.weight", kGdpInner, kEmbd);
                matrix(L.alpha, p + "ssm_alpha.weight", kEmbd, kGdpHeads);
                matrix(L.beta, p + "ssm_beta.weight", kEmbd, kGdpHeads * kGdpSteps);
                floats(L.conv, p + "ssm_conv1d.weight", kConvKernel, kGdpChannels);
                floats(L.dt_b, p + "ssm_dt.bias", kGdpHeads);
                floats(L.a, p + "ssm_a.weight", kGdpHeads);
                floats(L.ssm_norm, p + "ssm_norm.weight", kGdpInner);
            } else {
                matrix(L.q, p + "attn_q.weight", kEmbd, kHeads * kHeadDim);
                matrix(L.k, p + "attn_k.weight", kEmbd, kHeadDim);
                matrix(L.v, p + "attn_v.weight", kEmbd, kHeadDim);
                matrix(L.out, p + "attn_output.weight", kHeads * kHeadDim, kEmbd);
                matrix(L.ix_k, p + "indexer.attn_k.weight", kEmbd, kDsaDim);
                matrix(L.ix_q, p + "indexer.attn_q_b.weight", kEmbd, kDsaHeads * kDsaDim);
                matrix(L.ix_proj, p + "indexer.proj.weight", kEmbd, kDsaHeads);
                floats(L.ix_k_norm, p + "indexer.k_norm.weight", kDsaDim);
                floats(L.ix_k_norm_b, p + "indexer.k_norm.bias", kDsaDim);
                floats(L.ix_q_norm, p + "indexer.q_norm.weight", kEmbd);
                floats(L.ix_q_norm_b, p + "indexer.q_norm.bias", kEmbd);
            }
            if (!L.moe && !L.dense) continue;
            hyper(L.ffn, "ffn");
            floats(L.ffn_norm, p + "ffn_norm.weight", kEmbd);
            if (L.dense) {
                matrix(L.up, p + "ffn_up.weight", kEmbd, cfg.n_ff);
                matrix(L.down, p + "ffn_down.weight", cfg.n_ff, kEmbd);
                continue;
            }
            floats(L.moe_read, p + "hc_moe_read.weight", kStreams);
            floats(L.pre_exp_norm, p + "ffn_pre_exp_norm.weight", kEmbd);
            floats(L.routed_norm, p + "ffn_routed_norm.weight", kLatent);
            floats(L.exp_bias, p + "exp_probs_b.bias", kExperts);
            matrix(L.router, p + "ffn_gate_inp.weight", kEmbd, kExperts);
            matrix(L.latent_down, p + "ffn_latent_down.weight", kEmbd, kLatent);
            matrix(L.latent_up, p + "ffn_latent_up.weight", kLatent, kEmbd);
            matrix(L.up, p + "ffn_up_shexp.weight", kEmbd, kExpertFF);
            matrix(L.down, p + "ffn_down_shexp.weight", kExpertFF, kEmbd);
            bank(L.up_exps, L.up_file, p + "ffn_up_exps.weight", kLatent, kExpertFF);
            bank(L.down_exps, L.down_file, p + "ffn_down_exps.weight", kExpertFF, kLatent);
        }
        if (n_moe != kMoeLayers)
            throw std::runtime_error("NemoChonk: expected " + std::to_string(kMoeLayers) + " MoE blocks, found " +
                                     std::to_string(n_moe));
        if (seen != g.tensors.size())
            throw std::runtime_error("NemoChonk: the GGUF has " + std::to_string(g.tensors.size() - seen) +
                                     " tensors this graph does not use");
    }

    // The same bytes in a mapping this graph owns.
    const uint8_t* own_mapping(const TensorInfo& t, const MappedFile*& file) {
        if (!t.file_ptr) throw std::runtime_error("NemoChonk: expert tensor without a file: " + t.name);
        file = nullptr;
        for (const auto& f : expert_files)
            if (f->path == t.file_ptr->path) file = f.get();
        if (!file) {
            expert_files.push_back(std::make_unique<MappedFile>(t.file_ptr->path, /*random_access=*/true));
            file = expert_files.back().get();
            if (file->size != t.file_ptr->size) throw std::runtime_error("NemoChonk: GGUF changed during load: " + file->path);
        }
        host_expert_bytes += t.nbytes;
        return file->data + (t.host_ptr - t.file_ptr->data);
    }

    void alloc_state() {
        using namespace nemochonk;
        size_t n_rec = 0;
        for (const Layer& L : layers) n_rec += L.recurrent ? 1 : 0;
        state_elems = n_rec * kGdpStateElems;
        const size_t conv_layer = size_t(kConvKernel - 1) * kGdpChannels;
        conv_elems = n_rec * conv_layer;
        d_state = dev->alloc_dev<float>(state_elems);
        d_conv_state = dev->alloc_dev<float>(conv_elems);
        size_t r = 0;
        for (Layer& L : layers) {
            if (L.recurrent) {
                L.state = d_state + r * kGdpStateElems;
                L.conv_state = d_conv_state + r * conv_layer;
                ++r;
            } else {
                L.kv_k = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
                L.kv_v = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
                L.kv_ix = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kDsaDim);
            }
        }
    }

    void alloc_scratch() {
        using namespace nemochonk;
        const size_t M = kMaxChunk, E = kEmbd;
        auto f = [&](size_t n) { return dev->alloc_dev<float>(n); };
        d_tokens = dev->alloc_dev<int32_t>(M);
        d_argmax = dev->alloc_dev<int32_t>(1);
        d_streams = f(M * kStreams * E);
        d_cur = f(M * E);
        d_out = f(M * E);
        d_shortcut = f(M * E);
        d_logits = f(size_t(cfg.vocab_size));
        d_raw = f(M * kGdpChannels);
        d_mixed = f(M * kGdpChannels);
        d_part = f(M * kGdpK);
        d_beta = f(M * kGdpHeads * kGdpSteps);
        d_alpha = f(M * kGdpHeads);
        d_inner = f(M * kHeads * kHeadDim);   // GDP output (1536) or attention output (4096)
        d_gate = f(M * kGdpInner);
        d_ix = f(M * kDsaHeads * kDsaDim);
        d_ix_w = f(M * kDsaHeads);
        d_topk = dev->alloc_dev<int32_t>(M * kDsaTopK);
        if (max_ctx > kDsaTopK) {   // 64 MiB of scores, at least one row
            score_rows = static_cast<int>(std::clamp<size_t>((size_t(16) << 20) / size_t(max_ctx), 1, M));
            d_scores = f(size_t(score_rows) * size_t(max_ctx));
        }
        d_ff = f(M * size_t(std::max(cfg.n_ff, kExpertFF)));
        d_router = f(M * kExperts);
        d_ids = dev->alloc_dev<int32_t>(M * kExpertsUsed);
        d_wts = f(M * kExpertsUsed);
        d_latent = f(M * kLatent);
        d_tables = dev->alloc_dev<uint8_t>(kTableBytes);
        d_h = f(M * kExpertsUsed * kExpertFF);
        d_y = f(M * kExpertsUsed * kLatent);
        half_slots = static_cast<int>(std::clamp<size_t>((opt.stage_mb << 20) / kExpertBytes / 2, 1, kExperts));
        d_stage = dev->alloc_dev<uint8_t>(2 * size_t(half_slots) * kExpertBytes);
        if (!opt.direct_dma) h_stage = alloc_host<uint8_t>(2 * size_t(half_slots) * kExpertBytes);
        h_ids = alloc_host<int32_t>(M * kExpertsUsed);
        h_tables = alloc_host<uint8_t>(kTableBytes);
    }

    // The last allocation: what is left below the limit. kHeadroom is free memory of the (capped) card, the reserve of
    // vram_limit() included; the sampler allocates its scratch from it later.
    void alloc_expert_cache() {
        using namespace nemochonk;
        constexpr size_t kHeadroom = size_t(2560) << 20;
        if (opt.vram_experts_mib == size_t(0)) return;
        const size_t total = dev->total_mem(), used = dev->total_vram_bytes;
        const size_t limit = std::min(dev->vram_limit(), total > kHeadroom ? total - kHeadroom : 0);
        size_t room = limit > used ? limit - used : 0;
        if (opt.vram_experts_mib) room = std::min(room, *opt.vram_experts_mib << 20);
        for (size_t slots = std::min(room / kExpertBytes, size_t(ExpertSlru::kMaxSlots)); slots > 0; slots -= (slots + 7) / 8) {
            if (!vram_alloc_fits(dev->vram_limit(), used, slots * kExpertBytes)) continue;
            try {
                d_cache = dev->alloc_dev<uint32_t>(slots * kExpertDwords);
            } catch (const std::exception& e) {   // the driver has less than the plan: try a smaller cache
                std::fprintf(stderr, "[nemochonk] expert cache of %zu slots: %s\n", slots, e.what());
                continue;
            }
            cache = ExpertSlru(static_cast<int>(slots));
            return;
        }
    }

    // ---- Prewarm ---------------------------------------------------------------------------------------------------

    struct Bank { const uint8_t** data; const MappedFile** file; size_t offset, bytes; };
    std::vector<Bank> banks_in_file_order() {
        std::vector<Bank> v;
        for (Layer& L : layers) {
            if (!L.moe) continue;
            v.push_back({&L.up_exps, &L.up_file, size_t(L.up_exps - L.up_file->data), nemochonk::kUpBytes * nemochonk::kExperts});
            v.push_back({&L.down_exps, &L.down_file, size_t(L.down_exps - L.down_file->data),
                         nemochonk::kDownBytes * nemochonk::kExperts});
        }
        std::sort(v.begin(), v.end(), [](const Bank& a, const Bank& b) {
            return (*a.file)->path != (*b.file)->path ? (*a.file)->path < (*b.file)->path : a.offset < b.offset;
        });
        return v;
    }
    static size_t mem_available_bytes() {   // 0 when the system does not say
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        for (size_t kib = 0; f >> key >> kib; std::getline(f, unit))
            if (key == "MemAvailable:") return kib << 10;
        return 0;
    }
    // The graph's own mappings advise random access; this one reads ahead.
    static std::unique_ptr<MappedFile> open_sequential(const std::string& path) {
        auto f = std::make_unique<MappedFile>(path);
#ifndef _WIN32
        ::posix_fadvise(f->fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        return f;
    }

    void prewarm() {
        static constexpr size_t kChunk = size_t(16) << 20, kRamNeeded = size_t(60) << 30;
        if (opt.prewarm == Prewarm::Off) return;
        const std::vector<Bank> banks = banks_in_file_order();
        if (opt.prewarm == Prewarm::Ram) {
            const size_t avail = mem_available_bytes();
            try {
                if (avail < kRamNeeded)
                    throw std::runtime_error(std::to_string(avail >> 30) + " GiB of memory available, 60 needed");
                std::fprintf(stderr, "[nemochonk] reading %.1f GiB of experts into memory\n",
                             double(host_expert_bytes) / double(1u << 30));
                ram_experts.resize(host_expert_bytes);
                std::unique_ptr<MappedFile> f;
                size_t at = 0;
                for (const Bank& b : banks) {
                    if (!f || f->path != (*b.file)->path) f = open_sequential((*b.file)->path);
                    for (size_t o = 0; o < b.bytes; o += kChunk) {
                        const size_t chunk = std::min(kChunk, b.bytes - o);
                        f->read_at(ram_experts.ptr + at + o, chunk, b.offset + o);
#ifndef _WIN32
                        // The page cache must not keep a second copy of the banks. Only a hint: a failure costs memory.
                        (void)::posix_fadvise(f->fd, static_cast<off_t>(b.offset + o), static_cast<off_t>(chunk),
                                              POSIX_FADV_DONTNEED);
#endif
                    }
                    at += b.bytes;
                }
                at = 0;   // everything is read: switch over
                for (const Bank& b : banks) {
                    *b.data = ram_experts.ptr + at;
                    *b.file = nullptr;
                    at += b.bytes;
                }
                return;
            } catch (const std::exception& e) {
                ram_experts.reset();
                if (opt.direct_dma)
                    throw std::runtime_error(
                        std::string("NemoChonk: prewarm=ram failed with direct_dma=1 (cannot fall back to mmap): ") + e.what() +
                        (opt.direct_dma_set ? "" : "; B70_NEMOCHONK_DIRECT_DMA=0 allows the fallback"));
                opt.prewarm = Prewarm::Mmap;
                std::fprintf(stderr, "[nemochonk] prewarm=ram is not possible (%s); using prewarm=mmap\n", e.what());
            }
        }
        if (opt.direct_dma) throw std::logic_error("NemoChonk: direct_dma=1 cannot use mmap prewarm");
        struct Range { std::string path; size_t offset, bytes; };
        std::vector<Range> ranges;
        for (const Bank& b : banks) ranges.push_back({(*b.file)->path, b.offset, b.bytes});
        prewarm_thread = std::jthread([ranges = std::move(ranges)](std::stop_token stop) {
            try {
                std::vector<uint8_t> buf(kChunk);
                std::unique_ptr<MappedFile> f;
                for (const Range& r : ranges) {
                    if (!f || f->path != r.path) f = open_sequential(r.path);
                    for (size_t o = 0; o < r.bytes; o += kChunk) {
                        if (stop.stop_requested()) return;
                        f->read_at(buf.data(), std::min(kChunk, r.bytes - o), r.offset + o);
                    }
                }
                std::fprintf(stderr, "[nemochonk] prewarm: every expert has been read once\n");
            } catch (const std::exception& e) {   // only an optimization
                std::fprintf(stderr, "[nemochonk] prewarm stopped: %s\n", e.what());
            }
        });
    }

    // ---- Forward ---------------------------------------------------------------------------------------------------

    // Waits for both queues, whatever the first one reports, and returns the first error.
    std::exception_ptr drain_both() noexcept {
        std::exception_ptr first;
        const auto wait = [&](sycl::queue& q) {
            try {
                q.wait_and_throw();
            } catch (...) {
                if (!first) first = std::current_exception();
            }
        };
        if (copy_q) wait(*copy_q);
        wait(dev->q);
        return first;
    }
    void drain() {
        if (const std::exception_ptr e = drain_both()) std::rethrow_exception(e);
    }
    // A step that throws leaves nothing running: the caller's error propagates once both queues are idle. broken and
    // cache_unsure stay set until reset().
    struct DrainOnError {
        NemoChonkGraph& g;
        bool armed = true;
        explicit DrainOnError(NemoChonkGraph& graph) : g(graph) {}
        ~DrainOnError() { if (armed) g.drain_both(); }
        DrainOnError(const DrainOnError&) = delete;
        DrainOnError& operator=(const DrainOnError&) = delete;
    };
    // Launches go to the ScopedProfSink around the call.
    void gemm(const DevWeight& w, const float* x, float* y, int M) {
        launch_gemm(dev->q, w.type, w.ptr, x, y, w.N, w.K, M);
    }
    void read(const float* w, const float* norm, float* out, int M) {
        ScopedProfSink sink(prof, "hc");
        prof_emit(nemochonk::launch_hc_read_norm(dev->q, d_streams, w, norm, out, M, nemochonk::kEmbd, nemochonk::kRmsEps));
    }
    void write(const HyperConn& h, const float* u, int M) {
        ScopedProfSink sink(prof, "hc");
        prof_emit(nemochonk::launch_hc_write(dev->q, d_streams, h.mix, h.write, u, M, nemochonk::kEmbd));
    }

    void run_block(const Layer& L, int M) {
        read(L.attn.read, L.attn_norm, d_cur, M);
        if (L.moe) read(L.moe_read, L.pre_exp_norm, d_shortcut, M);   // before the mixer writes the streams
        if (L.moe && opt.prefetch) route(L, M);
        if (L.recurrent) gdp(L, M);
        else             attention(L, M);
        write(L.attn, d_out, M);
        if (!L.moe && !L.dense) return;
        read(L.ffn.read, L.ffn_norm, d_cur, M);
        if (L.moe) {
            latent_moe(L, M);
        } else {
            ScopedProfSink sink(prof, "dense_q8_gemm");
            dense_ffn(L, d_cur, d_out, M);
        }
        write(L.ffn, d_out, M);
    }

    void dense_ffn(const Layer& L, const float* x, float* y, int M) {
        gemm(L.up, x, d_ff, M);
        prof_emit(nemochonk::launch_relu2(dev->q, d_ff, size_t(M) * size_t(L.up.N)));
        gemm(L.down, d_ff, y, M);
    }

    // Rows of a [M][n] projection into columns [col, col + n) of the [M][16896] conv input.
    void project_into(const DevWeight& w, int col, int M) {
        gemm(w, d_cur, d_part, M);
        ScopedProfSink sink(prof, "gdp_prep_rec");
        prof_emit(nemochonk::launch_place_columns(dev->q, d_part, d_raw + col, M, w.N, nemochonk::kGdpChannels));
    }

    void gdp(const Layer& L, int M) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        ScopedProfSink gemms(prof, "dense_q8_gemm");
        project_into(L.q, 0, M);
        project_into(L.k, kGdpQ, M);
        project_into(L.v, kGdpQ + kGdpK, M);
        gemm(L.beta, d_cur, d_beta, M);
        gemm(L.alpha, d_cur, d_alpha, M);
        gemm(L.gate, d_cur, d_gate, M);
        {
            ScopedProfSink sink(prof, "gdp_prep_rec");
            prof_emit(launch_gdp_conv(q, d_raw, L.conv_state, L.conv, d_mixed, M));
            prof_emit(launch_gdp_conv_state(q, d_raw, L.conv_state, M));
            prof_emit(launch_gdp_l2_norm(q, d_mixed, M));
            prof_emit(launch_gdp_recurrence(q, d_mixed, d_beta, d_alpha, L.dt_b, L.a, L.state, d_inner, M));
            prof_emit(launch_gdp_gate_norm(q, d_inner, d_gate, L.ssm_norm, M));
        }
        gemm(L.out, d_inner, d_out, M);
    }

    void attention(const Layer& L, int M) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        ScopedProfSink gemms(prof, "dense_q8_gemm");
        auto append = [&](const float* x, uint16_t* kv, int n) {
            ScopedProfSink sink(prof, "mqa");
            prof_emit(launch_append_f16(q, x, kv, cur_pos, M, n));
        };
        gemm(L.k, d_cur, d_part, M);
        append(d_part, L.kv_k, kHeadDim);
        gemm(L.v, d_cur, d_part, M);
        append(d_part, L.kv_v, kHeadDim);
        // The indexer key is cached from position 0: selection needs all of them once the sequence is long.
        gemm(L.ix_k, d_cur, d_part, M);
        {
            ScopedProfSink sink(prof, "dsa_score_topk");
            prof_emit(launch_layer_norm(q, d_part, L.ix_k_norm, L.ix_k_norm_b, d_ix, M, kDsaDim, kLnEps));
        }
        append(d_ix, L.kv_ix, kDsaDim);
        if (cur_pos + M > kDsaTopK) {
            ScopedProfSink sink(prof, "dsa_score_topk");
            prof_emit(launch_layer_norm(q, d_cur, L.ix_q_norm, L.ix_q_norm_b, d_part, M, kEmbd, kLnEps));
            gemm(L.ix_q, d_part, d_ix, M);
            if (L.ix_proj.type == GGML_F32)   // the shared FP32 GEMV flushes subnormals
                prof_emit(launch_indexer_proj(q, reinterpret_cast<const float*>(L.ix_proj.ptr), d_cur, d_ix_w, M));
            else
                gemm(L.ix_proj, d_cur, d_ix_w, M);
            for (int r = 0; r < M; r += score_rows) {
                const int rows = std::min(score_rows, M - r);
                prof_emit(launch_dsa_score(q, d_ix + size_t(r) * kDsaHeads * kDsaDim, d_ix_w + size_t(r) * kDsaHeads,
                                           L.kv_ix, d_scores, size_t(max_ctx), cur_pos + r, rows));
                prof_emit(launch_dsa_topk(q, d_scores, d_topk + size_t(r) * kDsaTopK, size_t(max_ctx), cur_pos + r, rows));
            }
        }
        gemm(L.q, d_cur, d_raw, M);
        {
            ScopedProfSink sink(prof, "mqa");
            prof_emit(launch_mqa(q, d_raw, L.kv_k, L.kv_v, d_topk, d_inner, cur_pos, M));
        }
        gemm(L.out, d_inner, d_out, M);
    }

    // Router and latent projection of the shortcut. Nothing up to the experts touches d_ids, d_wts or d_latent.
    void route(const Layer& L, int M) {
        {
            ScopedProfSink sink(prof, "router_route");
            gemm(L.router, d_shortcut, d_router, M);
            ids_ready = prof_emit(nemochonk::launch_route(dev->q, d_router, L.exp_bias, d_ids, d_wts, M));
        }
        // A copy to pageable host memory blocks the calling thread until its queue has reached it (measured: 37.9 ms behind
        // a 37.9 ms kernel), so with prefetch it waits until the mixer is queued and then runs on the copy queue.
        if (!opt.prefetch) read_ids(dev->q, M);
        ScopedProfSink sink(prof, "dense_q8_gemm");
        gemm(L.latent_down, d_shortcut, d_latent, M);
    }
    void read_ids(sycl::queue& q, int M) {
        HostTimer t(prof, "routed_wait_submit");
        ids_ready = q.memcpy(h_ids.get(), d_ids, sizeof(int32_t) * size_t(M) * nemochonk::kExpertsUsed, ids_ready);
    }

    void latent_moe(const Layer& L, int M) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        if (!opt.prefetch) route(L, M);
        {
            ScopedProfSink sink(prof, "shexp");
            dense_ffn(L, d_cur, d_shortcut, M);   // the shortcut has been consumed; it now holds the shared output
        }
        if (opt.prefetch) read_ids(*copy_q, M);
        {
            HostTimer t(prof, "routed_wait");
            ids_ready.wait_and_throw();   // also: the previous step's copies out of h_tables are complete
        }
        const Plan p = plan_experts(L, M);
        {
            ScopedProfSink sink(prof, "moe_tables", double(p.table_bytes));
            prof_emit(q.memcpy(d_tables, h_tables.get(), p.table_bytes));
        }
        // Resident experts first: they need no copy, and submitting a copy keeps this thread busy.
        run_cached(p, 0, p.hits, M);
        for (int at = p.hits, end; at < p.cached; at = end) {
            end = std::min(at + half_slots, p.cached);
            const size_t half = upload_experts(L, at, end);
            install(p, half, at, end);
            run_cached(p, at, end, M);
        }
        for (int at = p.cached, end; at < p.experts; at = end) {   // no slot left: straight from the staging half
            end = std::min(at + half_slots, p.experts);
            const size_t half = upload_experts(L, at, end);
            half_read[half] = run_raw(p, stage_half(half), at, end);
        }
        {
            ScopedProfSink sink(prof, "moe_sum_norm");
            prof_emit(launch_expert_sum(q, d_y, d_wts, d_latent, M));
            prof_emit(launch_rms_norm(q, d_latent, L.routed_norm, d_latent, M, kLatent, kRmsEps));
        }
        {
            ScopedProfSink sink(prof, "dense_q8_gemm");
            gemm(L.latent_up, d_latent, d_out, M);
        }
        ScopedProfSink sink(prof, "moe_sum_norm");
        prof_emit(launch_add(q, d_shortcut, d_out, d_out, size_t(M) * kEmbd));
    }

    // uses[0, hits) are resident, uses[hits, cached) get a slot now, uses[cached, experts) found every slot pinned.
    // The device tables: jobs in that order, their groups, then the slot of every cached expert.
    struct Plan {
        int hits = 0, cached = 0, experts = 0;
        size_t table_bytes = 0;
        const nemochonk::ExpertJob* jobs = nullptr;
        const nemochonk::ExpertGroup* groups = nullptr;
        const int32_t* slots = nullptr;
    };

    Plan plan_experts(const Layer& L, int M) {
        using namespace nemochonk;
        HostTimer t(prof, "cache_lookup");
        const int n_jobs = M * kExpertsUsed;
        first_job.fill(-1);
        int n = 0;
        std::array<int, kExperts> active;
        for (int j = n_jobs - 1; j >= 0; --j) {   // backwards, so that every list ascends
            const int e = h_ids[size_t(j)];
            // The router marks a row without a finite ranking with ids of -1; the ids index host memory.
            if (e < 0 || e >= kExperts || (first_job[size_t(e)] >= 0 && first_job[size_t(e)] / kExpertsUsed == j / kExpertsUsed))
                throw std::runtime_error("NemoChonk: invalid routed expert " + std::to_string(e) + " (non-finite router output?)");
            if (first_job[size_t(e)] < 0) active[size_t(n++)] = e;
            next_job[size_t(j)] = first_job[size_t(e)];
            first_job[size_t(e)] = j;
        }
        std::sort(active.begin(), active.begin() + n);

        Plan p;
        p.experts = n;
        cache.begin_chunk();
        std::array<int, kExperts> missing;
        int n_missing = 0;
        for (int i = 0; i < n; ++i) {   // every hit is pinned before the first eviction
            const int e = active[size_t(i)], slot = cache.find(L.moe_index, e);
            if (slot >= 0) uses[size_t(p.hits++)] = {e, slot, 0, 0};
            else           missing[size_t(n_missing++)] = e;
        }
        p.cached = p.hits;
        if (n_missing > 0) cache_unsure = true;
        int overflow = 0;
        for (int i = 0; i < n_missing; ++i) {   // once insert() fails it fails for the rest of the step
            const int e = missing[size_t(i)], slot = cache.insert(L.moe_index, e);
            if (slot >= 0) uses[size_t(p.cached++)] = {e, slot, 0, 0};
            else           uses[size_t(p.cached + overflow)] = {e, overflow % half_slots, 0, 0}, ++overflow;
        }

        static_assert(sizeof(ExpertJob) == 12 && sizeof(ExpertGroup) == 12);
        std::array<ExpertGroup, kMaxJobs> groups;
        uint8_t* host = h_tables.get();
        int job = 0, group = 0;
        for (int i = 0; i < n; ++i) {
            Use& u = uses[size_t(i)];
            u.job0 = job;
            u.group0 = group;
            for (int j = first_job[size_t(u.expert)]; j >= 0; j = next_job[size_t(j)], ++job) {
                const ExpertJob one{j / kExpertsUsed, u.slot, j};
                std::memcpy(host + size_t(job) * sizeof one, &one, sizeof one);
                if ((job - u.job0) % kGroupMax == 0) groups[size_t(group++)] = {u.slot, job, 0};
                ++groups[size_t(group - 1)].count;
            }
        }
        uses[size_t(n)] = {-1, -1, job, group};
        const size_t groups_at = size_t(job) * sizeof(ExpertJob), slots_at = groups_at + size_t(group) * sizeof(ExpertGroup);
        std::memcpy(host + groups_at, groups.data(), size_t(group) * sizeof(ExpertGroup));
        for (int i = 0; i < p.cached; ++i) {
            const int32_t slot = uses[size_t(i)].slot;
            std::memcpy(host + slots_at + size_t(i) * sizeof slot, &slot, sizeof slot);
        }
        p.table_bytes = slots_at + size_t(p.cached) * sizeof(int32_t);
        p.jobs = reinterpret_cast<const ExpertJob*>(d_tables);
        p.groups = reinterpret_cast<const ExpertGroup*>(d_tables + groups_at);
        p.slots = reinterpret_cast<const int32_t*>(d_tables + slots_at);
        return p;
    }

    uint8_t* stage_half(size_t half) const { return d_stage + half * size_t(half_slots) * nemochonk::kExpertBytes; }

    // Copies uses[at, end) into the next staging half as [up | down] each and returns the half. The kernels submitted to
    // dev->q afterwards wait for the copy; the caller sets half_read to the last one that reads it.
    size_t upload_experts(const Layer& L, int at, int end) {
        using namespace nemochonk;
        const size_t half = next_half, n = size_t(end - at);
        next_half ^= 1;
        sycl::queue& q = opt.prefetch ? *copy_q : dev->q;
        uint8_t* card = stage_half(half);
        auto up = [&](size_t i) { return L.up_exps + size_t(uses[size_t(at) + i].expert) * kUpBytes; };
        auto down = [&](size_t i) { return L.down_exps + size_t(uses[size_t(at) + i].expert) * kDownBytes; };
        if (opt.advise && L.up_file && L.down_file) {   // start the disk reads of cold pages together
            HostTimer t(prof, "advise_willneed");
            for (size_t i = 0; i < n; ++i) {
                bool& seen = advised[size_t(L.moe_index)][size_t(uses[size_t(at) + i].expert)];
                if (std::exchange(seen, true)) continue;
                L.up_file->advise_willneed(up(i), kUpBytes);
                L.down_file->advise_willneed(down(i), kDownBytes);
            }
        }
        uint8_t* host = nullptr;
        if (!opt.direct_dma) {
            HostTimer t(prof, "stage_cpu_memcpy");
            half_copied[half].wait_and_throw();   // the last copy out of this host half
            host = h_stage.get() + half * size_t(half_slots) * kExpertBytes;
            pool->run(n, [&](size_t i) {
                std::memcpy(host + i * kExpertBytes, up(i), kUpBytes);
                std::memcpy(host + i * kExpertBytes + kUpBytes, down(i), kDownBytes);
            });
        }
        {
            HostTimer t(prof, "h2d_submit");
            // The queue is in order: once the first copy has waited for the half's last reader, so have the others.
            auto copy = [&](uint8_t* dst, const uint8_t* src, size_t bytes, bool first) {
                const sycl::event e = first ? q.memcpy(dst, src, bytes, half_read[half]) : q.memcpy(dst, src, bytes);
                half_copied[half] = e;
                if (!prof) return;
                if (opt.prefetch) prof->add_event_detail("h2d_copy", e, double(bytes));   // overlaps the kernels: not busy time
                else              prof->add_event("h2d_copy", e, double(bytes), true);
            };
            if (host) {
                copy(card, host, n * kExpertBytes, true);
            } else {
                if (L.up_file || L.down_file) throw std::logic_error("NemoChonk: direct_dma=1 requires RAM-backed experts");
                for (size_t i = 0; i < n; ++i) {
                    copy(card + i * kExpertBytes, up(i), kUpBytes, i == 0);
                    copy(card + i * kExpertBytes + kUpBytes, down(i), kDownBytes, false);
                }
            }
            if (opt.prefetch) dev->q.ext_oneapi_submit_barrier({half_copied[half]});
        }
        h2d_bytes += n * kExpertBytes;
        return half;
    }

    // Staged experts uses[at, end) into their cache slots. In-order queue: earlier readers of an evicted slot are done.
    void install(const Plan& p, size_t half, int at, int end) {
        using namespace nemochonk;
        const uint8_t* card = stage_half(half);
        ScopedProfSink sink(prof, opt.xetile16 ? "moe_pack_xetile16" : "moe_copy_raw", double(end - at) * double(kExpertBytes));
        if (opt.xetile16) {
            half_read[half] = prof_emit(launch_pack_experts_xetile16(dev->q, card, d_cache, p.slots + at, end - at));
            return;
        }
        for (int i = at; i < end; ++i)
            half_read[half] = prof_emit(dev->q.memcpy(d_cache + size_t(uses[size_t(i)].slot) * kExpertDwords,
                                                      card + size_t(i - at) * kExpertBytes, kExpertBytes));
    }

    void run_cached(const Plan& p, int at, int end, int M) {
        using namespace nemochonk;
        if (at == end) return;
        if (!opt.xetile16) {
            run_raw(p, reinterpret_cast<const uint8_t*>(d_cache), at, end);
            return;
        }
        const ExpertGroup* groups = p.groups + uses[size_t(at)].group0;
        const int n = uses[size_t(end)].group0 - uses[size_t(at)].group0;
        {
            ScopedProfSink sink(prof, "moe_up", double(n) * double(kUpBytes));
            prof_emit(launch_expert_up_xetile16(dev->q, d_cache, p.jobs, groups, n, d_latent, d_h, kLatent, kExpertFF, M));
        }
        ScopedProfSink sink(prof, "moe_down", double(n) * double(kDownBytes));
        prof_emit(launch_expert_down_xetile16(dev->q, d_cache, p.jobs, groups, n, d_h, d_y, kExpertFF, kLatent, M));
    }

    // Experts in the file layout; base is what their slots count from.
    sycl::event run_raw(const Plan& p, const uint8_t* base, int at, int end) {
        using namespace nemochonk;
        const int job0 = uses[size_t(at)].job0, n = uses[size_t(end)].job0 - job0;
        {
            ScopedProfSink sink(prof, "moe_up", double(end - at) * double(kUpBytes));
            prof_emit(launch_expert_up(dev->q, base, p.jobs + job0, n, d_latent, d_h));
        }
        ScopedProfSink sink(prof, "moe_down", double(end - at) * double(kDownBytes));
        return prof_emit(launch_expert_down(dev->q, base, p.jobs + job0, n, d_h, d_y));
    }
};

} // namespace b70
