// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_pipeline_tu.cpp — compiles the MiniMax-H3 pipeline. Link it with minimax_h3_dit_tu.cpp, which has the kernels of
// the blocks and of the token refiner; not in the build scripts yet.
//
// Kernels: 3 (limit: below 20)
//   F32Proj x2 (FP32 -> BF16, BF16 -> FP32), ScatterRows
#include "minimax_h3_pipeline.hpp"

#include <atomic>
#include <chrono>
#include <optional>

namespace b70::minimax_h3 {

#ifndef B70_SHARED_HOST_ONLY

// Defined in minimax_h3_dit_tu.cpp (per-thread current-step + per-duet isolated incomplete-flag sink; no header change).
void minimax_h3_dit_dev_prof_step_begin() noexcept;
std::atomic<bool>* minimax_h3_dit_dev_prof_set_incomplete_sink(std::atomic<bool>* sink) noexcept;
std::atomic<bool>* minimax_h3_dit_dev_prof_push_clear(bool* prev_step_inc) noexcept;
void minimax_h3_dit_dev_prof_pop_clear(std::atomic<bool>* prev_sink, bool prev_step_inc) noexcept;
void minimax_h3_dit_dev_prof_add_duet_step(double span_ms, uint64_t jobs, bool complete);

using detail::require;
using detail::sz;

namespace {

bool h3_pipe_prof_on() noexcept {
    return minimax_h3_dit_dev_prof_enabled();
}

struct H3ProfMark {
    std::optional<sycl::event> b0;              // disengaged when B70_PROF=0: zero heap allocations
    bool active = false;
};

H3ProfMark h3_prof_begin(sycl::queue& q) {
    H3ProfMark m;
    if (!h3_pipe_prof_on() || !q.has_property<sycl::property::queue::enable_profiling>()) return m;
    m.b0 = q.ext_oneapi_submit_barrier();      // barrier submission failures propagate (never swallowed)
    m.active = true;
    return m;
}

double h3_prof_end_sync(sycl::queue& q, H3ProfMark& m, bool* ok_out = nullptr) {
    if (ok_out) *ok_out = false;
    if (!m.active) return 0.0;
    m.active = false;
    std::optional<sycl::event> b0 = std::move(m.b0);
    sycl::event b1 = q.ext_oneapi_submit_barrier();
    b1.wait_and_throw();                        // sync failures ALWAYS propagate to caller's error handling
    if (!b0) return 0.0;
    uint64_t ta = 0, tb = 0;
    try {
        ta = b0->get_profiling_info<sycl::info::event_profiling::command_start>();
        tb = b1.get_profiling_info<sycl::info::event_profiling::command_end>();
    } catch (...) {
        return 0.0;                             // only unavailable timestamps count as missing measurements
    }
    if (tb < ta) return 0.0;
    if (ok_out) *ok_out = true;
    return static_cast<double>(tb - ta) * 1e-6;
}

// Per-duet stack-local incomplete flag RAII binders: zero shared cross-duet state, zero re-entrant serial cross-talk.
struct H3IncSinkGuard {
    std::atomic<bool>* prev = nullptr;
    bool active = false;
    explicit H3IncSinkGuard(std::atomic<bool>* sink) noexcept {
        if (sink != nullptr) {
            prev = minimax_h3_dit_dev_prof_set_incomplete_sink(sink);
            active = true;
        }
    }
    ~H3IncSinkGuard() noexcept {
        if (active) (void)minimax_h3_dit_dev_prof_set_incomplete_sink(prev);
    }
};

struct H3IncSinkClearGuard {
    std::atomic<bool>* prev_sink = nullptr;
    bool prev_step_inc = false;
    bool active = false;
    explicit H3IncSinkClearGuard(bool enable) noexcept {
        if (enable) {
            prev_sink = minimax_h3_dit_dev_prof_push_clear(&prev_step_inc);
            active = true;
        }
    }
    ~H3IncSinkClearGuard() noexcept {
        if (active) minimax_h3_dit_dev_prof_pop_clear(prev_sink, prev_step_inc);
    }
};

} // namespace

namespace {

template <class In, class Out>
sycl::event launch_projection(sycl::queue& q, const In* a, const float* w, const float* b, const int32_t* in_rows, const int32_t* out_rows, Out* out,
                              int M, int tokens, int N, int K) {
    using Kernel = gpu::F32ProjKernel<In, Out>;
    vid::gpu::check_queue(q);
    vid::detail::check_extent(N, K);
    require(w && b, "null projection weight");
    const size_t out_bytes = sz(out_rows ? tokens : M) * sz(N) * sizeof(Out);
    const int32_t* rows = in_rows ? in_rows : out_rows;
    require(!vid::detail::ranges_overlap(w, sz(N) * sz(K) * 4, out, out_bytes) && !vid::detail::ranges_overlap(b, sz(N) * 4, out, out_bytes) &&
                !vid::detail::ranges_overlap(rows, sz(M) * 4, out, out_bytes),
            "a projection output overlaps an input");
    constexpr size_t kWg = vid::gpu::kWg, cols = Kernel::kSubGroups * Kernel::NT;
    const size_t gm = (sz(M) + Kernel::MT - 1) / Kernel::MT, gn = (sz(N) + cols - 1) / cols;
    return q.parallel_for(sycl::nd_range<2>({gm, gn * kWg}, {1, kWg}), Kernel{{}, a, w, b, in_rows, out_rows, out, M, N, K});
}

} // namespace

sycl::event launch_minimax_h3_scatter_rows(sycl::queue& q, const uint16_t* src, const int32_t* rows, uint16_t* x, int M, int tokens, int D) {
    vid::gpu::check_queue(q);
    vid::detail::check_extent(M, D);
    check_minimax_h3_rows(src, sz(D) * 2, rows, x, sz(D) * 2, M, tokens);
    require(!vid::detail::ranges_overlap(rows, sz(M) * 4, x, sz(tokens) * sz(D) * 2), "scattered rows overlap their index");
    const bool wide = D % gpu::kWide == 0 && vid::aligned16(src) && vid::aligned16(x);
    const int units = wide ? D / gpu::kWide : D;
    const vid::RowGrid g = vid::row_grid(sz(M), sz(units));
    return q.parallel_for(sycl::nd_range<2>({g.global[0], g.global[1]}, {g.local[0], g.local[1]}),
                          gpu::ScatterRowsKernel{{}, src, rows, x, D, units, wide});
}

sycl::event launch_minimax_h3_project_in(sycl::queue& q, const float* a, const float* w, const float* b, const int32_t* rows, uint16_t* x, int M,
                                         int tokens, int N, int K) {
    vid::detail::check_extent(N, K);
    check_minimax_h3_rows(a, sz(K) * 4, rows, x, sz(N) * 2, M, tokens);
    return launch_projection<float, uint16_t>(q, a, w, b, nullptr, rows, x, M, tokens, N, K);
}

sycl::event launch_minimax_h3_project_out(sycl::queue& q, const uint16_t* x, const float* w, const float* b, const int32_t* rows, float* out,
                                          int M, int tokens, int N, int K) {
    vid::detail::check_extent(N, K);
    check_minimax_h3_rows(out, sz(N) * 4, rows, x, sz(K) * 2, M, tokens);
    return launch_projection<uint16_t, float>(q, x, w, b, rows, nullptr, out, M, tokens, N, K);
}

// ---------------------------------------------------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------------------------------------------------
namespace {

// See MiniMaxH3PipelineCpuOps.
struct PipelineGpuOps : MiniMaxH3GpuOps {
    void scatter_rows(const uint16_t* src, const int32_t* rows, uint16_t* x, int M, int tokens, int D) {
        launch_minimax_h3_scatter_rows(q_, src, rows, x, M, tokens, D);
    }
    void project_in(const float* a, const float* w, const float* b, const int32_t* rows, uint16_t* x, int M, int tokens, int N, int K) {
        launch_minimax_h3_project_in(q_, a, w, b, rows, x, M, tokens, N, K);
    }
    void project_out(const uint16_t* x, const float* w, const float* b, const int32_t* rows, float* out, int M, int tokens, int N, int K) {
        launch_minimax_h3_project_out(q_, x, w, b, rows, out, M, tokens, N, K);
    }
};

using Clock = std::chrono::steady_clock;

// Returns the milliseconds since `from` and restarts it.
double lap(Clock::time_point& from) {
    const Clock::time_point now = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - from).count();
    from = now;
    return ms;
}

// Hands out 64-byte aligned pieces of one allocation. Without a base it only adds up their size.
struct Arena {
    std::byte* base = nullptr;
    uint64_t bytes = 0;

    std::byte* take(uint64_t n) {
        std::byte* p = base ? base + bytes : nullptr;
        bytes += (n + 63) / 64 * 64;
        return p;
    }
    template <class T>
    void take(T*& slot, size_t elems) {
        slot = reinterpret_cast<T*>(take(uint64_t{elems} * sizeof(T)));
    }
};

// What a card holds besides its blocks. The hidden states are on every card; the rest is only on the first or the last one.
struct CardMemory {
    uint16_t* x = nullptr;                                              // [tokens][hidden]
    // First card
    MiniMaxH3HeadWeights head;
    MiniMaxH3Scratch scratch;                                           // for the text rows
    uint16_t *text_states = nullptr, *text = nullptr;                   // [text rows][text_dim], [text rows][hidden]
    // Last card
    MiniMaxH3TailWeights tail;
    uint16_t* modulation = nullptr;                                     // [2 timesteps][2 * hidden]
    // First and last card: latents on the way in, velocities on the way out, and the row indices
    float *video = nullptr, *audio = nullptr;
    int32_t *text_rows = nullptr, *video_rows = nullptr, *audio_rows = nullptr;

    MiniMaxH3Rows rows(const MiniMaxH3PackedLayout& l) const {
        MiniMaxH3Rows r = minimax_h3_rows(l);
        r.text = text_rows;
        r.video = video_rows;
        r.audio = audio_rows;
        return r;
    }
};

struct Card {
    sycl::queue q;
    std::shared_ptr<ltx25::AsyncErrorLatch> latch;
    // Which Level Zero runners the stage came with: they are not thread-safe, so a pair must not share them.
    const void *l0_gemm = nullptr, *l0_fa2 = nullptr;
    CardMemory m;
    uint64_t bytes = 0;
    // The only host side of this card's copies after the load, so that two cards can copy at once. hop() also lends it to the queue of
    // the card it copies to.
    std::unique_ptr<std::vector<std::byte>> host;
    ltx25::PostFreeDrain post_free;                 // before the allocations: runs after they are freed
    ltx25::DevAlloc<std::byte> memory;
    std::unique_ptr<MiniMaxH3BlockRunner> runner;   // destroyed before the memory it was given
    ltx25::QueueDrain drain{q};                     // last member: destroyed first

    Card(const MiniMaxH3PipelineStage& s, size_t chunk)
        : q(s.queue), latch(s.async_latch), l0_gemm(s.l0_gemm), l0_fa2(s.l0_fa2.ctx), host(std::make_unique<std::vector<std::byte>>(chunk)) {}

    void wait(const char* where) {
        q.wait_and_throw();
        latch->throw_if_failed(where);
    }
};

} // namespace

struct MiniMaxH3DitPipeline::Impl {
    MiniMaxH3PipelineConfig cfg;
    MiniMaxH3PipelineLimits limits;
    std::vector<std::pair<int, int>> ranges;
    std::vector<std::unique_ptr<Card>> cards;
    MiniMaxH3PackedLayout layout;
    bool ready = false;                             // set_clip() succeeded
    bool broken = false;                            // a card failed

    // Memory that a card may still use is leaked, never freed. One card that does not drain leaks the staging of all of them: hop() makes
    // a queue read the staging of the card before it.
    ~Impl() {
        bool idle = true;
        for (auto& c : cards) {
            const bool drained = (!c->runner || (c->runner->drain_l0() && !c->runner->quarantined())) && ltx25::QueueDrain::drain(c->q);
            if (!drained) {
                if (c->runner) c->runner->quarantine();
                c->memory.leak();
            }
            idle &= drained;
        }
        if (!idle)
            for (auto& c : cards) (void)c->host.release();
    }

    Card& head() { return *cards.front(); }
    Card& tail() { return *cards.back(); }

    void usable() const { require(!broken, "the pipeline failed earlier and is unusable"); }

    // The copies wait and touch only the state of the cards they are given: two threads may copy for two cards.
    static void to_card(Card& c, void* dst, const void* src, size_t bytes) {
        std::vector<std::byte>& host = *c.host;
        for (size_t at = 0; at < bytes; at += host.size()) {
            const size_t n = std::min(host.size(), bytes - at);
            std::memcpy(host.data(), static_cast<const std::byte*>(src) + at, n);
            c.q.memcpy(static_cast<std::byte*>(dst) + at, host.data(), n);
            c.wait("MiniMax-H3 upload");
        }
    }
    static void to_host(Card& c, void* dst, const void* src, size_t bytes) {
        std::vector<std::byte>& host = *c.host;
        for (size_t at = 0; at < bytes; at += host.size()) {
            const size_t n = std::min(host.size(), bytes - at);
            c.q.memcpy(host.data(), static_cast<const std::byte*>(src) + at, n);
            c.wait("MiniMax-H3 download");
            std::memcpy(static_cast<std::byte*>(dst) + at, host.data(), n);
        }
    }
    // Uses both cards: no other thread may.
    static double hop(Card& from, Card& to, size_t bytes) {
        H3ProfMark hm = h3_prof_begin(to.q);
        std::vector<std::byte>& host = *from.host;
        for (size_t at = 0; at < bytes; at += host.size()) {
            const size_t n = std::min(host.size(), bytes - at);
            from.q.memcpy(host.data(), reinterpret_cast<const std::byte*>(from.m.x) + at, n);
            from.wait("MiniMax-H3 card-to-host copy");
            to.q.memcpy(reinterpret_cast<std::byte*>(to.m.x) + at, host.data(), n);
            to.wait("MiniMax-H3 host-to-card copy");
        }
        bool ok = false;
        const double ms = h3_prof_end_sync(to.q, hm, &ok);
        if (h3_pipe_prof_on()) {
            if (ok) minimax_h3_dit_dev_prof_add_stage(1, ms);
            else minimax_h3_dit_dev_prof_note_incomplete();
        }
        return ms;
    }

    // The pieces of a clip, the same for forward() and denoise_pair(). Each uses one card.
    static void upload_rows(Card& c, const MiniMaxH3Rows& n) {
        to_card(c, c.m.video_rows, n.video, sz(n.videos) * 4);
        to_card(c, c.m.audio_rows, n.audio, sz(n.audios) * 4);
        if (c.m.text_rows) to_card(c, c.m.text_rows, n.text, sz(n.texts) * 4);      // first card
    }
    // Leaves the refined text in head.m.text.
    void refine_text(std::span<const uint16_t> states, int texts) {
        Card& c = head();
        to_card(c, c.m.text_states, states.data(), states.size_bytes());
        // ESIMD kernels only: a prompt is too short for the Level Zero ones, and this runs once per clip.
        MiniMaxH3GpuOps ops{c.q};
        run_minimax_h3_text(ops, cfg, c.m.head, c.m.text_states, c.m.text, texts, c.m.scratch);
        c.wait("MiniMax-H3 text refiner");
    }
    double embed(const MiniMaxH3PackedLayout& l, std::span<const float> video, std::span<const float> audio) {
        Card& c = head();
        H3ProfMark em = h3_prof_begin(c.q);
        to_card(c, c.m.video, video.data(), video.size_bytes());
        to_card(c, c.m.audio, audio.data(), audio.size_bytes());
        PipelineGpuOps ops{{c.q}};
        run_minimax_h3_embed(ops, cfg, c.m.head, c.m.text, c.m.video, c.m.audio, c.m.rows(l), c.m.x);
        c.wait("MiniMax-H3 embedding");
        bool ok = false;
        const double ms = h3_prof_end_sync(c.q, em, &ok);
        if (h3_pipe_prof_on()) {
            if (ok) minimax_h3_dit_dev_prof_add_stage(0, ms);
            else minimax_h3_dit_dev_prof_note_incomplete();
        }
        return ms;
    }
    double final_layer(const MiniMaxH3PackedLayout& l, std::span<const float> timesteps, std::span<const MiniMaxH3Segment> segments,
                       std::span<float> video_velocity, std::span<float> audio_velocity) {
        Card& c = tail();
        H3ProfMark fm = h3_prof_begin(c.q);
        PipelineGpuOps ops{{c.q}};
        run_minimax_h3_final(ops, cfg, c.m.tail, timesteps, segments, c.m.rows(l), c.m.x, c.m.modulation, c.m.video, c.m.audio);
        c.wait("MiniMax-H3 final layer");
        to_host(c, video_velocity.data(), c.m.video, video_velocity.size_bytes());
        to_host(c, audio_velocity.data(), c.m.audio, audio_velocity.size_bytes());
        bool ok = false;
        const double ms = h3_prof_end_sync(c.q, fm, &ok);
        if (h3_pipe_prof_on()) {
            if (ok) minimax_h3_dit_dev_prof_add_stage(3, ms);
            else minimax_h3_dit_dev_prof_note_incomplete();
        }
        return ms;
    }

    // Lays out one card's memory. The first pass, without a base, only measures it.
    void plan(CardMemory& m, bool first, bool last, const std::vector<MiniMaxH3OuterTensor>& weights, Arena& a) const {
        const size_t D = sz(cfg.dit.hidden), texts = sz(limits.text_rows), videos = sz(limits.video_rows), audios = sz(limits.audio_rows);
        a.take(m.x, sz(limits.tokens()) * D);
        for (const MiniMaxH3OuterTensor& t : weights) t.bind(a.take(t.bytes()));
        a.take(m.video, videos * sz(cfg.video_dim()));
        a.take(m.audio, audios * sz(cfg.audio_channels));
        a.take(m.video_rows, videos);
        a.take(m.audio_rows, audios);
        if (first) {
            a.take(m.text_rows, texts);
            a.take(m.text_states, texts * sz(cfg.dit.text_dim));
            a.take(m.text, texts * D);
            plan_minimax_h3_scratch(cfg.dit, {limits.text_rows, 1, 0}, m.scratch, [&](uint16_t*& slot, size_t elems) { a.take(slot, elems); });
        }
        if (last) a.take(m.modulation, 2 * sz(cfg.final_adaln_dim()));
    }
};

MiniMaxH3DitPipeline::MiniMaxH3DitPipeline(const std::vector<MiniMaxH3PipelineStage>& stages, const SingleSafetensorsFile& file,
                                           const MiniMaxH3PipelineLimits& limits, const MiniMaxH3PipelineConfig& config,
                                           const MiniMaxH3PipelineOptions& options)
    : impl_(std::make_unique<Impl>()) {
    Impl& p = *impl_;
    config.validate();
    limits.validate();
    p.cfg = config;
    p.limits = limits;
    require(!stages.empty() && stages.size() <= 64, "the pipeline needs 1 to 64 cards");
    p.ranges = minimax_h3_stage_ranges(config.dit.blocks, static_cast<int>(stages.size()), options.splits);
    require(options.transfer_chunk > 0 && options.transfer_chunk <= kMiniMaxH3TransferChunk && options.transfer_chunk % 64 == 0,
            "transfer_chunk must be a multiple of 64 bytes, at most 64 MiB");
    for (size_t i = 0; i < stages.size(); ++i) {
        require(stages[i].async_latch != nullptr && stages[i].queue.is_in_order(), "every card needs an in-order queue and its error latch");
        stages[i].l0_fa2.validate();
        for (size_t j = 0; j < i; ++j) require(!(stages[i].queue == stages[j].queue), "two stages share a queue");
    }
    const std::string prefix = minimax_h3_dit_prefix(file);
    // One staging buffer per card, together at most kMiniMaxH3TransferChunk. At most 64 cards, so a share is at least 1 MiB.
    const size_t chunk = std::min(options.transfer_chunk, (kMiniMaxH3TransferChunk / stages.size()) & ~size_t{63});
    const MiniMaxH3TensorReader reader(file);

    for (size_t i = 0; i < stages.size(); ++i) {
        const bool first = i == 0, last = i + 1 == stages.size();
        Card& c = *p.cards.emplace_back(std::make_unique<Card>(stages[i], chunk));
        std::vector<MiniMaxH3OuterTensor> want;
        if (first) want = minimax_h3_head_tensors(p.cfg, c.m.head);
        if (last)
            for (MiniMaxH3OuterTensor& t : minimax_h3_tail_tensors(p.cfg, c.m.tail)) want.push_back(std::move(t));
        const std::vector<const StTensor*> have = bind_minimax_h3_outer(file, prefix, want);
        Arena arena;
        const auto place = [&] {
            // The middle cards only pass the hidden states through.
            if (first || last) p.plan(c.m, first, last, want, arena);
            else arena.take(c.m.x, sz(limits.tokens()) * sz(config.dit.hidden));
        };
        place();
        const uint64_t bytes = arena.bytes;

        // The runner checks the free memory for both before it allocates anything.
        MiniMaxH3RunnerOptions ro;
        ro.layouts = options.layouts;
        ro.vram_reserve_bytes = options.vram_reserve_bytes + bytes;
        ro.l0_gemm = stages[i].l0_gemm;
        ro.l0_fa2 = stages[i].l0_fa2;
        ro.async_latch = c.latch;
        c.post_free.armed = true;
        c.runner = std::make_unique<MiniMaxH3BlockRunner>(c.q, file, p.ranges[i].first, p.ranges[i].second,
                                                          MiniMaxH3Limits{limits.tokens(), 2, limits.gemm_rows}, config.dit, ro);
        require_minimax_h3_free_vram(c.q, bytes, options.vram_reserve_bytes);
        c.memory = {c.q, static_cast<size_t>(bytes)};
        arena = {c.memory.get(), 0};
        place();
        c.bytes = bytes + c.runner->device_bytes();

        ltx25::ScopedHostStage<std::byte> staging(kMiniMaxH3UploadChunk, {&c.q});
        for (size_t t = 0; t < want.size(); ++t) {
            std::byte* dst = want[t].slot32 ? reinterpret_cast<std::byte*>(const_cast<float*>(*want[t].slot32))
                                            : reinterpret_cast<std::byte*>(const_cast<uint16_t*>(*want[t].slot16));
            upload_minimax_h3_tensor(c.q, reader, *have[t], dst, staging, c.latch.get());
        }
        if (first) {
            const std::vector<uint16_t> ones(sz(config.dit.hidden), vid::f32_to_bf16(1.0f));       // see run_minimax_h3_text
            p.to_card(c, c.m.scratch.modulation, ones.data(), ones.size() * 2);
        }
        c.wait("MiniMax-H3 pipeline load");
    }
}

MiniMaxH3DitPipeline::~MiniMaxH3DitPipeline() = default;

const std::vector<std::pair<int, int>>& MiniMaxH3DitPipeline::block_ranges() const { return impl_->ranges; }

MiniMaxH3BlockRunner& MiniMaxH3DitPipeline::runner(int card) {
    require(card >= 0 && sz(card) < impl_->cards.size(), "no such card");
    return *impl_->cards[sz(card)]->runner;
}

uint64_t MiniMaxH3DitPipeline::device_bytes(int card) const {
    require(card >= 0 && sz(card) < impl_->cards.size(), "no such card");
    return impl_->cards[sz(card)]->bytes;
}

void MiniMaxH3DitPipeline::set_clip(const MiniMaxH3PackedLayout& layout, std::span<const uint16_t> text_states) {
    Impl& p = *impl_;
    p.usable();
    check_minimax_h3_layout(layout);
    const MiniMaxH3Rows n = minimax_h3_rows(layout);
    require(n.texts <= p.limits.text_rows && n.videos <= p.limits.video_rows && n.audios <= p.limits.audio_rows, "the clip exceeds the limits");
    require(text_states.size() == sz(n.texts) * sz(p.cfg.dit.text_dim), "the text states do not match the layout");
    const MiniMaxH3Rope rope = build_minimax_h3_rope(p.cfg.dit, layout.positions_f32());
    p.ready = false;
    try {
        for (auto& c : p.cards) c->runner->set_rope(rope);
        p.upload_rows(p.head(), n);
        if (p.cards.size() > 1) p.upload_rows(p.tail(), n);
        p.refine_text(text_states, n.texts);
    } catch (...) {
        p.broken = true;
        throw;
    }
    p.layout = layout;
    p.ready = true;
}

MiniMaxH3ForwardTiming MiniMaxH3DitPipeline::forward(float t_video, float t_audio, std::span<const float> video, std::span<const float> audio,
                                                     std::span<float> video_velocity, std::span<float> audio_velocity) {
    Impl& p = *impl_;
    p.usable();
    require(p.ready, "set_clip() comes first");
    check_minimax_h3_streams(p.cfg, p.layout, video.size(), audio.size());
    check_minimax_h3_streams(p.cfg, p.layout, video_velocity.size(), audio_velocity.size());
    require(!vid::detail::ranges_overlap(video_velocity.data(), video_velocity.size_bytes(), audio_velocity.data(), audio_velocity.size_bytes()),
            "velocity output buffers must not overlap");
    const MiniMaxH3RowTimesteps rt = minimax_h3_row_timesteps(p.layout, t_video, t_audio);
    const std::vector<MiniMaxH3Segment> segments = minimax_h3_segments(rt.adaln_indices), final_segments = minimax_h3_segments(rt.timestep_indices);
    const size_t hidden_bytes = sz(p.layout.tokens) * sz(p.cfg.dit.hidden) * 2;

    MiniMaxH3ForwardTiming timing;
    const Clock::time_point start = Clock::now();
    Clock::time_point at = start;
    const bool prof_on = h3_pipe_prof_on() && p.head().q.has_property<sycl::property::queue::enable_profiling>();
    try {
        // Isolate serial forward() from any inherited outer duet sink (e.g. re-entrant call from on_step).
        H3IncSinkClearGuard isolate_serial(prof_on);
        // Full step wall-aligned device span on the head queue timeline (never a sum of disconnected intervals).
        if (prof_on) minimax_h3_dit_dev_prof_step_begin();
        H3ProfMark step_m = h3_prof_begin(p.head().q);

        (void)p.embed(p.layout, video, audio);
        timing.embed_ms = lap(at);

        for (size_t i = 0; i < p.cards.size(); ++i) {
            if (i > 0) (void)p.hop(*p.cards[i - 1], *p.cards[i], hidden_bytes);
            timing.transfer_ms += lap(at);
            p.cards[i]->runner->run({p.layout.tokens, p.cards[i]->m.x, rt.timesteps, segments});     // waits, drains L0, records block span
            timing.blocks_ms.push_back(lap(at));
        }

        (void)p.final_layer(p.layout, rt.timesteps, final_segments, video_velocity, audio_velocity);
        timing.final_ms = lap(at);
        if (prof_on) {
            bool step_span_ok = false;
            const double step_span_ms = h3_prof_end_sync(p.head().q, step_m, &step_span_ok);
            minimax_h3_dit_dev_prof_add_step(step_span_ms, 1, step_span_ok);
        }
    } catch (...) {
        p.broken = true;
        throw;
    }
    timing.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return timing;
}

void MiniMaxH3DitPipeline::denoise(MiniMaxH3Latents& latents, const MiniMaxH3Scheduler& scheduler,
                                   const std::function<void(int, int, const MiniMaxH3ForwardTiming&)>& on_step) {
    require(impl_->ready, "set_clip() comes first");
    check_minimax_h3_streams(impl_->cfg, impl_->layout, latents.video.size(), latents.audio.size());
    MiniMaxH3ForwardTiming timing;
    minimax_h3_denoise(
        scheduler, latents.video, latents.audio,
        [&](float tv, float ta, std::span<float> v, std::span<float> a) { timing = forward(tv, ta, latents.video, latents.audio, v, a); },
        [&](int step, int steps) {
            if (on_step) on_step(step, steps, timing);
        });
}

// THREADS. minimax_h3_run_parallel() runs stage 0 (first card) and stage 1 (last card) at once. Each stage uses only its own Card (queue,
// memory, staging, block runner, Level Zero runners) and its own slot of `clips`; the other slot belongs to the other thread until the
// join. A queue is used by different threads over time but never by two at once, and the join orders them. Between the cards the block
// runner shares only read-only function tables and the atomic counter of failed drains (minimax_h3_dit_tu.cpp, xe2_video_l0_*.hpp,
// l0_kernel_dispatch.hpp, ltx25_loader.hpp).
void MiniMaxH3DitPipeline::denoise_pair(MiniMaxH3PairClip a, MiniMaxH3PairClip b, const MiniMaxH3Scheduler& scheduler,
                                        const std::function<void(int, int)>& on_step) {
    Impl& p = *impl_;
    p.usable();
    require(p.cards.size() == 2, "denoise_pair() needs exactly two cards");
    Card &head = p.head(), &tail = p.tail();
    require((!head.l0_gemm || head.l0_gemm != tail.l0_gemm) && (!head.l0_fa2 || head.l0_fa2 != tail.l0_fa2),
            "denoise_pair() needs a Level Zero runner per card");
    check_minimax_h3_pair(p.cfg, p.limits, a, b);
    const std::vector<float> sv = scheduler.video_sigmas(), sa = scheduler.audio_sigmas();
    require(sv.size() == sa.size() && sv.size() >= 2, "the two schedules have different lengths");

    struct Slot {
        const MiniMaxH3PackedLayout& layout;
        MiniMaxH3Latents& latents;
        MiniMaxH3Rows rows;                                         // host pointers
        size_t hidden_bytes;
        std::vector<uint16_t> text;                                 // refined, BF16 [text rows][hidden]
        std::vector<float> video_velocity, audio_velocity;
        MiniMaxH3RowTimesteps rt{};                                 // of the step the slot is in
        std::vector<MiniMaxH3Segment> segments{}, final_segments{};
    };
    const size_t D = sz(p.cfg.dit.hidden);
    const auto make_slot = [&](const MiniMaxH3PairClip& c) {
        return Slot{*c.layout, *c.latents, minimax_h3_rows(*c.layout), sz(c.layout->tokens) * D * 2,
                    std::vector<uint16_t>(c.layout->text_indices.size() * D), std::vector<float>(c.latents->video.size()),
                    std::vector<float>(c.latents->audio.size())};
    };
    std::array<Slot, 2> clips{make_slot(a), make_slot(b)};
    // Equal layouts: slot 0's table and row indices stay on the cards for both.
    const bool same_layout = minimax_h3_same_layout(*a.layout, *b.layout);
    std::array<MiniMaxH3Rope, 2> ropes;
    ropes[0] = build_minimax_h3_rope(p.cfg.dit, a.layout->positions_f32());
    if (!same_layout) ropes[1] = build_minimax_h3_rope(p.cfg.dit, b.layout->positions_f32());
    const auto place = [&](Card& c, int slot) {                     // the layout of a slot on one card
        Impl::upload_rows(c, clips[sz(slot)].rows);
        c.runner->set_rope(ropes[sz(slot)]);
    };

    const bool prof_on = h3_pipe_prof_on() && head.q.has_property<sycl::property::queue::enable_profiling>();
    std::atomic<bool> pair_incomplete{false};
    std::atomic<bool>* const duet_sink = prof_on ? &pair_incomplete : nullptr;

    int head_slot = 0, tail_slot = 0;                               // whose state each card holds; one thread each
    const auto stage0 = [&](int slot, int step) {
        H3IncSinkGuard sink_guard(duet_sink);
        Slot& s = clips[sz(slot)];
        if (head_slot != slot) {
            Impl::to_card(head, head.m.text, s.text.data(), s.text.size() * 2);
            if (!same_layout) place(head, slot);
            head_slot = slot;
        }
        s.rt = minimax_h3_row_timesteps(s.layout, 1.0f - sv[sz(step)], 1.0f - sa[sz(step)]);
        s.segments = minimax_h3_segments(s.rt.adaln_indices);
        s.final_segments = minimax_h3_segments(s.rt.timestep_indices);
        p.embed(s.layout, s.latents.video, s.latents.audio);
        head.runner->run({s.layout.tokens, head.m.x, s.rt.timesteps, s.segments});      // waits
    };
    const auto stage1 = [&](int slot, int) {
        H3IncSinkGuard sink_guard(duet_sink);
        Slot& s = clips[sz(slot)];
        if (tail_slot != slot) {
            if (!same_layout) place(tail, slot);
            tail_slot = slot;
        }
        tail.runner->run({s.layout.tokens, tail.m.x, s.rt.timesteps, s.segments});      // waits
        p.final_layer(s.layout, s.rt.timesteps, s.final_segments, s.video_velocity, s.audio_velocity);
    };
    const auto hop = [&](int slot, int) {
        H3IncSinkGuard sink_guard(duet_sink);
        Impl::hop(head, tail, clips[sz(slot)].hidden_bytes);
    };
    const auto finalize = [&](int slot, int step) {
        Slot& s = clips[sz(slot)];
        minimax_h3_apply_velocity(sz(step), sv, sa, s.latents.video, s.latents.audio, s.video_velocity, s.audio_velocity);
    };

    p.ready = false;                // the cards no longer hold the clip of set_clip()
    try {
        // Slot 0 last: the first card then holds its text for the first step.
        for (const int slot : {1, 0}) {
            Slot& s = clips[sz(slot)];
            p.refine_text(slot == 0 ? a.text_states : b.text_states, s.rows.texts);
            Impl::to_host(head, s.text.data(), head.m.text, s.text.size() * 2);
        }
        place(head, 0);
        place(tail, 0);
        // Paired (duet) jobs count in total DiT steps and full-step device span. Bracket the whole denoise_pair loop
        // ONCE with start/end barriers + wait_and_throw() on head.q (no cross-job callback interval double-charge):
        // record the single paired elapsed duration once and steps += 2 * steps_executed, so per-job dev_ms_step is
        // pair_ms / (2 * steps_executed) = 0.5 * pair_ms_per_iter.
        if (prof_on) {
            H3IncSinkGuard caller_guard(&pair_incomplete);
            head.q.wait_and_throw();
            H3ProfMark pair_m = h3_prof_begin(head.q);
            uint64_t steps_executed = 0;
            const auto prof_on_step = [&](int step, int steps_cb) {
                if (on_step) {
                    H3IncSinkClearGuard clear_cb(true);
                    on_step(step, steps_cb);
                }
                steps_executed = static_cast<uint64_t>(step) + 1;
            };
            try {
                minimax_h3_denoise_pair_schedule(scheduler, stage0, stage1, hop, finalize, prof_on_step);
            } catch (...) {
                pair_m.b0.reset();
                pair_m.active = false;
                throw;
            }
            bool pair_ok = false;
            const double pair_ms = h3_prof_end_sync(head.q, pair_m, &pair_ok);   // end barrier + b1.wait_and_throw()
            // All duet worker threads are joined before here; pair_incomplete reflects ONLY this duet's workers/caller.
            const bool duet_inc = pair_incomplete.load(std::memory_order_acquire);
            if (pair_ok && steps_executed > 0 && !duet_inc) minimax_h3_dit_dev_prof_add_duet_step(pair_ms, 2 * steps_executed, true);
            else minimax_h3_dit_dev_prof_add_duet_step(0.0, 2, false);
        } else {
            // B70_PROF=0 (or non-profiling queue): pass on_step straight through — no barriers and NO temporary
            // std::function closure construction/heap allocation; stage helpers early-out on B70_PROF=0 too.
            minimax_h3_denoise_pair_schedule(scheduler, stage0, stage1, hop, finalize, on_step);
        }
    } catch (...) {
        p.broken = true;            // no thread is left: every worker was joined
        throw;
    }
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
