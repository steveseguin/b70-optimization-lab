// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_pipeline_tu.cpp — compiles the MiniMax-H3 pipeline. Link it with minimax_h3_dit_tu.cpp, which has the kernels of
// the blocks and of the token refiner; not in the build scripts yet.
//
// Kernels: 3 (limit: below 20)
//   F32Proj x2 (FP32 -> BF16, BF16 -> FP32), ScatterRows
#include "minimax_h3_pipeline.hpp"

#include <chrono>

namespace b70::minimax_h3 {

#ifndef B70_SHARED_HOST_ONLY

using detail::require;
using detail::sz;

// ---------------------------------------------------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------------------------------------------------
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
    CardMemory m;
    uint64_t bytes = 0;
    ltx25::PostFreeDrain post_free;                 // before the allocations: runs after they are freed
    ltx25::DevAlloc<std::byte> memory;
    std::unique_ptr<MiniMaxH3BlockRunner> runner;   // destroyed before the memory it was given
    ltx25::QueueDrain drain{q};                     // last member: destroyed first

    explicit Card(const MiniMaxH3PipelineStage& s) : q(s.queue), latch(s.async_latch) {}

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
    std::unique_ptr<std::vector<std::byte>> host;   // the only host side of the copies after the load
    MiniMaxH3PackedLayout layout;
    bool ready = false;                             // set_clip() succeeded
    bool broken = false;                            // a card failed

    // Memory that a card may still use is leaked, never freed.
    ~Impl() {
        bool idle = true;
        for (auto& c : cards) {
            const bool drained = (!c->runner || (c->runner->drain_l0() && !c->runner->quarantined())) && ltx25::QueueDrain::drain(c->q);
            if (!drained) c->memory.leak();
            idle &= drained;
        }
        if (!idle) (void)host.release();
    }

    Card& head() { return *cards.front(); }
    Card& tail() { return *cards.back(); }

    void usable() const { require(!broken, "the pipeline failed earlier and is unusable"); }

    void to_card(Card& c, void* dst, const void* src, size_t bytes) {
        for (size_t at = 0; at < bytes; at += host->size()) {
            const size_t n = std::min(host->size(), bytes - at);
            std::memcpy(host->data(), static_cast<const std::byte*>(src) + at, n);
            c.q.memcpy(static_cast<std::byte*>(dst) + at, host->data(), n);
            c.wait("MiniMax-H3 upload");
        }
    }
    void to_host(Card& c, void* dst, const void* src, size_t bytes) {
        for (size_t at = 0; at < bytes; at += host->size()) {
            const size_t n = std::min(host->size(), bytes - at);
            c.q.memcpy(host->data(), static_cast<const std::byte*>(src) + at, n);
            c.wait("MiniMax-H3 download");
            std::memcpy(static_cast<std::byte*>(dst) + at, host->data(), n);
        }
    }
    void hop(Card& from, Card& to, size_t bytes) {
        for (size_t at = 0; at < bytes; at += host->size()) {
            const size_t n = std::min(host->size(), bytes - at);
            from.q.memcpy(host->data(), reinterpret_cast<const std::byte*>(from.m.x) + at, n);
            from.wait("MiniMax-H3 card-to-host copy");
            to.q.memcpy(reinterpret_cast<std::byte*>(to.m.x) + at, host->data(), n);
            to.wait("MiniMax-H3 host-to-card copy");
        }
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
    p.host = std::make_unique<std::vector<std::byte>>(options.transfer_chunk);
    const MiniMaxH3TensorReader reader(file);

    for (size_t i = 0; i < stages.size(); ++i) {
        const bool first = i == 0, last = i + 1 == stages.size();
        Card& c = *p.cards.emplace_back(std::make_unique<Card>(stages[i]));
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
        for (Card* c : {&p.head(), &p.tail()}) {
            p.to_card(*c, c->m.video_rows, n.video, sz(n.videos) * 4);
            p.to_card(*c, c->m.audio_rows, n.audio, sz(n.audios) * 4);
        }
        Card& head = p.head();
        p.to_card(head, head.m.text_rows, n.text, sz(n.texts) * 4);
        p.to_card(head, head.m.text_states, text_states.data(), text_states.size_bytes());
        // ESIMD kernels only: a prompt is too short for the Level Zero ones, and this runs once per clip.
        MiniMaxH3GpuOps ops{head.q};
        run_minimax_h3_text(ops, p.cfg, head.m.head, head.m.text_states, head.m.text, n.texts, head.m.scratch);
        head.wait("MiniMax-H3 text refiner");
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
    try {
        Card &head = p.head(), &tail = p.tail();
        p.to_card(head, head.m.video, video.data(), video.size_bytes());
        p.to_card(head, head.m.audio, audio.data(), audio.size_bytes());
        PipelineGpuOps head_ops{{head.q}};
        run_minimax_h3_embed(head_ops, p.cfg, head.m.head, head.m.text, head.m.video, head.m.audio, head.m.rows(p.layout), head.m.x);
        head.wait("MiniMax-H3 embedding");
        timing.embed_ms = lap(at);

        for (size_t i = 0; i < p.cards.size(); ++i) {
            if (i > 0) p.hop(*p.cards[i - 1], *p.cards[i], hidden_bytes);
            timing.transfer_ms += lap(at);
            p.cards[i]->runner->run({p.layout.tokens, p.cards[i]->m.x, rt.timesteps, segments});     // waits
            timing.blocks_ms.push_back(lap(at));
        }

        PipelineGpuOps tail_ops{{tail.q}};
        run_minimax_h3_final(tail_ops, p.cfg, tail.m.tail, rt.timesteps, final_segments, tail.m.rows(p.layout), tail.m.x, tail.m.modulation,
                             tail.m.video, tail.m.audio);
        tail.wait("MiniMax-H3 final layer");
        p.to_host(tail, video_velocity.data(), tail.m.video, video_velocity.size_bytes());
        p.to_host(tail, audio_velocity.data(), tail.m.audio, audio_velocity.size_bytes());
        timing.final_ms = lap(at);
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

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
