// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_dit_tu.cpp — compiles the MiniMax-H3 block runner. Independent of every other model TU; not in the build
// scripts yet.
//
// Kernels: 22 (limit: below 25)
//   xe2_video_ops.hpp   18   XmxGemm x4 (activation, layout), XmxGemmNarrow x2 (layout), SpmdGemm x2 (layout), PackVnni,
//                            BidirAttn x4 (head_dim, gated), RmsNorm, AdaLn x2 (normalize), GatedAdd x2 (rounding)
//   minimax_h3_dit.hpp   4   SwiGlu, AdalnLerpProjF32, SplitQkv, Rope96
#include "minimax_h3_dit.hpp"

#include <atomic>
#include <cstdlib>
#include <optional>
#include <string>

namespace b70::minimax_h3 {

#ifndef B70_SHARED_HOST_ONLY

bool minimax_h3_dit_dev_prof_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("B70_PROF");
        if (!v || !*v) return false;
        std::string s(v);
        for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return s == "1" || s == "true" || s == "yes" || s == "on";
    }();
    return on;
}

namespace {

using detail::require;
using detail::sz;
using vid::detail::ranges_overlap;

bool h3_dit_prof_on() noexcept {
    return minimax_h3_dit_dev_prof_enabled();
}

double h3_dit_span_ms(const std::optional<sycl::event>& a, const std::optional<sycl::event>& b, bool* ok_out) noexcept {
    if (ok_out) *ok_out = false;
    if (!a || !b) return 0.0;
    uint64_t ta = 0, tb = 0;
    try {
        ta = a->get_profiling_info<sycl::info::event_profiling::command_start>();
        tb = b->get_profiling_info<sycl::info::event_profiling::command_end>();
    } catch (...) {
        return 0.0;     // only timestamp queries may fail soft; queue waits/drains run outside this catch
    }
    if (tb < ta) return 0.0;
    if (ok_out) *ok_out = true;
    return static_cast<double>(tb - ta) * 1e-6;
}

struct H3DitDevAccum {
    std::atomic<uint64_t> steps{0}, incomplete_steps{0};
    std::atomic<double> total{0.0}, embed{0.0}, hop{0.0}, blocks{0.0}, final_layer{0.0};
};

H3DitDevAccum& h3_dit_accum() {
    static H3DitDevAccum a;
    return a;
}

// Per-thread step completeness flag: a failed block/stage timestamp marks only this thread's current step (or the
// active per-duet sink when inside a duet worker/caller lambda) — zero shared cross-duet flag, zero serial cross-talk.
thread_local bool t_h3_step_incomplete = false;
thread_local std::atomic<bool>* t_h3_duet_inc_sink = nullptr;

sycl::nd_range<2> range_of(const vid::RowGrid& g) {
    return sycl::nd_range<2>({g.global[0], g.global[1]}, {g.local[0], g.local[1]});
}

} // namespace

void minimax_h3_dit_dev_prof_add_stage(int kind, double ms) {
    if (!minimax_h3_dit_dev_prof_enabled() || ms <= 0.0) return;
    H3DitDevAccum& a = h3_dit_accum();
    switch (kind) {
        case 0: a.embed.fetch_add(ms, std::memory_order_relaxed); break;
        case 1: a.hop.fetch_add(ms, std::memory_order_relaxed); break;
        case 2: a.blocks.fetch_add(ms, std::memory_order_relaxed); break;
        case 3: a.final_layer.fetch_add(ms, std::memory_order_relaxed); break;
        default: break;
    }
}

void minimax_h3_dit_dev_prof_step_begin() noexcept {
    t_h3_step_incomplete = false;
}

std::atomic<bool>* minimax_h3_dit_dev_prof_set_incomplete_sink(std::atomic<bool>* sink) noexcept {
    std::atomic<bool>* prev = t_h3_duet_inc_sink;
    t_h3_duet_inc_sink = sink;
    return prev;
}

std::atomic<bool>* minimax_h3_dit_dev_prof_push_clear(bool* prev_step_inc) noexcept {
    std::atomic<bool>* prev_sink = t_h3_duet_inc_sink;
    if (prev_step_inc) *prev_step_inc = t_h3_step_incomplete;
    t_h3_duet_inc_sink = nullptr;
    t_h3_step_incomplete = false;
    return prev_sink;
}

void minimax_h3_dit_dev_prof_pop_clear(std::atomic<bool>* prev_sink, bool prev_step_inc) noexcept {
    t_h3_duet_inc_sink = prev_sink;
    t_h3_step_incomplete = prev_step_inc;
}

void minimax_h3_dit_dev_prof_add_duet_step(double span_ms, uint64_t jobs, bool complete) {
    if (!minimax_h3_dit_dev_prof_enabled() || jobs == 0) return;
    H3DitDevAccum& a = h3_dit_accum();
    // Duets track constituent completeness exclusively in their stack-local atomic sink (never t_h3_step_incomplete).
    if (complete && span_ms > 0.0) {
        a.total.fetch_add(span_ms, std::memory_order_relaxed);
        a.steps.fetch_add(jobs, std::memory_order_relaxed);
    } else {
        a.incomplete_steps.fetch_add(1, std::memory_order_relaxed);
    }
}

void minimax_h3_dit_dev_prof_add_step(double span_ms, uint64_t jobs, bool complete) {
    if (!minimax_h3_dit_dev_prof_enabled() || jobs == 0) return;
    H3DitDevAccum& a = h3_dit_accum();
    // `span_ms` is the elapsed span of the bracketed unit (one forward step, or the whole duet loop), recorded ONCE;
    // `jobs` is the job-step count it covers (1 for forward, 2*steps_executed for duet). Missing constituent
    // timestamps set t_h3_step_incomplete (or the per-duet sink for worker threads) and fail this step at most once.
    if (complete && !t_h3_step_incomplete && span_ms > 0.0) {
        a.total.fetch_add(span_ms, std::memory_order_relaxed);
        a.steps.fetch_add(jobs, std::memory_order_relaxed);
    } else {
        a.incomplete_steps.fetch_add(1, std::memory_order_relaxed);
    }
    t_h3_step_incomplete = false;
}

void minimax_h3_dit_dev_prof_note_incomplete() {
    if (!minimax_h3_dit_dev_prof_enabled()) return;
    if (t_h3_duet_inc_sink != nullptr) {
        t_h3_duet_inc_sink->store(true, std::memory_order_release);
    } else {
        t_h3_step_incomplete = true;
    }
}

MinimaxH3DitDevProf minimax_h3_dit_dev_prof_snapshot() {
    H3DitDevAccum& a = h3_dit_accum();
    MinimaxH3DitDevProf out;
    out.steps = a.steps.load(std::memory_order_relaxed);
    out.incomplete_steps = a.incomplete_steps.load(std::memory_order_relaxed);
    out.dev_ms_total = a.total.load(std::memory_order_relaxed);
    out.embed_ms = a.embed.load(std::memory_order_relaxed);
    out.hop_ms = a.hop.load(std::memory_order_relaxed);
    out.blocks_ms = a.blocks.load(std::memory_order_relaxed);
    out.final_layer_ms = a.final_layer.load(std::memory_order_relaxed);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------------------------------------------------
sycl::event launch_minimax_h3_swiglu(sycl::queue& q, const uint16_t* x, uint16_t* out, int tokens, int ffn) {
    vid::gpu::check_queue(q);
    require(x && out && tokens > 0 && ffn > 0 && ffn <= (1 << 24), "bad SwiGLU arguments");
    const size_t bytes = sz(tokens) * sz(ffn) * 2;
    require(!ranges_overlap(x, 2 * bytes, out, bytes), "SwiGLU output overlaps its input");
    const bool wide = ffn % gpu::kWide == 0 && vid::aligned16(x) && vid::aligned16(out);
    const int units = wide ? ffn / gpu::kWide : ffn;
    return q.parallel_for(range_of(vid::row_grid(sz(tokens), sz(units))), gpu::SwiGluKernel{{}, x, out, ffn, units, wide});
}

sycl::event launch_minimax_h3_adaln_lerp_proj(sycl::queue& q, const float* table, int table_rows, float t_norm, const uint16_t* w_f16,
                                              const uint16_t* b_f16, int out_dim, uint16_t* out) {
    vid::gpu::check_queue(q);
    require(table && w_f16 && b_f16 && out && out_dim > 0, "bad AdaLN projection arguments");
    const MiniMaxH3TablePos p = minimax_h3_table_pos(t_norm, table_rows);
    const size_t n = sz(out_dim), rank = kMiniMaxH3AdalnRank;
    require(!ranges_overlap(w_f16, n * rank * 2, out, n * 2) && !ranges_overlap(b_f16, n * 2, out, n * 2) &&
                !ranges_overlap(table, sz(table_rows) * rank * sizeof(float), out, n * 2),
            "AdaLN projection output overlaps an input");
    constexpr size_t kWg = vid::gpu::kWg;
    return q.parallel_for(sycl::nd_range<1>((n + kWg - 1) / kWg * kWg, kWg),
                          gpu::AdalnLerpProjF32Kernel{{}, table + sz(p.row) * rank, w_f16, b_f16, out, p.frac, out_dim});
}

sycl::event launch_minimax_h3_split_qkv(sycl::queue& q, const uint16_t* qkv, uint16_t* query, uint16_t* key, uint16_t* value, int tokens, int inner) {
    vid::gpu::check_queue(q);
    require(qkv && query && key && value && tokens > 0 && inner > 0 && inner <= (1 << 24), "bad QKV split arguments");
    const size_t bytes = sz(tokens) * sz(inner) * 2;
    for (const uint16_t* o : {query, key, value}) require(!ranges_overlap(qkv, 3 * bytes, o, bytes), "a QKV split output overlaps its input");
    require(!ranges_overlap(query, bytes, key, bytes) && !ranges_overlap(query, bytes, value, bytes) && !ranges_overlap(key, bytes, value, bytes),
            "QKV split outputs overlap");
    const bool wide = inner % gpu::kWide == 0 && vid::aligned16(qkv) && vid::aligned16(query) && vid::aligned16(key) && vid::aligned16(value);
    const int units = wide ? inner / gpu::kWide : inner;
    return q.parallel_for(range_of(vid::row_grid(sz(tokens), sz(units))), gpu::SplitQkvKernel{{}, qkv, query, key, value, inner, units, wide});
}

sycl::event launch_minimax_h3_rope_partial(sycl::queue& q, uint16_t* x, const uint16_t* cos, const uint16_t* sin, int tokens, int heads,
                                           int head_dim, int half) {
    vid::gpu::check_queue(q);
    const size_t vectors = check_minimax_h3_rope_partial(x, cos, sin, tokens, heads, head_dim, half);
    // Every vector and every table row must start at a 16-byte boundary.
    const bool wide = half % gpu::kWide == 0 && head_dim % gpu::kWide == 0 && vid::aligned16(x) && vid::aligned16(cos) && vid::aligned16(sin);
    const int units = wide ? half / gpu::kWide : half;
    return q.parallel_for(range_of(vid::row_grid(vectors, sz(units))), gpu::Rope96Kernel{{}, x, cos, sin, head_dim, half, units, wide});
}

void MiniMaxH3GpuOps::adaln_proj(const float* table, int table_rows, float t, const uint16_t* w, const uint16_t* b, int out_dim, uint16_t* out) {
    launch_minimax_h3_adaln_lerp_proj(q_, table, table_rows, t, w, b, out_dim, out);
}
void MiniMaxH3GpuOps::gemm(const uint16_t* a, vid::Bf16Weights w, const uint16_t* bias, uint16_t* out, int m, int n, int k) {
    if (l0_gemm_) {
        if (l0_gemm_->try_gemm(q_, a, w.data, bias, out, m, n, k, w.layout, vid::Activation::None)) return;
        if (l0_gemm_->failed()) throw std::runtime_error("MiniMax-H3: a Level Zero GEMM launch failed; its output is undefined");
    }
    vid::launch_bf16_xmx_gemm(q_, a, w, bias, out, m, n, k);
}
void MiniMaxH3GpuOps::split_qkv(const uint16_t* qkv, uint16_t* q, uint16_t* k, uint16_t* v, int tokens, int inner) {
    launch_minimax_h3_split_qkv(q_, qkv, q, k, v, tokens, inner);
}
void MiniMaxH3GpuOps::rms_norm(const uint16_t* x, const uint16_t* weight, uint16_t* out, int tokens, int dim, float eps) {
    vid::launch_rms_norm(q_, x, weight, out, tokens, dim, eps);
}
void MiniMaxH3GpuOps::modulate(uint16_t* x, const vid::FrameParam& scale, const vid::FrameParam& shift, int tokens, int dim) {
    vid::launch_adaln_rms_modulate<uint16_t>(q_, x, x, scale, shift, tokens, dim, 1e-6f, false);
}
void MiniMaxH3GpuOps::residual(uint16_t* x, const uint16_t* y, const vid::FrameParam& gate, int tokens, int dim, bool round_product) {
    vid::launch_gated_residual_add(q_, x, y, gate, tokens, dim, round_product);
}
void MiniMaxH3GpuOps::rope(uint16_t* x, const uint16_t* cos, const uint16_t* sin, int tokens, int heads, int head_dim, int half) {
    launch_minimax_h3_rope_partial(q_, x, cos, sin, tokens, heads, head_dim, half);
}
void MiniMaxH3GpuOps::attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int tokens, int heads, int head_dim) {
    if (l0_fa2_) {
        if (l0_fa2_.try_attn(l0_fa2_.ctx, q_, q, k, v, out, tokens, heads, head_dim)) return;
        if (l0_fa2_.failed(l0_fa2_.ctx)) throw std::runtime_error("MiniMax-H3: a Level Zero attention launch failed; its output is undefined");
    }
    vid::launch_bidir_attn(q_, q, k, v, nullptr, out, tokens, tokens, heads, head_dim);
}
void MiniMaxH3GpuOps::swiglu(const uint16_t* x, uint16_t* out, int tokens, int ffn) { launch_minimax_h3_swiglu(q_, x, out, tokens, ffn); }

// ---------------------------------------------------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------------------------------------------------
void require_minimax_h3_free_vram(const sycl::queue& q, uint64_t bytes, uint64_t reserve) {
    const sycl::device dev = q.get_device();
    if (!dev.has(sycl::aspect::ext_intel_free_memory))
        throw std::runtime_error("MiniMax-H3: the device does not report free memory (is ZES_ENABLE_SYSMAN=1 set?); refusing to load blind");
    const uint64_t have = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    if (have < reserve || have - reserve < bytes)
        throw std::runtime_error("MiniMax-H3: the card has " + std::to_string(have) + " free bytes but needs " + std::to_string(bytes) + " plus a " +
                                 std::to_string(reserve) + " reserve");
}

void upload_minimax_h3_tensor(sycl::queue& q, const MiniMaxH3TensorReader& reader, const StTensor& t, void* dst,
                              ltx25::ScopedHostStage<std::byte>& host, const ltx25::AsyncErrorLatch* latch) {
    require(dst && host.size() > 0 && host.size() <= kMiniMaxH3UploadChunk, "bad upload destination or staging size");
    for (uint64_t off = 0; off < t.bytes;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(host.size(), t.bytes - off));
        reader.read(t, off, host.data(), n);
        q.memcpy(static_cast<std::byte*>(dst) + off, host.data(), n);
        q.wait_and_throw();
        if (latch) latch->throw_if_failed("MiniMax-H3 tensor upload");
        off += n;
    }
}

MiniMaxH3BlockRunner::MiniMaxH3BlockRunner(const sycl::queue& queue, const SingleSafetensorsFile& file, int first, int end,
                                           const MiniMaxH3Limits& limits, const MiniMaxH3DitConfig& config, const MiniMaxH3RunnerOptions& options)
    : q_(queue), l0_gemm_(options.l0_gemm), l0_fa2_(options.l0_fa2), latch_(options.async_latch), cfg_(config), limits_(limits), first_(first), end_(end) {
    cfg_.validate();
    l0_fa2_.validate();
    require(latch_ != nullptr, "MiniMaxH3BlockRunner requires a non-null async_latch matching the queue");
    require(q_.is_in_order(), "the queue must be in-order");
    require(options.upload_chunk > 0 && options.upload_chunk <= kMiniMaxH3UploadChunk && options.upload_chunk % 64 == 0,
            "upload_chunk must be a multiple of 64 bytes, at most 16 MiB");
    require(first >= 0 && end > first && end <= cfg_.blocks, "bad block range");
    require(cfg_.head_dim == 64 || cfg_.head_dim == 128, "head_dim must be 64 or 128");

    // Everything that can be refused is checked before the first allocation.
    const std::string prefix = minimax_h3_dit_prefix(file);
    const StTensor& table = file.require(prefix + kMiniMaxH3AdalnTableName);
    if (table.dtype != StDtype::F32 || table.shape != std::vector<int64_t>{cfg_.adaln_table_rows, cfg_.adaln_rank})
        throw std::runtime_error(table.name + ": unexpected shape or dtype");
    blocks_.resize(sz(end - first));
    std::vector<std::vector<MiniMaxH3BlockTensor>> want;
    std::vector<std::vector<const StTensor*>> have;
    for (int b = first; b < end; ++b) {
        MiniMaxH3BlockWeights& w = blocks_[sz(b - first)];
        w.layouts = options.layouts;
        want.push_back(minimax_h3_block_tensors(cfg_, w));
        have.push_back(bind_minimax_h3_block(file, prefix, b, want.back()));
    }
    uint64_t block_elems = 0, scratch_elems = 0;
    bool pack = false;
    for (const MiniMaxH3BlockTensor& t : want.front()) {
        block_elems += t.stored_elems();
        pack |= t.layout == vid::WeightLayout::Vnni16;
    }
    plan_minimax_h3_scratch(cfg_, limits_, scratch_, [&](uint16_t*&, size_t elems) { scratch_elems += elems; });
    const size_t rope_elems = sz(limits_.tokens) * sz(cfg_.heads) * sz(cfg_.rope_half());
    device_bytes_ = 2 * (block_elems * blocks_.size() + scratch_elems + 2 * uint64_t{rope_elems}) + table.bytes;
    require_minimax_h3_free_vram(q_, device_bytes_ + (pack ? options.upload_chunk : 0), options.vram_reserve_bytes);

    post_free_.armed = true;
    // One allocation per buffer: together they pass the 4 GiB a single allocation may have at long clips.
    plan_minimax_h3_scratch(cfg_, limits_, scratch_, [&](uint16_t*& slot, size_t elems) { slot = scratch_mem_.emplace_back(q_, elems).get(); });
    cos_ = {q_, rope_elems};
    sin_ = {q_, rope_elems};
    t_table_ = {q_, sz(cfg_.adaln_table_rows) * sz(cfg_.adaln_rank)};
    ltx25::DevAlloc<uint16_t> staging;
    if (pack) staging = {q_, options.upload_chunk / 2};
    ltx25::ScopedHostStage<std::byte> host(options.upload_chunk, {&q_});    // drains the queue before it is freed

    const MiniMaxH3TensorReader reader(file);
    upload_minimax_h3_tensor(q_, reader, table, t_table_.get(), host, latch_.get());
    for (size_t i = 0; i < blocks_.size(); ++i) {
        block_mem_.emplace_back(q_, static_cast<size_t>(block_elems));
        load(reader, want[i], have[i], options.upload_chunk, host.data(), staging.get(), block_mem_.back().get());
    }
    check_async("MiniMax-H3 load");
}

// The buffers are freed only after the Level Zero launches that use them are done.
MiniMaxH3BlockRunner::~MiniMaxH3BlockRunner() { (void)drain_l0(); }

bool MiniMaxH3BlockRunner::drain_l0() noexcept {
    // Both, even when the first one fails.
    const bool gemm = !l0_gemm_ || l0_gemm_->drain();
    const bool fa2 = !l0_fa2_ || l0_fa2_.drain(l0_fa2_.ctx);
    if (gemm && fa2) return true;
    quarantine();
    return false;
}

void MiniMaxH3BlockRunner::quarantine() noexcept {
    quarantined_ = true;
    for (auto* list : {&block_mem_, &scratch_mem_})
        for (auto& m : *list) m.leak();
    cos_.leak();
    sin_.leak();
    t_table_.leak();
    post_free_.armed = false;
}

const MiniMaxH3BlockWeights& MiniMaxH3BlockRunner::weights(int block) const {
    require(!quarantined_, "the runner was quarantined");
    require(block >= first_ && block < end_, "the block is not on this card");
    return blocks_[sz(block - first_)];
}

void MiniMaxH3BlockRunner::load(const MiniMaxH3TensorReader& reader, const std::vector<MiniMaxH3BlockTensor>& want,
                                const std::vector<const StTensor*>& have, size_t chunk, std::byte* host, uint16_t* staging, uint16_t* mem) {
    for (size_t i = 0; i < want.size(); ++i) {
        const MiniMaxH3BlockTensor& e = want[i];
        const bool pack = e.layout == vid::WeightLayout::Vnni16;
        const size_t cols = sz(e.cols), rows = sz(e.rows), group = pack ? 16 : 1;      // tiles hold 16 rows
        // A vector is one row and may be longer than a chunk, so it is cut anywhere.
        const size_t width = e.vector ? 1 : cols, count = e.vector ? cols : rows;
        const size_t step = chunk / (width * 2 * group) * group;
        require(step > 0, "upload_chunk is smaller than one group of rows");
        for (size_t first = 0; first < count; first += step) {
            const size_t n = std::min(step, count - first), bytes = n * width * 2;
            reader.read(*have[i], first * width * 2, host, bytes);
            q_.memcpy(pack ? staging : mem + first * width, host, bytes);
            q_.wait_and_throw();
            check_async("MiniMax-H3 weight upload");
            if (!pack) continue;
            vid::launch_pack_bf16_vnni(q_, staging, mem, static_cast<int>(first), static_cast<int>(n), e.rows, e.cols);
            q_.wait_and_throw();
            check_async("MiniMax-H3 weight packing");
        }
        *e.slot = mem;
        mem += static_cast<size_t>(e.stored_elems());
    }
}

void MiniMaxH3BlockRunner::set_rope(const MiniMaxH3Rope& rope) {
    require(!quarantined_, "the runner was quarantined");
    check_minimax_h3_rope(cfg_, rope);
    require(rope.tokens <= limits_.tokens, "the RoPE table exceeds the token limit");
    rope_tokens_ = 0;               // in case a copy throws
    const size_t row = sz(cfg_.heads) * sz(rope.half), tokens = sz(rope.tokens);
    const size_t step = std::max<size_t>(1, kMiniMaxH3UploadChunk / 2 / row);
    ltx25::ScopedHostStage<uint16_t> host(std::min(step, tokens) * row, {&q_});
    for (const auto& [table, dst] : {std::pair{&rope.cos, cos_.get()}, std::pair{&rope.sin, sin_.get()}})
        for (size_t first = 0; first < tokens; first += step) {
            const size_t n = std::min(step, tokens - first);
            expand_minimax_h3_rope(*table, rope.half, cfg_.heads, first, n, host.data());
            q_.memcpy(dst + first * row, host.data(), n * row * 2);
            q_.wait_and_throw();
            check_async("MiniMax-H3 RoPE upload");
        }
    rope_tokens_ = rope.tokens;
}

void MiniMaxH3BlockRunner::set_l0_gemm(MiniMaxH3L0Gemm* l0_gemm) {
    require(!quarantined_, "the runner was quarantined");
    if (!drain_l0()) throw std::runtime_error("MiniMax-H3: draining the Level Zero launches failed; the runner is quarantined");
    l0_gemm_ = l0_gemm;
}

void MiniMaxH3BlockRunner::set_l0_fa2(const MiniMaxH3Fa2Hooks& hooks) {
    require(!quarantined_, "the runner was quarantined");
    hooks.validate();
    if (!drain_l0()) throw std::runtime_error("MiniMax-H3: draining the Level Zero launches failed; the runner is quarantined");
    l0_fa2_ = hooks;
}

void MiniMaxH3BlockRunner::run(const MiniMaxH3BlockInputs& in, int first, int end) {
    require(!quarantined_ && cos_.get() != nullptr, "the runner was quarantined");
    require(first >= first_ && end > first && end <= end_, "the blocks are not on this card");
    check_minimax_h3_inputs(cfg_, in);
    require(in.tokens <= limits_.tokens && in.timesteps.size() <= sz(limits_.timesteps), "the inputs exceed the limits");
    require(in.tokens == rope_tokens_, "the RoPE table is for another token count");
    require(reinterpret_cast<uintptr_t>(in.x) % 64 == 0, "x must be 64-byte aligned");
    check_async("MiniMax-H3 run entry");

    const ltx25::QueueDrain drain(q_);
    struct L0DrainGuard {
        MiniMaxH3BlockRunner& self;
        bool active = true;
        ~L0DrainGuard() {
            if (active) (void)self.drain_l0();
        }
    } l0_drain{*this};
    MiniMaxH3GpuOps ops{q_, l0_gemm_, l0_fa2_};
    // Bracket on the SYCL queue with ext_oneapi_submit_barrier() so L0 256-GRF GEMM/FA2 work on the queue's immediate
    // command list is inside the device span; all drain_l0() calls below are retained unchanged.
    const bool prof_on = h3_dit_prof_on() && q_.has_property<sycl::property::queue::enable_profiling>();
    std::optional<sycl::event> blk_b0, blk_b1;
    if (prof_on) blk_b0 = q_.ext_oneapi_submit_barrier();
    for (int b = first; b < end; ++b)
        run_minimax_h3_block(ops, cfg_, blocks_[sz(b - first_)], in, t_table_.get(), cos_.get(), sin_.get(), scratch_);
    if (prof_on) blk_b1 = q_.ext_oneapi_submit_barrier();
    try {
        q_.wait_and_throw();        // every block ends with a SYCL kernel, so this covers the Level Zero launches too
    } catch (...) {
        (void)drain_l0();
        quarantine();
        l0_drain.active = false;
        throw;
    }
    l0_drain.active = false;
    if (!drain_l0()) throw std::runtime_error("MiniMax-H3: draining the Level Zero launches failed; the runner is quarantined");
    check_async("MiniMax-H3 run");
    if (prof_on) {
        bool ok = false;
        const double ms = h3_dit_span_ms(blk_b0, blk_b1, &ok);
        if (ok && ms > 0.0) minimax_h3_dit_dev_prof_add_stage(2, ms);
        else minimax_h3_dit_dev_prof_note_incomplete();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Factories
// ---------------------------------------------------------------------------------------------------------------------
sycl::queue make_minimax_h3_queue(const sycl::device& device, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch) {
    require(latch != nullptr, "the queue needs an error latch");
    const sycl::async_handler handler = ltx25::make_ltx25_async_handler(latch);
    const sycl::context context(device, handler);
    const sycl::property_list props = h3_dit_prof_on()
        ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
        : sycl::property_list{sycl::property::queue::in_order{}};
    return sycl::queue(context, device, handler, props);
}

std::unique_ptr<MiniMaxH3BlockRunner> make_minimax_h3_block_runner(const sycl::queue& queue, const std::string& path, int first, int end,
                                                                   const MiniMaxH3Limits& limits, const MiniMaxH3DitConfig& config,
                                                                   const MiniMaxH3RunnerOptions& options) {
    const SingleSafetensorsFile file(path);         // only the constructor reads it
    return std::make_unique<MiniMaxH3BlockRunner>(queue, file, first, end, limits, config, options);
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
