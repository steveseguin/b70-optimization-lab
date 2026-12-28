#pragma once
// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_dit.hpp — MiniMax-H3 DiT blocks on one Xe2 card: checkpoint binding, four small kernels and the block runner.
// minimax_h3_types.hpp describes the block. No environment reads.
//
// Everything that launches a kernel is only DECLARED here and defined in minimax_h3_dit_tu.cpp. A program that includes this header
// and links that object compiles none of the block's kernels itself.
//
// The patch and text projections, the token refiner, the final layer and the multi-card loop are in minimax_h3_pipeline.hpp.

#include "kernels/video/xe2_video_l0_gemm.hpp"
#include "kernels/video/xe2_video_ops.hpp"
#include "ltx25_loader.hpp"
#include "minimax_h3_types.hpp"

namespace b70::minimax_h3 {

using ltx25::SingleSafetensorsFile;
using ltx25::StDtype;
using ltx25::StTensor;

inline constexpr size_t kMiniMaxH3UploadChunk = size_t{16} << 20;

// ---------------------------------------------------------------------------------------------------------------------
// Checkpoint
// ---------------------------------------------------------------------------------------------------------------------
// Reads tensor bytes with pread(). SingleSafetensorsFile maps the whole file, but only its header is read through the mapping:
// no payload page is ever faulted in, so posix_fadvise() can drop it from the page cache again. The host has 15 GiB.
class MiniMaxH3TensorReader {
public:
    explicit MiniMaxH3TensorReader(const SingleSafetensorsFile& file) : file_(file), fd_(::open(file.path().c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ < 0) throw std::runtime_error("cannot open " + file.path() + ": " + std::strerror(errno));
    }
    ~MiniMaxH3TensorReader() { ::close(fd_); }
    MiniMaxH3TensorReader(const MiniMaxH3TensorReader&) = delete;
    MiniMaxH3TensorReader& operator=(const MiniMaxH3TensorReader&) = delete;

    // Bytes [first, first + n) of the tensor, bounded to <= kMiniMaxH3UploadChunk per pread().
    void read(const StTensor& t, uint64_t first, void* dst, size_t n) const {
        if (!file_.owns(t) || first > t.bytes || n > t.bytes - first) throw std::out_of_range(file_.path() + ": bad read of " + t.name);
        for (size_t done = 0; done < n;) {
            const size_t step = std::min<size_t>(n - done, kMiniMaxH3UploadChunk);
            const ssize_t got = ::pread(fd_, static_cast<std::byte*>(dst) + done, step, static_cast<off_t>(t.offset + first + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0)
                throw std::runtime_error(file_.path() + ": reading " + t.name + ": " + (got == 0 ? "unexpected end of file" : std::strerror(errno)));
            done += static_cast<size_t>(got);
        }
        // Advice only: a refusal leaves clean cache pages behind, which the kernel can reclaim.
        (void)::posix_fadvise(fd_, static_cast<off_t>(t.offset + first), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
    }

private:
    const SingleSafetensorsFile& file_;
    int fd_;
};

// What precedes "blocks.N." in this file: nothing in Comfy's own file, or the prefix of an exported checkpoint.
inline std::string minimax_h3_dit_prefix(const SingleSafetensorsFile& file) {
    std::string found;
    int matches = 0;
    for (const char* prefix : {"", "diffusion_model.", "model.diffusion_model."})
        if (file.find(std::string(prefix) + kMiniMaxH3AdalnTableName)) {
            found = prefix;
            ++matches;
        }
    if (matches != 1) throw std::runtime_error(file.path() + ": expected exactly one pruned MiniMax-H3 transformer (adaln_t_table)");
    return found;
}

// The file's tensors below `p` ("blocks.N."), in the order of `want`. A missing, extra, misshapen or oddly typed tensor throws.
inline std::vector<const StTensor*> bind_minimax_h3_tensors(const SingleSafetensorsFile& file, const std::string& p,
                                                            const std::vector<MiniMaxH3BlockTensor>& want) {
    std::vector<const StTensor*> out;
    for (const MiniMaxH3BlockTensor& e : want) {
        const StTensor& t = file.require(p + e.name);
        if (t.shape != e.shape()) throw std::runtime_error(t.name + ": unexpected shape");
        if (t.dtype != (e.f16 ? StDtype::F16 : StDtype::BF16))
            throw std::runtime_error(t.name + ": unexpected dtype " + ltx25::dtype_name(t.dtype));
        out.push_back(&t);
    }
    size_t in_block = 0;
    for (const StTensor& t : file.tensors()) in_block += t.name.starts_with(p);
    if (in_block != out.size())
        throw std::runtime_error(file.path() + ": " + p + " has " + std::to_string(in_block) + " tensors, expected " + std::to_string(out.size()));
    return out;
}

inline std::vector<const StTensor*> bind_minimax_h3_block(const SingleSafetensorsFile& file, const std::string& prefix, int block,
                                                          const std::vector<MiniMaxH3BlockTensor>& want) {
    return bind_minimax_h3_tensors(file, prefix + "blocks." + std::to_string(block) + ".", want);
}

#ifndef B70_SHARED_HOST_ONLY

// ---------------------------------------------------------------------------------------------------------------------
// Kernels, 128 GRF. Wide paths move 8 values per work-item and need 16-byte alignment.
// ---------------------------------------------------------------------------------------------------------------------
namespace gpu {

using vid::gpu::kWide;
using vid::gpu::SpmdKernel;

// See minimax_h3_swiglu_cpu.
struct SwiGluKernel : SpmdKernel {
    const uint16_t* x;
    uint16_t* out;
    int ffn, units;
    bool wide;

    static float apply(float gate, float value) { return vid::round_as<uint16_t>(gate / (1.0f + sycl::exp(-gate))) * value; }

    void operator()(sycl::nd_item<2> it) const {
        const int unit = static_cast<int>(it.get_global_id(1));
        if (unit >= units) return;
        const size_t F = static_cast<size_t>(ffn), row = it.get_global_id(0) * F;
        const size_t d = static_cast<size_t>(unit) * (wide ? size_t{kWide} : size_t{1});
        const uint16_t* gate = x + 2 * row + d;
        if (!wide) {
            out[row + d] = vid::f32_to_bf16(apply(vid::bf16_to_f32(gate[0]), vid::bf16_to_f32(gate[F])));
            return;
        }
        float g[kWide], v[kWide];
        vid::gpu::load_wide(gate, g);
        vid::gpu::load_wide(gate + F, v);
#pragma unroll
        for (int i = 0; i < kWide; ++i) v[i] = apply(g[i], v[i]);
        vid::gpu::store_wide(out + row + d, v);
    }
};

// See minimax_h3_adaln_lerp_cpu: the same fused steps in the same order. W and b are F16, the result is rounded to BF16.
struct AdalnLerpProjF32Kernel : SpmdKernel {
    const float* lo;                // the table row below t; the next one follows it
    const uint16_t* w;
    const uint16_t* b;
    uint16_t* out;
    float frac;
    int out_dim;

    void operator()(sycl::nd_item<1> it) const {
        constexpr int R = kMiniMaxH3AdalnRank;
        const size_t i = it.get_global_linear_id();
        if (i >= static_cast<size_t>(out_dim)) return;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const float ck = frac >= 1.0f ? lo[R + k] : lo[k] + (lo[R + k] - lo[k]) * frac;
            s = sycl::fma(f16_to_f32(w[i * R + static_cast<size_t>(k)]), ck, s);
        }
        out[i] = vid::f32_to_bf16(s + f16_to_f32(b[i]));
    }
};

// See minimax_h3_rope_partial_cpu. Dimension 0 walks the vectors, dimension 1 the units of a vector: 8 pairs when `wide`, else one.
struct Rope96Kernel : SpmdKernel {
    uint16_t* x;
    const uint16_t* cos;
    const uint16_t* sin;
    int head_dim, half, units;
    bool wide;

    static float mul(float a, float b) { return vid::round_as<uint16_t>(a * b); }

    void operator()(sycl::nd_item<2> it) const {
        const int unit = static_cast<int>(it.get_global_id(1));
        if (unit >= units) return;
        const size_t vector = it.get_global_id(0), H = static_cast<size_t>(half);
        const size_t first = static_cast<size_t>(unit) * (wide ? size_t{kWide} : size_t{1});
        uint16_t* lo = x + vector * static_cast<size_t>(head_dim) + first;
        const uint16_t* cs = cos + vector * H + first;
        const uint16_t* sn = sin + vector * H + first;
        if (!wide) {
            const float a = vid::bf16_to_f32(lo[0]), b = vid::bf16_to_f32(lo[H]), c = vid::bf16_to_f32(cs[0]), s = vid::bf16_to_f32(sn[0]);
            lo[0] = vid::f32_to_bf16(mul(c, a) - mul(s, b));
            lo[H] = vid::f32_to_bf16(mul(s, a) + mul(c, b));
            return;
        }
        float a[kWide], b[kWide], c[kWide], s[kWide], l[kWide], h[kWide];
        vid::gpu::load_wide(lo, a);
        vid::gpu::load_wide(lo + H, b);
        vid::gpu::load_wide(cs, c);
        vid::gpu::load_wide(sn, s);
#pragma unroll
        for (int i = 0; i < kWide; ++i) {
            l[i] = mul(c[i], a[i]) - mul(s[i], b[i]);
            h[i] = mul(s[i], a[i]) + mul(c[i], b[i]);
        }
        vid::gpu::store_wide(lo, l);
        vid::gpu::store_wide(lo + H, h);
    }
};

// Copies bits.
struct SplitQkvKernel : SpmdKernel {
    const uint16_t* qkv;
    uint16_t *q, *k, *v;
    int inner, units;
    bool wide;

    void operator()(sycl::nd_item<2> it) const {
        const int unit = static_cast<int>(it.get_global_id(1));
        if (unit >= units) return;
        const size_t I = static_cast<size_t>(inner), row = it.get_global_id(0) * I;
        const size_t d = static_cast<size_t>(unit) * (wide ? size_t{kWide} : size_t{1});
        const uint16_t* src = qkv + 3 * row + d;
        copy(src, q + row + d);
        copy(src + I, k + row + d);
        copy(src + 2 * I, v + row + d);
    }

private:
    void copy(const uint16_t* from, uint16_t* to) const {
        using Wide = vid::gpu::WideBf16Alias;
        if (wide) *reinterpret_cast<Wide*>(__builtin_assume_aligned(to, 16)) = *reinterpret_cast<const Wide*>(__builtin_assume_aligned(from, 16));
        else *to = *from;
    }
};

} // namespace gpu

// ---------------------------------------------------------------------------------------------------------------------
// Launchers: in-order queue, device USM, no wait. Bad arguments throw std::invalid_argument before anything is submitted.
// ---------------------------------------------------------------------------------------------------------------------
// x BF16 [tokens][gate ffn ; value ffn] -> out BF16 [tokens][ffn]. out must not overlap x.
sycl::event launch_minimax_h3_swiglu(sycl::queue& q, const uint16_t* x, uint16_t* out, int tokens, int ffn);

// table FP32 [table_rows][8], w F16 [out_dim][8], b F16 [out_dim] -> out BF16 [out_dim].
sycl::event launch_minimax_h3_adaln_lerp_proj(sycl::queue& q, const float* table, int table_rows, float t_norm, const uint16_t* w_f16,
                                              const uint16_t* b_f16, int out_dim, uint16_t* out);

// qkv BF16 [tokens][3 * inner] -> q, k, v BF16 [tokens][inner]. No output may overlap qkv or another output.
sycl::event launch_minimax_h3_split_qkv(sycl::queue& q, const uint16_t* qkv, uint16_t* query, uint16_t* key, uint16_t* value, int tokens, int inner);

// Rotates x BF16 [tokens][heads][head_dim] in place by tables [tokens][heads][half]: pairs (i, i + half); 2 * half <= head_dim.
sycl::event launch_minimax_h3_rope_partial(sycl::queue& q, uint16_t* x, const uint16_t* cos, const uint16_t* sin, int tokens, int heads,
                                           int head_dim, int half);

// ---------------------------------------------------------------------------------------------------------------------
// Level Zero kernels that may replace the ESIMD ones. They run on the queue's own immediate command list, where the SYCL kernels
// around them are ordered against them, but a SYCL wait does not cover them: see xe2_video_l0_gemm.hpp.
// ---------------------------------------------------------------------------------------------------------------------
using MiniMaxH3L0Gemm = b70::video::L0Bf16Xmx256Runner;

// An attention kernel, without a dependency on its header. All three functions are set, or none.
struct MiniMaxH3Fa2Hooks {
    void* ctx = nullptr;                    // must outlive every runner that has the hooks
    // Launches out = attention(q, k, v), all BF16 [tokens][heads][head_dim], on `queue`, and does not wait. False when nothing was
    // launched: the ESIMD kernel runs instead, unless failed() is set.
    bool (*try_attn)(void* ctx, const sycl::queue& queue, const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int tokens,
                     int heads, int head_dim) noexcept = nullptr;
    // Waits for every launch so far. False when the driver reports an error: the card may still use the buffers.
    bool (*drain)(void* ctx) noexcept = nullptr;
    // True once a launch failed that may have started: its output is undefined.
    bool (*failed)(void* ctx) noexcept = nullptr;

    explicit operator bool() const { return try_attn != nullptr; }
    void validate() const {
        detail::require((try_attn != nullptr) == (drain != nullptr) && (try_attn != nullptr) == (failed != nullptr),
                        "attention hooks need try_attn, drain and failed together");
    }
};

// The operations of run_minimax_h3_block() on the card; see MiniMaxH3CpuOps.
struct MiniMaxH3GpuOps {
    sycl::queue& q_;
    MiniMaxH3L0Gemm* l0_gemm_ = nullptr;
    MiniMaxH3Fa2Hooks l0_fa2_{};

    void adaln_proj(const float* table, int table_rows, float t, const uint16_t* w, const uint16_t* b, int out_dim, uint16_t* out);
    void gemm(const uint16_t* a, vid::Bf16Weights w, const uint16_t* bias, uint16_t* out, int m, int n, int k);
    void split_qkv(const uint16_t* qkv, uint16_t* q, uint16_t* k, uint16_t* v, int tokens, int inner);
    void rms_norm(const uint16_t* x, const uint16_t* weight, uint16_t* out, int tokens, int dim, float eps);
    void modulate(uint16_t* x, const vid::FrameParam& scale, const vid::FrameParam& shift, int tokens, int dim);
    void residual(uint16_t* x, const uint16_t* y, const vid::FrameParam& gate, int tokens, int dim, bool round_product);
    void rope(uint16_t* x, const uint16_t* cos, const uint16_t* sin, int tokens, int heads, int head_dim, int half);
    void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int tokens, int heads, int head_dim);
    void swiglu(const uint16_t* x, uint16_t* out, int tokens, int ffn);
};

// ---------------------------------------------------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------------------------------------------------
// Refuses a load that would spill card memory into host RAM.
void require_minimax_h3_free_vram(const sycl::queue& q, uint64_t bytes, uint64_t reserve);

// Copies a whole tensor to the card, unchanged, through `host`. Waits after every chunk and then checks `latch`, the one in the
// queue's handler. Without a latch the caller must check it: the handler records errors and does not throw.
void upload_minimax_h3_tensor(sycl::queue& q, const MiniMaxH3TensorReader& reader, const StTensor& t, void* dst,
                              ltx25::ScopedHostStage<std::byte>& host, const ltx25::AsyncErrorLatch* latch = nullptr);

struct MiniMaxH3RunnerOptions {
    // All row-major. At 19348 tokens the 256-GRF GEMM reaches 110 to 121 TF/s on row-major weights and 51 to 64 on Vnni16 ones
    // (block 0, 2026-12-28), and only row-major lets it take out_proj.
    MiniMaxH3Layouts layouts{};
    size_t upload_chunk = kMiniMaxH3UploadChunk;            // staging per copy, at most 16 MiB
    uint64_t vram_reserve_bytes = uint64_t{1} << 30;
    MiniMaxH3L0Gemm* l0_gemm = nullptr;                     // of the same queue; must outlive the runner
    MiniMaxH3Fa2Hooks l0_fa2{};                             // of the same queue
    std::shared_ptr<ltx25::AsyncErrorLatch> async_latch;    // the one in the queue's handler; checked after every wait
};

// Blocks [first, end) on one card. The constructor allocates everything; run() allocates nothing. Not thread-safe.
class MiniMaxH3BlockRunner {
public:
    MiniMaxH3BlockRunner(const sycl::queue& queue, const SingleSafetensorsFile& file, int first, int end, const MiniMaxH3Limits& limits,
                         const MiniMaxH3DitConfig& config = {}, const MiniMaxH3RunnerOptions& options = {});
    ~MiniMaxH3BlockRunner();
    MiniMaxH3BlockRunner(const MiniMaxH3BlockRunner&) = delete;
    MiniMaxH3BlockRunner& operator=(const MiniMaxH3BlockRunner&) = delete;

    // Uploads the table for a packed sequence. It stays until the next call.
    void set_rope(const MiniMaxH3Rope& rope);
    // Switches between the ESIMD kernels (null) and a Level Zero runner of the same queue, for A/B timing on the same weights.
    void set_l0_gemm(MiniMaxH3L0Gemm* l0_gemm);
    // The same for the attention. Default hooks select the ESIMD kernel.
    void set_l0_fa2(const MiniMaxH3Fa2Hooks& hooks);

    // Runs the blocks on in.x, a 64-byte aligned device array, and waits. set_rope() must match the token count.
    void run(const MiniMaxH3BlockInputs& in, int first, int end);
    void run(const MiniMaxH3BlockInputs& in) { run(in, first_, end_); }

    const MiniMaxH3DitConfig& config() const { return cfg_; }
    int first_block() const { return first_; }
    int end_block() const { return end_; }
    uint64_t device_bytes() const { return device_bytes_; }
    const MiniMaxH3BlockWeights& weights(int block) const;      // device pointers
    // Waits for the Level Zero launches. On failure it quarantines the runner and returns false.
    bool drain_l0() noexcept;
    // Drops the device buffers without freeing them, for when the card may still use them.
    void quarantine() noexcept;
    bool quarantined() const { return quarantined_; }

private:
    void load(const MiniMaxH3TensorReader& reader, const std::vector<MiniMaxH3BlockTensor>& want, const std::vector<const StTensor*>& have,
              size_t chunk, std::byte* host, uint16_t* staging, uint16_t* mem);
    void check_async(const char* where) const {
        if (latch_) latch_->throw_if_failed(where);
    }

    sycl::queue q_;
    MiniMaxH3L0Gemm* l0_gemm_;                  // not owned
    MiniMaxH3Fa2Hooks l0_fa2_;
    std::shared_ptr<ltx25::AsyncErrorLatch> latch_;
    MiniMaxH3DitConfig cfg_;
    MiniMaxH3Limits limits_;
    int first_, end_;
    int rope_tokens_ = 0;
    bool quarantined_ = false;
    uint64_t device_bytes_ = 0;
    MiniMaxH3Scratch scratch_;
    std::vector<MiniMaxH3BlockWeights> blocks_;
    ltx25::PostFreeDrain post_free_;            // before the allocations: runs after they are freed
    std::vector<ltx25::DevAlloc<uint16_t>> block_mem_, scratch_mem_;
    ltx25::DevAlloc<uint16_t> cos_, sin_;
    ltx25::DevAlloc<float> t_table_;
    ltx25::QueueDrain drain_{q_};               // last member: destroyed first
};

// An in-order queue in its own context whose asynchronous errors go to `latch`.
sycl::queue make_minimax_h3_queue(const sycl::device& device, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch);

// Opens the checkpoint, loads the blocks and closes it again.
std::unique_ptr<MiniMaxH3BlockRunner> make_minimax_h3_block_runner(const sycl::queue& queue, const std::string& path, int first, int end,
                                                                   const MiniMaxH3Limits& limits, const MiniMaxH3DitConfig& config = {},
                                                                   const MiniMaxH3RunnerOptions& options = {});

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::minimax_h3
