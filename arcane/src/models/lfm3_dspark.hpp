// SPDX-License-Identifier: MIT-0
#ifndef B70_LFM3_DSPARK_HPP
#define B70_LFM3_DSPARK_HPP

#include "lfm3_dspark_core.hpp"
#ifndef B70_SHARED_HOST_ONLY
namespace b70 {

// The graph supplies runtime/device.hpp. Bind the concrete type below and
// defer member lookup until use so this header needs no loader dependencies.
struct DeviceContext;
namespace lfm3::dspark::detail {

// The DeviceContext must outlive the drafter and stay at the same address.
// Captures are ordered with the target's updates to d_x on that context's
// in-order queue. Commit and draft complete before returning.
template<class DeviceContext>
class Lfm3DsparkDrafter {
    // DeviceContext owns the allocation registry. A single registered arena
    // also makes partial construction and early destruction transactional.
    struct Arena {
        DeviceContext& dev;
        size_t bytes;
        std::byte* ptr;
        Arena(DeviceContext& d, size_t n) : dev(d), bytes(n), ptr(nullptr) {
            if (d.dev.has(sycl::aspect::ext_intel_free_memory)) {
                const size_t available = d.effective_free_mem();
                if (n > available || d.total_mem() - d.vram_limit() > available - n)
                    throw std::runtime_error("LFM DSpark: insufficient free VRAM including reserve");
            }
            d.allocs.reserve(d.allocs.size() + 1);
            ptr = d.template alloc_dev<std::byte>(n);
        }
        Arena(const Arena&) = delete;
        Arena& operator=(const Arena&) = delete;
        ~Arena() noexcept {
            try {
                dev.q.wait();
                const auto it = std::find(dev.allocs.begin(), dev.allocs.end(), ptr);
                if (it != dev.allocs.end()) {
                    sycl::free(ptr, dev.ctx);
                    dev.allocs.erase(it);
                    dev.total_vram_bytes -= bytes;
                }
            } catch (...) {
                // On a failed drain/free the context retains its entry for teardown.
            }
        }
        void upload(size_t off, const std::byte* data, size_t n) const {
            dev.q.memcpy(ptr + off, data, n);
            dev.q.wait_and_throw();
        }
    };

    Arena arena_;
    lfm3::dspark::Layout layout_;
    lfm3::dspark::Session<lfm3::dspark::Gpu> session_;

    void check_queue(const sycl::queue& q) const {
        lfm3::dspark::require(q == arena_.dev.q, "expected the target DeviceContext queue");
    }
    Lfm3DsparkDrafter(DeviceContext& dev, int capacity, lfm3::dspark::Shape shape)
        : arena_(dev, lfm3::dspark::Layout(capacity, shape).bytes()),
          layout_(capacity, shape, arena_.ptr), session_(layout_, lfm3::dspark::Gpu(dev.q)) {}

    Lfm3DsparkDrafter(DeviceContext& dev, lfm3::dspark::Gguf&& file, int capacity)
        : Lfm3DsparkDrafter(dev, capacity, {}) {
        file.upload([this](size_t off, const std::byte* data, size_t n) { arena_.upload(off, data, n); });
    }

public:
    using Stats = lfm3::dspark::Stats;
    Lfm3DsparkDrafter(DeviceContext& dev, const std::string& gguf_path, int max_ctx)
        : Lfm3DsparkDrafter(dev, lfm3::dspark::Gguf(gguf_path), max_ctx) {}

    // In-memory fixture. Only weights are copied, never an existing KV state.
    Lfm3DsparkDrafter(DeviceContext& dev, const lfm3::dspark::HostStorage& host, int max_ctx)
        : Lfm3DsparkDrafter(dev, max_ctx, host.layout.shape) {
        for (size_t off = 0; off < layout_.weight_bytes; ) {
            const size_t n = std::min(size_t{4} << 20, layout_.weight_bytes - off);
            arena_.upload(off, host.layout.base + off, n);
            off += n;
        }
    }
    ~Lfm3DsparkDrafter() = default;
    Lfm3DsparkDrafter(const Lfm3DsparkDrafter&) = delete;
    Lfm3DsparkDrafter& operator=(const Lfm3DsparkDrafter&) = delete;

    bool valid() const noexcept { return arena_.ptr != nullptr; }
    size_t vram_bytes() const noexcept { return arena_.bytes; }
    int ctx_len() const { return session_.ctx_len(); }
    int max_ctx() const { return layout_.capacity; }
    int block_size() const { return lfm3::dspark::kBlock; }
    int mask_token_id() const { return layout_.shape.mask; }
    const std::array<int, 5>& target_layers() const { return lfm3::dspark::kTargetLayers; }
    const Stats& stats() const { return session_.stats(); }

    void reset() { session_.reset(); }
    void capture_tap(sycl::queue& q, int tap_idx, const float* d_x, int M) {
        check_queue(q);
        session_.capture_tap(tap_idx, d_x, M);
    }
    // Commit zero rows to discard all staged taps after a cancelled verify.
    void commit_taps(sycl::queue& q, int n_committed, int pos_base) {
        check_queue(q);
        session_.commit_taps(n_committed, pos_base);
    }
    // The caller caps speculative depth at kVerifyChunkMax - 1 (7).
    // Standalone forward accepts all nine rows. The head callback includes
    // lm_head_scale. Only emitted tokens have entries in out_confs.
    template<class EmbedFn, class LmHeadFn>
    int draft_block(sycl::queue& q, int32_t anchor_tok, int cur_pos, int max_drafts, float p_min,
                    EmbedFn&& embed_fn, LmHeadFn&& lm_head_fn,
                    std::vector<int32_t>& out_drafts, std::vector<float>* out_confs = nullptr) {
        check_queue(q);
        return session_.draft_block(anchor_tok, cur_pos, max_drafts, p_min,
            [&](const int32_t* ids, int m, float* x) { std::forward<EmbedFn>(embed_fn)(q, ids, m, x); },
            [&](const float* h, int m, float* y) { std::forward<LmHeadFn>(lm_head_fn)(q, h, m, y); },
            out_drafts, out_confs);
    }
};

} // namespace lfm3::dspark::detail

using Lfm3DsparkDrafter = lfm3::dspark::detail::Lfm3DsparkDrafter<DeviceContext>;

} // namespace b70
#endif // B70_SHARED_HOST_ONLY
#endif // B70_LFM3_DSPARK_HPP
