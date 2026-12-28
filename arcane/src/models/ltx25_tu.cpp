// models/ltx25_tu.cpp — compiles the LTX 2.5 text encoder and its end-to-end backend. Independent of every other model TU; not
// in the build scripts yet.
#include "ltx25_e2e.hpp"
#include "ltx25_text_enc.hpp"

namespace b70::ltx25 {

#ifndef B70_SHARED_HOST_ONLY

// Explicit instantiation makes a host-only syntax check compile every kernel body.
template struct gpu::MatmulKernel<gpu::MatmulInput::Plain>;
template struct gpu::MatmulKernel<gpu::MatmulInput::Scaled>;
template struct gpu::MatmulKernel<gpu::MatmulInput::ScaledBf16>;
template struct gpu::RmsNormKernel<false>;
template struct gpu::RmsNormKernel<true>;
template struct gpu::AttentionKernel<256>;
template struct gpu::AttentionKernel<512>;
template struct gpu::StateNormConcatKernel<false>;
template struct gpu::StateNormConcatKernel<true>;

std::unique_ptr<Ltx25TextEncoder> make_ltx25_text_encoder(const std::string& path, const std::vector<sycl::queue>& queues,
                                                          const Ltx25TextEncoderOptions& options) {
    return std::make_unique<Ltx25TextEncoder>(std::make_shared<const SingleSafetensorsFile>(path), queues, options);
}

namespace {

class TextBackend final : public Ltx25TextBackend {
public:
    TextBackend(const std::string& path, const std::vector<sycl::device>& devices, const Ltx25TextEncoderOptions& options)
        : loaded_(std::make_unique<Loaded>()) {
        const sycl::async_handler handler = make_ltx25_async_handler(loaded_->async_latch);
        for (const sycl::device& d : devices) {
            sycl::context ctx(d, handler);
            loaded_->queues.emplace_back(ctx, d, handler, sycl::property::queue::in_order{});
        }
        loaded_->post_free.armed = true;
        loaded_->encoder = make_ltx25_text_encoder(path, loaded_->queues, options);
        loaded_->async_latch->throw_if_failed("text load");
        const Ltx25GemmaConfig& cfg = loaded_->encoder->config();
        bytes_.push_back(ltx25_text_card_bytes(cfg, 0, options.split, true, options.max_rows).total());
        if (devices.size() == 2) bytes_.push_back(ltx25_text_card_bytes(cfg, options.split, cfg.n_layers, false, options.max_rows).total());
    }

    Ltx25EncodedPrompt encode(const std::vector<int>& tokens) override {
        if (!loaded_) throw std::logic_error("LTX 2.5 text backend: unloaded");
        loaded_->async_latch->throw_if_failed("text encode entry");
        const std::vector<int32_t> ids(tokens.begin(), tokens.end());
        Ltx25EncodeRequest request;
        request.tokens = ids;
        Ltx25TextOutput out = loaded_->encoder->encode(request);
        loaded_->async_latch->throw_if_failed("text encode");
        const Ltx25GemmaConfig& cfg = loaded_->encoder->config();
        return {std::move(out.video), std::move(out.audio), out.layout.n_real, cfg.video_dim, cfg.audio_dim};
    }

    void unload() override {
        if (!loaded_) return;
        const std::shared_ptr<AsyncErrorLatch> latch = loaded_->async_latch;
        const uint64_t fail_before = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        loaded_.reset();
        bytes_.clear();
        const uint64_t fail_after = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        latch->throw_if_failed("text unload");
        if (fail_after != fail_before)
            throw std::runtime_error("LTX 2.5 text backend: drain or device free failed during unload");
    }

    // Planned bytes, with the peak of an encode at max_rows.
    std::vector<uint64_t> device_bytes() const override { return bytes_; }

private:
    struct Loaded {
        std::shared_ptr<AsyncErrorLatch> async_latch = std::make_shared<AsyncErrorLatch>();
        std::vector<sycl::queue> queues;                // destroyed last: they own the contexts
        PostFreeDrain post_free;                        // runs after the encoder has freed its memory
        std::unique_ptr<Ltx25TextEncoder> encoder;
    };
    std::unique_ptr<Loaded> loaded_;
    std::vector<uint64_t> bytes_;
};

} // namespace

std::unique_ptr<Ltx25TextBackend> make_ltx25_text_backend(const std::string& path, const std::vector<sycl::device>& devices, int max_rows,
                                                          uint64_t vram_reserve_bytes, bool use_f32_rounding) {
    if (devices.size() != 1 && devices.size() != 2) throw std::invalid_argument("LTX 2.5 text backend: needs one or two devices");
    Ltx25TextEncoderOptions options;
    options.split = devices.size() == 2 ? kLtx25E2eTextSplit : Ltx25GemmaConfig{}.n_layers;
    options.max_rows = max_rows;
    options.allow_f32_rounding = use_f32_rounding;
    options.vram_reserve_bytes = vram_reserve_bytes;
    return std::make_unique<TextBackend>(path, devices, options);
}

#endif

} // namespace b70::ltx25
