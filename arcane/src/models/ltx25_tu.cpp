// models/ltx25_tu.cpp — compiles the LTX 2.5 text encoder and its end-to-end backend. Independent of every other model TU; not
// in the build scripts yet.
#include "ltx25_e2e.hpp"
#include "ltx25_text_enc.hpp"

#include <optional>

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

bool ltx25_te_dev_prof_on() noexcept {
    return ltx25_dev_prof_enabled();
}

class TextBackend final : public Ltx25TextBackend {
public:
    TextBackend(const std::string& path, const std::vector<sycl::device>& devices, const Ltx25TextEncoderOptions& options)
        : loaded_(std::make_unique<Loaded>()) {
        const sycl::async_handler handler = make_ltx25_async_handler(loaded_->async_latch);
        const sycl::property_list q_props = ltx25_te_dev_prof_on()
            ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
            : sycl::property_list{sycl::property::queue::in_order{}};
        for (const sycl::device& d : devices) {
            sycl::context ctx(d, handler);
            loaded_->queues.emplace_back(ctx, d, handler, q_props);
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
        sycl::queue& q0 = loaded_->queues.front();
        const bool prof_on = ltx25_dev_prof_enabled() && q0.has_property<sycl::property::queue::enable_profiling>();
        std::optional<sycl::event> b0, b1;
        if (prof_on) b0 = q0.ext_oneapi_submit_barrier();
        Ltx25TextOutput out = loaded_->encoder->encode(request);
        if (prof_on) {
            b1 = q0.ext_oneapi_submit_barrier();
            b1->wait_and_throw();
            uint64_t ta = 0, tb = 0;
            try {
                ta = b0->get_profiling_info<sycl::info::event_profiling::command_start>();
                tb = b1->get_profiling_info<sycl::info::event_profiling::command_end>();
            } catch (...) {
                ta = tb = 0;
            }
            if (tb > ta) te_dev_ms_ += static_cast<double>(tb - ta) * 1e-6;
        }
        loaded_->async_latch->throw_if_failed("text encode");
        const Ltx25GemmaConfig& cfg = loaded_->encoder->config();
        return {std::move(out.video), std::move(out.audio), out.layout.n_real, cfg.video_dim, cfg.audio_dim};
    }

    double dev_prof_te_ms() const override { return te_dev_ms_; }

    void dev_prof_reset() override { te_dev_ms_ = 0.0; }

    void unload() override {
        if (!loaded_) return;
        const std::shared_ptr<AsyncErrorLatch> latch = loaded_->async_latch;
        loaded_.reset();
        bytes_.clear();
        latch->throw_if_failed("text unload");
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
    double te_dev_ms_ = 0.0;                        // written only by the TE caller thread; strictly separate from DiT/VAE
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
