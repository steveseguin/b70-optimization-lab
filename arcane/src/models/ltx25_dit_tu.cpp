// models/ltx25_dit_tu.cpp — compiles the LTX 2.5 transformer pipeline and its end-to-end backend. Independent of every other
// model TU; not in the build scripts yet.
#include "ltx25_e2e.hpp"
#include "ltx25_model.hpp"

namespace b70::ltx25 {

#ifndef B70_SHARED_HOST_ONLY

// Cached B70_PROF reader (1/true/yes/on case-insensitive, default false). Sole cached LTX env reader definition.
bool ltx25_dev_prof_enabled() noexcept {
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

uint64_t free_memory(const sycl::device& d) {
    return d.has(sycl::aspect::ext_intel_free_memory) ? d.get_info<sycl::ext::intel::info::device::free_memory>() : uint64_t{0};
}

class DitBackend final : public Ltx25DitBackend {
public:
    DitBackend(const std::string& path, const std::vector<sycl::device>& devices, const Ltx25ModelLimits& limits, const Ltx25PipelineOptions& options)
        : loaded_(std::make_unique<Loaded>()) {
        const sycl::async_handler handler = make_ltx25_async_handler(loaded_->async_latch);
        const sycl::property_list q_props = ltx25_dev_prof_enabled()
            ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
            : sycl::property_list{sycl::property::queue::in_order{}};
        for (const sycl::device& d : devices) bytes_.push_back(free_memory(d));
        for (const sycl::device& d : devices) {
            sycl::context ctx(d, handler);
            loaded_->queues.emplace_back(ctx, d, handler, q_props);
        }
        loaded_->post_free.armed = true;
        const SingleSafetensorsFile file(path);         // only the constructor below reads it
        loaded_->model = std::make_unique<Ltx25PipelineModel>(loaded_->queues, file, limits, ltx25_model_config_from_metadata(file), options);
        loaded_->async_latch->throw_if_failed("dit load");
        for (size_t i = 0; i < devices.size(); ++i) {
            const uint64_t now = free_memory(devices[i]);
            bytes_[i] = bytes_[i] > now ? bytes_[i] - now : 0;
        }
    }

    void set_context(const Ltx25EncodedPrompt& prompt) override {
        Ltx25PipelineModel& m = model();
        loaded_->async_latch->throw_if_failed("dit set_context entry");
        m.set_text({prompt.video, prompt.audio, prompt.rows});
        loaded_->async_latch->throw_if_failed("dit set_context");
    }

    void set_clip(const Ltx25E2eClip& clip) override {
        Ltx25PipelineModel& m = model();
        loaded_->async_latch->throw_if_failed("dit set_clip entry");
        m.set_clip({clip.grid.frames, clip.grid.height, clip.grid.width, clip.audio_tokens, clip.fps});
        loaded_->async_latch->throw_if_failed("dit set_clip");
    }

    void forward(std::span<const float> v_lat, std::span<const float> a_lat, float sigma, std::span<float> v_vel, std::span<float> a_vel) override {
        Ltx25PipelineModel& m = model();
        loaded_->async_latch->throw_if_failed("dit forward entry");
        const std::span<const float> one(&sigma, 1);
        const Ltx25StepTiming& st = m.forward(v_lat, a_lat, {one, one}, v_vel, a_vel);
        loaded_->async_latch->throw_if_failed("dit forward");
        if (prof_on_) {
            if (st.dev_total_ms > 0.0 && st.dev_incomplete_steps == 0) {
                ++prof_steps_;
                const size_t idx = prof_stage_ ? 1u : 0u;
                prof_total_ms_ += st.dev_total_ms;
                prof_stage_ms_[idx] += st.dev_total_ms;
                prof_prepare_ms_ += st.dev_prepare_ms;
                prof_hop_ms_ += st.dev_hop_ms + st.dev_broadcast_ms;
                prof_output_ms_ += st.dev_output_ms;
                prof_self_attn_ms_ += st.dev_self_attn_ms;
                prof_text_attn_ms_ += st.dev_text_attn_ms;
                prof_cross_attn_ms_ += st.dev_cross_attn_ms;
                prof_ffn_ms_ += st.dev_ffn_ms;
            } else {
                ++prof_incomplete_steps_;
            }
        }
    }

    void dev_prof_dit_stage(int stage) override {
        prof_on_ = ltx25_dev_prof_enabled();
        if (stage == 0) {
            prof_steps_ = 0;
            prof_incomplete_steps_ = 0;
            prof_total_ms_ = prof_stage_ms_[0] = prof_stage_ms_[1] = 0.0;
            prof_prepare_ms_ = prof_hop_ms_ = prof_output_ms_ = 0.0;
            prof_self_attn_ms_ = prof_text_attn_ms_ = prof_cross_attn_ms_ = prof_ffn_ms_ = 0.0;
        }
        prof_stage_ = stage == 1 ? 1 : 0;
    }

    Ltx25E2eDevProf dev_prof_dit_snapshot() const override {
        Ltx25E2eDevProf out;
        out.enabled = prof_on_;
        out.dit_steps = prof_steps_;
        out.dit_incomplete_steps = prof_incomplete_steps_;
        out.dit_dev_ms_total = prof_total_ms_;
        out.dit_stage_a_ms = prof_stage_ms_[0];
        out.dit_stage_b_ms = prof_stage_ms_[1];
        const double n = static_cast<double>(prof_steps_ ? prof_steps_ : 1);
        out.prepare_ms = prof_prepare_ms_ / n;
        out.self_attn_ms = prof_self_attn_ms_ / n;
        out.text_attn_ms = prof_text_attn_ms_ / n;
        out.cross_attn_ms = prof_cross_attn_ms_ / n;
        out.ffn_ms = prof_ffn_ms_ / n;
        out.hop_ms = prof_hop_ms_ / n;
        out.output_ms = prof_output_ms_ / n;
        return out;
    }

    void unload() override {
        if (!loaded_) return;
        const std::shared_ptr<AsyncErrorLatch> latch = loaded_->async_latch;
        const bool poisoned = loaded_->model && loaded_->model->drain_failed();
        const uint64_t fail_before = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        loaded_.reset();
        bytes_.clear();
        const uint64_t fail_after = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
        latch->throw_if_failed("dit unload");
        if (poisoned || fail_after != fail_before)
            throw std::runtime_error("LTX 2.5 transformer backend: drain or device free failed during unload");
    }

    // Measured: how far the load lowered each card's free memory. Wrong if something else used the card meanwhile.
    std::vector<uint64_t> device_bytes() const override { return bytes_; }

    Ltx25E2eL0GemmStats l0_gemm_stats() const override {
        if (!loaded_) return {};
        return {loaded_->model->l0_gemm_cards(), loaded_->model->l0_gemm_launches()};
    }

private:
    struct Loaded {
        std::shared_ptr<AsyncErrorLatch> async_latch = std::make_shared<AsyncErrorLatch>();
        std::vector<sycl::queue> queues;                // destroyed last: they own the contexts
        PostFreeDrain post_free;                        // runs after the model has freed its memory
        std::unique_ptr<Ltx25PipelineModel> model;
    };
    Ltx25PipelineModel& model() {
        if (!loaded_) throw std::logic_error("LTX 2.5 transformer backend: unloaded");
        return *loaded_->model;
    }
    std::unique_ptr<Loaded> loaded_;
    std::vector<uint64_t> bytes_;
    bool prof_on_ = ltx25_dev_prof_enabled();
    int prof_stage_ = 0;
    uint64_t prof_steps_ = 0;
    uint64_t prof_incomplete_steps_ = 0;
    double prof_total_ms_ = 0.0, prof_stage_ms_[2] = {0.0, 0.0};
    double prof_prepare_ms_ = 0.0, prof_hop_ms_ = 0.0, prof_output_ms_ = 0.0;
    double prof_self_attn_ms_ = 0.0, prof_text_attn_ms_ = 0.0, prof_cross_attn_ms_ = 0.0, prof_ffn_ms_ = 0.0;
};

} // namespace

std::unique_ptr<Ltx25DitBackend> make_ltx25_dit_backend(const std::string& path, const std::vector<sycl::device>& devices, const std::vector<int>& split,
                                                        const Ltx25E2eDitLimits& limits, int max_context_tokens, uint64_t vram_reserve_bytes) {
    if (devices.empty() || devices.size() != split.size())
        throw std::invalid_argument("LTX 2.5 transformer backend: needs one block count per device");
    for (size_t i = 0; i < devices.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (devices[i] == devices[j]) throw std::invalid_argument("LTX 2.5 transformer backend: a device is listed twice");
    Ltx25PipelineOptions options;
    options.split = split;
    options.hop = Ltx25Hop::HostStaged;                 // the only one that works across separate contexts
    options.vram_reserve_bytes = vram_reserve_bytes;
    options.use_l0_256grf_gemm = limits.use_l0_256grf_gemm;
    return std::make_unique<DitBackend>(path, devices, Ltx25ModelLimits{limits.frames, limits.v_tokens, limits.a_tokens, max_context_tokens, limits.ff_rows},
                                        options);
}

#endif

} // namespace b70::ltx25
