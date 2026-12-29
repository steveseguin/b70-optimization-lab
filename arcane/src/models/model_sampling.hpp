#pragma once
// Only the concrete model implementations need the device sampler. Factories
// and the CLI share ModelGraphBase, with the same layout in every TU.
#include "model_graph.hpp"
#include "sampler_plan_config.hpp"
#include "xe2_sampler.hpp"

namespace b70 {

class ModelGraph : public ModelGraphBase {
protected:
#if defined(B70_SAMPLER_HAS_SYCL)
    // Call inside the graph's rank-0 try/abort region when peers are waiting.
    // A single final prompt/decode row borrows the cached mask without copying.
    // Verify heads can sample all rows at once or one row at a time.
    void sample_target_rows_tp(const std::vector<sampler::RankLogits>& ranks, uint32_t M, const uint64_t* abs_pos,
                               const std::vector<std::vector<int32_t>>& hist, uint32_t* out,
                               const JsonVerifyPlan* plan = nullptr, uint32_t first = 0) {
        if (!json_active()) {
            sampler::sample_rows_tp(ranks, M, sampling_, abs_pos, hist, out, &sampler_scratch_, nullptr,
                                    ::b70::sampler_plan());
            return;
        }
        if (json_engine_->stopped()) throw sampler::JsonDeadEnd();
        const uint32_t words = sampler::mask_words(json_mask_bits_);
        std::span<const uint32_t> masks;
        if (plan) {
            if (plan->mask_bits != json_mask_bits_ || uint64_t(first) + M > uint32_t(plan->rows()))
                throw std::invalid_argument("json mask: verify plan does not cover target rows");
            masks = std::span<const uint32_t>(plan->masks).subspan(size_t(first) * words);
        } else {
            if (M != 1 || first) throw std::invalid_argument("json mask: missing verify plan");
            masks = json_engine_->allowed_mask();
        }
        sampler::apply_mask_and_sample_rows_tp(ranks, M, sampling_, abs_pos, hist, masks, words, json_mask_bits_,
                                                out, &sampler_scratch_, ::b70::sampler_plan());
    }
    // Pick for one full-vocab logits row on one queue (logits are penalized in place).
    // pos_after = sequence length after this row's token, so the row samples at abs_pos = pos_after - 1.
    int32_t sample_last_row_1rank(sycl::queue& q, float* logits, int vocab, int pos_after,
                                  const JsonVerifyPlan* plan = nullptr, uint32_t row = 0) {
        const uint64_t pos = static_cast<uint64_t>(std::max(pos_after - 1, 0));
        const std::vector<std::vector<int32_t>> hist{sampling_row_history()};
        uint32_t tok = 0;
        sample_target_rows_tp({{&q, logits, static_cast<uint32_t>(vocab), 0}}, 1, &pos, hist, &tok, plan, row);
        return tok == sampler::kNoToken ? 0 : static_cast<int32_t>(tok);
    }
    // Wave-10C: grow-only device scratch for every sampled step of this graph (no per-step malloc/free). Each rank
    // entry holds a queue handle, so destruction after the derived graph's queues is safe; a graph may call
    // release_sampler_scratch() earlier (e.g. before tearing down its own device state).
    sampler::SamplerScratch sampler_scratch_;
    void release_sampler_scratch() noexcept { sampler_scratch_.release(); }
#endif
};

} // namespace b70
