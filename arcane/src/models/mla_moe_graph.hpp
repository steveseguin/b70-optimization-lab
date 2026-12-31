#pragma once

#include "model_sampling.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "hc_glue.hpp"
#include "kernel_plan_config.hpp"
#include "prof_step.hpp"
#include "tp_allreduce.hpp"
#include "xe2_gemv.hpp"
#include "xe2_ops.hpp"
#include "prompt_lookup.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_mla_attn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70 {

class MlaMoeGraph final : public ModelGraph {
    static constexpr int latent = 512, rope = 64, kv_width = latent + rope, scale_width = kv_width / 32;
    static constexpr int wide_slots = 1;
    static constexpr int chunk_limit = 256;

    struct DenseWeight : DevWeight {
        using DevWeight::operator=;
        bool packed = false;
    };
    struct Layer {
        DenseWeight wq, wqa, wkv, wo;  // wq is the last Q projection in either layout
        float *attn_norm = nullptr, *qa_norm = nullptr, *kv_norm = nullptr, *ffn_norm = nullptr;
        const uint8_t *wk_b = nullptr, *wv_b = nullptr;
        bool wk_b_q8 = false, wv_b_q8 = false;
        DenseWeight wgate, wup, wdown;  // leading dense FFN or the shared expert
        DenseWeight router;
        float* bias = nullptr;
        DevWeight gate_exps, up_exps, down_exps;
        bool fused_gu = false;
        sycl::half *kv_f16 = nullptr, *kv_sc = nullptr;
        int8_t* kv_q8 = nullptr;
    };
    struct Rank {
        DevWeight tok_embd;
        DenseWeight lm_head;
        float* output_norm = nullptr;
        std::vector<Layer> layers;
        int32_t *tokens = nullptr, *ids = nullptr;
        float *x = nullptr, *norm = nullptr, *partial = nullptr, *logits = nullptr;
        TpP2pDoubleBuffer p2p_partial;
        uint16_t* host_wire = nullptr;  // device-side staging for the BF16 host transport
        float *qa = nullptr, *q_raw = nullptr, *q_absorbed = nullptr, *kv = nullptr;
        float *o_lat = nullptr, *o_v = nullptr, *attn_scratch = nullptr;
        float *gate = nullptr, *up = nullptr, *act = nullptr;
        float *router_logits = nullptr, *wts = nullptr, *moe_act = nullptr;
    };

    ModelConfig cfg;
    int tp, max_ctx, heads = 0, cur_pos = 0;
    const bool q8_kv;
    const bool lossless_prefill_xmx = env_flag("B70_MLA_LOSSLESS_PREFILL_XMX", true);
    const bool lossless_exact_iquant_moe = env_flag("B70_MLA_LOSSLESS_EXACT_IQUANT", false);
    const bool head_gemm_xmx = env_flag("B70_MLA_HEAD_GEMM_XMX", true);
    const bool prefill_dpas = env_flag("B70_MLA_PREFILL_DPAS", true);
    const int prefill_dpas_min_wgs = env_int("B70_MLA_PREFILL_DPAS_MIN_WGS", 0);
    bool in_prefill = false;
    GraphProf prof_{"mla_moe"};   // B70_PROF=1: printed to stderr after every request
    RuntimePromptLookup lookup_;
    QualityMode quality_mode_ = QualityMode::Lossless;
    DecodeWire decode_wire_ = DecodeWire::Auto;
    bool verify_p2p_warmed_ = false;
    int lookup_draft_k_ = 0;
    std::vector<int32_t> lookup_hist_;
    std::vector<sampler::RankLogits> sample_shards_;
    std::vector<std::vector<int32_t>> sample_histories_;
    int logits_capacity_ = 0;
    int speed_topk_ = kSpeedTopKDefault;
    bool layouts_valid = true;
    mla::YarnRopeConfig yarn;
    size_t scratch_floats = 0;
    std::vector<DeviceContext> devs;
    std::vector<Rank> ranks;
    TPAllReduce tp_comm;  // destroyed before the rank buffers and their device contexts
    const uint8_t* restore_blob = nullptr;

    static void load_layer(DeviceContext&, const GGUFFile&, Layer&, int il, int r, int tp,
                           std::vector<uint8_t>& stage);
    static void load_io(DeviceContext&, const GGUFFile&, Rank&, int r, int tp, std::vector<uint8_t>& stage);

    void validate_config() const {
        if (!cfg.is_mla_moe_arch() || cfg.nextn_predict_layers < 0 ||
            cfg.nextn_predict_layers >= cfg.n_layers || max_ctx <= 0)
            throw std::invalid_argument("MLA: invalid architecture, context or trunk layer count");
        if (cfg.kv_lora_rank != latent || cfg.rope_dim != rope || cfg.key_length_mla <= rope ||
            cfg.value_length_mla <= 0 || cfg.q_lora_rank < 0 || cfg.n_embd <= 0 ||
            cfg.n_heads <= 0 || cfg.n_heads % tp || cfg.n_heads / tp > 20 || cfg.vocab_size < tp)
            throw std::invalid_argument("MLA: incompatible head geometry or vocabulary");
        if (cfg.leading_dense_block_count < 0 || cfg.leading_dense_block_count > cfg.n_trunk_layers() ||
            (cfg.leading_dense_block_count && (cfg.n_ff <= 0 || cfg.n_ff % tp)) ||
            cfg.expert_count <= 0 || cfg.expert_count > 512 || cfg.expert_count % tp ||
            cfg.expert_used_count <= 0 || cfg.expert_used_count > std::min(16, cfg.expert_count) ||
            cfg.expert_ff_len <= 0 || cfg.expert_shared_count < 0 ||
            (cfg.expert_shared_count && (cfg.expert_shared_ff_len <= 0 || cfg.expert_shared_ff_len % tp)) ||
            cfg.expert_gating_func < 1 || cfg.expert_gating_func > 4 ||
            (cfg.expert_group_used_count > 0 && cfg.expert_group_used_count < cfg.expert_group_count))
            throw std::invalid_argument("MLA: unsupported dense FFN or expert routing geometry");

        // The projection, elementwise and split-K launchers use int for their geometry.
        const int64_t max_width = (std::numeric_limits<int>::max() - 256) / chunk_limit;
        if (cfg.n_embd > max_width || cfg.q_lora_rank > max_width ||
            int64_t(cfg.n_heads) * (int64_t(cfg.key_length_mla) + cfg.value_length_mla) > max_width ||
            cfg.n_ff > max_width || cfg.expert_shared_ff_len > max_width ||
            int64_t(cfg.expert_used_count) * cfg.expert_ff_len > max_width ||
            int64_t(max_ctx) * 2 > std::numeric_limits<int>::max())
            throw std::invalid_argument("MLA: model dimensions exceed kernel index range");
    }

    void allocate_rank(DeviceContext& d, Rank& rk, size_t partial_elems, bool request_p2p) {
        const size_t rows = std::min(max_ctx, chunk_limit);
        auto floats = [&](size_t width) { return d.alloc_dev<float>(rows * width); };
        rk.tokens = d.alloc_dev<int32_t>(rows);
        rk.x = floats(cfg.n_embd);
        rk.norm = floats(cfg.n_embd);
        rk.partial = d.alloc_dev<float>((request_p2p ? 2u : 1u) * partial_elems);
        if (request_p2p) rk.p2p_partial.bind(rk.partial, partial_elems);
        if (cfg.q_lora_rank) rk.qa = floats(cfg.q_lora_rank);
        rk.q_raw = floats(heads * cfg.key_length_mla);
        auto check_a64 = [](const void* p) {
            if (reinterpret_cast<uintptr_t>(p) % 64)
                throw std::runtime_error("MLA: unaligned 64B device allocation");
        };
        rk.q_absorbed = floats(heads * kv_width);
        check_a64(rk.q_absorbed);
        rk.kv = floats(kv_width);
        rk.o_lat = floats(heads * latent);
        rk.o_v = floats(heads * cfg.value_length_mla);
        check_a64(rk.o_lat);
        check_a64(rk.norm);
        check_a64(rk.o_v);
        if (rk.qa) check_a64(rk.qa);
        rk.attn_scratch = d.alloc_dev<float>(scratch_floats);
        const int ff = std::max(cfg.leading_dense_block_count ? cfg.n_ff : 0,
                                cfg.expert_shared_count ? cfg.expert_shared_ff_len : 0) / tp;
        if (ff) {
            rk.gate = floats(ff);
            rk.up = floats(ff);
            rk.act = floats(ff);
            check_a64(rk.act);
        }
        rk.router_logits = floats(cfg.expert_count);
        rk.ids = d.alloc_dev<int32_t>(rows * cfg.expert_used_count);
        rk.wts = floats(cfg.expert_used_count);
        rk.moe_act = floats(size_t(cfg.expert_used_count) * cfg.expert_ff_len);
        rk.logits = d.alloc_dev<float>(size_t(logits_capacity_) * rk.lm_head.N);
        for (auto& l : rk.layers) {
            const size_t n = size_t(max_ctx) * kv_width;
            if (q8_kv) {
                l.kv_q8 = d.alloc_dev<int8_t>(n);
                l.kv_sc = d.alloc_dev<sycl::half>(size_t(max_ctx) * scale_width);
                check_a64(l.kv_q8);
            } else {
                l.kv_f16 = d.alloc_dev<sycl::half>(n);
                check_a64(l.kv_f16);
            }
        }
    }

    static void check_reserve(const DeviceContext& d) {
        constexpr size_t reserve = size_t{512} << 20;
        if (d.effective_free_mem() < reserve)
            throw std::runtime_error("MLA: less than 512 MiB free on card " + std::to_string(d.card_idx));
    }

public:
    MlaMoeGraph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, bool use_q8_kv, int num_slots)
        : cfg(gguf.cfg), tp(static_cast<int>(cards.size())),
          max_ctx(std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train)), q8_kv(use_q8_kv) {
        if (num_slots != wide_slots || (tp != 1 && tp != 2 && tp != 4))
            throw std::invalid_argument("MLA requires one slot and TP 1, 2 or 4");
        validate_config();
        logits_capacity_ = 1 + std::clamp(env_int("B70_PROMPT_LOOKUP", 0), 0, kVerifyChunkMax - 1);
        heads = cfg.n_heads / tp;
        scratch_floats = mla::mla_absorbed_decode_scratch_floats_max(heads, latent);
        yarn = {cfg.rope_theta, cfg.rope_freq_scale, cfg.yarn_ext_factor, cfg.yarn_attn_factor,
                cfg.yarn_beta_fast, cfg.yarn_beta_slow, cfg.yarn_orig_ctx, true, true};
        const double mscale = mla::detail::resolve_yarn_params(rope, yarn).mscale;
        if (!std::isfinite(mscale) || !std::isfinite(cfg.mla_rope_mscale) ||
            std::abs(mscale - cfg.mla_rope_mscale) > 2 * std::numeric_limits<float>::epsilon() * std::abs(mscale))
            throw std::invalid_argument("MLA: inconsistent GGUF YaRN RoPE magnitude");

#if defined(__linux__)
        setenv("ZES_ENABLE_SYSMAN", "1", 0);  // query live free memory, including allocations by other processes
#endif
        const auto gpus = enumerate_intel_gpus();
        devs.reserve(tp);
        for (int card : cards) {
            if (card < 0 || size_t(card) >= gpus.size() || std::count(cards.begin(), cards.end(), card) != 1)
                throw std::invalid_argument("MLA: invalid or duplicate card index");
            devs.emplace_back(gpus[card], card);
            apply_vram_cap_from_env(devs.back(), devs.size() - 1, cards.size());   // B70_VRAM_CAP_MIB, by rank order
            const auto& d = devs.back();
            if (!d.q.is_in_order() || !d.dev.has(sycl::aspect::ext_intel_free_memory))
                throw std::runtime_error("MLA requires an in-order queue and free-memory reporting (ZES_ENABLE_SYSMAN=1)");
            check_reserve(d);
        }
        ranks.resize(tp);
        const bool request_p2p = tp > 1 && tp_p2p_env_enabled();
        // Both phases start on a 64-byte boundary, including for short context limits.
        const size_t partial_elems = (size_t(std::min(chunk_limit, max_ctx)) * cfg.n_embd + 15u) & ~size_t{15};
        std::vector<uint8_t> stage(16u << 20);
        for (int r = 0; r < tp; ++r) {
            auto& d = devs[r];
            auto& rk = ranks[r];
            load_io(d, gguf, rk, r, tp, stage);
            rk.layers.resize(cfg.n_trunk_layers());
            allocate_rank(d, rk, partial_elems, request_p2p);
            check_reserve(d);
            for (int il = 0; il < cfg.n_trunk_layers(); ++il) {
                load_layer(d, gguf, rk.layers[il], il, r, tp, stage);
                d.q.wait_and_throw();
                check_reserve(d);
            }
        }
        if (tp > 1) {
            tp_comm.init(tp, partial_elems);
            const bool raw_l0 = tp_comm.init_l0(devs);
            std::string why;
            std::array<float*, TP_MAX_RANKS> bufs{};
            for (int r = 0; r < tp; ++r) bufs[r] = ranks[r].partial;
            if (request_p2p && tp_comm.init_p2p(devs, bufs, partial_elems, &why, /*enable_bf16_storage=*/true)) {
                std::fprintf(stderr, "[MLA-MoE] TP=%d Direct GPU P2P AllReduce enabled (%s barrier at decode)\n",
                             tp, tp_comm.p2p_gpu_barrier_would_run(cfg.n_embd, devs[0].q) ? "GPU mailbox" : "host");
            } else {
                for (int r = 0; r < tp; ++r)
                    if (host_bf16_shape()) ranks[r].host_wire = devs[r].alloc_dev<uint16_t>(host_wire_elems());
                std::fprintf(stderr, "[MLA-MoE] TP=%d Direct GPU P2P AllReduce %s (%s), %s host staging\n", tp,
                             request_p2p ? "unavailable" : "disabled", request_p2p ? why.c_str() : "B70_TP_P2P=0",
                             raw_l0 ? "raw Level Zero" : "SYCL");
            }
        }
        if (q8_kv) set_quality_mode(int(QualityMode::Balanced), -1, 0);
        hc.init("MLA-MoE", wide_slots);
        configure_lookup(logits_capacity_ - 1);
    }

    ~MlaMoeGraph() override {
        for (auto& d : devs) {
            try { d.q.wait(); } catch (...) {}
        }
        try { prof_.report(); } catch (...) {}
    }

private:
    void reserve_sampling_history(const sampler::SamplingParams& p) {
        if (!sampling_needed(p)) return;
        sampling_history.reserve(max_ctx);
        if (!p.has_rep()) return;
        const int n = p.repetition_last_n;
        const size_t window = n < 0 ? max_ctx : std::min(n, max_ctx);
        sample_histories_.front().reserve(window);
        {
            std::lock_guard<std::mutex> lock(sampler_scratch_.mu);
            sampler_scratch_.host.hist.reserve(window);
        }
    }

    // Only called at an empty sequence. A fresh disabled graph has one
    // logits row per rank and no lookup history or index. Keep high-water
    // capacities across resets and decreases (including a later disable).
    void configure_lookup(int depth) {
        const int rows = depth + 1;
        sample_shards_.resize(tp);
        if (sample_histories_.size() < size_t(rows)) sample_histories_.resize(rows);
        if (depth) {
            lookup_hist_.reserve(max_ctx);
            if (hc.active(wide_slots)) hc.hist.reserve(max_ctx);
            reserve_sampling_history(sampling_);
            std::lock_guard<std::mutex> lock(sampler_scratch_.mu);
            sampler_scratch_.host.reserve_lookup(tp, rows, 1);
            for (int r = 0; r < tp; ++r) sampler_scratch_.rank(r, devs[r].q);
        }

        // Stage a grow on every rank before publishing any pointer or depth.
        // New buffers have never been submitted. Old ones are idle after the drain.
        std::array<float*, TP_MAX_RANKS> pending{};
        auto release = [&](int r, float* ptr, int capacity) {
            auto& d = devs[r];
            auto it = std::find(d.allocs.begin(), d.allocs.end(), ptr);
            sycl::free(ptr, d.ctx);
            d.allocs.erase(it);
            d.total_vram_bytes -= size_t(capacity) * ranks[r].lm_head.N * sizeof(float);
        };
        try {
            if (rows > logits_capacity_) {
                for (int r = 0; r < tp; ++r) {
                    auto& d = devs[r];
                    d.q.wait_and_throw();
                    d.allocs.reserve(d.allocs.size() + 1);
                    pending[r] = d.alloc_dev<float>(size_t(rows) * ranks[r].lm_head.N);
                    check_reserve(d);
                }
            }
            lookup_.configure(depth, 3, max_ctx);
        } catch (...) {
            for (int r = 0; r < tp; ++r)
                if (pending[r]) release(r, pending[r], rows);
            throw;
        }
        lookup_draft_k_ = depth;
        if (rows > logits_capacity_) {
            const int old_rows = std::exchange(logits_capacity_, rows);
            for (int r = 0; r < tp; ++r) std::swap(ranks[r].logits, pending[r]);
            for (int r = 0; r < tp; ++r) release(r, pending[r], old_rows);
        }
    }

    bool host_bf16_shape() const {
        const size_t count = size_t(cfg.n_embd);
        return count >= TP_BF16_WIRE_MIN_ELEMS && count % 16 == 0 && count <= tp_comm.bf16_cap;
    }

    // Lookup can be enabled or widened after construction. Keep the one-row
    // eligibility rule and reserve enough staging for every supported width.
    size_t host_wire_elems() const {
        return std::min(tp_comm.bf16_cap, size_t(kVerifyChunkMax) * cfg.n_embd);
    }

    bool decode_uses_bf16() const {
        if (tp == 1 || !decode_wire_is_bf16(decode_wire_, quality_mode_)) return false;
        // Choose one wire for the whole request, including misses and short drafts.
        const size_t count = size_t(lookup_draft_k_ ? kVerifyChunkMax : 1) * cfg.n_embd;
        return tp_comm.has_p2p() ? tp_comm.p2p_bf16_would_run(count, devs[0].q)
                                 : ranks[0].host_wire && count <= host_wire_elems();
    }

    static void set_layout(sycl::queue& q, DenseWeight& w, bool pack) {
        namespace dpas = dense_kquant_iq4xs_dpas;
        if (pack == w.packed || !dpas::is_dense_dpas_eligible(w.type, w.ptr, w.N, w.K)) return;
        const auto convert = pack ? dpas::repack_dense_to_xmx_gpu_inplace : dpas::unrepack_dense_from_xmx_gpu_inplace;
        if (!convert(q, w.type, w.ptr, w.N, w.K))
            throw std::runtime_error("MLA: dense DPAS layout conversion failed");
        w.packed = pack;
    }

    void project(sycl::queue& q, const DenseWeight& w, const float* x, float* out, int M, bool add = false) const {
        if (w.packed) {
            if (!dense_kquant_iq4xs_dpas::launch_dense_dpas_m8(q, w.type, w.ptr, x, out, w.N, w.K, M, nullptr, add,
                                                               nullptr, 0, kernel_plan::dense_dpas_plan(M), ::b70::prof_emit))
                throw std::logic_error("MLA: invalid packed dense projection");
        } else {
            // Verification uses the serial decode reader. Ordinary prefill can project the full chunk.
            for (int off = 0; off < M;) {
                const int n = verify_chunk_cap(M - off, kVerifyChunkMax);
                launch_gemm(q, w.type, w.ptr, x + size_t(off) * w.K, out + size_t(off) * w.N,
                            w.N, w.K, n, nullptr, add, false, false, quality_mode_ != QualityMode::Lossless,
                            kernel_plan::gemv_runtime_plan(), drafter_mode_on());
                off += n;
            }
        }
    }

public:
    bool set_quality_mode(int mode, int speed_topk, float /*speed_delta*/) override {
        if (!layouts_valid) throw std::runtime_error("MLA: dense weight layout is invalid");
        if (cur_pos || mode < 0 || mode > 2 || (q8_kv && mode == int(QualityMode::Lossless))) return false;
        const auto next = static_cast<QualityMode>(mode);
        if (!decode_wire_allowed(decode_wire_, next)) return false;
        // Raw weights use GemvMR for single-token decode and still support XMX prefill.
        static const bool dense_dpas = env_flag("B70_MLA_DENSE_DPAS", false);
        const bool pack = next != QualityMode::Lossless;
        if (dense_dpas && pack != (quality_mode_ != QualityMode::Lossless)) {
            // An asynchronous conversion failure leaves the affected allocation unreadable in either layout.
            layouts_valid = false;
            for (int r = 0; r < tp; ++r) {
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                for (auto& l : rk.layers)
                    for (auto* w : {&l.wqa, &l.wq, &l.wkv, &l.wo, &l.wgate, &l.wup, &l.wdown, &l.router})
                        set_layout(q, *w, pack);
                if (rk.lm_head.ptr != rk.tok_embd.ptr) set_layout(q, rk.lm_head, pack);
                q.wait_and_throw();
            }
            layouts_valid = true;
        }
        quality_mode_ = next;
        hc.last_prompt_snapshot_len = 0;
        if (speed_topk >= 0) speed_topk_ = speed_topk;
        return true;
    }
    int active_moe_top_k() const override {
        return quality_mode_ == QualityMode::Speed && speed_topk_ > 0
            ? std::min(speed_topk_, cfg.expert_used_count) : cfg.expert_used_count;
    }
    bool set_runtime_option(const std::string& key, int val) override {
        if (key == "prompt_lookup") {
            if (cur_pos || val < 0 || val >= kVerifyChunkMax) return false;
            configure_lookup(val);
            return true;
        }
        if (key == "decode_wire") {
            if (cur_pos || val < 0 || val > 2) return false;
            const auto wire = static_cast<DecodeWire>(val);
            if (!decode_wire_allowed(wire, quality_mode_)) return false;
            decode_wire_ = wire;
            return true;
        }
        if (key != "speed_topk" || val < 0 || val > cfg.expert_count) return false;
        const auto next = val > 0 && val < cfg.expert_used_count ? QualityMode::Speed : quality_mode_;
        return set_quality_mode(int(next), val, 0);
    }
    const char* decode_wire_active() const override {
        if (tp_comm.has_p2p()) return decode_uses_bf16() ? "p2p-bf16" : "p2p-f32";
        return decode_uses_bf16() ? "bf16" : "f32";
    }

private:
    static void require_launch(bool launched, const char* operation) {
        if (!launched) throw std::runtime_error(std::string("MLA rejected ") + operation);
    }

    // Keep the shared reducer's vector loads, scalar tail and exact rank-pair order.
    // Only the destination epilogue changes: x += sum, with no intermediate store.
    template<int TP, class Wire>
    struct P2pResidual : TpP2pReduceF32Kernel<TP, Wire> {
        void operator()(sycl::nd_item<1> it) const {
            const size_t i = it.get_global_linear_id();
            if (i < this->n4) {
                reinterpret_cast<sycl::float4*>(this->dst)[i] += this->template sum_at<sycl::float4>(i);
            } else {
                const size_t e = 4u * this->n4 + (i - this->n4);
                if (e < this->count) this->dst[e] += this->template sum_at<float>(e);
            }
        }
    };

    template<class Wire>
    sycl::event reduce_into_x(sycl::queue& q, const Wire* const* src, float* x, size_t count) const {
        const size_t n4 = count / 4, items = n4 + count % 4;
        constexpr size_t wg = TP_P2P_REDUCE_WG;
        const sycl::nd_range<1> range(((items + wg - 1) / wg) * wg, wg);
        if (tp == 2)
            return q.parallel_for(range, P2pResidual<2, Wire>{{src[0], src[1], nullptr, nullptr, x, n4, count}});
        return q.parallel_for(range, P2pResidual<4, Wire>{{src[0], src[1], src[2], src[3], x, n4, count}});
    }

    void sum_and_add_residual_rank(int r, size_t count, bool bf16) {
        auto& rk = ranks[r];
        auto& q = devs[r].q;
        if (tp_comm.has_p2p()) {
            tp_comm.allreduce_p2p_rank_custom(r, q, rk.p2p_partial.phase, count, []() noexcept {},
                [&](const auto* const* peers, float*) { return reduce_into_x(q, peers, rk.x, count); },
                nullptr, nullptr, TPAllReduce::DIAG_OTHER, bf16);
            // Peers may still be reading the producer's phase on their own queues.
            rk.p2p_partial.flip();
            rk.partial = rk.p2p_partial.cur();
        } else if (bf16) {
            if (!rk.host_wire || count > host_wire_elems())
                throw std::length_error("MLA: BF16 pack exceeds host wire staging");
            auto* wire = rk.host_wire;
            auto* x = rk.x;
            launch_tp_pack_bf16(q, rk.partial, wire, count);
            tp_comm.allreduce_sum_bf16_rank(r, q, wire, count, []() noexcept {});
            q.parallel_for(sycl::range<1>(count / 4), [=](sycl::id<1> i) {
                reinterpret_cast<sycl::float4*>(x)[i[0]] += tp_p2p_load_bf16x4(wire, i[0]);
            });
        } else {
            tp_comm.sum_overwrite_rank(r, q, rk.partial, count);
            launch_add_inplace(q, rk.x, rk.partial, count);
        }
    }

    void attention(sycl::queue& q, Rank& rk, const Layer& l, int M, int pos0, ProfSection& prof) const {
        const int qk = cfg.key_length_mla, nope = qk - rope, value = cfg.value_length_mla;
        const auto fmt = q8_kv ? mla::MlaKvFormat::Q8_0 : mla::MlaKvFormat::FP16;
        const bool exact2 = quality_mode_ == QualityMode::Lossless;
        const bool use_prefill_dpas = !verify_mode_on() && prefill_dpas &&
            mla::mla_prefill_dpas_profitable(M, pos0, heads, exact2, prefill_dpas_min_wgs);
        prof.next("attn_norm");
        launch_rmsnorm(q, rk.x, l.attn_norm, rk.norm, M, cfg.n_embd, cfg.rms_eps);
        const float* q_input = rk.norm;
        prof.next("qkv", l.wqa.nbytes + l.wq.nbytes + l.wkv.nbytes);
        if (cfg.q_lora_rank) {
            project(q, l.wqa, rk.norm, rk.qa, M);
            launch_rmsnorm(q, rk.qa, l.qa_norm, rk.qa, M, cfg.q_lora_rank, cfg.rms_eps);
            q_input = rk.qa;
        }
        project(q, l.wq, q_input, rk.q_raw, M);
        project(q, l.wkv, rk.norm, rk.kv, M);
        prof.next("q_absorb");
        require_launch(mla::launch_mla_head_gemv(q, l.wk_b_q8, l.wk_b, rk.q_raw, rk.q_absorbed,
                       M, heads, latent, nope, heads * qk, qk, heads * kv_width, kv_width,
                       exact2, head_gemm_xmx, prof_.step ? ::b70::prof_emit : nullptr), "Q absorption");
        prof.next("rope_kv");
        require_launch(mla::launch_mla_rope_kv_write(q, rk.q_raw, rk.q_absorbed, rk.kv, rk.kv + latent,
                       fmt, l.kv_f16, l.kv_q8, l.kv_sc, M, heads, latent, rope, pos0, yarn,
                       kv_width, latent, kv_width, kv_width, kv_width, scale_width, l.kv_norm, cfg.rms_eps,
                       nullptr, 0u, nullptr, nullptr, qk, nope,
                       prof_.step ? ::b70::prof_emit : nullptr), "RoPE and latent KV write");
        prof.next("attention");
        if (use_prefill_dpas) {
            require_launch(mla::launch_mla_absorbed_prefill_dpas(q, rk.q_absorbed, fmt,
                           l.kv_f16, l.kv_q8, l.kv_sc, rk.o_lat, M, pos0, heads, cfg.mla_attn_scale, exact2,
                           prof_.step ? ::b70::prof_emit : nullptr),
                           "latent prefill attention");
        } else {
            for (int off = 0; off < M;) {
                const int step = mla::mla_attn_chunk_rows(pos0 + off, M - off);
                const size_t head_offset = size_t(off) * heads;
                // Chunks split at 2048. Verify uses the serial position threshold.
                // Lossless SIMT MR=2/4 groups independent queries with the same
                // 16-slice reduction, per-row causal end and ordered live splits as MR=1.
                const bool allow_dpas = !exact2 && ((!verify_mode_on() && step >= 2) || pos0 + off >= 2048);
                require_launch(mla::launch_mla_absorbed_decode(q, rk.q_absorbed + head_offset * kv_width,
                               fmt, l.kv_f16, l.kv_q8, l.kv_sc, rk.o_lat + head_offset * latent,
                               step, pos0 + off, heads, latent, rope, cfg.mla_attn_scale, kv_width, scale_width,
                               rk.attn_scratch, scratch_floats, allow_dpas, prof_.step ? ::b70::prof_emit : nullptr),
                               "latent attention");
                off += step;
            }
        }
        prof.next("v_proj");
        require_launch(mla::launch_mla_head_gemv(q, l.wv_b_q8, l.wv_b, rk.o_lat, rk.o_v, M, heads,
                       value, latent, heads * latent, latent, heads * value, value,
                       exact2, head_gemm_xmx, prof_.step ? ::b70::prof_emit : nullptr), "value projection");
        prof.next("wo", l.wo.nbytes);
        project(q, l.wo, rk.o_v, tp == 1 ? rk.x : rk.partial, M, tp == 1);
    }

    bool use_exact_iquant_moe(uint32_t gate_type, uint32_t down_type) const noexcept {
        return gate_type == GGML_IQ1_S || down_type == GGML_IQ1_S ||
               (quality_mode_ == QualityMode::Lossless && lossless_exact_iquant_moe);
    }

    void ffn(int r, const Layer& l, int M, bool bf16, ProfSection& prof) {
        auto& q = devs[r].q;
        auto& rk = ranks[r];
        prof.next("ffn_norm");
        launch_rmsnorm(q, rk.x, l.ffn_norm, rk.norm, M, cfg.n_embd, cfg.rms_eps);
        const bool routed = l.router.ptr != nullptr;
        // In lossless mode keep x + (routed + shared) parenthesized as before.
        const bool direct = tp == 1 && !(routed && l.wgate.ptr && quality_mode_ == QualityMode::Lossless);
        float* out = direct ? rk.x : rk.partial;
        if (routed) {
            const int top = active_moe_top_k(), local = cfg.expert_count / tp;
            prof.next("moe_router", l.router.nbytes);
            project(q, l.router, rk.norm, rk.router_logits, M);
            prof.next("moe_route");
            require_launch(mla::launch_mla_moe_route(q, rk.router_logits, M, cfg.expert_count, top,
                           static_cast<mla::MlaMoeGatingFunc>(cfg.expert_gating_func), cfg.expert_weights_norm,
                           cfg.expert_weights_scale, rk.ids, rk.wts, l.bias,
                           nullptr, 6.103515625e-5f, prof_.step ? ::b70::prof_emit : nullptr), "expert routing");
            prof.next("moe_ffn_xmx");   // prof_set_sub_phase() may split it into moe_gate_up and moe_down
            for (int off = 0; off < M;) {
                const int n = verify_chunk_cap(M - off, kVerifyChunkMax);
                const size_t row = size_t(off) * cfg.n_embd, pair = size_t(off) * top;
                launch_moe_ffn(q, l.gate_exps.type, l.down_exps.type, false, l.gate_exps.ptr,
                               l.fused_gu ? nullptr : l.up_exps.ptr, l.down_exps.ptr,
                               rk.norm + row, rk.ids + pair, rk.wts + pair, rk.moe_act, out + row,
                               n, top, cfg.expert_ff_len, cfg.n_embd, direct, r * local, (r + 1) * local,
                               cfg.expert_count, use_exact_iquant_moe(l.gate_exps.type, l.down_exps.type), false,
                               kernel_plan::gemv_runtime_plan());
                off += n;
            }
        }
        if (l.wgate.ptr) {
            prof.next(routed ? "shexp_gate_up" : "gate_up", l.wgate.nbytes + l.wup.nbytes);
            project(q, l.wgate, rk.norm, rk.gate, M);
            project(q, l.wup, rk.norm, rk.up, M);
            launch_swiglu(q, rk.gate, rk.up, rk.act, M, l.wgate.N);
            prof.next(routed ? "shexp_down" : "down", l.wdown.nbytes);
            project(q, l.wdown, rk.act, out, M, routed || direct);
        }
        const size_t count = size_t(M) * cfg.n_embd;
        if (tp > 1) {
            prof.sync("tp_allreduce_ffn");
            sum_and_add_residual_rank(r, count, bf16);
        } else if (!direct) {
            prof.next("ffn_add");
            launch_add_inplace(q, rk.x, out, count);
        }
    }

public:
    int mtp_draft_count() const override { return lookup_draft_k_; }
    const char* spec_kind() const override { return lookup_draft_k_ > 0 ? "lookup" : "none"; }
    bool supports_prompt_lookup() const override { return wide_slots == 1; }
    bool supports_sampling() const override { return true; }
    void set_sampling(const sampler::SamplingParams& p) override {
        if (lookup_draft_k_) reserve_sampling_history(p);
        ModelGraph::set_sampling(p);
    }
    bool supports_json_schema() const override { return true; }
    int current_pos() const override { return cur_pos; }
    int slot_ctx_limit() const override { return max_ctx; }
    int max_prefill_chunk() const override { return chunk_limit; }
    size_t total_vram_bytes() const override {
        size_t bytes = 0;
        for (const auto& d : devs) bytes += d.total_vram_bytes;
        return bytes;
    }
    void reset() override {
        if (tp_comm.has_p2p()) {
            for (int r = 0; r < tp; ++r) tp_comm.enqueue_p2p_timeout(r, devs[r].q);
            for (auto& d : devs) d.q.wait_and_throw();
            tp_comm.reset_p2p_status();
            for (auto& rk : ranks) {
                rk.p2p_partial.reset();
                rk.partial = rk.p2p_partial.cur();
            }
        }
        cur_pos = 0;
        lookup_hist_.clear();
        lookup_.clear();
        restore_blob = nullptr;
        hc.on_reset();
    }

private:
    // The head projects either the last row for prefill/decode or every row for verification.
    void forward_rows(const int32_t* tokens, int M, int logits_rows) {
        if (!tokens || M <= 0 || M > chunk_limit || M > max_ctx - cur_pos)
            throw std::invalid_argument("MLA: invalid chunk or context limit exceeded");
        if (!layouts_valid) throw std::runtime_error("MLA: dense weight layout is invalid");
        for (int m = 0; m < M; ++m)
            if (tokens[m] < 0 || tokens[m] >= cfg.vocab_size) throw std::out_of_range("MLA token outside vocabulary");
        const bool verify = (M == 1) || (logits_rows > 1) || verify_mode_on() ||
                            (quality_mode_ == QualityMode::Lossless && !lossless_prefill_xmx);
        const size_t count = size_t(M) * cfg.n_embd;
        // Gate the 3.3s GPU spin mailbox strictly to warmed verify passes (M <= 8 decode / lookup);
        // prefill chunks (M >= 9..32) and the cold first verify pass use host rendezvous + P2P read
        // so lazy module loads cannot trip poll_limit.
        const bool saved_gpu_bar = tp_comm.p2p_gpu_barrier_enabled;
        const bool use_gpu_mailbox = tp > 1 && saved_gpu_bar && verify && verify_p2p_warmed_;
        const bool bf16 = !in_prefill && (M == 1 || logits_rows > 1) && logits_rows && cur_pos > 0 &&
                          (!tp_comm.has_p2p() || use_gpu_mailbox) && decode_uses_bf16();
        if (tp > 1) tp_comm.p2p_gpu_barrier_enabled = use_gpu_mailbox;
        try {
            tp_comm.run_parallel([&](int r) {
                VerifyScope scope(verify);
                auto& q = devs[r].q;
                auto& rk = ranks[r];
                ProfSection prof(q, prof_.rank(r));
                prof.next("embed");
                InlineTokens8 in{};
                if (M <= 8) std::copy_n(tokens, M, in.ids);
                else {
                    q.memcpy(rk.tokens, tokens, size_t(M) * sizeof(*tokens));
                    q.wait_and_throw();  // caller owns the host buffer
                }
                launch_embed_lookup(q, rk.tok_embd.type, rk.tok_embd.ptr, M <= 8 ? nullptr : rk.tokens,
                                    rk.x, M, cfg.n_embd, 1.0f, in);
                for (const auto& l : rk.layers) {
                    attention(q, rk, l, M, cur_pos, prof);
                    if (tp > 1) {
                        prof.sync("tp_allreduce_attn");
                        sum_and_add_residual_rank(r, count, bf16);
                    }
                    ffn(r, l, M, bf16, prof);
                }
                if (logits_rows > 0) {
                    const float* x = rk.x + size_t(M - logits_rows) * cfg.n_embd;
                    prof.next("head_norm");
                    launch_rmsnorm(q, x, rk.output_norm, rk.norm, logits_rows, cfg.n_embd, cfg.rms_eps);
                    prof.next("head", rk.lm_head.nbytes);
                    project(q, rk.lm_head, rk.norm, rk.logits, logits_rows);
                }
                prof.end();
                if (tp > 1 && tp_comm.p2p_gpu_pending[r]) {
                    tp_comm.enqueue_p2p_timeout(r, q);
                    q.wait_and_throw();
                    tp_comm.check_p2p_timeout(r);
                } else if (logits_rows <= 0) {
                    q.wait_and_throw();
                }
            });
        } catch (...) {
            tp_comm.p2p_gpu_barrier_enabled = false;
            throw;
        }
        if (tp > 1) {
            tp_comm.p2p_gpu_barrier_enabled = saved_gpu_bar;
            if (verify) verify_p2p_warmed_ = true;
        }
    }

    void sample_logits(int first_row, int rows, int pos, int32_t* out, const JsonVerifyPlan* plan = nullptr) {
        ProfSection prof(devs[0].q, prof_.step);
        prof.host("sample");
        auto& shards = sample_shards_;
        uint32_t start = 0;
        for (int r = 0; r < tp; ++r) {
            const auto n = static_cast<uint32_t>(ranks[r].lm_head.N);
            shards[r] = {&devs[r].q, ranks[r].logits + size_t(first_row) * n, n, start};
            start += n;
        }
        uint64_t positions[kVerifyChunkMax];
        uint32_t picks[kVerifyChunkMax];
        for (int m = 0; m < rows; ++m) positions[m] = uint64_t(pos + m);
        // Only greedy rows are sampled in bulk. Sampled rows use their own committed history.
        auto& histories = sample_histories_;
        histories.front().clear();
        if (sampling_.has_rep()) {
            const int n = sampling_.repetition_last_n;
            const size_t keep = n < 0 ? sampling_history.size() : std::min(sampling_history.size(), size_t(n));
            histories.front().assign(sampling_history.end() - keep, sampling_history.end());
        }
        try {
            sample_target_rows_tp(shards, rows, positions, histories, picks, plan, first_row);
            for (int m = 0; m < rows; ++m) {
                if (m == 0 && json_active()) sampler::check_masked_token(picks[m]);
                out[m] = picks[m] == sampler::kNoToken ? (json_active() ? -1 : 0) : static_cast<int32_t>(picks[m]);
            }
        } catch (const sampler::JsonDeadEnd&) {
            if (tp > 1) tp_comm.barrier.abort();
            throw;
        }
    }

    static bool is_stop(int32_t token, const std::vector<int32_t>* stops) {
        return stops && std::find(stops->begin(), stops->end(), token) != stops->end();
    }

    void forward_verify_batch(const int32_t* tokens, int M, int32_t* out_sampled,
                              const std::vector<int32_t>* stops, const JsonVerifyPlan* plan = nullptr) {
        if (M < 1 || M > lookup_draft_k_ + 1) throw std::invalid_argument("MLA: invalid verify width");
        forward_rows(tokens, M, M);
        if (!logits_selection_active()) {
            sample_logits(0, M, cur_pos, out_sampled);
            return;
        }
        // UniversalEngine already recorded tokens[0] and will append the accepted drafts on return.
        struct RestoreHistory {
            std::vector<int32_t>& hist;
            size_t size;
            ~RestoreHistory() { hist.resize(size); }
        } restore{sampling_history, sampling_history.size()};
        for (int m = 0; m < M; ++m) {
            sample_logits(m, 1, cur_pos + m, out_sampled + m, plan);
            if (m + 1 == M || out_sampled[m] != tokens[m + 1] || is_stop(out_sampled[m], stops)) break;
            if (sampling_.has_rep()) sampling_history.push_back(tokens[m + 1]);
        }
    }

    void commit_tokens(const int32_t* tokens, int n) {
        if (lookup_draft_k_ > 0 && !in_prefill) lookup_hist_.insert(lookup_hist_.end(), tokens, tokens + n);
        cur_pos += n;
        hc.on_tokens(wide_slots, tokens, n);
    }

public:
    void set_prof_prefill(bool on) noexcept override { prof_.in_prefill = on; }
    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (json_engine_ && json_engine_->stopped()) return -1;
        const ProfStep step(prof_, devs[0].q, in_prefill || prof_.in_prefill || M > 1, M);
        forward_rows(tokens, M, compute_logits ? 1 : 0);
        int32_t next = -1;
        if (compute_logits) sample_logits(0, 1, cur_pos + M - 1, &next);
        commit_tokens(tokens, M);
        return next;
    }

    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens,
                         int* out_drafted, int* out_accepted, const std::vector<int32_t>* stop_ids) override {
        out_tokens.clear();
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        if (max_new <= 0 || cur_pos >= max_ctx || (json_engine_ && json_engine_->stopped())) return;
        ProfStep step(prof_, devs[0].q, /*is_prefill=*/false, 0);
        const int cap = std::min({lookup_draft_k_, max_new - 1, std::max(0, max_ctx - cur_pos - 1),
                                  kVerifyChunkMax - 1});
        int32_t batch[kVerifyChunkMax] = {cur_tok};
        // A cold P2P pass uses FP32 host rendezvous. Consume just the anchor
        // so subsequent rows can use the warmed mailbox exactly as in serial decode.
        const bool cold_p2p = !verify_p2p_warmed_ && tp_comm.has_p2p() &&
                              decode_wire_is_bf16(decode_wire_, quality_mode_);
        int nd = cap > 0 && !cold_p2p
            ? lookup_.propose(lookup_hist_.data(), int(lookup_hist_.size()), cur_tok, cap, batch + 1) : 0;
        if (nd == 0) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            step.tokens = 1;
            return;
        }
        int32_t sampled[kVerifyChunkMax];
        if (json_active()) {
            const auto plan = json_verify_plan(batch, nd + 1);
            if (!plan.rows()) return;
            nd = plan.rows() - 1;
            forward_verify_batch(batch, nd + 1, sampled, stop_ids, &plan);
        } else {
            forward_verify_batch(batch, nd + 1, sampled, stop_ids);
        }
        int accepted = 0;
        while (accepted < nd && !is_stop(sampled[accepted], stop_ids) &&
               sampled[accepted] == batch[accepted + 1]) ++accepted;
        // The last emitted token is the next anchor. KV beyond the committed prefix is overwritten.
        out_tokens.assign(sampled, sampled + accepted + 1);
        step.tokens = accepted + 1;
        commit_tokens(batch, accepted + 1);
        if (out_drafted) *out_drafted = nd;
        if (out_accepted) *out_accepted = accepted;
    }

    // Only one copy of the replicated latent cache goes into the host LRU.
    hc_glue::GraphHostCache hc;
    void set_serve_mode(bool serve) override {
        hc.serve_mode = serve;
        hc.init("MLA-MoE", wide_slots);
        if (lookup_draft_k_ && hc.active(wide_slots)) hc.hist.reserve(max_ctx);
    }
    bool supports_host_prefill() const override { return tp > 1 || hc.active(wide_slots); }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override {
        // The final one-row prefill chunk has the same shape as decode, but uses FP32.
        const int start = cur_pos;
        if (lookup_draft_k_ > 0 && tokens && n <= size_t(max_ctx - start)) lookup_hist_.reserve(size_t(start) + n);
        // A prefix hit advances cur_pos without forward_chunk. Record the whole committed span,
        // including a restored prefix or successful earlier chunks if a later chunk throws.
        struct PrefillGuard {
            MlaMoeGraph& g;
            int start;
            const int32_t* tokens;
            ~PrefillGuard() {
                g.in_prefill = false;
                const int committed = g.cur_pos - start;
                if (g.lookup_draft_k_ > 0 && committed > 0)
                    g.lookup_hist_.insert(g.lookup_hist_.end(), tokens, tokens + committed);
            }
        } guard{*this, start, tokens};
        in_prefill = true;
        return hc_glue::prefill(*this, tokens, n, max_chunk, chunk_limit);
    }
    void finish_request() override {
        prof_.report();
        if (hc.active(wide_slots)) {
            const size_t prot = hc.last_prompt_snapshot_len;
            double finish_keep_ms = 0.0;
            const double t0 = now_s();
            if (hc_glue::save_snapshot(*this, /*next_tok=*/-1, prot)) finish_keep_ms = (now_s() - t0) * 1e3;
            hc.report_finish(cur_pos, finish_keep_ms, prot);
        }
    }
    int hc_wide_slots() const { return wide_slots; }
    int hc_max_ctx() const { return max_ctx; }
    int hc_ranks() const { return 1; }
    sycl::queue& hc_queue(int r) { return devs[r].q; }
    HostCacheKey hc_key() const {
        auto key = hc_glue::make_key(q8_kv);
        // Modes occupy bits 0-1. Keep snapshots separate across prefill arithmetic choices.
        key.quality_mode = int(quality_mode_) | (lossless_prefill_xmx ? 0 : 4)
                           | (head_gemm_xmx ? 8 : 0) | (prefill_dpas ? 16 : 0);
        key.moe_top_k = active_moe_top_k();
        key.decode_wire_req = static_cast<int32_t>(decode_wire_);
        key.bf16_wire = decode_uses_bf16();
        return key;
    }
    template<class Fn>
    size_t hc_visit(int r, int pos, Fn&& fn) {
        size_t off = 0;
        auto emit = [&](void* ptr, size_t bytes) {
            fn(ptr, off, bytes, false);
            off += bytes;
        };
        for (const auto& l : ranks[r].layers) {
            if (q8_kv) {
                emit(l.kv_q8, size_t(pos) * kv_width);
                emit(l.kv_sc, size_t(pos) * scale_width * sizeof(sycl::half));
            } else {
                emit(l.kv_f16, size_t(pos) * kv_width * sizeof(sycl::half));
            }
        }
        return off;
    }
    void hc_before_restore(int) { cur_pos = 0; restore_blob = nullptr; }
    void hc_copy(int r, bool to_device, void* dev, uint8_t* host, size_t bytes, bool) {
        if (to_device && !restore_blob) restore_blob = host;  // first slice starts at byte zero
        hc_glue::copy_slice(devs[r].q, to_device, dev, host, bytes, false, nullptr, 0);
    }
    void hc_after_restore(int pos) {
        const uint8_t* blob = std::exchange(restore_blob, nullptr);
        for (int r = 1; r < tp; ++r) {
            auto& q = devs[r].q;
            with_host_cache_copy_batch(q, [&] {
                hc_visit(r, pos, [&](void* dev, size_t off, size_t bytes, bool) { q.memcpy(dev, blob + off, bytes); });
            });
        }
        cur_pos = pos;
    }
};

} // namespace b70

namespace b70::mla_load_detail {

inline const TensorInfo& tensor(const GGUFFile& gguf, const std::string& name,
                                std::initializer_list<int> shape) {
    const auto& t = gguf.require(name);
    if (t.n_dims != shape.size() || !std::equal(shape.begin(), shape.end(), t.ne,
            [](int dim, uint64_t actual) { return dim > 0 && uint64_t(dim) == actual; }))
        throw std::invalid_argument("MLA unexpected tensor shape: " + name);
    return t;
}


inline void widen_q5_block(const uint8_t* src, uint8_t* dst) {
    // Q5_0 and Q8_0 have the same FP16 scale and 32 signed integer coefficients.
    std::memcpy(dst, src, 2);
    for (int i = 0; i < 32; ++i) {
        const int lo = (src[6 + i % 16] >> (i < 16 ? 0 : 4)) & 15;
        const int hi = (src[2 + i / 8] >> (i % 8)) & 1;
        dst[2 + i] = static_cast<uint8_t>(lo + 16 * hi - 16);
    }
}

inline void dequant(const TensorInfo& t, const uint8_t* src, float* dst, int width) {
    if (t.type != GGML_Q5_0) {
        dequant_row(t.type, src, dst, width, iquant_detail::iq1s_grid);
        return;
    }
    uint8_t block[34];
    for (int i = 0; i < width; i += 32) {
        widen_q5_block(src + size_t(i / 32) * 22, block);
        dequant_row(GGML_Q8_0, block, dst + i, 32);
    }
}

inline DevWeight expert_shard(DeviceContext& d, const TensorInfo& t, int first, int count,
                              std::vector<uint8_t>& stage) {
    if (t.type != GGML_Q5_0)
        return d.upload_weight_expert_slice(t, first, count, stage, t.file_ptr);

    // The V2-Lite down banks include Q5_0. Give the routed kernel an exact Q8_0 encoding.
    DevWeight w;
    w.type = GGML_Q8_0;
    w.K = int(t.ne[0]);
    w.N = int(t.ne[1]);
    w.n_experts = count;
    w.row_bytes = ggml_row_bytes(w.type, w.K);
    w.expert_bytes = size_t(w.N) * w.row_bytes;
    w.nbytes = size_t(count) * w.expert_bytes;
    w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
    const size_t src_expert_bytes = size_t(w.N) * ggml_row_bytes(t.type, w.K);
    const uint8_t* src = t.host_ptr + size_t(first) * src_expert_bytes;
    const size_t blocks = w.nbytes / 34;
    if (stage.size() < 34) stage.resize(34);
    for (size_t offset = 0; offset < blocks;) {
        const size_t n = std::min(blocks - offset, stage.size() / 34);
        for (size_t b = 0; b < n; ++b) widen_q5_block(src + (offset + b) * 22, stage.data() + b * 34);
        d.q.memcpy(w.ptr + offset * 34, stage.data(), n * 34);
        d.q.wait_and_throw();
        if (t.file_ptr) t.file_ptr->release_pages(src + offset * 22, n * 22);
        offset += n;
    }
    return w;
}

inline DevWeight col_shard(DeviceContext& d, const TensorInfo& t, int r, int tp,
                           std::vector<uint8_t>& stage) {
    const int width = int(t.ne[0]) / tp, col0 = r * width;
    const int block = int(ggml_block_elems(t.type));
    if (width % block == 0)
        return d.upload_weight_col_slice(t, col0, width, stage, t.file_ptr);

    // A TP boundary can bisect a quantization block (e.g. a 704-column shared FFN shard).
    // Decode complete source rows before extracting their exact local coefficients.
    DevWeight w;
    w.type = GGML_F32;
    w.K = width;
    w.N = int(t.ne[1]);
    w.row_bytes = size_t(width) * sizeof(float);
    w.nbytes = w.expert_bytes = size_t(w.N) * w.row_bytes;
    w.ptr = d.alloc_dev<uint8_t>(w.nbytes);
    const size_t src_stride = ggml_row_bytes(t.type, t.ne[0]);
    const int batch = std::min(w.N, std::max(1, int((1u << 20) / w.row_bytes)));
    std::vector<float> row(t.ne[0]), chunk(size_t(batch) * width);
    for (int i = 0; i < w.N; i += batch) {
        const int n = std::min(batch, w.N - i);
        for (int j = 0; j < n; ++j) {
            dequant(t, t.host_ptr + size_t(i + j) * src_stride, row.data(), int(t.ne[0]));
            std::copy_n(row.data() + col0, width, chunk.data() + size_t(j) * width);
        }
        d.q.memcpy(w.ptr + size_t(i) * w.row_bytes, chunk.data(), size_t(n) * w.row_bytes);
        d.q.wait_and_throw();
        if (t.file_ptr) t.file_ptr->release_pages(t.host_ptr + size_t(i) * src_stride, size_t(n) * src_stride);
    }
    return w;
}

inline const uint8_t* load_head_bank(DeviceContext& d, const TensorInfo& t, int h0, int heads,
                                     bool& raw_q8, std::vector<uint8_t>& stage) {
    const int K = int(t.ne[0]), N = int(t.ne[1]);
    raw_q8 = t.type == GGML_Q8_0 && K % 32 == 0;
    if (raw_q8) return d.upload_weight_expert_slice(t, h0, heads, stage, t.file_ptr).ptr;
    const size_t stride = ggml_row_bytes(t.type, K);
    const size_t count = size_t(K) * N;
    auto* dst = d.alloc_dev<float>(size_t(heads) * count);
    std::vector<float> head(count);
    for (int h = 0; h < heads; ++h) {
        const auto* src = t.host_ptr + size_t(h0 + h) * N * stride;
        for (int row = 0; row < N; ++row)
            dequant(t, src + size_t(row) * stride, head.data() + size_t(row) * K, K);
        d.q.memcpy(dst + size_t(h) * count, head.data(), count * sizeof(float));
        d.q.wait_and_throw();
        if (t.file_ptr) t.file_ptr->release_pages(src, size_t(N) * stride);
    }
    return reinterpret_cast<const uint8_t*>(dst);
}

inline void load_legacy_heads(DeviceContext& d, const TensorInfo& t, int h0, int heads,
                              int latent, int nope, int value, const uint8_t*& wk_b, const uint8_t*& wv_b) {
    const size_t nk = size_t(latent) * nope, nv = size_t(latent) * value;
    const size_t stride = ggml_row_bytes(t.type, latent);
    auto* keys = d.alloc_dev<float>(size_t(heads) * nk);
    auto* vals = d.alloc_dev<float>(size_t(heads) * nv);
    std::vector<float> row(latent), key(nk), val(nv);
    for (int h = 0; h < heads; ++h) {
        const auto* src = t.host_ptr + size_t(h0 + h) * (nope + value) * stride;
        for (int k = 0; k < nope; ++k) {
            dequant(t, src + size_t(k) * stride, row.data(), latent);
            for (int j = 0; j < latent; ++j) key[size_t(j) * nope + k] = row[j];
        }
        for (int v = 0; v < value; ++v)
            dequant(t, src + size_t(nope + v) * stride, val.data() + size_t(v) * latent, latent);
        d.q.memcpy(keys + size_t(h) * nk, key.data(), nk * sizeof(float));
        d.q.memcpy(vals + size_t(h) * nv, val.data(), nv * sizeof(float));
        d.q.wait_and_throw();
        if (t.file_ptr) t.file_ptr->release_pages(src, size_t(nope + value) * stride);
    }
    wk_b = reinterpret_cast<const uint8_t*>(keys);
    wv_b = reinterpret_cast<const uint8_t*>(vals);
}

} // namespace b70::mla_load_detail

namespace b70 {

inline void MlaMoeGraph::load_io(DeviceContext& d, const GGUFFile& gguf, Rank& rank, int r, int tp,
                                 std::vector<uint8_t>& stage) {
    const auto& c = gguf.cfg;
    const int e = c.n_embd, v = c.vocab_size;
    const auto& emb = mla_load_detail::tensor(gguf, "token_embd.weight", {e, v});
    require_embed_lookup_supported(emb.name, emb.type);
    rank.tok_embd = d.upload_weight(emb, stage, emb.file_ptr);
    rank.output_norm = d.upload_f32(mla_load_detail::tensor(gguf, "output_norm.weight", {e}));
    const auto& head = gguf.find("output.weight") ? mla_load_detail::tensor(gguf, "output.weight", {e, v}) : emb;
    const int v0 = int(int64_t(v) * r / tp), v1 = int(int64_t(v) * (r + 1) / tp);
    if (&head == &emb && tp == 1) rank.lm_head = rank.tok_embd;
    else rank.lm_head = d.upload_weight_row_slice(head, v0, v1 - v0, stage, head.file_ptr);
}

inline void MlaMoeGraph::load_layer(DeviceContext& d, const GGUFFile& gguf, Layer& l, int il, int r, int tp,
                                    std::vector<uint8_t>& stage) {
    const auto& c = gguf.cfg;
    const int e = c.n_embd, h = c.n_heads, local = h / tp, h0 = local * r;
    const int qk = c.key_length_mla, rope = c.rope_dim, nope = qk - rope;
    const int latent = c.kv_lora_rank, value = c.value_length_mla;
    const std::string prefix = "blk." + std::to_string(il) + ".";
    auto get = [&](const std::string& name, std::initializer_list<int> dims) -> const TensorInfo& {
        return mla_load_detail::tensor(gguf, prefix + name, dims);
    };
    auto whole = [&](const TensorInfo& t) { return d.upload_weight(t, stage, t.file_ptr); };
    auto rows = [&](const TensorInfo& t) {
        const int count = int(t.ne[1]) / tp;
        return d.upload_weight_row_slice(t, r * count, count, stage, t.file_ptr);
    };
    l.attn_norm = d.upload_f32(get("attn_norm.weight", {e}));
    l.ffn_norm = d.upload_f32(get("ffn_norm.weight", {e}));
    if (c.q_lora_rank > 0) {
        l.wqa = whole(get("attn_q_a.weight", {e, c.q_lora_rank}));
        l.qa_norm = d.upload_f32(get("attn_q_a_norm.weight", {c.q_lora_rank}));
        l.wq = rows(get("attn_q_b.weight", {c.q_lora_rank, h * qk}));
    } else {
        l.wq = rows(get("attn_q.weight", {e, h * qk}));
    }
    l.wkv = whole(get("attn_kv_a_mqa.weight", {e, latent + rope}));
    l.kv_norm = d.upload_f32(get("attn_kv_a_norm.weight", {latent}));
    if (gguf.find(prefix + "attn_k_b.weight") || gguf.find(prefix + "attn_v_b.weight")) {
        l.wk_b = mla_load_detail::load_head_bank(d, get("attn_k_b.weight", {nope, latent, h}), h0, local,
                                                 l.wk_b_q8, stage);
        l.wv_b = mla_load_detail::load_head_bank(d, get("attn_v_b.weight", {latent, value, h}), h0, local,
                                                 l.wv_b_q8, stage);
    } else {
        const auto& kvb = get("attn_kv_b.weight", {latent, h * (nope + value)});
        mla_load_detail::load_legacy_heads(d, kvb, h0, local, latent, nope, value, l.wk_b, l.wv_b);
        l.wk_b_q8 = l.wv_b_q8 = false;
    }
    l.wo = mla_load_detail::col_shard(d, get("attn_output.weight", {h * value, e}), r, tp, stage);

    const bool sparse = il >= c.leading_dense_block_count;
    if (sparse) {
        const int ne = c.expert_count, ff = c.expert_ff_len;
        auto experts = [&](const TensorInfo& t) {
            return mla_load_detail::expert_shard(d, t, r * (ne / tp), ne / tp, stage);
        };
        l.router = whole(get("ffn_gate_inp.weight", {e, ne}));
        if (gguf.find(prefix + "ffn_exp_probs_b.bias"))
            l.bias = d.upload_f32(get("ffn_exp_probs_b.bias", {ne}));
        else if (gguf.find(prefix + "exp_probs_b.bias"))
            l.bias = d.upload_f32(get("exp_probs_b.bias", {ne}));
        l.fused_gu = gguf.find(prefix + "ffn_gate_up_exps.weight") != nullptr;
        if (l.fused_gu) {
            l.gate_exps = experts(get("ffn_gate_up_exps.weight", {e, 2 * ff, ne}));
        } else {
            const auto& gate = get("ffn_gate_exps.weight", {e, ff, ne});
            const auto& up = get("ffn_up_exps.weight", {e, ff, ne});
            if (gate.type != up.type)
                throw std::invalid_argument("MLA routed gate and up types differ: " + prefix);
            l.gate_exps = experts(gate);
            l.up_exps = experts(up);
        }
        l.down_exps = experts(get("ffn_down_exps.weight", {ff, e, ne}));
    }
    if (!sparse || c.expert_shared_count > 0) {
        const int ff = sparse ? c.expert_shared_ff_len : c.n_ff;
        const std::string suffix = sparse ? "_shexp.weight" : ".weight";
        l.wgate = rows(get("ffn_gate" + suffix, {e, ff}));
        l.wup = rows(get("ffn_up" + suffix, {e, ff}));
        l.wdown = mla_load_detail::col_shard(d, get("ffn_down" + suffix, {ff, e}), r, tp, stage);
    }
}

} // namespace b70
