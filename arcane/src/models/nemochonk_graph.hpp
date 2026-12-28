#pragma once
// nemochonk_graph.hpp — NemoChonk-Nano-95B-A7B-Preview on one card (Wave-NC1).
//
// 40 blocks on three hyper-connection streams. The mixer is a GDP layer (r = 3, 24 heads of 128 x 64 recurrent state) or,
// every 4th-5th block, NoPE multi-query attention whose keys DSA narrows to the best 2048 once the sequence is longer. The
// feed-forward part is absent, dense, or a latent MoE (512 experts, 10 used) whose shortcut input is read from the streams
// BEFORE the mixer writes them.
//
// Memory: every F32 / Q8_0 tensor (5.07 GiB) is on the card. The MXFP4 expert banks (44.6 GiB) stay in this graph's own
// file mapping; each MoE step copies the experts it needs through two halves of ordinary page-aligned host memory into a
// fixed device staging buffer. No pinned or USM host memory (include/README.md).
//
// Lossless runs every projection in VerifyScope, so a row's arithmetic does not depend on the chunk it arrives in.
// No prefix cache yet: supports_host_prefill() stays false, so no recurrent state is ever restored half-way.

#include "model_sampling.hpp"
#include "device.hpp"
#include "xe2_gemv.hpp"
#include "nemochonk_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace b70 {

class NemoChonkGraph final : public ModelGraph {
public:
    static constexpr int kMaxChunk = 64;
    static constexpr int kMaxCtx = 2097152;

    NemoChonkGraph(const GGUFFile& gguf, int card, int ctx_limit) : cfg(gguf.cfg) {
        validate_metadata(gguf);
        load(gguf, /*upload=*/false);   // names, shapes and types of every tensor, before a device is opened
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (max_ctx <= 0 || max_ctx > kMaxCtx)
            throw std::invalid_argument("NemoChonk: context length must be 1.." + std::to_string(kMaxCtx) + " (got " +
                                        std::to_string(max_ctx) + ")");

        const auto gpus = enumerate_intel_gpus();
        if (card < 0 || card >= static_cast<int>(gpus.size()))
            throw std::runtime_error("Invalid NemoChonk GPU card index " + std::to_string(card));
        dev = std::make_unique<DeviceContext>(gpus[card], card);
        dev->allocs.reserve(gguf.tensors.size() + 64);
        load(gguf, /*upload=*/true);
        alloc_state();
        alloc_scratch();
        reset();
        std::fprintf(stderr,
                     "[nemochonk] card %d: %.2f GiB on the card, %.2f GiB of MXFP4 experts in host RAM, staging 2 x %d "
                     "experts (%.0f MiB), kv=f16\n",
                     card, double(dev->total_vram_bytes) / double(1u << 30), double(host_expert_bytes) / double(1u << 30),
                     half_slots, 2.0 * half_slots * double(nemochonk::kExpertBytes) / double(1u << 20));
    }

    ~NemoChonkGraph() override {
        if (!dev) return;
        try { dev->q.wait(); } catch (...) {}
        release_sampler_scratch();
    }

    bool supports_sampling() const override { return true; }
    bool supports_json_schema() const override { return true; }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override { return dev->total_vram_bytes; }
    int max_prefill_chunk() const override { return kMaxChunk; }
    bool set_quality_mode(int mode, int, float) override {
        if (mode != 0 && mode != 1) return false;
        lossless = mode == 0;
        return true;
    }

    void reset() override {
        broken = true;   // until the state is known to be zero
        if (state_elems > 0) dev->q.memset(d_state, 0, state_elems * sizeof(float));
        if (conv_elems > 0) dev->q.memset(d_conv_state, 0, conv_elems * sizeof(float));
        dev->q.wait_and_throw();
        cur_pos = 0;
        broken = false;
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (!tokens || M < 1 || M > kMaxChunk) throw std::invalid_argument("NemoChonk: chunk must hold 1..64 tokens");
        if (M > max_ctx - cur_pos)
            throw std::runtime_error("NemoChonk: context limit " + std::to_string(max_ctx) + " exceeded");
        for (int m = 0; m < M; ++m)
            if (tokens[m] < 0 || tokens[m] >= cfg.vocab_size) throw std::invalid_argument("NemoChonk: token id out of range");
        if (json_engine_ && json_engine_->stopped()) return -1;
        // The recurrent state advances block by block, so a step that failed half-way cannot be repeated.
        if (broken) throw std::runtime_error("NemoChonk: the last step failed; reset the sequence first");
        broken = true;
        VerifyScope scope(lossless);
        sycl::queue& q = dev->q;

        q.memcpy(d_tokens, tokens, sizeof(int32_t) * size_t(M)).wait_and_throw();   // the caller may reuse its buffer
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, d_tokens, d_cur, M, nemochonk::kEmbd, 1.0f);
        nemochonk::launch_hc_init(q, d_cur, d_streams, M, nemochonk::kEmbd);
        for (const Layer& L : layers) run_block(L, M);

        int32_t next = -1;
        if (compute_logits) {
            const float* last = d_streams + size_t(M - 1) * nemochonk::kStreams * nemochonk::kEmbd;
            nemochonk::launch_hc_read_norm(q, last, hc_head_read, output_norm, d_cur, 1, nemochonk::kEmbd,
                                           nemochonk::kRmsEps);
            gemm(output, d_cur, d_logits, 1);
            if (logits_selection_active()) {
                next = sample_last_row_1rank(q, d_logits, cfg.vocab_size, cur_pos + M);
            } else {
                launch_argmax(q, d_logits, cfg.vocab_size, d_argmax);
                q.memcpy(&next, d_argmax, sizeof(next)).wait_and_throw();
            }
        }
        q.wait_and_throw();
        cur_pos += M;
        broken = false;
        return next;
    }

private:
    struct HyperConn { float *read = nullptr, *mix = nullptr, *write = nullptr; };
    struct Layer {
        bool recurrent = false, moe = false, dense = false;
        HyperConn attn, ffn;
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        DevWeight q, k, v, out;
        // GDP
        DevWeight gate, alpha, beta;
        float *conv = nullptr, *dt_b = nullptr, *a = nullptr, *ssm_norm = nullptr;
        float *state = nullptr, *conv_state = nullptr;
        // MQA + DSA
        DevWeight ix_k, ix_q, ix_proj;
        float *ix_k_norm = nullptr, *ix_k_norm_b = nullptr, *ix_q_norm = nullptr, *ix_q_norm_b = nullptr;
        uint16_t *kv_k = nullptr, *kv_v = nullptr, *kv_ix = nullptr;
        // Dense FFN, or the shared expert of a MoE block
        DevWeight up, down;
        // Latent MoE
        float *moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr, *exp_bias = nullptr;
        DevWeight router, latent_down, latent_up;
        const uint8_t *up_exps = nullptr, *down_exps = nullptr;   // [512] slices in the graph's own mapping
        const MappedFile *up_file = nullptr, *down_file = nullptr;
    };

    ModelConfig cfg;
    std::vector<std::unique_ptr<MappedFile>> expert_files;   // the caller's GGUFFile dies after load
    size_t host_expert_bytes = 0;
    std::vector<Layer> layers;
    DevWeight tok_embd, output;
    float *hc_head_read = nullptr, *output_norm = nullptr;
    int max_ctx = 0, cur_pos = 0;
    bool lossless = true, broken = false;

    // Declared before the host staging buffers: the destructor waits for the queue before either goes.
    std::unique_ptr<DeviceContext> dev;
    // Ordinary pageable host memory on page boundaries. A copy from or into it is finished only once its event is.
    static constexpr std::align_val_t kHostAlign{4096};
    struct HostFree {
        void operator()(void* p) const noexcept { ::operator delete(p, kHostAlign); }
    };
    template <class T> using HostPages = std::unique_ptr<T[], HostFree>;
    template <class T> static HostPages<T> alloc_host(size_t n) {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
        const size_t page = static_cast<size_t>(kHostAlign), bytes = (n * sizeof(T) + page - 1) / page * page;
        return HostPages<T>(static_cast<T*>(::operator new(bytes, kHostAlign)));
    }

    size_t state_elems = 0, conv_elems = 0;
    float *d_state = nullptr, *d_conv_state = nullptr;
    int32_t *d_tokens = nullptr, *d_argmax = nullptr, *d_ids = nullptr, *d_topk = nullptr;
    float *d_streams = nullptr, *d_cur = nullptr, *d_out = nullptr, *d_shortcut = nullptr, *d_logits = nullptr;
    float *d_raw = nullptr, *d_mixed = nullptr, *d_part = nullptr, *d_beta = nullptr, *d_alpha = nullptr;
    float *d_inner = nullptr, *d_gate = nullptr;
    float *d_ix = nullptr, *d_ix_w = nullptr, *d_scores = nullptr;
    float *d_ff = nullptr, *d_router = nullptr, *d_wts = nullptr, *d_latent = nullptr, *d_h = nullptr, *d_y = nullptr;
    nemochonk::ExpertJob* d_jobs = nullptr;
    uint8_t* d_stage = nullptr;
    int half_slots = 0, score_rows = 1;
    HostPages<uint8_t> h_stage;
    HostPages<int32_t> h_ids;
    HostPages<nemochonk::ExpertJob> h_jobs;

    // ---- Load ------------------------------------------------------------------------------------------------------

    void validate_metadata(const GGUFFile& g) const {
        using namespace nemochonk;
        if (cfg.arch != "nemochonk") throw std::invalid_argument("NemoChonkGraph requires the nemochonk architecture");
        if (cfg.vocab_size <= 0) throw std::runtime_error("NemoChonk: the GGUF has no vocabulary size");
        auto want = [&](const char* key, int64_t expected) {
            const auto it = g.meta_i.find("nemochonk." + std::string(key));
            if (it == g.meta_i.end() || it->second != expected)
                throw std::runtime_error("NemoChonk: nemochonk." + std::string(key) + " must be " + std::to_string(expected) +
                                         " (got " + (it == g.meta_i.end() ? "none" : std::to_string(it->second)) + ")");
        };
        auto want_f = [&](const char* key, float expected) {
            const auto it = g.meta_f.find("nemochonk." + std::string(key));
            if (it == g.meta_f.end() || static_cast<float>(it->second) != expected)
                throw std::runtime_error("NemoChonk: unexpected nemochonk." + std::string(key));
        };
        if (cfg.nextn_predict_layers != 0)
            throw std::runtime_error("NemoChonk: this is an MTP file, not the 40-block target model");
        want("block_count", 40);
        want("embedding_length", kEmbd);
        want("attention.head_count", kHeads);
        want("attention.key_length", kHeadDim);
        want("attention.value_length", kHeadDim);
        want("hyper_connection.count", kStreams);
        want("expert_count", kExperts);
        want("expert_used_count", kExpertsUsed);
        want("expert_shared_count", 1);
        want("expert_weights_norm", 1);
        want("expert_gating_func", 2);
        want("moe_latent_size", kLatent);
        want("attention.indexer.head_count", kDsaHeads);
        want("attention.indexer.key_length", kDsaDim);
        want("attention.indexer.top_k", kDsaTopK);
        want("ssm.conv_kernel", kConvKernel);
        want("ssm.group_count", kGdpHeads);
        want("ssm.state_size", kGdpKey);
        want("ssm.inner_size", kGdpInner);
        want_f("expert_weights_scale", kRoutedScale);
        want_f("attention.layer_norm_rms_epsilon", kRmsEps);
        want_f("attention.layer_norm_epsilon", kLnEps);
        const auto space = g.meta_s.find("nemochonk.router_bias_space");
        if (space == g.meta_s.end() || space->second != "score")
            throw std::runtime_error("NemoChonk: router_bias_space must be 'score'");
        if (cfg.n_ff != 12288 || cfg.expert_ff_len != kExpertFF)
            throw std::runtime_error("NemoChonk: unexpected feed-forward sizes");
        const auto split = g.meta_i.find("split.tensors.count");
        if (split != g.meta_i.end() && split->second != static_cast<int64_t>(g.tensors.size()))
            throw std::runtime_error("NemoChonk: found " + std::to_string(g.tensors.size()) + " of " +
                                     std::to_string(split->second) + " tensors; a GGUF shard is missing");
    }

    static int64_t per_block(const GGUFFile& g, const char* key, int il) {
        const auto it = g.meta_ia.find("nemochonk." + std::string(key));
        if (it == g.meta_ia.end() || it->second.size() != 40)
            throw std::runtime_error("NemoChonk: nemochonk." + std::string(key) + " must list 40 blocks");
        return it->second[static_cast<size_t>(il)];
    }

    // Walks every tensor of the model. upload = false only checks; upload = true also places it.
    void load(const GGUFFile& g, bool upload) {
        using namespace nemochonk;
        size_t seen = 0;
        std::vector<uint8_t> stage(upload ? size_t(16) << 20 : 0);
        auto check = [&](const std::string& name, uint64_t n0, uint64_t n1, uint64_t n2, bool type_ok_f32,
                         bool type_ok_q8, bool type_ok_mx) -> const TensorInfo& {
            const TensorInfo& t = g.require(name);
            const bool type_ok = (type_ok_f32 && t.type == GGML_F32) || (type_ok_q8 && t.type == GGML_Q8_0) ||
                                 (type_ok_mx && t.type == GGML_MXFP4);
            if (!type_ok || !t.host_ptr || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != 1 ||
                t.nbytes != ggml_row_bytes(t.type, n0) * n1 * n2)
                throw std::runtime_error("NemoChonk: tensor " + name + " has type " + ggml_type_name(t.type) + " and shape [" +
                                         std::to_string(t.ne[0]) + "," + std::to_string(t.ne[1]) + "," +
                                         std::to_string(t.ne[2]) + "], expected [" + std::to_string(n0) + "," +
                                         std::to_string(n1) + "," + std::to_string(n2) + "]");
            ++seen;
            return t;
        };
        auto matrix = [&](DevWeight& w, const std::string& name, int K, int N) {
            const TensorInfo& t = check(name, uint64_t(K), uint64_t(N), 1, true, true, false);
            if (upload) w = dev->upload_weight(t, stage, t.file_ptr);
        };
        auto floats = [&](float*& p, const std::string& name, int n0, int n1 = 1) {
            const TensorInfo& t = check(name, uint64_t(n0), uint64_t(n1), 1, true, false, false);
            if (upload) p = dev->upload_f32(t);
        };
        auto bank = [&](const uint8_t*& p, const MappedFile*& file, const std::string& name, int K, int N) {
            const TensorInfo& t = check(name, uint64_t(K), uint64_t(N), uint64_t(kExperts), false, false, true);
            if (upload) p = own_mapping(t, file);
        };

        matrix(tok_embd, "token_embd.weight", kEmbd, cfg.vocab_size);
        matrix(output, "output.weight", kEmbd, cfg.vocab_size);
        require_embed_lookup_supported("token_embd.weight", g.require("token_embd.weight").type);
        floats(output_norm, "output_norm.weight", kEmbd);
        floats(hc_head_read, "hc_head_read.weight", kStreams);
        layers.resize(40);
        for (int il = 0; il < 40; ++il) {
            Layer& L = layers[static_cast<size_t>(il)];
            const std::string p = "blk." + std::to_string(il) + ".";
            const int64_t kv = per_block(g, "attention.head_count_kv", il);
            const int64_t ff = per_block(g, "feed_forward_length", il);
            const int64_t ex = per_block(g, "expert_feed_forward_length", il);
            if ((kv != 0 && kv != 1) || (ff != 0 && ff != cfg.n_ff) || (ex != 0 && ex != kExpertFF) || (ff && ex))
                throw std::runtime_error("NemoChonk: unsupported layout of block " + std::to_string(il));
            L.recurrent = kv == 0;
            L.moe = ex > 0;
            L.dense = ff > 0;
            auto hyper = [&](HyperConn& h, const std::string& part) {
                floats(h.read, p + "hc_" + part + "_read.weight", kStreams);
                floats(h.mix, p + "hc_" + part + "_mix.weight", kStreams, kStreams);
                floats(h.write, p + "hc_" + part + "_write.weight", kStreams);
            };
            hyper(L.attn, "attn");
            floats(L.attn_norm, p + "attn_norm.weight", kEmbd);
            if (L.recurrent) {
                matrix(L.q, p + "attn_q.weight", kEmbd, kGdpQ);
                matrix(L.k, p + "attn_k.weight", kEmbd, kGdpK);
                matrix(L.v, p + "attn_v.weight", kEmbd, kGdpV);
                matrix(L.gate, p + "attn_gate.weight", kEmbd, kGdpInner);
                matrix(L.out, p + "attn_output.weight", kGdpInner, kEmbd);
                matrix(L.alpha, p + "ssm_alpha.weight", kEmbd, kGdpHeads);
                matrix(L.beta, p + "ssm_beta.weight", kEmbd, kGdpHeads * kGdpSteps);
                floats(L.conv, p + "ssm_conv1d.weight", kConvKernel, kGdpChannels);
                floats(L.dt_b, p + "ssm_dt.bias", kGdpHeads);
                floats(L.a, p + "ssm_a.weight", kGdpHeads);
                floats(L.ssm_norm, p + "ssm_norm.weight", kGdpInner);
            } else {
                matrix(L.q, p + "attn_q.weight", kEmbd, kHeads * kHeadDim);
                matrix(L.k, p + "attn_k.weight", kEmbd, kHeadDim);
                matrix(L.v, p + "attn_v.weight", kEmbd, kHeadDim);
                matrix(L.out, p + "attn_output.weight", kHeads * kHeadDim, kEmbd);
                matrix(L.ix_k, p + "indexer.attn_k.weight", kEmbd, kDsaDim);
                matrix(L.ix_q, p + "indexer.attn_q_b.weight", kEmbd, kDsaHeads * kDsaDim);
                matrix(L.ix_proj, p + "indexer.proj.weight", kEmbd, kDsaHeads);
                floats(L.ix_k_norm, p + "indexer.k_norm.weight", kDsaDim);
                floats(L.ix_k_norm_b, p + "indexer.k_norm.bias", kDsaDim);
                floats(L.ix_q_norm, p + "indexer.q_norm.weight", kEmbd);
                floats(L.ix_q_norm_b, p + "indexer.q_norm.bias", kEmbd);
            }
            if (!L.moe && !L.dense) continue;
            hyper(L.ffn, "ffn");
            floats(L.ffn_norm, p + "ffn_norm.weight", kEmbd);
            if (L.dense) {
                matrix(L.up, p + "ffn_up.weight", kEmbd, cfg.n_ff);
                matrix(L.down, p + "ffn_down.weight", cfg.n_ff, kEmbd);
                continue;
            }
            floats(L.moe_read, p + "hc_moe_read.weight", kStreams);
            floats(L.pre_exp_norm, p + "ffn_pre_exp_norm.weight", kEmbd);
            floats(L.routed_norm, p + "ffn_routed_norm.weight", kLatent);
            floats(L.exp_bias, p + "exp_probs_b.bias", kExperts);
            matrix(L.router, p + "ffn_gate_inp.weight", kEmbd, kExperts);
            matrix(L.latent_down, p + "ffn_latent_down.weight", kEmbd, kLatent);
            matrix(L.latent_up, p + "ffn_latent_up.weight", kLatent, kEmbd);
            matrix(L.up, p + "ffn_up_shexp.weight", kEmbd, kExpertFF);
            matrix(L.down, p + "ffn_down_shexp.weight", kExpertFF, kEmbd);
            bank(L.up_exps, L.up_file, p + "ffn_up_exps.weight", kLatent, kExpertFF);
            bank(L.down_exps, L.down_file, p + "ffn_down_exps.weight", kExpertFF, kLatent);
        }
        if (seen != g.tensors.size())
            throw std::runtime_error("NemoChonk: the GGUF has " + std::to_string(g.tensors.size() - seen) +
                                     " tensors this graph does not use");
    }

    // The same bytes in a mapping this graph owns.
    const uint8_t* own_mapping(const TensorInfo& t, const MappedFile*& file) {
        if (!t.file_ptr) throw std::runtime_error("NemoChonk: expert tensor without a file: " + t.name);
        file = nullptr;
        for (const auto& f : expert_files)
            if (f->path == t.file_ptr->path) file = f.get();
        if (!file) {
            expert_files.push_back(std::make_unique<MappedFile>(t.file_ptr->path, /*random_access=*/true));
            file = expert_files.back().get();
            if (file->size != t.file_ptr->size) throw std::runtime_error("NemoChonk: GGUF changed during load: " + file->path);
        }
        host_expert_bytes += t.nbytes;
        return file->data + (t.host_ptr - t.file_ptr->data);
    }

    void alloc_state() {
        using namespace nemochonk;
        size_t n_rec = 0;
        for (const Layer& L : layers) n_rec += L.recurrent ? 1 : 0;
        state_elems = n_rec * kGdpStateElems;
        const size_t conv_layer = size_t(kConvKernel - 1) * kGdpChannels;
        conv_elems = n_rec * conv_layer;
        d_state = dev->alloc_dev<float>(state_elems);
        d_conv_state = dev->alloc_dev<float>(conv_elems);
        size_t r = 0;
        for (Layer& L : layers) {
            if (L.recurrent) {
                L.state = d_state + r * kGdpStateElems;
                L.conv_state = d_conv_state + r * conv_layer;
                ++r;
            } else {
                L.kv_k = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
                L.kv_v = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
                L.kv_ix = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kDsaDim);
            }
        }
    }

    void alloc_scratch() {
        using namespace nemochonk;
        const size_t M = kMaxChunk, E = kEmbd;
        auto f = [&](size_t n) { return dev->alloc_dev<float>(n); };
        d_tokens = dev->alloc_dev<int32_t>(M);
        d_argmax = dev->alloc_dev<int32_t>(1);
        d_streams = f(M * kStreams * E);
        d_cur = f(M * E);
        d_out = f(M * E);
        d_shortcut = f(M * E);
        d_logits = f(size_t(cfg.vocab_size));
        d_raw = f(M * kGdpChannels);
        d_mixed = f(M * kGdpChannels);
        d_part = f(M * kGdpK);
        d_beta = f(M * kGdpHeads * kGdpSteps);
        d_alpha = f(M * kGdpHeads);
        d_inner = f(M * kHeads * kHeadDim);   // GDP output (1536) or attention output (4096)
        d_gate = f(M * kGdpInner);
        d_ix = f(M * kDsaHeads * kDsaDim);
        d_ix_w = f(M * kDsaHeads);
        d_topk = dev->alloc_dev<int32_t>(M * kDsaTopK);
        if (max_ctx > kDsaTopK) {   // 64 MiB of scores, at least one row
            score_rows = static_cast<int>(std::clamp<size_t>((size_t(16) << 20) / size_t(max_ctx), 1, M));
            d_scores = f(size_t(score_rows) * size_t(max_ctx));
        }
        d_ff = f(M * size_t(std::max(cfg.n_ff, kExpertFF)));
        d_router = f(M * kExperts);
        d_ids = dev->alloc_dev<int32_t>(M * kExpertsUsed);
        d_wts = f(M * kExpertsUsed);
        d_latent = f(M * kLatent);
        d_jobs = dev->alloc_dev<ExpertJob>(M * kExpertsUsed);
        d_h = f(M * kExpertsUsed * kExpertFF);
        d_y = f(M * kExpertsUsed * kLatent);
        const size_t stage_mb = static_cast<size_t>(std::clamp(env_int("B70_NEMOCHONK_STAGE_MB", 192), 8, 4096));
        half_slots = static_cast<int>(std::clamp<size_t>((stage_mb << 20) / kExpertBytes / 2, 1, kExperts));
        d_stage = dev->alloc_dev<uint8_t>(2 * size_t(half_slots) * kExpertBytes);
        h_stage = alloc_host<uint8_t>(2 * size_t(half_slots) * kExpertBytes);
        h_ids = alloc_host<int32_t>(M * kExpertsUsed);
        h_jobs = alloc_host<ExpertJob>(M * kExpertsUsed);
    }

    // ---- Forward ---------------------------------------------------------------------------------------------------

    void gemm(const DevWeight& w, const float* x, float* y, int M) {
        launch_gemm(dev->q, w.type, w.ptr, x, y, w.N, w.K, M);
    }
    void read(const float* w, const float* norm, float* out, int M) {
        nemochonk::launch_hc_read_norm(dev->q, d_streams, w, norm, out, M, nemochonk::kEmbd, nemochonk::kRmsEps);
    }
    void write(const HyperConn& h, const float* u, int M) {
        nemochonk::launch_hc_write(dev->q, d_streams, h.mix, h.write, u, M, nemochonk::kEmbd);
    }

    void run_block(const Layer& L, int M) {
        read(L.attn.read, L.attn_norm, d_cur, M);
        if (L.moe) read(L.moe_read, L.pre_exp_norm, d_shortcut, M);   // before the mixer writes the streams
        if (L.recurrent) gdp(L, M);
        else             attention(L, M);
        write(L.attn, d_out, M);
        if (!L.moe && !L.dense) return;
        read(L.ffn.read, L.ffn_norm, d_cur, M);
        if (L.moe) latent_moe(L, M);
        else       dense_ffn(L, d_cur, d_out, M);
        write(L.ffn, d_out, M);
    }

    void dense_ffn(const Layer& L, const float* x, float* y, int M) {
        gemm(L.up, x, d_ff, M);
        nemochonk::launch_relu2(dev->q, d_ff, size_t(M) * size_t(L.up.N));
        gemm(L.down, d_ff, y, M);
    }

    // Rows of a [M][n] projection into columns [col, col + n) of the [M][16896] conv input.
    void project_into(const DevWeight& w, int col, int M) {
        gemm(w, d_cur, d_part, M);
        nemochonk::launch_place_columns(dev->q, d_part, d_raw + col, M, w.N, nemochonk::kGdpChannels);
    }

    void gdp(const Layer& L, int M) {
        using namespace nemochonk;
        project_into(L.q, 0, M);
        project_into(L.k, kGdpQ, M);
        project_into(L.v, kGdpQ + kGdpK, M);
        gemm(L.beta, d_cur, d_beta, M);
        gemm(L.alpha, d_cur, d_alpha, M);
        gemm(L.gate, d_cur, d_gate, M);
        launch_gdp_prepare(dev->q, d_raw, L.conv_state, L.conv, d_mixed, M);
        launch_gdp_recurrence(dev->q, d_mixed, d_beta, d_alpha, L.dt_b, L.a, L.state, d_inner, M);
        launch_gdp_gate_norm(dev->q, d_inner, d_gate, L.ssm_norm, M);
        gemm(L.out, d_inner, d_out, M);
    }

    void attention(const Layer& L, int M) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        gemm(L.k, d_cur, d_part, M);
        launch_append_f16(q, d_part, L.kv_k, cur_pos, M, kHeadDim);
        gemm(L.v, d_cur, d_part, M);
        launch_append_f16(q, d_part, L.kv_v, cur_pos, M, kHeadDim);
        // The indexer key is cached from position 0: selection needs all of them once the sequence is long.
        gemm(L.ix_k, d_cur, d_part, M);
        launch_layer_norm(q, d_part, L.ix_k_norm, L.ix_k_norm_b, d_ix, M, kDsaDim, kLnEps);
        launch_append_f16(q, d_ix, L.kv_ix, cur_pos, M, kDsaDim);
        if (cur_pos + M > kDsaTopK) {
            launch_layer_norm(q, d_cur, L.ix_q_norm, L.ix_q_norm_b, d_part, M, kEmbd, kLnEps);
            gemm(L.ix_q, d_part, d_ix, M);
            if (L.ix_proj.type == GGML_F32)   // the shared FP32 GEMV flushes subnormals
                launch_indexer_proj(q, reinterpret_cast<const float*>(L.ix_proj.ptr), d_cur, d_ix_w, M);
            else
                gemm(L.ix_proj, d_cur, d_ix_w, M);
            for (int r = 0; r < M; r += score_rows)
                launch_dsa_select(q, d_ix + size_t(r) * kDsaHeads * kDsaDim, d_ix_w + size_t(r) * kDsaHeads, L.kv_ix,
                                  d_scores, d_topk + size_t(r) * kDsaTopK, size_t(max_ctx), cur_pos + r,
                                  std::min(score_rows, M - r));
        }
        gemm(L.q, d_cur, d_raw, M);
        launch_mqa(q, d_raw, L.kv_k, L.kv_v, d_topk, d_inner, cur_pos, M);
        gemm(L.out, d_inner, d_out, M);
    }

    void latent_moe(const Layer& L, int M) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        const int n_jobs = M * kExpertsUsed;
        gemm(L.router, d_shortcut, d_router, M);
        launch_route(q, d_router, L.exp_bias, d_ids, d_wts, M);
        sycl::event routed = q.memcpy(h_ids.get(), d_ids, sizeof(int32_t) * size_t(n_jobs));
        // The card runs the shared expert while the host waits for the routing and copies weights.
        gemm(L.latent_down, d_shortcut, d_latent, M);
        dense_ffn(L, d_cur, d_shortcut, M);   // the shortcut has been consumed; it now holds the shared output
        routed.wait_and_throw();              // also: every earlier copy out of h_jobs / h_stage is complete

        std::array<std::vector<int>, kExperts> uses;
        std::vector<int> active;
        for (int j = 0; j < n_jobs; ++j) {
            const int e = h_ids[size_t(j)];
            // The router marks a row without a finite ranking with ids of -1; the ids index host memory.
            if (e < 0 || e >= kExperts || (!uses[size_t(e)].empty() && uses[size_t(e)].back() / kExpertsUsed == j / kExpertsUsed))
                throw std::runtime_error("NemoChonk: invalid routed expert " + std::to_string(e) + " (non-finite router output?)");
            if (uses[size_t(e)].empty()) active.push_back(e);
            uses[size_t(e)].push_back(j);
        }
        std::sort(active.begin(), active.end());
        int filled = 0;
        for (size_t i = 0; i < active.size(); ++i)
            for (int j : uses[size_t(active[i])])
                h_jobs[size_t(filled++)] = {j / kExpertsUsed, static_cast<int32_t>(i % size_t(half_slots)), j};
        q.memcpy(d_jobs, h_jobs.get(), sizeof(ExpertJob) * size_t(n_jobs));

        const size_t half_bytes = size_t(half_slots) * kExpertBytes;
        std::array<sycl::event, 2> copied;
        int job0 = 0;
        for (size_t at = 0, batch = 0; at < active.size(); at += size_t(half_slots), ++batch) {
            const size_t half = batch & 1, n = std::min(size_t(half_slots), active.size() - at);
            if (batch >= 2) copied[half].wait_and_throw();
            uint8_t* host = h_stage.get() + half * half_bytes;
            uint8_t* card = d_stage + half * half_bytes;   // in-order queue: its previous kernels end before this copy
            stage_experts(L, active.data() + at, n, host);
            copied[half] = q.memcpy(card, host, n * kExpertBytes);
            int jobs = 0;
            for (size_t i = at; i < at + n; ++i) jobs += static_cast<int>(uses[size_t(active[i])].size());
            launch_experts(q, card, d_jobs + job0, jobs, d_latent, d_h, d_y);
            job0 += jobs;
        }
        launch_expert_sum(q, d_y, d_wts, d_latent, M);
        launch_rms_norm(q, d_latent, L.routed_norm, d_latent, M, kLatent, kRmsEps);
        gemm(L.latent_up, d_latent, d_out, M);
        launch_add(q, d_shortcut, d_out, d_out, size_t(M) * kEmbd);
    }

    static void stage_experts(const Layer& L, const int* ids, size_t n, uint8_t* dst) {
        using namespace nemochonk;
        auto up = [&](size_t i) { return L.up_exps + size_t(ids[i]) * kUpBytes; };
        auto down = [&](size_t i) { return L.down_exps + size_t(ids[i]) * kDownBytes; };
        for (size_t i = 0; i < n; ++i) {   // start the disk reads of cold pages together
            L.up_file->advise_willneed(up(i), kUpBytes);
            L.down_file->advise_willneed(down(i), kDownBytes);
        }
        auto copy = [&](size_t first, size_t step) {
            for (size_t i = first; i < n; i += step) {
                std::memcpy(dst + i * kExpertBytes, up(i), kUpBytes);
                std::memcpy(dst + i * kExpertBytes + kUpBytes, down(i), kDownBytes);
            }
        };
        const size_t workers = std::min<size_t>(n, 4);
        std::vector<std::jthread> pool;
        for (size_t w = 1; w < workers; ++w) pool.emplace_back(copy, w, workers);
        copy(0, workers);
    }
};

} // namespace b70
