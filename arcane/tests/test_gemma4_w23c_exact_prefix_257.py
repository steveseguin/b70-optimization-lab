#!/usr/bin/env python3
"""Wave-23C Track A offline gate (Issue #257: Gemma-4 exact prompt prefix side-cache).

Compiles the real production methods verbatim from `arcane/src/models/gemma4_graph.hpp` and
`arcane/include/runtime/hc_glue.hpp` against the real `xe2_host_cache.hpp`, `xe2_sampler.hpp`,
`model_graph.hpp`, `model_sampling.hpp`, and `json_schema_mask.hpp` under both `g++ -O2` and
`ASan/UBSan` (plus `-DB70_XE_LPG=1` compile/run check), verifying:
  1. Exact sampled repeat (`temp > 0`, `seed = 42` then `seed = 99`, `repetition_penalty`,
     JSON schema mask both sampled & greedy-masked, `tp = 1` and `tp = 2` `lm_shard`):
     `restored == N`, `evaluated == 0`, trunk skipped, distinct sampled tokens matching a full
     non-cached recompute `0-ULP` (both via `hc.hist` directly and with `sampling_history`).
  2. Sampled-then-greedy exact repeat (`next_tok == -1` in `hc.cache` + `term_h` hit):
     `restored == N`, `evaluated == 0`, trunk skipped, recomputes greedy token via
     `score_and_sample_from_d_norm()` (`0-ULP`), and warms `mtp_->d_h` (`mtp_h_valid_ == true`).
  3. Greedy exact hit (`next_tok >= 0`): skips LM head (`lm_head_calls == 0`) AND sets
     `mtp_h_valid_ == true` with exact `term_h` copied into `mtp_->d_h`.
  4. `finish_request()` post-decode snapshot without `term_h`: falls back safely to `n - 1`
     (`evaluated == 1`), populates `hc_term_h_` on fallback, and hits on the next repeat.
  5. Bounded capacity eviction (`> 256` entries with LRU promotion), `HostCacheKey` isolation
     (`q8_kv`, `quality_mode`, `hc_swa_tail`), `B70_GEMMA4_EXACT_PREFIX_H=0` opt-out,
     `swa_ring_.active` guard, `set_serve_mode(false)` clear, and `!mtp_h_valid_` when
     `restore_snapshot` throws.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import ARCANE, include_flags  # noqa: E402

MODELS = ARCANE / "src/models"
GRAPH = MODELS / "gemma4_graph.hpp"
HC_GLUE = ARCANE / "include/runtime/hc_glue.hpp"


def section(text: str, start: str, end: str, include_end: bool = True) -> str:
    i = text.index(start)
    j = text.index(end, i)
    if include_end:
        j += len(end)
    return text[i:j]


def extract_sources(tmp: Path) -> None:
    graph = GRAPH.read_text(encoding="utf-8")
    hc = HC_GLUE.read_text(encoding="utf-8")

    # Verbatim hc_glue template functions and GraphHostCache.
    hc_inc = "\n".join([
        section(hc, "template <class Emit>\ninline void emit_kv(", "\n}"),
        section(hc, "struct GraphHostCache {", "// Key fields"),
        section(hc, "inline HostCacheKey make_key(", "} // namespace b70::hc_glue", include_end=False),
    ])
    (tmp / "hc_glue_extracted.inc").write_text(hc_inc, encoding="utf-8")

    # Verbatim Gemma4Graph fields, side cache, set_serve_mode, prefill_tokens, finish_request, hc_* accessors.
    gemma_hc_inc = section(
        graph,
        "    hc_glue::GraphHostCache hc;",
        "    sycl::queue& hc_queue(int r) { return devs[static_cast<size_t>(r)].q; }",
    )
    (tmp / "gemma4_hc_extracted.inc").write_text(gemma_hc_inc, encoding="utf-8")

    # Verbatim Gemma4Graph score_and_sample_from_d_norm and finish_chunk.
    gemma_score_inc = section(
        graph,
        "    int32_t score_and_sample_from_d_norm() {",
        "        return score_and_sample_from_d_norm();\n    }",
    )
    (tmp / "gemma4_score_extracted.inc").write_text(gemma_score_inc, encoding="utf-8")


CPP = r"""
#define B70_SHARED_HOST_ONLY 1
#include "dispatch_m.hpp"
#include "xe2_host_cache.hpp"
#include "xe2_sampler.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define REQUIRE(c)                                                                      \
    do {                                                                                \
        if (!(c)) {                                                                     \
            std::fprintf(stderr, "REQUIRE failed line %d: %s\n", __LINE__, #c);         \
            std::abort();                                                               \
        }                                                                               \
    } while (0)

namespace sycl {
struct half {
    uint16_t bits = 0;
};
struct queue {
    int rank = 0;
    bool throw_on_memcpy = false;
    bool throw_on_wait = false;
    int memcpy_calls = 0;
    int wait_calls = 0;
    bool is_in_order() const noexcept { return true; }
    void memcpy(void* dst, const void* src, size_t n) {
        ++memcpy_calls;
        if (throw_on_memcpy) throw std::runtime_error("injected sycl memcpy failure");
        if (n > 0) std::memcpy(dst, src, n);
    }
    void wait() { ++wait_calls; }
    void wait_and_throw() {
        ++wait_calls;
        if (throw_on_wait) throw std::runtime_error("injected sycl wait_and_throw failure");
    }
};
} // namespace sycl

// Provide host-backed RankLogits / SamplerScratch / sample_rows_tp / apply_mask_and_sample_rows_tp
// on top of the real CPU reference sampler in xe2_sampler.hpp before including model_sampling.hpp.
namespace b70::sampler {
struct RankLogits {
    sycl::queue* q = nullptr;
    float* logits = nullptr;
    uint32_t local_V = 0;
    uint32_t vocab_offset = 0;
};
struct SamplerScratch {
    void release() noexcept {}
};
inline void sample_rows_tp(const std::vector<RankLogits>& ranks, uint32_t M, const SamplingParams& p,
                           const uint64_t* abs_pos, const std::vector<std::vector<int32_t>>& rows_hist,
                           uint32_t* out, SamplerScratch* = nullptr, const AllowedMaskRows* masks = nullptr,
                           const SamplerPlan& = SamplerPlan{}) {
    REQUIRE(M == 1);
    REQUIRE(!ranks.empty() && abs_pos != nullptr && out != nullptr && rows_hist.size() >= 1);
    std::vector<ShardView> shards;
    shards.reserve(ranks.size());
    for (const auto& r : ranks) {
        REQUIRE(r.q && r.logits);
        const auto& h = rows_hist[0];
        apply_rep_penalty_and_ban_cpu(r.logits, r.local_V, r.vocab_offset, h.empty() ? nullptr : h.data(),
                                      static_cast<int32_t>(h.size()), p.repetition_last_n, nullptr, 0,
                                      p.banned_tokens, p.n_banned, p.repetition_penalty);
        if (masks) {
            auto slice = single_row_mask_slice(masks->words, masks->bits, r.vocab_offset, r.local_V);
            if (!slice.words.empty()) {
                apply_allowed_mask_cpu(r.logits, r.local_V, r.vocab_offset, slice.words.data(), slice.base,
                                       slice.bits);
            } else {
                std::fill_n(r.logits, r.local_V, -std::numeric_limits<float>::infinity());
            }
        }
        shards.push_back(ShardView{r.logits, r.local_V, r.vocab_offset});
    }
    const uint32_t pick = sample_tp_reference(shards, p, abs_pos[0]);
    if (masks) check_masked_token(pick);
    out[0] = pick;
}
inline void apply_mask_and_sample_rows_tp(const std::vector<RankLogits>& ranks, uint32_t M, const SamplingParams& p,
                                          const uint64_t* abs_pos,
                                          const std::vector<std::vector<int32_t>>& rows_hist,
                                          std::span<const uint32_t> host_masks, uint32_t mask_words,
                                          uint32_t mask_bits, uint32_t* out, SamplerScratch* scratch = nullptr,
                                          const SamplerPlan& plan = SamplerPlan{}) {
    const AllowedMaskRows masks{host_masks, mask_words, mask_bits};
    sample_rows_tp(ranks, M, p, abs_pos, rows_hist, out, scratch, &masks, plan);
}
} // namespace b70::sampler

#define B70_SAMPLER_HAS_SYCL 1
#include "model_sampling.hpp"
#undef B70_SAMPLER_HAS_SYCL

namespace b70 {
// Stub for global flag read by hc_glue::make_key().
inline bool xebit4_int8_prefill_enabled() noexcept { return false; }

namespace hc_glue {
#include "hc_glue_extracted.inc"
} // namespace hc_glue

struct Gemma4GraphHost : public ModelGraph {
    static constexpr int MAX_WIDE_BATCH = 64;
    static constexpr int MAX_PREFILL_CHUNK = 256;
    static constexpr int MAX_BATCH = MAX_WIDE_BATCH;

    enum class SwaPoisonMode : uint8_t { Off = 0, Nan = 1, Finite = 2 };
    struct Config {
        int vocab_size = 512;
        int n_embd = 16;
        float rms_eps = 1e-6f;
        float final_logit_softcap = 30.0f;
        int swa_window = 512;
    } cfg;

    struct DeviceContext {
        sycl::queue q;
    };

    struct DevWeight {
        int N = 0;
        int K = 0;
        int row_offset = 0;
    };

    struct PeerRank {
        float* d_x = nullptr;
        float* d_norm = nullptr;
        float* output_norm = nullptr;
        float* d_logits = nullptr;
        DevWeight lm_head;
        std::vector<float> kv_buf;
    };

    struct MtpStandIn {
        float* d_h = nullptr;
    };

    struct SwaRingStandIn {
        bool active = false;
    } swa_ring_;

    // Telemetry counters to prove trunk & LM head skips.
    int trunk_eval_calls = 0;
    size_t trunk_eval_tokens = 0;
    int lm_head_calls = 0;
    bool throw_on_hc_copy_to_dev = false;
    bool throw_on_norm_upload = false;
    bool allow_json_in_test = true;

    int max_ctx = 512;
    int wide_slots = 1;
    int slot_ctx = 512;
    bool q8_kv = false;
    QualityMode quality_mode = QualityMode::Lossless;
    int cur_pos = 0;
    std::array<int, MAX_WIDE_BATCH> wide_slot_len{};
    bool hc_swa_tail = true;
    bool hc_stats = false;
    SwaPoisonMode hc_poison_mode = SwaPoisonMode::Off;
    bool hc_swa_logged = false;

    std::vector<DeviceContext> devs;
    DeviceContext& dev;
    int tp = 1;
    std::vector<PeerRank> peers;

    bool lm_shard = false;
    int v_local = 0;
    DevWeight lm_head;
    float* output_norm = nullptr;
    float* d_x = nullptr;
    float* d_norm = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_argmax_part_vals = nullptr;
    int32_t* d_argmax_part_ids = nullptr;
    bool fused_softcap_argmax = true;
    void* active_prof_ = nullptr;
    struct Gemma4ProfSpan {
        Gemma4ProfSpan(sycl::queue&, void*, const char*) {}
    };

    bool vision_ = false;
#ifndef B70_XE_LPG
    std::unique_ptr<MtpStandIn> mtp_;
    bool mtp_h_valid_ = false;
    void drop_slot_mtp_h(int) noexcept {}
    void share_serial_mtp_h() {}
    bool spec_stats_ = false;
    long long mtp_req_steps_ = 0, mtp_req_drafted_ = 0, mtp_req_accepted_ = 0, mtp_req_tokens_ = 0;
#endif

    // Backing buffers owned by this test graph.
    std::vector<float> buf_x, buf_norm, buf_logits, buf_out_norm, buf_kv, buf_mtp_h;
    std::vector<float> lm_weights; // [vocab_size, n_embd]
    std::vector<std::vector<float>> peer_x, peer_norm, peer_logits;
    std::vector<int32_t> prompt_accum_for_kv;
    int32_t buf_argmax = -1;

    explicit Gemma4GraphHost(int tp_ranks = 1, bool use_lm_shard = false, bool attach_mtp_stub = true)
        : devs(static_cast<size_t>(tp_ranks)), dev(devs[0]), tp(tp_ranks),
          lm_shard(use_lm_shard && tp_ranks > 1) {
        REQUIRE(tp >= 1);
        for (int r = 0; r < tp; ++r) devs[static_cast<size_t>(r)].q.rank = r;
        v_local = lm_shard ? (cfg.vocab_size / tp) : cfg.vocab_size;
        REQUIRE(!lm_shard || (cfg.vocab_size % tp == 0));

        buf_x.assign(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd, 0.0f);
        buf_norm.assign(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd, 0.0f);
        buf_logits.assign(static_cast<size_t>(v_local), 0.0f);
        buf_out_norm.assign(static_cast<size_t>(cfg.n_embd), 1.0f);
        for (int i = 0; i < cfg.n_embd; ++i) buf_out_norm[static_cast<size_t>(i)] = 0.85f + 0.03f * i;
        buf_kv.assign(static_cast<size_t>(slot_ctx) * cfg.n_embd, 0.0f);
        buf_mtp_h.assign(static_cast<size_t>(cfg.n_embd), -999.0f);

        // Deterministic LM head weights where multiple tokens have competing high logits
        // so sampling temperature/seed changes pick different tokens and JSON masks are tested cleanly.
        lm_weights.resize(static_cast<size_t>(cfg.vocab_size) * cfg.n_embd);
        for (int v = 0; v < cfg.vocab_size; ++v) {
            for (int k = 0; k < cfg.n_embd; ++k) {
                const float angle = 0.17f * static_cast<float>(v + 1) + 0.31f * static_cast<float>(k + 1);
                lm_weights[static_cast<size_t>(v) * cfg.n_embd + k] = std::sin(angle) * 0.45f;
            }
        }

        d_x = buf_x.data();
        d_norm = buf_norm.data();
        d_logits = buf_logits.data();
        output_norm = buf_out_norm.data();
        d_argmax = &buf_argmax;
        lm_head = DevWeight{v_local, cfg.n_embd, 0};

        peers.resize(static_cast<size_t>(tp - 1));
        peer_x.resize(static_cast<size_t>(tp - 1));
        peer_norm.resize(static_cast<size_t>(tp - 1));
        peer_logits.resize(static_cast<size_t>(tp - 1));
        for (int r = 1; r < tp; ++r) {
            const size_t ri = static_cast<size_t>(r - 1);
            peer_x[ri].assign(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd, 0.0f);
            peer_norm[ri].assign(static_cast<size_t>(MAX_PREFILL_CHUNK) * cfg.n_embd, 0.0f);
            peer_logits[ri].assign(static_cast<size_t>(v_local), 0.0f);
            peers[ri].d_x = peer_x[ri].data();
            peers[ri].d_norm = peer_norm[ri].data();
            peers[ri].output_norm = buf_out_norm.data();
            peers[ri].d_logits = peer_logits[ri].data();
            peers[ri].lm_head = DevWeight{v_local, cfg.n_embd, r * v_local};
            peers[ri].kv_buf.assign(static_cast<size_t>(slot_ctx) * cfg.n_embd, 0.0f);
        }

#ifndef B70_XE_LPG
        if (attach_mtp_stub) {
            mtp_ = std::make_unique<MtpStandIn>();
            mtp_->d_h = buf_mtp_h.data();
        }
#else
        (void)attach_mtp_stub;
#endif
    }

    PeerRank& peer(int r) { return peers[static_cast<size_t>(r - 1)]; }
    bool supports_json_schema() const override { return allow_json_in_test; }
    bool supports_sampling() const override { return true; }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override { return 0; }
    void reset() override {
        cur_pos = 0;
#ifndef B70_XE_LPG
        mtp_h_valid_ = false;
        mtp_req_steps_ = mtp_req_drafted_ = mtp_req_accepted_ = mtp_req_tokens_ = 0;
#endif
        wide_slot_len.fill(0);
        hc.on_reset();
        prompt_accum_for_kv.clear();
        std::fill(buf_kv.begin(), buf_kv.end(), 0.0f);
        for (auto& pr : peers) std::fill(pr.kv_buf.begin(), pr.kv_buf.end(), 0.0f);
    }

    void reset_counters() noexcept {
        trunk_eval_calls = 0;
        trunk_eval_tokens = 0;
        lm_head_calls = 0;
    }

    size_t first_non_vocab(const int32_t* tokens, size_t n) const {
        for (size_t i = 0; i < n; ++i)
            if (static_cast<uint32_t>(tokens[i]) >= static_cast<uint32_t>(cfg.vocab_size)) return i;
        return n;
    }
    int32_t forward_multimodal(const int32_t*, size_t, int, bool) { std::abort(); }

    // Verbatim host cache fields, exact_prefix_h_enabled_, hc_term_h_, set_serve_mode, prefill_tokens, finish_request.
#include "gemma4_hc_extracted.inc"

    template <class Fn>
    size_t hc_visit(int r, int pos, Fn&& fn) {
        if (pos <= 0) return 0;
        float* base = (r == 0) ? buf_kv.data() : peer(r).kv_buf.data();
        const size_t bytes = static_cast<size_t>(pos) * static_cast<size_t>(cfg.n_embd) * sizeof(float);
        fn(base, 0, bytes, true);
        return bytes;
    }
    void hc_copy(int r, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool /*vmm*/) {
        if (to_dev && throw_on_hc_copy_to_dev) {
            throw std::runtime_error("injected hc_copy restore failure");
        }
        if (r == 0) {
            // Simulate hc_copy bouncing through d_x (must never corrupt d_norm or mtp_->d_h!).
            std::fill(buf_x.begin(), buf_x.end(), -777.0f);
        }
        if (to_dev) std::memcpy(dev_ptr, host_ptr, bytes);
        else std::memcpy(host_ptr, dev_ptr, bytes);
    }
    void hc_before_restore(int) {
        cur_pos = 0;
        wide_slot_len[0] = 0;
    }
    void hc_after_restore(int pos) {
        cur_pos = pos;
        wide_slot_len[0] = pos;
        // Reconstruct prompt_accum_for_kv from restored KV row encodings so subsequent chunk evals stay exact.
        prompt_accum_for_kv.resize(static_cast<size_t>(pos));
        for (int p = 0; p < pos; ++p) {
            prompt_accum_for_kv[static_cast<size_t>(p)] =
                static_cast<int32_t>(std::lround(buf_kv[static_cast<size_t>(p) * cfg.n_embd]));
        }
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        REQUIRE(M > 0 && tokens != nullptr);
        ++trunk_eval_calls;
        trunk_eval_tokens += static_cast<size_t>(M);
        const float qmode_scale = (quality_mode == QualityMode::Lossless) ? 1.0f : 1.07f;
        const float q8_bias = q8_kv ? 0.125f : 0.0f;
        for (int m = 0; m < M; ++m) {
            const int pos = cur_pos + m;
            prompt_accum_for_kv.push_back(tokens[m]);
            // Write deterministic KV state into buf_kv (and peer kv_buf) + d_x row depending on history & settings.
            float acc = 0.0f;
            for (int p = 0; p <= pos; ++p) {
                acc = acc * 0.63f + static_cast<float>((prompt_accum_for_kv[static_cast<size_t>(p)] % 97) + 1) * 0.02f;
            }
            for (int k = 0; k < cfg.n_embd; ++k) {
                const float kv_val = (k == 0) ? static_cast<float>(tokens[m])
                                              : (acc + 0.05f * static_cast<float>(k) + q8_bias) * qmode_scale;
                buf_kv[static_cast<size_t>(pos) * cfg.n_embd + k] = kv_val;
                for (int r = 1; r < tp; ++r) {
                    peer(r).kv_buf[static_cast<size_t>(pos) * cfg.n_embd + k] = kv_val;
                }
                const float x_val = std::sin(acc + 0.19f * static_cast<float>(k + 1) + q8_bias) * qmode_scale +
                                    0.1f * static_cast<float>(k - 7);
                buf_x[static_cast<size_t>(m) * cfg.n_embd + k] = x_val;
                for (int r = 1; r < tp; ++r) {
                    peer(r).d_x[static_cast<size_t>(m) * cfg.n_embd + k] = x_val;
                }
            }
        }
        return finish_chunk(tokens, M, M - 1, compute_logits);
    }

    static void launch_rmsnorm(sycl::queue&, const float* x, const float* w, float* out, int M, int E, float eps) {
        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * E;
            float* om = out + static_cast<size_t>(m) * E;
            float ss = 0.0f;
            for (int i = 0; i < E; ++i) ss += xm[i] * xm[i];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(E) + eps);
            for (int i = 0; i < E; ++i) om[i] = xm[i] * inv * w[i];
        }
    }

    void project(sycl::queue&, const DevWeight& w, const float* x, float* y, int N, int K, int M) {
        REQUIRE(M == 1 && K == cfg.n_embd);
        if (w.row_offset == 0) ++lm_head_calls;
        for (int n = 0; n < N; ++n) {
            float s = 0.0f;
            const size_t row = static_cast<size_t>(w.row_offset + n) * K;
            for (int k = 0; k < K; ++k) s += lm_weights[row + k] * x[k];
            y[n] = s;
        }
    }

    static void launch_logit_softcap(sycl::queue&, float* logits, int n, float softcap) {
        for (int i = 0; i < n; ++i) logits[i] = softcap * std::tanh(logits[i] / softcap);
    }

    static void launch_argmax(sycl::queue&, const float* logits, int n, int32_t* out) {
        int best = 0;
        for (int i = 1; i < n; ++i) {
            if (logits[i] > logits[best]) best = i;
        }
        *out = best;
    }

    static void launch_gemma4_softcap_argmax(sycl::queue& q, const float* logits, int M, int n, float softcap,
                                             float*, int32_t*, int32_t* out) {
        REQUIRE(M == 1);
        std::vector<float> tmp(logits, logits + n);
        if (softcap > 0.0f) launch_logit_softcap(q, tmp.data(), n, softcap);
        launch_argmax(q, tmp.data(), n, out);
    }

    void shard_lm_head(int r, bool /*verify*/, int M, bool apply_softcap = true) {
        auto& rq = devs[static_cast<size_t>(r)].q;
        const DevWeight& w = r == 0 ? lm_head : peer(r).lm_head;
        const float* xn = r == 0 ? d_norm : peer(r).d_norm;
        float* L = r == 0 ? d_logits : peer(r).d_logits;
        project(rq, w, xn, L, v_local, cfg.n_embd, M);
        if (apply_softcap && cfg.final_logit_softcap > 0.0f)
            launch_logit_softcap(rq, L, M * v_local, cfg.final_logit_softcap);
    }

    std::vector<sampler::RankLogits> shard_logits(bool /*verify*/) {
        std::vector<sampler::RankLogits> rl;
        rl.reserve(static_cast<size_t>(tp));
        for (int r = 0; r < tp; ++r) {
            rl.push_back(sampler::RankLogits{&devs[static_cast<size_t>(r)].q,
                                             r == 0 ? d_logits : peer(r).d_logits,
                                             static_cast<uint32_t>(v_local),
                                             static_cast<uint32_t>(r * v_local)});
        }
        return rl;
    }

    void sharded_argmax(bool /*verify*/, int B, int32_t* out) {
        REQUIRE(B == 1);
        int best_r = 0, best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < tp; ++r) {
            const float* L = r == 0 ? d_logits : peer(r).d_logits;
            for (int i = 0; i < v_local; ++i) {
                float v = L[i];
                if (fused_softcap_argmax && cfg.final_logit_softcap > 0.0f)
                    v = cfg.final_logit_softcap * std::tanh(v / cfg.final_logit_softcap);
                if (v > best_val) {
                    best_val = v;
                    best_r = r;
                    best_id = i;
                }
            }
        }
        *out = best_r * v_local + best_id;
    }

    // Inject optional failure on term_h -> d_norm upload for exception safety test.
    void arm_norm_upload_fail(bool on) { dev.q.throw_on_memcpy = on; }

private:
#include "gemma4_score_extracted.inc"
};

} // namespace b70

using namespace b70;

static void set_env(const char* k, const char* v) {
    if (v) REQUIRE(::setenv(k, v, 1) == 0);
    else REQUIRE(::unsetenv(k) == 0);
}

static std::unique_ptr<json_schema::Engine> make_json_object_engine(int vocab_size = 512) {
    std::vector<std::string> pieces(static_cast<size_t>(vocab_size));
    for (int i = 0; i < 256; ++i) pieces[static_cast<size_t>(i)] = std::string(1, static_cast<char>(i));
    return std::make_unique<json_schema::Engine>(
        json_schema::Vocabulary(std::move(pieces), 256),
        json_schema::Schema::json_object());
}

static std::vector<int32_t> make_prompt(int seed, size_t len, int vocab = 512) {
    std::vector<int32_t> p(len);
    for (size_t i = 0; i < len; ++i) {
        p[i] = static_cast<int32_t>((seed * 131u + i * 37u + 19u) % static_cast<size_t>(vocab));
    }
    return p;
}

static void configure_cache(Gemma4GraphHost& g, size_t mb = 64, size_t min_toks = 16) {
    char mb_buf[32], min_buf[32];
    std::snprintf(mb_buf, sizeof(mb_buf), "%zu", mb);
    std::snprintf(min_buf, sizeof(min_buf), "%zu", min_toks);
    set_env("B70_HOST_CACHE", "1");
    set_env("B70_HOST_CACHE_MB", mb_buf);
    set_env("B70_HOST_CACHE_MIN", min_buf);
    g.set_serve_mode(true);
}

static int32_t uncached_oracle(int tp_ranks, bool use_lm_shard, const std::vector<int32_t>& prompt,
                               const sampler::SamplingParams& sp, bool use_json, bool q8_kv = false,
                               QualityMode qmode = QualityMode::Lossless,
                               std::vector<float>* out_h = nullptr) {
    set_env("B70_HOST_CACHE", "0");
    set_env("B70_GEMMA4_EXACT_PREFIX_H", "0");
    Gemma4GraphHost ref(tp_ranks, use_lm_shard, /*attach_mtp_stub=*/true);
    ref.q8_kv = q8_kv;
    ref.quality_mode = qmode;
    ref.set_serve_mode(false);
    ref.set_sampling(sp);
    if (ref.sampling_active()) ref.sampling_history_append(prompt.data(), prompt.size());
    if (use_json) ref.set_json_mode(make_json_object_engine(ref.cfg.vocab_size), ref.cfg.vocab_size);
    const int32_t tok = ref.prefill_tokens(prompt.data(), prompt.size(), 64);
    if (out_h) out_h->assign(ref.buf_norm.begin(), ref.buf_norm.begin() + ref.cfg.n_embd);
    return tok;
}

static void test_exact_sampled_repeat(int tp_ranks, bool use_lm_shard) {
    set_env("B70_GEMMA4_EXACT_PREFIX_H", nullptr);
    Gemma4GraphHost g(tp_ranks, use_lm_shard, true);
    configure_cache(g, 64, 16);

    const std::vector<int32_t> prompt = make_prompt(7, 24);
    // Use repetition_penalty on tokens inside the prompt and temperature > 0.
    sampler::SamplingParams sp42;
    sp42.temperature = 1.25f;
    sp42.repetition_penalty = 1.35f;
    sp42.repetition_last_n = 24;
    sp42.seed = 42;

    sampler::SamplingParams sp99 = sp42;
    sp99.seed = 99;

    std::vector<float> oracle_h;
    const int32_t oracle42 = uncached_oracle(tp_ranks, use_lm_shard, prompt, sp42, false, false,
                                             QualityMode::Lossless, &oracle_h);
    const int32_t oracle99 = uncached_oracle(tp_ranks, use_lm_shard, prompt, sp99, false);
    const int32_t oracle_json42 = uncached_oracle(tp_ranks, use_lm_shard, prompt, sp42, true);
    sampler::SamplingParams greedy;
    const int32_t oracle_json_greedy = uncached_oracle(tp_ranks, use_lm_shard, prompt, greedy, true);
    REQUIRE(oracle42 != oracle99);
    REQUIRE(oracle_json42 == static_cast<int32_t>('{') || oracle_json42 == static_cast<int32_t>(' ') ||
            oracle_json42 == static_cast<int32_t>('\n') || oracle_json42 == static_cast<int32_t>('\t') ||
            oracle_json42 == static_cast<int32_t>('\r'));
    REQUIRE(oracle_json_greedy == static_cast<int32_t>('{') || oracle_json_greedy == static_cast<int32_t>(' ') ||
            oracle_json_greedy == static_cast<int32_t>('\n') || oracle_json_greedy == static_cast<int32_t>('\t') ||
            oracle_json_greedy == static_cast<int32_t>('\r'));

    // Cold sampled prefill (seed=42) -> must save KV with next_tok=-1 AND populate hc_term_h_.
    g.reset();
    g.set_sampling(sp42);
    g.sampling_history_append(prompt.data(), prompt.size());
    g.reset_counters();
    const int32_t got1 = g.prefill_tokens(prompt.data(), prompt.size(), 64);
    REQUIRE(got1 == oracle42);
    REQUIRE(g.last_prefill_stats().restored == 0);
    REQUIRE(g.last_prefill_stats().evaluated == prompt.size());
    REQUIRE(g.trunk_eval_calls == 1);
    REQUIRE(g.lm_head_calls == 1);
    REQUIRE(g.hc_term_h_.size() == 1);

    // Repeat with seed=42 (and verify exact KV entry had next_tok == -1).
    const HostCacheEntry* kv_entry = g.hc.cache.find_longest_prefix(
        g.hc_key(), prompt.data(), prompt.size(), /*touch=*/false, /*allow_exact_without_next=*/true);
    REQUIRE(kv_entry != nullptr && kv_entry->tokens.size() == prompt.size() && kv_entry->next_tok == -1);

    g.reset();
    g.set_sampling(sp42);
    g.reset_counters();
    const int32_t hit42 = g.prefill_tokens(prompt.data(), prompt.size(), 64);
    REQUIRE(hit42 == oracle42);
    REQUIRE(g.last_prefill_stats().restored == prompt.size());
    REQUIRE(g.last_prefill_stats().evaluated == 0);
    REQUIRE(g.trunk_eval_calls == 0);
    REQUIRE(g.lm_head_calls == 1);
#ifndef B70_XE_LPG
    REQUIRE(g.mtp_h_valid_);
    REQUIRE(g.buf_mtp_h == oracle_h);
#endif

    // Repeat with seed=99 -> distinct token, evaluated == 0, 0-ULP vs oracle99 (plus populated sampling_history).
    g.reset();
    g.set_sampling(sp99);
    g.sampling_history_append(prompt.data(), prompt.size());
    g.reset_counters();
    const int32_t hit99 = g.prefill_tokens(prompt.data(), prompt.size(), 64);
    REQUIRE(hit99 == oracle99);
    REQUIRE(hit99 != hit42);
    REQUIRE(g.last_prefill_stats().restored == prompt.size());
    REQUIRE(g.last_prefill_stats().evaluated == 0);
    REQUIRE(g.trunk_eval_calls == 0);
    REQUIRE(g.lm_head_calls == 1);

    // Repeat with JSON schema mask + temp > 0 + repetition_penalty.
    g.reset();
    g.set_sampling(sp42);
    g.set_json_mode(make_json_object_engine(g.cfg.vocab_size), g.cfg.vocab_size);
    g.reset_counters();
    const int32_t hit_json42 = g.prefill_tokens(prompt.data(), prompt.size(), 64);
    REQUIRE(hit_json42 == oracle_json42);
    REQUIRE(g.last_prefill_stats().restored == prompt.size());
    REQUIRE(g.last_prefill_stats().evaluated == 0);
    REQUIRE(g.trunk_eval_calls == 0);
    REQUIRE(g.lm_head_calls == 1);

    // Repeat with JSON schema mask + greedy (temperature == 0, sampling_active() == false, json_active() == true).
    g.reset();
    g.set_sampling(greedy);
    g.set_json_mode(make_json_object_engine(g.cfg.vocab_size), g.cfg.vocab_size);
    g.reset_counters();
    const int32_t hit_json_greedy = g.prefill_tokens(prompt.data(), prompt.size(), 64);
    REQUIRE(hit_json_greedy == oracle_json_greedy);
    REQUIRE(g.last_prefill_stats().restored == prompt.size());
    REQUIRE(g.last_prefill_stats().evaluated == 0);
    REQUIRE(g.trunk_eval_calls == 0);
    REQUIRE(g.lm_head_calls == 1);
}

static void test_sampled_then_greedy_and_greedy_warm_mtp(int tp_ranks, bool use_lm_shard) {
    set_env("B70_GEMMA4_EXACT_PREFIX_H", nullptr);
    Gemma4GraphHost g(tp_ranks, use_lm_shard, true);
    configure_cache(g, 64, 16);

    const std::vector<int32_t> prompt_a = make_prompt(13, 20);
    sampler::SamplingParams greedy;
    std::vector<float> oracle_h_a;
    const int32_t oracle_greedy_a = uncached_oracle(tp_ranks, use_lm_shard, prompt_a, greedy, false, false,
                                                      QualityMode::Lossless, &oracle_h_a);

    // 1) Sampled first -> next_tok == -1 in KV cache, term_h saved.
    sampler::SamplingParams sp;
    sp.temperature = 0.9f;
    sp.seed = 123;
    g.reset();
    g.set_sampling(sp);
    (void)g.prefill_tokens(prompt_a.data(), prompt_a.size(), 64);
    const HostCacheEntry* kv_a = g.hc.cache.find_longest_prefix(
        g.hc_key(), prompt_a.data(), prompt_a.size(), /*touch=*/false, /*allow_exact_without_next=*/true);
    REQUIRE(kv_a != nullptr && kv_a->next_tok == -1);

    // 2) Sampled-then-greedy exact repeat: evaluated == 0, recomputes greedy token via score_and_sample_from_d_norm().
    g.reset();
    g.set_sampling(greedy);
    g.reset_counters();
    const int32_t got_a = g.prefill_tokens(prompt_a.data(), prompt_a.size(), 64);
    REQUIRE(got_a == oracle_greedy_a);
    REQUIRE(g.last_prefill_stats().restored == prompt_a.size());
    REQUIRE(g.last_prefill_stats().evaluated == 0);
    REQUIRE(g.trunk_eval_calls == 0);
    REQUIRE(g.lm_head_calls == 1);
#ifndef B70_XE_LPG
    REQUIRE(g.mtp_h_valid_);
    REQUIRE(g.buf_mtp_h == oracle_h_a);
#endif

    // 3) Greedy exact hit (next_tok >= 0): skips LM head AND sets mtp_h_valid_ == true with exact term_h in mtp_->d_h.
    const std::vector<int32_t> prompt_b = make_prompt(29, 22);
    std::vector<float> oracle_h_b;
    const int32_t oracle_greedy_b = uncached_oracle(tp_ranks, use_lm_shard, prompt_b, greedy, false, false,
                                                      QualityMode::Lossless, &oracle_h_b);
    g.reset();
    g.set_sampling(greedy);
    g.reset_counters();
    REQUIRE(g.prefill_tokens(prompt_b.data(), prompt_b.size(), 64) == oracle_greedy_b);
    REQUIRE(g.lm_head_calls == 1);

    g.reset();
#ifndef B70_XE_LPG
    std::fill(g.buf_mtp_h.begin(), g.buf_mtp_h.end(), -123.0f);
    REQUIRE(!g.mtp_h_valid_);
#endif
    g.reset_counters();
    const int32_t hit_b = g.prefill_tokens(prompt_b.data(), prompt_b.size(), 64);
    REQUIRE(hit_b == oracle_greedy_b);
    REQUIRE(g.last_prefill_stats().restored == prompt_b.size());
    REQUIRE(g.last_prefill_stats().evaluated == 0);
    REQUIRE(g.trunk_eval_calls == 0);
    REQUIRE(g.lm_head_calls == 0); // LM head skipped!
#ifndef B70_XE_LPG
    REQUIRE(g.mtp_h_valid_);
    REQUIRE(g.buf_mtp_h == oracle_h_b);
#endif
}

static void test_finish_request_fallback() {
    set_env("B70_GEMMA4_EXACT_PREFIX_H", nullptr);
    Gemma4GraphHost g(1, false, true);
    configure_cache(g, 64, 16);

    const std::vector<int32_t> prompt = make_prompt(41, 20);
    const int32_t dec_tok = 77;
    std::vector<int32_t> full_seq = prompt;
    full_seq.push_back(dec_tok);

    sampler::SamplingParams greedy;
    const int32_t oracle_full = uncached_oracle(1, false, full_seq, greedy, false);

    // Request 1: prefill 20 tokens (saved with next_tok >= 0 + term_h), decode 1 token, then finish_request()
    // which saves 21-token KV snapshot with next_tok == -1 and NO term_h for length 21.
    g.reset();
    g.set_sampling(greedy);
    (void)g.prefill_tokens(prompt.data(), prompt.size(), 64);
    (void)g.forward_chunk(&dec_tok, 1, true);
    g.finish_request();
    REQUIRE(g.hc_term_h_.find(g.hc_key(), full_seq.data(), full_seq.size(), false) == nullptr);
    const HostCacheEntry* post_dec = g.hc.cache.find_longest_prefix(
        g.hc_key(), full_seq.data(), full_seq.size(), false, /*allow_exact_without_next=*/true);
    REQUIRE(post_dec != nullptr && post_dec->tokens.size() == full_seq.size() && post_dec->next_tok == -1);

    // Request 2: greedy prefill of full_seq (21 tokens) -> falls back to N=20 (evaluated == 1), saves term_h for 21.
    g.reset();
    g.reset_counters();
    const int32_t got = g.prefill_tokens(full_seq.data(), full_seq.size(), 64);
    REQUIRE(got == oracle_full);
    REQUIRE(g.last_prefill_stats().restored == prompt.size());
    REQUIRE(g.last_prefill_stats().evaluated == 1);
    REQUIRE(g.trunk_eval_calls == 1);
    REQUIRE(g.hc_term_h_.find(g.hc_key(), full_seq.data(), full_seq.size(), false) != nullptr);

    // Request 3: repeat full_seq -> now exact hit (restored == 21, evaluated == 0, lm_head_calls == 0).
    g.reset();
    g.reset_counters();
    REQUIRE(g.prefill_tokens(full_seq.data(), full_seq.size(), 64) == oracle_full);
    REQUIRE(g.last_prefill_stats().restored == full_seq.size());
    REQUIRE(g.last_prefill_stats().evaluated == 0);
    REQUIRE(g.lm_head_calls == 0);

    // Sampled request on a finish_request()-saved full_seq2 must NEVER pair its fresh d_norm with decode-history KV:
    // save_snapshot(-1) sees the existing entry and returns false, so hc_term_h_ is not populated and both repeats
    // safely evaluate only the final token (restored == prompt.size(), evaluated == 1) with 0-ULP oracle parity.
    std::vector<int32_t> full_seq2 = prompt;
    full_seq2.push_back(88);
    g.reset();
    (void)g.prefill_tokens(prompt.data(), prompt.size(), 64);
    (void)g.forward_chunk(&full_seq2.back(), 1, true);
    g.finish_request();
    sampler::SamplingParams sp;
    sp.temperature = 0.8f;
    sp.seed = 55;
    const int32_t oracle_samp2 = uncached_oracle(1, false, full_seq2, sp, false);
    for (int rep = 0; rep < 2; ++rep) {
        g.reset();
        g.set_sampling(sp);
        g.sampling_history_append(full_seq2.data(), full_seq2.size());
        g.reset_counters();
        REQUIRE(g.prefill_tokens(full_seq2.data(), full_seq2.size(), 64) == oracle_samp2);
        REQUIRE(g.last_prefill_stats().restored == prompt.size());
        REQUIRE(g.last_prefill_stats().evaluated == 1);
        REQUIRE(g.hc_term_h_.find(g.hc_key(), full_seq2.data(), full_seq2.size(), false) == nullptr);
    }

    // Stale hc_term_h_ entry orphaned by hc.cache eviction must be erased if finish_request() later saves those tokens.
    set_env("B70_GEMMA4_EXACT_PREFIX_H", nullptr);
    Gemma4GraphHost g_evict(1, false, true);
    configure_cache(g_evict, 64, 16);
    const std::vector<int32_t> victim_prompt = make_prompt(91, 20);
    std::vector<int32_t> victim_full = victim_prompt;
    victim_full.push_back(77);
    g_evict.reset();
    g_evict.set_sampling(sp);
    g_evict.sampling_history_append(victim_full.data(), victim_full.size());
    (void)g_evict.prefill_tokens(victim_full.data(), victim_full.size(), 64);
    REQUIRE(g_evict.hc.cache.entry_count() == 1);
    REQUIRE(g_evict.hc_term_h_.find(g_evict.hc_key(), victim_full.data(), victim_full.size(), false) != nullptr);
    // Cap hc.cache to hold at most one ~21-token entry so inserting a second 21-token filler evicts victim_full.
    const size_t one_entry_bytes = g_evict.hc.cache.used_bytes();
    g_evict.hc.cache.configure(true, one_entry_bytes + one_entry_bytes / 2, 16);
    const std::vector<int32_t> filler = make_prompt(92, 21);
    g_evict.set_sampling(greedy);
    g_evict.reset();
    (void)g_evict.prefill_tokens(filler.data(), filler.size(), 64);
    REQUIRE(g_evict.hc.cache.find_longest_prefix(
        g_evict.hc_key(), victim_full.data(), victim_full.size(), false, /*allow_exact_without_next=*/true) == nullptr);
    REQUIRE(g_evict.hc_term_h_.find(g_evict.hc_key(), victim_full.data(), victim_full.size(), false) != nullptr);
    // Save victim_prompt (20 tokens), decode victim_full.back(), and finish_request(): stale term_h must be erased!
    g_evict.hc.cache.configure(true, one_entry_bytes * 4, 16);
    g_evict.reset();
    (void)g_evict.prefill_tokens(victim_prompt.data(), victim_prompt.size(), 64);
    (void)g_evict.forward_chunk(&victim_full.back(), 1, true);
    g_evict.finish_request();
    REQUIRE(g_evict.hc_term_h_.find(g_evict.hc_key(), victim_full.data(), victim_full.size(), false) == nullptr);
}

static void test_eviction_keys_optout_and_exceptions() {
    // 1) Bounded capacity (> 256 entries) + LRU eviction + HostCacheKey isolation.
    set_env("B70_GEMMA4_EXACT_PREFIX_H", nullptr);
    Gemma4GraphHost g(1, false, true);
    configure_cache(g, 128, 16);

    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(260);
    for (int i = 0; i < 256; ++i) {
        prompts.push_back(make_prompt(1000 + i, 16));
        g.reset();
        (void)g.prefill_tokens(prompts.back().data(), prompts.back().size(), 64);
    }
    REQUIRE(g.hc_term_h_.size() == 256);

    // Promote entry 0 via an exact hit before inserting 4 more entries (256..259) -> evicts 1..4, keeps 0!
    g.reset();
    g.reset_counters();
    (void)g.prefill_tokens(prompts[0].data(), prompts[0].size(), 64);
    REQUIRE(g.last_prefill_stats().restored == 16 && g.last_prefill_stats().evaluated == 0 && g.lm_head_calls == 0);

    for (int i = 256; i < 260; ++i) {
        prompts.push_back(make_prompt(1000 + i, 16));
        g.reset();
        (void)g.prefill_tokens(prompts.back().data(), prompts.back().size(), 64);
    }
    REQUIRE(g.hc_term_h_.size() == 256);
    REQUIRE(g.hc_term_h_.find(g.hc_key(), prompts[0].data(), prompts[0].size(), false) != nullptr);
    REQUIRE(g.hc_term_h_.find(g.hc_key(), prompts[1].data(), prompts[1].size(), false) == nullptr);

    // Evicted entry 1 still has its greedy KV snapshot in hc.cache -> safe fallback (evaluated == 0, mtp_h_valid_ == false).
    g.reset();
    g.reset_counters();
    (void)g.prefill_tokens(prompts[1].data(), prompts[1].size(), 64);
    REQUIRE(g.last_prefill_stats().restored == 16 && g.last_prefill_stats().evaluated == 0);
#ifndef B70_XE_LPG
    REQUIRE(!g.mtp_h_valid_);
#endif

    // HostCacheKey isolation: changing q8_kv, quality_mode, hc_swa_tail must miss under the new key.
    const std::vector<int32_t>& pk = prompts[0];
    sampler::SamplingParams sp;
    sp.temperature = 0.7f;
    sp.seed = 31;
    const int32_t oracle_q8 = uncached_oracle(1, false, pk, sp, false, /*q8_kv=*/true);
    const int32_t oracle_bal = uncached_oracle(1, false, pk, sp, false, /*q8_kv=*/false, QualityMode::Balanced);

    g.reset();
    g.set_sampling(sp);
    g.q8_kv = true;
    g.reset_counters();
    REQUIRE(g.prefill_tokens(pk.data(), pk.size(), 64) == oracle_q8);
    REQUIRE(g.last_prefill_stats().restored == 0 && g.last_prefill_stats().evaluated == 16);

    g.reset();
    g.q8_kv = false;
    g.quality_mode = QualityMode::Balanced;
    g.reset_counters();
    REQUIRE(g.prefill_tokens(pk.data(), pk.size(), 64) == oracle_bal);
    REQUIRE(g.last_prefill_stats().restored == 0 && g.last_prefill_stats().evaluated == 16);

    g.reset();
    g.quality_mode = QualityMode::Lossless;
    g.hc_swa_tail = false;
    g.reset_counters();
    (void)g.prefill_tokens(pk.data(), pk.size(), 64);
    REQUIRE(g.last_prefill_stats().restored == 0 && g.last_prefill_stats().evaluated == 16);
    g.hc_swa_tail = true;

    // 2) set_serve_mode(false) with B70_HOST_CACHE=auto clears hc_term_h_.
    set_env("B70_HOST_CACHE", "auto");
    g.set_serve_mode(false);
    REQUIRE(!g.hc.active(g.wide_slots));
    REQUIRE(g.hc_term_h_.size() == 0);

    // 3) swa_ring_.active disables exact_prefix_h_.
    configure_cache(g, 64, 16);
    g.swa_ring_.active = true;
    g.reset();
    g.set_sampling(sp);
    (void)g.prefill_tokens(pk.data(), pk.size(), 64);
    REQUIRE(g.hc_term_h_.size() == 0);
    g.swa_ring_.active = false;

    // 4) B70_GEMMA4_EXACT_PREFIX_H=0 opt-out.
    set_env("B70_GEMMA4_EXACT_PREFIX_H", "0");
    Gemma4GraphHost g_off(1, false, true);
    REQUIRE(!g_off.exact_prefix_h_enabled_);
    configure_cache(g_off, 64, 16);
    g_off.reset();
    g_off.set_sampling(sp);
    (void)g_off.prefill_tokens(pk.data(), pk.size(), 64);
    REQUIRE(g_off.hc_term_h_.size() == 0);
    g_off.reset();
    g_off.set_sampling(sampler::SamplingParams{});
    (void)g_off.prefill_tokens(pk.data(), pk.size(), 64);
    REQUIRE(g_off.hc_term_h_.size() == 0);
    g_off.reset();
    g_off.reset_counters();
    (void)g_off.prefill_tokens(pk.data(), pk.size(), 64);
    REQUIRE(g_off.last_prefill_stats().restored == 16 && g_off.last_prefill_stats().evaluated == 0);
#ifndef B70_XE_LPG
    REQUIRE(!g_off.mtp_h_valid_);
#endif

    // 5) Exception safety: !mtp_h_valid_ when restore_snapshot throws, and queue wait on term_h upload throw.
    set_env("B70_GEMMA4_EXACT_PREFIX_H", nullptr);
    Gemma4GraphHost g_ex(2, true, true);
    configure_cache(g_ex, 64, 16);
    g_ex.reset();
    g_ex.set_sampling(sp);
    (void)g_ex.prefill_tokens(pk.data(), pk.size(), 64);

    g_ex.reset();
#ifndef B70_XE_LPG
    g_ex.mtp_h_valid_ = true;
#endif
    g_ex.throw_on_hc_copy_to_dev = true;
    bool caught = false;
    try {
        (void)g_ex.prefill_tokens(pk.data(), pk.size(), 64);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    REQUIRE(caught);
    REQUIRE(g_ex.cur_pos == 0);
    REQUIRE(g_ex.hc.hist.empty());
#ifndef B70_XE_LPG
    REQUIRE(!g_ex.mtp_h_valid_);
#endif

    g_ex.throw_on_hc_copy_to_dev = false;
    g_ex.reset();
    g_ex.arm_norm_upload_fail(true);
    caught = false;
    const int w0_before = g_ex.devs[0].q.wait_calls;
    const int w1_before = g_ex.devs[1].q.wait_calls;
    try {
        (void)g_ex.prefill_tokens(pk.data(), pk.size(), 64);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    REQUIRE(caught);
    REQUIRE(g_ex.devs[0].q.wait_calls > w0_before);
    REQUIRE(g_ex.devs[1].q.wait_calls > w1_before);
#ifndef B70_XE_LPG
    REQUIRE(!g_ex.mtp_h_valid_);
#endif
}

int main() {
    test_exact_sampled_repeat(1, false);
    test_exact_sampled_repeat(2, true);
    test_sampled_then_greedy_and_greedy_warm_mtp(1, false);
    test_sampled_then_greedy_and_greedy_warm_mtp(2, true);
    test_finish_request_fallback();
    test_eviction_keys_optout_and_exceptions();
    std::printf("PASS all_checks=6\n");
    return 0;
}
"""

BUILDS = (
    ("o2", ["-O2"]),
    ("o2_xelpg", ["-O2", "-DB70_XE_LPG=1"]),
    ("asan_ubsan", ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all", "-no-pie"]),
)

SAN_ENV = {
    "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1",
    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
}


class Gemma4ExactPrefix257Test(unittest.TestCase):
    def test_exact_prefix_side_cache(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("no host C++ compiler")
        outputs = []
        with tempfile.TemporaryDirectory(prefix="w23c_257_") as directory:
            tmp = Path(directory)
            extract_sources(tmp)
            src = tmp / "test_257.cpp"
            src.write_text(CPP, encoding="utf-8")
            for tag, flags in BUILDS:
                with self.subTest(build=tag):
                    exe = tmp / f"test_257_{tag}"
                    cmd = [
                        cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-Wno-unused-parameter",
                        "-ffp-contract=off", *flags, *include_flags(), f"-I{MODELS}", f"-I{tmp}",
                        str(src), "-o", str(exe),
                    ]
                    build = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                    self.assertEqual(build.returncode, 0, f"{tag} build failed:\n{build.stderr[-6000:]}")
                    env = dict(os.environ, **SAN_ENV)
                    run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=180)
                    self.assertEqual(
                        run.returncode, 0,
                        f"{tag} run failed (rc={run.returncode}):\n{run.stdout[-3000:]}\n{run.stderr[-6000:]}",
                    )
                    self.assertNotIn("runtime error", run.stderr, f"{tag} UBSan error:\n{run.stderr[-4000:]}")
                    self.assertIn("PASS all_checks=6", run.stdout)
                    outputs.append(run.stdout)
            self.assertEqual(len(outputs), len(BUILDS))
            self.assertEqual(outputs[0], outputs[2], "O2 and ASan/UBSan outputs differ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
