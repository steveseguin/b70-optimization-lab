/* SPDX-License-Identifier: MIT-0
 *
 * test_k1_k12_integration_cpu.cpp — Host CPU integration oracle for Wave 6:
 *   - K1: --prefill-layer-slice 2 (policy, 64-row snapping, <=12 MiB scratch cap,
 *         decode-first state machine, residual stashing, mid-slice abort rewind)
 *   - K12: PRO-KV pre-RoPE mean removal + KeepL0 FP16 first-KV-layer keys
 *
 * Exercises arcane/include/runtime/prefill_slice_scheduler.hpp and
 * arcane/include/runtime/pro_kv_keepl0.hpp directly. Pure C++17, zero SYCL/L0.
 */

#include "prefill_slice_scheduler.hpp"
#include "pro_kv_keepl0.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* label) {
    if (cond) {
        ++g_pass;
        std::printf("  [PASS] %s\n", label);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", label);
    }
}

uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
uint64_t xorshift64() {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return x;
}
double rand_uniform() {
    return static_cast<double>(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
}
double rand_normal() {
    double u1 = std::max(rand_uniform(), 1e-12);
    double u2 = rand_uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

bool ranges_disjoint(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a_bytes == 0 || b_bytes == 0) return true;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    if (pa > std::numeric_limits<uintptr_t>::max() - a_bytes) return false;
    if (pb > std::numeric_limits<uintptr_t>::max() - b_bytes) return false;
    return (pa + a_bytes <= pb) || (pb + b_bytes <= pa);
}

// =========================================================================
// PART 1: K1 — --prefill-layer-slice 2 Policy, Scratch, Stashing & Scheduler
// =========================================================================
namespace k1 {

using namespace b70::prefill_slice;

struct ToyModel {
    int L = 10;
    int H = 64;
    int KV_H = 2;
    int HD = 32;
    int max_ctx = 256;
    int swa_window = 0;
    int swa_cap = 0;
    bool has_gdn = false;
    int c_hc = 1;

    std::vector<float> emb;
    std::vector<std::vector<float>> wq, wk, wv, wo, w1, w2;
    std::vector<float> lm_head;
    int V = 128;

    explicit ToyModel(int layers, int hidden, int kvh, int hd, int ctx,
                      int swa_win = 0, bool gdn = false, int hc = 1)
        : L(layers), H(hidden), KV_H(kvh), HD(hd), max_ctx(ctx),
          swa_window(swa_win), swa_cap(swa_win > 0 ? swa_win + 32 : ctx),
          has_gdn(gdn), c_hc(hc) {
        auto fill = [](std::vector<float>& v, size_t n, double scale) {
            v.resize(n);
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<float>(rand_normal() * scale);
        };
        fill(emb, static_cast<size_t>(V) * H, 0.25);
        fill(lm_head, static_cast<size_t>(V) * H, 0.2);
        const int kv_dim = KV_H * HD;
        wq.resize(L); wk.resize(L); wv.resize(L); wo.resize(L); w1.resize(L); w2.resize(L);
        for (int l = 0; l < L; ++l) {
            fill(wq[l], static_cast<size_t>(kv_dim) * H, 0.12);
            fill(wk[l], static_cast<size_t>(kv_dim) * H, 0.12);
            fill(wv[l], static_cast<size_t>(kv_dim) * H, 0.12);
            fill(wo[l], static_cast<size_t>(H) * kv_dim, 0.12);
            fill(w1[l], static_cast<size_t>(H) * H, 0.08);
            fill(w2[l], static_cast<size_t>(H) * H, 0.08);
        }
    }

    int kv_rows() const { return swa_window > 0 ? swa_cap : max_ctx; }
    int kv_dim() const { return KV_H * HD; }
};

struct SlotState {
    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;
    std::vector<float> gdn_state;
    std::vector<float> gdn_ckpt;
    std::vector<float> swa_tail_backup;
    uint32_t swa_head = 0;
    uint32_t committed_pos = 0;
    uint32_t kv_blocks = 0;
    bool valid = true;

    void init(const ToyModel& m) {
        const size_t n = static_cast<size_t>(m.kv_rows()) * m.kv_dim();
        k_cache.assign(m.L, std::vector<float>(n, 0.0f));
        v_cache.assign(m.L, std::vector<float>(n, 0.0f));
        gdn_state.assign(static_cast<size_t>(m.L) * m.H, 0.0f);
        gdn_ckpt.clear();
        swa_tail_backup.clear();
        swa_head = 0;
        committed_pos = 0;
        kv_blocks = 0;
        valid = true;
    }
};

struct TransientScratch {
    std::vector<float> d_x;
    std::vector<float> d_norm;
    std::vector<float> d_q, d_k, d_v, d_attn;
    std::vector<float> d_ffn;

    void resize(int max_rows, const ToyModel& m) {
        d_x.resize(static_cast<size_t>(max_rows) * m.c_hc * m.H);
        d_norm.resize(static_cast<size_t>(max_rows) * m.H);
        d_q.resize(static_cast<size_t>(max_rows) * m.kv_dim());
        d_k.resize(static_cast<size_t>(max_rows) * m.kv_dim());
        d_v.resize(static_cast<size_t>(max_rows) * m.kv_dim());
        d_attn.resize(static_cast<size_t>(max_rows) * m.kv_dim());
        d_ffn.resize(static_cast<size_t>(max_rows) * m.H);
    }
    void poison_nan() {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        for (auto* v : {&d_x, &d_norm, &d_q, &d_k, &d_v, &d_attn, &d_ffn}) {
            std::fill(v->begin(), v->end(), qnan);
        }
    }
};

void rmsnorm_row(const float* in, float* out, int H) {
    float ss = 0.0f;
    for (int i = 0; i < H; ++i) ss += in[i] * in[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(H) + 1e-5f);
    for (int i = 0; i < H; ++i) out[i] = in[i] * inv;
}

void matvec(const float* w, const float* x, float* y, int N, int K) {
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        const float* wr = w + static_cast<size_t>(n) * K;
        for (int k = 0; k < K; ++k) acc += wr[k] * x[k];
        y[n] = acc;
    }
}

void embed_rows(const ToyModel& m, const int32_t* toks, const uint32_t* mask, int M, float* h_out) {
    for (int r = 0; r < M; ++r) {
        const int32_t tok = (mask && mask[r] == 0) ? 0 : toks[r];
        const float* src = m.emb.data() + static_cast<size_t>(tok) * m.H;
        for (int s = 0; s < m.c_hc; ++s) {
            float* dst = h_out + (static_cast<size_t>(r) * m.c_hc + s) * m.H;
            for (int d = 0; d < m.H; ++d) {
                dst[d] = src[d] * (1.0f + 0.05f * static_cast<float>(s));
            }
        }
    }
}

void forward_layers_range(const ToyModel& m, SlotState& slot, TransientScratch& tr,
                          float* h_res, const int32_t* positions, const uint32_t* mask,
                          int M, int l_start, int l_end) {
    const int kv_dim = m.kv_dim();
    const int kv_rows = m.kv_rows();
    const float scale = 1.0f / std::sqrt(static_cast<float>(m.HD));
    const size_t h_elems = static_cast<size_t>(M) * m.c_hc * m.H;

    std::memcpy(tr.d_x.data(), h_res, h_elems * sizeof(float));

    for (int l = l_start; l < l_end; ++l) {
        for (int r = 0; r < M; ++r) {
            if (mask && mask[r] == 0u) continue;
            const int pos = positions[r];
            float* xr = tr.d_x.data() + static_cast<size_t>(r) * m.c_hc * m.H;
            rmsnorm_row(xr, tr.d_norm.data(), m.H);

            matvec(m.wq[l].data(), tr.d_norm.data(), tr.d_q.data(), kv_dim, m.H);
            matvec(m.wk[l].data(), tr.d_norm.data(), tr.d_k.data(), kv_dim, m.H);
            matvec(m.wv[l].data(), tr.d_norm.data(), tr.d_v.data(), kv_dim, m.H);

            const int dst_row = (m.swa_window > 0) ? (pos % kv_rows) : pos;
            std::memcpy(slot.k_cache[l].data() + static_cast<size_t>(dst_row) * kv_dim,
                        tr.d_k.data(), static_cast<size_t>(kv_dim) * sizeof(float));
            std::memcpy(slot.v_cache[l].data() + static_cast<size_t>(dst_row) * kv_dim,
                        tr.d_v.data(), static_cast<size_t>(kv_dim) * sizeof(float));

            const int first_t = (m.swa_window > 0 && pos + 1 > m.swa_window) ? (pos + 1 - m.swa_window) : 0;
            for (int h = 0; h < m.KV_H; ++h) {
                const float* qh = tr.d_q.data() + h * m.HD;
                float* ah = tr.d_attn.data() + h * m.HD;
                std::fill(ah, ah + m.HD, 0.0f);
                float m_run = -std::numeric_limits<float>::infinity();
                float l_run = 0.0f;
                for (int t = first_t; t <= pos; ++t) {
                    const int trow = (m.swa_window > 0) ? (t % kv_rows) : t;
                    const float* kt = slot.k_cache[l].data() + static_cast<size_t>(trow) * kv_dim + h * m.HD;
                    const float* vt = slot.v_cache[l].data() + static_cast<size_t>(trow) * kv_dim + h * m.HD;
                    float dot = 0.0f;
                    for (int d = 0; d < m.HD; ++d) dot += qh[d] * kt[d];
                    const float s = dot * scale;
                    const float m_new = std::max(m_run, s);
                    const float alpha = (l_run > 0.0f) ? std::exp(m_run - m_new) : 0.0f;
                    const float p = std::exp(s - m_new);
                    l_run = l_run * alpha + p;
                    for (int d = 0; d < m.HD; ++d) ah[d] = ah[d] * alpha + p * vt[d];
                    m_run = m_new;
                }
                const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                for (int d = 0; d < m.HD; ++d) ah[d] *= inv_l;
            }

            matvec(m.wo[l].data(), tr.d_attn.data(), tr.d_ffn.data(), m.H, kv_dim);
            if (m.has_gdn) {
                float* gs = slot.gdn_state.data() + static_cast<size_t>(l) * m.H;
                for (int d = 0; d < m.H; ++d) {
                    gs[d] = 0.9f * gs[d] + 0.1f * tr.d_norm[d];
                    tr.d_ffn[d] += 0.25f * gs[d];
                }
            }
            for (int s = 0; s < m.c_hc; ++s) {
                float* xs = xr + static_cast<size_t>(s) * m.H;
                for (int d = 0; d < m.H; ++d) xs[d] += tr.d_ffn[d];
            }

            rmsnorm_row(xr, tr.d_norm.data(), m.H);
            matvec(m.w1[l].data(), tr.d_norm.data(), tr.d_ffn.data(), m.H, m.H);
            for (int d = 0; d < m.H; ++d) {
                const float v = tr.d_ffn[d];
                tr.d_ffn[d] = v / (1.0f + std::exp(-v));
            }
            matvec(m.w2[l].data(), tr.d_ffn.data(), tr.d_norm.data(), m.H, m.H);
            for (int s = 0; s < m.c_hc; ++s) {
                float* xs = xr + static_cast<size_t>(s) * m.H;
                const float w_s = 1.0f - 0.03f * static_cast<float>(s);
                for (int d = 0; d < m.H; ++d) xs[d] += w_s * tr.d_norm[d];
            }
        }
    }

    std::memcpy(h_res, tr.d_x.data(), h_elems * sizeof(float));
}

int32_t sample_logits_argmax(const ToyModel& m, const float* h_last, std::vector<float>& logits_out) {
    logits_out.resize(m.V);
    std::vector<float> normed(m.H);
    rmsnorm_row(h_last, normed.data(), m.H);
    matvec(m.lm_head.data(), normed.data(), logits_out.data(), m.V, m.H);
    int32_t best = 0;
    for (int v = 1; v < m.V; ++v) {
        if (logits_out[v] > logits_out[best]) best = v;
    }
    return best;
}

bool vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Scheduler driving header PrefillSliceController + release_uncommitted_blocks.
struct SimScheduler {
    static constexpr uint32_t kBlockTokens = 16u;
    const ToyModel& m;
    std::vector<SlotState> slots;
    TransientScratch tr;
    uint32_t kv_used_blocks = 0;
    std::unordered_set<uint64_t> prefix_cache_nonces;
    uint32_t drain_before_imm_append = 0;
    uint32_t bcs_pending_count = 0;

    std::vector<float> h_residual;
    std::vector<int32_t> d_token_ids;
    std::vector<int32_t> d_positions;
    std::vector<uint32_t> d_pos_mask;

    PrefillSliceController ctl;
    uint64_t req_id = 0;
    uint64_t req_nonce = 0;
    uint32_t prefill_slot = UINT32_MAX;
    std::vector<std::string> trace;

    int32_t last_prefill_tok = -1;
    bool fail_slice_after_first_layer = false; // test fault injection: stop slice after layer 0

    SimScheduler(const ToyModel& model, int n_slots, int max_tau_p) : m(model) {
        slots.resize(n_slots);
        for (auto& s : slots) s.init(m);
        tr.resize(max_tau_p, m);
        h_residual.assign(static_cast<size_t>(max_tau_p) * m.c_hc * m.H, 0.0f);
        d_token_ids.assign(max_tau_p, 0);
        d_positions.assign(max_tau_p, 0);
        d_pos_mask.assign(max_tau_p, 0u);
        // Configure controller with actual allocated scratch token-row capacity.
        if (!ctl.configure_scratch({static_cast<size_t>(max_tau_p), static_cast<size_t>(m.c_hc),
                                    static_cast<size_t>(m.H), 4u, 0u, 2u})) {
            throw std::runtime_error("SimScheduler: configure_scratch failed");
        }
        ctl.max_tau_p_capacity = static_cast<uint32_t>(max_tau_p);
        trace.reserve(1024);
    }

    static uint32_t blocks_for(uint32_t n_toks) {
        return (n_toks + kBlockTokens - 1u) / kBlockTokens;
    }

    uint32_t sum_slot_blocks() const noexcept {
        uint32_t total = 0;
        for (const SlotState& s : slots) total += s.kv_blocks;
        return total;
    }

    bool begin_prefill(uint64_t id, uint64_t nonce, uint32_t slot, const std::vector<int32_t>& toks,
                       uint32_t start_pos, uint32_t tile_pad, bool save_gdn_ckpt) {
        if (slot >= slots.size() || toks.empty() ||
            toks.size() > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
            return false;
        }
        if (m.swa_window == 0 &&
            static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(toks.size()) >
                static_cast<uint64_t>(m.kv_rows())) {
            return false;
        }
        // Validate capacity/state on controller FIRST: never clobber req_id/nonce/slot on reject.
        if (!ctl.begin(start_pos, static_cast<uint32_t>(toks.size()), tile_pad,
                       slots[slot].swa_head, slots[slot].kv_blocks, save_gdn_ckpt, m.has_gdn)) {
            return false;
        }

        req_id = id;
        req_nonce = nonce;
        prefill_slot = slot;

        SlotState& st = slots[slot];
        st.valid = true;
        if (ctl.wm.has_gdn_ckpt) st.gdn_ckpt = st.gdn_state;
        if (m.swa_window > 0) {
            st.swa_tail_backup.clear();
            for (int l = 0; l < m.L; ++l) {
                st.swa_tail_backup.insert(st.swa_tail_backup.end(),
                                          st.k_cache[l].begin(), st.k_cache[l].end());
                st.swa_tail_backup.insert(st.swa_tail_backup.end(),
                                          st.v_cache[l].begin(), st.v_cache[l].end());
            }
        }

        const uint32_t new_blocks = blocks_for(ctl.wm.staging_pos);
        if (new_blocks > st.kv_blocks) {
            kv_used_blocks += (new_blocks - st.kv_blocks);
            st.kv_blocks = new_blocks;
        }

        for (uint32_t i = 0; i < ctl.tau_p; ++i) {
            d_token_ids[i] = (i < ctl.valid_toks) ? toks[i] : 0;
            d_positions[i] = static_cast<int32_t>(start_pos + i);
            d_pos_mask[i] = (i < ctl.valid_toks) ? 1u : 0u;
        }
        embed_rows(m, d_token_ids.data(), d_pos_mask.data(), static_cast<int>(ctl.tau_p), h_residual.data());
        return true;
    }

    void abort_prefill() {
        ctl.phase = Phase::Aborting;
        bcs_pending_count = 0;
        SlotState& st = slots[prefill_slot];
        release_uncommitted_blocks(st.kv_blocks, kv_used_blocks, ctl.wm.alloc_blocks_pre);
        st.swa_head = ctl.wm.swa_head_commit;
        if (m.swa_window > 0 && !st.swa_tail_backup.empty()) {
            const size_t plane = static_cast<size_t>(m.kv_rows()) * m.kv_dim();
            size_t off = 0;
            for (int l = 0; l < m.L; ++l) {
                std::memcpy(st.k_cache[l].data(), st.swa_tail_backup.data() + off, plane * sizeof(float));
                off += plane;
                std::memcpy(st.v_cache[l].data(), st.swa_tail_backup.data() + off, plane * sizeof(float));
                off += plane;
            }
            st.swa_tail_backup.clear();
        }
        if (ctl.wm.gdn_dirty) {
            if (ctl.wm.has_gdn_ckpt) {
                st.gdn_state = st.gdn_ckpt;
                st.valid = true;
            } else if (m.has_gdn) {
                // Recurrent GDN state is unrecoverable without checkpoint: invalidate the
                // slot's committed context and debit its remaining committed blocks so
                // aggregate pool accounting stays exact (kv_used_blocks == sum slot blocks).
                kv_used_blocks = (kv_used_blocks >= st.kv_blocks) ? (kv_used_blocks - st.kv_blocks) : 0u;
                st.init(m);
            }
        }
        prefill_slot = UINT32_MAX;
        req_id = 0;
        req_nonce = 0;
        ctl.finish_abort();
    }

    bool tick(const std::vector<uint32_t>& decode_slots, std::vector<int32_t>& decode_toks_in,
              std::vector<int32_t>& decode_toks_out, int cli_k, uint32_t ctx_len, bool poison_between) {
        if (ctl.poll_abort_before_decode()) {
            abort_prefill();
            trace.push_back("A");
        }
        // PRIORITY 1: Decode FIRST
        decode_toks_out.clear();
        if (!decode_slots.empty()) {
            for (uint32_t ds : decode_slots) {
                if (ctl.phase == Phase::MidLayers && ds == prefill_slot) return false;
            }
            for (size_t i = 0; i < decode_slots.size(); ++i) {
                SlotState& st = slots[decode_slots[i]];
                const int32_t pos = static_cast<int32_t>(st.committed_pos);
                const uint32_t new_b = blocks_for(st.committed_pos + 1u);
                if (new_b > st.kv_blocks) {
                    kv_used_blocks += (new_b - st.kv_blocks);
                    st.kv_blocks = new_b;
                }
                const uint32_t mask1 = 1u;
                embed_rows(m, &decode_toks_in[i], &mask1, 1, tr.d_x.data());
                std::vector<float> tmp_h(tr.d_x.begin(), tr.d_x.begin() + static_cast<ptrdiff_t>(m.c_hc * m.H));
                forward_layers_range(m, st, tr, tmp_h.data(), &pos, &mask1, 1, 0, m.L);
                std::vector<float> logits;
                const int32_t next_t = sample_logits_argmax(m, tmp_h.data(), logits);
                decode_toks_out.push_back(next_t);
                st.committed_pos += 1u;
                st.swa_head = (m.swa_window > 0) ? ((st.committed_pos) % m.swa_cap) : st.committed_pos;
            }
            trace.push_back("D");
        }

        // PRIORITY 2: One prefill slice [l_start, l_end)
        if (ctl.phase == Phase::MidLayers) {
            if (ctl.cancel_req) {
                abort_prefill();
                trace.push_back("A");
                return true;
            }
            if (poison_between) tr.poison_nan();
            const SliceStepPlan plan = ctl.plan_slice_after_decode(
                static_cast<uint32_t>(m.L), cli_k, decode_slots.size(), ctx_len, true, m.has_gdn);
            if (!plan.run_slice) return true;
            if (!ctl.begin_slice_execution()) return false;
            if (fail_slice_after_first_layer) {
                // Inject failure after first recurrent layer's state write: NO ack follows.
                forward_layers_range(m, slots[prefill_slot], tr, h_residual.data(),
                                     d_positions.data(), d_pos_mask.data(),
                                     static_cast<int>(ctl.tau_p),
                                     static_cast<int>(plan.l_start), static_cast<int>(plan.l_start + 1));
                return false;
            }
            forward_layers_range(m, slots[prefill_slot], tr, h_residual.data(),
                                 d_positions.data(), d_pos_mask.data(),
                                 static_cast<int>(ctl.tau_p),
                                 static_cast<int>(plan.l_start), static_cast<int>(plan.l_end));
            if (!ctl.ack_slice_executed()) return false;
            // Record trace after ack (never between GPU execution and acknowledgement).
            trace.push_back("P" + std::to_string(plan.l_end - plan.l_start));

            if (plan.last_slice) {
                SlotState& st = slots[prefill_slot];
                const float* last_h = h_residual.data() + static_cast<size_t>(ctl.valid_toks - 1u) * m.c_hc * m.H;
                std::vector<float> logits;
                last_prefill_tok = sample_logits_argmax(m, last_h, logits);
                st.committed_pos = ctl.wm.staging_pos;
                st.swa_head = (m.swa_window > 0) ? (ctl.wm.staging_pos % m.swa_cap) : ctl.wm.staging_pos;
                st.swa_tail_backup.clear();
                if (!ctl.complete_prefill()) return false;
                prefix_cache_nonces.insert(req_nonce);
                prefill_slot = UINT32_MAX;
            }
        }
        return true;
    }
};

void run_tests() {
    std::printf("\n[K1] --prefill-layer-slice 2 Policy, Scratch (<=12 MiB), Stash Equivalence & Abort Fuzz\n");

    check(select_prefill_layer_slice(-1, 0, 16384, true) == 0u &&
          select_prefill_layer_slice(-1, 2, 2048, true) == 4u &&
          select_prefill_layer_slice(-1, 2, 4096, true) == 2u &&
          select_prefill_layer_slice(2, 0, 512, true) == 2u &&
          select_prefill_layer_slice(0, 8, 16384, true) == 0u &&
          select_prefill_layer_slice(2, 4, 8192, false) == 0u,
          "select_prefill_layer_slice obeys auto/explicit/arch_slice_safe rules");

    check(snap_chunk_tokens(1000, 12, 512, 4, 4096) == 448u &&
          snap_chunk_tokens(30, 12, 512, 4, 4096) == 30u &&
          snap_chunk_tokens(4096, 0, 512, 0, 16384) == 2048u &&
          snap_chunk_tokens(1000, 600, 512, 4, 4096) == 64u,
          "snap_chunk_tokens snaps to 64-row Xe2 DPAS tile boundary");

    size_t sz = 0;
    bool budget_ok = true;
    budget_ok &= validate_slice_scratch({256, 1, 2560, 4, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({256, 1, 4096, 4, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({256, 1, 5120, 4, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({512, 1, 5120, 2, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({512, 1, 5120, 4, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({256, 1, 8192, 4, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({512, 1, 8192, 2, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({256, 4, 2048, 4, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({512, 4, 2048, 2, 0, 0}, sz);
    budget_ok &= validate_slice_scratch({128, 4, 7168, 2, 0, 0}, sz);
    check(budget_ok, "K1 scratch <= 12 MiB holds for standard & HC models (with tau_p sized per C_hc/dtype)");

    size_t sz_q4_fp32_512 = 0, sz_ds_bf16_512 = 0, sz_70b_fp32_512 = 0, sz_ovf = 0;
    const bool rej_q4 = !validate_slice_scratch({512, 4, 2048, 4, 0, 0}, sz_q4_fp32_512);
    const bool rej_ds = !validate_slice_scratch({512, 4, 7168, 2, 0, 0}, sz_ds_bf16_512);
    const bool rej_70 = !validate_slice_scratch({512, 1, 8192, 4, 0, 0}, sz_70b_fp32_512);
    const bool rej_ovf = !validate_slice_scratch({256, 4, std::numeric_limits<size_t>::max() / 2, 4, 0, 0}, sz_ovf);
    const bool rej_meta_ovf = !validate_slice_scratch({std::numeric_limits<size_t>::max() / 8, 1, 4, 4, 0, 0}, sz_ovf);
    std::printf("    (flagged >12 MiB configs: Qwen4 FP32@512=%.2f MiB, DS-V4.1 BF16@512=%.2f MiB, 70B FP32@512=%.2f MiB)\n",
                sz_q4_fp32_512 / 1048576.0, sz_ds_bf16_512 / 1048576.0, sz_70b_fp32_512 / 1048576.0);
    size_t sz_bypass = 0, sz_small_cap = 0;
    const bool rej_cap_bypass = !validate_slice_scratch({1024, 4, 4096, 4, 0, 0}, sz_bypass,
                                                        1024ull * 1024ull * 1024ull);
    const bool rej_tight_cap = !validate_slice_scratch({256, 1, 2560, 4, 0, 0}, sz_small_cap, 4096u);
    check(rej_q4 && rej_ds && rej_70 && rej_ovf && rej_meta_ovf &&
          rej_cap_bypass && rej_tight_cap && sz_bypass > kMaxSliceScratchBytes,
          "K1 scratch guard fails closed on >12 MiB, overflow, and cap-bypass callers");

    check(snap_chunk_tokens(UINT32_MAX, 0, UINT32_MAX, 4, 16384) == (UINT32_MAX & ~63u) &&
          snap_chunk_tokens(1000, UINT32_MAX, 100, 4, 4096) == 64u &&
          (snap_chunk_tokens(UINT32_MAX, 0, UINT32_MAX, 4, 16384) % 64u) == 0u,
          "snap_chunk_tokens never wraps at UINT32_MAX and stays 64-aligned");

    {
        PrefillSliceController c;
        bool g = true;
        g &= !c.begin(0, 0, 64, 0, 0, false, false);                 // n_valid_toks == 0
        g &= !c.begin(0, UINT32_MAX, 64, 0, 0, false, false);         // tau_p pad overflow
        g &= !c.begin(UINT32_MAX - 10u, 20, 1, 0, 0, false, false);   // start_pos + n overflow
        g &= (c.phase == Phase::Idle && c.tau_p == 0u && c.valid_toks == 0u);
        g &= !c.complete_prefill();                                   // complete on Idle rejected

        c.max_tau_p_capacity = 128u;
        g &= !c.begin(0, 129, 64, 0, 0, false, false);                // tau_p=192 > 128 capacity
        g &= (c.phase == Phase::Idle && c.tau_p == 0u && c.wm.staging_pos == 0u);
        g &= c.begin(0, 128, 64, 5, 3, true, true);                   // tau_p=128 fits
        g &= !c.begin(0, 64, 64, 5, 3, true, true);                   // begin in MidLayers rejected
        g &= (c.tau_p == 128u && c.valid_toks == 128u);
        g &= !c.complete_prefill();                                   // unfinished prefill rejected

        SliceStepPlan p1 = c.plan_slice_after_decode(8, 2, 0, 4096, true, true);
        g &= p1.run_slice && p1.l_start == 0u && p1.l_end == 2u && !p1.last_slice;
        g &= (c.next_layer == 0u && !c.wm.gdn_dirty && c.progress_layers.empty()); // pure plan before begin
        g &= !c.ack_slice_executed();                                 // ack before begin_slice_execution rejected
        g &= c.begin_slice_execution() && c.wm.gdn_dirty && c.next_layer == 0u; // dirty marked pre-execution
        g &= !c.begin_slice_execution();                              // double begin_execution rejected
        SliceStepPlan p_dup = c.plan_slice_after_decode(8, 2, 0, 4096, true, true);
        g &= !p_dup.run_slice;                                        // no unacked double-plan
        g &= c.ack_slice_executed() && c.next_layer == 2u && c.wm.gdn_dirty &&
             (c.progress_layers == std::vector<uint32_t>{2u});
        g &= !c.ack_slice_executed();                                 // double ack rejected
        // Model identity bound: mismatched num_layers or has_gdn rejected without state mutation.
        g &= !c.plan_slice_after_decode(9, 2, 0, 4096, true, true).run_slice;
        g &= !c.plan_slice_after_decode(8, 2, 0, 4096, true, false).run_slice;
        g &= (c.next_layer == 2u && c.wm.gdn_dirty && c.progress_layers == std::vector<uint32_t>{2u});
        g &= !c.complete_prefill();                                   // partial 2/8 layers unfinished
        c.request_cancel();
        g &= !c.complete_prefill();                                   // cancelled work never committed
        c.finish_abort();
        g &= (c.phase == Phase::Idle && !c.cancel_req && c.next_layer == 0u &&
              c.valid_toks == 0u && c.tau_p == 0u);

        // Full 4-slice prefill with ack -> complete_prefill succeeds and resets fields.
        c.max_tau_p_capacity = 0;
        g &= c.begin(100, 128, 64, 0, 0, false, false) && c.wm.staging_pos == 228u;
        for (int s = 0; s < 4; ++s) {
            SliceStepPlan p = c.plan_slice_after_decode(8, 2, 0, 4096, true, false);
            g &= p.run_slice && (p.last_slice == (s == 3));
            g &= c.begin_slice_execution() && c.ack_slice_executed();
        }
        g &= c.complete_prefill();
        g &= (c.phase == Phase::Idle && c.wm.committed_pos == 228u && c.next_layer == 0u &&
              c.valid_toks == 0u && c.tau_p == 0u && !c.cancel_req);

        // configure_scratch enforces hard cap and row capacity.
        g &= !c.configure_scratch({1024, 4, 4096, 4, 0, 0}); // >12 MiB rejected even on configure
        g &= c.configure_scratch({256, 1, 2560, 4, 0, 0}) && c.max_tau_p_capacity == 256u;
        g &= !c.begin(0, 300, 64, 0, 0, false, false);      // tau_p=320 > configured 256 capacity
        check(g, "PrefillSliceController overflow/phase/capacity guards, pure plan+ack, commit hygiene");
    }

    // Integration capacity guard (P1-3 + P2-10): 129 tokens padded to 192 > 128 allocated rows
    // must be rejected BEFORE touching req_id, req_nonce or prefill_slot.
    {
        ToyModel m_cap(8, 48, 2, 24, 256, 0, true, 1);
        SimScheduler cap_s(m_cap, 2, 128);
        std::vector<int32_t> p129(129, 7);
        bool cap_ok = (cap_s.ctl.max_tau_p_capacity == 128u);
        cap_ok &= !cap_s.begin_prefill(99, 999, 0, p129, 0, 64, true); // tile-padded tau = 192 > 128
        cap_ok &= (cap_s.req_id == 0u && cap_s.req_nonce == 0u && cap_s.prefill_slot == UINT32_MAX);
        cap_ok &= (cap_s.ctl.phase == Phase::Idle && cap_s.ctl.tau_p == 0u && cap_s.kv_used_blocks == 0u);
        cap_ok &= (cap_s.slots[0].kv_blocks == 0u && cap_s.slots[0].swa_tail_backup.empty());
        cap_ok &= !cap_s.begin_prefill(98, 998, 0, p129, 0, 1, true);  // unaligned tau = 129 > 128
        cap_ok &= (cap_s.req_id == 0u && cap_s.req_nonce == 0u && cap_s.prefill_slot == UINT32_MAX);
        // Also must not clobber an in-flight request's identity on a rejected second begin.
        std::vector<int32_t> p128(128, 3);
        cap_ok &= cap_s.begin_prefill(10, 1010, 1, p128, 0, 64, true);
        cap_ok &= !cap_s.begin_prefill(99, 999, 0, p129, 0, 64, true);
        cap_ok &= (cap_s.req_id == 10u && cap_s.req_nonce == 1010u && cap_s.prefill_slot == 1u &&
                   cap_s.ctl.phase == Phase::MidLayers);
        cap_s.abort_prefill();
        cap_ok &= (cap_s.kv_used_blocks == cap_s.sum_slot_blocks() && cap_s.ctl.phase == Phase::Idle);
        check(cap_ok, "SimScheduler 129/128 capacity reject (tau 192 or 129) leaves req identity & pool untouched");
    }

    // Model identity binding at controller level: has_gdn from begin(), num_layers from first plan.
    {
        PrefillSliceController mc;
        bool mok = mc.begin(0, 32, 64, 0, 0, true, true); // binds has_gdn = true
        SliceStepPlan mp = mc.plan_slice_after_decode(8, 2, 0, 4096, true, true); // binds num_layers = 8
        mok &= mok && mp.run_slice;
        mok &= mc.begin_slice_execution() && mc.ack_slice_executed(); // next_layer = 2
        // Inconsistent subsequent num_layers (9) and has_gdn (false) are both rejected.
        mok &= !mc.plan_slice_after_decode(9, 2, 0, 4096, true, true).run_slice;
        mok &= !mc.plan_slice_after_decode(8, 2, 0, 4096, true, false).run_slice;
        mok &= (mc.next_layer == 2u && mc.wm.gdn_dirty && mc.progress_layers.size() == 1u);
        // Consistent plan still proceeds and progresses monotonically.
        mp = mc.plan_slice_after_decode(8, 2, 0, 4096, true, true);
        mok &= mp.run_slice && mp.l_start == 2u && mc.begin_slice_execution() && mc.ack_slice_executed() &&
               mc.next_layer == 4u;
        mc.request_cancel();
        mc.finish_abort();
        check(mok, "PrefillSliceController binds num_layers/has_gdn and rejects inconsistent args without state loss");
    }

    // Failed slice execution AFTER first recurrent write: begin_slice_execution already set
    // gdn_dirty=true, next_layer was NOT advanced, abort restores checkpoint (or invalidates).
    {
        ToyModel m_fail_gdn(8, 48, 2, 24, 256, 0, true, 1);
        std::vector<int32_t> prompt(77);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>((i * 11 + 3) % 128);
        std::vector<uint32_t> none_s;
        std::vector<int32_t> none_t, dummy_o;

        for (int use_ckpt = 0; use_ckpt < 2; ++use_ckpt) {
            SimScheduler fs(m_fail_gdn, 2, 128);
            SlotState& st0 = fs.slots[0];
            for (size_t i = 0; i < st0.gdn_state.size(); ++i) {
                st0.gdn_state[i] = 0.25f + 0.01f * static_cast<float>(i % 17);
            }
            const auto pre_gdn = st0.gdn_state;
            bool fok = fs.begin_prefill(5, 555ULL + static_cast<uint64_t>(use_ckpt), 0, prompt, 0, 64, use_ckpt == 1);
            fok &= (fs.ctl.wm.has_gdn_ckpt == (use_ckpt == 1));
            fs.fail_slice_after_first_layer = true;
            const bool tick_ok = fs.tick(none_s, none_t, dummy_o, 2, 4096, false);
            fok &= !tick_ok; // slice failed mid-execution
            fok &= (fs.ctl.wm.gdn_dirty && fs.ctl.next_layer == 0u && fs.ctl.progress_layers.empty());
            fok &= !vec_bit_equal(st0.gdn_state, pre_gdn); // recurrent state WAS modified by partial write
            fs.abort_prefill();
            fok &= (fs.ctl.phase == Phase::Idle && !fs.ctl.wm.gdn_dirty && fs.prefill_slot == UINT32_MAX);
            fok &= (fs.kv_used_blocks == fs.sum_slot_blocks() && fs.prefix_cache_nonces.empty());
            if (use_ckpt == 1) {
                fok &= vec_bit_equal(st0.gdn_state, pre_gdn); // checkpoint restored exactly
            } else {
                const std::vector<float> zero_gdn(st0.gdn_state.size(), 0.0f);
                fok &= (st0.committed_pos == 0u && st0.kv_blocks == 0u) && vec_bit_equal(st0.gdn_state, zero_gdn);
            }
            check(fok, use_ckpt == 1
                       ? "Mid-slice fault after 1st recurrent write: gdn_dirty set, abort restores GDN checkpoint"
                       : "Mid-slice fault after 1st recurrent write: gdn_dirty set, abort invalidates no-ckpt slot");
        }
    }

    auto check_slice_equiv = [&](const ToyModel& m, const std::vector<int32_t>& prompt, int slice_k, const char* label) {
        SimScheduler ref(m, 1, 128);
        SimScheduler slc(m, 1, 128);
        std::vector<int32_t> empty_tok;
        std::vector<uint32_t> empty_slots;
        std::vector<int32_t> dummy_out;

        bool eq = ref.begin_prefill(1, 111, 0, prompt, 0, 64, false);
        eq &= ref.tick(empty_slots, empty_tok, dummy_out, 0, 4096, false);

        eq &= slc.begin_prefill(2, 222, 0, prompt, 0, 64, false);
        while (slc.ctl.phase == Phase::MidLayers) {
            eq &= slc.tick(empty_slots, empty_tok, dummy_out, slice_k, 4096, true);
        }

        eq &= (ref.last_prefill_tok == slc.last_prefill_tok) &&
              vec_bit_equal(ref.h_residual, slc.h_residual) &&
              vec_bit_equal(ref.slots[0].gdn_state, slc.slots[0].gdn_state);
        for (int l = 0; l < m.L; ++l) {
            eq &= vec_bit_equal(ref.slots[0].k_cache[l], slc.slots[0].k_cache[l]);
            eq &= vec_bit_equal(ref.slots[0].v_cache[l], slc.slots[0].v_cache[l]);
        }
        check(eq, label);
    };

    std::vector<int32_t> prompt_77(77);
    for (size_t i = 0; i < prompt_77.size(); ++i) prompt_77[i] = static_cast<int32_t>((i * 17 + 5) % 128);

    ToyModel m_full(10, 64, 2, 32, 256, 0, false, 1);
    ToyModel m_odd(9, 64, 2, 32, 256, 0, false, 1);
    ToyModel m_hc4(8, 32, 2, 16, 256, 0, false, 4);
    ToyModel m_swa(8, 48, 2, 24, 256, 32, false, 1);
    ToyModel m_gdn(8, 48, 2, 24, 256, 0, true, 1);

    check_slice_equiv(m_full, prompt_77, 2, "slice=2 vs full prefill bit-exact (L=10, 77 tok / tau_p=128 pad, NaN-poisoned scratch)");
    check_slice_equiv(m_odd,  prompt_77, 2, "slice=2 vs full prefill bit-exact (odd L=9 tail slice [8,9))");
    check_slice_equiv(m_full, prompt_77, 1, "slice=1 vs full prefill bit-exact (L=10, 10 slices)");
    check_slice_equiv(m_full, prompt_77, 3, "slice=3 vs full prefill bit-exact (L=10, ragged final slice)");
    check_slice_equiv(m_hc4,  prompt_77, 2, "slice=2 vs full prefill bit-exact (C_hc=4 hyper-connected residual stash)");
    check_slice_equiv(m_swa,  prompt_77, 2, "slice=2 vs full prefill bit-exact (SWA ring cap=64, wrapped window=32)");
    check_slice_equiv(m_gdn,  prompt_77, 2, "slice=2 vs full prefill bit-exact (GDN-style recurrent state)");

    SimScheduler alias_chk(m_full, 2, 128);
    const bool disjoint =
        ranges_disjoint(alias_chk.h_residual.data(), alias_chk.h_residual.size() * sizeof(float),
                        alias_chk.tr.d_x.data(), alias_chk.tr.d_x.size() * sizeof(float)) &&
        ranges_disjoint(alias_chk.h_residual.data(), alias_chk.h_residual.size() * sizeof(float),
                        alias_chk.d_token_ids.data(), alias_chk.d_token_ids.size() * sizeof(int32_t)) &&
        ranges_disjoint(alias_chk.d_token_ids.data(), alias_chk.d_token_ids.size() * sizeof(int32_t),
                        alias_chk.d_positions.data(), alias_chk.d_positions.size() * sizeof(int32_t));
    check(disjoint, "K1 stash buffers (h_residual/ids/pos) strictly non-aliased with decode scratch");

    const int n_dec = 4;
    const int dec_steps = 16;
    std::vector<std::vector<int32_t>> solo_toks(n_dec), inter_toks(n_dec);
    std::vector<int32_t> seed_toks = {3, 19, 41, 73};

    for (int s = 0; s < n_dec; ++s) {
        SimScheduler solo(m_full, 1, 128);
        std::vector<uint32_t> ds = {0};
        std::vector<int32_t> cur = {seed_toks[s]}, out;
        for (int step = 0; step < dec_steps; ++step) {
            solo.tick(ds, cur, out, 0, 4096, false);
            solo_toks[s].push_back(out[0]);
            cur[0] = out[0];
        }
    }

    SimScheduler sched(m_full, 5, 128);
    std::vector<uint32_t> dslots = {0, 1, 2, 3};
    std::vector<int32_t> cur = seed_toks, out;
    bool disjoint_ok = sched.begin_prefill(100, 0xABCDULL, 4, prompt_77, 0, 64, false);
    bool order_ok = true;
    int max_p_layers_per_tick = 0;
    uint32_t p_slice_count = 0;

    for (int step = 0; step < dec_steps; ++step) {
        const size_t t_before = sched.trace.size();
        disjoint_ok &= sched.tick(dslots, cur, out, 2, 4096, true);
        for (int s = 0; s < n_dec; ++s) {
            inter_toks[s].push_back(out[s]);
            cur[s] = out[s];
        }
        if (sched.trace.size() >= t_before + 2) {
            if (sched.trace[t_before] != "D" || sched.trace[t_before + 1][0] != 'P') order_ok = false;
            const int layers_this_slice = std::atoi(sched.trace[t_before + 1].c_str() + 1);
            max_p_layers_per_tick = std::max(max_p_layers_per_tick, layers_this_slice);
            ++p_slice_count;
        }
    }
    bool all_dec_exact = true;
    for (int s = 0; s < n_dec; ++s) all_dec_exact &= (solo_toks[s] == inter_toks[s]);
    check(disjoint_ok && order_ok && max_p_layers_per_tick == 2 && p_slice_count == 5 &&
          sched.ctl.phase == Phase::Idle &&
          sched.ctl.progress_layers == std::vector<uint32_t>({2, 4, 6, 8, 10}),
          "decode-first ordering, max_slice=2 (5x burst cut vs L=10), monotonic progress & disjoint slot");
    check(all_dec_exact, "S0..S3 interleaved decode tokens bit-exact vs uncontested solo baselines");

    auto run_abort_fuzz = [&](const ToyModel& model, bool with_gdn_ckpt, const char* label) {
        SimScheduler fz(model, 5, 128);
        std::vector<uint32_t> act_slots = {0, 1, 2, 3};
        std::vector<int32_t> c = seed_toks, o;
        bool ok = true;
        for (int i = 0; i < 2; ++i) {
            ok &= fz.tick(act_slots, c, o, 2, 4096, false);
            c = o;
        }
        // Seed a NONEMPTY committed prefix (37 tokens) on slot 4 before fuzzing.
        std::vector<int32_t> seed_prefix(37);
        for (size_t i = 0; i < seed_prefix.size(); ++i) {
            seed_prefix[i] = static_cast<int32_t>((i * 13 + 7) % 128);
        }
        std::vector<int32_t> slot4_committed = seed_prefix;
        ok &= fz.begin_prefill(7, 777ULL, 4, seed_prefix, 0, 64, with_gdn_ckpt);
        while (fz.ctl.phase == Phase::MidLayers) {
            ok &= fz.tick(act_slots, c, o, 2, 4096, true);
            c = o;
        }
        ok &= (fz.slots[4].committed_pos == 37u && fz.slots[4].kv_blocks > 0u);

        const size_t kv_dim = static_cast<size_t>(model.kv_dim());
        for (int iter = 0; iter < 50; ++iter) {
            SlotState& s4 = fz.slots[4];
            const uint32_t pre_pos = s4.committed_pos; // nonzero restored prefix, resumed directly
            const uint32_t pre_blocks = s4.kv_blocks;
            const uint32_t pre_swa_head = s4.swa_head;
            const auto pre_k = s4.k_cache;
            const auto pre_v = s4.v_cache;
            const auto pre_gdn = s4.gdn_state;

            const uint64_t nonce = 0xDEAD0000ULL + static_cast<uint64_t>(iter);
            ok &= fz.begin_prefill(static_cast<uint64_t>(iter + 100), nonce, 4, prompt_77,
                                   pre_pos, 64, with_gdn_ckpt);
            const int slices_before_cancel = 1 + static_cast<int>(xorshift64() % 3);
            for (int k = 0; k < slices_before_cancel && fz.ctl.phase == Phase::MidLayers; ++k) {
                ok &= fz.tick(act_slots, c, o, 2, 4096, true);
                c = o;
            }
            const size_t acked_slices = fz.ctl.progress_layers.size();
            if (fz.ctl.phase == Phase::MidLayers) {
                fz.ctl.request_cancel();
                ok &= fz.tick(act_slots, c, o, 2, 4096, true);
                c = o;
            }

            // Compare restored state BEFORE any hypothetical slot reset (none is performed).
            uint32_t decode_blocks = 0;
            for (uint32_t ds : act_slots) decode_blocks += fz.slots[ds].kv_blocks;
            ok &= (fz.ctl.phase == Phase::Idle && !fz.ctl.wm.gdn_dirty && !fz.ctl.cancel_req);
            ok &= (fz.kv_used_blocks == fz.sum_slot_blocks());
            ok &= (fz.prefix_cache_nonces.count(nonce) == 0);
            ok &= (fz.bcs_pending_count == 0 && fz.drain_before_imm_append == 0);

            const bool invalidated_no_ckpt = model.has_gdn && !with_gdn_ckpt && acked_slices > 0;
            if (invalidated_no_ckpt) {
                // No-ckpt GDN invalidation debited the prefix's committed blocks too.
                ok &= (s4.committed_pos == 0u && s4.kv_blocks == 0u);
                ok &= (fz.kv_used_blocks == decode_blocks);
                const std::vector<float> zero_gdn(s4.gdn_state.size(), 0.0f);
                ok &= vec_bit_equal(s4.gdn_state, zero_gdn);
                slot4_committed.clear();
            } else {
                ok &= (s4.committed_pos == pre_pos && s4.kv_blocks == pre_blocks);
                ok &= (s4.swa_head == pre_swa_head && s4.valid);
                ok &= (fz.kv_used_blocks == decode_blocks + pre_blocks);
                for (int l = 0; l < model.L; ++l) {
                    if (model.swa_window > 0) {
                        ok &= vec_bit_equal(s4.k_cache[l], pre_k[l]);
                        ok &= vec_bit_equal(s4.v_cache[l], pre_v[l]);
                    } else if (pre_pos > 0) {
                        const size_t bytes = pre_pos * kv_dim * sizeof(float);
                        ok &= (std::memcmp(s4.k_cache[l].data(), pre_k[l].data(), bytes) == 0);
                        ok &= (std::memcmp(s4.v_cache[l].data(), pre_v[l].data(), bytes) == 0);
                    }
                }
                if (model.has_gdn) ok &= vec_bit_equal(s4.gdn_state, pre_gdn);
            }
        }

        // Resume directly from slot 4's current committed prefix (no init() reset here either).
        SimScheduler clean(model, 1, 128);
        std::vector<uint32_t> none_s;
        std::vector<int32_t> none_t, dummy_o;
        if (!slot4_committed.empty()) {
            ok &= clean.begin_prefill(990, 990, 0, slot4_committed, 0, 64, with_gdn_ckpt);
            while (clean.ctl.phase == Phase::MidLayers) {
                ok &= clean.tick(none_s, none_t, dummy_o, 0, 4096, false);
            }
        }
        ok &= (clean.slots[0].committed_pos == fz.slots[4].committed_pos);
        const uint32_t c_start = fz.slots[4].committed_pos;
        ok &= clean.begin_prefill(999, 999, 0, prompt_77, c_start, 64, with_gdn_ckpt);
        ok &= fz.begin_prefill(1000, 1000, 4, prompt_77, c_start, 64, with_gdn_ckpt);
        while (clean.ctl.phase == Phase::MidLayers) {
            ok &= clean.tick(none_s, none_t, dummy_o, 0, 4096, false);
        }
        while (fz.ctl.phase == Phase::MidLayers) {
            ok &= fz.tick(none_s, none_t, dummy_o, 2, 4096, true);
        }
        ok &= (fz.last_prefill_tok == clean.last_prefill_tok);
        ok &= (fz.slots[4].committed_pos == clean.slots[0].committed_pos);
        ok &= vec_bit_equal(fz.slots[4].gdn_state, clean.slots[0].gdn_state);
        ok &= (fz.kv_used_blocks == fz.sum_slot_blocks());
        check(ok, label);
    };

    run_abort_fuzz(m_full, false, "50x mid-slice abort fuzz (full-attn): 0 block leak, 0 uncommitted nonce, post-abort exact");
    run_abort_fuzz(m_swa,  false, "50x mid-slice abort fuzz (SWA ring): head/tail restored, 0 leak, post-abort exact");
    run_abort_fuzz(m_gdn,  true,  "50x mid-slice abort fuzz (GDN w/ ckpt): state restored, 0 leak, post-abort exact");
    run_abort_fuzz(m_gdn,  false, "50x mid-slice abort fuzz (GDN no-ckpt): invalidated & zeroed, post-abort exact");
}

} // namespace k1

// =========================================================================
// PART 2: K12 — PRO-KV Pre-RoPE Mean Removal + KeepL0 FP16 Layer-0 Guards
// =========================================================================
namespace k12 {

using namespace b70::pro_kv;

struct ProKvEval {
    double key_sqnr_db = 0.0;
    double logit_max_abs = 0.0;
    double out_cos_sim = 0.0;
    double max_equiv_ba_f64 = 0.0;
    double max_equiv_c1a_f64 = 0.0;
    double max_equiv_c2a_f64 = 0.0;
    double max_equiv_out_f64 = 0.0;
    double max_equiv_ba_f32 = 0.0;
    double max_partial_shift_err = 0.0;
    bool all_finite_ok = true;
};

ProKvEval eval_prokv(const std::vector<float>& q_pre_f32, int t_q,
                     const std::vector<float>& k_pre, const std::vector<float>& v_tok,
                     int T_prompt, int T_total, int D, int rope_dim, double theta,
                     bool neox, int quant_bits, int mode) {
    ProKvEval res{};
    std::vector<double> q_pre(D), q_post(D), mu(D, 0.0), mu_post(D, 0.0);
    for (int c = 0; c < D; ++c) q_pre[c] = q_pre_f32[c];
    apply_rope_f64(q_pre.data(), q_post.data(), D, rope_dim, t_q, theta, neox, 1.0);

    if (mode == 1) {
        for (int t = 0; t < T_prompt; ++t) {
            for (int c = 0; c < D; ++c) mu[c] += k_pre[static_cast<size_t>(t) * D + c];
        }
        for (int c = 0; c < D; ++c) mu[c] /= static_cast<double>(T_prompt);
    } else if (mode == 2) {
        std::vector<double> tmp_in(D), tmp_rot(D);
        for (int t = 0; t < T_prompt; ++t) {
            for (int c = 0; c < D; ++c) tmp_in[c] = k_pre[static_cast<size_t>(t) * D + c];
            apply_rope_f64(tmp_in.data(), tmp_rot.data(), D, rope_dim, t, theta, neox, 1.0);
            for (int c = 0; c < D; ++c) mu_post[c] += tmp_rot[c];
        }
        for (int c = 0; c < D; ++c) mu_post[c] /= static_cast<double>(T_prompt);
    }

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<double> s_ref(T_total), s_a(T_total), s_b(T_total), s_c1(T_total), s_c2(T_total);
    std::vector<float> q_post_f32(D), mu_f32(D);
    for (int c = 0; c < D; ++c) {
        q_post_f32[c] = static_cast<float>(q_post[c]);
        mu_f32[c] = static_cast<float>(mu[c]);
    }
    std::vector<float> s_a_f32(T_total), s_b_f32(T_total);

    auto upd_max = [&res](double& dst, double err) {
        if (!std::isfinite(err)) {
            // Never let std::max(prev, NaN) swallow NaN: flag failure and saturate to +inf.
            res.all_finite_ok = false;
            dst = std::numeric_limits<double>::infinity();
            return;
        }
        dst = std::max(dst, err);
    };

    double k_sig = 0.0, k_err = 0.0;
    std::vector<double> k_raw(D), k_ref_rot(D), k_cent(D), k_rot(D), mu_rot(D), q_unrot(D), q_rel(D);
    std::vector<float> k_to_q(D), k_deq(D), mu_rot_f32(D);
    std::vector<BlockQ4_0> q4_blks(D / kQuantBlockSize);
    std::vector<BlockQ8_0> q8_blks(D / kQuantBlockSize);

    double c_tail = 0.0;
    for (int c = rope_dim; c < D; ++c) c_tail += q_post[c] * mu[c];

    for (int t = 0; t < T_total; ++t) {
        for (int c = 0; c < D; ++c) k_raw[c] = k_pre[static_cast<size_t>(t) * D + c];
        apply_rope_f64(k_raw.data(), k_ref_rot.data(), D, rope_dim, t, theta, neox, 1.0);

        if (mode == 0) {
            for (int c = 0; c < D; ++c) k_to_q[c] = static_cast<float>(k_ref_rot[c]);
        } else if (mode == 1) {
            for (int c = 0; c < D; ++c) k_cent[c] = k_raw[c] - mu[c];
            apply_rope_f64(k_cent.data(), k_rot.data(), D, rope_dim, t, theta, neox, 1.0);
            for (int c = 0; c < D; ++c) k_to_q[c] = static_cast<float>(k_rot[c]);
        } else {
            for (int c = 0; c < D; ++c) k_to_q[c] = static_cast<float>(k_ref_rot[c] - mu_post[c]);
        }

        if (quant_bits == 4) {
            res.all_finite_ok &= quantize_q4_0_guarded(k_to_q.data(), D, q4_blks.data());
            dequantize_q4_0(q4_blks.data(), D, k_deq.data());
        } else {
            res.all_finite_ok &= quantize_q8_0_guarded(k_to_q.data(), D, q8_blks.data());
            dequantize_q8_0(q8_blks.data(), D, k_deq.data());
        }
        res.all_finite_ok &= all_finite(k_deq.data(), D);

        double sr = 0.0;
        for (int c = 0; c < D; ++c) sr += q_post[c] * k_ref_rot[c];
        s_ref[t] = sr * inv_sqrt_d;

        if (mode == 1) {
            apply_rope_f64(mu.data(), mu_rot.data(), D, rope_dim, t, theta, neox, 1.0);
            apply_rope_f64(q_post.data(), q_unrot.data(), D, rope_dim, t, theta, neox, -1.0);
            apply_rope_f64(q_pre.data(), q_rel.data(), D, rope_dim, t_q - t, theta, neox, 1.0);
            apply_rope_f32(mu_f32.data(), mu_rot_f32.data(), D, rope_dim, t, static_cast<float>(theta), neox, 1.0f);

            double sa = 0.0, dot_c = 0.0, dot_mu_fwd = 0.0, dot_mu_inv = 0.0, dot_mu_rel = 0.0;
            float sa_f = 0.0f, dc_f = 0.0f;
            for (int c = 0; c < D; ++c) {
                const double k_full = static_cast<double>(k_deq[c]) + mu_rot[c];
                const double e = k_full - k_ref_rot[c];
                k_sig += k_ref_rot[c] * k_ref_rot[c];
                k_err += e * e;
                sa += q_post[c] * k_full;
                dot_c += q_post[c] * static_cast<double>(k_deq[c]);
                dot_mu_fwd += q_post[c] * mu_rot[c];
                dot_mu_inv += q_unrot[c] * mu[c];
                dot_mu_rel += q_rel[c] * mu[c];
                sa_f += q_post_f32[c] * (k_deq[c] + mu_rot_f32[c]);
                dc_f += q_post_f32[c] * k_deq[c];
            }
            const float dm_f = inverse_free_score_bias_f32(q_post_f32.data(), mu_rot_f32.data(), D);
            s_a[t] = sa * inv_sqrt_d;
            s_b[t] = (dot_c + dot_mu_fwd) * inv_sqrt_d;
            s_c1[t] = (dot_c + dot_mu_inv) * inv_sqrt_d;
            s_c2[t] = (dot_c + dot_mu_rel) * inv_sqrt_d;
            s_a_f32[t] = sa_f * static_cast<float>(inv_sqrt_d);
            s_b_f32[t] = (dc_f + dm_f) * static_cast<float>(inv_sqrt_d);

            upd_max(res.max_equiv_ba_f64, std::fabs(s_b[t] - s_a[t]));
            upd_max(res.max_equiv_c1a_f64, std::fabs(s_c1[t] - s_a[t]));
            upd_max(res.max_equiv_c2a_f64, std::fabs(s_c2[t] - s_a[t]));
            upd_max(res.max_equiv_ba_f32, static_cast<double>(std::fabs(s_b_f32[t] - s_a_f32[t])));
        } else {
            double sh = 0.0;
            for (int c = 0; c < D; ++c) {
                const double k_full = static_cast<double>(k_deq[c]) + (mode == 2 ? mu_post[c] : 0.0);
                const double e = k_full - k_ref_rot[c];
                k_sig += k_ref_rot[c] * k_ref_rot[c];
                k_err += e * e;
                sh += q_post[c] * k_full;
            }
            s_a[t] = s_b[t] = s_c1[t] = s_c2[t] = sh * inv_sqrt_d;
        }
        upd_max(res.logit_max_abs, std::fabs(s_b[t] - s_ref[t]));
    }

    auto softmax_out = [&](const std::vector<double>& sc, std::vector<double>& probs, std::vector<double>& out) {
        double mx = -1e300;
        for (double x : sc) {
            if (!std::isfinite(x)) res.all_finite_ok = false;
            mx = std::max(mx, x);
        }
        double sm = 0.0;
        probs.resize(sc.size());
        for (size_t i = 0; i < sc.size(); ++i) {
            probs[i] = std::exp(sc[i] - mx);
            sm += probs[i];
        }
        if (!std::isfinite(sm) || sm <= 0.0) {
            res.all_finite_ok = false;
            probs.assign(sc.size(), 0.0);
            sm = 1.0;
        }
        for (double& p : probs) p /= sm;
        out.assign(D, 0.0);
        for (size_t t = 0; t < sc.size(); ++t) {
            const float* vr = v_tok.data() + t * D;
            for (int c = 0; c < D; ++c) out[c] += probs[t] * vr[c];
        }
    };

    std::vector<double> p_ref, p_a, p_b, o_ref, o_a, o_b;
    softmax_out(s_ref, p_ref, o_ref);
    softmax_out(s_a, p_a, o_a);
    softmax_out(s_b, p_b, o_b);
    for (int c = 0; c < D; ++c) upd_max(res.max_equiv_out_f64, std::fabs(o_b[c] - o_a[c]));

    if (mode == 1 && rope_dim < D) {
        std::vector<double> s_shifted(T_total), p_shifted, o_shifted;
        for (int t = 0; t < T_total; ++t) s_shifted[t] = s_b[t] - c_tail * inv_sqrt_d;
        softmax_out(s_shifted, p_shifted, o_shifted);
        for (int t = 0; t < T_total; ++t) {
            upd_max(res.max_partial_shift_err, std::fabs(p_shifted[t] - p_b[t]));
        }
    }

    res.key_sqnr_db = sqnr_db(k_sig, k_err);
    if (!cosine_similarity_f64(o_ref.data(), o_b.data(), o_ref.size(), res.out_cos_sim)) {
        res.all_finite_ok = false; // zero / non-finite norms rejected -> NaN, never 1.0 fallback
    }
    return res;
}

void run_tests() {
    std::printf("\n[K12] PRO-KV Pre-RoPE Mean Removal + KeepL0 FP16 Layer-0 Integration Guards\n");

    const std::array<float, 32> z_blk{};
    std::array<float, 32> tiny_blk{}, big_blk{}, nan_blk{}, inf_blk{}, ovf_blk{};
    tiny_blk.fill(1e-8f);
    ovf_blk.fill(3.0e38f); // Q8 scale d = 3e38/127 and Q4 scale d = 3e38/-8 both overflow FP16 (>65504)
    for (int i = 0; i < 32; ++i) big_blk[i] = (i & 1) ? 65500.0f : -65500.0f;
    nan_blk[5] = std::numeric_limits<float>::quiet_NaN();
    inf_blk[11] = std::numeric_limits<float>::infinity();
    BlockQ8_0 q8_out{};
    BlockQ4_0 q4_out{};
    float deq[32]{};
    bool guard_ok = true;
    guard_ok &= quantize_q8_0_guarded(z_blk.data(), 32, &q8_out) && q8_out.d_f16 == 0u;
    dequantize_q8_0(&q8_out, 32, deq);
    guard_ok &= all_finite(deq, 32);
    guard_ok &= quantize_q8_0_guarded(tiny_blk.data(), 32, &q8_out) && q8_out.d_f16 == 0u;
    dequantize_q8_0(&q8_out, 32, deq);
    guard_ok &= all_finite(deq, 32);
    // Q4 underflowed-to-zero scale also produces exact zero dequantization (consistent with Q8_0).
    guard_ok &= quantize_q4_0_guarded(tiny_blk.data(), 32, &q4_out) && (q4_out.d_f16 & 0x7FFFu) == 0u;
    dequantize_q4_0(&q4_out, 32, deq);
    guard_ok &= all_finite(deq, 32);
    for (int i = 0; i < 32; ++i) guard_ok &= (std::fabs(deq[i]) == 0.0f);
    guard_ok &= quantize_q8_0_guarded(big_blk.data(), 32, &q8_out);
    dequantize_q8_0(&q8_out, 32, deq);
    guard_ok &= all_finite(deq, 32);
    guard_ok &= quantize_q4_0_guarded(big_blk.data(), 32, &q4_out);
    dequantize_q4_0(&q4_out, 32, deq);
    guard_ok &= all_finite(deq, 32);

    // Overflow scales fail closed on BOTH Q4 and Q8 with ZERO partial writes to dst.
    const BlockQ8_0 q8_snapshot = q8_out;
    const BlockQ4_0 q4_snapshot = q4_out;
    guard_ok &= !quantize_q8_0_guarded(ovf_blk.data(), 32, &q8_out);
    guard_ok &= std::memcmp(&q8_out, &q8_snapshot, sizeof(q8_out)) == 0;
    guard_ok &= !quantize_q4_0_guarded(ovf_blk.data(), 32, &q4_out);
    guard_ok &= std::memcmp(&q4_out, &q4_snapshot, sizeof(q4_out)) == 0;

    // Multi-block preflight: valid block 0 + overflowing block 1 leaves whole dst array untouched.
    std::array<float, 64> mixed2{};
    mixed2.fill(1.0f);
    mixed2[63] = 1.0e30f; // block 1 scale overflows FP16
    BlockQ8_0 q8_pair[2]{};
    BlockQ4_0 q4_pair[2]{};
    for (int b = 0; b < 2; ++b) {
        q8_pair[b].d_f16 = 0x5A5Au;
        for (int j = 0; j < 32; ++j) q8_pair[b].qs[j] = 21;
        q4_pair[b].d_f16 = 0x3C3Cu;
        for (int j = 0; j < 16; ++j) q4_pair[b].qs[j] = 0x7Eu;
    }
    const BlockQ8_0 q8_pair_snap[2] = {q8_pair[0], q8_pair[1]};
    const BlockQ4_0 q4_pair_snap[2] = {q4_pair[0], q4_pair[1]};
    auto q8_same = [](const BlockQ8_0& a, const BlockQ8_0& b) {
        if (a.d_f16 != b.d_f16) return false;
        for (int j = 0; j < 32; ++j) if (a.qs[j] != b.qs[j]) return false;
        return true;
    };
    auto q4_same = [](const BlockQ4_0& a, const BlockQ4_0& b) {
        if (a.d_f16 != b.d_f16) return false;
        for (int j = 0; j < 16; ++j) if (a.qs[j] != b.qs[j]) return false;
        return true;
    };
    guard_ok &= !quantize_q8_0_guarded(mixed2.data(), 64, q8_pair);
    guard_ok &= q8_same(q8_pair[0], q8_pair_snap[0]) && q8_same(q8_pair[1], q8_pair_snap[1]);
    guard_ok &= !quantize_q4_0_guarded(mixed2.data(), 64, q4_pair);
    guard_ok &= q4_same(q4_pair[0], q4_pair_snap[0]) && q4_same(q4_pair[1], q4_pair_snap[1]);

    // Subnormal FP16 scales (nonzero when rounded to FP16 subnormal): both succeed consistently.
    std::array<float, 32> sub_q8{}, sub_q4{};
    sub_q8.fill(6.0e-5f);  // d = 4.72e-7 > FP16 min subnormal (5.96e-8), rounds to nonzero subnormal
    sub_q4[0] = -3.8e-6f;  // d = -maxv/-8 = 4.75e-7 subnormal FP16
    uint16_t sub_q8_bits = 0;
    guard_ok &= fp16_scale_from_f32(4.72e-7f, sub_q8_bits) && sub_q8_bits > 0u && sub_q8_bits < 0x0400u;
    // Subnormal scale quantum is 2^-24; both subnormal d values round to 8 quanta = 2^-21.
    const float kSubScale = fp16_to_fp32(0x0008u); // 4.76837158203125e-7f
    guard_ok &= quantize_q8_0_guarded(sub_q8.data(), 32, &q8_out) && q8_out.d_f16 == 0x0008u;
    dequantize_q8_0(&q8_out, 32, deq);
    guard_ok &= all_finite(deq, 32);
    for (int i = 0; i < 32; ++i) {
        // Codes quantize to 127 -> decoded magnitude = 127 * d_subnormal (~6.0558e-5), NOT just finite.
        guard_ok &= (q8_out.qs[i] == 127) &&
                    (std::fabs(deq[i] - 127.0f * kSubScale) < 1e-12f) &&
                    (std::fabs(deq[i] - 6.0e-5f) < 0.05f * 6.0e-5f) && deq[i] != 0.0f;
    }
    guard_ok &= quantize_q4_0_guarded(sub_q4.data(), 32, &q4_out) && q4_out.d_f16 == 0x0008u;
    dequantize_q4_0(&q4_out, 32, deq);
    guard_ok &= all_finite(deq, 32);
    guard_ok &= ((q4_out.qs[0] & 0x0Fu) == 0u) &&
                (std::fabs(deq[0] - (-8.0f * kSubScale)) < 1e-12f) &&
                (std::fabs(deq[0] - (-3.8e-6f)) < 1.0e-7f) && deq[0] < 0.0f;
    for (int i = 1; i < 32; ++i) guard_ok &= (deq[i] == 0.0f);

    uint16_t scale_bits = 0;
    guard_ok &= fp16_scale_from_f32(65504.0f, scale_bits) && scale_bits == 0x7BFFu;
    guard_ok &= fp16_scale_from_f32(-65504.0f, scale_bits) && scale_bits == 0xFBFFu;
    guard_ok &= !fp16_scale_from_f32(65504.5f, scale_bits) && scale_bits == 0x7BFFu;  // >65504 rejected pre-round
    guard_ok &= !fp16_scale_from_f32(-65504.5f, scale_bits) && scale_bits == 0xFBFFu;
    guard_ok &= !fp16_scale_from_f32(1.0e30f, scale_bits) && scale_bits == 0x7BFFu;
    guard_ok &= !fp16_scale_from_f32(-1.0e30f, scale_bits) && scale_bits == 0xFBFFu;
    guard_ok &= !fp16_scale_from_f32(std::numeric_limits<float>::infinity(), scale_bits);
    guard_ok &= !quantize_q8_0_guarded(nan_blk.data(), 32, &q8_out);
    guard_ok &= !quantize_q8_0_guarded(inf_blk.data(), 32, &q8_out);
    guard_ok &= !quantize_q4_0_guarded(nan_blk.data(), 32, &q4_out);
    guard_ok &= !quantize_q4_0_guarded(inf_blk.data(), 32, &q4_out);
    guard_ok &= !quantize_q8_0_guarded(z_blk.data(), 30, &q8_out);
    check(guard_ok, "PRO-KV quant guards: consistent Q4/Q8 overflow/underflow/subnormal, zero partial writes");

    // std::round half-away-from-zero vs floor(x+0.5f) double-rounding boundary 0x1.fffffep-2f.
    std::array<float, 32> rb{};
    rb[0] = 127.0f; // amax=127 -> d=1.0, id=1.0 exact
    rb[1] = 0x1.fffffep-2f;  // 0.49999997f: floor(x+0.5f)==1.0f (wrong), std::round(x)==0.0f
    rb[2] = -0x1.fffffep-2f; // -> -0 (0)
    rb[3] = 0.5f;            // -> 1
    rb[4] = -0.5f;           // -> -1
    rb[5] = -1.5f;           // -> -2
    BlockQ8_0 rblk{};
    const bool round_ok = std::round(0x1.fffffep-2f) == 0.0f &&
                          std::floor(0x1.fffffep-2f + 0.5f) == 1.0f &&
                          quantize_q8_0_guarded(rb.data(), 32, &rblk) &&
                          rblk.qs[0] == 127 && rblk.qs[1] == 0 && rblk.qs[2] == 0 &&
                          rblk.qs[3] == 1 && rblk.qs[4] == -1 && rblk.qs[5] == -2;
    check(round_ok, "Q8_0 uses std::round (0x1.fffffep-2f rounds to 0, +-0.5 round half-away-from-zero)");

    // Production xe2_ops.hpp parity: uses original FP32 reciprocal (1 / (amax/127)), NOT 1/d_fp16.
    // With amax=1.0, x=0.49999: FP32 inv gives 63.4987 -> code 63 (d_fp16 reciprocal would give ~63.502 -> 64).
    std::array<float, 32> q8_parity{};
    q8_parity[0] = 1.0f;
    q8_parity[1] = 0.49999f;
    q8_parity[2] = -0.49999f;
    BlockQ8_0 q8_pblk{};
    check(quantize_q8_0_guarded(q8_parity.data(), 32, &q8_pblk) &&
          q8_pblk.qs[0] == 127 && q8_pblk.qs[1] == 63 && q8_pblk.qs[2] == -63,
          "Q8_0 matches xe2_ops FP32 reciprocal parity at {1.0f, 0.49999f} -> codes {127, 63, -63}");

    bool fuzz_ok = true;
    for (int iter = 0; iter < 1000; ++iter) {
        float src[32];
        const double scale = (iter % 10 == 0) ? 1000.0 : 5.0;
        for (int j = 0; j < 32; ++j) src[j] = static_cast<float>(rand_normal() * scale);
        fuzz_ok &= quantize_q8_0_guarded(src, 32, &q8_out);
        for (int j = 0; j < 32; ++j) fuzz_ok &= (q8_out.qs[j] >= -127);
        dequantize_q8_0(&q8_out, 32, deq);
        fuzz_ok &= all_finite(deq, 32);
    }
    check(fuzz_ok, "1000x Q8_0 stress blocks stay in [-127, 127] with 0 NaN/Inf");

    const KeepL0Policy pol_fp8{28, 4, 128, 1.0f, 1, true};
    const KeepL0Policy pol_q8{64, 4, 128, 1.0625f, 1, true};
    const KeepL0Policy pol_q4{40, 2, 128, 0.5625f, 1, true};
    const KeepL0Policy pol_q35{64, 4, 128, 1.0625f, 4, true};
    const KeepL0Policy pol_off{28, 4, 128, 1.0f, 1, false};

    double cr_hybrid = 0.0;
    check(extra_bytes_per_tok(pol_fp8) == 512u &&
          std::fabs(capacity_ratio(pol_fp8) - (28672.0 / 29184.0)) < 1e-12 &&
          extra_bytes_per_tok(pol_q8) == 480u &&
          extra_bytes_per_tok(pol_q4) == 368u &&
          layer0_k_bytes_per_tok(pol_q4) == 512u &&
          extra_bytes_per_tok(pol_off) == 0u &&
          capacity_ratio(pol_off) == 1.0,
          "KeepL0 memory delta exact: FP8=+512 B/tok (98.2456%), Q8_0=+480, Q4_0=+368, off=+0");

    // Hybrid 64L interval=4 has 16 KV layers (l=3,7,...,63): base bytes MUST use 16 KV layers, not 64.
    const double hyb_base = 16.0 * 2.0 * 4.0 * 128.0 * 1.0625; // 17408 B/tok without KeepL0
    const bool hyb_ratio_ok = kv_layer_count(pol_q35) == 16 &&
                              capacity_ratio(pol_q35, cr_hybrid) &&
                              std::fabs(cr_hybrid - (hyb_base / (hyb_base + 480.0))) < 1e-12 &&
                              std::fabs(capacity_ratio(pol_q35) - cr_hybrid) < 1e-15;
    check(hyb_ratio_ok, "capacity_ratio on hybrid 64L interval=4 uses 16 KV layers (base=17408 B/tok, +480)");

    check(is_kv_layer(pol_q35, 3) && is_kv_layer(pol_q35, 63) && !is_kv_layer(pol_q35, 0) &&
          !is_kv_layer(pol_q35, 62) && is_kv_layer(pol_fp8, 0) &&
          is_key_fp16(pol_fp8, 0) && !is_key_fp16(pol_fp8, 1) && !is_key_fp16(pol_fp8, -1) &&
          !is_key_fp16(pol_fp8, 28) && first_kv_layer_index(pol_q35) == 3 &&
          !is_key_fp16(pol_q35, 0) && !is_key_fp16(pol_q35, 2) && is_key_fp16(pol_q35, 3) &&
          !is_key_fp16(pol_q35, 7) && !is_key_fp16(pol_off, 0),
          "KeepL0 mask: is_kv_layer and is_key_fp16 share hybrid mask; first KV layer l=3, OOB rejected");

    const LayerKvBytes l0 = compute_hc_layer_bytes(pol_q8, 0, 1024, true);
    const LayerKvBytes l1 = compute_hc_layer_bytes(pol_q8, 1, 1024, true);
    const LayerKvBytes hyb_l3 = compute_hc_layer_bytes(pol_q35, 3, 1024, true);
    const LayerKvBytes hyb_l0 = compute_hc_layer_bytes(pol_q35, 0, 1024, true); // GDN recurrent layer
    check(l0.ok && l1.ok && l0.k_bytes == 1048576u && l0.k_sc_bytes == 0u &&
          l0.v_bytes == 524288u && l0.v_sc_bytes == 32768u &&
          (l0.total() - l1.total()) == 480u * 1024u &&
          hyb_l3.ok && hyb_l3.k_sc_bytes == 0u &&
          hyb_l0.ok && hyb_l0.k_bytes == 0u && hyb_l0.k_sc_bytes == 0u &&
          hyb_l0.v_bytes == 0u && hyb_l0.v_sc_bytes == 0u && hyb_l0.total() == 0u,
          "compute_hc_layer_bytes: K FP16 on first KV layer; recurrent GDN layers have zero KV planes");

    // Summed plane storage over ALL layers must match KV capacity accounting (kv_layer_count only).
    bool hc_sum_ok = true;
    for (bool q8 : {false, true}) {
        size_t summed = 0;
        int nonzero_layers = 0;
        for (int l = 0; l < pol_q35.num_layers; ++l) {
            const LayerKvBytes b = compute_hc_layer_bytes(pol_q35, l, 1024, q8);
            size_t t = 0;
            hc_sum_ok &= b.ok && b.total_checked(t) && t == b.total();
            if (t != 0) ++nonzero_layers;
            summed += t;
        }
        // Non-first KV layer baseline + KeepL0 extra bytes on the single first KV layer.
        const LayerKvBytes nonfirst_kv = compute_hc_layer_bytes(pol_q35, 7, 1024, q8);
        // KeepL0 extra applies only over quantized other layers (FP16 K is already 2 B/elem).
        const size_t extra = q8 ? static_cast<size_t>(1024) * extra_bytes_per_tok(pol_q35) : 0u;
        const size_t expected = static_cast<size_t>(kv_layer_count(pol_q35)) * nonfirst_kv.total() + extra;
        hc_sum_ok &= (nonzero_layers == kv_layer_count(pol_q35)) && (summed == expected);
    }
    check(hc_sum_ok, "Hybrid HC byte sum across all 64 layers equals 16 KV layers + KeepL0 extra (GDN = 0 B)");

    // Negative / overflow guards for compute_hc_layer_bytes, extra_bytes_per_tok, capacity_ratio.
    bool neg_ok = true;
    LayerKvBytes lkb{};
    size_t ex_out = 12345u;
    auto expect_invalid = [&](const KeepL0Policy& bp) {
        LayerKvBytes b_lkb{};
        size_t b_ex = 99u;
        double b_cr = 9.0;
        return !compute_hc_layer_bytes(bp, 0, 64, true, b_lkb) && !b_lkb.ok && b_lkb.total() == 0u &&
               !extra_bytes_per_tok(bp, b_ex) &&
               !capacity_ratio(bp, b_cr) && std::isnan(capacity_ratio(bp));
    };
    neg_ok &= expect_invalid(KeepL0Policy{64, 4, 128, 1.0625f, 0, true});   // full_attn_interval == 0
    neg_ok &= expect_invalid(KeepL0Policy{64, 4, 128, 1.0625f, -4, true});  // negative interval
    neg_ok &= expect_invalid(KeepL0Policy{64, 0, 128, 1.0625f, 1, true});   // n_kv_heads == 0
    neg_ok &= expect_invalid(KeepL0Policy{64, -2, 128, 1.0625f, 1, true});  // negative heads
    neg_ok &= expect_invalid(KeepL0Policy{64, 4, 0, 1.0625f, 1, true});     // head_dim == 0
    neg_ok &= expect_invalid(KeepL0Policy{0, 4, 128, 1.0625f, 1, true});    // num_layers == 0
    neg_ok &= expect_invalid(KeepL0Policy{4, 4, 128, 1.0625f, 8, true});    // no KV layer in [0, num_layers)
    neg_ok &= expect_invalid(KeepL0Policy{64, 4, 128, std::numeric_limits<float>::quiet_NaN(), 1, true});
    neg_ok &= expect_invalid(KeepL0Policy{64, 4, 128, std::numeric_limits<float>::infinity(), 1, true});
    neg_ok &= expect_invalid(KeepL0Policy{64, 4, 128, -0.5f, 1, true});

    // layer_idx bounds and non-multiple-of-32 quantized head_dim rejected.
    neg_ok &= !compute_hc_layer_bytes(pol_q8, -1, 64, true, lkb) && !lkb.ok;
    neg_ok &= !compute_hc_layer_bytes(pol_q8, 64, 64, true, lkb) && !lkb.ok;
    const KeepL0Policy hd48{28, 4, 48, 1.0625f, 1, true};
    neg_ok &= !compute_hc_layer_bytes(hd48, 0, 64, true, lkb);  // quantized planes require %32==0
    neg_ok &= compute_hc_layer_bytes(hd48, 0, 64, false, lkb) && lkb.ok; // FP16 planes allow hd=48
    const KeepL0Policy hyb_hd48{28, 4, 48, 1.0625f, 4, true};
    neg_ok &= compute_hc_layer_bytes(hyb_hd48, 0, 64, true, lkb) && lkb.ok && lkb.total() == 0u; // GDN layer

    // LayerKvBytes::total_checked() must reject !ok immediately with out = 0.
    {
        LayerKvBytes bad_b{}; // ok defaults to false
        bad_b.k_bytes = 123u;
        size_t bad_total = 777u;
        neg_ok &= !bad_b.total_checked(bad_total) && bad_total == 0u && bad_b.total() == 0u;
        bad_b.ok = true;
        neg_ok &= bad_b.total_checked(bad_total) && bad_total == 123u;
    }

    // size_t overflow in pos * n_kv_heads * head_dim and subsequent byte scaling.
    neg_ok &= !compute_hc_layer_bytes(pol_q8, 0, (std::numeric_limits<size_t>::max)(), true, lkb);
    neg_ok &= !compute_hc_layer_bytes(pol_q8, 0, (std::numeric_limits<size_t>::max)() / 2u, true, lkb);
    neg_ok &= (lkb.total() == 0u && !lkb.ok);
    // Exact integer extra bytes (zero FP32 rounding): 32 elems * 127/128 B = 31.75 -> ceil = 32.
    const KeepL0Policy fine_delta{4, 1, 32, 1.0078125f, 1, true}; // other = 129/128, delta = 127/128
    neg_ok &= extra_bytes_per_tok(fine_delta, ex_out) && ex_out == 32u;
    // Invalid norm / cosine rejection: zero or non-finite vectors return false + NaN (never 1.0).
    double c_out = 0.0;
    const double zv[3] = {0.0, 0.0, 0.0}, v3[3] = {1.0, 2.0, 3.0}, v3b[3] = {2.0, 4.0, 6.0};
    const double nan_v[3] = {1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
    neg_ok &= !cosine_similarity_f64(zv, v3, 3, c_out) && std::isnan(c_out);
    neg_ok &= !cosine_similarity_f64(v3, zv, 3, c_out) && std::isnan(c_out);
    neg_ok &= !cosine_similarity_f64(v3, nan_v, 3, c_out) && std::isnan(c_out);
    neg_ok &= cosine_similarity_f64(v3, v3b, 3, c_out) && std::fabs(c_out - 1.0) < 1e-12;
    neg_ok &= std::isnan(sqnr_db(std::numeric_limits<double>::quiet_NaN(), 1.0)) &&
              std::isnan(sqnr_db(1.0, -1.0));
    check(neg_ok, "KeepL0 size/mask/overflow invalid params & cosine zero/non-finite norm fail closed");

    check(ptr_aligned_for_kv(0x1000u, true) && !ptr_aligned_for_kv(0x1008u, true) &&
          ptr_aligned_for_kv(0x1008u, false) && !ptr_aligned_for_kv(0x1004u, false) &&
          mode_allowed(true, false, false) && !mode_allowed(true, true, false) &&
          !mode_allowed(true, false, true) && mode_allowed(false, true, true),
          "KV plane alignment (FP16%16, Q8_0%8) & lossless mode guard (rejects Q8/PRO-KV under lossless)");

    // Real 4K vs 32K byte checks: KV plane bytes grow 8x with position while mu (per-channel
    // mean) buffer size is computed from actual mu arrays and stays constant (0 B/tok).
    const LayerKvBytes kv1_4k = compute_hc_layer_bytes(pol_q8, 1, 4096, true);
    const LayerKvBytes kv1_32k = compute_hc_layer_bytes(pol_q8, 1, 32768, true);
    const LayerKvBytes kv0_4k = compute_hc_layer_bytes(pol_q8, 0, 4096, true);
    const LayerKvBytes kv0_32k = compute_hc_layer_bytes(pol_q8, 0, 32768, true);
    size_t mu_planned_4k = 0, mu_planned_32k = 0;
    const bool mu_plan_ok = mu_bytes(pol_q8, 4096, mu_planned_4k) &&
                            mu_bytes(pol_q8, 32768, mu_planned_32k);
    const KeepL0Policy bad_mu_pol{0, 4, 128, 1.0625f, 1, true};
    size_t bad_mu_out = 99u;
    const bool bad_mu_rej = !mu_bytes(bad_mu_pol, 4096, bad_mu_out) && bad_mu_out == 0u &&
                            mu_bytes(bad_mu_pol, 4096) == 0u;
    check(mu_plan_ok && mu_bytes(pol_q8, 4096) == 2048u &&
          mu_bytes(pol_q8, 4096) == mu_bytes(pol_q8, 32768) &&
          mu_planned_4k == 2048u && mu_planned_32k == 2048u && bad_mu_rej &&
          kv1_4k.ok && kv1_32k.ok && kv0_4k.ok && kv0_32k.ok &&
          kv1_32k.total() == 8u * kv1_4k.total() &&
          (kv0_32k.total() - kv1_32k.total()) == 8u * (kv0_4k.total() - kv1_4k.total()),
          "mu_bytes allocation planner constant 2 KiB/layer at 4K vs 32K (KV grows 8x, mu 0 B/tok)");

    const int T_prompt = 256, T_gen = 64, T_total = T_prompt + T_gen, D = 128;
    std::vector<float> k_pre(static_cast<size_t>(T_total) * D), v_tok(static_cast<size_t>(T_total) * D), q_pre(D);
    double true_mu[128]{};
    for (int c = 0; c < D; ++c) {
        if (c == 3 || c == 17 || c == 35 || c == 66 || c == 81 || c == 99 || c == 112 || c == 124) {
            true_mu[c] = ((c % 2) ? 1.0 : -1.0) * (28.0 + (c % 15));
        }
        q_pre[c] = static_cast<float>(rand_normal() * 0.45);
    }
    for (int t = 0; t < T_total; ++t) {
        for (int c = 0; c < D; ++c) {
            k_pre[static_cast<size_t>(t) * D + c] = static_cast<float>(true_mu[c] + rand_normal() * 0.8);
            v_tok[static_cast<size_t>(t) * D + c] = static_cast<float>(rand_normal());
        }
    }

    double max_rt_err = 0.0;
    std::vector<double> kd(D), md(true_mu, true_mu + D), kc(D), kcr(D), mr(D), kr(D);
    for (int c = 0; c < D; ++c) kd[c] = k_pre[c];
    for (int t : {0, 37, 4095}) {
        for (bool neox : {true, false}) {
            for (int rdim : {128, 64}) {
                for (int c = 0; c < D; ++c) kc[c] = kd[c] - md[c];
                apply_rope_f64(kc.data(), kcr.data(), D, rdim, t, 10000.0, neox, 1.0);
                apply_rope_f64(md.data(), mr.data(), D, rdim, t, 10000.0, neox, 1.0);
                apply_rope_f64(kd.data(), kr.data(), D, rdim, t, 10000.0, neox, 1.0);
                for (int c = 0; c < D; ++c) max_rt_err = std::max(max_rt_err, std::fabs((kcr[c] + mr[c]) - kr[c]));
            }
        }
    }

    float mu_f32[128]{};
    bool mean_ok = compute_pre_rope_mean_f32(k_pre.data(), T_prompt, D, D, mu_f32);
    float mean_err = 0.0f;
    for (int c = 0; c < D; ++c) mean_err = std::max(mean_err, std::fabs(mu_f32[c] - static_cast<float>(true_mu[c])));
    std::vector<float> k_row(k_pre.begin(), k_pre.begin() + D);
    mean_ok &= subtract_pre_rope_mean_f32(k_row.data(), mu_f32, D);
    for (int c = 0; c < D; ++c) {
        mean_ok &= std::fabs(k_row[c] - (k_pre[c] - static_cast<float>(true_mu[c]))) <= mean_err + 1e-3f;
    }
    float bad_row[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
    const float bad_row_snap[4] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
    mean_ok &= !subtract_pre_rope_mean_f32(bad_row, mu_f32, 4);
    // Late failure must NOT partially modify early elements of k_row.
    mean_ok &= (std::memcmp(bad_row, bad_row_snap, sizeof(bad_row)) == 0);
    float late_inf_row[4] = {1.0f, 2.0f, 3.0f, std::numeric_limits<float>::infinity()};
    const float late_inf_snap[4] = {1.0f, 2.0f, 3.0f, std::numeric_limits<float>::infinity()};
    mean_ok &= !subtract_pre_rope_mean_f32(late_inf_row, mu_f32, 4) &&
               std::memcmp(late_inf_row, late_inf_snap, sizeof(late_inf_row)) == 0;
    // Finite inputs whose subtraction overflows to +/-Inf are also rejected with 0 partial writes.
    const float fmax = std::numeric_limits<float>::max();
    float ovf_sub_row[4] = {10.0f, 20.0f, 30.0f, fmax};
    const float ovf_sub_snap[4] = {10.0f, 20.0f, 30.0f, fmax};
    const float ovf_sub_mu[4] = {1.0f, 2.0f, 3.0f, -fmax};
    mean_ok &= !subtract_pre_rope_mean_f32(ovf_sub_row, ovf_sub_mu, 4) &&
               std::memcmp(ovf_sub_row, ovf_sub_snap, sizeof(ovf_sub_row)) == 0;

    // compute_pre_rope_mean_f32 also preflights late NaN and FP32 sum overflow without touching mu_out.
    {
        std::vector<float> rows_bad(8, 1.0f);
        rows_bad[7] = std::numeric_limits<float>::quiet_NaN();
        float mu_buf[4] = {-11.0f, -22.0f, -33.0f, -44.0f};
        const float mu_snap[4] = {-11.0f, -22.0f, -33.0f, -44.0f};
        mean_ok &= !compute_pre_rope_mean_f32(rows_bad.data(), 2, 4, 4, mu_buf);
        mean_ok &= (std::memcmp(mu_buf, mu_snap, sizeof(mu_buf)) == 0);
        std::vector<float> rows_ovf(8, fmax);
        rows_ovf[0] = fmax; // column 0 sums two FLT_MAX -> Inf
        mean_ok &= !compute_pre_rope_mean_f32(rows_ovf.data(), 2, 4, 4, mu_buf);
        mean_ok &= (std::memcmp(mu_buf, mu_snap, sizeof(mu_buf)) == 0);
    }

    check(max_rt_err < 1e-11 && mean_ok && mean_err < 0.25f,
          "pre-RoPE mean-removal round-trip exact (<1e-11) across t={0,37,4095}, NeoX/interleaved, full/partial");

    const auto q4_n = eval_prokv(q_pre, 319, k_pre, v_tok, T_prompt, T_total, D, 128, 10000.0, true, 4, 0);
    const auto q4_p = eval_prokv(q_pre, 319, k_pre, v_tok, T_prompt, T_total, D, 128, 10000.0, true, 4, 1);
    const auto q4_r = eval_prokv(q_pre, 319, k_pre, v_tok, T_prompt, T_total, D, 128, 10000.0, true, 4, 2);
    const auto q8_n = eval_prokv(q_pre, 319, k_pre, v_tok, T_prompt, T_total, D, 128, 10000.0, true, 8, 0);
    const auto q8_p = eval_prokv(q_pre, 319, k_pre, v_tok, T_prompt, T_total, D, 128, 10000.0, true, 8, 1);

    std::printf("    q4_0 (T=256+64 gen): naive=%.2f dB (logit=%.4f) post=%.2f dB PRO-KV=%.2f dB (logit=%.4f, cos=%.6f)\n",
                q4_n.key_sqnr_db, q4_n.logit_max_abs, q4_r.key_sqnr_db, q4_p.key_sqnr_db, q4_p.logit_max_abs, q4_p.out_cos_sim);
    std::printf("    q8_0 (T=256+64 gen): naive=%.2f dB (logit=%.4f) PRO-KV=%.2f dB (logit=%.4f, cos=%.6f)\n",
                q8_n.key_sqnr_db, q8_n.logit_max_abs, q8_p.key_sqnr_db, q8_p.logit_max_abs, q8_p.out_cos_sim);

    check(q4_n.all_finite_ok && q4_r.all_finite_ok && q8_n.all_finite_ok &&
          q4_p.all_finite_ok && q8_p.all_finite_ok &&
          q4_p.key_sqnr_db - q4_n.key_sqnr_db >= 15.0 &&
          q4_p.key_sqnr_db - q4_r.key_sqnr_db >= 15.0 &&
          q4_p.out_cos_sim >= 0.999 && q4_p.logit_max_abs < q4_n.logit_max_abs * 0.25,
          "PRO-KV q4_0 (incl. 64 frozen-mu decode appends): >=+15 dB vs naive & post-RoPE, cos>=0.999");

    check(q8_p.key_sqnr_db - q8_n.key_sqnr_db >= 15.0 && q8_p.out_cos_sim >= 0.99999,
          "PRO-KV q8_0 (incl. 64 frozen-mu decode appends): >=+15 dB vs naive, cos>=0.99999");

    check(q4_p.max_equiv_ba_f64 < 1e-11 && q4_p.max_equiv_c1a_f64 < 1e-11 &&
          q4_p.max_equiv_c2a_f64 < 1e-11 && q4_p.max_equiv_out_f64 < 1e-11 &&
          q4_p.max_equiv_ba_f32 < 2e-5 && q8_p.max_equiv_ba_f64 < 1e-11 &&
          q8_p.max_equiv_out_f64 < 1e-11,
          "3-way inverse-free attention equivalence (Form A == B[no R(-t)] == C1[R(-t)q] == C2[q_pre]) <1e-11 FP64 / <2e-5 FP32");

    const auto q4_il = eval_prokv(q_pre, 319, k_pre, v_tok, T_prompt, T_total, D, 128, 10000.0, false, 4, 1);
    const auto q4_pt = eval_prokv(q_pre, 319, k_pre, v_tok, T_prompt, T_total, D, 64,  10000.0, true,  4, 1);
    check(q4_il.all_finite_ok && q4_il.max_equiv_ba_f64 < 1e-11 && q4_il.max_equiv_c2a_f64 < 1e-11 &&
          q4_il.out_cos_sim >= 0.999,
          "PRO-KV interleaved RoPE (2i, 2i+1) exact equivalence & cos>=0.999");
    check(q4_pt.all_finite_ok && q4_pt.max_equiv_ba_f64 < 1e-11 && q4_pt.max_partial_shift_err < 1e-14 &&
          q4_pt.out_cos_sim >= 0.999,
          "PRO-KV partial RoPE (rope_dim=64/128): unrotated tail shift cancels in softmax (<1e-14)");

    std::vector<float> k_l0_ref(D), k_l0_f16(D);
    for (int c = 0; c < D; ++c) {
        k_l0_ref[c] = k_pre[c];
        k_l0_f16[c] = fp16_to_fp32(fp32_to_fp16(k_l0_ref[c]));
    }
    double l0_sig = 0.0, l0_err = 0.0;
    for (int c = 0; c < D; ++c) {
        const double e = static_cast<double>(k_l0_f16[c]) - k_l0_ref[c];
        l0_sig += k_l0_ref[c] * k_l0_ref[c];
        l0_err += e * e;
    }
    const double l0_sqnr = sqnr_db(l0_sig, l0_err);
    // Real multi-layer hybrid KV drift measured through 16 transformer-like layers (interval=4
    // -> 4 KV layers at l=3,7,11,15) with actual FP16 vs Q8_0 K/V round-trips — no hardcoded drift.
    const int ML_L = 16, ML_D = 64, ML_T = 48;
    auto make_mat = [&](size_t n, double s) {
        std::vector<float> m(n);
        for (size_t i = 0; i < n; ++i) m[i] = static_cast<float>(rand_normal() * s);
        return m;
    };
    std::vector<std::vector<float>> m_wq(ML_L), m_wk(ML_L), m_wv(ML_L), m_wo(ML_L), m_wg(ML_L);
    for (int l = 0; l < ML_L; ++l) {
        m_wq[l] = make_mat(ML_D * ML_D, 1.0 / 8.0);
        m_wk[l] = make_mat(ML_D * ML_D, 1.0 / 8.0);
        m_wv[l] = make_mat(ML_D * ML_D, 1.0 / 8.0);
        m_wo[l] = make_mat(ML_D * ML_D, 0.5 / 8.0);
        m_wg[l] = make_mat(ML_D * ML_D, 0.4 / 8.0);
    }
    std::vector<float> h_init(ML_T * ML_D);
    for (float& v : h_init) v = static_cast<float>(rand_normal());

    auto matvec64 = [](const std::vector<float>& w, const float* x, float* y) {
        for (int r = 0; r < ML_D; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < ML_D; ++c) acc += w[r * ML_D + c] * x[c];
            y[r] = acc;
        }
    };
    auto quant_row_q8 = [](float* row) -> bool {
        BlockQ8_0 blks[ML_D / kQuantBlockSize]{};
        if (!quantize_q8_0_guarded(row, ML_D, blks)) return false;
        dequantize_q8_0(blks, ML_D, row);
        return all_finite(row, ML_D);
    };

    auto run_ml = [&](const KeepL0Policy& pol, bool quantize_kv, bool buggy_pin_l0,
                     std::vector<float>& h_out) -> bool {
        std::vector<float> h = h_init, q(ML_D), k_row(ML_D), v_row(ML_D), attn(ML_T * ML_D, 0.0f), proj(ML_D);
        std::vector<std::vector<float>> kc(ML_T, std::vector<float>(ML_D)), vc(ML_T, std::vector<float>(ML_D));
        std::vector<double> sc(ML_T);
        for (int l = 0; l < ML_L; ++l) {
            if (is_kv_layer(pol, l)) {
                for (int t = 0; t < ML_T; ++t) {
                    matvec64(m_wk[l], h.data() + t * ML_D, k_row.data());
                    matvec64(m_wv[l], h.data() + t * ML_D, v_row.data());
                    if (quantize_kv) {
                        const bool k_fp16 = pol.keep_l0_keys_fp16 &&
                                            (buggy_pin_l0 ? (l == 0) : is_key_fp16(pol, l));
                        if (k_fp16) {
                            for (int d = 0; d < ML_D; ++d) {
                                k_row[d] = fp16_to_fp32(fp32_to_fp16(k_row[d]));
                            }
                        } else {
                            if (!quant_row_q8(k_row.data())) return false;
                        }
                        if (!quant_row_q8(v_row.data())) return false;
                    }
                    std::copy(k_row.begin(), k_row.end(), kc[t].begin());
                    std::copy(v_row.begin(), v_row.end(), vc[t].begin());
                }
                for (int t = 0; t < ML_T; ++t) {
                    matvec64(m_wq[l], h.data() + t * ML_D, q.data());
                    double mx = -1e300, sm = 0.0;
                    for (int j = 0; j <= t; ++j) {
                        double dot = 0.0;
                        for (int d = 0; d < ML_D; ++d) dot += static_cast<double>(q[d]) * kc[j][d];
                        sc[j] = dot / 8.0;
                        mx = std::max(mx, sc[j]);
                    }
                    for (int j = 0; j <= t; ++j) { sc[j] = std::exp(sc[j] - mx); sm += sc[j]; }
                    std::fill(proj.begin(), proj.end(), 0.0f);
                    for (int j = 0; j <= t; ++j) {
                        const double wj = sc[j] / sm;
                        for (int d = 0; d < ML_D; ++d) proj[d] += static_cast<float>(wj) * vc[j][d];
                    }
                    matvec64(m_wo[l], proj.data(), q.data());
                    for (int d = 0; d < ML_D; ++d) {
                        h[t * ML_D + d] += 0.5f * q[d];
                    }
                }
            } else {
                for (int t = 0; t < ML_T; ++t) {
                    matvec64(m_wg[l], h.data() + t * ML_D, q.data());
                    for (int d = 0; d < ML_D; ++d) h[t * ML_D + d] += 0.2f * q[d];
                }
            }
            for (int t = 0; t < ML_T; ++t) {
                matvec64(m_wg[l], h.data() + t * ML_D, q.data());
                for (int d = 0; d < ML_D; ++d) {
                    h[t * ML_D + d] += 0.15f * std::tanh(q[d]);
                }
            }
        }
        if (!all_finite(h.data(), h.size())) return false;
        h_out = std::move(h);
        return true;
    };
    auto rel_l2_drift = [](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double diff = static_cast<double>(a[i]) - b[i];
            num += diff * diff;
            den += static_cast<double>(b[i]) * b[i];
        }
        return (den > 0.0) ? std::sqrt(num / den) : -1.0;
    };

    const KeepL0Policy ml_ref_pol{ML_L, 2, 32, 1.0625f, 4, false};
    const KeepL0Policy ml_qall_pol{ML_L, 2, 32, 1.0625f, 4, false};
    const KeepL0Policy ml_keep_pol{ML_L, 2, 32, 1.0625f, 4, true};
    std::vector<float> h_ref, h_qall, h_keep, h_buggy;
    const bool ml_ok = run_ml(ml_ref_pol, false, false, h_ref) &&
                       run_ml(ml_qall_pol, true, false, h_qall) &&
                       run_ml(ml_keep_pol, true, false, h_keep) &&
                       run_ml(ml_keep_pol, true, true, h_buggy); // buggy l=0 pin on hybrid
    const double drift_quant_all = ml_ok ? rel_l2_drift(h_qall, h_ref) : -1.0;
    const double drift_keep_first_kv = ml_ok ? rel_l2_drift(h_keep, h_ref) : -1.0;
    const double drift_buggy_l0 = ml_ok ? rel_l2_drift(h_buggy, h_ref) : -1.0;
    std::printf("    hybrid 16L drift: quant-all=%.6f, KeepL0(first KV l=3)=%.6f, buggy pin l=0=%.6f\n",
                drift_quant_all, drift_keep_first_kv, drift_buggy_l0);

    check(ml_ok && l0_sqnr >= 65.0 && all_finite(k_l0_f16.data(), D) &&
          std::isfinite(drift_quant_all) && drift_quant_all > 0.0 &&
          std::isfinite(drift_keep_first_kv) && std::isfinite(drift_buggy_l0) &&
          drift_keep_first_kv < drift_quant_all &&
          drift_buggy_l0 == drift_quant_all,
          "KeepL0 FP16 first-KV key SQNR >=65 dB & computed multi-layer drift reduced vs quant-all (l=0 pin no-op)");
}

} // namespace k12

} // namespace

int main() {
    std::printf("=== Arcane Wave 6 K1 + K12 C++17 Integration Oracle ===\n");
    k1::run_tests();
    k12::run_tests();
    std::printf("\nSUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
