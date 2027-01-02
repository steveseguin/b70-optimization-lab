// Wave 13B (K1 phase 2, Qwen4): WCS / WCA, a prompt chunk of one slot in slices of trunk layers, on the host.
//
// The code between the markers below is a verbatim copy of qwen4_graph.hpp and qwen4_tu.cpp, and source_contracts() fails if it differs. It
// runs over a mock card: a queue that does nothing before a wait, so a missing wait shows, and a small integer trunk in which, as in the
// real one, a layer may leave the residual packed and the next layer's normed input in d_hc_xn, and recurrent layers change the
// slot's state in place. PLE layers do so too, and read staging that W on another slot overwrites. It is no kernel test: bit-exactness on the card needs WCS against WC on a real model.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined arcane/tests/test_qwen4_k1_phase2_slice_cpu.cpp -o /tmp/t && /tmp/t
#include "../src/models/qwen4_wide_cache_api.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace b70 {

class ModelGraphBase {
public:
    virtual ~ModelGraphBase() = default;
};
struct Qwen4PrefillSliceRefused : std::invalid_argument {   // as in qwen4_graph.hpp
    using std::invalid_argument::invalid_argument;
};

// What a mutant leaves out. Every one of them has to be noticed by a scenario below.
struct Mutation {
    bool no_rollback = false;         // the GDN backup is not copied back
    bool no_zero = false;             // nothing zeroes a recurrent state
    bool no_mismatch_check = false;   // a call may differ from the active chunk
    bool no_xn_stash = false;         // only the residual crosses a slice boundary
    bool no_res_stash = false;
    bool no_carry = false;            // the flags of the trunk do not cross it
    bool no_slot_check = false;       // W may run on the slot of the active chunk
    bool no_ple_rollback = false;     // the PLE conv backup is not copied back
    bool no_ple_zero = false;         // nothing zeroes a PLE conv state
    bool late_ple_zero = false;       // every slice zeroes them
    bool short_first_slice = false;   // the first slice ends behind the first PLE layer, not the last
} mut;

inline bool env_flag(const char*, bool v) { return v; }
inline bool vram_alloc_fits(size_t lim, size_t used, size_t n) { return n <= lim && used <= lim - n; }
inline void validate_token_ids(const int32_t* t, int n, int vocab) {
    for (int i = 0; i < n; ++i)
        if (t[i] < 0 || t[i] >= vocab) throw std::out_of_range("token id");
}
namespace detail { inline bool verify_mode_flag() { return false; } }
struct VerifyScope { explicit VerifyScope(bool) {} ~VerifyScope() {} };

struct Queue {
    std::vector<std::function<void()>> ops;
    const void* dropped_src[5]{};
    bool drop_memset = false;
    std::vector<const void*> ple_states, memsets;   // memsets: destinations so far
    bool drop_ple_memset = false;
    int fail_wait = -1;   // the n-th wait_and_throw() from now on reports an error, after the work has run
    bool is_in_order() const { return true; }
    void memcpy(void* d, const void* s, size_t n) {
        for (const void* x : dropped_src)
            if (x && x == s) return;
        ops.push_back([=] { std::memcpy(d, s, n); });
    }
    void memset(void* d, int v, size_t n) {
        memsets.push_back(d);
        if (drop_ple_memset && is_ple(d)) return;
        if (!drop_memset) ops.push_back([=] { std::memset(d, v, n); });
    }
    bool is_ple(const void* d) const { return std::find(ple_states.begin(), ple_states.end(), d) != ple_states.end(); }
    void wait() {
        for (auto& op : std::exchange(ops, {})) op();
    }
    void wait_and_throw() {
        wait();
        if (fail_wait >= 0 && fail_wait-- == 0) throw std::runtime_error("async device error");
    }
};
struct Device {
    Queue q;
    size_t total_vram_bytes = 0, limit = size_t(1) << 30;
    std::vector<std::unique_ptr<std::vector<float>>> allocs;
    size_t vram_limit() const { return limit; }
    template <class T> T* alloc_dev(size_t n) {
        static_assert(std::is_same_v<T, float>);
        allocs.push_back(std::make_unique<std::vector<float>>(n, -7.0f));   // a fresh buffer is not zero
        total_vram_bytes += n * sizeof(float);
        return allocs.back()->data();
    }
};
struct ModelConfig {
    int vocab_size = 1000, ple_n_heads = 2;
    std::vector<bool> layer_is_ple;
};
struct Layer {
    bool is_ple = false;
    float* ple_conv_state = nullptr;
};
struct Layers : std::vector<Layer> {
    size_t size() const {
        const size_t n = std::vector<Layer>::size();
        for (size_t l = 0; l < n && mut.short_first_slice; ++l)
            if ((*this)[l].is_ple) return l + 1;
        return n;
    }
};

class Graph : public ModelGraphBase {
public:
    static constexpr int kTrunk = 6, kHc = 8, kCap = 8, kCtx = 64, kSlots = 3, kRec = 4, kPleRows = 997, kPleHead = 4;
    struct Rank { float *d_res_hc, *d_hc_xn, *d_conv_state_slab, *d_ssm_state_slab, *d_ple_emb; Layers layers; };
    struct Reduce { template <class F> void run_parallel(F&& f) { f(0); } } allreduce;
    enum class HcXn : uint8_t { fp32, fp16, int8 };
    struct SliceCarry { bool norm_done = false, res_packed = false; HcXn xn_format = HcXn::fp32; };
    struct SingleSlotTarget { int slot = 0, state_slab = -1, ssm_slab = -1; };
    struct PrefillWireGuard {
        bool& flag; bool prev;
        PrefillWireGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
        ~PrefillWireGuard() { flag = prev; }
    };

    enum class QualityMode { Lossless, Balanced };
    enum Stage { Inline, Pool, Ring };

    // The PLE staging. Pool and ring do their reads only when they are waited for, from whatever ple_rows_buf holds by then (the pool),
    // and an upload reads ple_host_buf when the queue is waited for.
    struct Uring {
        bool enabled = false, fail_submit = false, fail_finish = false;
        std::vector<std::pair<int, int32_t>> pending;
        void submit_range(Graph*, const int32_t* rows, int lo, int hi) {
            for (int i = lo; i < hi; ++i) {
                if (fail_submit && i == (lo + hi) / 2) throw std::runtime_error("ring submit");
                pending.push_back({i, rows[i]});
            }
        }
        void finish_pending(Graph* g) {
            if (fail_finish) throw std::runtime_error("ring read");
            for (const auto& [i, row] : pending) g->gather(i, row);
            pending.clear();
        }
        void drain_discard() { pending.clear(); }
        void shutdown() { pending.clear(), enabled = false; }
    } ple_uring;
    struct PleUringGuard {
        Uring& reader;
        bool armed = false;
        explicit PleUringGuard(Uring& r) : reader(r) {}
        void disarm() { armed = false; }
        ~PleUringGuard() { if (armed) reader.drain_discard(); }
    };
    struct AsyncPool {
        int n_bg = 0;
        bool inflight = false;
        void (*fn)(void*, int, int) = nullptr;
        void* ctx = nullptr;
        void start_async(void (*f)(void*, int, int), void* c, int) {
            wait_async();
            fn = f, ctx = c, inflight = true;
        }
        void wait_async() {
            if (std::exchange(inflight, false)) fn(ctx, 0, 1);
        }
    } ple_pool;
    struct TaskCtx {
        Graph* self = nullptr;
        const int32_t* rows = nullptr;
        int lo = 0, hi = 0;
        void set(Graph* g, const int32_t* r, int a, int b, bool, bool, bool) { self = g, rows = r, lo = a, hi = b; }
    } ple_async_ctx;
    static void ple_task_thunk(void* raw, int, int) {
        auto& c = *static_cast<TaskCtx*>(raw);
        for (int i = c.lo; i < c.hi; ++i) c.self->gather(i, c.rows[i]);
    }
    struct CompactRows { void submit(Graph*, const int32_t*, int) { throw std::logic_error("chunks here are too short for it"); } } prefill_ple_rows;
    QualityMode quality_mode = QualityMode::Balanced;
    bool prefill_ple_opt = true, ple_use_pread = true, ple_madvise = true, ple_fadvise = false, ple_vram_on = false, fail_gather = false;
    const void* ple_owned_file = nullptr;
    int ple_emb_dim = 2 * kPleHead, first_ple_layer_ = -1;
    std::vector<int32_t> ple_rows_buf;
    std::vector<float> ple_host_buf;
    std::vector<int> ple_upload_evs;
    std::vector<uint8_t> ple_ev_valid;
    void gather(int i, int32_t row) {
        if (fail_gather) throw std::runtime_error("PLE read");
        for (int d = 0; d < kPleHead; ++d) ple_host_buf[size_t(i * kPleHead + d)] = fold(float(row), float(d));
    }
    bool can_defer_ple_to_l0() const { return has_ple && first_ple_layer_ > 0; }
    void prefetch_ple_rows(const int32_t*, int) const {}
    void sync_upload_slot(int, int&, uint8_t& valid) {
        if (std::exchange(valid, uint8_t(0))) devs[0].q.wait();
    }
    void upload_ple(size_t bytes) { devs[0].q.memcpy(ranks[0].d_ple_emb, ple_host_buf.data(), bytes), ple_ev_valid[0] = 1; }
    void finish_tp1_uring_ple_l0(size_t bytes, bool, double, bool) { ple_uring.finish_pending(this), upload_ple(bytes); }
    void compute_ple_rows_window(int pos0, const int32_t* t, int M, int32_t* out, int slot) const {   // 3-grams of the history and the chunk
        const auto& h = slot_token_history[slot];
        const auto at = [&](int p) { return p < 0 ? 0 : p < pos0 ? h.at(size_t(p)) : t[p - pos0]; };
        for (int i = 0; i < M * cfg.ple_n_heads; ++i) {
            const int p = pos0 + i / cfg.ple_n_heads;
            out[i] = (at(p) * 131 + at(p - 1) * 17 + at(p - 2) * 5 + i % cfg.ple_n_heads * 311) % kPleRows;
        }
    }
    bool ple_idle() const { return !ple_pool.inflight && ple_uring.pending.empty() && (ple_ev_valid.empty() || ple_ev_valid[0] == 0) && devs[0].q.ops.empty(); }

    std::vector<Device> devs = std::vector<Device>(1);
    std::vector<Rank> ranks = std::vector<Rank>(1);
    ModelConfig cfg;
    int prefill_layer_slice_ = 2, tp = 1, wide_slots = kSlots, mtp_draft = 0, n_trunk = kTrunk, n_rec_layers = kRec;
    int hc_dim = kHc, prefill_chunk_cap = kCap, slot_ctx = kCtx, cur_pos = 0;
    int n_state_slabs = 1, n_ssm_slabs = 1;   // more than 1: the speculative layout with MTP switched off
    bool wide_xmx_prefill_on = true, has_ple = false, in_prefill_chunk = false, wide_state_dirty = false, json = false, half_state = false;
    const void* df2 = nullptr;
    size_t conv_snap_stride = kRec * 6, ssm_snap_stride = kRec * 10;
    float *d_slice_res_stash = nullptr, *d_slice_xn_stash = nullptr, *d_slice_conv_backup = nullptr, *d_slice_ssm_backup = nullptr,
          *d_slice_ple_conv_backup = nullptr;
    std::vector<std::vector<int32_t>> slot_token_history;
    std::vector<int> slot_lcp_target, slot_active_slab;
    std::vector<size_t> slot_lcp_saved;
    std::vector<bool> slot_lcp_armed, slot_has_mtp_h;
    std::vector<std::vector<float>> kv;   // [slot][layer][row]
    std::vector<std::pair<int, size_t>> snapshots;
    int fail_layer = -1, heads = 0, embeds = 0;
    bool fail_snapshot = false;

    explicit Graph(bool spec_layout = false, bool f16 = false, const std::vector<int>& ple = {}, int stage = Inline) : half_state(f16) {
        if (spec_layout) n_state_slabs = 3, n_ssm_slabs = 2;
        auto& d = devs[0];
        ranks[0] = {d.alloc_dev<float>(kCap * kHc), d.alloc_dev<float>(kCap * kHc),
                    d.alloc_dev<float>(size_t(kSlots * n_state_slabs) * conv_snap_stride),
                    d.alloc_dev<float>(size_t(kSlots * n_ssm_slabs) * ssm_snap_stride), nullptr, {}};
        ranks[0].layers.resize(kTrunk);
        cfg.layer_is_ple.assign(kTrunk, false);
        has_ple = !ple.empty();
        if (has_ple) {
            ple_upload_evs = {0};
            ple_ev_valid = {0};
            first_ple_layer_ = ple[0];
            ranks[0].d_ple_emb = d.alloc_dev<float>(size_t(kCap * ple_emb_dim));
            ple_rows_buf.resize(size_t(kCap * cfg.ple_n_heads)), ple_host_buf.resize(size_t(kCap * ple_emb_dim));
            ple_uring.enabled = stage == Ring, ple_pool.n_bg = stage == Pool ? 2 : 0;
            for (const int l : ple) {
                cfg.layer_is_ple[size_t(l)] = true;
                float* state = d.alloc_dev<float>(size_t(kSlots * n_state_slabs) * kHc * 9);
                ranks[0].layers[size_t(l)] = {true, state};
                for (int i = 0; i < kSlots * n_state_slabs; ++i) d.q.ple_states.push_back(state + i * kHc * 9);
            }
        }
        slot_token_history.resize(kSlots);
        slot_active_slab = {1 % n_state_slabs, 2 % n_state_slabs, 0};
        slot_lcp_target.assign(kSlots, 0), slot_lcp_saved.assign(kSlots, 0);
        slot_lcp_armed.assign(kSlots, false), slot_has_mtp_h.assign(kSlots, false);
        kv.assign(kSlots, std::vector<float>(size_t(kTrunk) * kCtx, 0.0f));
        reset();
    }

    bool wide_spec_layout() const { return n_state_slabs > 1; }
    int slot_ssm_slab_idx(int s) const { return wide_spec_layout() ? s * n_ssm_slabs + s % 2 : s; }
    int state_slab(int s) const { return wide_spec_layout() ? s * n_state_slabs + slot_active_slab[s] : s; }
    int slot_chunk_rows() const { return kCap; }
    bool json_active() const { return json; }
    void require_valid_weight_layout() const {}
    size_t vmm_physical_bytes(int) const { return 0; }
    size_t ssm_bytes() const { return half_state ? 2 : 4; }
    float* ssm_at(float* base, size_t elems) const {
        return half_state ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(base) + elems) : base + elems;
    }
    bool wide_host_cache_active() const { return true; }
    bool save_slot_host_snapshot(int slot, int, size_t) {
        if (fail_snapshot) throw std::runtime_error("snapshot");
        snapshots.push_back({slot, slot_token_history[slot].size()});
        return true;
    }

    // qwen4_graph.hpp: reset_for_layout().
    void reset() {
        slice_job_ = {};
        cur_pos = 0;
        for (auto& h : slot_token_history) h.clear();
        std::fill(slot_lcp_target.begin(), slot_lcp_target.end(), 0);
        std::fill(slot_lcp_saved.begin(), slot_lcp_saved.end(), 0);
        std::fill(slot_lcp_armed.begin(), slot_lcp_armed.end(), false);
        wide_state_dirty = false;
        auto& q = devs[0].q;
        q.memset(ranks[0].d_conv_state_slab, 0, size_t(kSlots * n_state_slabs) * conv_snap_stride * sizeof(float));
        q.memset(ranks[0].d_ssm_state_slab, 0, size_t(kSlots * n_ssm_slabs) * ssm_snap_stride * ssm_bytes());
        for (const void* p : q.ple_states) q.memset(const_cast<void*>(p), 0, kHc * 9 * sizeof(float));
        q.wait();
    }

    // Values stay small integers, so float is exact. Layer l reads d_hc_xn if the layer before has normed it.
    static float fold(float a, float b) { return float((int(a) * 31 + int(b) * 7 + 3) & 0xfff); }
    template <class Hook>
    void run_trunk_layers_rank_impl(int, const int32_t* tokens, int M, int pos0, bool, const int32_t* ple_rows, bool, bool ple_async, Hook&& hook, const int32_t*,
                                    const int32_t*, bool, int, bool, bool, std::nullptr_t, std::nullptr_t, SingleSlotTarget t, int,
                                    int l0 = 0, int l1 = -1, SliceCarry* carry = nullptr) {
        const int end = l1 < 0 ? n_trunk : l1;
        const bool resume = l0 > 0;
        if ((resume || end != n_trunk) && (!carry || (resume && (tokens || ple_rows || ple_async)) || l0 >= end || end > n_trunk)) throw std::logic_error("invalid layer slice");
        if (!resume && !tokens) throw std::logic_error("no tokens");
        auto& q = devs[0].q;
        float *res = ranks[0].d_res_hc, *xn = ranks[0].d_hc_xn;
        const int n = M * kHc;
        if (!resume) {
            ++embeds;
            q.ops.push_back([=] { for (int i = 0; i < n; ++i) res[i] = float(tokens[i / kHc] + i % kHc); });   // an upload from the host
        }
        const size_t ple_bytes = size_t(M * ple_emb_dim) * sizeof(float);
        const auto gather_inline = [&] {
            for (int i = 0; i < M * cfg.ple_n_heads; ++i) gather(i, ple_rows[i]);
            upload_ple(ple_bytes);
        };
        if (has_ple && !resume && !can_defer_ple_to_l0()) gather_inline();
        if (resume && mut.late_ple_zero) each_slice_ple_state(t.state_slab, [&](float* p, size_t) { q.memset(p, 0, kHc * 9 * sizeof(float)); });
        bool norm_done = resume && !mut.no_carry && carry->norm_done, packed = resume && !mut.no_carry && carry->res_packed;
        if (resume && norm_done && carry->xn_format != HcXn::int8) throw std::logic_error("format of Xn lost");
        for (int l = l0; l < end; ++l) {
            if (l == fail_layer) throw std::runtime_error("kernel failed in layer " + std::to_string(l));
            if (const Layer& lw = ranks[0].layers[size_t(l)]; lw.is_ple) {
                if (packed || norm_done) throw std::logic_error("a PLE layer reads the FP32 residual");
                float* st = lw.ple_conv_state + size_t(t.state_slab) * kHc * 9;
                const float* emb = ranks[0].d_ple_emb;
                const int dim = ple_emb_dim;
                q.ops.push_back([=] {
                    for (int m = 0; m < M; ++m) {
                        float sum = float(l);
                        for (int i = 0; i < dim; ++i) sum = fold(sum, emb[m * dim + i]);
                        for (int i = 0; i < kHc * 9; ++i) sum = fold(sum, st[i]), st[i] = fold(st[i], sum);
                        for (int i = m * kHc; i < (m + 1) * kHc; ++i) res[i] = fold(res[i], sum);
                    }
                });
            }
            const bool rec = l % 3 != 2;
            const int ri = l / 3 * 2 + l % 3;
            float* conv = ranks[0].d_conv_state_slab + size_t(t.state_slab) * conv_snap_stride + size_t(ri) * 6;
            auto* ssm = reinterpret_cast<uint8_t*>(ssm_at(ranks[0].d_ssm_state_slab, size_t(t.ssm_slab) * ssm_snap_stride + size_t(ri) * 10));
            float* rows = kv[size_t(t.slot)].data() + size_t(l) * kCtx;
            const size_t ssm_n = 10 * ssm_bytes();
            const bool use_xn = norm_done, was_packed = packed, fuse = l + 1 < n_trunk && !ranks[0].layers[size_t(l) + 1].is_ple;
            q.ops.push_back([=] {
                for (int m = 0; m < M; ++m) {
                    float sum = float(l);
                    for (int i = m * kHc; i < (m + 1) * kHc; ++i) {
                        const float r = was_packed ? res[i] - 5000.0f : res[i];
                        sum = fold(sum, use_xn ? xn[i] : fold(r, float(l)));   // the norm of the unpacked residual: xn has other bits
                    }
                    if (rec) {
                        for (int i = 0; i < 6; ++i) sum = fold(sum, conv[i]), conv[i] = fold(conv[i], sum);
                        for (size_t i = 0; i < ssm_n; ++i) sum = fold(sum, ssm[i]), ssm[i] = uint8_t(int(sum) ^ (ssm[i] * 3));
                    } else {
                        rows[pos0 + m] = sum;
                        for (int p = 0; p <= pos0 + m; ++p) sum = fold(sum, rows[p]);
                    }
                    for (int i = m * kHc; i < (m + 1) * kHc; ++i) {
                        const float r = fold(was_packed ? res[i] - 5000.0f : res[i], sum);
                        res[i] = fuse ? r + 5000.0f : r;
                        if (fuse) xn[i] = fold(r, float(l + 1)) + 1.0f;
                    }
                }
            });
            norm_done = packed = fuse;
            if (can_defer_ple_to_l0() && l == first_ple_layer_ - 1) {
                hook();
                if (ple_async) ple_pool.wait_async(), upload_ple(ple_bytes);
                else if (ple_rows) gather_inline();
            }
        }
        if (end != n_trunk) *carry = {norm_done, packed, HcXn::int8};
    }
    void run_lm_head_argmax_rank(int, bool, int row, int, int32_t* out, bool) {
        ++heads;
        devs[0].q.wait_and_throw();
        float s = 1;
        for (int i = 0; i < kHc; ++i) s = fold(s, ranks[0].d_res_hc[row * kHc + i]);
        *out = int32_t(s);
    }

    // WC, and W as a chunk of one row: the whole trunk at once. The guards are those of slot_chunk_pass() and forward_wide_batch_impl().
    int32_t wc(int slot, int pos0, const std::vector<int32_t>& toks, bool logits) {
        refuse_active_slice(nullptr, 0);
        return pass(slot, pos0, toks, logits);
    }
    int32_t w(int slot, int pos, int32_t tok) {
        const int32_t s = slot;
        if (!mut.no_slot_check) refuse_active_slice(&s, 1);
        return pass(slot, pos, {tok}, true);
    }
    int32_t pass(int slot, int pos0, const std::vector<int32_t>& toks, bool logits) {
        const SingleSlotTarget t{slot, state_slab(slot), slot_ssm_slab_idx(slot)};
        if (pos0 == 0) zero_slot_recurrent(t);
        if (has_ple) {
            sync_upload_slot(0, ple_upload_evs[0], ple_ev_valid[0]);
            compute_ple_rows_window(pos0, toks.data(), int(toks.size()), ple_rows_buf.data(), slot);
        }
        run_trunk_layers_rank_impl(0, toks.data(), int(toks.size()), pos0, false, has_ple ? ple_rows_buf.data() : nullptr, true, false, [] {}, nullptr, nullptr, false, 0,
                                   true, false, nullptr, nullptr, t, 0);
        int32_t next = -1;
        if (logits) run_lm_head_argmax_rank(0, false, int(toks.size()) - 1, 1, &next, false);
        devs[0].q.wait_and_throw();
        auto& h = slot_token_history[slot];
        h.resize(size_t(pos0));
        h.insert(h.end(), toks.begin(), toks.end());
        if (slot == 0) cur_pos = int(h.size());
        wide_state_dirty = true;
        for (float* p : {ranks[0].d_res_hc, ranks[0].d_hc_xn}) std::fill_n(p, kCap * kHc, -99.0f);   // scratch
        if (has_ple) ple_ev_valid[0] = 0;
        return next;
    }

    void empty_slot(int slot) {
        slot_token_history[slot].clear();
        if (slot == 0) cur_pos = 0;
        zero_slot_recurrent({slot, state_slab(slot), slot_ssm_slab_idx(slot)});
        devs[0].q.wait();
    }

    // Everything of a slot that a later step can read.
    struct State {
        std::vector<int32_t> hist;
        std::vector<float> conv, ple, kv;
        std::vector<uint8_t> ssm;
        int lcp_target, cur_pos;
        size_t lcp_saved;
        bool lcp_armed;
        bool operator==(const State&) const = default;
    };
    State state(int s, bool plan = true) const {
        State o{slot_token_history[s], {}, {}, {}, {}, 0, s == 0 ? cur_pos : 0, 0, false};
        const float* c = ranks[0].d_conv_state_slab + size_t(state_slab(s)) * conv_snap_stride;
        o.conv.assign(c, c + conv_snap_stride);
        const auto* m = reinterpret_cast<const uint8_t*>(ssm_at(ranks[0].d_ssm_state_slab, size_t(slot_ssm_slab_idx(s)) * ssm_snap_stride));
        o.ssm.assign(m, m + ssm_snap_stride * ssm_bytes());
        for (const Layer& lw : ranks[0].layers)
            if (lw.is_ple) o.ple.insert(o.ple.end(), lw.ple_conv_state + state_slab(s) * kHc * 9, lw.ple_conv_state + (state_slab(s) + 1) * kHc * 9);
        for (int l = 0; l < kTrunk; ++l)
            for (size_t p = 0; p < o.hist.size(); ++p) o.kv.push_back(kv[s][size_t(l) * kCtx + p]);
        if (plan) o.lcp_target = slot_lcp_target[s], o.lcp_saved = slot_lcp_saved[s], o.lcp_armed = slot_lcp_armed[s];
        return o;
    }
    int next_layer() const { return slice_job_.next_layer; }

#define refuse(...) if (!(mut.no_mismatch_check && std::string(__VA_ARGS__).starts_with("the request differs"))) refuse(__VA_ARGS__)
    // BEGIN verbatim qwen4_graph.hpp
    // ---- K1 phase 2, serve `WCS` / `WCA`: see qwen4_prefill_slot_slice_step(). One pass of slot_chunk_pass_xmx() that returns to the
    // caller every prefill_layer_slice_ layers. Between two calls slice_job_ (host), the two stashes and the slot's own K/V and GDN
    // state carry the chunk. Every other buffer is scratch that a layer writes before it reads, so W / WN / WM / WR may use it for
    // other slots. That includes the PLE staging, as the first slice holds every PLE layer and waits for it. GDN and PLE layers change
    // their state in place: d_slice_*_backup holds the state at pos0 until the chunk is done.
    bool supports_prefill_slice() const noexcept {
        return prefill_layer_slice_ > 0 && tp == 1 && wide_slots > 1 && wide_xmx_prefill_on && slice_ple_end() >= 0 && !df2 &&
               mtp_draft == 0 && !json_active() && devs[0].q.is_in_order();
    }
    bool has_active_prefill_slice() const noexcept { return slice_job_.active; }

    bool prefill_slot_slice_step(int slot, int pos0, const int32_t* tokens, int M, bool compute_logits, Qwen4PrefillSliceStepResult& out) {
        if (!supports_prefill_slice()) return false;
        require_valid_weight_layout();
        const auto refuse = [](const std::string& why) { throw Qwen4PrefillSliceRefused("Qwen4: prefill slice: " + why); };
        SliceJob& job = slice_job_;
        if (!job.active) {
            if (slot < 0 || slot >= wide_slots) refuse("slot out of range");
            if (!tokens || M < 1 || M > slot_chunk_rows()) refuse("chunks of 1.." + std::to_string(slot_chunk_rows()) + " tokens");
            if (pos0 < 0 || M > slot_ctx - pos0) refuse("rows exceed the context");
            if (pos0 != 0 && static_cast<size_t>(pos0) != slot_token_history[slot].size())
                refuse("the chunk must continue the slot or restart at zero");
            SliceJob next;
            try {
                validate_token_ids(tokens, M, cfg.vocab_size);
                next.tokens.assign(tokens, tokens + M);
                ensure_slice_buffers(/*backup=*/pos0 > 0);
            } catch (const std::exception& e) {
                refuse(e.what());
            }
            const int state_slab = wide_spec_layout() ? slot * n_state_slabs + slot_active_slab[slot] : slot;
            next.slot = slot;
            next.pos0 = pos0;
            next.compute_logits = compute_logits;
            next.target = SingleSlotTarget{slot, state_slab, slot_ssm_slab_idx(slot)};
            next.cur_pos = pos0 == 0 && slot == 0 ? 0 : cur_pos;
            const bool keep_lcp_target = pos0 != 0 || (slot_lcp_armed[slot] && slot_lcp_saved[slot] == 0);
            next.lcp_target = keep_lcp_target ? slot_lcp_target[slot] : 0;
            next.lcp_saved = slot_lcp_saved[slot];
            next.lcp_armed = slot_lcp_armed[slot];
            if (pos0 > 0) copy_slice_backup(next.target, /*restore=*/false);   // waits. If it throws, the slot is as before
            next.active = true;
            job = std::move(next);
            // From here on the slot holds pos0 rows. A restart gives up its old sequence now: the first slice overwrites those rows.
            if (pos0 == 0) {
                slot_token_history[slot].clear();
                if (slot == 0) cur_pos = 0;
                if (!(slot_lcp_armed[slot] && slot_lcp_saved[slot] == 0)) slot_lcp_target[slot] = 0;   // as in slot_chunk_pass_xmx()
                slot_lcp_saved[slot] = 0;
            }
            slot_lcp_armed[slot] = false;
        } else if (slot != job.slot || pos0 != job.pos0 || M != static_cast<int>(job.tokens.size()) || compute_logits != job.compute_logits ||
                   (tokens && !std::equal(job.tokens.begin(), job.tokens.end(), tokens))) {
            refuse("the request differs from the active chunk (slot " + std::to_string(job.slot) + ", pos0 " + std::to_string(job.pos0) +
                   ", " + std::to_string(job.tokens.size()) + " tokens, logits " + std::to_string(int(job.compute_logits)) + ")");
        }
        static const bool skip_unused = env_flag("B70_WIDE_SKIP_UNUSED_LM", true);
        const int l0 = job.next_layer;
        const int l1 = l0 + std::min(l0 == 0 ? std::max(prefill_layer_slice_, slice_ple_end()) : prefill_layer_slice_, n_trunk - l0);
        const bool is_last = l1 == n_trunk;
        int32_t next_tok = -1;
        try {
            auto& q = devs[0].q;
            auto& rk = ranks[0];
            const size_t bytes = static_cast<size_t>(M) * hc_dim * sizeof(float);
            if (l0 > 0) {
                q.memcpy(rk.d_res_hc, d_slice_res_stash, bytes);
                q.memcpy(rk.d_hc_xn, d_slice_xn_stash, bytes);
            } else if (pos0 == 0) {
                zero_slot_recurrent(job.target);
            }
            PleUringGuard ple_ring{ple_uring};
            SlicePle ple;
            if (l0 == 0 && has_ple) ple = stage_slice_ple(job, ple_ring);
            const auto finish_ple_ring = [&]() {   // before the first PLE layer, if that is not layer 0
                if (ple_ring.armed) finish_tp1_uring_ple_l0(static_cast<size_t>(M) * ple_emb_dim * sizeof(float), false, 0.0, ple.compact);
            };
            {
                PrefillWireGuard wire(in_prefill_chunk, true);   // for this call only: it is part of WR's cache key
                const bool verify = ::b70::detail::verify_mode_flag();
                allreduce.run_parallel([&](int r) {
                    ::b70::VerifyScope vs(verify);
                    run_trunk_layers_rank_impl(r, l0 == 0 ? job.tokens.data() : nullptr, M, pos0, /*save_snaps=*/false, ple.rows,
                                               /*ple_already_prefetched=*/!ple.async, /*async_ple_inflight=*/ple.async, finish_ple_ring,
                                               nullptr, nullptr, /*wide=*/false, 0, /*skip_df2_tap=*/true, !compute_logits, nullptr,
                                               nullptr, job.target, 0, l0, l1, &job.carry);
                    if (is_last && (compute_logits || !skip_unused))
                        run_lm_head_argmax_rank(r, /*use_mtp_res=*/false, M - 1, 1, &next_tok, /*wide=*/false);
                });
            }
            if (!is_last) {
                q.memcpy(d_slice_res_stash, rk.d_res_hc, bytes);
                q.memcpy(d_slice_xn_stash, rk.d_hc_xn, bytes);
            }
            q.wait_and_throw();
            ple_ring.disarm();
            if (l0 == 0 && has_ple) {   // the staging is free for W on another slot
                ple_pool.wait_async();
                ple_ev_valid[0] = 0;
            }
            if (is_last) finish_slice_job();
        } catch (...) {
            drop_slice_job();
            throw;
        }
        if (is_last) job = {};
        else job.next_layer = l1;
        out = {is_last, is_last && compute_logits ? next_tok : -1, l1, n_trunk};
        return true;
    }

    bool abort_prefill_slot_slice(bool* rollback_failed = nullptr) noexcept {
        if (rollback_failed) *rollback_failed = false;
        if (!slice_job_.active) return false;
        const bool ok = drop_slice_job();
        if (!ok && rollback_failed) *rollback_failed = true;
        return true;
    }

private:
    struct SliceJob {
        bool active = false;
        bool compute_logits = false;
        int slot = -1;
        int pos0 = 0;
        int next_layer = 0;
        std::vector<int32_t> tokens;
        SingleSlotTarget target;
        SliceCarry carry;
        // For a chunk that is dropped.
        int cur_pos = 0;
        int lcp_target = 0;
        size_t lcp_saved = 0;
        bool lcp_armed = false;
    };
    SliceJob slice_job_;

    // Throws, before its caller changes anything, if a sliced chunk is under way in one of these slots. slots == nullptr: in any slot.
    void refuse_active_slice(const int32_t* slots, int n) const {
        if (!slice_job_.active || (slots && std::find(slots, slots + n, slice_job_.slot) == slots + n)) return;
        throw Qwen4PrefillSliceRefused(std::string(kQwen4ActiveSliceText) + " (slot " + std::to_string(slice_job_.slot) + ", layer " +
                                       std::to_string(slice_job_.next_layer) + " of " + std::to_string(n_trunk) + ")");
    }

    void log_prefill_layer_slice() const {
        if (prefill_layer_slice_ <= 0) return;
        const char* why = tp != 1 ? "needs a single card" : wide_slots <= 1 ? "needs --slots 2 or more"
                        : !wide_xmx_prefill_on ? "B70_QWEN4_WIDE_XMX_PREFILL is off"
                        : slice_ple_end() < 0 ? "a per-layer embedding is outside the trunk or has no state"
                        : df2 ? "a DFlash-2 drafter is attached" : mtp_draft != 0 ? "MTP is on"
                        : json_active() ? "JSON output is active" : !devs[0].q.is_in_order() ? "queue is not in order" : nullptr;
        if (why) std::fprintf(stderr, "[Qwen4] B70_PREFILL_LAYER_SLICE=%d: off (%s)\n", prefill_layer_slice_, why);
        else     std::fprintf(stderr, "[Qwen4] B70_PREFILL_LAYER_SLICE=%d: WCS runs %d layers in slices, the first of %d\n", prefill_layer_slice_, n_trunk,
                              std::min(n_trunk, std::max(prefill_layer_slice_, slice_ple_end())));
    }

    // Layers that the first slice has at least: through the last PLE layer. 0 without PLE. -1, not supported: a PLE layer outside the
    // trunk or without its conv state, or none at all.
    int slice_ple_end() const noexcept {
        if (!has_ple) return 0;
        for (size_t l = static_cast<size_t>(n_trunk); l < cfg.layer_is_ple.size(); ++l)
            if (cfg.layer_is_ple[l]) return -1;
        int end = -1;
        for (int l = 0; l < static_cast<int>(ranks[0].layers.size()); ++l) {
            const auto& lw = ranks[0].layers[l];
            if (!lw.is_ple) continue;
            if (l >= n_trunk || !lw.ple_conv_state) return -1;
            end = l + 1;
        }
        return end;
    }

    // Calls f(state of the slab, offset in the backup) for every PLE layer and returns the floats of all.
    template <class F>
    size_t each_slice_ple_state(int state_slab, F&& f) const {
        const size_t stride = static_cast<size_t>(hc_dim) * 9;
        size_t off = 0;
        if (has_ple) {
            for (int l = 0; l < n_trunk; ++l) {
                const auto& lw = ranks[0].layers[l];
                if (!lw.is_ple) continue;
                f(lw.ple_conv_state + static_cast<size_t>(state_slab) * stride, off);
                off += stride;
            }
        }
        return off;
    }

    // Starts the PLE gather of the chunk the way run_prefill_chunk() does on one card: on the ring, in the pool, or (neither) in the trunk.
    struct SlicePle {
        const int32_t* rows = nullptr;
        bool async = false;
        bool compact = false;
    };
    SlicePle stage_slice_ple(const SliceJob& job, PleUringGuard& ring) {
        const int M = static_cast<int>(job.tokens.size()), n_rows = M * cfg.ple_n_heads;
        sync_upload_slot(0, ple_upload_evs[0], ple_ev_valid[0]);
        compute_ple_rows_window(job.pos0, job.tokens.data(), M, ple_rows_buf.data(), job.slot);
        SlicePle ple;
        ple.compact = prefill_ple_opt && quality_mode != QualityMode::Lossless && ple_use_pread && M >= 256 && M <= 512 && cfg.ple_n_heads <= 16;
        if (can_defer_ple_to_l0() && ple_uring.enabled && !ple_vram_on && (M <= 8 || ple.compact)) {
            ring.armed = true;   // first: a submit that fails half way has to be drained too
            if (ple.compact) prefill_ple_rows.submit(this, ple_rows_buf.data(), n_rows);
            else ple_uring.submit_range(this, ple_rows_buf.data(), 0, n_rows);
            return ple;
        }
        ple.rows = ple_rows_buf.data();
        if (can_defer_ple_to_l0() && ple_pool.n_bg > 0) {
            ple_async_ctx.set(this, ple.rows, 0, n_rows, ple_use_pread ? ple_fadvise : ple_madvise, ple_use_pread,
                              ple_madvise && n_rows > 16 && ple_owned_file != nullptr);
            ple_pool.start_async(&ple_task_thunk, &ple_async_ctx, ple_pool.n_bg);
            ple.async = true;
        } else if (!ple_use_pread) {
            prefetch_ple_rows(ple.rows, n_rows);
        }
        return ple;
    }

    // Sized for the longest chunk and the widest state format, so that a later chunk or `O mode` never outgrows them.
    void ensure_slice_buffers(bool backup) {
        auto& d = devs[0];
        const size_t max_sz = std::numeric_limits<size_t>::max();
        const auto mul_ok = [&](size_t a, size_t b, size_t& out) {
            if (a != 0 && b > max_sz / a) return false;
            out = a * b;
            return true;
        };
        const auto add_to = [&](size_t& acc, size_t v) {
            if (v > max_sz - acc) return false;
            acc += v;
            return true;
        };
        size_t stash = 0, floats = 0, bytes = 0;
        const bool gdn = backup && n_rec_layers > 0;
        const size_t ple = backup ? each_slice_ple_state(0, [](float*, size_t) {}) : 0;
        if (!mul_ok(static_cast<size_t>(prefill_chunk_cap), static_cast<size_t>(hc_dim), stash) ||
            (!d_slice_res_stash && !add_to(floats, stash)) ||
            (!d_slice_xn_stash && !add_to(floats, stash)) ||
            (gdn && !d_slice_conv_backup && !add_to(floats, conv_snap_stride)) ||
            (gdn && !d_slice_ssm_backup && !add_to(floats, ssm_snap_stride)) ||
            (ple > 0 && !d_slice_ple_conv_backup && !add_to(floats, ple)) ||
            !mul_ok(floats, sizeof(float), bytes))
            throw std::runtime_error("slice buffer size overflow");
        if (floats == 0) return;
        const size_t lim = d.vram_limit(), pages = vmm_physical_bytes(0);   // total_vram_bytes does not count the K/V pages
        if (!vram_alloc_fits(lim > pages ? lim - pages : 0, d.total_vram_bytes, bytes))
            throw std::runtime_error("no room for the slice buffers");
        if (!d_slice_res_stash) d_slice_res_stash = d.alloc_dev<float>(stash);
        if (!d_slice_xn_stash) d_slice_xn_stash = d.alloc_dev<float>(stash);
        if (gdn && !d_slice_conv_backup) d_slice_conv_backup = d.alloc_dev<float>(conv_snap_stride);
        if (gdn && !d_slice_ssm_backup) d_slice_ssm_backup = d.alloc_dev<float>(ssm_snap_stride);
        if (ple > 0 && !d_slice_ple_conv_backup) d_slice_ple_conv_backup = d.alloc_dev<float>(ple);
    }

    // The slot's recurrent state to the backup or back, and waits for it.
    void copy_slice_backup(const SingleSlotTarget& target, bool restore) {
        auto& q = devs[0].q;
        const auto copy = [&](float* slab, float* saved, size_t bytes) { q.memcpy(restore ? slab : saved, restore ? saved : slab, bytes); };
        if (n_rec_layers > 0) {
            copy(ranks[0].d_conv_state_slab + static_cast<size_t>(target.state_slab) * conv_snap_stride, d_slice_conv_backup,
                 conv_snap_stride * sizeof(float));
            copy(ssm_at(ranks[0].d_ssm_state_slab, static_cast<size_t>(target.ssm_slab) * ssm_snap_stride), d_slice_ssm_backup,
                 ssm_snap_stride * ssm_bytes());
        }
        each_slice_ple_state(target.state_slab, [&](float* state, size_t off) {
            copy(state, d_slice_ple_conv_backup + off, static_cast<size_t>(hc_dim) * 9 * sizeof(float));
        });
        q.wait_and_throw();
    }
    void zero_slot_recurrent(const SingleSlotTarget& target) {
        auto& q = devs[0].q;
        each_slice_ple_state(target.state_slab, [&](float* state, size_t) { q.memset(state, 0, static_cast<size_t>(hc_dim) * 9 * sizeof(float)); });
        if (n_rec_layers <= 0) return;
        q.memset(ranks[0].d_conv_state_slab + static_cast<size_t>(target.state_slab) * conv_snap_stride, 0, conv_snap_stride * sizeof(float));
        q.memset(ssm_at(ranks[0].d_ssm_state_slab, static_cast<size_t>(target.ssm_slab) * ssm_snap_stride), 0, ssm_snap_stride * ssm_bytes());
    }

    // The host half of slot_chunk_pass_xmx() after its trunk, without MTP and DFlash-2.
    void finish_slice_job() {
        const int slot = slice_job_.slot, new_pos = slice_job_.pos0 + static_cast<int>(slice_job_.tokens.size());
        auto& hist = slot_token_history[slot];
        hist.insert(hist.end(), slice_job_.tokens.begin(), slice_job_.tokens.end());
        if (wide_spec_layout()) slot_has_mtp_h[slot] = false;
        if (slot == 0) cur_pos = new_pos;
        wide_state_dirty = true;
        if (wide_host_cache_active() && slot_lcp_target[slot] > 0 && new_pos >= slot_lcp_target[slot]) {
            if (new_pos == slot_lcp_target[slot] && save_slot_host_snapshot(slot, -1, 0))
                slot_lcp_saved[slot] = static_cast<size_t>(new_pos);
            slot_lcp_target[slot] = 0;
        }
    }

    // The slot goes back to its pos0 rows, and to what the last WR planned for it, so that the chunk can be sent again. K/V rows from
    // pos0 on are stale, as after a failed pass. If the card cannot restore the recurrent state, the slot is emptied instead.
    bool drop_slice_job() noexcept {
        try { ple_pool.wait_async(); } catch (...) {}   // the first slice may have failed before its PLE gather was waited for
        bool drained = false;
        try { devs[0].q.wait_and_throw(); drained = true; } catch (...) {}   // takes the errors of the failed slice, so that the copy below sees only its own
        if (has_ple && drained && !ple_ev_valid.empty()) ple_ev_valid[0] = 0;
        const SliceJob job = std::move(slice_job_);
        slice_job_ = {};
        auto& hist = slot_token_history[job.slot];
        if (hist.size() > static_cast<size_t>(job.pos0)) hist.resize(static_cast<size_t>(job.pos0));
        if (job.slot == 0) cur_pos = job.cur_pos;
        slot_lcp_target[job.slot] = job.lcp_target;
        slot_lcp_saved[job.slot] = job.lcp_saved;
        slot_lcp_armed[job.slot] = job.lcp_armed;
        try {
            if (job.pos0 > 0) {
                copy_slice_backup(job.target, /*restore=*/true);
            } else {
                zero_slot_recurrent(job.target);   // F on slot 0 does not zero it
                devs[0].q.wait_and_throw();
            }
            return true;
        } catch (...) {
            std::fprintf(stderr, "[Qwen4] WARN: slot %d emptied, its recurrent state could not be restored\n", job.slot);
            hist.clear();
            if (job.slot == 0) cur_pos = 0;
            wide_state_dirty = true;
            return false;
        }
    }

    // END verbatim qwen4_graph.hpp
#undef refuse
};

using Qwen4Graph = Graph;
// BEGIN verbatim qwen4_tu.cpp
// K1 phase 2: layer-sliced prompt chunks behind WCS and WCA. The engine does not offer them on Xe-LPG or behind the pack ABI.
bool qwen4_supports_prefill_slice(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const Qwen4Graph*>(g);
    return graph && graph->supports_prefill_slice();
}

bool qwen4_prefill_slot_slice_step(ModelGraphBase* g, int slot, int pos0, const int32_t* tokens, int M, bool compute_logits,
                                   Qwen4PrefillSliceStepResult& out) {
    auto* graph = dynamic_cast<Qwen4Graph*>(g);
    out = {};
    try {
        return graph && graph->prefill_slot_slice_step(slot, pos0, tokens, M, compute_logits, out);
    } catch (const Qwen4PrefillSliceRefused& e) {
        out = {};
        out.refused = true;
        std::snprintf(out.refused_msg, sizeof(out.refused_msg), "%s", e.what());
        return true;
    }
}

bool qwen4_abort_prefill_slot_slice(ModelGraphBase* g) noexcept {
    auto* graph = dynamic_cast<Qwen4Graph*>(g);
    return graph && graph->abort_prefill_slot_slice();
}

bool qwen4_abort_prefill_slot_slice_checked(ModelGraphBase* g, bool* rollback_failed) noexcept {
    if (rollback_failed) *rollback_failed = false;
    auto* graph = dynamic_cast<Qwen4Graph*>(g);
    return graph && graph->abort_prefill_slot_slice(rollback_failed);
}

bool qwen4_has_active_prefill_slice(const ModelGraphBase* g) noexcept {
    const auto* graph = dynamic_cast<const Qwen4Graph*>(g);
    return graph && graph->has_active_prefill_slice();
}

// END verbatim qwen4_tu.cpp

} // namespace b70

namespace {

using b70::Graph;
using b70::mut;
using Result = b70::Qwen4PrefillSliceStepResult;
using Refused = b70::Qwen4PrefillSliceRefused;
using Toks = std::vector<int32_t>;

int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) ++failures, std::printf("  FAIL: %s\n", what);
}
template <class E, class F> bool throws(F&& f) {
    try { f(); } catch (const E&) { return true; } catch (...) { return false; }
    return false;
}

Toks tokens(int n, int seed) {
    Toks t;
    for (int i = 0; i < n; ++i) t.push_back((seed * 97 + i * 13) % 1000);
    return t;
}
Result step(Graph& g, int slot, int pos0, const Toks& t, bool logits, bool send_tokens = true) {
    Result r;
    if (!g.prefill_slot_slice_step(slot, pos0, send_tokens ? t.data() : nullptr, int(t.size()), logits, r)) throw std::logic_error("unsupported");
    return r;
}
// Slots 0..2 hold 5, 4 and 3 rows.
void fill(Graph& g) {
    for (int s = 0; s < 3; ++s) (void)g.wc(s, 0, tokens(5 - s, s + 1), true);
}
// The queue of a mutant loses the copies out of these buffers. They exist after the first slice.
void arm(Graph& g) {
    auto& q = g.devs[0].q;
    q.dropped_src[0] = mut.no_rollback ? g.d_slice_conv_backup : nullptr;
    q.dropped_src[1] = mut.no_rollback ? g.d_slice_ssm_backup : nullptr;
    q.dropped_src[2] = mut.no_xn_stash ? g.d_slice_xn_stash : nullptr;
    q.dropped_src[3] = mut.no_res_stash ? g.d_slice_res_stash : nullptr;
    q.dropped_src[4] = mut.no_ple_rollback ? g.d_slice_ple_conv_backup : nullptr;
    q.drop_memset = mut.no_zero;
    q.drop_ple_memset = mut.no_ple_zero;
}

struct Layout { bool spec, f16; std::vector<int> ple = {}; int stage = Graph::Inline; };
const Layout layouts[] = {{false, false}, {false, true}, {true, false}, {true, true},
                          {false, false, {1}, Graph::Ring}, {false, true, {1}, Graph::Pool}, {true, false, {1}, Graph::Inline},
                          {true, true, {1, 3}, Graph::Ring}, {false, false, {1, 3}, Graph::Pool}, {false, false, {0, 3}, Graph::Pool}};
// The layer behind slice i.
int slice_end(const Layout& y, int slice, int i) {
    const int first = std::max(slice, y.ple.empty() ? 0 : y.ple.back() + 1);
    return int(std::min<int64_t>(Graph::kTrunk, first + int64_t(slice) * i));
}

// ---- Scenarios: true if all is as it should be. A mutant has to turn at least one of them false.

// Slices of `slot` with W on the other slots in between, against WC and the same W on a second graph.
bool same_as_wc(const Layout& y, int slot, int pos0, bool logits, int slice) {
    Graph g(y.spec, y.f16, y.ple, y.stage), ref(y.spec, y.f16, y.ple);
    g.prefill_layer_slice_ = slice;
    fill(g), fill(ref);
    arm(g);
    const int a = (slot + 1) % 3, b = (slot + 2) % 3;
    const Toks t = tokens(7, 40 + slot);
    bool ok = true;
    for (int i = 0;; ++i) {
        g.devs[0].q.memsets.clear();
        const Result r = step(g, slot, pos0, t, logits, i == 0 || i % 2 == 0);
        arm(g);
        const int next_layer = slice_end(y, slice, i);
        // The PLE states are zeroed by the first slice of a restart only, and no slice leaves staging behind.
        const auto& q = g.devs[0].q;
        ok &= std::count_if(q.memsets.begin(), q.memsets.end(), [&](const void* p) { return q.is_ple(p); }) ==
              (i == 0 && pos0 == 0 ? std::ptrdiff_t(y.ple.size()) : 0);
        ok &= g.ple_idle();
        ok &= r.next_layer == next_layer && r.total_layers == Graph::kTrunk && r.done == (next_layer == Graph::kTrunk);
        ok &= g.has_active_prefill_slice() == !r.done && !g.in_prefill_chunk;
        if (r.done) {
            ok &= r.next_token == ref.wc(slot, pos0, t, logits);
            break;
        }
        ok &= r.next_token == -1 && int(g.slot_token_history[slot].size()) == pos0;
        for (int s : {a, b}) {
            const int pos = int(ref.slot_token_history[s].size());
            ok &= g.w(s, pos, 7 * i + s) == ref.w(s, pos, 7 * i + s);
        }
    }
    for (int s = 0; s < 3; ++s) ok &= g.state(s) == ref.state(s);
    for (int s = 0; s < 3; ++s) {   // and they go on alike
        const int pos = int(ref.slot_token_history[s].size());
        ok &= g.w(s, pos, 11) == ref.w(s, pos, 11);
    }
    return ok && g.embeds == ref.embeds;
}

enum class End { Abort, FirstLayerError, KernelError, AsyncError, PleError };
constexpr End ends[] = {End::Abort, End::FirstLayerError, End::KernelError, End::AsyncError, End::PleError};
// A chunk that ends early after `done` slices leaves the slot bit for bit at pos0, and sending it again gives the result of WC.
bool rolls_back(const Layout& y, int slot, int pos0, int done, End end) {
    Graph g(y.spec, y.f16, y.ple, y.stage), ref(y.spec, y.f16, y.ple);
    fill(g), fill(ref);
    for (Graph* x : {&g, &ref}) x->slot_lcp_target[slot] = pos0 + 30, x->slot_lcp_saved[slot] = size_t(pos0), x->slot_lcp_armed[slot] = true;
    const Toks t = tokens(6, 60);
    if (pos0 == 0) ref.empty_slot(slot);   // the restart gives up the old rows
    const auto before = ref.state(slot);
    bool ok = true;
    for (int i = 0; i < done; ++i) {
        if (slice_end(y, 2, i) == Graph::kTrunk) return ok;   // the chunk would be done
        (void)step(g, slot, pos0, t, true);
        arm(g);
        const int s = (slot + 1) % 3, pos = int(ref.slot_token_history[s].size());
        ok &= g.w(s, pos, i) == ref.w(s, pos, i);
    }
    if (end == End::Abort) {
        ok &= g.abort_prefill_slot_slice() == (done > 0) && !g.abort_prefill_slot_slice();
    } else {
        if (slice_end(y, 2, done - 1) == Graph::kTrunk && done > 0) return ok;   // fewer slices than that
        g.fail_layer = end == End::KernelError ? slice_end(y, 2, done) - 1 : end == End::FirstLayerError ? (done ? slice_end(y, 2, done - 1) : 0) : -1;
        if (end == End::PleError) {
            if (y.ple.empty() || done > 0) return ok;
            g.fail_gather = true;
        }
        g.devs[0].q.fail_wait = end == End::AsyncError ? (done == 0 && pos0 > 0 ? 1 : 0) : -1;   // the first wait is that of the backup
        ok &= throws<std::runtime_error>([&] { (void)step(g, slot, pos0, t, true); });
        g.fail_layer = -1, g.fail_gather = false;
        ok &= !g.ple_pool.inflight && g.ple_uring.pending.empty();
    }
    ok &= !g.has_active_prefill_slice();
    if (end != End::Abort || done > 0) ok &= g.state(slot) == before;
    Result r;
    do {
        r = step(g, slot, pos0, t, true);
        arm(g);
    } while (!r.done);
    ok &= r.next_token == ref.wc(slot, pos0, t, true);
    return ok && g.state(slot, false) == ref.state(slot, false);
}

// A call that differs from the active chunk is refused, and the chunk goes on.
bool refuses_mismatch() {
    Graph g, ref;
    fill(g), fill(ref);
    const Toks t = tokens(6, 70);
    Toks other = t, longer = t;
    other[5] ^= 1;
    longer.push_back(1);
    const Toks shorter(t.begin(), t.end() - 1);
    (void)step(g, 1, 4, t, true);
    bool ok = true;
    const auto refused = [&](int slot, int pos0, const Toks& x, bool logits, bool send = true) {
        const bool r = throws<Refused>([&] { (void)step(g, slot, pos0, x, logits, send); });
        ok &= r && g.has_active_prefill_slice() && g.next_layer() == 2;
    };
    try {
        refused(2, 4, t, true);
        refused(1, 0, t, true);
        refused(1, 4, shorter, true);
        refused(1, 4, longer, true);
        refused(1, 4, longer, true, false);
        refused(1, 4, t, false);
        refused(1, 4, other, true);
        (void)step(g, 1, 4, t, true, false);
        const Result r = step(g, 1, 4, t, true);
        ok &= r.done && r.next_token == ref.wc(1, 4, t, true) && g.state(1) == ref.state(1);
    } catch (const std::exception&) {
        return false;
    }
    return ok;
}

// W on the slot of the chunk and any WC are refused and change nothing.
bool refuses_others() {
    Graph g, ref;
    fill(g), fill(ref);
    const Toks t = tokens(6, 80);
    (void)step(g, 1, 4, t, true);
    const auto before = g.state(1);
    bool ok = throws<Refused>([&] { (void)g.w(1, 4, 5); });
    try { (void)g.w(1, 4, 5); } catch (const std::exception& e) {
        ok &= std::string_view(e.what()).starts_with(b70::kQwen4ActiveSliceText);   // how the engine tells it from a failure
    }
    ok &= throws<std::invalid_argument>([&] { (void)g.w(1, 4, 5); });
    for (int s = 0; s < 3; ++s) ok &= throws<Refused>([&] { (void)g.wc(s, 0, t, true); });
    ok &= g.has_active_prefill_slice() && g.state(1) == before;
    (void)step(g, 1, 4, t, true);
    const Result r = step(g, 1, 4, t, true);
    return ok && r.done && r.next_token == ref.wc(1, 4, t, true) && g.state(1) == ref.state(1);
}

bool all_scenarios() {
    bool ok = true;
    for (const Layout& y : layouts) {
        for (int slot = 0; slot < 3; ++slot)
            for (const int pos0 : {0, 5 - slot}) {
                ok &= same_as_wc(y, slot, pos0, true, 2);
                for (const End e : ends)
                    for (int done = 0; done < 3; ++done) ok &= rolls_back(y, slot, pos0, done, e);
            }
    }
    return refuses_mismatch() && refuses_others() && ok;
}

// ---- The parts that are not scenarios

void gate_and_requests() {
    const auto off = [](auto&& change, const char* what) {
        Graph g;
        check(g.supports_prefill_slice(), "supported by default");
        change(g);
        Result r;
        const Toks t = tokens(3, 1);
        check(!g.supports_prefill_slice() && !g.prefill_slot_slice_step(0, 0, t.data(), 3, true, r) && g.embeds == 0 && g.devs[0].allocs.size() == 4, what);
    };
    off([](Graph& g) { g.prefill_layer_slice_ = 0; }, "off without B70_PREFILL_LAYER_SLICE");
    off([](Graph& g) { g.prefill_layer_slice_ = -3; }, "off for a negative value");
    off([](Graph& g) { g.tp = 2; }, "off on two cards");
    off([](Graph& g) { g.wide_slots = 1; }, "off with one slot");
    off([](Graph& g) { g.wide_xmx_prefill_on = false; }, "off without the XMX chunk pass");
    off([](Graph& g) { g.has_ple = true; }, "off if no layer has the per-layer embeddings");
    const auto ple_off = [](auto&& change, const char* what) {
        Graph g(false, false, {1}, Graph::Ring);
        check(g.supports_prefill_slice(), "supported with per-layer embeddings in the trunk");
        change(g);
        Result r;
        const Toks t = tokens(3, 1);
        check(!g.supports_prefill_slice() && !g.prefill_slot_slice_step(0, 0, t.data(), 3, true, r) && g.embeds == 0, what);
    };
    ple_off([](Graph& g) { g.ranks[0].layers[1].ple_conv_state = nullptr; }, "off if a PLE layer has no conv state");
    ple_off([](Graph& g) { g.cfg.layer_is_ple.push_back(true); }, "off if the file has a PLE layer behind the trunk");
    ple_off([](Graph& g) { g.ranks[0].layers.push_back({true, g.ranks[0].layers[1].ple_conv_state}); }, "off if one is loaded there");
    off([](Graph& g) { g.df2 = &g; }, "off with DFlash-2");
    off([](Graph& g) { g.mtp_draft = 1; }, "off with MTP");
    off([](Graph& g) { g.json = true; }, "off under J");

    Graph g;
    fill(g);
    const auto before = g.state(1);
    const Toks t = tokens(6, 2), nine = tokens(9, 2);
    Toks bad = t;
    bad[3] = 1000;
    const auto refused = [&](int slot, int pos0, const Toks& x, const char* what, bool send = true) {
        check(throws<Refused>([&] { (void)step(g, slot, pos0, x, true, send); }) && !g.has_active_prefill_slice() && g.state(1) == before, what);
    };
    refused(-1, 0, t, "slot -1");
    refused(3, 0, t, "slot out of range");
    refused(1, 4, t, "no tokens in the first call", false);
    refused(1, 4, {}, "empty chunk");
    refused(1, 4, nine, "a chunk longer than slot_chunk_rows()");
    refused(1, -1, t, "negative position");
    refused(1, 60, t, "rows beyond the context");
    refused(1, 3, t, "a position inside the slot");
    refused(1, 5, t, "a position behind the slot");
    refused(1, 4, bad, "token outside the vocabulary");
    g.devs[0].limit = g.devs[0].total_vram_bytes + 64;
    refused(1, 4, t, "no room for the buffers");
    g.devs[0].limit = size_t(1) << 30;
    (void)step(g, 0, 0, t, true);
    check(g.d_slice_res_stash && g.d_slice_xn_stash && !g.d_slice_conv_backup && !g.d_slice_ssm_backup, "a restart needs no backup");
    check(g.abort_prefill_slot_slice(), "abort");
    (void)step(g, 1, 4, t, true);
    check(g.d_slice_conv_backup && g.d_slice_ssm_backup, "a continued slot needs one");
    const size_t n = g.devs[0].allocs.size();
    while (!step(g, 1, 4, t, true).done) {}
    (void)step(g, 1, 10, t, true);
    check(g.devs[0].allocs.size() == n, "the buffers are reused");
}

// B70_PREFILL_LAYER_SLICE=1 and ple.layers=[1]: [0, 2), [2, 3), [3, 4), ... and the PLE conv state of the slot through WCA and errors.
void ple_slices() {
    for (const int stage : {Graph::Inline, Graph::Pool, Graph::Ring}) {
        Graph g(false, false, {1}, stage), ref(false, false, {1});
        g.prefill_layer_slice_ = 1;
        fill(g), fill(ref);
        const Toks t = tokens(6, 90);
        const auto before = g.state(1);
        check(before.ple.size() == size_t(Graph::kHc * 9) && std::any_of(before.ple.begin(), before.ple.end(), [](float v) { return v != 0; }),
              "the slot has a PLE conv state");
        std::vector<int> bounds;
        Result r;
        do {
            r = step(g, 1, 4, t, true);
            bounds.push_back(r.next_layer);
            if (bounds.size() == 1) check(g.state(1).ple != before.ple && g.state(1).hist == before.hist, "the first slice changes the PLE conv state");
        } while (!r.done);
        check(bounds == std::vector<int>{2, 3, 4, 5, 6}, "the first slice holds the PLE layer, the others one layer each");
        check(r.next_token == ref.wc(1, 4, t, true) && g.state(1) == ref.state(1), "equal to WC");

        const auto at = g.state(1);
        (void)step(g, 1, 10, t, true);
        check(g.d_slice_ple_conv_backup && g.abort_prefill_slot_slice() && g.state(1) == at, "WCA restores the PLE conv state");
        (void)step(g, 1, 10, t, true);
        g.fail_layer = 2;
        check(throws<std::runtime_error>([&] { (void)step(g, 1, 10, t, true); }) && g.state(1) == at, "so does an error in a later slice");
        g.fail_layer = -1;
    }
    for (const bool submit : {true, false}) {
        Graph g(false, false, {1}, Graph::Ring);
        fill(g);
        const auto before = g.state(1);
        (submit ? g.ple_uring.fail_submit : g.ple_uring.fail_finish) = true;
        check(throws<std::runtime_error>([&] { (void)step(g, 1, 4, tokens(6, 91), true); }) && g.state(1) == before && g.ple_uring.pending.empty(),
              "a ring that fails is drained and the slot rolled back");
    }
    {   // PLE without GDN: the backup does not hang on n_rec_layers
        Graph g(false, false, {1}, Graph::Ring);
        g.n_rec_layers = 0;
        fill(g);
        const auto before = g.state(1);
        (void)step(g, 1, 4, tokens(6, 92), true);
        check(!g.d_slice_conv_backup && !g.d_slice_ssm_backup && g.d_slice_ple_conv_backup, "only the PLE backup");
        check(g.abort_prefill_slot_slice() && g.state(1).ple == before.ple, "and it is copied back");
    }
}

// The bridge that the engine calls: a refusal is a flag and a text, never an exception.
void bridge() {
    Graph g(false, false, {1}, Graph::Ring);
    fill(g);
    const Toks t = tokens(6, 95);
    Result r;
    check(b70::qwen4_supports_prefill_slice(&g) && !b70::qwen4_supports_prefill_slice(nullptr), "supported");
    check(b70::qwen4_prefill_slot_slice_step(&g, 1, 3, t.data(), 6, true, r) && r.refused && !r.done && r.next_token == -1 &&
              std::string_view(r.refused_msg) == "Qwen4: prefill slice: the chunk must continue the slot or restart at zero" &&
              !b70::qwen4_has_active_prefill_slice(&g), "a refused first call");
    check(b70::qwen4_prefill_slot_slice_step(&g, 1, 4, t.data(), 6, true, r) && !r.refused && !r.refused_msg[0] && r.next_layer == 2,
          "the flag of the call before is cleared");
    check(b70::qwen4_prefill_slot_slice_step(&g, 1, 4, t.data(), 5, true, r) && r.refused && std::string_view(r.refused_msg).ends_with("logits 1)") &&
              b70::qwen4_has_active_prefill_slice(&g) && g.next_layer() == 2, "a refused later call keeps the chunk");
    g.fail_layer = 2;
    check(throws<std::runtime_error>([&] { (void)b70::qwen4_prefill_slot_slice_step(&g, 1, 4, t.data(), 6, true, r); }) &&
              !b70::qwen4_has_active_prefill_slice(&g), "a failure is an exception");
    g.fail_layer = -1;
    (void)b70::qwen4_prefill_slot_slice_step(&g, 1, 4, t.data(), 6, true, r);
    check(b70::qwen4_abort_prefill_slot_slice(&g) && !b70::qwen4_abort_prefill_slot_slice(&g), "WCA");
    bool rb_ok = true;
    check(!b70::qwen4_abort_prefill_slot_slice_checked(&g, &rb_ok) && !rb_ok, "checked WCA on idle");
    (void)step(g, 1, 0, t, true);
    check(b70::qwen4_abort_prefill_slot_slice_checked(&g, &rb_ok) && !rb_ok, "checked WCA clean abort");
    g.prefill_layer_slice_ = 0;
    check(!b70::qwen4_prefill_slot_slice_step(&g, 1, 4, t.data(), 6, true, r) && !r.refused, "not supported is not a refusal");
}

void heads_and_snapshots() {
    Graph g;
    fill(g);
    const int heads = g.heads;
    const Toks t = tokens(6, 3);
    Result r;
    while (!(r = step(g, 2, 3, t, false)).done) {}
    check(r.next_token == -1 && g.heads == heads, "no head without logits");

    // A checkpoint is saved where WR has planned it, after the last slice only.
    g.slot_lcp_target[2] = 15, g.slot_lcp_saved[2] = 9, g.slot_lcp_armed[2] = true;
    (void)step(g, 2, 9, t, true);
    (void)step(g, 2, 9, t, true);
    check(g.snapshots.empty(), "no snapshot before the chunk is done");
    check(step(g, 2, 9, t, true).done && g.snapshots == std::vector<std::pair<int, size_t>>{{2, 15}}, "snapshot at the target");
    check(g.slot_lcp_saved[2] == 15 && g.slot_lcp_target[2] == 0 && !g.slot_lcp_armed[2], "the plan is done");

    // A failure after the trunk, with the history already extended, still rolls back.
    g.slot_lcp_target[2] = 21, g.slot_lcp_armed[2] = true;
    const auto before = g.state(2);
    g.fail_snapshot = true;
    (void)step(g, 2, 15, t, true);
    (void)step(g, 2, 15, t, true);
    check(throws<std::runtime_error>([&] { (void)step(g, 2, 15, t, true); }) && g.state(2) == before, "a failed snapshot rolls back");
}

void reset_and_dead_card() {
    Graph g;
    fill(g);
    const Toks t = tokens(6, 4);
    (void)step(g, 1, 4, t, true);
    (void)step(g, 1, 4, t, true);
    g.reset();
    const Graph fresh;
    check(!g.has_active_prefill_slice() && !g.abort_prefill_slot_slice(), "R ends the chunk");
    check(g.state(1) == fresh.state(1), "R does not bring the backup into the empty slot");

    fill(g);
    (void)step(g, 1, 4, t, true);
    g.devs[0].q.fail_wait = 1;   // the copy back fails
    bool rb_failed = false;
    check(g.abort_prefill_slot_slice(&rb_failed) && rb_failed && g.slot_token_history[1].empty(),
          "a slot that cannot be restored reports rollback_failed and is emptied");
    check(throws<Refused>([&] { (void)step(g, 1, 4, t, true); }), "and does not go on at pos0");
    Graph ref;
    fill(ref);
    Result r;
    while (!(r = step(g, 1, 0, t, true)).done) {}
    check(r.next_token == ref.wc(1, 0, t, true), "but restarts at zero");
    fill(g);
    const auto before = g.state(1);
    g.devs[0].q.fail_wait = 0;   // the backup itself fails
    check(throws<std::runtime_error>([&] { (void)step(g, 1, 4, t, true); }) && !g.has_active_prefill_slice() && g.state(1) == before,
          "a failed backup changes nothing");
}

void fuzz() {
    std::mt19937 rng(13);
    const auto pick = [&](int n) { return int(rng() % unsigned(n)); };
    bool ok = true;
    int aborted = 0, finished = 0;
    for (int round = 0; round < 300; ++round) {
        const Layout& y = layouts[pick(int(std::size(layouts)))];
        Graph g(y.spec, y.f16, y.ple, y.stage), ref(y.spec, y.f16, y.ple);
        g.prefill_layer_slice_ = 1 + pick(7);
        for (int chunk = 0; chunk < 6; ++chunk) {
            const int slot = pick(3);
            const int len = int(ref.slot_token_history[slot].size());
            const int pos0 = pick(4) == 0 ? 0 : len;
            const Toks t = tokens(1 + pick(Graph::kCap), pick(1000));
            if (pos0 + int(t.size()) > Graph::kCtx) break;
            const bool logits = pick(2) == 0, stop = pick(3) == 0;
            int left = 1 + pick(4);
            for (;;) {
                const Result r = step(g, slot, pos0, t, logits);
                if (r.done) {
                    ok &= r.next_token == ref.wc(slot, pos0, t, logits);
                    ++finished;
                    break;
                }
                const int s = (slot + 1 + pick(2)) % 3, pos = int(ref.slot_token_history[s].size());
                if (pos < Graph::kCtx) ok &= g.w(s, pos, chunk) == ref.w(s, pos, chunk);
                if (stop && --left == 0) {
                    ok &= g.abort_prefill_slot_slice();
                    if (pos0 == 0) ref.empty_slot(slot);
                    ++aborted;
                    break;
                }
            }
            for (int s = 0; s < 3; ++s) ok &= g.state(s) == ref.state(s);
        }
    }
    check(ok, "300 random sessions equal WC and W alone");
    check(aborted > 100 && finished > 100, "the sessions finish and drop chunks");
}

void mutants() {
    check(all_scenarios(), "no mutation: every scenario holds");
    const auto caught = [](bool b70::Mutation::*flag, const char* what) {
        mut = {};
        mut.*flag = true;
        bool ok = false;
        try { ok = all_scenarios(); } catch (const std::exception&) {}
        mut = {};
        check(!ok, what);
    };
    caught(&b70::Mutation::no_rollback, "mutant caught: GDN state not rolled back");
    caught(&b70::Mutation::no_zero, "mutant caught: a restart does not zero the GDN state");
    caught(&b70::Mutation::no_mismatch_check, "mutant caught: a different request goes on");
    caught(&b70::Mutation::no_xn_stash, "mutant caught: d_hc_xn not stashed");
    caught(&b70::Mutation::no_res_stash, "mutant caught: d_res_hc not stashed");
    caught(&b70::Mutation::no_carry, "mutant caught: packed residual and norm flags lost");
    caught(&b70::Mutation::no_slot_check, "mutant caught: W on the active slot");
    caught(&b70::Mutation::no_ple_rollback, "mutant caught: PLE conv state not rolled back");
    caught(&b70::Mutation::no_ple_zero, "mutant caught: a restart does not zero the PLE conv state");
    caught(&b70::Mutation::late_ple_zero, "mutant caught: a later slice zeroes the PLE conv state");
    caught(&b70::Mutation::short_first_slice, "mutant caught: a PLE layer behind the first slice");
}

std::string read(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}
std::string between(const std::string& s, std::string_view from, std::string_view to) {
    const size_t a = s.find(from);
    const size_t b = a == s.npos ? a : s.find(to, a + from.size());
    return b == s.npos ? std::string() : s.substr(a + from.size(), b - a - from.size());
}

void source_contracts() {
    const auto tests = std::filesystem::path(__FILE__).parent_path();
    const std::string graph = read(tests / "../src/models/qwen4_graph.hpp"), self = read(__FILE__), engine = read(tests / "../tools/b70_engine.cpp"),
                      api = read(tests / "../src/models/qwen4_wide_cache_api.hpp");
    const std::string start = "    // ---- K1 phase 2, serve `WCS` / `WCA`: see qwen4_prefill_slot_slice_step().";
    const std::string real = between(graph, start, "    int32_t slot_chunk_pass(int slot");
    const std::string copy = between(between(self, "    // BEGIN verbatim qwen4_graph.hpp\n", "    // END verbatim qwen4_graph.hpp\n") + "@", start, "@");
    check(!real.empty() && real == copy, "the tested block is that of qwen4_graph.hpp");
    const std::string bridge_start = "// K1 phase 2: layer-sliced prompt chunks behind WCS and WCA.";
    const std::string tu = between(read(tests / "../src/models/qwen4_tu.cpp"), bridge_start, "// Check every tensor before GPU allocation.");
    check(!tu.empty() && tu == between(between(self, "// BEGIN verbatim qwen4_tu.cpp\n", "// END verbatim qwen4_tu.cpp\n") + "@", bridge_start, "@"),
          "the tested bridge is that of qwen4_tu.cpp");
    const auto has = [](const std::string& s, std::string_view what) { return s.find(what) != s.npos; };
    check(has(graph, "validate_wide_rows(tokens, slots, pos_arr, B);\n        refuse_active_slice(slots, B);"), "W / WN guard");
    check(has(graph, "validate_wide_rows(cur_tokens, slots, positions, B);\n        refuse_active_slice(slots, B);"), "WM guard");
    check(has(graph, "bool skip_head) {\n        refuse_active_slice(nullptr, 0);\n        return wide_xmx_prefill_on"), "WC guard");
    check(has(between(graph, "WidePrefixRestoreResult restore_wide_slot_prefix(", "find_longest_prefix"), "refuse_active_slice(&slot, 1);"), "WR guard");
    check(has(between(graph, "int32_t forward_chunk(const int32_t* tokens", "const bool has_picture"), "refuse_active_slice(nullptr, 0);"), "F guard");
    check(has(between(graph, "void reset_for_layout(size_t state_width) {", "cur_pos = 0;"), "slice_job_ = {};"), "R drops the chunk");
    check(has(graph, "for (int l = layer_start; l < l_end; ++l) {") && has(graph, "int layer_start = 0, int layer_end = -1, SliceCarry* carry = nullptr"),
          "layer range of the trunk");
    for (const char* name : {"qwen4_supports_prefill_slice(", "qwen4_has_active_prefill_slice(", "qwen4_prefill_slot_slice_step(",
                             "qwen4_abort_prefill_slot_slice_checked("})
        check(has(engine, std::string("b70::") + name) && has(api, name), name);
    check(has(api, "qwen4_abort_prefill_slot_slice("), "qwen4_abort_prefill_slot_slice(");
    check(has(between(engine, "auto failed = [&]", "needs_reset = true;"), "starts_with(b70::kQwen4ActiveSliceText)"), "a refusal does not need R");
    check(has(engine, "if (aborted) eng.cur_pos = eng.graph->current_pos();") &&
              has(engine, "if (rollback_failed) {"),
          "WCA refreshes cur_pos and forces R on rollback failure");
    check(has(between(graph, "int32_t prefill_slot_chunk(", "validate_token_ids("), "refuse_active_slice(nullptr, 0);"),
          "WC refuses active slice before continuity check");
    check(has(between(graph, "bool set_runtime_option(", "return true;"), "slice_job_.active"), "set_runtime_option checks slice_job_.active");
    check(has(between(graph, "bool set_quality_mode(", "return true;"), "slice_job_.active"), "set_quality_mode checks slice_job_.active");
    check(has(engine, "if (q4.refused) {\n                            reply(\"@@ERR bad_wide_args \" + one_line(q4.refused_msg));"), "nor does one of WCS");
    const size_t include = api.find("#include");
    check(include == api.find("#include <cstdint>\n") && api.find("#include", include + 1) == api.npos && !has(api, "Refused :"),
          "the API header includes <cstdint> only");
    check(has(graph, "if (has_ple && !resume && !async_ple_inflight && !defer_ple_to_l0) {") &&
              has(graph, "slice_ple_end() < 0 || (resume ? layer_start : l_end) < slice_ple_end() ||"), "no PLE staging in a later slice");
}

} // namespace

int main() {
    source_contracts();
    gate_and_requests();
    for (const Layout& y : layouts)
        for (int slot = 0; slot < 3; ++slot)
            for (const int pos0 : {0, 5 - slot}) {
                for (const int slice : {1, 2, 4, 5, 6, 9, 1 << 30})
                    for (const bool logits : {false, true}) check(same_as_wc(y, slot, pos0, logits, slice), "slices equal WC, with W in between");
                for (const End e : ends)
                    for (int done = 0; done < 3; ++done) check(rolls_back(y, slot, pos0, done, e), "a dropped chunk leaves pos0 rows");
            }
    check(refuses_mismatch(), "a different request is refused, the chunk goes on");
    check(refuses_others(), "W on the slot and WC are refused");
    ple_slices();
    bridge();
    heads_and_snapshots();
    reset_and_dead_card();
    fuzz();
    mutants();
    std::printf("%s: %d/%d checks\n", failures ? "FAIL" : "PASS", checks - failures, checks);
    return failures ? 1 : 0;
}
