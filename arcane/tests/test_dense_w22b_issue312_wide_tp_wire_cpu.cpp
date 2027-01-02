// #312. Run DenseGraph's actual forward paths on synchronous CPU queues. Use fixed
// rank partials instead of model projections to isolate the TP wire from GEMM dispatch.
#include "gguf.hpp"
#include "model_graph.hpp"
#include "prof_step_stub.hpp"
#include "prompt_lookup.hpp"
#include "tp_allreduce.hpp"
#include "xe2_host_cache.hpp"
#include <cassert>
#include <iostream>

namespace sycl {
using half = uint16_t;
using float4 = float __attribute__((vector_size(16)));
template<int> struct range { size_t n; };
template<int> using id = std::array<size_t, 1>;
template<int> struct nd_range { size_t n, wg; };
template<int> struct nd_item {
    size_t i;
    size_t get_global_linear_id() const { return i; }
    size_t get_global_id(int) const { return i; }
};
struct event {};
struct queue {
    bool is_in_order() const { return true; }
    void wait() {}
    void wait_and_throw() {}
    queue& memcpy(void* dst, const void* src, size_t bytes) {
        std::memcpy(dst, src, bytes);
        return *this;
    }
    void parallel_for(range<1> n, auto f) {
        for (size_t i = 0; i < n.n; ++i) f(id<1>{i});
    }
    event parallel_for(nd_range<1> n, auto f) {
        for (size_t i = 0; i < n.n; ++i) f(nd_item<1>{i});
        return {};
    }
};
}

namespace b70 {
struct GqaSplitKWorkspace {};
bool xebit4_int8_prefill_enabled() { return false; }
namespace hc_glue {
void copy_slice(sycl::queue& q, bool restore, void* dev, uint8_t* host, size_t n, bool, void*, int) {
    if (restore) q.memcpy(dev, host, n);
    else q.memcpy(host, dev, n);
}
#include "cache.inc"
}

struct DeviceContext {
    sycl::queue q;
    std::vector<float> x, partial, logits;
    std::vector<uint16_t> wire, k, v;
    int32_t tokens[256]{}, slots[64]{}, pos[64]{}, argmax[64]{};
    template<class T> T* alloc_dev(size_t n) {
        wire.resize(n);
        return wire.data();
    }
};

void launch_tp_pack_bf16(sycl::queue&, const float* src, uint16_t* wire, size_t n) {
    assert(n % 16 == 0);
    std::transform(src, src + n, wire, tp_f32_to_bf16_rne);
}
sycl::float4 tp_p2p_load_bf16x4(const uint16_t* p, size_t i) {
    sycl::float4 v{};
    for (int j = 0; j < 4; ++j) v[j] = tp_bf16_to_f32(p[4*i+j]);
    return v;
}
#include "peer.inc"

static int reductions, wide_steps, serial_steps;
constexpr float partials[] = {1.00390625f, 0.001953125f, 0.f, 0.f};
constexpr float exact = 1.005859375f, rounded = 1.001953125f;

struct TPAllReduce {
    static constexpr int DIAG_OTHER = 0;
    bool p2p_ready = false, p2p_gpu_ready = true, p2p_bf16_storage = false;
    bool p2p_gpu_barrier_enabled = true, diag_on = false;
    size_t p2p_gpu_max_elems = 65536, bf16_cap = 0;
    int tp = 1;
    struct { void abort() { assert(false); } void arrive(const char*) {} } barrier;
    std::vector<float> src[4];
    std::vector<uint16_t> packed[4];
    struct Call { size_t count; bool bf16, verify; };
    std::vector<Call> calls;
#include "transport.inc"

    void init(int ranks, size_t n) {
        tp = ranks;
        bf16_cap = std::min(n, TP_BF16_WIRE_MAX_ELEMS);
        for (int r = 0; r < tp; ++r) {
            src[r].assign(n, partials[r]);
            packed[r].assign(bf16_cap, tp_f32_to_bf16_rne(partials[r]));
        }
    }
    bool init_l0(auto&) { return false; }
    bool init_p2p(auto&, auto&, size_t, std::string*, bool storage) {
        p2p_bf16_storage = storage;
        return p2p_ready = true;
    }
    void run_parallel(auto run) {
        calls.clear();
        for (int r = 0; r < tp; ++r) run(r);
    }
    void record(int r, size_t n, bool bf16) {
        assert(r == int(calls.size()/2));
        calls.push_back({n, bf16, verify_mode_on()});
        ++reductions;
    }
    void allreduce_p2p_rank_custom(int r, sycl::queue& q, uint32_t phase, size_t n,
                                  auto, auto reduce, void*, void*, int, bool bf16) {
        assert(has_p2p() && phase == calls.size() % 2);
        record(r, n, bf16);
        if (bf16) {
            assert(p2p_bf16_would_run(n, q));
            const uint16_t* peers[4]{};
            for (int i = 0; i < tp; ++i) peers[i] = packed[i].data();
            reduce(peers, nullptr);
        } else {
            const float* peers[4]{};
            for (int i = 0; i < tp; ++i) peers[i] = src[i].data();
            reduce(peers, nullptr);
        }
    }
    void allreduce_sum_bf16_rank(int r, sycl::queue&, uint16_t* wire, size_t n, auto) {
        assert(!has_p2p() && n <= bf16_cap && wire[n-1] == packed[r][n-1]);
        record(r, n, true);
        const uint16_t* peers[4]{};
        for (int i = 0; i < tp; ++i) peers[i] = packed[i].data();
        tp_reduce_bf16_scalar(wire, peers, tp, 0, n);
    }
    void sum_overwrite_rank(int r, sycl::queue&, float* dst, size_t n) {
        assert(!has_p2p());
        record(r, n, false);
        if (tp == 2) reduce_sum_f32_2_scalar(dst, src[0].data(), src[1].data(), n);
        else reduce_sum_f32_4_scalar(dst, src[0].data(), src[1].data(), src[2].data(), src[3].data(), n);
    }
};

struct DevWeight { int type = 0; void* ptr = nullptr; size_t nbytes = 0; };
struct InlineTokens8 { int32_t ids[8]; };
void launch_add_inplace(sycl::queue&, float* x, const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] += p[i];
}
void launch_rmsnorm(auto&&...) {}
void launch_split_qkv(auto&&...) {}
void launch_head_rmsnorm(auto&&...) {}
void launch_rope_wide(auto&&...) {}
void launch_rope(auto&&...) {}
void launch_attn_temp_scale_q(auto&&...) {}
void launch_kv_write_wide_f16(auto&&...) {}
void launch_kv_write_wide_q8(auto&&...) {}
void launch_kv_write_f16(auto&&...) {}
void launch_kv_write_q8(auto&&...) {}
template<bool> void launch_gqa_attn_wide_impl(auto&&...) {}
template<bool> void launch_gqa_attn_impl(auto&&...) {}
namespace kernel_plan { template<bool = false> int ops_dispatch_plan() { return 0; } inline int gemv_runtime_plan() { return 0; } }
void launch_moe_route(auto&&...) {}
void launch_moe_ffn(auto&&...) {}
void launch_swiglu(auto&&...) {}

struct DenseGraph : ModelGraphBase {
    size_t total_vram_bytes() const override { return 0; }
    int32_t sample_last_row_1rank(auto&&...) { std::abort(); }
    bool head_verify = false;
    void launch_embed_lookup(sycl::queue&, int, void*, const int32_t*, float* x, int m, int e, auto...) {
        std::fill_n(x, m*e, tp == 1 ? 2*exact : 0.f);
    }
    void launch_gemm(sycl::queue&, int, void*, float*, float* dst, int, int, int m, auto...) {
        for (int r = 0; r < tp; ++r)
            if (dst == ranks[r].d_partial) std::fill_n(dst, m*cfg.n_embd, partials[r]);
        if (dst != ranks[0].d_logits) return;
        head_verify = verify_mode_on();
        for (int i = 0; i < m; ++i) {
            dst[i*cfg.vocab_size] = ranks[0].d_x[i*cfg.n_embd];
            dst[i*cfg.vocab_size+1] = 2*partials[0]; // competitor between the two sums
        }
    }
    void launch_argmax_batched(sycl::queue&, float* logits, int m, int vocab, int32_t* out) {
        for (int i = 0; i < m; ++i) out[i] = logits[i*vocab] < logits[i*vocab+1];
    }
    void launch_argmax(sycl::queue& q, float* logits, int vocab, int32_t* out) {
        launch_argmax_batched(q, logits, 1, vocab, out);
    }

#include "graph.inc"

public:
    DenseGraph(int count, bool p2p, int slots, int e) {
        tp = count;
        wide_slots = slots;
        cfg.n_embd = e;
        cfg.head_dim = 1;
        cfg.vocab_size = 8;
        h_local = kv_local = 1;
        const size_t partial_elems = size_t(e) * std::max(16, slots);
        const bool request_p2p = p2p;
        hc.cache.configure(true, 1<<20, 1);
        devs.resize(tp);
        ranks.resize(tp);
        for (int r = 0; r < tp; ++r) {
            auto& d = devs[r];
            auto& rk = ranks[r];
            d.x.resize(partial_elems);
            d.partial.resize(2*partial_elems, partials[r]);
            d.logits.resize(64*cfg.vocab_size);
            d.k.resize(slot_ctx);
            d.v.resize(slot_ctx);
            rk.layers.resize(1);
            rk.layers[0].k_f16 = d.k.data();
            rk.layers[0].v_f16 = d.v.data();
            rk.d_x = d.x.data();
            rk.d_partial = d.partial.data();
            if (p2p) rk.p2p_partial.bind(rk.d_partial, partial_elems);
            rk.d_logits = d.logits.data();
            rk.d_tokens = d.tokens;
            rk.d_slots = d.slots;
            rk.d_pos = d.pos;
            rk.d_argmax = d.argmax;
        }
#include "init.inc"
    }

    void check(int m, bool bf16, bool verify) const {
        assert(!verify_mode_on() && head_verify == verify);
        assert(allreduce.calls.size() == size_t(tp == 1 ? 0 : 2*tp));
        for (auto c : allreduce.calls)
            assert(c.count == size_t(m)*cfg.n_embd && c.bf16 == bf16 && c.verify == verify);
        // Host staging rounds the reduced sum back to BF16 as well.
        const float sum = !bf16 ? exact : allreduce.has_p2p() ? rounded : 1.f;
        for (const auto& rk : ranks)
            for (int i = 0; i < m; ++i)
                assert(rk.d_x[(i+1)*cfg.n_embd-1] == 2*sum);
        for (int i = 0; i < m; ++i) {
            assert(ranks[0].d_logits[i*cfg.vocab_size] == 2*sum);
            assert(ranks[0].d_argmax[i] == int(bf16));
        }
    }
    void label(bool bf16) const {
        std::string prefix = allreduce.has_p2p() ? "p2p-" : "";
        assert(decode_wire_active() == prefix + (bf16 ? "bf16" : "f32"));
        assert(hc_key().bf16_wire == bf16);
    }
};

void wide(int tp, bool p2p, int slots, int e, QualityMode mode, DecodeWire wire) {
    DenseGraph g(tp, p2p, slots, e);
    assert(!g.set_quality_mode(int(QualityMode::Speed), 0, 0));
    assert(g.set_quality_mode(int(mode), 0, 0));
    assert(g.set_runtime_option("decode_wire", int(wire)) == (wire != DecodeWire::BF16));
    assert(!g.set_runtime_option("prompt_lookup", 7));
    assert(!g.allreduce.p2p_bf16_storage);
    for (const auto& d : g.devs) assert(d.wire.empty());
    g.label(false);
    int32_t tokens[64]{}, ids[64]{}, pos[64]{}, out[64]{};
    // Replay slot zero alone and interleaved. Move it to the end so a fresh
    // co-tenant can occupy row zero. Warm the slot both via serial and wide calls.
    std::vector<int> widths{slots, 1, 2, std::min(8, slots), 1};
    for (int m = slots; m >= 1; --m) widths.push_back(m);
    for (bool warm : {false, true}) {
        // The policy must hold even if a peer mailbox provides spare BF16 storage.
        if (warm && p2p) g.allreduce.p2p_bf16_storage = true;
        for (bool alone : {true, false}) {
            g.reset();
            std::fill_n(tokens, 64, 0);
            if (warm) {
                g.prefill_tokens(tokens, 3, 2);
                assert(g.cur_pos == 3);
                assert(g.forward_chunk(tokens, 1, true) == 0);
                g.check(1, false, true);
            }
            int target_pos = warm ? 4 : 0;
            for (int width : widths) {
                const int m = alone ? 1 : width;
                for (int i = 0; i < m; ++i) {
                    ids[i] = target_pos % 2 ? m - 1 - i : i;
                    pos[i] = ids[i] == 0 ? target_pos : g.wide_slot_len[ids[i]];
                    if (ids[i] == 1) pos[i] = 0; // fresh arrival beside a continuing slot
                    tokens[i] = ids[i] % 8;
                }
                g.forward_wide_batch(tokens, ids, pos, m, out);
                g.check(m, false, false);
                g.label(false);
                assert(out[target_pos % 2 ? m-1 : 0] == 0);
                ++target_pos;
                assert(g.wide_slot_len[0] == target_pos);
                assert(!g.set_runtime_option("decode_wire", int(DecodeWire::F32)));
                assert(!g.set_quality_mode(0, 0, 0));
                ++wide_steps;
            }
        }
    }
}

void serial(int tp, bool p2p, int e, QualityMode mode, DecodeWire wire, bool eligible) {
    DenseGraph g(tp, p2p, 1, e);
    assert(g.set_quality_mode(int(mode), 0, 0));
    const bool allowed = mode != QualityMode::Lossless || wire != DecodeWire::BF16;
    assert(g.set_runtime_option("decode_wire", int(wire)) == allowed);
    if (allowed && wire == DecodeWire::BF16) assert(!g.set_quality_mode(0, 0, 0));
    const bool single = tp > 1 && mode == QualityMode::Balanced && wire != DecodeWire::F32 && eligible;
    g.label(single);
    for (const auto& d : g.devs)
        assert(d.wire.size() == (tp > 1 && !p2p && eligible ? std::min(size_t(e)*8, size_t(65536)) : 0));
    for (int depth : {0, 1, 7, 0}) {
        g.reset();
        assert(g.set_runtime_option("prompt_lookup", depth));
        const bool bf16 = single && (depth+1)*e <= 65536;
        g.label(bf16);
        int32_t prefix[] = {2,3,4, 0,0,0,0,0,0,0, 2,3};
        std::fill_n(prefix+3, 7, int(bf16));
        // Position zero and all prefill rows (including a single-row tail) stay FP32.
        assert(g.forward_chunk(prefix, 1, true) == 0);
        g.check(1, false, true);
        g.reset();
        g.hc.cache.clear();
        for (int m = 1; m <= depth+1; ++m) {
            g.reset();
            g.prefill_tokens(prefix, std::size(prefix), 11);
            assert(g.hc.last.restored == (m == 1 ? 0 : std::size(prefix)));
            if (m == 1) g.check(1, false, true);
            assert(!g.set_runtime_option("prompt_lookup", 0));
            std::vector<int32_t> out;
            int drafted, accepted;
            g.decode_step_mtp(4, m, out, &drafted, &accepted, nullptr);
            assert(drafted == m-1 && accepted == drafted && out == std::vector<int32_t>(m, int(bf16)));
            assert(g.cur_pos == 12+m);
            g.check(m, bf16, true);
            g.label(bf16);
            // A miss immediately after a hit must use the same wire.
            g.decode_step_mtp(7, 8, out, &drafted, &accepted, nullptr);
            assert(!drafted && !accepted && out == std::vector<int32_t>{int(bf16)});
            g.check(1, bf16, true);
            serial_steps += 2;
        }
        // An outer VerifyScope does not turn ordinary multi-row prompt work into decode.
        {
            VerifyScope scope;
            assert(g.forward_chunk(prefix, 2, true) == 0);
        }
        for (auto c : g.allreduce.calls) assert(!c.bf16);
    }
    if (p2p && single) {
        g.reset();
        g.allreduce.p2p_gpu_barrier_enabled = false;
        g.label(false);
        g.hc_after_restore(4);
        int32_t token = 4;
        assert(g.forward_chunk(&token, 1, true) == 0);
        g.check(1, false, true);
    }
}
} // namespace b70

int main() {
    using namespace b70;
    for (int tp : {1, 2, 4}) {
        for (bool p2p : {false, true}) {
            if (tp == 1 && p2p) continue;
            for (auto mode : {QualityMode::Lossless, QualityMode::Balanced}) {
                for (auto wire : {DecodeWire::Auto, DecodeWire::F32, DecodeWire::BF16}) {
                    wide(tp, p2p, 2, 2048, mode, wire);
                    wide(tp, p2p, 8, 2048, mode, wire);
                    serial(tp, p2p, 2048, mode, wire, true);
                }
            }
            if (tp == 1) continue;
            wide(tp, p2p, 64, 2048, QualityMode::Balanced, DecodeWire::Auto);
            for (int e : {2032, 2049, 8192, 8208})
                serial(tp, p2p, e, QualityMode::Balanced, DecodeWire::BF16, p2p || e >= 8192);
        }
    }
    std::cout << "PASS " << wide_steps << " wide steps, " << serial_steps << " serial lookup steps, "
              << reductions << " rank reductions\n";
}
