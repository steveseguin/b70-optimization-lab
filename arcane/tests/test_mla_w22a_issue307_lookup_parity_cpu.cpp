// #307. methods.inc contains the production graph, including forward_rows,
// attention, sum_and_add_residual_rank, sampling, commit and prefill. Device
// launches below record dispatch and model causal KV with a rolling checksum.
#include "prof_step_stub.hpp"
#include "xe2_host_cache.hpp"
#include "support.inc"

namespace sycl {
using half = uint16_t;
using float4 = float __attribute__((vector_size(16)));
template<int> struct range { size_t size; };
template<int> using id = std::array<size_t, 1>;
}

struct CpuDevice : Device {
    struct Queue : sycl::queue {
        template<class F> void parallel_for(sycl::range<1> n, F f) {
            for (size_t i = 0; i < n.size; ++i) f(sycl::id<1>{i});
        }
    } q;
};

namespace hc_glue {
void copy_slice(sycl::queue& q, bool restore, void* dev, uint8_t* host, size_t n, bool, void*, int) {
    if (restore) q.memcpy(dev, host, n);
    else q.memcpy(host, dev, n);
}
}

struct Row {
    int pos;
    bool verify, prefill, allow_dpas, use_dpas;
    bool operator==(const Row&) const = default;
};
namespace b70 { inline void prof_emit() {} }   // passed on by the graph, never called here
namespace mla {
enum class MlaKvFormat { FP16, Q8_0 };
static std::vector<Row> rows;
bool launch_mla_head_gemv(auto&&...) { return true; }
bool launch_mla_rope_kv_write(auto&&...) { return true; }
bool launch_mla_absorbed_prefill_dpas(sycl::queue& q, float*, MlaKvFormat, auto, auto, auto, float*,
                                      int M, int pos, int, float, bool, auto) {
    if (!q.id)
        for (int i = 0; i < M; ++i) rows.push_back({pos+i, verify_mode_on(), true, false, false});
    return true;
}
bool launch_mla_absorbed_decode(sycl::queue& q, const float* Q, MlaKvFormat kv_fmt,
        const sycl::half* kv_lat_f16, const int8_t* kv_lat_q8, sycl::half*, float*, int M, int pos,
        int, int, int, float, int kv_stride, int, float*, size_t, bool allow_dpas, auto) {
#include "dpas.inc"
    for (int i = 0; i < M; ++i) {
        assert(detail::mla_split_block_size(pos+1) == detail::mla_split_block_size(pos+i+1));
        if (!q.id) rows.push_back({pos+i, verify_mode_on(), false, allow_dpas, use_dpas});
    }
    return true;
}
}

void launch_tp_pack_bf16(sycl::queue&, const float* src, uint16_t* wire, size_t count) {
    assert(count && count % 4 == 0);
    for (size_t i = 0; i < count; ++i) wire[i] = tp_f32_to_bf16_rne(src[i]);
}
sycl::float4 tp_p2p_load_bf16x4(const uint16_t* p, size_t i) {
    sycl::float4 v{};
    for (int j = 0; j < 4; ++j) v[j] = tp_bf16_to_f32(p[4*i+j]);
    return v;
}
void launch_add_inplace(auto&&...) {}
void launch_rmsnorm(auto&&...) {}

struct TPAllReduce {
    static constexpr int DIAG_OTHER = 0;
    size_t bf16_cap = TP_BF16_WIRE_MAX_ELEMS, p2p_gpu_max_elems = 65536;
    bool p2p_ready = false, p2p_bf16_storage = true, p2p_gpu_ready = true;
    bool p2p_gpu_barrier_enabled = false, diag_on = false, p2p_gpu_pending[4]{};
    struct { bool aborted = false; void abort() { aborted = true; } } barrier;
    int tp = 1;
    struct Wire {
        bool mailbox, bf16;
        bool operator==(const Wire&) const = default;
    };
    std::vector<Wire> wires;
#include "transport.inc"
    void run_parallel(auto run) {
        wires.clear();
        for (int r = 0; r < tp; ++r) run(r);
        assert(wires.size() == size_t(tp > 1 ? 2*tp : 0));
        for (auto w : wires) assert(w == wires.front());
    }
    void enqueue_p2p_timeout(int, sycl::queue&) {}
    void check_p2p_timeout(int r) { p2p_gpu_pending[r] = false; }
    void reset_p2p_status() {}
    void allreduce_p2p_rank_custom(int r, sycl::queue& q, uint32_t phase, size_t count,
                                  auto, auto, void*, void*, int, bool bf16) {
        assert(phase == wires.size() % 2);
        const bool mailbox = p2p_gpu_barrier_would_run(count, q);
        assert(!bf16 || p2p_bf16_would_run(count, q));
        p2p_gpu_pending[r] = mailbox;
        wires.push_back({mailbox, bf16});
    }
    void allreduce_sum_bf16_rank(int, sycl::queue&, uint16_t* wire, size_t count, auto) {
        assert(count <= bf16_cap && wire[count-1] == tp_f32_to_bf16_rne(1.00390625f));
        wires.push_back({false, true});
    }
    void sum_overwrite_rank(int, sycl::queue&, float*, size_t) { wires.push_back({false, false}); }
};

struct MlaMoeGraph : ModelGraph {
    static constexpr int TP_MAX_RANKS = 4;
    struct DevWeight { int N = 0, type = 0; void* ptr = nullptr; size_t nbytes = 0; };
    GraphProf prof_{"mla_moe"};
    struct InlineTokens8 { int32_t ids[8]; };
    struct {
        int n_embd = 2048, vocab_size = vocab, key_length_mla = 192, value_length_mla = 128;
        int q_lora_rank = 0, expert_count = 8, expert_used_count = 2;
        float rms_eps = 0, mla_attn_scale = 1;
    } cfg;
    int tp, cur_pos = 0, max_ctx = 4200, heads = 1, yarn = 0, prefill_dpas_min_wgs = 0;
    size_t scratch_floats = 0;
    bool layouts_valid = true, in_prefill = false, q8_kv = false;
    bool lossless_prefill_xmx = true, prefill_dpas = true, head_gemm_xmx = true;
    const uint8_t* restore_blob = nullptr;
    TPAllReduce tp_comm;
    std::vector<CpuDevice> devs;
    struct Rank;
    std::vector<Rank> ranks;
    std::vector<std::vector<uint32_t>> kv;
    int mismatch = -1, json_start = -1, dead = -1;
    static void check_reserve(const Device&) {}
    bool set_quality_mode(int, int, float) override { return false; }
    HostCacheKey hc_key() const { return {}; }
    size_t hc_visit(int r, int pos, auto emit) {
        const size_t bytes = pos * sizeof(uint32_t);
        emit(kv[r].data(), 0, bytes, false);
        return bytes;
    }
    void ffn(int r, const auto&, int M, bool bf16, ProfSection&) {
        if (tp > 1) sum_and_add_residual_rank(r, size_t(M)*cfg.n_embd, bf16);
        else assert(!bf16);
    }
    void launch_embed_lookup(sycl::queue& q, int, void*, const int32_t* tokens, float*, int M,
                             int, float, InlineTokens8 in) {
        const auto* input = tokens ? tokens : in.ids;
        auto& state = kv[q.id];
        for (int i = 0; i < M; ++i) {
            const int p = cur_pos+i;
            state[p] = (p ? state[p-1] : 0u) * 16777619u + input[i] + 1u;
        }
        next_pos = cur_pos + M;
    }
    int next_pos = 0;
    void project(sycl::queue& q, const auto& w, const float*, float* out, int M, bool = false) const {
        if (out != ranks[q.id].logits) return;
        for (int i = 0; i < M; ++i) {
            const int p = next_pos - M + i;
            const uint32_t hash = kv[q.id][p];
            const uint32_t next = hash - (p ? kv[q.id][p-1]*16777619u : 0u);
            int tok = p == mismatch ? vocab-1 : int(next % vocab);
            if (json_start >= 0) tok = p == json_start ? '{' : p == json_start+1 ? '}' : 256;
            auto* row = out + i*w.N;
            std::fill_n(row, w.N, -std::numeric_limits<float>::infinity());
            // The repetition penalty on a draft ancestor must also match serial.
            if (q.id == 0 && p != dead) row[4] = 0.5f;
            const int local = tok - q.id*vocab/tp;
            if (p != dead && local >= 0 && local < w.N) row[local] = float(1 + hash % 65536);
        }
    }

#include "methods.inc"

    MlaMoeGraph(int count = 1, bool p2p = false, int num_slots = 1, int width = 2048)
        : tp(count), devs(tp), ranks(tp), kv(tp, std::vector<uint32_t>(max_ctx)) {
        cfg.n_embd = width;
        tp_comm.tp = tp;
        tp_comm.p2p_ready = tp_comm.p2p_gpu_barrier_enabled = p2p;
#include "init.inc"
        logits_capacity_ = 1;
        for (int r = 0; r < tp; ++r) {
            auto& d = devs[r];
            d.q.id = r;
            auto& rk = ranks[r];
            rk.layers.resize(1);
            rk.lm_head.N = (r+1)*vocab/tp - r*vocab/tp;
            rk.logits = d.alloc_dev<float>(rk.lm_head.N);
            rk.tokens = d.alloc_dev<int32_t>(chunk_limit);
            rk.kv = d.alloc_dev<float>(kv_width);
            const size_t elems = size_t(width)*chunk_limit;
            rk.x = d.alloc_dev<float>(elems);
            std::fill_n(rk.x, elems, 0.f);
            rk.partial = d.alloc_dev<float>(2*elems);
            std::fill_n(rk.partial, 2*elems, 1.00390625f);
            rk.p2p_partial.bind(rk.partial, elems);
            rk.q_absorbed = queries;
            rk.o_lat = output;
            rk.layers[0].kv_f16 = latent_kv;
        }
        configure_lookup(0);
    }
    alignas(64) static inline float queries[chunk_limit*kv_width], output[chunk_limit*latent];
    alignas(64) static inline sycl::half latent_kv[kv_width];

    void verify(int pos, int M) {
        cur_pos = pos;
        int32_t input[kVerifyChunkMax]{}, picked[kVerifyChunkMax]{};
        mla::rows.clear();
        forward_verify_batch(input, M, picked, nullptr);
        assert(!verify_mode_on() && int(mla::rows.size()) == M);
    }
};

constexpr int boundaries[] = {511, 512, 1023, 1024, 2046, 2047, 2048, 2049};

static void dispatch_census() {
    MlaMoeGraph g;
    assert(g.set_runtime_option("prompt_lookup", 7));
    for (auto mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) {
        g.quality_mode_ = mode;
        std::vector<Row> serial;
        for (int pos = 1; pos <= 4103; ++pos) {
            g.verify(pos, 1);
            const bool dpas = mode != QualityMode::Lossless && pos >= 2048;
            assert((mla::rows[0] == Row{pos, true, false, dpas, dpas}));
            serial.push_back(mla::rows[0]);
        }
        int issue_rows = 0, all_rows = 0;
        for (int pos = 1; pos <= 4096; ++pos) {
            for (int m = 2; m <= kVerifyChunkMax; ++m) {
                g.verify(pos, m);
                assert(std::equal(mla::rows.begin(), mla::rows.end(), serial.begin()+pos-1));
                if (m <= 5) issue_rows += m;
                all_rows += m;
            }
        }
        assert(issue_rows == 57344);
        std::printf("mode=%d serial vs verify: 0/%d differing rows (M2..5), 0/%d (M2..8)\n",
                    int(mode), issue_rows, all_rows);
    }
}

static void transport() {
    int cases = 0;
    for (int tp : {1, 2, 4}) for (bool p2p : {false, true}) {
        if (tp == 1 && p2p) continue;
        MlaMoeGraph g(tp, p2p);
        assert(g.set_runtime_option("prompt_lookup", 7));
        // First pass always uses host rendezvous on P2P.
        g.verify(1, 1);
        if (p2p) assert(!g.tp_comm.wires.front().mailbox);
        for (auto mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) {
            g.quality_mode_ = mode;
            for (auto wire : {DecodeWire::F32, DecodeWire::BF16, DecodeWire::Auto}) {
                g.cur_pos = 0;
                const bool allowed = mode != QualityMode::Lossless || wire != DecodeWire::BF16;
                assert(g.set_runtime_option("decode_wire", int(wire)) == allowed);
                g.decode_wire_ = wire; // also challenge the Lossless gate with a disallowed request
                const bool expected = tp > 1 && mode != QualityMode::Lossless && wire != DecodeWire::F32;
                assert(g.decode_uses_bf16() == expected);
                for (int pos : boundaries) for (int m = 1; m <= kVerifyChunkMax; ++m) {
                    g.verify(pos, m);
                    if (tp > 1) assert((g.tp_comm.wires.front() == TPAllReduce::Wire{p2p, expected}));
                    for (const Row& row : mla::rows) {
                        assert(row.verify && !row.prefill);
                        assert(row.allow_dpas == (mode != QualityMode::Lossless && row.pos >= 2048));
                    }
                    ++cases;
                }
            }
        }
        if (p2p) {
            for (bool* gate : {&g.tp_comm.p2p_bf16_storage, &g.tp_comm.p2p_gpu_barrier_enabled}) {
                *gate = false;
                for (int m : {1, 6}) {
                    g.verify(2046, m);
                    assert(!g.tp_comm.wires.front().bf16);
                }
                *gate = true;
            }
        }
    }
    for (bool p2p : {false, true}) {
        // One row fits, the full verifier would overflow the 65536-element cap.
        MlaMoeGraph g(2, p2p, 1, 8208);
        g.quality_mode_ = QualityMode::Balanced;
        assert(g.decode_uses_bf16() && g.set_runtime_option("prompt_lookup", 7));
        assert(!g.decode_uses_bf16());
        for (int m : {1, 2, 8}) {
            g.verify(511, m);
            assert(!g.tp_comm.wires.front().bf16);
        }
        g.reset();
        assert(g.set_runtime_option("prompt_lookup", 0) && g.decode_uses_bf16());
    }
    std::printf("TP1/2/4 wire and mailbox checks: %d plus disabled and over-capacity cases\n", cases);
}

static Tokens prompt(int n) {
    Tokens t(n, 77);
    for (int i = 0; i < 10; ++i) t[i] = i+1;
    t[n-2] = 1;
    t[n-1] = 2;
    return t;
}

static void ingest(MlaMoeGraph& g, const Tokens& t) {
    g.reset();
    assert(g.cur_pos == 0 && g.hc.hist.empty() && g.lookup_hist_.empty());
    g.sampling_history.clear();
    g.sampling_history_append(t.data(), t.size());
    mla::rows.clear();
    assert(g.prefill_tokens(t.data(), t.size(), 256) == t.back()+1);
    assert(!g.in_prefill && g.hc.hist == t && g.cur_pos == int(t.size()));
    if (g.mtp_draft_count()) assert(g.lookup_hist_ == t);
    else assert(g.lookup_hist_.empty());
    if (g.tp > 1 && !mla::rows.empty()) assert(!g.tp_comm.wires.front().bf16);
}

static int steps = 0;
static void step(MlaMoeGraph& g, MlaMoeGraph& ref, int32_t& anchor, int limit,
                 int drafts, int accepted, int stop = -1) {
    const int start = g.cur_pos;
    Tokens out{99}, stops{stop};
    int nd = -1, na = -1;
    if (limit > 0) g.sampling_history_append(&anchor, 1);
    const auto saved = g.sampling_history;
    mla::rows.clear();
    g.decode_step_mtp(anchor, limit, out, &nd, &na, &stops);
    assert(g.sampling_history == saved && nd == drafts && na == accepted);
    assert(out.size() == (limit > 0 ? size_t(accepted+1) : 0u));
    const auto rows = mla::rows;
    assert(rows.size() == (limit > 0 ? size_t(nd+1) : 0u));
    if (out.size() > 1) g.sampling_history_append(out.data(), out.size()-1);
    for (size_t i = 0; i < out.size(); ++i) {
        ref.sampling_history_append(&anchor, 1);
        mla::rows.clear();
        anchor = ref.forward_chunk(&anchor, 1, true);
        assert(out[i] == anchor && (anchor != stop || i+1 == out.size()));
        assert(mla::rows.size() == 1 && mla::rows.front() == rows[i]);
        // A cold F32 batch can use host rendezvous throughout while serial
        // switches to the mailbox after the anchor. The wire must still match.
        if (g.tp > 1) assert(g.tp_comm.wires.front().bf16 == ref.tp_comm.wires.front().bf16);
        for (int r = 0; r < g.tp; ++r) {
            const auto& rk = g.ranks[r];
            const size_t n = rk.lm_head.N;
            assert(!std::memcmp(rk.logits + i*n, ref.ranks[r].logits, n*sizeof(float)));
            assert(g.kv[r][start+i] == ref.kv[r][start+i]);
        }
    }
    assert(g.cur_pos == ref.cur_pos && g.cur_pos == start+int(out.size()));
    assert(g.lookup_hist_ == ref.hc.hist && g.hc.hist == ref.hc.hist);
    assert(g.sampling_history == ref.sampling_history);
    ++steps;
}

static void boundaries_and_rewind() {
    for (auto mode : {QualityMode::Lossless, QualityMode::Balanced, QualityMode::Speed}) {
        for (int tp : {1, 2, 4}) for (bool p2p : {false, true}) {
            if (tp == 1 && p2p) continue;
            MlaMoeGraph g(tp, p2p), ref(tp, p2p);
            assert(g.set_runtime_option("prompt_lookup", 5));
            for (auto* graph : {&g, &ref}) {
                graph->quality_mode_ = mode;
                graph->hc.cache.configure(true, 1<<20, 1);
                ingest(*graph, prompt(512));
            }
            int32_t anchor = 3;
            if (p2p) {
                if (mode != QualityMode::Lossless) step(g, ref, anchor, 6, 0, 0);
                step(g, ref, anchor, 6, 5, 5);
            }
            for (int n : boundaries) {
                const auto t = prompt(n);
                for (int agree = 0; agree <= 5; ++agree) {
                    sampler::SamplingParams params;
                    if (agree % 2 == 0) {
                        params.repetition_penalty = 1.25f;
                        params.repetition_last_n = 7;
                    }
                    for (auto* graph : {&g, &ref}) {
                        graph->set_sampling(params);
                        graph->mismatch = n+agree;
                        ingest(*graph, t);
                    }
                    anchor = 3;
                    step(g, ref, anchor, 6, 5, agree);
                    assert(anchor == vocab-1);
                    // Overwrite every rejected KV row and continue beyond the old end.
                    for (int i = 0; i < 7; ++i) step(g, ref, anchor, 1, 0, 0);
                }
                for (int limit = 0; limit <= 6; ++limit) {
                    g.mismatch = ref.mismatch = -1;
                    ingest(g, t);
                    ingest(ref, t);
                    anchor = 3;
                    const int cap = std::max(0, limit-1);
                    step(g, ref, anchor, limit, cap, cap);
                }
                for (int stop : {4, 6, 9}) {
                    ingest(g, t);
                    ingest(ref, t);
                    anchor = 3;
                    step(g, ref, anchor, 6, 5, stop-4, stop);
                    assert(anchor == stop);
                }
                ingest(g, t);
                ingest(ref, t);
                anchor = 90;
                step(g, ref, anchor, 6, 0, 0);
            }
        }
    }
    std::printf("serial/lookup committed tokens, logits, histories and causal KV: %d steps\n", steps);
}

static void prefill_and_json() {
    try { MlaMoeGraph invalid(1, false, 2); assert(false); }
    catch (const std::invalid_argument&) {}
    MlaMoeGraph g(2);
    assert(g.supports_prompt_lookup() && g.set_runtime_option("prompt_lookup", 5));
    g.quality_mode_ = QualityMode::Balanced;
    g.set_serve_mode(true);
    auto t = prompt(513);
    ingest(g, t);
    assert(mla::rows.front().prefill && !mla::rows.front().verify);
    assert(mla::rows.back().verify && !g.tp_comm.wires.front().bf16);
    ingest(g, t);
    assert(g.hc.last.restored == t.size() && mla::rows.empty());
    t.insert(t.end(), {3, 4, 5, 6});
    ingest(g, t);
    assert(g.hc.last.restored == 513 && mla::rows.size() == 4);
    for (auto row : mla::rows) assert(!row.verify && !row.prefill && row.allow_dpas);
    auto bad = prompt(12);
    bad[7] = vocab;
    try { g.prefill_tokens(bad.data(), bad.size(), 6); assert(false); }
    catch (const std::out_of_range&) {}
    t.insert(t.end(), bad.begin(), bad.begin()+6);
    assert(!g.in_prefill && g.lookup_hist_ == t && g.hc.hist == t);

    // A real JsonVerifyPlan stops before EOS. Only the caller advances the parser.
    t = prompt(511);
    t[3] = '{'; t[4] = '}'; t[5] = 256;
    sampler::SamplingParams p;
    p.repetition_penalty = 1.2f;
    g.set_sampling(p);
    ingest(g, t);
    g.set_json_mode(json_object(), vocab);
    g.json_start = g.cur_pos;
    g.sampling_history.push_back(3);
    const auto saved = g.sampling_history;
    Tokens out, stops{256};
    int nd, na;
    g.dead = g.cur_pos + 1;
    try { g.decode_step_mtp(3, 6, out, &nd, &na, &stops); assert(false); }
    catch (const sampler::JsonDeadEnd&) {}
    assert(g.tp_comm.barrier.aborted && g.sampling_history == saved && g.lookup_hist_ == t && g.hc.hist == t);
    g.dead = -1;
    g.decode_step_mtp(3, 6, out, &nd, &na, &stops);
    assert(nd == 2 && na == 2 && out == Tokens({'{', '}', 256}) && g.sampling_history == saved);
    for (int32_t tok : out) g.json_commit(tok);
    assert(g.json_complete());
    g.decode_step_mtp(256, 6, out, &nd, &na, &stops);
    assert(out.empty() && !nd && !na && g.cur_pos == 514);

    g.set_json_mode(nullptr);
    g.json_start = -1;
    g.max_ctx = 514;
    ingest(g, prompt(511));
    g.decode_step_mtp(3, 6, out, &nd, &na, nullptr);
    assert(nd == 2 && na == 2 && out == Tokens({4, 5, 6}) && g.cur_pos == g.max_ctx);
    g.decode_step_mtp(6, 6, out, &nd, &na, nullptr);
    assert(!nd && !na && out.empty() && g.lookup_hist_ == g.hc.hist);
}

int main() {
    dispatch_census();
    transport();
    boundaries_and_rewind();
    prefill_and_json();
    std::puts("MLA_ISSUE307_LOOKUP_CPU_OK");
}
