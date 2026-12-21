#!/usr/bin/env python3
"""CPU-only Qwen4 regression. Run production methods with deferred copies and a fake projector."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from test_wave15i_ple_fuse_mrope_mtp import block, method

ARCANE = Path(__file__).resolve().parents[1]
RUNTIME = ARCANE / "include/runtime"


def harness():
    tp = (RUNTIME / "tp_allreduce.hpp").read_text()
    graph = (ARCANE / "src/models/qwen4_graph.hpp").read_text()
    start = tp.index("const auto rank_tag =")
    end = tp.index('const char* mode = std::getenv("B70_TP_P2P_GPU_BARRIER")', start)
    parts = {
        "mailbox": block(tp, "struct TpP2pGpuBarrier {"),
        "mapping": tp[start:end],
        "status": "\n".join(method(tp, name) for name in (
            "bool raw_l0_d2h_sync(", "void enqueue_p2p_timeout(", "void check_p2p_timeout(",
            "void reset_p2p_status(", "bool p2p_gpu_barrier_would_run(", "bool p2p_bf16_would_run(")),
        "parallel": block(tp, "template <class F>\n    void run_parallel("),
        "read": method(graph, "void read_head_rank("),
        "prompt": "\n".join(method(graph, name).replace(" override", "") for name in (
            "bool validate_prompt_tokens(", "void init_host_cache(", "bool host_cache_active(",
            "int32_t prefill_tokens(", "void finish_request(")),
    }
    # The rank-local status is needed for both packed and plain publications.
    dispatch = method(tp, "float* allreduce_p2p_rank_custom(")
    assert dispatch.index("p2p_gpu_pending[r] = true") < dispatch.index("TpP2pPackBf16GpuBarrier{")
    assert dispatch.index("p2p_gpu_pending[r] = true") < dispatch.index("q.single_task(mailbox)")
    assert method(graph, "void run_lm_head_argmax_rank_overlap(").count("read_head_rank(") == 2
    assert "read_head_rank(" in method(graph, "void run_lm_head_argmax_prob_rank_overlap(")
    assert "reset_for_layout(ssm_bytes())" in method(graph, "void reset() override")
    assert "allreduce.reset_p2p_status()" in method(graph, "void reset_for_layout(")
    cpp = CPP
    for name, body in parts.items():
        cpp = cpp.replace(f"@{name}@", body)
    return cpp


CPP = r"""
#include "tp_allreduce.hpp"
#include "xe2_host_cache.hpp"
#include <cassert>
#include <cstring>
#include <unordered_map>
using namespace b70;

namespace sycl {
using memory_order = std::memory_order;
enum class memory_scope { system };
namespace access { enum class address_space { global_space }; }
template<class T, memory_order, memory_scope, access::address_space> using atomic_ref = std::atomic_ref<T>;
void atomic_fence(memory_order order, memory_scope) { std::atomic_thread_fence(order); }
namespace ext::oneapi::experimental {
struct properties_tag {};
struct properties { explicit properties(int) {} };
}
namespace ext::intel::experimental { template<int> constexpr int grf_size = 0; }

struct queue;
struct event { queue* q; };
struct queue {
    struct Copy { void* dst; const void* src; size_t bytes; };
    std::vector<Copy> pending;
    int waits = 0, copies = 0;
    bool is_in_order() const { return true; }
    event memcpy(void* dst, const void* src, size_t bytes) {
        pending.push_back({dst, src, bytes});
        ++copies;
        return {this};
    }
    void wait_and_throw() {
        ++waits;
        for (auto c : pending) std::memcpy(c.dst, c.src, c.bytes);
        pending.clear();
    }
};
namespace ext::oneapi::experimental {
void memcpy(queue& q, void* dst, const void* src, size_t n) { q.memcpy(dst, src, n); }
}
}
struct Device { sycl::queue q; int card_idx = 0; bool discard_events = false; };
struct ProfAccum {
    void add_host(const char*, double) {}
    void add_event(const char*, sycl::event, double, bool) {}
};
void sync_event_bounded(sycl::event ev, int) { ev.q->wait_and_throw(); }
@mailbox@

// Swap imports on just one reader. A sum-only self-test still sees 15.
void launch_tp_p2p_reduce_f32(sycl::queue&, int tp, const float** src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i)
        for (int k = 0; k < tp; ++k) dst[i] += src[k][i];
}
bool verify_mapping(int reader, int a, int b) {
    constexpr int tp = 4;
    Device devs[tp];
    float p2p_own[tp][2][4]{}, observed[tp]{}, got4[4]{};
    const float* p2p_src[tp][tp][1]{};
    for (int r = 0; r < tp; ++r)
        for (int k = 0; k < tp; ++k) p2p_src[r][k][0] = p2p_own[k][0];
    std::swap(p2p_src[reader][a][0], p2p_src[reader][b][0]);
    auto fail = [](const std::string& why) {
        assert(why.find("import tag mismatch") != std::string::npos);
        return false;
    };
    @mapping@
    return true;
}

#define B70_HAS_L0_BCS_INTEROP 1
constexpr int ZE_RESULT_SUCCESS = 0;
struct L0FastApi {
    bool cl_sync = true;
    static L0FastApi get() { return {}; }
    int append_copy(sycl::queue* q, void* dst, const void* src, size_t n, void*, int, void*) const {
        q->memcpy(dst, src, n);
        return ZE_RESULT_SUCCESS;
    }
    void check(int rc, const char*) const { assert(rc == ZE_RESULT_SUCCESS); }
};
struct Collective {
    int tp = 4, poll_us = 0;
    TPWorkerPool pool;
    TPSyncBarrier barrier{tp};
    bool p2p_gpu_barrier_enabled = true, p2p_gpu_ready = true, p2p_bf16_storage = true, diag_on = false;
    size_t p2p_gpu_max_elems = 65536;
    std::array<bool, 4> p2p_gpu_pending{};
    std::array<uint32_t, 4> p2p_gpu_timeout{};
    TpP2pGpuBarrier::View p2p_inbox[4]{};
    sycl::queue* cl_ccs[4]{};
    void* l0_ev_aux[4]{};
    bool raw_l0_ready = false, raw_l0_enabled = true, raw_l0_clsync = true, eventless_memcpy = false;
    void finish_d2h(const L0FastApi&, int r, void*) const { cl_ccs[r]->wait_and_throw(); }
    @status@
    @parallel@
};
struct Head {
    Device devs[4];
    Collective allreduce;
    int tp = 4;
    @read@
};

void exercise_timeout(int mode, int bad) {
    Head g;
    auto& ar = g.allreduce;
    ar.pool.init(3, false);
    ar.raw_l0_ready = mode == 0;
    ar.eventless_memcpy = mode == 1;
    const size_t bytes = mode == 3 ? 0 : sizeof(uint32_t); // sampling skips greedy readback
    uint32_t inbox[4][TpP2pGpuBarrier::inbox_bytes / sizeof(uint32_t)]{};
    for (int r = 0; r < 4; ++r) {
        ar.cl_ccs[r] = &g.devs[r].q;
        for (int k = 0; k < 4; ++k) ar.p2p_inbox[r][k] = inbox[k];
    }
    auto step = [&](bool pending, bool fails) {
        std::array<bool, 4> published{};
        ar.p2p_gpu_pending.fill(pending);
        try {
            ar.run_parallel([&](int r) {
                auto& q = g.devs[r].q;
                q.waits = q.copies = 0;
                uint32_t token = 71, result = 0;
                g.read_head_rank(r, &result, &token, bytes, nullptr, "argmax", "peer aborted");
                assert(!bytes || result == token);
                published[r] = true;
            });
            assert(!fails);
        } catch (const std::runtime_error& e) {
            assert(fails && std::string(e.what()) == "tp_p2p_gpu_mailbox_timeout");
        }
        for (int r = 0; r < 4; ++r) {
            assert(published[r] == !fails);
            const auto& q = g.devs[r].q;
            assert(q.waits == 1 && q.copies == int(pending) + int(bytes != 0));
        }
    };
    step(true, false);
    // The second generation misses a peer on this rank. Exercise the actual
    // polling loop and its sticky timeout word, then let all workers read back.
    TpP2pGpuBarrier mailbox{ar.p2p_inbox[bad], inbox[bad], bad, 4, 2};
    mailbox();
    assert(inbox[bad][TpP2pGpuBarrier::timeout_slot] == 2);
    for (auto& box : inbox) assert(box[bad * TpP2pGpuBarrier::stride] == 2);
    step(true, true);
    assert(!ar.p2p_gpu_barrier_enabled);
    ar.reset_p2p_status();
    assert(!ar.p2p_gpu_barrier_would_run(1, g.devs[0].q));
    assert(!ar.p2p_bf16_would_run(1, g.devs[0].q));
    step(false, false);  // safe host rendezvous ignores the old device word
}

struct Qwen4Graph {
    struct { int vocab_size = 100; } cfg;
    static constexpr int picture_id0 = 1000;
    struct Projector { uint64_t id = 8; uint64_t projector_identity() const { return id; } };
    Projector encoder, *vision_ = &encoder;
    struct Row { int key; };
    struct Pic { uint64_t projector_id; };
    std::unordered_map<int, Row> picture_rows{{1000,{7}}, {1001,{7}}};
    std::unordered_map<int, Pic> pics_{{7,{8}}};
    void validate_token_ids(const int32_t*, int, int) const { assert(false); }

    HostPrefixCache host_cache;
    bool host_cache_serve_mode = true, host_cache_logged = true, host_cache_warned = false;
    bool host_cache_prompt_only = false, prompt_had_picture_ = false, sampling = false;
    int wide_slots = 1, max_ctx = 100, prefill_chunk_cap = 4, cur_pos = 0, stats = 0;
    struct { double restore_ms, keep_ms; size_t restored, evaluated; } last_prefill{};
    std::vector<int32_t> history;
    void require_valid_weight_layout() {}
    void set_prefill_future_tokens(int) {}
    void reset() { history.clear(); cur_pos = 0; }
    bool sampling_active() const { return sampling; }
    void df2_finish_request_stats() { ++stats; }
    HostCacheKey current_host_cache_key() { return {}; }
    void restore_host_snapshot(const HostCacheEntry& e) { history = e.tokens; cur_pos = history.size(); }
    int forward_chunk(const int32_t* ids, int n, bool) {
        history.insert(history.end(), ids, ids + n);
        cur_pos += n;
        return 42;
    }
    bool save_host_snapshot(int next) {
        if (!host_cache.prepare_slot({}, history.data(), history.size(), 1, next)) return false;
        HostCacheEntry e;
        e.tokens = history;
        e.next_tok = next;
        e.rank_blobs.resize(1);
        e.rank_blobs[0].resize(1);
        e.rank_blobs[0][0] = next < 0 ? 1 : 2;
        return host_cache.insert(std::move(e));
    }
    @prompt@
};

void exercise_prompt(const char* flag, bool only) {
    setenv("B70_QWEN4_HOST_CACHE_PROMPT_ONLY", flag, 1);
    Qwen4Graph g;
    g.init_host_cache();
    int32_t ids[]{1, 2, 3};
    assert(g.prefill_tokens(ids, 2, 1) == 42);
    assert(g.host_cache.entry_count() == 1);
    g.forward_chunk(ids + 2, 1, false);
    g.finish_request();
    assert(g.stats == 1 && g.host_cache.entry_count() == (only ? 1u : 2u));
    g.reset();
    assert(g.prefill_tokens(ids, 3, 1) == 42);
    auto* e = g.host_cache.find_longest_prefix({}, ids, 3);
    assert(e && e->tokens.size() == 3 && e->next_tok == 42 && e->rank_blobs[0][0] == 2);
    g.host_cache.clear();
    g.sampling = true;
    g.finish_request();
    g.sampling = false;
    g.prompt_had_picture_ = true;
    g.finish_request();
    g.prompt_had_picture_ = false;
    g.wide_slots = 2;
    g.finish_request();
    assert(g.stats == 4 && !g.host_cache.entry_count());
}

int main() {
    assert(verify_mapping(0, 0, 0));
    for (int r = 0; r < 4; ++r) {
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b) assert(!verify_mapping(r, a, b));
        for (int mode = 0; mode < 4; ++mode) exercise_timeout(mode, r);
    }
    setenv("B70_HOST_CACHE", "1", 1);
    setenv("B70_HOST_CACHE_MB", "1", 1);
    setenv("B70_HOST_CACHE_MIN", "1", 1);
    exercise_prompt("0", false);
    exercise_prompt("1", true);
    exercise_prompt("1 ", false);
    Qwen4Graph g;
    int32_t ids[]{1, 2, 1001};
    assert(g.validate_prompt_tokens(ids, 3));
    g.encoder.id = 9;
    try {
        g.prefill_tokens(ids, 3, 1);
        assert(false);
    } catch (const std::invalid_argument& e) {
        assert(std::string(e.what()) == "picture-mode-stale: re-register image after quality mode change");
    }
    assert(g.cur_pos == 0);
    g.pics_.at(7).projector_id = 9;
    assert(g.validate_prompt_tokens(ids, 3));
    std::puts("PASS: IPC permutations, mailbox timeout/fallback, prompt retention, snapshot replacement, picture mode");
}
"""


def test_p2p_mailbox_and_host_cache():
    with tempfile.TemporaryDirectory(prefix="qwen4-mailbox-") as tmp:
        exe = Path(tmp) / "check"
        subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++20", "-O2",
                        "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-pthread",
                        "-DB70_SHARED_HOST_ONLY", f"-I{RUNTIME}", "-x", "c++", "-", "-o", str(exe)],
                       input=harness(), text=True, check=True)
        subprocess.run([str(exe)], check=True, timeout=30)


if __name__ == "__main__":
    test_p2p_mailbox_and_host_cache()
