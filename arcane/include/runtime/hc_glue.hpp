#pragma once

#include "../../src/models/model_graph.hpp"
#include "device.hpp"
#include "dispatch_m.hpp"
#include "xebit4_int8_mode.hpp"
#include "xe2_host_cache.hpp"
#include "xe2_xebit4.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------------------------
// Wave-10A host prefix cache glue shared by the Dense / MLA-MoE / Gemma4 / LFM3 / Qwen3.5 graphs.
// Container, env contract, LRU and batch-error handling all live in xe2_host_cache.hpp;
// this only adds the per-graph token history, the save/restore drivers and a VMM-safe bounce.
// Snapshots are pageable PageAlignedBuffer blobs (0 B VRAM reserved, no malloc_host, no mlock).
// ---------------------------------------------------------------------------------------------
namespace b70::hc_glue {

#if defined(B70_HAS_L0_BCS_INTEROP)
struct HcVmmCopyWordsK {
    const uint32_t* src;
    uint32_t* dst;
    size_t n_words;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n_words) dst[i] = src[i];
    }
};
struct HcVmmCopyBytesK {
    const uint8_t* src;
    uint8_t* dst;
    size_t n_bytes;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n_bytes) dst[i] = src[i];
    }
};
#endif

// Native Level Zero VMM KV reservations need compute-kernel access (see xe2_vmm_kv.hpp), so VMM
// slices bounce through a regular sycl::malloc_device scratch buffer; plain allocations use q.memcpy.
inline void copy_slice(sycl::queue& q, bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes, bool vmm,
                       uint8_t* scratch_dev, size_t scratch_bytes) {
    if (bytes == 0) return;
    if (!q.is_in_order()) throw std::invalid_argument("host cache: copy_slice requires an in-order queue");
#if defined(B70_HAS_L0_BCS_INTEROP)
    if (vmm) {
        if (!scratch_dev || scratch_bytes < 4) throw std::logic_error("host cache: missing VMM bounce scratch");
        constexpr size_t kWg = 256u;
        for (size_t off = 0; off < bytes; ) {
            const size_t chunk = std::min(scratch_bytes, bytes - off);
            uint8_t* vmm_c = static_cast<uint8_t*>(dev_ptr) + off;
            uint8_t* host_c = host_ptr + off;
            const bool word_ok =
                (((reinterpret_cast<uintptr_t>(vmm_c) | reinterpret_cast<uintptr_t>(scratch_dev) | chunk) & 3u) == 0u);
            auto launch_k = [&](const uint8_t* s, uint8_t* d) {
                if (word_ok) {
                    const size_t nw = chunk / 4u;
                    q.parallel_for(sycl::nd_range<1>(((nw + kWg - 1u) / kWg) * kWg, kWg),
                                   HcVmmCopyWordsK{reinterpret_cast<const uint32_t*>(s), reinterpret_cast<uint32_t*>(d), nw});
                } else {
                    q.parallel_for(sycl::nd_range<1>(((chunk + kWg - 1u) / kWg) * kWg, kWg),
                                   HcVmmCopyBytesK{s, d, chunk});
                }
            };
            if (to_dev) {
                q.memcpy(scratch_dev, host_c, chunk);
                launch_k(scratch_dev, vmm_c);
            } else {
                launch_k(vmm_c, scratch_dev);
                q.memcpy(host_c, scratch_dev, chunk);
            }
            off += chunk;
        }
        return;
    }
#else
    (void)vmm;
    (void)scratch_dev;
    (void)scratch_bytes;
#endif
    if (to_dev) q.memcpy(dev_ptr, host_ptr, bytes);
    else q.memcpy(host_ptr, dev_ptr, bytes);
}

// Emits K/V (+ Q8_0 scales) rows [0..pos) of one linear [rows, kv_dim] cache; scales are never VMM-backed.
template <class Emit>
inline void emit_kv(Emit&& emit, bool q8_kv, size_t pos, size_t kv_dim, void* k_f16, void* v_f16,
                    void* k_q8, void* k_sc, void* v_q8, void* v_sc) {
    const size_t elems = pos * kv_dim;
    if (!q8_kv) {
        emit(k_f16, elems * sizeof(sycl::half), true);
        emit(v_f16, elems * sizeof(sycl::half), true);
    } else {
        emit(k_q8, elems * sizeof(int8_t), true);
        emit(k_sc, (elems / 32u) * sizeof(sycl::half), false);
        emit(v_q8, elems * sizeof(int8_t), true);
        emit(v_sc, (elems / 32u) * sizeof(sycl::half), false);
    }
}

// Per-graph cache state. Token history is only recorded while the cache is active; any wide-batch call
// clears it so a snapshot can never pair a KV prefix with the wrong tokens (causal prefix guard).
struct GraphHostCache {
    HostPrefixCache cache;
    bool serve_mode = false;
    bool logged = false;
    bool warned = false;
    bool hist_ok = true;
    std::vector<int32_t> hist;
    PrefillCacheStats last{};
    // Issue #811: length of the saved (or restored) prompt entry of this request. finish_request() names it as the
    // protected prefix, so the decode-end snapshot is skipped instead of evicting the prompt the next turn needs. 0: none.
    size_t last_prompt_snapshot_len = 0;
    bool stats = false;        // B70_HOST_CACHE_STATS
    const char* tag = "HC";    // a string literal of the graph

    bool active(int wide_slots) const noexcept { return wide_slots == 1 && cache.enabled(); }

    void init(const char* tag_in, int wide_slots) {
        tag = tag_in ? tag_in : "HC";
        stats = env_flag("B70_HOST_CACHE_STATS", false);
        const HostCacheEnvConfig ec = parse_host_cache_env(wide_slots, serve_mode);
        if (!warned) {
            if (ec.invalid_flag) std::fprintf(stderr, "[%s] unknown B70_HOST_CACHE=%s; using auto\n", tag, ec.raw_flag.c_str());
            if (ec.invalid_mb_flag)
                std::fprintf(stderr, "[%s] invalid B70_HOST_CACHE_MB=%s; using default 1024 MiB\n", tag, ec.raw_mb_flag.c_str());
            if (ec.invalid_min_flag)
                std::fprintf(stderr, "[%s] invalid B70_HOST_CACHE_MIN=%s; using default 16 tokens\n", tag, ec.raw_min_flag.c_str());
            warned = ec.invalid_flag || ec.invalid_mb_flag || ec.invalid_min_flag;
        }
        cache.configure(ec.enabled, ec.max_bytes, ec.min_tokens);
        if (!cache.enabled()) {
            hist.clear();
            last_prompt_snapshot_len = 0;
        }
        if (cache.enabled() && !logged) {
            logged = true;
            std::fprintf(stderr, "[%s] Host prefix cache enabled (budget=%zu MiB, min_tokens=%zu, pageable)\n",
                         tag, cache.max_bytes() >> 20, cache.min_tokens());
        }
    }
    void on_reset() noexcept { hist.clear(); hist_ok = true; last_prompt_snapshot_len = 0; }
    void on_tokens(int wide_slots, const int32_t* t, int M) {
        if (!active(wide_slots) || !hist_ok) return;
        try { hist.insert(hist.end(), t, t + M); } catch (...) { hist.clear(); hist_ok = false; }
    }
    void invalidate() noexcept { hist.clear(); hist_ok = false; last_prompt_snapshot_len = 0; }
    void report_finish(int pos, double finish_keep_ms, size_t prot_len) const {
        if (!stats || !cache.enabled()) return;
        std::fprintf(stderr,
                     "[%s-HC] req_done: pos=%d restored=%zu eval=%zu restore_ms=%.2f keep_ms=%.2f "
                     "finish_keep_ms=%.2f entries=%zu used_bytes=%zu max_bytes=%zu hits=%zu misses=%zu "
                     "evictions=%zu skips_oversize=%zu skips_protected=%zu prot_len=%zu\n",
                     tag, pos, last.restored, last.evaluated, last.restore_ms, last.keep_ms, finish_keep_ms,
                     cache.entry_count(), cache.used_bytes(), cache.max_bytes(), cache.hits(), cache.misses(),
                     cache.evictions(), cache.skips_oversize(), cache.skips_protected(), prot_len);
    }
};

// Sets `len` when a prefill ends: to the committed length, or to 0 after a cancel or an exception, so that
// finish_request() never protects the prompt of another request.
struct PromptProtectGuard {
    size_t& len;
    size_t commit_len = 0;
    bool committed = false;
    void commit(size_t n) noexcept { commit_len = n; committed = true; }
    ~PromptProtectGuard() { len = committed ? commit_len : 0; }
};

// Key fields a lossless non-Qwen4 graph can change at runtime (no MoE pruning, no drafter, no BF16 wire).
inline HostCacheKey make_key(bool q8_kv) noexcept {
    HostCacheKey k{};
    k.q8_kv = q8_kv;
    k.esimd_hc_up = ::b70::esimd_hc_up_enabled();
    k.xebit4_int8 = ::b70::xebit4_int8_prefill_enabled();
    return k;
}

// G must provide (public): GraphHostCache hc; int hc_wide_slots() const; int hc_max_ctx() const;
// HostCacheKey hc_key() const; int hc_ranks() const; sycl::queue& hc_queue(int r);
// size_t hc_visit(int r, int pos, Fn fn) with fn(void* dev, size_t off, size_t bytes, bool vmm);
// void hc_copy(int r, bool to_dev, void* dev, uint8_t* host, size_t bytes, bool vmm);
// void hc_before_restore(int pos); void hc_after_restore(int pos); int current_pos(); forward_chunk; reset.
// protected_prefix_len > 0 names a saved prefix of this sequence that eviction for this save must not remove.
template <class G>
bool save_snapshot(G& g, int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {
    if (already_present) *already_present = false;
    GraphHostCache& hc = g.hc;
    if constexpr (requires { g.last_req_cancelled(); })
        if (g.last_req_cancelled()) return false;   // finish_request() of a cancelled request
    if (!hc.active(g.hc_wide_slots()) || !hc.hist_ok) return false;
    const int pos = g.current_pos();
    if (pos <= 0 || pos > g.hc_max_ctx() || static_cast<size_t>(pos) < hc.cache.min_tokens()) return false;
    if (hc.hist.size() != static_cast<size_t>(pos)) return false;
    const HostCacheKey key = g.hc_key();
    const int nr = g.hc_ranks();
    std::vector<size_t> rank_bytes(static_cast<size_t>(nr), 0);
    size_t total = 0;
    HostCacheEntry entry;
    try {
        for (int r = 0; r < nr; ++r) {
            const size_t rb = g.hc_visit(r, pos, [](void*, size_t, size_t, bool) noexcept {});
            if (rb > std::numeric_limits<size_t>::max() - total) return false;
            rank_bytes[static_cast<size_t>(r)] = rb;
            total += rb;
        }
        const size_t ov_before = hc.cache.skips_oversize();
        const size_t pr_before = hc.cache.skips_protected();
        if (!hc.cache.prepare_slot(key, hc.hist.data(), hc.hist.size(), total, next_tok, protected_prefix_len)) {
            if (already_present && total > 0 &&
                hc.cache.skips_oversize() == ov_before && hc.cache.skips_protected() == pr_before)
                *already_present = true;
            return false;
        }
        entry.key = key;
        entry.tokens = hc.hist;
        entry.next_tok = next_tok;
        entry.rank_blobs.resize(static_cast<size_t>(nr));
        for (int r = 0; r < nr; ++r) entry.rank_blobs[static_cast<size_t>(r)].resize(rank_bytes[static_cast<size_t>(r)]);
    } catch (const std::bad_alloc&) {
        return false;
    }
    for (int r = 0; r < nr; ++r) {
        with_host_cache_copy_batch(g.hc_queue(r), [&] {
            uint8_t* base = entry.rank_blobs[static_cast<size_t>(r)].data();
            const size_t got = g.hc_visit(r, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                g.hc_copy(r, /*to_dev=*/false, dev_ptr, base + off, bytes, vmm);
            });
            if (got != rank_bytes[static_cast<size_t>(r)]) throw std::logic_error("host cache: snapshot size drift");
        });
    }
    try {
        return hc.cache.insert(std::move(entry), protected_prefix_len);
    } catch (const std::bad_alloc&) {
        return false;
    }
}

template <class G>
void restore_snapshot(G& g, const HostCacheEntry& entry) {
    const int pos = static_cast<int>(entry.tokens.size());
    if (pos <= 0 || pos > g.hc_max_ctx()) throw std::runtime_error("host cache: invalid cached prefix length");
    g.hc_before_restore(pos);
    for (int r = 0; r < g.hc_ranks(); ++r) {
        if (static_cast<size_t>(r) >= entry.rank_blobs.size()) throw std::runtime_error("host cache: rank count drift");
        uint8_t* base = const_cast<uint8_t*>(entry.rank_blobs[static_cast<size_t>(r)].data());
        const size_t blob = entry.rank_blobs[static_cast<size_t>(r)].count;
        if (g.hc_visit(r, pos, [](void*, size_t, size_t, bool) noexcept {}) != blob)
            throw std::runtime_error("host cache: snapshot layout mismatch");
        with_host_cache_copy_batch(g.hc_queue(r), [&] {
            g.hc_visit(r, pos, [&](void* dev_ptr, size_t off, size_t bytes, bool vmm) {
                g.hc_copy(r, /*to_dev=*/true, dev_ptr, base + off, bytes, vmm);
            });
        });
    }
    g.hc_after_restore(pos);
    g.hc.hist = entry.tokens;
    g.hc.hist_ok = true;
}

// Wave-P0 cancel hooks of ModelGraphBase. A G without them (test mocks) is never cancelled.
template <class G>
bool cancel_polled(const G& g) noexcept {
    if constexpr (requires { g.cancel_requested(); }) return g.cancel_requested();
    else return false;
}
template <class G>
void mark_prefill_cancelled(G& g, bool v) noexcept {
    if constexpr (requires { g.set_last_prefill_cancelled(v); }) g.set_last_prefill_cancelled(v);
}

// Same contract as Qwen4Graph::prefill_tokens: restore only at cur_pos == 0 from an entry whose whole
// token list is a prefix of the prompt, evaluate the rest, keep the end state.
template <class G>
int32_t prefill(G& g, const int32_t* tokens, size_t n, int max_chunk, int chunk_cap) {
    GraphHostCache& hc = g.hc;
    hc.last = {};
    mark_prefill_cancelled(g, false);
    if (!tokens || n == 0) return -1;
    const int cur = g.current_pos();
    const size_t prev_prompt_len = (cur == 0) ? 0 : hc.last_prompt_snapshot_len;
    if (cur == 0) hc.last_prompt_snapshot_len = 0;
    PromptProtectGuard prompt_guard{hc.last_prompt_snapshot_len};
    size_t commit_len = (cur == 0) ? 0 : prev_prompt_len;
    if (n > static_cast<size_t>(std::max(0, g.hc_max_ctx() - cur)))
        throw std::runtime_error("Context limit exceeded (" + std::to_string(g.hc_max_ctx()) + ")");
    const int eff_chunk = std::max(1, std::min(max_chunk, chunk_cap));
    size_t restored = 0;
    int32_t next_tok = -1;
    // Recompute the last row under the current sampler or schema. Neither
    // kind of prediction can stand in for a cached greedy next_tok.
    const bool sampling = g.sampling_active() || g.json_active();
    const size_t lookup_n = sampling ? n - 1 : n;
    if (hc.active(g.hc_wide_slots()) && cur == 0 && lookup_n > 0) {
        if (const HostCacheEntry* hit = hc.cache.find_longest_prefix(g.hc_key(), tokens, lookup_n, /*touch=*/true, /*allow_exact_without_next=*/sampling)) {
            const double t0 = now_s();
            try {
                restore_snapshot(g, *hit);
            } catch (...) {
                try { g.reset(); } catch (...) {}
                throw;
            }
            hc.last.restore_ms = (now_s() - t0) * 1e3;
            restored = hit->tokens.size();
            if (restored == n) {
                if (cancel_polled(g)) {
                    mark_prefill_cancelled(g, true);
                    hc.last.restored = restored;
                    hc.last.evaluated = 0;
                    return -1;
                }
                next_tok = hit->next_tok;
            }
            commit_len = restored;
        }
    }
    if (restored < n) {
        struct FutureGuard {
            G& g;
            ~FutureGuard() { g.set_prefill_future_tokens(0); }
        } guard{g};
        size_t off = restored;
        bool cancelled = false;
        while (off < n && !(cancelled = cancel_polled(g))) {
            const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(eff_chunk), n - off));
            const bool is_last = (off + static_cast<size_t>(chunk) == n);
            const size_t rem = n - (off + static_cast<size_t>(chunk));
            g.set_prefill_future_tokens(rem > static_cast<size_t>(std::numeric_limits<int>::max())
                                            ? std::numeric_limits<int>::max() : static_cast<int>(rem));
            next_tok = g.forward_chunk(tokens + off, chunk, is_last);
            off += static_cast<size_t>(chunk);
        }
        if (cancelled || cancel_polled(g)) {   // the second poll: an X during the last chunk
            // Rows [0, current_pos()) stay live on the device. No snapshot: its D2H copy would delay the reply.
            mark_prefill_cancelled(g, true);
            hc.last.restored = restored;
            hc.last.evaluated = off - restored;
            return -1;
        }
        // A sampled or constrained pick is never stored: next_tok = -1 serves only as a strict prefix, or as an exact
        // one for a caller that re-evaluates the last row (find_longest_prefix allow_exact_without_next).
        // Gemma4 saves a sampled prompt itself right after this call, paired with its terminal hidden row, and takes
        // "already saved" to mean an unrelated entry. Leave that save to the graph whenever it will do it.
        const bool graph_saves = sampling && [&] {
            if constexpr (requires { g.exact_prefix_h_enabled_; })
                return g.exact_prefix_h_enabled_ && static_cast<size_t>(g.current_pos()) == n;
            else
                return false;
        }();
        if (hc.active(g.hc_wide_slots()) && !graph_saves) {
            const double t0 = now_s();
            // No protection here: the longer prompt of the next turn may replace the one of this turn.
            bool already_present = false;
            const bool saved = save_snapshot(g, sampling ? -1 : next_tok, /*protected_prefix_len=*/0, &already_present);
            if (saved) hc.last.keep_ms = (now_s() - t0) * 1e3;
            if (saved || already_present) commit_len = static_cast<size_t>(g.current_pos());
        }
    }
    hc.last.restored = restored;
    hc.last.evaluated = n - restored;
    if (!cancel_polled(g)) prompt_guard.commit(commit_len);
    return next_tok;
}

} // namespace b70::hc_glue
