// Wave-NC9 Track C standalone host-only CPU tests: pure algorithmic & schedule contracts for NemoChonk lookahead
// and MTP_CONF_TAU. No SYCL, no GPU, no model files, and NO unreleased symbols from nemochonk_graph.hpp.
//
// Uses the real b70::nemochonk::ExpertSlru from src/models/nemochonk_ops.hpp (-DB70_SHARED_HOST_ONLY) and models:
//   1. ExpertSlru read-only peek() invariance + la_hits / true_misses partition + sorted-missing 0-ULP slot-order parity.
//   2. d_raw upper-region borrow bounds ([4*kGdpChannels, 64*kGdpChannels)) and 64 B alignment for M <= 4.
//   3. half_read[2] / d_stage[2] lookahead + post_plan + install + true_misses happens-before DAG verifier
//      (zero WAR/WAW/RAW races, mispredict zero-eviction, la_state reset on mismatch/unwind, plus negative mutations).
//   4. OneJobThread bounded FIFO ordering: lookahead announce() never satisfies post_plan's wait_announced().
//   5. MTP_CONF_TAU early-stop, tau == 0.0 exact rollback, tie/NaN margin (v1 - v2, 0.0 when v2 <= -1e37f).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DB70_SHARED_HOST_ONLY -fsanitize=address,undefined -Iinclude tests/test_nemochonk_nc9_cpu.cpp -o /tmp/test_nemochonk_nc9_cpu -pthread

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/nemochonk_ops.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nc = b70::nemochonk;

// Friend probe into ExpertSlru (forward-declared friend inside ExpertSlru in namespace b70::nemochonk).
namespace b70::nemochonk {
struct ExpertSlruProbe {
    static constexpr uint16_t kNone = ExpertSlru::kNone;
    static size_t key(int layer, int expert) { return size_t(layer) * size_t(nc::kExperts) + size_t(expert); }
    // Read-only peek() candidate: pure lookup of slot_of_, zero side effects on stats, pins, lists or slots.
    static int peek(const ExpertSlru& c, int layer, int expert) {
        if (layer < 0 || layer >= nc::kMoeLayers || expert < 0 || expert >= nc::kExperts) return -1;
        const uint16_t s = c.slot_of_[key(layer, expert)];
        return s == kNone ? -1 : int(s);
    }
    static std::vector<uint64_t> serialize(const ExpertSlru& c) {
        std::vector<uint64_t> v;
        v.push_back(uint64_t(c.n_));
        v.push_back(uint64_t(c.used_));
        v.push_back(uint64_t(c.epoch_));
        v.push_back(uint64_t(c.protected_max_));
        const auto& st = c.stats();
        v.push_back(st.hits); v.push_back(st.misses); v.push_back(st.evictions); v.push_back(st.overflow);
        for (int seg = 0; seg < 2; ++seg) {
            v.push_back(c.list_[seg].head);
            v.push_back(c.list_[seg].tail);
            v.push_back(uint64_t(c.list_[seg].size));
        }
        for (size_t i = 0; i < c.node_.size(); ++i) {
            const auto& x = c.node_[i];
            v.push_back(x.pin); v.push_back(x.prev); v.push_back(x.next); v.push_back(x.key); v.push_back(x.seg);
        }
        for (uint16_t s : c.slot_of_) v.push_back(s);
        return v;
    }
    static bool lists_consistent(const ExpertSlru& c) {
        std::vector<uint8_t> seen(c.node_.size(), 0);
        size_t linked = 0;
        for (int seg = 0; seg < 2; ++seg) {
            const auto& l = c.list_[seg];
            std::vector<uint16_t> fwd, rev;
            for (uint16_t s = l.head, prev = kNone; s != kNone; prev = s, s = c.node_[s].next) {
                if (s >= c.used_ || seen[s]++ || c.node_[s].seg != seg || c.node_[s].prev != prev) return false;
                fwd.push_back(s);
            }
            for (uint16_t s = l.tail; s != kNone; s = c.node_[s].prev) {
                if (rev.size() >= fwd.size()) return false;
                rev.push_back(s);
            }
            std::reverse(rev.begin(), rev.end());
            if (fwd != rev || int(fwd.size()) != l.size) return false;
            linked += fwd.size();
        }
        const auto mapped = c.slot_of_.size() - size_t(std::count(c.slot_of_.begin(), c.slot_of_.end(), uint16_t(kNone)));
        return int(linked) == c.used_ && mapped == linked && c.used_ <= c.n_ && c.list_[1].size <= c.protected_max_;
    }
};
}  // namespace b70::nemochonk

namespace {

using Probe = nc::ExpertSlruProbe;
int checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 30) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545f4914f6cdd1dULL; }
    int uniform(int lo, int hi) { return lo + int(next() % uint64_t(hi - lo + 1)); }  // inclusive
};

std::vector<int> sorted_unique(std::vector<int> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

std::vector<int> dedup_deps(std::vector<int> v) { return sorted_unique(std::move(v)); }

// ================================================================================================================
// 1. ExpertSlru peek() invariance, la_hits / true_misses partition & sorted-missing 0-ULP slot-order invariance
// ================================================================================================================

struct PlanOut {
    std::vector<int> use_experts, use_slots, overflow_slots, missing;
    int hits = 0;
    uint64_t table_fnv = 0;
};

void fnv_mix(uint64_t& h, uint64_t x) {
    for (int b = 0; b < 8; ++b) { h ^= (x >> (8 * b)) & 0xff; h *= 0x100000001b3ULL; }
}

// Mirrors NemoChonkGraph::plan_experts() SLRU access order: begin_chunk, find all sorted active, collect ascending
// missing, then insert missing in ascending order (failed inserts route to overflow staging slots without eviction).
PlanOut plan_layer(nc::ExpertSlru& cache, int layer, const std::vector<int>& active_sorted, int half_slots) {
    cache.begin_chunk();
    PlanOut out;
    for (int e : active_sorted) {
        const int slot = cache.find(layer, e);
        if (slot >= 0) { ++out.hits; out.use_experts.push_back(e); out.use_slots.push_back(slot); }
        else out.missing.push_back(e);
    }
    int overflow = 0;
    for (int e : out.missing) {
        const int slot = cache.insert(layer, e);
        if (slot >= 0) { out.use_experts.push_back(e); out.use_slots.push_back(slot); }
        else out.overflow_slots.push_back(overflow++ % half_slots);
    }
    out.table_fnv = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < out.use_experts.size(); ++i) {
        fnv_mix(out.table_fnv, uint64_t(out.use_experts[i]));
        fnv_mix(out.table_fnv, uint64_t(out.use_slots[i]));
    }
    return out;
}

void test_slru_peek_and_partition() {
    nc::ExpertSlru cache(64), twin(64);
    Rng rng;
    const auto initial = Probe::serialize(cache);
    for (int i = 0; i < 200; ++i) (void)Probe::peek(cache, i % 28, i % 512);
    check(Probe::serialize(cache) == initial, "peek on empty SLRU is 0-mutation");

    int total_la_hits = 0, total_true_misses = 0, total_missing = 0, total_la_wasted = 0, total_pref = 0;
    for (int step = 0; step < 4000; ++step) {
        const int layer = rng.uniform(0, nc::kMoeLayers - 1);
        std::set<int> aset, pset;
        for (int cnt = rng.uniform(1, 20); int(aset.size()) < cnt; ) {
            aset.insert(rng.uniform(0, 2) == 0 ? rng.uniform(0, 79) : rng.uniform(0, nc::kExperts - 1));
        }
        for (int cnt = rng.uniform(0, 14); int(pset.size()) < cnt; ) {
            pset.insert(rng.uniform(0, 4) == 0 ? rng.uniform(0, 79) : rng.uniform(0, nc::kExperts - 1));
        }
        const std::vector<int> active(aset.begin(), aset.end());  // strictly ascending

        const auto before_cache = Probe::serialize(cache);
        for (int e : pset) {
            check(Probe::peek(cache, layer, e) == Probe::peek(twin, layer, e), "peek agrees on twin caches");
            for (int r = 0; r < 5; ++r) (void)Probe::peek(cache, layer, e);
        }
        check(Probe::peek(cache, -1, 5) == -1 && Probe::peek(cache, layer, -1) == -1
              && Probe::peek(cache, layer, nc::kExperts) == -1 && Probe::peek(cache, nc::kMoeLayers, 0) == -1,
              "out-of-range peek returns -1 without touching SLRU");
        check(Probe::serialize(cache) == before_cache, "peek invariance: stats/pins/epoch/lists/slots unchanged");

        const PlanOut p_la = plan_layer(cache, layer, active, 16);
        const PlanOut p_base = plan_layer(twin, layer, active, 16);
        check(p_la.missing == p_base.missing && p_la.use_slots == p_base.use_slots
              && p_la.use_experts == p_base.use_experts && p_la.overflow_slots == p_base.overflow_slots
              && p_la.table_fnv == p_base.table_fnv && Probe::serialize(cache) == Probe::serialize(twin),
              "0-ULP SLRU slot/list/table parity after lookahead peeks");
        check(Probe::lists_consistent(cache), "SLRU lists internally consistent");
        check(std::is_sorted(p_la.missing.begin(), p_la.missing.end())
              && std::adjacent_find(p_la.missing.begin(), p_la.missing.end()) == p_la.missing.end(),
              "missing list strictly ascending (insert order invariant)");

        // Partition contracts:
        //   missing M split into la_hits = M ∩ P (lookahead-covered misses) and true_misses = M \ P (uncovered misses).
        //   prefetched P split into la_hits = P ∩ M and la_wasted = P \ M.
        std::vector<int> la_hits, true_misses, la_wasted, overlap;
        std::set_intersection(p_la.missing.begin(), p_la.missing.end(), pset.begin(), pset.end(), std::back_inserter(la_hits));
        std::set_difference(p_la.missing.begin(), p_la.missing.end(), pset.begin(), pset.end(), std::back_inserter(true_misses));
        std::set_difference(pset.begin(), pset.end(), p_la.missing.begin(), p_la.missing.end(), std::back_inserter(la_wasted));
        overlap.resize(la_hits.size() + true_misses.size() + 1);
        const auto end_it = std::set_intersection(la_hits.begin(), la_hits.end(), true_misses.begin(), true_misses.end(),
                                                  overlap.begin());
        check(end_it == overlap.begin(), "la_hits and true_misses disjoint");
        std::vector<int> reunion;
        std::set_union(la_hits.begin(), la_hits.end(), true_misses.begin(), true_misses.end(), std::back_inserter(reunion));
        check(reunion == p_la.missing && la_hits.size() + true_misses.size() == p_la.missing.size(),
              "la_hits + true_misses == missing partition");
        check(la_hits.size() + la_wasted.size() == pset.size(), "la_prefetched == la_hits + la_wasted");

        total_la_hits += int(la_hits.size());
        total_true_misses += int(true_misses.size());
        total_missing += int(p_la.missing.size());
        total_la_wasted += int(la_wasted.size());
        total_pref += int(pset.size());
    }
    check(total_missing > 0 && total_la_hits > 0 && total_true_misses > 0 && total_la_wasted > 0,
          "all partition branches non-trivially exercised");
    check(total_la_hits + total_true_misses == total_missing && total_pref == total_la_hits + total_la_wasted,
          "aggregate partition identities hold");
}

// ================================================================================================================
// 2. d_raw upper-region aliasing bounds & 64 B alignment for M <= 4
// ================================================================================================================

constexpr size_t kDRawAllocRows = 64;  // NemoChonkGraph::kMaxChunk (d_raw allocated with 64 * kGdpChannels floats)
constexpr size_t kBorrowStartRow = 4;  // M <= 4 decode/verify never touches rows >= 4

static_assert(nc::kGdpChannels % 16 == 0, "row pitch in bytes is a multiple of 64 B");
static_assert((kBorrowStartRow * size_t(nc::kGdpChannels) * sizeof(float)) % 64 == 0, "borrow base 64 B aligned");

bool can_borrow_d_raw_upper(int m) { return m >= 1 && m <= int(kBorrowStartRow); }

void test_draw_upper_aliasing() {
    const size_t row_bytes = size_t(nc::kGdpChannels) * sizeof(float);
    const size_t alloc_bytes = kDRawAllocRows * row_bytes;
    const size_t borrow_begin = kBorrowStartRow * row_bytes;
    const size_t borrow_end = kDRawAllocRows * row_bytes;
    check(nc::kGdpChannels == 16896 && row_bytes == 67584u && row_bytes % 64 == 0, "kGdpChannels=16896, 64 B row stride");
    check(borrow_begin == 270336u && borrow_end - borrow_begin == 60u * row_bytes, "borrow byte bounds [270336, 4325376)");
    check(borrow_begin < borrow_end && borrow_end <= alloc_bytes, "borrow span non-empty and inside d_raw allocation");

    void* raw_mem = nullptr;
    check(posix_memalign(&raw_mem, 64, alloc_bytes) == 0 && raw_mem != nullptr, "posix_memalign 64 B allocation");
    auto* base = static_cast<uint8_t*>(raw_mem);
    check(reinterpret_cast<uintptr_t>(base) % 64 == 0, "base pointer 64 B aligned");

    for (int m = 0; m <= int(kDRawAllocRows); ++m) {
        std::memset(base, 0x5a, alloc_bytes);
        const size_t live_end = size_t(m) * row_bytes;
        if (!can_borrow_d_raw_upper(m)) {
            check(m == 0 || live_end > borrow_begin, "guard refuses M outside 1..4 where overlap would occur");
            continue;
        }
        check(live_end <= borrow_begin, "M <= 4 live region [0, M*kGdpChannels) disjoint from borrow span");
        float* fbase = reinterpret_cast<float*>(base + borrow_begin);
        const size_t nfloats = (borrow_end - borrow_begin) / sizeof(float);
        bool aligned_all = true;
        for (size_t i = 0; i < nfloats; i += 16) {
            fbase[i] = 1.0f + float(i);
            aligned_all = aligned_all && (reinterpret_cast<uintptr_t>(&fbase[i]) % 64 == 0);
        }
        check(aligned_all, "every 64 B sub-tile of borrow span is 64 B aligned");
        std::vector<uint8_t> sentinels(live_end, 0x5a);
        check(live_end == 0 || std::memcmp(base, sentinels.data(), live_end) == 0,
              "borrow writes left live d_raw rows 0..M-1 bit-identical (memcmp)");
    }
    std::free(raw_mem);
}

// ================================================================================================================
// 3. half_read[2] / d_stage[2] lookahead + post_plan + install + true_misses DAG schedule verifier
// ================================================================================================================

enum class OpKind { kH2DWrite, kInstallRead, kRawRead };

struct DagNode {
    OpKind kind;
    int half;            // staging half 0 or 1 (-1 for non-staging node)
    bool write;          // writes d_stage[half]
    std::vector<int> deps;
};

// Pure happens-before verifier: computes transitive closure; returns index of a conflicting pair without a
// happens-before order (WAR, WAW or RAW race), or -1 when the schedule is race-free.
int find_hazard(const std::vector<DagNode>& nodes, bool* ok_valid = nullptr) {
    constexpr size_t kMaxDagNodes = 2048;
    const size_t n = nodes.size();
    if (n > kMaxDagNodes) {
        if (ok_valid) *ok_valid = false;
        return -1;
    }
    std::vector<std::bitset<kMaxDagNodes>> reach(n);
    for (size_t i = 0; i < n; ++i) {
        reach[i].set(i);
        for (int d : nodes[i].deps) {
            if (d < 0 || size_t(d) >= i) {
                if (ok_valid) *ok_valid = false;
                return -1;
            }
            reach[i].set(size_t(d));
        }
    }
    for (size_t k = 0; k < n; ++k)
        for (size_t i = 0; i < n; ++i)
            if (reach[i].test(k)) reach[i] |= reach[k];

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (nodes[i].half < 0 || nodes[i].half != nodes[j].half) continue;
            if (!nodes[i].write && !nodes[j].write) continue;
            if (!reach[i].test(j) && !reach[j].test(i)) {
                if (ok_valid) *ok_valid = false;
                return int(i);
            }
        }
    }
    if (ok_valid) *ok_valid = true;
    return -1;
}

bool schedule_ok(const std::vector<DagNode>& nodes) {
    bool valid = false;
    const int h = find_hazard(nodes, &valid);
    return valid && h == -1;
}

enum class LaState { kIdle, kInFlight, kReady };

// Models lookahead H2D into staging halves + post_plan batches + install + overflow run_raw on ExpertSlru.
struct PipelineModel {
    nc::ExpertSlru cache;
    int half_slots;
    std::array<std::vector<int>, 2> half_read;            // last-reader event node ids per half
    std::array<std::vector<int>, 2> half_copied;          // un-taken H2D write node ids per half
    std::array<std::vector<int>, 2> unjoined_la_writes;   // discarded lookahead H2D writes not yet ordered into later work
    std::vector<DagNode> nodes;
    LaState la_state = LaState::kIdle;
    int la_layer = -1;
    size_t la_half = 0;
    size_t next_half = 0;
    std::vector<int> la_experts;

    PipelineModel(int slots, int hs) : cache(slots), half_slots(hs) {}

    int add_node(OpKind kind, int half, bool write, std::vector<int> deps) {
        nodes.push_back({kind, half, write, dedup_deps(std::move(deps))});
        return int(nodes.size()) - 1;
    }

    std::vector<int> issue_h2d(size_t half, bool drop_free_bug = false) {
        std::vector<int> deps;
        if (!drop_free_bug) deps = half_read[half];
        deps.insert(deps.end(), unjoined_la_writes[half].begin(), unjoined_la_writes[half].end());
        unjoined_la_writes[half].clear();  // ordered after this write; later nodes order via half_copied / half_read
        const int id = add_node(OpKind::kH2DWrite, int(half), true, std::move(deps));
        half_copied[half].push_back(id);
        return {id};
    }

    int consume(size_t half, OpKind kind, bool skip_take_copy_bug = false) {
        std::vector<int> deps;
        if (!skip_take_copy_bug) {
            deps = half_copied[half];
            deps.insert(deps.end(), unjoined_la_writes[half].begin(), unjoined_la_writes[half].end());
        }
        unjoined_la_writes[half].clear();
        deps.insert(deps.end(), half_read[half].begin(), half_read[half].end());  // in-order dev->q prior work
        const int id = add_node(kind, int(half), false, std::move(deps));
        half_read[half] = {id};
        half_copied[half].clear();
        return id;
    }

    bool start_lookahead(int layer, const std::vector<int>& pred, size_t la_h) {
        if (la_state != LaState::kIdle) return false;
        la_half = la_h;
        la_experts = sorted_unique(pred);
        la_layer = layer;
        const auto ids = issue_h2d(la_h);
        // Keep unjoined_la_writes[la_h] populated until consumed or ordered, so discard path stays WAW-safe.
        unjoined_la_writes[la_h].insert(unjoined_la_writes[la_h].end(), ids.begin(), ids.end());
        la_state = LaState::kInFlight;
        return true;
    }

    // Run one real MoE layer. `pred_layer` is layer lookahead actually prefetched for; `use_la` toggles lookahead.
    // Negative flags intentionally break specific invariants (never set in positive runs).
    void run_real_layer(int layer, const std::vector<int>& active_sorted, bool pred_matches_layer, Rng& rng,
                        bool inject_unwind = false, bool bug_drop_free = false, bool bug_skip_take_copy = false,
                        bool bug_discard_no_join = false, bool bug_leak_la_state = false) {
        const bool la_pending = la_state != LaState::kIdle;
        const bool la_match = la_pending && pred_matches_layer && la_layer == layer && la_experts.size() > 0;
        const size_t h_la = la_half;
        const std::vector<int> saved_la_experts = la_experts;

        cache.begin_chunk();
        std::vector<int> missing;
        for (int e : active_sorted) {
            if (cache.find(layer, e) < 0) missing.push_back(e);
        }
        for (int e : missing) (void)cache.insert(layer, e);  // failed inserts return -1 without evicting

        std::vector<int> la_hits_list, true_misses;
        if (la_match) {
            std::set_intersection(missing.begin(), missing.end(), saved_la_experts.begin(), saved_la_experts.end(),
                                  std::back_inserter(la_hits_list));
            std::set_difference(missing.begin(), missing.end(), saved_la_experts.begin(), saved_la_experts.end(),
                                std::back_inserter(true_misses));
            // la_hits + true_misses partition missing.
            if (la_hits_list.size() + true_misses.size() != missing.size()) check(false, "la_hits/true_misses partition");
        } else {
            true_misses = missing;
        }

        if (inject_unwind) {
            // Exception unwound before lookahead was consumed: SettleOnUnwind / reset() settles worker and must
            // return la_state to Idle (skipped only by bug_leak_la_state).
            settle_and_idle(!bug_leak_la_state);
            return;
        }

        if (!la_match) {
            // Mispredict or layer mismatch: mispredicted experts never touch cache.insert -> zero-eviction.
            // Worker must be joined/settled before la_half is reused for new H2D writes.
            if (bug_discard_no_join) {
                unjoined_la_writes[h_la].clear();
                half_copied[h_la].clear();  // drops tracking of discarded lookahead writes without ordering them
            }
            la_state = LaState::kIdle;
            la_layer = -1;
            la_experts.clear();
        }

        // Consume lookahead-covered experts from la_half via install (after join + take_copy barrier).
        if (la_match && !la_hits_list.empty()) {
            la_state = LaState::kReady;
            (void)consume(h_la, OpKind::kInstallRead, bug_skip_take_copy);
            la_state = LaState::kIdle;
            la_layer = -1;
            la_experts.clear();
        } else if (la_match) {
            la_state = LaState::kIdle;
            la_layer = -1;
            la_experts.clear();
        }

        // Copy true_misses in batches into staging halves, then install (or run_raw on simulated slot overflow).
        for (size_t at = 0; at < true_misses.size(); at += size_t(half_slots)) {
            const bool install_batch = (at / size_t(half_slots)) % 3 != 2;  // every 3rd batch exercises run_raw overflow path
            const size_t h = next_half;
            (void)issue_h2d(h, bug_drop_free);
            (void)consume(h, install_batch ? OpKind::kInstallRead : OpKind::kRawRead, bug_skip_take_copy);
            next_half ^= 1;
        }

        // Random extra lookahead for NEXT layer started mid-stream, then possibly unwound.
        if (rng.uniform(0, 7) == 0 && !inject_unwind) {
            (void)start_lookahead((layer + 1) % nc::kMoeLayers, {1, 2, 3, 4, 5}, next_half);
        }

        // A cross-layer lookahead for the NEXT layer may stay kInFlight until consumed or drained.
    }

    // Worker settle() at stream end or reset(): unjoined_la_writes keeps future writes ordered.
    void settle_and_idle(bool reset_state = true) {
        if (reset_state) la_state = LaState::kIdle;
        la_layer = -1;
        la_experts.clear();
    }
};

void test_schedule_hazards() {
    Rng rng;
    // Positive: 600 randomized multi-layer streams with lookahead matches, partial hits, layer mismatches,
    // mispredicts, next-layer prefetch and exception unwinds. Every prefix and full DAG must be race-free.
    for (int stream = 0; stream < 600; ++stream) {
        PipelineModel pm(512, rng.uniform(2, 12));
        const int n_layers = rng.uniform(6, 30);
        bool local_ok = true;
        for (int l = 0; l < n_layers; ++l) {
            const int layer = l % nc::kMoeLayers;
            if (pm.la_state == LaState::kIdle && rng.uniform(0, 1) == 1) {
                const int pred_layer = rng.uniform(0, 4) == 0 ? (layer + 2) % nc::kMoeLayers : layer;
                std::vector<int> pred;
                for (int k = 0, n = rng.uniform(1, 14); k < n; ++k) pred.push_back(rng.uniform(0, 150));
                (void)pm.start_lookahead(pred_layer, pred, pm.next_half);
            }
            std::set<int> as;
            for (int k = 0, n = rng.uniform(1, 28); k < n; ++k) as.insert(rng.uniform(0, 180));
            const std::vector<int> active(as.begin(), as.end());
            const bool unwind = rng.uniform(0, 15) == 0;
            pm.run_real_layer(layer, active, true, rng, unwind);
            if (unwind && pm.la_state != LaState::kIdle) local_ok = false;  // la_state must reset to Idle on unwind
            if (!schedule_ok(pm.nodes)) { local_ok = false; break; }
        }
        pm.settle_and_idle();  // stream end: drain pending cross-layer lookahead
        if (pm.la_state != LaState::kIdle || !schedule_ok(pm.nodes)) local_ok = false;
        check(local_ok, "randomized pipeline schedule race-free and la_state Idle on unwind/drain (stream " + std::to_string(stream) + ")");
        check(Probe::lists_consistent(pm.cache), "SLRU lists consistent after pipeline run");
    }

    // Targeted negative tests: the pure verifier must catch each injected race.
    {
        // WAR: overwrite staging half 0 while previous reader r0 has not been ordered before write w2.
        std::vector<DagNode> ns = {
            {OpKind::kH2DWrite, 0, true, {}},
            {OpKind::kInstallRead, 0, false, {0}},
            {OpKind::kH2DWrite, 0, true, {}},  // missing dep on 1
        };
        check(!schedule_ok(ns), "negative WAR race caught");
    }
    {
        // RAW: install reads staging half 0 before H2D write w0 completes (no take_copy barrier).
        std::vector<DagNode> ns = {
            {OpKind::kH2DWrite, 0, true, {}},
            {OpKind::kInstallRead, 0, false, {}},  // missing dep on 0
        };
        check(!schedule_ok(ns), "negative RAW race caught");
    }
    {
        // WAW from mispredict discard without joining lookahead H2D: both w0 and w2 depend only on r_prev, not each other.
        std::vector<DagNode> ns = {
            {OpKind::kInstallRead, 1, false, {}},
            {OpKind::kH2DWrite, 1, true, {0}},
            {OpKind::kH2DWrite, 1, true, {0}},  // missing join on discarded la write 1
        };
        check(!schedule_ok(ns), "negative WAW race (mispredict discard without join) caught");
    }
    // Verify PipelineModel's own negative flags reproduce races that schedule_ok catches.
    for (int bug = 0; bug < 3; ++bug) {
        PipelineModel pm(16, 2);  // tiny half_slots forces many half reuses so races must surface
        Rng br; br.s = uint64_t(1000 + bug);
        for (int l = 0; l < 12; ++l) {
            std::set<int> as;
            for (int k = 0; k < 12; ++k) as.insert(k * 3);
            const std::vector<int> active(as.begin(), as.end());
            if (l == 0 || pm.la_state == LaState::kIdle) (void)pm.start_lookahead(999 /*wrong layer*/, {1, 2, 3}, 0);
            pm.run_real_layer(l, active, false, br, false, bug == 0, bug == 1, bug == 2, false);
        }
        check(!schedule_ok(pm.nodes), "PipelineModel negative flag " + std::to_string(bug) + " produces detectable hazard");
    }
    // Unwind state-machine invariant: bug_leak_la_state leaves la_state != kIdle (caught by postcondition);
    // normal unwind resets la_state to kIdle and leaves the subsequent schedule race-free.
    {
        PipelineModel good(128, 4), leaky(128, 4);
        Rng r1, r2;
        const std::vector<int> active = {1, 5, 9, 20};
        (void)good.start_lookahead(0, {2, 5, 7}, 0);
        good.run_real_layer(0, active, true, r1, /*inject_unwind=*/true, false, false, false, false);
        (void)leaky.start_lookahead(0, {2, 5, 7}, 0);
        leaky.run_real_layer(0, active, false, r2, /*inject_unwind=*/true, false, false, false, /*bug_leak_la_state=*/true);
        check(good.la_state == LaState::kIdle && schedule_ok(good.nodes), "clean unwind resets la_state and is race-free");
        check(leaky.la_state != LaState::kIdle, "leaky unwind postcondition violation detected by la_state check");
    }

    // Mispredict zero-eviction: lookahead peeks + staging copies never mutate ExpertSlru or cause evictions;
    // SLRU state is 0-ULP identical to pure plan baseline across 500 steps.
    {
        nc::ExpertSlru c_look(300), c_base(300);
        Rng r;
        for (int step = 0; step < 500; ++step) {
            const int layer = step % nc::kMoeLayers;
            std::set<int> as;
            for (int k = 0, n = r.uniform(5, 25); k < n; ++k) as.insert(r.uniform(0, 200));
            const std::vector<int> active(as.begin(), as.end());
            const uint64_t ev0 = c_look.stats().evictions;
            for (int k = 0; k < 16; ++k) (void)Probe::peek(c_look, layer, r.uniform(0, 511));
            check(c_look.stats().evictions == ev0, "lookahead prefetch/peek causes 0 cache evictions");
            (void)plan_layer(c_look, layer, active, 16);
            (void)plan_layer(c_base, layer, active, 16);
            if (Probe::serialize(c_look) != Probe::serialize(c_base)) {
                check(false, "ExpertSlru 0-ULP parity diverged under lookahead");
            }
        }
        check(true, "mispredict zero-eviction + 0-ULP SLRU parity over 500 steps");
    }
}

// ================================================================================================================
// 4. OneJobThread bounded FIFO ordering model
// ================================================================================================================

// Verbatim single-slot OneJobThread state machine (kIdle=0 < kPosted=1 < kAnnounced=2 < kDone=3).
struct SingleSlotOneJobModel {
    enum State { kIdle = 0, kPosted = 1, kAnnounced = 2, kDone = 3 };
    State state = kIdle;

    void post() {
        if (state != kIdle) throw std::logic_error("the copy thread still has a job");
        state = kPosted;
    }
    void announce() { state = kAnnounced; }
    bool wait_announced_returns_now() const { return state >= kAnnounced || state == kIdle; }
    void mark_done() { state = kDone; }
    void finish() { state = kIdle; }
};

// Ticket-tagged bounded FIFO job worker: per-job announcement state, FIFO execution order, capacity bound.
class TicketJobWorker {
public:
    explicit TicketJobWorker(size_t capacity) : capacity_(capacity), thread_([this] { work(); }) {}
    ~TicketJobWorker() {
        {
            std::lock_guard lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    uint64_t try_post(std::function<void(uint64_t)> fn) {
        std::lock_guard lk(mu_);
        if (q_.size() >= capacity_) return 0;  // bounded FIFO full
        const uint64_t seq = next_seq_++;
        st_[seq] = JobState{};
        q_.push_back({seq, std::move(fn)});
        cv_.notify_all();
        return seq;
    }

    void announce(uint64_t seq) {
        {
            std::lock_guard lk(mu_);
            st_[seq].announced = true;
        }
        cv_.notify_all();
    }

    bool is_announced(uint64_t seq) {
        std::lock_guard lk(mu_);
        return st_[seq].announced || st_[seq].done;
    }

    void wait_announced(uint64_t seq) {
        std::unique_lock lk(mu_);
        cv_.wait(lk, [&] { return st_[seq].announced || st_[seq].done; });
    }

    void finish(uint64_t seq) {
        std::unique_lock lk(mu_);
        cv_.wait(lk, [&] { return st_[seq].done; });
    }

    std::vector<uint64_t> execution_order() {
        std::lock_guard lk(mu_);
        return exec_order_;
    }

private:
    struct JobState { bool announced = false, done = false; };
    struct Item { uint64_t seq; std::function<void(uint64_t)> fn; };

    void work() {
        std::unique_lock lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
            if (q_.empty() && stop_) return;
            Item item = std::move(q_.front());
            q_.pop_front();
            exec_order_.push_back(item.seq);
            lk.unlock();
            item.fn(item.seq);
            lk.lock();
            st_[item.seq].done = true;
            cv_.notify_all();
        }
    }

    const size_t capacity_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::map<uint64_t, JobState> st_;
    std::vector<uint64_t> exec_order_;
    uint64_t next_seq_ = 1;
    bool stop_ = false;
    std::thread thread_;
};

void test_one_job_thread_ordering() {
    // 1. Raw single-slot state machine hazard demonstration.
    {
        SingleSlotOneJobModel t;
        t.post();
        t.announce();
        check(t.wait_announced_returns_now(), "un-tagged OneJobThread wait_announced satisfied by lookahead kAnnounced");
        bool post_threw = false;
        try { t.post(); } catch (const std::logic_error&) { post_threw = true; }
        check(post_threw, "post_plan cannot post on busy OneJobThread (lookahead must not share raw state)");
        t.mark_done();
        t.finish();
        t.post();
        t.mark_done();
        t.finish();
        check(t.state == SingleSlotOneJobModel::kIdle, "drained single-slot thread returns to kIdle and accepts next job");
    }

    // 2. Bounded FIFO capacity=1: lookahead running + post_plan queued -> queue full rejects extra post,
    //    lookahead's announce does NOT satisfy post_plan's ticket wait_announced.
    {
        TicketJobWorker w(1);
        std::mutex g_mu;
        std::condition_variable g_cv;
        bool release_la = false;
        uint64_t la_seq = 0, plan_seq = 0;

        la_seq = w.try_post([&](uint64_t seq) {
            w.announce(seq);  // lookahead announces partial work BEFORE job finishes
            std::unique_lock lk(g_mu);
            g_cv.wait(lk, [&] { return release_la; });
        });
        // Wait until lookahead has announced so worker is guaranteed running it (queue empty).
        w.wait_announced(la_seq);
        plan_seq = w.try_post([&](uint64_t seq) {
            w.announce(seq);
        });
        check(plan_seq != 0 && plan_seq != la_seq, "post_plan queued behind lookahead job in bounded FIFO");
        check(w.try_post([&](uint64_t) {}) == 0, "bounded FIFO capacity=1 rejects 2nd queued job (lookahead running + plan queued)");

        std::atomic<bool> plan_started_body{false};
        (void)plan_started_body;
        // Poster thread waits for post_plan's specific ticket announcement.
        std::mutex p_mu;
        std::condition_variable p_cv;
        bool poster_returned = false;
        std::thread poster([&] {
            w.wait_announced(plan_seq);
            {
                std::lock_guard lk(p_mu);
                poster_returned = true;
            }
            p_cv.notify_all();
        });

        check(w.is_announced(la_seq) && !w.is_announced(plan_seq),
              "lookahead announce fired while post_plan ticket remains unannounced");
        {
            std::lock_guard lk(p_mu);
            // Deterministic: post_plan cannot have been announced because lookahead still holds worker on gate.
            check(!poster_returned && !w.is_announced(plan_seq),
                  "post_plan wait_announced not satisfied by lookahead announce while lookahead blocked");
        }

        {
            std::lock_guard lk(g_mu);
            release_la = true;
        }
        g_cv.notify_all();
        w.finish(plan_seq);
        poster.join();

        {
            std::lock_guard lk(p_mu);
            check(poster_returned, "post_plan wait_announced returns once post_plan itself announces");
        }
        const auto order = w.execution_order();
        check(order.size() == 2 && order[0] == la_seq && order[1] == plan_seq,
              "bounded FIFO executes lookahead then post_plan in exact FIFO order");
    }

    // 3. Two-channel OneJobThread separation: lookahead on its own worker announces early & stays running;
    //    post_plan on h2d worker announces later — post_plan's wait_announced sees post_plan's body progress.
    {
        TicketJobWorker la_w(2), h2d_w(2);
        std::mutex mu;
        std::condition_variable cv;
        bool la_gate = false;
        bool la_announced_body = false, plan_body_progressed = false;

        const uint64_t la_t = la_w.try_post([&](uint64_t seq) {
            {
                std::lock_guard lk(mu);
                la_announced_body = true;
            }
            la_w.announce(seq);
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return la_gate; });
        });
        const uint64_t plan_t = h2d_w.try_post([&](uint64_t seq) {
            {
                std::lock_guard lk(mu);
                plan_body_progressed = true;
            }
            h2d_w.announce(seq);
        });
        la_w.wait_announced(la_t);
        h2d_w.wait_announced(plan_t);  // must return only because post_plan announced, not lookahead
        {
            std::lock_guard lk(mu);
            check(plan_body_progressed && la_announced_body && !la_gate,
                  "post_plan wait_announced on h2d channel returns on post_plan while lookahead still blocked");
        }
        {
            std::lock_guard lk(mu);
            la_gate = true;
        }
        cv.notify_all();
        la_w.finish(la_t);
        h2d_w.finish(plan_t);
    }
}

// ================================================================================================================
// 5. MTP_CONF_TAU early-stop, tau == 0.0 exact rollback & tie/NaN margin
// ================================================================================================================

// Margin contract: v1 - v2, except 0.0f when runner-up v2 <= -1e37f (masked / single-candidate sentinel).
float mtp_margin(float v1, float v2) {
    return v2 <= -1e37f ? 0.0f : (v1 - v2);
}

// Early-stop contract: tau == 0.0 disables early stop entirely (exact rollback). When tau > 0, stop whenever
// margin < tau; NaN margin fails the `margin >= tau` test and therefore stops safely (fail-closed).
bool mtp_early_stop(float tau, float margin) {
    return tau > 0.0f && !(margin >= tau);
}

struct Top2 { float v1, v2; int idx; };

Top2 top2_of(std::span<const float> logits) {
    int best = 0, second = -1;
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[size_t(best)]) { second = best; best = int(i); }
        else if (second < 0 || logits[i] > logits[size_t(second)]) second = int(i);
    }
    const float v1 = logits[size_t(best)];
    const float v2 = second >= 0 ? logits[size_t(second)] : -std::numeric_limits<float>::infinity();
    return {v1, v2, best};
}

// Simulate drafting k_max tokens given per-draft logit vectors (each draft's candidate logits).
std::vector<int32_t> draft_with_tau(float tau, int k_max, const std::vector<std::vector<float>>& step_logits) {
    std::vector<int32_t> out;
    const int limit = std::min(k_max, int(step_logits.size()));
    for (int i = 0; i < limit; ++i) {
        const Top2 t = top2_of(step_logits[size_t(i)]);
        if (mtp_early_stop(tau, mtp_margin(t.v1, t.v2))) break;
        out.push_back(int32_t(t.idx));
    }
    return out;
}

std::vector<int32_t> draft_baseline(int k_max, const std::vector<std::vector<float>>& step_logits) {
    std::vector<int32_t> out;
    const int limit = std::min(k_max, int(step_logits.size()));
    for (int i = 0; i < limit; ++i) {
        const auto& v = step_logits[size_t(i)];
        int best = 0;
        for (size_t j = 1; j < v.size(); ++j) if (v[j] > v[size_t(best)]) best = int(j);
        out.push_back(int32_t(best));  // verbatim k_max loop, no margin gate
    }
    return out;
}

// Lossless target-verify simulation: target's own next-token choices are fixed by `target_choice` and never depend
// on draft count; accepts longest draft prefix matching target + 1 bonus target token per step.
std::vector<int32_t> simulate_spec_decode(float tau, int k_max, int n_steps,
                                          const std::vector<std::vector<float>>& step_logits,
                                          uint64_t seed) {
    std::vector<int32_t> emitted;
    uint64_t state = seed + 1;
    auto target_next = [&](uint64_t pos, int32_t prev) -> int32_t {
        uint64_t x = state ^ (pos * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(uint32_t(prev)) * 0xbf58476d1ce4e5b9ULL);
        x ^= x >> 31;
        return int32_t(x % 512);
    };
    int32_t cur = 12345;
    uint64_t pos = 0;
    // Emit until a fixed target token budget (target_len = n_steps * 4 tokens) rather than fixed step count,
    // since early-stopped drafts emit fewer tokens per verify step by design.
    const size_t target_len = size_t(n_steps) * 4;
    size_t step = 0;
    while (emitted.size() < target_len) {
        std::vector<std::vector<float>> sl;
        for (int i = 0; i < k_max; ++i) {
            std::vector<float> logits = step_logits[(size_t(i) + step) % step_logits.size()];
            logits.push_back(float((uint64_t(pos + uint64_t(i)) * 97u + uint64_t(cur)) % 7u) * 0.25f);
            sl.push_back(std::move(logits));
        }
        ++step;
        const auto drafts = draft_with_tau(tau, k_max, sl);
        int32_t prev = cur;
        uint64_t p = pos;
        for (size_t i = 0; i < drafts.size() && emitted.size() < target_len; ++i) {
            const int32_t t_tok = target_next(p, prev);
            if (t_tok != drafts[i]) break;
            emitted.push_back(drafts[i]);
            prev = drafts[i];
            ++p;
        }
        const int32_t bonus = target_next(p, prev);
        emitted.push_back(bonus);
        cur = bonus;
        pos = p + 1;
    }
    emitted.resize(target_len);
    return emitted;
}

void test_mtp_conf_tau() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    // Tie margin: exact +0.0f, early stop for tau > 0, never for tau == 0.
    check(mtp_margin(2.5f, 2.5f) == 0.0f && !std::signbit(mtp_margin(2.5f, 2.5f)), "tie v1==v2 margin is exact +0.0");
    check(mtp_margin(0.0f, -0.0f) == 0.0f, "signed-zero tie margin 0");
    // v2 <= -1e37f boundary.
    check(mtp_margin(10.0f, -1e37f) == 0.0f, "v2 == -1e37f returns 0.0 (<= boundary)");
    check(mtp_margin(-inf, -2.0e37f) == 0.0f, "v2 < -1e37f returns 0.0 even with v1=-inf");
    const float just_above = std::nextafter(-1e37f, 0.0f);
    check(just_above > -1e37f && mtp_margin(-1e37f, just_above) == (-1e37f - just_above)
          && mtp_margin(-1e37f, just_above) != 0.0f, "v2 just above -1e37f computes exact v1 - v2");
    check(mtp_margin(3.5f, 1.25f) == 2.25f && mtp_margin(1.0f, 3.0f) == -2.0f, "ordinary margins v1 - v2");

    // NaN margins: propagate NaN from subtraction unless v2 <= -1e37f; early stop safe on NaN when tau > 0, never at tau=0.
    check(std::isnan(mtp_margin(nan, 1.0f)) && std::isnan(mtp_margin(1.0f, nan)), "NaN logit produces NaN margin");
    check(mtp_early_stop(1.8f, nan) && !mtp_early_stop(0.0f, nan), "NaN margin stops when tau>0, ignored on tau=0 rollback");

    // Threshold semantics: margin == tau continues (>= tau), margin just below tau stops.
    check(!mtp_early_stop(1.8f, 1.8f) && mtp_early_stop(1.8f, std::nextafter(1.8f, 0.0f)), "margin >= tau continues, < tau stops");
    for (float m : {0.0f, -1.0f, 0.5f, inf, -inf}) {
        check(!mtp_early_stop(0.0f, m), "tau == 0.0 never early-stops (exact rollback)");
    }

    // Directed draft plans: tie at pos 1 with tau=1.8 stops after 1 draft; tau=0 drafts all k_max.
    std::vector<std::vector<float>> logits = {
        {1.0f, 5.0f, 2.0f},      // v1=5, v2=2 -> margin 3.0 (idx 1)
        {3.0f, 3.0f, 0.0f},      // tie -> margin 0.0 (idx 0)
        {9.0f, 1.0f, 2.0f},      // margin 8.0 (idx 0)
    };
    const auto base = draft_baseline(3, logits);
    check(base == std::vector<int32_t>({1, 0, 0}), "baseline greedy argmax indices");
    check(draft_with_tau(1.8f, 3, logits) == std::vector<int32_t>({1}), "tau=1.8 early-stops at tie margin 0");
    check(draft_with_tau(2.5f, 3, logits) == std::vector<int32_t>({1}), "tau=2.5 stops on margin 0 too");
    check(draft_with_tau(0.0f, 3, logits) == base, "tau=0.0 exact rollback to full k_max drafts on ties");

    // Randomized tau=0 rollback + strict-prefix property + lossless target stream invariance.
    Rng r;
    bool all_rollback_exact = true, all_prefix = true, all_lossless = true;
    for (int t = 0; t < 5000; ++t) {
        std::vector<std::vector<float>> sl(5);
        for (auto& row : sl) {
            row.resize(size_t(r.uniform(2, 32)));
            for (float& x : row) {
                const int kind = r.uniform(0, 19);
                if (kind == 0) x = nan;
                else if (kind == 1) x = -1e38f;
                else if (kind == 2) x = -1e37f;
                else if (kind <= 5) x = 1.0f;  // encourage ties
                else x = float(r.uniform(-5000, 5000)) * 0.125f;
            }
        }
        const auto b = draft_baseline(5, sl);
        const auto z = draft_with_tau(0.0f, 5, sl);
        if (z != b) all_rollback_exact = false;
        for (float tau : {0.5f, 1.8f, 2.2f}) {
            const auto d = draft_with_tau(tau, 5, sl);
            if (d.size() > b.size() || !std::equal(d.begin(), d.end(), b.begin())) all_prefix = false;
        }
        const auto s0 = simulate_spec_decode(0.0f, 5, 12, sl, uint64_t(t) * 977);
        for (float tau : {0.5f, 1.8f, 2.2f}) {
            if (simulate_spec_decode(tau, 5, 12, sl, uint64_t(t) * 977) != s0) all_lossless = false;
        }
    }
    check(all_rollback_exact, "tau == 0.0 bitwise-exact draft rollback across 5000 random cases (incl. ties/NaN/-1e37)");
    check(all_prefix, "early-stop draft sequence is always a prefix of baseline draft sequence");
    check(all_lossless, "early-stop changes only draft count; verified target token stream is 0-ULP identical");
}

}  // namespace

int main() {
    test_slru_peek_and_partition();
    test_draw_upper_aliasing();
    test_schedule_hazards();
    test_one_job_thread_ordering();
    test_mtp_conf_tau();
    std::printf("NEMOCHONK_NC9_CPU %s checks=%d failures=%d\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
