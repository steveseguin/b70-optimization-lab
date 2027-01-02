// The Python driver inserts the production methods at the marked locations.
// Only the queue, driver, page allocation and model computation are simulated.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>
// @headers@

using namespace b70;
constexpr size_t MiB = 1u << 20, page = 2 * MiB;
constexpr int ZE_RESULT_SUCCESS = 0;
namespace vmm_detail {
void check(int rc, const char* op) { if (rc) throw std::runtime_error(op); }
size_t round_up(size_t n, size_t a) { return (n + a - 1) / a * a; }
}

struct Queue {
    int waits = 0, clears = 0, fail_wait = -1;
    bool dirty = false, fail_submit = false;
    void memset(float* p, int val, size_t bytes) {
        assert(val == 0 && bytes == sizeof(float));
        if (fail_submit) throw std::runtime_error("memset");
        *p = 0;
        ++clears;
        dirty = true;
    }
    Queue& memcpy(int32_t* out, const int32_t* in, size_t) { *out = *in; return *this; }
    void wait_and_throw() {
        if (++waits == fail_wait) throw std::runtime_error("drain");
        dirty = false;
    }
};
struct Device { Queue q; };

struct State {
    Queue& queue;
    struct { size_t page = ::page, granularity = ::page; int ctx = 0; } native;
    struct Driver {
        Queue& q;
        int fail_after = -1;
        std::vector<size_t> unmapped;
        int zeVirtualMemUnmap_fn(int, size_t address, size_t bytes) {
            assert(!q.dirty && bytes == page);
            if (int(unmapped.size()) == fail_after) return 1;
            unmapped.push_back(address);
            return 0;
        }
        int zePhysicalMemDestroy_fn(int, size_t) { return 0; }
    } api;
    size_t stride = 16 * page, creates = 0, physical = 0;
    std::vector<std::vector<size_t>> slots;
    std::vector<size_t> free;
    mutable std::mutex mutex;
    bool rollback_failed = false;
    State(Queue& q, int n) : queue(q), api{q, -1, {}}, slots(n) {}
    size_t addr(size_t s, size_t i) const { return s * stride + i * page; }
    // @lock@
    // @unmap@
};

struct Pool {
    mutable State s;
    explicit Pool(Queue& q, int n) : s(q, n) {}
    State& state() const { return s; }
    // @counters@
    // @release@
    size_t maps = 0, cleared = 0;
    int fail_slot = -1;
    void* slot_ptr(int) { return nullptr; }
    size_t ensure_committed(int slot, size_t bytes, bool zero_new) {
        auto& handles = s.slots.at(slot);
        if (slot == fail_slot) throw std::runtime_error("map");
        while (handles.size() * page < bytes) {
            if (s.free.empty()) {
                s.free.push_back(++s.creates);
                ++s.physical;
            }
            handles.push_back(s.free.back());
            s.free.pop_back();
            ++maps;
            if (zero_new) ++cleared;
        }
        return handles.size() * page;
    }
};

// Select the graph's production growth branch after loading the host-only
// headers. This exercises #225 rollback without compiling a device kernel.
#define SYCL_LANGUAGE_VERSION 202001
namespace b70::lfm3_vmm_zero {
void poison_new(Queue&, void*, size_t, size_t, Poison) { assert(false); }
}
struct Base {
    virtual void reset() = 0;
    virtual int32_t forward_chunk(const int32_t*, int, bool) = 0;
};
struct Graph : Base {
    Device device, *dev = &device;
    Pool pool, *vmm_kv = &pool;
    int vmm_slots, vmm_committed_pos = 0, max_ctx = 32768, cur_pos = 0;
    size_t vmm_row_bytes;
    bool vmm_healthy_ = true, seq_had_picture_ = true;
    size_t last_cut_len_ = 7;
    float conv = 1;
    struct Layer { float* conv_state; };
    std::vector<Layer> layers{{&conv}, {nullptr}};
    struct { int n_embd = 1, vocab_size = 32; } cfg;
    int d_conv() const { return 1; }
    std::vector<int> lookup_{1}, lookup_hist_{2};
    struct { int history = 3; void on_reset() { history = 0; } } hc;
    Graph(int n, size_t row = 1024) : pool(dev->q, n), vmm_slots(n), vmm_row_bytes(row) {}

    struct Json { bool stopped() const { return false; } } *json_engine_ = nullptr;
    float* d_logits = nullptr;
    int32_t next_id = 7, *d_argmax = &next_id;
    bool logits_selection_active() const { return false; }
    int32_t sample_last_row_1rank(Queue&, float*, int, int) { throw std::logic_error("sampling"); }
    void launch_argmax(Queue&, float*, int, int32_t*) {}
    void forward_rows(const int32_t*, int rows, int, bool) {
        assert(!vmm_healthy_);
        ensure_vmm_kv(cur_pos + rows);
        assert(!vmm_healthy_ && cur_pos + rows <= vmm_committed_pos);
        dev->q.dirty = true;
    }
    void commit_tokens(const int32_t*, int rows) { cur_pos += rows; }
    // @reset@
    // @grow@
    // @forward@
};
#undef SYCL_LANGUAGE_VERSION

static void options(bool batch, bool keep, bool skip = false) {
    setenv("B70_LFM3_BATCH_VMM_RESET", batch ? "1" : "0", 1);
    setenv("B70_LFM3_KEEP_FIRST_KV_PAGE", keep ? "1" : "0", 1);
    setenv("B70_LFM3_SKIP_NEW_KV_CLEAR", skip ? "1" : "0", 1);
}

template<class F> void expect_throw(F f) {
    try { f(); assert(false); } catch (const std::runtime_error&) {}
}

static void reset_case(const std::vector<int>& layout, bool batch, bool keep, int fail_wait, int fail_after) {
    Graph g(int(layout.size()));
    auto& q = g.dev->q;
    auto& s = g.pool.s;
    for (int i = 0; i < g.vmm_slots; ++i) g.pool.ensure_committed(i, layout[i] * page, false);
    auto remaining = s.slots;
    g.cur_pos = g.vmm_committed_pos = 13;
    g.last_cut_len_ = 7;
    q.fail_wait = fail_wait;
    s.api.fail_after = fail_after;
    const bool fail = fail_wait > 0 || fail_after >= 0;
    if (fail) expect_throw([&] { g.reset(); });
    else g.reset();
    assert(g.vmm_healthy_ == !fail && !g.cur_pos && !g.seq_had_picture_ && g.last_cut_len_ == 0);
    assert(g.lookup_.empty() && g.lookup_hist_.empty() && !g.hc.history && !g.conv && q.clears == 1);

    // Compare every retained and returned handle, including the failing page.
    int waits = 1, released = 0;
    bool stopped = fail_wait == 1;
    for (size_t i = 0; i < remaining.size() && !stopped; ++i) {
        auto& slot = remaining[i];
        if (slot.size() <= size_t(keep)) continue;
        if ((!batch || keep) && ++waits == fail_wait) break;
        while (slot.size() > size_t(keep)) {
            if (released == fail_after) { stopped = true; break; }
            assert(s.api.unmapped.at(released) == s.addr(i, slot.size() - 1));
            assert(s.free.at(released++) == slot.back());
            slot.pop_back();
        }
    }
    assert(q.waits == waits && s.slots == remaining);
    assert(s.free.size() == size_t(released) && s.api.unmapped.size() == s.free.size());
    const bool all_backed = !layout.empty() && *std::min_element(layout.begin(), layout.end()) > 0;
    assert(g.vmm_committed_pos == (!fail && keep && all_backed ? 2048 : 0));
    if (fail) {
        s.api.fail_after = q.fail_wait = -1;
        options(batch, true); // recovery overrides retention, even after a live toggle
        g.reset();
        assert(g.vmm_healthy_ && !g.vmm_committed_pos && !g.pool.total_committed_bytes());
        assert(s.free.size() == s.physical && s.api.unmapped.size() == s.physical);
        std::sort(s.free.begin(), s.free.end());
        for (size_t i = 0; i < s.free.size(); ++i) assert(s.free[i] == i + 1);
        options(batch, keep);
    }
}

static void matrix() {
    int runs = 0, drains = 0, failures = 0;
    for (bool batch : {false, true}) for (bool keep : {false, true}) {
        options(batch, keep);
        for (int n = 0; n <= 9; ++n) for (int shape = 0; shape < 8; ++shape) {
            std::vector<int> layout;
            int pages = 0, waits = 1;
            for (int i = 0; i < n; ++i) {
                const int count = shape < 4 ? shape : (shape + i) % 4;
                layout.push_back(count);
                pages += std::max(0, count - int(keep));
                if ((!batch || keep) && count > int(keep)) ++waits;
            }
            reset_case(layout, batch, keep, -1, -1);
            ++runs;
            for (int i = 1; i <= waits; ++i) {
                reset_case(layout, batch, keep, i, -1);
                ++drains;
            }
            for (int i = 0; i < pages; ++i) {
                reset_case(layout, batch, keep, -1, i);
                ++failures;
            }
        }
    }
    std::cout << "reset matrix: " << runs << " clean, " << drains << " wait failures, "
              << failures << " unmap failures passed\n";
}

struct Counts { size_t maps, unmaps, peak; };
static Counts trace_requests(size_t row, bool mixed, bool keep, bool skip) {
    options(true, keep, skip);
    Graph g(22, row);
    size_t peak = 0;
    for (int i = 0; i < (mixed ? 48 : 100); ++i) {
        g.reset();
        if (!i) assert(!g.vmm_committed_pos && !g.pool.total_committed_bytes() && !g.pool.maps);
        else assert(g.vmm_committed_pos == (keep ? int(page / row) : 0));
        const int rows = mixed && i % 4 == 0 ? 32768 : 128;
        const size_t before = g.pool.maps;
        g.forward_chunk(nullptr, rows, true);
        assert(g.cur_pos == rows && g.vmm_healthy_);
        if (keep && i && rows == 128) assert(g.pool.maps == before);
        assert(g.pool.cleared == (skip ? 0 : g.pool.maps));
        peak = std::max(peak, g.pool.total_physical_allocated_bytes());
    }
    Counts counts{g.pool.maps, g.pool.s.api.unmapped.size(), peak / MiB};
    // The measured interval ends at the final request. Explicit full trim
    // must also reclaim the retained first pages.
    options(true, false);
    g.reset();
    assert(g.pool.shrink_free_pool() == peak && !g.pool.total_physical_allocated_bytes());
    return counts;
}

static void compare(size_t row, bool mixed, size_t maps, size_t retained, size_t peak) {
    for (bool skip : {false, true}) {
        const auto a = trace_requests(row, mixed, false, skip);
        const auto b = trace_requests(row, mixed, true, skip);
        assert(a.maps == maps && a.unmaps == maps - 22 && a.peak == peak);
        assert(b.maps == retained && b.unmaps == retained - 22 && b.peak == peak);
        if (!skip) std::cout << (row == 1024 ? "FP16" : "Q8") << (mixed ? " 48 mixed" : " 100 x 128")
            << " maps " << a.maps << " -> " << b.maps << ", unmaps " << a.unmaps << " -> " << b.unmaps
            << ", peak " << a.peak << " MiB (skip=0/1)\n";
    }
}

static void recovery() {
    options(true, true);
    Graph g(22);
    g.reset();
    assert(!g.pool.total_committed_bytes());
    g.dev->q.fail_wait = g.dev->q.waits + 1;
    expect_throw([&] { g.forward_chunk(nullptr, 128, true); });
    assert(!g.vmm_healthy_ && g.pool.total_committed_bytes() == 22 * page);
    g.reset();
    assert(g.vmm_healthy_ && !g.vmm_committed_pos && !g.pool.total_committed_bytes());
    g.forward_chunk(nullptr, 128, true);
    assert(g.pool.maps == 44 && g.pool.s.api.unmapped.size() == 22);
    std::cout << "short/recovery/short maps " << g.pool.maps << ", unmaps "
              << g.pool.s.api.unmapped.size() << ", cold mapped_bytes=0\n";

    // A growth rollback to page zero must still force full release.
    g.pool.fail_slot = 5;
    expect_throw([&] { g.ensure_vmm_kv(2049); });
    assert(!g.vmm_healthy_ && g.vmm_committed_pos == 2048 && g.pool.total_committed_bytes() == 22 * page);
    g.reset();
    assert(g.vmm_healthy_ && !g.pool.total_committed_bytes());
    g.pool.fail_slot = -1;
    g.max_ctx = 128;
    g.ensure_vmm_kv(128);
    g.reset();
    assert(g.vmm_committed_pos == 128);
    g.dev->q.fail_submit = true;
    expect_throw([&] { g.reset(); });
    assert(!g.vmm_healthy_ && !g.vmm_committed_pos);
    g.dev->q.fail_submit = false;
    g.reset();
    assert(!g.pool.total_committed_bytes());
}

static void diagnostics() {
    options(true, true);
    Graph g(2);
    setenv("B70_LFM3_VMM_STATS", "1", 1);
    g.ensure_vmm_kv(2049);
    g.reset();
    try {
        lfm3_vmm_keep::HealthGuard prefill(g.vmm_healthy_);
        g.forward_chunk(nullptr, 1, true);
        assert(!g.vmm_healthy_);
        throw std::runtime_error("restore");
    } catch (const std::runtime_error&) {}
    assert(!g.vmm_healthy_);
    g.reset();
    g.pool.s.rollback_failed = true;
    const int waits = g.dev->q.waits;
    try { g.reset(); assert(false); } catch (const std::logic_error&) {}
    assert(!g.vmm_healthy_ && g.dev->q.waits == waits + 1);
    setenv("B70_LFM3_VMM_STATS", "0", 1);
}

int main() {
    for (auto key : {"B70_LFM3_BATCH_VMM_RESET", "B70_LFM3_KEEP_FIRST_KV_PAGE",
                     "B70_LFM3_VMM_STATS", "B70_LFM3_VMM_POISON_NEW"}) unsetenv(key);
    assert(lfm3_vmm_keep::batch_reset_enabled() && !lfm3_vmm_keep::keep_first_page_enabled()
           && !lfm3_vmm_keep::stats_enabled());
    setenv("B70_LFM3_KEEP_FIRST_KV_PAGE", "10", 1);
    assert(!lfm3_vmm_keep::keep_first_page_enabled());
    matrix();
    diagnostics();
    compare(1024, false, 2200, 22, 44);
    compare(512, false, 2200, 22, 44);
    compare(1024, true, 5016, 3982, 704);
    compare(512, true, 2904, 1870, 352);
    recovery();
}
