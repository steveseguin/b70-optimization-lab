// Issue #195. The Python runner inserts the production methods at the marked
// sites. Only device storage, kernel execution and prompt evaluation are faked.
#include "inkling2_cache.hpp"
#include <cassert>
#include <chrono>
#include <memory>
#include <optional>
#include <span>

using namespace b70;
using Ids = std::vector<int32_t>;
constexpr int positions = 4101;  // a full KV piece, a tail and a wrapped tap ring

// Linker interposition keeps the real vector and PageAlignedBuffer allocators
// (including ASan instrumentation) and needs no fault switch in the engine.
enum Site { none, tokens, pictures, logits, conv, local, kv, part, taps };
static struct {
    int fail_at = none, allocations = 0, copies = 0, drains = 0;
    bool track = false, wait_oom = false, device_oom = false, async_error = false;
    void allocation(size_t bytes, bool aligned) {
        if (!track) return;
        ++allocations;
        assert(copies == 0 && allocations <= taps);
        assert(aligned == (allocations >= logits));
        // Two vector allocations, then page-rounded buffers. K and V together
        // need nine pages, each split rank's 4096-row staging buffer needs two.
        constexpr size_t sizes[] = {0, positions * sizeof(int32_t), sizeof(ink_state::PictureSlot),
                                    4096, 4096, 4096, 9 * 4096, 2 * 4096, 4096};
        assert(bytes == sizes[allocations]);
        if (allocations == fail_at) throw std::bad_alloc();
    }
} probe;
extern "C" void* __real__Znwm(size_t);
extern "C" void* __real__ZnwmSt11align_val_t(size_t, std::align_val_t);
extern "C" void* __wrap__Znwm(size_t n) {
    probe.allocation(n, false);
    return __real__Znwm(n);
}
extern "C" void* __wrap__ZnwmSt11align_val_t(size_t n, std::align_val_t a) {
    probe.allocation(n, true);
    return __real__ZnwmSt11align_val_t(n, a);
}

struct AsyncError {};
namespace sycl {
template<int> struct nd_item {
    size_t i;
    size_t get_global_linear_id() const { return i; }
};
template<int> struct nd_range { size_t global, local; };
struct queue {
    bool is_in_order() const { return true; }
    template<class Kernel> void parallel_for(nd_range<1> r, Kernel kernel) {
        for (size_t i = 0; i < r.global; ++i) kernel({i});
    }
    void memcpy(void* dst, const void* src, size_t n) {
        if (probe.track) assert(probe.allocations == taps);
        ++probe.copies;
        std::memcpy(dst, src, n);
    }
    void wait_and_throw() {
        if (!probe.copies && probe.wait_oom) throw std::bad_alloc();
        if (probe.copies == 3 && probe.device_oom) throw std::bad_alloc();
        if (probe.copies == 5 && probe.async_error) throw AsyncError{};
    }
    void wait() { ++probe.drains; }
};
}
namespace b70::ink_state {
// @queue_helpers
struct StateKernel {};
// @value_kernels
}
namespace ink2_tp { constexpr int max_ranks = 4; }
namespace ink_df2 { constexpr int WIN = 8, FCAT = 2; }
struct Device { sycl::queue q; };
struct Inkling2Rank {
    static constexpr int applications = 1, kv_width = 2, kv_heads = 2, head_width = 1, conv_stride = 16;
    static constexpr size_t conv_all = applications * conv_stride;
    static constexpr int window = positions, head_rows = 4, nkv = 1;
    Device& dc;
    int rank, kvh0, head_first, block_parity = 0;
    bool split_layer[1]{true};
    float logits_buf[4]{}, ring[16]{}, *tap_ring = ring, *taps = ring;
    struct {
        float conv[1][conv_stride]{};
        uint16_t loop_messages[64]{};
    } bs;
    struct {
        uint16_t keys[positions]{}, values[positions]{}, *key = keys, *value = values;
        int mask = std::numeric_limits<int>::max(), stride = positions;
    } history[1];
    Inkling2Rank(Device& d, int r) : dc(d), rank(r), kvh0(r), head_first(r * head_rows) {}
    static int physical_of(int il) { return il; }
    bool paged_history(int) const { return false; }
    void copy_kv_rows(const uint16_t*, uint16_t*, size_t, size_t, size_t, size_t) { std::abort(); }
    void ensure_vmm_kv_rank(int) {}
    int mailbox_seq = 0, mailbox_timeout = 0;
    struct Profile { std::vector<int> pending; } decode_prof, prefill_prof, verify_prof;
    void release_vmm_kv() {
        history[0].key[positions - 1] = 0;
        history[0].value[positions - 1] = 0;
    }
    void reset_blocks() { std::fill_n(bs.conv[0], conv_all, 0.f); }
    size_t state_scratch_halfs() const { return 64; }
    // @wait_submitted
    // @conv
    // @kv
};

struct Graph {
    static constexpr int vocab = 8, capacity = positions, batch = 8;
    static constexpr size_t conv_all = Inkling2Rank::conv_stride;
    uint64_t model_id = 1, arith_id = 2;
    std::array<Device, 2> devs;
    std::array<std::unique_ptr<Inkling2Rank>, 2> ranks{
        std::make_unique<Inkling2Rank>(devs[0], 0), std::make_unique<Inkling2Rank>(devs[1], 1)};
    int position = 0, last_row = -1, valid_logits_rows = 0, committed_next = -1, checked_rows = 0;
    int tap_lo = 0, tap_hi = 0, draft_cold_until = 0;
    int32_t checked_ids[1]{};
    bool usable = true, selection = false, keep_tap_ring_ = false;
    void set_keep_tap_ring(bool v) noexcept { keep_tap_ring_ = v; }
    bool keeps_tap_ring() const noexcept { return keep_tap_ring_; }
    Ids seen;
    std::vector<ink_state::PictureSlot> fed_pictures;
    struct Draft {
        void reset() {}
        void inject(const float*, int, int) {}
    } draft, *df2 = &draft;
    int current_pos() const { return position; }
    bool logits_selection_active() const { return selection; }
    std::optional<uint64_t> picture_digest(int32_t) const { return 42; }
    bool picture_projector_matches(int32_t) const { return true; }
    struct Peers { void clear_inboxes() {} } peers;
    struct Collective { void resync() {} } coll;
    struct Profile { Ids pending; } draft_prof, accept_prof;
    struct SpecState {} spec;
    int future_tokens = 0;
    void resync_exchange() {}
    void finish_request_stats(FILE*) {}
    // @queues
    // @wait
    // @logits
    // @geometry
    // @state
    // @reset
};
using Inkling2Graph = Graph;
// @prefill_guard

struct Subject {
    Graph g, *graph = &g;
    Subject() { g.fed_pictures.reserve(1); }
    Subject* impl = this;
    std::string cache_load_path, cache_save_path;
    size_t max_ctx = positions;
    int cur_pos = 0;
    bool snapshots = true, mismatch = false;
    ink_state::Snapshot<Graph> snap;
    ink_state::State held;
    struct {
        size_t restored = 0, evaluated = 0;
        double restore_ms = 0, keep_ms = 0;
    } last_prefill;
    static Graph* ink(Graph* p) { return p; }
    int32_t feed(const Ids& ids, size_t from) {
        assert(g.keeps_tap_ring());
        assert(!from && ids.size() == positions);
        g.position = g.tap_hi = int(ids.size());
        g.fed_pictures = {{2, 42}};
        for (auto& rk : g.ranks) {
            rk->history[0].key[positions - 1] = 11 + rk->rank;
            rk->history[0].value[positions - 1] = 21 + rk->rank;
            rk->bs.conv[0][0] = 31.f + rk->rank;
        }
        for (int p = positions - ink_df2::WIN + 1; p < positions; ++p)
            g.r0().tap_ring[(p % ink_df2::WIN) * ink_df2::FCAT] = float(p);
        g.ranks[1]->logits_buf[3] = mismatch ? -1.f : 2.f;
        g.last_row = 0;
        g.valid_logits_rows = 1;
        g.committed_next = 7;
        return g.committed_next;
    }
    // @prefill
};

template<class Error, class F> void must_throw(F f) {
    try { f(); } catch (const Error&) { return; }
    std::abort();
}

int main() {
    ::setenv("INK_SNAP", "1", 1);
    ::setenv("INK_SNAP_MIN", "16", 1);
    ::setenv("INK_SNAP_MAX_MB", "1", 1);
    Ids ids(positions, 3);
    ids[2] = ink_state::picture_id0;
    for (int site = tokens; site <= taps; ++site) {
        Subject s;
        // An unrelated old prefix must never turn into a partially published replacement.
        s.snap.st.h.n = 1;
        s.snap.st.tokens = {1};
        probe = {.fail_at = site, .track = true};
        assert(s.prefill(ids) == 7 && s.cur_pos == positions && s.g.committed_next == 7);
        assert(!s.g.keeps_tap_ring());
        assert(probe.allocations == site && !probe.copies);
        assert(s.snap.skipped == 1 && !s.snap.accepted && !s.snap.st.held() && s.snap.st.tokens.empty());

        probe = {};
        s.g.reset();
        probe.track = true;
        assert(s.prefill(ids) == 7 && s.last_prefill.evaluated == ids.size());
        assert(!s.g.keeps_tap_ring());
        assert(probe.allocations == taps && probe.copies > 5 && s.snap.accepted == 1 && s.snap.skipped == 1);
        probe.track = false;
        assert(s.snap.st.tokens == ids && s.snap.st.pictures == s.g.fed_pictures);
        assert(s.snap.st.bytes() == s.g.capture_bytes());
        for (int j = 0; j < ink_df2::WIN - 1; ++j)
            assert(s.snap.st.taps[j * ink_df2::FCAT] == float(positions - ink_df2::WIN + 1 + j));
        s.g.reset();
        assert(s.g.position == 0 && s.g.committed_next == -1 && s.g.fed_pictures.empty());
        assert(s.prefill(ids) == 7 && s.last_prefill.restored == ids.size() && !s.last_prefill.evaluated);
        assert(!s.g.keeps_tap_ring());
        for (auto& rk : s.g.ranks) {
            assert(rk->history[0].key[positions - 1] == 11 + rk->rank);
            assert(rk->history[0].value[positions - 1] == 21 + rk->rank);
            assert(rk->bs.conv[0][0] == 31.f + rk->rank);
        }

        Subject file;
        file.cache_save_path = "strict.cache";
        probe = {.fail_at = site, .track = true};
        must_throw<std::bad_alloc>([&] { file.prefill(ids); });
        assert(!file.g.keeps_tap_ring());
        assert(probe.allocations == site && !probe.copies && !file.snap.st.held());
        assert(!file.snap.accepted && !file.snap.skipped && !file.cache_save_path.empty());
        probe = {};
    }
    std::puts("PASS 8/8 host failures (tokens, pictures, logits, conv, local, kv, part, taps), recovery and strict save");

    for (int fault = 0; fault < 4; ++fault) {
        Subject s;
        probe = {.wait_oom = fault == 0, .device_oom = fault == 1, .async_error = fault == 2};
        s.mismatch = fault == 3;
        const auto run = [&] { s.prefill(ids); };
        if (fault < 2) must_throw<std::bad_alloc>(run);
        if (fault == 2) must_throw<AsyncError>(run);
        if (fault == 3) must_throw<std::logic_error>(run);
        assert(!s.g.keeps_tap_ring());
        assert(!s.snap.st.held() && !s.snap.skipped && !s.snap.accepted);
        assert(fault == 0 ? !probe.copies : probe.copies > 0 && probe.drains >= 2);
    }
    std::puts("PASS strict wait, post-submit bad_alloc, async KV error and argmax mismatch");

    probe = {};
    Subject s;
    {
        const PrefillTapRingGuard ring(&s.g);
        s.feed(ids, 0);
    }
    const auto take = [&] { s.snap.try_take(s.g, ids); };
    s.g.checked_rows = 1;
    must_throw<std::logic_error>(take);
    assert(!s.g.keeps_tap_ring());
    s.g.checked_rows = 0;
    s.g.selection = true;
    must_throw<std::logic_error>(take);
    assert(!s.g.keeps_tap_ring());
    s.g.selection = false;
    s.g.usable = false;
    must_throw<std::logic_error>(take);
    assert(!s.g.keeps_tap_ring());
    s.g.usable = true;
    s.g.last_row = -1;
    must_throw<std::logic_error>(take);
    assert(!s.g.keeps_tap_ring());
    s.g.last_row = 0;
    s.g.committed_next = -1;
    must_throw<std::logic_error>(take);
    assert(!s.g.keeps_tap_ring());
    s.g.committed_next = 7;
    --s.g.position;
    must_throw<std::invalid_argument>(take);
    assert(!s.g.keeps_tap_ring());
    ++s.g.position;
    ids[2] = 3;
    must_throw<std::invalid_argument>(take);
    assert(!s.g.keeps_tap_ring());
    assert(!probe.copies && !s.snap.skipped && !s.snap.accepted);
    std::puts("PASS 7/7 pre-capture validation errors propagated");
}
