// #819: the production same-slot prefix types and keep policy of src/models/inkling2_cache.hpp, without SYCL.
//
// test_inkling2_same_slot_prefix_reuse_819_cpu.cpp is the oracle: a self-contained model of the intended behaviour.
// This file runs the real SameSlotState / SameSlotGuard / SameSlot / keep_prompt_state / same_slot_probe / Snapshot.
// Only the graph is a model (real state geometry and buffer sizes; each position's "KV row" is one 64-bit value that
// depends on every token before it, and the next token depends on all rows), and Engine restates the few lines of
// inkling2_tu.cpp that call the policy. wiring_contracts() checks the production call sites as text.
//
// From the repository root:
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Iarcane/include/runtime
//       arcane/tests/test_inkling2_same_slot_wire_819_cpu.cpp -o /tmp/wire819 && /tmp/wire819

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/inkling2_cache.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>

using namespace b70::ink_state;
using Ids = std::vector<int32_t>;

static int g_checks = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                              \
        }                                                                              \
        ++g_checks;                                                                    \
    } while (0)

namespace {

constexpr uint64_t MiB = 1ull << 20;
constexpr size_t default_cap = 1024 * MiB;

// Inkling-2-Mini (inkling2_graph.hpp / inkling2_dflash2.hpp).
constexpr uint64_t applications = 48, kv_width = 1024, conv_stride = 3 * (2 * 1024 + 2 * 2304), vocab = 200058;
constexpr uint64_t fcat = 4 * 2304, tap_window = 2047, swa_tail = 1040, swa_window = 1024;
constexpr size_t capacity = 131072, min_pitch = 1024;   // 2 MiB pages of 2 KiB rows

Geometry geometry() {
    Geometry g;
    g.model_id = 11;
    g.arith_id = 22;
    g.applications = applications;
    g.kv_width = kv_width;
    g.conv_stride = conv_stride;
    g.vocab = vocab;
    g.fcat = fcat;
    g.tap_window = tap_window;
    for (uint64_t il = 0; il < applications; ++il) g.keep[il] = il % 6 == 5 ? ~uint64_t(0) : swa_window;
    return g;
}
Header header_at(uint64_t n) {   // Inkling2Graph::state_header after n positions
    Header h{};
    std::memcpy(h.magic, file_magic, sizeof(h.magic));
    h.model_id = 11;
    h.arith_id = 22;
    h.n = n;
    h.applications = applications;
    h.kv_width = kv_width;
    h.conv_stride = conv_stride;
    h.vocab = vocab;
    h.next = -1;
    h.fcat = fcat;
    h.tap_count = std::min(n, tap_window);
    for (uint64_t il = 0; il < applications; ++il) h.count[il] = il % 6 == 5 ? n : std::min(n, swa_tail);
    return h;
}
uint64_t full_bytes(uint64_t n) { return state_bytes(header_at(n)); }
uint64_t part_bytes(uint64_t n) {
    Header h = header_at(n);
    omit_full_attention(h);
    return state_bytes(h);
}

uint64_t mix(uint64_t h, uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 29);
}

struct DeviceError : std::runtime_error { using std::runtime_error::runtime_error; };

struct Graph {
    // What same_slot_live() reports besides the planes; the tests set these.
    int tp_world = 1;
    bool usable = true, cancelled = false, selection = false, pictures = false;
    uint64_t model_id = 11, arith_id = 22, draft_id = 33, vision_id = 0;
    // Faults of the next capture or growth.
    bool no_host_memory = false, device_fault = false, growth_fault = false;

    SameSlotPlanes planes;
    SameSlotGuard guard;
    std::vector<uint64_t> rows;   // the full-attention planes: rows[p] for p < position
    size_t position = 0;
    int unchecked = 0;
    uint64_t conv = 0;
    int32_t next = -1;
    int resets = 0;

    Graph() {
        planes.paged = true;
        for (int i = 0; i < same_slot_planes; ++i) planes.va_tags[size_t(i)] = 0x7f0000000000u + uintptr_t(i) * 0x10000000u;
    }
    void release() {   // Inkling2Rank::release_vmm_kv: the addresses stay
        ++planes.vmm_alloc_gen;
        planes.v_pitch = planes.committed = 0;
        rows.clear();
    }
    void grow(size_t end) {   // Inkling2Rank::ensure_vmm_kv_rank
        if (end <= planes.committed) return;
        if (growth_fault) {
            ++planes.vmm_alloc_gen;
            usable = false;
            throw DeviceError("growth");
        }
        size_t pitch = capacity;
        while (pitch / 32 * 16 >= std::max(end, min_pitch)) pitch = pitch / 32 * 16;
        planes.v_pitch = std::max(planes.v_pitch, pitch);
        planes.committed = std::min(planes.v_pitch, (end + 1023) / 1024 * 1024);
    }
    void pick() {
        uint64_t d = conv;
        for (size_t p = 0; p < position; ++p) d = mix(d, rows[p]);
        next = int32_t(d % vocab);
    }
    void forward(const int32_t* t, size_t n) {
        CHECK(usable && !unchecked);
        grow(position + n);
        rows.resize(std::max(rows.size(), position + n));
        for (size_t i = 0; i < n; ++i) rows[position++] = conv = mix(conv, uint64_t(uint32_t(t[i])) + 1);
        if (selection) guard.invalidate();
        pick();
    }
    void check(const Ids& t) { forward(t.data(), t.size()); unchecked = int(t.size()); }
    void accept(int keep) {
        position -= size_t(unchecked - keep);
        guard.rewound(position);
        unchecked = 0;
        conv = position ? rows[position - 1] : 0;
        pick();
    }
    void reset() {
        ++resets;
        release();
        position = 0;
        unchecked = 0;
        conv = 0;
        next = -1;
        pictures = false;
        usable = true;
    }

    // ---- what the production policy calls
    SameSlotLive same_slot_live(int mode) const {
        SameSlotLive l;
        l.planes = planes;
        l.id = {model_id, arith_id, draft_id, vision_id, mode};
        l.ticket = guard.ticket();
        l.position = position;
        l.tp_world = tp_world;
        l.usable = usable;
        l.cancelled = cancelled;
        l.unchecked_rows = unchecked != 0;
        l.selection = selection;
        l.pictures = pictures;
        return l;
    }
    size_t capture_bytes() const { return position ? size_t(full_bytes(position)) : 0; }
    size_t same_slot_capture_bytes() const { return position ? size_t(part_bytes(position)) : 0; }
    bool state_matches(const State& s, const Ids& ids) const { return s.fits(ids); }
    State capture_state(const Ids& ids, CaptureMode mode, bool full_kv = true) {
        CHECK(ids.size() == position && !unchecked);
        CaptureBuffers b;
        b.st.h = header_at(position);
        if (!full_kv) omit_full_attention(b.st.h);
        b.st.h.next = next;
        try {
            b.reserve(ids, {}, 0);   // the real sizes; only what the model uses is ever touched
            if (no_host_memory) throw std::bad_alloc();
        } catch (const std::bad_alloc&) {
            if (mode == CaptureMode::automatic) return {};
            throw;
        }
        if (device_fault) { usable = false; throw DeviceError("copy"); }
        std::memcpy(b.st.conv.data(), &conv, sizeof(conv));
        if (full_kv) std::memcpy(b.st.kv.data() + b.st.kv_offset(5), rows.data(), position * sizeof(uint64_t));
        return std::move(b.st);
    }
    SameSlotState capture_same_slot(const Ids& ids, int mode) {
        const auto live = same_slot_live(mode);
        CHECK(same_slot_state_miss(live) == SameSlotMiss::none);
        SameSlotState s;
        s.mut = capture_state(ids, CaptureMode::automatic, false);
        if (s.mut.held()) s.bind(live, guard.arm(position));
        return s;
    }
    void load(const State& s, const Geometry& want) {
        CHECK(header_error(s.h, want, capacity, false).empty());
        position = size_t(s.h.n);
        std::memcpy(&conv, s.conv.data(), sizeof(conv));
        next = int32_t(s.h.next);
    }
    int32_t restore_state(const State& s) {
        reset();
        grow(size_t(s.h.n));
        rows.resize(size_t(s.h.n));
        std::memcpy(rows.data(), s.kv.data() + s.kv_offset(5), rows.size() * sizeof(uint64_t));
        load(s, geometry());
        return next;
    }
    int32_t restore_same_slot_on_live_kv(const SameSlotState& s, const Ids& ids, int mode) {
        CHECK(s.matches_live_kv(same_slot_live(mode), ids));
        std::fill(rows.begin() + std::ptrdiff_t(s.prefix_len), rows.end(), 0);   // clear_full_kv_rows
        load(s.mut, same_slot_geometry(geometry()));
        return next;
    }
};

// NativeInklingEngine::Impl's members, and the serve loop's R and KP.
struct Engine {
    struct Keeper {
        std::string cache_load_path, cache_save_path;
        State held;
        Snapshot<Graph> snap;
        bool snapshots = true;
        SameSlot same_slot;
    } k;
    Graph g;
    double keep_ms = 0;
    size_t restored = 0;
    bool in_place = false;
    SameSlotMiss why = SameSlotMiss::none;

    Engine() { k.same_slot.on = true; k.same_slot.mode = 2; }
    size_t retained() const {
        return (k.snap.st.held() ? k.snap.st.bytes() : 0) + (k.same_slot.st.held() ? k.same_slot.st.bytes() : 0);
    }
    void invariants() const {
        CHECK(!(k.snap.st.held() && k.same_slot.st.held()));
        CHECK(retained() + (k.held.held() ? k.held.bytes() : 0) <= snap_cap_bytes());
    }
    int32_t prefill(const Ids& ids) {   // NativeInklingEngine::prefill at position 0
        CHECK(g.position == 0);
        drop_same_slot(k);
        restored = 0;
        const bool greedy = !g.selection;
        if (greedy && k.held.held() && g.state_matches(k.held, ids)) restored = k.held.tokens.size();
        if (greedy && k.snapshots && k.snap.fits(g, ids) && k.snap.st.tokens.size() > restored) {
            restored = k.snap.st.tokens.size();
            k.snap.restore(g);
        } else if (restored) {
            g.restore_state(k.held);
        }
        if (restored < ids.size()) {
            g.forward(ids.data() + restored, ids.size() - restored);
            if (greedy && k.snapshots) keep_prompt_state(k, g, ids, nullptr, keep_ms);
        }
        return g.next;
    }
    bool try_keep_prefix(const Ids& ids) {   // NativeInklingEngine::Impl::try_prefill_keep_prefix
        why = same_slot_probe(k, g, ids);
        if (why != SameSlotMiss::none) return false;
        restored = k.same_slot.st.prefix_len;
        g.restore_same_slot_on_live_kv(k.same_slot.st, ids, k.same_slot.mode);
        ++k.same_slot.hits;
        if (restored < ids.size()) {
            g.forward(ids.data() + restored, ids.size() - restored);
            keep_prompt_state(k, g, ids, nullptr, keep_ms);
        }
        return true;
    }
    int32_t kp(const Ids& ids) {
        in_place = try_keep_prefix(ids);
        if (!in_place) { g.reset(); prefill(ids); }
        invariants();
        return g.next;
    }
    void decode(int n) { for (int i = 0; i < n; ++i) { const int32_t t = g.next; g.forward(&t, 1); } }
};

Ids prompt(size_t n, int32_t seed = 7) {
    Ids v(n);
    for (size_t i = 0; i < n; ++i) v[i] = int32_t((i * 31 + size_t(seed)) % 150000);
    return v;
}
Ids plus(Ids v, size_t n, int32_t seed) {
    for (size_t i = 0; i < n; ++i) v.push_back(int32_t((i * 17 + size_t(seed)) % 150000));
    return v;
}
int32_t cold(const Ids& ids) { Graph g; g.forward(ids.data(), ids.size()); return g.next; }

constexpr size_t n32k = 31680, n64k = 63740, n120k = 120184;

void byte_math() {
    for (const auto& [n, full_mib, part_mib] : {std::tuple{n32k, 1229.0, 239.0}, {n64k, 2231.0, 239.1}, {n120k, 3995.1, 239.4}}) {
        CHECK(full_bytes(n) - part_bytes(n) == n * 32 * 1024);   // 8 visits x (K + V) x 1024 x FP16
        CHECK(std::abs(double(full_bytes(n)) / double(MiB) - full_mib) < 1.0);
        CHECK(std::abs(double(part_bytes(n)) / double(MiB) - part_mib) < 0.5);
        CHECK(full_bytes(n) > default_cap && part_bytes(n) < default_cap);
    }
    // The buffers really held add up to the admitted bytes.
    Graph g;
    const Ids ids = prompt(n64k);
    g.forward(ids.data(), ids.size());
    const auto s = g.capture_same_slot(ids, 2);
    CHECK(s.held() && s.bytes() == part_bytes(n64k) && s.bytes() == g.same_slot_capture_bytes());
    CHECK(s.mut.kv.count == 40 * swa_tail * 2 * kv_width);
    // A portable restore (or a cache file) never takes one for a whole state.
    CHECK(!header_error(s.mut.h, geometry(), capacity, false).empty());
    CHECK(header_error(s.mut.h, same_slot_geometry(geometry()), capacity, false).empty());
    CHECK(snap_fits(10, 0, 10) && snap_fits(0, 10, 10) && !snap_fits(1, 10, 10) && !snap_fits(11, 0, 10));
    CHECK(!snap_fits(~uint64_t(0), 1, default_cap) && !snap_fits(1, ~uint64_t(0), default_cap));
    std::puts("PASS byte math: ~239 MiB at 32K / 64K / 120K, under the 1024 MiB default");
}

void validity() {
    Graph g;
    const Ids ids = prompt(2000), longer = plus(ids, 5, 3);
    g.forward(ids.data(), ids.size());
    const auto s = g.capture_same_slot(ids, 2);
    const auto live = g.same_slot_live(2);
    CHECK(s.matches_live_kv(live, ids) && s.matches_live_kv(live, longer));
    const auto expect = [&](SameSlotMiss want, auto&& change) {
        auto l = live;
        change(l);
        CHECK(s.miss(l, longer) == want && !s.matches_live_kv(l, longer));
    };
    expect(SameSlotMiss::alloc_generation, [](auto& l) { ++l.planes.vmm_alloc_gen; });
    expect(SameSlotMiss::pitch, [](auto& l) { l.planes.v_pitch *= 2; });
    expect(SameSlotMiss::pitch, [](auto& l) { l.planes.v_pitch = 0; });
    for (size_t i = 0; i < size_t(same_slot_planes); ++i)
        expect(SameSlotMiss::addresses, [i](auto& l) { l.planes.va_tags[i] += 4096; });
    expect(SameSlotMiss::coverage, [](auto& l) { l.planes.committed = 1999; });
    expect(SameSlotMiss::coverage, [](auto& l) { l.position = 1999; });
    expect(SameSlotMiss::voided, [](auto& l) { l.ticket = 0; });
    expect(SameSlotMiss::voided, [](auto& l) { ++l.ticket; });
    expect(SameSlotMiss::identity, [](auto& l) { ++l.id.model_id; });
    expect(SameSlotMiss::identity, [](auto& l) { ++l.id.arith_id; });
    expect(SameSlotMiss::identity, [](auto& l) { ++l.id.draft_id; });
    expect(SameSlotMiss::identity, [](auto& l) { ++l.id.vision_id; });
    expect(SameSlotMiss::identity, [](auto& l) { ++l.id.mode; });
    expect(SameSlotMiss::multi_rank, [](auto& l) { l.tp_world = 2; });
    expect(SameSlotMiss::pictures, [](auto& l) { l.pictures = true; });
    expect(SameSlotMiss::selection, [](auto& l) { l.selection = true; });
    expect(SameSlotMiss::cancelled, [](auto& l) { l.cancelled = true; });
    expect(SameSlotMiss::unchecked_rows, [](auto& l) { l.unchecked_rows = true; });
    expect(SameSlotMiss::unusable, [](auto& l) { l.usable = false; });
    expect(SameSlotMiss::not_paged, [](auto& l) { l.planes.paged = false; });
    CHECK(SameSlotState{}.miss(live, ids) == SameSlotMiss::not_held);
    Ids t = longer;
    t[1999] ^= 1;
    CHECK(s.miss(live, t) == SameSlotMiss::prefix);
    CHECK(s.miss(live, Ids(ids.begin(), ids.end() - 1)) == SameSlotMiss::prefix);
    t = longer;
    t.back() = picture_id0 + 1;
    CHECK(s.miss(live, t) == SameSlotMiss::pictures);
    // An unset address never matches, even itself.
    auto zero = live;
    zero.planes.va_tags[3] = 0;
    SameSlotState z;
    z.mut.tokens = ids;
    z.mut.h.n = ids.size();
    z.bind(zero, live.ticket);
    CHECK(z.miss(zero, ids) == SameSlotMiss::addresses);
    for (int i = 0; i <= int(SameSlotMiss::prefix); ++i) CHECK(std::strcmp(same_slot_miss_name(SameSlotMiss(i)), "?") != 0);
    std::puts("PASS validity: generation, pitch, 16 addresses, coverage, ticket, identity, live state, tokens");
}

void rolling_turns() {
    Engine e;
    const Ids t1 = prompt(n32k);
    CHECK(e.kp(t1) == cold(t1) && !e.in_place && e.restored == 0);
    CHECK(e.k.same_slot.st.held() && !e.k.snap.st.held() && e.k.same_slot.accepted == 1);
    CHECK(e.retained() == part_bytes(n32k));
    e.decode(40);
    const Ids t2 = plus(t1, 300, 5);   // not what was decoded
    CHECK(e.kp(t2) == cold(t2) && e.in_place && e.restored == n32k && e.g.resets == 1);
    e.decode(40);
    const Ids t3 = plus(t2, 200, 9);
    CHECK(e.kp(t3) == cold(t3) && e.in_place && e.restored == t2.size());
    e.decode(7);
    const size_t taken = e.k.same_slot.accepted;
    CHECK(e.kp(t3) == cold(t3) && e.in_place && e.restored == t3.size() && e.k.same_slot.accepted == taken);
    CHECK(e.g.resets == 1 && e.k.same_slot.hits == 3);
    Ids other = t3;   // the recurrent state cannot go back into the prefix
    other[100] ^= 1;
    CHECK(e.kp(other) == cold(other) && !e.in_place && e.why == SameSlotMiss::prefix && e.restored == 0);
    std::puts("PASS rolling turns: three in-place hits, cold parity, divergence reads everything");
}

void invalidation() {
    const Ids t1 = prompt(n32k), t2 = plus(t1, 50, 5);
    const int32_t want = cold(t2);
    const auto after = [&](SameSlotMiss miss, auto&& change) {
        Engine e;
        e.kp(t1);
        CHECK(e.k.same_slot.st.held());
        change(e);
        CHECK(e.kp(t2) == want && !e.in_place && e.why == miss && e.restored == 0);
    };
    // R: a hard reset. The re-grown planes have the same addresses and pitch; the generation tells them apart.
    after(SameSlotMiss::alloc_generation, [](Engine& e) { e.g.reset(); });
    after(SameSlotMiss::alloc_generation, [&](Engine& e) {
        const auto before = e.g.planes;
        e.g.reset();
        e.g.forward(t1.data(), t1.size());
        CHECK(e.g.planes.va_tags == before.va_tags && e.g.planes.v_pitch == before.v_pitch &&
              e.g.planes.committed == before.committed);
    });
    // 32,768 rows of pitch: decoding past them moves every V row.
    after(SameSlotMiss::pitch, [](Engine& e) {
        CHECK(e.g.planes.v_pitch == 32768);
        e.decode(int(32769 - n32k));
        CHECK(e.g.planes.v_pitch == 65536);
    });
    after(SameSlotMiss::addresses, [](Engine& e) { e.g.planes.va_tags[7] += 1 << 21; });
    after(SameSlotMiss::unusable, [](Engine& e) {
        e.g.growth_fault = true;
        try { e.decode(5000); CHECK(false); } catch (const DeviceError&) {}
        e.g.growth_fault = false;
    });
    after(SameSlotMiss::unchecked_rows, [](Engine& e) { e.g.check({1, 2, 3}); });
    after(SameSlotMiss::cancelled, [](Engine& e) { e.g.cancelled = true; });
    after(SameSlotMiss::voided, [](Engine& e) {   // a sampled step since, then greedy again
        e.g.selection = true;
        e.decode(1);
        e.g.selection = false;
    });
    // Rejected drafts above the prefix keep it; a rewind below it does not come back by reading on.
    {
        Engine e;
        e.kp(t1);
        e.g.check({1, 2, 3, 4});
        e.g.accept(1);
        CHECK(e.kp(t2) == want && e.in_place && e.restored == n32k);
    }
    SameSlotGuard guard;
    const auto ticket = guard.arm(100);
    guard.rewound(100);
    CHECK(ticket && guard.ticket() == ticket);
    guard.rewound(99);
    CHECK(guard.ticket() == 0);
    guard.rewound(500);
    CHECK(guard.ticket() == 0 && guard.arm(100) != ticket);
    // The reset frees the host memory of the dead state before the next prompt is read.
    Engine e;
    e.kp(t1);
    e.g.reset();
    drop_same_slot(e.k);
    CHECK(!e.k.same_slot.st.held() && e.retained() == 0);
    std::puts("PASS invalidation: R, generation, pitch, address, growth fault, unchecked, cancel, sampling, rewind");
}

void admission() {
    const Ids small = prompt(20000), t2 = plus(small, 100, 5), big = plus(small, n32k - 20000, 9);
    CHECK(full_bytes(20000) < default_cap && full_bytes(20000) + part_bytes(20000) > default_cap);
    {   // the portable snapshot whenever it fits: it survives R
        Engine e;
        e.kp(small);
        CHECK(e.k.snap.st.held() && !e.k.same_slot.st.held() && e.retained() == full_bytes(20000));
        e.g.reset();
        CHECK(e.kp(t2) == cold(t2) && !e.in_place && e.restored == 20000);
        // Past the cap the snapshot goes before the same-slot state comes.
        CHECK(e.kp(big) == cold(big) && e.restored == 0);   // t2 is not its prefix
        CHECK(!e.k.snap.st.held() && e.k.same_slot.st.held() && e.retained() == part_bytes(n32k));
        const Ids more = plus(big, 10, 1);
        CHECK(e.kp(more) == cold(more) && e.in_place && e.restored == n32k);
        // A short unrelated prompt goes back to the snapshot.
        const Ids other = prompt(3000, 99);
        CHECK(e.kp(other) == cold(other) && e.k.snap.st.held() && !e.k.same_slot.st.held());
    }
    {   // from a live same-slot state to a snapshot that now fits
        Engine e;
        e.kp(big);
        ::setenv("INK_SNAP_MAX_MB", "4096", 1);
        const Ids more = plus(big, 10, 1);
        e.g.no_host_memory = true;
        CHECK(e.kp(more) == cold(more) && e.in_place && !e.k.snap.st.held());
        CHECK(e.k.same_slot.st.prefix_len == n32k);   // put back
        e.g.no_host_memory = false;
        CHECK(e.kp(more) == cold(more) && e.in_place && e.k.snap.st.held() && !e.k.same_slot.st.held());
        ::unsetenv("INK_SNAP_MAX_MB");
    }
    {   // the held cache file counts, and is used where it covers more
        Graph g;
        const Ids file = prompt(5000);
        g.forward(file.data(), file.size());
        Engine e;
        e.k.held = g.capture_state(file, CaptureMode::strict);
        CHECK(snap_fits(full_bytes(20000), 0, default_cap) && !snap_fits(full_bytes(20000), e.k.held.bytes(), default_cap));
        e.kp(small);
        CHECK(!e.k.snap.st.held() && e.k.same_slot.st.held());
        CHECK(same_slot_probe(e.k, e.g, t2) == SameSlotMiss::none);
        Graph g2;
        g2.forward(t2.data(), t2.size());
        e.k.held = g2.capture_state(t2, CaptureMode::strict);
        CHECK(same_slot_probe(e.k, e.g, plus(t2, 1, 1)) == SameSlotMiss::longer_file);
        CHECK(same_slot_probe(e.k, e.g, plus(small, 1, 1)) == SameSlotMiss::none);   // the file does not match this one
    }
    {   // too little left for either
        ::setenv("INK_SNAP_MAX_MB", "200", 1);
        Engine e;
        e.kp(small);
        CHECK(e.retained() == 0 && e.k.same_slot.skipped == 1 && e.k.snap.skipped == 1);
        ::unsetenv("INK_SNAP_MAX_MB");
    }
    std::puts("PASS admission: snapshot or same-slot, never both, within INK_SNAP_MAX_MB with the held file");
}

void rollback() {
    const Ids small = prompt(20000), big = plus(small, n32k - 20000, 9), more = plus(big, 10, 1);
    for (const bool device : {false, true}) {
        Engine e;   // snapshot kept; the same-slot replacement fails
        e.kp(small);
        const auto fail = [&](bool on) { (device ? e.g.device_fault : e.g.no_host_memory) = on; };
        const auto turn = [&](const Ids& ids) {
            try { CHECK(e.kp(ids) == cold(ids) && !device); } catch (const DeviceError&) { CHECK(device); }
            e.invariants();
        };
        fail(true);
        turn(big);
        CHECK(e.k.snap.st.tokens == small && !e.k.same_slot.st.held() && e.k.same_slot.rolled_back == size_t(!device));
        fail(false);
        CHECK(e.kp(big) == cold(big) && !e.in_place && e.restored == 20000 && e.k.same_slot.st.held());
        fail(true);   // same-slot kept; its own replacement fails
        turn(more);
        CHECK(e.k.same_slot.st.prefix_len == n32k && !e.k.snap.st.held());
        fail(false);
        CHECK(e.kp(more) == cold(more));
        CHECK(e.in_place == !device && e.restored == (device ? 0 : n32k));   // a device error needs the reset
    }
    std::puts("PASS rollback: bad_alloc and a device error keep what was kept");
}

void refusals() {
    const Ids t1 = prompt(n32k), t2 = plus(t1, 5, 5);
    const auto not_taken = [&](auto&& change) {
        Engine e;
        change(e);
        e.prefill(t1);
        CHECK(!e.k.same_slot.st.held() && e.k.same_slot.accepted == 0);
        e.invariants();
    };
    not_taken([](Engine& e) { e.g.tp_world = 2; });
    not_taken([](Engine& e) { e.g.pictures = true; });
    not_taken([](Engine& e) { e.g.selection = true; });
    not_taken([](Engine& e) { e.g.cancelled = true; });
    not_taken([](Engine& e) { e.g.planes.paged = false; });
    not_taken([](Engine& e) { e.k.same_slot.on = false; });
    not_taken([](Engine& e) { e.k.snapshots = false; });
    const auto not_used = [&](SameSlotMiss miss, const Ids& ids, auto&& change) {
        Engine e;
        e.kp(t1);
        CHECK(same_slot_probe(e.k, e.g, t2) == SameSlotMiss::none);
        change(e);
        const auto live = e.g.same_slot_live(2);
        CHECK(!e.try_keep_prefix(ids) && e.why == miss);
        CHECK(e.g.position == live.position && e.g.planes.vmm_alloc_gen == live.planes.vmm_alloc_gen);   // untouched
    };
    not_used(SameSlotMiss::multi_rank, t2, [](Engine& e) { e.g.tp_world = 2; });
    not_used(SameSlotMiss::selection, t2, [](Engine& e) { e.g.selection = true; });
    not_used(SameSlotMiss::cancelled, t2, [](Engine& e) { e.g.cancelled = true; });
    Ids pic = t2;
    pic.back() = picture_id0;
    not_used(SameSlotMiss::pictures, pic, [](Engine&) {});
    not_used(SameSlotMiss::identity, t2, [](Engine& e) { e.k.same_slot.mode = 1; });
    not_used(SameSlotMiss::disabled, t2, [](Engine& e) { e.k.same_slot.on = false; });
    not_used(SameSlotMiss::disabled, t2, [](Engine& e) { e.k.snapshots = false; });
    not_used(SameSlotMiss::disabled, t2, [](Engine& e) { e.k.cache_load_path = "x"; });
    not_used(SameSlotMiss::disabled, t2, [](Engine& e) { e.k.cache_save_path = "x"; });
    ::unsetenv("INK_SAME_SLOT");
    CHECK(!SameSlot{}.on);
    ::setenv("INK_SAME_SLOT", "1", 1);
    CHECK(SameSlot{}.on);
    ::setenv("INK_SAME_SLOT", "0", 1);
    CHECK(!SameSlot{}.on);
    ::unsetenv("INK_SAME_SLOT");
    std::puts("PASS refusals: TP, pictures, sampling, cancel, static KV, INK_SNAP=0, files; INK_SAME_SLOT is opt-in");
}

// The call sites this file cannot run: where the graph bumps and voids, and where KP probes.
void wiring_contracts() {
    const auto source = [](const char* path) {
        std::ifstream f(std::filesystem::path(__FILE__).parent_path().parent_path() / path);
        CHECK(f.good());
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
    const auto body = [](const std::string& s, const std::string& head, const std::string& end) {
        const auto a = s.find(head);
        CHECK(a != std::string::npos && s.find(head, a + 1) == std::string::npos);
        const auto b = s.find(end, a);
        CHECK(b != std::string::npos);
        return s.substr(a, b - a);
    };
    const auto has = [](const std::string& s, const char* what) { return s.find(what) != std::string::npos; };
    const auto graph = source("src/models/inkling2_graph.hpp"), tu = source("src/models/inkling2_tu.cpp");
    const auto cli = source("tools/b70_engine.cpp");
    const auto release = body(graph, "    void release_vmm_kv() {", "\n    }\n");
    CHECK(release.find("++vmm_alloc_gen_;") < release.find("release_slot("));
    const auto ensure = body(graph, "    void ensure_vmm_kv_rank(int end_pos) {", "\n    }\n");
    CHECK(ensure.find("} catch (...) {") < ensure.find("++vmm_alloc_gen_;") && has(ensure, "++vmm_alloc_gen_;"));
    CHECK(has(body(graph, "    void reset() override {", "\n    }\n"), "rk->release_vmm_kv();"));
    CHECK(!has(body(graph, "    void rewind_on_live_kv(int n) {", "\n    }\n"), "release_vmm_kv"));
    CHECK(has(body(graph, "    void accept(int k) {", "\n    }\n"), "same_slot_guard_.rewound(size_t(position));"));
    CHECK(has(graph, "if (rows && logits_selection_active()) [[unlikely]] {\n            same_slot_guard_.invalidate();"));
    CHECK(has(tu, "if (fresh) ink_state::drop_same_slot(*impl);"));
    CHECK(has(tu, "auto it = gguf.meta_i.find(\"inkling2_loop.context_length\");"));
    CHECK(has(tu, "if (it == gguf.meta_i.end() || it->second <= 0) it = gguf.meta_i.find(\"inkling2.context_length\");"));
    CHECK(has(body(graph, "    void rewind_on_live_kv(int n) {", "\n    }\n"), "ink_state::DrainOnThrow drain(all_queues());"));
    // KP only, before the reset it may save, and nowhere else (R resets in its own branch).
    const std::string gate = "if constexpr (requires { eng.try_prefill_keep_prefix(toks, pending_tok); }) {";
    const auto probe = cli.find(gate);
    CHECK(probe != std::string::npos && cli.find("requires { eng.try_prefill_keep_prefix", probe + gate.size()) == std::string::npos);
    const auto pf_call = cli.find("pending_tok = eng.prefill(toks);", probe);
    CHECK(pf_call != std::string::npos);
    const auto kp = cli.substr(probe, pf_call - probe);
    CHECK(has(kp, "if (keep_prefix && !reused && !needs_reset && !capture && (!ckpt || !ckpt->armed()) &&"));
    CHECK(kp.find("eng.try_prefill_keep_prefix(toks, pending_tok)) {") < kp.find("eng.reset();"));
    // The gate above is false, and the whole path inactive, until the engine class has the member.
    if (has(source("src/models/model_factories.hpp"), "bool try_prefill_keep_prefix(")) {
        CHECK(has(tu, "bool NativeInklingEngine::try_prefill_keep_prefix("));
        std::puts("PASS wiring contracts");
    } else {
        std::puts("PASS wiring contracts; SKIPPED reachability: NativeInklingEngine (model_factories.hpp) does not declare "
                  "try_prefill_keep_prefix, so KP never uses a same-slot state in this build");
    }
}

} // namespace

int main() {
    ::unsetenv("INK_SNAP");
    ::unsetenv("INK_SNAP_MAX_MB");
    byte_math();
    validity();
    rolling_turns();
    invalidation();
    admission();
    rollback();
    refusals();
    wiring_contracts();
    std::printf("ALL #819 SAME-SLOT WIRE CHECKS PASSED (%d checks)\n", g_checks);
}
