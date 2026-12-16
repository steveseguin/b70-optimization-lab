// Wave-21L / #453. CPU only. g++ -DB70_SHARED_HOST_ONLY -std=c++20 -Iarcane/include ...
// Without B70_SHARED_HOST_ONLY this is also a standalone SYCL syntax probe.
#include "runtime/dsv41_ep_bcs_pipe.hpp"

#ifdef B70_SHARED_HOST_ONLY
#include "runtime/dsv41_ep_bcs.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_ep;
using namespace b70::dsv41_ep::bcs;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

struct InjectedFailure : std::runtime_error { using std::runtime_error::runtime_error; };

template<class Error = std::exception, class Fn> void rejects(Fn fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("expected an exception");
}

using Bytes = std::array<uint8_t, 256>;
constexpr uint8_t guard = 0xed;
Bytes pattern(int seed) {
    Bytes result{};
    for (size_t i = 0; i < result.size(); ++i)
        result[i] = static_cast<uint8_t>(static_cast<size_t>(seed) * 23u + 37u * i);
    return result;
}

struct Transfer {
    void* dst;
    const void* src;
    size_t bytes;
    void execute() const { std::memcpy(dst, src, bytes); }
};

// Distinct in-order streams. Submission only records a copy. The consumer
// cannot see any payload until its wait retires the matching BCS signal.
struct State {
    struct Event {
        int owner = -1;
        bool armed = false, signaled = false;
    };
    struct Rank {
        Event event[pipe_ranks];
        bool created = false, fenced = false, joined = false;
        int push_slot = -1;
        uint32_t ordinal = 0;
        std::vector<Transfer> dma, local;
    } ranks[pipe_ranks];
    int opens = 0, destroys = 0, fail_create = -1, missing = -1;
    int fail_copy = -1, copies = 0, publishes = 0, drains = 0, syncs = 0, async_checks = 0;
    int fail_relay = -1, relays = 0, joins = 0;
    int first_sync_copies = 0, first_join_copies = 0;
    bool fail_drain = false, fail_sync = false, ordering_error = false;
    const void* pageable = nullptr;
    bool empty() const {
        for (const auto& r : ranks) if (!r.dma.empty() || !r.local.empty()) return false;
        return true;
    }
};
struct MockOps {
    State* st = nullptr;
    void open(State& state) { st = &state; ++st->opens; }
    std::vector<QueueGroupDesc> groups(int r) const {
        std::vector<QueueGroupDesc> g{{0, 7, 12, 16}, {1, 2, 0, 1}, {2, 1, 4, 1}};
        if (r != st->missing) {
            g.push_back({3, 2, 1, 1});
            g.push_back({20, 2, 2, 1});
            g.push_back({static_cast<uint32_t>(r + 5), 2, 2, 1});
        }
        return g;
    }
    void create(int r, uint32_t ordinal) {
        auto& x = st->ranks[r];
        CHECK(!x.created);
        x.created = true;
        for (auto& e : x.event) e.owner = r;
        x.ordinal = ordinal;
        if (r == st->fail_create) throw std::runtime_error("partial pool creation");
    }
    bool device_pointer(int, const void* p) const { return p && p != st->pageable; }
    void reset(int r, int slot = -1) {
        if (slot < 0) slot = r;
        CHECK(slot < pipe_ranks);
        auto& x = st->ranks[r];
        auto& e = x.event[slot];
        CHECK(x.created && !e.armed && !x.joined && x.dma.empty() && x.local.empty());
        if (slot != r) {
            CHECK(x.fenced && x.push_slot == -1 && !st->ranks[slot].event[slot].armed);
            x.push_slot = slot;
        }
        e.armed = true;
        e.signaled = false;
    }
    static void signal(int executor, State::Event& e) {
        CHECK(e.owner == executor && e.armed && !e.signaled);
        e.signaled = true;
    }
    void fence(int r) {
        auto& x = st->ranks[r];
        CHECK(x.created && !x.fenced);
        x.fenced = true;
    }
    void publish(int r) {
        auto& x = st->ranks[r];
        CHECK(x.fenced);
        signal(r, x.event[r]);
        ++st->publishes;
    }
    void copy(int r, void* dst, const void* src, size_t bytes, int wait_owner, int signal_slot) {
        auto& x = st->ranks[r];
        CHECK(x.fenced && bytes && src != st->pageable);
        if (wait_owner >= 0) {
            CHECK(wait_owner < pipe_ranks && wait_owner != r && signal_slot == r);
            const auto& dep = st->ranks[wait_owner].event[wait_owner];
            CHECK(dep.armed && dep.signaled);
        } else {
            const int d = x.push_slot;
            CHECK(d >= 0 && st->ranks[d].event[d].armed && !x.event[d].signaled);
            CHECK(signal_slot == d || (signal_slot == -1 && x.dma.empty()));
        }
        x.dma.push_back({dst, src, bytes});
        if (++st->copies == st->fail_copy) throw InjectedFailure("partially submitted copy");
        if (signal_slot >= 0) signal(r, x.event[signal_slot]);
    }
    void relay(int dst, int wait_owner, int wait_slot) {
        CHECK(wait_owner >= 0 && wait_owner < pipe_ranks && wait_owner != dst && wait_slot == dst);
        auto& src = st->ranks[wait_owner];
        auto& x = st->ranks[dst];
        const auto& dep = src.event[wait_slot];
        CHECK(src.push_slot == wait_slot && dep.armed && dep.signaled);
        CHECK(!src.dma.empty() && x.dma.empty() && !x.joined);
        if (++st->relays == st->fail_relay) throw InjectedFailure("relay failure");
        // The receiver's local completion covers both pre and data on the source list.
        x.dma.swap(src.dma);
        src.push_slot = -1;
        signal(dst, x.event[dst]);
    }
    void join(int r) {
        auto& x = st->ranks[r];
        const auto& e = x.event[r];
        CHECK(e.owner == r && e.armed && e.signaled && !x.joined && !x.dma.empty());
        for (const auto& rank : st->ranks) CHECK(rank.push_slot == -1);
        ++st->joins;
        if (!st->first_join_copies) st->first_join_copies = st->copies;
        x.joined = true;
    }
    void local_copy(int r, void* dst, const void* src, size_t bytes) {
        auto& x = st->ranks[r];
        CHECK(x.joined);
        x.local.push_back({dst, src, bytes});
    }
    void sync(int r) {
        auto& x = st->ranks[r];
        CHECK(x.joined);
        if (!st->syncs++) st->first_sync_copies = st->copies;
        if (st->fail_sync) throw InjectedFailure("queue failure");
        complete(x);
    }
    static void complete(State::Rank& x) noexcept {
        for (auto c : x.dma) c.execute();
        for (auto c : x.local) c.execute();
        x.dma.clear();
        x.local.clear();
    }
    void check_async(int r) {
        CHECK(st->ranks[r].fenced && st->empty());
        ++st->async_checks;
    }
    bool drain() noexcept {
        ++st->drains;
        if (st->fail_drain) return false;
        for (auto& x : st->ranks) complete(x);
        return true;
    }
    void retire() noexcept {
        if (!st->empty()) st->ordering_error = true;
        for (auto& x : st->ranks) {
            for (auto& e : x.event) e.armed = false;
            x.push_slot = -1;
            x.fenced = x.joined = false;
        }
    }
    void close() noexcept {
        if (!st->empty()) st->ordering_error = true;
        for (auto& x : st->ranks) {
            if (x.created) ++st->destroys;
            x.created = false;
        }
    }
};

using TestPipe = Pipe<MockOps>;

void configuration() {
    const char* master = "B70_DSV41_EP_BCS";
    const char* mirror = "B70_DSV41_EP_BCS_MIRROR";
    const char* pull = "B70_DSV41_EP_BCS_PULL";
    const char* handoff = "B70_DSV41_EP_BCS_HANDOFF";
    for (auto key : {master, mirror, pull, handoff}) CHECK(unsetenv(key) == 0);
    CHECK(!PipeConfig::from_env().enabled());
    CHECK(setenv(mirror, "1", 1) == 0);
    for (auto bad : {"0", "", "-1", "1x", " 1", "true"}) {
        CHECK(setenv(master, bad, 1) == 0);
        CHECK(!PipeConfig::from_env().enabled());
    }
    CHECK(setenv(master, "1", 1) == 0);
    CHECK(unsetenv(mirror) == 0);
    auto c = PipeConfig::from_env();
    CHECK(c.handoff && c.mirror && c.pull);
    CHECK(setenv(handoff, "0", 1) == 0 && setenv(pull, "x", 1) == 0);
    c = PipeConfig::from_env();
    CHECK(!c.handoff && !c.pull && c.mirror);
    CHECK(setenv(mirror, "0", 1) == 0);
    CHECK(!PipeConfig::from_env().enabled());
    for (auto key : {master, mirror, pull, handoff}) CHECK(unsetenv(key) == 0);
    Dsv41EpBcsPipe stub;
    CHECK(!stub.init(true, false, 30) && !stub.ready() && stub.release());
}

void admission() {
    State st;
    TestPipe pipe;
    CHECK(!pipe.init(false, false, 30, st));
    CHECK(!pipe.init(true, true, 30, st));
    CHECK(!pipe.init(true, false, 0, st));
    CHECK(!pipe.init(true, false, 29, st));
    CHECK(st.opens == 0 && !pipe.ready());
    st.missing = 4;
    CHECK(!pipe.init(true, false, 30, st) && !pipe.ready() && st.destroys == 4);
    st.missing = -1;
    for (int fail = 0; fail < pipe_ranks; ++fail) {
        st.fail_create = fail;
        const int before = st.destroys;
        CHECK(!pipe.init(true, false, 30, st) && !pipe.ready());
        CHECK(pipe.release() && pipe.release() && st.destroys == before + fail + 1);
    }
    st.fail_create = -1;
    CHECK(pipe.init(true, false, 30, st) && pipe.ready());
    for (int r = 0; r < pipe_ranks; ++r) CHECK(st.ranks[r].ordinal == static_cast<uint32_t>(r + 5));
    const int before = st.destroys;
    CHECK(pipe.release() && pipe.release() && !pipe.ready());
    CHECK(st.destroys == before + pipe_ranks && !st.ordering_error);
}

void pushes() {
    State st;
    TestPipe pipe;
    CHECK(pipe.init(true, false, 30, st));
    Bytes first{}, second{}, dst{}, mirror{}, pre_out{};
    const auto input = pattern(17), pre = pattern(91);
    const Receiver a{4, first.data(), first.data(), dst.data() + 3};
    const Receiver b{5, second.data(), second.data(), mirror.data() + 3};
    for (bool with_pre : {false, true, false, true}) {
        first.fill(guard);
        dst.fill(guard);
        pre_out.fill(guard);
        const int before = st.copies;
        const int relays = st.relays;
        CHECK(pipe.push(2, {input.data(), 129, 7}, a, {}, {pre.data(), with_pre ? 16u : 0u, 184},
                        with_pre ? pre_out.data() : nullptr));
        CHECK(st.copies - before == (with_pre ? 2 : 1));
        CHECK(st.relays == relays + 1 && st.joins == st.relays);
        CHECK(std::memcmp(input.data(), dst.data() + 3, 129) == 0 && dst[2] == guard && dst[132] == guard);
        CHECK(first[6] == guard && first[136] == guard && first[183] == guard && first[200] == guard);
        CHECK(with_pre ? std::memcmp(pre.data(), pre_out.data(), 16) == 0 : pre_out[0] == guard);
        CHECK(pre_out[16] == guard);
    }
    st.pageable = pre.data();
    CHECK(!pipe.push(2, {pre.data(), 16, 0}, a));
    CHECK(!pipe.push(2, {input.data(), 16, 0}, a, {}, {pre.data(), 8, 20}, pre_out.data()));
    st.pageable = nullptr;
    // A candidate-only update and chunked refill with a nonzero source/destination offset.
    st.syncs = st.first_join_copies = 0;
    const int before = st.copies;
    CHECK(pipe.push(3, {pre.data(), 20, 24}, a, b));
    CHECK(st.first_join_copies == before + 2 && st.first_sync_copies == before + 2 && st.syncs == 2);
    CHECK(!std::memcmp(dst.data() + 3, pre.data(), 20) && !std::memcmp(mirror.data() + 3, pre.data(), 20));
    dst.fill(guard);
    mirror.fill(guard);
    for (size_t pos = 0; pos < 201; pos += 64) {
        auto l = a, r = b;
        l.output = dst.data() + 3 + pos;
        r.output = mirror.data() + 3 + pos;
        const size_t n = std::min<size_t>(64, 201 - pos);
        CHECK(pipe.push(3, {input.data() + 5 + pos, n, (pos / 64 % 2) * 80}, l, r));
    }
    CHECK(dst == mirror && dst[2] == guard && dst[204] == guard);
    CHECK(std::memcmp(dst.data() + 3, input.data() + 5, 201) == 0);
    CHECK(st.relays == 14 && st.joins == st.relays && st.async_checks == 9 && !st.ordering_error);
}

void pulls() {
    State st;
    TestPipe pipe;
    CHECK(pipe.init(true, false, 30, st));
    MockOps queues{&st};
    Bytes recv[pipe_ranks]{};
    for (int owner = 0; owner < pipe_ranks; ++owner) {
        const auto x = pattern(owner);
        rejects([&] { pipe.pull(owner, -1, recv[0].data(), x.data(), 41); });
        rejects([&] { pipe.pull(owner, owner, recv[0].data(), x.data(), 41); });
        rejects([&] { pipe.join_pull(32); });
        for (int r = 0; r < pipe_ranks; ++r) {
            recv[r].fill(guard);
            if (r == owner) continue;
            const size_t off = static_cast<size_t>(r + 1) * 12;
            pipe.pull(owner, r, recv[r].data() + off, x.data() + off, 41);
            CHECK(!st.ranks[r].joined && recv[r][off] == guard);
        }
        CHECK(st.publishes == owner + 1 && st.copies == (owner + 1) * 5);
        rejects([&] { pipe.finish_pulls(); });
        rejects([&] { pipe.join_pull(owner); });
        const int peer = (owner + 1) % pipe_ranks;
        rejects([&] { pipe.pull(owner, peer, recv[peer].data(), x.data(), 12); });
        for (int r = pipe_ranks - 1; r >= 0; --r) {
            if (r == owner) continue;
            const size_t off = static_cast<size_t>(r + 1) * 12;
            pipe.join_pull(r);
            rejects([&] { pipe.join_pull(r); });
            queues.sync(r); // what the in-order expert sees
            CHECK(!std::memcmp(recv[r].data() + off, x.data() + off, 41));
            CHECK(recv[r][off - 1] == guard && recv[r][off + 41] == guard);
        }
        pipe.finish_pulls();
    }
    CHECK(st.relays == 0 && st.joins == st.copies && !st.ordering_error && st.empty());
}

// Exercise the actual row widths, including signed zero, infinities, NaN
// payloads and subnormals. The byte transport must never interpret a value.
template<class Word>
void wire_rows(const std::array<Word, 8>& bits) {
    State st;
    TestPipe pipe;
    CHECK(pipe.init(true, false, 30, st));
    MockOps queues{&st};
    constexpr int m = 5;
    constexpr size_t row = kEmbd * sizeof(Word);
    std::vector<Word> x(m * kEmbd);
    for (size_t i = 0; i < x.size(); ++i) x[i] = bits[(i + i / kEmbd) % bits.size()];
    const auto* src = reinterpret_cast<const uint8_t*>(x.data());
    const std::vector<EpRankHit> hits{{1, 0, 7, 1.f}, {3, 1, 3, 1.f}};
    for (bool trim : {false, true}) {
        const auto span = ep6_activation_span(hits, m, trim);
        const auto draft = ep6_dspark_activation_span(hits, m, trim);
        CHECK(span.first == draft.first && span.count == draft.count);
        const size_t offset = static_cast<size_t>(span.first) * row;
        const size_t bytes = static_cast<size_t>(span.count) * row;
        std::vector<uint8_t> expected(m * row, guard), actual(expected);
        std::memcpy(expected.data() + offset, src + offset, bytes);
        pipe.pull(3, 1, actual.data() + offset, src + offset, bytes);
        pipe.join_pull(1);
        queues.sync(1);
        pipe.finish_pulls();
        CHECK(actual == expected && !st.ordering_error);
    }
}

void failures() {
    State st;
    const auto input = pattern(42);
    Bytes first{}, second{}, dst{}, dst2{};
    const Receiver a{4, first.data(), first.data(), dst.data()}, b{5, second.data(), second.data(), dst2.data()};
    {
        TestPipe pipe;
        CHECK(pipe.init(true, false, 30, st));
        st.fail_copy = 2;
        const auto push_both = [&] { return pipe.push(3, {input.data(), 48, 12}, a, b); };
        rejects<InjectedFailure>(push_both);
        CHECK(st.empty() && st.drains == 1 && st.relays == 1 && st.joins == 0);
        // The second source signal was submitted, but its receiver barrier failed.
        first.fill(guard);
        second.fill(guard);
        dst.fill(guard);
        dst2.fill(guard);
        st.fail_relay = st.relays + 2;
        rejects<InjectedFailure>(push_both);
        CHECK(st.empty() && st.drains == 2 && st.relays == st.fail_relay && st.joins == 0);
        CHECK(!std::memcmp(first.data() + 12, input.data(), 48) && first == second);
        CHECK(dst[0] == guard && dst2[0] == guard);
        st.fail_sync = true;
        rejects<InjectedFailure>(push_both);
        CHECK(st.empty() && st.drains == 3 && st.joins == 2);
        CHECK(!std::memcmp(dst.data(), input.data(), 48) && dst == dst2);
        st.fail_sync = false;
        CHECK(push_both() && st.joins == 4 && st.async_checks == 1);
        st.fail_copy = st.copies + 1;
        rejects<InjectedFailure>([&] { pipe.pull(1, 4, dst.data(), input.data(), 48); });
        CHECK(pipe.drain() && st.empty());
        pipe.pull(1, 4, dst.data(), input.data(), 48);
        pipe.pull(1, 5, dst2.data(), input.data(), 48);
        pipe.join_pull(4); // callback throws before rank 5 is submitted to SYCL
        CHECK(pipe.drain() && st.empty());
        pipe.pull(0, 2, dst.data(), input.data(), 48);
        st.fail_drain = true;
        CHECK(!pipe.release() && !pipe.ready() && st.destroys == 0);
        rejects([&] { pipe.check_idle(); });
        st.fail_drain = false;
        CHECK(pipe.release() && pipe.release() && st.destroys == 6);
        CHECK(pipe.init(true, false, 30, st));
        pipe.pull(0, 1, dst.data(), input.data(), 48); // destructor drains partial batch
    }
    CHECK(st.empty() && !st.ordering_error && st.destroys == 12);
}
} // namespace

int main() try {
    configuration();
    admission();
    pushes();
    pulls();
    wire_rows<uint16_t>({0, 0x8000, 0x7c00, 0xfc00, 0x7e01, 0x7d02, 1, 0x3c00});
    wire_rows<uint32_t>({0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00001, 0x7f800002, 1, 0x3f800000});
    failures();
    std::puts("PASS EP BCS CPU configuration admission handoff mirrors refill pulls FP16/FP32 spans failures");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
#else
static_assert(b70::dsv41_ep::bcs::pipe_ranks == 6);
static_assert(noexcept(std::declval<b70::dsv41_ep::Dsv41EpBcsPipe&>().release()));
#endif
