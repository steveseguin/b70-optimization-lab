// Wave-29H host checks: barrier-free EP6 prefill dispatch (B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH) and the pinned
// double-buffered upload stage (B70_DSV41_EP_PINNED_META).
// g++ -std=c++20 -O2 -pthread -ffp-contract=off -DB70_SHARED_HOST_ONLY=1 -Iarcane/include arcane/tests/test_w29h_ep_cpu.cpp
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace b70::dsv41_ep;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #x); } while (0)

template <class Ready>
bool eventually(Ready ready) {   // bounded, so a regression fails instead of hanging
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
    }
    return true;
}

Ep6DispatchPeers peers_of(int owner, int count) {
    Ep6DispatchPeers p;
    p.count = count;
    for (int i = 0; i < count; ++i) p.ranks[size_t(i)] = (owner + 1 + i) % kEpRanks;
    return p;
}

// The slowest peer finishes prepare only after every other peer has run its experts: impossible with the all-peer barrier.
// The export finishes only after those peers prepared, so their metadata overlaps it.
void overlap(EpRankWorkerPool& pool, int owner, int count) {
    const auto peers = peers_of(owner, count);
    const int slow = peers.ranks[size_t(count - 1)];
    std::atomic<int> prepared{0}, ran{0};
    std::atomic<bool> exported{false};
    std::array<std::atomic<int>, kEpRanks> visits{};
    bool owner_ran = false, slow_saw_all = false, export_saw_all = false, early = false;
    std::atomic<bool> peer_early{false};
    const double start = detail::ep6_parallel_dispatch(
        pool, peers, true, true,
        [&](int r) {
            if (r == slow) slow_saw_all = eventually([&] { return ran.load() == count - 1; });
            ++prepared;
        },
        [&] {
            export_saw_all = eventually([&] { return prepared.load() >= count - 1; });
            early = ran.load() != 0;
            exported = true;
        },
        [&](int r) {
            if (!exported) peer_early = true;
            ++visits[size_t(r)];
            ++ran;
        },
        [&] { owner_ran = exported.load(); }, true);
    CHECK(start > 0 && owner_ran && slow_saw_all && export_saw_all && !early && !peer_early && ran == count);
    for (int i = 0; i < count; ++i) CHECK(visits[size_t(peers.ranks[size_t(i)])] == 1);
}

struct Failure { int rank; };

// errors: 1 export, 2 first peer's prepare, 4 last peer's prepare, 8 owner work, 16 first peer's work.
void failures(EpRankWorkerPool& pool, int owner) {
    const auto peers = peers_of(owner, kEpRanks - 1);
    const int first = peers.ranks[0], last = peers.ranks[4];
    for (int errors = 0; errors < 32; ++errors) {
        std::atomic<int> prepared{0}, ran{0};
        std::atomic<bool> bad{false};
        bool owner_ran = false;
        int caught = -1;
        try {
            detail::ep6_parallel_dispatch(
                pool, peers, true, false,
                [&](int r) {
                    ++prepared;
                    if (((errors & 2) && r == first) || ((errors & 4) && r == last)) throw Failure{r};
                },
                [&] {
                    if (errors & 1) throw Failure{owner};
                },
                [&](int r) {
                    if ((errors & 1) || ((errors & 2) && r == first) || ((errors & 4) && r == last)) bad = true;
                    ++ran;
                    if ((errors & 16) && r == first) throw Failure{r};
                },
                [&] {
                    owner_ran = true;
                    if (errors & 8) throw Failure{owner};
                }, true);
        } catch (const Failure& e) {
            caught = e.rank;
        }
        CHECK(!bad && prepared == kEpRanks - 1 && owner_ran == !(errors & 1));
        CHECK(ran == ((errors & 1) ? 0 : kEpRanks - 1 - bool(errors & 2) - bool(errors & 4)));
        CHECK(caught == ((errors & 9) ? owner : (errors & 18) ? first : (errors & 4) ? last : -1));
    }
    // Barrier mode (the =0 fallback with EP6_PARALLEL_DISPATCH=1) still starts nothing after one failed prepare.
    std::atomic<int> ran{0};
    bool threw = false;
    try {
        detail::ep6_parallel_dispatch(pool, peers, true, false, [&](int r) { if (r == last) throw Failure{r}; }, [] {},
                                      [&](int) { ++ran; }, [&] { ++ran; });
    } catch (const Failure&) { threw = true; }
    CHECK(threw && ran == 0);
}

// A copy that has not run yet: it reads its source only when waited for, as a device copy may.
struct LazyCopy {
    std::shared_ptr<std::function<void()>> op;
    int* waits = nullptr;
    void wait_and_throw() {
        if (waits) ++*waits;
        if (op && *op) std::exchange(*op, {})();
    }
};
int g_live = 0;
struct CountedFree {
    int tag = 0;
    void operator()(uint8_t* p) const noexcept { --g_live; std::free(p); }
};
uint8_t* counted_alloc(size_t n) { ++g_live; return static_cast<uint8_t*>(std::malloc(n)); }

void pinned_stage() {
    using Stage = detail::PinnedDoubleStage<LazyCopy, CountedFree>;
    {
        Stage off;
        CHECK(!off.ready() && off.bytes() == 0);
        CHECK(!off.allocate(64, CountedFree{}, [](size_t) -> uint8_t* { return nullptr; }) && !off.ready());
        int calls = 0;   // the second buffer fails: the first one is freed, the caller stays on its pageable path
        CHECK(!off.allocate(64, CountedFree{}, [&](size_t n) { return calls++ ? nullptr : counted_alloc(n); }));
        CHECK(calls == 2 && !off.ready() && g_live == 0);
        CHECK(!off.allocate(0, CountedFree{}, counted_alloc) && g_live == 0);
    }
    {
        Stage s;
        CHECK(s.allocate(64, CountedFree{1}, counted_alloc) && s.ready() && s.bytes() == 64 && g_live == 2);
        constexpr int kLayers = 9;
        std::vector<std::array<uint8_t, 64>> dst(kLayers);
        std::array<uint8_t*, 2> slot{};
        int waits = 0;
        for (int i = 0; i < kLayers; ++i) {
            CHECK(s.next_slot() == (i & 1));
            uint8_t* p = s.acquire();
            CHECK(waits == std::max(0, i - 1));    // only the copy that used this buffer, two uploads ago
            if (i < 2) slot[size_t(i)] = p;
            CHECK(p == slot[size_t(i & 1)] && slot[0] != slot[1]);
            CHECK(s.acquire() == p && waits == std::max(0, i - 1));   // an inline plan acquires without a commit
            std::memset(p, i + 1, 64);
            auto* d = dst[size_t(i)].data();
            s.commit({std::make_shared<std::function<void()>>([d, p] { std::memcpy(d, p, 64); }), &waits});
        }
        s.acquire();
        CHECK(waits == kLayers - 1);
        for (int i = 0; i < kLayers - 1; ++i)
            for (uint8_t v : dst[size_t(i)]) CHECK(v == i + 1);
    }
    CHECK(g_live == 0);
}

void modes() {
    using detail::ep6_dispatch_mode;
    for (int M : {1, 32, 127, 128, 512}) {
        for (bool p : {false, true}) {
            CHECK(ep6_dispatch_mode(false, M, p, true) == 0);
            CHECK(ep6_dispatch_mode(true, M, p, false) == int(p));                       // exact "0": Wave-29G
            CHECK(ep6_dispatch_mode(true, M, p, true) == (M >= 128 ? 2 : int(p)));
            for (int thr : {1, 17, 32, 128, 512}) {
                CHECK(ep6_dispatch_mode(false, M, p, true, thr) == 0);
                CHECK(ep6_dispatch_mode(true, M, p, false, thr) == int(p));
                CHECK(ep6_dispatch_mode(true, M, p, true, thr) == (M >= thr ? 2 : int(p)));
            }
        }
    }
    for (const char* name : {"B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH", "B70_DSV41_EP_EARLY_SHEXP",
                             "B70_DSV41_EP_PINNED_META", "B70_DSV41_EP_SKIP_OWNER_WAIT"}) {
        unsetenv(name);
        CHECK(env_flag_on_default_true(name));
        setenv(name, "0", 1);
        CHECK(!env_flag_on_default_true(name));
        setenv(name, "1", 1);
        CHECK(env_flag_on_default_true(name));
        unsetenv(name);
    }
    {
        const char* kMin = "B70_DSV41_EP_PREFILL_PARALLEL_DISPATCH_MIN_M";
        unsetenv(kMin);
        CHECK(detail::env_int_clamped(kMin, 128, 1, 512) == 128);
        setenv(kMin, "32", 1);
        CHECK(detail::env_int_clamped(kMin, 128, 1, 512) == 32);
        setenv(kMin, "0", 1);
        CHECK(detail::env_int_clamped(kMin, 128, 1, 512) == 1);
        setenv(kMin, "9999", 1);
        CHECK(detail::env_int_clamped(kMin, 128, 1, 512) == 512);
        setenv(kMin, "abc", 1);
        CHECK(detail::env_int_clamped(kMin, 128, 1, 512) == 128);
        setenv(kMin, "999999999999999", 1);
        CHECK(detail::env_int_clamped(kMin, 128, 1, std::numeric_limits<int>::max()) == 128);
        setenv(kMin, "128", 1);
        CHECK(detail::env_int_clamped(kMin, 128, 1, std::numeric_limits<int>::max()) == 128);
        unsetenv(kMin);
    }
}
}  // namespace

int main() try {
    modes();
    pinned_stage();
    for (const char* spin : {"0", "20000"}) {   // parked and spinning waits
        setenv("B70_DSV41_EP6_SPIN_ITERS", spin, 1);
        EpRankWorkerPool pool;
        pool.start(kEpRanks - 1);
        for (int round = 0; round < 40; ++round)
            for (int owner = 0; owner < kEpRanks; ++owner) {
                for (int count = 1; count < kEpRanks; ++count) overlap(pool, owner, count);
                failures(pool, owner);
            }
    }
    // Wave-30B regression: GCC 13 libstdc++ notify_all() lost-wakeup under SPIN_ITERS=0 (PR 113148).
    {
        setenv("B70_DSV41_EP6_SPIN_ITERS", "0", 1);
        EpRankWorkerPool pool;
        pool.start(kEpRanks - 1);
        Ep6DispatchPeers peers{};
        peers.count = kEpRanks - 1;
        for (int i = 0; i < peers.count; ++i) peers.ranks[i] = i + 1;
        std::atomic<int> sum{0};
        for (int iter = 0; iter < 25000; ++iter) {
            detail::ep6_parallel_dispatch(
                pool, peers, true, false,
                [](int) {},
                [] {},
                [&](int) { sum.fetch_add(1, std::memory_order_relaxed); },
                [] {},
                /*barrier_free=*/true);
        }
        CHECK(sum.load() == 25000 * peers.count);
        unsetenv("B70_DSV41_EP6_SPIN_ITERS");
    }
    std::puts("W29H_EP_CPU_PASS overlap failures pinned_stage modes notify_stress");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W29H_EP_CPU_FAIL %s\n", e.what());
    return 1;
}
