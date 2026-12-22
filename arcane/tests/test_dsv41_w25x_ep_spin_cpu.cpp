// Host-only EP6 dispatch gate. Compile with -std=c++20 -O2 -pthread and either
// -fsanitize=address,undefined or -fsanitize=thread to count heap allocations.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../include/runtime/dsv41_ep.hpp"

#include <pthread.h>
#include <time.h>

namespace {
using namespace b70::dsv41_ep;
using namespace std::chrono_literals;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line " + std::to_string(__LINE__) + " " #x); } while (0)
std::atomic<unsigned long> allocations{0};
}

// ASan and TSan both intercept malloc/new. Counting all threads also catches
// allocations on a peer that a dispatcher-only allocation counter would miss.
extern "C" __attribute__((no_sanitize("address", "thread", "undefined")))
void __sanitizer_malloc_hook(const volatile void*, size_t) {
    allocations.fetch_add(1, std::memory_order_relaxed);
}

namespace {
constexpr Ep6DispatchPeers peers{{1, 2, 3, 4, 5}, 5, true};

struct CountWaves : EpRankWorkerPool {
    int calls = 0;
    template<class F, class G>
    void run(const int* ranks, int count, F& fn, G&& owner) {
        ++calls;
        EpRankWorkerPool::run(ranks, count, fn, owner);
    }
};

struct alignas(64) Rank {
    int prepared = 0;
    int completed = 0;
    std::thread::id worker;
    clockid_t clock{};
};

uint64_t cpu_ns(clockid_t id) {
    timespec t{};
    CHECK(clock_gettime(id, &t) == 0);
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

void hot_waves(CountWaves& pool) {
    std::array<Rank, kEpRanks> ranks{};
    auto identify = [&](int r) {
        ranks[r].worker = std::this_thread::get_id();
        CHECK(pthread_getcpuclockid(pthread_self(), &ranks[r].clock) == 0);
    };
    pool.run(peers.ranks.data(), peers.count, identify, [&] { identify(0); });
    for (int r = 0; r < kEpRanks; ++r)
        for (int j = 0; j < r; ++j) CHECK(ranks[r].worker != ranks[j].worker);

    int exported = 0;
    auto dispatch = [&](int i) {
        const bool prepack = i % 4 != 0;
        auto prepare = [&](int r) {
            CHECK(ranks[r].worker == std::this_thread::get_id());
            CHECK(ranks[r].completed == i - 1);
            if (!prepack) CHECK(exported == i);
            ranks[r].prepared = i;
        };
        auto experts = [&](int r) {
            CHECK(ranks[r].worker == std::this_thread::get_id());
            CHECK(exported == i && ranks[r].prepared == i);
            if (prepack)
                for (int j = 1; j < kEpRanks; ++j) CHECK(ranks[j].prepared == i);
            ranks[r].completed = i;
        };
        const int before = pool.calls;
        detail::ep6_parallel_dispatch(pool, peers, prepack, false, prepare,
                                      [&] { exported = i; }, experts, [&] { prepare(0); experts(0); });
        CHECK(pool.calls == before + 1);
        for (const auto& r : ranks) CHECK(r.completed == i);
    };
    constexpr int warmup = 128, waves = 10000;
    for (int i = 1; i <= warmup; ++i) dispatch(i);
    const auto control = allocations.load();
    auto* p = ::operator new(128);
    ::operator delete(p);
    const auto baseline = allocations.load();
    for (int i = 1; i <= waves; ++i) dispatch(i + warmup);
    const auto count = allocations.load() - baseline;
    if (baseline == control) {
        std::puts("SKIPPED malloc hook unavailable in this build");
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        CHECK(false);
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
        CHECK(false);
#endif
#endif
    } else {
        std::printf("hot_waves=%d threads=6 requests_per_layer=1 allocations=%lu\n", waves, count);
        CHECK(count == 0);
    }

    const auto end = std::chrono::steady_clock::now() + 3s;
    while (pool.parked_count() != 5 && std::chrono::steady_clock::now() < end)
        std::this_thread::sleep_for(1ms);
    CHECK(pool.parked_count() == 5);
    std::this_thread::sleep_for(10ms);
    auto worker_time = [&] {
        uint64_t ns = 0;
        for (int i = 1; i < kEpRanks; ++i) ns += cpu_ns(ranks[i].clock);
        return ns;
    };
    const auto start = worker_time();
    std::this_thread::sleep_for(250ms);
    const auto elapsed = worker_time() - start;
    CHECK(pool.parked_count() == 5);
    std::printf("parked=5 idle_cpu_ns=%llu idle_cpu=%.1f%%\n",
                static_cast<unsigned long long>(elapsed), double(elapsed) / 2500000);
    CHECK(elapsed < 125000);  // less than 0.05% of one CPU
    dispatch(warmup + waves + 1);
}

void aborts(CountWaves& pool) {
    struct Failure { int rank; };
    for (int phase = 0; phase < 4; ++phase) {
        for (int who = 0; who < kEpRanks; ++who) {
            std::atomic<int> prepared{0}, completed{0};
            int caught = -1;
            try {
                auto prepare = [&](int r) {
                    ++prepared;
                    if (phase == 0 && (r == who || r == 5)) throw Failure{r};
                };
                auto execute = [&](int r) {
                    ++completed;
                    if (phase == 1 && (r == who || r == 5)) throw Failure{r};
                };
                detail::ep6_parallel_dispatch(pool, peers, true, false, prepare, [&] {
                    if (phase == 0 && who == 0) throw Failure{0};
                    if (phase == 2) std::this_thread::sleep_for(1ms);
                }, execute, [&] { execute(0); });
            } catch (const Failure& e) {
                caught = e.rank;
            }
            CHECK(caught == (phase < 2 ? who : -1));
            CHECK(prepared == 5 && completed == (phase == 0 ? 0 : 6));
        }
    }
}
} // namespace

int main() try {
    CountWaves pool;
    CHECK(unsetenv("B70_DSV41_EP6_SPIN_ITERS") == 0);
    pool.start(5);
    hot_waves(pool);
    aborts(pool);
    pool.stop();
    pool.stop();
    struct SpinCase { const char* value; unsigned expected_polls; };
    for (const auto& test : std::array<SpinCase, 10>{{
        {"0", 1u}, {"1", 2u}, {"8192", 8193u},
        {"999999", 1000000u}, {"1000000", 1000001u},
        {"1000001", 1000001u}, {"4294967295", 1000001u},
        {"-1", 8193u}, {"4294967296", 8193u}, {"1x", 8193u}
    }}) {
        CHECK(setenv("B70_DSV41_EP6_SPIN_ITERS", test.value, 1) == 0);
        pool.start(5);
        unsigned polls = 0;
        CHECK(!pool.spin([&] { ++polls; return false; }));
        CHECK(polls == test.expected_polls);
        aborts(pool);
    }
    // Restarting without an override restores the default rather than the last budget.
    CHECK(unsetenv("B70_DSV41_EP6_SPIN_ITERS") == 0);
    pool.start(5);
    unsigned default_polls = 0;
    CHECK(!pool.spin([&] { ++default_polls; return false; }));
    CHECK(default_polls == 8193u);
    pool.stop();
    // Immediate destruction races the initial spin-to-park transition.
    for (int i = 0; i < 32; ++i) {
        EpRankWorkerPool temporary;
        temporary.start(5);
    }
    std::puts("W25X_EP_SPIN_CPU_PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W25X_EP_SPIN_CPU_FAIL %s\n", e.what());
    return 1;
}
