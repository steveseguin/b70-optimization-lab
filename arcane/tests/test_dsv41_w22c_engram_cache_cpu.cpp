// Wave-22C. Run test_dsv41_w22c_engram_cache_cpu.py (Linux, wrapped pread).
#include "../src/models/deepseek41_engram.hpp"

#include <cstdio>
#include <future>
#include <numeric>
#include <random>
#include <set>
#include <unistd.h>

// Count the actual system calls independently of reader diagnostics.
static std::atomic<uint64_t> preads{0};
static std::atomic<int> gated_fd{-1};
static std::atomic<size_t> blocked{0};
static void before_pread(int fd) {
    preads.fetch_add(1, std::memory_order_relaxed);
    if (gated_fd == fd) {
        ++blocked;
        gated_fd.wait(fd);
        --blocked;
    }
}
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void* buf, size_t n, off_t off) {
    before_pread(fd);
    return __real_pread(fd, buf, n, off);
}
#ifdef __GLIBC__
// Fortified builds can route reads into the fixed-size fast buffer here.
extern "C" ssize_t __real___pread_chk(int, void*, size_t, off_t, size_t);
extern "C" ssize_t __wrap___pread_chk(int fd, void* buf, size_t n, off_t off, size_t cap) {
    before_pread(fd);
    return __real___pread_chk(fd, buf, n, off, cap);
}
#endif

namespace {
namespace eg = b70::dsv41_engram;
using Reader = eg::DeepSeek41EngramReader;
using Rows = std::vector<int32_t>;
constexpr int32_t last = int32_t(eg::kRows - 1);
constexpr size_t mib = 1u << 20;
constexpr auto env = "B70_DSV41_ENGRAM_CACHE_MIB";
std::atomic<size_t> compared{0};

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::abort(); \
} } while (0)

template<class E, class F> void rejects(F f) {
    try { f(); } catch (const E&) { return; }
    CHECK(false);
}

// Full logical table extent with nonzero data for the working set and both endpoints.
struct Fixture {
    static constexpr size_t base = 4160;
    int fd;
    eg::EngramTable table{};
    explicit Fixture(uint32_t type) {
        auto name = (std::filesystem::temp_directory_path() / "rows-XXXXXX").string();
        fd = ::mkstemp(name.data());
        CHECK(fd >= 0);
        const size_t rb = eg::engram_row_bytes(type);
        CHECK(::ftruncate(fd, off_t(base + eg::kRows * rb)) == 0);
        table = {std::make_shared<const b70::MappedFile>(name, true), base, type, rb};
        CHECK(::unlink(name.c_str()) == 0);
        std::mt19937 rng(2203 + type);
        std::vector<uint8_t> bytes(8192 * rb);
        for (auto& b : bytes) b = uint8_t(rng());
        CHECK(::pwrite(fd, bytes.data(), bytes.size(), base) == ssize_t(bytes.size()));
        CHECK(::pwrite(fd, bytes.data() + 73, rb, off_t(base + last * rb)) == ssize_t(rb));
    }
    ~Fixture() { ::close(fd); }
};

Reader reader(const eg::EngramTable& table, int fast, const char* budget, int workers = 4) {
    CHECK((budget ? ::setenv(env, budget, 1) : ::unsetenv(env)) == 0);
    return Reader(table, fast, workers);
}

std::vector<float> consume(Reader& rd, int module, const Rows& rows, uint64_t ticket = 0) {
    std::vector<float> out(rows.size() * eg::kWidth);
    rd.consume_or_read(ticket, module, rows.data(), rows.size() / eg::kCols, out.data());
    return out;
}

void exact(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    compared += a.size() / eg::kWidth;
}

// Compare the same gather with the cache disabled. A hit must eliminate a
// pread, and repeated positions within one batch count only once per key.
void compare(Reader& cached, Reader& plain, int module, const Rows& rows, bool prefetch,
             size_t expected_misses = SIZE_MAX) {
    const size_t unique = std::set<int32_t>(rows.begin(), rows.end()).size();
    const auto start = preads.load();
    const auto ref = consume(plain, module, rows);
    CHECK(preads == start + unique);
    const auto before = cached.cache_stats();
    uint64_t ticket = 0;
    if (prefetch) {
        ticket = cached.start_prefetch(module, rows.data(), rows.size() / eg::kCols);
        CHECK(ticket);
        if (cached.fast_mode()) {
            const auto hits = cached.prefetch_hits();
            CHECK(ticket == cached.start_prefetch(module, rows.data(), rows.size() / eg::kCols));
            CHECK(cached.prefetch_hits() == hits + 1);
        }
    }
    exact(ref, consume(cached, module, rows, ticket));
    const auto after = cached.cache_stats();
    const auto misses = after.misses - before.misses;
    CHECK(expected_misses == SIZE_MAX || misses == expected_misses);
    CHECK(after.hits - before.hits + misses == unique);
    CHECK(preads == start + unique + misses);
    CHECK(before.bytes_used == after.bytes_used);
    const auto counts = cached.read_counts(module);
    CHECK(std::accumulate(counts.begin(), counts.end(), size_t{}) == unique);
}

Rows bigrams(std::mt19937& rng, size_t n) {
    // Zipf-distributed tokens, 24 disjoint column offsets per bigram.
    std::array<double, 16> weights{};
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = 1.0 / (i + 1);
    std::discrete_distribution<int> token(weights.begin(), weights.end());
    Rows rows;
    int prev = 2;
    for (size_t i = 0; i < n; ++i) {
        const int next = token(rng);
        for (size_t col = 0; col < eg::kCols; ++col)
            rows.push_back(int32_t(256 * col + 16 * prev + next));
        prev = next;
    }
    return rows;
}

void formats(uint32_t type) {
    Fixture f(type);
    for (int fast : {0, 1}) {
        auto plain = reader(f.table, fast, "0");
        auto cached = reader(f.table, fast, "32");
        const size_t bytes = cached.cache_stats().bytes_used;
        CHECK(bytes > 16 * mib && bytes <= 32 * mib);
        Rows zeros(eg::kCols, 0);
        compare(cached, plain, 0, zeros, false, 1);
        compare(cached, plain, 0, zeros, true, 0);
        compare(cached, plain, 1, zeros, true, 1);
        zeros[3] = last;
        compare(cached, plain, 1, zeros, false, 1);
        compare(cached, plain, 1, zeros, false, 0);
        std::mt19937 rng(41);
        const auto prompt = bigrams(rng, 192);
        for (int turn = 0; turn < 4; ++turn) {
            cached.invalidate_pending();
            for (int module : {0, 1}) {
                compare(cached, plain, module, prompt, true, turn ? 0 : SIZE_MAX);
                for (int i = 0; i < 8; ++i)
                    compare(cached, plain, module, bigrams(rng, 1), i % 2);
                compare(cached, plain, module, bigrams(rng, 64), false);
            }
        }
        const auto off = plain.cache_stats();
        CHECK(!off.bytes_used && !off.capacity_rows && !off.hits && !off.misses && !off.evictions);
        CHECK(cached.cache_stats().evictions == 0);
    }
    std::printf("PASS type %u (%zu bytes) legacy + fast, 0-ULP, multi-turn Zipf bigrams\n", type, f.table.row_bytes);
}

void eviction() {
    Fixture f(eg::kTypeMxfp8);
    auto plain = reader(f.table, 1, "0");
    auto cached = reader(f.table, 1, "1");
    const auto stats = cached.cache_stats();
    CHECK(stats.bytes_used > mib / 2 && stats.bytes_used <= mib && stats.capacity_rows >= 2048);
    const int32_t stride = int32_t(stats.capacity_rows / 4);
    // Keys differing by the number of sets collide. Four fit, the fifth evicts row zero.
    auto probe = [&](int i, size_t misses) {
        compare(cached, plain, 0, Rows(eg::kCols, i * stride), i % 2, misses);
    };
    for (int i = 0; i < 4; ++i) probe(i, 1);
    for (int i = 0; i < 4; ++i) probe(i, 0);
    CHECK(!cached.cache_stats().evictions);
    probe(4, 1);
    CHECK(cached.cache_stats().evictions == 1);
    for (int i = 1; i <= 4; ++i) probe(i, 0);
    probe(0, 1);
    CHECK(cached.cache_stats().evictions == 2);
    Rows sweep(eg::kCols * 320);
    std::iota(sweep.begin(), sweep.end(), 0);
    for (int i = 0; i < 3; ++i) {
        compare(cached, plain, 0, sweep, i % 2);
        std::reverse(sweep.begin(), sweep.end());
    }
    CHECK(cached.cache_stats().evictions > stats.capacity_rows);
    CHECK(cached.cache_stats().bytes_used == stats.bytes_used);
    std::puts("PASS 1 MiB four-way collisions and replacement under pressure");
}

void bounds_and_budgets() {
    Fixture f(eg::kTypeMxfp8);
    const auto standard = reader(f.table, 1, nullptr).cache_stats();
    CHECK(standard.bytes_used > 32 * mib && standard.bytes_used <= 64 * mib);
    CHECK(reader(f.table, 1, "64").cache_stats().bytes_used == standard.bytes_used);
    const auto capped = reader(f.table, 1, "99999999999999999999999999999").cache_stats();
    CHECK(capped.bytes_used > 256 * mib && capped.bytes_used <= 512 * mib);
    for (auto value : {"-1", "0", "1x"})
        CHECK(!reader(f.table, 1, value).cache_stats().bytes_used);

    for (const size_t rb : {size_t(0), size_t(1), size_t(263), size_t(513), SIZE_MAX}) {
        auto bad = f.table;
        bad.row_bytes = rb;
        rejects<std::invalid_argument>([&] { Reader rd(bad); });
    }
    auto bad = f.table;
    bad.tensor_type = 123;
    rejects<std::invalid_argument>([&] { Reader rd(bad); });
    bad = f.table;
    ++bad.table_base_off;
    rejects<std::invalid_argument>([&] { Reader rd(bad); });
    bad.table_base_off = UINT64_MAX;
    rejects<std::invalid_argument>([&] { Reader rd(bad); });

    for (int fast : {0, 1}) {
        auto plain = reader(f.table, fast, "0");
        auto cached = reader(f.table, fast, "1");
        Rows rows(eg::kCols, 0);
        for (int id : {-1, last + 1, INT32_MAX, INT32_MIN}) {
            rows.back() = id;
            rejects<std::out_of_range>([&] { cached.start_prefetch(0, rows.data(), 1); });
            rejects<std::out_of_range>([&] { consume(cached, 1, rows); });
        }
        rows.back() = 0;
        rejects<std::invalid_argument>([&] { consume(cached, -1, rows); });
        rejects<std::invalid_argument>([&] { consume(cached, 2, rows); });
        rejects<std::invalid_argument>([&] { cached.start_prefetch(0, nullptr, 1); });
        rejects<std::invalid_argument>([&] { cached.start_prefetch(0, rows.data(), 0); });
        rejects<std::invalid_argument>([&] { cached.start_prefetch(0, rows.data(), SIZE_MAX); });
        rejects<std::invalid_argument>([&] { cached.consume_or_read(0, 0, rows.data(), 1, nullptr); });
        CHECK(!cached.cache_stats().hits && !cached.cache_stats().misses);

        compare(cached, plain, 0, rows, true, 1);
        auto stale = cached.start_prefetch(0, rows.data(), 1);
        cached.invalidate_pending();
        rows[0] = last;
        exact(consume(plain, 0, rows), consume(cached, 0, rows, stale));
        compare(cached, plain, 0, rows, false, 0);
        const auto size = f.table.file->size;
        CHECK(::ftruncate(f.fd, off_t(size - 7)) == 0);
        rows.assign(eg::kCols, last);
        for (auto* rd : {&plain, &cached}) {
            for (int i = 0; i < 2; ++i)
                rejects<std::runtime_error>([&] { consume(*rd, 0, rows); });
        }
        CHECK(::ftruncate(f.fd, off_t(size)) == 0);
        compare(cached, plain, 0, rows, false, 1);
        compare(cached, plain, 0, rows, true, 0);
    }
    std::puts("PASS budgets, malformed tables, invalid rows, stale tickets, short reads and recovery");
}

void concurrent() {
    Fixture f(eg::kTypeMxfp8);
    for (int fast : {0, 1}) {
        auto plain = reader(f.table, fast, "0");
        auto cached = reader(f.table, fast, "1");
        std::mt19937 rng(42);
        std::array<Rows, 16> batches;
        std::array<std::vector<float>, 16> refs;
        for (size_t i = 0; i < batches.size(); ++i) {
            batches[i] = bigrams(rng, 16);
            refs[i] = consume(plain, 0, batches[i]);
        }
        const auto start = preads.load();
        std::vector<std::thread> threads;
        // Two callers per module race prefetch tickets. Every consume must
        // gather the caller's rows even if another thread replaced its ticket.
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                for (int i = 0; i < 64; ++i) {
                    const size_t j = (i + 5 * t) % batches.size();
                    const auto& rows = batches[j];
                    const int m = t % 2;
                    const auto ticket = i % 3 ? cached.start_prefetch(m, rows.data(), 16) : 0;
                    exact(refs[j], consume(cached, m, rows, ticket));
                    CHECK(cached.cache_stats().bytes_used <= mib);
                }
            });
        }
        for (auto& t : threads) t.join();
        const auto stats = cached.cache_stats();
        CHECK(stats.hits && stats.misses && stats.evictions);
        CHECK(stats.misses == preads - start);
    }
    std::puts("PASS four concurrent callers, both modules and worker modes");
}

template<class F> void wait_until(F ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// Drain without consuming the pending ticket. Logical slice counts include cache hits and carries.
void drain_anchor(Reader& rd, int module) {
    wait_until([&] {
        try {
            const auto reads = rd.read_counts(module);
            CHECK(std::accumulate(reads.begin(), reads.end(), size_t{}) == eg::kCols);
            return true;
        } catch (const std::logic_error&) {
            return false;
        }
    });
}

void check_anchor_io(Reader& rd, size_t width, bool cached, uint64_t warm, const char* phase) {
    const size_t extra = preads.load() - warm;
    CHECK(extra == eg::kCols * (width - 1));
    const auto stats = rd.cache_stats();
    CHECK(stats.hits == 0);
    CHECK(stats.misses == (cached ? eg::kCols * width : 0));
    std::printf("PASS %s anchor width=%zu cache_mib=%d extra_preads=%zu hits=%zu misses=%zu\n",
                phase, width, cached ? 32 : 0, extra, size_t(stats.hits), size_t(stats.misses));
}

void completed_anchor() {
    Fixture f(eg::kTypeMxfp8);
    constexpr int module = 0;
    auto plain = reader(f.table, 1, "0");
    for (bool cached : {false, true}) {
        for (size_t width : {1, 2, 4, 6, 8}) {
            auto rd = reader(f.table, 1, cached ? "32" : "0");
            Rows full(width * eg::kCols);
            std::iota(full.begin(), full.end(), 1);
            const auto ref = consume(plain, module, full);
            const auto before = preads.load();
            const auto anchor = rd.start_prefetch(module, full.data(), 1);
            CHECK(anchor);
            drain_anchor(rd, module);
            CHECK(preads == before + eg::kCols);
            const auto warm = preads.load();
            const auto launches = rd.launches(), hits = rd.prefetch_hits();
            const auto full_ticket = rd.start_prefetch(module, full.data(), width);
            CHECK(full_ticket);
            CHECK((full_ticket == anchor) == (width == 1));
            CHECK(rd.launches() == launches + (width != 1));
            CHECK(rd.prefetch_hits() == hits + (width == 1));
            exact(ref, consume(rd, module, full, full_ticket));
            check_anchor_io(rd, width, cached, warm, "completed");
        }
    }
}

void inflight_anchor_superset(size_t width, bool cached, bool rollback = false) {
    Fixture f(eg::kTypeMxfp8);
    constexpr int module = 1;
    auto plain = reader(f.table, 1, "0");
    Rows full(width * eg::kCols);
    std::iota(full.rbegin(), full.rend(), 1);  // the prefix moves to the end of the sorted batch
    const auto ref = consume(plain, module, full);
    auto rd = reader(f.table, 1, cached ? "32" : "0", eg::kCols);  // hold all 24 reads concurrently
    const auto before = preads.load();
    gated_fd = f.table.file->fd;
    const auto anchor = rd.start_prefetch(module, full.data(), 1);
    CHECK(anchor);
    wait_until([] { return blocked == eg::kCols; });
    const auto warm = preads.load();
    CHECK(warm == before + eg::kCols);
    auto verify = std::async(std::launch::async, [&] { return rd.start_prefetch(module, full.data(), width); });
    // Synchronize on the actual decision to drain, independent of thread scheduling.
    wait_until([&] { return rd.prefix_waits() == 1; });
    CHECK(rd.launches() == 1 && preads == warm && blocked == eg::kCols);
    if (rollback) {
        rd.invalidate_pending();
        CHECK(verify.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        CHECK(verify.get() == 0 && rd.launches() == 1);
    }
    gated_fd = -1;
    gated_fd.notify_all();
    const auto ticket = rollback ? rd.start_prefetch(module, full.data(), width) : verify.get();
    CHECK(ticket && ticket != anchor && rd.launches() == 2 && !rd.prefetch_hits());
    exact(ref, consume(rd, module, full, ticket));
    CHECK(!blocked);
    if (rollback) {
        CHECK(!cached && preads == warm + full.size());
        std::printf("PASS rollback during prefix wait, fresh preads=%zu\n", full.size());
    } else {
        check_anchor_io(rd, width, cached, warm, "inflight");
    }
}

void carry_boundaries() {
    Fixture f(eg::kTypeMxfp8);
    auto plain = reader(f.table, 1, "0");
    auto rd = reader(f.table, 1, "0");
    Rows full(6 * eg::kCols);
    std::iota(full.begin(), full.end(), 1);
    const auto ref = consume(plain, 0, full);
    CHECK(rd.start_prefetch(0, full.data(), 1));
    drain_anchor(rd, 0);
    rd.invalidate_pending();
    auto before = preads.load();
    const auto fresh = rd.start_prefetch(0, full.data(), 6);
    CHECK(fresh);
    exact(ref, consume(rd, 0, full, fresh));
    CHECK(preads == before + full.size());

    Rows permuted(2 * eg::kCols);
    for (size_t i = 0; i < permuted.size(); ++i) permuted[i] = full[eg::kCols - 1 - i % eg::kCols];
    const auto want = consume(plain, 0, permuted);
    const auto anchor = rd.start_prefetch(0, full.data(), 1);
    drain_anchor(rd, 0);
    before = preads.load();
    const auto launches = rd.launches();
    const auto ticket = rd.start_prefetch(0, permuted.data(), 2);
    CHECK(ticket && ticket != anchor && rd.launches() == launches + 1 && !rd.prefetch_hits());
    drain_anchor(rd, 0);
    // Wake the pool on the other module. No worker may pick the fully carried epoch.
    exact(ref, consume(rd, 1, full));
    exact(want, consume(rd, 0, permuted, ticket));
    CHECK(preads == before + full.size());
    std::puts("PASS completed rollback, permutations, duplicate rows and cross-module wakeup");

    // A changed table must invalidate both representations, even without an explicit rollback.
    full.front() = last;
    const auto size = off_t(f.table.file->size);
    for (auto budget : {"0", "32"}) {
        auto changing = reader(f.table, 1, budget);
        CHECK(changing.start_prefetch(0, full.data(), 1));
        drain_anchor(changing, 0);
        CHECK(::ftruncate(f.fd, size - 1) == 0);
        const auto wide = changing.start_prefetch(0, full.data(), 6);
        CHECK(wide);
        rejects<std::runtime_error>([&] { consume(changing, 0, full, wide); });
        CHECK(::ftruncate(f.fd, size) == 0);
        exact(consume(plain, 0, full), consume(changing, 0, full));
    }
    std::puts("PASS truncated anchor detected with cache off and on, recovery exact");
}

void real_mxfp8() {
    const auto* first = std::getenv("W22C_SHARD1");
    const auto* ple = std::getenv("W22C_ENGRAM_TABLE");
    if (!first || !ple) {
        std::puts("SKIPPED real MXFP8 rows (set W22C_SHARD1 and W22C_ENGRAM_TABLE)");
        return;
    }
    auto model = eg::EngramModel::open(first, ple);
    CHECK(model.table.tensor_type == eg::kTypeMxfp8);
    eg::EngramHistoryState history(std::move(model.metadata));
    auto plain = reader(model.table, 1, "0");
    auto cached = reader(model.table, 1, "32");
    const Rows tokens{2, 12, 45, 78, 45, 78, 45, 78, 2, 12, 45, 78, 45, 78, 45, 78};
    Rows hashed;
    history.push_batch(tokens.data(), nullptr, tokens.size(), hashed);
    for (int m : {0, 1}) {
        Rows rows;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto begin = hashed.begin() + (i * eg::kModules + m) * eg::kCols;
            rows.insert(rows.end(), begin, begin + eg::kCols);
        }
        compare(cached, plain, m, rows, true);
        compare(cached, plain, m, rows, false, 0);
    }
    std::printf("PASS real 1214 MXFP8, %zu unique hits on replay, zero replay preads\n",
                size_t(cached.cache_stats().hits));
}
} // namespace

int main() {
    for (auto type : {eg::kTypeMxfp8, eg::kTypeIq4Nl, eg::kTypeQ5K, eg::kTypeBf16,
                      eg::kTypeQ2K, eg::kTypeQ3K, eg::kTypeQ4K})
        formats(type);
    eviction();
    bounds_and_budgets();
    concurrent();
    completed_anchor();
    for (bool cached : {false, true})
        for (size_t width : {2, 6}) inflight_anchor_superset(width, cached);
    inflight_anchor_superset(6, false, true);
    carry_boundaries();
    real_mxfp8();
    std::printf("ALL PASS: %zu FP32 rows memcmp == 0\n", compared.load());
}
