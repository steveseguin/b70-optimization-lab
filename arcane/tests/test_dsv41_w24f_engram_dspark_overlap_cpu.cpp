// Linux host only. g++ -O2 -std=c++20 -Wall -Wextra -pthread -ffp-contract=off
// -no-pie -fsanitize=address,undefined (or thread) -Wl,--wrap=pread,--wrap=__pread_chk
// Optional real table: use W22C_SHARD1 and W22C_ENGRAM_TABLE as in the cache test.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY
#endif
#include "../src/models/deepseek41_engram.hpp"
#include <future>
#include <unistd.h>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); std::abort(); \
} } while (0)

// Hold actual worker reads until the simulated drafter has made progress.
static std::atomic<int> gate{-1};
static std::atomic<unsigned> blocked{}, calls{};
static void before_read(int fd) {
    ++calls;
    if (gate == fd) {
        ++blocked;
        gate.wait(fd);
        --blocked;
    }
}
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void* buf, size_t n, off_t off) {
    before_read(fd);
    return __real_pread(fd, buf, n, off);
}
#ifdef __GLIBC__
extern "C" ssize_t __real___pread_chk(int, void*, size_t, off_t, size_t);
extern "C" ssize_t __wrap___pread_chk(int fd, void* buf, size_t n, off_t off, size_t cap) {
    before_read(fd);
    return __real___pread_chk(fd, buf, n, off, cap);
}
#endif

namespace {
namespace eg = b70::dsv41_engram;
using Reader = eg::DeepSeek41EngramReader;
using Rows = std::vector<int32_t>;
using namespace std::chrono_literals;
constexpr auto flag = "B70_DSV41_ENGRAM_DRAFT_PREFETCH";
constexpr auto old_flag = "B70_DSV41_ENGRAM_DRAFT_OVERLAP";
constexpr auto budget = "B70_DSV41_ENGRAM_CACHE_MB";
constexpr size_t keys = eg::kModules * eg::kCols;
size_t compared = 0;

eg::EngramMetadata metadata() {
    eg::EngramMetadata m;
    m.layers = {1, 14};
    m.pad_token_id = 2;
    for (uint32_t i = 0; i < eg::kRaw; ++i) m.token_map.push_back(i % eg::kCompressed);
    std::swap(m.token_map[3], m.token_map[7]);
    m.mult = {17, 31, 53, 71, 97, 101, 113, 127};
    uint64_t next = eg::kVocab + 1, offset = 0;
    auto prime = [](uint64_t n) {
        for (uint64_t d = 3; d * d <= n; d += 2)
            if (n % d == 0) return false;
        return true;
    };
    for (size_t i = 0; i < keys; ++i) {
        while (!prime(next)) next += 2;
        m.primes[i] = next;
        m.offsets[i] = offset;
        offset += next;
        next += 2;
    }
    return m;
}

struct Fixture {
    int fd;
    eg::EngramTable table;
    explicit Fixture(uint32_t type) {
        auto path = (std::filesystem::temp_directory_path() / "w24f-XXXXXX").string();
        fd = ::mkstemp(path.data());
        CHECK(fd >= 0);
        const auto rb = eg::engram_row_bytes(type);
        CHECK(!::ftruncate(fd, off_t(4096 + eg::kRows * rb)));
        table = {std::make_shared<const b70::MappedFile>(path, true), 4096, type, rb};
        CHECK(!::unlink(path.c_str()));
    }
    ~Fixture() { ::close(fd); }
    void populate(const Rows& rows) {
        std::vector<uint8_t> raw(table.row_bytes);
        for (int32_t row : rows) {
            for (size_t i = 0; i < raw.size(); ++i) raw[i] = uint8_t((row + i * 13) % 119 + 1);
            CHECK(::pwrite(fd, raw.data(), raw.size(), table.table_base_off + row * raw.size()) == ssize_t(raw.size()));
        }
    }
};

// Follow the graph's [M,2,24] -> two [M,24] gathers. Reference has neither cache nor speculation.
void verify(Reader& rd, Reader& ref, const Rows& all) {
    const size_t n = all.size() / keys;
    for (int e : {0, 1}) {
        Rows rows(n * eg::kCols);
        for (size_t i = 0; i < n; ++i)
            std::copy_n(all.data() + i * keys + e * eg::kCols, eg::kCols, rows.data() + i * eg::kCols);
        std::vector<float> got(rows.size() * eg::kWidth), want(got.size());
        const auto ticket = rd.start_prefetch(e, rows.data(), n);
        CHECK(ticket);
        rd.consume_or_read(ticket, e, rows.data(), n, got.data());
        ref.consume_or_read(0, e, rows.data(), n, want.data());
        CHECK(!std::memcmp(got.data(), want.data(), got.size() * sizeof(float)));
        compared += rows.size();
    }
}

void parity(const eg::EngramTable& table, const eg::EngramMetadata& meta, int fast, Fixture* fixture) {
    CHECK(!::setenv(budget, "0", 1));
    Reader ref(table, 0, 2);
    CHECK(!(fixture ? ::setenv(budget, "8", 1) : ::unsetenv(budget)));
    Reader rd(table, fast, 4);
    eg::EngramHistoryState history(meta);
    Rows prefix, scratch, all;
    for (int step = 0; step < 8; ++step) {
        const bool tree = step == 2 || step == 5;
        const int32_t tokens[] = {step ? step + 3 : 0, 7, 8, 9, 10, 11};
        const size_t n = step == 0 ? 1 : tree ? 4 : 6;
        const int8_t parents[] = {-1, 0, 0, 2};
        if (step == 4) history.restore_text_prefix(prefix.data(), prefix.size());
        if (step == 6) {
            const uint8_t text = 0;
            history.push_batch(tokens, &text, 1, all);
            prefix.push_back(-1);
        }
        CHECK(history.commit_pos() == prefix.size());
        eg::EngramHistoryState expected(meta);
        expected.restore_text_prefix(prefix.data(), prefix.size());
        if (tree) expected.push_tree(tokens, parents, n, all);
        else expected.push_batch(tokens, nullptr, n, all);
        if (fixture) fixture->populate(all);
        for (int replay : {0, 1}) {
            const auto before = rd.cache_stats();
            const auto reads = calls.load();
            {
                eg::DraftPrefetch draft;
                CHECK(draft.start(rd, history, tokens[0], scratch));
                CHECK(history.commit_pos() == prefix.size() && !history.tree_pending());
                CHECK(scratch.size() == keys && std::equal(scratch.begin(), scratch.end(), all.begin()));
                std::fill(scratch.begin(), scratch.end(), -1); // workers own their input
            }
            const auto after = rd.cache_stats();
            CHECK(after.misses - before.misses + after.hits - before.hits == keys);
            if (replay) CHECK(calls == reads && after.hits == before.hits + keys);
            else if (!step) CHECK(calls == reads + keys && after.misses == keys);
            const auto hits = rd.cache_stats().hits;
            verify(rd, ref, all);
            if (!step) {
                CHECK(rd.cache_stats().hits == hits + (fast ? 0 : keys));
                CHECK(rd.prefetch_hits() == (fast ? eg::kModules * (replay + 1) : 0));
            }
        }
        if (tree) {
            const int path[] = {0, 2, 3};
            history.push_tree(tokens, parents, n, scratch);
            history.commit_tree_path(path, 3);
            for (int i : path) prefix.push_back(tokens[i]);
        } else {
            history.push_batch(tokens, nullptr, n, scratch);
            prefix.push_back(tokens[0]); // reject every proposal
            history.rewind_to(prefix.size());
        }
        CHECK(scratch == all);
    }
}

void lifetime() {
    Fixture f(eg::kTypeMxfp8);
    eg::EngramHistoryState hist(metadata());
    Rows rows;
    for (int mode = 0; mode < 3; ++mode) {
        CHECK(!::setenv(budget, mode == 0 ? "0" : "1", 1));
        CHECK(!::setenv(flag, mode == 1 ? "0" : "1", 1));
        if (mode == 2) {
            CHECK(!::unsetenv(flag));
            CHECK(!::setenv(old_flag, "0", 1));
        }
        Reader rd(f.table, 1, 2);
        eg::DraftPrefetch draft;
        CHECK(!draft.start(rd, hist, 3, rows));
        CHECK(rows.empty() && !rd.launches());
    }
    CHECK(!::unsetenv(old_flag));
    CHECK(!::setenv(flag, "1", 1));
    enum Exit { normal, exception, reset, destroy };
    for (auto exit : {normal, exception, reset, destroy}) {
        gate = f.table.file->fd;
        std::promise<void> progress;
        auto ready = progress.get_future();
        auto caller = std::async(std::launch::async, [&] {
            Reader rd(f.table, 1, 4);
            try {
                eg::DraftPrefetch draft;
                if (exit == normal || exit == exception) CHECK(draft.start(rd, hist, 3, rows));
                else CHECK(rd.prefetch_draft(hist, 3, rows));
                while (!blocked) std::this_thread::yield();
                CHECK(!draft.start(rd, hist, 7, rows));
                CHECK(!rd.prefetch_draft(hist, 7, rows)); // busy slots never stall another enqueue
                CHECK(hist.commit_pos() == 0 && rd.launches() == 2);
                progress.set_value();
                if (exit == exception) throw exit;
                if (exit == reset) rd.invalidate_pending();
                if (exit == destroy) return; // reader alone owns the outstanding jobs
            } catch (Exit caught) {
                CHECK(caught == exception);
            }
            CHECK(!blocked);
            for (int e : {0, 1}) CHECK(rd.read_counts(e).size() == 4); // throws if still active
            rd.invalidate_pending();
            hist.reset();
            CHECK(rd.prefetch_draft(hist, 9, rows));
            rd.drain_draft();
        });
        CHECK(ready.wait_for(5s) == std::future_status::ready);
        CHECK(caller.wait_for(20ms) == std::future_status::timeout && blocked);
        gate = -1;
        gate.notify_all();
        CHECK(caller.wait_for(5s) == std::future_status::ready);
        caller.get();
        CHECK(!blocked);
    }
    CHECK(!::unsetenv(flag));
    std::puts("PASS disabled cache/flags, nonblocking enqueue, overlap, normal/throw/reset/destructor drains");
}
} // namespace

int main() {
    CHECK(!::unsetenv("B70_DSV41_ENGRAM_CACHE_MIB"));
    CHECK(!::unsetenv(old_flag));
    lifetime();
    const auto meta = metadata();
    for (auto type : {eg::kTypeMxfp8, eg::kTypeQ8_0, eg::kTypeQ2K, eg::kTypeQ3K, eg::kTypeQ4K,
                      eg::kTypeQ5K, eg::kTypeIq4Nl, eg::kTypeBf16}) {
        Fixture f(type);
        for (int fast : {0, 1}) parity(f.table, meta, fast, &f);
    }
    std::puts("PASS all eight formats, fast + legacy, cold/warm, BOS, rewind, DDTree, restore, non-text boundary");
    const char* first = std::getenv("W22C_SHARD1");
    const char* ple = std::getenv("W22C_ENGRAM_TABLE");
    if (first && ple) {
        auto model = eg::EngramModel::open(first, ple);
        parity(model.table, model.metadata, 1, nullptr);
        std::puts("PASS real 1214 Engram");
    } else std::puts("SKIPPED real table (set W22C_SHARD1 and W22C_ENGRAM_TABLE)");
    std::printf("ALL PASS: %zu FP32 rows memcmp == 0\n", compared);
}
