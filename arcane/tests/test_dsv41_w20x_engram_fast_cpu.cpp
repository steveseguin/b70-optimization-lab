// arcane/tests/test_dsv41_w20x_engram_fast_cpu.cpp
//
// Wave-20X Track A (Z146): fast DeepSeek41 Engram reader, host CPU only.
//
//   g++ -O2 -std=c++20 -pthread -ffp-contract=off -DB70_SHARED_HOST_ONLY -Wall -Wextra -Werror
//       -I arcane/include/runtime -I arcane/include/loaders arcane/tests/test_dsv41_w20x_engram_fast_cpu.cpp -o w20x
//   (add -fsanitize=address,undefined or -fsanitize=thread; the .py runner does all three)
//
// Sparse synthetic tables (up to ~393 GB logical for BF16) live under $TMPDIR; it must support sparse files.
//
// (a) peek_batch == push_batch: sequence start, empty history, dead tokens (is_text 0, ids outside the map),
//     rewind_to, restore_text_prefix and chunk boundaries; peek leaves the history unchanged.
// (b) Reader output 0-ULP (memcmp) against direct per-row pread + decode, all 7 Engram types, M = 1..512 with
//     duplicates, FAST=0 (legacy, 4 readers per module) and FAST=1 with 1/3/16/32 shared workers; per-worker read
//     counts sum to the unique rows and every worker reads when unique >= workers. The >65536-row duplicate case
//     (first destination past the uint16_t range) in both modes.
// (c) Idempotent start_prefetch (in flight and finished), mismatched rows, consumed / invalidated tickets,
//     legacy mode never hits; a simulated multi-chunk prefill with lookahead (every later chunk hits).
// (d) Cancellation, invalidate_pending, EOF failure propagation and recovery, destructor while busy, env parsing,
//     and a three-thread stress (two module consumers + a rollback thread) that TSan runs in full.
// (e) Real NVMe ABBA timing on the 1214 IQ2_XXS shard 3 (FAST=0 x4 vs FAST=1 x16/24/32, M=256 and 512), fresh
//     random rows every trial. SKIPPED when the checkpoint is absent or W20X_SKIP_NVME=1.

#include "gguf.hpp"
#include "../src/models/deepseek41_engram.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {
namespace eg = b70::dsv41_engram;
namespace fs = std::filesystem;

std::atomic<int> g_checks{0};
#define CHECK(expr, ...) do { \
    ++g_checks; \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s | ", __FILE__, __LINE__, #expr); \
        std::fprintf(stderr, " " __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        std::exit(1); \
    } \
} while (0)

struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

bool sanitized() {
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
    return true;
#else
    return false;
#endif
}

eg::EngramMetadata make_metadata() {
    eg::EngramMetadata p;
    p.layers = {1, 14};
    p.pad_token_id = 2;
    p.token_map.resize(eg::kRaw);
    SplitMix64 rng{0x20f};
    for (uint32_t i = 0; i < eg::kRaw; ++i)
        p.token_map[i] = int32_t(i < eg::kCompressed ? i : rng.next() % eg::kCompressed);
    for (auto& m : p.mult) m = (rng.next() % ((uint64_t(INT64_MAX) / eg::kCompressed) / 2)) | 1;
    auto prime = [](uint64_t n) {
        for (uint64_t d = 3; d * d <= n; d += 2)
            if (n % d == 0) return false;
        return true;
    };
    uint64_t next = eg::kVocab + 1, sum = 0;
    for (size_t i = 0; i < p.primes.size(); ++i) {
        while (!prime(next)) next += 2;
        p.primes[i] = next;
        p.offsets[i] = sum;
        sum += next;
        next += 2;
    }
    p.validate();
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
// (a) peek_batch
void test_peek(const eg::EngramMetadata& meta) {
    SplitMix64 rng{0xa11};
    size_t compared = 0;
    for (int trial = 0; trial < 40; ++trial) {
        eg::EngramHistoryState st(meta);
        if (trial % 4 == 1) {
            std::vector<int32_t> prefix(rng.next() % 9);
            for (auto& t : prefix) t = int32_t(rng.next() % eg::kRaw);
            st.restore_text_prefix(prefix.data(), prefix.size());
        }
        for (int step = 0; step < 12; ++step) {
            const size_t n = step == 0 ? 0 : 1 + rng.next() % (step % 3 == 0 ? 7 : 300);
            std::vector<int32_t> tok(n);
            std::vector<uint8_t> text(n, 1);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t r = rng.next();
                tok[i] = r % 23 == 0 ? int32_t(eg::kRaw + r % 1000) : r % 29 == 0 ? -int32_t(1 + r % 5)
                                                                                    : int32_t(r % eg::kRaw);
                if (r % 17 == 0) text[i] = 0;
            }
            const bool with_text = trial % 2 == 0;
            const uint8_t* tp = with_text ? text.data() : nullptr;
            const size_t before = st.commit_pos();
            std::vector<int32_t> peeked{-7}, pushed;
            st.peek_batch(tok.data(), tp, n, peeked);
            CHECK(st.commit_pos() == before, "peek mutated history");
            st.push_batch(tok.data(), tp, n, pushed);
            CHECK(peeked == pushed, "peek != push at trial %d step %d n=%zu", trial, step, n);
            compared += pushed.size();
            if (step % 4 == 3 && st.commit_pos()) st.rewind_to(rng.next() % (st.commit_pos() + 1));
            if (step == 7) st.rewind_to(0);
        }
    }
    // Chunk boundary: rows for chunk c + 1 peeked right after pushing chunk c equal one whole-sequence push.
    std::vector<int32_t> seq(1500);
    for (auto& t : seq) t = int32_t(rng.next() % eg::kRaw);
    seq[511] = int32_t(eg::kRaw + 3);  // dead token straddling the boundary
    eg::EngramHistoryState whole(meta), chunked(meta);
    std::vector<int32_t> all, rows, ahead;
    whole.push_batch(seq.data(), nullptr, seq.size(), all);
    for (size_t off = 0; off < seq.size(); off += 512) {
        const size_t m = std::min<size_t>(512, seq.size() - off);
        chunked.push_batch(seq.data() + off, nullptr, m, rows);
        CHECK(std::equal(rows.begin(), rows.end(), all.begin() + off * 48), "chunked push");
        if (off + m < seq.size()) {
            const size_t m2 = std::min<size_t>(512, seq.size() - off - m);
            chunked.peek_batch(seq.data() + off + m, nullptr, m2, ahead);
            CHECK(std::equal(ahead.begin(), ahead.end(), all.begin() + (off + m) * 48), "lookahead peek");
        }
    }
    bool threw = false;
    try {
        std::vector<int32_t> out;
        whole.peek_batch(nullptr, nullptr, 1, out);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw, "null tokens rejected");
    std::printf("PASS (a) peek_batch == push_batch: %zu rows, starts/dead/rewind/restore/chunk boundary\n", compared);
}

// ---------------------------------------------------------------------------------------------------------------
// Sparse synthetic table: random bytes at chosen rows, zeros elsewhere.
struct SparseTable {
    fs::path path;
    uint32_t type;
    size_t rb;
    uint64_t base;
    std::vector<int32_t> pool;  // rows with written content (plus a few zero rows)

    SparseTable(const fs::path& dir, uint32_t type_, uint64_t seed) : type(type_), rb(eg::engram_row_bytes(type_)) {
        path = dir / ("w20x-" + std::to_string(type) + ".bin");
        base = 4096 * 3 + 64;
        const uint64_t size = base + eg::kRows * rb + 7;
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            CHECK(bool(f), "create %s", path.c_str());
        }
        fs::resize_file(path, size);
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        SplitMix64 rng{seed};
        std::set<int32_t> chosen{0, 1, 2, int32_t(eg::kRows - 1), int32_t(eg::kRows - 2), 384006168};
        while (chosen.size() < 4000) chosen.insert(int32_t(rng.next() % eg::kRows));
        std::vector<char> row(rb);
        for (int32_t r : chosen) {
            for (auto& b : row) b = char(rng.next());
            if (r == 2) continue;  // leave a zero row in the pool
            if (type == eg::kTypeBf16 || type == eg::kTypeMxfp8) {
                // Mostly finite values; NaN payloads still compare by bits.
                for (size_t i = 1; i < rb; i += 2) row[i] = char(uint8_t(row[i]) & 0xBF);
            }
            f.seekp(std::streamoff(base + uint64_t(r) * rb));
            f.write(row.data(), std::streamsize(rb));
        }
        f.flush();
        pool.assign(chosen.begin(), chosen.end());
    }
    ~SparseTable() {
        std::error_code ec;
        fs::remove(path, ec);
    }
    eg::EngramTable table() const {
        return {std::make_shared<const b70::MappedFile>(path.string(), true), base, type, rb};
    }
    // Independent reference: one pread per row, then the per-row decoder.
    std::vector<float> reference(const std::vector<int32_t>& rows) const {
        std::vector<float> out(rows.size() * eg::kWidth);
        const int fd = ::open(path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        std::vector<uint8_t> raw(rb);
        for (size_t i = 0; i < rows.size(); ++i) {
            CHECK(::pread(fd, raw.data(), rb, off_t(base + uint64_t(rows[i]) * rb)) == ssize_t(rb));
            eg::engram_dequant_row(type, raw.data(), out.data() + i * eg::kWidth);
        }
        ::close(fd);
        return out;
    }
};

std::vector<int32_t> make_rows(SplitMix64& rng, const std::vector<int32_t>& pool, size_t m, int dup_mode) {
    std::vector<int32_t> rows(m * eg::kCols);
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint64_t r = rng.next();
        if (dup_mode == 0) rows[i] = pool[(i * 7 + r % 3) % pool.size()];
        else if (dup_mode == 1) rows[i] = pool[r % std::min<size_t>(pool.size(), 5 + m)];
        else rows[i] = pool[r % pool.size()];
    }
    return rows;
}

void consume_check(eg::DeepSeek41EngramReader& rd, uint64_t gen, int module, const std::vector<int32_t>& rows,
                   const std::vector<float>& want, const char* what) {
    std::vector<float> out(rows.size() * eg::kWidth);
    std::memset(out.data(), 0x5A, out.size() * sizeof(float));
    uint64_t wait = UINT64_MAX;
    rd.consume_or_read(gen, module, rows.data(), rows.size() / eg::kCols, out.data(), &wait);
    CHECK(wait != UINT64_MAX, "wait time missing");
    CHECK(std::memcmp(out.data(), want.data(), out.size() * sizeof(float)) == 0, "%s: not 0-ULP", what);
    const auto counts = rd.read_counts(module);
    const std::set<int32_t> unique(rows.begin(), rows.end());
    CHECK(counts.size() == rd.workers(), "read_counts size");
    CHECK(std::accumulate(counts.begin(), counts.end(), size_t{0}) == unique.size(), "%s: dedup reads", what);
    if (unique.size() >= counts.size())
        CHECK(*std::min_element(counts.begin(), counts.end()) > 0, "%s: every worker read", what);
}

// ---------------------------------------------------------------------------------------------------------------
// (b) exactness across formats, modes and widths
void test_formats(const fs::path& dir) {
    const uint32_t types[] = {eg::kTypeIq4Nl, eg::kTypeMxfp8, eg::kTypeBf16, eg::kTypeQ5K,
                              eg::kTypeQ4K, eg::kTypeQ3K, eg::kTypeQ2K};
    const size_t widths[] = {1, 2, 7, 33, 64, 256, 512};
    size_t rows_checked = 0;
    for (uint32_t type : types) {
        SparseTable t(dir, type, 0x5eed + type);
        const auto table = t.table();
        struct Cfg { int fast, workers; };
        const Cfg cfgs[] = {{0, 4}, {1, 1}, {1, 3}, {1, 16}, {1, 32}};
        std::vector<std::unique_ptr<eg::DeepSeek41EngramReader>> readers;
        for (const auto& c : cfgs) readers.push_back(std::make_unique<eg::DeepSeek41EngramReader>(table, c.fast, c.workers));
        CHECK(readers[0]->thread_count() == 8 && !readers[0]->fast_mode(), "legacy layout");
        CHECK(readers[3]->thread_count() == 16 && readers[3]->fast_mode(), "fast shared pool");
        SplitMix64 rng{type * 977ULL};
        for (size_t m : widths) {
            for (int dup = 0; dup < 3; ++dup) {
                const auto rows0 = make_rows(rng, t.pool, m, dup), rows1 = make_rows(rng, t.pool, m, 2 - dup);
                const auto want0 = t.reference(rows0), want1 = t.reference(rows1);
                for (auto& rd : readers) {
                    const uint64_t g0 = rd->start_prefetch(0, rows0.data(), m);
                    const uint64_t g1 = rd->start_prefetch(1, rows1.data(), m);
                    CHECK(g0 && g1 && g1 > g0, "generations");
                    consume_check(*rd, g0, 0, rows0, want0, "module 0");
                    consume_check(*rd, g1, 1, rows1, want1, "module 1");
                    consume_check(*rd, 0, 1, rows0, want0, "synchronous");
                    rows_checked += 3 * rows0.size();
                }
            }
        }
        // >65536 rows with the first destination of a repeated row past the uint16_t range (legacy wide path).
        if (type == eg::kTypeQ5K || type == eg::kTypeBf16 || type == eg::kTypeIq4Nl) {
            constexpr size_t late = size_t(UINT16_MAX) + 1;
            std::vector<int32_t> wide((late / eg::kCols + 20) * eg::kCols, t.pool[5]);
            wide[late] = wide[late + 1] = t.pool[9];
            for (size_t i = 0; i < 400; ++i) wide[late + 2 + i] = t.pool[(i * 13) % t.pool.size()];
            const auto want = t.reference(wide);
            for (auto& rd : readers) {
                const uint64_t g = rd->start_prefetch(1, wide.data(), wide.size() / eg::kCols);
                for (int pass = 0; pass < 2; ++pass) consume_check(*rd, g, 1, wide, want, "wide");
                rows_checked += 2 * wide.size();
            }
        }
        std::printf("  type %-6s rb=%3zu: 0-ULP legacy x4 and fast x1/x3/x16/x32\n", b70::ggml_type_name(type), t.rb);
    }
    std::printf("PASS (b) 7 Engram types, M=1..512 + 2750-position wide batch, %zu rows memcmp == 0\n", rows_checked);
}

// ---------------------------------------------------------------------------------------------------------------
// (c) idempotent prefetch and lookahead simulation
void test_prefetch_hits(const fs::path& dir, const eg::EngramMetadata& meta) {
    SparseTable t(dir, eg::kTypeQ5K, 0xc0de);
    SplitMix64 rng{0xc};
    {
        eg::DeepSeek41EngramReader rd(t.table(), 1, 16);
        const auto big = make_rows(rng, t.pool, 4096, 2);
        const auto want = t.reference(big);
        const uint64_t l0 = rd.launches();
        const uint64_t g = rd.start_prefetch(0, big.data(), 4096);
        bool in_flight = false;
        try {
            (void)rd.read_counts(0);
        } catch (const std::logic_error&) {
            in_flight = true;
        }
        const uint64_t g2 = rd.start_prefetch(0, big.data(), 4096);
        CHECK(g2 == g && rd.prefetch_hits() == 1 && rd.launches() == l0 + 1, "hit while reading");
        consume_check(rd, g2, 0, big, want, "hit consume");
        std::printf("  first repeat observed in flight: %s\n", in_flight ? "yes" : "no (reads already done)");

        const auto small = make_rows(rng, t.pool, 3, 1);
        const auto want_s = t.reference(small);
        const uint64_t h = rd.start_prefetch(1, small.data(), 3);
        for (int i = 0; i < 2000; ++i) {
            try {
                (void)rd.read_counts(1);
                break;
            } catch (const std::logic_error&) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        CHECK(rd.start_prefetch(1, small.data(), 3) == h && rd.prefetch_hits() == 2, "hit after reads finished");
        consume_check(rd, h, 1, small, want_s, "finished hit");
        CHECK(rd.start_prefetch(1, small.data(), 3) != h, "consumed ticket is not reused");
        auto other = small;
        std::swap(other[0], other[5]);
        if (other == small) other[0] = t.pool[1];
        const uint64_t mis = rd.start_prefetch(1, other.data(), 3);
        CHECK(mis != h && rd.prefetch_hits() == 2, "mismatched rows miss");
        consume_check(rd, mis, 1, other, t.reference(other), "mismatch");
        const uint64_t before = rd.start_prefetch(1, other.data(), 3);
        rd.invalidate_pending();
        const uint64_t after = rd.start_prefetch(1, other.data(), 3);
        CHECK(after != before && rd.prefetch_hits() == 2, "invalidated ticket is not reused");
        consume_check(rd, before, 1, other, t.reference(other), "stale ticket after invalidate");
    }
    {
        eg::DeepSeek41EngramReader legacy(t.table(), 0, 4);
        const auto rows = make_rows(rng, t.pool, 8, 0);
        const uint64_t a = legacy.start_prefetch(0, rows.data(), 8), b = legacy.start_prefetch(0, rows.data(), 8);
        CHECK(a != b && legacy.prefetch_hits() == 0, "legacy mode never reuses a pending request");
        consume_check(legacy, b, 0, rows, t.reference(rows), "legacy repeat");
    }
    // Lookahead: the graph's order of calls over a 5-chunk prefill (512, 512, 512, 512, 211).
    for (int fast = 0; fast < 2; ++fast) {
        eg::DeepSeek41EngramReader rd(t.table(), fast, fast ? 16 : 4);
        eg::EngramHistoryState hist(meta);
        std::vector<int32_t> tokens(2259);
        for (auto& x : tokens) x = int32_t(rng.next() % eg::kRaw);
        std::vector<int32_t> cur, next;
        std::array<std::vector<int32_t>, 2> mod, nmod;
        size_t chunks = 0;
        for (size_t off = 0; off < tokens.size(); ++chunks) {
            const size_t m = std::min<size_t>(512, tokens.size() - off), rem = tokens.size() - off - m;
            hist.push_batch(tokens.data() + off, nullptr, m, cur);
            std::array<uint64_t, 2> gen{};
            for (int e = 0; e < 2; ++e) {
                mod[e].resize(m * eg::kCols);
                for (size_t i = 0; i < m; ++i)
                    std::copy_n(cur.data() + (i * 2 + e) * eg::kCols, eg::kCols, mod[e].data() + i * eg::kCols);
                gen[e] = rd.start_prefetch(e, mod[e].data(), m);
            }
            const size_t m2 = std::min<size_t>(512, rem);
            if (fast && rem) {
                hist.peek_batch(tokens.data() + off + m, nullptr, m2, next);
                for (int e = 0; e < 2; ++e) {
                    nmod[e].resize(m2 * eg::kCols);
                    for (size_t i = 0; i < m2; ++i)
                        std::copy_n(next.data() + (i * 2 + e) * eg::kCols, eg::kCols, nmod[e].data() + i * eg::kCols);
                }
            }
            for (int e = 0; e < 2; ++e) {
                // Hashed rows are mostly unwritten (zero) rows of the sparse table: the reference still reads them.
                consume_check(rd, gen[e], e, mod[e], t.reference(mod[e]), "lookahead chunk");
                if (fast && rem) (void)rd.start_prefetch(e, nmod[e].data(), m2);
            }
            off += m;
        }
        const uint64_t hits = rd.prefetch_hits();
        CHECK(hits == (fast ? 2 * (chunks - 1) : 0), "lookahead hits %" PRIu64 " for %zu chunks", hits, chunks);
    }
    std::printf("PASS (c) idempotent start_prefetch (in flight / finished), misses, legacy, 5-chunk lookahead hits 8/8\n");
}

// ---------------------------------------------------------------------------------------------------------------
// (d) cancellation, failure, destructor, env, stress
void test_cancel_and_stress(const fs::path& dir) {
    SparseTable t(dir, eg::kTypeIq4Nl, 0xdead);
    SplitMix64 rng{0xd};
    for (int fast = 0; fast < 2; ++fast) {
        // Destroy readers with both modules busy.
        for (int trial = 0; trial < 4; ++trial) {
            eg::DeepSeek41EngramReader rd(t.table(), fast, fast ? 32 : 4);
            const auto rows = make_rows(rng, t.pool, 4096, 2);
            rd.start_prefetch(0, rows.data(), 4096);
            rd.start_prefetch(1, rows.data(), 4096);
            if (trial % 2) rd.invalidate_pending();
        }
        eg::DeepSeek41EngramReader rd(t.table(), fast, fast ? 16 : 4);
        const auto a = make_rows(rng, t.pool, 3, 0), b = make_rows(rng, t.pool, 3, 2);
        const auto abandoned = make_rows(rng, t.pool, 256, 2);
        for (int trial = 0; trial < 8; ++trial) {
            const auto stale = rd.start_prefetch(0, abandoned.data(), 256);
            rd.start_prefetch(1, abandoned.data(), 256);
            rd.invalidate_pending();
            const auto fresh = rd.start_prefetch(1, b.data(), 3);
            CHECK(fresh > stale, "generation after rollback");
            consume_check(rd, stale, 0, a, t.reference(a), "stale ticket");
            consume_check(rd, fresh, 1, b, t.reference(b), "fresh after rollback");
        }
        // EOF while reading: the failure reaches the consumer, the next request recovers.
        std::vector<int32_t> last(eg::kCols, int32_t(eg::kRows - 1));
        last[3] = t.pool[4];
        const auto size = fs::file_size(t.path);
        fs::resize_file(t.path, t.base + (eg::kRows - 1) * t.rb + 5);
        bool threw = false;
        try {
            std::vector<float> out(last.size() * eg::kWidth);
            rd.consume_or_read(0, 1, last.data(), 1, out.data());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "worker EOF propagates");
        const auto g_fail = rd.start_prefetch(1, last.data(), 1);
        for (int i = 0; i < 2000; ++i) {
            try {
                (void)rd.read_counts(1);
                break;
            } catch (const std::logic_error&) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        fs::resize_file(t.path, size);
        // A failed request is never a prefetch hit: this re-reads.
        const auto g_retry = rd.start_prefetch(1, last.data(), 1);
        CHECK(g_retry != g_fail, "failed request not reused");
        consume_check(rd, g_retry, 1, last, t.reference(last), "recovery after EOF");  // truncation zeroed the tail
    }

    // Three threads: module 0 and module 1 consumers, plus a rollback thread.
    eg::DeepSeek41EngramReader rd(t.table(), 1, 16);
    const int iters = sanitized() ? 60 : 300;
    std::vector<std::vector<int32_t>> batches;
    std::vector<std::vector<float>> wants;
    for (int i = 0; i < 6; ++i) {
        batches.push_back(make_rows(rng, t.pool, 1 + (i * 37) % 96, i % 3));
        wants.push_back(t.reference(batches.back()));
    }
    std::atomic<bool> done{false};
    std::atomic<int> ok{0}, invalidated{0};
    auto consumer = [&](int e) {
        SplitMix64 r{uint64_t(e) + 99};
        std::vector<float> out;
        for (int i = 0; i < iters; ++i) {
            const size_t k = r.next() % batches.size();
            const auto& rows = batches[k];
            const size_t m = rows.size() / eg::kCols;
            uint64_t gen = r.next() % 3 ? rd.start_prefetch(e, rows.data(), m) : 0;
            if (r.next() % 4 == 0) gen = rd.start_prefetch(e, rows.data(), m);  // repeat: may hit
            out.assign(rows.size() * eg::kWidth, 0.0f);
            try {
                rd.consume_or_read(gen, e, rows.data(), m, out.data());
                CHECK(std::memcmp(out.data(), wants[k].data(), out.size() * sizeof(float)) == 0, "stress output");
                ++ok;
            } catch (const std::runtime_error& ex) {
                CHECK(std::string(ex.what()) == "Engram request invalidated", "stress error: %s", ex.what());
                ++invalidated;
            }
        }
    };
    std::thread c0(consumer, 0), c1(consumer, 1);
    std::thread rb([&] {
        while (!done.load()) {
            rd.invalidate_pending();
            std::this_thread::sleep_for(std::chrono::microseconds(300));
        }
    });
    c0.join();
    c1.join();
    done = true;
    rb.join();
    CHECK(ok + invalidated == 2 * iters, "stress accounting");

    // Environment defaults and clamps.
    ::setenv("B70_DSV41_ENGRAM_FAST", "0", 1);
    ::unsetenv("B70_DSV41_ENGRAM_WORKERS");
    {
        eg::DeepSeek41EngramReader e0(t.table());
        CHECK(!e0.fast_mode() && e0.workers() == 4 && e0.thread_count() == 8, "FAST=0 default");
    }
    ::setenv("B70_DSV41_ENGRAM_FAST", "1", 1);
    {
        eg::DeepSeek41EngramReader e1(t.table());
        CHECK(e1.fast_mode() && e1.workers() == 32 && e1.thread_count() == 32, "FAST=1 default");
    }
    ::setenv("B70_DSV41_ENGRAM_WORKERS", "99", 1);
    {
        eg::DeepSeek41EngramReader e2(t.table());
        CHECK(e2.workers() == 32, "workers clamp high");
    }
    ::setenv("B70_DSV41_ENGRAM_WORKERS", "-3", 1);
    {
        eg::DeepSeek41EngramReader e3(t.table());
        CHECK(e3.workers() == 1, "workers clamp low");
    }
    ::unsetenv("B70_DSV41_ENGRAM_FAST");
    ::unsetenv("B70_DSV41_ENGRAM_WORKERS");
    {
        eg::DeepSeek41EngramReader e4(t.table());
        CHECK(e4.fast_mode() && e4.workers() == 32, "unset env = fast x32");
    }
    std::printf("PASS (d) destructor while busy, rollback, EOF propagation + recovery, env, stress %d ok / %d "
                "invalidated\n", ok.load(), invalidated.load());
}

// ---------------------------------------------------------------------------------------------------------------
// (e) real NVMe ABBA
void test_nvme() {
    const char* skip = std::getenv("W20X_SKIP_NVME");
    if (skip && *skip == '1') {
        std::puts("SKIPPED (e) real NVMe ABBA: W20X_SKIP_NVME=1");
        return;
    }
    const char* env = std::getenv("DSV41_1214_SHARD1");
    const fs::path dir = "/mnt/fast-ai/llm-models/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF";
    std::vector<fs::path> candidates;
    if (env && *env) candidates.emplace_back(env);
    candidates.push_back(dir / "IQ2_XXS" / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf");
    candidates.push_back(dir / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf");
    fs::path shard1;
    for (const auto& c : candidates)
        if (fs::exists(c)) {
            shard1 = c;
            break;
        }
    if (shard1.empty()) {
        std::puts("SKIPPED (e) real NVMe ABBA: no local 1214 checkpoint (offline CI)");
        return;
    }
    auto model = eg::EngramModel::open(shard1);
    std::printf("  real table: %s type %s base %" PRIu64 "\n", model.table.file->path.c_str(),
                b70::ggml_type_name(model.table.tensor_type), model.table.table_base_off);
    struct Cfg { const char* name; int fast, workers; };
    const Cfg cfgs[] = {{"FAST=0 x4", 0, 4}, {"FAST=1 x16", 1, 16}, {"FAST=1 x24", 1, 24}, {"FAST=1 x32", 1, 32}};
    constexpr size_t nc = std::size(cfgs);
    std::vector<std::unique_ptr<eg::DeepSeek41EngramReader>> readers;
    for (const auto& c : cfgs) readers.push_back(std::make_unique<eg::DeepSeek41EngramReader>(model.table, c.fast, c.workers));
    const int rounds = std::max(1, std::atoi(std::getenv("W20X_NVME_ROUNDS") ? std::getenv("W20X_NVME_ROUNDS") : "4"));
    uint64_t seed = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    for (size_t m : {size_t(256), size_t(512)}) {
        std::vector<std::vector<double>> total(nc), mod0(nc);
        std::vector<float> out(m * eg::kCols * eg::kWidth);
        // Order per round: A B C D D C B A, fresh random tokens (hence fresh rows) every trial.
        for (int r = 0; r < rounds; ++r) {
            for (size_t k = 0; k < 2 * nc; ++k) {
                const size_t ci = k < nc ? k : 2 * nc - 1 - k;
                eg::EngramHistoryState hist(model.metadata);
                SplitMix64 rng{++seed * 0x9e37};
                std::vector<int32_t> toks(m), rows;
                for (auto& x : toks) x = int32_t(rng.next() % eg::kRaw);
                hist.push_batch(toks.data(), nullptr, m, rows);
                std::array<std::vector<int32_t>, 2> mod;
                for (int e = 0; e < 2; ++e) {
                    mod[e].resize(m * eg::kCols);
                    for (size_t i = 0; i < m; ++i)
                        std::copy_n(rows.data() + (i * 2 + e) * eg::kCols, eg::kCols, mod[e].data() + i * eg::kCols);
                }
                auto& rd = *readers[ci];
                const auto t0 = std::chrono::steady_clock::now();
                const uint64_t g0 = rd.start_prefetch(0, mod[0].data(), m);
                const uint64_t g1 = rd.start_prefetch(1, mod[1].data(), m);
                rd.consume_or_read(g0, 0, mod[0].data(), m, out.data());
                const auto t1 = std::chrono::steady_clock::now();
                rd.consume_or_read(g1, 1, mod[1].data(), m, out.data());
                const auto t2 = std::chrono::steady_clock::now();
                mod0[ci].push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                total[ci].push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
            }
        }
        auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
        };
        const double base_total = median(total[0]);
        for (size_t c = 0; c < nc; ++c) {
            const double mt = median(total[c]);
            std::printf("  NVMe M=%zu %-11s n=%zu  module0 median %7.1f ms  both modules median %7.1f ms "
                        "(min %6.1f, max %6.1f)  x%.2f vs FAST=0\n",
                        m, cfgs[c].name, total[c].size(), median(mod0[c]), mt,
                        *std::min_element(total[c].begin(), total[c].end()),
                        *std::max_element(total[c].begin(), total[c].end()), base_total / mt);
        }
    }
    std::printf("PASS (e) real NVMe ABBA (%d rounds)\n", rounds);
}
}  // namespace

int main() {
    try {
        const char* tmp = std::getenv("TMPDIR");
        const fs::path root = tmp && *tmp ? fs::path(tmp) : fs::temp_directory_path();
        const fs::path dir = root / ("w20x-engram-" + std::to_string(::getpid()));
        fs::create_directories(dir);
        struct Cleanup {
            fs::path d;
            ~Cleanup() {
                std::error_code ec;
                fs::remove_all(d, ec);
            }
        } cleanup{dir};
        const auto meta = make_metadata();
        test_peek(meta);
        test_formats(dir);
        test_prefetch_hits(dir, meta);
        test_cancel_and_stress(dir);
        test_nvme();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 1;
    }
    std::printf("ALL PASS (%d checks)\n", g_checks.load());
    return 0;
}
