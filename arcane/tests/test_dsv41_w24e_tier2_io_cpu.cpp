// test_dsv41_w24e_tier2_io_cpu.cpp — Wave-24E Track B gate for the DeepSeek-V4.1 Tier-2 reader.
//
// 1. tier2_chunk_count / tier2_chunk: for every head (0..4095 step) x length x chunk size the chunks tile
//    [0, byte_len) exactly once, every chunk after the first starts on a 4 KiB file boundary, each chunk frame fits
//    the slice frame (so the existing 2 x max_slice_frame worker slots hold it) and chunking never turns a
//    prefers_direct slice into a buffered piece.
// 2. fetch_tier2_batch_slices with consume_chunk on a real file (O_DIRECT where the filesystem allows it): chunk
//    sizes 0 / 8 KiB / 12 KiB / 64 KiB / 1 MiB / 1 GiB, 1 / 2 / 4 / 7 workers, synchronous consumers and the
//    asynchronous wait_slot protocol (the consumer only records; the bytes are copied in wait_slot, so a slot the
//    pool reused before waiting shows up as a payload mismatch or a protocol violation). Every byte must arrive
//    exactly once and equal the file; direct/buffered byte totals must not depend on the chunk size.
// 3. use_external_bounce: caller-owned buffers replace the pool's (reads land there, results unchanged); every
//    invalid hand-over is rejected and leaves the pool usable.
// 4. Errors: injected reader EIO, consumer error, wait_slot error. The first error is returned and no slot stays
//    in flight when the call returns.
// 5. Concurrent callers and chunk-size changes while batches run (submissions serialize; results stay exact).
// 6. Legacy consume_slice requests still receive whole slices at offset 0 with a nonzero chunk size.
//
// g++ -O2 -std=c++20 -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/include -Iarcane/include/runtime
//     -Iarcane/include/loaders arcane/tests/test_dsv41_w24e_tier2_io_cpu.cpp -pthread
// argv[1] (optional): directory for the shard file (default $TMPDIR or /tmp).
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#include "dsv41_expert_tier.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
namespace tier = b70::dsv41_tier;

int g_fail = 0;
long g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// ---- 1. Chunk geometry ------------------------------------------------------------------------------------------
void test_chunk_geometry() {
    const size_t chunks[] = {0, 8192, 12288, 65536, 1u << 20};
    const size_t lens[] = {1, 31, 511, 512, 4095, 4096, 4097, 8191, 8192, 8193, 12287, 12289, 20000, 65536,
                           65537, 100000, 1048576, 1048577, 3u << 20, (6u << 20) + 4000};
    long tiles = 0;
    for (size_t head = 0; head < 4096; head += 97) {
        for (size_t len : lens) {
            const tier::WeightSlice s{0, (uint64_t{7} << 20) + head, len};
            for (size_t c : chunks) {
                const size_t n = tier::tier2_chunk_count(s, c);
                CHECK(n >= 1);
                size_t at = 0;
                for (size_t k = 0; k < n; ++k) {
                    const auto [off, l] = tier::tier2_chunk(s, c, k);
                    CHECK(off == at);
                    CHECK(l > 0);
                    const tier::WeightSlice piece{0, s.file_offset + off, l};
                    if (k) CHECK(piece.file_offset % tier::kDirectAlign == 0);
                    CHECK(tier::framed_len(piece) <= tier::framed_len(s));
                    if (tier::prefers_direct(s)) CHECK(tier::prefers_direct(piece));
                    if (c && n > 1) CHECK(l <= c + tier::kDirectAlign);
                    at += l;
                    ++tiles;
                }
                CHECK(at == len);
                if (!c) CHECK(n == 1);
            }
        }
    }
    // Sector-aligned slices stay sector aligned in every piece (exact-offset direct path).
    const tier::WeightSlice a{0, uint64_t{1} << 20, (5u << 20) + 512};
    for (size_t k = 0, n = tier::tier2_chunk_count(a, 65536); k < n; ++k) {
        const auto [off, l] = tier::tier2_chunk(a, 65536, k);
        CHECK(tier::is_sector_aligned({0, a.file_offset + off, l}));
    }
    CHECK(tier::valid_tier2_chunk_bytes(0));
    CHECK(tier::valid_tier2_chunk_bytes(8192));
    CHECK(!tier::valid_tier2_chunk_bytes(4096));
    CHECK(!tier::valid_tier2_chunk_bytes(10000));
    CHECK(!tier::valid_tier2_chunk_bytes((size_t{1} << 30) + 4096));
    std::printf("chunk geometry: %ld chunks checked\n", tiles);
}

void test_env() {
    ::unsetenv("B70_DSV41_TIER2_CHUNK_KB");
    CHECK(tier::tier2_chunk_bytes_env() == 0);
    ::setenv("B70_DSV41_TIER2_CHUNK_KB", "2048", 1);
    CHECK(tier::tier2_chunk_bytes_env() == (size_t{2} << 20));
    ::setenv("B70_DSV41_TIER2_CHUNK_KB", "0", 1);
    CHECK(tier::tier2_chunk_bytes_env() == 0);
    for (const char* bad : {"4", "6", "x", "-8", "2097152"}) {
        ::setenv("B70_DSV41_TIER2_CHUNK_KB", bad, 1);
        CHECK(throws([] { (void)tier::tier2_chunk_bytes_env(); }));
    }
    ::unsetenv("B70_DSV41_TIER2_CHUNK_KB");
}

// ---- Fixture: one shard, eight Tier-2 experts with irregular slices ----------------------------------------------
struct Fixture {
    std::string path;
    std::vector<uint8_t> bytes;
    std::vector<tier::ExpertDesc> experts;

    explicit Fixture(const std::string& dir) {
        path = dir + "/w24e-shard-" + std::to_string(::getpid()) + ".bin";
        uint64_t at = 4096 + 96;   // 32-byte aligned, page-misaligned like GGUF
        auto slice = [&](size_t len, size_t align) {
            at = (at + align - 1) / align * align;
            tier::WeightSlice s{0, at, len};
            at += len;
            return s;
        };
        const size_t sizes[][3] = {{700000, 700000, 650016}, {1048576, 1048576, 1048576}, {1000, 4096, 9000},
                                   {300032, 299968, 262144}, {65536, 65536, 65536},       {12289, 8191, 8192},
                                   {2u << 20, 2u << 20, (2u << 20) + 32}, {4095, 100, 12288}};
        for (uint32_t i = 0; i < 8; ++i) {
            const size_t align = i == 1 || i == 4 ? 4096 : 32;   // experts 1 and 4: sector aligned
            tier::ExpertDesc e{};
            e.layer = 0;
            e.global_expert_id = i;
            e.gate = slice(sizes[i][0], align);
            e.up = slice(sizes[i][1], align);
            e.down = slice(sizes[i][2], align);
            experts.push_back(e);
        }
        bytes.resize(size_t(at) + 777);   // EOF not page aligned
        uint64_t x = 0x9e3779b97f4a7c15ull;
        for (auto& b : bytes) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            b = uint8_t(x);
        }
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) throw std::runtime_error("cannot create shard in " + dir);
        size_t done = 0;
        while (done < bytes.size()) {
            const ssize_t w = ::write(fd, bytes.data() + done, bytes.size() - done);
            if (w <= 0) throw std::runtime_error("short write");
            done += size_t(w);
        }
        ::fsync(fd);
        ::close(fd);
    }
    ~Fixture() { ::unlink(path.c_str()); }

    tier::Dsv41TieredExpertPool pool(size_t workers, tier::Dsv41TieredExpertPool::ReadFn fn = ::pread) const {
        const std::string paths[] = {path};
        return tier::Dsv41TieredExpertPool(experts, paths, 0, 0, 0, workers, fn);
    }
};

// Destination per (expert, part); hit counters per byte detect gaps and overlaps.
struct Sink {
    const Fixture* fx;
    std::vector<std::array<std::vector<uint8_t>, 3>> dst;
    std::vector<std::array<std::vector<uint8_t>, 3>> hits;
    std::atomic<long> calls{0}, violations{0}, nonzero_offsets{0}, empty_waits{0};
    std::mutex mu;
    // Async protocol: per worker, per slot, the pending copy.
    struct Pending {
        const uint8_t* src = nullptr;
        size_t len = 0;
        uint8_t* to = nullptr;
        uint8_t* hit = nullptr;
    };
    std::vector<std::array<Pending, 2>> pending;
    std::atomic<long> fail_consume_at{-1}, fail_wait_at{-1}, waits{0};

    Sink(const Fixture& f, size_t workers) : fx(&f), dst(f.experts.size()), hits(f.experts.size()), pending(workers) {
        for (size_t i = 0; i < f.experts.size(); ++i) {
            const auto& e = f.experts[i];
            const size_t l[3] = {e.gate.byte_len, e.up.byte_len, e.down.byte_len};
            for (int p = 0; p < 3; ++p) {
                dst[i][size_t(p)].assign(l[p], 0);
                hits[i][size_t(p)].assign(l[p], 0);
            }
        }
    }

    bool exact() const {
        for (size_t i = 0; i < fx->experts.size(); ++i) {
            const auto& e = fx->experts[i];
            const tier::WeightSlice s[3] = {e.gate, e.up, e.down};
            for (int p = 0; p < 3; ++p) {
                if (std::memcmp(dst[i][size_t(p)].data(), fx->bytes.data() + s[p].file_offset, s[p].byte_len))
                    return false;
                for (uint8_t h : hits[i][size_t(p)])
                    if (h != 1) return false;
            }
        }
        return true;
    }

    bool idle() const {
        for (const auto& w : pending)
            for (const auto& p : w)
                if (p.src) return false;
        return true;
    }
};

struct Ctx {
    Sink* sink;
    size_t expert;
};

int consume_chunk_sync(void* c, size_t expert, int part, size_t offset, size_t, size_t,
                       std::span<const uint8_t> data) noexcept {
    auto* ctx = static_cast<Ctx*>(c);
    Sink& s = *ctx->sink;
    const long n = s.calls.fetch_add(1);
    if (n == s.fail_consume_at.load()) return EPROTO;
    if (expert != ctx->expert || part < 0 || part > 2) return EINVAL;
    auto& d = s.dst[expert][size_t(part)];
    if (offset > d.size() || data.size() > d.size() - offset) return EINVAL;
    if (offset) s.nonzero_offsets.fetch_add(1);
    std::memcpy(d.data() + offset, data.data(), data.size());
    for (size_t i = 0; i < data.size(); ++i) ++s.hits[expert][size_t(part)][offset + i];
    return 0;
}

int consume_chunk_async(void* c, size_t expert, int part, size_t offset, size_t worker, size_t slot,
                        std::span<const uint8_t> data) noexcept {
    auto* ctx = static_cast<Ctx*>(c);
    Sink& s = *ctx->sink;
    const long n = s.calls.fetch_add(1);
    if (n == s.fail_consume_at.load()) return EPROTO;
    if (expert != ctx->expert || part < 0 || part > 2 || slot > 1 || worker >= s.pending.size()) return EINVAL;
    auto& d = s.dst[expert][size_t(part)];
    if (offset > d.size() || data.size() > d.size() - offset) return EINVAL;
    auto& p = s.pending[worker][slot];
    if (p.src) s.violations.fetch_add(1);   // slot reused before wait_slot
    if (offset) s.nonzero_offsets.fetch_add(1);
    p = {data.data(), data.size(), d.data() + offset, s.hits[expert][size_t(part)].data() + offset};
    return 0;
}

int consume_slice_whole(void* c, size_t expert, int part, size_t, size_t, std::span<const uint8_t> data) noexcept {
    return consume_chunk_sync(c, expert, part, 0, 0, 0, data);
}

int wait_slot(void* c, size_t worker, size_t slot) noexcept {
    Sink& s = *static_cast<Sink*>(c);
    if (worker >= s.pending.size() || slot > 1) return EINVAL;
    auto& p = s.pending[worker][slot];
    const long n = s.waits.fetch_add(1);
    if (!p.src) {
        // A slot whose consumer failed is still waited (W23H contract): allowed only on an error path.
        s.empty_waits.fetch_add(1);
        return 0;
    }
    std::memcpy(p.to, p.src, p.len);   // the "device copy" reads the bounce slot only now
    for (size_t i = 0; i < p.len; ++i) ++p.hit[i];
    p = {};
    return n == s.fail_wait_at.load() ? ENOSPC : 0;
}

enum class Mode { Sync, Async, Whole };

int run(tier::Dsv41TieredExpertPool& pool, Sink& sink, Mode mode, std::vector<size_t> order = {}) {
    if (order.empty())
        for (size_t i = 0; i < sink.fx->experts.size(); ++i) order.push_back(i);
    std::vector<Ctx> ctx(order.size());
    std::vector<tier::FetchSliceRequest> reqs;
    for (size_t k = 0; k < order.size(); ++k) {
        ctx[k] = {&sink, order[k]};
        if (mode == Mode::Whole) reqs.push_back({order[k], &ctx[k], consume_slice_whole, nullptr});
        else reqs.push_back({order[k], &ctx[k], nullptr, mode == Mode::Sync ? consume_chunk_sync : consume_chunk_async});
    }
    return mode == Mode::Async ? pool.fetch_tier2_batch_slices(reqs, &sink, wait_slot)
                               : pool.fetch_tier2_batch_slices(reqs);
}

// ---- 2. Exact delivery across chunk sizes, workers and modes ---------------------------------------------------
void test_delivery(const Fixture& fx) {
    const size_t chunk_sizes[] = {0, 8192, 12288, 65536, 1u << 20, 1u << 30};
    uint64_t ref_direct = 0, ref_buffered = 0;
    bool have_ref = false;
    for (size_t workers : {1, 2, 4, 7}) {
        for (size_t c : chunk_sizes) {
            for (Mode mode : {Mode::Sync, Mode::Async}) {
                auto pool = fx.pool(workers);
                pool.set_slice_chunk_bytes(c);
                CHECK(pool.slice_chunk_bytes() == c);
                Sink sink(fx, workers);
                const int rc = run(pool, sink, mode);
                CHECK(rc == 0);
                CHECK(sink.exact());
                CHECK(sink.violations.load() == 0);
                CHECK(sink.empty_waits.load() == 0);
                CHECK(sink.idle());
                if (mode == Mode::Async) CHECK(sink.waits.load() == sink.calls.load());
                size_t expected_items = 0;
                for (const auto& e : fx.experts)
                    for (auto s : {e.gate, e.up, e.down}) expected_items += tier::tier2_chunk_count(s, c);
                CHECK(size_t(sink.calls.load()) == expected_items);
                if (c == 8192) CHECK(sink.nonzero_offsets.load() > 0);
                if (!c) CHECK(sink.nonzero_offsets.load() == 0);
                // Chunk cuts fall on page boundaries of the slice frame: the same pages are read either way, so
                // direct and buffered byte totals are independent of the chunk size (a direct read is never
                // split into a buffered one).
                const auto st = pool.tier2_stats();
                if (!have_ref) {
                    ref_direct = st.direct_bytes;
                    ref_buffered = st.buffered_bytes;
                    have_ref = true;
                }
                CHECK(st.direct_bytes == ref_direct);
                CHECK(st.buffered_bytes == ref_buffered);
                CHECK(st.fallback_events == 0 || !tier::tier2_direct_enabled() || ref_direct == 0);
            }
        }
    }
    std::printf("delivery: direct %.2f MiB, buffered %.2f MiB per batch\n", double(ref_direct) / 1048576.0,
                double(ref_buffered) / 1048576.0);
    // Subsets, repeats and reversed order within one batch of up to 8 experts (the stage bank's size).
    auto pool = fx.pool(4);
    pool.set_slice_chunk_bytes(65536);
    for (const std::vector<size_t>& order : {std::vector<size_t>{7, 0}, std::vector<size_t>{6},
                                            std::vector<size_t>{2, 5, 3}, std::vector<size_t>{7, 6, 5, 4, 3, 2, 1, 0}}) {
        Sink sink(fx, 4);
        CHECK(run(pool, sink, Mode::Async, order) == 0);
        for (size_t i = 0; i < fx.experts.size(); ++i) {
            const bool in = std::find(order.begin(), order.end(), i) != order.end();
            const auto& e = fx.experts[i];
            const tier::WeightSlice s[3] = {e.gate, e.up, e.down};
            for (int p = 0; p < 3; ++p) {
                bool ok = true;
                for (uint8_t h : sink.hits[i][size_t(p)]) ok &= h == (in ? 1 : 0);
                CHECK(ok);
                if (in) CHECK(!std::memcmp(sink.dst[i][size_t(p)].data(), fx.bytes.data() + s[p].file_offset,
                                           s[p].byte_len));
            }
        }
        CHECK(sink.violations.load() == 0 && sink.empty_waits.load() == 0 && sink.idle());
    }
}

// ---- 3. External bounce buffers ---------------------------------------------------------------------------------
std::atomic<uintptr_t> g_ext_lo{0}, g_ext_hi{0};
std::atomic<long> g_ext_reads{0}, g_other_reads{0};

ssize_t tracking_pread(int fd, void* buf, size_t n, off_t off) {
    const auto p = reinterpret_cast<uintptr_t>(buf);
    if (p >= g_ext_lo.load() && p < g_ext_hi.load()) g_ext_reads.fetch_add(1);
    else g_other_reads.fetch_add(1);
    return ::pread(fd, buf, n, off);
}

void test_external_bounce(const Fixture& fx) {
    constexpr size_t workers = 4;
    auto pool = fx.pool(workers, tracking_pread);
    const size_t bytes = (pool.bounce_alloc_bytes() + 4095) / 4096 * 4096;
    const size_t stride = bytes + 4096;
    void* arena = nullptr;
    CHECK(::posix_memalign(&arena, 4096, stride * workers + 8192) == 0);
    auto* base = static_cast<uint8_t*>(arena);
    std::vector<uint8_t*> bufs;
    for (size_t i = 0; i < workers; ++i) bufs.push_back(base + i * stride);
    using Span = std::span<uint8_t* const>;

    // Rejected hand-overs leave the pool on its own buffers.
    const uint8_t* own0 = pool.bounce_buffer(0);
    CHECK(throws([&] { pool.use_external_bounce(Span(bufs.data(), workers - 1), bytes); }));
    CHECK(throws([&] { pool.use_external_bounce(Span(bufs), pool.bounce_alloc_bytes() - 1); }));
    auto mis = bufs;
    mis[2] += 512;
    CHECK(throws([&] { pool.use_external_bounce(Span(mis), bytes); }));
    auto overlap = bufs;
    overlap[3] = overlap[1] + 4096;
    CHECK(throws([&] { pool.use_external_bounce(Span(overlap), bytes); }));
    auto null = bufs;
    null[0] = nullptr;
    CHECK(throws([&] { pool.use_external_bounce(Span(null), bytes); }));
    CHECK(!pool.external_bounce() && pool.bounce_buffer(0) == own0);
    {
        Sink sink(fx, workers);
        CHECK(run(pool, sink, Mode::Async) == 0 && sink.exact());
    }

    pool.use_external_bounce(Span(bufs), bytes);
    CHECK(pool.external_bounce());
    for (size_t i = 0; i < workers; ++i) CHECK(pool.bounce_buffer(i) == bufs[i]);
    g_ext_lo = reinterpret_cast<uintptr_t>(base);
    g_ext_hi = reinterpret_cast<uintptr_t>(base + stride * workers);
    g_ext_reads = 0;
    g_other_reads = 0;
    for (size_t c : {size_t{0}, size_t{8192}, size_t{1} << 20}) {
        pool.set_slice_chunk_bytes(c);
        for (Mode mode : {Mode::Sync, Mode::Async}) {
            Sink sink(fx, workers);
            CHECK(run(pool, sink, mode) == 0);
            CHECK(sink.exact() && sink.violations.load() == 0 && sink.idle());
        }
    }
    // Span batches (whole-expert frames) and the quarter reader also use the external buffers.
    {
        struct SpanSink {
            const Fixture* fx;
            int bad = 0;
        } ss{&fx};
        auto consume = [](void* c, size_t i, tier::ExpertSpans d) noexcept -> int {
            auto* s = static_cast<SpanSink*>(c);
            const auto& e = s->fx->experts[i];
            const tier::WeightSlice sl[3] = {e.gate, e.up, e.down};
            const std::span<const uint8_t> got[3] = {d.gate, d.up, d.down};
            for (int p = 0; p < 3; ++p)
                if (got[p].size() != sl[p].byte_len ||
                    std::memcmp(got[p].data(), s->fx->bytes.data() + sl[p].file_offset, sl[p].byte_len))
                    ++s->bad;
            return 0;
        };
        std::vector<tier::FetchRequest3> r;
        for (size_t i = 0; i < fx.experts.size(); ++i) r.push_back({i, &ss, +consume});
        CHECK(pool.fetch_tier2_batch_spans(r) == 0 && ss.bad == 0);
    }
    CHECK(g_ext_reads.load() > 0);
    CHECK(g_other_reads.load() == 0);
    g_ext_lo = 0;
    g_ext_hi = 0;
    // Second hand-over is allowed (same validation); the pool must still read exactly.
    pool.use_external_bounce(Span(bufs), bytes);
    {
        Sink sink(fx, workers);
        CHECK(run(pool, sink, Mode::Async) == 0 && sink.exact());
    }
    // A pool without Tier 2 has nothing to hand over.
    {
        const std::string paths[] = {fx.path};
        tier::Dsv41TieredExpertPool resident(fx.experts, paths, uint64_t{1} << 30, 0, 0, workers);
        CHECK(throws([&] { resident.use_external_bounce(Span(bufs), bytes); }));
    }
    std::free(arena);
}

// ---- 4. Errors --------------------------------------------------------------------------------------------------
std::atomic<long> g_read_calls{0}, g_fail_read_at{-1};

ssize_t failing_pread(int fd, void* buf, size_t n, off_t off) {
    if (g_read_calls.fetch_add(1) == g_fail_read_at.load()) {
        errno = EIO;
        return -1;
    }
    return ::pread(fd, buf, n, off);
}

void test_errors(const Fixture& fx) {
    for (size_t workers : {1, 3, 4}) {
        for (long at : {0L, 1L, 5L, 17L, 40L}) {
            auto pool = fx.pool(workers, failing_pread);
            pool.set_slice_chunk_bytes(65536);
            {
                g_read_calls = 0;
                g_fail_read_at = at;
                Sink sink(fx, workers);
                CHECK(run(pool, sink, Mode::Async) == EIO);
                CHECK(sink.idle() && sink.violations.load() == 0);
                g_fail_read_at = -1;
            }
            {
                Sink sink(fx, workers);
                sink.fail_consume_at = at;
                CHECK(run(pool, sink, Mode::Async) == EPROTO);
                CHECK(sink.idle() && sink.violations.load() == 0);
            }
            {
                Sink sink(fx, workers);
                sink.fail_wait_at = at;
                const int rc = run(pool, sink, Mode::Async);
                CHECK(rc == ENOSPC || (rc == 0 && sink.waits.load() <= at));
                CHECK(sink.idle() && sink.violations.load() == 0);
            }
            {
                Sink sink(fx, workers);
                sink.fail_consume_at = at;
                CHECK(run(pool, sink, Mode::Sync) == EPROTO);
            }
            // The pool recovers: the next batch is exact.
            Sink sink(fx, workers);
            CHECK(run(pool, sink, Mode::Async) == 0 && sink.exact());
        }
    }
    // Invalid requests are rejected before any read.
    auto pool = fx.pool(2);
    Sink sink(fx, 2);
    Ctx ctx{&sink, 0};
    std::vector<tier::FetchSliceRequest> none{{0, &ctx, nullptr, nullptr}};
    CHECK(pool.fetch_tier2_batch_slices(none) == EINVAL);
    std::vector<tier::FetchSliceRequest> oob{{99, &ctx, nullptr, consume_chunk_sync}};
    CHECK(pool.fetch_tier2_batch_slices(oob) == EINVAL);
    CHECK(throws([&] { pool.set_slice_chunk_bytes(4096); }));
    CHECK(throws([&] { pool.set_slice_chunk_bytes(8193); }));
    CHECK(pool.slice_chunk_bytes() == 0);
}

// ---- 5. Concurrent callers ---------------------------------------------------------------------------------------
void test_concurrency(const Fixture& fx) {
    auto pool = fx.pool(4);
    std::atomic<int> bad{0};
    std::atomic<bool> stop{false};
    std::thread tuner([&] {
        const size_t sizes[] = {0, 8192, 65536, 1u << 20};
        for (size_t i = 0; !stop.load(); ++i) pool.set_slice_chunk_bytes(sizes[i % 4]);
    });
    std::vector<std::thread> callers;
    for (int t = 0; t < 4; ++t)
        callers.emplace_back([&, t] {
            for (int it = 0; it < 6; ++it) {
                Sink sink(fx, 4);
                const Mode mode = (t + it) % 2 ? Mode::Async : Mode::Sync;
                if (run(pool, sink, mode) != 0 || !sink.exact() || sink.violations.load() || !sink.idle()) ++bad;
            }
        });
    for (auto& c : callers) c.join();
    stop = true;
    tuner.join();
    CHECK(bad.load() == 0);
}

// ---- 6. Legacy whole-slice consumers ignore the chunk size -------------------------------------------------------
void test_legacy(const Fixture& fx) {
    auto pool = fx.pool(4);
    pool.set_slice_chunk_bytes(8192);
    Sink sink(fx, 4);
    CHECK(run(pool, sink, Mode::Whole) == 0);
    CHECK(sink.exact());
    CHECK(sink.calls.load() == long(3 * fx.experts.size()));
    CHECK(sink.nonzero_offsets.load() == 0);
}
}  // namespace

int main(int argc, char** argv) {
    ::unsetenv("B70_DSV41_TIER2_CHUNK_KB");
    std::string dir = argc > 1 ? argv[1] : "";
    if (dir.empty()) {
        const char* t = std::getenv("TMPDIR");
        dir = t && *t ? t : "/tmp";
    }
    test_chunk_geometry();
    test_env();
    Fixture fx(dir);
    test_delivery(fx);
    test_external_bounce(fx);
    test_errors(fx);
    test_concurrency(fx);
    test_legacy(fx);
    std::printf("%s: %ld checks, %d failures (shard dir %s, direct=%d)\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail,
                dir.c_str(), int(tier::tier2_direct_enabled()));
    return g_fail ? 1 : 0;
}
