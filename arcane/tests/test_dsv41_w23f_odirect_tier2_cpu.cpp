// Wave-23F Track A. Sector-framed O_DIRECT Tier-2 reads. No model files, GPU runtime or device allocation.
// argv: directories for the real O_DIRECT test (the harness passes one under /tmp).
#include "runtime/dsv41_expert_tier.hpp"

#include <cstdarg>
#include <cstring>
#include <iostream>
#include <set>

using namespace b70::dsv41_tier;

static int checks = 0;
#define CHECK(expr) do { \
    if (!(expr)) throw std::runtime_error("check failed at line " + std::to_string(__LINE__) + ": " #expr); \
    ++checks; \
} while (false)

template <class Error = std::exception, class Fn>
void rejects(Fn fn) {
    bool caught = false;
    try { fn(); } catch (const Error&) { caught = true; }
    CHECK(caught);
}

static constexpr size_t kA = kDirectAlign;
static_assert(framed_len({0, 4064, 32}) == 4096 && framed_len({0, 4064, 33}) == 8192);
static_assert(frame_head({0, 8192 + 511, 1}) == 511 && framed_len({0, 0, 4096}) == 4096);
static_assert(prefers_direct({0, 32, 4096}) && prefers_direct({0, 4096, 512}));
static_assert(!prefers_direct({0, 33, 4095}) && !prefers_direct({0, 0, 0}));

// Linker wraps (see the .py harness). In mock mode open() strips O_DIRECT and remembers which
// descriptors asked for it, so mock_read checks the frame contract on any filesystem.
static std::atomic<bool> counting{false}, strip_direct{true};
static std::atomic<int> allocations{0}, advice{0}, direct_opens{0};
static std::array<std::atomic<bool>, 4096> fake_direct{};

#define TRACE_ALLOC(fn, args, call) \
    extern "C" void* __real_##fn args; \
    extern "C" void* __wrap_##fn args { if (counting) ++allocations; return __real_##fn call; }
TRACE_ALLOC(_Znwm, (size_t n), (n))
TRACE_ALLOC(_Znam, (size_t n), (n))
TRACE_ALLOC(_ZnwmSt11align_val_t, (size_t n, std::align_val_t a), (n, a))
TRACE_ALLOC(_ZnamSt11align_val_t, (size_t n, std::align_val_t a), (n, a))
TRACE_ALLOC(malloc, (size_t n), (n))
TRACE_ALLOC(calloc, (size_t n, size_t len), (n, len))
TRACE_ALLOC(realloc, (void* p, size_t n), (p, n))
#undef TRACE_ALLOC

extern "C" int __real_posix_memalign(void**, size_t, size_t);
extern "C" int __wrap_posix_memalign(void** p, size_t a, size_t n) {
    if (counting) ++allocations;
    return __real_posix_memalign(p, a, n);
}

extern "C" int __real_posix_fadvise(int, off_t, off_t, int);
extern "C" int __wrap_posix_fadvise(int fd, off_t off, off_t len, int hint) {
    if (hint == POSIX_FADV_DONTNEED && len > 0 && off % 4096 == 0 && len % 4096 == 0) ++advice;
    return __real_posix_fadvise(fd, off, len, hint);
}

extern "C" int __real_open(const char*, int, ...);
extern "C" int __wrap_open(const char* path, int flags, ...) {
    const bool want_direct = (flags & O_DIRECT) != 0;
    const bool fake = want_direct && strip_direct;
    if (want_direct) ++direct_opens;
    int fd;
    if (flags & O_CREAT) {
        va_list args;
        va_start(args, flags);
        const mode_t mode = va_arg(args, mode_t);
        va_end(args);
        fd = __real_open(path, flags, mode);
    } else {
        fd = __real_open(path, fake ? flags & ~O_DIRECT : flags);
    }
    if (fd >= 0 && static_cast<size_t>(fd) < fake_direct.size()) fake_direct[size_t(fd)] = fake;
    return fd;
}

static std::atomic<int> eintr_left{0}, einval_left{0}, violations{0}, injected_einval{0};
static std::atomic<int> mock_direct{0}, mock_buffered{0}, real_direct_reads{0}, real_buffered_reads{0};
static std::atomic<size_t> chunk{0};

static bool take(std::atomic<int>& left) {
    int v = left.load();
    while (v > 0 && !left.compare_exchange_weak(v, v - 1)) {}
    return v > 0;
}

static ssize_t mock_read(int fd, void* dst, size_t len, off_t pos) {
    const bool known = fd >= 0 && static_cast<size_t>(fd) < fake_direct.size();
    if (!known || !(::fcntl(fd, F_GETFD) & FD_CLOEXEC)) ++violations;
    const bool direct = known && fake_direct[size_t(fd)];
    if (take(eintr_left)) {
        errno = EINTR;
        return -1;
    }
    if (direct) {
        // Stricter than a 512-byte device: the frame contract is 4 KiB offset, length and address.
        if ((reinterpret_cast<uintptr_t>(dst) | static_cast<uintptr_t>(pos) | len) % kA) {
            ++violations;
            errno = EINVAL;
            return -1;
        }
        if (take(einval_left)) {
            ++injected_einval;
            errno = EINVAL;
            return -1;
        }
    }
    const size_t c = chunk;
    const ssize_t n = ::pread(fd, dst, c ? std::min(len, c) : len, pos);
    if (n > 0) ++(direct ? mock_direct : mock_buffered);
    return n;
}

static ssize_t real_read(int fd, void* dst, size_t len, off_t pos) {
    const bool direct = (::fcntl(fd, F_GETFL) & O_DIRECT) != 0;
    const ssize_t n = ::pread(fd, dst, len, pos);
    if (n > 0) ++(direct ? real_direct_reads : real_buffered_reads);
    return n;
}

static constexpr std::array<size_t, 7> kHeads{0, 32, 64, 480, 511, 512, 4064};
static constexpr std::array<size_t, 5> kLens{4096, 5000, 8704, 12256, 70000};
static constexpr size_t kFileBytes = 64 * 4096 + 1234;  // EOF is not a page multiple

struct Corpus {
    std::vector<std::string> paths;
    std::vector<std::vector<uint8_t>> files;
    std::vector<ExpertDesc> experts;
    std::span<const uint8_t> slice(const WeightSlice& s) const {
        return {files.at(s.shard_idx).data() + s.file_offset, s.byte_len};
    }
};

static void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    out.close();
    CHECK(out.good());
}

static Corpus make_corpus(const std::string& dir, const std::string& prefix, size_t shards, size_t n,
                          uint32_t seed) {
    Corpus c;
    for (size_t f = 0; f < shards; ++f) {
        std::vector<uint8_t> bytes(kFileBytes);
        uint32_t x = (seed + uint32_t(f)) * 2654435761u + 1;
        for (auto& b : bytes) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            b = uint8_t(x >> 24);
        }
        c.paths.push_back(dir + "/" + prefix + std::to_string(f) + ".gguf");
        write_file(c.paths.back(), bytes);
        c.files.push_back(std::move(bytes));
    }
    for (size_t i = 0; i < n; ++i) {
        std::array<WeightSlice, 3> s{};
        for (size_t k = 0; k < 3; ++k) {
            const size_t head = kHeads[(i * 3 + k) % kHeads.size()], len = kLens[(i + 2 * k) % kLens.size()];
            s[k] = {(i + k) % shards, ((i * 5 + k * 11) % 40) * 4096 + head, len};
        }
        c.experts.push_back({0, uint32_t(i), s[0], s[1], s[2], 0});
    }
    // Two slices end exactly at EOF (heads 722 and 3426).
    if (n >= 3) {
        c.experts[1].down = {c.experts[1].down.shard_idx, kFileBytes - 8704, 8704};
        c.experts[2].gate = {c.experts[2].gate.shard_idx, kFileBytes - 5000, 5000};
    }
    return c;
}

struct Expect {
    const Corpus* corpus = nullptr;
    size_t index = 0, calls = 0;
    std::thread::id thread{};
    int result = 0;
    bool check_frames = true;

    static int spans(void* ctx, size_t id, ExpertSpans d) noexcept {
        auto& self = *static_cast<Expect*>(ctx);
        ++self.calls;
        self.thread = std::this_thread::get_id();
        if (id != self.index) return EBADMSG;
        const auto& e = self.corpus->experts[self.index];
        int rc = 0;
        auto check = [&](std::span<const uint8_t> got, const WeightSlice& s) {
            const auto want = self.corpus->slice(s);
            if (got.size() != want.size() || std::memcmp(got.data(), want.data(), want.size())) rc = EBADMSG;
            // Zero-copy: a streamed payload sits in its frame at file_offset % 4096.
            else if (self.check_frames && reinterpret_cast<uintptr_t>(got.data()) % kA != frame_head(s)) rc = EFAULT;
        };
        check(d.gate, e.gate);
        if (!rc) check(d.up, e.up);
        if (!rc) check(d.down, e.down);
        return rc ? rc : self.result;
    }

    static int contiguous(void* ctx, size_t id, std::span<const uint8_t> d) noexcept {
        auto& self = *static_cast<Expect*>(ctx);
        ++self.calls;
        self.thread = std::this_thread::get_id();
        const auto& e = self.corpus->experts[self.index];
        if (id != self.index || d.size() != e.gate.byte_len + e.up.byte_len + e.down.byte_len) return EBADMSG;
        if (self.check_frames && reinterpret_cast<uintptr_t>(d.data()) % kA) return EFAULT;
        size_t at = 0;
        for (auto s : {e.gate, e.up, e.down}) {
            const auto want = self.corpus->slice(s);
            if (std::memcmp(d.data() + at, want.data(), want.size())) return EBADMSG;
            at += want.size();
        }
        return self.result;
    }

    FetchRequest legacy() { return {index, this, contiguous}; }
    FetchRequest3 request3() { return {index, this, spans}; }
};

static std::vector<Expect> expectations(const Corpus& c) {
    std::vector<Expect> v(c.experts.size());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i].corpus = &c;
        v[i].index = i;
    }
    return v;
}

static Tier2Stats delta(const Tier2Stats& a, const Tier2Stats& b) {
    return {b.direct_reads - a.direct_reads, b.buffered_reads - a.buffered_reads, b.direct_bytes - a.direct_bytes,
            b.buffered_bytes - a.buffered_bytes, b.fallback_events - a.fallback_events};
}

static uint64_t payload_bytes(const Corpus& c) {
    uint64_t n = 0;
    for (const auto& e : c.experts) n += e.gate.byte_len + e.up.byte_len + e.down.byte_len;
    return n;
}

static void fetch_all(Dsv41TieredExpertPool& pool, std::vector<Expect>& expect) {
    for (auto& x : expect) {
        CHECK(pool.fetch_expert_sync_spans(x.request3()) == 0);
        CHECK(pool.fetch_expert_sync(x.legacy()) == 0);
    }
}

static void framing(const Corpus& c) {
    const size_t n = c.experts.size();
    const int opens = direct_opens, v0 = violations, b0 = mock_buffered;
    Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, 4, mock_read);
    CHECK(direct_opens == opens + int(c.paths.size()));
    CHECK(pool.plan().tier2_experts == n && pool.buffer_count() == 4);
    size_t bounce = 0;
    uint64_t frame_bytes = 0;
    for (const auto& e : c.experts) {
        bounce = std::max(bounce, framed_len(e.gate) + framed_len(e.up) + framed_len(e.down));
        for (auto s : {e.gate, e.up, e.down})
            frame_bytes += std::min<uint64_t>(framed_len(s), kFileBytes - (s.file_offset - frame_head(s)));
    }
    CHECK(pool.bounce_bytes() == bounce);
    auto expect = expectations(c);
    fetch_all(pool, expect);
    std::vector<FetchRequest3> spans;
    std::vector<FetchRequest> legacy;
    for (auto& x : expect) {
        spans.push_back(x.request3());
        legacy.push_back(x.legacy());
    }
    counting = true;
    for (int r = 0; r < 16; ++r) {
        CHECK(pool.fetch_tier2_batch_spans(spans) == 0);
        CHECK(pool.fetch_tier2_batch(legacy) == 0);
    }
    counting = false;
    CHECK(allocations == 0);
    std::set<std::thread::id> threads;
    for (auto& x : expect) {
        CHECK(x.calls == 34);
        threads.insert(x.thread);
    }
    CHECK(threads.size() == 4);
    const auto st = pool.tier2_stats();
    CHECK(violations == v0 && mock_buffered == b0);
    CHECK(st.buffered_reads == 0 && st.fallback_events == 0 && st.direct_reads == 34 * 3 * n);
    CHECK(st.direct_bytes == 34 * frame_bytes);
    std::cout << "framing: experts=" << n << " direct_reads=" << st.direct_reads << " direct_bytes="
              << st.direct_bytes << " payload_bytes=" << 34 * payload_bytes(c) << " buffered_reads=0 bounce="
              << bounce << '\n';

    CHECK(pool.fetch_tier2_batch_spans({}) == 0);
    FetchRequest3 bad = expect[0].request3();
    bad.consume = nullptr;
    CHECK(pool.fetch_tier2_batch_spans({&bad, 1}) == EINVAL && pool.fetch_expert_sync_spans(bad) == EINVAL);
    bad = expect[0].request3();
    bad.expert_index = n;
    CHECK(pool.fetch_tier2_batch_spans({&bad, 1}) == EINVAL && pool.fetch_expert_sync_spans(bad) == EINVAL);
    expect[3].result = ECANCELED;
    CHECK(pool.fetch_tier2_batch_spans(spans) == ECANCELED);
    CHECK(pool.fetch_tier2_batch(legacy) == ECANCELED);
    expect[3].result = 0;
    CHECK(pool.fetch_tier2_batch_spans(spans) == 0);
}

static void short_reads(const Corpus& c) {
    const size_t n = c.experts.size();
    Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, 3, mock_read);
    auto expect = expectations(c);
    std::vector<FetchRequest3> spans;
    std::vector<FetchRequest> legacy;
    for (auto& x : expect) {
        spans.push_back(x.request3());
        legacy.push_back(x.legacy());
    }
    const int v0 = violations;
    // Chunks above one page keep reads direct by restarting at the last whole page held.
    for (size_t size : {size_t{4097}, size_t{5000}, size_t{12289}}) {
        chunk = size;
        const auto before = pool.tier2_stats();
        CHECK(pool.fetch_tier2_batch_spans(spans) == 0 && pool.fetch_tier2_batch(legacy) == 0);
        const auto d = delta(before, pool.tier2_stats());
        CHECK(d.buffered_reads == 0 && d.fallback_events == 0 && d.direct_reads > 2 * 3 * n);
    }
    // Sub-page short reads cannot advance a page-aligned restart: finish buffered, still exact.
    for (size_t size : {size_t{137}, size_t{1000}, size_t{4095}}) {
        chunk = size;
        const auto before = pool.tier2_stats();
        CHECK(pool.fetch_tier2_batch_spans(spans) == 0 && pool.fetch_tier2_batch(legacy) == 0);
        const auto d = delta(before, pool.tier2_stats());
        CHECK(d.fallback_events > 0 && d.buffered_reads > 0);
    }
    chunk = 0;
    // A no-progress fallback is per read: the shards stay direct.
    eintr_left = 9;
    const auto before = pool.tier2_stats();
    CHECK(pool.fetch_tier2_batch_spans(spans) == 0 && pool.fetch_tier2_batch(legacy) == 0);
    const auto d = delta(before, pool.tier2_stats());
    CHECK(eintr_left == 0 && violations == v0);
    CHECK(d.buffered_reads == 0 && d.fallback_events == 0 && d.direct_reads == 2 * 3 * n);
    std::cout << "short reads + EINTR: fallback_events=" << pool.tier2_stats().fallback_events << '\n';
}

static void einval_fallback(const Corpus& c) {
    const size_t n = c.experts.size();
    Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, 1, mock_read);
    auto expect = expectations(c);
    const int injected = injected_einval;
    einval_left = 1;
    CHECK(pool.fetch_expert_sync(expect[0].legacy()) == 0);
    CHECK(einval_left == 0 && injected_einval == injected + 1);
    auto st = pool.tier2_stats();
    CHECK(st.fallback_events == 1 && st.buffered_reads == 1 && st.direct_reads == 2);
    const size_t shard = c.experts[0].gate.shard_idx;
    size_t on_shard = 0;
    for (const auto& e : c.experts)
        for (auto s : {e.gate, e.up, e.down}) on_shard += s.shard_idx == shard;
    const int a = advice;
    auto before = pool.tier2_stats();
    for (auto& x : expect) CHECK(pool.fetch_expert_sync_spans(x.request3()) == 0);
    auto d = delta(before, pool.tier2_stats());
    CHECK(d.fallback_events == 0 && d.buffered_reads == on_shard && d.direct_reads == 3 * n - on_shard);
    CHECK(advice - a >= int(d.buffered_reads));
    einval_left = 1000;  // every remaining shard rejects its next direct read
    before = pool.tier2_stats();
    fetch_all(pool, expect);
    einval_left = 0;
    d = delta(before, pool.tier2_stats());
    CHECK(d.fallback_events == c.paths.size() - 1);
    before = pool.tier2_stats();
    fetch_all(pool, expect);
    d = delta(before, pool.tier2_stats());
    CHECK(d.direct_reads == 0 && d.buffered_reads == 2 * 3 * n && d.fallback_events == 0);
}

static void env_toggle(const Corpus& c) {
    const size_t n = c.experts.size();
    auto expect = expectations(c);
    ::setenv("B70_DSV41_TIER2_DIRECT", "0", 1);
    int opens = direct_opens;
    {
        Dsv41TieredExpertPool off(c.experts, c.paths, 0, 0, 0, 2, mock_read);
        CHECK(direct_opens == opens);
        const int a = advice;
        fetch_all(off, expect);
        const auto st = off.tier2_stats();
        CHECK(st.direct_reads == 0 && st.buffered_reads == 2 * 3 * n && st.fallback_events == 0);
        CHECK(st.buffered_bytes == 2 * payload_bytes(c) && advice - a >= int(st.buffered_reads));
    }
    ::setenv("B70_DSV41_TIER2_DIRECT", "1", 1);
    opens = direct_opens;
    {
        Dsv41TieredExpertPool on(c.experts, c.paths, 0, 0, 0, 2, mock_read);
        CHECK(direct_opens == opens + int(c.paths.size()));
        fetch_all(on, expect);
        const auto st = on.tier2_stats();
        CHECK(st.buffered_reads == 0 && st.direct_reads == 2 * 3 * n);
    }
    for (const char* bad : {"", "2", "-1", "yes", " 1", "1 ", "on"}) {
        ::setenv("B70_DSV41_TIER2_DIRECT", bad, 1);
        rejects<std::invalid_argument>([&] { Dsv41TieredExpertPool p(c.experts, c.paths, 0, 0, 0, 1, mock_read); });
    }
    ::unsetenv("B70_DSV41_TIER2_DIRECT");
}

static void tier1_load(const Corpus& c) {
    const size_t n = c.experts.size();
    const size_t host = c.experts[0].bytes() + c.experts[1].bytes() + c.experts[2].bytes();
    const int d0 = mock_direct, b0 = mock_buffered, v0 = violations;
    Dsv41TieredExpertPool pool(c.experts, c.paths, 0, host, 0, 2, mock_read);
    CHECK(pool.plan().tier1_bytes == host && pool.plan().tier2_experts == n - 3);
    // One exact-offset aligned slice (expert 0 gate) plus eight framed ones, all direct.
    CHECK(mock_direct - d0 == 9 && mock_buffered == b0 && violations == v0);
    auto expect = expectations(c);
    for (size_t i = 0; i < 3; ++i) {
        expect[i].check_frames = false;  // Tier 1 hits are packed in host RAM
        CHECK(pool.fetch_expert_sync(expect[i].legacy()) == 0);
        CHECK(pool.fetch_expert_sync_spans(expect[i].request3()) == 0);
    }
    CHECK(mock_direct - d0 == 9 && mock_buffered == b0);
    auto r = expect[0].request3();
    CHECK(pool.fetch_tier2_batch_spans({&r, 1}) == EINVAL);
    for (size_t i = 3; i < n; ++i) CHECK(pool.fetch_expert_sync_spans(expect[i].request3()) == 0);
    const auto st = pool.tier2_stats();
    CHECK(st.buffered_reads == 0 && st.fallback_events == 0 && st.direct_reads == 9 + 3 * (n - 3));
}

static void sub_page_policy() {
    Corpus c = make_corpus(".", "subpage", 2, 1, 77);
    c.experts[0] = {0, 0, {0, 32, 8704}, {1, 3 * 4096 + 33, 4095}, {0, 5 * 4096 + 480, 5000}, 0};
    const int opens = direct_opens;
    Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, 1, mock_read);
    CHECK(direct_opens == opens + 1);  // the shard holding only a misaligned sub-page slice stays buffered
    auto expect = expectations(c);
    fetch_all(pool, expect);
    const auto st = pool.tier2_stats();
    CHECK(st.direct_reads == 4 && st.buffered_reads == 2 && st.fallback_events == 0);
}

static void truncated() {
    const Corpus c = make_corpus(".", "trunc", 3, 7, 99);
    Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, 2, mock_read);
    auto expect = expectations(c);
    const auto& s = c.experts[4].up;
    CHECK(::truncate(c.paths[s.shard_idx].c_str(), off_t(s.file_offset + 77)) == 0);
    CHECK(pool.fetch_expert_sync(expect[4].legacy()) == EIO);
    CHECK(pool.fetch_expert_sync_spans(expect[4].request3()) == EIO);
    std::vector<FetchRequest3> spans;
    for (auto& x : expect) spans.push_back(x.request3());
    CHECK(pool.fetch_tier2_batch_spans(spans) == EIO);
    CHECK(expect[4].calls == 0);
}

static void real_odirect(const std::string& dir) {
    strip_direct = false;
    const Corpus c = make_corpus(dir, "real", 2, 4, 1234);
    void* raw = nullptr;
    CHECK(::posix_memalign(&raw, kA, 2 * kA) == 0);
    std::unique_ptr<uint8_t, decltype(&std::free)> probe(static_cast<uint8_t*>(raw), &std::free);
    const int fd = ::open(c.paths[0].c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    const bool ok = fd >= 0 && ::pread(fd, probe.get(), kA, off_t(kA)) == ssize_t(kA);
    if (fd >= 0) ::close(fd);
    if (!ok) {
        std::cout << "SKIPPED real O_DIRECT in " << dir << " (filesystem rejects O_DIRECT)\n";
        strip_direct = true;
        return;
    }
    CHECK(!std::memcmp(probe.get(), c.files[0].data() + kA, kA));
    auto expect = expectations(c);
    std::vector<FetchRequest3> spans;
    std::vector<FetchRequest> legacy;
    for (auto& x : expect) {
        spans.push_back(x.request3());
        legacy.push_back(x.legacy());
    }
    const int rd = real_direct_reads, rb = real_buffered_reads;
    {
        Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, 2, real_read);
        fetch_all(pool, expect);
        CHECK(pool.fetch_tier2_batch_spans(spans) == 0 && pool.fetch_tier2_batch(legacy) == 0);
        const auto st = pool.tier2_stats();
        CHECK(st.direct_reads >= 3 && st.buffered_reads == 0 && st.fallback_events == 0);
        CHECK(real_buffered_reads == rb && real_direct_reads - rd == int(st.direct_reads));
        std::cout << "REAL O_DIRECT " << dir << ": direct_reads=" << st.direct_reads << " direct_bytes="
                  << st.direct_bytes << " payload_bytes=" << 4 * payload_bytes(c) << " buffered_reads="
                  << st.buffered_reads << " fallback_events=" << st.fallback_events << '\n';
    }
    ::setenv("B70_DSV41_TIER2_DIRECT", "0", 1);
    {
        Dsv41TieredExpertPool pool(c.experts, c.paths, 0, 0, 0, 2, real_read);
        fetch_all(pool, expect);
        const auto st = pool.tier2_stats();
        CHECK(st.direct_reads == 0 && st.buffered_reads == 2 * 3 * c.experts.size());
    }
    ::unsetenv("B70_DSV41_TIER2_DIRECT");
    strip_direct = true;
}

int main(int argc, char** argv) {
    try {
        ::unsetenv("B70_DSV41_TIER2_DIRECT");
        const Corpus c = make_corpus(".", "w23f", 3, 14, 7);
        framing(c);
        short_reads(c);
        einval_fallback(c);
        env_toggle(c);
        tier1_load(c);
        sub_page_policy();
        truncated();
        for (int i = 1; i < argc; ++i) real_odirect(argv[i]);
        std::cout << "PASS " << checks << "/" << checks << " checks\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL after " << checks << " checks: " << e.what() << '\n';
        return 1;
    }
}
