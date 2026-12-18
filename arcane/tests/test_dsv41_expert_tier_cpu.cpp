// Wave-22T Track B. No model files, GPU runtime or device allocation.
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

static std::atomic<bool> counting{false};
static std::atomic<int> allocations{0}, advice{0};

#ifdef B70_TIER_TEST_WRAP
static std::atomic<bool> reject_direct_open{false};
static std::atomic<bool> replace_between_opens{false};
static std::atomic<int> rejected_opens{0}, atomic_renames{0}, rename_failures{0};
// Observe all threads, including the very first batch. Linker wraps leave ASan's allocator intact.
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
    const bool rename_race = replace_between_opens && !std::strcmp(path, "rename.gguf");
    if (reject_direct_open && (flags & O_DIRECT)) {
        ++rejected_opens;
        errno = EINVAL;
        return -1;
    }
    // Keep the second open deterministic even on a filesystem without O_DIRECT.
    if (rename_race && (flags & O_DIRECT)) {
        const int fd = __real_open(path, flags & ~O_DIRECT);
        replace_between_opens = false;
        return fd;
    }
    int fd;
    if (flags & O_CREAT) {
        va_list args;
        va_start(args, flags);
        mode_t mode = va_arg(args, mode_t);
        va_end(args);
        fd = __real_open(path, flags, mode);
    } else {
        fd = __real_open(path, flags);
    }
    // The buffered descriptor now names the old inode; the pathname names the new one.
    if (fd >= 0 && rename_race) {
        if (::rename("rename-new.gguf", "rename.gguf") != 0) ++rename_failures;
        else ++atomic_renames;
    }
    return fd;
}
#endif

static void planner() {
    ::unsetenv("B70_MOE_HOST_GB");
    const MemInfoSnapshot small{31 * kGiB / 2, 12 * kGiB}, large{128 * kGiB, 112 * kGiB};
    const uint64_t need = 100 * kGiB;
    CHECK(plan_tier1_host_bytes(need, small) == 2 * kGiB);
    CHECK(plan_tier1_host_bytes(need, {small.total_bytes, 4 * kGiB}) == 0);
    CHECK(plan_tier1_host_bytes(need, {small.total_bytes, 6 * kGiB}) == 4 * kGiB / 5);
    CHECK(plan_tier1_host_bytes(need, {24 * kGiB, 22 * kGiB}) == 2 * kGiB);
    CHECK(plan_tier1_host_bytes(need, {24 * kGiB + 1, 22 * kGiB}) == 6 * kGiB);
    CHECK(plan_tier1_host_bytes(need, large) == 96 * kGiB);
    CHECK(plan_tier1_host_bytes(78 * kGiB, large) == 78 * kGiB);
    CHECK(plan_tier1_host_bytes(need, {large.total_bytes, 15 * kGiB}) == 0);
    CHECK(plan_tier1_host_bytes(0, small) == 0);
    CHECK(plan_tier1_host_bytes(need, large, "0") == 0);
    CHECK(plan_tier1_host_bytes(need, small, "5") == 5 * kGiB);
    CHECK(plan_tier1_host_bytes(17, small, "1") == 17);
    ::setenv("B70_MOE_HOST_GB", "3", 1);
    CHECK(plan_tier1_host_bytes(need, large) == 3 * kGiB);
    CHECK(plan_tier1_host_bytes(need, large, "auto") == 96 * kGiB);
    CHECK(plan_tier1_host_bytes(need, large, "7") == 7 * kGiB);
    const char* args[]{"worker", "--moe-host-gb", "9", "--other"};
    const char* off[]{"--moe-host-gb=0"};
    const char* missing[]{"--moe-host-gb"};
    CHECK(plan_tier1_host_bytes(need, large, moe_host_gb_arg(args)) == 9 * kGiB);
    CHECK(plan_tier1_host_bytes(need, large, moe_host_gb_arg(off)) == 0);
    rejects<std::invalid_argument>([&] { moe_host_gb_arg(missing); });
    for (auto bad : {"", "-1", "+1", "1G", " 1", "abc", "1.2", "17179869184", "18446744073709551616"})
        rejects<std::invalid_argument>([&] { plan_tier1_host_bytes(need, large, bad); });
    ::setenv("B70_MOE_HOST_GB", "-1", 1);
    rejects<std::invalid_argument>([&] { plan_tier1_host_bytes(need, small); });
    ::unsetenv("B70_MOE_HOST_GB");
    CHECK(MemInfoSnapshot::read().total_bytes > 0);
    CHECK(plan_tier1_host_bytes(need, "0") == 0);
    std::ofstream("mem") << "Other: 1\nMemAvailable: 22 kB\nMemTotal: 42 kB\n";
    auto m = MemInfoSnapshot::read("mem");
    CHECK(m.total_bytes == 42 * 1024 && m.available_bytes == 22 * 1024);
    for (auto bad : {"MemTotal: 1 kB", "MemTotal: 9 GB", "MemTotal: 18446744073709551615 kB"}) {
        std::ofstream("mem") << bad;
        rejects([&] { MemInfoSnapshot::read("mem"); });
    }
}

static ExpertDesc expert(uint32_t id, size_t bytes, uint32_t hotness = 0) {
    return {id / 384, id % 384, {0, 4096, bytes}, {1, 8192, bytes}, {0, 16384, bytes}, hotness};
}

static void partition() {
    using enum TierKind;
    // 40 layers of 64 local experts on each rank. Exact fit at the budget boundary.
    std::vector<ExpertDesc> local;
    for (uint32_t l = 0; l < 40; ++l)
        for (uint32_t e = 0; e < 64; ++e) local.push_back(expert(l * 384 + 320 + e, 3u << 20));
    const size_t total = local.size() * local[0].bytes();
    Dsv41TieredExpertPool full(local, {}, total, 2 * kGiB, 8);
    const auto& fit = full.plan();
    CHECK(fit.probation_slots == 0 && fit.tier1_bytes == 0 && fit.tier2_experts == 0);
    CHECK(fit.tier0_bytes == total && full.buffer_count() == 0);
    CHECK(std::all_of(fit.placement.begin(), fit.placement.end(), [](auto p) { return p.tier == Tier0Vram; }));
    CHECK(full.fetch_expert_sync({0, nullptr, nullptr}) == 0);
    CHECK(plan_tiers({}, 0, 0, 2).probation_slots == 0);

    std::vector<ExpertDesc> mixed{expert(5, 2048), expert(0, 4096), expert(384, 1024),
                                  expert(7, 2048, 9), expert(9, 4096, 2), expert(4, 1024)};
    const size_t unit = 3 * 1024;
    auto p = plan_tiers(mixed, 10 * unit, 5 * unit, 1);
    CHECK(p.probation_slots == 1 && p.max_expert_bytes == 4 * unit);
    CHECK(p.placement[3].tier == Tier0Vram && p.placement[3].byte_offset == 0);
    CHECK(p.placement[4].tier == Tier0Vram && p.placement[4].byte_offset == 2 * unit);
    CHECK(p.placement[1].tier == Tier1HostRam && p.placement[5].tier == Tier1HostRam);
    CHECK(p.placement[0].tier == Tier2Nvme && p.placement[2].tier == Tier2Nvme);
    CHECK(p.tier0_bytes == 6 * unit && p.tier1_bytes == 5 * unit && p.tier2_experts == 2);
    for (size_t v = 4; v <= 15; ++v) {
        for (size_t h = 0; h <= 14; ++h) {
            auto q = plan_tiers(mixed, v * unit, h * unit, 1);
            std::set<std::pair<uint32_t, uint32_t>> seen;
            std::set<size_t> spans[2];
            size_t streamed = 0;
            CHECK(q.placement.size() == mixed.size());
            for (size_t i = 0; i < mixed.size(); ++i) {
                auto x = q.placement[i];
                CHECK(seen.emplace(mixed[i].layer, mixed[i].global_expert_id).second);
                if (x.tier == Tier2Nvme) {
                    ++streamed;
                    continue;
                }
                auto& occupied = spans[x.tier == Tier1HostRam];
                for (size_t b = 0; b < mixed[i].bytes(); b += unit)
                    CHECK(occupied.insert(x.byte_offset + b).second);
            }
            CHECK(seen.size() == mixed.size() && streamed == q.tier2_experts);
            CHECK(spans[0].size() * unit == q.tier0_bytes && spans[1].size() * unit == q.tier1_bytes);
            CHECK(q.tier0_bytes + q.probation_slots * q.max_expert_bytes <= v * unit && q.tier1_bytes <= h * unit);
        }
    }
    CHECK(is_sector_aligned({0, 512, 2048}) && !is_sector_aligned({0, 1, 4096}));
    CHECK(!is_sector_aligned({1, 0, 513}) && !is_sector_aligned({1, 0, 0}));
    rejects<std::invalid_argument>([&] { plan_tiers(mixed, unit, 0, SIZE_MAX); });
    mixed.push_back(mixed[0]);
    rejects<std::invalid_argument>([&] { plan_tiers(mixed, 0, 0, 0); });
    mixed.pop_back();
    mixed[0].down.file_offset = UINT64_MAX - 1;
    rejects<std::invalid_argument>([&] { plan_tiers(mixed, 0, 0, 0); });
    mixed[0] = expert(5, 0);
    rejects<std::invalid_argument>([&] { plan_tiers(mixed, 0, 0, 0); });
}

static std::atomic<int> direct_reads{0}, buffered_reads{0}, bad_flags{0}, invalid_direct{0}, callbacks{0};
static std::atomic<bool> interrupt_once{false}, partial_once{false}, einval_once{false};

static ssize_t instrumented_read(int fd, void* dst, size_t len, off_t pos) {
    if (!(::fcntl(fd, F_GETFD) & FD_CLOEXEC)) ++bad_flags;
    const bool direct = (::fcntl(fd, F_GETFL) & O_DIRECT) != 0;
    if (interrupt_once.exchange(false)) {
        errno = EINTR;
        return -1;
    }
    if (direct && einval_once.exchange(false)) {
        ++invalid_direct;
        errno = EINVAL;
        return -1;
    }
    ssize_t n = ::pread(fd, dst, len, pos);
    if (n > 0) {
        if (direct) ++direct_reads;
        else ++buffered_reads;
        // Model a non-sector short read, even on filesystems that normally return a full block.
        if (n > 137 && partial_once.exchange(false)) {
            std::memset(static_cast<uint8_t*>(dst) + 137, 0, n - 137);
            return 137;
        }
    }
    return n;
}

struct Oracle {
    std::vector<uint8_t> bytes;
    size_t index, alignment = 4096, calls = 0;
    std::thread::id thread{};
    int result = 0;

    static int compare(void* ctx, size_t id, std::span<const uint8_t> data) noexcept {
        ++callbacks;
        auto& self = *static_cast<Oracle*>(ctx);
        ++self.calls;
        self.thread = std::this_thread::get_id();
        if (id != self.index || data.size() != self.bytes.size() ||
            reinterpret_cast<uintptr_t>(data.data()) % self.alignment ||
            std::memcmp(data.data(), self.bytes.data(), data.size())) return EBADMSG;
        return self.result;
    }
    FetchRequest request() { return {index, this, compare}; }
};

static void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    out.close();
    CHECK(out.good());
}

static void streaming() {
    std::vector<std::string> paths{"a.gguf", "b.gguf", "c.gguf"};
    std::vector<std::vector<uint8_t>> files;
    for (size_t shard = 0; shard < paths.size(); ++shard) {
        auto& f = files.emplace_back(128 * 1024);
        for (size_t i = 0; i < f.size(); ++i)
            f[i] = uint8_t((i * 37 + (i >> 8) * 17 + shard * 59) % 251);
        std::memcpy(f.data(), "GGUF", 4);
        write_file(paths[shard], f);
    }

    std::vector<ExpertDesc> experts;
    std::vector<Oracle> expected;
    for (size_t i = 0; i < 7; ++i) {
        auto e = expert(i, i % 2 ? 4096 : 2048);
        e.gate.file_offset += i * 16384;
        e.up.file_offset += i * 16384;
        e.down.file_offset += i * 16384;
        if (i == 4) {
            e.up.shard_idx = 2;
            ++e.up.file_offset;
            --e.up.byte_len;
        }
        experts.push_back(e);
        Oracle o{{}, i};
        if (i == 0) o.alignment = 2u << 20;
        if (i == 1) o.alignment = 512;
        for (auto s : {e.gate, e.up, e.down}) {
            auto first = files.at(s.shard_idx).begin() + s.file_offset;
            o.bytes.insert(o.bytes.end(), first, first + s.byte_len);
        }
        expected.push_back(std::move(o));
    }

    // Determine direct support independently. Never let an accidental all-buffered reader pass here.
    alignas(4096) uint8_t probe[4096];
    int fd = ::open(paths[0].c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    bool supported = fd >= 0 && ::pread(fd, probe, sizeof(probe), 4096) == 4096 &&
                     ::pread(fd, probe + 2048, 2048, 8192) == 2048;
    if (fd >= 0) ::close(fd);
#ifdef B70_TIER_TEST_WRAP
    // Replace the pathname atomically after the buffered open but before the direct open.
    write_file("rename.gguf", files[0]);
    write_file("rename-new.gguf", files[1]);
    auto race_expert = expert(0, 4096);
    race_expert.up.shard_idx = 0;
    const std::vector<ExpertDesc> race_experts{race_expert};
    const std::vector<std::string> race_paths{"rename.gguf"};
    const int reads_before_race = direct_reads + buffered_reads;
    callbacks = 0;
    replace_between_opens = true;
    rejects<std::runtime_error>([&] {
        Dsv41TieredExpertPool changed(race_experts, race_paths, 0, 0, 0, 1, instrumented_read);
    });
    CHECK(!replace_between_opens && atomic_renames == 1 && rename_failures == 0);
    CHECK(callbacks == 0 && direct_reads + buffered_reads == reads_before_race);
#endif
    const size_t ram = experts[0].bytes() + experts[1].bytes();
    interrupt_once = partial_once = true;
    Dsv41TieredExpertPool pool(experts, paths, 0, ram, 0, 3, instrumented_read);
    CHECK(!interrupt_once && !partial_once && buffered_reads > 0);
    CHECK(pool.buffer_count() == 3 && pool.plan().tier1_bytes == ram && pool.plan().tier2_experts == 5);
    int prior = direct_reads + buffered_reads;
    counting = true;
    CHECK(pool.fetch_expert_sync(expected[0].request()) == 0);
    CHECK(pool.fetch_expert_sync(expected[1].request()) == 0);
    counting = false;
    CHECK(direct_reads + buffered_reads == prior);
    const int direct_before = direct_reads;
    interrupt_once = partial_once = true;
    counting = true;
    CHECK(pool.fetch_expert_sync(expected[2].request()) == 0);
    CHECK(pool.fetch_expert_sync(expected[3].request()) == 0);
    counting = false;
    CHECK(!interrupt_once && !partial_once);
    CHECK(!supported || direct_reads > direct_before);
    const int advised_before = advice;
    CHECK(pool.fetch_expert_sync(expected[4].request()) == 0);
#ifdef B70_TIER_TEST_WRAP
    CHECK(advice > advised_before);
#else
    (void)advised_before;
#endif
    std::array<FetchRequest, 5> batch{};
    for (size_t i = 0; i < batch.size(); ++i) batch[i] = expected[i + 2].request();
    counting = true;
    for (int i = 0; i < 32; ++i) CHECK(pool.fetch_tier2_batch(batch) == 0);
    counting = false;
    CHECK(allocations == 0 && bad_flags == 0);
    CHECK(expected[2].calls == 33 && expected[6].calls == 32);
    CHECK(expected[2].thread != expected[3].thread && expected[3].thread != expected[4].thread &&
          expected[2].thread != expected[4].thread);
    CHECK(pool.fetch_tier2_batch({}) == 0);
    CHECK(pool.fetch_tier2_batch(std::span(batch).first(1)) == 0);
    CHECK(pool.fetch_expert_sync({9, nullptr, nullptr}) == EINVAL);
    CHECK(pool.fetch_expert_sync({3, nullptr, nullptr}) == EINVAL);
    auto wrong = expected[0].request();
    CHECK(pool.fetch_tier2_batch({&wrong, 1}) == EINVAL);
    expected[3].result = ECANCELED;
    CHECK(pool.fetch_tier2_batch(batch) == ECANCELED);
    expected[3].result = 0;
    CHECK(pool.fetch_tier2_batch(batch) == 0);

    // Reject direct reads on one shard. The other aligned shard must keep streaming directly.
    invalid_direct = 0;
    einval_once = true;
    CHECK(pool.fetch_expert_sync(expected[3].request()) == 0);
    einval_once = false;
    int d = direct_reads, b = buffered_reads;
    CHECK(pool.fetch_expert_sync(expected[3].request()) == 0);
    CHECK(!supported || (invalid_direct == 1 && direct_reads == d + 1 && buffered_reads == b + 2));

#ifdef B70_TIER_TEST_WRAP
    reject_direct_open = true;
    Dsv41TieredExpertPool fallback(experts, paths, 0, 0, 0, 1, instrumented_read);
    reject_direct_open = false;
    CHECK(rejected_opens == 2);  // c.gguf is known unaligned before opening
    d = direct_reads;
    int a = advice;
    CHECK(fallback.fetch_tier2_batch(batch) == 0);
    CHECK(direct_reads == d && advice >= a + 15);
#endif
    Dsv41TieredExpertPool all_host(experts, paths, 0, SIZE_MAX, 0, 0, instrumented_read);
    CHECK(all_host.buffer_count() == 0 && all_host.plan().tier2_experts == 0);
    b = buffered_reads;
    d = direct_reads;
    for (auto& o : expected) {
        o.alignment = 1;
        CHECK(all_host.fetch_expert_sync(o.request()) == 0);
    }
    CHECK(buffered_reads == b && direct_reads == d);
    rejects<std::invalid_argument>([&] { Dsv41TieredExpertPool bad(experts, {}, 0, 0, 0); });
    rejects<std::invalid_argument>([&] { Dsv41TieredExpertPool bad(experts, paths, 0, 0, 0, 0); });
    CHECK(::truncate(paths[1].c_str(), experts[6].up.file_offset + 77) == 0);
    const size_t calls = expected[6].calls;
    CHECK(pool.fetch_expert_sync(expected[6].request()) == EIO);
    CHECK(pool.fetch_tier2_batch(batch) == EIO);
    CHECK(expected[6].calls == calls);
    CHECK(pool.fetch_tier2_batch(std::span(batch).first(4)) == 0);
    rejects<std::runtime_error>([&] { Dsv41TieredExpertPool bad(experts, paths, 0, SIZE_MAX, 0); });
    std::cout << "O_DIRECT=" << (supported ? "supported" : "unavailable") << " direct_reads=" << direct_reads
              << " buffered_reads=" << buffered_reads << " DONTNEED=" << advice
              << " hot_allocations=" << allocations << '\n';
}

static void profile() {
    XehProfile p(3, 384, 0xfedcba9876543210ULL);
    for (size_t i = 0; i < p.scores.size(); ++i) p.scores[i] = uint32_t(i * 71);
    p.save("hot.xeh");
    auto q = XehProfile::load("hot.xeh");
    CHECK(q.n_layers == 3 && q.n_experts == 384 && q.model_id_hash == p.model_id_hash);
    CHECK(q.scores == p.scores && q.score(1, 383) == p.scores[767]);
    rejects<std::out_of_range>([&] { q.score(0, 384); });
    // A reader of the old inode keeps the old bytes when the pathname is replaced.
    std::ifstream old("hot.xeh", std::ios::binary);
    p.scores[0] = UINT32_MAX;
    p.save("hot.xeh");
    CHECK(XehProfile::load("hot.xeh").score(0, 0) == UINT32_MAX);
    std::vector<uint8_t> raw(std::istreambuf_iterator<char>(old), {});
    CHECK(raw.size() == 24 + q.scores.size() * 4 + 4 && !std::memcmp(raw.data(), "XEH1", 4));
    CHECK(raw[24] == 0);
    for (size_t i : std::array<size_t, 7>{0, 4, 8, 16, 24, 253, raw.size() - 1}) {
        auto broken = raw;
        broken.at(i) ^= 0xff;
        write_file("bad.xeh", broken);
        rejects([] { XehProfile::load("bad.xeh"); });
    }
    for (size_t size : std::array<size_t, 5>{0, 18, 24, raw.size() - 1, raw.size() + 1}) {
        auto broken = raw;
        broken.resize(size);
        write_file("bad.xeh", broken);
        rejects([] { XehProfile::load("bad.xeh"); });
    }
    std::memset(raw.data() + 8, 0xff, 8);
    write_file("bad.xeh", raw);
    rejects<std::invalid_argument>([] { XehProfile::load("bad.xeh"); });
    rejects<std::invalid_argument>([] { XehProfile empty(0, 1, 0); });
    p.scores.pop_back();
    rejects<std::invalid_argument>([&] { p.save("hot.xeh"); });
    CHECK(XehProfile::load("hot.xeh").score(0, 0) == UINT32_MAX);
    rejects<std::runtime_error>([&] { q.save("missing/subdir/hot.xeh"); });
    std::array ranked{expert(0, 512, q.score(0, 0)), expert(1, 512, q.score(0, 1))};
    CHECK(plan_tiers(ranked, 1536, 0, 0).placement[1].tier == TierKind::Tier0Vram);
}

static void promotion() {
    using enum TierKind;
    ::unsetenv("B70_MOE_DEC_PROMOTE");
    CHECK(dec_promote_threshold() == 1);   // Wave-23J default: the first staged hit promotes
    {
        DecayedLfuTracker instant(1, 8, 1);
        CHECK(!instant.should_promote(0, 3, Tier1HostRam));
        instant.observe_hits(0, 3);
        CHECK(instant.should_promote(0, 3, Tier1HostRam) && instant.should_promote(0, 3, Tier2Nvme) &&
              !instant.should_promote(0, 3, Tier0Vram));
        CHECK(instant.assign_slot(0, 3) == 0 && !instant.should_promote(0, 3, Tier1HostRam));
    }
    // Multi-hit decay and promotion with an explicit threshold of 4 (independent of the environment).
    DecayedLfuTracker lfu(2, 384, 2, 4u);
    lfu.observe_hits(0, 7, 3);
    CHECK(!lfu.should_promote(0, 7, Tier1HostRam));
    lfu.observe_hits(0, 7);
    CHECK(lfu.should_promote(0, 7, Tier1HostRam) && !lfu.should_promote(0, 7, Tier0Vram));
    CHECK(lfu.assign_slot(0, 7) == 0 && !lfu.should_promote(0, 7, Tier1HostRam));
    CHECK(lfu.score(1, 7) == 0 && lfu.slot_for(1, 7) == DecayedLfuTracker::no_slot);
    lfu.observe_hits(1, 7, 4);
    CHECK(lfu.should_promote(1, 7, Tier2Nvme) && lfu.assign_slot(1, 7) == 1);
    CHECK(lfu.victim_slot() == 0);
    lfu.observe_hits(0, 7);
    lfu.observe_hits(1, 5, 7);
    lfu.decay_half();
    CHECK(lfu.score(0, 7) == 2 && lfu.score(1, 5) == 3 && !lfu.should_promote(1, 5, Tier2Nvme));
    lfu.observe_hits(1, 5);
    CHECK(lfu.should_promote(1, 5, Tier2Nvme) && lfu.victim_slot() == 1);
    CHECK(lfu.assign_slot(1, 5) == 1 && lfu.slot_for(1, 7) == DecayedLfuTracker::no_slot);
    CHECK(lfu.slot_for(0, 7) == 0 && lfu.assign_slot(1, 5) == 1);
    lfu.snapshot(42).save("decode.xeh");
    auto saved = XehProfile::load("decode.xeh", 42);
    CHECK(saved.score(1, 5) == 4 && saved.score(1, 7) == 2 && saved.score(0, 7) == 2);
    rejects<std::runtime_error>([] { XehProfile::load("decode.xeh", 43); });
    lfu.invalidate(1);
    CHECK(lfu.victim_slot() == 1 && lfu.should_promote(1, 5, Tier2Nvme));
    lfu.observe_hits(0, 7, UINT32_MAX);
    CHECK(lfu.score(0, 7) == UINT32_MAX);
    DecayedLfuTracker none(1, 1, 0);
    none.observe_hits(0, 0, 10);
    CHECK(!none.should_promote(0, 0, Tier1HostRam) && none.assign_slot(0, 0) == DecayedLfuTracker::no_slot);
    ::setenv("B70_MOE_DEC_PROMOTE", "4", 1);
    {
        DecayedLfuTracker env4(1, 8, 1);   // the default argument reads the override
        env4.observe_hits(0, 2, 3);
        CHECK(!env4.should_promote(0, 2, Tier1HostRam));
        env4.observe_hits(0, 2);
        CHECK(env4.should_promote(0, 2, Tier1HostRam));
    }
    ::setenv("B70_MOE_DEC_PROMOTE", "8", 1);
    CHECK(dec_promote_threshold() == 8);
    ::setenv("B70_MOE_DEC_PROMOTE", "-4", 1);
    rejects<std::invalid_argument>([] { dec_promote_threshold(); });
    ::unsetenv("B70_MOE_DEC_PROMOTE");
}

int main() {
    try {
        planner();
        partition();
        streaming();
        profile();
        promotion();
        std::cout << "PASS " << checks << "/" << checks << " checks\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL after " << checks << " checks: " << e.what() << '\n';
        return 1;
    }
}
