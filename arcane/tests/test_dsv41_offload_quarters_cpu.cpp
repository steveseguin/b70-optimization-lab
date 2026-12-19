// Verify page-aligned partial reads without a device, checkpoint or root access.
#include "dsv41_expert_tier.hpp"
#include <cassert>
#include <random>

namespace {
using namespace b70::dsv41_tier;
using Bytes = std::span<const uint8_t>;
constexpr size_t page = kDirectAlign;
std::atomic<int> inject{0};

ssize_t controlled_read(int fd, void* ptr, size_t length, off_t offset) {
    const int fail = inject.exchange(0);
    if (fail == -1) return 0;
    if (fail == -2) length = std::min(page, length);
    if (fail > 0) {
        errno = fail;
        return -1;
    }
    return ::pread(fd, ptr, length, offset);
}

struct Check {
    Bytes reference;
    WeightSlice parts[3];
    std::mutex mutex;
    bool fail = false;
    std::array<std::array<std::pair<size_t, size_t>, 4>, 3> received{};
    int counts[3]{};

    Check(Bytes data, const ExpertDesc& e) : reference(data), parts{e.gate, e.up, e.down} {}

    static int piece(void* ctx, int p, size_t offset, Bytes data) noexcept {
        auto& c = *static_cast<Check*>(ctx);
        assert(p >= 0 && p < 3);
        auto s = c.parts[p];
        assert(!data.empty() && offset < s.byte_len && data.size() <= s.byte_len - offset);
        // Independent extent check. Every internal cut must be a page boundary.
        if (offset) assert((offset + s.file_offset) % page == 0);
        assert(!std::memcmp(data.data(), c.reference.data() + s.file_offset + offset, data.size()));
        std::lock_guard lock(c.mutex);
        assert(c.counts[p] < 4);
        c.received[p][c.counts[p]++] = {offset, data.size()};
        return c.fail ? ECANCELED : 0;
    }

    static int whole(void* ctx, size_t, int p, size_t, size_t, Bytes data) noexcept {
        return piece(ctx, p, 0, data);
    }

    void finish(int expected) {
        for (int p = 0; p < 3; ++p) {
            assert(counts[p] == expected);
            auto& items = received[p];
            std::sort(items.begin(), items.begin() + expected);
            size_t have = 0;
            for (int i = 0; i < expected; ++i) {
                assert(items[i].first == have);
                have += items[i].second;
            }
            assert(have == parts[p].byte_len);
        }
    }
};

std::array<size_t, 3> lengths(const ExpertDesc& e) {
    return {e.gate.byte_len, e.up.byte_len, e.down.byte_len};
}

void exercise(const std::vector<std::string>& files, Bytes bytes, std::span<const ExpertDesc> experts,
              int workers, bool direct) {
    ::setenv("B70_DSV41_TIER2_DIRECT", direct ? "1" : "0", 1);
    Dsv41TieredExpertPool pool(experts, files, 0, 0, 0, workers, controlled_read);
    assert(pool.plan().tier2_experts == experts.size());
    const size_t allocated = pool.bounce_alloc_bytes();
    auto fetch = [&](size_t i, bool split) {
        Check dst(bytes, experts[i]);
        if (split) {
            assert(!pool.fetch_tier2_quarters({i, &dst, &Check::piece, lengths(experts[i])}));
        } else {
            const FetchSliceRequest request{i, &dst, &Check::whole};
            assert(!pool.fetch_tier2_batch_slices({&request, 1}));
        }
        dst.finish(split ? 4 : 1);
    };
    for (size_t i = 0; i + 1 < experts.size(); ++i) {
        auto a = pool.tier2_stats();
        fetch(i, false);
        auto b = pool.tier2_stats();
        fetch(i, true);
        auto c = pool.tier2_stats();
        assert(b.direct_bytes - a.direct_bytes == c.direct_bytes - b.direct_bytes);
        assert(b.buffered_bytes - a.buffered_bytes == c.buffered_bytes - b.buffered_bytes);
        assert((c.direct_reads + c.buffered_reads) - (b.direct_reads + b.buffered_reads) == 12);
        if (!direct) assert(!c.direct_bytes);
    }
    assert(pool.fetch_tier2_quarters({experts.size(), nullptr, &Check::piece, lengths(experts[0])}) == EINVAL);
    assert(pool.fetch_tier2_quarters({experts.size() - 1, nullptr, &Check::piece, lengths(experts.back())}) == EINVAL);
    assert(pool.fetch_tier2_quarters({0, nullptr, nullptr, lengths(experts[0])}) == EINVAL);
    // A short descriptor would leave stale bytes in the staging bank. Reject
    // mismatched extents in either direction before dispatching a single read.
    const auto before = pool.tier2_stats();
    for (size_t part = 0; part < 3; ++part) {
        auto bad = lengths(experts[0]);
        --bad[part];
        assert(pool.fetch_tier2_quarters({0, nullptr, &Check::piece, bad}) == EINVAL);
        bad[part] += 2;
        assert(pool.fetch_tier2_quarters({0, nullptr, &Check::piece, bad}) == EINVAL);
    }
    assert(pool.tier2_stats().direct_reads == before.direct_reads);
    assert(pool.tier2_stats().buffered_reads == before.buffered_reads);
    for (int reason : {EIO, -1, ECANCELED, EINTR, -2}) {
        Check dst(bytes, experts[0]);
        dst.fail = (reason == ECANCELED);
        if (!dst.fail) inject = reason;
        int rc = pool.fetch_tier2_quarters({0, &dst, &Check::piece, lengths(experts[0])});
        assert(!inject);
        if (reason == EINTR || reason == -2) {
            assert(!rc);
            dst.finish(4);
        } else {
            assert(rc == (dst.fail ? ECANCELED : EIO));
        }
        fetch(0, false);
        fetch(0, true);
    }
    // Two callers share one serialized pool. Each has a different destination
    // and worker lifetime, and alternates the new and existing APIs.
    auto submit = [&](int n) {
        for (int i = 0; i < 12; ++i) fetch(size_t(n + i), (i + n) & 1);
    };
    {
        std::jthread t(submit, 1);
        submit(0);
    }
    assert(allocated == pool.bounce_alloc_bytes());
    auto stats = pool.tier2_stats();
    std::printf("workers=%d direct=%d direct_bytes=%zu buffered_bytes=%zu fallback=%zu\n", workers,
                int(direct), size_t(stats.direct_bytes), size_t(stats.buffered_bytes), size_t(stats.fallback_events));
    if (direct && !stats.direct_bytes) std::puts("SKIPPED local O_DIRECT unsupported, buffered path verified");
}
}  // namespace

int main(int argc, char** argv) {
    assert(argc == 2);
    std::vector<std::string> paths{argv[1]};
    std::vector<uint8_t> bytes(192 * page + 197);
    std::mt19937 rng(1214);
    for (auto& ch : bytes) ch = uint8_t(rng());
    int fd = ::open(argv[1], O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(fd >= 0 && ::write(fd, bytes.data(), bytes.size()) == ssize_t(bytes.size()));
    assert(!::close(fd));
    std::vector<ExpertDesc> experts;
    for (uint32_t i = 0; i < 35; ++i) {
        auto s = [&](size_t part) -> WeightSlice {
            size_t length = 8 * page + (i ? rng() % (44 * page) : 0);
            size_t start = part * 64 * page + (i ? rng() % (10 * page) : 0);
            if (i == 1) start = (part * 64 + 1) * page - 1;
            if (i == 2 && part == 2) start = bytes.size() - length;
            return {0, start, length};
        };
        experts.push_back({0, i, s(0), s(1), s(2)});
    }
    experts.back().gate.byte_len = 8 * page - 1;
    for (int n : {1, 4})
        for (bool flag : {false, true})
            exercise(paths, bytes, experts, n, flag);
    for (bool host : {false, true}) {
        auto one = std::span<const ExpertDesc>(experts).first(1);
        Dsv41TieredExpertPool pool(one, paths, host ? 0 : bytes.size(), host ? bytes.size() : 0, 0);
        assert(pool.fetch_tier2_quarters({0, nullptr, &Check::piece, lengths(experts[0])}) == EINVAL);
    }
    assert(!::unlink(argv[1]));
    std::puts("PASS quarter reads, byte extents, EOF, contention, error recovery");
}
