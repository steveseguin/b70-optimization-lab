// g++ -std=c++20 -Iarcane/include/runtime -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
#ifdef NDEBUG
#undef NDEBUG
#endif
#define B70_SHARED_HOST_ONLY 1
#include "../include/loaders/gguf.hpp"
#include "xe2_host_cache.hpp"
#include "../src/models/qwen4_graph.hpp"

#include <cassert>
#include <cstdio>
#include <numeric>

namespace {
using b70::QualityMode;
using b70::qwen4_wide::GdnStorage;
using b70::wide_ple::RingPolicy;

void modes() {
    constexpr auto lossless = QualityMode::Lossless;
    constexpr auto balanced = QualityMode::Balanced;
    constexpr auto speed = QualityMode::Speed;
    for (int flag : {-1, 0, 1}) {
        for (auto key : {"B70_QWEN4_GDN_STATE_F16", "B70_QWEN4_WIDE_PLE_URING"}) {
            if (flag < 0) unsetenv(key);
            else setenv(key, flag ? "1" : "0", 1);
        }
        GdnStorage storage;
        RingPolicy ring;
        for (bool ready : {false, true})
            for (bool defer : {false, true})
                for (bool vram : {false, true})
                    assert(ring.use(ready, defer, vram) == (flag && ready && defer && !vram));

        QualityMode mode = lossless;
        constexpr size_t elements = 32 * 3 * 128;
        std::vector<uint8_t> slab(elements * 4);
        for (auto next : {balanced, speed, lossless, balanced, lossless}) {
            std::fill(slab.begin(), slab.end(), 0x55);
            const bool was_half = storage.half(mode);
            const bool half = flag && next != lossless;
            const size_t live = elements * (half ? 2 : 4);
            const size_t width = storage.reset_width(mode, next);
            if (width) std::memset(slab.data(), 0, elements * width);
            mode = next;
            assert(mode == next && storage.half(mode) == half);
            for (size_t i = 0; i < slab.size(); ++i)
                assert(slab[i] == ((was_half != half && i < live) ? 0 : 0x55));
        }
    }
    for (size_t layers : {1, 2, 30})
        for (size_t slabs : {1, 2, 3, 16, 32, 64}) {
            constexpr size_t layer = 32 * 128 * 128;
            const size_t words = GdnStorage::capacity_words(layers, layer, slabs);
            const size_t full = slabs * layers * layer;
            assert(words >= full && words >= full / 2 + slabs * layer);
            if (layers >= 2) assert(words == full);
        }
}

void cache() {
    for (auto wire : {b70::DecodeWire::Auto, b70::DecodeWire::F32, b70::DecodeWire::BF16}) {
        b70::HostPrefixCache cache(true, 65536, 1);
        int32_t prompt[]{1, 2, 3};
        b70::HostCacheKey key{};
        key.quality_mode = int(QualityMode::Balanced);
        for (bool half : {false, true}) {
            key.decode_wire_req = GdnStorage::cache_wire(wire, half);
            assert(!cache.find_longest_prefix(key, prompt, 3));
            b70::HostCacheEntry entry{};
            entry.key = key;
            entry.tokens = {1, 2};
            entry.rank_blobs.resize(1);
            entry.rank_blobs[0].resize(4096 * GdnStorage::bytes(half));
            assert(cache.insert(std::move(entry)));
        }
        assert(cache.entry_count() == 2);
        for (bool half : {true, false}) {
            key.decode_wire_req = GdnStorage::cache_wire(wire, half);
            const auto* hit = cache.find_longest_prefix(key, prompt, 3);
            assert(hit && hit->payload_bytes == (half ? 8192 : 16384));
        }
    }
}

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
// Mock only the backing table and cache. Submit, reap, duplicate expansion,
// dequantization, scaling and exception handling are the production code.
struct Table {
    static constexpr int ple_head_dim = 128, bytes = 72, count = 1025;
    static constexpr uint32_t ple_table_type = b70::GGML_IQ4_NL;
    static constexpr float ple_scale = .375f;
    struct {
        bool enabled = false;
        std::array<uint8_t, bytes> raw{};
        int row = -1, hits = 0;
        bool lookup(int r, uint8_t* dst) {
            if (r != row) return false;
            std::memcpy(dst, raw.data(), bytes);
            ++hits;
            return true;
        }
        void insert(int r, const uint8_t* src) {
            row = r;
            std::memcpy(raw.data(), src, bytes);
        }
    } ple_cache;
    struct File {
        int fd = memfd_create("w25l-ple", MFD_CLOEXEC);
        ~File() { if (fd >= 0) close(fd); }
    } files[2];
    bool short_read = false;
    int fallback_reads = 0;
    std::vector<float> ple_host_buf;

    uint64_t ple_row_file_off(int row, int& idx) const {
        idx = row % 2;
        return size_t(short_read ? count : row / 2) * 4096;
    }
    const File* ple_file_for_idx(int idx) const { return &files[idx]; }
    void ple_read_row_pread(int row, uint8_t* dst) {
        if (short_read) ++fallback_reads;
        if (pread(files[row % 2].fd, dst, bytes, size_t(row / 2) * 4096) != bytes)
            throw std::runtime_error("short row");
    }
};

void reads() {
    using IO = b70::wide_ple::ReaderTypes<Table>;
    IO::PLEUringReader ring;
    static_assert(ring.MAX_PENDING == 512);
    Table t;
    assert(t.files[0].fd >= 0 && t.files[1].fd >= 0);
    assert(!ring.init(t.files[0].fd, 0, 513, Table::count));
    assert(!ring.enabled);
    if (!ring.init(t.files[0].fd, 0, Table::bytes, Table::count)) {
        std::puts("SKIPPED io_uring unavailable, disabled-reader fallback only");
        return;
    }
    for (int r = 0; r < Table::count; ++r) {
        uint8_t raw[Table::bytes];
        for (int j = 0; j < Table::bytes; j += 18) {
            raw[j] = uint8_t(r);
            raw[j+1] = 0x38;
            for (int i = 2; i < 18; ++i) raw[j+i] = uint8_t(i + j + 7*r + r/256);
        }
        int idx;
        const auto offset = t.ple_row_file_off(r, idx);
        assert(pwrite(t.files[idx].fd, raw, sizeof(raw), offset) == sizeof(raw));
    }
    for (int n : {256, 512, 513, 1024, 1025}) {
        for (bool duplicates : {false, true}) {
            std::vector<int32_t> rows(n);
            for (int i = 0; i < n; ++i) rows[i] = duplicates ? i%5 : (i*37) % Table::count;
            t.ple_host_buf.assign(n * Table::ple_head_dim, -999.f);
            IO::PleUringGuard guard{ring, true};
            ring.submit_range(&t, rows.data(), 0, n);
            assert(ring.accepted <= 512 && ring.n_dups <= 512);
            if (!duplicates) assert(ring.accepted == unsigned((n-1)%512+1));
            ring.finish_pending(&t);
            guard.disarm();
            for (int i = 0; i < n; ++i) {
                uint8_t raw[Table::bytes];
                float ref[Table::ple_head_dim];
                t.ple_read_row_pread(rows[i], raw);
                b70::dequant_row(Table::ple_table_type, raw, ref, Table::ple_head_dim);
                for (auto& x : ref) x *= Table::ple_scale;
                assert(!std::memcmp(t.ple_host_buf.data() + i*Table::ple_head_dim, ref, sizeof(ref)));
            }
        }
    }
    // Force a short completion, then hit the cached raw row twice. Both
    // outputs must be identical to the fallback after scaling.
    t.ple_cache.enabled = true;
    t.short_read = true;
    const int32_t same[]{51, 51, 51};
    ring.submit_range(&t, same, 0, 1);
    ring.finish_pending(&t);
    assert(t.fallback_reads == 1);
    t.short_read = false;
    ring.submit_range(&t, same, 1, 3);
    ring.finish_pending(&t);
    assert(t.ple_cache.hits == 2 && !ring.accepted);
    for (int i : {1, 2})
        assert(!std::memcmp(t.ple_host_buf.data(), t.ple_host_buf.data() + i*Table::ple_head_dim,
                            Table::ple_head_dim * sizeof(float)));
    t.ple_cache.enabled = false;
    std::array<int32_t, 512> rows{};
    std::iota(rows.begin(), rows.end(), 0);
    try {
        IO::PleUringGuard guard{ring, true};
        ring.submit_range(&t, rows.data(), 0, 256);
        ring.submit_range(&t, rows.data(), 256, 512);
        assert(ring.accepted == 512);
        throw std::runtime_error("abort before layer zero");
    } catch (const std::runtime_error&) {}
    assert(ring.enabled && !ring.accepted && !ring.n_pending && !ring.n_dups);
    rows.back() = Table::count;
    try {
        ring.submit_range(&t, rows.data(), 0, 512);
        assert(false);
    } catch (const std::out_of_range&) {}
    assert(!ring.enabled && !ring.n_pending);
    std::puts("PLE_URING_PASS rows=256,512,513,1024,1025 shards=2 duplicates=exact fallback=exact guard=drained");
}
#endif
} // namespace

int main() {
    modes();
    cache();
#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    reads();
#else
    std::puts("SKIPPED Linux io_uring unavailable");
#endif
    std::puts("W25L_CPU_PASS");
}
