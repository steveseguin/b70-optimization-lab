// Standalone WR format and device-addressing test, no SYCL or weights.
#define B70_SHARED_HOST_ONLY
#include "../src/models/inkling2_wide.hpp"

#include <cassert>
#include <cstdio>
#include <random>

namespace {
using namespace b70;
using namespace b70::ink_wide_cache_detail;
namespace q4 = b70::swa_relpe_q4;

void formats() {
    static_assert(q4_tag == 4 && q4::side_bytes == 608);
    std::vector<uint8_t> q4_blob;
    assert(!use_q4(false, "1") && !use_q4(true, nullptr));
    for (auto raw : {"", "0", "on", "01", "1 ", "true"}) assert(!use_q4(true, raw));
#ifdef B70_XE_LPG
    bool refused = false;
    try { (void)use_q4(true, "1"); } catch (const std::invalid_argument&) { refused = true; }
    assert(refused);
#else
    assert(use_q4(true, "1"));
#endif
    // Effective KV label reported by Inkling2WideGraph::kv_fmt(), @@READY, WIDE_DECODE and --print-dispatch.
    assert(std::string(kv_fmt_name(false, false)) == "f16");
    assert(std::string(kv_fmt_name(true, false)) == "q8_0");
    assert(std::string(kv_fmt_name(true, true)) == "q4");
    assert(std::string(kv_fmt_name(false, use_q4(false, "1"))) == "f16");
    SnapshotHeader hdr;
    constexpr size_t conv = 48 * 3 * (2048 + 4608) * sizeof(float);
    for (int pos : {1, 1023, 1040, 1152, 2048, 8192, 32768}) {
        const size_t n = snapshot_layout(hdr, pos, 1040, conv, 1024, 2);
        assert(hdr.kv_format == 2 && hdr.kv_bytes == size_t(8 * pos + 40 * std::min(pos, 1040)) * 1216);
        assert(n == sizeof(hdr) + conv + hdr.kv_bytes);
    }
    for (int fmt : {-1, 3, 65538}) assert(!snapshot_layout(hdr, 17, 1040, conv, 1024, fmt));
    assert(!snapshot_layout(hdr, 17, 1040, conv, 512, 2));
    const std::vector<int32_t> ids(17, 23);
    HostPrefixCache cache(true, 32u << 20);
    for (int fmt = 0; fmt < 3; ++fmt) {
        HostCacheEntry entry;
        entry.key.q8_kv = fmt != 0;
        entry.key.quality_mode = 1 | (fmt == 2 ? q4_tag : 0);
        entry.tokens = ids;
        assert(cache_format(entry.key) == fmt);
        assert(!cache.find_longest_prefix(entry.key, ids.data(), ids.size(), true, true));
        const size_t n = snapshot_layout(hdr, 17, 1040, conv, 1024, fmt);
        entry.payload_bytes = n;
        entry.rank_blobs.resize(1);
        entry.rank_blobs[0].resize(n);
        for (int tag = 0; tag < 3; ++tag) {
            auto changed = hdr;
            changed.kv_format = uint16_t(tag);
            std::memcpy(entry.rank_blobs[0].data(), &changed, sizeof(hdr));
            assert(valid_snapshot(entry, changed, n) == (tag == fmt));
            assert(valid_snapshot(entry, hdr, n) == (tag == fmt));
        }
        std::memcpy(entry.rank_blobs[0].data(), &hdr, sizeof(hdr));
        if (fmt == 2) {
            q4_blob.resize(n);
            std::mt19937 rng(26);
            for (size_t i = sizeof(hdr); i < n; ++i) q4_blob[i] = uint8_t(rng());
            std::memcpy(q4_blob.data(), &hdr, sizeof(hdr));
            std::memcpy(entry.rank_blobs[0].data(), q4_blob.data(), n);
        }
        assert(cache.insert(std::move(entry)));
    }
    for (int fmt = 0; fmt < 3; ++fmt) {
        HostCacheKey key{};
        key.q8_kv = fmt != 0;
        key.quality_mode = 1 | (fmt == 2 ? q4_tag : 0);
        auto *p = cache.find_longest_prefix(key, ids.data(), ids.size(), true, true);
        const size_t n = snapshot_layout(hdr, 17, 1040, conv, 1024, fmt);
        assert(p && valid_snapshot(*p, hdr, n));
        if (fmt == 2) assert(n == q4_blob.size() && !std::memcmp(p->rank_blobs[0].data(), q4_blob.data(), n));
    }
}

// Pack all possible bit patterns without interpreting the scales. Check the
// physical layout independently so inverse indexing errors can't cancel.
void round_trip(bool ring, int end) {
    constexpr int slot = 1;
    const int vld = ring ? 1152 : (end + 15) & ~15, start = ring ? std::max(0, end - 1040) : 0;
    const size_t count = size_t(vld) * 8 * 19 * 2;
    std::vector<uint32_t> k(count), v(count), refk(count), refv(count);
    q4::Cache kv{k.data(), v.data(), vld, ring};
    std::mt19937 rng(25);
    for (int p0 = start; p0 < end; p0 += 2048) {
        const int rows = std::min(end - p0, 2048);
        const size_t n = rows * 8 * 19;
        std::vector<uint32_t> a(n), b(n), x(n), y(n);
        q4::Transfer<false> unpack{kv, a.data(), b.data(), slot, p0};
        q4::Transfer<true> pack{kv, x.data(), y.data(), slot, p0};
        for (size_t i = 0; i < n; ++i) {
            const int p = (p0 + int(i / 152)) % vld;
            const size_t j = (((slot * 8 + i / 19 % 8) * (vld / 16) + p / 16) * 19 + i % 19) * 16 + p % 16;
            refk[j] = a[i] = rng();
            refv[j] = b[i] = rng();
            unpack.copy(i);
        }
        for (size_t i = 0; i < n; ++i) pack.copy(i);
        assert(x == a && y == b);
    }
    assert(k == refk && v == refv);
}
} // namespace

int main() {
    formats();
    round_trip(false, 6151);
    for (int end : {1, 7, 15, 16, 128, 512, 1151, 1152, 1153, 1600, 2048, 2049, 4096, 6151})
        round_trip(true, end);
    std::puts("W25Z_INKLING_Q4_WR_OK");
}
