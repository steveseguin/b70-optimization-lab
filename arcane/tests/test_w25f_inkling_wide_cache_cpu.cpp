// Wave-25F. Run from the checkout root or arcane/. No SYCL or model weights needed.
#define B70_SHARED_HOST_ONLY
#include "../src/models/inkling2_wide.hpp"
#include "../src/models/inkling2_wide_cache_api.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <type_traits>

namespace {
using namespace b70;
using namespace b70::ink_wide_cache_detail;

static_assert(std::is_same_v<decltype(inkling2_supports_wide_prefix_cache), bool(const ModelGraphBase*) noexcept>);
static_assert(std::is_same_v<decltype(inkling2_restore_wide_slot_prefix),
                             bool(ModelGraphBase*, int, const int32_t*, int, int, int&, int&)>);
constexpr int ring = 1152, tail = 1040, width = 1024, stage = 2048;
constexpr size_t conv = 48 * 3 * (2 * width + 2 * 2304) * sizeof(float);
constexpr size_t budget = 448 * 1024 * 1024;
static_assert(conv == 3833856 && stage * width * sizeof(uint16_t) == 4194304);

int checks = 0;
#define CHECK(expr) do { ++checks; if (!(expr)) throw std::runtime_error("failed: " #expr); } while (false)

std::string source(const char* path) {
    auto root = std::filesystem::path(__FILE__).parent_path().parent_path();
    std::ifstream f(root / path);
    CHECK(f.good());
    return {std::istreambuf_iterator<char>(f), {}};
}

void contracts() {
    const auto wide = source("src/models/inkling2_wide.hpp");
    const auto tu = source("src/models/inkling2_tu.cpp");
    const auto cli = source("tools/b70_engine.cpp");
    CHECK(wide.find("B70_INK_WIDE_HOST_CACHE") != std::string::npos);
    CHECK(wide.find("parse_host_cache_env(1, true)") != std::string::npos);
    CHECK(wide.find("swa_snapshot_tail = window + 16") != std::string::npos);
    CHECK(wide.find("((p0 + p) % swa_relpe::RING9)") != std::string::npos);
    CHECK(wide.find("(p0 + p) &") == std::string::npos);
    CHECK(wide.find("with_host_cache_copy_batch(dc.q") != std::string::npos);
    CHECK(wide.find("size_t(n - 1), true, true") != std::string::npos);
    CHECK(wide.find("restore_wide_slot_prefix(") < wide.find("bool supports_wide_batch() const override"));
    const auto key = wide.find("HostCacheKey hc_key()");
    CHECK(key != std::string::npos);
    CHECK(wide.find("key.quality_mode = active_quality_mode()", key) < wide.find("return key;", key));
    CHECK(tu.find("#include \"inkling2_wide_cache_api.hpp\"") != std::string::npos);
    CHECK(cli.find("#include \"../src/models/inkling2_wide_cache_api.hpp\"") != std::string::npos);
    const auto cap = cli.find("auto wide_cache_ok");
    const auto native = "std::is_same_v<Engine, b70::NativeInklingEngine>";
    CHECK(cli.find(native, cap) < cli.find("b70::inkling2_supports_wide_prefix_cache", cap));
    CHECK(cli.find("b70::inkling2_supports_wide_prefix_cache", cap) < cli.find("#endif", cap));
    const auto wr = cli.find("else if (cmd == \"WR\")");
    const auto restore = cli.find("b70::inkling2_restore_wide_slot_prefix", wr);
    CHECK(cli.find(native, wr) < restore && restore < cli.find("#endif", wr));
    CHECK(cli.find("pending_tok = -1;", restore) < cli.find("@@WROK", restore));
    CHECK(enabled_by_default(nullptr) && enabled_by_default("") && enabled_by_default("ON"));
    for (const char* flag : {"0", "FaLsE", "Off", "NO"}) CHECK(!enabled_by_default(flag));
}

// Use the kernel's actual offset calculation with raw 16-bit patterns, including all half NaN payloads.
// Populate the expected layout independently so complementary pack/unpack mistakes cannot cancel out.
void round_trip(bool windowed) {
    const int pos = 6000, vld = windowed ? ring : 6144, first = windowed ? pos - tail : 0;
    std::vector<uint16_t> k(size_t(vld) * width), v(k.size()), sk(stage * width), sv(sk.size());
    std::vector<uint16_t> out_k(k.size()), out_v(k.size());
    for (int p = first; p < pos; ++p) {
        const int row = windowed ? p % ring : p;
        for (int c = 0; c < width; ++c) {
            k[row * width + c] = uint16_t(p * 1031 + c);
            v[c * vld + row] = uint16_t(p * 1031 + c + 17);
        }
    }
    for (int p0 = first; p0 < pos; p0 += stage) {
        const int n = std::min(stage, pos - p0);
        KvCopy<true, uint16_t> pack{k.data(), v.data(), sk.data(), sv.data(), width, vld, p0, windowed};
        KvCopy<false, uint16_t> unpack{out_k.data(), out_v.data(), sk.data(), sv.data(), width, vld, p0, windowed};
        for (int i = 0; i < n * width; ++i) {
            pack.copy(i);
            const int bits = (p0 + i / width) * 1031 + i % width;
            CHECK(sk[i] == uint16_t(bits) && sv[i] == uint16_t(bits + 17));
            unpack.copy(i);
        }
    }
    CHECK(out_k == k && out_v == v);
}

void wrap(int pos) {
    const int first = pos - std::min(pos, tail);
    const int read_lo = std::max(0, pos - 1023) & ~15;
    CHECK(first <= read_lo && read_lo <= std::max(0, pos - 1023));
    std::array<int, ring> owner;
    owner.fill(-1);
    for (int p = first; p < pos; ++p) {
        const int index = history_row(true, first, p - first);
        CHECK(index == p % ring && owner[index] == -1);
        owner[index] = p;
    }
    for (int p = read_lo; p < pos; ++p) CHECK(owner[p % ring] == p);
}

void sizes() {
    SnapshotHeader hdr;
    for (auto [pos, expected] : {std::pair{1600, 226656472u}, {4096, 308445400u}, {6000, 370835672u}}) {
        const size_t bytes = snapshot_layout(hdr, pos, tail, conv, width);
        CHECK(bytes == expected && bytes < budget);
        CHECK(hdr.kv_bytes == size_t(40 * tail + 8 * pos) * width * 4);
        for (int il = 0; il < 48; ++il) CHECK(hdr.keep[il] == uint32_t(il % 6 == 5 ? pos : tail));
        std::printf("pos=%d snapshot_bytes=%zu\n", pos, bytes);
    }
    CHECK(!snapshot_layout(hdr, 1024, tail, conv, SIZE_MAX / 4));
    std::vector<int32_t> ids(16384, 42);
    HostPrefixCache cache(true, budget);
    CHECK(!cache.prepare_slot({}, ids.data(), ids.size(), snapshot_layout(hdr, 16384, tail, conv, width)));
    CHECK(cache.skips_oversize() == 1 && cache.used_bytes() == 0);

    HostCacheEntry entry;
    const size_t bytes = snapshot_layout(hdr, 16, tail, conv, width);
    CHECK(bytes == sizeof(hdr) + conv + 48 * 16 * width * 4);
    entry.rank_blobs.resize(1);
    entry.rank_blobs[0].resize(bytes);
    entry.payload_bytes = bytes;
    auto* blob = entry.rank_blobs[0].data();
    std::memcpy(blob, &hdr, sizeof(hdr));
    CHECK(valid_snapshot(entry, hdr, bytes));
    for (size_t i = 0; i < sizeof(hdr); ++i) {
        blob[i] ^= 1;
        CHECK(!valid_snapshot(entry, hdr, bytes));
        blob[i] ^= 1;
    }
    --entry.payload_bytes;
    CHECK(!valid_snapshot(entry, hdr, bytes));
    entry.tokens.assign(ids.begin(), ids.begin() + 16);
    CHECK(cache.insert(std::move(entry)));
    CHECK(!cache.find_longest_prefix({}, ids.data(), 15, true, true));
    CHECK(cache.find_longest_prefix({}, ids.data(), 16, true, true));
    HostCacheKey other{};
    other.quality_mode = 1;
    CHECK(!cache.find_longest_prefix(other, ids.data(), 16, true, true));
}

void cold_slot_preserves_peer_prefix() {
    HostPrefixCache cache(true, budget);
    HostCacheKey key{};
    std::vector<int32_t> ids(2211);
    std::iota(ids.begin(), ids.end(), 1);
    // Slot 0 starts cold, before slot 1 saves the shared checkpoint.
    CHECK(!cache.find_longest_prefix(key, ids.data(), ids.size() - 1, true, true));
    constexpr size_t lcp = 1600;
    SnapshotHeader hdr;
    const size_t prefix_bytes = snapshot_layout(hdr, lcp, tail, conv, width);
    const size_t full_bytes = snapshot_layout(hdr, ids.size(), tail, conv, width);
    CHECK(full_bytes <= budget && prefix_bytes + full_bytes > budget);
    HostCacheEntry peer;
    peer.key = key;
    peer.tokens.assign(ids.begin(), ids.begin() + lcp);
    peer.rank_blobs.resize(1);
    peer.rank_blobs[0].resize(prefix_bytes);
    CHECK(cache.insert(std::move(peer)));

    // Slot 0 has no saved LCP of its own. Token 0 is a valid final prediction.
    const size_t protect = snapshot_protection(cache, key, ids, 0, 0);
    CHECK(protect == lcp);
    CHECK(!cache.prepare_slot(key, ids.data(), ids.size(), full_bytes, 0, protect));
    CHECK(cache.skips_protected() == 1 && cache.evictions() == 0);
    CHECK(cache.entry_count() == 1 && cache.used_bytes() == prefix_bytes);
    ++ids[lcp];  // A follower with a different tail can still restore the checkpoint.
    const auto* hit = cache.find_longest_prefix(key, ids.data(), ids.size() - 1, true, true);
    CHECK(hit && hit->tokens.size() == lcp && hit->next_tok == -1);

    CHECK(snapshot_protection(cache, key, ids, -1, 0) == 0);
    CHECK(snapshot_protection(cache, key, ids, 0, 128) == 128);
    ids.resize(lcp + 1);
    CHECK(snapshot_protection(cache, key, ids, 0, 0) == lcp);
    ids.resize(lcp);
    CHECK(snapshot_protection(cache, key, ids, 0, 0) == 0);
}

void checkpoints() {
    CHECK(!clear_lcp_on_pos0(true, 0));
    CHECK(clear_lcp_on_pos0(false, 0));
    CHECK(clear_lcp_on_pos0(true, 128));
    CHECK(clear_lcp_on_pos0(false, 128));
    PrefixLcpTracker tracker;
    std::vector<int32_t> prompt(256);
    std::iota(prompt.begin(), prompt.end(), 1);
    tracker.record(prompt.data(), prompt.size());
    ++prompt[160];
    const auto planned = tracker.plan_checkpoint(prompt.data(), prompt.size(), 64, 16);
    CHECK(planned == 160);
    CHECK(lcp_target(planned, 64, 256, 16, 0, 256, true) == 160);
    CHECK(lcp_target(planned, 64, 256, 16, 192, 256, true) == 192);
    CHECK(lcp_target(planned, 64, 256, 16, 128, 256, true) == 160);
    CHECK(lcp_target(planned, 64, 256, 16, 192, 256, false) == 0);
    CHECK(lcp_target(0, 64, 256, 16, 1, 256, true) == 128);
    CHECK(lcp_target(0, 64, 256, 180, 128, 256, true) == 180);
    CHECK(lcp_target(0, 64, 128, 16, 128, 256, true) == 0);
    CHECK(lcp_target(0, 64, 129, 16, 999, 256, true) == 128);
    CHECK(lcp_target(0, 64, 256, 16, 999, 192, true) == 191);
    CHECK(lcp_target(0, 64, 256, 16, 0, 256, true) == 0);
}
} // namespace

int main() {
    contracts();
    for (int pos = 0; pos <= 4096; ++pos) wrap(pos);
    for (int pos : {1023, 1024, 1040, 1151, 1152, 1153, 1600, 2048, 4096}) wrap(pos);
    round_trip(false);
    round_trip(true);
    sizes();
    cold_slot_preserves_peer_prefix();
    checkpoints();
    std::printf("W25F_INKLING_WIDE_CACHE_CPU_PASS checks=%d\n", checks);
}
