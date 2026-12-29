// Wave-H1A Track B: checksums of model data in host RAM (include/runtime/ram_integrity.hpp). No SYCL, no GPU, no model file.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Iarcane/include -pthread
//       arcane/tests/test_ram_integrity_cpu.cpp -o /tmp/test_ram_integrity_cpu && /tmp/test_ram_integrity_cpu
//
// The expected XXH64 values are those of libxxhash 0.8.2; the ones of the sanity buffer at 0, 1, 4, 14 and 222 bytes are also in the
// self-test of the reference implementation.
#include "runtime/ram_integrity.hpp"
#include "runtime/xe2_host_cache.hpp"   // the real cache, for the glue around it

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace {
using namespace b70::ram_integrity;
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Kind = SlabMismatch::Kind;

int checks = 0, failures = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        ++checks;                                                        \
        if (!(x)) {                                                      \
            ++failures;                                                  \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x);    \
        }                                                                \
    } while (0)

template <class E, class F>
bool throws(F&& f) {
    try { f(); } catch (const E&) { return true; }
    return false;
}

constexpr uint64_t kPrime32 = 2654435761ull;

// The buffer of the reference implementation's self-test.
Bytes sanity_buffer(size_t n) {
    Bytes b(n);
    uint64_t g = kPrime32;
    for (auto& x : b) {
        x = uint8_t(g >> 56);
        g *= 11400714785074694797ull;
    }
    return b;
}

void test_xxh64_vectors() {
    const auto of = [](std::string_view s, uint64_t seed = 0) { return xxh64(s.data(), s.size(), seed); };
    CHECK(xxh64(nullptr, 0) == 0xEF46DB3751D8E999ull);
    CHECK(of("") == 0xEF46DB3751D8E999ull);
    CHECK(of("a") == 0xD24EC4F1A98C6E5Bull);
    CHECK(of("abc") == 0x44BC2CF5AD770999ull);
    CHECK(of("message digest") == 0x066ED728FCEEB3BEull);
    CHECK(of("abcdefghijklmnopqrstuvwxyz") == 0xCFE1F278FA89835Cull);
    CHECK(of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") == 0xAAA46907D3047814ull);
    CHECK(of("Nobody inspects the spammish repetition") == 0xFBCEA83C8A378BF1ull);

    struct Vector { size_t len; uint64_t seed0, seed_prime; };
    const Vector vectors[] = {
        {0, 0xEF46DB3751D8E999ull, 0xAC75FDA2929B17EFull},   {1, 0xE934A84ADB052768ull, 0x5014607643A9B4C3ull},
        {3, 0xFF7E1959CB50794Aull, 0xAA8584E83660F7D1ull},   {4, 0x9136A0DCA57457EEull, 0xCAAB286BD8E9FDB5ull},
        {7, 0x6C83909A9F01ED25ull, 0xF98D03B1AD6F9293ull},   {8, 0xCDBCF538E71D1348ull, 0xFE0C047A5353CDACull},
        {14, 0x8282DCC4994E35C8ull, 0xC3BD6BF63DEB6DF0ull},  {31, 0x299B39A290E6D783ull, 0xDA673D5FEB5C1D79ull},
        {32, 0x18B216492BB44B70ull, 0xB3F33BDF93ADE409ull},  {33, 0x55C8DC3E578F5B59ull, 0xE92C292F64BC3071ull},
        {63, 0xA9EFBE0FA0F3F4E7ull, 0x6C911FADB05B6FC2ull},  {64, 0xEF558F8ACAC2B5CDull, 0xB5EEBA99264CC44Full},
        {101, 0xA51EA2101B2D114Cull, 0x6B38A5BBBA1F049Cull}, {200, 0x4D863378A2052D65ull, 0x254AF7CA5C98A77Eull},
        {222, 0xB641AE8CB691C174ull, 0x20CB8AB7AE10C14Aull}, {2367, 0xA82418DDEC0EA581ull, 0xA36A93C18052673Aull},
    };
    const Bytes buf = sanity_buffer(2367);
    for (const Vector& v : vectors) {
        CHECK(xxh64(buf.data(), v.len) == v.seed0);
        CHECK(xxh64(buf.data(), v.len, kPrime32) == v.seed_prime);
        for (size_t shift = 1; shift < 9; ++shift) {   // an exact-size heap block: a read past the end is an ASan error
            const auto moved = std::make_unique<uint8_t[]>(shift + v.len);
            std::copy_n(buf.data(), v.len, moved.get() + shift);
            CHECK(xxh64(moved.get() + shift, v.len) == v.seed0);
        }
    }
    Bytes ramp(200);
    for (size_t i = 0; i < ramp.size(); ++i) ramp[i] = uint8_t(i);
    CHECK(xxh64(ramp.data(), ramp.size()) == 0x50DC1079B99E879Cull);
}

void test_parallel() {
    constexpr size_t kChunk = 4099;   // odd, so that most chunks start unaligned
    const Bytes data = sanity_buffer(kChunk * 37 + 5);
    for (const size_t total : {size_t(0), size_t(1), kChunk - 1, kChunk, kChunk + 1, 2 * kChunk, 16 * kChunk + 1, 17 * kChunk, data.size()}) {
        std::vector<uint64_t> want;
        for (size_t at = 0; at < total; at += kChunk) want.push_back(xxh64(data.data() + at, std::min(kChunk, total - at), 7));
        for (const size_t threads : {0, 1, 2, 3, 16, 1000}) {
            std::vector<uint64_t> got(3, 42);   // stale content must go
            hash_chunks_parallel(data.data(), total, kChunk, got, threads, 7);
            CHECK(got == want);
        }
    }
    std::vector<uint64_t> none(1);
    hash_chunks_parallel(nullptr, 0, 8, none);
    CHECK(none.empty());
    CHECK(throws<std::invalid_argument>([&] { hash_chunks_parallel(data.data(), 8, 0, none); }));
    CHECK(throws<std::invalid_argument>([&] { hash_chunks_parallel(nullptr, 8, 8, none); }));
    CHECK(chunk_count(std::numeric_limits<size_t>::max(), 2) == std::numeric_limits<size_t>::max() / 2 + 1);
    CHECK(hash_thread_count(1000, 0) >= 1 && hash_thread_count(1000, 0) <= kMaxHashThreads);
    CHECK(hash_thread_count(3, 0) <= 3 && hash_thread_count(1000, 1000) == kMaxHashThreads && hash_thread_count(0, 4) == 0);
}

void test_speed() {   // printed, not judged: it depends on the machine and on the sanitizers
    const Bytes data = sanity_buffer(size_t(100) << 20);
    std::vector<uint64_t> one, many;
    const auto run = [&](std::vector<uint64_t>& out, size_t threads) {
        const auto t0 = std::chrono::steady_clock::now();
        hash_chunks_parallel(data.data(), data.size(), size_t(1) << 20, out, threads);
        return double(data.size()) / std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    };
    const double serial = run(one, 1), parallel = run(many, 0);
    CHECK(one.size() == 100 && one == many);
    std::printf("100 MiB in 1 MiB chunks: %.1f GB/s on 1 thread, %.1f GB/s on %zu\n", serial, parallel, hash_thread_count(100, 0));
}

void test_slab_table() {
    constexpr size_t kSlab = 1000, kTotal = 7 * kSlab + 123;
    Bytes data = sanity_buffer(kTotal);
    SlabDigestTable t;
    CHECK(t.empty() && t.slab_count() == 0 && t.verify_all(nullptr, 0, 0).ok);
    CHECK(!t.verify_slab(0, data.data(), kSlab).ok);
    t.compute(data.data(), kTotal, kSlab, 0, 99);
    CHECK(!t.empty() && t.slab_count() == 8 && t.slab_len(7) == 123 && t.seed == 99);
    CHECK(t.verify_all(data.data(), kTotal, kSlab).ok);
    CHECK(format_mismatch(t.verify_all(data.data(), kTotal, kSlab)) == "ok");

    for (const size_t at : {size_t(0), kSlab - 1, kSlab, kTotal / 2, 7 * kSlab, kTotal - 1}) {
        for (const int bit : {0, 7}) {
            data[at] ^= uint8_t(1 << bit);
            const size_t idx = at / kSlab;
            const uint64_t now = xxh64(data.data() + idx * kSlab, std::min(kSlab, kTotal - idx * kSlab), 99);
            for (const size_t threads : {0, 1, 5}) {
                const SlabMismatch m = t.verify_all(data.data(), kTotal, kSlab, threads);
                CHECK(!m.ok && m.slab_idx == idx && m.byte_offset == idx * kSlab && m.kind == Kind::Digest);
                CHECK(m.expected == t.digests[idx] && m.actual == now && m.expected != m.actual);
            }
            for (size_t i = 0; i < t.slab_count(); ++i) {
                const SlabMismatch m = t.verify_slab(i, data.data() + i * kSlab, t.slab_len(i));
                CHECK(m.ok == (i != idx) && m.slab_idx == i && m.byte_offset == i * kSlab);
            }
            data[at] ^= uint8_t(1 << bit);
        }
    }
    CHECK(t.verify_all(data.data(), kTotal, kSlab).ok);

    data[6 * kSlab] ^= 1;   // two bad slabs: the first one is reported
    data[2 * kSlab] ^= 1;
    const SlabMismatch first = t.verify_all(data.data(), kTotal, kSlab);
    CHECK(first.slab_idx == 2);
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(first.expected));
    CHECK(format_mismatch(first).find("slab 2 at byte 2000") != std::string::npos && format_mismatch(first).find(hex) != std::string::npos);

    const SlabMismatch size = t.verify_all(data.data(), kTotal - 1, kSlab);
    CHECK(!size.ok && size.kind == Kind::Shape && size.expected == kTotal && size.actual == kTotal - 1);
    CHECK(!t.verify_all(data.data(), kTotal, kSlab + 1).ok);
    CHECK(!t.verify_slab(8, data.data(), kSlab).ok && !t.verify_slab(7, data.data() + 7 * kSlab, kSlab).ok);
    CHECK(!t.verify_slab(0, nullptr, kSlab).ok);
    CHECK(throws<std::invalid_argument>([&] { t.compute(data.data(), kTotal, 0); }) && t.slab_count() == 8);   // unchanged
}

void test_sidecar() {
    HostKvChecksumSidecar s(3);
    const HostKvEntryKey a("m", {1, 2, 3}), b("m", {1, 2}), c("n", {1, 2, 3}), d("m", {4});
    CHECK(a == HostKvEntryKey("m", {1, 2, 3}) && !(a == b) && !(a == c));
    std::vector<Bytes> blobs{sanity_buffer(5000), {}, sanity_buffer(77)};
    bool found = true;
    CHECK(s.verify(a, blobs, &found).ok && !found);
    s.record(a, blobs);
    CHECK(s.verify(a, blobs, &found).ok && found && s.size() == 1);
    CHECK(s.verify(c, blobs, &found).ok && !found);

    for (const auto& [blob, at] : {std::pair<size_t, size_t>{0, 0}, {0, 2500}, {0, 4999}, {2, 0}, {2, 76}}) {
        const uint64_t want = xxh64(blobs[blob].data(), blobs[blob].size());
        blobs[blob][at] ^= 0x10;
        const SlabMismatch m = s.verify(a, blobs, &found);
        CHECK(found && !m.ok && m.kind == Kind::Digest && m.slab_idx == blob && m.byte_offset == (blob == 2 ? 5000u : 0u));
        CHECK(m.expected == want && m.actual == xxh64(blobs[blob].data(), blobs[blob].size()));
        blobs[blob][at] ^= 0x10;
    }
    auto other = blobs;
    other.pop_back();
    CHECK(s.verify(a, other).kind == Kind::Shape && s.verify(a, other).expected == 3 && s.verify(a, other).actual == 2);
    other = blobs;
    other[1].push_back(0);
    CHECK(!s.verify(a, other).ok && s.verify(a, other).slab_idx == 1 && s.verify(a, other).actual == 1);

    other = blobs;
    other[0][9] ^= 1;
    s.record(a, other);   // saved again after an eviction: the new bytes count
    CHECK(s.size() == 1 && s.verify(a, other).ok && !s.verify(a, blobs).ok);
    CHECK(s.erase(a) && !s.erase(a) && s.size() == 0 && s.key_bytes() == 0);

    s.record(a, blobs);
    s.record(b, blobs);
    s.record(c, blobs);
    CHECK(s.verify(a, blobs, &found).ok && found);   // now b is the oldest
    s.record(d, blobs);
    CHECK(s.size() == 3);
    CHECK((s.verify(b, blobs, &found), !found) && (s.verify(a, blobs, &found), found) && (s.verify(d, blobs, &found), found));
    s.clear();
    CHECK(s.size() == 0 && s.key_bytes() == 0 && (s.verify(a, blobs, &found), !found));

    HostKvChecksumSidecar small(100, 4 * 10 * sizeof(int32_t));   // the tokens are bounded too
    for (int i = 0; i < 50; ++i) small.record(HostKvEntryKey("", std::vector<int32_t>(10, i)), blobs);
    CHECK(small.size() == 4 && small.key_bytes() == 160);
    small.record(HostKvEntryKey("", std::vector<int32_t>(1000, 7)), blobs);   // the newest always stays
    CHECK(small.size() == 1);

    HostKvChecksumSidecar shared(8);
    std::vector<std::thread> slots;
    std::vector<int> bad(4);
    for (int t = 0; t < 4; ++t)
        slots.emplace_back([&, t] {
            const HostKvEntryKey key("slot", {t});
            for (int i = 0; i < 200; ++i) {
                shared.record(key, blobs);
                bad[size_t(t)] += !shared.verify(key, blobs).ok;
            }
        });
    for (auto& t : slots) t.join();
    CHECK(bad == std::vector<int>(4) && shared.size() == 4);
}

// What the graphs do: insert_with_digests() after the copy from the card, hit_is_intact() before the copy back.
void test_real_cache() {
    using namespace b70;
    HostKvChecksumSidecar side;
    HostPrefixCache cache(true, 10000, 2);
    HostCacheKey key;
    key.q8_kv = true;
    const auto entry = [&](std::vector<int32_t> tokens, int32_t next, size_t bytes) {
        HostCacheEntry e;
        e.key = key;
        e.tokens = std::move(tokens);
        e.next_tok = next;
        e.rank_blobs.resize(2);
        e.rank_blobs[0].resize(bytes);   // rank 1 stays empty
        std::fill_n(e.rank_blobs[0].data(), bytes, uint8_t(e.tokens.size()));
        return e;
    };
    const auto save = [&](std::vector<int32_t> tokens, int32_t next, size_t bytes) {
        return cache.prepare_slot(key, tokens.data(), tokens.size(), bytes, next) &&
               insert_with_digests(side, cache, entry(tokens, next, bytes));
    };
    const std::vector<int32_t> p{1, 2, 3}, q{1, 2, 3, 4}, r{9, 9};
    const auto find = [&](const std::vector<int32_t>& t) { return cache.find_longest_prefix(key, t.data(), t.size(), true, true); };
    // Memory goes bad behind the cache's back.
    const auto damage = [&](const std::vector<int32_t>& t) { const_cast<uint8_t*>(find(t)->rank_blobs[0].data())[1234] ^= 4; };

    CHECK(save(p, 0, 3000) && save(q, 5, 3000) && save(r, -1, 3000));
    CHECK(cache.entry_count() == 3 && side.size() == 3);
    for (const auto* t : {&p, &q, &r}) CHECK(hit_is_intact(side, cache, *find(*t), "test", true));
    // Rejected duplicate insert must NOT clobber an existing valid sidecar digest.
    CHECK(!save(p, 0, 3000) && hit_is_intact(side, cache, *find(p), "test", true));   // already there: its digests stay
    // Null non-empty blob in record() must throw.
    {
        struct NullBlob { const uint8_t* p = nullptr; size_t n = 16; const uint8_t* data() const { return p; } size_t size() const { return n; } };
        CHECK(throws<std::invalid_argument>([&] { side.record(host_kv_key(key, {1, 2, 3}), std::vector<NullBlob>{{}}); }));
    }
    // Metadata corruption (next_tok, df2_ring_hi) must fail verification!
    {
        auto* live = const_cast<HostCacheEntry*>(find(p));
        const int32_t saved_next = live->next_tok;
        live->next_tok ^= 1;
        CHECK(throws<std::runtime_error>([&] { hit_is_intact(side, cache, *live, "test", true); }));
        CHECK(save(p, saved_next, 3000) && hit_is_intact(side, cache, *find(p), "test", true));
        auto* live2 = const_cast<HostCacheEntry*>(find(q));
        live2->df2_ring_hi = 17;
        CHECK(!hit_is_intact(side, cache, *live2, "test", false));
        CHECK(save(q, 5, 3000) && hit_is_intact(side, cache, *find(q), "test", true));
    }

    for (const auto& [tokens, next] : {std::pair{p, 0}, {q, 5}, {r, -1}}) {
        damage(tokens);
        CHECK(!hit_is_intact(side, cache, *find(tokens), "test", false));
        CHECK(cache.entry_count() == 2 && cache.evictions() == 0 && side.size() == 2);   // that one only
        const auto* now = find(tokens);
        CHECK(!now || now->tokens != tokens);
        CHECK(save(tokens, next, 3000));   // so the good copy finds room
        CHECK(hit_is_intact(side, cache, *find(tokens), "test", true) && cache.entry_count() == 3);
    }
    damage(q);
    CHECK(throws<std::runtime_error>([&] { hit_is_intact(side, cache, *find(q), "test", true); }));
    CHECK(find(q)->tokens == p && hit_is_intact(side, cache, *find(q), "test", true));   // the shorter one is still good

    // Evicted by the cache, then saved again with other bytes.
    CHECK(save({5, 5, 5, 5, 5}, 1, 9000) && cache.entry_count() == 1);
    CHECK(save(p, 0, 500) && hit_is_intact(side, cache, *find(p), "test", true));

    CHECK(!insert_with_digests(side, cache, entry({7, 7}, 1, 20000)));   // too large for the cache: no digests left behind
    const size_t before = side.size();
    CHECK(!side.erase(host_kv_key(key, {7, 7})) && side.size() == before);
    // Missing/evicted sidecar digest must fail closed (miss in normal mode, throw in strict mode).
    side.clear();
    CHECK(throws<std::runtime_error>([&] { hit_is_intact(side, cache, *find(p), "test", true); }));
    CHECK(save(p, 0, 500) && hit_is_intact(side, cache, *find(p), "test", true));
    side.clear();
    CHECK(!hit_is_intact(side, cache, *find(p), "test", false));
    CHECK(cache.entry_count() == 1);   // only p dropped; {5,5,5,5,5} stayed
    {
        const auto* now = find(p);
        CHECK(!now || now->tokens != p);
    }
    // Shortened / oversized SlabDigestTable::digests must fail cleanly.
    {
        const Bytes buf = sanity_buffer(4096);
        SlabDigestTable t;
        t.compute(buf.data(), buf.size(), 1024);
        CHECK(t.verify_all(buf.data(), buf.size(), 1024).ok);
        t.digests.pop_back();
        CHECK(!t.verify_all(buf.data(), buf.size(), 1024).ok);
        CHECK(!t.verify_slab(0, buf.data(), 1024).ok);
        t.compute(buf.data(), buf.size(), 1024);
        t.digests.push_back(0x1234);
        CHECK(!t.verify_all(buf.data(), buf.size(), 1024).ok);
        t.compute(buf.data(), buf.size(), 1024);
        const auto oob = t.verify_slab(t.slab_count(), buf.data(), 1024);
        CHECK(!oob.ok && oob.expected != oob.actual);
        const auto max_oob = t.verify_slab(std::numeric_limits<size_t>::max(), buf.data(), 1024);
        CHECK(!max_oob.ok && max_oob.expected != max_oob.actual);
        SlabDigestTable empty_t;
        const auto empty_oob = empty_t.verify_slab(0, buf.data(), 1024);
        CHECK(!empty_oob.ok && empty_oob.expected != empty_oob.actual);
        const auto empty_max = empty_t.verify_slab(std::numeric_limits<size_t>::max(), buf.data(), 1024);
        CHECK(!empty_max.ok && empty_max.expected != empty_max.actual);
    }
    // Rejected / throwing insert into a 1-entry sidecar must NOT evict the live entry's digest!
    {
        HostKvChecksumSidecar one(1);
        HostPrefixCache c1(true, 10000, 2);
        CHECK(insert_with_digests(one, c1, entry({1, 2}, 0, 3000)));
        CHECK(!insert_with_digests(one, c1, entry({3, 4}, 0, 20000)));   // oversize rejected
        CHECK(one.size() == 1 && hit_is_intact(one, c1, *c1.find_longest_prefix(key, std::vector<int32_t>{1, 2}.data(), 2, true, true), "test", true));
        struct ThrowingCache {
            bool insert(HostCacheEntry&&, size_t) { throw std::runtime_error("boom"); }
        } tc;
        CHECK(throws<std::runtime_error>([&] { insert_with_digests(one, tc, entry({5, 6}, 0, 3000)); }));
        CHECK(one.size() == 1 && hit_is_intact(one, c1, *c1.find_longest_prefix(key, std::vector<int32_t>{1, 2}.data(), 2, true, true), "test", true));
    }
    // Direct metadata flips: df2_valid_from, df2_ring_lo, and payload_bytes (must clear cache so used_bytes_ stays exact!).
    {
        HostKvChecksumSidecar s2;
        HostPrefixCache c2(true, 10000, 2);
        const std::vector<int32_t> t1{10, 11}, t2{20, 21};
        CHECK(insert_with_digests(s2, c2, entry(t1, 1, 3000)));
        CHECK(insert_with_digests(s2, c2, entry(t2, 2, 3000)));
        auto* h1 = const_cast<HostCacheEntry*>(c2.find_longest_prefix(key, t1.data(), t1.size(), true, true));
        h1->df2_valid_from = 7;
        CHECK(!hit_is_intact(s2, c2, *h1, "test", false));
        CHECK(insert_with_digests(s2, c2, entry(t1, 1, 3000)));
        h1 = const_cast<HostCacheEntry*>(c2.find_longest_prefix(key, t1.data(), t1.size(), true, true));
        h1->df2_ring_lo = 3;
        CHECK(!hit_is_intact(s2, c2, *h1, "test", false));
        CHECK(insert_with_digests(s2, c2, entry(t1, 1, 3000)));
        h1 = const_cast<HostCacheEntry*>(c2.find_longest_prefix(key, t1.data(), t1.size(), true, true));
        h1->payload_bytes = 4024;   // corrupt accounting field -> must clear BOTH structures
        CHECK(!hit_is_intact(s2, c2, *h1, "test", false));
        CHECK(c2.entry_count() == 0 && c2.used_bytes() == 0 && s2.size() == 0);
    }

    std::vector<HostCacheKey> keys(10);   // every field counts
    keys[1].quality_mode = 1; keys[2].q8_kv = true; keys[3].moe_top_k = 1; keys[4].has_df2 = true; keys[5].has_mtp = true;
    keys[6].esimd_hc_up = true; keys[7].xebit4_int8 = true; keys[8].bf16_wire = true; keys[9].decode_wire_req = 1;
    for (size_t i = 0; i < keys.size(); ++i)
        for (size_t j = 0; j < keys.size(); ++j) CHECK((host_kv_key(keys[i], p) == host_kv_key(keys[j], p)) == (i == j));
}

void write(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

void test_offline_blocks() {
    const fs::path root = fs::temp_directory_path() / ("ram_integrity_test_" + std::to_string(getpid()));
    fs::remove_all(root);
    const fs::path mem = root / "memory", cmdline = root / "cmdline";
    const auto probe = [&] { return probe_linux_offline_memory_blocks(mem.string(), cmdline.string()); };
    CHECK(!probe().available);
    fs::create_directories(mem);
    CHECK(!probe().available);

    // steve-b70s on 2026-12-29: 2 GiB blocks, 53, 54, 56 and 57 offline.
    write(mem / "block_size_bytes", "80000000\n");
    CHECK(!probe().available);   // no block at all
    for (int i = 0; i < 65; ++i)
        write(mem / ("memory" + std::to_string(i)) / "state", i == 53 || i == 54 || i == 56 || i == 57 ? "offline\n" : "online\n");
    write(mem / "auto_online_blocks", "online\n");
    write(mem / "memoryX" / "state", "offline\n");
    write(mem / "memory7b" / "state", "offline\n");
    write(cmdline, "BOOT_IMAGE=/boot/vmlinuz root=UUID=1 ro quiet xe.disable_display=1 nomemmap=1 iommu=pt\n");
    auto r = probe();
    CHECK(r.available && r.block_size_bytes == 0x80000000ull && r.online_blocks == 61);
    CHECK(r.offline_blocks == (std::vector<size_t>{53, 54, 56, 57}) && r.offline_mib == 8192 && !r.cmdline_has_badram_persistence);
    CHECK(format_blocks(r.offline_blocks) == "53,54,56,57" && format_blocks({}) == "none");

    write(mem / "block_size_bytes", "0x80000000\n");
    write(cmdline, "ro memmap=10G$0x1a80000000 quiet\n");
    r = probe();
    CHECK(r.available && r.block_size_bytes == 0x80000000ull && r.cmdline_has_badram_persistence);
    write(cmdline, "badram=0x1000,0xfffff000");
    CHECK(probe().cmdline_has_badram_persistence);
    for (const char* non_persist : {"memmap=", "memmap=exactmap", "memmap=4G@0x1000", "badram=nothex", "badram=0x1000", "badram=0x1000,0xfff,0x2000"}) {
        write(cmdline, non_persist);
        CHECK(probe().available && !probe().cmdline_has_badram_persistence);
    }
    // going-offline is valid and counted as still online; unknown state fails the scan.
    write(mem / "memory0" / "state", "going-offline\n");
    r = probe();
    CHECK(r.available && r.online_blocks == 61 && r.going_offline_blocks == 1);
    write(mem / "memory0" / "state", "mystery\n");
    CHECK(!probe().available);
    write(mem / "memory0" / "state", "online\n");
    fs::remove(cmdline);
    CHECK(probe().available && !probe().cmdline_has_badram_persistence);
    for (const char* bad : {"", "zz\n", "0\n", "80000000q\n", "80000000 extra\n", "fffffffffffffffff\n"}) {
        write(mem / "block_size_bytes", bad);
        CHECK(!probe().available);
    }
    fs::remove_all(root);

    const auto here = probe_linux_offline_memory_blocks();
    std::printf("this machine: available=%d online=%zu offline=%s (%zu MiB) persistent=%d\n", int(here.available), here.online_blocks,
                format_blocks(here.offline_blocks).c_str(), here.offline_mib, int(here.cmdline_has_badram_persistence));
}
} // namespace

int main() {
    test_xxh64_vectors();
    test_parallel();
    test_speed();
    test_slab_table();
    test_sidecar();
    test_real_cache();
    test_offline_blocks();
    std::printf("RAM_INTEGRITY_CPU_%s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures != 0;
}
