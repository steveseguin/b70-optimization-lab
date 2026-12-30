// Wave CP (W75M5M-Host): CPU unit & concurrency stress tests for MiniCpmOSliceCache.
// Pure host C++20 (zero SYCL, zero GPU).
//
// Compile & run (Linux GCC/Clang ASan+UBSan -Werror):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -fsanitize=address,undefined -fno-sanitize-recover=all
//       -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_minicpmo_slice_cache_cpu.cpp -o /tmp/wave_cp_cache/test_minicpmo_slice_cache_cpu
//   /tmp/wave_cp_cache/test_minicpmo_slice_cache_cpu

#include "minicpmo_slice_cache.hpp"

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace sc = b70::minicpmo_slice_cache;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* file, int line, const char* expr) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expr);
    }
}

#define CHECK(cond) check_impl(static_cast<bool>(cond), __FILE__, __LINE__, #cond)

sc::Digest make_digest(uint8_t seed) {
    sc::Digest d{};
    for (size_t i = 0; i < d.size(); ++i) {
        d[i] = static_cast<uint8_t>((seed * 37u + i * 17u + 0x5au) & 0xffu);
    }
    return d;
}

sc::SliceCacheKey make_base_key(uint64_t session_id = 42u) {
    sc::SliceCacheKey k{};
    k.pixel_sha256 = make_digest(1);
    k.width = 448;
    k.height = 448;
    k.slice_kind = sc::SliceKind::Refined;
    k.model_weights_sha256 = make_digest(2);
    k.vision_weights_sha256 = make_digest(3);
    k.precision_mode = sc::PrecisionMode::Lossless;
    k.fast_fp16 = false;
    k.proj_dim = 16;
    k.session_id = session_id;
    return k;
}

sc::SliceCachePayload make_payload(int32_t gx, int32_t gy, uint32_t proj_dim, uint32_t tag) {
    sc::SliceCachePayload p{};
    p.grid_x = gx;
    p.grid_y = gy;
    p.n_tokens = gx * gy;
    const size_t n = static_cast<size_t>(p.n_tokens) * static_cast<size_t>(proj_dim);
    p.embd.resize(n);
    for (size_t i = 0; i < n; ++i) {
        p.embd[i] = static_cast<float>(tag) * 100.0f + static_cast<float>(i) * 0.25f - 1.5f;
    }
    return p;
}

bool payloads_bit_equal(const sc::SliceCachePayload& a, const sc::SliceCachePayload& b) {
    if (a.grid_x != b.grid_x || a.grid_y != b.grid_y || a.n_tokens != b.n_tokens) {
        return false;
    }
    if (a.embd.size() != b.embd.size()) {
        return false;
    }
    if (a.embd.empty()) {
        return true;
    }
    return std::memcmp(a.embd.data(), b.embd.data(), a.embd.size() * sizeof(float)) == 0;
}

// 1. Default-OFF disabled bypass (lookup/put return Disabled, 0 entries stored).
void test_default_off_disabled_bypass() {
    sc::SliceCacheConfig default_cfg{};
    CHECK(default_cfg.enabled == false);
    CHECK(default_cfg.max_bytes == 64u * 1024u * 1024u);
    CHECK(default_cfg.max_entries == 512u);

    sc::MiniCpmOSliceCache cache; // Default-constructed -> OFF
    CHECK(cache.enabled() == false);

    const sc::SliceCacheKey key = make_base_key(7);
    const sc::SliceCachePayload payload = make_payload(8, 8, key.proj_dim, 1);
    sc::SliceCachePayload out{};

    CHECK(cache.put(key, payload) == sc::CacheStatus::Disabled);
    CHECK(cache.lookup(key, out) == sc::CacheStatus::Disabled);
    CHECK(out.embd.empty());

    // Even stateless HTTP key or invalid key returns Disabled first when cache is OFF.
    sc::SliceCacheKey stateless = key;
    stateless.session_id = 0;
    CHECK(cache.put(stateless, payload) == sc::CacheStatus::Disabled);
    CHECK(cache.lookup(stateless, out) == sc::CacheStatus::Disabled);

    const sc::SliceCacheStats st = cache.stats();
    CHECK(st.enabled == false);
    CHECK(st.disabled_bypasses == 4u);
    CHECK(st.entry_count == 0u);
    CHECK(st.current_bytes == 0u);
    CHECK(st.hits == 0u);
    CHECK(st.misses == 0u);
    CHECK(st.evictions == 0u);
    CHECK(st.stateless_http_rejections == 0u);
    CHECK(st.invalid_rejections == 0u);
}

// 2. SHA-NI vs scalar compute_slice_pixel_sha256 bit-exact parity on a 448x448x3 (602,112 B) slice buffer.
void test_sha256_shani_vs_scalar_parity() {
    // Known FIPS 180-4 vectors (empty & "abc").
    const sc::Digest empty_hw = sc::compute_slice_pixel_sha256(nullptr, 0, false);
    const sc::Digest empty_sc = sc::compute_slice_pixel_sha256(nullptr, 0, true);
    CHECK(empty_hw == empty_sc);
    CHECK(b70::pckpt::hex(empty_hw.data(), empty_hw.size()) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const char abc[] = "abc";
    const sc::Digest abc_hw = sc::compute_slice_pixel_sha256(abc, 3, false);
    const sc::Digest abc_sc = sc::compute_slice_pixel_sha256(abc, 3, true);
    CHECK(abc_hw == abc_sc);
    CHECK(b70::pckpt::hex(abc_hw.data(), abc_hw.size()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // Full post-resize 448x448x3 RGB slice buffer = 602,112 bytes.
    constexpr size_t kSliceBytes = size_t{448} * 448u * 3u;
    CHECK(kSliceBytes == 602112u);
    std::vector<uint8_t> rgb(kSliceBytes);
    for (size_t i = 0; i < kSliceBytes; ++i) {
        rgb[i] = static_cast<uint8_t>(((i * 131u) ^ (i >> 7) ^ 0xa5u) & 0xffu);
    }

    const sc::Digest d_hw = sc::compute_slice_pixel_sha256(rgb.data(), rgb.size(), false);
    const sc::Digest d_sc = sc::compute_slice_pixel_sha256(rgb.data(), rgb.size(), true);
    CHECK(d_hw == d_sc);

    // 1-bit flip in the middle of the 602,112-byte slice changes the digest (both paths agree).
    rgb[kSliceBytes / 2] ^= 0x01u;
    const sc::Digest d_flip_hw = sc::compute_slice_pixel_sha256(rgb.data(), rgb.size(), false);
    const sc::Digest d_flip_sc = sc::compute_slice_pixel_sha256(rgb.data(), rgb.size(), true);
    CHECK(d_flip_hw == d_flip_sc);
    CHECK(d_flip_hw != d_hw);
}

// 3. Exact hit vs miss on EVERY composite key field.
void test_composite_key_sensitivity() {
    sc::SliceCacheConfig cfg{};
    cfg.enabled = true;
    sc::MiniCpmOSliceCache cache(cfg);

    // Build real post-resize pixel buffer for exact 1-bit pixel flip test.
    std::vector<uint8_t> pixels(448u * 448u * 3u, 0x3cu);
    for (size_t i = 0; i < pixels.size(); i += 17) {
        pixels[i] = static_cast<uint8_t>((i * 29u) & 0xffu);
    }

    sc::SliceCacheKey base = make_base_key(1001u);
    base.pixel_sha256 = sc::compute_slice_pixel_sha256(pixels.data(), pixels.size());
    const sc::SliceCachePayload expected = make_payload(8, 8, base.proj_dim, 9);

    CHECK(cache.put(base, expected) == sc::CacheStatus::Stored);

    // Exact match hits.
    sc::SliceCachePayload got{};
    CHECK(cache.lookup(base, got) == sc::CacheStatus::Hit);
    CHECK(payloads_bit_equal(got, expected));

    auto expect_miss = [&](const sc::SliceCacheKey& mutated) {
        sc::SliceCachePayload tmp{};
        CHECK(!(mutated == base));
        CHECK(cache.lookup(mutated, tmp) == sc::CacheStatus::Miss);
    };

    // (a) 1-bit pixel flip -> pixel_sha256 changes -> Miss.
    {
        std::vector<uint8_t> flipped = pixels;
        flipped[12345] ^= 0x80u;
        sc::SliceCacheKey k = base;
        k.pixel_sha256 = sc::compute_slice_pixel_sha256(flipped.data(), flipped.size());
        expect_miss(k);
    }
    // (b) width change -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.width = 504;
        expect_miss(k);
    }
    // (c) height change -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.height = 392;
        expect_miss(k);
    }
    // (d) SliceKind Overview vs Refined -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.slice_kind = sc::SliceKind::Overview;
        expect_miss(k);
    }
    // (e) model_weights_sha256 change -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.model_weights_sha256[31] ^= 0x01u;
        expect_miss(k);
    }
    // (f) vision_weights_sha256 change -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.vision_weights_sha256[0] ^= 0x01u;
        expect_miss(k);
    }
    // (g) PrecisionMode Lossless vs Balanced vs Speed -> Miss.
    {
        sc::SliceCacheKey k1 = base;
        k1.precision_mode = sc::PrecisionMode::Balanced;
        expect_miss(k1);

        sc::SliceCacheKey k2 = base;
        k2.precision_mode = sc::PrecisionMode::Speed;
        expect_miss(k2);
    }
    // (h) fast_fp16 flip -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.fast_fp16 = true;
        expect_miss(k);
    }
    // (i) proj_dim change -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.proj_dim = 32;
        expect_miss(k);
    }
    // (j) Cross-session session_id isolation -> Miss.
    {
        sc::SliceCacheKey k = base;
        k.session_id = 1002u;
        expect_miss(k);
    }

    // Storing same slice under another session_id succeeds independently without colliding.
    {
        sc::SliceCacheKey other_session = base;
        other_session.session_id = 1002u;
        const sc::SliceCachePayload p2 = make_payload(8, 8, other_session.proj_dim, 77);
        CHECK(cache.put(other_session, p2) == sc::CacheStatus::Stored);

        sc::SliceCachePayload out1{}, out2{};
        CHECK(cache.lookup(base, out1) == sc::CacheStatus::Hit);
        CHECK(cache.lookup(other_session, out2) == sc::CacheStatus::Hit);
        CHECK(payloads_bit_equal(out1, expected));
        CHECK(payloads_bit_equal(out2, p2));
        CHECK(!payloads_bit_equal(out1, out2));
    }

    const sc::SliceCacheStats st = cache.stats();
    CHECK(st.hits == 3u);
    CHECK(st.misses == 11u);
    CHECK(st.entry_count == 2u);
}

// 4. Stateless HTTP fail-closed rejection (session_id == 0 on both lookup and put).
void test_stateless_http_fail_closed() {
    sc::SliceCacheConfig cfg{};
    cfg.enabled = true;
    sc::MiniCpmOSliceCache cache(cfg);

    sc::SliceCacheKey stateless = make_base_key(0u);
    const sc::SliceCachePayload payload = make_payload(4, 4, stateless.proj_dim, 1);
    sc::SliceCachePayload out{};

    CHECK(cache.put(stateless, payload) == sc::CacheStatus::StatelessHttpRejected);
    CHECK(cache.lookup(stateless, out) == sc::CacheStatus::StatelessHttpRejected);
    CHECK(out.embd.empty());

    // Even if key geometry is also invalid, session_id == 0 is refused fail-closed first.
    sc::SliceCacheKey stateless_zero_dims = stateless;
    stateless_zero_dims.width = 0;
    CHECK(cache.put(stateless_zero_dims, payload) == sc::CacheStatus::StatelessHttpRejected);
    CHECK(cache.lookup(stateless_zero_dims, out) == sc::CacheStatus::StatelessHttpRejected);

    const sc::SliceCacheStats st = cache.stats();
    CHECK(st.stateless_http_rejections == 4u);
    CHECK(st.entry_count == 0u);
    CHECK(st.current_bytes == 0u);
    CHECK(st.hits == 0u);
    CHECK(st.misses == 0u);
}

// 5. Strict bounded LRU eviction (max_entries & max_bytes), recency promotion, oversize rejection,
//    invalidate_session, clear, invalid key/payload rejection, and #790 FrameCacheAccounting.
void test_lru_bounds_invalidation_validation_and_scope_honesty() {
    // (a) max_entries eviction + O(1) recency promotion on lookup hit.
    {
        sc::SliceCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_entries = 3u;
        cfg.max_bytes = 1024u * 1024u;
        sc::MiniCpmOSliceCache cache(cfg);

        sc::SliceCacheKey k1 = make_base_key(10); k1.pixel_sha256 = make_digest(11);
        sc::SliceCacheKey k2 = make_base_key(10); k2.pixel_sha256 = make_digest(12);
        sc::SliceCacheKey k3 = make_base_key(10); k3.pixel_sha256 = make_digest(13);
        sc::SliceCacheKey k4 = make_base_key(10); k4.pixel_sha256 = make_digest(14);

        const auto p1 = make_payload(2, 2, k1.proj_dim, 1);
        const auto p2 = make_payload(2, 2, k2.proj_dim, 2);
        const auto p3 = make_payload(2, 2, k3.proj_dim, 3);
        const auto p4 = make_payload(2, 2, k4.proj_dim, 4);

        CHECK(cache.put(k1, p1) == sc::CacheStatus::Stored);
        CHECK(cache.put(k2, p2) == sc::CacheStatus::Stored);
        CHECK(cache.put(k3, p3) == sc::CacheStatus::Stored);

        // Promote k1 to MRU; now LRU order (MRU -> LRU) is [k1, k3, k2].
        sc::SliceCachePayload out{};
        CHECK(cache.lookup(k1, out) == sc::CacheStatus::Hit);
        CHECK(payloads_bit_equal(out, p1));

        // Inserting k4 must evict k2 (NOT k1!).
        CHECK(cache.put(k4, p4) == sc::CacheStatus::Stored);
        CHECK(cache.lookup(k2, out) == sc::CacheStatus::Miss);
        CHECK(cache.lookup(k1, out) == sc::CacheStatus::Hit);
        CHECK(cache.lookup(k3, out) == sc::CacheStatus::Hit);
        CHECK(cache.lookup(k4, out) == sc::CacheStatus::Hit);

        const auto st = cache.stats();
        CHECK(st.entry_count == 3u);
        CHECK(st.peak_entries == 3u);
        CHECK(st.evictions == 1u);
    }

    // (b) max_bytes eviction + oversize rejection preserving existing valid entries + in-place update.
    {
        // Each 2x2x16 float payload = 64 floats = 256 bytes.
        const size_t unit_bytes = size_t{2} * 2u * 16u * sizeof(float);
        CHECK(unit_bytes == 256u);

        sc::SliceCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_entries = 100u;
        cfg.max_bytes = 2u * unit_bytes; // Exactly 2 entries (512 bytes)
        sc::MiniCpmOSliceCache cache(cfg);

        sc::SliceCacheKey k1 = make_base_key(20); k1.pixel_sha256 = make_digest(21);
        sc::SliceCacheKey k2 = make_base_key(20); k2.pixel_sha256 = make_digest(22);
        sc::SliceCacheKey k3 = make_base_key(20); k3.pixel_sha256 = make_digest(23);
        sc::SliceCacheKey k_big = make_base_key(20); k_big.pixel_sha256 = make_digest(24);

        const auto p1 = make_payload(2, 2, k1.proj_dim, 1);
        const auto p2 = make_payload(2, 2, k2.proj_dim, 2);
        const auto p3 = make_payload(2, 2, k3.proj_dim, 3);
        // Oversize: 4x4x16 floats = 1024 bytes > 512 bytes max_bytes.
        const auto p_big = make_payload(4, 4, k_big.proj_dim, 99);
        CHECK(p_big.byte_size() == 1024u);

        CHECK(cache.put(k1, p1) == sc::CacheStatus::Stored);
        CHECK(cache.put(k2, p2) == sc::CacheStatus::Stored);
        CHECK(cache.stats().current_bytes == 512u);

        // Oversize entry MUST be rejected WITHOUT evicting k1 or k2.
        CHECK(cache.put(k_big, p_big) == sc::CacheStatus::OversizeRejected);
        sc::SliceCachePayload out{};
        CHECK(cache.stats().entry_count == 2u);
        CHECK(cache.stats().current_bytes == 512u);
        CHECK(cache.stats().oversize_rejections == 1u);
        CHECK(cache.stats().evictions == 0u);
        CHECK(cache.lookup(k1, out) == sc::CacheStatus::Hit);
        CHECK(cache.lookup(k2, out) == sc::CacheStatus::Hit);

        // Now MRU -> LRU is [k2, k1]. Inserting k3 evicts k1 by byte cap.
        CHECK(cache.put(k3, p3) == sc::CacheStatus::Stored);
        CHECK(cache.stats().current_bytes == 512u);
        CHECK(cache.stats().peak_bytes == 512u);
        CHECK(cache.stats().entry_count == 2u);
        CHECK(cache.stats().evictions == 1u);
        CHECK(cache.lookup(k1, out) == sc::CacheStatus::Miss);
        CHECK(cache.lookup(k2, out) == sc::CacheStatus::Hit);
        CHECK(cache.lookup(k3, out) == sc::CacheStatus::Hit);

        // In-place update of k2 with a larger (512 B) payload evicts k3 cleanly without evicting k2.
        const auto p2_large = make_payload(4, 2, k2.proj_dim, 222);
        CHECK(p2_large.byte_size() == 512u);
        CHECK(cache.put(k2, p2_large) == sc::CacheStatus::Stored);
        CHECK(cache.stats().entry_count == 1u);
        CHECK(cache.stats().current_bytes == 512u);
        CHECK(cache.stats().evictions == 2u);
        CHECK(cache.lookup(k3, out) == sc::CacheStatus::Miss);
        CHECK(cache.lookup(k2, out) == sc::CacheStatus::Hit);
        CHECK(payloads_bit_equal(out, p2_large));
    }

    // (c) Zero-cap config rejects cleanly without crashing or looping.
    {
        sc::SliceCacheConfig zero_entries_cfg{};
        zero_entries_cfg.enabled = true;
        zero_entries_cfg.max_entries = 0u;
        zero_entries_cfg.max_bytes = 4096u;
        sc::MiniCpmOSliceCache c0(zero_entries_cfg);
        const auto k = make_base_key(55);
        CHECK(c0.put(k, make_payload(1, 1, k.proj_dim, 1)) == sc::CacheStatus::OversizeRejected);
        CHECK(c0.stats().entry_count == 0u);
    }

    // (d) invalidate_session(sid) removes only that session and leaves others intact; clear() resets all.
    {
        sc::SliceCacheConfig cfg{};
        cfg.enabled = true;
        sc::MiniCpmOSliceCache cache(cfg);

        sc::SliceCacheKey a1 = make_base_key(101); a1.pixel_sha256 = make_digest(31);
        sc::SliceCacheKey a2 = make_base_key(101); a2.pixel_sha256 = make_digest(32);
        sc::SliceCacheKey b1 = make_base_key(202); b1.pixel_sha256 = make_digest(31);

        const auto p = make_payload(2, 2, a1.proj_dim, 5);
        const size_t entry_b = p.byte_size();
        CHECK(cache.put(a1, p) == sc::CacheStatus::Stored);
        CHECK(cache.put(a2, p) == sc::CacheStatus::Stored);
        CHECK(cache.put(b1, p) == sc::CacheStatus::Stored);
        CHECK(cache.stats().entry_count == 3u);
        CHECK(cache.stats().current_bytes == 3u * entry_b);

        CHECK(cache.invalidate_session(0u) == 0u);
        CHECK(cache.invalidate_session(999u) == 0u);
        CHECK(cache.invalidate_session(101u) == 2u);
        CHECK(cache.stats().entry_count == 1u);
        CHECK(cache.stats().current_bytes == entry_b);

        sc::SliceCachePayload out{};
        CHECK(cache.lookup(a1, out) == sc::CacheStatus::Miss);
        CHECK(cache.lookup(a2, out) == sc::CacheStatus::Miss);
        CHECK(cache.lookup(b1, out) == sc::CacheStatus::Hit);
        CHECK(payloads_bit_equal(out, p));

        CHECK(cache.clear() == 1u);
        CHECK(cache.clear() == 0u);
        CHECK(cache.stats().entry_count == 0u);
        CHECK(cache.stats().current_bytes == 0u);
        CHECK(cache.lookup(b1, out) == sc::CacheStatus::Miss);
    }

    // (e) Invalid key and invalid payload rejections.
    {
        sc::SliceCacheConfig cfg{};
        cfg.enabled = true;
        sc::MiniCpmOSliceCache cache(cfg);
        sc::SliceCachePayload out{};

        sc::SliceCacheKey bad_w = make_base_key(303); bad_w.width = 0;
        sc::SliceCacheKey bad_h = make_base_key(303); bad_h.height = 0;
        sc::SliceCacheKey bad_d = make_base_key(303); bad_d.proj_dim = 0;
        const auto good_p = make_payload(2, 2, 16, 1);

        CHECK(cache.lookup(bad_w, out) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.lookup(bad_h, out) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.lookup(bad_d, out) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(bad_w, good_p) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(bad_h, good_p) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(bad_d, good_p) == sc::CacheStatus::InvalidKeyOrPayload);

        const sc::SliceCacheKey good_k = make_base_key(303);
        // Zero/negative grid or n_tokens.
        sc::SliceCachePayload bad_gx = good_p; bad_gx.grid_x = 0;
        sc::SliceCachePayload bad_gy = good_p; bad_gy.grid_y = -1;
        sc::SliceCachePayload bad_nt = good_p; bad_nt.n_tokens = 0;
        // grid_x * grid_y != n_tokens.
        sc::SliceCachePayload bad_grid_prod = good_p; bad_grid_prod.grid_x = 3; // 3*2 != 4
        // embd.size() != n_tokens * proj_dim.
        sc::SliceCachePayload bad_embd_len = good_p; bad_embd_len.embd.pop_back();
        // int32 overflow in grid_x * grid_y vs n_tokens.
        sc::SliceCachePayload bad_grid_ovf{};
        bad_grid_ovf.grid_x = 50000;
        bad_grid_ovf.grid_y = 50000;
        bad_grid_ovf.n_tokens = 1;

        CHECK(cache.put(good_k, bad_gx) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(good_k, bad_gy) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(good_k, bad_nt) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(good_k, bad_grid_prod) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(good_k, bad_embd_len) == sc::CacheStatus::InvalidKeyOrPayload);
        CHECK(cache.put(good_k, bad_grid_ovf) == sc::CacheStatus::InvalidKeyOrPayload);

        CHECK(cache.stats().invalid_rejections == 12u);
        CHECK(cache.stats().entry_count == 0u);
    }

    // (f) #790 FrameCacheAccounting scope honesty labels.
    {
        sc::FrameCacheAccounting off_acc{};
        off_acc.total_slices = 6;
        off_acc.cached_slices = 0;
        off_acc.freshly_encoded_slices = 6;
        off_acc.cache_enabled = false;
        CHECK(off_acc.is_fresh_full_detail() == true);
        CHECK(std::string(off_acc.scope_label()) == "fresh_full_detail");

        // Cache enabled, 0 cached slices (cold) -> MUST NOT claim fresh_full_detail!
        sc::FrameCacheAccounting cold_acc{};
        cold_acc.total_slices = 6;
        cold_acc.cached_slices = 0;
        cold_acc.freshly_encoded_slices = 6;
        cold_acc.cache_enabled = true;
        CHECK(cold_acc.is_fresh_full_detail() == false);
        CHECK(std::string(cold_acc.scope_label()) == "exact_slice_cache_lossless_cold");

        // Cache enabled, >= 1 cached slice -> exact_slice_cache_lossless, never fresh_full_detail.
        sc::FrameCacheAccounting warm_acc{};
        warm_acc.total_slices = 6;
        warm_acc.cached_slices = 4;
        warm_acc.freshly_encoded_slices = 2;
        warm_acc.cache_enabled = true;
        CHECK(warm_acc.is_fresh_full_detail() == false);
        CHECK(std::string(warm_acc.scope_label()) == "exact_slice_cache_lossless");
    }
}

// 6. Bit-exact memcmp float payload roundtrip (-0.0f, +0.0f, subnormals, distinct IEEE-754 bit patterns).
void test_bit_exact_float_roundtrip() {
    sc::SliceCacheConfig cfg{};
    cfg.enabled = true;
    sc::MiniCpmOSliceCache cache(cfg);

    sc::SliceCacheKey key = make_base_key(777u);
    key.proj_dim = 16u;

    // 1 token x 16 floats covering tricky IEEE-754 bit patterns.
    const uint32_t bit_patterns[16] = {
        0x00000000u, // +0.0f
        0x80000000u, // -0.0f
        0x00000001u, // smallest positive subnormal
        0x80000001u, // smallest negative subnormal
        0x007fffffu, // largest positive subnormal
        0x807fffffu, // largest negative subnormal
        0x00800000u, // smallest positive normal
        0x7f7fffffu, // FLT_MAX
        0xff7fffffu, // -FLT_MAX
        0x7f800000u, // +Inf
        0xff800000u, // -Inf
        0x3f800000u, // +1.0f
        0xbf800000u, // -1.0f
        0x7fc00001u, // quiet NaN payload A
        0x7fc12345u, // quiet NaN payload B
        0xffc54321u, // negative quiet NaN payload C
    };

    sc::SliceCachePayload payload{};
    payload.grid_x = 1;
    payload.grid_y = 1;
    payload.n_tokens = 1;
    payload.embd.resize(16);
    for (size_t i = 0; i < 16; ++i) {
        payload.embd[i] = std::bit_cast<float>(bit_patterns[i]);
    }

    CHECK(cache.put(key, payload) == sc::CacheStatus::Stored);

    sc::SliceCachePayload out{};
    CHECK(cache.lookup(key, out) == sc::CacheStatus::Hit);
    CHECK(out.grid_x == 1 && out.grid_y == 1 && out.n_tokens == 1);
    CHECK(out.embd.size() == 16u);
    CHECK(std::memcmp(out.embd.data(), payload.embd.data(), 16u * sizeof(float)) == 0);
    for (size_t i = 0; i < 16; ++i) {
        CHECK(std::bit_cast<uint32_t>(out.embd[i]) == bit_patterns[i]);
    }
    // Verify +0.0f and -0.0f bit distinction survived intact.
    CHECK(std::bit_cast<uint32_t>(out.embd[0]) == 0x00000000u);
    CHECK(std::bit_cast<uint32_t>(out.embd[1]) == 0x80000000u);
}

// 7. Multi-threaded concurrent lookup/put/invalidate_session/stats stress test (TSan race freedom).
void test_multithreaded_stress() {
    sc::SliceCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_entries = 64u;
    cfg.max_bytes = 64u * 256u; // 16 KiB cap (each payload is 256 B)
    sc::MiniCpmOSliceCache cache(cfg);

    constexpr int kWorkers = 6;
    constexpr int kIters = 400;
    std::atomic<int> bad_payloads{0};
    std::atomic<int> bad_statuses{0};

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(kWorkers) + 2u);

    for (int t = 0; t < kWorkers; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kIters; ++i) {
                const uint64_t sid = static_cast<uint64_t>((t % 4) + 1);
                const uint32_t slot = static_cast<uint32_t>((i + t * 7) % 96);

                sc::SliceCacheKey k = make_base_key(sid);
                k.pixel_sha256 = make_digest(static_cast<uint8_t>(slot));
                k.slice_kind = (slot & 1u) ? sc::SliceKind::Overview : sc::SliceKind::Refined;

                const auto expected = make_payload(2, 2, k.proj_dim, static_cast<uint32_t>(sid * 1000u + slot));

                if ((i & 3) == 0) {
                    const sc::CacheStatus ps = cache.put(k, expected);
                    if (ps != sc::CacheStatus::Stored) {
                        bad_statuses.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    sc::SliceCachePayload out{};
                    const sc::CacheStatus ls = cache.lookup(k, out);
                    if (ls == sc::CacheStatus::Hit) {
                        if (!payloads_bit_equal(out, expected)) {
                            bad_payloads.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else if (ls != sc::CacheStatus::Miss) {
                        bad_statuses.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                // Periodically probe stateless HTTP fail-closed rejection concurrently.
                if ((i & 31) == 15) {
                    sc::SliceCacheKey stateless = k;
                    stateless.session_id = 0;
                    sc::SliceCachePayload out{};
                    if (cache.lookup(stateless, out) != sc::CacheStatus::StatelessHttpRejected) {
                        bad_statuses.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }

    // Session invalidator thread.
    threads.emplace_back([&]() {
        for (int i = 0; i < kIters / 2; ++i) {
            const uint64_t sid = static_cast<uint64_t>((i % 4) + 1);
            (void)cache.invalidate_session(sid);
        }
    });

    // Stats observer thread verifying bounds invariants under concurrency.
    std::atomic<int> bound_violations{0};
    threads.emplace_back([&]() {
        for (int i = 0; i < kIters; ++i) {
            const sc::SliceCacheStats st = cache.stats();
            if (st.entry_count > st.max_entries || st.current_bytes > st.max_bytes) {
                bound_violations.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    for (auto& th : threads) {
        th.join();
    }

    CHECK(bad_payloads.load() == 0);
    CHECK(bad_statuses.load() == 0);
    CHECK(bound_violations.load() == 0);

    const sc::SliceCacheStats final_st = cache.stats();
    CHECK(final_st.entry_count <= cfg.max_entries);
    CHECK(final_st.current_bytes <= cfg.max_bytes);
    CHECK(final_st.peak_entries <= cfg.max_entries);
    CHECK(final_st.peak_bytes <= cfg.max_bytes);
    CHECK(final_st.stateless_http_rejections > 0u);
    CHECK(final_st.hits + final_st.misses > 0u);
}

} // namespace

int main() {
    test_default_off_disabled_bypass();
    test_sha256_shani_vs_scalar_parity();
    test_composite_key_sensitivity();
    test_stateless_http_fail_closed();
    test_lru_bounds_invalidation_validation_and_scope_honesty();
    test_bit_exact_float_roundtrip();
    test_multithreaded_stress();

    if (g_failures == 0) {
        std::printf("PASS test_minicpmo_slice_cache_cpu: %d checks passed (sha_ni=%d)\n",
                    g_checks, sc::sha_ni_supported() ? 1 : 0);
        return 0;
    }
    std::fprintf(stderr, "FAIL test_minicpmo_slice_cache_cpu: %d/%d checks failed\n",
                 g_failures, g_checks);
    return 1;
}
