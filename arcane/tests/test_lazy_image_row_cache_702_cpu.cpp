// Issue #702: CPU-only opt-in lazy image-row materialization state machine & adversarial stress gate
// (arcane/include/runtime/lazy_image_row_cache.hpp).
// Pure C++20 host test — zero SYCL, zero GPU, zero model file, zero disk I/O required.
//
//   g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Iarcane/include -Iarcane/include/runtime
//       arcane/tests/test_lazy_image_row_cache_702_cpu.cpp -o /tmp/test_lazy_image_row_cache_702_cpu
//   /tmp/test_lazy_image_row_cache_702_cpu

#include "runtime/lazy_image_row_cache.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace b70;

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

#define CHECK(expr)                                                           \
    do {                                                                      \
        g_checks.fetch_add(1, std::memory_order_relaxed);                     \
        if (!(expr)) {                                                        \
            g_failures.fetch_add(1, std::memory_order_relaxed);               \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr);      \
        }                                                                     \
    } while (0)

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && *value) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

std::array<uint8_t, 32> make_digest(uint64_t seed) {
    std::array<uint8_t, 32> d{};
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull;
    for (size_t i = 0; i < 32; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        d[i] = static_cast<uint8_t>((x * 0x2545F4914F6CDD1Dull) >> 56);
    }
    return d;
}

LazyImageIdentity make_identity(uint64_t content_seed,
                                uint64_t projector_seed = 1,
                                int32_t w = 1280,
                                int32_t h = 720,
                                int32_t rows = 16,
                                int32_t embed_dim = 64,
                                uint32_t precision_tag = 0,
                                uint32_t vision_epoch = 1) {
    LazyImageIdentity id{};
    id.content_sha256 = make_digest(content_seed);
    id.projector_sha256 = make_digest(0x77000000ull + projector_seed);
    id.width = w;
    id.height = h;
    id.grid_w = std::max<int32_t>(1, w / 28);
    id.grid_h = std::max<int32_t>(1, h / 28);
    id.row_count = rows;
    id.embed_dim = embed_dim;
    id.precision_tag = precision_tag;
    id.vision_epoch = vision_epoch;
    return id;
}

std::vector<uint8_t> make_source_bytes(uint64_t tag, size_t nbytes = 1024) {
    std::vector<uint8_t> v(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        v[i] = static_cast<uint8_t>((tag * 31u + i * 17u + 7u) & 0xFFu);
    }
    return v;
}

float expected_row_value(const LazyImageIdentity& id,
                         std::span<const uint8_t> src,
                         int32_t row,
                         int32_t col,
                         uint64_t encoder_tag = 0) {
    const uint32_t c0 = id.content_sha256[0];
    const uint32_t p0 = id.projector_sha256[0];
    const uint32_t s0 = src.empty() ? 0u : src[0];
    return static_cast<float>(c0 * 0.01 + p0 * 0.001 + s0 * 0.0001 +
                              static_cast<double>(id.width) * 1e-4 +
                              static_cast<double>(id.precision_tag) * 10.0 +
                              static_cast<double>(id.vision_epoch) * 100.0 +
                              static_cast<double>(encoder_tag) * 1000.0 +
                              static_cast<double>(row) + static_cast<double>(col) * 0.0005);
}

LazyImageEncoderFn make_deterministic_encoder(std::atomic<uint64_t>* encode_counter, uint64_t encoder_tag = 0) {
    return [encode_counter, encoder_tag](const LazyImageIdentity& id,
                                         std::span<const uint8_t> src,
                                         std::vector<float>& out_rows) -> bool {
        if (encode_counter) encode_counter->fetch_add(1, std::memory_order_relaxed);
        out_rows.resize(static_cast<size_t>(id.row_count) * static_cast<size_t>(id.embed_dim));
        for (int32_t r = 0; r < id.row_count; ++r) {
            for (int32_t c = 0; c < id.embed_dim; ++c) {
                out_rows[static_cast<size_t>(r) * static_cast<size_t>(id.embed_dim) + static_cast<size_t>(c)] =
                    expected_row_value(id, src, r, c, encoder_tag);
            }
        }
        return true;
    };
}

void test_default_off_opt_in_and_env_contract() {
    LazyImageRowCache cache;
    CHECK(!cache.enabled());
    auto s = cache.begin_request(1);
    CHECK(!s.valid());

    set_env_var("B70_MUSE_LAZY_IMAGE_ROWS", nullptr);
    set_env_var("B70_MUSE_LAZY_IMAGE_ROW_MB", nullptr);
    set_env_var("B70_MUSE_LAZY_IMAGE_SOURCE_MB", nullptr);
    CHECK(!parse_lazy_image_row_cache_env().config.enabled);

    set_env_var("B70_MUSE_LAZY_IMAGE_ROWS", "0");
    CHECK(!parse_lazy_image_row_cache_env().config.enabled);

    set_env_var("B70_MUSE_LAZY_IMAGE_ROWS", "maybe");
    const auto bad_flag = parse_lazy_image_row_cache_env();
    CHECK(!bad_flag.config.enabled && bad_flag.invalid_flag);

    set_env_var("B70_MUSE_LAZY_IMAGE_ROWS", "1");
    set_env_var("B70_MUSE_LAZY_IMAGE_ROW_MB", "0");
    const auto bad_row = parse_lazy_image_row_cache_env();
    CHECK(!bad_row.config.enabled && bad_row.invalid_row_mb);

    set_env_var("B70_MUSE_LAZY_IMAGE_ROW_MB", "128");
    set_env_var("B70_MUSE_LAZY_IMAGE_SOURCE_MB", "32");
    const auto ok_env = parse_lazy_image_row_cache_env();
    CHECK(ok_env.config.enabled);
    CHECK(ok_env.config.max_resident_row_bytes == size_t(128) * 1024u * 1024u);
    CHECK(ok_env.config.max_request_source_bytes == size_t(32) * 1024u * 1024u);

    set_env_var("B70_MUSE_LAZY_IMAGE_ROWS", nullptr);
    set_env_var("B70_MUSE_LAZY_IMAGE_ROW_MB", nullptr);
    set_env_var("B70_MUSE_LAZY_IMAGE_SOURCE_MB", nullptr);
}

// Simulates a screenshot-agent resending growing histories of 4, 16, 40, and 100 distinct screenshots
// + 1 new screenshot per turn under a tight O(1) resident row budget (holds only 3 screenshots!).
void test_screenshot_agent_4_16_40_100_turns_bounded_rss() {
    constexpr int32_t kRows = 16;
    constexpr int32_t kDim = 64;
    constexpr size_t kImgRowBytes = size_t(kRows) * size_t(kDim) * sizeof(float); // 4096 B
    constexpr size_t kSrcBytes = 2048;

    LazyImageRowCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_resident_row_bytes = kImgRowBytes * 3u; // tight cap: only 3 resident images at any time!
    cfg.max_request_source_bytes = kSrcBytes * 4u;  // bounded request-local source retention!
    cfg.max_identities_per_conversation = 512;
    cfg.max_spans_per_request = 256;

    LazyImageRowCache cache(cfg);
    CHECK(cache.enabled());

    std::atomic<uint64_t> encode_calls{0};
    auto enc = make_deterministic_encoder(&encode_calls, 1);

    std::vector<LazyImageIdentity> history_ids;
    std::vector<std::vector<uint8_t>> history_src;
    std::vector<int32_t> expected_first_ids;

    constexpr size_t kMaxTurns = 101; // Turn 0..100 -> covers histories of 4, 16, 40, and 100 + 1 new!
    constexpr size_t kStride = 32;    // 16 image rows + 16 text tokens per turn

    for (size_t turn = 0; turn < kMaxTurns; ++turn) {
        history_ids.push_back(make_identity(1000 + turn, 1, 1920, 1080, kRows, kDim));
        history_src.push_back(make_source_bytes(1000 + turn, kSrcBytes));

        const uint64_t encodes_before = encode_calls.load(std::memory_order_relaxed);
        {
            auto sess = cache.begin_request(42);
            CHECK(sess.valid());

            // Register all `turn` historical screenshots WITHOUT retaining raw source bytes (0 source RAM!),
            // plus the 1 new screenshot WITH request-local source bytes.
            for (size_t i = 0; i <= turn; ++i) {
                const size_t pos = i * kStride + 4;
                const std::span<const uint8_t> src_span =
                    (i == turn) ? std::span<const uint8_t>(history_src[i]) : std::span<const uint8_t>{};
                const auto reg = cache.register_span(sess, history_ids[i], pos, src_span);
                CHECK(reg.status == LazyImageStatus::Ok);
                if (i == turn) {
                    CHECK(!reg.reused_identity);
                    expected_first_ids.push_back(reg.first_token_id);
                } else {
                    // Stable token ID survives row eviction -> HostPrefixCache NEVER invalidates!
                    CHECK(reg.reused_identity);
                    CHECK(reg.first_token_id == expected_first_ids[i]);
                }
            }

            // HostPrefixCache covers all previous `turn` screenshots: replay_boundary = turn * kStride.
            const size_t replay_boundary = turn * kStride;
            const auto plan = cache.plan_replay(sess, replay_boundary);
            CHECK(plan.status == LazyImageStatus::Ok);
            CHECK(plan.spans_total == turn + 1);
            CHECK(plan.spans_covered_by_prefix == turn);
            CHECK(plan.spans_straddling_boundary == 0);
            CHECK(plan.spans_after_boundary == 1);
            CHECK(plan.spans_requiring_rows == 1);

            // Prefill chunk covering the new turn only (and also verify requesting chunk [0, replay_boundary)
            // does ZERO encodes and returns ZERO slices!).
            if (replay_boundary > 0) {
                const auto covered = cache.acquire_rows_for_chunk(sess, 0, replay_boundary, enc);
                CHECK(covered.status == LazyImageStatus::Ok);
                CHECK(covered.slices.empty());
            }

            const size_t new_start = turn * kStride;
            const size_t new_end = (turn + 1) * kStride;
            const auto acq = cache.acquire_rows_for_chunk(sess, new_start, new_end, enc);
            CHECK(acq.status == LazyImageStatus::Ok);
            CHECK(acq.slices.size() == 1);
            if (acq.slices.size() == 1) {
                CHECK(acq.slices[0].span_index == turn);
                CHECK(acq.slices[0].row_offset == 0);
                CHECK(acq.slices[0].row_count == kRows);
                CHECK(acq.slices[0].materialized_lazily);
                const float* p = acq.slices[0].data();
                CHECK(p != nullptr);
                CHECK(p[0] == expected_row_value(history_ids[turn], history_src[turn], 0, 0, 1));
                CHECK(p[size_t(kRows - 1) * kDim + (kDim - 1)] ==
                      expected_row_value(history_ids[turn], history_src[turn], kRows - 1, kDim - 1, 1));
            }

            cache.release_consumed_before(sess, new_end, /*drop_sources=*/true);
            CHECK(cache.stats().active_request_source_bytes == 0);
        }

        // Exact 1 lazy encode per turn (0 redundant encodes for 4, 16, 40, and 100 historical screenshots!).
        CHECK(encode_calls.load(std::memory_order_relaxed) - encodes_before == 1);

        if (turn == 4 || turn == 16 || turn == 40 || turn == 100) {
            const auto st = cache.stats();
            CHECK(st.resident_row_bytes <= cfg.max_resident_row_bytes);
            CHECK(st.peak_resident_row_bytes <= cfg.max_resident_row_bytes);
            CHECK(st.pinned_entry_count == 0);
            CHECK(st.active_requests == 0);
            CHECK(st.active_request_source_bytes == 0);
            CHECK(st.peak_request_source_bytes == kSrcBytes); // strictly 1 screenshot source at peak!
            if (turn >= 4) {
                // Early historical screenshot's FP32 rows were evicted, yet its identity token ID persists!
                CHECK(!cache.has_resident_rows(42, history_ids[0]));
                CHECK(cache.lookup_identity_token_id(42, history_ids[0]) == expected_first_ids[0]);
            }
        }
    }

    const auto final_st = cache.stats();
    CHECK(final_st.lazy_encodes_succeeded == kMaxTurns);
    CHECK(final_st.evictions == kMaxTurns - 3u);
    CHECK(final_st.peak_resident_row_bytes == cfg.max_resident_row_bytes);
    CHECK(final_st.reserved_row_bytes == 0);
    cache.shutdown();
}

// 6 concurrent growing conversations sharing one global resident-row budget:
// proves ZERO cross-conversation leakage (even on identical screenshots!) and TSan cleanliness.
void test_six_concurrent_growing_conversations_zero_leakage() {
    constexpr int32_t kRows = 8;
    constexpr int32_t kDim = 32;
    constexpr size_t kImgRowBytes = size_t(kRows) * size_t(kDim) * sizeof(float); // 1024 B
    constexpr size_t kNumConvs = 6;
    constexpr size_t kTurnsPerConv = 24;

    LazyImageRowCacheConfig cfg{};
    cfg.enabled = true;
    // Enough for all 6 concurrent pinned in-flight images + 6 cached slots = 12 images total.
    cfg.max_resident_row_bytes = kImgRowBytes * 12u;
    cfg.max_request_source_bytes = 16u * 1024u;

    LazyImageRowCache cache(cfg);
    std::atomic<uint64_t> total_encodes{0};

    // Shared identical image identities across all 6 conversations to stress cross-conversation isolation!
    std::vector<LazyImageIdentity> shared_ids;
    std::vector<std::vector<uint8_t>> shared_srcs;
    for (size_t t = 0; t < kTurnsPerConv; ++t) {
        shared_ids.push_back(make_identity(5000 + t, 2, 1280, 720, kRows, kDim));
        shared_srcs.push_back(make_source_bytes(5000 + t, 512));
    }

    std::vector<std::thread> threads;
    threads.reserve(kNumConvs);
    for (size_t c = 0; c < kNumConvs; ++c) {
        threads.emplace_back([&, c] {
            const LazyImageRowCache::ConversationId conv_id = 100u + c;
            // Each conversation tags its encoder outputs with its own conv_id:
            // if cross-conversation leakage EVER happened, another conv's tag would appear and FAIL!
            auto conv_encoder = make_deterministic_encoder(&total_encodes, conv_id);
            std::vector<int32_t> first_ids;
            first_ids.reserve(kTurnsPerConv);

            for (size_t t = 0; t < kTurnsPerConv; ++t) {
                auto sess = cache.begin_request(conv_id);
                CHECK(sess.valid());

                for (size_t i = 0; i <= t; ++i) {
                    const size_t pos = i * 16u + 2u;
                    const auto src = (i == t) ? std::span<const uint8_t>(shared_srcs[i]) : std::span<const uint8_t>{};
                    const auto reg = cache.register_span(sess, shared_ids[i], pos, src);
                    CHECK(reg.status == LazyImageStatus::Ok);
                    if (i == t) {
                        CHECK(!reg.reused_identity);
                        first_ids.push_back(reg.first_token_id);
                    } else {
                        CHECK(reg.reused_identity);
                        CHECK(reg.first_token_id == first_ids[i]);
                    }
                }

                const size_t boundary = t * 16u;
                const auto plan = cache.plan_replay(sess, boundary);
                CHECK(plan.status == LazyImageStatus::Ok);
                CHECK(plan.spans_covered_by_prefix == t);
                CHECK(plan.spans_requiring_rows == 1);

                const auto acq = cache.acquire_rows_for_chunk(sess, boundary, (t + 1) * 16u, conv_encoder);
                CHECK(acq.status == LazyImageStatus::Ok);
                CHECK(acq.slices.size() == 1);
                if (acq.slices.size() == 1) {
                    const float* p = acq.slices[0].data();
                    CHECK(p != nullptr);
                    // MUST carry THIS conversation's encoder tag — NEVER another conversation's!
                    CHECK(p[0] == expected_row_value(shared_ids[t], shared_srcs[t], 0, 0, conv_id));
                    CHECK(acq.slices[0].materialized_lazily);
                }

                // Request closes cleanly at end of scope, wiping request-local source & pins.
            }
        });
    }
    for (auto& th : threads) th.join();

    // Every conversation MUST have encoded its own kTurnsPerConv images (zero cross-conversation hits!).
    CHECK(total_encodes.load(std::memory_order_relaxed) == kNumConvs * kTurnsPerConv);
    const auto st = cache.stats();
    CHECK(st.peak_resident_row_bytes <= cfg.max_resident_row_bytes);
    CHECK(st.resident_row_bytes <= cfg.max_resident_row_bytes);
    CHECK(st.reserved_row_bytes == 0);
    CHECK(st.pinned_entry_count == 0);
    CHECK(st.active_requests == 0);
    CHECK(st.active_encodes == 0);
    CHECK(st.active_request_source_bytes == 0);
    cache.shutdown();
}

// Verifies repeated image at different prompt positions AND strict identity isolation across
// geometry, projector, precision, and vision_epoch changes.
void test_identity_distinction_position_geometry_projector_precision_epoch() {
    LazyImageRowCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_resident_row_bytes = 256u * 1024u;
    cfg.max_request_source_bytes = 64u * 1024u;

    LazyImageRowCache cache(cfg);
    std::atomic<uint64_t> encodes{0};
    auto enc = make_deterministic_encoder(&encodes, 7);

    const auto src = make_source_bytes(99, 512);
    const auto id_base = make_identity(99, 1, 1280, 720, 12, 32, /*prec=*/0, /*epoch=*/1);
    const auto id_geo = make_identity(99, 1, 1920, 1080, 16, 32, /*prec=*/0, /*epoch=*/1);
    const auto id_proj = make_identity(99, 2, 1280, 720, 12, 32, /*prec=*/0, /*epoch=*/1);
    const auto id_prec = make_identity(99, 1, 1280, 720, 12, 32, /*prec=*/1, /*epoch=*/1);
    const auto id_epoch = make_identity(99, 1, 1280, 720, 12, 32, /*prec=*/0, /*epoch=*/2);

    {
        auto sess = cache.begin_request(1);
        // 1. Same exact identity repeated at TWO different prompt positions [10, 22) and [60, 72).
        const auto r0 = cache.register_span(sess, id_base, 10, src);
        const auto r1 = cache.register_span(sess, id_base, 60, src);
        CHECK(r0.status == LazyImageStatus::Ok && !r0.reused_identity);
        CHECK(r1.status == LazyImageStatus::Ok && r1.reused_identity);
        CHECK(r0.first_token_id == r1.first_token_id);

        // 2. Same pixel digest with different geometry / projector / precision / vision_epoch -> all DISTINCT!
        const auto rg = cache.register_span(sess, id_geo, 100, src);
        const auto rp = cache.register_span(sess, id_proj, 140, src);
        const auto rpr = cache.register_span(sess, id_prec, 180, src);
        const auto re = cache.register_span(sess, id_epoch, 220, src);
        CHECK(rg.status == LazyImageStatus::Ok && !rg.reused_identity && rg.first_token_id != r0.first_token_id);
        CHECK(rp.status == LazyImageStatus::Ok && !rp.reused_identity && rp.first_token_id != rg.first_token_id);
        CHECK(rpr.status == LazyImageStatus::Ok && !rpr.reused_identity && rpr.first_token_id != rp.first_token_id);
        CHECK(re.status == LazyImageStatus::Ok && !re.reused_identity && re.first_token_id != rpr.first_token_id);

        CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);
        const auto acq = cache.acquire_rows_for_chunk(sess, 0, 260, enc);
        CHECK(acq.status == LazyImageStatus::Ok);
        CHECK(acq.slices.size() == 6);
        // 5 distinct identities -> exactly 5 encodes (repeated id_base at pos 60 was a cache hit!).
        CHECK(encodes.load(std::memory_order_relaxed) == 5);
        CHECK(cache.stats().row_cache_hits == 1);

        // Verify each slice carries its exact distinct identity output!
        CHECK(acq.slices[0].data()[0] == expected_row_value(id_base, src, 0, 0, 7));
        CHECK(acq.slices[1].data()[0] == expected_row_value(id_base, src, 0, 0, 7));
        CHECK(acq.slices[2].data()[0] == expected_row_value(id_geo, src, 0, 0, 7));
        CHECK(acq.slices[3].data()[0] == expected_row_value(id_proj, src, 0, 0, 7));
        CHECK(acq.slices[4].data()[0] == expected_row_value(id_prec, src, 0, 0, 7));
        CHECK(acq.slices[5].data()[0] == expected_row_value(id_epoch, src, 0, 0, 7));

        // Overlapping span within the same request must be rejected cleanly.
        const auto overlap = cache.register_span(sess, id_base, 15, src);
        CHECK(overlap.status == LazyImageStatus::InvalidInput);
    }

    CHECK(cache.stats().pinned_entry_count == 0);
    CHECK(cache.stats().active_request_source_bytes == 0);
    cache.shutdown();
}

// Verifies partial-image replay-boundary straddle, multi-chunk pinning through last consumer,
// forced prefix-miss lazy re-encode, and mid-request rollback replay!
void test_partial_image_straddle_forced_prefix_miss_and_rollback_replay() {
    constexpr int32_t kRows = 16;
    constexpr int32_t kDim = 32;
    constexpr size_t kImgRowBytes = size_t(kRows) * size_t(kDim) * sizeof(float); // 2048 B

    LazyImageRowCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_resident_row_bytes = kImgRowBytes * 2u; // holds 2 images max
    cfg.max_request_source_bytes = 32u * 1024u;

    LazyImageRowCache cache(cfg);
    std::atomic<uint64_t> encodes{0};
    auto enc = make_deterministic_encoder(&encodes, 9);

    const auto id0 = make_identity(300, 1, 1280, 720, kRows, kDim);
    const auto id1 = make_identity(301, 1, 1280, 720, kRows, kDim);
    const auto id2 = make_identity(302, 1, 1280, 720, kRows, kDim);
    const auto src0 = make_source_bytes(300, 512);
    const auto src1 = make_source_bytes(301, 512);
    const auto src2 = make_source_bytes(302, 512);

    // 1. Partial-image boundary straddle + multi-chunk pinning through last consumer!
    {
        auto sess = cache.begin_request(10);
        CHECK(cache.register_span(sess, id0, 100, src0).status == LazyImageStatus::Ok); // [100, 116)
        // Replay boundary 106 cuts right through id0!
        const auto plan = cache.plan_replay(sess, 106);
        CHECK(plan.status == LazyImageStatus::Ok);
        CHECK(plan.spans_covered_by_prefix == 0);
        CHECK(plan.spans_straddling_boundary == 1);
        CHECK(plan.spans_requiring_rows == 1);

        // Chunk 1: [106, 110) -> must materialize id0 lazily and return rows [6..10), PINNING id0!
        {
            const auto c1 = cache.acquire_rows_for_chunk(sess, 106, 110, enc);
            CHECK(c1.status == LazyImageStatus::Ok && c1.slices.size() == 1);
            CHECK(c1.slices[0].row_offset == 6 && c1.slices[0].row_count == 4);
            CHECK(c1.slices[0].data()[0] == expected_row_value(id0, src0, 6, 0, 9));
            CHECK(cache.stats().pinned_entry_count == 1);
        }

        // Even after c1's slice drops, releasing consumed before 110 MUST keep id0 pinned (prompt_end == 116 > 110)!
        cache.release_consumed_before(sess, 110);
        CHECK(cache.stats().pinned_entry_count == 1);

        // Concurrent pressure from another conversation trying to fill the 2-slot cache MUST NOT evict pinned id0!
        {
            auto other = cache.begin_request(11);
            CHECK(cache.register_span(other, id1, 0, src1).status == LazyImageStatus::Ok);
            CHECK(cache.register_span(other, id2, 32, src2).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(other, 0).status == LazyImageStatus::Ok);
            // id1 fits in slot 2; id2 cannot evict pinned id0 or pinned id1 -> RowBudgetExceeded!
            const auto o1 = cache.acquire_rows_for_chunk(other, 0, 16, enc);
            CHECK(o1.status == LazyImageStatus::Ok);
            const auto o2 = cache.acquire_rows_for_chunk(other, 32, 48, enc);
            CHECK(o2.status == LazyImageStatus::RowBudgetExceeded);
            CHECK(cache.has_resident_rows(10, id0));
            CHECK(cache.stats().pinned_eviction_skips >= 1);
        }

        // Chunk 2: [110, 116) -> hits STILL-RESIDENT pinned id0 (0 extra encodes!) for rows [10..16).
        {
            const uint64_t enc_before_c2 = encodes.load(std::memory_order_relaxed);
            const auto c2 = cache.acquire_rows_for_chunk(sess, 110, 116, enc);
            CHECK(c2.status == LazyImageStatus::Ok && c2.slices.size() == 1);
            CHECK(encodes.load(std::memory_order_relaxed) == enc_before_c2);
            CHECK(c2.slices[0].row_offset == 10 && c2.slices[0].row_count == 6);
            CHECK(c2.slices[0].data()[0] == expected_row_value(id0, src0, 10, 0, 9));
            // While c2's slice is still live, even releasing the request span pin keeps id0 leased!
            cache.release_consumed_before(sess, 116);
            CHECK(cache.stats().pinned_entry_count == 1);
            CHECK(cache.stats().active_slice_leases == 1);
        }
        // Now c2's slice has dropped AND span pin was released -> id0 unpins cleanly!
        CHECK(cache.stats().pinned_entry_count == 0);
        CHECK(cache.stats().active_slice_leases == 0);
    }

    // 2. Evict id0 by filling cache with id1 & id2, then test FORCED PREFIX-MISS lazy re-encode!
    {
        auto fill = cache.begin_request(10);
        CHECK(cache.register_span(fill, id1, 0, src1).status == LazyImageStatus::Ok);
        CHECK(cache.register_span(fill, id2, 32, src2).status == LazyImageStatus::Ok);
        CHECK(cache.plan_replay(fill, 0).status == LazyImageStatus::Ok);
        CHECK(cache.acquire_rows_for_chunk(fill, 0, 48, enc).status == LazyImageStatus::Ok);
    }
    CHECK(!cache.has_resident_rows(10, id0)); // id0 rows evicted!

    // 3. Mid-request ROLLBACK REPLAY: start with replay_boundary=100 (skipping id0 at [10, 26) with no source),
    //    then roll back to replay_boundary=0 -> fail-closed MissingSource until attach_span_source supplies src0,
    //    then deterministic lazy re-encode succeeds!
    {
        auto rb = cache.begin_request(10);
        const auto r0 = cache.register_span(rb, id0, 10); // initially no source attached!
        CHECK(r0.status == LazyImageStatus::Ok && r0.reused_identity);
        const auto p_init = cache.plan_replay(rb, 100);
        CHECK(p_init.status == LazyImageStatus::Ok && p_init.spans_covered_by_prefix == 1);

        // Rollback replay boundary from 100 -> 0!
        const auto p_back = cache.plan_replay(rb, 0);
        CHECK(p_back.status == LazyImageStatus::Ok);
        CHECK(p_back.spans_covered_by_prefix == 0 && p_back.spans_requiring_rows == 1);
        CHECK(cache.stats().rollback_replans == 1);

        // Missing source fails closed (never fabricates rows!).
        const auto miss = cache.acquire_rows_for_chunk(rb, 0, 32, enc);
        CHECK(miss.status == LazyImageStatus::MissingSource);
        CHECK(cache.stats().missing_source_rejections == 1);

        // Attach request-local source on rollback -> lazy re-encode succeeds with exact parity!
        CHECK(cache.attach_span_source(rb, r0.span_index, src0) == LazyImageStatus::Ok);
        const auto ok = cache.acquire_rows_for_chunk(rb, 0, 32, enc);
        CHECK(ok.status == LazyImageStatus::Ok && ok.slices.size() == 1);
        CHECK(ok.slices[0].materialized_lazily);
        CHECK(ok.slices[0].data()[0] == expected_row_value(id0, src0, 0, 0, 9));
    }

    CHECK(cache.stats().active_request_source_bytes == 0);
    CHECK(cache.stats().pinned_entry_count == 0);
    cache.shutdown();
}

// Adversarial fault injection: oversize image, source cap, failed encode, wrong output size,
// cancellation, and deterministic throwing callbacks & allocation faults -> 0 stranded counters!
void test_fault_injection_oversize_failed_encode_cancel_and_exceptions() {
    constexpr int32_t kRows = 16;
    constexpr int32_t kDim = 32;
    constexpr size_t kImgRowBytes = size_t(kRows) * size_t(kDim) * sizeof(float); // 2048 B

    LazyImageRowCacheConfig cfg{};
    cfg.enabled = true;
    cfg.max_resident_row_bytes = kImgRowBytes * 2u; // 4096 B
    cfg.max_request_source_bytes = 2048u;           // tight source cap

    LazyImageRowCache cache(cfg);
    std::atomic<uint64_t> encodes{0};
    auto ok_enc = make_deterministic_encoder(&encodes, 3);

    const auto id_ok = make_identity(800, 1, 1280, 720, kRows, kDim);
    const auto id_huge = make_identity(801, 1, 1920, 1080, kRows * 4, kDim); // 8192 B > 4096 B cap!
    const auto src_small = make_source_bytes(800, 1024);
    const auto src_big = make_source_bytes(801, 3072); // > 2048 B source cap!

    // 1. Source budget exceeded (on register_span and attach_span_source)
    {
        auto sess = cache.begin_request(50);
        CHECK(cache.register_span(sess, id_ok, 0, src_big).status == LazyImageStatus::SourceBudgetExceeded);
        CHECK(cache.stats().active_request_source_bytes == 0);

        const auto reg = cache.register_span(sess, id_ok, 0, src_small);
        CHECK(reg.status == LazyImageStatus::Ok);
        CHECK(cache.attach_span_source(sess, reg.span_index, src_big) == LazyImageStatus::SourceBudgetExceeded);
        CHECK(cache.stats().active_request_source_bytes == src_small.size());

        // 2. Oversize image rejected BEFORE calling encoder!
        const auto reg_huge = cache.register_span(sess, id_huge, 100, src_small);
        CHECK(reg_huge.status == LazyImageStatus::Ok);
        CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);
        const uint64_t before_huge = encodes.load(std::memory_order_relaxed);
        const auto huge_res = cache.acquire_rows_for_chunk(sess, 100, 200, ok_enc);
        CHECK(huge_res.status == LazyImageStatus::OversizeImage);
        CHECK(encodes.load(std::memory_order_relaxed) == before_huge);
        CHECK(cache.stats().oversize_rejections == 1);
        CHECK(cache.stats().reserved_row_bytes == 0);
    }
    CHECK(cache.stats().active_request_source_bytes == 0);

    // 3. Failed encode (returns false) and wrong output size (InvalidEncodeOutput)
    {
        auto sess = cache.begin_request(50);
        CHECK(cache.register_span(sess, id_ok, 0, src_small).status == LazyImageStatus::Ok);
        CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);

        auto fail_enc = [](const LazyImageIdentity&, std::span<const uint8_t>, std::vector<float>&) { return false; };
        CHECK(cache.acquire_rows_for_chunk(sess, 0, 32, fail_enc).status == LazyImageStatus::EncodeFailed);
        CHECK(cache.stats().reserved_row_bytes == 0);
        CHECK(cache.stats().active_encodes == 0);
        CHECK(!cache.has_resident_rows(50, id_ok));

        auto bad_size_enc = [](const LazyImageIdentity&, std::span<const uint8_t>, std::vector<float>& out) {
            out.assign(7, 1.0f); // wrong float count!
            return true;
        };
        CHECK(cache.acquire_rows_for_chunk(sess, 0, 32, bad_size_enc).status == LazyImageStatus::InvalidEncodeOutput);
        CHECK(cache.stats().reserved_row_bytes == 0);
        CHECK(cache.stats().active_encodes == 0);
        CHECK(!cache.has_resident_rows(50, id_ok));

        // 4. Mid-encode cancellation
        auto cancel_enc = [&](const LazyImageIdentity& id, std::span<const uint8_t> s, std::vector<float>& out) {
            cache.request_cancel();
            return ok_enc(id, s, out);
        };
        CHECK(cache.acquire_rows_for_chunk(sess, 0, 32, cancel_enc).status == LazyImageStatus::Cancelled);
        CHECK(cache.stats().reserved_row_bytes == 0);
        CHECK(cache.stats().active_encodes == 0);
        CHECK(!cache.has_resident_rows(50, id_ok));
        cache.clear_cancel();
    }

    // 5. Deterministic throwing allocation faults & throwing encoder callback!
    for (const char* site : {"begin_request_prealloc", "register_span_prealloc",
                             "encode_prealloc", "encode_buffer_alloc"}) {
        cache.set_allocation_fault_injector([site](const char* s) {
            if (std::strcmp(s, site) == 0) throw std::bad_alloc();
        });
        bool caught = false;
        try {
            auto sess = cache.begin_request(51);
            CHECK(sess.valid());
            const auto reg = cache.register_span(sess, id_ok, 0, src_small);
            CHECK(reg.status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);
            (void)cache.acquire_rows_for_chunk(sess, 0, 32, ok_enc);
        } catch (const std::bad_alloc&) {
            caught = true;
        }
        CHECK(caught);
        const auto st = cache.stats();
        CHECK(st.reserved_row_bytes == 0);
        CHECK(st.active_encodes == 0);
        CHECK(st.active_requests == 0);
        CHECK(st.pinned_entry_count == 0);
        CHECK(st.active_request_source_bytes == 0);
    }
    cache.set_allocation_fault_injector({});

    // Throwing encoder callback -> RAII rolls back reservation, active_encodes, and request session!
    {
        bool caught = false;
        try {
            auto sess = cache.begin_request(51);
            CHECK(cache.register_span(sess, id_ok, 0, src_small).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);
            auto throw_enc = [](const LazyImageIdentity&, std::span<const uint8_t>, std::vector<float>&) -> bool {
                throw std::runtime_error("vision encoder exploded");
            };
            (void)cache.acquire_rows_for_chunk(sess, 0, 32, throw_enc);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        const auto st = cache.stats();
        CHECK(st.lazy_encodes_exceptions >= 1);
        CHECK(st.reserved_row_bytes == 0);
        CHECK(st.active_encodes == 0);
        CHECK(st.active_requests == 0);
        CHECK(st.pinned_entry_count == 0);
        CHECK(st.active_request_source_bytes == 0);
    }

    // After all faults & exceptions, a clean request still succeeds and shutdown() drains cleanly!
    {
        auto sess = cache.begin_request(51);
        CHECK(cache.register_span(sess, id_ok, 0, src_small).status == LazyImageStatus::Ok);
        CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);
        const auto ok = cache.acquire_rows_for_chunk(sess, 0, 32, ok_enc);
        CHECK(ok.status == LazyImageStatus::Ok && ok.slices.size() == 1);
        CHECK(ok.slices[0].data()[0] == expected_row_value(id_ok, src_small, 0, 0, 3));
    }

    cache.shutdown();
    CHECK(!cache.enabled());
    CHECK(cache.stats().resident_row_bytes == 0);
    CHECK(cache.stats().reserved_row_bytes == 0);
    CHECK(cache.stats().active_requests == 0);
    CHECK(cache.stats().active_encodes == 0);
}

// Wave AT post-audit hardening regressions:
//   (a) 0 allocation on oversized spans, concurrent global source cap, replacement peak cap;
//   (b) two-cache foreign-session rejection across ALL APIs with zero state mutations;
//   (c) 1-image cap with retained LazyImageRowSlice across release / eviction / async thread / shutdown / dtor!
void test_wave_at_zero_alloc_foreign_handle_and_row_slice_leases() {
    constexpr int32_t kRows = 16;
    constexpr int32_t kDim = 32;
    constexpr size_t kImgRowBytes = size_t(kRows) * size_t(kDim) * sizeof(float); // 2048 B

    // ---- (a) Zero allocation on oversized spans + global concurrent cap + replacement peak cap ----
    {
        LazyImageRowCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_resident_row_bytes = kImgRowBytes * 2u;
        cfg.max_request_source_bytes = 2048u;
        cfg.max_total_source_bytes = 2048u;

        LazyImageRowCache cache(cfg);
        std::atomic<uint64_t> src_alloc_calls{0};
        cache.set_allocation_fault_injector([&](const char* site) {
            if (std::strcmp(site, "register_span_source_alloc") == 0 ||
                std::strcmp(site, "attach_source_alloc") == 0) {
                src_alloc_calls.fetch_add(1, std::memory_order_relaxed);
            }
        });

        const auto id1 = make_identity(9001, 1, 1280, 720, kRows, kDim);
        const auto id2 = make_identity(9002, 1, 1280, 720, kRows, kDim);
        const auto src_huge = make_source_bytes(1, 4096);
        const auto src_1500 = make_source_bytes(2, 1500);
        const auto src_1024 = make_source_bytes(3, 1024);

        auto s1 = cache.begin_request(1);
        // Oversized register_span -> rejected BEFORE allocating a single source byte!
        CHECK(cache.register_span(s1, id1, 0, src_huge).status == LazyImageStatus::SourceBudgetExceeded);
        CHECK(src_alloc_calls.load(std::memory_order_relaxed) == 0);
        CHECK(cache.stats().active_request_source_bytes == 0);

        // Register 1500 B cleanly -> exactly 1 source allocation.
        const auto r1 = cache.register_span(s1, id1, 0, src_1500);
        CHECK(r1.status == LazyImageStatus::Ok);
        CHECK(src_alloc_calls.load(std::memory_order_relaxed) == 1);

        // Oversized attach_span_source AND replacement exceeding transient peak (1500 + 1024 > 2048) -> 0 new allocs!
        CHECK(cache.attach_span_source(s1, r1.span_index, src_huge) == LazyImageStatus::SourceBudgetExceeded);
        CHECK(cache.attach_span_source(s1, r1.span_index, src_1024) == LazyImageStatus::SourceBudgetExceeded);
        CHECK(src_alloc_calls.load(std::memory_order_relaxed) == 1);
        CHECK(cache.stats().active_request_source_bytes == 1500u);

        // Concurrent request 2 trying to add 1024 B exceeds global max_total_source_bytes (1500 + 1024 > 2048) -> 0 allocs!
        auto s2 = cache.begin_request(2);
        CHECK(cache.register_span(s2, id2, 0, src_1024).status == LazyImageStatus::SourceBudgetExceeded);
        CHECK(src_alloc_calls.load(std::memory_order_relaxed) == 1);
        CHECK(cache.stats().active_request_source_bytes == 1500u);

        s1.close();
        s2.close();
        CHECK(cache.stats().active_request_source_bytes == 0);
        cache.shutdown();
    }

    // ---- (b) Two-cache foreign-session rejection across ALL APIs with ZERO state mutations ----
    {
        LazyImageRowCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_resident_row_bytes = kImgRowBytes * 2u;
        cfg.max_request_source_bytes = 4096u;

        LazyImageRowCache cache_a(cfg);
        LazyImageRowCache cache_b(cfg);
        CHECK(cache_a.instance_id() != cache_b.instance_id());

        std::atomic<uint64_t> enc_a{0}, enc_b{0};
        auto fn_a = make_deterministic_encoder(&enc_a, 10);
        auto fn_b = make_deterministic_encoder(&enc_b, 20);

        const auto id_a = make_identity(9101, 1, 1280, 720, kRows, kDim);
        const auto id_b = make_identity(9102, 1, 1280, 720, kRows, kDim);
        const auto src_a = make_source_bytes(10, 512);
        const auto src_b = make_source_bytes(20, 512);

        auto sess_a = cache_a.begin_request(1);
        auto sess_b = cache_b.begin_request(1);
        CHECK(cache_a.register_span(sess_a, id_a, 0, src_a).status == LazyImageStatus::Ok);
        CHECK(cache_b.register_span(sess_b, id_b, 0, src_b).status == LazyImageStatus::Ok);
        CHECK(cache_a.plan_replay(sess_a, 0).status == LazyImageStatus::Ok);
        CHECK(cache_b.plan_replay(sess_b, 0).status == LazyImageStatus::Ok);
        CHECK(cache_a.acquire_rows_for_chunk(sess_a, 0, 16, fn_a).status == LazyImageStatus::Ok);
        CHECK(cache_b.acquire_rows_for_chunk(sess_b, 0, 16, fn_b).status == LazyImageStatus::Ok);

        const auto st_a_before = cache_a.stats();
        const auto st_b_before = cache_b.stats();

        // Pass cache_a's session handle to EVERY API on cache_b -> all fail closed with ForeignSession!
        CHECK(cache_b.register_span(sess_a, id_a, 64, src_a).status == LazyImageStatus::ForeignSession);
        CHECK(cache_b.attach_span_source(sess_a, 0, src_a) == LazyImageStatus::ForeignSession);
        CHECK(cache_b.plan_replay(sess_a, 8).status == LazyImageStatus::ForeignSession);
        CHECK(cache_b.acquire_rows_for_chunk(sess_a, 0, 16, fn_b).status == LazyImageStatus::ForeignSession);
        CHECK(cache_b.release_consumed_before(sess_a, 16, true) == LazyImageStatus::ForeignSession);

        const auto st_a_after = cache_a.stats();
        const auto st_b_after = cache_b.stats();
        CHECK(st_b_after.foreign_session_rejections == st_b_before.foreign_session_rejections + 5u);
        // Zero mutations on cache_a or cache_b resident/source/identity state!
        CHECK(st_a_after.identities_registered == st_a_before.identities_registered);
        CHECK(st_a_after.active_request_source_bytes == st_a_before.active_request_source_bytes);
        CHECK(st_a_after.resident_row_bytes == st_a_before.resident_row_bytes);
        CHECK(st_b_after.identities_registered == st_b_before.identities_registered);
        CHECK(st_b_after.active_request_source_bytes == st_b_before.active_request_source_bytes);
        CHECK(st_b_after.resident_row_bytes == st_b_before.resident_row_bytes);
        CHECK(enc_b.load(std::memory_order_relaxed) == 1);

        sess_a.close();
        sess_b.close();
        cache_a.shutdown();
        cache_b.shutdown();
    }

    // ---- (c) 1-image cap with retained RowSlice across release / eviction / async thread / shutdown / dtor ----
    {
        LazyImageRowCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_resident_row_bytes = kImgRowBytes; // EXACT 1-image cap!
        cfg.max_request_source_bytes = 4096u;

        LazyImageRowCache cache(cfg);
        std::atomic<uint64_t> encodes{0};
        auto enc = make_deterministic_encoder(&encodes, 33);

        const auto id1 = make_identity(9201, 1, 1280, 720, kRows, kDim);
        const auto id2 = make_identity(9202, 1, 1280, 720, kRows, kDim);
        const auto src1 = make_source_bytes(31, 512);
        const auto src2 = make_source_bytes(32, 512);

        LazyImageRowSlice retained_slice{};
        {
            auto s1 = cache.begin_request(7);
            CHECK(cache.register_span(s1, id1, 0, src1).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(s1, 0).status == LazyImageStatus::Ok);
            auto acq = cache.acquire_rows_for_chunk(s1, 0, 16, enc);
            CHECK(acq.status == LazyImageStatus::Ok && acq.slices.size() == 1);
            retained_slice = std::move(acq.slices[0]);
            // Release request-level pin AND close RequestSession while STILL holding retained_slice!
            CHECK(cache.release_consumed_before(s1, 16, true) == LazyImageStatus::Ok);
        }

        // Request is closed, yet retained_slice STILL pins resident_row_bytes under the 1-image cap!
        {
            const auto st = cache.stats();
            CHECK(st.active_requests == 0);
            CHECK(st.active_slice_leases == 1);
            CHECK(st.pinned_entry_count == 1);
            CHECK(st.resident_row_bytes == kImgRowBytes);
            CHECK(cache.has_resident_rows(7, id1));
        }

        // Another request trying to materialize id2 MUST fail RowBudgetExceeded (cannot evict leased id1!).
        {
            auto s2 = cache.begin_request(8);
            CHECK(cache.register_span(s2, id2, 0, src2).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(s2, 0).status == LazyImageStatus::Ok);
            CHECK(cache.acquire_rows_for_chunk(s2, 0, 16, enc).status == LazyImageStatus::RowBudgetExceeded);
            CHECK(cache.stats().resident_row_bytes == kImgRowBytes);
            CHECK(cache.stats().pinned_eviction_skips >= 1);
            CHECK(retained_slice.data()[0] == expected_row_value(id1, src1, 0, 0, 33));
        }

        // Move retained_slice onto an async consumer thread; once dropped there, id2 immediately succeeds!
        std::atomic<bool> async_started{false};
        std::atomic<bool> async_release{false};
        std::thread consumer([slice = std::move(retained_slice), &async_started, &async_release, &id1, &src1]() mutable {
            async_started.store(true, std::memory_order_release);
            while (!async_release.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            CHECK(slice.data()[0] == expected_row_value(id1, src1, 0, 0, 33));
            // slice drops on thread exit, releasing RowLease cleanly!
        });
        while (!async_started.load(std::memory_order_acquire)) std::this_thread::yield();
        CHECK(cache.stats().active_slice_leases == 1);
        async_release.store(true, std::memory_order_release);
        consumer.join();

        CHECK(cache.stats().active_slice_leases == 0);
        CHECK(cache.stats().pinned_entry_count == 0);

        // Now id2 evicts id1 cleanly; retain slice2 across cache.shutdown() (zero deadlock, zero UAF, bytes stay accounted!).
        LazyImageRowSlice slice2{};
        {
            auto s2 = cache.begin_request(8);
            CHECK(cache.register_span(s2, id2, 0, src2).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(s2, 0).status == LazyImageStatus::Ok);
            auto acq2 = cache.acquire_rows_for_chunk(s2, 0, 16, enc);
            CHECK(acq2.status == LazyImageStatus::Ok && acq2.slices.size() == 1);
            slice2 = std::move(acq2.slices[0]);
        }
        cache.shutdown();
        CHECK(!cache.enabled());
        CHECK(cache.stats().active_slice_leases == 1);
        CHECK(cache.stats().resident_row_bytes == kImgRowBytes);
        CHECK(slice2.data()[0] == expected_row_value(id2, src2, 0, 0, 33));

        // Dropping slice2 after shutdown() releases the detached entry cleanly to 0 bytes!
        slice2 = LazyImageRowSlice{};
        CHECK(cache.stats().active_slice_leases == 0);
        CHECK(cache.stats().resident_row_bytes == 0);
        CHECK(cache.stats().resident_entry_count == 0);

        // Retained slice outliving ~LazyImageRowCache() completely (weak_ptr<Core> safety + zero ASan leak)!
        LazyImageRowSlice outlived{};
        {
            auto ephemeral = std::make_unique<LazyImageRowCache>(cfg);
            auto se = ephemeral->begin_request(9);
            CHECK(ephemeral->register_span(se, id1, 0, src1).status == LazyImageStatus::Ok);
            CHECK(ephemeral->plan_replay(se, 0).status == LazyImageStatus::Ok);
            auto ae = ephemeral->acquire_rows_for_chunk(se, 0, 16, enc);
            CHECK(ae.status == LazyImageStatus::Ok && ae.slices.size() == 1);
            outlived = std::move(ae.slices[0]);
            se.close();
        } // ephemeral destroyed while outlived is still alive!
        CHECK(outlived.data()[0] == expected_row_value(id1, src1, 0, 0, 33));
        outlived = LazyImageRowSlice{};
    }
}

// Wave AW concurrency hardening regressions:
//   (a) Deterministic time-bounded join tests for shutdown() AND configure() during:
//       - an active RequestSession (verifying old-generation end_request() drains cleanly without deadlock), and
//       - a blocked in-flight encoder (verifying wait on BOTH active_encodes == 0 && active_requests == 0).
//   (b) Deterministic blocked-encoder + concurrent drop / replace / session-close tests proving deduplicated
//       RAII SourceRefLease accounting keeps physical source bytes strictly <= cap across all races!
void test_wave_aw_shutdown_configure_drain_and_inflight_source_leases() {
    constexpr int32_t kRows = 16;
    constexpr int32_t kDim = 32;
    constexpr size_t kImgRowBytes = size_t(kRows) * size_t(kDim) * sizeof(float); // 2048 B
    constexpr auto kJoinTimeout = std::chrono::seconds(5);

    auto make_cfg = [&](size_t src_cap) {
        LazyImageRowCacheConfig cfg{};
        cfg.enabled = true;
        cfg.max_resident_row_bytes = kImgRowBytes * 4u;
        cfg.max_request_source_bytes = src_cap;
        cfg.max_total_source_bytes = src_cap;
        return cfg;
    };

    // Helper: deterministic gate (signal + wait) for zero-sleep synchronization.
    struct Gate {
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
        void signal() {
            {
                std::lock_guard<std::mutex> lk(mu);
                open = true;
            }
            cv.notify_all();
        }
        bool wait_for(std::chrono::seconds dur) {
            std::unique_lock<std::mutex> lk(mu);
            return cv.wait_for(lk, dur, [&] { return open; });
        }
    };

    // ---- (a1) shutdown() AND configure() during an active RequestSession (time-bounded join) ----
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_configure = (mode == 1);
        LazyImageRowCache cache(make_cfg(2048u));

        Gate session_opened;
        Gate allow_close;
        const auto id1 = make_identity(9301 + mode, 1, 1280, 720, kRows, kDim);
        const auto src1 = make_source_bytes(41 + mode, 512);

        std::thread worker([&]() {
            auto sess = cache.begin_request(100 + static_cast<uint64_t>(mode));
            CHECK(sess.valid());
            CHECK(cache.register_span(sess, id1, 0, src1).status == LazyImageStatus::Ok);
            session_opened.signal();
            CHECK(allow_close.wait_for(kJoinTimeout));
            // While draining, new ops on the active session fail closed with Disabled,
            // yet closing the old-generation session STILL decrements active_requests & notifies drain_cv!
            CHECK(cache.register_span(sess, make_identity(9399, 1, 1280, 720, kRows, kDim), 64, src1).status ==
                  LazyImageStatus::Disabled);
            sess.close();
        });

        CHECK(session_opened.wait_for(kJoinTimeout));
        CHECK(cache.stats().active_requests == 1);

        std::promise<void> drain_started;
        std::promise<void> drain_done;
        auto drain_done_fut = drain_done.get_future();
        std::thread drainer([&]() {
            drain_started.set_value();
            if (is_configure) {
                CHECK(cache.configure(make_cfg(4096u)));
            } else {
                cache.shutdown();
            }
            drain_done.set_value();
        });

        drain_started.get_future().wait();
        // Wait deterministically until shutdown()/configure() has disabled new ops (enabled() == false).
        const auto deadline = std::chrono::steady_clock::now() + kJoinTimeout;
        while (cache.enabled() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        CHECK(!cache.enabled());
        // New begin_request() must be rejected while draining!
        CHECK(!cache.begin_request(999).valid());
        // Drain must NOT have returned early while active_requests == 1.
        CHECK(drain_done_fut.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout);

        // Allow active session to close -> shutdown()/configure() MUST finish promptly (no deadlock!).
        allow_close.signal();
        const bool finished_in_time = (drain_done_fut.wait_for(kJoinTimeout) == std::future_status::ready);
        CHECK(finished_in_time);
        worker.join();
        drainer.join();

        const auto st = cache.stats();
        CHECK(st.active_requests == 0);
        CHECK(st.active_encodes == 0);
        CHECK(st.active_source_leases == 0);
        CHECK(st.active_request_source_bytes == 0);
        if (is_configure) {
            CHECK(cache.enabled());
            auto fresh = cache.begin_request(200);
            CHECK(fresh.valid());
            fresh.close();
            cache.shutdown();
        } else {
            CHECK(!cache.enabled());
        }
    }

    // ---- (a2) shutdown() AND configure() during a blocked in-flight encode (time-bounded join) ----
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_configure = (mode == 1);
        LazyImageRowCache cache(make_cfg(2048u));
        const auto id1 = make_identity(9401 + mode, 1, 1280, 720, kRows, kDim);
        const auto src1 = make_source_bytes(51 + mode, 600);

        Gate enc_entered;
        Gate allow_enc_finish;
        Gate allow_sess_close;

        auto blocking_enc = [&](const LazyImageIdentity& id,
                                std::span<const uint8_t> s,
                                std::vector<float>& out) -> bool {
            enc_entered.signal();
            CHECK(allow_enc_finish.wait_for(kJoinTimeout));
            out.assign(static_cast<size_t>(id.row_count) * static_cast<size_t>(id.embed_dim),
                       static_cast<float>(s.size()));
            return true;
        };

        std::thread worker([&]() {
            auto sess = cache.begin_request(300 + static_cast<uint64_t>(mode));
            CHECK(sess.valid());
            CHECK(cache.register_span(sess, id1, 0, src1).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);
            const auto acq = cache.acquire_rows_for_chunk(sess, 0, 16, blocking_enc);
            // Cancelled or Disabled because shutdown()/configure() set stop=true & cancel_all=true!
            CHECK(acq.status == LazyImageStatus::Cancelled || acq.status == LazyImageStatus::Disabled);
            CHECK(allow_sess_close.wait_for(kJoinTimeout));
            sess.close();
        });

        CHECK(enc_entered.wait_for(kJoinTimeout));
        CHECK(cache.stats().active_encodes == 1);
        CHECK(cache.stats().active_requests == 1);
        CHECK(cache.stats().active_source_leases == 2); // span + encoder (deduplicated!)
        CHECK(cache.stats().active_request_source_bytes == 600u);

        std::promise<void> drain_done;
        auto drain_done_fut = drain_done.get_future();
        std::thread drainer([&]() {
            if (is_configure) {
                CHECK(cache.configure(make_cfg(4096u)));
            } else {
                cache.shutdown();
            }
            drain_done.set_value();
        });

        const auto deadline = std::chrono::steady_clock::now() + kJoinTimeout;
        while (cache.enabled() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        CHECK(!cache.enabled());
        CHECK(drain_done_fut.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout);

        // Unblock encoder first; drain must STILL wait until active_requests == 0!
        allow_enc_finish.signal();
        const auto enc_deadline = std::chrono::steady_clock::now() + kJoinTimeout;
        while (cache.stats().active_encodes != 0 && std::chrono::steady_clock::now() < enc_deadline) {
            std::this_thread::yield();
        }
        CHECK(cache.stats().active_encodes == 0);
        CHECK(drain_done_fut.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout);

        // Now release session -> drain finishes cleanly within timeout!
        allow_sess_close.signal();
        CHECK(drain_done_fut.wait_for(kJoinTimeout) == std::future_status::ready);
        worker.join();
        drainer.join();

        const auto st = cache.stats();
        CHECK(st.active_encodes == 0);
        CHECK(st.active_requests == 0);
        CHECK(st.active_source_leases == 0);
        CHECK(st.active_request_source_bytes == 0);
        CHECK(st.reserved_row_bytes == 0);
        if (is_configure) {
            CHECK(cache.enabled());
            cache.shutdown();
        }
    }

    // ---- (b) Blocked-encoder + concurrent drop / replace / session-close physical source cap proof ----
    {
        constexpr size_t kCap = 1000u;
        LazyImageRowCache cache(make_cfg(kCap));

        const auto id0 = make_identity(9501, 1, 1280, 720, kRows, kDim);
        const auto id1 = make_identity(9502, 1, 1280, 720, kRows, kDim);
        const auto id2 = make_identity(9503, 1, 1280, 720, kRows, kDim);
        const auto src600 = make_source_bytes(61, 600);
        const auto src500 = make_source_bytes(62, 500);
        const auto src400 = make_source_bytes(63, 400);
        const auto src100 = make_source_bytes(64, 100);

        // Case 1: release_consumed_before(..., drop_sources=true) during blocked encode!
        {
            Gate enc_entered;
            Gate allow_enc_finish;
            auto sess = cache.begin_request(401);
            CHECK(cache.register_span(sess, id0, 0, src600).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);
            CHECK(cache.stats().active_request_source_bytes == 600u);
            CHECK(cache.stats().active_source_leases == 1);

            std::thread enc_thr([&]() {
                auto enc = [&](const LazyImageIdentity& id,
                               std::span<const uint8_t> s,
                               std::vector<float>& out) -> bool {
                    CHECK(s.size() == 600u);
                    enc_entered.signal();
                    CHECK(allow_enc_finish.wait_for(kJoinTimeout));
                    out.assign(static_cast<size_t>(id.row_count) * static_cast<size_t>(id.embed_dim), 1.0f);
                    return true;
                };
                const auto r = cache.acquire_rows_for_chunk(sess, 0, 16, enc);
                CHECK(r.status == LazyImageStatus::Ok);
            });

            CHECK(enc_entered.wait_for(kJoinTimeout));
            // Span + in-flight encoder share the SAME physical AccountedSource (2 leases, STILL 600 B!).
            CHECK(cache.stats().active_source_leases == 2);
            CHECK(cache.stats().active_request_source_bytes == 600u);

            // Drop span's source while encoder is STILL blocked: lease drops 2 -> 1, bytes MUST stay 600 B!
            CHECK(cache.release_consumed_before(sess, 16, /*drop_sources=*/true) == LazyImageStatus::Ok);
            CHECK(cache.stats().active_source_leases == 1);
            CHECK(cache.stats().active_request_source_bytes == 600u);

            // 600 (in-flight) + 500 > 1000 cap -> MUST fail SourceBudgetExceeded!
            CHECK(cache.register_span(sess, id1, 32, src500).status == LazyImageStatus::SourceBudgetExceeded);
            CHECK(cache.stats().active_request_source_bytes == 600u);

            // 600 (in-flight) + 400 == 1000 cap -> succeeds; physical bytes stay strictly <= 1000!
            CHECK(cache.register_span(sess, id1, 32, src400).status == LazyImageStatus::Ok);
            CHECK(cache.stats().active_request_source_bytes == 1000u);
            CHECK(cache.stats().peak_request_source_bytes <= kCap);

            // Unblock encoder -> old 600 B lease hits 0 -> bytes drop cleanly 1000 -> 400!
            allow_enc_finish.signal();
            enc_thr.join();
            CHECK(cache.stats().active_request_source_bytes == 400u);
            CHECK(cache.stats().active_source_leases == 1);
            sess.close();
            CHECK(cache.stats().active_request_source_bytes == 0);
            CHECK(cache.stats().active_source_leases == 0);
            CHECK(cache.stats().peak_request_source_bytes <= kCap);
        }

        // Case 2: attach_span_source() replacement during blocked encode!
        {
            Gate enc_entered;
            Gate allow_enc_finish;
            auto sess = cache.begin_request(402);
            const auto reg = cache.register_span(sess, id1, 0, src600);
            CHECK(reg.status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(sess, 0).status == LazyImageStatus::Ok);

            std::thread enc_thr([&]() {
                auto enc = [&](const LazyImageIdentity& id,
                               std::span<const uint8_t> s,
                               std::vector<float>& out) -> bool {
                    CHECK(s.size() == 600u);
                    enc_entered.signal();
                    CHECK(allow_enc_finish.wait_for(kJoinTimeout));
                    out.assign(static_cast<size_t>(id.row_count) * static_cast<size_t>(id.embed_dim), 2.0f);
                    return true;
                };
                const auto r = cache.acquire_rows_for_chunk(sess, 0, 16, enc);
                CHECK(r.status == LazyImageStatus::Ok);
            });

            CHECK(enc_entered.wait_for(kJoinTimeout));
            CHECK(cache.stats().active_request_source_bytes == 600u);

            // Replacing 600 B with 500 B while old 600 B is pinned by encoder would hit 1100 > 1000 -> rejected!
            CHECK(cache.attach_span_source(sess, reg.span_index, src500) == LazyImageStatus::SourceBudgetExceeded);
            CHECK(cache.stats().active_request_source_bytes == 600u);

            // Replacing 600 B with 400 B fits exactly (600 old in encoder + 400 new in span == 1000)!
            CHECK(cache.attach_span_source(sess, reg.span_index, src400) == LazyImageStatus::Ok);
            CHECK(cache.stats().active_request_source_bytes == 1000u);
            CHECK(cache.stats().active_source_leases == 2); // 1 encoder on old + 1 span on new

            // Any further addition while encoder still holds old 600 B MUST fail!
            CHECK(cache.register_span(sess, id2, 64, src100).status == LazyImageStatus::SourceBudgetExceeded);
            CHECK(cache.stats().peak_request_source_bytes <= kCap);

            // Unblock encoder -> old 600 B released -> drops 1000 -> 400 -> now 600 B fits cleanly!
            allow_enc_finish.signal();
            enc_thr.join();
            CHECK(cache.stats().active_request_source_bytes == 400u);
            CHECK(cache.register_span(sess, id2, 64, src600).status == LazyImageStatus::Ok);
            CHECK(cache.stats().active_request_source_bytes == 1000u);
            CHECK(cache.stats().peak_request_source_bytes <= kCap);
            sess.close();
            CHECK(cache.stats().active_request_source_bytes == 0);
        }

        // Case 3: end_request() / session.close() during blocked encode -> global cap STILL holds old bytes!
        {
            Gate enc_entered;
            Gate allow_enc_finish;
            auto s1 = cache.begin_request(403);
            CHECK(cache.register_span(s1, id2, 0, src600).status == LazyImageStatus::Ok);
            CHECK(cache.plan_replay(s1, 0).status == LazyImageStatus::Ok);

            std::thread enc_thr([&]() {
                auto enc = [&](const LazyImageIdentity& id,
                               std::span<const uint8_t> s,
                               std::vector<float>& out) -> bool {
                    CHECK(s.size() == 600u);
                    enc_entered.signal();
                    CHECK(allow_enc_finish.wait_for(kJoinTimeout));
                    out.assign(static_cast<size_t>(id.row_count) * static_cast<size_t>(id.embed_dim), 3.0f);
                    return true;
                };
                const auto r = cache.acquire_rows_for_chunk(s1, 0, 16, enc);
                // Session s1 closed while encode was in flight -> Phase 3 fails closed with RequestClosed!
                CHECK(r.status == LazyImageStatus::RequestClosed);
            });

            CHECK(enc_entered.wait_for(kJoinTimeout));
            // Close s1 while encoder STILL holds the 600 B SourceRefLease!
            s1.close();
            CHECK(cache.stats().active_requests == 0);
            CHECK(cache.stats().active_encodes == 1);
            CHECK(cache.stats().active_source_leases == 1);
            CHECK(cache.stats().active_request_source_bytes == 600u);

            // Concurrent session s2 MUST NOT overrun the 1000 B physical cap!
            auto s2 = cache.begin_request(404);
            CHECK(cache.register_span(s2, id0, 0, src500).status == LazyImageStatus::SourceBudgetExceeded);
            CHECK(cache.register_span(s2, id0, 0, src400).status == LazyImageStatus::Ok);
            CHECK(cache.stats().active_request_source_bytes == 1000u);
            CHECK(cache.stats().peak_request_source_bytes <= kCap);

            allow_enc_finish.signal();
            enc_thr.join();
            CHECK(cache.stats().active_request_source_bytes == 400u);
            CHECK(cache.stats().active_source_leases == 1);
            s2.close();
            CHECK(cache.stats().active_request_source_bytes == 0);
            CHECK(cache.stats().active_source_leases == 0);
            CHECK(cache.stats().peak_request_source_bytes <= kCap);
        }

        cache.shutdown();
    }

    // ---- (c) Wave AZ: concurrent configure() + shutdown() barrier serialization while old request closes ----
    for (int iter = 0; iter < 4; ++iter) {
        LazyImageRowCache cache(make_cfg(2048u));
        Gate req_opened;
        Gate allow_req_close;
        Gate life_go;
        std::atomic<int> life_ready{0};

        const auto id0 = make_identity(9601 + iter, 1, 1280, 720, kRows, kDim);
        const auto src0 = make_source_bytes(71 + iter, 512);

        std::thread req_thr([&]() {
            auto s = cache.begin_request(500 + static_cast<uint64_t>(iter));
            CHECK(s.valid());
            CHECK(cache.register_span(s, id0, 0, src0).status == LazyImageStatus::Ok);
            req_opened.signal();
            CHECK(allow_req_close.wait_for(kJoinTimeout));
            s.close();
        });
        CHECK(req_opened.wait_for(kJoinTimeout));

        std::promise<void> cfg_done, shut_done;
        auto cfg_fut = cfg_done.get_future();
        auto shut_fut = shut_done.get_future();

        std::thread cfg_thr([&]() {
            life_ready.fetch_add(1, std::memory_order_release);
            CHECK(life_go.wait_for(kJoinTimeout));
            CHECK(cache.configure(make_cfg(4096u)));
            cfg_done.set_value();
        });
        std::thread shut_thr([&]() {
            life_ready.fetch_add(1, std::memory_order_release);
            CHECK(life_go.wait_for(kJoinTimeout));
            cache.shutdown();
            shut_done.set_value();
        });

        while (life_ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
        life_go.signal();

        // Wait until first lifecycle op enters drain (disables cache), then close old request!
        const auto dl = std::chrono::steady_clock::now() + kJoinTimeout;
        while (cache.enabled() && std::chrono::steady_clock::now() < dl) std::this_thread::yield();
        allow_req_close.signal();

        // Both concurrent configure() and shutdown() MUST serialize cleanly and finish promptly!
        CHECK(cfg_fut.wait_for(kJoinTimeout) == std::future_status::ready);
        CHECK(shut_fut.wait_for(kJoinTimeout) == std::future_status::ready);
        req_thr.join();
        cfg_thr.join();
        shut_thr.join();

        const auto st = cache.stats();
        CHECK(st.active_requests == 0);
        CHECK(st.active_encodes == 0);
        CHECK(st.active_source_leases == 0);
        CHECK(st.active_request_source_bytes == 0);
        cache.shutdown();
    }

    // ---- (d) Wave AZ: strict physical source cap during drop (charged until AFTER buffer frees outside mu!) ----
    {
        constexpr size_t kCap = 1000u;
        LazyImageRowCache cache(make_cfg(kCap));
        const auto id0 = make_identity(9701, 1, 1280, 720, kRows, kDim);
        const auto id1 = make_identity(9702, 1, 1280, 720, kRows, kDim);
        const auto id2 = make_identity(9703, 1, 1280, 720, kRows, kDim);
        const auto src600 = make_source_bytes(81, 600);
        const auto src500 = make_source_bytes(82, 500);
        const auto src400 = make_source_bytes(83, 400);

        Gate in_free_window;
        Gate allow_free;
        std::atomic<bool> arm_pause{false};
        cache.set_allocation_fault_injector([&](const char* site) {
            if (arm_pause.load(std::memory_order_acquire) &&
                std::strcmp(site, "source_free_before_reclaim") == 0) {
                arm_pause.store(false, std::memory_order_release);
                in_free_window.signal();
                CHECK(allow_free.wait_for(kJoinTimeout));
            }
        });

        auto s1 = cache.begin_request(601);
        auto s2 = cache.begin_request(602);
        CHECK(cache.register_span(s1, id0, 0, src600).status == LazyImageStatus::Ok);
        CHECK(cache.stats().active_request_source_bytes == 600u);

        // Thread A drops s1's 600 B source and pauses BEFORE the physical vector is freed outside mu!
        arm_pause.store(true, std::memory_order_release);
        std::thread dropper([&]() {
            CHECK(cache.release_consumed_before(s1, 16, /*drop_sources=*/true) == LazyImageStatus::Ok);
        });

        CHECK(in_free_window.wait_for(kJoinTimeout));
        // Physical 600 B buffer is STILL alive in `to_free` -> MUST still be charged against cap!
        CHECK(cache.stats().active_request_source_bytes == 600u);
        CHECK(cache.register_span(s2, id1, 0, src500).status == LazyImageStatus::SourceBudgetExceeded);
        CHECK(cache.register_span(s2, id1, 0, src400).status == LazyImageStatus::Ok);
        CHECK(cache.stats().active_request_source_bytes == 1000u);
        CHECK(cache.stats().peak_request_source_bytes <= kCap);

        // Unpause dropper -> physical buffer frees FIRST, then pending-free bytes release (1000 -> 400)!
        allow_free.signal();
        dropper.join();
        CHECK(cache.stats().active_request_source_bytes == 400u);
        CHECK(cache.register_span(s2, id2, 32, src600).status == LazyImageStatus::Ok);
        CHECK(cache.stats().active_request_source_bytes == 1000u);
        CHECK(cache.stats().peak_request_source_bytes <= kCap);

        s1.close();
        s2.close();
        CHECK(cache.stats().active_request_source_bytes == 0u);
        cache.shutdown();
    }
}

} // namespace

int main() {
    test_default_off_opt_in_and_env_contract();
    test_screenshot_agent_4_16_40_100_turns_bounded_rss();
    test_six_concurrent_growing_conversations_zero_leakage();
    test_identity_distinction_position_geometry_projector_precision_epoch();
    test_partial_image_straddle_forced_prefix_miss_and_rollback_replay();
    test_fault_injection_oversize_failed_encode_cancel_and_exceptions();
    test_wave_at_zero_alloc_foreign_handle_and_row_slice_leases();
    test_wave_aw_shutdown_configure_drain_and_inflight_source_leases();

    const int checks = g_checks.load(std::memory_order_relaxed);
    const int failures = g_failures.load(std::memory_order_relaxed);
    std::printf("LAZY_IMAGE_ROW_CACHE_702_CPU %s checks=%d failures=%d\n",
                failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
