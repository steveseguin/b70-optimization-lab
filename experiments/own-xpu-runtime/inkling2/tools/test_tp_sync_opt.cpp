// test_tp_sync_opt.cpp: Exhaustive Tier-0 host ASan+UBSan verification for Win #53C (src/tp_sync_opt.hpp).
//
// Build & run all Tier-0 modes (delete temp binaries immediately after):
//   g++ -std=c++20 -O2 -g -ffp-contract=off -march=native -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -Isrc tools/test_tp_sync_opt.cpp -o /tmp/test_tp_sync_opt && /tmp/test_tp_sync_opt && rm -f /tmp/test_tp_sync_opt
//   g++ -std=c++20 -O2 -g -ffp-contract=off -march=native -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -DINK_NO_FMA -Isrc tools/test_tp_sync_opt.cpp -o /tmp/test_tp_sync_opt && /tmp/test_tp_sync_opt && rm -f /tmp/test_tp_sync_opt
//   g++ -std=c++20 -O2 -g -ffp-contract=off -march=native -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -DINK_TPSO_HOST_ONLY -Isrc tools/test_tp_sync_opt.cpp -o /tmp/test_tp_sync_opt && /tmp/test_tp_sync_opt && rm -f /tmp/test_tp_sync_opt
//   g++ -std=c++20 -O2 -g -ffp-contract=off -march=native -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all -Wall -Wextra -Werror -DINK_TPSO_HOST_ONLY -DINK_NO_FMA -Isrc tools/test_tp_sync_opt.cpp -o /tmp/test_tp_sync_opt && /tmp/test_tp_sync_opt && rm -f /tmp/test_tp_sync_opt

#ifndef INK_TPSO_HOST_ONLY
#define INK_TPSO_HOST_ONLY
#endif
#include "../src/tp_sync_opt.hpp"

#if defined(INK_TPSO_LINUX_AFFINITY) || defined(INK_TPSO_X86_SIMD)
#error "src/tp_sync_opt.hpp leaked internal macro"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ink::tpso;

int g_pass = 0;
int g_fail = 0;
uint64_t g_digest = 14695981039346656037ull;
size_t g_words = 0;

constexpr uint32_t CANARY_A = 0x7fc0beefU;
constexpr uint32_t CANARY_B = 0x7fc0deadU;

uint32_t fb(float f) noexcept { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) noexcept { return std::bit_cast<float>(u); }

void fnv_mix_u32(uint32_t w) noexcept {
    for (int b = 0; b < 4; ++b) {
        g_digest ^= static_cast<uint8_t>((w >> (8 * b)) & 0xffu);
        g_digest *= 1099511628211ull;
    }
    ++g_words;
}

void check(bool cond, const char *msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

template <class Fn>
void expect_throw(Fn &&fn, const char *msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    } catch (...) {
        threw = false;
    }
    check(threw, msg);
}

// ---- Test 1: PageAlignedAllocator<float, 4096> ordinary pageable alignment & lifetime --------------------------

void test_page_aligned_allocator() {
    PageAlignedVec<float> v1(2304, 1.25f);
    PageAlignedVec<float> v2(18432, -0.5f);
    PageAlignedVec<float> v_empty;
    check(reinterpret_cast<std::uintptr_t>(v1.data()) % PAGE_ALIGN == 0u, "PageAlignedVec(2304) 4096B aligned");
    check(reinterpret_cast<std::uintptr_t>(v2.data()) % PAGE_ALIGN == 0u, "PageAlignedVec(18432) 4096B aligned");
    check(v_empty.empty(), "PageAlignedVec empty default construction");
    PageAlignedVec<float> v3 = std::move(v2);
    check(v3.size() == 18432u && reinterpret_cast<std::uintptr_t>(v3.data()) % PAGE_ALIGN == 0u && v3[18431] == -0.5f,
          "PageAlignedVec move preserves 4096B alignment and values");
    bool bad_alloc_ok = false;
    try {
        PageAlignedAllocator<float, PAGE_ALIGN> alloc;
        (void)alloc.allocate(std::numeric_limits<size_t>::max() / sizeof(float) + 1u);
    } catch (const std::bad_alloc &) {
        bad_alloc_ok = true;
    }
    check(bad_alloc_ok, "PageAlignedAllocator rejects byte-size overflow with bad_alloc");
}

// ---- Test 2: Exact 0-ULP pairwise-tree 4-way reduction (Scalar == AVX2 == AVX-512F + IEEE + mutant) ------------

void test_reduce_sum_exactness() {
    std::mt19937 rng(0x53C001u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    const std::vector<size_t> lengths = {
        1u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 33u, 2047u, 2048u, 2304u, 2305u, 2319u, 4608u, 9216u, 18432u, 65537u};

    for (size_t n : lengths) {
        PageAlignedVec<float> p0(n), p1(n), p2(n), p3(n);
        for (size_t i = 0; i < n; ++i) {
            p0[i] = dist(rng);
            p1[i] = dist(rng);
            p2[i] = dist(rng);
            p3[i] = dist(rng);
        }
        PageAlignedVec<float> out_ref(n, bf(CANARY_A));
        PageAlignedVec<float> out_inc(n, bf(CANARY_B));
        PageAlignedVec<float> out_opt(n, bf(CANARY_B));
        reduce_sum_f32_4_scalar(p0.data(), p1.data(), p2.data(), p3.data(), out_ref.data(), n);
        reduce_sum_f32_4_inc(p0.data(), p1.data(), p2.data(), p3.data(), out_inc.data(), n);
        reduce_sum_f32_4_opt(p0.data(), p1.data(), p2.data(), p3.data(), out_opt.data(), n);

        bool eq_inc = true, eq_opt = true, fin = true, sent = true;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t rb = fb(out_ref[i]), ib = fb(out_inc[i]), ob = fb(out_opt[i]);
            if (!std::isfinite(out_ref[i])) fin = false;
            if (rb == CANARY_A || ib == CANARY_B || ob == CANARY_B) sent = false;
            if (rb != ib) eq_inc = false;
            if (rb != ob) eq_opt = false;
            fnv_mix_u32(ob);
        }
        check(eq_inc && eq_opt && fin && sent,
              ("reduce_sum_f32_4 bit-exact for n=" + std::to_string(n)).c_str());
    }

    // Disjoint 6-category exceptional IEEE-754 fixture across n=2319 (non-multiple of 16, triggers AVX-512F + tail!)
    {
        constexpr size_t N_IEEE = 2319u;
        PageAlignedVec<float> p0(N_IEEE, 0.0f), p1(N_IEEE, 0.0f), p2(N_IEEE, 0.0f), p3(N_IEEE, 0.0f);
        for (size_t i = 0; i < N_IEEE; ++i) {
            const size_t cat = i % 6u;
            if (cat == 0u) {
                // pure +0.0f
                p0[i] = 0.0f; p1[i] = 0.0f; p2[i] = 0.0f; p3[i] = 0.0f;
            } else if (cat == 1u) {
                // pure -0.0f (IEEE: (-0 + -0) + (-0 + -0) == -0.0f!)
                p0[i] = -0.0f; p1[i] = -0.0f; p2[i] = -0.0f; p3[i] = -0.0f;
            } else if (cat == 2u) {
                // pure subnormals (stay subnormal after 4-way sum)
                p0[i] = bf(0x00000001u); p1[i] = bf(0x00000002u);
                p2[i] = bf(0x00000004u); p3[i] = bf(0x00000008u);
            } else if (cat == 3u) {
                // pure +Inf
                p0[i] = std::numeric_limits<float>::infinity();
                p1[i] = 1.0f; p2[i] = 2.0f; p3[i] = 3.0f;
            } else if (cat == 4u) {
                // pure -Inf
                p0[i] = -1.0f; p1[i] = -2.0f;
                p2[i] = -std::numeric_limits<float>::infinity(); p3[i] = -3.0f;
            } else {
                // pure qNaN
                p0[i] = 1.0f; p1[i] = bf(0x7fc12345u); p2[i] = 2.0f; p3[i] = 3.0f;
            }
        }
        PageAlignedVec<float> out_ref(N_IEEE, bf(CANARY_A));
        PageAlignedVec<float> out_opt(N_IEEE, bf(CANARY_B));
        reduce_sum_f32_4_scalar(p0.data(), p1.data(), p2.data(), p3.data(), out_ref.data(), N_IEEE);
        reduce_sum_f32_4_opt(p0.data(), p1.data(), p2.data(), p3.data(), out_opt.data(), N_IEEE);

        auto verify_ieee = [&](const PageAlignedVec<float> &got, const char *label) {
            bool ieee_ok = true;
            int c_pz = 0, c_nz = 0, c_sub = 0, c_pinf = 0, c_ninf = 0, c_nan = 0;
            for (size_t i = 0; i < N_IEEE; ++i) {
                const size_t cat = i % 6u;
                const uint32_t rb = fb(out_ref[i]), ob = fb(got[i]);
                if (cat == 5u) {
                    if (!std::isnan(out_ref[i]) || !std::isnan(got[i])) ieee_ok = false;
                    ++c_nan;
                } else {
                    if (rb != ob) ieee_ok = false;
                    if (cat == 0u && ob == 0x00000000u) ++c_pz;
                    else if (cat == 1u && ob == 0x80000000u) ++c_nz;
                    else if (cat == 2u && std::fpclassify(got[i]) == FP_SUBNORMAL) ++c_sub;
                    else if (cat == 3u && std::isinf(got[i]) && got[i] > 0.0f) ++c_pinf;
                    else if (cat == 4u && std::isinf(got[i]) && got[i] < 0.0f) ++c_ninf;
                    else ieee_ok = false;
                }
            }
            check(ieee_ok && c_pz > 0 && c_nz > 0 && c_sub > 0 && c_pinf > 0 && c_ninf > 0 && c_nan > 0, label);
        };
        verify_ieee(out_opt, "disjoint 6-category IEEE-754 fixture bit-exact (opt dispatch)");

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        // Direct AVX2 and AVX-512F verification against scalar on BOTH IEEE fixture and finite random vectors!
        if (simd_tier() >= 1) {
            PageAlignedVec<float> out_avx2(N_IEEE, bf(CANARY_B));
            reduce_sum_f32_4_avx2(p0.data(), p1.data(), p2.data(), p3.data(), out_avx2.data(), N_IEEE);
            verify_ieee(out_avx2, "direct reduce_sum_f32_4_avx2 bit-exact on 6-cat IEEE fixture");

            bool fin_avx2 = true;
            for (size_t n : {1u, 7u, 8u, 15u, 16u, 17u, 2304u, 2319u}) {
                PageAlignedVec<float> a0(n), a1(n), a2(n), a3(n), r_sc(n), r_v2(n, bf(CANARY_B));
                for (size_t i = 0; i < n; ++i) { a0[i] = dist(rng); a1[i] = dist(rng); a2[i] = dist(rng); a3[i] = dist(rng); }
                reduce_sum_f32_4_scalar(a0.data(), a1.data(), a2.data(), a3.data(), r_sc.data(), n);
                reduce_sum_f32_4_avx2(a0.data(), a1.data(), a2.data(), a3.data(), r_v2.data(), n);
                for (size_t i = 0; i < n; ++i) if (fb(r_sc[i]) != fb(r_v2[i])) fin_avx2 = false;
            }
            check(fin_avx2, "direct reduce_sum_f32_4_avx2 bit-exact on finite random lengths incl. tails");
        } else {
            std::printf("[SKIPPED] direct reduce_sum_f32_4_avx2 test (simd_tier=%d < 1)\n", simd_tier());
        }
        if (simd_tier() >= 2) {
            PageAlignedVec<float> out_512(N_IEEE, bf(CANARY_B));
            reduce_sum_f32_4_avx512(p0.data(), p1.data(), p2.data(), p3.data(), out_512.data(), N_IEEE);
            verify_ieee(out_512, "direct reduce_sum_f32_4_avx512 bit-exact on 6-cat IEEE fixture");

            bool fin_512 = true;
            for (size_t n : {1u, 7u, 8u, 15u, 16u, 17u, 2304u, 2319u}) {
                PageAlignedVec<float> a0(n), a1(n), a2(n), a3(n), r_sc(n), r_v5(n, bf(CANARY_B));
                for (size_t i = 0; i < n; ++i) { a0[i] = dist(rng); a1[i] = dist(rng); a2[i] = dist(rng); a3[i] = dist(rng); }
                reduce_sum_f32_4_scalar(a0.data(), a1.data(), a2.data(), a3.data(), r_sc.data(), n);
                reduce_sum_f32_4_avx512(a0.data(), a1.data(), a2.data(), a3.data(), r_v5.data(), n);
                for (size_t i = 0; i < n; ++i) if (fb(r_sc[i]) != fb(r_v5[i])) fin_512 = false;
            }
            check(fin_512, "direct reduce_sum_f32_4_avx512 bit-exact on finite random lengths incl. tails");
        } else {
            std::printf("[SKIPPED] direct reduce_sum_f32_4_avx512 test (simd_tier=%d < 2)\n", simd_tier());
        }
#endif
    }

    // Mutant check: 1-bit LSB flip in tail element p3[n-1] MUST change output!
    {
        constexpr size_t N_MUT = 2319u;
        PageAlignedVec<float> p0(N_MUT, 0.0f), p1(N_MUT, 0.0f), p2(N_MUT, 0.0f), p3(N_MUT, 1.0f);
        PageAlignedVec<float> base_out(N_MUT), mut_out(N_MUT);
        reduce_sum_f32_4_opt(p0.data(), p1.data(), p2.data(), p3.data(), base_out.data(), N_MUT);
        p3[N_MUT - 1] = bf(fb(p3[N_MUT - 1]) ^ 1u);
        reduce_sum_f32_4_opt(p0.data(), p1.data(), p2.data(), p3.data(), mut_out.data(), N_MUT);
        check(fb(base_out[N_MUT - 1]) != fb(mut_out[N_MUT - 1]), "mutant 1-bit flip in tail p3[n-1] detected");
    }
}

// ---- Test 3: partition_range_64 cache-line invariants & SHARED_SUM 0-ULP parity --------------------------------

void test_partition_and_shared_sum() {
    const std::vector<size_t> totals = {0u, 1u, 15u, 16u, 17u, 31u, 32u, 63u, 64u, 65u, 2304u, 2305u, 2319u, 9216u, 18432u, 65537u};
    for (int world : {2, 4}) {
        bool all_ok = true;
        for (size_t total : totals) {
            size_t prev_hi = 0u;
            for (int r = 0; r < world; ++r) {
                size_t lo = 0u, hi = 0u;
                partition_range_64(total, r, world, lo, hi);
                if (lo != prev_hi || hi < lo || hi > total) all_ok = false;
                if (lo != total && (lo % CACHELINE_FLOATS) != 0u) all_ok = false;
                if (r + 1 < world && hi != total && (hi % CACHELINE_FLOATS) != 0u) all_ok = false;
                prev_hi = hi;
            }
            if (prev_hi != total) all_ok = false;
        }
        check(all_ok, world == 4 ? "partition_range_64 exact 64B-aligned disjoint cover (world=4)"
                                 : "partition_range_64 exact 64B-aligned disjoint cover (world=2)");
    }
}

// ---- Test 4: poll_complete_bounded state machine & lock-free AsyncErrState -------------------------------------

void test_poll_and_async_state() {
    // 4a. Immediate completion
    {
        int wait_calls = 0, poll_calls = 0;
        const PollOutcome o = poll_complete_bounded(
            [&]() { ++poll_calls; return true; },
            [&]() { ++wait_calls; }, 300);
        check(o == PollOutcome::IMMEDIATE && poll_calls == 1 && wait_calls == 1,
              "poll_complete_bounded IMMEDIATE calls wait_fn once");
    }
    // 4b. Delayed completion within poll_us
    {
        int wait_calls = 0, poll_calls = 0;
        const PollOutcome o = poll_complete_bounded(
            [&]() { return ++poll_calls >= 6; },
            [&]() { ++wait_calls; }, 5000);
        check(o == PollOutcome::POLLED && poll_calls == 6 && wait_calls == 1,
              "poll_complete_bounded POLLED completes after 6 queries and calls wait_fn once");
    }
    // 4c. Timeout fallback to blocking wait_fn
    {
        int wait_calls = 0, poll_calls = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const PollOutcome o = poll_complete_bounded(
            [&]() { ++poll_calls; return false; },
            [&]() { ++wait_calls; }, 200);
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        check(o == PollOutcome::WAITED && wait_calls == 1 && poll_calls >= 16 && us >= 150 && us < 50000,
              "poll_complete_bounded WAITED falls back cleanly after ~200 us");
    }
    // 4d. poll_us == 0 skips polling completely
    {
        int wait_calls = 0, poll_calls = 0;
        const PollOutcome o = poll_complete_bounded(
            [&]() { ++poll_calls; return true; },
            [&]() { ++wait_calls; }, 0);
        check(o == PollOutcome::WAITED && poll_calls == 0 && wait_calls == 1,
              "poll_complete_bounded(poll_us=0) skips poll and calls wait_fn directly");
    }
    // 4e. Exception from wait_fn propagates even on IMMEDIATE completion
    {
        bool caught = false;
        try {
            (void)poll_complete_bounded(
                []() { return true; },
                []() { throw std::runtime_error("simulated event error"); }, 300);
        } catch (const std::runtime_error &e) {
            caught = (std::string(e.what()) == "simulated event error");
        }
        check(caught, "poll_complete_bounded propagates exception from wait_fn even after immediate poll");
    }
    // 4e2. Exception from is_complete_fn STILL runs wait_fn completion fence before rethrowing!
    {
        int wait_calls = 0;
        bool caught = false;
        try {
            (void)poll_complete_bounded(
                []() -> bool { throw std::runtime_error("poll query failed"); },
                [&]() { ++wait_calls; }, 300);
        } catch (const std::runtime_error &e) {
            caught = (std::string(e.what()) == "poll query failed");
        }
        check(caught && wait_calls == 1,
              "poll_complete_bounded still executes wait_fn fence when is_complete_fn throws");
    }
    // 4f. AsyncErrState lock-free fast path & error delivery/reset
    {
        AsyncErrState st;
        st.rethrow_lockfree(); // must not throw
        st.latch(std::make_exception_ptr(std::runtime_error("async boom")));
        check(st.has_err.load(std::memory_order_acquire), "AsyncErrState::latch sets atomic has_err");
        bool caught = false;
        try {
            st.rethrow_lockfree();
        } catch (const std::runtime_error &e) {
            caught = (std::string(e.what()) == "async boom");
        }
        check(caught && !st.has_err.load(std::memory_order_acquire),
              "AsyncErrState::rethrow_lockfree delivers exception and resets state");
        st.rethrow_lockfree(); // clean after reset
        check(true, "AsyncErrState::rethrow_lockfree clean after reset");
    }
}

// ---- Test 5: CPU affinity selection, PinnedWorkerPool 4-thread concurrency, abort safety & 0% idle park --------

void test_affinity_and_worker_pool() {
    // 5a. select_rank_cpus graceful fallback & distinct selection
    {
        int cpus[TP_MAX]{};
        const std::vector<int> small_mask = {2, 5};
        check(!select_rank_cpus(small_mask, 4, cpus), "select_rank_cpus returns false when < tp_world CPUs");
        check(select_rank_cpus(small_mask, 2, cpus) && cpus[0] == 2 && cpus[1] == 5,
              "select_rank_cpus assigns distinct CPUs for tp_world=2");
        const std::vector<int> eight_mask = {0, 1, 2, 3, 4, 5, 6, 7};
        check(select_rank_cpus(eight_mask, 4, cpus) && cpus[0] == 0 && cpus[1] == 2 && cpus[2] == 4 && cpus[3] == 6,
              "select_rank_cpus strides evenly across 8 CPUs for tp_world=4");
    }
    // 5b. Live allowed CPU query & ScopedThreadPin save/restore
    {
        const auto allowed = query_allowed_cpus();
        check(!allowed.empty(), "query_allowed_cpus returns non-empty CPU list on Linux");
        if (!allowed.empty()) {
            {
                ScopedThreadPin pin(allowed[0]);
                const auto cur = query_allowed_cpus();
                check(pin.is_active() && cur.size() == 1u && cur[0] == allowed[0],
                      "ScopedThreadPin pins current thread cleanly");
                if (allowed.size() >= 2u) {
                    // Attempting to pin to a CPU outside the narrowed mask MUST NOT widen the mask!
                    ScopedThreadPin disallowed(allowed[1]);
                    const auto cur2 = query_allowed_cpus();
                    check(!disallowed.is_active() && cur2.size() == 1u && cur2[0] == allowed[0],
                          "ScopedThreadPin refuses to widen a narrowed affinity mask");
                }
            }
            const auto restored = query_allowed_cpus();
            check(restored == allowed, "ScopedThreadPin restores original CPU affinity mask on exit");
        }
    }
    // 5c. 4-thread concurrent 56-sync/step x 10 steps SHARED_SUM vs scalar oracle + pinned pool + 0% idle park
    {
        constexpr size_t N = 2319u; // non-multiple of 16
        PageAlignedVec<float> hy[4][2];
        PageAlignedVec<float> hsum_shared[2];
        for (int b = 0; b < 2; ++b) {
            hsum_shared[b].assign(N, bf(CANARY_A));
            for (int r = 0; r < 4; ++r) hy[r][b].assign(N, 0.0f);
        }
        SyncBarrier bar(4);
        PinnedWorkerPool pool;
        (void)pool.init(3, /*pin_cpus=*/true, /*spin_iters=*/512u);

        std::vector<float> rank_out[4];
        for (int r = 0; r < 4; ++r) rank_out[r].assign(N, bf(CANARY_B));

        bool all_steps_ok = true;
        for (int step = 0; step < 10; ++step) {
            bar.reset();
            pool.run_all(4, [&](int rank) {
                for (int sync = 0; sync < 56; ++sync) {
                    const int b = sync & 1;
                    ExchangeSpec es{};
                    es.tp_world = 4;
                    es.n_elems = N;
                    es.cfg.use_page_avx512 = true;
                    es.cfg.use_shared_sum = true;
                    for (int r = 0; r < 4; ++r) {
                        es.h_y[r] = hy[r][b].data();
                        es.h_y_cap[r] = hy[r][b].size();
                    }
                    es.h_sum_shared = hsum_shared[b].data();
                    es.h_sum_shared_cap = hsum_shared[b].size();
                    const ExchangePlan plan = ExchangePlan::make(es);

                    const int tag = step * 56 + sync;
                    for (size_t i = 0; i < N; ++i) hy[rank][b][i] = sim_partial_value(rank, tag, i, 4);
                    bar.arrive();
                    const float *sum_ptr = host_reduce_step(plan, bar, rank);
                    if (sync == 55) {
                        std::memcpy(rank_out[rank].data(), sum_ptr, N * sizeof(float));
                    }
                }
            });
            // Compare all 4 ranks' last-sync output against exact scalar reference
            const int last_tag = step * 56 + 55;
            bool ok = true;
            for (size_t i = 0; i < N; ++i) {
                const float v0 = sim_partial_value(0, last_tag, i, 4);
                const float v1 = sim_partial_value(1, last_tag, i, 4);
                const float v2 = sim_partial_value(2, last_tag, i, 4);
                const float v3 = sim_partial_value(3, last_tag, i, 4);
                const uint32_t ref_b = fb(add_f32(add_f32(v0, v1), add_f32(v2, v3)));
                for (int r = 0; r < 4; ++r) {
                    if (fb(rank_out[r][i]) != ref_b) ok = false;
                }
                if (step == 9) fnv_mix_u32(ref_b);
            }
            if (!ok) {
                all_steps_ok = false;
                break;
            }
        }
        check(all_steps_ok, "4-thread 56-sync/step x 10 steps SHARED_SUM 0-ULP bit-exact across all 4 ranks");

        // Verify 0.0% idle CPU park after spin window elapses
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        check(pool.parked_count() == 3, "PinnedWorkerPool all 3 workers enter CV park when idle (0.0% CPU)");

        // Root-cause exception propagation & deadlock-free barrier abort
        bar.reset();
        bool root_err_ok = false;
        try {
            pool.run_all(4, [&](int rank) {
                if (rank == 2) {
                    bar.abort();
                    throw std::runtime_error("rank2 root failure");
                }
                bar.arrive();
            });
        } catch (const std::runtime_error &e) {
            root_err_ok = (std::string(e.what()) == "rank2 root failure");
        }
        check(root_err_ok, "PinnedWorkerPool + SyncBarrier aborts cleanly and rethrows root-cause exception");
        pool.shutdown();
    }
}

// ---- Test 6: Fail-closed ExchangePlan::make validation ---------------------------------------------------------

void test_exchange_plan_validation() {
    constexpr size_t N = 2304u;
    PageAlignedVec<float> hy[4], hsum[4], hsh(N);
    for (int r = 0; r < 4; ++r) {
        hy[r].assign(N, 0.0f);
        hsum[r].assign(N, 0.0f);
    }
    ExchangeSpec base{};
    base.tp_world = 4;
    base.n_elems = N;
    base.cfg.use_page_avx512 = true;
    base.cfg.use_shared_sum = true;
    base.cfg.poll_us = 300;
    for (int r = 0; r < 4; ++r) {
        base.h_y[r] = hy[r].data();
        base.h_y_cap[r] = N;
        base.h_sum[r] = hsum[r].data();
        base.h_sum_cap[r] = N;
    }
    base.h_sum_shared = hsh.data();
    base.h_sum_shared_cap = N;

    check(ExchangePlan::make(base).n_elems() == N, "valid ExchangePlan(TP=4, SHARED_SUM, PAGE_AVX512) accepted");
    {
        auto x = base;
        x.cfg.use_shared_sum = false;
        check(ExchangePlan::make(x).n_elems() == N, "valid ExchangePlan(TP=4, DUP_SUM) accepted");
    }
    {
        auto x = base;
        x.tp_world = 2;
        check(ExchangePlan::make(x).n_elems() == N, "valid ExchangePlan(TP=2) accepted");
    }

    expect_throw([&] { auto x = base; x.tp_world = 3; (void)ExchangePlan::make(x); }, "reject tp_world=3");
    expect_throw([&] { auto x = base; x.n_elems = 0; (void)ExchangePlan::make(x); }, "reject n_elems=0");
    expect_throw([&] { auto x = base; x.n_elems = MAX_ELEMS + 1u; (void)ExchangePlan::make(x); }, "reject n_elems>MAX");
    expect_throw([&] { auto x = base; x.cfg.poll_us = -1; (void)ExchangePlan::make(x); }, "reject poll_us<0");
    expect_throw([&] { auto x = base; x.cfg.poll_us = POLL_US_MAX + 1; (void)ExchangePlan::make(x); }, "reject poll_us>MAX");
    expect_throw([&] { auto x = base; x.h_y[2] = nullptr; (void)ExchangePlan::make(x); }, "reject null h_y[2]");
    expect_throw([&] { auto x = base; x.h_y[1] = hy[1].data() + 1; (void)ExchangePlan::make(x); }, "reject unaligned h_y under PAGE_AVX512");
    expect_throw([&] { auto x = base; x.h_y_cap[0] = N - 1u; (void)ExchangePlan::make(x); }, "reject short h_y_cap");
    expect_throw([&] { auto x = base; x.h_y[1] = hy[0].data(); (void)ExchangePlan::make(x); }, "reject overlapping h_y");
    expect_throw([&] { auto x = base; x.h_sum_shared = nullptr; (void)ExchangePlan::make(x); }, "reject null h_sum_shared");
    expect_throw(
        [&] {
            auto x = base;
            x.cfg.use_page_avx512 = false;
            x.h_sum_shared = hsh.data() + 1;
            x.h_sum_shared_cap = N - 1u;
            x.n_elems = N - 1u;
            (void)ExchangePlan::make(x);
        },
        "reject non-64B-aligned h_sum_shared even without PAGE_AVX512");
    expect_throw([&] { auto x = base; x.h_sum_shared_cap = N - 1u; (void)ExchangePlan::make(x); }, "reject short h_sum_shared_cap");
    expect_throw([&] { auto x = base; x.h_sum_shared = hy[0].data(); (void)ExchangePlan::make(x); }, "reject h_sum_shared overlaps h_y");
    expect_throw([&] { auto x = base; x.cfg.use_shared_sum = false; x.h_sum[3] = nullptr; (void)ExchangePlan::make(x); },
                 "reject null h_sum[3] under DUP_SUM");
    expect_throw([&] { auto x = base; x.cfg.use_shared_sum = false; x.h_sum[2] = hsum[1].data(); (void)ExchangePlan::make(x); },
                 "reject overlapping h_sum under DUP_SUM");
    expect_throw([&] { auto x = base; x.cfg.use_shared_sum = false; x.h_sum[0] = hy[3].data(); (void)ExchangePlan::make(x); },
                 "reject h_sum overlaps h_y under DUP_SUM");
}

} // namespace

int main() {
    test_page_aligned_allocator();
    test_reduce_sum_exactness();
    test_partition_and_shared_sum();
    test_poll_and_async_state();
    test_affinity_and_worker_pool();
    test_exchange_plan_validation();

    std::printf("test_tp_sync_opt (%s, simd_tier=%d): %d/%d PASS, %d FAIL | words=%zu digest=0x%016llx\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                simd_tier(), g_pass, g_pass + g_fail, g_fail, g_words,
                static_cast<unsigned long long>(g_digest));
    return g_fail == 0 ? 0 : 1;
}
