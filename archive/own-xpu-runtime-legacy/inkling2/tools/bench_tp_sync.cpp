// bench_tp_sync.cpp: Tier-1 Multi-Card GPU Fail-Hard Resource Gate, 0-ULP Bit-Exactness Gate, and
// 16-Round Paired ABBA Shootout for Win #53C (src/tp_sync_opt.hpp) across 56 syncs/step on
// 4xB70 TP=4 (Cards 0,1,2,3) and 2xB70 TP=2 (Cards 0,1).
//
// STRICT HARDWARE SAFETY:
//   - ZERO GPU P2P / peer_access.
//   - ZERO pinned / USM-host / shared memory (no sycl::malloc_host / usm::alloc::host / mlock).
//   - Ordinary pageable host RAM ONLY (std::vector<float> and 4096 B page-aligned ::operator new).
//   - Live Sysman VRAM preflight (free_mem_opt >= alloc_need + 256 MiB) on EVERY card before allocation.
//   - WorkerPool explicitly shut down BEFORE any Device/queue destruction.
//
// Build (ALWAYS use scripts/build.sh for exact -O2 -fp-model=precise flags):
//   scripts/build.sh bench_tp_sync
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -O2 -Isrc -Wall -Wextra -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_tp_sync.cpp
//   icpx -fsycl -std=c++20 -O2 -Isrc -Wall -Wextra -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_tp_sync.cpp
//
// Usage:
//   ZES_ENABLE_SYSMAN=1 bench_tp_sync                  # runs TP=4 (0,1,2,3) + TP=2 (0,1) if >=4 GPUs, else TP=2 (0,1)
//   ZES_ENABLE_SYSMAN=1 bench_tp_sync 4 0,1,2,3        # explicit TP=4 on specified cards
//   ZES_ENABLE_SYSMAN=1 bench_tp_sync 2 0,1            # explicit TP=2 on specified cards
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16 BENCH_SYNCS=56 BENCH_POLL_US=300 BENCH_WORK_ITERS=64

#include "../src/tp_sync_opt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ink;

namespace {

constexpr int E_MODEL = 2304;
constexpr size_t MAX_TEST_ELEMS = 8u * static_cast<size_t>(E_MODEL); // 18,432 floats = 73.7 KB (M=8)
constexpr size_t GUARD_F32 = 256u;                                   // leading & trailing device canary floats
constexpr size_t VRAM_HEADROOM_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t CANARY_DEV_LOCAL = 0x7fc01111U;
constexpr uint32_t CANARY_DEV_PEER = 0x7fc02222U;
constexpr uint32_t CANARY_HOST_Y = 0x7fc03333U;
constexpr uint32_t CANARY_HOST_SUM = 0x7fc04444U;
constexpr uint32_t CANARY_OUT_BODY = 0x7fc05555U;
constexpr uint32_t CANARY_READBACK = 0x7fc06666U;
constexpr uint32_t CANARY_OUT_GUARD = 0x7fc0deadU;

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9')
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi)
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range");
    return static_cast<int>(v);
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
}

std::vector<int> parse_card_list(const char *s, int expected, int n_gpus) {
    if (!s || !*s) throw std::invalid_argument("cards: empty card list");
    std::vector<int> out;
    const char *p = s;
    const char *end = s + std::strlen(s);
    for (int k = 0; k < expected; ++k) {
        const char *comma = std::strchr(p, ',');
        const char *tok_end = (k < expected - 1) ? comma : end;
        if (k < expected - 1 && !comma) throw std::invalid_argument("cards: too few card IDs");
        if (k == expected - 1 && comma != nullptr) throw std::invalid_argument("cards: too many card IDs");
        const std::string tok(p, static_cast<size_t>(tok_end - p));
        const int cid = parse_strict_int("card_id", tok.c_str(), 0, n_gpus - 1);
        if (std::find(out.begin(), out.end(), cid) != out.end())
            throw std::invalid_argument("cards: duplicate card ID");
        out.push_back(cid);
        if (comma) p = comma + 1;
    }
    return out;
}

uint32_t fb(float f) noexcept { return std::bit_cast<uint32_t>(f); }
float bf(uint32_t u) noexcept { return std::bit_cast<float>(u); }

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---- Stage 1: Fail-Hard Kernel Resource Gate (0 B private, 0 B spill) ------------------------------------------

struct KernelMem {
    size_t priv = 0;
    size_t spill = 0;
};

template <class KN>
std::optional<KernelMem> query_kernel_mem(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        size_t priv = 0;
        bool priv_ok = false;
        try {
            priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
            priv_ok = true;
        } catch (...) {
        }
        const bool spill_ok = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
        if (!priv_ok || !spill_ok) {
            std::printf("R. %-28s private=%s  spill=%s\n", label,
                        priv_ok ? (std::to_string(priv) + " B").c_str() : "UNAVAIL",
                        spill_ok ? "SKIPPED" : "UNSUPPORTED");
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-28s private=%4zu B  spill=%zu B\n", label, priv, spill);
        return KernelMem{priv, spill};
    } catch (const std::exception &e) {
        std::printf("R. %-28s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

bool check_sim_kernel_resources_all(const std::vector<std::unique_ptr<Device>> &devs,
                                    const std::vector<int> &card_ids) {
    std::printf("\n=== Stage 1: All-Card Simulation Kernel Resource Gate (target: 0 B private, 0 B spill) ===\n");
    bool ok = true;
    for (size_t r = 0; r < devs.size(); ++r) {
        auto gate = [&](auto tag, const char *name) {
            using KN = typename decltype(tag)::type;
            const std::string label = std::string(name) + " [card " + std::to_string(card_ids[r]) + "]";
            const auto m = query_kernel_mem<KN>(*devs[r], label.c_str());
            if (!m.has_value() || m->priv != 0u || m->spill != 0u) {
                std::fprintf(stderr, "FAIL: strict 0-private/0-spill gate failed for %s\n", label.c_str());
                ok = false;
            }
        };
        gate(std::type_identity<tpso::WritePartialK>{}, "tpso::WritePartialK");
        gate(std::type_identity<tpso::ConsumeSumK>{}, "tpso::ConsumeSumK");
    }
    std::printf("Stage 1 Resource Gate: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ---- Multi-card test harness state (strict RAII: pool shuts down BEFORE devices destruct!) ---------------------

struct PollStats {
    std::atomic<uint64_t> imm{0};
    std::atomic<uint64_t> polled{0};
    std::atomic<uint64_t> waited{0};
    void reset() noexcept {
        imm.store(0, std::memory_order_relaxed);
        polled.store(0, std::memory_order_relaxed);
        waited.store(0, std::memory_order_relaxed);
    }
};

struct ArmDesc {
    const char *name;
    tpso::ArmConfig cfg;
    tpso::QueueMode qmode;
};

struct MultiCardRig {
    int tp_world = 0;
    std::vector<int> card_ids;
    std::vector<std::unique_ptr<Device>> devs;
    std::array<std::shared_ptr<tpso::AsyncErrState>, tpso::TP_MAX> async_st{};
    std::array<std::optional<sycl::queue>, tpso::TP_MAX> q_def{};
    std::array<std::optional<sycl::queue>, tpso::TP_MAX> q_imm{};
    std::array<std::optional<sycl::queue>, tpso::TP_MAX> q_bat{};
    bool imm_supported = false;
    bool bat_supported = false;

    // Device-only USM buffers (owned & freed by ~Device(); ZERO double-free, ZERO P2P, ZERO host USM!)
    std::array<float *, tpso::TP_MAX> d_y_local{};
    std::array<float *, tpso::TP_MAX> d_y_peer{};
    std::array<float *, tpso::TP_MAX> d_y_out{}; // GUARD_F32 + MAX_TEST_ELEMS + GUARD_F32

    // Ordinary pageable host staging buffers:
    //   - std::vector<float> for INC h_y/h_sum
    //   - 64B cache-line-aligned ordinary pageable RAM for h_sum_sh_std (prevents false sharing in INC+SHARED_SUM)
    //   - 4096B page-aligned ordinary pageable RAM for PAGE_AVX512
    std::vector<float> h_y_std[tpso::TP_MAX][2];
    std::vector<float> h_sum_std[tpso::TP_MAX][2];
    tpso::CacheLineAlignedVec<float> h_sum_sh_std[2];

    tpso::PageAlignedVec<float> h_y_pg[tpso::TP_MAX][2];
    tpso::PageAlignedVec<float> h_sum_pg[tpso::TP_MAX][2];
    tpso::PageAlignedVec<float> h_sum_sh_pg[2];

    tpso::SyncBarrier bar;
    tpso::PinnedWorkerPool pool_unpinned;
    tpso::PinnedWorkerPool pool_pinned;
    bool pin_active = false;

    MultiCardRig(int world, const std::vector<int> &cards) : tp_world(world), card_ids(cards) {
        if (world != 2 && world != 4) throw std::invalid_argument("MultiCardRig: world must be 2 or 4");
        if (static_cast<int>(cards.size()) != world) throw std::invalid_argument("MultiCardRig: cards size mismatch");

        // Construct Devices sequentially on main thread (DO-NOT-REPEAT #15: never spawn ephemeral threads for L0 setup!)
        for (int r = 0; r < world; ++r) {
            devs.push_back(std::make_unique<Device>(cards[static_cast<size_t>(r)]));
        }
    }

    void drain_all_queues_noexcept() noexcept {
        for (int r = 0; r < tp_world; ++r) {
            if (q_def[r]) { try { q_def[r]->wait(); } catch (...) {} }
            if (q_imm[r]) { try { q_imm[r]->wait(); } catch (...) {} }
            if (q_bat[r]) { try { q_bat[r]->wait(); } catch (...) {} }
        }
    }

    ~MultiCardRig() {
        // Shut down worker pools FIRST before any queue or Device tears down!
        pool_unpinned.shutdown();
        pool_pinned.shutdown();
        drain_all_queues_noexcept();
    }

    bool init_queues_and_vram() {
        // Stage 2: Fail-hard live Sysman VRAM preflight on EVERY card BEFORE allocating device memory.
        const size_t out_floats = GUARD_F32 + MAX_TEST_ELEMS + GUARD_F32;
        const size_t per_card_bytes = (2u * MAX_TEST_ELEMS + out_floats) * sizeof(float);
        std::printf("\n=== Stage 2: Multi-Card Live VRAM Preflight (TP=%d, per-card=%zu B) ===\n",
                    tp_world, per_card_bytes);
        for (int r = 0; r < tp_world; ++r) {
            size_t free_b = 0;
            if (!devs[static_cast<size_t>(r)]->free_mem_opt(free_b)) {
                std::fprintf(stderr, "FAIL: live free VRAM query unavailable on card %d (run with ZES_ENABLE_SYSMAN=1)\n",
                             card_ids[static_cast<size_t>(r)]);
                return false;
            }
            std::printf("  rank %d (card %d, %s): free=%.2f MiB\n", r, card_ids[static_cast<size_t>(r)],
                        devs[static_cast<size_t>(r)]->dev.get_info<sycl::info::device::name>().c_str(),
                        static_cast<double>(free_b) / (1024.0 * 1024.0));
            if (free_b < per_card_bytes + VRAM_HEADROOM_BYTES) {
                std::fprintf(stderr, "FAIL: insufficient VRAM on card %d\n", card_ids[static_cast<size_t>(r)]);
                return false;
            }
        }

        // Create queues & allocate device-only USM buffers sequentially on main thread
        auto is_prop_unsupported = [](const sycl::exception &e) noexcept {
            const auto ec = e.code();
            return ec == sycl::errc::invalid || ec == sycl::errc::feature_not_supported;
        };
        imm_supported = true;
        bat_supported = true;
        for (int r = 0; r < tp_world; ++r) {
            Device &dev = *devs[static_cast<size_t>(r)];
            async_st[r] = std::make_shared<tpso::AsyncErrState>();
            q_def[r] = tpso::make_tp_queue(dev, async_st[r], tpso::QueueMode::DEFAULT);
            try {
                q_imm[r] = tpso::make_tp_queue(dev, async_st[r], tpso::QueueMode::IMMEDIATE);
            } catch (const sycl::exception &e) {
                if (!is_prop_unsupported(e)) throw;
                std::printf("  NOTE: immediate_command_list unsupported on card %d (%s)\n",
                            card_ids[static_cast<size_t>(r)], e.what());
                imm_supported = false;
            }
            try {
                q_bat[r] = tpso::make_tp_queue(dev, async_st[r], tpso::QueueMode::BATCHED);
            } catch (const sycl::exception &e) {
                if (!is_prop_unsupported(e)) throw;
                std::printf("  NOTE: no_immediate_command_list unsupported on card %d (%s)\n",
                            card_ids[static_cast<size_t>(r)], e.what());
                bat_supported = false;
            }
            d_y_local[r] = dev.alloc<float>(MAX_TEST_ELEMS);
            d_y_peer[r] = dev.alloc<float>(MAX_TEST_ELEMS);
            d_y_out[r] = dev.alloc<float>(out_floats);
        }

        // Allocate ordinary pageable host buffers (both std::vector and 4096B page-aligned)
        for (int b = 0; b < 2; ++b) {
            h_sum_sh_std[b].assign(MAX_TEST_ELEMS, 0.0f);
            h_sum_sh_pg[b].assign(MAX_TEST_ELEMS, 0.0f);
            for (int r = 0; r < tp_world; ++r) {
                h_y_std[r][b].assign(MAX_TEST_ELEMS, 0.0f);
                h_sum_std[r][b].assign(MAX_TEST_ELEMS, 0.0f);
                h_y_pg[r][b].assign(MAX_TEST_ELEMS, 0.0f);
                h_sum_pg[r][b].assign(MAX_TEST_ELEMS, 0.0f);
            }
        }

        bar.init(tp_world);
        (void)pool_unpinned.init(tp_world - 1, /*pin_cpus=*/false);
        pin_active = pool_pinned.init(tp_world - 1, /*pin_cpus=*/true);
        const auto allowed = tpso::query_allowed_cpus();
        std::printf("  Host SIMD tier=%d (2=AVX512F, 1=AVX2, 0=scalar) | allowed CPUs=%zu | PIN active=%s | IMM=%s | BAT=%s\n",
                    tpso::simd_tier(), allowed.size(), pin_active ? "YES" : "NO",
                    imm_supported ? "YES" : "NO", bat_supported ? "YES" : "NO");
        return true;
    }

    sycl::queue &queue_for(int rank, tpso::QueueMode mode) {
        if (mode == tpso::QueueMode::IMMEDIATE && imm_supported && q_imm[rank]) return *q_imm[rank];
        if (mode == tpso::QueueMode::BATCHED && bat_supported && q_bat[rank]) return *q_bat[rank];
        return *q_def[rank];
    }

    tpso::ExchangePlan build_plan(size_t n_elems, const tpso::ArmConfig &cfg, int buf) {
        tpso::ExchangeSpec es{};
        es.tp_world = tp_world;
        es.n_elems = n_elems;
        es.cfg = cfg;
        for (int r = 0; r < tp_world; ++r) {
            if (cfg.use_page_avx512) {
                es.h_y[r] = h_y_pg[r][buf].data();
                es.h_y_cap[r] = h_y_pg[r][buf].size();
                es.h_sum[r] = h_sum_pg[r][buf].data();
                es.h_sum_cap[r] = h_sum_pg[r][buf].size();
            } else {
                es.h_y[r] = h_y_std[r][buf].data();
                es.h_y_cap[r] = h_y_std[r][buf].size();
                es.h_sum[r] = h_sum_std[r][buf].data();
                es.h_sum_cap[r] = h_sum_std[r][buf].size();
            }
        }
        if (cfg.use_page_avx512) {
            es.h_sum_shared = h_sum_sh_pg[buf].data();
            es.h_sum_shared_cap = h_sum_sh_pg[buf].size();
        } else {
            es.h_sum_shared = h_sum_sh_std[buf].data();
            es.h_sum_shared_cap = h_sum_sh_std[buf].size();
        }
        return tpso::ExchangePlan::make(es);
    }

    // Executes one full N-sync simulated decode step across all `tp_world` cards in lockstep.
    // Plans are pre-built outside the timed window! Returns wall milliseconds.
    double run_step(const ArmDesc &arm, size_t n_elems, int n_syncs, int work_iters, int step_seed,
                    const std::array<tpso::ExchangePlan, 2> &plans, PollStats *stats = nullptr) {
        tpso::PinnedWorkerPool &pool = arm.cfg.use_pin ? pool_pinned : pool_unpinned;
        bar.reset();
        const size_t n_bytes = n_elems * sizeof(float);

        const auto t0 = std::chrono::steady_clock::now();
        pool.run_all(tp_world, [&](int rank) {
            try {
                sycl::queue &q = queue_for(rank, arm.qmode);
                tpso::AsyncErrState *ast = async_st[rank].get();
                sycl::event ev_last;
                for (int s = 0; s < n_syncs; ++s) {
                    const int b = s & 1;
                    const tpso::ExchangePlan &plan = plans[static_cast<size_t>(b)];
                    const int step_tag = step_seed * n_syncs + s;

                    tpso::launch_write_partial(q, d_y_local[rank], n_elems, rank, step_tag, work_iters);
                    sycl::event ev_d2h = q.memcpy(plan.spec().h_y[rank], d_y_local[rank], n_bytes);
                    if (arm.cfg.use_poll) {
                        const tpso::PollOutcome o = tpso::sync_event_opt(ev_d2h, ast, arm.cfg.poll_us);
                        if (stats) {
                            if (o == tpso::PollOutcome::IMMEDIATE) stats->imm.fetch_add(1, std::memory_order_relaxed);
                            else if (o == tpso::PollOutcome::POLLED) stats->polled.fetch_add(1, std::memory_order_relaxed);
                            else stats->waited.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        tpso::sync_queue_inc(q, ast);
                    }

                    bar.arrive("bench_tp_sync: peer aborted during D2H barrier");

                    const float *h_src = tpso::host_reduce_step(plan, bar, rank);
                    q.memcpy(d_y_peer[rank], h_src, n_bytes);
                    ev_last = tpso::launch_consume_sum(q, d_y_local[rank], d_y_peer[rank],
                                                       d_y_out[rank] + GUARD_F32, n_elems, tp_world, rank);
                }
                // Drain final consume kernel on every card before ending the timed step!
                if (arm.cfg.use_poll && n_syncs > 0) {
                    (void)tpso::sync_event_opt(ev_last, ast, arm.cfg.poll_us);
                } else {
                    tpso::sync_queue_inc(q, ast);
                }
            } catch (...) {
                bar.abort();
                throw;
            }
        });
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

struct MultiQueueDrainGuard {
    MultiCardRig &rig;
    ~MultiQueueDrainGuard() noexcept { rig.drain_all_queues_noexcept(); }
};

void run_topology_suite(int tp_world, const std::vector<int> &card_ids, bool run_exact, bool run_speed,
                        int rounds, int n_syncs, int poll_us, int work_iters) {
    std::printf("\n================================================================================\n");
    std::printf("Win #53C Multi-Card Shootout: TP=%d on cards [", tp_world);
    for (int r = 0; r < tp_world; ++r) std::printf("%s%d", r ? "," : "", card_ids[static_cast<size_t>(r)]);
    std::printf("] (%s, syncs=%d, work_iters=%d, poll_us=%d, rounds=%d)\n",
#ifdef INK_NO_FMA
                "NO_FMA",
#else
                "FMA",
#endif
                n_syncs, work_iters, poll_us, rounds);
    std::printf("================================================================================\n");

    MultiCardRig rig(tp_world, card_ids);

    // Stage 1: Fail-hard 0 B private / 0 B spill resource gate on EVERY participating card.
    if (!check_sim_kernel_resources_all(rig.devs, card_ids)) throw std::runtime_error("Stage 1 resource gate failed");

    // Stage 2: Fail-hard live Sysman VRAM preflight on all cards + queue & pool init.
    if (!rig.init_queues_and_vram()) throw std::runtime_error("Stage 2 VRAM preflight failed");

    // Define all arms to test
    tpso::ArmConfig c_inc{}; c_inc.poll_us = poll_us;
    tpso::ArmConfig c_poll = c_inc; c_poll.use_poll = true;
    tpso::ArmConfig c_pin = c_inc; c_pin.use_pin = true;
    tpso::ArmConfig c_page = c_inc; c_page.use_page_avx512 = true;
    tpso::ArmConfig c_sh = c_inc; c_sh.use_shared_sum = (tp_world == 4);
    tpso::ArmConfig c_all_dup = c_inc;
    c_all_dup.use_poll = true; c_all_dup.use_pin = true; c_all_dup.use_page_avx512 = true;
    tpso::ArmConfig c_all_std = c_all_dup;
    c_all_std.use_shared_sum = (tp_world == 4);

    const ArmDesc arm_inc{"INC", c_inc, tpso::QueueMode::DEFAULT};
    const ArmDesc arm_poll{"INC+POLL", c_poll, tpso::QueueMode::DEFAULT};
    const ArmDesc arm_pin{"INC+PIN", c_pin, tpso::QueueMode::DEFAULT};
    const ArmDesc arm_page{"INC+PAGE_AVX512", c_page, tpso::QueueMode::DEFAULT};
    const ArmDesc arm_sh{"INC+SHARED_SUM", c_sh, tpso::QueueMode::DEFAULT};
    const ArmDesc arm_imm{"INC+IMM_CMDLIST", c_inc, tpso::QueueMode::IMMEDIATE};
    const ArmDesc arm_bat{"INC+BAT_CMDLIST", c_inc, tpso::QueueMode::BATCHED};
    const ArmDesc arm_all_dup{"ALL_DUP", c_all_dup, tpso::QueueMode::DEFAULT};
    const ArmDesc arm_all_std{"ALL_STD", c_all_std, tpso::QueueMode::DEFAULT};
    const ArmDesc arm_all_imm{"ALL_IMM", c_all_std, tpso::QueueMode::IMMEDIATE};
    const ArmDesc arm_all_dup_imm{"ALL_DUP+IMM", c_all_dup, tpso::QueueMode::IMMEDIATE};

    // ---- Stage 3: Multi-Card 0-ULP GPU Bit-Exactness Gate + Idle CPU Park Check --------------------------------
    if (!run_exact) {
        std::printf("\nWARNING: UNCHECKED_EXACTNESS (BENCH_EXACT=0)\n");
    } else {
        std::printf("\n=== Stage 3: Multi-Card 0-ULP GPU Bit-Exactness Gate (TP=%d, every timed arm & both ping-pong slots) ===\n",
                    tp_world);
        std::vector<ArmDesc> exact_arms = {arm_inc, arm_poll, arm_pin, arm_page, arm_all_dup};
        if (tp_world == 4) {
            exact_arms.push_back(arm_sh);
            exact_arms.push_back(arm_all_std);
        }
        if (rig.imm_supported) {
            exact_arms.push_back(arm_imm);
            exact_arms.push_back(arm_all_dup_imm);
            if (tp_world == 4) exact_arms.push_back(arm_all_imm);
        }
        if (rig.bat_supported) {
            exact_arms.push_back(arm_bat);
        }
        const std::vector<size_t> test_lens = {2304u, 2305u, 2319u, 9216u, 18432u};
        const size_t out_floats = GUARD_F32 + MAX_TEST_ELEMS + GUARD_F32;

        // Declare ALL host upload/readback buffers BEFORE MultiQueueDrainGuard so every queue is drained before
        // any host buffer can be destroyed on an exception path!
        const std::vector<float> poison_dev_local(MAX_TEST_ELEMS, bf(CANARY_DEV_LOCAL));
        const std::vector<float> poison_dev_peer(MAX_TEST_ELEMS, bf(CANARY_DEV_PEER));
        std::vector<float> poison_out(out_floats, bf(CANARY_OUT_GUARD));
        std::vector<float> got_rank[tpso::TP_MAX];
        for (int r = 0; r < tp_world; ++r) got_rank[r].resize(out_floats, bf(CANARY_READBACK));
        MultiQueueDrainGuard drain_guard{rig};

        int pass = 0, fail = 0;
        for (const auto &arm : exact_arms) {
            for (size_t n_elems : test_lens) {
                // Verify BOTH ping-pong slots independently: 3 syncs ends on slot 0 (2&1), 4 syncs ends on slot 1 (3&1)!
                for (int ex_syncs : {3, 4}) {
                    std::fill(poison_out.begin(), poison_out.end(), bf(CANARY_OUT_GUARD));
                    std::fill(poison_out.begin() + static_cast<std::ptrdiff_t>(GUARD_F32),
                              poison_out.begin() + static_cast<std::ptrdiff_t>(GUARD_F32 + n_elems),
                              bf(CANARY_OUT_BODY));
                    for (int r = 0; r < tp_world; ++r) {
                        sycl::queue &q = rig.queue_for(r, arm.qmode);
                        q.memcpy(rig.d_y_local[r], poison_dev_local.data(), MAX_TEST_ELEMS * sizeof(float));
                        q.memcpy(rig.d_y_peer[r], poison_dev_peer.data(), MAX_TEST_ELEMS * sizeof(float));
                        q.memcpy(rig.d_y_out[r], poison_out.data(), out_floats * sizeof(float));
                        tpso::sync_queue_checked(q, rig.async_st[r].get());
                    }
                    for (int b = 0; b < 2; ++b) {
                        std::fill(rig.h_sum_sh_std[b].begin(), rig.h_sum_sh_std[b].end(), bf(CANARY_HOST_SUM));
                        std::fill(rig.h_sum_sh_pg[b].begin(), rig.h_sum_sh_pg[b].end(), bf(CANARY_HOST_SUM));
                        for (int r = 0; r < tp_world; ++r) {
                            std::fill(rig.h_y_std[r][b].begin(), rig.h_y_std[r][b].end(), bf(CANARY_HOST_Y));
                            std::fill(rig.h_sum_std[r][b].begin(), rig.h_sum_std[r][b].end(), bf(CANARY_HOST_SUM));
                            std::fill(rig.h_y_pg[r][b].begin(), rig.h_y_pg[r][b].end(), bf(CANARY_HOST_Y));
                            std::fill(rig.h_sum_pg[r][b].begin(), rig.h_sum_pg[r][b].end(), bf(CANARY_HOST_SUM));
                        }
                    }
                    const std::array<tpso::ExchangePlan, 2> plans = {
                        rig.build_plan(n_elems, arm.cfg, 0),
                        rig.build_plan(n_elems, arm.cfg, 1)};
                    const int ex_seed = (ex_syncs == 3) ? 7 : 11;
                    (void)rig.run_step(arm, n_elems, ex_syncs, 8, ex_seed, plans, nullptr);

                    for (int r = 0; r < tp_world; ++r) {
                        std::fill(got_rank[r].begin(), got_rank[r].end(), bf(CANARY_READBACK));
                        sycl::queue &q = rig.queue_for(r, arm.qmode);
                        q.memcpy(got_rank[r].data(), rig.d_y_out[r], out_floats * sizeof(float));
                        tpso::sync_queue_checked(q, rig.async_st[r].get());
                    }

                    const int last_tag = ex_seed * ex_syncs + (ex_syncs - 1);
                    bool bit_ok = true, fin_ok = true, guard_ok = true, sent_ok = true;
                    for (int r = 0; r < tp_world; ++r) {
                        for (size_t i = 0; i < GUARD_F32; ++i) {
                            if (fb(got_rank[r][i]) != CANARY_OUT_GUARD) guard_ok = false;
                        }
                        for (size_t i = GUARD_F32 + n_elems; i < out_floats; ++i) {
                            if (fb(got_rank[r][i]) != CANARY_OUT_GUARD) guard_ok = false;
                        }
                    }
                    for (size_t i = 0; i < n_elems; ++i) {
                        float ref = 0.0f;
                        if (tp_world == 2) {
                            const float v0 = tpso::sim_partial_value(0, last_tag, i, 8);
                            const float v1 = tpso::sim_partial_value(1, last_tag, i, 8);
                            ref = tpso::add_f32(v0, v1);
                        } else {
                            const float v0 = tpso::sim_partial_value(0, last_tag, i, 8);
                            const float v1 = tpso::sim_partial_value(1, last_tag, i, 8);
                            const float v2 = tpso::sim_partial_value(2, last_tag, i, 8);
                            const float v3 = tpso::sim_partial_value(3, last_tag, i, 8);
                            ref = tpso::add_f32(tpso::add_f32(v0, v1), tpso::add_f32(v2, v3));
                        }
                        const uint32_t rb = fb(ref);
                        if (!std::isfinite(ref)) fin_ok = false;
                        for (int r = 0; r < tp_world; ++r) {
                            const float g = got_rank[r][GUARD_F32 + i];
                            const uint32_t gb = fb(g);
                            if (gb == CANARY_DEV_LOCAL || gb == CANARY_DEV_PEER || gb == CANARY_HOST_Y ||
                                gb == CANARY_HOST_SUM || gb == CANARY_OUT_BODY || gb == CANARY_READBACK ||
                                gb == CANARY_OUT_GUARD) {
                                sent_ok = false;
                            }
                            if (gb != rb) bit_ok = false;
                        }
                    }
                    if (bit_ok && fin_ok && guard_ok && sent_ok) {
                        ++pass;
                    } else {
                        ++fail;
                        std::fprintf(stderr, "EXACT FAIL [TP=%d %s n=%zu syncs=%d]: bit=%d fin=%d guard=%d sent=%d\n",
                                     tp_world, arm.name, n_elems, ex_syncs, bit_ok, fin_ok, guard_ok, sent_ok);
                    }
                }
            }
        }
        // Verify 0.0% idle CPU park on both worker pools after brief sleep past spin window
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        const bool idle_ok = (rig.pool_unpinned.parked_count() == tp_world - 1) &&
                             (rig.pool_pinned.parked_count() == tp_world - 1);
        if (idle_ok) {
            ++pass;
        } else {
            ++fail;
            std::fprintf(stderr, "IDLE PARK FAIL: unpinned=%d/%d pinned=%d/%d\n",
                         rig.pool_unpinned.parked_count(), tp_world - 1,
                         rig.pool_pinned.parked_count(), tp_world - 1);
        }
        std::printf("Stage 3 Multi-Card Exactness + Idle Park: %d/%d PASS, %d FAIL\n", pass, pass + fail, fail);
        if (fail != 0) throw std::runtime_error("Stage 3 exactness gate failed");
    }

    // ---- Stage 4: 16-Round Paired ABBA Multi-Card Shootout (56 Syncs/Step) -------------------------------------
    if (run_speed) {
        std::printf("\n=== Stage 4: %d-Round Paired ABBA Shootout (TP=%d, %d syncs/step, work_iters=%d) ===\n",
                    rounds, tp_world, n_syncs, work_iters);
        auto race_pair = [&](const ArmDesc &a, const ArmDesc &b, int M) {
            const size_t n_elems = static_cast<size_t>(M) * static_cast<size_t>(E_MODEL);
            const std::array<tpso::ExchangePlan, 2> pa = {rig.build_plan(n_elems, a.cfg, 0),
                                                          rig.build_plan(n_elems, a.cfg, 1)};
            const std::array<tpso::ExchangePlan, 2> pb = {rig.build_plan(n_elems, b.cfg, 0),
                                                          rig.build_plan(n_elems, b.cfg, 1)};
            // Warmup both with identical seed
            (void)rig.run_step(a, n_elems, n_syncs, work_iters, 1, pa, nullptr);
            (void)rig.run_step(b, n_elems, n_syncs, work_iters, 1, pb, nullptr);

            // Timed ABBA: stats=nullptr on BOTH arms (zero atomic stats overhead!) and identical input seeds per pair!
            std::vector<double> a_ms, b_ms;
            a_ms.reserve(static_cast<size_t>(rounds));
            b_ms.reserve(static_cast<size_t>(rounds));
            int wins = 0;
            for (int r = 0; r < rounds; ++r) {
                const int seed1 = r * 2 + 10;
                const int seed2 = r * 2 + 11;
                double a1 = 0.0, b1 = 0.0, b2 = 0.0, a2 = 0.0;
                if ((r & 1) == 0) {
                    a1 = rig.run_step(a, n_elems, n_syncs, work_iters, seed1, pa, nullptr);
                    b1 = rig.run_step(b, n_elems, n_syncs, work_iters, seed1, pb, nullptr);
                    b2 = rig.run_step(b, n_elems, n_syncs, work_iters, seed2, pb, nullptr);
                    a2 = rig.run_step(a, n_elems, n_syncs, work_iters, seed2, pa, nullptr);
                } else {
                    b1 = rig.run_step(b, n_elems, n_syncs, work_iters, seed1, pb, nullptr);
                    a1 = rig.run_step(a, n_elems, n_syncs, work_iters, seed1, pa, nullptr);
                    a2 = rig.run_step(a, n_elems, n_syncs, work_iters, seed2, pa, nullptr);
                    b2 = rig.run_step(b, n_elems, n_syncs, work_iters, seed2, pb, nullptr);
                }
                const double ai = 0.5 * (a1 + a2), bi = 0.5 * (b1 + b2);
                a_ms.push_back(ai);
                b_ms.push_back(bi);
                if (bi < ai) ++wins;
            }

            // Separate untimed diagnostic pass for POLL hit-rate (never perturbs ABBA timings!)
            PollStats b_stats;
            b_stats.reset();
            if (b.cfg.use_poll) {
                (void)rig.run_step(b, n_elems, n_syncs, work_iters, 999, pb, &b_stats);
            }
            const double ma = median_of(a_ms), mb = median_of(b_ms);
            const double delta = mb - ma;
            const double pct = 100.0 * (ma - mb) / ma;
            const double us_a = ma * 1000.0 / static_cast<double>(n_syncs);
            const double us_b = mb * 1000.0 / static_cast<double>(n_syncs);
            const uint64_t tot_p = b_stats.imm.load() + b_stats.polled.load() + b_stats.waited.load();
            if (b.cfg.use_poll && tot_p > 0u) {
                const double imm_pct = 100.0 * static_cast<double>(b_stats.imm.load()) / static_cast<double>(tot_p);
                const double pol_pct = 100.0 * static_cast<double>(b_stats.polled.load()) / static_cast<double>(tot_p);
                const double wai_pct = 100.0 * static_cast<double>(b_stats.waited.load()) / static_cast<double>(tot_p);
                std::printf("  M=%d (%5.1f KB) %-15s | inc=%6.3f ms (%5.1f us)  cand=%6.3f ms (%5.1f us)  delta=%+6.3f ms (%+6.2f%%)  wins=%2d/%d  [poll: imm=%.0f%% pol=%.0f%% wait=%.0f%%]\n",
                            M, static_cast<double>(n_elems * sizeof(float)) / 1024.0, b.name,
                            ma, us_a, mb, us_b, delta, pct, wins, rounds, imm_pct, pol_pct, wai_pct);
            } else {
                std::printf("  M=%d (%5.1f KB) %-15s | inc=%6.3f ms (%5.1f us)  cand=%6.3f ms (%5.1f us)  delta=%+6.3f ms (%+6.2f%%)  wins=%2d/%d\n",
                            M, static_cast<double>(n_elems * sizeof(float)) / 1024.0, b.name,
                            ma, us_a, mb, us_b, delta, pct, wins, rounds);
            }
        };

        for (int M : {1, 4, 8}) {
            std::printf("\n--- TP=%d M=%d (%zu floats = %.1f KB/sync x %d syncs) ---\n",
                        tp_world, M, static_cast<size_t>(M) * E_MODEL,
                        static_cast<double>(M * E_MODEL * sizeof(float)) / 1024.0, n_syncs);
            race_pair(arm_inc, arm_poll, M);
            race_pair(arm_inc, arm_pin, M);
            race_pair(arm_inc, arm_page, M);
            if (tp_world == 4) race_pair(arm_inc, arm_sh, M);
            if (rig.imm_supported) race_pair(arm_inc, arm_imm, M);
            if (rig.bat_supported) race_pair(arm_inc, arm_bat, M);
            race_pair(arm_inc, arm_all_dup, M);
            if (tp_world == 4) race_pair(arm_inc, arm_all_std, M);
            if (rig.imm_supported) {
                race_pair(arm_inc, arm_all_dup_imm, M);
                if (tp_world == 4) race_pair(arm_inc, arm_all_imm, M);
            }
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 64);
        const int n_syncs = env_strict_int("BENCH_SYNCS", 56, 1, 256);
        const int poll_us = env_strict_int("BENCH_POLL_US", tpso::POLL_US_DEFAULT, 0, tpso::POLL_US_MAX);
        const int work_iters = env_strict_int("BENCH_WORK_ITERS", 64, 1, 4096);

        const int n_gpus = static_cast<int>(cards().size());
        if (n_gpus < 2) {
            std::fprintf(stderr, "ERROR: bench_tp_sync requires >= 2 Level Zero GPUs (found %d)\n", n_gpus);
            return 1;
        }

        if (argc >= 2) {
            const int tw = parse_strict_int("tp_world", argv[1], 2, 4);
            if (tw != 2 && tw != 4) throw std::invalid_argument("tp_world must be 2 or 4");
            std::vector<int> cids;
            if (argc >= 3) {
                cids = parse_card_list(argv[2], tw, n_gpus);
            } else {
                if (n_gpus < tw) throw std::runtime_error("not enough GPUs for requested tp_world");
                for (int r = 0; r < tw; ++r) cids.push_back(r);
            }
            run_topology_suite(tw, cids, run_exact, run_speed, rounds, n_syncs, poll_us, work_iters);
        } else {
            if (n_gpus >= 4) {
                run_topology_suite(4, {0, 1, 2, 3}, run_exact, run_speed, rounds, n_syncs, poll_us, work_iters);
            }
            run_topology_suite(2, {0, 1}, run_exact, run_speed, rounds, n_syncs, poll_us, work_iters);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
