// bench_wide_softcap_argmax.cpp: Tier-1 Card-0 16-round cold-L2 paired-ABBA shootout + resource gate
// for Mega-Win #59E (src/wide_softcap_argmax.hpp — Fused Softcap + Greedy Argmax Pass 1 + Pass 2).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_wide_softcap_argmax.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_wide_softcap_argmax.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 bench_wide_softcap_argmax [card=0]
//   Env: BENCH_ROUNDS=16
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), direct sycl::aligned_alloc_device/free destroyed in inner scope BEFORE exit
// status check, shared skip_free wait_checked, untimed 36 MiB race-free L2 flush + 2-bank rotation per ABBA
// half, ink::now_s() timing, 0-ULP pre-verification (both full logits buffer & ids) before timing.

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include "../src/ops.hpp"
#include "../src/wide_softcap_argmax.hpp"

using namespace ink;

namespace {

constexpr int PROD_VOCAB = 201024;
constexpr int MAX_LD = 201216;
constexpr int MAX_ROWS = 32;
constexpr int N_BANKS = 2;
constexpr float PROD_CAP = 30.0f;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t FLUSH_BYTES = 36u * 1024u * 1024u; // 2x B70 18 MiB L2
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;

inline uint32_t f_u32(float v) noexcept { return std::bit_cast<uint32_t>(v); }

// Race-free 36 MiB L2 flush kernel (all work-items live; device-scope relaxed atomic prevents any data race).
struct L2FlushK {
    const uint32_t *buf;
    size_t nwords;
    uint32_t *sink;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        uint32_t acc = 0u;
        for (size_t i = gid; i < nwords; i += stride) acc ^= buf[i];
        if (acc == 0x9e3779b9u) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(sink[0])
                .store(acc);
        }
    }
};

void wait_checked(sycl::queue &q, bool *skip_free) {
    try {
        q.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try {
            wait_checked(q, skip_free);
        } catch (...) {
        }
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf) : q(&qq), count(n), skip_free(sf) {
        if (n > 0) {
            if (n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: byte size overflow");
            ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq));
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr;
        o.ptr = nullptr;
        o.count = 0;
        o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q;
            ptr = o.ptr;
            count = o.count;
            skip_free = o.skip_free;
            o.q = nullptr;
            o.ptr = nullptr;
            o.count = 0;
            o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try {
                    wait_checked(*q, skip_free);
                } catch (...) {
                    can_free = false;
                }
            }
            if (can_free) {
                try {
                    sycl::free(ptr, *q);
                } catch (...) {
                }
            }
        }
        q = nullptr;
        ptr = nullptr;
        count = 0;
        skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
        }
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range");
    }
    return static_cast<int>(v);
}

template <class T>
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0) return;
    QueueDrainGuard drain{q, skip_free};
    const auto *sb = reinterpret_cast<const uint8_t *>(src);
    auto *db = reinterpret_cast<uint8_t *>(dst);
    const size_t total = count * sizeof(T);
    for (size_t off = 0; off < total; off += UPLOAD_CHUNK) {
        const size_t n = std::min(UPLOAD_CHUNK, total - off);
        q.memcpy(db + off, sb + off, n);
        wait_checked(q, skip_free);
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0) return;
    QueueDrainGuard drain{q, skip_free};
    q.memcpy(dst, src, count * sizeof(T));
    wait_checked(q, skip_free);
}

struct KernelRes {
    bool ok = false;
    size_t priv = 0;
    size_t spill = 0;
    size_t max_wg = 0;
};

template <class KN>
KernelRes query_kernel_res(Device &d, const char *label) {
    KernelRes res{};
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        res.priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        res.max_wg = k.get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-36s private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-36s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct Bank {
    DevBuf<float> d_raw;   // [MAX_ROWS * MAX_LD] immutable raw logits source to re-seed before each timed half
    DevBuf<float> d_lg;    // [MAX_ROWS * MAX_LD] working in-place logits buffer
    DevBuf<float> d_pv;    // [MAX_ROWS * ARGMAX_G]
    DevBuf<int32_t> d_pi;  // [MAX_ROWS * ARGMAX_G]
    DevBuf<int32_t> d_ids; // [MAX_ROWS]

    static size_t bytes_per_bank() noexcept {
        const size_t lg_b = static_cast<size_t>(MAX_ROWS) * MAX_LD * sizeof(float);
        const size_t sc_b = static_cast<size_t>(MAX_ROWS) * wsam::ARGMAX_G * (sizeof(float) + sizeof(int32_t));
        const size_t id_b = static_cast<size_t>(MAX_ROWS) * sizeof(int32_t);
        return 2u * lg_b + sc_b + id_b;
    }

    Bank(sycl::queue &q, bool *sf)
        : d_raw(q, static_cast<size_t>(MAX_ROWS) * MAX_LD, sf),
          d_lg(q, static_cast<size_t>(MAX_ROWS) * MAX_LD, sf),
          d_pv(q, static_cast<size_t>(MAX_ROWS) * wsam::ARGMAX_G, sf),
          d_pi(q, static_cast<size_t>(MAX_ROWS) * wsam::ARGMAX_G, sf),
          d_ids(q, static_cast<size_t>(MAX_ROWS), sf) {}
};

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_wide_softcap_argmax [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;
        int rounds = 16;
        if (const char *env = std::getenv("BENCH_ROUNDS"); env && env[0] != '\0') {
            rounds = parse_strict_int("BENCH_ROUNDS", env, 4, 64);
            if ((rounds % 4) != 0) {
                throw std::invalid_argument("BENCH_ROUNDS must be a multiple of 4 in [4, 64] for balanced bank+order rotation");
            }
        }

        Device d(card);
        bool skip_free = false;
        std::printf("bench_wide_softcap_argmax [%s] card=%d dev='%s' rounds=%d\n",
                    fma_tag, card, d.dev.get_info<sycl::info::device::name>().c_str(), rounds);

        // Stage 0: Fail-hard resource gate
        std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / max_wg >= 256) ===\n");
        const KernelRes r_p1 = query_kernel_res<wsam::SoftcapArgmaxPass1K>(d, "wsam::SoftcapArgmaxPass1K");
        const KernelRes r_p2 = query_kernel_res<wsam::SoftcapArgmaxPass2K>(d, "wsam::SoftcapArgmaxPass2K");
        if (!r_p1.ok || r_p1.priv != 0u || r_p1.spill != 0u || r_p1.max_wg < static_cast<size_t>(wsam::PASS1_WG) ||
            !r_p2.ok || r_p2.priv != 0u || r_p2.spill != 0u || r_p2.max_wg < static_cast<size_t>(wsam::PASS2_WG)) {
            std::fprintf(stderr, "ABORT: Stage 0 resource gate failed!\n");
            return 2;
        }

        // Fail-closed live Sysman VRAM preflight
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "VRAM preflight: NOT LIVE (set ZES_ENABLE_SYSMAN=1)\n");
            throw std::runtime_error("VRAM preflight refused: NOT LIVE");
        }
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        const size_t need = static_cast<size_t>(N_BANKS) * Bank::bytes_per_bank() + FLUSH_BYTES + 64u;
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                    static_cast<double>(need) / (1024.0 * 1024.0),
                    static_cast<double>(avail) / (1024.0 * 1024.0),
                    static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
        if (avail < need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        // Explicit inner scope: ALL DevBufs & QueueDrainGuards destroy & drain BEFORE checking skip_free!
        {
            const size_t flush_words = FLUSH_BYTES / sizeof(uint32_t);
            DevBuf<uint32_t> d_flush(d.q, flush_words, &skip_free);
            DevBuf<uint32_t> d_sink(d.q, 1u, &skip_free);
            {
                std::vector<uint32_t> h_fl(flush_words);
                for (size_t i = 0; i < flush_words; ++i) h_fl[i] = static_cast<uint32_t>(i * 2654435761u);
                upload_chunked(d.q, d_flush.data(), h_fl.data(), flush_words, &skip_free);
            }

            std::vector<Bank> banks;
            banks.reserve(N_BANKS);
            for (int b = 0; b < N_BANKS; ++b) banks.emplace_back(d.q, &skip_free);

            {
                std::mt19937_64 rng(0x59eb0001ull);
                std::normal_distribution<float> nd(0.0f, 9.5f);
                std::vector<float> h_raw(static_cast<size_t>(MAX_ROWS) * MAX_LD);
                for (float &x : h_raw) x = nd(rng);
                for (int b = 0; b < N_BANKS; ++b) {
                    upload_chunked(d.q, banks[static_cast<size_t>(b)].d_raw.data(), h_raw.data(), h_raw.size(), &skip_free);
                }
            }

            auto flush_l2 = [&]() {
                QueueDrainGuard drain{d.q, &skip_free};
                d.q.submit([&](sycl::handler &h) {
                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(128u * 256u), sycl::range<1>(256u)),
                                   L2FlushK{d_flush.data(), flush_words, d_sink.data()});
                });
                wait_checked(d.q, &skip_free);
            };

            auto prep_bank = [&](int b, size_t n_lg) {
                QueueDrainGuard drain{d.q, &skip_free};
                d.q.memcpy(banks[static_cast<size_t>(b)].d_lg.data(),
                           banks[static_cast<size_t>(b)].d_raw.data(),
                           n_lg * sizeof(float));
                wait_checked(d.q, &skip_free);
                flush_l2();
            };

            struct Scenario {
                int nrows;
                int vocab;
                int ld;
                const char *label;
            };
            const std::array<Scenario, 6> scenarios{{
                {1,  PROD_VOCAB, 201024, "c=1  V=201024 ld=201024"},
                {8,  PROD_VOCAB, 201024, "c=8  V=201024 ld=201024"},
                {16, PROD_VOCAB, 201024, "c=16 V=201024 ld=201024"},
                {32, PROD_VOCAB, 201024, "c=32 V=201024 ld=201024"},
                {8,  PROD_VOCAB, 201216, "c=8  V=201024 ld=201216"},
                {32, PROD_VOCAB, 201216, "c=32 V=201024 ld=201216"},
            }};

            std::printf("\n=== Cold-L2 Paired-ABBA Shootout (Incumbent: softcap + argmax_rows2 vs Candidate: wsam) ===\n");
            std::printf("%-26s | %10s %10s | %10s %8s %7s | %s\n",
                        "Scenario", "IncMed", "CandMed", "DeltaMed", "Saved%", "Speedup", "Wins");
            std::printf("---------------------------+-----------------------+---------------------------+------\n");

            for (const auto &sc : scenarios) {
                const size_t n_lg = static_cast<size_t>(sc.nrows) * static_cast<size_t>(sc.ld);
                const size_t n_sc = static_cast<size_t>(sc.nrows) * static_cast<size_t>(wsam::ARGMAX_G);
                const size_t n_id = static_cast<size_t>(sc.nrows);

                auto make_plan = [&](int b) {
                    Bank &bk = banks[static_cast<size_t>(b)];
                    wsam::Spec sp{};
                    sp.logits = bk.d_lg.data();
                    sp.out_ids = bk.d_ids.data();
                    sp.pv = bk.d_pv.data();
                    sp.pi = bk.d_pi.data();
                    sp.vocab = sc.vocab;
                    sp.ld = sc.ld;
                    sp.nrows = sc.nrows;
                    sp.cap = PROD_CAP;
                    sp.logits_floats = n_lg;
                    sp.out_ids_elems = n_id;
                    sp.pv_floats = n_sc;
                    sp.pi_elems = n_sc;
                    return wsam::Plan::make(sp);
                };
                const std::array<wsam::Plan, N_BANKS> plans{make_plan(0), make_plan(1)};

                // Pre-verify 0-ULP equality on BOTH Bank 0 AND Bank 1 (both full logits buffer AND out_ids)!
                for (int b = 0; b < N_BANKS; ++b) {
                    const int other = b ^ 1;
                    prep_bank(b, n_lg);
                    prep_bank(other, n_lg);
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        ops::softcap(d.q, banks[static_cast<size_t>(other)].d_lg.data(), n_lg, PROD_CAP);
                        ops::argmax_rows2(d.q, banks[static_cast<size_t>(other)].d_lg.data(),
                                          static_cast<size_t>(sc.ld), sc.vocab, sc.nrows,
                                          banks[static_cast<size_t>(other)].d_ids.data(),
                                          banks[static_cast<size_t>(other)].d_pv.data(),
                                          banks[static_cast<size_t>(other)].d_pi.data());
                        wsam::launch_softcap_argmax(d.q, plans[static_cast<size_t>(b)]);
                        wait_checked(d.q, &skip_free);
                    }
                    std::vector<float> h_lg_inc(n_lg), h_lg_cand(n_lg);
                    std::vector<int32_t> h_id_inc(n_id), h_id_cand(n_id);
                    download_sync(d.q, h_lg_inc.data(), banks[static_cast<size_t>(other)].d_lg.data(), n_lg, &skip_free);
                    download_sync(d.q, h_lg_cand.data(), banks[static_cast<size_t>(b)].d_lg.data(), n_lg, &skip_free);
                    download_sync(d.q, h_id_inc.data(), banks[static_cast<size_t>(other)].d_ids.data(), n_id, &skip_free);
                    download_sync(d.q, h_id_cand.data(), banks[static_cast<size_t>(b)].d_ids.data(), n_id, &skip_free);
                    for (size_t i = 0; i < n_lg; ++i) {
                        if (f_u32(h_lg_inc[i]) != f_u32(h_lg_cand[i])) {
                            std::fprintf(stderr, "PRE-VERIFY FAIL %s bank=%d logit i=%zu\n", sc.label, b, i);
                            return 1;
                        }
                    }
                    for (size_t r = 0; r < n_id; ++r) {
                        if (h_id_inc[r] != h_id_cand[r]) {
                            std::fprintf(stderr, "PRE-VERIFY FAIL %s bank=%d id r=%zu inc=%d cand=%d\n",
                                         sc.label, b, r, h_id_inc[r], h_id_cand[r]);
                            return 1;
                        }
                    }
                }

                // Warmup
                prep_bank(0, n_lg);
                ops::softcap(d.q, banks[0].d_lg.data(), n_lg, PROD_CAP);
                ops::argmax_rows2(d.q, banks[0].d_lg.data(), static_cast<size_t>(sc.ld), sc.vocab, sc.nrows,
                                  banks[0].d_ids.data(), banks[0].d_pv.data(), banks[0].d_pi.data());
                wait_checked(d.q, &skip_free);
                prep_bank(1, n_lg);
                wsam::launch_softcap_argmax(d.q, plans[1]);
                wait_checked(d.q, &skip_free);

                std::vector<double> inc_ms, cand_ms, d_ms;
                int wins = 0;
                for (int rd = 0; rd < rounds; ++rd) {
                    // Complete 4-round balanced schedule: A0 B1 / B0 A1 / A1 B0 / B1 A0
                    const int b0 = (rd >> 1) & 1;
                    const int b1 = b0 ^ 1;
                    double ti = 0.0, tc = 0.0;
                    if ((rd & 1) == 0) {
                        prep_bank(b0, n_lg);
                        const double t0 = ink::now_s();
                        ops::softcap(d.q, banks[static_cast<size_t>(b0)].d_lg.data(), n_lg, PROD_CAP);
                        ops::argmax_rows2(d.q, banks[static_cast<size_t>(b0)].d_lg.data(), static_cast<size_t>(sc.ld),
                                          sc.vocab, sc.nrows, banks[static_cast<size_t>(b0)].d_ids.data(),
                                          banks[static_cast<size_t>(b0)].d_pv.data(),
                                          banks[static_cast<size_t>(b0)].d_pi.data());
                        wait_checked(d.q, &skip_free);
                        ti = (ink::now_s() - t0) * 1e3;

                        prep_bank(b1, n_lg);
                        const double t1 = ink::now_s();
                        wsam::launch_softcap_argmax(d.q, plans[static_cast<size_t>(b1)]);
                        wait_checked(d.q, &skip_free);
                        tc = (ink::now_s() - t1) * 1e3;
                    } else {
                        prep_bank(b0, n_lg);
                        const double t0 = ink::now_s();
                        wsam::launch_softcap_argmax(d.q, plans[static_cast<size_t>(b0)]);
                        wait_checked(d.q, &skip_free);
                        tc = (ink::now_s() - t0) * 1e3;

                        prep_bank(b1, n_lg);
                        const double t1 = ink::now_s();
                        ops::softcap(d.q, banks[static_cast<size_t>(b1)].d_lg.data(), n_lg, PROD_CAP);
                        ops::argmax_rows2(d.q, banks[static_cast<size_t>(b1)].d_lg.data(), static_cast<size_t>(sc.ld),
                                          sc.vocab, sc.nrows, banks[static_cast<size_t>(b1)].d_ids.data(),
                                          banks[static_cast<size_t>(b1)].d_pv.data(),
                                          banks[static_cast<size_t>(b1)].d_pi.data());
                        wait_checked(d.q, &skip_free);
                        ti = (ink::now_s() - t1) * 1e3;
                    }
                    inc_ms.push_back(ti);
                    cand_ms.push_back(tc);
                    d_ms.push_back(ti - tc);
                    if (ti > tc) ++wins;
                }
                const double im = median(inc_ms);
                const double cm = median(cand_ms);
                const double dm = median(d_ms);
                const double saved = im > 0.0 ? (dm / im) * 100.0 : 0.0;
                const double sp = cm > 0.0 ? im / cm : 0.0;
                std::printf("%-26s | %8.4fms %8.4fms | %+8.4fms %+7.2f%% %6.3fx | %2d/%-2d\n",
                            sc.label, im, cm, dm, saved, sp, wins, rounds);
            }

            wait_checked(d.q, &skip_free);
        } // <-- ALL DevBufs & QueueDrainGuards destroyed and drained BEFORE checking skip_free!

        if (skip_free) return 1;
        std::printf("\nALL PRE-VERIFICATIONS PASSED (0-ULP bit-exact) & BENCHMARK COMPLETE.\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
