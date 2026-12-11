// bench_loop_mix_nopriv.cpp: Tier-1 Card-0 resource gate + balanced 4-round cold-L2 paired shootout
// for Mega-Win #59G (src/loop_mix_nopriv.hpp — Zero-Private Loop-Mix Kernels: Scores, Out4, OutAll).
//
// Balanced 4-round cold-L2 rotation (rounds % 4 == 0 enforced pre-Device, default 16; reps == 1 enforced so EVERY
// timed step follows an independent 36 MiB L2 flush):
//   r % 4 == 0: A(bank 0) then B(bank 1)
//   r % 4 == 1: B(bank 0) then A(bank 1)
//   r % 4 == 2: A(bank 1) then B(bank 0)
//   r % 4 == 3: B(bank 1) then A(bank 0)
//
// Matrix (exact Inkling-2-Mini live Pass 1 + Pass 2: ns=2 [h11,h17]/[h23,h29], nqa=24, nqb=24, NQ=48, E=2304;
// plus extra ns=4 coverage):
//   - Scores_2pass:   2 x fz::mix_scores_many  vs 2 x lmnp::launch_scores   (M in {1, 4, 6, 8, 16, 32})
//   - OutAll_2pass:   2 x ops::mix_out(nq=48)  vs 2 x lmnp::launch_out_all  (M in {1, 4, 6, 8, 16})
//   - Out4_24x:      24 x fz::mix_out4         vs 24 x lmnp::launch_out4    (M in {16, 32})
//   - FullStep_2pass: 2 x (Scores + OutAll) for M in {1, 4, 6, 8, 16}, and 2 x (Scores + 12 x Out4) for M=32!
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
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/loop_mix_nopriv.hpp"

using namespace ink;

namespace {

constexpr int NS_PROD = 2;  // Live Inkling-2-Mini passes mix 2 states ([h11,h17] & [h23,h29])
constexpr int NS_MAX_B = 4; // Bank allocates 4 states to also cover extra ns=4 sweep
constexpr int NQA_PROD = 24;
constexpr int NQB_PROD = 24;
constexpr int NQ_PROD = NQA_PROD + NQB_PROD; // 48
constexpr int N_PROD = 2304;
constexpr int MAX_M = 32;
constexpr int PASSES_PER_STEP = 2;
constexpr int LAYERS_PER_PASS = 12;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 36 MiB = 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);
constexpr size_t VRAM_MARGIN = 256ull << 20;
constexpr uint32_t POISON_A_32 = 0x41234567u;
constexpr uint32_t POISON_B_32 = 0x41765432u;

int parse_env_int_strict(const char *name, int def, int min_v, int max_v) {
    const char *v = std::getenv(name);
    if (v == nullptr) return def;
    errno = 0;
    char *end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || x < static_cast<long>(min_v) || x > static_cast<long>(max_v)) {
        throw std::invalid_argument(std::string("invalid ") + name + "='" + v + "' (expected integer in [" +
                                    std::to_string(min_v) + ", " + std::to_string(max_v) + "])");
    }
    return static_cast<int>(x);
}

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) {
        throw std::runtime_error("aborted after prior queue drain failure");
    }
}

void wait_checked(sycl::queue &q, bool *skip_free) {
    try { q.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try { ev.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { wait_checked(q, skip_free); }
        catch (...) {}
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        const size_t alloc_n = std::max<size_t>(1u, n);
        if (alloc_n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: size overflow");
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, alloc_n * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try { wait_checked(*q, skip_free); }
                catch (...) { can_free = false; }
            }
            if (can_free) {
                try { sycl::free(ptr, *q); } catch (...) {}
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

template <class T>
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    const auto *sb = reinterpret_cast<const uint8_t *>(src);
    auto *db = reinterpret_cast<uint8_t *>(dst);
    const size_t tot = n * sizeof(T);
    for (size_t off = 0u; off < tot; off += UPLOAD_CHUNK) {
        const size_t chunk = std::min(UPLOAD_CHUNK, tot - off);
        wait_event_checked(q.memcpy(db + off, sb + off, chunk), skip_free);
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

template <class KN>
std::optional<std::pair<size_t, size_t>> query_kernel_res(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("[resource] %-38s args=%2u  private=%5zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-38s args=%2u  private=%5zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-38s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

void dump_incumbent_bundle_res(Device &d) {
    try {
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev});
        for (const auto &kid : kb.get_kernel_ids()) {
            const sycl::kernel k = kb.get_kernel(kid);
            const std::string fn = k.get_info<sycl::info::kernel::function_name>();
            if (fn.find("mix_scores_many") != std::string::npos ||
                fn.find("mix_out4") != std::string::npos ||
                fn.find("mix_out") != std::string::npos) {
                const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
                const size_t spill = d.dev.has(sycl::aspect::ext_intel_spill_memory_size)
                                         ? k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev)
                                         : 0u;
                std::printf("[incumbent] private=%5zu B  spill=%zu B  kernel=%s\n", priv, spill, fn.c_str());
            }
        }
    } catch (...) {}
}

struct LmnpL2FlushK {
    uint32_t *buf;
    size_t n;
    uint32_t salt;
    void operator()(sycl::id<1> idx) const {
        const size_t i = idx[0];
        if (i < n) buf[i] = static_cast<uint32_t>(i * 2654435761u) ^ salt;
    }
};

void flush_l2(sycl::queue &q, DevBuf<uint32_t> &buf, uint32_t salt, bool *skip_free) {
    const size_t n = buf.size();
    sycl::event ev = q.submit([&](sycl::handler &h) {
        uint32_t *p = buf.data();
        h.parallel_for(sycl::range<1>(n), LmnpL2FlushK{p, n, salt});
    });
    wait_event_checked(ev, skip_free);
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct Bank {
    // 2 passes (Pass 1 & Pass 2) x up to 4 distinct states + per-pass inv/sc + output buffers
    std::array<std::array<DevBuf<float>, NS_MAX_B>, PASSES_PER_STEP> st;
    DevBuf<float> qa;
    DevBuf<float> qb;
    std::array<DevBuf<float>, PASSES_PER_STEP> inv;
    std::array<DevBuf<float>, PASSES_PER_STEP> sc;
    DevBuf<float> out_all;
    DevBuf<float> out0;
    DevBuf<float> out1;
};

Bank make_bank(sycl::queue &q, uint64_t seed, bool *skip_free) {
    const size_t st_n = static_cast<size_t>(MAX_M) * N_PROD;
    const size_t qa_n = static_cast<size_t>(NQA_PROD) * N_PROD;
    const size_t qb_n = static_cast<size_t>(NQB_PROD) * N_PROD;
    const size_t inv_n = static_cast<size_t>(MAX_M) * lmnp::MIX_MAX;
    const size_t sc_n = static_cast<size_t>(MAX_M) * NQ_PROD * lmnp::MIX_MAX;
    const size_t oall_n = static_cast<size_t>(NQ_PROD) * MAX_M * N_PROD;
    const size_t o4_n = static_cast<size_t>(2) * MAX_M * N_PROD;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    std::vector<float> h_st(st_n), h_qa(qa_n), h_qb(qb_n);

    Bank bk{};
    for (int p = 0; p < PASSES_PER_STEP; ++p) {
        for (int s = 0; s < NS_MAX_B; ++s) {
            for (float &v : h_st) v = dist(rng);
            bk.st[static_cast<size_t>(p)][static_cast<size_t>(s)] = DevBuf<float>(q, st_n, skip_free);
            upload_chunked(q, bk.st[static_cast<size_t>(p)][static_cast<size_t>(s)].data(), h_st.data(), st_n, skip_free);
        }
        bk.inv[static_cast<size_t>(p)] = DevBuf<float>(q, inv_n, skip_free);
        bk.sc[static_cast<size_t>(p)] = DevBuf<float>(q, sc_n, skip_free);
    }
    for (float &v : h_qa) v = dist(rng);
    for (float &v : h_qb) v = dist(rng);
    bk.qa = DevBuf<float>(q, qa_n, skip_free);
    bk.qb = DevBuf<float>(q, qb_n, skip_free);
    upload_chunked(q, bk.qa.data(), h_qa.data(), qa_n, skip_free);
    upload_chunked(q, bk.qb.data(), h_qb.data(), qb_n, skip_free);

    bk.out_all = DevBuf<float>(q, oall_n, skip_free);
    bk.out0 = DevBuf<float>(q, o4_n, skip_free);
    bk.out1 = DevBuf<float>(q, o4_n, skip_free);
    return bk;
}

// Pre-verify the ACTUAL timed plans on a bank (both passes) against live incumbents with distinct poisons!
void verify_timed_plans_bank(sycl::queue &q,
                             Bank &bk,
                             int bank_id,
                             int ns,
                             int M,
                             const std::array<ops::MixArgs, PASSES_PER_STEP> &ma,
                             const std::array<std::optional<lmnp::ScoresPlan>, PASSES_PER_STEP> &sc_pl,
                             const std::array<std::optional<lmnp::OutAllPlan>, PASSES_PER_STEP> &oa_pl,
                             const std::array<std::vector<lmnp::Out4Plan>, PASSES_PER_STEP> &o4_pl,
                             bool *skip_free) {
    const size_t inv_n = static_cast<size_t>(M) * lmnp::MIX_MAX;
    const size_t sc_n = static_cast<size_t>(M) * NQ_PROD * lmnp::MIX_MAX;
    const size_t oa_n = static_cast<size_t>(NQ_PROD) * static_cast<size_t>(M) * N_PROD;
    const size_t o4_n = static_cast<size_t>(2) * static_cast<size_t>(M) * N_PROD;
    const float pa = std::bit_cast<float>(POISON_A_32);
    const float pb = std::bit_cast<float>(POISON_B_32);

    std::vector<float> hInvA(inv_n), hInvB(inv_n), hScA(sc_n), hScB(sc_n);
    std::vector<float> hOaA(oa_n), hOaB(oa_n), hO4_0A(o4_n), hO4_0B(o4_n), hO4_1A(o4_n), hO4_1B(o4_n);

    for (int p = 0; p < PASSES_PER_STEP; ++p) {
        const size_t pu = static_cast<size_t>(p);
        // 1) Scores: run incumbent into bk.inv[p]/bk.sc[p] with POISON_A, download, then run timed candidate plan with POISON_B
        wait_event_checked(q.fill<float>(bk.inv[pu].data(), pa, inv_n), skip_free);
        wait_event_checked(q.fill<float>(bk.sc[pu].data(), pa, sc_n), skip_free);
        wait_event_checked(
            fz::mix_scores_many(q, ma[pu], N_PROD, bk.qa.data(), NQA_PROD, bk.qb.data(), NQB_PROD,
                                bk.inv[pu].data(), bk.sc[pu].data(), N_PROD, M),
            skip_free);
        download_sync(q, hInvA.data(), bk.inv[pu].data(), inv_n, skip_free);
        download_sync(q, hScA.data(), bk.sc[pu].data(), sc_n, skip_free);

        wait_event_checked(q.fill<float>(bk.inv[pu].data(), pb, inv_n), skip_free);
        wait_event_checked(q.fill<float>(bk.sc[pu].data(), pb, sc_n), skip_free);
        wait_event_checked(lmnp::launch_scores(q, *sc_pl[pu]), skip_free);
        download_sync(q, hInvB.data(), bk.inv[pu].data(), inv_n, skip_free);
        download_sync(q, hScB.data(), bk.sc[pu].data(), sc_n, skip_free);

        for (int t = 0; t < M; ++t) {
            for (int s = 0; s < ns; ++s) {
                const size_t i = static_cast<size_t>(t) * lmnp::MIX_MAX + static_cast<size_t>(s);
                if (fbits(hInvA[i]) != fbits(hInvB[i])) {
                    throw std::runtime_error("pre-timing sanity: inv 0-ULP mismatch on bank " + std::to_string(bank_id));
                }
            }
            for (int j = 0; j < NQ_PROD; ++j) {
                for (int s = 0; s < ns; ++s) {
                    const size_t i = (static_cast<size_t>(t) * NQ_PROD + static_cast<size_t>(j)) * lmnp::MIX_MAX +
                                     static_cast<size_t>(s);
                    if (fbits(hScA[i]) != fbits(hScB[i])) {
                        throw std::runtime_error("pre-timing sanity: sc 0-ULP mismatch on bank " + std::to_string(bank_id));
                    }
                }
            }
        }

        // 2) OutAll (for M <= 16)
        if (M <= 16) {
            wait_event_checked(q.fill<float>(bk.out_all.data(), pa, oa_n), skip_free);
            wait_event_checked(
                ops::mix_out(q, ma[pu], N_PROD, NQ_PROD, bk.inv[pu].data(), bk.sc[pu].data(),
                             bk.out_all.data(), N_PROD, M),
                skip_free);
            download_sync(q, hOaA.data(), bk.out_all.data(), oa_n, skip_free);

            wait_event_checked(q.fill<float>(bk.out_all.data(), pb, oa_n), skip_free);
            wait_event_checked(lmnp::launch_out_all(q, *oa_pl[pu]), skip_free);
            download_sync(q, hOaB.data(), bk.out_all.data(), oa_n, skip_free);

            for (size_t i = 0; i < oa_n; ++i) {
                if (fbits(hOaA[i]) != fbits(hOaB[i])) {
                    throw std::runtime_error("pre-timing sanity: out_all 0-ULP mismatch on bank " + std::to_string(bank_id));
                }
            }
        }

        // 3) Out4 (check ALL 12 layers per pass for M >= 16)
        if (M >= 16) {
            for (int lay = 0; lay < LAYERS_PER_PASS; ++lay) {
                const int row = 2 * lay;
                wait_event_checked(q.fill<float>(bk.out0.data(), pa, o4_n), skip_free);
                wait_event_checked(q.fill<float>(bk.out1.data(), pa, o4_n), skip_free);
                wait_event_checked(
                    fz::mix_out4(q, ma[pu], N_PROD, bk.inv[pu].data(), bk.sc[pu].data(), NQ_PROD,
                                 sycl::int4{row, row + 1, NQ_PROD / 2 + row, NQ_PROD / 2 + row + 1},
                                 bk.out0.data(), bk.out1.data(), N_PROD, M),
                    skip_free);
                download_sync(q, hO4_0A.data(), bk.out0.data(), o4_n, skip_free);
                download_sync(q, hO4_1A.data(), bk.out1.data(), o4_n, skip_free);

                wait_event_checked(q.fill<float>(bk.out0.data(), pb, o4_n), skip_free);
                wait_event_checked(q.fill<float>(bk.out1.data(), pb, o4_n), skip_free);
                wait_event_checked(lmnp::launch_out4(q, o4_pl[pu][static_cast<size_t>(lay)]), skip_free);
                download_sync(q, hO4_0B.data(), bk.out0.data(), o4_n, skip_free);
                download_sync(q, hO4_1B.data(), bk.out1.data(), o4_n, skip_free);

                for (size_t i = 0; i < o4_n; ++i) {
                    if (fbits(hO4_0A[i]) != fbits(hO4_0B[i]) || fbits(hO4_1A[i]) != fbits(hO4_1B[i])) {
                        throw std::runtime_error("pre-timing sanity: out4 0-ULP mismatch on bank " + std::to_string(bank_id));
                    }
                }
            }
        }
    }
}

void run_4round_shootout(sycl::queue &q,
                         DevBuf<uint32_t> &d_flush,
                         uint32_t &salt,
                         const char *label,
                         int ns,
                         int M,
                         int rounds,
                         int warmup,
                         const std::string &extra_tags,
                         auto &&exec_inc,
                         auto &&exec_cand,
                         bool *skip_free) {
    // reps == 1 strictly: every timed step follows an independent 36 MiB L2 flush!
    auto measure = [&](bool is_cand, int bank_id) -> double {
        flush_l2(q, d_flush, salt++, skip_free);
        const double t0 = ink::now_s();
        if (!is_cand) exec_inc(bank_id);
        else exec_cand(bank_id);
        wait_checked(q, skip_free);
        return (ink::now_s() - t0) * 1e3;
    };

    for (int w = 0; w < warmup; ++w) {
        (void)measure(false, w & 1);
        (void)measure(true, (w + 1) & 1);
    }

    std::vector<double> t_inc(static_cast<size_t>(rounds));
    std::vector<double> t_cand(static_cast<size_t>(rounds));
    std::vector<double> deltas(static_cast<size_t>(rounds));
    int wins = 0;

    for (int r = 0; r < rounds; ++r) {
        // Strict 4-round balanced cold-L2 rotation: A0 B1 / B0 A1 / A1 B0 / B1 A0
        const int phase = r & 3;
        if (phase == 0) {
            t_inc[static_cast<size_t>(r)] = measure(false, 0);
            t_cand[static_cast<size_t>(r)] = measure(true, 1);
        } else if (phase == 1) {
            t_cand[static_cast<size_t>(r)] = measure(true, 0);
            t_inc[static_cast<size_t>(r)] = measure(false, 1);
        } else if (phase == 2) {
            t_inc[static_cast<size_t>(r)] = measure(false, 1);
            t_cand[static_cast<size_t>(r)] = measure(true, 0);
        } else {
            t_cand[static_cast<size_t>(r)] = measure(true, 1);
            t_inc[static_cast<size_t>(r)] = measure(false, 0);
        }
        const double d_ms = t_inc[static_cast<size_t>(r)] - t_cand[static_cast<size_t>(r)];
        deltas[static_cast<size_t>(r)] = d_ms;
        if (d_ms > 0.0) ++wins;
    }

    const double med_inc = median_of(t_inc);
    const double med_cand = median_of(t_cand);
    const double med_delta = median_of(deltas);
    const double saved_pct = (med_inc > 0.0) ? (100.0 * med_delta / med_inc) : 0.0;
    const double speedup = (med_cand > 0.0) ? (med_inc / med_cand) : 0.0;
    std::printf("%-26s %2d %2d | %9.4f %9.4f %+10.4f %+7.2f%% %7.3fx %3d/%-3d%s\n",
                label, ns, M, med_inc, med_cand, med_delta, saved_pct, speedup, wins, rounds, extra_tags.c_str());
}

} // namespace

int main() {
    bool skip_free = false;
    try {
        const int rounds = parse_env_int_strict("INK_BENCH_ROUNDS", 16, 4, 256);
        const int warmup = parse_env_int_strict("INK_BENCH_WARMUP", 2, 0, 32);
        const int reps = parse_env_int_strict("INK_BENCH_REPS", 1, 1, 1);
        (void)reps;
        if ((rounds % 4) != 0) {
            throw std::invalid_argument("INK_BENCH_ROUNDS must be a multiple of 4 for balanced 4-round rotation");
        }

        std::string extra_tags;
        if (rounds < 16) extra_tags += " [shortened]";

        Device d(0);
        std::printf("[device] %s\n", d.dev.get_info<sycl::info::device::name>().c_str());
        std::printf("[config] ns_prod=%d (plus extra ns=4) nq=%d E=%d passes=%d rounds=%d warmup=%d reps=1 l2_flush=%zu MiB%s\n",
                    NS_PROD, NQ_PROD, N_PROD, PASSES_PER_STEP, rounds, warmup, L2_FLUSH_BYTES >> 20, extra_tags.c_str());

        // Stage 0: Fail-hard 0 B priv & 0 B spill gate on ALL 3 candidate kernels (+ incumbent readout).
        std::printf("[stage0] Checking compiled kernel private/spill resources...\n");
        dump_incumbent_bundle_res(d);
        const auto rs = query_kernel_res<lmnp::LoopMixScoresNoPrivK>(d, "candidate lmnp::LoopMixScoresNoPrivK");
        const auto r4 = query_kernel_res<lmnp::LoopMixOut4NoPrivK>(d, "candidate lmnp::LoopMixOut4NoPrivK");
        const auto ra = query_kernel_res<lmnp::LoopMixOutAllNoPrivK>(d, "candidate lmnp::LoopMixOutAllNoPrivK");
        if (!rs || !r4 || !ra) {
            std::fprintf(stderr, "FAIL: spill/private resource introspection unavailable\n");
            return 1;
        }
        if (rs->first != 0u || rs->second != 0u || r4->first != 0u || r4->second != 0u ||
            ra->first != 0u || ra->second != 0u) {
            std::fprintf(stderr, "FAIL: non-zero private/spill on candidate (Scores=%zu/%zu, Out4=%zu/%zu, OutAll=%zu/%zu)\n",
                         rs->first, rs->second, r4->first, r4->second, ra->first, ra->second);
            return 1;
        }
        std::printf("[stage0] PASS (0 B private & 0 B spill on ALL 3 candidate kernels!)\n");

        // Stage 1: Fail-closed live Sysman free VRAM preflight (+256 MiB margin)
        const size_t peak_vram = 128ull << 20;
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "FAIL: device lacks ext_intel_free_memory for VRAM preflight\n");
            return 1;
        }
        const size_t free_vram = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        std::printf("[stage1] Sysman free VRAM = %.1f MiB (peak <= 128 MiB + 256 MiB margin)\n",
                    static_cast<double>(free_vram) / (1024.0 * 1024.0));
        if (free_vram < peak_vram + VRAM_MARGIN) {
            std::fprintf(stderr, "FAIL: insufficient free VRAM\n");
            return 1;
        }

        {
            DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &skip_free);
            QueueDrainGuard drain{d.q, &skip_free};
            std::array<Bank, 2> banks = {make_bank(d.q, 0x5961001ull, &skip_free),
                                         make_bank(d.q, 0x5962002ull, &skip_free)};
            uint32_t salt = 0x5960001u;

            std::printf("\n%-26s %2s %2s | %9s %9s %10s %8s %8s %7s\n",
                        "Workload (1-step cold-L2)", "ns", "M", "Inc(ms)", "Cand(ms)", "MedDelta", "Saved%", "Speedup", "Wins");
            std::printf("--------------------------------------------------------------------------------------------------\n");

            const std::array<int, 2> ns_list = {NS_PROD, 4};
            const std::array<int, 6> ms_prod = {1, 4, 6, 8, 16, 32};
            const std::array<int, 3> ms_extra = {1, 6, 32};

            for (int ns : ns_list) {
                const int *ms_ptr = (ns == NS_PROD) ? ms_prod.data() : ms_extra.data();
                const size_t ms_len = (ns == NS_PROD) ? ms_prod.size() : ms_extra.size();

                for (size_t mi = 0; mi < ms_len; ++mi) {
                    const int M = ms_ptr[mi];
                    check_not_poisoned(&skip_free);
                    const size_t st_n = static_cast<size_t>(M) * N_PROD;
                    const size_t inv_n = static_cast<size_t>(M) * lmnp::MIX_MAX;
                    const size_t sc_n = static_cast<size_t>(M) * NQ_PROD * lmnp::MIX_MAX;
                    const size_t oa_n = static_cast<size_t>(NQ_PROD) * static_cast<size_t>(M) * N_PROD;
                    const size_t o4_n = static_cast<size_t>(2) * static_cast<size_t>(M) * N_PROD;

                    // Build the exact immutable timed plans for both banks & both passes (separate inv[p]/sc[p])
                    std::array<std::array<ops::MixArgs, PASSES_PER_STEP>, 2> ma{};
                    std::array<std::array<std::optional<lmnp::ScoresPlan>, PASSES_PER_STEP>, 2> sc_pl{};
                    std::array<std::array<std::optional<lmnp::OutAllPlan>, PASSES_PER_STEP>, 2> oa_pl{};
                    std::array<std::array<std::vector<lmnp::Out4Plan>, PASSES_PER_STEP>, 2> o4_pl{};

                    for (int b = 0; b < 2; ++b) {
                        Bank &bk = banks[static_cast<size_t>(b)];
                        for (int p = 0; p < PASSES_PER_STEP; ++p) {
                            const size_t pu = static_cast<size_t>(p);
                            ma[static_cast<size_t>(b)][pu].ns = ns;
                            std::array<const float *, lmnp::MIX_MAX> stp{};
                            std::array<size_t, lmnp::MIX_MAX> stc{};
                            for (int s = 0; s < ns; ++s) {
                                ma[static_cast<size_t>(b)][pu].st[s] = bk.st[pu][static_cast<size_t>(s)].data();
                                stp[static_cast<size_t>(s)] = ma[static_cast<size_t>(b)][pu].st[s];
                                stc[static_cast<size_t>(s)] = st_n;
                            }
                            lmnp::ScoresInput si{};
                            si.st = stp; si.st_floats = stc; si.ns = ns; si.ld = N_PROD;
                            si.qa = bk.qa.data(); si.nqa = NQA_PROD; si.qa_floats = bk.qa.size();
                            si.qb = bk.qb.data(); si.nqb = NQB_PROD; si.qb_floats = bk.qb.size();
                            si.inv = bk.inv[pu].data(); si.inv_floats = inv_n;
                            si.sc = bk.sc[pu].data(); si.sc_floats = sc_n;
                            si.n = N_PROD; si.ntok = M;
                            sc_pl[static_cast<size_t>(b)][pu].emplace(lmnp::ScoresPlan::make(si));

                            lmnp::OutAllInput oa{};
                            oa.st = stp; oa.st_floats = stc; oa.ns = ns; oa.ld = N_PROD;
                            oa.nq = NQ_PROD; oa.nq_total = NQ_PROD; oa.q0 = 0;
                            oa.inv = bk.inv[pu].data(); oa.inv_floats = inv_n;
                            oa.sc = bk.sc[pu].data(); oa.sc_floats = sc_n;
                            oa.out = bk.out_all.data(); oa.out_floats = oa_n;
                            oa.n = N_PROD; oa.ntok = M;
                            oa_pl[static_cast<size_t>(b)][pu].emplace(lmnp::OutAllPlan::make(oa));

                            auto &vec = o4_pl[static_cast<size_t>(b)][pu];
                            vec.reserve(LAYERS_PER_PASS);
                            for (int lay = 0; lay < LAYERS_PER_PASS; ++lay) {
                                const int row = 2 * lay;
                                lmnp::Out4Input o4{};
                                o4.st = stp; o4.st_floats = stc; o4.ns = ns; o4.ld = N_PROD;
                                o4.inv = bk.inv[pu].data(); o4.inv_floats = inv_n;
                                o4.sc = bk.sc[pu].data(); o4.sc_floats = sc_n;
                                o4.nq_total = NQ_PROD;
                                o4.qi = {row, row + 1, NQ_PROD / 2 + row, NQ_PROD / 2 + row + 1};
                                o4.out0 = bk.out0.data(); o4.out0_floats = o4_n;
                                o4.out1 = bk.out1.data(); o4.out1_floats = o4_n;
                                o4.n = N_PROD; o4.ntok = M;
                                vec.push_back(lmnp::Out4Plan::make(o4));
                            }
                        }
                    }

                    // Stage 2: Pre-verify the ACTUAL timed plans on BOTH Bank 0 & Bank 1 (also leaves valid inv[p]/sc[p]!)
                    verify_timed_plans_bank(d.q, banks[0], 0, ns, M, ma[0], sc_pl[0], oa_pl[0], o4_pl[0], &skip_free);
                    verify_timed_plans_bank(d.q, banks[1], 1, ns, M, ma[1], sc_pl[1], oa_pl[1], o4_pl[1], &skip_free);

                    // 1) Scores (2 passes/step)
                    run_4round_shootout(
                        d.q, d_flush, salt, "Scores_2pass", ns, M, rounds, warmup, extra_tags,
                        [&](int b) {
                            Bank &bk = banks[static_cast<size_t>(b)];
                            for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                const size_t pu = static_cast<size_t>(p);
                                (void)fz::mix_scores_many(d.q, ma[static_cast<size_t>(b)][pu], N_PROD,
                                                          bk.qa.data(), NQA_PROD, bk.qb.data(), NQB_PROD,
                                                          bk.inv[pu].data(), bk.sc[pu].data(), N_PROD, M);
                            }
                        },
                        [&](int b) {
                            for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                (void)lmnp::launch_scores(d.q, *sc_pl[static_cast<size_t>(b)][static_cast<size_t>(p)]);
                            }
                        },
                        &skip_free);

                    // 2) OutAll (M <= 16 live loop_mix_out: 2 passes/step)
                    if (M <= 16) {
                        run_4round_shootout(
                            d.q, d_flush, salt, "OutAll_2pass (ops::mix)", ns, M, rounds, warmup, extra_tags,
                            [&](int b) {
                                Bank &bk = banks[static_cast<size_t>(b)];
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    const size_t pu = static_cast<size_t>(p);
                                    (void)ops::mix_out(d.q, ma[static_cast<size_t>(b)][pu], N_PROD,
                                                       NQ_PROD, bk.inv[pu].data(), bk.sc[pu].data(), bk.out_all.data(), N_PROD, M);
                                }
                            },
                            [&](int b) {
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    (void)lmnp::launch_out_all(d.q, *oa_pl[static_cast<size_t>(b)][static_cast<size_t>(p)]);
                                }
                            },
                            &skip_free);
                    }

                    // 3) Out4 (M >= 16 wide c=32 / prefill live loop_mix_out: 24 launches/step)
                    if (M >= 16) {
                        run_4round_shootout(
                            d.q, d_flush, salt, "Out4_24x (fz::mix_out4)", ns, M, rounds, warmup, extra_tags,
                            [&](int b) {
                                Bank &bk = banks[static_cast<size_t>(b)];
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    const size_t pu = static_cast<size_t>(p);
                                    for (int lay = 0; lay < LAYERS_PER_PASS; ++lay) {
                                        const int row = 2 * lay;
                                        (void)fz::mix_out4(d.q, ma[static_cast<size_t>(b)][pu], N_PROD,
                                                           bk.inv[pu].data(), bk.sc[pu].data(), NQ_PROD,
                                                           sycl::int4{row, row + 1, NQ_PROD / 2 + row, NQ_PROD / 2 + row + 1},
                                                           bk.out0.data(), bk.out1.data(), N_PROD, M);
                                    }
                                }
                            },
                            [&](int b) {
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    const size_t pu = static_cast<size_t>(p);
                                    for (int lay = 0; lay < LAYERS_PER_PASS; ++lay) {
                                        (void)lmnp::launch_out4(d.q, o4_pl[static_cast<size_t>(b)][pu][static_cast<size_t>(lay)]);
                                    }
                                }
                            },
                            &skip_free);
                    }

                    // 4) Full live step (Scores + OutAll for M<=16; Scores + 24x Out4 for M=32)
                    if (M <= 16) {
                        run_4round_shootout(
                            d.q, d_flush, salt, "FullStep_Scores+OutAll", ns, M, rounds, warmup, extra_tags,
                            [&](int b) {
                                Bank &bk = banks[static_cast<size_t>(b)];
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    const size_t pu = static_cast<size_t>(p);
                                    (void)fz::mix_scores_many(d.q, ma[static_cast<size_t>(b)][pu], N_PROD,
                                                              bk.qa.data(), NQA_PROD, bk.qb.data(), NQB_PROD,
                                                              bk.inv[pu].data(), bk.sc[pu].data(), N_PROD, M);
                                    (void)ops::mix_out(d.q, ma[static_cast<size_t>(b)][pu], N_PROD,
                                                       NQ_PROD, bk.inv[pu].data(), bk.sc[pu].data(), bk.out_all.data(), N_PROD, M);
                                }
                            },
                            [&](int b) {
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    const size_t pu = static_cast<size_t>(p);
                                    (void)lmnp::launch_scores(d.q, *sc_pl[static_cast<size_t>(b)][pu]);
                                    (void)lmnp::launch_out_all(d.q, *oa_pl[static_cast<size_t>(b)][pu]);
                                }
                            },
                            &skip_free);
                    } else {
                        run_4round_shootout(
                            d.q, d_flush, salt, "FullStep_Scores+24xOut4", ns, M, rounds, warmup, extra_tags,
                            [&](int b) {
                                Bank &bk = banks[static_cast<size_t>(b)];
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    const size_t pu = static_cast<size_t>(p);
                                    (void)fz::mix_scores_many(d.q, ma[static_cast<size_t>(b)][pu], N_PROD,
                                                              bk.qa.data(), NQA_PROD, bk.qb.data(), NQB_PROD,
                                                              bk.inv[pu].data(), bk.sc[pu].data(), N_PROD, M);
                                    for (int lay = 0; lay < LAYERS_PER_PASS; ++lay) {
                                        const int row = 2 * lay;
                                        (void)fz::mix_out4(d.q, ma[static_cast<size_t>(b)][pu], N_PROD,
                                                           bk.inv[pu].data(), bk.sc[pu].data(), NQ_PROD,
                                                           sycl::int4{row, row + 1, NQ_PROD / 2 + row, NQ_PROD / 2 + row + 1},
                                                           bk.out0.data(), bk.out1.data(), N_PROD, M);
                                    }
                                }
                            },
                            [&](int b) {
                                for (int p = 0; p < PASSES_PER_STEP; ++p) {
                                    const size_t pu = static_cast<size_t>(p);
                                    (void)lmnp::launch_scores(d.q, *sc_pl[static_cast<size_t>(b)][pu]);
                                    for (int lay = 0; lay < LAYERS_PER_PASS; ++lay) {
                                        (void)lmnp::launch_out4(d.q, o4_pl[static_cast<size_t>(b)][pu][static_cast<size_t>(lay)]);
                                    }
                                }
                            },
                            &skip_free);
                    }
                }
            }
        }

        if (skip_free) {
            std::fprintf(stderr, "FAIL: queue drain failure occurred during benchmark\n");
            return 1;
        }
        std::printf("\nBENCH_DONE (0 B priv, 0 B spill, balanced 4-round cold-L2, reps=1)\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
