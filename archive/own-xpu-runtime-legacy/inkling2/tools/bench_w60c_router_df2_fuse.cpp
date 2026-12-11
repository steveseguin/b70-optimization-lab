// bench_w60c_router_df2_fuse.cpp: Tier-1 Card-3 16-round cold-L2 paired-ABBA microbenchmark
// for Mega-Win #60 Track C (src/w60c_router_df2_fuse.hpp — Levers #60C-1, #60C-2, #60C-3).
//
// Build:
//   scripts/build.sh bench_w60c_router_df2_fuse /home/steve/inkling-work/bin/bench_w60c_router_df2_fuse
//
// Run on Card 3 ONLY:
//   ZE_AFFINITY_MASK=3 scripts/on-card.sh 3 /home/steve/inkling-work/bin/bench_w60c_router_df2_fuse 0

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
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
#include "../src/w60c_router_df2_fuse.hpp"
#include "../src/dflash2_fast.hpp"

using namespace ink;

namespace {

constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t FLUSH_BYTES = 36u * 1024u * 1024u; // 2x B70 18 MiB L2
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;

// Exact incumbent df2_detail::NormBothK (src/dflash2.hpp:167-200).
struct IncNormBothK {
    static constexpr int WG = 256;
    const float *x;
    const float *wn;
    float *out_f32;
    sycl::half *out_h16;
    int E;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float *xr = x + static_cast<size_t>(t) * static_cast<size_t>(E);
        float *of = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(E);
        sycl::half *oh = out_h16 + static_cast<size_t>(t) * static_cast<size_t>(E);
        float ss = 0.0f;
        for (int i = li; i < E; i += WG) {
            const float xv = xr[i];
            ss += xv * xv;
        }
        const float tot = ops::wg_sum<WG>(it, ss, &slm[0]);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E) + eps);
        for (int i = li; i < E; i += WG) {
            const float v = (xr[i] * scale) * wn[i];
            of[i] = v;
            oh[i] = static_cast<sycl::half>(v);
        }
    }
};

struct L2FlushK {
    const uint32_t *buf;
    size_t nwords;
    uint32_t *sink;
    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        uint32_t acc = 0u;
        for (size_t i = gid; i < nwords; i += stride) acc ^= buf[i];
        if (acc == 0x9e3779b9u) sink[0] = acc;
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
        try { wait_checked(q, skip_free); } catch (...) {}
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
            ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq));
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    void reset() noexcept {
        if (q && ptr) {
            if (!skip_free || !*skip_free) {
                try { q->wait(); } catch (...) {}
                sycl::free(ptr, *q);
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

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

void run_l2_flush(sycl::queue &q, const DevBuf<uint32_t> &fbuf, DevBuf<uint32_t> &fsink, bool *skip_free) {
    constexpr size_t FLUSH_WI = 256u * 256u;
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(FLUSH_WI), sycl::range<1>(256u)),
                       L2FlushK{fbuf.data(), fbuf.size(), fsink.data()});
    });
    wait_checked(q, skip_free);
}

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty");
    for (const char *p = s; *p; ++p)
        if (*p < '0' || *p > '9') throw std::invalid_argument(std::string(what) + ": not uint");
    char *end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi)
        throw std::invalid_argument(std::string(what) + ": out of range");
    return static_cast<int>(v);
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
}

double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct AbbaResult {
    double inc_med_us = 0.0;
    double cand_med_us = 0.0;
    double delta_med_us = 0.0; // inc - cand (> 0 means candidate faster)
    int wins = 0;
    int rounds = 0;
};

template <class FnA, class FnB>
AbbaResult run_abba(sycl::queue &q, const DevBuf<uint32_t> &fbuf, DevBuf<uint32_t> &fsink,
                    bool *skip_free, int nrounds, FnA &&run_a, FnB &&run_b, const char *label) {
    // Warmup both arms untimed
    run_l2_flush(q, fbuf, fsink, skip_free);
    run_a(); wait_checked(q, skip_free);
    run_l2_flush(q, fbuf, fsink, skip_free);
    run_b(); wait_checked(q, skip_free);

    std::vector<double> ta(nrounds), tb(nrounds), td(nrounds);
    int wins = 0;
    for (int r = 0; r < nrounds; ++r) {
        auto time_arm = [&](auto &&fn) -> double {
            run_l2_flush(q, fbuf, fsink, skip_free);
            const double t0 = now_us();
            fn();
            wait_checked(q, skip_free);
            return now_us() - t0;
        };
        const double a1 = time_arm(run_a);
        const double b1 = time_arm(run_b);
        const double b2 = time_arm(run_b);
        const double a2 = time_arm(run_a);
        const double am = 0.5 * (a1 + a2);
        const double bm = 0.5 * (b1 + b2);
        const double d = am - bm;
        ta[r] = am;
        tb[r] = bm;
        td[r] = d;
        if (d > 0.0) ++wins;
    }
    AbbaResult res{median_val(ta), median_val(tb), median_val(td), wins, nrounds};
    std::printf("  %-44s inc=%7.2f us  cand=%7.2f us  delta=%+7.2f us (%+5.1f%%)  wins=%2d/%d\n",
                label, res.inc_med_us, res.cand_med_us, res.delta_med_us,
                100.0 * res.delta_med_us / res.inc_med_us, res.wins, res.rounds);
    return res;
}

uint16_t f32_hi16_trunc(float f) noexcept {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16);
}

void fill_f32h(std::vector<uint8_t> &buf, size_t n_elems, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    buf.resize(n_elems * 2u);
    for (size_t i = 0; i < n_elems; ++i) {
        const uint16_t h = f32_hi16_trunc(dist(rng));
        std::memcpy(buf.data() + i * 2u, &h, 2u);
    }
}

void fill_q8_tiles(std::vector<uint8_t> &buf, size_t ntiles, uint32_t seed) {
    buf.resize(ntiles * dspreg::TILE_BYTES);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sd(0.002f, 0.03f);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *p = buf.data() + t * dspreg::TILE_BYTES;
        for (size_t i = 0; i < dspreg::TILE_CODE_BYTES; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t h = dspreg::f32_to_f16_bits(sd(rng) * ((ln & 1) ? -1.0f : 1.0f));
            std::memcpy(p + dspreg::TILE_CODE_BYTES + (size_t)ln * 2u, &h, 2u);
        }
    }
}

void fill_q4_tiles(std::vector<uint8_t> &buf, size_t ntiles, uint32_t seed) {
    buf.resize(ntiles * df2q4::TILE_BYTES);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sd(0.01f, 0.12f);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *p = buf.data() + t * df2q4::TILE_BYTES;
        for (size_t i = 0; i < df2q4::TILE_CODE_BYTES; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t h = dspreg::f32_to_f16_bits(sd(rng) * ((ln & 1) ? -1.0f : 1.0f));
            std::memcpy(p + df2q4::TILE_CODE_BYTES + (size_t)ln * 2u, &h, 2u);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_w60c_router_df2_fuse [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;
        const int nrounds = env_strict_int("BENCH_ROUNDS", 16, 1, 128);

        Device d(card);
        bool skip_free = false;
        std::printf("bench_w60c_router_df2_fuse card=%d dev='%s' rounds=%d (cold-L2 36 MiB flush/half)\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(), nrounds);

        if (!d.dev.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("VRAM preflight refused: NOT LIVE (set ZES_ENABLE_SYSMAN=1)");
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        const size_t need = 256u * 1024u * 1024u;
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB\n",
                    (double)need / (1024.0 * 1024.0), (double)avail / (1024.0 * 1024.0));
        if (avail < need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        {
            DevBuf<uint32_t> d_flush(d.q, FLUSH_BYTES / sizeof(uint32_t), &skip_free);
            DevBuf<uint32_t> d_fsink(d.q, 1u, &skip_free);
            {
                std::vector<uint32_t> hf(d_flush.size(), 0x13572468u);
                upload_chunked(d.q, d_flush.data(), hf.data(), hf.size(), &skip_free);
            }

            // =========================================================================
            // #60C-1: 48-layer Router + RouteGroup chain across M in {2, 4, 6, 7, 8}
            // =========================================================================
            std::printf("\n=== #60C-1: 48x (Router + MoeRouteGroup) Cold-L2 ABBA (28.3 MB W_router) ===\n");
            {
                constexpr int NL = 48, ROWS = 128, COLS = 2304;
                constexpr size_t W_LAYER_B = (size_t)ROWS * (size_t)COLS * 2u;
                constexpr size_t X_LAYER_F = 8u * (size_t)COLS;
                constexpr size_t MAX_K = 64u, MAX_T = 128u + MAX_K / MOE_TS;

                DevBuf<uint8_t> dW(d.q, (size_t)NL * W_LAYER_B, &skip_free);
                DevBuf<float> dX(d.q, (size_t)NL * X_LAYER_F, &skip_free);
                DevBuf<float> dBias(d.q, (size_t)NL * ROWS, &skip_free);
                DevBuf<float> dRlog(d.q, 8u * ROWS, &skip_free);
                DevBuf<float> dRprob(d.q, 8u * ROWS, &skip_free);
                DevBuf<float> dRscore(d.q, 8u * ROWS, &skip_free);
                DevBuf<int32_t> dIds(d.q, MAX_K, &skip_free), dCount(d.q, 1u, &skip_free),
                                dExp(d.q, 128u, &skip_free), dOff(d.q, 129u, &skip_free),
                                dSlots(d.q, MAX_K, &skip_free), dEcnt(d.q, 128u, &skip_free),
                                dNtiles(d.q, 1u, &skip_free), dTexp(d.q, MAX_T, &skip_free),
                                dTs0(d.q, MAX_T, &skip_free), dTn(d.q, MAX_T, &skip_free),
                                dSloc(d.q, MAX_K, &skip_free);
                DevBuf<float> dWts(d.q, MAX_K, &skip_free);

                {
                    std::vector<uint8_t> hw;
                    fill_f32h(hw, (size_t)NL * ROWS * COLS, 0x60c10u);
                    upload_chunked(d.q, dW.data(), hw.data(), hw.size(), &skip_free);
                    std::mt19937 rng(0x60c11u);
                    std::normal_distribution<float> nd(0.0f, 1.0f);
                    std::vector<float> hx(dX.size()), hb(dBias.size());
                    for (float &v : hx) v = nd(rng);
                    for (float &v : hb) v = nd(rng) * 0.2f;
                    upload_chunked(d.q, dX.data(), hx.data(), hx.size(), &skip_free);
                    upload_chunked(d.q, dBias.data(), hb.data(), hb.size(), &skip_free);
                }

                MoeGroups grp{};
                grp.count = dCount.data(); grp.exp = dExp.data(); grp.off = dOff.data();
                grp.slots = dSlots.data(); grp.ecount = dEcnt.data(); grp.ntiles = dNtiles.data();
                grp.tile_exp = dTexp.data(); grp.tile_s0 = dTs0.data(); grp.tile_n = dTn.data();
                grp.sloc = dSloc.data();

                rgo::BufCaps rgo_cap{};
                rgo_cap.logits = 8u * ROWS; rgo_cap.bias = ROWS;
                rgo_cap.ids = MAX_K; rgo_cap.weights = MAX_K; rgo_cap.count = 1u;
                rgo_cap.exp = 128u; rgo_cap.off = 129u; rgo_cap.slots = MAX_K;
                rgo_cap.ecount = 128u; rgo_cap.ntiles = 1u; rgo_cap.tile_exp = MAX_T;
                rgo_cap.tile_s0 = MAX_T; rgo_cap.tile_n = MAX_T; rgo_cap.sloc = MAX_K;

                const int ms[] = {2, 4, 6, 7};
                for (int M : ms) {
                    std::vector<rks::RouterKSplitPlan> inc_rp;
                    std::vector<w60c::RouterKSplitProbPlan> cand_rp;
                    inc_rp.reserve(NL);
                    cand_rp.reserve(NL);
                    for (int l = 0; l < NL; ++l) {
                        rks::Spec rs{dW.data() + (size_t)l * W_LAYER_B, W_LAYER_B,
                                     dX.data() + (size_t)l * X_LAYER_F, X_LAYER_F, COLS,
                                     dRlog.data(), dRlog.size(), ROWS, ROWS, COLS, M};
                        inc_rp.push_back(rks::RouterKSplitPlan::make(rs, rks::Arm::KSPLIT5));

                        w60c::RouterKSplitProbSpec ps{};
                        ps.w = dW.data() + (size_t)l * W_LAYER_B; ps.w_bytes = W_LAYER_B;
                        ps.x = dX.data() + (size_t)l * X_LAYER_F; ps.x_floats = X_LAYER_F; ps.ldx = COLS;
                        ps.bias = dBias.data() + (size_t)l * ROWS; ps.bias_floats = ROWS;
                        ps.rprob = dRprob.data(); ps.rprob_floats = dRprob.size();
                        ps.rscore = dRscore.data(); ps.rscore_floats = dRscore.size();
                        ps.ldy = ROWS; ps.rows = ROWS; ps.cols = COLS; ps.M = M;
                        cand_rp.push_back(w60c::RouterKSplitProbPlan::make(ps, rks::Arm::KSPLIT5));
                    }
                    w60c::RouteGroupPreProbSpec gps{};
                    gps.rprob = dRprob.data(); gps.rprob_floats = dRprob.size();
                    gps.rscore = dRscore.data(); gps.rscore_floats = dRscore.size();
                    gps.wscale = 2.5f; gps.ids = dIds.data(); gps.wts = dWts.data();
                    gps.ntok = M; gps.g = grp; gps.g_caps = rgo_cap;
                    const auto pre_plan = w60c::RouteGroupPreProbPlan::make(gps);

                    char lab[64];
                    std::snprintf(lab, sizeof lab, "60C-1 48x Router+RGO M=%d (KS5->KS5Prob)", M);
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     rks::launch<2, 7>(d.q, inc_rp[l]);
                                     rgo::moe_route_group_opt(d.q, dRlog.data(), dBias.data() + (size_t)l * ROWS,
                                                              ROWS, 8, 2.5f, dIds.data(), dWts.data(), M, grp,
                                                              rgo_cap, rgo::Arm::SORT_PLUS_MASK);
                                 }
                             },
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     w60c::launch_router_ksplit_prob<2, 7, false>(d.q, cand_rp[l]);
                                     w60c::launch_route_group_preprob(d.q, pre_plan);
                                 }
                             },
                             lab);
                }

                // M = 8: Incumbent gemv_v + rgo vs gemv_v + RouteProbK<8> + rgo_preprob
                {
                    Tensor t_f32{};
                    t_f32.name = "ffn_gate_inp.weight"; t_f32.type = G_F32;
                    t_f32.ne = {COLS, ROWS, 1, 1}; t_f32.n_dims = 2;
                    t_f32.bytes = (uint64_t)ROWS * (uint64_t)COLS * 4u;
                    const Tune tm{1, 4, false, 4, true};

                    std::vector<w60c::RouteProbPlan> rp8_plans;
                    std::vector<w60c::RouterKSplitProbPlan> mr4_plans;
                    rp8_plans.reserve(NL);
                    mr4_plans.reserve(NL);
                    for (int l = 0; l < NL; ++l) {
                        w60c::RouteProbSpec rps{dRlog.data(), dRlog.size(),
                                                dBias.data() + (size_t)l * ROWS, ROWS,
                                                dRprob.data(), dRprob.size(),
                                                dRscore.data(), dRscore.size(), 8, 128};
                        rp8_plans.push_back(w60c::RouteProbPlan::make(rps));

                        w60c::RouterKSplitProbSpec ps{};
                        ps.w = dW.data() + (size_t)l * W_LAYER_B; ps.w_bytes = W_LAYER_B;
                        ps.x = dX.data() + (size_t)l * X_LAYER_F; ps.x_floats = X_LAYER_F; ps.ldx = COLS;
                        ps.bias = dBias.data() + (size_t)l * ROWS; ps.bias_floats = ROWS;
                        ps.rprob = dRprob.data(); ps.rprob_floats = dRprob.size();
                        ps.rscore = dRscore.data(); ps.rscore_floats = dRscore.size();
                        ps.ldy = ROWS; ps.rows = ROWS; ps.cols = COLS; ps.M = 8;
                        mr4_plans.push_back(w60c::RouterKSplitProbPlan::make(ps));
                    }
                    w60c::RouteGroupPreProbSpec gps{};
                    gps.rprob = dRprob.data(); gps.rprob_floats = dRprob.size();
                    gps.rscore = dRscore.data(); gps.rscore_floats = dRscore.size();
                    gps.wscale = 2.5f; gps.ids = dIds.data(); gps.wts = dWts.data();
                    gps.ntok = 8; gps.g = grp; gps.g_caps = rgo_cap;
                    const auto pre_plan8 = w60c::RouteGroupPreProbPlan::make(gps);

                    auto run_inc_m8 = [&]() {
                        for (int l = 0; l < NL; ++l) {
                            const WView wv{&t_f32, dW.data() + (size_t)l * W_LAYER_B, (size_t)COLS * 2u, K_F32H};
                            gemv_v(d.q, wv, dX.data() + (size_t)l * X_LAYER_F, COLS, dRlog.data(), ROWS, 8, tm);
                            rgo::moe_route_group_opt(d.q, dRlog.data(), dBias.data() + (size_t)l * ROWS,
                                                     ROWS, 8, 2.5f, dIds.data(), dWts.data(), 8, grp,
                                                     rgo_cap, rgo::Arm::SORT_PLUS_MASK);
                        }
                    };
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             run_inc_m8,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     const WView wv{&t_f32, dW.data() + (size_t)l * W_LAYER_B, (size_t)COLS * 2u, K_F32H};
                                     gemv_v(d.q, wv, dX.data() + (size_t)l * X_LAYER_F, COLS, dRlog.data(), ROWS, 8, tm);
                                     w60c::launch_route_prob_m<8>(d.q, rp8_plans[l]);
                                     w60c::launch_route_group_preprob(d.q, pre_plan8);
                                 }
                             },
                             "60C-1 48x Router+RGO M=8 (+RouteProbK<8>)");
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             run_inc_m8,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     w60c::launch_router_mr4_prob<false>(d.q, mr4_plans[l]);
                                     w60c::launch_route_group_preprob(d.q, pre_plan8);
                                 }
                             },
                             "60C-1 48x Router+RGO M=8 (MR4Prob fused!)");
                }
            }

            // =========================================================================
            // #60C-2: 5x (df2_o + conv1) + 5x (df2_down + conv1) for BOTH Q8 & Q4
            // =========================================================================
            std::printf("\n=== #60C-2: 5+5x df2_o & df2_down CONV1_RESID Cold-L2 ABBA (B=8, N=E=2304, KS=8) ===\n");
            auto bench_60c2 = [&](bool is_q4) {
                constexpr int NL = 5, N = 2304, KO = 4096, KD = 6912, CK = 2, CG = 16;
                constexpr size_t BE = 8u * (size_t)N;
                constexpr size_t NG = (size_t)(N / CG);
                constexpr size_t DYN_N = 8u * 2u * (size_t)CK * NG;
                constexpr size_t BASE_N = 2u * (size_t)CK * (size_t)N;

                const size_t wo_bytes = is_q4 ? df2q4::repack_q4_bytes(N, KO) : dspreg::repack_q8_bytes(N, KO);
                const size_t wd_bytes = is_q4 ? df2q4::repack_q4_bytes(N, KD) : dspreg::repack_q8_bytes(N, KD);
                const size_t wo_tiles = (size_t)(N / 16) * (size_t)(KO / 32);
                const size_t wd_tiles = (size_t)(N / 16) * (size_t)(KD / 32);

                DevBuf<uint8_t> dWo(d.q, (size_t)NL * wo_bytes, &skip_free);
                DevBuf<uint8_t> dWd(d.q, (size_t)NL * wd_bytes, &skip_free);
                DevBuf<uint16_t> dXo(d.q, (size_t)NL * 8u * KO, &skip_free);
                DevBuf<uint16_t> dXd(d.q, (size_t)NL * 8u * KD, &skip_free);
                DevBuf<float> dDyn(d.q, (size_t)(2 * NL) * DYN_N, &skip_free);
                DevBuf<float> dBase(d.q, (size_t)(2 * NL) * BASE_N, &skip_free);
                DevBuf<float> dAo(d.q, BE, &skip_free);
                DevBuf<float> dXres(d.q, BE, &skip_free);

                {
                    std::vector<uint8_t> hwo, hwd;
                    if (is_q4) {
                        fill_q4_tiles(hwo, (size_t)NL * wo_tiles, 0x60c20u);
                        fill_q4_tiles(hwd, (size_t)NL * wd_tiles, 0x60c21u);
                    } else {
                        fill_q8_tiles(hwo, (size_t)NL * wo_tiles, 0x60c22u);
                        fill_q8_tiles(hwd, (size_t)NL * wd_tiles, 0x60c23u);
                    }
                    upload_chunked(d.q, dWo.data(), hwo.data(), hwo.size(), &skip_free);
                    upload_chunked(d.q, dWd.data(), hwd.data(), hwd.size(), &skip_free);

                    std::mt19937 rng(0x60c24u);
                    std::normal_distribution<float> nd(0.0f, 0.5f);
                    std::vector<uint16_t> hxo(dXo.size()), hxd(dXd.size());
                    for (auto &v : hxo) v = dspreg::f32_to_f16_bits(nd(rng));
                    for (auto &v : hxd) v = dspreg::f32_to_f16_bits(nd(rng));
                    upload_chunked(d.q, dXo.data(), hxo.data(), hxo.size(), &skip_free);
                    upload_chunked(d.q, dXd.data(), hxd.data(), hxd.size(), &skip_free);

                    std::vector<float> hd(dDyn.size()), hb(dBase.size()), hx(BE);
                    for (float &v : hd) v = nd(rng) * 0.3f;
                    for (float &v : hb) v = nd(rng) * 0.3f;
                    for (float &v : hx) v = nd(rng);
                    upload_chunked(d.q, dDyn.data(), hd.data(), hd.size(), &skip_free);
                    upload_chunked(d.q, dBase.data(), hb.data(), hb.size(), &skip_free);
                    upload_chunked(d.q, dXres.data(), hx.data(), hx.size(), &skip_free);
                }

                // Pre-build plans outside timed loop (exact production pattern).
                std::vector<df2cf::ConvSide1AddPlan> inc_c1_o, inc_c1_d;
                for (int l = 0; l < NL; ++l) {
                    inc_c1_o.push_back(df2cf::ConvSide1AddPlan::make(df2cf::ConvSide1AddInput{
                        8, N, CK, CG, 1, dAo.data(), BE, dDyn.data() + (size_t)(2 * l) * DYN_N, DYN_N,
                        dBase.data() + (size_t)(2 * l) * BASE_N, BASE_N, dXres.data(), BE}));
                    inc_c1_d.push_back(df2cf::ConvSide1AddPlan::make(df2cf::ConvSide1AddInput{
                        8, N, CK, CG, 1, dAo.data(), BE, dDyn.data() + (size_t)(2 * l + 1) * DYN_N, DYN_N,
                        dBase.data() + (size_t)(2 * l + 1) * BASE_N, BASE_N, dXres.data(), BE}));
                }

                if (!is_q4) {
                    std::vector<dspreg::Plan> inc_o, inc_d;
                    std::vector<w60c::DspQ8Conv1ResidPlan> cand_o, cand_d;
                    for (int l = 0; l < NL; ++l) {
                        inc_o.push_back(dspreg::Plan::make(dspreg::PlanInput{
                            N, KO, 8, dWo.data() + (size_t)l * wo_bytes, wo_bytes,
                            dXo.data() + (size_t)l * 8u * KO, 8u * KO, dAo.data(), BE}));
                        inc_d.push_back(dspreg::Plan::make(dspreg::PlanInput{
                            N, KD, 8, dWd.data() + (size_t)l * wd_bytes, wd_bytes,
                            dXd.data() + (size_t)l * 8u * KD, 8u * KD, dAo.data(), BE}));
                        cand_o.push_back(w60c::DspQ8Conv1ResidPlan::make(w60c::Conv1ResidSpec{
                            N, KO, CK, CG, 1, dWo.data() + (size_t)l * wo_bytes, wo_bytes,
                            dXo.data() + (size_t)l * 8u * KO, 8u * KO,
                            dDyn.data() + (size_t)(2 * l) * DYN_N, DYN_N,
                            dBase.data() + (size_t)(2 * l) * BASE_N, BASE_N, dXres.data(), BE}));
                        cand_d.push_back(w60c::DspQ8Conv1ResidPlan::make(w60c::Conv1ResidSpec{
                            N, KD, CK, CG, 1, dWd.data() + (size_t)l * wd_bytes, wd_bytes,
                            dXd.data() + (size_t)l * 8u * KD, 8u * KD,
                            dDyn.data() + (size_t)(2 * l + 1) * DYN_N, DYN_N,
                            dBase.data() + (size_t)(2 * l + 1) * BASE_N, BASE_N, dXres.data(), BE}));
                    }
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     dspreg::launch_ks<8>(d.q, inc_o[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_o[l]);
                                 }
                             },
                             [&]() {
                                 for (int l = 0; l < NL; ++l) w60c::launch_dsp_q8_conv1_resid(d.q, cand_o[l]);
                             },
                             "60C-2 5x df2_o + conv1 [Q8] (K=4096)");
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     dspreg::launch_ks<8>(d.q, inc_d[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_d[l]);
                                 }
                             },
                             [&]() {
                                 for (int l = 0; l < NL; ++l) w60c::launch_dsp_q8_conv1_resid(d.q, cand_d[l]);
                             },
                             "60C-2 5x df2_down + conv1 [Q8] (K=6912)");
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     dspreg::launch_ks<8>(d.q, inc_o[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_o[l]);
                                     dspreg::launch_ks<8>(d.q, inc_d[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_d[l]);
                                 }
                             },
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     w60c::launch_dsp_q8_conv1_resid(d.q, cand_o[l]);
                                     w60c::launch_dsp_q8_conv1_resid(d.q, cand_d[l]);
                                 }
                             },
                             "60C-2 5+5x df2_o + df2_down [Q8 total]");
                } else {
                    std::vector<df2q4::GemmPlan> inc_o, inc_d;
                    std::vector<w60c::DspQ4Conv1ResidPlan> cand_o, cand_d;
                    for (int l = 0; l < NL; ++l) {
                        df2q4::GemmPlanInput gio{};
                        gio.N = N; gio.K = KO; gio.KS = 8;
                        gio.W = dWo.data() + (size_t)l * wo_bytes; gio.w_bytes = wo_bytes;
                        gio.X = dXo.data() + (size_t)l * 8u * KO; gio.x_elems = 8u * KO;
                        gio.Y_f32 = dAo.data(); gio.y_elems = BE;
                        inc_o.push_back(df2q4::GemmPlan::make(gio));

                        df2q4::GemmPlanInput gid{};
                        gid.N = N; gid.K = KD; gid.KS = 8;
                        gid.W = dWd.data() + (size_t)l * wd_bytes; gid.w_bytes = wd_bytes;
                        gid.X = dXd.data() + (size_t)l * 8u * KD; gid.x_elems = 8u * KD;
                        gid.Y_f32 = dAo.data(); gid.y_elems = BE;
                        inc_d.push_back(df2q4::GemmPlan::make(gid));

                        cand_o.push_back(w60c::DspQ4Conv1ResidPlan::make(w60c::Conv1ResidSpec{
                            N, KO, CK, CG, 1, dWo.data() + (size_t)l * wo_bytes, wo_bytes,
                            dXo.data() + (size_t)l * 8u * KO, 8u * KO,
                            dDyn.data() + (size_t)(2 * l) * DYN_N, DYN_N,
                            dBase.data() + (size_t)(2 * l) * BASE_N, BASE_N, dXres.data(), BE}));
                        cand_d.push_back(w60c::DspQ4Conv1ResidPlan::make(w60c::Conv1ResidSpec{
                            N, KD, CK, CG, 1, dWd.data() + (size_t)l * wd_bytes, wd_bytes,
                            dXd.data() + (size_t)l * 8u * KD, 8u * KD,
                            dDyn.data() + (size_t)(2 * l + 1) * DYN_N, DYN_N,
                            dBase.data() + (size_t)(2 * l + 1) * BASE_N, BASE_N, dXres.data(), BE}));
                    }
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     df2q4::launch_gemm_ks<8, false>(d.q, inc_o[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_o[l]);
                                 }
                             },
                             [&]() {
                                 for (int l = 0; l < NL; ++l) w60c::launch_dsp_q4_conv1_resid(d.q, cand_o[l]);
                             },
                             "60C-2 5x df2_o + conv1 [Q4] (K=4096)");
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     df2q4::launch_gemm_ks<8, false>(d.q, inc_d[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_d[l]);
                                 }
                             },
                             [&]() {
                                 for (int l = 0; l < NL; ++l) w60c::launch_dsp_q4_conv1_resid(d.q, cand_d[l]);
                             },
                             "60C-2 5x df2_down + conv1 [Q4] (K=6912)");
                    run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     df2q4::launch_gemm_ks<8, false>(d.q, inc_o[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_o[l]);
                                     df2q4::launch_gemm_ks<8, false>(d.q, inc_d[l]);
                                     df2cf::launch_conv_side1_add(d.q, inc_c1_d[l]);
                                 }
                             },
                             [&]() {
                                 for (int l = 0; l < NL; ++l) {
                                     w60c::launch_dsp_q4_conv1_resid(d.q, cand_o[l]);
                                     w60c::launch_dsp_q4_conv1_resid(d.q, cand_d[l]);
                                 }
                             },
                             "60C-2 5+5x df2_o + df2_down [Q4 total]");
                }
            };
            bench_60c2(false); // Q8
            bench_60c2(true);  // Q4

            // =========================================================================
            // #60C-3: 10x NormBoth + 1x FinalNorm+Cast (B=8, E=2304, n_draft=7)
            // =========================================================================
            std::printf("\n=== #60C-3: 10x NormBoth + 1x FinalNorm+Cast Cold-L2 ABBA (B=8, E=2304) ===\n");
            {
                constexpr int B = 8, E = 2304, NNORM = 10, N_DRAFT = 7;
                constexpr size_t BE = (size_t)B * (size_t)E;
                const float eps = 1e-6f;

                DevBuf<float> dX(d.q, (size_t)(NNORM + 1) * BE, &skip_free);
                DevBuf<float> dW(d.q, (size_t)(NNORM + 1) * E, &skip_free);
                DevBuf<float> dOf(d.q, BE, &skip_free);
                DevBuf<sycl::half> dOh(d.q, BE, &skip_free);

                {
                    std::mt19937 rng(0x60c30u);
                    std::normal_distribution<float> nd(0.0f, 1.0f);
                    std::vector<float> hx(dX.size()), hw(dW.size());
                    for (float &v : hx) v = nd(rng);
                    for (float &v : hw) v = nd(rng) * 0.5f + 1.0f;
                    upload_chunked(d.q, dX.data(), hx.data(), hx.size(), &skip_free);
                    upload_chunked(d.q, dW.data(), hw.data(), hw.size(), &skip_free);
                }

                std::vector<w60c::NormBothRegPlan> nb_plans;
                for (int i = 0; i < NNORM; ++i) {
                    nb_plans.push_back(w60c::NormBothRegPlan::make(w60c::NormBothRegSpec{
                        dX.data() + (size_t)i * BE, BE, dW.data() + (size_t)i * E, E,
                        dOf.data(), BE, dOh.data(), BE, B, E, eps}));
                }
                const auto fin_plan = w60c::FinalNormCast16Plan::make(w60c::FinalNormCast16Spec{
                    dX.data() + (size_t)NNORM * BE, BE, dW.data() + (size_t)NNORM * E, E,
                    dOf.data(), BE, dOh.data(), BE, B, E, N_DRAFT, eps});
                const size_t cast_active = (size_t)N_DRAFT * (size_t)E;
                const size_t cast_nwg = (BE + df2fast::CastPadF32ToH16K::WG - 1u) / df2fast::CastPadF32ToH16K::WG;

                auto run_inc_10nb = [&]() {
                    for (int i = 0; i < NNORM; ++i) {
                        d.q.submit([&](sycl::handler &hd) {
                            sycl::local_accessor<float, 1> slm(IncNormBothK::WG / SG, hd);
                            hd.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>((size_t)B * IncNormBothK::WG),
                                                  sycl::range<1>(IncNormBothK::WG)),
                                IncNormBothK{dX.data() + (size_t)i * BE, dW.data() + (size_t)i * E,
                                             dOf.data(), dOh.data(), E, eps, slm});
                        });
                    }
                };
                auto run_cand_10nb = [&]() {
                    for (int i = 0; i < NNORM; ++i) w60c::launch_norm_both_reg(d.q, nb_plans[i]);
                };
                auto run_inc_fin = [&]() {
                    ops::rms_norm(d.q, dX.data() + (size_t)NNORM * BE, dOf.data(),
                                  dW.data() + (size_t)NNORM * E, E, B, eps);
                    d.q.submit([&](sycl::handler &hd) {
                        hd.parallel_for(
                            sycl::nd_range<1>(sycl::range<1>(cast_nwg * df2fast::CastPadF32ToH16K::WG),
                                              sycl::range<1>(df2fast::CastPadF32ToH16K::WG)),
                            df2fast::CastPadF32ToH16K{dOf.data() + E, dOh.data(), cast_active, BE});
                    });
                };
                auto run_cand_fin = [&]() { w60c::launch_final_norm_cast16(d.q, fin_plan); };

                run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds, run_inc_10nb, run_cand_10nb,
                         "60C-3A 10x NormBoth -> NormBothRegK");
                run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds, run_inc_fin, run_cand_fin,
                         "60C-3B 1x FinalNorm+Cast -> FinalNormCast16K");
                run_abba(d.q, d_flush, d_fsink, &skip_free, nrounds,
                         [&]() { run_inc_10nb(); run_inc_fin(); },
                         [&]() { run_cand_10nb(); run_cand_fin(); },
                         "60C-3  Total (10x NormBoth + 1x FinalNorm)");
            }
        }

        if (skip_free) {
            std::fprintf(stderr, "ABORT: GPU queue fault detected!\n");
            return 3;
        }
        std::printf("\nDONE ZERO_GPU_FAULTS\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
