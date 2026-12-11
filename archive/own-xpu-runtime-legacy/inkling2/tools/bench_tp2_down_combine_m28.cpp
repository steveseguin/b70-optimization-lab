// bench_tp2_down_combine_m28.cpp: Tier-1 Card-0 cold-L2 paired ABBA microbenchmark for Mega-Win #60A
// (src/tp2_down_combine_m28.hpp — Fused NVFP4 moe_down + rank-local tp2_combine at M=2..8 for TP=4
// shard widths 256/320 and TP=2 shard width 576).
//
// Compares all 3 fused arms (SEG_PAR_32, FULLK_16, FULLK_32) against the exact production incumbent:
//   - M in {2, 4}: nvsp::XSmall3S<1, SEP_PACK> + tp2c8::TP2CombineAll8SegK<NSEG, SG_BCAST>
//   - M in {6, 8}: nvsp::XSmall3SlmDn<NSEG>    + tp2c8::TP2CombineAll8FlatK<SG_BCAST>
//     (also reports XSmall3S + SegK at M=6,8 for completeness)
//
// Across:
//   - nff in {256, 320, 576} (E = 2304, ne = 128)
//   - M   in {2, 4, 6, 8}
//   - Routing distributions:
//       * UNIFORM    : each token picks 8 distinct experts uniformly from 0..127
//       * REAL_ZIPF  : realistic skewed MoE routing (top experts heavily favored)
//       * HEAVY_OVLP : extreme overlap (12-expert hot pool, avg 2.7..5.3 tokens/expert)
//   - Cold L2: 8 independent 128-expert weight banks (256: 340 MB, 320: 425 MB, 576: 573 MB for 6 banks)
//     cycled across 44 calls/half + untimed 36 MiB L2 flush before every timed half in paired ABBA rounds.

#include "../src/device.hpp"
#include "../src/tp2_combine_all8.hpp"
#include "../src/tp2_down_combine_m28.hpp"
#include "../src/xmx_nvfp4_slm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int MODEL_E = 2304;
constexpr int MODEL_NE = 128;
constexpr int NU = 8;
constexpr int CALLS_PER_STEP = 44; // 44 NVFP4 MoE visits per step in Inkling-2-Mini
constexpr size_t L2_FLUSH_BYTES = 36ull << 20; // 2x B70 18 MiB L2
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

double now_us() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = fbits(v);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void split3_f32(float x, uint16_t &a, uint16_t &b, uint16_t &d) noexcept {
    a = f32_to_bf16_rne(x);
    const float r1 = x - std::bit_cast<float>(static_cast<uint32_t>(a) << 16);
    b = f32_to_bf16_rne(r1);
    const float r2 = r1 - std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    d = f32_to_bf16_rne(r2);
}

template <class T>
struct DevBuf {
    Device *dev = nullptr;
    T *ptr = nullptr;
    size_t n = 0;
    bool *skip_free = nullptr;
    DevBuf() = default;
    DevBuf(Device &d, size_t count, bool *sf = nullptr) : dev(&d), n(count), skip_free(sf) {
        ptr = d.alloc_aligned<T>(64u, std::max<size_t>(1u, count));
    }
    ~DevBuf() {
        if (dev && ptr && !(skip_free && *skip_free)) {
            try { dev->release(ptr); } catch (...) {}
        }
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : dev(o.dev), ptr(o.ptr), n(o.n), skip_free(o.skip_free) {
        o.dev = nullptr; o.ptr = nullptr; o.n = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            if (dev && ptr && !(skip_free && *skip_free)) {
                try { dev->release(ptr); } catch (...) {}
            }
            dev = o.dev; ptr = o.ptr; n = o.n; skip_free = o.skip_free;
            o.dev = nullptr; o.ptr = nullptr; o.n = 0; o.skip_free = nullptr;
        }
        return *this;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return n; }
};

struct QueueDrainGuard {
    sycl::queue &q;
    bool &skip_free;
    ~QueueDrainGuard() {
        try { q.wait_and_throw(); } catch (...) { skip_free = true; }
    }
};

struct L2FlushK {
    uint32_t *buf;
    size_t n;
    uint32_t salt;
    void operator()(sycl::id<1> idx) const {
        const size_t i = idx[0];
        if (i < n) buf[i] = buf[i] ^ salt;
    }
};

void flush_l2(sycl::queue &q, DevBuf<uint32_t> &fbuf, uint32_t salt) {
    q.parallel_for(sycl::range<1>(fbuf.size()), L2FlushK{fbuf.data(), fbuf.size(), salt}).wait_and_throw();
}

template <class T>
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t n) {
    if (n > 0) q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n) {
    if (n > 0) q.memcpy(dst, src, n * sizeof(T)).wait_and_throw();
}

void fill_nvfp4_tile(std::vector<uint8_t> &tile, const nvsp::Geo &g, uint32_t seed) {
    tile.resize(g.tensor_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u8d(0, 255);
    for (int e = 0; e < g.ne; ++e) {
        uint8_t *We = tile.data() + static_cast<size_t>(e) * g.estride;
        for (int b = 0; b < g.nblk; ++b) {
            uint8_t *wb = We + static_cast<size_t>(b) * static_cast<size_t>(g.steps) * nvsp::TB;
            for (int p = 0; p < g.steps; p += nvsp::TP) {
                uint8_t *pb = wb + static_cast<size_t>(p) * nvsp::TB;
                for (int i = 0; i < 512; ++i) pb[i] = static_cast<uint8_t>(u8d(rng));
                const uint8_t base = static_cast<uint8_t>(0x34u + ((e + b + p) & 0x1Fu));
                const int mode = (e + b + (p / 16)) % 4;
                for (int ln = 0; ln < 16; ++ln) {
                    for (int s = 0; s < 4; ++s) {
                        uint8_t sc = base;
                        if (mode == 1) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x0Fu));
                        else if (mode == 2) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x1Fu));
                        else if (mode == 3) sc = static_cast<uint8_t>(base + (u8d(rng) & 0x3Fu));
                        pb[512 + 4 * ln + s] = sc;
                    }
                }
            }
        }
    }
}

void fill_hp(std::vector<uint16_t> &hp, int rows, int nff, size_t hpp, uint32_t seed) {
    hp.assign(3u * hpp, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < nff; ++c) {
            uint16_t a, b, d;
            split3_f32(dist(rng), a, b, d);
            hp[static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c)] = a;
            hp[hpp + static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c)] = b;
            hp[2u * hpp + static_cast<size_t>(r) * static_cast<size_t>(nff) + static_cast<size_t>(c)] = d;
        }
    }
}

enum class DistKind : int { UNIFORM = 0, REAL_ZIPF = 1, HEAVY_OVLP = 2 };

const char *dist_name(DistKind dk) {
    switch (dk) {
    case DistKind::UNIFORM: return "UNIFORM";
    case DistKind::REAL_ZIPF: return "REAL_ZIPF";
    case DistKind::HEAVY_OVLP: return "HEAVY_OVLP";
    }
    return "?";
}

struct RouteVisit {
    int ntiles = 0;
    DevBuf<int32_t> d_ntiles;
    DevBuf<int32_t> d_tile_exp;
    DevBuf<int32_t> d_tile_s0;
    DevBuf<int32_t> d_tile_n;
    DevBuf<int32_t> d_slots;
    DevBuf<int32_t> d_sloc;
    DevBuf<int32_t> d_ids;
    DevBuf<float> d_wts;
};

RouteVisit make_visit(Device &d, bool &skip_free, int M, DistKind dk, uint32_t seed) {
    const int K = M * NU;
    std::mt19937 rng(seed);
    std::vector<int32_t> ids(K, 0);
    std::vector<float> wts(K, 0.0f);
    std::uniform_real_distribution<float> wd(0.05f, 0.25f);

    // Precompute Zipfian cumulative weights over 128 experts (alpha = 1.05 -> top 24 get ~65%)
    std::vector<double> z_w(MODEL_NE);
    for (int e = 0; e < MODEL_NE; ++e) z_w[e] = 1.0 / std::pow(static_cast<double>(e + 1), 1.05);
    std::discrete_distribution<int> zdist(z_w.begin(), z_w.end());

    for (int t = 0; t < M; ++t) {
        std::array<uint8_t, MODEL_NE> used{};
        if (dk == DistKind::UNIFORM) {
            std::uniform_int_distribution<int> ud(0, MODEL_NE - 1);
            for (int k = 0; k < NU; ++k) {
                int e = ud(rng);
                while (used[e]) e = (e + 1) % MODEL_NE;
                used[e] = 1;
                ids[static_cast<size_t>(t * NU + k)] = e;
            }
        } else if (dk == DistKind::REAL_ZIPF) {
            // Permute expert popularity per visit seed so different layers have different hot experts
            for (int k = 0; k < NU; ++k) {
                int r = zdist(rng);
                int e = (r * 37 + static_cast<int>(seed & 127u)) % MODEL_NE;
                while (used[e]) e = (e + 1) % MODEL_NE;
                used[e] = 1;
                ids[static_cast<size_t>(t * NU + k)] = e;
            }
        } else { // HEAVY_OVLP: 12-expert hot pool
            int pool[12];
            for (int i = 0; i < 12; ++i) pool[i] = (i * 11 + static_cast<int>(seed & 127u)) % MODEL_NE;
            std::shuffle(pool, pool + 12, rng);
            for (int k = 0; k < NU; ++k) ids[static_cast<size_t>(t * NU + k)] = pool[k];
        }
        float sum = 0.0f;
        for (int k = 0; k < NU; ++k) {
            const float w = wd(rng);
            wts[static_cast<size_t>(t * NU + k)] = w;
            sum += w;
        }
        for (int k = 0; k < NU; ++k) wts[static_cast<size_t>(t * NU + k)] /= sum;
    }

    // Group slots by ascending expert, ascending slot
    std::vector<int32_t> texp(K, 0), ts0(K, 0), tn(K, 0), slots(K, 0), sloc(K, -1);
    int ntiles = 0, cur = 0;
    for (int e = 0; e < MODEL_NE; ++e) {
        std::vector<int> ss;
        for (int s = 0; s < K; ++s)
            if (ids[static_cast<size_t>(s)] == e) ss.push_back(s);
        if (ss.empty()) continue;
        const int cnt = static_cast<int>(ss.size());
        texp[static_cast<size_t>(ntiles)] = e;
        ts0[static_cast<size_t>(ntiles)] = cur;
        tn[static_cast<size_t>(ntiles)] = cnt;
        for (int r = 0; r < cnt; ++r) {
            slots[static_cast<size_t>(cur + r)] = ss[static_cast<size_t>(r)];
            sloc[static_cast<size_t>(ss[static_cast<size_t>(r)])] = (ntiles << 4) | r;
        }
        cur += cnt;
        ++ntiles;
    }

    RouteVisit rv;
    rv.ntiles = ntiles;
    rv.d_ntiles = DevBuf<int32_t>(d, 1, &skip_free);
    rv.d_tile_exp = DevBuf<int32_t>(d, K, &skip_free);
    rv.d_tile_s0 = DevBuf<int32_t>(d, K, &skip_free);
    rv.d_tile_n = DevBuf<int32_t>(d, K, &skip_free);
    rv.d_slots = DevBuf<int32_t>(d, K, &skip_free);
    rv.d_sloc = DevBuf<int32_t>(d, K, &skip_free);
    rv.d_ids = DevBuf<int32_t>(d, K, &skip_free);
    rv.d_wts = DevBuf<float>(d, K, &skip_free);

    const int32_t nt32 = ntiles;
    upload_sync(d.q, rv.d_ntiles.data(), &nt32, 1);
    upload_sync(d.q, rv.d_tile_exp.data(), texp.data(), K);
    upload_sync(d.q, rv.d_tile_s0.data(), ts0.data(), K);
    upload_sync(d.q, rv.d_tile_n.data(), tn.data(), K);
    upload_sync(d.q, rv.d_slots.data(), slots.data(), K);
    upload_sync(d.q, rv.d_sloc.data(), sloc.data(), K);
    upload_sync(d.q, rv.d_ids.data(), ids.data(), K);
    upload_sync(d.q, rv.d_wts.data(), wts.data(), K);
    return rv;
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int parse_env_int(const char *name, int def) {
    const char *v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
}

} // namespace

int main(int argc, char **argv) {
    try {
        const char *cenv = std::getenv("INK_CARD");
        const int card = (argc > 1) ? std::atoi(argv[1]) : ((cenv && *cenv) ? std::atoi(cenv) : 0);
        Device d(card);
        const int n_rounds = parse_env_int("BENCH_ROUNDS", 12);
        std::printf("[bench] card=%d device=%s  calls/step=%d  ABBA_rounds=%d  L2_flush=%zu MiB\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
                    CALLS_PER_STEP, n_rounds, L2_FLUSH_BYTES >> 20);

        bool flush_skip = false;
        DevBuf<uint32_t> d_flush(d, L2_FLUSH_U32, &flush_skip);
        {
            std::vector<uint32_t> init(L2_FLUSH_U32, 0xA5A55A5Au);
            upload_sync(d.q, d_flush.data(), init.data(), L2_FLUSH_U32);
        }
        QueueDrainGuard flush_drain{d.q, flush_skip};

        const int nffs[] = {256, 320, 576};
        const int ms[] = {2, 3, 4, 6, 8};
        const int filter_m = parse_env_int("BENCH_M", 0);
        const DistKind dists[] = {DistKind::UNIFORM, DistKind::REAL_ZIPF, DistKind::HEAVY_OVLP};

        for (int nff : nffs) {
            const int E = MODEL_E;
            const int ne = MODEL_NE;
            const int nseg = tp2dm::nseg_of(nff);
            const int n_banks = (nff == 576) ? 6 : 8; // >= 340..573 MB cold pool (>> 18 MiB L2)
            const size_t estride = static_cast<size_t>(E / 16) * static_cast<size_t>(nff / 16) * nvsp::TB;
            nvsp::Geo geo{};
            const char *gerr = nvsp::Geo::make(E, nff, ne, estride, geo);
            if (gerr != nullptr) throw std::runtime_error(gerr);

            bool skip_free = false;
            std::vector<DevBuf<uint8_t>> banks;
            std::vector<nvsp::Cert> certs;
            std::vector<nvsp::CertView> views;
            banks.reserve(n_banks);
            certs.reserve(n_banks);
            views.reserve(n_banks);

            DevBuf<uint8_t> d_tmp(d, geo.estride, &skip_free);
            const size_t sc_words = static_cast<size_t>(geo.ne) * static_cast<size_t>(geo.nblk) *
                                    static_cast<size_t>(geo.ngroups) + 2u;
            DevBuf<uint32_t> d_scratch(d, sc_words, &skip_free);

            // Build & pack n_banks independent SEP_PACK weight banks
            std::vector<uint8_t> h_tile;
            for (int b = 0; b < n_banks; ++b) {
                banks.emplace_back(d, geo.tensor_bytes, &skip_free);
                fill_nvfp4_tile(h_tile, geo, 0x9000u + static_cast<uint32_t>(nff * 31 + b * 17));
                upload_sync(d.q, banks.back().data(), h_tile.data(), geo.tensor_bytes);
                certs.push_back(nvsp::pack_tensor(d.q, banks.back().data(), geo, nvsp::Arm::SEP_PACK,
                                                  d_tmp.data(), geo.estride, d_scratch.data(), sc_words));
                if (!certs.back().ok) throw std::runtime_error("pack_tensor failed: " + certs.back().why);
                views.push_back(nvsp::CertView::from(certs.back()));
            }

            const int max_K = 8 * NU;
            const int hp_rows = max_K + 8;
            const size_t hpp = static_cast<size_t>(hp_rows) * static_cast<size_t>(nff);
            const size_t s_floats = static_cast<size_t>(max_K) * static_cast<size_t>(nseg) * 8u * static_cast<size_t>(E);
            const size_t yk_floats = static_cast<size_t>(max_K) * static_cast<size_t>(E);
            const size_t yout_floats = static_cast<size_t>(8) * static_cast<size_t>(E);

            DevBuf<uint16_t> d_Hp(d, 3u * hpp, &skip_free);
            DevBuf<float> d_es(d, ne, &skip_free);
            DevBuf<float> d_S(d, s_floats, &skip_free);
            DevBuf<float> d_yk(d, yk_floats, &skip_free);
            DevBuf<float> d_y_inc(d, yout_floats, &skip_free);
            DevBuf<float> d_y_cand(d, yout_floats, &skip_free);
            QueueDrainGuard drain{d.q, skip_free};

            {
                std::vector<uint16_t> h_Hp;
                fill_hp(h_Hp, hp_rows, nff, hpp, 0x5555u + static_cast<uint32_t>(nff));
                upload_sync(d.q, d_Hp.data(), h_Hp.data(), 3u * hpp);

                std::vector<float> h_es(ne);
                std::mt19937 rng(0x1234u + static_cast<uint32_t>(nff));
                std::uniform_real_distribution<float> dist(0.5f, 1.5f);
                for (int e = 0; e < ne; ++e) h_es[static_cast<size_t>(e)] = dist(rng);
                upload_sync(d.q, d_es.data(), h_es.data(), ne);
            }

            std::printf("\n==============================================================================================================\n");
            std::printf("SHARD nff=%d (NSEG=%d, %s, %d cold banks = %.1f MiB)\n",
                        nff, nseg, (nff == 576 ? "TP=2" : "TP=4"), n_banks,
                        static_cast<double>(n_banks) * static_cast<double>(geo.tensor_bytes) / (1024.0 * 1024.0));
            std::printf("==============================================================================================================\n");
            std::printf("%-10s %2s %6s | %-13s %9s | %-10s %9s %9s %7s %5s | %-9s\n",
                        "Dist", "M", "avgU", "Incumbent", "Inc(us)", "Arm", "Cand(us)", "Save(us)", "Gain%", "Wins", "Verdict");
            std::printf("--------------------------------------------------------------------------------------------------------------\n");

            uint32_t flush_salt = 1u;

            for (DistKind dk : dists) {
                for (int M : ms) {
                    if (filter_m > 0 && M != filter_m) continue;
                    const int K = M * NU;
                    // Build 44 independent realistic routing visits
                    std::vector<RouteVisit> visits;
                    visits.reserve(CALLS_PER_STEP);
                    int sum_u = 0;
                    for (int v = 0; v < CALLS_PER_STEP; ++v) {
                        visits.push_back(make_visit(d, skip_free, M, dk,
                                                    0xA0000u + static_cast<uint32_t>(nff * 97 + M * 53 +
                                                                                     static_cast<int>(dk) * 19 + v * 7)));
                        sum_u += visits.back().ntiles;
                    }
                    const double avg_u = static_cast<double>(sum_u) / static_cast<double>(CALLS_PER_STEP);

                    // Pre-build plans for all 44 visits (zero host plan-build overhead inside timed region!)
                    const bool prod_uses_slm_dn = (M >= 6);
                    std::vector<nvsp::Small3Plan> s3_plans;
                    std::vector<nvsp::Small3SlmDnPlan> slmdn_plans;
                    std::vector<tp2c8::Plan> comb_seg_plans;
                    std::vector<tp2c8::Plan> comb_flat_plans;
                    std::array<std::vector<tp2dm::Plan>, tp2dm::NUM_ARMS> cand_plans;

                    s3_plans.reserve(CALLS_PER_STEP);
                    slmdn_plans.reserve(CALLS_PER_STEP);
                    comb_seg_plans.reserve(CALLS_PER_STEP);
                    comb_flat_plans.reserve(CALLS_PER_STEP);
                    for (int a = 0; a < tp2dm::NUM_ARMS; ++a) cand_plans[a].reserve(CALLS_PER_STEP);

                    for (int v = 0; v < CALLS_PER_STEP; ++v) {
                        const auto &rv = visits[static_cast<size_t>(v)];
                        const auto &cv = views[static_cast<size_t>(v % n_banks)];

                        nvsp::Small3ViewArgs sa{};
                        sa.cert = cv; sa.mode = 1; sa.cols = nff; sa.nff = nff; sa.ncol = E; sa.nrb = E / 32;
                        sa.tiles = K;
                        sa.g = {rv.d_ntiles.data(), rv.d_tile_exp.data(), rv.d_tile_s0.data(), rv.d_tile_n.data(),
                                static_cast<size_t>(K)};
                        sa.P = d_Hp.data(); sa.pp = hpp; sa.p_cap = 3u * hpp; sa.p_rows = hp_rows; sa.one = false;
                        sa.S = d_S.data(); sa.s_cap = s_floats;
                        s3_plans.push_back(nvsp::Small3Plan::make(sa));

                        nvsp::Small3SlmDnViewArgs da{};
                        da.cert = cv; da.cols = nff; da.E = E; da.tiles = K;
                        da.g = {rv.d_ntiles.data(), rv.d_tile_exp.data(), rv.d_tile_s0.data(), rv.d_tile_n.data(),
                                static_cast<size_t>(K)};
                        da.slots = rv.d_slots.data(); da.slots_cap = static_cast<size_t>(K);
                        da.P = d_Hp.data(); da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = hp_rows; da.one = false;
                        da.Y = d_yk.data(); da.ldy = E; da.y_rows = K; da.y_cap = yk_floats;
                        slmdn_plans.push_back(nvsp::Small3SlmDnPlan::make(da));

                        tp2c8::Spec cs_seg{};
                        cs_seg.segmented = true; cs_seg.y_src = d_S.data(); cs_seg.y_src_cap = s_floats;
                        cs_seg.sloc = rv.d_sloc.data(); cs_seg.sloc_cap = static_cast<size_t>(K);
                        cs_seg.ids = rv.d_ids.data(); cs_seg.ids_cap = static_cast<size_t>(K);
                        cs_seg.wts = rv.d_wts.data(); cs_seg.wts_cap = static_cast<size_t>(K);
                        cs_seg.escale = d_es.data(); cs_seg.escale_cap = static_cast<size_t>(ne);
                        cs_seg.y_out = d_y_inc.data(); cs_seg.y_out_cap = static_cast<size_t>(M * E);
                        cs_seg.ntok = M; cs_seg.E = E; cs_seg.tiles = K; cs_seg.nseg = nseg; cs_seg.mmax = 8;
                        comb_seg_plans.push_back(tp2c8::Plan::make(cs_seg, tp2c8::Arm::SG_BCAST));

                        tp2c8::Spec cs_flat = cs_seg;
                        cs_flat.segmented = false; cs_flat.y_src = d_yk.data(); cs_flat.y_src_cap = yk_floats;
                        cs_flat.tiles = 0; cs_flat.nseg = 0; cs_flat.mmax = 0;
                        comb_flat_plans.push_back(tp2c8::Plan::make(cs_flat, tp2c8::Arm::SG_BCAST));

                        for (int a = 0; a < tp2dm::NUM_ARMS; ++a) {
                            tp2dm::Spec sp{};
                            sp.cert = cv; sp.ntok = M; sp.E = E; sp.nff = nff;
                            sp.ne_global = ne; sp.e_lo = 0; sp.e_hi = ne;
                            sp.tiles = K; sp.mmax = 8;
                            sp.ntiles = rv.d_ntiles.data(); sp.ntiles_cap = 1u;
                            sp.tile_s0 = rv.d_tile_s0.data(); sp.tile_s0_cap = static_cast<size_t>(K);
                            sp.sloc = rv.d_sloc.data(); sp.sloc_cap = static_cast<size_t>(K);
                            sp.Hp = d_Hp.data(); sp.hpp = hpp; sp.hp_cap = 3u * hpp; sp.hp_rows = hp_rows;
                            sp.ids = rv.d_ids.data(); sp.ids_cap = static_cast<size_t>(K);
                            sp.wts = rv.d_wts.data(); sp.wts_cap = static_cast<size_t>(K);
                            sp.escale = d_es.data(); sp.escale_cap = static_cast<size_t>(ne);
                            sp.y_out = d_y_cand.data(); sp.y_out_cap = static_cast<size_t>(M * E);
                            cand_plans[a].push_back(tp2dm::Plan::make(sp, static_cast<tp2dm::Arm>(a)));
                        }
                    }

                    auto run_inc_s3 = [&]() {
                        for (int v = 0; v < CALLS_PER_STEP; ++v) {
                            nvsp::launch_small3<nvsp::Arm::SEP_PACK, 1>(d.q, s3_plans[v]);
                            tp2c8::detail::launch_arm<tp2c8::Arm::SG_BCAST>(d.q, comb_seg_plans[v], nullptr);
                        }
                        d.q.wait_and_throw();
                    };

                    auto run_inc_slm = [&]() {
                        for (int v = 0; v < CALLS_PER_STEP; ++v) {
                            nvsp::launch_small3_slm_dn(d.q, slmdn_plans[v]);
                            tp2c8::detail::launch_arm<tp2c8::Arm::SG_BCAST>(d.q, comb_flat_plans[v], nullptr);
                        }
                        d.q.wait_and_throw();
                    };

                    // Pick exact production incumbent (XSmall3S+SegK for M<6, XSmall3SlmDn+FlatK for M>=6)
                    auto run_inc = [&]() {
                        if (prod_uses_slm_dn) run_inc_slm();
                        else run_inc_s3();
                    };
                    const char *inc_label = prod_uses_slm_dn ? "SlmDn+Flat8" : "Small3S+Seg8";

                    // Verify 0-ULP exactness on final visit of this cell before timing
                    run_inc();
                    std::vector<float> h_ref(static_cast<size_t>(M * E));
                    download_sync(d.q, h_ref.data(), d_y_inc.data(), h_ref.size());

                    for (int a = 0; a < tp2dm::NUM_ARMS; ++a) {
                        // Skip redundant FULLK_32 for NSEG==1 (identical to SEG_PAR_32)
                        if (nseg == 1 && static_cast<tp2dm::Arm>(a) == tp2dm::Arm::FULLK_32) continue;

                        auto run_cand = [&]() {
                            for (int v = 0; v < CALLS_PER_STEP; ++v) {
                                tp2dm::launch(d.q, cand_plans[a][v]);
                            }
                            d.q.wait_and_throw();
                        };

                        // Warmup + 0-ULP verification
                        run_cand();
                        std::vector<float> h_cand(static_cast<size_t>(M * E));
                        download_sync(d.q, h_cand.data(), d_y_cand.data(), h_cand.size());
                        for (size_t i = 0; i < h_ref.size(); ++i) {
                            if (fbits(h_ref[i]) != fbits(h_cand[i])) {
                                throw std::runtime_error("Bench 0-ULP mismatch!");
                            }
                        }

                        // Extra warmup
                        flush_l2(d.q, d_flush, flush_salt++);
                        run_inc();
                        flush_l2(d.q, d_flush, flush_salt++);
                        run_cand();

                        // Paired cold-L2 ABBA rounds: A -> B -> B -> A
                        std::vector<double> inc_us, cand_us, save_us;
                        inc_us.reserve(n_rounds);
                        cand_us.reserve(n_rounds);
                        save_us.reserve(n_rounds);
                        int wins = 0;

                        for (int r = 0; r < n_rounds; ++r) {
                            flush_l2(d.q, d_flush, flush_salt++);
                            const double t0 = now_us();
                            run_inc();
                            const double a1 = now_us() - t0;

                            flush_l2(d.q, d_flush, flush_salt++);
                            const double t1 = now_us();
                            run_cand();
                            const double b1 = now_us() - t1;

                            flush_l2(d.q, d_flush, flush_salt++);
                            const double t2 = now_us();
                            run_cand();
                            const double b2 = now_us() - t2;

                            flush_l2(d.q, d_flush, flush_salt++);
                            const double t3 = now_us();
                            run_inc();
                            const double a2 = now_us() - t3;

                            const double ai = 0.5 * (a1 + a2);
                            const double bi = 0.5 * (b1 + b2);
                            inc_us.push_back(ai);
                            cand_us.push_back(bi);
                            save_us.push_back(ai - bi);
                            if (bi < ai) ++wins;
                        }

                        const double med_inc = median_of(inc_us);
                        const double med_cand = median_of(cand_us);
                        const double med_save = median_of(save_us);
                        const double pct = 100.0 * med_save / med_inc;
                        const char *verdict = (wins >= (n_rounds * 3) / 4 && med_save > 10.0) ? "WIN"
                                            : (med_save > 0.0) ? "MARGINAL" : "LOSE";
                        std::printf("%-10s %2d %6.1f | %-13s %9.1f | %-10s %9.1f %+9.1f %+6.2f%% %2d/%-2d | %-9s\n",
                                    dist_name(dk), M, avg_u, inc_label, med_inc,
                                    tp2dm::arm_name(static_cast<tp2dm::Arm>(a)),
                                    med_cand, med_save, pct, wins, n_rounds, verdict);
                        std::fflush(stdout);
                    }
                }
            }
        }

        std::printf("\n[DONE] Cold-L2 paired ABBA benchmark complete (all cells 0-ULP verified).\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
}
