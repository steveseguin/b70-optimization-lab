// bench_nvfp4_gu_m24.cpp: Win #61A-4 Phase 2 — <=4 KiB / <=2 KiB SLM + M<=4 Specialized K3/K9 Arms
// Card-0 resource gate + 0-ULP check + 16-round cold-L2 paired ABBA vs slmgu1::XSmall3SlmGu1BarK.

#include "../src/device.hpp"
#include "../src/nvfp4_gu_m24_slm4k.hpp"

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
constexpr int CALLS_PER_STEP = 44;
constexpr int KMAX = 4 * NU; // 32
constexpr int P_ROWS = KMAX + 16;
constexpr int HP_ROWS = KMAX + 16;
constexpr size_t L2_FLUSH_BYTES = 36ull << 20;
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);
constexpr size_t UPLOAD_CHUNK = 32ull << 20;

double now_us() noexcept {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
void split3_f32(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = f32_to_bf16_rne(x);
    const float r1 = x - std::bit_cast<float>(static_cast<uint32_t>(a) << 16);
    b = f32_to_bf16_rne(r1);
    c = f32_to_bf16_rne(r1 - std::bit_cast<float>(static_cast<uint32_t>(b) << 16));
}

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr; T *ptr = nullptr; size_t count = 0; bool *skip_free = nullptr;
    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        if (n > 0) { ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq)); if (!ptr) throw std::bad_alloc(); }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete; DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) { reset(); q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr; }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr && !(skip_free && *skip_free)) { try { q->wait_and_throw(); sycl::free(ptr, *q); } catch (...) {} }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

struct QueueDrainGuard {
    sycl::queue &q; bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept { try { q.wait_and_throw(); } catch (...) { if (skip_free) *skip_free = true; } }
};

struct L2FlushK {
    const uint32_t *buf; size_t n; uint32_t *sink; uint32_t salt;
    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0), stride = it.get_global_range(0);
        uint32_t acc = salt;
        for (size_t i = gid; i < n; i += stride) acc ^= buf[i];
        if (acc == 0x9e3779b9u) sink[0] = acc;
    }
};

void flush_l2(sycl::queue &q, DevBuf<uint32_t> &fbuf, DevBuf<uint32_t> &fsink, uint32_t salt) {
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(65536u), sycl::range<1>(256u)),
                   L2FlushK{fbuf.data(), fbuf.size(), fsink.data(), salt}).wait_and_throw();
}

void upload_chunked(sycl::queue &q, uint8_t *dst, const uint8_t *src, size_t total) {
    for (size_t off = 0; off < total; off += UPLOAD_CHUNK)
        q.memcpy(dst + off, src + off, std::min(UPLOAD_CHUNK, total - off)).wait_and_throw();
}

void fill_nvfp4_tile(std::vector<uint8_t> &tile, const nvsp::Geo &g, uint64_t seed) {
    tile.resize(g.tensor_bytes);
    std::mt19937_64 rng(seed);
    for (int e = 0; e < g.ne; ++e) {
        uint8_t *We = tile.data() + static_cast<size_t>(e) * g.estride;
        for (int b = 0; b < g.nblk; ++b) {
            uint8_t *wb = We + static_cast<size_t>(b) * static_cast<size_t>(g.steps) * nvsp::TB;
            for (int seg = 0; seg < g.ngroups; ++seg) {
                const uint32_t base = 48u + static_cast<uint32_t>((e * 7 + b * 3 + seg * 5) % 28);
                const uint32_t spread = (seg % 5 == 0) ? 0u : (seg % 5 == 1) ? 8u : (seg % 5 == 2) ? 14u : (seg % 5 == 3) ? 24u : 48u;
                for (int kk = 0; kk < nvsp::SEG; ++kk) {
                    const int k = seg * nvsp::SEG + kk, s = k & 3;
                    uint8_t *pb = wb + static_cast<size_t>(k - s) * nvsp::TB;
                    for (int ln = 0; ln < 16; ++ln) {
                        const uint64_t cw = rng();
                        std::memcpy(pb + 128u * s + ln * 8u, &cw, 8u);
                        pb[512u + ln * 4u + s] = static_cast<uint8_t>(std::min<uint32_t>(254u, base + (spread ? rng() % (spread + 1u) : 0u)));
                    }
                }
            }
        }
    }
}

struct RouteMeta { int ntiles = 0; std::array<int32_t, KMAX> exp{}, s0{}, tn{}; };
enum class Regime : int { REAL_ZIPF = 0, HEAVY_OVLP = 1 };
const char *regime_name(Regime r) noexcept { return (r == Regime::REAL_ZIPF) ? "REAL_ZIPF" : "HEAVY_OVLP"; }

RouteMeta gen_route(int M, Regime reg, int layer_idx, uint32_t seed_base) {
    std::mt19937 rng(seed_base + static_cast<uint32_t>(layer_idx * 97 + M * 13 + static_cast<int>(reg) * 7919));
    std::array<int, MODEL_NE> perm{};
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::array<double, MODEL_NE> cdf{};
    const double alpha = (reg == Regime::REAL_ZIPF) ? 0.85 : 1.75;
    const int pool = (reg == Regime::REAL_ZIPF) ? MODEL_NE : 20;
    double sum = 0.0;
    for (int i = 0; i < MODEL_NE; ++i) { sum += (i < pool) ? (1.0 / std::pow(i + 1.5, alpha)) : 0.002; cdf[i] = sum; }
    std::uniform_real_distribution<double> u01(0.0, sum);
    std::array<int, MODEL_NE> counts{};
    for (int tok = 0; tok < M; ++tok) {
        std::array<uint8_t, MODEL_NE> picked{};
        for (int k = 0; k < NU; ++k) {
            int chosen = -1;
            for (int tries = 0; tries < 64; ++tries) {
                int idx = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u01(rng)) - cdf.begin());
                if (idx >= MODEL_NE) idx = MODEL_NE - 1;
                if (!picked[idx]) { chosen = idx; break; }
            }
            if (chosen < 0) for (int i = 0; i < MODEL_NE; ++i) if (!picked[i]) { chosen = i; break; }
            picked[chosen] = 1u;
            ++counts[perm[chosen]];
        }
    }
    RouteMeta rm{}; int s0 = 0;
    for (int e = 0; e < MODEL_NE; ++e) {
        if (counts[e] <= 0) continue;
        rm.exp[rm.ntiles] = e; rm.s0[rm.ntiles] = s0; rm.tn[rm.ntiles] = counts[e];
        ++rm.ntiles; s0 += counts[e];
    }
    return rm;
}

double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <class KN>
void check_res(Device &d, const char *label, size_t req_wg) {
    const sycl::kernel_id id = sycl::get_kernel_id<KN>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
    const sycl::kernel k = kb.get_kernel(id);
    const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
    const size_t max_wg = k.get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
    size_t spill = d.dev.has(sycl::aspect::ext_intel_spill_memory_size)
                       ? k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev) : 0u;
    std::printf("  RES %-22s  priv=%4zu B  spill=%4zu B  max_wg=%4zu (req=%3zu) [%s]\n",
                label, priv, spill, max_wg, req_wg, (priv == 0 && spill == 0 && max_wg >= req_wg) ? "PASS" : "FAIL");
    if (priv != 0 || spill != 0 || max_wg < req_wg) throw std::runtime_error(std::string("Resource gate FAIL: ") + label);
}

} // namespace

int main() {
    try {
        Device d(0);
        constexpr int n_rounds = 16;
        std::printf("[bench_nvgu_m24] device=%s  calls/step=%d  ABBA_rounds=%d\n",
                    d.dev.get_info<sycl::info::device::name>().c_str(), CALLS_PER_STEP, n_rounds);
        check_res<nvgu_m24::XGuM24K3PairedSmallK<4>>(d, "K3_3SG_4K", 48u);
        check_res<nvgu_m24::XGuM24K3Split6SmallK>(d, "K3_6SG_4K", 96u);
        check_res<nvgu_m24::XGuM24K9PairedSmallK<4>>(d, "K9_9SG_M24", 144u);
        check_res<nvgu_m24::XGuM24K3PairedSmallK<2>>(d, "K3_3SG_2K", 48u);
        check_res<nvgu_m24::XGuM24K9PairedSmallK<2>>(d, "K9_9SG_2K", 144u);

        bool flush_skip = false;
        QueueDrainGuard flush_drain{d.q, &flush_skip};
        DevBuf<uint32_t> d_flush(d.q, L2_FLUSH_U32, &flush_skip);
        DevBuf<uint32_t> d_fsink(d.q, 1u, &flush_skip);
        {
            std::vector<uint32_t> init(L2_FLUSH_U32, 0xA5A55A5Au);
            upload_chunked(d.q, reinterpret_cast<uint8_t *>(d_flush.data()), reinterpret_cast<const uint8_t *>(init.data()), L2_FLUSH_BYTES);
        }

        const size_t pp = static_cast<size_t>(P_ROWS) * MODEL_E;
        DevBuf<uint16_t> d_P(d.q, 3u * pp, &flush_skip);
        {
            std::vector<uint16_t> h_P(3u * pp, 0u);
            std::mt19937 rng(0x4444u);
            std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
            for (int r = 0; r < P_ROWS; ++r)
                for (int c = 0; c < MODEL_E; ++c) {
                    uint16_t a, b, cc; split3_f32(dist(rng), a, b, cc);
                    const size_t off = static_cast<size_t>(r) * MODEL_E + c;
                    h_P[off] = a; h_P[pp + off] = b; h_P[2u * pp + off] = cc;
                }
            d.q.memcpy(d_P.data(), h_P.data(), h_P.size() * sizeof(uint16_t)).wait_and_throw();
        }
        DevBuf<float> d_es(d.q, MODEL_NE, &flush_skip);
        {
            std::vector<float> h_es(MODEL_NE);
            std::mt19937 rng(0x2222u); std::uniform_real_distribution<float> dist(0.5f, 1.5f);
            for (int e = 0; e < MODEL_NE; ++e) h_es[e] = dist(rng);
            d.q.memcpy(d_es.data(), h_es.data(), MODEL_NE * sizeof(float)).wait_and_throw();
        }
        std::vector<DevBuf<int32_t>> d_nt, d_exp, d_s0, d_tn;
        for (int v = 0; v < CALLS_PER_STEP; ++v) {
            d_nt.emplace_back(d.q, 1u, &flush_skip);
            d_exp.emplace_back(d.q, KMAX, &flush_skip);
            d_s0.emplace_back(d.q, KMAX, &flush_skip);
            d_tn.emplace_back(d.q, KMAX, &flush_skip);
        }

        const int nffs[] = {256, 320, 576, 1152};
        const int ms[] = {2, 3, 4};
        const Regime regs[] = {Regime::REAL_ZIPF, Regime::HEAVY_OVLP};
        uint32_t salt = 1u;

        std::printf("\n===================================================================================================================\n");
        std::printf("%-4s %-5s %-10s %2s %5s | %-9s | %-11s %9s %9s %7s %5s | %-8s\n",
                    "nff", "Topo", "Regime", "M", "avgNt", "Inc(us)", "Arm", "Cand(us)", "Save(us)", "Gain%", "Wins", "Verdict");
        std::printf("-------------------------------------------------------------------------------------------------------------------\n");

        for (int nff : nffs) {
            const char *topo = (nff == 256 || nff == 320) ? "TP=4" : (nff == 576 ? "TP=2" : "1xB70");
            const int n_banks = (nff == 1152) ? 3 : ((nff == 576) ? 4 : 6);
            const size_t estride = static_cast<size_t>((2 * nff) / 16) * (MODEL_E / 16) * nvsp::TB;
            nvsp::Geo geo{};
            if (nvsp::Geo::make(2 * nff, MODEL_E, MODEL_NE, estride, geo) != nullptr) throw std::runtime_error("Geo::make");
            bool skip_free = false; QueueDrainGuard drain{d.q, &skip_free};
            std::vector<DevBuf<uint8_t>> banks; std::vector<nvsp::Cert> certs; std::vector<nvsp::CertView> views;
            DevBuf<uint8_t> d_tmp(d.q, geo.estride, &skip_free);
            const size_t sc_words = static_cast<size_t>(geo.ne) * geo.nblk * geo.ngroups + 2u;
            DevBuf<uint32_t> d_scratch(d.q, sc_words, &skip_free);
            std::vector<uint8_t> h_tile;
            for (int b = 0; b < n_banks; ++b) {
                banks.emplace_back(d.q, geo.tensor_bytes, &skip_free);
                fill_nvfp4_tile(h_tile, geo, 0x80000ull + nff * 37 + b * 19);
                upload_chunked(d.q, banks.back().data(), h_tile.data(), geo.tensor_bytes);
                certs.push_back(nvsp::pack_tensor(d.q, banks.back().data(), geo, nvsp::Arm::SEP_PACK, d_tmp.data(), geo.estride, d_scratch.data(), sc_words));
                d.q.wait_and_throw();
                views.push_back(nvsp::CertView::from(certs.back()));
            }
            const size_t hpp = static_cast<size_t>(HP_ROWS) * nff;
            DevBuf<uint16_t> d_Hp_inc(d.q, 3u * hpp, &skip_free), d_Hp_cand(d.q, 3u * hpp, &skip_free);

            for (Regime reg : regs) {
                for (int M : ms) {
                    const int K = M * NU, tiles_bound = nvsp::slm_max_tiles(K, MODEL_NE);
                    int sum_nt = 0;
                    for (int v = 0; v < CALLS_PER_STEP; ++v) {
                        const RouteMeta rm = gen_route(M, reg, v, 0x10000u + nff);
                        sum_nt += rm.ntiles;
                        d.q.memcpy(d_nt[v].data(), &rm.ntiles, sizeof(int32_t));
                        d.q.memcpy(d_exp[v].data(), rm.exp.data(), KMAX * sizeof(int32_t));
                        d.q.memcpy(d_s0[v].data(), rm.s0.data(), KMAX * sizeof(int32_t));
                        d.q.memcpy(d_tn[v].data(), rm.tn.data(), KMAX * sizeof(int32_t));
                    }
                    d.q.wait_and_throw();
                    const double avg_nt = static_cast<double>(sum_nt) / CALLS_PER_STEP;

                    std::vector<slmgu1::Plan> inc_plans, cand_plans;
                    for (int v = 0; v < CALLS_PER_STEP; ++v) {
                        slmgu1::ViewArgs va{};
                        va.cert = views[v % n_banks]; va.cols = MODEL_E; va.nff = nff; va.tiles = tiles_bound;
                        va.g = {d_nt[v].data(), d_exp[v].data(), d_s0[v].data(), d_tn[v].data(), KMAX};
                        va.P = d_P.data(); va.pp = pp; va.p_cap = 3u * pp; va.p_rows = P_ROWS; va.one = false;
                        va.escale = d_es.data(); va.escale_cap = MODEL_NE; va.beta = 1.0f; va.lb = 7.0f;
                        va.Hp = d_Hp_inc.data(); va.hpp = hpp; va.hp_cap = 3u * hpp; va.hp_rows = K;
                        inc_plans.push_back(slmgu1::Plan::make(va));
                        va.Hp = d_Hp_cand.data();
                        cand_plans.push_back(slmgu1::Plan::make(va));
                    }

                    auto run_inc = [&]() {
                        for (int v = 0; v < CALLS_PER_STEP; ++v) slmgu1::launch(d.q, inc_plans[v]);
                        d.q.wait_and_throw();
                    };

                    d.q.memset(d_Hp_inc.data(), 0, 3u * hpp * sizeof(uint16_t)).wait_and_throw();
                    slmgu1::launch(d.q, inc_plans.back()).wait_and_throw();
                    std::vector<uint16_t> h_ref(3u * hpp), h_cand(3u * hpp);
                    d.q.memcpy(h_ref.data(), d_Hp_inc.data(), h_ref.size() * sizeof(uint16_t)).wait_and_throw();

                    for (int a = 0; a < nvgu_m24::NUM_ARMS; ++a) {
                        const auto arm = static_cast<nvgu_m24::Arm>(a);
                        if (M > nvgu_m24::arm_max_cnt(arm)) continue;

                        d.q.memset(d_Hp_cand.data(), 0, 3u * hpp * sizeof(uint16_t)).wait_and_throw();
                        nvgu_m24::launch(d.q, cand_plans.back(), arm).wait_and_throw();
                        d.q.memcpy(h_cand.data(), d_Hp_cand.data(), h_cand.size() * sizeof(uint16_t)).wait_and_throw();
                        for (int p = 0; p < 3; ++p)
                            for (int r = 0; r < K; ++r)
                                for (int c = 0; c < nff; ++c)
                                    if (h_ref[p * hpp + r * nff + c] != h_cand[p * hpp + r * nff + c])
                                        throw std::runtime_error(std::string("0-ULP mismatch: ") + nvgu_m24::arm_name(arm));

                        auto run_cand = [&]() {
                            for (int v = 0; v < CALLS_PER_STEP; ++v) nvgu_m24::launch(d.q, cand_plans[v], arm);
                            d.q.wait_and_throw();
                        };

                        flush_l2(d.q, d_flush, d_fsink, salt++); run_inc();
                        flush_l2(d.q, d_flush, d_fsink, salt++); run_cand();

                        std::vector<double> inc_us, cand_us, save_us;
                        int wins = 0;
                        for (int r = 0; r < n_rounds; ++r) {
                            flush_l2(d.q, d_flush, d_fsink, salt++); double t0 = now_us(); run_inc(); double a1 = now_us() - t0;
                            flush_l2(d.q, d_flush, d_fsink, salt++); double t1 = now_us(); run_cand(); double b1 = now_us() - t1;
                            flush_l2(d.q, d_flush, d_fsink, salt++); double t2 = now_us(); run_cand(); double b2 = now_us() - t2;
                            flush_l2(d.q, d_flush, d_fsink, salt++); double t3 = now_us(); run_inc(); double a2 = now_us() - t3;
                            double ai = 0.5 * (a1 + a2), bi = 0.5 * (b1 + b2);
                            inc_us.push_back(ai); cand_us.push_back(bi); save_us.push_back(ai - bi);
                            if (bi < ai) ++wins;
                        }
                        const double mi = median_of(inc_us), mc = median_of(cand_us), ms_ = median_of(save_us);
                        const double pct = 100.0 * ms_ / mi;
                        const char *verdict = (wins >= 12 && ms_ > 20.0) ? "WIN" : (ms_ > 0.0 ? "MARG" : "LOSE");
                        std::printf("%-4d %-5s %-10s %2d %5.1f | %9.1f | %-11s %9.1f %+9.1f %+6.2f%% %2d/%-2d | %-8s\n",
                                    nff, topo, regime_name(reg), M, avg_nt, mi, nvgu_m24::arm_name(arm), mc, ms_, pct, wins, n_rounds, verdict);
                        std::fflush(stdout);
                    }
                }
            }
        }
        std::printf("===================================================================================================================\n");
        std::printf("[DONE] Phase 2 <=4KiB / <=2KiB SLM M=2..4 ABBA complete.\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
}
