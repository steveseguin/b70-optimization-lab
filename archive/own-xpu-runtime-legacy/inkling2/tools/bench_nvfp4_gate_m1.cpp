// bench_nvfp4_gate_m1.cpp: Tier-1 Card-0 cold-L2 paired ABBA microbenchmark for Win #61A-3
// (nvfp4_gate_m1_c1c23.hpp — Plane-Parallel c1/c23 split & K9 arms for M=1 NVFP4 SEP_PACK moe_gate_up).
//
// Compares all 3 candidate arms (C1C23_4SG, K9_9SG, K9_18SG) against exact incumbent
// nvsp::launch_gate_up<nvsp::Arm::SEP_PACK> across:
//   - nff in {256, 320, 576, 1152} (E = 2304, ne = 128, M = 1, 8 active experts/app, 44 apps/step)
//   - Cold L2: multiple independent 128-expert weight banks (>> 18 MiB L2) cycled across 44 apps
//     + untimed 36 MiB L2 flush before every timed half in 16 paired ABBA rounds.

#include "../src/device.hpp"
#include "../src/nvfp4_gate_m1_c1c23.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int MODEL_E = 2304;
constexpr int MODEL_NE = 128;
constexpr int NU = 8;
constexpr int CALLS_PER_STEP = 44; // 44 NVFP4 MoE applications per decode step
constexpr size_t L2_FLUSH_BYTES = 36ull << 20;
constexpr size_t L2_FLUSH_U32 = L2_FLUSH_BYTES / sizeof(uint32_t);

double now_us() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(v);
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

void fill_p(std::vector<uint16_t> &P, int cols, size_t pp, uint32_t seed) {
    P.assign(3u * pp, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
    for (int c = 0; c < cols; ++c) {
        uint16_t a, b, d;
        split3_f32(dist(rng), a, b, d);
        P[static_cast<size_t>(c)] = a;
        P[pp + static_cast<size_t>(c)] = b;
        P[2u * pp + static_cast<size_t>(c)] = d;
    }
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

int main() {
    try {
        Device d(0);
        const int n_rounds = parse_env_int("BENCH_ROUNDS", 16);
        std::printf("[bench_nvgu_m1] device=%s  calls/step=%d  ABBA_rounds=%d  L2_flush=%zu MiB\n",
                    d.dev.get_info<sycl::info::device::name>().c_str(),
                    CALLS_PER_STEP, n_rounds, L2_FLUSH_BYTES >> 20);

        bool flush_skip = false;
        DevBuf<uint32_t> d_flush(d, L2_FLUSH_U32, &flush_skip);
        {
            std::vector<uint32_t> init(L2_FLUSH_U32, 0xA5A55A5Au);
            d.q.memcpy(d_flush.data(), init.data(), init.size() * sizeof(uint32_t)).wait_and_throw();
        }
        QueueDrainGuard flush_drain{d.q, flush_skip};

        const int nffs[] = {256, 320, 576, 1152};
        uint32_t flush_salt = 1u;

        std::printf("\n========================================================================================================\n");
        std::printf("%-6s %-8s %6s | %-10s %9s | %-10s %9s %9s %9s %7s %5s | %-9s\n",
                    "nff", "Topology", "Banks", "Incumbent", "Inc(us)", "Arm", "Cand(us)", "Save(us)", "us/app", "Gain%", "Wins", "Verdict");
        std::printf("--------------------------------------------------------------------------------------------------------\n");

        for (int nff : nffs) {
            const int cols = MODEL_E;
            const int ne = MODEL_NE;
            const int n_banks = (nff == 1152) ? 3 : ((nff == 576) ? 4 : 6); // >= 400..550 MiB cold weight pool
            const size_t estride = static_cast<size_t>((2 * nff) / 16) * static_cast<size_t>(cols / 16) * nvsp::TB;
            nvsp::Geo geo{};
            if (nvsp::Geo::make(2 * nff, cols, ne, estride, geo) != nullptr)
                throw std::runtime_error("Geo::make failed");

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

            std::vector<uint8_t> h_tile;
            for (int b = 0; b < n_banks; ++b) {
                banks.emplace_back(d, geo.tensor_bytes, &skip_free);
                fill_nvfp4_tile(h_tile, geo, 0x8000u + static_cast<uint32_t>(nff * 37 + b * 19));
                d.q.memcpy(banks.back().data(), h_tile.data(), geo.tensor_bytes).wait_and_throw();
                certs.push_back(nvsp::pack_tensor(d.q, banks.back().data(), geo, nvsp::Arm::SEP_PACK,
                                                  d_tmp.data(), geo.estride, d_scratch.data(), sc_words));
                if (!certs.back().ok) throw std::runtime_error("pack_tensor failed: " + certs.back().why);
                views.push_back(nvsp::CertView::from(certs.back()));
            }

            const size_t pp = static_cast<size_t>(cols);
            const size_t hpp = static_cast<size_t>(NU) * static_cast<size_t>(nff);
            DevBuf<uint16_t> d_P(d, 3u * pp, &skip_free);
            DevBuf<uint16_t> d_Hp_inc(d, 3u * hpp, &skip_free);
            DevBuf<uint16_t> d_Hp_cand(d, 3u * hpp, &skip_free);
            DevBuf<float> d_es(d, ne, &skip_free);
            DevBuf<int32_t> d_nt(d, 1, &skip_free);
            DevBuf<int32_t> d_s0(d, NU, &skip_free);
            DevBuf<int32_t> d_tn(d, NU, &skip_free);
            std::vector<DevBuf<int32_t>> d_exps;
            d_exps.reserve(CALLS_PER_STEP);
            QueueDrainGuard drain{d.q, skip_free};

            {
                std::vector<uint16_t> h_P;
                fill_p(h_P, cols, pp, 0x4444u + static_cast<uint32_t>(nff));
                d.q.memcpy(d_P.data(), h_P.data(), h_P.size() * sizeof(uint16_t)).wait_and_throw();

                std::vector<float> h_es(ne);
                std::mt19937 rng(0x2222u + static_cast<uint32_t>(nff));
                std::uniform_real_distribution<float> dist(0.5f, 1.5f);
                for (int e = 0; e < ne; ++e) h_es[e] = dist(rng);
                d.q.memcpy(d_es.data(), h_es.data(), h_es.size() * sizeof(float)).wait_and_throw();

                int32_t nt = NU;
                int32_t s0[NU] = {0, 1, 2, 3, 4, 5, 6, 7};
                int32_t tn[NU] = {1, 1, 1, 1, 1, 1, 1, 1};
                d.q.memcpy(d_nt.data(), &nt, sizeof(int32_t)).wait_and_throw();
                d.q.memcpy(d_s0.data(), s0, sizeof(s0)).wait_and_throw();
                d.q.memcpy(d_tn.data(), tn, sizeof(tn)).wait_and_throw();

                for (int v = 0; v < CALLS_PER_STEP; ++v) {
                    d_exps.emplace_back(d, NU, &skip_free);
                    std::array<uint8_t, MODEL_NE> used{};
                    std::mt19937 vrng(0xC000u + static_cast<uint32_t>(nff * 13 + v * 29));
                    std::uniform_int_distribution<int> ud(0, MODEL_NE - 1);
                    int32_t ex[NU];
                    for (int k = 0; k < NU; ++k) {
                        int e = ud(vrng);
                        while (used[e]) e = (e + 1) % MODEL_NE;
                        used[e] = 1;
                        ex[k] = e;
                    }
                    d.q.memcpy(d_exps.back().data(), ex, sizeof(ex)).wait_and_throw();
                }
            }

            // Pre-build plans for all 44 visits
            std::vector<nvsp::GatePlan> inc_plans;
            std::array<std::vector<nvgu_m1::Plan>, nvgu_m1::NUM_ARMS> cand_plans;
            inc_plans.reserve(CALLS_PER_STEP);
            for (int a = 0; a < nvgu_m1::NUM_ARMS; ++a) cand_plans[a].reserve(CALLS_PER_STEP);

            for (int v = 0; v < CALLS_PER_STEP; ++v) {
                const auto &cv = views[static_cast<size_t>(v % n_banks)];
                nvsp::GateViewArgs ga{};
                ga.cert = cv; ga.cols = cols; ga.nff = nff; ga.tiles = NU;
                ga.g = {d_nt.data(), d_exps[v].data(), d_s0.data(), d_tn.data(), static_cast<size_t>(NU)};
                ga.P = d_P.data(); ga.pp = pp; ga.p_cap = 3u * pp; ga.one = true; ga.p_rows = 1;
                ga.escale = d_es.data(); ga.escale_cap = static_cast<size_t>(ne);
                ga.beta = 1.0f; ga.lb = 7.0f;
                ga.Hp = d_Hp_inc.data(); ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = NU;
                inc_plans.push_back(nvsp::GatePlan::make(ga));

                for (int a = 0; a < nvgu_m1::NUM_ARMS; ++a) {
                    nvgu_m1::Spec sp{};
                    sp.cert = cv; sp.cols = cols; sp.nff = nff; sp.tiles = NU;
                    sp.g = {d_nt.data(), d_exps[v].data(), d_s0.data(), d_tn.data(), static_cast<size_t>(NU)};
                    sp.P = d_P.data(); sp.pp = pp; sp.p_cap = 3u * pp; sp.one = true; sp.p_rows = 1;
                    sp.escale = d_es.data(); sp.escale_cap = static_cast<size_t>(ne);
                    sp.beta = 1.0f; sp.lb = 7.0f;
                    sp.Hp = d_Hp_cand.data(); sp.hpp = hpp; sp.hp_cap = 3u * hpp; sp.hp_rows = NU;
                    cand_plans[a].push_back(nvgu_m1::Plan::make(sp, static_cast<nvgu_m1::Arm>(a)));
                }
            }

            auto run_inc = [&]() {
                for (int v = 0; v < CALLS_PER_STEP; ++v) {
                    nvsp::launch_gate_up<nvsp::Arm::SEP_PACK>(d.q, inc_plans[v]);
                }
                d.q.wait_and_throw();
            };

            run_inc();
            std::vector<uint16_t> h_ref(3u * hpp);
            d.q.memcpy(h_ref.data(), d_Hp_inc.data(), h_ref.size() * sizeof(uint16_t)).wait_and_throw();

            const char *topo = (nff == 256 || nff == 320) ? "TP=4" : (nff == 576 ? "TP=2" : "1xB70");

            for (int a = 0; a < nvgu_m1::NUM_ARMS; ++a) {
                auto run_cand = [&]() {
                    for (int v = 0; v < CALLS_PER_STEP; ++v) {
                        nvgu_m1::launch(d.q, cand_plans[a][v]);
                    }
                    d.q.wait_and_throw();
                };

                run_cand();
                std::vector<uint16_t> h_cand(3u * hpp);
                d.q.memcpy(h_cand.data(), d_Hp_cand.data(), h_cand.size() * sizeof(uint16_t)).wait_and_throw();
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    if (h_ref[i] != h_cand[i]) {
                        throw std::runtime_error("Bench 0-ULP mismatch on arm " +
                                                 std::string(nvgu_m1::arm_name(static_cast<nvgu_m1::Arm>(a))));
                    }
                }

                // Warmup
                flush_l2(d.q, d_flush, flush_salt++);
                run_inc();
                flush_l2(d.q, d_flush, flush_salt++);
                run_cand();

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
                const double per_app = med_save / static_cast<double>(CALLS_PER_STEP);
                const double pct = 100.0 * med_save / med_inc;
                const char *verdict = (wins >= (n_rounds * 3) / 4 && med_save > 20.0) ? "WIN"
                                    : (med_save > 0.0) ? "MARGINAL" : "LOSE";
                std::printf("%-6d %-8s %6d | %-10s %9.1f | %-10s %9.1f %+9.1f %+9.2f %+6.2f%% %2d/%-2d | %-9s\n",
                            nff, topo, n_banks, "XGateS", med_inc,
                            nvgu_m1::arm_name(static_cast<nvgu_m1::Arm>(a)),
                            med_cand, med_save, per_app, pct, wins, n_rounds, verdict);
                std::fflush(stdout);
            }
        }
        std::printf("========================================================================================================\n");
        std::printf("[DONE] M=1 NVFP4 gate_up cold-L2 ABBA benchmark complete.\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        return 1;
    }
}
