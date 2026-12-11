// Tier-1 split-once screen on card 0: every route distribution, the real 3,127-token shape, packed P and XProd2 H
// bit equality, then alternating split_gather8/split_gather8_once + production XProd2 with a 16 MiB follower.
//   INK_MOE_SPLIT_ONCE is an engine switch; this bench calls both device functions directly as its two arms.
//   scripts/build.sh bench_split_once /tmp/bench_split_once
//   /tmp/bench_split_once <model.gguf>
// BENCH_ITERS=<n> (default 8 per arm and order); BENCH_IDS=<raw int32 file> replays 3127*8 real route IDs for the
// 3127-token cases. Other inputs are deterministic. INK_PROF is enabled internally for event timing.
#include "../../src/xmx_moe.hpp"
#include <algorithm>
#include <array>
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
namespace ep = sycl::info::event_profiling;

namespace {
constexpr int NE = 128, KU = 8, E = 2304, NFF = 1152, NL = 20;
constexpr size_t GUARD = 64;
enum class Dist { Random, Identical, Skewed, Dispersed };
const char *dist_name(Dist d) {
    switch (d) {
    case Dist::Random: return "random";
    case Dist::Identical: return "identical";
    case Dist::Skewed: return "skewed";
    case Dist::Dispersed: return "dispersed";
    }
    return "unknown";
}
std::vector<int32_t> make_ids(int ntok, Dist dist, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)ntok * KU);
    std::vector<int> pool(NE);
    std::iota(pool.begin(), pool.end(), 0);
    std::vector<double> weights(NE);
    for (int e = 0; e < NE; ++e) weights[e] = 1.0 / (5.0 + (e * 53) % NE);
    if (dist == Dist::Identical) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int t = 0; t < ntok; ++t) std::copy_n(pool.begin(), KU, ids.begin() + (size_t)t * KU);
        return ids;
    }
    for (int t = 0; t < ntok; ++t) {
        if (dist == Dist::Dispersed) {
            for (int k = 0; k < KU; ++k) ids[(size_t)t * KU + k] = (t * 13 + k * (NE / KU)) % NE;
        } else if (dist == Dist::Random) {
            for (int k = 0; k < KU; ++k) {
                const int j = k + (int)(rng() % (NE - k));
                std::swap(pool[k], pool[j]);
                ids[(size_t)t * KU + k] = pool[k];
            }
        } else {
            std::vector<char> used(NE, 0);
            for (int k = 0; k < KU; ++k) {
                int e = 0;
                do {
                    std::discrete_distribution<int> pick(weights.begin(), weights.end());
                    e = pick(rng);
                } while (used[e]);
                used[e] = 1;
                ids[(size_t)t * KU + k] = e;
            }
        }
    }
    return ids;
}
std::vector<int32_t> real_ids(int ntok, Dist dist, std::mt19937 &rng) {
    if (const char *path = std::getenv("BENCH_IDS")) {
        std::FILE *f = std::fopen(path, "rb");
        if (!f) throw std::runtime_error("bench_split_once: cannot open BENCH_IDS");
        std::vector<int32_t> ids((size_t)3127 * KU);
        const size_t got = std::fread(ids.data(), sizeof(int32_t), ids.size(), f);
        const bool extra = std::fgetc(f) != EOF;
        std::fclose(f);
        if (got != ids.size() || extra) throw std::runtime_error("bench_split_once: BENCH_IDS must contain exactly 3127*8 int32");
        for (int32_t e : ids)
            if (e < 0 || e >= NE) throw std::runtime_error("bench_split_once: BENCH_IDS expert out of range");
        return ids;
    }
    return make_ids(ntok, dist, rng);
}
double event_us(const sycl::event &e) {
    return (e.get_profiling_info<ep::command_end>() - e.get_profiling_info<ep::command_start>()) * 1e-3;
}
double span_us(const sycl::event &a, const sycl::event &b) {
    return (b.get_profiling_info<ep::command_end>() - a.get_profiling_info<ep::command_start>()) * 1e-3;
}
void compare_words(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t live, uint16_t poison,
                   const char *what, const char *name) {
    if (a.size() != live + GUARD || b.size() != a.size()) throw std::runtime_error("bench_split_once: compare size");
    for (size_t i = 0; i < live; ++i)
        if (a[i] != b[i]) {
            std::fprintf(stderr, "bench_split_once: %s %s DIFF at %zu: 0x%04x / 0x%04x\n", name, what, i, a[i], b[i]);
            throw std::runtime_error("bench_split_once: bit mismatch");
        }
    for (size_t i = live; i < live + GUARD; ++i)
        if (a[i] != poison || b[i] != poison) throw std::runtime_error("bench_split_once: device guard overwritten");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: bench_split_once <model.gguf>   (card 0)\n");
        return 2;
    }
    try {
        setenv("INK_PROF", "1", 1);
        GGUF gf(argv[1]);
        Device d(0);
        Weights weights;
        weights.upload(d, gf, false);
        auto views = planarize(d, gf, weights, false);
        std::vector<WView> gu(NL);
        std::vector<const float *> gus(NL, nullptr);
        for (int l = 0; l < NL; ++l) {
            gu[l] = views.at("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
            if (gu[l].kind != K_NVFP4P || gu[l].t->ne[0] != E || gu[l].t->ne[1] != 2 * NFF || gu[l].t->ne[2] != NE)
                throw std::runtime_error("bench_split_once: layer is not the expected NVFP4 gate/up shape");
            const std::string sname = "blk." + std::to_string(l) + ".ffn_gate_up_exps.scale";
            if (auto it = views.find(sname); it != views.end()) gus[l] = (const float *)it->second.p;
        }
        const size_t gub = gu[0].rb * (size_t)(2 * NFF);
        uint8_t *tmp = d.alloc<uint8_t>(gub);
        for (int l = 0; l < NL; ++l)
            xm::repack_tiles(d.q, const_cast<uint8_t *>(gu[l].p), gu[l].rb, 2 * NFF, E, NE, tmp);
        d.release(tmp);

        const int max_ntok = 3127, max_k = max_ntok * KU;
        const int max_tiles = MoeGroups::max_tiles(NE, max_k), max_stb = xm::Super::bound(NE, max_k, 4);
        const size_t max_p = (size_t)max_tiles * 3 * MOE_TS * E;
        const size_t max_h = (size_t)max_tiles * 3 * MOE_TS * NFF;
        float *x = d.alloc<float>((size_t)max_ntok * E);
        int32_t *ids = d.alloc<int32_t>(max_k);
        // aligned leading + trailing guards around P and Hp
        uint16_t *P_raw = d.alloc<uint16_t>(max_p + 2 * GUARD), *Hp_raw = d.alloc<uint16_t>(max_h + 2 * GUARD);
        uint16_t *P = P_raw + GUARD, *Hp = Hp_raw + GUARD;
        MoeGroups grp;
        grp.alloc(d, NE, max_k);
        grp.sloc = d.alloc<int32_t>(max_k);
        xm::Super st;
        st.alloc(d, NE, max_k, 4);
        const float situ_beta = 4.0f, situ_lbeta = 25.0f;

        // The follower is the lab's plain 16 MiB read. Four buffers prevent repeated arms from reading one hot buffer.
        const size_t FN = (size_t)4 << 20;
        std::array<uint32_t *, 4> fb{};
        for (auto &b : fb) { b = d.alloc<uint32_t>(FN); d.q.memset(b, 1, FN * 4).wait_and_throw(); }
        const size_t nsg = FN / 16 / 16;
        uint32_t *fo = d.alloc<uint32_t>(nsg);
        auto follower = [&](uint32_t *buf) {
            return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)),
                                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
                uint32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += buf[base + k * 16 + sg.get_local_id()[0]];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
                if (sg.leader()) fo[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
            });
        };
        d.q.memset(fo, 0, nsg * 4).wait_and_throw();
        follower(fb[0]).wait_and_throw();
        std::vector<uint32_t> checksum(nsg);
        d.get(checksum.data(), fo, nsg);
        const uint32_t expected_sum = 0x01010101u * 256u;
        if (std::any_of(checksum.begin(), checksum.end(), [&](uint32_t v) { return v != expected_sum; }))
            throw std::runtime_error("bench_split_once: 16 MiB follower checksum");

        int iters = 8;
        if (const char *iv = std::getenv("BENCH_ITERS")) {
            char *ep = nullptr;
            const long v = std::strtol(iv, &ep, 10);
            if (!iv[0] || *ep || v <= 0 || v > 1000) throw std::runtime_error("bench_split_once: bad BENCH_ITERS");
            iters = (int)v;
        }
        auto check_buf = [&](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t live, uint16_t p0, uint16_t p1,
                             const char *what, const char *name) {
            if (a.size() != live + 2 * GUARD || b.size() != a.size()) throw std::runtime_error("bench_split_once: compare size");
            for (size_t i = 0; i < GUARD; ++i)
                if (a[i] != p0 || b[i] != p1 || a[GUARD + live + i] != p0 || b[GUARD + live + i] != p1)
                    throw std::runtime_error(std::string("bench_split_once: guard overwritten: ") + name + " " + what);
            for (size_t i = 0; i < live; ++i)
                if (a[GUARD + i] != b[GUARD + i]) {
                    std::fprintf(stderr, "bench_split_once: %s %s DIFF at %zu: 0x%04x / 0x%04x\n", name, what, i, a[GUARD + i], b[GUARD + i]);
                    throw std::runtime_error("bench_split_once: bit mismatch");
                }
        };
        int real_shape_gains = 0;
        for (int ntok : {17, 3127})
            for (Dist dist : {Dist::Random, Dist::Identical, Dist::Skewed, Dist::Dispersed}) {
                std::mt19937 rng(7000 + ntok * 10 + (int)dist);
                std::vector<int32_t> hid = make_ids(ntok, dist, rng);
                std::vector<float> hx((size_t)ntok * E);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (size_t idx = 0; idx < hx.size(); ++idx) {
                    float v = nd(rng) * ((rng() & 63) == 0 ? 20.0f : 1.0f);
                    if (idx % 257 == 3) v = -0.0f;
                    else if (idx % 257 == 11) v = std::ldexp(1.0f, -140);
                    hx[idx] = v;
                }
                const int K = ntok * KU, tiles = MoeGroups::max_tiles(NE, K), stb = xm::Super::bound(NE, K, 4);
                d.put(ids, hid.data(), K);
                d.put(x, hx.data(), hx.size());
                moe_group(d.q, ids, K, NE, grp).wait_and_throw();
                xm::super_tiles(d.q, grp, NE, st).wait_and_throw();
                int nt = 0;
                d.get(&nt, grp.ntiles, 1);
                if (nt <= 0 || nt > tiles) throw std::runtime_error("bench_split_once: invalid device tile count");
                const size_t pn = (size_t)nt * 3 * MOE_TS * E, hn = (size_t)nt * 3 * MOE_TS * NFF;
                const std::string name = std::to_string(ntok) + "-" + dist_name(dist);

                // Distinct poisons (0xa5a5 vs 0x5a5a) ensure any shared missed write fails comparison!
                d.q.memset(P_raw, 0xa5, (pn + 2 * GUARD) * 2).wait_and_throw();
                xm::split_gather8(d.q, grp, tiles, x, E, KU, E, P).wait_and_throw();
                std::vector<uint16_t> p0(pn + 2 * GUARD);
                d.q.memcpy(p0.data(), P_raw, p0.size() * 2).wait_and_throw();
                d.q.memset(P_raw, 0x5a, (pn + 2 * GUARD) * 2).wait_and_throw();
                xm::split_gather8_once(d.q, grp, tiles, ntok, x, E, KU, E, P).wait_and_throw();
                std::vector<uint16_t> p1(pn + 2 * GUARD);
                d.q.memcpy(p1.data(), P_raw, p1.size() * 2).wait_and_throw();
                check_buf(p0, p1, pn, 0xa5a5, 0x5a5a, "P", name.c_str());
                // Explicit device pad-row zero check against tile_n
                std::vector<int32_t> htn(nt);
                d.q.memcpy(htn.data(), grp.tile_n, (size_t)nt * 4).wait_and_throw();
                const size_t per = (size_t)MOE_TS * E;
                for (int u = 0; u < nt; ++u)
                    for (int part = 0; part < 3; ++part)
                        for (int r = htn[u]; r < MOE_TS; ++r) {
                            const size_t base = GUARD + ((size_t)u * 3 + part) * per + (size_t)r * E;
                            for (int c = 0; c < E; ++c)
                                if (p1[base + c] != 0) throw std::runtime_error("bench_split_once: nonzero pad word");
                        }
                p0.clear(); p0.shrink_to_fit(); p1.clear(); p1.shrink_to_fit();

                auto product = [&](int arm) {
                    if (arm == 0) return xm::split_gather8(d.q, grp, tiles, x, E, KU, E, P);
                    return xm::split_gather8_once(d.q, grp, tiles, ntok, x, E, KU, E, P);
                };
                std::vector<uint16_t> h0(hn + 2 * GUARD), h1(hn + 2 * GUARD);
                for (int arm = 0; arm < 2; ++arm) {
                    d.q.memset(Hp_raw, arm ? 0x3c : 0xc3, (hn + 2 * GUARD) * 2).wait_and_throw();
                    product(arm);
                    xm::prod2<4, 4, 4, 0>(d.q, gu[0].p, gub, E, NFF, NFF / 16, grp, st, stb, P,
                                          xm::ActOp{gus[0], situ_beta, situ_lbeta}, Hp, nullptr, 0).wait_and_throw();
                    d.q.memcpy(arm ? h1.data() : h0.data(), Hp_raw, h0.size() * 2).wait_and_throw();
                }
                check_buf(h0, h1, hn, 0xc3c3, 0x3c3c, "XProd2 H", name.c_str());
                h0.clear(); h0.shrink_to_fit(); h1.clear(); h1.shrink_to_fit();
                std::printf("%s: P and XProd2 H same bits, %d tiles; pad zeros & leading/trailing guards intact\n", name.c_str(), nt);

                auto chain = [&](int arm, int i, int sub) {
                    const int l = i % NL;
                    std::array<sycl::event, 3> ev;
                    ev[0] = product(arm);
                    ev[1] = xm::prod2<4, 4, 4, 0>(d.q, gu[l].p, gub, E, NFF, NFF / 16, grp, st, stb, P,
                                                   xm::ActOp{gus[l], situ_beta, situ_lbeta}, Hp, nullptr, 0);
                    ev[2] = follower(fb[sub % fb.size()]);
                    return ev;
                };
                std::array<double, 2> tg{}, tp{}, ts{}, tf{}, tall{};
                std::array<int, 2> count{};
                constexpr int WARM = 2;
                int sub = 0;
                for (int rep = 0; rep < 2; ++rep)
                    for (int i = 0; i < WARM + iters; ++i)
                        for (int j = 0; j < 2; ++j) {
                            const int arm = (rep + i + j) & 1; // 01 and 10 orders, alternating on every launch
                            auto ev = chain(arm, i, sub++);
                            ev.back().wait_and_throw();
                            if (i < WARM) continue;
                            tg[arm] += event_us(ev[0]);
                            tp[arm] += event_us(ev[1]);
                            ts[arm] += span_us(ev[0], ev[1]);
                            tf[arm] += event_us(ev[2]);
                            tall[arm] += span_us(ev[0], ev[2]);
                            ++count[arm];
                        }
                const double old_us = ts[0] / count[0], new_us = ts[1] / count[1], gain = old_us - new_us;
                const double full_gain = (tall[0] - tall[1]) / count[0];
                std::printf("  arm0 split %.2f us + XProd2 %.2f us = span %.2f us; follower %.2f us; full %.2f us\n",
                            tg[0] / count[0], tp[0] / count[0], old_us, tf[0] / count[0], tall[0] / count[0]);
                std::printf("  arm1 split %.2f us + XProd2 %.2f us = span %.2f us; follower %.2f us; full %.2f us\n",
                            tg[1] / count[1], tp[1] / count[1], new_us, tf[1] / count[1], tall[1] / count[1]);
                std::printf("  alternating gain %.2f us (full-chain %.2f us)%s\n", gain, full_gain,
                            ntok == 3127 ? (gain >= 100.0 && full_gain >= 100.0 ? "  TIER1 PASS >=0.10 ms" : "  TIER1 KILL <0.10 ms") : "");
                if (ntok == 3127 && gain >= 100.0 && full_gain >= 100.0) ++real_shape_gains;
            }
        std::printf("bench_split_once summary: %d/4 3127-tok cases beat >=0.10 ms full-chain gate\n", real_shape_gains);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_split_once: %s\n", e.what());
        return 1;
    }
}
