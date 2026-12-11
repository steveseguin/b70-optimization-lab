// bench_xsmall3_slm: Round 12a Tier-1 for the engine's 2-8-token NVFP4 expert kernels (engine.hpp moe_gate_up /
// moe_fold / moe_down of the DSpark checks): xm::small3<8, 0, 4, 1, 0, 2> (gate|up), xm::small_fold_act_c,
// xm::small3<8, 1, 4, 1, 0, 2> (down), here followed by xm::small_fold_out_c (the down segments added in order, as
// ffn_tail does). Only production templates run, so this source built from the unpatched tree (BASE) and from the
// patched tree (CAND) times and checks exactly the two kernels; the A B B A is the two binaries run in turn.
//  R. the two production kernels' argument count, private and spill memory as the runtime reports them (the local
//     memory bytes, local-memory sends and barriers come from the isa_xsmall3 dump).
//  A. exactness on the model's NVFP4 weights of layers 0..BENCH_NL-1, step sizes T = 2..8, five routings: overlap
//     (all T tokens the same 8 experts: 8 tiles of T rows), disjoint (8T experts: 8T tiles of 1 row), shared4 (4
//     shared + 4 own experts per token: tiles of T and of 1 row in one launch), slide (token t: experts t..t+7, tile
//     rows 1..T in one launch), random (8 distinct per token). The chain against the same chain with DV 0 (the B tiles
//     decoded into local memory and loaded from there: another route to the same B tiles), every word of the gate|up
//     sums S (tiles and rows never written keep a poison pattern in both), H in parts (guard rows included), the down
//     sums S2 (72 steps: segments of 16, 16, 16, 16 and the short last one of 8) and y. Exit 1 on a differing bit.
//     "digest" lines: a 64-bit hash of each production buffer per (T, routing, layer), so BASE's log can be diffed
//     against CAND's and the -DINK_NO_FMA builds' (nothing in this chain goes through mac(): all four must agree).
//     BENCH_DUMP=<dir>: also the raw production buffers of layer 0 of every case, for cmp.
//  B. speed, per T (BENCH_TS, default 2-8) and routing (random, slide): one application = for every layer in turn
//     split, gate|up, fold, down, fold_out, then a 16 MB plain read (the follower, one of four buffers in turn), the
//     weights from memory (~11 GB over 20 layers); BENCH_ROUNDS rounds of BENCH_ITERS applications, us per layer (min
//     and median over the rounds); with INK_PROF=1 also each kernel's event time per layer (one more application).
//   bench_xsmall3_slm <model.gguf> <card>   (BENCH_NL 20, BENCH_ITERS 20, BENCH_ROUNDS 5, BENCH_EXACT 1, BENCH_SPEED 1,
//   BENCH_DIGEST 1; BENCH_EXACT=0: B only, for the A B B A speed runs)
#include "../../src/xmx_moe.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <random>
#include <string>

using namespace ink;

namespace {
constexpr int NE = 128, KU = 8, E = 2304, NFF = 1152, TMAX = 8, KM = TMAX * KU;
constexpr int NSG = (E / 16 + xm::SEG - 1) / xm::SEG, NSD = (NFF / 16 + xm::SEG - 1) / xm::SEG; // 9 and 5 segments
enum Route { R_OVERLAP, R_DISJOINT, R_SHARED4, R_SLIDE, R_RANDOM, R_N };
const char *const rname[R_N] = {"overlap", "disjoint", "shared4", "slide", "random"};

int envi(const char *n, int def) {
    const char *v = std::getenv(n);
    return v && *v ? std::atoi(v) : def;
}
// T tokens x KU experts, each token's experts distinct (as the router's top 8); index j -> expert (17 j + 3) mod NE,
// distinct for distinct j < NE (17 is odd)
std::vector<int32_t> make_route(int kind, int T, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)T * KU);
    for (int t = 0; t < T; ++t) {
        if (kind == R_RANDOM) {
            std::vector<int> pool(NE);
            for (int e = 0; e < NE; ++e) pool[e] = e;
            std::shuffle(pool.begin(), pool.end(), rng);
            for (int k = 0; k < KU; ++k) ids[(size_t)t * KU + k] = pool[k];
            continue;
        }
        for (int k = 0; k < KU; ++k) {
            const int j = kind == R_OVERLAP ? k : kind == R_DISJOINT ? t * KU + k : kind == R_SHARED4 ? (k < 4 ? k : 4 + t * 4 + (k - 4)) : t + k;
            ids[(size_t)t * KU + k] = (int32_t)((17 * j + 3) % NE);
        }
    }
    return ids;
}
// moe_group's tiles on the host: experts ascending, up to MOE_TS slots per tile; the rows of each tile
std::vector<int> host_tile_rows(const std::vector<int32_t> &ids) {
    std::vector<int> cnt(NE, 0), rows;
    for (int32_t e : ids) ++cnt.at((size_t)e);
    for (int e = 0; e < NE; ++e)
        for (int c = cnt[e]; c > 0; c -= MOE_TS) rows.push_back(std::min(c, MOE_TS));
    return rows;
}
int mclass(int cnt) { return cnt <= 1 ? 1 : cnt <= 2 ? 2 : cnt <= 4 ? 4 : 8; } // XSmall3's body<M> for a tile of cnt rows
// a 64-bit hash of the bytes (word-wise multiply / xor-shift mixing, then the tail bytes and the length)
uint64_t digest(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    uint64_t h = 0x9E3779B97F4A7C15ull;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h ^= w;
        h *= 0xFF51AFD7ED558CCDull;
        h ^= h >> 33;
    }
    for (; i < n; ++i) { h ^= b[i]; h *= 0xC4CEB9FE1A85EC53ull; h ^= h >> 29; }
    h ^= (uint64_t)n;
    h *= 0xFF51AFD7ED558CCDull;
    return h ^ (h >> 33);
}
// cnt += the words of a and b that differ (float overload uses bit_cast to avoid strict-aliasing UB)
template <class W> sycl::event diff_count(sycl::queue &q, const W *a, const W *b, size_t n, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        if (a[i] != b[i])
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*cnt).fetch_add(1);
    });
}
inline sycl::event diff_count_f(sycl::queue &q, const float *a, const float *b, size_t n, int32_t *cnt) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        if (sycl::bit_cast<uint32_t>(a[i]) != sycl::bit_cast<uint32_t>(b[i]))
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(*cnt).fetch_add(1);
    });
}
template <class KN> void kinfo(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        std::printf("R. %-24s", label);
        try {
            std::printf(" arguments %u", k.get_info<sycl::info::kernel::num_args>());
        } catch (const std::exception &) { std::printf(" arguments n/a"); }
        try {
            std::printf("  private %zu B", k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev));
        } catch (const std::exception &) { std::printf("  private n/a"); }
        try {
            if (d.dev.has(sycl::aspect::ext_intel_spill_memory_size))
                std::printf("  spill %zu B", k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev));
            else std::printf("  spill n/a");
        } catch (const std::exception &) { std::printf("  spill n/a"); }
        std::printf("\n");
    } catch (const std::exception &e) { std::printf("R. %s: kernel query failed (%s)\n", label, e.what()); }
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: bench_xsmall3_slm <model.gguf> <card>\n"); return 2; }
    try {
        GGUF gf(argv[1]);
        Device d(std::atoi(argv[2]));
        Weights w;
        w.upload(d, gf, false);
        auto views = planarize(d, gf, w, false);
        const int NL = envi("BENCH_NL", 20), ITERS = envi("BENCH_ITERS", 20), ROUNDS = envi("BENCH_ROUNDS", 5);
        const bool exact = envi("BENCH_EXACT", 1) != 0, speed = envi("BENCH_SPEED", 1) != 0, dig = envi("BENCH_DIGEST", 1) != 0;
        const char *dump = std::getenv("BENCH_DUMP");
        if (NL < 1 || NL > 20 || ITERS < 1 || ROUNDS < 1) throw std::runtime_error("BENCH_NL 1-20, BENCH_ITERS and BENCH_ROUNDS >= 1");
        if (!exact && !speed) throw std::runtime_error("BENCH_EXACT=0 and BENCH_SPEED=0: nothing to run");
        std::vector<int> ts;
        if (const char *s = std::getenv("BENCH_TS")) {
            while (*s) {
                char *e = nullptr;
                const long v = std::strtol(s, &e, 10);
                if (e == s || v < 2 || v > TMAX) throw std::runtime_error("BENCH_TS: comma/space-separated step sizes 2-8");
                ts.push_back((int)v);
                s = e;
                while (*s == ',' || *s == ' ') ++s;
            }
        }
        if (ts.empty()) ts = {2, 3, 4, 5, 6, 7, 8};
        std::vector<WView> gu(NL), dn(NL);
        for (int l = 0; l < NL; ++l) {
            gu[l] = views.at("blk." + std::to_string(l) + ".ffn_gate_up_exps.weight");
            dn[l] = views.at("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            if (gu[l].kind != K_NVFP4P || dn[l].kind != K_NVFP4P ||
                gu[l].t->ne[0] != E || gu[l].t->ne[1] != 2 * NFF || gu[l].t->ne[2] != NE ||
                dn[l].t->ne[0] != NFF || dn[l].t->ne[1] != E || dn[l].t->ne[2] != NE)
                throw std::runtime_error("layer " + std::to_string(l) + " is not expected NVFP4 (2304,2304,128)/(1152,2304,128)");
        }
        const size_t gub = gu[0].rb * (size_t)gu[0].t->ne[1], dnb = dn[0].rb * (size_t)dn[0].t->ne[1];
        { // the tile layout, in place (as the engine)
            uint8_t *tmp = d.alloc<uint8_t>(std::max(gub, dnb));
            for (int l = 0; l < NL; ++l) {
                xm::repack_tiles(d.q, const_cast<uint8_t *>(gu[l].p), gu[l].rb, 2 * NFF, E, NE, tmp);
                xm::repack_tiles(d.q, const_cast<uint8_t *>(dn[l].p), dn[l].rb, E, NFF, NE, tmp);
            }
            d.release(tmp);
        }
        kinfo<xm::XSmall3<8, 0, 4, 1, 0, 2, false>>(d, "small3<8,0,4,1,0,2>");
        kinfo<xm::XSmall3<8, 1, 4, 1, 0, 2, false>>(d, "small3<8,1,4,1,0,2>");

        // inputs (fp32, a few large values) and per-expert scales (the act path with sc on, as the engine's SituOp)
        std::mt19937 rng(12);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> hx((size_t)TMAX * E), hes(NE);
        for (auto &v : hx) v = nd(rng) * (rng() % 64 == 0 ? 20.0f : 1.0f);
        for (int e = 0; e < NE; ++e) hes[e] = 0.75f + 0.0625f * (float)(e % 9);
        float *dx = d.alloc<float>(hx.size()), *des = d.alloc<float>(NE);
        d.put(dx, hx.data(), hx.size());
        d.put(des, hes.data(), (size_t)NE);
        const xm::ActOp op{des, 8.0f, 4.0f};
        int32_t *dids = d.alloc<int32_t>(KM), *cnt = d.alloc<int32_t>(1);
        MoeGroups grp;
        grp.alloc(d, NE, KM);
        // per arm: P (input parts, 16 zero rows past the last slot), S (gate|up segment sums), Hp (H in parts), S2 (down
        // segment sums), Y; tiles <= K (engine: tl = K)
        const size_t ppg = (size_t)(KM + 16) * E, hpp = (size_t)(KM + 16) * NFF;
        const size_t nS = (size_t)KM * NSG * 8 * 2 * NFF, nS2 = (size_t)KM * NSD * 8 * E, nY = (size_t)KM * E;
        struct Bufs { uint16_t *P, *Hp; float *S, *S2, *Y; };
        auto mk = [&]() { return Bufs{d.alloc<uint16_t>(3 * ppg), d.alloc<uint16_t>(3 * hpp), d.alloc<float>(nS), d.alloc<float>(nS2), d.alloc<float>(nY)}; };
        Bufs B2 = mk(), B0 = mk();
        auto poison = [&](const Bufs &b) {
            d.q.memset(b.P, 0, 3 * ppg * 2);
            d.q.memset(b.Hp, 0xA5, 3 * hpp * 2);
            d.q.memset(b.S, 0xA5, nS * 4);
            d.q.memset(b.S2, 0xA5, nS2 * 4);
            d.q.memset(b.Y, 0xA5, nY * 4);
        };
        // the engine's 2-8-token chain (engine.hpp, NVFP4 layers, ntok <= SB_MAX, ntok > 1); DV 2 production, DV 0 reference
        // reuse_s=true matches production (down writes into b.S after small_fold_act_c); exactness keeps S and S2 separate
        auto chain = [&]<int DV>(int l, int K, const Bufs &b, std::vector<sycl::event> *ev, bool reuse_s = false) {
            float *s_dn = reuse_s ? b.S : b.S2;
            sycl::event e[5];
            e[0] = xm::split_gather_c(d.q, grp, K, dx, E, KU, E, b.P, ppg);
            e[1] = xm::small3<8, 0, 4, 1, 0, DV>(d.q, gu[l].p, gub, E, NFF, 2 * NFF, NFF / 16, grp, K, b.P, ppg, false, b.S);
            e[2] = xm::small_fold_act_c(d.q, grp, K, NSG, 8, b.S, NFF, op, b.Hp, hpp);
            e[3] = xm::small3<8, 1, 4, 1, 0, DV>(d.q, dn[l].p, dnb, NFF, NFF, E, E / 32, grp, K, b.Hp, hpp, false, s_dn);
            e[4] = xm::small_fold_out_c(d.q, grp, K, NSD, 8, s_dn, E, b.Y, E);
            if (ev) ev->insert(ev->end(), e, e + 5);
        };
        auto set_route = [&](const std::vector<int32_t> &ids) {
            const int K = (int)ids.size();
            d.put(dids, ids.data(), (size_t)K);
            moe_group(d.q, dids, K, NE, grp).wait_and_throw();
            int nt = 0;
            d.get(&nt, grp.ntiles, 1);
            const std::vector<int> rows = host_tile_rows(ids);
            if (nt != (int)rows.size()) throw std::runtime_error("moe_group tiles " + std::to_string(nt) + " != host " + std::to_string(rows.size()));
            std::vector<int32_t> htn(nt);
            d.get(htn.data(), grp.tile_n, (size_t)nt);
            for (int u = 0; u < nt; ++u)
                if (htn[u] != rows[u]) throw std::runtime_error("moe_group tile_n mismatch");
            int hist[9] = {0};
            for (int r : htn) ++hist[mclass(r)];
            return std::array<int, 5>{nt, hist[1], hist[2], hist[4], hist[8]};
        };

        // ---- A. exactness ----
        if (exact) {
            std::printf("A. production chain (DV 2) against DV 0, layers 0-%d, every word; down: %d steps, segments of 16 and a last of %d\n",
                        NL - 1, NFF / 16, (NFF / 16) % xm::SEG ? (NFF / 16) % xm::SEG : xm::SEG);
            long total = 0;
            std::vector<uint8_t> hb(nS * 4);
            for (int T = 2; T <= TMAX; ++T)
                for (int r = 0; r < R_N; ++r) {
                    const std::vector<int32_t> ids = make_route(r, T, rng);
                    const int K = T * KU;
                    const auto th = set_route(ids);
                    const size_t cS = nS, cS2 = nS2, cY = nY;
                    long dS = 0, dH = 0, dS2 = 0, dY = 0;
                    for (int l = 0; l < NL; ++l) {
                        poison(B2);
                        poison(B0);
                        chain.template operator()<2>(l, K, B2, nullptr, false);
                        chain.template operator()<0>(l, K, B0, nullptr, false);
                        d.q.memset(cnt, 0, 4);
                        diff_count_f(d.q, B2.S, B0.S, cS, cnt).wait_and_throw();
                        int32_t h = 0;
                        d.get(&h, cnt, 1); dS += h;
                        d.q.memset(cnt, 0, 4);
                        diff_count(d.q, B2.Hp, B0.Hp, 3 * hpp, cnt).wait_and_throw();
                        d.get(&h, cnt, 1); dH += h;
                        d.q.memset(cnt, 0, 4);
                        diff_count_f(d.q, B2.S2, B0.S2, cS2, cnt).wait_and_throw();
                        d.get(&h, cnt, 1); dS2 += h;
                        d.q.memset(cnt, 0, 4);
                        diff_count_f(d.q, B2.Y, B0.Y, cY, cnt).wait_and_throw();
                        d.get(&h, cnt, 1); dY += h;
                        if (dig || (dump && l == 0)) {
                            const void *src[4] = {B2.S, B2.Hp, B2.S2, B2.Y};
                            const size_t by[4] = {cS * 4, 3 * hpp * 2, cS2 * 4, cY * 4};
                            static const char *const bn[4] = {"S", "Hp", "S2", "Y"};
                            uint64_t dg[4];
                            for (int k = 0; k < 4; ++k) {
                                d.get(hb.data(), static_cast<const uint8_t *>(src[k]), by[k]);
                                dg[k] = digest(hb.data(), by[k]);
                                if (dump && l == 0) {
                                    const std::string fn = std::string(dump) + "/T" + std::to_string(T) + "_" + rname[r] + "_" + bn[k] + ".bin";
                                    FILE *f = std::fopen(fn.c_str(), "wb");
                                    if (!f || std::fwrite(hb.data(), 1, by[k], f) != by[k]) throw std::runtime_error("BENCH_DUMP: cannot write " + fn);
                                    std::fclose(f);
                                }
                            }
                            if (dig)
                                std::printf("digest T=%d %-8s L=%02d S %016llx Hp %016llx S2 %016llx Y %016llx\n", T, rname[r], l, (unsigned long long)dg[0],
                                            (unsigned long long)dg[1], (unsigned long long)dg[2], (unsigned long long)dg[3]);
                        }
                    }
                    const long dd = dS + dH + dS2 + dY;
                    total += dd;
                    std::printf("A. T=%d %-8s tiles %2d (M1 %2d, M2 %d, M4 %d, M8 %d): words differing S %ld Hp %ld S2 %ld Y %ld -> %s\n", T, rname[r], th[0], th[1],
                                th[2], th[3], th[4], dS, dH, dS2, dY, dd ? "DIFF" : "same bits");
                }
            std::printf("A. %s: %ld differing words over %d step sizes x %d routings x %d layers\n", total ? "DIFF" : "EXACT", total, TMAX - 1, (int)R_N, NL);
            if (total) return 1;
        }
        if (!speed) return 0;

        // ---- B. speed ----
        const size_t FN = (size_t)4 << 20; // the follower: a 16 MB plain read (uint32 values)
        std::vector<uint32_t *> fb(4);
        for (auto &b : fb) { b = d.alloc<uint32_t>(FN); d.q.memset(b, 1, FN * 4).wait(); }
        uint32_t *fo = d.alloc<uint32_t>(FN / 256);
        auto follower = [&](int i) {
            const uint32_t *buf = fb[i & 3];
            return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(FN / 16), sycl::range<1>(256)), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
                uint32_t acc = 0;
                for (int k = 0; k < 16; ++k) acc += buf[base + k * 16 + sg.get_local_id()[0]];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<uint32_t>());
                if (sg.leader()) fo[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
            });
        };
        const bool prof = d.q.has_property<sycl::property::queue::enable_profiling>();
        auto app = [&](int K, int it, std::vector<sycl::event> *ev) {
            for (int l = 0; l < NL; ++l) {
                chain.template operator()<2>(l, K, B2, ev, true);
                const sycl::event f = follower(it * NL + l);
                if (ev) ev->push_back(f);
            }
        };
        std::printf("B. per layer: split + gate|up + fold + down + fold_out + 16 MB follower, layers 0-%d in turn, %d rounds x %d applications%s\n", NL - 1,
                    ROUNDS, ITERS, prof ? " (INK_PROF: + event times)" : "");
        for (int T : ts)
            for (int r : {(int)R_RANDOM, (int)R_SLIDE}) {
                std::mt19937 rs(1000 + 16 * T + r);
                const std::vector<int32_t> ids = make_route(r, T, rs);
                const int K = T * KU;
                const auto th = set_route(ids);
                poison(B2);
                for (int i = 0; i < 2; ++i) app(K, i, nullptr);
                d.q.wait_and_throw();
                std::vector<double> us;
                for (int rnd = 0; rnd < ROUNDS; ++rnd) {
                    const double t0 = now_s();
                    for (int i = 0; i < ITERS; ++i) app(K, i, nullptr);
                    d.q.wait_and_throw();
                    us.push_back((now_s() - t0) / ((double)ITERS * NL) * 1e6);
                }
                std::vector<double> so = us;
                std::sort(so.begin(), so.end());
                std::printf("B. T=%d %-7s tiles %2d (M1 %2d, M2 %d, M4 %d, M8 %d): us per layer min %.2f median %.2f  rounds", T, rname[r], th[0], th[1], th[2],
                            th[3], th[4], so.front(), so[so.size() / 2]);
                for (double u : us) std::printf(" %.2f", u);
                std::printf("\n");
                if (prof) {
                    namespace ep = sycl::info::event_profiling;
                    std::vector<sycl::event> ev;
                    app(K, 0, &ev);
                    d.q.wait_and_throw();
                    double kt[6] = {0, 0, 0, 0, 0, 0};
                    for (size_t i = 0; i < ev.size(); ++i)
                        kt[i % 6] += (ev[i].get_profiling_info<ep::command_end>() - ev[i].get_profiling_info<ep::command_start>()) * 1e-3;
                    std::printf("   events us per layer: split %.2f  gate|up %.2f  fold %.2f  down %.2f  fold_out %.2f  follower %.2f  (gate|up + fold + down %.2f)\n",
                                kt[0] / NL, kt[1] / NL, kt[2] / NL, kt[3] / NL, kt[4] / NL, kt[5] / NL, (kt[1] + kt[2] + kt[3]) / NL);
                }
            }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_xsmall3_slm: %s\n", e.what());
        return 1;
    }
}
