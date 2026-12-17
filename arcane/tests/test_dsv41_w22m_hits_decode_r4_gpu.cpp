// Wave-22M Track A: R=4 rows/SG upgrades and new buckets for the Wave-22H lean 32-bit I-quant decode/verify
// kernels (GGML_IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS, dsv41_lossless_hits_dec, <= 36 routed hits).
//
//   (host-only, -DB70_SHARED_HOST_ONLY)
//     Env flags (OPT, W22L, W22M), the unchanged Wave-22H (21 cells) and Wave-22L (14 cells) tables, the
//     Wave-22M table (superset of Wave-22H; R in {2,4}) and its W22M=0 restore.
//   --gpu
//     Card 4 (0000:a3:00.0): 0-ULP memcmp=0 parity (kTail=128 canary sentinels) of every W22H-format
//     gate_up/down bucket 1..4 against the shipped baseline and Wave-21M mr, through the env dispatch AND the
//     explicit opposite-W22M policy; IQ1_S Wave-22L spot check; negative overlap/alignment/slot contracts.
//   --gpu-abba --run=N
//     Two-process cold-DRAM ring (>= 256 MiB weights, >= 2 banks) A/B/B/A, M=6 36 hits:
//     new cells: A = Wave-21M mr shipped dispatch, B = Wave-22M cell;
//     upgraded cells: A = Wave-22H R=2 cell (W22M=0 policy), B = Wave-22M R=4 cell, plus M=4 24 hits.
//   --explore-abba --run=N   (only with -DW22M_EXPLORE)
//     R2-vs-mr, R4-vs-mr, R4-vs-R2 (M=6) and R4-vs-R2 (M=4) for every (wtype, pass, bucket); picks the table.
#include "deepseek41_lossless_hits_decode.hpp"
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "deepseek41_lossless_hits_mr.hpp"
#endif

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

namespace {

using namespace b70;
namespace dec = b70::dsv41_lossless_hits_dec;

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

bool env_on(const char* name) {
    const char* s = std::getenv(name);
    return !(s && std::strcmp(s, "0") == 0);
}

void test_host_policy() {
    const bool w22l = env_on("B70_DSV41_LOSSLESS_HITS_DEC_W22L");
    const bool w22m = env_on("B70_DSV41_LOSSLESS_HITS_DEC_W22M");
    require(dec::env_enabled() == env_on("B70_DSV41_LOSSLESS_HITS_DEC_OPT"), "OPT env flag");
    require(dec::w22l_env_enabled() == w22l, "W22L env flag");
    require(dec::w22m_env_enabled() == w22m, "W22M env flag");
    constexpr std::array<uint32_t, 8> all_types{GGML_IQ1_M, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS,
                                                GGML_IQ2_S, GGML_IQ3_XXS, GGML_Q2_K, GGML_Q3_K};
    int w22h = 0, w22l_cells = 0, w22m_cells = 0, r4 = 0, fresh = 0, upgraded = 0;
    for (uint32_t t : all_types) {
        const bool h_fmt = dec::supported_format(t);
        for (dec::Pass p : {dec::Pass::gate_up, dec::Pass::down}) {
            for (int b : {0, 5})
                require(!dec::w22m_cell_promoted(t, p, b) && dec::w22m_cell_rows_per_sg(t, p, b) == 0, "b off");
            for (int b = 1; b <= 4; ++b) {
                const bool h = dec::cell_promoted(t, p, b), m = dec::w22m_cell_promoted(t, p, b);
                const int rh = dec::cell_rows_per_sg(t, p, b), rm = dec::w22m_cell_rows_per_sg(t, p, b);
                w22h += h;
                w22l_cells += dec::w22l_cell_promoted(t, p, b);
                require(!m || h_fmt, "W22M cell outside the Wave-22H formats");
                require(!h || m, "W22M table is a superset of Wave-22H");
                require(m ? (rm == 2 || rm == 4) : rm == 0, "W22M rows per sg");
                if (m) { ++w22m_cells; r4 += (rm == 4); fresh += !h; upgraded += (h && rm != rh); }
                // W22M=0 is exactly the Wave-22H + Wave-22L policy; the 4-argument forms never see W22M.
                require(dec::any_cell_promoted(t, p, b, w22l, false) == dec::any_cell_promoted(t, p, b, w22l),
                        "W22M=0 restores Wave-22H/22L cells");
                require(dec::any_cell_promoted(t, p, b, w22l) ==
                        (h || (w22l && dec::w22l_cell_promoted(t, p, b))), "4-arg policy unchanged");
                if (dec::any_cell_promoted(t, p, b, true, false))
                    require(dec::any_cell_rows_per_sg(t, p, b, false) == dec::any_cell_rows_per_sg(t, p, b),
                            "W22M=0 restores Wave-22H/22L R");
                require(dec::any_cell_promoted(t, p, b, w22l, true) ==
                        (h_fmt ? m : (w22l && dec::w22l_cell_promoted(t, p, b))), "W22M=1 table");
                if (h_fmt && m) require(dec::any_cell_rows_per_sg(t, p, b, true) == rm, "W22M rows dispatch");
                if (!h_fmt && dec::w22l_cell_promoted(t, p, b))
                    require(dec::any_cell_rows_per_sg(t, p, b, true) == dec::w22l_cell_rows_per_sg(t, p, b),
                            "W22L rows untouched by W22M");
            }
        }
    }
    require(w22h == 21, "W22H promoted count unchanged");
    require(w22l_cells == 14, "W22L promoted count unchanged");
    std::printf("CPU W22M dec host checks=%zu failures=0 env_w22m=%d w22m_promoted=%d w22m_r4=%d w22m_new=%d "
                "w22m_upgraded=%d w22h_promoted=%d w22l_promoted=%d\n", checks, w22m ? 1 : 0, w22m_cells, r4, fresh,
                upgraded, w22h, w22l_cells);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

namespace mr = b70::dsv41_lossless_hits_mr;

constexpr int E = 5120, FF = 2304, K = 5120, EXPERTS = 64;
constexpr size_t kRingBytes = size_t(256) << 20;
constexpr size_t kTail = 128;
constexpr std::array<uint32_t, 4> kW22H{GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS};

inline constexpr double shipped_mr_speedup(uint32_t wtype, mr::Pass pass) noexcept {
    const bool gate_up = pass == mr::Pass::gate_up;
    switch (wtype) {  // deepseek41_graph.hpp lossless_hits_mr_speedup
        case GGML_IQ1_M:   return gate_up ? 1.7411 : 1.6529;
        case GGML_IQ1_S:   return gate_up ? 1.8871 : 1.6701;
        case GGML_IQ2_XS:  return gate_up ? 1.0701 : 1.2072;
        case GGML_IQ2_XXS: return gate_up ? 0.9557 : 1.0384;
        case GGML_IQ2_S:   return gate_up ? 0.9896 : 0.9983;
        case GGML_IQ3_XXS: return gate_up ? 1.0181 : 1.0480;
        default:           return 0.0;
    }
}

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

struct GenBlocks {
    uint8_t* w;
    uint32_t type, block, seed, n_blocks;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const uint32_t bi = uint32_t(it.get_global_linear_id());
        if (bi >= n_blocks) return;
        uint8_t* b = w + size_t(bi) * block;
        for (uint32_t off = 0; off < block; ++off)
            b[off] = uint8_t(mix32(seed ^ (bi * 0x9e3779b9u) ^ (off * 0x85ebca6bu)) >> 7);
        const uint32_t h = mix32(seed + bi * 0x27d4eb2fu);
        if (type == GGML_IQ1_M) {
            const uint16_t scale = uint16_t(0x2800u + (h & 0x7ffu));
            for (int s = 0; s < 4; ++s) {
                uint16_t v = uint16_t(b[48 + 2 * s] | (uint16_t(b[49 + 2 * s]) << 8));
                v = uint16_t((v & 0x0fffu) | (((scale >> (4 * s)) & 15u) << 12));
                b[48 + 2 * s] = uint8_t(v);
                b[49 + 2 * s] = uint8_t(v >> 8);
            }
        } else {
            const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800u : 0x1800u) + (h & 0x7ffu));
            b[0] = uint8_t(scale);
            b[1] = uint8_t(scale >> 8);
        }
    }
};

struct Bank {
    uint8_t* p = nullptr;
    size_t stride = 0;
};
struct Banks {
    Bank gate, up, down;
};

Bank make_bank(sycl::queue& q, uint32_t type, int rows, int cols, uint32_t seed) {
    const size_t block = dsv41_hits_detail::hits_block_bytes(type);
    const size_t stride = size_t(rows) * dsv41_hits_detail::hits_row_bytes(type, cols);
    auto* p = sycl::malloc_device<uint8_t>(EXPERTS * stride, q);
    require(p != nullptr, "bank allocation");
    const size_t n_blocks = EXPERTS * stride / block;
    q.parallel_for(sycl::nd_range<1>((n_blocks + 127) / 128 * 128, 128),
                   GenBlocks{p, type, uint32_t(block), seed, uint32_t(n_blocks)});
    return {p, stride};
}

Banks make_banks(sycl::queue& q, uint32_t type, uint32_t seed) {
    return {make_bank(q, type, FF, K, seed * 3 + 1), make_bank(q, type, FF, K, seed * 3 + 2),
            make_bank(q, type, E, FF, seed * 3 + 3)};
}

void free_banks(sycl::queue& q, Banks& b) {
    q.wait_and_throw();
    for (Bank* x : {&b.gate, &b.up, &b.down})
        if (x->p) sycl::free(x->p, q);
    b = {};
}

Dsv41HitPack36 decode_hits(int n, int M, int bucket, uint32_t seed) {
    require(n >= bucket && bucket >= 1 && bucket <= 4 && bucket <= M, "valid decode_hits params");
    for (uint32_t attempt = 0; attempt < 4096; ++attempt) {
        std::mt19937 rng(seed * 2654435761u + attempt);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        std::vector<int> sizes;
        if (bucket > 1) sizes.push_back(bucket);
        int rem = n - (bucket > 1 ? bucket : 0);
        while (rem > 0) {
            const double x = u(rng);
            int s = (bucket >= 3 && x < 0.07) ? 3 : ((bucket >= 2 && x < 0.22) ? 2 : 1);
            s = std::min({s, rem, M});
            sizes.push_back(s);
            rem -= s;
        }
        std::array<int, EXPERTS> perm{};
        for (int i = 0; i < EXPERTS; ++i) perm[size_t(i)] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int> cap(static_cast<size_t>(M), 6);
        std::vector<std::vector<int>> tok_experts(static_cast<size_t>(M));
        bool ok = int(sizes.size()) <= EXPERTS;
        std::vector<int> order(sizes.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sizes[size_t(a)] > sizes[size_t(b)]; });
        for (int gi : order) {
            std::vector<int> toks(static_cast<size_t>(M));
            for (int t = 0; t < M; ++t) toks[size_t(t)] = t;
            std::shuffle(toks.begin(), toks.end(), rng);
            std::stable_sort(toks.begin(), toks.end(), [&](int a, int b) { return cap[size_t(a)] > cap[size_t(b)]; });
            for (int c = 0; c < sizes[size_t(gi)]; ++c) {
                const int t = toks[size_t(c)];
                if (cap[size_t(t)] <= 0) { ok = false; break; }
                --cap[size_t(t)];
                tok_experts[size_t(t)].push_back(perm[size_t(gi)]);
            }
            if (!ok) break;
        }
        if (!ok) continue;
        Dsv41HitPack36 p{};
        int j = 0;
        for (int t = 0; t < M; ++t) {
            auto& ex = tok_experts[size_t(t)];
            std::shuffle(ex.begin(), ex.end(), rng);
            for (int e : ex) {
                p.token_idx[j] = uint16_t(t);
                p.local_expert[j] = uint16_t(e);
                p.weight[j] = 0.05f + 0.3f * float(u(rng));
                ++j;
            }
        }
        if (j != n) continue;
        const auto g = make_grouped_hit_pack(p, n, true);
        if (g.max_group_len == bucket) return p;
    }
    throw std::runtime_error("decode_hits exhausted attempts");
}

size_t memcmp_ok = 0;
// Compares n outputs plus the kTail canary floats (both sides pre-filled with the same sentinel).
void exact(sycl::queue& q, const char* label, const float* ref, const float* got, size_t n) {
    std::vector<float> a(n + kTail), b(n + kTail);
    q.memcpy(a.data(), ref, (n + kTail) * sizeof(float));
    q.memcpy(b.data(), got, (n + kTail) * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), (n + kTail) * sizeof(float)) != 0) {
        for (size_t i = 0; i < n + kTail; ++i) {
            if (std::memcmp(&a[i], &b[i], 4)) {
                std::fprintf(stderr, "%s idx=%zu%s ref=%08x got=%08x\n", label, i, i >= n ? " (tail)" : "",
                             std::bit_cast<uint32_t>(a[i]), std::bit_cast<uint32_t>(b[i]));
                break;
            }
        }
        throw std::runtime_error("0-ULP memcmp failed");
    }
    for (size_t i = n; i < n + kTail; ++i) {
        uint32_t v;
        std::memcpy(&v, &b[i], 4);
        if (v != 0xa5a5a5a5u) throw std::runtime_error("kTail canary overwritten");
    }
    ++checks;
    ++memcmp_ok;
}

template<class Fn>
double timed_us(sycl::queue& q, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

// Shipped Wave-22G/21M dispatch below the decode layer: mr when eligible, else the baseline kernel.
void launch_shipped(sycl::queue& q, dec::Pass pass, uint32_t wtype, const Banks& b, const Dsv41HitPack36& pack,
                    int n_hits, int M, const float* x, float* act_buf, float* out_buf,
                    bool group_hits, bool uniform_cnt, const uint16_t* out_slots, int out_rows) {
    const auto mr_pass = (pass == dec::Pass::gate_up) ? mr::Pass::gate_up : mr::Pass::down;
    const bool use_mr = mr::eligible(wtype, mr_pass, shipped_mr_speedup(wtype, mr_pass));
    if (pass == dec::Pass::gate_up) {
        if (use_mr && mr::try_launch_dsv41_routed_hits_gate_up_clamp(
                q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, x, act_buf, pack, n_hits, M, EXPERTS, FF, K,
                30.0f, group_hits, uniform_cnt))
            return;
        launch_dsv41_routed_hits_gate_up_clamp(q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
            x, act_buf, pack, n_hits, M, EXPERTS, FF, K, 30.0f, group_hits, uniform_cnt);
    } else {
        if (use_mr && mr::try_launch_dsv41_routed_hits_down_scale(
                q, wtype, b.down.p, b.down.stride, act_buf, out_buf, pack, n_hits, EXPERTS, E, FF,
                group_hits, uniform_cnt, out_slots, out_rows))
            return;
        launch_dsv41_routed_hits_down_scale(q, wtype, b.down.p, b.down.stride, act_buf, out_buf,
            pack, n_hits, EXPERTS, E, FF, group_hits, uniform_cnt, out_slots, out_rows);
    }
}

struct Bufs {
    float *x, *act, *ra, *ga, *ro, *go;
};

Bufs make_bufs(sycl::queue& q, uint32_t seed) {
    Bufs u{sycl::malloc_device<float>(size_t(36) * K + kTail, q), sycl::malloc_device<float>(size_t(36) * FF + kTail, q),
           sycl::malloc_device<float>(size_t(36) * FF + kTail, q), sycl::malloc_device<float>(size_t(36) * FF + kTail, q),
           sycl::malloc_device<float>(size_t(40) * E + kTail, q), sycl::malloc_device<float>(size_t(40) * E + kTail, q)};
    require(u.x && u.act && u.ra && u.ga && u.ro && u.go, "device buffer alloc");
    std::vector<float> hx(size_t(36) * K);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& v : hx) v = dist(rng);
    q.memcpy(u.x, hx.data(), hx.size() * sizeof(float));
    std::vector<float> ha(size_t(36) * FF);
    for (float& v : ha) v = dist(rng) * 0.5f;
    q.memcpy(u.act, ha.data(), ha.size() * sizeof(float)).wait_and_throw();
    return u;
}

void free_bufs(sycl::queue& q, Bufs& u) {
    q.wait_and_throw();
    for (float* p : {u.x, u.act, u.ra, u.ga, u.ro, u.go}) sycl::free(p, q);
    u = {};
}

sycl::device card4(const char* mode, int run_id) {
    const sycl::device device{sycl::gpu_selector_v};
    const auto pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    require(pci == "0000:a3:00.0", "Card 4 required");
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    std::printf("DEVICE pci=%s affinity=%s mode=%s run=%d w22l=%d w22m=%d\n", pci.c_str(), mask ? mask : "unset",
                mode, run_id, dec::w22l_env_enabled() ? 1 : 0, dec::w22m_env_enabled() ? 1 : 0);
    return device;
}

// Shared cold-DRAM A/B/B/A harness: arm A = shipped mr dispatch, arm B = `cand`.
template<class Base, class Cand>
double abba_cell(sycl::queue& q, Bufs& u, const std::vector<Banks>& ring, size_t ring_mib, uint32_t wtype,
                 dec::Pass pass, int b, int run_id, const char* tag, int M, Base&& base, Cand&& cand) {
    constexpr int V = 8, reps = 2;
    const int n = 6 * M;
    const int slots = int(ring.size());
    const size_t nout = size_t(n) * (pass == dec::Pass::gate_up ? FF : E);
    float* ref = (pass == dec::Pass::gate_up) ? u.ra : u.ro;
    float* got = (pass == dec::Pass::gate_up) ? u.ga : u.go;
    std::vector<Dsv41HitPack36> packs;
    for (int v = 0; v < V; ++v)
        packs.push_back(decode_hits(n, M, b, uint32_t(0x6300u + run_id * 7919 + b * 17 + v * 1009 + wtype + M)));
    auto arm = [&](bool cand_arm, const Banks& bk, const Dsv41HitPack36& p) {
        float* dst = cand_arm ? got : ref;
        float* act_dst = (pass == dec::Pass::gate_up) ? dst : u.act;
        float* out_dst = (pass == dec::Pass::gate_up) ? u.go : dst;
        if (!cand_arm) base(bk, p, act_dst, out_dst);
        else cand(bk, p, act_dst, out_dst);
    };
    for (int v = 0; v < V; ++v) {
        q.memset(ref, 0xa5, (nout + kTail) * sizeof(float));
        q.memset(got, 0xa5, (nout + kTail) * sizeof(float));
        arm(false, ring[size_t(v % slots)], packs[size_t(v)]);
        arm(true, ring[size_t(v % slots)], packs[size_t(v)]);
        exact(q, "abba_pre", ref, got, nout);
    }
    auto sweep = [&](bool c) {
        for (int r = 0; r < reps; ++r)
            for (int s = 0; s < slots; ++s)
                for (int v = 0; v < V; ++v) arm(c, ring[size_t(s)], packs[size_t(v)]);
    };
    sweep(false);
    sweep(true);
    const double a1 = timed_us(q, [&] { sweep(false); });
    const double b1 = timed_us(q, [&] { sweep(true); });
    const double b2 = timed_us(q, [&] { sweep(true); });
    const double a2 = timed_us(q, [&] { sweep(false); });
    exact(q, "abba_post", ref, got, nout);
    const double per = double(reps * slots * V);
    const double a_us = (a1 + a2) / (2.0 * per), b_us = (b1 + b2) / (2.0 * per);
    std::printf("SPEEDUP run=%d %s wtype=%s pass=%s M=%d hits=%d bucket=%d slots=%d ring_MiB=%zu "
                "A_us=%.2f B_us=%.2f SPEEDUP=%.4fx mismatches=0\n",
                run_id, tag, ggml_type_name(wtype), pass == dec::Pass::gate_up ? "gate_up" : "down", M, n, b, slots,
                ring_mib, a_us, b_us, a_us / b_us);
    std::fflush(stdout);
    return a_us / b_us;
}

template<class Body>
void with_ring(sycl::queue& q, uint32_t wtype, int run_id, Body&& body) {
    const size_t gate_bytes = 2 * size_t(EXPERTS) * FF * dsv41_hits_detail::hits_row_bytes(wtype, K);
    const size_t down_bytes = size_t(EXPERTS) * E * dsv41_hits_detail::hits_row_bytes(wtype, FF);
    const size_t unit = std::min(gate_bytes, down_bytes);
    const int slots = int(std::max<size_t>(2, (kRingBytes + unit - 1) / unit));
    const size_t ring_mib = (size_t(slots) * (gate_bytes + down_bytes)) >> 20;
    std::vector<Banks> ring;
    for (int s = 0; s < slots; ++s) ring.push_back(make_banks(q, wtype, 0x9300u + wtype * 97u + uint32_t(s) + run_id));
    q.wait_and_throw();
    body(ring, ring_mib);
    for (Banks& b : ring) free_banks(q, b);
}


// Explicit policy launch (w22l=1, w22m given), bypassing the env read.
bool launch_policy(sycl::queue& q, dec::Pass pass, uint32_t wtype, const Banks& b, const Dsv41HitPack36& pack,
                   int n_hits, int M, const float* x, float* act_buf, float* out_buf, bool group_hits,
                   bool uniform_cnt, const uint16_t* out_slots, int out_rows, bool w22m) {
    if (pass == dec::Pass::gate_up)
        return dec::try_launch_gate_up_clamp_policy(q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, x,
                                                    act_buf, pack, n_hits, M, EXPERTS, FF, K, 30.0f, group_hits,
                                                    uniform_cnt, true, w22m);
    return dec::try_launch_down_scale_policy(q, wtype, b.down.p, b.down.stride, act_buf, out_buf, pack, n_hits,
                                             EXPERTS, E, FF, group_hits, uniform_cnt, out_slots, out_rows, true, w22m);
}

void run_parity() {
    sycl::queue q(card4("gpu", 0), sycl::property::queue::in_order{});
    Bufs u = make_bufs(q, 0x22c1u);
    const bool w22l = dec::w22l_env_enabled(), w22m = dec::w22m_env_enabled();
    struct Case { int M, n, b; };
    constexpr std::array<Case, 12> cases{{
        {1, 1, 1}, {2, 6, 2}, {4, 17, 1}, {4, 18, 3}, {4, 24, 4}, {4, 24, 2},
        {6, 35, 1}, {6, 36, 1}, {6, 36, 2}, {6, 36, 3}, {6, 36, 4}, {6, 30, 3}
    }};
    int lean_gu = 0, lean_dn = 0, fb_gu = 0, fb_dn = 0, cross = 0;
    for (uint32_t wtype : {GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ1_S}) {
        Banks b = make_banks(q, wtype, 0x22d0u + wtype * 17u);
        q.wait_and_throw();
        for (const Case& c : cases) {
            if (wtype == GGML_IQ1_S && c.M != 6) continue;  // Wave-22L spot check only
            const Dsv41HitPack36 pack = decode_hits(c.n, c.M, c.b, 0x7300u + wtype * 31u + c.n * 13u + c.b + c.M);
            for (int cfg = 0; cfg < 3; ++cfg) {
                const bool group_hits = (cfg != 1);
                const bool uniform_cnt = (cfg != 2);
                const auto gpack = make_grouped_hit_pack(pack, c.n, group_hits);
                const int bk = gpack.max_group_len;
                const size_t na = size_t(c.n) * FF;
                // gate_up: baseline, mr, env dispatch and opposite-W22M policy agree bit-for-bit (+ tail canaries).
                for (float* p : {u.ra, u.ga}) q.memset(p, 0xa5, (na + kTail) * sizeof(float));
                launch_dsv41_routed_hits_gate_up_clamp(
                    q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, u.x, u.ra, pack, c.n, c.M, EXPERTS, FF, K,
                    30.0f, group_hits, uniform_cnt);
                if (mr::supported_format(wtype) &&
                    mr::try_launch_dsv41_routed_hits_gate_up_clamp(
                        q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, u.x, u.ga, pack, c.n, c.M, EXPERTS,
                        FF, K, 30.0f, group_hits, uniform_cnt)) {
                    exact(q, "mr_gate_up", u.ra, u.ga, na);
                    q.memset(u.ga, 0xa5, (na + kTail) * sizeof(float));
                }
                const bool got_gu = dec::try_launch_gate_up_clamp(
                    q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, u.x, u.ga, pack, c.n, c.M, EXPERTS, FF, K,
                    30.0f, group_hits, uniform_cnt);
                require(got_gu == dec::any_cell_promoted(wtype, dec::Pass::gate_up, bk, w22l, w22m),
                        "gate_up promotion match");
                if (!got_gu) {
                    launch_shipped(q, dec::Pass::gate_up, wtype, b, pack, c.n, c.M, u.x, u.ga, u.go, group_hits,
                                   uniform_cnt, nullptr, 0);
                    ++fb_gu;
                } else {
                    ++lean_gu;
                }
                exact(q, got_gu ? "lean_gate_up" : "fallback_gate_up", u.ra, u.ga, na);
                q.memset(u.ga, 0xa5, (na + kTail) * sizeof(float));
                if (launch_policy(q, dec::Pass::gate_up, wtype, b, pack, c.n, c.M, u.x, u.ga, u.go, group_hits,
                                  uniform_cnt, nullptr, 0, !w22m)) {
                    exact(q, "cross_gate_up", u.ra, u.ga, na);
                    ++cross;
                }

                std::array<uint16_t, 36> slots{};
                const bool use_slots = (cfg == 0);
                const int out_rows = use_slots ? 40 : c.n;
                if (use_slots)
                    for (int j = 0; j < c.n; ++j) slots[size_t(j)] = uint16_t(39 - j);
                const uint16_t* slot_ptr = use_slots ? slots.data() : nullptr;
                const size_t no = size_t(out_rows) * E;
                for (float* p : {u.ro, u.go}) q.memset(p, 0xa5, (no + kTail) * sizeof(float));
                launch_dsv41_routed_hits_down_scale(q, wtype, b.down.p, b.down.stride, u.act, u.ro, pack, c.n,
                                                    EXPERTS, E, FF, group_hits, uniform_cnt, slot_ptr, out_rows);
                if (mr::supported_format(wtype) &&
                    mr::try_launch_dsv41_routed_hits_down_scale(q, wtype, b.down.p, b.down.stride, u.act, u.go, pack,
                                                                c.n, EXPERTS, E, FF, group_hits, uniform_cnt,
                                                                slot_ptr, out_rows)) {
                    exact(q, "mr_down", u.ro, u.go, no);
                    q.memset(u.go, 0xa5, (no + kTail) * sizeof(float));
                }
                const bool got_dn = dec::try_launch_down_scale(q, wtype, b.down.p, b.down.stride, u.act, u.go, pack,
                                                               c.n, EXPERTS, E, FF, group_hits, uniform_cnt,
                                                               slot_ptr, out_rows);
                require(got_dn == dec::any_cell_promoted(wtype, dec::Pass::down, bk, w22l, w22m),
                        "down promotion match");
                if (!got_dn) {
                    launch_shipped(q, dec::Pass::down, wtype, b, pack, c.n, c.M, u.x, u.act, u.go, group_hits,
                                   uniform_cnt, slot_ptr, out_rows);
                    ++fb_dn;
                } else {
                    ++lean_dn;
                }
                exact(q, got_dn ? "lean_down" : "fallback_down", u.ro, u.go, no);
                q.memset(u.go, 0xa5, (no + kTail) * sizeof(float));
                if (launch_policy(q, dec::Pass::down, wtype, b, pack, c.n, c.M, u.x, u.act, u.go, group_hits,
                                  uniform_cnt, slot_ptr, out_rows, !w22m)) {
                    exact(q, "cross_down", u.ro, u.go, no);
                    ++cross;
                }
            }
            if (c.M == 6 && c.n == 36)
                std::printf("PARITY wtype=%s M=%d hits=%d b=%d memcmp=0\n", ggml_type_name(wtype), c.M, c.n, c.b);
        }
        if (dec::supported_format(wtype)) {
            // Negative contracts: the Wave-22H formats validate before any cell check, under W22M=1 and W22M=0.
            const Dsv41HitPack36 p1 = decode_hits(6, 2, 2, 0x99u);
            auto expect_reject = [&](const char* what, auto&& fn) {
                bool threw = false;
                try { (void)fn(); } catch (const std::invalid_argument&) { threw = true; }
                require(threw, what);
            };
            expect_reject("act_out overlapping X", [&] {
                return dec::try_launch_gate_up_clamp(q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
                                                     u.x, u.x + 7, p1, 6, 2, EXPERTS, FF, K, 30.0f);
            });
            expect_reject("misaligned act_out", [&] {
                return dec::try_launch_gate_up_clamp(q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, u.x,
                    reinterpret_cast<float*>(reinterpret_cast<char*>(u.ga) + 2), p1, 6, 2, EXPERTS, FF, K, 30.0f);
            });
            expect_reject("down out overlapping act_in", [&] {
                return dec::try_launch_down_scale(q, wtype, b.down.p, b.down.stride, u.act, u.act + 5, p1, 6,
                                                  EXPERTS, E, FF);
            });
            expect_reject("misaligned down out", [&] {
                return dec::try_launch_down_scale(q, wtype, b.down.p, b.down.stride, u.act,
                    reinterpret_cast<float*>(reinterpret_cast<char*>(u.go) + 1), p1, 6, EXPERTS, E, FF);
            });
            {   // check_bank runs after the cell check: a declined cell must not launch, a promoted one throws.
                const int bk1 = make_grouped_hit_pack(p1, 6, dsv41_group_expert_hits_enabled()).max_group_len;
                const bool on = dec::any_cell_promoted(wtype, dec::Pass::down, bk1, w22l, w22m);
                bool threw = false, launched = false;
                try {
                    launched = dec::try_launch_down_scale(q, wtype, b.down.p, b.down.stride / 2, u.act, u.go, p1, 6,
                                                          EXPERTS, E, FF);
                } catch (const std::invalid_argument&) { threw = true; }
                require(on ? threw : (!threw && !launched), "short expert stride");
            }
            const std::array<uint16_t, 6> dup{0, 1, 2, 3, 4, 4};
            expect_reject("duplicate out_slots", [&] {
                return dec::try_launch_down_scale(q, wtype, b.down.p, b.down.stride, u.act, u.go, p1, 6, EXPERTS,
                                                  E, FF, true, true, dup.data(), 10);
            });
            expect_reject("clamp <= 0", [&] {
                return dec::try_launch_gate_up_clamp(q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
                                                     u.x, u.ga, p1, 6, 2, EXPERTS, FF, K, 0.0f);
            });
        }
        free_banks(q, b);
    }
    free_bufs(q, u);
    std::printf("W22M_DEC_GPU_PASS w22m=%d checks=%zu memcmp=%zu/%zu lean_gu=%d lean_dn=%d fallback_gu=%d "
                "fallback_dn=%d cross=%d failures=0\n", w22m ? 1 : 0, checks, memcmp_ok, memcmp_ok, lean_gu, lean_dn,
                fb_gu, fb_dn, cross);
}


void run_abba(int run_id) {
    sycl::queue q(card4("abba", run_id), sycl::property::queue::in_order{});
    Bufs u = make_bufs(q, 0x22c2u);
    int cells = 0;
    for (uint32_t wtype : kW22H) {
        with_ring(q, wtype, run_id, [&](const std::vector<Banks>& ring, size_t ring_mib) {
            for (dec::Pass pass : {dec::Pass::gate_up, dec::Pass::down}) {
                for (int b = 1; b <= 4; ++b) {
                    if (!dec::w22m_cell_promoted(wtype, pass, b)) continue;
                    const bool fresh = !dec::cell_promoted(wtype, pass, b);
                    const bool upgraded = !fresh && dec::w22m_cell_rows_per_sg(wtype, pass, b) !=
                                                    dec::cell_rows_per_sg(wtype, pass, b);
                    if (!fresh && !upgraded) continue;
                    for (int M : {6, 4}) {
                        if (fresh && M != 6) continue;
                        const int n = 6 * M;
                        auto cand = [&](const Banks& bk, const Dsv41HitPack36& p, float* a, float* o) {
                            require(launch_policy(q, pass, wtype, bk, p, n, M, u.x, a, o, true, true, nullptr, 0,
                                                  true), "W22M cell must launch lean kernel");
                        };
                        if (fresh) {
                            abba_cell(q, u, ring, ring_mib, wtype, pass, b, run_id, "cell=new", M,
                                      [&](const Banks& bk, const Dsv41HitPack36& p, float* a, float* o) {
                                          launch_shipped(q, pass, wtype, bk, p, n, M, u.x, a, o, true, true,
                                                         nullptr, 0);
                                      }, cand);
                        } else {
                            abba_cell(q, u, ring, ring_mib, wtype, pass, b, run_id, M == 6 ? "cell=upgraded" :
                                      "cell=upgraded_m4", M,
                                      [&](const Banks& bk, const Dsv41HitPack36& p, float* a, float* o) {
                                          require(launch_policy(q, pass, wtype, bk, p, n, M, u.x, a, o, true, true,
                                                                nullptr, 0, false), "W22H R=2 cell must launch");
                                      }, cand);
                        }
                        ++cells;
                    }
                }
            }
        });
    }
    free_bufs(q, u);
    std::printf("ABBA_DONE run=%d cells=%d failures=0\nW22M_DEC_ABBA_PASS\n", run_id, cells);
}

#ifdef W22M_EXPLORE
template<uint32_t T, int MaxCnt, int R>
void explore_launch(sycl::queue& q, dec::Pass pass, const Banks& bk, const Dsv41HitPack36& pack, int n, int M,
                    const float* x, float* a, float* o) {
    using namespace b70::dsv41_hits_detail;
    const auto gpack = make_grouped_hit_pack(pack, n, true);
    require(gpack.max_group_len == MaxCnt, "explore bucket");
    const auto* lut = iquant_detail::device_lut(q);
    if (pass == dec::Pass::gate_up) {
        const size_t rb = validate(q, T, x, a, pack, n, EXPERTS, FF, K, M, true);
        check_bank(bk.gate.p, bk.gate.stride, EXPERTS, rb, a, n, FF);
        check_bank(bk.up.p, bk.up.stride, EXPERTS, rb, a, n, FF);
        dec::detail::launch_gate_up_kernel<T, MaxCnt, R>(q, bk.gate.p, bk.gate.stride, bk.up.p, bk.up.stride, x, a,
            make_gate_up_scalar_pack(gpack, n), gpack.n_groups, rb, FF, K, 30.0f, lut, true);
    } else {
        const size_t rb = validate(q, T, a, o, pack, n, EXPERTS, E, FF, n, false);
        check_bank(bk.down.p, bk.down.stride, EXPERTS, rb, o, n, E);
        dec::detail::launch_down_kernel<T, MaxCnt, R>(q, bk.down.p, bk.down.stride, a, o,
            make_down_scalar_pack(gpack, n, nullptr), gpack.n_groups, rb, E, FF, lut, true);
    }
}

void run_explore(int run_id) {
    sycl::queue q(card4("explore", run_id), sycl::property::queue::in_order{});
    Bufs u = make_bufs(q, 0x22c3u);
    int cells = 0;
    auto per_type = [&]<uint32_t T>() {
        with_ring(q, T, run_id, [&](const std::vector<Banks>& ring, size_t ring_mib) {
            for (dec::Pass pass : {dec::Pass::gate_up, dec::Pass::down}) {
                auto one = [&]<int B>() {
                    auto lean = [&]<int R>(int M) {
                        return [&, M](const Banks& bk, const Dsv41HitPack36& p, float* a, float* o) {
                            explore_launch<T, B, R>(q, pass, bk, p, 6 * M, M, u.x, a, o);
                        };
                    };
                    auto shipped = [&](const Banks& bk, const Dsv41HitPack36& p, float* a, float* o) {
                        launch_shipped(q, pass, T, bk, p, 36, 6, u.x, a, o, true, true, nullptr, 0);
                    };
                    abba_cell(q, u, ring, ring_mib, T, pass, B, run_id, "cmp=R2vsMR", 6, shipped,
                              lean.template operator()<2>(6));
                    abba_cell(q, u, ring, ring_mib, T, pass, B, run_id, "cmp=R4vsMR", 6, shipped,
                              lean.template operator()<4>(6));
                    abba_cell(q, u, ring, ring_mib, T, pass, B, run_id, "cmp=R4vsR2", 6,
                              lean.template operator()<2>(6), lean.template operator()<4>(6));
                    abba_cell(q, u, ring, ring_mib, T, pass, B, run_id, "cmp=R4vsR2_M4", 4,
                              lean.template operator()<2>(4), lean.template operator()<4>(4));
                    cells += 4;
                };
                one.template operator()<1>(); one.template operator()<2>();
                one.template operator()<3>(); one.template operator()<4>();
            }
        });
    };
    per_type.template operator()<GGML_IQ2_XXS>();
    per_type.template operator()<GGML_IQ2_XS>();
    per_type.template operator()<GGML_IQ2_S>();
    per_type.template operator()<GGML_IQ3_XXS>();
    free_bufs(q, u);
    std::printf("EXPLORE_DONE run=%d cells=%d failures=0\n", run_id, cells);
}
#endif

#endif  // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

} // namespace

int main(int argc, char** argv) try {
    test_host_policy();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    bool gpu = false, abba = false, explore = false;
    int run_id = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gpu") gpu = true;
        else if (arg == "--gpu-abba") abba = true;
        else if (arg == "--explore-abba") explore = true;
        else if (arg.rfind("--run=", 0) == 0) run_id = std::atoi(arg.c_str() + 6);
        else throw std::invalid_argument("unknown flag: " + arg);
    }
    if (gpu) run_parity();
    if (abba) run_abba(run_id);
#ifdef W22M_EXPLORE
    if (explore) run_explore(run_id);
#else
    if (explore) throw std::invalid_argument("--explore-abba needs -DW22M_EXPLORE");
#endif
#else
    (void)argc;
    (void)argv;
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
