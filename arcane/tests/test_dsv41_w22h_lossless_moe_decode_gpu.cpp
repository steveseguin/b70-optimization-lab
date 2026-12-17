// Wave-22H Track A: 0-ULP lean 32-bit I-quant LUT decode/verify kernels for DeepSeek-V4.1
// (dsv41_lossless_hits_dec, <= 36 routed hits).
//
//   (host-only, -DB70_SHARED_HOST_ONLY)
//     Verify env flag handling, promoted cell table (21 cells), and rows/SG contract.
//   --gpu
//     Card 4 (0000:a3:00.0): 0-ULP memcmp=0 parity against 36-hit shipped baseline across all 6
//     I-quant formats (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ1_S, IQ1_M), hits in {1,6,17,18,35,36},
//     buckets 1..4, group_hits=false, uniform_cnt=false, permuted out_slots, and error contracts.
//   --gpu-abba --run=N
//     Card 4 cold-DRAM ring (>= 256 MiB weight ring, >= 2 banks) two-process A/B/B/A comparing
//     Wave-22H promoted cells vs Wave-22G shipped dispatch across M={4,6} and bucket=1..4.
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
    require(dec::env_enabled() == env_on("B70_DSV41_LOSSLESS_HITS_DEC_OPT"), "env flag");
    require(dec::supported_format(GGML_IQ2_XXS), "IQ2_XXS supported");
    require(dec::supported_format(GGML_IQ2_XS), "IQ2_XS supported");
    require(dec::supported_format(GGML_IQ2_S), "IQ2_S supported");
    require(dec::supported_format(GGML_IQ3_XXS), "IQ3_XXS supported");
    require(!dec::supported_format(GGML_IQ1_S), "IQ1_S not dec-promoted");
    require(!dec::supported_format(GGML_IQ1_M), "IQ1_M not dec-promoted");
    require(!dec::supported_format(GGML_Q2_K), "Q2_K not supported");
    require(!dec::supported_format(GGML_Q3_K), "Q3_K not supported");
    require(!dec::supported_format(GGML_Q8_0), "Q8_0 not supported");

    constexpr std::array<uint32_t, 8> all_types{GGML_IQ1_M, GGML_IQ1_S, GGML_IQ2_XXS, GGML_IQ2_XS,
                                                GGML_IQ2_S, GGML_IQ3_XXS, GGML_Q2_K,  GGML_Q3_K};
    int promoted = 0;
    int r4_cells = 0;
    for (uint32_t t : all_types) {
        for (dec::Pass p : {dec::Pass::gate_up, dec::Pass::down}) {
            require(!dec::cell_promoted(t, p, 0) && dec::cell_rows_per_sg(t, p, 0) == 0, "b=0 off");
            require(!dec::cell_promoted(t, p, 5) && dec::cell_rows_per_sg(t, p, 5) == 0, "b=5 off");
            for (int b = 1; b <= 4; ++b) {
                const bool on = dec::cell_promoted(t, p, b);
                const int r = dec::cell_rows_per_sg(t, p, b);
                if (on) {
                    ++promoted;
                    const bool expect_r4 = (p == dec::Pass::down && b == 1 &&
                                            (t == GGML_IQ2_S || t == GGML_IQ2_XXS || t == GGML_IQ3_XXS));
                    require(r == (expect_r4 ? 4 : 2), "rows per sg");
                    if (r == 4) ++r4_cells;
                } else {
                    require(r == 0, "unpromoted rows per sg must be 0");
                }
            }
        }
    }
    require(promoted == 21, "exact promoted cell count");
    require(r4_cells == 3, "exact R=4 cell count");
    std::printf("CPU W22H dec host checks=%zu failures=0 env_dec_opt=%d promoted=%d\n",
                checks, dec::env_enabled() ? 1 : 0, promoted);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

namespace mr = b70::dsv41_lossless_hits_mr;

constexpr int E = 5120, FF = 2304, K = 5120, EXPERTS = 64;
constexpr size_t kRingBytes = size_t(256) << 20;
constexpr std::array<uint32_t, 6> kAllFormats{GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S,
                                              GGML_IQ3_XXS, GGML_IQ1_S, GGML_IQ1_M};
constexpr std::array<uint32_t, 4> kAbbaFormats{GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS};

inline constexpr double shipped_mr_speedup(uint32_t wtype, mr::Pass pass) noexcept {
    const bool gate_up = pass == mr::Pass::gate_up;
    switch (wtype) {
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
void exact(sycl::queue& q, const char* label, const float* ref, const float* got, size_t n) {
    std::vector<float> a(n), b(n);
    q.memcpy(a.data(), ref, n * sizeof(float));
    q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&a[i], &b[i], 4)) {
                std::fprintf(stderr, "%s idx=%zu ref=%08x got=%08x\n",
                             label, i, std::bit_cast<uint32_t>(a[i]), std::bit_cast<uint32_t>(b[i]));
                break;
            }
        }
        throw std::runtime_error("0-ULP memcmp failed");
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

bool launch_candidate(sycl::queue& q, dec::Pass pass, uint32_t wtype, const Banks& b, const Dsv41HitPack36& pack,
                      int n_hits, int M, const float* x, float* act_buf, float* out_buf,
                      bool group_hits, bool uniform_cnt, const uint16_t* out_slots, int out_rows) {
    if (pass == dec::Pass::gate_up) {
        return dec::try_launch_gate_up_clamp(
            q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, x, act_buf, pack, n_hits, M, EXPERTS, FF, K,
            30.0f, group_hits, uniform_cnt);
    }
    return dec::try_launch_down_scale(
        q, wtype, b.down.p, b.down.stride, act_buf, out_buf, pack, n_hits, EXPERTS, E, FF,
        group_hits, uniform_cnt, out_slots, out_rows);
}

void run_parity() {
    const sycl::device device{sycl::gpu_selector_v};
    const auto pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    require(pci == "0000:a3:00.0", "Card 4 required");
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    std::printf("DEVICE pci=%s affinity=%s mode=gpu\n", pci.c_str(), mask ? mask : "unset");

    sycl::queue q(device, sycl::property::queue::in_order{});
    float* x = sycl::malloc_device<float>(size_t(36) * K, q);
    float* act = sycl::malloc_device<float>(size_t(36) * FF, q);
    float* ra = sycl::malloc_device<float>(size_t(36) * FF, q);
    float* ga = sycl::malloc_device<float>(size_t(36) * FF, q);
    float* ro = sycl::malloc_device<float>(size_t(40) * E, q);
    float* go = sycl::malloc_device<float>(size_t(40) * E, q);
    require(x && act && ra && ga && ro && go, "device buffer alloc");
    {
        std::vector<float> hx(size_t(36) * K);
        std::mt19937 rng(0x2281u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (float& v : hx) v = dist(rng);
        q.memcpy(x, hx.data(), hx.size() * sizeof(float));
        std::vector<float> ha(size_t(36) * FF);
        for (float& v : ha) v = dist(rng) * 0.5f;
        q.memcpy(act, ha.data(), ha.size() * sizeof(float)).wait_and_throw();
    }

    struct Case { int M, n, b; };
    constexpr std::array<Case, 16> cases{{
        {1, 1, 1}, {2, 6, 1}, {2, 6, 2},
        {4, 17, 1}, {4, 17, 2}, {4, 17, 3}, {4, 17, 4},
        {4, 18, 1}, {4, 18, 2}, {4, 18, 3}, {4, 18, 4},
        {6, 35, 1}, {6, 36, 1}, {6, 36, 2}, {6, 36, 3}, {6, 36, 4}
    }};

    for (uint32_t wtype : kAllFormats) {
        Banks b = make_banks(q, wtype, 0x2280u + wtype * 17u);
        q.wait_and_throw();
        for (const Case& c : cases) {
            const Dsv41HitPack36 pack = decode_hits(c.n, c.M, c.b, 0x7000u + wtype * 31u + c.n * 13u + c.b);
            for (int cfg = 0; cfg < 3; ++cfg) {
                const bool group_hits = (cfg != 1);
                const bool uniform_cnt = (cfg != 2);
                const auto gpack = make_grouped_hit_pack(pack, c.n, group_hits);
                const bool expect_gu = dec::cell_promoted(wtype, dec::Pass::gate_up, gpack.max_group_len);
                const bool expect_dn = dec::cell_promoted(wtype, dec::Pass::down, gpack.max_group_len);

                q.memset(ra, 0xff, size_t(c.n) * FF * sizeof(float));
                q.memset(ga, 0xff, size_t(c.n) * FF * sizeof(float));
                launch_dsv41_routed_hits_gate_up_clamp(
                    q, wtype, b.gate.p, b.gate.stride, b.up.p, b.up.stride, x, ra, pack, c.n, c.M, EXPERTS, FF, K,
                    30.0f, group_hits, uniform_cnt);
                const bool got_gu = launch_candidate(
                    q, dec::Pass::gate_up, wtype, b, pack, c.n, c.M, x, ga, go, group_hits, uniform_cnt, nullptr, 0);
                require(got_gu == expect_gu, "gate_up promotion match");
                if (got_gu) exact(q, "gate_up", ra, ga, size_t(c.n) * FF);

                // Permuted out_slots with sentinel untouched slots on cfg==0.
                std::array<uint16_t, 36> slots{};
                const bool use_slots = (cfg == 0);
                const int out_rows = use_slots ? 40 : c.n;
                if (use_slots) {
                    for (int j = 0; j < c.n; ++j) slots[size_t(j)] = uint16_t(39 - j);
                }
                const uint16_t* slot_ptr = use_slots ? slots.data() : nullptr;
                q.memset(ro, 0xa5, size_t(out_rows) * E * sizeof(float));
                q.memset(go, 0xa5, size_t(out_rows) * E * sizeof(float));
                launch_dsv41_routed_hits_down_scale(
                    q, wtype, b.down.p, b.down.stride, act, ro, pack, c.n, EXPERTS, E, FF,
                    group_hits, uniform_cnt, slot_ptr, out_rows);
                const bool got_dn = launch_candidate(
                    q, dec::Pass::down, wtype, b, pack, c.n, c.M, x, act, go,
                    group_hits, uniform_cnt, slot_ptr, out_rows);
                require(got_dn == expect_dn, "down promotion match");
                if (got_dn) exact(q, "down", ro, go, size_t(out_rows) * E);
            }
            if (c.M == 6 && c.n == 36) {
                std::printf("PARITY wtype=%s M=%d hits=%d b=%d memcmp=0\n", ggml_type_name(wtype), c.M, c.n, c.b);
            }
        }
        // Negative contracts.
        const Dsv41HitPack36 p1 = decode_hits(6, 2, 2, 0x99u);
        bool threw = false;
        try {
            dec::try_launch_gate_up_clamp(q, GGML_IQ2_S, b.gate.p, b.gate.stride, b.up.p, b.up.stride,
                                          x, ga, p1, 6, 2, EXPERTS, FF, K, 0.0f);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "clamp <= 0 throws");
        threw = false;
        const std::array<uint16_t, 6> dup_slots{0, 1, 2, 3, 4, 4};
        try {
            dec::try_launch_down_scale(q, GGML_IQ2_S, b.down.p, b.down.stride, act, go, p1, 6, EXPERTS, E, FF,
                                       true, true, dup_slots.data(), 10);
        } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "duplicate out_slots throws");
        free_banks(q, b);
    }
    sycl::free(x, q);
    sycl::free(act, q);
    sycl::free(ra, q);
    sycl::free(ga, q);
    sycl::free(ro, q);
    sycl::free(go, q);
    std::printf("W22H_DEC_GPU_PASS checks=%zu memcmp=%zu/%zu failures=0\n", checks, memcmp_ok, memcmp_ok);
}

void run_abba(int run_id) {
    const sycl::device device{sycl::gpu_selector_v};
    const auto pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    require(pci == "0000:a3:00.0", "Card 4 required");
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    std::printf("DEVICE pci=%s affinity=%s mode=abba run=%d\n", pci.c_str(), mask ? mask : "unset", run_id);

    sycl::queue q(device, sycl::property::queue::in_order{});
    float* x = sycl::malloc_device<float>(size_t(36) * K, q);
    float* act = sycl::malloc_device<float>(size_t(36) * FF, q);
    float* ra = sycl::malloc_device<float>(size_t(36) * FF, q);
    float* ga = sycl::malloc_device<float>(size_t(36) * FF, q);
    float* ro = sycl::malloc_device<float>(size_t(36) * E, q);
    float* go = sycl::malloc_device<float>(size_t(36) * E, q);
    {
        std::vector<float> hx(size_t(36) * K);
        std::mt19937 rng(0x2282u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (float& v : hx) v = dist(rng);
        q.memcpy(x, hx.data(), hx.size() * sizeof(float));
        std::vector<float> ha(size_t(36) * FF);
        for (float& v : ha) v = dist(rng) * 0.5f;
        q.memcpy(act, ha.data(), ha.size() * sizeof(float)).wait_and_throw();
    }

    struct Cell { int M, n, b; };
    constexpr std::array<Cell, 8> cells{{
        {4, 18, 1}, {4, 18, 2}, {4, 18, 3}, {4, 18, 4},
        {6, 36, 1}, {6, 36, 2}, {6, 36, 3}, {6, 36, 4}
    }};
    constexpr int V = 8, reps = 2;
    int cell_count = 0;

    for (uint32_t wtype : kAbbaFormats) {
        const size_t gate_bytes = 2 * size_t(EXPERTS) * FF * dsv41_hits_detail::hits_row_bytes(wtype, K);
        const size_t down_bytes = size_t(EXPERTS) * E * dsv41_hits_detail::hits_row_bytes(wtype, FF);
        const size_t unit = std::min(gate_bytes, down_bytes);
        const int slots = int(std::max<size_t>(2, (kRingBytes + unit - 1) / unit));
        const size_t ring_mib = (size_t(slots) * (gate_bytes + down_bytes)) >> 20;
        std::vector<Banks> ring;
        for (int s = 0; s < slots; ++s) ring.push_back(make_banks(q, wtype, 0x9200u + wtype * 97u + uint32_t(s)));
        q.wait_and_throw();

        for (dec::Pass pass : {dec::Pass::gate_up, dec::Pass::down}) {
            const size_t nout_unit = (pass == dec::Pass::gate_up ? FF : E);
            float* ref = (pass == dec::Pass::gate_up) ? ra : ro;
            float* got = (pass == dec::Pass::gate_up) ? ga : go;
            for (const Cell& c : cells) {
                if (!dec::cell_promoted(wtype, pass, c.b)) continue;
                std::vector<Dsv41HitPack36> packs;
                for (int v = 0; v < V; ++v)
                    packs.push_back(decode_hits(c.n, c.M, c.b,
                                                uint32_t(0x6100u + run_id * 7919 + c.n * 131 + c.b * 17 + v * 1009 + wtype)));
                auto run_arm = [&](bool cand, const Banks& b, const Dsv41HitPack36& p) {
                    float* dst_a = cand ? ga : ra;
                    float* dst_o = cand ? go : ro;
                    if (!cand) {
                        launch_shipped(q, pass, wtype, b, p, c.n, c.M, x,
                                       pass == dec::Pass::gate_up ? dst_a : act, dst_o, true, true, nullptr, 0);
                    } else {
                        const bool ok = launch_candidate(q, pass, wtype, b, p, c.n, c.M, x,
                                                         pass == dec::Pass::gate_up ? dst_a : act,
                                                         dst_o, true, true, nullptr, 0);
                        require(ok, "promoted ABBA cell must launch lean kernel");
                    }
                };
                for (int v = 0; v < V; ++v) {
                    q.memset(got, 0xff, size_t(c.n) * nout_unit * sizeof(float));
                    run_arm(false, ring[size_t(v % slots)], packs[size_t(v)]);
                    run_arm(true, ring[size_t(v % slots)], packs[size_t(v)]);
                    exact(q, "abba_pre", ref, got, size_t(c.n) * nout_unit);
                }
                auto sweep = [&](bool cand) {
                    for (int r = 0; r < reps; ++r)
                        for (int s = 0; s < slots; ++s)
                            for (int v = 0; v < V; ++v) run_arm(cand, ring[size_t(s)], packs[size_t(v)]);
                };
                sweep(false);
                sweep(true);
                const double a1 = timed_us(q, [&] { sweep(false); });
                const double b1 = timed_us(q, [&] { sweep(true); });
                const double b2 = timed_us(q, [&] { sweep(true); });
                const double a2 = timed_us(q, [&] { sweep(false); });
                exact(q, "abba_post", ref, got, size_t(c.n) * nout_unit);
                const double per = double(reps * slots * V);
                const double a_us = (a1 + a2) / (2.0 * per);
                const double b_us = (b1 + b2) / (2.0 * per);
                ++cell_count;
                std::printf("SPEEDUP run=%d wtype=%s pass=%s M=%d hits=%d bucket=%d slots=%d ring_MiB=%zu "
                            "A_us=%.2f B_us=%.2f SPEEDUP=%.4fx mismatches=0\n",
                            run_id, ggml_type_name(wtype), pass == dec::Pass::gate_up ? "gate_up" : "down",
                            c.M, c.n, c.b, slots, ring_mib, a_us, b_us, a_us / b_us);
                std::fflush(stdout);
            }
        }
        for (Banks& b : ring) free_banks(q, b);
    }
    sycl::free(x, q);
    sycl::free(act, q);
    sycl::free(ra, q);
    sycl::free(ga, q);
    sycl::free(ro, q);
    sycl::free(go, q);
    std::printf("ABBA_DONE run=%d cells=%d failures=0\n", run_id, cell_count);
    std::printf("W22H_DEC_ABBA_PASS\n");
}

#endif  // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

} // namespace

int main(int argc, char** argv) try {
    test_host_policy();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    bool gpu = false, abba = false;
    int run_id = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gpu") gpu = true;
        else if (arg == "--gpu-abba") abba = true;
        else if (arg.rfind("--run=", 0) == 0) run_id = std::atoi(arg.c_str() + 6);
        else throw std::invalid_argument("unknown flag: " + arg);
    }
    if (gpu) run_parity();
    if (abba) run_abba(run_id);
#else
    (void)argc;
    (void)argv;
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
