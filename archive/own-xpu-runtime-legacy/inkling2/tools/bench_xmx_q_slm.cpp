// bench_xmx_q_slm.cpp: Tier-1 GPU fail-hard 0-spill / 0-private verification, 0-ULP bit-exactness vs production
// xq::XFullQ, and 16-round cold-bank (>= 48 MiB) monotonic-cursor 4L-scaled paired ABBA microbenchmark for
// Win #52B (src/xmx_q_slm.hpp: XSmallQSlmGu / XSmallQSlmDn).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_xmx_q_slm.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_xmx_q_slm.cpp
//
// Usage (after AOT build):
//   bench_xmx_q_slm [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16

#include "../src/xmx_q_slm.hpp"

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
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;

namespace {

constexpr int E_DIM = 2304;
constexpr int NFF_DIM = 1152;
constexpr int N_EXPERT_MAX = 128;
constexpr int N_USED = 8;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr uint16_t CANARY_U16 = 0xBEEFu;
constexpr uint32_t POISON_F32 = 0x7fc0deadu;

struct QueueDrainGuard {
    sycl::queue &q;
    ~QueueDrainGuard() noexcept {
        try {
            q.wait();
        } catch (...) {
        }
    }
};

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9')
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi)
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range");
    return static_cast<int>(v);
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
}

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ull;
    }
    return h;
}

template <class T>
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t count) {
    QueueDrainGuard drain{q};
    const auto *sb = reinterpret_cast<const uint8_t *>(src);
    auto *db = reinterpret_cast<uint8_t *>(dst);
    const size_t total = count * sizeof(T);
    for (size_t off = 0; off < total; off += UPLOAD_CHUNK) {
        const size_t n = std::min(UPLOAD_CHUNK, total - off);
        q.memcpy(db + off, sb + off, n);
        q.wait_and_throw();
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count) {
    QueueDrainGuard drain{q};
    q.memcpy(dst, src, count * sizeof(T));
    q.wait_and_throw();
}

struct KernelRes {
    size_t priv = 0;
    size_t spill = 0;
};

template <class KN>
std::optional<KernelRes> query_kernel_res(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        bool nargs_ok = false;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); nargs_ok = true; } catch (...) {}
        size_t priv = 0;
        bool priv_ok = false;
        try { priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev); priv_ok = true; } catch (...) {}
        const bool spill_supported = d.dev.has(sycl::aspect::ext_intel_spill_memory_size);
        if (!priv_ok || !spill_supported) {
            std::printf("R. %-28s args=%s  private=%s  spill=%s\n",
                        label,
                        nargs_ok ? std::to_string(nargs).c_str() : "UNAVAIL",
                        priv_ok ? (std::to_string(priv) + " B").c_str() : "UNAVAIL",
                        spill_supported ? "QUERY_SKIPPED" : "UNSUPPORTED");
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-28s args=%s  private=%4zu B  spill=%zu B\n",
                    label, nargs_ok ? std::to_string(nargs).c_str() : "UNAVAIL", priv, spill);
        return KernelRes{priv, spill};
    } catch (const std::exception &e) {
        std::printf("R. %-28s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

template <int F>
void fill_xq_expert_chunk(uint8_t *dst, size_t estride, int ne, int nblk, int cols, uint64_t seed) {
    using LF = xqs::Lay<F>;
    std::mt19937_64 rng(seed);
    const uint16_t fp16_pool[8] = {0x2800u, 0x2c00u, 0x3000u, 0x3400u, 0xac00u, 0xb000u, 0x2400u, 0xb400u};
    const int nb = cols / 32;
    const size_t r16 = LF::rb16(cols);
    for (int e = 0; e < ne; ++e) {
        uint8_t *We = dst + static_cast<size_t>(e) * estride;
        uint64_t *w64 = reinterpret_cast<uint64_t *>(We);
        for (size_t i = 0; i < estride / 8u; ++i) w64[i] = rng();
        for (int bk = 0; bk < nblk; ++bk) {
            uint8_t *blk = We + static_cast<size_t>(bk) * r16;
            for (int b = 0; b < nb; ++b) {
                uint8_t *u = blk + LF::unit(b);
                uint8_t *rd = u + LF::RD0;
                if constexpr (F == xqs::F_Q5_0 || F == xqs::F_IQ4_NL) {
                    for (int ln = 0; ln < 16; ++ln) {
                        const uint16_t d = fp16_pool[(rng() + static_cast<uint64_t>(b + ln)) & 7u];
                        rd[2 * ln] = static_cast<uint8_t>(d & 0xFFu);
                        rd[2 * ln + 1] = static_cast<uint8_t>(d >> 8);
                    }
                } else if constexpr (F == xqs::F_Q4_K || F == xqs::F_Q5_K) {
                    for (int ln = 0; ln < 16; ++ln) {
                        rd[2 * ln] = static_cast<uint8_t>(rng() & 0x3Fu);
                        rd[2 * ln + 1] = static_cast<uint8_t>(rng() & 0x3Fu);
                    }
                    if ((b & 7) == 0) {
                        uint8_t *ga = blk + LF::garea(b);
                        for (int ln = 0; ln < 16; ++ln) {
                            const uint16_t d = fp16_pool[(rng() + static_cast<uint64_t>(ln)) & 7u];
                            const uint16_t dm = fp16_pool[(rng() + static_cast<uint64_t>(ln + 3)) & 7u];
                            ga[4 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
                            ga[4 * ln + 1] = static_cast<uint8_t>(d >> 8);
                            ga[4 * ln + 2] = static_cast<uint8_t>(dm & 0xFFu);
                            ga[4 * ln + 3] = static_cast<uint8_t>(dm >> 8);
                        }
                    }
                } else if constexpr (F == xqs::F_IQ4_XS) {
                    if ((b & 7) == 0) {
                        uint8_t *ga = blk + LF::garea(b);
                        for (int ln = 0; ln < 16; ++ln) {
                            const uint16_t d = fp16_pool[(rng() + static_cast<uint64_t>(ln)) & 7u];
                            ga[2 * ln + 0] = static_cast<uint8_t>(d & 0xFFu);
                            ga[2 * ln + 1] = static_cast<uint8_t>(d >> 8);
                        }
                    }
                }
            }
        }
    }
}

struct DevRouting {
    int32_t *ntiles = nullptr;
    int32_t *tile_exp = nullptr;
    int32_t *tile_s0 = nullptr;
    int32_t *tile_n = nullptr;
    int32_t *slots = nullptr;
    size_t tiles_cap = 0;
    size_t slots_cap = 0;
    int live_tiles = 0;
    int owned_slots = 0;
    int K = 0;
    std::vector<uint8_t> is_owned_orig;

    MoeGroups as_moe() const noexcept {
        MoeGroups g{};
        g.ntiles = ntiles;
        g.tile_exp = tile_exp;
        g.tile_s0 = tile_s0;
        g.tile_n = tile_n;
        g.slots = slots;
        return g;
    }
    xqs::GroupSpan as_span() const noexcept {
        return {ntiles, tile_exp, tile_s0, tile_n, tiles_cap};
    }
};

// Build realistic grouped routing for M tokens x 8 used experts across ne_loc local experts (each token picks 8 distinct
// experts from 0..127; in TP=2/4 only experts in [0, ne_loc) are owned locally, producing realistic tile heights 1..8).
DevRouting make_routing(Device &d, int M, int ne_loc, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const int K = M * N_USED;
    std::vector<std::vector<int>> exp_slots(static_cast<size_t>(ne_loc));
    for (int t = 0; t < M; ++t) {
        std::array<int, N_EXPERT_MAX> perm{};
        for (int i = 0; i < N_EXPERT_MAX; ++i) perm[static_cast<size_t>(i)] = i;
        for (int k = 0; k < N_USED; ++k) {
            std::uniform_int_distribution<int> ud(k, N_EXPERT_MAX - 1);
            std::swap(perm[static_cast<size_t>(k)], perm[static_cast<size_t>(ud(rng))]);
            const int e = perm[static_cast<size_t>(k)];
            if (e < ne_loc) exp_slots[static_cast<size_t>(e)].push_back(t * N_USED + k);
        }
    }
    std::vector<int32_t> h_exp, h_s0, h_n, h_slots;
    std::vector<uint8_t> owned_mask(static_cast<size_t>(K), 0u);
    int cur = 0;
    for (int e = 0; e < ne_loc; ++e) {
        const auto &v = exp_slots[static_cast<size_t>(e)];
        for (size_t off = 0; off < v.size(); off += 8u) {
            const int cnt = static_cast<int>(std::min<size_t>(8u, v.size() - off));
            h_exp.push_back(e);
            h_s0.push_back(cur);
            h_n.push_back(cnt);
            for (int i = 0; i < cnt; ++i) {
                const int sl = v[off + static_cast<size_t>(i)];
                h_slots.push_back(sl);
                owned_mask[static_cast<size_t>(sl)] = 1u;
            }
            cur += cnt;
        }
    }
    if (h_exp.empty()) {
        // Ensure at least 1 active tile for tiny-M TP=4 synthetic checks
        h_exp.push_back(0); h_s0.push_back(0); h_n.push_back(1); h_slots.push_back(0);
        owned_mask[0] = 1u;
        cur = 1;
    }
    const int live = static_cast<int>(h_exp.size());
    const size_t tcap = static_cast<size_t>(std::max(K, 64));
    const size_t scap = static_cast<size_t>(std::max(K, 64));
    h_exp.resize(tcap, 0);
    h_s0.resize(tcap, 0);
    h_n.resize(tcap, 0);
    h_slots.resize(scap, 0);

    DevRouting r{};
    r.tiles_cap = tcap;
    r.slots_cap = scap;
    r.live_tiles = live;
    r.owned_slots = cur;
    r.K = K;
    r.is_owned_orig = std::move(owned_mask);
    r.ntiles = d.alloc_aligned<int32_t>(64, 1);
    r.tile_exp = d.alloc_aligned<int32_t>(64, tcap);
    r.tile_s0 = d.alloc_aligned<int32_t>(64, tcap);
    r.tile_n = d.alloc_aligned<int32_t>(64, tcap);
    r.slots = d.alloc_aligned<int32_t>(64, scap);
    int32_t h_nt = live;
    upload_chunked(d.q, r.ntiles, &h_nt, 1);
    upload_chunked(d.q, r.tile_exp, h_exp.data(), tcap);
    upload_chunked(d.q, r.tile_s0, h_s0.data(), tcap);
    upload_chunked(d.q, r.tile_n, h_n.data(), tcap);
    upload_chunked(d.q, r.slots, h_slots.data(), scap);
    return r;
}

DevRouting make_custom_routing(Device &d, const std::vector<int32_t> &h_exp_in, const std::vector<int32_t> &h_s0_in,
                               const std::vector<int32_t> &h_n_in, const std::vector<int32_t> &h_slots_in, int K) {
    const int live = static_cast<int>(h_exp_in.size());
    const int owned = static_cast<int>(h_slots_in.size());
    const size_t tcap = static_cast<size_t>(std::max({live, K, 64}));
    const size_t scap = static_cast<size_t>(std::max({owned, K, 64}));
    std::vector<int32_t> h_exp = h_exp_in, h_s0 = h_s0_in, h_n = h_n_in, h_slots = h_slots_in;
    h_exp.resize(tcap, 0);
    h_s0.resize(tcap, 0);
    h_n.resize(tcap, 0);
    h_slots.resize(scap, 0);
    std::vector<uint8_t> owned_mask(static_cast<size_t>(K), 0u);
    for (int32_t sl : h_slots_in) {
        if (sl >= 0 && sl < K) owned_mask[static_cast<size_t>(sl)] = 1u;
    }

    DevRouting r{};
    r.tiles_cap = tcap;
    r.slots_cap = scap;
    r.live_tiles = live;
    r.owned_slots = owned;
    r.K = K;
    r.is_owned_orig = std::move(owned_mask);
    r.ntiles = d.alloc_aligned<int32_t>(64, 1);
    r.tile_exp = d.alloc_aligned<int32_t>(64, tcap);
    r.tile_s0 = d.alloc_aligned<int32_t>(64, tcap);
    r.tile_n = d.alloc_aligned<int32_t>(64, tcap);
    r.slots = d.alloc_aligned<int32_t>(64, scap);
    int32_t h_nt = live;
    upload_chunked(d.q, r.ntiles, &h_nt, 1);
    upload_chunked(d.q, r.tile_exp, h_exp.data(), tcap);
    upload_chunked(d.q, r.tile_s0, h_s0.data(), tcap);
    upload_chunked(d.q, r.tile_n, h_n.data(), tcap);
    upload_chunked(d.q, r.slots, h_slots.data(), scap);
    return r;
}

bool hp_entry_finite(uint16_t p0, uint16_t p1, uint16_t p2) noexcept {
    if ((p0 & 0x7F80u) == 0x7F80u || (p1 & 0x7F80u) == 0x7F80u || (p2 & 0x7F80u) == 0x7F80u) return false;
    const float v = xqs::host::bf2f(p0) + xqs::host::bf2f(p1) + xqs::host::bf2f(p2);
    return std::isfinite(v);
}

template <int F>
void upload_xq_bank(Device &d, uint8_t *dW, size_t estride, int ne_bank, int nblk, int cols, uint64_t seed) {
    constexpr int CHUNK_EXP = 8;
    std::vector<uint8_t> hbuf(static_cast<size_t>(CHUNK_EXP) * estride);
    for (int e0 = 0; e0 < ne_bank; e0 += CHUNK_EXP) {
        const int n = std::min(CHUNK_EXP, ne_bank - e0);
        fill_xq_expert_chunk<F>(hbuf.data(), estride, n, nblk, cols, seed + static_cast<uint64_t>(e0) * 131u);
        upload_chunked(d.q, dW + static_cast<size_t>(e0) * estride, hbuf.data(), static_cast<size_t>(n) * estride);
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_xmx_q_slm [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 64) : 0;
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        if (!run_exact && !run_speed)
            throw std::invalid_argument("BENCH_EXACT=0 and BENCH_SPEED=0: at least one stage must be enabled");
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 256);

        Device d(card);
        std::printf("[bench_xmx_q_slm] card=%d (%s) mode=%s rounds=%d\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds);

        // 1. Fail-hard 0 B private & 0 B spill gate across ALL 5 candidate kernels
        bool res_ok = true;
        auto check_cand = [&](std::optional<KernelRes> kr) {
            if (!kr.has_value() || kr->priv != 0u || kr->spill != 0u) res_ok = false;
        };
        check_cand(query_kernel_res<xqs::XSmallQSlmGu<xqs::F_Q5_K>>(d, "XSmallQSlmGu<F_Q5_K>"));
        check_cand(query_kernel_res<xqs::XSmallQSlmGu<xqs::F_Q4_K>>(d, "XSmallQSlmGu<F_Q4_K>"));
        check_cand(query_kernel_res<xqs::XSmallQSlmGu<xqs::F_IQ4_XS>>(d, "XSmallQSlmGu<F_IQ4_XS>"));
        check_cand(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_Q5_0>>(d, "XSmallQSlmDn<F_Q5_0>"));
        check_cand(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_IQ4_NL>>(d, "XSmallQSlmDn<F_IQ4_NL>"));
        (void)query_kernel_res<xq::XFullQ<xq::F_Q5_K, 8, 0>>(d, "Inc XFullQ<F_Q5_K,8,0>");
        (void)query_kernel_res<xq::XFullQ<xq::F_Q5_0, 8, 1>>(d, "Inc XFullQ<F_Q5_0,8,1>");
        if (!res_ok) {
            std::fprintf(stderr, "FAIL: non-zero private/spill or unverified query in XSmallQSlm kernels\n");
            return 1;
        }

        // 2. Free-VRAM preflight BEFORE allocating 1.55 GiB (1,587 MiB) of cold-bank weights + scratch buffers
        //    128 experts/format bank: Q5_K 455.6 MiB, Q4_K 374.6 MiB, IQ4_XS 349.3 MiB, Q5_0 222.8 MiB, IQ4_NL 182.3 MiB
        //    (each bank is 10-25x larger than BMG G31's 18 MiB L2; total ~1,587 MiB / 1.55 GiB).
        const size_t es_q5k = static_cast<size_t>(2 * (NFF_DIM / 16)) * xqs::rb16_of(xqs::F_Q5_K, E_DIM);
        const size_t es_q4k = static_cast<size_t>(2 * (NFF_DIM / 16)) * xqs::rb16_of(xqs::F_Q4_K, E_DIM);
        const size_t es_iq4xs = static_cast<size_t>(2 * (NFF_DIM / 16)) * xqs::rb16_of(xqs::F_IQ4_XS, E_DIM);
        const size_t es_q50 = static_cast<size_t>(E_DIM / 16) * xqs::rb16_of(xqs::F_Q5_0, NFF_DIM);
        const size_t es_iq4nl = static_cast<size_t>(E_DIM / 16) * xqs::rb16_of(xqs::F_IQ4_NL, NFF_DIM);

        constexpr int NE_BANK = 128;
        const int p_rows = 64 + 16; // SB_MAX * N_USED + 16 slack
        const size_t pp_gu = static_cast<size_t>(p_rows) * static_cast<size_t>(E_DIM);
        const size_t pp_dn = static_cast<size_t>(p_rows) * static_cast<size_t>(NFF_DIM);
        const size_t hpp = static_cast<size_t>(64 + 8) * static_cast<size_t>(NFF_DIM);
        const int ldy_pad = E_DIM + 32;
        const size_t y_tot = 64u * static_cast<size_t>(ldy_pad);

        const size_t w_banks_bytes = static_cast<size_t>(NE_BANK) * (es_q5k + es_q4k + es_iq4xs + es_q50 + es_iq4nl);
        const size_t scratch_bytes =
            (3u * pp_gu + 3u * pp_dn + 6u * hpp) * sizeof(uint16_t) +
            (8u * static_cast<size_t>(E_DIM / 32) + static_cast<size_t>(NE_BANK) + 2u * y_tot) * sizeof(float) +
            (4ull << 20); // generous headroom for routing metadata allocations
        const size_t alloc_need_bytes = w_banks_bytes + scratch_bytes;
        const size_t preflight_need_bytes = alloc_need_bytes + (256ull << 20); // +256 MiB safety margin
        {
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes)) {
                throw std::runtime_error(
                    "vram_preflight: live free_mem unavailable (run with ZES_ENABLE_SYSMAN=1 to prevent host-RAM spill)");
            }
            std::printf("[bench_xmx_q_slm] vram_preflight: free=%zu MiB need_with_headroom=%zu MiB (banks=%zu MiB)\n",
                        free_bytes >> 20, preflight_need_bytes >> 20, w_banks_bytes >> 20);
            if (free_bytes < preflight_need_bytes) {
                throw std::runtime_error("vram_preflight: insufficient free VRAM: free=" +
                                         std::to_string(free_bytes >> 20) + " MiB < required=" +
                                         std::to_string(preflight_need_bytes >> 20) + " MiB");
            }
        }

        uint8_t *dW_q5k = d.alloc_aligned<uint8_t>(64, static_cast<size_t>(NE_BANK) * es_q5k);
        uint8_t *dW_q4k = d.alloc_aligned<uint8_t>(64, static_cast<size_t>(NE_BANK) * es_q4k);
        uint8_t *dW_iq4xs = d.alloc_aligned<uint8_t>(64, static_cast<size_t>(NE_BANK) * es_iq4xs);
        uint8_t *dW_q50 = d.alloc_aligned<uint8_t>(64, static_cast<size_t>(NE_BANK) * es_q50);
        uint8_t *dW_iq4nl = d.alloc_aligned<uint8_t>(64, static_cast<size_t>(NE_BANK) * es_iq4nl);

        upload_xq_bank<xqs::F_Q5_K>(d, dW_q5k, es_q5k, NE_BANK, 2 * (NFF_DIM / 16), E_DIM, 0x52B101ull);
        upload_xq_bank<xqs::F_Q4_K>(d, dW_q4k, es_q4k, NE_BANK, 2 * (NFF_DIM / 16), E_DIM, 0x52B202ull);
        upload_xq_bank<xqs::F_IQ4_XS>(d, dW_iq4xs, es_iq4xs, NE_BANK, 2 * (NFF_DIM / 16), E_DIM, 0x52B303ull);
        upload_xq_bank<xqs::F_Q5_0>(d, dW_q50, es_q50, NE_BANK, E_DIM / 16, NFF_DIM, 0x52B404ull);
        upload_xq_bank<xqs::F_IQ4_NL>(d, dW_iq4nl, es_iq4nl, NE_BANK, E_DIM / 16, NFF_DIM, 0x52B505ull);

        uint16_t *dP_gu = d.alloc_aligned<uint16_t>(64, 3u * pp_gu);
        uint16_t *dP_dn = d.alloc_aligned<uint16_t>(64, 3u * pp_dn);
        uint16_t *dHp_ref = d.alloc_aligned<uint16_t>(64, 3u * hpp);
        uint16_t *dHp_got = d.alloc_aligned<uint16_t>(64, 3u * hpp);
        float *dX_sum = d.alloc_aligned<float>(64, 8u * static_cast<size_t>(E_DIM / 32));
        float *dEsc = d.alloc_aligned<float>(64, static_cast<size_t>(NE_BANK));
        float *dY_ref = d.alloc_aligned<float>(64, y_tot);
        float *dY_got = d.alloc_aligned<float>(64, y_tot);

        {
            std::mt19937_64 rng(0x52B999ull);
            std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
            std::vector<uint16_t> hP_gu(3u * pp_gu, 0u), hP_dn(3u * pp_dn, 0u);
            for (int r = 0; r < p_rows; ++r) {
                for (int c = 0; c < E_DIM; ++c)
                    xqs::host::split3_store_host(dist(rng), hP_gu.data() + static_cast<size_t>(r) * E_DIM + c, pp_gu);
                for (int c = 0; c < NFF_DIM; ++c)
                    xqs::host::split3_store_host(dist(rng), hP_dn.data() + static_cast<size_t>(r) * NFF_DIM + c, pp_dn);
            }
            std::vector<float> hX(8u * static_cast<size_t>(E_DIM / 32));
            for (auto &v : hX) v = dist(rng);
            std::vector<float> hEsc(NE_BANK);
            for (int e = 0; e < NE_BANK; ++e) hEsc[static_cast<size_t>(e)] = 0.8f + 0.003f * static_cast<float>(e);
            upload_chunked(d.q, dP_gu, hP_gu.data(), hP_gu.size());
            upload_chunked(d.q, dP_dn, hP_dn.data(), hP_dn.size());
            upload_chunked(d.q, dX_sum, hX.data(), hX.size());
            upload_chunked(d.q, dEsc, hEsc.data(), hEsc.size());
        }

        // 3. Full GPU 0-ULP bit-exactness across ALL 5 formats:
        //    (a) M=2..8 x {1xB70 ne=128, TP=4 ne=32} with escale/lb + finite-output + poison/canary checks (70 cases)
        //    (b) Two-pass cnt in {9, 12, 16} (single tile vs two split <=8-row XFullQ tiles) x 5 formats (15 cases)
        //    (c) one = true (M=1 single-token row-0 broadcast) x 5 formats (5 cases) -> 90/90 total!
        if (run_exact) {
            int checks = 0, fails = 0;
            uint64_t digest = 14695981039346656037ull;
            std::vector<uint16_t> hHp_can(3u * hpp, CANARY_U16), hHp_r(3u * hpp), hHp_g(3u * hpp);
            std::vector<float> hY_can(y_tot, std::bit_cast<float>(POISON_F32)), hY_r(y_tot), hY_g(y_tot);

            auto verify_gu_case = [&]<int F>(const char *tag, const uint8_t *dW, size_t es, int ne_loc,
                                             const DevRouting &rt_ref, int tl_ref,
                                             const DevRouting &rt_cand, int tl_cand,
                                             bool one_mode, bool use_esc, float lb, bool mix_digest) {
                const size_t w_b = static_cast<size_t>(ne_loc) * es;
                upload_chunked(d.q, dHp_ref, hHp_can.data(), hHp_can.size());
                upload_chunked(d.q, dHp_got, hHp_can.data(), hHp_can.size());
                const xm::ActOp aop{use_esc ? dEsc : nullptr, 1.0f, lb};
                xq::full_q<F, 8, 0>(d.q, dW, es, E_DIM, NFF_DIM, 2 * NFF_DIM, rt_ref.as_moe(), tl_ref,
                                    dP_gu, pp_gu, one_mode, xqs::is_kq_fmt(F) ? dX_sum : nullptr, N_USED,
                                    aop, dHp_ref, hpp, nullptr, 0);
                d.q.wait_and_throw();

                xqs::SmallQSlmGuArgs ga{};
                ga.fmt = F; ga.W = dW; ga.estride = es; ga.w_bytes = w_b; ga.n_expert = ne_loc;
                ga.cols = E_DIM; ga.nff = NFF_DIM; ga.tiles = tl_cand; ga.g = rt_cand.as_span();
                ga.slots = rt_cand.slots; ga.slots_cap = rt_cand.slots_cap;
                ga.P = dP_gu; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = p_rows; ga.one = one_mode;
                ga.X = xqs::is_kq_fmt(F) ? dX_sum : nullptr;
                ga.x_cap = xqs::is_kq_fmt(F) ? (8u * static_cast<size_t>(E_DIM / 32)) : 0u;
                ga.x_rows = xqs::is_kq_fmt(F) ? 8 : 0; ga.xdiv = xqs::is_kq_fmt(F) ? N_USED : 0;
                ga.escale = use_esc ? dEsc : nullptr; ga.escale_cap = use_esc ? static_cast<size_t>(NE_BANK) : 0u;
                ga.beta = 1.0f; ga.lb = lb;
                ga.Hp = dHp_got; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = rt_cand.K;
                xqs::launch_gu(d.q, xqs::SmallQSlmGuPlan::make(ga));
                d.q.wait_and_throw();

                download_sync(d.q, hHp_r.data(), dHp_ref, hHp_r.size());
                download_sync(d.q, hHp_g.data(), dHp_got, hHp_g.size());
                int diffs = 0, canary_err = 0, nonfinite_err = 0;
                bool any_live_written = false;
                for (size_t i = 0; i < hHp_r.size(); ++i) diffs += (hHp_r[i] != hHp_g[i]);
                const size_t live_n = static_cast<size_t>(rt_cand.owned_slots) * NFF_DIM;
                for (size_t i = 0; i < live_n; ++i) {
                    const uint16_t p0 = hHp_g[i], p1 = hHp_g[hpp + i], p2 = hHp_g[2u * hpp + i];
                    if (p0 != CANARY_U16 || p1 != CANARY_U16 || p2 != CANARY_U16) any_live_written = true;
                    if (!hp_entry_finite(p0, p1, p2)) ++nonfinite_err;
                }
                for (int p = 0; p < 3; ++p)
                    for (size_t i = live_n; i < hpp; ++i)
                        canary_err += (hHp_g[static_cast<size_t>(p) * hpp + i] != CANARY_U16);
                ++checks;
                if (diffs != 0 || canary_err != 0 || nonfinite_err != 0 || !any_live_written) {
                    ++fails;
                    std::fprintf(stderr, "FAIL GU [%s] fmt=%d ne=%d diffs=%d canary=%d nonfin=%d live=%d\n",
                                 tag, F, ne_loc, diffs, canary_err, nonfinite_err, (int)any_live_written);
                }
                if (mix_digest) digest = fnv1a_u64(hHp_g.data(), hHp_g.size() * sizeof(uint16_t), digest);
            };

            auto verify_dn_case = [&]<int F>(const char *tag, const uint8_t *dW, size_t es, int ne_loc,
                                             const DevRouting &rt_ref, int tl_ref,
                                             const DevRouting &rt_cand, int tl_cand,
                                             bool one_mode, bool mix_digest) {
                const size_t w_b = static_cast<size_t>(ne_loc) * es;
                const int live_slots = rt_cand.K;
                const size_t nm = static_cast<size_t>(live_slots) * static_cast<size_t>(ldy_pad);
                upload_chunked(d.q, dY_ref, hY_can.data(), nm);
                upload_chunked(d.q, dY_got, hY_can.data(), nm);
                const xm::ActOp aop{nullptr, 1.0f, 0.0f};
                xq::full_q<F, 8, 1>(d.q, dW, es, NFF_DIM, NFF_DIM, E_DIM, rt_ref.as_moe(), tl_ref,
                                    dP_dn, pp_dn, one_mode, nullptr, N_USED, aop, nullptr, 0, dY_ref, ldy_pad);
                d.q.wait_and_throw();

                xqs::SmallQSlmDnArgs da{};
                da.fmt = F; da.W = dW; da.estride = es; da.w_bytes = w_b; da.n_expert = ne_loc;
                da.cols = NFF_DIM; da.E = E_DIM; da.tiles = tl_cand; da.g = rt_cand.as_span();
                da.slots = rt_cand.slots; da.slots_cap = rt_cand.slots_cap;
                da.P = dP_dn; da.pp = pp_dn; da.p_cap = 3u * pp_dn; da.p_rows = p_rows; da.one = one_mode;
                da.Y = dY_got; da.ldy = ldy_pad; da.y_rows = live_slots; da.y_cap = y_tot;
                xqs::launch_dn(d.q, xqs::SmallQSlmDnPlan::make(da));
                d.q.wait_and_throw();

                download_sync(d.q, hY_r.data(), dY_ref, nm);
                download_sync(d.q, hY_g.data(), dY_got, nm);
                int diffs = 0, canary_err = 0, poison_err = 0, nonfinite_err = 0;
                for (int r = 0; r < live_slots; ++r) {
                    const bool owned = rt_cand.is_owned_orig[static_cast<size_t>(r)] != 0u;
                    for (int c = 0; c < ldy_pad; ++c) {
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(ldy_pad) + static_cast<size_t>(c);
                        const uint32_t br = std::bit_cast<uint32_t>(hY_r[idx]);
                        const uint32_t bg = std::bit_cast<uint32_t>(hY_g[idx]);
                        diffs += (br != bg);
                        if (owned && c < E_DIM) {
                            poison_err += (bg == POISON_F32 || br == POISON_F32);
                            nonfinite_err += (!std::isfinite(hY_g[idx]) || !std::isfinite(hY_r[idx]));
                        } else {
                            canary_err += (bg != POISON_F32);
                        }
                    }
                }
                ++checks;
                if (diffs != 0 || canary_err != 0 || poison_err != 0 || nonfinite_err != 0) {
                    ++fails;
                    std::fprintf(stderr, "FAIL DN [%s] fmt=%d ne=%d diffs=%d canary=%d poison=%d nonfin=%d\n",
                                 tag, F, ne_loc, diffs, canary_err, poison_err, nonfinite_err);
                }
                if (mix_digest) digest = fnv1a_u64(hY_g.data(), nm * sizeof(float), digest);
            };

            // (a) Standard multi-tile routing: M=2..8 x {1xB70 ne=128, TP=4 ne=32} x 5 formats (70 cases)
            for (int ne_loc : {128, 32}) {
                for (int M = 2; M <= 8; ++M) {
                    const DevRouting rt = make_routing(d, M, ne_loc, 0x52BE00ull + static_cast<uint64_t>(ne_loc * 17 + M));
                    const int tl = xqs::slm_max_tiles(rt.K, ne_loc);
                    const bool mix = (M == 8 && ne_loc == 128);
                    verify_gu_case.template operator()<xqs::F_Q5_K>("std", dW_q5k, es_q5k, ne_loc, rt, tl, rt, tl, false, (M & 1) != 0, (M & 2) ? 5.0f : 0.0f, mix);
                    verify_gu_case.template operator()<xqs::F_Q4_K>("std", dW_q4k, es_q4k, ne_loc, rt, tl, rt, tl, false, (M & 1) == 0, 5.0f, mix);
                    verify_gu_case.template operator()<xqs::F_IQ4_XS>("std", dW_iq4xs, es_iq4xs, ne_loc, rt, tl, rt, tl, false, true, 0.0f, mix);
                    verify_dn_case.template operator()<xqs::F_Q5_0>("std", dW_q50, es_q50, ne_loc, rt, tl, rt, tl, false, mix);
                    verify_dn_case.template operator()<xqs::F_IQ4_NL>("std", dW_iq4nl, es_iq4nl, ne_loc, rt, tl, rt, tl, false, mix);
                }
            }

            // (b) Two-pass overflow safety on GPU: single tile of cnt in {9, 12, 16} vs two split <=8-row XFullQ tiles (15 cases)
            for (int cnt : {9, 12, 16}) {
                std::vector<int32_t> sl(static_cast<size_t>(cnt));
                for (int i = 0; i < cnt; ++i) sl[static_cast<size_t>(i)] = (cnt - 1) - i;
                const DevRouting rt_cand = make_custom_routing(d, {5}, {0}, {cnt}, sl, cnt);
                const DevRouting rt_ref = make_custom_routing(d, {5, 5}, {0, 8}, {8, cnt - 8}, sl, cnt);
                verify_gu_case.template operator()<xqs::F_Q5_K>("2pass", dW_q5k, es_q5k, 128, rt_ref, 2, rt_cand, 1, false, true, 5.0f, cnt == 16);
                verify_gu_case.template operator()<xqs::F_Q4_K>("2pass", dW_q4k, es_q4k, 128, rt_ref, 2, rt_cand, 1, false, false, 0.0f, false);
                verify_gu_case.template operator()<xqs::F_IQ4_XS>("2pass", dW_iq4xs, es_iq4xs, 128, rt_ref, 2, rt_cand, 1, false, true, 5.0f, false);
                verify_dn_case.template operator()<xqs::F_Q5_0>("2pass", dW_q50, es_q50, 128, rt_ref, 2, rt_cand, 1, false, cnt == 16);
                verify_dn_case.template operator()<xqs::F_IQ4_NL>("2pass", dW_iq4nl, es_iq4nl, 128, rt_ref, 2, rt_cand, 1, false, false);
            }

            // (c) Single-token row-0 broadcast (one = true, 8 tiles of cnt = 1) x 5 formats (5 cases)
            {
                const DevRouting rt_one = make_custom_routing(
                    d, {3, 11, 19, 27, 41, 63, 95, 121}, {0, 1, 2, 3, 4, 5, 6, 7},
                    {1, 1, 1, 1, 1, 1, 1, 1}, {0, 1, 2, 3, 4, 5, 6, 7}, 8);
                verify_gu_case.template operator()<xqs::F_Q5_K>("one1", dW_q5k, es_q5k, 128, rt_one, 8, rt_one, 8, true, true, 5.0f, true);
                verify_gu_case.template operator()<xqs::F_Q4_K>("one1", dW_q4k, es_q4k, 128, rt_one, 8, rt_one, 8, true, true, 5.0f, false);
                verify_gu_case.template operator()<xqs::F_IQ4_XS>("one1", dW_iq4xs, es_iq4xs, 128, rt_one, 8, rt_one, 8, true, false, 0.0f, false);
                verify_dn_case.template operator()<xqs::F_Q5_0>("one1", dW_q50, es_q50, 128, rt_one, 8, rt_one, 8, true, true);
                verify_dn_case.template operator()<xqs::F_IQ4_NL>("one1", dW_iq4nl, es_iq4nl, 128, rt_one, 8, rt_one, 8, true, false);
            }

            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - fails, checks, fails, (unsigned long long)digest);
            if (fails > 0) return 1;
        } else {
            std::printf("EXACT: SKIPPED (BENCH_EXACT=0)\n");
        }

        // 4. Honest 16-round cold-bank (182-456 MiB/format) monotonic-cursor 4L-scaled (layers 20-23) paired ABBA
        //    Layers 20-23 exact mix: GU = 2 x Q5_K + 1 x Q4_K + 1 x IQ4_XS; DN = 3 x Q5_0 + 1 x IQ4_NL.
        //    Uses NROT = 5 (coprime to 4 launches/sweep and nbanks in {1, 2, 4}) with independent monotonic cursors
        //    for routing index and cold bank offset so every sweep shifts both routing and bank pairing.
        //    TP=4 reports BOTH pure kernel speedup (equal tl=36 vs tl=36) and combined speedup (tl=36 vs prod K=64).
        if (run_speed) {
            struct Case { const char *name; int ne_loc; int M; int inc_tl_override; };
            const std::vector<Case> cases = {
                {"1xB70_M2",  128, 2, 0},
                {"1xB70_M4",  128, 4, 0},
                {"1xB70_M5",  128, 5, 0},
                {"1xB70_M8",  128, 8, 0},
                {"TP2_M8",     64, 8, 0},
                {"TP4_M8_eq",  32, 8, 36}, // pure kernel speedup at equal tl=36 vs tl=36
                {"TP4_M8_cb",  32, 8, 64}, // combined speedup: tl=36 vs production incumbent K=64
            };

            std::printf("\n=== 4L-Scaled Paired ABBA Timing (Layers 20-23: 2xQ5_K+Q4_K+IQ4_XS / 3xQ5_0+IQ4_NL, %d rounds) ===\n", rounds);
            std::printf("%-10s %5s | %7s %7s %7s %7s | %7s %7s %7s %7s | %7s\n",
                        "Case", "tl", "GU_Inc", "GU_Slm", "GU_d_ms", "GU_Win",
                        "DN_Inc", "DN_Slm", "DN_d_ms", "DN_Win", "Tot_d");

            for (const auto &sc : cases) {
                constexpr int NROT = 5; // coprime to 4 launches/sweep and nbanks in {1, 2, 4}
                std::vector<DevRouting> rts;
                rts.reserve(NROT);
                for (int i = 0; i < NROT; ++i)
                    rts.push_back(make_routing(d, sc.M, sc.ne_loc, 0x52BF00ull + static_cast<uint64_t>(sc.ne_loc * 97 + sc.M * 13 + i)));

                const int tl = xqs::slm_max_tiles(sc.M * N_USED, sc.ne_loc);
                const int inc_tl = (sc.inc_tl_override > 0) ? sc.inc_tl_override : (sc.M * N_USED);
                const xm::ActOp aop_gu{dEsc, 1.0f, 5.0f};
                const xm::ActOp aop_dn{nullptr, 1.0f, 0.0f};

                const int nbanks = NE_BANK / sc.ne_loc; // 1 for 1xB70 (128e), 2 for TP=2 (64e), 4 for TP=4 (32e)
                const int ncombo = NROT * nbanks;
                // Prebuild all (routing x cold bank) plans BEFORE the timed ABBA loop!
                std::vector<xqs::SmallQSlmGuPlan> p_q5k, p_q4k, p_iq4xs;
                std::vector<xqs::SmallQSlmDnPlan> p_q50, p_iq4nl;
                std::vector<size_t> rt_idx_of, bank_idx_of;
                p_q5k.reserve(static_cast<size_t>(ncombo));
                p_q4k.reserve(static_cast<size_t>(ncombo));
                p_iq4xs.reserve(static_cast<size_t>(ncombo));
                p_q50.reserve(static_cast<size_t>(ncombo));
                p_iq4nl.reserve(static_cast<size_t>(ncombo));
                for (int c = 0; c < ncombo; ++c) {
                    const size_t ri = static_cast<size_t>(c % NROT);
                    const size_t bi = static_cast<size_t>(c % nbanks);
                    rt_idx_of.push_back(ri);
                    bank_idx_of.push_back(bi);
                    auto mk_gu = [&](int fmt, const uint8_t *dW, size_t es) {
                        const uint8_t *wb = dW + bi * static_cast<size_t>(sc.ne_loc) * es;
                        xqs::SmallQSlmGuArgs ga{};
                        ga.fmt = fmt; ga.W = wb; ga.estride = es; ga.w_bytes = static_cast<size_t>(sc.ne_loc) * es;
                        ga.n_expert = sc.ne_loc; ga.cols = E_DIM; ga.nff = NFF_DIM; ga.tiles = tl;
                        ga.g = rts[ri].as_span();
                        ga.slots = rts[ri].slots; ga.slots_cap = rts[ri].slots_cap;
                        ga.P = dP_gu; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = p_rows; ga.one = false;
                        ga.X = xqs::is_kq_fmt(fmt) ? dX_sum : nullptr;
                        ga.x_cap = xqs::is_kq_fmt(fmt) ? (8u * static_cast<size_t>(E_DIM / 32)) : 0u;
                        ga.x_rows = xqs::is_kq_fmt(fmt) ? 8 : 0; ga.xdiv = xqs::is_kq_fmt(fmt) ? N_USED : 0;
                        ga.escale = dEsc; ga.escale_cap = static_cast<size_t>(NE_BANK);
                        ga.beta = 1.0f; ga.lb = 5.0f;
                        ga.Hp = dHp_got; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = sc.M * N_USED;
                        return xqs::SmallQSlmGuPlan::make(ga);
                    };
                    auto mk_dn = [&](int fmt, const uint8_t *dW, size_t es) {
                        const uint8_t *wb = dW + bi * static_cast<size_t>(sc.ne_loc) * es;
                        xqs::SmallQSlmDnArgs da{};
                        da.fmt = fmt; da.W = wb; da.estride = es; da.w_bytes = static_cast<size_t>(sc.ne_loc) * es;
                        da.n_expert = sc.ne_loc; da.cols = NFF_DIM; da.E = E_DIM; da.tiles = tl;
                        da.g = rts[ri].as_span();
                        da.slots = rts[ri].slots; da.slots_cap = rts[ri].slots_cap;
                        da.P = dP_dn; da.pp = pp_dn; da.p_cap = 3u * pp_dn; da.p_rows = p_rows; da.one = false;
                        da.Y = dY_got; da.ldy = E_DIM; da.y_rows = sc.M * N_USED; da.y_cap = y_tot;
                        return xqs::SmallQSlmDnPlan::make(da);
                    };
                    p_q5k.push_back(mk_gu(xqs::F_Q5_K, dW_q5k, es_q5k));
                    p_q4k.push_back(mk_gu(xqs::F_Q4_K, dW_q4k, es_q4k));
                    p_iq4xs.push_back(mk_gu(xqs::F_IQ4_XS, dW_iq4xs, es_iq4xs));
                    p_q50.push_back(mk_dn(xqs::F_Q5_0, dW_q50, es_q50));
                    p_iq4nl.push_back(mk_dn(xqs::F_IQ4_NL, dW_iq4nl, es_iq4nl));
                }

                // 1 sample = 4 full 4L sweeps advancing a monotonic coprime cursor across all (NROT x nbanks) combos,
                // reported as ms per 4-layer (layers 20-23) step!
                constexpr int SWEEPS = 4;
                size_t cur_gu = 0, cur_dn = 0;
                auto run_gu_inc = [&]() {
                    const double t0 = now_s();
                    for (int s = 0; s < SWEEPS; ++s) {
                        const size_t c0 = (cur_gu++) % static_cast<size_t>(ncombo);
                        const size_t c1 = (cur_gu++) % static_cast<size_t>(ncombo);
                        const size_t c2 = (cur_gu++) % static_cast<size_t>(ncombo);
                        const size_t c3 = (cur_gu++) % static_cast<size_t>(ncombo);
                        xq::full_q<xq::F_Q5_K, 8, 0>(d.q, dW_q5k + bank_idx_of[c0] * sc.ne_loc * es_q5k, es_q5k, E_DIM, NFF_DIM, 2 * NFF_DIM, rts[rt_idx_of[c0]].as_moe(), inc_tl, dP_gu, pp_gu, false, dX_sum, N_USED, aop_gu, dHp_ref, hpp, nullptr, 0);
                        xq::full_q<xq::F_Q5_K, 8, 0>(d.q, dW_q5k + bank_idx_of[c1] * sc.ne_loc * es_q5k, es_q5k, E_DIM, NFF_DIM, 2 * NFF_DIM, rts[rt_idx_of[c1]].as_moe(), inc_tl, dP_gu, pp_gu, false, dX_sum, N_USED, aop_gu, dHp_ref, hpp, nullptr, 0);
                        xq::full_q<xq::F_Q4_K, 8, 0>(d.q, dW_q4k + bank_idx_of[c2] * sc.ne_loc * es_q4k, es_q4k, E_DIM, NFF_DIM, 2 * NFF_DIM, rts[rt_idx_of[c2]].as_moe(), inc_tl, dP_gu, pp_gu, false, dX_sum, N_USED, aop_gu, dHp_ref, hpp, nullptr, 0);
                        xq::full_q<xq::F_IQ4_XS, 8, 0>(d.q, dW_iq4xs + bank_idx_of[c3] * sc.ne_loc * es_iq4xs, es_iq4xs, E_DIM, NFF_DIM, 2 * NFF_DIM, rts[rt_idx_of[c3]].as_moe(), inc_tl, dP_gu, pp_gu, false, nullptr, N_USED, aop_gu, dHp_ref, hpp, nullptr, 0);
                    }
                    d.q.wait_and_throw();
                    ++cur_gu; // total advance 17 per sample: coprime to ncombo in {5, 10, 20}
                    return (now_s() - t0) * 1e3 / static_cast<double>(SWEEPS);
                };
                auto run_gu_slm = [&]() {
                    const double t0 = now_s();
                    for (int s = 0; s < SWEEPS; ++s) {
                        const size_t c0 = (cur_gu++) % static_cast<size_t>(ncombo);
                        const size_t c1 = (cur_gu++) % static_cast<size_t>(ncombo);
                        const size_t c2 = (cur_gu++) % static_cast<size_t>(ncombo);
                        const size_t c3 = (cur_gu++) % static_cast<size_t>(ncombo);
                        xqs::launch_gu_fmt<xqs::F_Q5_K>(d.q, p_q5k[c0]);
                        xqs::launch_gu_fmt<xqs::F_Q5_K>(d.q, p_q5k[c1]);
                        xqs::launch_gu_fmt<xqs::F_Q4_K>(d.q, p_q4k[c2]);
                        xqs::launch_gu_fmt<xqs::F_IQ4_XS>(d.q, p_iq4xs[c3]);
                    }
                    d.q.wait_and_throw();
                    ++cur_gu;
                    return (now_s() - t0) * 1e3 / static_cast<double>(SWEEPS);
                };
                auto run_dn_inc = [&]() {
                    const double t0 = now_s();
                    for (int s = 0; s < SWEEPS; ++s) {
                        const size_t c0 = (cur_dn++) % static_cast<size_t>(ncombo);
                        const size_t c1 = (cur_dn++) % static_cast<size_t>(ncombo);
                        const size_t c2 = (cur_dn++) % static_cast<size_t>(ncombo);
                        const size_t c3 = (cur_dn++) % static_cast<size_t>(ncombo);
                        xq::full_q<xq::F_Q5_0, 8, 1>(d.q, dW_q50 + bank_idx_of[c0] * sc.ne_loc * es_q50, es_q50, NFF_DIM, NFF_DIM, E_DIM, rts[rt_idx_of[c0]].as_moe(), inc_tl, dP_dn, pp_dn, false, nullptr, N_USED, aop_dn, nullptr, 0, dY_ref, E_DIM);
                        xq::full_q<xq::F_Q5_0, 8, 1>(d.q, dW_q50 + bank_idx_of[c1] * sc.ne_loc * es_q50, es_q50, NFF_DIM, NFF_DIM, E_DIM, rts[rt_idx_of[c1]].as_moe(), inc_tl, dP_dn, pp_dn, false, nullptr, N_USED, aop_dn, nullptr, 0, dY_ref, E_DIM);
                        xq::full_q<xq::F_Q5_0, 8, 1>(d.q, dW_q50 + bank_idx_of[c2] * sc.ne_loc * es_q50, es_q50, NFF_DIM, NFF_DIM, E_DIM, rts[rt_idx_of[c2]].as_moe(), inc_tl, dP_dn, pp_dn, false, nullptr, N_USED, aop_dn, nullptr, 0, dY_ref, E_DIM);
                        xq::full_q<xq::F_IQ4_NL, 8, 1>(d.q, dW_iq4nl + bank_idx_of[c3] * sc.ne_loc * es_iq4nl, es_iq4nl, NFF_DIM, NFF_DIM, E_DIM, rts[rt_idx_of[c3]].as_moe(), inc_tl, dP_dn, pp_dn, false, nullptr, N_USED, aop_dn, nullptr, 0, dY_ref, E_DIM);
                    }
                    d.q.wait_and_throw();
                    ++cur_dn;
                    return (now_s() - t0) * 1e3 / static_cast<double>(SWEEPS);
                };
                auto run_dn_slm = [&]() {
                    const double t0 = now_s();
                    for (int s = 0; s < SWEEPS; ++s) {
                        const size_t c0 = (cur_dn++) % static_cast<size_t>(ncombo);
                        const size_t c1 = (cur_dn++) % static_cast<size_t>(ncombo);
                        const size_t c2 = (cur_dn++) % static_cast<size_t>(ncombo);
                        const size_t c3 = (cur_dn++) % static_cast<size_t>(ncombo);
                        xqs::launch_dn_fmt<xqs::F_Q5_0>(d.q, p_q50[c0]);
                        xqs::launch_dn_fmt<xqs::F_Q5_0>(d.q, p_q50[c1]);
                        xqs::launch_dn_fmt<xqs::F_Q5_0>(d.q, p_q50[c2]);
                        xqs::launch_dn_fmt<xqs::F_IQ4_NL>(d.q, p_iq4nl[c3]);
                    }
                    d.q.wait_and_throw();
                    ++cur_dn;
                    return (now_s() - t0) * 1e3 / static_cast<double>(SWEEPS);
                };

                // Warmup
                (void)run_gu_inc(); (void)run_gu_slm(); (void)run_dn_inc(); (void)run_dn_slm();

                std::vector<double> vgi, vgs, vgd, vdi, vds, vdd;
                int wgu = 0, wdn = 0;
                for (int r = 0; r < rounds; ++r) {
                    const double a1 = run_gu_inc(), b1 = run_gu_slm(), b2 = run_gu_slm(), a2 = run_gu_inc();
                    const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
                    vgi.push_back(ma); vgs.push_back(mb); vgd.push_back(ma - mb);
                    if (mb < ma) ++wgu;

                    const double c1 = run_dn_inc(), d1 = run_dn_slm(), d2 = run_dn_slm(), c2 = run_dn_inc();
                    const double mc = 0.5 * (c1 + c2), md = 0.5 * (d1 + d2);
                    vdi.push_back(mc); vds.push_back(md); vdd.push_back(mc - md);
                    if (md < mc) ++wdn;
                }
                const double mgi = median_val(vgi), mgs = median_val(vgs), mgd = median_val(vgd);
                const double mdi = median_val(vdi), mds = median_val(vds), mdd = median_val(vdd);
                char tl_lbl[16];
                std::snprintf(tl_lbl, sizeof(tl_lbl), "%d/%d", inc_tl, tl);
                std::printf("%-10s %5s | %7.3f %7.3f %+7.3f %3d/%-3d | %7.3f %7.3f %+7.3f %3d/%-3d | %+7.3f\n",
                            sc.name, tl_lbl, mgi, mgs, mgd, wgu, rounds, mdi, mds, mdd, wdn, rounds, mgd + mdd);
            }
        } else {
            std::printf("SPEED: SKIPPED (BENCH_SPEED=0)\n");
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_xmx_q_slm error: %s\n", e.what());
        return 1;
    }
}
