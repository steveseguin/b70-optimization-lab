// bench_nvsp_slm.cpp: Standalone Tier-1 GPU exactness, strict 0-spill verification, and 16-round rotated-buffer
// paired-ABBA microbenchmark for Win #50A (src/xmx_nvfp4_slm.hpp: XSmall3SlmGu & XSmall3SlmDn).
// Named bench_nvsp_slm.cpp so scripts/build.sh never shadows tools/benches/bench_xsmall3_slm.cpp.
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_nvsp_slm.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_nvsp_slm.cpp
//
// Usage (after AOT build):
//   bench_nvsp_slm [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16 BENCH_BANKS=4

#include "../src/xmx_nvfp4_slm.hpp"
#include "../src/xmx_moe_fold_opt.hpp"
#include "../src/ffn_tail_reuse_par.hpp"
#include "../src/moe_route_group_opt.hpp"
#include "../src/tp2_moe.hpp"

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
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ink;
using nvsp::Arm;
using nvsp::Cert;
using nvsp::CertView;
using nvsp::Geo;

namespace {

constexpr int E = 2304;
constexpr int NFF = 1152;
constexpr int NU = 8;
constexpr int NE_FULL = 128;
constexpr int MMAX = 8;
constexpr int KMAX = MMAX * NU;             // 64
constexpr int P_ROWS = KMAX + 8;            // 72
constexpr int NSEG_GU = nvsp::SLM_GU_NSEG;  // 9
constexpr int NSEG_DN = nvsp::SLM_DN_NSEG;  // 5
constexpr int LAYERS_44 = 44;
constexpr int CONV_OFF = 2 * 512 + E;       // matches Inkling-2-Mini 2*kd + E offset
constexpr int CONV_TOT = (CONV_OFF + E) * 3;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u; // <= 32 MiB safe chunked upload
constexpr uint32_t POISON_F32 = 0x7fc0deadU;
constexpr uint16_t CANARY_U16 = 0xA55Au;

// RAII drain guard ensuring no queued memcpy can reference a destroyed host buffer on exception unwind.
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
        throw std::invalid_argument(std::string(what) + "='" + s + "': expected integer in [" +
                                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return (int)v;
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    if (!v) return def;
    return parse_strict_int(name, v, lo, hi);
}

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Safe chunked upload with per-chunk wait_and_throw() so host memory is never left referenced on exception.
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

// Strict runtime resource query: returns {private_bytes, spill_bytes}, or std::nullopt on unsupported aspect or exception.
template <class KN>
std::optional<std::pair<size_t, size_t>> query_kernel_spill(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("R. %-28s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-28s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::printf("R. %-28s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

// Exact ascending FP32 fold of incumbent XSmall3S<1> S buffer into raw flat Y_ref[orig_slot][E] (leaves unmapped slots untouched).
struct FoldDnSegRefK {
    const float *S;
    const int32_t *sloc;
    float *Y;
    int K;
    void operator()(sycl::id<2> id) const {
        const int s = (int)id[0];
        const int c = (int)id[1];
        if (s >= K || c >= E) return;
        const int loc = sloc[s];
        if (loc < 0) return;
        const int tl = loc >> 4;
        const int r = loc & 15;
        float acc = 0.0f;
        for (int g = 0; g < NSEG_DN; ++g) {
            acc = acc + S[((size_t)(tl * NSEG_DN + g) * (size_t)MMAX + (size_t)r) * (size_t)E + (size_t)c];
        }
        Y[(size_t)s * (size_t)E + (size_t)c] = acc;
    }
};

// Fill synthetic NVFP4 incumbent-tile weights on host (realistic clustered scales exercising all SEP_PACK widths)
void fill_tile_weights_host(std::vector<uint8_t> &buf, const Geo &geo, uint64_t seed) {
    buf.assign(geo.tensor_bytes, 0u);
    std::mt19937_64 rng(seed);
    for (int e = 0; e < geo.ne; ++e) {
        uint8_t *te = buf.data() + (size_t)e * geo.estride;
        for (int b = 0; b < geo.nblk; ++b) {
            uint8_t *tb = te + (size_t)b * (size_t)geo.steps * (size_t)nvsp::TB;
            for (int g = 0; g < geo.ngroups; ++g) {
                const uint32_t base_sc = 50u + (uint32_t)((e * 7 + b * 3 + g * 5) % 26);
                const uint32_t spread = (b == 0 && g == 0) ? 96u
                                      : (g % 5 == 0) ? 0u
                                      : (g % 5 == 1) ? 8u
                                      : (g % 5 == 2) ? 14u
                                      : (g % 5 == 3) ? 24u
                                                     : 42u;
                const int k0 = g * nvsp::SEG, ns = nvsp::imin(nvsp::SEG, geo.steps - k0);
                for (int kk = 0; kk < ns; ++kk) {
                    const int k = k0 + kk;
                    const int s = k & 3;
                    uint8_t *pb = tb + (size_t)(k - s) * (size_t)nvsp::TB;
                    for (int r = 0; r < 16; ++r) {
                        const uint64_t cw = rng();
                        std::memcpy(pb + (size_t)128u * (size_t)s + (size_t)r * 8u, &cw, 8);
                        const uint32_t sc = std::min<uint32_t>(254u, base_sc + (spread ? (uint32_t)(rng() % (spread + 1u)) : 0u));
                        pb[512u + (size_t)r * 4u + (size_t)s] = (uint8_t)sc;
                    }
                }
            }
        }
    }
}

enum RouteKind : int {
    RK_UNIFORM = 0,     // 1xB70 uniform routing over 128 experts
    RK_SKEWED = 1,      // 1xB70 realistic skewed DFlash2 routing (~23-32 tiles at M=8)
    RK_SINGLE_HOT = 2,  // 1xB70 single-hot expert (cnt == M up to 8!) + diverse rest
    RK_TP2_SPARSE = 3,  // 2xB70 TP=2 local [0, 64) sparse routing
    RK_TP4_SPARSE = 4,  // 4xB70 TP=4 local [0, 32) sparse routing
};

const char *route_name(int rk) {
    switch (rk) {
    case RK_UNIFORM: return "uniform";
    case RK_SKEWED: return "skewed";
    case RK_SINGLE_HOT: return "single_hot";
    case RK_TP2_SPARSE: return "tp2_sparse";
    case RK_TP4_SPARSE: return "tp4_sparse";
    }
    return "?";
}

struct RouteMeta {
    int M = 0;
    int K = 0;
    int ne_local = NE_FULL;
    int ntiles = 0;
    int k_live = 0;
    bool sparse = false;
    std::vector<int32_t> eids;     // [K]
    std::vector<float> wts;        // [K]
    std::vector<int32_t> tile_exp; // [KMAX]
    std::vector<int32_t> tile_s0;  // [KMAX]
    std::vector<int32_t> tile_n;   // [KMAX]
    std::vector<int32_t> slots;    // [KMAX] sorted pos -> orig slot
    std::vector<int32_t> sloc;     // [KMAX] orig slot -> (tile<<4)|r or -1
};

// Build valid MoeGroups metadata (guaranteed distinct top-8 experts per token, tile_n in 1..8)
RouteMeta build_route(int M, int rk, uint64_t seed) {
    RouteMeta rm;
    rm.M = M;
    rm.K = M * NU;
    rm.sparse = (rk == RK_TP2_SPARSE || rk == RK_TP4_SPARSE);
    rm.ne_local = (rk == RK_TP4_SPARSE) ? 32 : (rk == RK_TP2_SPARSE ? 64 : NE_FULL);
    rm.eids.assign((size_t)rm.K, 0);
    rm.wts.assign((size_t)rm.K, 0.0f);
    rm.tile_exp.assign(KMAX, 0);
    rm.tile_s0.assign(KMAX, 0);
    rm.tile_n.assign(KMAX, 0);
    rm.slots.assign(KMAX, 0);
    rm.sloc.assign(KMAX, -1);

    std::mt19937_64 rng(seed);
    for (int t = 0; t < M; ++t) {
        std::array<bool, NE_FULL> used{};
        int picked = 0;
        if (rk == RK_SINGLE_HOT) {
            for (int hot = 0; hot < 3; ++hot) {
                rm.eids[(size_t)(t * NU + picked)] = hot;
                used[(size_t)hot] = true;
                ++picked;
            }
        }
        while (picked < NU) {
            int e = 0;
            if (rk == RK_SKEWED) {
                const int pool = (rng() % 100 < 72) ? 24 : NE_FULL;
                e = (int)(rng() % (uint64_t)pool);
            } else if (rk == RK_TP2_SPARSE || rk == RK_TP4_SPARSE) {
                const int pool = (rng() % 100 < 50) ? 48 : NE_FULL;
                e = (int)(rng() % (uint64_t)pool);
            } else {
                e = (int)(rng() % (uint64_t)NE_FULL);
            }
            if (!used[(size_t)e]) {
                used[(size_t)e] = true;
                rm.eids[(size_t)(t * NU + picked)] = e;
                ++picked;
            }
        }
        float wsum = 0.0f;
        for (int k = 0; k < NU; ++k) {
            const float w = 0.05f + 0.02f * (float)((t * 5 + k * 3 + 1) % 11);
            rm.wts[(size_t)(t * NU + k)] = w;
            wsum += w;
        }
        for (int k = 0; k < NU; ++k) rm.wts[(size_t)(t * NU + k)] /= wsum;
    }

    std::vector<std::vector<int32_t>> buckets((size_t)rm.ne_local);
    for (int s = 0; s < rm.K; ++s) {
        const int e = rm.eids[(size_t)s];
        if (e < rm.ne_local) buckets[(size_t)e].push_back(s);
    }
    int nt = 0, pos = 0;
    for (int e = 0; e < rm.ne_local; ++e) {
        const auto &b = buckets[(size_t)e];
        if (b.empty()) continue;
        rm.tile_exp[(size_t)nt] = e;
        rm.tile_s0[(size_t)nt] = pos;
        rm.tile_n[(size_t)nt] = (int)b.size();
        for (int r = 0; r < (int)b.size(); ++r) {
            const int32_t os = b[(size_t)r];
            rm.slots[(size_t)(pos + r)] = os;
            rm.sloc[(size_t)os] = (nt << 4) | r;
        }
        pos += (int)b.size();
        ++nt;
    }
    rm.ntiles = nt;
    rm.k_live = pos;
    return rm;
}

Cert make_packed_bank_dev(Device &d, uint8_t *&dev_W, int rows, int cols, int ne, uint64_t seed) {
    Geo geo{};
    const size_t estride = (size_t)(rows / 16) * (size_t)(cols / 16) * (size_t)nvsp::TB;
    if (const char *err = Geo::make(rows, cols, ne, estride, geo))
        throw std::runtime_error(std::string("Geo::make: ") + err);
    dev_W = d.alloc<uint8_t>(geo.tensor_bytes);
    std::vector<uint8_t> hbuf;
    fill_tile_weights_host(hbuf, geo, seed);
    upload_chunked(d.q, dev_W, hbuf.data(), geo.tensor_bytes);

    uint8_t *tmp = d.alloc<uint8_t>(geo.estride);
    const size_t scratch_u32 = (size_t)geo.ne * (size_t)geo.nblk * (size_t)geo.ngroups + 2u;
    uint32_t *scratch = d.alloc<uint32_t>(scratch_u32);
    Cert c = nvsp::pack_tensor(d.q, dev_W, geo, Arm::SEP_PACK, tmp, geo.estride, scratch, scratch_u32);
    d.release(scratch);
    d.release(tmp);
    if (!c.ok) throw std::runtime_error("pack_tensor SEP_PACK failed: " + c.why);
    return c;
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_nvsp_slm [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 64) : 0;
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        if (!run_exact && !run_speed)
            throw std::invalid_argument("BENCH_EXACT=0 and BENCH_SPEED=0: at least one stage must be enabled");
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 256);
        const int nbanks = env_strict_int("BENCH_BANKS", 4, 1, 8);

        Device d(card);
        std::printf("[bench_nvsp_slm] card=%d (%s) mode=%s banks=%d rounds=%d\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    nbanks, rounds);

        // 1. Strict runtime resource check: fail hard unless BOTH candidates explicitly confirm 0 B private AND 0 B spill
        const auto sp_gu = query_kernel_spill<nvsp::XSmall3SlmGu<nvsp::IU_DEF>>(d, "XSmall3SlmGu");
        const auto sp_dn = query_kernel_spill<nvsp::XSmall3SlmDn<nvsp::IU_DEF>>(d, "XSmall3SlmDn");
        (void)query_kernel_spill<nvsp::XSmall3S<0, Arm::SEP_PACK>>(d, "XSmall3S<0,SEP_PACK>");
        (void)query_kernel_spill<nvsp::XSmall3S<1, Arm::SEP_PACK>>(d, "XSmall3S<1,SEP_PACK>");
        if (!sp_gu.has_value() || sp_gu->first != 0u || sp_gu->second != 0u ||
            !sp_dn.has_value() || sp_dn->first != 0u || sp_dn->second != 0u) {
            std::fprintf(stderr, "FAIL: candidate private/spill unverified or non-zero (gu=%s, dn=%s)\n",
                         sp_gu ? (std::to_string(sp_gu->first) + "/" + std::to_string(sp_gu->second)).c_str() : "UNSUPPORTED/ERR",
                         sp_dn ? (std::to_string(sp_dn->first) + "/" + std::to_string(sp_dn->second)).c_str() : "UNSUPPORTED/ERR");
            return 1;
        }

        // 2. Allocate & pack rotated SEP_PACK weight banks for ne=128 (1xB70), ne=64 (TP=2), ne=32 (TP=4)
        std::vector<uint8_t *> w_gu_128((size_t)nbanks, nullptr), w_dn_128((size_t)nbanks, nullptr);
        std::vector<Cert> c_gu_128((size_t)nbanks), c_dn_128((size_t)nbanks);
        std::vector<uint8_t *> w_gu_64((size_t)nbanks, nullptr), w_dn_64((size_t)nbanks, nullptr);
        std::vector<Cert> c_gu_64((size_t)nbanks), c_dn_64((size_t)nbanks);
        std::vector<uint8_t *> w_gu_32((size_t)nbanks, nullptr), w_dn_32((size_t)nbanks, nullptr);
        std::vector<Cert> c_gu_32((size_t)nbanks), c_dn_32((size_t)nbanks);
        for (int b = 0; b < nbanks; ++b) {
            c_gu_128[(size_t)b] = make_packed_bank_dev(d, w_gu_128[(size_t)b], 2 * NFF, E, NE_FULL, 0x1000u + (uint64_t)b * 2u);
            c_dn_128[(size_t)b] = make_packed_bank_dev(d, w_dn_128[(size_t)b], E, NFF, NE_FULL, 0x1001u + (uint64_t)b * 2u);
            c_gu_64[(size_t)b] = make_packed_bank_dev(d, w_gu_64[(size_t)b], 2 * NFF, E, 64, 0x2000u + (uint64_t)b * 2u);
            c_dn_64[(size_t)b] = make_packed_bank_dev(d, w_dn_64[(size_t)b], E, NFF, 64, 0x2001u + (uint64_t)b * 2u);
            c_gu_32[(size_t)b] = make_packed_bank_dev(d, w_gu_32[(size_t)b], 2 * NFF, E, 32, 0x3000u + (uint64_t)b * 2u);
            c_dn_32[(size_t)b] = make_packed_bank_dev(d, w_dn_32[(size_t)b], E, NFF, 32, 0x3001u + (uint64_t)b * 2u);
        }

        // 3. Shared workspace buffers (disjoint device allocations)
        const size_t pp_gu = (size_t)P_ROWS * (size_t)E;
        const size_t hpp = (size_t)P_ROWS * (size_t)NFF;
        const size_t xS_floats = (size_t)KMAX * (size_t)NSEG_GU * (size_t)MMAX * (size_t)(2 * NFF);
        const size_t yk_floats = (size_t)KMAX * (size_t)E;

        uint16_t *dP = d.alloc<uint16_t>(3u * pp_gu);
        uint16_t *dHp_ref = d.alloc<uint16_t>(3u * hpp);
        uint16_t *dHp_slm = d.alloc<uint16_t>(3u * hpp);
        float *dS = d.alloc<float>(xS_floats);
        float *dY_ref = d.alloc<float>(yk_floats);
        float *dY_slm = d.alloc<float>(yk_floats);
        float *dEscale_gu = d.alloc<float>(NE_FULL);
        float *dEscale_dn = d.alloc<float>(NE_FULL);

        int32_t *d_ntiles = d.alloc<int32_t>(1);
        int32_t *d_texp = d.alloc<int32_t>(KMAX);
        int32_t *d_ts0 = d.alloc<int32_t>(KMAX);
        int32_t *d_tn = d.alloc<int32_t>(KMAX);
        int32_t *d_slots = d.alloc<int32_t>(KMAX);
        int32_t *d_sloc = d.alloc<int32_t>(KMAX);
        int32_t *d_eids = d.alloc<int32_t>(KMAX);
        float *d_wts = d.alloc<float>(KMAX);

        float *d_st_in = d.alloc<float>(CONV_TOT);
        float *d_st_out_ref = d.alloc<float>(CONV_TOT);
        float *d_st_out_slm = d.alloc<float>(CONV_TOT);
        float *d_st_tok_ref = d.alloc<float>((size_t)(MMAX - 1) * (size_t)CONV_TOT);
        float *d_st_tok_slm = d.alloc<float>((size_t)(MMAX - 1) * (size_t)CONV_TOT);
        float *d_cw = d.alloc<float>((size_t)E * 4u);
        float *d_fi = d.alloc<float>((size_t)MMAX * (size_t)E);
        float *d_ffn_ref = d.alloc<float>((size_t)MMAX * (size_t)E);
        float *d_ffn_slm = d.alloc<float>((size_t)MMAX * (size_t)E);
        float *d_out_ref = d.alloc<float>((size_t)MMAX * (size_t)E);
        float *d_out_slm = d.alloc<float>((size_t)MMAX * (size_t)E);
        float *d_tp2_ref = d.alloc<float>((size_t)MMAX * (size_t)E);
        float *d_tp2_slm = d.alloc<float>((size_t)MMAX * (size_t)E);

        std::mt19937_64 rng(0x50A2026ull);
        std::normal_distribution<float> nd(0.0f, 0.8f);
        {
            std::vector<uint16_t> hP(3u * pp_gu, 0u);
            for (int r = 0; r < P_ROWS; ++r) {
                for (int c = 0; c < E; ++c) {
                    const float v = nd(rng) * ((rng() % 64u == 0u) ? 8.0f : 1.0f);
                    uint16_t a, b, cc;
                    nvsp::slm_split3_host(v, a, b, cc);
                    const size_t off = (size_t)r * (size_t)E + (size_t)c;
                    hP[off] = a; hP[pp_gu + off] = b; hP[2u * pp_gu + off] = cc;
                }
            }
            upload_chunked(d.q, dP, hP.data(), hP.size());

            std::vector<float> hes_gu(NE_FULL), hes_dn(NE_FULL), hst(CONV_TOT), hcw((size_t)E * 4u), hfi((size_t)MMAX * (size_t)E);
            for (int e = 0; e < NE_FULL; ++e) {
                hes_gu[(size_t)e] = 0.6f + 0.015f * (float)(e % 17);
                hes_dn[(size_t)e] = 0.7f + 0.012f * (float)(e % 13);
            }
            for (auto &v : hst) v = nd(rng) * 0.25f;
            for (auto &v : hcw) v = nd(rng) * 0.1f;
            for (auto &v : hfi) v = nd(rng);
            upload_chunked(d.q, dEscale_gu, hes_gu.data(), hes_gu.size());
            upload_chunked(d.q, dEscale_dn, hes_dn.data(), hes_dn.size());
            upload_chunked(d.q, d_st_in, hst.data(), hst.size());
            upload_chunked(d.q, d_cw, hcw.data(), hcw.size());
            upload_chunked(d.q, d_fi, hfi.data(), hfi.size());
        }

        auto upload_route = [&](const RouteMeta &rm) {
            QueueDrainGuard drain{d.q};
            d.q.memcpy(d_ntiles, &rm.ntiles, sizeof(int32_t));
            d.q.memcpy(d_texp, rm.tile_exp.data(), KMAX * sizeof(int32_t));
            d.q.memcpy(d_ts0, rm.tile_s0.data(), KMAX * sizeof(int32_t));
            d.q.memcpy(d_tn, rm.tile_n.data(), KMAX * sizeof(int32_t));
            d.q.memcpy(d_slots, rm.slots.data(), KMAX * sizeof(int32_t));
            d.q.memcpy(d_sloc, rm.sloc.data(), KMAX * sizeof(int32_t));
            d.q.memcpy(d_eids, rm.eids.data(), (size_t)rm.K * sizeof(int32_t));
            d.q.memcpy(d_wts, rm.wts.data(), (size_t)rm.K * sizeof(float));
            d.q.wait_and_throw();
        };

        // 4. Tier-1 GPU Bit-Exactness Matrix (incl. raw Y bits, inactive poison, TP2 ne=64, TP4 ne=32, one=true nonzero dst_off)
        if (run_exact) {
            int checks = 0, failures = 0;
            uint64_t exact_digest = 14695981039346656037ull;
            std::vector<uint16_t> hHp_ref(3u * hpp), hHp_slm(3u * hpp);
            std::vector<uint16_t> hCanary_u16(3u * hpp, CANARY_U16);
            std::vector<float> hPoison_y(yk_floats, std::bit_cast<float>(POISON_F32));
            std::vector<float> hY_ref(yk_floats), hY_slm(yk_floats);
            std::vector<float> h_ref((size_t)MMAX * (size_t)E), h_slm((size_t)MMAX * (size_t)E);
            std::vector<float> h_st_ref(CONV_TOT), h_st_slm(CONV_TOT);
            std::vector<float> h_stok_ref((size_t)(MMAX - 1) * (size_t)CONV_TOT), h_stok_slm((size_t)(MMAX - 1) * (size_t)CONV_TOT);

            const std::array<int, 5> exact_rks = {RK_UNIFORM, RK_SKEWED, RK_SINGLE_HOT, RK_TP2_SPARSE, RK_TP4_SPARSE};
            for (int M = 2; M <= 8; ++M) {
                for (int rk : exact_rks) {
                    const RouteMeta rm = build_route(M, rk, 0x7000u + (uint64_t)M * 16u + (uint64_t)rk);
                    upload_route(rm);
                    const Cert &cgu = (rk == RK_TP4_SPARSE) ? c_gu_32[0] : (rk == RK_TP2_SPARSE ? c_gu_64[0] : c_gu_128[0]);
                    const Cert &cdn = (rk == RK_TP4_SPARSE) ? c_dn_32[0] : (rk == RK_TP2_SPARSE ? c_dn_64[0] : c_dn_128[0]);
                    const CertView vgu = CertView::from(cgu);
                    const CertView vdn = CertView::from(cdn);
                    const int tl = std::min(rm.K, KMAX);

                    for (int use_es = 0; use_es <= 1; ++use_es) {
                        for (float lb : {0.0f, 4.0f}) {
                            upload_chunked(d.q, dHp_ref, hCanary_u16.data(), hCanary_u16.size());
                            upload_chunked(d.q, dHp_slm, hCanary_u16.data(), hCanary_u16.size());
                            const float *es_gu = use_es ? dEscale_gu : nullptr;
                            const float *es_dn = use_es ? dEscale_dn : nullptr;

                            // --- MODE=0 Incumbent: XSmall3S<0, SEP_PACK> + mfo::ROW_C2 ---
                            {
                                nvsp::Small3ViewArgs sa{};
                                sa.cert = vgu; sa.mode = 0; sa.cols = E; sa.nff = NFF; sa.ncol = 2 * NFF; sa.nrb = NFF / 16; sa.tiles = tl;
                                sa.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                                sa.P = dP; sa.pp = pp_gu; sa.p_cap = 3u * pp_gu; sa.p_rows = P_ROWS; sa.one = false;
                                sa.S = dS; sa.s_cap = xS_floats;
                                nvsp::launch_small3<Arm::SEP_PACK, 0>(d.q, nvsp::Small3Plan::make(sa));

                                mfo::FoldInput fi{};
                                fi.ntiles = d_ntiles; fi.tile_exp = d_texp; fi.tile_s0 = d_ts0; fi.tile_n = d_tn;
                                fi.slots = d_slots; fi.sloc = d_sloc; fi.S = dS; fi.escale = es_gu; fi.Hp = dHp_ref;
                                fi.K = rm.K; fi.tiles = tl; fi.nseg = NSEG_GU; fi.mmax = MMAX; fi.nff = NFF; fi.n_expert = rm.ne_local;
                                fi.hpp = hpp; fi.beta = 1.5f; fi.lb = lb;
                                fi.ntiles_i32 = 1; fi.tile_exp_i32 = KMAX; fi.tile_s0_i32 = KMAX; fi.tile_n_i32 = KMAX;
                                fi.slots_i32 = KMAX; fi.sloc_i32 = KMAX; fi.s_floats = xS_floats;
                                fi.escale_floats = use_es ? (size_t)rm.ne_local : 0u; fi.hp_u16 = 3u * hpp;
                                mfo::launch_arm<mfo::Arm::ROW_C2>(d.q, mfo::Plan::make(fi, mfo::Arm::ROW_C2));
                            }

                            // --- MODE=0 Candidate: XSmall3SlmGu ---
                            {
                                nvsp::Small3SlmGuViewArgs ga{};
                                ga.cert = vgu; ga.cols = E; ga.nff = NFF; ga.tiles = tl;
                                ga.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                                ga.P = dP; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = P_ROWS; ga.one = false;
                                ga.escale = es_gu; ga.escale_cap = use_es ? (size_t)rm.ne_local : 0u; ga.beta = 1.5f; ga.lb = lb;
                                ga.Hp = dHp_slm; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = P_ROWS;
                                nvsp::launch_small3_slm_gu(d.q, nvsp::Small3SlmGuPlan::make(ga));
                            }
                            d.q.wait_and_throw();

                            download_sync(d.q, hHp_ref.data(), dHp_ref, hHp_ref.size());
                            download_sync(d.q, hHp_slm.data(), dHp_slm, hHp_slm.size());

                            int gu_diffs = 0, canary_err = 0;
                            for (size_t i = 0; i < hHp_ref.size(); ++i) gu_diffs += (hHp_ref[i] != hHp_slm[i]);
                            for (int p = 0; p < 3; ++p)
                                for (int r = rm.k_live; r < P_ROWS; ++r)
                                    for (int c = 0; c < NFF; ++c)
                                        canary_err += (hHp_slm[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] != CANARY_U16);
                            ++checks;
                            if (gu_diffs != 0 || canary_err != 0) {
                                ++failures;
                                std::fprintf(stderr, "FAIL GU M=%d rk=%s es=%d lb=%.1f diffs=%d canary=%d\n",
                                             M, route_name(rk), use_es, lb, gu_diffs, canary_err);
                            }
                            exact_digest = fnv1a_u64(hHp_slm.data(), hHp_slm.size() * sizeof(uint16_t), exact_digest);

                            // --- MODE=1 Incumbent vs Candidate (+ RAW Y bit exactness & inactive-slot poison) ---
                            upload_chunked(d.q, dY_ref, hPoison_y.data(), hPoison_y.size());
                            upload_chunked(d.q, dY_slm, hPoison_y.data(), hPoison_y.size());
                            {
                                nvsp::Small3ViewArgs sa{};
                                sa.cert = vdn; sa.mode = 1; sa.cols = NFF; sa.nff = NFF; sa.ncol = E; sa.nrb = E / 32; sa.tiles = tl;
                                sa.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                                sa.P = dHp_ref; sa.pp = hpp; sa.p_cap = 3u * hpp; sa.p_rows = P_ROWS; sa.one = false;
                                sa.S = dS; sa.s_cap = xS_floats;
                                nvsp::launch_small3<Arm::SEP_PACK, 1>(d.q, nvsp::Small3Plan::make(sa));

                                d.q.parallel_for(sycl::range<2>((size_t)rm.K, (size_t)E),
                                                 FoldDnSegRefK{dS, d_sloc, dY_ref, rm.K});

                                nvsp::Small3SlmDnViewArgs da{};
                                da.cert = vdn; da.cols = NFF; da.E = E; da.tiles = tl;
                                da.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                                da.slots = d_slots; da.slots_cap = KMAX;
                                da.P = dHp_slm; da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = P_ROWS; da.one = false;
                                da.Y = dY_slm; da.ldy = E; da.y_rows = rm.K; da.y_cap = yk_floats;
                                nvsp::launch_small3_slm_dn(d.q, nvsp::Small3SlmDnPlan::make(da));
                            }
                            d.q.wait_and_throw();

                            // Verify raw Y slot bits (active slots match ascending S fold 0-ULP; inactive/tail slots keep POISON_F32)
                            download_sync(d.q, hY_ref.data(), dY_ref, yk_floats);
                            download_sync(d.q, hY_slm.data(), dY_slm, yk_floats);
                            int raw_y_diffs = 0, raw_y_poison = 0;
                            for (int s = 0; s < KMAX; ++s) {
                                const bool inactive = (s >= rm.K) || (rm.sloc[(size_t)s] < 0);
                                for (int c = 0; c < E; ++c) {
                                    const size_t idx = (size_t)s * (size_t)E + (size_t)c;
                                    const uint32_t br = std::bit_cast<uint32_t>(hY_ref[idx]);
                                    const uint32_t bs = std::bit_cast<uint32_t>(hY_slm[idx]);
                                    raw_y_diffs += (br != bs);
                                    if (inactive) raw_y_poison += (bs != POISON_F32);
                                }
                            }
                            ++checks;
                            if (raw_y_diffs != 0 || raw_y_poison != 0) {
                                ++failures;
                                std::fprintf(stderr, "FAIL RAW_Y M=%d rk=%s es=%d lb=%.1f diffs=%d poison=%d\n",
                                             M, route_name(rk), use_es, lb, raw_y_diffs, raw_y_poison);
                            }
                            exact_digest = fnv1a_u64(hY_slm.data(), yk_floats * sizeof(float), exact_digest);

                            // Consumer exactness: TP2/TP4 TP2LocalCombine vs 1xB70 ffn_tail_reuse / ftrp
                            if (rm.sparse) {
                                tp2m::CombineSpec cs_ref{};
                                cs_ref.segmented = true; cs_ref.y_src = dS; cs_ref.y_src_cap = xS_floats;
                                cs_ref.sloc = d_sloc; cs_ref.sloc_cap = KMAX; cs_ref.ids = d_eids; cs_ref.ids_cap = KMAX;
                                cs_ref.wts = d_wts; cs_ref.wts_cap = KMAX;
                                cs_ref.escale = es_dn; cs_ref.escale_cap = use_es ? (size_t)NE_FULL : 0u;
                                cs_ref.y_out = d_tp2_ref; cs_ref.y_out_cap = (size_t)MMAX * (size_t)E;
                                cs_ref.ntok = M; cs_ref.E = E; cs_ref.tiles = tl; cs_ref.nseg = NSEG_DN; cs_ref.mmax = MMAX;
                                tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs_ref));

                                tp2m::CombineSpec cs_slm = cs_ref;
                                cs_slm.segmented = false; cs_slm.y_src = dY_slm; cs_slm.y_src_cap = yk_floats;
                                cs_slm.y_out = d_tp2_slm; cs_slm.tiles = 0; cs_slm.nseg = 0; cs_slm.mmax = 0;
                                tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs_slm));
                                d.q.wait_and_throw();

                                const size_t nelem = (size_t)M * (size_t)E;
                                download_sync(d.q, h_ref.data(), d_tp2_ref, nelem);
                                download_sync(d.q, h_slm.data(), d_tp2_slm, nelem);
                                int dn_diffs = 0;
                                for (size_t i = 0; i < nelem; ++i)
                                    dn_diffs += (std::bit_cast<uint32_t>(h_ref[i]) != std::bit_cast<uint32_t>(h_slm[i]));
                                ++checks;
                                if (dn_diffs != 0) {
                                    ++failures;
                                    std::fprintf(stderr, "FAIL DN TP-Combine M=%d rk=%s es=%d lb=%.1f diffs=%d\n",
                                                 M, route_name(rk), use_es, lb, dn_diffs);
                                }
                                exact_digest = fnv1a_u64(h_slm.data(), nelem * sizeof(float), exact_digest);
                            } else {
                                const fz::YSeg yseg{dS, d_sloc, NSEG_DN, MMAX};
                                const float conv_sc = fz::conv_scale(false);
                                d.q.memset(d_st_out_ref, 0, CONV_TOT * sizeof(float));
                                d.q.memset(d_st_out_slm, 0, CONV_TOT * sizeof(float));
                                d.q.memset(d_st_tok_ref, 0, (size_t)(MMAX - 1) * (size_t)CONV_TOT * sizeof(float));
                                d.q.memset(d_st_tok_slm, 0, (size_t)(MMAX - 1) * (size_t)CONV_TOT * sizeof(float));

                                if (M <= 5) {
                                    ftrp::TailInput ti{};
                                    ti.ys = dS; ti.sloc = d_sloc; ti.escale = es_dn; ti.ids = use_es ? d_eids : nullptr; ti.wts = d_wts;
                                    ti.st_in = d_st_in; ti.st_out = d_st_out_ref; ti.cw = d_cw;
                                    ti.fi = d_fi; ti.ffn_out = d_ffn_ref; ti.out = d_out_ref; ti.st_tok = d_st_tok_ref;
                                    ti.ntok = M; ti.E = E; ti.nu = NU; ti.nseg = NSEG_DN; ti.tiles = rm.K; ti.mmax = MMAX; ti.n_expert = NE_FULL;
                                    ti.off = CONV_OFF; ti.sst = CONV_TOT; ti.scale = conv_sc;
                                    ti.ys_floats = xS_floats; ti.sloc_i32 = KMAX; ti.ids_i32 = use_es ? KMAX : 0u;
                                    ti.escale_floats = use_es ? (size_t)NE_FULL : 0u; ti.wts_floats = KMAX;
                                    ti.st_in_floats = CONV_TOT; ti.st_out_floats = CONV_TOT; ti.cw_floats = (size_t)E * 4u;
                                    ti.fi_floats = (size_t)MMAX * (size_t)E; ti.ffn_out_floats = (size_t)MMAX * (size_t)E;
                                    ti.out_floats = (size_t)MMAX * (size_t)E; ti.st_tok_floats = (size_t)(MMAX - 1) * (size_t)CONV_TOT;
                                    ftrp::launch_arm<ftrp::Arm::WG4_2BAR>(d.q, ftrp::Plan::make(ti, ftrp::Arm::WG4_2BAR));
                                } else {
                                    fz::ffn_tail_reuse(d.q, dY_slm, es_dn, d_eids, d_wts, NU, d_st_in, d_st_out_ref, CONV_OFF,
                                                       d_cw, conv_sc, d_ffn_ref, d_fi, d_out_ref, E, M, d_st_tok_ref, CONV_TOT, yseg);
                                }
                                fz::ffn_tail_reuse(d.q, dY_slm, es_dn, d_eids, d_wts, NU, d_st_in, d_st_out_slm, CONV_OFF,
                                                   d_cw, conv_sc, d_ffn_slm, d_fi, d_out_slm, E, M, d_st_tok_slm, CONV_TOT, fz::YSeg{});
                                d.q.wait_and_throw();

                                const size_t nelem = (size_t)M * (size_t)E;
                                int dn_diffs = 0;
                                auto cmp_buf = [&](const float *da_p, const float *db_p, size_t n, std::vector<float> &ha, std::vector<float> &hb) {
                                    download_sync(d.q, ha.data(), da_p, n);
                                    download_sync(d.q, hb.data(), db_p, n);
                                    for (size_t i = 0; i < n; ++i)
                                        dn_diffs += (std::bit_cast<uint32_t>(ha[i]) != std::bit_cast<uint32_t>(hb[i]));
                                    exact_digest = fnv1a_u64(hb.data(), n * sizeof(float), exact_digest);
                                };
                                cmp_buf(d_ffn_ref, d_ffn_slm, nelem, h_ref, h_slm);
                                cmp_buf(d_out_ref, d_out_slm, nelem, h_ref, h_slm);
                                cmp_buf(d_st_out_ref, d_st_out_slm, CONV_TOT, h_st_ref, h_st_slm);
                                cmp_buf(d_st_tok_ref, d_st_tok_slm, (size_t)(M - 1) * (size_t)CONV_TOT, h_stok_ref, h_stok_slm);
                                ++checks;
                                if (dn_diffs != 0) {
                                    ++failures;
                                    std::fprintf(stderr, "FAIL DN 1xB70-Tail M=%d rk=%s es=%d lb=%.1f diffs=%d\n",
                                                 M, route_name(rk), use_es, lb, dn_diffs);
                                }
                            }
                        }
                    }
                }
            }

            // Dedicated GPU exactness check for one = true with nonzero dst_off (tile_s0 = 3, cnt = 3)
            {
                RouteMeta rm1;
                rm1.M = 2; rm1.K = 16; rm1.ne_local = NE_FULL; rm1.ntiles = 1; rm1.k_live = 3;
                rm1.eids.assign(16, 0); rm1.wts.assign(16, 0.125f);
                rm1.tile_exp.assign(KMAX, 0); rm1.tile_s0.assign(KMAX, 0); rm1.tile_n.assign(KMAX, 0);
                rm1.slots.assign(KMAX, 0); rm1.sloc.assign(KMAX, -1);
                rm1.tile_exp[0] = 7; rm1.tile_s0[0] = 3; rm1.tile_n[0] = 3; // nonzero dst_off = 3
                rm1.slots[3] = 9; rm1.slots[4] = 2; rm1.slots[5] = 14;
                rm1.sloc[9] = 0; rm1.sloc[2] = 1; rm1.sloc[14] = 2;
                upload_route(rm1);

                const CertView vgu = CertView::from(c_gu_128[0]);
                const CertView vdn = CertView::from(c_dn_128[0]);
                upload_chunked(d.q, dHp_ref, hCanary_u16.data(), hCanary_u16.size());
                upload_chunked(d.q, dHp_slm, hCanary_u16.data(), hCanary_u16.size());
                {
                    nvsp::Small3ViewArgs sa{};
                    sa.cert = vgu; sa.mode = 0; sa.cols = E; sa.nff = NFF; sa.ncol = 2 * NFF; sa.nrb = NFF / 16; sa.tiles = 1;
                    sa.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    sa.P = dP; sa.pp = pp_gu; sa.p_cap = 3u * pp_gu; sa.p_rows = P_ROWS; sa.one = true;
                    sa.S = dS; sa.s_cap = xS_floats;
                    nvsp::launch_small3<Arm::SEP_PACK, 0>(d.q, nvsp::Small3Plan::make(sa));
                    // Fold S into dHp_ref at dst rows [3..5] via xm::small_fold_act_c (matches tile_s0=3 directly!)
                    MoeGroups gg{};
                    gg.ntiles = d_ntiles; gg.tile_exp = d_texp; gg.tile_s0 = d_ts0; gg.tile_n = d_tn;
                    gg.slots = d_slots; gg.sloc = d_sloc;
                    xm::small_fold_act_c(d.q, gg, 1, NSEG_GU, MMAX, dS, NFF, xm::ActOp{dEscale_gu, 1.5f, 4.0f}, dHp_ref, hpp);

                    nvsp::Small3SlmGuViewArgs ga{};
                    ga.cert = vgu; ga.cols = E; ga.nff = NFF; ga.tiles = 1;
                    ga.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    ga.P = dP; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = P_ROWS; ga.one = true;
                    ga.escale = dEscale_gu; ga.escale_cap = NE_FULL; ga.beta = 1.5f; ga.lb = 4.0f;
                    ga.Hp = dHp_slm; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = P_ROWS;
                    nvsp::launch_small3_slm_gu(d.q, nvsp::Small3SlmGuPlan::make(ga));
                }
                d.q.wait_and_throw();
                download_sync(d.q, hHp_ref.data(), dHp_ref, hHp_ref.size());
                download_sync(d.q, hHp_slm.data(), dHp_slm, hHp_slm.size());
                int gu1_diffs = 0, gu1_canary = 0;
                for (size_t i = 0; i < hHp_ref.size(); ++i) gu1_diffs += (hHp_ref[i] != hHp_slm[i]);
                for (int p = 0; p < 3; ++p)
                    for (int r = 0; r < P_ROWS; ++r)
                        if (r < 3 || r >= 6)
                            for (int c = 0; c < NFF; ++c)
                                gu1_canary += (hHp_slm[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] != CANARY_U16);
                ++checks;
                if (gu1_diffs != 0 || gu1_canary != 0) {
                    ++failures;
                    std::fprintf(stderr, "FAIL GU one=true dst_off=3 diffs=%d canary=%d\n", gu1_diffs, gu1_canary);
                }

                // DN one=true with nonzero dst_off=3 (reads P from distinct finite rows 0..2, scatters to slots[3..5] = {9, 2, 14})
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < NFF; ++c) {
                        const float fv = ((r + 1) * 0.37f) * std::sin(0.013f * (float)(r * NFF + c) + 0.1f * (float)(r + 1));
                        uint16_t p0 = 0, p1 = 0, p2 = 0;
                        nvsp::slm_split3_host(fv, p0, p1, p2);
                        hHp_slm[0u * hpp + (size_t)r * (size_t)NFF + (size_t)c] = p0;
                        hHp_slm[1u * hpp + (size_t)r * (size_t)NFF + (size_t)c] = p1;
                        hHp_slm[2u * hpp + (size_t)r * (size_t)NFF + (size_t)c] = p2;
                    }
                }
                upload_chunked(d.q, dHp_slm, hHp_slm.data(), hHp_slm.size());
                upload_chunked(d.q, dY_ref, hPoison_y.data(), hPoison_y.size());
                upload_chunked(d.q, dY_slm, hPoison_y.data(), hPoison_y.size());
                {
                    nvsp::Small3ViewArgs sa{};
                    sa.cert = vdn; sa.mode = 1; sa.cols = NFF; sa.nff = NFF; sa.ncol = E; sa.nrb = E / 32; sa.tiles = 1;
                    sa.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    sa.P = dHp_slm; sa.pp = hpp; sa.p_cap = 3u * hpp; sa.p_rows = P_ROWS; sa.one = true;
                    sa.S = dS; sa.s_cap = xS_floats;
                    nvsp::launch_small3<Arm::SEP_PACK, 1>(d.q, nvsp::Small3Plan::make(sa));
                    d.q.parallel_for(sycl::range<2>((size_t)rm1.K, (size_t)E),
                                     FoldDnSegRefK{dS, d_sloc, dY_ref, rm1.K});

                    nvsp::Small3SlmDnViewArgs da{};
                    da.cert = vdn; da.cols = NFF; da.E = E; da.tiles = 1;
                    da.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    da.slots = d_slots; da.slots_cap = KMAX;
                    da.P = dHp_slm; da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = P_ROWS; da.one = true;
                    da.Y = dY_slm; da.ldy = E; da.y_rows = rm1.K; da.y_cap = yk_floats;
                    nvsp::launch_small3_slm_dn(d.q, nvsp::Small3SlmDnPlan::make(da));
                }
                d.q.wait_and_throw();
                download_sync(d.q, hY_ref.data(), dY_ref, yk_floats);
                download_sync(d.q, hY_slm.data(), dY_slm, yk_floats);
                auto row_differs = [&](int s_a, int s_b) -> bool {
                    return std::memcmp(hY_ref.data() + (size_t)s_a * (size_t)E,
                                       hY_ref.data() + (size_t)s_b * (size_t)E,
                                       (size_t)E * sizeof(float)) != 0;
                };
                const bool distinct_rows = row_differs(9, 2) && row_differs(9, 14) && row_differs(2, 14);
                int dn1_diffs = 0, dn1_poison = 0;
                for (int s = 0; s < KMAX; ++s) {
                    const bool inactive = (s >= rm1.K) || (rm1.sloc[(size_t)s] < 0);
                    for (int c = 0; c < E; ++c) {
                        const size_t idx = (size_t)s * (size_t)E + (size_t)c;
                        const uint32_t br = std::bit_cast<uint32_t>(hY_ref[idx]);
                        const uint32_t bs = std::bit_cast<uint32_t>(hY_slm[idx]);
                        dn1_diffs += (br != bs);
                        if (inactive) dn1_poison += (bs != POISON_F32);
                    }
                }
                ++checks;
                if (!distinct_rows || dn1_diffs != 0 || dn1_poison != 0) {
                    ++failures;
                    std::fprintf(stderr, "FAIL DN one=true dst_off=3 distinct=%d diffs=%d poison=%d\n",
                                 (int)distinct_rows, dn1_diffs, dn1_poison);
                }
            }

            // Audit #139 GPU regression: M=4 all -Inf router biases via real rgo::moe_route_group_opt ->
            // 2 tiles of 16 rows on expert 0 -> XSmall3SlmGu + XSmall3SlmDn + flat ffn_tail_reuse == exact 4x8 split ref
            {
                const int M_inf = 4, K_inf = M_inf * NU; // 32 live slots
                const size_t inf_tiles_cap = (size_t)MoeGroups::max_tiles(NE_FULL, K_inf);
                float *d_rlog = d.alloc<float>((size_t)M_inf * (size_t)NE_FULL);
                float *d_rbias = d.alloc<float>((size_t)NE_FULL);
                int32_t *d_ref_nt = d.alloc<int32_t>(1);
                int32_t *d_ref_exp = d.alloc<int32_t>(KMAX);
                int32_t *d_ref_s0 = d.alloc<int32_t>(KMAX);
                int32_t *d_ref_n = d.alloc<int32_t>(KMAX);
                int32_t *d_ref_sloc = d.alloc<int32_t>(KMAX);
                std::vector<float> h_rlog((size_t)M_inf * (size_t)NE_FULL, 0.25f);
                std::vector<float> h_rbias((size_t)NE_FULL, -std::numeric_limits<float>::infinity());
                upload_chunked(d.q, d_rlog, h_rlog.data(), h_rlog.size());
                upload_chunked(d.q, d_rbias, h_rbias.data(), h_rbias.size());

                MoeGroups grp_inf{};
                grp_inf.alloc(d, NE_FULL, K_inf);
                grp_inf.sloc = d.alloc<int32_t>(K_inf);
                const rgo::BufCaps rcaps = rgo::device_caps(d, d_rlog, d_rbias, d_eids, d_wts, grp_inf);
                rgo::moe_route_group_opt(d.q, d_rlog, d_rbias, NE_FULL, NU, 1.0f, d_eids, d_wts, M_inf, grp_inf, rcaps,
                                         rgo::Arm::SORT_PLUS_MASK);
                d.q.wait_and_throw();

                int32_t h_nt = 0;
                std::vector<int32_t> h_te(inf_tiles_cap, 0), h_ts0(inf_tiles_cap, 0), h_tn(inf_tiles_cap, 0), h_sl((size_t)K_inf, -1);
                download_sync(d.q, &h_nt, grp_inf.ntiles, 1);
                download_sync(d.q, h_te.data(), grp_inf.tile_exp, inf_tiles_cap);
                download_sync(d.q, h_ts0.data(), grp_inf.tile_s0, inf_tiles_cap);
                download_sync(d.q, h_tn.data(), grp_inf.tile_n, inf_tiles_cap);
                download_sync(d.q, h_sl.data(), grp_inf.slots, (size_t)K_inf);
                const bool rgo_emitted_2x16 = (h_nt == 2 && h_te[0] == 0 && h_te[1] == 0 &&
                                               h_ts0[0] == 0 && h_tn[0] == 16 && h_ts0[1] == 16 && h_tn[1] == 16);
                std::vector<uint8_t> seen_slot((size_t)K_inf, 0u);
                bool slots_perm = true;
                for (int i = 0; i < K_inf; ++i) {
                    const int32_t sv = h_sl[(size_t)i];
                    if (sv < 0 || sv >= K_inf || seen_slot[(size_t)sv]) { slots_perm = false; break; }
                    seen_slot[(size_t)sv] = 1u;
                }
                ++checks;
                if (!rgo_emitted_2x16 || !slots_perm) {
                    ++failures;
                    std::fprintf(stderr, "FAIL RGO -Inf M=4 expected 2x16 tiles on e=0 + valid 0..31 perm, got nt=%d (e=%d,%d s0=%d,%d n=%d,%d) perm=%d\n",
                                 h_nt, h_te[0], h_te[1], h_ts0[0], h_ts0[1], h_tn[0], h_tn[1], (int)slots_perm);
                    return 1;
                }

                // Exact split-8 reference metadata: 4 tiles of 8 rows with the identical slots[] order
                const int32_t ref_nt = 4;
                std::vector<int32_t> ref_exp(KMAX, 0), ref_s0(KMAX, 0), ref_n(KMAX, 0), ref_sloc(KMAX, -1);
                for (int t = 0; t < 4; ++t) {
                    ref_exp[(size_t)t] = 0;
                    ref_s0[(size_t)t] = t * 8;
                    ref_n[(size_t)t] = 8;
                    for (int r = 0; r < 8; ++r) ref_sloc[(size_t)h_sl[(size_t)(t * 8 + r)]] = (t << 4) | r;
                }
                upload_chunked(d.q, d_ref_nt, &ref_nt, 1);
                upload_chunked(d.q, d_ref_exp, ref_exp.data(), KMAX);
                upload_chunked(d.q, d_ref_s0, ref_s0.data(), KMAX);
                upload_chunked(d.q, d_ref_n, ref_n.data(), KMAX);
                upload_chunked(d.q, d_ref_sloc, ref_sloc.data(), KMAX);

                const CertView vgu = CertView::from(c_gu_128[0]);
                const CertView vdn = CertView::from(c_dn_128[0]);
                upload_chunked(d.q, dHp_ref, hCanary_u16.data(), hCanary_u16.size());
                upload_chunked(d.q, dHp_slm, hCanary_u16.data(), hCanary_u16.size());
                upload_chunked(d.q, dY_ref, hPoison_y.data(), hPoison_y.size());
                upload_chunked(d.q, dY_slm, hPoison_y.data(), hPoison_y.size());

                // Split-8 reference GU -> Hp_ref, DN -> S -> Y_ref + ffn_tail_reuse(YSeg)
                {
                    nvsp::Small3ViewArgs sag{};
                    sag.cert = vgu; sag.mode = 0; sag.cols = E; sag.nff = NFF; sag.ncol = 2 * NFF; sag.nrb = NFF / 16; sag.tiles = 4;
                    sag.g = {d_ref_nt, d_ref_exp, d_ref_s0, d_ref_n, KMAX};
                    sag.P = dP; sag.pp = pp_gu; sag.p_cap = 3u * pp_gu; sag.p_rows = P_ROWS; sag.one = false;
                    sag.S = dS; sag.s_cap = xS_floats;
                    nvsp::launch_small3<Arm::SEP_PACK, 0>(d.q, nvsp::Small3Plan::make(sag));

                    mfo::FoldInput fi{};
                    fi.ntiles = d_ref_nt; fi.tile_exp = d_ref_exp; fi.tile_s0 = d_ref_s0; fi.tile_n = d_ref_n;
                    fi.slots = grp_inf.slots; fi.sloc = d_ref_sloc; fi.S = dS; fi.escale = dEscale_gu; fi.Hp = dHp_ref;
                    fi.K = K_inf; fi.tiles = 4; fi.nseg = NSEG_GU; fi.mmax = MMAX; fi.nff = NFF; fi.n_expert = NE_FULL;
                    fi.hpp = hpp; fi.beta = 1.5f; fi.lb = 4.0f;
                    fi.ntiles_i32 = 1; fi.tile_exp_i32 = KMAX; fi.tile_s0_i32 = KMAX; fi.tile_n_i32 = KMAX;
                    fi.slots_i32 = (size_t)K_inf; fi.sloc_i32 = KMAX; fi.s_floats = xS_floats;
                    fi.escale_floats = NE_FULL; fi.hp_u16 = 3u * hpp;
                    mfo::launch_arm<mfo::Arm::ROW_C2>(d.q, mfo::Plan::make(fi, mfo::Arm::ROW_C2));

                    nvsp::Small3ViewArgs sad{};
                    sad.cert = vdn; sad.mode = 1; sad.cols = NFF; sad.nff = NFF; sad.ncol = E; sad.nrb = E / 32; sad.tiles = 4;
                    sad.g = {d_ref_nt, d_ref_exp, d_ref_s0, d_ref_n, KMAX};
                    sad.P = dHp_ref; sad.pp = hpp; sad.p_cap = 3u * hpp; sad.p_rows = P_ROWS; sad.one = false;
                    sad.S = dS; sad.s_cap = xS_floats;
                    nvsp::launch_small3<Arm::SEP_PACK, 1>(d.q, nvsp::Small3Plan::make(sad));
                    d.q.parallel_for(sycl::range<2>((size_t)K_inf, (size_t)E),
                                     FoldDnSegRefK{dS, d_ref_sloc, dY_ref, K_inf});
                }

                // Candidate XSmall3SlmGu + XSmall3SlmDn directly consuming rgo's 2x16-row tiles
                {
                    nvsp::Small3SlmGuViewArgs ga{};
                    ga.cert = vgu; ga.cols = E; ga.nff = NFF; ga.tiles = (int)inf_tiles_cap;
                    ga.g = {grp_inf.ntiles, grp_inf.tile_exp, grp_inf.tile_s0, grp_inf.tile_n, inf_tiles_cap};
                    ga.P = dP; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = P_ROWS; ga.one = false;
                    ga.escale = dEscale_gu; ga.escale_cap = NE_FULL; ga.beta = 1.5f; ga.lb = 4.0f;
                    ga.Hp = dHp_slm; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = K_inf;
                    nvsp::launch_small3_slm_gu(d.q, nvsp::Small3SlmGuPlan::make(ga));

                    nvsp::Small3SlmDnViewArgs da{};
                    da.cert = vdn; da.cols = NFF; da.E = E; da.tiles = (int)inf_tiles_cap;
                    da.g = {grp_inf.ntiles, grp_inf.tile_exp, grp_inf.tile_s0, grp_inf.tile_n, inf_tiles_cap};
                    da.slots = grp_inf.slots; da.slots_cap = (size_t)K_inf;
                    da.P = dHp_slm; da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = P_ROWS; da.one = false;
                    da.Y = dY_slm; da.ldy = E; da.y_rows = K_inf; da.y_cap = yk_floats;
                    nvsp::launch_small3_slm_dn(d.q, nvsp::Small3SlmDnPlan::make(da));
                }

                // Compare flat ffn_tail_reuse on dY_slm vs YSeg ffn_tail_reuse on split-8 dS
                const float conv_sc = fz::conv_scale(false);
                d.q.memset(d_st_out_ref, 0, CONV_TOT * sizeof(float));
                d.q.memset(d_st_out_slm, 0, CONV_TOT * sizeof(float));
                d.q.memset(d_st_tok_ref, 0, (size_t)(MMAX - 1) * (size_t)CONV_TOT * sizeof(float));
                d.q.memset(d_st_tok_slm, 0, (size_t)(MMAX - 1) * (size_t)CONV_TOT * sizeof(float));
                fz::ffn_tail_reuse(d.q, dY_ref, dEscale_dn, d_eids, d_wts, NU, d_st_in, d_st_out_ref, CONV_OFF,
                                   d_cw, conv_sc, d_ffn_ref, d_fi, d_out_ref, E, M_inf, d_st_tok_ref, CONV_TOT,
                                   fz::YSeg{dS, d_ref_sloc, NSEG_DN, MMAX});
                fz::ffn_tail_reuse(d.q, dY_slm, dEscale_dn, d_eids, d_wts, NU, d_st_in, d_st_out_slm, CONV_OFF,
                                   d_cw, conv_sc, d_ffn_slm, d_fi, d_out_slm, E, M_inf, d_st_tok_slm, CONV_TOT,
                                   fz::YSeg{});
                d.q.wait_and_throw();

                download_sync(d.q, hHp_ref.data(), dHp_ref, hHp_ref.size());
                download_sync(d.q, hHp_slm.data(), dHp_slm, hHp_slm.size());
                download_sync(d.q, hY_ref.data(), dY_ref, yk_floats);
                download_sync(d.q, hY_slm.data(), dY_slm, yk_floats);

                int inf_hp_diffs = 0, inf_hp_canary = 0, inf_y_diffs = 0, inf_y_poison = 0, inf_tail_diffs = 0;
                for (size_t i = 0; i < hHp_ref.size(); ++i) inf_hp_diffs += (hHp_ref[i] != hHp_slm[i]);
                for (int p = 0; p < 3; ++p)
                    for (int r = K_inf; r < P_ROWS; ++r)
                        for (int c = 0; c < NFF; ++c)
                            inf_hp_canary += (hHp_slm[(size_t)p * hpp + (size_t)r * (size_t)NFF + (size_t)c] != CANARY_U16);
                for (int s = 0; s < KMAX; ++s) {
                    for (int c = 0; c < E; ++c) {
                        const size_t idx = (size_t)s * (size_t)E + (size_t)c;
                        const uint32_t br = std::bit_cast<uint32_t>(hY_ref[idx]);
                        const uint32_t bs = std::bit_cast<uint32_t>(hY_slm[idx]);
                        inf_y_diffs += (br != bs);
                        if (s >= K_inf) inf_y_poison += (bs != POISON_F32);
                    }
                }
                const size_t nelem_inf = (size_t)M_inf * (size_t)E;
                auto cmp_inf = [&](const float *da_p, const float *db_p, size_t n, std::vector<float> &ha, std::vector<float> &hb) {
                    download_sync(d.q, ha.data(), da_p, n);
                    download_sync(d.q, hb.data(), db_p, n);
                    for (size_t i = 0; i < n; ++i)
                        inf_tail_diffs += (std::bit_cast<uint32_t>(ha[i]) != std::bit_cast<uint32_t>(hb[i]));
                };
                cmp_inf(d_ffn_ref, d_ffn_slm, nelem_inf, h_ref, h_slm);
                cmp_inf(d_out_ref, d_out_slm, nelem_inf, h_ref, h_slm);
                cmp_inf(d_st_out_ref, d_st_out_slm, CONV_TOT, h_st_ref, h_st_slm);
                cmp_inf(d_st_tok_ref, d_st_tok_slm, (size_t)(M_inf - 1) * (size_t)CONV_TOT, h_stok_ref, h_stok_slm);

                ++checks;
                if (inf_hp_diffs || inf_hp_canary || inf_y_diffs || inf_y_poison || inf_tail_diffs) {
                    ++failures;
                    std::fprintf(stderr, "FAIL M=4 -Inf cnt=16 hp_diffs=%d hp_can=%d y_diffs=%d y_poi=%d tail_diffs=%d\n",
                                 inf_hp_diffs, inf_hp_canary, inf_y_diffs, inf_y_poison, inf_tail_diffs);
                }
                exact_digest = fnv1a_u64(hY_slm.data(), (size_t)K_inf * (size_t)E * sizeof(float), exact_digest);

                d.release(d_ref_sloc); d.release(d_ref_n); d.release(d_ref_s0); d.release(d_ref_exp); d.release(d_ref_nt);
                d.release(d_rbias); d.release(d_rlog);
            }

            std::printf("EXACT: %d/%d PASS (%d FAIL) digest=0x%016llx\n",
                        checks - failures, checks, failures, (unsigned long long)exact_digest);
            if (failures > 0) return 1;
        } else {
            std::printf("EXACT: SKIPPED (BENCH_EXACT=0)\n");
        }

        // 5. Honest 16-round paired ABBA timing (44L-scaled, unprofiled steady_clock wall time, median of within-round deltas)
        if (run_speed) {
            struct SpeedCase { const char *name; int M; int rk; bool cap_inc; bool cap_slm; };
            const std::vector<SpeedCase> cases = {
                {"1xB70_M2_skew",   2, RK_SKEWED,     false, false},
                {"1xB70_M4_skew",   4, RK_SKEWED,     false, false},
                {"1xB70_M5_skew",   5, RK_SKEWED,     false, false},
                {"1xB70_M8_skew",   8, RK_SKEWED,     false, false},
                {"1xB70_M8_hot",    8, RK_SINGLE_HOT, false, false},
                {"TP2_M8_sparse",   8, RK_TP2_SPARSE, false, false},
                {"TP4_M8_tl64",     8, RK_TP4_SPARSE, false, false},
                {"TP4_M8_36vs64",   8, RK_TP4_SPARSE, false, true},
                {"TP4_M8_tl36",     8, RK_TP4_SPARSE, true,  true},
            };

            const char *bank_desc = (nbanks > 1) ? "rotated cold banks" : "single warm bank";
            std::printf("\n=== Paired ABBA Timing (%d rounds, %d %s, 44L-scaled ms/step; EST_SUM = GU_d + DN_d est.) ===\n",
                        rounds, nbanks, bank_desc);
            std::printf("%-16s | %5s | %8s %8s %8s %7s | %8s %8s %8s %7s | %9s\n",
                        "Case", "Tiles", "GU_inc", "GU_slm", "GU_d_ms", "GU_win",
                        "DN_inc", "DN_slm", "DN_d_ms", "DN_win", "EST_SUM");

            for (const auto &sc : cases) {
                const RouteMeta rm = build_route(sc.M, sc.rk, 0x9000u + (uint64_t)sc.M * 31u + (uint64_t)sc.rk);
                upload_route(rm);
                const int tl_full = std::min(rm.K, KMAX);
                const int tl_cap = std::min(nvsp::slm_max_tiles(rm.K, rm.ne_local), KMAX);
                const int tl_inc = sc.cap_inc ? tl_cap : tl_full;
                const int tl_slm = sc.cap_slm ? tl_cap : tl_full;
                const auto &cgu_vec = (sc.rk == RK_TP4_SPARSE) ? c_gu_32 : (sc.rk == RK_TP2_SPARSE ? c_gu_64 : c_gu_128);
                const auto &cdn_vec = (sc.rk == RK_TP4_SPARSE) ? c_dn_32 : (sc.rk == RK_TP2_SPARSE ? c_dn_64 : c_dn_128);
                const float conv_sc = fz::conv_scale(false);

                std::vector<nvsp::Small3Plan> p_gu_inc, p_dn_inc;
                std::vector<nvsp::Small3SlmGuPlan> p_gu_slm;
                std::vector<nvsp::Small3SlmDnPlan> p_dn_slm;
                for (int b = 0; b < nbanks; ++b) {
                    nvsp::Small3ViewArgs sag{};
                    sag.cert = CertView::from(cgu_vec[(size_t)b]); sag.mode = 0; sag.cols = E; sag.nff = NFF; sag.ncol = 2 * NFF; sag.nrb = NFF / 16; sag.tiles = tl_inc;
                    sag.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    sag.P = dP; sag.pp = pp_gu; sag.p_cap = 3u * pp_gu; sag.p_rows = P_ROWS; sag.one = false;
                    sag.S = dS; sag.s_cap = xS_floats;
                    p_gu_inc.push_back(nvsp::Small3Plan::make(sag));

                    nvsp::Small3SlmGuViewArgs ga{};
                    ga.cert = CertView::from(cgu_vec[(size_t)b]); ga.cols = E; ga.nff = NFF; ga.tiles = tl_slm;
                    ga.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    ga.P = dP; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = P_ROWS; ga.one = false;
                    ga.escale = dEscale_gu; ga.escale_cap = (size_t)rm.ne_local; ga.beta = 1.5f; ga.lb = 0.0f;
                    ga.Hp = dHp_slm; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = P_ROWS;
                    p_gu_slm.push_back(nvsp::Small3SlmGuPlan::make(ga));

                    nvsp::Small3ViewArgs sad{};
                    sad.cert = CertView::from(cdn_vec[(size_t)b]); sad.mode = 1; sad.cols = NFF; sad.nff = NFF; sad.ncol = E; sad.nrb = E / 32; sad.tiles = tl_inc;
                    sad.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    sad.P = dHp_slm; sad.pp = hpp; sad.p_cap = 3u * hpp; sad.p_rows = P_ROWS; sad.one = false;
                    sad.S = dS; sad.s_cap = xS_floats;
                    p_dn_inc.push_back(nvsp::Small3Plan::make(sad));

                    nvsp::Small3SlmDnViewArgs da{};
                    da.cert = CertView::from(cdn_vec[(size_t)b]); da.cols = NFF; da.E = E; da.tiles = tl_slm;
                    da.g = {d_ntiles, d_texp, d_ts0, d_tn, KMAX};
                    da.slots = d_slots; da.slots_cap = KMAX;
                    da.P = dHp_slm; da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = P_ROWS; da.one = false;
                    da.Y = dY_slm; da.ldy = E; da.y_rows = rm.K; da.y_cap = yk_floats;
                    p_dn_slm.push_back(nvsp::Small3SlmDnPlan::make(da));
                }

                mfo::FoldInput fi_mfo{};
                fi_mfo.ntiles = d_ntiles; fi_mfo.tile_exp = d_texp; fi_mfo.tile_s0 = d_ts0; fi_mfo.tile_n = d_tn;
                fi_mfo.slots = d_slots; fi_mfo.sloc = d_sloc; fi_mfo.S = dS; fi_mfo.escale = dEscale_gu; fi_mfo.Hp = dHp_ref;
                fi_mfo.K = rm.K; fi_mfo.tiles = tl_inc; fi_mfo.nseg = NSEG_GU; fi_mfo.mmax = MMAX; fi_mfo.nff = NFF; fi_mfo.n_expert = rm.ne_local;
                fi_mfo.hpp = hpp; fi_mfo.beta = 1.5f; fi_mfo.lb = 0.0f;
                fi_mfo.ntiles_i32 = 1; fi_mfo.tile_exp_i32 = KMAX; fi_mfo.tile_s0_i32 = KMAX; fi_mfo.tile_n_i32 = KMAX;
                fi_mfo.slots_i32 = KMAX; fi_mfo.sloc_i32 = KMAX; fi_mfo.s_floats = xS_floats;
                fi_mfo.escale_floats = (size_t)rm.ne_local; fi_mfo.hp_u16 = 3u * hpp;
                const auto p_mfo = mfo::Plan::make(fi_mfo, mfo::Arm::ROW_C2);

                tp2m::CombineSpec cs_seg{}, cs_flat{};
                cs_seg.segmented = true; cs_seg.y_src = dS; cs_seg.y_src_cap = xS_floats;
                cs_seg.sloc = d_sloc; cs_seg.sloc_cap = KMAX; cs_seg.ids = d_eids; cs_seg.ids_cap = KMAX;
                cs_seg.wts = d_wts; cs_seg.wts_cap = KMAX; cs_seg.escale = dEscale_dn; cs_seg.escale_cap = NE_FULL;
                cs_seg.y_out = d_tp2_ref; cs_seg.y_out_cap = (size_t)MMAX * (size_t)E;
                cs_seg.ntok = sc.M; cs_seg.E = E; cs_seg.tiles = tl_inc; cs_seg.nseg = NSEG_DN; cs_seg.mmax = MMAX;
                cs_flat = cs_seg;
                cs_flat.segmented = false; cs_flat.y_src = dY_slm; cs_flat.y_src_cap = yk_floats;
                cs_flat.y_out = d_tp2_slm; cs_flat.tiles = 0; cs_flat.nseg = 0; cs_flat.mmax = 0;
                const auto p_tp2_seg = tp2m::CombinePlan::make(cs_seg);
                const auto p_tp2_flat = tp2m::CombinePlan::make(cs_flat);

                ftrp::TailInput ti{};
                ti.ys = dS; ti.sloc = d_sloc; ti.escale = dEscale_dn; ti.ids = d_eids; ti.wts = d_wts;
                ti.st_in = d_st_in; ti.st_out = d_st_out_ref; ti.cw = d_cw;
                ti.fi = d_fi; ti.ffn_out = d_ffn_ref; ti.out = d_out_ref; ti.st_tok = d_st_tok_ref;
                ti.ntok = std::min(sc.M, 5); ti.E = E; ti.nu = NU; ti.nseg = NSEG_DN; ti.tiles = rm.K; ti.mmax = MMAX; ti.n_expert = NE_FULL;
                ti.off = CONV_OFF; ti.sst = CONV_TOT; ti.scale = conv_sc;
                ti.ys_floats = xS_floats; ti.sloc_i32 = KMAX; ti.ids_i32 = KMAX; ti.escale_floats = NE_FULL; ti.wts_floats = KMAX;
                ti.st_in_floats = CONV_TOT; ti.st_out_floats = CONV_TOT; ti.cw_floats = (size_t)E * 4u;
                ti.fi_floats = (size_t)MMAX * (size_t)E; ti.ffn_out_floats = (size_t)MMAX * (size_t)E;
                ti.out_floats = (size_t)MMAX * (size_t)E; ti.st_tok_floats = (size_t)(MMAX - 1) * (size_t)CONV_TOT;
                const auto p_ftrp = ftrp::Plan::make(ti, ftrp::Arm::WG4_2BAR);
                const fz::YSeg yseg{dS, d_sloc, NSEG_DN, MMAX};

                auto run_gu_inc = [&]() {
                    const double t0 = now_s();
                    for (int l = 0; l < LAYERS_44; ++l) {
                        nvsp::launch_small3<Arm::SEP_PACK, 0>(d.q, p_gu_inc[(size_t)(l % nbanks)]);
                        mfo::launch_arm<mfo::Arm::ROW_C2>(d.q, p_mfo);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3;
                };
                auto run_gu_slm = [&]() {
                    const double t0 = now_s();
                    for (int l = 0; l < LAYERS_44; ++l) {
                        nvsp::launch_small3_slm_gu(d.q, p_gu_slm[(size_t)(l % nbanks)]);
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3;
                };
                auto run_dn_inc = [&]() {
                    const double t0 = now_s();
                    for (int l = 0; l < LAYERS_44; ++l) {
                        nvsp::launch_small3<Arm::SEP_PACK, 1>(d.q, p_dn_inc[(size_t)(l % nbanks)]);
                        if (rm.sparse) {
                            tp2m::launch_local_combine(d.q, p_tp2_seg);
                        } else if (sc.M <= 5) {
                            ftrp::launch_arm<ftrp::Arm::WG4_2BAR>(d.q, p_ftrp);
                        } else {
                            fz::ffn_tail_reuse(d.q, dY_slm, dEscale_dn, d_eids, d_wts, NU, d_st_in, d_st_out_ref, CONV_OFF,
                                               d_cw, conv_sc, d_ffn_ref, d_fi, d_out_ref, E, sc.M, d_st_tok_ref, CONV_TOT, yseg);
                        }
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3;
                };
                auto run_dn_slm = [&]() {
                    const double t0 = now_s();
                    for (int l = 0; l < LAYERS_44; ++l) {
                        nvsp::launch_small3_slm_dn(d.q, p_dn_slm[(size_t)(l % nbanks)]);
                        if (rm.sparse) {
                            tp2m::launch_local_combine(d.q, p_tp2_flat);
                        } else {
                            fz::ffn_tail_reuse(d.q, dY_slm, dEscale_dn, d_eids, d_wts, NU, d_st_in, d_st_out_slm, CONV_OFF,
                                               d_cw, conv_sc, d_ffn_slm, d_fi, d_out_slm, E, sc.M, d_st_tok_slm, CONV_TOT, fz::YSeg{});
                        }
                    }
                    d.q.wait_and_throw();
                    return (now_s() - t0) * 1e3;
                };

                // Warmup (ensures dHp_slm holds valid BF16 parts before DN bench!)
                (void)run_gu_slm(); (void)run_gu_inc(); (void)run_dn_slm(); (void)run_dn_inc();

                std::vector<double> gu_a, gu_b, gu_d, dn_a, dn_b, dn_d;
                int gu_wins = 0, dn_wins = 0;
                for (int r = 0; r < rounds; ++r) {
                    const double a1 = run_gu_inc(), b1 = run_gu_slm(), b2 = run_gu_slm(), a2 = run_gu_inc();
                    const double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
                    gu_a.push_back(ma); gu_b.push_back(mb); gu_d.push_back(ma - mb);
                    if (mb < ma) ++gu_wins;

                    const double da1 = run_dn_inc(), db1 = run_dn_slm(), db2 = run_dn_slm(), da2 = run_dn_inc();
                    const double dma = 0.5 * (da1 + da2), dmb = 0.5 * (db1 + db2);
                    dn_a.push_back(dma); dn_b.push_back(dmb); dn_d.push_back(dma - dmb);
                    if (dmb < dma) ++dn_wins;
                }
                const double mgu_a = median_val(gu_a), mgu_b = median_val(gu_b), med_dgu = median_val(gu_d);
                const double mdn_a = median_val(dn_a), mdn_b = median_val(dn_b), med_ddn = median_val(dn_d);
                std::printf("%-16s | %5d | %8.3f %8.3f %+8.3f %3d/%-3d | %8.3f %8.3f %+8.3f %3d/%-3d | %+9.3f\n",
                            sc.name, rm.ntiles, mgu_a, mgu_b, med_dgu, gu_wins, rounds,
                            mdn_a, mdn_b, med_ddn, dn_wins, rounds, med_dgu + med_ddn);
            }
        } else {
            std::printf("SPEED: SKIPPED (BENCH_SPEED=0)\n");
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_nvsp_slm error: %s\n", e.what());
        return 1;
    }
}
