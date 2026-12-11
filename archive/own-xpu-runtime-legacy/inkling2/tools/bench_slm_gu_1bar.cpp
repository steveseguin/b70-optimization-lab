// bench_slm_gu_1bar.cpp: Tier-1 standalone Card-0 GPU exactness, strict 0 B priv / 0 B spill / max_wg gate,
// and 16-round cold-L2 paired-ABBA shootout for Mega-Win #56B (src/xmx_slm_gu_1bar.hpp).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_slm_gu_1bar.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_slm_gu_1bar.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 bench_slm_gu_1bar [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16 BENCH_BANKS=2
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), <=32 MiB chunked uploads, direct sycl::aligned_alloc_device/free with shared
// skip_free QueueDrainGuard, distinct ref/cand poisons + physical prefix/suffix guards, 36 MiB L2 flush per half.

#include "../src/xmx_slm_gu_1bar.hpp"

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
#include <limits>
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

constexpr int E_COLS = 2304;
constexpr int NE_FULL = 128;
constexpr int KMAX = 64;             // M=8 x top-8
constexpr int P_ROWS = 80;           // >= KMAX + 16 headroom for non-zero s0 + cnt=16 tests
constexpr int HP_ROWS = 80;
constexpr int LAYERS_44 = 44;        // 44 NVFP4 MoE layers / decode step
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t FLUSH_BYTES = 36u * 1024u * 1024u; // 2x B70 18 MiB L2
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;
constexpr uint16_t CANARY_REF = 0xA55Au;
constexpr uint16_t CANARY_CAND = 0x5AA5u;
constexpr size_t CANARY_ELEMS = 64u; // 128 B -> preserves 64B alignment of logical Hp base

// Shared skip_free drain guard: if q.wait_and_throw() fails, sets *skip_free = true so DevBuf skips sycl::free.
struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try {
            q.wait_and_throw();
        } catch (...) {
            if (skip_free) *skip_free = true;
        }
    }
};

// Direct device-USM RAII buffer (NOT registered in Device::owned):
// respects shared skip_free flag so an in-flight pointer is never freed if queue drain throws.
template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        if (n > 0) {
            if (n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: byte size overflow");
            ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq));
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr;
        o.ptr = nullptr;
        o.count = 0;
        o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q;
            ptr = o.ptr;
            count = o.count;
            skip_free = o.skip_free;
            o.q = nullptr;
            o.ptr = nullptr;
            o.count = 0;
            o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try {
                    q->wait_and_throw();
                } catch (...) {
                    if (skip_free) *skip_free = true;
                    can_free = false;
                }
            }
            if (can_free) {
                try {
                    sycl::free(ptr, *q);
                } catch (...) {
                }
            }
        }
        q = nullptr;
        ptr = nullptr;
        count = 0;
        skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
    size_t bytes() const noexcept { return count * sizeof(T); }
};

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
        }
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
        throw std::invalid_argument(std::string(what) + "='" + s + "': expected integer in [" +
                                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
    }
    return static_cast<int>(v);
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    return v ? parse_strict_int(name, v, lo, hi) : def;
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline void wait_checked(sycl::queue &q, bool *skip_free) {
    try {
        q.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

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

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0) return;
    QueueDrainGuard drain{q, skip_free};
    q.memcpy(dst, src, count * sizeof(T));
    wait_checked(q, skip_free);
}

// Untimed 36 MiB streaming read kernel to guarantee cold-L2 state before every timed ABBA half.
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

void run_l2_flush(sycl::queue &q, const DevBuf<uint32_t> &fbuf, DevBuf<uint32_t> &fsink, bool *skip_free) {
    constexpr size_t FLUSH_WI = 256u * 256u; // 65,536 WI streaming all 36 MiB
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(FLUSH_WI), sycl::range<1>(256u)),
                       L2FlushK{fbuf.data(), fbuf.size(), fsink.data()});
    });
    wait_checked(q, skip_free);
}

struct KernelRes {
    bool ok = false;
    size_t priv = 0;
    size_t spill = 0;
    size_t max_wg = 0;
};

template <class KN>
KernelRes query_kernel_res(Device &d, const char *label) {
    KernelRes res{};
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        res.priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        res.max_wg = k.get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("R. %-34s args=%2u  private=%4zu B  spill=UNSUPPORTED  max_wg=%zu\n",
                        label, nargs, res.priv, res.max_wg);
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-34s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-34s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

void fill_tile_weights_host(std::vector<uint8_t> &buf, const Geo &geo, uint64_t seed) {
    buf.assign(geo.tensor_bytes, 0u);
    std::mt19937_64 rng(seed);
    for (int e = 0; e < geo.ne; ++e) {
        uint8_t *te = buf.data() + static_cast<size_t>(e) * geo.estride;
        for (int b = 0; b < geo.nblk; ++b) {
            uint8_t *tb = te + static_cast<size_t>(b) * static_cast<size_t>(geo.steps) * static_cast<size_t>(nvsp::TB);
            for (int g = 0; g < geo.ngroups; ++g) {
                const uint32_t base_sc = 50u + static_cast<uint32_t>((e * 7 + b * 3 + g * 5) % 26);
                const uint32_t spread = (b == 0 && g == 0) ? 96u
                                      : (g % 5 == 0) ? 0u
                                      : (g % 5 == 1) ? 8u
                                      : (g % 5 == 2) ? 14u
                                      : (g % 5 == 3) ? 24u
                                                     : 42u;
                const int k0 = g * nvsp::SEG;
                const int ns = nvsp::imin(nvsp::SEG, geo.steps - k0);
                for (int kk = 0; kk < ns; ++kk) {
                    const int k = k0 + kk;
                    const int s = k & 3;
                    uint8_t *pb = tb + static_cast<size_t>(k - s) * static_cast<size_t>(nvsp::TB);
                    for (int r = 0; r < 16; ++r) {
                        const uint64_t cw = rng();
                        std::memcpy(pb + 128u * static_cast<size_t>(s) + static_cast<size_t>(r) * 8u, &cw, 8u);
                        const uint32_t sc =
                            std::min<uint32_t>(254u, base_sc + (spread ? static_cast<uint32_t>(rng() % (spread + 1u)) : 0u));
                        pb[512u + static_cast<size_t>(r) * 4u + static_cast<size_t>(s)] = static_cast<uint8_t>(sc);
                    }
                }
            }
        }
    }
}

struct PackedBank {
    DevBuf<uint8_t> w;
    Cert cert{};
};

PackedBank make_packed_bank(sycl::queue &q, int nff, int ne, uint64_t seed, bool *skip_free) {
    Geo geo{};
    const int rows = 2 * nff;
    const size_t estride = static_cast<size_t>(rows / 16) * static_cast<size_t>(E_COLS / 16) * static_cast<size_t>(nvsp::TB);
    if (const char *err = Geo::make(rows, E_COLS, ne, estride, geo)) {
        throw std::runtime_error(std::string("Geo::make: ") + err);
    }
    PackedBank pb{};
    pb.w = DevBuf<uint8_t>(q, geo.tensor_bytes, skip_free);
    {
        std::vector<uint8_t> hbuf;
        fill_tile_weights_host(hbuf, geo, seed);
        upload_chunked(q, pb.w.data(), hbuf.data(), geo.tensor_bytes, skip_free);
    }
    DevBuf<uint8_t> tmp(q, geo.estride, skip_free);
    const size_t scratch_u32 = static_cast<size_t>(geo.ne) * static_cast<size_t>(geo.nblk) * static_cast<size_t>(geo.ngroups) + 2u;
    DevBuf<uint32_t> scratch(q, scratch_u32, skip_free);
    {
        QueueDrainGuard drain{q, skip_free};
        pb.cert = nvsp::pack_tensor(q, pb.w.data(), geo, Arm::SEP_PACK, tmp.data(), geo.estride, scratch.data(), scratch_u32);
        wait_checked(q, skip_free);
    }
    if (!pb.cert.ok) throw std::runtime_error("pack_tensor SEP_PACK failed: " + pb.cert.why);
    return pb;
}

struct TileMeta {
    int ntiles = 0;
    std::array<int32_t, KMAX> texp{};
    std::array<int32_t, KMAX> ts0{};
    std::array<int32_t, KMAX> tn{};
};

struct DevTileMeta {
    DevBuf<int32_t> ntiles;
    DevBuf<int32_t> texp;
    DevBuf<int32_t> ts0;
    DevBuf<int32_t> tn;

    DevTileMeta(sycl::queue &q, bool *sf) : ntiles(q, 1u, sf), texp(q, KMAX, sf), ts0(q, KMAX, sf), tn(q, KMAX, sf) {}

    void upload(sycl::queue &q, const TileMeta &m, bool *sf) {
        QueueDrainGuard drain{q, sf};
        q.memcpy(ntiles.data(), &m.ntiles, sizeof(int32_t));
        q.memcpy(texp.data(), m.texp.data(), KMAX * sizeof(int32_t));
        q.memcpy(ts0.data(), m.ts0.data(), KMAX * sizeof(int32_t));
        q.memcpy(tn.data(), m.tn.data(), KMAX * sizeof(int32_t));
        wait_checked(q, sf);
    }

    nvsp::detail::Tiles view() const noexcept {
        return {ntiles.data(), texp.data(), ts0.data(), tn.data(), KMAX};
    }
};

enum Regime : int {
    REG_DISJOINT_1 = 0, // 64 tiles x scnt=1 (100% 1-barrier)
    REG_ZIPF_M8 = 1,    // 38 tiles summing to 64 slots: 60.5% scnt=1, 26.3% scnt=2, 7.9% scnt=3..4, 5.3% scnt=5..8
    REG_OVERLAP_8 = 2,  // 8 tiles x scnt=8 (100% 3-barrier -> verifies 0 regression!)
};

const char *regime_name(Regime r) noexcept {
    switch (r) {
    case REG_DISJOINT_1: return "disjoint_scnt1";
    case REG_ZIPF_M8: return "zipf_m8_mix";
    case REG_OVERLAP_8: return "full_overlap_8";
    }
    return "?";
}

TileMeta build_regime_meta(Regime reg, int layer_idx) {
    TileMeta m{};
    std::vector<int> heights;
    if (reg == REG_DISJOINT_1) {
        heights.assign(64u, 1);
    } else if (reg == REG_ZIPF_M8) {
        for (int i = 0; i < 23; ++i) heights.push_back(1);
        for (int i = 0; i < 10; ++i) heights.push_back(2);
        heights.push_back(3);
        heights.push_back(3);
        heights.push_back(4);
        heights.push_back(5);
        heights.push_back(6);
    } else {
        heights.assign(8u, 8);
    }
    const int base_e = (layer_idx * 19) % NE_FULL;
    int s0 = 0;
    m.ntiles = static_cast<int>(heights.size());
    for (int t = 0; t < m.ntiles; ++t) {
        m.texp[static_cast<size_t>(t)] = (base_e + t * 3) % NE_FULL;
        m.ts0[static_cast<size_t>(t)] = s0;
        m.tn[static_cast<size_t>(t)] = heights[static_cast<size_t>(t)];
        s0 += heights[static_cast<size_t>(t)];
    }
    return m;
}

void check_live_vram_preflight(Device &d, size_t need_bytes, const char *label) {
    if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
        std::fprintf(stderr, "VRAM preflight [%s]: NOT LIVE (ext_intel_free_memory unavailable; set ZES_ENABLE_SYSMAN=1)\n",
                     label);
        throw std::runtime_error("VRAM preflight refused: live free_memory unavailable (NOT LIVE)");
    }
    const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
    std::printf("VRAM preflight [%s] (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                label,
                static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                static_cast<double>(avail) / (1024.0 * 1024.0),
                static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
    if (avail < need_bytes + VRAM_MARGIN_BYTES) {
        throw std::runtime_error("VRAM preflight failed: insufficient live free memory");
    }
}

bool check_resource_gate(Device &d) {
    std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / work_group_size >= 144, grf_size<128>) ===\n");
    constexpr size_t REQ_WG = static_cast<size_t>(slmgu1::NSEG) * 16u; // 144
    const KernelRes r_cand = query_kernel_res<slmgu1::XSmall3SlmGu1BarK<nvsp::IU_DEF>>(d, "slmgu1::XSmall3SlmGu1BarK");
    (void)query_kernel_res<nvsp::XSmall3SlmGu<nvsp::IU_DEF>>(d, "ref::nvsp::XSmall3SlmGu");
    if (!r_cand.ok || r_cand.priv != 0u || r_cand.spill != 0u || r_cand.max_wg < REQ_WG) {
        std::fprintf(stderr, "FAIL RESOURCE GATE: XSmall3SlmGu1BarK (ok=%d priv=%zu spill=%zu max_wg=%zu req=%zu)\n",
                     r_cand.ok ? 1 : 0, r_cand.priv, r_cand.spill, r_cand.max_wg, REQ_WG);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_slm_gu_1bar [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;
        const int do_exact = env_strict_int("BENCH_EXACT", 1, 0, 1);
        const int do_speed = env_strict_int("BENCH_SPEED", 1, 0, 1);
        const int nrounds = env_strict_int("BENCH_ROUNDS", 16, 1, 128);
        const int nbanks = env_strict_int("BENCH_BANKS", 2, 2, 4);

        Device d(card);
        bool skip_free = false;
        std::printf("bench_slm_gu_1bar [%s] card=%d dev='%s' nbanks=%d rounds=%d\n",
                    fma_tag, card, d.dev.get_info<sycl::info::device::name>().c_str(), nbanks, nrounds);

        // Stage 0: Fail-hard resource gate BEFORE allocating weight banks
        if (!check_resource_gate(d)) return 2;

        // Live VRAM preflight (includes nbanks x max nff=1152 + 36 MiB L2 flush + workspace)
        const size_t pp_gu = static_cast<size_t>(P_ROWS) * static_cast<size_t>(E_COLS);
        const size_t max_bank_bytes =
            static_cast<size_t>(NE_FULL) * static_cast<size_t>((2 * 1152) / 16) * static_cast<size_t>(E_COLS / 16) *
            static_cast<size_t>(nvsp::TB);
        const size_t peak_need = static_cast<size_t>(nbanks) * max_bank_bytes + FLUSH_BYTES + 64u * 1024u * 1024u;
        check_live_vram_preflight(d, peak_need, "peak_nff1152");

        DevBuf<uint16_t> dP(d.q, 3u * pp_gu, &skip_free);
        DevBuf<uint16_t> dP_edge(d.q, 3u * pp_gu, &skip_free);
        DevBuf<float> dEscale(d.q, NE_FULL, &skip_free);
        DevBuf<uint32_t> dFlush(d.q, FLUSH_BYTES / sizeof(uint32_t), &skip_free);
        DevBuf<uint32_t> dFsink(d.q, 1u, &skip_free);
        {
            std::mt19937_64 rng(0x56B2026ull);
            std::normal_distribution<float> nd(0.0f, 0.85f);
            std::vector<uint16_t> hP(3u * pp_gu, 0u);
            for (int r = 0; r < P_ROWS; ++r) {
                for (int c = 0; c < E_COLS; ++c) {
                    const float v = nd(rng) * ((rng() % 64u == 0u) ? 6.0f : 1.0f);
                    uint16_t a = 0, b = 0, cc = 0;
                    nvsp::slm_split3_host(v, a, b, cc);
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(E_COLS) + static_cast<size_t>(c);
                    hP[off] = a;
                    hP[pp_gu + off] = b;
                    hP[2u * pp_gu + off] = cc;
                }
            }
            upload_chunked(d.q, dP.data(), hP.data(), hP.size(), &skip_free);

            std::vector<uint16_t> hPe = hP;
            auto set_row_val = [&](int r, float v) {
                uint16_t a = 0, b = 0, cc = 0;
                nvsp::slm_split3_host(v, a, b, cc);
                for (int c = 0; c < E_COLS; ++c) {
                    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(E_COLS) + static_cast<size_t>(c);
                    hPe[off] = a;
                    hPe[pp_gu + off] = b;
                    hPe[2u * pp_gu + off] = cc;
                }
            };
            set_row_val(0, -0.0f);
            set_row_val(1, std::numeric_limits<float>::quiet_NaN());
            set_row_val(2, 1.0e30f);
            set_row_val(3, -1.0e30f);
            set_row_val(4, 1.0e-38f);
            upload_chunked(d.q, dP_edge.data(), hPe.data(), hPe.size(), &skip_free);

            std::vector<float> hes(NE_FULL);
            for (int e = 0; e < NE_FULL; ++e) hes[static_cast<size_t>(e)] = 0.6f + 0.015f * static_cast<float>(e % 17);
            upload_chunked(d.q, dEscale.data(), hes.data(), hes.size(), &skip_free);

            std::vector<uint32_t> hF(dFlush.size(), 0x13572468u);
            upload_chunked(d.q, dFlush.data(), hF.data(), hF.size(), &skip_free);
        }

        std::vector<DevTileMeta> layer_meta;
        layer_meta.reserve(LAYERS_44);
        for (int il = 0; il < LAYERS_44; ++il) layer_meta.emplace_back(d.q, &skip_free);
        DevTileMeta exact_meta(d.q, &skip_free);

        int total_exact_pass = 0;
        int total_exact_fail = 0;

        const std::array<int, 4> nff_list = {1152, 576, 320, 256};
        for (int nff : nff_list) {
            const char *role = (nff == 1152) ? "1xB70"
                             : (nff == 576)  ? "TP=2"
                             : (nff == 320)  ? "TP=4_r01"
                                             : "TP=4_r23";
            std::printf("\n==================== nff = %d (%s, nrb = %d, %d cold banks) ====================\n",
                        nff, role, nff / 16, nbanks);

            std::vector<PackedBank> banks;
            banks.reserve(static_cast<size_t>(nbanks));
            for (int b = 0; b < nbanks; ++b) {
                banks.push_back(make_packed_bank(
                    d.q, nff, NE_FULL, 0x56B00000ull + static_cast<uint64_t>(nff) * 16u + static_cast<uint64_t>(b),
                    &skip_free));
            }

            // Physical prefix + 3*hpp + physical suffix guards on BOTH dHp_ref & dHp_cand!
            const size_t hpp = static_cast<size_t>(HP_ROWS) * static_cast<size_t>(nff);
            const size_t hp_tot = CANARY_ELEMS + 3u * hpp + CANARY_ELEMS;
            DevBuf<uint16_t> dHp_ref(d.q, hp_tot, &skip_free);
            DevBuf<uint16_t> dHp_cand(d.q, hp_tot, &skip_free);
            uint16_t *hp_ref_base = dHp_ref.data() + CANARY_ELEMS;
            uint16_t *hp_cand_base = dHp_cand.data() + CANARY_ELEMS;
            std::vector<uint16_t> hPoisonRef(hp_tot, CANARY_REF);
            std::vector<uint16_t> hPoisonCand(hp_tot, CANARY_CAND);
            std::vector<uint16_t> hRef(hp_tot), hCand(hp_tot);

            // ---- Stage 1: GPU 0-ULP Bit-Exactness (ALL cnt 1..16 + one=true multipass + special values + guards) ----
            if (do_exact) {
                int pass = 0, fail = 0;
                const CertView cv = CertView::from(banks[0].cert);

                auto run_pair = [&](const TileMeta &tm, int launch_tiles, const uint16_t *p_ptr, bool one, bool use_es,
                                    float lb, const char *tag) {
                    exact_meta.upload(d.q, tm, &skip_free);
                    upload_chunked(d.q, dHp_ref.data(), hPoisonRef.data(), hp_tot, &skip_free);
                    upload_chunked(d.q, dHp_cand.data(), hPoisonCand.data(), hp_tot, &skip_free);

                    slmgu1::ViewArgs a_ref{};
                    a_ref.cert = cv;
                    a_ref.cols = E_COLS;
                    a_ref.nff = nff;
                    a_ref.tiles = launch_tiles;
                    a_ref.g = exact_meta.view();
                    a_ref.P = p_ptr;
                    a_ref.pp = pp_gu;
                    a_ref.p_cap = 3u * pp_gu;
                    a_ref.p_rows = P_ROWS;
                    a_ref.one = one;
                    a_ref.escale = use_es ? dEscale.data() : nullptr;
                    a_ref.escale_cap = use_es ? static_cast<size_t>(NE_FULL) : 0u;
                    a_ref.beta = 1.702f;
                    a_ref.lb = lb;
                    a_ref.Hp = hp_ref_base;
                    a_ref.hpp = hpp;
                    a_ref.hp_cap = 3u * hpp;
                    a_ref.hp_rows = HP_ROWS;

                    slmgu1::ViewArgs a_cand = a_ref;
                    a_cand.Hp = hp_cand_base;

                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        nvsp::launch_small3_slm_gu<nvsp::IU_DEF>(d.q, nvsp::Small3SlmGuPlan::make(a_ref));
                        slmgu1::launch<nvsp::IU_DEF>(d.q, slmgu1::Plan::make(a_cand));
                        wait_checked(d.q, &skip_free);
                    }

                    download_sync(d.q, hRef.data(), dHp_ref.data(), hp_tot, &skip_free);
                    download_sync(d.q, hCand.data(), dHp_cand.data(), hp_tot, &skip_free);

                    // Compute exact active row mask matching kernel metadata guards
                    std::array<bool, HP_ROWS> row_active{};
                    bool any_active = false;
                    for (int t = 0; t < launch_tiles; ++t) {
                        if (tm.ntiles <= 0 || t >= tm.ntiles) continue;
                        const int cnt = tm.tn[static_cast<size_t>(t)];
                        if (cnt <= 0 || cnt > slmgu1::TILE_MAX) continue;
                        const int last_sub = (cnt > slmgu1::MMAX) ? slmgu1::MMAX : 0;
                        const int p_need = one ? s3p::width_of(slmgu1::MMAX, nvsp::imin(slmgu1::MMAX, cnt))
                                               : (last_sub + s3p::width_of(slmgu1::MMAX, cnt - last_sub));
                        const int hp_s0 = tm.ts0[static_cast<size_t>(t)];
                        const int s0 = one ? 0 : hp_s0;
                        if (s0 < 0 || s0 > P_ROWS - p_need) continue;
                        if (hp_s0 < 0 || hp_s0 > HP_ROWS - cnt) continue;
                        const int raw_e = tm.texp[static_cast<size_t>(t)];
                        if (use_es && (raw_e < 0 || raw_e >= NE_FULL)) continue;
                        for (int r = 0; r < cnt; ++r) {
                            row_active[static_cast<size_t>(hp_s0 + r)] = true;
                            any_active = true;
                        }
                    }

                    bool ok = true;
                    const char *why = "";
                    // Check physical prefix and suffix guards
                    for (size_t i = 0; i < CANARY_ELEMS && ok; ++i) {
                        if (hRef[i] != CANARY_REF || hCand[i] != CANARY_CAND) {
                            ok = false;
                            why = "prefix guard clobbered";
                        }
                    }
                    for (size_t i = CANARY_ELEMS + 3u * hpp; i < hp_tot && ok; ++i) {
                        if (hRef[i] != CANARY_REF || hCand[i] != CANARY_CAND) {
                            ok = false;
                            why = "suffix guard clobbered";
                        }
                    }
                    // Check EVERY row across ALL 3 planes with distinct poisons for inactive rows
                    bool wrote_non_poison = false;
                    for (int pl = 0; pl < 3 && ok; ++pl) {
                        const size_t pl_off = CANARY_ELEMS + static_cast<size_t>(pl) * hpp;
                        for (int r = 0; r < HP_ROWS && ok; ++r) {
                            const size_t r_off = pl_off + static_cast<size_t>(r) * static_cast<size_t>(nff);
                            if (row_active[static_cast<size_t>(r)]) {
                                for (int c = 0; c < nff; ++c) {
                                    const uint16_t vr = hRef[r_off + static_cast<size_t>(c)];
                                    const uint16_t vc = hCand[r_off + static_cast<size_t>(c)];
                                    if (vr != vc) {
                                        ok = false;
                                        why = "active row bit mismatch";
                                        break;
                                    }
                                    if (vc != CANARY_CAND && vr != CANARY_REF) wrote_non_poison = true;
                                }
                            } else {
                                for (int c = 0; c < nff; ++c) {
                                    if (hRef[r_off + static_cast<size_t>(c)] != CANARY_REF ||
                                        hCand[r_off + static_cast<size_t>(c)] != CANARY_CAND) {
                                        ok = false;
                                        why = "inactive row clobbered";
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (ok && any_active && !wrote_non_poison) {
                        ok = false;
                        why = "active rows stayed equal to poison";
                    }

                    if (ok) {
                        ++pass;
                    } else {
                        ++fail;
                        std::fprintf(stderr, "EXACT FAIL nff=%d %s (%s)\n", nff, tag, why);
                    }
                };

                // Exhaustive ALL cnt in 1..16 (single-pass 1..8 AND multi-pass 9..16!)
                for (int cnt = 1; cnt <= 16; ++cnt) {
                    TileMeta tm{};
                    tm.ntiles = 1;
                    tm.texp[0] = (cnt * 7) % NE_FULL;
                    tm.ts0[0] = 3; // non-zero s0 checks leading & trailing row poisons
                    tm.tn[0] = cnt;
                    const bool one = (cnt == 1 || cnt == 4 || cnt == 5 || cnt == 8 || cnt == 10 || cnt == 16);
                    const bool use_es = (cnt != 3 && cnt != 11);
                    const float lb = (cnt % 2 == 0) ? 4.0f : 0.0f;
                    const std::string tag = "cnt=" + std::to_string(cnt) + (one ? "_one1" : "_one0");
                    run_pair(tm, 1, dP.data(), one, use_es, lb, tag.c_str());
                }

                // Special-value activation cases (-0, NaN, +-1e30, subnormals) across boundary scnt in {1, 4, 5, 8}
                for (int cnt : {1, 4, 5, 8}) {
                    TileMeta tm{};
                    tm.ntiles = 1;
                    tm.texp[0] = cnt;
                    tm.ts0[0] = 0;
                    tm.tn[0] = cnt;
                    const std::string tag = "special_cnt=" + std::to_string(cnt);
                    run_pair(tm, 1, dP_edge.data(), false, true, 4.0f, tag.c_str());
                }

                // Exhaustive guarded/invalid tiles (neg exp, OOB exp, cnt=0, cnt=17, neg s0, s0+cnt>p_rows, t>=nt)
                {
                    TileMeta tm{};
                    tm.ntiles = 6; // launch_tiles = 7 -> tile 6 tests inactive launched tile (t >= nt)!
                    tm.texp[0] = -1;      tm.ts0[0] = 0;          tm.tn[0] = 2;  // negative expert (escale != null)
                    tm.texp[1] = NE_FULL; tm.ts0[1] = 2;          tm.tn[1] = 2;  // OOB expert (escale != null)
                    tm.texp[2] = 0;       tm.ts0[2] = 4;          tm.tn[2] = 0;  // cnt == 0
                    tm.texp[3] = 0;       tm.ts0[3] = 4;          tm.tn[3] = 17; // cnt > 16
                    tm.texp[4] = 0;       tm.ts0[4] = -2;         tm.tn[4] = 2;  // negative s0
                    tm.texp[5] = 0;       tm.ts0[5] = P_ROWS - 2; tm.tn[5] = 4;  // s0 + cnt > p_rows
                    tm.texp[6] = 0;       tm.ts0[6] = 10;         tm.tn[6] = 3;  // valid-looking but t >= nt!
                    run_pair(tm, 7, dP.data(), false, true, 4.0f, "guarded_all_7");
                }

                std::printf("Stage 1 Exactness [nff=%d, %s]: %d PASS, %d FAIL\n", nff, fma_tag, pass, fail);
                total_exact_pass += pass;
                total_exact_fail += fail;
                if (fail != 0) return 1;
            }

            // ---- Stage 2: 16-Round Cold-L2 Paired-ABBA (44 layers/step across 3 routing regimes) ----
            if (do_speed) {
                upload_chunked(d.q, dHp_ref.data(), hPoisonRef.data(), hp_tot, &skip_free);
                upload_chunked(d.q, dHp_cand.data(), hPoisonRef.data(), hp_tot, &skip_free);

                std::printf("Stage 2 Speed (%d-round 4-half ABBA + 36 MiB L2 flush/half, %d layers/step, %d banks = %.1f MiB):\n",
                            nrounds, LAYERS_44, nbanks,
                            static_cast<double>(nbanks) * static_cast<double>(banks[0].w.bytes()) / (1024.0 * 1024.0));
                std::printf("  %-16s  %9s  %9s  %9s  %8s  %8s  %s\n",
                            "Regime", "Inc(ms)", "1Bar(ms)", "Delta", "Speedup", "ABBA", "Checksum");

                for (Regime reg : {REG_DISJOINT_1, REG_ZIPF_M8, REG_OVERLAP_8}) {
                    int ntiles_grid = 0;
                    for (int il = 0; il < LAYERS_44; ++il) {
                        const TileMeta tm = build_regime_meta(reg, il);
                        layer_meta[static_cast<size_t>(il)].upload(d.q, tm, &skip_free);
                        ntiles_grid = tm.ntiles;
                    }

                    auto make_layer_args = [&](int il, int b, uint16_t *hp_ptr) {
                        slmgu1::ViewArgs a{};
                        a.cert = CertView::from(banks[static_cast<size_t>(b)].cert);
                        a.cols = E_COLS;
                        a.nff = nff;
                        a.tiles = ntiles_grid;
                        a.g = layer_meta[static_cast<size_t>(il)].view();
                        a.P = dP.data();
                        a.pp = pp_gu;
                        a.p_cap = 3u * pp_gu;
                        a.p_rows = P_ROWS;
                        a.one = false;
                        a.escale = dEscale.data();
                        a.escale_cap = NE_FULL;
                        a.beta = 1.702f;
                        a.lb = 4.0f;
                        a.Hp = hp_ptr;
                        a.hpp = hpp;
                        a.hp_cap = 3u * hpp;
                        a.hp_rows = HP_ROWS;
                        return a;
                    };

                    auto run_inc_44 = [&](int b0) -> double {
                        QueueDrainGuard drain{d.q, &skip_free};
                        run_l2_flush(d.q, dFlush, dFsink, &skip_free);
                        const double t0 = ink::now_s();
                        for (int il = 0; il < LAYERS_44; ++il) {
                            const int b = (b0 + il) % nbanks;
                            const auto plan = nvsp::Small3SlmGuPlan::make(make_layer_args(il, b, hp_ref_base));
                            nvsp::launch_small3_slm_gu<nvsp::IU_DEF>(d.q, plan);
                        }
                        wait_checked(d.q, &skip_free);
                        return (ink::now_s() - t0) * 1e3;
                    };

                    auto run_cand_44 = [&](int b0) -> double {
                        QueueDrainGuard drain{d.q, &skip_free};
                        run_l2_flush(d.q, dFlush, dFsink, &skip_free);
                        const double t0 = ink::now_s();
                        for (int il = 0; il < LAYERS_44; ++il) {
                            const int b = (b0 + il) % nbanks;
                            const auto plan = slmgu1::Plan::make(make_layer_args(il, b, hp_cand_base));
                            slmgu1::launch<nvsp::IU_DEF>(d.q, plan);
                        }
                        wait_checked(d.q, &skip_free);
                        return (ink::now_s() - t0) * 1e3;
                    };

                    // Warmup
                    (void)run_inc_44(0);
                    (void)run_cand_44(0);

                    std::vector<double> inc_ms, cand_ms;
                    inc_ms.reserve(static_cast<size_t>(nrounds));
                    cand_ms.reserve(static_cast<size_t>(nrounds));
                    int wins = 0;
                    bool csum_ok = true;

                    // True 4-half paired-ABBA per round: A(b0) -> B(b0) -> B(b1) -> A(b1), 36 MiB L2 flush before each half
                    for (int r = 0; r < nrounds; ++r) {
                        const int b0 = (r * 2) % nbanks;
                        const int b1 = (r * 2 + 1) % nbanks;

                        const double ta1 = run_inc_44(b0);
                        download_sync(d.q, hRef.data(), hp_ref_base, 3u * hpp, &skip_free);
                        const uint64_t ha1 = fnv1a_u64(hRef.data(), 3u * hpp * sizeof(uint16_t));

                        const double tb1 = run_cand_44(b0);
                        download_sync(d.q, hCand.data(), hp_cand_base, 3u * hpp, &skip_free);
                        const uint64_t hb1 = fnv1a_u64(hCand.data(), 3u * hpp * sizeof(uint16_t));

                        const double tb2 = run_cand_44(b1);
                        download_sync(d.q, hCand.data(), hp_cand_base, 3u * hpp, &skip_free);
                        const uint64_t hb2 = fnv1a_u64(hCand.data(), 3u * hpp * sizeof(uint16_t));

                        const double ta2 = run_inc_44(b1);
                        download_sync(d.q, hRef.data(), hp_ref_base, 3u * hpp, &skip_free);
                        const uint64_t ha2 = fnv1a_u64(hRef.data(), 3u * hpp * sizeof(uint16_t));

                        if (ha1 != hb1 || ha2 != hb2) csum_ok = false;
                        const double ti = 0.5 * (ta1 + ta2);
                        const double tc = 0.5 * (tb1 + tb2);
                        inc_ms.push_back(ti);
                        cand_ms.push_back(tc);
                        if (tc < ti) ++wins;
                    }

                    const double med_i = median_val(inc_ms);
                    const double med_c = median_val(cand_ms);
                    const double delta = med_c - med_i;
                    const double pct = (med_i > 0.0) ? ((med_i - med_c) / med_i * 100.0) : 0.0;
                    std::printf("  %-16s  %9.4f  %9.4f  %+9.4f  %+7.2f%%  %2d/%-2d    %s\n",
                                regime_name(reg), med_i, med_c, delta, pct, wins, nrounds,
                                csum_ok ? "EXACT" : "MISMATCH");
                    if (!csum_ok) return 1;
                }
            }
        }

        wait_checked(d.q, &skip_free);
        std::printf("\nALL DONE [%s] (total_exact=%d PASS, %d FAIL)\n", fma_tag, total_exact_pass, total_exact_fail);
        return total_exact_fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
