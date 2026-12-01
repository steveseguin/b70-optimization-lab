// bench_nff_split.cpp: Standalone Tier-1 Card-0 GPU exactness, strict 0-spill verification, and paired-ABBA
// cold-weight microbenchmark for Mega-Win #54 Track A (n_ff-Split Row/Col-Parallel MoE TP):
//   - NVSP ns=4 GPU packer/certifier (CensusK/PackK/CertK) + UnpackScalesK (byte-exact + tail canary)
//   - XSmall3SlmGu & XSmall3SlmDn<IU, NSEG> for NSEG in {1, 2, 3, 5} (nff_loc in {256, 320, 576, 1152})
//   - XSmallQSlmGu & XSmallQSlmDn<F, NSEG> for F in {F_Q5_0, F_IQ4_NL} and NSEG in {1, 2, 3, 5}
//   - TP2LocalCombineSegK<NSEG> for NSEG in {1, 2, 3, 5} + TP2LocalCombineFlatK + TP2PrefillCombineK ([0,128))
//   - Exact 0-ULP batch invariance M=1 == M=2 == M=4 == M=8 == Prefill across all nff_loc in {256, 320, 576, 1152}
//   - Matched-input fair paired-ABBA: Incumbent expert-split TP=4/TP=2 natural straggler vs Win #54 n_ff-split
//     derived from the EXACT SAME full 128-expert weight tensor and EXACT SAME natural token routing tables
//
// Hardware safety:
//   - Single-card Card 0 (ZERO GPU P2P, ZERO pinned/USM-host/shared memory, ZERO mlock).
//   - Live free-VRAM preflight BEFORE allocating weights; <= 32 MiB chunked uploads with RAII QueueDrainGuard.
//   - Fail-hard 0 B private / 0 B spill runtime resource gate across ALL candidate & packer/unpack kernels.
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_nff_split.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_nff_split.cpp
//
// Usage (after AOT build):
//   bench_nff_split [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16

#include "../src/nff_split_plan.hpp"
#include "../src/xmx_nvfp4_scale_pack_ext.hpp"
#include "../src/xmx_nvfp4_slm.hpp"
#include "../src/xmx_moe_fold_opt.hpp"
#include "../src/xmx_q_slm.hpp"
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
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace ink;

namespace {

constexpr int E_DIM = 2304;
constexpr int NFF_FULL = 1152;
constexpr int NE_FULL = 128;
constexpr int NU_SLOTS = 8;
constexpr int MMAX = 8;
constexpr int KMAX = MMAX * NU_SLOTS;                // 64
constexpr int P_ROWS = KMAX + 16;                    // 80 (generous MMAX padding slack)
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u; // <= 32 MiB chunked upload
constexpr uint32_t POISON_F32 = 0x7fc0deadU;
constexpr uint16_t CANARY_U16 = 0xA55Au;
constexpr uint32_t CANARY_U32 = 0xA5A5A5A5u;

// RAII drain guard ensuring no queued memcpy references a destroyed host buffer on exception unwind.
struct QueueDrainGuard {
    sycl::queue &q;
    ~QueueDrainGuard() noexcept {
        try {
            q.wait();
        } catch (...) {
        }
    }
};

// RAII single-device allocation owner via direct sycl::aligned_alloc_device / sycl::free (NOT registered in
// Device::owned, so if q.wait() fails during unwind, skipping sycl::free genuinely prevents ~Device() from
// freeing a potentially-active device pointer!).
template <class T>
struct DevBuf {
    Device *dev = nullptr;
    T *ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    DevBuf(Device &d, size_t n) : dev(&d), count(n) {
        const size_t bytes = std::max<size_t>(1u, n) * sizeof(T);
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, bytes, d.dev, d.ctx));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : dev(o.dev), ptr(o.ptr), count(o.count) {
        o.dev = nullptr;
        o.ptr = nullptr;
        o.count = 0;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            dev = o.dev;
            ptr = o.ptr;
            count = o.count;
            o.dev = nullptr;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (dev && ptr) {
            bool drained = true;
            try {
                dev->q.wait();
            } catch (...) {
                drained = false;
            }
            if (drained) {
                sycl::free(ptr, dev->ctx);
            } else {
                std::fprintf(stderr, "WARN: DevBuf drain failed during unwind; skipping sycl::free to avoid active-buffer UAF\n");
            }
        }
        dev = nullptr;
        ptr = nullptr;
        count = 0;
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
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range [" +
                                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return static_cast<int>(v);
}

int env_strict_int(const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    if (!v) return def;
    return parse_strict_int(name, v, lo, hi);
}

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

template <class T>
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t count) {
    if (count == 0u) return;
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
    if (count == 0u) return;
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
        try {
            nargs = k.get_info<sycl::info::kernel::num_args>();
        } catch (...) {
        }
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("R. %-34s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-34s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return KernelRes{priv, spill};
    } catch (const std::exception &e) {
        std::printf("R. %-34s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

void preflight_vram(Device &d, size_t need_bytes, const char *stage) {
    if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
        throw std::runtime_error(std::string("VRAM preflight failed (aspect ext_intel_free_memory unsupported) for ") + stage);
    }
    const size_t free_b = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
    const size_t req_b = need_bytes + (256ull << 20);
    std::printf("[VRAM preflight %s] need=%.1f MiB (+256 MiB margin = %.1f MiB) free=%.1f MiB\n",
                stage, static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                static_cast<double>(req_b) / (1024.0 * 1024.0),
                static_cast<double>(free_b) / (1024.0 * 1024.0));
    if (free_b < req_b) {
        throw std::runtime_error(std::string("Insufficient free VRAM for ") + stage);
    }
}

double median_val(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// Position-keyed deterministic NVFP4 element generator (exact coordinate-consistent slicing of one full 128-expert tensor!):
// Every (e, glob_blk, glob_step, r) produces the exact same 64-bit code word and UE4M3 scale byte regardless of
// whether the tensor is full n_ff=1152 or an n_ff-split shard [f0, f0 + nff_loc), while hitting ALL widths {0,4,5,6,8}.
inline uint64_t nvfp4_code_at(uint64_t seed, int e, int glob_blk, int glob_step, int r) noexcept {
    const uint64_t key = seed ^ (static_cast<uint64_t>(e) << 40) ^ (static_cast<uint64_t>(glob_blk) << 24) ^
                         (static_cast<uint64_t>(glob_step) << 8) ^ static_cast<uint64_t>(r);
    return splitmix64(key);
}

inline uint8_t nvfp4_scale_at(uint64_t seed, int e, int glob_blk, int glob_step, int r) noexcept {
    const int g = glob_step / nvsp::SEG;
    const int tier = (glob_blk + e + g) % 5;
    const uint8_t base = static_cast<uint8_t>(0x30u + ((glob_blk * 7 + g * 13 + e * 5) & 0x3Fu));
    const uint8_t span = (tier == 0) ? 0u : (tier == 1) ? 11u : (tier == 2) ? 25u : (tier == 3) ? 55u : 90u;
    if (span == 0u) return base;
    const uint64_t key = (seed ^ 0x517cc1b727220a95ull) ^ (static_cast<uint64_t>(e) << 40) ^
                         (static_cast<uint64_t>(glob_blk) << 24) ^ (static_cast<uint64_t>(glob_step) << 8) ^
                         static_cast<uint64_t>(r);
    const uint8_t off = static_cast<uint8_t>(splitmix64(key) % (span + 1u));
    return static_cast<uint8_t>(std::min<int>(126, static_cast<int>(base) + static_cast<int>(off)));
}

// Fill canonical SOA-4 NVFP4 tile chunk for either GU (gate=[f0..f0+nff_loc), up=[NFF_FULL+f0..)) or DN (cols=[f0..f0+nff_loc)).
void fill_nvfp4_slice_chunk(uint8_t *dst, const nvsp::Geo &geo, int e_start, int e_cnt,
                            bool is_gu, int f0, uint64_t seed) {
    const int nrb_half = geo.nblk / 2;
    const int blk_f0 = f0 / 16;
    const int step_f0 = f0 / 16;
    for (int ei = 0; ei < e_cnt; ++ei) {
        const int e = e_start + ei;
        uint8_t *te = dst + static_cast<size_t>(ei) * geo.estride;
        for (int b = 0; b < geo.nblk; ++b) {
            const int glob_blk = is_gu
                ? ((b < nrb_half) ? (blk_f0 + b) : (NFF_FULL / 16 + blk_f0 + (b - nrb_half)))
                : b;
            uint8_t *blk = te + static_cast<size_t>(b) * static_cast<size_t>(geo.steps) * nvsp::TB;
            for (int k = 0; k < geo.steps; ++k) {
                const int glob_step = is_gu ? k : (step_f0 + k);
                const int s = k & (nvsp::TP - 1);
                uint8_t *pb = blk + static_cast<size_t>(k - s) * nvsp::TB;
                for (int r = 0; r < 16; ++r) {
                    const uint64_t cw = nvfp4_code_at(seed, e, glob_blk, glob_step, r);
                    std::memcpy(pb + static_cast<size_t>(s) * 128u + static_cast<size_t>(r) * 8u, &cw, 8);
                    pb[512 + 4 * r + s] = nvfp4_scale_at(seed, e, glob_blk, glob_step, r);
                }
            }
        }
    }
}

struct Nvfp4PackedBank {
    DevBuf<uint8_t> dev_W;
    nvsp::Cert cert;
};

Nvfp4PackedBank build_nvfp4_packed_bank(Device &d, int rows, int cols, int ne, bool is_gu, int f0, uint64_t seed) {
    nvsp::Geo geo{};
    const size_t estride = static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 16) * static_cast<size_t>(nvsp::TB);
    if (const char *err = nvsp::Geo::make(rows, cols, ne, estride, geo))
        throw std::runtime_error(std::string("nvsp::Geo::make failed: ") + err);
    Nvfp4PackedBank bank;
    bank.dev_W = DevBuf<uint8_t>(d, geo.tensor_bytes);

    constexpr int CHUNK_EXP = 8;
    std::vector<uint8_t> hchunk(static_cast<size_t>(std::min(CHUNK_EXP, ne)) * geo.estride);
    for (int e0 = 0; e0 < ne; e0 += CHUNK_EXP) {
        const int n = std::min(CHUNK_EXP, ne - e0);
        fill_nvfp4_slice_chunk(hchunk.data(), geo, e0, n, is_gu, f0, seed);
        upload_chunked(d.q, bank.dev_W.ptr + static_cast<size_t>(e0) * geo.estride, hchunk.data(),
                       static_cast<size_t>(n) * geo.estride);
    }

    DevBuf<uint8_t> tmp(d, geo.estride);
    const size_t scratch_u32 = static_cast<size_t>(geo.ne) * static_cast<size_t>(geo.nblk) *
                               static_cast<size_t>(geo.ngroups) + 2u;
    DevBuf<uint32_t> scratch(d, scratch_u32);
    bank.cert = nvsp::pack_tensor(d.q, bank.dev_W.ptr, geo, nvsp::Arm::SEP_PACK, tmp.ptr, geo.estride,
                                  scratch.ptr, scratch_u32);
    if (!bank.cert.ok) {
        throw std::runtime_error("GPU nvsp::pack_tensor SEP_PACK failed: " + bank.cert.why);
    }
    return bank;
}

template <int F>
void fill_xq_chunk(uint8_t *dst, size_t estride, int e_cnt, int nblk, int cols, uint64_t seed) {
    using LF = xqs::Lay<F>;
    std::mt19937_64 rng(seed);
    const int nb = cols / 32;
    const size_t r16 = LF::rb16(cols);
    for (int e = 0; e < e_cnt; ++e) {
        uint8_t *We = dst + static_cast<size_t>(e) * estride;
        for (int blk = 0; blk < nblk; ++blk) {
            uint8_t *wb = We + static_cast<size_t>(blk) * r16;
            for (int b = 0; b < nb; ++b) {
                uint8_t *u = wb + LF::unit(b);
                for (int ln = 0; ln < 16; ++ln) {
                    const uint64_t c0 = rng(), c1 = rng();
                    std::memcpy(u + 8 * ln, &c0, 8);
                    std::memcpy(u + 128 + 8 * ln, &c1, 8);
                    if constexpr (LF::HB) {
                        const uint32_t hb = static_cast<uint32_t>(rng());
                        std::memcpy(u + 256 + 4 * ln, &hb, 4);
                    }
                    if constexpr (F == xqs::F_IQ4_XS) {
                        const int8_t ls = static_cast<int8_t>(static_cast<int>(rng() % 31u) - 15);
                        u[LF::RD0 + ln] = static_cast<uint8_t>(ls);
                    } else {
                        const uint16_t rd = static_cast<uint16_t>(0x2400u + (rng() & 0x13FFu));
                        std::memcpy(u + LF::RD0 + 2 * ln, &rd, 2);
                    }
                }
            }
            if constexpr (LF::GD) {
                const int ng = nb / 8;
                for (int g = 0; g < ng; ++g) {
                    uint8_t *ga = wb + LF::garea(g * 8);
                    for (int ln = 0; ln < 16; ++ln) {
                        if constexpr (LF::KQ) {
                            const uint16_t d16 = static_cast<uint16_t>(0x2400u + (rng() & 0x0FFFu));
                            const uint16_t dm16 = static_cast<uint16_t>(0x2200u + (rng() & 0x07FFu));
                            const uint32_t gd = static_cast<uint32_t>(d16) | (static_cast<uint32_t>(dm16) << 16);
                            std::memcpy(ga + 4 * ln, &gd, 4);
                        } else {
                            const uint16_t d16 = static_cast<uint16_t>(0x2400u + (rng() & 0x0FFFu));
                            std::memcpy(ga + 2 * ln, &d16, 2);
                        }
                    }
                }
            }
        }
    }
}

template <int F>
DevBuf<uint8_t> build_xq_bank(Device &d, int rows, int cols, int ne, uint64_t seed, size_t &out_estride) {
    using LF = xqs::Lay<F>;
    out_estride = static_cast<size_t>(rows / 16) * LF::rb16(cols);
    DevBuf<uint8_t> buf(d, static_cast<size_t>(ne) * out_estride);
    constexpr int CHUNK_EXP = 8;
    std::vector<uint8_t> hchunk(static_cast<size_t>(std::min(CHUNK_EXP, ne)) * out_estride);
    for (int e0 = 0; e0 < ne; e0 += CHUNK_EXP) {
        const int n = std::min(CHUNK_EXP, ne - e0);
        fill_xq_chunk<F>(hchunk.data(), out_estride, n, rows / 16, cols,
                         seed + static_cast<uint64_t>(e0) * 131u);
        upload_chunked(d.q, buf.ptr + static_cast<size_t>(e0) * out_estride, hchunk.data(),
                       static_cast<size_t>(n) * out_estride);
    }
    return buf;
}

struct MasterRouting {
    std::vector<int32_t> ids; // [MMAX * NU_SLOTS]
    std::vector<float> wts;   // [MMAX * NU_SLOTS]
};

MasterRouting make_master_routing(uint64_t seed) {
    MasterRouting mr;
    mr.ids.resize(KMAX);
    mr.wts.resize(KMAX);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);
    for (int t = 0; t < MMAX; ++t) {
        std::array<int, NU_SLOTS> picked{};
        for (int k = 0; k < NU_SLOTS; ++k) {
            int cand = 0;
            while (true) {
                cand = static_cast<int>(rng() % static_cast<uint64_t>(NE_FULL));
                bool dup = false;
                for (int j = 0; j < k; ++j)
                    if (picked[static_cast<size_t>(j)] == cand) dup = true;
                if (!dup) break;
            }
            picked[static_cast<size_t>(k)] = cand;
            mr.ids[static_cast<size_t>(t * NU_SLOTS + k)] = cand;
            mr.wts[static_cast<size_t>(t * NU_SLOTS + k)] = wdist(rng);
        }
    }
    return mr;
}

struct HostRoute {
    int M = 0;
    int K = 0;
    int e_lo = 0;
    int e_hi = NE_FULL;
    int ntiles = 0;
    int k_live = 0;
    std::vector<int32_t> ids;
    std::vector<float> wts;
    std::vector<int32_t> tile_exp;
    std::vector<int32_t> tile_s0;
    std::vector<int32_t> tile_n;
    std::vector<int32_t> slots;
    std::vector<int32_t> sloc;
};

// Build filtered routing for tokens [tok0, tok0 + M) over expert range [e_lo, e_hi) from the EXACT same MasterRouting.
HostRoute filter_master_route(const MasterRouting &mr, int tok0, int M, int e_lo, int e_hi, bool single_row_tiles = false) {
    HostRoute r;
    r.M = M;
    r.K = M * NU_SLOTS;
    r.e_lo = e_lo;
    r.e_hi = e_hi;
    r.ids.assign(mr.ids.begin() + static_cast<ptrdiff_t>(tok0 * NU_SLOTS),
                 mr.ids.begin() + static_cast<ptrdiff_t>((tok0 + M) * NU_SLOTS));
    r.wts.assign(mr.wts.begin() + static_cast<ptrdiff_t>(tok0 * NU_SLOTS),
                 mr.wts.begin() + static_cast<ptrdiff_t>((tok0 + M) * NU_SLOTS));
    r.tile_exp.assign(KMAX, 0);
    r.tile_s0.assign(KMAX, 0);
    r.tile_n.assign(KMAX, 0);
    r.slots.assign(KMAX, 0);
    r.sloc.assign(static_cast<size_t>(r.K), -1);

    if (single_row_tiles) {
        int nt = 0;
        for (int s = 0; s < r.K; ++s) {
            const int e = r.ids[static_cast<size_t>(s)];
            if (e < e_lo || e >= e_hi) continue;
            r.tile_exp[static_cast<size_t>(nt)] = e;
            r.tile_s0[static_cast<size_t>(nt)] = nt;
            r.tile_n[static_cast<size_t>(nt)] = 1;
            r.slots[static_cast<size_t>(nt)] = s;
            r.sloc[static_cast<size_t>(s)] = (nt << 4) | 0;
            ++nt;
        }
        r.ntiles = nt;
        r.k_live = nt;
        return r;
    }

    std::vector<std::vector<int32_t>> buckets(NE_FULL);
    for (int s = 0; s < r.K; ++s) {
        const int e = r.ids[static_cast<size_t>(s)];
        if (e >= e_lo && e < e_hi) buckets[static_cast<size_t>(e)].push_back(s);
    }
    int nt = 0, pos = 0;
    for (int e = e_lo; e < e_hi; ++e) {
        const auto &b = buckets[static_cast<size_t>(e)];
        if (b.empty()) continue;
        for (size_t off = 0; off < b.size(); off += MMAX) {
            const int cnt = static_cast<int>(std::min<size_t>(MMAX, b.size() - off));
            r.tile_exp[static_cast<size_t>(nt)] = e;
            r.tile_s0[static_cast<size_t>(nt)] = pos;
            r.tile_n[static_cast<size_t>(nt)] = cnt;
            for (int j = 0; j < cnt; ++j) {
                const int32_t os = b[off + static_cast<size_t>(j)];
                r.slots[static_cast<size_t>(pos + j)] = os;
                r.sloc[static_cast<size_t>(os)] = (nt << 4) | j;
            }
            pos += cnt;
            ++nt;
        }
    }
    r.ntiles = nt;
    r.k_live = pos;
    return r;
}

// Select the natural Binomial straggler rank (max k_live across `world` disjoint expert shards of the SAME MasterRouting).
HostRoute natural_straggler_route(const MasterRouting &mr, int M, int world) {
    const int shard_e = NE_FULL / world;
    HostRoute best = filter_master_route(mr, 0, M, 0, shard_e);
    for (int rank = 1; rank < world; ++rank) {
        HostRoute cand = filter_master_route(mr, 0, M, rank * shard_e, (rank + 1) * shard_e);
        if (cand.k_live > best.k_live) best = std::move(cand);
    }
    return best;
}

struct DevRoute {
    DevBuf<int32_t> ntiles, tile_exp, tile_s0, tile_n, slots, sloc, ids;
    DevBuf<float> wts;
    int M = 0, K = 0, ntiles_h = 0, k_live = 0;

    static DevRoute upload(Device &d, const HostRoute &hr) {
        DevRoute dr;
        dr.M = hr.M; dr.K = hr.K; dr.ntiles_h = hr.ntiles; dr.k_live = hr.k_live;
        dr.ntiles = DevBuf<int32_t>(d, 1);
        dr.tile_exp = DevBuf<int32_t>(d, KMAX);
        dr.tile_s0 = DevBuf<int32_t>(d, KMAX);
        dr.tile_n = DevBuf<int32_t>(d, KMAX);
        dr.slots = DevBuf<int32_t>(d, KMAX);
        dr.sloc = DevBuf<int32_t>(d, static_cast<size_t>(hr.K));
        dr.ids = DevBuf<int32_t>(d, static_cast<size_t>(hr.K));
        dr.wts = DevBuf<float>(d, static_cast<size_t>(hr.K));
        int32_t nt = hr.ntiles;
        upload_chunked(d.q, dr.ntiles.ptr, &nt, 1);
        upload_chunked(d.q, dr.tile_exp.ptr, hr.tile_exp.data(), KMAX);
        upload_chunked(d.q, dr.tile_s0.ptr, hr.tile_s0.data(), KMAX);
        upload_chunked(d.q, dr.tile_n.ptr, hr.tile_n.data(), KMAX);
        upload_chunked(d.q, dr.slots.ptr, hr.slots.data(), KMAX);
        upload_chunked(d.q, dr.sloc.ptr, hr.sloc.data(), static_cast<size_t>(hr.K));
        upload_chunked(d.q, dr.ids.ptr, hr.ids.data(), static_cast<size_t>(hr.K));
        upload_chunked(d.q, dr.wts.ptr, hr.wts.data(), static_cast<size_t>(hr.K));
        return dr;
    }

    nvsp::detail::Tiles as_nvsp_tiles() const noexcept {
        return {ntiles.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, KMAX};
    }
    nvsp::DownTiles as_down_tiles() const noexcept {
        return {ntiles.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, slots.ptr, KMAX, KMAX};
    }
    xqs::GroupSpan as_xqs_span() const noexcept {
        return {ntiles.ptr, tile_exp.ptr, tile_s0.ptr, tile_n.ptr, KMAX};
    }
    MoeGroups as_moe() const noexcept {
        MoeGroups g{};
        g.ntiles = ntiles.ptr;
        g.tile_exp = tile_exp.ptr;
        g.tile_s0 = tile_s0.ptr;
        g.tile_n = tile_n.ptr;
        g.slots = slots.ptr;
        g.sloc = sloc.ptr;
        return g;
    }
};

// Gather per-token split3 input hP_tok[8, cols] into sorted slot order hP_sorted[pos] = hP_tok[hr.slots[pos] / 8].
void gather_sorted_split3_tokens(const std::vector<uint16_t> &hP_tok, size_t pp_tok,
                                 const HostRoute &hr, int cols,
                                 std::vector<uint16_t> &hP_sorted, size_t pp_dst) {
    std::fill(hP_sorted.begin(), hP_sorted.end(), uint16_t{0});
    for (int pos = 0; pos < hr.k_live; ++pos) {
        const int tok = hr.slots[static_cast<size_t>(pos)] / NU_SLOTS;
        for (int p = 0; p < 3; ++p) {
            std::memcpy(hP_sorted.data() + static_cast<size_t>(p) * pp_dst + static_cast<size_t>(pos) * static_cast<size_t>(cols),
                        hP_tok.data() + static_cast<size_t>(p) * pp_tok + static_cast<size_t>(tok) * static_cast<size_t>(cols),
                        static_cast<size_t>(cols) * sizeof(uint16_t));
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_nff_split [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 64) : 0;
        const bool run_exact = env_strict_int("BENCH_EXACT", 1, 0, 1) != 0;
        const bool run_speed = env_strict_int("BENCH_SPEED", 1, 0, 1) != 0;
        if (!run_exact && !run_speed)
            throw std::invalid_argument("BENCH_EXACT=0 and BENCH_SPEED=0: at least one stage must be enabled");
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 256);

        Device d(card);
        std::printf("[bench_nff_split] card=%d (%s) mode=%s rounds=%d\n",
                    card, d.dev.get_info<sycl::info::device::name>().c_str(),
#ifdef INK_NO_FMA
                    "NO_FMA",
#else
                    "FMA",
#endif
                    rounds);

        // 1. Fail-hard 0 B private & 0 B spill runtime resource gate across ALL Win #54 candidate & NVSP pack/unpack kernels
        bool res_ok = true;
        auto check_res = [&](std::optional<KernelRes> kr) {
            if (!kr.has_value() || kr->priv != 0u || kr->spill != 0u) res_ok = false;
        };
        check_res(query_kernel_res<nvsp::pk::CensusK>(d, "nvsp::pk::CensusK"));
        check_res(query_kernel_res<nvsp::pk::PackK>(d, "nvsp::pk::PackK"));
        check_res(query_kernel_res<nvsp::pk::CertK>(d, "nvsp::pk::CertK"));
        check_res(query_kernel_res<nvsp::UnpackScalesK>(d, "nvsp::UnpackScalesK"));
        check_res(query_kernel_res<nvsp::XGateS<nvsp::Arm::SEP_PACK>>(d, "nvsp::XGateS<SEP_PACK>"));
        check_res(query_kernel_res<nvsp::XDownOnlyS>(d, "nvsp::XDownOnlyS"));
        check_res(query_kernel_res<nvsp::XSmall3SlmGu<nvsp::IU_DEF>>(d, "XSmall3SlmGu"));
        check_res(query_kernel_res<nvsp::XSmall3SlmDn<nvsp::IU_DEF, 1>>(d, "XSmall3SlmDn<NSEG=1>"));
        check_res(query_kernel_res<nvsp::XSmall3SlmDn<nvsp::IU_DEF, 2>>(d, "XSmall3SlmDn<NSEG=2>"));
        check_res(query_kernel_res<nvsp::XSmall3SlmDn<nvsp::IU_DEF, 3>>(d, "XSmall3SlmDn<NSEG=3>"));
        check_res(query_kernel_res<nvsp::XSmall3SlmDn<nvsp::IU_DEF, 5>>(d, "XSmall3SlmDn<NSEG=5>"));
        check_res(query_kernel_res<xqs::XSmallQSlmGu<xqs::F_Q5_K>>(d, "XSmallQSlmGu<Q5_K>"));
        check_res(query_kernel_res<xqs::XSmallQSlmGu<xqs::F_Q4_K>>(d, "XSmallQSlmGu<Q4_K>"));
        check_res(query_kernel_res<xqs::XSmallQSlmGu<xqs::F_IQ4_XS>>(d, "XSmallQSlmGu<IQ4_XS>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_Q5_0, 1>>(d, "XSmallQSlmDn<Q5_0,NSEG=1>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_Q5_0, 2>>(d, "XSmallQSlmDn<Q5_0,NSEG=2>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_Q5_0, 3>>(d, "XSmallQSlmDn<Q5_0,NSEG=3>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_Q5_0, 5>>(d, "XSmallQSlmDn<Q5_0,NSEG=5>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_IQ4_NL, 1>>(d, "XSmallQSlmDn<IQ4_NL,NSEG=1>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_IQ4_NL, 2>>(d, "XSmallQSlmDn<IQ4_NL,NSEG=2>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_IQ4_NL, 3>>(d, "XSmallQSlmDn<IQ4_NL,NSEG=3>"));
        check_res(query_kernel_res<xqs::XSmallQSlmDn<xqs::F_IQ4_NL, 5>>(d, "XSmallQSlmDn<IQ4_NL,NSEG=5>"));
        check_res(query_kernel_res<tp2m::TP2LocalCombineSegK<1>>(d, "TP2LocalCombineSegK<1>"));
        check_res(query_kernel_res<tp2m::TP2LocalCombineSegK<2>>(d, "TP2LocalCombineSegK<2>"));
        check_res(query_kernel_res<tp2m::TP2LocalCombineSegK<3>>(d, "TP2LocalCombineSegK<3>"));
        check_res(query_kernel_res<tp2m::TP2LocalCombineSegK<5>>(d, "TP2LocalCombineSegK<5>"));
        check_res(query_kernel_res<tp2m::TP2LocalCombineFlatK>(d, "TP2LocalCombineFlatK"));
        check_res(query_kernel_res<tp2m::TP2PrefillCombineK>(d, "TP2PrefillCombineK"));
        if (!res_ok) {
            std::fprintf(stderr, "FAIL: non-zero private/spill or unverified resource query in Win #54 kernels\n");
            return 1;
        }

        // 2. Stage 1: GPU 0-ULP Exactness & Batch-Invariance Matrix (M=1 == M=2 == M=4 == M=8 == Prefill)
        if (run_exact) {
            preflight_vram(d, 720ull << 20, "EXACT");
            int checks = 0, fails = 0;
            uint64_t digest = 14695981039346656037ull;

            const size_t pp_gu = static_cast<size_t>(P_ROWS) * static_cast<size_t>(E_DIM);
            const size_t pp_tok = static_cast<size_t>(MMAX) * static_cast<size_t>(E_DIM);
            const size_t hpp_max = static_cast<size_t>(P_ROWS) * static_cast<size_t>(NFF_FULL);
            const size_t s_max_floats = static_cast<size_t>(KMAX) * 9u * static_cast<size_t>(MMAX) * static_cast<size_t>(2 * NFF_FULL);
            const size_t yk_floats = static_cast<size_t>(KMAX) * static_cast<size_t>(E_DIM);
            const size_t ytok_floats = static_cast<size_t>(MMAX) * static_cast<size_t>(E_DIM);

            DevBuf<uint16_t> dP(d, 3u * pp_gu);
            DevBuf<uint16_t> dP1(d, 3u * static_cast<size_t>(E_DIM));
            DevBuf<uint16_t> dHp_ref(d, 3u * hpp_max);
            DevBuf<uint16_t> dHp_slm(d, 3u * hpp_max);
            DevBuf<float> dS(d, s_max_floats);
            DevBuf<float> dY_ref(d, yk_floats);
            DevBuf<float> dY_slm(d, yk_floats);
            DevBuf<float> dOut_seg(d, ytok_floats);
            DevBuf<float> dOut_flat(d, ytok_floats);
            DevBuf<float> dOut_pf(d, ytok_floats);
            DevBuf<float> dEscale(d, NE_FULL);
            DevBuf<float> dX(d, static_cast<size_t>(MMAX) * static_cast<size_t>(E_DIM / 32));

            std::mt19937 rng(540001u);
            std::uniform_real_distribution<float> fdist(-1.2f, 1.2f);
            // Master 8-token input hP_tok[8, E_DIM]
            std::vector<uint16_t> hP_tok(3u * pp_tok, 0u);
            for (int t = 0; t < MMAX; ++t) {
                for (int c = 0; c < E_DIM; ++c) {
                    uint16_t a = 0, b = 0, cc = 0;
                    xqs::host::split3_host(fdist(rng), a, b, cc);
                    const size_t idx = static_cast<size_t>(t) * E_DIM + static_cast<size_t>(c);
                    hP_tok[idx] = a; hP_tok[pp_tok + idx] = b; hP_tok[2u * pp_tok + idx] = cc;
                }
            }

            std::vector<float> hEsc(NE_FULL), hX(static_cast<size_t>(MMAX) * (E_DIM / 32));
            for (float &v : hEsc) v = 0.6f + 0.3f * fdist(rng);
            for (float &v : hX) v = fdist(rng);
            upload_chunked(d.q, dEscale.ptr, hEsc.data(), hEsc.size());
            upload_chunked(d.q, dX.ptr, hX.data(), hX.size());

            const std::vector<float> hPoisonY(yk_floats, std::bit_cast<float>(POISON_F32));
            const std::vector<float> hPoisonOut(ytok_floats, std::bit_cast<float>(POISON_F32));
            const MasterRouting master_rt = make_master_routing(0x54C0FFEEull);

            for (const int nff_loc : {256, 320, 576, 1152}) {
                const int nseg_dn = nvsp::slm_dn_nseg_of(nff_loc);
                const size_t hpp = static_cast<size_t>(P_ROWS) * static_cast<size_t>(nff_loc);
                const std::vector<uint16_t> hCanHp(3u * hpp, CANARY_U16);
                const uint64_t seed_gu = 0x54A00u + static_cast<uint64_t>(nff_loc);
                const uint64_t seed_dn = 0x54B00u + static_cast<uint64_t>(nff_loc);

                // --- (A) NVFP4 exactness: GPU SEP_PACK (ns=4/8/16) + UnpackScalesK byte-exact + tail canary
                //         + M=1 == M=2 == M=4 == M=8 == Prefill 0-ULP batch invariance ---
                {
                    auto b_gu = build_nvfp4_packed_bank(d, 2 * nff_loc, E_DIM, NE_FULL, true, 0, seed_gu);
                    auto b_dn = build_nvfp4_packed_bank(d, E_DIM, nff_loc, NE_FULL, false, 0, seed_dn);
                    ++checks;
                    if (!b_gu.cert.ok || !b_dn.cert.ok || b_gu.cert.mismatches != 0 || b_dn.cert.mismatches != 0) {
                        ++fails;
                        std::fprintf(stderr, "FAIL NVSP GPU pack/cert nff_loc=%d\n", nff_loc);
                    }

                    // Read-back + byte-exact verification + 64B tail-canary check for UnpackScalesK on ns=4/8/16
                    {
                        const nvsp::Geo &dg = b_dn.cert.geo;
                        const size_t sc_u32 = nvsp::sc_scratch_need_u32(dg);
                        constexpr size_t TAIL_CAN = 16u;
                        DevBuf<uint32_t> dSc(d, sc_u32 + TAIL_CAN);
                        d.q.fill(dSc.ptr, CANARY_U32, sc_u32 + TAIL_CAN);
                        d.q.wait_and_throw();

                        nvsp::UnpackScalesArgs ua{};
                        ua.cert = b_dn.cert;
                        ua.sc_raw8 = dSc.ptr;
                        ua.sc_raw8_u32 = sc_u32;
                        nvsp::launch_unpack_scales(d.q, nvsp::UnpackScalesPlan::make(ua));
                        d.q.wait_and_throw();

                        std::vector<uint32_t> hSc(sc_u32 + TAIL_CAN, 0u);
                        download_sync(d.q, hSc.data(), dSc.ptr, hSc.size());
                        const int npass = dg.steps / nvsp::TP;
                        size_t sc_diffs = 0, can_diffs = 0;
                        for (int e = 0; e < dg.ne; ++e) {
                            for (int blk = 0; blk < dg.nblk; ++blk) {
                                const size_t blk_base = (static_cast<size_t>(e) * static_cast<size_t>(dg.nblk) +
                                                         static_cast<size_t>(blk)) * static_cast<size_t>(npass) * 16u;
                                for (int step = 0; step < dg.steps; ++step) {
                                    const int pass = step >> 2;
                                    const int bi = step & 3;
                                    for (int ln = 0; ln < 16; ++ln) {
                                        const uint32_t w = hSc[blk_base + static_cast<size_t>(pass) * 16u + static_cast<size_t>(ln)];
                                        const uint8_t got = static_cast<uint8_t>((w >> (8 * bi)) & 0xFFu);
                                        const uint8_t ref = nvfp4_scale_at(seed_dn, e, blk, step, ln);
                                        if (got != ref) ++sc_diffs;
                                    }
                                }
                            }
                        }
                        for (size_t i = 0; i < TAIL_CAN; ++i) {
                            if (hSc[sc_u32 + i] != CANARY_U32) ++can_diffs;
                        }
                        ++checks;
                        if (sc_diffs != 0u || can_diffs != 0u) {
                            ++fails;
                            std::fprintf(stderr, "FAIL UnpackScalesK nff=%d sc_diffs=%zu tail_canary=%zu\n",
                                         nff_loc, sc_diffs, can_diffs);
                        }
                        digest = fnv1a_u64(hSc.data(), sc_u32 * sizeof(uint32_t), digest);
                    }

                    // M=1 ground truth across tokens t = 0..7 using EXACT master_rt & hP_tok
                    std::vector<float> hOut_m1(static_cast<size_t>(MMAX) * E_DIM, 0.0f);
                    for (int t = 0; t < MMAX; ++t) {
                        const HostRoute hr1 = filter_master_route(master_rt, t, 1, 0, NE_FULL, true);
                        const DevRoute dr1 = DevRoute::upload(d, hr1);
                        std::vector<uint16_t> hP1(3u * static_cast<size_t>(E_DIM));
                        for (int p = 0; p < 3; ++p) {
                            std::memcpy(hP1.data() + static_cast<size_t>(p) * E_DIM,
                                        hP_tok.data() + static_cast<size_t>(p) * pp_tok + static_cast<size_t>(t) * E_DIM,
                                        static_cast<size_t>(E_DIM) * sizeof(uint16_t));
                        }
                        upload_chunked(d.q, dP1.ptr, hP1.data(), hP1.size());
                        upload_chunked(d.q, dY_ref.ptr, hPoisonY.data(), NU_SLOTS * E_DIM);
                        upload_chunked(d.q, dOut_flat.ptr, hPoisonOut.data(), E_DIM);

                        nvsp::GateViewArgs ga1{};
                        ga1.cert = nvsp::CertView::from(b_gu.cert);
                        ga1.cols = E_DIM; ga1.nff = nff_loc; ga1.tiles = NU_SLOTS; ga1.g = dr1.as_nvsp_tiles();
                        ga1.P = dP1.ptr; ga1.pp = E_DIM; ga1.p_cap = 3u * E_DIM; ga1.one = true; ga1.p_rows = 1;
                        ga1.escale = dEscale.ptr; ga1.escale_cap = NE_FULL; ga1.beta = 1.5f; ga1.lb = 10.0f;
                        ga1.Hp = dHp_ref.ptr; ga1.hpp = hpp; ga1.hp_cap = 3u * hpp; ga1.hp_rows = P_ROWS;
                        nvsp::launch_gate_up<nvsp::Arm::SEP_PACK>(d.q, nvsp::GatePlan::make(ga1));

                        nvsp::DownOnlyViewArgs da1{};
                        da1.cert = nvsp::CertView::from(b_dn.cert);
                        da1.cols = nff_loc; da1.rows = E_DIM; da1.tiles = NU_SLOTS; da1.g = dr1.as_down_tiles();
                        da1.P = dHp_ref.ptr; da1.pp = hpp; da1.p_cap = 3u * hpp; da1.one = false; da1.p_rows = P_ROWS;
                        da1.Y = dY_ref.ptr; da1.ldy = E_DIM; da1.y_rows = NU_SLOTS; da1.y_cap = yk_floats;
                        nvsp::launch_down_only(d.q, nvsp::DownOnlyPlan::make(da1));

                        tp2m::CombineSpec cs1{};
                        cs1.y_src = dY_ref.ptr; cs1.y_src_cap = yk_floats;
                        cs1.sloc = dr1.sloc.ptr; cs1.sloc_cap = NU_SLOTS;
                        cs1.ids = dr1.ids.ptr; cs1.ids_cap = NU_SLOTS;
                        cs1.wts = dr1.wts.ptr; cs1.wts_cap = NU_SLOTS;
                        cs1.escale = dEscale.ptr; cs1.escale_cap = NE_FULL;
                        cs1.y_out = dOut_flat.ptr; cs1.y_out_cap = ytok_floats;
                        cs1.ntok = 1; cs1.E = E_DIM; cs1.segmented = false;
                        tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs1));
                        d.q.wait_and_throw();

                        download_sync(d.q, hOut_m1.data() + static_cast<size_t>(t) * E_DIM, dOut_flat.ptr, E_DIM);
                    }

                    // M in {2, 4, 8} on prefix [0..M-1] of EXACT same master_rt & hP_tok
                    std::vector<uint16_t> hP_sorted(3u * pp_gu, 0u);
                    for (const int M : {2, 4, 8}) {
                        const HostRoute hr = filter_master_route(master_rt, 0, M, 0, NE_FULL, false);
                        const DevRoute dr = DevRoute::upload(d, hr);
                        gather_sorted_split3_tokens(hP_tok, pp_tok, hr, E_DIM, hP_sorted, pp_gu);
                        upload_chunked(d.q, dP.ptr, hP_sorted.data(), hP_sorted.size());
                        const int tl = nvsp::slm_max_tiles(hr.K, NE_FULL);

                        upload_chunked(d.q, dHp_ref.ptr, hCanHp.data(), hCanHp.size());
                        upload_chunked(d.q, dHp_slm.ptr, hCanHp.data(), hCanHp.size());

                        // GU Reference: XSmall3S<0, SEP_PACK> + mfo::ROW_C2
                        {
                            nvsp::Small3ViewArgs sa{};
                            sa.cert = nvsp::CertView::from(b_gu.cert);
                            sa.mode = 0; sa.cols = E_DIM; sa.nff = nff_loc; sa.ncol = 2 * nff_loc; sa.nrb = nff_loc / 16;
                            sa.tiles = tl; sa.g = dr.as_nvsp_tiles();
                            sa.P = dP.ptr; sa.pp = pp_gu; sa.p_cap = 3u * pp_gu; sa.p_rows = P_ROWS; sa.one = false;
                            sa.S = dS.ptr; sa.s_cap = s_max_floats;
                            nvsp::launch_small3<nvsp::Arm::SEP_PACK, 0>(d.q, nvsp::Small3Plan::make(sa));

                            mfo::FoldInput fi{};
                            fi.ntiles = dr.ntiles.ptr; fi.tile_exp = dr.tile_exp.ptr; fi.tile_s0 = dr.tile_s0.ptr;
                            fi.tile_n = dr.tile_n.ptr; fi.slots = dr.slots.ptr; fi.sloc = dr.sloc.ptr;
                            fi.S = dS.ptr; fi.escale = dEscale.ptr; fi.Hp = dHp_ref.ptr;
                            fi.tiles = tl; fi.nseg = nvsp::SLM_GU_NSEG; fi.mmax = MMAX; fi.nff = nff_loc;
                            fi.K = hr.K; fi.n_expert = NE_FULL; fi.hpp = hpp; fi.beta = 1.5f; fi.lb = 10.0f;
                            fi.ntiles_i32 = 1; fi.tile_exp_i32 = KMAX; fi.tile_s0_i32 = KMAX; fi.tile_n_i32 = KMAX;
                            fi.slots_i32 = KMAX; fi.sloc_i32 = static_cast<size_t>(hr.K); fi.s_floats = s_max_floats;
                            fi.escale_floats = NE_FULL; fi.hp_u16 = 3u * hpp;
                            mfo::launch_arm<mfo::Arm::ROW_C2>(d.q, mfo::Plan::make(fi, mfo::Arm::ROW_C2));
                        }
                        // GU Candidate: XSmall3SlmGu
                        {
                            nvsp::Small3SlmGuViewArgs ga{};
                            ga.cert = nvsp::CertView::from(b_gu.cert);
                            ga.cols = E_DIM; ga.nff = nff_loc; ga.tiles = tl; ga.g = dr.as_nvsp_tiles();
                            ga.P = dP.ptr; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = P_ROWS; ga.one = false;
                            ga.escale = dEscale.ptr; ga.escale_cap = NE_FULL; ga.beta = 1.5f; ga.lb = 10.0f;
                            ga.Hp = dHp_slm.ptr; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = P_ROWS;
                            nvsp::launch_small3_slm_gu(d.q, nvsp::Small3SlmGuPlan::make(ga));
                        }
                        d.q.wait_and_throw();

                        std::vector<uint16_t> hHp_r(3u * hpp), hHp_g(3u * hpp);
                        download_sync(d.q, hHp_r.data(), dHp_ref.ptr, 3u * hpp);
                        download_sync(d.q, hHp_g.data(), dHp_slm.ptr, 3u * hpp);
                        int gu_diffs = 0;
                        for (size_t i = 0; i < hHp_r.size(); ++i) gu_diffs += (hHp_r[i] != hHp_g[i]);
                        ++checks;
                        if (gu_diffs != 0) {
                            ++fails;
                            std::fprintf(stderr, "FAIL NVFP4 GU nff=%d M=%d diffs=%d\n", nff_loc, M, gu_diffs);
                        }
                        digest = fnv1a_u64(hHp_g.data(), hHp_g.size() * sizeof(uint16_t), digest);

                        // DN + Combine: XSmall3S<1>+SegK<NSEG> == XSmall3SlmDn<NSEG>+FlatK == PrefillCombine[0,128) == M=1!
                        upload_chunked(d.q, dY_slm.ptr, hPoisonY.data(), yk_floats);
                        upload_chunked(d.q, dOut_seg.ptr, hPoisonOut.data(), ytok_floats);
                        upload_chunked(d.q, dOut_flat.ptr, hPoisonOut.data(), ytok_floats);
                        upload_chunked(d.q, dOut_pf.ptr, hPoisonOut.data(), ytok_floats);

                        {
                            nvsp::Small3ViewArgs sa{};
                            sa.cert = nvsp::CertView::from(b_dn.cert);
                            sa.mode = 1; sa.cols = nff_loc; sa.nff = nff_loc; sa.ncol = E_DIM; sa.nrb = E_DIM / 32;
                            sa.tiles = tl; sa.g = dr.as_nvsp_tiles();
                            sa.P = dHp_slm.ptr; sa.pp = hpp; sa.p_cap = 3u * hpp; sa.p_rows = P_ROWS; sa.one = false;
                            sa.S = dS.ptr; sa.s_cap = s_max_floats;
                            nvsp::launch_small3<nvsp::Arm::SEP_PACK, 1>(d.q, nvsp::Small3Plan::make(sa));

                            nvsp::Small3SlmDnViewArgs da{};
                            da.cert = nvsp::CertView::from(b_dn.cert);
                            da.cols = nff_loc; da.E = E_DIM; da.tiles = tl; da.g = dr.as_nvsp_tiles();
                            da.slots = dr.slots.ptr; da.slots_cap = KMAX;
                            da.P = dHp_slm.ptr; da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = P_ROWS; da.one = false;
                            da.Y = dY_slm.ptr; da.ldy = E_DIM; da.y_rows = hr.K; da.y_cap = yk_floats;
                            nvsp::launch_small3_slm_dn(d.q, nvsp::Small3SlmDnPlan::make(da));

                            tp2m::CombineSpec cs{};
                            cs.y_src = dS.ptr; cs.y_src_cap = s_max_floats;
                            cs.sloc = dr.sloc.ptr; cs.sloc_cap = static_cast<size_t>(hr.K);
                            cs.ids = dr.ids.ptr; cs.ids_cap = static_cast<size_t>(hr.K);
                            cs.wts = dr.wts.ptr; cs.wts_cap = static_cast<size_t>(hr.K);
                            cs.escale = dEscale.ptr; cs.escale_cap = NE_FULL;
                            cs.y_out = dOut_seg.ptr; cs.y_out_cap = ytok_floats;
                            cs.ntok = M; cs.E = E_DIM; cs.tiles = tl; cs.nseg = nseg_dn; cs.mmax = MMAX;
                            cs.segmented = true;
                            tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs));

                            cs.y_src = dY_slm.ptr; cs.y_src_cap = yk_floats;
                            cs.y_out = dOut_flat.ptr; cs.y_out_cap = ytok_floats;
                            cs.tiles = 0; cs.nseg = 0; cs.mmax = 0; cs.segmented = false;
                            tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs));

                            tp2m::PrefillCombineSpec pcs{};
                            pcs.y_src = dY_slm.ptr; pcs.y_src_cap = yk_floats;
                            pcs.ids = dr.ids.ptr; pcs.ids_cap = static_cast<size_t>(hr.K);
                            pcs.wts = dr.wts.ptr; pcs.wts_cap = static_cast<size_t>(hr.K);
                            pcs.escale = dEscale.ptr; pcs.escale_cap = NE_FULL;
                            pcs.y_out = dOut_pf.ptr; pcs.y_out_cap = ytok_floats;
                            pcs.ntok = M; pcs.E = E_DIM; pcs.e_lo = 0; pcs.e_hi = NE_FULL;
                            tp2m::launch_prefill_combine(d.q, tp2m::PrefillCombinePlan::make(pcs));
                        }
                        d.q.wait_and_throw();

                        const size_t nout = static_cast<size_t>(M) * E_DIM;
                        std::vector<float> hSeg(nout), hFlat(nout), hPf(nout);
                        download_sync(d.q, hSeg.data(), dOut_seg.ptr, nout);
                        download_sync(d.q, hFlat.data(), dOut_flat.ptr, nout);
                        download_sync(d.q, hPf.data(), dOut_pf.ptr, nout);

                        int dn_diffs = 0, m1_diffs = 0, nonfin = 0;
                        for (size_t i = 0; i < nout; ++i) {
                            const uint32_t bs = std::bit_cast<uint32_t>(hSeg[i]);
                            const uint32_t bf = std::bit_cast<uint32_t>(hFlat[i]);
                            const uint32_t bp = std::bit_cast<uint32_t>(hPf[i]);
                            const uint32_t b1 = std::bit_cast<uint32_t>(hOut_m1[i]);
                            if (bs != bf || bp != bf) ++dn_diffs;
                            if (bf != b1) ++m1_diffs;
                            if (!std::isfinite(hFlat[i]) || bf == POISON_F32) ++nonfin;
                        }
                        ++checks;
                        if (dn_diffs != 0 || m1_diffs != 0 || nonfin != 0) {
                            ++fails;
                            std::fprintf(stderr, "FAIL NVFP4 DN+BatchInv nff=%d nseg=%d M=%d dn_diffs=%d m1_diffs=%d nonfin=%d\n",
                                         nff_loc, nseg_dn, M, dn_diffs, m1_diffs, nonfin);
                        }
                        digest = fnv1a_u64(hFlat.data(), nout * sizeof(float), digest);
                    }
                }

                // --- (B) XQ full GU+DN pipeline exactness: (Q5_K->Q5_0, Q4_K->Q5_0, IQ4_XS->IQ4_NL)
                //         feeding ONE shared master activation hP_tok + hX + master_rt through BOTH GU and DN
                //         across M=1 == M=2 == M=4 == M=8 (0-ULP end-to-end GU+DN batch invariance!) ---
                {
                    auto verify_xq_pair = [&]<int F_GU, int F_DN>(const char *pname) {
                        size_t es_gu = 0, es_dn = 0;
                        auto dW_gu = build_xq_bank<F_GU>(d, 2 * nff_loc, E_DIM, NE_FULL,
                                                         0x54D00u + static_cast<uint64_t>(nff_loc * 7 + F_GU), es_gu);
                        auto dW_dn = build_xq_bank<F_DN>(d, E_DIM, nff_loc, NE_FULL,
                                                         0x54E00u + static_cast<uint64_t>(nff_loc * 11 + F_DN), es_dn);

                        // M=1 ground truth: run GU (one=true) -> Hp -> DN per token t = 0..7 on shared hP_tok & hX
                        std::vector<float> hY_m1(static_cast<size_t>(KMAX) * E_DIM, 0.0f);
                        const xm::ActOp aop_gu{dEscale.ptr, 1.5f, 10.0f};
                        const xm::ActOp aop_dn{nullptr, 1.0f, 0.0f};
                        for (int t = 0; t < MMAX; ++t) {
                            const HostRoute hr1 = filter_master_route(master_rt, t, 1, 0, NE_FULL, true);
                            const DevRoute dr1 = DevRoute::upload(d, hr1);
                            std::vector<uint16_t> hP1(3u * static_cast<size_t>(E_DIM));
                            for (int p = 0; p < 3; ++p) {
                                std::memcpy(hP1.data() + static_cast<size_t>(p) * E_DIM,
                                            hP_tok.data() + static_cast<size_t>(p) * pp_tok + static_cast<size_t>(t) * E_DIM,
                                            static_cast<size_t>(E_DIM) * sizeof(uint16_t));
                            }
                            upload_chunked(d.q, dP1.ptr, hP1.data(), hP1.size());
                            upload_chunked(d.q, dHp_ref.ptr, hCanHp.data(), hCanHp.size());
                            upload_chunked(d.q, dY_ref.ptr, hPoisonY.data(), NU_SLOTS * E_DIM);

                            const float *xt = dX.ptr + static_cast<size_t>(t) * static_cast<size_t>(E_DIM / 32);
                            xq::full_q<F_GU, 1, 0>(d.q, dW_gu.ptr, es_gu, E_DIM, nff_loc, 2 * nff_loc, dr1.as_moe(), NU_SLOTS,
                                                   dP1.ptr, E_DIM, true, xt, NU_SLOTS, aop_gu, dHp_ref.ptr, hpp, nullptr, 0);
                            xq::full_q<F_DN, 1, 1>(d.q, dW_dn.ptr, es_dn, nff_loc, nff_loc, E_DIM, dr1.as_moe(), NU_SLOTS,
                                                   dHp_ref.ptr, hpp, false, nullptr, NU_SLOTS, aop_dn, nullptr, 0, dY_ref.ptr, E_DIM);
                            d.q.wait_and_throw();
                            download_sync(d.q, hY_m1.data() + static_cast<size_t>(t * NU_SLOTS) * E_DIM,
                                          dY_ref.ptr, NU_SLOTS * E_DIM);
                        }

                        // M in {2, 4, 8}: run full GU+DN via XSmallQSlmGu+XSmallQSlmDn AND via xq::full_q<8>,
                        // verifying BOTH Hp (GU) and Y (DN) match 0-ULP AND Y matches M=1 0-ULP!
                        std::vector<uint16_t> hP_sorted(3u * pp_gu, 0u);
                        for (const int M : {2, 4, 8}) {
                            const HostRoute hr = filter_master_route(master_rt, 0, M, 0, NE_FULL, false);
                            const DevRoute dr = DevRoute::upload(d, hr);
                            gather_sorted_split3_tokens(hP_tok, pp_tok, hr, E_DIM, hP_sorted, pp_gu);
                            upload_chunked(d.q, dP.ptr, hP_sorted.data(), hP_sorted.size());
                            const int tl = xqs::slm_max_tiles(hr.K, NE_FULL);
                            const size_t nlive = static_cast<size_t>(hr.K) * E_DIM;

                            upload_chunked(d.q, dHp_ref.ptr, hCanHp.data(), hCanHp.size());
                            upload_chunked(d.q, dHp_slm.ptr, hCanHp.data(), hCanHp.size());
                            upload_chunked(d.q, dY_ref.ptr, hPoisonY.data(), nlive);
                            upload_chunked(d.q, dY_slm.ptr, hPoisonY.data(), nlive);

                            // Reference: xq::full_q<8, 0> -> xq::full_q<8, 1>
                            xq::full_q<F_GU, 8, 0>(d.q, dW_gu.ptr, es_gu, E_DIM, nff_loc, 2 * nff_loc, dr.as_moe(), tl,
                                                   dP.ptr, pp_gu, false, dX.ptr, NU_SLOTS, aop_gu, dHp_ref.ptr, hpp, nullptr, 0);
                            xq::full_q<F_DN, 8, 1>(d.q, dW_dn.ptr, es_dn, nff_loc, nff_loc, E_DIM, dr.as_moe(), tl,
                                                   dHp_ref.ptr, hpp, false, nullptr, NU_SLOTS, aop_dn, nullptr, 0, dY_ref.ptr, E_DIM);

                            // Candidate: XSmallQSlmGu -> XSmallQSlmDn<F_DN, NSEG>
                            xqs::SmallQSlmGuArgs ga{};
                            ga.fmt = F_GU; ga.W = dW_gu.ptr; ga.estride = es_gu; ga.w_bytes = dW_gu.count; ga.n_expert = NE_FULL;
                            ga.cols = E_DIM; ga.nff = nff_loc; ga.tiles = tl; ga.g = dr.as_xqs_span();
                            ga.slots = dr.slots.ptr; ga.slots_cap = KMAX;
                            ga.P = dP.ptr; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = P_ROWS; ga.one = false;
                            ga.X = dX.ptr; ga.x_cap = dX.count; ga.x_rows = MMAX; ga.xdiv = NU_SLOTS;
                            ga.escale = dEscale.ptr; ga.escale_cap = NE_FULL; ga.beta = 1.5f; ga.lb = 10.0f;
                            ga.Hp = dHp_slm.ptr; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = hr.K;
                            xqs::launch_gu(d.q, xqs::SmallQSlmGuPlan::make(ga));

                            xqs::SmallQSlmDnArgs da{};
                            da.fmt = F_DN; da.W = dW_dn.ptr; da.estride = es_dn; da.w_bytes = dW_dn.count; da.n_expert = NE_FULL;
                            da.cols = nff_loc; da.E = E_DIM; da.tiles = tl; da.g = dr.as_xqs_span();
                            da.slots = dr.slots.ptr; da.slots_cap = KMAX;
                            da.P = dHp_slm.ptr; da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = P_ROWS; da.one = false;
                            da.Y = dY_slm.ptr; da.ldy = E_DIM; da.y_rows = hr.K; da.y_cap = yk_floats;
                            xqs::launch_dn(d.q, xqs::SmallQSlmDnPlan::make(da));
                            d.q.wait_and_throw();

                            std::vector<uint16_t> hHp_r(3u * hpp), hHp_g(3u * hpp);
                            download_sync(d.q, hHp_r.data(), dHp_ref.ptr, 3u * hpp);
                            download_sync(d.q, hHp_g.data(), dHp_slm.ptr, 3u * hpp);
                            int gu_diffs = 0;
                            for (size_t i = 0; i < hHp_r.size(); ++i) gu_diffs += (hHp_r[i] != hHp_g[i]);

                            std::vector<float> hR(nlive), hG(nlive);
                            download_sync(d.q, hR.data(), dY_ref.ptr, nlive);
                            download_sync(d.q, hG.data(), dY_slm.ptr, nlive);
                            int dn_diffs = 0, m1_diffs = 0, nonfin = 0;
                            for (size_t i = 0; i < nlive; ++i) {
                                const uint32_t br = std::bit_cast<uint32_t>(hR[i]);
                                const uint32_t bg = std::bit_cast<uint32_t>(hG[i]);
                                const uint32_t b1 = std::bit_cast<uint32_t>(hY_m1[i]);
                                dn_diffs += (br != bg);
                                m1_diffs += (bg != b1);
                                if (!std::isfinite(hG[i]) || bg == POISON_F32) ++nonfin;
                            }
                            ++checks;
                            if (gu_diffs != 0 || dn_diffs != 0 || m1_diffs != 0 || nonfin != 0) {
                                ++fails;
                                std::fprintf(stderr, "FAIL XQ GU+DN %s nff=%d nseg=%d M=%d gu=%d dn=%d m1=%d nonfin=%d\n",
                                             pname, nff_loc, nseg_dn, M, gu_diffs, dn_diffs, m1_diffs, nonfin);
                            }
                            digest = fnv1a_u64(hG.data(), nlive * sizeof(float), digest);
                        }
                    };

                    verify_xq_pair.template operator()<xqs::F_Q5_K, xqs::F_Q5_0>("Q5_K->Q5_0");
                    verify_xq_pair.template operator()<xqs::F_Q4_K, xqs::F_Q5_0>("Q4_K->Q5_0");
                    verify_xq_pair.template operator()<xqs::F_IQ4_XS, xqs::F_IQ4_NL>("IQ4_XS->IQ4_NL");
                }
            }

            std::printf("[EXACT] checks=%d fails=%d digest=0x%016llx\n",
                        checks, fails, static_cast<unsigned long long>(digest));
            if (fails != 0) return 1;
        }

        // 3. Stage 2: Matched-Input Fair Paired-ABBA Cold-Weight Speed Shootout
        //    ALL 4 banks (full 1152, 576, 320, 256) are exact slices of ONE deterministic 128-expert tensor,
        //    and BOTH arms consume the EXACT SAME 8 natural random routing tables (ZERO artificial skew!).
        if (run_speed) {
            // 1152(128): 573 MiB + 576(128): 287 MiB + 320(128): 159 MiB + 256(128): 127 MiB = 1,146 MiB (+scratch ~= 1,200 MiB)
            preflight_vram(d, 1250ull << 20, "SPEED");

            constexpr uint64_t FULL_GU_SEED = 0x54500001ull;
            constexpr uint64_t FULL_DN_SEED = 0x54500002ull;
            auto b_inc_gu = build_nvfp4_packed_bank(d, 2 * 1152, E_DIM, NE_FULL, true, 0, FULL_GU_SEED);
            auto b_inc_dn = build_nvfp4_packed_bank(d, E_DIM, 1152, NE_FULL, false, 0, FULL_DN_SEED);
            auto b_576_gu = build_nvfp4_packed_bank(d, 2 * 576, E_DIM, NE_FULL, true, 0, FULL_GU_SEED);
            auto b_576_dn = build_nvfp4_packed_bank(d, E_DIM, 576, NE_FULL, false, 0, FULL_DN_SEED);
            auto b_320_gu = build_nvfp4_packed_bank(d, 2 * 320, E_DIM, NE_FULL, true, 0, FULL_GU_SEED);
            auto b_320_dn = build_nvfp4_packed_bank(d, E_DIM, 320, NE_FULL, false, 0, FULL_DN_SEED);
            auto b_256_gu = build_nvfp4_packed_bank(d, 2 * 256, E_DIM, NE_FULL, true, 640, FULL_GU_SEED);
            auto b_256_dn = build_nvfp4_packed_bank(d, E_DIM, 256, NE_FULL, false, 640, FULL_DN_SEED);

            const size_t pp_gu = static_cast<size_t>(P_ROWS) * E_DIM;
            const size_t hpp_max = static_cast<size_t>(P_ROWS) * NFF_FULL;
            const size_t s_dn_floats = static_cast<size_t>(KMAX) * 5u * static_cast<size_t>(MMAX) * static_cast<size_t>(E_DIM);
            DevBuf<uint16_t> dP(d, 3u * pp_gu);
            DevBuf<uint16_t> dHp(d, 3u * hpp_max);
            DevBuf<float> dS(d, s_dn_floats);
            DevBuf<float> dY(d, static_cast<size_t>(KMAX) * E_DIM);
            DevBuf<float> dOut(d, static_cast<size_t>(MMAX) * E_DIM);
            DevBuf<float> dEsc(d, NE_FULL);
            d.q.fill(dP.ptr, uint16_t{0x3c00u}, dP.count);
            d.q.fill(dEsc.ptr, 1.0f, dEsc.count);
            d.q.wait_and_throw();

            constexpr int NROT = 8;
            constexpr int LAYERS_NVFP4 = 40; // 40 NVFP4 MoE layer apps/step on Inkling-2-Mini

            std::array<MasterRouting, NROT> nat_routes{};
            for (int r = 0; r < NROT; ++r) nat_routes[static_cast<size_t>(r)] = make_master_routing(0x900000u + static_cast<uint64_t>(r) * 97u);

            struct BenchCfg {
                const char *name;
                int M;
                const Nvfp4PackedBank *gu;
                const Nvfp4PackedBank *dn;
                int nff_loc;
                int world_for_straggler; // 0 = all [0,128) (n_ff-split); 2 or 4 = natural straggler across world shards
            };

            // Exact engine.hpp:6533-6565 dispatch: M >= 6 uses XSmall3SlmDn + TP2LocalCombineFlatK;
            // M in [2, 5] (e.g. M = 4) uses XSmall3S<1, SEP_PACK> + TP2LocalCombineSegK<NSEG>.
            auto run_abba = [&](const char *title, const BenchCfg &A, const BenchCfg &B) {
                std::vector<DevRoute> rA, rB;
                rA.reserve(NROT);
                rB.reserve(NROT);
                int sum_kA = 0, sum_kB = 0;
                for (int r = 0; r < NROT; ++r) {
                    const HostRoute hrA = (A.world_for_straggler > 0)
                        ? natural_straggler_route(nat_routes[static_cast<size_t>(r)], A.M, A.world_for_straggler)
                        : filter_master_route(nat_routes[static_cast<size_t>(r)], 0, A.M, 0, NE_FULL, false);
                    const HostRoute hrB = (B.world_for_straggler > 0)
                        ? natural_straggler_route(nat_routes[static_cast<size_t>(r)], B.M, B.world_for_straggler)
                        : filter_master_route(nat_routes[static_cast<size_t>(r)], 0, B.M, 0, NE_FULL, false);
                    sum_kA += hrA.k_live;
                    sum_kB += hrB.k_live;
                    rA.push_back(DevRoute::upload(d, hrA));
                    rB.push_back(DevRoute::upload(d, hrB));
                }

                struct ArmPlans {
                    bool use_slm_dn = true;
                    std::vector<nvsp::Small3SlmGuPlan> gup;
                    std::vector<nvsp::Small3SlmDnPlan> dnp_slm;
                    std::vector<nvsp::Small3Plan> dnp_s3;
                    std::vector<tp2m::CombinePlan> cmp;
                };

                auto build_plans = [&](const BenchCfg &C, const std::vector<DevRoute> &rs) -> ArmPlans {
                    ArmPlans ap;
                    ap.use_slm_dn = (C.M >= 6);
                    const size_t hpp = static_cast<size_t>(P_ROWS) * static_cast<size_t>(C.nff_loc);
                    const int ne_active = (C.world_for_straggler > 0) ? (NE_FULL / C.world_for_straggler) : NE_FULL;
                    const int nseg_dn = nvsp::slm_dn_nseg_of(C.nff_loc);
                    for (int r = 0; r < NROT; ++r) {
                        const int tl = nvsp::slm_max_tiles(rs[r].K, ne_active);
                        nvsp::Small3SlmGuViewArgs ga{};
                        ga.cert = nvsp::CertView::from(C.gu->cert);
                        ga.cols = E_DIM; ga.nff = C.nff_loc; ga.tiles = tl; ga.g = rs[r].as_nvsp_tiles();
                        ga.P = dP.ptr; ga.pp = pp_gu; ga.p_cap = 3u * pp_gu; ga.p_rows = P_ROWS; ga.one = false;
                        ga.escale = dEsc.ptr; ga.escale_cap = NE_FULL; ga.beta = 1.5f; ga.lb = 10.0f;
                        ga.Hp = dHp.ptr; ga.hpp = hpp; ga.hp_cap = 3u * hpp; ga.hp_rows = P_ROWS;
                        ap.gup.push_back(nvsp::Small3SlmGuPlan::make(ga));

                        if (ap.use_slm_dn) {
                            nvsp::Small3SlmDnViewArgs da{};
                            da.cert = nvsp::CertView::from(C.dn->cert);
                            da.cols = C.nff_loc; da.E = E_DIM; da.tiles = tl; da.g = rs[r].as_nvsp_tiles();
                            da.slots = rs[r].slots.ptr; da.slots_cap = KMAX;
                            da.P = dHp.ptr; da.pp = hpp; da.p_cap = 3u * hpp; da.p_rows = P_ROWS; da.one = false;
                            da.Y = dY.ptr; da.ldy = E_DIM; da.y_rows = rs[r].K; da.y_cap = dY.count;
                            ap.dnp_slm.push_back(nvsp::Small3SlmDnPlan::make(da));

                            tp2m::CombineSpec cs{};
                            cs.y_src = dY.ptr; cs.y_src_cap = dY.count;
                            cs.sloc = rs[r].sloc.ptr; cs.sloc_cap = static_cast<size_t>(rs[r].K);
                            cs.ids = rs[r].ids.ptr; cs.ids_cap = static_cast<size_t>(rs[r].K);
                            cs.wts = rs[r].wts.ptr; cs.wts_cap = static_cast<size_t>(rs[r].K);
                            cs.escale = dEsc.ptr; cs.escale_cap = NE_FULL;
                            cs.y_out = dOut.ptr; cs.y_out_cap = dOut.count;
                            cs.ntok = C.M; cs.E = E_DIM; cs.segmented = false;
                            ap.cmp.push_back(tp2m::CombinePlan::make(cs));
                        } else {
                            nvsp::Small3ViewArgs sa{};
                            sa.cert = nvsp::CertView::from(C.dn->cert);
                            sa.mode = 1; sa.cols = C.nff_loc; sa.nff = C.nff_loc; sa.ncol = E_DIM; sa.nrb = E_DIM / 32;
                            sa.tiles = tl; sa.g = rs[r].as_nvsp_tiles();
                            sa.P = dHp.ptr; sa.pp = hpp; sa.p_cap = 3u * hpp; sa.p_rows = P_ROWS; sa.one = false;
                            sa.S = dS.ptr; sa.s_cap = dS.count;
                            ap.dnp_s3.push_back(nvsp::Small3Plan::make(sa));

                            tp2m::CombineSpec cs{};
                            cs.y_src = dS.ptr; cs.y_src_cap = dS.count;
                            cs.sloc = rs[r].sloc.ptr; cs.sloc_cap = static_cast<size_t>(rs[r].K);
                            cs.ids = rs[r].ids.ptr; cs.ids_cap = static_cast<size_t>(rs[r].K);
                            cs.wts = rs[r].wts.ptr; cs.wts_cap = static_cast<size_t>(rs[r].K);
                            cs.escale = dEsc.ptr; cs.escale_cap = NE_FULL;
                            cs.y_out = dOut.ptr; cs.y_out_cap = dOut.count;
                            cs.ntok = C.M; cs.E = E_DIM; cs.tiles = tl; cs.nseg = nseg_dn; cs.mmax = MMAX;
                            cs.segmented = true;
                            ap.cmp.push_back(tp2m::CombinePlan::make(cs));
                        }
                    }
                    return ap;
                };

                ArmPlans pA = build_plans(A, rA);
                ArmPlans pB = build_plans(B, rB);

                auto run_arm = [&](const ArmPlans &ap) -> double {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < LAYERS_NVFP4; ++i) {
                        const int r = i % NROT;
                        nvsp::launch_small3_slm_gu(d.q, ap.gup[r]);
                        if (ap.use_slm_dn) {
                            nvsp::launch_small3_slm_dn(d.q, ap.dnp_slm[r]);
                        } else {
                            nvsp::launch_small3<nvsp::Arm::SEP_PACK, 1>(d.q, ap.dnp_s3[r]);
                        }
                        tp2m::launch_local_combine(d.q, ap.cmp[r]);
                    }
                    d.q.wait_and_throw();
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration<double, std::milli>(t1 - t0).count();
                };

                (void)run_arm(pA);
                (void)run_arm(pB);

                std::vector<double> mA, mB;
                mA.reserve(static_cast<size_t>(rounds));
                mB.reserve(static_cast<size_t>(rounds));
                int wins = 0;
                for (int rd = 0; rd < rounds; ++rd) {
                    const double a1 = run_arm(pA);
                    const double b1 = run_arm(pB);
                    const double b2 = run_arm(pB);
                    const double a2 = run_arm(pA);
                    const double va = 0.5 * (a1 + a2);
                    const double vb = 0.5 * (b1 + b2);
                    mA.push_back(va);
                    mB.push_back(vb);
                    if (vb < va) ++wins;
                }
                const double medA = median_val(mA);
                const double medB = median_val(mB);
                std::printf("ABBA %-40s (avgK A=%.1f B=%.1f)  A(%s)=%6.3f ms  B(%s)=%6.3f ms  delta=%+6.3f ms (%+5.1f%%)  wins=%d/%d\n",
                            title, static_cast<double>(sum_kA) / NROT, static_cast<double>(sum_kB) / NROT,
                            A.name, medA, B.name, medB, medB - medA,
                            100.0 * (medB - medA) / medA, wins, rounds);
            };

            run_abba("TP=4 M=8 natural straggler vs nff=320",
                     {"inc_1152_tp4", 8, &b_inc_gu, &b_inc_dn, 1152, 4},
                     {"win54_320_tp4", 8, &b_320_gu, &b_320_dn, 320, 0});
            run_abba("TP=4 M=8 natural straggler vs nff=256",
                     {"inc_1152_tp4", 8, &b_inc_gu, &b_inc_dn, 1152, 4},
                     {"win54_256_tp4", 8, &b_256_gu, &b_256_dn, 256, 0});
            run_abba("TP=2 M=8 natural straggler vs nff=576",
                     {"inc_1152_tp2", 8, &b_inc_gu, &b_inc_dn, 1152, 2},
                     {"win54_576_tp2", 8, &b_576_gu, &b_576_dn, 576, 0});
            run_abba("TP=4 M=4 natural straggler vs nff=320",
                     {"inc_1152_tp4", 4, &b_inc_gu, &b_inc_dn, 1152, 4},
                     {"win54_320_tp4", 4, &b_320_gu, &b_320_dn, 320, 0});
        }

        std::printf("[bench_nff_split] ALL PASSED\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
