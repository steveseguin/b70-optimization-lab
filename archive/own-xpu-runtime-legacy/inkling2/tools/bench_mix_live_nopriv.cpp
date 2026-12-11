// bench_mix_live_nopriv.cpp: Tier-1 standalone Card-0 GPU exactness, strict 0 B priv / 0 B spill / max_wg gate,
// and 16-round cold-L2 paired-ABBA shootout for Mega-Win #56C (src/mix_live_nopriv.hpp).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_mix_live_nopriv.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_mix_live_nopriv.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 bench_mix_live_nopriv [card=0]
//   Env: BENCH_EXACT=1 BENCH_SPEED=1 BENCH_ROUNDS=16
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), <=32 MiB chunked uploads, direct sycl::aligned_alloc_device/free with shared
// skip_free QueueDrainGuard, distinct ref/cand poisons + physical prefix/suffix guards, 36 MiB L2 flush per half.

#include "../src/mix_live_nopriv.hpp"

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

namespace {

constexpr int E = mixnp::E;           // 2304
constexpr int T_CAP = 32;
constexpr int NQA_CAP = 64;
constexpr int SLOT_CAP = 12;
constexpr size_t LD_PAD = 2368u;
constexpr size_t GUARD = 64u;         // 256 B (f32) / 128 B (u16) -> preserves 64B alignment!
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t FLUSH_BYTES = 36u * 1024u * 1024u; // 2x B70 18 MiB L2
constexpr size_t WARM_BYTES = 3u * 1024u * 1024u;   // exact 3 MiB production warm window
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t POISON_REF_U32 = 0x41234567u;
constexpr uint32_t POISON_CAND_U32 = 0x41765432u;
constexpr uint16_t POISON_REF_U16 = 0xA55Au;
constexpr uint16_t POISON_CAND_U16 = 0x5AA5u;
constexpr uint32_t WARM_TRIG_U32 = 0x9e3779b9u;
constexpr int SCHED_BANKS = 8;        // 8 distinct state/query/weight banks rotated across 70 launches

inline void wait_checked(sycl::queue &q, bool *skip_free) {
    try {
        q.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try {
            wait_checked(q, skip_free);
        } catch (...) {
        }
    }
};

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
                    wait_checked(*q, skip_free);
                } catch (...) {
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
    constexpr size_t FLUSH_WI = 256u * 256u;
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
            std::printf("R. %-42s args=%2u  private=%4zu B  spill=UNSUPPORTED  max_wg=%zu\n",
                        label, nargs, res.priv, res.max_wg);
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-42s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-42s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

bool check_resource_gate(Device &d) {
    std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / work_group_size >= 256) ===\n");
    bool all_ok = true;
    auto gate = [&](const KernelRes &r, const char *name) {
        if (!r.ok || r.priv != 0u || r.spill != 0u || r.max_wg < static_cast<size_t>(mixnp::WG)) {
            std::fprintf(stderr, "FAIL RESOURCE GATE: %s (ok=%d priv=%zu spill=%zu max_wg=%zu)\n",
                         name, r.ok ? 1 : 0, r.priv, r.spill, r.max_wg);
            all_ok = false;
        }
    };

    std::printf("--- Incumbent mlo::MixLiveK (informational: expect 480 B private stack trap!) ---\n");
    auto show_inc = [&]<int NS>() {
        const std::string s = std::to_string(NS);
        (void)query_kernel_res<mlo::MixLiveK<NS, mixnp::KIND_OUT>>(d, ("inc::MixLiveK<NS=" + s + ",OUT>").c_str());
        (void)query_kernel_res<mlo::MixLiveK<NS, mixnp::KIND_NORM_RMS>>(d, ("inc::MixLiveK<NS=" + s + ",NORM_RMS>").c_str());
    };
    show_inc.template operator()<2>();
    show_inc.template operator()<3>();
    show_inc.template operator()<4>();
    show_inc.template operator()<5>();

    std::printf("--- Candidate mixnp::MixLiveNoPrivK (FAIL-HARD: 0 B priv & 0 B spill on ALL 16 kernels!) ---\n");
    auto gate_ns = [&]<int NS>() {
        const std::string s = std::to_string(NS);
        gate(query_kernel_res<mixnp::MixLiveNoPrivK<NS, mixnp::KIND_OUT, false>>(
                 d, ("cand::NoPriv<NS=" + s + ",OUT,warm=0>").c_str()),
             ("cand::NoPriv<NS=" + s + ",OUT,warm=0>").c_str());
        gate(query_kernel_res<mixnp::MixLiveNoPrivK<NS, mixnp::KIND_NORM_RMS, false>>(
                 d, ("cand::NoPriv<NS=" + s + ",NORM,warm=0>").c_str()),
             ("cand::NoPriv<NS=" + s + ",NORM,warm=0>").c_str());
        gate(query_kernel_res<mixnp::MixLiveNoPrivK<NS, mixnp::KIND_OUT, true>>(
                 d, ("cand::NoPriv<NS=" + s + ",OUT,warm=1>").c_str()),
             ("cand::NoPriv<NS=" + s + ",OUT,warm=1>").c_str());
        gate(query_kernel_res<mixnp::MixLiveNoPrivK<NS, mixnp::KIND_NORM_RMS, true>>(
                 d, ("cand::NoPriv<NS=" + s + ",NORM,warm=1>").c_str()),
             ("cand::NoPriv<NS=" + s + ",NORM,warm=1>").c_str());
    };
    gate_ns.template operator()<2>();
    gate_ns.template operator()<3>();
    gate_ns.template operator()<4>();
    gate_ns.template operator()<5>();
    return all_ok;
}

// Output device rig with physical prefix & suffix guards on EVERY output buffer
struct DevOutRig {
    DevBuf<float> out;
    std::array<DevBuf<float>, mixnp::NQ_MAX> y;
    std::array<DevBuf<float>, mixnp::NQ_MAX> yl;
    std::array<DevBuf<uint16_t>, mixnp::NQ_MAX> yp;
    DevBuf<uint32_t> wsink;

    DevOutRig(sycl::queue &q, bool *sf)
        : out(q, GUARD + static_cast<size_t>(mixnp::NQ_MAX) * 8u * E + GUARD, sf),
          wsink(q, 4u, sf) {
        const size_t xlf = xlane_floats(E);
        for (int j = 0; j < mixnp::NQ_MAX; ++j) {
            y[static_cast<size_t>(j)] = DevBuf<float>(q, GUARD + 8u * E + GUARD, sf);
            yl[static_cast<size_t>(j)] = DevBuf<float>(q, GUARD + 8u * xlf + GUARD, sf);
            yp[static_cast<size_t>(j)] = DevBuf<uint16_t>(q, GUARD + 3u * E + GUARD, sf);
        }
    }

    void poison(sycl::queue &q, uint32_t pf_u32, uint16_t pu16, bool *sf) {
        const float pf = std::bit_cast<float>(pf_u32);
        auto pf_b = [&](DevBuf<float> &b) {
            std::vector<float> h(b.size(), pf);
            upload_chunked(q, b.data(), h.data(), b.size(), sf);
        };
        auto pu_b = [&](DevBuf<uint16_t> &b) {
            std::vector<uint16_t> h(b.size(), pu16);
            upload_chunked(q, b.data(), h.data(), b.size(), sf);
        };
        pf_b(out);
        for (int j = 0; j < mixnp::NQ_MAX; ++j) {
            pf_b(y[static_cast<size_t>(j)]);
            pf_b(yl[static_cast<size_t>(j)]);
            pu_b(yp[static_cast<size_t>(j)]);
        }
        std::vector<uint32_t> hs(wsink.size(), 0x12345678u);
        upload_chunked(q, wsink.data(), hs.data(), hs.size(), sf);
    }

    fz::NormOut make_nop(int nq, const std::array<const float *, mixnp::NQ_MAX> &wptrs,
                         bool use_y, bool use_yl, bool use_yp) noexcept {
        fz::NormOut no{};
        for (int j = 0; j < nq; ++j) {
            no.y[j] = use_y ? (y[static_cast<size_t>(j)].data() + GUARD) : nullptr;
            no.w[j] = wptrs[static_cast<size_t>(j)];
            no.yl[j] = use_yl ? (yl[static_cast<size_t>(j)].data() + GUARD) : nullptr;
            no.yp[j] = use_yp ? (yp[static_cast<size_t>(j)].data() + GUARD) : nullptr;
        }
        return no;
    }
};

struct HostOutSnap {
    std::vector<float> out;
    std::array<std::vector<float>, mixnp::NQ_MAX> y;
    std::array<std::vector<float>, mixnp::NQ_MAX> yl;
    std::array<std::vector<uint16_t>, mixnp::NQ_MAX> yp;
    std::vector<uint32_t> wsink;

    void pull(sycl::queue &q, const DevOutRig &rig, bool *sf) {
        auto dl_f = [&](std::vector<float> &h, const DevBuf<float> &d) {
            h.resize(d.size());
            download_sync(q, h.data(), d.data(), d.size(), sf);
        };
        auto dl_u16 = [&](std::vector<uint16_t> &h, const DevBuf<uint16_t> &d) {
            h.resize(d.size());
            download_sync(q, h.data(), d.data(), d.size(), sf);
        };
        dl_f(out, rig.out);
        for (int j = 0; j < mixnp::NQ_MAX; ++j) {
            dl_f(y[static_cast<size_t>(j)], rig.y[static_cast<size_t>(j)]);
            dl_f(yl[static_cast<size_t>(j)], rig.yl[static_cast<size_t>(j)]);
            dl_u16(yp[static_cast<size_t>(j)], rig.yp[static_cast<size_t>(j)]);
        }
        wsink.resize(rig.wsink.size());
        download_sync(q, wsink.data(), rig.wsink.data(), rig.wsink.size(), sf);
    }

    uint64_t digest_active(int nq, int ntok, bool has_out, bool is_norm, bool has_y, bool has_yl, bool has_yp) const {
        uint64_t h = 14695981039346656037ull;
        if (has_out) {
            h = fnv1a_u64(out.data() + GUARD, static_cast<size_t>(nq) * static_cast<size_t>(ntok) * E * sizeof(float), h);
        }
        if (is_norm) {
            const size_t xlf = xlane_floats(E);
            for (int j = 0; j < nq; ++j) {
                if (has_y) h = fnv1a_u64(y[static_cast<size_t>(j)].data() + GUARD, static_cast<size_t>(ntok) * E * sizeof(float), h);
                if (has_yl) {
                    const float *base = yl[static_cast<size_t>(j)].data() + GUARD;
                    for (int t = 0; t < ntok; ++t) {
                        const float *row = base + static_cast<size_t>(t) * xlf;
                        for (int i = 0; i < E; ++i) {
                            const uint32_t bits = std::bit_cast<uint32_t>(row[xlane_at(i)]);
                            h = fnv1a_u64(&bits, sizeof(bits), h);
                        }
                    }
                }
                if (has_yp && ntok == 1) h = fnv1a_u64(yp[static_cast<size_t>(j)].data() + GUARD, 3u * E * sizeof(uint16_t), h);
            }
        }
        return h;
    }
};

bool verify_f32_vec(const std::vector<float> &r, const std::vector<float> &c, size_t active_n,
                    std::string &why, const char *name) {
    for (size_t i = 0; i < GUARD; ++i) {
        if (std::bit_cast<uint32_t>(r[i]) != POISON_REF_U32 || std::bit_cast<uint32_t>(c[i]) != POISON_CAND_U32) {
            why = std::string(name) + " prefix guard clobbered";
            return false;
        }
    }
    bool non_poison = false;
    for (size_t i = 0; i < active_n; ++i) {
        const uint32_t br = std::bit_cast<uint32_t>(r[GUARD + i]);
        const uint32_t bc = std::bit_cast<uint32_t>(c[GUARD + i]);
        if (br != bc) {
            why = std::string(name) + " bit mismatch at " + std::to_string(i);
            return false;
        }
        if (br != POISON_REF_U32 && bc != POISON_CAND_U32) non_poison = true;
    }
    if (active_n > 0 && !non_poison) {
        why = std::string(name) + " active region stayed equal to poison";
        return false;
    }
    for (size_t i = GUARD + active_n; i < r.size(); ++i) {
        if (std::bit_cast<uint32_t>(r[i]) != POISON_REF_U32 || std::bit_cast<uint32_t>(c[i]) != POISON_CAND_U32) {
            why = std::string(name) + " tail/suffix guard clobbered";
            return false;
        }
    }
    return true;
}

bool verify_yl_vec(const std::vector<float> &r, const std::vector<float> &c, int ntok, std::string &why) {
    const size_t xlf = xlane_floats(E);
    std::vector<bool> live(xlf, false);
    for (int i = 0; i < E; ++i) live[xlane_at(i)] = true;
    for (size_t i = 0; i < GUARD; ++i) {
        if (std::bit_cast<uint32_t>(r[i]) != POISON_REF_U32 || std::bit_cast<uint32_t>(c[i]) != POISON_CAND_U32) {
            why = "yl prefix guard clobbered";
            return false;
        }
    }
    bool non_poison = false;
    const size_t active_span = static_cast<size_t>(ntok) * xlf;
    for (int t = 0; t < ntok; ++t) {
        const size_t base = GUARD + static_cast<size_t>(t) * xlf;
        for (size_t k = 0; k < xlf; ++k) {
            const uint32_t br = std::bit_cast<uint32_t>(r[base + k]);
            const uint32_t bc = std::bit_cast<uint32_t>(c[base + k]);
            if (live[k]) {
                if (br != bc) { why = "yl active bit mismatch"; return false; }
                if (br != POISON_REF_U32 && bc != POISON_CAND_U32) non_poison = true;
            } else {
                if (br != POISON_REF_U32 || bc != POISON_CAND_U32) { why = "yl padding slot clobbered"; return false; }
            }
        }
    }
    if (ntok > 0 && !non_poison) { why = "yl active region stayed equal to poison"; return false; }
    for (size_t i = GUARD + active_span; i < r.size(); ++i) {
        if (std::bit_cast<uint32_t>(r[i]) != POISON_REF_U32 || std::bit_cast<uint32_t>(c[i]) != POISON_CAND_U32) {
            why = "yl tail/suffix guard clobbered";
            return false;
        }
    }
    return true;
}

bool verify_u16_vec(const std::vector<uint16_t> &r, const std::vector<uint16_t> &c, size_t active_n,
                    std::string &why, const char *name) {
    for (size_t i = 0; i < GUARD; ++i) {
        if (r[i] != POISON_REF_U16 || c[i] != POISON_CAND_U16) {
            why = std::string(name) + " prefix guard clobbered";
            return false;
        }
    }
    bool non_poison = false;
    for (size_t i = 0; i < active_n; ++i) {
        if (r[GUARD + i] != c[GUARD + i]) {
            why = std::string(name) + " bit mismatch at " + std::to_string(i);
            return false;
        }
        if (r[GUARD + i] != POISON_REF_U16 && c[GUARD + i] != POISON_CAND_U16) non_poison = true;
    }
    if (active_n > 0 && !non_poison) {
        why = std::string(name) + " active region stayed equal to poison";
        return false;
    }
    for (size_t i = GUARD + active_n; i < r.size(); ++i) {
        if (r[i] != POISON_REF_U16 || c[i] != POISON_CAND_U16) {
            why = std::string(name) + " tail/suffix guard clobbered";
            return false;
        }
    }
    return true;
}

// Exact Inkling-2-Mini 70-launch step schedule (44 mix_out + 26 mix_norm across NS in 2..5 and nq in {1, 3})
struct SchedOp {
    bool is_norm = false;
    int ns = 2;
    int nq = 1;
    int bank = 0;
    int qi0 = 0;
};

std::vector<SchedOp> build_inkling_70_schedule() {
    std::vector<SchedOp> ops;
    ops.reserve(70u);
    // 44 mix_out (loop-core attention + FFN residual outputs across NS=2..5, ~16% full-attn nq=3)
    for (int i = 0; i < 44; ++i) {
        const int ns = 2 + (i % 4); // 11 each of NS=2,3,4,5
        const int nq = (i % 6 == 5) ? 3 : 1;
        ops.push_back(SchedOp{false, ns, nq, i % SCHED_BANKS, (i * 3) % (NQA_CAP - 3)});
    }
    // 26 mix_norm (attention input + FFN input + final norm across NS=2..5, ~15% full-attn nq=3)
    for (int i = 0; i < 26; ++i) {
        const int ns = 2 + ((i + 1) % 4);
        const int nq = (i % 6 == 5) ? 3 : 1;
        ops.push_back(SchedOp{true, ns, nq, (i + 3) % SCHED_BANKS, (i * 2 + 1) % (NQA_CAP - 3)});
    }
    return ops;
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_mix_live_nopriv [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;
        const int do_exact = env_strict_int("BENCH_EXACT", 1, 0, 1);
        const int do_speed = env_strict_int("BENCH_SPEED", 1, 0, 1);
        const int nrounds = env_strict_int("BENCH_ROUNDS", 16, 1, 128);

        Device d(card);
        bool skip_free = false;
        std::printf("bench_mix_live_nopriv [%s] card=%d dev='%s' rounds=%d\n",
                    fma_tag, card, d.dev.get_info<sycl::info::device::name>().c_str(), nrounds);

        // Stage 0: Fail-hard resource gate BEFORE allocations (verifies 0 B priv & 0 B spill on ALL 16 candidate kernels)
        if (!check_resource_gate(d)) return 2;

        // Fail-closed live Sysman VRAM preflight (+256 MiB margin)
        const size_t st_bank_floats = static_cast<size_t>(mixnp::NS_MAX) * static_cast<size_t>(T_CAP) * LD_PAD;
        const size_t total_need =
            static_cast<size_t>(SCHED_BANKS) * st_bank_floats * sizeof(float) + FLUSH_BYTES + WARM_BYTES + 32u * 1024u * 1024u;
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "VRAM preflight: NOT LIVE (ext_intel_free_memory unavailable; set ZES_ENABLE_SYSMAN=1)\n");
            throw std::runtime_error("VRAM preflight refused: live free_memory unavailable (NOT LIVE)");
        }
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                    static_cast<double>(total_need) / (1024.0 * 1024.0),
                    static_cast<double>(avail) / (1024.0 * 1024.0),
                    static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
        if (avail < total_need + VRAM_MARGIN_BYTES) {
            throw std::runtime_error("VRAM preflight failed: insufficient live free memory");
        }

        // Allocate input banks, flush buffer, warm buffer, and dual guarded output rigs inside inner scope
        // so all DevBuf destructors complete BEFORE we check skip_free and print DONE.
        {
        std::vector<DevBuf<float>> d_st_banks;
        d_st_banks.reserve(SCHED_BANKS);
        for (int b = 0; b < SCHED_BANKS; ++b) d_st_banks.emplace_back(d.q, st_bank_floats, &skip_free);
        DevBuf<float> d_query(d.q, static_cast<size_t>(SCHED_BANKS) * static_cast<size_t>(mixnp::NQ_MAX) * E, &skip_free);
        DevBuf<float> d_tinv(d.q, static_cast<size_t>(SLOT_CAP) * T_CAP, &skip_free);
        DevBuf<float> d_tsc(d.q, static_cast<size_t>(SLOT_CAP) * T_CAP * NQA_CAP, &skip_free);
        DevBuf<float> d_w(d.q, static_cast<size_t>(SCHED_BANKS) * static_cast<size_t>(mixnp::NQ_MAX) * E, &skip_free);
        DevBuf<uint8_t> d_warm(d.q, WARM_BYTES, &skip_free);
        DevBuf<uint32_t> d_flush(d.q, FLUSH_BYTES / sizeof(uint32_t), &skip_free);
        DevBuf<uint32_t> d_fsink(d.q, 1u, &skip_free);

        DevOutRig out_ref(d.q, &skip_free);
        DevOutRig out_cand(d.q, &skip_free);

        // Populate inputs
        {
            std::mt19937_64 rng(0x56c2026ull);
            std::normal_distribution<float> nd(0.0f, 0.9f);
            std::uniform_real_distribution<float> ud(0.45f, 1.75f);

            std::vector<float> hst(st_bank_floats);
            for (int b = 0; b < SCHED_BANKS; ++b) {
                for (float &v : hst) v = nd(rng);
                if (b == 0) {
                    // Inject special values on row 0 of bank 0 for exactness edge coverage
                    hst[0] = -0.0f;
                    hst[1] = 1.0e-40f;
                    hst[2] = -1.0e-40f;
                }
                upload_chunked(d.q, d_st_banks[static_cast<size_t>(b)].data(), hst.data(), hst.size(), &skip_free);
            }
            std::vector<float> hq(d_query.size());
            for (float &v : hq) v = nd(rng);
            upload_chunked(d.q, d_query.data(), hq.data(), hq.size(), &skip_free);

            std::vector<float> hti(d_tinv.size()), hts(d_tsc.size());
            for (float &v : hti) v = ud(rng);
            for (float &v : hts) v = nd(rng) * 10.0f;
            // Place large logit in active slot 4 (sl[0]=4, t0=0, qi0=0) so softmax mx subtraction is exercised!
            hts[static_cast<size_t>(4) * static_cast<size_t>(T_CAP) * static_cast<size_t>(NQA_CAP) + 0u] = 4000.0f;
            upload_chunked(d.q, d_tinv.data(), hti.data(), hti.size(), &skip_free);
            upload_chunked(d.q, d_tsc.data(), hts.data(), hts.size(), &skip_free);

            std::vector<float> hw(d_w.size());
            for (float &v : hw) v = ud(rng);
            upload_chunked(d.q, d_w.data(), hw.data(), hw.size(), &skip_free);

            // Seed warm range 2 word 0 with WARM_TRIG_U32 (rest 0) so gid=0 triggers wsink[0] = WARM_TRIG_U32!
            std::vector<uint8_t> hwm(WARM_BYTES, 0u);
            const size_t warm_chunk = WARM_BYTES / 3u;
            std::memcpy(hwm.data() + 2u * warm_chunk, &WARM_TRIG_U32, sizeof(WARM_TRIG_U32));
            upload_chunked(d.q, d_warm.data(), hwm.data(), hwm.size(), &skip_free);

            std::vector<uint32_t> hfl(d_flush.size(), 0x24681357u);
            upload_chunked(d.q, d_flush.data(), hfl.data(), hfl.size(), &skip_free);
        }

        auto build_mixf = [&](int ns, int nq, int bank, int t0, int qi0) {
            fz::MixF mf{};
            mf.ns = ns;
            mf.nq = nq;
            mf.t0 = t0;
            mf.mk_slot = -1;
            mf.T = T_CAP;
            mf.NQA = NQA_CAP;
            mf.qi0 = qi0;
            const size_t stride_s = static_cast<size_t>(T_CAP) * LD_PAD;
            const float *base_st = d_st_banks[static_cast<size_t>(bank)].data();
            for (int s = 0; s < ns; ++s) mf.st[s] = base_st + static_cast<size_t>(s) * stride_s;
            const std::array<int, 4> sl = {4, 1, 7, 2};
            for (int b = 0; b + 1 < ns; ++b) mf.slot[b] = sl[static_cast<size_t>(b)];
            mf.query = d_query.data() + static_cast<size_t>(bank) * static_cast<size_t>(mixnp::NQ_MAX) * E;
            mf.tinv = d_tinv.data();
            mf.tsc = d_tsc.data();
            return mf;
        };

        auto make_warm = [&](int nW, uint32_t *sink) {
            fz::Warm wm{};
            if (nW > 0) {
                wm.nwg = nW;
                wm.sink = sink;
                // Split 3 MiB into 3 ranges to exercise multi-range scalar WarmPack!
                const size_t chunk = WARM_BYTES / 3u;
                wm.s.add(d_warm.data(), chunk);
                wm.s.add(d_warm.data() + chunk, chunk);
                wm.s.add(d_warm.data() + 2u * chunk, WARM_BYTES - 2u * chunk);
            }
            return wm;
        };

        // ---- Stage 1: Exhaustive GPU 0-ULP Bit-Exactness (NS=2..5 x KIND={0,2} x M={1,8} x nq={1,2,3} x warm={0,12}) ----
        if (do_exact) {
            std::printf("\n=== Stage 1: GPU 0-ULP Bit-Exactness (distinct poisons + prefix/suffix guards) ===\n");
            int pass = 0, fail = 0;
            HostOutSnap sr{}, sc{};

            for (int ns = 2; ns <= 5; ++ns) {
                for (int is_norm = 0; is_norm <= 1; ++is_norm) {
                    for (int ntok : {1, 8}) {
                        for (int nq : {1, 2, 3}) {
                            if (nq == 2 && ns != 5) continue;
                            for (int nW : {0, 12}) {
                                if (nW > 0 && ntok != 1) continue;
                                const size_t ld = (ns == 3 && ntok == 8) ? LD_PAD : static_cast<size_t>(E);
                                const int t0 = (ns == 5 && ntok == 1) ? 0 : 2; // t0=0 hits special values on bank 0!
                                const int qi0 = (ns == 5 && ntok == 1) ? 0 : 3;
                                const fz::MixF mf = build_mixf(ns, nq, 0, t0, qi0);

                                const bool use_out = (!is_norm) || (nq == 2);
                                const bool use_w = (ns != 4);
                                const bool use_y = (is_norm != 0);
                                const bool use_yl = (is_norm != 0 && ntok == 8);
                                const bool use_yp = (is_norm != 0 && ntok == 1);

                                std::array<const float *, mixnp::NQ_MAX> wptrs{};
                                for (int j = 0; j < nq; ++j) {
                                    wptrs[static_cast<size_t>(j)] = use_w ? (d_w.data() + static_cast<size_t>(j) * E) : nullptr;
                                }

                                out_ref.poison(d.q, POISON_REF_U32, POISON_REF_U16, &skip_free);
                                out_cand.poison(d.q, POISON_CAND_U32, POISON_CAND_U16, &skip_free);

                                fz::NormOut nr = out_ref.make_nop(nq, wptrs, use_y, use_yl, use_yp);
                                fz::NormOut nc = out_cand.make_nop(nq, wptrs, use_y, use_yl, use_yp);
                                const fz::Warm wr = make_warm(nW, out_ref.wsink.data());
                                const fz::Warm wc = make_warm(nW, out_cand.wsink.data());

                                {
                                    QueueDrainGuard drain{d.q, &skip_free};
                                    mlo::mix_live(d.q, mixnp::MIX_NS_RMS, mf, SLOT_CAP, ld,
                                                  use_out ? (out_ref.out.data() + GUARD) : nullptr,
                                                  is_norm ? &nr : nullptr, 1e-6f, E, ntok, wr);
                                    mixnp::mix_live_nopriv(d.q, mixnp::MIX_NS_RMS, mf, SLOT_CAP, ld,
                                                           use_out ? (out_cand.out.data() + GUARD) : nullptr,
                                                           is_norm ? &nc : nullptr, 1e-6f, E, ntok, wc);
                                    wait_checked(d.q, &skip_free);
                                }

                                sr.pull(d.q, out_ref, &skip_free);
                                sc.pull(d.q, out_cand, &skip_free);

                                std::string why;
                                bool ok = true;
                                const size_t out_n = use_out ? (static_cast<size_t>(nq) * static_cast<size_t>(ntok) * E) : 0u;
                                ok = ok && verify_f32_vec(sr.out, sc.out, out_n, why, "out");
                                for (int j = 0; j < mixnp::NQ_MAX && ok; ++j) {
                                    const bool aq = (is_norm != 0 && j < nq);
                                    ok = ok && verify_f32_vec(sr.y[static_cast<size_t>(j)], sc.y[static_cast<size_t>(j)],
                                                              (aq && use_y) ? static_cast<size_t>(ntok) * E : 0u, why, "y");
                                    ok = ok && verify_yl_vec(sr.yl[static_cast<size_t>(j)], sc.yl[static_cast<size_t>(j)],
                                                             (aq && use_yl) ? ntok : 0, why);
                                    ok = ok && verify_u16_vec(sr.yp[static_cast<size_t>(j)], sc.yp[static_cast<size_t>(j)],
                                                              (aq && use_yp) ? 3u * E : 0u, why, "yp");
                                }
                                if (ok && sr.wsink != sc.wsink) {
                                    ok = false;
                                    why = "warm sink mismatch";
                                }
                                if (ok && nW > 0 && sc.wsink[0] != WARM_TRIG_U32) {
                                    ok = false;
                                    why = "warm trigger word in range 2 did not fire wsink[0]";
                                }

                                if (ok) {
                                    ++pass;
                                } else {
                                    ++fail;
                                    std::fprintf(stderr, "EXACT FAIL NS=%d norm=%d M=%d nq=%d nW=%d: %s\n",
                                                 ns, is_norm, ntok, nq, nW, why.c_str());
                                }
                            }
                        }
                    }
                }
            }
            std::printf("Stage 1 Exactness [%s]: %d PASS, %d FAIL\n", fma_tag, pass, fail);
            if (fail != 0) return 1;
        }

        // ---- Stage 2: 16-Round Paired-ABBA (flushed before each half, synthetic 70-launch schedule at M=1 & M=8) ----
        if (do_speed) {
            std::printf("\n=== Stage 2: %d-Round 4-Half Paired-ABBA (flushed before each half, synthetic 70-launch schedule) ===\n",
                        nrounds);
            const auto sched_all = build_inkling_70_schedule();
            std::vector<SchedOp> sched_out, sched_norm;
            for (const auto &op : sched_all) {
                if (op.is_norm) sched_norm.push_back(op);
                else sched_out.push_back(op);
            }

            struct SpeedCase {
                const char *name;
                const std::vector<SchedOp> *ops;
                int ntok;
                int nW;
            };
            const std::array<SpeedCase, 6> scases = {{
                {"M=1_70step_nW0", &sched_all, 1, 0},
                {"M=1_70step_nW12", &sched_all, 1, 12},
                {"M=1_44out_nW0", &sched_out, 1, 0},
                {"M=1_26norm_nW0", &sched_norm, 1, 0},
                {"M=8_70step_nW0", &sched_all, 8, 0},
                {"M=8_26norm_nW0", &sched_norm, 8, 0},
            }};

            std::printf("  %-18s  %9s  %9s  %9s  %8s  %8s  %s\n",
                        "Schedule", "Inc(ms)", "NoPrv(ms)", "Delta", "Speedup", "ABBA", "Checksum");

            HostOutSnap sr{}, sc{};
            for (const auto &scase : scases) {
                const auto &ops = *scase.ops;
                const int ntok = scase.ntok;
                const int nW = scase.nW;
                const bool use_yl = (ntok > 1);
                const bool use_yp = (ntok == 1);

                auto run_sched = [&](bool cand, int bank_shift) -> double {
                    QueueDrainGuard drain{d.q, &skip_free};
                    run_l2_flush(d.q, d_flush, d_fsink, &skip_free);
                    DevOutRig &rig = cand ? out_cand : out_ref;
                    const fz::Warm wm = make_warm(nW, rig.wsink.data());
                    const double t0 = ink::now_s();
                    for (size_t i = 0; i < ops.size(); ++i) {
                        const auto &op = ops[i];
                        const int bank = (op.bank + bank_shift) % SCHED_BANKS;
                        const fz::MixF mf = build_mixf(op.ns, op.nq, bank, 0, op.qi0);
                        std::array<const float *, mixnp::NQ_MAX> wptrs{};
                        const float *wb = d_w.data() + static_cast<size_t>(bank) * static_cast<size_t>(mixnp::NQ_MAX) * E;
                        for (int j = 0; j < op.nq; ++j) wptrs[static_cast<size_t>(j)] = wb + static_cast<size_t>(j) * E;
                        fz::NormOut no = rig.make_nop(op.nq, wptrs, true, use_yl, use_yp);
                        float *out_p = op.is_norm ? nullptr : (rig.out.data() + GUARD);
                        const fz::NormOut *nop_p = op.is_norm ? &no : nullptr;
                        if (cand) {
                            mixnp::mix_live_nopriv(d.q, mixnp::MIX_NS_RMS, mf, SLOT_CAP, E, out_p, nop_p, 1e-6f, E, ntok, wm);
                        } else {
                            mlo::mix_live(d.q, mixnp::MIX_NS_RMS, mf, SLOT_CAP, E, out_p, nop_p, 1e-6f, E, ntok, wm);
                        }
                    }
                    wait_checked(d.q, &skip_free);
                    return (ink::now_s() - t0) * 1e3;
                };

                // Warmup
                (void)run_sched(false, 0);
                (void)run_sched(true, 0);

                const auto &last_op = ops.back();
                std::vector<double> inc_ms, cand_ms;
                inc_ms.reserve(static_cast<size_t>(nrounds));
                cand_ms.reserve(static_cast<size_t>(nrounds));
                int wins = 0;
                bool csum_ok = true;

                // True 4-half paired-ABBA per round: A(b0) -> B(b0) -> B(b1) -> A(b1)
                for (int r = 0; r < nrounds; ++r) {
                    const int b0 = (r * 2) % SCHED_BANKS;
                    const int b1 = (r * 2 + 1) % SCHED_BANKS;

                    const double ta1 = run_sched(false, b0);
                    sr.pull(d.q, out_ref, &skip_free);
                    const uint64_t ha1 = sr.digest_active(last_op.nq, ntok, !last_op.is_norm, last_op.is_norm, true, use_yl, use_yp);

                    const double tb1 = run_sched(true, b0);
                    sc.pull(d.q, out_cand, &skip_free);
                    const uint64_t hb1 = sc.digest_active(last_op.nq, ntok, !last_op.is_norm, last_op.is_norm, true, use_yl, use_yp);

                    const double tb2 = run_sched(true, b1);
                    sc.pull(d.q, out_cand, &skip_free);
                    const uint64_t hb2 = sc.digest_active(last_op.nq, ntok, !last_op.is_norm, last_op.is_norm, true, use_yl, use_yp);

                    const double ta2 = run_sched(false, b1);
                    sr.pull(d.q, out_ref, &skip_free);
                    const uint64_t ha2 = sr.digest_active(last_op.nq, ntok, !last_op.is_norm, last_op.is_norm, true, use_yl, use_yp);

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
                std::printf("  %-18s  %9.4f  %9.4f  %+9.4f  %+7.2f%%  %2d/%-2d    %s\n",
                            scase.name, med_i, med_c, delta, pct, wins, nrounds, csum_ok ? "EXACT" : "MISMATCH");
                if (!csum_ok) return 1;
            }
        }

        wait_checked(d.q, &skip_free);
        } // end device-buffer scope: all DevBuf::reset() waits run BEFORE skip_free check
        if (skip_free) return 1;
        std::printf("\nDONE [%s]\n", fma_tag);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
