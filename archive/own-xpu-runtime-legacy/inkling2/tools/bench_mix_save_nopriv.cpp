// bench_mix_save_nopriv.cpp: Tier-1 standalone Card-0 GPU resource gate (0 B priv / 0 B spill), pre-timing 0-ULP
// exactness verification, and 16-round cold-L2 paired-ABBA benchmark for Mega-Win #58C (src/mix_save_nopriv.hpp).
//
// Benchmarks synthetic-schedule save-bearing mix sequences matching Inkling-2-Mini op counts/shapes vs legacy fz::mix_fused_v<9> (priv=10,496 B):
//   - M1_8call [synthetic-schedule]: 1x SaveOnly (app 0) + 3x NormSave (apps 6,12,42; ns=2,3,4; warm=12) +
//                                    4x OutSave (apps 18,24,30,36; ns=2,3,2,3; warm=12) = 8 calls/step (NQA=56, ngq=7).
//   - M8_5call [synthetic-schedule]: 1x SaveOnly (app 0) + 4x OutSave (apps 18,24,30,36; ns=2,3,2,3; warm=0) = 5 calls/step (NQA=56).
//   - Plus individual standalone shapes (SaveOnly M=1/8, OutSave/NormSave M=1/8).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_mix_save_nopriv.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_mix_save_nopriv.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 bench_mix_save_nopriv [card=0]
//   Env: BENCH_ROUNDS=16 (default 16; <16 prints [diagnostic])
//
// Hardware safety: Card 0 default, ZERO P2P, ZERO pinned/USM-host/shared memory, live Sysman VRAM preflight
// (+256 MiB margin, refuses if NOT LIVE), <=32 MiB chunked uploads, direct sycl::aligned_alloc_device/free with
// shared skip_free QueueDrainGuard, explicit inner scope cleanup BEFORE skip_free check, 36 MiB L2 flush per half.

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
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/mix_save_nopriv.hpp"

using namespace ink;

namespace {

constexpr int E = mixsnp::E;           // 2304
constexpr int NQA_LIVE = 56;           // exact Inkling-2-Mini query row count (ngq = 7)
constexpr int T_CAP = 16;
constexpr int SLOT_CAP = 12;
constexpr int N_BANKS = 4;             // distinct rotating banks so sequential calls stay cold
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t FLUSH_BYTES = 36u * 1024u * 1024u; // 2x B70 18 MiB L2
constexpr size_t WARM_BYTES = 3u * 1024u * 1024u;   // exact 3 MiB production warm window (12 WGs)
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t POISON_REF_U32 = 0x41234567u;
constexpr uint32_t POISON_CAND_U32 = 0x41765432u;
constexpr uint32_t WARM_TRIG_U32 = 0x9e3779b9u;

inline float u32_f(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline uint32_t f_u32(float f) noexcept { return std::bit_cast<uint32_t>(f); }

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
    DevBuf(sycl::queue &qq, size_t n, bool *sf) : q(&qq), count(n), skip_free(sf) {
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
            std::printf("R. %-44s args=%2u  private=%4zu B  spill=UNSUPPORTED  max_wg=%zu\n",
                        label, nargs, res.priv, res.max_wg);
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-44s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-44s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

bool check_resource_gate(Device &d) {
    std::printf("\n=== Stage 0: Resource Gate (ALL 18 kernels: 0 B private / 0 B spill / max_wg >= 256) ===\n");
    bool all_ok = true;
    auto chk = [&](const KernelRes &r, const char *name) {
        if (!r.ok || r.priv != 0u || r.spill != 0u || r.max_wg < static_cast<size_t>(mixsnp::WG)) {
            std::printf("  FAIL resource gate on %s: ok=%d priv=%zu spill=%zu max_wg=%zu\n",
                        name, r.ok ? 1 : 0, r.priv, r.spill, r.max_wg);
            all_ok = false;
        }
    };
    chk(query_kernel_res<mixsnp::MixSaveOnlyNoPrivK<false>>(d, "MixSaveOnlyNoPrivK<false>"), "MixSaveOnlyNoPrivK<false>");
    chk(query_kernel_res<mixsnp::MixSaveOnlyNoPrivK<true>>(d, "MixSaveOnlyNoPrivK<true>"), "MixSaveOnlyNoPrivK<true>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<2, false>>(d, "MixOutSaveNoPrivK<2,false>"), "MixOutSaveNoPrivK<2,false>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<3, false>>(d, "MixOutSaveNoPrivK<3,false>"), "MixOutSaveNoPrivK<3,false>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<4, false>>(d, "MixOutSaveNoPrivK<4,false>"), "MixOutSaveNoPrivK<4,false>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<5, false>>(d, "MixOutSaveNoPrivK<5,false>"), "MixOutSaveNoPrivK<5,false>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<2, true>>(d, "MixOutSaveNoPrivK<2,true>"), "MixOutSaveNoPrivK<2,true>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<3, true>>(d, "MixOutSaveNoPrivK<3,true>"), "MixOutSaveNoPrivK<3,true>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<4, true>>(d, "MixOutSaveNoPrivK<4,true>"), "MixOutSaveNoPrivK<4,true>");
    chk(query_kernel_res<mixsnp::MixOutSaveNoPrivK<5, true>>(d, "MixOutSaveNoPrivK<5,true>"), "MixOutSaveNoPrivK<5,true>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<2, false>>(d, "MixNormSaveNoPrivK<2,false>"), "MixNormSaveNoPrivK<2,false>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<3, false>>(d, "MixNormSaveNoPrivK<3,false>"), "MixNormSaveNoPrivK<3,false>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<4, false>>(d, "MixNormSaveNoPrivK<4,false>"), "MixNormSaveNoPrivK<4,false>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<5, false>>(d, "MixNormSaveNoPrivK<5,false>"), "MixNormSaveNoPrivK<5,false>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<2, true>>(d, "MixNormSaveNoPrivK<2,true>"), "MixNormSaveNoPrivK<2,true>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<3, true>>(d, "MixNormSaveNoPrivK<3,true>"), "MixNormSaveNoPrivK<3,true>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<4, true>>(d, "MixNormSaveNoPrivK<4,true>"), "MixNormSaveNoPrivK<4,true>");
    chk(query_kernel_res<mixsnp::MixNormSaveNoPrivK<5, true>>(d, "MixNormSaveNoPrivK<5,true>"), "MixNormSaveNoPrivK<5,true>");
    std::printf("Resource gate: %s\n", all_ok ? "PASS (18/18 kernels 0 B priv, 0 B spill)" : "FAIL");
    return all_ok;
}

struct StepOp {
    mixsnp::SaveKind kind;
    int ns;
    int nq;
    int ntok;
    int qi0;
    int mk_slot;
    int warm_wg; // 0 or 12
    int bank;
};

struct Scenario {
    const char *name;
    int reps; // inner repetitions per timed half (1 for full schedules, >1 for single-kernel microbench)
    std::vector<StepOp> ops;
};

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        const int card = (argc > 1) ? parse_strict_int("card", argv[1], 0, 15) : 0;
        const int rounds = env_strict_int("BENCH_ROUNDS", 16, 1, 64);
        const char *diag_tag = (rounds < 16) ? " [diagnostic]" : "";

        Device d(card);
        std::printf("bench_mix_save_nopriv [%s]%s on card %d (%s), rounds=%d\n",
                    fma_tag, diag_tag, card, d.dev.get_info<sycl::info::device::name>().c_str(), rounds);

        // Live Sysman VRAM preflight (fail-closed: refuse if Sysman free memory is NOT LIVE!)
        size_t live_free = 0;
        if (!d.free_mem_opt(live_free)) {
            std::fprintf(stderr, "FATAL: Sysman live free VRAM is NOT LIVE (run with ZES_ENABLE_SYSMAN=1)\n");
            return 1;
        }
        constexpr size_t NEED_BYTES = 128u * 1024u * 1024u;
        std::printf("VRAM preflight: live_free=%.1f MiB, need=%.1f MiB + %.1f MiB margin\n",
                    static_cast<double>(live_free) / 1048576.0,
                    static_cast<double>(NEED_BYTES) / 1048576.0,
                    static_cast<double>(VRAM_MARGIN_BYTES) / 1048576.0);
        if (live_free < NEED_BYTES + VRAM_MARGIN_BYTES) {
            std::fprintf(stderr, "FATAL: insufficient live free VRAM\n");
            return 1;
        }

        if (!check_resource_gate(d)) {
            return 1;
        }

        bool skip_free = false;
        int status = 0;
        { // Explicit inner scope: ALL DevBufs & QueueDrainGuards destroy & drain BEFORE skip_free check!
            std::mt19937 rng(0x58C0B34Cu);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

            const size_t st_slot_elems = static_cast<size_t>(T_CAP) * static_cast<size_t>(E);
            const size_t st_bank_elems = static_cast<size_t>(SLOT_CAP) * st_slot_elems;
            const size_t q_bank_elems = static_cast<size_t>(NQA_LIVE) * static_cast<size_t>(E);
            const size_t w_bank_elems = 3u * static_cast<size_t>(E);
            const size_t tinv_elems = static_cast<size_t>(SLOT_CAP) * static_cast<size_t>(T_CAP);
            const size_t tsc_elems = static_cast<size_t>(SLOT_CAP) * static_cast<size_t>(T_CAP) * static_cast<size_t>(NQA_LIVE);
            const size_t out_bank_elems = 3u * 8u * static_cast<size_t>(E);
            const size_t xlf = xlane_floats(E);
            std::vector<uint8_t> yl_live_col(xlf, 0u);
            for (int i = 0; i < E; ++i) yl_live_col[xlane_at(i)] = 1u;

            const size_t yl_bank_elems = 3u * 8u * xlf;
            const size_t warm_words = WARM_BYTES / sizeof(uint32_t);

            std::array<DevBuf<float>, N_BANKS> d_st, d_q, d_w;
            std::array<DevBuf<uint64_t>, N_BANKS> d_qall;
            std::array<std::vector<uint64_t>, N_BANKS> h_qall_dev;
            std::array<DevBuf<uint32_t>, N_BANKS> d_warm;
            std::array<DevBuf<float>, N_BANKS> d_tinv_inc, d_tinv_cand, d_tsc_inc, d_tsc_cand;
            std::array<DevBuf<float>, N_BANKS> d_out_inc, d_out_cand, d_y_inc, d_y_cand, d_yl_inc, d_yl_cand;
            std::vector<size_t> h_qext(NQA_LIVE, static_cast<size_t>(E));

            DevBuf<uint32_t> d_sink_inc(d.q, 1u, &skip_free);
            DevBuf<uint32_t> d_sink_cand(d.q, 1u, &skip_free);
            DevBuf<uint32_t> d_flush(d.q, FLUSH_BYTES / sizeof(uint32_t), &skip_free);
            DevBuf<uint32_t> d_fsink(d.q, 1u, &skip_free);

            {
                std::vector<uint32_t> hf(d_flush.size());
                for (size_t i = 0; i < hf.size(); ++i) hf[i] = static_cast<uint32_t>(i * 2654435761u + 17u);
                upload_chunked(d.q, d_flush.data(), hf.data(), hf.size(), &skip_free);
            }

            std::array<std::vector<float>, N_BANKS> h_tinv_seed, h_tsc_seed;
            for (int b = 0; b < N_BANKS; ++b) {
                const size_t bu = static_cast<size_t>(b);
                std::vector<float> hst(st_bank_elems), hq(q_bank_elems), hw(w_bank_elems);
                for (float &v : hst) v = dist(rng);
                for (float &v : hq) v = dist(rng);
                for (float &v : hw) v = 0.5f + 0.5f * dist(rng);
                std::vector<uint32_t> hwm(warm_words);
                for (size_t i = 0; i < hwm.size(); ++i) hwm[i] = static_cast<uint32_t>((i + 1u + bu * 7u) * 1664525u + 1u);
                // Calibrate ONLY gid=0 stripe (for warm_wg=12, N=3072) to trigger WARM_TRIG_U32, and ensure all gid>0
                // stripes never collide with WARM_TRIG_U32 -> race-free single-writer warm fixture for incumbent & cand!
                {
                    constexpr size_t N_WARM_WI = 12u * static_cast<size_t>(mixsnp::WG);
                    const size_t np = WARM_BYTES / 32u;
                    for (size_t gid = 0; gid < N_WARM_WI; ++gid) {
                        uint32_t xr = 0u;
                        for (size_t i = gid + N_WARM_WI; i < np; i += N_WARM_WI) xr ^= hwm[i * 8u];
                        if (gid == 0u) {
                            hwm[0] = WARM_TRIG_U32 ^ xr;
                        } else if ((hwm[gid * 8u] ^ xr) == WARM_TRIG_U32) {
                            hwm[gid * 8u] ^= 1u;
                        }
                    }
                }

                d_st[bu] = DevBuf<float>(d.q, st_bank_elems, &skip_free);
                d_q[bu] = DevBuf<float>(d.q, q_bank_elems, &skip_free);
                d_w[bu] = DevBuf<float>(d.q, w_bank_elems, &skip_free);
                d_qall[bu] = DevBuf<uint64_t>(d.q, NQA_LIVE, &skip_free);
                d_warm[bu] = DevBuf<uint32_t>(d.q, warm_words, &skip_free);
                d_tinv_inc[bu] = DevBuf<float>(d.q, tinv_elems, &skip_free);
                d_tinv_cand[bu] = DevBuf<float>(d.q, tinv_elems, &skip_free);
                d_tsc_inc[bu] = DevBuf<float>(d.q, tsc_elems, &skip_free);
                d_tsc_cand[bu] = DevBuf<float>(d.q, tsc_elems, &skip_free);
                d_out_inc[bu] = DevBuf<float>(d.q, out_bank_elems, &skip_free);
                d_out_cand[bu] = DevBuf<float>(d.q, out_bank_elems, &skip_free);
                d_y_inc[bu] = DevBuf<float>(d.q, out_bank_elems, &skip_free);
                d_y_cand[bu] = DevBuf<float>(d.q, out_bank_elems, &skip_free);
                d_yl_inc[bu] = DevBuf<float>(d.q, yl_bank_elems, &skip_free);
                d_yl_cand[bu] = DevBuf<float>(d.q, yl_bank_elems, &skip_free);

                upload_chunked(d.q, d_st[bu].data(), hst.data(), hst.size(), &skip_free);
                upload_chunked(d.q, d_q[bu].data(), hq.data(), hq.size(), &skip_free);
                upload_chunked(d.q, d_w[bu].data(), hw.data(), hw.size(), &skip_free);
                upload_chunked(d.q, d_warm[bu].data(), hwm.data(), hwm.size(), &skip_free);

                // Initialize full tinv/tsc deterministically BEFORE seeding slots 0..4 so ZERO uninitialized bytes exist!
                {
                    std::vector<float> ti_zero(tinv_elems, u32_f(POISON_REF_U32));
                    std::vector<float> ts_zero(tsc_elems, u32_f(POISON_REF_U32));
                    upload_chunked(d.q, d_tinv_inc[bu].data(), ti_zero.data(), tinv_elems, &skip_free);
                    upload_chunked(d.q, d_tsc_inc[bu].data(), ts_zero.data(), tsc_elems, &skip_free);
                }

                h_qall_dev[bu].resize(NQA_LIVE);
                for (int q = 0; q < NQA_LIVE; ++q) {
                    h_qall_dev[bu][static_cast<size_t>(q)] =
                        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_q[bu].data() + static_cast<size_t>(q) * E));
                }
                upload_chunked(d.q, d_qall[bu].data(), h_qall_dev[bu].data(), NQA_LIVE, &skip_free);

                // Seed slots 0..4 (rows 0..7) on GPU via incumbent save_state so all block lookups read valid finite values!
                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    for (int sl = 0; sl < 5; ++sl) {
                        fz::MixF a{};
                        a.st[0] = d_st[bu].data() + static_cast<size_t>(sl) * st_slot_elems;
                        a.ns = 1;
                        a.nq = 0;
                        a.tinv = d_tinv_inc[bu].data();
                        a.tsc = d_tsc_inc[bu].data();
                        a.T = T_CAP;
                        a.NQA = NQA_LIVE;
                        a.t0 = 0;
                        a.mk_slot = sl;
                        a.qall = d_qall[bu].data();
                        fz::mix_fused(d.q, a, E, nullptr, nullptr, 1e-6f, E, 8, fz::Warm{}, 1);
                    }
                    wait_checked(d.q, &skip_free);
                }
                h_tinv_seed[bu].resize(tinv_elems);
                h_tsc_seed[bu].resize(tsc_elems);
                download_sync(d.q, h_tinv_seed[bu].data(), d_tinv_inc[bu].data(), tinv_elems, &skip_free);
                download_sync(d.q, h_tsc_seed[bu].data(), d_tsc_inc[bu].data(), tsc_elems, &skip_free);
            }

            // Build synthetic save-bearing schedules matching Inkling-2-Mini op counts/shapes + single-kernel shapes
            const std::vector<Scenario> scenarios = {
                {"M1_8call [synthetic-schedule]", 1, {
                    {mixsnp::SaveKind::SAVE_ONLY, 1, 0, 1, 0,  5,  0, 0}, // app 0 shape
                    {mixsnp::SaveKind::NORM_SAVE, 2, 1, 1, 4,  6, 12, 1}, // app 6 shape
                    {mixsnp::SaveKind::NORM_SAVE, 3, 1, 1, 8,  7, 12, 2}, // app 12 shape
                    {mixsnp::SaveKind::OUT_SAVE,  2, 1, 1, 12, 8, 12, 3}, // app 18 shape
                    {mixsnp::SaveKind::OUT_SAVE,  3, 1, 1, 16, 9, 12, 0}, // app 24 shape
                    {mixsnp::SaveKind::OUT_SAVE,  2, 1, 1, 20, 10, 12, 1}, // app 30 shape
                    {mixsnp::SaveKind::OUT_SAVE,  3, 1, 1, 24, 11, 12, 2}, // app 36 shape
                    {mixsnp::SaveKind::NORM_SAVE, 4, 1, 1, 28, 5, 12, 3}, // app 42 shape
                }},
                {"M8_5call [synthetic-schedule]", 1, {
                    {mixsnp::SaveKind::SAVE_ONLY, 1, 0, 8, 0,  5, 0, 0}, // app 0 shape
                    {mixsnp::SaveKind::OUT_SAVE,  2, 1, 8, 12, 6, 0, 1}, // app 18 shape
                    {mixsnp::SaveKind::OUT_SAVE,  3, 1, 8, 16, 7, 0, 2}, // app 24 shape
                    {mixsnp::SaveKind::OUT_SAVE,  2, 1, 8, 20, 8, 0, 3}, // app 30 shape
                    {mixsnp::SaveKind::OUT_SAVE,  3, 1, 8, 24, 9, 0, 0}, // app 36 shape
                }},
                {"SaveOnly_M1 (app 0)", 1, {
                    {mixsnp::SaveKind::SAVE_ONLY, 1, 0, 1, 0, 6, 0, 0},
                }},
                {"SaveOnly_M8 (app 0)", 1, {
                    {mixsnp::SaveKind::SAVE_ONLY, 1, 0, 8, 0, 6, 0, 0},
                }},
                {"NormSave_ns3_M1_warm12", 1, {
                    {mixsnp::SaveKind::NORM_SAVE, 3, 1, 1, 8, 7, 12, 1},
                }},
                {"OutSave_ns3_M1_warm12", 1, {
                    {mixsnp::SaveKind::OUT_SAVE, 3, 1, 1, 16, 8, 12, 2},
                }},
                {"OutSave_ns3_M8_nowarm", 1, {
                    {mixsnp::SaveKind::OUT_SAVE, 3, 1, 8, 16, 8, 0, 2},
                }},
                {"NormSave_ns4_M8_nowarm", 1, {
                    {mixsnp::SaveKind::NORM_SAVE, 4, 1, 8, 28, 9, 0, 3},
                }},
            };

            // Pre-build all incumbent MixF/NormOut/Warm descriptors AND candidate SavePlans OUTSIDE timed loops!
            struct PreparedOp {
                StepOp op{};
                fz::MixF a_inc{};
                fz::NormOut no_inc{};
                float *out_inc = nullptr;
                fz::Warm wm_inc{};
                bool is_norm = false;
                std::optional<mixsnp::SavePlan> plan_cand;
            };
            std::vector<std::vector<PreparedOp>> prep(scenarios.size());
            for (size_t si = 0; si < scenarios.size(); ++si) {
                prep[si].reserve(scenarios[si].ops.size());
                for (const auto &op : scenarios[si].ops) {
                    const size_t bu = static_cast<size_t>(op.bank % N_BANKS);
                    PreparedOp po{};
                    po.op = op;
                    po.is_norm = (op.kind == mixsnp::SaveKind::NORM_SAVE);

                    auto fill_args = [&](bool use_cand, fz::MixF &a, fz::NormOut &no, float *&out_p, fz::Warm &wm) {
                        a = fz::MixF{};
                        a.ns = op.ns;
                        for (int s = 0; s < op.ns; ++s) {
                            a.st[s] = d_st[bu].data() + static_cast<size_t>(s) * st_slot_elems;
                            if (s + 1 < op.ns) a.slot[s] = s;
                        }
                        a.query = (op.nq > 0) ? (d_q[bu].data() + static_cast<size_t>(op.qi0) * E) : nullptr;
                        a.nq = op.nq;
                        a.qi0 = op.qi0;
                        a.tinv = use_cand ? d_tinv_cand[bu].data() : d_tinv_inc[bu].data();
                        a.tsc = use_cand ? d_tsc_cand[bu].data() : d_tsc_inc[bu].data();
                        a.T = T_CAP;
                        a.NQA = NQA_LIVE;
                        a.t0 = 0;
                        a.mk_slot = op.mk_slot;
                        a.qall = d_qall[bu].data();

                        no = fz::NormOut{};
                        if (po.is_norm) {
                            for (int j = 0; j < op.nq; ++j) {
                                no.y[j] = (use_cand ? d_y_cand[bu].data() : d_y_inc[bu].data()) + static_cast<size_t>(j) * 8u * E;
                                no.w[j] = d_w[bu].data() + static_cast<size_t>(j) * E;
                                if (op.ntok > 1) {
                                    no.yl[j] = (use_cand ? d_yl_cand[bu].data() : d_yl_inc[bu].data()) +
                                               static_cast<size_t>(j) * 8u * xlf;
                                }
                            }
                        }
                        out_p = (op.kind == mixsnp::SaveKind::OUT_SAVE)
                                    ? (use_cand ? d_out_cand[bu].data() : d_out_inc[bu].data())
                                    : nullptr;
                        wm = fz::Warm{};
                        if (op.warm_wg > 0) {
                            wm.nwg = op.warm_wg;
                            wm.sink = use_cand ? d_sink_cand.data() : d_sink_inc.data();
                            wm.s.k = 1;
                            wm.s.p[0] = reinterpret_cast<const uint8_t *>(d_warm[bu].data());
                            wm.s.n[0] = WARM_BYTES;
                        }
                    };

                    fill_args(false, po.a_inc, po.no_inc, po.out_inc, po.wm_inc);
                    fz::MixF a_c{};
                    fz::NormOut no_c{};
                    float *out_c = nullptr;
                    fz::Warm wm_c{};
                    fill_args(true, a_c, no_c, out_c, wm_c);
                    const mixsnp::SaveSpec sp_c =
                        mixsnp::make_spec(a_c, SLOT_CAP, E, out_c, po.is_norm ? &no_c : nullptr, 1e-6f, E, op.ntok,
                                          wm_c, h_qall_dev[bu].data(), h_qall_dev[bu].size(), h_qext.data());
                    po.plan_cand.emplace(mixsnp::SavePlan::make(sp_c));
                    prep[si].push_back(std::move(po));
                }
            }

            auto run_prepared = [&](const PreparedOp &po, bool use_cand) {
                if (!use_cand) {
                    fz::mix_fused(d.q, po.a_inc, E, po.out_inc, po.is_norm ? &po.no_inc : nullptr, 1e-6f, E,
                                  po.op.ntok, po.wm_inc, 1);
                } else {
                    mixsnp::launch_save_plan<>(d.q, *po.plan_cand);
                }
            };

            // Stage 1: Untimed pre-timing 0-ULP verification on ALL scenarios (outputs + yl holes + tinv/tsc snapshots + warm sink!)
            std::printf("\n=== Stage 1: Pre-Timing 0-ULP Verification (ALL Scenarios: outputs + yl holes + tinv/tsc + sink) ===\n");
            std::vector<bool> sc_exact(scenarios.size(), false);
            for (size_t si = 0; si < scenarios.size(); ++si) {
                const auto &sc = scenarios[si];
                std::array<std::vector<float>, N_BANKS> ti_snap_r, ti_snap_c, ts_snap_r, ts_snap_c;
                for (int b = 0; b < N_BANKS; ++b) {
                    const size_t bu = static_cast<size_t>(b);
                    ti_snap_r[bu] = h_tinv_seed[bu];
                    ti_snap_c[bu] = h_tinv_seed[bu];
                    ts_snap_r[bu] = h_tsc_seed[bu];
                    ts_snap_c[bu] = h_tsc_seed[bu];
                    // Distinct poisons for ALL unseeded slots (5..SLOT_CAP-1) AND unseeded rows (t >= 8) of slots 0..4!
                    for (size_t row = 0; row < tinv_elems; ++row) {
                        const int sl = static_cast<int>(row / T_CAP);
                        const int at = static_cast<int>(row % T_CAP);
                        if (sl >= 5 || at >= 8) {
                            ti_snap_r[bu][row] = u32_f(POISON_REF_U32);
                            ti_snap_c[bu][row] = u32_f(POISON_CAND_U32);
                            for (int q = 0; q < NQA_LIVE; ++q) {
                                ts_snap_r[bu][row * NQA_LIVE + static_cast<size_t>(q)] = u32_f(POISON_REF_U32);
                                ts_snap_c[bu][row * NQA_LIVE + static_cast<size_t>(q)] = u32_f(POISON_CAND_U32);
                            }
                        }
                    }
                    upload_chunked(d.q, d_tinv_inc[bu].data(), ti_snap_r[bu].data(), tinv_elems, &skip_free);
                    upload_chunked(d.q, d_tinv_cand[bu].data(), ti_snap_c[bu].data(), tinv_elems, &skip_free);
                    upload_chunked(d.q, d_tsc_inc[bu].data(), ts_snap_r[bu].data(), tsc_elems, &skip_free);
                    upload_chunked(d.q, d_tsc_cand[bu].data(), ts_snap_c[bu].data(), tsc_elems, &skip_free);

                    std::vector<float> po_r(out_bank_elems, u32_f(POISON_REF_U32));
                    std::vector<float> po_c(out_bank_elems, u32_f(POISON_CAND_U32));
                    std::vector<float> pl_r(yl_bank_elems, u32_f(POISON_REF_U32));
                    std::vector<float> pl_c(yl_bank_elems, u32_f(POISON_CAND_U32));
                    upload_chunked(d.q, d_out_inc[bu].data(), po_r.data(), out_bank_elems, &skip_free);
                    upload_chunked(d.q, d_out_cand[bu].data(), po_c.data(), out_bank_elems, &skip_free);
                    upload_chunked(d.q, d_y_inc[bu].data(), po_r.data(), out_bank_elems, &skip_free);
                    upload_chunked(d.q, d_y_cand[bu].data(), po_c.data(), out_bank_elems, &skip_free);
                    upload_chunked(d.q, d_yl_inc[bu].data(), pl_r.data(), yl_bank_elems, &skip_free);
                    upload_chunked(d.q, d_yl_cand[bu].data(), pl_c.data(), yl_bank_elems, &skip_free);
                }
                const uint32_t z0 = 0u;
                upload_chunked(d.q, d_sink_inc.data(), &z0, 1u, &skip_free);
                upload_chunked(d.q, d_sink_cand.data(), &z0, 1u, &skip_free);

                bool exact = true;
                bool any_warm = false;
                for (const auto &po : prep[si]) {
                    const auto &op = po.op;
                    if (op.warm_wg > 0) any_warm = true;
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        run_prepared(po, false);
                        run_prepared(po, true);
                        wait_checked(d.q, &skip_free);
                    }
                    const size_t bu = static_cast<size_t>(op.bank % N_BANKS);
                    // Verify ALL table entries in bank bu: ONLY the current op's (op.mk_slot, 0..op.ntok-1) rows may
                    // change (and must match 0-ULP); every other row MUST match its pre-operation snapshot!
                    std::vector<float> ti_r(tinv_elems), ti_c(tinv_elems);
                    std::vector<float> ts_r(tsc_elems), ts_c(tsc_elems);
                    download_sync(d.q, ti_r.data(), d_tinv_inc[bu].data(), tinv_elems, &skip_free);
                    download_sync(d.q, ti_c.data(), d_tinv_cand[bu].data(), tinv_elems, &skip_free);
                    download_sync(d.q, ts_r.data(), d_tsc_inc[bu].data(), tsc_elems, &skip_free);
                    download_sync(d.q, ts_c.data(), d_tsc_cand[bu].data(), tsc_elems, &skip_free);
                    for (size_t row = 0; row < tinv_elems; ++row) {
                        const int sl = static_cast<int>(row / T_CAP);
                        const int at = static_cast<int>(row % T_CAP);
                        const bool cur_op_row = (sl == op.mk_slot && at < op.ntok);
                        if (cur_op_row) {
                            if (f_u32(ti_r[row]) != f_u32(ti_c[row])) exact = false;
                            if (std::memcmp(&ts_r[row * NQA_LIVE], &ts_c[row * NQA_LIVE],
                                            static_cast<size_t>(NQA_LIVE) * sizeof(float)) != 0) {
                                exact = false;
                            }
                            ti_snap_r[bu][row] = ti_r[row];
                            ti_snap_c[bu][row] = ti_c[row];
                            std::memcpy(&ts_snap_r[bu][row * NQA_LIVE], &ts_r[row * NQA_LIVE],
                                        static_cast<size_t>(NQA_LIVE) * sizeof(float));
                            std::memcpy(&ts_snap_c[bu][row * NQA_LIVE], &ts_c[row * NQA_LIVE],
                                        static_cast<size_t>(NQA_LIVE) * sizeof(float));
                        } else {
                            if (f_u32(ti_r[row]) != f_u32(ti_snap_r[bu][row]) ||
                                f_u32(ti_c[row]) != f_u32(ti_snap_c[bu][row])) exact = false;
                            if (std::memcmp(&ts_r[row * NQA_LIVE], &ts_snap_r[bu][row * NQA_LIVE],
                                            static_cast<size_t>(NQA_LIVE) * sizeof(float)) != 0 ||
                                std::memcmp(&ts_c[row * NQA_LIVE], &ts_snap_c[bu][row * NQA_LIVE],
                                            static_cast<size_t>(NQA_LIVE) * sizeof(float)) != 0) {
                                exact = false;
                            }
                        }
                    }
                    // Verify outputs (including exact xlane mapped cols vs unwritten padding holes!)
                    if (op.kind == mixsnp::SaveKind::OUT_SAVE) {
                        const size_t n_el = static_cast<size_t>(op.nq) * static_cast<size_t>(op.ntok) * static_cast<size_t>(E);
                        std::vector<float> r(n_el), c(n_el);
                        download_sync(d.q, r.data(), d_out_inc[bu].data(), n_el, &skip_free);
                        download_sync(d.q, c.data(), d_out_cand[bu].data(), n_el, &skip_free);
                        if (std::memcmp(r.data(), c.data(), n_el * sizeof(float)) != 0) exact = false;
                    } else if (op.kind == mixsnp::SaveKind::NORM_SAVE) {
                        const size_t n_el = static_cast<size_t>(op.ntok) * static_cast<size_t>(E);
                        std::vector<float> r(n_el), c(n_el);
                        for (int j = 0; j < op.nq; ++j) {
                            download_sync(d.q, r.data(), d_y_inc[bu].data() + static_cast<size_t>(j) * 8u * E, n_el, &skip_free);
                            download_sync(d.q, c.data(), d_y_cand[bu].data() + static_cast<size_t>(j) * 8u * E, n_el, &skip_free);
                            if (std::memcmp(r.data(), c.data(), n_el * sizeof(float)) != 0) exact = false;
                            if (op.ntok > 1) {
                                const size_t nl_el = static_cast<size_t>(op.ntok) * xlf;
                                std::vector<float> rl(nl_el), cl(nl_el);
                                download_sync(d.q, rl.data(), d_yl_inc[bu].data() + static_cast<size_t>(j) * 8u * xlf, nl_el, &skip_free);
                                download_sync(d.q, cl.data(), d_yl_cand[bu].data() + static_cast<size_t>(j) * 8u * xlf, nl_el, &skip_free);
                                for (int t = 0; t < op.ntok; ++t) {
                                    for (size_t col = 0; col < xlf; ++col) {
                                        const size_t idx = static_cast<size_t>(t) * xlf + col;
                                        if (yl_live_col[col] != 0u) {
                                            if (f_u32(rl[idx]) != f_u32(cl[idx])) exact = false;
                                        } else {
                                            if (f_u32(rl[idx]) != POISON_REF_U32 || f_u32(cl[idx]) != POISON_CAND_U32) {
                                                exact = false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                uint32_t sr = 0u, sck = 0u;
                download_sync(d.q, &sr, d_sink_inc.data(), 1u, &skip_free);
                download_sync(d.q, &sck, d_sink_cand.data(), 1u, &skip_free);
                const uint32_t want_sink = any_warm ? WARM_TRIG_U32 : 0u;
                if (sr != want_sink || sck != want_sink) exact = false;

                sc_exact[si] = exact;
                std::printf("  %-34s %s (sink=%08x/%08x)\n", sc.name, exact ? "0-ULP EXACT" : "FAIL MISMATCH", sr, sck);
                if (!exact) status = 1;
            }
            if (status != 0) {
                std::fprintf(stderr, "FATAL: pre-timing 0-ULP check failed!\n");
            } else {
                // Stage 2: 16-round cold-L2 4-half paired ABBA timing (pre-built SavePlans outside timed loop!)
                std::printf("\n=== Stage 2: %d-Round Cold-L2 (36 MiB Flush/Half) Paired ABBA%s ===\n", rounds, diag_tag);
                std::printf("%-34s %9s %9s %9s %8s %9s %8s %6s\n",
                            "Scenario", "Inc_ms", "Cand_ms", "Delta_ms", "Saved%", "Speedup_x", "Wins/R", "Exact");

                for (size_t si = 0; si < scenarios.size(); ++si) {
                    const auto &sc = scenarios[si];
                    // Re-seed banks cleanly before timing
                    for (int b = 0; b < N_BANKS; ++b) {
                        const size_t bu = static_cast<size_t>(b);
                        upload_chunked(d.q, d_tinv_inc[bu].data(), h_tinv_seed[bu].data(), tinv_elems, &skip_free);
                        upload_chunked(d.q, d_tinv_cand[bu].data(), h_tinv_seed[bu].data(), tinv_elems, &skip_free);
                        upload_chunked(d.q, d_tsc_inc[bu].data(), h_tsc_seed[bu].data(), tsc_elems, &skip_free);
                        upload_chunked(d.q, d_tsc_cand[bu].data(), h_tsc_seed[bu].data(), tsc_elems, &skip_free);
                    }

                    auto run_half = [&](bool use_cand) -> double {
                        QueueDrainGuard drain{d.q, &skip_free};
                        run_l2_flush(d.q, d_flush, d_fsink, &skip_free);
                        const double t0 = ink::now_s();
                        for (int r = 0; r < sc.reps; ++r) {
                            for (const auto &po : prep[si]) run_prepared(po, use_cand);
                        }
                        wait_checked(d.q, &skip_free);
                        return (ink::now_s() - t0) * 1e3 / static_cast<double>(sc.reps);
                    };

                    // 2 untimed warmups
                    for (int w = 0; w < 2; ++w) {
                        (void)run_half(false);
                        (void)run_half(true);
                    }

                    std::vector<double> inc_ms(static_cast<size_t>(rounds));
                    std::vector<double> cand_ms(static_cast<size_t>(rounds));
                    int wins = 0;
                    for (int r = 0; r < rounds; ++r) {
                        // 4-half paired ABBA
                        const double a1 = run_half(false);
                        const double b1 = run_half(true);
                        const double b2 = run_half(true);
                        const double a2 = run_half(false);
                        const double a_avg = 0.5 * (a1 + a2);
                        const double b_avg = 0.5 * (b1 + b2);
                        inc_ms[static_cast<size_t>(r)] = a_avg;
                        cand_ms[static_cast<size_t>(r)] = b_avg;
                        if (b_avg < a_avg) ++wins;
                    }

                    const double med_inc = median_val(inc_ms);
                    const double med_cand = median_val(cand_ms);
                    const double delta = med_cand - med_inc;
                    const double saved_pct = (med_inc > 0.0) ? ((med_inc - med_cand) / med_inc * 100.0) : 0.0;
                    const double speedup = (med_cand > 0.0) ? (med_inc / med_cand) : 0.0;
                    std::printf("%-34s %9.4f %9.4f %+9.4f %+7.2f%% %8.3fx %4d/%-3d %6s\n",
                                sc.name, med_inc, med_cand, delta, saved_pct, speedup, wins, rounds,
                                sc_exact[si] ? "EXACT" : "FAIL");
                }
            }

            wait_checked(d.q, &skip_free);
        } // <-- ALL DevBufs & QueueDrainGuards destroyed and drained BEFORE skip_free check!

        if (skip_free) return 1;
        if (status != 0) return status;
        std::printf("\nDONE [%s]%s\n", fma_tag, diag_tag);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
