// bench_df2_inj_batch.cpp: Tier-1 Card-0 16-round cold-L2 paired-ABBA shootout + resource gate
// for Mega-Win #57C (src/df2_inj_batch.hpp — 15->2 Full 5-Layer Batch vs 15->10 Paired-Per-Layer vs 15 Incumbent).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/bench_df2_inj_batch.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/bench_df2_inj_batch.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 bench_df2_inj_batch [card=0]
//   Env: BENCH_ROUNDS=16 BENCH_BANKS=2
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), direct sycl::aligned_alloc_device/free destroyed in inner scope BEFORE exit
// status check, shared skip_free wait_checked, untimed 36 MiB L2 flush per ABBA half, ink::now_s() timing.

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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include "../src/df2_inj_batch.hpp"

using namespace ink;

namespace {

constexpr int NL = df2ib::NL;                   // 5
constexpr int E_COLS = 2304;                    // inp_g width
constexpr int HKV = df2ib::HKV_DEF;             // 8
constexpr int HD = df2ib::HD_DEF;               // 128
constexpr int KD = df2ib::KD_DEF;               // 1024
constexpr int RING = 4096;                      // exact production DFlash2 ring size
constexpr size_t RB_Q8P = (E_COLS / 32) * 34u;  // 2448 B (16B aligned)
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t FLUSH_BYTES = 36u * 1024u * 1024u; // 2x B70 18 MiB L2
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;

// Exact line-for-line replica of df2_detail::head_norm_rope_df2 & CtxKvK<HKV, HD> (src/dflash2.hpp:88-137).
template <int HKV_V, int HD_V>
struct IncCtxKvK {
    const float *kc;
    const float *vc;
    const float *kn;
    sycl::half *K;
    sycl::half *V;
    int p0;
    int km;
    int kd;
    float theta;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int gi = static_cast<int>(it.get_group(0));
        const int t = gi / HKV_V;
        const int hh = gi % HKV_V;
        const int dd = static_cast<int>(it.get_local_id(0));
        const size_t i = static_cast<size_t>(t) * static_cast<size_t>(kd) + static_cast<size_t>(hh * HD_V + dd);
        const float xv = kc[i];
        const float ss = ops::wg_sum<HD_V>(it, xv * xv, &slm[0]);
        const float xn = xv * (1.0f / sycl::sqrt(ss / static_cast<float>(HD_V) + eps)) * kn[dd];
        slm[HD_V / 16 + dd] = xn;
        sycl::group_barrier(it.get_group());
        const int j = dd & (HD_V / 2 - 1);
        const float fr =
            sycl::pow(theta, -2.0f * static_cast<float>(j) / static_cast<float>(HD_V)) * static_cast<float>(p0 + t);
        const float c = sycl::cos(fr);
        const float sn = sycl::sin(fr);
        const float a = slm[HD_V / 16 + j];
        const float b = slm[HD_V / 16 + j + HD_V / 2];
        const float ko = (dd < HD_V / 2) ? (a * c - b * sn) : (a * sn + b * c);
        const size_t o =
            static_cast<size_t>((p0 + t) & km) * static_cast<size_t>(kd) + static_cast<size_t>(hh * HD_V + dd);
        K[o] = static_cast<sycl::half>(ko);
        V[o] = static_cast<sycl::half>(vc[i]);
    }
};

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

void wait_checked(sycl::queue &q, bool *skip_free) {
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
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range");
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
            std::printf("R. %-36s args=%2u  private=%4zu B  spill=UNSUPPORTED  max_wg=%zu\n",
                        label, nargs, res.priv, res.max_wg);
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-36s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-36s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

void fill_q8p_matrix(std::vector<uint8_t> &buf, int rows, int cols, size_t rb, uint64_t seed) {
    buf.assign(static_cast<size_t>(rows) * rb, 0u);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.005f, 0.04f);
    const int nc = cols / 32;
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = buf.data() + static_cast<size_t>(r) * rb;
        for (int c = 0; c < cols; ++c) row[c] = static_cast<uint8_t>(static_cast<int8_t>(qd(rng)));
        for (int b = 0; b < nc; ++b) {
            const uint16_t dh = df2ib::detail::host_f32_to_f16_bits(sd(rng));
            std::memcpy(row + static_cast<size_t>(cols) + static_cast<size_t>(b) * 2u, &dh, 2u);
        }
    }
}

bool check_resource_gate(Device &d) {
    std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / max_wg >= required — ALL 11 kernels) ===\n");
    bool all_ok = true;
    auto gate = [&](const KernelRes &r, const char *name, size_t req_wg) {
        if (!r.ok || r.priv != 0u || r.spill != 0u || r.max_wg < req_wg) {
            std::fprintf(stderr, "FAIL RESOURCE GATE: %s (ok=%d priv=%zu spill=%zu max_wg=%zu req=%zu)\n",
                         name, r.ok ? 1 : 0, r.priv, r.spill, r.max_wg, req_wg);
            all_ok = false;
        }
    };
    auto gate_m = [&]<int M>() {
        const std::string ms = std::to_string(M);
        gate(query_kernel_res<df2ib::Q8PR2Il4KvBatch5K<M>>(d, ("df2ib::KvBatch5K<M=" + ms + ">").c_str()),
             ("df2ib::KvBatch5K<M=" + ms + ">").c_str(), 32u);
        gate(query_kernel_res<df2ib::Q8PR2Il4KvPairK<M>>(d, ("df2ib::KvPairK<M=" + ms + ">").c_str()),
             ("df2ib::KvPairK<M=" + ms + ">").c_str(), 32u);
    };
    gate_m.template operator()<4>();
    gate_m.template operator()<5>();
    gate_m.template operator()<6>();
    gate_m.template operator()<7>();
    gate_m.template operator()<8>();
    gate(query_kernel_res<df2ib::CtxKvBatch5K<HKV, HD>>(d, "df2ib::CtxKvBatch5K<8,128>"),
         "df2ib::CtxKvBatch5K<8,128>", 128u);
    (void)query_kernel_res<df2inj::Q8PR2Il4K<8>>(d, "inc::df2inj::Q8PR2Il4K<8>");
    (void)query_kernel_res<IncCtxKvK<HKV, HD>>(d, "inc::CtxKvK<8,128>");
    return all_ok;
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: bench_df2_inj_batch [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;
        const int nrounds = env_strict_int("BENCH_ROUNDS", 16, 1, 128);
        const int nbanks = env_strict_int("BENCH_BANKS", 2, 2, 4);
        const char *diag_tag = (nrounds < 16) ? " [diagnostic]" : "";

        Device d(card);
        bool skip_free = false;
        std::printf("bench_df2_inj_batch [%s]%s card=%d dev='%s' nbanks=%d rounds=%d\n",
                    fma_tag, diag_tag, card, d.dev.get_info<sycl::info::device::name>().c_str(), nbanks, nrounds);

        if (!check_resource_gate(d)) return 2;

        // Fail-closed live Sysman VRAM preflight
        const size_t w_bytes = static_cast<size_t>(KD) * RB_Q8P;
        const size_t ring_elems = static_cast<size_t>(RING) * static_cast<size_t>(KD);
        const size_t total_need = static_cast<size_t>(nbanks) * static_cast<size_t>(2 * NL) * w_bytes +
                                  static_cast<size_t>(4 * NL) * ring_elems * sizeof(uint16_t) +
                                  FLUSH_BYTES + 16u * 1024u * 1024u;
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "VRAM preflight: NOT LIVE (set ZES_ENABLE_SYSMAN=1)\n");
            throw std::runtime_error("VRAM preflight refused: NOT LIVE");
        }
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                    static_cast<double>(total_need) / (1024.0 * 1024.0),
                    static_cast<double>(avail) / (1024.0 * 1024.0),
                    static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
        if (avail < total_need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        int status = 0;
        // Explicit inner scope: all DevBufs & QueueDrainGuards destroy & drain BEFORE skip_free check!
        {
            std::vector<std::array<DevBuf<uint8_t>, NL>> d_wk(static_cast<size_t>(nbanks));
            std::vector<std::array<DevBuf<uint8_t>, NL>> d_wv(static_cast<size_t>(nbanks));
            std::array<DevBuf<float>, NL> d_kn;
            std::array<DevBuf<uint16_t>, NL> d_kr_inc, d_vr_inc, d_kr_cand, d_vr_cand;

            {
                std::vector<uint8_t> hw;
                for (int b = 0; b < nbanks; ++b) {
                    for (int l = 0; l < NL; ++l) {
                        const size_t lu = static_cast<size_t>(l);
                        fill_q8p_matrix(hw, KD, E_COLS, RB_Q8P, 0x57c50000ull + static_cast<uint64_t>(b * 16 + l * 2));
                        d_wk[static_cast<size_t>(b)][lu] = DevBuf<uint8_t>(d.q, w_bytes, &skip_free);
                        upload_chunked(d.q, d_wk[static_cast<size_t>(b)][lu].data(), hw.data(), w_bytes, &skip_free);
                        fill_q8p_matrix(hw, KD, E_COLS, RB_Q8P, 0x57c50001ull + static_cast<uint64_t>(b * 16 + l * 2));
                        d_wv[static_cast<size_t>(b)][lu] = DevBuf<uint8_t>(d.q, w_bytes, &skip_free);
                        upload_chunked(d.q, d_wv[static_cast<size_t>(b)][lu].data(), hw.data(), w_bytes, &skip_free);
                    }
                }
                std::mt19937_64 rng(0x57c2026ull);
                std::uniform_real_distribution<float> ud(0.5f, 1.5f);
                std::vector<float> hkn(HD);
                for (int l = 0; l < NL; ++l) {
                    const size_t lu = static_cast<size_t>(l);
                    for (float &v : hkn) v = ud(rng);
                    d_kn[lu] = DevBuf<float>(d.q, HD, &skip_free);
                    upload_chunked(d.q, d_kn[lu].data(), hkn.data(), HD, &skip_free);
                    d_kr_inc[lu] = DevBuf<uint16_t>(d.q, ring_elems, &skip_free);
                    d_vr_inc[lu] = DevBuf<uint16_t>(d.q, ring_elems, &skip_free);
                    d_kr_cand[lu] = DevBuf<uint16_t>(d.q, ring_elems, &skip_free);
                    d_vr_cand[lu] = DevBuf<uint16_t>(d.q, ring_elems, &skip_free);
                }
            }

            const size_t max_layer_y = static_cast<size_t>(8) * static_cast<size_t>(KD);
            DevBuf<float> d_x(d.q, static_cast<size_t>(8) * static_cast<size_t>(E_COLS), &skip_free);
            DevBuf<float> d_kc1(d.q, max_layer_y, &skip_free);
            DevBuf<float> d_vc1(d.q, max_layer_y, &skip_free);
            DevBuf<float> d_kc5(d.q, static_cast<size_t>(NL) * max_layer_y, &skip_free);
            DevBuf<float> d_vc5(d.q, static_cast<size_t>(NL) * max_layer_y, &skip_free);
            DevBuf<uint32_t> d_flush(d.q, FLUSH_BYTES / sizeof(uint32_t), &skip_free);
            DevBuf<uint32_t> d_fsink(d.q, 1u, &skip_free);

            {
                std::mt19937_64 rng(0x57c9999ull);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<float> hx(d_x.size());
                for (float &v : hx) v = nd(rng);
                upload_chunked(d.q, d_x.data(), hx.data(), hx.size(), &skip_free);
                std::vector<uint32_t> hf(d_flush.size(), 0x13572468u);
                upload_chunked(d.q, d_flush.data(), hf.data(), hf.size(), &skip_free);
            }

            constexpr float theta = 10000.0f;
            constexpr float eps = 1e-6f;
            std::vector<uint16_t> h_slot(static_cast<size_t>(KD));

            auto digest_rings = [&](const std::array<DevBuf<uint16_t>, NL> &kr,
                                    const std::array<DevBuf<uint16_t>, NL> &vr, int M, int p0) -> uint64_t {
                uint64_t h = 14695981039346656037ull;
                for (int l = 0; l < NL; ++l) {
                    const size_t lu = static_cast<size_t>(l);
                    for (int t = 0; t < M; ++t) {
                        const size_t off = static_cast<size_t>((p0 + t) & (RING - 1)) * static_cast<size_t>(KD);
                        download_sync(d.q, h_slot.data(), kr[lu].data() + off, KD, &skip_free);
                        h = fnv1a_u64(h_slot.data(), KD * sizeof(uint16_t), h);
                        download_sync(d.q, h_slot.data(), vr[lu].data() + off, KD, &skip_free);
                        h = fnv1a_u64(h_slot.data(), KD * sizeof(uint16_t), h);
                    }
                }
                return h;
            };

            auto run_inc_15 = [&](int bank, int M, int p0) -> double {
                QueueDrainGuard drain{d.q, &skip_free};
                run_l2_flush(d.q, d_flush, d_fsink, &skip_free);
                const size_t layer_stride = static_cast<size_t>(M) * static_cast<size_t>(KD);
                const size_t x_n = static_cast<size_t>(M) * static_cast<size_t>(E_COLS);
                const double t0 = ink::now_s();
                for (int l = 0; l < NL; ++l) {
                    const size_t lu = static_cast<size_t>(l);
                    df2inj::Spec sk{};
                    sk.W = d_wk[static_cast<size_t>(bank)][lu].data(); sk.rb = RB_Q8P; sk.w_bytes = w_bytes;
                    sk.rows = KD; sk.cols = E_COLS; sk.M = M;
                    sk.x = d_x.data(); sk.ldx = E_COLS; sk.x_cap = x_n;
                    sk.y = d_kc1.data(); sk.ldy = KD; sk.y_cap = layer_stride; sk.sgw = 2;
                    df2inj::launch(d.q, df2inj::Plan::make(sk, df2inj::Arm::R2_IL4_G128));

                    df2inj::Spec sv = sk;
                    sv.W = d_wv[static_cast<size_t>(bank)][lu].data(); sv.y = d_vc1.data();
                    df2inj::launch(d.q, df2inj::Plan::make(sv, df2inj::Arm::R2_IL4_G128));

                    d.q.submit([&](sycl::handler &hd) {
                        sycl::local_accessor<float, 1> slm(HD / 16 + HD, hd);
                        hd.parallel_for(
                            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * HKV * HD), sycl::range<1>(HD)),
                            IncCtxKvK<HKV, HD>{d_kc1.data(), d_vc1.data(), d_kn[lu].data(),
                                               reinterpret_cast<sycl::half *>(d_kr_inc[lu].data()),
                                               reinterpret_cast<sycl::half *>(d_vr_inc[lu].data()),
                                               p0, RING - 1, KD, theta, eps, slm});
                    });
                }
                wait_checked(d.q, &skip_free);
                return (ink::now_s() - t0) * 1e3;
            };

            auto run_batch5_2 = [&](int bank, int M, int p0) -> double {
                QueueDrainGuard drain{d.q, &skip_free};
                run_l2_flush(d.q, d_flush, d_fsink, &skip_free);
                const size_t layer_stride = static_cast<size_t>(M) * static_cast<size_t>(KD);
                const size_t x_n = static_cast<size_t>(M) * static_cast<size_t>(E_COLS);
                const double t0 = ink::now_s();

                df2ib::KvBatch5Spec ks{};
                for (int l = 0; l < NL; ++l) {
                    ks.wk[static_cast<size_t>(l)] = d_wk[static_cast<size_t>(bank)][static_cast<size_t>(l)].data();
                    ks.wv[static_cast<size_t>(l)] = d_wv[static_cast<size_t>(bank)][static_cast<size_t>(l)].data();
                }
                ks.rb = RB_Q8P; ks.w_bytes = w_bytes; ks.rows = KD; ks.cols = E_COLS; ks.M = M;
                ks.x = d_x.data(); ks.ldx = E_COLS; ks.x_cap = x_n;
                ks.kc5 = d_kc5.data(); ks.kc5_cap = static_cast<size_t>(NL) * layer_stride;
                ks.vc5 = d_vc5.data(); ks.vc5_cap = static_cast<size_t>(NL) * layer_stride;
                ks.ldy = KD; ks.layer_stride_y = layer_stride; ks.sgw = 2;
                df2ib::launch_kv_batch5(d.q, df2ib::KvBatch5Plan::make(ks));

                df2ib::CtxKvBatch5Spec cs{};
                cs.kc5 = d_kc5.data(); cs.kc5_cap = static_cast<size_t>(NL) * layer_stride;
                cs.vc5 = d_vc5.data(); cs.vc5_cap = static_cast<size_t>(NL) * layer_stride;
                cs.ldy = KD; cs.layer_stride_y = layer_stride;
                cs.kn_cap = HD; cs.ring_elems = ring_elems; cs.M = M; cs.p0 = p0; cs.ring_size = RING;
                cs.theta = theta; cs.eps = eps;
                for (int l = 0; l < NL; ++l) {
                    const size_t lu = static_cast<size_t>(l);
                    cs.kn[lu] = d_kn[lu].data();
                    cs.k_ring[lu] = d_kr_cand[lu].data();
                    cs.v_ring[lu] = d_vr_cand[lu].data();
                }
                df2ib::launch_ctx_kv_batch5(d.q, df2ib::CtxKvBatch5Plan::make(cs));

                wait_checked(d.q, &skip_free);
                return (ink::now_s() - t0) * 1e3;
            };

            auto run_pair_10 = [&](int bank, int M, int p0) -> double {
                QueueDrainGuard drain{d.q, &skip_free};
                run_l2_flush(d.q, d_flush, d_fsink, &skip_free);
                const size_t layer_stride = static_cast<size_t>(M) * static_cast<size_t>(KD);
                const size_t x_n = static_cast<size_t>(M) * static_cast<size_t>(E_COLS);
                const double t0 = ink::now_s();
                for (int l = 0; l < NL; ++l) {
                    const size_t lu = static_cast<size_t>(l);
                    df2ib::KvPairSpec ps{};
                    ps.wk = d_wk[static_cast<size_t>(bank)][lu].data();
                    ps.wv = d_wv[static_cast<size_t>(bank)][lu].data();
                    ps.rb = RB_Q8P; ps.w_bytes = w_bytes; ps.rows = KD; ps.cols = E_COLS; ps.M = M;
                    ps.x = d_x.data(); ps.ldx = E_COLS; ps.x_cap = x_n;
                    ps.yk = d_kc1.data(); ps.yk_cap = layer_stride;
                    ps.yv = d_vc1.data(); ps.yv_cap = layer_stride;
                    ps.ldy = KD; ps.sgw = 2;
                    df2ib::launch_kv_pair(d.q, df2ib::KvPairPlan::make(ps));

                    d.q.submit([&](sycl::handler &hd) {
                        sycl::local_accessor<float, 1> slm(HD / 16 + HD, hd);
                        hd.parallel_for(
                            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * HKV * HD), sycl::range<1>(HD)),
                            IncCtxKvK<HKV, HD>{d_kc1.data(), d_vc1.data(), d_kn[lu].data(),
                                               reinterpret_cast<sycl::half *>(d_kr_cand[lu].data()),
                                               reinterpret_cast<sycl::half *>(d_vr_cand[lu].data()),
                                               p0, RING - 1, KD, theta, eps, slm});
                    });
                }
                wait_checked(d.q, &skip_free);
                return (ink::now_s() - t0) * 1e3;
            };

            std::printf("\n=== Stage 1: %d-Round 4-Half Cold-L2 Paired-ABBA%s (36 MiB L2 flush/half, RING=%d) ===\n",
                        nrounds, diag_tag, RING);
            std::printf("  %-28s  %9s  %9s  %9s  %8s  %9s  %8s  %s\n",
                        "Variant", "Inc15(ms)", "Cand(ms)", "Delta", "Saved%", "Speedup_x", "ABBA", "Checksum");

            for (int M : {4, 6, 8}) {
                for (int arm = 0; arm < 2 && status == 0; ++arm) {
                    const std::string label = "M=" + std::to_string(M) +
                                              (arm == 0 ? " Batch5 (15->2)" : " KvPair (15->10)");
                    auto run_cand = [&](int bank, int p0) -> double {
                        return (arm == 0) ? run_batch5_2(bank, M, p0) : run_pair_10(bank, M, p0);
                    };

                    (void)run_inc_15(0, M, 0);
                    (void)run_cand(0, 0);

                    std::vector<double> inc_ms, cand_ms;
                    inc_ms.reserve(static_cast<size_t>(nrounds));
                    cand_ms.reserve(static_cast<size_t>(nrounds));
                    int wins = 0;
                    bool csum_ok = true;

                    for (int r = 0; r < nrounds; ++r) {
                        const int b0 = (r * 2) % nbanks;
                        const int b1 = (r * 2 + 1) % nbanks;
                        const int p0 = (r * 13) % (RING - 8);
                        const int p1 = RING - 3;

                        const double ta1 = run_inc_15(b0, M, p0);
                        const uint64_t ha1 = digest_rings(d_kr_inc, d_vr_inc, M, p0);
                        const double tb1 = run_cand(b0, p0);
                        const uint64_t hb1 = digest_rings(d_kr_cand, d_vr_cand, M, p0);
                        const double tb2 = run_cand(b1, p1);
                        const uint64_t hb2 = digest_rings(d_kr_cand, d_vr_cand, M, p1);
                        const double ta2 = run_inc_15(b1, M, p1);
                        const uint64_t ha2 = digest_rings(d_kr_inc, d_vr_inc, M, p1);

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
                    const double saved_pct = (med_i > 0.0) ? ((med_i - med_c) / med_i * 100.0) : 0.0;
                    const double speedup_x = (med_c > 0.0) ? (med_i / med_c) : 0.0;
                    std::printf("  %-28s  %9.4f  %9.4f  %+9.4f  %+7.2f%%  %8.3fx  %2d/%-2d    %s\n",
                                label.c_str(), med_i, med_c, delta, saved_pct, speedup_x, wins, nrounds,
                                csum_ok ? "EXACT" : "MISMATCH");
                    if (!csum_ok) status = 1;
                }
            }

            // Isolated M=8 decomposition: 5x CtxKvK vs 1x CtxKvBatch5K (from pre-filled d_kc5/d_vc5)
            if (status == 0) {
                const int M = 8;
                const size_t layer_stride = static_cast<size_t>(M) * static_cast<size_t>(KD);
                (void)run_batch5_2(0, M, 0);
                auto run_ctx_inc = [&](int p0) -> double {
                    QueueDrainGuard drain{d.q, &skip_free};
                    run_l2_flush(d.q, d_flush, d_fsink, &skip_free);
                    const double t0 = ink::now_s();
                    for (int l = 0; l < NL; ++l) {
                        const size_t lu = static_cast<size_t>(l);
                        d.q.submit([&](sycl::handler &hd) {
                            sycl::local_accessor<float, 1> slm(HD / 16 + HD, hd);
                            hd.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * HKV * HD), sycl::range<1>(HD)),
                                IncCtxKvK<HKV, HD>{d_kc5.data() + lu * layer_stride, d_vc5.data() + lu * layer_stride,
                                                   d_kn[lu].data(),
                                                   reinterpret_cast<sycl::half *>(d_kr_inc[lu].data()),
                                                   reinterpret_cast<sycl::half *>(d_vr_inc[lu].data()),
                                                   p0, RING - 1, KD, theta, eps, slm});
                        });
                    }
                    wait_checked(d.q, &skip_free);
                    return (ink::now_s() - t0) * 1e3;
                };
                auto run_ctx_b5 = [&](int p0) -> double {
                    QueueDrainGuard drain{d.q, &skip_free};
                    run_l2_flush(d.q, d_flush, d_fsink, &skip_free);
                    const double t0 = ink::now_s();
                    df2ib::CtxKvBatch5Spec cs{};
                    cs.kc5 = d_kc5.data(); cs.kc5_cap = static_cast<size_t>(NL) * layer_stride;
                    cs.vc5 = d_vc5.data(); cs.vc5_cap = static_cast<size_t>(NL) * layer_stride;
                    cs.ldy = KD; cs.layer_stride_y = layer_stride;
                    cs.kn_cap = HD; cs.ring_elems = ring_elems; cs.M = M; cs.p0 = p0; cs.ring_size = RING;
                    cs.theta = theta; cs.eps = eps;
                    for (int l = 0; l < NL; ++l) {
                        const size_t lu = static_cast<size_t>(l);
                        cs.kn[lu] = d_kn[lu].data();
                        cs.k_ring[lu] = d_kr_cand[lu].data();
                        cs.v_ring[lu] = d_vr_cand[lu].data();
                    }
                    df2ib::launch_ctx_kv_batch5(d.q, df2ib::CtxKvBatch5Plan::make(cs));
                    wait_checked(d.q, &skip_free);
                    return (ink::now_s() - t0) * 1e3;
                };
                std::vector<double> ims, cms;
                int wins = 0;
                bool csum_ok = true;
                for (int r = 0; r < nrounds; ++r) {
                    const int p0 = (r * 13) % (RING - 8);
                    const int p1 = RING - 3;
                    const double ta1 = run_ctx_inc(p0);
                    const uint64_t ha1 = digest_rings(d_kr_inc, d_vr_inc, M, p0);
                    const double tb1 = run_ctx_b5(p0);
                    const uint64_t hb1 = digest_rings(d_kr_cand, d_vr_cand, M, p0);
                    const double tb2 = run_ctx_b5(p1);
                    const uint64_t hb2 = digest_rings(d_kr_cand, d_vr_cand, M, p1);
                    const double ta2 = run_ctx_inc(p1);
                    const uint64_t ha2 = digest_rings(d_kr_inc, d_vr_inc, M, p1);
                    if (ha1 != hb1 || ha2 != hb2) csum_ok = false;
                    const double ti = 0.5 * (ta1 + ta2);
                    const double tc = 0.5 * (tb1 + tb2);
                    ims.push_back(ti);
                    cms.push_back(tc);
                    if (tc < ti) ++wins;
                }
                const double mi = median_val(ims), mc = median_val(cms);
                const double saved_pct = (mi > 0.0) ? ((mi - mc) / mi * 100.0) : 0.0;
                const double speedup_x = (mc > 0.0) ? (mi / mc) : 0.0;
                std::printf("  %-28s  %9.4f  %9.4f  %+9.4f  %+7.2f%%  %8.3fx  %2d/%-2d    %s\n",
                            "M=8 CtxKv only (5->1)", mi, mc, mc - mi, saved_pct, speedup_x, wins, nrounds,
                            csum_ok ? "EXACT" : "MISMATCH");
                if (!csum_ok) status = 1;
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
