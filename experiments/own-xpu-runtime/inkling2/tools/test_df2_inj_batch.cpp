// test_df2_inj_batch.cpp: Tier-1 Card-0 GPU & CPU 0-ULP bit-exactness + fail-hard resource gate
// for Mega-Win #57C (src/df2_inj_batch.hpp — Batched 5-Layer DFlash2 K/V GEMV + Batched CtxKvK).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/test_df2_inj_batch.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/test_df2_inj_batch.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 test_df2_inj_batch [card=0]
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), direct sycl::aligned_alloc_device/free destroyed in inner scope BEFORE exit
// status check, shared skip_free wait_checked, distinct finite poisons on physical prefix/suffix guards.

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

#include "../src/device.hpp"
#include "../src/df2_inj_batch.hpp"

using namespace ink;

namespace {

constexpr int NL = df2ib::NL;           // 5
constexpr int E_COLS = 2304;            // inp_g width
constexpr int HKV = df2ib::HKV_DEF;     // 8
constexpr int HD = df2ib::HD_DEF;       // 128
constexpr int KD = df2ib::KD_DEF;       // 1024
constexpr int RING = 256;               // power-of-2 ring for fast exhaustive full-ring checks (km = 255)
constexpr size_t RB_Q8P = (E_COLS / 32) * 34u; // 2448 B (multiple of 16!)
static_assert(RB_Q8P % 16u == 0u, "RB_Q8P must be 16B aligned");
constexpr size_t GUARD = 64u;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t POISON_F32_A = 0x41234567u;
constexpr uint32_t POISON_F32_B = 0x41765432u;
constexpr uint32_t POISON_F32_C = 0x413579BDu;
constexpr uint16_t POISON_U16_A = 0x4567u;
constexpr uint16_t POISON_U16_B = 0x4B21u;
constexpr uint16_t POISON_U16_C = 0x4D13u;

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

uint32_t f16_ulp_dist(uint16_t a, uint16_t b) noexcept {
    auto to_ord = [](uint16_t h) noexcept -> int32_t {
        const int32_t mag = static_cast<int32_t>(h & 0x7FFFu);
        return (h & 0x8000u) ? -mag : mag;
    };
    const int32_t d = to_ord(a) - to_ord(b);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

bool check_resource_gate(Device &d) {
    std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / max_wg >= required) ===\n");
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

void test_plan_validation(int &pass, int &fail) {
    auto expect_throw = [&](auto &&fn, const char *what) {
        try {
            fn();
            ++fail;
            std::fprintf(stderr, "PLAN FAIL (no throw): %s\n", what);
        } catch (const std::invalid_argument &) {
            ++pass;
        }
    };

    alignas(64) std::array<uint8_t, 64 * 128> w{};
    alignas(64) std::array<float, 8 * 64 + 16> x{};
    alignas(64) std::array<float, 5 * 8 * 16 + 16> kc{}, vc{};

    // 1. KvBatch5Plan positive & negative coverage
    df2ib::KvBatch5Spec ks{};
    for (int l = 0; l < NL; ++l) {
        ks.wk[static_cast<size_t>(l)] = w.data();
        ks.wv[static_cast<size_t>(l)] = w.data();
    }
    ks.rb = 80; ks.w_bytes = 16 * 80; ks.rows = 16; ks.cols = 64; ks.M = 4;
    ks.x = x.data(); ks.ldx = 64; ks.x_cap = 4 * 64;
    ks.kc5 = kc.data(); ks.kc5_cap = 5 * 4 * 16;
    ks.vc5 = vc.data(); ks.vc5_cap = 5 * 4 * 16;
    ks.ldy = 16; ks.layer_stride_y = 4 * 16;
    (void)df2ib::KvBatch5Plan::make(ks);
    ++pass;

    { auto b = ks; b.M = 3; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects M=3"); }
    { auto b = ks; b.M = 9; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects M=9"); }
    { auto b = ks; b.vc5 = b.kc5; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects kc5==vc5"); }
    { auto b = ks; b.kc5 = x.data(); expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects kc5 overlaps x"); }
    { auto b = ks; b.kc5 = reinterpret_cast<float *>(w.data());
      expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects kc5 overlaps w"); }
    { auto b = ks; b.wk[3] = nullptr; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects null wk[3]"); }
    { auto b = ks; b.wk[0] = w.data() + 4; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects misaligned wk"); }
    { auto b = ks; b.x = x.data() + 1; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects misaligned x"); }
    { auto b = ks; b.rb = 64; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects rb < min_rb"); }
    { auto b = ks; b.rb = 72; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects rb % 16 != 0"); }
    { auto b = ks; b.sgw = 3; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects bad sgw"); }
    { auto b = ks; b.layer_stride_y = 4 * 16 - 1;
      expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects short layer_stride_y"); }
    { auto b = ks; b.kc5_cap -= 1; expect_throw([&] { (void)df2ib::KvBatch5Plan::make(b); }, "KvBatch5 rejects short kc5_cap"); }

    // 2. KvPairPlan positive & negative coverage
    df2ib::KvPairSpec ps{};
    ps.wk = w.data(); ps.wv = w.data(); ps.rb = 80; ps.w_bytes = 16 * 80;
    ps.rows = 16; ps.cols = 64; ps.M = 4;
    ps.x = x.data(); ps.ldx = 64; ps.x_cap = 4 * 64;
    ps.yk = kc.data(); ps.yk_cap = 4 * 16;
    ps.yv = vc.data(); ps.yv_cap = 4 * 16;
    ps.ldy = 16; ps.sgw = 2;
    (void)df2ib::KvPairPlan::make(ps);
    ++pass;

    { auto b = ps; b.M = 3; expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects M=3"); }
    { auto b = ps; b.M = 9; expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects M=9"); }
    { auto b = ps; b.yv = b.yk; expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects yk==yv"); }
    { auto b = ps; b.yk = x.data(); expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects yk overlaps x"); }
    { auto b = ps; b.yv = reinterpret_cast<float *>(w.data());
      expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects yv overlaps w"); }
    { auto b = ps; b.wk = w.data() + 8; expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects misaligned wk"); }
    { auto b = ps; b.rb = 72; expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects bad rb"); }
    { auto b = ps; b.sgw = 5; expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects bad sgw"); }
    { auto b = ps; b.yk_cap -= 1; expect_throw([&] { (void)df2ib::KvPairPlan::make(b); }, "KvPair rejects short yk_cap"); }

    // 3. CtxKvBatch5Plan positive & negative coverage
    alignas(64) std::array<float, 128 + 4> kn{};
    std::array<std::vector<uint16_t>, 2 * NL> rings;
    for (auto &r : rings) r.assign(16 * KD + 4, 0u);
    std::vector<float> kcf(5 * 4 * KD), vcf(5 * 4 * KD);
    df2ib::CtxKvBatch5Spec cs{};
    cs.kc5 = kcf.data(); cs.kc5_cap = kcf.size();
    cs.vc5 = vcf.data(); cs.vc5_cap = vcf.size();
    cs.ldy = KD; cs.layer_stride_y = 4 * KD;
    cs.kn_cap = HD; cs.ring_elems = 16 * KD; cs.M = 4; cs.p0 = 14; cs.ring_size = 16;
    for (int l = 0; l < NL; ++l) {
        cs.kn[static_cast<size_t>(l)] = kn.data();
        cs.k_ring[static_cast<size_t>(l)] = rings[static_cast<size_t>(2 * l)].data();
        cs.v_ring[static_cast<size_t>(l)] = rings[static_cast<size_t>(2 * l + 1)].data();
    }
    (void)df2ib::CtxKvBatch5Plan::make(cs);
    ++pass;

    { auto b = cs; b.M = 0; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects M=0"); }
    { auto b = cs; b.M = 9; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects M=9"); }
    { auto b = cs; b.hkv = 4; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects hkv!=8"); }
    { auto b = cs; b.hd = 64; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects hd!=128"); }
    { auto b = cs; b.ldy = KD - 1; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects ldy<kd"); }
    { auto b = cs; b.layer_stride_y = 4 * KD - 1;
      expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects short layer_stride_y"); }
    { auto b = cs; b.ring_elems = 16 * KD - 1;
      expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects short ring_elems"); }
    { auto b = cs; b.ring_size = 12; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects non-pow2 ring"); }
    { auto b = cs; b.p0 = INT_MAX - 1; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects p0 overflow"); }
    { auto b = cs; b.k_ring[1] = b.k_ring[0]; expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects ring overlap"); }
    { auto b = cs; b.k_ring[0] = reinterpret_cast<uint16_t *>(kcf.data());
      expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects ring overlaps kc5"); }
    { auto b = cs; b.k_ring[0] = reinterpret_cast<uint16_t *>(kn.data());
      expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects ring overlaps kn"); }
    { auto b = cs; b.kn[0] = reinterpret_cast<const float *>(reinterpret_cast<uintptr_t>(kn.data()) + 2u);
      expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects misaligned kn"); }
    { auto b = cs; b.k_ring[0] = reinterpret_cast<uint16_t *>(reinterpret_cast<uintptr_t>(rings[0].data()) + 1u);
      expect_throw([&] { (void)df2ib::CtxKvBatch5Plan::make(b); }, "CtxKvBatch5 rejects misaligned k_ring"); }
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: test_df2_inj_batch [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;

        int pass = 0, fail = 0;
        test_plan_validation(pass, fail);

        Device d(card);
        bool skip_free = false;
        std::printf("test_df2_inj_batch [%s] card=%d dev='%s'\n",
                    fma_tag, card, d.dev.get_info<sycl::info::device::name>().c_str());

        if (!check_resource_gate(d)) return 2;

        // Fail-closed live Sysman VRAM preflight
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "VRAM preflight: NOT LIVE (set ZES_ENABLE_SYSMAN=1)\n");
            throw std::runtime_error("VRAM preflight refused: NOT LIVE");
        }
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        const size_t need = 64u * 1024u * 1024u;
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                    static_cast<double>(need) / (1024.0 * 1024.0),
                    static_cast<double>(avail) / (1024.0 * 1024.0),
                    static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
        if (avail < need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        uint32_t max_k_cpu_ulp = 0u;
        float max_k_cpu_abs = 0.0f;

        // Explicit inner scope: all DevBufs & QueueDrainGuards destroy & drain BEFORE skip_free check!
        {
            const size_t w_bytes = static_cast<size_t>(KD) * RB_Q8P;
            const size_t ring_elems = static_cast<size_t>(RING) * static_cast<size_t>(KD);
            const size_t max_layer_y = static_cast<size_t>(8) * static_cast<size_t>(KD);

            std::array<std::vector<uint8_t>, NL> h_wk, h_wv;
            std::array<DevBuf<uint8_t>, NL> d_wk, d_wv;
            std::array<std::vector<float>, NL> h_kn;
            std::array<DevBuf<float>, NL> d_kn;

            std::mt19937_64 rng(0x57c00001ull);
            std::uniform_real_distribution<float> ud(0.5f, 1.5f);
            for (int l = 0; l < NL; ++l) {
                const size_t lu = static_cast<size_t>(l);
                fill_q8p_matrix(h_wk[lu], KD, E_COLS, RB_Q8P, 0x57c10000ull + static_cast<uint64_t>(l) * 2u);
                fill_q8p_matrix(h_wv[lu], KD, E_COLS, RB_Q8P, 0x57c10001ull + static_cast<uint64_t>(l) * 2u);
                d_wk[lu] = DevBuf<uint8_t>(d.q, w_bytes, &skip_free);
                d_wv[lu] = DevBuf<uint8_t>(d.q, w_bytes, &skip_free);
                upload_chunked(d.q, d_wk[lu].data(), h_wk[lu].data(), w_bytes, &skip_free);
                upload_chunked(d.q, d_wv[lu].data(), h_wv[lu].data(), w_bytes, &skip_free);

                h_kn[lu].resize(HD);
                for (float &v : h_kn[lu]) v = ud(rng);
                d_kn[lu] = DevBuf<float>(d.q, HD, &skip_free);
                upload_chunked(d.q, d_kn[lu].data(), h_kn[lu].data(), HD, &skip_free);
            }

            // 5-layer guarded FP32 staging for ALL THREE paths (Incumbent, Batch5, KvPair) for strict GPU-vs-GPU 0-ULP!
            DevBuf<float> d_x(d.q, static_cast<size_t>(8) * static_cast<size_t>(E_COLS), &skip_free);
            DevBuf<float> d_kc_inc5(d.q, GUARD + static_cast<size_t>(NL) * max_layer_y + GUARD, &skip_free);
            DevBuf<float> d_vc_inc5(d.q, GUARD + static_cast<size_t>(NL) * max_layer_y + GUARD, &skip_free);
            DevBuf<float> d_kc5(d.q, GUARD + static_cast<size_t>(NL) * max_layer_y + GUARD, &skip_free);
            DevBuf<float> d_vc5(d.q, GUARD + static_cast<size_t>(NL) * max_layer_y + GUARD, &skip_free);
            DevBuf<float> d_kc_pr5(d.q, GUARD + static_cast<size_t>(NL) * max_layer_y + GUARD, &skip_free);
            DevBuf<float> d_vc_pr5(d.q, GUARD + static_cast<size_t>(NL) * max_layer_y + GUARD, &skip_free);

            std::array<DevBuf<uint16_t>, NL> d_kr_inc, d_vr_inc, d_kr_b5, d_vr_b5, d_kr_pr, d_vr_pr;
            for (int l = 0; l < NL; ++l) {
                const size_t lu = static_cast<size_t>(l);
                d_kr_inc[lu] = DevBuf<uint16_t>(d.q, GUARD + ring_elems + GUARD, &skip_free);
                d_vr_inc[lu] = DevBuf<uint16_t>(d.q, GUARD + ring_elems + GUARD, &skip_free);
                d_kr_b5[lu] = DevBuf<uint16_t>(d.q, GUARD + ring_elems + GUARD, &skip_free);
                d_vr_b5[lu] = DevBuf<uint16_t>(d.q, GUARD + ring_elems + GUARD, &skip_free);
                d_kr_pr[lu] = DevBuf<uint16_t>(d.q, GUARD + ring_elems + GUARD, &skip_free);
                d_vr_pr[lu] = DevBuf<uint16_t>(d.q, GUARD + ring_elems + GUARD, &skip_free);
            }

            std::vector<float> h_x(static_cast<size_t>(8) * static_cast<size_t>(E_COLS));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<uint16_t> h_ra(GUARD + ring_elems + GUARD), h_rb(GUARD + ring_elems + GUARD),
                h_rc(GUARD + ring_elems + GUARD);

            const float theta = 10000.0f;
            const float eps = 1e-6f;

            // ---- Stage 1A: Full 15-launch vs 2-launch Batch5 vs 10-launch KvPair (M=4..8, wrap/non-wrap) ----
            std::printf("\n=== Stage 1A: Full Pipeline 0-ULP (Inc15 == Batch5 == KvPair across all 5 layers, M=4..8) ===\n");
            for (int M = 4; M <= 8; ++M) {
                for (int wrap = 0; wrap <= 1; ++wrap) {
                    const int p0 = wrap ? (RING - 3) : 17;
                    const size_t layer_stride = static_cast<size_t>(M) * static_cast<size_t>(KD);
                    const size_t x_n = static_cast<size_t>(M) * static_cast<size_t>(E_COLS);

                    for (size_t i = 0; i < x_n; ++i) h_x[i] = nd(rng);
                    if (M == 8 && wrap == 1) {
                        for (int c = 0; c < E_COLS; ++c) h_x[static_cast<size_t>(c)] = (c & 1) ? -0.0f : 1.0e-40f;
                    }
                    upload_chunked(d.q, d_x.data(), h_x.data(), x_n, &skip_free);

                    // Distinct finite poisons on every staging & ring buffer
                    {
                        std::vector<float> pfa(d_kc5.size(), std::bit_cast<float>(POISON_F32_A));
                        std::vector<float> pfb(d_kc5.size(), std::bit_cast<float>(POISON_F32_B));
                        std::vector<float> pfc(d_kc5.size(), std::bit_cast<float>(POISON_F32_C));
                        upload_chunked(d.q, d_kc_inc5.data(), pfa.data(), pfa.size(), &skip_free);
                        upload_chunked(d.q, d_vc_inc5.data(), pfa.data(), pfa.size(), &skip_free);
                        upload_chunked(d.q, d_kc5.data(), pfb.data(), pfb.size(), &skip_free);
                        upload_chunked(d.q, d_vc5.data(), pfb.data(), pfb.size(), &skip_free);
                        upload_chunked(d.q, d_kc_pr5.data(), pfc.data(), pfc.size(), &skip_free);
                        upload_chunked(d.q, d_vc_pr5.data(), pfc.data(), pfc.size(), &skip_free);

                        std::vector<uint16_t> pa(GUARD + ring_elems + GUARD, POISON_U16_A);
                        std::vector<uint16_t> pb(GUARD + ring_elems + GUARD, POISON_U16_B);
                        std::vector<uint16_t> pc(GUARD + ring_elems + GUARD, POISON_U16_C);
                        for (int l = 0; l < NL; ++l) {
                            const size_t lu = static_cast<size_t>(l);
                            upload_chunked(d.q, d_kr_inc[lu].data(), pa.data(), pa.size(), &skip_free);
                            upload_chunked(d.q, d_vr_inc[lu].data(), pa.data(), pa.size(), &skip_free);
                            upload_chunked(d.q, d_kr_b5[lu].data(), pb.data(), pb.size(), &skip_free);
                            upload_chunked(d.q, d_vr_b5[lu].data(), pb.data(), pb.size(), &skip_free);
                            upload_chunked(d.q, d_kr_pr[lu].data(), pc.data(), pc.size(), &skip_free);
                            upload_chunked(d.q, d_vr_pr[lu].data(), pc.data(), pc.size(), &skip_free);
                        }
                    }

                    // 1. 15-launch Incumbent (writing each layer's kc/vc into its own slice of d_kc_inc5 / d_vc_inc5)
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        for (int l = 0; l < NL; ++l) {
                            const size_t lu = static_cast<size_t>(l);
                            float *kc_l = d_kc_inc5.data() + GUARD + lu * layer_stride;
                            float *vc_l = d_vc_inc5.data() + GUARD + lu * layer_stride;
                            df2inj::Spec sk{};
                            sk.W = d_wk[lu].data(); sk.rb = RB_Q8P; sk.w_bytes = w_bytes;
                            sk.rows = KD; sk.cols = E_COLS; sk.M = M;
                            sk.x = d_x.data(); sk.ldx = E_COLS; sk.x_cap = x_n;
                            sk.y = kc_l; sk.ldy = KD; sk.y_cap = layer_stride; sk.sgw = 2;
                            df2inj::launch(d.q, df2inj::Plan::make(sk, df2inj::Arm::R2_IL4_G128));

                            df2inj::Spec sv = sk;
                            sv.W = d_wv[lu].data(); sv.y = vc_l;
                            df2inj::launch(d.q, df2inj::Plan::make(sv, df2inj::Arm::R2_IL4_G128));

                            d.q.submit([&](sycl::handler &hd) {
                                sycl::local_accessor<float, 1> slm(HD / 16 + HD, hd);
                                hd.parallel_for(
                                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * HKV * HD), sycl::range<1>(HD)),
                                    IncCtxKvK<HKV, HD>{kc_l, vc_l, d_kn[lu].data(),
                                                       reinterpret_cast<sycl::half *>(d_kr_inc[lu].data() + GUARD),
                                                       reinterpret_cast<sycl::half *>(d_vr_inc[lu].data() + GUARD),
                                                       p0, RING - 1, KD, theta, eps, slm});
                            });
                        }
                        wait_checked(d.q, &skip_free);
                    }

                    // 2. 2-launch Full 5-Layer Batch
                    {
                        df2ib::KvBatch5Spec ks{};
                        for (int l = 0; l < NL; ++l) {
                            ks.wk[static_cast<size_t>(l)] = d_wk[static_cast<size_t>(l)].data();
                            ks.wv[static_cast<size_t>(l)] = d_wv[static_cast<size_t>(l)].data();
                        }
                        ks.rb = RB_Q8P; ks.w_bytes = w_bytes; ks.rows = KD; ks.cols = E_COLS; ks.M = M;
                        ks.x = d_x.data(); ks.ldx = E_COLS; ks.x_cap = x_n;
                        ks.kc5 = d_kc5.data() + GUARD; ks.kc5_cap = static_cast<size_t>(NL) * layer_stride;
                        ks.vc5 = d_vc5.data() + GUARD; ks.vc5_cap = static_cast<size_t>(NL) * layer_stride;
                        ks.ldy = KD; ks.layer_stride_y = layer_stride; ks.sgw = 2;

                        df2ib::CtxKvBatch5Spec cs{};
                        cs.kc5 = d_kc5.data() + GUARD; cs.kc5_cap = static_cast<size_t>(NL) * layer_stride;
                        cs.vc5 = d_vc5.data() + GUARD; cs.vc5_cap = static_cast<size_t>(NL) * layer_stride;
                        cs.ldy = KD; cs.layer_stride_y = layer_stride;
                        cs.kn_cap = HD; cs.ring_elems = ring_elems; cs.M = M; cs.p0 = p0; cs.ring_size = RING;
                        cs.theta = theta; cs.eps = eps;
                        for (int l = 0; l < NL; ++l) {
                            const size_t lu = static_cast<size_t>(l);
                            cs.kn[lu] = d_kn[lu].data();
                            cs.k_ring[lu] = d_kr_b5[lu].data() + GUARD;
                            cs.v_ring[lu] = d_vr_b5[lu].data() + GUARD;
                        }

                        QueueDrainGuard drain{d.q, &skip_free};
                        df2ib::launch_kv_batch5(d.q, df2ib::KvBatch5Plan::make(ks));
                        df2ib::launch_ctx_kv_batch5(d.q, df2ib::CtxKvBatch5Plan::make(cs));
                        wait_checked(d.q, &skip_free);
                    }

                    // 3. 10-launch Paired-Per-Layer (writing each layer's kc/vc into its own slice of d_kc_pr5 / d_vc_pr5)
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        for (int l = 0; l < NL; ++l) {
                            const size_t lu = static_cast<size_t>(l);
                            float *kc_l = d_kc_pr5.data() + GUARD + lu * layer_stride;
                            float *vc_l = d_vc_pr5.data() + GUARD + lu * layer_stride;
                            df2ib::KvPairSpec ps{};
                            ps.wk = d_wk[lu].data(); ps.wv = d_wv[lu].data();
                            ps.rb = RB_Q8P; ps.w_bytes = w_bytes; ps.rows = KD; ps.cols = E_COLS; ps.M = M;
                            ps.x = d_x.data(); ps.ldx = E_COLS; ps.x_cap = x_n;
                            ps.yk = kc_l; ps.yk_cap = layer_stride;
                            ps.yv = vc_l; ps.yv_cap = layer_stride;
                            ps.ldy = KD; ps.sgw = 2;
                            df2ib::launch_kv_pair(d.q, df2ib::KvPairPlan::make(ps));

                            d.q.submit([&](sycl::handler &hd) {
                                sycl::local_accessor<float, 1> slm(HD / 16 + HD, hd);
                                hd.parallel_for(
                                    sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * HKV * HD), sycl::range<1>(HD)),
                                    IncCtxKvK<HKV, HD>{kc_l, vc_l, d_kn[lu].data(),
                                                       reinterpret_cast<sycl::half *>(d_kr_pr[lu].data() + GUARD),
                                                       reinterpret_cast<sycl::half *>(d_vr_pr[lu].data() + GUARD),
                                                       p0, RING - 1, KD, theta, eps, slm});
                            });
                        }
                        wait_checked(d.q, &skip_free);
                    }

                    // 4. CPU Reference (strict 0-ULP on kc5/vc5 & V rings; report-only transcendental diagnostic on K rings)
                    std::vector<float> h_kc5_cpu(static_cast<size_t>(NL) * layer_stride, 0.0f);
                    std::vector<float> h_vc5_cpu(static_cast<size_t>(NL) * layer_stride, 0.0f);
                    std::array<std::vector<uint16_t>, NL> h_kr_cpu, h_vr_cpu;
                    {
                        df2ib::KvBatch5Spec ks_cpu{};
                        for (int l = 0; l < NL; ++l) {
                            ks_cpu.wk[static_cast<size_t>(l)] = h_wk[static_cast<size_t>(l)].data();
                            ks_cpu.wv[static_cast<size_t>(l)] = h_wv[static_cast<size_t>(l)].data();
                        }
                        ks_cpu.rb = RB_Q8P; ks_cpu.w_bytes = w_bytes; ks_cpu.rows = KD; ks_cpu.cols = E_COLS; ks_cpu.M = M;
                        ks_cpu.x = h_x.data(); ks_cpu.ldx = E_COLS; ks_cpu.x_cap = x_n;
                        ks_cpu.kc5 = h_kc5_cpu.data(); ks_cpu.kc5_cap = h_kc5_cpu.size();
                        ks_cpu.vc5 = h_vc5_cpu.data(); ks_cpu.vc5_cap = h_vc5_cpu.size();
                        ks_cpu.ldy = KD; ks_cpu.layer_stride_y = layer_stride; ks_cpu.sgw = 2;
                        df2ib::host_ref::eval_kv_batch5(df2ib::KvBatch5Plan::make(ks_cpu));

                        df2ib::CtxKvBatch5Spec cs_cpu{};
                        cs_cpu.kc5 = h_kc5_cpu.data(); cs_cpu.kc5_cap = h_kc5_cpu.size();
                        cs_cpu.vc5 = h_vc5_cpu.data(); cs_cpu.vc5_cap = h_vc5_cpu.size();
                        cs_cpu.ldy = KD; cs_cpu.layer_stride_y = layer_stride;
                        cs_cpu.kn_cap = HD; cs_cpu.ring_elems = ring_elems; cs_cpu.M = M; cs_cpu.p0 = p0; cs_cpu.ring_size = RING;
                        cs_cpu.theta = theta; cs_cpu.eps = eps;
                        for (int l = 0; l < NL; ++l) {
                            const size_t lu = static_cast<size_t>(l);
                            h_kr_cpu[lu].assign(ring_elems, POISON_U16_B);
                            h_vr_cpu[lu].assign(ring_elems, POISON_U16_B);
                            cs_cpu.kn[lu] = h_kn[lu].data();
                            cs_cpu.k_ring[lu] = h_kr_cpu[lu].data();
                            cs_cpu.v_ring[lu] = h_vr_cpu[lu].data();
                        }
                        df2ib::host_ref::eval_ctx_kv_batch5(df2ib::CtxKvBatch5Plan::make(cs_cpu));
                    }

                    // 5. Verify ALL 5 layers' FP32 kc/vc: GPU Incumbent == GPU Batch5 == GPU KvPair == CPU (strict 0-ULP!)
                    bool ok = true;
                    const char *why = "";
                    {
                        std::vector<float> gk_i(d_kc5.size()), gv_i(d_vc5.size());
                        std::vector<float> gk_b(d_kc5.size()), gv_b(d_vc5.size());
                        std::vector<float> gk_p(d_kc5.size()), gv_p(d_vc5.size());
                        download_sync(d.q, gk_i.data(), d_kc_inc5.data(), gk_i.size(), &skip_free);
                        download_sync(d.q, gv_i.data(), d_vc_inc5.data(), gv_i.size(), &skip_free);
                        download_sync(d.q, gk_b.data(), d_kc5.data(), gk_b.size(), &skip_free);
                        download_sync(d.q, gv_b.data(), d_vc5.data(), gv_b.size(), &skip_free);
                        download_sync(d.q, gk_p.data(), d_kc_pr5.data(), gk_p.size(), &skip_free);
                        download_sync(d.q, gv_p.data(), d_vc_pr5.data(), gv_p.size(), &skip_free);
                        const size_t act_y = static_cast<size_t>(NL) * layer_stride;
                        for (size_t i = 0; i < GUARD && ok; ++i) {
                            if (std::bit_cast<uint32_t>(gk_i[i]) != POISON_F32_A ||
                                std::bit_cast<uint32_t>(gv_i[i]) != POISON_F32_A ||
                                std::bit_cast<uint32_t>(gk_b[i]) != POISON_F32_B ||
                                std::bit_cast<uint32_t>(gv_b[i]) != POISON_F32_B ||
                                std::bit_cast<uint32_t>(gk_p[i]) != POISON_F32_C ||
                                std::bit_cast<uint32_t>(gv_p[i]) != POISON_F32_C) {
                                ok = false; why = "staging prefix guard clobbered";
                            }
                        }
                        for (size_t i = 0; i < act_y && ok; ++i) {
                            const uint32_t ki = std::bit_cast<uint32_t>(gk_i[GUARD + i]);
                            const uint32_t kb = std::bit_cast<uint32_t>(gk_b[GUARD + i]);
                            const uint32_t kp = std::bit_cast<uint32_t>(gk_p[GUARD + i]);
                            const uint32_t kh = std::bit_cast<uint32_t>(h_kc5_cpu[i]);
                            const uint32_t vi = std::bit_cast<uint32_t>(gv_i[GUARD + i]);
                            const uint32_t vb = std::bit_cast<uint32_t>(gv_b[GUARD + i]);
                            const uint32_t vp = std::bit_cast<uint32_t>(gv_p[GUARD + i]);
                            const uint32_t vh = std::bit_cast<uint32_t>(h_vc5_cpu[i]);
                            if (kb != ki || vb != vi) { ok = false; why = "Batch5 vs Inc5 FP32 kc/vc 0-ULP mismatch"; break; }
                            if (kp != ki || vp != vi) { ok = false; why = "KvPair vs Inc5 FP32 kc/vc 0-ULP mismatch"; break; }
                            if (kb != kh || vb != vh) { ok = false; why = "GPU vs CPU FP32 kc/vc 0-ULP mismatch"; break; }
                        }
                        for (size_t i = GUARD + act_y; i < gk_b.size() && ok; ++i) {
                            if (std::bit_cast<uint32_t>(gk_i[i]) != POISON_F32_A ||
                                std::bit_cast<uint32_t>(gv_i[i]) != POISON_F32_A ||
                                std::bit_cast<uint32_t>(gk_b[i]) != POISON_F32_B ||
                                std::bit_cast<uint32_t>(gv_b[i]) != POISON_F32_B ||
                                std::bit_cast<uint32_t>(gk_p[i]) != POISON_F32_C ||
                                std::bit_cast<uint32_t>(gv_p[i]) != POISON_F32_C) {
                                ok = false; why = "staging tail/suffix guard clobbered";
                            }
                        }
                    }

                    // 6. Verify ALL 10 rings (strict 0-ULP GPU-vs-GPU on K & V; strict 0-ULP GPU-vs-CPU on V;
                    //    report-only transcendental diagnostic on CPU K-ring!)
                    std::array<bool, RING> slot_active{};
                    for (int t = 0; t < M; ++t) slot_active[static_cast<size_t>((p0 + t) & (RING - 1))] = true;

                    for (int l = 0; l < NL && ok; ++l) {
                        const size_t lu = static_cast<size_t>(l);
                        for (int is_v = 0; is_v <= 1 && ok; ++is_v) {
                            download_sync(d.q, h_ra.data(), (is_v ? d_vr_inc[lu] : d_kr_inc[lu]).data(), h_ra.size(), &skip_free);
                            download_sync(d.q, h_rb.data(), (is_v ? d_vr_b5[lu] : d_kr_b5[lu]).data(), h_rb.size(), &skip_free);
                            download_sync(d.q, h_rc.data(), (is_v ? d_vr_pr[lu] : d_kr_pr[lu]).data(), h_rc.size(), &skip_free);
                            const auto &h_cpu = is_v ? h_vr_cpu[lu] : h_kr_cpu[lu];

                            for (size_t i = 0; i < GUARD && ok; ++i) {
                                if (h_ra[i] != POISON_U16_A || h_rb[i] != POISON_U16_B || h_rc[i] != POISON_U16_C) {
                                    ok = false; why = "ring prefix guard clobbered";
                                }
                            }
                            for (size_t i = GUARD + ring_elems; i < h_ra.size() && ok; ++i) {
                                if (h_ra[i] != POISON_U16_A || h_rb[i] != POISON_U16_B || h_rc[i] != POISON_U16_C) {
                                    ok = false; why = "ring suffix guard clobbered";
                                }
                            }
                            for (int s = 0; s < RING && ok; ++s) {
                                const size_t base = GUARD + static_cast<size_t>(s) * static_cast<size_t>(KD);
                                if (slot_active[static_cast<size_t>(s)]) {
                                    for (int k = 0; k < KD; ++k) {
                                        const uint16_t va = h_ra[base + static_cast<size_t>(k)];
                                        const uint16_t vb = h_rb[base + static_cast<size_t>(k)];
                                        const uint16_t vc = h_rc[base + static_cast<size_t>(k)];
                                        const uint16_t vh = h_cpu[static_cast<size_t>(s) * static_cast<size_t>(KD) + static_cast<size_t>(k)];
                                        if (vb != va) { ok = false; why = "Batch5 vs Incumbent 0-ULP ring mismatch"; break; }
                                        if (vc != va) { ok = false; why = "KvPair vs Incumbent 0-ULP ring mismatch"; break; }
                                        if (is_v) {
                                            if (vb != vh) { ok = false; why = "V ring GPU vs CPU 0-ULP mismatch"; break; }
                                        } else {
                                            const uint32_t ulp = f16_ulp_dist(vb, vh);
                                            if (ulp > max_k_cpu_ulp) max_k_cpu_ulp = ulp;
                                            const float fa = df2inj::detail::host_h2f_u16(vb);
                                            const float fb = df2inj::detail::host_h2f_u16(vh);
                                            if (std::isfinite(fa) && std::isfinite(fb)) {
                                                const float df = std::fabs(fa - fb);
                                                if (df > max_k_cpu_abs) max_k_cpu_abs = df;
                                            }
                                        }
                                    }
                                } else {
                                    for (int k = 0; k < KD; ++k) {
                                        if (h_ra[base + static_cast<size_t>(k)] != POISON_U16_A ||
                                            h_rb[base + static_cast<size_t>(k)] != POISON_U16_B ||
                                            h_rc[base + static_cast<size_t>(k)] != POISON_U16_C) {
                                            ok = false; why = "inactive ring slot clobbered"; break;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (ok) ++pass;
                    else { ++fail; std::fprintf(stderr, "FAIL M=%d wrap=%d (p0=%d): %s\n", M, wrap, p0, why); }
                }
            }

            // ---- Stage 1B: Direct CtxKvBatch5K-only tests (M=1..3 + hand-crafted special-value heads!) ----
            std::printf("\n=== Stage 1B: Direct CtxKvBatch5K Special-Value & M=1..3 0-ULP Verification ===\n");
            for (int M : {1, 2, 3, 4}) {
                const int p0 = (M == 4) ? (RING - 2) : (M * 11);
                const size_t layer_stride = static_cast<size_t>(M) * static_cast<size_t>(KD);
                std::vector<float> hkc(static_cast<size_t>(NL) * layer_stride, 0.0f);
                std::vector<float> hvc(static_cast<size_t>(NL) * layer_stride, 0.0f);
                for (size_t i = 0; i < hkc.size(); ++i) {
                    hkc[i] = nd(rng);
                    hvc[i] = nd(rng);
                }
                // Hand-crafted special-value heads on token 0 of EVERY layer:
                //   head 0: all +-0.0f; head 1: FP16 overflow +-70000; head 2: RN-even ties; head 3: all-tiny +-1e-20f
                for (int l = 0; l < NL; ++l) {
                    const size_t lb = static_cast<size_t>(l) * layer_stride;
                    for (int dd = 0; dd < HD; ++dd) {
                        hkc[lb + static_cast<size_t>(0 * HD + dd)] = (dd & 1) ? -0.0f : +0.0f;
                        hvc[lb + static_cast<size_t>(0 * HD + dd)] = (dd & 1) ? -0.0f : +0.0f;
                        hkc[lb + static_cast<size_t>(1 * HD + dd)] = (dd & 1) ? -70000.0f : 70000.0f;
                        hvc[lb + static_cast<size_t>(1 * HD + dd)] = (dd & 1) ? -70000.0f : 70000.0f;
                        hkc[lb + static_cast<size_t>(2 * HD + dd)] = (dd & 1) ? (1.0f + 3.0f * 0x1p-11f) : (1.0f + 0x1p-11f);
                        hvc[lb + static_cast<size_t>(2 * HD + dd)] = (dd & 1) ? (1.0f + 3.0f * 0x1p-11f) : (1.0f + 0x1p-11f);
                        hkc[lb + static_cast<size_t>(3 * HD + dd)] = (dd & 1) ? -1.0e-20f : 1.0e-20f;
                        hvc[lb + static_cast<size_t>(3 * HD + dd)] = (dd & 1) ? -0x1p-24f : 0x1p-24f;
                    }
                }
                upload_chunked(d.q, d_kc5.data() + GUARD, hkc.data(), hkc.size(), &skip_free);
                upload_chunked(d.q, d_vc5.data() + GUARD, hvc.data(), hvc.size(), &skip_free);

                std::vector<uint16_t> pa(GUARD + ring_elems + GUARD, POISON_U16_A);
                std::vector<uint16_t> pb(GUARD + ring_elems + GUARD, POISON_U16_B);
                for (int l = 0; l < NL; ++l) {
                    const size_t lu = static_cast<size_t>(l);
                    upload_chunked(d.q, d_kr_inc[lu].data(), pa.data(), pa.size(), &skip_free);
                    upload_chunked(d.q, d_vr_inc[lu].data(), pa.data(), pa.size(), &skip_free);
                    upload_chunked(d.q, d_kr_b5[lu].data(), pb.data(), pb.size(), &skip_free);
                    upload_chunked(d.q, d_vr_b5[lu].data(), pb.data(), pb.size(), &skip_free);
                }

                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    for (int l = 0; l < NL; ++l) {
                        const size_t lu = static_cast<size_t>(l);
                        d.q.submit([&](sycl::handler &hd) {
                            sycl::local_accessor<float, 1> slm(HD / 16 + HD, hd);
                            hd.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(M) * HKV * HD), sycl::range<1>(HD)),
                                IncCtxKvK<HKV, HD>{d_kc5.data() + GUARD + lu * layer_stride,
                                                   d_vc5.data() + GUARD + lu * layer_stride, d_kn[lu].data(),
                                                   reinterpret_cast<sycl::half *>(d_kr_inc[lu].data() + GUARD),
                                                   reinterpret_cast<sycl::half *>(d_vr_inc[lu].data() + GUARD),
                                                   p0, RING - 1, KD, theta, eps, slm});
                        });
                    }
                    df2ib::CtxKvBatch5Spec cs{};
                    cs.kc5 = d_kc5.data() + GUARD; cs.kc5_cap = hkc.size();
                    cs.vc5 = d_vc5.data() + GUARD; cs.vc5_cap = hvc.size();
                    cs.ldy = KD; cs.layer_stride_y = layer_stride;
                    cs.kn_cap = HD; cs.ring_elems = ring_elems; cs.M = M; cs.p0 = p0; cs.ring_size = RING;
                    cs.theta = theta; cs.eps = eps;
                    for (int l = 0; l < NL; ++l) {
                        const size_t lu = static_cast<size_t>(l);
                        cs.kn[lu] = d_kn[lu].data();
                        cs.k_ring[lu] = d_kr_b5[lu].data() + GUARD;
                        cs.v_ring[lu] = d_vr_b5[lu].data() + GUARD;
                    }
                    df2ib::launch_ctx_kv_batch5(d.q, df2ib::CtxKvBatch5Plan::make(cs));
                    wait_checked(d.q, &skip_free);
                }

                std::array<bool, RING> slot_active{};
                for (int t = 0; t < M; ++t) slot_active[static_cast<size_t>((p0 + t) & (RING - 1))] = true;
                bool ok = true;
                const char *why = "";
                for (int l = 0; l < NL && ok; ++l) {
                    const size_t lu = static_cast<size_t>(l);
                    for (int is_v = 0; is_v <= 1 && ok; ++is_v) {
                        download_sync(d.q, h_ra.data(), (is_v ? d_vr_inc[lu] : d_kr_inc[lu]).data(), h_ra.size(), &skip_free);
                        download_sync(d.q, h_rb.data(), (is_v ? d_vr_b5[lu] : d_kr_b5[lu]).data(), h_rb.size(), &skip_free);
                        for (size_t i = 0; i < GUARD && ok; ++i) {
                            if (h_ra[i] != POISON_U16_A || h_rb[i] != POISON_U16_B) { ok = false; why = "1B prefix clobbered"; }
                        }
                        for (size_t i = GUARD + ring_elems; i < h_ra.size() && ok; ++i) {
                            if (h_ra[i] != POISON_U16_A || h_rb[i] != POISON_U16_B) { ok = false; why = "1B suffix clobbered"; }
                        }
                        for (int s = 0; s < RING && ok; ++s) {
                            const size_t base = GUARD + static_cast<size_t>(s) * static_cast<size_t>(KD);
                            if (slot_active[static_cast<size_t>(s)]) {
                                for (int k = 0; k < KD; ++k) {
                                    if (h_rb[base + static_cast<size_t>(k)] != h_ra[base + static_cast<size_t>(k)]) {
                                        ok = false; why = "1B CtxKvBatch5 vs IncCtxKv 0-ULP mismatch"; break;
                                    }
                                }
                            } else {
                                for (int k = 0; k < KD; ++k) {
                                    if (h_ra[base + static_cast<size_t>(k)] != POISON_U16_A ||
                                        h_rb[base + static_cast<size_t>(k)] != POISON_U16_B) {
                                        ok = false; why = "1B inactive slot clobbered"; break;
                                    }
                                }
                            }
                        }
                    }
                }
                if (ok) ++pass;
                else { ++fail; std::fprintf(stderr, "FAIL Stage1B M=%d p0=%d: %s\n", M, p0, why); }
            }

            wait_checked(d.q, &skip_free);
        } // <-- ALL DevBufs & QueueDrainGuards destroyed and drained BEFORE skip_free check!

        if (skip_free) return 1;
        std::printf("CPU K-ring transcendental diagnostic (report-only vs glibc powf/sinf/cosf): max_ulp=%u max_abs=%.3e\n",
                    max_k_cpu_ulp, static_cast<double>(max_k_cpu_abs));
        std::printf("\ntest_df2_inj_batch [%s]: %d PASS, %d FAIL\n", fma_tag, pass, fail);
        return fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
